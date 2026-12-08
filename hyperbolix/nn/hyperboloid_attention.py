"""Hyperbolic attention layers for the hyperboloid manifold.

Implements three attention variants from the Hypformer paper (Yang et al. 2025,
Section 4.3), cross-referenced against the official PyTorch implementation:

- **HyperboloidLinearAttention** — O(N) linear attention with focus function
- **HyperboloidSoftmaxAttention** — O(N²) spatial softmax attention
- **HyperboloidFullAttention** — O(N²) Lorentzian similarity + midpoint aggregation

Dimension key
-------------
B : batch size
N : sequence length
H : number of attention heads
M : key sequence length (``N``; a separate letter for the key axis of pairwise arrays)
D : spatial dimension per head (``out_dim - 1``)
A : ambient dimension per head (``out_dim``)

References
----------
Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
Hyperbolic Space", 2025.
"""

import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.utils.math_utils import floor_at, safe_hypot_norm
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import _cast_params_to_input_dtype, init_dtype
from .hyperboloid_core import hyperboloid_midpoint, spatial_to_hyperboloid
from .hyperboloid_linear import HyperboloidHTCLinear

# Masked-score fill of HyperboloidSoftmaxAttention and HyperboloidFullAttention, the value HyperboloidMLA
# uses. Finite, so a fully masked row softmaxes to a finite uniform row instead of NaN; it is
# written in the (at least float32) score dtype, where it is representable.
_MASK_FILL = -1e18


# ---------------------------------------------------------------------------
# Focus transform (Eq 19)
# ---------------------------------------------------------------------------


def focus_transform(
    x: Float[Array, "... D"],
    *,
    temperature: Float[Array, ""],
    power: float,
    eps: float = 1e-7,
) -> Float[Array, "... D"]:
    """Norm-preserving focus function (Eq 19, Hypformer).

    Applies temperature-scaled ReLU followed by element-wise power sharpening
    while preserving the original norm.

    Up to the ``eps`` floors, the output is ``phi(x) / (|t| + eps)`` with ``phi`` independent
    of the temperature ``t``. In a linear-attention kernel ratio, where the query and key
    features both carry the factor, it cancels; :class:`HyperboloidLinearAttention`
    therefore has no temperature parameter and passes ``t = 1``.

    Parameters
    ----------
    x : Array, shape (..., D)
        Input spatial features.
    temperature : scalar Array
        Temperature ``t``; the features are divided by ``|t| + eps``, formed in float32 (float64 for a
        float64 ``x``) and rounded to ``x``'s dtype, so the result has ``x``'s dtype and does not depend
        on ``jax_enable_x64``.
    power : float
        Sharpening exponent (``p > 1`` concentrates mass).
    eps : float, optional
        Numerical stability floor (default: 1e-7).

    Returns
    -------
    Array, shape (..., D)
        Focus-transformed features with ``||output|| ≈ ||relu(x)/|t|||``.
    """
    x_D = x
    # Temperature-scaled ReLU. `|t| + eps` is formed on an array of init_dtype(x.dtype) and cast to x's
    # dtype: as a JAX op on a Python-float temperature it ran in float64 under x64 and changed float32 results.
    denom = (jnp.abs(jnp.asarray(temperature, dtype=init_dtype(x_D.dtype))) + eps).astype(x_D.dtype)  # scalar
    scaled_relu_D = (jax.nn.relu(x_D) + eps) / denom  # (..., D)

    # Element-wise power sharpening
    sharpened_D = scaled_relu_D**power  # (..., D)

    # Norm-preserving rescaling. `safe_hypot_norm(., sqrt(eps))` **is** `sqrt(sum(.**2) + eps)`,
    # bit for bit, but nothing is squared unscaled, so a large activation cannot overflow the
    # reduction. The `eps` floor itself is deliberate and unchanged: `norm_sharpened` is a divisor.
    sqrt_eps = jnp.sqrt(jnp.asarray(eps, dtype=x_D.dtype))
    norm_scaled = safe_hypot_norm(scaled_relu_D, sqrt_eps)[..., None]  # (..., 1)
    norm_sharpened = safe_hypot_norm(sharpened_D, sqrt_eps)[..., None]  # (..., 1)

    return (norm_scaled / norm_sharpened) * sharpened_D  # (..., D)


def _kernel_ratio(numerator_D: Float[Array, "... D"], denominator: Float[Array, "... 1"]) -> Float[Array, "... D"]:
    """Linear-attention output ``num / den``, returned in the numerator's dtype.

    ``focus_transform`` is strictly positive, so ``den > 0``. The floor at the smallest normal
    number acts only on an underflowed ``den``; then ``|num| <= den * max|v|`` has underflowed
    too and the head output stays bounded by ``max|v|`` instead of ``0/0``. The division runs in
    the working dtype promoted to at least float32: float16's smallest normal, 6.1e-5, lies
    above the ``den`` of a query with a small ReLU part, where it would shrink the output as an
    additive ``eps`` does. For float32 and float64 the casts are no-ops.
    """
    ratio_dtype = jnp.promote_types(denominator.dtype, jnp.float32)
    tiny = jnp.asarray(jnp.finfo(ratio_dtype).tiny, dtype=ratio_dtype)
    ratio_D = numerator_D.astype(ratio_dtype) / floor_at(denominator.astype(ratio_dtype), tiny)
    return ratio_D.astype(numerator_D.dtype)


# ---------------------------------------------------------------------------
# Base class — shared query/key/value projection and multi-head management
# ---------------------------------------------------------------------------


class _HyperboloidAttentionBase(nnx.Module):
    """Shared base for all hyperbolic attention variants.

    Handles per-head query/key/value projection via :class:`HyperboloidHTCLinear` and
    provides the ``__call__`` → ``_attend`` dispatch pattern.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (``d_in + 1``).
    out_dim : int
        Ambient output dimension (``d_out + 1``); every head works in ``out_dim`` coordinates.
    num_heads : int
        Number of attention heads.
    init_scale : float or None
        Uniform init bound forwarded to the :class:`HyperboloidHTCLinear` projections;
        ``None`` resolves to their fan-in-aware default ``sqrt(3 / in_dim)`` (default: None).
    eps : float
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; ``None`` (the default) is the input's dtype. The
        parameters are cast to the compute dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    rngs : nnx.Rngs
        Random number generators.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        rngs: nnx.Rngs,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.eps = eps
        self.dtype = dtype

        self.query_projections = nnx.List(
            [
                HyperboloidHTCLinear(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    rngs=rngs,
                    init_scale=init_scale,
                    eps=eps,
                    param_dtype=param_dtype,
                )
                for _ in range(num_heads)
            ]
        )
        self.key_projections = nnx.List(
            [
                HyperboloidHTCLinear(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    rngs=rngs,
                    init_scale=init_scale,
                    eps=eps,
                    param_dtype=param_dtype,
                )
                for _ in range(num_heads)
            ]
        )
        self.value_projections = nnx.List(
            [
                HyperboloidHTCLinear(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    rngs=rngs,
                    init_scale=init_scale,
                    eps=eps,
                    param_dtype=param_dtype,
                )
                for _ in range(num_heads)
            ]
        )

    def _project_qkv(
        self,
        x_BNA: Float[Array, "B N A_in"],
        c: float,
        c_attn: float,
    ) -> tuple[Float[Array, "B N H A"], Float[Array, "B N H A"], Float[Array, "B N H A"]]:
        """Project input to query, key, value and stack across heads."""
        query_per_head = [self.query_projections[h](x_BNA, c, c_out=c_attn) for h in range(self.num_heads)]
        key_per_head = [self.key_projections[h](x_BNA, c, c_out=c_attn) for h in range(self.num_heads)]
        value_per_head = [self.value_projections[h](x_BNA, c, c_out=c_attn) for h in range(self.num_heads)]
        return (
            jnp.stack(query_per_head, axis=2),  # (B, N, H, A)
            jnp.stack(key_per_head, axis=2),
            jnp.stack(value_per_head, axis=2),
        )

    def __call__(
        self,
        x: Float[Array, "B N A_in"],
        c: float,
        *,
        causal: bool,
        c_attn: float | None = None,
        c_out: float | None = None,
    ) -> Float[Array, "B N A_out"]:
        """Forward pass.

        Parameters
        ----------
        x : Array, shape (B, N, in_dim)
            Input points on the hyperboloid with curvature ``c``.
        c : float
            Input curvature.
        causal : bool
            If True, apply causal masking so position n only attends to
            positions m <= n (autoregressive attention); False attends to every position.
        c_attn : float or None
            Intermediate attention curvature. None (the default) means the same as ``c``.
        c_out : float or None
            Output curvature. None (the default) means the same as ``c``, so a caller who
            passes only ``c`` stays on the input's sheet throughout.

        Returns
        -------
        Array, shape (B, N, out_dim)
            Output on the hyperboloid with curvature ``c_out``.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        # Plain Python branches, static under jit: unset curvatures stay on the input's sheet.
        if c_attn is None:
            c_attn = c
        if c_out is None:
            c_out = c
        query_BNHA, key_BNHA, value_BNHA = self._project_qkv(x, c, c_attn)
        return self._attend(query_BNHA, key_BNHA, value_BNHA, c_attn, c_out, causal)

    def _attend(
        self,
        query_BNHA: Float[Array, "B N H A"],
        key_BNHA: Float[Array, "B N H A"],
        value_BNHA: Float[Array, "B N H A"],
        c_attn: float,
        c_out: float,
        causal: bool,
    ) -> Float[Array, "B N A_out"]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Linear attention (Eq 14-19) — O(N)
# ---------------------------------------------------------------------------


class HyperboloidLinearAttention(_HyperboloidAttentionBase):
    """Hyperbolic linear attention with focus function (Eq 14-19).

    The paper's main contribution: O(N) attention using the kernel trick in the
    spatial domain of the hyperboloid.  Focus function φ sharpens query and key.

    Differences from Hypformer
    --------------------------
    - **No focus temperature.** Hypformer learns a temperature ``t`` inside the focus
      function. :func:`focus_transform` is homogeneous of degree 1 in ``1/(|t| + eps)``,
      so ``φ(Q)`` and ``φ(K)`` both scale by it, and the output
      ``φ(Q)(φ(K)^T V) / φ(Q)(φ(K)^T 1)`` sees ``t`` only through the ``eps`` floors
      inside :func:`focus_transform`, in the bidirectional and the causal form alike. Its
      gradient measured 5 to 7 orders of magnitude below the other parameters', so it stays
      near its init; the parameter is omitted and the layer uses ``t = 1``, the old init,
      which leaves the output at init unchanged.
    - **No additive ``eps`` on the kernel-ratio denominator.** Hypformer divides by
      ``den + 1e-6``. ``φ`` is strictly positive, so ``den > 0``, but a query whose spatial
      part is ``≤ 0`` on a head has ``φ(Q) ≈ eps^power`` and ``den ~ 1e-13`` at the default
      ``power = 2``, where ``+ eps`` returns ``≈ 0`` for that head instead of its attention
      average. The layer divides by ``den`` floored at the smallest normal number of the
      working dtype promoted to at least float32, a floor that acts only on an underflowed
      ``den``.

    Half precision
    --------------
    With ``causal=True`` the running sums ``S_i = sum_{j<=i} phi(K_j) V_j^T`` and
    ``z_i = sum_{j<=i} phi(K_j)`` are accumulated, and contracted with the queries, in the
    working dtype promoted to at least float32; the output is cast back to the working dtype.
    A bfloat16 sum would be rounded at every step, so its error would grow with the sequence:
    bfloat16 against float32 on the same input (2 sequences, 4 heads of width 32, inputs at
    scaled radius up to about 2), the median geodesic output error at ``N = 128 / 512 / 2048``
    (worst of three seeds' medians) is 9.0e-3 / 9.1e-3 / 9.0e-3, where a bfloat16 sum (1.6.0)
    gives 1.2e-2 / 1.8e-2 / 9.3e-2. In float32 and float64 nothing changes.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (``d_in + 1``).
    out_dim : int
        Ambient output dimension (``d_out + 1``); every head works in ``out_dim`` coordinates.
    num_heads : int
        Number of attention heads.
    power : float
        Focus function sharpening exponent (default: 2.0).
    init_scale : float or None
        Uniform init bound forwarded to the :class:`HyperboloidHTCLinear` projections;
        ``None`` resolves to their fan-in-aware default ``sqrt(3 / in_dim)`` (default: None).
    eps : float
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; ``None`` (the default) is the input's dtype. The
        parameters are cast to the compute dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    rngs : nnx.Rngs
        Random number generators.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        rngs: nnx.Rngs,
        power: float = 2.0,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        super().__init__(
            in_dim=in_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            rngs=rngs,
            init_scale=init_scale,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.power = power
        # No temperature parameter: it cancels in the kernel ratio (class docstring).
        # Spatial residual projection ψ: D → D (shared across heads). Its output is added to the
        # attention aggregate, so it is pinned HIGHEST like the aggregate: measured, leaving it at
        # the TF32 default reddens the eager-vs-jit and causal shape-invariance GPU tests even
        # when every attention einsum is already pinned (see hyperbolix.utils.precision). Its
        # parameters are cast to the input dtype at use, so they don't promote a bfloat16 input.
        self.residual_proj = nnx.Linear(
            out_dim - 1,  # spatial
            out_dim - 1,
            param_dtype=param_dtype,
            precision=MATMUL_PRECISION,
            promote_dtype=_cast_params_to_input_dtype,
            rngs=rngs,
        )

    def _attend(self, query_BNHA, key_BNHA, value_BNHA, c_attn, c_out, causal):
        eps = self.eps

        # 1. Strip spatial, apply focus to query and key (not value)
        query_spatial_BNHD = query_BNHA[..., 1:]  # (B, N, H, D)
        key_spatial_BNHD = key_BNHA[..., 1:]
        value_spatial_BNHD = value_BNHA[..., 1:]

        # Fixed t = 1 in the compute dtype: a temperature scales phi(Q) and phi(K) alike and
        # cancels in the ratio below (class docstring).
        temperature = jnp.asarray(1.0, dtype=query_spatial_BNHD.dtype)
        focused_query_BNHD = focus_transform(query_spatial_BNHD, temperature=temperature, power=self.power, eps=eps)
        focused_key_BNHD = focus_transform(key_spatial_BNHD, temperature=temperature, power=self.power, eps=eps)

        if causal:
            # Causal linear attention via cumulative sum (Katharopoulos et al. 2020)
            # S_i = sum_{j<=i} phi(K_j) V_j^T,  Z_i = sum_{j<=i} phi(K_j)
            # V'_i = phi(Q_i)^T S_i / (phi(Q_i)^T Z_i)
            # Rearrange to (N, B, H, D) for scan over sequence dim
            fk_NBHD = jnp.transpose(focused_key_BNHD, (1, 0, 2, 3))  # (N, B, H, D)
            fq_NBHD = jnp.transpose(focused_query_BNHD, (1, 0, 2, 3))
            fv_NBHD = jnp.transpose(value_spatial_BNHD, (1, 0, 2, 3))

            D = focused_key_BNHD.shape[-1]
            B_size = focused_key_BNHD.shape[0]
            H = focused_key_BNHD.shape[2]

            # The running sums S and z accumulate in the working dtype promoted to at least float32: a
            # bfloat16/float16 carry rounds the whole prefix sum at every step, and that error grows with
            # the sequence (class docstring). Each step's key and value, and the queries that contract the
            # stored sums, are cast up; the ratio is cast back to the working dtype. For float32 and
            # float64 every cast is a no-op.
            work_dtype = focused_key_BNHD.dtype
            carry_dtype = jnp.promote_types(work_dtype, jnp.float32)
            fq_NBHD, fk_NBHD, fv_NBHD = (t.astype(carry_dtype) for t in (fq_NBHD, fk_NBHD, fv_NBHD))

            def scan_step(carry, inputs):
                S_BHDE, z_BHD = carry
                k_BHD, v_BHD = inputs
                # Attention geometry, pinned HIGHEST: this outer product accumulates across the
                # whole prefix, so a TF32 rounding of each term compounds along the scan and the
                # numerator/denominator ratio below inherits it (see hyperbolix.utils.precision).
                S_BHDE = S_BHDE + jnp.einsum("bhd,bhe->bhde", k_BHD, v_BHD, precision=MATMUL_PRECISION)
                z_BHD = z_BHD + k_BHD
                return (S_BHDE, z_BHD), (S_BHDE, z_BHD)

            init_S = jnp.zeros((B_size, H, D, D), dtype=carry_dtype)
            init_z = jnp.zeros((B_size, H, D), dtype=carry_dtype)
            _, (S_cum_NBHDE, z_cum_NBHD) = jax.lax.scan(scan_step, (init_S, init_z), (fk_NBHD, fv_NBHD))

            # output_n = Q_n @ S_n / (Q_n @ z_n); attention geometry, pinned HIGHEST — the
            # causal-mask properties the tests assert (no future leakage, first token attends to
            # itself alone) are exact identities that TF32 breaks.
            num_NBHD = jnp.einsum("nbhd,nbhde->nbhe", fq_NBHD, S_cum_NBHDE, precision=MATMUL_PRECISION)  # (N, B, H, D)
            den_NBH1 = jnp.einsum("nbhd,nbhd->nbh", fq_NBHD, z_cum_NBHD, precision=MATMUL_PRECISION)[..., None]  # (N, B, H, 1)
            ratio_NBHD = _kernel_ratio(num_NBHD, den_NBH1).astype(work_dtype)  # (N, B, H, D)
            output_spatial_BNHD = jnp.transpose(ratio_NBHD, (1, 0, 2, 3))  # (B, N, H, D)
        else:
            # 2. Bidirectional linear attention via kernel trick: φ(Q)(φ(K)^T V) / φ(Q)(φ(K)^T 1)
            # All three are attention geometry, pinned HIGHEST: the kernel trick replaces an
            # explicit normalized attention matrix with a numerator/denominator ratio, so a TF32
            # error on either sum shows up undamped in the output (see hyperbolix.utils.precision).
            key_value_product_BHDE = jnp.einsum(
                "bnhd,bnhe->bhde", focused_key_BNHD, value_spatial_BNHD, precision=MATMUL_PRECISION
            )  # (B, H, D, D)
            numerator_BNHD = jnp.einsum(
                "bnhd,bhde->bnhe", focused_query_BNHD, key_value_product_BHDE, precision=MATMUL_PRECISION
            )  # (B, N, H, D)

            key_sum_BHD = focused_key_BNHD.sum(axis=1)  # (B, H, D)
            denominator_BNH1 = jnp.einsum("bnhd,bhd->bnh", focused_query_BNHD, key_sum_BHD, precision=MATMUL_PRECISION)[
                ..., None
            ]  # (B, N, H, 1)

            output_spatial_BNHD = _kernel_ratio(numerator_BNHD, denominator_BNH1)  # (B, N, H, D)

        # 3. Spatial residual: Z̃_s = Z_s + ψ(V_s)
        output_spatial_BNHD = output_spatial_BNHD + self.residual_proj(value_spatial_BNHD)

        # 4. Average heads + time calibration (Eq 18)
        output_spatial_BND = output_spatial_BNHD.mean(axis=2)  # (B, N, D)

        return spatial_to_hyperboloid(output_spatial_BND, c_attn, c_out=c_out, eps=eps)  # (B, N, D+1)


# ---------------------------------------------------------------------------
# Softmax attention — O(N²), spatial-domain
# ---------------------------------------------------------------------------


class HyperboloidSoftmaxAttention(_HyperboloidAttentionBase):
    """Hyperbolic softmax attention in the spatial domain.

    Standard scaled dot-product attention applied to spatial components of
    query, key, value, followed by the same HRC pipeline (residual + time
    calibration) as the linear variant.

    The scores are scaled, masked and softmaxed in at least float32, and the weights
    are cast back to the working dtype, so bfloat16/float16 inputs get a float32
    softmax; float32 and float64 inputs are unaffected.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (``d_in + 1``).
    out_dim : int
        Ambient output dimension (``d_out + 1``); every head works in ``out_dim`` coordinates.
    num_heads : int
        Number of attention heads.
    init_scale : float or None
        Uniform init bound forwarded to the :class:`HyperboloidHTCLinear` projections;
        ``None`` resolves to their fan-in-aware default ``sqrt(3 / in_dim)`` (default: None).
    eps : float
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; ``None`` (the default) is the input's dtype. The
        parameters are cast to the compute dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    rngs : nnx.Rngs
        Random number generators.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        rngs: nnx.Rngs,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        super().__init__(
            in_dim=in_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            rngs=rngs,
            init_scale=init_scale,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        # Spatial residual projection ψ: D → D (shared across heads). Its output is added to the
        # attention aggregate, so it is pinned HIGHEST like the aggregate: measured, leaving it at
        # the TF32 default reddens the eager-vs-jit and causal shape-invariance GPU tests even
        # when every attention einsum is already pinned (see hyperbolix.utils.precision). Its
        # parameters are cast to the input dtype at use, so they don't promote a bfloat16 input.
        self.residual_proj = nnx.Linear(
            out_dim - 1,  # spatial
            out_dim - 1,
            param_dtype=param_dtype,
            precision=MATMUL_PRECISION,
            promote_dtype=_cast_params_to_input_dtype,
            rngs=rngs,
        )

    def _attention_scores(
        self,
        query_spatial_BNHD: Float[Array, "B N H D"],
        key_spatial_BNHD: Float[Array, "B N H D"],
        causal: bool,
    ) -> Float[Array, "B N H M"]:
        """Masked scores ``<Q_s, K_s> / sqrt(D)``, in the working dtype promoted to at least float32.

        The dot product runs in the working dtype; the ``1/sqrt(D)`` scale and the causal mask
        run in the promoted dtype, as in :class:`HyperboloidFullAttention`. For float32 and
        float64 inputs that is the working dtype throughout.
        """
        head_dim = query_spatial_BNHD.shape[-1]
        # Both einsums of this layer are attention geometry, pinned HIGHEST: the scores go through
        # a softmax, which turns a TF32 ~1e-3 absolute score error into a visibly wrong weight
        # distribution, and the masked-position identities the causal tests assert are exact.
        dots_BNHM = jnp.einsum(
            "bnhd,bmhd->bnhm", query_spatial_BNHD, key_spatial_BNHD, precision=MATMUL_PRECISION
        )  # (B, N, H, M)
        # Scale and mask run in at least float32; this changes only bfloat16/float16 inputs.
        arith_dtype = jnp.promote_types(dots_BNHM.dtype, jnp.float32)
        scores_BNHM = dots_BNHM.astype(arith_dtype) / jnp.sqrt(float(head_dim))
        if causal:
            N = scores_BNHM.shape[1]
            mask_NM = jnp.tril(jnp.ones((N, N), dtype=jnp.bool_))  # (N, N)
            scores_BNHM = jnp.where(mask_NM[None, :, None, :], scores_BNHM, jnp.asarray(_MASK_FILL, dtype=arith_dtype))
        return scores_BNHM

    def _attention_weights(
        self,
        query_spatial_BNHD: Float[Array, "B N H D"],
        key_spatial_BNHD: Float[Array, "B N H D"],
        causal: bool,
    ) -> Float[Array, "B N H M"]:
        """Softmax weights of :meth:`_attention_scores`, computed in at least float32 and cast to the working dtype."""
        work_dtype = query_spatial_BNHD.dtype
        scores_BNHM = self._attention_scores(query_spatial_BNHD, key_spatial_BNHD, causal)
        return jax.nn.softmax(scores_BNHM, axis=-1).astype(work_dtype)  # (B, N, H, M)

    def _attend(self, query_BNHA, key_BNHA, value_BNHA, c_attn, c_out, causal):
        eps = self.eps

        query_spatial_BNHD = query_BNHA[..., 1:]  # (B, N, H, D)
        key_spatial_BNHD = key_BNHA[..., 1:]
        value_spatial_BNHD = value_BNHA[..., 1:]

        # Scaled dot-product attention: softmax(Q_s K_s^T / √D) V_s
        attn_weights_BNHM = self._attention_weights(query_spatial_BNHD, key_spatial_BNHD, causal)  # (B, N, H, M)
        output_spatial_BNHD = jnp.einsum(
            "bnhm,bmhd->bnhd", attn_weights_BNHM, value_spatial_BNHD, precision=MATMUL_PRECISION
        )  # (B, N, H, D)

        # Spatial residual
        output_spatial_BNHD = output_spatial_BNHD + self.residual_proj(value_spatial_BNHD)

        # Average heads + time calibration
        output_spatial_BND = output_spatial_BNHD.mean(axis=2)  # (B, N, D)

        return spatial_to_hyperboloid(output_spatial_BND, c_attn, c_out=c_out, eps=eps)  # (B, N, D+1)


# ---------------------------------------------------------------------------
# Full Lorentzian attention — O(N²)
# ---------------------------------------------------------------------------


class HyperboloidFullAttention(_HyperboloidAttentionBase):
    """Full Lorentzian attention with midpoint aggregation.

    Uses the Lorentzian inner product for similarity and weighted Lorentzian
    midpoint for aggregation — operating on full hyperboloid points throughout.

    The score of query ``Q`` and key ``K`` is ``(2/c + 2<Q,K>_L) / tau``, which is
    ``-d_L^2(Q, K) / tau`` with ``d_L^2 = -2/c - 2<Q,K>_L`` the squared Lorentzian
    distance. ``tau = exp(log_tau)`` is one learnable temperature shared by all heads.
    The scores are masked and softmaxed in at least float32, and the weights are cast
    back to the working dtype.

    Differences from Hypformer
    --------------------------
    - **Temperature parameterization.** Hypformer divides by a raw learnable ``scale``.
      Nothing keeps it positive: an optimizer step can drive it to 0 or below, and a
      negative value flips the softmax so each query attends to its farthest keys. Here
      the parameter is ``log_tau`` and ``tau = exp(log_tau)`` is positive for any
      parameter value. The init is Hypformer's, ``tau = sqrt(out_dim - 1)`` (the
      square root of the per-head spatial width), unless ``init_tau`` is given.
    - **No score bias.** Hypformer adds one learnable scalar to every score. A constant
      shared by all keys of a row cancels in the softmax, so that parameter changes
      nothing and its gradient is exactly zero; it is omitted.
    - **Curvature constant.** Hypformer writes ``2 + 2<Q,K>_L``, the ``c = 1`` form;
      here it is ``2/c``. The constant cancels in the softmax as well, so the weights
      are the same, but the score is the scaled negative squared distance for any ``c``.

    Float32 score floor
    -------------------
    The score contains ``<Q,K>_L = -Q_0 K_0 + <Q_s, K_s>``, a difference of two
    Minkowski terms each of size ``cosh(a_q) cosh(a_k) / c`` — writing
    ``a = sqrt(c) d`` for the geodesic radius of a point in nats — whose O(1)
    difference is the only part the softmax sees. Unlike the other cancellations in
    the library this one has **no GEMM-compatible cancellation-free spelling**: any
    matrix product of the ambient coordinates returns the Gram matrix to absolute
    ``eps``, so the angular term alone already carries an error of
    ``eps sinh(a_q) sinh(a_k) / c``, the same order as the literal form. The absolute
    error on one score is therefore of the size

        eps * cosh(a_q) * cosh(a_k) / (c * tau)

    (a typical score is off by about this much, the worst ones by up to 6 times it), which
    with float32's ``eps ≈ 1.19e-7`` (``c = 1``, ``tau = 1``) is about 4.8e-3 at
    ``a = 6``, 0.26 at ``a = 8`` and 2.0 at ``a = 9``. The default
    ``tau = sqrt(out_dim - 1)`` divides these numbers by ``tau``, but it divides the
    score spread by the same factor, so the radius where the error overtakes the
    spread does not move: from ``a ≈ 8`` the error exceeds the score spread the
    softmax is meant to resolve, and the weights are wrong while staying perfectly
    finite. Three remedies, cheapest first: keep the
    radius down (a :class:`HyperboloidGyroRMSNorm` in front of the layer), use a
    smaller ``c``, or pass ``score_dtype=jnp.float64`` to run the score computation as
    a float64 island. The island casts only the spatial parts of the queries and keys
    and rebuilds both time coordinates from them in float64, so its scores are those of
    a float64 layer fed the same float32 spatial coordinates; what is left is the cost
    of storing the spatial part in float32, far below the cancellation. Measured
    against a float64 layer on the unrounded points (``c = 1``, ``tau = 1``, 16
    spatial dimensions, 12 tokens, query and key clouds at scaled radius ``a`` whose
    directions lie within about ``8/sinh(a)`` of each other, worst of three draws),
    the largest score error at ``a = 4 / 8 / 12`` is 3.8e-4 / 1.1 / 4.2e3 by default
    and 1.1e-5 / 4.9e-4 / 2.7e-2 with the island, and the largest attention-weight
    error 7.5e-5 / 0.21 / 1.0 against 9.4e-7 / 3.4e-5 / 1.7e-3; other draws move
    these maxima by up to a factor of 2. The value aggregation stays in the working
    dtype and follows ``centroid_form``: in self-attention at ``a = 8`` and ``a = 12``, with
    ``centroid_form="variance"``, the island's float32 output
    lies 1.2e-4 and 7.7e-3 nats from the float64 output, against 6e-4 to 1e-2
    (depending on the draw) and 4.2 without the island. The exact pairwise polar-frame
    evaluation, which would remove the cancellation in float32, is O(N·M·D) in memory
    and is not implemented here.

    Centroid form
    -------------
    Each head aggregates its values with :func:`hyperboloid_midpoint` in
    ``centroid_form=centroid_form``. ``"gemm"`` (the default since 1.7.0) normalizes
    ``h = sum_m w_m v_m`` by ``c (h_0^2 - ||h_s||^2)``, floored at its exact lower bound: one
    GEMM plus ``O(N)`` work per head. ``"variance"`` (the default before 1.7.0) is the
    cancellation-free direct variance, accurate to the storage floor, at the cost of an
    elementwise ``(B, H, N, M, D)`` intermediate: ``O(N M D)`` work outside the GEMMs, held in
    memory where XLA does not fuse it away. Float32, batch 8, 8 heads of width 64, ``"gemm"`` on
    the 1.7 tree against ``"variance"`` on the 1.6.0 tree. On the CPU, both rows from one
    interleaved timing run, ``"gemm"`` takes 0.15x the forward time and 0.29x the
    forward+backward time of ``"variance"`` at ``N = 128`` and 0.12x and 0.21x at ``N = 512``,
    with compiled temporaries 312 -> 50 MiB and 4705 -> 473 MiB for forward+backward. On an
    A100 the two rows come from one timing campaign but from different jobs: at ``N = 128`` two
    jobs on the same node (3 pairs; the forward+backward pair ratios spread from 0.60 to 0.89),
    at ``N = 1024`` two jobs on two different A100 nodes, so the difference between the cards is
    not measured. There ``"gemm"`` takes about 0.63x forward and forward+backward at
    ``N = 128``, and about 0.24x forward and 0.37x forward+backward at ``N = 1024`` (XLA's
    compiled temporaries 1428 -> 882 MiB).

    The price of ``"gemm"`` is cancellation in the normalizer, relative error up to
    ``eps cosh^2(a)`` at value radius ``a``; it depends on the values' radius alone, not on the
    scores. Float32 output against a float64 run of the same layer on the same stored input
    (batch 8, 128 tokens, 8 heads of width 64, inputs at scaled radius ``a`` with spread
    directions, values at about ``a + 0.35``), median geodesic error, worst of three seeds:
    ``"gemm"`` 4.2e-8 / 2.4e-5 / 5.1e-4 / 2.1e-2 / 0.18 at ``a = 2 / 4 / 6 / 8 / 10``, against
    1.1e-6 or less for ``"variance"`` (inputs with spread directions; 3.2e-6 or less with
    directions within 0.1 rad). Pass ``centroid_form="variance"`` when the values go past ``a ≈ 6`` in
    float32, together with ``score_dtype`` (whose island covers the scores only), or for the
    aggregation of 1.6 and earlier bit for bit (its far-value accuracy is pinned by
    ``test_full_attention_aggregates_far_values_accurately`` and its per-head-ray sibling).

    The average over heads (a midpoint of the ``H`` head aggregates of each token) always
    uses the variance form: its intermediate is ``(B, N, H, D)``, the size of the layer's
    input, so the GEMM form would save next to nothing (measured: 0.7 s of compile, under
    2 % of the step) and would cancel when the head aggregates lie close together.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (``d_in + 1``).
    out_dim : int
        Ambient output dimension (``d_out + 1``); every head works in ``out_dim`` coordinates.
    num_heads : int
        Number of attention heads.
    init_scale : float or None
        Uniform init bound forwarded to the :class:`HyperboloidHTCLinear` projections;
        ``None`` resolves to their fan-in-aware default ``sqrt(3 / in_dim)`` (default: None).
    eps : float
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; ``None`` (the default) is the input's dtype. The
        parameters are cast to the compute dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    score_dtype : DTypeLike or None
        When set, the spatial parts of the queries and keys are cast to this dtype, both
        time coordinates are rebuilt from them in this dtype at the attention curvature,
        and the Lorentzian similarity and the ``(2/c + 2<Q,K>_L) / tau`` score are
        computed in it; the scores are then cast to the softmax dtype (the working dtype,
        promoted to at least float32) before the softmax. With ``jnp.float64`` this is an
        opt-in float64 island against the floor above: the scores equal a float64
        layer's on the same stored spatial coordinates, and at ``a = 8`` the largest
        attention-weight error drops from 0.21 to 3.4e-5 (see "Float32 score floor").
        The island covers the scores only, not the value aggregation: at large radius pair it
        with ``centroid_form="variance"``, because the ``"gemm"`` centroid cancels there (median
        output error 2.1e-2 at ``a = 8`` in float32; see "Centroid form").
        ``jnp.float64`` needs ``jax.config.update("jax_enable_x64", True)``; without it
        JAX computes in float32. ``None`` (the default) computes the similarity from the
        stored points in the working dtype and the rest of the score in at least float32.
    centroid_form : {"variance", "gemm"}
        ``centroid_form`` of the per-head :func:`hyperboloid_midpoint` that aggregates the values
        (default: ``"gemm"`` since 1.7.0; ``"variance"`` gives the aggregation of earlier
        releases, bit for bit, and stays accurate for far values); see "Centroid form".
    init_tau : float or None
        Initial score temperature ``tau`` (must be positive; stored as
        ``log(init_tau)``). ``None`` (the default) is Hypformer's
        ``sqrt(out_dim - 1)``. ``init_tau=1.0`` gives the attention of earlier releases
        at init (their ``scale = 1``, ``attn_bias = 0``) up to the ``+ eps`` their
        divisor carried; ``init_tau=1.0 + eps`` matches it to rounding (bit for bit at
        ``c = 1``).
    rngs : nnx.Rngs
        Random number generators.

    Attributes
    ----------
    log_tau : nnx.Param
        Scalar log temperature, init ``log(init_tau)``; the score temperature is
        ``tau = exp(log_tau)``.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        rngs: nnx.Rngs,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        score_dtype: DTypeLike | None = None,
        centroid_form: Literal["variance", "gemm"] = "gemm",
        init_tau: float | None = None,
    ):
        if centroid_form not in ("variance", "gemm"):
            raise ValueError(f"centroid_form must be 'variance' or 'gemm', got {centroid_form!r}")
        tau = init_tau if init_tau is not None else math.sqrt(out_dim - 1)  # sqrt of the per-head spatial width
        if not tau > 0.0:
            raise ValueError(f"init_tau must be positive, got {init_tau}")
        super().__init__(
            in_dim=in_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            rngs=rngs,
            init_scale=init_scale,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.score_dtype = score_dtype
        self.centroid_form: Literal["variance", "gemm"] = centroid_form
        # tau = exp(log_tau) > 0 for any parameter value (Hypformer learns a raw scale; class docstring).
        self.log_tau = nnx.Param(jnp.asarray(math.log(tau), dtype=param_dtype))

    def _attention_scores(
        self,
        query_BNHA: Float[Array, "B N H A"],
        key_BNHA: Float[Array, "B N H A"],
        c: float,
        causal: bool,
    ) -> Float[Array, "B N H M"]:
        """Masked scores ``(2/c + 2<Q,K>_L) / tau``, the negative squared distance over ``tau``.

        Carries the float32 score floor documented on the class: the absolute error on
        a score is ``eps * cosh(a_q) * cosh(a_k) / (c * tau)``, which crosses the
        softmax's resolution around a geodesic radius of ``sqrt(c) d ≈ 8``. With
        ``self.score_dtype`` set, the time coordinates are rebuilt in that dtype from the
        cast spatial parts, and the two einsums and the constant / ``tau`` /
        causal-mask arithmetic run in that dtype; with ``score_dtype=None`` the einsums
        run in the working dtype and the arithmetic after them in at least float32. The
        scores are returned in that arithmetic dtype.
        """
        score_dtype = self.score_dtype
        if score_dtype is not None:
            # Only the spatial parts are cast; both time coordinates are rebuilt from them in
            # `score_dtype` at the scores' curvature. The stored time coordinate is already rounded
            # in the working dtype (it sits off the sheet by its own rounding), and casting it
            # would carry that error into the cancelling difference below.
            query_BNHA = spatial_to_hyperboloid(query_BNHA[..., 1:].astype(score_dtype), c, eps=self.eps)  # (B, N, H, A)
            key_BNHA = spatial_to_hyperboloid(key_BNHA[..., 1:].astype(score_dtype), c, eps=self.eps)  # (B, M, H, A)

        # Pairwise Lorentzian similarity: <Q,K>_L = -Q_0 K_0 + Q_s · K_s
        # This is the exact cancellation `_polar_frame` was written to avoid, with both halves
        # produced by a matmul — under TF32 the subtraction would amplify a ~1e-3 relative input
        # error instead of float32's ~1e-7. Both dots are therefore pinned HIGHEST: this is the
        # site that rewards it most (see hyperbolix.utils.precision).
        lorentz_inner_BNHM = -jnp.einsum(
            "bnha,bmha->bnhm", query_BNHA[..., 0:1], key_BNHA[..., 0:1], precision=MATMUL_PRECISION
        ) + jnp.einsum("bnhd,bmhd->bnhm", query_BNHA[..., 1:], key_BNHA[..., 1:], precision=MATMUL_PRECISION)  # (B, N, H, M)
        # Constant, temperature and mask run in at least float32, as in HyperboloidMLA; this changes
        # only bfloat16/float16 inputs, and the float64 island stays float64. The scalar parameter
        # is cast to this dtype so its storage dtype (param_dtype) does not drag the scores along.
        arith_dtype = jnp.promote_types(lorentz_inner_BNHM.dtype, jnp.float32)
        lorentz_inner_BNHM = lorentz_inner_BNHM.astype(arith_dtype)
        inv_c = jnp.asarray(1.0, dtype=arith_dtype) / jnp.asarray(c, dtype=arith_dtype)
        tau = jnp.exp(self.log_tau[...].astype(arith_dtype))
        # No score bias: Hypformer's `+ self.bias` is one scalar for every key and cancels in the softmax.
        scores_BNHM = (2.0 * inv_c + 2.0 * lorentz_inner_BNHM) / tau  # (B, N, H, M)
        if causal:
            N = scores_BNHM.shape[1]
            mask_NM = jnp.tril(jnp.ones((N, N), dtype=jnp.bool_))  # (N, N)
            scores_BNHM = jnp.where(mask_NM[None, :, None, :], scores_BNHM, jnp.asarray(_MASK_FILL, dtype=arith_dtype))
        return scores_BNHM

    def _attention_weights(
        self,
        query_BNHA: Float[Array, "B N H A"],
        key_BNHA: Float[Array, "B N H A"],
        c: float,
        causal: bool,
    ) -> Float[Array, "B N H M"]:
        """Softmax weights of :meth:`_attention_scores`, in the working dtype.

        The softmax runs in the working dtype promoted to at least float32 (the float64
        island's scores are cast down to it first), and the weights are cast back to the
        working dtype. For float32 and float64 inputs that is the working dtype throughout.
        """
        work_dtype = query_BNHA.dtype
        softmax_dtype = jnp.promote_types(work_dtype, jnp.float32)
        scores_BNHM = self._attention_scores(query_BNHA, key_BNHA, c, causal).astype(softmax_dtype)
        return jax.nn.softmax(scores_BNHM, axis=-1).astype(work_dtype)  # (B, N, H, M)

    def _attend(self, query_BNHA, key_BNHA, value_BNHA, c_attn, c_out, causal):
        eps = self.eps
        B, N, H, _A = value_BNHA.shape

        # 1. Pairwise Lorentzian similarity → softmax weights
        attn_weights_BNHM = self._attention_weights(query_BNHA, key_BNHA, c_attn, causal)  # (B, N, H, M)

        # 2. Weighted Lorentzian midpoint per head
        #    Transpose to (B, H, ...) layout for hyperboloid_midpoint which expects (..., M, A) and (..., N, M)
        value_BHMA = jnp.transpose(value_BNHA, (0, 2, 1, 3))  # (B, H, M, A)
        attn_weights_BHNM = jnp.transpose(attn_weights_BNHM, (0, 2, 1, 3))  # (B, H, N, M)
        # (B, H, N, A)
        midpoint_BHNA = hyperboloid_midpoint(value_BHMA, attn_weights_BHNM, c_attn, eps=eps, centroid_form=self.centroid_form)
        midpoint_BNHA = jnp.transpose(midpoint_BHNA, (0, 2, 1, 3))  # (B, N, H, A)

        # 3. Average heads via Lorentzian midpoint (uniform weights). Always the variance form: its
        #    (B, N, 1, H, D) intermediate is the size of the input, and the GEMM form would cancel
        #    when the H head aggregates of a token lie close together (class docstring).
        uniform_BN1H = jnp.ones((B, N, 1, H), dtype=midpoint_BNHA.dtype) / H
        averaged_BN1A = hyperboloid_midpoint(midpoint_BNHA, uniform_BN1H, c_attn, eps=eps)  # (B, N, 1, A)
        output_BNA = averaged_BN1A.squeeze(axis=2)  # (B, N, A)

        # 4. Curvature change via spatial rescaling + time reconstruction
        output_spatial_BND = output_BNA[..., 1:]  # (B, N, D)
        return spatial_to_hyperboloid(output_spatial_BND, c_attn, c_out=c_out, eps=eps)  # (B, N, A)
