"""Hyperbolic attention on the hyperboloid: Hypformer's linear, softmax and full attention.

The linear and full variants follow Hypformer's official PyTorch code; the code has no softmax
variant.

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
Hyperbolic Space", KDD 2024 (arXiv:2407.01290).
"""

import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.utils.math_utils import floor_at, safe_norm
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import _cast_params_to_input_dtype, init_dtype
from .hyperboloid_core import hyperboloid_midpoint, spatial_to_hyperboloid
from .hyperboloid_linear import HyperboloidHTCLinear

# Masked-score fill, the value HyperboloidMLA uses. Finite, so a fully masked row softmaxes to a
# finite uniform row instead of NaN; written in the (at least float32) score dtype, where it is representable.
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
    """Norm-preserving focus function of Hypformer (Eq. 19).

    Computes ``s^p * ||s|| / ||s^p||`` with ``s = (relu(x) + eps) / (|t| + eps)``, the power taken
    elementwise and both norms plain Euclidean norms, as in Hypformer's ``fp``: the output keeps
    the norm of ``s`` and, for ``p > 1``, concentrates its mass on the largest coordinates. It is
    ``phi(relu(x) + eps) / (|t| + eps)`` with ``phi`` independent of the temperature ``t``, so ``t``
    cancels in a linear-attention kernel ratio; ``HyperboloidLinearAttention`` therefore passes
    ``t = 1``.

    Parameters
    ----------
    x : Array, shape (..., D)
        Input spatial features.
    temperature : scalar Array
        Temperature ``t``. ``|t| + eps`` is formed in float32 (float64 for a float64 ``x``) and
        rounded to ``x``'s dtype, so the result does not depend on ``jax_enable_x64``.
    power : float
        Sharpening exponent (``p > 1`` concentrates mass).
    eps : float, optional
        Added to the ReLU and to ``|t|`` (default: 1e-7), which keeps every coordinate of ``s``
        positive. Hypformer uses 1e-6.

    Returns
    -------
    Array, shape (..., D)
        Focus-transformed features with ``||output|| ≈ ||relu(x)/|t|||``.
    """
    x_D = x
    # Everything runs in at least float32, as in `_kernel_ratio`: in float16, `s^p` of a coordinate
    # with no positive part underflows to 0, and float16's smallest normal would act as an additive
    # `eps`. For float32 and float64 the casts are no-ops. `|t| + eps` is formed on an array of
    # init_dtype(x.dtype): a JAX op on a Python-float temperature would run in float64 under x64.
    ratio_dtype = jnp.promote_types(x_D.dtype, jnp.float32)
    denom = (jnp.abs(jnp.asarray(temperature, dtype=init_dtype(x_D.dtype))) + eps).astype(ratio_dtype)  # scalar
    scaled_relu_D = (jax.nn.relu(x_D.astype(ratio_dtype)) + eps) / denom  # (..., D)
    sharpened_D = scaled_relu_D**power  # (..., D)

    # Plain norms, as Hypformer's `fp`. Do not add `eps` under the root: it floors `||s^p||` at
    # `sqrt(eps)` and shrinks a token with small features far below `||s||`, which is the norm the
    # ratio exists to keep. `safe_norm` rescales by a power of two before squaring, so the sum of
    # `2p`-th powers overflows or underflows only where `s^p` itself does. The floor at the smallest
    # normal number acts only where `s^p` underflowed.
    tiny = jnp.asarray(jnp.finfo(ratio_dtype).tiny, dtype=ratio_dtype)
    norm_scaled = safe_norm(scaled_relu_D)[..., None]  # (..., 1)
    norm_sharpened = floor_at(safe_norm(sharpened_D), tiny)[..., None]  # (..., 1)

    return ((norm_scaled / norm_sharpened) * sharpened_D).astype(x_D.dtype)  # (..., D)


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
    """Shared base of the Hypformer attention variants: per-head projections and ``__call__``.

    Projects the input to per-head queries, keys and values with ``HyperboloidHTCLinear`` and
    hands them to the subclass's ``_attend``.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (``d_in + 1``).
    out_dim : int
        Ambient output dimension (``d_out + 1``); every head works in ``out_dim`` coordinates.
    num_heads : int
        Number of attention heads.
    init_scale : float or None
        Uniform init bound of the ``HyperboloidHTCLinear`` projections; ``None`` (the default) is
        their fan-in default ``sqrt(3 / in_dim)``.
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
    """Hypformer's hyperbolic linear attention with the focus function (Eq. 14-19), ``O(N)`` in length.

    Each head works on the spatial parts of its queries, keys and values. With ``φ`` the focus
    function (``focus_transform``) applied to queries and keys, the head output is the kernel ratio
    ``φ(Q) (φ(K)^T V) / φ(Q) (φ(K)^T 1)``, or with ``causal=True`` its prefix-sum form. A spatial
    residual ``ψ(V)`` (one ``nnx.Linear`` shared by the heads) is added, the heads are averaged,
    and the spatial part is scaled to curvature ``c_out`` and given its time coordinate (Eq. 18).

    Two differences from Hypformer. The focus temperature is omitted: it scales ``φ(Q)`` and
    ``φ(K)`` alike and cancels in the ratio, so the layer uses ``t = 1``.
    The denominator is floored at the smallest normal number (of at least float32) instead of
    getting Hypformer's additive ``1e-6``, which zeroes a head whose query has a spatial part
    ``≤ 0`` instead of returning its attention average. With ``causal=True`` in bfloat16 or
    float16, the running sums are carried in at least float32, so their rounding error does not
    grow along the sequence.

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
        Uniform init bound of the ``HyperboloidHTCLinear`` projections; ``None`` (the default) is
        their fan-in default ``sqrt(3 / in_dim)``.
    eps : float
        Added to the ReLU in ``focus_transform`` (Hypformer uses 1e-6) and passed to
        ``spatial_to_hyperboloid`` (default: 1e-7).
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
        # Spatial residual ψ: D → D, shared by the heads. Pinned HIGHEST like the aggregate it is added
        # to: at TF32 the GPU eager-vs-jit and causal shape-invariance tests fail even with every
        # attention einsum pinned. Parameters cast to the input dtype, so a bfloat16 input stays bfloat16.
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

        # 1. Spatial parts; focus on query and key, not value.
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

            # S and z accumulate in at least float32: a bfloat16/float16 carry rounds the whole prefix sum
            # at every step, and that error grows with the sequence. Keys, values and queries are cast up,
            # the ratio back to the working dtype; for float32 and float64 every cast is a no-op.
            work_dtype = focused_key_BNHD.dtype
            carry_dtype = jnp.promote_types(work_dtype, jnp.float32)
            fq_NBHD, fk_NBHD, fv_NBHD = (t.astype(carry_dtype) for t in (fq_NBHD, fk_NBHD, fv_NBHD))

            def scan_step(carry, inputs):
                S_BHDE, z_BHD = carry
                k_BHD, v_BHD = inputs
                # Pinned HIGHEST: the outer product accumulates over the prefix, so a TF32 rounding of
                # each term compounds along the scan into the ratio below.
                S_BHDE = S_BHDE + jnp.einsum("bhd,bhe->bhde", k_BHD, v_BHD, precision=MATMUL_PRECISION)
                z_BHD = z_BHD + k_BHD
                return (S_BHDE, z_BHD), (S_BHDE, z_BHD)

            init_S = jnp.zeros((B_size, H, D, D), dtype=carry_dtype)
            init_z = jnp.zeros((B_size, H, D), dtype=carry_dtype)
            _, (S_cum_NBHDE, z_cum_NBHD) = jax.lax.scan(scan_step, (init_S, init_z), (fk_NBHD, fv_NBHD))

            # output_n = Q_n @ S_n / (Q_n @ z_n), pinned HIGHEST: no future leakage and a first token
            # attending to itself alone are exact identities that TF32 breaks.
            num_NBHD = jnp.einsum("nbhd,nbhde->nbhe", fq_NBHD, S_cum_NBHDE, precision=MATMUL_PRECISION)  # (N, B, H, D)
            den_NBH1 = jnp.einsum("nbhd,nbhd->nbh", fq_NBHD, z_cum_NBHD, precision=MATMUL_PRECISION)[..., None]  # (N, B, H, 1)
            ratio_NBHD = _kernel_ratio(num_NBHD, den_NBH1).astype(work_dtype)  # (N, B, H, D)
            output_spatial_BNHD = jnp.transpose(ratio_NBHD, (1, 0, 2, 3))  # (B, N, H, D)
        else:
            # 2. Bidirectional linear attention via kernel trick: φ(Q)(φ(K)^T V) / φ(Q)(φ(K)^T 1)
            # All three pinned HIGHEST: without a normalized attention matrix, a TF32 error on either
            # sum shows up undamped in the ratio.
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
    """Softmax attention on the spatial parts of hyperboloid points, ``O(N^2)`` in length.

    Each head computes ``softmax(Q_s K_s^T / sqrt(D)) V_s`` on the spatial parts of its queries,
    keys and values; as in ``HyperboloidLinearAttention``, the residual ``ψ(V_s)`` is added, the
    heads are averaged and the result is mapped to curvature ``c_out``. Hypformer's code has no
    softmax variant. The scores are scaled, masked and softmaxed in at least float32, and the
    weights are cast back to the working dtype.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (``d_in + 1``).
    out_dim : int
        Ambient output dimension (``d_out + 1``); every head works in ``out_dim`` coordinates.
    num_heads : int
        Number of attention heads.
    init_scale : float or None
        Uniform init bound of the ``HyperboloidHTCLinear`` projections; ``None`` (the default) is
        their fan-in default ``sqrt(3 / in_dim)``.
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
        # Spatial residual ψ: D → D, shared by the heads. Pinned HIGHEST like the aggregate it is added
        # to: at TF32 the GPU eager-vs-jit and causal shape-invariance tests fail even with every
        # attention einsum pinned. Parameters cast to the input dtype, so a bfloat16 input stays bfloat16.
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
        run in the promoted dtype.
        """
        head_dim = query_spatial_BNHD.shape[-1]
        # Both einsums of this layer pinned HIGHEST: the softmax turns a TF32 score error of ~1e-3
        # into visibly wrong weights, and the masked-position identities must be exact.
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
        """Softmax weights of ``_attention_scores``, computed in at least float32 and cast to the working dtype."""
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
    """Hypformer's full Lorentzian attention: Lorentzian scores, midpoint aggregation, ``O(N^2)``.

    Each head scores a query ``Q`` against a key ``K`` by the negative squared Lorentzian distance
    over a learnable temperature ``tau`` shared by all heads,

        score(Q, K) = (2/c + 2 <Q, K>_L) / tau = -d_L^2(Q, K) / tau,

    and aggregates its values with the weighted Lorentzian midpoint (``hyperboloid_midpoint``)
    under the softmax of the scores. The heads are averaged with the ``"variance"`` midpoint, whose
    ``(B, N, H, D)`` intermediate is the size of the input, and the result is mapped to curvature
    ``c_out``. Scores are masked and softmaxed in at least float32, and the weights are cast back
    to the working dtype.

    Three differences from Hypformer. The temperature is ``tau = exp(log_tau)``, positive for any
    parameter value, where an optimizer step can drive Hypformer's raw learnable scale to 0 or
    below, and a negative scale flips the softmax so each query attends to its farthest keys.
    Hypformer's score bias, one scalar for every key, cancels in the
    softmax and is omitted. The constant is ``2/c`` where Hypformer writes the ``c = 1`` value 2;
    the weights are the same, but the score is the scaled negative squared distance for any ``c``.

    In float32 a score is off by about ``eps cosh(a_q) cosh(a_k) / (c tau)``, with ``a`` the scaled
    radius ``sqrt(c) d(0, x)`` of a query or key, because ``<Q, K>_L`` subtracts two terms of size
    ``cosh(a_q) cosh(a_k) / c``. From ``a ≈ 8`` the weights are wrong but finite. Keep the radius
    down (``HyperboloidGyroRMSNorm``), use a smaller ``c``, or pass ``score_dtype=jnp.float64``; see
    ``docs/user-guide/numerical-stability/limits-by-layer.md#attention``.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (``d_in + 1``).
    out_dim : int
        Ambient output dimension (``d_out + 1``); every head works in ``out_dim`` coordinates.
    num_heads : int
        Number of attention heads.
    init_scale : float or None
        Uniform init bound of the ``HyperboloidHTCLinear`` projections; ``None`` (the default) is
        their fan-in default ``sqrt(3 / in_dim)``.
    eps : float
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; ``None`` (the default) is the input's dtype. The
        parameters are cast to the compute dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    score_dtype : DTypeLike or None
        Dtype in which both time coordinates are rebuilt from the spatial parts of the queries and
        keys, at the attention curvature, and the scores are computed; they are then cast to the
        softmax dtype. ``None`` (the default) computes the similarity in the working dtype and the
        rest of the score in at least float32. ``jnp.float64`` (with ``jax_enable_x64``) removes the
        float32 score cancellation but not the value aggregation's: pair it with
        ``centroid_form="variance"`` at large radius.
    centroid_form : {"variance", "gemm"}
        How ``hyperboloid_midpoint`` aggregates each head's values (default: ``"gemm"``). ``"gemm"``
        normalizes ``h = sum_m w_m v_m`` by ``c (h_0^2 - ||h_s||^2)``, one matrix product per head,
        with relative error up to ``eps cosh^2(a)`` at value radius ``a``, whatever the scores.
        ``"variance"`` is cancellation-free and builds a ``(B, H, N, M, D)`` intermediate; use it
        when values pass ``a ≈ 6`` in float32.
    init_tau : float or None
        Initial temperature, positive, stored as ``log_tau = log(init_tau)``. ``None`` (the
        default) uses Hypformer's ``sqrt(out_dim - 1)``.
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
        # tau = exp(log_tau) > 0 for any parameter value (class docstring).
        self.log_tau = nnx.Param(jnp.asarray(math.log(tau), dtype=param_dtype))

    def _attention_scores(
        self,
        query_BNHA: Float[Array, "B N H A"],
        key_BNHA: Float[Array, "B N H A"],
        c: float,
        causal: bool,
    ) -> Float[Array, "B N H M"]:
        """Masked scores ``(2/c + 2<Q,K>_L) / tau``, the negative squared distance over ``tau``.

        With ``self.score_dtype`` set, the time coordinates are rebuilt in that dtype from the
        cast spatial parts, and the two einsums and the constant, ``tau`` and causal-mask
        arithmetic run in it; with ``score_dtype=None`` the einsums run in the working dtype and
        the arithmetic after them in at least float32. The scores are returned in that
        arithmetic dtype.
        """
        score_dtype = self.score_dtype
        if score_dtype is not None:
            # Only the spatial parts are cast; both time coordinates are rebuilt from them in
            # `score_dtype` at the scores' curvature. The stored time coordinate is already rounded
            # in the working dtype (it sits off the sheet by its own rounding), and casting it
            # would carry that error into the cancelling difference below.
            query_BNHA = spatial_to_hyperboloid(query_BNHA[..., 1:].astype(score_dtype), c, eps=self.eps)  # (B, N, H, A)
            key_BNHA = spatial_to_hyperboloid(key_BNHA[..., 1:].astype(score_dtype), c, eps=self.eps)  # (B, M, H, A)

        # <Q,K>_L = -Q_0 K_0 + Q_s · K_s. Both halves come from a matmul and cancel, so TF32 would leave
        # a ~1e-3 relative input error in the difference instead of float32's ~1e-7: pinned HIGHEST.
        lorentz_inner_BNHM = -jnp.einsum(
            "bnha,bmha->bnhm", query_BNHA[..., 0:1], key_BNHA[..., 0:1], precision=MATMUL_PRECISION
        ) + jnp.einsum("bnhd,bmhd->bnhm", query_BNHA[..., 1:], key_BNHA[..., 1:], precision=MATMUL_PRECISION)  # (B, N, H, M)
        # Constant, temperature and mask in at least float32 (float64 scores stay float64). The scalar
        # parameter is cast to this dtype, so its storage dtype does not drag the scores along.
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
        """Softmax weights of ``_attention_scores``, in the working dtype.

        The softmax runs in the working dtype promoted to at least float32 (float64 scores are cast
        down to it first), and the weights are cast back to the working dtype.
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
        #    when the H head aggregates of a token lie close together.
        uniform_BN1H = jnp.ones((B, N, 1, H), dtype=midpoint_BNHA.dtype) / H
        averaged_BN1A = hyperboloid_midpoint(midpoint_BNHA, uniform_BN1H, c_attn, eps=eps)  # (B, N, 1, A)
        output_BNA = averaged_BN1A.squeeze(axis=2)  # (B, N, A)

        # 4. Curvature change via spatial rescaling + time reconstruction
        output_spatial_BND = output_BNA[..., 1:]  # (B, N, D)
        return spatial_to_hyperboloid(output_spatial_BND, c_attn, c_out=c_out, eps=eps)  # (B, N, A)
