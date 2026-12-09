"""Hyperbolic multi-head latent attention (HMLA) from HELM.

:class:`HyperboloidMLA` is the attention block of HELM (He et al. 2025): DeepSeek-style multi-head
latent attention moved onto the hyperboloid. Keys and values are decompressed from one low-rank
latent point per token, the queries and keys carry a decoupled HOPE-rotated slice, the score is
the negative squared Lorentzian distance, and each head aggregates its values with the weighted
Lorentzian centroid.

Dimension key
-------------
B : batch size
S : query positions
T : key/value positions (``T = S``; self-attention)
H : number of heads
A : model ambient dimension (``dim``)
O : model spatial dimension (``dim - 1``)
R : key/value latent rank (``kv_lora_rank``, spatial)
N : non-rotated query/key dimension per head (``qk_nope_head_dim``, spatial)
P : rotated query/key spatial dimension per head (``qk_rope_head_dim - 1``)
K : query/key spatial dimension per head (``N + P``)
L : query/key ambient dimension per head (``K + 1 = qk_nope_head_dim + qk_rope_head_dim``)
V : value spatial dimension per head (``v_head_dim - 1``)
W : value ambient dimension per head (``V + 1 = v_head_dim``)
F : flattened head outputs (``H * W``)
X : flattened query spatial coordinates (``H * K``)
Y : latent plus shared rotated key, spatial (``R + P``)
Z : latent point, ambient (``R + 1``)
U : key/value decompression width per head, spatial (``N + V``)
G : flattened key/value decompression (``H * U``)

References
----------
He et al., "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts", 2025
(arXiv:2505.24722).
"""

import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Bool, Float, Int

from hyperbolix.utils.precision import MATMUL_PRECISION

from .hyperboloid_core import hyperboloid_midpoint, spatial_to_hyperboloid
from .hyperboloid_linear import HyperboloidHTCLinear
from .hyperboloid_positional import hope_rotate_space
from .hyperboloid_regularization import HyperboloidHRCRMSNorm

# HELM's masked_fill value. Finite, so a fully masked row softmaxes to a finite uniform row
# instead of NaN; it is added in the (at least float32) softmax dtype, where it is representable.
_MASK_FILL = -1e18


def _helm_xavier_bound(in_features: int, out_features: int) -> float:
    """HELM ``LorentzLinear`` init bound: Xavier-uniform with gain ``sqrt(2)``.

    ``gain * sqrt(6 / (fan_in + fan_out)) = sqrt(12 / (in_features + out_features))``, with
    ``in_features`` the ambient input width and ``out_features`` the spatial output width, the
    fan-in/fan-out of HELM's ``nn.Linear(in_features, out_features)``.
    """
    return math.sqrt(12.0 / (in_features + out_features))


class HyperboloidMLA(nnx.Module):
    """Hyperbolic multi-head latent attention (HMLA, HELM's ``LorentzMLA``).

    Forward pass, for input points ``x`` on the hyperboloid ``<x, x>_L = -1/c``:

    1. ``q = wq(x)`` (spatial, ``H * K`` wide), split per head into ``q_nope`` (``N``) and
       ``q_pe`` (``P``); ``q_pe`` is HOPE-rotated.
    2. ``wkv_a(x)`` (spatial, ``R + P`` wide) is split into the latent ``(R,)`` and one ``k_pe``
       ``(P,)`` per token, shared by all heads and HOPE-rotated.
    3. The latent is RMS-normalized and given a time coordinate (``HyperboloidHRCRMSNorm``, spatial input),
       then ``wkv_b`` decompresses it into ``k_nope`` (``N``) and the value space (``V``) per head.
    4. ``q = [q_nope, q_pe]``, ``k = [k_nope, k_pe]`` and ``v`` get their time coordinates
       rebuilt from the hyperboloid constraint (HELM's "Lorentz concatenation").
    5. Scores ``(2/c + 2 <q, k>_L) / tau`` -- the negative squared Lorentzian distance divided
       by one learnable temperature ``tau = exp(log_tau)`` shared by all heads; masked,
       softmaxed in at least float32.
    6. Each head takes the weighted Lorentzian centroid of its values (:func:`hyperboloid_midpoint`
       with ``centroid_form``; the default ``"gemm"`` is HELM's ``lorentzian_centroid``, one
       GEMM plus ``O(S)`` work per head), the per-head ambient points (time included) are
       flattened to ``(H * W,)``, and ``wo`` maps them to the output point.

    Only HELM's ``q_lora_rank = 0`` path (a direct query projection) is implemented; HELM's
    YaRN ``mscale`` adjustment of ``tau`` for extended contexts and its (commented-out) KV cache
    are not.

    Differences from the HELM code
    ------------------------------
    - **Temperature init.** HELM initializes ``tau = sqrt(H * L)`` (``L`` the ambient query/key
      head width), ``sqrt(H)`` larger than the per-head ``sqrt(L)`` of standard scaled
      dot-product attention, so its initial softmax is ``sqrt(H)`` times flatter. That is the
      default here too; ``init_tau=math.sqrt(qk_nope_head_dim + qk_rope_head_dim)`` gives the
      per-head scaling.
    - **Temperature parameterization.** HELM learns ``tau`` itself (``self.softmax_scale``, a
      raw parameter that its training script weight-decays toward 0). Nothing keeps that
      ``tau`` positive: an optimizer step can drive it to 0 or below, and a negative ``tau``
      flips the softmax so each query attends to its farthest keys. Here the parameter is
      ``log_tau`` and ``tau = exp(log_tau)``, positive for any parameter value, with the same
      ``tau`` at init. The gradient step is then relative to ``tau``, and weight decay on
      ``log_tau`` pulls ``tau`` toward 1 rather than 0.
    - **No score bias.** HELM adds one learnable scalar to every score
      (``scores / self.softmax_scale + self.bias``). A constant shared by all keys of a row
      cancels in the softmax, so that parameter changes nothing and its gradient is exactly zero;
      it is omitted.
    - **Library forms** replace HELM's clamps: the centroid is :func:`hyperboloid_midpoint`, whose
      ``eps`` floor sits on ``c |<h, h>_L|`` rather than HELM's ``1e-8`` on ``|<h, h>_L|`` and
      whose time coordinate is rebuilt from the spatial part; the other time coordinates come
      from :func:`spatial_to_hyperboloid`.
    - **Score and centroid GEMMs.** The two score GEMMs default to HIGHEST and can be lowered
      with ``score_precision``. The centroid GEMM is always HIGHEST. HELM's code runs both at
      the framework default.

    Conventions
    -----------
    - **Head dimensions** follow HELM: ``qk_nope_head_dim`` counts *spatial* coordinates, while
      ``qk_rope_head_dim`` and ``v_head_dim`` count *ambient* coordinates (their spatial widths
      are ``qk_rope_head_dim - 1`` and ``v_head_dim - 1``). A query/key head is therefore a point
      with ``qk_nope_head_dim + qk_rope_head_dim`` ambient coordinates and a value head one with
      ``v_head_dim``. ``dim`` is ambient.
    - **Curvature**: HELM's manifold parameter ``k`` has ``<x, x>_L = -k``; hyperbolix's ``c`` has
      ``<x, x>_L = -1/c``, so ``c = 1/k`` and HELM's score ``2k + 2<q, k>_L`` is
      ``2/c + 2<q, k>_L`` here.

    Float32 score floor
    -------------------
    The score is formed from GEMMs of the ambient coordinates, so it inherits the floor of
    :class:`HyperboloidFullAttention` (docs: ``numerical-stability/limits-by-layer.md#attention``):
    ``<q, k>_L = -q_0 k_0 + <q_s, k_s>`` subtracts two terms of size
    ``cosh(a_q) cosh(a_k) / c`` (``a = sqrt(c) d`` the scaled radius) to reach an O(1)
    difference. A typical score is off by about ``eps cosh(a_q) cosh(a_k) / (c tau)``, the
    worst ones by up to 6 times that. In float32 (``c = 1``, ``tau = 1``) the error reaches
    O(1) near ``a ~ 8``. A bfloat16 input runs these GEMMs in bfloat16, whose ``eps`` is
    ``2^16`` times float32's; since the error grows as ``e^(2a)``, that moves the same error
    down by ``ln(2^16) / 2 ~ 5.5`` nats of radius. The weights stay
    finite either way, just wrong. Keep the radius down, form the scores in float32 with
    ``score_dtype=jnp.float32`` (a bfloat16 forward), or run the layer in float32/float64.
    The two score GEMMs are pinned to HIGHEST by default; a lower
    ``score_precision`` (``DEFAULT``, which is TF32 on Ampere/Hopper) adds its own rounding on top
    of the cancellation described here. The measured trade-off is under ``score_precision``.

    Centroid form
    -------------
    ``centroid_form="gemm"`` (the default) normalizes ``h = sum_t w_t v_t`` by the literal
    ``c (h_0^2 - ||h_s||^2)``: one GEMM and ``O(S T)`` memory per head, like the scores. This
    is the HELM paper form of the centroid, the one HELM uses. It is the default because at LLM
    context lengths the alternative is impractical on GPU: ``centroid_form="variance"``, the cancellation-free direct variance
    of :func:`hyperboloid_midpoint`, forms an elementwise ``(B, H, S, T, v_head_dim - 1)``
    intermediate, ``O(S T D)`` work outside the GEMMs and as much memory where XLA
    materializes it (XLA:CPU does in the backward, about 100 GB in float32 at ``B = 8,
    H = 12, S = T = 2048, v_head_dim = 64``). XLA:GPU fuses it away, but that fused kernel
    took about 55 s to compile against 9 s for ``"gemm"`` at ``S = 512`` (forward plus
    backward, A100, jax 0.9.1; a forward-only jit took about 9 min against 3 s), and ptxas had
    not finished it after 10 min at ``S = 2048``.

    The price of ``"gemm"`` is cancellation in the normalizer, with relative error up to
    ``eps cosh^2(a)`` at value radius ``a`` (float32: 9e-5 at ``a = 4``, 0.27 at ``a = 8``).
    This depends on the values alone, not on the score floor above: in float32 ``"gemm"``
    loses the centroid once the values lie beyond scaled radius ``a ≈ 6``, even when the
    queries and keys sit near the origin and the scores are accurate (measured on this layer,
    values at ``a ≈ 9``: 11.4 nats from the float64 centroid, against at most 6.4e-4 for
    ``"variance"``; ``logs/2026-09-30_helm-decisions/mla_far_values_probe.out``, pinned by
    ``test_variance_centroid_aggregates_far_values_accurately``). For short sequences, or
    whenever the values can lie far out, use ``centroid_form="variance"``, which is accurate
    to the storage floor. The centroid GEMM ``h = sum_t w_t v_t`` is always HIGHEST, whatever
    ``score_precision`` says.

    Parameters
    ----------
    dim : int
        Model ambient dimension ``A`` (input and output points have ``dim`` coordinates).
    num_heads : int
        Number of attention heads ``H``.
    kv_lora_rank : int
        Spatial width ``R`` of the key/value latent.
    qk_nope_head_dim : int
        Spatial width ``N`` of the non-rotated query/key slice per head (may be 0).
    qk_rope_head_dim : int
        Ambient width of the rotated slice; its spatial width ``qk_rope_head_dim - 1`` must be
        even and positive.
    v_head_dim : int
        Ambient width ``W`` of a value head (``>= 2``).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    rope_base : float, optional
        HOPE frequency base (default: 10000.0, HELM's).
    norm_eps : float, optional
        Epsilon inside the latent RMSNorm's ``sqrt(mean(x^2) + norm_eps)`` (default: 1e-8, HELM's
        ``LorentzRMSNorm``).
    init_tau : float or None, optional
        Initial temperature ``tau`` (must be positive; stored as ``log(init_tau)``). ``None``
        (the default) is HELM's ``sqrt(num_heads * (qk_nope_head_dim + qk_rope_head_dim))``;
        see "Differences from the HELM code" for the per-head alternative.
    init_scale : float or None, optional
        Uniform init bound shared by all four projections. ``None`` (the default) gives each
        projection HELM's reference init, Xavier-uniform with gain ``sqrt(2)``:
        ``sqrt(12 / (in + out))`` with the projection's ambient input width ``in`` and spatial
        output width ``out``. All biases start at 0.
    eps : float, optional
        Numerical floor for the time rebuilds and the centroid (default: 1e-7).
    centroid_form : {"gemm", "variance"}, optional
        ``form`` of the per-head :func:`hyperboloid_midpoint` (default: ``"gemm"``, ``O(S T)``
        memory, HELM's centroid); ``"variance"`` for short sequences or far-out values. See
        "Centroid form".
    score_precision : jax.lax.PrecisionLike, optional
        Precision of the two attention-score einsums only (default: ``MATMUL_PRECISION``, i.e.
        ``jax.lax.Precision.HIGHEST``). The centroid GEMM inside :func:`hyperboloid_midpoint` stays
        HIGHEST. The Q/K/V projections (``wq``, ``wkv_a``, ``wkv_b``) and ``wo`` follow JAX's
        default regardless. See "Float32 score floor" for why the default is pinned.

        In the trained HELM-MiCE 120M model (queries and keys below scaled radius ``a = 3.9``),
        ``DEFAULT`` (TF32 on an A100) raised the worst-token output error from 0.017 to 0.035
        nats and cut the layer's forward plus backward time to 0.74x at 4 x 2,048 tokens. So
        ``DEFAULT`` is a reasonable choice while queries and keys stay below about ``a = 4``;
        past that, keep the pin. Measurement and the growth with radius are in the docs:
        ``numerical-stability/limits-by-layer.md#attention``.
    score_dtype : DTypeLike or None, optional
        Dtype the attention scores are formed in (default: None, the working dtype). When set,
        the spatial parts of the queries and keys are cast to it, both time coordinates are
        rebuilt from them in it, and the two score einsums and the ``(2/c + 2 <q, k>_L) / tau``
        arithmetic run in it (promoted to at least float32); the scores are then cast to the
        softmax dtype (the working dtype promoted to at least float32) and the attention weights
        to the working dtype, so the rest of the layer is unchanged. Meant for bfloat16 training:
        a bfloat16 forward rounds the stored time coordinates and both einsum outputs to bfloat16
        before ``-q_0 k_0 + <q_s, k_s>`` cancels, so a score is off by about
        ``2^-8 cosh(a_q) cosh(a_k) / (c tau)``; with ``score_dtype=jnp.float32`` it is off by the
        float32 rounding of the same terms, about ``2^16`` times less. ``jnp.float64`` (with
        ``jax_enable_x64``) is the float64 island of :class:`HyperboloidFullAttention` for a
        float32 forward. A ``score_dtype`` equal to the working dtype changes nothing; a narrower
        one (``jnp.bfloat16`` for a float32 input) raises ``ValueError`` at call time.

        It combines with ``score_precision``: ``score_dtype`` sets the dtype the two score
        einsums run in, ``score_precision`` their precision in that dtype. With
        ``score_dtype=jnp.float32`` and the default ``HIGHEST`` they are full float32 products;
        with ``DEFAULT`` on Ampere/Hopper they run as TF32 (inputs rounded to 10 mantissa bits,
        float32 accumulation), which still keeps the time coordinates and the einsum outputs out
        of bfloat16 but adds TF32's own error (see ``score_precision``).
    dtype : DTypeLike or None, optional
        Compute and output dtype (the working dtype); ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike, optional
        Storage dtype of the parameters (default: jnp.float32). The parameters are cast to the
        compute dtype.

    Attributes
    ----------
    wq : HyperboloidHTCLinear
        ``dim -> num_heads * (N + P)`` spatial query projection.
    wkv_a : HyperboloidHTCLinear
        ``dim -> R + P`` spatial latent and shared rotated-key projection.
    kv_norm : HyperboloidHRCRMSNorm
        RMSNorm of the ``R`` latent coordinates.
    wkv_b : HyperboloidHTCLinear
        ``R + 1 -> num_heads * (N + V)`` spatial key/value decompression.
    wo : HyperboloidHTCLinear
        ``num_heads * v_head_dim -> dim`` output projection (``dim - 1`` spatial outputs).
    log_tau : nnx.Param
        Scalar log temperature, init ``log(init_tau)``; the score temperature (HELM's
        ``softmax_scale``) is ``tau = exp(log_tau)``.

    References
    ----------
    He et al., "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts", 2025
    (arXiv:2505.24722).
    """

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rngs: nnx.Rngs,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-8,
        init_tau: float | None = None,
        init_scale: float | None = None,
        eps: float = 1e-7,
        centroid_form: Literal["gemm", "variance"] = "gemm",
        score_precision: jax.lax.PrecisionLike = MATMUL_PRECISION,
        score_dtype: DTypeLike | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if dim < 2:
            raise ValueError(f"dim is the ambient model width and must be >= 2, got {dim}")
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if kv_lora_rank < 1:
            raise ValueError(f"kv_lora_rank must be >= 1, got {kv_lora_rank}")
        if qk_nope_head_dim < 0:
            raise ValueError(f"qk_nope_head_dim (spatial) must be >= 0, got {qk_nope_head_dim}")
        rope_spatial = qk_rope_head_dim - 1
        if rope_spatial < 2 or rope_spatial % 2 != 0:
            raise ValueError(
                "qk_rope_head_dim is ambient: its spatial width qk_rope_head_dim - 1 must be even and >= 2 "
                f"(HOPE rotates coordinate pairs), got qk_rope_head_dim={qk_rope_head_dim}"
            )
        if v_head_dim < 2:
            raise ValueError(f"v_head_dim is ambient and must be >= 2, got {v_head_dim}")
        if centroid_form not in ("gemm", "variance"):
            raise ValueError(f"centroid_form must be 'gemm' or 'variance', got {centroid_form!r}")

        self.dim = dim
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim  # ambient L
        self.v_head_dim = v_head_dim
        self.rope_base = rope_base
        self.eps = eps
        self.centroid_form: Literal["gemm", "variance"] = centroid_form
        self.score_precision: jax.lax.PrecisionLike = score_precision
        self.score_dtype = score_dtype
        self.dtype = dtype

        def projection(in_features: int, out_features: int) -> HyperboloidHTCLinear:
            # `out_features` is the spatial output width (HELM's); the layer takes it ambient.
            bound = init_scale if init_scale is not None else _helm_xavier_bound(in_features, out_features)
            return HyperboloidHTCLinear(
                in_dim=in_features,
                out_dim=out_features + 1,
                rngs=rngs,
                use_bias=True,
                init_scale=bound,
                eps=eps,
                param_dtype=param_dtype,
            )

        self.wq = projection(dim, num_heads * (self.qk_head_dim - 1))
        self.wkv_a = projection(dim, kv_lora_rank + rope_spatial)
        self.kv_norm = HyperboloidHRCRMSNorm(
            dim=kv_lora_rank + 1, rngs=rngs, norm_eps=norm_eps, eps=eps, param_dtype=param_dtype
        )
        self.wkv_b = projection(kv_lora_rank + 1, num_heads * (qk_nope_head_dim + v_head_dim - 1))
        self.wo = projection(num_heads * v_head_dim, dim - 1)
        tau = init_tau if init_tau is not None else math.sqrt(num_heads * self.qk_head_dim)
        if not tau > 0.0:
            raise ValueError(f"init_tau must be positive, got {init_tau}")
        self.log_tau = nnx.Param(jnp.asarray(math.log(tau), dtype=param_dtype))

    def _valid_mask(
        self,
        batch: int,
        seq_len: int,
        causal: bool,
        segment_ids: Int[Array, "B S"] | None,
        attention_mask: Bool[Array, "B S"] | None,
    ) -> Bool[Array, "B S T"] | None:
        """``True`` where query ``s`` may attend to key ``t``; ``None`` when nothing is masked."""
        valid_BST = None

        def combine(current, new):
            return new if current is None else current & new

        if causal:
            causal_ST = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))  # (S, T)
            valid_BST = combine(valid_BST, causal_ST[None])
        if segment_ids is not None:
            if segment_ids.shape != (batch, seq_len):
                raise ValueError(f"segment_ids must have shape (B, S) = {(batch, seq_len)}, got {segment_ids.shape}")
            same_segment_BST = segment_ids[:, :, None] == segment_ids[:, None, :]  # (B, S, T)
            valid_BST = combine(valid_BST, same_segment_BST)
        if attention_mask is not None:
            if attention_mask.shape != (batch, seq_len):
                raise ValueError(f"attention_mask must have shape (B, S) = {(batch, seq_len)}, got {attention_mask.shape}")
            valid_key_B1T = attention_mask.astype(jnp.bool_)[:, None, :]  # (B, 1, T)
            valid_BST = combine(valid_BST, valid_key_B1T)
        if valid_BST is None:
            return None
        return jnp.broadcast_to(valid_BST, (batch, seq_len, seq_len))

    def _attention_scores(
        self,
        query_space_BSHK: Float[Array, "B S H K"],
        key_space_BTHK: Float[Array, "B T H K"],
        c: float,
    ) -> Float[Array, "B H S T"]:
        """Unmasked scores ``(2/c + 2 <q, k>_L) / tau`` from the query and key spatial parts.

        Both time coordinates are rebuilt from the spatial parts (HELM's "Lorentz concatenation")
        in ``self.score_dtype``, or in the working dtype when it is None. The two einsums run in
        that dtype at ``self.score_precision``; the constant, ``tau`` and the result are in that
        dtype promoted to at least float32.
        """
        eps = self.eps
        qk_dtype = query_space_BSHK.dtype if self.score_dtype is None else self.score_dtype
        query_BSHL = spatial_to_hyperboloid(query_space_BSHK.astype(qk_dtype), c, eps=eps)  # (B, S, H, L)
        key_BTHL = spatial_to_hyperboloid(key_space_BTHK.astype(qk_dtype), c, eps=eps)  # (B, T, H, L)
        # Negative squared Lorentzian distance 2/c + 2<q, k>_L.
        # The two GEMMs cancel at large radius (class docstring, "Float32 score floor"), so they default
        # to HIGHEST as in HyperboloidFullAttention; `score_precision` can lower these two only. The
        # centroid GEMM in step 6 stays HIGHEST, and the projection GEMMs follow JAX's default.
        lorentz_inner_BHST = -jnp.einsum(
            "bshl,bthl->bhst", query_BSHL[..., :1], key_BTHL[..., :1], precision=self.score_precision
        ) + jnp.einsum(
            "bshk,bthk->bhst", query_BSHL[..., 1:], key_BTHL[..., 1:], precision=self.score_precision
        )  # (B, H, S, T)
        # Scale and temperature in at least float32 (HELM: softmax(dtype=float32)); a float64
        # forward or score_dtype keeps float64.
        arith_dtype = jnp.promote_types(lorentz_inner_BHST.dtype, jnp.float32)
        lorentz_inner_BHST = lorentz_inner_BHST.astype(arith_dtype)
        inv_c = jnp.asarray(1.0, dtype=arith_dtype) / jnp.asarray(c, dtype=arith_dtype)
        # tau = exp(log_tau) > 0 for any parameter value (HELM learns tau raw; class docstring).
        tau = jnp.exp(self.log_tau[...].astype(arith_dtype))
        # No score bias: HELM's `+ self.bias` is one scalar for every key and cancels in the softmax.
        return (2.0 * inv_c + 2.0 * lorentz_inner_BHST) / tau  # (B, H, S, T)

    def __call__(
        self,
        x: Float[Array, "B S A"],
        c: float,
        *,
        causal: bool,
        positions: Int[Array, "S"] | Int[Array, "B S"] | None = None,
        segment_ids: Int[Array, "B S"] | None = None,
        attention_mask: Bool[Array, "B S"] | None = None,
    ) -> Float[Array, "B S A"]:
        """Attend over a sequence of hyperboloid points.

        Parameters
        ----------
        x : Array, shape (B, S, A)
            Input points on the hyperboloid with curvature ``c``.
        c : float
            Curvature (``<x, x>_L = -1/c``); input, attention and output all use it.
        causal : bool
            If True, query ``s`` attends only to keys ``t <= s``; False attends to every key.
        positions : int Array of shape (S,) or (B, S), optional
            HOPE positions of the tokens; ``None`` uses ``arange(S)`` (default: None).
        segment_ids : int Array of shape (B, S), optional
            Document ids of packed sequences; a query attends only to keys with the same id
            (HELM's block-diagonal document mask) (default: None).
        attention_mask : bool Array of shape (B, S), optional
            ``True`` marks a valid key; ``False`` keys (e.g. padding) receive no weight
            (default: None).

        Returns
        -------
        Array, shape (B, S, A)
            Output points on the hyperboloid with curvature ``c``.

        Notes
        -----
        The masks are combined with a logical AND and applied as HELM does, by filling the
        masked scores with ``-1e18``: a query row with no valid key gets a uniform (finite)
        softmax over all keys rather than NaN.
        """
        x_BSA = x if self.dtype is None else x.astype(self.dtype)
        if x_BSA.ndim != 3 or x_BSA.shape[-1] != self.dim:
            raise ValueError(f"x must have shape (B, S, {self.dim}), got {x_BSA.shape}")
        B, S, _A = x_BSA.shape
        H = self.num_heads
        N = self.qk_nope_head_dim
        P = self.qk_rope_head_dim - 1
        R = self.kv_lora_rank
        V = self.v_head_dim - 1
        eps = self.eps
        work_dtype = x_BSA.dtype
        if self.score_dtype is not None and jnp.promote_types(self.score_dtype, work_dtype) != jnp.dtype(self.score_dtype):
            # A narrower score dtype would cast the queries and keys down and run the cancelling
            # score in it, less accurate than the default.
            raise ValueError(
                f"score_dtype={jnp.dtype(self.score_dtype)} is narrower than the input dtype {work_dtype}; "
                f"pass a dtype at least as wide (e.g. jnp.float32 for a bfloat16 input), or None."
            )

        if positions is None:
            positions = jnp.arange(S, dtype=jnp.int32)  # (S,)
        if positions.shape not in ((S,), (B, S)):
            raise ValueError(f"positions must have shape (S,) = {(S,)} or (B, S) = {(B, S)}, got {positions.shape}")

        # 1. Queries: one GEMM over all heads, then [nope | rope] per head.
        query_space_BSX = self.wq(x_BSA, c, c_out=c, return_space=True)  # (B, S, X) = (B, S, H*K)
        query_space_BSHK = query_space_BSX.reshape(B, S, H, N + P)  # (B, S, H, K)
        query_nope_BSHN = query_space_BSHK[..., :N]  # (B, S, H, N)
        # Heads sit after the sequence axis: positions (S,) -> (S, 1), (B, S) -> (B, S, 1).
        # (B, S, H, P)
        query_rope_BSHP = hope_rotate_space(query_space_BSHK[..., N:], positions[..., None], base=self.rope_base)

        # 2. Latent and the shared rotated key: one GEMM, split [latent | rope].
        latent_rope_BSY = self.wkv_a(x_BSA, c, c_out=c, return_space=True)  # (B, S, Y) = (B, S, R+P)
        latent_BSR = latent_rope_BSY[..., :R]  # (B, S, R)
        key_rope_BSP = hope_rotate_space(latent_rope_BSY[..., R:], positions, base=self.rope_base)  # (B, S, P), one per token

        # 3. Normalize the latent into a point, then decompress keys and values for all heads.
        # The latent is normalized and given its time coordinate in the promotion of the working
        # dtype and the RMSNorm scale's dtype, then cast back so a bfloat16 forward stays bfloat16
        # (HELM's F.rms_norm keeps the input dtype). That is the dtype Flax's RMSNorm promoted to
        # before the RMS norm cast its scale to the input's dtype, so every dtype combination gives
        # the values of earlier releases: float32 for a bfloat16 forward with float32 parameters,
        # bfloat16 for pure bfloat16, float64 for float64 parameters.
        kv_norm_scale = self.kv_norm.rms.scale
        assert kv_norm_scale is not None  # HyperboloidHRCRMSNorm keeps nnx.RMSNorm's default use_scale=True
        norm_dtype = jnp.promote_types(work_dtype, kv_norm_scale[...].dtype)
        latent_point_BSZ = self.kv_norm(latent_BSR.astype(norm_dtype), c, c_out=c, space_only=True).astype(
            work_dtype
        )  # (B, S, Z) = (B, S, R+1)
        key_value_BSG = self.wkv_b(latent_point_BSZ, c, c_out=c, return_space=True)  # (B, S, G) = (B, S, H*U)
        key_value_BSHU = key_value_BSG.reshape(B, S, H, N + V)  # (B, S, H, U)
        key_nope_BSHN = key_value_BSHU[..., :N]  # (B, S, H, N)
        value_space_BSHV = key_value_BSHU[..., N:]  # (B, S, H, V)

        # 4. Lorentz concatenation: concatenate the spatial parts; the time coordinates of the
        # queries and keys are rebuilt in the scores (in `score_dtype` when set).
        query_space_BSHK = jnp.concatenate([query_nope_BSHN, query_rope_BSHP], axis=-1)  # (B, S, H, K)
        key_rope_BSHP = jnp.broadcast_to(key_rope_BSP[:, :, None, :], (B, S, H, P))  # shared by all heads
        key_space_BTHK = jnp.concatenate([key_nope_BSHN, key_rope_BSHP], axis=-1)  # (B, T, H, K)
        value_BTHW = spatial_to_hyperboloid(value_space_BSHV, c, eps=eps)  # (B, T, H, W)

        # 5. Scores: negative squared Lorentzian distance over tau; mask and softmax in at least
        # float32 (HELM: softmax(dtype=float32)), a float64 forward keeps float64.
        scores_BHST = self._attention_scores(query_space_BSHK, key_space_BTHK, c)  # (B, H, S, T)
        valid_BST = self._valid_mask(B, S, causal, segment_ids, attention_mask)
        if valid_BST is not None:
            scores_BHST = jnp.where(valid_BST[:, None], scores_BHST, jnp.asarray(_MASK_FILL, dtype=scores_BHST.dtype))
        softmax_dtype = jnp.promote_types(work_dtype, jnp.float32)
        weights_BHST = jax.nn.softmax(scores_BHST.astype(softmax_dtype), axis=-1).astype(value_BTHW.dtype)  # (B, H, S, T)

        # 6. Per-head weighted Lorentzian centroid of the values.
        value_BHTW = jnp.transpose(value_BTHW, (0, 2, 1, 3))  # (B, H, T, W)
        # (B, H, S, W)
        centroid_BHSW = hyperboloid_midpoint(value_BHTW, weights_BHST, c, eps=eps, centroid_form=self.centroid_form)

        # 7. Flatten the per-head ambient points (time included) and project to the output point.
        heads_BSF = jnp.transpose(centroid_BHSW, (0, 2, 1, 3)).reshape(B, S, H * self.v_head_dim)  # (B, S, H*W)
        return self.wo(heads_BSF, c, c_out=c)  # (B, S, A)
