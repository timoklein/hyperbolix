"""Hyperbolic multi-head latent attention (HMLA), the attention block of HELM (He et al. 2025).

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
    """Hyperbolic multi-head latent attention (HMLA), HELM's ``LorentzMLA``.

    For points ``x`` on the hyperboloid ``<x, x>_L = -1/c``, each head scores its queries ``q``
    against the keys ``k`` by the negative squared Lorentzian distance over a learned temperature
    ``tau``,

        score(q, k) = (2/c + 2 <q, k>_L) / tau,

    and returns, for each query, the weighted Lorentzian centroid (:func:`hyperboloid_midpoint`) of
    its values under the softmax of the scores. ``wq`` projects ``x`` to the queries. ``wkv_a``
    projects it to one low-rank latent per token and one rotated key slice shared by all heads;
    ``kv_norm`` RMS-normalizes the latent into a point, which ``wkv_b`` decompresses into the keys
    and values of every head. A slice of each query and key is rotated by HOPE. Queries, keys and
    values are formed as spatial coordinates and get their time coordinate from the hyperboloid
    constraint (HELM's "Lorentz concatenation"). ``wo`` maps the concatenated head outputs, time
    coordinates included, to the output point.

    The head widths count coordinates as HELM does: ``qk_nope_head_dim`` is spatial,
    ``qk_rope_head_dim`` and ``v_head_dim`` are ambient, so a query or key head has
    ``qk_nope_head_dim + qk_rope_head_dim`` ambient coordinates. HELM's curvature ``k``, with
    ``<x, x>_L = -k``, is ``1/c`` here. Of HELM, only the direct query projection
    (``q_lora_rank = 0``) is implemented, without YaRN's ``mscale`` and without a KV cache.

    In float32 a score is off by about ``eps cosh(a_q) cosh(a_k) / (c tau)``, with ``a`` the scaled
    radius ``sqrt(c) d(0, x)`` of a query or key, because ``<q, k>_L`` subtracts two terms of size
    ``cosh(a_q) cosh(a_k) / c``. The error reaches O(1) near ``a = 8``, where the attention weights
    are wrong but finite. ``score_dtype`` and ``centroid_form`` move this limit; see
    ``docs/user-guide/numerical-stability/limits-by-layer.md#attention``.

    Parameters
    ----------
    dim : int
        Ambient width of the input and output points.
    num_heads : int
        Number of attention heads.
    kv_lora_rank : int
        Spatial width of the key/value latent.
    qk_nope_head_dim : int
        Spatial width of the unrotated query/key slice per head (may be 0).
    qk_rope_head_dim : int
        Ambient width of the rotated query/key slice per head. Its spatial width
        ``qk_rope_head_dim - 1`` must be even and positive, since HOPE rotates coordinate pairs.
    v_head_dim : int
        Ambient width of a value head (``>= 2``).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    rope_base : float, optional
        HOPE frequency base (default: 10000.0, HELM's).
    norm_eps : float, optional
        Epsilon inside the latent RMSNorm's ``sqrt(mean(x^2) + norm_eps)`` (default: 1e-8, HELM's
        ``LorentzRMSNorm``).
    init_tau : float or None, optional
        Initial temperature, positive. ``None`` (the default) is HELM's
        ``sqrt(num_heads * (qk_nope_head_dim + qk_rope_head_dim))``, which makes the initial softmax
        ``sqrt(num_heads)`` times flatter than the per-head scaling of standard scaled dot-product
        attention, ``init_tau=math.sqrt(qk_nope_head_dim + qk_rope_head_dim)``.
    init_scale : float or None, optional
        Uniform init bound of all four projections. ``None`` (the default) gives each projection
        HELM's Xavier-uniform init with gain ``sqrt(2)``, the bound ``sqrt(12 / (in + out))`` for
        ambient input width ``in`` and spatial output width ``out``. Biases start at 0.
    eps : float, optional
        Floor in the time-coordinate rebuilds and the centroid (default: 1e-7).
    centroid_form : {"gemm", "variance"}, optional
        How :func:`hyperboloid_midpoint` forms each head's centroid. ``"gemm"`` (the default,
        HELM's centroid) takes one matrix product and ``O(S T)`` memory per head, but its normalizer
        cancels, with relative error up to ``eps cosh^2(a)`` at value radius ``a``: in float32 it
        loses accuracy once the values pass about ``a = 6``, however accurate the scores.
        ``"variance"`` is cancellation-free but builds a ``(B, H, S, T, v_head_dim - 1)``
        intermediate, too large for long sequences; use it for short sequences or far values.
    score_precision : jax.lax.PrecisionLike, optional
        Precision of the two score einsums (default: ``MATMUL_PRECISION``, i.e.
        ``jax.lax.Precision.HIGHEST``; HELM's code runs them at the framework default).
        ``jax.lax.Precision.DEFAULT`` (TF32 on float32 GPU tensor cores) is faster and adds TF32
        rounding to the score's cancellation; use it only while queries and keys stay below about
        ``a = 4``. The centroid product stays ``HIGHEST``, and the four projections follow JAX's
        default precision.
    score_dtype : DTypeLike or None, optional
        Dtype in which the time coordinates of the queries and keys are rebuilt from their spatial
        parts and the two score einsums run (default: None, the working dtype). The rest of the
        score arithmetic runs in this dtype promoted to at least float32, the softmax in the
        working dtype promoted to at least float32, and the attention weights are cast back to the
        working dtype, so the rest of the layer is unchanged. For a bfloat16 forward,
        ``jnp.float32`` makes the score error about ``2^16`` times smaller; for a float32 forward,
        ``jnp.float64`` (with ``jax_enable_x64``) forms float64 scores. A dtype narrower than the
        input raises ``ValueError`` at call time. ``score_precision`` applies within this dtype:
        float32 scores at ``DEFAULT`` run in TF32.
    dtype : DTypeLike or None, optional
        Compute and output dtype (the working dtype); ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike, optional
        Storage dtype of the parameters (default: jnp.float32). The parameters are cast to the
        compute dtype.

    Attributes
    ----------
    wq : HyperboloidHTCLinear
        Query projection.
    wkv_a : HyperboloidHTCLinear
        Projection to the latent and the shared rotated key slice.
    kv_norm : HyperboloidHRCRMSNorm
        RMSNorm of the latent.
    wkv_b : HyperboloidHTCLinear
        Decompression of the latent point into the keys and values of all heads.
    wo : HyperboloidHTCLinear
        Projection of the concatenated head outputs to the output point.
    log_tau : nnx.Param
        Scalar log temperature, ``tau = exp(log_tau)``, initialized at ``log(init_tau)``. HELM
        learns ``tau`` itself (``softmax_scale``), which an update can drive to 0 or below, where
        the softmax favors each query's farthest keys; ``exp`` keeps ``tau`` positive. Weight decay
        on ``log_tau`` pulls ``tau`` toward 1, not toward 0.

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
        # <q, k>_L. Its two terms cancel at large radius, so these GEMMs default to HIGHEST; they are
        # the only ones `score_precision` lowers.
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
        tau = jnp.exp(self.log_tau[...].astype(arith_dtype))
        # No score bias: HELM's `+ self.bias` is one scalar for every key and cancels in the softmax.
        # Negative squared Lorentzian distance over tau.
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
        # The norm runs in the promotion of the working dtype and the scale's dtype (float32 for a
        # bfloat16 forward with float32 parameters, float64 for float64 parameters), then casts back
        # so a bfloat16 forward stays bfloat16, as HELM's F.rms_norm does. Changing this dtype
        # changes the outputs of existing models.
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
