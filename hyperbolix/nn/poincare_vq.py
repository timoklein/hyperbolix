"""Poincaré-ball vector quantization layers for JAX/Flax NNX.

Two hyperbolic VQ-VAE quantizer bottlenecks, ported from the reference
implementations in the ``vqvae_nnx`` project. Both take encoder features
(Euclidean tangent vectors at the origin) and return a quantized tangent vector
for the decoder plus the discrete code indices and metrics. The encoder/decoder
themselves stay in user code — these layers are *only* the quantization step.

``HypVQEmbeddingPoincare`` (HVQ-VAE, Chen et al. 2025)
    Explicit Poincaré-ball codebook held as a **non-parameter buffer**, geodesic
    nearest-neighbour selection, copy-gradient straight-through estimator (STE),
    and a hyperbolic exponential-moving-average codebook update (GGBall, Bu et
    al. 2026, Eqs. 41-43) with optional dead-code revival. The codebook receives
    no gradient — it moves only via :meth:`HypVQEmbeddingPoincare.ema_update`,
    called in the train step after ``optimizer.update``.

``HypVQMLRPoincare`` (HyperVQ, Goswami et al. 2025)
    Implicit codebook = the rows of a Poincaré MLR (``PoincarePPMLR``).
    Selection is Gumbel-Softmax "quantization-as-classification" with the STE on
    the categorical weights, so plain Euclidean Adam trains it. A ``deterministic``
    flag (toggled by ``model.eval()`` / ``model.train()``) switches to a
    deterministic argmax at inference.

Dimension key:
  N: flattened batch * spatial tokens     C: code / latent dim (= D)
  K: num_codes                            M: points to average
"""

import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.poincare import Poincare

from ._helpers import validate_poincare_manifold
from .poincare_batchnorm import _poincare_pair_midpoint, _poincare_segment_midpoint
from .poincare_regression import PoincarePPMLR

# Largest (rows, K, C) block of query-code pairs the nearest-code search forms at once, in elements (1 GiB in
# float32). Up to it the (N, K) distances are one dense computation, as in 1.6.0 (N = 8192, K = 512, C = 64 is
# exactly 2^28); above it they go in row blocks of queries. A smaller budget made that size about 20 % slower in the A100
# forward, where XLA fuses the dense tensor away and the blocks save no memory.
_SEARCH_PAIR_BUDGET = 1 << 28


def _nearest_code(z_NC: Array, codebook_KC: Array, manifold: Poincare, c: float) -> Array:
    """Index of the geodesically nearest code for every query, ``argmin_k d(z_n, e_k)``, as int32 (first on ties).

    The exact pairwise distance (``manifold.dist``), never a cheaper key: a key built from contractions picked the
    true code for only 7.7 % of the queries on a far code cluster. Up to ``_SEARCH_PAIR_BUDGET`` query-code pair
    elements the search is one dense computation; past it the queries go in row blocks, so the ``(rows, K, C)``
    temporaries stay near the budget. Each row's distances and its argmin are the dense computation's. No gradient
    flows through the index, so the blocks need no checkpoint.
    """
    z_NC = jax.lax.stop_gradient(z_NC)
    pair_dist = jax.vmap(manifold.dist, in_axes=(None, 0, None))  # (C,), (K, C) -> (K,)
    num_rows, (num_codes, dim) = z_NC.shape[0], codebook_KC.shape
    rows_per_block = max(1, _SEARCH_PAIR_BUDGET // max(1, num_codes * dim))
    if num_rows <= rows_per_block:
        dists_NK = jax.vmap(pair_dist, in_axes=(0, None, None))(z_NC, codebook_KC, c)  # (N, K)
        return jnp.argmin(dists_NK, axis=-1).astype(jnp.int32)  # (N,)

    def row_argmin(z_C: Array) -> Array:
        return jnp.argmin(pair_dist(z_C, codebook_KC, c)).astype(jnp.int32)  # scalar

    return jax.lax.map(row_argmin, z_NC, batch_size=rows_per_block)  # (N,)


class PoincareVQOutput(NamedTuple):
    """Result of a Poincaré VQ forward pass (a JAX-pytree friendly tuple).

    Attributes
    ----------
    quantized : Array, shape (N, C)
        Decoder input — a tangent vector at the origin, cast to ``out_dtype``
        (default float32) so it does not silently promote a float32 decoder to
        float64 under ``jax_enable_x64``. Carries the straight-through gradient.
    indices : Array, shape (N,), int32
        Selected code index per token. Feeds perplexity and the EMA update.
    loss : Array, scalar
        Auxiliary VQ loss to add to the caller's reconstruction loss — the
        commitment term for the embedding layer, ``0`` for the MLR layer
        (HyperVQ is reconstruction-only). In the manifold dtype.
    perplexity : Array, scalar float32
        Codebook usage perplexity ``exp(-Σ p_k log p_k)`` in ``[1, num_codes]``.
    z : Array, shape (N, C)
        Encoder points lifted onto the ball (``expmap_0`` of the input). In the
        manifold dtype; pass straight to :meth:`HypVQEmbeddingPoincare.ema_update`.
    """

    quantized: Array
    indices: Array
    loss: Array
    perplexity: Array
    z: Array


def _codebook_perplexity(indices_N: Array, num_codes: int) -> Array:
    """Codebook perplexity ``exp(-Σ_k p_k log p_k)`` (a float32 logging metric).

    Range ``[1, num_codes]``: 1 means a single code is ever picked (collapse),
    ``num_codes`` means uniform usage. ``+1e-10`` guards ``log(0)`` for unused
    codes (their ``p_k log p_k → 0`` in the limit).
    """
    # Uses per code from a segment sum (no (N, K) one-hot): exact counts, then the batch frequency. The result
    # equals 1.6's one-hot mean to float32 rounding (up to 4.9e-7 relative), not always bit for bit.
    counts_K = jax.ops.segment_sum(jnp.ones(indices_N.shape, dtype=jnp.float32), indices_N, num_codes)  # (K,)
    p_K = counts_K / indices_N.shape[0]  # (K,) batch usage frequency per code
    entropy = -jnp.sum(p_K * jnp.log(p_K + 1e-10))  # nats
    return jnp.exp(entropy).astype(jnp.float32)


class HypVQEmbeddingPoincare(nnx.Module):
    """Poincaré-ball vector quantizer with an EMA codebook (HVQ-VAE).

    Forward (the lookup of Algorithm 1, copy-gradient STE of §3.2):
        x  --expmap_0-->  z          (lift encoder tangent vector onto the ball)
        z  --argmin d_D--> k         (geodesic nearest code; non-differentiable)
        q = codebook[k]
        quantized = x + sg(logmap_0(q) - x)   (STE: forward = logmap_0(q),
                                               backward flows to the encoder via x)

    The codebook is an ``nnx.Variable`` *buffer*, not a parameter: with
    ``nnx.Optimizer(model, tx, wrt=nnx.Param)`` the optimizer ignores it, and it
    receives no gradient (the commitment loss stop-gradients ``q``, the STE
    stop-gradients ``logmap_0(q) - x``). It moves only through :meth:`ema_update`,
    which is the hyperbolic EMA of GGBall Eqs. 41-42.

    Parameters
    ----------
    manifold_module : Poincare
        Class-based Poincaré manifold instance (carries the dtype).
    num_codes : int
        Codebook size ``K``.
    code_dim : int
        Code / latent dimension ``C``.
    rngs : nnx.Rngs
        RNGs for codebook initialisation.
    init_scale : float
        Std of the zero-centred Gaussian codebook init (default: 1e-3). Tiny so
        the codes start well inside the ball.
    commitment_weight : float
        Weight on the commitment loss ``E[d_D(z, sg(q))]`` returned in
        ``output.loss`` (default: 0.5, matching the reference ``ω₃``).
    squared_commitment : bool
        Use the SQUARED geodesic distance ``d²`` in the commitment loss
        (default: False). The two cited references genuinely disagree here:
        HVQ-VAE penalises the plain distance ``d_D(z, sg(q))``, while GGBall's
        L_HVQVAE uses ``d²_c`` (matching the Euclidean VQ-VAE convention).
        With ``d²`` the encoder gradient vanishes as ``z → q`` (settles on the
        code); with plain ``d`` the gradient magnitude stays ~constant near
        the code (oscillates around it but is scale-robust far away).
    ema_decay : float
        ``β`` in Eq. 42 — weight on the OLD code (slow update). Also the
        cluster-size EMA decay (default: 0.99).
    dead_code_threshold : float
        Per-code usage below which a code is "stale" and revived (default: 1.0).
    dead_code_revival : bool
        Enable GGBall dead-code revival in :meth:`ema_update` (default: False).
    out_dtype : jnp.dtype
        Dtype of ``output.quantized`` (default: float32) — the manifold→decoder
        boundary cast that prevents silent float64 promotion of the decoder.
    param_dtype : DTypeLike
        Init draw dtype and storage dtype of the codebook and cluster-size
        buffers, never below float32 for storage (default: jnp.float32).
        Compute precision of manifold operations (forward and EMA update) is
        set by ``manifold.dtype`` (the EMA update never below float32).
    """

    def __init__(
        self,
        manifold_module: Poincare,
        num_codes: int,
        code_dim: int,
        *,
        rngs: nnx.Rngs,
        init_scale: float = 1e-3,
        commitment_weight: float = 0.5,
        squared_commitment: bool = False,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 1.0,
        dead_code_revival: bool = False,
        out_dtype: jnp.dtype = jnp.float32,  # type: ignore[assignment]
        param_dtype: DTypeLike = jnp.float32,
    ) -> None:
        validate_poincare_manifold(
            manifold_module,
            required_methods=("expmap_0", "logmap_0", "dist", "proj", "scalar_mul", "conformal_factor"),
        )
        self.manifold = manifold_module
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_weight = commitment_weight
        self.squared_commitment = squared_commitment
        self.ema_decay = ema_decay
        self.dead_code_threshold = dead_code_threshold
        self.dead_code_revival = dead_code_revival
        self.out_dtype = out_dtype

        # Codebook BUFFER (nnx.Variable, not nnx.Param): a small zero-centred
        # Gaussian projected onto the ball. The curvature is not known here, so
        # this proj uses a nominal c = 1.0; the forward and ema_update project the
        # codebook again at the call-time c, so a larger init_scale or c > 1 cannot
        # leave a code off the ball. With the default init_scale every proj is a
        # no-op. Drawn in param_dtype and stored in param_dtype but never below float32: both
        # buffers move only by EMA, and a bfloat16 EMA with decay 0.99 stops moving once the update
        # falls under its resolution (as HRCBatchNorm's running statistics). Float32 and float64
        # are unchanged. The proj runs in manifold.dtype, so cast back at the storage boundary.
        stats_dtype = jnp.promote_types(param_dtype, jnp.float32)
        init_KC = jax.random.normal(rngs.params(), (num_codes, code_dim), dtype=param_dtype) * init_scale
        init_KC = jax.vmap(manifold_module.proj, in_axes=(0, None))(init_KC, 1.0)
        self.codebook = nnx.Variable(init_KC.astype(stats_dtype))

        # Per-code EMA usage count for dead-code revival. Init to 2·threshold so a
        # never-used code survives a grace window before its first revival.
        self.cluster_size = nnx.Variable(jnp.full((num_codes,), 2.0 * dead_code_threshold, dtype=stats_dtype))

    def __call__(self, x_NC: Float[Array, "N C"], c: float = 1.0) -> PoincareVQOutput:
        """Quantize encoder tangent vectors ``x_NC`` at curvature ``c``.

        ``x_NC`` is the encoder output in the tangent space at the origin (plain
        Euclidean features); ``c`` is supplied at call time (learnable-curvature
        friendly).

        The nearest code is the exact geodesic argmin. Up to 2^28 query-code pair elements
        ``N * K * C`` (1 GiB in float32; N = 8192, K = 512, C = 64 is exactly 2^28) it is one
        dense computation, as in 1.6.0; past that it goes in row blocks of tokens so that each
        ``(rows, K, C)`` block holds at most 2^28 elements, or one row of ``K * C`` elements when
        ``K * C`` alone exceeds 2^28. The indices are those of the dense
        search, ties included. On XLA:CPU at K = 512, C = 64 in float32 one call over 8192 tokens
        needs 1056 MiB of temporary memory (as in 1.6.0) and one over 32768 tokens 1058 MiB
        (1.6.0: 4224 MiB). The block size is set per call, so under ``vmap`` the memory grows
        with the mapped size: a ``vmap`` over 4 sequences of 8192 tokens needs 4224 MiB.
        """
        manifold = self.manifold

        # Lift to the ball. expmap_0 is single-vector — MUST be vmapped, else it
        # reduces over the whole batch and the geometry becomes batch-size dependent.
        z_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_NC, c)  # (N, C) on ball

        # Geodesic nearest-neighbour (non-differentiable): the exact distance over the N tokens and
        # K codes, dense up to _SEARCH_PAIR_BUDGET pair elements and in row blocks of tokens past it.
        # The stored codebook is projected at the call-time c first (a no-op for codes already inside
        # that ball): the init could only use a nominal c.
        codebook_KC = jax.vmap(manifold.proj, in_axes=(0, None))(self.codebook[...], c)  # (K, C)
        indices_N = _nearest_code(z_NC, codebook_KC, manifold, c)  # (N,)
        q_NC = codebook_KC[indices_N]  # (N, C) selected codes on the ball

        # Copy-gradient STE in the tangent space at the origin (§3.2): forward
        # value is logmap_0(q); backward, the gradient bypasses the argmin and
        # flows to the encoder via x_NC. Both operands are tangent vectors.
        # logmap_0 runs over the K codes and is gathered when there are no more codes than tokens, else over
        # the N selected codes: the same per-row map either way.
        logmap_0 = jax.vmap(manifold.logmap_0, in_axes=(0, None))
        if codebook_KC.shape[0] <= z_NC.shape[0]:
            q_tangent_NC = logmap_0(codebook_KC, c)[indices_N]  # (K, C) -> (N, C)
        else:
            q_tangent_NC = logmap_0(q_NC, c)  # (N, C)
        quantized_NC = x_NC + jax.lax.stop_gradient(q_tangent_NC - x_NC)

        # Commitment loss — pulls the encoder toward the codes. HVQ-VAE uses the
        # plain geodesic distance E[d_D(z, sg(q))]; GGBall uses the square
        # E[d²_c(z, sg(q))] (Euclidean VQ-VAE convention). Static bool, JIT-safe.
        # (The codebook term E[d(sg(z), q)] is dropped: EMA owns the codebook.)
        commit_N = jax.vmap(manifold.dist, in_axes=(0, 0, None))(z_NC, jax.lax.stop_gradient(q_NC), c)
        if self.squared_commitment:
            commit_N = commit_N**2
        loss = self.commitment_weight * jnp.mean(commit_N)

        perplexity = _codebook_perplexity(indices_N, self.num_codes)
        return PoincareVQOutput(
            quantized=quantized_NC.astype(self.out_dtype),
            indices=indices_N,
            loss=loss,
            perplexity=perplexity,
            z=z_NC,
        )

    def ema_update(
        self,
        z_NC: Float[Array, "N C"],
        indices_N: Array,
        c: float = 1.0,
        *,
        reset_key: Array | None = None,
    ) -> Array:
        """In-place hyperbolic EMA codebook update — GGBall Eqs. 41-42.

        Call this in the train step *after* ``optimizer.update`` (the codebook is
        a buffer the optimizer never touches). Each code is pulled toward the
        weighted gyromidpoint ``μ_j`` (Eq. 41) of the encoder points assigned to
        it this batch, then blended with its old position (Eq. 42, weight
        ``ema_decay`` = β on the old code). Codes with no assigned points are left
        unchanged. When ``dead_code_revival`` is set, a per-code usage estimate is
        advanced and any code below ``dead_code_threshold`` is replaced by a random
        encoder point from this batch (needs ``reset_key``).

        Pass ``output.z`` (lifted encoder points) and ``output.indices`` from the
        forward pass, and the same ``c``. Mutates ``self.codebook`` and
        ``self.cluster_size``; returns ``n_dead`` (codes revived this step, 0 if
        revival is off). All math runs in the manifold dtype, but never below
        float32.
        """
        # A bfloat16 manifold runs the EMA on a float32 copy of itself: in bfloat16 the blend's
        # steps (1 - decay) * (mu - code) round away and the codebook stops short of the cluster
        # midpoints, float32 buffers or not (the usage counts behind dead-code revival round too).
        # The copy is shallow and changes only the dtype, so a user subclass keeps every attribute
        # it stores. Float32 and float64 manifolds are used as they are.
        ema_dtype = jnp.promote_types(self.manifold.dtype, jnp.float32)
        if ema_dtype == jnp.dtype(self.manifold.dtype):
            manifold = self.manifold
        else:
            manifold = copy.copy(self.manifold)
            manifold.dtype = ema_dtype
        K = self.num_codes
        dtype = manifold.dtype
        decay = self.ema_decay

        z_NC = z_NC.astype(dtype)
        # Projected at the call-time c, as in the forward, so an untouched code is stored on the ball.
        old_KC = jax.vmap(manifold.proj, in_axes=(0, None))(self.codebook[...].astype(dtype), c)  # (K, C)

        # Points assigned to each code: the indicator w_ij of Eq. 41 summed over the batch, as a segment sum
        # (no (N, K) one-hot). An index outside [0, K) counts nowhere, as a one-hot row of it would.
        counts_K = jax.ops.segment_sum(jnp.ones(indices_N.shape, dtype=dtype), indices_N, K)  # (K,)
        has_pts_K = counts_K > 0  # (K,) codes touched this batch

        # Eq. 41: per-code gyromidpoint of the assigned points, i.e. the weighted midpoint with
        # weights Aᵀ, evaluated from segment sums: no (K, N, C) deviation tensor.
        mu_KC = _poincare_segment_midpoint(z_NC, indices_N, K, manifold, c)  # (K, C)

        # Eq. 42: c_j^{t+1} = gyromidpoint of {c_j^t, μ_j} with weights (β, 1-β).
        # The bracket sum [c^t, β]_c ⊕ [μ, 1-β]_c is defined *atomically* as the
        # two-point case of the Eq. 41 weighted gyromidpoint — evaluating the
        # brackets per-operand and gluing with Möbius addition breaks the fixed
        # point blend(x, x) = x and drifts the codebook toward the boundary.
        # All K two-point midpoints at once, elementwise (the same moments as K calls of
        # poincare_weighted_midpoint with the weights (β, 1-β)).
        beta = jnp.asarray(decay, dtype=dtype)
        new_KC = _poincare_pair_midpoint(old_KC, mu_KC, beta, manifold, c)  # (K, C)

        # Empty codes keep their old position.
        updated_KC = jnp.where(has_pts_K[:, None], new_KC, old_KC)  # (K, C)

        # Advance the per-code usage estimate (cheap; the no-reset path is
        # numerically identical since the revival subgraph below is masked out).
        new_cluster_size_K = decay * self.cluster_size[...] + (1.0 - decay) * counts_K  # (K,)

        n_dead = jnp.asarray(0, dtype=jnp.int32)
        if self.dead_code_revival:  # static bool → subgraph traced out when off
            if reset_key is None:
                raise ValueError("ema_update requires reset_key when dead_code_revival=True")
            dead_K = new_cluster_size_K < self.dead_code_threshold  # (K,)
            reset_rows_K = jax.random.randint(reset_key, (K,), 0, z_NC.shape[0])  # (K,)
            revival_KC = jax.vmap(manifold.proj, in_axes=(0, None))(z_NC[reset_rows_K], c)  # (K, C)
            updated_KC = jnp.where(dead_K[:, None], revival_KC, updated_KC)
            # Give a revived code a fair trial: reset its usage to the initial credit.
            revived_credit = jnp.asarray(2.0 * self.dead_code_threshold, dtype=dtype)
            new_cluster_size_K = jnp.where(dead_K, revived_credit, new_cluster_size_K)
            n_dead = jnp.sum(dead_K).astype(jnp.int32)

        # Storage boundary: all EMA math above ran in manifold.dtype (at least float32); cast back
        # to the buffers' storage dtype (param_dtype) at store time.
        self.codebook[...] = updated_KC.astype(self.codebook[...].dtype)
        self.cluster_size[...] = new_cluster_size_K.astype(self.cluster_size[...].dtype)
        return n_dead


def _gumbel_key(rngs: nnx.Rngs) -> Array:
    """Key for the Gumbel draw: the ``default`` stream (as v1.5.2's ``rngs()``), else ``gumbel``, else the
    first other stream that is not ``params``, else ``params``.

    ``params`` comes last because drawing from it advances its counter, and a later initialization
    from the same ``Rngs`` would then draw different weights. A ``params``-only ``Rngs`` is still
    accepted and is advanced by each training call.
    """
    if "default" in rngs:
        return rngs()
    if "gumbel" in rngs:
        return rngs["gumbel"]()  # item access: `rngs.gumbel` is the Rngs sampling method
    names = sorted(list(rngs), key=lambda name: name == "params")  # stable: `params` moves last
    if not names:
        raise ValueError("rngs has no RNG stream to draw the Gumbel noise from")
    return rngs[names[0]]()


class HypVQMLRPoincare(nnx.Module):
    """Poincaré-ball vector quantizer with an implicit MLR codebook (HyperVQ).

    Quantization-as-classification: a Poincaré MLR (``PoincarePPMLR``)
    scores each lifted token against ``num_codes`` hyperplanes, a code is sampled
    via Gumbel-Softmax with a straight-through estimator on the **categorical
    weights**, and the quantized vector is ``z_q = st_weights @ codes`` where the
    implicit codebook is ``codes = bias · kernel`` (the MLR's scalar offsets times
    its tangent normals). Putting the STE on the weights — not on ``z_q`` — is what
    lets the gradient reach the MLR parameters; plain ``optax.adam`` then trains
    them. HyperVQ is reconstruction-only, so ``output.loss`` is 0.

    The ``deterministic`` flag (set by ``model.eval()`` / ``model.train()`` via
    ``nnx.set_attributes``) switches the categorical selection from a noisy
    Gumbel-Softmax sample (training) to a deterministic argmax MAP estimate
    (inference) — without it, every eval forward pass would sample a different
    code and reconstructions would ghost.

    Parameters
    ----------
    manifold_module : Poincare
        Class-based Poincaré manifold instance (carries the dtype).
    num_codes : int
        Codebook size ``K`` (= MLR ``out_dim``).
    code_dim : int
        Code / latent dimension ``C`` (= MLR ``in_dim``).
    rngs : nnx.Rngs
        RNGs for the MLR parameter init.
    out_dtype : jnp.dtype
        Dtype of ``output.quantized`` (default: float32) — the manifold→decoder
        boundary cast.
    param_dtype : DTypeLike
        Storage dtype of the MLR parameters (default: jnp.float32). Compute
        precision of manifold operations is set by ``manifold.dtype``.
    """

    def __init__(
        self,
        manifold_module: Poincare,
        num_codes: int,
        code_dim: int,
        *,
        rngs: nnx.Rngs,
        out_dtype: jnp.dtype = jnp.float32,  # type: ignore[assignment]
        param_dtype: DTypeLike = jnp.float32,
    ) -> None:
        validate_poincare_manifold(manifold_module, required_methods=("expmap_0", "_compute_mlr_pp_tangent"))
        self.manifold = manifold_module
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.out_dtype = out_dtype
        # Toggled by model.eval()/model.train(): noisy Gumbel sample while training,
        # deterministic argmax MAP at eval.
        self.deterministic = False
        # Holds the hyperplane parameters. `__call__` scores the tangent input with the manifold's
        # tangent-input MLR on these parameters directly; the submodule keeps its default
        # input_space="manifold", so calling `self.mlr` on ball points still works.
        self.mlr = PoincarePPMLR(
            in_dim=code_dim,
            out_dim=num_codes,
            input_space="manifold",
            rngs=rngs,
            dtype=manifold_module.dtype,
            param_dtype=param_dtype,
        )

    def set_view(self, deterministic: bool | None = None):
        """Set the eval/train mode for ``nnx.view``, as ``nnx.Dropout.set_view``.

        Parameters
        ----------
        deterministic : bool or None, optional
            If True, use the argmax code instead of a Gumbel sample. None leaves it unchanged.
        """
        if deterministic is not None:
            self.deterministic = deterministic

    def __call__(
        self,
        x_NC: Float[Array, "N C"],
        c: float = 1.0,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> PoincareVQOutput:
        """Quantize encoder tangent vectors ``x_NC`` at curvature ``c``.

        ``rngs`` supplies the Gumbel noise and is required while training; it is
        unused (and may be ``None``) at eval (``deterministic=True``). The noise is drawn
        from its ``default`` stream; an ``Rngs`` without one uses its ``gumbel`` stream,
        else its first stream other than ``params``, else ``params`` (which then advances).
        """
        manifold = self.manifold

        # Score the tangent input as expmap_0 would place it, without forming the ball point: the
        # lift saturates at the ball's ceiling (√c‖x‖ ≈ 6.32 in float32 at c = 1), past which the
        # scores were constant along the ray with a zero radial gradient. Same scores as
        # `self.mlr(expmap_0(x))` up to rounding below the ceiling.
        scores_NK = manifold._compute_mlr_pp_tangent(x_NC, self.mlr.kernel[...], self.mlr.bias[...], c)  # (N, K)
        # The lifted points are still returned (``output.z``).
        z_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_NC, c)  # (N, C) on ball

        if self.deterministic:
            # Eval: deterministic MAP — argmax over clean scores, no Gumbel noise.
            k_idx_N = jnp.argmax(scores_NK, axis=-1)
            st_weights_NK = jax.nn.one_hot(k_idx_N, self.num_codes, dtype=scores_NK.dtype)
        else:
            # Train: Gumbel-Softmax with a straight-through estimator on the weights.
            if rngs is None:
                raise ValueError("rngs is required for the training (Gumbel) path; got None")
            noised_NK = scores_NK + jax.random.gumbel(_gumbel_key(rngs), scores_NK.shape, dtype=scores_NK.dtype)
            soft_NK = jax.nn.softmax(noised_NK, axis=-1)  # differentiable
            k_idx_N = jnp.argmax(soft_NK, axis=-1)  # hard selection (non-differentiable)
            hard_NK = jax.nn.one_hot(k_idx_N, self.num_codes, dtype=soft_NK.dtype)
            # STE: forward uses hard (discrete), backward uses soft (differentiable).
            st_weights_NK = soft_NK + jax.lax.stop_gradient(hard_NK - soft_NK)

        indices_N = k_idx_N.astype(jnp.int32)

        # Implicit codebook = bias · kernel; (K,1)·(K,C) → (K,C). The matmul keeps
        # the op differentiable w.r.t. the MLR parameters. Computed in the manifold's dtype, as
        # the scores are (float64 parameters must not promote a float32 layer): each factor is
        # cast before the product, as the scores cast kernel and bias.
        codes_KC = manifold._cast(self.mlr.bias[...]) * manifold._cast(self.mlr.kernel[...])  # (K, C)
        # Layer weight GEMM: no `precision` kwarg, so it follows JAX's own
        # `jax_default_matmul_precision` (TF32 on Ampere/Hopper). See hyperbolix.utils.precision.
        z_q_NC = jnp.matmul(st_weights_NK, codes_KC)  # (N, C) — gradient flows to the MLR

        perplexity = _codebook_perplexity(indices_N, self.num_codes)
        return PoincareVQOutput(
            quantized=z_q_NC.astype(self.out_dtype),
            indices=indices_N,
            loss=jnp.zeros((), dtype=z_NC.dtype),  # HyperVQ is reconstruction-only
            perplexity=perplexity,
            z=z_NC,
        )
