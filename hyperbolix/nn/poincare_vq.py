"""Poincaré-ball vector quantization layers: the quantization step of a hyperbolic VQ-VAE.

Both take encoder features (Euclidean tangent vectors at the origin) and return the quantized
tangent vector for the decoder, the code indices and metrics. ``PoincareVQEmbedding`` (HVQ-VAE,
Chen et al. 2025) holds an explicit codebook buffer that moves only by a hyperbolic EMA (GGBall,
Bu et al. 2026). ``PoincareVQMLR`` (HyperVQ, Goswami et al. 2025) uses the hyperplanes of a
Poincaré MLR as an implicit codebook, trained by gradient.

Dimension key:
  N: flattened batch * spatial tokens     C: code / latent dim (= D)
  K: num_codes                            M: points to average
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.poincare import Poincare

from .poincare_batchnorm import _poincare_pair_midpoint, _poincare_segment_midpoint
from .poincare_regression import PoincarePPMLR

# Largest (rows, K, C) block of query-code pairs the nearest-code search forms at once, in elements (1 GiB in
# float32). Up to it the (N, K) distances are one dense computation; above it they go in row blocks of queries.
_SEARCH_PAIR_BUDGET = 1 << 28


def _nearest_code(z_NC: Array, codebook_KC: Array, manifold: Poincare, c: float) -> Array:
    """Index of the geodesically nearest code for every query, ``argmin_k d(z_n, e_k)``, as int32 (first on ties).

    The exact pairwise distance (``manifold.dist``); do not substitute a key built from contractions, which picks the
    wrong code on a far code cluster. Past ``_SEARCH_PAIR_BUDGET`` pair elements the queries go in row blocks with
    the dense computation's distances and argmin. No gradient flows through the index, so the blocks need no
    checkpoint.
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
        Decoder input, a tangent vector at the origin in the compute dtype (the layer's ``dtype``,
        or the input's when it is None). Carries the straight-through gradient.
    indices : Array, shape (N,), int32
        Selected code index per token. Feeds perplexity and the EMA update.
    loss : Array, scalar
        Auxiliary loss to add to the reconstruction loss: the commitment term for the embedding
        layer, ``0`` for the MLR layer (HyperVQ is reconstruction-only). In the compute dtype.
    perplexity : Array, scalar float32
        Codebook usage perplexity ``exp(-Σ p_k log p_k)`` in ``[1, num_codes]``.
    z : Array, shape (N, C)
        Encoder points lifted onto the ball (``expmap_0`` of the input), in the compute dtype;
        pass it to ``PoincareVQEmbedding.ema_update``.
    """

    quantized: Array
    indices: Array
    loss: Array
    perplexity: Array
    z: Array


def _codebook_perplexity(indices_N: Array, num_codes: int) -> Array:
    """Codebook perplexity ``exp(-Σ_k p_k log p_k)``, a float32 metric in ``[1, num_codes]``.

    1 means a single code is picked (collapse), ``num_codes`` uniform usage. ``+1e-10`` guards
    ``log(0)`` for unused codes.
    """
    # Counts per code from a segment sum, with no (N, K) one-hot.
    counts_K = jax.ops.segment_sum(jnp.ones(indices_N.shape, dtype=jnp.float32), indices_N, num_codes)  # (K,)
    p_K = counts_K / indices_N.shape[0]  # (K,) batch usage frequency per code
    entropy = -jnp.sum(p_K * jnp.log(p_K + 1e-10))  # nats
    return jnp.exp(entropy).astype(jnp.float32)


class PoincareVQEmbedding(nnx.Module):
    """Poincaré-ball vector quantizer with an EMA codebook (HVQ-VAE, Chen et al. 2025).

    The forward pass lifts the encoder output ``x`` to ``z = expmap_0(x)``, picks the geodesically
    nearest code ``q = codebook[k]``, ``k = argmin_k d(z, e_k)``, and returns
    ``quantized = x + sg(logmap_0(q) - x)``, the copy-gradient straight-through estimator (§3.2):
    its value is ``logmap_0(q)`` and its gradient flows to the encoder through ``x``.

    The codebook is an ``nnx.Variable`` buffer, not a parameter, so
    ``nnx.Optimizer(..., wrt=nnx.Param)`` ignores it, and it receives no gradient. It moves only
    through ``ema_update``, the hyperbolic EMA of GGBall (Bu et al. 2026, Eqs. 41-42), called in the
    train step after ``optimizer.update``.

    Parameters
    ----------
    num_codes : int
        Codebook size ``K``.
    dim : int
        Code / latent dimension ``C``.
    rngs : nnx.Rngs
        RNGs for codebook initialisation.
    init_scale : float
        Standard deviation of the zero-centered Gaussian codebook init (default: 1e-3), small so
        that the codes start well inside the ball.
    commitment_weight : float
        Weight of the commitment loss ``E[d(z, sg(q))]`` returned in ``output.loss`` (default:
        0.5, the reference's ``ω₃``).
    squared_commitment : bool
        Use the squared distance ``d²`` in the commitment loss, as GGBall does, instead of HVQ-VAE's
        ``d`` (default: False). With ``d²`` the encoder gradient vanishes as ``z → q``; with ``d``
        its magnitude stays about constant near the code.
    ema_decay : float
        ``β`` in Eq. 42, the weight of the code's old position, and the decay of the usage EMA
        (default: 0.99). Keep it in ``[0, 1]``: above 1 the new point gets a negative weight, and a
        code can become NaN.
    dead_code_threshold : float
        Usage below which a code is revived (default: 1.0).
    dead_code_revival : bool
        Enable GGBall's dead-code revival in ``ema_update`` (default: False).
    dtype : DTypeLike or None
        Compute and output dtype; ``None`` (the default) = the input's dtype.
    param_dtype : DTypeLike
        Dtype of the init draw and storage dtype of the codebook and usage buffers, but at least
        float32 for storage, because a bfloat16 EMA stops moving (default: jnp.float32).
    """

    def __init__(
        self,
        *,
        num_codes: int,
        dim: int,
        rngs: nnx.Rngs,
        init_scale: float = 1e-3,
        commitment_weight: float = 0.5,
        squared_commitment: bool = False,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 1.0,
        dead_code_revival: bool = False,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ) -> None:
        self.num_codes = num_codes
        self.dim = dim
        self.commitment_weight = commitment_weight
        self.squared_commitment = squared_commitment
        self.ema_decay = ema_decay
        self.dead_code_threshold = dead_code_threshold
        self.dead_code_revival = dead_code_revival
        self.dtype = dtype

        # Projected at a nominal c = 1, since the curvature is not known here; the forward pass and
        # ema_update project again at the call-time c. Stored in at least float32: a bfloat16 EMA with
        # decay 0.99 stops moving once the update falls under its resolution.
        stats_dtype = jnp.promote_types(param_dtype, jnp.float32)
        init_KC = jax.random.normal(rngs.params(), (num_codes, dim), dtype=param_dtype) * init_scale
        init_KC = jax.vmap(Poincare(dtype=stats_dtype).proj, in_axes=(0, None))(init_KC, 1.0)
        self.codebook = nnx.Variable(init_KC.astype(stats_dtype))

        # Usage EMA for dead-code revival, starting at 2·threshold so a new code gets a grace window.
        self.cluster_size = nnx.Variable(jnp.full((num_codes,), 2.0 * dead_code_threshold, dtype=stats_dtype))

    def __call__(self, x: Float[Array, "N C"], c: float) -> PoincareVQOutput:
        """Quantize the encoder output ``x``, Euclidean tangent vectors at the origin, at curvature ``c``.

        The nearest code is the exact geodesic argmin. Past ``N * K * C = 2^28`` pair elements the
        search runs in row blocks of at most ``2^28`` elements (or one row if ``K * C > 2^28``), with
        the dense search's indices and tie-breaking. Under ``vmap``, temporary memory scales with the
        mapped batch size.
        """
        # Cast once, so the straight-through sum and every output are in the compute dtype.
        x_NC = x if self.dtype is None else jnp.asarray(x, dtype=self.dtype)
        manifold = Poincare(dtype=jnp.result_type(x_NC))

        # expmap_0 takes a single vector and must be vmapped.
        z_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_NC, c)  # (N, C) on ball

        # The stored codebook is projected at the call-time c first: the init could only use a nominal c.
        codebook_KC = jax.vmap(manifold.proj, in_axes=(0, None))(self.codebook[...], c)  # (K, C)
        indices_N = _nearest_code(z_NC, codebook_KC, manifold, c)  # (N,)
        q_NC = codebook_KC[indices_N]  # (N, C) selected codes on the ball

        # Copy-gradient STE in the tangent space at the origin (§3.2). logmap_0 runs over whichever is
        # fewer, the K codes (then gathered) or the N selected codes: the same per-row map either way.
        logmap_0 = jax.vmap(manifold.logmap_0, in_axes=(0, None))
        if codebook_KC.shape[0] <= z_NC.shape[0]:
            q_tangent_NC = logmap_0(codebook_KC, c)[indices_N]  # (K, C) -> (N, C)
        else:
            q_tangent_NC = logmap_0(q_NC, c)  # (N, C)
        quantized_NC = x_NC + jax.lax.stop_gradient(q_tangent_NC - x_NC)

        # Commitment loss. The codebook term E[d(sg(z), q)] is dropped: the EMA moves the codebook.
        # `sqdist`, not `dist ** 2`, whose Hessian is 0 for a query that equals its code.
        commit_fn = manifold.sqdist if self.squared_commitment else manifold.dist
        commit_N = jax.vmap(commit_fn, in_axes=(0, 0, None))(z_NC, jax.lax.stop_gradient(q_NC), c)
        loss = self.commitment_weight * jnp.mean(commit_N)

        perplexity = _codebook_perplexity(indices_N, self.num_codes)
        return PoincareVQOutput(
            quantized=quantized_NC,
            indices=indices_N,
            loss=loss,
            perplexity=perplexity,
            z=z_NC,
        )

    def ema_update(
        self,
        z: Float[Array, "N C"],
        indices: Array,
        c: float,
        *,
        reset_key: Array | None = None,
    ) -> Array:
        """In-place hyperbolic EMA update of the codebook (GGBall Eqs. 41-42); call it after ``optimizer.update``.

        Each code moves to the two-point gyromidpoint of its old position, weight ``ema_decay``, and
        the gyromidpoint ``μ_j`` (Eq. 41) of the encoder points assigned to it this batch, weight
        ``1 - ema_decay``. Codes with no assigned point stay. With ``dead_code_revival``, a code whose
        usage EMA falls below ``dead_code_threshold`` is replaced by a random encoder point of this
        batch, drawn with ``reset_key``, which is then required (``ValueError`` without it). Pass
        ``output.z``, ``output.indices`` and the forward pass's ``c``. Mutates ``self.codebook`` and
        ``self.cluster_size`` and returns the number of codes revived (0 with revival off). Runs in
        the dtype of ``z``, but at least float32.
        """
        z_NC, indices_N = z, indices
        # At least float32: in bfloat16 the blend's steps (1 - decay)·(mu - code) round away.
        manifold = Poincare(dtype=jnp.promote_types(jnp.result_type(z_NC), jnp.float32))
        K = self.num_codes
        dtype = manifold.dtype
        decay = self.ema_decay

        z_NC = z_NC.astype(dtype)
        # Projected at the call-time c, as in the forward, so an untouched code is stored on the ball.
        old_KC = jax.vmap(manifold.proj, in_axes=(0, None))(self.codebook[...].astype(dtype), c)  # (K, C)

        # Points per code, the indicator w_ij of Eq. 41 summed by a segment sum (no (N, K) one-hot). An
        # index outside [0, K) counts nowhere.
        counts_K = jax.ops.segment_sum(jnp.ones(indices_N.shape, dtype=dtype), indices_N, K)  # (K,)
        has_pts_K = counts_K > 0  # (K,) codes touched this batch

        # Eq. 41 from segment sums, with no (K, N, C) tensor.
        mu_KC = _poincare_segment_midpoint(z_NC, indices_N, K, manifold, c)  # (K, C)

        # Eq. 42: the gyromidpoint of {c_j^t, μ_j} with weights (β, 1-β), taken as one two-point
        # midpoint. Do not evaluate the brackets per operand and add them by Möbius addition: that
        # breaks the fixed point blend(x, x) = x and drifts the codebook toward the boundary.
        beta = jnp.asarray(decay, dtype=dtype)
        new_KC = _poincare_pair_midpoint(old_KC, mu_KC, beta, manifold, c)  # (K, C)

        updated_KC = jnp.where(has_pts_K[:, None], new_KC, old_KC)  # (K, C)

        new_cluster_size_K = decay * self.cluster_size[...] + (1.0 - decay) * counts_K  # (K,)

        n_dead = jnp.asarray(0, dtype=jnp.int32)
        if self.dead_code_revival:
            if reset_key is None:
                raise ValueError("ema_update requires reset_key when dead_code_revival=True")
            dead_K = new_cluster_size_K < self.dead_code_threshold  # (K,)
            reset_rows_K = jax.random.randint(reset_key, (K,), 0, z_NC.shape[0], dtype=jnp.int32)  # (K,), x64-independent
            revival_KC = z_NC[reset_rows_K]  # (K, C), `expmap_0` points of the forward, already on the ball
            updated_KC = jnp.where(dead_K[:, None], revival_KC, updated_KC)
            # A revived code gets the initial usage credit back.
            revived_credit = jnp.asarray(2.0 * self.dead_code_threshold, dtype=dtype)
            new_cluster_size_K = jnp.where(dead_K, revived_credit, new_cluster_size_K)
            n_dead = jnp.sum(dead_K).astype(jnp.int32)

        self.codebook[...] = updated_KC.astype(self.codebook[...].dtype)
        self.cluster_size[...] = new_cluster_size_K.astype(self.cluster_size[...].dtype)
        return n_dead


def _gumbel_key(rngs: nnx.Rngs) -> Array:
    """Key for the Gumbel draw: ``default``, else ``gumbel``, else the first stream other than ``params``, else ``params``.

    ``params`` comes last because drawing from it advances its counter, so a later initialization
    from the same ``Rngs`` would draw different weights.
    """
    if "default" in rngs:
        return rngs()
    if "gumbel" in rngs:
        return rngs["gumbel"]()  # item access: `rngs.gumbel` is the Rngs sampling method
    names = sorted(list(rngs), key=lambda name: name == "params")  # stable: `params` moves last
    if not names:
        raise ValueError("rngs has no RNG stream to draw the Gumbel noise from")
    return rngs[names[0]]()


class PoincareVQMLR(nnx.Module):
    """Poincaré-ball vector quantizer with an implicit MLR codebook (HyperVQ, Goswami et al. 2025).

    Quantization as classification: a ``PoincarePPMLR`` scores each token against ``num_codes``
    hyperplanes, a code is sampled by Gumbel-softmax with a straight-through estimator on the
    categorical weights, and the quantized vector is ``z_q = st_weights @ codes`` with the implicit
    codebook ``codes = bias · kernel`` (offsets times normals). The estimator sits on the weights,
    not on ``z_q``, so the gradient reaches the MLR parameters and plain ``optax.adam`` trains
    them. HyperVQ is reconstruction-only, so ``output.loss`` is 0. ``model.eval()`` sets
    ``deterministic``, which replaces the Gumbel sample by the argmax; ``model.train()`` unsets it.

    Parameters
    ----------
    num_codes : int
        Codebook size ``K`` (= MLR ``out_dim``).
    dim : int
        Code / latent dimension ``C`` (= MLR ``in_dim``).
    rngs : nnx.Rngs
        RNGs for the MLR parameter init.
    dtype : DTypeLike or None
        Compute and output dtype; ``None`` (the default) = the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the MLR parameters (default: jnp.float32).
    score_form : str
        How the code scores' ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``,
        as in ``PoincarePPMLR`` with ``input_space="tangent"``: ``"combined"`` keeps a large offset
        ``|2√c·bias|`` from multiplying the float32 error of a far input near a code's hyperplane (on
        an A100 at scaled radius 10, offset 4: 0.14 → 7.6e-5 in the logit, measured on that head), at
        the cost of one (N, num_codes, dim) array of differences, which the gradient can hold in
        memory: in float32 it is 4.3 GB for 16,384 spatial tokens and 1,024 codes of dimension 64.
        ``"direct"`` is therefore the choice for large token grids or codebooks. It is stored on the
        inner head (``self.mlr.score_form``), which validates it. Static.
    """

    def __init__(
        self,
        *,
        num_codes: int,
        dim: int,
        rngs: nnx.Rngs,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        score_form: str = "direct",
    ) -> None:
        self.num_codes = num_codes
        self.dim = dim
        self.dtype = dtype
        self.deterministic = False
        # Holds the hyperplanes and `score_form`. `__call__` scores tangent input on these parameters
        # directly; input_space="manifold" keeps a direct call of `self.mlr` on ball points working.
        self.mlr = PoincarePPMLR(
            in_dim=dim,
            out_dim=num_codes,
            input_space="manifold",
            rngs=rngs,
            param_dtype=param_dtype,
            score_form=score_form,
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
        x: Float[Array, "N C"],
        c: float,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> PoincareVQOutput:
        """Quantize the encoder output ``x``, Euclidean tangent vectors at the origin, at curvature ``c``.

        ``rngs`` supplies the Gumbel noise and is required while training; at eval
        (``deterministic=True``) it may be ``None``. The noise comes from its ``default`` stream,
        else its ``gumbel`` stream, else its first stream other than ``params``, else ``params``
        (which then advances).
        """
        # Cast once, so the straight-through sum and every output are in the compute dtype.
        x_NC = x if self.dtype is None else jnp.asarray(x, dtype=self.dtype)
        manifold = Poincare(dtype=jnp.result_type(x_NC))

        # Scored without forming the ball point, whose float32 lift saturates at the ceiling
        # (√c‖x‖ ≈ 6.32 at c = 1); below it, the scores of `self.mlr(expmap_0(x))` up to rounding.
        scores_NK = manifold._compute_mlr_pp_tangent(
            x_NC, self.mlr.kernel[...], self.mlr.bias[...], c, score_form=self.mlr.score_form
        )  # (N, K)
        # Returned as `output.z`.
        z_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_NC, c)  # (N, C) on ball

        if self.deterministic:
            k_idx_N = jnp.argmax(scores_NK, axis=-1)
            st_weights_NK = jax.nn.one_hot(k_idx_N, self.num_codes, dtype=scores_NK.dtype)
        else:
            if rngs is None:
                raise ValueError("rngs is required for the training (Gumbel) path; got None")
            noised_NK = scores_NK + jax.random.gumbel(_gumbel_key(rngs), scores_NK.shape, dtype=scores_NK.dtype)
            soft_NK = jax.nn.softmax(noised_NK, axis=-1)  # differentiable
            k_idx_N = jnp.argmax(soft_NK, axis=-1)
            hard_NK = jax.nn.one_hot(k_idx_N, self.num_codes, dtype=soft_NK.dtype)
            # Straight-through: the value is the one-hot, the gradient the softmax's.
            st_weights_NK = soft_NK + jax.lax.stop_gradient(hard_NK - soft_NK)

        indices_N = k_idx_N.astype(jnp.int32)

        # Implicit codebook bias · kernel, (K, 1)·(K, C) → (K, C), in the compute dtype: float64
        # parameters must not promote a float32 layer.
        codes_KC = manifold._cast(self.mlr.bias[...]) * manifold._cast(self.mlr.kernel[...])  # (K, C)
        # A weight GEMM on tangent vectors: JAX's default precision (TF32 on Ampere/Hopper).
        z_q_NC = jnp.matmul(st_weights_NK, codes_KC)  # (N, C) — gradient flows to the MLR

        perplexity = _codebook_perplexity(indices_N, self.num_codes)
        return PoincareVQOutput(
            quantized=z_q_NC,
            indices=indices_N,
            loss=jnp.zeros((), dtype=z_NC.dtype),  # HyperVQ is reconstruction-only
            perplexity=perplexity,
            z=z_NC,
        )
