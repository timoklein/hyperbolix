"""CO-SNE: dimensionality reduction and visualization for hyperbolic data (Guo, Guo and Yu, CVPR 2022).

A hyperbolic t-SNE whose magnitude loss also preserves each point's distance to the origin. A
functional core (jit-friendly) sits under the sklearn-style ``CoSNE`` class; all embedding work
runs on the Poincaré ball.

Differences from the reference implementation
---------------------------------------------
- Exact ``jax.grad`` gradients of the declared losses. The reference's hand-derived gradients
  use ``1 - ‖y‖`` where Eq. 13 needs ``1 - ‖y‖²``, miss a ``1/gamma²`` chain factor and drop the
  magnitude loss's ``1/N``. Their structure is kept (Riemannian scaling of the KL gradient only,
  projected gradient descent without momentum, two stages), so the reference learning rates do
  not transfer; the defaults are calibrated (see ``CoSNE``).
- Re-projection onto the ball by a norm clip. The reference subtracts ``1e-5`` per coordinate,
  which can land outside the ball when ``Σyᵢ < 0``.
- Fixed-length ``lax.scan`` stages without early stopping, progress checks or per-point gains.
- Any curvature ``c``, one for both spaces, passed at fit time (the reference fixes ``c = 1``).
  Balls of equal ``c`` have equal radius, so the magnitude loss compares like with like.

Dimension key: N number of points, D input spatial dim, K embedding dim, S number of iterations.

References
----------
Guo, Guo, Yu. "CO-SNE: Dimensionality Reduction and Visualization for Hyperbolic Data." CVPR 2022.
van der Maaten, Hinton. "Visualizing Data using t-SNE." JMLR 2008.
"""

import functools
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from ..manifolds import Manifold, Poincare
from ..manifolds._gyrovector_core import _proj
from ..manifolds.poincare import _dist, _egrad2rgrad, _sqdist
from ..manifolds.protocol import ScalarCurvature
from ..utils.helpers import compute_pairwise_distances
from ..utils.math_utils import cap_at, floor_at
from ._input_models import clean, input_model, map_batch

# Floor of P and Q, float64 eps in every dtype, as sklearn's MACHINE_EPSILON. Float32 eps would put most of a
# large-N joint P at the floor and add spurious uniform attraction; 2.2e-16 is representable in float32.
_MACHINE_EPS = float(jnp.finfo(jnp.float64).eps)

# -------------------------------------------------------------------------------------
# Functional core — high-dimensional similarities (paper Eq. 2)
# -------------------------------------------------------------------------------------


def conditional_probabilities(
    dist_NN: Float[Array, "N N"],
    perplexity: Float[Array, ""] | float,
    *,
    n_steps: int = 100,
) -> Float[Array, "N N"]:
    """Row-stochastic conditional similarities ``p_{j|i}`` (paper Eq. 2, as in t-SNE).

    Squares the plain distance matrix, then calibrates per row a precision ``βᵢ = 1/(2sigmaᵢ²)`` so that
    row ``i`` has entropy ``ln(perplexity)`` nats, by sklearn's binary search, vectorized over rows
    and run for a fixed ``n_steps`` in a ``lax.fori_loop``. Rows with all distances equal converge to
    the uniform distribution.

    Parameters
    ----------
    dist_NN : Array
        Plain (not squared) pairwise geodesic distance matrix, shape ``(N, N)``.
    perplexity : float
        Target perplexity, the effective number of neighbors; below ``N``.
    n_steps : int, optional
        Number of bisection steps, static (default: 100).

    Returns
    -------
    Array
        Conditional similarities ``P``, shape ``(N, N)``; rows sum to 1, the diagonal is 0.
    """
    dtype = dist_NN.dtype
    n_points = dist_NN.shape[0]
    d2_NN = dist_NN**2  # Eq. 2 uses squared hyperbolic distances
    offdiag_NN = ~jnp.eye(n_points, dtype=bool)
    log_perp = jnp.log(jnp.asarray(perplexity, dtype=dtype))  # target entropy (nats)

    inf = jnp.asarray(jnp.inf, dtype=dtype)
    # Shift each row's d² by its minimum over j ≠ i: the normalized row is unchanged and its largest entry is
    # exp(0) = 1. Unshifted, a whole row underflows to 0 once the nearest neighbour sits at d² of a few hundred,
    # and the bisection steers by a wrong entropy.
    d2_min_N = jnp.min(jnp.where(offdiag_NN, d2_NN, inf), axis=1)  # (N,)
    d2_NN = jnp.where(offdiag_NN, d2_NN - d2_min_N[:, None], 0.0)  # (N, N), ≥ 0 off the diagonal
    beta_N = jnp.ones((n_points,), dtype=dtype)
    beta_min_N = jnp.full((n_points,), -inf, dtype=dtype)
    beta_max_N = jnp.full((n_points,), inf, dtype=dtype)

    def _row_entropy(beta_N: Float[Array, "N"]) -> tuple[Float[Array, "N N"], Float[Array, "N"], Float[Array, "N"]]:
        # Unnormalized similarities exp(-(d² - min d²)·β), diagonal masked to 0.
        p_NN = jnp.where(offdiag_NN, jnp.exp(-d2_NN * beta_N[:, None]), 0.0)
        # After the shift each row holds exp(0) = 1 at its nearest neighbour, so the sum is at least 1.
        sum_p_N = jnp.sum(p_NN, axis=1)
        # H(Pᵢ) = ln(Σ pᵢ) + βᵢ·Σ(d²·pᵢ)/Σ pᵢ  (Shannon entropy of the normalized row, nats; exact for the
        # shifted d² and pᵢ, since the shift cancels between the two terms).
        entropy_N = jnp.log(sum_p_N) + beta_N * jnp.sum(d2_NN * p_NN, axis=1) / sum_p_N
        return p_NN, sum_p_N, entropy_N

    def _body(_step: int, carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        beta_N, beta_min_N, beta_max_N = carry
        _, _, entropy_N = _row_entropy(beta_N)
        # Entropy too high ⇒ row too diffuse ⇒ sharpen by increasing β.
        too_high_N = entropy_N > log_perp
        new_beta_min_N = jnp.where(too_high_N, beta_N, beta_min_N)
        new_beta_max_N = jnp.where(too_high_N, beta_max_N, beta_N)
        # Cap the doubling: with coincident points the target entropy can be unreachable, and an unbounded β
        # overflows to inf and gives 0·inf = NaN on the zero-distance entries.
        beta_capped_N = cap_at(beta_N * 2.0, jnp.asarray(jnp.finfo(dtype).max / 4.0, dtype=dtype))
        beta_up_N = jnp.where(jnp.isinf(beta_max_N), beta_capped_N, (beta_N + beta_max_N) / 2.0)
        beta_down_N = jnp.where(jnp.isinf(beta_min_N), beta_N / 2.0, (beta_N + beta_min_N) / 2.0)
        new_beta_N = jnp.where(too_high_N, beta_up_N, beta_down_N)
        return new_beta_N, new_beta_min_N, new_beta_max_N

    beta_N, _, _ = jax.lax.fori_loop(0, n_steps, _body, (beta_N, beta_min_N, beta_max_N))
    p_NN, sum_p_N, _ = _row_entropy(beta_N)
    return p_NN / sum_p_N[:, None]


def joint_probabilities(
    dist_NN: Float[Array, "N N"],
    perplexity: Float[Array, ""] | float,
) -> Float[Array, "N N"]:
    """Symmetric joint similarities ``P`` (paper Eq. 2, symmetrized t-SNE affinities).

    ``P = cond + condᵀ``, normalized to sum to 1, with the off-diagonal floored at float64 machine
    epsilon and the diagonal set to 0, as sklearn's ``_joint_probabilities`` does.

    Parameters
    ----------
    dist_NN : Array
        Plain (not squared) pairwise geodesic distance matrix, shape ``(N, N)``.
    perplexity : float
        Target perplexity; below ``N``.

    Returns
    -------
    Array
        Joint similarities ``P``, shape ``(N, N)``; ``ΣP ≈ 1``, off-diagonal ``≥ eps``, diagonal 0.
    """
    eps = _MACHINE_EPS
    n_points = dist_NN.shape[0]
    cond_NN = conditional_probabilities(dist_NN, perplexity)
    p_NN = cond_NN + cond_NN.T
    p_NN = p_NN / jnp.sum(p_NN)  # every conditional row sums to 1, so the total is 2N
    offdiag_NN = ~jnp.eye(n_points, dtype=bool)
    return jnp.where(offdiag_NN, floor_at(p_NN, eps), 0.0)


# -------------------------------------------------------------------------------------
# Functional core — low-dimensional similarities (paper Eq. 9 / reference kernel)
# -------------------------------------------------------------------------------------


def low_dim_probabilities(
    y_NK: Float[Array, "N K"],
    gamma: Float[Array, ""] | float,
    c: ScalarCurvature,
    *,
    exact_cauchy: bool = False,
) -> Float[Array, "N N"]:
    """Heavy-tailed low-dimensional similarities ``Q`` on the Poincaré ball (paper Eq. 9).

    The Student-t kernel ``(1 + u/dof)^(-(dof+1)/2)`` with ``dof = max(K-1, 1)`` on the pairwise ball
    distances ``d``, normalized to a joint distribution with zero diagonal and the off-diagonal
    floored at ``eps``. The default argument ``u = d/gamma²`` is the authors' code, which produced
    the published figures and is used by HycoCLIP; ``exact_cauchy=True`` gives Eq. 9's
    ``u = d²/gamma²``. At ``K = 2`` the kernel is ``(1 + u)⁻¹``.

    Parameters
    ----------
    y_NK : Array
        Poincaré ball coordinates of the embedding, shape ``(N, K)``.
    gamma : float
        Kernel scale (paper default 0.1).
    c : ScalarCurvature
        Curvature, positive, cast to the dtype of ``y_NK``.
    exact_cauchy : bool, optional
        Use Eq. 9's squared-distance kernel instead of the plain-distance one (default: False).

    Returns
    -------
    Array
        Similarities ``Q``, shape ``(N, N)``; off-diagonal ``≥ eps``, diagonal 0.
    """
    dtype = y_NK.dtype
    c = jnp.asarray(c, dtype=dtype)  # the embedding's dtype decides: a float64 c must not promote Q (or the KL)
    eps = _MACHINE_EPS
    n_points, n_components = y_NK.shape

    # `_sqdist`, not `_dist ** 2`, whose Hessian is 0 for two points with the same coordinates.
    pair_fn = functools.partial(_sqdist if exact_cauchy else _dist, c=c)
    u_NN = jax.vmap(jax.vmap(pair_fn, in_axes=(None, 0)), in_axes=(0, None))(y_NK, y_NK)  # d² or d
    u_NN = u_NN / jnp.asarray(gamma, dtype=dtype) ** 2
    dof = jnp.asarray(max(n_components - 1, 1), dtype=dtype)  # Student-t dof (static shape ⇒ concrete)
    kernel_NN = (1.0 + u_NN / dof) ** (-(dof + 1.0) / 2.0)

    offdiag_NN = ~jnp.eye(n_points, dtype=bool)
    kernel_NN = jnp.where(offdiag_NN, kernel_NN, 0.0)  # zero diagonal BEFORE normalizing
    sum_kernel = floor_at(jnp.sum(kernel_NN), eps)
    return jnp.where(offdiag_NN, floor_at(kernel_NN / sum_kernel, eps), 0.0)


# -------------------------------------------------------------------------------------
# Functional core — losses
# -------------------------------------------------------------------------------------


def kl_divergence_loss(
    y_NK: Float[Array, "N K"],
    p_NN: Float[Array, "N N"],
    gamma: Float[Array, ""] | float,
    c: ScalarCurvature,
    *,
    exact_cauchy: bool = False,
) -> Float[Array, ""]:
    """t-SNE KL divergence ``Σ_{i≠j} p·ln(p/q)``, with ``q`` recomputed from ``y_NK``.

    ``p`` and ``q`` are set to 1 on the diagonal inside the ``log``, so the masked terms are zero
    with a finite gradient rather than ``0·∞``. During early exaggeration it is called with
    ``p = P·early_exaggeration``.

    Parameters
    ----------
    y_NK : Array
        Poincaré ball coordinates of the embedding, shape ``(N, K)``.
    p_NN : Array
        High-dimensional joint similarities, possibly exaggerated, shape ``(N, N)``.
    gamma : float
        Kernel scale.
    c : ScalarCurvature
        Curvature, positive, cast to the dtype of ``y_NK``.
    exact_cauchy : bool, optional
        Kernel form, passed to ``low_dim_probabilities``.

    Returns
    -------
    Array
        Scalar KL divergence.
    """
    n_points = y_NK.shape[0]
    q_NN = low_dim_probabilities(y_NK, gamma, c, exact_cauchy=exact_cauchy)
    offdiag_NN = ~jnp.eye(n_points, dtype=bool)
    p_safe_NN = jnp.where(offdiag_NN, p_NN, 1.0)  # 1.0 on the diagonal ⇒ log finite, gradient safe
    q_safe_NN = jnp.where(offdiag_NN, q_NN, 1.0)
    log_ratio_NN = jnp.log(p_safe_NN) - jnp.log(q_safe_NN)
    kl_NN = jnp.where(offdiag_NN, p_NN * log_ratio_NN, 0.0)
    return jnp.sum(kl_NN)


def magnitude_loss(
    y_NK: Float[Array, "N K"],
    x_sqnorms_N: Float[Array, "N"],
) -> Float[Array, ""]:
    """Magnitude loss ``(1/N)·Σᵢ(‖xᵢ‖² - ‖yᵢ‖²)²`` (paper Eq. 10).

    Ties each embedded point's squared ball norm to that of its input point, which preserves the
    depth in the hierarchy that the KL term alone discards. Includes the ``1/N`` that the
    reference's gradient drops.

    Parameters
    ----------
    y_NK : Array
        Poincaré ball coordinates of the embedding, shape ``(N, K)``.
    x_sqnorms_N : Array
        Squared Euclidean ball norms ``‖xᵢ‖²`` of the input points, shape ``(N,)``.

    Returns
    -------
    Array
        Scalar magnitude loss.
    """
    y_sqnorms_N = jnp.sum(y_NK**2, axis=1)
    return jnp.mean((x_sqnorms_N - y_sqnorms_N) ** 2)


# -------------------------------------------------------------------------------------
# Functional core — fit
# -------------------------------------------------------------------------------------


def _check_perplexity(perplexity: Float[Array, ""] | float, n_points: int) -> None:
    """Raise ``ValueError`` unless ``0 < perplexity < n_points``; a traced perplexity (under ``jit``) is not checked."""
    try:
        value = float(np.asarray(perplexity))
    except jax.errors.TracerArrayConversionError:
        return
    if not 0.0 < value < n_points:  # also rejects NaN
        raise ValueError(f"perplexity must be positive and < n_points ({n_points}), got {value}.")


def fit_cosne(
    dist_NN: Float[Array, "N N"],
    x_sqnorms_N: Float[Array, "N"],
    c: ScalarCurvature,
    key: PRNGKeyArray,
    *,
    n_components: int,
    perplexity: Float[Array, ""] | float,
    gamma: Float[Array, ""] | float,
    learning_rate: Float[Array, ""] | float,
    learning_rate_h: Float[Array, ""] | float,
    early_exaggeration: Float[Array, ""] | float,
    n_iter: int,
    exploration_n_iter: int,
    exact_cauchy: bool = False,
) -> tuple[Float[Array, "N K"], Float[Array, "S"], Float[Array, "S"], Float[Array, ""]]:
    """Fit a CO-SNE embedding from the input distance matrix and squared ball norms.

    These two statistics are all CO-SNE needs, so a precomputed-distance workflow (HycoCLIP) can
    call this directly. Two stages of projected gradient descent on the Poincaré ball: exploration
    for ``min(exploration_n_iter, n_iter)`` steps on the KL of the exaggerated ``P`` alone, then the
    remaining steps on the KL of the plain ``P`` plus the magnitude loss. Each step applies one
    Euclidean update, the KL gradient scaled by ``(1 - c‖y‖²)²/4`` and the magnitude gradient
    unscaled, and projects back onto the ball. The KL trace of the first stage is measured against
    the exaggerated ``P``, so it jumps at the stage boundary; ``final_kl`` is evaluated on the plain
    ``P``. The floating scalars and ``x_sqnorms_N`` are cast to the dtype of ``dist_NN``, which the
    fit computes in and returns.

    Parameters
    ----------
    dist_NN : Array
        Pairwise geodesic distance matrix of the input on the Poincaré ball, shape ``(N, N)``.
    x_sqnorms_N : Array
        Squared Euclidean ball norms of the input points, shape ``(N,)``.
    c : ScalarCurvature
        Curvature, positive, shared by input and embedding.
    key : PRNGKeyArray
        Random key for the ``0.01·N(0, I)`` embedding init.
    n_components : int
        Embedding dimension ``K``, static.
    perplexity : float
        Target perplexity, ``0 < perplexity < N``; a concrete value outside raises ``ValueError``.
    gamma : float
        Kernel scale of the low-dimensional similarities.
    learning_rate : float
        Step size of the KL gradient.
    learning_rate_h : float
        Step size of the magnitude gradient, used in the second stage only.
    early_exaggeration : float
        Factor on ``P`` during the first stage.
    n_iter : int
        Total number of iterations ``S``, static.
    exploration_n_iter : int
        Length of the first stage, static, clipped to ``n_iter``.
    exact_cauchy : bool, optional
        Kernel form, passed to the low-dimensional similarities.

    Returns
    -------
    tuple of Array
        ``(y_NK, kl_trace_S, h_trace_S, final_kl)``: the embedding ``(N, K)``, the KL and magnitude
        traces (length ``S`` each), and the final KL on the plain ``P``.
    """
    dtype = dist_NN.dtype
    n_points = dist_NN.shape[0]
    _check_perplexity(perplexity, n_points)

    # The data's dtype decides: under x64 a float64 scalar would promote the float32 update, and lax.scan
    # rejects a carry whose dtype changes.
    c = jnp.asarray(c, dtype=dtype)
    perplexity = jnp.asarray(perplexity, dtype=dtype)
    gamma = jnp.asarray(gamma, dtype=dtype)
    learning_rate = jnp.asarray(learning_rate, dtype=dtype)
    learning_rate_h = jnp.asarray(learning_rate_h, dtype=dtype)
    early_exaggeration = jnp.asarray(early_exaggeration, dtype=dtype)
    x_sqnorms_N = jnp.asarray(x_sqnorms_N, dtype=dtype)

    p_NN = joint_probabilities(dist_NN, perplexity)

    # Reference init 0.01·randn, projected: at a large c (from about 500 with K = 2) some draws lie outside the ball,
    # and an unprojected start would make the whole fit NaN.
    y0_NK = 0.01 * jax.random.normal(key, (n_points, n_components), dtype=dtype)
    y0_NK = jax.vmap(_proj, in_axes=(0, None))(y0_NK, c)

    kl_loss_fn = functools.partial(kl_divergence_loss, exact_cauchy=exact_cauchy)

    def _make_step(p_eff_NN: Float[Array, "N N"], lr_h_eff: Float[Array, ""]):
        def step_fn(y_NK: Float[Array, "N K"], _: None) -> tuple[Array, tuple[Array, Array]]:
            kl, grad_kl_NK = jax.value_and_grad(kl_loss_fn)(y_NK, p_eff_NN, gamma, c)
            rgrad_kl_NK = jax.vmap(_egrad2rgrad, in_axes=(0, 0, None))(grad_kl_NK, y_NK, c)  # KL grad only
            h, grad_h_NK = jax.value_and_grad(magnitude_loss)(y_NK, x_sqnorms_N)  # Euclidean magnitude grad
            y_new_NK = y_NK - learning_rate * rgrad_kl_NK - lr_h_eff * grad_h_NK
            y_new_NK = jax.vmap(_proj, in_axes=(0, None))(y_new_NK, c)
            return y_new_NK, (kl, h)

        return step_fn

    explore = min(exploration_n_iter, n_iter)  # static

    # Stage 1: exaggerated P, magnitude off (lr_h = 0).
    step1_fn = _make_step(p_NN * early_exaggeration, jnp.asarray(0.0, dtype=dtype))
    y_NK, (kl1_S, h1_S) = jax.lax.scan(step1_fn, y0_NK, None, length=explore)

    # Stage 2: unexaggerated P, magnitude on.
    step2_fn = _make_step(p_NN, jnp.asarray(learning_rate_h, dtype=dtype))
    y_NK, (kl2_S, h2_S) = jax.lax.scan(step2_fn, y_NK, None, length=n_iter - explore)

    kl_trace_S = jnp.concatenate([kl1_S, kl2_S])
    h_trace_S = jnp.concatenate([h1_S, h2_S])
    final_kl = kl_loss_fn(y_NK, p_NN, gamma, c)  # unexaggerated P
    return y_NK, kl_trace_S, h_trace_S, final_kl


# Module-level jitted function, shared across CoSNE instances so it does not recompile per instance. Static:
# the scan lengths and init shape (n_components, n_iter, exploration_n_iter) and the kernel branch.
_fit_jit = jax.jit(
    fit_cosne,
    static_argnames=("n_components", "n_iter", "exploration_n_iter", "exact_cauchy"),
)


# -------------------------------------------------------------------------------------
# sklearn-style class wrapper
# -------------------------------------------------------------------------------------


class CoSNE:
    """CO-SNE, hyperbolic t-SNE with magnitude preservation (Guo et al. 2022), sklearn style.

    Fits a low-dimensional Poincaré ball embedding that preserves pairwise similarities (the KL term)
    and each point's distance to the origin (the magnitude term). Poincaré ``(N, D)`` input embeds to
    ``(N, K)`` ball coordinates, hyperboloid ``(N, A)`` input to ``(N, K+1)`` hyperboloid points, and
    ProperVelocity, Klein and HalfSpace ``(N, D)`` input to ``(N, K)`` points of the same model.
    Input in every model but ProperVelocity (all of ℝᴰ) is projected onto its model first. It is
    non-parametric, so it has ``fit`` and ``fit_transform`` but no ``transform``. Every step forms
    dense ``O(N²)`` matrices, so budget memory beyond a few thousand points; fitting is most reliable
    in float64.

    Parameters
    ----------
    manifold : Manifold
        A ``Poincare``, ``Hyperboloid``, ``ProperVelocity``, ``Klein`` or ``HalfSpace`` instance; it
        sets the input and output model and the dtype.
    n_components : int, optional
        Embedding dimension ``K`` (default: 2).
    perplexity : float, optional
        Target perplexity, the effective number of neighbors, positive and below ``N`` (default:
        30.0, sklearn's).
    gamma : float, optional
        Kernel scale of the low-dimensional similarities (default: 0.1, the paper's).
    learning_rate : float, optional
        Step size of the KL gradient (default: 0.5). The exact gradients differ in scale from the
        reference's (the missing ``1/gamma²`` alone is about 100x at ``gamma = 0.1``), so its rates do
        not transfer. On a synthetic-cluster recovery test, values ``≥ 1`` overshoot and 0.1 makes the
        magnitude loss redundant; 0.5 keeps the KL stable and the magnitude term effective.
    learning_rate_h : float, optional
        Step size of the magnitude gradient, in the second stage only (default: 0.01, the paper's
        λ₂).
    early_exaggeration : float, optional
        Factor on ``P`` during the first stage (default: 12.0, sklearn's).
    n_iter : int, optional
        Total number of iterations (default: 1000).
    exploration_n_iter : int, optional
        Length of the first stage (default: 500, the paper's), clipped to ``n_iter``.
    exact_cauchy : bool, optional
        Use Eq. 9's kernel ``(1 + d²/gamma²)⁻¹`` instead of the authors' code's ``(1 + d/gamma²)⁻¹``
        (default: False).

    Attributes
    ----------
    embedding_ : Array
        The embedding in the input's model: ``(N, K+1)`` hyperboloid points for hyperboloid input,
        ``(N, K)`` coordinates otherwise.
    kl_divergence_ : Array
        Final KL divergence on the plain ``P``.
    losses_kl_ : Array
        KL trace, shape ``(S,)``; first-stage entries use the exaggerated ``P``.
    losses_h_ : Array
        Magnitude-loss trace, shape ``(S,)``, recorded in both stages.
    c_ : ScalarCurvature
        Curvature used at fit time.
    """

    def __init__(
        self,
        manifold: Manifold,
        *,
        n_components: int = 2,
        perplexity: float = 30.0,
        gamma: float = 0.1,
        learning_rate: float = 0.5,
        learning_rate_h: float = 0.01,
        early_exaggeration: float = 12.0,
        n_iter: int = 1000,
        exploration_n_iter: int = 500,
        exact_cauchy: bool = False,
    ) -> None:
        self._input_model = input_model(manifold, "CoSNE")

        self.manifold = manifold
        self.n_components = n_components
        self.perplexity = perplexity
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.learning_rate_h = learning_rate_h
        self.early_exaggeration = early_exaggeration
        self.n_iter = n_iter
        self.exploration_n_iter = exploration_n_iter
        self.exact_cauchy = exact_cauchy

        # All embedding work runs on the ball, in the input dtype.
        self._poincare = Poincare(dtype=manifold.dtype)

        # Fitted state (populated by fit()).
        self.embedding_: Array | None = None
        self.kl_divergence_: Array | None = None
        self.losses_kl_: Array | None = None
        self.losses_h_: Array | None = None
        self.c_: ScalarCurvature | None = None

    def _to_ball(self, x_ND: Float[Array, "N R"], c: ScalarCurvature) -> Float[Array, "N D"]:
        """Convert/clean input into Poincaré ball coordinates (N, D)."""
        x_cast = self._poincare._cast(x_ND)
        x_clean = clean(self._input_model, x_cast, c)  # hygiene before the isometry (mirrors HoroPCA)
        return map_batch(self._input_model.to_ball, x_clean, c)

    def fit(self, x_ND: Float[Array, "N R"], c: ScalarCurvature, key: PRNGKeyArray) -> "CoSNE":
        """Fit the embedding on ``x_ND`` at curvature ``c``.

        Parameters
        ----------
        x_ND : Array
            Input points, shape ``(N, A)`` for the hyperboloid, ``(N, D)`` for the other models.
        c : ScalarCurvature
            Curvature, positive; stored as ``c_``.
        key : PRNGKeyArray
            Random key for the embedding init.

        Returns
        -------
        CoSNE
            ``self``.
        """
        if x_ND.ndim != 2:
            raise ValueError(f"Expected a 2D array (n_points, dim), got shape {x_ND.shape}.")
        n_points = x_ND.shape[0]
        if self.n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {self.n_components}.")
        if n_points <= 1:
            raise ValueError(f"Need more than one point to embed, got {n_points}.")
        _check_perplexity(self.perplexity, n_points)  # `_fit_jit` traces perplexity, so check it here

        c_in = c
        # The manifold's dtype decides: a float64 `c` would otherwise promote the cleaned input, the
        # isometry maps and the embedding to float64. The fitted `c_` keeps the caller's value.
        c = self._poincare._cast_c(c)
        x_ball_ND = self._to_ball(x_ND, c)
        dist_NN = compute_pairwise_distances(x_ball_ND, self._poincare, c)
        x_sqnorms_N = jnp.sum(x_ball_ND**2, axis=1)

        y_NK, kl_trace_S, h_trace_S, final_kl = _fit_jit(
            dist_NN,
            x_sqnorms_N,
            c,
            key,
            n_components=self.n_components,
            perplexity=self.perplexity,
            gamma=self.gamma,
            learning_rate=self.learning_rate,
            learning_rate_h=self.learning_rate_h,
            early_exaggeration=self.early_exaggeration,
            n_iter=self.n_iter,
            exploration_n_iter=self.exploration_n_iter,
            exact_cauchy=self.exact_cauchy,
        )

        embedding = map_batch(self._input_model.from_ball, y_NK, c)  # (N, K+1) hyperboloid, else (N, K)

        self.embedding_ = embedding
        self.kl_divergence_ = final_kl
        self.losses_kl_ = kl_trace_S
        self.losses_h_ = h_trace_S
        self.c_ = c_in
        return self

    def fit_transform(self, x_ND: Float[Array, "N R"], c: ScalarCurvature, key: PRNGKeyArray) -> Float[Array, "N out"]:
        """Fit on ``x_ND`` then return its embedding (equivalent to ``fit(...).embedding_``)."""
        # `fit` always sets `embedding_`; the Optional only covers the unfitted state.
        return cast(Float[Array, "N out"], self.fit(x_ND, c, key).embedding_)
