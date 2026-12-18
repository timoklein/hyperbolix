"""HoroPCA: hyperbolic dimensionality reduction by horospherical projections (Chami et al., ICML 2021).

The curvature-general variant, computed on the hyperboloid. A functional core (jit-friendly) sits
under the sklearn-style ``HoroPCA`` class.

Dimension key: N number of points, D spatial dim, A ambient dim (D + 1), K number of components
(ideal points), S number of fit steps.
"""

import functools
from typing import cast

import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray

from ..manifolds import Hyperboloid, Manifold
from ..manifolds.hyperboloid import (
    _busemann,
    _create_origin,
    _dist,
    _embed_spatial_0,
    _expmap,
    _expmap_0,
    _minkowski_inner,
    _proj,
)
from ..manifolds.isometry_mappings import hyperboloid_to_poincare
from ..manifolds.protocol import ScalarCurvature
from ..utils.helpers import compute_pairwise_distances
from ..utils.math_utils import MIN_NORM, floor_at, safe_norm, safe_normalize
from ..utils.precision import MATMUL_PRECISION
from ._input_models import clean, input_model, map_batch
from .frechet import frechet_mean

# -------------------------------------------------------------------------------------
# Functional core
# -------------------------------------------------------------------------------------


def lift_ideals(q_KD: Float[Array, "K D"]) -> Float[Array, "K A"]:
    """Lift spatial ideal directions to null vectors on the light cone, ``p_k = [1, q_k]``.

    For unit ``q_k``, ``⟨p_k, p_k⟩_L = -1 + ‖q_k‖² = 0``. The lift does not depend on ``c``.

    Parameters
    ----------
    q_KD : Array
        Unit ideal directions (rows), shape ``(K, D)``.

    Returns
    -------
    Array
        Null lifts, shape ``(K, A)``.
    """
    ones_K1 = jnp.ones((q_KD.shape[0], 1), dtype=q_KD.dtype)
    return jnp.concatenate([ones_K1, q_KD], axis=1)


def orthonormalize_rows(q_KD: Float[Array, "K D"]) -> Float[Array, "K D"]:
    """Orthonormalize the rows of ``q_KD`` by a reduced QR of its transpose.

    The rows come out orthonormal in the Euclidean metric (needs ``D >= K``). The QR sign is
    deterministic per input but frame-dependent (flipping a row flips its ideal point), so compare
    only geometric invariants across runs, never the components themselves.

    Parameters
    ----------
    q_KD : Array
        Component directions (rows), shape ``(K, D)`` with ``D >= K``.

    Returns
    -------
    Array
        Row-orthonormal directions, shape ``(K, D)``.
    """
    q_ortho_DK, _ = jnp.linalg.qr(q_KD.T)  # reduced QR: (D, K) with orthonormal columns
    return q_ortho_DK.T


def horo_projection(
    x_A: Float[Array, "A"],
    q_ortho_KD: Float[Array, "K D"],
    c: ScalarCurvature,
    *,
    smoothed: bool = False,
) -> Float[Array, "A"]:
    """Horospherical projection of one hyperboloid point onto the span of ``K`` ideal points.

    Projects ``x`` onto the geodesic submanifold spanned by the ideal points while preserving every
    Busemann coordinate ``B^{q_k}(x)`` (Chami et al. 2021). For ``K = 1`` the closed form is
    ``expmap_0(-B_q(x)·[0, q])``, with the sign convention of ``Hyperboloid.busemann`` (the reference's
    Sherman-Morrison inverse is singular there). For ``K ≥ 2`` it Minkowski-projects ``x`` onto the
    span of the null lifts and normalizes the result to the *spine* point, builds the unit tangent at
    the spine that points toward the origin, orthogonal to the span, and walks a geodesic of length
    ``d(x, spine)`` along it. The ``K ≥ 2`` branch forms both radius-carrying quantities without a
    difference of ``O(x₀)`` terms, so it stays accurate at large radius (see the comments in the code).

    Parameters
    ----------
    x_A : Array
        Hyperboloid point, shape ``(A,)``.
    q_ortho_KD : Array
        Row-orthonormal ideal directions, shape ``(K, D)``.
    c : ScalarCurvature
        Curvature, positive.
    smoothed : bool, optional
        Use the smoothed hyperboloid distance (``Hyperboloid.dist(..., smoothed=True)``) for the
        geodesic step; static. ``horopca_loss`` passes ``True`` for smooth gradients.

    Returns
    -------
    Array
        Projected hyperboloid point, shape ``(A,)``.
    """
    num_components = q_ortho_KD.shape[0]
    dim = q_ortho_KD.shape[1]
    dtype = x_A.dtype
    c = jnp.asarray(c, dtype=dtype)  # the point's dtype decides, not a float64 `c`

    if num_components == 1:
        # Closed form: preserve the single Busemann coordinate B^q(x).
        q_D = q_ortho_KD[0]  # unit spatial ideal direction
        busemann = _busemann(x_A, q_D, c)  # B^q(x)
        tangent_A = -busemann * _embed_spatial_0(q_D)  # tangent at origin: -B·[0, q]
        return _proj(_expmap_0(tangent_A, c), c)

    p_KA = lift_ideals(q_ortho_KD)  # null lifts [1, q_k], shape (K, A)
    km1 = num_components - 1.0  # K - 1 >= 1 in this branch

    def _radial_split(y_A: Float[Array, "A"]) -> tuple[Float[Array, ""], Float[Array, "K"]]:
        # Radius r and the direction cosines g_k = ⟨q_k, ŷ_s⟩, dots of unit vectors, so O(1). At the origin
        # safe_normalize gives the zero vector, every g_k is 0 and the coefficient is 1/(√c(K-1)).
        r = safe_norm(y_A[1:])
        g_K = jnp.matmul(q_ortho_KD, safe_normalize(y_A[1:]), precision=MATMUL_PRECISION)  # (K,)
        return r, g_K

    def _span_coeffs(y_A: Float[Array, "A"], r: Float[Array, ""], g_K: Float[Array, "K"]) -> Float[Array, "K"]:
        # ⟨y, p_k⟩_L = -y_0 + r·g_k, then the Sherman-Morrison inverse of the null-lift Gram
        # G = I - 𝟙𝟙ᵀ, G⁻¹ = I + 𝟙𝟙ᵀ/(1-K). Done in two steps this cancels y_0 against y_0; combined it does
        # not: c_k = y_0/(K-1) + r·(g_k - Σ_j g_j/(K-1)). Do not split it again.
        return y_A[0] / km1 + r * (g_K - jnp.sum(g_K) / km1)

    # (1) Minkowski projection of x onto span(p_k), normalized onto the manifold (the spine).
    r_x, g_K = _radial_split(x_A)
    coeffs_K = _span_coeffs(x_A, r_x, g_K)
    mp_A = jnp.matmul(coeffs_K, p_KA, precision=MATMUL_PRECISION)  # (A,) projection of x onto the ideal span
    # -c⟨mp, mp⟩_L in closed form. n = x - mp is Minkowski-orthogonal to span(p_k), so n₀ = ⟨q_k, n_s⟩ for
    # every k and ‖n_s‖² = K·n₀² + ‖x_s^⊥‖²; with ⟨mp, mp⟩_L = ⟨x, x⟩_L - ⟨n, n⟩_L this gives
    # 1 + c(‖x_s^⊥‖² + (K-1)·n₀²), a sum of non-negative terms ≥ 1 without a difference of O(x₀) terms.
    # No floor: an already non-finite input stays loud. ‖x_s^⊥‖² is the plain sum of squares, the polynomial in
    # every derivative; it is used squared, so a rescaled norm would not widen its range.
    x_perp_D = x_A[1:] - jnp.matmul(r_x * g_K, q_ortho_KD, precision=MATMUL_PRECISION)  # (D,)
    # 1/(c(x₀ + r)) is x₀ - r on the sheet — the first term of the chord form `_busemann_arg` uses.
    n0 = -(1.0 / (c * (x_A[0] + r_x)) + r_x * (1.0 - jnp.sum(g_K))) / km1
    neg_c_mp_inner = 1.0 + c * (jnp.sum(x_perp_D**2) + km1 * n0**2)
    spine_A = mp_A / jnp.sqrt(neg_c_mp_inner)
    # Reflect onto the upper sheet before _proj, which rebuilds a positive time from the spatial part and
    # cannot flip a lower-sheet point back (spine_0 != 0).
    spine_A = spine_A * jnp.sign(spine_A[0])
    spine_A = _proj(spine_A, c)

    # (2) Unit tangent at the spine pointing toward the origin (⊥ span(P) ⇒ tangent at spine).
    origin_A = _create_origin(c, dim, dtype)
    origin_coeffs_K = _span_coeffs(origin_A, *_radial_split(origin_A))
    # projection of the origin onto the ideal span
    proj_span_o_A = jnp.matmul(origin_coeffs_K, p_KA, precision=MATMUL_PRECISION)
    tangent_A = origin_A - proj_span_o_A  # spacelike, ⊥ span(P)
    tangent_inner = _minkowski_inner(tangent_A, tangent_A)  # > 0 (spacelike)
    unit_tangent_A = tangent_A / jnp.sqrt(floor_at(tangent_inner, MIN_NORM))

    # (3) Geodesic walk of length d(x, spine) along the unit tangent.
    step = _dist(x_A, spine_A, c, smoothed)
    return _proj(_expmap(step * unit_tangent_A, spine_A, c), c)


def horopca_loss(q_KD: Float[Array, "K D"], x_NA: Float[Array, "N A"], c: ScalarCurvature) -> Float[Array, ""]:
    """Negative mean squared pairwise distance of the horospherically projected points.

    Orthonormalizes ``q_KD``, projects every point with the smoothed distance (differentiable at
    coincident points), and returns ``-mean(d(π(x_i), π(x_j))²)`` over the full ``(N, N)`` matrix,
    diagonal included as in the reference. Minimizing it maximizes the projected variance.

    Parameters
    ----------
    q_KD : Array
        Component directions (rows, before orthonormalization), shape ``(K, D)``.
    x_NA : Array
        Hyperboloid points, shape ``(N, A)``.
    c : ScalarCurvature
        Curvature, positive.

    Returns
    -------
    Array
        Scalar loss.
    """
    c = jnp.asarray(c, dtype=x_NA.dtype)  # the points' dtype decides, not a float64 `c`
    q_ortho_KD = orthonormalize_rows(q_KD)
    proj_fn = functools.partial(horo_projection, smoothed=True)
    proj_NA = jax.vmap(proj_fn, in_axes=(0, None, None))(x_NA, q_ortho_KD, c)

    dist_fn = functools.partial(_dist, smoothed=True)
    pairwise_NN = jax.vmap(jax.vmap(dist_fn, in_axes=(None, 0, None)), in_axes=(0, None, None))(proj_NA, proj_NA, c)
    return -jnp.mean(pairwise_NN**2)


def fit_horopca(
    x_NA: Float[Array, "N A"],
    c: ScalarCurvature,
    key: PRNGKeyArray,
    *,
    n_components: int,
    lr: float = 1e-3,
    max_steps: int = 100,
) -> tuple[Float[Array, "K D"], Float[Array, "S"]]:
    """Fit HoroPCA components on hyperboloid data with Adam and gradient clipping.

    Draws a Gaussian ``(K, D)`` component matrix and runs ``max_steps`` of Adam, with global-norm
    clipping at 1e5, on ``horopca_loss`` inside ``lax.scan``.

    Parameters
    ----------
    x_NA : Array
        Hyperboloid points, best Fréchet-centered, shape ``(N, A)``.
    c : ScalarCurvature
        Curvature, positive.
    key : PRNGKeyArray
        Random key for the component init.
    n_components : int
        Number of components ``K``, static, with ``1 <= K <= D``.
    lr : float, optional
        Adam learning rate (default: 1e-3).
    max_steps : int, optional
        Number of optimization steps ``S`` (default: 100).

    Returns
    -------
    tuple of Array
        ``(q_ortho_KD, losses_S)``: the row-orthonormal components ``(K, D)`` and the loss trace
        ``(S,)``.
    """
    dim = x_NA.shape[1] - 1
    c = jnp.asarray(c, dtype=x_NA.dtype)  # the points' dtype decides, not a float64 `c`
    q_KD = jax.random.normal(key, (n_components, dim), dtype=x_NA.dtype)

    tx = optax.chain(optax.clip_by_global_norm(1e5), optax.adam(lr))
    opt_state = tx.init(q_KD)

    def step_fn(carry: tuple[Array, optax.OptState], _: None) -> tuple[tuple[Array, optax.OptState], Array]:
        q, state = carry
        loss, grad = jax.value_and_grad(horopca_loss)(q, x_NA, c)
        updates, new_state = tx.update(grad, state, q)
        # `optax.apply_updates` is typed over the whole `Params` pytree; here the pytree is
        # the single (K, D) component array, so the result is an Array.
        new_q = cast(Array, optax.apply_updates(q, updates))
        return (new_q, new_state), loss

    (q_final_KD, _), losses_S = jax.lax.scan(step_fn, (q_KD, opt_state), None, length=max_steps)
    return orthonormalize_rows(q_final_KD), losses_S


def transform_horopca(
    x_NA: Float[Array, "N A"],
    q_ortho_KD: Float[Array, "K D"],
    c: ScalarCurvature,
) -> tuple[Float[Array, "N A"], Float[Array, "N K"]]:
    """Project data onto the components and read off ``K``-dimensional Poincaré ball coordinates.

    Projects each point horospherically (default distance), maps the projections to the Poincaré
    ball, and returns the coefficients ``y @ q_orthoᵀ`` in the component frame, an isometry onto the
    ``K``-ball since the projected spatial parts lie in the span of the orthonormal rows.

    Parameters
    ----------
    x_NA : Array
        Hyperboloid points, shape ``(N, A)``.
    q_ortho_KD : Array
        Row-orthonormal components, shape ``(K, D)``.
    c : ScalarCurvature
        Curvature, positive.

    Returns
    -------
    tuple of Array
        ``(proj_NA, ball_NK)``: the projected hyperboloid points ``(N, A)`` and their Poincaré ball
        coordinates ``(N, K)``.
    """
    c = jnp.asarray(c, dtype=x_NA.dtype)  # the points' dtype decides, not a float64 `c`
    proj_NA = jax.vmap(horo_projection, in_axes=(0, None, None))(x_NA, q_ortho_KD, c)
    ball_ND = jax.vmap(hyperboloid_to_poincare, in_axes=(0, None))(proj_NA, c)  # (N, D) full ball coords
    ball_NK = jnp.matmul(ball_ND, q_ortho_KD.T, precision=MATMUL_PRECISION)  # (N, K) coordinates in the component frame
    return proj_NA, ball_NK


# Module-level jitted functions, shared across HoroPCA instances so they do not recompile per instance.
# Static: n_components (the K = 1 dispatch and the component shape) and max_steps (the scan length).
_fit_jit = jax.jit(fit_horopca, static_argnames=("n_components", "max_steps"))
_transform_jit = jax.jit(transform_horopca)


# -------------------------------------------------------------------------------------
# sklearn-style class wrapper
# -------------------------------------------------------------------------------------


class HoroPCA:
    """HoroPCA, hyperbolic PCA by horospherical projections (Chami et al. 2021), sklearn style.

    ``fit`` finds ``K`` ideal points that maximize the variance of the horospherically projected
    data; ``transform`` maps points to their ``K``-dimensional embedding in the input's model:
    Poincaré ``(N, D)`` input to ``(N, K)`` ball coordinates, hyperboloid ``(N, A)`` input to
    ``(N, K+1)`` hyperboloid points, and ProperVelocity, Klein and HalfSpace ``(N, D)`` input to
    ``(N, K)`` points of the same model. Input in every model but ProperVelocity (all of ℝᴰ) is
    projected onto its model before it is mapped onto the hyperboloid. Variance here is the mean
    squared pairwise geodesic distance, the quantity the objective maximizes, not the scatter about
    the mean.

    Parameters
    ----------
    manifold : Manifold
        A ``Poincare``, ``Hyperboloid``, ``ProperVelocity``, ``Klein`` or ``HalfSpace`` instance; it
        sets the input and output model and the dtype.
    n_components : int
        Number of components ``K``, with ``1 <= K <= D`` for spatial dimension ``D``.
    lr : float, optional
        Adam learning rate (default: 1e-3).
    max_steps : int, optional
        Number of optimization steps (default: 100).
    center_data : bool, optional
        Center the data at its Fréchet mean before fitting (default: True), as the algorithm
        assumes. When False, ``mean_`` is the origin and ``boost_`` the identity.
    frechet_step_size : float, optional
        Multiplier on the Fréchet mean's Karcher step (default: 1.0).
    frechet_tol : float, optional
        Karcher convergence tolerance (default: 1e-8).
    frechet_max_iters : int, optional
        Karcher iteration cap (default: 100).

    Attributes
    ----------
    components_ : Array
        Row-orthonormal ideal directions, shape ``(K, D)``.
    mean_ : Array
        Fréchet mean on the hyperboloid, shape ``(A,)``.
    boost_ : Array
        Lorentz boost sending ``mean_`` to the origin, shape ``(A, A)``. The centering applies the
        same map as ``(⊖mean_) ⊕ x`` (``Hyperboloid.gyro_difference``), which does not cancel far
        from the origin.
    c_ : ScalarCurvature
        Curvature used at fit time.
    losses_ : Array
        Loss trace, shape ``(S,)``.
    total_variance_ : Array
        Mean squared pairwise (default) distance of the input points, after centering when
        ``center_data`` is True.
    explained_variance_ : Array
        Mean squared pairwise (default) distance of the projections.
    explained_variance_ratio_ : Array
        ``explained_variance_ / total_variance_``.
    """

    def __init__(
        self,
        manifold: Manifold,
        *,
        n_components: int,
        lr: float = 1e-3,
        max_steps: int = 100,
        center_data: bool = True,
        frechet_step_size: float = 1.0,
        frechet_tol: float = 1e-8,
        frechet_max_iters: int = 100,
    ) -> None:
        self._input_model = input_model(manifold, "HoroPCA")

        self.manifold = manifold
        self.n_components = n_components
        self.lr = lr
        self.max_steps = max_steps
        self.center_data = center_data
        self.frechet_step_size = frechet_step_size
        self.frechet_tol = frechet_tol
        self.frechet_max_iters = frechet_max_iters

        # One internal Hyperboloid at the input dtype for all working-space operations.
        self._hyperboloid = Hyperboloid(dtype=manifold.dtype)

        # Fitted state (populated by fit()).
        self.components_: Array | None = None
        self.mean_: Array | None = None
        self.boost_: Array | None = None
        self.c_: ScalarCurvature | None = None
        self.losses_: Array | None = None
        self.total_variance_: Array | None = None
        self.explained_variance_: Array | None = None
        self.explained_variance_ratio_: Array | None = None

    def _spatial_dim(self, x_ND: Float[Array, "N R"]) -> int:
        """Spatial dim D from an input array (ambient - 1 for hyperboloid, as-is otherwise)."""
        return x_ND.shape[1] - 1 if self._input_model.has_time else x_ND.shape[1]

    def _to_hyperboloid(self, x_ND: Float[Array, "N R"], c: ScalarCurvature) -> Float[Array, "N A"]:
        """Convert/clean input into on-manifold hyperboloid points (N, A)."""
        x_cast = self._hyperboloid._cast(x_ND)
        # Hygiene before the lift: poincare_to_hyperboloid floors 1 - c‖y‖², so a point on or past the
        # boundary (routine under float32 saturation) would lift to a time coordinate ~1e15 and make the
        # Fréchet mean NaN.
        x_clean = clean(self._input_model, x_cast, c)
        return map_batch(self._input_model.to_hyperboloid, x_clean, c)

    def _center(self, mean_A: Float[Array, "A"], x_NA: Float[Array, "N A"], c: ScalarCurvature) -> Float[Array, "N A"]:
        """Carry ``mean_A`` to the origin: ``(⊖mean) ⊕ x`` for every row.

        The same map as ``boost_``, evaluated by ``Hyperboloid.gyro_difference``. Do not use
        ``x @ boost_ᵀ``: the matrix product forms each ``O(1)`` centered point from ``O(cosh a)`` entries
        and loses ``eps·cosh²(a)`` at a mean of scaled radius ``a``.
        """
        return jax.vmap(self._hyperboloid.gyro_difference, in_axes=(None, 0, None))(mean_A, x_NA, c)

    def fit(self, x_ND: Float[Array, "N R"], c: ScalarCurvature, key: PRNGKeyArray) -> "HoroPCA":
        """Fit the components on ``x_ND`` at curvature ``c``.

        Parameters
        ----------
        x_ND : Array
            Input points, shape ``(N, A)`` for the hyperboloid, ``(N, D)`` for the other models.
        c : ScalarCurvature
            Curvature, positive; stored as ``c_`` and reused by ``transform``.
        key : PRNGKeyArray
            Random key for the component init.

        Returns
        -------
        HoroPCA
            ``self``.
        """
        if x_ND.ndim != 2:
            raise ValueError(f"Expected a 2D array (n_points, dim), got shape {x_ND.shape}.")
        dim = self._spatial_dim(x_ND)
        if not (1 <= self.n_components <= dim):
            raise ValueError(f"n_components must satisfy 1 <= n_components <= {dim} (spatial dim), got {self.n_components}.")

        c_in = c
        # The manifold's dtype decides: a float64 `c` would otherwise promote the lifted points and
        # break the Fréchet-mean loop's carry dtype. The fitted `c_` keeps the caller's value.
        c = self._hyperboloid._cast_c(c)
        x_hyp_NA = self._to_hyperboloid(x_ND, c)

        if self.center_data:
            mean_A = frechet_mean(
                x_hyp_NA,
                self._hyperboloid,
                c,
                step_size=self.frechet_step_size,
                tol=self.frechet_tol,
                max_iters=self.frechet_max_iters,
            )
            boost_AA = self._hyperboloid.lorentz_boost(mean_A, c)
            x_work_NA = self._center(mean_A, x_hyp_NA, c)
        else:
            ambient = x_hyp_NA.shape[1]
            mean_A = _create_origin(c, ambient - 1, self.manifold.dtype)
            boost_AA = jnp.eye(ambient, dtype=self.manifold.dtype)
            x_work_NA = x_hyp_NA

        components_KD, losses_S = _fit_jit(
            x_work_NA, c, key, n_components=self.n_components, lr=self.lr, max_steps=self.max_steps
        )
        proj_work_NA, _ = _transform_jit(x_work_NA, components_KD, c)

        # Pairwise variance (mean squared pairwise geodesic distance), matching the objective.
        work_dists_NN = compute_pairwise_distances(x_work_NA, self._hyperboloid, c)
        proj_dists_NN = compute_pairwise_distances(proj_work_NA, self._hyperboloid, c)
        total_variance = jnp.mean(work_dists_NN**2)
        explained_variance = jnp.mean(proj_dists_NN**2)

        self.components_ = components_KD
        self.mean_ = mean_A
        self.boost_ = boost_AA
        self.c_ = c_in
        self.losses_ = losses_S
        self.total_variance_ = total_variance
        self.explained_variance_ = explained_variance
        self.explained_variance_ratio_ = explained_variance / floor_at(total_variance, MIN_NORM)
        return self

    def transform(self, x_ND: Float[Array, "N R"]) -> Float[Array, "N out"]:
        """Embed ``x_ND`` with the fitted components, curvature and mean.

        Parameters
        ----------
        x_ND : Array
            Input points, shape ``(N, A)`` for the hyperboloid, ``(N, D)`` for the other models.

        Returns
        -------
        Array
            Points of the input's model: hyperboloid points ``(N, K+1)`` for hyperboloid input,
            ``(N, K)`` coordinates otherwise.
        """
        if self.components_ is None or self.c_ is None or self.mean_ is None:
            raise ValueError("HoroPCA must be fitted before calling transform().")

        c = self._hyperboloid._cast_c(self.c_)
        x_hyp_NA = self._to_hyperboloid(x_ND, c)
        x_work_NA = self._center(self.mean_, x_hyp_NA, c)
        _, ball_NK = _transform_jit(x_work_NA, self.components_, c)
        return map_batch(self._input_model.from_ball, ball_NK, c)  # (N, K+1) hyperboloid, else (N, K)

    def fit_transform(self, x_ND: Float[Array, "N R"], c: ScalarCurvature, key: PRNGKeyArray) -> Float[Array, "N out"]:
        """Fit on ``x_ND`` then return its embedding (equivalent to ``fit(...).transform(...)``)."""
        return self.fit(x_ND, c, key).transform(x_ND)
