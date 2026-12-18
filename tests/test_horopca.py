"""Tests for HoroPCA (``hyperbolix.decomposition.horopca``).

Correctness anchors are geometric invariants with independent oracles — never the components
themselves, which are frame-dependent (QR sign) and vary across seeds/BLAS:

- ``lift_ideals`` produces exact null vectors; the Lorentz boost sends the mean to the origin
  and is an isometry.
- **Defining invariant**: the horospherical projection preserves every Busemann coordinate
  (oracle: the independent ``Hyperboloid.busemann``).
- The projection lands on the manifold, is idempotent, fixes origin-side geodesic points, and
  its spatial part lies in the component span.
- The loss has finite gradients (including at coincident pairs) and decreases; the fit JIT is
  reused; input/output models match; every input model gives an output isometric to the Poincaré one;
  centering preserves pairwise variance; a planted 2-D submanifold is recovered end-to-end.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.decomposition import (
    HoroPCA,
    fit_horopca,
    frechet_mean,
    horo_projection,
    horopca_loss,
    transform_horopca,
)
from hyperbolix.decomposition import horopca as horopca_module
from hyperbolix.decomposition.horopca import _fit_jit, lift_ideals, orthonormalize_rows
from hyperbolix.distributions import wrapped_normal_hyperboloid as wn
from hyperbolix.manifolds import Euclidean, HalfSpace, Hyperboloid, Klein, Poincare, ProperVelocity
from hyperbolix.manifolds import isometry_mappings as iso
from hyperbolix.utils.helpers import compute_pairwise_distances

# One seed suffices for the geometric identities below: each item already checks the identity
# on 16-24 generic points, and ``B @ mean == origin`` / ``⟨p_k, p_k⟩_L = 0`` / Busemann
# preservation are algebraic properties of the constructed boost/lift, not data-dependent ones.
# The dtype and curvature axes stay (tolerance path / curvature scaling).
SEEDS = [10]
DIMS = [2, 5, 10]
DIMS_GE3 = [5, 10]
CURVATURES = [0.3, 1.0, 2.5]


def _tol(dtype) -> float:
    return 4e-3 if dtype == jnp.float32 else 1e-7


def _hyp_points(seed: int, n: int, dim: int, c: float, sigma: float, dtype) -> jnp.ndarray:
    """Wrapped-normal samples on the hyperboloid, shape (n, dim+1)."""
    H = Hyperboloid(dtype=dtype)
    mu0 = H.origin(c, dim=dim + 1)
    return wn.sample(jax.random.PRNGKey(seed), mu0, c, sample_shape=(n,), scale=jnp.asarray(sigma, dtype=dtype))


# Every input model HoroPCA accepts, with the isometry that carries a hyperboloid test point into it.
INPUT_MODELS = {
    "Hyperboloid": (Hyperboloid, None),
    "Poincare": (Poincare, iso.hyperboloid_to_poincare),
    "ProperVelocity": (ProperVelocity, iso.hyperboloid_to_pv),
    "Klein": (Klein, iso.hyperboloid_to_klein),
    "HalfSpace": (HalfSpace, iso.hyperboloid_to_halfspace),
}


def _in_model(x_hyp: jnp.ndarray, from_hyp, c: float) -> jnp.ndarray:
    """Hyperboloid points carried into an input model (identity for ``from_hyp=None``)."""
    return x_hyp if from_hyp is None else jax.vmap(from_hyp, in_axes=(0, None))(x_hyp, c)


def _ortho_q(seed: int, k: int, dim: int, dtype) -> jnp.ndarray:
    """Row-orthonormal ideal directions, shape (k, dim)."""
    q = jax.random.normal(jax.random.PRNGKey(seed), (k, dim), dtype=dtype)
    return orthonormalize_rows(q)


def _busemann_coords(H: Hyperboloid, pts_NA, q_KD, c) -> jnp.ndarray:
    """All Busemann coordinates B^{q_k}(x_i), shape (N, K)."""
    return jax.vmap(lambda p: jax.vmap(H.busemann, in_axes=(None, 0, None))(p, q_KD, c))(pts_NA)


# --- 6. lift_ideals --------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [5])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_lift_ideals_are_null_vectors(dtype, dim, k):
    """After orthonormalization, lifted ideals [1, q_k] are null (⟨p_k, p_k⟩_L = 0).

    ``-1 + ‖q‖² = 0`` does not depend on ``dim`` beyond ``orthonormalize_rows`` succeeding,
    so a single ambient dimension is enough.
    """
    atol = _tol(dtype)
    H = Hyperboloid(dtype=dtype)
    q = _ortho_q(0, k, dim, dtype)
    p = lift_ideals(q)
    inners = jax.vmap(lambda pk: H.minkowski_inner(pk, pk))(p)
    assert jnp.allclose(inners, 0.0, atol=atol)


# --- 7. boost sends mean to origin -----------------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("seed", SEEDS)
def test_boost_sends_mean_to_origin(dtype, c, dim, seed):
    """B @ mean == origin."""
    atol = _tol(dtype)
    H = Hyperboloid(dtype=dtype)
    x = _hyp_points(seed, 24, dim, c, sigma=0.4, dtype=dtype)
    mean = frechet_mean(x, H, c)
    boost = H.lorentz_boost(mean, c)
    origin = H.origin(c, dim=dim + 1)
    assert jnp.allclose(boost @ mean, origin, atol=atol)


# --- 8. boost is an isometry -----------------------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("seed", SEEDS)
def test_boost_is_isometry(dtype, c, seed):
    """Boosting preserves pairwise geodesic distances and keeps points on the manifold."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    x = _hyp_points(seed, 20, 5, c, sigma=0.5, dtype=dtype)
    mean = frechet_mean(x, H, c)
    boost = H.lorentz_boost(mean, c)
    x_boosted = H.proj_batch(x @ boost.T, c)

    d_before = compute_pairwise_distances(x, H, c)
    d_after = compute_pairwise_distances(x_boosted, H, c)
    assert jnp.allclose(d_before, d_after, atol=atol)
    assert bool(jax.vmap(H.is_in_manifold, in_axes=(0, None))(x_boosted, c).all())


# --- 9. defining invariant: Busemann coordinates preserved -----------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("dim", DIMS_GE3)
@pytest.mark.parametrize("seed", SEEDS)
def test_horo_projection_preserves_busemann(dtype, c, dim, seed):
    """B^{q_k}(π(x)) == B^{q_k}(x) for every component (oracle: independent Hyperboloid.busemann)."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    x = _hyp_points(seed, 16, dim, c, sigma=0.5, dtype=dtype)
    for k in (2, 3):
        q = _ortho_q(seed + k, k, dim, dtype)
        proj = jax.vmap(horo_projection, in_axes=(0, None, None))(x, q, c)
        b_x = _busemann_coords(H, x, q, c)
        b_proj = _busemann_coords(H, proj, q, c)
        assert jnp.allclose(b_x, b_proj, atol=atol)


# --- 10-11-13. projection properties (shared setup) ------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("k", [1, 2, 3])
def test_horo_projection_properties(dtype, c, k):
    """π lands on the manifold, is idempotent, and its spatial part lies in span(Q).

    The three properties shared one setup (``_hyp_points`` + ``_ortho_q`` + a vmapped
    ``horo_projection``) across three separate tests; merged here to run that setup once.
    """
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    dim = 6
    x = _hyp_points(10, 16, dim, c, sigma=0.5, dtype=dtype)
    q = _ortho_q(1, k, dim, dtype)
    proj = jax.vmap(horo_projection, in_axes=(0, None, None))(x, q, c)

    # (a) π(x) is a valid hyperboloid point.
    assert bool(jax.vmap(H.is_in_manifold, in_axes=(0, None))(proj, c).all())

    # (b) π(π(x)) == π(x).
    proj2 = jax.vmap(horo_projection, in_axes=(0, None, None))(proj, q, c)
    assert jnp.allclose(proj, proj2, atol=atol)

    # (c) The spatial part lies in the row span of q (q rows orthonormal ⇒ residual ≈ 0).
    spatial = proj[:, 1:]  # (N, D)
    residual = spatial - (spatial @ q.T) @ q
    assert jnp.allclose(residual, 0.0, atol=atol)


# --- 12. fixed points on the origin side -----------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
def test_horo_projection_fixes_origin_side_geodesic(dtype, c):
    """Points built as expmap(s·t̂, spine, c) with s>0 (origin side) are fixed by π.

    ``t̂`` is the origin-ward unit tangent at the spine, orthogonal to the ideal span; the
    spine sits on the geodesic g = H ∩ span(p). Only the origin side is fixed — the far side
    (s<0) mirrors across the spine (the two-component caveat), so we test s>0 only.
    """
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    dim = 5
    q = _ortho_q(4, 2, dim, dtype)
    p = lift_ideals(q)  # (2, A)

    # Spine on g: an all-positive combination in span(p) is timelike; normalize onto H.
    coeff = jnp.asarray([0.7, 1.3], dtype=dtype)
    mp = coeff @ p
    spine = mp / jnp.sqrt(-c * H.minkowski_inner(mp, mp))
    spine = spine * jnp.sign(spine[0])

    # Origin-ward unit tangent (independent reimplementation of the projection's step 2).
    origin = H.origin(c, dim=dim + 1)
    bo = -origin[0] + q @ origin[1:]
    coeffs_o = bo + (jnp.sum(bo) / (1.0 - 2)) * jnp.ones(2, dtype=dtype)
    t = origin - coeffs_o @ p
    t_hat = t / jnp.sqrt(H.minkowski_inner(t, t))

    for s in (0.2, 0.5, 1.0):
        candidate = H.expmap(jnp.asarray(s, dtype=dtype) * t_hat, spine, c)
        proj = horo_projection(candidate, q, c)
        assert jnp.allclose(proj, candidate, atol=atol)


# --- 14. K=1 closed form ---------------------------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
def test_horo_projection_k1(dtype, c):
    """K=1: Busemann coordinate preserved and the projected spatial part is parallel to q."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    dim = 5
    x = _hyp_points(13, 16, dim, c, sigma=0.5, dtype=dtype)
    q = _ortho_q(5, 1, dim, dtype)  # (1, dim)
    proj = jax.vmap(horo_projection, in_axes=(0, None, None))(x, q, c)

    q_vec = q[0]
    b_x = jax.vmap(H.busemann, in_axes=(0, None, None))(x, q_vec, c)
    b_proj = jax.vmap(H.busemann, in_axes=(0, None, None))(proj, q_vec, c)
    assert jnp.allclose(b_x, b_proj, atol=atol)

    # Spatial part ∝ q: the component orthogonal to q vanishes.
    spatial = proj[:, 1:]
    ortho = spatial - jnp.outer(spatial @ q_vec, q_vec)
    assert jnp.allclose(ortho, 0.0, atol=atol)


# --- 14b. large scaled radius: accuracy against float64 --------------------------------
def _point_off_first_ideal(q_KD, a: float, c: float, seed: int, angle: float = 1e-3):
    """On-sheet float64 point at scaled radius ``a``, ``angle`` radians off ``q_1``.

    Polar form ``x = (cosh a, sinh a · u)/√c`` with ``‖u‖ = 1``, so ``√c·d(0, x) = a`` exactly.
    ``u`` is tilted out of the ideal span by ``angle`` — dead on ``q_1`` the projection is the
    identity and the test would be vacuous, while a generic direction puts the point far from the
    spine and the projection's own step dominates.
    """
    dim = q_KD.shape[1]
    w_D = jax.random.normal(jax.random.PRNGKey(seed), (dim,), dtype=jnp.float64)
    w_D = w_D - q_KD.T @ (q_KD @ w_D)  # orthogonal to the whole ideal span
    w_D = w_D / jnp.linalg.norm(w_D)
    u_D = jnp.cos(angle) * q_KD[0] + jnp.sin(angle) * w_D
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))
    a = jnp.asarray(a, dtype=jnp.float64)
    return jnp.concatenate([(jnp.cosh(a) / sqrt_c)[None], (jnp.sinh(a) / sqrt_c) * u_D])


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("a,atol", [(9.0, 1e-3), (12.0, 1e-2)])
def test_horo_projection_large_radius_matches_float64(k, a, atol):
    """K ≥ 2 projection at ``√c·d`` = 9 and 12: geodesic accuracy against the float64 call.

    The K ≥ 2 spine goes through the Sherman-Morrison coefficients and the ``⟨mp, mp⟩_L``
    normalizer, both of which used to carry the point's radius as a difference of ``O(x₀)``
    terms. The failure was silent: the projection stayed finite, stayed on the manifold, and
    landed in the wrong place, taking the Busemann coordinates it exists to preserve with it.
    So both assertions are accuracy assertions — against the same call in float64, and against
    the independent ``Hyperboloid.busemann`` oracle this file uses elsewhere.

    Measured (c = 1, D = 8, 1e-3 rad off ``q_1``): geodesic 2.4e-4 at a = 9 and 2.8e-3 (K = 2) /
    6.0e-3 (K = 3) at a = 12; Busemann drift at or below 8.9e-5. The pre-fix spelling of the same
    branch: geodesic 6.9e-2 at a = 9 and 2.4 … 2.5 at a = 12, Busemann drift 1.7e-2 … 4.3e-2.
    """
    c, dim = 1.0, 8
    H = Hyperboloid(dtype=jnp.float64)
    q64_KD = _ortho_q(7, k, dim, jnp.float64)
    x64_A = _point_off_first_ideal(q64_KD, a, c, seed=80)

    ref_A = horo_projection(x64_A, q64_KD, c)
    got_A = horo_projection(x64_A.astype(jnp.float32), q64_KD.astype(jnp.float32), c)

    err = float(H.dist(got_A.astype(jnp.float64), ref_A, c))
    assert err < atol, f"K={k}, a={a}: float32 projection {err:.2e} geodesic from the float64 one"

    # The defining invariant, evaluated on the float32 output with the float64 oracle.
    b_x_K = _busemann_coords(H, x64_A[None], q64_KD, c)[0]
    b_proj_K = _busemann_coords(H, got_A.astype(jnp.float64)[None], q64_KD, c)[0]
    drift = float(jnp.max(jnp.abs(b_proj_K - b_x_K)))
    assert drift < 1e-3, f"K={k}, a={a}: Busemann coordinates moved by {drift:.2e}"


# --- 15. loss gradients finite (incl. coincident pair) and loss decreases --------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_loss_grad_finite_and_decreases(dtype, k):
    """Loss gradient is finite with a duplicated row (coincident-pair path) and the fit decreases it."""
    c = 1.0
    dim = 5
    x = _hyp_points(14, 16, dim, c, sigma=0.5, dtype=dtype)
    x = x.at[1].set(x[0])  # exact duplicate → coincident projected pair

    q0 = jax.random.normal(jax.random.PRNGKey(7), (k, dim), dtype=dtype)
    grad = jax.grad(horopca_loss)(q0, x, c)
    assert bool(jnp.isfinite(grad).all())

    _, losses = fit_horopca(x, c, jax.random.PRNGKey(8), n_components=k, lr=1e-2, max_steps=40)
    assert bool(jnp.isfinite(losses).all())
    assert float(losses[-1]) < float(losses[0])


# --- 16. fit JIT is reused -------------------------------------------------------------
def test_fit_jit_cache_reuse(monkeypatch):
    """A second _fit_jit call with identical statics/shapes/dtypes does not retrace.

    Counts traces with a Python side effect: ``fit_horopca`` looks up the module-global
    ``horopca_loss`` when it is traced, so a counting wrapper put there runs on every trace and
    never on a cached call. ``_fit_jit._cache_size()`` is not used: jax shares one process-global
    LRU cache among all jitted callables, so its reading depends on what other tests compiled in
    the same process (see ``_counted`` in ``test_class_based_manifolds.py``).
    """
    # Asserted, not skipped: removing the jax.jit wrapper from _fit_jit — the exact
    # regression this test names — makes the attribute vanish, and a skip would report
    # that as a green run.
    assert hasattr(_fit_jit, "clear_cache"), "_fit_jit is no longer a jax.jit-wrapped callable"
    traces: list[int] = []
    original = horopca_module.horopca_loss

    def counted(*args, **kwargs):
        traces.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(horopca_module, "horopca_loss", counted)
    _fit_jit.clear_cache()  # the first call below must trace, whatever ran earlier
    dtype = jnp.float64
    c = 1.0
    x = _hyp_points(15, 32, 5, c, sigma=0.5, dtype=dtype)
    key = jax.random.PRNGKey(0)
    _fit_jit(x, c, key, n_components=2, max_steps=20)
    traces_after_first = len(traces)
    assert traces_after_first >= 1, "the counter never ran: fit_horopca no longer calls horopca_loss"
    _fit_jit(x, c, jax.random.PRNGKey(1), n_components=2, max_steps=20)
    assert len(traces) == traces_after_first


@pytest.mark.parametrize("c_kind", ["np.float64", "jnp.float64-0d"])
@pytest.mark.parametrize("model", ["Hyperboloid", "Poincare"])
def test_float64_curvature_keeps_float32_output(model, c_kind):
    """A float64 ``c`` with float32 data under x64 gives float32 everywhere, equal to the Python-float call.

    The module functions passed the raw ``c`` to the private hyperboloid ops and returned float64;
    ``HoroPCA.fit`` lifted the points to float64 and then raised in the Fréchet-mean loop (carry
    float64 in, float32 out).
    """
    c = 0.7
    c_64 = np.float64(c) if c_kind == "np.float64" else jnp.asarray(c, dtype=jnp.float64)
    dtype = jnp.float32
    x_NA = _hyp_points(21, 16, 4, c, sigma=0.5, dtype=dtype)
    q_KD = _ortho_q(3, 2, 4, dtype)
    key = jax.random.PRNGKey(0)

    assert horo_projection(x_NA[0], q_KD[:1], c_64).dtype == dtype
    assert horo_projection(x_NA[0], q_KD, c_64).dtype == dtype
    assert horopca_loss(q_KD, x_NA, c_64).dtype == dtype
    q_fit_KD, losses_S = fit_horopca(x_NA, c_64, key, n_components=2, max_steps=3)
    assert q_fit_KD.dtype == dtype and losses_S.dtype == dtype
    proj_NA, ball_NK = transform_horopca(x_NA, q_KD, c_64)
    assert proj_NA.dtype == dtype and ball_NK.dtype == dtype

    cls, from_hyp = INPUT_MODELS[model]
    data = _in_model(x_NA, from_hyp, c)
    out_64 = HoroPCA(cls(dtype=dtype), n_components=2, max_steps=5).fit_transform(data, c_64, key)
    out_py = HoroPCA(cls(dtype=dtype), n_components=2, max_steps=5).fit_transform(data, c, key)
    assert out_64.dtype == dtype
    np.testing.assert_allclose(np.asarray(out_64), np.asarray(out_py), rtol=0, atol=1e-6)


# --- 17. shapes and output models ------------------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("model", list(INPUT_MODELS))
def test_transform_shapes_and_models(dtype, k, model):
    """Hyperboloid in → (N, K+1); every other model in → (N, K) of the same model; all on-manifold."""
    c = 1.0
    dim = 5
    n = 20
    cls, from_hyp = INPUT_MODELS[model]
    manifold = cls(dtype=dtype)
    x = _in_model(_hyp_points(16, n, dim, c, sigma=0.5, dtype=dtype), from_hyp, c)
    key = jax.random.PRNGKey(0)

    z = HoroPCA(manifold, n_components=k, max_steps=30).fit_transform(x, c, key)
    assert z.shape == (n, k + 1 if model == "Hyperboloid" else k)
    assert bool(jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(z, c).all())
    if model == "Poincare":
        radius = 1.0 / jnp.sqrt(jnp.asarray(c, dtype=dtype))
        assert bool((jnp.linalg.norm(z, axis=1) < radius).all())


# --- 18. input-model equivalence against the Poincaré ball -----------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("model", [m for m in INPUT_MODELS if m != "Poincare"])
def test_input_model_equivalence(dtype, c, model):
    """Fitting the same data in another input model vs the Poincaré ball gives isometric embeddings."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-5
    dim = 5
    P = Poincare(dtype=dtype)
    cls, from_hyp = INPUT_MODELS[model]
    manifold = cls(dtype=dtype)
    x_hyp = _hyp_points(17, 24, dim, c, sigma=0.5, dtype=dtype)
    x_ball = jax.vmap(iso.hyperboloid_to_poincare, in_axes=(0, None))(x_hyp, c)
    key = jax.random.PRNGKey(0)

    z = HoroPCA(manifold, n_components=2, max_steps=50).fit_transform(_in_model(x_hyp, from_hyp, c), c, key)
    z_ball = HoroPCA(P, n_components=2, max_steps=50).fit_transform(x_ball, c, key)

    d_model = compute_pairwise_distances(z, manifold, c)
    d_ball = compute_pairwise_distances(z_ball, P, c)
    assert jnp.allclose(d_model, d_ball, atol=atol)


# --- 19. centering flow ----------------------------------------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
def test_center_data_flow(dtype, c):
    """mean_ satisfies the Karcher condition; total_variance_ is centering-invariant; transform matches fit_transform."""
    karcher_atol = 2e-3 if dtype == jnp.float32 else 1e-6
    var_rtol = 4e-3 if dtype == jnp.float32 else 1e-6
    out_atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    dim = 5
    x = _hyp_points(18, 24, dim, c, sigma=0.5, dtype=dtype)
    key = jax.random.PRNGKey(0)

    model = HoroPCA(H, n_components=2, max_steps=50, center_data=True).fit(x, c, key)

    # mean_ is a Karcher mean of the (on-manifold) input.
    logs = jax.vmap(H.logmap, in_axes=(0, None, None))(x, model.mean_, c)
    residual = float(H.tangent_norm(jnp.mean(logs, axis=0), model.mean_, c))
    assert residual < karcher_atol

    # Pairwise variance is invariant under the isometric centering boost.
    model_nc = HoroPCA(H, n_components=2, max_steps=50, center_data=False).fit(x, c, key)
    assert float(model.total_variance_) == pytest.approx(float(model_nc.total_variance_), rel=var_rtol)

    # transform(train) reproduces fit_transform.
    z_transform = model.transform(x)
    z_fit = HoroPCA(H, n_components=2, max_steps=50, center_data=True).fit_transform(x, c, key)
    assert jnp.allclose(z_transform, z_fit, atol=out_atol)


# --- 19b. centering far from the origin -------------------------------------------------
def _cluster_at_radius(a: float, c: float, dim: int, n: int, sigma: float, seed: int) -> jnp.ndarray:
    """Float64 wrapped-normal cluster (``sigma`` at the origin) gyro-translated to a centre at scaled radius ``a``."""
    H = Hyperboloid(dtype=jnp.float64)
    u_D = np.random.default_rng(seed).normal(size=dim)
    centre_A = jnp.asarray(np.concatenate([[np.cosh(a)], np.sinh(a) * u_D / np.linalg.norm(u_D)]) / np.sqrt(c))
    x0_NA = _hyp_points(seed, n, dim, c, sigma, jnp.float64)
    return jax.vmap(H.addition, in_axes=(None, 0, None))(centre_A, x0_NA, c)


def test_centering_matches_boost_in_float64():
    """In float64 at a moderate radius, centering on ``mean_`` is the boost ``x @ boost_ᵀ`` to rounding."""
    c, dim = 0.5, 5
    H = Hyperboloid(dtype=jnp.float64)
    x = _cluster_at_radius(2.0, c, dim, 24, 0.5, seed=3)
    model = HoroPCA(H, n_components=2, max_steps=10).fit(x, c, jax.random.PRNGKey(1))
    _, ball_boost_NK = transform_horopca(H.proj_batch(x @ model.boost_.T, c), model.components_, c)
    z_boost = jax.vmap(iso.poincare_to_hyperboloid, in_axes=(0, None))(ball_boost_NK, c)
    np.testing.assert_allclose(np.asarray(model.transform(x)), np.asarray(z_boost), atol=1e-12)


def test_centering_at_large_radius_matches_float64():
    """A tight cluster at scaled radius 8: the float32 fit and transform against float64 on the same inputs.

    Centering is ``(⊖μ) ⊕ x`` (``Hyperboloid.gyro_difference``). The boost matrix is the same map, but
    ``x @ Bᵀ`` forms each O(1) centred point from O(cosh a) entries, so its float32 error is ``eps·cosh²(a)``:
    on this cluster the boost-centred transform was 0.60 nats off (median 0.13) and ``total_variance_``
    6.7 % off, against 2.7e-4 nats and 3.8e-5 with the gyro-difference. ``total_variance_`` is the pairwise
    variance of the centred points, which the centering isometry preserves. The transform check copies the
    float32 fit's state into a float64 model, so both sides centre on the same mean and project onto the same
    components.
    """
    c, dim = 1.0, 5
    H32, H64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=jnp.float64)
    x32 = H32.proj_batch(_cluster_at_radius(8.0, c, dim, 64, 0.3, seed=11).astype(jnp.float32), c)
    x64 = H64.proj_batch(x32.astype(jnp.float64), c)  # the same float32 points, time slot rebuilt in float64
    model32 = HoroPCA(H32, n_components=2, max_steps=20).fit(x32, c, jax.random.PRNGKey(0))

    var64 = float(jnp.mean(compute_pairwise_distances(x64, H64, c) ** 2))
    assert float(model32.total_variance_) == pytest.approx(var64, rel=1e-3)

    model64 = HoroPCA(H64, n_components=2)
    model64.components_ = model32.components_.astype(jnp.float64)
    model64.mean_ = H64.proj(model32.mean_.astype(jnp.float64), c)
    model64.boost_ = H64.lorentz_boost(model64.mean_, c)
    model64.c_ = c
    z32 = H64.proj_batch(model32.transform(x32).astype(jnp.float64), c)
    err_N = jax.vmap(H64.dist, in_axes=(0, 0, None))(z32, model64.transform(x64), c)
    assert float(err_N.max()) < 2e-3, f"float32 transform {float(err_N.max()):.2e} geodesic from the float64 one"


# --- 20. end-to-end recovery of a planted 2-D submanifold ------------------------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_end_to_end_recovery(dtype):
    """A wrapped-normal K=2 submanifold zero-padded to D=5 and rotated is recovered by HoroPCA.

    Optimization-limited, single seed: relaxed documented tolerances (the fit is a non-convex
    Adam run). Deviates from the plan's max_steps=300 (which plateaus at EVR≈0.91): 1000 steps
    are needed to reach the global optimum, matching the plan's target rel≈1e-2 (f64).
    """
    c = 1.0
    n, dim = 128, 5
    H = Hyperboloid(dtype=dtype)

    # Planted 2-D submanifold: wrapped normal on H², spatial-padded to 5, rotated (an isometry).
    mu0 = H.origin(c, dim=3)
    x2 = wn.sample(jax.random.PRNGKey(7), mu0, c, sample_shape=(n,), scale=jnp.asarray(0.35, dtype=dtype))
    spatial = jnp.pad(x2[:, 1:], ((0, 0), (0, dim - 2)))
    time = jnp.sqrt(1.0 / c + jnp.sum(spatial**2, axis=1, keepdims=True))
    x_hi = jnp.concatenate([time, spatial], axis=1)
    rot, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(3), (dim, dim), dtype=dtype))
    x_rot = jax.vmap(H.proj, in_axes=(0, None))(x_hi.at[:, 1:].set(x_hi[:, 1:] @ rot.T), c)

    model = HoroPCA(H, n_components=2, max_steps=1000, lr=1e-2).fit(x_rot, c, jax.random.PRNGKey(9))
    z = model.transform(x_rot)  # (n, 3) hyperboloid

    # Pairwise distances of the recovered 2-D embedding match the original 2-D points.
    d_orig = np.asarray(compute_pairwise_distances(x2, H, c))
    d_out = np.asarray(compute_pairwise_distances(z, H, c))
    iu = np.triu_indices(n, 1)
    rel = np.abs(d_out[iu] - d_orig[iu]) / (np.abs(d_orig[iu]) + 1e-9)

    if dtype == jnp.float32:
        assert float(model.explained_variance_ratio_) > 0.95
        assert float(np.median(rel)) < 5e-2
    else:
        assert float(model.explained_variance_ratio_) > 0.99
        assert float(np.median(rel)) < 1e-2


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_boundary_input_is_finite(dtype):
    """A Poincaré input containing an exactly on-boundary point must not NaN the fit.

    Regression: the Poincaré branch of ``_to_hyperboloid`` used to lift without ball hygiene;
    ``poincare_to_hyperboloid`` floors ``1 - c‖y‖²`` instead of erroring, so an on-boundary
    point (routine under float32 saturation) lifted to a time coordinate ~1e15 and silently
    NaN'd the Fréchet mean — and with it every fitted attribute.
    """
    c = 1.0
    P = Poincare(dtype=dtype)
    x_hyp = _hyp_points(5, 32, 5, c, sigma=0.3, dtype=dtype)
    x_ball = jax.vmap(iso.hyperboloid_to_poincare, in_axes=(0, None))(x_hyp, c)
    boundary_D = jnp.zeros(5, dtype=dtype).at[0].set(1.0 / jnp.sqrt(jnp.asarray(c, dtype=dtype)))
    x_ball = x_ball.at[0].set(boundary_D)  # exactly on the ball boundary

    model = HoroPCA(P, n_components=2, max_steps=30).fit(x_ball, c, jax.random.PRNGKey(0))
    z = model.transform(x_ball)

    assert np.isfinite(np.asarray(model.mean_)).all()
    assert np.isfinite(np.asarray(model.components_)).all()
    assert np.isfinite(np.asarray(model.losses_)).all()
    assert np.isfinite(np.asarray(z)).all()


# --- 21. transform_horopca: the ball read-out is an isometry (audit M2-06) --------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("k", [1, 2, 3])
def test_transform_horopca_ball_coordinates_are_isometric(dtype, c, k):
    """Pairwise distances agree between the projected hyperboloid points and the K-ball read-out.

    ``transform_horopca``'s second output is ``hyperboloid_to_poincare(proj) @ q_orthoᵀ`` — the
    docstring claims that is an isometry onto the K-dimensional ball, which holds only because
    the projected spatial parts already lie in ``span(q_ortho)`` and the isometry is radial. The
    file otherwise checked the read-out for shape and in-ball membership only, so dropping the
    frame rotation, transposing it, or reading off the wrong K coordinates all passed.
    """
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H, P = Hyperboloid(dtype=dtype), Poincare(dtype=dtype)
    dim = 6
    x_NA = _hyp_points(19, 20, dim, c, sigma=0.5, dtype=dtype)
    q_KD = _ortho_q(2, k, dim, dtype)

    proj_NA, ball_NK = transform_horopca(x_NA, q_KD, c)
    assert ball_NK.shape == (20, k)

    d_hyp_NN = compute_pairwise_distances(proj_NA, H, c)
    d_ball_NN = compute_pairwise_distances(ball_NK, P, c)
    assert jnp.allclose(d_hyp_NN, d_ball_NN, atol=atol)


# --- 22. orthonormalize_rows on rank-deficient input (audit M2-12) ----------------------
@pytest.mark.parametrize(
    ("name", "q_KD"),
    [
        ("duplicate rows", [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        ("zero row", [[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]]),
        ("colinear rows", [[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
def test_orthonormalize_rows_on_rank_deficient_input(name, q_KD):
    """Rank-deficient input still yields finite, exactly row-orthonormal output.

    The horospherical projection's Sherman-Morrison inverse assumes orthonormal rows, so a NaN
    or a non-orthonormal frame here would surface far downstream as a silently wrong fit — and
    a fit whose Gaussian init happens to be near-degenerate is exactly how it would arrive.

    Pinned caveat, not a property to rely on: for a rank-deficient input the *span* is not
    preserved. Householder QR fills the deficient directions with arbitrary complements, so the
    duplicate-row case returns two distinct axes rather than one repeated direction.
    """
    q = jnp.asarray(q_KD, dtype=jnp.float64)
    out_KD = orthonormalize_rows(q)

    assert out_KD.shape == q.shape
    assert bool(jnp.isfinite(out_KD).all()), f"{name}: non-finite output {out_KD}"
    assert jnp.allclose(out_KD @ out_KD.T, jnp.eye(q.shape[0], dtype=jnp.float64), atol=1e-12)


# --- 23. HoroPCA input validation (audit M2-13) -----------------------------------------
def test_horopca_validation_errors():
    """All four guarded inputs raise: wrong manifold, wrong rank, wrong K, transform before fit."""
    dtype, c = jnp.float64, 1.0
    H = Hyperboloid(dtype=dtype)
    x_NA = _hyp_points(20, 12, 5, c, sigma=0.4, dtype=dtype)
    key = jax.random.PRNGKey(0)

    with pytest.raises(ValueError, match="supports 'Poincare', 'Hyperboloid', 'ProperVelocity', 'Klein' or 'HalfSpace'"):
        HoroPCA(Euclidean(dtype=dtype), n_components=2)

    with pytest.raises(ValueError, match="Expected a 2D array"):
        HoroPCA(H, n_components=2).fit(x_NA[0], c, key)

    for bad_k in (0, 6):  # spatial dim is 5
        with pytest.raises(ValueError, match="n_components must satisfy"):
            HoroPCA(H, n_components=bad_k).fit(x_NA, c, key)

    with pytest.raises(ValueError, match="must be fitted before calling transform"):
        HoroPCA(H, n_components=2).transform(x_NA)


# --- 23. degenerate data and the repeated projections (guard audit, batch 2) -------------
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_explained_variance_ratio_is_nan_when_every_point_coincides(dtype):
    """All points equal: total variance is 0 and so is the explained variance; their ratio is NaN, not 0.

    The ratio used to divide by ``floor_at(total_variance, MIN_NORM)`` and report 0 for data that has no
    variance to explain.
    """
    H = Hyperboloid(dtype=dtype)
    c = 1.0
    x_NA = jnp.tile(H.origin(c, dim=5)[None], (6, 1))
    model = HoroPCA(H, n_components=2, max_steps=5).fit(x_NA, c, jax.random.PRNGKey(0))
    assert float(model.total_variance_) == 0.0
    assert bool(jnp.isnan(model.explained_variance_ratio_))


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("scale", [3.0, 8.0])
def test_horo_projection_lands_on_the_sheet_and_tracks_float64_without_the_repeated_projections(k, scale):
    """The K ≥ 2 spine and the final point are not projected a second time; float32 stays on the sheet and near float64.

    ``expmap`` and ``expmap_0`` rebuild the time coordinate, so a trailing ``_proj`` repeated their work. Against a
    float64 run of the same code at geodesic radius up to about 8, the float32 relative error is at most 2.3e-6,
    no larger than with the trailing projections, and the membership defect ``|-x₀² + ‖x_s‖² + 1/c| / x₀²`` is
    at most 1.5e-7.
    """
    c, dim = 1.0, 6
    H = Hyperboloid(dtype=jnp.float64)
    s_ND = scale * jax.random.normal(jax.random.PRNGKey(1), (40, dim), dtype=jnp.float64)
    x64_NA = jax.vmap(lambda s_D: H.proj(jnp.concatenate([jnp.zeros(1, jnp.float64), s_D]), c))(s_ND)
    q64_KD = _ortho_q(k, k, dim, jnp.float64)
    ref_NA = jax.vmap(horo_projection, in_axes=(0, None, None))(x64_NA, q64_KD, c)
    out_NA = jax.vmap(horo_projection, in_axes=(0, None, None))(x64_NA.astype(jnp.float32), q64_KD.astype(jnp.float32), c)
    out64_NA = out_NA.astype(jnp.float64)
    rel = float(jnp.max(jnp.abs(out64_NA - ref_NA) / (1.0 + jnp.abs(ref_NA))))
    defect = float(
        jnp.max(jnp.abs(-(out64_NA[:, 0] ** 2) + jnp.sum(out64_NA[:, 1:] ** 2, axis=-1) + 1.0 / c) / out64_NA[:, 0] ** 2)
    )
    assert rel < 1e-5, rel
    assert defect < 1e-6, defect


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_horopca_loss_has_a_finite_gradient_at_coincident_projections(dtype):
    """Duplicate points make coincident projected pairs (and the diagonal always does): the loss gradient is finite.

    ``horopca_loss`` no longer asks for the smoothed distance: since 2.0 the default distance already has a zero
    gradient at a coincident pair.
    """
    c, dim = 1.0, 5
    H = Hyperboloid(dtype=dtype)
    s_ND = 0.8 * jax.random.normal(jax.random.PRNGKey(0), (12, dim), dtype=dtype)
    s_ND = s_ND.at[3].set(s_ND[2]).at[0].set(0.0)
    x_NA = jax.vmap(lambda s_D: H.proj(jnp.concatenate([jnp.zeros(1, dtype), s_D]), c))(s_ND)
    for k in (1, 2, 3):
        q_KD = jax.random.normal(jax.random.PRNGKey(k), (k, dim), dtype=dtype)
        grad_KD = jax.grad(horopca_loss)(q_KD, x_NA, c)
        assert bool(jnp.all(jnp.isfinite(grad_KD))), f"k = {k}"
        assert bool(jnp.any(grad_KD != 0.0)), f"k = {k}"
