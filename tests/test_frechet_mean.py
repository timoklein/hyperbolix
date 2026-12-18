"""Tests for the Karcher/Fréchet mean (``hyperbolix.decomposition.frechet_mean``).

Correctness anchors (all independent of the iteration itself):
- Karcher stationarity: the averaged log-map tangent vanishes at the mean.
- Two points → geodesic midpoint (equidistant, at half the pairwise distance; matches the
  closed-form Lorentz midpoint on the hyperboloid).
- A singleton is its own mean.
- Cross-model consistency: the Poincaré and hyperboloid means agree under the isometry.
- The output dtype is preserved and an explicit ``init_D`` reaches the same fixed point.
- The curvature-aware step converges on a batch spread past √c·d ≈ 2.
- On a product manifold the mean is the concatenation of the factor means.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.decomposition import frechet_mean
from hyperbolix.distributions import wrapped_normal_hyperboloid as wn
from hyperbolix.manifolds import Euclidean, HalfSpace, Hyperboloid, Klein, Poincare, ProductManifold, ProperVelocity
from hyperbolix.manifolds import isometry_mappings as iso
from hyperbolix.nn.hyperboloid_core import hyperboloid_midpoint

# One seed is enough for the fixed-point properties below: each item already averages over
# 20-24 wrapped-normal points, and the assertions (Karcher stationarity, the two-point
# midpoint identity, cross-model agreement) are algebraic properties of the iteration's fixed
# point, not data-dependent. The pair test keeps two seeds — its content *is* a random pair
# configuration. The dtype and curvature axes stay (tolerance path / curvature scaling).
SEEDS = [10]
PAIR_SEEDS = [10, 11]
DIMS = [2, 5, 10]
CURVATURES = [0.3, 1.0, 2.5]


def _hyp_points(seed: int, n: int, dim: int, c: float, sigma: float, dtype) -> jnp.ndarray:
    """Wrapped-normal samples on the hyperboloid, shape (n, dim+1)."""
    H = Hyperboloid(dtype=dtype)
    mu0 = H.origin(c, dim=dim + 1)
    return wn.sample(jax.random.PRNGKey(seed), mu0, c, sample_shape=(n,), scale=jnp.asarray(sigma, dtype=dtype))


def _stationarity_residual(x_NR, manifold, mean_R, c) -> float:
    """Riemannian norm of the averaged log-map tangent at ``mean_R`` (0 at a Karcher mean)."""
    logs = jax.vmap(manifold.logmap, in_axes=(0, None, None))(x_NR, mean_R, c)
    v = jnp.mean(logs, axis=0)
    return float(manifold.tangent_norm(v, mean_R, c))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("dim", [2, 5, 10])
@pytest.mark.parametrize("seed", SEEDS)
def test_frechet_mean_karcher_stationarity(dtype, c, dim, seed):
    """The averaged log-map tangent vanishes at the mean (both models)."""
    # High dim + high curvature needs more Karcher steps to reach the fixed point; a modest
    # spread keeps the far-out points inside the float32-reliable regime (dist ≲ few).
    atol = 5e-5 if dtype == jnp.float32 else 1e-6
    H, P = Hyperboloid(dtype=dtype), Poincare(dtype=dtype)
    x_hyp = _hyp_points(seed, 24, dim, c, sigma=0.25, dtype=dtype)
    x_ball = jax.vmap(iso.hyperboloid_to_poincare, in_axes=(0, None))(x_hyp, c)

    mean_hyp = frechet_mean(x_hyp, H, c, max_iters=300)
    mean_ball = frechet_mean(x_ball, P, c, max_iters=300)
    assert _stationarity_residual(x_hyp, H, mean_hyp, c) < atol
    assert _stationarity_residual(x_ball, P, mean_ball, c) < atol
    assert bool(H.is_in_manifold(mean_hyp, c))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("seed", PAIR_SEEDS)
def test_frechet_mean_two_points_is_geodesic_midpoint(dtype, c, seed):
    """Mean of two points is equidistant at half the pairwise distance and equals the Lorentz midpoint."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-7
    H = Hyperboloid(dtype=dtype)
    x = _hyp_points(seed, 2, 5, c, sigma=0.5, dtype=dtype)
    x1, x2 = x[0], x[1]

    mean = frechet_mean(x, H, c)
    d1 = H.dist(x1, mean, c)
    d2 = H.dist(x2, mean, c)
    half = H.dist(x1, x2, c) / 2.0
    assert d1 == pytest.approx(float(half), abs=atol)
    assert d2 == pytest.approx(float(half), abs=atol)

    # Independent oracle: the closed-form uniform Lorentz midpoint.
    weights = jnp.full((1, 2), 0.5, dtype=dtype)
    midpoint = hyperboloid_midpoint(x, weights, c)[0]
    assert jnp.allclose(mean, midpoint, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
def test_frechet_mean_singleton_is_itself(dtype, c):
    """The Fréchet mean of a single point is that point (geodesic distance ≈ 0).

    Checks geodesic distance, not raw coordinates: at high curvature the point's ambient
    coordinates are large (~5), so float32's ~1e-6 relative resolution shows up as a ~1e-2
    coordinate gap despite the two points being geodesically ~2e-3 apart.
    """
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    x = _hyp_points(3, 1, 5, c, sigma=0.5, dtype=dtype)
    mean = frechet_mean(x, H, c)
    assert float(H.dist(mean, x[0], c)) == pytest.approx(0.0, abs=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("seed", SEEDS)
def test_frechet_mean_cross_model_consistency(dtype, c, seed):
    """Poincaré and hyperboloid Fréchet means agree under the stereographic isometry."""
    atol = 5e-3 if dtype == jnp.float32 else 1e-6
    H, P = Hyperboloid(dtype=dtype), Poincare(dtype=dtype)
    x_hyp = _hyp_points(seed, 24, 5, c, sigma=0.3, dtype=dtype)
    x_ball = jax.vmap(iso.hyperboloid_to_poincare, in_axes=(0, None))(x_hyp, c)

    mean_hyp = frechet_mean(x_hyp, H, c, max_iters=300)
    mean_ball = frechet_mean(x_ball, P, c, max_iters=300)
    mean_hyp_as_ball = iso.hyperboloid_to_poincare(mean_hyp, c)
    assert jnp.allclose(mean_ball, mean_hyp_as_ball, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
def test_frechet_mean_dtype_and_explicit_init(dtype, c):
    """Output dtype is preserved and an explicit init_D reaches the same fixed point."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    H = Hyperboloid(dtype=dtype)
    x = _hyp_points(11, 20, 5, c, sigma=0.3, dtype=dtype)

    mean_default = frechet_mean(x, H, c, max_iters=300)
    assert mean_default.dtype == dtype

    mean_explicit = frechet_mean(x, H, c, init_D=x[0], max_iters=300)
    assert jnp.allclose(mean_default, mean_explicit, atol=atol)


# =============================================================================================
# Manifold-generic correctness (audit M2-07)
#
# Every test above runs on the Hyperboloid or the Poincaré ball, both of which get a
# closed-form initial estimate from ``frechet_mean``'s type dispatch. The ones below cover the
# other two branches: Euclidean (where the answer is known exactly) and the generic
# "start from x[0]" fallback that ProperVelocity, Klein and HalfSpace take.
# =============================================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_frechet_mean_euclidean_is_the_arithmetic_mean(dtype):
    """On the Euclidean manifold the Fréchet mean is exactly the arithmetic mean.

    The only closed-form ground truth available for the iteration itself: with logmap(x, m) =
    x - m the very first Karcher step lands on mean(x) and every later one is a no-op. A wrong
    step size, a dropped ``mean`` over points, or an off-by-one in the loop shows up here as a
    plain numeric disagreement rather than as a slower-converging fixed point.
    """
    atol = 1e-5 if dtype == jnp.float32 else 1e-12
    manifold = Euclidean(dtype=dtype)
    x_NR = jnp.asarray(np.random.default_rng(0).normal(size=(17, 4)), dtype=dtype)
    mean_R = frechet_mean(x_NR, manifold, 0.0)
    assert mean_R.dtype == dtype
    assert jnp.allclose(mean_R, jnp.mean(x_NR, axis=0), atol=atol)


@pytest.mark.parametrize("c", CURVATURES)
def test_frechet_mean_pv_is_a_stationary_point(c):
    """On ProperVelocity the returned point is a stationary point of Σ d(x_i, ·)².

    Oracle independent of the iteration: autodiff of the Fréchet objective. PV's representation
    space is unconstrained ℝⁿ and the metric is positive definite, so the Euclidean gradient
    vanishes exactly where the Riemannian one does. The perturbed control fixes the scale — the
    gradient is ~1e1 half a unit away, so ~1e-5 at the returned mean is not a vacuous bound.
    """
    dtype = jnp.float64  # the residual floor below is the f64 Karcher tolerance, not a property
    manifold = ProperVelocity(dtype=dtype)
    x_NR = jnp.asarray(np.random.default_rng(1).normal(size=(20, 4)) / np.sqrt(c), dtype=dtype)

    def objective(mean_R):
        return jnp.sum(jax.vmap(manifold.dist, in_axes=(0, None, None))(x_NR, mean_R, c) ** 2)

    mean_R = frechet_mean(x_NR, manifold, c, max_iters=300)
    assert float(jnp.linalg.norm(jax.grad(objective)(mean_R))) < 1e-5
    assert float(jnp.linalg.norm(jax.grad(objective)(mean_R + 0.5))) > 1.0


@pytest.mark.parametrize("model", ["Klein", "HalfSpace"])
@pytest.mark.parametrize("c", CURVATURES)
def test_frechet_mean_klein_halfspace_stationary_and_isometric(model, c):
    """On Klein and HalfSpace the mean is a stationary point and maps onto the hyperboloid mean.

    Same autodiff oracle as the PV test: both charts are open subsets of ℝⁿ with a positive-definite
    metric, so the Euclidean gradient of Σ d(x_i, ·)² vanishes exactly where the Riemannian one
    does. The points are mapped in from the hyperboloid, whose (closed-form-initialized) mean,
    mapped the same way, is a second answer computed on a different chart.
    """
    dtype = jnp.float64
    manifold, from_hyp = {
        "Klein": (Klein(dtype=dtype), iso.hyperboloid_to_klein),
        "HalfSpace": (HalfSpace(dtype=dtype), iso.hyperboloid_to_halfspace),
    }[model]
    x_hyp = _hyp_points(10, 20, 4, c, sigma=0.5, dtype=dtype)
    x_NR = jax.vmap(from_hyp, in_axes=(0, None))(x_hyp, c)

    def objective(mean_R):
        return jnp.sum(jax.vmap(manifold.dist, in_axes=(0, None, None))(x_NR, mean_R, c) ** 2)

    mean_R = frechet_mean(x_NR, manifold, c, max_iters=300)
    assert float(jnp.linalg.norm(jax.grad(objective)(mean_R))) < 1e-5
    assert float(jnp.linalg.norm(jax.grad(objective)(mean_R + 0.1))) > 1.0

    mean_hyp = frechet_mean(x_hyp, Hyperboloid(dtype=dtype), c, max_iters=300)
    assert float(manifold.dist(mean_R, from_hyp(mean_hyp, c), c)) < 1e-6


@pytest.mark.parametrize("seed", [0, 1])
def test_frechet_mean_converges_on_a_spread_batch(seed):
    """The curvature-aware step converges at spread √c·d ≈ 2, where the fixed Karcher step oscillates.

    Wrapped-normal cloud with tangent spread sigma·√D = 2 at c = 1, on the Hyperboloid and the same
    cloud in ProperVelocity. The Hessian of ½d² reaches a·coth(a) ≈ 2 in the non-radial directions
    there, so the old fixed step 1 overshoots. Measured residual after the default 100 iterations
    (seeds 0 / 1): old fixed step 1.3 / 3.4e-3 (Hyperboloid) and 1.3 / 0.13 (PV); curvature-aware
    step 1.1e-10 / 5.3e-10 and 1.1e-10 / 4.3e-10
    (logs/2026-09-29_follow-ups/4_fixes/frechet_spread_test_residuals.out).
    """
    dtype, c, dim = jnp.float64, 1.0, 16
    x_hyp = _hyp_points(seed, 64, dim, c, sigma=2.0 / np.sqrt(dim), dtype=dtype)
    x_pv = jax.vmap(iso.hyperboloid_to_pv, in_axes=(0, None))(x_hyp, c)
    for manifold, x_NR in ((Hyperboloid(dtype=dtype), x_hyp), (ProperVelocity(dtype=dtype), x_pv)):
        mean_R = frechet_mean(x_NR, manifold, c)  # default step_size and max_iters
        assert _stationarity_residual(x_NR, manifold, mean_R, c) < 1e-6


def test_frechet_mean_product_is_the_product_of_factor_means():
    """On a ProductManifold with per-factor curvatures the mean is the concatenated factor means.

    ½d² on a product is the sum of the factors' ½d², so its minimizer is the tuple of the factor
    minimizers. The two factors have different curvatures (a per-factor ``c`` sequence), which is
    what the curvature-aware step has to reduce to one scalar.
    """
    dtype, c_ball, c_hyp = jnp.float64, 1.0, 0.5
    P, H = Poincare(dtype=dtype), Hyperboloid(dtype=dtype)
    product = ProductManifold((P, 3), (H, 4), dtype=dtype)
    x_ball = jax.vmap(iso.hyperboloid_to_poincare, in_axes=(0, None))(_hyp_points(10, 20, 3, c_ball, 0.5, dtype), c_ball)
    x_hyp = _hyp_points(11, 20, 3, c_hyp, 0.5, dtype)
    x_NR = jnp.concatenate([x_ball, x_hyp], axis=-1)  # (20, 3 + 4)

    mean_R = frechet_mean(x_NR, product, (c_ball, c_hyp), max_iters=300)
    factor_means_R = jnp.concatenate(
        [frechet_mean(x_ball, P, c_ball, max_iters=300), frechet_mean(x_hyp, H, c_hyp, max_iters=300)]
    )
    assert mean_R.shape == (7,)
    assert jnp.allclose(mean_R, factor_means_R, atol=1e-6)


def test_frechet_mean_product_steps_each_factor_with_its_own_curvature():
    """Hyperboloid (c = 100) times Euclidean: each factor ends where its own single-manifold mean does (audit B17).

    One global step ``η = step_size / mean(a·coth a)`` with ``a = √c_max·d_product`` shrank the Euclidean
    factor's step by the hyperboloid factor's ``a·coth a`` (about 10 here): after the default 100 iterations
    the Euclidean factor was 80 off the arithmetic mean. The mean now runs factor by factor, each with its own
    ``c`` and step, so the Euclidean factor is exact after one step. ``init_D`` is split the same way.
    """
    dtype, c_hyp = jnp.float64, 100.0
    H, E = Hyperboloid(dtype=dtype), Euclidean(dtype=dtype)
    product = ProductManifold((H, 3), (E, 2), dtype=dtype)
    x_hyp = _hyp_points(12, 20, 2, c_hyp, 0.5, dtype)
    x_euc = 100.0 + 50.0 * jax.random.normal(jax.random.PRNGKey(13), (20, 2), dtype=dtype)
    x_NR = jnp.concatenate([x_hyp, x_euc], axis=-1)  # (20, 3 + 2)

    mean_R = frechet_mean(x_NR, product, (c_hyp, 0.0))
    np.testing.assert_allclose(np.asarray(mean_R[3:]), np.asarray(jnp.mean(x_euc, axis=0)), rtol=1e-13)
    np.testing.assert_array_equal(np.asarray(mean_R[:3]), np.asarray(frechet_mean(x_hyp, H, c_hyp)))

    # An explicit init is split per factor too.
    init_R = x_NR[0]
    mean_init_R = frechet_mean(x_NR, product, (c_hyp, 0.0), init_D=init_R)
    np.testing.assert_array_equal(np.asarray(mean_init_R[:3]), np.asarray(frechet_mean(x_hyp, H, c_hyp, init_D=init_R[:3])))
    np.testing.assert_allclose(np.asarray(mean_init_R[3:]), np.asarray(jnp.mean(x_euc, axis=0)), rtol=1e-13)


# =============================================================================================
# Iteration contract (audit M2-10)
# =============================================================================================


def test_frechet_mean_iteration_knobs_change_the_result():
    """``max_iters`` and ``tol`` actually gate the loop (they are not decorative).

    Both were passed by every caller and asserted by nothing: a ``while_loop`` condition that
    ignored either one — or a body that ran to convergence regardless — was invisible. A widely
    spread cloud (sigma = 0.9) is what makes one Karcher step visibly short of the fixed point.
    """
    dtype, c = jnp.float64, 1.0
    H = Hyperboloid(dtype=dtype)
    x_NR = _hyp_points(4, 24, 5, c, sigma=0.9, dtype=dtype)

    converged_R = frechet_mean(x_NR, H, c, max_iters=200)
    one_step_R = frechet_mean(x_NR, H, c, max_iters=1)
    loose_tol_R = frechet_mean(x_NR, H, c, tol=1e-1)

    assert float(H.dist(one_step_R, converged_R, c)) > 1e-2
    assert float(H.dist(loose_tol_R, converged_R, c)) > 1e-3
    # Tightening past the default barely moves the answer: the default tol = 1e-8 on the tangent
    # update already puts the estimate within ~1e-7 geodesic of the tol = 1e-14 fixed point,
    # five orders below the two gaps asserted above.
    assert float(H.dist(frechet_mean(x_NR, H, c, tol=1e-14, max_iters=200), converged_R, c)) < 1e-6


def _radial_cloud(seed: int, m: int, a: float, c: float, dim: int, sigma: float = 0.3, dtype=jnp.float64):
    """``m`` on-sheet points on ONE geodesic ray, scaled radii spread by ``sigma`` around ``a``.

    Polar form ``x = (cosh a_i, sinh a_i · u)/√c`` with ``‖u‖ = 1``: exactly on the sheet, and
    ``√c·d(0, x_i) = a_i`` by construction, so the cloud sits at a *named* scaled geodesic radius.
    The radial spread is what makes it hard — a cloud at one common radius has vanishing time
    components in its differences and does not cancel.
    """
    k_dir, k_rad = jax.random.split(jax.random.PRNGKey(seed))
    u_D = jax.random.normal(k_dir, (dim,), dtype=jnp.float64)
    u_D = u_D / jnp.linalg.norm(u_D)
    a_M = a + sigma * jax.random.normal(k_rad, (m,), dtype=jnp.float64)
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))
    time_M1 = (jnp.cosh(a_M) / sqrt_c)[:, None]
    space_MD = (jnp.sinh(a_M) / sqrt_c)[:, None] * u_D[None, :]
    return jnp.concatenate([time_M1, space_MD], axis=-1).astype(dtype)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_frechet_mean_radial_cloud_at_radius_9_matches_float64(seed):
    """Fréchet mean of a cloud at ``√c·d = 9`` stays within 2e-3 geodesic of the float64 answer.

    Every other item in this file samples wrapped normals with ``sigma ≤ 0.9`` around the origin,
    i.e. inside the float32-reliable regime; this one is the large-radius guard. It asserts
    accuracy against the float64 run rather than finiteness on purpose: the failure mode the
    hyperboloid work was chasing is a long finite-but-wrong phase (an ordinary on-manifold point
    in the wrong place) that only later turns into a NaN.

    Measured (M = 16, c = 0.5, D = 16, seeds 0-3): 8.6e-5 … 3.1e-4 geodesic.

    Scope, so the bound is not read as more than it is: ``frechet_mean`` consumes
    ``lorentz_midpoint`` only as its closed-form *initial* estimate, and the Karcher loop is a
    contraction that repairs a bad init — with a deliberately inaccurate midpoint substituted for
    the init the converged answer moves by less than 3e-4, at ``max_iters`` 1 as well as 300. So
    this pins the iteration and the hyperboloid primitives it calls at large radius, not the
    accuracy of the initial estimate.
    """
    c, m, dim, a = 0.5, 16, 16, 9.0
    H64, H32 = Hyperboloid(dtype=jnp.float64), Hyperboloid(dtype=jnp.float32)
    x64_MA = _radial_cloud(seed, m, a, c, dim)
    x32_MA = x64_MA.astype(jnp.float32)

    mean64_A = frechet_mean(x64_MA, H64, c, max_iters=300)
    mean32_A = frechet_mean(x32_MA, H32, c, max_iters=300)
    assert bool(jnp.all(jnp.isfinite(mean32_A)))

    err = float(H64.dist(mean32_A.astype(jnp.float64), mean64_A, c))
    assert err < 2e-3, f"seed {seed}: float32 Fréchet mean {err:.2e} geodesic from the float64 one"

    # Consistency band against the closed-form oracle this file already uses for the two-point
    # case. The two functionals coincide *exactly* only for two points, so this is a band and not
    # an identity: the float64 mean is itself 6.8e-5 … 2.8e-3 from the float64 midpoint here.
    weights_1M = jnp.full((1, m), 1.0 / m, dtype=jnp.float64)
    midpoint64_A = hyperboloid_midpoint(x64_MA, weights_1M, c)[0]
    gap = float(H64.dist(mean32_A.astype(jnp.float64), midpoint64_A, c))
    assert gap < 1e-2, f"seed {seed}: float32 Fréchet mean {gap:.2e} geodesic from the float64 Lorentz midpoint"


def test_frechet_mean_is_not_reverse_mode_differentiable():
    """Reverse-mode AD through the Karcher loop raises — the documented ``while_loop`` limit.

    Pinned rather than worked around: the docstring promises the loop is "used purely as a
    numerical solver", and a caller who wires the mean into a loss needs the failure to be this
    explicit error rather than a silently wrong gradient.
    """
    dtype, c = jnp.float64, 1.0
    H = Hyperboloid(dtype=dtype)
    x_NR = _hyp_points(4, 8, 5, c, sigma=0.4, dtype=dtype)
    with pytest.raises(ValueError, match=r"Reverse-mode differentiation does not work for lax\.while_loop"):
        jax.grad(lambda pts_NR: jnp.sum(frechet_mean(pts_NR, H, c)))(x_NR)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("model", ["Poincare", "Klein", "Hyperboloid"])
def test_frechet_mean_lies_on_the_manifold_without_a_projection_of_its_own(dtype, model):
    """The mean needs no projection of its own: the Euclidean-mean start and every ``expmap`` stay on the manifold.

    ``frechet_mean`` used to project the ball's starting mean and each updated mean again. Points a few ulps inside
    the ball's edge (a Poincaré cloud at norm ``0.99999/√c`` in one direction, so their Euclidean mean sits at the
    same norm), and a spread hyperboloid cloud, still give means that are members of the manifold.
    """
    c = 0.5
    M = {"Poincare": Poincare, "Klein": Klein, "Hyperboloid": Hyperboloid}[model](dtype=dtype)
    if model == "Hyperboloid":
        x_NR = _hyp_points(3, 20, 4, c, sigma=1.0, dtype=dtype)
    else:
        edge_R = jnp.asarray([0.6, 0.8, 0.0, 0.0], dtype) * (0.99999 / jnp.sqrt(jnp.asarray(c, dtype)))
        kick_NR = 1e-3 * jax.random.normal(jax.random.PRNGKey(2), (8, 4), dtype=dtype)
        x_NR = jax.vmap(M.proj, in_axes=(0, None))(edge_R[None] + kick_NR, c)
    mean_R = frechet_mean(x_NR, M, c)
    assert bool(jnp.all(jnp.isfinite(mean_R)))
    assert bool(M.is_in_manifold(mean_R, c))
