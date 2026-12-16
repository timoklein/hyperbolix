"""JAX manifold tests - vmap-native API.

Tests for the hyperbolix backend using vmap-native pure functions.
Adapted for the new single-point API with vmap for batching.

Fixtures are defined in tests/conftest.py and automatically loaded. The generic tests run on
``manifold_and_c`` (Euclidean / Poincaré / Hyperboloid / Klein / HalfSpace); ProperVelocity is covered by
``tests/test_pv_manifold.py``, whose namesakes are strictly stronger. Manifold-specific tests
request the dedicated ``poincare_and_c`` / ``hyperboloid_and_c`` fixtures instead of skipping
three quarters of a four-way parametrization.
"""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hyperbolix as hj
import hyperbolix.manifolds.poincare as poincare_impl
from hyperbolix.manifolds import _gyrovector_core, isometry_mappings
from hyperbolix.manifolds._base import default_atol
from hyperbolix.utils.precision import MATMUL_PRECISION

# ---------------------------------------------------------------------------
# Helper functions


def _split(points: jnp.ndarray, parts: int) -> tuple[jnp.ndarray, ...]:
    """Split points array into equal parts."""
    return tuple(jnp.array_split(points, parts, axis=0))


def _batch_is_in_manifold(manifold, points: jnp.ndarray, c: float) -> bool:
    """Check if all points in batch are on manifold."""
    is_in = jax.vmap(lambda p: manifold.is_in_manifold(p, c=c))
    return bool(jnp.all(is_in(points)))


def _batch_is_in_tangent_space(manifold, vectors: jnp.ndarray, points: jnp.ndarray, c: float) -> bool:
    """Check if all vectors in batch are in tangent space."""
    is_in = jax.vmap(lambda v, p: manifold.is_in_tangent_space(v, p, c=c))
    return bool(jnp.all(is_in(vectors, points)))


def _central_difference_jacobian(f, p_D: np.ndarray, h: float) -> np.ndarray:
    """``∂f/∂p`` of a float64 ``(n,) -> (m,)`` or scalar function by central differences, shape ``(m, n)``."""
    columns = []
    for i in range(p_D.size):
        e_D = np.zeros_like(p_D)
        e_D[i] = h
        plus = np.atleast_1d(np.asarray(f(jnp.asarray(p_D + e_D))))
        minus = np.atleast_1d(np.asarray(f(jnp.asarray(p_D - e_D))))
        columns.append((plus - minus) / (2.0 * h))
    return np.stack(columns, axis=-1)


def _dist_fn(manifold):
    """Return distance function.

    Class-based manifolds already provide the desired default distance version.
    """
    return manifold.dist


def _dist_0_fn(manifold):
    """Return origin distance function.

    Class-based manifolds already provide the desired default distance version.
    """
    return manifold.dist_0


def _is_euclidean(manifold) -> bool:
    return isinstance(manifold, hj.manifolds.Euclidean)


def _is_poincare(manifold) -> bool:
    return isinstance(manifold, hj.manifolds.Poincare)


def _is_hyperboloid(manifold) -> bool:
    return isinstance(manifold, hj.manifolds.Hyperboloid)


def _is_klein(manifold) -> bool:
    return isinstance(manifold, hj.manifolds.Klein)


def _is_gyrovector(manifold) -> bool:
    """Manifolds that carry a gyrovector-space structure (non-trivial scalar mul axioms).

    Klein is Ungar's Einstein gyrovector space: origin ``0``, inverse ``⊖x = -x``, so the
    Euclidean-style gyrovector checks apply to it unchanged.
    """
    return _is_euclidean(manifold) or _is_poincare(manifold) or _is_klein(manifold)


def _is_halfspace(manifold) -> bool:
    """The Poincaré upper half-space: a gyrovector space too (Möbius through the Cayley map), but
    with origin ``o = e_n/√c`` and inverse ``⊖x = (-x_s, x_n)/(c‖x‖²)``, so it is deliberately NOT
    in ``_is_gyrovector`` (whose checks assume origin ``0`` and ``⊖x = -x``) and gets its own
    branches wherever a test builds the origin or the inverse.
    """
    return isinstance(manifold, hj.manifolds.HalfSpace)


def _halfspace_origin(points: jnp.ndarray, c: float) -> jnp.ndarray:
    """The half-space origin ``o = e_n/√c`` (height in the last slot), broadcast to ``points``."""
    return jnp.zeros_like(points).at[..., -1].set(jnp.sqrt(1.0 / c))


def _halfspace_ominus(points: jnp.ndarray, c: float) -> jnp.ndarray:
    """Closed-form half-space gyro-inverse ``⊖x = (-x_s, x_n)/(c‖x‖²)``: the geodesic symmetry at ``o``
    (inversion in the sphere of radius ``1/√c`` about ``0``, then ``x_s → -x_s``)."""
    flipped = points.at[..., :-1].multiply(-1.0)
    return flipped / (c * jnp.sum(points**2, axis=-1, keepdims=True))


def _random_ball_point(rng: np.random.Generator, dim: int, max_radius: float) -> np.ndarray:
    """Random point strictly inside the ball of the given radius (uniform-on-ball direction/radius)."""
    direction = rng.normal(0.0, 1.0, size=dim)
    direction /= np.linalg.norm(direction)
    r = max_radius * rng.random() ** (1.0 / dim)
    return direction * r


def _shrink_for_float32(manifold, points: jnp.ndarray, c: float) -> jnp.ndarray:
    """Pull points toward the origin in float32 so geodesic distances stay in the library's
    reliable range (< 7); a no-op in float64.

    The identities tested with it hold at every interior point, so shrinking is harmless — it just
    avoids the near-boundary regime where float32 underflows the conformal factor. The float64 parametrization runs the same
    tests unshrunk and so still covers the full near-boundary range.
    """
    if points.dtype != jnp.dtype("float32"):
        return points
    scalar_mul_batch = jax.vmap(manifold.scalar_mul, in_axes=(0, 0, None))
    factor = jnp.full(points.shape[0], 0.2, dtype=points.dtype)
    return scalar_mul_batch(factor, points, c)


# ---------------------------------------------------------------------------
# Tests


def test_proj(manifold_and_c, uniform_points: jnp.ndarray) -> None:
    """Test projection keeps points on manifold."""
    manifold, c = manifold_and_c

    # Batch operations using vmap
    proj_batch = jax.vmap(manifold.proj, in_axes=(0, None))

    # Points should already be on manifold
    assert _batch_is_in_manifold(manifold, uniform_points, c)

    # Projecting should keep them on manifold
    projected = proj_batch(uniform_points, c)
    assert _batch_is_in_manifold(manifold, projected, c)

    # Single-point API should produce consistent projection
    sample = uniform_points[0]
    projected_single = manifold.proj(sample, c)
    assert bool(manifold.is_in_manifold(projected_single, c=c))

    # For points already on manifold, projection should be close to identity
    if _is_euclidean(manifold):
        assert jnp.allclose(projected, uniform_points)
        assert jnp.allclose(projected_single, sample)
    else:
        # For hyperbolic manifolds, points might be slightly adjusted
        assert jnp.allclose(projected, uniform_points, rtol=1e-5, atol=1e-5)
        assert jnp.allclose(projected_single, sample, rtol=1e-5, atol=1e-5)


def test_addition(manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray) -> None:
    """Test addition/Möbius addition operation."""
    manifold, c = manifold_and_c

    # The Hyperboloid implements the Lorentz gyrovector addition (Shi et al. 2026, Eq. 1):
    #   x ⊕ y = Exp_x(PT_{0→x}(Log_0(y))).
    # Its identity is the origin [√(1/c), 0…] (NOT zeros) and its inverse is
    # ⊖x = (-1) ⊙ x = [x₀, -x_s] (NOT -x), so the generic Euclidean-style body below does
    # not apply — verify the gyrogroup axioms here with the correct identity/inverse.
    if _is_hyperboloid(manifold):
        atol, rtol = tolerance
        if uniform_points.dtype == jnp.dtype("float32"):
            # Gyroaddition is a log_0 → ptransp → exp round-trip; relax f32 like other manifolds.
            atol, rtol = max(atol, 1e-2), max(rtol, 2e-2)

        addition_batch = jax.vmap(manifold.addition, in_axes=(0, 0, None))
        scalar_mul_batch = jax.vmap(manifold.scalar_mul, in_axes=(0, 0, None))

        origin = jnp.zeros_like(uniform_points)
        origin = origin.at[:, 0].set(jnp.sqrt(1.0 / c))

        # Closed-form inverse: ⊖x = (-1) ⊙ x = [x₀, -x_s]
        neg_ones = -jnp.ones(uniform_points.shape[0], dtype=uniform_points.dtype)
        ominus = scalar_mul_batch(neg_ones, uniform_points, c)
        ominus_expected = uniform_points.at[:, 1:].multiply(-1.0)
        assert jnp.allclose(ominus, ominus_expected, atol=atol, rtol=rtol)

        # Left/right identity: 0 ⊕ x = x and x ⊕ 0 = x
        assert jnp.allclose(addition_batch(origin, uniform_points, c), uniform_points, atol=atol, rtol=rtol)
        assert jnp.allclose(addition_batch(uniform_points, origin, c), uniform_points, atol=atol, rtol=rtol)

        # Left/right inverse: (⊖x) ⊕ x = 0 and x ⊕ (⊖x) = 0
        assert jnp.allclose(addition_batch(ominus, uniform_points, c), origin, atol=atol, rtol=rtol)
        assert jnp.allclose(addition_batch(uniform_points, ominus, c), origin, atol=atol, rtol=rtol)

        # Result stays on the manifold
        x_h, y_h = _split(uniform_points, 2)
        assert _batch_is_in_manifold(manifold, addition_batch(x_h, y_h, c), c)
        return

    # The HalfSpace carries the Möbius gyrogroup over by the Cayley map: identity o = e_n/√c
    # (NOT zeros), inverse ⊖x = (-x_s, x_n)/(c‖x‖²) (NOT -x). Same axioms as the generic body,
    # with the correct identity/inverse and the gyronorm ‖x‖ read as d(o, x).
    if _is_halfspace(manifold):
        atol, rtol = tolerance
        addition_batch = jax.vmap(manifold.addition, in_axes=(0, 0, None))
        gyro_difference_batch = jax.vmap(manifold.gyro_difference, in_axes=(0, 0, None))
        scalar_mul_batch = jax.vmap(manifold.scalar_mul, in_axes=(0, 0, None))
        dist_0_batch = jax.vmap(manifold.dist_0, in_axes=(0, None))

        origin = _halfspace_origin(uniform_points, c)
        ominus = _halfspace_ominus(uniform_points, c)

        # The closed-form inverse is (-1) ⊗ x and (⊖x) ⊕ o = gyro_difference(x, o)
        neg_ones = -jnp.ones(uniform_points.shape[0], dtype=uniform_points.dtype)
        assert jnp.allclose(scalar_mul_batch(neg_ones, uniform_points, c), ominus, atol=atol, rtol=rtol)
        assert jnp.allclose(gyro_difference_batch(uniform_points, origin, c), ominus, atol=atol, rtol=rtol)

        # Left/right identity: o ⊕ x = x and x ⊕ o = x
        assert jnp.allclose(addition_batch(origin, uniform_points, c), uniform_points, atol=atol, rtol=rtol)
        assert jnp.allclose(addition_batch(uniform_points, origin, c), uniform_points, atol=atol, rtol=rtol)

        # Left/right inverse: (⊖x) ⊕ x = o and x ⊕ (⊖x) = o
        assert jnp.allclose(addition_batch(ominus, uniform_points, c), origin, atol=atol, rtol=rtol)
        assert jnp.allclose(addition_batch(uniform_points, ominus, c), origin, atol=atol, rtol=rtol)

        # Distributive (automorphic inverse) law: ⊖(x ⊕ y) = (⊖x) ⊕ (⊖y)
        x, y = _split(uniform_points, 2)
        xy = addition_batch(x, y, c)
        ominus_x_ominus_y = addition_batch(_halfspace_ominus(x, c), _halfspace_ominus(y, c), c)
        assert jnp.allclose(_halfspace_ominus(xy, c), ominus_x_ominus_y, atol=atol, rtol=rtol)

        # Gyrotriangle inequality with gyronorm d(o, ·): d(o, x ⊕ y) ≤ d(o, x) + d(o, y)
        # (x ⊕ · is an isometry taking ⊖x to o, so d(o, x ⊕ y) = d(⊖x, y)).
        assert jnp.all(dist_0_batch(xy, c) <= dist_0_batch(x, c) + dist_0_batch(y, c) + atol)

        # Results stay on the manifold
        assert _batch_is_in_manifold(manifold, xy, c)
        return

    atol, rtol = tolerance
    x, y = _split(uniform_points, 2)

    # Batch operations using vmap
    addition_batch = jax.vmap(manifold.addition, in_axes=(0, 0, None))

    # Create origin/identity element
    identity = jnp.zeros_like(uniform_points)

    # Additive identity: 0 ⊕ x = x
    result1 = addition_batch(identity, uniform_points, c)
    assert jnp.allclose(result1, uniform_points, atol=atol, rtol=rtol)

    # Additive identity: x ⊕ 0 = x
    result2 = addition_batch(uniform_points, identity, c)
    assert jnp.allclose(result2, uniform_points, atol=atol, rtol=rtol)

    # Additive inverse: (-x) ⊕ x ≈ 0
    result3 = addition_batch(-uniform_points, uniform_points, c)
    assert jnp.allclose(result3, identity, atol=atol, rtol=rtol)

    # Additive inverse: x ⊕ (-x) ≈ 0
    result4 = addition_batch(uniform_points, -uniform_points, c)
    # Add 1 to avoid precision issues with values very close to zero
    assert jnp.allclose(result4 + 1, identity + 1, atol=atol, rtol=rtol)

    # Distributive law: -(x ⊕ y) = (-x) ⊕ (-y)
    result5 = addition_batch(x, y, c)
    assert jnp.allclose(-result5, addition_batch(-x, -y, c), atol=atol, rtol=rtol)

    # Gyrotriangle inequality: ‖x ⊕ y‖ ≤ ‖x‖ ⊕ ‖y‖
    xy_norm = jnp.linalg.norm(result5, axis=-1, keepdims=True)
    x_norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
    y_norm = jnp.linalg.norm(y, axis=-1, keepdims=True)
    norm_sum = addition_batch(x_norm, y_norm, c)
    assert jnp.all(xy_norm <= norm_sum + atol)

    # Results should stay on manifold
    assert _batch_is_in_manifold(manifold, result5, c)


@pytest.mark.parametrize("n", [2, 5])
def test_hyperboloid_gyro_addition(
    n: int, hyperboloid_and_c, tolerance: tuple[float, float], hyperboloid_points: jnp.ndarray
) -> None:
    """Deep correctness checks for the Hyperboloid Lorentz gyroaddition (Shi et al. 2026, Eq. 1).

    Validated three independent ways:
      1. Isometry cross-check against the trusted Poincaré Möbius addition (primary oracle):
         the stereographic projection is a gyrogroup isomorphism, so hyperboloid ⊕ must agree
         with adding in the Poincaré ball and mapping back.
      2. n-gyroaddition: n ⊙ x = x ⊕ x ⊕ … ⊕ x links the gyroaddition (Eq. 1) to the gyro
         scalar multiplication (Eq. 2).
      3. Left cancellation: (⊖x) ⊕ (x ⊕ y) = y, the defining law of a (left) gyrogroup.

    ``n`` (the multiplicity in check 2) is an explicit axis rather than an ``rng`` draw so a
    single-seed run still exercises more than one multiplicity.
    """
    manifold, c = hyperboloid_and_c
    uniform_points = hyperboloid_points

    atol, rtol = tolerance
    if uniform_points.dtype == jnp.dtype("float32"):
        atol, rtol = max(atol, 1e-2), max(rtol, 2e-2)

    addition_batch = jax.vmap(manifold.addition, in_axes=(0, 0, None))
    scalar_mul_batch = jax.vmap(manifold.scalar_mul, in_axes=(0, 0, None))
    x, y = _split(uniform_points, 2)

    # (1) Isometry cross-check against Poincaré Möbius addition (single addition — robust).
    poincare = hj.manifolds.Poincare(dtype=uniform_points.dtype)
    h2p = jax.vmap(isometry_mappings.hyperboloid_to_poincare, in_axes=(0, None))
    p2h = jax.vmap(isometry_mappings.poincare_to_hyperboloid, in_axes=(0, None))
    mobius_add = jax.vmap(poincare.addition, in_axes=(0, 0, None))

    got = addition_batch(x, y, c)
    expected = p2h(mobius_add(h2p(x, c), h2p(y, c), c), c)
    assert jnp.allclose(got, expected, atol=atol, rtol=rtol)
    assert _batch_is_in_manifold(manifold, got, c)

    # Shrink points so the multi-addition checks below keep geodesic distances in the
    # float32-reliable range (< 7); the gyrogroup laws are scale-independent.
    quarter = jnp.full(x.shape[0], 0.2, dtype=x.dtype)
    xs = scalar_mul_batch(quarter, x, c)
    ys = scalar_mul_batch(quarter, y, c)

    # (2) n-gyroaddition: n ⊙ xs = xs ⊕ xs ⊕ … ⊕ xs (n times).
    n_sum = xs
    for _ in range(n - 1):
        n_sum = addition_batch(n_sum, xs, c)
    n_scalar = jnp.full(xs.shape[0], float(n), dtype=xs.dtype)
    n_scaled = scalar_mul_batch(n_scalar, xs, c)
    assert jnp.allclose(n_sum, n_scaled, atol=atol, rtol=rtol)

    # (3) Left cancellation: (⊖xs) ⊕ (xs ⊕ ys) = ys.
    neg_ones = -jnp.ones(xs.shape[0], dtype=xs.dtype)
    ominus_xs = scalar_mul_batch(neg_ones, xs, c)
    left_cancel = addition_batch(ominus_xs, addition_batch(xs, ys, c), c)
    assert jnp.allclose(left_cancel, ys, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
@pytest.mark.parametrize("t", [0.5, 2.0])
def test_hyperboloid_scalar_mul_matches_the_closed_form_near_the_origin(dtype, c: float, t: float) -> None:
    """``t ⊙ x`` against its closed form, down to spatial radius 1e-8.

    With ``d₀ = arcsinh(√c‖x_s‖)/√c`` and ``x̂_s = x_s/‖x_s‖``::

        (t ⊙ x)₀   = cosh(√c·t·d₀)/√c
        (t ⊙ x)_s  = sinh(√c·t·d₀)/√c · x̂_s

    ``scalar_mul`` used to renormalize ``log_0(x)`` through ``sqrt(maximum(‖v‖², MIN_NORM))``,
    an effective 3.16e-8 floor on the tangent norm that this grid walks straight into (it was
    hidden behind ``dist_0``'s own, larger 1.5e-3 acosh floor and only became reachable once that
    was removed). It is now ``exp_0(t · log_0(x))`` with no floor at all.

    Float32 stops at radius 1e-3: below that ``cosh(√c·t·d₀)`` is 1.0 to the last bit, so the
    time coordinate carries no information and only the spatial part is meaningful.
    """
    manifold = hj.manifolds.Hyperboloid(dtype=dtype)
    sqrt_c = np.sqrt(c)
    radii = (1e-8, 1e-6, 1e-3, 1.0) if dtype == jnp.float64 else (1e-3, 1.0)
    rtol = 1e-12 if dtype == jnp.float64 else 1e-5

    direction = np.zeros(8)
    direction[0] = 1.0

    for r in radii:
        x_s = r * direction
        x_A = jnp.asarray(np.concatenate([[np.sqrt(1.0 / c + r**2)], x_s]).astype(dtype))

        d0 = np.arcsinh(sqrt_c * r) / sqrt_c
        expected_A = np.concatenate([[np.cosh(sqrt_c * t * d0) / sqrt_c], (np.sinh(sqrt_c * t * d0) / sqrt_c) * direction])

        got_A = np.asarray(manifold.scalar_mul(t, x_A, c), dtype=np.float64)
        assert np.allclose(got_A, expected_A, rtol=rtol, atol=0.0), f"r={r}: {got_A} != {expected_A}"


@pytest.mark.parametrize("n", [3, 6])
def test_scalar_mul(
    n: int, manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray, rng: np.random.Generator
) -> None:
    """Test scalar multiplication operation.

    ``n`` (the multiplicity in the n-gyroaddition check) is an explicit axis rather than an
    ``rng`` draw so a single-seed run still exercises more than one multiplicity.
    """
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    if _is_poincare(manifold) and uniform_points.dtype == jnp.dtype("float32"):
        rtol = max(rtol, 2e-2)

    # Create scalars - now as 1D array since scalar_mul expects scalar per point
    r1 = jnp.asarray(rng.random(uniform_points.shape[0]), dtype=uniform_points.dtype)
    r2 = jnp.asarray(rng.random(uniform_points.shape[0]), dtype=uniform_points.dtype)
    identity_scalars = jnp.ones(uniform_points.shape[0], dtype=uniform_points.dtype)

    # Batch operations using vmap
    scalar_mul_batch = jax.vmap(manifold.scalar_mul, in_axes=(0, 0, None))
    addition_batch = jax.vmap(manifold.addition, in_axes=(0, 0, None))

    # Multiplicative identity: 1 ⊗ x = x
    result1 = scalar_mul_batch(identity_scalars, uniform_points, c)
    assert jnp.allclose(result1, uniform_points, atol=atol, rtol=rtol)

    # Associative law: (r1*r2) ⊗ x = r1 ⊗ (r2 ⊗ x)
    result2 = scalar_mul_batch(r1 * r2, uniform_points, c)
    result3 = scalar_mul_batch(r1, scalar_mul_batch(r2, uniform_points, c), c)
    assert jnp.allclose(result2, result3, atol=atol, rtol=rtol)

    # Commutative in scalars: (r1*r2) ⊗ x = (r2*r1) ⊗ x
    result4 = scalar_mul_batch(r2 * r1, uniform_points, c)
    assert jnp.allclose(result2, result4, atol=atol, rtol=rtol)

    # Additional gyrovector properties (Euclidean, Poincaré, PV — not Hyperboloid)
    if _is_gyrovector(manifold):
        # N-Gyroaddition property: n ⊗ x = x ⊕ x ⊕ ... ⊕ x (n times)
        n_sum = jnp.zeros_like(uniform_points)
        for _ in range(n):
            n_sum = addition_batch(n_sum, uniform_points, c)
        n_scalar = jnp.ones(uniform_points.shape[0], dtype=uniform_points.dtype) * n
        result_n = scalar_mul_batch(n_scalar, uniform_points, c)
        assert jnp.allclose(n_sum, result_n, atol=atol, rtol=rtol)

        # Distributive law: (r1 + r2) ⊗ x = (r1 ⊗ x) ⊕ (r2 ⊗ x)
        result_dist = scalar_mul_batch(r1 + r2, uniform_points, c)
        result_r1 = scalar_mul_batch(r1, uniform_points, c)
        result_r2 = scalar_mul_batch(r2, uniform_points, c)
        result_add = addition_batch(result_r1, result_r2, c)
        assert jnp.allclose(result_dist, result_add, atol=atol, rtol=rtol)

        # Distributive law: (-r) ⊗ x = r ⊗ (-x)
        result_neg_r = scalar_mul_batch(-r1, uniform_points, c)
        result_r_neg = scalar_mul_batch(r1, -uniform_points, c)
        assert jnp.allclose(result_neg_r, result_r_neg, atol=atol, rtol=rtol)

        # Scaling property: direction preservation
        r_abs = jnp.abs(r1)
        result_scaled = scalar_mul_batch(r_abs, uniform_points, c)
        result_norm = jnp.linalg.norm(scalar_mul_batch(r1, uniform_points, c), axis=-1, keepdims=True)
        # Normalize to get direction
        left_side = result_scaled / result_norm
        right_side = uniform_points / jnp.linalg.norm(uniform_points, axis=-1, keepdims=True)
        assert jnp.allclose(left_side, right_side, atol=atol, rtol=rtol)

        # Homogeneity property: ‖r ⊗ x‖ = |r| ⊗ ‖x‖
        result_norm_lhs = jnp.linalg.norm(scalar_mul_batch(r1, uniform_points, c), axis=-1, keepdims=True)
        x_norm = jnp.linalg.norm(uniform_points, axis=-1, keepdims=True)
        result_norm_rhs = scalar_mul_batch(r_abs, x_norm, c)
        assert jnp.allclose(result_norm_lhs, result_norm_rhs, atol=atol, rtol=rtol)

    # The same gyrovector properties on the HalfSpace, with identity o = e_n/√c, inverse
    # ⊖x = (-x_s, x_n)/(c‖x‖²), gyronorm ‖x‖ = d(o, x), and "direction" read at o (log_o x / ‖log_o x‖)
    if _is_halfspace(manifold):
        dist_0_batch = jax.vmap(manifold.dist_0, in_axes=(0, None))
        logmap_0_batch = jax.vmap(manifold.logmap_0, in_axes=(0, None))

        # N-Gyroaddition property: n ⊗ x = x ⊕ x ⊕ ... ⊕ x (n times), starting from o
        n_sum = _halfspace_origin(uniform_points, c)
        for _ in range(n):
            n_sum = addition_batch(n_sum, uniform_points, c)
        n_scalar = jnp.ones(uniform_points.shape[0], dtype=uniform_points.dtype) * n
        result_n = scalar_mul_batch(n_scalar, uniform_points, c)
        assert jnp.allclose(n_sum, result_n, atol=atol, rtol=rtol)

        # Distributive law: (r1 + r2) ⊗ x = (r1 ⊗ x) ⊕ (r2 ⊗ x)
        result_dist = scalar_mul_batch(r1 + r2, uniform_points, c)
        result_r1 = scalar_mul_batch(r1, uniform_points, c)
        result_r2 = scalar_mul_batch(r2, uniform_points, c)
        result_add = addition_batch(result_r1, result_r2, c)
        assert jnp.allclose(result_dist, result_add, atol=atol, rtol=rtol)

        # Distributive law: (-r) ⊗ x = r ⊗ (⊖x)
        result_neg_r = scalar_mul_batch(-r1, uniform_points, c)
        result_r_neg = scalar_mul_batch(r1, _halfspace_ominus(uniform_points, c), c)
        assert jnp.allclose(result_neg_r, result_r_neg, atol=atol, rtol=rtol)

        # Scaling property: direction preservation at o
        r_abs = jnp.abs(r1)
        log_scaled = logmap_0_batch(scalar_mul_batch(r_abs, uniform_points, c), c)
        log_r = logmap_0_batch(scalar_mul_batch(r1, uniform_points, c), c)
        log_x = logmap_0_batch(uniform_points, c)
        left_side = log_scaled / jnp.linalg.norm(log_r, axis=-1, keepdims=True)
        right_side = log_x / jnp.linalg.norm(log_x, axis=-1, keepdims=True)
        assert jnp.allclose(left_side, right_side, atol=atol, rtol=rtol)

        # Homogeneity property: d(o, r ⊗ x) = |r|·d(o, x)
        result_norm_lhs = dist_0_batch(scalar_mul_batch(r1, uniform_points, c), c)
        result_norm_rhs = r_abs * dist_0_batch(uniform_points, c)
        assert jnp.allclose(result_norm_lhs, result_norm_rhs, atol=atol, rtol=rtol)

    # Numerical stability tests
    r_zero = 0.0
    r_small = float(atol)
    r_large = 10.0

    # Create epsilon-norm vector
    v_eps_norm = jnp.zeros((1, uniform_points.shape[1]), dtype=uniform_points.dtype)
    v_eps_norm = v_eps_norm.at[0, 0].set(atol)
    if _is_hyperboloid(manifold):
        v_eps_norm = v_eps_norm.at[0, 0].set(v_eps_norm[0, 0] + jnp.sqrt(1.0 / c))
        proj_single = jax.vmap(manifold.proj, in_axes=(0, None))
        v_eps_norm = proj_single(v_eps_norm, c)
    elif _is_halfspace(manifold):
        # o + atol·e_0: a point at distance ≈ atol from o, off the vertical axis
        v_eps_norm = v_eps_norm.at[0, -1].set(jnp.sqrt(1.0 / c))

    # Origin for comparison
    if _is_hyperboloid(manifold):
        origin = jnp.zeros_like(uniform_points)
        origin = origin.at[:, 0].set(jnp.sqrt(1.0 / c))
    elif _is_halfspace(manifold):
        origin = _halfspace_origin(uniform_points, c)
    else:
        origin = jnp.zeros_like(uniform_points)

    # Stability of multiplication with zero scalars
    r_zero_arr = jnp.zeros(uniform_points.shape[0])
    res = scalar_mul_batch(r_zero_arr, uniform_points, c)
    assert jnp.all(jnp.isfinite(res))
    assert _batch_is_in_manifold(manifold, res, c)
    assert jnp.allclose(res + 1, origin + 1, atol=atol, rtol=rtol)

    res = manifold.scalar_mul(r_zero, v_eps_norm[0], c)
    assert jnp.all(jnp.isfinite(res))
    assert manifold.is_in_manifold(res, c=c)
    assert jnp.allclose(res + 1, origin[0] + 1, atol=atol, rtol=rtol)

    # Stability of multiplication with small scalars
    res = manifold.scalar_mul(r_small, v_eps_norm[0], c)
    assert jnp.all(jnp.isfinite(res))
    assert manifold.is_in_manifold(res, c=c)
    assert res[0] > r_zero
    if _is_halfspace(manifold):
        # The height slot stays at the origin's o_n, not at 0
        assert jnp.allclose(res[1:], origin[0, 1:], atol=atol, rtol=rtol)
    else:
        assert jnp.allclose(res[1:], jnp.zeros_like(res[1:]), atol=atol, rtol=rtol)

    # Stability of multiplication with large scalars
    if _is_gyrovector(manifold) or _is_halfspace(manifold):
        # Note: Hyperboloid manifold may fail is_in_manifold check with large scalars
        # due to numerical instabilities in the Minkowski inner product
        r_large_arr = jnp.ones(uniform_points.shape[0]) * r_large
        res = scalar_mul_batch(r_large_arr, uniform_points, c)
        assert jnp.all(jnp.isfinite(res))
        assert _batch_is_in_manifold(manifold, res, c)

    res = manifold.scalar_mul(r_large, v_eps_norm[0], c)
    assert jnp.all(jnp.isfinite(res))
    assert manifold.is_in_manifold(res, c=c)
    assert res[0] > r_zero
    assert jnp.allclose(res[1:] + 1, origin[0, 1:] + 1, atol=atol, rtol=rtol)

    # Results should stay on manifold
    assert _batch_is_in_manifold(manifold, result1, c)


def test_gyration(
    poincare_and_c, tolerance: tuple[float, float], poincare_points: jnp.ndarray, rng: np.random.Generator
) -> None:
    """Test the gyration operation of the PoincareBall.

    Gyration is a fundamental operation in gyrogroups that restores commutativity
    in the non-commutative Möbius addition. This test verifies all the gyrogroup
    axioms and properties.

    Poincaré-only: this exercises the Möbius ``_gyration`` helper (PV has its own, distinct
    gyration algebra, which is not routed through this helper).
    """
    manifold, c = poincare_and_c
    uniform_points = poincare_points

    atol, rtol = tolerance
    x, y, z, a = _split(uniform_points, 4)

    # Batch operations using vmap
    addition_batch = jax.vmap(manifold.addition, in_axes=(0, 0, None))
    gyration_batch = jax.vmap(poincare_impl._gyration, in_axes=(0, 0, 0, None))
    scalar_mul_batch = jax.vmap(manifold.scalar_mul, in_axes=(0, 0, None))

    # (Gyro-)commutative law: x ⊕ y = gyr[x,y](y ⊕ x)
    xy = addition_batch(x, y, c)
    yx = addition_batch(y, x, c)
    gyr_yx = gyration_batch(x, y, yx, c)
    assert jnp.allclose(xy, gyr_yx, atol=atol, rtol=rtol)

    # Gyrosum inversion law: -(x ⊕ y) = gyr[x,y]((-y) ⊕ (-x))
    neg_xy = -addition_batch(x, y, c)
    neg_y_neg_x = addition_batch(-y, -x, c)
    gyr_neg = gyration_batch(x, y, neg_y_neg_x, c)
    assert jnp.allclose(neg_xy, gyr_neg, atol=atol, rtol=rtol)

    # Left (gyro-)associative law: x ⊕ (y ⊕ z) = (x ⊕ y) ⊕ gyr[x,y]z
    left_side = addition_batch(x, addition_batch(y, z, c), c)
    gyr_z = gyration_batch(x, y, z, c)
    right_side = addition_batch(addition_batch(x, y, c), gyr_z, c)
    assert jnp.allclose(left_side, right_side, atol=atol, rtol=rtol)

    # Right (gyro-)associative law: (x ⊕ y) ⊕ z = x ⊕ (y ⊕ gyr[y,x]z)
    left_side = addition_batch(addition_batch(x, y, c), z, c)
    gyr_yx_z = gyration_batch(y, x, z, c)
    right_side = addition_batch(x, addition_batch(y, gyr_yx_z, c), c)
    assert jnp.allclose(left_side, right_side, atol=atol, rtol=rtol)

    # Möbius addition under gyrations: gyr[x,y](z ⊕ a) = gyr[x,y]z ⊕ gyr[x,y]a
    za = addition_batch(z, a, c)
    gyr_za = gyration_batch(x, y, za, c)
    gyr_z = gyration_batch(x, y, z, c)
    gyr_a = gyration_batch(x, y, a, c)
    gyr_z_gyr_a = addition_batch(gyr_z, gyr_a, c)
    assert jnp.allclose(gyr_za, gyr_z_gyr_a, atol=atol, rtol=rtol)

    # Left loop property: gyr[x,y]z = gyr[x⊕y,y]z
    gyr_xy = gyration_batch(x, y, z, c)
    xy = addition_batch(x, y, c)
    gyr_xy_y = gyration_batch(xy, y, z, c)
    assert jnp.allclose(gyr_xy, gyr_xy_y, atol=atol, rtol=rtol)

    # Right loop property: gyr[x,y]z = gyr[x,y⊕x]z
    gyr_xy = gyration_batch(x, y, z, c)
    yx = addition_batch(y, x, c)
    gyr_x_yx = gyration_batch(x, yx, z, c)
    assert jnp.allclose(gyr_xy, gyr_x_yx, atol=atol, rtol=rtol)

    # Identity gyroautomorphism property: gyr[r1⊗x, r2⊗x]y = y
    r1 = jnp.asarray(rng.random(x.shape[0]), dtype=x.dtype)
    r2 = jnp.asarray(rng.random(x.shape[0]), dtype=x.dtype)
    r1_x = scalar_mul_batch(r1, x, c)
    r2_x = scalar_mul_batch(r2, x, c)
    gyr_identity = gyration_batch(r1_x, r2_x, y, c)
    assert jnp.allclose(gyr_identity, y, atol=atol, rtol=rtol)

    # Gyroautomorphism property: gyr[x,y](r⊗z) = r⊗gyr[x,y]z
    r_z = scalar_mul_batch(r1, z, c)
    gyr_r_z = gyration_batch(x, y, r_z, c)
    gyr_z = gyration_batch(x, y, z, c)
    r_gyr_z = scalar_mul_batch(r1, gyr_z, c)
    assert jnp.allclose(gyr_r_z, r_gyr_z, atol=atol, rtol=rtol)

    # First gyrogroup theorems
    zero = jnp.zeros_like(x)
    # gyr[x,0]z = z
    gyr_x_0 = gyration_batch(x, zero, z, c)
    assert jnp.allclose(gyr_x_0, z, atol=atol, rtol=rtol)
    # gyr[0,x]z = z
    gyr_0_x = gyration_batch(zero, x, z, c)
    assert jnp.allclose(gyr_0_x, z, atol=atol, rtol=rtol)
    # gyr[x,x]z = z
    gyr_x_x = gyration_batch(x, x, z, c)
    assert jnp.allclose(gyr_x_x, z, atol=atol, rtol=rtol)
    # gyr[x,y]0 = 0
    gyr_xy_0 = gyration_batch(x, y, zero, c)
    assert jnp.allclose(gyr_xy_0, zero, atol=atol, rtol=rtol)
    # gyr[x,y](-z) = -gyr[x,y]z
    gyr_neg_z = gyration_batch(x, y, -z, c)
    neg_gyr_z = -gyration_batch(x, y, z, c)
    assert jnp.allclose(gyr_neg_z, neg_gyr_z, atol=atol, rtol=rtol)


def test_dist_properties(manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray) -> None:
    """Test distance function properties."""
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    x, y, z = _split(uniform_points, 3)

    # Batch operations using vmap with manifold-specific distance signature
    dist_fn = _dist_fn(manifold)
    dist_batch = jax.vmap(dist_fn, in_axes=(0, 0, None))

    # Non-negativity: d(x, y) ≥ 0
    d_xy = dist_batch(x, y, c)
    assert jnp.all(d_xy >= -atol)

    # Identity: d(x, x) = 0
    d_xx = dist_batch(x, x, c)
    assert jnp.allclose(d_xx, 0.0, atol=atol, rtol=rtol)

    # Symmetry: d(x, y) = d(y, x)
    d_yx = dist_batch(y, x, c)
    assert jnp.allclose(d_xy, d_yx, atol=atol, rtol=rtol)

    # Triangle inequality: d(x, z) ≤ d(x, y) + d(y, z)
    d_xz = dist_batch(x, z, c)
    d_yz = dist_batch(y, z, c)
    assert jnp.all(d_xz <= d_xy + d_yz + atol)


def test_dist_0(manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray) -> None:
    """Test distance from origin."""
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    # Batch operations using vmap with manifold-specific distance signature
    dist_0_fn = _dist_0_fn(manifold)
    dist_fn = _dist_fn(manifold)
    dist_0_batch = jax.vmap(dist_0_fn, in_axes=(0, None))
    dist_batch = jax.vmap(dist_fn, in_axes=(0, 0, None))

    # dist_0 should match dist(x, origin)
    if _is_hyperboloid(manifold):
        # Hyperboloid origin: [sqrt(1/c), 0, ..., 0]
        origin = jnp.zeros_like(uniform_points)
        origin = origin.at[:, 0].set(jnp.sqrt(1.0 / c))
    elif _is_halfspace(manifold):
        # HalfSpace origin: [0, ..., 0, sqrt(1/c)]
        origin = _halfspace_origin(uniform_points, c)
    else:
        origin = jnp.zeros_like(uniform_points)

    d1 = dist_0_batch(uniform_points, c)
    d2 = dist_batch(uniform_points, origin, c)

    assert jnp.allclose(d1, d2, atol=atol, rtol=rtol)


def test_sqdist_is_the_squared_distance(manifold_and_c, uniform_points: jnp.ndarray) -> None:
    """``sqdist`` equals ``dist ** 2`` to a few ulp on every manifold of the fixture, and is exactly 0 at ``x == y``."""
    manifold, c = manifold_and_c
    x, y = _split(uniform_points, 2)
    sq = np.asarray(jax.jit(jax.vmap(manifold.sqdist, in_axes=(0, 0, None)))(x, y, c), np.float64)
    d = np.asarray(jax.jit(jax.vmap(manifold.dist, in_axes=(0, 0, None)))(x, y, c), np.float64)
    eps = float(jnp.finfo(uniform_points.dtype).eps)
    # Measured at most 4.1 ulp on CPU and 4.8 on an A100 (float32 Hyperboloid, dim 2).
    assert np.all(np.abs(sq - d**2) <= 16 * eps * d**2), float(np.max(np.abs(sq - d**2) / d**2) / eps)
    assert np.all(np.asarray(jax.vmap(manifold.sqdist, in_axes=(0, 0, None))(x, x, c)) == 0.0)


def _euclidean_sqdist_cases() -> tuple[np.ndarray, list[str]]:
    """(N, 2·D + 1) float64 rows ``z = (x, y, c)``, D = 4: coincident pairs, pairs 1e-12 to 1e-3 apart, far pairs."""
    gen = np.random.default_rng(31)
    rows, kinds = [], []
    for scale in (1.0, 100.0):
        x_D = scale * gen.normal(size=4)
        u_D = gen.normal(size=4)
        u_D /= np.linalg.norm(u_D)
        for off in (0.0, 1e-12, 1e-9, 1e-6, 1e-3):
            rows.append(np.concatenate([x_D, x_D + off * scale * u_D, [0.0]]))
            kinds.append("coincident" if off == 0.0 else "near")
        rows.append(np.concatenate([x_D, scale * gen.normal(size=4), [1.0]]))
        kinds.append("far")
    return np.stack(rows), kinds


def test_euclidean_sqdist_hessian_is_twice_the_metric_everywhere() -> None:
    """``Euclidean.sqdist`` has Hessian ``2·[[I, -I], [-I, I]]`` in ``(x, y)`` and 0 in ``c``, at coincident, near and
    far pairs, in float32 and float64; second differences of the float64 value (exact for a quadratic, step 1/2)
    agree; ``dist ** 2`` has Hessian 0 at a coincident pair. Float32 values match float64 at the same stored inputs."""
    z_NZ, kinds = _euclidean_sqdist_cases()
    n_z = z_NZ.shape[1]
    want = np.zeros((n_z, n_z))
    want[:8, :8] = 2.0 * np.block([[np.eye(4), -np.eye(4)], [-np.eye(4), np.eye(4)]])
    values = {}
    for dtype in (jnp.float32, jnp.float64):
        m = hj.manifolds.Euclidean(dtype=dtype)

        def fn(z, m=m):
            return m.sqdist(z[:4], z[4:8], z[8])

        z_cast = jnp.asarray(z_NZ, dtype)
        hess = np.asarray(jax.jit(jax.vmap(jax.hessian(fn)))(z_cast))
        assert np.array_equal(hess, np.broadcast_to(want, hess.shape)), (dtype, kinds)
        values[dtype] = np.asarray(jax.vmap(fn)(z_cast), np.float64)
    fn64 = jax.jit(jax.vmap(lambda z: hj.manifolds.Euclidean(dtype=jnp.float64).sqdist(z[:4], z[4:8], z[8])))
    h = 0.5
    for z_Z, kind in zip(z_NZ, kinds, strict=True):
        fd = np.zeros((n_z, n_z))
        for i in range(n_z):
            for j in range(n_z):
                probes = []
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    zp = z_Z.copy()
                    zp[i] += si * h
                    zp[j] += sj * h
                    probes.append(zp)
                f = np.asarray(fn64(jnp.asarray(np.stack(probes))))
                fd[i, j] = (f[0] - f[1] - f[2] + f[3]) / (4.0 * h * h)
        np.testing.assert_allclose(fd, want, rtol=0.0, atol=1e-9 * max(1.0, float(z_Z @ z_Z)), err_msg=kind)
    z32_64 = jnp.asarray(z_NZ, jnp.float32).astype(jnp.float64)
    stored64 = np.asarray(jax.vmap(lambda z: hj.manifolds.Euclidean(dtype=jnp.float64).sqdist(z[:4], z[4:8], z[8]))(z32_64))
    eps32 = float(jnp.finfo(jnp.float32).eps)
    assert np.all(np.abs(values[jnp.float32] - stored64) <= 4 * eps32 * stored64)
    dist_sq = jax.hessian(lambda z: hj.manifolds.Euclidean(dtype=jnp.float64).dist(z[:4], z[4:8], z[8]) ** 2)
    assert np.all(np.asarray(dist_sq(jnp.asarray(z_NZ[0]))) == 0.0)


def test_hyperboloid_lorentzian_sqdist(
    hyperboloid_and_c, tolerance: tuple[float, float], hyperboloid_points: jnp.ndarray
) -> None:
    """Squared Lorentzian distance (Law et al. 2019), the acosh-free distance proxy.

    Checks it is zero at coincidence, non-negative, symmetric, and monotonically tied to the
    geodesic distance via the closed form d_L²(x, y) = (2/c)(cosh(√c · d(x, y)) - 1) — verified
    against an independent acosh-based ``dist``.
    """
    manifold, c = hyperboloid_and_c
    uniform_points = hyperboloid_points
    atol, rtol = tolerance

    x, y = _split(uniform_points, 2)
    # Keep geodesic distances in the float32-reliable range so cosh(√c·d) does not overflow the
    # closed-form check; a no-op in float64.
    x, y = _shrink_for_float32(manifold, x, c), _shrink_for_float32(manifold, y, c)

    sqdist_batch = jax.vmap(manifold.lorentzian_sqdist, in_axes=(0, 0, None))
    dist_batch = jax.vmap(manifold.dist, in_axes=(0, 0, None))

    # Non-negativity: d_L²(x, y) ≥ 0
    d2_xy = sqdist_batch(x, y, c)
    assert jnp.all(d2_xy >= -atol)

    # Identity: d_L²(x, x) = 0
    d2_xx = sqdist_batch(x, x, c)
    assert jnp.allclose(d2_xx, 0.0, atol=atol, rtol=rtol)

    # Symmetry: d_L²(x, y) = d_L²(y, x)
    d2_yx = sqdist_batch(y, x, c)
    assert jnp.allclose(d2_xy, d2_yx, atol=atol, rtol=rtol)

    # Closed-form tie to the (independent) geodesic distance: d_L² = (2/c)(cosh(√c·d) - 1).
    d_xy = dist_batch(x, y, c)
    expected = (2.0 / c) * (jnp.cosh(jnp.sqrt(c) * d_xy) - 1.0)
    is_f32 = uniform_points.dtype == jnp.dtype("float32")
    assert jnp.allclose(d2_xy, expected, atol=max(atol, 1e-3), rtol=max(rtol, 1e-2 if is_f32 else 1e-6))


# ---------------------------------------------------------------------------
# Cancellation-free dist/logmap/tangent_norm at large radius (WS-A hyperbolic-haversine fix)
# ---------------------------------------------------------------------------


def _stored_radius(spatial: np.ndarray, c: float) -> float:
    """``√c·d₀`` of the point whose **stored** spatial part is ``spatial``, in float64.

    ``arcsinh(√c·‖x_s‖)`` from the exact stored values, so it is the radius of the point the
    library is handed rather than of the real-arithmetic point it was meant to be.
    """
    s_64 = np.asarray(spatial, dtype=np.float64)
    return float(np.arcsinh(np.sqrt(c) * np.sqrt(float(np.dot(s_64, s_64)))))


def _radial_pair_exact_in_dtype(manifold, t: float, log2_ratio: int, c: float, dim: int, dtype):
    """Two points on one radial geodesic, collinear **in the dtype** and not merely in the reals.

    ``x = expmap_0(t·v_hat)`` for a one-hot ``v_hat``, and ``y`` carries the spatial part
    ``ldexp(x_s, log2_ratio)`` — an exact power-of-two rescale, every mantissa unchanged — with
    ``y₀ = sqrt(1/c + ‖y_s‖²)`` derived in float64.

    Why that is exact rather than lucky: a float divide is *exponent-invariant*
    (``fl((2^k·p)/(2^k·q)) == fl(p/q)``, the exact quotient being unchanged), and ``safe_norm``
    divides by ``max|v|``, which also scales by exactly ``2^k``. So ``_polar_frame``'s two unit
    directions ``x_s/r_x`` and ``y_s/r_y`` come back **bit-identical**, its angular term ``chord``
    is exactly 0, and the distance reduces to the cancellation-free radial gap term. Building the
    two points from two independently rounded scalings instead leaves them proportional only to
    within an ulp, which the angular term amplifies by ``sqrt(r_x·r_y) ~ e^((a+b)/2)/(2·sqrt(c))``.

    Exponent invariance is measured, not assumed — XLA:GPU's float32 divide is only faithfully
    rounded and ``x/x != 1`` for 15.3 % of float32 values on an A100, yet 0 of 200 000 x 7 exponent
    shifts disagree there (``logs/2026-09-03_collinearity_tests/divide_invariance_gpu.json``).

    Returns ``(x, y, expected_distance)``, the distance being the difference of the two stored
    radii: ``(arcsinh(2^k·sinh(√c·t)) - √c·t)/√c``, which tends to ``k·ln 2/√c`` at large radius.
    """
    v_hat = jnp.zeros(dim + 1, dtype=dtype).at[1].set(1.0)  # unit spatial tangent at the origin
    x = manifold.expmap_0(jnp.asarray(t, dtype=dtype) * v_hat, c)
    x_s = np.asarray(x)[1:]
    y_s = np.ldexp(x_s, log2_ratio).astype(dtype)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y_s)), f"radial pair not representable at t={t}"
    y_s_64 = np.asarray(y_s, dtype=np.float64)
    y_time = np.sqrt(1.0 / c + float(np.dot(y_s_64, y_s_64)))
    y = jnp.asarray(np.concatenate([[y_time], y_s_64]).astype(dtype))
    expected = (_stored_radius(y_s, c) - _stored_radius(x_s, c)) / np.sqrt(c)
    return x, y, expected


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyperboloid_dist_stable_exact_along_radial_geodesic(dtype: jnp.dtype) -> None:
    """dist along a shared radial geodesic is exactly the radius difference — a closed form the
    Minkowski-inner cancellation bug corrupted past radius ~10 (f32) / ~20 (f64) under the old
    acosh form.

    ``x = expmap_0(t·v_hat)`` and ``y``, its spatial part rescaled by an exact factor 2, lie on the
    same geodesic ray through the origin, so ``d(x, y)`` is the difference of their radii — see
    :func:`_radial_pair_exact_in_dtype` for why that rescale makes the pair collinear *in the
    dtype*.

    Both dtypes now run their full radius list. The old version built ``y = expmap_0(t2·v_hat)`` as
    a second independent rounding and so could only assert collinearity where the two normalizations
    happened to agree: measured over 1300 (radius x curvature x dim) cells, that construction
    resolves the pair in 87.3 % of cells on an A100 in float32 — the one-hot ``v_hat`` hid the
    problem on CPU, where ``x_s/‖x_s‖`` is a correctly rounded ``s/s = 1``, but XLA:GPU's float32
    divide is only faithfully rounded and returns ``s/s != 1`` for 15.3 % of values. With the exact
    rescale it is 100 % of cells on CPU and on the A100 in both dtypes
    (``logs/2026-09-03_collinearity_tests/``). The float32 list stops at ``t = 43`` because
    ``sum(x_s²)`` inside ``expmap_0`` overflows float32 past spatial radius 1.8e19, which is a
    construction limit of the exponential map, not of ``dist``.
    """
    c = 1.0
    manifold = hj.manifolds.Hyperboloid(dtype=dtype)
    dim = 5

    if dtype == jnp.float32:
        atol, rtol = 4e-3, 4e-3
        radii = [9.0, 20.0, 30.0, 43.0]
    else:
        atol, rtol = 1e-7, 1e-7
        radii = [19.0, 40.0, 55.0]

    for t in radii:
        x, y, expected = _radial_pair_exact_in_dtype(manifold, t, 1, c, dim, dtype)
        d_default = manifold.dist(x, y, c)
        assert jnp.allclose(d_default, expected, atol=atol, rtol=rtol), f"t={t}: {d_default} vs {expected}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyperboloid_smoothed_must_be_a_static_bool(dtype: jnp.dtype) -> None:
    """``smoothed`` selects an arm only as a Python bool: an int or a traced value raises.

    An integer that slipped through (a 1.x ``version_idx`` habit, ``smoothed=2``) must raise rather
    than quietly selecting the smoothened arm. It is also keyword-only, so a stale positional
    ``version_idx`` raises ``TypeError``.
    """
    c = 1.0
    manifold = hj.manifolds.Hyperboloid(dtype=dtype)
    origin = jnp.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=dtype)
    x = manifold.proj(jnp.asarray([1.0, 0.1, 0.2, 0.0, 0.0, 0.0], dtype=dtype), c)
    y = manifold.proj(jnp.asarray([1.0, 0.3, 0.4, 0.0, 0.0, 0.0], dtype=dtype), c)

    for bad in (0, 1, 2, -1):
        with pytest.raises(TypeError):
            manifold.dist(x, y, c, smoothed=bad)
        with pytest.raises(TypeError):
            manifold.dist_0(x, c, smoothed=bad)
    with pytest.raises(TypeError):
        jax.jit(lambda s: manifold.dist(x, y, c, smoothed=s))(True)
    with pytest.raises(TypeError):
        manifold.dist(x, y, c, 1)
    with pytest.raises(TypeError):
        manifold.dist_0(x, c, 1)

    # The smoothened arm still has its strictly-positive floor at coincidence / the origin.
    assert float(manifold.dist(x, x, c, smoothed=True)) > 0.0
    assert float(manifold.dist_0(origin, c, smoothed=True)) > 0.0
    assert float(manifold.dist(x, x, c)) == 0.0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyperboloid_logmap_finite_and_norm_consistent_at_large_radius(dtype: jnp.dtype) -> None:
    """logmap stays finite and its tangent_norm matches dist at large radius.

    Same radial-geodesic construction as the dist test above, kept within the tangent_norm
    validity WS-A measured (exact to radius ~25 f64 / ~15 f32): the old ``_minkowski_inner``
    route NaN'd logmap from radius ~10 (f32) / ~20 (f64) and floored tangent_norm to ~0 past
    radius 8 (f32) / 20 (f64) on exactly-unit tangent vectors.
    """
    c = 1.0
    manifold = hj.manifolds.Hyperboloid(dtype=dtype)
    dim = 5
    v_hat = jnp.zeros(dim + 1, dtype=dtype).at[1].set(1.0)

    if dtype == jnp.float32:
        atol, rtol = 4e-3, 4e-3
        t1, t2 = 9.0, 10.0
    else:
        atol, rtol = 1e-7, 1e-7
        t1, t2 = 19.0, 20.0

    x = manifold.expmap_0(jnp.asarray(t1, dtype=dtype) * v_hat, c)
    y = manifold.expmap_0(jnp.asarray(t2, dtype=dtype) * v_hat, c)

    v = manifold.logmap(y, x, c)
    assert jnp.all(jnp.isfinite(v))

    d = manifold.dist(x, y, c)
    n = manifold.tangent_norm(v, x, c)
    assert jnp.allclose(n, d, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# NaN-gradient regression guards.
#
# These are singular-point guards: the failure mode is a 0/0 or 0·inf in a VJP at one specific
# point, which is independent of the sampled curvature, the ambient dimension and the batch.
# They therefore use a hardcoded point instead of the fixture matrix (one collected item each).


def test_hyperboloid_tangent_norm_zero_vector_finite_grad() -> None:
    """``tangent_norm`` must have a finite gradient at the zero tangent vector.

    sqrt'(0) = inf, so a bare ``sqrt(clip(⟨v,v⟩_L, 0))`` yields a 0·inf = NaN gradient at v = 0;
    the ``safe_norm``/``safe_hypot`` composition keeps it finite, with no floor on the value —
    the same double-``where`` device ``_expmap`` gets from ``floor_at(safe_sqrt(·), MIN_NORM)``.
    """
    manifold, c = hj.manifolds.Hyperboloid(dtype=jnp.float64), 1.0

    x0 = manifold.proj(jnp.array([1.0, 0.3, -0.2], dtype=jnp.float64), c)
    v0 = jnp.zeros_like(x0)  # zero tangent vector at x0

    n = manifold.tangent_norm(v0, x0, c)
    assert jnp.isfinite(n)

    grad = jax.grad(lambda v: manifold.tangent_norm(v, x0, c))(v0)
    assert jnp.all(jnp.isfinite(grad))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_hyperboloid_logmap_0_of_an_infinite_point_is_infinite_not_nan(dtype) -> None:
    """An ``inf`` spatial entry must not turn the whole tangent vector into NaN.

    ``safe_norm`` deliberately passes an ``inf`` through as ``inf`` so an out-of-range point stays
    visibly degenerate; the scale ``arcsinh(u)/u`` then evaluated ``inf/inf`` and NaN-poisoned every
    entry, the time slot included. The convention for an out-of-range input elsewhere in the module
    (``dist``/``_polar_frame``'s ``isfinite`` guard) is ``±inf``, so this asserts ``±inf`` on the
    infinite entries, their sign preserved, and a time slot that is still exactly 0.
    """
    manifold, c = hj.manifolds.Hyperboloid(dtype=dtype), 1.0
    inf = jnp.asarray(jnp.inf, dtype=dtype)

    # x₀ = inf is what the sheet constraint gives for an infinite spatial part; logmap_0 ignores it.
    y_A = jnp.asarray([inf, inf, -inf, 0.3, -0.5], dtype=dtype)
    v_A = manifold.logmap_0(y_A, c)

    assert not jnp.any(jnp.isnan(v_A)), f"logmap_0 must not return NaN for an infinite point: {v_A}"
    assert v_A[0] == 0.0, "log_0 is tangent at the origin, so its time slot stays exactly 0"
    assert v_A[1] == jnp.inf
    assert v_A[2] == -jnp.inf
    assert jnp.all(jnp.isfinite(v_A[3:])), "the finite spatial entries stay finite"

    # A finite point is unaffected: the guard fires only on a non-finite norm.
    y_finite_A = manifold.expmap_0(jnp.asarray([0.0, 0.4, -0.2, 0.1, 0.3], dtype=dtype), c)
    assert jnp.all(jnp.isfinite(manifold.logmap_0(y_finite_A, c)))


def test_poincare_tangent_norm_zero_vector_finite_grad() -> None:
    """``tangent_norm`` must have a finite gradient at the zero tangent vector (Poincaré).

    ``λ(x)·||v||`` with a bare ``jnp.linalg.norm`` has VJP 0/0 = NaN at v = 0; ``safe_norm``'s
    double-``where`` keeps it finite, with no floor on the value (``||0||_x`` is exactly 0).
    ``_expmap``/``_proj`` get the same guard from ``floor_at(safe_sqrt(sum(v**2)), MIN_NORM)``,
    where the floor is there because the norm is a divisor.
    """
    manifold, c = hj.manifolds.Poincare(dtype=jnp.float64), 1.0

    x0 = jnp.array([0.3, -0.2], dtype=jnp.float64)
    v0 = jnp.zeros_like(x0)  # zero tangent vector at x0

    n = manifold.tangent_norm(v0, x0, c)
    assert jnp.isfinite(n)

    grad = jax.grad(lambda v: manifold.tangent_norm(v, x0, c))(v0)
    assert jnp.all(jnp.isfinite(grad))


def test_poincare_logmap_coincident_finite_grad() -> None:
    """``logmap`` must have a finite gradient when y coincides with x (Poincaré).

    ``num = ||y - x||`` via a bare ``jnp.linalg.norm`` has VJP 0/0 = NaN at y = x; the safe norm
    keeps the gradient finite w.r.t. both arguments. The forward value is 0 either way.
    """
    manifold, c = hj.manifolds.Poincare(dtype=jnp.float64), 1.0

    x0 = jnp.array([0.3, -0.2], dtype=jnp.float64)
    y0 = x0  # coincident target

    v = manifold.logmap(y0, x0, c)
    assert jnp.all(jnp.isfinite(v))

    grad_y = jax.grad(lambda y: jnp.sum(manifold.logmap(y, x0, c)))(y0)
    grad_x = jax.grad(lambda x: jnp.sum(manifold.logmap(y0, x, c)))(x0)
    assert jnp.all(jnp.isfinite(grad_y))
    assert jnp.all(jnp.isfinite(grad_x))


def test_expmap_logmap_basic(
    manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray, rng: np.random.Generator
) -> None:
    """Test that expmap, logmap, and retraction produce valid outputs and satisfy consistency properties.

    Note: We don't test the inverse property expmap(logmap(y, x), x) ≈ y for
    arbitrary points because:
    1. Near-boundary points with large conformal factors (>10^4) cause numerical instability
    2. Float32 precision is insufficient for Möbius addition near the boundary
    3. PyTorch tests don't verify this property except at origin (see test_expmap_0_logmap_0_inverse)
    """
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    x, y = _split(uniform_points, 2)

    # Batch operations using vmap
    expmap_batch = jax.vmap(manifold.expmap, in_axes=(0, 0, None))
    expmap_0_batch = jax.vmap(manifold.expmap_0, in_axes=(0, None))
    retraction_batch = jax.vmap(manifold.retraction, in_axes=(0, 0, None))
    logmap_batch = jax.vmap(manifold.logmap, in_axes=(0, 0, None))
    logmap_0_batch = jax.vmap(manifold.logmap_0, in_axes=(0, None))
    tangent_proj_batch = jax.vmap(manifold.tangent_proj, in_axes=(0, 0, None))

    # Origin for consistency checks
    if _is_hyperboloid(manifold):
        origin = jnp.zeros_like(uniform_points)
        origin = origin.at[:, 0].set(jnp.sqrt(1.0 / c))
    elif _is_halfspace(manifold):
        origin = _halfspace_origin(uniform_points, c)
    else:
        origin = jnp.zeros_like(uniform_points)

    # Create random tangent vectors.
    bound = 10
    v = jnp.asarray(rng.uniform(-bound, bound, size=uniform_points.shape), dtype=uniform_points.dtype)
    v0 = v.copy()

    # Project onto tangent space for Hyperboloid
    if _is_hyperboloid(manifold):
        v0 = tangent_proj_batch(v, origin, c)
        v = tangent_proj_batch(v, uniform_points, c)

    assert _batch_is_in_tangent_space(manifold, v, uniform_points, c)
    assert _batch_is_in_tangent_space(manifold, v0, origin, c)

    # Numerical stability of expmap/expmap_0/retraction
    if _is_gyrovector(manifold):
        # Note: Hyperboloid may fail is_in_manifold check due to numerical errors

        # Expmap
        v_manif = expmap_batch(v, uniform_points, c)
        assert jnp.all(jnp.isfinite(v_manif))
        assert _batch_is_in_manifold(manifold, v_manif, c)

        # Expmap_0
        v0_manif = expmap_0_batch(v0, c)
        assert jnp.all(jnp.isfinite(v0_manif))
        assert _batch_is_in_manifold(manifold, v0_manif, c)

        # Retraction
        v_retr = retraction_batch(v, uniform_points, c)
        assert jnp.all(jnp.isfinite(v_retr))

        v0_retr = retraction_batch(v0, origin, c)
        assert jnp.all(jnp.isfinite(v0_retr))

    if _is_halfspace(manifold):
        # The same checks with the step at x rescaled to the Riemannian length it has at o
        # (‖v‖_x = ‖v/x_n‖/√c, and x_n = 1/√c at o): chart-coordinate v would be a step of
        # ‖v‖/(√c·x_n), unbounded as x_n → 0, which leaves any dtype — a scale mismatch, not a
        # property of expmap.
        v_x = v * (jnp.sqrt(c) * uniform_points[:, -1:])

        v_manif = expmap_batch(v_x, uniform_points, c)
        assert jnp.all(jnp.isfinite(v_manif))
        assert _batch_is_in_manifold(manifold, v_manif, c)

        v0_manif = expmap_0_batch(v0, c)
        assert jnp.all(jnp.isfinite(v0_manif))
        assert _batch_is_in_manifold(manifold, v0_manif, c)

        v_retr = retraction_batch(v_x, uniform_points, c)
        assert jnp.all(jnp.isfinite(v_retr))
        assert _batch_is_in_manifold(manifold, v_retr, c)

        v0_retr = retraction_batch(v0, origin, c)
        assert jnp.all(jnp.isfinite(v0_retr))
        assert _batch_is_in_manifold(manifold, v0_retr, c)

    # Numerical stability of logmap - check logmap produces finite tangent vectors
    if _is_poincare(manifold) and uniform_points.dtype == jnp.dtype("float32"):
        rtol = max(rtol, 3e-2)

    logmap_y_x = logmap_batch(y, x, c)
    assert jnp.all(jnp.isfinite(logmap_y_x))
    assert _batch_is_in_tangent_space(manifold, logmap_y_x, x, c)

    # Stability of inverse operation: expmap(logmap(y, x), x) is finite and on manifold
    # Note: expmap applies backprojection which is not injective
    res = expmap_batch(logmap_y_x, x, c)
    assert jnp.all(jnp.isfinite(res))
    assert _batch_is_in_manifold(manifold, res, c)

    # Consistency of expmap/logmap with expmap_0/logmap_0
    expmap_v0_origin = expmap_batch(v0, origin, c)
    expmap_0_v0 = expmap_0_batch(v0, c)
    assert jnp.allclose(expmap_v0_origin, expmap_0_v0, atol=atol, rtol=rtol)

    logmap_points_origin = logmap_batch(uniform_points, origin, c)
    logmap_0_points = logmap_0_batch(uniform_points, c)
    assert jnp.allclose(logmap_points_origin, logmap_0_points, atol=atol, rtol=rtol)


def test_expmap_0_logmap_0_inverse(manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray) -> None:
    """Test that exp_0 and log_0 are inverse operations."""
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    # Batch operations using vmap
    logmap_0_batch = jax.vmap(manifold.logmap_0, in_axes=(0, None))
    expmap_0_batch = jax.vmap(manifold.expmap_0, in_axes=(0, None))

    # log_0(x) maps x to tangent space at origin
    v = logmap_0_batch(uniform_points, c)

    # exp_0(v) should map back to x
    x_reconstructed = expmap_0_batch(v, c)

    assert jnp.allclose(x_reconstructed, uniform_points, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------------------------
# Poincaré expmap_0: the boundary clamp moved from the (dim,) result onto the scalar coefficient
# ---------------------------------------------------------------------------------------------
#
# ``_expmap_0`` used to compute ``tanh(√c‖v‖)/(√c‖v‖) · v`` and then call ``_proj`` on the result.
# ``_proj`` re-reduces ‖·‖ over the op's own output, which under ``jit(vmap)`` at B = 1e7 costs a
# whole extra XLA reduction kernel over (B, dim)-sized data. The current implementation caps the
# scalar coefficient instead, which is mathematically the same clamp. The three tests below pin
# (a) agreement with the old formula, including on the rows the old ``_proj`` actually clamped,
# (b) the postcondition ``‖exp_0(v)‖ ≤ max_norm`` the removed ``_proj`` used to provide, and
# (c) the gradient behaviour (finite at v = 0, Jacobian unchanged away from the clamp).

_EXPMAP_0_DIM = 32
_EXPMAP_0_NORMS = (1e-3, 1e-2, 0.1, 1.0, 5.0, 8.0, 10.0, 20.0)


def _expmap_0_reference(v_D: jnp.ndarray, c: float) -> jnp.ndarray:
    """The pre-change ``poincare._expmap_0``, written out verbatim as the reference.

    Raw ``jnp.tanh`` (not the clamped ``math_utils`` wrapper) followed by the ``_proj`` boundary
    clamp on the ``(dim,)`` result — deliberately independent of the implementation under test.
    """
    v_norm = jnp.sqrt(jnp.sum(v_D**2) + poincare_impl.MIN_NORM**2)
    c_norm_prod = jnp.sqrt(c) * v_norm
    return poincare_impl._proj(jnp.tanh(c_norm_prod) / c_norm_prod * v_D, c)


def _expmap_0_directions(dtype: jnp.dtype, seed: int, n: int = 64) -> jnp.ndarray:
    """``n`` random unit directions in ``_EXPMAP_0_DIM`` dimensions."""
    dirs_ND = np.random.default_rng(seed).normal(size=(n, _EXPMAP_0_DIM))
    dirs_ND /= np.linalg.norm(dirs_ND, axis=1, keepdims=True)
    return jnp.asarray(dirs_ND, dtype=dtype)


def _expmap_0_max_norm(dtype: jnp.dtype, c: float) -> float:
    """``_proj``'s boundary ``(1 - eps**0.75)/√c``, recomputed from the documented formula rather than from the helper.

    The margin is relative since 1.6.0; it was the absolute ``1/√c - eps**0.75`` before (the same at c = 1).
    """
    return (1.0 - float(jnp.finfo(dtype).eps ** 0.75)) / np.sqrt(c)


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_poincare_expmap_0_matches_the_projected_tanh_formula(dtype: jnp.dtype, c: float) -> None:
    """Scalar-clamp ``expmap_0`` reproduces ``_proj(tanh(√c‖v‖)/(√c‖v‖) · v)`` to a few ulps.

    The ``‖v‖ ∈ {8, 10, 20}`` rows are the point of the test: float32 ``jnp.tanh`` saturates to
    exactly 1.0 at ``√c‖v‖ ≈ 8``, so those are precisely the rows the old ``_proj`` clamped. The
    test asserts that at least one row on the grid was clamped, so a rewrite that stopped
    clamping altogether could not pass by making both sides trivially equal.

    Tolerance is stated in ulps because the two paths differ only in the rounding of a handful of
    scalar operations (and, off the clamp, in ``math_utils.tanh``'s ``expm1`` rewrite of the raw
    ``jnp.tanh`` the reference uses). Worst row-relative move measured on this grid, jax 0.9.1:
    3.05e-7 = 2.6 ulps at ``c = 2.5`` in float32 and 6.0e-16 = 2.7 ulps in float64 on CPU, lower
    on the A100; the bounds below are 4e-7 (3.4 ulps) and 1e-15 (4.5 ulps). Dropping the clamp
    would move the affected rows by ``eps**0.75`` ≈ 6.4e-6 relative in float32 — 16x the bound —
    so this still bites.
    """
    atol_rel = 4e-7 if dtype == jnp.float32 else 1e-15
    dirs_ND = _expmap_0_directions(dtype, seed=424242)
    max_norm = _expmap_0_max_norm(dtype, c)

    new_fn = jax.vmap(poincare_impl._expmap_0, in_axes=(0, None))
    old_fn = jax.vmap(_expmap_0_reference, in_axes=(0, None))

    clamped_rows = 0
    for norm in _EXPMAP_0_NORMS:
        v_ND = dirs_ND * jnp.asarray(norm, dtype=dtype)
        new_ND = np.asarray(new_fn(v_ND, c), dtype=np.float64)
        old_ND = np.asarray(old_fn(v_ND, c), dtype=np.float64)

        relative = np.linalg.norm(new_ND - old_ND, axis=1) / np.linalg.norm(old_ND, axis=1)
        assert relative.max() <= atol_rel, f"‖v‖={norm}, c={c}: max relative move {relative.max():.3e}"

        # A row sitting on the boundary is a row the old path had to clamp.
        clamped_rows += int(np.sum(np.linalg.norm(old_ND, axis=1) >= max_norm * (1.0 - 1e-6)))

    assert clamped_rows > 0, "grid never reached the boundary — the clamp was never exercised"


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_poincare_expmap_0_stays_inside_the_projection_boundary(dtype: jnp.dtype, c: float) -> None:
    """Every output row satisfies ``‖exp_0(v)‖ ≤ max_norm``, the postcondition ``_proj`` provided.

    ``max_norm = (1 - eps**0.75)/√c`` is recomputed here from the documented formula, not read back
    from ``_gyrovector_core``. The ``4·eps`` slack covers the rounding of the scalar coefficient;
    measured worst overshoot is 1.4 ulps (float32) / 2.3 ulps (float64) of ``max_norm``.
    """
    dirs_ND = _expmap_0_directions(dtype, seed=424242)
    max_norm = _expmap_0_max_norm(dtype, c)
    bound = max_norm * (1.0 + 4.0 * float(jnp.finfo(dtype).eps))
    new_fn = jax.vmap(poincare_impl._expmap_0, in_axes=(0, None))

    for norm in _EXPMAP_0_NORMS:
        v_ND = dirs_ND * jnp.asarray(norm, dtype=dtype)
        out_norms = np.linalg.norm(np.asarray(new_fn(v_ND, c), dtype=np.float64), axis=1)
        assert out_norms.max() <= bound, f"‖v‖={norm}, c={c}: {out_norms.max():.17g} > {bound:.17g}"


def test_poincare_expmap_0_gradients_survive_the_scalar_clamp(dtype: jnp.dtype) -> None:
    """``grad`` is finite at ``v = 0`` and the Jacobian is unchanged away from the boundary.

    The ``floor_at(safe_norm(v), MIN_NORM)`` norm is what keeps the gradient at the origin finite
    (``jnp.linalg.norm``'s VJP there is 0/0); the clamp must not disturb it. Away from the clamp
    the two coefficients differ only in ``tanh``'s own rounding, so the Jacobians agree far inside
    the stated tolerances: measured max absolute difference 0.0 (CPU, both dtypes) and 8.9e-8
    (float32) / 1.1e-16 (float64) on the A100.
    """
    c = 1.0
    atol = 1e-5 if dtype == jnp.float32 else 1e-12

    grad_D = jax.grad(lambda v: jnp.sum(poincare_impl._expmap_0(v, c)))(jnp.zeros((_EXPMAP_0_DIM,), dtype=dtype))
    assert bool(jnp.all(jnp.isfinite(grad_D)))

    # ‖v‖ ≤ 2 keeps tanh(√c‖v‖) well below saturation, i.e. strictly inside the clamp.
    dirs_ND = _expmap_0_directions(dtype, seed=7, n=4)
    for norm in (1e-3, 0.1, 1.0, 2.0):
        for direction_D in dirs_ND:
            v_D = direction_D * jnp.asarray(norm, dtype=dtype)
            jac_new_DD = jax.jacfwd(lambda u: poincare_impl._expmap_0(u, c))(v_D)
            jac_old_DD = jax.jacfwd(lambda u: _expmap_0_reference(u, c))(v_D)
            assert jnp.allclose(jac_new_DD, jac_old_DD, atol=atol, rtol=0.0)


# ---------------------------------------------------------------------------------------------
# Möbius addition: the boundary clamp moved from the (dim,) result onto an analytic scalar norm
# ---------------------------------------------------------------------------------------------
#
# ``_addition`` used to build ``num = A·x + B·y`` and call ``_proj(num/denom, c)``, which reduces
# ‖·‖ over the op's own (dim,) output — under ``jit(vmap)`` that costs XLA a whole extra kernel
# plus a round trip through (B, dim)-sized memory. The current implementation regroups the
# numerator as ``B·(x+y) + c‖x+y‖²·x`` (identical in exact arithmetic, since ``A - B = c‖x+y‖²``)
# and expands ‖num‖² in those same two coefficients, so the clamp becomes a scalar comparison
# computed entirely from reductions over the *inputs*.
#
# The regrouping is not cosmetic. Near the ball boundary with ``y ≈ -x`` the two pieces of
# ``A·x + B·y`` cancel to ``O(ε²)`` from ``O(ε)`` each (``ε := 1 - c‖x‖²``), so any norm derived
# analytically from ``A`` and ``B`` disagrees with the floating-point vector by ``eps/ε`` and the
# clamp can scale a row to sit *outside* the ball. ``B·(x+y)`` and ``c‖x+y‖²·x`` are individually
# the same order as their sum, which is what makes the analytic norm usable at all. Measured on
# 1.35M adversarial rows per dtype (logs/2026-09-03_b2_mobius_norm/probe_mobius_norm_cpu.json):
# the ``alpha/beta`` and naive three-dot forms overshoot the ceiling by up to 6.5e9 and 3.5e5 ulps
# respectively, this one by at most 10.
#
# The tests below pin (a) agreement with the old formula on well-conditioned inputs, including
# rows the old ``_proj`` actually clamped, (b) the postcondition ``‖x ⊕ y‖ ≤ max_norm`` that the
# removed ``_proj`` provided, held across the adversarial near-boundary antipodal grid, (c) that
# accuracy against a float64 reference *improved* rather than regressed, (d) the exact-antipode
# and coincident-point gradient behaviour, and (e) that an unclamped row is left untouched.

_MOBIUS_DIM = 32
_MOBIUS_CS = (0.3, 1.0, 2.5)
# ‖n‖/(ε/√c) for y = -x + n. The exact output norm passes through the ball ceiling around 1, so
# the rows near 1 are the ones where the clamp decision is both hardest and worst conditioned;
# they are kept in every finiteness/ball assertion and excluded only from the value comparison.
_MOBIUS_ETA_RATIOS = (0.01, 0.1, 0.5, 0.9, 0.99, 1.0, 1.01, 1.1, 2.0, 10.0)
_MOBIUS_ILL_CONDITIONED = (0.9, 0.99, 1.0, 1.01, 1.1)


def _mobius_boundary_floor(dtype: jnp.dtype, c: float) -> float:
    """``_boundary_floor``'s value, recomputed from the documented formula (as ``_mobius_eps_grid`` does).

    ``1 - c‖x‖²`` at the ``_proj`` ceiling ``(1 - eps**0.75)/√c``: ``2·eps**0.75 - eps**1.5`` at every
    ``c`` (the margin is relative since 1.6.0; with the absolute ``1/√c - eps**0.75`` it was
    ``2√c·eps**0.75 - c·eps**1.5``). Its **square** is the analytic minimum of the Möbius
    denominator; the floor that denominator carries is a quarter of it, :func:`_mobius_denominator_floor`.
    """
    del c  # the relative margin leaves the same gap at every curvature
    e_mach = float(jnp.finfo(dtype).eps)
    # `float(...)`, not the bare numpy scalar: a np.float64 is *not* weakly typed, so under
    # `jax_enable_x64` it would promote a float32 expression it is compared against to float64 —
    # and with it `_proj`'s ceiling, which is read from the dtype.
    return float(2.0 * e_mach**0.75 - e_mach**1.5)


def _mobius_denominator_floor(dtype: jnp.dtype, c: float) -> float:
    """``_boundary_divisor_floor²``, the Möbius denominator's floor: ``(_mobius_boundary_floor / 2)²``.

    A quarter of the denominator's analytic minimum, which sits inside the rounding band of capped
    pairs. Both replicas below moved with the code on 2026-09-29; they floored at the minimum
    itself, ``_mobius_boundary_floor²``, before.
    """
    return (0.5 * _mobius_boundary_floor(dtype, c)) ** 2


def _mobius_denominator_reference(x_D: jnp.ndarray, y_D: jnp.ndarray, c: float) -> jnp.ndarray:
    """``1 + 2c⟨x,y⟩ + c²‖x‖²‖y‖²`` in a cancellation-free spelling independent of the library's (``c > 0``).

    The factored identity ``(1 - c·r_x·r_y)² + c·r_x·r_y·‖x̂ + ŷ‖²``, floored at
    ``_boundary_divisor_floor²``. It was the library's own spelling from 2026-09-08 until 1.6.0, which
    switched to the closed form ``B_x·B_y + c‖x + y‖²`` (exact derivatives at operands of norm below
    ``MIN_NORM``); both are free of cancellation inside the ball and agree to rounding, so the
    replica stays as an independent reference. Before 2026-09-08 it was the literal difference
    floored at ``MIN_NORM``, which in float64 clamped legitimate near-boundary pairs eight orders of
    magnitude too early.
    """
    r_x = jnp.maximum(jnp.sqrt(jnp.dot(x_D, x_D)), poincare_impl.MIN_NORM)
    r_y = jnp.maximum(jnp.sqrt(jnp.dot(y_D, y_D)), poincare_impl.MIN_NORM)
    t = c * r_x * r_y
    w_D = x_D / r_x + y_D / r_y
    return jnp.maximum((1 - t) ** 2 + t * jnp.sum(w_D**2), _mobius_denominator_floor(x_D.dtype, c))


def _addition_reference(x_D: jnp.ndarray, y_D: jnp.ndarray, c: float) -> jnp.ndarray:
    """The pre-change ``_gyrovector_core._addition`` numerator, over the current denominator.

    ``num = A·x + B·y`` followed by the ``_proj`` boundary clamp on the ``(dim,)`` result —
    deliberately independent of the implementation under test. The denominator is the factored
    one (re-derived, not imported), so that what these tests compare is the *numerator* grouping,
    which is what they are about.
    """
    x2 = jnp.dot(x_D, x_D)
    y2 = jnp.dot(y_D, y_D)
    xy = jnp.dot(x_D, y_D)
    num_D = (1 + 2 * c * xy + c * y2) * x_D + (1 - c * x2) * y_D
    denom = _mobius_denominator_reference(x_D, y_D, c)
    return poincare_impl._proj(num_D / denom, c)


def _mobius_max_norm(dtype: jnp.dtype, c: float) -> float:
    """``_proj``'s ceiling ``(1 - eps**0.75)/√c``, recomputed from the documented formula rather than from the helper."""
    return (1.0 - float(jnp.finfo(dtype).eps) ** 0.75) / np.sqrt(c)


def _mobius_unit(rng: np.random.Generator, n: int) -> np.ndarray:
    v_ND = rng.normal(size=(n, _MOBIUS_DIM))
    return v_ND / np.linalg.norm(v_ND, axis=1, keepdims=True)


def _mobius_random_pairs(dtype: jnp.dtype, c: float, seed: int, n: int = 512):
    """Independent x, y uniform in radius on [0, ceiling] — the well-conditioned bulk."""
    rng = np.random.default_rng(seed)
    mx = _mobius_max_norm(dtype, c)
    x_ND = _mobius_unit(rng, n) * rng.uniform(0.0, mx, size=(n, 1))
    y_ND = _mobius_unit(rng, n) * rng.uniform(0.0, mx, size=(n, 1))
    return jnp.asarray(x_ND, dtype=dtype), jnp.asarray(y_ND, dtype=dtype)


def _mobius_boundary_pairs(dtype: jnp.dtype, c: float, seed: int, n: int = 512):
    """Both points on the ceiling and nearly parallel — every row of this grid gets clamped.

    For ``x = y = m·u`` the exact result has norm ``2m/(1 + c·m²)``, which for ``m`` at the
    ceiling ``(1 - eps**0.75)/√c`` evaluates to ``1/√c`` — above ``max_norm``. Tilting ``y`` away
    from ``x`` by up to 0.05 rad keeps the rows on the clamped side while varying the direction.
    """
    rng = np.random.default_rng(seed)
    mx = _mobius_max_norm(dtype, c)
    u_ND = _mobius_unit(rng, n)
    w_ND = _mobius_unit(rng, n)
    tilt_N1 = np.linspace(0.0, 0.05, n)[:, None]
    v_ND = u_ND + tilt_N1 * (w_ND - np.sum(w_ND * u_ND, axis=1, keepdims=True) * u_ND)
    v_ND /= np.linalg.norm(v_ND, axis=1, keepdims=True)
    return jnp.asarray(u_ND * mx, dtype=dtype), jnp.asarray(v_ND * mx, dtype=dtype)


def _mobius_antipodal_pairs(dtype: jnp.dtype, c: float, eps_val: float, ratio: float, kind: str, seed: int, n: int = 256):
    """``x`` at ``1 - c‖x‖² = eps_val``, ``y = -x + n`` with ``‖n‖ = ratio·eps_val/√c``.

    ``kind`` picks the direction of ``n``: random, orthogonal to ``x``, or collinear with ``±x``
    (collinear is the worst case for this numerator grouping — it is the only configuration in
    which its two terms can cancel). A ``y`` that lands outside the ceiling is projected back onto
    it; a point outside the ball is not a legal input to ``⊕``.
    """
    rng = np.random.default_rng(seed)
    mx = _mobius_max_norm(dtype, c)
    xhat_ND = _mobius_unit(rng, n)
    x_ND = xhat_ND * np.sqrt((1.0 - eps_val) / c)
    if kind == "rand":
        nhat_ND = _mobius_unit(rng, n)
    elif kind == "orth":
        g_ND = _mobius_unit(rng, n)
        g_ND = g_ND - np.sum(g_ND * xhat_ND, axis=1, keepdims=True) * xhat_ND
        nhat_ND = g_ND / np.linalg.norm(g_ND, axis=1, keepdims=True)
    else:
        nhat_ND = rng.choice([-1.0, 1.0], size=(n, 1)) * xhat_ND
    y_ND = -x_ND + nhat_ND * (ratio * eps_val / np.sqrt(c))
    ynorm_N1 = np.linalg.norm(y_ND, axis=1, keepdims=True)
    y_ND = np.where(ynorm_N1 > mx, y_ND * (mx / np.maximum(ynorm_N1, 1e-300)), y_ND)
    return jnp.asarray(x_ND, dtype=dtype), jnp.asarray(y_ND, dtype=dtype)


def _mobius_eps_grid(dtype: jnp.dtype, c: float) -> tuple[float, ...]:
    """``ε`` values down to the smallest the ceiling admits: ``1 - c·max_norm² = 2·eps**0.75 - eps**1.5``."""
    e_mach = float(jnp.finfo(dtype).eps)
    margin = 2.0 * e_mach**0.75 - e_mach**1.5
    return (1e-2, 1e-3, 1e-4, float(margin))


def _mobius_ref_f64(x_ND: jnp.ndarray, y_ND: jnp.ndarray, c: float, max_norm: float) -> np.ndarray:
    """float64 reference, clamped at the ceiling of the dtype under test.

    The denominator is the factored form with the ``_boundary_divisor_floor²`` floor of the dtype
    under test — this replica moved with the code on 2026-09-08. Keeping ``MIN_NORM`` here would
    have made the reference itself wrong by up to eight orders of magnitude on the float64 rows of
    the ``eps`` grid, where the true denominator is 1.3e-23.
    """
    x = np.asarray(x_ND, dtype=np.float64)
    y = np.asarray(y_ND, dtype=np.float64)
    x2 = np.sum(x * x, axis=1, keepdims=True)
    y2 = np.sum(y * y, axis=1, keepdims=True)
    s = x + y
    s2 = np.sum(s * s, axis=1, keepdims=True)
    r_x = np.maximum(np.sqrt(x2), poincare_impl.MIN_NORM)
    r_y = np.maximum(np.sqrt(y2), poincare_impl.MIN_NORM)
    t = c * r_x * r_y
    w = x / r_x + y / r_y
    denom = np.maximum(
        (1.0 - t) ** 2 + t * np.sum(w * w, axis=1, keepdims=True),
        _mobius_denominator_floor(x_ND.dtype, c),
    )
    out = ((1.0 - c * x2) * s + (c * s2) * x) / denom
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(nrm > max_norm, out * (max_norm / np.maximum(nrm, 1e-300)), out)


_mobius_add_batch = jax.vmap(poincare_impl._addition, in_axes=(0, 0, None))
_mobius_ref_batch = jax.vmap(_addition_reference, in_axes=(0, 0, None))


@pytest.mark.parametrize("c", _MOBIUS_CS)
def test_poincare_mobius_add_matches_the_projected_reference(dtype: jnp.dtype, c: float) -> None:
    """The regrouped numerator + scalar clamp reproduces ``_proj(A·x + B·y)`` to a few ulps.

    Two grids: independent random pairs (no row clamped) and pairs on the ceiling (every row
    clamped — the second grid is the point of the test, since a rewrite that stopped clamping
    would otherwise pass trivially). Differences are measured against ``max_norm`` rather than
    against ‖out‖ because whole input families here have an exact answer of 0.

    Worst measured move on these grids, jax 0.9.1 CPU: 3.4e-7 (float32) / 6.2e-16 (float64) of
    the ball radius, i.e. ~3 ulps; the bounds below are 12x and 16x that.
    """
    bound = 4e-6 if dtype == jnp.float32 else 1e-14
    max_norm = _mobius_max_norm(dtype, c)
    clamped_rows = 0
    for grid in (_mobius_random_pairs, _mobius_boundary_pairs):
        x_ND, y_ND = grid(dtype, c, seed=4242)
        new_ND = np.asarray(_mobius_add_batch(x_ND, y_ND, c), dtype=np.float64)
        old_ND = np.asarray(_mobius_ref_batch(x_ND, y_ND, c), dtype=np.float64)
        moved = np.linalg.norm(new_ND - old_ND, axis=1) / max_norm
        assert moved.max() <= bound, f"c={c}: max move {moved.max():.3e} of the ball radius"
        clamped_rows += int(np.sum(np.linalg.norm(old_ND, axis=1) >= max_norm * (1.0 - 1e-6)))

    assert clamped_rows > 0, "no row reached the boundary — the clamp was never exercised"


@pytest.mark.parametrize("c", _MOBIUS_CS)
def test_poincare_mobius_add_stays_inside_the_projection_boundary(dtype: jnp.dtype, c: float) -> None:
    """Every row satisfies ``‖x ⊕ y‖ ≤ max_norm``, the postcondition ``_proj`` used to provide.

    This is the assertion the change could plausibly break: the clamp is now decided on an
    analytic norm and applied to ``num/denom`` as it was really computed, so the two have to agree
    for the bound to hold. The adversarial near-boundary antipodal grid is included precisely
    because that is where an analytic norm can drift away from its own vector.

    The ``16·eps`` slack covers the rounding of ``sqrt``, the division by ``denom`` and the final
    scaling; measured worst overshoot is 10 ulps of ``max_norm`` over 1.35M rows per dtype. Even
    at 16 ulps the result stays strictly inside the true radius ``1/√c``, since the ceiling sits
    ``eps**0.75`` below it — a margin of ``eps**-0.25`` = 54 ulps (float32) / 26000 (float64).
    """
    max_norm = _mobius_max_norm(dtype, c)
    bound = max_norm * (1.0 + 16.0 * float(jnp.finfo(dtype).eps))

    grids = [_mobius_random_pairs(dtype, c, seed=4242), _mobius_boundary_pairs(dtype, c, seed=4242)]
    for eps_val in _mobius_eps_grid(dtype, c):
        for ratio in _MOBIUS_ETA_RATIOS:
            for kind in ("rand", "orth", "collin"):
                grids.append(_mobius_antipodal_pairs(dtype, c, eps_val, ratio, kind, seed=99))

    for x_ND, y_ND in grids:
        out_ND = np.asarray(_mobius_add_batch(x_ND, y_ND, c), dtype=np.float64)
        assert np.all(np.isfinite(out_ND))
        norms = np.linalg.norm(out_ND, axis=1)
        assert norms.max() <= bound, f"c={c}: {norms.max():.17g} > {bound:.17g}"


@pytest.mark.parametrize("c", _MOBIUS_CS)
def test_poincare_mobius_add_is_more_accurate_near_the_boundary(dtype: jnp.dtype, c: float) -> None:
    """Against a float64 reference the new grouping is strictly better than the old one.

    One absolute tolerance would say little across this grid: in float32 the new form's own error
    runs from 5.5e-5 of the ball radius at ``ε = 1e-2`` to 1.9e-2 at the ceiling margin. The old
    form runs out of bits much sooner, because ``A`` and ``B`` are ``O(ε)`` differences of ``O(1)``
    terms: at ``ε = 1e-4`` in float32 it is off by 1.9 ball radii, where ``B·(x+y) + c‖x+y‖²·x``
    is off by 3.3e-3-4.8e-3. At the ceiling margin in float64 the old numerator is still pure
    rounding noise (1.99 radii) while the new form resolves it to 6.6e-5-1.8e-4, a factor of
    1e4-3e4.

    The ``‖n‖/(εR) ∈ [0.9, 1.1]`` rows are excluded from this comparison only: that is where the
    exact result crosses the ball ceiling, so one form may clamp and the other not, and the
    difference then says nothing about accuracy. They stay in the finiteness and ball assertions.
    Measured ratio new/old on this grid: 0.000-0.009, with the replicas' denominator floored at
    ``_mobius_boundary_floor²`` or at the current ``(_mobius_boundary_floor/2)²`` alike.
    """
    max_norm = _mobius_max_norm(dtype, c)
    for eps_val in _mobius_eps_grid(dtype, c):
        worst_new, worst_old = 0.0, 0.0
        for ratio in _MOBIUS_ETA_RATIOS:
            if ratio in _MOBIUS_ILL_CONDITIONED:
                continue
            for kind in ("rand", "orth", "collin"):
                x_ND, y_ND = _mobius_antipodal_pairs(dtype, c, eps_val, ratio, kind, seed=99)
                ref_ND = _mobius_ref_f64(x_ND, y_ND, c, max_norm)
                new_ND = np.asarray(_mobius_add_batch(x_ND, y_ND, c), dtype=np.float64)
                old_ND = np.asarray(_mobius_ref_batch(x_ND, y_ND, c), dtype=np.float64)
                worst_new = max(worst_new, float(np.max(np.linalg.norm(new_ND - ref_ND, axis=1))) / max_norm)
                worst_old = max(worst_old, float(np.max(np.linalg.norm(old_ND - ref_ND, axis=1))) / max_norm)
        assert worst_new <= 0.75 * worst_old + 1e-15, f"c={c}, eps={eps_val:.2e}: new {worst_new:.3e} vs old {worst_old:.3e}"

    # Absolute bounds where the input is still well enough conditioned for one to mean something.
    # Worst measured error on this grid over c in (0.3, 1, 2.5), jax 0.9.1 CPU: 6.9e-5 (float32,
    # eps=1e-2) and 2.0e-11 (float64, eps=1e-4) of the ball radius; the bounds below are 14x and 15x that.
    abs_bound, abs_eps = (1e-3, 1e-2) if dtype == jnp.float32 else (3e-10, 1e-4)
    worst = 0.0
    for ratio in _MOBIUS_ETA_RATIOS:
        if ratio in _MOBIUS_ILL_CONDITIONED:
            continue
        for kind in ("rand", "orth", "collin"):
            x_ND, y_ND = _mobius_antipodal_pairs(dtype, c, abs_eps, ratio, kind, seed=99)
            ref_ND = _mobius_ref_f64(x_ND, y_ND, c, max_norm)
            new_ND = np.asarray(_mobius_add_batch(x_ND, y_ND, c), dtype=np.float64)
            worst = max(worst, float(np.max(np.linalg.norm(new_ND - ref_ND, axis=1))) / max_norm)
    assert worst <= abs_bound, f"c={c}: {worst:.3e} > {abs_bound:.3e}"


@pytest.mark.parametrize("c", _MOBIUS_CS)
def test_poincare_mobius_add_gradients_survive_the_analytic_norm(dtype: jnp.dtype, c: float) -> None:
    """``x ⊕ (-x)`` is exactly 0 and no configuration produces a NaN gradient.

    ``‖num‖²`` is now built from an explicit sum of three terms, so ``sqrt`` sees an exact 0
    whenever ``y = -x`` — and ``sqrt`` has an infinite derivative there. That root only feeds the
    clamp test, and the clamp branch takes its own root behind a double ``where``, so the infinite
    derivative reaches no gradient. The gradient of ``logmap`` is checked too, since
    it feeds ``(-x) ⊕ y`` with nearby near-boundary points, and so is ``gyro_difference(x, x) = (-x) ⊕ x``
    with its norm taken as a distance (``dist_0``), the composition the removed Möbius ``dist`` slot
    computed: a plain ``sqrt`` in place of ``dist_0``'s ``safe_sqrt`` makes that case NaN. Both
    ``gyro_difference`` cases also run on points on the ball's ceiling.

    The old form did *not* give an exact zero here — ``A`` and ``B`` are rounded independently, so
    ``A·x + B·y`` left a residue of up to 1.3e-3 of the ball radius in float32.
    """
    x_ND, _ = _mobius_random_pairs(dtype, c, seed=7)
    x_ceiling_ND, _ = _mobius_boundary_pairs(dtype, c, seed=7)
    zero_D = jnp.zeros((_MOBIUS_DIM,), dtype=dtype)
    ball = hj.manifolds.Poincare(dtype=dtype)
    gyro_difference_N = jax.vmap(ball.gyro_difference, in_axes=(0, 0, None))
    dist_0_N = jax.vmap(ball.dist_0, in_axes=(0, None))

    assert float(jnp.max(jnp.abs(_mobius_add_batch(x_ND, -x_ND, c)))) == 0.0
    assert float(jnp.max(jnp.abs(gyro_difference_N(x_ceiling_ND, x_ceiling_ND, c)))) == 0.0

    for name, fn in (
        ("antipode", lambda a: jnp.sum(_mobius_add_batch(a, -a, c))),
        ("coincident", lambda a: jnp.sum(_mobius_add_batch(a, a, c))),
        ("logmap", lambda a: jnp.sum(jax.vmap(poincare_impl._logmap, in_axes=(0, 0, None))(a, a, c))),
        ("gyro_difference", lambda a: jnp.sum(gyro_difference_N(a, a, c))),
        ("gyro_difference_norm", lambda a: jnp.sum(dist_0_N(gyro_difference_N(a, a, c), c))),
    ):
        assert jnp.all(jnp.isfinite(jax.grad(fn)(x_ND))), f"NaN grad: {name}, c={c}, {dtype}"
        if name.startswith("gyro_difference"):
            assert jnp.all(jnp.isfinite(jax.grad(fn)(x_ceiling_ND))), f"NaN grad on the ceiling: {name}, c={c}"

    # The origin: x = y = 0 makes every reduction, and therefore `terms`, exactly 0.
    assert jnp.all(jnp.isfinite(jax.grad(lambda a: jnp.sum(poincare_impl._addition(a, -a, c)))(zero_D)))
    assert jnp.all(jnp.isfinite(jax.grad(lambda a: jnp.sum(poincare_impl._addition(a, zero_D, c)))(zero_D)))


@pytest.mark.parametrize("c", _MOBIUS_CS)
def test_poincare_mobius_add_leaves_unclamped_rows_untouched(dtype: jnp.dtype, c: float) -> None:
    """A row that is not clamped comes back as exactly ``num / denom`` — the scale factor is 1.0.

    ``scale`` multiplies the whole result, so if the unclamped branch were ``max_norm/norm`` with
    ``norm`` a hair below ``max_norm`` instead of a literal 1.0, every row in the library would
    pick up a silent relative shift. Multiplying by an exact 1.0 is exact, so the assertion is
    bit-equality against the documented numerator.

    CPU only: on GPU the five reductions are free to associate differently between this test's
    expression and the compiled library kernel, and a 1-ulp difference there is not a defect.
    """
    if jax.default_backend() != "cpu":
        pytest.skip("bit-equality across two separately compiled reduction trees is CPU-only")

    def unclamped(x_D, y_D):
        """``B·(x+y) + c‖x+y‖²·x`` over ``denom`` — the documented numerator, no clamp.

        The denominator comes from ``_mobius_denominator`` rather than being re-derived: what this
        test pins is that ``scale`` is a literal 1.0, and bit-equality only says that if the two
        sides divide by the same bits. Re-deriving it here (as this replica did before 2026-09-08)
        would pin the *spelling* of the denominator instead, which is what changed.
        """
        x2 = jnp.dot(x_D, x_D)
        s_D = x_D + y_D
        s2 = jnp.dot(s_D, s_D)
        num_D = (1 - c * x2) * s_D + (c * s2) * x_D
        return num_D / _gyrovector_core._mobius_denominator(x_D, y_D, c, sign=1)

    max_norm = _mobius_max_norm(dtype, c)
    x_ND, y_ND = _mobius_random_pairs(dtype, c, seed=4242)
    out_ND = _mobius_add_batch(x_ND, y_ND, c)
    raw_ND = jax.vmap(unclamped)(x_ND, y_ND)

    keep = np.linalg.norm(np.asarray(raw_ND, dtype=np.float64), axis=1) < max_norm * (1.0 - 1e-4)
    assert int(np.sum(keep)) > 0, "no unclamped rows on this grid"
    assert jnp.array_equal(out_ND[keep], raw_ND[keep])


# ---------------------------------------------------------------------------
# The factored Möbius denominator at large geodesic radius (7ce51f9)
#
# ``1 - 2c⟨x,y⟩ + c²‖x‖²‖y‖²`` is O(ε²) for a near-boundary pair — written literally it is a
# difference of O(1) terms, so float32 has no bits left for it past geodesic radius ~8 and
# float64 past ~18. It is now ``(1 - c·r_x·r_y)² + c·r_x·r_y·‖x̂ - ŷ‖²``, in which the
# subtraction happens before the square and every remaining term is non-negative.
# ---------------------------------------------------------------------------

_RADIAL_PAIR_GAP = 0.1
"""Geodesic separation of the two points, in nats. The quantity all three assertions read."""


def _radial_ball_pair(d0: float, c: float, dim: int, dtype: jnp.dtype) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Two ball points on one ray, at geodesic radius ``d0`` and ``d0 + 0.1`` from the origin.

    ``dim`` is chosen so ``1/sqrt(dim)`` is a power of two, which makes the shared direction
    exactly representable and the two points exactly collinear in the dtype under test. Scaling
    one vector twice does not do that — each product is rounded independently, and at radius 10
    the resulting one-ulp angle is worth more than the separation being measured (the same
    failure ``tests/test_manifold_oracles.py::_hyperboloid_basis`` documents).
    """
    sqrt_c = np.sqrt(c)
    direction_D = np.ones(dim) / np.sqrt(dim)
    radii = [np.tanh(sqrt_c * d / 2.0) / sqrt_c for d in (d0, d0 + _RADIAL_PAIR_GAP)]
    return tuple(jnp.asarray((r * direction_D).astype(np.dtype(dtype).name)) for r in radii)  # type: ignore[return-value]


def _mobius_longdouble_reference(x_D: jnp.ndarray, y_D: jnp.ndarray, c: float) -> tuple[float, np.ndarray]:
    """``((-x) ⊕ y, d(x, y))`` from the STORED coordinates, in numpy longdouble.

    The factored denominator and ``d = 2·atanh(√c‖(-x) ⊕ y‖)/√c``, evaluated at eps 1.1e-19 —
    three decimal digits below float64, so it resolves the ``1 - c·r_x·r_y ≈ 8e-9`` of the
    float64 row with 11 digits to spare.
    """
    ld = np.longdouble
    x = -np.asarray(np.asarray(x_D, dtype=np.float64), dtype=ld)
    y = np.asarray(np.asarray(y_D, dtype=np.float64), dtype=ld)
    c_ld, sqrt_c = ld(c), np.sqrt(ld(c))
    x_sqnorm = np.dot(x, x)
    r_x, r_y = np.sqrt(x_sqnorm), np.sqrt(np.dot(y, y))
    t = c_ld * r_x * r_y
    w_D = x / r_x + y / r_y
    denom = (ld(1.0) - t) ** 2 + t * np.dot(w_D, w_D)
    s_D = x + y
    mobius_D = ((ld(1.0) - c_ld * x_sqnorm) * s_D + (c_ld * np.dot(s_D, s_D)) * x) / denom
    dist = ld(2.0) * np.arctanh(sqrt_c * np.sqrt(np.dot(mobius_D, mobius_D))) / sqrt_c
    return float(dist), mobius_D


@pytest.mark.parametrize(("dtype", "d0"), [(jnp.float32, 10.0), (jnp.float64, 20.0)], ids=["f32-d10", "f64-d20"])
def test_poincare_radial_pair_at_large_radius_matches_the_longdouble_reference(dtype: jnp.dtype, d0: float) -> None:
    """``dist``, ``‖logmap‖_x`` and ``(-x) ⊕ y`` within 1e-3 of longdouble for a 0.1-nat pair.

    All three route through the same Möbius denominator, and its literal spelling is the whole
    difference: measured absolute error in ``dist`` is 4.3e-6 (float32 at d = 10) and 2.0e-10
    (float64 at d = 20) here, against 2.9e-2 and 7.5e-2 for ``1 - 2c⟨x,y⟩ + c²‖x‖²‖y‖²`` — the
    old value is 29 % and 75 % wrong on a distance of 0.1, finite and plausible throughout.

    Measured against the 1e-3 bound: ``dist`` 4.3e-6 / 2.0e-10, ``‖logmap‖_x`` 3.9e-6 / 1.8e-10,
    and ``(-x) ⊕ y`` 1.9e-5 / 8.8e-10 relative to its own norm — a factor 50 to 5e6 of margin.
    The reference reads the *stored* coordinates, so what is measured is the arithmetic and not
    the rounding of the input radii.
    """
    manifold = hj.manifolds.Poincare(dtype=dtype)
    c = 1.0
    x_D, y_D = _radial_ball_pair(d0, c, 4, dtype)
    dist_ref, mobius_ref_D = _mobius_longdouble_reference(x_D, y_D, c)
    mobius_norm = float(np.sqrt(np.dot(mobius_ref_D, mobius_ref_D)))

    assert abs(float(manifold.dist(x_D, y_D, c)) - dist_ref) <= 1e-3
    tangent_D = manifold.logmap(y_D, x_D, c)
    assert abs(float(manifold.tangent_norm(tangent_D, x_D, c)) - dist_ref) <= 1e-3
    mobius_D = np.asarray(manifold.addition(-x_D, y_D, c), dtype=np.float64)
    assert np.max(np.abs(mobius_D - np.asarray(mobius_ref_D, dtype=np.float64))) <= 1e-3 * mobius_norm


# ---------------------------------------------------------------------------
# Poincaré pairwise ops near the boundary: float32 against float64 of the SAME float32 inputs
#
# Each case is built in float64 and rounded to float32, and the reference evaluates the rounded
# coordinates in float64, so only the float32 arithmetic is measured. What no spelling can beat is
# the chart's own floor: float32 resolves ``B_x = 1 - c‖x‖²`` (``sech²(a/2)`` at scaled radius
# ``a = √c·d(o, x)``) only to ``eps/B_x`` relative — 1.2e-5 at a = 6, 9e-5 at a = 8, 2.4e-4 at
# a = 9, 6.6e-4 at a = 10. Probe: ``logs/2026-09-29_cancellation-free/1a/``.
# ---------------------------------------------------------------------------


def _poincare_short_step_pairs(a: float, c: float, n: int, seed: int) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
    """``n`` float32 pairs: ``x`` at scaled radius ``a``, ``y`` a 0.05-nat step from ``x``, random directions."""
    rng = np.random.default_rng(seed)
    manifold64 = hj.manifolds.Poincare(dtype=jnp.float64)
    pairs = []
    for _ in range(n):
        e_D = rng.normal(size=8)
        x_D = np.tanh(a / 2.0) / np.sqrt(c) * e_D / np.linalg.norm(e_D)
        w_D = rng.normal(size=8)
        # Euclidean length 0.05/λ_x, i.e. Riemannian length 0.05.
        v_D = 0.05 * (1.0 - c * float(x_D @ x_D)) / 2.0 * w_D / np.linalg.norm(w_D)
        y_D = np.asarray(manifold64.expmap(jnp.asarray(v_D), jnp.asarray(x_D), c))
        pairs.append((jnp.asarray(x_D.astype(np.float32)), jnp.asarray(y_D.astype(np.float32))))
    return pairs


# Max over the 8 pairs, measured: see the test docstring.
_PTRANSP_SHORT_STEP_RTOL = {6.0: 2e-4, 8.0: 1e-3, 10.0: 1e-2}


@pytest.mark.parametrize("a", [6.0, 8.0, 10.0])
def test_poincare_ptransp_along_a_short_step_near_the_boundary_is_float32_accurate(a: float) -> None:
    """``ptransp`` along a 0.05-nat step at scaled radius ``a``: float32 within ``rtol`` of float64.

    ``ptransp(v, x, y) = gyr[y, -x]v · λ_x/λ_y``. For two nearby points near the boundary the
    gyration numerator ``A·y - B·x`` is a difference of O(1) terms that cancels to O(B_x), while the
    Möbius denominator is O(B_x²), so the float32 rounding of the O(1) terms came back amplified by
    ``eps/B_x²``. Grouped in ``s = y - x`` every term is O(B_x) on its own and what is left is the
    ``eps/B_x`` floor above. Measured relative error, max over the 8 pairs, before → after:
    3.2e-3 → 1.1e-5 (a = 6), 1.1e-1 → 7.8e-5 (a = 8), 4.7 → 4.0e-4 (a = 10).
    """
    manifold32, manifold64 = hj.manifolds.Poincare(dtype=jnp.float32), hj.manifolds.Poincare(dtype=jnp.float64)
    c = 1.0
    rng = np.random.default_rng(7)
    for x_D, y_D in _poincare_short_step_pairs(a, c, 8, seed=int(a)):
        v_D = jnp.asarray(rng.normal(size=8).astype(np.float32))
        got_D = np.asarray(manifold32.ptransp(v_D, x_D, y_D, c), dtype=np.float64)
        v64_D, x64_D, y64_D = (jnp.asarray(np.asarray(t, dtype=np.float64)) for t in (v_D, x_D, y_D))
        ref_D = np.asarray(manifold64.ptransp(v64_D, x64_D, y64_D, c))
        assert np.linalg.norm(got_D - ref_D) <= _PTRANSP_SHORT_STEP_RTOL[a] * np.linalg.norm(ref_D)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_poincare_ptransp_to_the_same_point_is_exactly_the_identity(dtype: jnp.dtype) -> None:
    """``ptransp(v, x, x) == v`` bit-for-bit, at scaled radius 8.

    The gyration numerator is grouped in ``s = y + (-x)``, which is an exact 0 here, so the
    correction to ``v`` is an exact 0 and ``λ_x/λ_x`` an exact 1. The ungrouped ``A·y - B·x``
    returned ``v`` off by up to 7.9e-2 (float32) / 1.0e-10 (float64) relative on these four
    directions.
    """
    manifold = hj.manifolds.Poincare(dtype=dtype)
    np_dtype = np.dtype(jnp.dtype(dtype).name)
    rng = np.random.default_rng(3)
    for _ in range(4):
        e_D = rng.normal(size=8)
        x_D = jnp.asarray((np.tanh(4.0) * e_D / np.linalg.norm(e_D)).astype(np_dtype))
        v_D = jnp.asarray(rng.normal(size=8).astype(np_dtype))
        assert jnp.array_equal(manifold.ptransp(v_D, x_D, x_D, 1.0), v_D)


def test_poincare_ptransp_jacobians_at_coincidence_match_central_differences() -> None:
    """``∂ ptransp(v, x, y)/∂y`` and ``∂/∂x`` at ``y = x`` against float64 central differences.

    The grouped numerator vanishes at ``y = x`` through the factor ``s = y - x``; the derivative
    must still see the product rule through ``s`` (a guard that zeroed ``s``'s cotangent would keep
    the value and lose this Jacobian). Radius 3 and the origin, ``c = 0.7``.
    """
    manifold = hj.manifolds.Poincare(dtype=jnp.float64)
    c = 0.7
    v = jnp.asarray(np.linspace(-1.0, 1.5, 8))
    for x_D in (np.tanh(1.5) / np.sqrt(c) * np.ones(8) / np.sqrt(8.0), np.zeros(8)):
        x = jnp.asarray(x_D)
        jac_y = np.asarray(jax.jacfwd(lambda q, p=x: manifold.ptransp(v, p, q, c))(x))
        jac_x = np.asarray(jax.jacrev(lambda p, q=x: manifold.ptransp(v, p, q, c))(x))
        fd_y = _central_difference_jacobian(lambda q, p=x: manifold.ptransp(v, p, q, c), x_D, 1e-6)
        fd_x = _central_difference_jacobian(lambda p, q=x: manifold.ptransp(v, p, q, c), x_D, 1e-6)
        assert np.max(np.abs(jac_y - fd_y)) <= 1e-7 * max(1.0, np.max(np.abs(fd_y)))
        assert np.max(np.abs(jac_x - fd_x)) <= 1e-7 * max(1.0, np.max(np.abs(fd_x)))


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("a", [7.2, 9.0])
def test_poincare_dist_of_a_far_pair_is_float32_accurate(c: float, a: float) -> None:
    """Default-slot ``dist`` and its gradient for ``x = r·e``, ``y = -x``, each at scaled radius ``a``.

    ``√c·d = 2a`` is 14.4 and 18, both well inside the float32 chart. The oracle is the exact
    distance of the stored coordinates, ``4·atanh(√c‖x‖)/√c``, and its gradient ``λ_x·x̂``, in
    float64. The ``2·atanh(u)/√c`` spelling (``u = √c‖x - y‖/√D₋``) saturated at the ``atanh``
    domain clip: 14.333 with an exactly-zero gradient at c = 1 for both radii. The
    ``2·asinh(√c‖x - y‖/√(B_x·B_y))/√c`` spelling of the same function has no clip to reach.
    Measured relative error before → after, a = 7.2 / 9: value 4.7e-3 / 0.20 → 3.9e-6 / 2.5e-6
    and gradient 1 / 1 → 2.8e-5 / 2.3e-5 at c = 1; value 8.0e-3 / 0.20 → 9.3e-6 / 1.0e-5 and
    gradient 6.5e-2 / 1 → 6.7e-5 / 9.0e-5 at c = 0.3.
    """
    manifold = hj.manifolds.Poincare(dtype=jnp.float32)
    e_D = np.ones(8) / np.sqrt(8.0)
    x_D = jnp.asarray((np.tanh(a / 2.0) / np.sqrt(c) * e_D).astype(np.float32))
    y_D = -x_D
    x64_D = np.asarray(x_D, dtype=np.float64)
    r = float(np.linalg.norm(x64_D))
    dist_ref = 4.0 * np.arctanh(np.sqrt(c) * r) / np.sqrt(c)
    grad_ref_D = 2.0 / (1.0 - c * r * r) * x64_D / r

    assert abs(float(manifold.dist(x_D, y_D, c)) - dist_ref) <= 1e-4 * dist_ref
    grad_D = np.asarray(jax.grad(lambda p: manifold.dist(p, y_D, c))(x_D), dtype=np.float64)
    assert np.linalg.norm(grad_D - grad_ref_D) <= 1e-3 * np.linalg.norm(grad_ref_D)


def test_poincare_dist_gradient_matches_central_differences_at_the_origin_and_at_coincidence() -> None:
    """Default-slot ``∂d(x, y)/∂x`` against float64 central differences at the special points.

    At ``x = y`` the derivative does not exist (``d`` is a cone there); the library's convention
    is the direction-free 0 that ``safe_sqrt`` supplies, which is also what a central difference
    returns, to O(h). At the origin ``d`` is smooth and the gradient is the full ``λ``-scaled one.
    """
    manifold = hj.manifolds.Poincare(dtype=jnp.float64)
    c = 0.7
    ray_D = np.linspace(1.0, 2.0, 8) / np.linalg.norm(np.linspace(1.0, 2.0, 8))
    cases = [
        (np.tanh(1.5) / np.sqrt(c) * ray_D, np.tanh(1.5) / np.sqrt(c) * ray_D),  # coincident
        (np.zeros(8), 0.3 * ray_D),  # x at the origin
        (0.3 * ray_D, np.zeros(8)),  # y at the origin
        (np.zeros(8), np.zeros(8)),  # both
    ]
    for x_D, y_D in cases:
        y = jnp.asarray(y_D)
        f = lambda p, q=y: manifold.dist(p, q, c)  # noqa: E731
        g_D = np.asarray(jax.grad(f)(jnp.asarray(x_D)))
        fd_D = _central_difference_jacobian(f, x_D, 1e-8)[0]
        assert np.all(np.isfinite(g_D))
        assert np.max(np.abs(g_D - fd_D)) <= 1e-5 * max(1.0, np.max(np.abs(fd_D)))


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize(("a", "angle"), [(7.2, np.pi), (9.0, np.pi), (9.0, np.pi / 2)], ids=["opp-7.2", "opp-9", "perp-9"])
def test_poincare_logmap_of_a_far_pair_is_float32_accurate(c: float, a: float, angle: float) -> None:
    """``logmap_x(y)`` for two points at scaled radius ``a``, ``angle`` apart: float32 vs float64.

    The magnitude ``atanh(√c‖(-x) ⊕ y‖)`` hit the float32 ``atanh`` domain clip for far pairs:
    the norm came back up to 0.20 relative too short. It is now ``asinh`` of the same quantity.
    The direction still comes from ``(-x) ⊕ y`` and was and stays exact to rounding; that vector's
    boundary clamp shortens the result by a relative 2.5e-6 to 6.4e-6 at these pairs, below the
    ``eps/B_x`` floor. Measured norm error before → after (opp-7.2 / opp-9 / perp-9): 4.7e-3 /
    0.20 / 0.17 → 2.9e-5 / 2.6e-5 / 2.6e-5 at c = 1, and → 6.3e-5 / 1.1e-4 / 1.1e-4 at c = 0.3.
    """
    manifold32, manifold64 = hj.manifolds.Poincare(dtype=jnp.float32), hj.manifolds.Poincare(dtype=jnp.float64)
    e1_D = np.ones(8) / np.sqrt(8.0)
    e2_D = np.zeros(8)
    e2_D[:2] = [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)]  # orthogonal to e1
    radius = np.tanh(a / 2.0) / np.sqrt(c)
    x_D = jnp.asarray((radius * e1_D).astype(np.float32))
    y_D = jnp.asarray((radius * (np.cos(angle) * e1_D + np.sin(angle) * e2_D)).astype(np.float32))

    got_D = np.asarray(manifold32.logmap(y_D, x_D, c), dtype=np.float64)
    ref_D = np.asarray(
        manifold64.logmap(jnp.asarray(np.asarray(y_D, np.float64)), jnp.asarray(np.asarray(x_D, np.float64)), c)
    )
    got_norm, ref_norm = float(np.linalg.norm(got_D)), float(np.linalg.norm(ref_D))
    assert abs(got_norm - ref_norm) <= 1e-3 * ref_norm
    assert 1.0 - float(got_D @ ref_D) / (got_norm * ref_norm) <= 1e-6


def test_poincare_logmap_jacobian_matches_central_differences_at_and_near_coincidence() -> None:
    """``∂ logmap_x(y)/∂y`` against float64 central differences, and ``= I`` at ``y = x``.

    ``log_x ∘ exp_x = id`` and ``d exp_x|_0 = I``, so the Jacobian at ``y = x`` is the identity.
    The magnitude is a ratio ``f(t)/t`` of the floored ``t = √c‖(-x) ⊕ y‖``: a spelling whose
    numerator is not floored like its denominator keeps the right value there (0) and returns a
    zero Jacobian. Checked at ``y = x`` (scaled radius 3 and 8, the origin) and at
    ``‖y - x‖ = 1e-7``, in forward and reverse mode.
    """
    manifold = hj.manifolds.Poincare(dtype=jnp.float64)
    ray_D = np.linspace(1.0, 2.0, 8) / np.linalg.norm(np.linspace(1.0, 2.0, 8))
    offset_D = np.linspace(2.0, -1.0, 8) / np.linalg.norm(np.linspace(2.0, -1.0, 8))
    for c, a, sep in [(1.0, 3.0, 0.0), (1.0, 8.0, 0.0), (0.3, 0.0, 0.0), (1.0, 3.0, 1e-7), (0.3, 0.0, 1e-7)]:
        x_D = np.tanh(a / 2.0) / np.sqrt(c) * ray_D
        y_D = x_D + sep * offset_D
        x = jnp.asarray(x_D)
        f = lambda q, p=x, cc=c: manifold.logmap(q, p, cc)  # noqa: E731
        fd = _central_difference_jacobian(f, y_D, 1e-8 if sep else 1e-7)
        for jac in (jax.jacfwd(f)(jnp.asarray(y_D)), jax.jacrev(f)(jnp.asarray(y_D))):
            assert np.max(np.abs(np.asarray(jac) - fd)) <= 1e-6, f"c={c} a={a} sep={sep}"
            if sep == 0.0:
                assert np.max(np.abs(np.asarray(jac) - np.eye(8))) <= 1e-10, f"c={c} a={a}"


def _poincare_capped_points(manifold, c: float, n: int, seed: int) -> dict[str, jnp.ndarray]:
    """``n`` points on the ball's cap from each capping producer: ``proj``, ``expmap_0``, ``addition``."""
    dtype = manifold.dtype
    key_u, key_r, key_w = jax.random.split(jax.random.PRNGKey(seed), 3)
    u_ND = jax.random.normal(key_u, (n, 5), dtype=dtype)
    u_ND = u_ND / jnp.linalg.norm(u_ND, axis=-1, keepdims=True)
    # Radii from 1/√c (exactly, where 1 + e^-30 rounds to 1) to 3.7/√c, all past the cap.
    r_N1 = (1.0 + jnp.exp(jax.random.uniform(key_r, (n, 1), dtype=dtype, minval=-30.0, maxval=1.0))) / np.sqrt(c)
    near_ND = u_ND + 0.3 * jax.random.normal(key_w, (n, 5), dtype=dtype)
    near_ND = near_ND / jnp.linalg.norm(near_ND, axis=-1, keepdims=True)
    proj = jax.vmap(manifold.proj, in_axes=(0, None))
    return {
        "proj": proj(u_ND * r_N1, c),
        # √c‖v‖ from 20 to 40: tanh is 1 in both dtypes, so the scalar cap binds.
        "expmap_0": jax.vmap(manifold.expmap_0, in_axes=(0, None))(u_ND * (10.0 + 10.0 * r_N1), c),
        # Two capped points 0.3 rad apart add to a point past the cap, which the clamp pulls back.
        "addition": jax.vmap(manifold.addition, in_axes=(0, 0, None))(
            proj(2.0 * u_ND / np.sqrt(c), c), proj(2.0 * near_ND / np.sqrt(c), c), c
        ),
    }


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.3, 1.0])
def test_poincare_divisor_floor_sits_below_the_gap_of_every_capped_point(dtype: jnp.dtype, c: float) -> None:
    """The computed ``1 - c‖x‖²`` of a capped point never falls below ``_boundary_divisor_floor``.

    The gap is computed as the floored sites compute it: a HIGHEST dot, and the ``sum(x**2)`` of the
    batched conformal factor. It lands within a few eps of the analytic cap value
    ``_boundary_floor`` on either side, so a floor there binds for a share of the capped points
    (11-76 % across producers, dtypes and c) and zeroes their gradient. The half floor must stay
    slack for every one of them.
    """
    manifold = hj.manifolds.Poincare(dtype=dtype)
    eps = float(jnp.finfo(dtype).eps)
    probe_D = jnp.zeros(5, dtype=dtype)
    analytic_floor = float(_gyrovector_core._boundary_floor(probe_D, c))
    divisor_floor = float(_gyrovector_core._boundary_divisor_floor(probe_D, c))
    gaps = {
        "dot": jax.jit(jax.vmap(lambda p: 1.0 - c * jnp.dot(p, p, precision=MATMUL_PRECISION))),
        "sum": jax.jit(jax.vmap(lambda p: 1.0 - c * jnp.sum(p**2))),
    }
    below_analytic = 0
    for producer, x_ND in _poincare_capped_points(manifold, c, 2048, seed=5).items():
        for spelling, gap in gaps.items():
            gap_N = np.asarray(gap(x_ND), dtype=np.float64)
            assert np.all(np.abs(gap_N - analytic_floor) <= 16 * eps), f"{producer}/{spelling}: not on the cap"
            assert np.all(gap_N >= divisor_floor), f"{producer}/{spelling}: min {np.min(gap_N)} < {divisor_floor}"
            below_analytic += int(np.sum(gap_N < analytic_floor))
    assert below_analytic > 0  # the analytic value itself sits inside the rounding band


def _capped_pair_reference(x_D: jnp.ndarray, y_D: jnp.ndarray, c: float) -> dict[str, np.ndarray]:
    """Unfloored gradients of ``d`` and ``‖logmap_x(y)‖₂`` from the STORED coordinates, in longdouble.

    With ``B = 1 - c‖·‖²``, ``s = ‖y - x‖`` and ``√t = √c·s/√(B_x·B_y)``: ``d = 2·asinh(√t)/√c`` and
    ``‖logmap_x(y)‖₂ = B_x·d/2`` (``= d/λ_x``), differentiated by hand.
    """
    ld = np.longdouble
    x, y, cc = np.asarray(x_D, dtype=ld), np.asarray(y_D, dtype=ld), ld(c)
    sqrt_c = np.sqrt(cc)
    b_x, b_y = 1 - cc * np.sum(x * x), 1 - cc * np.sum(y * y)
    diff = y - x
    s2 = np.sum(diff * diff)
    s = np.sqrt(s2)
    sqrt_t = sqrt_c * s / np.sqrt(b_x * b_y)
    d = 2 * np.arcsinh(sqrt_t) / sqrt_c
    slope = 2 / sqrt_c * sqrt_t / np.sqrt(1 + sqrt_t * sqrt_t)
    dist_x, dist_y = slope * (-diff / s2 + cc * x / b_x), slope * (diff / s2 + cc * y / b_y)
    return {
        "B_min": min(b_x, b_y),
        "dist": (dist_x, dist_y),
        "logmap": (-cc * x * d + b_x / 2 * dist_x, b_x / 2 * dist_y),
    }


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.3, 1.0])
def test_poincare_gradients_at_capped_points_match_the_unfloored_reference(dtype: jnp.dtype, c: float) -> None:
    """``dist`` and ``‖logmap_x(y)‖₂``, differentiated w.r.t. capped points.

    Oracle: :func:`_capped_pair_reference`, exact on the stored inputs. The tolerance is the chart
    floor, ``8·eps/min(B_x, B_y)``: a capped point's ``B`` is itself only known to a few eps. When
    the floor on ``B`` sat at the analytic cap value it bound for 11-76 % (mean 39 %; float32 and
    float64, c in {0.1, 0.3, 1, 2.5}) of the capped points, and there the gradient lost its dominant
    ``2c·x/B`` term: relative error 1.0 (at c = 1, for 53-67 % of the cap-cap pairs in float32 and
    float64 alike; probe, 64 pairs). Pairs are cap-cap, free-cap and cap-free (free at scaled
    radius 2); only the derivative w.r.t. a capped point is checked.
    """
    manifold = hj.manifolds.Poincare(dtype=dtype)
    eps = float(jnp.finfo(dtype).eps)
    capped = _poincare_capped_points(manifold, c, 72, seed=17)["proj"]
    cap_x_ND, cap_y_ND = capped[:24], capped[24:48]
    free_ND = np.tanh(1.0) / np.sqrt(c) * capped[48:] / jnp.linalg.norm(capped[48:], axis=-1, keepdims=True)
    pairs = {
        "cap-cap": (cap_x_ND, cap_y_ND, (0, 1)),
        "free-cap": (free_ND, cap_y_ND, (1,)),
        "cap-free": (cap_x_ND, free_ND, (0,)),
    }
    grads = {
        "dist": jax.vmap(jax.grad(lambda p, q: manifold.dist(p, q, c), argnums=(0, 1))),
        "logmap": jax.vmap(jax.grad(lambda p, q: jnp.linalg.norm(manifold.logmap(q, p, c)), argnums=(0, 1))),
    }
    for kind, (x_ND, y_ND, capped_args) in pairs.items():
        refs = [_capped_pair_reference(x_D, y_D, c) for x_D, y_D in zip(x_ND, y_ND, strict=True)]
        for name, grad_fn in grads.items():
            got = [np.asarray(g, dtype=np.float64) for g in grad_fn(x_ND, y_ND)]
            for i, ref in enumerate(refs):
                tol = 8 * eps / float(ref["B_min"])
                for arg in capped_args:
                    ref_D = ref[name][arg]
                    err = float(np.linalg.norm(got[arg][i] - ref_D) / np.linalg.norm(ref_D))
                    assert err <= tol, f"{kind} {name} d/d{'xy'[arg]} pair {i}: {err:.2e} > {tol:.2e}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.3, 1.0])
def test_poincare_one_point_gradients_at_capped_points_match_the_unfloored_reference(dtype: jnp.dtype, c: float) -> None:
    """``conformal_factor``, ``tangent_norm``, ``busemann`` and ``dist_0``, w.r.t. a capped point.

    Each reads ``B = 1 - c‖x‖²``, and at the cap its gradient is dominated by ``B``'s derivative:
    ``λ = 2/B`` (``∇λ = 4c·x/B²``, also behind ``tangent_norm = λ‖v‖``),
    ``B^v(x) = log(‖v - √c·x‖²/B)/√c`` and ``d₀ = 2·asinh(√c‖x‖/√B)/√c``. With ``B`` floored at the
    analytic cap value the floor bound for 11-76 % (mean 39 %; float32 and float64, c in
    {0.1, 0.3, 1, 2.5}) of the capped points and zeroed that term: relative error 1.0. Oracle: the
    closed forms in longdouble on the stored inputs. Tolerance ``16·eps/B``, twice the pairwise one,
    because ``∇λ`` carries ``B`` squared.
    """
    manifold = hj.manifolds.Poincare(dtype=dtype)
    eps = float(jnp.finfo(dtype).eps)
    x_ND = _poincare_capped_points(manifold, c, 24, seed=23)["proj"]
    v_D = jnp.asarray(np.linspace(1.0, -0.5, 5) / np.linalg.norm(np.linspace(1.0, -0.5, 5)), dtype=dtype)
    grads = {
        "conformal_factor": jax.vmap(jax.grad(lambda p: manifold.conformal_factor(p, c)[0])),
        "tangent_norm": jax.vmap(jax.grad(lambda p: manifold.tangent_norm(v_D, p, c))),
        "busemann": jax.vmap(jax.grad(lambda p: manifold.busemann(p, v_D, c))),
        "dist_0": jax.vmap(jax.grad(lambda p: manifold.dist_0(p, c))),
    }
    ld = np.longdouble
    v, cc = np.asarray(v_D, dtype=ld), ld(c)
    for name, grad_fn in grads.items():
        got_ND = np.asarray(grad_fn(x_ND), dtype=np.float64)
        for i, x_D in enumerate(x_ND):
            x = np.asarray(x_D, dtype=ld)
            b, r = 1 - cc * np.sum(x * x), np.sqrt(np.sum(x * x))
            if name == "conformal_factor":
                ref_D = 4 * cc * x / b**2
            elif name == "tangent_norm":
                ref_D = 4 * cc * x / b**2 * np.sqrt(np.sum(v * v))
            elif name == "busemann":
                w = v - np.sqrt(cc) * x
                ref_D = (-2 * np.sqrt(cc) * w / np.sum(w * w) + 2 * cc * x / b) / np.sqrt(cc)
            else:
                sqrt_t = np.sqrt(cc) * r / np.sqrt(b)
                ref_D = 2 / np.sqrt(cc) * sqrt_t / np.sqrt(1 + sqrt_t * sqrt_t) * (x / r**2 + cc * x / b)
            err = float(np.linalg.norm(got_ND[i] - ref_D) / np.linalg.norm(ref_D))
            tol = 16 * eps / float(b)
            assert err <= tol, f"{name} point {i}: {err:.2e} > {tol:.2e}"


def test_ptransp_is_an_isometry_and_round_trips(
    manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray, rng: np.random.Generator
) -> None:
    """Parallel transport is a linear isometry between tangent spaces.

    Checks (a) norm preservation ‖PT_{0→x}(u)‖_x = ‖u‖_0 — the defining property, which the
    previous version of this test claimed in its name but never asserted (audit A1-F5) —
    plus (b) consistency of ``ptransp`` with ``ptransp_0`` and (c) an origin → x → origin
    round trip.
    """
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    # Batch operations using vmap
    ptransp_batch = jax.vmap(manifold.ptransp, in_axes=(0, 0, 0, None))
    ptransp_0_batch = jax.vmap(manifold.ptransp_0, in_axes=(0, 0, None))
    tangent_proj_batch = jax.vmap(manifold.tangent_proj, in_axes=(0, 0, None))
    tangent_norm_batch = jax.vmap(manifold.tangent_norm, in_axes=(0, 0, None))

    # Origin for consistency checks
    if _is_hyperboloid(manifold):
        origin = jnp.zeros_like(uniform_points)
        origin = origin.at[:, 0].set(jnp.sqrt(1.0 / c))
    elif _is_halfspace(manifold):
        origin = _halfspace_origin(uniform_points, c)
    else:
        origin = jnp.zeros_like(uniform_points)

    # Create random tangent vector at origin
    bound = 0.1
    u_random = jnp.asarray(rng.uniform(-bound, bound, size=uniform_points.shape), dtype=uniform_points.dtype)

    # Project onto tangent space (necessary for Hyperboloid)
    if _is_hyperboloid(manifold):
        u = tangent_proj_batch(u_random, origin, c)
    else:
        u = u_random

    # Verify vector is in tangent space
    assert _batch_is_in_tangent_space(manifold, u, origin, c)

    # Parallel transport from origin to uniform_points
    u_pt = ptransp_0_batch(u, uniform_points, c)
    assert _batch_is_in_tangent_space(manifold, u_pt, uniform_points, c)

    # Isometry: transport preserves the Riemannian norm of the transported vector
    assert jnp.allclose(
        tangent_norm_batch(u_pt, uniform_points, c),
        tangent_norm_batch(u, origin, c),
        atol=atol,
        rtol=rtol,
    )

    # Consistency of ptransp with ptransp_0
    u_pt_general = ptransp_batch(u, origin, uniform_points, c)
    assert jnp.allclose(u_pt_general, u_pt, atol=atol, rtol=rtol)

    # Round-trip stability: ptransp(ptransp(u, origin, x), x, origin) ≈ u
    u_roundtrip = ptransp_batch(u_pt, uniform_points, origin, c)
    assert jnp.allclose(u_roundtrip, u, atol=atol, rtol=rtol)
    assert _batch_is_in_tangent_space(manifold, u_roundtrip, origin, c)


def test_tangent_inner_is_an_inner_product(
    manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray, rng: np.random.Generator
) -> None:
    """``tangent_inner`` must be symmetric, positive definite and bilinear.

    (Merged from the former ``test_tangent_inner_symmetric`` / ``..._positive_definite``, which
    shared the same setup and one assertion each; linearity in the first slot is added here.)
    """
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    # Batch operations using vmap
    tangent_proj_batch = jax.vmap(manifold.tangent_proj, in_axes=(0, 0, None))
    tangent_inner_batch = jax.vmap(manifold.tangent_inner, in_axes=(0, 0, 0, None))

    # Create two tangent vectors (projection onto the tangent space is necessary for Hyperboloid)
    u = jnp.asarray(rng.normal(0.0, 1.0, size=uniform_points.shape), dtype=uniform_points.dtype)
    v = jnp.asarray(rng.normal(0.0, 1.0, size=uniform_points.shape), dtype=uniform_points.dtype)
    u = tangent_proj_batch(u, uniform_points, c)
    v = tangent_proj_batch(v, uniform_points, c)

    # Symmetry: <u, v> = <v, u>
    inner_uv = tangent_inner_batch(u, v, uniform_points, c)
    inner_vu = tangent_inner_batch(v, u, uniform_points, c)
    assert jnp.allclose(inner_uv, inner_vu, atol=atol, rtol=rtol)

    # Positive definiteness: <v, v> > 0 for the (a.s. nonzero) random tangent vectors
    assert jnp.all(tangent_inner_batch(v, v, uniform_points, c) > 0)

    # Bilinearity (first slot): <a·u + b·v, v> = a·<u, v> + b·<v, v>
    a = jnp.asarray(rng.uniform(-2.0, 2.0, size=(uniform_points.shape[0], 1)), dtype=uniform_points.dtype)
    b = jnp.asarray(rng.uniform(-2.0, 2.0, size=(uniform_points.shape[0], 1)), dtype=uniform_points.dtype)
    combo = a * u + b * v  # a linear combination of tangent vectors is tangent
    inner_combo = tangent_inner_batch(combo, v, uniform_points, c)
    expected = a[:, 0] * inner_uv + b[:, 0] * tangent_inner_batch(v, v, uniform_points, c)
    assert jnp.allclose(inner_combo, expected, atol=atol, rtol=rtol)


def test_tangent_norm_consistency(manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray) -> None:
    """Test consistency of tangent_norm with logmap and dist operations.

    The tangent norm of a logarithmic map should equal the geodesic distance.
    This is a fundamental property: ‖log_x(y)‖_x = d(x, y)
    """
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    x, y = _split(uniform_points, 2)

    # Batch operations using vmap
    logmap_batch = jax.vmap(manifold.logmap, in_axes=(0, 0, None))
    logmap_0_batch = jax.vmap(manifold.logmap_0, in_axes=(0, None))
    tangent_norm_batch = jax.vmap(manifold.tangent_norm, in_axes=(0, 0, None))
    dist_fn = _dist_fn(manifold)
    dist_0_fn = _dist_0_fn(manifold)
    dist_batch = jax.vmap(dist_fn, in_axes=(0, 0, None))
    dist_0_batch = jax.vmap(dist_0_fn, in_axes=(0, None))

    # Origin for _0 variant tests
    if _is_hyperboloid(manifold):
        origin = jnp.zeros_like(uniform_points)
        origin = origin.at[:, 0].set(jnp.sqrt(1.0 / c))
    elif _is_halfspace(manifold):
        origin = _halfspace_origin(uniform_points, c)
    else:
        origin = jnp.zeros_like(uniform_points)

    # Float32 with Poincaré ball requires relaxed tolerance due to conformal factor explosion
    # near boundary. When points approach ||x|| ≈ 1/√c, the conformal factor λ(x) = 2/(1-c||x||²)
    # can exceed 10,000. The logmap/tangent_norm round-trip (divide by λ, then multiply by λ)
    # loses precision, especially for large distances (>10) involving near-boundary points.
    if _is_poincare(manifold) and uniform_points.dtype == jnp.dtype("float32"):
        rtol = max(rtol, 5e-2)

    # Consistency of tangent_norm with logmap and dist
    # ‖log_x(y)‖_x = d(x, y)
    logmap_y_x = logmap_batch(y, x, c)
    tangent_norm_logmap = tangent_norm_batch(logmap_y_x, x, c)
    dist_x_y = dist_batch(x, y, c)
    assert jnp.allclose(tangent_norm_logmap, dist_x_y, atol=atol, rtol=rtol)

    # Consistency of tangent_norm with logmap_0 and dist_0
    # ‖log_0(x)‖_0 = d_0(x)
    logmap_0_points = logmap_0_batch(uniform_points, c)
    tangent_norm_logmap_0 = tangent_norm_batch(logmap_0_points, origin, c)
    dist_0_points = dist_0_batch(uniform_points, c)
    assert jnp.allclose(tangent_norm_logmap_0, dist_0_points, atol=atol, rtol=rtol)


def test_egrad2rgrad_is_metric_dual(
    manifold_and_c, tolerance: tuple[float, float], uniform_points: jnp.ndarray, rng: np.random.Generator
) -> None:
    """``egrad2rgrad`` must be the metric dual of the Euclidean gradient, not just tangent.

    Defining property: for every tangent vector v at x,

        ⟨egrad, v⟩_euclidean = g_x(egrad2rgrad(egrad, x), v).

    The tangent-space check alone (the former body of this test) is vacuous on three of the four
    manifolds — ``Euclidean``/``Poincare._is_in_tangent_space`` return a constant ``True`` and
    ``ProperVelocity``'s only checks finiteness — so ``egrad2rgrad`` could be replaced by the
    identity without failing it (audit A1-F3/UM1). It is kept below as a secondary assertion,
    since it is a real check on the Hyperboloid.
    """
    manifold, c = manifold_and_c
    atol, rtol = tolerance

    # Batch operations using vmap
    egrad2rgrad_batch = jax.vmap(manifold.egrad2rgrad, in_axes=(0, 0, None))
    tangent_proj_batch = jax.vmap(manifold.tangent_proj, in_axes=(0, 0, None))
    tangent_inner_batch = jax.vmap(manifold.tangent_inner, in_axes=(0, 0, 0, None))

    # Create Euclidean gradients and test tangent directions
    egrad = jnp.asarray(rng.normal(0.0, 1.0, size=uniform_points.shape), dtype=uniform_points.dtype)
    v = jnp.asarray(rng.normal(0.0, 1.0, size=uniform_points.shape), dtype=uniform_points.dtype)
    v = tangent_proj_batch(v, uniform_points, c)  # necessary for Hyperboloid

    # Convert to Riemannian gradient
    rgrad = egrad2rgrad_batch(egrad, uniform_points, c)

    # Metric duality
    euclid_inner = jnp.sum(egrad * v, axis=-1)
    riem_inner = tangent_inner_batch(rgrad, v, uniform_points, c)
    assert jnp.allclose(euclid_inner, riem_inner, atol=atol, rtol=rtol)

    # Riemannian gradient should be in tangent space
    assert _batch_is_in_tangent_space(manifold, rgrad, uniform_points, c)


def test_is_in_manifold(manifold_and_c, uniform_points: jnp.ndarray) -> None:
    """Test manifold membership checking."""
    manifold, c = manifold_and_c

    # All uniform points should be on manifold
    assert _batch_is_in_manifold(manifold, uniform_points, c)

    if _is_poincare(manifold):
        # Points outside ball should not be on manifold
        outside = jnp.ones_like(uniform_points[0]) * 10.0
        assert not manifold.is_in_manifold(outside, c=c)
    elif _is_hyperboloid(manifold):
        # Points not on hyperboloid surface should not be on manifold
        outside = jnp.ones_like(uniform_points[0]) * 10.0
        assert not manifold.is_in_manifold(outside, c=c)
    elif _is_klein(manifold):
        # Same ball as Poincaré: rejected once c‖x‖² ≥ 1 + atol. The far point mirrors the
        # Poincaré branch; the second one sits just past the boundary (c‖x‖² = 1.01) at any c.
        outside = jnp.ones_like(uniform_points[0]) * 10.0
        assert not manifold.is_in_manifold(outside, c=c)
        direction = uniform_points[0] / jnp.linalg.norm(uniform_points[0])
        just_outside = direction * jnp.sqrt(1.01 / c)
        assert not manifold.is_in_manifold(just_outside, c=c)
    elif _is_halfspace(manifold):
        # The open constraint x_n > 0 has no tolerance: height 0 and below are rejected, as is a
        # non-finite point; a far but finite point (huge x_s, tiny normal height) is accepted.
        point = uniform_points[0]
        assert not manifold.is_in_manifold(point.at[-1].set(0.0), c=c)
        assert not manifold.is_in_manifold(point.at[-1].set(-point[-1]), c=c)
        assert not manifold.is_in_manifold(point.at[0].set(jnp.nan), c=c)
        assert not manifold.is_in_manifold(point.at[0].set(jnp.inf), c=c)
        assert not manifold.is_in_manifold(point.at[-1].set(jnp.inf), c=c)
        far_away = jnp.ones_like(point).at[:-1].multiply(1e12).at[-1].set(1e-30)
        assert bool(manifold.is_in_manifold(far_away, c=c))
    else:
        # Euclidean: unconstrained, so `is_in_manifold` only checks finiteness — this keeps the
        # Euclidean parametrization of this test from being assertion-free (audit A1-F9).
        # Mirrors ProperVelocity's finite-check expectations (test_pv_manifold.py::
        # test_pv_is_in_manifold_finite_inputs).
        assert _is_euclidean(manifold)
        far_away = jnp.ones_like(uniform_points[0]) * 1e12
        assert bool(manifold.is_in_manifold(far_away, c=c))
        nan_point = uniform_points[0].at[0].set(jnp.nan)
        assert not bool(manifold.is_in_manifold(nan_point, c=c))
        inf_point = uniform_points[0].at[0].set(jnp.inf)
        assert not bool(manifold.is_in_manifold(inf_point, c=c))


# ---------------------------------------------------------------------------
# Constraint-tolerance convention (audit B9 / D3)
#
# One convention across all five manifolds: ``atol=None`` resolves through
# ``manifolds._base.default_atol`` (= sqrt of the dtype's machine epsilon) and an explicit
# ``atol`` is honoured as given. Historically the three constrained manifolds disagreed —
# Hyperboloid floored it at 1e-4 (so ``atol=1e-9`` and ``atol=1e-4`` were indistinguishable),
# Poincaré documented it as "not used", ProperVelocity ``del``-ed it.
# ---------------------------------------------------------------------------


def test_default_atol_is_sqrt_eps_and_dtype_aware() -> None:
    """``default_atol`` is ``sqrt(finfo(dtype).eps)`` — looser in float32 than in float64."""
    atol_f32 = default_atol(jnp.float32)
    atol_f64 = default_atol(jnp.float64)

    assert atol_f32 == pytest.approx(float(np.finfo(np.float32).eps) ** 0.5, rel=1e-12)
    assert atol_f64 == pytest.approx(float(np.finfo(np.float64).eps) ** 0.5, rel=1e-12)
    assert atol_f64 < atol_f32, "a float64 check must be strictly tighter than a float32 one"


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_hyperboloid_is_in_manifold_honours_an_explicit_atol(c: float) -> None:
    """A point off the sheet by exactly ``R`` is accepted iff ``atol`` clears ``R``.

    **The residual is the time-slot one since bb0a170**: the predicate compares the stored ``x₀``
    against ``sqrt(1/c + ‖x_s‖²)`` with the tolerance used as both ``rtol`` and ``atol``, i.e. it
    rejects when ``R > atol·(1 + x₀)``. The previous version of this test built its off-sheet
    point so the *Lorentz-form* residual ``⟨x, x⟩_L + 1/c`` was exactly 1e-6; that residual is
    the time-slot one scaled by ``2·x₀``, so at ``c = 0.3`` (``x₀ = 2.006``) the same point is
    only 2.5e-7 off on the time slot and the ``atol=1e-7`` call correctly accepted it.

    Constructed so the time-slot residual is exact instead: ``x₀' = x₀·(1 + δ)`` puts it at
    ``δ·x₀``, and ``δ`` is chosen per curvature to make that residual exactly ``1e-6·(1 + x₀)`` —
    a factor 10 clear of the ``atol=1e-7`` rejection threshold and a factor 10 inside the
    ``atol=1e-5`` acceptance one, at every ``c``.

    The purpose is unchanged: an explicit ``atol`` is honoured with no hidden floor under it.
    The implementation this pins against opened with ``tol = max(atol, 1e-4)``, so the tight
    call accepted the point and no caller could ever tighten the check; the loose call pins that
    removing that floor did not turn into "ignore ``atol`` entirely".
    """
    manifold = hj.manifolds.Hyperboloid(dtype=jnp.float64)

    on_sheet = manifold.proj(jnp.array([0.0, 0.4, -0.7, 0.2], dtype=jnp.float64), c)
    x0 = float(on_sheet[0])
    residual = 1e-6 * (1.0 + x0)
    off_sheet = on_sheet.at[0].multiply(1.0 + residual / x0)

    # The construction is exact: verify the time-slot residual before relying on it.
    x0_ref = float(jnp.sqrt(1.0 / c + jnp.dot(on_sheet[1:], on_sheet[1:])))
    assert float(off_sheet[0]) - x0_ref == pytest.approx(residual, rel=1e-9)

    assert bool(manifold.is_in_manifold(off_sheet, c, atol=1e-5)), "atol > residual must accept"
    assert not bool(manifold.is_in_manifold(off_sheet, c, atol=1e-7)), "atol < residual must reject"
    # The genuinely on-sheet point survives a tolerance far below the old 1e-4 floor.
    assert bool(manifold.is_in_manifold(on_sheet, c, atol=1e-12))


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_poincare_is_in_manifold_honours_an_explicit_atol(c: float) -> None:
    """A point outside the ball by exactly ``R`` in ``c‖x‖² - 1`` is accepted iff ``atol > R``.

    ``atol`` used to be documented as "kept for API consistency but not used", so both calls
    below returned False; the check was a hard ``‖x‖² < 1/c`` with no slack at all. The
    dimensionless residual ``c‖x‖² - 1`` is what is toleranced, so the same ``atol`` means the
    same thing at every curvature — hence the three-curvature parametrization.
    """
    manifold = hj.manifolds.Poincare(dtype=jnp.float64)
    residual = 1e-6

    direction = jnp.array([0.4, -0.7, 0.2], dtype=jnp.float64)
    outside = direction / jnp.linalg.norm(direction) * jnp.sqrt((1.0 + residual) / c)

    assert float(c * jnp.dot(outside, outside)) == pytest.approx(1.0 + residual, abs=1e-12)

    assert bool(manifold.is_in_manifold(outside, c, atol=1e-5)), "atol > residual must accept"
    assert not bool(manifold.is_in_manifold(outside, c, atol=1e-7)), "atol < residual must reject"
    # A projected point is strictly inside, so it passes even with zero slack.
    inside = manifold.proj(direction, c)
    assert bool(manifold.is_in_manifold(inside, c, atol=0.0))


def test_is_in_tangent_space_rejects_non_finite_vectors(manifold_and_c, uniform_points: jnp.ndarray, rng) -> None:
    """NaN/Inf tangent vectors are rejected on every manifold.

    ``Euclidean._is_in_tangent_space`` and ``Poincare._is_in_tangent_space`` returned the
    literal constant ``True`` — an assertion-free check that accepted NaN and Inf, the same
    defect commit 68c05e3 fixed for ``Euclidean.is_in_manifold`` alone. The tangent space of an
    open subset of R^n *is* R^n, so finiteness is the whole constraint there; the Hyperboloid
    already rejected them through its ``|⟨v, x⟩_L| < atol`` test.

    A genuine tangent vector is asserted accepted in the same test so "always False" is not a
    passing implementation either.
    """
    manifold, c = manifold_and_c
    point = uniform_points[0]

    v = jnp.asarray(rng.normal(0.0, 1.0, size=point.shape), dtype=point.dtype)
    if _is_hyperboloid(manifold):
        v = manifold.tangent_proj(v, point, c)
    assert bool(manifold.is_in_tangent_space(v, point, c))

    assert not bool(manifold.is_in_tangent_space(v.at[0].set(jnp.nan), point, c))
    assert not bool(manifold.is_in_tangent_space(v.at[0].set(jnp.inf), point, c))


def test_poincare_proj_batch_matches_the_vmapped_single_point_proj(poincare_and_c, poincare_points: jnp.ndarray) -> None:
    """``Poincare.proj_batch`` equals ``vmap(proj)``, and handles extra leading axes.

    Added to close the sibling gap against ``Hyperboloid.proj_batch``; ``decomposition/`` used
    to hand-roll the vmap at two sites for want of it. Equality is asserted to 2 ulp of the
    dtype rather than bit-for-bit: the two calls reduce over differently shaped arrays
    (``(8, 10)`` vs ``(2, 8, 10)``), and XLA:GPU picks its reduce kernel per shape at compile
    time, so the two sums can differ by 1-2 ulp — non-deterministically, since the choice comes
    from autotuning and varies across processes. 2 ulp is far tighter than any real defect: a
    batched rewrite that dropped the ``keepdims`` or clamped by the wrong norm moves the result
    by orders of magnitude, not by an ulp.

    Points outside the ball are included: on already-inside points ``proj`` is the identity, so
    a ``proj_batch`` that returned its input unchanged would pass a test built only from the
    on-manifold fixture.
    """
    manifold, c = poincare_and_c
    dtype = poincare_points.dtype

    outside = poincare_points[:4] * jnp.asarray(50.0, dtype=dtype)  # well past the boundary
    points = jnp.concatenate([poincare_points[:4], outside], axis=0)

    two_ulp = 2.0 * float(jnp.finfo(dtype).eps)

    batched = manifold.proj_batch(points, c)
    looped = jax.vmap(manifold.proj, in_axes=(0, None))(points, c)

    assert batched.shape == points.shape
    assert jnp.allclose(batched, looped, rtol=two_ulp, atol=0)
    assert _batch_is_in_manifold(manifold, batched, c)
    # The clamp actually fired: the far points moved.
    assert not jnp.allclose(batched[4:], points[4:])

    # Arbitrary leading dimensions, matching Hyperboloid.proj_batch's contract.
    stacked = jnp.stack([points, points[::-1]])  # (2, N, dim)
    assert jnp.allclose(manifold.proj_batch(stacked, c)[0], batched, rtol=two_ulp, atol=0)


# ---------------------------------------------------------------------------------------------
# origin(c, *, dim): one signature on every model, dim = the length of the returned point
# ---------------------------------------------------------------------------------------------

_ORIGIN_MODELS = ["Poincare", "Hyperboloid", "Klein", "HalfSpace", "ProperVelocity", "Stereographic", "Euclidean"]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("name", _ORIGIN_MODELS)
def test_origin_has_length_dim_and_is_the_models_origin(name: str, dtype) -> None:
    """``origin(c, dim=n)`` has shape ``(n,)`` and the manifold's dtype, lies on the manifold, and is where
    ``dist_0`` is zero and ``expmap_0`` of the zero vector lands. A float64 ``c`` does not promote it."""
    manifold = getattr(hj.manifolds, name)(dtype=dtype)
    c = 0.0 if name == "Euclidean" else 0.7
    o = manifold.origin(jnp.asarray(c, dtype=jnp.float64), dim=5)
    assert o.shape == (5,)
    assert o.dtype == jnp.dtype(dtype)
    assert bool(manifold.is_in_manifold(o, c))
    assert float(manifold.dist_0(o, c)) == 0.0
    zero = jnp.zeros(5, dtype=dtype)
    np.testing.assert_allclose(np.asarray(manifold.expmap_0(zero, c)), np.asarray(o), rtol=0, atol=1e-7)
    if name == "Hyperboloid":
        expected = np.zeros(5, dtype=dtype)
        expected[0] = 1.0 / np.sqrt(np.asarray(c, dtype=dtype))
        np.testing.assert_array_equal(np.asarray(o), expected)


@pytest.mark.parametrize("name", _ORIGIN_MODELS)
def test_origin_dim_is_required_and_keyword_only(name: str) -> None:
    manifold = getattr(hj.manifolds, name)()
    with pytest.raises(TypeError):
        manifold.origin(1.0)
    with pytest.raises(TypeError):
        manifold.origin(1.0, 5)
    with pytest.raises(TypeError):
        manifold.origin(dim=5)
    with pytest.raises(ValueError):
        manifold.origin(1.0, dim=0)
    assert not hasattr(manifold, "create_origin")


@pytest.mark.parametrize("name", _ORIGIN_MODELS)
def test_origin_smallest_dim(name: str) -> None:
    """The smallest point is one coordinate on every chart of R^n (the hyperbolic or Euclidean line) and two on
    the hyperboloid (the time coordinate and one spatial one): ``Hyperboloid.origin(c, dim=1)`` raises instead of
    returning the bare time coordinate ``[1/√c]``. The same minimum holds for a ``ProductManifold`` factor."""
    mf = hj.manifolds
    manifold = getattr(mf, name)(dtype=jnp.float64)
    c = 0.0 if name == "Euclidean" else 0.7
    smallest = 2 if name == "Hyperboloid" else 1
    o = manifold.origin(c, dim=smallest)
    assert o.shape == (smallest,)
    assert bool(manifold.is_in_manifold(o, c))
    assert mf.ProductManifold((manifold, smallest), dtype=jnp.float64).origin((c,), dim=smallest).shape == (smallest,)
    if name == "Hyperboloid":
        with pytest.raises(ValueError, match="at least 2"):
            manifold.origin(c, dim=1)
        with pytest.raises(ValueError, match=r"Hyperboloid.*>= 2"):
            mf.ProductManifold((manifold, 1), dtype=jnp.float64)


def test_product_origin_dim_must_equal_total_dim() -> None:
    m = hj.manifolds
    product = m.ProductManifold((m.Hyperboloid(), 5), (m.Poincare(), 4), (m.Euclidean(), 2))
    cs = (0.7, 0.5, 0.0)
    o = product.origin(cs, dim=11)
    parts = product.split(o)
    np.testing.assert_array_equal(np.asarray(parts[0]), np.asarray(m.Hyperboloid().origin(0.7, dim=5)))
    assert not np.any(np.asarray(parts[1]))
    assert not np.any(np.asarray(parts[2]))
    with pytest.raises(ValueError, match="total_dim"):
        product.origin(cs, dim=10)
    with pytest.raises(TypeError):
        product.origin(cs)


# ---------------------------------------------------------------------------------------------
# gyro_difference on the Möbius models (Poincaré, Stereographic), Euclidean and ProductManifold
# ---------------------------------------------------------------------------------------------


def _mobius_model(name: str, dtype):
    return (hj.manifolds.Poincare if name == "Poincare" else hj.manifolds.Stereographic)(dtype=dtype)


def _close_pair_near_the_boundary(c: float, a: float, sep: float, dim: int = 6, seed: int = 0):
    """float32 points ``x`` at scaled radius ``a`` and ``y = x + w`` with ``‖w‖ = sep·B_x/√c``, cast to float64."""
    rng = np.random.default_rng(seed)
    d_D = rng.normal(size=dim)
    d_D /= np.linalg.norm(d_D)
    x_D = (np.tanh(a / 2) / np.sqrt(c)) * d_D
    b_x = 1.0 - c * np.dot(x_D, x_D)
    w_D = rng.normal(size=dim)
    w_D *= sep * b_x / (np.sqrt(c) * np.linalg.norm(w_D))
    x32_D = x_D.astype(np.float32)
    y32_D = (x_D + w_D).astype(np.float32)
    return x32_D, y32_D


@pytest.mark.parametrize("name", ["Poincare", "Stereographic"])
@pytest.mark.parametrize("c", [0.3, 1.0])
def test_mobius_gyro_difference_float32_matches_float64_for_close_points_near_the_boundary(name: str, c: float) -> None:
    """Two close points at scaled radius 7: float32 holds 2e-4 relative error against float64 on the same stored
    inputs, where the literal ``(⊖x) ⊕ y`` spelling (numerator and denominator from ``1 - 2c⟨x, y⟩ + ...``) is
    several times past it."""
    m32, m64 = _mobius_model(name, jnp.float32), _mobius_model(name, jnp.float64)
    worst_new, worst_literal = 0.0, 0.0
    for seed in range(8):
        x32_D, y32_D = _close_pair_near_the_boundary(c, a=7.0, sep=1e-2, seed=seed)
        ref_D = np.asarray(m64.gyro_difference(x32_D.astype(np.float64), y32_D.astype(np.float64), c))
        got_D = np.asarray(m32.gyro_difference(jnp.asarray(x32_D), jnp.asarray(y32_D), c))
        assert got_D.dtype == np.float32
        worst_new = max(worst_new, float(np.linalg.norm(got_D - ref_D) / np.linalg.norm(ref_D)))
        # The literal spelling, in float32.
        x, y, c32 = x32_D, y32_D, np.float32(c)
        xy, x2, y2 = np.dot(x, y), np.dot(x, x), np.dot(y, y)
        lit_num = (1 - 2 * c32 * xy + c32 * y2) * (-x) + (1 - c32 * x2) * y
        lit_D = lit_num / (1 - 2 * c32 * xy + c32 * c32 * x2 * y2)
        worst_literal = max(worst_literal, float(np.linalg.norm(lit_D - ref_D) / np.linalg.norm(ref_D)))
    assert worst_new < 2e-4, worst_new
    assert worst_literal > 1e-3, worst_literal  # the inputs do reach the cancellation


@pytest.mark.parametrize("name", ["Poincare", "Stereographic"])
def test_mobius_gyro_difference_is_the_point_moved_to_the_origin(name: str) -> None:
    """``dist_0(gyro_difference(x, y)) == dist(x, y)``, ``gyro_difference(x, x) == 0`` exactly and
    ``gyro_difference(0, y) == y`` (float64, c = 0.7)."""
    m = _mobius_model(name, jnp.float64)
    c = 0.7
    rng = np.random.default_rng(3)
    for _ in range(6):
        x_D = jnp.asarray(0.25 * rng.normal(size=5))  # well inside the ball (radius 1.2 at c = 0.7)
        y_D = jnp.asarray(0.25 * rng.normal(size=5))
        g_D = m.gyro_difference(x_D, y_D, c)
        np.testing.assert_allclose(float(m.dist_0(g_D, c)), float(m.dist(x_D, y_D, c)), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(g_D), np.asarray(m.addition(-x_D, y_D, c)), rtol=1e-12, atol=1e-15)
        assert not np.any(np.asarray(m.gyro_difference(x_D, x_D, c)))
        np.testing.assert_allclose(np.asarray(m.gyro_difference(jnp.zeros(5), y_D, c)), np.asarray(y_D), rtol=1e-14)


_GD_ISOMETRIC_MODELS = {
    # model: (map from the ball, map back to the ball)
    "Hyperboloid": (isometry_mappings.poincare_to_hyperboloid, isometry_mappings.hyperboloid_to_poincare),
    "Klein": (isometry_mappings.poincare_to_klein, isometry_mappings.klein_to_poincare),
    "ProperVelocity": (isometry_mappings.poincare_to_pv, isometry_mappings.pv_to_poincare),
    "HalfSpace": (isometry_mappings.poincare_to_halfspace, isometry_mappings.halfspace_to_poincare),
}


@pytest.mark.parametrize("model", list(_GD_ISOMETRIC_MODELS))
@pytest.mark.parametrize("name", ["Poincare", "Stereographic"])
@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_mobius_gyro_difference_matches_the_other_models_through_the_isometries(name: str, model: str, c: float) -> None:
    """``(⊖x) ⊕ y`` on the ball equals the other model's ``gyro_difference`` of the mapped points, mapped back
    (float64). Swapping the arguments gives ``⊖((⊖y) ⊕ x)`` rotated by a gyration, a different point: that control
    shows the comparison can fail."""
    ball = _mobius_model(name, jnp.float64)
    other = getattr(hj.manifolds, model)(dtype=jnp.float64)
    to_other, to_ball = _GD_ISOMETRIC_MODELS[model]
    rng = np.random.default_rng(11)

    def ball_point():  # scaled radius up to 6, inside every model's float64 chart (Klein's ends at 13.86)
        u_D = rng.normal(size=4)
        return jnp.asarray(np.tanh(rng.uniform(0.0, 6.0) / 2) / np.sqrt(c) * u_D / np.linalg.norm(u_D))

    worst, swapped_min = 0.0, np.inf
    for _ in range(20):
        x_D, y_D = ball_point(), ball_point()
        got_D = np.asarray(ball.gyro_difference(x_D, y_D, c))
        want_D = np.asarray(to_ball(other.gyro_difference(to_other(x_D, c), to_other(y_D, c), c), c))
        swapped_D = np.asarray(ball.gyro_difference(y_D, x_D, c))
        worst = max(worst, float(np.max(np.abs(got_D - want_D))))
        swapped_min = min(swapped_min, float(np.max(np.abs(swapped_D - want_D))))
    # Measured: up to 2.5e-12 through Klein (its floor eps·cosh²(a) at a = 6), at most 8.9e-16 through the others.
    assert worst < (1e-11 if model == "Klein" else 1e-14), worst
    assert swapped_min > 1e-3, swapped_min


def test_stereographic_gyro_difference_is_y_minus_x_at_c_zero_and_finite_on_the_sphere() -> None:
    m = hj.manifolds.Stereographic(dtype=jnp.float64)
    x_D = jnp.asarray([0.3, -0.2, 0.5])
    y_D = jnp.asarray([0.1, 0.4, -0.6])
    np.testing.assert_array_equal(np.asarray(m.gyro_difference(x_D, y_D, 0.0)), np.asarray(y_D - x_D))
    g_D = m.gyro_difference(x_D, y_D, -1.0)
    np.testing.assert_allclose(float(m.dist_0(g_D, -1.0)), float(m.dist(x_D, y_D, -1.0)), rtol=1e-12)


def _central_fd_jacobian(f, z_D, h: float = 1e-6):
    cols = []
    for i in range(z_D.shape[0]):
        e_D = np.zeros(z_D.shape[0])
        e_D[i] = h
        cols.append((np.asarray(f(z_D + e_D)) - np.asarray(f(z_D - e_D))) / (2 * h))
    return np.stack(cols, axis=-1)


_GD_DERIVATIVE_CASES = [
    # (model, c, where): where in {"origin", "coincident"}; Stereographic also at c = 0 and c < 0.
    ("Poincare", 0.8, "origin"),
    ("Poincare", 0.8, "coincident"),
    ("Stereographic", 0.8, "origin"),
    ("Stereographic", 0.8, "coincident"),
    ("Stereographic", 0.0, "origin"),
    ("Stereographic", 0.0, "coincident"),
    ("Stereographic", -0.8, "origin"),
    ("Stereographic", -0.8, "coincident"),
]


@pytest.mark.parametrize(("name", "c", "where"), _GD_DERIVATIVE_CASES)
def test_mobius_gyro_difference_derivatives_match_finite_differences(name: str, c: float, where: str) -> None:
    """Jacobians in ``x`` and ``y`` against central differences (float64) at ``x = 0`` and at ``x = y``, the
    inputs where a normalised or branch-switched spelling could be value-correct with a wrong derivative."""
    m = _mobius_model(name, jnp.float64)
    y_D = jnp.asarray([0.21, -0.37, 0.14, 0.05])
    x_D = jnp.zeros(4) if where == "origin" else y_D
    jac_x = np.asarray(jax.jacfwd(lambda a: m.gyro_difference(a, y_D, c))(x_D))
    jac_y = np.asarray(jax.jacfwd(lambda b: m.gyro_difference(x_D, b, c))(y_D))
    fd_x = _central_fd_jacobian(lambda a: m.gyro_difference(jnp.asarray(a), y_D, c), np.asarray(x_D))
    fd_y = _central_fd_jacobian(lambda b: m.gyro_difference(x_D, jnp.asarray(b), c), np.asarray(y_D))
    np.testing.assert_allclose(jac_x, fd_x, atol=1e-7)
    np.testing.assert_allclose(jac_y, fd_y, atol=1e-7)
    if where == "coincident":
        # d/dy (⊖x ⊕ y) at y = x is the inverse of the conformal-factor ratio: λ_x/2 · I for c > 0, I at c = 0.
        lam = 2.0 / (1.0 - c * float(jnp.dot(y_D, y_D)))
        np.testing.assert_allclose(jac_y, (lam / 2.0) * np.eye(4), atol=1e-9)


@pytest.mark.parametrize("where", ["origin", "coincident"])
def test_stereographic_gyro_difference_curvature_derivative_at_c_zero(where: str) -> None:
    """``∂/∂c`` (and the mixed ``∂²/∂c∂y``) at ``c = 0`` against central differences in ``c``."""
    m = hj.manifolds.Stereographic(dtype=jnp.float64)
    y_D = jnp.asarray([0.21, -0.37, 0.14, 0.05])
    x_D = jnp.zeros(4) if where == "origin" else jnp.asarray([0.3, 0.1, -0.2, 0.25])
    h = 1e-5
    dc = np.asarray(jax.jacfwd(lambda c: m.gyro_difference(x_D, y_D, c))(0.0))
    fd = (np.asarray(m.gyro_difference(x_D, y_D, h)) - np.asarray(m.gyro_difference(x_D, y_D, -h))) / (2 * h)
    np.testing.assert_allclose(dc, fd, atol=1e-8)
    mixed = np.asarray(jax.jacfwd(lambda c: jax.jacfwd(lambda b: m.gyro_difference(x_D, b, c))(y_D))(0.0))
    jac_p = np.asarray(jax.jacfwd(lambda b: m.gyro_difference(x_D, b, h))(y_D))
    jac_m = np.asarray(jax.jacfwd(lambda b: m.gyro_difference(x_D, b, -h))(y_D))
    np.testing.assert_allclose(mixed, (jac_p - jac_m) / (2 * h), atol=1e-7)


def test_euclidean_and_product_gyro_difference() -> None:
    mf = hj.manifolds
    e = mf.Euclidean(dtype=jnp.float64)
    x_D, y_D = jnp.asarray([0.3, -0.2, 0.5]), jnp.asarray([0.1, 0.4, -0.6])
    np.testing.assert_array_equal(np.asarray(e.gyro_difference(x_D, y_D, 0.0)), np.asarray(y_D - x_D))
    ball, sheet = mf.Poincare(dtype=jnp.float64), mf.Hyperboloid(dtype=jnp.float64)
    product = mf.ProductManifold((ball, 3), (sheet, 3), dtype=jnp.float64)
    cs = (0.5, 1.2)
    xb, yb = ball.proj(jnp.asarray([0.2, -0.1, 0.3]), 0.5), ball.proj(jnp.asarray([-0.4, 0.2, 0.1]), 0.5)
    xh = sheet.expmap_0(jnp.asarray([0.0, 0.3, -0.5]), 1.2)
    yh = sheet.expmap_0(jnp.asarray([0.0, -0.2, 0.4]), 1.2)
    got = product.gyro_difference(jnp.concatenate([xb, xh]), jnp.concatenate([yb, yh]), cs)
    want = jnp.concatenate([ball.gyro_difference(xb, yb, 0.5), sheet.gyro_difference(xh, yh, 1.2)])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("name", [*_ORIGIN_MODELS, "ProductManifold"])
def test_every_model_satisfies_the_manifold_protocol_with_origin_and_gyro_difference(name: str) -> None:
    mf = hj.manifolds
    m = mf.ProductManifold((mf.Poincare(), 2)) if name == "ProductManifold" else getattr(mf, name)()
    assert isinstance(m, mf.Manifold)
    for method in ("proj", "origin", "gyro_difference"):
        assert callable(getattr(m, method))


@pytest.mark.parametrize("name", ["Poincare", "Hyperboloid", "ProperVelocity"])
def test_mlr_floor_is_the_keyword_only_eps(name: str) -> None:
    """The MLR methods name their divisor floor ``eps`` (keyword-only); ``min_enorm`` is gone."""
    m = getattr(hj.manifolds, name)(dtype=jnp.float64)
    method = m.compute_mlr_pp if name == "Poincare" else m.compute_mlr
    in_dim = 4 if name == "Hyperboloid" else 3
    x_BI = jnp.zeros((2, in_dim)).at[:, 0].set(1.0) if name == "Hyperboloid" else jnp.zeros((2, in_dim))
    z_OI = jnp.ones((2, in_dim - 1 if name == "Hyperboloid" else in_dim))
    r_O1 = jnp.zeros((2, 1))
    np.testing.assert_array_equal(
        np.asarray(method(x_BI, z_OI, r_O1, 1.0, eps=1e-15)), np.asarray(method(x_BI, z_OI, r_O1, 1.0))
    )
    with pytest.raises(TypeError):
        method(x_BI, z_OI, r_O1, 1.0, 1e-15)
    with pytest.raises(TypeError):
        method(x_BI, z_OI, r_O1, 1.0, min_enorm=1e-15)


@pytest.mark.parametrize("name", _ORIGIN_MODELS)
def test_model_operations_require_c(name: str) -> None:
    """Every operation of every model takes ``c`` without a default, Euclidean included (its ``c`` is 0)."""
    m = getattr(hj.manifolds, name)(dtype=jnp.float64)
    c = 0.0 if name == "Euclidean" else 0.5
    x = m.origin(c, dim=3)
    v = jnp.zeros(3)
    for call in (
        lambda: m.dist(x, x),
        lambda: m.dist_0(x),
        lambda: m.proj(x),
        lambda: m.expmap(v, x),
        lambda: m.expmap_0(v),
        lambda: m.logmap(x, x),
        lambda: m.logmap_0(x),
        lambda: m.addition(x, x),
        lambda: m.gyro_difference(x, x),
        lambda: m.ptransp(v, x, x),
        lambda: m.tangent_norm(v, x),
        lambda: m.egrad2rgrad(v, x),
        lambda: m.is_in_manifold(x),
        lambda: m.origin(dim=3),
    ):
        with pytest.raises(TypeError):
            call()
    # The same calls with c go through.
    assert float(m.dist(x, x, c)) == 0.0
    assert bool(m.is_in_manifold(x, c))


@pytest.mark.parametrize("name", [*_ORIGIN_MODELS, "ProductManifold"])
def test_no_model_method_gives_the_curvature_a_default(name: str) -> None:
    """Signature sweep: no public method of a model has a default for ``c`` (spec rule 3)."""
    mf = hj.manifolds
    m = mf.ProductManifold((mf.Poincare(), 2)) if name == "ProductManifold" else getattr(mf, name)()
    checked = 0
    for attr in dir(m):
        if attr.startswith("_"):
            continue
        method = getattr(m, attr)
        if not callable(method):
            continue
        params = inspect.signature(method).parameters
        if "c" in params:
            checked += 1
            assert params["c"].default is inspect.Parameter.empty, f"{name}.{attr} gives c a default"
    assert checked >= 10, checked


def test_hyperboloid_concatenations_require_c() -> None:
    m = hj.manifolds.Hyperboloid(dtype=jnp.float64)
    points_NA = jnp.stack([m.origin(1.0, dim=3), m.expmap_0(jnp.asarray([0.0, 0.2, -0.1]), 1.0)])
    for method in (m.hcat, m.log_radius_concat):
        with pytest.raises(TypeError):
            method(points_NA)  # type: ignore[call-arg]
        assert method(points_NA, 1.0).shape == (5,)


def test_product_manifold_operations_require_c() -> None:
    mf = hj.manifolds
    product = mf.ProductManifold((mf.Poincare(), 2), (mf.Hyperboloid(), 3))
    x = product.origin((1.0, 1.0), dim=5)
    with pytest.raises(TypeError):
        product.dist(x, x)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        product.gyro_difference(x, x)  # type: ignore[call-arg]
