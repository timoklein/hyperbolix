"""Regressions of the hyperboloid pair distance and the polar frame: a coincident pair under ``jit(vmap(value_and_grad))``
on a GPU, and a point near the origin with a far partner.

Dimension key: N pairs, D spatial dim, A ambient dim (D + 1)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Hyperboloid, ProperVelocity
from hyperbolix.manifolds import hyperboloid as hyp_impl
from hyperbolix.nn import hyperboloid_core

D = 16


def _coincident_points_NA(dtype, c: float) -> jnp.ndarray:
    """(N, A) on-sheet points: scaled radii 0 to 14 in random directions, coordinate axes, the origin. N = 65,536: XLA:GPU
    fused the failing program differently below about 55,000 pairs (2,000 to 50,000 clean, 60,000 and 65,536 not)."""
    gen = np.random.default_rng(17)
    n = 65536
    u_ND = gen.normal(size=(n, D))
    u_ND /= np.linalg.norm(u_ND, axis=1, keepdims=True)
    u_ND[: n // 8] = np.eye(D)[gen.integers(0, D, n // 8)]
    s_ND = (np.sinh(gen.uniform(0.0, 14.0, (n, 1))) / np.sqrt(c)) * u_ND
    s_ND[n // 4 : n // 2] *= 0.2 / np.sinh(14.0)  # near the origin
    s_ND[:4] = 0.0
    man = Hyperboloid(dtype=dtype)
    lift = jax.jit(jax.vmap(lambda s: man.proj(jnp.concatenate([jnp.zeros(1, dtype), s]), c)))
    return lift(jnp.asarray(s_ND, dtype))


def _pv_dist(x_A, y_A, c):
    return ProperVelocity(dtype=x_A.dtype).dist(x_A[1:], y_A[1:], c)


_COINCIDENT_FNS = {
    "dist": hyp_impl._dist_stable,
    "dist (smoothened)": hyp_impl._dist_stable_smoothened,
    "sqdist": hyp_impl._dist_squared,
    "lorentzian_sqdist": hyp_impl._sqdist,
    "PV dist": _pv_dist,
    "lorentz_sqdist_polar": lambda x, y, c: hyperboloid_core._lorentz_sqdist_polar(x, y, c),
}


@pytest.mark.parametrize("name", list(_COINCIDENT_FNS))
@pytest.mark.parametrize("c", [1.0, 0.1])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_coincident_pairs_are_exact_under_jit_vmap_value_and_grad(name: str, c: float, dtype) -> None:
    """``f(x, x)`` with ``x`` passed as two separate arrays, under ``jit(vmap(value_and_grad))`` in both argument
    orders: the value is exactly 0 (the smoothed distance: one value for every pair, its floor ``2·asinh(10·eps)/√c``
    to 2 ulp) and the gradient in both points exactly 0.

    On an A100, 2733a1c returned ``dist(x, x)`` up to 8.8e-7 with a gradient up to 0.5 in 28 % to 56 % of float32
    pairs. XLA fused the backward program so that one operand's ``1/sqrt`` was computed in the pair kernel (lowered to
    ``rsqrt``) and the other's from a root stored by another kernel (an approximate division of an approximate
    ``sqrt``); the two time-coordinate terms of the radial gap then differed by an ulp. XLA:CPU computes both as IEEE
    ``sqrt`` and division, so this defect shows only when the suite runs on a GPU, there in every process (it does not
    depend on the fusion autotuner). On CPU the test guards the same contract against other spellings: a chord formed
    from products, which XLA:CPU contracts into a fused multiply-add, broke it there."""
    f = _COINCIDENT_FNS[name]
    x_NA = _coincident_points_NA(dtype, c)
    y_NA = jnp.asarray(np.asarray(x_NA).copy())  # a separate buffer holding the same bits
    cc = jnp.asarray(c, dtype)
    if name == "lorentz_sqdist_polar":
        prog = jax.jit(jax.value_and_grad(lambda x, y, c: jnp.sum(f(x, y, c)), argnums=(0, 1)))
    else:
        prog = jax.jit(jax.vmap(jax.value_and_grad(f, argnums=(0, 1)), in_axes=(0, 0, None)))
    for a_NA, b_NA in ((x_NA, y_NA), (y_NA, x_NA)):
        value, (g_a, g_b) = prog(a_NA, b_NA, cc)
        value = np.asarray(value)
        bad_N = np.any(np.asarray(g_a) != 0, axis=-1) | np.any(np.asarray(g_b) != 0, axis=-1)
        if name == "dist (smoothened)":
            floor = 2.0 * np.arcsinh(10.0 * float(jnp.finfo(dtype).eps)) / np.sqrt(np.float64(np.asarray(cc)))
            assert np.all(value == value[0]), np.unique(value)
            assert abs(float(value[0]) - floor) <= 2 * float(np.spacing(np.asarray(floor, dtype))), (value[0], floor)
        else:
            bad_N |= np.atleast_1d(value) != 0
        assert not bad_N.any(), (int(bad_N.sum()), np.flatnonzero(bad_N)[:8])


# ---------------------------------------------------------------------------------------------------------------
# A point near the origin with a far partner (logmap, gyro_difference)
# ---------------------------------------------------------------------------------------------------------------

_rng = np.random.default_rng(9)
_U = _rng.standard_normal(4)
_U /= np.linalg.norm(_U)
_V = _rng.standard_normal(4)
_V /= np.linalg.norm(_V)
_W = _rng.standard_normal(5)


def _near_far_grads(dtype, name: str, near_radius: float, far_radius: float, c: float) -> np.ndarray:
    """Gradient of ``<map(x, y), w>`` in ``(x_s, y_s)``, ``x_s`` at scaled radius ``near_radius``, ``y_s`` at
    ``far_radius``, the maps' points rebuilt with ``proj``; float64 of the result."""
    man = Hyperboloid(dtype=dtype)
    cc = jnp.asarray(c, dtype)
    w = jnp.asarray(_W, dtype)

    def pr(s):
        return man.proj(jnp.concatenate([jnp.zeros(1, dtype), s]), cc)

    maps = {
        "logmap_x(y)": lambda a, b: man.logmap(pr(b), pr(a), cc),
        "logmap_y(x)": lambda a, b: man.logmap(pr(a), pr(b), cc),
        "gyro_difference(x, y)": lambda a, b: man.gyro_difference(pr(a), pr(b), cc),
        "gyro_difference(y, x)": lambda a, b: man.gyro_difference(pr(b), pr(a), cc),
    }
    x = jnp.asarray(np.sinh(near_radius) / np.sqrt(c) * _U, dtype)
    y = jnp.asarray(np.sinh(far_radius) / np.sqrt(c) * _V, dtype)
    gx, gy = jax.grad(lambda a, b: jnp.dot(maps[name](a, b), w), argnums=(0, 1))(x, y)
    return np.concatenate([np.asarray(gx, np.float64), np.asarray(gy, np.float64)])


@pytest.mark.parametrize("name", ["logmap_x(y)", "logmap_y(x)", "gyro_difference(x, y)", "gyro_difference(y, x)"])
@pytest.mark.parametrize("near_radius", [0.0, 0.05])
@pytest.mark.parametrize("far_radius", [31.0, 36.0, 43.0])
def test_near_point_with_far_partner_has_finite_float32_gradients(name: str, near_radius: float, far_radius: float) -> None:
    """Float32 gradient of ``logmap`` and ``gyro_difference`` for a point at the origin or at scaled radius 0.05 and a
    partner at scaled radius 31 to 43 (``c = 1``), against float64 at the same inputs.

    2733a1c returned NaN in both arguments of ``logmap_x(y)`` and ``logmap_y(x)`` and in ``y`` of
    ``gyro_difference(y, x)`` from scaled radius 31. Such a pair takes the Cartesian or displacement arm, and
    ``_polar_frame`` gave the unselected frame arm the divisor 1 for both points, so the far point's direction was
    ``y_s`` itself and ``_logmap_direction`` formed products of size ``‖y_s‖³``, past the float32 range once
    ``sinh(a)³ > 3.4e38`` (``a`` about 30.3). The overflow reached the gradient through the select. The far point now
    keeps its own radius as divisor."""
    g32 = _near_far_grads(jnp.float32, name, near_radius, far_radius, 1.0)
    g64 = _near_far_grads(jnp.float64, name, near_radius, far_radius, 1.0)
    assert np.all(np.isfinite(g64))
    assert np.all(np.isfinite(g32)), (name, near_radius, far_radius, g32)
    err = np.max(np.abs(g32 - g64)) / np.max(np.abs(g64))
    # A far base point lies past the float32 storage floor (scaled radius 16.6): measured up to 1.2e-3 there.
    assert err <= (1e-2 if name == "logmap_y(x)" else 1e-4), (name, near_radius, far_radius, err)


@pytest.mark.parametrize(("c", "far_radius"), [(1.0, 44.75), (1.0, 45.0), (10.0, 45.9), (10.0, 46.15)])
@pytest.mark.parametrize("near_radius", [0.0, 0.05])
def test_logmap_of_a_near_point_at_a_base_near_the_ceiling_is_finite(c: float, far_radius: float, near_radius: float) -> None:
    """Float32 ``logmap_y(x)`` for ``x`` at the origin or at scaled radius 0.05 and a base ``y`` within 0.3 of the
    coordinate ceiling (scaled radius ``45.05 + ½·ln c``), value and gradient against float64 at the same stored
    float32 coordinates.

    Such a pair takes the displacement arm, ``scale·((x_s - y_s) - 2·S²·y_s)``. 8398d6b formed ``(2·S²)·y_s`` first, of
    size ``e^(2a)/4``: the gradient was NaN from scaled radius 44.75 at ``c = 1`` and the value NaN from 45.9 at
    ``c = 10``. The coefficient ``scale·2·S²`` is now formed first, ``O(a)``."""
    s_near = np.float32(np.sinh(near_radius) / np.sqrt(c)) * _U.astype(np.float32)
    # The base on a direction in a coordinate plane, and the cotangent of the sum: with these the gradient of 8398d6b
    # was NaN at c = 1 (a random direction and cotangent happened to stay finite there).
    s_far = np.float32(np.sinh(far_radius) / np.sqrt(c)) * np.asarray([0.6, 0.8, 0.0, 0.0], np.float32)

    def run(dtype):
        man = Hyperboloid(dtype=dtype)
        cc = jnp.asarray(c, dtype)

        def pr(s):
            return man.proj(jnp.concatenate([jnp.zeros(1, dtype), s]), cc)

        x, y = jnp.asarray(s_near, dtype), jnp.asarray(s_far, dtype)
        value = man.logmap(pr(x), pr(y), cc)
        gx, gy = jax.grad(lambda a, b: jnp.sum(man.logmap(pr(a), pr(b), cc)), argnums=(0, 1))(x, y)
        return np.asarray(value, np.float64), np.concatenate([np.asarray(gx, np.float64), np.asarray(gy, np.float64)])

    v32, g32 = run(jnp.float32)
    v64, g64 = run(jnp.float64)
    assert np.all(np.isfinite(v64)) and np.all(np.isfinite(g64))
    assert np.all(np.isfinite(v32)), v32
    assert np.all(np.isfinite(g32)), g32
    assert np.linalg.norm(v32 - v64) <= 1e-5 * np.linalg.norm(v64), (v32, v64)
    assert np.max(np.abs(g32 - g64)) <= 1e-3 * np.max(np.abs(g64)), (g32, g64)


def _asinhc_derivatives_f64(s: float) -> tuple[float, float, float]:
    """``arcsinh(S)/S`` and its first two derivatives in closed form, float64."""
    a, r = np.arcsinh(s), np.sqrt(1.0 + s * s)
    d1 = 1.0 / (s * r) - a / s**2
    d2 = -1.0 / (r**3) - 2.0 / (s**2 * r) + 2.0 * a / s**3
    return a / s, d1, d2


@pytest.mark.parametrize("s", [0.03, 0.08, 0.1, 0.117, 0.2, 0.24])
def test_asinhc_float32_derivatives_match_the_closed_form(s: float) -> None:
    """``_asinhc(S) = arcsinh(S)/S`` in float32: value, first and second derivative against the float64 closed form.

    ``_asinhc`` is now ``_arsinhc`` of ``S²``, whose series below ``S² = 1/16`` has enough terms for ``eps/4``.
    8398d6b used a 3-term series below ``S = 0.118``: its float32 first derivative was off by 2.7e-6 and its second by
    1.3e-4 at ``S = 0.1``. Callers: ``Klein.logmap``, ``HalfSpace.logmap``, the Poincaré++ score-to-tangent map."""
    s32 = float(np.float32(s))
    f = hyp_impl._asinhc
    val = float(f(jnp.float32(s32)))
    d1 = float(jax.grad(f)(jnp.float32(s32)))
    d2 = float(jax.grad(jax.grad(f))(jnp.float32(s32)))
    ref = _asinhc_derivatives_f64(s32)
    assert abs(val - ref[0]) <= 2e-7, (val, ref[0])
    assert abs(d1 - ref[1]) <= 1e-7, (d1, ref[1])
    assert abs(d2 - ref[2]) <= 1e-6, (d2, ref[2])
    # At S = 0: value 1, slope 0, curvature -1/3.
    f0 = jnp.float32(0.0)
    assert float(f(f0)) == 1.0 and float(jax.grad(f)(f0)) == 0.0
    assert abs(float(jax.grad(jax.grad(f))(f0)) + 1.0 / 3.0) <= 1e-7


@pytest.mark.parametrize("radius", [31.0, 40.0])
@pytest.mark.parametrize("c", [1.0, 0.01])
def test_lorentzian_sqdist_float32_gradient_of_two_far_points_matches_float64(c: float, radius: float) -> None:
    """Both points lie below the coordinate ceiling, ``a = 45.05 + ln(c)/2``. Without the power-of-two rescale of the
    spatial parts in ``_half_angle`` the cotangent of ``x₀`` is ``O(x₀³)`` and overflows float32 from ``a = 30.5`` at
    ``c = 1`` and 28.5 at ``c = 0.01``. The ``c``-gradient, ``(2 - x₀/y₀ - y₀/x₀)/c²``, is a cancelling difference of
    terms of size ``value/c``, so it is compared on that scale."""
    gen = np.random.default_rng(0)
    u_D = gen.standard_normal(D)
    u_D /= np.linalg.norm(u_D)
    w_D = gen.standard_normal(D)
    w_D -= (w_D @ u_D) * u_D
    w_D /= np.linalg.norm(w_D)
    x_D = np.sinh(radius) / np.sqrt(c) * u_D
    y_D = np.sinh(radius - 0.3) / np.sqrt(c) * (np.cos(1.0) * u_D + np.sin(1.0) * w_D)

    def grads(dtype):
        x_A, y_A = (jnp.asarray(np.concatenate([[np.sqrt(1 / c + s_D @ s_D)], s_D]), dtype) for s_D in (x_D, y_D))
        fn = jax.value_and_grad(Hyperboloid(dtype=dtype).lorentzian_sqdist, argnums=(0, 1, 2))
        value, g = fn(x_A, y_A, jnp.asarray(c, dtype))
        return float(value), [np.asarray(g_i, dtype=np.float64) for g_i in g]

    (_, (gx32_A, gy32_A, gc32)), (value, (gx64_A, gy64_A, gc64)) = grads(jnp.float32), grads(jnp.float64)
    np.testing.assert_allclose(gx32_A, gx64_A, atol=1e-5 * np.max(np.abs(gx64_A)))
    np.testing.assert_allclose(gy32_A, gy64_A, atol=1e-5 * np.max(np.abs(gy64_A)))
    np.testing.assert_allclose(gc32, gc64, atol=1e-5 * value / c)


@pytest.mark.parametrize("radius", [50.0, 85.0])
def test_proper_velocity_distances_hold_past_the_hyperboloid_ceiling(radius: float) -> None:
    """PV stores no time coordinate, so its points reach ``a = 89`` in float32, where ``Hyperboloid``'s stop at 45."""
    x_D = np.zeros(D)
    y_D = np.zeros(D)
    x_D[0], y_D[1] = np.sinh(radius), np.sinh(radius - 0.3)
    for name in ("dist", "sqdist"):
        f32, f64 = (
            jax.value_and_grad(getattr(ProperVelocity(dtype=t), name), argnums=(0, 1))(
                jnp.asarray(x_D, t), jnp.asarray(y_D, t), 1.0
            )
            for t in (jnp.float32, jnp.float64)
        )
        np.testing.assert_allclose(float(f32[0]), float(f64[0]), rtol=1e-6)
        assert all(np.all(np.isfinite(np.asarray(g))) for g in f32[1])


@pytest.mark.parametrize("dtype, tiny", [(jnp.float32, 1e-14), (jnp.float32, 1e-20), (jnp.float64, 1e-110)])
def test_tiny_curvature_pair_keeps_flat_limit(dtype, tiny):
    """Time is representable but the former rescaled squared time overflowed for the first endpoint."""
    h = Hyperboloid(dtype=dtype)

    def distance(x, y, c):
        return h.dist(h.proj(jnp.pad(x, (1, 0)), c), h.proj(jnp.pad(y, (1, 0)), c), c)

    x = jnp.array([[tiny, 0], [0, 0], [-tiny, tiny]], dtype=dtype)
    y = jnp.ones_like(x)
    c = jnp.full((len(x),), tiny, dtype=dtype)
    values, (gx, gy) = jax.jit(jax.vmap(jax.value_and_grad(distance, (0, 1))))(x, y, c)
    # Corrections to Euclidean values and spatial derivatives are O(tiny) here.
    tol = 10 * np.finfo(dtype).eps
    np.testing.assert_allclose(values, np.sqrt(2.0), rtol=tol)
    np.testing.assert_allclose(gx, -1.0 / np.sqrt(2.0), rtol=tol)
    np.testing.assert_allclose(gy, 1.0 / np.sqrt(2.0), rtol=tol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [0.25, 4.0])
def test_chord_terms_keep_sub_ulp_excess_and_coincident_hessian(dtype, c):
    h = Hyperboloid(dtype=dtype)
    zero = jnp.zeros(2, dtype=dtype)
    origin = h.proj(jnp.pad(zero, (1, 0)), c)

    def terms(v):
        return h.chord_terms(origin, h.proj(jnp.pad(v, (1, 0)), c), c)

    # At the origin, 2Z = sqrt(1 + c ||v||²) - 1. Use the rationalized expression as oracle.
    eps = np.finfo(dtype).eps
    v = jnp.array([np.sqrt(eps / (4 * c)), 0.0], dtype=dtype)
    s, z = jax.jit(terms)(v)
    q = c * float(v[0]) ** 2
    expected = q / (1 + np.sqrt(1 + q))
    np.testing.assert_allclose(2 * z, expected, rtol=8 * eps)
    np.testing.assert_allclose(s, np.sqrt(expected / 2), rtol=8 * eps)
    assert 1 + 2 * z == 1
    hessian = jax.jit(jax.hessian(lambda a: 2 * terms(a)[1]))(zero)
    np.testing.assert_allclose(hessian, c * np.eye(2), rtol=8 * eps, atol=8 * eps)
