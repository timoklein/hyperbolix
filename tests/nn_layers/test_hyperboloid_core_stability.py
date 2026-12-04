"""Numerical-stability tests for the Minkowski norm inside the Lorentz aggregators.

``lorentz_residual`` and ``lorentz_midpoint`` normalize a weighted sum ``h`` of on-sheet points
by ``sqrt(c * |<h,h>_L|)`` (the residual now by ``sqrt(-c <h,h>_L)``, without ``abs()`` or
floor). Evaluating ``<h,h>_L`` as the literal ``-h_0^2 + ||h_s||^2`` subtracts two
``O(||s||^2)`` squares to reach an ``O(1/c)`` result: in float32 the relative error grows like
``eps * c * ||s||^2``, the computed value flips sign above ``||s|| ~ 1e4``, ``abs()`` hid the
flip, and the ``eps = 1e-7`` floor then inflated the output by ``2/sqrt(1e-7) ~ 6325x`` with no
warning.

Both functions instead evaluate ``<h,h>_L`` through an exact algebraic identity whose every
term is ``O(||x_i - x_j||^2)``. These tests
(a) prove the identity exactly in rational arithmetic (``fractions.Fraction``, no floats),
(b) pin the float32 accuracy gain against transcriptions of the old naive bodies, which double
    as anti-reversion oracles — a revert to the naive form makes them fail, and
(c) check the two forms still agree at ordinary radii, plus edge cases and jit/vmap, and
(d) pin that the outputs stay on the sheet even for inputs float storage cannot keep on it (a
    boundary-lifted Poincare point) — the identity assumes exactly on-sheet inputs, so the outputs'
    time coordinate is reconstructed from their spatial part to restore the invariant the old
    self-normalizing form had.

Dimension key:
  M: points per midpoint    N: midpoint outputs    A: ambient dim (= D + 1)
  D: spatial dim            B: batch
"""

import random
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

# tests/conftest.py enables x64 at import time, but ``seed_jax`` is not autouse, so set it
# here too: every float64 reference in this file depends on it.
jax.config.update("jax_enable_x64", True)

from hyperbolix.decomposition.frechet import frechet_mean  # noqa: E402
from hyperbolix.manifolds import Hyperboloid, Poincare  # noqa: E402
from hyperbolix.manifolds.isometry_mappings import poincare_to_hyperboloid  # noqa: E402
from hyperbolix.nn_layers import hyperboloid_core  # noqa: E402
from hyperbolix.nn_layers.hyperboloid_core import (  # noqa: E402
    MATMUL_PRECISION,
    lorentz_midpoint,
    lorentz_residual,
    spatial_to_hyperboloid,
)
from hyperbolix.utils.math_utils import floor_at  # noqa: E402

# ---------------------------------------------------------------------------------------
# Anti-reversion oracles: verbatim transcriptions of the pre-fix (naive) bodies.
# ---------------------------------------------------------------------------------------


def _naive_lorentz_residual(x, y, w_y, c, eps=1e-7):
    """Old ``lorentz_residual`` body: ``<ave,ave>_L`` as the literal ``-ave_0^2 + ||ave_s||^2``."""
    ave_A = x + w_y * y
    mink_1 = -(ave_A[..., 0:1] ** 2) + jnp.sum(ave_A[..., 1:] ** 2, axis=-1, keepdims=True)
    denom_1 = jnp.sqrt(jnp.maximum(c * jnp.abs(mink_1), eps))
    return ave_A / denom_1


def _naive_lorentz_midpoint(points, weights, c, eps=1e-7):
    """Old ``lorentz_midpoint`` body: ``<h,h>_L`` as the literal ``-h_0^2 + ||h_s||^2``.

    The weighted sum carries ``MATMUL_PRECISION``, exactly as the library's does, so that both
    run in the same arithmetic. Pinning either side to a different precision would make
    ``library vs naive`` measure that difference (TF32 against float32 is three digits) instead
    of the difference between the two algebraic forms, which is what the comparison exists to
    test: below the cancellation regime the two forms agree.
    """
    h_NA = jnp.einsum("...nm,...ma->...na", weights, points, precision=MATMUL_PRECISION)
    mink_1 = -(h_NA[..., 0:1] ** 2) + jnp.sum(h_NA[..., 1:] ** 2, axis=-1, keepdims=True)
    denom_1 = jnp.sqrt(jnp.maximum(c * jnp.abs(mink_1), eps))
    return h_NA / denom_1


# ---------------------------------------------------------------------------------------
# Float helpers
# ---------------------------------------------------------------------------------------


def _onsheet(key, d, c, snorm, dtype=jnp.float64):
    """Point on the upper sheet of curvature ``c`` whose spatial norm is exactly ``snorm``.

    Built in float64 (``x_0 = sqrt(||v||^2 + 1/c)``) and cast down, so the float32 input is the
    correctly-rounded image of an exactly-on-sheet point rather than an independently rounded one.
    """
    v_D = jax.random.normal(key, (d,), dtype=jnp.float64)
    v_D = v_D / jnp.linalg.norm(v_D) * snorm
    x0 = jnp.sqrt(jnp.sum(v_D**2) + 1.0 / c)
    return jnp.concatenate([x0[None], v_D]).astype(dtype)


def _reproject(p_A, c):
    """Recompute the time coordinate of ``p_A`` so it lies exactly on the sheet (float64)."""
    s_D = p_A[1:]
    x0 = jnp.sqrt(jnp.sum(s_D**2) + 1.0 / c)
    return jnp.concatenate([x0[None], s_D])


def _rel_err(approx, truth):
    """Max absolute deviation from ``truth``, relative to ``truth``'s largest entry."""
    approx = jnp.asarray(approx, dtype=jnp.float64)
    truth = jnp.asarray(truth, dtype=jnp.float64)
    return float(jnp.max(jnp.abs(approx - truth)) / jnp.maximum(jnp.max(jnp.abs(truth)), 1e-300))


def _near_pair(seed, d, c, snorm):
    """Two on-sheet float64 points a relative step of 1e-4 apart (the hardest realistic regime)."""
    kx, ky = jax.random.split(jax.random.PRNGKey(seed))
    x_A = _onsheet(kx, d, c, snorm)
    y_far_A = _onsheet(ky, d, c, snorm)
    return x_A, _reproject(x_A + 1e-4 * (y_far_A - x_A), c)


def _near_points(seed, d, c, snorm, m):
    """``M`` on-sheet float64 points, all within a relative step of 1e-4 of the first."""
    keys = jax.random.split(jax.random.PRNGKey(seed), m)
    x0_A = _onsheet(keys[0], d, c, snorm)
    pts = [x0_A] + [_reproject(x0_A + 1e-4 * (_onsheet(k, d, c, snorm) - x0_A), c) for k in keys[1:]]
    return jnp.stack(pts)  # (M, A)


def _softmax_weights(seed, n, m):
    """(N, M) row-stochastic float64 weights, as an attention layer would supply."""
    return jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(seed), (n, m), dtype=jnp.float64), axis=-1)


def _polar_points(a_arr, u_arr, c):
    """On-sheet points from the polar form ``x = (cosh a, sinh a * u) / sqrt(c)``, ``||u|| = 1``.

    Exactly on the sheet by construction (``-cosh^2 + sinh^2 = -1``) and ``sqrt(c) d(0, x) = a``,
    so a test can place a point at a *named* scaled geodesic radius rather than at a spatial norm.
    Built in float64 and cast by the caller, like ``_onsheet``.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))
    time_ = (jnp.cosh(a_arr) / sqrt_c)[..., None]
    space = (jnp.sinh(a_arr) / sqrt_c)[..., None] * u_arr
    return jnp.concatenate([time_, space], axis=-1)


def _radial_cloud(seed, m, a, c, d, sigma=0.3, dtype=jnp.float64):
    """``M`` on-sheet points on ONE geodesic ray, scaled radii spread by ``sigma`` around ``a``.

    This is the configuration in which the naive Minkowski square loses everything: the points
    share a direction, so the angular part of ``<x_i - x_j, x_i - x_j>_L`` vanishes and the whole
    value is carried by the radial gap, which the literal ``-delta_0^2 + ||delta_s||^2`` reads as
    the difference of two ``O(e^{2a})`` squares. A cloud at one *common* radius does not cancel
    (the time components of the deltas vanish), hence the radial spread.
    """
    k_dir, k_rad = jax.random.split(jax.random.PRNGKey(seed))
    u_D = jax.random.normal(k_dir, (d,), dtype=jnp.float64)
    u_D = u_D / jnp.linalg.norm(u_D)
    a_M = a + sigma * jax.random.normal(k_rad, (m,), dtype=jnp.float64)
    return _polar_points(a_M, jnp.broadcast_to(u_D, (m, d)), c).astype(dtype)


def _spread_directions(key, base_D, shape, sigma_rad):
    """Unit directions at angle ``sigma_rad * N(0,1)`` from ``base_D``, on a random great circle.

    ``cos(theta) base + sin(theta) perp`` with ``perp`` a unit vector orthogonal to ``base``, so
    the angle to ``base`` is exactly ``theta`` — a spread named in radians, independent of ``D``
    (perturbing ``base`` by ``sigma * N(0, I_D)`` and renormalizing would give an angle growing
    like ``sigma sqrt(D)``).
    """
    d = base_D.shape[-1]
    k_perp, k_ang = jax.random.split(key)
    perp = jax.random.normal(k_perp, (*shape, d), dtype=jnp.float64)
    perp = perp - jnp.sum(perp * base_D, axis=-1, keepdims=True) * base_D
    perp = perp / jnp.linalg.norm(perp, axis=-1, keepdims=True)
    theta = sigma_rad * jax.random.normal(k_ang, shape, dtype=jnp.float64)
    return jnp.cos(theta)[..., None] * base_D + jnp.sin(theta)[..., None] * perp


def _angular_cloud(seed, m, a, c, d, sigma_rad=0.3, sigma_a=0.0, dtype=jnp.float64):
    """``M`` on-sheet points spread ``sigma_rad`` rad around one direction at scaled radius ``a``.

    The complement of :func:`_radial_cloud`: with ``sigma_a = 0`` every point sits at the *same*
    radius and only the direction varies, so the time components of the pairwise deltas vanish and
    the naive Minkowski square has nothing to cancel — but a normalizer that decomposes around a
    single pivot point reads the whole angular gap as an ``O(e^{2a})`` difference instead.
    ``sigma_a = 0.3`` gives the mixed cloud (spread in both radius and direction).
    """
    k_base, k_dir, k_rad = jax.random.split(jax.random.PRNGKey(seed), 3)
    base_D = jax.random.normal(k_base, (d,), dtype=jnp.float64)
    base_D = base_D / jnp.linalg.norm(base_D)
    dirs_MD = _spread_directions(k_dir, base_D, (m,), sigma_rad)
    a_M = a + sigma_a * jax.random.normal(k_rad, (m,), dtype=jnp.float64)
    return _polar_points(a_M, dirs_MD, c).astype(dtype)


def _geodesic_err(got, ref, c):
    """Largest geodesic distance between corresponding points of ``got`` and ``ref`` (float64).

    Geodesic, not coordinate, error: at ``sqrt(c) d = 9`` the ambient coordinates are ``O(6e3)``,
    so a coordinate difference says nothing about how far apart the two points actually are.
    """
    manifold = Hyperboloid(dtype=jnp.float64)
    got_KA = jnp.asarray(got, dtype=jnp.float64).reshape(-1, got.shape[-1])
    ref_KA = jnp.asarray(ref, dtype=jnp.float64).reshape(-1, ref.shape[-1])
    return float(jnp.max(jax.vmap(manifold.dist, in_axes=(0, 0, None))(got_KA, ref_KA, c)))


# ---------------------------------------------------------------------------------------
# 1. Exact identities in rational arithmetic (no floating point anywhere)
# ---------------------------------------------------------------------------------------


def _mink(a, b):
    """Minkowski inner product of two Fraction vectors, signature (-, +, ..., +)."""
    return -a[0] * b[0] + sum(ai * bi for ai, bi in zip(a[1:], b[1:], strict=True))


def _rational_sheet_point(rnd, d, q):
    """Exactly-on-sheet rational point of curvature ``c = 1/q^2`` via the rational parametrization.

    With ``|t| < 1`` rational, ``x_0 = q(1 + |t|^2)/(1 - |t|^2)`` and ``x_s = 2 q t/(1 - |t|^2)``
    satisfy ``-x_0^2 + ||x_s||^2 = -q^2 = -1/c`` identically.
    """
    t = [Fraction(rnd.randint(-10, 10), rnd.randint(1, 20)) for _ in range(d)]
    t_sq = sum(ti * ti for ti in t)
    # Shrink t by an exact rational factor so |t| < 1 (t_sq / k^2 < 1 with k > sqrt(t_sq)).
    k = int(t_sq) + 2
    scale = Fraction(rnd.randint(1, 9), 10) / k
    t = [ti * scale for ti in t]
    t_sq = sum(ti * ti for ti in t)
    assert t_sq < 1
    den = 1 - t_sq
    x0 = q * (1 + t_sq) / den
    xs = [2 * q * ti / den for ti in t]
    point = [x0, *xs]
    assert _mink(point, point) == -q * q  # == -1/c, exactly
    return point


def _rational_weight(rnd):
    """Random rational weight, deliberately including negatives and exact zero."""
    return Fraction(rnd.randint(-6, 6), rnd.randint(1, 7))


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 6])
def test_lorentz_residual_exact_identity(d):
    """``<x + w y, x + w y>_L == -(1+w)^2/c - w <x-y, x-y>_L`` exactly, for any real ``w``."""
    rnd = random.Random(20260824 + d)
    for _ in range(25):
        q = Fraction(rnd.randint(1, 5), rnd.randint(1, 5))
        c_inv = q * q  # 1/c
        x = _rational_sheet_point(rnd, d, q)
        y = _rational_sheet_point(rnd, d, q)
        w = _rational_weight(rnd)

        ave = [xi + w * yi for xi, yi in zip(x, y, strict=True)]
        naive = _mink(ave, ave)

        diff = [xi - yi for xi, yi in zip(x, y, strict=True)]
        identity = -((1 + w) ** 2) * c_inv - w * _mink(diff, diff)

        assert naive == identity, f"d={d}, w={w}, q={q}: {naive} != {identity}"


@pytest.mark.parametrize("m", [2, 3, 9])
@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 6])
def test_lorentz_midpoint_exact_identity(m, d):
    """``<h,h>_L == -W^2/c - W sum_m w_m <delta_m,delta_m>_L + <Delta,Delta>_L`` exactly."""
    rnd = random.Random(31415 + 100 * m + d)
    for _ in range(15):
        q = Fraction(rnd.randint(1, 5), rnd.randint(1, 5))
        c_inv = q * q  # 1/c
        pts = [_rational_sheet_point(rnd, d, q) for _ in range(m)]
        weights = [_rational_weight(rnd) for _ in range(m)]

        h = [sum(w * p[i] for w, p in zip(weights, pts, strict=True)) for i in range(d + 1)]
        naive = _mink(h, h)

        p0 = pts[0]  # reference point
        deltas = [[pi - p0i for pi, p0i in zip(p, p0, strict=True)] for p in pts]
        big_w = sum(weights)
        big_delta = [sum(w * dm[i] for w, dm in zip(weights, deltas, strict=True)) for i in range(d + 1)]
        identity = (
            -(big_w**2) * c_inv
            - big_w * sum(w * _mink(dm, dm) for w, dm in zip(weights, deltas, strict=True))
            + _mink(big_delta, big_delta)
        )

        assert naive == identity, f"d={d}, m={m}, q={q}: {naive} != {identity}"


# ---------------------------------------------------------------------------------------
# 2-3. float32 accuracy of lorentz_residual (with the naive form pinned as failing)
# ---------------------------------------------------------------------------------------

_C = 0.1
_SNORM = 1e3
_D = 16
_SEEDS = (0, 1, 2, 3)


def test_lorentz_residual_float32_forward_accuracy():
    """At ``||s|| = 1e3`` the fixed form keeps float32 forward accuracy; the naive one does not.

    The naive error is luck-dependent per seed (how the 16-term sum of squares happens to round),
    so the anti-reversion pin is two-part: on *every* seed the naive form must be at least 100x
    worse, and on the *worst* seed it must exceed 1e-3 outright.
    """
    naive_errs = []
    for seed in _SEEDS:
        x64_A, y64_A = _near_pair(seed, _D, _C, _SNORM)
        x32_A, y32_A = x64_A.astype(jnp.float32), y64_A.astype(jnp.float32)
        truth_A = lorentz_residual(x64_A, y64_A, 1.0, _C)  # identity is exact -> f64 is the truth

        lib = _rel_err(lorentz_residual(x32_A, y32_A, 1.0, _C), truth_A)
        naive = _rel_err(_naive_lorentz_residual(x32_A, y32_A, 1.0, _C), truth_A)
        naive_errs.append(naive)

        assert lib < 1e-5, f"seed {seed}: library float32 forward rel. error {lib:.2e}"
        assert naive > 100.0 * lib, f"seed {seed}: naive {naive:.2e} not >100x library {lib:.2e}"

    assert max(naive_errs) > 1e-3, f"naive float32 forward rel. error never exceeded 1e-3: {max(naive_errs):.2e}"


def test_lorentz_residual_float32_gradient_accuracy():
    """Same regime, gradient w.r.t. ``x`` of ``sum(out * g)`` for a fixed random cotangent ``g``."""
    naive_errs = []
    for seed in _SEEDS:
        x64_A, y64_A = _near_pair(seed, _D, _C, _SNORM)
        g64_A = jax.random.normal(jax.random.PRNGKey(500 + seed), x64_A.shape, dtype=jnp.float64)

        def loss(fn, g_A=g64_A):
            def inner(x_A, y_A):
                return jnp.sum(fn(x_A, y_A, 1.0, _C) * g_A.astype(x_A.dtype))

            return inner

        truth_A = jax.grad(loss(lorentz_residual))(x64_A, y64_A)
        x32_A, y32_A = x64_A.astype(jnp.float32), y64_A.astype(jnp.float32)

        lib = _rel_err(jax.grad(loss(lorentz_residual))(x32_A, y32_A), truth_A)
        naive = _rel_err(jax.grad(loss(_naive_lorentz_residual))(x32_A, y32_A), truth_A)
        naive_errs.append(naive)

        assert lib < 2e-3, f"seed {seed}: library float32 gradient rel. error {lib:.2e}"
        assert naive > 100.0 * lib, f"seed {seed}: naive {naive:.2e} not >100x library {lib:.2e}"

    assert max(naive_errs) > 5e-3, f"naive float32 gradient rel. error never exceeded 5e-3: {max(naive_errs):.2e}"


def test_lorentz_residual_no_eps_inflation():
    """``x == y`` at ``||s|| = 2e4``: the fixed form returns ``x``; the naive one hits the eps floor.

    For ``x == y`` and ``w_y = 1`` the exact result is ``2x / sqrt(c * 4/c) = x``. In float32 the
    naive Minkowski square rounds to (near) zero, ``maximum(., 1e-7)`` takes over, and the output
    is inflated by up to ``2/sqrt(1e-7) = 6324.6``. Whether the floor is hit depends on how the
    16-term sum happens to round, so the naive assertion is on the worst of 8 seeds.
    """
    snorm = 2e4
    naive_ratios = []
    for seed in range(8):
        x32_A = _onsheet(jax.random.PRNGKey(seed), _D, _C, snorm, dtype=jnp.float32)
        out_A = lorentz_residual(x32_A, x32_A, 1.0, _C)
        assert _rel_err(out_A, x32_A) < 1e-5, f"seed {seed}: lorentz_residual(x, x, 1) != x"
        naive_ratios.append(float(_naive_lorentz_residual(x32_A, x32_A, 1.0, _C)[0] / x32_A[0]))

    assert max(naive_ratios) > 1e3, f"naive time coordinate never inflated: max ratio {max(naive_ratios):.4g}"


# ---------------------------------------------------------------------------------------
# 5. float32 accuracy of lorentz_midpoint
# ---------------------------------------------------------------------------------------


def test_lorentz_midpoint_float32_accuracy():
    """M=8 points, N=3 softmax weight rows, ``||s|| = 1e3``, near regime: forward and gradient."""
    m, n = 8, 3
    naive_errs = []
    for seed in _SEEDS:
        pts64_MA = _near_points(seed, _D, _C, _SNORM, m)
        w64_NM = _softmax_weights(600 + seed, n, m)
        g64_NA = jax.random.normal(jax.random.PRNGKey(700 + seed), (n, _D + 1), dtype=jnp.float64)
        pts32_MA, w32_NM = pts64_MA.astype(jnp.float32), w64_NM.astype(jnp.float32)

        truth_NA = lorentz_midpoint(pts64_MA, w64_NM, _C)
        lib = _rel_err(lorentz_midpoint(pts32_MA, w32_NM, _C), truth_NA)
        naive = _rel_err(_naive_lorentz_midpoint(pts32_MA, w32_NM, _C), truth_NA)
        naive_errs.append(naive)
        assert lib < 1e-5, f"seed {seed}: library float32 forward rel. error {lib:.2e}"
        assert naive > 100.0 * lib, f"seed {seed}: naive {naive:.2e} not >100x library {lib:.2e}"

        def loss(fn, g_NA=g64_NA, w_NM=w64_NM):
            def inner(pts_MA):
                return jnp.sum(fn(pts_MA, w_NM.astype(pts_MA.dtype), _C) * g_NA.astype(pts_MA.dtype))

            return inner

        grad_truth_MA = jax.grad(loss(lorentz_midpoint))(pts64_MA)
        lib_grad = _rel_err(jax.grad(loss(lorentz_midpoint))(pts32_MA), grad_truth_MA)
        assert lib_grad < 3e-3, f"seed {seed}: library float32 gradient rel. error {lib_grad:.2e}"

    assert max(naive_errs) > 1e-3, f"naive float32 forward rel. error never exceeded 1e-3: {max(naive_errs):.2e}"


# ---------------------------------------------------------------------------------------
# 5b. Large scaled radius: accuracy against float64, never finiteness
# ---------------------------------------------------------------------------------------


def test_lorentz_midpoint_radial_cloud_at_radius_9_matches_float64():
    """Uniform midpoint of a radial cloud at ``sqrt(c) d = 9``: geodesic accuracy, not finiteness.

    The failure this pins is a long finite-but-wrong phase, not a NaN: the naive normalizer
    returns a perfectly ordinary hyperboloid point that is simply in the wrong place, so a
    finiteness assertion passes through the whole regime. The reference is therefore the same
    call in float64, and the assertion is on the geodesic distance between the two.

    Measured (M = 16, sigma = 0.3, uniform weights, c = 0.5, D = 64, seeds 0-3): library
    3.5e-4 ... 4.3e-4, naive form 8.1e-3 ... 1.8. The naive error is luck-dependent per seed
    (it depends on how the radial gap happens to round), so the anti-reversion pin is the
    two-part form used elsewhere in this file: every seed at least 10x worse, worst seed
    above 1e-2 outright.
    """
    c, m, d, a = 0.5, 16, 64, 9.0
    naive_errs = []
    for seed in _SEEDS:
        pts64_MA = _radial_cloud(seed, m, a, c, d)
        pts32_MA = pts64_MA.astype(jnp.float32)
        w64_NM = jnp.full((1, m), 1.0 / m, dtype=jnp.float64)
        w32_NM = w64_NM.astype(jnp.float32)

        truth_NA = lorentz_midpoint(pts64_MA, w64_NM, c)
        lib = _geodesic_err(lorentz_midpoint(pts32_MA, w32_NM, c), truth_NA, c)
        naive = _geodesic_err(_naive_lorentz_midpoint(pts32_MA, w32_NM, c), truth_NA, c)
        naive_errs.append(naive)

        assert lib < 1e-3, f"seed {seed}: float32 midpoint {lib:.2e} geodesic from the float64 one"
        assert naive > 10.0 * lib, f"seed {seed}: naive {naive:.2e} not >10x library {lib:.2e}"

    assert max(naive_errs) > 1e-2, f"naive geodesic error never exceeded 1e-2: {max(naive_errs):.2e}"


@pytest.mark.parametrize("a", [9.0, 12.0])
@pytest.mark.parametrize("sigma_a", [0.0, 0.3], ids=["angular", "mixed"])
def test_lorentz_midpoint_angular_cloud_matches_float64(sigma_a, a):
    """Uniform midpoint of an angular / mixed cloud at ``sqrt(c) d in {9, 12}``: geodesic accuracy.

    The configuration :func:`test_lorentz_midpoint_radial_cloud_at_radius_9_matches_float64`
    deliberately did not cover. The points sit at one common radius with their directions spread
    0.3 rad (``sigma_a = 0``), or spread in both radius and direction (``sigma_a = 0.3``); the
    normalizer sees an angular gap rather than a radial one. A pivot decomposition around one
    reference point — the ``196f5b6`` spelling — reads that gap as a difference of two
    ``O(e^{2a})`` numbers and loses the whole answer, while the variance form
    ``-c<h,h>_L = c*(gap + R*V/(1 + ||m_bar||))*(gap + R*(1 + ||m_bar||))`` adds only non-negative
    terms and never lets the ``e^{2a}`` scale in.

    Accuracy, not finiteness: the pivot form returns an ordinary on-manifold point in the wrong
    place, so the reference is the same call in float64 and the assertion is the geodesic distance
    between the two. Measured (M = 16, D = 64, c = 0.5, uniform weights, seeds 0-3;
    ``logs/2026-09-08_hyperboloid_tangent_primitives/step6c_angular_midpoint_measurements.out``),
    worst seed per cell, library / pivot form::

        angular a = 9    4.2e-07 / 2.1e+01        mixed a = 9    4.5e-07 / 4.7e-02
        angular a = 12   5.0e-07 / 3.1e+00        mixed a = 12   3.8e-07 / 3.0e+00

    The bound is 2.5e-6 — 5x the worst measured library error, and four orders below the pivot
    form's worst, so a revert to it fails this test on every cell.
    """
    c, m, d, bound = 0.5, 16, 64, 2.5e-6
    for seed in _SEEDS:
        pts64_MA = _angular_cloud(seed, m, a, c, d, sigma_rad=0.3, sigma_a=sigma_a)
        pts32_MA = pts64_MA.astype(jnp.float32)
        w64_NM = jnp.full((1, m), 1.0 / m, dtype=jnp.float64)
        w32_NM = w64_NM.astype(jnp.float32)

        truth_NA = lorentz_midpoint(pts64_MA, w64_NM, c)
        lib = _geodesic_err(lorentz_midpoint(pts32_MA, w32_NM, c), truth_NA, c)
        assert lib < bound, f"seed {seed}: float32 midpoint {lib:.2e} geodesic from the float64 one"


@pytest.mark.parametrize("c", [0.5, 1.0])
def test_lorentz_midpoint_batched_matches_literal_definition_float64(c):
    """Attention-shaped float64 midpoint equals the literal definition, computed in NumPy.

    Definition pin rather than an accuracy pin: ``mu = h / sqrt(-c <h,h>_L)`` with
    ``h = sum_m w_m x_m`` and the time slot rebuilt from the spatial part (what
    ``spatial_to_hyperboloid`` does). It fixes what the batched broadcast *means* — which axis
    of the ``(B, H, N, M)`` weights contracts against which axis of the ``(B, H, M, A)`` points
    — independently of how the normalizer is spelled, so a future rewrite of the normalizer has
    to keep reproducing this.

    Radii stay at or below 6 so the literal reference is itself accurate: its cancellation is
    ``eps64 * cosh^2(a)``, which at ``a = 9`` would be 4e-9 and would make the *reference* the
    inaccurate side. Measured: 1.4e-15 (c = 0.5), 4.5e-15 (c = 1).
    """
    b, h, m, n, d = 2, 2, 8, 4, 5
    k_a, k_u, k_w = jax.random.split(jax.random.PRNGKey(int(100 * c)), 3)
    a_BHM = jax.random.uniform(k_a, (b, h, m), minval=0.5, maxval=6.0, dtype=jnp.float64)
    u_BHMD = jax.random.normal(k_u, (b, h, m, d), dtype=jnp.float64)
    u_BHMD = u_BHMD / jnp.linalg.norm(u_BHMD, axis=-1, keepdims=True)
    pts_BHMA = _polar_points(a_BHM, u_BHMD, c)
    w_BHNM = jax.nn.softmax(jax.random.normal(k_w, (b, h, n, m), dtype=jnp.float64), axis=-1)

    got_BHNA = lorentz_midpoint(pts_BHMA, w_BHNM, c)
    assert got_BHNA.shape == (b, h, n, d + 1)

    pts_np, w_np = np.asarray(pts_BHMA, dtype=np.float64), np.asarray(w_BHNM, dtype=np.float64)
    h_BHNA = np.einsum("bhnm,bhma->bhna", w_np, pts_np)
    mink_BHN = -(h_BHNA[..., 0] ** 2) + np.sum(h_BHNA[..., 1:] ** 2, axis=-1)
    mu_s_BHND = h_BHNA[..., 1:] / np.sqrt(-c * mink_BHN)[..., None]
    mu_0_BHN = np.sqrt(np.sum(mu_s_BHND**2, axis=-1) + 1.0 / c)
    ref_BHNA = jnp.asarray(np.concatenate([mu_0_BHN[..., None], mu_s_BHND], axis=-1))

    err = _geodesic_err(got_BHNA, ref_BHNA, c)
    assert err < 1e-12, f"c={c}: batched midpoint {err:.2e} geodesic from the literal definition"


# ---------------------------------------------------------------------------------------
# 6. Ordinary radii: the fixed form must not move the answer
# ---------------------------------------------------------------------------------------


def _agreement_tol(c, snorm, w_sum=2.0):
    """How closely the two forms can possibly agree in float32 at this radius.

    They cannot agree more tightly than the *naive* form's own cancellation error, which is
    ``~ eps32 * (amplification)`` with ``amplification = c * ||s||^2 / w_sum^2`` — the ratio of
    the two cancelling squares to the ``W^2/c`` result. The factor 8 covers the accumulation of
    the 16-term sum of squares. Below ``||s|| ~ 5`` the amplification is ~1 and plain float32
    round-off (1e-6) dominates.

    Worked example (``c = 1``, ``||s|| = 20``, ``w_sum = 2``): amplification = 1*400/4 = 100, so
    ``8 * 1.19e-7 * 100 = 9.5e-5`` — and the measured disagreement there is 3.1e-5.
    """
    eps32 = float(jnp.finfo(jnp.float32).eps)
    return max(1e-6, 8.0 * eps32 * c * snorm**2 / w_sum**2)


@pytest.mark.parametrize("snorm", [0.5, 5.0, 20.0])
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_lorentz_residual_small_norm_matches_naive(c, snorm):
    """Below the cancellation regime the fix does not move the answer.

    Two claims: the library form is exact to float32 round-off against the float64 truth, and it
    agrees with the old naive form to within the naive form's own round-off (see ``_agreement_tol``).
    """
    tol = _agreement_tol(c, snorm)
    for seed in _SEEDS:
        x64_A, y64_A = _near_pair(seed, _D, c, snorm)
        x32_A, y32_A = x64_A.astype(jnp.float32), y64_A.astype(jnp.float32)
        lib_A = lorentz_residual(x32_A, y32_A, 1.0, c)
        naive_A = _naive_lorentz_residual(x32_A, y32_A, 1.0, c)
        truth_A = lorentz_residual(x64_A, y64_A, 1.0, c)

        assert _rel_err(lib_A, truth_A) < 1e-6, f"c={c}, |s|={snorm}, seed {seed}: library vs f64 truth"
        assert _rel_err(lib_A, naive_A) < tol, f"c={c}, |s|={snorm}, seed {seed}: library vs naive (tol {tol:.1e})"


@pytest.mark.parametrize("snorm", [0.5, 5.0, 20.0])
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_lorentz_midpoint_small_norm_matches_naive(c, snorm):
    """Below the cancellation regime the midpoint fix does not move the answer either.

    Softmax rows sum to 1, so the relevant ``w_sum`` in ``_agreement_tol`` is 1, not 2.
    """
    m, n = 8, 3
    tol = _agreement_tol(c, snorm, w_sum=1.0)
    for seed in _SEEDS:
        pts64_MA = _near_points(seed, _D, c, snorm, m)
        w64_NM = _softmax_weights(600 + seed, n, m)
        pts32_MA, w32_NM = pts64_MA.astype(jnp.float32), w64_NM.astype(jnp.float32)
        lib_NA = lorentz_midpoint(pts32_MA, w32_NM, c)
        naive_NA = _naive_lorentz_midpoint(pts32_MA, w32_NM, c)
        truth_NA = lorentz_midpoint(pts64_MA, w64_NM, c)

        assert _rel_err(lib_NA, truth_NA) < 1e-6, f"c={c}, |s|={snorm}, seed {seed}: library vs f64 truth"
        assert _rel_err(lib_NA, naive_NA) < tol, f"c={c}, |s|={snorm}, seed {seed}: library vs naive (tol {tol:.1e})"


# ---------------------------------------------------------------------------------------
# 7-9. Edge cases, broadcasting, jit/vmap
# ---------------------------------------------------------------------------------------


def test_lorentz_residual_edge_cases():
    """``x == y`` returns ``x``; a near-vertex point stays on the manifold; ``w_y = 0`` returns ``x``."""
    c = 1.0
    manifold = Hyperboloid(dtype=jnp.float64)

    # x == y with w_y = 1: 2x / sqrt(c * |<2x,2x>_L|) = 2x / 2 = x.
    x_A = _onsheet(jax.random.PRNGKey(11), _D, c, 3.0)
    assert _rel_err(lorentz_residual(x_A, x_A, 1.0, c), x_A) < 1e-6

    # Near the vertex (tiny spatial norm) the output must still satisfy <z,z>_L = -1/c.
    x_A = _onsheet(jax.random.PRNGKey(12), _D, c, 1e-3)
    y_A = _onsheet(jax.random.PRNGKey(13), _D, c, 1e-3)
    z_A = lorentz_residual(x_A, y_A, 1.0, c)
    lorentz_sq = -(z_A[0] ** 2) + jnp.sum(z_A[1:] ** 2)
    assert abs(float(lorentz_sq) + 1.0 / c) < 1e-9
    assert bool(manifold.is_in_manifold(z_A, c))

    # w_y = 0: ave = x, and c * |<x,x>_L| = 1, so the result is x unchanged.
    x_A = _onsheet(jax.random.PRNGKey(14), _D, c, 3.0)
    y_A = _onsheet(jax.random.PRNGKey(15), _D, c, 3.0)
    assert _rel_err(lorentz_residual(x_A, y_A, 0.0, c), x_A) < 1e-6


def test_lorentz_midpoint_broadcasts_points_over_weight_batch():
    """One shared ``(M, A)`` point set with ``(B, N, M)`` weights equals the per-batch loop."""
    c, m, n, b = 1.0, 5, 3, 4
    pts_MA = _near_points(21, _D, c, 2.0, m)  # (M, A) — no batch axis
    w_BNM = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(22), (b, n, m), dtype=jnp.float64), axis=-1)

    out_BNA = lorentz_midpoint(pts_MA, w_BNM, c)
    assert out_BNA.shape == (b, n, _D + 1)

    expected_BNA = jnp.stack([lorentz_midpoint(pts_MA, w_BNM[i], c) for i in range(b)])
    assert _rel_err(out_BNA, expected_BNA) < 1e-12


def test_jit_vmap_smoke():
    """Both aggregators compile and vectorize; outputs are finite and on the hyperboloid."""
    c, m, n, b = 1.0, 5, 3, 4
    manifold = Hyperboloid(dtype=jnp.float64)

    x_BA = jnp.stack([_onsheet(jax.random.PRNGKey(30 + i), _D, c, 2.0) for i in range(b)])
    y_BA = jnp.stack([_onsheet(jax.random.PRNGKey(40 + i), _D, c, 2.0) for i in range(b)])
    res_BA = jax.jit(jax.vmap(lambda a, d: lorentz_residual(a, d, 1.0, c)))(x_BA, y_BA)
    assert res_BA.shape == (b, _D + 1)
    assert bool(jnp.all(jnp.isfinite(res_BA)))
    assert bool(jnp.all(jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(res_BA, c)))

    pts_BMA = jnp.stack([_near_points(50 + i, _D, c, 2.0, m) for i in range(b)])
    w_BNM = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(60), (b, n, m), dtype=jnp.float64), axis=-1)
    mid_BNA = jax.jit(jax.vmap(lambda p, w: lorentz_midpoint(p, w, c)))(pts_BMA, w_BNM)
    assert mid_BNA.shape == (b, n, _D + 1)
    assert bool(jnp.all(jnp.isfinite(mid_BNA)))
    flat_KA = mid_BNA.reshape(-1, _D + 1)
    assert bool(jnp.all(jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(flat_KA, c)))


# ---------------------------------------------------------------------------------------
# 10. Inputs that float storage cannot keep on the sheet (boundary-lifted Poincare points)
# ---------------------------------------------------------------------------------------


def _boundary_lifted_point(d, c, dtype=jnp.float64):
    """Hyperboloid lift of a Poincare point sitting exactly on the ball boundary.

    ``Poincare.proj`` nudges the point just inside the boundary; the lift then puts it at
    ``x_0 ~ 5.5e11`` (c = 1, float64), a radius at which the sheet constraint cannot be *stored*:
    it needs ``eps * x_0^2 << 1/c``, and here ``eps64 * x_0^2 ~ 67``. The point's own computed
    Lorentz residual is O(1), so the identity-based Minkowski norm — which assumes exactly on-sheet
    inputs — has no valid input. This is precisely the ``test_horopca`` boundary-input case.
    """
    boundary_D = jnp.zeros(d, dtype=dtype).at[0].set(1.0 / jnp.sqrt(jnp.asarray(c, dtype=dtype)))
    inside_D = Poincare(dtype=dtype).proj(boundary_D, c)
    return poincare_to_hyperboloid(inside_D, c)


def _lorentz_sq(z_A):
    """``<z, z>_L`` of a single point (float64)."""
    return float(-(z_A[0] ** 2) + jnp.sum(z_A[1:] ** 2))


def _sheet_tol(z_A):
    """How closely ``<z,z>_L = -1/c`` can be *checked* for a point of this radius.

    The check itself subtracts two ``z_0^2``-sized squares, so it cannot resolve the constraint
    below ``eps64 * z_0^2`` no matter how exactly on-sheet ``z`` is; the factor 4 covers the
    accumulation over the spatial sum. Aggregating a boundary-lifted point (``x_0 ~ 5.5e11``) with
    ordinary ones puts the output far out too, so this floor is the binding one there.

    Worked example (``z_0 = 5.87e5``, the ``w_y = 0.5`` residual case):
    ``4 * 2.22e-16 * (5.87e5)^2 = 3.1e-4`` — and the measured deviation is 6.1e-5, i.e. 1 ulp of
    ``z_0^2`` (relative 1.8e-16). Below ``z_0 ~ 1.1e5`` the fixed ``1e-5`` is the binding bound.
    """
    eps64 = float(jnp.finfo(jnp.float64).eps)
    return max(1e-5, 4.0 * eps64 * float(z_A[0]) ** 2)


def _points_with_extreme(seed, d, c, m, extreme_at):
    """``M`` on-sheet points with the boundary-lifted point inserted at index ``extreme_at``."""
    keys = jax.random.split(jax.random.PRNGKey(seed), m - 1)
    pts = [_onsheet(k, d, c, 1.0 + 0.1 * i) for i, k in enumerate(keys)]
    pts.insert(extreme_at, _boundary_lifted_point(d, c))
    return jnp.stack(pts)  # (M, A)


@pytest.mark.parametrize("extreme_at", [0, 16])
def test_lorentz_midpoint_offsheet_extreme_input_stays_on_sheet(extreme_at):
    """A point too far out to be *stored* on the sheet must still yield an on-sheet midpoint.

    Regression for ``test_horopca.py::test_poincare_boundary_input_is_finite[float64]``: the
    identity-based Minkowski norm assumes exactly on-sheet inputs, so with this input its output
    landed off the sheet (measured residual 4.8e-3) and ``frechet_mean``'s Karcher loop then
    diverged to NaN. The output's time coordinate is now reconstructed from its spatial part, which
    restores the self-normalizing property the old naive form had. ``extreme_at = 0`` additionally
    covers the reference-point choice: with the old ``p = points_0`` every ``delta_m`` inherited the
    extreme radius.
    """
    c, m = 1.0, 32
    pts_MA = _points_with_extreme(80 + extreme_at, _D, c, m, extreme_at)
    w_NM = jnp.full((1, m), 1.0 / m, dtype=jnp.float64)

    out_NA = lorentz_midpoint(pts_MA, w_NM, c)

    assert bool(jnp.all(jnp.isfinite(out_NA))), f"extreme_at={extreme_at}: non-finite midpoint {out_NA}"
    assert float(out_NA[0, 0]) > 0.0, f"extreme_at={extreme_at}: midpoint not on the upper sheet"
    resid, tol = abs(_lorentz_sq(out_NA[0]) + 1.0 / c), _sheet_tol(out_NA[0])
    assert resid < tol, f"extreme_at={extreme_at}: midpoint off the sheet by {resid:.3e} (tol {tol:.1e})"


@pytest.mark.parametrize("w_y", [0.5, 1.0])
def test_lorentz_residual_offsheet_extreme_input_stays_on_sheet(w_y):
    """Same for the two-point aggregator: ``x`` unstorably far out, ``y`` ordinary."""
    c = 1.0
    x_A = _boundary_lifted_point(_D, c)
    y_A = _onsheet(jax.random.PRNGKey(90), _D, c, 1.5)

    out_A = lorentz_residual(x_A, y_A, w_y, c)

    assert bool(jnp.all(jnp.isfinite(out_A))), f"w_y={w_y}: non-finite output {out_A}"
    assert float(out_A[0]) > 0.0, f"w_y={w_y}: output not on the upper sheet"
    resid, tol = abs(_lorentz_sq(out_A) + 1.0 / c), _sheet_tol(out_A)
    assert resid < tol, f"w_y={w_y}: output off the sheet by {resid:.3e} (tol {tol:.1e})"


def test_frechet_mean_with_boundary_lifted_point_is_finite():
    """``frechet_mean`` initializes from ``lorentz_midpoint``; an off-sheet init NaNs the loop.

    Direct regression of the CI failure, independent of HoroPCA.
    """
    c, m = 1.0, 32
    manifold = Hyperboloid(dtype=jnp.float64)
    pts_MA = _points_with_extreme(81, _D, c, m, extreme_at=0)

    mean_A = frechet_mean(pts_MA, manifold, c)

    assert bool(jnp.all(jnp.isfinite(mean_A))), f"frechet_mean is not finite: {mean_A}"
    assert float(mean_A[0]) > 0.0, "frechet_mean not on the upper sheet"
    resid, tol = abs(_lorentz_sq(mean_A) + 1.0 / c), _sheet_tol(mean_A)
    assert resid < tol, f"frechet_mean off the sheet by {resid:.3e} (tol {tol:.1e})"


# ---------------------------------------------------------------------------------------
# 11. form="gemm": the O(N*M)-memory literal normalizer, and the unchanged default
# ---------------------------------------------------------------------------------------


def _variance_midpoint_before_gemm(points, weights, c, eps=1e-7):
    """Verbatim body of ``lorentz_midpoint`` before the ``form`` option existed (the default path)."""
    h_NA = jnp.einsum("...nm,...ma->...na", weights, points, precision=MATMUL_PRECISION)
    time_M = points[..., 0]
    velocity_MD = points[..., 1:] / time_M[..., None]
    time_N = h_NA[..., 0]
    safe_time_N = jnp.where(time_N != 0, time_N, 1.0)
    mean_ND = h_NA[..., 1:] / safe_time_N[..., None]
    dev_sq_NM = jnp.sum((velocity_MD[..., None, :, :] - mean_ND[..., :, None, :]) ** 2, axis=-1)
    terms_NM = 1.0 / time_M[..., None, :] + c * time_M[..., None, :] * dev_sq_NM
    weighted_N = jnp.einsum("...nm,...nm->...n", weights, terms_NM, precision=MATMUL_PRECISION)
    neg_c_mink_N1 = (time_N * weighted_N)[..., None]
    denom_N1 = jnp.sqrt(floor_at(jnp.abs(neg_c_mink_N1), eps))
    z_NA = h_NA / denom_N1
    return spatial_to_hyperboloid(z_NA[..., 1:], c_in=c, c_out=c, eps=eps)


def _mixed_cloud_and_weights(seed, a, c, m=16, n=4, d=32, temperature=1.0):
    """Mixed cloud (spread 0.3 in radius and direction) and softmax rows of ``temperature * N(0,1)``."""
    pts_MA = _angular_cloud(seed, m, a, c, d, sigma_rad=0.3, sigma_a=0.3)
    scores_NM = temperature * jax.random.normal(jax.random.PRNGKey(900 + seed), (n, m), dtype=jnp.float64)
    return pts_MA, jax.nn.softmax(scores_NM, axis=-1)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lorentz_midpoint_default_form_is_bitwise_unchanged(dtype):
    """The default and ``form="variance"`` reproduce the pre-``form`` body bit for bit."""
    pts_MA, w_NM = _mixed_cloud_and_weights(3, 5.0, 0.5)
    pts_MA, w_NM = pts_MA.astype(dtype), w_NM.astype(dtype)
    before_NA = _variance_midpoint_before_gemm(pts_MA, w_NM, 0.5)
    np.testing.assert_array_equal(np.asarray(lorentz_midpoint(pts_MA, w_NM, 0.5)), np.asarray(before_NA))
    np.testing.assert_array_equal(np.asarray(lorentz_midpoint(pts_MA, w_NM, 0.5, form="variance")), np.asarray(before_NA))


def test_lorentz_midpoint_rejects_unknown_form():
    pts_MA, w_NM = _mixed_cloud_and_weights(0, 1.0, 1.0)
    with pytest.raises(ValueError, match="form"):
        lorentz_midpoint(pts_MA, w_NM, 1.0, form="clamp")


@pytest.mark.parametrize("temperature", [1.0, 30.0], ids=["soft", "peaked"])
@pytest.mark.parametrize("a", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("c", [0.5, 1.0])
def test_lorentz_midpoint_gemm_matches_variance(c, a, temperature):
    """``form="gemm"`` agrees with the variance form at ``a <= 4`` and lands on the sheet.

    Reference: the float64 variance form. Peaked rows (one key takes ~all the weight) are the
    gemm form's worst case, ``-c<h,h>_L ~ 1``, where it loses ``eps*cosh^2(a)`` relative
    accuracy: 8.9e-5 in float32 at ``a = 4``. Measured worst geodesic error over the cells
    (``logs/2026-09-30_helm-centroid/accuracy_probe.out``, c = 1): float64 1.8e-13, float32
    1.2e-4. Bounds: 1e-11 (float64) and 5e-4 (float32).
    """
    for seed in _SEEDS:
        pts64_MA, w64_NM = _mixed_cloud_and_weights(seed, a, c, temperature=temperature)
        truth_NA = lorentz_midpoint(pts64_MA, w64_NM, c)

        gemm64_NA = lorentz_midpoint(pts64_MA, w64_NM, c, form="gemm")
        err64 = _geodesic_err(gemm64_NA, truth_NA, c)
        assert err64 < 1e-11, f"seed {seed}: float64 gemm midpoint {err64:.2e} geodesic from the variance one"

        gemm32_NA = lorentz_midpoint(pts64_MA.astype(jnp.float32), w64_NM.astype(jnp.float32), c, form="gemm")
        assert gemm32_NA.dtype == jnp.float32
        err32 = _geodesic_err(gemm32_NA, truth_NA, c)
        assert err32 < 5e-4, f"seed {seed}: float32 gemm midpoint {err32:.2e} geodesic from the float64 variance one"

        for z_A in gemm64_NA:
            resid, tol = abs(_lorentz_sq(z_A) + 1.0 / c), _sheet_tol(z_A)
            assert resid < tol, f"seed {seed}: gemm midpoint off the sheet by {resid:.3e} (tol {tol:.1e})"


def test_lorentz_midpoint_gemm_gradient_matches_finite_differences():
    """Float64 ``jax.test_util.check_grads`` (forward and reverse, order 2) at a generic point.

    Points and weights both vary; the finite differences step off the sheet, where the gemm
    normalizer is still smooth (``h`` stays timelike).
    """
    c = 0.7
    pts_MA, w_NM = _mixed_cloud_and_weights(5, 1.5, c, m=5, n=3, d=4)

    def fn(pts_MA, w_NM):
        return lorentz_midpoint(pts_MA, w_NM, c, form="gemm")

    check_grads(fn, (pts_MA, w_NM), order=2, modes=("fwd", "rev"), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("form", ["gemm", "variance"])
def test_lorentz_midpoint_degenerate_clouds_return_the_point(form):
    """A single point, and M coincident points under uniform or softmax weights, return that point."""
    c = 0.5
    u_D = _spread_directions(jax.random.PRNGKey(7), jnp.eye(6, dtype=jnp.float64)[0], (), 0.4)
    x_A = _polar_points(jnp.asarray(2.5, dtype=jnp.float64), u_D, c)

    single_NA = lorentz_midpoint(x_A[None], jnp.ones((1, 1), dtype=jnp.float64), c, form=form)
    assert _geodesic_err(single_NA, x_A[None], c) < 1e-12

    m = 8
    same_MA = jnp.broadcast_to(x_A, (m, x_A.shape[0]))
    uniform_NM = jnp.full((1, m), 1.0 / m, dtype=jnp.float64)
    softmax_NM = _softmax_weights(11, 3, m)
    for w_NM in (uniform_NM, softmax_NM):
        out_NA = lorentz_midpoint(same_MA, w_NM, c, form=form)
        assert _geodesic_err(out_NA, jnp.broadcast_to(x_A, out_NA.shape), c) < 1e-12


# ---------------------------------------------------------------------------------------
# 12. form="gemm": the exact lower bound T * sum_m w_m / t_m as a floor on -c<h,h>_L
# ---------------------------------------------------------------------------------------


def _gemm_midpoint_before_floor(points, weights, c, eps=1e-7):
    """Verbatim ``form="gemm"`` body of ``lorentz_midpoint`` before the floor (v1.6.0)."""
    c = jnp.asarray(c, dtype=points.dtype)
    h_NA = jnp.einsum("...nm,...ma->...na", weights, points, precision=MATMUL_PRECISION)
    neg_c_mink_N1 = c * (h_NA[..., :1] ** 2 - jnp.sum(h_NA[..., 1:] ** 2, axis=-1, keepdims=True))
    denom_N1 = jnp.sqrt(floor_at(jnp.abs(neg_c_mink_N1), eps))
    z_NA = h_NA / denom_N1
    return spatial_to_hyperboloid(z_NA[..., 1:], c_in=c, c_out=c, eps=eps)


def _gemm_value_and_bound(points, weights, c):
    """The unfloored ``-c<h,h>_L`` of the GEMM form and its lower bound ``T * sum_m w_m / t_m``, per row."""
    c = jnp.asarray(c, dtype=points.dtype)
    h_NA = jnp.einsum("...nm,...ma->...na", weights, points, precision=MATMUL_PRECISION)
    gemm_N = c * (h_NA[..., 0] ** 2 - jnp.sum(h_NA[..., 1:] ** 2, axis=-1))
    bound_N = h_NA[..., 0] * jnp.einsum("...nm,...m->...n", weights, 1.0 / points[..., 0], precision=MATMUL_PRECISION)
    return gemm_N, bound_N


@pytest.mark.parametrize("m", [1, 2, 3, 9])
@pytest.mark.parametrize("d", [1, 3, 6])
def test_lorentz_midpoint_gemm_floor_identity_exact(m, d):
    """``-c<h,h>_L = T * sum_m w_m (1/t_m + c t_m |z_m - zbar|^2)`` exactly, so ``>= T * sum_m w_m / t_m`` for ``w >= 0``.

    Rational sheet points of curvature ``c = 1/q^2``, Klein coordinates ``z_m = s_m / t_m``,
    ``T = sum_m w_m t_m``, ``zbar = h_s / T``. Equality with the bound holds for coincident points.
    For signed weights the identity still holds but the bound does not (checked to occur), which is
    why the floor applies only to rows with non-negative weights.
    """
    rnd = random.Random(27182 + 100 * m + d)
    signed_violations = 0
    for trial in range(15):
        q = Fraction(rnd.randint(1, 5), rnd.randint(1, 5))
        c = 1 / (q * q)
        pts = [_rational_sheet_point(rnd, d, q) for _ in range(m)]
        if trial == 0:
            pts = [pts[0]] * m  # coincident points
        signed = trial % 3 == 2
        weights = [_rational_weight(rnd) if signed else abs(_rational_weight(rnd)) for _ in range(m)]
        h = [sum(w * p[i] for w, p in zip(weights, pts, strict=True)) for i in range(d + 1)]
        big_t = h[0]
        if big_t == 0:
            continue
        gemm = -c * _mink(h, h)
        zbar = [hi / big_t for hi in h[1:]]
        spread = sum(
            w * (1 / p[0] + c * p[0] * sum((p[1 + k] / p[0] - zbar[k]) ** 2 for k in range(d)))
            for w, p in zip(weights, pts, strict=True)
        )
        assert gemm == big_t * spread, f"d={d}, m={m}: identity fails"
        bound = big_t * sum(w / p[0] for w, p in zip(weights, pts, strict=True))
        if not signed:
            assert gemm >= bound, f"d={d}, m={m}: bound exceeds -c<h,h>_L for non-negative weights"
            if trial == 0:
                assert gemm == bound
        else:
            signed_violations += int(gemm < bound)
    if m >= 2:
        assert signed_violations > 0, "no signed-weight case where the bound fails; the test lost its point"


@pytest.mark.parametrize("weights", ["one_hot", "uniform", "softmax"])
@pytest.mark.parametrize("k", [12, 14])
def test_lorentz_midpoint_gemm_float32_light_cone_point_keeps_the_centroid(weights, k):
    """A float32 point stored on the light cone no longer throws the gemm centroid off.

    ``s = (2^k, 0, ...)`` at ``c = 1`` (scaled radius 9.0 and 10.4): its float32 time coordinate rounds
    to exactly ``2^k``, so the stored ``-c<h,h>_L`` of any combination of copies is exactly 0 and the
    unfloored gemm form normalizes by ``sqrt(eps)``, returning a point at scaled radius ~17 to ~18.6
    instead of 9 or 10.4. The floor ``T * sum_m w_m / t_m`` equals ``(sum w)^2``, the exact value for
    coincident points, so the result is the point itself. Reference: the float64 variance form of the
    float64 point. Fails on v1.6.0 (geodesic error ~8).
    """
    c, m, d = 1.0, 8, 5
    s_D = jnp.zeros(d, dtype=jnp.float64).at[0].set(2.0**k)
    pts64_MA = spatial_to_hyperboloid(jnp.broadcast_to(s_D, (m, d)), c, c)
    pts32_MA = spatial_to_hyperboloid(pts64_MA[..., 1:].astype(jnp.float32), c, c)  # the float32 lift itself
    assert float(pts32_MA[0, 0]) == 2.0**k, "the float32 time coordinate is no longer on the light cone"
    if weights == "one_hot":
        w64_NM = jnp.eye(m, dtype=jnp.float64)[:3]
    elif weights == "uniform":
        w64_NM = jnp.full((1, m), 1.0 / m, dtype=jnp.float64)
    else:
        w64_NM = _softmax_weights(5, 3, m)
    truth_NA = lorentz_midpoint(pts64_MA, w64_NM, c)
    got_NA = lorentz_midpoint(pts32_MA, w64_NM.astype(jnp.float32), c, form="gemm")
    assert got_NA.dtype == jnp.float32
    err = _geodesic_err(got_NA, truth_NA, c)
    assert err < 1e-3, f"float32 gemm midpoint {err:.2e} geodesic from the float64 variance one"


@pytest.mark.parametrize("a", [8.0, 10.0, 12.0])
@pytest.mark.parametrize("shape", ["coincident", "radial"])
def test_lorentz_midpoint_gemm_floor_repairs_far_rows_and_changes_nothing_else(a, shape):
    """Float32 far clusters: each row is either v1.6.0's value bit for bit, or floored and as accurate as the variance form.

    64 rows, each a cluster of 16 points (D = 32, c = 1) at scaled radius ``a``: coincident, or on one
    ray with radii spread 0.3. Softmax weights. Where the gemm value of ``-c<h,h>_L`` rounds below its
    exact lower bound ``T * sum_m w_m / t_m``, the floor takes over. For these clusters the bound misses
    at most a ~5e-7 share of the true value (the bound holds the radial spread, not an angular one), so a
    floored row lands within twice the float32 variance form's own error of the float64 result (measured:
    at most 1.57x, errors up to 9.7e-3 at ``a = 12``), where v1.6.0 was off by up to 8.2 on the same rows
    (``logs/2026-12-04_v1.7/L-mid/population_margin.out``). Rows whose gemm value is not below the bound
    are unchanged bit for bit. Fails on v1.6.0: no row is floored.
    """
    c, rows, m, d = 1.0, 64, 16, 32
    k_dir, k_rad, k_w = jax.random.split(jax.random.PRNGKey(int(a) + (100 if shape == "radial" else 0)), 3)
    base_RD = jax.random.normal(k_dir, (rows, d), dtype=jnp.float64)
    base_RD = base_RD / jnp.linalg.norm(base_RD, axis=-1, keepdims=True)
    a_RM = a + (0.3 if shape == "radial" else 0.0) * jax.random.normal(k_rad, (rows, m), dtype=jnp.float64)
    pts64_RMA = _polar_points(a_RM, jnp.broadcast_to(base_RD[:, None, :], (rows, m, d)), c)
    w64_R1M = jax.nn.softmax(jax.random.normal(k_w, (rows, 1, m), dtype=jnp.float64), axis=-1)
    pts32_RMA, w32_R1M = pts64_RMA.astype(jnp.float32), w64_R1M.astype(jnp.float32)

    truth_RA = lorentz_midpoint(pts64_RMA, w64_R1M, c)[:, 0]
    got_RA = np.asarray(lorentz_midpoint(pts32_RMA, w32_R1M, c, form="gemm")[:, 0])
    before_RA = np.asarray(_gemm_midpoint_before_floor(pts32_RMA, w32_R1M, c)[:, 0])
    variance_RA = lorentz_midpoint(pts32_RMA, w32_R1M, c)[:, 0]
    gemm_R1, bound_R1 = _gemm_value_and_bound(pts32_RMA, w32_R1M, c)
    below_R = np.asarray(gemm_R1 < bound_R1)[:, 0]
    floored_R = np.any(got_RA != before_RA, axis=-1)

    np.testing.assert_array_equal(got_RA[~below_R], before_RA[~below_R])
    assert not np.any(floored_R & ~below_R)
    assert floored_R.sum() >= 10, f"only {floored_R.sum()} of {rows} rows floored"
    for r in np.flatnonzero(floored_R):
        err, err_var = _geodesic_err(got_RA[r], truth_RA[r], c), _geodesic_err(variance_RA[r], truth_RA[r], c)
        assert err < 2 * max(err_var, 1e-6), f"row {r}: floored {err:.2e}, float32 variance form {err_var:.2e} geodesic"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lorentz_midpoint_gemm_unchanged_where_the_floor_does_not_bind(dtype):
    """Where the gemm value is above the bound, values and gradients are v1.6.0's bit for bit (eager and jit).

    Inputs of ``test_lorentz_midpoint_gemm_matches_variance`` and a batched case; the floor binds
    nowhere there (asserted).
    """
    cases = [(*_mixed_cloud_and_weights(seed, a, c), c) for seed, a, c in [(3, 5.0, 0.5), (0, 1.0, 1.0), (2, 4.0, 1.0)]]
    pts_MA, w_NM = _mixed_cloud_and_weights(7, 3.0, 1.0, m=16, n=3)
    lead_w = jnp.linspace(0.5, 1.5, 6, dtype=jnp.float64).reshape(2, 3, 1, 1)
    cases.append((jnp.broadcast_to(pts_MA, (2, 3, *pts_MA.shape)), jnp.broadcast_to(w_NM, (2, 3, *w_NM.shape)) * lead_w, 1.0))
    for pts, w, c in cases:
        pts, w = pts.astype(dtype), w.astype(dtype)
        gemm, bound = _gemm_value_and_bound(pts, w, c)
        assert bool(jnp.all(gemm >= bound)), "the floor binds here; pick another input"

        def new(p, w, c=c):
            return lorentz_midpoint(p, w, c, form="gemm")

        def old(p, w, c=c):
            return _gemm_midpoint_before_floor(p, w, c)

        def loss(fn):
            return lambda p_, w_: jnp.sum(fn(p_, w_)[..., 1:] ** 2)

        for wrap in (lambda f: f, jax.jit):
            np.testing.assert_array_equal(np.asarray(wrap(new)(pts, w)), np.asarray(wrap(old)(pts, w)))
            g_new = wrap(jax.grad(loss(new), argnums=(0, 1)))(pts, w)
            g_old = wrap(jax.grad(loss(old), argnums=(0, 1)))(pts, w)
            for a_, b_ in zip(g_new, g_old, strict=True):
                np.testing.assert_array_equal(np.asarray(a_), np.asarray(b_))


def test_lorentz_midpoint_gemm_floor_skips_signed_weight_rows_and_nonpositive_c():
    """The bound holds only for non-negative weights and ``c > 0``; elsewhere the value is v1.6.0's bit for bit.

    Two points at scaled radius 3, 0.5 apart, with weights ``(1, -0.5)``: ``-c<h,h>_L = 1.25 - cosh(0.5)
    = 0.12`` lies below ``T * sum_m w_m / t_m = 0.25``, so a floor would move it. In float32 that row
    sits next to a non-negative row on light-cone copies, which is floored in the same call. At
    ``c = 0`` and ``c < 0`` nothing is floored (the result there is v1.6.0's, non-finite at ``c = 0``).
    """
    c = 1.0
    angle = 0.5 / float(np.sinh(3.0))  # chord 0.5 at radius 3 (to first order)
    u_MD = jnp.array([[1.0, 0.0, 0.0, 0.0], [np.cos(angle), np.sin(angle), 0.0, 0.0]], dtype=jnp.float64)
    pts64_MA = _polar_points(jnp.full((2,), 3.0, dtype=jnp.float64), u_MD, c)
    w64_NM = jnp.array([[1.0, -0.5]], dtype=jnp.float64)
    gemm, bound = _gemm_value_and_bound(pts64_MA, w64_NM, c)
    assert float(gemm[0]) < float(bound[0]), "the signed row no longer lies below the bound; the test lost its point"
    np.testing.assert_array_equal(
        np.asarray(lorentz_midpoint(pts64_MA, w64_NM, c, form="gemm")),
        np.asarray(_gemm_midpoint_before_floor(pts64_MA, w64_NM, c)),
    )

    pts32_MA = spatial_to_hyperboloid(jnp.zeros((2, 4), dtype=jnp.float32).at[:, 0].set(4096.0), c, c)
    w32_NM = jnp.array([[1.0, -0.5], [0.5, 0.5]], dtype=jnp.float32)
    got_NA = np.asarray(lorentz_midpoint(pts32_MA, w32_NM, c, form="gemm"))
    before_NA = np.asarray(_gemm_midpoint_before_floor(pts32_MA, w32_NM, c))
    np.testing.assert_array_equal(got_NA[0], before_NA[0])
    assert not np.array_equal(got_NA[1], before_NA[1]), "the non-negative light-cone row was not floored"
    np.testing.assert_allclose(got_NA[1, 1:], [4096.0, 0.0, 0.0, 0.0])

    for c_bad in (0.0, -0.5):
        np.testing.assert_array_equal(
            np.asarray(lorentz_midpoint(pts32_MA, w32_NM, c_bad, form="gemm")),
            np.asarray(_gemm_midpoint_before_floor(pts32_MA, w32_NM, c_bad)),
        )


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
@pytest.mark.parametrize("a", [8.0, 10.0])
def test_lorentz_midpoint_gemm_floor_keeps_the_curvature_derivative(a, c):
    """Float32 far coincident clusters lifted with ``spatial_to_hyperboloid(s, c)``: ``d/dc`` is right where the floor binds.

    The midpoint of coincident points is the point itself, so its spatial part is ``s`` at every ``c``
    and the true ``d/dc`` of ``G . midpoint_s`` is 0 (reference: the float64 variance form at the float32
    inputs). Flooring ``-c<h,h>_L`` itself left its explicit ``c``-derivative ``h_0^2 - |h_s|^2`` at the
    rounded GEMM value, so ``d/dc`` was off by ~``(gemm - bound)/c``: 0.07 at ``a = 8`` and 4.5 at
    ``a = 10`` in units of ``|G| |s| / c`` (v1.6.0: 0.2 and 0.3). Flooring the ``c``-free factor gives
    ~3e-8. ``logs/2026-12-04_v1.7/L-mid/review_floor1_cderiv*.out``. At ``c`` = 0.3 and 2.5 the error is at most
    4.2e-7 (``logs/2026-12-04_v1.7/merge1/probe_cderiv_over_c.out``).
    """
    m, d = 4, 8
    g_D = jnp.asarray(np.random.default_rng(5).standard_normal(d))

    def loss(form, dtype):
        def f(s_MD, w_M, c_):
            out_A = lorentz_midpoint(spatial_to_hyperboloid(s_MD, c_, c_), w_M[None], c_, form=form)[0]
            return jnp.dot(g_D.astype(dtype), out_A[1:])

        return f

    binding = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        u_D = rng.standard_normal(d)
        u_D /= np.linalg.norm(u_D)
        s32_MD = jnp.asarray(np.tile(np.sinh(a) / np.sqrt(c) * u_D, (m, 1)), jnp.float32)
        w32_M = jnp.asarray(rng.dirichlet(np.ones(m)), jnp.float32)
        gemm, bound = _gemm_value_and_bound(spatial_to_hyperboloid(s32_MD, c, c), w32_M[None], c)
        if not bool(gemm[0] < bound[0]):
            continue
        binding += 1
        truth = float(
            jax.grad(loss("variance", jnp.float64), argnums=2)(s32_MD.astype(jnp.float64), w32_M.astype(jnp.float64), c)
        )
        got = float(jax.grad(loss("gemm", jnp.float32), argnums=2)(s32_MD, w32_M, jnp.float32(c)))
        scale = float(jnp.linalg.norm(g_D)) * float(jnp.linalg.norm(s32_MD[0])) / c
        assert abs(got - truth) < 1e-4 * scale, f"seed {seed}: d/dc {got:.3e}, float64 variance form {truth:.3e}"
    assert binding >= 2, f"the floor binds in only {binding} of 12 clusters; the test lost its point"


@pytest.mark.parametrize("form", ["variance", "gemm"])
def test_lorentz_midpoint_non_finite_input_stays_non_finite(form):
    """An ``inf`` or NaN time coordinate, or a NaN weight, gives a non-finite midpoint (no silent finite point).

    Before 1.7.0 ``form="gemm"`` mapped an ``inf`` time coordinate with a finite spatial part to the origin.
    """
    pts_MA = spatial_to_hyperboloid(jnp.array([[0.3, -0.2], [1.0, 0.5], [0.1, 0.9]], dtype=jnp.float32), 1.0, 1.0)
    w_NM = jnp.array([[0.2, 0.3, 0.5]], dtype=jnp.float32)
    for bad_MA, bad_NM in (
        (pts_MA.at[1, 0].set(jnp.inf), w_NM),
        (pts_MA.at[2, 0].set(jnp.nan), w_NM),
        (pts_MA, w_NM.at[0, 0].set(jnp.nan)),
    ):
        out_NA = lorentz_midpoint(bad_MA, bad_NM, 1.0, form=form)
        assert not bool(jnp.all(jnp.isfinite(out_NA))), f"finite output {out_NA} from a non-finite input"
        out_jit_NA = jax.jit(lambda p, w: lorentz_midpoint(p, w, 1.0, form=form))(bad_MA, bad_NM)
        assert not bool(jnp.all(jnp.isfinite(out_jit_NA))), f"finite output {out_jit_NA} under jit"


def _blocked_case(dtype):
    """Points (2, 3, M, A) and weights (3, N, M): broadcast leading dims (2, 3), N = 7 rows, spread cloud near a = 3."""
    m, n, d, c = 5, 7, 4, 0.7
    k_p, k_w = jax.random.split(jax.random.PRNGKey(5))
    spatial_LMD = jax.random.normal(k_p, (2, 3, m, d), dtype=jnp.float64) * 3.0
    pts_LMA = spatial_to_hyperboloid(spatial_LMD, c, c).astype(dtype)
    w_HNM = jax.nn.softmax(jax.random.normal(k_w, (3, n, m), dtype=jnp.float64), axis=-1).astype(dtype)
    return pts_LMA, w_HNM, jnp.asarray(c, dtype)


def _uses_scan(fn, *args):
    # a fresh lambda: make_jaxpr caches traces per function, and the budget is read at trace time
    return "scan" in str(jax.make_jaxpr(lambda *a: fn(*a))(*args))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lorentz_midpoint_variance_blocks_match_dense(dtype, monkeypatch):
    """The row-blocked variance form (above ``_MIDPOINT_VARIANCE_BUDGET``) equals the dense one to rounding.

    Budget lowered to 2 rows per block (7 rows: three blocks and a remainder row), broadcast leading dims
    (2, 3) from points (2, 3, M, A) and weights (3, N, M). Values; gradients in points, weights and c; second
    derivatives (reverse over reverse in the points, and the mixed points-c one), each under jit; and the whole
    function under vmap.
    """
    pts_LMA, w_HNM, c = _blocked_case(dtype)
    rtol = 2e-6 if dtype == jnp.float32 else 1e-13
    tangent_LMA = jnp.full_like(pts_LMA, 0.1)

    def loss(p, w, c_):
        return jnp.sum(lorentz_midpoint(p, w, c_)[..., 1:] ** 2)

    def all_outputs():
        # Fresh callables throughout: jit caches traces per function, and the budget is read at trace time.
        value = jax.jit(lambda p, w, c_: lorentz_midpoint(p, w, c_))(pts_LMA, w_HNM, c)
        grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(pts_LMA, w_HNM, c)
        directional = lambda p, c_: jnp.vdot(jax.grad(loss)(p, w_HNM, c_), tangent_LMA)  # noqa: E731
        second = jax.jit(jax.grad(directional, argnums=(0, 1)))(pts_LMA, c)
        directional_w = lambda p, w: jnp.vdot(jax.grad(loss, argnums=1)(p, w, c), tangent_HNM)  # noqa: E731
        second_w = jax.jit(jax.grad(directional_w, argnums=(0, 1)))(pts_LMA, w_HNM)
        stacked = jnp.stack([pts_LMA, pts_LMA * 1.01])
        mapped = jax.jit(jax.vmap(lorentz_midpoint, in_axes=(0, None, None)))(stacked, w_HNM, c)
        return (value, *grads, *second, *second_w, mapped)

    tangent_HNM = jnp.linspace(-0.1, 0.1, w_HNM.size, dtype=dtype).reshape(w_HNM.shape)
    per_row = 2 * 3 * pts_LMA.shape[-2] * (pts_LMA.shape[-1] - 1)
    dense = all_outputs()
    assert not _uses_scan(lorentz_midpoint, pts_LMA, w_HNM, c)
    monkeypatch.setattr(hyperboloid_core, "_MIDPOINT_VARIANCE_BUDGET", 2 * per_row)
    assert _uses_scan(lorentz_midpoint, pts_LMA, w_HNM, c)
    blocked = all_outputs()
    names = (
        "value",
        "d/dpoints",
        "d/dweights",
        "d/dc",
        "d2/dpoints2",
        "d2/dpoints dc",
        "d2/dweights dpoints",
        "d2/dweights2",
        "vmap",
    )
    for name, got, want in zip(names, blocked, dense, strict=True):
        np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * float(jnp.max(jnp.abs(want))), err_msg=name)


@pytest.mark.parametrize("c", [0.7, 1e-6])
def test_lorentz_midpoint_variance_blocks_match_finite_differences(c, monkeypatch):
    """Float64 blocked path against central finite differences, independent of the dense code.

    Points lifted from fixed spatial parts at the call's ``c`` (so ``c`` reaches them as in
    ``LearnableCurvature`` use), one direction that moves spatial parts, weights and ``c`` together.
    First derivative against a central difference of the loss, second against a central difference
    of the autodiff first derivative, at ``c = 0.7`` and near the ``c -> 0+`` end.
    """
    spatial_LMD = jax.random.normal(jax.random.PRNGKey(5), (2, 3, 5, 4), dtype=jnp.float64)
    _, w_HNM, _ = _blocked_case(jnp.float64)
    k_s, k_w = jax.random.split(jax.random.PRNGKey(9))
    dir_s = jax.random.normal(k_s, spatial_LMD.shape, dtype=jnp.float64)
    dir_w = 0.1 * jax.random.normal(k_w, w_HNM.shape, dtype=jnp.float64)
    dir_c = 0.3 * c

    def along(t):
        c_t = c + t * dir_c
        pts = spatial_to_hyperboloid(spatial_LMD + t * dir_s, c_t, c_t)
        return jnp.sum(lorentz_midpoint(pts, w_HNM + t * dir_w, c_t)[..., 1:] ** 2)

    monkeypatch.setattr(hyperboloid_core, "_MIDPOINT_VARIANCE_BUDGET", 2 * 2 * 3 * 5 * 4)  # 2 rows per block
    assert _uses_scan(along, jnp.float64(0.0))
    first = jax.jit(jax.grad(along))
    second = jax.jit(jax.grad(jax.grad(along)))
    h = 1e-5
    fd_first = (along(h) - along(-h)) / (2 * h)
    fd_second = (first(h) - first(-h)) / (2 * h)
    np.testing.assert_allclose(float(first(0.0)), float(fd_first), rtol=1e-7)
    np.testing.assert_allclose(float(second(0.0)), float(fd_second), rtol=1e-6)


def test_lorentz_midpoint_single_row_never_blocks(monkeypatch):
    """N = 1 (batch means, head averages) stays on the dense path bit for bit, whatever the budget."""
    pts_LMA, w_HNM, c = _blocked_case(jnp.float32)
    w_H1M = w_HNM[:, :1]
    dense_LNA = np.asarray(lorentz_midpoint(pts_LMA, w_H1M, c))
    monkeypatch.setattr(hyperboloid_core, "_MIDPOINT_VARIANCE_BUDGET", 1)
    assert not _uses_scan(lorentz_midpoint, pts_LMA, w_H1M, c)
    np.testing.assert_array_equal(np.asarray(lorentz_midpoint(pts_LMA, w_H1M, c)), dense_LNA)
