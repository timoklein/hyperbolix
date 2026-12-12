"""The Poincaré weighted gyromidpoint of a row with a tiny positive total weight.

The midpoint ``mu_n = A_n / (D_n + S_n)`` does not depend on the common scale of a row's weights
(``A_n``, ``D_n`` and ``S_n`` are all linear in it). Up to 2.0 the empty-row guard replaced every
denominator ``|D_n| < 1e-6`` by 1, so a row of total weight below about 1e-6 got a midpoint near the
origin (2e-7 instead of 0.24). Only an exactly empty row is special now.

Dimension key:
  M: points     N: midpoints (weight rows)     C: coordinates     K: segments
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Poincare
from hyperbolix.nn import poincare_midpoint, poincare_weighted_midpoint
from hyperbolix.nn.poincare_batchnorm import _poincare_pair_midpoint, _poincare_segment_midpoint

C_CURV = 0.7
FORMS = ["variance", "gemm"]


def _assert_within_ulp(got, want, ulps: int) -> None:
    """``got`` and ``want`` differ by at most ``ulps`` units in the last place of ``want``, entry by entry."""
    got, want = np.asarray(got), np.asarray(want)
    excess = np.abs(got - want) / np.spacing(np.abs(want))
    assert np.all(excess <= ulps), float(np.max(excess))


def _points(dtype, num_points=6, dim=5, seed=0) -> jax.Array:
    """Ball points out to scaled radius ~2 (moderate, so float32 holds them to ~1e-7)."""
    rng = np.random.default_rng(seed)
    v_MC = rng.standard_normal((num_points, dim)) * 0.6
    manifold = Poincare(dtype=jnp.float64)
    return jax.vmap(manifold.expmap_0, in_axes=(0, None))(jnp.asarray(v_MC), C_CURV).astype(dtype)


def _unit_weights(num_rows=3, num_points=6, seed=1) -> np.ndarray:
    """Positive weight rows of total weight 1."""
    w_NM = np.random.default_rng(seed).uniform(0.1, 1.0, (num_rows, num_points))
    return w_NM / w_NM.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("scale", [3e-7, 1e-9, 1e-12])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_tiny_total_weight_gives_the_midpoint(dtype, scale, form):
    """A row of total weight ``scale`` has the midpoint of the same row at total weight 1.

    Oracle: the float64 ``"variance"`` midpoint at total weight 1. float32 holds it to 2e-6 (the
    unit-weight float32 result's own error is ~3e-7); before the fix the float32 and float64 results
    at weight 3e-7 were near the origin (error ~0.3).
    """
    points_MC = _points(dtype)
    w_NM = _unit_weights()
    oracle_NC = poincare_weighted_midpoint(_points(jnp.float64), jnp.asarray(w_NM), C_CURV)
    mid_NC = poincare_weighted_midpoint(points_MC, jnp.asarray(scale * w_NM, dtype), C_CURV, centroid_form=form)
    tol = 2e-6 if dtype == jnp.float32 else 1e-12
    err = float(jnp.max(jnp.abs(mid_NC.astype(jnp.float64) - oracle_NC)))
    assert err < tol, (err, float(jnp.max(jnp.abs(oracle_NC))))


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_empty_row_still_maps_to_the_origin(dtype, form):
    """An all-zero row keeps its defined result (the origin) with finite derivatives; the other rows are
    unaffected by it.

    Comparing against a same-shape 3-row batch with an ordinary 3rd row tests bit-exact row isolation under
    the same compiled kernel on both CPU and GPU (on GPU, XLA compiles different float32 ``"variance"``
    reduction trees for ``N = 3`` vs ``N = 2``, differing by up to 4 ulp even for all-ordinary rows). On CPU the
    2-row batch alone is compared too, to 8 ulp: it is another compiled kernel, bit-equal on a Xeon Silver 4214R
    and 1 to 2 ulp off in float32 on GitHub's x86-64 runners (first CI run of this file, 2026-12-12).
    """
    points_MC = _points(dtype)
    w_ord_NM = _unit_weights(3)
    w_NM = jnp.asarray(np.concatenate([w_ord_NM[:2], np.zeros((1, 6))]), dtype)
    mid_NC = poincare_weighted_midpoint(points_MC, w_NM, C_CURV, centroid_form=form)
    assert jnp.all(mid_NC[2] == 0.0)
    ord_NC = poincare_weighted_midpoint(points_MC, jnp.asarray(w_ord_NM, dtype), C_CURV, centroid_form=form)
    np.testing.assert_array_equal(np.asarray(mid_NC[:2]), np.asarray(ord_NC[:2]))
    if jax.default_backend() == "cpu":
        alone_NC = poincare_weighted_midpoint(points_MC, w_NM[:2], C_CURV, centroid_form=form)
        _assert_within_ulp(mid_NC[:2], alone_NC, 8)

    def f(p, w):
        return jnp.sum(poincare_weighted_midpoint(p, w, C_CURV, centroid_form=form)[2])

    g_points, g_weights = jax.grad(f, argnums=(0, 1))(points_MC, w_NM)
    assert jnp.all(jnp.isfinite(g_points)) and jnp.all(jnp.isfinite(g_weights))
    # The empty row is the origin whatever the points are: no derivative in them.
    assert jnp.all(g_points == 0.0)


def _central_difference(f, x, direction, h):
    return (f(x + h * direction) - f(x - h * direction)) / (2 * h)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("total_weight", [2e-7, 5e-7, 1e-6, 2e-6])
def test_derivatives_at_the_old_guard_boundary_f64(total_weight, form):
    """float64: first derivatives in the weights, the points and ``c`` against central finite differences,
    for rows whose denominator ``D`` lies on both sides of the old guard (``D`` is 1.7 to 2.6 times the
    total weight here, so 2e-7 to 2e-6 straddles 1e-6). The old guard's derivatives were consistent with
    its (wrong) values, so this test guards the derivatives of the fix, not the old bug.
    """
    points_MC = _points(jnp.float64)
    w_NM = jnp.asarray(total_weight * _unit_weights())
    rng = np.random.default_rng(7)
    probe_NC = jnp.asarray(rng.standard_normal((3, 5)))

    def f(p, w, c):
        return jnp.sum(probe_NC * poincare_weighted_midpoint(p, w, c, centroid_form=form))

    g_p, g_w, g_c = jax.grad(f, argnums=(0, 1, 2))(points_MC, w_NM, C_CURV)
    dw = jnp.asarray(rng.uniform(-1.0, 1.0, w_NM.shape)) * total_weight
    dp = jnp.asarray(rng.standard_normal(points_MC.shape)) * 0.1
    fd_w = _central_difference(lambda w: f(points_MC, w, C_CURV), w_NM, dw, 1e-4)
    fd_p = _central_difference(lambda p: f(p, w_NM, C_CURV), points_MC, dp, 1e-4)
    fd_c = _central_difference(lambda c: f(points_MC, w_NM, c), C_CURV, 1.0, 1e-5)
    np.testing.assert_allclose(float(jnp.sum(g_w * dw)), float(fd_w), rtol=1e-6)
    np.testing.assert_allclose(float(jnp.sum(g_p * dp)), float(fd_p), rtol=1e-6)
    np.testing.assert_allclose(float(g_c), float(fd_c), rtol=1e-6)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("total_weight", [1e-20, 1e-25, 1e-30])
def test_float32_tiny_total_weight_derivatives_match_float64(total_weight, form):
    """float32 rows of total weight 1e-20 to 1e-30: value and first derivatives in the points, the
    weights and ``c`` against float64 at the same input.

    Without the row rescale the backward of ``A/(D + S)`` and ``sqrt(D)`` overflows float32 once ``D``
    is below about 5e-20 (``1/y²`` and ``1/sqrt(D)``): finite values with NaN gradients for every
    point. The ``"gemm"`` form also lost the value there (``D²`` underflows; error 0.19 at 1e-20).
    The weight gradient scales as ``1/total_weight``, so it is compared after multiplying by it.
    """
    probe_NC = jnp.asarray(np.random.default_rng(7).standard_normal((3, 5)))
    w_NM = _unit_weights()

    def grads(dtype):
        points_MC = _points(dtype)
        weights_NM = jnp.asarray(total_weight * w_NM, dtype)

        def f(p, w, c):
            return jnp.sum(probe_NC.astype(dtype) * poincare_weighted_midpoint(p, w, c, centroid_form=form))

        mid_NC = poincare_weighted_midpoint(points_MC, weights_NM, C_CURV, centroid_form=form)
        g_p, g_w, g_c = jax.grad(f, argnums=(0, 1, 2))(points_MC, weights_NM, jnp.asarray(C_CURV, dtype))
        return [np.asarray(a, np.float64) for a in (mid_NC, g_p, g_w * total_weight, g_c)]

    for name, got, want in zip(["value", "d/points", "d/weights", "d/c"], grads(jnp.float32), grads(jnp.float64), strict=True):
        assert np.all(np.isfinite(got)), name
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-5 * max(1.0, float(np.max(np.abs(want)))), err_msg=name)


@pytest.mark.parametrize("form", FORMS)
def test_tiny_row_beside_ordinary_rows_leaves_them_bit_identical(form):
    """The rescale touches only the tiny row: the ordinary rows' values and derivatives keep the exact bits of
    the same rows with an ordinary 3rd row. On CPU they are also compared with the 2-row batch computed alone, at
    rounding level: that is another compiled kernel, bit-equal on a Xeon Silver 4214R, with values 1 to 2 ulp off
    on GitHub's x86-64 runners (bound 8 ulp). The gradient bound of 1e-5 is not measured there."""
    points_MC = _points(jnp.float32)
    w_NM = _unit_weights()
    ordinary_NM = jnp.asarray(w_NM, jnp.float32)
    mixed_NM = jnp.asarray(np.concatenate([w_NM[:2], 1e-25 * w_NM[2:]]), jnp.float32)

    def f(p, w):
        return jnp.sum(poincare_weighted_midpoint(p, w, C_CURV, centroid_form=form)[:2])

    np.testing.assert_array_equal(
        np.asarray(poincare_weighted_midpoint(points_MC, mixed_NM, C_CURV, centroid_form=form)[:2]),
        np.asarray(poincare_weighted_midpoint(points_MC, ordinary_NM, C_CURV, centroid_form=form)[:2]),
    )
    g_mixed = jax.grad(f)(points_MC, mixed_NM)
    g_ordinary = jax.grad(f)(points_MC, ordinary_NM)
    np.testing.assert_array_equal(np.asarray(g_mixed), np.asarray(g_ordinary))
    if jax.default_backend() == "cpu":
        _assert_within_ulp(
            poincare_weighted_midpoint(points_MC, mixed_NM, C_CURV, centroid_form=form)[:2],
            poincare_weighted_midpoint(points_MC, mixed_NM[:2], C_CURV, centroid_form=form),
            8,
        )
        g_alone = np.asarray(jax.grad(f)(points_MC, mixed_NM[:2]))
        np.testing.assert_allclose(np.asarray(g_mixed), g_alone, rtol=1e-5, atol=1e-5 * float(np.max(np.abs(g_alone))))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_siblings_agree_with_the_weighted_midpoint(dtype):
    """The VQ helpers (segment sums, two-point blend) use the same guard: an empty segment is the origin and
    every other segment, and the blend, equal ``poincare_weighted_midpoint`` with the same weights."""
    manifold = Poincare(dtype=dtype)
    points_MC = _points(dtype)
    segment_ids_M = jnp.asarray([0, 2, 0, 2, 2, 0])  # segment 1 is empty
    seg_KC = _poincare_segment_midpoint(points_MC, segment_ids_M, 3, manifold, C_CURV)
    one_hot_KM = jnp.asarray(np.eye(3)[np.asarray(segment_ids_M)].T, dtype)
    dense_KC = poincare_weighted_midpoint(points_MC, one_hot_KM, C_CURV)
    assert jnp.all(seg_KC[1] == 0.0)
    tol = 1e-6 if dtype == jnp.float32 else 1e-14
    np.testing.assert_allclose(np.asarray(seg_KC), np.asarray(dense_KC), atol=tol)

    beta = 0.3
    pair_KC = _poincare_pair_midpoint(points_MC[:3], points_MC[3:], beta, manifold, C_CURV)
    for k in range(3):
        two_MC = jnp.stack([points_MC[k], points_MC[3 + k]])
        ref_C = poincare_weighted_midpoint(two_MC, jnp.asarray([[beta, 1 - beta]], dtype), C_CURV)[0]
        np.testing.assert_allclose(np.asarray(pair_KC[k]), np.asarray(ref_C), atol=tol)


def test_poincare_midpoint_unchanged_for_ordinary_input():
    """The unweighted midpoint (all weights 1, so ``D >= N``) never reached the guard."""
    points_MC = _points(jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(poincare_midpoint(points_MC, C_CURV)),
        np.asarray(poincare_weighted_midpoint(points_MC, jnp.ones((1, 6), jnp.float32), C_CURV)[0]),
    )
