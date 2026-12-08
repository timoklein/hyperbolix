"""Midpoint derivatives against the differentiated literal Lorentz mean.

Dimension key: M points, D spatial coordinates, A ambient coordinates, N rows.
The NumPy oracle uses the Lorentz square and no production helpers.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.nn.hyperboloid_core import hyperboloid_midpoint
from hyperbolix.utils.precision import MATMUL_PRECISION


def _lift(spatial_MD, c):
    time_M1 = jnp.sqrt(1 / c + jnp.sum(spatial_MD**2, axis=-1, keepdims=True))
    return jnp.concatenate((time_M1, spatial_MD), axis=-1)


def _mean(spatial_MD, weights_M, c):
    return hyperboloid_midpoint(_lift(spatial_MD, c), weights_M[None, :], c)[0]


def _mean_of_form(spatial_MD, weights_M, c, form):
    return hyperboloid_midpoint(_lift(spatial_MD, c), weights_M[None, :], c, centroid_form=form)[0]


def _literal_jvp(spatial_MD, weights_M, c, ds_MD, dw_M, dc):
    """Differentiate h_s / sqrt(c * (h_0**2 - h_s**2)) analytically."""
    spatial_MD, weights_M, ds_MD, dw_M = (
        np.asarray(value, dtype=np.float64) for value in (spatial_MD, weights_M, ds_MD, dw_M)
    )
    c, dc = float(c), float(dc)
    time_M = np.sqrt(1 / c + np.sum(spatial_MD**2, axis=-1))
    dt_M = (np.sum(spatial_MD * ds_MD, axis=-1) - dc / (2 * c**2)) / time_M
    time = weights_M @ time_M
    h_D = weights_M @ spatial_MD
    dtime = dw_M @ time_M + weights_M @ dt_M
    dh_D = dw_M @ spatial_MD + weights_M @ ds_MD
    square = time**2 - h_D @ h_D
    denom = np.sqrt(c * square)
    ddenom = (dc * square + 2 * c * (time * dtime - h_D @ dh_D)) / (2 * denom)
    out_D = h_D / denom
    dout_D = dh_D / denom - out_D * ddenom / denom
    out_time = np.sqrt(1 / c + out_D @ out_D)
    dout_time = (out_D @ dout_D - dc / (2 * c**2)) / out_time
    return np.concatenate(([dout_time], dout_D))


@pytest.mark.parametrize("form", ["variance", "gemm"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [0.1, 0.5, 3.0])
@pytest.mark.parametrize("case", ["mixed_origin", "all_origin", "coincident", "collinear", "masked"])
def test_midpoint_spatial_weight_curvature_derivatives(dtype, c, case, form):
    _mean = functools.partial(_mean_of_form, form=form)
    spatial_MD = np.array([[0.0, 0.0], [0.7, -0.2], [-0.3, 0.4]])
    weights_M = np.array([0.2, 0.3, 0.5])
    if case == "all_origin":
        spatial_MD.fill(0)
    elif case == "coincident":
        spatial_MD[:] = [0.4, -0.2]
    elif case == "collinear":
        spatial_MD[:] = [[0, 0], [0.4, -0.2], [0.8, -0.4]]
    elif case == "masked":
        weights_M[:] = [0.0, 0.6, 0.4]
    inputs = (jnp.asarray(spatial_MD, dtype), jnp.asarray(weights_M, dtype), jnp.asarray(c, dtype))
    tolerance = 5e-6 if dtype == jnp.float32 else 2e-12
    jacobians = jax.jacfwd(_mean, argnums=(0, 1, 2))(*inputs)
    reverse = jax.jit(jax.jacrev(_mean, argnums=(0, 1, 2)))(*inputs)
    # Every coordinate of all three input classes is pinned independently.
    for argument, value in enumerate(inputs):
        for index in np.ndindex(value.shape):
            tangent = [np.zeros(part.shape) for part in inputs]
            tangent[argument][index] = 1
            expected_A = _literal_jvp(*inputs, *tangent)
            np.testing.assert_allclose(jacobians[argument][(slice(None), *index)], expected_A, atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(reverse[argument], jacobians[argument], atol=tolerance, rtol=tolerance)
    tangents = tuple(jnp.linspace(-0.2, 0.3, value.size, dtype=dtype).reshape(value.shape) for value in inputs)
    _, actual_A = jax.jit(lambda *xs: jax.jvp(_mean, xs, tangents))(*inputs)
    np.testing.assert_allclose(actual_A, _literal_jvp(*inputs, *tangents), atol=tolerance, rtol=tolerance)
    cotangent_A = jnp.array([-0.2, 0.5, 0.8], dtype)
    _, pullback = jax.vjp(_mean, *inputs)
    inner = sum(jnp.vdot(a, b) for a, b in zip(pullback(cotangent_A), tangents, strict=True))
    np.testing.assert_allclose(inner, jnp.vdot(cotangent_A, actual_A), atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_midpoint_broadcast_and_zero_weight_row_convention(dtype):
    c = jnp.asarray(0.5, dtype)
    spatial_MD = jnp.array([[0, 0], [0.7, -0.2], [-0.3, 0.4]], dtype)
    weights_NM = jnp.array([[0.2, 0.3, 0.5], [0, 0, 0], [0.6, 0, 0.4]], dtype)
    points_MA = _lift(spatial_MD, c)
    batched = jax.jit(hyperboloid_midpoint)(points_MA, weights_NM, c)
    mapped = jax.jit(jax.vmap(_mean, in_axes=(None, 0, None)))(spatial_MD, weights_NM, c)
    tolerance = 5e-6 if dtype == jnp.float32 else 2e-12
    np.testing.assert_allclose(batched, mapped, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(batched[1], [np.sqrt(2), 0, 0], atol=tolerance, rtol=tolerance)
    # The zero row is independent of the points. Its weight derivative is not
    # specified: a normalized mean has no continuous extension to zero weights.
    masked_jacobian = jax.jacrev(lambda s: _mean(s, weights_NM[1], c))(spatial_MD)
    np.testing.assert_array_equal(masked_jacobian, jnp.zeros_like(masked_jacobian))
    repeated = jnp.stack([points_MA, points_MA])
    np.testing.assert_allclose(hyperboloid_midpoint(repeated, weights_NM, c), jnp.stack([batched, batched]), atol=tolerance)


def _gemm_floor_binds(spatial_MD, weights_M, c):
    """Whether ``centroid_form="gemm"`` replaces its GEMM value of ``-c<h,h>_L`` by the bound (the library's arithmetic)."""
    points_MA = _lift(spatial_MD, c)
    h_NA = jnp.einsum("...nm,...ma->...na", weights_M[None, :], points_MA, precision=MATMUL_PRECISION)
    gemm = c * (h_NA[0, 0] ** 2 - jnp.sum(h_NA[0, 1:] ** 2))
    inv_sum = jnp.einsum("...nm,...m->...n", weights_M[None, :], 1.0 / points_MA[:, 0], precision=MATMUL_PRECISION)[0]
    return bool(gemm < h_NA[0, 0] * inv_sum)


def _second_order_case(case, c, seed=0):
    rng = np.random.default_rng(seed)
    weights_M = np.array([0.2, 0.3, 0.5])
    if case == "mixed_origin":
        spatial_MD = np.array([[0.0, 0.0], [0.7, -0.2], [-0.3, 0.4]])
    elif case == "all_origin":
        spatial_MD = np.zeros((3, 2))
    elif case == "coincident":
        spatial_MD = np.tile([0.4, -0.2], (3, 1))
    else:  # coincident at scaled radius 4, where float64 rounding can put the GEMM value below the bound
        u_D = rng.standard_normal(2)
        spatial_MD = np.tile(np.sinh(4.0) / np.sqrt(c) * u_D / np.linalg.norm(u_D), (3, 1))
        weights_M = rng.dirichlet(np.ones(3))
    return spatial_MD, weights_M


def _check_second_derivatives(mean, spatial_MD, weights_M, c):
    """Pure and mixed second derivatives in (points, weights, c), forward-over-forward and reverse-over-forward,
    against central differences (step 1e-5) of the analytic ``_literal_jvp``."""
    inputs = (jnp.asarray(spatial_MD), jnp.asarray(weights_M), jnp.asarray(c, jnp.float64))
    rng = np.random.default_rng(1)

    def direction(block):
        t = [np.zeros(spatial_MD.shape), np.zeros(weights_M.shape), np.zeros(())]
        if block == "s":
            t[0] = 0.3 * rng.standard_normal(spatial_MD.shape)
        elif block == "w":
            t[1] = 0.1 * rng.standard_normal(weights_M.shape)
        else:
            t[2] = np.asarray(0.5 * c)  # relative step in c
        return t

    cotangent_A = jnp.array([-0.2, 0.5, 0.8])
    for block_u, block_v in [("s", "s"), ("w", "w"), ("c", "c"), ("c", "s"), ("w", "s"), ("c", "w")]:
        u, v = direction(block_u), direction(block_v)
        u_j = tuple(jnp.asarray(t) for t in u)
        v_j = tuple(jnp.asarray(t) for t in v)
        actual_A = jax.jvp(lambda *x, u_j=u_j: jax.jvp(mean, x, u_j)[1], inputs, v_j)[1]
        step = 1e-5
        plus = [np.asarray(x) + step * t for x, t in zip(inputs, v, strict=True)]
        minus = [np.asarray(x) - step * t for x, t in zip(inputs, v, strict=True)]
        expected_A = (_literal_jvp(*plus, *u) - _literal_jvp(*minus, *u)) / (2 * step)
        # The finite differences carry ~eps |mean| / step of rounding, so |mean| sets the floor of the scale.
        scale = (
            np.linalg.norm(expected_A)
            + np.linalg.norm(_literal_jvp(*inputs, *u))
            + np.linalg.norm(_literal_jvp(*inputs, *v))
            + 1e-2 * np.linalg.norm(np.asarray(mean(*inputs)))
        )
        np.testing.assert_allclose(actual_A, expected_A, rtol=1e-6, atol=1e-6 * scale, err_msg=f"{block_u}{block_v}")
        # reverse over forward: d/dx <cot, J(x) u> contracted with v
        grads = jax.grad(lambda *x, u_j=u_j: jnp.vdot(cotangent_A, jax.jvp(mean, x, u_j)[1]), argnums=(0, 1, 2))(*inputs)
        inner = sum(jnp.vdot(g, t) for g, t in zip(grads, v_j, strict=True))
        np.testing.assert_allclose(inner, jnp.vdot(cotangent_A, actual_A), rtol=1e-6, atol=1e-6 * scale * 1.0)


@pytest.mark.parametrize("form", ["variance", "gemm"])
@pytest.mark.parametrize("c", [1e-4, 0.5, 3.0])
@pytest.mark.parametrize("case", ["mixed_origin", "all_origin", "coincident", "far_coincident"])
def test_midpoint_second_derivatives_match_central_differences(form, c, case):
    """Float64 second derivatives, pure and mixed (points-points, weights-weights, c-c, c-points, weights-points,
    c-weights), against central differences of the analytic first derivative of ``h_s / sqrt(c (h_0^2 - |h_s|^2))``.

    The origin, coincident points (where ``centroid_form="gemm"``'s floor touches its bound) and ``c = 1e-4`` (the
    ``c -> 0+`` end a ``LearnableCurvature`` can reach) are the sites where a floor or a normalized form could
    get a derivative wrong while its value stays right.
    """
    spatial_MD, weights_M = _second_order_case(case, c)
    _check_second_derivatives(functools.partial(_mean_of_form, form=form), spatial_MD, weights_M, c)


@pytest.mark.parametrize("c", [1e-4, 1.0])
def test_gemm_floor_keeps_the_gemm_derivatives_where_it_binds(c):
    """Float64 coincident points at scaled radius 4, 16 directions and weightings: where rounding puts the GEMM
    value below ``T * sum_m w_m / t_m`` the floor replaces the value only, so first and second derivatives still
    match the analytic ones (a floor that differentiated the bound would lose the spread term's second
    derivative in the points). At least one case binds (asserted), so the floored path is exercised."""
    mean = functools.partial(_mean_of_form, form="gemm")
    binds = 0
    for seed in range(16):
        spatial_MD, weights_M = _second_order_case("far_coincident", c, seed=seed)
        binds += _gemm_floor_binds(jnp.asarray(spatial_MD), jnp.asarray(weights_M), jnp.asarray(c, jnp.float64))
        inputs = (jnp.asarray(spatial_MD), jnp.asarray(weights_M), jnp.asarray(c, jnp.float64))
        jacobians = jax.jacfwd(mean, argnums=(0, 1, 2))(*inputs)
        for argument, value in enumerate(inputs):
            for index in np.ndindex(value.shape):
                tangent = [np.zeros(np.shape(part)) for part in inputs]
                tangent[argument][index] = 1
                expected_A = _literal_jvp(*inputs, *tangent)
                scale = 1e-9 * (np.linalg.norm(expected_A) + np.linalg.norm(spatial_MD))
                np.testing.assert_allclose(jacobians[argument][(slice(None), *index)], expected_A, rtol=1e-7, atol=scale)
        _check_second_derivatives(mean, spatial_MD, weights_M, c)
    assert binds > 0, "the floor binds in none of the cases; the test lost its point"
