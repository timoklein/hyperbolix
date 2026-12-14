"""First and second derivatives of the origin maps, against finite-difference oracles.

``expmap_0``, ``logmap_0`` and ``scalar_mul`` of Poincare, Klein, ProperVelocity, Hyperboloid and
Stereographic, differentiated in the point, the scalar ``r`` and the curvature ``c`` (first
derivatives, the mixed ``∂²/∂c∂p``, ``∂²/∂p²``, ``∂²/∂c²``) at the exact origin, at ``r = 0``, at
small radii and through ``hyperboloid_relu``-zeroed rows. The oracle is central finite differences
(Richardson-extrapolated) of an independent float64 NumPy closed form, never the library itself.

Before the smooth ratios of ``math_utils`` (``_tanhc``, ``_arsinhc``, ...), the origin maps divided by
``√c·max(‖v‖, MIN_NORM)``: in float32 the mixed and second ``c``-derivatives at the origin were NaN
(``(1/MIN_NORM)³`` overflows) and the point Hessian at ``‖v‖ = 1e-8`` was off by O(1). Not every case
here failed on that code (v1.5.2, float32; float64 passed throughout): Stereographic at the origin
(``expmap_0``, ``logmap_0`` and ``scalar_mul``) and Klein ``logmap_0`` (an ``asinh`` ratio of the
unfloored norm) at the origin and at small radii already passed; they stay as coverage. The c > 0
models at ``c = 0`` returned NaN values.

Dimension key: D spatial dimension, A ambient dimension (D + 1), B rows of a batch
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hyperbolix as hj
from hyperbolix.nn import hyperboloid_relu

_DIR_D = np.array([0.48, -0.6, 0.64])  # unit direction of the small-radius points
_W_D = np.array([0.3, -0.7, 0.5])  # weights of the scalar loss <w, f(p)>
_DTYPES = [jnp.float32, jnp.float64]
_DTYPE_IDS = ["f32", "f64"]
_MODELS = ["poincare", "klein", "pv", "hyperboloid", "stereographic"]


# --------------------------------------------------------------------------------------------------
# Independent float64 references: f(z)/z as a function of z² (signed: z² < 0 is the spherical form)
# --------------------------------------------------------------------------------------------------


def _poly(z2: float, coeffs: list[float]) -> float:
    out = 0.0
    for a in reversed(coeffs):
        out = out * z2 + a
    return out


def _ref_tanhc(z2: float) -> float:
    if abs(z2) < 1e-4:
        return _poly(z2, [1.0, -1 / 3, 2 / 15, -17 / 315, 62 / 2835])
    z = np.sqrt(abs(z2))
    return float(np.tanh(z) / z if z2 > 0 else np.tan(z) / z)


def _ref_artanhc(z2: float) -> float:
    if abs(z2) < 1e-4:
        return _poly(z2, [1.0, 1 / 3, 1 / 5, 1 / 7, 1 / 9])
    z = np.sqrt(abs(z2))
    return float(np.arctanh(z) / z if z2 > 0 else np.arctan(z) / z)


def _ref_sinhc(z2: float) -> float:
    if abs(z2) < 1e-4:
        return _poly(z2, [1.0, 1 / 6, 1 / 120, 1 / 5040, 1 / 362880])
    z = np.sqrt(z2)
    return float(np.sinh(z) / z)


def _ref_arsinhc(z2: float) -> float:
    if abs(z2) < 1e-4:
        return _poly(z2, [1.0, -1 / 6, 3 / 40, -5 / 112, 35 / 1152])
    z = np.sqrt(z2)
    return float(np.arcsinh(z) / z)


def _reference(model: str, op: str, p_D: np.ndarray, c: float, r: float) -> np.ndarray:
    """Spatial output of the op at spatial input ``p_D`` (the hyperboloid's lifted point's spatial part)."""
    z2 = c * float(p_D @ p_D)
    forward, inverse = (_ref_sinhc, _ref_arsinhc) if model in ("pv", "hyperboloid") else (_ref_tanhc, _ref_artanhc)
    if op == "expmap_0":
        return forward(z2) * p_D
    if op == "logmap_0":
        return inverse(z2) * p_D
    g = inverse(z2)
    return r * g * forward(r * r * z2 * g * g) * p_D


# --------------------------------------------------------------------------------------------------
# Finite differences (central, Richardson-extrapolated from h and h/2)
# --------------------------------------------------------------------------------------------------


def _richardson(fn: Callable[[float], np.ndarray], t: float, h: float) -> np.ndarray:
    def central(step: float) -> np.ndarray:
        return (np.asarray(fn(t + step)) - np.asarray(fn(t - step))) / (2.0 * step)

    return (4.0 * central(h / 2.0) - central(h)) / 3.0


def _fd_gradient(fn: Callable[[np.ndarray], np.ndarray], p_D: np.ndarray, h: float) -> np.ndarray:
    columns = []
    for i in range(p_D.size):
        e_D = np.zeros_like(p_D)
        e_D[i] = 1.0
        columns.append(_richardson(lambda t, e_D=e_D: fn(p_D + t * e_D), 0.0, h))
    return np.stack(columns, axis=-1)


def _fd_suite(model: str, op: str, p_D: np.ndarray, c: float, r: float) -> dict[str, np.ndarray]:
    hp, hr, hc = 1e-3, 1e-3, 1e-3 * max(abs(c), 0.1)

    def f(p_D, c, r):
        return _reference(model, op, p_D, c, r)

    def loss(p_D, c, r):
        return float(_W_D @ f(p_D, c, r))

    def grad_p(p_D, c, r):
        return _fd_gradient(lambda q_D: np.asarray(loss(q_D, c, r)), p_D, hp)

    return {
        "value": f(p_D, c, r),
        "d_p": _fd_gradient(lambda q_D: f(q_D, c, r), p_D, hp),
        "d_c": _richardson(lambda t: f(p_D, t, r), c, hc),
        "d_r": _richardson(lambda t: f(p_D, c, t), r, hr),
        "d2_cp": _richardson(lambda t: grad_p(p_D, t, r), c, hc),
        "d2_pp": _fd_gradient(lambda q_D: grad_p(q_D, c, r), p_D, hp),
        "d2_cc": _richardson(lambda t: _richardson(lambda s: loss(p_D, s, r), t, hc), c, hc),
        "d2_rp": _richardson(lambda t: grad_p(p_D, c, t), r, hr),
        "d2_rc": _richardson(lambda t: _richardson(lambda s: loss(p_D, s, t), c, hc), r, hr),
    }


# --------------------------------------------------------------------------------------------------
# Library side
# --------------------------------------------------------------------------------------------------


def _library_op(model: str, op: str, dtype) -> Callable:
    """``f(p_D, c, r) -> spatial output``; the hyperboloid input is lifted onto the sheet of ``c``."""
    if model == "hyperboloid":
        manifold = hj.manifolds.Hyperboloid(dtype=dtype)

        def lift(p_D, c):
            return jnp.concatenate([jnp.sqrt(1.0 / c + jnp.sum(p_D * p_D))[None], p_D])

        if op == "expmap_0":
            return lambda p_D, c, r: manifold.expmap_0(jnp.concatenate([jnp.zeros((1,), p_D.dtype), p_D]), c)[1:]
        if op == "logmap_0":
            return lambda p_D, c, r: manifold.logmap_0(lift(p_D, c), c)[1:]
        return lambda p_D, c, r: manifold.scalar_mul(r, lift(p_D, c), c)[1:]

    manifold = {
        "poincare": hj.manifolds.Poincare,
        "klein": hj.manifolds.Klein,
        "pv": hj.manifolds.ProperVelocity,
        "stereographic": hj.manifolds.Stereographic,
    }[model](dtype=dtype)
    if op == "expmap_0":
        return lambda p_D, c, r: manifold.expmap_0(p_D, c)
    if op == "logmap_0":
        return lambda p_D, c, r: manifold.logmap_0(p_D, c)
    return lambda p_D, c, r: manifold.scalar_mul(r, p_D, c)


@functools.cache
def _ad_suite(model: str, op: str, dtype) -> Callable:
    """Jitted ``(p_D, c, r) -> dict`` of the derivatives `_fd_suite` takes, in forward and reverse mode.

    Cached per (model, op, dtype), with ``p_D``, ``c`` and ``r`` traced: every case of one op compiles once.
    """
    fn = _library_op(model, op, dtype)

    def suite(p_D, c, r):
        w_D = jnp.asarray(_W_D, dtype=p_D.dtype)

        def loss(p_D, c, r):
            return jnp.dot(w_D, fn(p_D, c, r))

        out = {
            "value": fn(p_D, c, r),
            "d_p": jax.jacfwd(fn, argnums=0)(p_D, c, r),
            "d_p_rev": jax.jacrev(fn, argnums=0)(p_D, c, r),
            "d_c": jax.jacfwd(fn, argnums=1)(p_D, c, r),
            "d2_cp": jax.jacfwd(jax.grad(loss, argnums=0), argnums=1)(p_D, c, r),
            "d2_cp_rev": jax.jacrev(jax.grad(loss, argnums=0), argnums=1)(p_D, c, r),
            "d2_pp": jax.hessian(loss, argnums=0)(p_D, c, r),
            "d2_cc": jax.hessian(loss, argnums=1)(p_D, c, r),
        }
        if op == "scalar_mul":  # the maps ignore r: skip compiling its derivatives
            out["d_r"] = jax.jacfwd(fn, argnums=2)(p_D, c, r)
            out["d2_rp"] = jax.jacfwd(jax.grad(loss, argnums=0), argnums=2)(p_D, c, r)
            out["d2_rc"] = jax.jacfwd(jax.grad(loss, argnums=1), argnums=2)(p_D, c, r)
        return out

    return jax.jit(suite)


def _check(model: str, op: str, dtype, p_D: np.ndarray, c: float, r: float, label: str) -> None:
    suite = _ad_suite(model, op, dtype)
    actual = suite(jnp.asarray(p_D, dtype=dtype), jnp.asarray(c, dtype=dtype), jnp.asarray(r, dtype=dtype))
    expected = _fd_suite(model, op, np.asarray(p_D, dtype=np.float64), c, r)
    expected["d_p_rev"] = expected["d_p"]
    expected["d2_cp_rev"] = expected["d2_cp"]
    rtol = 3e-4 if dtype == jnp.float32 else 1e-7
    keys = list(expected) if op == "scalar_mul" else [k for k in expected if k not in ("d_r", "d2_rp", "d2_rc")]
    failures = []
    for key in keys:
        got = np.asarray(actual[key], dtype=np.float64)
        want = np.asarray(expected[key], dtype=np.float64)
        scale = max(1.0, float(np.max(np.abs(want))))
        if not np.all(np.isfinite(got)):
            failures.append(f"{key}: non-finite {got}")
        elif np.max(np.abs(got - want)) > rtol * scale:
            failures.append(f"{key}: max error {np.max(np.abs(got - want)):.2e} (scale {scale:.2e})")
    assert not failures, f"{model}.{op} {label}, c={c}, r={r}: " + "; ".join(failures)


def _curvatures(model: str) -> list[float]:
    return [1.0, 0.1, 0.0, -0.1, -1.0] if model == "stereographic" else [1.0, 0.1]


_ORIGIN_CASES = [(m, c) for m in _MODELS for c in _curvatures(m)]


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("op", ["expmap_0", "logmap_0"])
@pytest.mark.parametrize(("model", "c"), _ORIGIN_CASES)
def test_origin_map_derivatives_at_the_origin_match_finite_differences(model, c, op, dtype) -> None:
    """Value, ∂/∂p, ∂/∂c, ∂²/∂c∂p (both modes), ∂²/∂p² and ∂²/∂c² at p = 0 match the FD oracle.

    Before the fix, float32 gave NaN mixed or second c-derivatives at the origin for Poincaré (both
    maps), Klein ``expmap_0``, ProperVelocity and Hyperboloid (both maps). Stereographic and Klein
    ``logmap_0`` already passed here.
    """
    _check(model, op, dtype, np.zeros(3), c, 1.0, "at p = 0")


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize(("model", "c"), _ORIGIN_CASES)
def test_scalar_mul_derivatives_at_the_origin_and_at_zero_scalar_match_finite_differences(model, c, dtype) -> None:
    """``r ⊗ x`` at ``x = 0`` (r = 0.7, -2.5) and at ``r = 0`` (x ≠ 0): all derivatives in x, r and c.

    Before the fix, float32 gave NaN or wrong derivatives here in every model but Stereographic.
    """
    for r in (0.7, -2.5):
        _check(model, "scalar_mul", dtype, np.zeros(3), c, r, "at x = 0")
    radius = 0.3 if c >= 0 else 0.5
    _check(model, "scalar_mul", dtype, radius * _DIR_D, c, 0.0, "at r = 0")


_SMALL_RADIUS_CASES = [(m, c) for m in _MODELS for c in ([1.0, 0.1, 0.0, -0.5, -1.0] if m == "stereographic" else [1.0, 0.1])]


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("op", ["expmap_0", "logmap_0", "scalar_mul"])
@pytest.mark.parametrize(("model", "c"), _SMALL_RADIUS_CASES)
def test_origin_map_derivatives_at_small_radii_match_finite_differences(model, c, op, dtype) -> None:
    """Every derivative at ‖p‖ = 1e-20, 1e-8, 1e-3 and 0.3 (past the series seam at c = 1).

    Before the fix, the float32 point Hessian at ‖p‖ = 1e-8 was off by O(1) in every model except Klein
    ``logmap_0`` (the closed form's second derivative cancels there), and ∂²/∂c² at 1e-20 was NaN.
    """
    for radius in (1e-20, 1e-8, 1e-3, 0.3):
        _check(model, op, dtype, radius * _DIR_D, c, 0.7, f"at |p| = {radius:g}")


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("op", ["expmap_0", "logmap_0", "scalar_mul"])
@pytest.mark.parametrize("model", ["poincare", "klein", "pv"])
def test_origin_maps_of_positive_curvature_models_are_smooth_at_zero_curvature(model, op, dtype) -> None:
    """At ``c = 0`` (``LearnableCurvature(init_c=0.0, parameterization="identity")``) every derivative is right.

    ``c = 0`` selects the series for every input, whose value there is the Euclidean limit. The closed
    form's root ``√c·‖v‖`` is still differentiated, with a zero cotangent, so ``√c``'s infinite derivative
    at 0 gave NaN c-gradients until the root took ``c = 1`` wherever the series is selected.
    """
    for radius in (0.0, 0.3):
        _check(model, op, dtype, radius * _DIR_D, 0.0, 0.7, f"at |p| = {radius:g}")


# Past float32's squared-norm range: ‖v‖² overflows from ‖v‖ ≈ 1.8e19, the rescale divisor² from max|v| = 2**64.
_HUGE_CASES = [
    ("poincare", "expmap_0", 1.0, True),
    ("klein", "expmap_0", 1.0, True),
    ("pv", "expmap_0", 1.0, False),  # sinh overflows; the clipped float32 value is not float64's
    ("pv", "logmap_0", 1.0, True),
    ("pv", "scalar_mul", 1.0, True),
    ("stereographic", "expmap_0", 1.0, True),
    ("stereographic", "logmap_0", -1.0, True),
    ("stereographic", "scalar_mul", -1.0, True),
    ("stereographic", "expmap_0", -1.0, False),  # tan of 3e19: no float32 digit of the angle is left
]


@pytest.mark.parametrize("coordinate", [3e19, 1e30])
@pytest.mark.parametrize(("model", "op", "c", "compare"), _HUGE_CASES)
def test_origin_maps_keep_finite_gradients_past_the_float32_squared_norm_range(model, op, c, compare, coordinate) -> None:
    """float32 ``p``- and ``c``-gradients stay finite where ``‖p‖²`` overflows, and the value matches float64.

    The squared norm feeds only the series argument, unselected there; an infinite one met the series'
    zero cotangent as ``0·inf = NaN`` (finite on the floored-norm code before the smooth ratios). The
    gradient values themselves are not compared: float32 flushes their ``1/‖p‖²`` terms to zero there,
    as it did before.
    """
    p_D = coordinate * _DIR_D
    values = {}
    for dtype in (jnp.float32, jnp.float64):
        fn = _library_op(model, op, dtype)
        args = (jnp.asarray(p_D, dtype=dtype), jnp.asarray(c, dtype=dtype), jnp.asarray(0.5, dtype=dtype))

        def loss(p_D, c, r, fn=fn, dtype=dtype):
            return jnp.dot(jnp.asarray(_W_D, dtype=dtype), fn(p_D, c, r))

        values[dtype] = np.asarray(jax.jit(fn)(*args), dtype=np.float64)
        grads = jax.jit(jax.grad(loss, argnums=(0, 1)))(*args)
        assert all(np.all(np.isfinite(np.asarray(g))) for g in grads), f"{dtype.__name__} gradients {grads}"
    assert np.all(np.isfinite(values[jnp.float32]))
    if compare:
        np.testing.assert_allclose(values[jnp.float32], values[jnp.float64], rtol=2e-5)


@pytest.mark.parametrize("model", ["poincare", "pv", "stereographic"])
def test_scalar_mul_with_a_huge_scalar_matches_float64(model) -> None:
    """``r ⊗ x`` at ``|r| ≥ 1.8e19``, where ``r²`` overflows float32, keeps its float64 value and gradients.

    ``r = 1e20`` at ``‖x‖ = 1e-25`` (``c‖x‖²`` underflows to 0) gave NaN: the series argument
    ``(r·r)·z²·g²`` was ``inf·0``; the floored-norm code before it returned a value 1e5 times too small.
    """
    cases = [(1e20, 1e-25)] + ([] if model == "pv" else [(1e30, 1e-3)])  # PV: sinh(1e27) overflows float32
    for r, radius in cases:
        out = {}
        for dtype in (jnp.float32, jnp.float64):
            fn = _library_op(model, "scalar_mul", dtype)
            args = (jnp.asarray(radius * _DIR_D, dtype=dtype), jnp.asarray(1.0, dtype=dtype), jnp.asarray(r, dtype=dtype))

            def loss(p_D, c, r, fn=fn, dtype=dtype):
                return jnp.dot(jnp.asarray(_W_D, dtype=dtype), fn(p_D, c, r))

            grads = jax.jit(jax.grad(loss, argnums=(0, 2)))(*args)
            out[dtype] = [np.asarray(jax.jit(fn)(*args), dtype=np.float64)] + [np.asarray(g, dtype=np.float64) for g in grads]
        for got, want, name in zip(out[jnp.float32], out[jnp.float64], ("value", "d/dx", "d/dr"), strict=True):
            assert np.all(np.isfinite(got)), f"r={r:g}: {name} {got}"
            np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-30, err_msg=f"r={r:g}, |x|={radius:g}: {name}")


def _relu_rows_loss(dtype) -> Callable:
    """``L(x_BA, c) = Σ_B <w, log_0(hyperboloid_relu(x_B))>`` on the hyperboloid; spatial parts are given, lifted at c."""
    manifold = hj.manifolds.Hyperboloid(dtype=dtype)

    def loss(s_BD, c):
        x_BA = jnp.concatenate([jnp.sqrt(1.0 / c + jnp.sum(s_BD * s_BD, axis=-1, keepdims=True)), s_BD], axis=-1)
        y_BA = hyperboloid_relu(x_BA, c)
        v_BA = jax.vmap(manifold.logmap_0, in_axes=(0, None))(y_BA, c)
        return jnp.sum(v_BA[:, 1:] @ jnp.asarray(_W_D, dtype=dtype))

    return loss


def _relu_rows_reference(s_BD: np.ndarray, c: float) -> float:
    total = 0.0
    for s_D in np.maximum(s_BD, 0.0):
        total += float(_W_D @ (_ref_arsinhc(c * float(s_D @ s_D)) * s_D))
    return total


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("c", [1.0, 0.1])
def test_hyperboloid_relu_zeroed_rows_into_logmap_0_have_finite_correct_curvature_derivatives(c, dtype) -> None:
    """A row that ``hyperboloid_relu`` zeroes is the exact origin; ∂L/∂c, ∂²L/∂c² and ∂²L/∂c∂x stay right.

    The second row is all negative (zeroed), the third mixed. Before the fix float32 gave NaN ∂²L/∂c².
    """
    s_BD = np.array([[0.4, 0.2, 0.1], [-0.3, -0.5, -0.2], [0.6, -0.4, 0.3]])
    loss = _relu_rows_loss(dtype)
    s = jnp.asarray(s_BD, dtype=dtype)
    c_arr = jnp.asarray(c, dtype=dtype)
    d_c = jax.jit(jax.grad(loss, argnums=1))(s, c_arr)
    d2_cc = jax.jit(jax.hessian(loss, argnums=1))(s, c_arr)
    d2_cx = jax.jit(jax.jacrev(jax.grad(loss, argnums=0), argnums=1))(s, c_arr)

    hc = 1e-3 * c
    want_c = _richardson(lambda t: _relu_rows_reference(s_BD, t), c, hc)
    want_cc = _richardson(lambda t: _richardson(lambda u: _relu_rows_reference(s_BD, u), t, hc), c, hc)

    def grad_s(t):
        flat = _fd_gradient(lambda q: np.asarray(_relu_rows_reference(q.reshape(s_BD.shape), t)), s_BD.ravel(), 1e-4)
        return flat.reshape(s_BD.shape)

    want_cx = _richardson(grad_s, c, hc)
    rtol = 3e-4 if dtype == jnp.float32 else 1e-7
    for got, want, name in ((d_c, want_c, "dL/dc"), (d2_cc, want_cc, "d2L/dc2"), (d2_cx, want_cx, "d2L/dc dx")):
        got = np.asarray(got, dtype=np.float64)
        assert np.all(np.isfinite(got)), f"{name} is not finite: {got}"
        np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol, err_msg=name)
    # The zeroed row contributes nothing to the x-gradient's c-derivative, exactly.
    assert np.all(np.asarray(d2_cx)[1] == 0.0)
