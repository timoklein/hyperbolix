"""Second derivatives near the origin in the two windows the smooth origin ratios left, against finite differences.

First derivatives, the mixed ``∂²/∂c∂p``, ``∂²/∂p²`` and ``∂²/∂c²`` of a scalar loss ``<w, f(p, c)>``, at the exact
origin and at points of norm 1e-15 to 1e-12 (and 1e-8 for HalfSpace), at ``c = 0`` where the model allows it
(Stereographic). Second-order methods with a learnable curvature (MAML) reach these points through ReLU-zeroed rows,
origin padding and zero-initialised branches. The oracle is central finite differences (Richardson-extrapolated from
steps h and h/2) of the library's own float64 function values, independent of autodiff. Float32 and float64 must
both be finite and match it (float32 to 4e-3, float64 to 1e-6, relative to 1 + |oracle|).

1. ``_gyrovector_core._proj``: its clamp branch, not selected inside the ball, divided by the tested norm, whose
   float32 derivatives (``sqrt``'s and ``max_norm/norm``'s) overflow at small norms and met the ``where``'s zero
   cotangent as ``0·inf``. Before 1.6.0 the float32 second derivatives of Poincaré/Klein/Stereographic ``proj``,
   Poincaré/Klein ``scalar_mul`` and Stereographic ``expmap_0``/``scalar_mul`` were NaN at norms of about 1e-15 to
   1e-13 (to 1e-12 for ``c ≤ 0``); the exact origin and 1e-12 (``c > 0``) passed and stay as coverage. At
   ``c = 1e31`` the cap lies below ``MIN_NORM``, and ``proj`` still clamps at the cap: a closed-form check.
2. HalfSpace ``_expmap``: ``θ = safe_sqrt(‖p‖²)`` has derivative 0 at ``v = 0``, so ``cosh θ`` lost its quadratic
   term. Before 1.6.0 the second derivatives of ``expmap_0`` and ``scalar_mul`` at the origin were off by 0.16 to
   19 in both dtypes, those of ``expmap`` and ``addition`` at a zero step likewise, and at tiny steps float32 gave
   inf/NaN (1e-15 to 1e-13) or errors up to 1e5. ``logmap_0`` was already right and stays as coverage. The steps
   also run vertically up and down and horizontally, either side of the series seam (θ = 1/4) and of the switch
   to the upward rearrangement (θ = 1/2), and in bfloat16 (finite, to a few bfloat16 eps).
3. ``_gyrovector_core._addition``'s clamp: the same pattern as ``_proj``'s, for a result of norm 1e-15 to 1e-13 (``x``
   tiny, ``y`` zero or tiny). Before 1.6.0 all float32 second derivatives of Poincaré and Stereographic ``addition``
   were NaN there. Rows past the cap (an operand outside the ball) cover the clamp branch's own derivatives.
4. ``_gyrovector_core._mobius_denominator``'s ``c ≤ 0`` branch: built from the unit directions ``x/‖x‖``, ``y/‖y‖``,
   so its second derivative in a small operand is a difference of ``O(|c|·‖x‖/‖y‖)`` terms. For ``c > 0`` it is not
   selected and its overflow (operand norms 1e-15 to 1e-13) met the ``where``'s zero cotangent as NaN; for ``c ≤ 0``
   it is selected and the float32 Hessian of ``x ⊕ y`` in ``y`` next to ``‖x‖ = 0.3`` (``c = -1``, ``y`` along ``x``,
   error relative to its largest entry, about ``eps·‖x‖/‖y‖``) was 3 % off at ``‖y‖ = 1e-6``, 2.7 times its size at
   ``1e-8``, 240 times at ``1e-10`` and NaN from 1e-13 down. Stereographic ``addition`` with a tiny second operand,
   every ``c``. The fix must not make the backward pass keep more vectors than 1.5.2's did.

Dimension key: D point dimension (3), B rows of a batch
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hyperbolix as hj

_DIR_D = np.array([0.48, -0.6, 0.64])  # unit direction of the small-radius points
_DIR = tuple(float(a) for a in _DIR_D)  # the same, hashable for the cached oracle
_W_D = np.array([0.3, -0.7, 0.5])  # weights of the scalar loss <w, f(p, c)>
_X_HS_D = np.array([0.3, -0.2, 1.4])  # HalfSpace base point of the expmap / addition cases
_R = 0.7  # scalar_mul factor
_DTYPES = [jnp.float32, jnp.float64]
_DTYPE_IDS = ["f32", "f64"]
_KEYS = ("d_p", "d_c", "d2_pp", "d2_pp_rev", "d2_cp", "d2_cp_rev", "d2_cc")
_TOL = {jnp.float32: 4e-3, jnp.float64: 1e-6}

# (model, op, curvatures): the ops whose result passes through `_proj` at a small norm
_PROJ_CASES = [
    ("poincare", "proj", (1.0, 0.1)),
    ("klein", "proj", (1.0,)),
    ("poincare", "scalar_mul", (1.0, 0.1)),
    ("klein", "scalar_mul", (1.0, 0.1)),
    ("stereographic", "proj", (1.0, 0.0, -1.0)),
    ("stereographic", "expmap_0", (1.0, 0.0, -1.0)),
    ("stereographic", "scalar_mul", (1.0, 0.0, -1.0)),
]
_PROJ_RADII = (0.0, 1e-15, 1e-14, 1e-13, 1e-12)
_HS_OPS = ("expmap_0", "scalar_mul", "logmap_0", "expmap", "addition")
_HS_CURVATURES = (1.0, 0.1, 2.5)
_HS_RADII = (0.0, 1e-15, 1e-14, 1e-13, 1e-12, 1e-8)
_X_FAR_D = np.array([0.0, 0.6, 0.8]) * 0.3  # the fixed first operand of `addition_far`
_Y_TINY_D = np.array([0.0, 0.6, 0.8]) * 1e-14  # the fixed second operand of `addition_tiny`
# (model, op, curvatures): `addition` whose result is tiny (the clamp), and with a tiny second operand next to a
# far first one (the denominator)
_ADD_CLAMP_CASES = [
    ("poincare", "addition_zero", (1.0, 0.1)),
    ("poincare", "addition_tiny", (1.0, 0.1)),
    ("stereographic", "addition_zero", (1.0, 0.0, -1.0)),
    ("stereographic", "addition_tiny", (1.0, 0.1, 0.0, -1.0)),
]
_ADD_DENOM_CASES = [
    ("stereographic", "addition_far", (1.0, 0.1, 0.0, -0.1, -1.0)),
]
_ADD_CLAMP_RADII = (0.0, 1e-15, 1e-14, 1e-13, 1e-12)
# (model, op, curvatures): `addition` whose result is past the cap, from an operand outside the ball at radius 2/√c,
# so the row is clamped in both dtypes and at every finite-difference step: the clamp branch's own root carries all
# its derivatives
_ADD_CAPPED_CASES = [
    ("poincare", "addition_zero", (1.0, 0.3)),
    ("poincare", "addition_tiny", (1.0, 0.3)),
    ("stereographic", "addition_zero", (1.0, 0.3)),
]
# 0.2 and 0.9 are coverage of the two forms of the c ≤ 0 denominator: |t| = |c|·0.3·r is below 1/4 (the literal
# polynomial) except at r = 0.9, c = -1 (the factored form)
_ADD_DENOM_RADII = (0.0, 1e-15, 1e-14, 1e-13, 1e-12, 1e-10, 1e-8, 0.2, 0.9)

_MANIFOLDS = {
    "poincare": hj.manifolds.Poincare,
    "klein": hj.manifolds.Klein,
    "stereographic": hj.manifolds.Stereographic,
    "halfspace": hj.manifolds.HalfSpace,
}


def _library_op(model: str, op: str, dtype) -> Callable:
    """``f(p_D, c) -> (D,)``; ``p_D`` is the point (or tangent vector) being differentiated."""
    m = _MANIFOLDS[model](dtype=dtype)
    if op == "proj":
        return m.proj
    if op == "expmap_0":
        return m.expmap_0
    if op == "logmap_0":
        return m.logmap_0
    if op == "scalar_mul":
        return lambda p_D, c: m.scalar_mul(_R, p_D, c)
    if op == "expmap":  # step v = p at a fixed base point
        return lambda p_D, c: m.expmap(p_D, jnp.asarray(_X_HS_D, dtype), c)
    if op == "addition":  # x ⊕ y with y = p near the origin: an expmap at a zero step from x
        return lambda p_D, c: m.addition(jnp.asarray(_X_HS_D, dtype), p_D, c)
    if op == "addition_zero":  # p ⊕ 0
        return lambda p_D, c: m.addition(p_D, jnp.zeros_like(p_D), c)
    if op == "addition_tiny":  # p ⊕ y with ‖y‖ = 1e-14
        return lambda p_D, c: m.addition(p_D, jnp.asarray(_Y_TINY_D, dtype), c)
    if op == "addition_far":  # x ⊕ p with ‖x‖ = 0.3
        return lambda p_D, c: m.addition(jnp.asarray(_X_FAR_D, dtype), p_D, c)
    raise ValueError(op)


def _point(model: str, op: str, radius: float, c: float, direction: tuple[float, ...] = _DIR) -> np.ndarray:
    """``radius·direction`` from the origin of the op's argument: the zero vector, or ``o = e_n/√c`` for HalfSpace points."""
    p_D = radius * np.asarray(direction)
    if model == "halfspace" and op in ("scalar_mul", "logmap_0", "addition"):
        p_D = p_D + np.array([0.0, 0.0, 1.0 / np.sqrt(c)])
    return p_D


# --------------------------------------------------------------------------------------------------
# Oracle: central finite differences of the library's float64 function values
# --------------------------------------------------------------------------------------------------


def _richardson(fn: Callable[[float], float | np.ndarray], h: float) -> float | np.ndarray:
    """``d/dt fn(t)`` at ``t = 0``, Richardson-extrapolated from central differences with steps ``h`` and ``h/2``."""

    def central(step: float):
        return (np.asarray(fn(step)) - np.asarray(fn(-step))) / (2.0 * step)

    return (4.0 * central(h / 2.0) - central(h)) / 3.0


@functools.cache
def _loss64(model: str, op: str) -> Callable:
    fn = _library_op(model, op, jnp.float64)
    w_D = jnp.asarray(_W_D, dtype=jnp.float64)
    return jax.jit(lambda p_D, c: jnp.dot(w_D, fn(p_D, c)))


@functools.cache
def _oracle(model: str, op: str, radius: float, c: float, dtype, direction: tuple[float, ...] = _DIR) -> dict[str, np.ndarray]:
    """Finite-difference derivatives at the point and curvature rounded to ``dtype`` (what the AD side sees)."""
    p0_D = _point(model, op, radius, c, direction).astype(dtype).astype(np.float64)
    c0 = float(np.asarray(c, dtype=dtype))
    loss64 = _loss64(model, op)
    hp, hc = 1e-3, 1e-3 * max(abs(c0), 0.1)
    e_DD = np.eye(p0_D.size)

    def loss(p_D, c):
        return float(loss64(jnp.asarray(p_D), jnp.asarray(c, dtype=jnp.float64)))

    def d_dp(i, p_D, c):
        return _richardson(lambda t: loss(p_D + t * e_DD[i], c), hp)

    dims = range(p0_D.size)
    d2_pp = np.array([[_richardson(lambda t, i=i, j=j: d_dp(j, p0_D + t * e_DD[i], c0), hp) for j in dims] for i in dims])
    d2_cp = np.array([_richardson(lambda t, i=i: d_dp(i, p0_D, c0 + t), hc) for i in dims])
    return {
        "d_p": np.array([d_dp(i, p0_D, c0) for i in dims]),
        "d_c": _richardson(lambda t: loss(p0_D, c0 + t), hc),
        "d2_pp": d2_pp,
        "d2_pp_rev": d2_pp,
        "d2_cp": d2_cp,
        "d2_cp_rev": d2_cp,
        "d2_cc": _richardson(lambda t: _richardson(lambda s: loss(p0_D, c0 + t + s), hc), hc),
    }


# --------------------------------------------------------------------------------------------------
# Library side
# --------------------------------------------------------------------------------------------------


@functools.cache
def _ad_suite(model: str, op: str, dtype) -> Callable:
    """Jitted ``(p_D, c) -> dict`` of the derivatives `_oracle` takes, forward-over-reverse and reverse-over-reverse."""
    fn = _library_op(model, op, dtype)

    def suite(p_D, c):
        w_D = jnp.asarray(_W_D, dtype=p_D.dtype)

        def loss(p_D, c):
            return jnp.dot(w_D, fn(p_D, c))

        grad_p = jax.grad(loss, argnums=0)
        return {
            "d_p": grad_p(p_D, c),
            "d_c": jax.grad(loss, argnums=1)(p_D, c),
            "d2_pp": jax.hessian(loss, argnums=0)(p_D, c),
            "d2_pp_rev": jax.jacrev(grad_p, argnums=0)(p_D, c),
            "d2_cp": jax.jacfwd(grad_p, argnums=1)(p_D, c),
            "d2_cp_rev": jax.jacrev(grad_p, argnums=1)(p_D, c),
            "d2_cc": jax.hessian(loss, argnums=1)(p_D, c),
        }

    return jax.jit(suite)


def _check_against_oracle(
    model: str, op: str, radius: float, c: float, dtype, direction: tuple[float, ...] = _DIR, tol: float | None = None
) -> None:
    p_D = jnp.asarray(_point(model, op, radius, c, direction), dtype=dtype)
    got = _ad_suite(model, op, dtype)(p_D, jnp.asarray(c, dtype=dtype))
    want = _oracle(model, op, radius, c, dtype, direction)
    tol = _TOL[dtype] if tol is None else tol
    where = f"|p| = {radius}, c = {c}, direction {direction}"
    for key in _KEYS:
        got_k = np.asarray(got[key], dtype=np.float64)
        assert np.all(np.isfinite(got_k)), f"{model}.{op} {key} not finite at {where}: {got_k}"
        err = np.max(np.abs(got_k - want[key]) / (1.0 + np.abs(want[key])))
        assert err <= tol, f"{model}.{op} {key} off by {err:.2e} (> {tol}) at {where}"


# --------------------------------------------------------------------------------------------------
# 1. The `_proj` clamp branch at small norms
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("radius", _PROJ_RADII)
@pytest.mark.parametrize(
    ("model", "op", "c"),
    [(model, op, c) for model, op, cs in _PROJ_CASES for c in cs],
    ids=[f"{model}-{op}-c{c}" for model, op, cs in _PROJ_CASES for c in cs],
)
def test_proj_window_second_derivatives(model, op, c, radius, dtype):
    _check_against_oracle(model, op, radius, c, dtype)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("model", ["poincare", "klein"])
def test_proj_batch_window_second_derivatives(model, dtype):
    """``proj_batch`` over rows at the origin, at small norms, inside and past the boundary (c = 1).

    The Hessian of ``Σ_b <w, proj_batch(X)_b>`` in ``X`` is block-diagonal: each diagonal block is checked against the
    finite differences of that row's own map, every off-diagonal block must be exactly zero.
    """
    c = 1.0
    m = _MANIFOLDS[model](dtype=dtype)
    radii_B = np.array([0.0, 1e-15, 1e-14, 1e-13, 1e-12, 0.5, 2.0])
    x_BD = jnp.asarray(radii_B[:, None] * _DIR_D, dtype=dtype)
    w_D = jnp.asarray(_W_D, dtype=dtype)

    def loss(x_BD, c):
        return jnp.sum(m.proj_batch(x_BD, c) @ w_D)

    hess_BDBD = np.asarray(jax.jit(jax.hessian(loss))(x_BD, jnp.asarray(c, dtype)), dtype=np.float64)
    d2_cx_BD = np.asarray(jax.jit(jax.jacfwd(jax.grad(loss), argnums=1))(x_BD, jnp.asarray(c, dtype)), dtype=np.float64)
    assert np.all(np.isfinite(hess_BDBD)) and np.all(np.isfinite(d2_cx_BD))
    tol = _TOL[dtype]
    for b, radius in enumerate(radii_B):
        want = _oracle(model, "proj", float(radius), c, dtype)
        off_diag = np.delete(hess_BDBD[b], b, axis=1)
        assert np.all(off_diag == 0.0), f"row {b}: Hessian couples rows"
        for got_k, want_k in ((hess_BDBD[b, :, b, :], want["d2_pp"]), (d2_cx_BD[b], want["d2_cp"])):
            err = np.max(np.abs(got_k - want_k) / (1.0 + np.abs(want_k)))
            assert err <= tol, f"{model}.proj_batch row {b} (|x| = {radius}) off by {err:.2e}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("radius", (0.0, 1e-30, 1e-20, 1e-17, 6e-16))
def test_proj_derivatives_where_the_cap_is_below_the_norm_floor(radius, dtype):
    """At ``c = 1e31`` the cap ``max_norm = (1 - eps^0.75)/√c ≈ 3.2e-16`` lies below ``MIN_NORM``; ``proj`` clamps at it.

    A point inside the cap (norm up to 1e-17, the origin included) is returned unchanged: gradient ``w``, Hessian 0,
    ``∂²/∂c∂x = 0``. A point between the cap and ``MIN_NORM`` (6e-16) lands on the cap, ``proj(x) = max_norm·x̂``, with
    gradient ``(max_norm/‖x‖)(I - x̂x̂ᵀ)w`` and ``∂²/∂c∂x`` that gradient times ``-1/(2c)``. Fails on 2.1.0, whose tested
    norm and divisor were floored at ``MIN_NORM``: every point below it was scaled by ``max_norm/MIN_NORM = 0.32``, so
    points inside the cap moved and the 6e-16 point landed at 1.9e-16. Float32 checks the value and the gradient only
    at the capped point, whose second derivatives (``∝ 1/‖x‖³``) overflow float32, and the ``c``-derivatives nowhere,
    since they underflow at this ``c`` (``c^-1.5 ≈ 3e-47``).
    """
    c = 1e31
    eps = float(np.finfo(dtype).eps)
    max_norm = (1.0 - eps**0.75) / np.sqrt(float(np.asarray(c, dtype=dtype)))
    p_D = jnp.asarray(radius * _DIR_D, dtype=dtype)
    m = hj.manifolds.Poincare(dtype=dtype)
    capped = radius > max_norm
    want_x = max_norm * _DIR_D if capped else np.asarray(p_D, np.float64)
    np.testing.assert_allclose(np.asarray(m.proj(p_D, c), np.float64), want_x, rtol=_TOL[dtype], atol=0)
    got = {key: np.asarray(val, np.float64) for key, val in _ad_suite("poincare", "proj", dtype)(p_D, c).items()}
    tol = _TOL[dtype]
    if capped:
        d_p = max_norm / radius * (_W_D - _DIR_D * (_DIR_D @ _W_D))
        np.testing.assert_allclose(got["d_p"], d_p, rtol=tol, err_msg="d_p")
        if dtype == jnp.float64:
            for key in ("d2_cp", "d2_cp_rev"):
                np.testing.assert_allclose(got[key], -d_p / (2.0 * c), rtol=tol, err_msg=key)
        return
    for key, val in got.items():
        assert np.all(np.isfinite(val)), f"{key} not finite at |x| = {radius}: {val}"
    np.testing.assert_array_equal(got["d_p"], np.asarray(jnp.asarray(_W_D, dtype), np.float64))
    for key in ("d2_pp", "d2_pp_rev", "d2_cp", "d2_cp_rev"):
        assert np.all(got[key] == 0.0), key


# --------------------------------------------------------------------------------------------------
# 2. HalfSpace exp map at a zero or tiny step
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("radius", _HS_RADII)
@pytest.mark.parametrize("c", _HS_CURVATURES)
@pytest.mark.parametrize("op", _HS_OPS)
def test_halfspace_origin_second_derivatives(op, c, radius, dtype):
    _check_against_oracle("halfspace", op, radius, c, dtype)


# Step directions in the chart: the oblique one above, vertical up and down, horizontal.
_HS_DIRECTIONS = {"oblique": _DIR, "up": (0.0, 0.0, 1.0), "down": (0.0, 0.0, -1.0), "horizontal": (0.6, 0.8, 0.0)}
# Step lengths θ = ‖v‖/x_n: tiny, small, and either side of the series/closed-form seam of `_sinhc`/`_cosh_sqrt`
# (θ = 1/4) and of the switch to the upward rearrangement (θ = 1/2, taken only by steps with v_n > 0).
_HS_THETAS = (1e-14, 1e-4, 0.25 * (1 - 1e-3), 0.25 * (1 + 1e-3), 0.5 * (1 - 1e-4), 0.5 * (1 + 1e-4))
# (op, c): expmap_0 at o = e_n/√c (x_n = 1/√c) and expmap at `_X_HS_D`, which ignores c
_HS_STEP_CASES = (("expmap_0", 1.0), ("expmap_0", 2.5), ("expmap", 1.0))


def _hs_step_radius(op: str, c: float, theta: float) -> float:
    """``‖v‖`` of the step whose scaled length ``‖v‖/x_n`` is ``theta``."""
    return theta / np.sqrt(c) if op == "expmap_0" else theta * float(_X_HS_D[-1])


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("theta", _HS_THETAS)
@pytest.mark.parametrize("direction", list(_HS_DIRECTIONS))
@pytest.mark.parametrize(("op", "c"), _HS_STEP_CASES, ids=[f"{op}-c{c}" for op, c in _HS_STEP_CASES])
def test_halfspace_expmap_second_derivatives_by_direction_and_seam(op, c, direction, theta, dtype):
    """Every step direction, tiny steps, and both sides of the series seam and of the upward-branch switch."""
    _check_against_oracle("halfspace", op, _hs_step_radius(op, c, theta), c, dtype, _HS_DIRECTIONS[direction])


@pytest.mark.parametrize("theta", (0.0, 1e-4, 0.25 * (1 - 1e-2), 0.25 * (1 + 1e-2), 0.5 * (1 + 1e-2)))
@pytest.mark.parametrize("direction", list(_HS_DIRECTIONS))
def test_halfspace_expmap_second_derivatives_in_bfloat16(direction, theta):
    """bfloat16: ``_sinhc``/``_cosh_sqrt`` take their bfloat16 term counts; every derivative is finite and close.

    The oracle is the float64 finite differences at the bfloat16-rounded point; the tolerance (relative to
    ``1 + |oracle|``) is a few bfloat16 eps (``2^-7``).
    """
    op, c = "expmap_0", 1.0
    _check_against_oracle("halfspace", op, _hs_step_radius(op, c, theta), c, jnp.bfloat16, _HS_DIRECTIONS[direction], tol=4e-2)


def test_halfspace_expmap_jacobian_at_zero_step_float32():
    """Float32 counterpart of ``test_halfspace.py``'s float64 check: ``d exp_x(v)/dv`` at ``v = 0`` is ``I`` on CPU.

    Reverse mode: off-diagonal exactly 0 and diagonal within one ulp of 1 (the tolerance that test documents).
    Forward mode: within one ulp everywhere. At ``o`` and at sampled bases of several heights.
    """
    if jax.default_backend() != "cpu":
        pytest.skip("float32 bit-exact equality is CPU-only (XLA:GPU's float32 divide is approximate)")
    m = hj.manifolds.HalfSpace(dtype=jnp.float32)
    ulp = float(np.finfo(np.float32).eps)
    rng = np.random.default_rng(3)
    for c in _HS_CURVATURES:
        o_D = np.array([0.0, 0.0, 0.0, 0.0, 1.0 / np.sqrt(c)])
        sampled_BD = np.concatenate([rng.standard_normal((24, 4)), np.exp(rng.uniform(-3, 3, (24, 1)))], axis=1)
        bases_BD = jnp.asarray(np.concatenate([o_D[None], sampled_BD]), dtype=jnp.float32)
        zero_D = jnp.zeros(5, jnp.float32)
        for name, jac_fn, atol, diag_atol in (("jacfwd", jax.jacfwd, ulp, ulp), ("jacrev", jax.jacrev, 0.0, ulp)):
            jac_BDD = np.asarray(jax.vmap(jac_fn(m.expmap, argnums=0), in_axes=(None, 0, None))(zero_D, bases_BD, c))
            jac0_DD = np.asarray(jac_fn(lambda v, c=c: m.expmap_0(v, c))(zero_D))
            for what, got_BDD in (("expmap", jac_BDD), ("expmap_0", jac0_DD[None])):
                err_BDD = np.abs(got_BDD - np.eye(5))
                diag = np.eye(5, dtype=bool)
                assert np.all(err_BDD[:, ~diag] <= atol), f"{what} {name} c={c}: off-diagonal {err_BDD[:, ~diag].max()}"
                assert np.all(err_BDD[:, diag] <= diag_atol), f"{what} {name} c={c}: diagonal {err_BDD[:, diag].max()}"


# --------------------------------------------------------------------------------------------------
# 3. and 4. Möbius addition: the clamp of a tiny result, and the denominator with a tiny operand
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("radius", _ADD_CLAMP_RADII)
@pytest.mark.parametrize(
    ("model", "op", "c"),
    [(model, op, c) for model, op, cs in _ADD_CLAMP_CASES for c in cs],
    ids=[f"{model}-{op}-c{c}" for model, op, cs in _ADD_CLAMP_CASES for c in cs],
)
def test_addition_clamp_window_second_derivatives(model, op, c, radius, dtype):
    _check_against_oracle(model, op, radius, c, dtype)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize(
    ("model", "op", "c"),
    [(model, op, c) for model, op, cs in _ADD_CAPPED_CASES for c in cs],
    ids=[f"{model}-{op}-c{c}" for model, op, cs in _ADD_CAPPED_CASES for c in cs],
)
def test_addition_capped_row_second_derivatives(model, op, c, dtype):
    """The clamped branch itself: ``max_norm·(x ⊕ y)/‖x ⊕ y‖`` for a result past the cap (operand at ``2/√c``)."""
    radius = 2.0 / np.sqrt(c)
    p_D = jnp.asarray(_point(model, op, radius, c), dtype=dtype)
    out_D = np.asarray(_library_op(model, op, dtype)(p_D, jnp.asarray(c, dtype=dtype)), dtype=np.float64)
    max_norm = (1.0 - float(jnp.finfo(dtype).eps) ** 0.75) / np.sqrt(c)
    assert np.isclose(np.linalg.norm(out_D), max_norm, rtol=1e-4), "the row is not on the cap"
    _check_against_oracle(model, op, radius, c, dtype)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("radius", _ADD_DENOM_RADII)
@pytest.mark.parametrize(
    ("model", "op", "c"),
    [(model, op, c) for model, op, cs in _ADD_DENOM_CASES for c in cs],
    ids=[f"{model}-{op}-c{c}" for model, op, cs in _ADD_DENOM_CASES for c in cs],
)
def test_addition_denominator_small_operand_second_derivatives(model, op, c, radius, dtype):
    _check_against_oracle(model, op, radius, c, dtype)


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("denominator", 2),
        ("stereographic_addition", 1),
        ("stereographic_ptransp", 1),
        ("poincare_ptransp", 0),
        ("poincare_gyration", 0),
    ],
)
def test_denominator_backward_keeps_no_extra_vectors(name, kept, capsys):
    """The literal ``c ≤ 0`` form must not make the backward pass keep extra ``(D,)`` vectors.

    Selecting between the two products of the shared reduction, not between their factors, keeps ``w`` and the
    inputs only (and, called on its own, the signed sum of the ``c > 0`` form). Selecting the factors
    (``where(·, w, x) * where(·, w, y)``) kept both selected vectors as well: the compiled temp memory of
    ``value_and_grad`` of Poincaré ``ptransp`` and Stereographic ``addition`` rose 1.18-1.29x (float32, B = 2048).
    Stereographic ``ptransp`` builds the ``c ≤ 0`` branch inside ``_gyration`` (it dispatches on a traced ``c``);
    Poincaré ``ptransp`` and ``gyration`` pass ``positive_c=True`` to ``_gyration``, so their denominator builds
    only the ``c > 0`` form and keeps no vector at all.

    Counted from ``jax.ad_checkpoint.print_saved_residuals``: the vectors the denominator itself keeps, arguments
    and quotients excluded. Which residuals JAX keeps for the rest of an op is its own choice and changes between
    releases; quotients are the case in point: jax 0.12.1 saves the quotient ``x / r`` of a division (a vector here)
    where earlier releases saved ``r⁻²`` (a scalar), which added two vectors to every count here and dropped others
    from the surrounding ops.
    """
    import jax.ad_checkpoint

    from hyperbolix.manifolds._gyrovector_core import _mobius_denominator

    x_D = jnp.linspace(0.01, 0.05, 16, dtype=jnp.float32)
    y_D = jnp.linspace(-0.04, 0.02, 16, dtype=jnp.float32)
    z_D = jnp.linspace(0.3, -0.1, 16, dtype=jnp.float32)
    cases = {
        "denominator": (lambda x, y, c: _mobius_denominator(x, y, c, sign=1), (x_D, y_D, jnp.float32(-1.0))),
        "stereographic_addition": (hj.manifolds.Stereographic(dtype=jnp.float32).addition, (x_D, y_D, jnp.float32(-1.0))),
        "stereographic_ptransp": (
            hj.manifolds.Stereographic(dtype=jnp.float32).ptransp,
            (x_D, y_D, z_D, jnp.float32(-1.0)),
        ),
        "poincare_ptransp": (hj.manifolds.Poincare(dtype=jnp.float32).ptransp, (x_D, y_D, z_D, jnp.float32(1.0))),
        "poincare_gyration": (hj.manifolds.Poincare(dtype=jnp.float32).gyration, (x_D, y_D, z_D, jnp.float32(1.0))),
    }
    fn, args = cases[name]
    capsys.readouterr()
    jax.ad_checkpoint.print_saved_residuals(fn, *args)
    lines = capsys.readouterr().out.splitlines()
    vectors = [
        line
        for line in lines
        if line.startswith("f32[16]") and line.endswith("(_mobius_denominator)") and " output of div " not in line
    ]
    if kept:
        msg = "no residual attributed to the denominator (it keeps w): the output format changed?\n"
        assert vectors, msg + "\n".join(lines)
    else:  # format sanity check from another line of the same op
        assert any(line.endswith("(_gyration)") for line in lines), "no residual attributed to _gyration\n" + "\n".join(lines)
    assert len(vectors) <= kept, "\n".join(vectors)


def test_gpu_hlo_memory_traffic_regressions(on_gpu):
    """Pin compiled XLA:GPU byte-traffic ratios of the Tier 1 speedups so fusion regressions fail loudly."""
    if not on_gpu:
        pytest.skip("GPU-only compiled HLO byte-traffic check")

    B = 4096
    c_s = jax.ShapeDtypeStruct((), jnp.float32)
    p = hj.manifolds.Poincare(dtype=jnp.float32)
    h = hj.manifolds.Hyperboloid(dtype=jnp.float32)

    def traffic_ratio(fn, args, min_bytes):
        compiled = jax.jit(fn).lower(*args).compile()
        ca = compiled.cost_analysis()
        if isinstance(ca, list):
            ca = ca[0]
        return ca["bytes accessed"] / min_bytes

    x32 = jax.ShapeDtypeStruct((B, 32), jnp.float32)
    x128 = jax.ShapeDtypeStruct((B, 128), jnp.float32)
    h33 = jax.ShapeDtypeStruct((B, 33), jnp.float32)
    h129 = jax.ShapeDtypeStruct((B, 129), jnp.float32)

    # 2-sum _scaled_sq keeps Pass 1 at 7 <= 8 reductions (2.40x vs 2.97x / 3.35x).
    assert (
        traffic_ratio(lambda x, y, c: jax.vmap(h.dist, in_axes=(0, 0, None))(x, y, c), (h33, h33, c_s), B * (2 * 33 + 1) * 4)
        <= 2.60
    )
    # Scalar x0 avoids re-reducing res_rest inside _proj.
    assert traffic_ratio(lambda v, c: jax.vmap(h.expmap_0, in_axes=(0, None))(v, c), (h33, c_s), B * (2 * 33) * 4) <= 1.70
    # Unified _ptransp_spatial + barrier(res0): lower traffic than v2.1.0 (4.83x vs 6.09x) and no reduction pulled
    # into a concatenate fusion (which XLA:GPU lowers to a serial lane-0 loop).
    h_ptransp_compiled = (
        jax.jit(lambda v, x, y, c: jax.vmap(h.ptransp, in_axes=(0, 0, 0, None))(v, x, y, c))
        .lower(h33, h33, h33, c_s)
        .compile()
    )
    h_ptransp_ca = h_ptransp_compiled.cost_analysis()
    if isinstance(h_ptransp_ca, list):
        h_ptransp_ca = h_ptransp_ca[0]
    assert h_ptransp_ca["bytes accessed"] / (B * (4 * 33) * 4) <= 5.20
    assert not any("concatenate" in blk and "reduce(" in blk for blk in h_ptransp_compiled.as_text().split("\n\n"))
    # positive_c=True eliminates the c <= 0 reduction pass in Poincare ptransp and gyration.
    assert (
        traffic_ratio(
            lambda v, x, y, c: jax.vmap(p.ptransp, in_axes=(0, 0, 0, None))(v, x, y, c), (x32, x32, x32, c_s), B * (4 * 32) * 4
        )
        <= 2.00
    )
    assert (
        traffic_ratio(
            lambda x, y, z, c: jax.vmap(p.gyration, in_axes=(0, 0, 0, None))(x, y, z, c),
            (x32, x32, x32, c_s),
            B * (4 * 32) * 4,
        )
        <= 2.00
    )
    # V1 one-pass safe_norm works at both D=32 and D=128 (> 64, pinning the c_lo fix).
    assert traffic_ratio(lambda v, c: jax.vmap(p.expmap_0, in_axes=(0, None))(v, c), (x32, c_s), B * (2 * 32) * 4) <= 1.75
    assert traffic_ratio(lambda v, c: jax.vmap(p.expmap_0, in_axes=(0, None))(v, c), (x128, c_s), B * (2 * 128) * 4) <= 1.75
    assert traffic_ratio(lambda y, c: jax.vmap(h.logmap_0, in_axes=(0, None))(y, c), (h129, c_s), B * (2 * 129) * 4) <= 1.75
    # Shared _logmap_and_sqdist avoids a separate frechet_variance pass (11.07x vs 13.10x).
    from hyperbolix.manifolds.poincare import _logmap_and_sqdist

    m32 = jax.ShapeDtypeStruct((32,), jnp.float32)

    def _shared_logmap_var_loss(x_BD, m_D, c):
        v_BD, sq_B = jax.vmap(_logmap_and_sqdist, in_axes=(0, None, None))(x_BD, m_D, c)
        return jnp.sum(v_BD**2) + jnp.mean(sq_B)

    assert traffic_ratio(jax.value_and_grad(_shared_logmap_var_loss, argnums=(0, 1)), (x32, m32, c_s), B * 32 * 4) <= 11.80


# --------------------------------------------------------------------------------------------------
# 5. Hyperboloid and proper-velocity ``ptransp`` and ``expmap`` away from the origin (1.7.0)
# --------------------------------------------------------------------------------------------------
#
# The scalar is ``L(z) = <w, f(z)_spatial>`` with ``z = (v_s, x_s, [y_s,] c)`` and the hyperboloid time slots rebuilt
# inside (``x₀ = sqrt(1/c + ‖x_s‖²)``, ``v₀ = ⟨x_s, v_s⟩/x₀``), so its gradient holds every first derivative and its
# Hessian the mixed ``∂²/∂c∂p`` and every pure second derivative. Oracle: central differences (step 1e-5) of float64
# values for the gradient and of the float64 ``jax.grad`` for the Hessian; the gradient is right in 1.6 wherever the
# Hessian was wrong, so the oracle does not share the second-derivative code under test. Errors are relative to
# ``max(1, largest oracle entry)``: at the origin with a zero step the true Hessian is exactly zero, and an error
# relative to the finite differences' own noise there would mean nothing.
#
# 1.6 transport took ``C = cosh(θ/2)`` and the angular term from the norms of ``_polar_frame`` (the chord), whose
# squares have a zero Hessian where the true one is ``2·I``: its Hessian was off by 0.3 at ``y = x`` and 0.4 at ``y``
# on ``x``'s ray (float64, ``c = 0.7``, ``x`` at scaled radius 1), both models. Points are given by their scaled
# spatial radius ``√c·‖p_s‖`` along ``_DIR_D``.

_HP_C = 0.7
_HP_V_D = np.array([0.3, -0.7, 0.5])  # the transported tangent's spatial part
_HP_OFF_D = np.array([0.8, 0.0, -0.6])  # orthogonal to _DIR_D: a target off x's ray


def _hp_point(radius: float, direction: np.ndarray = _DIR_D) -> np.ndarray:
    return radius / np.sqrt(_HP_C) * np.asarray(direction)


# (x_s, y_s); the first two are the 1.6 defect, the rest cover the origin and both near-origin regions
_HP_PTRANSP_CASES = {
    "y=x": (_hp_point(1.0), _hp_point(1.0)),
    "y on x's ray at 2": (_hp_point(1.0), _hp_point(2.0)),
    "x=y=origin": (_hp_point(0.0), _hp_point(0.0)),
    "x=origin y=1": (_hp_point(0.0), _hp_point(1.0, _HP_OFF_D)),
    "x=1 y=origin": (_hp_point(1.0), _hp_point(0.0)),
    "x=sinh8 y=origin": (_hp_point(np.sinh(8.0)), _hp_point(0.0)),
    "x=1 y=1.5 off the ray": (_hp_point(1.0), _hp_point(1.5, _HP_OFF_D)),
}


def _hp_lift(p_s, c):
    return jnp.concatenate([jnp.sqrt(1.0 / c + p_s @ p_s)[None], p_s])


def _hp_ptransp(model: str, dtype) -> Callable:
    """``(v_s, x_s, y_s, c) -> (D,)`` through the public ``ptransp`` of ``model``."""
    if model == "pv":
        return hj.manifolds.ProperVelocity(dtype=dtype).ptransp
    manifold = hj.manifolds.Hyperboloid(dtype=dtype)

    def fn(v_s, x_s, y_s, c):
        x_A, y_A = _hp_lift(x_s, c), _hp_lift(y_s, c)
        v_A = jnp.concatenate([(x_s @ v_s / x_A[0])[None], v_s])
        return manifold.ptransp(v_A, x_A, y_A, c)[1:]

    return fn


def _hp_derivative_errors(make_loss: Callable, z0_Z: np.ndarray, dtype, h: float = 1e-5) -> dict[str, float]:
    """Gradient and both Hessian modes of ``make_loss(dtype)`` against central differences in float64.

    The oracle is taken at the input rounded to ``dtype`` (what the code under test sees): differences of the float64
    loss for the gradient, of the float64 ``jax.grad`` for the Hessian. Errors are relative to ``max(1, largest
    oracle entry)``; a non-finite entry counts as ``inf``.
    """
    z0_64 = jnp.asarray(np.asarray(z0_Z, dtype=dtype), dtype=jnp.float64)
    loss64 = jax.jit(make_loss(jnp.float64))
    grad64 = jax.jit(jax.grad(loss64))
    e_ZZ = np.eye(z0_64.size)
    fd_grad = np.array([(float(loss64(z0_64 + h * e)) - float(loss64(z0_64 - h * e))) / (2.0 * h) for e in e_ZZ])
    fd_hess = np.stack([(np.asarray(grad64(z0_64 + h * e)) - np.asarray(grad64(z0_64 - h * e))) / (2.0 * h) for e in e_ZZ])
    loss = make_loss(dtype)
    z0 = jnp.asarray(z0_64, dtype=dtype)
    got = {
        "grad": jax.jit(jax.grad(loss))(z0),
        "jacfwd(jacrev)": jax.jit(jax.jacfwd(jax.jacrev(loss)))(z0),
        "jacrev(jacrev)": jax.jit(jax.jacrev(jax.jacrev(loss)))(z0),
    }
    errors = {}
    for name, value in got.items():
        value = np.asarray(value, dtype=np.float64)
        want = fd_grad if name == "grad" else fd_hess
        finite = np.all(np.isfinite(value))
        scale = max(1.0, float(np.max(np.abs(want))))
        errors[name] = float(np.max(np.abs(value - want))) / scale if finite else float("inf")
    return errors


def _hp_ptransp_loss(model: str, dtype) -> Callable:
    fn = _hp_ptransp(model, dtype)
    w_D = jnp.asarray(_W_D, dtype=dtype)
    return lambda z: w_D @ fn(z[0:3], z[3:6], z[6:9], z[9])


@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
@pytest.mark.parametrize("case", list(_HP_PTRANSP_CASES))
def test_ptransp_second_derivatives_against_finite_differences(model, case):
    """Float64, ``c = 0.7``, ``D = 3``, bound 1e-6 (measured 4.5e-11; 1.6: 0.42 at ``y = x``, 1.0 on the ray)."""
    x_s, y_s = _HP_PTRANSP_CASES[case]
    z0 = np.concatenate([_HP_V_D, x_s, y_s, [_HP_C]])
    errors = _hp_derivative_errors(functools.partial(_hp_ptransp_loss, model), z0, jnp.float64)
    assert max(errors.values()) <= 1e-6, f"{model} {case}: {errors}"


# ``expmap`` (1.7.0): 1.6 divided ``sinh(θ)·v`` by the floored norm ``θ = √c·‖v‖_x``, which normalizes a direction, so
# its float32 Hessian was NaN for tangent norms up to 1e-13 at every base point and wrong at 1e-8 (errors 7 to 10 at
# radius ≤ 1), and its float64 Hessian was wrong (relative error 1.0) at ``v = 0`` to 1e-15 away from the origin, both
# models. 1.7 takes ``θ²`` as a polynomial in ``v`` into the smooth ``_cosh_sqrt``/``_sinhc``.

_HP_VDIR_D = _HP_V_D / np.linalg.norm(_HP_V_D)
# (scaled base radius, tangent norm)
_HP_EXPMAP_E1_CASES = [(radius, v_norm) for radius in (1.0, np.sinh(8.0)) for v_norm in (0.0, 1e-20, 1e-15)]
_HP_EXPMAP_E2_CASES = [
    (radius, v_norm) for radius in (0.0, 1e-3, 1.0, np.sinh(8.0)) for v_norm in (0.0, 1e-20, 1e-15, 1e-13, 1e-8)
]


def _hp_expmap(model: str, dtype) -> Callable:
    """``(v_s, x_s, c) -> (D,)`` through the public ``expmap`` of ``model``."""
    if model == "pv":
        return hj.manifolds.ProperVelocity(dtype=dtype).expmap
    manifold = hj.manifolds.Hyperboloid(dtype=dtype)

    def fn(v_s, x_s, c):
        x_A = _hp_lift(x_s, c)
        v_A = jnp.concatenate([(x_s @ v_s / x_A[0])[None], v_s])
        return manifold.expmap(v_A, x_A, c)[1:]

    return fn


def _hp_expmap_loss(model: str, dtype) -> Callable:
    fn = _hp_expmap(model, dtype)
    w_D = jnp.asarray(_W_D, dtype=dtype)
    return lambda z: w_D @ fn(z[0:3], z[3:6], z[6])


def _hp_expmap_errors(model: str, case: tuple[float, float], dtype) -> dict[str, float]:
    radius, v_norm = case
    z0 = np.concatenate([v_norm * _HP_VDIR_D, _hp_point(radius), [_HP_C]])
    return _hp_derivative_errors(functools.partial(_hp_expmap_loss, model), z0, dtype)


@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
@pytest.mark.parametrize("case", _HP_EXPMAP_E1_CASES, ids=[f"x={r:.3g}-v={v:g}" for r, v in _HP_EXPMAP_E1_CASES])
def test_expmap_second_derivatives_at_a_zero_or_tiny_step_float64(model, case):
    """Float64, base point at scaled radius 1 and sinh 8, ``‖v‖ = 0, 1e-20, 1e-15``: bound 1e-6 (measured 1.7e-11; 1.6:
    0.65 and 1.0)."""
    errors = _hp_expmap_errors(model, case, jnp.float64)
    assert max(errors.values()) <= 1e-6, f"{model} {case}: {errors}"


@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
@pytest.mark.parametrize("case", _HP_EXPMAP_E2_CASES, ids=[f"x={r:.3g}-v={v:g}" for r, v in _HP_EXPMAP_E2_CASES])
def test_expmap_second_derivatives_at_a_zero_or_tiny_step_float32(model, case):
    """Float32 derivatives finite and within 3e-5 of the float64 oracle at the float32-rounded input (measured
    7.4e-8; 1.6: NaN for ``‖v‖ <= 1e-13``, error 0.13 to 16 at 1e-8)."""
    errors = _hp_expmap_errors(model, case, jnp.float32)
    assert max(errors.values()) <= 3e-5, f"{model} {case}: {errors}"


# An exactly radial tangent of ordinary length: base point and tangent on a coordinate axis, so the tangent's component
# across x̂ is exactly 0 in floating point. 1.6 took ``safe_norm`` of that component, whose square has a zero Hessian
# there where the true one is ``2·I``.
_HP_AXIS_D = np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
@pytest.mark.parametrize("radius", [1.0, np.sinh(8.0)], ids=["x=1", "x=sinh8"])
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["outward", "inward"])
def test_expmap_second_derivatives_for_an_exactly_radial_tangent(sign, radius, model, dtype):
    """``v = ±x̂`` with ``‖v‖ = 1``: bound 1e-6 in float64 and 3e-5 in float32 against the float64 oracle
    (measured at most 5.1e-9 / 1.2e-7; 1.6: 0.32 to 0.56 at radius 1 and 1.0 at sinh 8, both dtypes, both models)."""
    z0 = np.concatenate([sign * _HP_AXIS_D, _hp_point(radius, _HP_AXIS_D), [_HP_C]])
    errors = _hp_derivative_errors(functools.partial(_hp_expmap_loss, model), z0, dtype)
    bound = 1e-6 if dtype == jnp.float64 else 3e-5
    assert max(errors.values()) <= bound, f"{model} radius={radius:.3g} sign={sign}: {errors}"


def _hp_expmap_seam_errors(model: str, side: str) -> dict[str, float]:
    """Float32 value and Jacobian against float64 for a step of length 3 at base radius 0.1·(1 ± 1e-3)."""
    factor = 1.0 - 1e-3 if side == "-" else 1.0 + 1e-3
    z0 = np.concatenate([3.0 * _HP_VDIR_D, _hp_point(0.1 * factor), [_HP_C]]).astype(np.float32)
    errors = {}
    for name, make in (("value", _hp_expmap_loss), ("jacobian", lambda m, d: jax.jacfwd(_hp_expmap_loss(m, d)))):
        got = np.asarray(jax.jit(make(model, jnp.float32))(jnp.asarray(z0)), dtype=np.float64)
        want = np.asarray(jax.jit(make(model, jnp.float64))(jnp.asarray(z0, dtype=jnp.float64)))
        scale = max(1.0, float(np.max(np.abs(want))))
        errors[name] = float(np.max(np.abs(got - want))) / scale if np.all(np.isfinite(got)) else float("inf")
    return errors


@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
@pytest.mark.parametrize("side", ["-", "+"])
def test_expmap_is_continuous_across_the_near_origin_threshold(model, side):
    """Base radius ``0.1·(1 ± 1e-3)``, where the geodesic length switches between the Cartesian and the split form:
    float32 value and Jacobian within 5e-6 of float64 relative to ``max(1, |reference|)`` (measured 5.3e-7)."""
    errors = _hp_expmap_seam_errors(model, side)
    assert max(errors.values()) <= 5e-6, f"{model} {side}: {errors}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("where", ["v", "x", "c"])
@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
def test_expmap_keeps_non_finite_inputs_non_finite(model, where, dtype):
    """A NaN in ``v``, ``x`` or ``c`` gives a non-finite result."""
    v_s = jnp.asarray(_HP_V_D, dtype=dtype)
    x_s = jnp.asarray(_hp_point(2.0), dtype=dtype)
    c = jnp.asarray(_HP_C, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    if where == "v":
        v_s = v_s.at[1].set(nan)
    elif where == "x":
        x_s = x_s.at[0].set(nan)
    else:
        c = nan
    out = np.asarray(_hp_expmap(model, dtype)(v_s, x_s, c))
    assert not np.all(np.isfinite(out)), f"NaN in {where} gave the finite {out}"
