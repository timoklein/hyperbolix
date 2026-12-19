"""The two-point maps of the ball models: Poincaré ``expmap``, Stereographic ``expmap`` and Poincaré ``logmap``.

Before 1.7.0 Poincaré ``expmap`` built the ball point ``tanh(θ/2)·v̂/√c`` of the step and added it to ``x``. Its gap
``1 - tanh(θ/2)`` is not representable once ``e^{-θ}`` falls below a few eps, and the ``tanh`` wrapper clipped at
``1 - 10·eps``: long inward steps saturated from a scaled step length ``θ`` of about 14.3 (float32) / 34.4 (float64).
Float32, base point on an axis at scaled radius 10, inward step of length 18: radius 4.34 for a true 8.0, and
``∂y₀/∂v₀ = -0.94`` for a true 7.39. Its normalised direction and floored norm also made the second derivatives NaN
at ``v = 0`` and at norms 1e-20 to 1e-13 (float32), and wrong at 1e-8 (both dtypes). Stereographic ``expmap`` had the
same, and a ``tan`` pole at step angle π for ``c < 0``. Poincaré ``logmap`` had right values but NaN or wrong second
derivatives at tiny ``y - x``.

The oracles here are independent of the library code:

- values: closed forms on an axis (float64 from the stored inputs), the textbook maps in NumPy float64, or the float64
  library on the float32-valued inputs where the float32 result is the one tested;
- derivatives: central finite differences (Richardson-extrapolated) of the textbook maps in NumPy float64, at the
  inputs rounded to the tested dtype, never autodiff of the same code.

Dimension key: D point dimension, B rows of a batch, P parameters of a map ``g(p)``, ``p = (v or y, x, c)``, P = 2D + 1
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Poincare, Stereographic
from hyperbolix.manifolds import poincare as poincare_module
from hyperbolix.manifolds import stereographic as stereographic_module

_DTYPES = [jnp.float32, jnp.float64]
_DTYPE_IDS = ["f32", "f64"]
_EPS_MN = {jnp.float32: float(np.finfo(np.float32).eps) ** 0.75, jnp.float64: float(np.finfo(np.float64).eps) ** 0.75}
_MANIFOLDS = {"poincare": Poincare, "stereographic": Stereographic}


# --------------------------------------------------------------------------------------------------
# Textbook references in NumPy long double (signed c: ball for c > 0, sphere for c < 0, Euclidean at 0)
# --------------------------------------------------------------------------------------------------

_LD = np.longdouble  # 64-bit mantissa on x86: the textbook forms' own cancellation stays far below the float64 tests


def _np_norm(a_D: np.ndarray) -> np.ndarray:
    return np.sqrt(a_D @ a_D)


def _np_tan_c(t, c):
    """``tan_κ(t)`` for the hyperbolix ``c = -κ``: ``tanh(√c·t)/√c``, ``tan(√-c·t)/√-c``, ``t`` at ``c = 0``."""
    if c > 0:
        return np.tanh(np.sqrt(c) * t) / np.sqrt(c)
    if c < 0:
        return np.tan(np.sqrt(-c) * t) / np.sqrt(-c)
    return t


def _np_mobius_add(x_D: np.ndarray, y_D: np.ndarray, c) -> np.ndarray:
    xy, x2, y2 = x_D @ y_D, x_D @ x_D, y_D @ y_D
    return ((1 + 2 * c * xy + c * y2) * x_D + (1 - c * x2) * y_D) / (1 + 2 * c * xy + c * c * x2 * y2)


def _np_expmap(v_D: np.ndarray, x_D: np.ndarray, c) -> np.ndarray:
    """``x ⊕ tan_κ(λ_x‖v‖/2)·v̂``, the textbook form."""
    v_norm = _np_norm(v_D)
    if v_norm == 0:
        return x_D.copy()
    lam = 2 / (1 - c * (x_D @ x_D))
    return _np_mobius_add(x_D, _np_tan_c(lam * v_norm / 2, c) * v_D / v_norm, c)


def _np_artan_c(s, c):
    """The inverse of :func:`_np_tan_c`: ``artanh(√c·s)/√c``, ``arctan(√-c·s)/√-c``, ``s`` at ``c = 0``."""
    if c > 0:
        return np.arctanh(np.sqrt(c) * s) / np.sqrt(c)
    if c < 0:
        return np.arctan(np.sqrt(-c) * s) / np.sqrt(-c)
    return s


def _np_logmap(y_D: np.ndarray, x_D: np.ndarray, c) -> np.ndarray:
    """``(2/λ_x)·artan_κ(‖(-x) ⊕ y‖)·((-x) ⊕ y)/‖(-x) ⊕ y‖``, the textbook form (signed c, so that the finite
    differences in ``c`` can step across ``c = 0``)."""
    u_D = _np_mobius_add(-x_D, y_D, c)
    u_norm = _np_norm(u_D)
    if u_norm == 0:
        return np.zeros_like(x_D)
    lam = 2 / (1 - c * (x_D @ x_D))
    return 2 / lam * _np_artan_c(u_norm, c) * u_D / u_norm


_NP_MAPS = {"expmap": _np_expmap, "logmap": _np_logmap}


def _np_scaled_dist(a_D: np.ndarray, b_D: np.ndarray, c: float) -> float:
    """``√|c|·d(a, b)`` in float64 on the ball (c > 0) or the sphere (c < 0, for ``d ≤ π/√k``).

    From ``‖a - b‖`` and the two gaps, ``2·asinh(u)`` or ``2·asin(u)`` with ``u = √|c|‖a - b‖/√(B_a·B_b)``: no
    cancellation for close points, unlike the textbook ``(-a) ⊕ b``.
    """
    a_D, b_D = np.asarray(a_D, np.float64), np.asarray(b_D, np.float64)
    u = np.sqrt(abs(c)) * np.linalg.norm(a_D - b_D) / np.sqrt((1 - c * a_D @ a_D) * (1 - c * b_D @ b_D))
    return float(2 * np.arcsinh(u) if c > 0 else 2 * np.arcsin(min(u, 1.0)))


# --------------------------------------------------------------------------------------------------
# Derivative oracle: central finite differences of the textbook maps
# --------------------------------------------------------------------------------------------------


def _richardson(fn: Callable[[float], np.ndarray], h) -> np.ndarray:
    """``d/dt fn(t)`` at ``t = 0``, Richardson-extrapolated from central differences with steps ``h`` and ``h/2``."""

    def central(step):
        return (np.asarray(fn(step)) - np.asarray(fn(-step))) / (2 * step)

    return (4 * central(h / 2) - central(h)) / 3


def _fd_oracle(
    op: str, p_P: np.ndarray, dim: int, rel: float = 1e-3, h_c: float | None = None, point_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Value ``(D,)``, Jacobian ``(D, P)`` and Hessian ``(D, P, P)`` of the textbook map at ``p_P``, in long double.

    The steps follow the scale on which the map varies: ``rel·B/√k`` for the points (``B`` the smaller gap
    ``1 - c‖·‖²`` of the points involved, at most 1) and ``rel·B·k/(1 + k·s)`` for ``c``, with ``k = |c|`` (1 for
    ``|c| < 1e-2``) and ``s = (λ_x‖step‖/2)²`` the squared Euclidean length of the step, through which ``c`` acts.
    ``h_c`` replaces the step in ``c``; ``point_scale`` multiplies the steps of the points.
    """
    np_map = _NP_MAPS[op]
    p_P = np.asarray(p_P, dtype=_LD)
    c0 = p_P[-1]
    k = abs(float(c0)) if abs(float(c0)) >= 1e-2 else 1.0
    x_D = p_P[dim : 2 * dim]
    step_D = p_P[:dim] - x_D if op == "logmap" else p_P[:dim]
    gaps = [1 - float(c0 * (x_D @ x_D))]
    if op == "logmap":
        gaps.append(1 - float(c0 * (p_P[:dim] @ p_P[:dim])))
    gap = min(min(gaps), 1.0)
    s = float(step_D @ step_D) / gaps[0] ** 2
    h_P = np.full(p_P.size, rel * gap / np.sqrt(k) * point_scale, dtype=_LD)
    h_P[-1] = rel * gap * k / (1 + k * s) if h_c is None else h_c
    e_PP = np.eye(p_P.size, dtype=_LD)

    def g(q_P: np.ndarray) -> np.ndarray:
        return np_map(q_P[:dim], q_P[dim : 2 * dim], q_P[-1])

    def d_dp(i: int, q_P: np.ndarray) -> np.ndarray:
        return _richardson(lambda t: g(q_P + t * e_PP[i]), h_P[i])

    n_p = p_P.size
    jac_DP = np.stack([d_dp(i, p_P) for i in range(n_p)], axis=-1)
    hess_DPP = np.zeros((dim, n_p, n_p), dtype=_LD)
    for i in range(n_p):
        for j in range(i, n_p):
            hess_DPP[:, i, j] = _richardson(lambda t, i=i, j=j: d_dp(j, p_P + t * e_PP[i]), h_P[i])
            hess_DPP[:, j, i] = hess_DPP[:, i, j]
    value_D, jac_DP, hess_DPP = (np.asarray(a, dtype=np.float64) for a in (g(p_P), jac_DP, hess_DPP))
    return value_D, jac_DP, hess_DPP


@functools.cache
def _ad_suite(manifold: str, op: str, dtype, dim: int) -> Callable:
    """Jitted ``p_P -> (value, jacrev, jacfwd(jacrev), jacrev(jacrev))`` of the library's class method."""
    m = _MANIFOLDS[manifold](dtype=dtype)
    method = getattr(m, op)

    def g(p_P):
        return method(p_P[:dim], p_P[dim : 2 * dim], p_P[2 * dim])

    return jax.jit(lambda p_P: (g(p_P), jax.jacrev(g)(p_P), jax.jacfwd(jax.jacrev(g))(p_P), jax.jacrev(jax.jacrev(g))(p_P)))


def _natural_unit(c: float, *wrt: str) -> float:
    """Natural size of ``d^k y/d(wrt...)``: points and tangents in units of ``1/√k``, ``c`` in units of ``k``."""
    k = abs(c) if abs(c) >= 1e-2 else 1.0
    unit = k**-0.5
    for name in wrt:
        unit /= k if name == "c" else k**-0.5
    return unit


def _block_errors(
    value_D, jac_DP, hess_fr_DPP, hess_rr_DPP, want: tuple[np.ndarray, np.ndarray, np.ndarray], c: float, dim: int
) -> dict[str, float]:
    """Max abs error of each block over ``max(its largest exact entry, its natural unit)``; inf if not finite."""
    sl = {"a": slice(0, dim), "x": slice(dim, 2 * dim), "c": slice(2 * dim, 2 * dim + 1)}
    blocks = {"value": (value_D, want[0], ())}
    for a in "axc":
        blocks[f"d/d{a}"] = (jac_DP[:, sl[a]], want[1][:, sl[a]], (a,))
    for mode, hess_DPP in (("fwd-rev", hess_fr_DPP), ("rev-rev", hess_rr_DPP)):
        for a, b in (("a", "a"), ("c", "a"), ("c", "c"), ("x", "x"), ("x", "a"), ("c", "x")):
            blocks[f"{mode} d2/d{a}d{b}"] = (hess_DPP[:, sl[a], sl[b]], want[2][:, sl[a], sl[b]], (a, b))
    errors = {}
    for name, (got, ref, wrt) in blocks.items():
        got = np.asarray(got, dtype=np.float64)
        if not np.all(np.isfinite(got)):
            errors[name] = np.inf
            continue
        scale = max(float(np.max(np.abs(ref))), _natural_unit(c, *("c" if w == "c" else "p" for w in wrt)))
        errors[name] = float(np.max(np.abs(got - ref))) / scale
    return errors


# --------------------------------------------------------------------------------------------------
# Derivative case list (dimension 2): every region, every seam, v = 0, the tiny norms, both signs of c
# --------------------------------------------------------------------------------------------------

_D2 = 2
_TINY_NORMS = (0.0, 1e-20, 1e-15, 1e-13, 1e-8, 1e-3)
# Relative offset of the two cases next to a seam. It has to exceed the rounding of the gap B_x in the stored inputs
# (eps/B_x, 1.2e-5 in float32 at scaled radius 6), or both cases land on one side; `_seam_side` checks that they do not.
_SIDES = (("-", 1 - 5e-4), ("+", 1 + 5e-4))
_SIGMA_SIDES = (("-", 1e-5), ("+", -1e-5))  # angle offsets from v ⟂ x
# float32 to 1e-3 (the spec's criterion; measured at most 3e-4). Float64 to 3e-8, more than three times the largest
# error measured where the points' gaps are at least 0.1 (4.7e-9). Next to the boundary (scaled radius 6, gap 0.01) the
# long-double finite differences themselves are off by up to 6.9e-6 (expmap) and 1.1e-6 (logmap), while the library is
# right to 2e-13 there (spec, mpmath; no step size does better: logs/2026-12-04_v1.7/P-ball/review/probe_fd_rel_a6.txt),
# so float64 keeps 1e-6 there. A block also passes within three times the finite differences' noise (the change from
# twice the step) where that is larger.
_DERIV_TOL = {jnp.float32: 1e-3, jnp.float64: 3e-8}
_DERIV_TOL_NEAR_BOUNDARY = {jnp.float32: 1e-3, jnp.float64: 1e-6}


def _case_gap(op: str, p_P: np.ndarray, c: float) -> float:
    """The smaller gap ``1 - c‖·‖²`` of the points of a case (the base point, and ``y`` for logmap)."""
    gaps = [1 - c * p_P[_D2 : 2 * _D2] @ p_P[_D2 : 2 * _D2]]
    if op == "logmap":
        gaps.append(1 - c * p_P[:_D2] @ p_P[:_D2])
    return float(min(gaps))


def _unit2(angle: float) -> np.ndarray:
    return np.array([np.cos(angle), np.sin(angle)])


def _frame_switch(v_D: np.ndarray, x_D: np.ndarray, c: float) -> float:
    """``kappa - 1/4`` of the far ``c > 0`` region in float64, whose sign selects the vector form."""
    gap = 1 - c * x_D @ x_D
    v_norm = np.linalg.norm(v_D)
    e = np.exp(-2 * np.sqrt(c) * v_norm / gap)
    sigma = np.sqrt(c) * x_D @ v_D / v_norm
    q = c * x_D @ x_D - sigma**2
    den = (1 + sigma + e * (1 - sigma)) ** 2 + (1 - e) ** 2 * q
    return gap * (1 - e * e) / den - 0.25


def _bisect(f: Callable[[float], float], lo: float, hi: float) -> float | None:
    f_lo = f(lo)
    if f_lo * f(hi) > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) * f_lo > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _seam_side(label: str, p_P: np.ndarray, c: float, dtype) -> tuple[float, float] | None:
    """For a seam case: the signed distance of the stored inputs ``p_P`` from the seam, relative to the seam's
    threshold, and the margin it needs so that the library's ``dtype`` rounding of the same predicate keeps its sign.

    Computed in long double from the stored inputs: ``16·half_sq - 1`` (near/far), ``4·kappa - 1`` (vector form),
    ``⟨x̂, v̂⟩`` (sigma) and ``16·u² - 1`` (logmap's arsinhc seam). The margin is ``20·eps/B``, ``B`` the smaller gap: the
    gap ``1 - c‖x‖²`` carries an absolute rounding of a few eps, relative ``eps/B`` (``20·eps`` for sigma).
    """
    if "seam" not in label:
        return None
    a_D, x_D = np.asarray(p_P[:_D2], dtype=_LD), np.asarray(p_P[_D2 : 2 * _D2], dtype=_LD)
    c_ = _LD(c)
    eps = float(np.finfo(np.dtype(dtype)).eps)
    gap = float(1 - c_ * (x_D @ x_D))
    if "near/far" in label:  # |half_sq| = |c|·‖v‖²/B_x², the signed one's magnitude
        return float(16 * abs(c_) * (a_D @ a_D) / _LD(gap) ** 2 - 1), 20 * eps / gap
    if "frame" in label:
        return float(4 * _frame_switch(a_D, x_D, c_)), 20 * eps / gap
    if "sigma" in label:
        return float((x_D @ a_D) / (_np_norm(x_D) * _np_norm(a_D))), 20 * eps
    gap_y = float(1 - c_ * (a_D @ a_D))  # arsinhc: a_D is y
    diff_D = a_D - x_D
    return float(16 * c_ * (diff_D @ diff_D) / _LD(gap * gap_y) - 1), 20 * eps / min(gap, gap_y)


def _expmap_cases(c: float) -> list[tuple[str, np.ndarray]]:
    """``(label, p)`` with ``p = (v, x, c)``: base points at scaled radius 0, 1, 6 (0, 1, 2.5 on the sphere)."""
    if c != 0 and abs(c) < 1e-2:
        # the curvature crossing 0: base point 0.5, v = 0, tiny steps and steps of norm 1 and 30 (near region), and
        # 1000 at |c| = 1e-6 (θ ≈ 2, far region; at |c| = 1e-3 that step leaves the float64 chart)
        x_D = 0.5 * _unit2(0.7)
        norms = (0.0, 1e-13, 1e-8, 1.0, 30.0, 1000.0) if abs(c) < 1e-5 else (0.0, 1e-13, 1e-8, 1.0, 30.0)
        return [(f"|v|={n:g}", np.concatenate([n * _unit2(2.3), x_D, [c]])) for n in norms]
    k = abs(c) if c != 0 else 1.0
    cases = []
    for a in (0.0, 1.0, 6.0) if c > 0 else (0.0, 1.0, 2.5):
        r = (np.tanh(a / 2) if c > 0 else np.tan(a / 2)) / np.sqrt(k)
        x_D = r * _unit2(0.7)
        gap = 1 - c * r * r

        def step(theta, direction, gap=gap):
            return theta * gap / (2 * np.sqrt(k)) * direction

        steps = [(f"|v|={n:g}", n * _unit2(2.3)) for n in _TINY_NORMS]
        steps += [("theta=3", step(3.0, _unit2(2.3))), ("theta=3,orth", step(3.0, _unit2(0.7 + np.pi / 2)))]
        steps += [("theta=9,inward", step(9.0, _unit2(0.7 + np.pi + 1e-3)))]
        if c != 0:  # the near/far seam at theta = 1/2
            steps += [(f"seam near/far {s}", step(0.5 * m, _unit2(2.3))) for s, m in _SIDES]
        if c > 0 and a > 0:
            # sigma = 0: v orthogonal to x, the switch between the two spellings of k±
            steps += [(f"seam sigma {s}", step(3.0, _unit2(0.7 + np.pi / 2 + d))) for s, d in _SIGMA_SIDES]
            # kappa = 1/4: the switch from the Cartesian to the frame vector form, on an inward step
            inward = _unit2(0.7 + np.pi + 1e-3)
            t0 = _bisect(lambda t, x_D=x_D, step=step, inward=inward: _frame_switch(step(t, inward), x_D, c), 0.5, 40.0)
            assert t0 is not None
            steps += [(f"seam frame {s}", step(t0 * m, inward)) for s, m in _SIDES]
        cases += [(f"a={a:g} {label}", np.concatenate([v_D, x_D, [c]])) for label, v_D in steps]
    return cases


def _check_derivative_cases(manifold: str, op: str, cases: list[tuple[str, np.ndarray]], c: float, dtype) -> None:
    suite = _ad_suite(manifold, op, dtype, _D2)
    failures = []
    seam_signs: dict[str, dict[str, float]] = {}
    for label, p_P in cases:
        p_stored_P = np.asarray(p_P.astype(np.dtype(dtype)), dtype=np.float64)  # what the AD side sees
        side = _seam_side(label, p_stored_P, c, dtype)
        if side is not None:  # the stored inputs lie on the labelled side, far enough for the library's rounding
            pred, margin = side
            assert abs(pred) >= margin, f"{label}: {pred:.2e} from the seam, needs {margin:.2e}"
            seam_signs.setdefault(label[:-1], {})[label[-1]] = pred
        got = suite(jnp.asarray(p_stored_P, dtype=dtype))
        want = _fd_oracle(op, p_stored_P, _D2, rel=5e-4)
        errors = _block_errors(*got, want=want, c=c, dim=_D2)
        # What the finite differences resolve, block by block: the change from twice the step. It exceeds the
        # float64 tolerance only next to the boundary (radius 6, long inward steps: up to about 5e-5).
        coarse = _fd_oracle(op, p_stored_P, _D2, rel=1e-3)
        noise = _block_errors(coarse[0], coarse[1], coarse[2], coarse[2], want=want, c=c, dim=_D2)
        tol = (_DERIV_TOL if _case_gap(op, p_stored_P, c) >= 0.1 else _DERIV_TOL_NEAR_BOUNDARY)[dtype]
        bad = {k: f"{e:.1e}" for k, e in errors.items() if not e <= max(tol, 3 * noise[k])}
        if bad:
            failures.append(f"{label}: {bad}")
    for seam, preds in seam_signs.items():
        assert preds["-"] * preds["+"] < 0, f"{seam}: both cases on one side ({preds})"
    assert not failures, f"{manifold}.{op} c={c} ({len(failures)} of {len(cases)} cases):\n" + "\n".join(failures)


# Stereographic at c > 0 runs the same hyperbolic regions as Poincaré, without `positive_c`: c = 0.1 only
# Poincaré at c = 0 and 1e-6: `LearnableCurvature(init_c=0.0, parameterization="identity")` reaches them
_EXPMAP_DERIV_CASES = [("poincare", 1.0), ("poincare", 0.1), ("poincare", 0.0), ("poincare", 1e-6)] + [
    ("stereographic", c) for c in (0.1, -0.1, -1.0, 0.0, 1e-6, -1e-6, 1e-3, -1e-3)
]


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize(("manifold", "c"), _EXPMAP_DERIV_CASES, ids=[f"{m}-c{c:g}" for m, c in _EXPMAP_DERIV_CASES])
def test_expmap_derivatives_match_finite_differences(manifold, c, dtype):
    """Value, ``jacrev``, ``jacfwd(jacrev)`` and ``jacrev(jacrev)`` in ``(v, x, c)``, every block finite and right.

    Before 1.7.0 (float32) every second derivative was NaN at ``‖v‖`` = 0, 1e-20, 1e-15, 1e-13 and off by up to 40
    at 1e-8; float64 was off by up to 0.8 at 1e-15 to 1e-8.
    """
    _check_derivative_cases(manifold, "expmap", _expmap_cases(c), c, dtype)


# --------------------------------------------------------------------------------------------------
# Values: long inward steps (the saturation), off-axis steps, the boundary clamp, identities
# --------------------------------------------------------------------------------------------------


def _axis_case(c: float, radius: float, theta: float, dim: int, dtype) -> tuple[jax.Array, jax.Array, float, float]:
    """``x`` on ``e₁`` at scaled radius ``radius``, ``v`` along ``-e₁`` of scaled length ``theta``, both stored in dtype.

    Returns the stored inputs, the exact signed scaled radius of the result ``a - θ`` and the exact ``∂y₀/∂v₀ =
    sech²((a - θ)/2)/B_x``, both in float64 from the stored values.
    """
    x_D = np.zeros(dim)
    x_D[0] = np.tanh(radius / 2) / np.sqrt(c)
    x_D = x_D.astype(np.dtype(dtype)).astype(np.float64)
    gap = 1 - c * x_D[0] ** 2
    v_D = np.zeros(dim)
    v_D[0] = -theta * gap / (2 * np.sqrt(c))
    v_D = v_D.astype(np.dtype(dtype)).astype(np.float64)
    a = 2 * np.arctanh(np.sqrt(c) * x_D[0])
    th = 2 * np.sqrt(c) * abs(v_D[0]) / gap
    return jnp.asarray(v_D, dtype), jnp.asarray(x_D, dtype), a - th, 1.0 / (np.cosh((a - th) / 2) ** 2 * gap)


def _signed_scaled_radius(y_D, c: float) -> float:
    y64_D = np.asarray(y_D, dtype=np.float64)
    return float(np.sign(y64_D[0]) * 2 * np.arctanh(np.sqrt(c) * np.linalg.norm(y64_D)))


@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [1.0, 0.1])
@pytest.mark.parametrize("theta", [12.0, 13.0, 14.0, 14.6, 15.0, 16.0, 18.0])
def test_expmap_long_inward_step_float32(theta, c, dim):
    """Float32, radius 10, inward step of length 12 to 18: the result's radius and ``∂y₀/∂v₀`` on the axis.

    Before 1.7.0 the map saturated from length 14.3 on: at 18 it returned radius 4.34 for 8.0 (geodesic error 3.7)
    and ``∂y₀/∂v₀ = -0.94`` for 7.39; at length 12 the radius was 7.4e-3 off and the derivative 2.3 %. Now at most
    2.1e-3 and 1.9e-3 relative over the cases here, below the floor the stored ``B_x`` sets (``θ·eps/B_x``, 1.1e-2
    at length 18); the tolerances are 3x those.
    """
    v_D, x_D, exact_radius, exact_jac = _axis_case(c, 10.0, theta, dim, jnp.float32)
    manifold = Poincare(dtype=jnp.float32)
    y_D = manifold.expmap(v_D, x_D, c)
    err = abs(_signed_scaled_radius(y_D, c) - exact_radius)
    assert err < 6.5e-3, f"radius {_signed_scaled_radius(y_D, c):.4f}, exact {exact_radius:.4f}"
    jac = float(jax.jacrev(manifold.expmap)(v_D, x_D, c)[0, 0])
    assert abs(jac - exact_jac) < 6e-3 * abs(exact_jac), f"dy0/dv0 = {jac:.5f}, exact {exact_jac:.5f}"


@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("theta", [36.0, 40.0])
def test_expmap_long_inward_step_float64(theta, dim):
    """Float64, radius 20, inward step of length 36 and 40: before 1.7.0 geodesic errors 1.6 and 5.6 (now ~1e-7)."""
    v_D, x_D, exact_radius, _ = _axis_case(1.0, 20.0, theta, dim, jnp.float64)
    y_D = Poincare(dtype=jnp.float64).expmap(v_D, x_D, 1.0)
    assert abs(_signed_scaled_radius(y_D, 1.0) - exact_radius) < 1e-6


@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [1.0, 0.1])
@pytest.mark.parametrize(("radius", "theta", "tol"), [(10.0, 15.0, 0.16), (8.0, 13.0, 2e-2)])
def test_expmap_off_axis_inward_float32_matches_float64(radius, theta, tol, c, dim):
    """Float32 against float64 on the same float32-valued inputs, a step nearly antiparallel to a random base point.

    Geodesic error over these and six more random base points: radius 10, length 15, at most 5.3e-2 (before 1.7.0
    0.40 to 1.0); radius 8, length 13, at most 6.5e-3 (before 3.7e-3 to 0.16, so only some draws fail there). The
    tolerances are 3x those maxima; they equal the floor the inputs' own rounding sets on a step that long and that
    nearly antiparallel to x (0.16 and 2e-2: the direction is known to eps radians, amplified by ``sinh(θ)/2``).
    """
    g_D = np.random.default_rng(dim).standard_normal(dim)
    x_D = (np.tanh(radius / 2) / np.sqrt(c) * g_D / np.linalg.norm(g_D)).astype(np.float32).astype(np.float64)
    gap = 1 - c * x_D @ x_D
    v_D = (-theta * gap / (2 * np.sqrt(c) * np.linalg.norm(x_D)) * x_D).astype(np.float32).astype(np.float64)
    y32_D = Poincare(dtype=jnp.float32).expmap(jnp.asarray(v_D, jnp.float32), jnp.asarray(x_D, jnp.float32), c)
    y64_D = Poincare(dtype=jnp.float64).expmap(jnp.asarray(v_D), jnp.asarray(x_D), c)
    err = np.sqrt(c) * float(Poincare(dtype=jnp.float64).dist(jnp.asarray(y32_D, jnp.float64), y64_D, c))
    assert err < tol


def _capped_batch(dim: int, kind: str, rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Base points at scaled radius 0 to 13.5 (to the float32 cap) and steps of scaled length 0 to 60, c = 1."""
    rng = np.random.default_rng(seed)
    g_BD = rng.standard_normal((rows, dim))
    x_BD = np.tanh(rng.uniform(0, 13.5, (rows, 1)) / 2) * g_BD / np.linalg.norm(g_BD, axis=1, keepdims=True)
    x_BD = np.asarray(jax.vmap(Poincare(dtype=jnp.float32).proj, in_axes=(0, None))(jnp.asarray(x_BD, jnp.float32), 1.0))
    if kind == "random":
        d_BD = rng.standard_normal((rows, dim))
    else:  # nearly antiparallel to x
        x_norm_B1 = np.linalg.norm(x_BD.astype(np.float64), axis=1, keepdims=True)
        d_BD = -x_BD.astype(np.float64) + 1e-3 * rng.standard_normal((rows, dim)) / np.sqrt(dim) * x_norm_B1
    theta_B1 = rng.uniform(0, 60, (rows, 1))
    gap_B1 = 1 - np.sum(x_BD.astype(np.float64) ** 2, axis=1, keepdims=True)
    v_BD = theta_B1 * gap_B1 / 2 * d_BD / np.linalg.norm(d_BD, axis=1, keepdims=True)
    return v_BD.astype(np.float32), x_BD


# Largest excess of √c‖y‖ over _proj's bound 1 - eps^0.75, in float32 eps, and the largest move of a later `proj` in
# ulp of the row's largest entry: measured 2.2 / 2.6 (dimension 16), 4.3 / 4.4 (512), 10.2 / 10.8 (2048) and
# 14.2 / 14.2 (4096). The ball's edge is 54 eps above the bound. The bounds keep a 3x margin on these seeds. Other
# seeds and a tighter antiparallel perturbation (1e-4, base points to radius 16) reach 2.5 (16), 5.5 (512), 10.7
# (2048) and 18.6 eps (4096) (logs/2026-12-04_v1.7/P-ball/review/probe_cap_excess.py).
_CAP_EXCESS_EPS = {16: 8.0, 512: 14.0, 2048: 33.0, 4096: 43.0}


@pytest.mark.parametrize("kind", ["random", "antiparallel"])
@pytest.mark.parametrize("dim", sorted(_CAP_EXCESS_EPS))
def test_expmap_stays_in_the_ball_float32(dim, kind):
    """The scalar clamp: every result within a few eps of ``_proj``'s bound, ``proj`` moves it by a few ulp at most.

    Also every value and every row's gradient finite (full Jacobians at dimension 16).
    """
    manifold = Poincare(dtype=jnp.float32)
    v_BD, x_BD = _capped_batch(dim, kind, rows=1000, seed=dim + (kind == "random"))
    expmap_batch = jax.jit(jax.vmap(manifold.expmap, in_axes=(0, 0, None)))
    y_BD = expmap_batch(jnp.asarray(v_BD), jnp.asarray(x_BD), 1.0)
    y64_BD = np.asarray(y_BD, dtype=np.float64)
    eps = float(np.finfo(np.float32).eps)
    norm_B = np.linalg.norm(y64_BD, axis=1)
    assert np.all(np.isfinite(norm_B))
    capped_B = norm_B > 1 - 1.5 * _EPS_MN[jnp.float32]
    assert np.sum(capped_B) > 100, "the batch should reach the cap in many rows"
    excess = float(np.max(norm_B - (1 - _EPS_MN[jnp.float32]))) / eps
    assert excess <= _CAP_EXCESS_EPS[dim], f"largest excess {excess:.1f} eps"
    # `proj` of a capped result rescales it by at most the excess: a few ulp of the row's largest entry
    proj_BD = np.asarray(jax.vmap(manifold.proj, in_axes=(0, None))(y_BD, 1.0), dtype=np.float64)
    moved_B = np.max(np.abs(proj_BD - y64_BD), axis=1) / (eps * np.max(np.abs(y64_BD), axis=1) + 1e-30)
    assert float(np.max(moved_B)) <= _CAP_EXCESS_EPS[dim]
    w_D = jnp.asarray(np.random.default_rng(1).standard_normal(dim), jnp.float32)
    grads = jax.jit(jax.grad(lambda v, x: jnp.sum(expmap_batch(v, x, 1.0) @ w_D), argnums=(0, 1)))(
        jnp.asarray(v_BD), jnp.asarray(x_BD)
    )
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
    if dim == 16:
        jac = jax.vmap(jax.jacrev(manifold.expmap, argnums=(0, 1, 2)), in_axes=(0, 0, None))(
            jnp.asarray(v_BD), jnp.asarray(x_BD), 1.0
        )
        assert all(bool(jnp.all(jnp.isfinite(j))) for j in jac)


def _primitive_names(jaxpr) -> list[str]:
    """Names of every primitive in a (closed) jaxpr, descending into the sub-jaxprs of ``jit``, ``cond``, ``custom_jvp``."""
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    names = []
    for eqn in jaxpr.eqns:
        names.append(eqn.primitive.name)
        for param in eqn.params.values():
            for sub in param if isinstance(param, list | tuple) else [param]:
                if hasattr(sub, "eqns") or hasattr(getattr(sub, "jaxpr", None), "eqns"):
                    names += _primitive_names(sub)
    return names


def _barrier_sites(jaxpr, roles: dict) -> list[tuple]:
    """Every ``optimization_barrier`` equation of a (closed) jaxpr and its sub-jaxprs, with the map from each variable
    to the equation that defines it, from each variable to the equations that read it, and the output variables, all
    of that barrier's jaxpr.

    ``roles`` names input variables (``{var: "v"}``); it follows them into sub-jaxprs through the calling equation.
    """
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    defs = {out: eqn for eqn in jaxpr.eqns for out in eqn.outvars}
    users: dict = {}
    for eqn in jaxpr.eqns:
        for var in eqn.invars:
            if not hasattr(var, "val"):  # literals are not variables
                users.setdefault(var, []).append(eqn)
    outs = [var for var in jaxpr.outvars if not hasattr(var, "val")]
    sites = [(eqn, defs, users, roles, outs) for eqn in jaxpr.eqns if eqn.primitive.name == "optimization_barrier"]
    for eqn in jaxpr.eqns:
        for param in eqn.params.values():
            for sub in param if isinstance(param, list | tuple) else [param]:
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    sub_roles = {}
                    if len(inner.invars) == len(eqn.invars):
                        pairs = zip(inner.invars, eqn.invars, strict=True)
                        sub_roles = {i: roles[o] for i, o in pairs if not hasattr(o, "val") and o in roles}
                    sites += _barrier_sites(inner, sub_roles)
    return sites


@pytest.mark.parametrize(("manifold", "c"), [("poincare", 1.0), ("stereographic", 1.0), ("stereographic", -1.0)])
def test_expmap_keeps_the_optimization_barrier_on_the_orthogonal_component(manifold, c):
    """``_expmap_polar`` materialises both Gram-Schmidt passes' ``x_⊥`` behind ``jax.lax.optimization_barrier``.

    First pass, ``x - (⟨x,v⟩/‖v‖²)·v``: the reduction ``resid = ⟨x_⊥, v⟩`` and the second pass must read one copy.
    Without that barrier, XLA:GPU's fusion autotuner can emit ``resid`` with the Triton emitter, which recomputes
    the first pass with other rounding; float32 results then left the ball by up to 13 % on an A100, in processes
    that compiled the call while the GPU was busy. Second pass: the scalar clamp (through ``‖x_⊥‖²``) and the
    returned point must read one copy; without that barrier XLA:GPU recomputed ``x_⊥`` per consumer fusion and
    results left the ball by up to 16 %. Both defects are GPU-only: on CPU, ``expmap`` compiled on its own gives
    bit-identical values and first derivatives with and without the barriers, and its jitted second derivatives of
    unbatched calls move at rounding level only (at most 1.1e-6 relative in float32, 2.4e-15 in float64, from the
    second barrier); inside a larger jitted program the barriers change XLA's fusion of the surrounding operations,
    so results move at rounding level there too. So this jaxpr check
    is the CPU guard against deleting either: exactly two barriers, the first on ``x - s·v``, read by the ``⟨·, v⟩``
    reduction and by the second pass, the second on that second pass, read by the ``‖·‖²`` reduction and by the
    ``where(frame, x_⊥, x)`` from which the returned point is built.
    """
    expmap = _MANIFOLDS[manifold](dtype=jnp.float32).expmap
    v_D, x_D = jnp.full((3,), 0.1, jnp.float32), jnp.full((3,), 0.2, jnp.float32)
    closed = jax.make_jaxpr(expmap)(v_D, x_D, c)
    roles = dict(zip(closed.jaxpr.invars, ("v", "x", "c"), strict=True))
    sites = _barrier_sites(closed, roles)
    assert len(sites) == 2, f"{len(sites)} optimization_barrier(s) in the jaxpr of {manifold}.expmap, expected 2"

    def operand(var, defs, roles):
        """The role ("v", "x"), the barrier index, or the defining primitive of a variable."""
        if hasattr(var, "val"):  # a literal
            return "literal"
        if var in roles:
            return roles[var]
        for i, (eqn, *_) in enumerate(sites):
            if var in eqn.outvars:
                return f"barrier{i}"
        return defs[var].primitive.name if var in defs else "?"

    def subtracted(barrier_eqn, defs, roles) -> tuple[str, str]:
        """For a barrier on ``a - s·v``: the operand ``a`` and what ``s·v`` multiplies (must be ``v``)."""
        sub = defs.get(barrier_eqn.invars[0])
        assert sub is not None and sub.primitive.name == "sub", "a barrier wraps something other than a subtraction"
        mul = defs.get(sub.invars[1])
        assert mul is not None and mul.primitive.name == "mul", "the subtrahend is not a product s·v"
        return operand(sub.invars[0], defs, roles), {operand(o, defs, roles) for o in mul.invars}

    (first, defs1, users1, roles1, _), (second, defs2, users2, roles2, outs2) = sites
    # the first barrier wraps the first pass x - s·v ...
    minuend, factors = subtracted(first, defs1, roles1)
    assert minuend == "x" and "v" in factors, f"first barrier wraps {minuend} - s·{factors}, not x - s·v"
    # ... which the reduction <x_⊥, v> and the second pass read
    readers = users1.get(first.outvars[0], [])
    dots = [e for e in readers if e.primitive.name == "dot_general"]
    assert any("v" in {operand(o, defs1, roles1) for o in e.invars} for e in dots), "resid does not read the barrier"
    assert any(e.primitive.name == "sub" for e in readers), "the second pass does not read the first barrier"
    # the second barrier wraps the second pass (first barrier's output) - s·v, read by ‖x_⊥‖²
    minuend, factors = subtracted(second, defs2, roles2)
    assert minuend == "barrier0" and "v" in factors, f"second barrier wraps {minuend} - s·{factors}"
    readers = users2.get(second.outvars[0], [])
    assert any(e.primitive.name == "dot_general" and e.invars[0] is e.invars[1] for e in readers), "no ‖x_⊥‖² read"
    # ... and by w = where(frame, x_⊥, x), from which the returned point is built: the clamp and the output must
    # read the same copy, so a w built from the second pass before the barrier fails here
    wheres = [e for e in readers if e.primitive.name == "select_n" or e.params.get("name") == "_where"]
    picks = [e for e in wheres if "x" in {operand(o, defs2, roles2) for o in e.invars}]
    assert picks, "the returned point does not read the second barrier: no where(frame, x_⊥, x) on its output"

    def reaches_output(vars_) -> bool:
        """Whether a path of equations leads from one of ``vars_`` to an output of the second barrier's jaxpr."""
        seen, todo = set(), list(vars_)
        while todo:
            var = todo.pop()
            if var in outs2:
                return True
            if var not in seen:
                seen.add(var)
                todo += [out for eqn in users2.get(var, []) for out in eqn.outvars]
        return False

    assert any(reaches_output(e.outvars) for e in picks), "where(frame, x_⊥, x) does not reach the returned point"


def _unprojected_batch(dim: int, dtype, rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Base points that were never projected, c = 1: past the cap with the gap below half the projected minimum, on
    the boundary and outside the ball; steps of scaled length 0, about 1e-3 and 0 to 60, random, inward and outward."""
    rng = np.random.default_rng(seed)
    g_BD = rng.standard_normal((rows, dim))
    g_BD /= np.linalg.norm(g_BD, axis=1, keepdims=True)
    lo, hi = (13.5, 16.5) if dtype == jnp.float32 else (28.5, 36.0)
    radius_B1 = np.where(rng.uniform(size=(rows, 1)) < 0.8, np.tanh(rng.uniform(lo, hi, (rows, 1)) / 2), 1.0)
    radius_B1 = np.where(rng.uniform(size=(rows, 1)) < 0.1, 1.2247, radius_B1)
    x_BD = (radius_B1 * g_BD).astype(np.dtype(dtype))
    d_BD = rng.standard_normal((rows, dim))
    kind_B1 = rng.integers(0, 3, (rows, 1))
    d_BD = np.where(kind_B1 == 1, -g_BD, np.where(kind_B1 == 2, g_BD, d_BD))
    theta_B1 = rng.choice([0.0, 1e-3, 1.0], size=(rows, 1)) * np.where(
        rng.uniform(size=(rows, 1)) < 0.5, 1.0, rng.uniform(0, 60, (rows, 1))
    )
    # the step's scaled length is measured with the gap floored at eps^0.75, so steps from the boundary stay finite
    gap_B1 = np.maximum(1 - np.sum(x_BD.astype(np.float64) ** 2, axis=1, keepdims=True), _EPS_MN[dtype])
    v_BD = theta_B1 * gap_B1 / 2 * d_BD / np.linalg.norm(d_BD, axis=1, keepdims=True)
    return v_BD.astype(np.dtype(dtype)), x_BD


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dim", [16, 512])
@pytest.mark.parametrize("manifold", sorted(_MANIFOLDS))
def test_expmap_from_unprojected_base_points_lands_at_the_bound(manifold, dim, dtype):
    """A base point past the cap but inside the ball maps to a finite point at most ``_CAP_EXCESS_EPS`` past
    ``_proj``'s bound; one on the boundary or outside the ball gives NaN or a point clamped to the bound.

    The gap ``1 - c‖x‖²`` is not floored, so a base point whose stored gap is clearly positive is mapped with its own gap,
    and the clamp reads ``‖y‖`` off the scalar gap of the result (at most 1.5 eps past the bound here, in both
    dtypes). A gap of 0 or below has no ball point to map: some of those rows are NaN, and every finite row still
    lies within the bound. Before 2.1.0 the gap was floored at half the projected minimum, which returned a finite
    clamped point for every row.
    """
    v_BD, x_BD = _unprojected_batch(dim, dtype, rows=600, seed=dim)
    expmap_batch = jax.jit(jax.vmap(_MANIFOLDS[manifold](dtype=dtype).expmap, in_axes=(0, 0, None)))
    y_BD = np.asarray(expmap_batch(jnp.asarray(v_BD), jnp.asarray(x_BD), 1.0), dtype=np.float64)
    norm_B = np.linalg.norm(y_BD, axis=1)
    eps = float(np.finfo(np.dtype(dtype)).eps)
    # Inside: the stored point's exact gap exceeds 8 eps, the rounding of the map's own sum over up to 512 squares.
    # Closer to 0 that sum can land on either side, and differently in two programs (the A100 rounded two boundary
    # rows of exact gap 9e-9 and -3e-9 to +6e-8 eagerly, and to 0 or below inside the jitted map).
    inside_B = 1.0 - np.sum(x_BD.astype(np.float64) ** 2, axis=1) > 8 * eps
    assert np.all(np.isfinite(norm_B[inside_B]))
    finite_B = np.isfinite(norm_B)
    excess = float(np.max(norm_B[finite_B] - (1 - _EPS_MN[dtype]))) / eps
    assert excess <= _CAP_EXCESS_EPS[dim], f"largest excess {excess:.1f} eps"


def _projected_antiparallel_batch(manifold, dim: int, rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Base points as in :func:`_unprojected_batch` (past the cap, on the boundary, outside the ball), projected with
    the manifold's ``proj``, c = 1, float32; steps of norm 7e-5 to 1.2e-4 exactly antiparallel to the stored ``x``
    (``-s·x/‖x‖`` from the float32 ``x``). Their scaled length is 11 to 19, so the results lie well inside the ball,
    and ``x_⊥`` is rounding noise of about ``eps·‖x‖`` that the far branch's ``beta`` amplifies by ~6e5. Followed by
    the ``rows`` of :func:`_unprojected_batch` with projected base points, in which the A100 found the failure."""
    v_un_BD, x_un_BD = _unprojected_batch(dim, jnp.float32, rows=rows, seed=seed)
    x_un_BD = np.asarray(jax.jit(jax.vmap(manifold.proj, in_axes=(0, None)))(jnp.asarray(x_un_BD), 1.0))
    rng = np.random.default_rng(seed)
    g_BD = rng.standard_normal((rows, dim))
    g_BD /= np.linalg.norm(g_BD, axis=1, keepdims=True)
    radius_B1 = np.where(rng.uniform(size=(rows, 1)) < 0.8, np.tanh(rng.uniform(13.5, 16.5, (rows, 1)) / 2), 1.0)
    radius_B1 = np.where(rng.uniform(size=(rows, 1)) < 0.1, 1.2247, radius_B1)
    x_BD = jnp.asarray(radius_B1 * g_BD, jnp.float32)
    x_BD = np.asarray(jax.jit(jax.vmap(manifold.proj, in_axes=(0, None)))(x_BD, 1.0), dtype=np.float64)
    step_B1 = np.exp(rng.uniform(np.log(7e-5), np.log(1.2e-4), (rows, 1)))
    v_BD = -step_B1 * x_BD / np.linalg.norm(x_BD, axis=1, keepdims=True)
    v_BD = np.concatenate([v_BD.astype(np.float32), v_un_BD])
    x_BD = np.concatenate([x_BD.astype(np.float32), x_un_BD])
    return v_BD, x_BD


@pytest.mark.parametrize("dim", [16, 512])
@pytest.mark.parametrize("manifold", sorted(_MANIFOLDS))
def test_expmap_tiny_antiparallel_step_from_projected_base_points_lands_at_the_bound(manifold, dim):
    """Float32: tiny steps exactly antiparallel to projected base points at the cap stay within ``_CAP_EXCESS_EPS``.

    On these rows ``x_⊥`` is rounding noise amplified by ~6e5 in the frame form, so the clamp's scalar (from
    ``‖x_⊥‖²``) describes the returned vector only if both read the same copy of ``x_⊥``. Without the
    ``optimization_barrier`` that materialises it, the A100 recomputed ``x_⊥`` per fusion and returned points up to
    6.2e5 eps above the bound (``‖y‖ ≈ 1.074``; Stereographic, dimension 16, two rows of the second half of the
    batch) where the true result lies well inside the ball. The CPU computes ``x_⊥`` once either way: this test
    passes on CPU before and after the fix and fails only on a GPU without it.
    """
    m = _MANIFOLDS[manifold](dtype=jnp.float32)
    v_BD, x_BD = _projected_antiparallel_batch(m, dim, rows=600, seed=dim)
    expmap_batch = jax.jit(jax.vmap(m.expmap, in_axes=(0, 0, None)))
    y_BD = np.asarray(expmap_batch(jnp.asarray(v_BD), jnp.asarray(x_BD), 1.0), dtype=np.float64)
    norm_B = np.linalg.norm(y_BD, axis=1)
    assert np.all(np.isfinite(norm_B))
    eps = float(np.finfo(np.float32).eps)
    excess = float(np.max(norm_B - (1 - _EPS_MN[jnp.float32]))) / eps
    assert excess <= _CAP_EXCESS_EPS[dim], f"largest excess {excess:.1f} eps"


@pytest.mark.parametrize("radius", ["past-cap", "outside"])
@pytest.mark.parametrize("c", [1.0, 0.1])
@pytest.mark.parametrize("manifold", sorted(_MANIFOLDS))
def test_expmap_at_zero_step_from_unprojected_base_point_is_proj(manifold, c, radius):
    """At ``v = 0`` the result from a base point past the cap or outside the ball is ``proj(x) = m·x/‖x‖``,
    ``m = (1 - eps^0.75)/√c``.

    Float64, against that closed form and its analytic derivatives (an independent oracle for the scalar clamp,
    which reads ``c‖y‖² = 1 - B_y`` off the unfloored gap): ``∂y/∂x = (m/‖x‖)(I - x̂x̂ᵀ)``, ``∂y/∂c = -y/(2c)`` and
    ``∂²y/∂c∂x = -(∂y/∂x)/(2c)``. Also ``∂y/∂v`` finite.
    """
    dtype = jnp.float64
    rng = np.random.default_rng(7)
    g_D = rng.standard_normal(5)
    scaled = np.tanh(31.0 / 2) if radius == "past-cap" else 1.2  # √c‖x‖; gap 1.4e-13, below the projected minimum 3.6e-12
    x_D = scaled / np.sqrt(c) * g_D / np.linalg.norm(g_D)
    manifold_ = _MANIFOLDS[manifold](dtype=dtype)

    def f(v, x, c_):
        return manifold_.expmap(v, x, c_)

    v0, xj, cj = jnp.zeros(5, dtype), jnp.asarray(x_D, dtype), jnp.asarray(c, dtype)
    m = (1 - _EPS_MN[dtype]) / np.sqrt(c)
    x_norm = np.linalg.norm(x_D)
    x_hat = x_D / x_norm
    y_ref = m * x_hat
    jx_ref = m / x_norm * (np.eye(5) - np.outer(x_hat, x_hat))
    np.testing.assert_allclose(np.asarray(f(v0, xj, cj)), y_ref, rtol=1e-14, atol=0)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(f, argnums=1)(v0, xj, cj)), jx_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax.jacrev(f, argnums=1)(v0, xj, cj)), jx_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax.jacrev(f, argnums=2)(v0, xj, cj)), -y_ref / (2 * c), rtol=1e-10, atol=1e-12)
    mixed = jax.jacfwd(jax.jacrev(f, argnums=1), argnums=2)(v0, xj, cj)
    np.testing.assert_allclose(np.asarray(mixed), -jx_ref / (2 * c), rtol=1e-10, atol=1e-12)
    assert bool(jnp.all(jnp.isfinite(jax.jacrev(f, argnums=0)(v0, xj, cj))))


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [1.0, 0.1])
def test_expmap_geodesic_length_and_logmap_inverse(c, dim, dtype):
    """``d(x, exp_x(v)) = λ_x‖v‖`` and ``exp_x(log_x(y)) = y`` for in-chart points, at the suite's tolerances."""
    tol = 4e-3 if dtype == jnp.float32 else 1e-7
    manifold = Poincare(dtype=dtype)
    rng = np.random.default_rng(dim)
    rows = 64

    def ball_points(max_radius):
        g_BD = rng.standard_normal((rows, dim))
        radius_B1 = rng.uniform(0, max_radius, (rows, 1))
        return jnp.asarray(np.tanh(radius_B1 / 2) / np.sqrt(c) * g_BD / np.linalg.norm(g_BD, axis=1, keepdims=True), dtype)

    x_BD = ball_points(4.0)
    gap_B1 = 1 - c * np.sum(np.asarray(x_BD, np.float64) ** 2, axis=1, keepdims=True)
    d_BD = rng.standard_normal((rows, dim))
    v_BD = rng.uniform(0, 6, (rows, 1)) * gap_B1 / (2 * np.sqrt(c)) * d_BD / np.linalg.norm(d_BD, axis=1, keepdims=True)
    v_BD = jnp.asarray(v_BD, dtype)
    y_BD = jax.vmap(manifold.expmap, in_axes=(0, 0, None))(v_BD, x_BD, c)
    dist_B = jax.vmap(manifold.dist, in_axes=(0, 0, None))(x_BD, y_BD, c)
    length_B = jax.vmap(manifold.tangent_norm, in_axes=(0, 0, None))(v_BD, x_BD, c)
    np.testing.assert_allclose(np.asarray(dist_B), np.asarray(length_B), rtol=tol, atol=tol)
    y_BD = ball_points(4.0)
    back_BD = jax.vmap(manifold.expmap, in_axes=(0, 0, None))(
        jax.vmap(manifold.logmap, in_axes=(0, 0, None))(y_BD, x_BD, c), x_BD, c
    )
    np.testing.assert_allclose(np.asarray(back_BD), np.asarray(y_BD), rtol=tol, atol=tol)


@pytest.mark.parametrize("dim", [2, 16])
@pytest.mark.parametrize("c", [1.0, 0.1])
def test_expmap_matches_textbook_float64_on_moderate_inputs(c, dim):
    """The float64 map against the textbook ``x ⊕ tanh(θ/2)·v̂/√c`` in NumPy, where that form has no cancellation."""
    rng = np.random.default_rng(dim)
    manifold = Poincare(dtype=jnp.float64)
    for _ in range(32):
        g_D, d_D = rng.standard_normal(dim), rng.standard_normal(dim)
        x_D = np.tanh(rng.uniform(0, 4) / 2) / np.sqrt(c) * g_D / np.linalg.norm(g_D)
        v_D = rng.uniform(0, 8) * (1 - c * x_D @ x_D) / (2 * np.sqrt(c)) * d_D / np.linalg.norm(d_D)
        y_D = np.asarray(manifold.expmap(jnp.asarray(v_D), jnp.asarray(x_D), c))
        assert _np_scaled_dist(y_D, _np_expmap(v_D, x_D, c), c) < 1e-9


# name -> (private body, manifold class, class method, c)
_PRIVATE_MAPS = {
    "poincare._expmap": (poincare_module._expmap, Poincare, "expmap", 1.0),
    "stereographic._expmap c=1": (stereographic_module._expmap, Stereographic, "expmap", 1.0),
    "stereographic._expmap c=-1": (stereographic_module._expmap, Stereographic, "expmap", -1.0),
    "poincare._logmap": (poincare_module._logmap, Poincare, "logmap", 1.0),
    # c = -1: scale 0.1 is in the main region, scale 1 in the far sphere region (u² ≈ -0.13)
    "stereographic._logmap c=1": (stereographic_module._logmap, Stereographic, "logmap", 1.0),
    "stereographic._logmap c=-1": (stereographic_module._logmap, Stereographic, "logmap", -1.0),
}


@pytest.mark.parametrize("c_spelling", ["python", "float64", "float32"])
@pytest.mark.parametrize("name", sorted(_PRIVATE_MAPS))
def test_float32_points_keep_float32_whatever_the_curvature_dtype(name, c_spelling):
    """With x64 on, float32 points and a Python-float or float64 ``c`` give float32, from the body and the class.

    The steps are long enough for the far regions (θ ≈ 3); the near region is covered by the derivative tests.
    """
    fn, manifold_cls, method, c = _PRIVATE_MAPS[name]
    c_arg = {"python": c, "float64": jnp.asarray(c, jnp.float64), "float32": jnp.asarray(c, jnp.float32)}[c_spelling]
    x_D = jnp.asarray([0.3, 0.2, -0.1], jnp.float32)
    for scale in (0.1, 1.0):
        a_D = scale * jnp.asarray([0.6, -1.2, 0.3], jnp.float32)
        if method == "logmap":
            a_D = x_D + 0.3 * a_D
        assert fn(a_D, x_D, c_arg).dtype == jnp.float32
        assert getattr(manifold_cls(dtype=jnp.float32), method)(a_D, x_D, c_arg).dtype == jnp.float32


# --------------------------------------------------------------------------------------------------
# Stereographic: no pole on the sphere, the geodesic length
# --------------------------------------------------------------------------------------------------


def _sphere_case(c: float, radius: float, theta: float, direction: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """``x`` at spherical scaled radius ``radius`` along a seeded direction, ``v`` of step angle ``theta`` (float64)."""
    k = -c
    rng = np.random.default_rng(dim)
    g_D = rng.standard_normal(dim)
    x_D = np.tan(radius / 2) / np.sqrt(k) * g_D / np.linalg.norm(g_D)
    d_D = rng.standard_normal(dim)
    if direction == "tangential":
        d_D -= (d_D @ g_D) / (g_D @ g_D) * g_D
    elif direction != "random":
        d_D = -g_D if direction == "inward" else g_D
    gap = 1 + k * x_D @ x_D
    return theta * gap / (2 * np.sqrt(k)) * d_D / np.linalg.norm(d_D), x_D


@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [-1.0, -0.1])
def test_stereographic_expmap_has_no_pole_on_the_sphere(c, dim):
    """Base points at spherical radius 0 to 3.1, step angles 1 to 2π - 0.1 through π: finite, float32 = float64.

    The error is the scaled spherical distance between the float32 result and the float64 result on the same
    float32-valued inputs: at most 6e-6 over these cases, 1e-4 before 1.7.0 (which formed ``tan(θ/2)``, infinite
    at θ = π). The tolerance 2e-5 is 3x the measured maximum.
    """
    s32 = jax.jit(jax.vmap(Stereographic(dtype=jnp.float32).expmap, in_axes=(0, 0, None)))
    s64 = jax.jit(jax.vmap(Stereographic(dtype=jnp.float64).expmap, in_axes=(0, 0, None)))
    cases = [
        _sphere_case(c, radius, theta, direction, dim)
        for radius in (0.0, 1.0, 2.0, 3.0, 3.1)
        for theta in (1.0, 3.0, np.pi, 3.3, 6.0, 2 * np.pi - 0.1)
        for direction in ("random", "inward", "outward", "tangential")
    ]
    v_BD = np.stack([v for v, _ in cases]).astype(np.float32)
    x_BD = np.stack([x for _, x in cases]).astype(np.float32)
    y32_BD = np.asarray(s32(jnp.asarray(v_BD), jnp.asarray(x_BD), c), dtype=np.float64)
    y64_BD = np.asarray(s64(jnp.asarray(v_BD, jnp.float64), jnp.asarray(x_BD, jnp.float64), c))
    assert np.all(np.isfinite(y32_BD)) and np.all(np.isfinite(y64_BD))
    errors = [_np_scaled_dist(a_D, b_D, c) for a_D, b_D in zip(y32_BD, y64_BD, strict=True)]
    assert max(errors) < 2e-5, f"largest scaled spherical distance {max(errors):.1e}"


@pytest.mark.parametrize("c", [-1.0, -0.1])
def test_stereographic_expmap_at_the_antipode_float64(c):
    """``x = 0``, step angle exactly π (float64): the closed form ``tan(θ/2)·v̂/√k``, a point near the chart's infinity.

    The denominator ``cos²(θ/2)`` is about 4e-33 there; a floor on it at ``MIN_NORM`` put the result 3.0 away.
    """
    k = -c
    v_D = np.array([np.pi / (2 * np.sqrt(k)), 0.0, 0.0])
    y_D = np.asarray(Stereographic(dtype=jnp.float64).expmap(jnp.asarray(v_D), jnp.zeros(3, jnp.float64), c))
    want_D = np.tan(np.sqrt(k) * v_D[0]) / np.sqrt(k) * np.array([1.0, 0.0, 0.0])
    assert np.all(np.isfinite(y_D))
    assert _np_scaled_dist(y_D, want_D, c) < 1e-12


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [1.0, 0.1, -0.1, -1.0])
def test_stereographic_expmap_geodesic_length(c, dim, dtype):
    """``Stereographic.dist(x, exp_x(v)) = θ/√|c|`` for step angles θ below π (any θ in the chart for c > 0)."""
    tol = 4e-3 if dtype == jnp.float32 else 1e-7
    k = abs(c)
    rng = np.random.default_rng(dim)
    rows = 64
    g_BD = rng.standard_normal((rows, dim))
    radius_B1 = rng.uniform(0, 3, (rows, 1))
    r_B1 = (np.tanh(radius_B1 / 2) if c > 0 else np.tan(radius_B1 / 2)) / np.sqrt(k)
    x_BD = r_B1 * g_BD / np.linalg.norm(g_BD, axis=1, keepdims=True)
    gap_B1 = 1 - c * np.sum(x_BD**2, axis=1, keepdims=True)
    theta_B1 = rng.uniform(0, 3.0, (rows, 1))
    d_BD = rng.standard_normal((rows, dim))
    v_BD = theta_B1 * gap_B1 / (2 * np.sqrt(k)) * d_BD / np.linalg.norm(d_BD, axis=1, keepdims=True)
    manifold = Stereographic(dtype=dtype)
    v_BD, x_BD = jnp.asarray(v_BD, dtype), jnp.asarray(x_BD, dtype)
    y_BD = jax.vmap(manifold.expmap, in_axes=(0, 0, None))(v_BD, x_BD, c)
    dist_B = jax.vmap(manifold.dist, in_axes=(0, 0, None))(x_BD, y_BD, c)
    # θ from the stored inputs, in float64
    x64_BD, v64_BD = np.asarray(x_BD, np.float64), np.asarray(v_BD, np.float64)
    theta_B = 2 * np.sqrt(k) * np.linalg.norm(v64_BD, axis=1) / (1 - c * np.sum(x64_BD**2, axis=1))
    np.testing.assert_allclose(np.asarray(dist_B), theta_B / np.sqrt(k), rtol=tol, atol=tol)


# --------------------------------------------------------------------------------------------------
# Poincaré logmap: derivatives at and near coincidence, and the values of the 1.6 body
# --------------------------------------------------------------------------------------------------

_LOGMAP_DERIV_CURVATURES = (1.0, 0.1, 0.0, 1e-6)


def _logmap_cases(c: float) -> list[tuple[str, np.ndarray]]:
    """``(label, p)`` with ``p = (y, x, c)``: base points at scaled radius 0, 1, 6; ``y - x`` from 0 to 3·B_x (c = 0
    and 1e-6: base point 0.5, ``y - x`` from 0 to 1, and 300 at 1e-6).

    Also both sides of `_arsinhc`'s seam ``u² = c‖y - x‖²/(B_x·B_y) = 1/16``.
    """
    if abs(c) < 1e-2:
        # c = 0 and the curvature next to it: base point 0.5, y - x from 0 to 1 (near region), and 300 at c = 1e-6
        # (u² ≈ 0.1, far region)
        x_D = 0.5 * _unit2(0.7)
        norms = (*_TINY_NORMS, 1.0) + ((300.0,) if c > 0 else ())
        return [(f"|y-x|={n:g}", np.concatenate([x_D + n * _unit2(2.3), x_D, [c]])) for n in norms]
    cases = []
    for a in (0.0, 1.0, 6.0):
        x_D = np.tanh(a / 2) / np.sqrt(c) * _unit2(0.7)
        gap = 1 - c * x_D @ x_D

        def second(n, x_D=x_D):
            return x_D + n * _unit2(2.3)

        for n in (*_TINY_NORMS, 0.3 * gap, 3.0 * gap):
            if c * second(n) @ second(n) < 0.999999:
                cases.append((f"a={a:g} |y-x|={n:.3g}", np.concatenate([second(n), x_D, [c]])))
        n0 = _bisect(
            lambda n, second=second, gap=gap: c * n * n / (gap * (1 - c * second(n) @ second(n))) - 0.0625,
            1e-6 * gap,
            0.5 * gap / np.sqrt(c),
        )
        assert n0 is not None
        cases += [(f"a={a:g} seam arsinhc {s}", np.concatenate([second(n0 * m), x_D, [c]])) for s, m in _SIDES]
    return cases


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("c", _LOGMAP_DERIV_CURVATURES)
def test_logmap_derivatives_match_finite_differences(c, dtype):
    """Value, ``jacrev``, ``jacfwd(jacrev)`` and ``jacrev(jacrev)`` of ``Poincare.logmap`` in ``(y, x, c)``.

    Before 1.7.0 the normalised ``(-x) ⊕ y`` made second derivatives NaN (float32) or wrong (float64, off by up to
    1) at ``‖y - x‖`` of 1e-15 to 1e-8.
    """
    _check_derivative_cases("poincare", "logmap", _logmap_cases(c), c, dtype)


def _logmap_1_6(y_D, x_D, c):
    """The 1.6 body of ``Poincare._logmap``, kept as the reference its values are pinned to."""
    from hyperbolix.manifolds._gyrovector_core import _addition, _boundary_divisor_floor, _mobius_denominator
    from hyperbolix.utils.math_utils import MIN_NORM, asinh, floor_at, safe_sqrt
    from hyperbolix.utils.precision import MATMUL_PRECISION

    c = jnp.asarray(c, dtype=x_D.dtype)
    sub_D = _addition(-x_D, y_D, c, positive_c=True)
    diff_sqnorm = jnp.sum((y_D - x_D) ** 2)
    x_sqnorm = jnp.dot(x_D, x_D, precision=MATMUL_PRECISION)
    y_sqnorm = jnp.dot(y_D, y_D, precision=MATMUL_PRECISION)
    denom = jnp.sqrt(
        _mobius_denominator(
            x_D, y_D, c, sign=-1, x_sqnorm=x_sqnorm, y_sqnorm=y_sqnorm, signed_sum_sqnorm=diff_sqnorm, positive_c=True
        )
    )
    c_norm_prod = floor_at(jnp.sqrt(c) * safe_sqrt(diff_sqnorm) / denom, MIN_NORM)
    floor_b = _boundary_divisor_floor(x_D, c)
    one_minus_cx = floor_at(1.0 - c * x_sqnorm, floor_b)
    one_minus_cy = floor_at(1.0 - c * y_sqnorm, floor_b)
    half_dist = asinh(c_norm_prod * denom / jnp.sqrt(one_minus_cx * one_minus_cy))
    return one_minus_cx * half_dist / c_norm_prod * sub_D


def _logmap_pin_pairs(c: float, dim: int, dtype) -> tuple[jax.Array, jax.Array]:
    """Base points and second points at scaled radius 0 to 12 (float32) or 26 (float64), projected; every fourth
    pair nearly coincident (``y - x`` of 1e-6 to 1e-1 of the gap)."""
    rng = np.random.default_rng(dim)
    rows = 512
    max_radius = 12.0 if dtype == jnp.float32 else 26.0

    def ball_points():
        g_BD = rng.standard_normal((rows, dim))
        radius_B1 = rng.uniform(0, max_radius, (rows, 1))
        return np.tanh(radius_B1 / 2) / np.sqrt(c) * g_BD / np.linalg.norm(g_BD, axis=1, keepdims=True)

    x_BD, y_BD = ball_points(), ball_points()
    near = slice(0, rows, 4)
    gap_B1 = 1 - c * np.sum(x_BD[near] ** 2, axis=1, keepdims=True)
    step_BD = rng.standard_normal(x_BD[near].shape)
    size_B1 = np.exp(rng.uniform(np.log(1e-6), np.log(1e-1), gap_B1.shape)) * gap_B1
    y_BD[near] = x_BD[near] + size_B1 * step_BD / np.linalg.norm(step_BD, axis=1, keepdims=True)
    proj = jax.vmap(Poincare(dtype=dtype).proj, in_axes=(0, None))
    return proj(jnp.asarray(x_BD, dtype), c), proj(jnp.asarray(y_BD, dtype), c)


# Measured: 2.2 (float32) and 1.8 (float64) eps/min(B); as raw relative differences 6.7e-6 and 1.8e-12, at the
# pairs nearest the cap.
_LOGMAP_PIN_EPS = 7.0


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [1.0, 0.1])
def test_logmap_values_equal_the_1_6_body(c, dim, dtype):
    """The three-reduction body against the 1.6 body: the same values up to rounding, under ``jit(vmap)``.

    Rounding here is relative to the conditioning of a logmap at a point with gap ``B = 1 - c‖·‖²``: ``eps/B``.
    The largest difference, ``‖new - old‖/‖old‖`` in units of ``eps/min(B_x, B_y)``, is measured in the comment
    below; the bound is 3x that.
    """
    x_BD, y_BD = _logmap_pin_pairs(c, dim, dtype)
    manifold = Poincare(dtype=dtype)
    new_BD = np.asarray(jax.jit(jax.vmap(manifold.logmap, in_axes=(0, 0, None)))(y_BD, x_BD, c), np.float64)
    old_BD = np.asarray(jax.jit(jax.vmap(_logmap_1_6, in_axes=(0, 0, None)))(y_BD, x_BD, c), np.float64)
    rel_B = np.linalg.norm(new_BD - old_BD, axis=1) / np.maximum(np.linalg.norm(old_BD, axis=1), 1e-300)
    x64_BD, y64_BD = np.asarray(x_BD, np.float64), np.asarray(y_BD, np.float64)
    gap_min_B = np.minimum(1 - c * np.sum(x64_BD**2, axis=1), 1 - c * np.sum(y64_BD**2, axis=1))
    scaled_B = rel_B * gap_min_B / float(jnp.finfo(dtype).eps)
    assert float(np.max(scaled_B)) <= _LOGMAP_PIN_EPS, f"largest difference {np.max(scaled_B):.1f} eps/min(B)"


# --------------------------------------------------------------------------------------------------
# Stereographic logmap: derivatives at coincidence, across c = 0 and at both seams; the sphere's far base points and
# antipode; round trip and length
# --------------------------------------------------------------------------------------------------

_E1_2 = _unit2(0.7)
_E2_2 = _unit2(2.3)


def _chart_radius(a: float, c: float) -> float:
    """Chart radius of a point at scaled radius ``a`` (c > 0), angle ``a`` from the chart origin (c < 0), or ``a/2``."""
    if c > 0:
        return float(np.tanh(a / 2) / np.sqrt(c))
    if c < 0:
        return float(np.tan(a / 2) / np.sqrt(-c))
    return a / 2


def _np_u_sq(y_D: np.ndarray, x_D: np.ndarray, c) -> float:
    """The signed ``u² = c‖y - x‖²/(B_x·B_y)`` in long double: ``sinh²`` (c > 0) or ``-sin²`` (c < 0) of half the angle."""
    y_D, x_D = np.asarray(y_D, dtype=_LD), np.asarray(x_D, dtype=_LD)
    d_D = y_D - x_D
    return float(_LD(c) * (d_D @ d_D) / ((1 - _LD(c) * (x_D @ x_D)) * (1 - _LD(c) * (y_D @ y_D))))


def _seam_step(x_D: np.ndarray, c: float, target: float, hi: float) -> float:
    """``t`` with ``|u²(x + t·E2, x)| = target``, by bisection on ``[0, hi]``, where ``|u²|`` grows with ``t``."""
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if abs(_np_u_sq(x_D + mid * _E2_2, x_D, c)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_SEAM_REL = 1e-4  # |u²| = (1 ± 1e-4)/16 on the two sides of `_arsinhc`'s seam (the switch to the far sphere form)
_USE_Y_REL = 1e-5  # ‖y‖ = ‖x‖/2·(1 ± 1e-5) on the two sides of the switch of the direction's spelling


def _stereo_logmap_cases(c: float) -> list[tuple[str, np.ndarray]]:
    """``(label, p)`` with ``p = (y, x, c)`` in dimension 2, after the design's case list (dimension 3 there).

    ``|c| ≥ 1e-2``: base points at scaled radius 0, 1, 6 (angle 0, 1, 2.5 on the sphere) along E1; ``y = x``, ``y - x``
    of scaled length 1e-20 to 1e-3, a moderate and a far second point, and both sides of the seam ``|u²| = 1/16`` (base
    radius 0 and 1). The sphere adds both sides of the direction's switch ``4‖y‖² = ‖x‖²`` and a pair 0.01 rad short of
    the antipode. ``|c| < 1e-2`` (the curvature crossing 0): base points 0 and 0.5·E1, ``y - x`` from 0 to 1 and 300
    (the far region on both sides of ``c = 0``), and the seam; the long-double finite differences in ``c`` step across
    ``c = 0`` there.
    """
    cases = []

    def add(label, y_D, x_D):
        cases.append((label, np.concatenate([y_D, x_D, [c]])))

    if abs(c) < 1e-2:
        for x_D in (np.zeros(2), 0.5 * _E1_2):
            tag = f"|x|={np.linalg.norm(x_D):g}"
            norms = (*_TINY_NORMS, 1.0) + ((300.0,) if c != 0 else ())
            for n in norms:
                add(f"{tag} |y-x|={n:g}", x_D + n * _E2_2, x_D)
            if c != 0:
                for s, m in (("-", 1 - _SEAM_REL), ("+", 1 + _SEAM_REL)):
                    add(f"{tag} seam far {s}", x_D + _seam_step(x_D, c, m / 16, 0.9 / np.sqrt(abs(c))) * _E2_2, x_D)
        return cases
    k = abs(c)
    for a in (0.0, 1.0, 6.0) if c > 0 else (0.0, 1.0, 2.5):
        x_D = _chart_radius(a, c) * _E1_2
        gap = 1 - c * x_D @ x_D
        tag = f"a={a:g}"
        add(f"{tag} coinc", x_D.copy(), x_D)
        for s in _TINY_NORMS[1:]:
            add(f"{tag} sep{s:g}", x_D + s * gap / (2 * np.sqrt(k)) * _E2_2, x_D)
        add(f"{tag} mod", _chart_radius(1.5, c) * _E2_2, x_D)
        if c > 0:
            far_D = -_E1_2 + 0.05 * _E2_2
            add(f"{tag} far", _chart_radius(6.0, c) * far_D / np.linalg.norm(far_D), x_D)
        else:
            add(f"{tag} far", _chart_radius(2.5, c) * _E2_2, x_D)
        if a < 2:
            for s, m in (("-", 1 - _SEAM_REL), ("+", 1 + _SEAM_REL)):
                add(f"{tag} seam far {s}", x_D + _seam_step(x_D, c, m / 16, 0.9 / np.sqrt(k)) * _E2_2, x_D)
    if c < 0:
        x_D = _chart_radius(2.5, c) * _E1_2
        for s, m in (("-", 1 - _USE_Y_REL), ("+", 1 + _USE_Y_REL)):
            add(f"a=2.5 seam use_y {s}", 0.5 * np.linalg.norm(x_D) * m * _E2_2, x_D)
        anti_D = -_E1_2 + 0.003 * _E2_2
        add("a=1 anti", _chart_radius(np.pi - 1.0 - 0.01, c) * anti_D / np.linalg.norm(anti_D), _chart_radius(1.0, c) * _E1_2)
    return cases


def _stereo_seam_side(label: str, p_P: np.ndarray, c: float, dtype) -> tuple[float, float] | None:
    """Signed relative distance of the stored inputs from a seam, and the margin the ``dtype`` rounding needs.

    ``16·|u²| - 1`` for the far seam, ``4‖y‖²/‖x‖² - 1`` for the direction's switch (negative = the ``y - p·x``
    spelling). The margin is ``20·eps/min(B, 1)``.
    """
    if "seam" not in label:
        return None
    y_D, x_D = np.asarray(p_P[:_D2], dtype=_LD), np.asarray(p_P[_D2 : 2 * _D2], dtype=_LD)
    eps = float(np.finfo(np.dtype(dtype)).eps)
    gap = min(_case_gap("logmap", np.asarray(p_P, np.float64), c), 1.0)
    if "use_y" in label:
        return float(4 * (y_D @ y_D) / (x_D @ x_D) - 1), 20 * eps
    return float(16 * abs(_np_u_sq(y_D, x_D, c)) - 1), 20 * eps / gap


# float32 scaled error: 3e-5 (measured 9e-6 against mpmath, design spec 6.1 item 1), 3e-3 at a base point at scaled
# radius 6 (B_x ≈ 1e-2; 9.5e-4 there, 1.8e-3 in this file's 'a=6 far' pair at c = 0.1), 1e-5 on both sides of a seam
# (3e-6). float64: what the long-double finite differences resolve (the library is right to 1.7e-12 against mpmath):
# 1e-12 where the gaps are at least 0.1 (largest error not covered by the noise rule below: 5.1e-14), and
# `_DERIV_TOL_NEAR_BOUNDARY` next to the boundary (radius 6: 2e-7, the oracle's own rounding). Without a 64-bit
# long-double mantissa the oracle resolves less, and `_DERIV_TOL` applies.
# One exception: at |c| < 1e-2 with |u²| ≥ 1/16 (`|y-x|=300` and `seam far +`) the block ∂²/∂c² is the second derivative
# of `_arsinhc`'s / `_arctanc`'s closed form alone, which float32 gets to 1.8e-4 relative just past the seam (the
# chain rule through z = √z2 cancels; logs/2026-12-04_v1.7/P-slog/probe_arsinhc_seam.txt). Measured up to 6.7e-5 there,
# and 7.4e-5 for the 1.6 body at the same inputs (probe_deriv_errors.txt), so 2e-4. The design spec's 3e-5 / 1e-5 did
# not see it: its unit for ∂²/∂c² at c = 1e-6 is 1/√|c|^5 = 1e15, this file's is 1.
# On a GPU the sphere's 'a=1 anti' pair (0.01 rad short of the antipode, condition about 100) gets 7e-5: the A100's
# float32 logmap value there is 5.9e-6 off (CPU 1.1e-6), and its blocks in c reach 3.6e-5 (d/dc) and 4.4e-5 (d²/dc²)
# at c = -1 (CPU at most 3.9e-6).
_STEREO_LOGMAP_TOL32 = {"default": 3e-5, "radius 6": 3e-3, "seam": 1e-5, "closed form at small c": 2e-4, "antipode GPU": 7e-5}
_STEREO_LOGMAP_TOL64 = 1e-12 if np.finfo(_LD).eps < 1e-18 else _DERIV_TOL[jnp.float64]


def _stereo_tol32(label: str, c: float, on_gpu: bool) -> float:
    if on_gpu and c < 0 and label == "a=1 anti":
        return _STEREO_LOGMAP_TOL32["antipode GPU"]
    if abs(c) < 1e-2 and ("seam far +" in label or "|y-x|=300" in label):
        return _STEREO_LOGMAP_TOL32["closed form at small c"]
    if "seam" in label:
        return _STEREO_LOGMAP_TOL32["seam"]
    return _STEREO_LOGMAP_TOL32["radius 6" if label.startswith("a=6") else "default"]


def _stereo_fd_oracle(p_P: np.ndarray, c: float, rel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`_fd_oracle` of the logmap, with steps that follow the map's own scale next to its two singularities.

    Ball (``c ≥ 1e-2``): the step in ``c`` is ``rel·B·c``. The default ``rel·B·k/(1 + k·s)`` shrinks with
    ``s = ‖y - x‖²/B_x²``, which reaches 4e4 for a pair near opposite sides of the ball, and gives a step of 1e-10.
    The textbook ``artanh`` next to its pole carries a long-double rounding of ``eps·(1 + u²)`` relative, which
    that step squared turned into errors of order 1 in ``∂²/∂c²`` (the radius-6 'mod' and 'far' pairs). ``c`` acts
    through ``B = 1 - c‖·‖²`` (scale ``B/‖·‖² ≥ B·c``) and through ``u² ∝ c`` (scale at least ``c``).

    Sphere (``c ≤ -1e-2``): the steps of the points shrink by ``√(1 + u²)``, the cosine of half the angle, which
    is the distance to the antipode on the scale of the chart. At 0.01 rad short of it the default steps came to
    a tenth of that distance, and the second differences in the points were off by up to 1e-3.
    """
    if c >= 1e-2:
        gap = min(_case_gap("logmap", p_P, c), 1.0)
        return _fd_oracle("logmap", p_P, _D2, rel=rel, h_c=rel * gap * c)
    if c <= -1e-2:
        cos_half = float(np.sqrt(1 + _np_u_sq(p_P[:_D2], p_P[_D2 : 2 * _D2], c)))
        return _fd_oracle("logmap", p_P, _D2, rel=rel, point_scale=cos_half)
    return _fd_oracle("logmap", p_P, _D2, rel=rel)


# A block passes within three times the finite differences' noise where that exceeds its tolerance; the noise itself must
# stay below this cap, so that a case the oracle cannot resolve fails instead of passing on its own noise. Measured at
# most 1.4e-5 (radius-6 pairs; 0.07 to 2.6 there before the step in c followed the map's scale).
_STEREO_FD_NOISE_CAP = 1e-4


def _check_stereo_logmap_cases(cases: list[tuple[str, np.ndarray]], c: float, dtype, on_gpu: bool) -> None:
    suite = _ad_suite("stereographic", "logmap", dtype, _D2)
    failures = []
    seam_signs: dict[str, dict[str, float]] = {}
    for label, p_P in cases:
        p_stored_P = np.asarray(p_P.astype(np.dtype(dtype)), dtype=np.float64)
        side = _stereo_seam_side(label, p_stored_P, c, dtype)
        if side is not None:
            pred, margin = side
            assert abs(pred) >= margin, f"{label}: {pred:.2e} from the seam, needs {margin:.2e}"
            seam_signs.setdefault(label[:-1], {})[label[-1]] = pred
        got = suite(jnp.asarray(p_stored_P, dtype=dtype))
        want = _stereo_fd_oracle(p_stored_P, c, rel=5e-4)
        errors = _block_errors(*got, want=want, c=c, dim=_D2)
        coarse = _stereo_fd_oracle(p_stored_P, c, rel=1e-3)
        noise = _block_errors(coarse[0], coarse[1], coarse[2], coarse[2], want=want, c=c, dim=_D2)
        unresolved = {k: f"{3 * e:.1e}" for k, e in noise.items() if not 3 * e <= _STEREO_FD_NOISE_CAP}
        if unresolved:
            failures.append(f"{label}: oracle noise above {_STEREO_FD_NOISE_CAP:g}: {unresolved}")
        if dtype == jnp.float32:
            tol = _stereo_tol32(label, c, on_gpu)
        else:
            near = _case_gap("logmap", p_stored_P, c) < 0.1
            tol = _DERIV_TOL_NEAR_BOUNDARY[dtype] if near else _STEREO_LOGMAP_TOL64
        bad = {k: f"{e:.1e}" for k, e in errors.items() if not e <= max(tol, 3 * noise[k])}
        if bad:
            failures.append(f"{label}: {bad}")
    for seam, preds in seam_signs.items():
        assert preds["-"] * preds["+"] < 0, f"{seam}: both cases on one side ({preds})"
    assert not failures, f"stereographic.logmap c={c} ({len(failures)} of {len(cases)} cases):\n" + "\n".join(failures)


# The design's curvatures without ±1e-3 (the crossing of 0 is covered by 0 and ±1e-6, the far sphere by -0.1 and -1)
_STEREO_LOGMAP_DERIV_CURVATURES = (1.0, 0.1, 1e-6, 0.0, -1e-6, -0.1, -1.0)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("c", _STEREO_LOGMAP_DERIV_CURVATURES)
def test_stereographic_logmap_derivatives_match_finite_differences(c, dtype, on_gpu):
    """Value, ``jacrev``, ``jacfwd(jacrev)`` and ``jacrev(jacrev)`` of ``Stereographic.logmap`` in ``(y, x, c)``.

    Before 1.7.0 (float32) every second derivative was NaN at ``y = x``, at every curvature and base point, and NaN or
    wrong (error up to 2e8) at ``‖y - x‖`` of 1e-20 to 1e-8; float64 was wrong (up to 1.5) at 1e-15 to 1e-8. At
    ``c = 0`` and ``±1e-6`` the blocks in ``c`` are checked against differences that step across ``c = 0``.
    """
    _check_stereo_logmap_cases(_stereo_logmap_cases(c), c, dtype, on_gpu)


def _sphere_scaled_error(v32_D, v64_D, x_D, c: float) -> float:
    """``√k·λ_x·‖v32 - v64‖``: the scaled Riemannian length at ``x`` of the difference of two tangent vectors."""
    x_D = np.asarray(x_D, np.float64)
    lam = 2 / (1 - c * x_D @ x_D)
    return float(np.sqrt(abs(c)) * lam * np.linalg.norm(np.asarray(v32_D, np.float64) - np.asarray(v64_D, np.float64)))


def _logmap_32_64(y_D: np.ndarray, x_D: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The float32 result, the float64 result on the same float32-valued inputs, and the stored base point."""
    y32_D, x32_D = jnp.asarray(y_D, jnp.float32), jnp.asarray(x_D, jnp.float32)
    v32_D = np.asarray(Stereographic(dtype=jnp.float32).logmap(y32_D, x32_D, c), np.float64)
    y64_D, x64_D = jnp.asarray(y32_D, jnp.float64), jnp.asarray(x32_D, jnp.float64)
    v64_D = np.asarray(Stereographic(dtype=jnp.float64).logmap(y64_D, x64_D, c))
    return v32_D, v64_D, np.asarray(x32_D, np.float64)


@pytest.mark.parametrize("dim", [16, 512])
@pytest.mark.parametrize("c", [-1.0, -0.1])
def test_stereographic_logmap_near_the_antipode_float32(c, dim):
    """Base point at angle 3, target on the opposite ray 0.01 rad short of its antipode: float32 against float64.

    Scaled error at most 1.2e-6 measured; before 1.7.0 2.8e-4 to 3.3e-4 (the floored denominators). Bound 1.5e-5.
    """
    k = -c
    g_D = np.random.default_rng(dim).standard_normal(dim)
    g_D /= np.linalg.norm(g_D)
    x_D = _chart_radius(3.0, c) * g_D
    y_D = -_chart_radius(np.pi - 3.0 - 0.01, c) * g_D
    v32_D, v64_D, x32_D = _logmap_32_64(y_D, x_D, c)
    assert np.all(np.isfinite(v32_D))
    # the result is a step of angle about π - 0.01 inward
    assert abs(np.sqrt(k) * 2 / (1 - c * x32_D @ x32_D) * np.linalg.norm(v64_D) - (np.pi - 0.01)) < 1e-4
    err = _sphere_scaled_error(v32_D, v64_D, x32_D, c)
    assert err < 1.5e-5, f"scaled error {err:.1e}"


@pytest.mark.parametrize(("kind", "radius"), [("far base", 1e4), ("far base", 1e8), ("far target", 1e4), ("far target", 1e12)])
@pytest.mark.parametrize("c", [-1.0, -0.1])
def test_stereographic_logmap_far_out_in_the_sphere_chart_float32(kind, radius, c):
    """One point at chart radius ``R/√k``, the other at ``0.5/√k`` in an independent direction: float32 against
    float64 on the same inputs, relative error.

    Measured at most 2.9e-7 (far base, R up to 1e8) and 9.0e-8 (far target, R = 1e12). Before 1.7.0 a far base point
    lost the direction to cancellation: 7e-4 to 1e-3 at R = 1e4, 1.6 at 1e8 (on these inputs); a far target at 1e12
    gave 1.0. Bound 1e-6 (probe_values.txt in logs/2026-12-04_v1.7/P-slog).
    """
    k = -c
    rng = np.random.default_rng(16)
    e1_D, e2_D = rng.standard_normal(16), rng.standard_normal(16)
    far_D = radius / np.sqrt(k) * e1_D / np.linalg.norm(e1_D)
    near_D = 0.5 / np.sqrt(k) * e2_D / np.linalg.norm(e2_D)
    x_D, y_D = (far_D, near_D) if kind == "far base" else (near_D, far_D)
    v32_D, v64_D, _ = _logmap_32_64(y_D, x_D, c)
    assert np.all(np.isfinite(v32_D)) and np.all(np.isfinite(v64_D))
    rel = np.linalg.norm(v32_D - v64_D) / np.linalg.norm(v64_D)
    assert rel < 1e-6, f"relative error {rel:.1e}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("c", [-1.0, -0.25])
def test_stereographic_logmap_at_the_exact_antipode_is_not_finite(c, dtype):
    """The map is singular at the antipode ``x/(c‖x‖²)``; before 1.7.0 it returned the zero vector there."""
    x_D = jnp.asarray([0.5, 0.0, 0.0], dtype)
    y_D = x_D / (c * jnp.sum(x_D * x_D))  # -2·e1 or -8·e1, exact
    v_D = Stereographic(dtype=dtype).logmap(y_D, x_D, c)
    assert not np.all(np.isfinite(np.asarray(v_D)))


def test_stereographic_logmap_next_to_the_antipode_float64():
    """``x = tan(0.5)·e1``, ``y = -tan((π - 1 - δ)/2)·e1``, ``δ = 1e-8``, c = -1: against ``-(θ_x + θ_y)·B_x/2·e1``
    with the angles ``θ = 2·arctan(|·|)`` of the stored inputs. Relative error 2.2e-16 measured; before 1.7.0 the
    floored denominators cost 1.4e-7 (1.4e-3 at δ = 1e-12).
    """
    x_D = np.array([np.tan(0.5), 0.0, 0.0])
    y_D = np.array([-np.tan((np.pi - 1.0 - 1e-8) / 2), 0.0, 0.0])
    v_D = np.asarray(Stereographic(dtype=jnp.float64).logmap(jnp.asarray(y_D), jnp.asarray(x_D), -1.0))
    angle = 2 * np.arctan(np.abs(x_D[0])) + 2 * np.arctan(np.abs(y_D[0]))
    want_D = np.array([-angle * (1 + x_D @ x_D) / 2, 0.0, 0.0])
    rel = np.linalg.norm(v_D - want_D) / np.linalg.norm(want_D)
    assert rel < 1e-8, f"relative error {rel:.1e}"


def test_stereographic_logmap_tiny_separation_far_out_float32():
    """c = 0.1, base point at scaled radius 12, ``y - x`` tangential of chart length 4e-20: float32 against float64 on
    the same inputs. 5e-16 relative measured; 0.37 before 1.7.0 (``(-x) ⊕ y`` formed and normalised)."""
    c = 0.1
    x_D = np.array([np.tanh(6.0) / np.sqrt(c), 0.0])
    y_D = x_D + np.array([0.0, 4e-20])
    v32_D, v64_D, _ = _logmap_32_64(y_D, x_D, c)
    rel = np.linalg.norm(v32_D - v64_D) / np.linalg.norm(v64_D)
    assert rel < 1e-5, f"relative error {rel:.1e}"


def _far_pair_mixed_errors(c: float, radius: float = 6.0, copies: int = 32) -> np.ndarray:
    """Error of the float32 ``jacfwd(jacrev)`` block d2/(dc dy) of ``Stereographic.logmap`` against float64 on the same
    float32-stored inputs, scaled as in ``_block_errors``, over rotated copies of a far pair: both points at scaled
    radius ``radius``, the target nearly opposite the base point (tilted 0.02 to 0.08 rad off the antipodal ray)."""
    rng = np.random.default_rng(0)
    phis, tilts = rng.uniform(0, 2 * np.pi, copies), rng.uniform(0.02, 0.08, copies)
    chart = np.tanh(radius / 2) / np.sqrt(c)
    suite32 = _ad_suite("stereographic", "logmap", jnp.float32, _D2)
    suite64 = _ad_suite("stereographic", "logmap", jnp.float64, _D2)
    errors = []
    for phi, tilt in zip(phis, tilts, strict=True):
        e1_D, e2_D = np.array([np.cos(phi), np.sin(phi)]), np.array([-np.sin(phi), np.cos(phi)])
        far_D = -e1_D + tilt * e2_D
        p_P = np.concatenate([chart * far_D / np.linalg.norm(far_D), chart * e1_D, [c]]).astype(np.float32)
        got = suite32(jnp.asarray(p_P))
        value_D, jac_DP, _, hess_DPP = suite64(jnp.asarray(p_P, jnp.float64))
        want = (np.asarray(value_D), np.asarray(jac_DP), np.asarray(hess_DPP))
        errors.append(_block_errors(*got, want=want, c=c, dim=_D2)["fwd-rev d2/dcda"])
    return np.array(errors)


@pytest.mark.parametrize("c", [0.1, 2.5])
def test_stereographic_logmap_mixed_curvature_derivative_far_pair_float32(c):
    """Forward-over-reverse d2/(dc dy) of ``Stereographic.logmap`` at 32 rotated copies of a far pair at scaled radius
    6 near the boundary, float32 against float64, at curvatures where ``c*|y|^2`` is not exactly representable.

    Median over the copies 3.4e-4 (c = 0.1) and 2.8e-4 (c = 2.5) measured, as in 1.6.0 (2.7e-4, 2.1e-4). The 1.7 body
    before the fix shared the product ``c*|y|^2`` between ``p`` and ``gap_y``, which rounded ``gap_y`` in the compiled
    graph: 1.9e-3 and 1.2e-3. Bound 1e-3 on the median (logs/2026-12-04_v1.7/P-slog-mixed). The unfixed spelling
    fails this test only where the backend contracts the shared product into a fused multiply-add (FMA): with
    ``XLA_FLAGS=--xla_cpu_max_isa=SSE4_2`` it passes.
    """
    errors = _far_pair_mixed_errors(c)
    assert np.all(np.isfinite(errors))
    median = float(np.median(errors))
    assert median < 1e-3, f"median {median:.1e}, max {np.max(errors):.1e}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [1.0, 0.1, 0.0, -0.1, -1.0])
def test_stereographic_logmap_round_trip_and_length(c, dim, dtype):
    """``exp_x(log_x(y)) = y`` and ``d(x, y) = λ_x‖log_x(y)‖``, points at scaled radius (angle) up to 2.5, at the
    suite's tolerances."""
    tol = 4e-3 if dtype == jnp.float32 else 1e-7
    rng = np.random.default_rng(dim)
    rows = 64

    def chart_points():
        g_BD = rng.standard_normal((rows, dim))
        radius_B1 = np.array([[_chart_radius(a, c)] for a in rng.uniform(0, 2.5, rows)])
        return jnp.asarray(radius_B1 * g_BD / np.linalg.norm(g_BD, axis=1, keepdims=True), dtype)

    manifold = Stereographic(dtype=dtype)
    x_BD, y_BD = chart_points(), chart_points()
    v_BD = jax.vmap(manifold.logmap, in_axes=(0, 0, None))(y_BD, x_BD, c)
    back_BD = jax.vmap(manifold.expmap, in_axes=(0, 0, None))(v_BD, x_BD, c)
    np.testing.assert_allclose(np.asarray(back_BD), np.asarray(y_BD), rtol=tol, atol=tol)
    dist_B = jax.vmap(manifold.dist, in_axes=(0, 0, None))(x_BD, y_BD, c)
    length_B = jax.vmap(manifold.tangent_norm, in_axes=(0, 0, None))(v_BD, x_BD, c)
    np.testing.assert_allclose(np.asarray(length_B), np.asarray(dist_B), rtol=tol, atol=tol)


def _stereographic_logmap_1_6(y_D, x_D, c):
    """The 1.6 body of ``Stereographic._logmap``, kept as the reference its ``c > 0`` values are pinned to."""
    from hyperbolix.manifolds._gyrovector_core import _addition, _conformal_factor
    from hyperbolix.utils.math_utils import MIN_NORM, floor_at, safe_norm

    sub_D = _addition(-x_D, y_D, c)
    sub_norm = floor_at(safe_norm(sub_D)[..., None], MIN_NORM)
    lam = _conformal_factor(x_D, c)
    half_dist = stereographic_module._artan_k_pair(sub_norm, stereographic_module._sin_k_half_dist(x_D, y_D, c), -c)
    return 2.0 * half_dist * (sub_D / (lam * sub_norm))


# Measured: 4.3 (float32) and 6.0 (float64) eps/min(B); as raw relative differences 4.4e-3 and 3.9e-5, at the pairs
# nearest the cap (scaled radius 12 / 26, where eps/B is about 5e-3 / 1e-5).
_STEREO_LOGMAP_PIN_EPS = 18.0


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dim", [2, 16, 512])
@pytest.mark.parametrize("c", [1.0, 0.1])
def test_stereographic_logmap_values_equal_the_1_6_body(c, dim, dtype):
    """For ``c > 0`` the new body moves values by rounding only: ``‖new - old‖/‖old‖`` in units of ``eps/min(B)``
    on the pairs of the Poincaré pin above (scaled radius up to 12 / 26, every fourth pair nearly coincident)."""
    x_BD, y_BD = _logmap_pin_pairs(c, dim, dtype)
    manifold = Stereographic(dtype=dtype)
    c_arr = jnp.asarray(c, dtype)
    new_BD = np.asarray(jax.jit(jax.vmap(manifold.logmap, in_axes=(0, 0, None)))(y_BD, x_BD, c_arr), np.float64)
    old_BD = np.asarray(jax.jit(jax.vmap(_stereographic_logmap_1_6, in_axes=(0, 0, None)))(y_BD, x_BD, c_arr), np.float64)
    rel_B = np.linalg.norm(new_BD - old_BD, axis=1) / np.maximum(np.linalg.norm(old_BD, axis=1), 1e-300)
    x64_BD, y64_BD = np.asarray(x_BD, np.float64), np.asarray(y_BD, np.float64)
    gap_min_B = np.minimum(1 - c * np.sum(x64_BD**2, axis=1), 1 - c * np.sum(y64_BD**2, axis=1))
    scaled_B = rel_B * gap_min_B / float(jnp.finfo(dtype).eps)
    assert float(np.max(scaled_B)) <= _STEREO_LOGMAP_PIN_EPS, f"largest difference {np.max(scaled_B):.1f} eps/min(B)"
