"""Second derivatives of the two-point operations of the ball models and of proper velocity.

The models are ``Poincare``, ``Stereographic`` at ``c > 0`` and at ``c < 0``, ``Klein`` and ``ProperVelocity``; the
operations ``dist``, ``sqdist``, ``logmap``, ``ptransp``, ``gyro_difference`` and ``addition``, called through the
public methods. Each is a scalar function of ``z = (x, y, c)`` in the model's own coordinates; a vector-valued map
is contracted with a fixed covector, and ``ptransp`` transports a fixed vector from ``x`` to ``y``. The cases are the
singular sets of ``test_hyperboloid_second_derivatives.py``: one ray (same and opposite side), a coincident pair, a
point at the origin, both at the origin, the origin with a far partner, and two points at equal radii, each at
offsets 0 to 1e-3 off the set.

Oracles: fourth-order central differences of the float64 value (gradient) and of the float64 gradient (Hessian),
which share no autodiff with the derivatives under test; the closed-form metric for the Hessian of ``sqdist`` at a
coincident pair; float64 at the same stored inputs for the float32 rows.

Dimension key: N cases  Z flat case vector (2·D + 1)  D point dim
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Klein, Poincare, ProperVelocity, Stereographic

D = 3
OFFSETS = (0.0, 1e-12, 1e-9, 1e-6, 1e-3)

_rng = np.random.default_rng(7)


def _unit(v):
    return v / np.linalg.norm(v)


_E = _unit(_rng.normal(size=D))
_E2 = _rng.normal(size=D)
_E2 = _unit(_E2 - (_E2 @ _E) * _E)
_U = _unit(_rng.normal(size=D))
_V = _unit(_rng.normal(size=D))
_G_D = _rng.normal(size=D)  # fixed covector of the vector-valued maps
_T_D = _rng.normal(size=D)  # fixed tangent vector that ptransp transports

# model: (class, chart norm at scaled radius a for |c| = 1, curvatures, scaled radius of the far point). The chart
# norm is divided by √|c|. The far point sits at 2 in Klein, whose differences leave the ball at 4 (norm tanh(4)), and
# on the sphere, whose antipode lies at π.
MODELS: dict[str, tuple[type, Callable[[float], float], tuple[float, ...], float]] = {
    "Poincare": (Poincare, lambda a: np.tanh(a / 2), (0.1, 1.0, 2.5), 4.0),
    "Stereographic c>0": (Stereographic, lambda a: np.tanh(a / 2), (0.1, 1.0, 2.5), 4.0),
    "Stereographic c<0": (Stereographic, lambda a: np.tan(a / 2), (-0.1, -1.0, -2.5), 2.0),
    "Klein": (Klein, np.tanh, (0.1, 1.0, 2.5), 2.0),
    "ProperVelocity": (ProperVelocity, np.sinh, (0.1, 1.0, 2.5), 4.0),
}
# Ball charts at c > 0: next to the boundary the operations change on the scale of the gap 1 - c‖p‖², not of 1/√c.
_BALL_MODELS = ("Poincare", "Stereographic c>0", "Klein")

# name: (x, y) as functions of (rho, far, off); rho(a) is the chart norm at scaled radius a
_SETS = {
    "same ray": lambda rho, far, off: (rho(1) * _E, 1.25 * rho(1) * _E + off * _E2),
    "opposite ray": lambda rho, far, off: (rho(1) * _E, -1.25 * rho(1) * _E + off * _E2),
    "coincident": lambda rho, far, off: (rho(1) * _E, rho(1) * _E + off * _U),
    "x at origin": lambda rho, far, off: (off * _U, rho(1) * _E),
    "y at origin": lambda rho, far, off: (rho(1) * _E, off * _U),
    "both at origin": lambda rho, far, off: (off * _U, off * _V),
    "x at origin, y far": lambda rho, far, off: (off * _U, rho(far) * _E),
    # equal radii at offset 0, different directions; the offset moves y's radius
    "equal radii": lambda rho, far, off: (rho(1) * _E, rho(1) * _E2 + off * _E2),
}
# Sets on which `dist` is not differentiable at offset 0 (a coincident pair).
_COINCIDENT_SETS = ("coincident", "both at origin")

OPS = ("dist", "sqdist", "logmap", "ptransp", "gyro_difference", "addition")


def _set_cases_Z(model: str, set_name: str) -> np.ndarray:
    """(N, Z) float64 cases of one set: every curvature of the model and every offset."""
    _, radius, curvatures, far = MODELS[model]
    rows = []
    for c in curvatures:
        for off in OFFSETS:
            x, y = _SETS[set_name](lambda a, c=c: radius(a) / np.sqrt(abs(c)), far, off)
            rows.append(np.concatenate([x, y, [c]]))
    return np.stack(rows)


def _cases(model: str, op: str) -> tuple[np.ndarray, list[str]]:
    """(N, Z) cases of every set that ``op`` is differentiable on, and the set name of each row."""
    blocks, names = [], []
    for set_name in _SETS:
        if op == "dist" and set_name in _COINCIDENT_SETS:
            continue
        block = _set_cases_Z(model, set_name)
        blocks.append(block)
        names += [set_name] * len(block)
    return np.concatenate(blocks), names


def _op(model: str, op: str, dtype) -> Callable:
    """``op`` of a ``model`` manifold of ``dtype`` as a scalar function of ``z = (x, y, c)``."""
    m = MODELS[model][0](dtype=dtype)
    g_D = jnp.asarray(_G_D, dtype)
    t_D = jnp.asarray(_T_D, dtype)

    def contract(v_D):  # elementwise and a sum: a dot of float32 vectors may run in TF32 on a GPU
        return jnp.sum(g_D * v_D)

    fns = {
        "dist": lambda z: m.dist(z[:D], z[D : 2 * D], z[2 * D]),
        "sqdist": lambda z: m.sqdist(z[:D], z[D : 2 * D], z[2 * D]),
        "logmap": lambda z: contract(m.logmap(z[D : 2 * D], z[:D], z[2 * D])),
        "ptransp": lambda z: contract(m.ptransp(t_D, z[:D], z[D : 2 * D], z[2 * D])),
        "gyro_difference": lambda z: contract(m.gyro_difference(z[:D], z[D : 2 * D], z[2 * D])),
        "addition": lambda z: contract(m.addition(z[:D], z[D : 2 * D], z[2 * D])),
    }
    return fns[op]


@functools.cache
def _compiled(model: str, op: str, dtype_name: str, order: int) -> Callable:
    """``jit(vmap)`` of the value (order 0), the gradient (1) or the Hessian (2) of ``op``."""
    fn = _op(model, op, jnp.dtype(dtype_name))
    fn = (fn, jax.grad(fn), jax.hessian(fn))[order]
    return jax.jit(jax.vmap(fn))


def _eval(model: str, op: str, z_NZ: np.ndarray, order: int) -> np.ndarray:
    """Value, gradient or Hessian at the cases, in the dtype of ``z_NZ``, returned as float64."""
    out = _compiled(model, op, z_NZ.dtype.name, order)(jnp.asarray(z_NZ))
    return np.asarray(out, np.float64)


def _steps(model: str, z_NZ: np.ndarray) -> np.ndarray:
    """Difference steps: 1e-3 of each entry's scale, ``max(|z|, 1/√|c|)`` for a coordinate and ``|c|`` for ``c``,
    times ``min(1, B_x, B_y)`` (``B = 1 - c‖·‖²``) in a ball chart at ``c > 0``, whose boundary is at ``B = 0``."""
    c_N = z_NZ[:, 2 * D]
    scale_NZ = np.maximum(np.abs(z_NZ), (1.0 / np.sqrt(np.abs(c_N)))[:, None])
    scale_NZ[:, 2 * D] = np.abs(c_N)
    if model in _BALL_MODELS:
        gap_x = 1.0 - c_N * np.sum(z_NZ[:, :D] ** 2, axis=1)
        gap_y = 1.0 - c_N * np.sum(z_NZ[:, D : 2 * D] ** 2, axis=1)
        scale_NZ *= np.minimum(1.0, np.minimum(gap_x, gap_y))[:, None]
    return 1e-3 * scale_NZ


def _central_differences(model: str, op: str, z_NZ: np.ndarray, order: int) -> np.ndarray:
    """Fourth-order central differences of the float64 value (``order`` 0) or gradient (1); derivative index last.

    The Hessian from differences of the gradient is symmetrized.
    """
    n, nz = z_NZ.shape
    step_NZ = _steps(model, z_NZ)
    probes = []
    for i in range(nz):
        for s in (-2.0, -1.0, 1.0, 2.0):
            zp = z_NZ.copy()
            zp[:, i] += s * step_NZ[:, i]
            probes.append(zp)
    values = _eval(model, op, np.concatenate(probes), order)  # (nz·4·n, ...)
    values = values.reshape(nz, 4, n, *values.shape[1:])
    out = np.zeros((n, *values.shape[3:], nz))
    for i in range(nz):
        d = (values[i, 0] - 8.0 * values[i, 1] + 8.0 * values[i, 2] - values[i, 3]) / 12.0
        out[..., i] = d / step_NZ[:, i].reshape(n, *([1] * (d.ndim - 1)))
    if order == 1:
        out = 0.5 * (out + np.swapaxes(out, 1, 2))
    return out


def _rel(got, want) -> float:
    """``max|got - want| / max(max|want|, 1e-3)``, the measure of ``test_hyperboloid_second_derivatives.py``."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    if not np.all(np.isfinite(got)):
        return np.inf
    return float(np.max(np.abs(got - want)) / max(float(np.max(np.abs(want))), 1e-3))


def _failures(errs_N: np.ndarray, names: list[str], bound: float) -> list[tuple[str, int, float]]:
    return [(names[i], i, float(e)) for i, e in enumerate(errs_N) if not e <= bound]


_PARAMS = [(model, op) for model in MODELS for op in OPS]

# ---------------------------------------------------------------------------------------------------------------
# Float64 gradient and Hessian against finite differences
# ---------------------------------------------------------------------------------------------------------------

# Measured at most 6.0e-8 for the gradient, on CPU and on an A100 (sqdist on the coincident set, c = 0.1, offset
# 1e-6), which is the differences' truncation error: a quarter of the step brings it to 2.3e-10. The Hessian: at most
# 7.9e-9 on CPU and 8.7e-9 on an A100 (logmap, both points at the origin), 1e-10 or less on most rows.
_FD64_GRAD_BOUND = 2e-7
_FD64_HESS_BOUND = 3e-8


@pytest.mark.parametrize(("model", "op"), _PARAMS)
def test_gradient_matches_finite_differences(model: str, op: str) -> None:
    """Float64 gradient in ``(x, y, c)``, under ``jit(vmap)``, on every set, curvature and offset, against
    fourth-order central differences of the float64 value."""
    z_NZ, names = _cases(model, op)
    got, want = _eval(model, op, z_NZ, 1), _central_differences(model, op, z_NZ, 0)
    errs = np.array([_rel(a, b) for a, b in zip(got, want, strict=True)])
    assert not _failures(errs, names, _FD64_GRAD_BOUND), _failures(errs, names, _FD64_GRAD_BOUND)


@pytest.mark.parametrize(("model", "op"), _PARAMS)
def test_hessian_matches_finite_differences(model: str, op: str) -> None:
    """Float64 Hessian in ``(x, y, c)``, under ``jit(vmap)``, on every set, curvature and offset, against
    fourth-order central differences of the float64 gradient."""
    z_NZ, names = _cases(model, op)
    got, want = _eval(model, op, z_NZ, 2), _central_differences(model, op, z_NZ, 1)
    errs = np.array([_rel(a, b) for a, b in zip(got, want, strict=True)])
    assert not _failures(errs, names, _FD64_HESS_BOUND), _failures(errs, names, _FD64_HESS_BOUND)


# ---------------------------------------------------------------------------------------------------------------
# Float32 against float64 at the same stored inputs
# ---------------------------------------------------------------------------------------------------------------

# Measured at most (CPU / A100): gradient 5.7e-6 / 6.7e-6 (Klein logmap, opposite ray), Hessian in (x, y) 3.9e-6 /
# 4.2e-6 (Poincaré ptransp, x at the origin and y far), c column 1.4e-3 / 1.5e-3 (ProperVelocity sqdist on the
# coincident set, c = 0.1, offset 1e-6; 6.9e-4 / 4.7e-4 on every other row).
_F32_BOUNDS = {"grad": 2e-5, "xy": 1.5e-5, "c": 3e-3}
# ProperVelocity.sqdist on the coincident set: the float32 gradient is accurate to the rounding of the hyperboloid
# lifts, whose chord x/x₀ - y/y₀ is a difference of two rounded quotients (the bound and the mechanism of
# test_hyperboloid_second_derivatives.py). Measured 5.5e-4 on CPU and 3.3e-4 on an A100. The ball models form y - x
# from the stored coordinates, which is exact for close points: 2.5e-7 there.
_F32_LIFTED_COINCIDENT_GRAD = 1.1e-3


@pytest.mark.parametrize(("model", "op"), _PARAMS)
def test_float32_derivatives_match_float64(model: str, op: str) -> None:
    """Float32 gradient, Hessian in ``(x, y)`` and mixed and second partials in ``c`` against float64 at the same
    stored inputs, within ``_F32_BOUNDS``; ``ProperVelocity.sqdist``'s gradient on the coincident set within
    ``_F32_LIFTED_COINCIDENT_GRAD``."""
    z32_NZ, names = _cases(model, op)
    z32_NZ = z32_NZ.astype(np.float32)
    z64_NZ = z32_NZ.astype(np.float64)
    g32, g64 = _eval(model, op, z32_NZ, 1), _eval(model, op, z64_NZ, 1)
    h32, h64 = _eval(model, op, z32_NZ, 2), _eval(model, op, z64_NZ, 2)
    xy = slice(0, 2 * D)
    failures = []
    for kind, errs in (
        ("grad", [_rel(a, b) for a, b in zip(g32, g64, strict=True)]),
        ("xy", [_rel(a[xy, xy], b[xy, xy]) for a, b in zip(h32, h64, strict=True)]),
        ("c", [_rel(a[:, 2 * D], b[:, 2 * D]) for a, b in zip(h32, h64, strict=True)]),
    ):
        bound_N = np.full(len(names), _F32_BOUNDS[kind])
        if kind == "grad" and (model, op) == ("ProperVelocity", "sqdist"):
            bound_N[np.asarray(names) == "coincident"] = _F32_LIFTED_COINCIDENT_GRAD
        failures += [(kind, names[i], i, e) for i, e in enumerate(errs) if not e <= bound_N[i]]
    assert not failures, failures


# ---------------------------------------------------------------------------------------------------------------
# sqdist: the Hessian at a coincident pair, the value, the series seam and c = 0
# ---------------------------------------------------------------------------------------------------------------


def _metric(model: str, x_D: np.ndarray, c: float) -> np.ndarray:
    """The metric tensor at ``x`` in the model's coordinates, in closed form."""
    if model.startswith(("Poincare", "Stereographic")):
        return (2.0 / (1.0 - c * x_D @ x_D)) ** 2 * np.eye(D)
    if model == "Klein":
        gap = 1.0 - c * x_D @ x_D
        return np.eye(D) / gap + c * np.outer(x_D, x_D) / gap**2
    return np.eye(D) - c * np.outer(x_D, x_D) / (1.0 + c * x_D @ x_D)  # ProperVelocity


def _twice_the_metric(model: str, z_Z: np.ndarray) -> np.ndarray:
    """Hessian of a squared distance at a coincident pair: ``2·[[G, -G], [-G, G]]`` in ``(x, y)``, 0 in ``c``."""
    g = _metric(model, z_Z[:D], z_Z[2 * D])
    hess = np.zeros((2 * D + 1, 2 * D + 1))
    hess[:D, :D] = hess[D : 2 * D, D : 2 * D] = 2.0 * g
    hess[:D, D : 2 * D] = hess[D : 2 * D, :D] = -2.0 * g
    return hess


# Measured at most 4.3e-16 (float64, Klein) and 2.0e-7 on CPU, 2.6e-7 on an A100 (float32, ProperVelocity).
_COINCIDENT_HESS_BOUNDS = {jnp.float64: 2e-15, jnp.float32: 1e-6}


@pytest.mark.parametrize("set_name", _COINCIDENT_SETS)
@pytest.mark.parametrize("model", list(MODELS))
def test_sqdist_hessian_at_a_coincident_pair_is_twice_the_metric(model: str, set_name: str) -> None:
    """At offset 0, ``sqdist`` has Hessian ``2·g`` (``g`` the closed-form metric) and 0 in every ``c`` entry, in
    float64 and in float32; ``dist(x, y, c) ** 2`` has Hessian 0 there."""
    z_NZ = _set_cases_Z(model, set_name)[:: len(OFFSETS)]  # offset 0 at every curvature
    for dtype, bound in _COINCIDENT_HESS_BOUNDS.items():
        z_cast_NZ = z_NZ.astype(dtype)
        got_NZZ = _eval(model, "sqdist", z_cast_NZ, 2)
        for z_Z, got_ZZ in zip(z_cast_NZ.astype(np.float64), got_NZZ, strict=True):
            assert _rel(got_ZZ, _twice_the_metric(model, z_Z)) <= bound, (dtype, z_Z, got_ZZ)
    dist_sq = jax.hessian(lambda z: _op(model, "dist", jnp.float64)(z) ** 2)
    assert np.all(np.asarray(dist_sq(jnp.asarray(z_NZ[0]))) == 0.0)


def _pairs(model: str, dtype, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """(N, D) pairs at scaled separations 1e-6 to 8 and scaled radii up to 4 (8 for PV), every curvature."""
    _, radius, curvatures, _ = MODELS[model]
    gen = np.random.default_rng(seed)
    a_max = 2.0 if model == "Klein" else (3.0 if model == "Stereographic c<0" else 4.0)
    a_max = 8.0 if model == "ProperVelocity" else a_max
    xs, ys, cs = [], [], []
    for c in curvatures:
        for _ in range(n):
            u, v = _unit(gen.normal(size=D)), _unit(gen.normal(size=D))
            sep = 10 ** gen.uniform(-6, np.log10(a_max))
            a_x = gen.uniform(0.0, a_max)
            a_y = float(np.clip(a_x + gen.uniform(-sep, sep), 0.0, a_max))
            angle = min(sep, np.pi) * gen.uniform()
            w = _unit(v - (v @ u) * u)
            xs.append(radius(a_x) / np.sqrt(abs(c)) * u)
            ys.append(radius(a_y) / np.sqrt(abs(c)) * (np.cos(angle) * u + np.sin(angle) * w))
            cs.append(c)
    return np.asarray(xs).astype(dtype), np.asarray(ys).astype(dtype), cs


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("model", list(MODELS))
def test_sqdist_is_the_squared_distance(model: str, dtype) -> None:
    """``sqdist`` equals ``dist ** 2`` of the same manifold to a few ulp of ``dist ** 2``, on pairs from 1e-6 to 8
    apart (scaled), near and far from the origin: the closed form keeps ``dist``'s accuracy. At a coincident pair
    the value and the gradient in ``(x, y, c)`` are exactly 0."""
    m = MODELS[model][0](dtype=dtype)
    x_ND, y_ND, cs = _pairs(model, dtype, 100, seed=1)
    c_N = jnp.asarray(cs, dtype)
    sq_N = np.asarray(jax.jit(jax.vmap(m.sqdist))(x_ND, y_ND, c_N), np.float64)
    d_N = np.asarray(jax.jit(jax.vmap(m.dist))(x_ND, y_ND, c_N), np.float64)
    eps = float(jnp.finfo(dtype).eps)
    # Measured at most 5.0 ulp on CPU and 15.5 on an A100, where both are up to 17 ulp from an extended-precision value.
    assert np.all(np.abs(sq_N - d_N**2) <= 32 * eps * d_N**2), np.max(np.abs(sq_N - d_N**2) / d_N**2) / eps
    value_and_grad = jax.jit(jax.vmap(jax.value_and_grad(m.sqdist, argnums=(0, 1, 2))))
    leaves = jax.tree.leaves(value_and_grad(x_ND, x_ND, c_N))
    assert all(np.all(np.asarray(leaf) == 0.0) for leaf in leaves), leaves


# The seam of the series in sqdist: u² = c·s² = 1/16 (ball and stereographic), S² = 1/16 (Klein), or the hyperboloid's
# sinh²(θ/2) = 1/16 (PV). As a scaled distance √|c|·d: 2·asinh(1/4), asinh(1/4), and 2·asin(1/4) on the sphere.
_SEAM_DISTANCE = {
    "Poincare": 2.0 * np.arcsinh(0.25),
    "Stereographic c>0": 2.0 * np.arcsinh(0.25),
    "Stereographic c<0": 2.0 * np.arcsin(0.25),
    "Klein": np.arcsinh(0.25),
    "ProperVelocity": 2.0 * np.arcsinh(0.25),
}


@pytest.mark.parametrize("model", list(MODELS))
def test_sqdist_derivatives_are_continuous_across_the_series_seam(model: str) -> None:
    """Float64, ``x`` at scaled radius 0 or 1, ``y`` at ``1 ∓ 1e-7`` times the seam's distance from it along a geodesic:
    the gradient and the Hessian in ``(x, y, c)`` on the two sides of the seam differ by at most 1e-5 of their size. A
    closed form that is not the series' function would jump by O(1) there."""
    m = MODELS[model][0](dtype=jnp.float64)
    _, radius, curvatures, _ = MODELS[model]
    fn = _op(model, "sqdist", jnp.float64)
    grad, hess = jax.jit(jax.grad(fn)), jax.jit(jax.hessian(fn))
    gen = np.random.default_rng(3)
    for c in curvatures:
        for a in (0.0, 1.0):
            x_D = radius(a) / np.sqrt(abs(c)) * _unit(gen.normal(size=D))
            v_D = m.tangent_proj(jnp.asarray(gen.normal(size=D)), jnp.asarray(x_D), c)
            v_D = v_D / m.tangent_norm(v_D, jnp.asarray(x_D), c)
            sides = []
            for factor in (1.0 - 1e-7, 1.0 + 1e-7):
                y_D = m.expmap(factor * _SEAM_DISTANCE[model] / np.sqrt(abs(c)) * v_D, jnp.asarray(x_D), c)
                z = jnp.asarray(np.concatenate([x_D, np.asarray(y_D), [c]]))
                sides.append((np.asarray(grad(z)), np.asarray(hess(z))))
            (g0, h0), (g1, h1) = sides
            # Measured at most 5.9e-7 (gradient) and 1.1e-6 (Hessian, ProperVelocity), on CPU and on an A100.
            assert np.max(np.abs(g1 - g0)) <= 4e-6 * np.max(np.abs(g0)), (c, a, g0, g1)
            assert np.max(np.abs(h1 - h0)) <= 4e-6 * np.max(np.abs(h0)), (c, a, h0, h1)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_stereographic_sqdist_across_zero_curvature(dtype) -> None:
    """``Stereographic.sqdist`` at ``c = 0`` is ``4‖x - y‖²``, and its gradient and Hessian in ``(x, y, c)`` at
    ``c = 0`` match fourth-order central differences in float64 whose ``c`` steps (1e-4) cross zero; float32 matches
    float64 at the same stored inputs."""
    sets = [s for s in _SETS if s != "x at origin, y far"]
    rows = [_set_cases_Z("Stereographic c>0", s)[len(OFFSETS) : 2 * len(OFFSETS)] for s in sets]  # c = 1 block
    z_NZ = np.concatenate(rows)
    z_NZ[:, 2 * D] = 0.0
    z_NZ = z_NZ.astype(dtype).astype(np.float64)
    value_N = _eval("Stereographic c>0", "sqdist", z_NZ.astype(dtype), 0)
    want_N = 4.0 * np.sum((z_NZ[:, :D] - z_NZ[:, D : 2 * D]) ** 2, axis=1)
    eps = float(jnp.finfo(dtype).eps)
    # Measured at most 0.74 eps; exactly 0 at a coincident pair.
    assert np.all(np.abs(value_N - want_N) <= 4 * eps * want_N), np.max(np.abs(value_N - want_N) / want_N)

    n, nz = z_NZ.shape
    step_NZ = np.full((n, nz), 1e-4)
    probes = []
    for i in range(nz):
        for s in (-2.0, -1.0, 1.0, 2.0):
            zp = z_NZ.copy()
            zp[:, i] += s * step_NZ[:, i]
            probes.append(zp)
    want = []
    for order in (0, 1):
        values = _eval("Stereographic c>0", "sqdist", np.concatenate(probes), order)
        values = values.reshape(nz, 4, n, *values.shape[1:])
        out = np.stack(
            [(values[i, 0] - 8.0 * values[i, 1] + 8.0 * values[i, 2] - values[i, 3]) / (12.0 * 1e-4) for i in range(nz)],
            axis=-1,
        )
        want.append(out if order == 0 else 0.5 * (out + np.swapaxes(out, 1, 2)))
    got_g = _eval("Stereographic c>0", "sqdist", z_NZ.astype(dtype), 1)
    got_h = _eval("Stereographic c>0", "sqdist", z_NZ.astype(dtype), 2)
    # Measured at most 1.2e-12 (float64) and 7.3e-8 (float32 on CPU; 5.7e-8 on an A100).
    bound = 5e-12 if dtype == jnp.float64 else 3e-7
    for i in range(n):
        assert _rel(got_g[i], want[0][i]) <= bound, (z_NZ[i], got_g[i], want[0][i])
        assert _rel(got_h[i], want[1][i]) <= bound, (z_NZ[i], got_h[i], want[1][i])


@pytest.mark.parametrize("model", ["Poincare", "Klein"])
def test_ball_sqdist_at_zero_curvature_is_the_flat_limit(model: str) -> None:
    """``Poincare.sqdist`` and ``Klein.sqdist`` at ``c = 0`` return the flat limit, ``4‖x - y‖²`` and ``‖x - y‖²``,
    with a finite gradient and Hessian, the derivative in ``c`` of the series, ``4‖w‖²(‖x‖² + ‖y‖²) - (4/3)‖w‖⁴``
    and ``(⟨x, w⟩)² + ‖y‖²‖w‖² - ‖w‖⁴/3`` with ``w = y - x``, and at a coincident pair twice the flat metric as the
    Hessian. The closed form, not selected there, divides by ``√c``."""
    gen = np.random.default_rng(4)
    for dtype in (jnp.float32, jnp.float64):
        fn = _op(model, "sqdist", dtype)
        for _ in range(5):
            x_D, y_D = gen.normal(size=D), gen.normal(size=D)
            for y in (y_D, x_D, 1e-3 * gen.normal(size=D)):
                z = jnp.asarray(np.concatenate([x_D, y, [0.0]]), dtype)
                z64 = np.asarray(z, np.float64)
                x, w = z64[:D], z64[D : 2 * D] - z64[:D]
                ww, xx, yy = w @ w, x @ x, z64[D : 2 * D] @ z64[D : 2 * D]
                if model == "Poincare":
                    want, want_c = 4.0 * ww, 4.0 * ww * (xx + yy) - 4.0 / 3.0 * ww**2
                else:
                    want, want_c = ww, (x @ w) ** 2 + yy * ww - ww**2 / 3.0
                eps = float(jnp.finfo(dtype).eps)
                # Measured at most 1.0 eps (value) and 2.7 eps (derivative in c, float64 on an A100; 1.1 on CPU).
                assert abs(float(fn(z)) - want) <= 4 * eps * want, (dtype, z64)
                g, h = np.asarray(jax.grad(fn)(z), np.float64), np.asarray(jax.hessian(fn)(z), np.float64)
                assert np.all(np.isfinite(g)) and np.all(np.isfinite(h)), (dtype, z64, g, h)
                assert abs(g[2 * D] - want_c) <= 8 * eps * max(abs(want_c), ww * (xx + yy + ww)), (dtype, g, want_c)
                if y is x_D:
                    assert _rel(h, _twice_the_metric(model, z64)) <= _COINCIDENT_HESS_BOUNDS[dtype], (dtype, z64, h)
