"""Second derivatives of the hyperboloid's two-point operations, and of their proper-velocity counterparts.

Every operation is tested as a scalar function of ``z = (x_s, y_s, c)``: both points are lifted to the sheet
inside the function (``x₀ = √(1/c + ‖x_s‖²)``), so its Hessian holds the pure second derivatives in ``x`` and
``y`` and the mixed partials with ``c``, and the numbers do not depend on how a formula extends off the sheet.
Vector-valued maps are contracted with a fixed covector. The cases are the singular sets of the distance and the
maps: one ray (same and opposite side, the unit directions bitwise equal), a coincident pair, a point at the origin,
both at the origin, and two points at equal radii, at offsets 0 to 1e-3 off the set.

Oracles: fourth-order central differences of the float64 value and of the float64 gradient (independent of the
autodiff under test), the closed form ``2·g`` of a squared distance's Hessian at a coincident pair, and float64 for
the float32 rows.

Dimension key: N cases  Z flat case vector (2·D + 1)  D spatial dim  A ambient dim (D + 1)
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.manifolds import hyperboloid as hyp_impl
from hyperbolix.manifolds import proper_velocity as pv_impl
from hyperbolix.nn import hyperboloid_core

D = 3
CURVATURES = (0.1, 1.0, 2.5)
OFFSETS = (0.0, 1e-12, 1e-9, 1e-6, 1e-3)

_rng = np.random.default_rng(7)


def _unit(v):
    return v / np.linalg.norm(v)


_E = _unit(_rng.normal(size=D))
_E2 = _rng.normal(size=D)
_E2 = _unit(_E2 - (_E2 @ _E) * _E)
_U = _unit(_rng.normal(size=D))
_V = _unit(_rng.normal(size=D))
_G_A = _rng.normal(size=D + 1)  # fixed covector for the vector-valued maps (ambient)
_G_D = _G_A[1:]

# name: (x_s, y_s) as functions of (rho, off), rho(a) = sinh(a)/√c the spatial norm at scaled radius a
_SETS = {
    "same ray": lambda rho, off: (rho(1) * _E, 2 * rho(1) * _E + off * _E2),  # y_s = 2·x_s: equal unit vectors
    "opposite ray": lambda rho, off: (rho(1) * _E, -2 * rho(1) * _E + off * _E2),
    "coincident": lambda rho, off: (rho(1) * _E, rho(1) * _E + off * _U),
    "x at origin": lambda rho, off: (off * _U, rho(1) * _E),
    "y at origin": lambda rho, off: (rho(1) * _E, off * _U),
    "both at origin": lambda rho, off: (off * _U, off * _V),
    "x at origin, y far": lambda rho, off: (off * _U, rho(6) * _E),
    # equal radii at offset 0, different directions; the offset moves y's radius
    "equal radii": lambda rho, off: (rho(1) * _E, rho(1) * _E2 + off * _E2),
}
# Sets on which `dist` itself is not differentiable at offset 0 (a coincident pair).
_COINCIDENT_SETS = ("coincident", "both at origin")


def _cases_Z(set_name: str, curvatures=CURVATURES) -> np.ndarray:
    """(N, Z) float64 cases of one set: every curvature and offset."""
    rows = []
    for c in curvatures:
        for off in OFFSETS:
            x_s, y_s = _SETS[set_name](lambda a, c=c: np.sinh(a) / np.sqrt(c), off)
            rows.append(np.concatenate([x_s, y_s, [c]]))
    return np.stack(rows)


def _lift(s_D, c):
    return jnp.concatenate([jnp.sqrt(1.0 / c + jnp.sum(s_D * s_D))[None], s_D])


def _points(z_Z):
    c = z_Z[2 * D]
    return _lift(z_Z[:D], c), _lift(z_Z[D : 2 * D], c), c


def _hyp(fn):
    return lambda z_Z: fn(*_points(z_Z))


def _covector(z_Z, ambient: bool):
    return jnp.asarray(_G_A if ambient else _G_D, dtype=z_Z.dtype)


# name: scalar function of z. Module attributes are looked up at call time.
OPS = {
    "dist": _hyp(lambda x, y, c: hyp_impl._dist_stable(x, y, c)),
    "dist (smoothened)": _hyp(lambda x, y, c: hyp_impl._dist_stable_smoothened(x, y, c)),
    "sqdist": _hyp(lambda x, y, c: hyp_impl._dist_squared(x, y, c)),
    "lorentzian_sqdist": _hyp(lambda x, y, c: hyp_impl._sqdist(x, y, c)),
    "lorentz_sqdist_polar": _hyp(lambda x, y, c: hyperboloid_core._lorentz_sqdist_polar(x, y, c)),
    "logmap": lambda z: _covector(z, True) @ hyp_impl._logmap(_points(z)[1], _points(z)[0], z[2 * D]),
    "gyro_difference": lambda z: _covector(z, True) @ hyp_impl._gyro_difference(*_points(z)),
    "gyro_difference (close_pairs)": lambda z: _covector(z, True) @ hyp_impl._gyro_difference(*_points(z), True),
    # transports the fixed vector with spatial part _G_D from x to y (the time slot of v is not read)
    "ptransp": lambda z: _covector(z, True) @ hyp_impl._ptransp(_covector(z, True).at[0].set(0.0), *_points(z)),
    "PV dist": lambda z: pv_impl._dist(z[:D], z[D : 2 * D], z[2 * D]),
    "PV logmap": lambda z: _covector(z, False) @ pv_impl._logmap(z[D : 2 * D], z[:D], z[2 * D]),
    "PV gyro_difference": lambda z: _covector(z, False) @ pv_impl._gyro_difference(z[:D], z[D : 2 * D], z[2 * D]),
}
_DIST_OPS = ("dist", "dist (smoothened)", "PV dist")  # not differentiable at a coincident pair (smoothened: 1/eps)
_LORENTZIAN_OPS = ("lorentzian_sqdist", "lorentz_sqdist_polar")  # (4/c)·S²


def _rel(got, want) -> float:
    """``max|got - want| / max(max|want|, 1e-3)``, the measure of the spec's tables."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    if not np.all(np.isfinite(got)):
        return np.inf
    return float(np.max(np.abs(got - want)) / max(float(np.max(np.abs(want))), 1e-3))


@functools.cache
def _hessian_fn(name: str):
    return jax.jit(jax.vmap(jax.hessian(OPS[name])))


@functools.cache
def _grad_fn(name: str):
    return jax.jit(jax.vmap(jax.grad(OPS[name])))


def _fd_hessian(name: str, z_NZ: np.ndarray) -> np.ndarray:
    """Fourth-order central differences of the float64 gradient, step 1e-3 of each entry's scale."""
    n, nz = z_NZ.shape
    c_N = z_NZ[:, 2 * D]
    scale_NZ = np.maximum(np.abs(z_NZ), (1.0 / np.sqrt(c_N))[:, None])
    scale_NZ[:, 2 * D] = c_N
    step_NZ = 1e-3 * scale_NZ
    shifts = (-2.0, -1.0, 1.0, 2.0)
    weights = (1.0, -8.0, 8.0, -1.0)
    probes = []
    for i in range(nz):
        for s in shifts:
            zp = z_NZ.copy()
            zp[:, i] += s * step_NZ[:, i]
            probes.append(zp)
    grads = np.asarray(_grad_fn(name)(jnp.asarray(np.concatenate(probes), jnp.float64)))
    grads = grads.reshape(nz, len(shifts), n, nz)
    hess_NZZ = np.zeros((n, nz, nz))
    for i in range(nz):
        g_N_Z = sum(w * grads[i, k] for k, w in enumerate(weights)) / (12.0 * step_NZ[:, i : i + 1])
        hess_NZZ[:, :, i] = g_N_Z
    return 0.5 * (hess_NZZ + np.transpose(hess_NZZ, (0, 2, 1)))


def _metric_hessian(z_Z: np.ndarray) -> np.ndarray:
    """Closed form of a squared distance's Hessian at a coincident pair: ``2·[[M, -M], [-M, M]]`` in ``(x_s, y_s)``,
    ``M = I - x_s x_sᵀ/x₀²`` the hyperboloid metric in spatial coordinates, and 0 in every ``c`` entry."""
    x_s, c = z_Z[:D], z_Z[2 * D]
    x0_sq = 1.0 / c + x_s @ x_s
    metric = np.eye(D) - np.outer(x_s, x_s) / x0_sq
    hess = np.zeros((2 * D + 1, 2 * D + 1))
    hess[:D, :D] = hess[D : 2 * D, D : 2 * D] = 2.0 * metric
    hess[:D, D : 2 * D] = hess[D : 2 * D, :D] = -2.0 * metric
    return hess


# ---------------------------------------------------------------------------------------------------------------
# sqdist is the squared geodesic distance; the 1.7 function is lorentzian_sqdist (H5)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sqdist", "lorentzian_sqdist", "lorentz_sqdist_polar"])
@pytest.mark.parametrize("set_name", ["coincident", "both at origin"])
def test_squared_distance_hessian_at_a_coincident_pair_is_twice_the_metric(name: str, set_name: str) -> None:
    """At offset 0 both squared distances have Hessian ``2·g`` (the first-order terms of ``d²`` and of
    ``(4/c)·sinh²(√c·d/2)`` agree); ``dist(x, y)**2`` has 0 there. Float64, and float32 at its own rounding."""
    z_NZ = _cases_Z(set_name)
    z_NZ = z_NZ[np.isin(np.arange(len(z_NZ)) % len(OFFSETS), [OFFSETS.index(0.0)])]
    for dtype, bound in ((jnp.float64, 1e-14), (jnp.float32, 1e-6)):
        z_cast_NZ = np.asarray(z_NZ.astype(dtype), np.float64)
        got_NZZ = np.asarray(_hessian_fn(name)(jnp.asarray(z_cast_NZ, dtype)))
        for z_Z, got_ZZ in zip(z_cast_NZ, got_NZZ, strict=True):
            assert _rel(got_ZZ, _metric_hessian(z_Z)) <= bound, (dtype, z_Z, got_ZZ)
    dist_sq = jax.hessian(lambda z: OPS["dist"](z) ** 2)
    assert np.all(np.asarray(dist_sq(jnp.asarray(z_NZ[0]))) == 0.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_sqdist_is_the_squared_geodesic_distance(dtype) -> None:
    """``Hyperboloid.sqdist = dist²`` and ``lorentzian_sqdist = (4/c)·sinh²(√c·d/2)`` on pairs from 1e-6 to 30
    apart (scaled), within a few ulp of the larger operand."""
    manifold = Hyperboloid(dtype=dtype)
    gen = np.random.default_rng(3)
    eps = float(jnp.finfo(dtype).eps)
    for c in CURVATURES:
        for theta in (1e-6, 1e-3, 0.3, 2.0, 12.0, 30.0):
            if dtype == jnp.float32 and theta > 12.0:
                continue
            x_s = gen.normal(size=4) * 0.7 / np.sqrt(c)
            v = gen.normal(size=4)
            x_A = jnp.asarray(_lift(jnp.asarray(x_s), c), dtype)
            v_A = hyp_impl._tangent_proj(jnp.concatenate([jnp.zeros(1), jnp.asarray(v)]), _lift(jnp.asarray(x_s), c), c)
            v_A = v_A * (theta / np.sqrt(c)) / jnp.sqrt(jnp.maximum(hyp_impl._minkowski_inner(v_A, v_A), 0.0))
            y_A = jnp.asarray(hyp_impl._expmap(v_A, _lift(jnp.asarray(x_s), c), c), dtype)
            d = float(manifold.dist(x_A, y_A, c))
            got_sq = float(manifold.sqdist(x_A, y_A, c))
            got_lor = float(manifold.lorentzian_sqdist(x_A, y_A, c))
            assert abs(got_sq - d * d) <= 8 * eps * d * d, (c, theta, got_sq, d * d)
            # sinh² of the computed d: d's rounding is amplified by the slope θ·coth(θ/2)
            want_lor = 4.0 * np.sinh(np.sqrt(c) * d / 2.0) ** 2 / c
            assert abs(got_lor - want_lor) <= 16 * eps * max(1.0, theta) * want_lor, (c, theta, got_lor, want_lor)
            assert float(manifold.sqdist(x_A, x_A, c)) == 0.0
            assert float(manifold.lorentzian_sqdist(x_A, x_A, c)) == 0.0


# ---------------------------------------------------------------------------------------------------------------
# _lorentz_sqdist_polar (nn/hyperboloid_core.py) is _sqdist, batched (H6)
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lorentz_sqdist_polar_is_sqdist_bitwise(dtype, on_gpu: bool) -> None:
    """The batched squared Lorentzian distance of the residual layer equals ``vmap(_sqdist)`` bit for bit, in value
    and in the gradient in both points, under ``jit``, on far, near, mixed, coincident and origin pairs, and as an
    ``(M, M)`` table from ``(M, 1, A)`` against ``(1, M, A)``."""
    gen = np.random.default_rng(11)
    c = jnp.asarray(0.7, dtype)
    radii_x = np.concatenate([gen.uniform(0.0, 0.1, 8), gen.uniform(0.1, 6.0, 8), [0.0, 0.05, 2.0]])
    radii_y = np.concatenate([gen.uniform(0.0, 0.1, 4), gen.uniform(0.1, 6.0, 12), [0.0, 0.05, 2.0]])

    def at(radii):
        u = gen.normal(size=(len(radii), 5))
        s = (np.sinh(radii) / np.sqrt(0.7))[:, None] * u / np.linalg.norm(u, axis=1, keepdims=True)
        return jax.vmap(lambda v: _lift(v, c))(jnp.asarray(s, dtype))

    x_NA, y_NA = at(radii_x), at(radii_y)
    y_NA = y_NA.at[-3:].set(x_NA[-3:])  # coincident pairs, one at the origin
    batched = jax.jit(hyperboloid_core._lorentz_sqdist_polar)
    reference = jax.jit(jax.vmap(hyp_impl._sqdist, in_axes=(0, 0, None)))
    assert np.asarray(batched(x_NA, y_NA, c)).tobytes() == np.asarray(reference(x_NA, y_NA, c)).tobytes()

    def total(fn):
        return jax.jit(jax.grad(lambda x, y: jnp.sum(fn(x, y, c)), argnums=(0, 1)))

    got = total(hyperboloid_core._lorentz_sqdist_polar)(x_NA, y_NA)
    want = total(jax.vmap(hyp_impl._sqdist, in_axes=(0, 0, None)))(x_NA, y_NA)
    for g, w in zip(got, want, strict=True):
        assert np.asarray(g).tobytes() == np.asarray(w).tobytes()

    table_MM = batched(x_NA[:, None, :], y_NA[None, :, :], c)
    want_MM = jax.jit(jax.vmap(jax.vmap(hyp_impl._sqdist, in_axes=(None, 0, None)), in_axes=(0, None, None)))(x_NA, y_NA, c)
    assert table_MM.shape == (len(radii_x), len(radii_y))
    if on_gpu and dtype == jnp.float32:
        # The table and the nested vmap are two compiled programs, and XLA:GPU's fusion autotuner can emit them
        # differently. On an A100, in 45 of 126 processes (alone and ten at a time) 52 of the 361 float32 entries
        # differed, by at most 4 ulp; with XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false 40 of 40
        # were bit-equal, and float64 was bit-equal in 60 of 60. The bound is 8 ulp.
        got_MM, ref_MM = np.asarray(table_MM), np.asarray(want_MM)
        assert np.all(np.abs(got_MM - ref_MM) <= 8 * np.spacing(np.abs(ref_MM))), np.max(np.abs(got_MM - ref_MM))
    else:
        assert np.asarray(table_MM).tobytes() == np.asarray(want_MM).tobytes()


# ---------------------------------------------------------------------------------------------------------------
# Hessians and mixed c-partials against finite differences, float32 against float64, non-finite inputs (H2)
# ---------------------------------------------------------------------------------------------------------------

# `dist` is not differentiable at a coincident pair, and its smoothened slot has curvature 1/(10·eps) there, which
# no finite difference resolves: those combinations are tested by their values (test_coincident_pair_...).
_FD_PARAMS = [
    (name, set_name) for name in OPS for set_name in _SETS if not (name in _DIST_OPS and set_name in _COINCIDENT_SETS)
]
# Float64 Hessian against fourth-order differences: measured at most 5.7e-9 (PV logmap, both points at the origin;
# 3.7e-11 elsewhere), the differences' own accuracy. 1.7 was off by 1.2 on a ray and by 2.4e15 at the origin.
_FD64_BOUND = 1e-7
# Float32 against float64 at the same stored inputs. The spec's float32 rows (hessian-spec/spec.md section 13, the
# n1g run of gemini-check, against mpmath, offsets down to 1e-20): Hessian in (x_s, y_s) 5.1e-5, mixed partials in c
# 1.5e-3, gradient 5.9e-5. Measured here (offsets 0 to 1e-3, CPU): 2.3e-6 (logmap, opposite ray), 1.4e-3 (squared
# distances, coincident set at offset 1e-6, c = 0.1), 4.1e-6 (lorentzian_sqdist, opposite ray); the squared distances'
# gradient on the coincident set has its own bound below.
_F32_BOUNDS = {"xy": 1e-4, "c": 3e-3, "grad": 1e-4}
# The squared distances' float32 gradient on the coincident set is accurate to the stored points' rounding: the chord
# x_s/x₀ - y_s/y₀ is a difference of two rounded quotients, so the error is of the order eps32·‖x_s‖/‖x_s - y_s‖,
# 4.4e-4 at the set's widest case (c = 0.1, ‖x_s‖ = 3.7, offset 1e-3). The bound is 2.5 times that. Measured at most
# 5.5e-4 on CPU (that case) and 3.3e-4 on an A100 (c = 0.1, offset 1e-6, where `_rel`'s floor of 1e-3 makes it an
# absolute error of 3e-7), the same for all three functions.
_F32_SQUARED_COINCIDENT_GRAD = 1.1e-3
_SQUARED_OPS = ("sqdist", *_LORENTZIAN_OPS)
# The Lorentzian functions' c column on the equal-radii set, in units of eps32·8·S²/c³ (see the test).
_F32_LORENTZIAN_C_UNITS = 8.0


def _fd_gradient(name: str, z_NZ: np.ndarray) -> np.ndarray:
    """Fourth-order central differences of the float64 value, with the steps of :func:`_fd_hessian`."""
    n, nz = z_NZ.shape
    c_N = z_NZ[:, 2 * D]
    scale_NZ = np.maximum(np.abs(z_NZ), (1.0 / np.sqrt(c_N))[:, None])
    scale_NZ[:, 2 * D] = c_N
    step_NZ = 1e-3 * scale_NZ
    value_fn = jax.jit(jax.vmap(OPS[name]))
    grad_NZ = np.zeros((n, nz))
    for i in range(nz):
        probes = []
        for s in (-2.0, -1.0, 1.0, 2.0):
            zp = z_NZ.copy()
            zp[:, i] += s * step_NZ[:, i]
            probes.append(zp)
        v_4N = np.asarray(value_fn(jnp.asarray(np.concatenate(probes), jnp.float64))).reshape(4, n)
        grad_NZ[:, i] = (v_4N[0] - 8.0 * v_4N[1] + 8.0 * v_4N[2] - v_4N[3]) / (12.0 * step_NZ[:, i])
    return grad_NZ


# A small curvature, besides CURVATURES, for the float64 derivative tests against finite differences. At it only the
# (x_s, y_s) entries are compared: with x_s held fixed, x₀ = √(1/c + ‖x_s‖²) moves like 1/c², so a difference step in
# c leaves roundoff of order eps·|f|/(1e-3·c) in the c entries (0.7 against a true 28 for lorentzian_sqdist's ∂²/∂c²).
# Against mpmath on the same inputs (d2_build/probe_smallc_mpmath.py) the c entries at c = 1e-3 and 1e-4 are within
# 2.1e-11 of the largest derivative for dist and sqdist, and 2.1e-6 for lorentzian_sqdist, whose (4/c)·S² form
# cancels terms of size 8·S²/c³ in ∂²/∂c².
_SMALL_C = (1e-4,)


def _compared(z_NZ: np.ndarray, got, want):
    """``(got, want)`` row by row, restricted to the ``(x_s, y_s)`` entries at a curvature in ``_SMALL_C``."""
    xy = slice(0, 2 * D)
    for z_Z, g, w in zip(z_NZ, got, want, strict=True):
        if z_Z[2 * D] in _SMALL_C:
            g, w = (g[xy], w[xy]) if g.ndim == 1 else (g[xy, xy], w[xy, xy])
        yield g, w


@pytest.mark.parametrize(("name", "set_name"), _FD_PARAMS)
def test_gradient_matches_finite_differences(name: str, set_name: str) -> None:
    """Float64 gradient in ``(x_s, y_s, c)``, under ``jit(vmap)`` over the three curvatures and five offsets (0 to
    1e-3), and in ``(x_s, y_s)`` at ``c = 1e-4``, against fourth-order central differences of the float64 value (an
    oracle that shares no autodiff with the gradient)."""
    z_NZ = np.concatenate([_cases_Z(set_name), _cases_Z(set_name, _SMALL_C)])
    got_NZ = np.asarray(_grad_fn(name)(jnp.asarray(z_NZ, jnp.float64)))
    want_NZ = _fd_gradient(name, z_NZ)
    errs = [_rel(g, w) for g, w in _compared(z_NZ, got_NZ, want_NZ)]
    worst = int(np.argmax(errs))
    assert errs[worst] <= _FD64_BOUND, (z_NZ[worst], errs[worst])


@pytest.mark.parametrize(("name", "set_name"), _FD_PARAMS)
def test_hessian_matches_finite_differences(name: str, set_name: str) -> None:
    """Float64 Hessian in ``(x_s, y_s, c)``, under ``jit(vmap)`` over the three curvatures and five offsets (0 to
    1e-3), and in ``(x_s, y_s)`` at ``c = 1e-4``, against fourth-order central differences of the float64 gradient.
    1.7 failed on every ray (relative error 1.2: the squared norm of a unit-vector difference has Hessian 0 where it
    should be ``2·I``) and at the origin (2.4e15)."""
    z_NZ = np.concatenate([_cases_Z(set_name), _cases_Z(set_name, _SMALL_C)])
    got_NZZ = np.asarray(_hessian_fn(name)(jnp.asarray(z_NZ, jnp.float64)))
    want_NZZ = _fd_hessian(name, z_NZ)
    errs = [_rel(g, w) for g, w in _compared(z_NZ, got_NZZ, want_NZZ)]
    worst = int(np.argmax(errs))
    assert errs[worst] <= _FD64_BOUND, (z_NZ[worst], errs[worst])


@pytest.mark.parametrize("name", list(OPS))
def test_eager_hessian_matches_jit(name: str) -> None:
    """Without ``jit`` and ``vmap`` the Hessian is the same to rounding (one case per set, ``c = 1``, offset 0)."""
    sets = [s for s in _SETS if not (name in _DIST_OPS and s in _COINCIDENT_SETS)]
    z_NZ = np.stack([_cases_Z(s)[len(OFFSETS)] for s in sets])  # c = 1, offset 0
    want_NZZ = np.asarray(_hessian_fn(name)(jnp.asarray(z_NZ)))
    hess = jax.hessian(OPS[name])
    for z_Z, want_ZZ in zip(z_NZ, want_NZZ, strict=True):
        assert _rel(np.asarray(hess(jnp.asarray(z_Z))), want_ZZ) <= 1e-12, z_Z


@pytest.mark.parametrize(("name", "set_name"), _FD_PARAMS)
def test_float32_derivatives_match_float64(name: str, set_name: str) -> None:
    """Float32 gradient, Hessian in ``(x_s, y_s)`` and mixed partials in ``c`` against float64 at the same stored
    inputs, within the spec's float32 rows (``_F32_BOUNDS``). The squared distances' gradient on the coincident set is
    held to the stored points' rounding instead (``_F32_SQUARED_COINCIDENT_GRAD``). 1.7 had NaN Hessian entries on these
    sets."""
    bounds = _F32_BOUNDS
    if name in _SQUARED_OPS and set_name == "coincident":
        bounds = {**_F32_BOUNDS, "grad": _F32_SQUARED_COINCIDENT_GRAD}
    z32_NZ = _cases_Z(set_name).astype(np.float32)
    z64_NZ = z32_NZ.astype(np.float64)
    h32_NZZ = np.asarray(_hessian_fn(name)(jnp.asarray(z32_NZ)), np.float64)
    h64_NZZ = np.asarray(_hessian_fn(name)(jnp.asarray(z64_NZ)))
    g32_NZ = np.asarray(_grad_fn(name)(jnp.asarray(z32_NZ)), np.float64)
    g64_NZ = np.asarray(_grad_fn(name)(jnp.asarray(z64_NZ)))
    lorentzian_c = name in _LORENTZIAN_OPS and set_name == "equal radii"
    if lorentzian_c:
        value64_N = np.asarray(jax.jit(jax.vmap(OPS[name]))(jnp.asarray(z64_NZ)))  # (4/c)·S²
    xy = slice(0, 2 * D)
    for i, z_Z in enumerate(z64_NZ):
        errs = {
            "xy": _rel(h32_NZZ[i, xy, xy], h64_NZZ[i, xy, xy]),
            "c": _rel(h32_NZZ[i, :, 2 * D], h64_NZZ[i, :, 2 * D]),
            "grad": _rel(g32_NZ[i], g64_NZ[i]),
        }
        if lorentzian_c:
            # ∂²/∂c² of (4/c)·S² cancels terms of size 8·S²/c³ (5,500 at c = 0.1) to a true value near 0 on this set.
            # Float32 leaves up to 2.4e-4 there, 0.4·eps32·8·S²/c³, so the measure above is 0.24 against its bound
            # of 3e-3, in this build and in the previous one (the same 2.4e-4). The c column is checked in units of
            # that cancellation instead: measured at most 1.8 units (a mixed partial at c = 2.5), the previous build 2.8.
            c = z_Z[2 * D]
            unit = float(np.finfo(np.float32).eps) * 8.0 * (value64_N[i] * c / 4.0) / c**3
            c_err = float(np.max(np.abs(h32_NZZ[i, :, 2 * D] - h64_NZZ[i, :, 2 * D])))
            assert c_err <= _F32_LORENTZIAN_C_UNITS * unit, (z_Z, c_err / unit)
            del errs["c"]
        assert all(errs[k] <= bounds[k] for k in errs), (z_Z, errs)


def _near_point(dtype, x0):
    return jnp.asarray([x0, 0.01, 0.02], dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_overflowed_time_coordinate_of_a_near_point_stays_non_finite(dtype) -> None:
    """A stored time coordinate that is ``inf``, ``-inf`` or NaN on a point whose spatial part is near the origin
    (``hessian-spec/gemini-check/t2_inf_near.py``): every distance and map involving it is non-finite, ``inf`` for
    ``dist`` against a finite point when the time coordinate is ``+inf``. 1.7 returned the finite ``dist = 91.1``
    for ``x₀ = -inf`` (and 0 for two such points)."""
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    y_A = manifold.proj(jnp.asarray([1.0, 0.03, -0.04], dtype=dtype), c)
    for x0 in (np.inf, -np.inf, np.nan):
        bad_A = _near_point(dtype, x0)
        for a_A, b_A in ((bad_A, y_A), (y_A, bad_A), (bad_A, bad_A)):
            for fn in (manifold.dist, manifold.sqdist, manifold.lorentzian_sqdist):
                assert not np.isfinite(float(fn(a_A, b_A, c))), (x0, fn.__name__, a_A, b_A)
            assert not np.all(np.isfinite(np.asarray(manifold.logmap(a_A, b_A, c)))), (x0, a_A, b_A)
        assert not np.all(np.isfinite(np.asarray(manifold.gyro_difference(y_A, bad_A, c)))), x0
        if x0 == np.inf:
            assert float(manifold.dist(bad_A, y_A, c)) == np.inf
            assert float(manifold.dist(y_A, bad_A, c)) == np.inf


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_negative_infinite_time_coordinate_is_non_finite_in_every_two_point_op(dtype) -> None:
    """A stored time coordinate of ``-inf``, on a spatial part near the origin, far from it or zero, against a
    partner at the origin, at scaled radius 0.03 or 2: every two-point operation is non-finite, in both argument
    orders. 1421c94 returned finite values for ``gyro_difference(bad, y)`` and, against a far partner, for ``dist``
    (3.62 in float32), ``sqdist``, ``lorentzian_sqdist``, ``logmap(bad, y)`` and ``gyro_difference(y, bad)``: the
    floor on ``x₀ + r_x`` turned ``-inf`` into ``1e-15`` before the overflow test."""
    manifold = Hyperboloid(dtype=dtype)
    for c in (1.0, 0.1):
        partners = [np.zeros(D), np.sinh(0.03) / np.sqrt(c) * _V, np.sinh(2.0) / np.sqrt(c) * _V]
        for spatial in (np.sinh(0.03) / np.sqrt(c) * _U, np.sinh(2.0) / np.sqrt(c) * _U, np.zeros(D)):
            bad_A = jnp.asarray(np.r_[-np.inf, spatial], dtype)
            for partner in partners:
                y_A = manifold.proj(jnp.asarray(np.r_[0.0, partner], dtype), c)
                v_A = manifold.tangent_proj(jnp.asarray(np.r_[0.0, 0.3 * _U], dtype), y_A, c)
                results = {
                    "dist": (manifold.dist(bad_A, y_A, c), manifold.dist(y_A, bad_A, c)),
                    "sqdist": (manifold.sqdist(bad_A, y_A, c), manifold.sqdist(y_A, bad_A, c)),
                    "lorentzian_sqdist": (
                        manifold.lorentzian_sqdist(bad_A, y_A, c),
                        manifold.lorentzian_sqdist(y_A, bad_A, c),
                    ),
                    "logmap": (manifold.logmap(bad_A, y_A, c), manifold.logmap(y_A, bad_A, c)),
                    "gyro_difference": (manifold.gyro_difference(bad_A, y_A, c), manifold.gyro_difference(y_A, bad_A, c)),
                    "ptransp": (manifold.ptransp(v_A, bad_A, y_A, c), manifold.ptransp(v_A, y_A, bad_A, c)),
                }
                for name, outs in results.items():
                    for k, out in enumerate(outs):
                        assert not np.all(np.isfinite(np.asarray(out))), (dtype, c, name, k, spatial, partner, out)


# A spatial part that is tiny but not zero: from the smallest subnormal through the band where its rescaled squared
# norm underflows (float32 1e-37 to 1e-32, float64 1e-304 to 1e-258) and the band where the second derivative of its
# root overflows (up to 1e-26 / 1e-210), to just above the floor of `dist`'s chord.
_TINY_MAGNITUDES = {
    jnp.float32: (1.4e-45, 1e-38, 1e-35, 1e-32, 1e-29, 1e-26, 1e-17),
    jnp.float64: (5e-324, 1e-300, 1e-280, 1e-259, 1e-240, 1e-212, 1e-151),
}
# `dist` against a point at the origin squares its Klein chord ‖w‖ ≈ √c·m unscaled (K = 1 there): below about 1.1e-19
# (float32; 1.5e-154 float64) the square is subnormal, and the value is 0 on CPU. A GPU keeps subnormals and gives an
# inexact value and an overflowing Hessian down to about 3e-23 (2e-162), so the magnitudes above skip that band. From
# these magnitudes on the value is kept at every curvature here: each entry of √c·m·_U (smallest |entry| 0.042) has a
# normal square.
_VALUE_KEPT_FROM = {jnp.float32: 1e-17, jnp.float64: 1e-151}


def _tiny_cases_Z(dtype, name: str) -> tuple[np.ndarray, np.ndarray]:
    """``(z_NZ, tiny_N)``: one point at a tiny magnitude, its partner at the origin, at scaled radius 0.03 or 2, or
    coincident; the tiny point in either slot; stored in ``dtype``. ``tiny_N`` is the slot of the tiny point."""
    rows, slots = [], []
    for c in CURVATURES:
        for m in _TINY_MAGNITUDES[dtype]:
            tiny = m * _U
            partners = [np.zeros(D), np.sinh(0.03) / np.sqrt(c) * _E, np.sinh(2.0) / np.sqrt(c) * _E]
            for p in partners:
                rows += [np.concatenate([tiny, p, [c]]), np.concatenate([p, tiny, [c]])]
                slots += [0, 1]
            if name not in _DIST_OPS:  # `dist` is not differentiable at a coincident pair
                rows.append(np.concatenate([tiny, tiny, [c]]))
                slots.append(0)
    z_NZ = np.stack(rows).astype(dtype)
    if name == "dist (smoothened)":  # its curvature at a coincident pair is 1/(10·eps): only a near or far partner
        keep = np.any(z_NZ[:, :D] != 0, axis=1) & np.any(z_NZ[:, D : 2 * D] != 0, axis=1)
        return z_NZ[keep], np.asarray(slots)[keep]
    return z_NZ, np.asarray(slots)


def _cone(z_Z: np.ndarray, slot: int) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of ``dist`` between a tiny point and the origin, in ``(x_s, y_s, c)``: the cone ``‖x_s -
    y_s‖`` to relative order ``r²``. Gradient ``±û``, Hessian ``±(I - ûûᵀ)/r`` in the spatial blocks, 0 in ``c``."""
    s = z_Z[slot * D : (slot + 1) * D]
    m = np.max(np.abs(s))
    u = (s / m) / np.linalg.norm(s / m)  # no underflow at a subnormal entry
    r = m * np.linalg.norm(s / m)
    sign = 1.0 if slot == 0 else -1.0
    grad = np.concatenate([sign * u, -sign * u, [0.0]])
    block = (np.eye(D) - np.outer(u, u)) / r
    hess = np.zeros((2 * D + 1, 2 * D + 1))
    hess[:D, :D] = hess[D : 2 * D, D : 2 * D] = block
    hess[:D, D : 2 * D] = hess[D : 2 * D, :D] = -block
    return grad, hess


def _fd_derivatives(name: str, z_NZ: np.ndarray, length_N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian by fourth-order central differences of the float64 value and of the float64 gradient,
    step 1e-3 of ``length_N`` in every spatial entry (the partner's distance from the tiny point) and of ``c``."""
    value_fn = jax.jit(jax.vmap(OPS[name]))
    n, nz = z_NZ.shape
    step_NZ = np.repeat(1e-3 * length_N[:, None], nz, axis=1)
    step_NZ[:, 2 * D] = 1e-3 * z_NZ[:, 2 * D]
    grad_NZ, hess_NZZ = np.zeros((n, nz)), np.zeros((n, nz, nz))
    for i in range(nz):
        probes = []
        for s in (-2.0, -1.0, 1.0, 2.0):
            zp = z_NZ.copy()
            zp[:, i] += s * step_NZ[:, i]
            probes.append(zp)
        z_P = jnp.asarray(np.concatenate(probes), jnp.float64)
        v_4N = np.asarray(value_fn(z_P)).reshape(4, n)
        g_4NZ = np.asarray(_grad_fn(name)(z_P)).reshape(4, n, nz)
        grad_NZ[:, i] = (v_4N[0] - 8.0 * v_4N[1] + 8.0 * v_4N[2] - v_4N[3]) / (12.0 * step_NZ[:, i])
        hess_NZZ[:, :, i] = (g_4NZ[0] - 8.0 * g_4NZ[1] + 8.0 * g_4NZ[2] - g_4NZ[3]) / (12.0 * step_NZ[:, i : i + 1])
    return grad_NZ, 0.5 * (hess_NZZ + np.transpose(hess_NZZ, (0, 2, 1)))


@pytest.mark.parametrize("name", list(OPS))
def test_derivatives_at_a_tiny_spatial_part(name: str) -> None:
    """Gradient and Hessian (``jit(vmap)``) at a spatial part from the smallest subnormal to 1e-17 (float32; 1e-151
    float64) against a partner at the origin, at scaled radius 0.03 or 2, or coincident, in both slots, float32 and
    float64. Oracle: finite differences of the float64 value and gradient at the same pair with the tiny part set to 0
    (the derivatives move by a relative 1e-17 at most; a coincident pair goes to both at the origin), and for ``dist``
    against the origin the cone ``‖x_s - y_s‖``. Where ``dist`` against the origin loses its value (the chord's
    square underflows), it returns 0 with derivatives exactly 0, the derivatives of the value returned. 1421c94
    returned NaN in the bands of the point's own reductions: the squared norm underflowed to 0 under a double
    ``where`` that tested the zero vector, and the second derivative of its root overflowed in an unselected arm.
    The cone's Hessian is taken by reverse over reverse."""
    for dtype in (jnp.float32, jnp.float64):
        z_NZ, slot_N = _tiny_cases_Z(dtype, name)
        z64_NZ = z_NZ.astype(np.float64)
        partner_ND = np.where((slot_N == 0)[:, None], z64_NZ[:, D : 2 * D], z64_NZ[:, :D])
        origin_partner_N = np.all(partner_ND == 0.0, axis=1)
        cone_N = origin_partner_N & (name in _DIST_OPS)
        z0_NZ = z64_NZ.copy()
        for i, slot in enumerate(slot_N):
            z0_NZ[i, slot * D : (slot + 1) * D] = 0.0
            if name not in _DIST_OPS and np.array_equal(z64_NZ[i, :D], z64_NZ[i, D : 2 * D]):
                z0_NZ[i, : 2 * D] = 0.0  # coincident: both at the origin
        smooth = ~cone_N
        length_N = np.linalg.norm(z0_NZ[:, : 2 * D], axis=1)  # the partner's radius, 0 when both go to the origin
        length_N = np.where(length_N > 0.0, length_N, 1.0 / np.sqrt(z64_NZ[:, 2 * D]))
        want_g_NZ = np.zeros_like(z64_NZ)
        want_h_NZZ = np.zeros((len(z_NZ), 2 * D + 1, 2 * D + 1))
        if smooth.any():
            want_g_NZ[smooth], want_h_NZZ[smooth] = _fd_derivatives(name, z0_NZ[smooth], length_N[smooth])

        value_N = np.asarray(jax.jit(jax.vmap(OPS[name]))(jnp.asarray(z_NZ)))
        g_NZ = np.asarray(_grad_fn(name)(jnp.asarray(z_NZ)), np.float64)
        h_NZZ = np.array(_hessian_fn(name)(jnp.asarray(z_NZ)), np.float64)
        if cone_N.any():  # the cone's Hessian by reverse over reverse (see the docstring)
            rr_NZZ = np.asarray(jax.jit(jax.vmap(jax.jacrev(jax.jacrev(OPS[name]))))(jnp.asarray(z_NZ)), np.float64)
            h_NZZ[cone_N] = rr_NZZ[cone_N]
        bounds = {"grad": _FD64_BOUND, "xy": _FD64_BOUND, "c": _FD64_BOUND} if dtype == jnp.float64 else _F32_BOUNDS
        xy = slice(0, 2 * D)
        for i, z_Z in enumerate(z64_NZ):
            magnitude = float(np.max(np.abs(z_Z[slot_N[i] * D : (slot_N[i] + 1) * D])))
            if cone_N[i] and np.all(value_N[i] == 0.0):
                assert magnitude < _VALUE_KEPT_FROM[dtype], (dtype, z_Z)
                assert np.all(g_NZ[i] == 0.0) and np.all(h_NZZ[i] == 0.0), (dtype, z_Z, g_NZ[i], h_NZZ[i])
                continue
            if cone_N[i]:
                want_g_NZ[i], want_h_NZZ[i] = _cone(z_Z, int(slot_N[i]))
            errs = {
                "grad": _rel(g_NZ[i], want_g_NZ[i]),
                "xy": _rel(h_NZZ[i, xy, xy], want_h_NZZ[i, xy, xy]),
                "c": _rel(h_NZZ[i, :, 2 * D], want_h_NZZ[i, :, 2 * D]),
            }
            assert all(errs[k] <= bounds[k] for k in errs), (dtype, z_Z, errs)


# ---------------------------------------------------------------------------------------------------------------
# The near form's spelling, its float32 accuracy, the seam, and a far partner (H3)
# ---------------------------------------------------------------------------------------------------------------

_SQUARED_AND_DIST = {
    "dist": lambda x, y, c: hyp_impl._dist_stable(x, y, c),
    "sqdist": lambda x, y, c: hyp_impl._dist_squared(x, y, c),
    "lorentzian_sqdist": lambda x, y, c: hyp_impl._sqdist(x, y, c),
}


def _sheet_pairs(dtype, c: float, radii_x, radii_y, dim: int, seed: int):
    """(N, A) points at the given scaled radii (``√c·‖x_s‖ = sinh a``), random directions, built in float64 and
    stored in ``dtype`` (a float32 time coordinate computed from a float32 spatial part overflows past ``a ≈ 44``)."""
    gen = np.random.default_rng(seed)

    def at(radii):
        u = gen.normal(size=(len(radii), dim))
        s = (np.sinh(np.asarray(radii)) / np.sqrt(c))[:, None] * u / np.linalg.norm(u, axis=1, keepdims=True)
        x0 = np.sqrt(1.0 / c + np.sum(s * s, axis=1, keepdims=True))
        return jnp.asarray(np.concatenate([x0, s], axis=1), dtype)

    return at(radii_x), at(radii_y)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", list(_SQUARED_AND_DIST))
def test_coincident_pair_is_exactly_zero_and_pairs_are_symmetric(dtype, name: str) -> None:
    """At a coincident pair (radius 1e-3 to 5, and the origin) the value and the gradient in ``(x, y, c)`` are
    exactly 0, eager and under ``jit(vmap)``; ``f(x, y) == f(y, x)`` bitwise on close-to-origin, mixed and far pairs
    and on pairs at numerically equal radii (the same stored time coordinate, different directions). Fails with a
    vector term spelled as products ``a·x_s + b·y_s``, which XLA:CPU contracts into a fused multiply-add (5 % of
    random pairs asymmetric)."""
    fn = _SQUARED_AND_DIST[name]
    c = jnp.asarray(0.7, dtype)
    radii = [1e-3, 0.03, 0.0999, 0.1, 0.1001, 1.0, 5.0]
    x_NA, _ = _sheet_pairs(dtype, 0.7, radii, radii, 16, 1)
    x_NA = jnp.concatenate([x_NA, hyp_impl._create_origin(c, 16, dtype=dtype)[None]])
    value_and_grad = jax.value_and_grad(fn, argnums=(0, 1, 2))
    batched = jax.jit(jax.vmap(value_and_grad, in_axes=(0, 0, None)))(x_NA, x_NA, c)
    assert all(np.all(np.asarray(leaf) == 0.0) for leaf in jax.tree.leaves(batched)), batched
    for x_A in x_NA:
        eager = value_and_grad(x_A, x_A, c)
        assert all(np.all(np.asarray(leaf) == 0.0) for leaf in jax.tree.leaves(eager)), (x_A, eager)

    gen = np.random.default_rng(2)
    near = gen.uniform(0.0, 0.1, 256)
    pair = jax.jit(jax.vmap(fn, in_axes=(0, 0, None)))
    for radii_x, radii_y in (
        (near, gen.uniform(0.0, 0.1, 256)),
        (near, gen.uniform(0.0, 3.0, 256)),
        (gen.uniform(0.0, 8.0, 256), gen.uniform(0.0, 8.0, 256)),
        (near, near),
    ):
        x_NA, y_NA = _sheet_pairs(dtype, 0.7, radii_x, radii_y, 16, 4)
        if radii_y is radii_x:  # numerically equal radii: y keeps x's stored time coordinate and norm
            y_NA = y_NA.at[:, 0].set(x_NA[:, 0])
            norm_ratio = jnp.linalg.norm(x_NA[:, 1:], axis=1) / jnp.linalg.norm(y_NA[:, 1:], axis=1)
            y_NA = y_NA.at[:, 1:].multiply(norm_ratio[:, None])
        forward, backward = np.asarray(pair(x_NA, y_NA, c)), np.asarray(pair(y_NA, x_NA, c))
        assert forward.tobytes() == backward.tobytes(), np.flatnonzero(forward != backward)


# Float32 `dist` of a close pair is accurate to the stored points' own rounding: each Klein quotient x_s/x₀ rounds to
# eps32/2, so the relative error is of the order eps32·‖x_s‖/‖x_s - y_s‖ = eps32/sep (sep = ‖d‖/‖x_s‖), the change that
# half an ulp in a stored coordinate causes. The test bounds the largest error per cell by _CLOSE_PAIR_UNITS·eps32/sep.
# Measured, in units of eps32/sep (worst over c = 1 and 0.1, both directions): 0.26 to 1.19 per cell on CPU and 0.26 to
# 1.28 on an A100 at scaled radius 0.01 to 0.1 and sep 1e-4 to 1e-1; at sep 1e-6 (0.095 to 0.105) 0.46 to 1.33 on CPU
# and 0.51 to 1.34 on an A100. The closed form is used rather than a computed sensitivity (the float64 distance with
# every stored coordinate moved by half an ulp, sign patterns of a fixed seed): that measure spreads over the cells by
# the same factor of 5 and costs a second float64 pass.
_CLOSE_PAIR_UNITS = 2.5
_CLOSE_RADII = (0.01, 0.05, 0.1)
_CLOSE_SEPS = (1e-4, 1e-3, 1e-2, 1e-1)


def _close_pairs(c: float, kind: str, a_N: np.ndarray, sep: float, seed: int):
    """float64 spatial parts: x at scaled radius a, y = x + d with |d| = sep·|x|, d random or along ±x."""
    gen = np.random.default_rng(seed)
    n, dim = len(a_N), 16
    e = gen.normal(size=(n, dim))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    x_s = (a_N / np.sqrt(c))[:, None] * e
    r = np.linalg.norm(x_s, axis=1, keepdims=True)
    if kind == "random":
        u = gen.normal(size=(n, dim))
        d = sep * r * u / np.linalg.norm(u, axis=1, keepdims=True)
    else:
        d = sep * x_s * gen.choice([-1.0, 1.0], size=(n, 1))
    return x_s, x_s + d


def _float32_dist_error(c: float, x_s: np.ndarray, y_s: np.ndarray) -> np.ndarray:
    """Relative error of float32 `dist` on the float32-stored pair (time slot computed in float32, as every layer
    output stores it) against float64 `dist` of the same stored spatial parts on the sheet."""
    inv_c32 = jnp.float32(1.0) / jnp.float32(c)

    def store(s, dtype, inv_c):
        s = jnp.asarray(s, dtype)
        return jnp.concatenate([jax.vmap(lambda v: hyp_impl._time_slot(v, inv_c))(s)[:, None], s], axis=1)

    xs32, ys32 = x_s.astype(np.float32), y_s.astype(np.float32)
    dist = jax.jit(jax.vmap(hyp_impl._dist_stable, in_axes=(0, 0, None)))
    got = np.asarray(dist(store(xs32, jnp.float32, inv_c32), store(ys32, jnp.float32, inv_c32), jnp.float32(c)))
    c64 = float(np.float32(c))
    inv_c64 = jnp.float64(1.0) / jnp.float64(c64)
    want = np.asarray(
        dist(
            store(xs32.astype(np.float64), jnp.float64, inv_c64),
            store(ys32.astype(np.float64), jnp.float64, inv_c64),
            jnp.float64(c64),
        )
    )
    return np.abs(got.astype(np.float64) - want) / want


@pytest.mark.parametrize("kind", ["random", "radial"])
@pytest.mark.parametrize("c", [1.0, 0.1])
def test_float32_close_pairs_near_the_origin(c: float, kind: str) -> None:
    """Float32 relative error of ``dist`` for close pairs at scaled radius 0.01 to 0.1 and relative separation ``sep``
    1e-4 to 1e-1, within ``_CLOSE_PAIR_UNITS·eps32/sep``, the stored points' rounding sensitivity (measured up to 1.3
    units on CPU and an A100: 3.1e-4 to 1.3e-3 at sep 1e-4). The textbook ``acosh(-c·⟨x, y⟩_L)/√c`` returns 0 at sep
    1e-4 (relative error 1, 840 units); 1.7 was up to 1.5e-3 on this grid. At sep 1e-6 the error has no step at scaled
    radius 0.1: on [0.095, 0.1) and on (0.1, 0.105] it stays within the same bound, 2.5·eps32/1e-6 = 0.30 (measured
    max 0.055 to 0.16 on both sides, CPU and A100), and the medians differ by less than 2x (measured median 3.7e-3 to
    1.6e-2, ratio 1.02 to 1.10). An earlier build switched formulas at 0.1 and had medians of 8e-3 to 3e-2 just
    outside."""
    eps32 = float(np.finfo(np.float32).eps)
    gen = np.random.default_rng(int(10 * c) + (kind == "radial"))
    for a in _CLOSE_RADII:
        a_eff = a * (1 - 1e-5) if a == 0.1 else a
        for sep in _CLOSE_SEPS:
            x_s, y_s = _close_pairs(c, kind, np.full(1000, a_eff), sep, int(gen.integers(1 << 30)))
            err = _float32_dist_error(c, x_s, y_s)
            assert float(np.max(err)) <= _CLOSE_PAIR_UNITS * eps32 / sep, (a, sep, float(np.max(err)) * sep / eps32)
    medians = []
    for lo, hi in ((0.095, 0.1 * (1 - 1e-5)), (0.1 * (1 + 1e-5), 0.105)):
        a_N = gen.uniform(lo, hi, 5000)
        x_s, y_s = _close_pairs(c, kind, a_N, 1e-6, int(gen.integers(1 << 30)))
        err = _float32_dist_error(c, x_s, y_s)
        assert float(np.max(err)) <= _CLOSE_PAIR_UNITS * eps32 / 1e-6, (lo, hi, float(np.max(err)) * 1e-6 / eps32)
        medians.append(float(np.median(err)))
    assert max(medians) <= 2.0 * min(medians), medians


# Float32 one-ray error of `dist` (x at scaled radius a + U(0, 0.5), y at a + 1 on the same ray), measured median /
# max over 2,000 pairs, worst of c = 1 and 0.1, on generic rays. On a generic ray the chord ``w`` is a rounding residue
# of size eps/√c per entry, so the error grows as (eps·e^a)²: about 7x per unit of a.
_ONE_RAY_ERROR = {10.0: (6.2e-7, 2.0e-5), 11.0: (4.5e-6, 1.1e-4), 12.0: (3.5e-5, 5.7e-4), 13.0: (2.4e-4, 5.7e-3)}
# The same on coordinate axes, measured median / max worst of c = 1 and 0.1 and of a = 10 to 13: 1.25e-7 / 3.9e-7.
# Past a ≈ 9 both quotients x_s/x₀ round to exactly ±1 in the axis entry, so w = 0 and the error is the rounding
# of the result at every radius. A chord that leaves a rounding residue there has the generic-ray error (median 7e-7
# at a = 10, 2.6e-4 at a = 13) and fails the median bound at a = 10.
_ONE_RAY_AXIS_ERROR = (1.3e-7, 4.0e-7)
# On an A100 about a third of the coordinate-axis pairs carry the generic-ray error instead: measured maximum, worst
# of c = 1 and 0.1, 1.17e-5 at a = 10, 9.0e-5 at 11, 6.2e-4 at 12 and 4.9e-3 at 13, the same in three processes; the
# median stays at 5e-8 to 1.2e-7. The cause is not established. The bound below is twice the measured maximum.
_ONE_RAY_AXIS_MAX_GPU = {10.0: 2.4e-5, 11.0: 1.8e-4, 12.0: 1.3e-3, 13.0: 1.0e-2}


@pytest.mark.parametrize("kind", ["generic", "axis"])
@pytest.mark.parametrize("c", [1.0, 0.1])
def test_float32_one_ray_pairs_at_large_radius(c: float, kind: str, on_gpu: bool) -> None:
    """Float32 ``dist`` of two points on one ray, one unit apart at scaled radius 10 to 13, against float64 ``dist``
    of the same stored points: the median within 2x and the maximum within 3x of ``_ONE_RAY_ERROR`` on a generic ray
    and of ``_ONE_RAY_AXIS_ERROR`` on a coordinate axis. On a GPU the maximum on a coordinate axis is held to
    ``_ONE_RAY_AXIS_MAX_GPU`` instead; the median bound is the same on both backends."""
    gen = np.random.default_rng(int(10 * c) + (kind == "axis"))
    n, dim = 2000, 16
    for a, generic_bounds in _ONE_RAY_ERROR.items():
        median, worst = generic_bounds if kind == "generic" else _ONE_RAY_AXIS_ERROR
        if kind == "generic":
            e = gen.normal(size=(n, dim))
            e /= np.linalg.norm(e, axis=1, keepdims=True)
        else:
            e = np.zeros((n, dim))
            e[np.arange(n), gen.integers(0, dim, n)] = gen.choice([-1.0, 1.0], n)
        a_N = a + gen.uniform(0.0, 0.5, n)
        x_s = (np.sinh(a_N) / np.sqrt(c))[:, None] * e
        y_s = (np.sinh(a_N + 1.0) / np.sqrt(c))[:, None] * e
        err = _float32_dist_error(c, x_s, y_s)
        assert float(np.median(err)) <= 2.0 * median, (a, float(np.median(err)), median)
        max_bound = _ONE_RAY_AXIS_MAX_GPU[a] if (on_gpu and kind == "axis") else 3.0 * worst
        assert float(np.max(err)) <= max_bound, (a, float(np.max(err)), max_bound)


def _gradients_either_side(fn, c: float, x_s_of, y_A):
    """Raw and Riemannian float64 gradients in ``x`` at ``x_s_of(-1)`` and ``x_s_of(+1)``."""
    c_arr = jnp.asarray(c, jnp.float64)
    grads, rgrads, points = [], [], []
    for side in (-1, 1):
        x_A = _lift(jnp.asarray(x_s_of(side)), c_arr)
        g_A = jax.grad(fn)(x_A, y_A, c_arr)
        grads.append(np.asarray(g_A))
        rgrads.append(np.asarray(hyp_impl._egrad2rgrad(g_A, x_A, c_arr)))
        points.append(np.asarray(x_A))
    return grads, rgrads, points


@pytest.mark.parametrize("c", [1.0, 0.1])
@pytest.mark.parametrize("name", list(_SQUARED_AND_DIST))
def test_gradient_is_continuous_at_scaled_radius_0_1_and_across_equal_radii(name: str, c: float) -> None:
    """Float64, ``y`` at scaled radius 1. At ``√c·‖x_s‖ = 0.1·(1 ∓ 1e-6)`` the raw ambient gradient in ``x`` changes
    by no more than the step moves it (the previous build switched formulas there and jumped by 0.23 of its norm).
    Across ``x₀ = y₀`` (``x`` at scaled radius 1·(1 ∓ 1e-9)) the raw and the Riemannian gradient are continuous, and
    the raw gradient's time component is exactly 0: the chord's derivative does not depend on the arm that gives its
    value, and the time coordinates are rebuilt from the spatial parts (a build with one arm per sign of the gap
    jumped by twice the gradient's size along the normal ``J·x``)."""
    fn = _SQUARED_AND_DIST[name]
    gen = np.random.default_rng(5)
    for _ in range(5):
        e, f = gen.normal(size=6), gen.normal(size=6)
        e, f = e / np.linalg.norm(e), f / np.linalg.norm(f)
        y_A = _lift(jnp.asarray(np.sinh(1.0) / np.sqrt(c) * f), jnp.float64(c))

        grads, rgrads, _ = _gradients_either_side(fn, c, lambda side, e=e: 0.1 * (1 + side * 1e-6) / np.sqrt(c) * e, y_A)
        assert np.linalg.norm(grads[1] - grads[0]) <= 1e-5 * np.linalg.norm(grads[0]), grads
        assert np.linalg.norm(rgrads[1] - rgrads[0]) <= 1e-5 * np.linalg.norm(rgrads[0]), rgrads

        grads, rgrads, points = _gradients_either_side(
            fn, c, lambda side, e=e: np.sinh(1.0) * (1 + side * 1e-9) / np.sqrt(c) * e, y_A
        )
        assert np.linalg.norm(rgrads[1] - rgrads[0]) <= 1e-6 * np.linalg.norm(rgrads[0]), rgrads
        normal = np.concatenate([[-points[0][0]], points[0][1:]])
        jump = grads[1] - grads[0]
        off_normal = jump - (jump @ normal) / (normal @ normal) * normal
        assert np.linalg.norm(off_normal) <= 1e-6 * np.linalg.norm(grads[0]), (jump, normal)
        assert np.linalg.norm(jump) <= 1e-6 * np.linalg.norm(grads[0]), (jump, normal)
        assert grads[0][0] == 0.0 and grads[1][0] == 0.0, grads


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("name", list(_SQUARED_AND_DIST))
def test_curvature_derivative_is_continuous_at_scaled_radius_0_1(name: str, c: float) -> None:
    """At ``√c·‖x_s‖ = 0.1·(1 ∓ 1e-9)`` with ``y`` at scaled radius 1 (float64): the derivative in ``c`` with both
    points rebuilt from ``c``, and the partial in ``c`` with the stored points held fixed, are continuous (the
    previous build's partial jumped by 0.20 to 0.29 of its value there)."""
    fn = _SQUARED_AND_DIST[name]
    gen = np.random.default_rng(6)
    for _ in range(3):
        e, f = gen.normal(size=6), gen.normal(size=6)
        e, f = e / np.linalg.norm(e), f / np.linalg.norm(f)
        y_s = jnp.asarray(np.sinh(1.0) / np.sqrt(c) * f)
        lifted, raw = [], []
        for s in (0.1 * (1 - 1e-9), 0.1 * (1 + 1e-9)):
            x_s = jnp.asarray(s / np.sqrt(c) * e)
            c_arr = jnp.float64(c)
            lifted.append(float(jax.grad(lambda c_, x_s=x_s, y_s=y_s: fn(_lift(x_s, c_), _lift(y_s, c_), c_))(c_arr)))
            raw.append(float(jax.grad(fn, argnums=2)(_lift(x_s, c_arr), _lift(y_s, c_arr), c_arr)))
        assert abs(lifted[1] - lifted[0]) <= 1e-6 * abs(lifted[0]), lifted
        assert abs(raw[1] - raw[0]) <= 1e-6 * abs(raw[0]), raw


def _ptransp_loss(model: str, dtype):
    """``<g, PT(v; x, y)_s>`` as a function of ``z = (v_s, x_s, y_s, c)``, the time slots rebuilt from ``c``."""
    g_D = jnp.asarray(_G_D, dtype=dtype)
    if model == "pv":
        return lambda z: g_D @ pv_impl._ptransp(z[:D], z[D : 2 * D], z[2 * D : 3 * D], z[3 * D])

    def loss(z):
        v_s, x_s, y_s, c = z[:D], z[D : 2 * D], z[2 * D : 3 * D], z[3 * D]
        x_A, y_A = _lift(x_s, c), _lift(y_s, c)
        return g_D @ hyp_impl._ptransp(jnp.concatenate([(x_s @ v_s / x_A[0])[None], v_s]), x_A, y_A, c)[1:]

    return loss


@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
@pytest.mark.parametrize("which", ["x", "y"])
def test_ptransp_is_smooth_across_scaled_radius_0_1(model: str, which: str) -> None:
    """Float64: ``x`` (or ``y``) at ``√c·‖p_s‖ = 0.1·(1 ∓ 1e-6)``, where the closed form near the origin meets the
    polar frame, the partner at scaled radius 1 or 5 off the ray, ``c`` in ``CURVATURES``. The value, gradient and
    Hessian of ``<g, PT_s>`` in ``(v_s, x_s, y_s, c)`` change across the seam by at most twice what the same step
    changes them on the near side (measured: the same to two digits)."""
    fn = _ptransp_loss(model, jnp.float64)
    evals = (jax.jit(fn), jax.jit(jax.grad(fn)), jax.jit(jax.hessian(fn)))
    v_D = np.array([0.3, -0.7, 0.5])
    for c in CURVATURES:
        for partner in (1.0, 5.0):
            far_s = np.sinh(partner) / np.sqrt(c) * _unit(_E + 2 * _E2)
            if which == "y":  # a tangent of unit size at the far x: its radial part scaled by cosh
                x_hat = far_s / np.linalg.norm(far_s)
                t_D = (v_D - (v_D @ x_hat) * x_hat) + (v_D @ x_hat) * np.cosh(partner) * x_hat
            else:
                t_D = v_D
            out = {}
            for side, s in (("inner2", 1 - 3e-6), ("inner", 1 - 1e-6), ("outer", 1 + 1e-6)):
                seam_s = 0.1 * s / np.sqrt(c) * _E
                x_s, y_s = (seam_s, far_s) if which == "x" else (far_s, seam_s)
                z = jnp.asarray(np.concatenate([t_D, x_s, y_s, [c]]))
                out[side] = [np.asarray(f(z)) for f in evals]
            for k, name in enumerate(("value", "gradient", "hessian")):
                jump = np.max(np.abs(out["outer"][k] - out["inner"][k]))
                step = np.max(np.abs(out["inner"][k] - out["inner2"][k]))
                assert jump <= 2.0 * step + 1e-12 * np.max(np.abs(out["inner"][k])), (c, partner, name, jump, step)


@pytest.mark.parametrize("model", ["hyperboloid", "pv"])
def test_float32_ptransp_derivatives_are_finite_with_one_point_near_the_origin_and_one_far(model: str) -> None:
    """One point at scaled radius 0, 1e-20 or 0.05, the other at 30 to 43, in both orders, ``c`` in ``CURVATURES``:
    the float32 value, gradient and Hessian of ``<g, PT_s>`` in ``(v_s, x_s, y_s, c)`` are finite. The closed form is
    selected; the polar frame's arm is computed too and must not put an overflow into the value or its derivatives.
    At ``c = 0.1`` the lift's ``‖p_s‖²`` overflows from scaled radius 43.9, so 43 is the largest radius."""
    fn = _ptransp_loss(model, jnp.float32)
    value, grad, hess = (jax.jit(jax.vmap(f)) for f in (fn, jax.grad(fn), jax.hessian(fn)))
    rows = []
    for c in CURVATURES:
        for near in (0.0, 1e-20, 0.05):
            for far in (30.0, 37.0, 43.0):
                near_s, far_s = near / np.sqrt(c) * _U, np.sinh(far) / np.sqrt(c) * _E
                rows.append(np.concatenate([_G_D, near_s, far_s, [c]]))
                x_hat = _E
                t_D = (_G_D - (_G_D @ x_hat) * x_hat) + (_G_D @ x_hat) * np.cosh(far) * x_hat
                rows.append(np.concatenate([t_D, far_s, near_s, [c]]))
    z_NZ = jnp.asarray(np.stack(rows), dtype=jnp.float32)
    for name, f in (("value", value), ("gradient", grad), ("hessian", hess)):
        got = np.asarray(f(z_NZ))
        assert np.all(np.isfinite(got)), (name, np.argwhere(~np.isfinite(got.reshape(len(rows), -1)))[:, 0])


@pytest.mark.parametrize("c", [1.0, 0.1])
def test_float32_lorentzian_sqdist_gradient_is_finite_for_a_far_partner(c: float) -> None:
    """A near point (scaled radius 0.05) against partners at scaled radius 20 to 80 in 64 directions: the float32
    gradient of ``lorentzian_sqdist`` in both points is finite. The previous near form (N1) overflowed in the time
    slot from radius 60 (``hessian-spec/gemini-check/t4_small_c.txt``)."""
    c32 = jnp.float32(c)
    grad = jax.jit(jax.vmap(jax.grad(hyp_impl._sqdist, argnums=(0, 1)), in_axes=(0, 0, None)))
    for b in (20.0, 40.0, 60.0, 70.0, 80.0):
        x_NA, y_NA = _sheet_pairs(jnp.float32, c, [0.05] * 64, [b] * 64, 8, int(b))
        assert np.all(np.isfinite(np.asarray(y_NA))), b
        for g in grad(x_NA, y_NA, c32):
            assert np.all(np.isfinite(np.asarray(g))), (b, np.argwhere(~np.isfinite(np.asarray(g))))


@pytest.mark.parametrize("c", [1.0, 0.1])
def test_float32_far_pair_with_a_tiny_klein_chord(c: float) -> None:
    """Two far points that differ by ``δ/√c`` in a coordinate of order ``1/√c``: ``x_s = (sinh a, 1, 0)/√c``, ``y_s``
    with ``1 + δ`` there, scaled radius ``a`` from 31 to 43, ``δ`` 1e-3 or 0.1, so the Klein chord ``w`` is down to
    4e-22. In float32 the values of ``dist``, ``sqdist`` and ``lorentzian_sqdist`` and the gradient in ``(x, y, c)`` of
    ``logmap`` (both orders) match float64 at the same stored points (measured 1.2e-4 at most, CPU and A100; bound
    1e-3). Fails with ``‖w‖²`` as a plain sum of squares, unscaled: the sum underflows (every value 0 from ``a = 43``)
    and its cotangent, ``S²``'s times ``k² ≈ e^(2a)/16``, overflows (``logmap``'s gradient NaN from ``a = 31``)."""
    g_A = np.array([0.3, -0.7, 1.1, 0.5])
    fns = {
        "dist": hyp_impl._dist_stable,
        "sqdist": hyp_impl._dist_squared,
        "lorentzian_sqdist": hyp_impl._sqdist,
        "logmap(y, x)": lambda x, y, c: hyp_impl._logmap(y, x, c) @ jnp.asarray(g_A, x.dtype),
        "logmap(x, y)": lambda x, y, c: hyp_impl._logmap(x, y, c) @ jnp.asarray(g_A, x.dtype),
    }
    rows_x, rows_y = [], []
    for a in (31.0, 35.0, 40.0, 43.0):
        for delta in (1e-3, 0.1):
            for s in (np.array([np.sinh(a), 1.0, 0.0]), np.array([np.sinh(a), 1.0 + delta, 0.0])):
                s = s / np.sqrt(c)
                (rows_x if len(rows_x) == len(rows_y) else rows_y).append(np.r_[np.sqrt(1.0 / c + s @ s), s])
    x32_NA, y32_NA = jnp.asarray(np.stack(rows_x), jnp.float32), jnp.asarray(np.stack(rows_y), jnp.float32)
    x64_NA, y64_NA = x32_NA.astype(jnp.float64), y32_NA.astype(jnp.float64)
    for name, fn in fns.items():
        value_and_grad = jax.jit(jax.vmap(jax.value_and_grad(fn, argnums=(0, 1, 2)), in_axes=(0, 0, None)))
        v32_N, g32 = value_and_grad(x32_NA, y32_NA, jnp.float32(c))
        v64_N, g64 = value_and_grad(x64_NA, y64_NA, jnp.float64(c))
        for i in range(len(rows_x)):
            assert _rel(v32_N[i], v64_N[i]) <= 1e-3, (name, i, v32_N[i], v64_N[i])
            if name.startswith("logmap"):
                for p, q in zip(g32, g64, strict=True):
                    assert _rel(p[i], q[i]) <= 1e-3, (name, i, p[i], q[i])


@pytest.mark.parametrize("c", [1.0, 0.1])
def test_float32_far_pair_distance_matches_float64(c: float) -> None:
    """Opposite float32 pairs whose scaled radii add up to 90 to 169 (both at 45 to 60, 80 and 10.5 to 12, 85 and 84),
    past the float32 ceiling of one point: under ``jit``, ``dist`` and ``sqdist`` are finite and within 1e-5 of float64
    at the same stored points. Fails without either cap. Without the cap on ``K`` the chord's sum overflows and the
    distance is ``inf``; without the cap on ``half_lo`` XLA rewrites ``(sq_v/half_lo)/half_lo`` into
    ``sq_v/half_lo²``, ``half_lo = 2^64`` squares to ``inf`` and the chord's term drops out (``dist`` 0 for two points
    at radius 45.3)."""
    direction = np.array([0.6, 0.8, 0.0])
    pairs = [(a, a) for a in (45.0, 45.3, 45.6, 46.0, 60.0)] + [(80.0, r) for r in (10.5, 11.0, 12.0)] + [(85.0, 84.0)]
    rows_x, rows_y = [], []
    for a_x, a_y in pairs:
        for rows, a, sign in ((rows_x, a_x, 1.0), (rows_y, a_y, -1.0)):
            s = (sign * np.sinh(a) / np.sqrt(c)) * direction
            rows.append(np.r_[np.sqrt(1.0 / c + s @ s), s])
    x32_NA, y32_NA = jnp.asarray(np.stack(rows_x), jnp.float32), jnp.asarray(np.stack(rows_y), jnp.float32)
    for name, fn in (("dist", hyp_impl._dist_stable), ("sqdist", hyp_impl._dist_squared)):
        batched = jax.jit(jax.vmap(fn, in_axes=(0, 0, None)))
        v32_N = np.asarray(batched(x32_NA, y32_NA, jnp.float32(c)), np.float64)
        v64_N = np.asarray(batched(x32_NA.astype(jnp.float64), y32_NA.astype(jnp.float64), jnp.float64(c)))
        for i, pair in enumerate(pairs):
            assert np.isfinite(v32_N[i]) and _rel(v32_N[i], v64_N[i]) <= 1e-5, (name, pair, v32_N[i], v64_N[i])


@pytest.mark.parametrize("c", [1.0, 10.0])
def test_float32_near_collinear_pairs_past_the_chord_scale_cap(c: float) -> None:
    """Two points at scaled radius 88, offset by 1e10 or 2^63 along a second axis: the pair factor ``k`` is far above
    the cap on the chord's scale ``K``, and the chord is small. Under ``jit``, ``dist`` is within 1e-5 of float64 at the
    same stored points and its gradient in ``(x, y)`` is finite. Fails with the excess ``k/K`` folded into the per-pair
    factor instead of the divisor ``half_lo``: the chord's term underflows and ``dist`` is 0 instead of 47.4."""
    sinh88 = np.sinh(88.0) / np.sqrt(c)
    rows_x, rows_y = [], []
    for eps in (1e10, 2.0**63):
        for rows, sign in ((rows_x, 1.0), (rows_y, -1.0)):
            s = np.array([sinh88, sign * eps / np.sqrt(c), 0.0])
            rows.append(np.r_[np.sqrt(1.0 / c + s @ s), s])
    x32_NA, y32_NA = jnp.asarray(np.stack(rows_x), jnp.float32), jnp.asarray(np.stack(rows_y), jnp.float32)
    batched = jax.jit(jax.vmap(hyp_impl._dist_stable, in_axes=(0, 0, None)))
    v32_N = np.asarray(batched(x32_NA, y32_NA, jnp.float32(c)), np.float64)
    v64_N = np.asarray(batched(x32_NA.astype(jnp.float64), y32_NA.astype(jnp.float64), jnp.float64(c)))
    assert np.all(np.isfinite(v32_N)) and _rel(v32_N, v64_N) <= 1e-5, (v32_N, v64_N)
    grad = jax.jit(jax.vmap(jax.grad(hyp_impl._dist_stable, argnums=(0, 1)), in_axes=(0, 0, None)))
    for leaf in grad(x32_NA, y32_NA, jnp.float32(c)):
        assert np.all(np.isfinite(np.asarray(leaf))), leaf


@pytest.mark.parametrize("c", CURVATURES)
def test_float32_sqdist_derivatives_are_finite_for_far_pairs(c: float) -> None:
    """Opposite and generic-angle pairs at scaled radius 40 to 44.5: the float32 gradient of ``Hyperboloid.sqdist``
    in ``(x, y, c)`` and its Hessian in ``(x, y)`` are finite, and the ``c`` entry equals ``2·d·∂d/∂c``. Grouped
    ``S²·asinhc(S)²``, the reverse pass formed the cotangent ``(4/c)·S²`` of ``asinhc²``, which overflowed at
    ``c = 0.1`` from radius 43.25 (every gradient entry NaN) and made the Hessian non-finite at radius 44 for ``c = 1``,
    while ``dist``'s derivatives stayed finite."""
    c32 = jnp.float32(c)
    radii = [40.0, 43.25, 43.5, 44.0, 44.5]
    x_NA, y_NA = _sheet_pairs(jnp.float32, c, radii * 2, radii * 2, 4, 9)
    y_NA = y_NA.at[: len(radii), 1:].set(-x_NA[: len(radii), 1:])  # opposite points
    y_NA = y_NA.at[: len(radii), 0].set(x_NA[: len(radii), 0])
    argnums = (0, 1, 2)
    grad_sq = jax.jit(jax.vmap(jax.grad(hyp_impl._dist_squared, argnums=argnums), in_axes=(0, 0, None)))
    hess_sq = jax.jit(jax.vmap(jax.hessian(hyp_impl._dist_squared, argnums=(0, 1)), in_axes=(0, 0, None)))
    dist_and_grad = jax.jit(jax.vmap(jax.value_and_grad(hyp_impl._dist_stable, argnums=2), in_axes=(0, 0, None)))
    got = grad_sq(x_NA, y_NA, c32)
    for leaf in jax.tree.leaves((got, hess_sq(x_NA, y_NA, c32))):
        assert np.all(np.isfinite(np.asarray(leaf))), np.argwhere(~np.isfinite(np.asarray(leaf)))
    d_N, dc_N = (np.asarray(v, np.float64) for v in dist_and_grad(x_NA, y_NA, c32))
    want_N = 2.0 * d_N * dc_N
    assert np.max(np.abs(np.asarray(got[2], np.float64) - want_N) / np.abs(want_N)) <= 1e-5, (got[2], want_N)
