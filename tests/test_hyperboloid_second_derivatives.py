"""Second derivatives of the hyperboloid's two-point operations, and of their proper-velocity counterparts.

Every operation is tested as a scalar function of ``z = (x_s, y_s, c)``: both points are lifted to the sheet
inside the function (``x₀ = √(1/c + ‖x_s‖²)``), so its Hessian holds the pure second derivatives in ``x`` and
``y`` and the mixed partials with ``c``, and the numbers do not depend on how a formula extends off the sheet.
Vector-valued maps are contracted with a fixed covector. The cases are the singular sets of
``logs/2026-12-07_v2.0/hessian-spec/cases.py``: one ray (same and opposite side, the unit directions bitwise
equal), a coincident pair, a point at the origin, both at the origin, at offsets 0 to 1e-3 off the set.

Oracles: fourth-order central differences of the float64 gradient (independent of the Hessian's autodiff), the
closed form ``2·g`` of a squared distance's Hessian at a coincident pair, and float64 for the float32 rows.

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
}
# Sets on which `dist` itself is not differentiable at offset 0 (a coincident pair).
_COINCIDENT_SETS = ("coincident", "both at origin")


def _cases_Z(set_name: str) -> np.ndarray:
    """(N, Z) float64 cases of one set: every curvature and offset."""
    rows = []
    for c in CURVATURES:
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
    "PV dist": lambda z: pv_impl._dist(z[:D], z[D : 2 * D], z[2 * D]),
    "PV logmap": lambda z: _covector(z, False) @ pv_impl._logmap(z[D : 2 * D], z[:D], z[2 * D]),
    "PV gyro_difference": lambda z: _covector(z, False) @ pv_impl._gyro_difference(z[:D], z[D : 2 * D], z[2 * D]),
}
_DIST_OPS = ("dist", "dist (smoothened)", "PV dist")  # not differentiable at a coincident pair (smoothened: 1/eps)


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
def test_lorentz_sqdist_polar_is_sqdist_bitwise(dtype) -> None:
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
    assert np.asarray(table_MM).tobytes() == np.asarray(want_MM).tobytes()
