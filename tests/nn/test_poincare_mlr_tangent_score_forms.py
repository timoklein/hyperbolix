"""The combined form of the HNN++ tangent-input MLR score (``_compute_mlr_pp_tangent_combined``), directly and
through its public entry points (``Poincare._compute_mlr_pp_tangent``, ``PoincarePPMLR(input_space="tangent")``,
``PoincareVQMLR``).

``_compute_mlr_pp_tangent`` scores a tangent vector ``v`` at the origin as ``2‖z‖·asinh(A)/√c`` with
``A = sinh(T)·cosθ·cosh(d) - cosh(T)·sinh(d)``, ``T = 2√c‖v‖``, ``d = 2√c·r`` and ``cosθ = ⟨v̂, ẑ⟩``.
Near its hyperplane that subtracts two products of size ``e^{T+|d|}/4``. The combined form regroups
``A`` as ``e^{-|d|}·sinh(T)·cosθ - sinh(d)·W`` with ``W = e^{-T} + sinh(T)·‖v̂ - sign(d)·ẑ‖²/2``.

Oracles: ``_np_scores``, the direct form written in NumPy float64 (the floor on ``‖z‖`` included),
central finite differences of it, and ``_decimal_scores``, the same form in 60-digit decimal
arithmetic, where float64 cancels. Past the log-space seam the finite differences are taken of the
function's own float64 values, which the decimal test checks.

Dimension key:
  B: batch    P: hyperplanes (out_dim)    I: in_dim    N: flat parameters
"""

import decimal
from decimal import Decimal as Dec

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Poincare
from hyperbolix.manifolds.poincare import _compute_mlr_pp_tangent, _compute_mlr_pp_tangent_combined
from hyperbolix.nn import PoincarePPMLR, PoincareVQMLR

BF16, F32, F64 = jnp.bfloat16, jnp.float32, jnp.float64
EPS32 = float(np.finfo(np.float32).eps)
MIN_ENORM = 1e-15  # the functions' default `eps`, the floor on ‖z‖

combined = _compute_mlr_pp_tangent_combined
direct = _compute_mlr_pp_tangent


def _np_scores(v_BI, z_PI, r_P1, c, min_enorm=MIN_ENORM) -> np.ndarray:
    """The direct form in NumPy float64: ``2‖z‖·asinh(sinh(T)·cosθ·cosh(d) - cosh(T)·sinh(d))/√c``."""
    v_BI, z_PI, r_P1 = (np.asarray(t, np.float64) for t in (v_BI, z_PI, r_P1))
    sqrt_c = np.sqrt(float(c))
    z_norm_1P = np.maximum(np.linalg.norm(z_PI, axis=-1), min_enorm)[None, :]
    d_1P = 2.0 * sqrt_c * r_P1.T
    v_norm_B1 = np.linalg.norm(v_BI, axis=-1, keepdims=True)
    t_B1 = 2.0 * sqrt_c * v_norm_B1
    ratio_B1 = np.where(v_norm_B1 > 0, np.sinh(t_B1) / np.where(v_norm_B1 > 0, v_norm_B1, 1.0), 2.0 * sqrt_c)
    dot_BP = (v_BI @ z_PI.T) / z_norm_1P
    arg_BP = ratio_B1 * dot_BP * np.cosh(d_1P) - np.cosh(t_B1) * np.sinh(d_1P)
    return 2.0 * z_norm_1P * np.arcsinh(arg_BP) / sqrt_c


def _decimal_scores(v_BI, z_PI, r_P1, c) -> np.ndarray:
    """The direct form in 60-digit decimal on the float64 values of the inputs."""
    decimal.getcontext().prec = 60

    def sinh(x):
        return (x.exp() - (-x).exp()) / 2

    def cosh(x):
        return (x.exp() + (-x).exp()) / 2

    def asinh(x):
        val = (abs(x) + (x * x + 1).sqrt()).ln()
        return val if x >= 0 else -val

    sqrt_c = Dec(float(c)).sqrt()
    z = [[Dec(float(e)) for e in row] for row in np.asarray(z_PI, np.float64)]
    z_norm = [max(sum(e * e for e in row).sqrt(), Dec(MIN_ENORM)) for row in z]
    d = [2 * sqrt_c * Dec(float(e)) for e in np.asarray(r_P1, np.float64)[:, 0]]
    out = np.zeros((np.shape(v_BI)[0], len(z)))
    for b, row in enumerate(np.asarray(v_BI, np.float64)):
        v = [Dec(float(e)) for e in row]
        v_norm = sum(e * e for e in v).sqrt()
        t = 2 * sqrt_c * v_norm
        for p in range(len(z)):
            cos_theta = sum(e * f for e, f in zip(v, z[p], strict=True)) / (v_norm * z_norm[p]) if v_norm > 0 else Dec(0)
            arg = sinh(t) * cos_theta * cosh(d[p]) - cosh(t) * sinh(d[p])
            out[b, p] = float(2 * z_norm[p] / sqrt_c * asinh(arg))
    return out


def _unit(rng, dim):
    u = rng.standard_normal(dim)
    return u / np.linalg.norm(u)


def _near_hyperplane(rng, zh_I, t: float, d: float, c: float, batch: int, delta_max: float = 2.0) -> np.ndarray:
    """Float64 tangent vectors at scaled radius ``T = t`` within scaled distance ``delta_max`` of the
    hyperplane with unit normal ``zh_I`` and scaled offset ``d``; the first lies on it.

    ``cosθ = (sinh δ + sinh(d)·cosh(t))/(cosh(d)·sinh(t))`` for the signed distance ``δ``. Past
    ``|d| ≈ 18`` the angle to ``±ẑ`` is below float64's resolution of ``cosθ``, so ``1 - cosθ`` and
    ``1 + cosθ`` are formed from ``sinh(t ∓ d) ∓ sinh δ`` and ``sinθ`` from their product."""
    delta_B = np.concatenate([[0.0], rng.uniform(-delta_max, delta_max, batch - 1)])
    den_B = np.cosh(d) * np.sinh(t)
    one_minus_B = (np.sinh(t - d) - np.sinh(delta_B)) / den_B  # 1 - cosθ
    one_plus_B = (np.sinh(t + d) + np.sinh(delta_B)) / den_B  # 1 + cosθ
    ok_B = (one_minus_B >= 0.0) & (one_plus_B >= 0.0)
    one_minus_B, one_plus_B = one_minus_B[ok_B], one_plus_B[ok_B]
    cos_B = np.where(one_minus_B < one_plus_B, 1.0 - one_minus_B, one_plus_B - 1.0)
    sin_B = np.sqrt(one_minus_B * one_plus_B)
    g_BI = rng.standard_normal((cos_B.size, zh_I.size))
    g_BI -= (g_BI @ zh_I)[:, None] * zh_I
    g_BI /= np.linalg.norm(g_BI, axis=-1, keepdims=True)
    dir_BI = cos_B[:, None] * zh_I + sin_B[:, None] * g_BI
    return t / (2.0 * np.sqrt(c)) * dir_BI


def _near_problem(seed: int, t: float, d: float, c: float, dim: int, batch: int):
    """Float32 inputs near one hyperplane with ``‖z‖ = 0.6`` and scaled offset ``d``."""
    rng = np.random.default_rng(seed)
    zh_I = _unit(rng, dim)
    v_BI = _near_hyperplane(rng, zh_I, t, d, c, batch).astype(np.float32)
    z_PI = (0.6 * zh_I)[None].astype(np.float32)
    r_P1 = np.array([[d / (2.0 * np.sqrt(c))]], np.float32)
    return v_BI, z_PI, r_P1


def _max_err(fn, v, z, r, c, dtype, ref_BP) -> float:
    got_BP = jax.jit(fn)(*(jnp.asarray(t, dtype) for t in (v, z, r)), jnp.asarray(c, dtype))
    assert got_BP.dtype == dtype
    return float(np.max(np.abs(np.asarray(got_BP.astype(F32), np.float64) - ref_BP)))


# --------------------------------------------------------------------------- #
# Finite-difference oracles on a flat parameter vector
# --------------------------------------------------------------------------- #
def _fd_gradient(f, v_N: np.ndarray, h_N: np.ndarray) -> np.ndarray:
    g_N = np.empty_like(v_N)
    for i in range(v_N.size):
        e_N = np.zeros_like(v_N)
        e_N[i] = h_N[i]
        g_N[i] = (f(v_N + e_N) - f(v_N - e_N)) / (2.0 * h_N[i])
    return g_N


def _fd_hessian(f, v_N: np.ndarray, h_N: np.ndarray) -> np.ndarray:
    n = v_N.size
    H_NN = np.empty((n, n))
    for i in range(n):
        ei_N = np.zeros_like(v_N)
        ei_N[i] = h_N[i]
        for j in range(i, n):
            ej_N = np.zeros_like(v_N)
            ej_N[j] = h_N[j]
            H_NN[i, j] = H_NN[j, i] = (
                f(v_N + ei_N + ej_N) - f(v_N + ei_N - ej_N) - f(v_N - ei_N + ej_N) + f(v_N - ei_N - ej_N)
            ) / (4.0 * h_N[i] * h_N[j])
    return H_NN


class _Flat:
    """Pack ``(v, z, r, c)`` into one float64 vector, and the weighted score sum as a function of it."""

    def __init__(self, v_BI, z_PI, r_P1, c, w_BP, columns=None):
        self.shapes = [np.shape(v_BI), np.shape(z_PI), np.shape(r_P1), ()]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.v_N = np.concatenate([np.ravel(t).astype(np.float64) for t in (v_BI, z_PI, r_P1, [c])])
        self.w_BP = np.asarray(w_BP, np.float64)
        self.columns = columns  # only these score columns enter the sum

    def blocks(self):
        offsets = np.cumsum([0, *self.sizes])
        return {name: slice(offsets[i], offsets[i + 1]) for i, name in enumerate(("v", "z", "r", "c"))}

    def _unpack(self, v_N, xp):
        parts, start = [], 0
        for shape, size in zip(self.shapes, self.sizes, strict=True):
            parts.append(xp.reshape(v_N[start : start + size], shape))
            start += size
        return parts

    def _select(self, s_BP, xp):
        if self.columns is None:
            return xp.sum(xp.asarray(self.w_BP) * s_BP)
        return xp.sum(xp.asarray(self.w_BP)[:, self.columns] * s_BP[:, self.columns])

    def numpy(self, v_N) -> float:
        v, z, r, c = self._unpack(v_N, np)
        return float(self._select(_np_scores(v, z, r, c), np))

    def jax(self, fn=combined):
        def f(v_N):
            v, z, r, c = self._unpack(v_N, jnp)
            return self._select(fn(v, z, r, c), jnp)

        return f


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("c", [0.1, 1.0, 2.5])
def test_combined_equals_the_direct_form_in_float64(c):
    """Radii up to ``T = 6``, offsets of both signs and exactly zero, both signs of ``cosθ``, the zero
    vector, rows on both sides of the near-origin switch, a zero and a sub-floor normal row.

    Both functions match the NumPy direct form to float64 rounding there (``T + |d| <= 11``).
    """
    rng = np.random.default_rng(0)
    t_B1 = np.concatenate([[[0.0], [0.1], [0.249], [0.251]], rng.uniform(0.0, 6.0, (60, 1))])
    dir_BI = rng.standard_normal((64, 7))
    v_BI = dir_BI / np.linalg.norm(dir_BI, axis=-1, keepdims=True) * t_B1 / (2.0 * np.sqrt(c))
    z_PI = rng.standard_normal((9, 7)) * rng.uniform(0.1, 3.0, (9, 1))
    z_PI[2] = 0.0
    z_PI[3] = np.array([5e-16, -3e-16, 1e-16, 0.0, 0.0, 2e-16, 0.0])
    v_BI[4] = -0.8 * z_PI[0]  # cosθ = -1
    v_BI[5] = 0.5 * z_PI[1]  # cosθ = +1
    d_P1 = rng.uniform(-5.0, 5.0, (9, 1))
    d_P1[:2] = 0.0
    r_P1 = d_P1 / (2.0 * np.sqrt(c))
    ref_BP = _np_scores(v_BI, z_PI, r_P1, c)
    for name, fn in (("direct", direct), ("combined", combined)):
        got_BP = np.asarray(fn(jnp.asarray(v_BI), jnp.asarray(z_PI), jnp.asarray(r_P1), c))
        np.testing.assert_allclose(got_BP, ref_BP, rtol=1e-11, atol=1e-11 / np.sqrt(c), err_msg=name)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_combined_matches_decimal_where_float64_cancels(c):
    """Float64 near hyperplanes at ``(T, d)`` = (12, 8), (24, -22), (30, 25) and far from them up to
    ``T = 200`` and ``|d| = 195``, against 60-digit decimal arithmetic on the same values.

    Near the hyperplanes the bound is 8 rounding steps of the stored input, ``8·eps·e^T`` in scaled
    units (measured: 1/200 to 1/100 of it; 4.2e-4 at ``T = 30``, ``c = 0.3``). The direct form loses
    ``eps·e^{T+|d|}/4`` there: measured 5e-8 at (12, 8) and 13 to 43 at the two outer cells, at least
    1.7e4 times the combined error. Far from them (cosθ = ±1 or random directions, which reach
    ``T + |d| = 395``) both are within 1e-14 of the largest score.
    """
    rng = np.random.default_rng(1)
    eps64 = float(np.finfo(np.float64).eps)
    for t, d in ((12.0, 8.0), (24.0, -22.0), (30.0, 25.0)):
        zh_I = _unit(rng, 6)
        v_BI = _near_hyperplane(rng, zh_I, t, d, c, 24)
        z_PI, r_P1 = 0.6 * zh_I[None], np.array([[d / (2.0 * np.sqrt(c))]])
        ref_BP = _decimal_scores(v_BI, z_PI, r_P1, c)
        assert np.max(np.abs(ref_BP)) <= 1.2 * 2.0 / np.sqrt(c) + 1e-9  # the inputs are near the hyperplane
        err = np.max(np.abs(np.asarray(combined(jnp.asarray(v_BI), jnp.asarray(z_PI), jnp.asarray(r_P1), c)) - ref_BP))
        tol = 8.0 * eps64 * np.exp(t) * 1.2 / np.sqrt(c)
        assert err <= tol, f"T={t} d={d}: combined error {err:.2e} above {tol:.2e}"
        err_direct = np.max(np.abs(np.asarray(direct(jnp.asarray(v_BI), jnp.asarray(z_PI), jnp.asarray(r_P1), c)) - ref_BP))
        assert err_direct > 1e3 * err, f"T={t} d={d}: direct {err_direct:.2e}, combined {err:.2e}"

    t_B = np.r_[0.0, 0.2, np.linspace(1.0, 15.0, 3), 19.9, 20.1, np.linspace(30.0, 60.0, 2), 89.0, 150.0, 200.0]
    dir_BI = rng.standard_normal((t_B.size, 8))
    v_BI = dir_BI / np.linalg.norm(dir_BI, axis=-1, keepdims=True) * (t_B / (2.0 * np.sqrt(c)))[:, None]
    z_PI = rng.standard_normal((9, 8))
    z_PI[0] = v_BI[-1] / np.linalg.norm(v_BI[-1])  # cosθ = 1 with the farthest row
    z_PI[1] = -z_PI[0]  # cosθ = -1
    z_PI[2] = 0.0
    r_P1 = np.array([0.0, 0.0, 3.0, 5.0, -5.0, 19.9, -20.1, 90.0, -195.0])[:, None] / (2.0 * np.sqrt(c))
    ref_BP = _decimal_scores(v_BI, z_PI, r_P1, c)
    for name, fn in (("direct", direct), ("combined", combined)):
        got_BP = np.asarray(jax.jit(fn)(jnp.asarray(v_BI), jnp.asarray(z_PI), jnp.asarray(r_P1), c))
        assert np.isfinite(got_BP).all(), name
        err = np.max(np.abs(got_BP - ref_BP)) / np.max(np.abs(ref_BP))
        assert err < 1e-14, f"{name}: {err:.2e}"


@pytest.mark.parametrize("dim", [64, 512])
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_float32_scores_stay_at_the_input_rounding(c, dim):
    """Float32 against float64 on a grid of radii and signed offsets, inputs within scaled distance 2 of
    the hyperplane, the zero vector and the normal's axis.

    A rounding step of the stored ``v`` moves the score by up to ``2‖z‖·eps·cosh(T)/√c``; the bound is
    4 times that plus 16 eps of the largest score. Where the direct form is compared, it is at least
    20 times less accurate at ``|d| = 4`` and from ``T = 8`` on (measured: 300 to 1300 times;
    the combined form uses at most 0.19 of its bound).
    """
    rng = np.random.default_rng([dim, int(10 * c)])
    for t in (0.2, 1.0, 4.0, 8.0, 10.0, 12.0):
        for d in (0.0, 0.5, -2.0, 4.0, -8.0):
            zh_I = _unit(rng, dim)
            z_PI = (0.6 * zh_I)[None].astype(np.float32)
            r_P1 = np.array([[d / (2.0 * np.sqrt(c))]], np.float32)
            axis_BI = np.stack([zh_I, -zh_I, 0 * zh_I]) * t / (2.0 * np.sqrt(c))
            cells = {"axis": axis_BI.astype(np.float32)}
            if abs(d) < t:
                cells["near"] = _near_hyperplane(rng, zh_I, t, d, c, 256).astype(np.float32)
            floor = 2.0 * 0.6 * EPS32 * np.cosh(t) / np.sqrt(c)
            for name, v_BI in cells.items():
                ref_BP = _np_scores(v_BI, z_PI, r_P1, c)
                err = _max_err(combined, v_BI, z_PI, r_P1, c, F32, ref_BP)
                tol = 4.0 * floor + 16.0 * EPS32 * float(np.max(np.abs(ref_BP)))
                where = f"c={c} dim={dim} T={t} d={d} {name}"
                assert err <= tol, f"{where}: error {err:.2e} above {tol:.2e}"
                if name == "near" and abs(d) == 4.0 and t >= 8.0:
                    err_direct = _max_err(direct, v_BI, z_PI, r_P1, c, F32, ref_BP)
                    assert err_direct >= 20.0 * err, f"{where}: direct {err_direct:.2e}, combined {err:.2e}"


@pytest.mark.parametrize("name", ["direct", "combined"])
def test_far_input_near_a_hyperplane_with_a_large_offset(name):
    """Regression input: ``T = 10``, ``d = 4``, width 512, 1024 inputs within scaled distance 2 of the hyperplane.

    Float32 against a float64 reference on the stored values: the direct form is 5.7e-2 off there
    (``eps·e^{T+|d|}/4`` in scaled units is 3.6e-2), the combined form 8.5e-5, below its bound 1e-3.
    Returning the direct form from the combined function fails this test.
    """
    v_BI, z_PI, r_P1 = _near_problem(7, 10.0, 4.0, 1.0, 512, 1024)
    ref_BP = _np_scores(v_BI, z_PI, r_P1, 1.0)
    assert float(np.max(np.abs(ref_BP))) <= 2.0 * 0.6 * 2.0 + 1e-6  # the inputs are where they are meant to be
    err = _max_err({"direct": direct, "combined": combined}[name], v_BI, z_PI, r_P1, 1.0, F32, ref_BP)
    if name == "direct":
        assert err > 3e-2, f"the direct form is expected to fail on this input, error {err:.2e}"
    else:
        assert err < 1e-3, f"error {err:.2e}"


def test_bfloat16_near_a_hyperplane_is_finite_and_more_accurate():
    """bfloat16 at ``T = 3``, ``d = 2``, width 512, inputs within scaled distance 2 of the hyperplane.

    Against a float64 reference on the stored bfloat16 values, the combined form is at least 4 times
    more accurate than the direct one (measured on this input: 0.44 and 0.027), and its forward and
    input gradient are finite.
    """
    v_BI, z_PI, r_P1 = _near_problem(3, 3.0, 2.0, 1.0, 512, 512)
    v16, z16, r16 = (jnp.asarray(t, BF16) for t in (v_BI, z_PI, r_P1))
    ref_BP = _np_scores(*(np.asarray(t.astype(F32), np.float64) for t in (v16, z16, r16)), 1.0)
    err = _max_err(combined, v16, z16, r16, 1.0, BF16, ref_BP)
    err_direct = _max_err(direct, v16, z16, r16, 1.0, BF16, ref_BP)
    assert err_direct >= 4.0 * err, (err_direct, err)
    g = jax.grad(lambda v, z, r: jnp.sum(combined(v, z, r, 1.0).astype(F32)), argnums=(0, 1, 2))(v16, z16, r16)
    for g_i in g:
        assert g_i.dtype == BF16 and bool(jnp.isfinite(g_i).all())


# --------------------------------------------------------------------------- #
# Zero and sub-floor normal rows, non-finite inputs
# --------------------------------------------------------------------------- #
def test_zero_and_sub_floor_normal_rows_match_the_direct_form():
    """Rows of ``z`` with ``‖z‖`` zero or below the floor: value, gradient and Hessian in ``(v, z, r, c)``.

    Below the floor ``‖ẑ‖ < 1``, and without the deficit ``1 - ‖ẑ‖²`` the chord form would be wrong
    there. Oracle: the NumPy direct form with its floor, central differences with steps of 1e-19 in
    ``z`` (below the floor) and 1e-5 in ``v``, ``r`` and ``c`` (1e-4 for the Hessian). Only the two
    sub-floor columns enter the sum, so their size (1e-15) is not lost to the others. Rows: far, the
    zero vector, near the origin.
    """
    v_BI = np.array([[1.0, -0.5, 0.25], [0.3, 0.7, -0.45], [0.0, 0.0, 0.0], [0.03, 0.02, -0.04]])
    z_PI = np.array([[0.0, 0.0, 0.0], [5e-16, -3e-16, 1e-16], [0.4, -0.8, 0.3]])
    r_P1 = np.array([[0.5], [-0.3], [0.25]])
    c = 1.0
    w_BP = np.random.default_rng(5).uniform(0.5, 1.5, (4, 3))
    flat = _Flat(v_BI, z_PI, r_P1, c, w_BP, columns=[0, 1])
    blocks = flat.blocks()
    h_N = np.full(flat.v_N.size, 1e-5)
    h_N[blocks["z"]] = 1e-19
    fn, v_N = flat.jax(), jnp.asarray(flat.v_N)

    got_BP = np.asarray(combined(jnp.asarray(v_BI), jnp.asarray(z_PI), jnp.asarray(r_P1), c))
    np.testing.assert_allclose(got_BP, _np_scores(v_BI, z_PI, r_P1, c), rtol=1e-12, atol=0.0)

    g_N = np.asarray(jax.grad(fn)(v_N))
    g_fd_N = _fd_gradient(flat.numpy, flat.v_N, h_N)
    for name, block in blocks.items():
        scale = np.max(np.abs(g_fd_N[block]))
        assert scale > 0.0
        np.testing.assert_allclose(g_N[block], g_fd_N[block], rtol=1e-6, atol=1e-6 * scale, err_msg=name)

    H_fd = _fd_hessian(flat.numpy, flat.v_N, np.where(h_N == 1e-5, 1e-4, h_N))
    for outer in (jax.jacfwd, jax.jacrev):
        H = np.asarray(outer(jax.grad(fn))(v_N))
        for a in blocks:
            for b in blocks:
                block_fd, block = H_fd[blocks[a], blocks[b]], H[blocks[a], blocks[b]]
                scale = np.max(np.abs(block_fd))
                assert scale > 0.0, f"{a}{b}: the oracle block is degenerate"
                np.testing.assert_allclose(block, block_fd, rtol=1e-5, atol=1e-5 * scale, err_msg=f"{outer.__name__} {a}{b}")


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_zero_normal_row_is_inert(dtype):
    """A zero row of ``z`` gives finite scores of size ``min_enorm`` and, under a loss in the squared
    scores, a gradient below 1e-12, while the live rows keep theirs; its gradient under a loss linear
    in the scores is the direct form's (finite and of order 1, so the row can leave zero)."""
    c, zero_row = 1.0, 1
    k_v, k_z, k_r = jax.random.split(jax.random.PRNGKey(0), 3)
    v_BI = (jax.random.normal(k_v, (6, 4), dtype) * 2.0).at[0].set(0.0)
    z_PI = jax.random.normal(k_z, (3, 4), dtype).at[zero_row].set(0.0)
    r_P1 = jax.random.normal(k_r, (3, 1), dtype) * 0.3

    def scores(z, fn=combined):
        return fn(v_BI, z, r_P1, c)

    out_BP = scores(z_PI)
    assert jnp.isfinite(out_BP).all()
    assert float(jnp.max(jnp.abs(out_BP[:, zero_row]))) < 1e-13
    for wrap in (lambda f: f, jax.jit):
        g_PI = wrap(jax.grad(lambda z: jnp.sum(scores(z) ** 2)))(z_PI)
        assert jnp.isfinite(g_PI).all(), g_PI
        assert float(jnp.max(jnp.abs(g_PI[zero_row]))) < 1e-12, g_PI[zero_row]
        assert float(jnp.max(jnp.abs(jnp.delete(g_PI, zero_row, axis=0)))) > 1e-3
    g_lin = jax.grad(lambda z: jnp.sum(scores(z)))(z_PI)
    g_lin_ref = jax.grad(lambda z: jnp.sum(scores(z, direct)))(z_PI)
    assert float(jnp.max(jnp.abs(g_lin[zero_row]))) > 1e-3
    rtol = 1e-4 if dtype == F32 else 1e-12
    np.testing.assert_allclose(np.asarray(g_lin), np.asarray(g_lin_ref), rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_non_finite_input_stays_non_finite(dtype):
    """``v``, ``z`` = ±inf/NaN, ``r`` = ±inf/NaN, ``c`` = 0/inf/NaN never give a finite score: exactly
    the poisoned rows (inputs) or columns (hyperplanes) are non-finite, as in the direct form, and
    the clean cells keep the clean value."""
    v_BI = jnp.asarray([[0.3, -0.2, 0.5], [1.0, 2.0, -0.5], [0.1, 0.0, 0.2], [0.0, 0.0, 0.0], [20.0, 3.0, 1.0]], dtype)
    z_PI = jnp.asarray([[0.5, 0.1, -0.3], [-0.2, 0.7, 0.4], [0.3, 0.3, 0.3]], dtype)
    r_P1 = jnp.asarray([[0.4], [0.0], [-0.6]], dtype)
    clean_BP = np.asarray(combined(v_BI, z_PI, r_P1, 1.0), np.float64)
    tol = 64 * float(jnp.finfo(dtype).eps)

    def check(v, z, r, c, bad_rows=(), bad_cols=(), name=""):
        out_BP = np.asarray(combined(v, z, r, c))
        bad_BP = np.zeros(out_BP.shape, bool)
        bad_BP[list(bad_rows), :] = True
        bad_BP[:, list(bad_cols)] = True
        assert not np.isfinite(out_BP[bad_BP]).any(), f"{name}: {out_BP}"
        assert np.array_equal(np.isfinite(out_BP), np.isfinite(np.asarray(direct(v, z, r, c)))), name
        np.testing.assert_allclose(out_BP[~bad_BP], clean_BP[~bad_BP], rtol=tol, atol=tol, err_msg=name)

    poisoned = v_BI.at[0, 1].set(jnp.inf).at[1, 1].set(-jnp.inf).at[2, 0].set(jnp.nan).at[3, 0].set(jnp.nan)
    check(poisoned, z_PI, r_P1, 1.0, bad_rows=range(4), name="v")
    check(v_BI, z_PI.at[0, 1].set(jnp.inf).at[2, 0].set(jnp.nan), r_P1, 1.0, bad_cols=(0, 2), name="z")
    check(
        v_BI, z_PI, r_P1.at[1, 0].set(jnp.nan).at[0, 0].set(-jnp.inf).at[2, 0].set(jnp.inf), 1.0, bad_cols=(0, 1, 2), name="r"
    )
    for c in (0.0, jnp.inf, jnp.nan):
        check(v_BI, z_PI, r_P1, c, bad_rows=range(5), name=f"c={c}")


# --------------------------------------------------------------------------- #
# Derivatives against central finite differences
# --------------------------------------------------------------------------- #
def _derivative_inputs(c: float):
    """Nine tangent vectors and five hyperplanes that put every special case in one batch.

    Classes 0 to 2 share the direction ``e_0`` with offsets ``d`` > 0, = 0 and < 0. Rows: the zero
    vector; parallel and antiparallel to the normal; orthogonal to it (``⟨v, z⟩ = 0`` exactly); two
    generic rows; one at ``T = 0.2`` and two either side of the near-origin switch ``T = 1/4``
    (0.249, 0.251). Classes 3 and 4 are generic, one with each sign of the offset.
    """
    s = 1.0 / (2.0 * np.sqrt(c))  # tangent norm per unit of T
    v_BI = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.2 * s, 0.0, 0.0, 0.0],
            [-1.5 * s, 0.0, 0.0, 0.0],
            [0.0, 0.4, -0.7, 0.2],
            [0.05, -0.3, 0.1, 0.6],
            [0.8, 0.5, -0.4, -1.1],
            [0.12 * s, -0.16 * s, 0.0, 0.0],
            [0.0, 0.0, 0.249 * s, 0.0],
            [0.0, 0.0, 0.0, -0.251 * s],
        ]
    )
    z_PI = np.array(
        [[1.5, 0.0, 0.0, 0.0], [0.6, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.3, -0.8, 0.5, 0.1], [-0.7, 0.2, 0.9, -0.4]]
    )
    r_P1 = np.array([[0.7], [0.0], [-0.9], [0.4], [-1.2]]) * s
    w_BP = np.random.default_rng(3).uniform(0.5, 1.5, (9, 5)) * np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    return v_BI, z_PI, r_P1, w_BP


@pytest.mark.parametrize("c", [0.25, 1.0])
def test_gradients_match_central_differences(c):
    """``∂/∂v``, ``∂/∂z``, ``∂/∂r`` and ``∂/∂c`` at the special inputs, reverse and forward mode."""
    flat = _Flat(*_derivative_inputs(c)[:3], c, _derivative_inputs(c)[3])
    fn = flat.jax()
    g_fd_N = _fd_gradient(flat.numpy, flat.v_N, np.full(flat.v_N.size, 1e-6))
    v_N = jnp.asarray(flat.v_N)
    for mode, g_N in (("reverse", jax.grad(fn)(v_N)), ("forward", jax.jacfwd(fn)(v_N))):
        for name, block in flat.blocks().items():
            assert np.max(np.abs(g_fd_N[block])) > 1e-2, f"{name}: the oracle gradient is degenerate"
            np.testing.assert_allclose(
                np.asarray(g_N)[block], g_fd_N[block], rtol=1e-7, atol=1e-7, err_msg=f"{mode} d/d{name}"
            )


@pytest.mark.parametrize("c", [0.25, 1.0])
def test_all_second_derivative_blocks_match_central_differences(c):
    """The joint Hessian in ``(v, z, r, c)`` at the special inputs, forward over reverse and reverse over
    reverse, block by block: the zero vector, ``⟨v, z⟩ = 0``, ``d = 0`` and both sides of ``T = 1/4``.
    Oracle: second central differences of the NumPy direct form, step 1e-4."""
    flat = _Flat(*_derivative_inputs(c)[:3], c, _derivative_inputs(c)[3])
    H_fd = _fd_hessian(flat.numpy, flat.v_N, np.full(flat.v_N.size, 1e-4))
    scale = np.max(np.abs(H_fd))
    fn, v_N = flat.jax(), jnp.asarray(flat.v_N)
    names = list(flat.blocks())
    for outer in (jax.jacfwd, jax.jacrev):
        H = np.asarray(outer(jax.grad(fn))(v_N))
        for i, a in enumerate(names):
            for b in names[i:]:
                block, block_fd = H[flat.blocks()[a], flat.blocks()[b]], H_fd[flat.blocks()[a], flat.blocks()[b]]
                assert np.max(np.abs(block_fd)) > 1e-2, f"{a}{b}: the oracle block is degenerate"
                np.testing.assert_allclose(block, block_fd, rtol=1e-5, atol=2e-6 * scale, err_msg=f"{outer.__name__} {a}{b}")


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_origin_jacobian_and_second_derivatives(c):
    """At ``v = 0`` the Jacobian is exactly ``4·z`` for every ``r`` (here ``|d|`` = 0, 0.6, 1.4 and 100,
    past the seam), and the Hessian in ``v`` and the mixed ``∂²/∂c∂v`` match second central differences
    of the NumPy direct form (offsets within its float64 range)."""
    in_dim = 4
    z_PI = jax.random.normal(jax.random.PRNGKey(12), (4, in_dim), F64)
    r_P1 = jnp.array([[0.3], [-0.7], [0.0], [50.0]], F64) / np.sqrt(c)

    def scores_P(v_I, cc):
        return combined(v_I[None, :], z_PI, r_P1, cc)[0]

    zero_I, cc = jnp.zeros((in_dim,), F64), jnp.asarray(c, F64)
    jac_PI = np.asarray(jax.jacrev(scores_P)(zero_I, cc))
    np.testing.assert_allclose(jac_PI, 4.0 * np.asarray(z_PI), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(scores_P)(zero_I, cc)), jac_PI, rtol=0.0, atol=1e-12)

    def ref_P(v_I, cc):
        return _np_scores(v_I[None, :], z_PI[:3], r_P1[:3], cc)[0]

    hess_PII = np.asarray(jax.hessian(scores_P)(zero_I, cc))[:3]
    mixed_PI = np.asarray(jax.jacfwd(jax.jacrev(scores_P), argnums=1)(zero_I, cc))[:3]
    h = 1e-4
    eye_II = np.eye(in_dim) * h
    fd_PII = np.zeros_like(hess_PII)
    fd_mixed_PI = np.zeros_like(mixed_PI)
    for j in range(in_dim):
        for k in range(in_dim):
            pp, pm, mp, mm = (ref_P(sj * eye_II[j] + sk * eye_II[k], c) for sj, sk in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
            fd_PII[:, j, k] = (pp - pm - mp + mm) / (4 * h * h)
        f = [ref_P(sv * eye_II[j], c + sc * h) for sv, sc in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
        fd_mixed_PI[:, j] = (f[0] - f[1] - f[2] + f[3]) / (4 * h * h)
    scale = max(1.0, float(np.max(np.abs(fd_PII))))
    np.testing.assert_allclose(hess_PII, fd_PII, rtol=0.0, atol=1e-5 * scale)
    assert np.max(np.abs(fd_PII)) > 1e-1  # the oracle is not degenerate
    # The Jacobian at v = 0 is 4·z for every c, so ∂²/∂c∂v vanishes there; it does not at ‖v‖ > 0.
    np.testing.assert_allclose(mixed_PI, fd_mixed_PI, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(mixed_PI, 0.0, rtol=0.0, atol=1e-12)
    for t in (0.1, 0.2, 0.3):  # near rows (series) and a far row
        v_I = np.array([0.6, -0.48, 0.0, 0.64]) * t / (2.0 * np.sqrt(c))
        mixed_v_PI = np.asarray(jax.jacfwd(jax.jacrev(scores_P), argnums=1)(jnp.asarray(v_I), cc))[:3]
        f = [
            [ref_P(v_I + sv * eye_II[j], c + sc * h) for sv, sc in ((1, 1), (-1, 1), (1, -1), (-1, -1))] for j in range(in_dim)
        ]
        fd_mixed_v_PI = np.stack([(fj[0] - fj[1] - fj[2] + fj[3]) / (4 * h * h) for fj in f], axis=-1)
        assert np.max(np.abs(fd_mixed_v_PI)) > 1e-2, (t, np.max(np.abs(fd_mixed_v_PI)))
        np.testing.assert_allclose(mixed_v_PI, fd_mixed_v_PI, rtol=0.0, atol=1e-6, err_msg=f"T={t}")

    # float32 forward over forward stays finite at the zero vector (no division by a floored norm).
    hess32 = jax.jacfwd(jax.jacfwd(lambda v: combined(v[None, :], z_PI.astype(F32), r_P1.astype(F32), c)[0]))(
        jnp.zeros((in_dim,), F32)
    )
    assert bool(jnp.isfinite(hess32).all())
    np.testing.assert_allclose(np.asarray(hess32)[:3], hess_PII, rtol=0.0, atol=1e-4 * scale)


def _assert_jacobian_matches_central_differences(f, x, h=1e-6, atol=1e-7):
    """jacrev and jacfwd of f (float64) against central differences of its own values, scaled by the
    largest entry (at least 1)."""
    flat = np.asarray(x).reshape(-1)
    fd = None
    for i in range(flat.size):
        e = np.zeros_like(flat)
        e[i] = h
        step = jnp.asarray(e.reshape(x.shape), x.dtype)
        col = (np.asarray(f(x + step)) - np.asarray(f(x - step))) / (2 * h)
        fd = np.zeros((*col.shape, flat.size)) if fd is None else fd
        fd[..., i] = col
    scale = max(1.0, float(np.max(np.abs(fd))))
    for jac_fn in (jax.jacrev, jax.jacfwd):
        jac = np.asarray(jac_fn(f)(x)).reshape(fd.shape)
        assert np.isfinite(jac).all()
        assert np.allclose(jac, fd, rtol=0.0, atol=atol * scale), (jac_fn.__name__, np.max(np.abs(jac - fd)) / scale)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_derivatives_across_the_log_seam(c):
    """float64: derivatives in ``v``, ``z``, ``r`` and ``c`` with ``T`` and ``|d|`` on both sides of the
    seam at 20 (19.9, 20.1), and far past it (``T = 150``, ``|d| = 120``), against central
    differences of the function's own values (accurate there: the decimal test above)."""
    key_u, key_z = jax.random.split(jax.random.PRNGKey(5))
    t_B1 = jnp.array([[19.9], [20.0], [20.1], [150.0]], F64)
    u_BI = jax.random.normal(key_u, (4, 5), F64)
    v_BI = u_BI / jnp.linalg.norm(u_BI, axis=-1, keepdims=True) * t_B1 / (2.0 * np.sqrt(c))
    z_PI = jax.random.normal(key_z, (5, 5), F64)
    r_P1 = jnp.array([[19.9], [-20.0], [20.1], [-20.1], [120.0]], F64) / (2.0 * np.sqrt(c))
    cc = jnp.asarray(c, F64)
    _assert_jacobian_matches_central_differences(lambda v: combined(v, z_PI, r_P1, cc), v_BI)
    _assert_jacobian_matches_central_differences(lambda z: combined(v_BI, z, r_P1, cc), z_PI)
    _assert_jacobian_matches_central_differences(lambda r: combined(v_BI, z_PI, r, cc), r_P1)
    _assert_jacobian_matches_central_differences(lambda x: combined(v_BI, z_PI, r_P1, x), cc)


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_gradients_finite_wherever_the_direct_forms_are(dtype):
    """Gradients in ``v``, ``z``, ``r`` and ``c`` (reverse and forward over reverse in ``v``) on a grid from
    the zero vector to ``T = 200`` with offsets up to ``|d| = 195``, a zero normal row and aligned rows:
    finite wherever the direct form's are, which is everywhere here."""
    rng = np.random.default_rng(2)
    t_B = np.array([0.0, 0.1, 0.3, 5.0, 19.9, 20.1, 45.0, 60.0, 90.0, 200.0])
    dir_BI = rng.standard_normal((t_B.size, 6))
    v_BI = jnp.asarray(dir_BI / np.linalg.norm(dir_BI, axis=-1, keepdims=True) * (t_B / 2.0)[:, None], dtype)
    z_PI = jnp.asarray(rng.standard_normal((7, 6)), dtype).at[0].set(0.0).at[1].set(v_BI[-2] / 45.0)
    r_P1 = jnp.asarray([[0.0], [22.0], [-3.0], [10.0], [-45.0], [60.0], [-97.5]], dtype)
    w_BP = jnp.asarray(rng.uniform(-1.0, 1.0, (t_B.size, 7)), dtype)

    def loss(fn):
        return lambda v, z, r, c: jnp.sum(w_BP * fn(v, z, r, c))

    args = (v_BI, z_PI, r_P1, jnp.asarray(1.0, dtype))
    for name, fn in (("direct", direct), ("combined", combined)):
        assert bool(jnp.isfinite(fn(*args)).all()), name
        for g in jax.grad(loss(fn), argnums=(0, 1, 2, 3))(*args):
            assert bool(jnp.isfinite(g).all()), (name, g)
        grad_v = jax.grad(loss(fn))
        hvp = jax.jvp(lambda v, g=grad_v: g(v, *args[1:]), (v_BI,), (jnp.ones_like(v_BI),))[1]
        assert bool(jnp.isfinite(hvp).all()), (name, hvp)


# --------------------------------------------------------------------------- #
# Transformations, dtypes and x64
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_jit_grad_vmap_and_rows_do_not_couple(dtype):
    """``jit(grad)`` and ``grad(jit)`` agree with eager ``grad``, ``vmap`` over single rows equals the
    batched call, and changing one row (to a far, past-seam input) leaves every other row's scores
    unchanged bit for bit."""
    c = 0.5
    k_v, k_z, k_r = jax.random.split(jax.random.PRNGKey(1), 3)
    v_BI = (jax.random.normal(k_v, (8, 5), dtype) * 2.0).at[0].set(0.0).at[1].multiply(0.01)
    z_PI, r_P1 = jax.random.normal(k_z, (6, 5), dtype), jax.random.normal(k_r, (6, 1), dtype) * 3.0

    def loss(v, z, r, cc):
        return jnp.sum(jnp.sin(combined(v, z, r, cc)))

    args = (v_BI, z_PI, r_P1, jnp.asarray(c, dtype))
    rtol = 2e-5 if dtype == F32 else 1e-11
    eager = jax.grad(loss, argnums=(0, 1, 2, 3))(*args)
    for name, other in (
        ("jit(grad)", jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*args)),
        ("grad(jit)", jax.grad(jax.jit(loss), argnums=(0, 1, 2, 3))(*args)),
    ):
        for g, e in zip(other, eager, strict=True):
            assert g.dtype == dtype and bool(jnp.isfinite(g).all())
            np.testing.assert_allclose(np.asarray(g), np.asarray(e), rtol=rtol, atol=rtol, err_msg=name)
    fn = jax.jit(combined)
    batched_BP = fn(*args)
    single = jax.vmap(lambda v_I: fn(v_I[None], z_PI, r_P1, args[3])[0])(v_BI)
    np.testing.assert_allclose(np.asarray(single), np.asarray(batched_BP), rtol=rtol, atol=rtol)
    moved_BP = fn(v_BI.at[3].set(v_BI[3] * 40.0), z_PI, r_P1, args[3])
    keep = np.arange(8) != 3
    assert np.array_equal(np.asarray(moved_BP)[keep], np.asarray(batched_BP)[keep])


def test_manifold_dtype_governs():
    """Float32 ``v`` with float64 ``z``, ``r`` and a float64 ``c`` computes in float32: scores and gradients
    are those of the call on arguments cast to float32 beforehand."""
    k_v, k_z, k_r = jax.random.split(jax.random.PRNGKey(2), 3)
    v_BI = jax.random.normal(k_v, (6, 5), F32) * 3.0
    z64, r64 = jax.random.normal(k_z, (4, 5), F64), jax.random.normal(k_r, (4, 1), F64) * 2.0
    out_BP = combined(v_BI, z64, r64, np.float64(0.7))
    cast_BP = combined(v_BI, z64.astype(F32), r64.astype(F32), np.float32(0.7))
    assert out_BP.dtype == F32
    assert np.array_equal(np.asarray(out_BP), np.asarray(cast_BP))
    g = jax.grad(lambda v, c: jnp.sum(combined(v, z64, r64, c)), argnums=(0, 1))(v_BI, jnp.asarray(0.7, F64))
    g_ref = jax.grad(lambda v: jnp.sum(combined(v, z64.astype(F32), r64.astype(F32), np.float32(0.7))))(v_BI)
    assert g[0].dtype == F32 and np.array_equal(np.asarray(g[0]), np.asarray(g_ref))
    assert bool(jnp.isfinite(g[1]))


_X64_BUILD = """
import jax, jax.numpy as jnp, numpy as np
from hyperbolix.manifolds.poincare import _compute_mlr_pp_tangent_combined as f

def build():
    rng = np.random.default_rng(4)
    c = np.float32(0.7)
    t = np.r_[0.0, 0.05, 0.3, 3.0, 12.0, 19.9, 20.1, 45.0, 100.0].astype(np.float32)
    u = rng.standard_normal((t.size, 9)).astype(np.float32)
    v = jnp.asarray(u / np.linalg.norm(u, axis=-1, keepdims=True) * (t / (2 * np.sqrt(c)))[:, None])
    z = jnp.asarray(rng.standard_normal((7, 9)).astype(np.float32)).at[3].set(0.0)
    r = jnp.asarray(np.array([[0.0], [2.0], [-4.0], [1.0], [15.0], [-30.0], [70.0]], np.float32))
    out = {"scores": f(v, z, r, c), "scores-jit": jax.jit(f)(v, z, r, c)}
    for i, g in enumerate(jax.grad(lambda v, z, r, c: jnp.sum(jnp.sin(f(v, z, r, c))), argnums=(0, 1, 2, 3))(v, z, r, c)):
        out[f"grad{i}"] = g
    out["scores-bf16"] = f(v.astype(jnp.bfloat16), z.astype(jnp.bfloat16), r.astype(jnp.bfloat16), c)
    return out
"""


def test_same_values_with_and_without_x64(x64_build_in_fresh_process):
    """Scores (eager, jitted, bfloat16) and gradients give the same bits without x64: constants and casts
    follow ``v``'s dtype, never JAX's default float. Both builds run in fresh interpreters on the default
    device with the XLA:GPU fusion autotuner off (``x64_build_in_fresh_process``), so the comparison stays
    bit for bit on a GPU too.
    """
    reference = x64_build_in_fresh_process(_X64_BUILD, enable_x64=False)
    values = x64_build_in_fresh_process(_X64_BUILD, enable_x64=True)
    names = list(values)
    assert set(values) == set(reference) and names
    mismatched = []
    for name in names:
        dtype, hex_values = values[name]
        ref_dtype, ref_hex = reference[name]
        assert ref_dtype == dtype and dtype in ("float32", "bfloat16"), (name, ref_dtype, dtype)
        assert not {"nan", "inf", "-inf"} & set(hex_values), name
        if hex_values != ref_hex:
            mismatched.append(name)
    assert not mismatched, f"differ between x64 on and off: {mismatched}"


# --------------------------------------------------------------------------- #
# Public entry points: Poincare._compute_mlr_pp_tangent, PoincarePPMLR(input_space="tangent"), PoincareVQMLR
# --------------------------------------------------------------------------- #
def _tangent_head(form: str, dtype, z_PI, r_P1) -> PoincarePPMLR:
    head = PoincarePPMLR(
        in_dim=z_PI.shape[1],
        out_dim=z_PI.shape[0],
        input_space="tangent",
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        score_form=form,
    )
    head.kernel[...] = jnp.asarray(z_PI, dtype)
    head.bias[...] = jnp.asarray(r_P1, dtype)
    return head


def _vq(form: str, dtype, z_PI, r_P1) -> PoincareVQMLR:
    layer = PoincareVQMLR(
        num_codes=z_PI.shape[0], dim=z_PI.shape[1], rngs=nnx.Rngs(0), dtype=dtype, param_dtype=dtype, score_form=form
    )
    layer.mlr.kernel[...] = jnp.asarray(z_PI, dtype)
    layer.mlr.bias[...] = jnp.asarray(r_P1, dtype)
    return layer


def _public_inputs(c: float):
    """The zero vector, both sides of ``T = 1/4``, radii up to ``T = 6``; a zero and a sub-floor normal row,
    offsets of both signs and exactly 0 (float64)."""
    rng = np.random.default_rng(11)
    t_B1 = np.concatenate([[[0.0], [0.1], [0.249], [0.251]], rng.uniform(0.0, 6.0, (28, 1))])
    dir_BI = rng.standard_normal((32, 6))
    v_BI = dir_BI / np.linalg.norm(dir_BI, axis=-1, keepdims=True) * t_B1 / (2.0 * np.sqrt(c))
    z_PI = rng.standard_normal((7, 6)) * rng.uniform(0.1, 3.0, (7, 1))
    z_PI[2] = 0.0
    z_PI[3] = np.array([5e-16, -3e-16, 1e-16, 0.0, 0.0, 2e-16])
    d_P1 = rng.uniform(-5.0, 5.0, (7, 1))
    d_P1[0] = 0.0
    return v_BI, z_PI, d_P1 / (2.0 * np.sqrt(c))


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_public_entry_points_combined_equals_direct_in_float64(c):
    """``Poincare._compute_mlr_pp_tangent``, ``PoincarePPMLR(input_space="tangent")`` and ``PoincareVQMLR`` give the
    direct form's values in float64 with ``score_form="combined"``, and the VQ layer its codes and gradients."""
    v_BI, z_PI, r_P1 = _public_inputs(c)
    ref_BP = _np_scores(v_BI, z_PI, r_P1, c)
    tol = dict(rtol=1e-11, atol=1e-11 / np.sqrt(c))
    manifold = Poincare(dtype=F64)
    v, z, r = (jnp.asarray(t, F64) for t in (v_BI, z_PI, r_P1))
    for form in ("direct", "combined"):
        method_BP = manifold._compute_mlr_pp_tangent(v, z, r, c, score_form=form)
        np.testing.assert_allclose(np.asarray(method_BP), ref_BP, err_msg=f"method {form}", **tol)
        np.testing.assert_allclose(np.asarray(_tangent_head(form, F64, z_PI, r_P1)(v, c)), ref_BP, err_msg=form, **tol)
    assert np.array_equal(
        np.asarray(manifold._compute_mlr_pp_tangent(v, z, r, c, score_form="combined")), np.asarray(combined(v, z, r, c))
    )

    w_BI = jnp.asarray(np.random.default_rng(12).standard_normal(v_BI.shape), F64)
    outs, grads = {}, {}
    for form in ("direct", "combined"):
        layer = _vq(form, F64, z_PI, r_P1)
        assert layer.mlr.score_form == form
        layer.eval()
        outs[f"{form}-eval"] = layer(v, c)
        layer.train()
        outs[f"{form}-train"] = layer(v, c, rngs=nnx.Rngs(gumbel=5))
        grads[form] = nnx.grad(lambda m: jnp.sum(m(v, c, rngs=nnx.Rngs(gumbel=5)).quantized * w_BI))(layer)
    for mode in ("eval", "train"):
        direct_out, combined_out = outs[f"direct-{mode}"], outs[f"combined-{mode}"]
        assert np.array_equal(np.asarray(direct_out.indices), np.asarray(combined_out.indices)), mode
        np.testing.assert_allclose(np.asarray(combined_out.quantized), np.asarray(direct_out.quantized), err_msg=mode, **tol)
    for name in ("kernel", "bias"):
        g_direct, g_combined = (np.asarray(grads[form]["mlr"][name][...]) for form in ("direct", "combined"))
        assert np.max(np.abs(g_direct)) > 1e-3, name
        np.testing.assert_allclose(g_combined, g_direct, rtol=1e-9, atol=1e-9 * np.max(np.abs(g_direct)), err_msg=name)


@pytest.mark.parametrize("name", ["direct", "combined"])
def test_layer_far_input_near_a_hyperplane_with_a_large_offset(name):
    """``PoincarePPMLR(input_space="tangent")`` in float32 at ``T = 10``, ``d = 4``, width 512, 1024 inputs within
    scaled distance 2 of the hyperplane, against a float64 reference on the stored values.

    The direct form is off by more than 3e-2 there, the combined form stays below 1e-3 (the same input as
    ``test_far_input_near_a_hyperplane_with_a_large_offset``, now through the layer). A layer that drops
    ``score_form`` fails this test.
    """
    v_BI, z_PI, r_P1 = _near_problem(7, 10.0, 4.0, 1.0, 512, 1024)
    ref_BP = _np_scores(v_BI, z_PI, r_P1, 1.0)
    head = _tangent_head(name, F32, z_PI, r_P1)
    got_BP = nnx.jit(lambda h, v: h(v, 1.0))(head, jnp.asarray(v_BI))
    assert got_BP.dtype == F32
    err = float(np.max(np.abs(np.asarray(got_BP, np.float64) - ref_BP)))
    if name == "direct":
        assert err > 3e-2, f"the direct form is expected to fail on this input, error {err:.2e}"
    else:
        assert err < 1e-3, f"error {err:.2e}"


def test_vq_scores_with_the_combined_form():
    """``PoincareVQMLR(score_form="combined")`` scores with the combined form: in float32, at ``T = 10`` near
    hyperplanes with offsets ``±4``, the gradient of the straight-through output (which flows through the
    softmax of the scores plus Gumbel noise) is that of the combined scores, and differs from that of the
    direct scores by far more than its own deviation. A VQ layer that drops ``score_form`` fails this test."""
    c, dim, codes = 1.0, 64, 4
    rng = np.random.default_rng(21)
    zh_PI = np.stack([_unit(rng, dim) for _ in range(codes)])
    d_P = np.array([4.0, -4.0, 4.0, -4.0])
    v_BI = np.concatenate([_near_hyperplane(rng, zh_PI[p], 10.0, d_P[p], c, 16, delta_max=0.5) for p in range(codes)])
    v = jnp.asarray(v_BI, F32)
    z_PI, r_P1 = (0.6 * zh_PI).astype(np.float32), (d_P / (2.0 * np.sqrt(c)))[:, None].astype(np.float32)
    w_BI = jnp.asarray(rng.standard_normal(v_BI.shape), F32)
    layer = _vq("combined", F32, z_PI, r_P1)
    layer.train()
    g_layer = np.asarray(jax.grad(lambda x: jnp.sum(layer(x, c, rngs=nnx.Rngs(gumbel=2)).quantized * w_BI))(v))

    def soft_loss(x, form):
        # The STE's backward path: softmax over (scores + Gumbel noise), the same draw as the layer's.
        noise_BP = jax.random.gumbel(nnx.Rngs(gumbel=2)["gumbel"](), (v_BI.shape[0], codes), dtype=F32)
        scores_BP = Poincare(dtype=F32)._compute_mlr_pp_tangent(x, jnp.asarray(z_PI), jnp.asarray(r_P1), c, score_form=form)
        soft_BP = jax.nn.softmax(scores_BP + noise_BP, axis=-1)
        return jnp.sum((soft_BP @ (jnp.asarray(r_P1) * jnp.asarray(z_PI))) * w_BI)

    g_combined, g_direct = (np.asarray(jax.grad(soft_loss)(v, form)) for form in ("combined", "direct"))
    scale = np.max(np.abs(g_combined))
    dev_combined = np.max(np.abs(g_layer - g_combined)) / scale
    dev_direct = np.max(np.abs(g_layer - g_direct)) / scale
    assert dev_combined < 1e-5, dev_combined
    assert dev_direct > 100.0 * max(dev_combined, 1e-7), (dev_direct, dev_combined)


def test_public_entry_points_reject_an_unknown_form():
    """An unknown ``score_form`` raises ``ValueError`` when the layer is built and at the manifold method."""
    z, r = jnp.ones((4, 3), F32), jnp.zeros((4, 1), F32)
    for form in ("half_angle", "Combined", ""):
        with pytest.raises(ValueError, match="score_form"):
            PoincarePPMLR(in_dim=3, out_dim=4, input_space="tangent", rngs=nnx.Rngs(0), score_form=form)
        with pytest.raises(ValueError, match="score_form"):
            PoincareVQMLR(num_codes=4, dim=3, rngs=nnx.Rngs(0), score_form=form)
        with pytest.raises(ValueError, match="score_form"):
            Poincare(dtype=F32)._compute_mlr_pp_tangent(jnp.ones((2, 3), F32), z, r, 1.0, score_form=form)


@pytest.mark.parametrize("where", ["zero", "generic"])
def test_layer_gradients_match_central_differences(where):
    """Float64 gradients of ``PoincarePPMLR(input_space="tangent", score_form="combined")`` in the input, the kernel,
    the bias and ``c``, at a zero input batch and at a generic one (including ``⟨v, z⟩ = 0`` and ``d = 0``),
    against central differences of the NumPy direct form, reverse mode through ``nnx.grad``. At the zero input
    the score is ``-4‖z‖·r`` for every ``c``, so there the ``c`` gradient is checked to be 0."""
    c = 0.6
    v_BI, z_PI, r_P1, w_BP = _derivative_inputs(c)
    if where == "zero":
        v_BI = np.zeros_like(v_BI)
    head = _tangent_head("combined", F64, z_PI, r_P1)
    w = jnp.asarray(w_BP, F64)

    def loss(h, v, cc):
        return jnp.sum(w * h(v, cc))

    g_head, g_v, g_c = nnx.grad(loss, argnums=(0, 1, 2))(head, jnp.asarray(v_BI, F64), jnp.asarray(c, F64))
    flat = _Flat(v_BI, z_PI, r_P1, c, w_BP)
    g_fd_N = _fd_gradient(flat.numpy, flat.v_N, np.full(flat.v_N.size, 1e-6))
    blocks = flat.blocks()
    for name, got, block in (
        ("v", g_v, "v"),
        ("kernel", g_head["kernel"][...], "z"),
        ("bias", g_head["bias"][...], "r"),
        ("c", g_c, "c"),
    ):
        fd = g_fd_N[blocks[block]]
        if not (where == "zero" and name == "c"):  # at v = 0 the score is -4‖z‖·r for every c: ∂/∂c = 0
            assert np.max(np.abs(fd)) > 1e-2, f"{name}: the oracle gradient is degenerate"
        np.testing.assert_allclose(np.asarray(got).ravel(), fd, rtol=1e-7, atol=1e-7, err_msg=f"{where} d/d{name}")
