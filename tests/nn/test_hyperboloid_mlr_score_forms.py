"""The opt-in combined form of the hyperboloid MLR score.

``Hyperboloid.compute_mlr`` evaluates ``‖z‖·asinh(A)/√c`` with ``A = √c·(cosh(rho)·q - sinh(rho)·x₀)``,
``rho = √c·r`` and ``q = ⟨x_s, z/‖z‖⟩``. Near its hyperplane the default (``score_form="direct"``)
subtracts two products of size ``e^{a+|rho|}/4`` (``a`` the scaled radius of ``x``).
``score_form="combined"`` regroups ``A`` as ``√c·(e^{-|rho|}·q - sinh(rho)·w)`` with
``w = x₀ - sign(rho)·q = 1/(c·(x₀ + R)) + (R/2)·‖x_s/R - sign(rho)·ẑ‖²``.

Oracles: ``_np_scores``, the direct form written in NumPy float64 (the floor on ``‖z‖`` included),
and central finite differences of it for every derivative, first and second order. The time
coordinate is rebuilt from ``x_s`` and ``c`` inside the differentiated function, so derivatives are
taken along the sheet: the combined form uses the sheet constraint, and its partial derivative in
``x₀`` alone is not the direct form's.

The last section tests ``HyperboloidFGGMLR(score_form="combined")``, the FGG adapter of the same core
(normal ``w/n``, offset ``beta``, the scale ``n`` inside the ``asinh``); its oracle is ``_np_fgg_logits``.

Dimension key:
  B: batch    P: hyperplanes (out_dim)    D: spatial dim    A: ambient dim (D + 1)    N: flat parameters
  K: FGG classes (out_dim)
"""

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidFGGMLR, HyperboloidFHCNNMLR
from hyperbolix.utils.math_utils import safe_norm

F16, BF16, F32, F64 = jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64
EPS32 = float(np.finfo(np.float32).eps)
MIN_ENORM = 1e-15  # `compute_mlr`'s default `eps`, the floor on ‖z‖


def _lift(x_s_BD, c):
    """The hyperboloid points with spatial part ``x_s_BD``: ``x₀ = sqrt(1/c + ‖x_s‖²)``."""
    x0_B1 = jnp.sqrt(1.0 / c + jnp.sum(x_s_BD**2, axis=-1, keepdims=True))
    return jnp.concatenate([x0_B1, x_s_BD], axis=-1)


def _np_scores(x_s_BD, z_PD, r_P1, c, min_enorm=MIN_ENORM) -> np.ndarray:
    """The direct form in NumPy float64, on the sheet: ``‖z‖·asinh(√c·(cosh(rho)·q - sinh(rho)·x₀))/√c``."""
    x_s_BD, z_PD, r_P1 = (np.asarray(t, np.float64) for t in (x_s_BD, z_PD, r_P1))
    c = float(c)
    sqrt_c = np.sqrt(c)
    x0_B1 = np.sqrt(1.0 / c + np.sum(x_s_BD**2, axis=-1, keepdims=True))
    z_norm_1P = np.maximum(np.linalg.norm(z_PD, axis=-1), min_enorm)[None, :]
    rho_1P = sqrt_c * r_P1.T
    arg_BP = sqrt_c * (np.cosh(rho_1P) * (x_s_BD @ z_PD.T) / z_norm_1P - np.sinh(rho_1P) * x0_B1)
    return z_norm_1P * np.arcsinh(arg_BP) / sqrt_c


def _reference(x32_BA, z32_PD, r32_P1, c: float) -> np.ndarray:
    """Float64 scores on the stored float32 input, the time coordinate rebuilt in float64."""
    return _np_scores(np.asarray(x32_BA)[:, 1:], z32_PD, r32_P1, np.float64(np.float32(c)))


def _store_float32(x_s_BD: np.ndarray, c: float) -> np.ndarray:
    """Round ``x_s`` to float32 and attach the float32 time coordinate of the stored ``x_s``."""
    x_s32 = np.asarray(x_s_BD, np.float32)
    x0 = np.sqrt(1.0 / np.float64(np.float32(c)) + np.sum(x_s32.astype(np.float64) ** 2, axis=-1))
    return np.concatenate([x0.astype(np.float32)[:, None], x_s32], axis=-1)


def _hyperplane(rng: np.random.Generator, rho: float, c: float, dim: int):
    """One unit hyperplane normal and its offset ``r = rho/√c``, float32."""
    zh_D = rng.standard_normal(dim)
    zh_D /= np.linalg.norm(zh_D)
    return zh_D, zh_D[None].astype(np.float32), np.array([[rho / np.sqrt(c)]], np.float32)


def _at_angle(rng: np.random.Generator, zh_D: np.ndarray, cos_B: np.ndarray, a: float, c: float) -> np.ndarray:
    """Spatial parts at scaled radius ``a`` whose direction makes the given cosines with ``zh_D``, float64."""
    u_BD = rng.standard_normal((cos_B.size, zh_D.size))
    u_BD -= (u_BD @ zh_D)[:, None] * zh_D
    u_BD /= np.linalg.norm(u_BD, axis=-1, keepdims=True)
    return (np.sinh(a) / np.sqrt(c)) * (cos_B[:, None] * zh_D + np.sqrt(1.0 - cos_B**2)[:, None] * u_BD)


def _near_cosines(rng, a: float, rho: float, batch: int, delta_max: float = 2.0) -> np.ndarray:
    """Cosines with the normal that put a point at scaled radius ``a`` within scaled distance ``delta_max``
    of the hyperplane at scaled offset ``rho``; the first lies on it. Unreachable ones are dropped."""
    delta_B = np.concatenate([[0.0], rng.uniform(-delta_max, delta_max, batch - 1)])
    cos_B = (np.sinh(delta_B) + np.sinh(rho) * np.cosh(a)) / (np.cosh(rho) * np.sinh(a))
    return cos_B[np.abs(cos_B) <= 1.0]


def _near_hyperplane(rng, zh_D, a: float, rho: float, c: float, batch: int) -> np.ndarray:
    """Float32 points at scaled radius ``a`` within scaled distance 2 of the hyperplane."""
    return _store_float32(_at_angle(rng, zh_D, _near_cosines(rng, a, rho, batch), a, c), c)


def _scores(manifold, x_BA, z_PD, r_P1, c, form="combined"):
    return manifold.compute_mlr(x_BA, z_PD, r_P1, c, score_form=form)


def _max_err(manifold, x_BA, z_PD, r_P1, c, form, ref_BP) -> float:
    got_BP = jax.jit(lambda x, z, r: _scores(manifold, x, z, r, c, form))(x_BA, z_PD, r_P1)
    assert got_BP.dtype == manifold.dtype
    return float(np.max(np.abs(np.asarray(got_BP, np.float64) - ref_BP)))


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
    """Pack ``(x_s, z, r, c)`` into one float64 vector, and the weighted score sum as a function of it."""

    def __init__(self, x_s_BD, z_PD, r_P1, c, w_BP, columns=None):
        self.shapes = [np.shape(x_s_BD), np.shape(z_PD), np.shape(r_P1), ()]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.v_N = np.concatenate([np.ravel(t).astype(np.float64) for t in (x_s_BD, z_PD, r_P1, [c])])
        self.w_BP = np.asarray(w_BP, np.float64)
        self.columns = columns  # only these score columns enter the sum

    def blocks(self):
        offsets = np.cumsum([0, *self.sizes])
        return {name: slice(offsets[i], offsets[i + 1]) for i, name in enumerate(("x_s", "z", "r", "c"))}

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
        x_s, z, r, c = self._unpack(v_N, np)
        return float(self._select(_np_scores(x_s, z, r, c), np))

    def jax(self, form="combined"):
        manifold = Hyperboloid(dtype=F64)

        def fn(v_N):
            x_s, z, r, c = self._unpack(v_N, jnp)
            return self._select(_scores(manifold, _lift(x_s, c), z, r, c, form), jnp)

        return fn


# --------------------------------------------------------------------------- #
# The keywords
# --------------------------------------------------------------------------- #
def test_unknown_score_form_raises():
    manifold = Hyperboloid(dtype=F32)
    x_BA, z_PD, r_P1 = _lift(jnp.ones((2, 3), F32), 1.0), jnp.ones((4, 3), F32), jnp.zeros((4, 1), F32)
    for form in ("half_angle", "horocycle", "Combined"):  # "horocycle" was removed
        with pytest.raises(ValueError, match="score_form"):
            manifold.compute_mlr(x_BA, z_PD, r_P1, 1.0, score_form=form)
    with pytest.raises(TypeError):  # the derivative-rule keyword was removed
        manifold.compute_mlr(x_BA, z_PD, r_P1, 1.0, score_form="combined", score_backward="recompute")  # type: ignore[call-arg]
    # An unknown form is refused while tracing, and when the layer is built.
    with pytest.raises(ValueError, match="score_form"):
        jax.jit(lambda x: manifold.compute_mlr(x, z_PD, r_P1, 1.0, score_form="polar"))(x_BA)
    with pytest.raises(ValueError, match="score_form"):
        HyperboloidFHCNNMLR(in_dim=4, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), score_form="horocycle")


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_default_score_form_is_direct(dtype):
    """Leaving the keyword out, naming the default and the head's default give the same bits."""
    manifold = Hyperboloid(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(0), 3)
    x_BA = _lift(jax.random.normal(k_x, (5, 6), dtype), 0.7)
    z_PD, r_P1 = jax.random.normal(k_z, (4, 6), dtype), jax.random.normal(k_r, (4, 1), dtype)
    default_BP = manifold.compute_mlr(x_BA, z_PD, r_P1, 0.7)
    named_BP = manifold.compute_mlr(x_BA, z_PD, r_P1, 0.7, score_form="direct")
    assert np.array_equal(np.asarray(default_BP), np.asarray(named_BP))
    layer = HyperboloidFHCNNMLR(in_dim=7, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), param_dtype=dtype)
    assert layer.score_form == "direct"
    assert np.array_equal(
        np.asarray(layer(x_BA, 0.7)), np.asarray(manifold.compute_mlr(x_BA, layer.kernel[...], layer.bias[...], 0.7))
    )


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("c", [0.01, 0.1, 1.0, 2.5, 50.0])
def test_combined_equals_the_direct_form_in_float64(c):
    """Random points and hyperplanes, offsets of both signs and exactly zero, the origin included, small and large ``c``."""
    manifold = Hyperboloid(dtype=F64)
    rng = np.random.default_rng(0)
    x_s_BD = rng.standard_normal((64, 7)) * rng.uniform(0.0, 3.0, (64, 1)) / np.sqrt(c)
    x_s_BD[0] = 0.0
    z_PD = rng.standard_normal((9, 7)) * rng.uniform(0.1, 3.0, (9, 1))
    r_P1 = rng.uniform(-2.5, 2.5, (9, 1)) / np.sqrt(c)
    r_P1[:2] = 0.0
    x_BA = _lift(jnp.asarray(x_s_BD), c)
    ref_BP = _np_scores(x_s_BD, z_PD, r_P1, c)
    for form in ("direct", "combined"):
        got_BP = _scores(manifold, x_BA, jnp.asarray(z_PD), jnp.asarray(r_P1), c, form)
        np.testing.assert_allclose(np.asarray(got_BP), ref_BP, rtol=1e-11, atol=1e-12 / np.sqrt(c), err_msg=form)


@pytest.mark.parametrize("dim", [32, 512])
@pytest.mark.parametrize("c", [0.01, 0.1, 1.0, 50.0])
def test_float32_scores_stay_at_the_input_rounding(c, dim):
    """Float32 against float64 on a grid of radii and signed offsets, at four kinds of input.

    A stored float32 point at scaled radius ``a`` is itself known to ``eps·cosh(a)/√c``. The bound
    is 4 times that plus 16 eps of the largest score. Where the hyperplane is in reach the direct
    form is compared on the same inputs: equal to rounding at ``rho = 0``, and from radius 8 on at
    least 4 times less accurate than the combined form at ``|rho| = 2`` and 50 times at ``|rho| ≥ 4``
    (measured on d514b73: 11 to 35 times and 190 to 1.1e5 times).
    """
    manifold = Hyperboloid(dtype=F32)
    rng = np.random.default_rng([dim, int(100 * c)])
    for a in (0.05, 0.15, 1.0, 4.0, 8.0, 10.0, 12.0):  # 0.05 and 0.15: either side of the near-origin seam
        floor = EPS32 * np.cosh(a) / np.sqrt(c)
        for rho in (0.0, 0.2, -1.0, 2.0, -4.0, 8.0):
            zh_D, z_PD, r_P1 = _hyperplane(rng, rho, c, dim)
            where = f"c={c} dim={dim} a={a} rho={rho}"
            cells = {
                # aligned with the normal, opposite to it, and at the origin
                "axis": _store_float32(
                    np.stack([np.sinh(a) / np.sqrt(c) * zh_D, -np.sinh(a) / np.sqrt(c) * zh_D, 0 * zh_D]), c
                ),
                # on the far side of the origin from the normal (q < 0)
                "far side": _store_float32(_at_angle(rng, zh_D, -rng.uniform(0.0, 1.0, 64), a, c), c),
            }
            if abs(rho) <= a:
                cells["near"] = _near_hyperplane(rng, zh_D, a, rho, c, 512)
            for name, x_BA in cells.items():
                ref_BP = _reference(x_BA, z_PD, r_P1, c)
                err = _max_err(manifold, x_BA, z_PD, r_P1, c, "combined", ref_BP)
                tol = 4.0 * floor + 16.0 * EPS32 * float(np.max(np.abs(ref_BP)))
                assert err <= tol, f"{where} {name}: error {err:.2e} above {tol:.2e}"
                if name != "near":
                    continue
                err_direct = _max_err(manifold, x_BA, z_PD, r_P1, c, "direct", ref_BP)
                if rho == 0.0:
                    assert abs(err - err_direct) <= 0.5 * floor, f"{where}: {err:.2e} against direct {err_direct:.2e}"
                elif abs(rho) >= 2.0 and a >= 8.0:
                    gain = 4.0 if abs(rho) == 2.0 else 50.0
                    assert err_direct >= gain * err, f"{where}: direct {err_direct:.2e}, combined {err:.2e}"


@pytest.mark.parametrize("form", ["direct", "combined"])
def test_far_point_near_a_hyperplane_with_a_large_offset(form):
    """Regression input of the combined form: scaled radius 10, offset 4, within distance 2 of the hyperplane.

    The direct form is 9.5e-2 off there (``eps·e^{a+rho}/4 = 3.6e-2``), the combined form 1.4e-4.
    """
    a, rho, c, dim = 10.0, 4.0, 1.0, 64
    rng = np.random.default_rng(7)
    zh_D, z_PD, r_P1 = _hyperplane(rng, rho, c, dim)
    x_BA = _near_hyperplane(rng, zh_D, a, rho, c, 1024)
    ref_BP = _reference(x_BA, z_PD, r_P1, c)
    assert float(np.max(np.abs(ref_BP))) <= 2.0 + 1e-6  # the inputs are where they are meant to be
    err = _max_err(Hyperboloid(dtype=F32), x_BA, z_PD, r_P1, c, form, ref_BP)
    if form == "direct":
        assert err > 1e-2, f"the direct form is expected to fail on this input, error {err:.2e}"
    else:
        assert err < 1e-3, f"{form}: error {err:.2e}"


@pytest.mark.parametrize("c", [0.01, 50.0])
def test_float32_extreme_curvature_and_radius(c):
    """Small ``c`` at a large coordinate radius, and large ``c``: finite, and at the float64 score.

    At ``c = 0.01`` and scaled radius 43 the spatial coordinates are 2.4e19, past the ``1.8e19`` where
    a squared coordinate overflows float32; the combined form squares only unit vectors and stays
    finite in value and gradient, as the direct form does (the removed horocycle form returned -inf
    here). Points on the normal's axis are stored exactly enough for a relative comparison.
    """
    manifold = Hyperboloid(dtype=F32)
    rng = np.random.default_rng(11)
    zh_D, z_PD, _ = _hyperplane(rng, 0.0, c, 4)
    radii = (12.0, 30.0, 43.0) if c < 1.0 else (4.0, 12.0, 30.0)
    x_s_BD = np.concatenate([[s * np.sinh(a) / np.sqrt(c) * zh_D] for a in radii for s in (1.0, -1.0)])
    x_BA = jnp.asarray(_store_float32(x_s_BD, c))
    for rho in (0.0, 3.0, -8.0):  # no offset equals a radius: no score is 0, where a relative check means nothing
        r_P1 = np.array([[rho / np.sqrt(c)]], np.float32)
        ref_BP = _reference(x_BA, z_PD, r_P1, c)
        got_BP = np.asarray(_scores(manifold, x_BA, jnp.asarray(z_PD), jnp.asarray(r_P1), c), np.float64)
        np.testing.assert_allclose(got_BP, ref_BP, rtol=2e-6, err_msg=f"rho={rho}")
        g_BA = jax.grad(lambda x, r: jnp.sum(_scores(manifold, x, jnp.asarray(z_PD), r, c)))(x_BA, jnp.asarray(r_P1))
        assert bool(jnp.isfinite(g_BA).all()), g_BA


# --------------------------------------------------------------------------- #
# The two defects of d514b73
# --------------------------------------------------------------------------- #
def test_zero_and_sub_floor_normal_rows_match_the_direct_form():
    """Rows of ``z`` with ``‖z‖`` zero or below the floor ``min_enorm``: value, gradient and Hessian in ``(x_s, z, r, c)``.

    The floor leaves ``‖ẑ‖ < 1`` there, and without the unit-norm deficit the combined form's chord
    identity gave the zero row a score 31 % off, a kernel gradient 65 % off and Hessian entries of
    the wrong sign (d514b73). Oracle: the NumPy direct form with its floor and central differences of
    it, with steps of 1e-19 in ``z`` (they stay below the floor; at 1e-17 the third derivative there,
    about 1e30, leaves 2e-5) and 1e-5 in ``x_s``, ``r`` and ``c`` (1e-4 for the Hessian). Only the two
    sub-floor score columns enter the sum, so their size (1e-15) is not lost to the others.
    """
    x_s_BD = np.array([[2.0, -1.0, 0.5], [0.3, 1.4, -0.9], [-1.1, -0.2, 0.7], [0.03, 0.02, -0.04]])  # the last is near
    z_PD = np.array([[0.0, 0.0, 0.0], [5e-16, -3e-16, 1e-16], [0.4, -0.8, 0.3]])
    r_P1 = np.array([[1.0], [-0.6], [0.5]])
    c = 1.0
    w_BP = np.random.default_rng(5).uniform(0.5, 1.5, (4, 3))
    flat = _Flat(x_s_BD, z_PD, r_P1, c, w_BP, columns=[0, 1])
    blocks = flat.blocks()
    # The point is rebuilt from x_s with the perturbed c in both functions, so the c entries are
    # derivatives along the sheet.
    h_N = np.full(flat.v_N.size, 1e-5)
    h_N[blocks["z"]] = 1e-19
    fn = flat.jax()
    v_N = jnp.asarray(flat.v_N)

    manifold = Hyperboloid(dtype=F64)
    got_BP = np.asarray(_scores(manifold, _lift(jnp.asarray(x_s_BD), c), jnp.asarray(z_PD), jnp.asarray(r_P1), c))
    np.testing.assert_allclose(got_BP, _np_scores(x_s_BD, z_PD, r_P1, c), rtol=1e-12, atol=0.0)

    names = list(blocks)  # x_s, z, r, c
    g_N = np.asarray(jax.grad(fn)(v_N))
    g_fd_N = _fd_gradient(flat.numpy, flat.v_N, h_N)
    for name in names:
        scale = np.max(np.abs(g_fd_N[blocks[name]]))
        assert scale > 0.0
        np.testing.assert_allclose(g_N[blocks[name]], g_fd_N[blocks[name]], rtol=1e-6, atol=1e-6 * scale, err_msg=name)

    hh_N = np.where(h_N == 1e-5, 1e-4, h_N)  # second differences: rounding grows as 1/h², and 1e-5 left 5e-5 in x_s-c
    H_fd = _fd_hessian(flat.numpy, flat.v_N, hh_N)
    for outer in (jax.jacfwd, jax.jacrev):
        H = np.asarray(outer(jax.grad(fn))(v_N))
        for a in names:
            for b in names:
                block_fd, block = H_fd[blocks[a], blocks[b]], H[blocks[a], blocks[b]]
                scale = np.max(np.abs(block_fd))
                assert scale > 0.0, f"{a}{b}: the oracle block is degenerate"
                np.testing.assert_allclose(block, block_fd, rtol=1e-5, atol=1e-5 * scale, err_msg=f"{outer.__name__} {a}{b}")


def test_zero_normal_row_kernel_gradient_under_cross_entropy_float32():
    """A dead class (zero kernel row) in a float32 head under cross-entropy: its kernel gradient is the direct form's.

    It is the gradient that lets the row leave zero; on d514b73 the combined form's was 91 % off.
    """
    c = 1.0
    rng = np.random.default_rng(3)
    x_BA = _lift(jnp.asarray(rng.standard_normal((32, 8)) * 1.2, F32), c)
    z_PD = jnp.asarray(rng.standard_normal((5, 8)), F32).at[2].set(0.0)
    r_P1 = jnp.asarray([[0.3], [-0.5], [1.5], [0.0], [-1.0]], F32)
    y_B = jnp.asarray(rng.integers(0, 5, 32))
    manifold = Hyperboloid(dtype=F32)

    def loss(z, form):
        s_BP = _scores(manifold, x_BA, z, r_P1, c, form)
        return -jnp.mean(jax.nn.log_softmax(s_BP)[jnp.arange(32), y_B])

    g_ref_PD = jax.grad(loss)(z_PD, "direct")
    assert float(jnp.linalg.norm(g_ref_PD[2])) > 1e-2
    g_PD = jax.grad(loss)(z_PD, "combined")
    np.testing.assert_allclose(np.asarray(g_PD), np.asarray(g_ref_PD), rtol=2e-5, atol=2e-6)


def test_near_rows_compute_no_overflowed_intermediate():
    """Near rows feed the unselected polar branch ``R = 1/√c`` and ``x̂ = 0``, on the curvature's scale.

    d514b73 fed it ``R = 1``: at ``c = 1e-7`` in float16 a near row has ``R = 285``, the unselected
    chord ``‖x_s/1 - s·ẑ‖²`` overflowed, and its ``0·inf`` cotangent and tangent were NaN. ``where``
    kept both out of the result, but ``jax_debug_infs`` / ``jax_debug_nans``, the tools a user turns
    on to find where a NaN starts, stopped at them. Values and first derivatives equal the direct form's.
    """
    c = 1e-7
    manifold = Hyperboloid(dtype=F16)
    x_s_BD = np.array([[0.09 / np.sqrt(c), 0.0, 0.0], [0.0, 0.05 / np.sqrt(c), 0.02 / np.sqrt(c)]])
    c16 = np.float64(np.float16(c))
    x_BA = jnp.asarray(np.concatenate([np.sqrt(1.0 / c16 + np.sum(x_s_BD**2, -1, keepdims=True)), x_s_BD], -1), F16)
    z_PD = jnp.asarray([[0.6, 0.8, 0.0], [0.0, -0.6, 0.8], [1.0, 0.0, 0.0]], F16)
    r_P1 = jnp.asarray([[0.5], [-200.0], [0.0]], F16)

    def scores(x, form):
        return _scores(manifold, x, z_PD, r_P1, c, form)

    with jax.debug_infs(True), jax.debug_nans(True):
        out_BP = scores(x_BA, "combined")
        g_BA = jax.grad(lambda x: jnp.sum(scores(x, "combined")))(x_BA)
        _, t_BP = jax.jvp(lambda x: scores(x, "combined"), (x_BA,), (jnp.ones_like(x_BA),))
    tol = 8.0 * float(jnp.finfo(F16).eps)
    out_ref = np.asarray(scores(x_BA, "direct"), np.float64)
    np.testing.assert_allclose(np.asarray(out_BP, np.float64), out_ref, rtol=tol, atol=tol * np.max(np.abs(out_ref)))
    g_ref = np.asarray(jax.grad(lambda x: jnp.sum(scores(x, "direct")))(x_BA), np.float64)
    np.testing.assert_allclose(np.asarray(g_BA, np.float64), g_ref, rtol=tol, atol=tol * np.max(np.abs(g_ref)))
    assert bool(jnp.isfinite(t_BP).all())


# --------------------------------------------------------------------------- #
# Non-finite and inert inputs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_non_finite_input_stays_non_finite(dtype):
    """``x₀ = ±inf``/NaN, ``x_s = inf``/NaN, ``z = inf``/NaN, ``r = NaN``, ``c = 0``/``inf``/NaN never give a finite score.

    Exactly the poisoned rows (inputs) or columns (hyperplanes) are non-finite, as in the direct
    form, and the clean cells keep the direct form's value.
    """
    manifold = Hyperboloid(dtype=dtype)
    x_s_BD = jnp.asarray(
        [[0.3, -0.2, 0.5], [1.0, 2.0, -0.5], [0.1, 0.0, 0.2], [0.4, 0.4, 0.1], [2.0, -1.5, 0.3], [0.02, 0.01, 0.0]], dtype
    )
    x_BA = _lift(x_s_BD, 1.0)
    z_PD = jnp.asarray([[0.5, 0.1, -0.3], [-0.2, 0.7, 0.4], [0.3, 0.3, 0.3]], dtype)
    r_P1 = jnp.asarray([[0.4], [0.0], [-0.6]], dtype)
    clean_BP = np.asarray(manifold.compute_mlr(x_BA, z_PD, r_P1, 1.0), np.float64)
    tol = 64 * float(jnp.finfo(dtype).eps)

    def check(x, z, r, c, bad_rows=(), bad_cols=(), name=""):
        out_BP = np.asarray(_scores(manifold, x, z, r, c))
        direct_BP = np.asarray(manifold.compute_mlr(x, z, r, c))
        bad_BP = np.zeros(out_BP.shape, bool)
        bad_BP[list(bad_rows), :] = True
        bad_BP[:, list(bad_cols)] = True
        assert not np.isfinite(out_BP[bad_BP]).any(), f"{name}: {out_BP}"
        assert not np.isfinite(direct_BP[bad_BP]).any(), f"{name} (direct): {direct_BP}"
        np.testing.assert_allclose(out_BP[~bad_BP], clean_BP[~bad_BP], rtol=tol, atol=tol, err_msg=name)

    poisoned = x_BA.at[0, 0].set(jnp.inf).at[1, 0].set(-jnp.inf).at[2, 0].set(jnp.nan)
    poisoned = poisoned.at[3, 2].set(jnp.inf).at[4, 1].set(jnp.nan)  # x0 finite, spatial entry inf / NaN
    check(poisoned, z_PD, r_P1, 1.0, bad_rows=range(5), name="x")
    check(x_BA, z_PD.at[0, 1].set(jnp.inf).at[2, 0].set(jnp.nan), r_P1, 1.0, bad_cols=(0, 2), name="z")
    check(x_BA, z_PD, r_P1.at[1, 0].set(jnp.nan), 1.0, bad_cols=(1,), name="r")
    for c in (0.0, jnp.inf, jnp.nan):
        check(x_BA, z_PD, r_P1, c, bad_rows=range(6), name=f"c={c}")


@pytest.mark.parametrize("form", ["direct", "combined"])
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_zero_normal_row_is_inert(dtype, form):
    """A zero row of ``z`` (a dead class) gives finite scores and a finite gradient, and is inert.

    The row's score is of size ``min_enorm``, and under a loss in the squared scores its gradient is
    below 1e-12 while the live rows keep theirs. Under a loss linear in the scores it keeps a finite
    gradient along ``x_s``, so it can leave zero.
    """
    c, zero_row = 1.0, 1
    manifold = Hyperboloid(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(0), 3)
    x_BA = _lift(jax.random.normal(k_x, (6, 4), dtype) * 0.5, c).at[0, 1:].set(0.0).at[0, 0].set(1.0)
    z_PD = jax.random.normal(k_z, (3, 4), dtype).at[zero_row].set(0.0)
    r_P1 = jax.random.normal(k_r, (3, 1), dtype) * 0.3

    def scores(z):
        return _scores(manifold, x_BA, z, r_P1, c, form)

    out_BP = scores(z_PD)
    assert jnp.isfinite(out_BP).all()
    assert float(jnp.max(jnp.abs(out_BP[:, zero_row]))) < 1e-13
    for wrap in (lambda f: f, jax.jit):
        g_PD = wrap(jax.grad(lambda z: jnp.sum(scores(z) ** 2)))(z_PD)
        assert jnp.isfinite(g_PD).all(), f"non-finite gradient with a zero normal row: {g_PD}"
        assert float(jnp.max(jnp.abs(g_PD[zero_row]))) < 1e-12, f"zero row is not inert: {g_PD[zero_row]}"
        assert float(jnp.max(jnp.abs(jnp.delete(g_PD, zero_row, axis=0)))) > 1e-3
    g_lin_PD = jax.grad(lambda z: jnp.sum(scores(z)))(z_PD)
    assert jnp.isfinite(g_lin_PD).all() and float(jnp.max(jnp.abs(g_lin_PD[zero_row]))) > 1e-3


# --------------------------------------------------------------------------- #
# Derivatives against central finite differences
# --------------------------------------------------------------------------- #
def _derivative_inputs(c: float):
    """Nine points and five hyperplanes that put every special case of the form in one batch.

    Classes 0 to 2 share the direction ``e_0`` with offsets ``rho`` > 0, = 0 and < 0. Against them the
    rows are: the origin; parallel and antiparallel to the normal; orthogonal to it (``q = 0``
    exactly); two generic rows; one at scaled radius 0.062 (near); one at exactly the switch
    radius ``√c·R = 0.1`` (``c`` is 0.25 or 1, so ``0.1/√c`` is exact in binary), where the near
    formula applies; and one along the normal at the next float64 above it, the smallest radius
    where the far formula applies. Classes 3 and 4 are generic, one with each sign of the offset.
    """
    x_s_BD = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.0],
            [-1.3, 0.0, 0.0, 0.0],
            [0.0, 0.4, -0.7, 0.2],
            [0.05, -0.3, 0.1, 0.6],
            [0.8, 0.5, -0.4, -1.1],
            [0.02, -0.05, 0.03, 0.01],
            [0.0, 0.0, 0.1, 0.0],
            [np.nextafter(0.1, 1.0), 0.0, 0.0, 0.0],
        ]
    ) / np.sqrt(c)
    z_PD = np.array(
        [[1.5, 0.0, 0.0, 0.0], [0.6, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.3, -0.8, 0.5, 0.1], [-0.7, 0.2, 0.9, -0.4]]
    )
    r_P1 = np.array([[0.7], [0.0], [-0.9], [0.4], [-1.2]]) / np.sqrt(c)
    w_BP = np.random.default_rng(3).uniform(0.5, 1.5, (9, 5)) * np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    seam = float(np.sqrt(np.float64(c)) * safe_norm(jnp.asarray(x_s_BD[7])))
    assert seam == 0.1, seam  # the library's own radius puts the row exactly on the switch
    above = float(np.sqrt(np.float64(c)) * safe_norm(jnp.asarray(x_s_BD[8])))
    assert above == np.nextafter(0.1, 1.0), above  # and this one on the first radius past it
    return x_s_BD, z_PD, r_P1, w_BP


@pytest.mark.parametrize("form", ["combined", "direct"])
@pytest.mark.parametrize("c", [0.25, 1.0])
def test_gradients_match_central_differences(c, form):
    """``∂/∂x_s``, ``∂/∂z``, ``∂/∂r`` and ``∂/∂c`` at the special inputs, reverse and forward mode."""
    x_s_BD, z_PD, r_P1, w_BP = _derivative_inputs(c)
    flat = _Flat(x_s_BD, z_PD, r_P1, c, w_BP)
    fn = flat.jax(form)
    g_fd_N = _fd_gradient(flat.numpy, flat.v_N, np.full(flat.v_N.size, 1e-6))
    v_N = jnp.asarray(flat.v_N)
    for mode, g_N in (("reverse", jax.grad(fn)(v_N)), ("forward", jax.jacfwd(fn)(v_N))):
        for name, block in flat.blocks().items():
            assert np.max(np.abs(g_fd_N[block])) > 1e-2, f"{name}: the oracle gradient is degenerate"
            np.testing.assert_allclose(
                np.asarray(g_N)[block], g_fd_N[block], rtol=1e-7, atol=1e-7, err_msg=f"{mode} d/d{name}"
            )


@pytest.mark.parametrize("c", [0.25, 1.0])
def test_all_ten_second_derivative_blocks_match_central_differences(c):
    """The joint Hessian in ``(x_s, z, r, c)``, forward over reverse and reverse over reverse, block by block.

    The inputs hold the origin, ``q = 0``, ``r = 0``, a row exactly at the switch radius and one just
    above it. A combined
    form that shares one floored radius between its unit vector and its chord prefactor passes the
    first-derivative test and returns ``1/MIN_NORM`` on the diagonal of the origin row's Hessian.
    Oracle: second central differences of the NumPy direct form, step 1e-4 (error about 1e-7).
    """
    x_s_BD, z_PD, r_P1, w_BP = _derivative_inputs(c)
    flat = _Flat(x_s_BD, z_PD, r_P1, c, w_BP)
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


def test_float32_gradient_of_a_far_point_with_a_large_offset():
    """Float32 against float64 gradients at the regression input (radius 10, offset 4, near the hyperplane).

    Errors are relative to the largest float64 entry. Measured on d514b73: the combined form at most
    3.6e-5 in ``x_s``, 2.6e-5 in ``z`` and 8e-7 in ``r``; the direct form 2.8e-2 in ``x_s``.
    """
    a, rho, c, dim = 10.0, 4.0, 1.0, 64
    rng = np.random.default_rng(7)
    zh_D, z_PD, r_P1 = _hyperplane(rng, rho, c, dim)
    x_BA = _near_hyperplane(rng, zh_D, a, rho, c, 256)

    def grads(dtype, form):
        manifold = Hyperboloid(dtype=dtype)

        def fn(x_s_BD, z, r):
            return jnp.sum(_scores(manifold, _lift(x_s_BD, c), z, r, c, form))

        args = (jnp.asarray(t, dtype) for t in (x_BA[:, 1:], z_PD, r_P1))
        return [np.asarray(g, np.float64) for g in jax.jit(jax.grad(fn, argnums=(0, 1, 2)))(*args)]

    ref = grads(F64, "direct")
    errs = [float(np.max(np.abs(g - e)) / np.max(np.abs(e))) for g, e in zip(grads(F32, "combined"), ref, strict=True)]
    assert max(errs) < 1e-3, f"relative gradient errors (x_s, z, r) {errs}"
    errs_direct = [float(np.max(np.abs(g - e)) / np.max(np.abs(e))) for g, e in zip(grads(F32, "direct"), ref, strict=True)]
    assert errs_direct[0] > 10.0 * errs[0], f"direct {errs_direct}, combined {errs}"


def _head_problem(seed: int, batch: int, clusters: int, cluster_size: int, dim: int, a: float, c: float):
    """Float32 points at scaled radius ``a``, each within scaled distance 2 of a hyperplane with ``|rho|`` in [2, 6].

    The ``clusters·cluster_size`` hyperplanes come in clusters that share a normal direction and an
    offset sign, their offsets 0.002 apart: a point near the middle one of a cluster is then within
    scaled distance about 2.5 of all of them, so each point has ``cluster_size`` cancelling pairs.
    Row ``b`` is near cluster ``b mod clusters``. The normals' lengths are random in [0.5, 2].
    """
    rng = np.random.default_rng(seed)
    zh_KD = rng.standard_normal((clusters, dim))
    zh_KD /= np.linalg.norm(zh_KD, axis=-1, keepdims=True)
    rho_K = rng.uniform(2.0, 6.0, clusters) * rng.choice([-1.0, 1.0], clusters)
    step_J = 0.002 * np.arange(cluster_size)
    rho_P = (rho_K[:, None] + np.sign(rho_K)[:, None] * step_J[None, :]).ravel()
    zh_PD = np.repeat(zh_KD, cluster_size, axis=0)
    x_s_BD = np.empty((batch, dim))
    for b in range(batch):
        k = b % clusters
        cos = _near_cosines(rng, a, rho_K[k] + np.sign(rho_K[k]) * step_J[cluster_size // 2], 64)[1:2]
        x_s_BD[b] = _at_angle(rng, zh_KD[k], cos, a, c)[0]
    z_PD = (zh_PD * rng.uniform(0.5, 2.0, (zh_PD.shape[0], 1))).astype(np.float32)
    r_P1 = (rho_P / np.sqrt(c))[:, None].astype(np.float32)
    return jnp.asarray(_store_float32(x_s_BD, c)), jnp.asarray(z_PD), jnp.asarray(r_P1)


def test_float32_normals_of_unequal_length():
    """Float32, scaled radius 9, two hyperplanes with one direction: ``‖z‖ = 20`` at ``rho = 4.0`` and
    ``‖z‖ = 0.05`` at ``rho = 4.6``, the 64 points on the second.

    The direct form's logit error is about 4e-3 on the first pair and 1e-3 on the second: the
    second cancels more in the ``asinh`` argument, but the logit multiplies that error by ``‖z‖``.
    The combined form is at least 50 times more accurate on the first pair.
    """
    a, c, dim, batch = 9.0, 1.0, 16, 64
    rng = np.random.default_rng(11)
    zh_D, _, _ = _hyperplane(rng, 0.0, c, dim)
    cos_B = np.full(batch, np.sinh(4.6) * np.cosh(a) / (np.cosh(4.6) * np.sinh(a)))  # on the second hyperplane
    x_BA = jnp.asarray(_store_float32(_at_angle(rng, zh_D, cos_B, a, c), c))
    z_PD = jnp.asarray(np.stack([20.0 * zh_D, 0.05 * zh_D]).astype(np.float32))
    r_P1 = jnp.asarray(np.array([[4.0], [4.6]], np.float32) / np.float32(np.sqrt(c)))
    manifold = Hyperboloid(dtype=F32)
    ref_BP = _reference(x_BA, z_PD, r_P1, c)

    def pair_errors(form):
        got_BP = np.asarray(_scores(manifold, x_BA, z_PD, r_P1, c, form), np.float64)
        return np.max(np.abs(got_BP - ref_BP), axis=0)

    err_direct_P = pair_errors("direct")
    err_combined_P = pair_errors("combined")
    assert err_direct_P[0] > 2.0 * err_direct_P[1], err_direct_P  # the first pair has the larger error
    assert err_direct_P[0] > 50.0 * err_combined_P[0], (err_direct_P, err_combined_P)


@pytest.mark.parametrize("near_per_point", [1, 3])
def test_float32_head_with_many_hyperplanes(near_per_point):
    """Float32, scaled radius 10, 24 hyperplanes with ``|rho|`` in [2, 6] and normals of length 0.5 to 2,
    each point near 1 or 3 of them (``_head_problem``).

    The combined form's largest logit error is at least 50 times below the direct form's.
    """
    x_BA, z_PD, r_P1 = _head_problem(2, 128, 24 // near_per_point, near_per_point, 64, 10.0, 1.0)
    manifold = Hyperboloid(dtype=F32)
    ref_BP = _reference(x_BA, z_PD, r_P1, 1.0)
    err_direct = _max_err(manifold, x_BA, z_PD, r_P1, 1.0, "direct", ref_BP)
    err_combined = _max_err(manifold, x_BA, z_PD, r_P1, 1.0, "combined", ref_BP)
    assert err_direct > 50.0 * err_combined, (err_direct, err_combined)


# --------------------------------------------------------------------------- #
# Transformations, dtypes and x64
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_jit_grad_and_vmap_agree(dtype):
    """``jit(grad)``, ``grad(jit)`` and eager ``grad`` agree, and ``vmap(jit)`` over points equals the batched call."""
    c = 0.5
    manifold = Hyperboloid(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(1), 3)
    x_s_BD = jax.random.normal(k_x, (8, 5), dtype).at[0].set(0.0)
    z_PD, r_P1 = jax.random.normal(k_z, (6, 5), dtype), jax.random.normal(k_r, (6, 1), dtype)

    def scores(x_s, z, r, cc):
        return _scores(manifold, _lift(x_s, cc), z, r, cc)

    def loss(x_s, z, r, cc):
        return jnp.sum(jnp.sin(scores(x_s, z, r, cc)))

    args = (x_s_BD, z_PD, r_P1, jnp.asarray(c, dtype))
    rtol = 2e-5 if dtype == F32 else 1e-11
    eager = jax.grad(loss, argnums=(0, 1, 2, 3))(*args)
    for name, other in (
        ("jit(grad)", jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*args)),
        ("grad(jit)", jax.grad(jax.jit(loss), argnums=(0, 1, 2, 3))(*args)),
    ):
        for g, e in zip(other, eager, strict=True):
            assert g.dtype == dtype and bool(jnp.isfinite(g).all())
            np.testing.assert_allclose(np.asarray(g), np.asarray(e), rtol=rtol, atol=rtol, err_msg=name)
    single = jax.jit(lambda x_s_D: scores(x_s_D[None], z_PD, r_P1, c)[0])
    np.testing.assert_allclose(np.asarray(jax.vmap(single)(x_s_BD)), np.asarray(scores(*args)), rtol=rtol, atol=rtol)


def test_manifold_dtype_governs():
    """bfloat16 points, float64 normals and a float64 ``c`` on a float32 manifold compute in float32.

    The scores and the gradient are those of the same call on arguments cast to float32 beforehand.
    A bfloat16 input to the head, whose default computes in the input's dtype, gives bfloat16 scores
    within 4 bfloat16 eps of the float32 head on the same input.
    """
    manifold = Hyperboloid(dtype=F32)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(2), 3)
    x16_BA = _lift(jax.random.normal(k_x, (6, 5), F32) * 0.4, 1.0).astype(BF16)
    z64_PD, r64_P1 = jax.random.normal(k_z, (4, 5), F64), jax.random.normal(k_r, (4, 1), F64) * 0.5
    kwargs = {"score_form": "combined"}

    out_BP = manifold.compute_mlr(x16_BA, z64_PD, r64_P1, np.float64(1.0), **kwargs)
    cast_BP = manifold.compute_mlr(x16_BA.astype(F32), z64_PD.astype(F32), r64_P1.astype(F32), 1.0, **kwargs)
    assert out_BP.dtype == F32
    assert np.array_equal(np.asarray(out_BP), np.asarray(cast_BP))
    g16_BA = jax.grad(lambda x: jnp.sum(manifold.compute_mlr(x, z64_PD, r64_P1, np.float64(1.0), **kwargs)))(x16_BA)
    g32_BA = jax.grad(lambda x: jnp.sum(manifold.compute_mlr(x, z64_PD.astype(F32), r64_P1.astype(F32), 1.0, **kwargs)))(
        x16_BA.astype(F32)
    )
    assert g16_BA.dtype == BF16 and bool(jnp.isfinite(g16_BA).all())
    assert np.array_equal(np.asarray(g16_BA), np.asarray(g32_BA.astype(BF16)))

    head16, head32 = (
        HyperboloidFHCNNMLR(in_dim=6, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), dtype=dt, **kwargs)
        for dt in (None, F32)
    )
    out16_BP, out32_BP = head16(x16_BA, 1.0), head32(x16_BA, 1.0)
    assert out16_BP.dtype == BF16 and out32_BP.dtype == F32
    err = np.max(np.abs(np.asarray(out16_BP, np.float64) - np.asarray(out32_BP, np.float64)))
    assert err <= 4.0 * float(jnp.finfo(BF16).eps) * max(1.0, float(jnp.max(jnp.abs(out32_BP)))), err


_X64_BUILD = """
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidFHCNNMLR

def build():
    rng = np.random.default_rng(4)
    c = 0.7
    x_s = rng.standard_normal((12, 9)).astype(np.float32) * np.float32(3.0)
    x_s[0] = 0.0
    x0 = np.sqrt(np.float32(1.0 / c) + np.sum(x_s**2, -1, keepdims=True, dtype=np.float32)).astype(np.float32)
    x = jnp.asarray(np.concatenate([x0, x_s], -1))
    z = jnp.asarray(rng.standard_normal((7, 9)).astype(np.float32)).at[3].set(0.0)
    r = jnp.asarray(rng.uniform(-4.0, 4.0, (7, 1)).astype(np.float32))
    m = Hyperboloid(dtype=jnp.float32)
    out = {}
    f = lambda x, z, r: m.compute_mlr(x, z, r, c, score_form="combined")
    out["scores"] = f(x, z, r)
    out["scores-jit"] = jax.jit(f)(x, z, r)
    for i, g in enumerate(jax.grad(lambda x, z, r: jnp.sum(jnp.sin(f(x, z, r))), argnums=(0, 1, 2))(x, z, r)):
        out[f"grad{i}"] = g
    head = HyperboloidFHCNNMLR(in_dim=10, out_dim=5, input_space="tangent", rngs=nnx.Rngs(1), score_form="combined")
    v = x.at[:, 0].set(0.0)
    out["head"] = head(v, c)
    grads = nnx.grad(lambda h: jnp.sum(jnp.cos(h(v, c))))(head)
    out["head-kernel-grad"] = grads["kernel"][...]
    out["head-bias-grad"] = grads["bias"][...]
    return out
"""


def test_same_float32_values_with_and_without_x64():
    """The combined form, eager and jitted, its gradients and the head give the same float32 bits without x64.

    Constants and casts follow the manifold's dtype, never JAX's default float. Run on the CPU
    device in both processes (a GPU may pick another reduction schedule per process).
    """
    code = (
        _X64_BUILD + "\nimport json\nwith jax.default_device(jax.devices('cpu')[0]):\n    values = build()\n"
        "print(json.dumps({k: [str(v.dtype), [float(t).hex() for t in np.asarray(v).ravel()]] for k, v in values.items()}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env={**os.environ, "JAX_ENABLE_X64": "0"}
    )
    assert proc.returncode == 0, proc.stderr
    reference = json.loads(proc.stdout.strip().splitlines()[-1])
    namespace: dict = {}
    exec(_X64_BUILD, namespace)
    assert jax.config.jax_enable_x64
    with jax.default_device(jax.devices("cpu")[0]):
        values = namespace["build"]()
    assert set(values) == set(reference)
    mismatched = []
    for name, value in values.items():
        ref_dtype, ref_hex = reference[name]
        assert ref_dtype == "float32" and value.dtype == F32, (name, ref_dtype, value.dtype)
        if not np.array_equal(np.asarray(value).ravel(), np.float32([float.fromhex(h) for h in ref_hex])):
            mismatched.append(name)
    assert not mismatched, f"differ between x64 on and off: {mismatched}"


# --------------------------------------------------------------------------- #
# The head
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("input_space", ["manifold", "tangent"])
def test_head_matches_the_direct_head(input_space):
    """Float64 scores and parameter and input gradients of the head equal the default head's, under ``nnx.jit`` too.

    The tangent batch holds the zero vector (the origin, a zero-initialised or padded input); the
    manifold batch is differentiated through ``expmap_0`` as well, which keeps it on the sheet.
    """
    c, in_dim, out_dim = 0.7, 6, 5
    manifold = Hyperboloid(dtype=F64)
    v_BA = jnp.concatenate(
        [jnp.zeros((7, 1), F64), jax.random.normal(jax.random.PRNGKey(4), (7, in_dim - 1), F64).at[0].set(0.0)], axis=-1
    )

    def build(**kwargs):
        layer = HyperboloidFHCNNMLR(
            in_dim=in_dim, out_dim=out_dim, input_space=input_space, rngs=nnx.Rngs(0), param_dtype=F64, **kwargs
        )
        layer.kernel[...] = layer.kernel[...] * 20.0  # row norms of order 1
        layer.bias[...] = jnp.linspace(-1.5, 1.5, out_dim, dtype=F64)[:, None]
        return layer

    def loss(layer, v):
        x = v if input_space == "tangent" else jax.vmap(manifold.expmap_0, in_axes=(0, None))(v, c)
        return jnp.sum(jnp.cos(layer(x, c)))

    ref, new = build(), build(score_form="combined")
    np.testing.assert_allclose(np.asarray(nnx.jit(loss)(new, v_BA)), np.asarray(loss(ref, v_BA)), rtol=1e-12)
    g_ref, gv_ref = nnx.grad(loss, argnums=(0, 1))(ref, v_BA)
    g_new, gv_new = nnx.jit(nnx.grad(loss, argnums=(0, 1)))(new, v_BA)
    assert float(jnp.max(jnp.abs(gv_ref[0]))) > 1e-3  # the origin row has a gradient to match
    np.testing.assert_allclose(np.asarray(gv_new), np.asarray(gv_ref), rtol=1e-10, atol=1e-11)
    for name in ("kernel", "bias"):
        np.testing.assert_allclose(np.asarray(g_new[name][...]), np.asarray(g_ref[name][...]), rtol=1e-10, atol=1e-11)


# --------------------------------------------------------------------------- #
# The FGG head: logits asinh(√c·x @ V)/√c, V built from (w, b) by `build_spacelike_V`
# --------------------------------------------------------------------------- #
FGG_EPS = 1e-7  # the layer's default `eps`


def _np_fgg_logits(x_s_BD, w_DK, b_K, c, eps=FGG_EPS) -> np.ndarray:
    """The direct FGG head in NumPy float64, on the sheet: column ``k`` of ``V`` is ``(-n·sinh beta, w·cosh beta)``,
    ``n = √(‖w‖² + eps)``, ``beta = clip(-√c·b·g/n, ±100)``, ``g = ‖w‖²/(‖w‖² + eps)``."""
    x_s_BD, w_DK, b_K = (np.asarray(t, np.float64) for t in (x_s_BD, w_DK, b_K))
    c = float(c)
    sqrt_c = np.sqrt(c)
    x0_B1 = np.sqrt(1.0 / c + np.sum(x_s_BD**2, axis=-1, keepdims=True))
    norm_sq_K = np.sum(w_DK**2, axis=0)
    n_K = np.sqrt(norm_sq_K + eps)
    beta_K = np.clip(-sqrt_c * b_K * (norm_sq_K / (norm_sq_K + eps)) / n_K, -100.0, 100.0)
    mink_BK = -x0_B1 * n_K * np.sinh(beta_K) + np.cosh(beta_K) * (x_s_BD @ w_DK)
    return np.arcsinh(sqrt_c * mink_BK) / sqrt_c


def _fgg_head(w_DK, b_K, form="combined", param_dtype=F64, **kwargs):
    w_DK = jnp.asarray(w_DK)
    head = HyperboloidFGGMLR(
        in_dim=w_DK.shape[0] + 1, out_dim=w_DK.shape[1], rngs=nnx.Rngs(0), param_dtype=param_dtype, score_form=form, **kwargs
    )
    head.kernel[...] = jnp.asarray(w_DK, param_dtype)
    head.bias[...] = jnp.asarray(b_K, param_dtype)
    return head


def _fgg_bias(rho_K, w_DK, c, eps=FGG_EPS) -> np.ndarray:
    """The bias that puts the scaled offset ``beta`` of each column at ``rho``."""
    norm_sq_K = np.sum(np.asarray(w_DK, np.float64) ** 2, axis=0)
    return -np.asarray(rho_K) * np.sqrt(norm_sq_K + eps) * (norm_sq_K + eps) / (np.sqrt(c) * norm_sq_K)


class _FlatFGG(_Flat):
    """``(x_s, w, b, c)`` packed into one float64 vector; the head is rebuilt from it in each call."""

    def numpy(self, v_N) -> float:
        x_s, w, b, c = self._unpack(v_N, np)
        return float(self._select(_np_fgg_logits(x_s, w, b.ravel(), c), np))

    def jax(self, form="combined"):
        def fn(v_N):
            x_s, w, b, c = self._unpack(v_N, jnp)
            head = _fgg_head(jnp.zeros(w.shape, F64), jnp.zeros(b.size, F64), form)
            graphdef, state = nnx.split(head)
            state["kernel"][...] = w
            state["bias"][...] = b.ravel()
            return self._select(nnx.merge(graphdef, state)(_lift(x_s, c), c), jnp)

        return fn


def test_fgg_unknown_score_form_raises_and_default_is_direct():
    with pytest.raises(ValueError, match="score_form"):
        HyperboloidFGGMLR(in_dim=4, out_dim=3, rngs=nnx.Rngs(0), score_form="horocycle")
    head = HyperboloidFGGMLR(in_dim=7, out_dim=4, rngs=nnx.Rngs(0))
    assert head.score_form == "direct"
    named = HyperboloidFGGMLR(in_dim=7, out_dim=4, rngs=nnx.Rngs(0), score_form="direct")
    x_BA = _lift(jax.random.normal(jax.random.PRNGKey(1), (5, 6), F32) * 2.0, 0.7)
    assert np.array_equal(np.asarray(head(x_BA, 0.7)), np.asarray(named(x_BA, 0.7)))


@pytest.mark.parametrize("c", [0.1, 1.0, 2.5])
def test_fgg_combined_equals_the_direct_form_in_float64(c):
    """Random points at scaled radius up to 8, both signs of ``q``, offsets of both signs and exactly zero
    (``b = 0``), the origin, a point inside the switch radius, a zero kernel column and a short one."""
    rng = np.random.default_rng(int(10 * c) + 1)
    x_s_BD = rng.standard_normal((64, 7))
    x_s_BD *= (np.sinh(rng.uniform(0.0, 8.0, (64, 1))) / np.sqrt(c)) / np.linalg.norm(x_s_BD, axis=-1, keepdims=True)
    x_s_BD[0] = 0.0
    x_s_BD[1] = np.array([0.05, 0.0, -0.02, 0.0, 0.0, 0.01, 0.0]) / np.sqrt(c)
    w_DK = rng.standard_normal((7, 9)) * rng.uniform(0.1, 3.0, (1, 9))
    w_DK[:, 4] = 0.0
    w_DK[:, 5] *= 1e-4  # ‖w‖ comparable to √eps: the gate and the deficit are far from 0 and 1
    b_K = rng.uniform(-3.0, 3.0, 9)
    b_K[:2] = 0.0
    ref_BK = _np_fgg_logits(x_s_BD, w_DK, b_K, c)
    assert (ref_BK > 0).any() and (ref_BK < 0).any()
    x_BA = _lift(jnp.asarray(x_s_BD), c)
    for form in ("direct", "combined"):
        got_BK = np.asarray(_fgg_head(w_DK, b_K, form)(x_BA, c))
        np.testing.assert_allclose(got_BK, ref_BK, rtol=1e-10, atol=1e-11 / np.sqrt(c), err_msg=form)


@pytest.mark.parametrize("c", [0.1, 1.0])
@pytest.mark.parametrize("form", ["direct", "combined"])
def test_fgg_far_point_near_a_hyperplane_with_a_large_offset(form, c):
    """Regression input of the FGG head: scaled radius 10, ``beta = 4``, within scaled distance 2 of the hyperplane.

    Measured on CPU (width 512): the direct form 0.24 off at ``c = 1`` (0.61 at ``c = 0.1``), the
    combined form 1.0e-4 (8.1e-4). Reference: the float64 head on the stored float32 ``x_s``, ``w`` and
    ``b``, with the time coordinate rebuilt in float64 (the combined form, like the FHCNN one, reads
    the point through the sheet; the stored float32 time coordinate is off it by its own rounding,
    which the direct form multiplies by ``sinh(beta)``).
    """
    a, rho, dim = 10.0, 4.0, 64
    rng = np.random.default_rng(7)
    zh_D, _, _ = _hyperplane(rng, rho, c, dim)
    x_BA = _near_hyperplane(rng, zh_D, a, rho, c, 1024)
    w_DK = zh_D[:, None].astype(np.float32)
    b_K = _fgg_bias([rho], w_DK, c).astype(np.float32)
    ref_BK = _np_fgg_logits(np.asarray(x_BA)[:, 1:], w_DK, b_K, np.float64(np.float32(c)))
    assert float(np.max(np.abs(ref_BK))) <= (2.0 + 1e-3) / np.sqrt(c)  # the inputs are where they are meant to be
    head = _fgg_head(w_DK, b_K, form, param_dtype=F32)
    got_BK = jax.jit(lambda x: head(x, c))(jnp.asarray(x_BA))
    assert got_BK.dtype == F32
    err = float(np.max(np.abs(np.asarray(got_BK, np.float64) - ref_BK)))
    if form == "direct":
        assert err > 1e-2, f"the direct form is expected to fail on this input, error {err:.2e}"
    else:
        assert err < 2e-3, f"{form}: error {err:.2e}"


def test_fgg_float64_parameters_with_float32_input():
    """Parameters stored in float64, input in float32: the per-class quantities are built in float64 and
    rounded once, the logits are float32 and at the float32 head's accuracy on the regression input."""
    a, rho, c, dim = 10.0, 4.0, 1.0, 64
    rng = np.random.default_rng(7)
    zh_D, _, _ = _hyperplane(rng, rho, c, dim)
    x_BA = _near_hyperplane(rng, zh_D, a, rho, c, 256)
    w_DK = zh_D[:, None]
    b_K = _fgg_bias([rho], w_DK, c)
    ref_BK = _np_fgg_logits(np.asarray(x_BA)[:, 1:], w_DK, b_K, c)
    got_BK = _fgg_head(w_DK, b_K, "combined", param_dtype=F64)(jnp.asarray(x_BA), c)
    assert got_BK.dtype == F32
    assert float(np.max(np.abs(np.asarray(got_BK, np.float64) - ref_BK))) < 2e-3


def _fgg_derivative_inputs(c: float):
    """The FHCNN derivative inputs on FGG parameters: columns 0 to 2 share ``e_0`` with ``beta`` > 0, = 0
    (``b = 0``) and < 0, columns 3 and 4 are generic."""
    x_s_BD, z_PD, _, w_BP = _derivative_inputs(c)
    w_DK = z_PD.T.copy()
    b_K = np.array([-0.7, 0.0, 0.9, -0.4, 1.2]) / np.sqrt(c)
    return x_s_BD, w_DK, b_K, w_BP


@pytest.mark.parametrize("form", ["combined", "direct"])
@pytest.mark.parametrize("c", [0.25, 1.0])
def test_fgg_gradients_match_central_differences(c, form):
    """``∂/∂x_s``, ``∂/∂w``, ``∂/∂b`` and ``∂/∂c`` at the special inputs (origin, ``q = 0``, both sides of
    the switch radius, ``beta = 0``), reverse and forward mode; the point is rebuilt on the sheet."""
    x_s_BD, w_DK, b_K, w_BP = _fgg_derivative_inputs(c)
    flat = _FlatFGG(x_s_BD, w_DK, b_K[:, None], c, w_BP)
    fn = flat.jax(form)
    g_fd_N = _fd_gradient(flat.numpy, flat.v_N, np.full(flat.v_N.size, 1e-6))
    v_N = jnp.asarray(flat.v_N)
    for mode, g_N in (("reverse", jax.grad(fn)(v_N)), ("forward", jax.jacfwd(fn)(v_N))):
        for name, block in flat.blocks().items():
            assert np.max(np.abs(g_fd_N[block])) > 1e-2, f"{name}: the oracle gradient is degenerate"
            np.testing.assert_allclose(
                np.asarray(g_N)[block], g_fd_N[block], rtol=1e-7, atol=1e-7, err_msg=f"{mode} d/d{name}"
            )


@pytest.mark.parametrize("c", [0.25, 1.0])
def test_fgg_all_second_derivative_blocks_match_central_differences(c):
    """The joint Hessian in ``(x_s, w, b, c)`` at the special inputs, the origin's mixed ``∂²/∂x_s∂c``
    included; forward over reverse and reverse over reverse. Oracle: second central differences, step 1e-4."""
    x_s_BD, w_DK, b_K, w_BP = _fgg_derivative_inputs(c)
    flat = _FlatFGG(x_s_BD, w_DK, b_K[:, None], c, w_BP)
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


def test_fgg_zero_and_short_kernel_columns_match_the_direct_form():
    """A zero kernel column and one with ``‖w‖ = 1e-5 < √eps``, both with a nonzero bias: value, gradient
    and Hessian in ``(x_s, w, b, c)``.

    The gate makes ``beta`` vanish quadratically at ``w = 0`` with a second derivative of order
    ``√c·b/eps^{3/2}``, and the combined form's chord carries the deficit ``eps/(‖w‖² + eps)``, which is
    1 at ``w = 0``: the two must reproduce the direct form there. Steps of 1e-9 in ``w`` (far below
    ``√eps`` and the short column), 1e-5 / 1e-4 elsewhere; only the two short columns enter the sum.
    The Hessian is also compared with the direct form's own (autodiff, float64).
    """
    c = 1.0
    x_s_BD = np.array([[2.0, -1.0, 0.5], [0.3, 1.4, -0.9], [0.0, 0.0, 0.0], [0.03, 0.02, -0.04]])
    w_DK = np.array([[0.0, 1e-5, 0.4], [0.0, -0.5e-5, -0.8], [0.0, 0.3e-5, 0.3]])
    b_K = np.array([0.8, -0.6, 0.5])
    flat = _FlatFGG(x_s_BD, w_DK, b_K[:, None], c, np.random.default_rng(5).uniform(0.5, 1.5, (4, 3)), columns=[0, 1])
    blocks = flat.blocks()
    fn, v_N = flat.jax(), jnp.asarray(flat.v_N)
    got_BK = np.asarray(_fgg_head(w_DK, b_K)(_lift(jnp.asarray(x_s_BD), c), c))
    np.testing.assert_allclose(got_BK, _np_fgg_logits(x_s_BD, w_DK, b_K, c), rtol=1e-10, atol=1e-14)
    h_N = np.full(flat.v_N.size, 1e-5)
    h_N[blocks["z"]] = 1e-9
    g_N, g_fd_N = np.asarray(jax.grad(fn)(v_N)), _fd_gradient(flat.numpy, flat.v_N, h_N)
    for name, block in blocks.items():
        scale = np.max(np.abs(g_fd_N[block]))
        assert scale > 0.0
        np.testing.assert_allclose(g_N[block], g_fd_N[block], rtol=1e-5, atol=1e-6 * scale, err_msg=name)
    H_fd = _fd_hessian(flat.numpy, flat.v_N, np.where(h_N == 1e-5, 1e-4, h_N))
    H_ref = np.asarray(jax.hessian(flat.jax("direct"))(v_N))
    H = np.asarray(jax.jacfwd(jax.grad(fn))(v_N))
    for a in blocks:
        for b in blocks:
            block_fd, block_ref = H_fd[blocks[a], blocks[b]], H_ref[blocks[a], blocks[b]]
            scale = np.max(np.abs(block_fd))
            assert scale > 0.0, f"{a}{b}: the oracle block is degenerate"
            block = H[blocks[a], blocks[b]]
            np.testing.assert_allclose(block, block_fd, rtol=1e-4, atol=1e-4 * scale, err_msg=f"fd {a}{b}")
            np.testing.assert_allclose(block, block_ref, rtol=1e-8, atol=1e-8 * scale, err_msg=f"direct {a}{b}")


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_fgg_non_finite_input_stays_non_finite(dtype):
    """``x₀ = ±inf``/NaN, ``x_s = inf``/NaN, ``w = inf``/NaN, ``b = NaN``, ``c = 0``/``inf``/NaN never give a finite logit.

    Exactly the poisoned rows or columns are non-finite, as in the direct form, and the clean cells
    keep the direct form's value.
    """
    x_s_BD = jnp.asarray(
        [[0.3, -0.2, 0.5], [1.0, 2.0, -0.5], [0.1, 0.0, 0.2], [0.4, 0.4, 0.1], [2.0, -1.5, 0.3], [0.02, 0.01, 0.0]], dtype
    )
    x_BA = _lift(x_s_BD, 1.0)
    w_DK = jnp.asarray([[0.5, 0.1, -0.3], [-0.2, 0.7, 0.4], [0.3, 0.3, 0.3]], dtype)
    b_K = jnp.asarray([0.4, 0.0, -0.6], dtype)
    clean_BK = np.asarray(_fgg_head(w_DK, b_K, "direct", param_dtype=dtype)(x_BA, 1.0), np.float64)
    tol = 64 * float(jnp.finfo(dtype).eps)

    def check(x, w, b, c, bad_rows=(), bad_cols=(), name=""):
        out_BK = np.asarray(_fgg_head(w, b, param_dtype=dtype)(x, c))
        direct_BK = np.asarray(_fgg_head(w, b, "direct", param_dtype=dtype)(x, c))
        bad_BK = np.zeros(out_BK.shape, bool)
        bad_BK[list(bad_rows), :] = True
        bad_BK[:, list(bad_cols)] = True
        assert not np.isfinite(out_BK[bad_BK]).any(), f"{name}: {out_BK}"
        assert not np.isfinite(direct_BK[bad_BK]).any(), f"{name} (direct): {direct_BK}"
        np.testing.assert_allclose(out_BK[~bad_BK], clean_BK[~bad_BK], rtol=tol, atol=tol, err_msg=name)

    poisoned = x_BA.at[0, 0].set(jnp.inf).at[1, 0].set(-jnp.inf).at[2, 0].set(jnp.nan)
    poisoned = poisoned.at[3, 2].set(jnp.inf).at[4, 1].set(jnp.nan)
    check(poisoned, w_DK, b_K, 1.0, bad_rows=range(5), name="x")
    check(x_BA, w_DK.at[1, 0].set(jnp.inf).at[0, 2].set(jnp.nan), b_K, 1.0, bad_cols=(0, 2), name="w")
    check(x_BA, w_DK, b_K.at[1].set(jnp.nan), 1.0, bad_cols=(1,), name="b")
    for c in (0.0, jnp.inf, jnp.nan):
        check(x_BA, w_DK, b_K, c, bad_rows=range(6), name=f"c={c}")


def test_fgg_compute_dtype_governs():
    """A float64 ``c`` with float32 input gives float32 logits equal to those of a float32 ``c``; a bfloat16
    input to the head computes in bfloat16 within 4 bfloat16 eps of the float32 head on the same input."""
    w_DK, b_K = jax.random.normal(jax.random.PRNGKey(3), (5, 4), F32), jnp.asarray([0.5, -0.3, 0.0, 1.0])
    head = _fgg_head(w_DK, b_K, param_dtype=F32)
    x_BA = _lift(jax.random.normal(jax.random.PRNGKey(2), (6, 5), F32) * 0.8, 1.0)
    out_BK = head(x_BA, np.float64(1.0))
    assert out_BK.dtype == F32
    assert np.array_equal(np.asarray(out_BK), np.asarray(head(x_BA, np.float32(1.0))))
    x16_BA = x_BA.astype(BF16)
    head32 = _fgg_head(head.kernel[...], head.bias[...], param_dtype=F32, dtype=F32)
    out16_BK, out32_BK = head(x16_BA, 1.0), head32(x16_BA, 1.0)
    assert out16_BK.dtype == BF16 and out32_BK.dtype == F32
    err = np.max(np.abs(np.asarray(out16_BK, np.float64) - np.asarray(out32_BK, np.float64)))
    assert err <= 4.0 * float(jnp.finfo(BF16).eps) * max(1.0, float(jnp.max(jnp.abs(out32_BK)))), err


_X64_BUILD_FGG = """
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
from hyperbolix.nn import HyperboloidFGGMLR

def build():
    rng = np.random.default_rng(4)
    c = 0.7
    x_s = rng.standard_normal((12, 9)).astype(np.float32) * np.float32(3.0)
    x_s[0] = 0.0
    x0 = np.sqrt(np.float32(1.0 / c) + np.sum(x_s**2, -1, keepdims=True, dtype=np.float32)).astype(np.float32)
    x = jnp.asarray(np.concatenate([x0, x_s], -1))
    out = {}
    for param_dtype in (jnp.float32, jnp.float64):
        head = HyperboloidFGGMLR(in_dim=10, out_dim=5, rngs=nnx.Rngs(1), score_form="combined", param_dtype=param_dtype)
        head.kernel[...] = head.kernel[...].at[:, 3].set(0.0)
        head.bias[...] = jnp.asarray(rng.uniform(-4.0, 4.0, 5), param_dtype)
        name = jnp.dtype(param_dtype).name
        out[f"head-{name}"] = head(x, c)
        out[f"head-{name}-jit"] = nnx.jit(lambda h, x: h(x, c))(head, x)
        grads = nnx.grad(lambda h: jnp.sum(jnp.cos(h(x, c))))(head)
        out[f"head-{name}-input-grad"] = jax.grad(lambda x: jnp.sum(jnp.cos(head(x, c))))(x)
        if param_dtype == jnp.float32:
            out[f"head-{name}-kernel-grad"] = grads["kernel"][...]
            out[f"head-{name}-bias-grad"] = grads["bias"][...]
    return out
"""


def test_fgg_same_float32_values_with_and_without_x64():
    """The combined FGG head, eager and jitted, and its gradients give the same float32 bits without x64.

    Float64 parameters are float32 under x64 off (with a warning), so for them only the float32 outputs
    are compared, not their parameter gradients.
    """
    code = (
        _X64_BUILD_FGG + "\nimport json\nwith jax.default_device(jax.devices('cpu')[0]):\n    values = build()\n"
        "print(json.dumps({k: [str(v.dtype), [float(t).hex() for t in np.asarray(v).ravel()]] for k, v in values.items()}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env={**os.environ, "JAX_ENABLE_X64": "0"}
    )
    assert proc.returncode == 0, proc.stderr
    reference = json.loads(proc.stdout.strip().splitlines()[-1])
    namespace: dict = {}
    exec(_X64_BUILD_FGG, namespace)
    with jax.default_device(jax.devices("cpu")[0]):
        values = namespace["build"]()
    names = [k for k in values if "float64" not in k]  # under x64 off float64 parameters are float32
    assert set(values) == set(reference) and names
    mismatched = []
    for name in names:
        ref_dtype, ref_hex = reference[name]
        assert ref_dtype == "float32" and values[name].dtype == F32, (name, ref_dtype, values[name].dtype)
        if not np.array_equal(np.asarray(values[name]).ravel(), np.float32([float.fromhex(h) for h in ref_hex])):
            mismatched.append(name)
    assert not mismatched, f"differ between x64 on and off: {mismatched}"
