"""The opt-in combined form of the Proper Velocity MLR score.

``ProperVelocity.compute_mlr`` evaluates ``(‖z‖/√c)·asinh(A)`` with
``A = cosh(rho)·√c·q - sinh(rho)·√(1 + c‖x‖²)``, ``rho = √c·r`` and ``q = ⟨x, z/‖z‖⟩``: the hyperboloid
score of the lift ``(x₀, x)``, ``x₀ = √(1/c + ‖x‖²)``. ``score_form="combined"`` hands the lift to the
hyperboloid's combined form, the adapter of the chart-independent core in ``_mlr_common``. The core's
own guards (sub-floor and zero normal rows, the sign at ``rho = 0``, the near-origin switch) are tested
thoroughly in ``test_hyperboloid_mlr_score_forms.py``; this file tests the PV adapter at its own special
points: the origin, ``q = 0``, both sides of the switch radius ``√c·‖x‖ = 0.1``, ``rho = 0`` and a
zero normal row.

Oracles: ``_np_scores``, the direct form written in NumPy float64 (the floor on ``‖z‖`` included),
and central finite differences of it, first and second order. PV points are unconstrained, so every
partial derivative is the direct form's, ``c`` included.

Dimension key:
  B: batch    P: hyperplanes (out_dim)    D: dim    N: flat parameters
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

from hyperbolix.manifolds import ProperVelocity
from hyperbolix.nn import PVMLR
from hyperbolix.utils.math_utils import safe_norm

BF16, F32, F64 = jnp.bfloat16, jnp.float32, jnp.float64
MIN_ENORM = 1e-15  # `compute_mlr`'s default `eps`, the floor on ‖z‖


def _np_scores(x_BD, z_PD, r_P1, c, min_enorm=MIN_ENORM) -> np.ndarray:
    """The direct form in NumPy float64."""
    x_BD, z_PD, r_P1 = (np.asarray(t, np.float64) for t in (x_BD, z_PD, r_P1))
    c = float(c)
    sqrt_c = np.sqrt(c)
    z_norm_1P = np.maximum(np.linalg.norm(z_PD, axis=-1), min_enorm)[None, :]
    rho_1P = sqrt_c * r_P1.T
    arg_BP = np.cosh(rho_1P) * sqrt_c * (x_BD @ z_PD.T) / z_norm_1P - np.sinh(rho_1P) * np.sqrt(
        1.0 + c * np.sum(x_BD**2, axis=-1, keepdims=True)
    )
    return z_norm_1P * np.arcsinh(arg_BP) / sqrt_c


def _scores(manifold, x_BD, z_PD, r_P1, c, form="combined"):
    return manifold.compute_mlr(x_BD, z_PD, r_P1, c, score_form=form)


def _near_hyperplane(rng, a: float, rho: float, c: float, dim: int, batch: int):
    """A unit normal, its offset ``rho/√c`` and float32 points at scaled radius ``a`` within scaled distance 2 of it."""
    zh_D = rng.standard_normal(dim)
    zh_D /= np.linalg.norm(zh_D)
    delta_B = np.concatenate([[0.0], rng.uniform(-2.0, 2.0, batch - 1)])
    cos_B = (np.sinh(delta_B) + np.sinh(rho) * np.cosh(a)) / (np.cosh(rho) * np.sinh(a))
    cos_B = cos_B[np.abs(cos_B) <= 1.0]
    u_BD = rng.standard_normal((cos_B.size, dim))
    u_BD -= (u_BD @ zh_D)[:, None] * zh_D
    u_BD /= np.linalg.norm(u_BD, axis=-1, keepdims=True)
    x_BD = (np.sinh(a) / np.sqrt(c)) * (cos_B[:, None] * zh_D + np.sqrt(1.0 - cos_B**2)[:, None] * u_BD)
    return x_BD.astype(np.float32), zh_D[None].astype(np.float32), np.array([[rho / np.sqrt(c)]], np.float32)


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
    """Pack ``(x, z, r, c)`` into one float64 vector, and the weighted score sum as a function of it."""

    def __init__(self, x_BD, z_PD, r_P1, c, w_BP, columns=None):
        self.shapes = [np.shape(x_BD), np.shape(z_PD), np.shape(r_P1), ()]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.v_N = np.concatenate([np.ravel(t).astype(np.float64) for t in (x_BD, z_PD, r_P1, [c])])
        self.w_BP = np.asarray(w_BP, np.float64)
        self.columns = columns

    def blocks(self):
        offsets = np.cumsum([0, *self.sizes])
        return {name: slice(offsets[i], offsets[i + 1]) for i, name in enumerate(("x", "z", "r", "c"))}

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
        x, z, r, c = self._unpack(v_N, np)
        return float(self._select(_np_scores(x, z, r, c), np))

    def jax(self, form="combined"):
        manifold = ProperVelocity(dtype=F64)

        def fn(v_N):
            x, z, r, c = self._unpack(v_N, jnp)
            return self._select(_scores(manifold, x, z, r, c, form), jnp)

        return fn


# --------------------------------------------------------------------------- #
# The keyword
# --------------------------------------------------------------------------- #
def test_unknown_score_form_raises():
    manifold = ProperVelocity(dtype=F32)
    x_BD, z_PD, r_P1 = jnp.ones((2, 3), F32), jnp.ones((4, 3), F32), jnp.zeros((4, 1), F32)
    for form in ("half_angle", "Combined", ""):
        with pytest.raises(ValueError, match="score_form"):
            manifold.compute_mlr(x_BD, z_PD, r_P1, 1.0, score_form=form)
    with pytest.raises(ValueError, match="score_form"):
        jax.jit(lambda x: manifold.compute_mlr(x, z_PD, r_P1, 1.0, score_form="polar"))(x_BD)
    for input_space in ("manifold", "tangent"):
        with pytest.raises(ValueError, match="score_form"):
            PVMLR(in_dim=3, out_dim=4, input_space=input_space, rngs=nnx.Rngs(0), score_form="horocycle")


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_default_score_form_is_direct(dtype):
    """Leaving the keyword out, naming the default and the head's default give the same bits."""
    manifold = ProperVelocity(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(0), 3)
    x_BD = jax.random.normal(k_x, (5, 6), dtype) * 2.0
    z_PD, r_P1 = jax.random.normal(k_z, (4, 6), dtype), jax.random.normal(k_r, (4, 1), dtype)
    default_BP = manifold.compute_mlr(x_BD, z_PD, r_P1, 0.7)
    assert np.array_equal(np.asarray(default_BP), np.asarray(_scores(manifold, x_BD, z_PD, r_P1, 0.7, "direct")))
    layer = PVMLR(in_dim=6, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), param_dtype=dtype)
    assert layer.score_form == "direct"
    assert np.array_equal(
        np.asarray(layer(x_BD, 0.7)), np.asarray(manifold.compute_mlr(x_BD, layer.kernel[...], layer.bias[...], 0.7))
    )


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("c", [0.1, 1.0, 2.5])
def test_combined_equals_the_direct_form_in_float64(c):
    """Random points at scaled radius up to 8, both signs of ``q``, offsets of both signs and exactly zero,
    the origin, a point inside the switch radius and an all-zero normal row."""
    manifold = ProperVelocity(dtype=F64)
    rng = np.random.default_rng(int(10 * c))
    x_BD = rng.standard_normal((64, 7))
    x_BD *= (np.sinh(rng.uniform(0.0, 8.0, (64, 1))) / np.sqrt(c)) / np.linalg.norm(x_BD, axis=-1, keepdims=True)
    x_BD[0] = 0.0
    x_BD[1] = np.array([0.05, 0.0, -0.02, 0.0, 0.0, 0.01, 0.0]) / np.sqrt(c)
    z_PD = rng.standard_normal((9, 7)) * rng.uniform(0.1, 3.0, (9, 1))
    z_PD[4] = 0.0
    r_P1 = rng.uniform(-4.0, 4.0, (9, 1)) / np.sqrt(c)
    r_P1[:2] = 0.0
    ref_BP = _np_scores(x_BD, z_PD, r_P1, c)
    assert (ref_BP > 0).any() and (ref_BP < 0).any()
    for form in ("direct", "combined"):
        got_BP = np.asarray(_scores(manifold, jnp.asarray(x_BD), jnp.asarray(z_PD), jnp.asarray(r_P1), c, form))
        np.testing.assert_allclose(got_BP, ref_BP, rtol=1e-10, atol=1e-11 / np.sqrt(c), err_msg=form)


@pytest.mark.parametrize("c", [0.1, 1.0])
@pytest.mark.parametrize("form", ["direct", "combined"])
def test_far_point_near_a_hyperplane_with_a_large_offset(form, c):
    """Regression input: scaled radius 10, offset 4, within scaled distance 2 of the hyperplane, float32.

    Measured on CPU (width 512): the direct form 0.10 off at ``c = 1`` (0.21 at ``c = 0.1``), the
    combined form 8.4e-5 (2.8e-4). Reference: the float64 direct form on the stored float32 values.
    """
    rng = np.random.default_rng(7)
    x_BD, z_PD, r_P1 = _near_hyperplane(rng, 10.0, 4.0, c, 64, 1024)
    ref_BP = _np_scores(x_BD, z_PD, r_P1, np.float64(np.float32(c)))
    assert float(np.max(np.abs(ref_BP))) <= (2.0 + 1e-6) / np.sqrt(c)  # the inputs are where they are meant to be
    got_BP = jax.jit(lambda x: _scores(ProperVelocity(dtype=F32), x, z_PD, r_P1, c, form))(x_BD)
    assert got_BP.dtype == F32
    err = float(np.max(np.abs(np.asarray(got_BP, np.float64) - ref_BP)))
    if form == "direct":
        assert err > 1e-2, f"the direct form is expected to fail on this input, error {err:.2e}"
    else:
        assert err < 1e-3, f"{form}: error {err:.2e}"


def test_float32_gradient_of_a_far_point_with_a_large_offset():
    """Float32 against float64 gradients at the regression input, relative to the largest float64 entry."""
    rng = np.random.default_rng(7)
    x_BD, z_PD, r_P1 = _near_hyperplane(rng, 10.0, 4.0, 1.0, 64, 256)

    def grads(dtype, form):
        manifold = ProperVelocity(dtype=dtype)

        def fn(x, z, r):
            return jnp.sum(_scores(manifold, x, z, r, 1.0, form))

        args = (jnp.asarray(t, dtype) for t in (x_BD, z_PD, r_P1))
        return [np.asarray(g, np.float64) for g in jax.jit(jax.grad(fn, argnums=(0, 1, 2)))(*args)]

    ref = grads(F64, "direct")
    errs = [float(np.max(np.abs(g - e)) / np.max(np.abs(e))) for g, e in zip(grads(F32, "combined"), ref, strict=True)]
    assert max(errs) < 1e-3, f"relative gradient errors (x, z, r) {errs}"
    errs_direct = [float(np.max(np.abs(g - e)) / np.max(np.abs(e))) for g, e in zip(grads(F32, "direct"), ref, strict=True)]
    assert errs_direct[0] > 10.0 * errs[0], f"direct {errs_direct}, combined {errs}"


# --------------------------------------------------------------------------- #
# Derivatives against central finite differences
# --------------------------------------------------------------------------- #
def _derivative_inputs(c: float):
    """Points and hyperplanes that put the PV adapter's special cases in one batch.

    Classes 0 to 2 share the direction ``e_0`` with offsets ``rho`` > 0, = 0 and < 0; class 3 is
    generic, class 4 another generic one with a negative offset. Rows: the origin; parallel and
    antiparallel to ``e_0``; orthogonal to it (``q = 0``); two generic rows; one near the origin; one at
    exactly the switch radius ``√c·‖x‖ = 0.1``; and one at the next float64 above it.
    """
    x_BD = np.array(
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
    assert float(np.sqrt(np.float64(c)) * safe_norm(jnp.asarray(x_BD[7]))) == 0.1  # exactly on the switch
    assert float(np.sqrt(np.float64(c)) * safe_norm(jnp.asarray(x_BD[8]))) == np.nextafter(0.1, 1.0)
    return x_BD, z_PD, r_P1, w_BP


@pytest.mark.parametrize("form", ["combined", "direct"])
@pytest.mark.parametrize("c", [0.25, 1.0])
def test_gradients_match_central_differences(c, form):
    """``∂/∂x``, ``∂/∂z``, ``∂/∂r`` and ``∂/∂c`` at the special inputs, reverse and forward mode."""
    x_BD, z_PD, r_P1, w_BP = _derivative_inputs(c)
    flat = _Flat(x_BD, z_PD, r_P1, c, w_BP)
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
def test_all_second_derivative_blocks_match_central_differences(c):
    """The joint Hessian in ``(x, z, r, c)``, forward over reverse and reverse over reverse, block by block.

    The inputs hold the origin (its mixed ``∂²/∂x∂c`` included), ``q = 0``, ``r = 0`` and both sides of
    the switch radius. Oracle: second central differences of the NumPy direct form, step 1e-4.
    """
    x_BD, z_PD, r_P1, w_BP = _derivative_inputs(c)
    flat = _Flat(x_BD, z_PD, r_P1, c, w_BP)
    H_fd = _fd_hessian(flat.numpy, flat.v_N, np.full(flat.v_N.size, 1e-4))
    scale = np.max(np.abs(H_fd))
    fn, v_N = flat.jax(), jnp.asarray(flat.v_N)
    names = list(flat.blocks())
    # At the origin the input gradient is ``z`` at every ``c``, so its mixed ``∂²/∂x∂c`` is 0: the block
    # is non-degenerate through the other rows, and the origin row's zeros are checked to ``atol``.
    for outer in (jax.jacfwd, jax.jacrev):
        H = np.asarray(outer(jax.grad(fn))(v_N))
        for i, a in enumerate(names):
            for b in names[i:]:
                block, block_fd = H[flat.blocks()[a], flat.blocks()[b]], H_fd[flat.blocks()[a], flat.blocks()[b]]
                assert np.max(np.abs(block_fd)) > 1e-2, f"{a}{b}: the oracle block is degenerate"
                np.testing.assert_allclose(block, block_fd, rtol=1e-5, atol=2e-6 * scale, err_msg=f"{outer.__name__} {a}{b}")


def test_zero_normal_row_matches_the_direct_form():
    """A zero row and a row below the floor ``min_enorm``: value, gradient and Hessian in ``(x, z, r, c)``.

    Steps of 1e-19 in ``z`` (they stay below the floor) and 1e-5 / 1e-4 elsewhere; only the two sub-floor
    columns enter the sum, so their size (1e-15) is not lost to the others.
    """
    x_BD = np.array([[2.0, -1.0, 0.5], [0.3, 1.4, -0.9], [0.0, 0.0, 0.0], [0.03, 0.02, -0.04]])
    z_PD = np.array([[0.0, 0.0, 0.0], [5e-16, -3e-16, 1e-16], [0.4, -0.8, 0.3]])
    r_P1 = np.array([[1.0], [-0.6], [0.5]])
    flat = _Flat(x_BD, z_PD, r_P1, 1.0, np.random.default_rng(5).uniform(0.5, 1.5, (4, 3)), columns=[0, 1])
    blocks = flat.blocks()
    h_N = np.full(flat.v_N.size, 1e-5)
    h_N[blocks["z"]] = 1e-19
    fn, v_N = flat.jax(), jnp.asarray(flat.v_N)
    got_BP = np.asarray(_scores(ProperVelocity(dtype=F64), jnp.asarray(x_BD), jnp.asarray(z_PD), jnp.asarray(r_P1), 1.0))
    np.testing.assert_allclose(got_BP, _np_scores(x_BD, z_PD, r_P1, 1.0), rtol=1e-12, atol=0.0)
    g_N, g_fd_N = np.asarray(jax.grad(fn)(v_N)), _fd_gradient(flat.numpy, flat.v_N, h_N)
    for name, block in blocks.items():
        scale = np.max(np.abs(g_fd_N[block]))
        assert scale > 0.0
        np.testing.assert_allclose(g_N[block], g_fd_N[block], rtol=1e-6, atol=1e-6 * scale, err_msg=name)
    H_fd = _fd_hessian(flat.numpy, flat.v_N, np.where(h_N == 1e-5, 1e-4, h_N))
    H = np.asarray(jax.jacfwd(jax.grad(fn))(v_N))
    for a in blocks:
        for b in blocks:
            block_fd = H_fd[blocks[a], blocks[b]]
            scale = np.max(np.abs(block_fd))
            assert scale > 0.0, f"{a}{b}: the oracle block is degenerate"
            np.testing.assert_allclose(H[blocks[a], blocks[b]], block_fd, rtol=1e-5, atol=1e-5 * scale, err_msg=f"{a}{b}")


# --------------------------------------------------------------------------- #
# Non-finite input, dtypes and x64
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_non_finite_input_stays_non_finite(dtype):
    """``x = inf``/NaN, ``z = inf``/NaN, ``r = NaN``, ``c = 0``/``inf``/NaN never give a finite score.

    Exactly the poisoned rows or columns are non-finite, and the clean cells keep the direct form's value.
    """
    manifold = ProperVelocity(dtype=dtype)
    x_BD = jnp.asarray([[0.3, -0.2, 0.5], [1.0, 2.0, -0.5], [0.1, 0.0, 0.2], [0.02, 0.01, 0.0], [5.0, -4.0, 1.0]], dtype)
    z_PD = jnp.asarray([[0.5, 0.1, -0.3], [-0.2, 0.7, 0.4], [0.3, 0.3, 0.3]], dtype)
    r_P1 = jnp.asarray([[0.4], [0.0], [-0.6]], dtype)
    clean_BP = np.asarray(manifold.compute_mlr(x_BD, z_PD, r_P1, 1.0), np.float64)
    tol = 64 * float(jnp.finfo(dtype).eps)

    def check(x, z, r, c, bad_rows=(), bad_cols=(), name=""):
        out_BP = np.asarray(_scores(manifold, x, z, r, c))
        bad_BP = np.zeros(out_BP.shape, bool)
        bad_BP[list(bad_rows), :] = True
        bad_BP[:, list(bad_cols)] = True
        assert not np.isfinite(out_BP[bad_BP]).any(), f"{name}: {out_BP}"
        np.testing.assert_allclose(out_BP[~bad_BP], clean_BP[~bad_BP], rtol=tol, atol=tol, err_msg=name)

    check(
        x_BD.at[0, 1].set(jnp.inf).at[1, 0].set(-jnp.inf).at[2, 2].set(jnp.nan), z_PD, r_P1, 1.0, bad_rows=(0, 1, 2), name="x"
    )
    check(x_BD, z_PD.at[0, 1].set(jnp.inf).at[2, 0].set(jnp.nan), r_P1, 1.0, bad_cols=(0, 2), name="z")
    check(x_BD, z_PD, r_P1.at[1, 0].set(jnp.nan), 1.0, bad_cols=(1,), name="r")
    for c in (0.0, jnp.inf, jnp.nan):
        check(x_BD, z_PD, r_P1, c, bad_rows=range(5), name=f"c={c}")


def test_manifold_dtype_governs():
    """bfloat16 points, float64 normals and a float64 ``c`` on a float32 manifold compute in float32.

    The scores and the gradient are those of the same call on arguments cast to float32 beforehand.
    A bfloat16 input to the head, whose default computes in the input's dtype, gives bfloat16 scores
    within 4 bfloat16 eps of the float32 head on the same input.
    """
    manifold = ProperVelocity(dtype=F32)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(2), 3)
    x16_BD = (jax.random.normal(k_x, (6, 5), F32) * 0.4).astype(BF16)
    z64_PD, r64_P1 = jax.random.normal(k_z, (4, 5), F64), jax.random.normal(k_r, (4, 1), F64) * 0.5
    kwargs = {"score_form": "combined"}

    out_BP = manifold.compute_mlr(x16_BD, z64_PD, r64_P1, np.float64(1.0), **kwargs)
    cast_BP = manifold.compute_mlr(x16_BD.astype(F32), z64_PD.astype(F32), r64_P1.astype(F32), 1.0, **kwargs)
    assert out_BP.dtype == F32
    assert np.array_equal(np.asarray(out_BP), np.asarray(cast_BP))
    g16_BD = jax.grad(lambda x: jnp.sum(manifold.compute_mlr(x, z64_PD, r64_P1, np.float64(1.0), **kwargs)))(x16_BD)
    g32_BD = jax.grad(lambda x: jnp.sum(manifold.compute_mlr(x, z64_PD.astype(F32), r64_P1.astype(F32), 1.0, **kwargs)))(
        x16_BD.astype(F32)
    )
    assert g16_BD.dtype == BF16 and bool(jnp.isfinite(g16_BD).all())
    assert np.array_equal(np.asarray(g16_BD), np.asarray(g32_BD.astype(BF16)))

    head16, head32 = (
        PVMLR(in_dim=5, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), dtype=dt, **kwargs) for dt in (None, F32)
    )
    for head in (head16, head32):
        head.kernel[...] = head.kernel[...] * 100.0  # row norms of order 1
    out16_BP, out32_BP = head16(x16_BD, 1.0), head32(x16_BD, 1.0)
    assert out16_BP.dtype == BF16 and out32_BP.dtype == F32
    err = np.max(np.abs(np.asarray(out16_BP, np.float64) - np.asarray(out32_BP, np.float64)))
    assert err <= 4.0 * float(jnp.finfo(BF16).eps) * max(1.0, float(jnp.max(jnp.abs(out32_BP)))), err


_X64_BUILD = """
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
from hyperbolix.manifolds import ProperVelocity
from hyperbolix.nn import PVMLR

def build():
    rng = np.random.default_rng(4)
    c = 0.7
    x = rng.standard_normal((12, 9)).astype(np.float32) * np.float32(30.0)
    x[0] = 0.0
    x[1] = np.float32(0.01)
    x = jnp.asarray(x)
    z = jnp.asarray(rng.standard_normal((7, 9)).astype(np.float32)).at[3].set(0.0)
    r = jnp.asarray(rng.uniform(-4.0, 4.0, (7, 1)).astype(np.float32))
    m = ProperVelocity(dtype=jnp.float32)
    out = {}
    f = lambda x, z, r: m.compute_mlr(x, z, r, c, score_form="combined")
    out["scores"] = f(x, z, r)
    out["scores-jit"] = jax.jit(f)(x, z, r)
    for i, g in enumerate(jax.grad(lambda x, z, r: jnp.sum(jnp.sin(f(x, z, r))), argnums=(0, 1, 2))(x, z, r)):
        out[f"grad{i}"] = g
    for space in ("manifold", "tangent"):
        head = PVMLR(in_dim=9, out_dim=5, input_space=space, rngs=nnx.Rngs(1), score_form="combined")
        out[f"head-{space}"] = head(x, c)
        grads = nnx.grad(lambda h: jnp.sum(jnp.cos(h(x, c))))(head)
        out[f"head-{space}-kernel-grad"] = grads["kernel"][...]
        out[f"head-{space}-bias-grad"] = grads["bias"][...]
    return out
"""


def test_same_float32_values_with_and_without_x64():
    """The combined form, eager and jitted, its gradients and the head give the same float32 bits without x64."""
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

    The batch holds the zero vector (the origin, a zero-initialised or padded input); with
    ``input_space="tangent"`` the head scores ``expmap_0`` of it, as the direct head does.
    """
    c, in_dim, out_dim = 0.7, 6, 5
    v_BD = (jax.random.normal(jax.random.PRNGKey(4), (7, in_dim), F64) * 2.0).at[0].set(0.0)

    def build(**kwargs):
        layer = PVMLR(in_dim=in_dim, out_dim=out_dim, input_space=input_space, rngs=nnx.Rngs(0), param_dtype=F64, **kwargs)
        layer.kernel[...] = layer.kernel[...] * 100.0  # row norms of order 1
        layer.bias[...] = jnp.linspace(-1.5, 1.5, out_dim, dtype=F64)[:, None]
        return layer

    def loss(layer, v):
        return jnp.sum(jnp.cos(layer(v, c)))

    ref, new = build(), build(score_form="combined")
    assert new.score_form == "combined"
    np.testing.assert_allclose(np.asarray(nnx.jit(loss)(new, v_BD)), np.asarray(loss(ref, v_BD)), rtol=1e-12)
    g_ref, gv_ref = nnx.grad(loss, argnums=(0, 1))(ref, v_BD)
    g_new, gv_new = nnx.jit(nnx.grad(loss, argnums=(0, 1)))(new, v_BD)
    assert float(jnp.max(jnp.abs(gv_ref[0]))) > 1e-3  # the origin row has a gradient to match
    np.testing.assert_allclose(np.asarray(gv_new), np.asarray(gv_ref), rtol=1e-10, atol=1e-11)
    for name in ("kernel", "bias"):
        np.testing.assert_allclose(np.asarray(g_new[name][...]), np.asarray(g_ref[name][...]), rtol=1e-10, atol=1e-11)
