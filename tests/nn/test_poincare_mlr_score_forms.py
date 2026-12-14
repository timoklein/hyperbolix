"""The opt-in combined form of the Poincaré++ (HNN++) MLR score, ball input.

``Poincare.compute_mlr_pp`` evaluates ``2‖z‖·asinh(A)/√c`` with ``A = Q·cosh(d) - (λ - 1)·sinh(d)``,
``Q = √c·λ·⟨x, ẑ⟩``, ``λ = 2/(1 - c‖x‖²)`` and the scaled offset ``d = 2√c·r``. ``score_form="combined"``
evaluates ``A = e^{-|d|}·Q - sinh(d)·w`` with ``w = (λ - 1) - sign(d)·Q`` in chord form,
``(λ/2)·((1 - u)² + u·‖x/‖x‖ - sign(d)·ẑ‖²)``, ``u = √c‖x‖``: the Poincaré adapter of the
chart-independent core in ``_mlr_common``. The core's own guards are tested thoroughly in
``test_hyperboloid_mlr_score_forms.py``; this file tests the adapter at its own special points: the
origin, ``q = 0``, both sides of the switch ``√c·‖x‖ = 0.1``, ``d = 0``, a zero normal row and points
on the ball's float32 and float64 ceiling.

Oracles: ``_np_scores``, the direct form written in NumPy float64 with the unfloored conformal factor,
and central finite differences of it. Inside the ball every partial derivative is the direct form's,
``c`` included.

Dimension key:
  B: batch    P: hyperplanes (out_dim)    D: dim    N: flat parameters
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Poincare
from hyperbolix.manifolds.poincare import _compute_mlr_pp_tangent, _compute_mlr_pp_tangent_combined
from hyperbolix.nn import PoincarePPMLR
from hyperbolix.utils.math_utils import safe_norm

BF16, F32, F64 = jnp.bfloat16, jnp.float32, jnp.float64
EPS32 = float(np.finfo(np.float32).eps)
MIN_ENORM = 1e-15  # `compute_mlr_pp`'s default `eps`, the floor on ‖z‖


def _np_scores(x_BD, z_PD, r_P1, c, min_enorm=MIN_ENORM) -> np.ndarray:
    """The direct form in NumPy float64, ``λ = 2/(1 - c‖x‖²)`` without a floor (points inside the ball)."""
    x_BD, z_PD, r_P1 = (np.asarray(t, np.float64) for t in (x_BD, z_PD, r_P1))
    c = float(c)
    sqrt_c = np.sqrt(c)
    z_norm_1P = np.maximum(np.linalg.norm(z_PD, axis=-1), min_enorm)[None, :]
    lam_B1 = 2.0 / (1.0 - c * np.sum(x_BD**2, axis=-1, keepdims=True))
    d_1P = 2.0 * sqrt_c * r_P1.T
    arg_BP = sqrt_c * lam_B1 * (x_BD @ z_PD.T) / z_norm_1P * np.cosh(d_1P) - (lam_B1 - 1.0) * np.sinh(d_1P)
    return 2.0 * z_norm_1P * np.arcsinh(arg_BP) / sqrt_c


def _scores(manifold, x_BD, z_PD, r_P1, c, form="combined"):
    return manifold.compute_mlr_pp(x_BD, z_PD, r_P1, c, score_form=form)


def _ball(direction_BD: np.ndarray, a_B1, c: float) -> np.ndarray:
    """Ball points at scaled radius ``a`` (``√c‖x‖ = tanh(a/2)``) along unit directions, float64."""
    return np.tanh(np.asarray(a_B1) / 2.0) / np.sqrt(c) * direction_BD


def _near_hyperplane(rng, a: float, rho: float, c: float, dim: int, batch: int):
    """A unit normal, its offset ``r = rho/(2√c)`` and float32 points at scaled radius ``a`` within scaled
    distance 2 of it, projected as a layer would hand them over."""
    zh_D = rng.standard_normal(dim)
    zh_D /= np.linalg.norm(zh_D)
    delta_B = np.concatenate([[0.0], rng.uniform(-2.0, 2.0, batch - 1)])
    cos_B = (np.sinh(delta_B) + np.sinh(rho) * np.cosh(a)) / (np.cosh(rho) * np.sinh(a))
    cos_B = cos_B[np.abs(cos_B) <= 1.0]
    u_BD = rng.standard_normal((cos_B.size, dim))
    u_BD -= (u_BD @ zh_D)[:, None] * zh_D
    u_BD /= np.linalg.norm(u_BD, axis=-1, keepdims=True)
    x_BD = _ball(cos_B[:, None] * zh_D + np.sqrt(1.0 - cos_B**2)[:, None] * u_BD, a, c).astype(np.float32)
    x_BD = np.asarray(jax.vmap(Poincare(dtype=F32).proj, in_axes=(0, None))(x_BD, c))
    return x_BD, zh_D[None].astype(np.float32), np.array([[rho / (2.0 * np.sqrt(c))]], np.float32)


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
        manifold = Poincare(dtype=F64)

        def fn(v_N):
            x, z, r, c = self._unpack(v_N, jnp)
            return self._select(_scores(manifold, x, z, r, c, form), jnp)

        return fn


# --------------------------------------------------------------------------- #
# The keyword
# --------------------------------------------------------------------------- #
def test_unknown_score_form_raises():
    manifold = Poincare(dtype=F32)
    x_BD, z_PD, r_P1 = jnp.full((2, 3), 0.1, F32), jnp.ones((4, 3), F32), jnp.zeros((4, 1), F32)
    for form in ("half_angle", "Combined", ""):
        with pytest.raises(ValueError, match="score_form"):
            manifold.compute_mlr_pp(x_BD, z_PD, r_P1, 1.0, score_form=form)
    with pytest.raises(ValueError, match="score_form"):
        jax.jit(lambda x: manifold.compute_mlr_pp(x, z_PD, r_P1, 1.0, score_form="polar"))(x_BD)
    for input_space in ("manifold", "tangent"):
        with pytest.raises(ValueError, match="score_form"):
            PoincarePPMLR(in_dim=3, out_dim=4, input_space=input_space, rngs=nnx.Rngs(0), score_form="horocycle")


def test_tangent_input_takes_the_tangent_combined_form():
    """With tangent input the layer scores with ``_compute_mlr_pp_tangent_combined`` (bit for bit), never a silent
    fallback to the direct form; the tangent path's own tests are in ``test_poincare_mlr_tangent_score_forms.py``."""
    v_BD = jnp.asarray(np.random.default_rng(5).standard_normal((6, 3)) * 4.0, F32)
    outs = {}
    for form in ("direct", "combined"):
        head = PoincarePPMLR(in_dim=3, out_dim=4, input_space="tangent", rngs=nnx.Rngs(0), score_form=form)
        head.bias[...] = jnp.asarray([[1.5], [-2.0], [0.0], [3.0]], F32)
        outs[form] = head(v_BD, 1.0)
        expected = {"direct": _compute_mlr_pp_tangent, "combined": _compute_mlr_pp_tangent_combined}[form](
            v_BD, head.kernel[...], head.bias[...], 1.0
        )
        assert np.array_equal(np.asarray(outs[form]), np.asarray(expected)), form
    assert not np.array_equal(np.asarray(outs["direct"]), np.asarray(outs["combined"]))


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_default_score_form_is_direct(dtype):
    """Leaving the keyword out, naming the default and the head's default give the same bits."""
    manifold = Poincare(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(0), 3)
    x_BD = jax.random.normal(k_x, (5, 6), dtype) * 0.2
    z_PD, r_P1 = jax.random.normal(k_z, (4, 6), dtype), jax.random.normal(k_r, (4, 1), dtype)
    default_BP = manifold.compute_mlr_pp(x_BD, z_PD, r_P1, 0.7)
    assert np.array_equal(np.asarray(default_BP), np.asarray(_scores(manifold, x_BD, z_PD, r_P1, 0.7, "direct")))
    layer = PoincarePPMLR(in_dim=6, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), param_dtype=dtype)
    assert layer.score_form == "direct"
    assert np.array_equal(
        np.asarray(layer(x_BD, 0.7)), np.asarray(manifold.compute_mlr_pp(x_BD, layer.kernel[...], layer.bias[...], 0.7))
    )


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("c", [0.1, 1.0, 2.5])
def test_combined_equals_the_direct_form_in_float64(c):
    """Random points at scaled radius up to 12, both signs of ``q``, offsets of both signs and exactly zero,
    the origin, a point inside the switch radius and an all-zero normal row."""
    manifold = Poincare(dtype=F64)
    rng = np.random.default_rng(int(10 * c))
    dir_BD = rng.standard_normal((64, 7))
    dir_BD /= np.linalg.norm(dir_BD, axis=-1, keepdims=True)
    x_BD = _ball(dir_BD, rng.uniform(0.0, 12.0, (64, 1)), c)
    x_BD[0] = 0.0
    x_BD[1] = np.array([0.05, 0.0, -0.02, 0.0, 0.0, 0.01, 0.0]) / np.sqrt(c)
    z_PD = rng.standard_normal((9, 7)) * rng.uniform(0.1, 3.0, (9, 1))
    z_PD[4] = 0.0
    r_P1 = rng.uniform(-2.0, 2.0, (9, 1)) / np.sqrt(c)
    r_P1[:2] = 0.0
    ref_BP = _np_scores(x_BD, z_PD, r_P1, c)
    assert (ref_BP > 0).any() and (ref_BP < 0).any()
    for form in ("direct", "combined"):
        got_BP = np.asarray(_scores(manifold, jnp.asarray(x_BD), jnp.asarray(z_PD), jnp.asarray(r_P1), c, form))
        # the stored ball point at scaled radius 12 is known to float64 eps·e^12/4: 1.8e-11 relative in λ
        np.testing.assert_allclose(got_BP, ref_BP, rtol=1e-9, atol=1e-10 / np.sqrt(c), err_msg=form)


@pytest.mark.parametrize("c", [0.1, 1.0, 50.0])
def test_points_on_the_ball_ceiling(c):
    """Points ``proj`` puts on the cap: scaled radius 12.65 in float32, 27.73 in float64.

    The conformal factor's floor is inactive there (``λ`` equals the unfloored ``2/(1 - c‖x‖²)`` bit for
    bit), so in float64 the combined form gives the direct form's value and gradient on the stored
    point (generic hyperplanes, ``|d| ≤ 3``, where the direct form does not cancel). In float32, for
    each point and the hyperplane through its own direction at scaled offset ``12.65 - 1`` (scaled
    distance 1), the combined form stays within 2 times the direct form's error at offset 0, the
    chart's own error (about 1e-2 there), while the direct form is off by more than 1.
    """
    rng = np.random.default_rng(int(10 * c))
    dir_BD = rng.standard_normal((32, 8))
    dir_BD /= np.linalg.norm(dir_BD, axis=-1, keepdims=True)
    cap = {}
    for dtype in (F32, F64):
        manifold = Poincare(dtype=dtype)
        x_BD = jax.vmap(manifold.proj, in_axes=(0, None))(jnp.asarray(dir_BD * 2.0 / np.sqrt(c), dtype), c)
        c_arr = jnp.asarray(c, dtype)
        unfloored_B1 = 2.0 / (1.0 - c_arr * jnp.sum(x_BD**2, axis=-1, keepdims=True))
        assert np.array_equal(np.asarray(manifold.conformal_factor(x_BD, c)), np.asarray(unfloored_B1))
        cap[dtype] = np.asarray(x_BD)

    m64 = Poincare(dtype=F64)
    x64_BD = jnp.asarray(cap[F64])
    assert float(np.max(2.0 * np.arctanh(np.sqrt(c) * np.linalg.norm(cap[F64], axis=-1)))) > 27.7
    z64_PD = jnp.asarray(rng.standard_normal((4, 8)))
    r64_P1 = jnp.asarray([[0.0], [1.5], [-1.0], [0.4]]) / np.sqrt(c)

    def total(x, form):
        return jnp.sum(jnp.sin(_scores(m64, x, z64_PD, r64_P1, c, form)))

    np.testing.assert_allclose(
        np.asarray(_scores(m64, x64_BD, z64_PD, r64_P1, c)),
        np.asarray(_scores(m64, x64_BD, z64_PD, r64_P1, c, "direct")),
        rtol=1e-12,
    )
    g_direct, g_combined = (np.asarray(jax.grad(total)(x64_BD, form)) for form in ("direct", "combined"))
    np.testing.assert_allclose(g_combined, g_direct, rtol=1e-8, atol=1e-8 * np.max(np.abs(g_direct)))

    x32_BD = cap[F32]
    zh32_BD = (x32_BD / np.linalg.norm(x32_BD.astype(np.float64), axis=-1, keepdims=True)).astype(np.float32)
    err = {}
    for name, rho in (("offset 0", 0.0), ("offset 11.65", 11.65)):
        r_P1 = np.full((32, 1), rho / (2.0 * np.sqrt(c)), np.float32)
        ref_BP = np.diag(_np_scores(x32_BD, zh32_BD, r_P1, np.float64(np.float32(c))))
        for form in ("direct", "combined"):
            got_BP = _scores(Poincare(dtype=F32), jnp.asarray(x32_BD), jnp.asarray(zh32_BD), jnp.asarray(r_P1), c, form)
            err[form, name] = float(np.max(np.abs(np.diag(np.asarray(got_BP, np.float64)) - ref_BP)))
    assert err["combined", "offset 11.65"] <= 2.0 * err["direct", "offset 0"], err
    assert err["direct", "offset 11.65"] > 1.0 / np.sqrt(c), err


@pytest.mark.parametrize("c", [0.1, 1.0])
@pytest.mark.parametrize("form", ["direct", "combined"])
def test_far_point_near_a_hyperplane_with_a_large_offset(form, c):
    """Regression input: scaled radius 10, scaled offset 4, within scaled distance 2 of the hyperplane, float32.

    Measured on CPU (width 512): the direct form 0.15 off at ``c = 1`` (0.50 at ``c = 0.1``), the
    combined form 1.0e-3 (3.8e-3), the ball chart's own error there (the direct form's at offset 0).
    Reference: the float64 direct form on the stored float32 values.
    """
    rng = np.random.default_rng(7)
    x_BD, z_PD, r_P1 = _near_hyperplane(rng, 10.0, 4.0, c, 64, 1024)
    ref_BP = _np_scores(x_BD, z_PD, r_P1, np.float64(np.float32(c)))
    assert float(np.max(np.abs(ref_BP))) <= (4.0 + 1e-3) / np.sqrt(c)  # 2·(scaled distance ≤ 2)/√c
    got_BP = jax.jit(lambda x: _scores(Poincare(dtype=F32), x, z_PD, r_P1, c, form))(x_BD)
    assert got_BP.dtype == F32
    err = float(np.max(np.abs(np.asarray(got_BP, np.float64) - ref_BP)))
    if form == "direct":
        assert err > 5e-2, f"the direct form is expected to fail on this input, error {err:.2e}"
    else:
        assert err < 1e-2, f"{form}: error {err:.2e}"


def test_float32_error_follows_the_chart_not_the_offset():
    """At scaled radius 8 to 11 the combined form's float32 error at offset 4 stays within 2 times the
    direct form's at offset 0 (the ball chart's own error, about ``eps·e^a/2``), while the direct form's
    at offset 4 is above 50 times that."""
    for a in (8.0, 10.0, 11.0):
        err = {}
        for rho in (0.0, 4.0):
            rng = np.random.default_rng(int(10 * a))
            x_BD, z_PD, r_P1 = _near_hyperplane(rng, a, rho, 1.0, 64, 1024)
            ref_BP = _np_scores(x_BD, z_PD, r_P1, 1.0)
            for form in ("direct", "combined"):
                got = np.asarray(_scores(Poincare(dtype=F32), x_BD, z_PD, r_P1, 1.0, form), np.float64)
                err[form, rho] = float(np.max(np.abs(got - ref_BP)))
        assert err["combined", 4.0] <= 2.0 * err["direct", 0.0], (a, err)
        assert err["direct", 4.0] >= 50.0 * err["direct", 0.0], (a, err)


# --------------------------------------------------------------------------- #
# Derivatives against central finite differences
# --------------------------------------------------------------------------- #
def _derivative_inputs(c: float):
    """Points and hyperplanes that put the Poincaré adapter's special cases in one batch.

    Classes 0 to 2 share the direction ``e_0`` with offsets ``d`` > 0, = 0 and < 0; classes 3 and 4 are
    generic. Rows: the origin; parallel and antiparallel to ``e_0``; orthogonal to it (``q = 0``); two
    generic rows (one at scaled radius about 3); one near the origin; one at exactly the switch
    ``√c·‖x‖ = 0.1``; and one at the next float64 above it.
    """
    x_BD = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.6, 0.0, 0.0, 0.0],
            [-0.75, 0.0, 0.0, 0.0],
            [0.0, 0.3, -0.5, 0.2],
            [0.05, -0.3, 0.1, 0.5],
            [0.5, 0.4, -0.3, -0.6],
            [0.02, -0.05, 0.03, 0.01],
            [0.0, 0.0, 0.1, 0.0],
            [np.nextafter(0.1, 1.0), 0.0, 0.0, 0.0],
        ]
    ) / np.sqrt(c)
    z_PD = np.array(
        [[1.5, 0.0, 0.0, 0.0], [0.6, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.3, -0.8, 0.5, 0.1], [-0.7, 0.2, 0.9, -0.4]]
    )
    r_P1 = np.array([[0.35], [0.0], [-0.45], [0.2], [-0.6]]) / np.sqrt(c)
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
                np.asarray(g_N)[block],
                g_fd_N[block],
                rtol=1e-7,
                atol=1e-7 * np.max(np.abs(g_fd_N)),
                err_msg=f"{mode} d/d{name}",
            )


@pytest.mark.parametrize("c", [0.25, 1.0])
def test_all_second_derivative_blocks_match_central_differences(c):
    """The joint Hessian in ``(x, z, r, c)``, forward over reverse and reverse over reverse, block by block.

    The inputs hold the origin (where the two chord terms each have a kink and only their sum is
    smooth; its ``∂²/∂x²`` and mixed ``∂²/∂x∂c`` included), ``q = 0``, ``d = 0`` and both sides of the
    switch. Oracle: second central differences of the NumPy direct form, step 1e-4 (1e-5 in ``c``).
    """
    x_BD, z_PD, r_P1, w_BP = _derivative_inputs(c)
    flat = _Flat(x_BD, z_PD, r_P1, c, w_BP)
    h_N = np.full(flat.v_N.size, 1e-4)
    h_N[flat.blocks()["c"]] = 1e-5  # λ's steep c-dependence: step 1e-4 left 2e-5 relative in ∂²/∂c² at c = 0.25
    H_fd = _fd_hessian(flat.numpy, flat.v_N, h_N)
    scale = np.max(np.abs(H_fd))
    fn, v_N = flat.jax(), jnp.asarray(flat.v_N)
    names = list(flat.blocks())
    origin_xx = H_fd[flat.blocks()["x"], flat.blocks()["x"]][:4, :4]
    assert np.max(np.abs(origin_xx)) > 1e-2, "the origin's x-x block is degenerate"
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
    x_BD = np.array([[0.5, -0.3, 0.2], [0.1, 0.6, -0.4], [0.0, 0.0, 0.0], [0.03, 0.02, -0.04]])
    z_PD = np.array([[0.0, 0.0, 0.0], [5e-16, -3e-16, 1e-16], [0.4, -0.8, 0.3]])
    r_P1 = np.array([[0.5], [-0.3], [0.25]])
    flat = _Flat(x_BD, z_PD, r_P1, 1.0, np.random.default_rng(5).uniform(0.5, 1.5, (4, 3)), columns=[0, 1])
    blocks = flat.blocks()
    h_N = np.full(flat.v_N.size, 1e-5)
    h_N[blocks["z"]] = 1e-19
    fn, v_N = flat.jax(), jnp.asarray(flat.v_N)
    got_BP = np.asarray(_scores(Poincare(dtype=F64), jnp.asarray(x_BD), jnp.asarray(z_PD), jnp.asarray(r_P1), 1.0))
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
    """``x = ±inf``/NaN, ``z = inf``/NaN, ``r = NaN``, ``c = 0``/``inf``/NaN never give a finite score.

    Exactly the poisoned rows or columns are non-finite, and the clean cells keep the direct form's value.
    """
    manifold = Poincare(dtype=dtype)
    x_BD = jnp.asarray([[0.3, -0.2, 0.5], [0.1, 0.6, -0.5], [0.1, 0.0, 0.2], [0.02, 0.01, 0.0], [0.5, -0.4, 0.1]], dtype)
    z_PD = jnp.asarray([[0.5, 0.1, -0.3], [-0.2, 0.7, 0.4], [0.3, 0.3, 0.3]], dtype)
    r_P1 = jnp.asarray([[0.4], [0.0], [-0.6]], dtype)
    clean_BP = np.asarray(manifold.compute_mlr_pp(x_BD, z_PD, r_P1, 1.0), np.float64)
    tol = 64 * float(jnp.finfo(dtype).eps)

    def check(x, z, r, c, bad_rows=(), bad_cols=(), name=""):
        out_BP = np.asarray(_scores(manifold, x, z, r, c))
        bad_BP = np.zeros(out_BP.shape, bool)
        bad_BP[list(bad_rows), :] = True
        bad_BP[:, list(bad_cols)] = True
        assert not np.isfinite(out_BP[bad_BP]).any(), f"{name}: {out_BP}"
        np.testing.assert_allclose(out_BP[~bad_BP], clean_BP[~bad_BP], rtol=tol, atol=tol, err_msg=name)

    poisoned = x_BD.at[0, 1].set(jnp.inf).at[1, 0].set(-jnp.inf).at[2, 2].set(jnp.nan).at[3, 0].set(jnp.inf)
    check(poisoned, z_PD, r_P1, 1.0, bad_rows=(0, 1, 2, 3), name="x")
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
    manifold = Poincare(dtype=F32)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(2), 3)
    x16_BD = (jax.random.normal(k_x, (6, 5), F32) * 0.2).astype(BF16)
    z64_PD, r64_P1 = jax.random.normal(k_z, (4, 5), F64), jax.random.normal(k_r, (4, 1), F64) * 0.5
    kwargs = {"score_form": "combined"}

    out_BP = manifold.compute_mlr_pp(x16_BD, z64_PD, r64_P1, np.float64(1.0), **kwargs)
    cast_BP = manifold.compute_mlr_pp(x16_BD.astype(F32), z64_PD.astype(F32), r64_P1.astype(F32), 1.0, **kwargs)
    assert out_BP.dtype == F32
    assert np.array_equal(np.asarray(out_BP), np.asarray(cast_BP))
    g16_BD = jax.grad(lambda x: jnp.sum(manifold.compute_mlr_pp(x, z64_PD, r64_P1, np.float64(1.0), **kwargs)))(x16_BD)
    g32_BD = jax.grad(lambda x: jnp.sum(manifold.compute_mlr_pp(x, z64_PD.astype(F32), r64_P1.astype(F32), 1.0, **kwargs)))(
        x16_BD.astype(F32)
    )
    assert g16_BD.dtype == BF16 and bool(jnp.isfinite(g16_BD).all())
    assert np.array_equal(np.asarray(g16_BD), np.asarray(g32_BD.astype(BF16)))

    head16, head32 = (
        PoincarePPMLR(in_dim=5, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), dtype=dt, **kwargs) for dt in (None, F32)
    )
    out16_BP, out32_BP = head16(x16_BD, 1.0), head32(x16_BD, 1.0)
    assert out16_BP.dtype == BF16 and out32_BP.dtype == F32
    err = np.max(np.abs(np.asarray(out16_BP, np.float64) - np.asarray(out32_BP, np.float64)))
    assert err <= 4.0 * float(jnp.finfo(BF16).eps) * max(1.0, float(jnp.max(jnp.abs(out32_BP)))), err


_X64_BUILD = """
import jax, jax.numpy as jnp, numpy as np
from flax import nnx
from hyperbolix.manifolds import Poincare
from hyperbolix.manifolds.poincare import _compute_mlr_pp_tangent, _compute_mlr_pp_tangent_combined
from hyperbolix.nn import PoincarePPMLR

def build():
    rng = np.random.default_rng(4)
    c = 0.7
    m = Poincare(dtype=jnp.float32)
    x = rng.standard_normal((12, 9)).astype(np.float32) * np.float32(0.6)
    x[0] = 0.0
    x[1] = np.float32(0.01)
    x = jax.vmap(m.proj, in_axes=(0, None))(jnp.asarray(x), c)
    z = jnp.asarray(rng.standard_normal((7, 9)).astype(np.float32)).at[3].set(0.0)
    r = jnp.asarray(rng.uniform(-4.0, 4.0, (7, 1)).astype(np.float32))
    out = {}
    f = lambda x, z, r: m.compute_mlr_pp(x, z, r, c, score_form="combined")
    out["scores"] = f(x, z, r)
    out["scores-jit"] = jax.jit(f)(x, z, r)
    for i, g in enumerate(jax.grad(lambda x, z, r: jnp.sum(jnp.sin(f(x, z, r))), argnums=(0, 1, 2))(x, z, r)):
        out[f"grad{i}"] = g
    head = PoincarePPMLR(in_dim=9, out_dim=5, input_space="manifold", rngs=nnx.Rngs(1), score_form="combined")
    out["head"] = head(x, c)
    grads = nnx.grad(lambda h: jnp.sum(jnp.cos(h(x, c))))(head)
    out["head-kernel-grad"] = grads["kernel"][...]
    out["head-bias-grad"] = grads["bias"][...]
    return out
"""


def test_same_float32_values_with_and_without_x64(x64_build_in_fresh_process):
    """The combined form, eager and jitted, its gradients and the head give the same float32 bits without x64.

    Both builds run in fresh interpreters on the default device with the XLA:GPU fusion autotuner off
    (``x64_build_in_fresh_process``), so the comparison stays bit for bit on a GPU too.
    """
    reference = x64_build_in_fresh_process(_X64_BUILD, enable_x64=False)
    values = x64_build_in_fresh_process(_X64_BUILD, enable_x64=True)
    names = list(values)
    assert set(values) == set(reference) and names
    mismatched = []
    for name in names:
        dtype, hex_values = values[name]
        ref_dtype, ref_hex = reference[name]
        assert ref_dtype == dtype == "float32", (name, ref_dtype, dtype)
        if hex_values != ref_hex:
            mismatched.append(name)
    assert not mismatched, f"differ between x64 on and off: {mismatched}"


# --------------------------------------------------------------------------- #
# The head
# --------------------------------------------------------------------------- #
def test_head_matches_the_direct_head():
    """Float64 scores and parameter and input gradients of the head equal the default head's, under ``nnx.jit`` too.

    The batch holds the origin (a zero-initialised or padded input).
    """
    c, in_dim, out_dim = 0.7, 6, 5
    v_BD = (jax.random.normal(jax.random.PRNGKey(4), (7, in_dim), F64) * 0.3).at[0].set(0.0)

    def build(**kwargs):
        layer = PoincarePPMLR(
            in_dim=in_dim, out_dim=out_dim, input_space="manifold", rngs=nnx.Rngs(0), param_dtype=F64, **kwargs
        )
        layer.kernel[...] = layer.kernel[...] * 20.0  # row norms of order 1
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
