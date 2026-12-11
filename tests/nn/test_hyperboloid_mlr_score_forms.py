"""The opt-in score forms of the hyperboloid MLR head: ``score_form="horocycle"`` and ``"combined"``.

``Hyperboloid.compute_mlr`` evaluates ``‖z‖·asinh(A)/√c`` with ``A = √c·(cosh(rho)·q - sinh(rho)·x₀)``,
``rho = √c·r`` and ``q = ⟨x_s, z/‖z‖⟩``. Near its hyperplane the default (``"direct"``) subtracts two
products of size ``e^{a+|rho|}/4`` (``a`` the scaled radius of ``x``). The two forms regroup ``A`` as
``√c·(e^{-|rho|}·q - sinh(rho)·w)`` with ``w = x₀ - sign(rho)·q`` formed without that subtraction, and
``score_backward="recompute"`` gives them a derivative rule that does not store their
(batch, classes, dim) array of differences.

References are NumPy float64 on the stored float32 input with the time coordinate rebuilt, and
central finite differences of the direct form in float64. Derivatives are taken along the sheet
(the time coordinate rebuilt inside the differentiated function): the forms use the sheet
constraint, so their partial derivative in ``x₀`` alone is not the direct form's.

Dimension key:
  B: batch    P: classes (out_dim)    D: spatial dim    A: ambient dim (D + 1)
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidFHCNNMLR

F32, F64, BF16 = jnp.float32, jnp.float64, jnp.bfloat16
EPS32 = float(np.finfo(np.float32).eps)
FORMS = ("horocycle", "combined")
BACKWARDS = ("autodiff", "recompute")
VARIANTS = [(form, backward) for form in FORMS for backward in BACKWARDS]
VARIANT_IDS = [f"{form}-{backward}" for form, backward in VARIANTS]


def _lift(x_s_BD, c):
    """The hyperboloid points with spatial part ``x_s_BD``: ``x₀ = sqrt(1/c + ‖x_s‖²)``."""
    x0_B1 = jnp.sqrt(1.0 / c + jnp.sum(x_s_BD**2, axis=-1, keepdims=True))
    return jnp.concatenate([x0_B1, x_s_BD], axis=-1)


def _store_float32(x_s_BD: np.ndarray, c: float) -> np.ndarray:
    """Round ``x_s`` to float32 and attach the float32 time coordinate of the stored ``x_s``."""
    x_s32 = np.asarray(x_s_BD, np.float32)
    x0 = np.sqrt(1.0 / np.float64(np.float32(c)) + np.sum(x_s32.astype(np.float64) ** 2, axis=-1))
    return np.concatenate([x0.astype(np.float32)[:, None], x_s32], axis=-1)


def _reference(x32_BA, z32_PD, r32_P1, c: float) -> np.ndarray:
    """Float64 scores on the stored float32 input, the time coordinate rebuilt in float64."""
    x_s, z, r = (np.asarray(t, np.float64) for t in (x32_BA[:, 1:], z32_PD, r32_P1))
    c64 = np.float64(np.float32(c))
    sqrt_c = np.sqrt(c64)
    x0 = np.sqrt(1.0 / c64 + np.sum(x_s**2, axis=-1, keepdims=True))
    z_norm = np.linalg.norm(z, axis=-1)[None, :]
    rho = sqrt_c * r.T
    return z_norm * np.arcsinh(sqrt_c * (np.cosh(rho) * (x_s @ (z / z_norm.T).T) - np.sinh(rho) * x0)) / sqrt_c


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


def _near_hyperplane(rng, zh_D, a: float, rho: float, c: float, batch: int, delta_max: float = 2.0) -> np.ndarray:
    """Float32 points at scaled radius ``a`` within scaled distance ``delta_max`` of the hyperplane.

    The first row lies on the hyperplane. Rows the radius cannot bring that close are dropped.
    """
    delta_B = np.concatenate([[0.0], rng.uniform(-delta_max, delta_max, batch - 1)])
    cos_B = (np.sinh(delta_B) + np.sinh(rho) * np.cosh(a)) / (np.cosh(rho) * np.sinh(a))
    return _store_float32(_at_angle(rng, zh_D, cos_B[np.abs(cos_B) <= 1.0], a, c), c)


def _max_err(manifold, x_BA, z_PD, r_P1, c, form, ref_BP) -> float:
    got_BP = jax.jit(lambda x, z, r: manifold.compute_mlr(x, z, r, c, score_form=form))(x_BA, z_PD, r_P1)
    assert got_BP.dtype == manifold.dtype
    return float(np.max(np.abs(np.asarray(got_BP, np.float64) - ref_BP)))


# --------------------------------------------------------------------------- #
# The keyword
# --------------------------------------------------------------------------- #
def test_unknown_score_form_or_backward_raises():
    manifold = Hyperboloid(dtype=F32)
    x_BA, z_PD, r_P1 = _lift(jnp.ones((2, 3), F32), 1.0), jnp.ones((4, 3), F32), jnp.zeros((4, 1), F32)
    with pytest.raises(ValueError, match="score_form"):
        manifold.compute_mlr(x_BA, z_PD, r_P1, 1.0, score_form="half_angle")
    with pytest.raises(ValueError, match="score_backward"):
        manifold.compute_mlr(x_BA, z_PD, r_P1, 1.0, score_form="horocycle", score_backward="gemm")
    # Raised while tracing too, and when the layer is built.
    with pytest.raises(ValueError, match="score_form"):
        jax.jit(lambda x: manifold.compute_mlr(x, z_PD, r_P1, 1.0, score_form="Horocycle"))(x_BA)
    for kwargs in ({"score_form": "polar"}, {"score_backward": "custom"}):
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            HyperboloidFHCNNMLR(in_dim=4, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), **kwargs)


@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_default_score_form_is_direct(dtype):
    """Leaving the keywords out, naming the defaults and the head's default give the same bits."""
    manifold = Hyperboloid(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(0), 3)
    x_BA = _lift(jax.random.normal(k_x, (5, 6), dtype), 0.7)
    z_PD, r_P1 = jax.random.normal(k_z, (4, 6), dtype), jax.random.normal(k_r, (4, 1), dtype)
    default_BP = manifold.compute_mlr(x_BA, z_PD, r_P1, 0.7)
    named_BP = manifold.compute_mlr(x_BA, z_PD, r_P1, 0.7, score_form="direct", score_backward="autodiff")
    ignored_BP = manifold.compute_mlr(x_BA, z_PD, r_P1, 0.7, score_backward="recompute")
    assert np.array_equal(np.asarray(default_BP), np.asarray(named_BP))
    assert np.array_equal(np.asarray(default_BP), np.asarray(ignored_BP))
    layer = HyperboloidFHCNNMLR(in_dim=7, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), param_dtype=dtype)
    assert (layer.score_form, layer.score_backward) == ("direct", "autodiff")
    assert np.array_equal(
        np.asarray(layer(x_BA, 0.7)), np.asarray(manifold.compute_mlr(x_BA, layer.kernel[...], layer.bias[...], 0.7))
    )


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("c", [0.1, 1.0, 2.5])
def test_forms_equal_the_direct_form_in_float64(c, form):
    """Random points and hyperplanes, offsets of both signs and exactly zero, the origin included."""
    manifold = Hyperboloid(dtype=F64)
    rng = np.random.default_rng(0)
    x_s_BD = rng.standard_normal((64, 7)) * rng.uniform(0.0, 3.0, (64, 1)) / np.sqrt(c)
    x_s_BD[0] = 0.0
    z_PD = rng.standard_normal((9, 7)) * rng.uniform(0.1, 3.0, (9, 1))
    r_P1 = rng.uniform(-2.5, 2.5, (9, 1)) / np.sqrt(c)
    r_P1[:2] = 0.0
    x_BA = _lift(jnp.asarray(x_s_BD), c)
    direct_BP = manifold.compute_mlr(x_BA, jnp.asarray(z_PD), jnp.asarray(r_P1), c)
    got_BP = manifold.compute_mlr(x_BA, jnp.asarray(z_PD), jnp.asarray(r_P1), c, score_form=form)
    np.testing.assert_allclose(np.asarray(got_BP), np.asarray(direct_BP), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dim", [32, 512])
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_float32_scores_stay_at_the_input_rounding(c, dim, form):
    """Float32 against float64 on a grid of radii and signed offsets, at five kinds of input.

    A stored float32 point at scaled radius ``a`` is itself known to ``eps·cosh(a)/√c``. The bound
    is 4 times that plus 16 eps of the largest score; the two forms reach 0.31 of it (near the
    hyperplane up to 1.4 times the first term). Where the hyperplane is in reach the direct form
    is compared on the same inputs: equal to rounding at ``rho = 0``, and from radius 8 on at
    least 4 times less accurate than either form at ``|rho| = 2`` (measured 11 to 35 times, and 8
    with another draw of the inputs) and 50 times at ``|rho| ≥ 4`` (measured 190 to 1.1e5 times).
    """
    manifold = Hyperboloid(dtype=F32)
    rng = np.random.default_rng([dim, int(10 * c)])
    for a in (0.05, 0.15, 1.0, 4.0, 8.0, 10.0, 12.0):  # 0.05 and 0.15: either side of the combined form's seam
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
                err = _max_err(manifold, x_BA, z_PD, r_P1, c, form, ref_BP)
                tol = 4.0 * floor + 16.0 * EPS32 * float(np.max(np.abs(ref_BP)))
                assert err <= tol, f"{where} {name}: error {err:.2e} above {tol:.2e}"
                if name != "near":
                    continue
                err_direct = _max_err(manifold, x_BA, z_PD, r_P1, c, "direct", ref_BP)
                if rho == 0.0:
                    assert abs(err - err_direct) <= 0.5 * floor, f"{where}: {err:.2e} against direct {err_direct:.2e}"
                elif abs(rho) >= 2.0 and a >= 8.0:
                    gain = 4.0 if abs(rho) == 2.0 else 50.0
                    assert err_direct >= gain * err, f"{where}: direct {err_direct:.2e}, {form} {err:.2e}"


@pytest.mark.parametrize("form", ["direct", *FORMS])
def test_far_point_near_a_hyperplane_with_a_large_offset(form):
    """Regression input of the two forms: scaled radius 10, offset 4, within distance 2 of the hyperplane.

    The direct form is 9.5e-2 off there (``eps·e^{a+rho}/4 = 3.6e-2``), the two forms 1.6e-4 and 1.4e-4.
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


@pytest.mark.parametrize("backward", BACKWARDS)
@pytest.mark.parametrize("form", ["direct", *FORMS])
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_zero_normal_row(dtype, form, backward):
    """A zero row of ``z`` (a dead class) gives finite scores and a finite gradient, and is inert.

    As for the direct form (``test_regression_layers.py``): the row's score is of size ``min_enorm``,
    and under a loss in the squared scores its gradient is below 1e-12 while the live rows keep theirs.
    """
    c, zero_row = 1.0, 1
    manifold = Hyperboloid(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(0), 3)
    x_BA = _lift(jax.random.normal(k_x, (6, 4), dtype) * 0.5, c).at[0, 1:].set(0.0).at[0, 0].set(1.0)
    z_PD = jax.random.normal(k_z, (3, 4), dtype).at[zero_row].set(0.0)
    r_P1 = jax.random.normal(k_r, (3, 1), dtype) * 0.3

    def scores(z):
        return manifold.compute_mlr(x_BA, z, r_P1, c, score_form=form, score_backward=backward)

    out_BP = scores(z_PD)
    assert jnp.isfinite(out_BP).all()
    assert float(jnp.max(jnp.abs(out_BP[:, zero_row]))) < 1e-13
    for wrap in (lambda f: f, jax.jit):
        g_PD = wrap(jax.grad(lambda z: jnp.sum(scores(z) ** 2)))(z_PD)
        assert jnp.isfinite(g_PD).all(), f"non-finite gradient with a zero normal row: {g_PD}"
        assert float(jnp.max(jnp.abs(g_PD[zero_row]))) < 1e-12, f"zero row is not inert: {g_PD[zero_row]}"
        assert float(jnp.max(jnp.abs(jnp.delete(g_PD, zero_row, axis=0)))) > 1e-3
    # Under a loss linear in the scores the row keeps a finite gradient along x_s, so it can leave zero.
    g_lin_PD = jax.grad(lambda z: jnp.sum(scores(z)))(z_PD)
    assert jnp.isfinite(g_lin_PD).all() and float(jnp.max(jnp.abs(g_lin_PD[zero_row]))) > 1e-3


@pytest.mark.parametrize("form", ["direct", *FORMS])
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_non_finite_input_stays_non_finite(dtype, form):
    """An infinite or NaN time coordinate, a NaN spatial entry and a NaN curvature are not turned into scores."""
    manifold = Hyperboloid(dtype=dtype)
    x_BA = _lift(jnp.asarray([[0.3, -0.2, 0.5], [1.0, 2.0, -0.5], [0.1, 0.0, 0.2], [0.4, 0.4, 0.1]], dtype), 1.0)
    x_BA = x_BA.at[0, 0].set(jnp.inf).at[1, 0].set(jnp.nan).at[2, 2].set(jnp.nan)
    z_PD = jnp.asarray([[0.5, 0.1, -0.3], [-0.2, 0.7, 0.4], [0.3, 0.3, 0.3]], dtype)
    r_P1 = jnp.asarray([[0.4], [0.0], [-0.6]], dtype)
    out_BP = np.asarray(manifold.compute_mlr(x_BA, z_PD, r_P1, 1.0, score_form=form))
    assert not np.isfinite(out_BP[:3]).any(), out_BP
    assert np.isfinite(out_BP[3]).all()
    assert np.isnan(np.asarray(manifold.compute_mlr(x_BA[3:], z_PD, r_P1, jnp.nan, score_form=form))).all()


# --------------------------------------------------------------------------- #
# Derivatives
# --------------------------------------------------------------------------- #
def _derivative_inputs(c: float):
    """Eight points and five hyperplanes that put every special case of the forms in one batch.

    Classes 0 to 2 share the direction ``e_0`` with offsets ``rho`` > 0, = 0 and < 0. Against them the
    rows are: the origin; parallel and antiparallel to the normal; orthogonal to it (``q = 0``
    exactly, the boundary of the horocycle form's ``where``); two generic rows; and two rows at
    scaled radius 0.062 and 0.101, either side of the combined form's near-origin seam at 0.1.
    Classes 3 and 4 are generic, one with each sign of the offset.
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
            [0.08, -0.05, 0.03, 0.02],
        ]
    ) / np.sqrt(c)
    z_PD = np.array(
        [[1.5, 0.0, 0.0, 0.0], [0.6, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.3, -0.8, 0.5, 0.1], [-0.7, 0.2, 0.9, -0.4]]
    )
    r_P1 = np.array([[0.7], [0.0], [-0.9], [0.4], [-1.2]]) / np.sqrt(c)
    w_BP = np.random.default_rng(3).uniform(0.5, 1.5, (8, 5)) * np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    return x_s_BD, z_PD, r_P1, w_BP


def _weighted_scores(form, backward, w_BP):
    """``(x_s, z, r, c) -> Σ w·scores`` on the float64 manifold, the time coordinate rebuilt from ``x_s`` and ``c``."""
    manifold = Hyperboloid(dtype=F64)

    def fn(x_s_BD, z_PD, r_P1, c):
        scores_BP = manifold.compute_mlr(_lift(x_s_BD, c), z_PD, r_P1, c, score_form=form, score_backward=backward)
        return jnp.sum(w_BP * scores_BP)

    return fn


def _central_differences(fn, args, h=1e-6):
    """Gradient of the scalar ``fn`` with respect to every entry of every argument, NumPy float64."""
    grads = []
    for i, arg in enumerate(args):
        g = np.zeros_like(arg)
        for idx in np.ndindex(arg.shape):
            step = np.zeros_like(arg)
            step[idx] = h
            up = fn(*args[:i], jnp.asarray(arg + step), *args[i + 1 :])
            down = fn(*args[:i], jnp.asarray(arg - step), *args[i + 1 :])
            g[idx] = (float(up) - float(down)) / (2.0 * h)
        grads.append(g)
    return grads


@pytest.mark.parametrize(("form", "backward"), [("direct", "autodiff"), *VARIANTS], ids=["direct", *VARIANT_IDS])
@pytest.mark.parametrize("c", [0.3, 1.0])
def test_gradients_match_central_differences_of_the_direct_form(c, form, backward):
    """``∂/∂x_s``, ``∂/∂z``, ``∂/∂r`` and ``∂/∂c`` at the special inputs, against finite differences.

    The oracle differences the direct form's float64 values and uses no derivative rule. Reverse
    and forward mode are both checked: the ``"recompute"`` rule is a JVP rule.
    """
    x_s_BD, z_PD, r_P1, w_BP = _derivative_inputs(c)
    args = (x_s_BD, z_PD, r_P1, np.asarray(c))
    expected = _central_differences(jax.jit(_weighted_scores("direct", "autodiff", w_BP)), args)
    fn = _weighted_scores(form, backward, w_BP)
    jargs = tuple(jnp.asarray(t) for t in args)
    for mode, got in (
        ("reverse", jax.grad(fn, argnums=(0, 1, 2, 3))(*jargs)),
        ("forward", jax.jacfwd(fn, argnums=(0, 1, 2, 3))(*jargs)),
    ):
        for name, g, e in zip(("x_s", "z", "r", "c"), got, expected, strict=True):
            assert np.max(np.abs(e)) > 1e-2, f"{name}: the oracle gradient is degenerate"
            np.testing.assert_allclose(np.asarray(g), e, rtol=2e-7, atol=2e-7, err_msg=f"{mode} mode, d/d{name}")


@pytest.mark.parametrize(("form", "backward"), VARIANTS, ids=VARIANT_IDS)
def test_second_derivatives_match_the_direct_form(form, backward):
    """Hessian in ``x_s`` and the mixed ``∂²/∂c∂x_s`` at the special inputs, the origin and both sides of the seam included.

    Forward over reverse and reverse over reverse. A combined form that shares one floored radius
    between its unit vector and its chord prefactor passes the first-derivative test and returns
    ``1/MIN_NORM`` on the diagonal of the origin row's Hessian.
    """
    x_s_BD, z_PD, r_P1, w_BP = _derivative_inputs(1.0)
    jargs = (jnp.asarray(x_s_BD), jnp.asarray(z_PD), jnp.asarray(r_P1), jnp.asarray(1.0))
    ref_fn, fn = _weighted_scores("direct", "autodiff", w_BP), _weighted_scores(form, backward, w_BP)
    for outer in (jax.jacfwd, jax.jacrev):
        for argnum in (0, 3):
            expected = outer(jax.grad(ref_fn, argnums=0), argnums=argnum)(*jargs)
            got = outer(jax.grad(fn, argnums=0), argnums=argnum)(*jargs)
            assert float(jnp.max(jnp.abs(expected))) > 1e-2
            np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(("form", "backward"), VARIANTS, ids=VARIANT_IDS)
def test_float32_gradient_of_a_far_point_with_a_large_offset(form, backward):
    """Float32 against float64 gradients at the regression input (radius 10, offset 4, near the hyperplane).

    Errors are relative to the largest float64 entry. Measured: the two forms 2.3e-5 to 3.6e-5 in
    ``x_s``, at most 2.6e-5 in ``z`` and 8e-7 in ``r`` with either rule; the direct form 2.8e-2 in ``x_s``.
    """
    a, rho, c, dim = 10.0, 4.0, 1.0, 64
    rng = np.random.default_rng(7)
    zh_D, z_PD, r_P1 = _hyperplane(rng, rho, c, dim)
    x_BA = _near_hyperplane(rng, zh_D, a, rho, c, 256)

    def grads(dtype, form, backward):
        manifold = Hyperboloid(dtype=dtype)

        def fn(x_s_BD, z, r):
            return jnp.sum(manifold.compute_mlr(_lift(x_s_BD, c), z, r, c, score_form=form, score_backward=backward))

        args = (jnp.asarray(t, dtype) for t in (x_BA[:, 1:], z_PD, r_P1))
        return [np.asarray(g, np.float64) for g in jax.jit(jax.grad(fn, argnums=(0, 1, 2)))(*args)]

    ref = grads(F64, "direct", "autodiff")
    errs = [float(np.max(np.abs(g - e)) / np.max(np.abs(e))) for g, e in zip(grads(F32, form, backward), ref, strict=True)]
    assert max(errs) < 1e-3, f"{form}/{backward}: relative gradient errors (x_s, z, r) {errs}"
    errs_direct = [
        float(np.max(np.abs(g - e)) / np.max(np.abs(e))) for g, e in zip(grads(F32, "direct", "autodiff"), ref, strict=True)
    ]
    assert errs_direct[0] > 10.0 * errs[0], f"direct {errs_direct}, {form}/{backward} {errs}"


# --------------------------------------------------------------------------- #
# Transformations and dtypes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("form", "backward"), VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("dtype", [F32, F64], ids=["f32", "f64"])
def test_jit_grad_and_vmap_agree(dtype, form, backward):
    """``jit(grad)``, ``grad(jit)`` and eager ``grad`` agree, and ``vmap(jit)`` over points equals the batched call."""
    c = 0.5
    manifold = Hyperboloid(dtype=dtype)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(1), 3)
    x_s_BD = jax.random.normal(k_x, (8, 5), dtype).at[0].set(0.0)
    z_PD, r_P1 = jax.random.normal(k_z, (6, 5), dtype), jax.random.normal(k_r, (6, 1), dtype)

    def scores(x_s, z, r, cc):
        return manifold.compute_mlr(_lift(x_s, cc), z, r, cc, score_form=form, score_backward=backward)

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


@pytest.mark.parametrize(("form", "backward"), VARIANTS, ids=VARIANT_IDS)
def test_manifold_dtype_governs(form, backward):
    """bfloat16 points, float64 normals and a float64 ``c`` on a float32 manifold compute in float32.

    The scores and the gradient are those of the same call on arguments cast to float32 beforehand.
    A bfloat16 input to the head, whose default computes in the input's dtype, gives bfloat16 scores
    within 4 bfloat16 eps of the float32 head on the same input.
    """
    manifold = Hyperboloid(dtype=F32)
    k_x, k_z, k_r = jax.random.split(jax.random.PRNGKey(2), 3)
    x16_BA = _lift(jax.random.normal(k_x, (6, 5), F32) * 0.4, 1.0).astype(BF16)
    z64_PD, r64_P1 = jax.random.normal(k_z, (4, 5), F64), jax.random.normal(k_r, (4, 1), F64) * 0.5
    kwargs = {"score_form": form, "score_backward": backward}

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


# --------------------------------------------------------------------------- #
# The head
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("form", "backward"), VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("input_space", ["manifold", "tangent"])
def test_head_matches_the_direct_head(input_space, form, backward):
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

    ref, new = build(), build(score_form=form, score_backward=backward)
    np.testing.assert_allclose(np.asarray(nnx.jit(loss)(new, v_BA)), np.asarray(loss(ref, v_BA)), rtol=1e-12)
    g_ref, gv_ref = nnx.grad(loss, argnums=(0, 1))(ref, v_BA)
    g_new, gv_new = nnx.jit(nnx.grad(loss, argnums=(0, 1)))(new, v_BA)
    assert float(jnp.max(jnp.abs(gv_ref[0]))) > 1e-3  # the origin row has a gradient to match
    np.testing.assert_allclose(np.asarray(gv_new), np.asarray(gv_ref), rtol=1e-10, atol=1e-11)
    for name in ("kernel", "bias"):
        np.testing.assert_allclose(np.asarray(g_new[name][...]), np.asarray(g_ref[name][...]), rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("form", FORMS)
def test_recompute_rule_does_not_store_the_difference_array(form):
    """XLA's temp size of the compiled value-and-gradient, with and without the ``"recompute"`` rule.

    Plain reverse mode keeps at least one (B, P, D) array; the rule keeps less than a quarter of one
    (measured here, with a 6.0 MiB array: 24.4 and 6.7 MiB against 0.44 and 0.58 MiB, the direct
    form 0.25 MiB). Checked on the CPU backend, where it was measured.
    """
    if jax.default_backend() != "cpu":
        pytest.skip("measured on XLA:CPU only")
    batch, classes, dim = 64, 96, 256
    manifold = Hyperboloid(dtype=F32)
    shapes = [jax.ShapeDtypeStruct(s, F32) for s in ((batch, dim + 1), (classes, dim), (classes, 1))]

    def temp_bytes(backward):
        def loss(x, z, r):
            return jnp.sum(jax.nn.log_softmax(manifold.compute_mlr(x, z, r, 1.0, score_form=form, score_backward=backward)))

        stats = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2))).lower(*shapes).compile().memory_analysis()
        if stats is None:
            pytest.skip("this jaxlib reports no memory analysis")
        return stats.temp_size_in_bytes

    array_bytes = batch * classes * dim * 4
    assert temp_bytes("autodiff") >= array_bytes
    assert temp_bytes("recompute") < 0.25 * array_bytes
