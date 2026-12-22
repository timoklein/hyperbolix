"""Tests for lorentz_scale (LResNet Eq. 10) and the HyperboloidResidual module."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.nn import HyperboloidResidual, hyperboloid_scale
from hyperbolix.nn.hyperboloid_core import _lorentz_sqdist_polar, hyperboloid_residual, spatial_to_hyperboloid
from hyperbolix.utils.math_utils import floor_at


def get_hyperboloid(dtype: jnp.dtype) -> Hyperboloid:
    """Get dtype-specific Hyperboloid manifold instance."""
    return Hyperboloid(dtype=dtype)


def _dists(a, b, c, dtype):
    """Batched geodesic distances between two (batch, dim) arrays of hyperboloid points."""
    return jax.vmap(get_hyperboloid(dtype).dist, in_axes=(0, 0, None))(a, b, c)


def _check_on_hyperboloid(x, c, atol=1e-5):
    """Check Minkowski constraint: -x0^2 + ||x_s||^2 = -1/c."""
    mink = -(x[..., 0:1] ** 2) + jnp.sum(x[..., 1:] ** 2, axis=-1, keepdims=True)
    return jnp.allclose(mink, -1.0 / c, atol=atol)


def _make_points(key, batch, dim, dtype, c):
    """Random points on the hyperboloid of ambient dimension ``dim`` (= d+1)."""
    v = jax.random.normal(key, (batch, dim), dtype=dtype) * 0.3
    return jax.vmap(get_hyperboloid(dtype).expmap_0, in_axes=(0, None), out_axes=0)(v, c)


# --------------------------------------------------------------------------- #
# lorentz_scale (Eq. 10) primitive
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [0.1, 1.0, 2.0])
@pytest.mark.parametrize("gamma", [2.0, 0.5, -1.5])
def test_lorentz_scale_on_manifold(dtype, c, gamma):
    """Output stays on the hyperboloid for any real gamma (incl. negative)."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-7
    m = _make_points(jax.random.PRNGKey(0), 16, 8, dtype, c)

    out = hyperboloid_scale(m, c, gamma=gamma)

    assert out.shape == m.shape
    assert jnp.isfinite(out).all()
    assert _check_on_hyperboloid(out, c=c, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_lorentz_scale_identity_at_one(dtype, c):
    """gamma = 1 is the identity for an on-manifold point."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-7
    m = _make_points(jax.random.PRNGKey(1), 16, 8, dtype, c)

    out = hyperboloid_scale(m, c, gamma=1.0)

    assert jnp.allclose(out, m, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lorentz_scale_direction_preserved(dtype):
    """Positive gamma preserves the spatial direction (Klein ray slide)."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    c = 1.0
    m = _make_points(jax.random.PRNGKey(2), 16, 8, dtype, c)

    out = hyperboloid_scale(m, c, gamma=2.0)

    m_s = m[..., 1:]
    out_s = out[..., 1:]
    m_dir = m_s / jnp.linalg.norm(m_s, axis=-1, keepdims=True)
    out_dir = out_s / jnp.linalg.norm(out_s, axis=-1, keepdims=True)
    assert jnp.allclose(m_dir, out_dir, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lorentz_scale_norm_monotonic(dtype):
    """gamma > 1 moves away from the origin, gamma < 1 toward it.

    The time coordinate x0 = sqrt(||x_s||^2 + 1/c) is monotone in the spatial
    norm, so it is a faithful proxy for geodesic distance from the origin.
    """
    c = 1.0
    m = _make_points(jax.random.PRNGKey(3), 16, 8, dtype, c)

    farther = hyperboloid_scale(m, c, gamma=2.0)
    closer = hyperboloid_scale(m, c, gamma=0.5)

    assert (farther[..., 0] >= m[..., 0]).all()
    assert (closer[..., 0] <= m[..., 0]).all()


# --------------------------------------------------------------------------- #
# HyperboloidResidual module
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("scale", [False, True])
def test_residual_forward_shape_and_jit(dtype, scale):
    """Forward returns matching ambient shape, finite values, and jits to the eager result."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-10
    c = 1.0
    x = _make_points(jax.random.PRNGKey(10), 8, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(11), 8, 6, dtype, c)

    module = HyperboloidResidual(scale=scale, learnable_scale=scale)
    out = module(x, y, c)

    assert out.shape == x.shape
    assert jnp.isfinite(out).all()

    @nnx.jit
    def forward(mod, a, b, curvature):
        return mod(a, b, c=curvature)

    assert jnp.allclose(forward(module, x, y, c), out, atol=atol)


# scale=False makes learnable_scale inert (gamma is never consulted), so only the
# scale=True rows carry a meaningful learnable_scale axis.
RESIDUAL_FLAGS = [
    (False, False, False),
    (False, True, False),
    (True, False, False),
    (True, True, False),
    (True, True, True),
]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("scale,learnable_weight,learnable_scale", RESIDUAL_FLAGS)
def test_residual_on_manifold(dtype, scale, learnable_weight, learnable_scale):
    """Output lies on the hyperboloid across the non-degenerate flag combinations."""
    atol = 4e-3 if dtype == jnp.float32 else 1e-7
    c = 0.5
    x = _make_points(jax.random.PRNGKey(12), 8, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(13), 8, 6, dtype, c)

    module = HyperboloidResidual(learnable_weight=learnable_weight, scale=scale, learnable_scale=learnable_scale)
    out = module(x, y, c)

    assert _check_on_hyperboloid(out, c=c, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_learnable_gradients(dtype):
    """Finite gradients flow to the learnable w_y and gamma raw params."""
    c = 1.0
    x = _make_points(jax.random.PRNGKey(16), 4, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(17), 4, 6, dtype, c)

    module = HyperboloidResidual(learnable_weight=True, scale=True, learnable_scale=True)

    def loss_fn(mod):
        out = mod(x, y, c=c)
        return jnp.sum(out**2)

    loss, grads = nnx.value_and_grad(loss_fn)(module)

    assert jnp.isfinite(loss)
    assert jnp.isfinite(grads.w_y_raw[...])
    assert jnp.isfinite(grads.gamma_raw[...])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_w_y_slides_monotonically_toward_y(dtype):
    """Raising w_y moves the output monotonically toward y and away from x.

    Geometric oracle for the LResNet weighted midpoint: the output is a point on
    the geodesic-like family interpolating x (w_y -> 0) and y (w_y -> inf), so the
    geodesic distance to y must strictly decrease and the distance to x strictly
    increase as w_y grows. A forward that ignores y (or that collapses to one of
    its inputs) cannot produce this ordering.
    """
    c = 1.0
    x = _make_points(jax.random.PRNGKey(18), 8, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(19), 8, 6, dtype, c)
    slack = 1e-3 if dtype == jnp.float32 else 1e-9

    prev_to_y, prev_to_x = None, None
    for w_y in [0.25, 0.5, 1.0, 2.0, 4.0]:
        out = HyperboloidResidual(learnable_weight=False, init_w_y=w_y)(x, y, c)
        to_y = _dists(out, y, c, dtype)
        to_x = _dists(out, x, c, dtype)
        if prev_to_y is not None:
            assert jnp.all(to_y < prev_to_y - slack), f"dist to y did not decrease at w_y={w_y}"
            assert jnp.all(to_x > prev_to_x + slack), f"dist to x did not increase at w_y={w_y}"
        prev_to_y, prev_to_x = to_y, to_x

    # w_y = 1 is the unweighted midpoint: equidistant from both endpoints.
    mid = HyperboloidResidual(learnable_weight=False, init_w_y=1.0)(x, y, c)
    atol = 4e-3 if dtype == jnp.float32 else 1e-9
    assert jnp.allclose(_dists(mid, x, c, dtype), _dists(mid, y, c, dtype), atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_output_depends_on_y(dtype):
    """The residual branch must actually enter the output.

    Regression guard for a silent no-op: dropping the ``w_y * y`` term from
    ``lorentz_residual`` leaves ``ave = x``, whose normalization returns ``x``
    unchanged for on-manifold inputs -- the module becomes the identity while
    every shape / manifold-constraint / gradient test still passes.
    """
    atol = 4e-3 if dtype == jnp.float32 else 1e-6
    c = 0.7
    x = _make_points(jax.random.PRNGKey(30), 8, 6, dtype, c)
    y_a = _make_points(jax.random.PRNGKey(31), 8, 6, dtype, c)
    y_b = _make_points(jax.random.PRNGKey(32), 8, 6, dtype, c)

    module = HyperboloidResidual(learnable_weight=False, init_w_y=1.0)
    out_a = module(x, y_a, c)
    out_b = module(x, y_b, c)

    assert not jnp.allclose(out_a, x, atol=atol), "residual output equals the skip branch (y ignored)"
    assert not jnp.allclose(out_a, out_b, atol=atol), "residual output is invariant to y"
    # The gamma=1 scaled path must stay y-sensitive too (lorentz_scale is a pure spatial rescale).
    scaled = HyperboloidResidual(learnable_weight=False, init_w_y=1.0, scale=True, init_gamma=1.0)
    assert not jnp.allclose(scaled(x, y_a, c), x, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_softplus_keeps_weight_safe(dtype):
    """Even a strongly negative raw weight stays on-manifold (softplus > 0).

    This is the whole reason for the module: a raw nnx.Param(w_y) could drift
    negative, where the residual returns NaN (spacelike combination) or a
    valid-looking but wrong point (past-directed combination); the softplus
    reparameterization makes that impossible.
    """
    atol = 4e-3 if dtype == jnp.float32 else 1e-7
    c = 1.0
    x = _make_points(jax.random.PRNGKey(20), 8, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(21), 8, 6, dtype, c)

    module = HyperboloidResidual(learnable_weight=True, init_w_y=1.0)
    # Simulate a training trajectory that drove the raw param very negative.
    module.w_y_raw = nnx.Param(jnp.asarray(-50.0, dtype=dtype))

    out = module(x, y, c)

    assert jnp.isfinite(out).all()
    assert _check_on_hyperboloid(out, c=c, atol=atol)


def test_residual_init_validation():
    """Constructor rejects invalid init values."""
    with pytest.raises(ValueError):
        HyperboloidResidual(init_w_y=-1.0)
    with pytest.raises(ValueError):
        HyperboloidResidual(learnable_weight=True, init_w_y=0.0)
    with pytest.raises(ValueError):
        HyperboloidResidual(init_gamma=0.0)


# --------------------------------------------------------------------------- #
# Large scaled radius: accuracy against float64, never finiteness
#
# Dimension key: A ambient dim (= D + 1)   D spatial dim
# --------------------------------------------------------------------------- #


def _polar_point(a, u_D, c, dtype=jnp.float64):
    """On-sheet point ``x = (cosh a, sinh a * u)/sqrt(c)``, ``||u|| = 1``, built in float64.

    Exactly on the sheet by construction and ``sqrt(c) d(0, x) = a``, so a test can place a
    point at a named scaled geodesic radius rather than at a spatial norm.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))
    a = jnp.asarray(a, dtype=jnp.float64)
    return jnp.concatenate([(jnp.cosh(a) / sqrt_c)[None], (jnp.sinh(a) / sqrt_c) * u_D]).astype(dtype)


def _unit(seed, d):
    """Unit float64 direction, shape (D,)."""
    u_D = jax.random.normal(jax.random.PRNGKey(seed), (d,), dtype=jnp.float64)
    return u_D / jnp.linalg.norm(u_D)


def _geodesic(p_A, q_A, c):
    """Geodesic distance between two hyperboloid points, evaluated in float64."""
    return float(get_hyperboloid(jnp.float64).dist(jnp.asarray(p_A, jnp.float64), jnp.asarray(q_A, jnp.float64), c))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_lorentz_residual_radial_pair_at_radius_9_matches_float64(seed):
    """Two points on one geodesic ray at ``sqrt(c) d = 9``, 0.3 nats apart: geodesic accuracy.

    A radial pair is where ``<x - y, x - y>_L`` cancels hardest: the two points share a
    direction, so the whole Minkowski square is carried by the radial gap and the literal
    ``-d_0^2 + ||d_s||^2`` reads it off two ``O(e^{2a})`` squares. The failure it produced was
    finite and plausible -- an ordinary hyperboloid point in the wrong place -- so the assertion
    is on the geodesic distance to the float64 result, not on finiteness.

    Measured (c = 0.5, D = 64, seeds 0-3): 2.5e-4 ... 3.1e-4. The pre-fix spelling of the same
    function is 1.6e-2 ... 6.1e-2 on these inputs.

    The ``HyperboloidResidual`` module is checked on the same inputs: it is a thin wrapper, and the
    point is that the layer a user actually calls inherits the accuracy.
    """
    c, d, a, gap = 0.5, 64, 9.0, 0.3
    u_D = _unit(seed, d)
    x64_A, y64_A = _polar_point(a, u_D, c), _polar_point(a + gap, u_D, c)
    x32_A, y32_A = x64_A.astype(jnp.float32), y64_A.astype(jnp.float32)

    err = _geodesic(hyperboloid_residual(x32_A, y32_A, c, w_y=1.0), hyperboloid_residual(x64_A, y64_A, c, w_y=1.0), c)
    assert err < 1e-3, f"float32 residual {err:.2e} geodesic from the float64 one"

    module = HyperboloidResidual(learnable_weight=False, init_w_y=1.0)
    mod_err = _geodesic(module(x32_A, y32_A, c), module(x64_A, y64_A, c), c)
    assert mod_err < 1e-3, f"float32 HyperboloidResidual {mod_err:.2e} geodesic from the float64 one"


@pytest.mark.parametrize("w_y", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("c", [0.5, 1.0])
def test_lorentz_residual_matches_literal_definition_float64(c, w_y):
    """float64 ``lorentz_residual`` equals the literal definition, computed in NumPy.

    Definition pin rather than an accuracy pin: ``ave = x + w_y y``, then
    ``z = ave / sqrt(-c <ave, ave>_L)`` with the time slot rebuilt from the spatial part (what
    ``spatial_to_hyperboloid`` does). It fixes what the function *means* independently of how
    the normalizer is spelled, so a future rewrite of the normalizer has to keep reproducing it.

    Generic directions and radii at or below 3, so the literal reference is itself accurate:
    its cancellation is ``eps64 * cosh^2(a)``, which for a radial pair at ``a = 9`` is 4e-9 and
    would make the *reference* the inaccurate side. Measured: at or below 1.1e-15.
    """
    d = 5
    k_a, k_u = jax.random.split(jax.random.PRNGKey(int(10 * c) + int(10 * w_y)))
    a_2 = jax.random.uniform(k_a, (2,), minval=0.5, maxval=3.0, dtype=jnp.float64)
    u_2D = jax.random.normal(k_u, (2, d), dtype=jnp.float64)
    u_2D = u_2D / jnp.linalg.norm(u_2D, axis=-1, keepdims=True)
    x_A, y_A = _polar_point(a_2[0], u_2D[0], c), _polar_point(a_2[1], u_2D[1], c)

    got_A = hyperboloid_residual(x_A, y_A, c, w_y=w_y)

    ave_A = np.asarray(x_A, np.float64) + w_y * np.asarray(y_A, np.float64)
    mink = -(ave_A[0] ** 2) + np.sum(ave_A[1:] ** 2)
    z_s_D = ave_A[1:] / np.sqrt(-c * mink)
    ref_A = jnp.asarray(np.concatenate([[np.sqrt(np.sum(z_s_D**2) + 1.0 / c)], z_s_D]))

    err = _geodesic(got_A, ref_A, c)
    assert err < 1e-12, f"c={c}, w_y={w_y}: residual {err:.2e} geodesic from the literal definition"


# --------------------------------------------------------------------------- #
# Per-point weights, exp scale parameterization, call-time weight (HELM)
#
# Dimension key: B batch  L sequence  A ambient dim (= D + 1)  D spatial dim
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("trailing_axis", [False, True])
def test_lorentz_residual_per_point_weight_matches_scalar_loop(dtype, trailing_axis):
    """A weight array of shape (B, L) or (B, L, 1) equals one scalar-weight call per point."""
    atol = 1e-6 if dtype == jnp.float32 else 1e-12
    c = 0.7
    x_BLA = _make_points(jax.random.PRNGKey(40), 12, 6, dtype, c).reshape(3, 4, 6)
    y_BLA = _make_points(jax.random.PRNGKey(41), 12, 6, dtype, c).reshape(3, 4, 6)
    w_BL = jax.random.uniform(jax.random.PRNGKey(42), (3, 4), minval=0.1, maxval=3.0, dtype=dtype)
    w_arg = w_BL[..., None] if trailing_axis else w_BL

    out_BLA = hyperboloid_residual(x_BLA, y_BLA, c, w_y=w_arg)

    assert out_BLA.shape == x_BLA.shape
    for b in range(3):
        for i in range(4):
            ref_A = hyperboloid_residual(x_BLA[b, i], y_BLA[b, i], c, w_y=w_BL[b, i])
            assert jnp.allclose(out_BLA[b, i], ref_A, atol=atol), f"point ({b}, {i})"


@pytest.mark.parametrize(
    "make_weight",
    [
        lambda: np.float64(0.7),
        lambda: jnp.asarray(0.7, dtype=jnp.float64),
        lambda: jnp.full((4,), 0.7, dtype=jnp.float64),
        lambda: np.full((4, 1), 0.7),
    ],
    ids=["numpy_scalar", "jax_0d", "per_point", "numpy_per_point_keepdim"],
)
def test_lorentz_residual_float64_weight_keeps_float32_output(make_weight):
    """The input's dtype decides: a float64 weight does not promote a float32 residual.

    Regression: ``x + w_y * y`` promoted the output to float64 under x64 for every float64 weight
    that is not a plain Python number.
    """
    c = 0.7
    spatial = jax.random.normal(jax.random.PRNGKey(0), (2, 4, 5), dtype=jnp.float32)
    x, y = spatial_to_hyperboloid(spatial[0], c, c_out=c), spatial_to_hyperboloid(spatial[1], c, c_out=c)
    out = hyperboloid_residual(x, y, c, w_y=make_weight())
    assert out.dtype == jnp.float32
    # Same value as the float32 weight; the weakly typed Python number agrees to rounding.
    assert jnp.array_equal(out, hyperboloid_residual(x, y, c, w_y=jnp.asarray(0.7, dtype=jnp.float32)))
    np.testing.assert_allclose(np.asarray(out), np.asarray(hyperboloid_residual(x, y, c, w_y=0.7)), rtol=2e-6)


def test_lorentz_residual_weakly_typed_weight_is_left_alone():
    """A weakly typed weight never promotes, so it is not cast: same bits as the Python number.

    Casting it to float32 first would round ``1 + w`` before the term ``-(1 + w)^2 / c`` is formed
    and move a float32 output by about two rounding steps under x64.
    """
    c = 0.7
    spatial = jax.random.normal(jax.random.PRNGKey(0), (2, 4, 5), dtype=jnp.float32)
    x, y = spatial_to_hyperboloid(spatial[0], c, c_out=c), spatial_to_hyperboloid(spatial[1], c, c_out=c)
    weak = jnp.asarray(0.7)
    assert weak.weak_type
    assert jnp.array_equal(hyperboloid_residual(x, y, c, w_y=weak), hyperboloid_residual(x, y, c, w_y=0.7))
    # As a jit argument the Python number is traced weakly typed: same bits as the weak array under jit.
    jitted = jax.jit(lambda w: hyperboloid_residual(x, y, c, w_y=w))
    assert jitted(0.7).dtype == jnp.float32
    assert jnp.array_equal(jitted(0.7), jitted(weak))


def test_lorentz_residual_weight_shape_validation():
    """A weight array that is neither per-point nor scalar is rejected, not silently broadcast."""
    c = 1.0
    x_BLA = _make_points(jax.random.PRNGKey(43), 12, 6, jnp.float32, c).reshape(3, 4, 6)
    with pytest.raises(ValueError):
        hyperboloid_residual(x_BLA, x_BLA, c, w_y=jnp.ones((4,), dtype=jnp.float32))
    # (S, 1) on (B, S, A) with B == S: a trailing-axis-only check would turn it into (S, 1, 1) and
    # silently align it with the batch axis.
    x_SSA = _make_points(jax.random.PRNGKey(56), 16, 6, jnp.float32, c).reshape(4, 4, 6)
    with pytest.raises(ValueError):
        hyperboloid_residual(x_SSA, x_SSA, c, w_y=jnp.ones((4, 1), dtype=jnp.float32))
    # A single point takes a scalar weight (0-d array or Python float) unchanged.
    x_A = x_BLA[0, 0]
    assert jnp.allclose(hyperboloid_residual(x_A, x_A, c, w_y=jnp.asarray(0.5)), hyperboloid_residual(x_A, x_A, c, w_y=0.5))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_exp_scale_matches_softplus_at_init(dtype):
    """At the same init values (w_y = 1, gamma = 2) the exp scale parameterization gives the default output."""
    atol = 1e-5 if dtype == jnp.float32 else 1e-10
    c = 1.0
    x = _make_points(jax.random.PRNGKey(44), 8, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(45), 8, 6, dtype, c)
    kwargs = dict(init_w_y=1.0, scale=True, init_gamma=2.0, learnable_scale=True, param_dtype=dtype)

    default = HyperboloidResidual(**kwargs)(x, y, c)
    other = HyperboloidResidual(**kwargs, scale_parameterization="exp")(x, y, c)

    assert jnp.allclose(other, default, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_exp_scale_gradients(dtype):
    """Gradients reach the exp gamma and agree with the softplus-gamma ones by the chain rule.

    Same loss at the same (w_y, gamma): dL/dgamma = grad_exp / gamma = grad_softplus / sigmoid(raw_gamma);
    the softplus w_y is identical in both modules, so its gradients must be equal.
    """
    rtol = 1e-4 if dtype == jnp.float32 else 1e-9
    c = 1.0
    x = _make_points(jax.random.PRNGKey(46), 4, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(47), 4, 6, dtype, c)
    kwargs = dict(init_w_y=0.8, scale=True, init_gamma=1.5, learnable_scale=True, param_dtype=dtype)
    softplus_mod = HyperboloidResidual(**kwargs)
    helm_mod = HyperboloidResidual(**kwargs, scale_parameterization="exp")

    def loss_fn(mod):
        return jnp.sum(mod(x, y, c=c)[..., 1:] ** 2)

    g_sp = nnx.grad(loss_fn)(softplus_mod)
    g_helm = nnx.grad(loss_fn)(helm_mod)

    g_w_helm, g_gamma_helm = g_helm.w_y_raw[...], g_helm.gamma_raw[...]
    assert jnp.isfinite(g_w_helm) and jnp.abs(g_w_helm) > 0
    assert jnp.isfinite(g_gamma_helm) and jnp.abs(g_gamma_helm) > 0
    dl_dgamma = g_sp.gamma_raw[...] / jax.nn.sigmoid(softplus_mod.gamma_raw[...])
    assert jnp.allclose(g_w_helm, g_sp.w_y_raw[...], rtol=rtol)
    assert jnp.allclose(g_gamma_helm / jnp.exp(helm_mod.gamma_raw[...]), dl_dgamma, rtol=rtol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_call_time_weight_override(dtype):
    """`weight=` replaces the module's own w_y, as a scalar or one weight per point."""
    atol = 1e-6 if dtype == jnp.float32 else 1e-12
    c = 0.5
    x = _make_points(jax.random.PRNGKey(50), 8, 6, dtype, c)
    y = _make_points(jax.random.PRNGKey(51), 8, 6, dtype, c)
    module = HyperboloidResidual(init_w_y=1.0, scale=True, init_gamma=2.0)

    fixed = HyperboloidResidual(learnable_weight=False, init_w_y=0.3, scale=True, init_gamma=2.0)
    assert jnp.allclose(module(x, y, c, weight=0.3), fixed(x, y, c), atol=atol)

    w_B = jax.random.uniform(jax.random.PRNGKey(52), (8,), minval=0.1, maxval=2.0, dtype=dtype)
    # Independent float64 NumPy oracle from the documented formula: ave = x + w y,
    # out = ave / (sqrt(c) sqrt(-<ave, ave>_L)), space *= gamma, time = sqrt(|space|^2 + 1/c).
    x_BA, y_BA = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ave_BA = x_BA + np.asarray(w_B, np.float64)[:, None] * y_BA
    mink_B1 = -(ave_BA[:, :1] ** 2) + np.sum(ave_BA[:, 1:] ** 2, axis=-1, keepdims=True)
    unit_BA = ave_BA / (np.sqrt(c) * np.sqrt(-mink_B1))
    space_BD = 2.0 * unit_BA[:, 1:]
    time_B1 = np.sqrt(np.sum(space_BD**2, axis=-1, keepdims=True) + 1.0 / c)
    expected_BA = np.concatenate([time_B1, space_BD], axis=-1)
    assert_atol = 1e-5 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(np.asarray(module(x, y, c, weight=w_B), np.float64), expected_BA, atol=assert_atol)
    np.testing.assert_allclose(np.asarray(module(x, y, c, weight=w_B[:, None]), np.float64), expected_BA, atol=assert_atol)


def test_residual_parameterization_validation():
    """Unknown scale parameterizations are rejected; the removed weight_parameterization argument is a TypeError."""
    with pytest.raises(ValueError):
        HyperboloidResidual(scale_parameterization="identity")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HyperboloidResidual(weight_parameterization="identity")  # type: ignore[call-arg]


def _helm_lresnet_numpy(x_NA, y_NA, w_y, k, scale, learned_scale):
    """Transcription of HELM's ``LResNet.forward`` (hypercore/nn/conv/conv_util_layers.py) in float64 NumPy.

    HELM's manifold constant ``k`` is ``1/c``: points satisfy ``<x, x>_L = -k``. ``scale`` is the fixed
    factor, or the raw log-scale when ``learned_scale`` (``x_space = exp(scale) * x_space``).
    """
    x_NA, y_NA = np.asarray(x_NA, np.float64), np.asarray(y_NA, np.float64)
    ave_NA = x_NA + y_NA * w_y
    l_inner_N1 = -(ave_NA[..., :1] ** 2) + np.sum(ave_NA[..., 1:] ** 2, axis=-1, keepdims=True)
    denom_N1 = np.sqrt(np.maximum(np.abs(-l_inner_N1), 1e-4))
    out_NA = np.sqrt(k) * ave_NA / denom_N1
    s = np.exp(scale) if learned_scale else scale
    space_ND = s * out_NA[..., 1:]
    time_N1 = np.sqrt(np.maximum(np.sum(space_ND**2, axis=-1, keepdims=True) + k, 1e-4))
    return np.concatenate([time_N1, space_ND], axis=-1)


# The three HELM uses: block residual (learnable w_y, fixed scale sqrt(D)); MoE weighted sum
# (per-token weight, fixed scale 2); shared + routed combine (learnable w_y, learnable exp scale).
HELM_CONFIGS = ["block_residual", "moe_weighted_sum", "add_experts"]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("config", HELM_CONFIGS)
def test_residual_matches_helm_lresnet(dtype, c, config):
    """The forward pass matches HELM's LResNet (literal |<ave, ave>_L| clamp form) for w_y >= 0 at normal radii."""
    rtol, atol = (1e-4, 1e-5) if dtype == jnp.float32 else (1e-10, 1e-12)
    d = 8
    x_NA = _make_points(jax.random.PRNGKey(53), 16, d + 1, dtype, c)
    y_NA = _make_points(jax.random.PRNGKey(54), 16, d + 1, dtype, c)
    k = 1.0 / c

    if config == "block_residual":
        module = HyperboloidResidual(
            init_w_y=0.7, scale=True, init_gamma=math.sqrt(d), param_dtype=dtype
        )  # softplus w_y = 0.7
        got = module(x_NA, y_NA, c)
        ref = _helm_lresnet_numpy(x_NA, y_NA, 0.7, k, math.sqrt(d), learned_scale=False)
    elif config == "moe_weighted_sum":
        w_N1 = jax.random.uniform(jax.random.PRNGKey(55), (16, 1), minval=0.05, maxval=1.0, dtype=dtype)
        module = HyperboloidResidual(learnable_weight=False, scale=True, init_gamma=2.0)
        got = module(x_NA, y_NA, c, weight=w_N1)
        ref = _helm_lresnet_numpy(x_NA, y_NA, np.asarray(w_N1, np.float64), k, 2.0, learned_scale=False)
    else:
        module = HyperboloidResidual(
            init_w_y=1.3, scale=True, init_gamma=2.0, learnable_scale=True, scale_parameterization="exp", param_dtype=dtype
        )
        module.gamma_raw = nnx.Param(jnp.asarray(0.4, dtype=dtype))  # exp(0.4) ~ 1.49, off init
        got = module(x_NA, y_NA, c)
        ref = _helm_lresnet_numpy(x_NA, y_NA, 1.3, k, 0.4, learned_scale=True)

    np.testing.assert_allclose(np.asarray(got, np.float64), ref, rtol=rtol, atol=atol)


# --------------------------------------------------------------------------- #
# Normalizer without abs() / floor: bit-identical for w_y >= 0, NaN when spacelike
#
# Dimension key: N points  A ambient dim (= D + 1)  D spatial dim
# --------------------------------------------------------------------------- #


def _abs_floor_lorentz_residual(x_NA, y_NA, w_N1, c, eps=1e-7):
    """The earlier ``lorentz_residual`` body, normalizing by ``sqrt(floor_at(c * |mink|, eps))``."""
    ave_s_ND = x_NA[..., 1:] + w_N1 * y_NA[..., 1:]
    dd_N1 = _lorentz_sqdist_polar(x_NA, y_NA, c)[..., None]
    mink_N1 = -((1.0 + w_N1) ** 2) / c - w_N1 * dd_N1
    denom_N1 = jnp.sqrt(floor_at(c * jnp.abs(mink_N1), eps))
    return spatial_to_hyperboloid(ave_s_ND / denom_N1, c, c_out=c)


def _radius_pairs(c, dtype, d=6):
    """Pairs at scaled radii 0.05 ... 8 (spatial norm up to sinh(8)/sqrt(0.1) = 4.7e3), shape (N, A)."""
    a_R = [0.05, 1.0, 4.0, 7.6, 8.0]
    x_NA = jnp.stack([_polar_point(a, _unit(100 + i, d), c, dtype) for i, a in enumerate(a_R)])
    y_NA = jnp.stack([_polar_point(a, _unit(200 + i, d), c, dtype) for i, a in enumerate(a_R[::-1])])
    return x_NA, y_NA


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("w_y", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_lorentz_residual_bit_identical_to_abs_floor_form(dtype, w_y, c):
    """For ``w_y >= 0`` dropping the ``abs()`` and the floor changes no bit, eager or jitted.

    ``-c<ave, ave>_L >= (1 + w_y)^2 >= 1`` there, so both were inactive. Checked with a scalar
    weight and with per-point weights (shape ``(N,)``, compared with the ``(N, 1)`` old form).
    """
    x_NA, y_NA = _radius_pairs(c, dtype)
    w_N = jnp.asarray([w_y, 0.3 * w_y, 5.0 * w_y, 1e-3 * w_y, w_y], dtype=dtype)
    residual_jit = jax.jit(hyperboloid_residual, static_argnums=(2,))
    old_jit = jax.jit(_abs_floor_lorentz_residual, static_argnums=(3,))
    cases = [
        (hyperboloid_residual(x_NA, y_NA, c, w_y=w_y), _abs_floor_lorentz_residual(x_NA, y_NA, w_y, c)),
        (hyperboloid_residual(x_NA, y_NA, c, w_y=w_N), _abs_floor_lorentz_residual(x_NA, y_NA, w_N[:, None], c)),
        (residual_jit(x_NA, y_NA, c, w_y=jnp.asarray(w_y, dtype)), old_jit(x_NA, y_NA, jnp.asarray(w_y, dtype), c)),
        (residual_jit(x_NA, y_NA, c, w_y=w_N), old_jit(x_NA, y_NA, w_N[:, None], c)),
    ]
    for i, (new_NA, old_NA) in enumerate(cases):
        assert np.asarray(new_NA).tobytes() == np.asarray(old_NA).tobytes(), f"case {i}: {new_NA} != {old_NA}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("w_y,a_y", [(-1.0, 1.1), (-0.5, 1.5)])
def test_lorentz_residual_spacelike_combination_is_nan(dtype, w_y, a_y):
    """A negative ``w_y`` that makes ``x + w_y y`` spacelike gives NaN, not a hyperboloid point.

    ``w_y = -1`` is spacelike for every ``x != y``; ``w_y = -0.5`` once the points are far enough
    apart (here ~2.5 nats). Regression: the normalizer was ``sqrt(floor_at(c |<ave, ave>_L|, eps))``,
    which turned the spacelike ``ave`` into a finite, valid-looking point, as the HELM / LResNet
    reference's ``.abs()`` does. The module's call-time ``weight=`` override inherits the NaN.
    """
    c, d = 1.0, 6
    x_A = _polar_point(1.0, _unit(300, d), c, dtype)
    y_A = _polar_point(a_y, _unit(301, d), c, dtype)
    ave_A = np.asarray(x_A, np.float64) + w_y * np.asarray(y_A, np.float64)
    assert np.sum(ave_A[1:] ** 2) - ave_A[0] ** 2 > 0.1  # the combination is clearly spacelike

    assert jnp.isnan(hyperboloid_residual(x_A, y_A, c, w_y=w_y)).all()
    assert jnp.isnan(jax.jit(hyperboloid_residual, static_argnums=(2,), static_argnames="w_y")(x_A, y_A, c, w_y=w_y)).all()

    module = HyperboloidResidual(param_dtype=dtype)
    assert jnp.isnan(module(x_A, y_A, c, weight=w_y)).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("w_y", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_lorentz_residual_gradients_match_abs_floor_form(dtype, w_y, c):
    """For ``w_y >= 0`` the gradients with respect to ``x``, ``y`` and ``w_y`` match the old form.

    ``d(c |m|)/dm = -c`` for ``m < 0`` and the floor passes the gradient through above ``eps``,
    so the backward multiplies by the same ``-c`` as ``d(-c m)/dm``: bit-identical in eager mode.
    Under ``jit``, XLA compiles the two graphs differently (at ``c = 1`` it drops the multiply by
    ``c``), and a few entries move by rounding: at most 1.5e-6 (float32) / 1.5e-15 (float64) of
    the pair's largest entry over the probe grid, less than the old form's own eager-vs-jit gap
    (up to 2.5e-5 / 2.1e-14). Under ``jit`` the test therefore bounds the difference instead.
    """
    x_NA, y_NA = _radius_pairs(c, dtype)
    cot_NA = jax.random.normal(jax.random.PRNGKey(400), x_NA.shape, dtype=dtype)
    w_N = jnp.asarray([w_y, 0.3 * w_y, 5.0 * w_y, 1e-3 * w_y, w_y], dtype=dtype)
    rtol = 1e-5 if dtype == jnp.float32 else 1e-13

    def new_loss(x, y, w):
        return jnp.sum(cot_NA * hyperboloid_residual(x, y, c, w_y=w))

    def old_loss(x, y, w):
        return jnp.sum(cot_NA * _abs_floor_lorentz_residual(x, y, w[..., None] if jnp.ndim(w) else w, c))

    for w in (jnp.asarray(w_y, dtype), w_N):
        for jit in (False, True):
            new_grad, old_grad = jax.grad(new_loss, argnums=(0, 1, 2)), jax.grad(old_loss, argnums=(0, 1, 2))
            if jit:
                new_grad, old_grad = jax.jit(new_grad), jax.jit(old_grad)
            for name, g_new, g_old in zip("xyw", new_grad(x_NA, y_NA, w), old_grad(x_NA, y_NA, w), strict=True):
                msg = f"d/d{name}, w.ndim={w.ndim}, jit={jit}"
                if not jit:
                    assert np.asarray(g_new).tobytes() == np.asarray(g_old).tobytes(), msg
                else:
                    scale = float(jnp.max(jnp.abs(g_old)))
                    assert float(jnp.max(jnp.abs(g_new - g_old))) <= rtol * scale, msg


# --------------------------------------------------------------------------- #
# Derivative at w_y = 0
#
# Dimension key: N points  A ambient dim (= D + 1)
# --------------------------------------------------------------------------- #


def test_residual_w_y_gradient_nonzero_at_zero_matches_finite_differences():
    """At w_y = 0 the gradient with respect to the call-time weight is nonzero and matches central finite differences.

    Float64; the weight enters through the call-time ``weight=`` override of a fixed-weight module
    (``init_w_y = 0`` is allowed there). The oracle evaluates the forward at w_y = +-h (the -h side
    is still timelike for these x != y).
    """
    dtype, c, h = jnp.float64, 1.0, 1e-6
    x_NA = _make_points(jax.random.PRNGKey(502), 8, 6, dtype, c)
    y_NA = _make_points(jax.random.PRNGKey(503), 8, 6, dtype, c)
    cot_NA = jax.random.normal(jax.random.PRNGKey(504), x_NA.shape, dtype=dtype)
    module = HyperboloidResidual(learnable_weight=False, init_w_y=0.0, param_dtype=dtype)

    def loss(weight):
        return jnp.sum(cot_NA * module(x_NA, y_NA, c, weight=weight))

    grad_ad = float(jax.grad(loss)(jnp.asarray(0.0, dtype=dtype)))
    grad_fd = float((loss(h) - loss(-h)) / (2 * h))
    assert abs(grad_fd) > 1e-2
    assert np.isclose(grad_ad, grad_fd, rtol=1e-7)


# ---------------------------------------------------------------------------
# 2.0 signatures: required arguments
# ---------------------------------------------------------------------------


def test_residual_call_needs_c_and_weight_is_keyword_only():
    module = HyperboloidResidual()
    x = spatial_to_hyperboloid(jnp.zeros((2, 4)), 1.0, c_out=1.0)
    with pytest.raises(TypeError, match="'c'"):
        module(x, x)
    with pytest.raises(TypeError):
        module(x, x, 1.0, 0.5)  # weight is keyword-only
    with pytest.raises(TypeError):
        HyperboloidResidual(1.0)  # keyword-only constructor


def test_residual_dtype_casts_both_branches_and_none_follows_promotion():
    """An explicit ``dtype`` casts ``x`` and ``y``; ``None`` leaves both as given (type promotion)."""
    c = 1.0
    x32 = _make_points(jax.random.PRNGKey(20), 4, 5, jnp.float32, c)
    y64 = _make_points(jax.random.PRNGKey(21), 4, 5, jnp.float64, c)
    assert HyperboloidResidual()(x32, y64, c).dtype == jnp.float64
    out32 = HyperboloidResidual(dtype=jnp.float32)(x32, y64, c)
    assert out32.dtype == jnp.float32
    np.testing.assert_array_equal(out32, HyperboloidResidual()(x32, y64.astype(jnp.float32), c))
