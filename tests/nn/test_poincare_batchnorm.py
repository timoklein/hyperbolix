"""Tests for Poincaré batch normalization layer and helpers.

Dimension key:
  B: batch size     H: height     W: width
  C: channels       N: flattened (B*H*W)

The ``make_poincare_points`` / ``make_tangent_input`` factories come from
``tests/nn/conftest.py`` (shared with ``test_poincare_conv.py``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Euclidean, HalfSpace, Klein, Poincare
from hyperbolix.nn.poincare_batchnorm import (
    PoincareBatchNorm2D,
    frechet_variance,
    poincare_midpoint,
)

# ============================================================================
# Midpoint Tests
# ============================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_midpoint_on_manifold(make_poincare_points, dtype):
    """Midpoint lies on the Poincaré ball."""
    key = jax.random.PRNGKey(42)
    c = 1.0
    manifold = Poincare(dtype=dtype)
    x_NC = make_poincare_points(key, (16, 8), c, dtype)

    mid_C = poincare_midpoint(x_NC, c)

    assert mid_C.shape == (8,)
    assert manifold.is_in_manifold(mid_C, c, atol=1e-4)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_midpoint_identical_points(make_poincare_points, dtype):
    """Midpoint of N copies of the same point equals that point."""
    key = jax.random.PRNGKey(0)
    c = 1.0
    single = make_poincare_points(key, (4,), c, dtype)  # (C,)
    repeated_NC = jnp.tile(single, (10, 1))  # (10, C)

    mid_C = poincare_midpoint(repeated_NC, c)

    atol = 1e-3 if dtype == jnp.float32 else 1e-7
    assert jnp.allclose(mid_C, single, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_midpoint_equidistant_two_points(dtype):
    """Midpoint of two points is geodesically equidistant from both.

    Regression guard: the old ``Σλ²x/Σλ²`` formula gave (0.8686, 0) for this
    pair — geodesic distances 0.289 / 2.655 — because the λ² weighting drags
    the mean toward boundary points. The gyromidpoint has the closed form
    ``tanh(atanh(0.9)/2)·e₁`` here.
    """
    c = 1.0
    manifold = Poincare(dtype=dtype)
    x_NC = jnp.array([[0.9, 0.0], [0.0, 0.0]], dtype=dtype)

    mid_C = poincare_midpoint(x_NC, c)

    atol = 4e-3 if dtype == jnp.float32 else 1e-7
    expected_x = jnp.tanh(jnp.arctanh(jnp.asarray(0.9, dtype=dtype)) / 2.0)
    assert jnp.allclose(mid_C, jnp.array([expected_x, 0.0], dtype=dtype), atol=atol)

    d0 = manifold.dist(mid_C, x_NC[0], c)
    d1 = manifold.dist(mid_C, x_NC[1], c)
    assert jnp.allclose(d0, d1, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_midpoint_gradients(make_poincare_points, dtype):
    """Gradients through midpoint are finite."""
    key = jax.random.PRNGKey(1)
    c = 1.0
    x_NC = make_poincare_points(key, (8, 4), c, dtype)

    def loss_fn(x):
        mid = poincare_midpoint(x, c)
        return jnp.sum(mid**2)

    grads = jax.grad(loss_fn)(x_NC)
    assert jnp.all(jnp.isfinite(grads))


# ============================================================================
# Variance Tests
# ============================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.5, 1.0, 2.0], ids=["c0.5", "c1.0", "c2.0"])
def test_frechet_variance_two_symmetric_points(dtype, c):
    """Two antipodal points at geodesic distance d from the origin → var == d².

    Closed form, no library call on the reference side: ``dist_0(expmap_0(v)) =
    2‖v‖`` on this ball (the λ(0) = 2 conformal factor is inside the map), so
    ``x = {p, -p}`` with ``p = expmap_0(v)`` sits at ``d = 2‖v‖`` from the
    origin and the Fréchet variance about the origin is exactly ``d²`` — for
    every curvature, since the radius is set by the tangent vector.

    The absolute-value anchor the variance never had: the previous tests were
    ``var >= 0`` (true of the constant 0) and ``var(identical points) < 1e-6``
    (also true of the constant 0), so ``frechet_variance ≡ 0`` passed both.
    """
    manifold = Poincare(dtype=dtype)
    v_C = jnp.array([0.45, 0.0, 0.0], dtype=dtype)
    d = 2.0 * float(jnp.linalg.norm(v_C))

    p_C = manifold.expmap_0(v_C, c)
    x_NC = jnp.stack([p_C, -p_C])
    origin_C = jnp.zeros((3,), dtype=dtype)

    var = frechet_variance(x_NC, origin_C, manifold, c)

    atol = 4e-3 if dtype == jnp.float32 else 1e-10
    assert jnp.allclose(var, d**2, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_frechet_variance_identical_points(make_poincare_points, dtype):
    """Variance of identical points is zero."""
    key = jax.random.PRNGKey(0)
    c = 1.0
    manifold = Poincare(dtype=dtype)
    single = make_poincare_points(key, (4,), c, dtype)
    repeated_NC = jnp.tile(single, (10, 1))

    var = frechet_variance(repeated_NC, single, manifold, c)
    assert var < 1e-6


# A point equal to the mean, the mean, and the metric there in the stored coordinates, per model (c, then the points).
_VARIANCE_MODELS = {
    "Poincare": (Poincare, lambda m, c: (2.0 / (1.0 - c * m @ m)) ** 2 * np.eye(m.size)),
    "Klein": (Klein, lambda m, c: np.eye(m.size) / (1.0 - c * m @ m) + c * np.outer(m, m) / (1.0 - c * m @ m) ** 2),
    "HalfSpace": (HalfSpace, lambda m, c: np.eye(m.size) / (c * m[-1] ** 2)),
    "Euclidean": (Euclidean, lambda m, c: np.eye(m.size)),
}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize(
    ("model", "c"),
    [("Poincare", 0.5), ("Poincare", 1.0), ("Poincare", 2.0), ("Klein", 1.0), ("HalfSpace", 1.0), ("Euclidean", 0.0)],
)
def test_frechet_variance_hessian_where_a_point_equals_the_mean(model, c, dtype):
    """The Hessian of the variance in a point that equals the mean is ``2·g/N``, ``g`` the metric there.

    Regression guard: the mean of ``dist ** 2`` gives the same value and gradient but a zero Hessian at that point,
    because ``dist`` has a kink at a coincident pair. Checked against the closed-form metric and against second
    differences of the float64 value.
    """
    cls, metric = _VARIANCE_MODELS[model]
    manifold = cls(dtype=dtype)
    gen = np.random.default_rng(5)
    n, dim = 8, 4
    if model == "HalfSpace":
        pts_ND = np.concatenate([gen.normal(size=(n, dim - 1)), gen.uniform(0.5, 2.0, size=(n, 1))], axis=1)
    else:
        pts_ND = 0.3 * gen.normal(size=(n, dim)) / np.sqrt(max(c, 1.0))
    mean_D = pts_ND[0].copy()
    pts_ND, mean_D = pts_ND.astype(np.dtype(jnp.dtype(dtype).name)), mean_D.astype(np.dtype(jnp.dtype(dtype).name))

    def variance_in_first(p_D, x_ND, m_D, man):
        return frechet_variance(jnp.asarray(x_ND).at[0].set(p_D), m_D, man, c)

    hess_DD = jax.hessian(variance_in_first)(jnp.asarray(mean_D), pts_ND, jnp.asarray(mean_D), manifold)
    hess_DD = np.asarray(hess_DD, np.float64)
    want_DD = 2.0 * metric(mean_D.astype(np.float64), c) / n
    rtol = 1e-6 if dtype == jnp.float32 else 1e-13
    np.testing.assert_allclose(hess_DD, want_DD, rtol=rtol, atol=rtol * np.max(np.abs(want_DD)))

    # Second differences of the float64 value, no autodiff: the four-point mixed stencil, step 1e-4 of the point scale.
    m64 = cls(dtype=jnp.float64)
    x64_ND, mean64_D = pts_ND.astype(np.float64), mean_D.astype(np.float64)
    h = 1e-4 * (mean64_D[-1] if model == "HalfSpace" else 1.0)
    f = jax.jit(jax.vmap(lambda p: variance_in_first(p, x64_ND, jnp.asarray(mean64_D), m64)))
    fd_DD = np.zeros((dim, dim))
    for i in range(dim):
        for j in range(dim):
            probes = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                p_D = mean64_D.copy()
                p_D[i] += si * h
                p_D[j] += sj * h
                probes.append(p_D)
            v = np.asarray(f(jnp.asarray(np.stack(probes))))
            fd_DD[i, j] = (v[0] - v[1] - v[2] + v[3]) / (4.0 * h * h)
    np.testing.assert_allclose(fd_DD, want_DD, rtol=1e-5, atol=1e-5 * np.max(np.abs(want_DD)))


# ============================================================================
# BatchNorm Tests
# ============================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_output_shape(make_tangent_input, dtype):
    """Output shape matches input shape (B, H, W, C)."""
    manifold = Poincare(dtype=dtype)
    bn = PoincareBatchNorm2D(dim=8, dtype=manifold.dtype)
    key = jax.random.PRNGKey(42)
    x_BHWC = make_tangent_input(key, (2, 4, 4, 8), dtype)

    out = bn(x_BHWC, 1.0)
    assert out.shape == (2, 4, 4, 8)


def test_poincare_bn_nnx_view_sets_eval_mode(make_tangent_input):
    """``nnx.view(..., use_running_average=True)`` reaches the layer through ``set_view``."""
    bn = PoincareBatchNorm2D(dim=8, dtype=jnp.float64)
    x_BHWC = make_tangent_input(jax.random.PRNGKey(42), (2, 4, 4, 8), jnp.float64)
    _ = bn(x_BHWC, 1.0)
    bn_view = nnx.view(bn, use_running_average=True)
    assert bn_view.use_running_average
    assert not bn.use_running_average
    assert jnp.array_equal(bn_view(x_BHWC, c=1.0), bn(x_BHWC, 1.0, use_running_average=True))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_output_finite_and_jit_matches_eager(make_tangent_input, dtype):
    """No NaN/Inf, and ``nnx.jit`` reproduces the eager output exactly.

    The jit leg is folded in here (was a separate shape-only ``jitted`` test):
    two freshly built layers with identical parameters are used so the
    running-statistic mutation in the first call cannot make the comparison
    trivially unequal.
    """
    manifold = Poincare(dtype=dtype)
    key = jax.random.PRNGKey(42)
    x_BHWC = make_tangent_input(key, (2, 4, 4, 8), dtype)

    bn_eager = PoincareBatchNorm2D(dim=8, dtype=manifold.dtype)
    bn_jit = PoincareBatchNorm2D(dim=8, dtype=manifold.dtype)

    @nnx.jit
    def forward(bn, x):
        return bn(x, c=1.0)

    out_eager = bn_eager(x_BHWC, 1.0)
    out_jit = forward(bn_jit, x_BHWC)

    assert jnp.all(jnp.isfinite(out_eager))
    assert jnp.allclose(out_jit, out_eager, atol=1e-6 if dtype == jnp.float32 else 1e-12)
    # The BatchStat mutation must also survive the jit boundary.
    assert jnp.allclose(bn_jit.running_var[...], bn_eager.running_var[...], atol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_poincare_bn_rescales_geodesic_radii_about_learned_mean(dtype):
    """``d(out_i, learned_mean) == scale · d(x_i, batch_midpoint)`` exactly.

    The layer's own algorithm (steps 4-7) is a logmap at the batch midpoint, a
    parallel transport to the learned mean, a radial rescale by
    ``sqrt(var / (batch_var + norm_eps))`` and an expmap at the learned mean. Parallel
    transport is a linear isometry and ``expmap`` is a radial isometry, so the
    geodesic radius about the learned mean is *exactly* the scaled input radius
    about the batch midpoint — an absolute oracle for the whole pipeline.

    Regression guard: every other test in this file (shape, finiteness,
    on-manifold after ``expmap_0``, finite gradients, running-stat mutation)
    passes when ``__call__`` returns its input unchanged. ``batch_var`` is
    recomputed here from ``manifold.dist`` rather than via ``frechet_variance``,
    so a ``frechet_variance ≡ 0`` mutation also fails this test.
    """
    c = 0.8
    C = 4
    manifold = Poincare(dtype=dtype)
    bn = PoincareBatchNorm2D(dim=C, param_dtype=dtype, dtype=manifold.dtype)
    bn.mean[...] = jnp.array([0.2, -0.1, 0.05, 0.3], dtype=dtype)
    bn.var[...] = jnp.asarray(0.25, dtype=dtype)

    x_BHWC = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 3, C), dtype=dtype) * 0.4

    out_BHWC = bn(x_BHWC, c, use_running_average=False)

    x_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_BHWC.reshape(-1, C), c)
    midpoint_C = poincare_midpoint(x_NC, c)
    d_in_N = jax.vmap(manifold.dist, in_axes=(0, None, None))(x_NC, midpoint_C, c)
    batch_var = jnp.mean(d_in_N**2)
    scale = jnp.sqrt(bn.var[...] / (batch_var + bn.norm_eps))

    learned_mean_C = manifold.expmap_0(bn.mean[...], c)
    out_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(out_BHWC.reshape(-1, C), c)
    d_out_N = jax.vmap(manifold.dist, in_axes=(0, None, None))(out_NC, learned_mean_C, c)

    atol = 4e-3 if dtype == jnp.float32 else 1e-9
    assert jnp.allclose(d_out_N, scale * d_in_N, atol=atol)
    # Non-vacuity: this batch is genuinely transformed (rules out a no-op layer).
    assert not jnp.allclose(out_BHWC, x_BHWC, atol=1e-3)
    assert abs(float(scale) - 1.0) > 0.2  # the rescale is a real change of radius, not ≈1


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_output_mappable_to_manifold(make_tangent_input, dtype):
    """Tangent output maps to valid manifold points via expmap_0."""
    manifold = Poincare(dtype=dtype)
    bn = PoincareBatchNorm2D(dim=4, dtype=manifold.dtype)
    key = jax.random.PRNGKey(42)
    x_BHWC = make_tangent_input(key, (2, 3, 3, 4), dtype)

    out_BHWC = bn(x_BHWC, 1.0)
    # Flatten and map to manifold
    out_NC = out_BHWC.reshape(-1, 4)
    on_manifold_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(out_NC, 1.0)

    # All points should be on the manifold
    checks = jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(on_manifold_NC, 1.0)
    assert jnp.all(checks)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_gradient(make_tangent_input, dtype):
    """Finite gradients for mean and var params."""
    manifold = Poincare(dtype=dtype)
    bn = PoincareBatchNorm2D(dim=4, dtype=manifold.dtype)
    key = jax.random.PRNGKey(42)
    x_BHWC = make_tangent_input(key, (2, 3, 3, 4), dtype)

    def loss_fn(bn):
        out = bn(x_BHWC, c=1.0)
        return jnp.sum(out**2)

    loss, grads = nnx.value_and_grad(loss_fn)(bn)
    assert jnp.isfinite(loss)

    # Check mean and var gradients are finite
    mean_grad = grads.mean[...]
    var_grad = grads.var[...]
    assert jnp.all(jnp.isfinite(mean_grad)), f"mean grad not finite: {mean_grad}"
    assert jnp.all(jnp.isfinite(var_grad)), f"var grad not finite: {var_grad}"


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_different_curvatures(c, dtype):
    """Works with different curvature values."""
    manifold = Poincare(dtype=dtype)
    bn = PoincareBatchNorm2D(dim=4, dtype=manifold.dtype)
    key = jax.random.PRNGKey(42)
    # Smaller tangent vectors for higher curvature (smaller ball)
    scale = 0.05 / jnp.sqrt(c)
    x_BHWC = jax.random.normal(key, (2, 3, 3, 4), dtype=dtype) * scale

    out = bn(x_BHWC, c)
    assert out.shape == x_BHWC.shape
    assert jnp.all(jnp.isfinite(out))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_running_stats_update(make_tangent_input, dtype):
    """Running stats change during training, stay fixed during eval."""
    manifold = Poincare(dtype=dtype)
    bn = PoincareBatchNorm2D(dim=4, dtype=manifold.dtype)
    key = jax.random.PRNGKey(42)
    x_BHWC = make_tangent_input(key, (2, 3, 3, 4), dtype)

    # Save initial running stats
    init_running_mean = bn.running_mean[...].copy()
    init_running_var = bn.running_var[...].copy()

    # Training forward pass — should update running stats
    _ = bn(x_BHWC, 1.0, use_running_average=False)

    assert not jnp.allclose(bn.running_mean[...], init_running_mean), "Running mean should have changed after training step"
    assert not jnp.allclose(bn.running_var[...], init_running_var), "Running var should have changed after training step"

    # Save updated running stats
    updated_running_mean = bn.running_mean[...].copy()
    updated_running_var = bn.running_var[...].copy()

    # Eval forward pass — should NOT update running stats
    _ = bn(x_BHWC, 1.0, use_running_average=True)

    assert jnp.array_equal(bn.running_mean[...], updated_running_mean)
    assert jnp.array_equal(bn.running_var[...], updated_running_var)


def test_poincare_bn_update_running_stats(make_tangent_input):
    """``update_running_stats=False`` normalizes with the batch statistics and leaves the running ones alone.

    The default (``True``) moves them, ``False`` gives the same output, it is ignored with the running
    statistics, and a module closed over in ``nnx.fori_loop`` runs with it, where the default's write raises.
    """
    import flax

    x_BHWC = make_tangent_input(jax.random.PRNGKey(42), (2, 3, 3, 4), jnp.float32)
    updated, frozen = PoincareBatchNorm2D(dim=4), PoincareBatchNorm2D(dim=4)
    y_updated = updated(x_BHWC, 1.0)
    assert not jnp.allclose(updated.running_mean[...], 0.0) and float(updated.running_var[...]) != 1.0
    assert jnp.array_equal(frozen(x_BHWC, 1.0, update_running_stats=False), y_updated)
    assert jnp.all(frozen.running_mean[...] == 0.0) and float(frozen.running_var[...]) == 1.0
    assert jnp.array_equal(
        updated(x_BHWC, 1.0, use_running_average=True, update_running_stats=False),
        updated(x_BHWC, 1.0, use_running_average=True),
    )

    def run(update):
        bn = PoincareBatchNorm2D(dim=4)

        def body(i, acc):
            return acc + jnp.sum(bn(x_BHWC, 1.0, update_running_stats=update))

        return nnx.fori_loop(0, 2, body, jnp.zeros((), dtype=x_BHWC.dtype)), bn

    with pytest.raises(flax.errors.TraceContextError):
        run(True)
    out, bn = run(False)
    assert jnp.isfinite(out)
    assert jnp.all(bn.running_mean[...] == 0.0) and float(bn.running_var[...]) == 1.0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_train_vs_eval(make_tangent_input, dtype):
    """Different outputs in train vs eval mode."""
    manifold = Poincare(dtype=dtype)
    bn = PoincareBatchNorm2D(dim=4, dtype=manifold.dtype)
    key = jax.random.PRNGKey(42)
    x_BHWC = make_tangent_input(key, (2, 3, 3, 4), dtype)

    # Run a few training steps to update running stats
    for i in range(3):
        k = jax.random.PRNGKey(i + 10)
        x = make_tangent_input(k, (2, 3, 3, 4), dtype)
        _ = bn(x, 1.0, use_running_average=False)

    # Compare train vs eval output on same input
    out_train = bn(x_BHWC, 1.0, use_running_average=False)
    out_eval = bn(x_BHWC, 1.0, use_running_average=True)

    assert not jnp.allclose(out_train, out_eval), "Train and eval outputs should differ"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_chained_with_conv(make_tangent_input, dtype):
    """conv → bn → relu → conv → bn → relu chain produces finite output and gradients."""
    from hyperbolix.nn.poincare_conv import PoincarePPConv2D

    manifold = Poincare(dtype=dtype)
    c = 0.5

    conv1 = PoincarePPConv2D(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        padding="SAME",
        input_space="tangent",
        dtype=manifold.dtype,
    )
    bn1 = PoincareBatchNorm2D(dim=4, dtype=manifold.dtype)

    conv2 = PoincarePPConv2D(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        rngs=nnx.Rngs(1),
        padding="SAME",
        input_space="tangent",
        dtype=manifold.dtype,
    )
    bn2 = PoincareBatchNorm2D(dim=4, dtype=manifold.dtype)

    key = jax.random.PRNGKey(42)
    x_BHWC = make_tangent_input(key, (2, 4, 4, 4), dtype)

    def forward(conv1, bn1, conv2, bn2, x):
        h = conv1(x, c=c)  # tangent → tangent
        h = bn1(h, c=c)  # tangent → tangent
        h = jax.nn.relu(h)  # tangent activation
        h = conv2(h, c=c)  # tangent → tangent
        h = bn2(h, c=c)  # tangent → tangent
        h = jax.nn.relu(h)  # tangent activation
        return h

    out = forward(conv1, bn1, conv2, bn2, x_BHWC)
    assert out.shape == x_BHWC.shape
    assert jnp.all(jnp.isfinite(out)), "Output has non-finite values"

    # Check gradients through the full chain
    def loss_fn(conv1, bn1, conv2, bn2):
        out = forward(conv1, bn1, conv2, bn2, x_BHWC)
        return jnp.sum(out**2)

    loss, grads = nnx.value_and_grad(loss_fn, argnums=(0, 1, 2, 3))(conv1, bn1, conv2, bn2)
    assert jnp.isfinite(loss), f"Loss is not finite: {loss}"

    # Check bn gradient params are finite
    bn1_mean_grad = grads[1].mean[...]
    bn1_var_grad = grads[1].var[...]
    assert jnp.all(jnp.isfinite(bn1_mean_grad)), "bn1 mean grad not finite"
    assert jnp.all(jnp.isfinite(bn1_var_grad)), "bn1 var grad not finite"


def _radial_batch(dtype, radii, c=1.0):
    """(B, H, W, C) tangent input whose pixels lie on one ray, at the given scaled radii 2√c‖v‖."""
    u_C = jnp.asarray([1.0, -2.0, 0.5, 1.0], dtype=jnp.float64)
    u_C = u_C / jnp.linalg.norm(u_C)
    radii_N = jnp.asarray(radii, dtype=jnp.float64)
    return (radii_N[:, None] / (2 * jnp.sqrt(c)) * u_C[None, :]).reshape(2, 3, 3, 4).astype(dtype)


def test_poincare_bn_tight_far_batch_f32_matches_f64():
    """float32, c = 1: a batch on one ray at scaled radius 8.6 … 9.4 normalizes like float64.

    v1.5.2's batch midpoint went through a float32 Klein point and its ``proj``, which caps the
    midpoint at scaled radius 6.32; every pixel was then normalized about the wrong point and the
    output was off by 1.5 relative to its largest entry. Now 1.5e-3: the midpoint itself is within
    the float32 storage floor at radius 9 (1.7e-4 in distance), and the rest is the float32
    logmap/ptransp/expmap at the midpoint, where λ ≈ 4000
    (logs/2026-12-03_gemini-audit/1e-poincare-layers/b3_bn_tight.out).
    """
    radii = jnp.linspace(8.6, 9.4, 18)
    outs = []
    for dtype in (jnp.float32, jnp.float64):
        bn = PoincareBatchNorm2D(dim=4, param_dtype=dtype, dtype=dtype)
        outs.append(bn(_radial_batch(jnp.float32, radii).astype(dtype), 1.0).astype(jnp.float64))
    err = float(jnp.max(jnp.abs(outs[0] - outs[1])) / jnp.max(jnp.abs(outs[1])))
    assert err < 5e-3, err


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_var_gradient_finite_at_zero(dtype):
    """The learned variance at exactly 0 gives a finite (zero) gradient, not NaN: ``safe_sqrt``."""
    bn = PoincareBatchNorm2D(dim=4, param_dtype=dtype, dtype=dtype)
    bn.var[...] = jnp.zeros((), dtype=dtype)
    x_BHWC = _radial_batch(dtype, jnp.linspace(0.5, 2.0, 18))

    def loss(model):
        return jnp.sum(model(x_BHWC, 1.0) ** 2)

    grads = nnx.grad(loss)(bn)
    assert jnp.isfinite(grads.var[...]), grads.var[...]
    assert jnp.all(jnp.isfinite(grads.mean[...]))


def test_poincare_bn_bfloat16_running_stats_keep_moving():
    """``param_dtype=bfloat16``: the running statistics are stored in float32, so the momentum-0.9
    EMA keeps moving; bfloat16 storage froze them once the update fell under bfloat16's resolution.
    Float32 parameters keep float32 statistics."""
    bn = PoincareBatchNorm2D(dim=4, momentum=0.999, param_dtype=jnp.bfloat16, dtype=jnp.float32)
    assert bn.running_mean[...].dtype == jnp.float32 and bn.running_var[...].dtype == jnp.float32
    assert bn.mean[...].dtype == jnp.bfloat16 and bn.var[...].dtype == jnp.bfloat16
    x_BHWC = _radial_batch(jnp.float32, jnp.linspace(1.0, 2.0, 18))
    for _ in range(3):
        bn(x_BHWC, 1.0)
    # Three momentum-0.999 updates toward a mean of norm ~0.75: 2e-3 of it, below bfloat16's step at 1.
    assert float(jnp.max(jnp.abs(bn.running_mean[...]))) > 1e-3
    assert float(bn.running_var[...]) != 1.0
    f32 = PoincareBatchNorm2D(dim=4, dtype=jnp.float32)
    assert f32.running_mean[...].dtype == jnp.float32 and f32.running_var[...].dtype == jnp.float32


def test_poincare_bn_eval_scale_computes_in_the_manifold_dtype():
    """Eval mode with float64 parameters and statistics on a float32 manifold returns float32, equal
    to the same layer with float32 parameters holding the same values (the manifold's dtype decides)."""
    x_BHWC = _radial_batch(jnp.float32, jnp.linspace(0.5, 3.0, 18))
    bn64 = PoincareBatchNorm2D(dim=4, param_dtype=jnp.float64, dtype=jnp.float32)
    bn32 = PoincareBatchNorm2D(dim=4, param_dtype=jnp.float32, dtype=jnp.float32)
    for bn in (bn64, bn32):
        bn.var[...] = jnp.asarray(0.7, bn.var[...].dtype)
        bn.running_var[...] = jnp.asarray(0.3, bn.running_var[...].dtype)
        bn.running_mean[...] = jnp.asarray([0.1, 0.2, -0.1, 0.05], bn.running_mean[...].dtype)
    out64 = bn64(x_BHWC, 1.0, use_running_average=True)
    out32 = bn32(x_BHWC, 1.0, use_running_average=True)
    assert out64.dtype == jnp.float32
    assert jnp.array_equal(out64, out32)


def test_poincare_bn_requires_its_arguments(make_tangent_input):
    """``dim`` has no default, the constructor takes no positional argument, a call without ``c``
    raises ``TypeError``, and ``use_running_average`` is keyword-only at call time."""
    x_BHWC = make_tangent_input(jax.random.PRNGKey(0), (2, 4, 4, 8), jnp.float32)
    with pytest.raises(TypeError):
        PoincareBatchNorm2D()
    with pytest.raises(TypeError):
        PoincareBatchNorm2D(8)
    bn = PoincareBatchNorm2D(dim=8)
    with pytest.raises(TypeError):
        bn(x_BHWC)
    with pytest.raises(TypeError):
        bn(x_BHWC, 1.0, True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_bn_default_dtype_is_the_inputs(make_tangent_input, dtype):
    """``dtype=None`` (the default) computes in the input's dtype: a float64 input under x64 gives
    float64 output bit-identical to ``dtype=jnp.float64``, a float32 input gives float32 output
    bit-identical to ``dtype=jnp.float32``, and a float64 ``c`` does not promote the output."""
    x_BHWC = make_tangent_input(jax.random.PRNGKey(3), (2, 3, 3, 4), dtype)
    out_default = PoincareBatchNorm2D(dim=4)(x_BHWC, 0.7)
    out_explicit = PoincareBatchNorm2D(dim=4, dtype=dtype)(x_BHWC, 0.7)
    assert out_default.dtype == out_explicit.dtype == jnp.dtype(dtype)
    assert jnp.array_equal(out_default, out_explicit)
    assert PoincareBatchNorm2D(dim=4)(x_BHWC, jnp.asarray(0.7, dtype=jnp.float64)).dtype == jnp.dtype(dtype)


# ============================================================================
# Shared _logmap_and_sqdist & BatchNorm Coincident-Point Second Derivatives
# ============================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.0, 1e-4, 0.7, 2.0], ids=["c0", "c1e-4", "c0.7", "c2.0"])
def test_logmap_and_sqdist_matches_logmap_sqdist_and_derivatives(dtype, c):
    """``_logmap_and_sqdist`` agrees with ``Poincare.logmap`` and ``Poincare.sqdist`` in value,
    first derivatives (in ``y``, ``x`` and ``c``), and coincident-point Hessian ``2·λ_x²·I``."""
    from hyperbolix.manifolds.poincare import _logmap_and_sqdist

    manifold = Poincare(dtype=dtype)
    c_arr = jnp.asarray(c, dtype=dtype)
    scale = 1.0 / float(np.sqrt(max(c, 1.0)))
    x_D = jnp.asarray([0.2, -0.3, 0.1, 0.15], dtype=dtype) * scale
    y_D = jnp.asarray([-0.15, 0.25, -0.05, 0.1], dtype=dtype) * scale

    v_D, sq = _logmap_and_sqdist(y_D, x_D, c_arr)
    v_ref_D = manifold.logmap(y_D, x_D, c_arr)
    sq_ref = manifold.sqdist(y_D, x_D, c_arr)

    assert v_D.dtype == sq.dtype == jnp.dtype(dtype)
    assert jnp.array_equal(v_D, v_ref_D)
    tol = 2e-6 if dtype == jnp.float32 else 1e-13
    np.testing.assert_allclose(np.asarray(sq, np.float64), np.asarray(sq_ref, np.float64), rtol=tol, atol=tol)

    # First derivatives in (y, x, c).
    g_got = jax.grad(lambda y, x, cc: _logmap_and_sqdist(y, x, cc)[1], argnums=(0, 1, 2))(y_D, x_D, c_arr)
    g_ref = jax.grad(manifold.sqdist, argnums=(0, 1, 2))(y_D, x_D, c_arr)
    for got, ref in zip(g_got, g_ref, strict=True):
        assert jnp.all(jnp.isfinite(got))
        np.testing.assert_allclose(np.asarray(got, np.float64), np.asarray(ref, np.float64), rtol=10 * tol, atol=10 * tol)

    # Exact coincident-point Hessian: 2 * lam_x^2 * I.
    hess_DD = np.asarray(jax.hessian(lambda y: _logmap_and_sqdist(y, x_D, c_arr)[1])(x_D), np.float64)
    x64_D = np.asarray(x_D, np.float64)
    lam = 2.0 / (1.0 - float(np.asarray(c_arr, np.float64)) * float(x64_D @ x64_D))
    want_DD = 2.0 * (lam**2) * np.eye(4)
    np.testing.assert_allclose(hess_DD, want_DD, rtol=tol, atol=tol * np.max(np.abs(want_DD)))


def test_logmap_and_sqdist_far_boundary_and_bfloat16():
    """Near the float32 boundary cap (``a = 12``) and in ``bfloat16``, ``_logmap_and_sqdist`` stays
    finite and matches float64 ``Poincare.sqdist``."""
    from hyperbolix.manifolds.poincare import _logmap_and_sqdist

    u_D = np.asarray([0.5, -0.5, 0.5, 0.5], dtype=np.float64)
    v_dir_D = np.asarray([-0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    r = float(np.tanh(12.0 / 2.0))
    x32_D = jnp.asarray(r * u_D, dtype=jnp.float32)
    y32_D = jnp.asarray(r * v_dir_D, dtype=jnp.float32)

    v32_D, sq32 = _logmap_and_sqdist(y32_D, x32_D, jnp.float32(1.0))
    _, g32 = jax.value_and_grad(lambda y, x: _logmap_and_sqdist(y, x, jnp.float32(1.0))[1], argnums=(0, 1))(y32_D, x32_D)
    sq64 = Poincare(dtype=jnp.float64).sqdist(y32_D.astype(jnp.float64), x32_D.astype(jnp.float64), jnp.float64(1.0))

    assert jnp.all(jnp.isfinite(v32_D)) and jnp.isfinite(sq32)
    assert all(jnp.all(jnp.isfinite(g)) for g in g32)
    np.testing.assert_allclose(float(sq32), float(sq64), rtol=5e-3)

    x_bf_D = jnp.asarray([0.2, -0.3, 0.1, 0.15], dtype=jnp.bfloat16)
    y_bf_D = jnp.asarray([-0.15, 0.25, -0.05, 0.1], dtype=jnp.bfloat16)
    v_bf_D, sq_bf = _logmap_and_sqdist(y_bf_D, x_bf_D, jnp.bfloat16(0.7))
    assert v_bf_D.dtype == jnp.bfloat16 and sq_bf.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(v_bf_D)) and jnp.isfinite(sq_bf)


def test_poincare_bn_coincident_batch_second_derivative_matches_fd():
    """Training-mode ``PoincareBatchNorm2D`` keeps the exact second derivative when a pixel equals
    the batch midpoint, verified against central differences of the float64 gradient."""
    c = 0.7
    bn = PoincareBatchNorm2D(dim=3, param_dtype=jnp.float64, dtype=jnp.float64)
    bn.mean[...] = jnp.asarray([0.1, -0.05, 0.08], dtype=jnp.float64)
    bn.var[...] = jnp.asarray(0.8, dtype=jnp.float64)

    # Symmetric pixels around the origin plus one pixel sitting at the exact midpoint (origin).
    x0_BHWC = jnp.asarray([[[[0.0, 0.0, 0.0], [0.2, -0.1, 0.05], [-0.2, 0.1, -0.05]]]], dtype=jnp.float64)
    w_BHWC = jnp.asarray([[[[0.3, -0.2, 0.5], [-0.4, 0.1, 0.2], [0.2, 0.6, -0.3]]]], dtype=jnp.float64)

    def loss(p0_C):
        x_BHWC = x0_BHWC.at[0, 0, 0].set(p0_C)
        out_BHWC = bn(x_BHWC, c, use_running_average=False, update_running_stats=False)
        return jnp.sum(w_BHWC * out_BHWC)

    p0_C = jnp.zeros((3,), dtype=jnp.float64)
    hess_CC = np.asarray(jax.hessian(loss)(p0_C))
    assert np.all(np.isfinite(hess_CC)) and np.max(np.abs(hess_CC)) > 1e-2

    grad_fn = jax.jit(jax.grad(loss))
    h = 1e-5
    fd_CC = np.stack([(np.asarray(grad_fn(p0_C + h * e)) - np.asarray(grad_fn(p0_C - h * e))) / (2.0 * h) for e in np.eye(3)])
    np.testing.assert_allclose(hess_CC, fd_CC, rtol=1e-6, atol=1e-6)
