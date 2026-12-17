"""Tests for Poincaré convolutional layers and beta-concatenation operation.

The ``make_poincare_points`` / ``make_tangent_input`` factories come from
``tests/nn/conftest.py`` (shared with ``test_poincare_batchnorm.py``).
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special
from flax import nnx

from hyperbolix.manifolds import Poincare
from hyperbolix.manifolds.poincare import beta_concat_scale
from hyperbolix.nn import PoincarePPLinear
from hyperbolix.nn.poincare_conv import PoincarePPConv2D

# ============================================================================
# Beta-Concatenation Tests
# ============================================================================


@pytest.mark.parametrize("M,n_i,c", [(2, 3, 1.0), (3, 4, 1.0), (4, 5, 0.5), (1, 3, 1.0)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_beta_concat_output_on_manifold(make_poincare_points, M, n_i, c, dtype):
    """Test that beta-concat output lies on the Poincaré ball."""
    key = jax.random.PRNGKey(42)
    manifold = Poincare(dtype=dtype)

    # Create M points on the Poincaré ball of dimension n_i
    points = make_poincare_points(key, (M, n_i), c, dtype)

    # Apply beta-concat
    result = manifold.beta_concat(points, c)

    # Check output shape
    expected_dim = M * n_i
    assert result.shape == (expected_dim,), f"Expected shape ({expected_dim},), got {result.shape}"

    # Check output is on manifold
    assert manifold.is_in_manifold(result, c), "Beta-concat output not on Poincaré ball"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_beta_concat_single_point(make_poincare_points, dtype):
    """Test beta-concat with a single point (M=1) is identity."""
    key = jax.random.PRNGKey(42)
    manifold = Poincare(dtype=dtype)
    n_i, c = 5, 1.0

    # Create single point
    point = make_poincare_points(key, (n_i,), c, dtype)
    points = point.reshape(1, n_i)

    # Apply beta-concat
    result = manifold.beta_concat(points, c)

    # For M=1, scale = B(n_i/2, 0.5) / B(n_i/2, 0.5) = 1, so result should equal the input
    assert result.shape == (n_i,)
    tolerance = 1e-5 if dtype == jnp.float32 else 1e-10
    assert jnp.allclose(result, point, atol=tolerance), f"Single-point beta-concat should be identity: {result} != {point}"


# (``test_beta_concat_output_dimension`` removed: the ``M * n_i`` shape assertion
# it made is already the first assertion of ``test_beta_concat_output_on_manifold``
# over the same (M, n_i) grid.)


# ============================================================================
# PoincarePPConv2D Layer Tests
# ============================================================================
#
# NOTE: The conv layer now returns tangent-space output (matching the reference
# Poincaré ResNet implementation). Tests check for finite output and correct
# shapes, not manifold membership (tangent vectors are unconstrained).


@pytest.mark.parametrize("kernel_size", [1, 2, 3])
@pytest.mark.parametrize("padding", ["SAME", "VALID"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_poincare_output_shape(make_tangent_input, kernel_size, padding, dtype):
    """Test PoincarePPConv2D output shape with different kernel sizes and padding."""
    key = jax.random.PRNGKey(42)
    batch_size, height, width, in_channels, out_channels = 2, 8, 8, 3, 4
    c = 1.0

    # Create tangent-space input (default input_space="tangent")
    x = make_tangent_input(key, (batch_size, height, width, in_channels), dtype)

    # Create layer
    rngs = nnx.Rngs(42)
    layer = PoincarePPConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        rngs=rngs,
        padding=padding,
        input_space="tangent",
        dtype=dtype,
    )

    # Forward pass
    y = layer(x, c)

    # Check output shape
    if padding == "SAME":
        expected_height, expected_width = height, width
    else:  # VALID
        expected_height = height - kernel_size + 1
        expected_width = width - kernel_size + 1

    assert y.shape == (batch_size, expected_height, expected_width, out_channels), (
        f"Expected shape ({batch_size}, {expected_height}, {expected_width}, {out_channels}), got {y.shape}"
    )
    # Output is tangent space, should be finite
    assert jnp.isfinite(y).all(), "Output contains NaN or Inf"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_poincare_output_mappable_to_manifold(make_tangent_input, dtype):
    """Test that output can be mapped to manifold via expmap_0."""
    key = jax.random.PRNGKey(42)
    manifold = Poincare(dtype=dtype)
    batch_size, height, width, in_channels, out_channels = 2, 4, 4, 3, 3
    c = 1.0

    # Create tangent-space input
    x = make_tangent_input(key, (batch_size, height, width, in_channels), dtype)

    # Create layer
    rngs = nnx.Rngs(42)
    layer = PoincarePPConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=2,
        rngs=rngs,
        input_space="tangent",
        dtype=manifold.dtype,
    )

    # Forward pass (returns tangent space)
    y = layer(x, c)

    # Map to manifold and verify all points are valid
    y_flat = y.reshape(-1, out_channels)
    y_manifold = jax.vmap(manifold.expmap_0, in_axes=(0, None))(y_flat, c)
    is_on_manifold = jax.vmap(lambda p: manifold.is_in_manifold(p, c))(y_manifold)
    assert is_on_manifold.all(), "Output mapped to manifold is not valid"


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_poincare_stride(make_tangent_input, stride, dtype):
    """Test PoincarePPConv2D with different stride values."""
    key = jax.random.PRNGKey(42)
    batch_size, height, width, in_channels, out_channels = 2, 8, 8, 3, 4
    kernel_size = 3
    c = 1.0

    # Create tangent-space input
    x = make_tangent_input(key, (batch_size, height, width, in_channels), dtype)

    # Create layer
    rngs = nnx.Rngs(42)
    layer = PoincarePPConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        rngs=rngs,
        padding="SAME",
        input_space="tangent",
        dtype=dtype,
    )

    # Forward pass
    y = layer(x, c)

    # Check output shape matches expected stride behavior
    expected_height = (height + stride - 1) // stride
    expected_width = (width + stride - 1) // stride
    assert y.shape == (batch_size, expected_height, expected_width, out_channels)
    assert jnp.isfinite(y).all()


@pytest.mark.parametrize("input_space", ["manifold", "tangent"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_poincare_input_space(input_space, dtype):
    """Test PoincarePPConv2D with different input_space settings."""
    key = jax.random.PRNGKey(42)
    manifold = Poincare(dtype=dtype)
    batch_size, height, width, in_channels, out_channels = 2, 4, 4, 3, 3
    c = 1.0

    # Create input
    x = jax.random.normal(key, (batch_size, height, width, in_channels), dtype=dtype) * 0.1

    if input_space == "manifold":
        # Project to manifold
        proj_fn = partial(manifold.proj, c=c)
        x_input = jax.vmap(jax.vmap(jax.vmap(proj_fn, in_axes=0), in_axes=0), in_axes=0)(x)
    else:
        # Keep in tangent space (small tangent vectors at origin)
        x_input = x

    # Create layer
    rngs = nnx.Rngs(42)
    layer = PoincarePPConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=2,
        rngs=rngs,
        input_space=input_space,
        dtype=manifold.dtype,
    )

    # Forward pass
    y = layer(x_input, c)

    # Output is in tangent space, should be finite
    assert jnp.isfinite(y).all(), f"Output contains NaN/Inf for input_space={input_space}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_poincare_gradient(make_tangent_input, dtype):
    """Test PoincarePPConv2D has valid gradients."""
    key = jax.random.PRNGKey(42)
    batch_size, height, width, in_channels, out_channels = 2, 4, 4, 3, 3
    c = 1.0

    # Create tangent-space input
    x = make_tangent_input(key, (batch_size, height, width, in_channels), dtype)

    # Create layer
    rngs = nnx.Rngs(42)
    layer = PoincarePPConv2D(
        in_channels=in_channels, out_channels=out_channels, kernel_size=2, rngs=rngs, input_space="tangent", dtype=dtype
    )

    # Define loss function
    def loss_fn(model):
        y = model(x, c=c)
        return jnp.sum(y**2)

    # Compute gradients
    loss, grads = nnx.value_and_grad(loss_fn)(layer)

    # Check gradients exist and are finite
    assert jnp.isfinite(loss), f"Loss is not finite: {loss}"
    assert jnp.isfinite(grads.kernel[...]).all(), "Weight gradients contain NaN/Inf"
    assert jnp.isfinite(grads.bias[...]).all(), "Bias gradients contain NaN/Inf"


def _hnnpp_conv1x1_reference(x_NI, kernel_OI, bias_O1, c):
    """Independent NumPy transcription of a 1x1 PoincarePPConv2D forward pass.

    For a 1x1 kernel the patch extraction is the identity and the beta ratio is
    ``B(C/2, 1/2) / B(C/2, 1/2) = 1``, so the layer reduces exactly to

        tangent -> exp_0 -> HNN++ FC -> log_0

    Transcribed from the equations, not from the library:

    * ``exp_0^c(v)   = tanh(√c‖v‖) · v / (√c‖v‖)``
    * ``λ(x)         = 2 / (1 - c‖x‖²)``                        (HNN++ Eq. 26)
    * ``a            = √c·λ·⟨x, ẑ⟩·cosh(2√c r) - (λ-1)·sinh(2√c r)``
    * ``v            = 2‖z‖·asinh(a)/√c``                        (MLR score)
    * ``w            = sinh(√c v)/√c``,  ``y = w / (1 + √(1 + c‖w‖²))``
    * ``log_0^c(y)   = artanh(√c‖y‖) · y / (√c‖y‖)``

    The ``smooth_clamp`` on ``a`` is inert here (the test asserts ``|a| ≪ clamp``),
    and ``proj`` is inert well inside the ball.
    """
    sqrt_c = np.sqrt(c)

    nv = np.linalg.norm(x_NI, axis=-1, keepdims=True)
    z_NI = np.tanh(sqrt_c * nv) * x_NI / (sqrt_c * nv)  # exp_0

    lam_N1 = 2.0 / (1.0 - c * np.sum(z_NI**2, axis=-1, keepdims=True))
    znorm_O1 = np.linalg.norm(kernel_OI, axis=-1, keepdims=True)
    inner_NO = z_NI @ (kernel_OI / znorm_O1).T
    r_1O = bias_O1.T
    arg_NO = sqrt_c * lam_N1 * inner_NO * np.cosh(2 * sqrt_c * r_1O) - (lam_N1 - 1.0) * np.sinh(2 * sqrt_c * r_1O)
    mlr_NO = 2.0 * znorm_O1.T * np.arcsinh(arg_NO) / sqrt_c

    w_NO = np.sinh(sqrt_c * mlr_NO) / sqrt_c
    y_NO = w_NO / (1.0 + np.sqrt(1.0 + c * np.sum(w_NO**2, axis=-1, keepdims=True)))

    ny_N1 = np.linalg.norm(y_NO, axis=-1, keepdims=True)
    out_NO = np.arctanh(sqrt_c * ny_N1) * y_NO / (sqrt_c * ny_N1)  # log_0
    return out_NO, arg_NO


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0], ids=["c0.5", "c1.0", "c2.0"])
def test_hypconv_1x1_matches_hnnpp_fc_reference(c):
    """A 1x1 conv equals the hand-transcribed HNN++ FC, value for value.

    The only absolute-value oracle for this layer: every other conv test here
    checks shapes, finiteness, or that ``expmap_0(output)`` lands on the ball —
    all of which survive an arbitrary rescale of the output (a 0.7x factor on
    the forward pass passed the whole file). Parametrized over c so a dropped or
    hard-coded curvature also fails.

    The jit leg is folded in (A8-15): the compiled forward must reproduce the
    eager values.
    """
    dtype = jnp.float64
    batch, height, width, in_dim, out_dim = 2, 3, 3, 4, 5
    manifold = Poincare(dtype=dtype)

    layer = PoincarePPConv2D(
        in_channels=in_dim,
        out_channels=out_dim,
        kernel_size=1,
        rngs=nnx.Rngs(0),
        padding="VALID",
        input_space="tangent",
        param_dtype=dtype,
        dtype=manifold.dtype,
    )
    assert layer.beta_scale == pytest.approx(1.0)  # 1x1 ⇒ no beta rescale
    key_k, key_b, key_x = jax.random.split(jax.random.PRNGKey(3), 3)
    layer.kernel[...] = jax.random.normal(key_k, (out_dim, in_dim), dtype=dtype) * 0.4
    layer.bias[...] = jax.random.normal(key_b, (out_dim, 1), dtype=dtype) * 0.3

    x_BHWI = jax.random.normal(key_x, (batch, height, width, in_dim), dtype=dtype) * 0.25

    y_BHWO = layer(x_BHWI, c)

    expected_NO, arg_NO = _hnnpp_conv1x1_reference(
        np.asarray(x_BHWI.reshape(-1, in_dim), dtype=np.float64),
        np.asarray(layer.kernel[...], dtype=np.float64),
        np.asarray(layer.bias[...], dtype=np.float64),
        float(c),
    )
    assert np.max(np.abs(arg_NO)) < 15.0  # smooth_clamp (clamp ≈ 36 in f64) stays inert

    assert np.allclose(np.asarray(y_BHWO.reshape(-1, out_dim)), expected_NO, atol=1e-10)

    @nnx.jit
    def forward(module, inputs, curvature):
        return module(inputs, c=curvature)

    assert jnp.allclose(forward(layer, x_BHWI, c), y_BHWO, atol=1e-12)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0], ids=["c0.5", "c1.0", "c2.0"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_poincare_different_curvatures(make_tangent_input, c, dtype):
    """Test PoincarePPConv2D with different curvature values."""
    key = jax.random.PRNGKey(42)
    manifold = Poincare(dtype=dtype)
    batch_size, height, width, in_channels, out_channels = 2, 4, 4, 3, 3

    x = make_tangent_input(key, (batch_size, height, width, in_channels), dtype)

    layer = PoincarePPConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=2,
        rngs=nnx.Rngs(42),
        input_space="tangent",
        dtype=manifold.dtype,
    )

    y = layer(x, c)

    # Output is tangent space, verify finite
    assert jnp.isfinite(y).all(), f"Output contains NaN/Inf for curvature {c}"

    # Verify output can be mapped to manifold at this curvature
    y_flat = y.reshape(-1, out_channels)
    y_manifold = jax.vmap(manifold.expmap_0, in_axes=(0, None))(y_flat, c)
    is_on = jax.vmap(partial(manifold.is_in_manifold, c=c))(y_manifold)
    assert is_on.all(), f"Mapped output not on manifold for curvature {c}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_poincare_chained_tangent_flow(make_tangent_input, dtype):
    """Test chaining two conv layers with standard relu in tangent space.

    This is the primary use case: conv → relu → conv (all in tangent space).
    """
    key = jax.random.PRNGKey(42)
    manifold = Poincare(dtype=dtype)
    batch_size, height, width = 2, 8, 8
    c = 1.0

    # Create tangent-space input
    x = make_tangent_input(key, (batch_size, height, width, 3), dtype)

    # Two conv layers
    rngs = nnx.Rngs(42)
    conv1 = PoincarePPConv2D(
        in_channels=3, out_channels=8, kernel_size=3, rngs=rngs, stride=2, input_space="tangent", dtype=manifold.dtype
    )
    conv2 = PoincarePPConv2D(
        in_channels=8, out_channels=16, kernel_size=3, rngs=nnx.Rngs(43), stride=2, input_space="tangent", dtype=manifold.dtype
    )

    # Forward: conv → relu → conv → relu (all tangent space)
    y = conv1(x, c)
    y = jax.nn.relu(y)
    y = conv2(y, c)
    y = jax.nn.relu(y)

    # Check output
    expected_h = (height + 1) // 2  # stride=2 SAME
    expected_h2 = (expected_h + 1) // 2
    assert y.shape == (batch_size, expected_h2, expected_h2, 16)
    assert jnp.isfinite(y).all(), "Chained conv output contains NaN/Inf"

    # Gradients through the chain
    def loss_fn(m1, m2):
        h = m1(x, c)
        h = jax.nn.relu(h)
        h = m2(h, c)
        return jnp.sum(h**2)

    loss, grads = nnx.value_and_grad(loss_fn, argnums=(0, 1))(conv1, conv2)
    grads1, grads2 = grads
    assert jnp.isfinite(loss)
    assert jnp.isfinite(grads1.kernel[...]).all()
    assert jnp.isfinite(grads2.kernel[...]).all()


# ============================================================================
# Tangent in, tangent out without the ball
#
# The layer used to lift each patch vector v with expmap_0, run the HNN++ FC on the ball point, and
# read the result back with logmap_0 after the lift and proj. In float32 that capped the patch at
# t = √c‖v‖ ≈ 6.33 (c = 1) and the output tangent norm at ≈ 6.33/√c, both with a zero radial
# gradient. It now scores v directly and returns logmap_0(lift(s)) = asinh(‖s‖)/(2√c‖s‖)·s, s = sinh(√c·score)
# (logs/2026-09-29_cancellation-free/1b/).
# ============================================================================


def _max_rel_err(a, b):
    """``max|a - b| / max|b|`` in float64 — the error relative to the largest reference entry."""
    a, b = jnp.asarray(a, jnp.float64), jnp.asarray(b, jnp.float64)
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def _patches(layer, x_BHWC):
    return jax.lax.conv_general_dilated_patches(
        x_BHWC * layer.beta_scale,
        filter_shape=layer.kernel_size,
        window_strides=layer.stride,
        padding=layer.padding,
        dimension_numbers=("NHWC", "OIHW", "NHWC"),
        precision=jax.lax.Precision.HIGHEST,
    )


def _ball_route(layer, x_BHWC, c):
    """The route through the ball the layer replaced, from the public manifold API plus the lift."""
    from hyperbolix.nn.poincare_linear import _poincare_sinh_lift
    from hyperbolix.utils.math_utils import sinh

    manifold = Poincare(dtype=layer.dtype)
    patches_BHWK = _patches(layer, x_BHWC)
    batch, out_h, out_w, concat_dim = patches_BHWK.shape
    x_NK = jax.vmap(manifold.expmap_0, in_axes=(0, None))(patches_BHWK.reshape(-1, concat_dim), c)
    s_NO = sinh(jnp.sqrt(c) * manifold.compute_mlr_pp(x_NK, layer.kernel[...], layer.bias[...], c))
    y_NO = jax.vmap(manifold.proj, in_axes=(0, None))(_poincare_sinh_lift(s_NO, c), c)
    return jax.vmap(manifold.logmap_0, in_axes=(0, None))(y_NO, c).reshape(batch, out_h, out_w, -1)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hypconv_poincare_matches_the_ball_route(c):
    """float64, patch vectors at t = √c‖v‖ ≤ 3: outputs and input gradients equal the ball route
    (expmap_0 → compute_mlr_pp → sinh → lift → proj → logmap_0) to 1e-12 relative."""
    dtype = jnp.float64
    layer = PoincarePPConv2D(
        in_channels=3, out_channels=5, kernel_size=3, rngs=nnx.Rngs(0), input_space="tangent", param_dtype=dtype, dtype=dtype
    )
    key_k, key_b, key_x, key_w = jax.random.split(jax.random.PRNGKey(0), 4)
    # Identity init plus a perturbation, so every patch coordinate reaches every output channel.
    layer.kernel[...] = layer.kernel[...] + 0.05 * jax.random.normal(key_k, layer.kernel[...].shape, dtype=dtype)
    layer.bias[...] = 0.2 * jax.random.normal(key_b, layer.bias[...].shape, dtype=dtype)
    x_BHWC = jax.random.normal(key_x, (2, 5, 5, 3), dtype=dtype)
    x_BHWC = 3.0 / (jnp.sqrt(c) * jnp.max(jnp.linalg.norm(_patches(layer, x_BHWC), axis=-1))) * x_BHWC
    w_BHWO = jax.random.normal(key_w, (2, 5, 5, 5), dtype=dtype)

    y_err = _max_rel_err(layer(x_BHWC, c), _ball_route(layer, x_BHWC, c))
    g_new = jax.grad(lambda x: jnp.sum(w_BHWO * layer(x, c)))(x_BHWC)
    g_old = jax.grad(lambda x: jnp.sum(w_BHWO * _ball_route(layer, x, c)))(x_BHWC)
    assert y_err < 1e-12, y_err
    assert _max_rel_err(g_new, g_old) < 1e-12, _max_rel_err(g_new, g_old)


def _patch_route(layer, x_BHWC, c):
    """The layer on its explicit patch vectors: the linear layer's tangent score of every patch, then the output map."""
    from hyperbolix.nn.poincare_linear import _poincare_sinh_logmap_0_from_u

    manifold = Poincare(dtype=layer.dtype)
    patches_BHWK = _patches(layer, x_BHWC)
    v_NO = manifold._compute_mlr_pp_tangent(
        patches_BHWK.reshape(-1, patches_BHWK.shape[-1]), layer.kernel[...], layer.bias[...], c
    )
    c = jnp.asarray(c, dtype=layer.dtype)
    return _poincare_sinh_logmap_0_from_u(jnp.sqrt(c) * v_NO, c).reshape(*patches_BHWK.shape[:3], -1)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    ("kernel_size", "stride", "padding", "spatial"),
    [
        (3, 1, "SAME", (5, 6)),
        (3, 2, "SAME", (6, 5)),
        ((2, 3), (1, 2), "VALID", (6, 7)),
        (1, 2, "VALID", (4, 4)),
        (4, 1, "SAME", (5, 5)),
    ],
)
def test_hypconv_poincare_native_convolution_matches_the_patch_route(kernel_size, stride, padding, spatial, dtype):
    """The layer forms the patch products by a convolution and the patch norms by a window sum. Output and gradients in
    the input, kernel, bias and ``c`` equal those of the layer on its explicit patches: strides, even and rectangular
    kernels (a transposed patch order would show), both paddings, and an image with an all-zero patch."""
    c = 0.7
    layer = PoincarePPConv2D(
        in_channels=3,
        out_channels=5,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        rngs=nnx.Rngs(0),
        input_space="tangent",
        init="row_norm",
        param_dtype=dtype,
        dtype=dtype,
    )
    key_b, key_x, key_w = jax.random.split(jax.random.PRNGKey(0), 3)
    layer.bias[...] = 0.2 * jax.random.normal(key_b, layer.bias[...].shape, dtype=dtype)
    x_BHWC = jax.random.normal(key_x, (2, *spatial, 3), dtype=dtype)
    x_BHWC = x_BHWC.at[1, :4, :4].set(0.0)
    graphdef, params = nnx.split(layer)
    w_BHWO = jax.random.normal(key_w, layer(x_BHWC, c).shape, dtype=dtype)

    def out_and_grads(route):
        def loss(params, x, c):
            return jnp.sum(w_BHWO * route(nnx.merge(graphdef, params), x, c))

        out = route(layer, x_BHWC, c)
        return [out, *jax.tree.leaves(jax.grad(loss, argnums=(0, 1, 2))(params, x_BHWC, jnp.asarray(c, dtype=dtype)))]

    tol = 5e-6 if dtype == jnp.float32 else 1e-13
    got, want = out_and_grads(lambda layer, x, c: layer(x, c)), out_and_grads(_patch_route)
    assert len(got) == len(want) == 5
    for g, w in zip(got, want, strict=True):
        assert g.dtype == w.dtype == dtype and g.shape == w.shape
        # The gradient in c is one sum over all outputs with weights of both signs, so its rounding error is measured
        # against those terms, not against the sum: a wider bound than for the arrays.
        scale = 10.0 if g.ndim == 0 else 1.0
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=0, atol=scale * tol * float(jnp.max(jnp.abs(w))))


def _decimal_sinh_logmap_0(u_BO, c):
    """asinh(‖s‖)/(2√c‖s‖)·s with s = sinh(u), in 50-digit decimal on the float64 values of u."""
    import decimal
    from decimal import Decimal as Dec

    decimal.getcontext().prec = 50
    sqrt_c = Dec(float(c)).sqrt()
    out = np.zeros(np.shape(u_BO))
    for b, row in enumerate(np.asarray(u_BO, np.float64)):
        s = [(Dec(float(u)).exp() - (-Dec(float(u))).exp()) / 2 for u in row]
        norm = sum(e * e for e in s).sqrt()
        if norm == 0:
            continue
        ratio = (norm + (norm * norm + 1).sqrt()).ln() / (2 * sqrt_c * norm)
        out[b] = [float(ratio * e) for e in s]
    return out


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_poincare_sinh_logmap_0_from_u_jacobian_at_zero_and_at_the_branch_switch(c):
    """The output map asinh(‖s‖)/(2√c‖s‖)·s, s = sinh(u), against central differences (float64).

    At u = 0 the Jacobian is exactly I/(2√c) (a normalized spelling gives 0 there). At max|u| = 1
    the evaluation switches from the asinhc branch to the log branch, and the ±h steps land on both
    sides of it; the values on both sides match a 50-digit reference.
    """
    from hyperbolix.nn.poincare_linear import _poincare_sinh_logmap_0_from_u

    dtype, h = jnp.float64, 1e-6

    def out_O(u_O):
        return _poincare_sinh_logmap_0_from_u(u_O[None, :], c)[0]

    def fd_jacobian(u_O):
        eye_OO = jnp.eye(u_O.shape[0], dtype=dtype)
        return jnp.stack([(out_O(u_O + h * e_O) - out_O(u_O - h * e_O)) / (2 * h) for e_O in eye_OO], axis=1)

    zero_O = jnp.zeros((5,), dtype=dtype)
    jac_OO = jax.jacrev(out_O)(zero_O)
    assert jnp.allclose(jac_OO, jnp.eye(5, dtype=dtype) / (2 * jnp.sqrt(c)), rtol=0.0, atol=1e-15), jac_OO
    assert jnp.allclose(fd_jacobian(zero_O), jac_OO, rtol=0.0, atol=1e-9)

    switch_O = jnp.array([1.0, -0.7, 0.3, 0.0, -0.95], dtype=dtype)
    assert jnp.allclose(fd_jacobian(switch_O), jax.jacrev(out_O)(switch_O), rtol=0.0, atol=1e-8)
    for u_O in (switch_O * (1.0 + 1e-3), switch_O * (1.0 - 1e-3)):  # log branch and asinhc branch
        expected_O = _decimal_sinh_logmap_0(np.asarray(u_O)[None, :], c)[0]
        assert np.allclose(np.asarray(out_O(u_O)), expected_O, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_poincare_sinh_logmap_0_from_u_large_scores_f32(c):
    """float32: 64-wide score rows u = √c·v past the sinh clip (87.8) and past sinh's overflow
    (|u| up to 1000), and ordinary rows, match a 50-digit reference to 2e-6 relative.

    v1.5.2 formed sinh(u) first; math_utils.sinh clips at ±87.8, so its √c·‖out‖ capped at ≈ 43.9 and
    rows past the clip bent toward the diagonal (relative error up to ~1 here).
    """
    from hyperbolix.nn.poincare_linear import _poincare_sinh_logmap_0_from_u

    rng = np.random.default_rng(0)
    signs_BO = rng.choice([-1.0, 1.0], size=(5, 64))
    u_BO = (
        np.stack(
            [
                rng.uniform(80.0, 100.0, 64),  # every entry around the clip
                np.r_[1000.0, rng.uniform(0.0, 1.0, 63)],  # one dominant entry past float64 sinh's overflow
                rng.uniform(150.0, 300.0, 64),
                rng.uniform(1.0, 12.0, 64),  # moderate
                rng.uniform(0.0, 0.02, 64),  # small (asinhc branch)
            ]
        )
        * signs_BO
    )
    u32_BO = u_BO.astype(np.float32)

    got_BO = np.asarray(_poincare_sinh_logmap_0_from_u(jnp.asarray(u32_BO), c), dtype=np.float64)
    expected_BO = _decimal_sinh_logmap_0(u32_BO.astype(np.float64), c)

    assert np.isfinite(got_BO).all()
    rel_err_B = np.max(np.abs(got_BO - expected_BO), axis=-1) / np.max(np.abs(expected_BO), axis=-1)
    assert np.all(rel_err_B < 2e-6), rel_err_B


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hypconv_poincare_large_tangent_input_f32_matches_f64(c):
    """float32, 64 channels, N(0, 1)·10 tangent input with a fan-in normal kernel: the scores reach
    √c·v ≈ 100, past the float32 sinh clip. Outputs and input gradients match float64 on the same
    inputs and parameters to 3e-5 (v1.5.2: 4.4e-1 / 4.3e-1)."""
    in_ch = out_ch = 64
    layer32, layer64 = (
        PoincarePPConv2D(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            param_dtype=dt,
            init="fan_in",
            input_space="tangent",
            dtype=dt,
        )
        for dt in (jnp.float32, jnp.float64)
    )
    layer64.kernel[...] = layer32.kernel[...].astype(jnp.float64)
    layer64.bias[...] = layer32.bias[...].astype(jnp.float64)
    x32_BHWC = 10.0 / np.sqrt(c) * jax.random.normal(jax.random.PRNGKey(1), (2, 6, 6, in_ch), dtype=jnp.float32)
    w32_BHWO = jax.random.normal(jax.random.PRNGKey(2), (2, 6, 6, out_ch), dtype=jnp.float32)

    def out_and_grad(layer, x, w):
        return layer(x, c), jax.grad(lambda xx: jnp.sum(w * layer(xx, c)))(x)

    y32, g32 = out_and_grad(layer32, x32_BHWC, w32_BHWO)
    y64, g64 = out_and_grad(layer64, x32_BHWC.astype(jnp.float64), w32_BHWO.astype(jnp.float64))
    assert float(jnp.max(jnp.abs(y64))) * np.sqrt(c) > 45.0  # past the old √c·‖out‖ cap of ≈ 43.9
    assert _max_rel_err(y32, y64) < 3e-5, _max_rel_err(y32, y64)
    assert _max_rel_err(g32, g64) < 3e-5, _max_rel_err(g32, g64)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hypconv_poincare_far_patches_f32(c):
    """float32, every 3x3 patch at t = √c‖v‖ = 8 (beta_scale included): outputs and input gradients
    match float64 on the same inputs and parameters.

    The ball route capped the patch at t ≈ 6.33 (c = 1) and the output tangent norm at ≈ 6.33/√c:
    outputs 1.7e-1 … 2.3e-1 and input gradients 2.0e-1 … 3.5e-1 off (probe_old.out, default identity
    init); here 5.7e-7 / 8.1e-7 at most.
    """
    in_ch, out_ch, t = 4, 8, 8.0
    layer32, layer64 = (
        PoincarePPConv2D(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            padding="VALID",
            param_dtype=dt,
            input_space="tangent",
            dtype=dt,
        )
        for dt in (jnp.float32, jnp.float64)
    )
    layer32.bias[...] = 0.2 * jax.random.normal(jax.random.PRNGKey(1), (out_ch, 1), dtype=jnp.float32)
    layer64.kernel[...] = layer32.kernel[...].astype(jnp.float64)
    layer64.bias[...] = layer32.bias[...].astype(jnp.float64)
    # Every pixel at tangent norm rho, so each full 3x3 patch has √c·beta_scale·3·rho = t.
    u_BHWC = jax.random.normal(jax.random.PRNGKey(0), (2, 6, 6, in_ch), dtype=jnp.float64)
    rho = t / (jnp.sqrt(c) * layer32.beta_scale * 3)
    x32_BHWC = (rho * u_BHWC / jnp.linalg.norm(u_BHWC, axis=-1, keepdims=True)).astype(jnp.float32)
    w32_BHWO = jax.random.normal(jax.random.PRNGKey(2), (2, 4, 4, out_ch), dtype=jnp.float32)

    def out_and_grad(layer, x, w):
        return layer(x, c), jax.grad(lambda xx: jnp.sum(w * layer(xx, c)))(x)

    y32, g32 = out_and_grad(layer32, x32_BHWC, w32_BHWO)
    y64, g64 = out_and_grad(layer64, x32_BHWC.astype(jnp.float64), w32_BHWO.astype(jnp.float64))

    assert _max_rel_err(y32, y64) < 1e-5, _max_rel_err(y32, y64)
    assert _max_rel_err(g32, g64) < 1e-5, _max_rel_err(g32, g64)


@pytest.mark.parametrize(("in_channels", "kernel"), [(1, 3), (3, 3), (16, 3), (64, 3), (512, 5), (2048, 7)])
def test_beta_scale_is_the_double_precision_ratio(in_channels, kernel):
    """``beta_scale`` is ``B(n/2, 1/2) / B(n_i/2, 1/2)`` computed in double precision, as a Python float.

    On this grid it agrees with SciPy to 1e-10 (the three ``lgamma`` terms cancel a little at large ``n``).

    Regression: ``jax.scipy.special.beta`` computed it in JAX's default dtype, which put the float32
    value up to 1.3e-6 relative from the true ratio (12 rounding steps at one input channel) and
    made a layer's scale differ between processes with and without ``jax_enable_x64``.
    """
    n, n_i = kernel * kernel * in_channels, in_channels
    expected = scipy.special.beta(n / 2.0, 0.5) / scipy.special.beta(n_i / 2.0, 0.5)
    layer = PoincarePPConv2D(
        in_channels=in_channels, out_channels=4, kernel_size=kernel, rngs=nnx.Rngs(0), input_space="tangent", dtype=jnp.float32
    )
    assert type(layer.beta_scale) is float
    assert layer.beta_scale == beta_concat_scale(n, n_i)
    assert layer.beta_scale == pytest.approx(expected, rel=1e-10, abs=0)
    # The manifold's beta-concatenation uses the same scale.
    manifold = Poincare(dtype=jnp.float64)
    v_MD = jnp.full((kernel * kernel, n_i), 1e-3, dtype=jnp.float64)
    points_MD = jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_MD, 1.0)
    out = manifold.logmap_0(manifold.beta_concat(points_MD, 1.0), 1.0)
    np.testing.assert_allclose(np.asarray(out), expected * 1e-3, rtol=1e-9)


@pytest.mark.parametrize("input_space", ["tangent", "manifold"])
def test_hypconv_poincare_computes_in_the_manifold_dtype(input_space):
    """float64 input on a float32 manifold: the beta scaling and the patches run in float32, so the
    output equals the float32 input's (v1.5.2 scaled in float64 first)."""
    layer = PoincarePPConv2D(
        in_channels=3,
        out_channels=4,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        input_space=input_space,
        init="fan_in",
        dtype=jnp.float32,
    )
    x64 = 0.3 * jax.random.normal(jax.random.PRNGKey(0), (2, 5, 5, 3), dtype=jnp.float64)
    if input_space == "manifold":
        x64 = jax.vmap(Poincare(dtype=jnp.float64).expmap_0, in_axes=(0, None))(x64.reshape(-1, 3), 1.0).reshape(x64.shape)
    out = layer(x64, 1.0)
    assert out.dtype == jnp.float32
    assert jnp.array_equal(out, layer(x64.astype(jnp.float32), 1.0))


def test_poincare_pp_conv_requires_its_arguments():
    """Each required constructor argument has no default, the constructor takes no positional
    argument, and a call without ``c`` raises ``TypeError``."""
    required = {"in_channels": 3, "out_channels": 4, "kernel_size": 3, "input_space": "tangent", "rngs": nnx.Rngs(0)}
    for name in required:
        with pytest.raises(TypeError):
            PoincarePPConv2D(**{k: v for k, v in required.items() if k != name})
    with pytest.raises(TypeError):
        PoincarePPConv2D(*required.values())
    with pytest.raises(TypeError):
        PoincarePPConv2D(**required)(jnp.zeros((1, 5, 5, 3)))


def test_poincare_pp_conv_init_schemes():
    """``init_scale`` replaces the scheme's scale (the identity's diagonal, the fan-in standard
    deviation of the same draw); an unknown scheme raises."""
    kw = {"in_channels": 2, "out_channels": 3, "kernel_size": 2, "input_space": "tangent", "rngs": nnx.Rngs(0)}
    identity = PoincarePPConv2D(**kw).kernel[...]
    assert jnp.array_equal(identity, 0.5 * jnp.eye(3, 8, dtype=identity.dtype))
    assert jnp.array_equal(PoincarePPConv2D(**kw, init_scale=1.0).kernel[...], 2.0 * identity)
    unit = PoincarePPConv2D(**{**kw, "rngs": nnx.Rngs(0)}, init="fan_in", init_scale=1.0).kernel[...]
    half = PoincarePPConv2D(**{**kw, "rngs": nnx.Rngs(0)}, init="fan_in", init_scale=0.5).kernel[...]
    assert jnp.array_equal(half, 0.5 * unit)
    with pytest.raises(ValueError, match="init"):
        PoincarePPConv2D(**kw, init="uniform")


@pytest.mark.parametrize(
    "make",
    [
        lambda **kw: PoincarePPConv2D(in_channels=2, out_channels=3, kernel_size=2, input_space="tangent", **kw),
        lambda **kw: PoincarePPConv2D(
            in_channels=2, out_channels=3, kernel_size=2, input_space="tangent", init="fan_in", **kw
        ),
        lambda **kw: PoincarePPLinear(in_dim=4, out_dim=3, input_space="tangent", **kw),
    ],
    ids=["conv-identity", "conv-fan_in", "linear"],
)
@pytest.mark.parametrize("param_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("as_scalar", [np.float64, partial(jnp.asarray, dtype=jnp.float64)], ids=["np", "jnp"])
def test_poincare_pp_init_scale_never_promotes_the_kernel(make, param_dtype, as_scalar):
    """A strongly typed float64 ``init_scale`` (here under x64) gives the kernel of the Python float:
    same dtype (``param_dtype``) and same bits."""
    reference = make(rngs=nnx.Rngs(0), param_dtype=param_dtype, init_scale=0.3).kernel[...]
    kernel = make(rngs=nnx.Rngs(0), param_dtype=param_dtype, init_scale=as_scalar(0.3)).kernel[...]
    assert reference.dtype == kernel.dtype == jnp.dtype(param_dtype)
    assert jnp.array_equal(kernel, reference)
