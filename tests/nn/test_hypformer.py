"""Tests for Hyperbolic Transformation Component (HTC) and Hyperbolic Regularization Component (HRC)."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import (
    HyperboloidFGGBatchNorm,
    HyperboloidHRCBatchNorm,
    HyperboloidHRCDropout,
    HyperboloidHRCLayerNorm,
    HyperboloidHRCRMSNorm,
    HyperboloidHTCLinear,
    hyperboloid_gelu,
    hyperboloid_hrc,
    hyperboloid_htc,
    hyperboloid_relu,
)

hyperboloid = Hyperboloid()

# Manifold constraint tests (most critical)


def test_hrc_manifold_constraint_same_curvature():
    """Test that HRC output satisfies hyperboloid constraint when c_in = c_out."""
    c = 1.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c)

    y = hyperboloid_relu(x, c, c_out=c)

    assert hyperboloid.is_in_manifold(y, c, atol=1e-5)


def test_hrc_manifold_constraint_different_curvature():
    """HRC output satisfies the hyperboloid constraint when c_in != c_out, eagerly and jitted."""
    c_in = 1.0
    c_out = 2.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c_in)

    y = hyperboloid_relu(x, c_in, c_out=c_out)

    assert hyperboloid.is_in_manifold(y, c_out, atol=1e-5)

    y_jit = jax.jit(lambda z, a, b: hyperboloid_relu(z, a, c_out=b))(x, c_in, c_out)
    assert jnp.allclose(y_jit, y, atol=1e-10)


def test_hrc_manifold_constraint_batch():
    """Test manifold constraint for batched inputs."""
    c_in = 1.0
    c_out = 2.0
    batch_size = 32
    dim = 5

    x = jax.random.normal(jax.random.PRNGKey(0), (batch_size, dim))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, c_in)

    y = hyperboloid_relu(x, c_in, c_out=c_out)

    # Check each point in batch
    for i in range(batch_size):
        assert hyperboloid.is_in_manifold(y[i], c_out, atol=1e-5)


def test_htc_manifold_constraint_same_curvature():
    """Test that HTC output satisfies hyperboloid constraint when c_in = c_out."""
    c = 1.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c)

    # Define a simple linear transformation
    W = jax.random.normal(jax.random.PRNGKey(0), (3, 4))

    def linear(z):
        return z @ W.T

    y = hyperboloid_htc(x, linear, c, c_out=c)

    assert hyperboloid.is_in_manifold(y, c, atol=1e-5)


def test_htc_manifold_constraint_different_curvature():
    """HTC output satisfies the hyperboloid constraint when c_in != c_out, eagerly and jitted."""
    c_in = 1.0
    c_out = 2.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c_in)

    W = jax.random.normal(jax.random.PRNGKey(0), (3, 4))

    def linear(z):
        return z @ W.T

    y = hyperboloid_htc(x, linear, c_in, c_out=c_out)

    assert hyperboloid.is_in_manifold(y, c_out, atol=1e-5)

    y_jit = jax.jit(lambda z, a, b: hyperboloid_htc(z, linear, a, c_out=b))(x, c_in, c_out)
    assert jnp.allclose(y_jit, y, atol=1e-10)


# NOTE: the former ``hrc_equals_hyp_{relu,tanh,leaky_relu,swish}`` equivalence tests were
# removed as vacuous: ``hyp_relu(x, c)`` is literally ``return hrc_relu(x, c_in=c, c_out=c)``
# (and likewise for the other three), so those tests compared a function to itself.
# The activation semantics are covered by the oracles in test_hyperboloid_activations.py.


# Shape tests


def test_hrc_shape_single():
    """Test HRC preserves shape for single point."""
    c = 1.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c)

    y = hyperboloid_relu(x, c, c_out=c)

    assert y.shape == x.shape


def test_hrc_shape_batch():
    """Test HRC shape for batched inputs."""
    c = 1.0
    batch_size = 32
    dim = 5

    x = jax.random.normal(jax.random.PRNGKey(0), (batch_size, dim))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, c)

    y = hyperboloid_relu(x, c, c_out=2.0)

    assert y.shape == x.shape


def test_hrc_shape_multi_dim():
    """Test HRC with multi-dimensional batch (e.g., feature maps)."""
    c = 1.0
    x = jax.random.normal(jax.random.PRNGKey(0), (4, 16, 16, 10))
    x = jax.vmap(
        jax.vmap(jax.vmap(hyperboloid.proj, in_axes=(0, None)), in_axes=(0, None)),
        in_axes=(0, None),
    )(x, c)

    y = hyperboloid_relu(x, c, c_out=c)

    assert y.shape == x.shape


def test_htc_shape_change():
    """Test HTC with dimension change (in_dim != out_dim)."""
    c = 1.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c)

    # Transform from 4D to 3D spatial (output will be 4D: 3 spatial + 1 time)
    W = jax.random.normal(jax.random.PRNGKey(0), (3, 4))

    def linear(z):
        return z @ W.T

    y = hyperboloid_htc(x, linear, c, c_out=c)

    assert y.shape == (4,)  # 3 spatial + 1 time


# Gradient tests


def test_hrc_gradients_finite():
    """Test that gradients through HRC are finite."""
    c_in = 1.0
    c_out = 2.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c_in)

    def loss_fn(x_input):
        y = hyperboloid_relu(x_input, c_in, c_out=c_out)
        return jnp.sum(y**2)

    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(x)

    assert jnp.all(jnp.isfinite(grads))


def test_htc_gradients_finite():
    """Test that gradients through HTC are finite."""
    c_in = 1.0
    c_out = 2.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c_in)

    W = jax.random.normal(jax.random.PRNGKey(0), (3, 4))

    def loss_fn(x_input):
        y = hyperboloid_htc(x_input, lambda z: z @ W.T, c_in, c_out=c_out)
        return jnp.sum(y**2)

    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(x)

    assert jnp.all(jnp.isfinite(grads))


def test_gradients_wrt_curvature():
    """Test gradients with respect to curvature parameters."""
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, 1.0)

    def loss_fn(c_out_val):
        y = hyperboloid_relu(x, 1.0, c_out=c_out_val)
        return jnp.sum(y**2)

    grad_fn = jax.grad(loss_fn)
    grad_c = grad_fn(2.0)

    assert jnp.isfinite(grad_c)


# JIT compatibility tests
#
# NOTE: the standalone ``test_hrc_jit`` / ``test_htc_jit`` / ``test_fgg_*_jit``-style
# smoke tests were folded into their eager siblings, which now assert
# ``allclose(jitted, eager)`` -- a jitted run that merely produces finite, on-manifold
# values proves nothing the eager test did not already prove.


def test_hrc_module_nnx_jit_matches_eager():
    """HRC NNX modules run under nnx.jit and return the eager result."""
    dropout = HyperboloidHRCDropout(rate=0.1, rngs=nnx.Rngs(dropout=42))

    @nnx.jit
    def forward(model, x, c_in, c_out):
        return model(x, c_in, c_out=c_out, deterministic=True)

    c_in = 1.0
    c_out = 2.0
    x = jnp.ones((8, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, c_in)

    y = forward(dropout, x, c_in, c_out)
    y_eager = dropout(x, c_in, c_out=c_out, deterministic=True)

    assert y.shape == x.shape
    assert jnp.allclose(y, y_eager, atol=1e-10)


# Edge case tests


def test_hrc_zero_spatial_components():
    """Test HRC when spatial components become zero after activation."""
    c_in = 1.0
    c_out = 2.0

    # Create point with negative spatial components that ReLU will zero out
    x = jnp.array([1.0 / jnp.sqrt(c_in), -0.1, -0.2, -0.15])

    y = hyperboloid_relu(x, c_in, c_out=c_out)

    # Should be close to origin on output manifold
    expected_origin = jnp.array([1.0 / jnp.sqrt(c_out), 0.0, 0.0, 0.0])
    assert jnp.allclose(y, expected_origin, atol=1e-6)


def test_htc_zero_output():
    """Test HTC when linear transformation produces near-zero output."""
    c_in = 1.0
    c_out = 2.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c_in)

    # Zero transformation
    def zero_transform(z):
        return jnp.zeros(3)

    y = hyperboloid_htc(x, zero_transform, c_in, c_out=c_out)

    # Should be close to origin on output manifold
    expected_origin = jnp.array([1.0 / jnp.sqrt(c_out), 0.0, 0.0, 0.0])
    assert jnp.allclose(y, expected_origin, atol=1e-6)


def test_curvature_ratio_extreme_values():
    """Test HRC with extreme curvature ratios."""
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, 1.0)

    # Very small to very large curvature
    y = hyperboloid_relu(x, 0.1, c_out=10.0)
    assert hyperboloid.is_in_manifold(y, 10.0, atol=1e-4)

    # Very large to very small curvature
    x = hyperboloid.proj(x, 10.0)
    y = hyperboloid_relu(x, 10.0, c_out=0.1)
    assert hyperboloid.is_in_manifold(y, 0.1, atol=1e-4)


# NNX Module tests


def test_htc_linear_forward():
    """Test HyperboloidHTCLinear forward pass."""
    layer = HyperboloidHTCLinear(in_dim=5, out_dim=9, rngs=nnx.Rngs(0))

    x = jnp.ones((32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    y = layer(x, 1.0, c_out=2.0)

    assert y.shape == (32, 9)  # 8 spatial + 1 time
    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 2.0, atol=1e-5)


def test_htc_linear_gradient():
    """Test gradients through HyperboloidHTCLinear."""
    layer = HyperboloidHTCLinear(in_dim=5, out_dim=9, rngs=nnx.Rngs(0))

    x = jnp.ones((32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    def loss_fn(model):
        y = model(x, 1.0, c_out=2.0)
        return jnp.sum(y**2)

    loss, grads = nnx.value_and_grad(loss_fn)(layer)

    assert jnp.isfinite(loss)
    # Check that gradients exist and are finite
    assert hasattr(grads, "kernel")
    assert jnp.all(jnp.isfinite(grads.kernel[...]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_htc_linear_return_space_matches_full_output(dtype):
    """return_space=True gives exactly the spatial part y[..., 1:] of the full output (c_in != c_out)."""
    layer = HyperboloidHTCLinear(in_dim=5, out_dim=9, rngs=nnx.Rngs(0))
    c_in, c_out = 0.7, 2.0

    manifold = Hyperboloid(dtype=dtype)
    x = jax.random.normal(jax.random.PRNGKey(3), (2, 16, 5), dtype=dtype)
    x = jax.vmap(manifold.proj, in_axes=(0, None))(x.reshape(-1, 5), c_in).reshape(2, 16, 5)

    y = layer(x, c_in, c_out=c_out)
    y_space = layer(x, c_in, c_out=c_out, return_space=True)

    assert y_space.shape == (2, 16, 8)
    assert y_space.dtype == dtype
    assert jnp.array_equal(y_space, y[..., 1:])

    @nnx.jit(static_argnums=(4,))
    def forward(model, inputs, a, b, return_space):
        return model(inputs, a, c_out=b, return_space=return_space)

    assert jnp.array_equal(forward(layer, x, c_in, c_out, True), forward(layer, x, c_in, c_out, False)[..., 1:])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_htc_linear_return_space_gradients_match_sliced_full_output(dtype):
    """return_space=True skips the time coordinate (1.7.0, ``htc(return_space=True)``); its parameter and input
    gradients equal those of slicing the full output (v1.6.0) to rounding, jitted, at c_in != c_out."""
    layer = HyperboloidHTCLinear(in_dim=5, out_dim=9, param_dtype=dtype, rngs=nnx.Rngs(1))
    c_in, c_out = 0.7, 2.0
    x = jax.random.normal(jax.random.PRNGKey(4), (13, 5), dtype=dtype) * 2.0
    x = jax.vmap(Hyperboloid(dtype=dtype).proj, in_axes=(0, None))(x, c_in)
    graphdef, state = nnx.split(layer)

    def loss(return_space):
        def fn(state, x):
            y = nnx.merge(graphdef, state)(x, c_in, c_out=c_out, return_space=return_space)
            return jnp.sum(jnp.sin(y if return_space else y[..., 1:]))

        return fn

    grads_space = jax.jit(jax.grad(loss(True), argnums=(0, 1)))(state, x)
    grads_sliced = jax.jit(jax.grad(loss(False), argnums=(0, 1)))(state, x)
    rtol = 1e-6 if dtype == jnp.float32 else 1e-14
    for got, expected in zip(jax.tree.leaves(grads_space), jax.tree.leaves(grads_sliced), strict=True):
        assert float(jnp.max(jnp.abs(got - expected))) <= rtol * float(jnp.max(jnp.abs(expected)))


def test_hrc_dropout_training_vs_eval():
    """Test HyperboloidHRCDropout behaves differently in training vs eval mode."""
    dropout = HyperboloidHRCDropout(rate=0.5, rngs=nnx.Rngs(dropout=42))

    x = jnp.ones((32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    # Training mode (stochastic)
    y_train = dropout(x, 1.0, c_out=1.0, deterministic=False)

    # Eval mode (deterministic)
    y_eval = dropout(x, 1.0, c_out=1.0, deterministic=True)

    # In eval mode, output should match input (no dropout)
    assert jnp.allclose(y_eval, x, atol=1e-6)

    # In training mode, some values should be different (dropped out)
    # Note: This test might rarely fail due to randomness
    assert not jnp.allclose(y_train, x, atol=1e-6)


def test_hrc_dropout_mode_follows_eval_train_and_view():
    """``model.eval()``/``model.train()`` and ``nnx.view`` reach the inner dropout when no flag is passed."""
    dropout = HyperboloidHRCDropout(rate=0.5, rngs=nnx.Rngs(dropout=42))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(jnp.ones((32, 5)), 1.0)

    assert not jnp.allclose(dropout(x, 1.0), x, atol=1e-6)  # default: training
    assert jnp.allclose(nnx.view(dropout, deterministic=True)(x, 1.0), x, atol=1e-6)
    dropout.eval()
    assert jnp.allclose(dropout(x, 1.0), x, atol=1e-6)
    dropout.train()
    assert not jnp.allclose(dropout(x, 1.0), x, atol=1e-6)
    assert jnp.allclose(HyperboloidHRCDropout(rate=0.5, rngs=nnx.Rngs(dropout=42), deterministic=True)(x, 1.0), x, atol=1e-6)


def test_hrc_layernorm_forward():
    """Test HyperboloidHRCLayerNorm forward pass."""
    ln = HyperboloidHRCLayerNorm(dim=5, rngs=nnx.Rngs(0))

    x = jnp.ones((32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    y = ln(x, 1.0, c_out=2.0)

    assert y.shape == x.shape
    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 2.0, atol=1e-5)


# Additional activation tests


def test_hrc_gelu():
    """Test HRC with GELU activation."""
    c_in = 1.0
    c_out = 2.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c_in)

    y = hyperboloid_gelu(x, c_in, c_out=c_out)

    assert hyperboloid.is_in_manifold(y, c_out, atol=1e-5)


def test_hrc_with_custom_function():
    """Test HRC with a custom function."""
    c = 1.0
    x = jnp.array([1.05, 0.1, -0.2, 0.15])
    x = hyperboloid.proj(x, c)

    def custom_activation(z):
        return jax.nn.gelu(z) * 0.5

    y = hyperboloid_hrc(x, custom_activation, c, c_out=c)

    assert hyperboloid.is_in_manifold(y, c, atol=1e-5)


# Batch consistency tests


def test_hrc_batch_consistency():
    """Test that batched HRC gives same results as individual applications."""
    c_in = 1.0
    c_out = 2.0

    # Create batch of points
    batch_size = 8
    x_batch = jax.random.normal(jax.random.PRNGKey(0), (batch_size, 5))
    x_batch = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x_batch, c_in)

    # Apply HRC to batch
    y_batch = hyperboloid_relu(x_batch, c_in, c_out=c_out)

    # Apply HRC to individual points
    for i in range(batch_size):
        y_single = hyperboloid_relu(x_batch[i], c_in, c_out=c_out)
        assert jnp.allclose(y_batch[i], y_single, atol=1e-6)


# HyperboloidHRCBatchNorm tests


def test_hrc_batchnorm_forward():
    """Test HyperboloidHRCBatchNorm forward pass with manifold constraint."""
    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    # Training mode
    y = bn(x, 1.0, c_out=1.0, use_running_average=False)

    assert y.shape == x.shape
    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 1.0, atol=1e-5)


def test_hrc_batchnorm_curvature_change():
    """HyperboloidHRCBatchNorm with curvature change, eagerly and under nnx.jit."""
    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))

    c_in = 1.0
    c_out = 2.0
    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, c_in)

    y = bn(x, c_in, c_out=c_out, use_running_average=False)

    assert y.shape == x.shape
    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], c_out, atol=1e-5)

    # In training mode the normalization uses batch statistics, so the jitted
    # forward must reproduce the eager output exactly despite the running-stat update.
    @nnx.jit
    def forward(model, inputs, a, b):
        return model(inputs, a, c_out=b, use_running_average=False)

    assert jnp.allclose(forward(bn, x, c_in, c_out), y, atol=1e-10)


def test_hrc_batchnorm_training_vs_eval():
    """Test HyperboloidHRCBatchNorm behaves differently in training vs eval mode."""
    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    # Training mode - update running statistics
    y_train1 = bn(x, 1.0, c_out=1.0, use_running_average=False)
    y_train2 = bn(x, 1.0, c_out=1.0, use_running_average=False)

    # Evaluation mode - use running statistics
    y_eval = bn(x, 1.0, c_out=1.0, use_running_average=True)

    # All outputs should be valid manifold points
    for i in range(32):
        assert hyperboloid.is_in_manifold(y_train1[i], 1.0, atol=1e-5)
        assert hyperboloid.is_in_manifold(y_train2[i], 1.0, atol=1e-5)
        assert hyperboloid.is_in_manifold(y_eval[i], 1.0, atol=1e-5)

    # Eval mode output should be different from training mode
    # (using running average vs batch statistics)
    assert not jnp.allclose(y_eval, y_train1, atol=1e-6)


def test_hrc_batchnorm_constructor_use_running_average():
    """The constructor's ``use_running_average`` reaches the inner ``nnx.BatchNorm``.

    Built in eval mode, a call without the switch normalizes with the running statistics and
    leaves them alone; a call-time ``False`` overrides it; ``.train()``/``.eval()`` flip it.
    """
    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5)) + 0.5
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0), use_running_average=True)
    y_default = bn(x, 1.0)
    assert jnp.all(bn.bn.mean[...] == 0.0) and jnp.all(bn.bn.var[...] == 1.0)
    y_eval = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))(x, 1.0, use_running_average=True)
    assert jnp.array_equal(y_default, y_eval)

    y_batch = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))(x, 1.0, use_running_average=False)
    assert not jnp.allclose(y_default, y_batch, atol=1e-3)

    # A call-time False overrides the constructor: batch statistics, running mean moves.
    override = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0), use_running_average=True)
    assert jnp.array_equal(override(x, 1.0, use_running_average=False), y_batch)
    assert not jnp.all(override.bn.mean[...] == 0.0)

    # model.train() switches to batch statistics, model.eval() back.
    flipped = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0), use_running_average=True)
    flipped.train()
    assert jnp.array_equal(flipped(x, 1.0), y_batch)
    flipped.eval()
    mean_before = flipped.bn.mean[...]
    flipped(x, 1.0)
    assert jnp.array_equal(flipped.bn.mean[...], mean_before)


def test_hrc_batchnorm_update_running_stats(on_gpu: bool):
    """``update_running_stats=False`` normalizes with the batch statistics and leaves the running ones alone.

    The default (``True``) moves them; ``False`` gives the same output, eagerly, under ``nnx.jit`` and in the
    gradient; it is ignored with the running statistics; and a module closed over in ``nnx.fori_loop`` runs
    with it, where the write of the default raises.
    """
    import flax

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5)) + 0.5
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    updated = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))
    frozen = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))
    y_updated = updated(x, 1.0, c_out=0.5)
    assert not jnp.all(updated.bn.mean[...] == 0.0) and not jnp.all(updated.bn.var[...] == 1.0)
    assert jnp.array_equal(frozen(x, 1.0, c_out=0.5, update_running_stats=False), y_updated)
    assert jnp.all(frozen.bn.mean[...] == 0.0) and jnp.all(frozen.bn.var[...] == 1.0)

    @nnx.jit(static_argnums=2)
    def forward(model, inputs, update):
        return model(inputs, 1.0, c_out=0.5, update_running_stats=update)

    # Under jit against jit (XLA may fuse the eager arithmetic differently).
    y_updated_jit = forward(HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0)), x, True)
    y_frozen_jit = forward(frozen, x, False)
    if on_gpu:
        # The two compiled programs differ (one also returns the new statistics), and XLA:GPU's fusion autotuner can
        # emit them differently. On an idle A100 the outputs were bit-equal in 6 of 6 processes; with ten processes
        # on the GPU, 16 of 40 differed in 89 of the 160 entries, by at most 9.54e-7 (entries up to 3.7); with
        # XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false 40 of 40 were bit-equal. The bound is twice
        # the measured difference.
        assert float(jnp.max(jnp.abs(y_frozen_jit - y_updated_jit))) <= 2e-6
    else:
        assert jnp.array_equal(y_frozen_jit, y_updated_jit)
    assert jnp.all(frozen.bn.mean[...] == 0.0) and jnp.all(frozen.bn.var[...] == 1.0)

    def loss(model, update):
        return jnp.sum(model(x, 1.0, update_running_stats=update)[:, 1:] ** 2)

    grads_frozen = nnx.grad(loss)(HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0)), False)
    grads_updated = nnx.grad(loss)(HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0)), True)
    for g_frozen, g_updated in zip(jax.tree.leaves(grads_frozen), jax.tree.leaves(grads_updated), strict=True):
        assert jnp.array_equal(g_frozen, g_updated)
    assert any(jnp.any(g != 0.0) for g in jax.tree.leaves(grads_frozen))

    # With the running statistics the switch changes nothing.
    assert jnp.array_equal(
        updated(x, 1.0, use_running_average=True, update_running_stats=False), updated(x, 1.0, use_running_average=True)
    )

    def run(update):
        bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))

        def body(i, acc):
            return acc + jnp.sum(bn(x, 1.0, update_running_stats=update))

        return nnx.fori_loop(0, 2, body, jnp.zeros((), dtype=x.dtype)), bn

    with pytest.raises(flax.errors.TraceContextError):
        run(True)
    out, bn = run(False)
    assert jnp.isfinite(out)
    assert jnp.all(bn.bn.mean[...] == 0.0) and jnp.all(bn.bn.var[...] == 1.0)


def test_hrc_batchnorm_float64_keeps_float64_running_statistics():
    """``param_dtype=float64`` stores the running statistics in float64.

    Regression: ``nnx.BatchNorm`` creates its running mean and variance in float32 whatever
    ``param_dtype`` says, and NNX casts every update back to that dtype, so a float64 layer stored
    float32-rounded statistics and normalized with them in eval mode.
    """
    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0), param_dtype=jnp.float64)
    assert bn.bn.mean[...].dtype == jnp.float64 and bn.bn.var[...].dtype == jnp.float64

    spatial_BD = jax.random.normal(jax.random.PRNGKey(42), (32, 4), dtype=jnp.float64) + 0.3
    x = jnp.concatenate([jnp.sqrt(1.0 + jnp.sum(spatial_BD**2, axis=-1, keepdims=True)), spatial_BD], axis=-1)
    y_train = bn(x, 1.0, c_out=1.0, use_running_average=False)
    assert bn.bn.mean[...].dtype == jnp.float64 and bn.bn.var[...].dtype == jnp.float64

    # One update from the zero init with momentum 0.99: the stored mean is 0.01 * batch mean,
    # to float64 rounding and not to float32 rounding.
    expected = 0.01 * jnp.mean(spatial_BD, axis=0)
    assert jnp.allclose(bn.bn.mean[...], expected, rtol=1e-12, atol=0)
    assert not jnp.allclose(expected.astype(jnp.float32).astype(jnp.float64), expected, rtol=1e-12, atol=0)  # non-vacuous

    y_eval = bn(x, 1.0, c_out=1.0, use_running_average=True)
    assert y_train.dtype == jnp.float64 and y_eval.dtype == jnp.float64

    # The float32 default keeps float32 statistics, and so do half-precision parameters: a bfloat16
    # moving average with momentum 0.99 would stop moving.
    for low_or_default in (jnp.float32, jnp.bfloat16, jnp.float16):
        layer = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0), param_dtype=low_or_default)
        assert layer.bn.mean[...].dtype == jnp.float32 and layer.bn.var[...].dtype == jnp.float32


def test_hrc_batchnorm_float64_input_default_param_dtype_no_scatter_warning():
    """float64 compute with default float32 param_dtype emits no JAX unsafe-scatter FutureWarning."""
    import warnings

    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))
    spatial_BD = jax.random.normal(jax.random.PRNGKey(7), (16, 4), dtype=jnp.float64) + 0.2
    x_f64 = jnp.concatenate([jnp.sqrt(1.0 + jnp.sum(spatial_BD**2, axis=-1, keepdims=True)), spatial_BD], axis=-1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y_upd = bn(x_f64, 1.0, use_running_average=False, update_running_stats=True)
        y_frz = bn(x_f64, 1.0, use_running_average=False, update_running_stats=False)
        y_eval = bn(x_f64, 1.0, use_running_average=True)

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warnings == [], [str(w.message) for w in future_warnings]
    assert y_upd.dtype == jnp.float64 and y_frz.dtype == jnp.float64 and y_eval.dtype == jnp.float64
    assert bn.bn.mean[...].dtype == jnp.float32 and bn.bn.var[...].dtype == jnp.float32
    assert jnp.array_equal(y_upd, y_frz)


def _hrc_bn_points(shape, dtype, seed, scale=1.0):
    """Hyperboloid points (c = 0.7) with Gaussian spatial parts of the given scale."""
    spatial = scale * jax.random.normal(jax.random.PRNGKey(seed), (*shape[:-1], shape[-1] - 1), dtype=dtype)
    return jnp.concatenate([jnp.sqrt(1.0 / 0.7 + jnp.sum(spatial**2, axis=-1, keepdims=True)), spatial], axis=-1)


@pytest.mark.parametrize("use_fast_variance", [True, False])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hrc_batchnorm_matches_flax_batchnorm_bitwise(dtype, use_fast_variance):
    """The training forward is ``hyperboloid_hrc`` around a standalone ``nnx.BatchNorm``, bit for bit.

    Output, parameter gradient and input gradient of each of two training steps, and the running
    statistics after them. Non-default momentum, epsilon, scale and bias, so a constant that ignores
    the inner batch norm's setting shows.
    """
    from hyperbolix.nn._helpers import _cast_batchnorm_args_to_input_dtype

    layer = HyperboloidHRCBatchNorm(dim=6, rngs=nnx.Rngs(0), momentum=0.9, norm_eps=1e-3, param_dtype=dtype)
    layer.bn.use_fast_variance = use_fast_variance
    ref = nnx.BatchNorm(
        5,
        momentum=0.9,
        epsilon=1e-3,
        param_dtype=dtype,
        use_fast_variance=use_fast_variance,
        promote_dtype=_cast_batchnorm_args_to_input_dtype,
        rngs=nnx.Rngs(0),
    )
    ref.mean = nnx.BatchStat(jnp.zeros((5,), dtype=dtype))
    ref.var = nnx.BatchStat(jnp.ones((5,), dtype=dtype))
    for bn in (layer.bn, ref):
        bn.scale[...] = (1.0 + 0.1 * jnp.arange(5)).astype(dtype)
        bn.bias[...] = (0.05 * jnp.arange(5) - 0.1).astype(dtype)

    weights = jnp.cos(jnp.arange(16 * 6, dtype=dtype)).reshape(16, 6)

    def loss_layer(model, x):
        y = model(x, 0.7, c_out=1.3, use_running_average=False)
        return jnp.sum(jnp.sin(y) * weights), y

    def loss_ref(bn, x):
        y = hyperboloid_hrc(x, lambda z: bn(z, use_running_average=False), 0.7, c_out=1.3, eps=layer.eps)
        return jnp.sum(jnp.sin(y) * weights), y

    for seed, scale in ((1, 1.0), (2, 3.0)):
        x = _hrc_bn_points((16, 6), dtype, seed, scale)
        (_, y), (g_model, g_x) = nnx.value_and_grad(loss_layer, argnums=(0, 1), has_aux=True)(layer, x)
        (_, y_ref), (g_ref, g_x_ref) = nnx.value_and_grad(loss_ref, argnums=(0, 1), has_aux=True)(ref, x)
        assert y.dtype == dtype and jnp.array_equal(y, y_ref)
        assert jnp.array_equal(g_model.bn.scale[...], g_ref.scale[...])
        assert jnp.array_equal(g_model.bn.bias[...], g_ref.bias[...])
        assert jnp.array_equal(g_x, g_x_ref)
    assert jnp.array_equal(layer.bn.mean[...], ref.mean[...]) and jnp.array_equal(layer.bn.var[...], ref.var[...])
    assert not jnp.all(layer.bn.mean[...] == 0.0)  # non-vacuous: the statistics moved


def test_hrc_batchnorm_axis_name_averages_statistics_across_replicas():
    """``bn.axis_name`` reaches the training forward: under ``vmap`` the batch statistics are averaged over replicas.

    Reference: ``hyperboloid_hrc`` around a copy of the same ``nnx.BatchNorm`` under the same ``vmap``.
    """
    layer = HyperboloidHRCBatchNorm(dim=6, rngs=nnx.Rngs(0))
    layer.bn.axis_name = "rep"
    x_RBD = jnp.stack([_hrc_bn_points((8, 6), jnp.float32, 1), _hrc_bn_points((8, 6), jnp.float32, 2, scale=3.0)])

    y = jax.vmap(lambda x: layer(x, 0.7, update_running_stats=False), axis_name="rep")(x_RBD)

    def reference(x):
        bn = nnx.clone(layer.bn)  # new Variables inside the trace, so flax may write its statistics
        return hyperboloid_hrc(x, lambda z: bn(z, use_running_average=False), 0.7, eps=layer.eps)

    assert jnp.array_equal(y, jax.vmap(reference, axis_name="rep")(x_RBD))
    per_replica = HyperboloidHRCBatchNorm(dim=6, rngs=nnx.Rngs(0))
    y_per_replica = jax.vmap(lambda x: per_replica(x, 0.7, update_running_stats=False))(x_RBD)
    assert not jnp.allclose(y, y_per_replica, atol=1e-2)  # non-vacuous: pooled statistics differ
    assert jnp.all(layer.bn.mean[...] == 0.0) and jnp.all(layer.bn.var[...] == 1.0)


def test_hrc_batchnorm_unresolved_mode_raises():
    """Without ``use_running_average`` from the constructor or the call, flax's ``ValueError`` is raised.

    Neither mode is guessed, and the running statistics stay as they are.
    """
    bn = HyperboloidHRCBatchNorm(dim=6, rngs=nnx.Rngs(0), use_running_average=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="use_running_average"):
        bn(_hrc_bn_points((8, 6), jnp.float32, 1), 0.7)
    assert jnp.all(bn.bn.mean[...] == 0.0) and jnp.all(bn.bn.var[...] == 1.0)
    bn.train()
    assert bn(_hrc_bn_points((8, 6), jnp.float32, 1), 0.7).shape == (8, 6)


def test_hrc_batchnorm_gradient():
    """Test gradients through HyperboloidHRCBatchNorm."""
    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    def loss_fn(model):
        y = model(x, 1.0, c_out=2.0, use_running_average=False)
        return jnp.sum(y**2)

    loss, grads = nnx.value_and_grad(loss_fn)(bn)

    assert jnp.isfinite(loss)
    # Check that gradients exist for scale and bias parameters
    assert hasattr(grads.bn, "scale")
    assert hasattr(grads.bn, "bias")
    assert jnp.all(jnp.isfinite(grads.bn.scale[...]))
    assert jnp.all(jnp.isfinite(grads.bn.bias[...]))


def test_hrc_batchnorm_extreme_curvatures():
    """Test HyperboloidHRCBatchNorm with extreme curvature ratios."""
    bn = HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))

    # Very small to very large curvature
    x_small = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 0.1)
    y = bn(x_small, 0.1, c_out=10.0, use_running_average=False)

    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 10.0, atol=1e-4)

    # Very large to very small curvature
    x_large = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 10.0)
    y = bn(x_large, 10.0, c_out=0.1, use_running_average=False)

    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 0.1, atol=1e-4)


# HyperboloidHRCRMSNorm tests


def test_hrc_rmsnorm_forward():
    """Test HyperboloidHRCRMSNorm forward pass with manifold constraint."""
    rms = HyperboloidHRCRMSNorm(dim=5, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    y = rms(x, 1.0, c_out=1.0)

    assert y.shape == x.shape
    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 1.0, atol=1e-5)


def test_hrc_rmsnorm_curvature_change():
    """HyperboloidHRCRMSNorm with curvature change, eagerly and under nnx.jit."""
    rms = HyperboloidHRCRMSNorm(dim=5, rngs=nnx.Rngs(0))

    c_in = 1.0
    c_out = 2.0
    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, c_in)

    y = rms(x, c_in, c_out=c_out)

    assert y.shape == x.shape
    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], c_out, atol=1e-5)

    @nnx.jit
    def forward(model, inputs, a, b):
        return model(inputs, a, c_out=b)

    assert jnp.allclose(forward(rms, x, c_in, c_out), y, atol=1e-10)


def test_hrc_rmsnorm_gradient():
    """Test gradients through HyperboloidHRCRMSNorm."""
    rms = HyperboloidHRCRMSNorm(dim=5, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    def loss_fn(model):
        y = model(x, 1.0, c_out=2.0)
        return jnp.sum(y**2)

    loss, grads = nnx.value_and_grad(loss_fn)(rms)

    assert jnp.isfinite(loss)
    # Check that gradients exist for scale parameter
    assert hasattr(grads.rms, "scale")
    assert jnp.all(jnp.isfinite(grads.rms.scale[...]))


def test_hrc_rmsnorm_extreme_curvatures():
    """Test HyperboloidHRCRMSNorm with extreme curvature ratios."""
    rms = HyperboloidHRCRMSNorm(dim=5, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))

    # Very small to very large curvature
    x_small = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 0.1)
    y = rms(x_small, 0.1, c_out=10.0)

    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 10.0, atol=1e-4)

    # Very large to very small curvature
    x_large = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 10.0)
    y = rms(x_large, 10.0, c_out=0.1)

    for i in range(32):
        assert hyperboloid.is_in_manifold(y[i], 0.1, atol=1e-4)


def test_hrc_rmsnorm_vs_layernorm():
    """Test that HyperboloidHRCRMSNorm and HyperboloidHRCLayerNorm produce different but valid outputs."""
    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5))
    x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, 1.0)

    rms = HyperboloidHRCRMSNorm(dim=5, rngs=nnx.Rngs(0))
    ln = HyperboloidHRCLayerNorm(dim=5, rngs=nnx.Rngs(0))

    y_rms = rms(x, 1.0, c_out=1.0)
    y_ln = ln(x, 1.0, c_out=1.0)

    # Both should produce valid manifold points
    for i in range(32):
        assert hyperboloid.is_in_manifold(y_rms[i], 1.0, atol=1e-5)
        assert hyperboloid.is_in_manifold(y_ln[i], 1.0, atol=1e-5)

    # But they should produce different outputs (RMS vs Layer normalization)
    assert not jnp.allclose(y_rms, y_ln, atol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hrc_rmsnorm_space_only_matches_full_input(dtype):
    """space_only=True on x[..., 1:] equals the full-input path on x bit for bit, and lands on c_out."""
    manifold = Hyperboloid(dtype=dtype)
    rms = HyperboloidHRCRMSNorm(dim=5, rngs=nnx.Rngs(0), norm_eps=1e-8, param_dtype=dtype)
    # Non-trivial scale so the learned weight enters the comparison.
    assert rms.rms.scale is not None
    rms.rms.scale[...] = jax.random.uniform(jax.random.PRNGKey(1), (4,), dtype=dtype, minval=0.5, maxval=1.5)
    c_in, c_out = 0.5, 2.0

    x = jax.random.normal(jax.random.PRNGKey(42), (32, 5), dtype=dtype)
    x = jax.vmap(manifold.proj, in_axes=(0, None))(x, c_in)

    y_full = rms(x, c_in, c_out=c_out)
    y_space = rms(x[..., 1:], c_in, c_out=c_out, space_only=True)

    assert y_space.shape == x.shape
    assert y_space.dtype == dtype
    assert jnp.array_equal(y_space, y_full)
    atol = 1e-5 if dtype == jnp.float32 else 1e-10
    for i in range(32):
        assert manifold.is_in_manifold(y_space[i], c_out, atol=atol)


# HyperboloidHTCLinear weight-init regression tests (fan-in-aware default; frozen-stack guard)


def _sample_hyperboloid_batch(key, ambient_dim, batch, c):
    """Batch of distinct float32 hyperboloid points via random spatial tangents -> expmap_0.

    Tangents are scaled to unit expected norm so pairwise geodesic distances stay
    O(1) -- well inside the float32-reliable regime -- regardless of ambient_dim.
    """
    spatial_dim = ambient_dim - 1
    scale = 1.0 / spatial_dim**0.5
    tangent_spatial_BI = scale * jax.random.normal(key, (batch, spatial_dim), dtype=jnp.float32)
    tangent_BA = jnp.concatenate([jnp.zeros((batch, 1), dtype=jnp.float32), tangent_spatial_BI], axis=-1)
    return jax.vmap(hyperboloid.expmap_0, in_axes=(0, None))(tangent_BA, c)


def _pairwise_dists(points_BA, c):
    """Upper-triangle pairwise geodesic distances of a batch of hyperboloid points."""
    idx_i, idx_j = jnp.triu_indices(points_BA.shape[0], k=1)
    return jax.vmap(hyperboloid.dist, in_axes=(0, 0, None))(points_BA[idx_i], points_BA[idx_j], c)


def _htc_stack_forward(x_BA, layers, c):
    """Chain HyperboloidHTCLinear(in_dim=A, out_dim=A) layers at fixed curvature."""
    for layer in layers:
        x_BA = layer(x_BA, c, c_out=c)
    return x_BA


@pytest.mark.parametrize("in_features", [17, 65, 257])
def test_htc_default_init_fan_in_bound(in_features):
    """Default kernel std is ~1/sqrt(in_features) (bound sqrt(3/in_features)); 0.02 override intact."""
    layer = HyperboloidHTCLinear(in_dim=in_features, out_dim=in_features, rngs=nnx.Rngs(0))
    std = float(jnp.std(layer.kernel[...]))
    expected = (1.0 / in_features) ** 0.5
    assert abs(std - expected) / expected < 0.2

    # Explicit init_scale restores the previous fixed default (bit-reproducibility path)
    legacy = HyperboloidHTCLinear(in_dim=in_features, out_dim=in_features, rngs=nnx.Rngs(0), init_scale=0.02)
    legacy_std = float(jnp.std(legacy.kernel[...]))
    legacy_expected = 0.02 / 3**0.5
    assert abs(legacy_std - legacy_expected) / legacy_expected < 0.2


@pytest.mark.parametrize("in_features", [17, 65, 257])
def test_htc_default_init_jacobian_gain(in_features):
    """Per-layer input-Jacobian RMS gain ||K||_F / sqrt(in_features) is ~1 at the default init.

    htc applies no nonlinearity to the matmul output (space_out = sqrt(c_in/c_out) * (x @ K + b)),
    so for a random unit input direction v, E||K^T v||^2 = ||K||_F^2 / in_features.
    """
    layer = HyperboloidHTCLinear(in_dim=in_features, out_dim=in_features, rngs=nnx.Rngs(0))
    gain = float(jnp.linalg.norm(layer.kernel[...])) / in_features**0.5
    assert 0.3 < gain < 3.0


@pytest.mark.parametrize("in_features", [17, 65, 257])
@pytest.mark.parametrize("depth", [2, 4])
def test_htc_stack_preserves_variation(in_features, depth):
    """A default-init HTC stack at init must not collapse input variation.

    Regression guard for the frozen-training failure of the old fixed U(-0.02, 0.02)
    default: per-layer gain 0.02/sqrt(3)*sqrt(in_features) (~0.09 at 65) compounded
    over depth >= 2 contracts pairwise distances below the float32 noise floor,
    making the stack a constant map with ~zero gradients from step 0.
    """
    c = 0.5  # mirrors the GCRL setup where the freeze was observed
    rngs = nnx.Rngs(0)
    layers = [HyperboloidHTCLinear(in_dim=in_features, out_dim=in_features, rngs=rngs) for _ in range(depth)]

    x_BA = _sample_hyperboloid_batch(jax.random.PRNGKey(42), in_features, 16, c)
    d_in = _pairwise_dists(x_BA, c)
    y_BA = _htc_stack_forward(x_BA, layers, c)
    d_out = _pairwise_dists(y_BA, c)

    # (a) Output variation retains a nontrivial fraction of input variation
    contraction = float(jnp.mean(d_out) / jnp.mean(d_in))
    assert contraction > 0.1, f"stack contracted pairwise distances by {1 / contraction:.0f}x"

    # (b) Output distances are spread out, not a single quantized value
    rel_std = float(jnp.std(d_out) / (jnp.mean(d_out) + 1e-12))
    assert rel_std > 1e-3


def test_htc_stack_legacy_init_collapses_variation():
    """Witness: the old U(-0.02, 0.02) default fails the variation check at depth 2, fan_in 65.

    Documents the failure the new default fixes (per-layer gain ~0.09 -> ~0.008 over
    two layers) and proves the metric in test_htc_stack_preserves_variation
    discriminates between the two inits.
    """
    c = 0.5
    in_features = 65
    rngs = nnx.Rngs(0)
    layers = [HyperboloidHTCLinear(in_dim=in_features, out_dim=in_features, rngs=rngs, init_scale=0.02) for _ in range(2)]

    x_BA = _sample_hyperboloid_batch(jax.random.PRNGKey(42), in_features, 16, c)
    d_in = _pairwise_dists(x_BA, c)
    y_BA = _htc_stack_forward(x_BA, layers, c)
    d_out = _pairwise_dists(y_BA, c)

    contraction = float(jnp.mean(d_out) / jnp.mean(d_in))
    assert contraction < 0.05, f"legacy init unexpectedly preserved variation ({contraction=})"


def test_htc_wrapper_defaults_inherit_fan_in_init():
    """Attention and positional wrappers pick up HyperboloidHTCLinear's fan-in default via init_scale=None."""
    from hyperbolix.nn.hyperboloid_attention import HyperboloidLinearAttention
    from hyperbolix.nn.hyperboloid_positional import HyperboloidPositionalEncoding

    in_features = 65
    expected = (1.0 / in_features) ** 0.5

    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))
    pe_std = float(jnp.std(pe.htc_linear.kernel[...]))
    assert abs(pe_std - expected) / expected < 0.2

    attn = HyperboloidLinearAttention(in_dim=in_features, out_dim=in_features, rngs=nnx.Rngs(0), num_heads=1)
    q_std = float(jnp.std(attn.query_projections[0].kernel[...]))
    assert abs(q_std - expected) / expected < 0.2


# c_out defaults to c_in ------------------------------------------------------------------------

_C_OUT_DEFAULT_LAYERS = {
    "HyperboloidHTCLinear": lambda: HyperboloidHTCLinear(in_dim=5, out_dim=5, rngs=nnx.Rngs(0)),
    "HyperboloidHRCDropout": lambda: HyperboloidHRCDropout(rate=0.3, rngs=nnx.Rngs(0), deterministic=True),
    "HyperboloidHRCLayerNorm": lambda: HyperboloidHRCLayerNorm(dim=5, rngs=nnx.Rngs(0)),
    "HyperboloidHRCRMSNorm": lambda: HyperboloidHRCRMSNorm(dim=5, rngs=nnx.Rngs(0)),
    "HyperboloidHRCBatchNorm": lambda: HyperboloidHRCBatchNorm(dim=5, rngs=nnx.Rngs(0)),
    "HyperboloidFGGBatchNorm": lambda: HyperboloidFGGBatchNorm(dim=5),
}


@pytest.mark.parametrize("name", list(_C_OUT_DEFAULT_LAYERS))
def test_c_out_defaults_to_c_in(name):
    """Passing only ``c`` keeps the output on the ``c`` sheet; an explicit ``c_out`` still wins.

    Up to 1.5.0 ``c_out`` defaulted to 1.0: a caller who passed only ``c_in=0.1`` got points on
    the ``c = 1`` sheet with no error (sheet residual ~9, far above the float32 tolerance here).
    """
    c = 0.1
    x_BA = _sample_hyperboloid_batch(jax.random.PRNGKey(0), 5, 8, c)  # float32
    layer = _C_OUT_DEFAULT_LAYERS[name]()

    y_BA = layer(x_BA, c)
    assert y_BA.dtype == jnp.float32
    assert bool(jnp.all(jax.vmap(lambda p: hyperboloid.is_in_manifold(p, c, atol=1e-4))(y_BA)))
    assert jnp.array_equal(y_BA, layer(x_BA, c, c_out=c))

    y1_BA = layer(x_BA, c, c_out=1.0)
    assert bool(jnp.all(jax.vmap(lambda p: hyperboloid.is_in_manifold(p, 1.0, atol=1e-4))(y1_BA)))


# ---------------------------------------------------------------------------
# 2.0 signatures: required arguments
# ---------------------------------------------------------------------------

_HTC_HRC_REQUIRED = {
    "HyperboloidHTCLinear": (HyperboloidHTCLinear, {"in_dim": 5, "out_dim": 4, "rngs": nnx.Rngs(0)}),
    "HyperboloidHRCDropout": (HyperboloidHRCDropout, {"rate": 0.1, "rngs": nnx.Rngs(0)}),
    "HyperboloidHRCLayerNorm": (HyperboloidHRCLayerNorm, {"dim": 5, "rngs": nnx.Rngs(0)}),
    "HyperboloidHRCRMSNorm": (HyperboloidHRCRMSNorm, {"dim": 5, "rngs": nnx.Rngs(0)}),
    "HyperboloidHRCBatchNorm": (HyperboloidHRCBatchNorm, {"dim": 5, "rngs": nnx.Rngs(0)}),
    "HyperboloidFGGBatchNorm": (HyperboloidFGGBatchNorm, {"dim": 5}),
}


@pytest.mark.parametrize(
    ("name", "missing"),
    [(name, key) for name, (_, kwargs) in _HTC_HRC_REQUIRED.items() for key in kwargs],
)
def test_htc_hrc_constructor_without_required_argument_raises_type_error(name, missing):
    cls, kwargs = _HTC_HRC_REQUIRED[name]
    with pytest.raises(TypeError, match=missing):
        cls(**{k: v for k, v in kwargs.items() if k != missing})


@pytest.mark.parametrize("name", list(_HTC_HRC_REQUIRED))
def test_htc_hrc_constructors_are_keyword_only_and_calls_need_c(name):
    cls, kwargs = _HTC_HRC_REQUIRED[name]
    with pytest.raises(TypeError):
        cls(*kwargs.values())
    layer = cls(**kwargs)
    with pytest.raises(TypeError, match="'c'"):
        layer(jnp.ones((2, 5)))
