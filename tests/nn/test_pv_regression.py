"""Tests for PVMLR (Proper Velocity MLR layer, Chen et al. 2026).

The shared forward / on-manifold / JIT / gradient / tangent-input contract for
every layer in the library lives in ``test_layer_contract.py``; only
PVMLR-specific tests stay here.
"""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from hyperbolix.manifolds import ProperVelocity
from hyperbolix.nn import PVMLR


def _manifold(dtype: jnp.dtype) -> ProperVelocity:
    return ProperVelocity(dtype=dtype)


def _manifold_points(dtype: jnp.dtype, shape: tuple[int, ...], seed: int = 0) -> jnp.ndarray:
    """Gaussian samples: valid PV points without any projection (PV is unconstrained)."""
    return jax.random.normal(jax.random.PRNGKey(seed), shape, dtype=dtype) * 0.3


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pv_regression_gradient(dtype):
    batch_size, in_dim, out_dim = 4, 5, 3
    x = _manifold_points(dtype, (batch_size, in_dim))

    rngs = nnx.Rngs(42)
    layer = PVMLR(in_dim=in_dim, out_dim=out_dim, rngs=rngs, input_space="manifold", dtype=_manifold(dtype).dtype)

    def loss_fn(model):
        y = model(x, 1.0)
        return jnp.sum(y**2)

    loss, grads = nnx.value_and_grad(loss_fn)(layer)

    assert jnp.isfinite(loss)
    assert jnp.isfinite(grads.kernel[...]).all()
    assert jnp.isfinite(grads.bias[...]).all()
    # Non-trivial kernel gradient: at init, bias≈0 and kernel≈0 (std=1e-2), so gradients
    # should be small but nonzero. We require at least one element to be nonzero.
    assert jnp.any(jnp.abs(grads.kernel[...]) > 0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pv_regression_tangent_matches_manual_lift(dtype):
    """input_space='tangent' must equal manual expmap_0 + input_space='manifold'."""
    batch_size, in_dim, out_dim = 6, 5, 4
    v = _manifold_points(dtype, (batch_size, in_dim))
    manifold = _manifold(dtype)

    manifold_layer = PVMLR(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(7), input_space="manifold", dtype=manifold.dtype)
    tangent_layer = PVMLR(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(7), input_space="tangent", dtype=manifold.dtype)

    x = jax.vmap(manifold.expmap_0, in_axes=(0, None))(v, 1.0)
    y_manual = manifold_layer(x, 1.0)
    y_tangent = tangent_layer(v, 1.0)

    atol = 1e-5 if dtype == jnp.float32 else 1e-10
    assert jnp.allclose(y_manual, y_tangent, atol=atol)


def test_pv_regression_different_curvatures():
    """Curvature reaches the forward: the three outputs are pairwise different."""
    dtype = jnp.float64
    batch_size, in_dim, out_dim = 4, 5, 3
    x = _manifold_points(dtype, (batch_size, in_dim))

    layer = PVMLR(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(42),
        param_dtype=dtype,
        input_space="manifold",
        dtype=_manifold(dtype).dtype,
    )
    outputs = [layer(x, c) for c in (0.1, 1.0, 2.0)]

    assert all(jnp.isfinite(y).all() and y.shape == (batch_size, out_dim) for y in outputs)
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            assert not jnp.allclose(outputs[i], outputs[j], atol=1e-8)


def test_pv_regression_rejects_bad_input_space():
    with pytest.raises(ValueError, match="input_space"):
        PVMLR(in_dim=3, out_dim=2, rngs=nnx.Rngs(0), input_space="nope", dtype=_manifold(jnp.float32).dtype)


def test_pv_regression_requires_its_arguments():
    """Each required constructor argument has no default, the constructor takes no positional
    argument and no manifold, and a call without ``c`` raises ``TypeError``."""
    required = {"in_dim": 3, "out_dim": 2, "input_space": "manifold", "rngs": nnx.Rngs(0)}
    for name in required:
        with pytest.raises(TypeError):
            PVMLR(**{k: v for k, v in required.items() if k != name})
    with pytest.raises(TypeError):
        PVMLR(*required.values())
    with pytest.raises(TypeError):
        PVMLR(_manifold(jnp.float32), **required)
    layer = PVMLR(**required)
    with pytest.raises(TypeError):
        layer(_manifold_points(jnp.float32, (4, 3)))
