"""Kernel initializations of ``HyperboloidHTCLinear``: ``"fan_in"`` (default) and ``"spatial_fan_out"``."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.nn import HyperboloidHTCLinear


def _points(n, ambient, radius, c, dtype):
    u = np.random.default_rng(0).normal(size=(n, ambient - 1))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    x_s = jnp.asarray(np.sinh(np.sqrt(c) * radius) / np.sqrt(c) * u, dtype=dtype)
    return jnp.concatenate([jnp.sqrt(jnp.sum(x_s**2, axis=-1, keepdims=True) + 1.0 / c), x_s], axis=-1)


def _mean_s(x, c):
    return float(jnp.mean(c * jnp.sum(x[:, 1:] ** 2, axis=-1)))


def test_unknown_init_is_rejected():
    with pytest.raises(ValueError, match="init"):
        HyperboloidHTCLinear(in_dim=5, out_dim=5, rngs=nnx.Rngs(0), init="orthogonal")


def test_default_init_is_unchanged_by_the_new_argument():
    default = HyperboloidHTCLinear(in_dim=9, out_dim=7, rngs=nnx.Rngs(3))
    named = HyperboloidHTCLinear(in_dim=9, out_dim=7, rngs=nnx.Rngs(3), init="fan_in")
    assert jnp.array_equal(default.kernel[...], named.kernel[...])
    bound = (3.0 / 9) ** 0.5
    assert float(jnp.max(jnp.abs(default.kernel[...]))) <= bound
    assert float(jnp.min(jnp.abs(default.kernel[...][0]))) > 0.0  # the time row is drawn like the others


def test_spatial_fan_out_init_zeroes_the_time_row_and_scales_by_fan_out():
    layer = HyperboloidHTCLinear(in_dim=9, out_dim=7, rngs=nnx.Rngs(3), init="spatial_fan_out")
    kernel = np.asarray(layer.kernel[...])
    assert kernel.shape == (9, 6)
    assert np.all(kernel[0] == 0.0)
    bound = (3.0 / 6) ** 0.5
    assert np.max(np.abs(kernel[1:])) <= bound
    assert np.max(np.abs(kernel[1:])) > 0.8 * bound
    scaled = HyperboloidHTCLinear(in_dim=9, out_dim=7, rngs=nnx.Rngs(3), init="spatial_fan_out", init_scale=0.1)
    assert np.all(np.asarray(scaled.kernel[...])[0] == 0.0)
    assert np.max(np.abs(np.asarray(scaled.kernel[...]))) <= 0.1


def test_time_row_is_trainable_under_spatial_fan_out():
    c = 1.0
    layer = HyperboloidHTCLinear(in_dim=9, out_dim=9, rngs=nnx.Rngs(0), init="spatial_fan_out")
    x = _points(8, 9, 1.0, c, jnp.float32)
    grads = nnx.grad(lambda m: jnp.sum(m(x, c)[:, 1:] ** 2))(layer)
    assert float(jnp.max(jnp.abs(grads.kernel[...][0]))) > 0.0


def test_spatial_fan_out_stack_keeps_the_mean_of_s_where_the_default_doubles_it():
    """``E[s(y)] = g·s(x)`` under ``"spatial_fan_out"`` and ``g·(1 + 2·s(x))`` under ``"fan_in"``, ``s = c‖x_s‖²``."""
    dtype, c, ambient, depth = jnp.float64, 1.0, 65, 10
    x0 = _points(2048, ambient, 1.0, c, dtype)
    s0 = _mean_s(x0, c)
    out = {}
    for init in ("fan_in", "spatial_fan_out"):
        x = x0
        for seed in range(depth):
            x = HyperboloidHTCLinear(in_dim=ambient, out_dim=ambient, rngs=nnx.Rngs(seed), init=init, param_dtype=dtype)(x, c)
        out[init] = _mean_s(x, c)
    assert 0.5 * s0 < out["spatial_fan_out"] < 2.0 * s0, out
    g = 64 / 65
    predicted = s0
    for _ in range(depth):
        predicted = g * (1.0 + 2.0 * predicted)
    assert 0.5 * predicted < out["fan_in"] < 2.0 * predicted, (out, predicted)
    assert out["fan_in"] > 200 * out["spatial_fan_out"]
