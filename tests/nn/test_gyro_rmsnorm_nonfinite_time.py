"""A non-finite time coordinate reaches the output of ``HyperboloidGyroRMSNorm`` (loud divergence).

The layer reads its input through the spatial part only (as ``dist_0`` and ``logmap_0`` do) and rebuilds the
time slot. Up to 2.0 a row whose time coordinate alone had diverged (``inf`` or NaN) therefore came out as a
finite, plausible point. It is NaN now, in every coordinate of that row, and the other rows are unchanged.

Dimension key:
  N: rows     A: ambient coordinates (time + spatial)
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidGyroRMSNorm

C_CURV = 0.8


def _points(dtype, num_rows=4, dim=6):
    rng = np.random.default_rng(0)
    v_NA = np.zeros((num_rows, dim + 1))
    v_NA[:, 1:] = rng.standard_normal((num_rows, dim)) * 0.7
    v_NA[1, 1:] = 0.0  # one row at the origin (below the series seam)
    manifold = Hyperboloid(dtype=dtype)
    return jax.vmap(manifold.expmap_0, in_axes=(0, None))(jnp.asarray(v_NA, dtype), C_CURV)


@pytest.mark.parametrize("use_bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("row", [0, 1], ids=["row0", "origin_row"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_nonfinite_time_coordinate_propagates(dtype, row, bad, use_bias):
    layer = HyperboloidGyroRMSNorm(dim=7, use_bias=use_bias)
    if use_bias:
        layer.bias[...] = jnp.asarray(np.random.default_rng(1).standard_normal(6) * 0.3, jnp.float32)
    x_NA = _points(dtype)
    y_ref_NA = layer(x_NA, C_CURV)
    assert jnp.all(jnp.isfinite(y_ref_NA))

    x_bad_NA = x_NA.at[row, 0].set(bad)
    y_NA = layer(x_bad_NA, C_CURV)
    assert jnp.all(jnp.isnan(y_NA[row])), y_NA[row]
    others = [i for i in range(x_NA.shape[0]) if i != row]
    np.testing.assert_array_equal(np.asarray(y_NA[jnp.asarray(others)]), np.asarray(y_ref_NA[jnp.asarray(others)]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_nonfinite_time_coordinate_propagates_under_jit_and_grad(dtype):
    """The same under ``nnx.jit``, and the gradient of a loss on such a batch is non-finite (a NaN loss is the
    intended signal), while a finite batch keeps a finite gradient."""
    layer = HyperboloidGyroRMSNorm(dim=7)
    x_NA = _points(dtype)

    @nnx.jit
    def loss(model, x):
        return jnp.sum(model(x, C_CURV) ** 2)

    x_bad_NA = x_NA.at[2, 0].set(jnp.inf)
    assert jnp.isnan(loss(layer, x_bad_NA))
    grads_bad = nnx.grad(loss)(layer, x_bad_NA)
    assert not jnp.isfinite(grads_bad.gamma[...])
    grads = nnx.grad(loss)(layer, x_NA)
    assert jnp.isfinite(grads.gamma[...])
