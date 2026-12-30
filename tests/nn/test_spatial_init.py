"""Public layer options for spatial moments and orthogonal hyperplane maps."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.nn import HyperboloidFHCNNLinear, HyperboloidHTCLinear, HyperboloidPLFCLinear, PoincarePPLinear


@pytest.mark.parametrize("htc", [True, False])
@pytest.mark.parametrize("dims", [(4, 7), (8, 3)])
def test_spatial_fan_out(htc, dims):
    """Reuse the fixed-seed fan-out draw. The initially zero time coefficients still have a gradient."""
    n, m = dims
    cls = HyperboloidHTCLinear if htc else HyperboloidFHCNNLinear
    kwargs = {} if htc else {"input_space": "manifold"}
    layer = cls(in_dim=n, out_dim=m, init="spatial_fan_out", rngs=nnx.Rngs(3), **kwargs)
    ref = cls(in_dim=n, out_dim=m, rngs=nnx.Rngs(3), **({"init_scale": (3 / (m - 1)) ** 0.5} if htc else kwargs))

    def rows(kernel):
        return kernel.T if htc else kernel[1:]

    w = rows(layer.kernel[...])
    np.testing.assert_array_equal(w[:, 0], 0)
    np.testing.assert_array_equal(w[:, 1:], rows(ref.kernel[...])[:, 1:])
    x = jnp.eye(1, n, dtype=jnp.float32)
    np.testing.assert_array_equal(layer(x, 1.0), jnp.eye(1, m))
    g = nnx.grad(lambda mod: mod(x, 1.0)[:, 1:].sum())(layer)
    np.testing.assert_array_equal(rows(g.kernel[...])[:, 0], 1)


@pytest.mark.parametrize("ball", [True, False])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.bfloat16])
def test_orthogonal_init(ball, dtype):
    cls = PoincarePPLinear if ball else HyperboloidPLFCLinear
    n = 3 if ball else 4
    layer = cls(in_dim=n, out_dim=n, input_space="manifold", init="orthogonal", param_dtype=dtype, rngs=nnx.Rngs(8))
    assert layer.kernel[...].dtype == dtype
    w = np.asarray(layer.kernel[...], dtype=np.float64) * (2 if ball else 1)
    atol = 0.01 if dtype == jnp.bfloat16 else 1e-6 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(w @ w.T, np.eye(3), atol=atol)
    x = jnp.array([[0.0, 0.0, 0.0], [0.1, -0.2, 0.3], [-0.3, 0.1, 0.2]], dtype=jnp.float64)
    if not ball:
        x = jnp.concatenate([jnp.sqrt(1 + jnp.sum(x**2, axis=1, keepdims=True)), x], axis=1)
    y = jax.jit(lambda a: layer(a, 1.0))(x)
    np.testing.assert_allclose(y[:, -3:], x[:, -3:] @ w.T, rtol=0, atol=atol)
    np.testing.assert_allclose(jnp.linalg.norm(y, axis=1), jnp.linalg.norm(x, axis=1), rtol=0, atol=atol)


@pytest.mark.parametrize("ball", [True, False])
@pytest.mark.parametrize("space", ["manifold", "tangent"])
def test_score_form_forwarded(ball, space):
    """At a large offset the axial point lies on the plane, testing cancellation through the public layer."""
    cls = PoincarePPLinear if ball else HyperboloidPLFCLinear
    n = 1 if ball else 2
    layer = cls(in_dim=n, out_dim=n, input_space=space, score_form="combined", rngs=nnx.Rngs(1))
    r = 6.0
    layer.kernel[...] = jnp.array([[0.5 if ball else 1.0]], dtype=jnp.float32)
    layer.bias[...] = jnp.array([[r / 2 if ball else r]], dtype=jnp.float32)
    if ball:
        point = [np.tanh(r / 2)] if space == "manifold" else [r / 2]
    else:
        point = [np.cosh(r), np.sinh(r)] if space == "manifold" else [0.0, r]
    x = jnp.array([point], dtype=jnp.float32)
    value, grad = jax.jit(jax.value_and_grad(lambda a: layer(a, 1.0)[0, -1]))(x)
    assert abs(float(value)) < 2e-5
    assert jnp.all(jnp.isfinite(grad))


@pytest.mark.parametrize("cls", [HyperboloidPLFCLinear, PoincarePPLinear])
def test_invalid_hyperplane_options(cls):
    kwargs = dict(in_dim=4, input_space="manifold", rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="equal positive"):
        cls(**kwargs, out_dim=3, init="orthogonal")
    with pytest.raises(ValueError, match="init_scale"):
        cls(**kwargs, out_dim=4, init="orthogonal", init_scale=2.0)
    with pytest.raises(ValueError, match="score_form"):
        cls(**kwargs, out_dim=4, score_form="other")


def test_invalid_spatial_options():
    with pytest.raises(ValueError, match="normalize"):
        HyperboloidFHCNNLinear(
            in_dim=3, out_dim=3, init="spatial_fan_out", input_space="manifold", normalize=True, rngs=nnx.Rngs(0)
        )
    with pytest.raises(ValueError, match="init"):
        HyperboloidHTCLinear(in_dim=3, out_dim=3, init="other", rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="spatial output"):
        HyperboloidHTCLinear(in_dim=3, out_dim=1, init="spatial_fan_out", rngs=nnx.Rngs(0))
