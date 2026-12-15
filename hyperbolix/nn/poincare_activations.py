"""Activations on the Poincaré ball, applied in the tangent space at the origin.

A pointwise nonlinearity ``f`` becomes ``f_P = expmap_0 ∘ f ∘ logmap_0`` at curvature ``c``.

References
----------
van Spengler et al. "Poincaré ResNet." ICCV 2023.
Shimizu et al. "Hyperbolic neural networks++." ICLR 2021, arXiv:2006.08210.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from hyperbolix.manifolds.poincare import Poincare


def _apply_in_tangent_space(
    x: Float[Array, "... dim"],
    activation_fn,
    c: float,
) -> Float[Array, "... dim"]:
    """``expmap_0 ∘ activation_fn ∘ logmap_0`` over any leading axes, in the input's dtype.

    Parameters
    ----------
    x : Array of shape (..., dim)
        Points on the Poincaré ball.
    activation_fn : callable
        Pointwise activation applied in the tangent space.
    c : float
        Curvature (positive).

    Returns
    -------
    y : Array of shape (..., dim)
        Points on the Poincaré ball.
    """
    # The input's dtype decides: manifold methods cast to the manifold's dtype.
    manifold = Poincare(dtype=x.dtype)

    orig_shape = x.shape
    dim = orig_shape[-1]
    x_flat = x.reshape(-1, dim)  # (N, dim)

    t_flat = jax.vmap(manifold.logmap_0, in_axes=(0, None))(x_flat, c)  # (N, dim)

    t_act = activation_fn(t_flat)  # (N, dim)

    y_flat = jax.vmap(manifold.expmap_0, in_axes=(0, None))(t_act, c)  # (N, dim)

    return y_flat.reshape(orig_shape)


def poincare_relu(
    x: Float[Array, "... dim"],
    c: float,
) -> Float[Array, "... dim"]:
    """Poincaré ReLU, ``expmap_0 ∘ ReLU ∘ logmap_0``, the standard nonlinearity of Poincaré networks.

    Parameters
    ----------
    x : Array of shape (..., dim)
        Points on the Poincaré ball, any leading axes; the activation computes in their dtype.
    c : float
        Curvature (positive).

    Returns
    -------
    y : Array of shape (..., dim)
        Points on the Poincaré ball.

    References
    ----------
    van Spengler et al. "Poincaré ResNet." ICCV 2023.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn import poincare_relu
    >>>
    >>> x = jnp.array([0.1, -0.2, 0.15])
    >>> poincare_relu(x, 1.0).shape
    (3,)
    >>> x_batch = jnp.ones((4, 14, 14, 8)) * 0.1  # feature maps
    >>> poincare_relu(x_batch, 1.0).shape
    (4, 14, 14, 8)
    """
    return _apply_in_tangent_space(x, jax.nn.relu, c)


def poincare_leaky_relu(
    x: Float[Array, "... dim"],
    c: float,
    *,
    negative_slope: float = 0.01,
) -> Float[Array, "... dim"]:
    """Poincaré LeakyReLU, ``expmap_0 ∘ LeakyReLU ∘ logmap_0``.

    Parameters
    ----------
    x : Array of shape (..., dim)
        Points on the Poincaré ball, any leading axes; the activation computes in their dtype.
    c : float
        Curvature (positive).
    negative_slope : float, optional
        Slope for negative inputs (default: 0.01).

    Returns
    -------
    y : Array of shape (..., dim)
        Points on the Poincaré ball.
    """

    def f(z):
        return jax.nn.leaky_relu(z, negative_slope)

    return _apply_in_tangent_space(x, f, c)


def poincare_tanh(
    x: Float[Array, "... dim"],
    c: float,
) -> Float[Array, "... dim"]:
    """Poincaré tanh, ``expmap_0 ∘ tanh ∘ logmap_0``.

    Parameters
    ----------
    x : Array of shape (..., dim)
        Points on the Poincaré ball, any leading axes; the activation computes in their dtype.
    c : float
        Curvature (positive).

    Returns
    -------
    y : Array of shape (..., dim)
        Points on the Poincaré ball.
    """
    return _apply_in_tangent_space(x, jnp.tanh, c)
