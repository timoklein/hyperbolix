"""Activations on the hyperboloid.

Each activation is one ``hyperboloid_hrc`` call: it applies the function to the spatial
components and rebuilds the time coordinate from the hyperboloid constraint, with no log or exp
map. For the HRC modules (dropout, normalization), see ``hyperboloid_regularization``.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from .hyperboloid_core import hyperboloid_hrc


def hyperboloid_relu(
    x: Float[Array, "... dim_plus_1"],
    c: float,
    *,
    c_out: float | None = None,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Apply ReLU to the spatial components of hyperboloid points.

    Equals ``hyperboloid_hrc(x, jax.nn.relu, c, c_out=c_out, eps=eps)``. At ``c_out = c``,

        y = [sqrt(||ReLU(x_s)||^2 + 1/c), ReLU(x_s)],

    with ``x_s = x[..., 1:]``. A different ``c_out`` scales the spatial part by ``sqrt(c / c_out)``
    before the time coordinate is rebuilt on the ``c_out`` sheet.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c_out``.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic convolutional neural
    networks for computer vision." ICLR 2024, arXiv:2303.15919.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn import hyperboloid_relu
    >>>
    >>> x = jnp.array([1.05, 0.1, -0.2, 0.15])
    >>> hyperboloid_relu(x, 1.0).shape
    (4,)
    >>> x_feature = jnp.ones((4, 16, 16, 10))  # 4 images, 16x16 pixels, 10 ambient dims
    >>> hyperboloid_relu(x_feature, 1.0, c_out=0.5).shape
    (4, 16, 16, 10)
    """
    return hyperboloid_hrc(x, jax.nn.relu, c, c_out=c_out, eps=eps)


def hyperboloid_leaky_relu(
    x: Float[Array, "... dim_plus_1"],
    c: float,
    *,
    negative_slope: float = 0.01,
    c_out: float | None = None,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Apply LeakyReLU to the spatial components of hyperboloid points (see ``hyperboloid_relu``).

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    negative_slope : float, optional
        Slope for negative inputs (default: 0.01).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c_out``.
    """

    def f_r(z):
        return jax.nn.leaky_relu(z, negative_slope)

    return hyperboloid_hrc(x, f_r, c, c_out=c_out, eps=eps)


def hyperboloid_tanh(
    x: Float[Array, "... dim_plus_1"],
    c: float,
    *,
    c_out: float | None = None,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Apply tanh to the spatial components of hyperboloid points (see ``hyperboloid_relu``).

    The output's spatial components are bounded by ``sqrt(c / c_out)`` in absolute value.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c_out``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn import hyperboloid_tanh
    >>>
    >>> y_batch = hyperboloid_tanh(jnp.ones((8, 5)), 1.0)
    >>> bool(jnp.all(jnp.abs(y_batch[..., 1:]) <= 1.0))
    True
    """
    return hyperboloid_hrc(x, jnp.tanh, c, c_out=c_out, eps=eps)


def hyperboloid_swish(
    x: Float[Array, "... dim_plus_1"],
    c: float,
    *,
    c_out: float | None = None,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Apply Swish/SiLU (``z * sigmoid(z)``) to the spatial components of hyperboloid points (see ``hyperboloid_relu``).

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c_out``.
    """
    return hyperboloid_hrc(x, jax.nn.swish, c, c_out=c_out, eps=eps)


def hyperboloid_gelu(
    x: Float[Array, "... dim_plus_1"],
    c: float,
    *,
    c_out: float | None = None,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Apply GELU to the spatial components of hyperboloid points (see ``hyperboloid_relu``).

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c_out``.
    """
    return hyperboloid_hrc(x, jax.nn.gelu, c, c_out=c_out, eps=eps)
