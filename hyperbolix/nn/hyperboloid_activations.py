"""Hyperboloid activation functions for JAX.

This module implements activation functions for the Hyperboloid manifold that apply
activations directly to space components and reconstruct the time component using
the manifold constraint. This approach avoids frequent logarithmic and exponential
maps, providing better numerical stability than the tangent space approach.

Every activation is one call of :func:`~hyperbolix.nn.hyperboloid_core.hyperboloid_hrc`
(the Hyperbolic Regularization Component) with the curvature ``c`` of the input and an
optional output curvature ``c_out`` (default: ``c``, curvature-preserving).

For HRC NNX modules (dropout, normalization), see the hyperboloid_regularization module.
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
    """Apply ReLU to the space components of hyperboloid point(s).

    Equivalent to ``hyperboloid_hrc(x, jax.nn.relu, c, c_out=c_out, eps=eps)``. With
    ``c_out = c`` (the default) the formula is::

        y = [sqrt(||ReLU(x_s)||^2 + 1/c), ReLU(x_s)]

    where ``x_s = x[..., 1:]`` are the spatial components. With a different ``c_out`` the
    spatial part is scaled by ``sqrt(c/c_out)`` before the time coordinate is rebuilt on the
    ``c_out`` sheet.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Input point(s) on the hyperboloid with curvature ``c``, time coordinate first. Any
        leading axes are batch axes.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Numerical stability floor of the time reconstruction (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Output point(s) on the hyperboloid with curvature ``c_out``.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic
    convolutional neural networks for computer vision." arXiv preprint
    arXiv:2303.15919 (2023).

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
    """Apply LeakyReLU to the space components of hyperboloid point(s).

    Equivalent to ``hyperboloid_hrc(x, lambda z: jax.nn.leaky_relu(z, negative_slope), c,
    c_out=c_out, eps=eps)``; see :func:`hyperboloid_relu` for the formula.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Input point(s) on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    negative_slope : float, optional
        Slope for negative inputs (default: 0.01).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Numerical stability floor of the time reconstruction (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Output point(s) on the hyperboloid with curvature ``c_out``.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic
    convolutional neural networks for computer vision." arXiv preprint
    arXiv:2303.15919 (2023).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn import hyperboloid_leaky_relu
    >>>
    >>> x = jnp.array([1.05, 0.1, -0.2, 0.15])
    >>> hyperboloid_leaky_relu(x, 1.0, negative_slope=0.1).shape
    (4,)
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
    """Apply tanh to the space components of hyperboloid point(s).

    Equivalent to ``hyperboloid_hrc(x, jnp.tanh, c, c_out=c_out, eps=eps)``; see
    :func:`hyperboloid_relu` for the formula. The spatial components of the output are
    bounded by ``sqrt(c/c_out)`` in absolute value.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Input point(s) on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Numerical stability floor of the time reconstruction (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Output point(s) on the hyperboloid with curvature ``c_out``.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic
    convolutional neural networks for computer vision." arXiv preprint
    arXiv:2303.15919 (2023).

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
    """Apply Swish/SiLU (``z * sigmoid(z)``) to the space components of hyperboloid point(s).

    Equivalent to ``hyperboloid_hrc(x, jax.nn.swish, c, c_out=c_out, eps=eps)``; see
    :func:`hyperboloid_relu` for the formula.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Input point(s) on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Numerical stability floor of the time reconstruction (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Output point(s) on the hyperboloid with curvature ``c_out``.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic
    convolutional neural networks for computer vision." arXiv preprint
    arXiv:2303.15919 (2023).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn import hyperboloid_swish
    >>>
    >>> hyperboloid_swish(jnp.ones((8, 5)), 1.0).shape
    (8, 5)
    """
    return hyperboloid_hrc(x, jax.nn.swish, c, c_out=c_out, eps=eps)


def hyperboloid_gelu(
    x: Float[Array, "... dim_plus_1"],
    c: float,
    *,
    c_out: float | None = None,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Apply GELU to the space components of hyperboloid point(s).

    Equivalent to ``hyperboloid_hrc(x, jax.nn.gelu, c, c_out=c_out, eps=eps)``; see
    :func:`hyperboloid_relu` for the formula.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Input point(s) on the hyperboloid with curvature ``c``, time coordinate first.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    eps : float, optional
        Numerical stability floor of the time reconstruction (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., dim+1)
        Output point(s) on the hyperboloid with curvature ``c_out``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn import hyperboloid_gelu
    >>>
    >>> hyperboloid_gelu(jnp.ones((4, 16, 16, 10)), 1.0).shape
    (4, 16, 16, 10)
    """
    return hyperboloid_hrc(x, jax.nn.gelu, c, c_out=c_out, eps=eps)
