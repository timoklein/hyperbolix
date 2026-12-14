"""Hyper++ feature scaling for hybrid Euclidean-hyperbolic networks.

References
----------
van Spengler et al. "Poincare ResNet" (2023), Section 3.2.
"""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from ._helpers import _cast_params_to_input_dtype

"""
Dimension key:
  B: batch size
  D: embedding dimension
"""


class HyperPPFeatureScaling(nnx.Module):
    """Hyper++ feature scaling: bound Euclidean features before ``expmap_0``.

    Applied after the last Euclidean layer and before ``expmap_0`` onto the Poincaré ball or the
    hyperboloid. The layer computes in Euclidean space in four steps:

        x <- x / sqrt(mean(x^2) + eps)                          (parameter-free RMSNorm)
        x <- activation(x)                                      (Lipschitz, default tanh)
        x <- x / sqrt(d)
        x <- rho_max * sigmoid(xi_theta(x)) * x,  rho_max = atanh(alpha) / sqrt(c)   (if alpha is set)

    With an activation bounded by 1, such as tanh, ``rho_max`` bounds the norm of the output, and
    with it the Poincaré norm and the hyperboloid time coordinate after ``expmap_0``.

    Parameters
    ----------
    dim : int
        Feature dimension ``d``.
    rngs : nnx.Rngs
        Random number generators for the sub-layers.
    alpha : float or None, optional
        Value in (0, 1) that enables the learned rescaling; None (the default) disables it and the
        layer has no parameters.
    activation : Callable or None, optional
        Lipschitz activation (default: jax.nn.tanh); None skips it.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32), cast to the compute dtype.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.nn import HyperPPFeatureScaling
    >>>
    >>> x = jnp.ones((4, 64))
    >>> layer = HyperPPFeatureScaling(dim=64, rngs=nnx.Rngs(0))  # parameter-free
    >>> y = layer(x, 1.0)
    >>> layer = HyperPPFeatureScaling(dim=64, alpha=0.9, rngs=nnx.Rngs(0))  # learned rescaling
    >>> y = layer(x, 0.1)
    """

    def __init__(
        self,
        *,
        dim: int,
        rngs: nnx.Rngs,
        alpha: float | None = None,
        activation: Callable | None = jax.nn.tanh,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if alpha is not None:
            if not (0.0 < alpha < 1.0):
                msg = f"alpha must be in (0, 1), got {alpha}"
                raise ValueError(msg)
            self._atanh_alpha = math.atanh(alpha)
            # Layer weight GEMM at JAX's default precision (TF32 on Ampere/Hopper). Its parameters are cast
            # to the input's dtype, so float32 parameters keep a bfloat16 forward in bfloat16.
            self.xi_theta = nnx.Linear(dim, 1, param_dtype=param_dtype, promote_dtype=_cast_params_to_input_dtype, rngs=rngs)
        else:
            self._atanh_alpha = None
            self.xi_theta = None

        self.rms_norm = nnx.RMSNorm(
            dim, use_scale=False, param_dtype=param_dtype, promote_dtype=_cast_params_to_input_dtype, rngs=rngs
        )
        self._inv_sqrt_dim = 1.0 / math.sqrt(dim)
        self.activation = activation
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "B D"],
        c: float,
    ) -> Float[Array, "B D"]:
        """Scale Euclidean features.

        Parameters
        ----------
        x : Array of shape (B, D)
            Euclidean features from the last Euclidean layer.
        c : float
            Curvature of the manifold the features are mapped to next (positive).

        Returns
        -------
        Array of shape (B, D)
            Scaled features, ready for ``expmap_0``.
        """
        x_BD = x if self.dtype is None else jnp.asarray(x, dtype=self.dtype)

        x_BD = self.rms_norm(x_BD)

        if self.activation is not None:
            x_BD = self.activation(x_BD)

        x_BD = x_BD * self._inv_sqrt_dim

        if self._atanh_alpha is not None:
            assert self.xi_theta is not None
            rho_max = self._atanh_alpha / jnp.sqrt(jnp.asarray(c, dtype=x_BD.dtype))  # scalar
            scale_B1 = rho_max * jax.nn.sigmoid(self.xi_theta(x_BD))  # (B, 1)
            x_BD = scale_B1 * x_BD

        return x_BD
