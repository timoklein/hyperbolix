"""Shared base class and constraint-tolerance convention for manifold implementations."""

import operator

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from jaxtyping import Array

from .protocol import ScalarCurvature


def default_atol(dtype: DTypeLike) -> float:
    """Default tolerance of the manifold constraint checks, ``sqrt(finfo(dtype).eps)``.

    Every ``is_in_manifold`` and ``is_in_tangent_space`` resolves ``atol=None`` through this
    function with the dtype of the checked array: 3.45e-4 in float32, 1.49e-8 in float64. A
    constraint residual such as ``c‖x‖² - 1`` is a difference of sums of the same size and keeps
    about half the mantissa, which is ``sqrt(eps)``. On the hyperboloid the tolerance serves as both
    ``rtol`` and ``atol``, so a point on the sheet passes at any radius.

    Args:
        dtype: dtype of the array being validated (e.g. ``x.dtype``).

    Returns:
        The tolerance as a Python float, static under ``jit``.
    """
    return float(jnp.finfo(dtype).eps) ** 0.5


def _point_dim(dim: int, minimum: int = 1) -> int:
    """Validate the length of a point passed to ``origin``: a Python integer of at least ``minimum``."""
    dim = operator.index(dim)
    if dim < minimum:
        raise ValueError(f"dim (the length of the returned point) must be at least {minimum}, got {dim}")
    return dim


class ManifoldBase:
    """Base class providing the shared ``__init__``, ``_cast`` and ``_cast_c``.

    A manifold stores no curvature: every operation takes ``c`` at call time.

    Args:
        dtype: Target JAX dtype for computations (default: jnp.float32)
    """

    # The shortest point of the model: 1 for a chart of R^n, 2 on the hyperboloid (time coordinate).
    _MIN_POINT_DIM: int = 1

    def __init__(self, dtype: DTypeLike = jnp.float32) -> None:
        self.dtype = dtype

    def _cast(self, x: Array) -> Array:
        """Cast a floating-point array to the target dtype.

        Accepts JAX arrays and tracers, and NumPy arrays and scalars (converted to JAX
        arrays). Anything else, including integer arrays, passes through unchanged.
        """
        if isinstance(x, jax.Array):
            if jnp.issubdtype(x.dtype, jnp.inexact):
                return x.astype(self.dtype)
            return x
        if isinstance(x, (np.ndarray, np.generic)) and np.issubdtype(x.dtype, np.inexact):
            return jnp.asarray(x, dtype=self.dtype)
        return x

    def _cast_c(self, c: ScalarCurvature) -> Array:
        """Cast the curvature to the target dtype, so it cannot promote the result under x64.

        Accepts Python floats, NumPy scalars, 0-d arrays and tracers; differentiable.
        """
        return jnp.asarray(c, dtype=self.dtype)
