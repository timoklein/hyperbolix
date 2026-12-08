"""Shared base class and constraint-tolerance convention for manifold implementations."""

import operator

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from jaxtyping import Array

from .protocol import ScalarCurvature


def default_atol(dtype: DTypeLike) -> float:
    """Default absolute tolerance for a manifold constraint check, ``sqrt(finfo(dtype).eps)``.

    **This is the library-wide convention.** Every ``is_in_manifold`` / ``is_in_tangent_space``
    takes ``atol: float | None = None`` and resolves ``None`` through this function, using the
    dtype of the array being checked. Passing an explicit ``atol`` always wins — no manifold
    floors, clamps, or ignores it.

    ==========  =============  ===========
    dtype       ``eps``        ``atol``
    ==========  =============  ===========
    float32     1.19e-7        3.45e-4
    float64     2.22e-16       1.49e-8
    ==========  =============  ===========

    ``sqrt(eps)`` is the standard slack for a quantity accumulated by a dot product: a
    constraint residual such as ``c‖x‖² - 1`` on the ball is a difference of same-magnitude
    sums, so it carries roughly half the mantissa. Half the mantissa is exactly ``sqrt(eps)``.

    On the hyperboloid the check compares the stored ``x₀`` with ``√(1/c + ‖x_s‖²)`` and uses
    the tolerance as both ``rtol`` and ``atol``, so on-sheet points pass the default at any
    radius.

    Args:
        dtype: dtype of the array being validated (e.g. ``x.dtype``).

    Returns:
        Absolute tolerance as a Python float (static, so it is safe under ``jit``).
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

    # The shortest point the model has: 1 for a chart of R^n (the 1-dimensional model is a line),
    # 2 on the hyperboloid, whose point carries the time coordinate in addition to the spatial ones.
    _MIN_POINT_DIM: int = 1

    def __init__(self, dtype: jnp.dtype = jnp.float32) -> None:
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
