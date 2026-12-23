"""JAX utilities for hyperbolix."""

from .curvature import AUTO, Auto, LearnableCurvature
from .helpers import compute_hyperbolic_delta, compute_pairwise_distances, get_delta
from .math_utils import (
    asinh,
    atanh,
    cosh,
    safe_hypot,
    safe_hypot_norm,
    safe_norm,
    safe_normalize,
    safe_sqrt,
    sinh,
    tanh,
)

__all__ = [
    "AUTO",
    "Auto",
    "LearnableCurvature",
    "asinh",
    "atanh",
    "compute_hyperbolic_delta",
    "compute_pairwise_distances",
    "cosh",
    "get_delta",
    "safe_hypot",
    "safe_hypot_norm",
    "safe_norm",
    "safe_normalize",
    "safe_sqrt",
    "sinh",
    "tanh",
]
