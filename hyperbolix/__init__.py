"""Hyperbolic deep learning in JAX and Flax NNX."""

from importlib.metadata import version as _version

from . import decomposition, distributions, manifolds, nn, optim, utils
from .utils.curvature import LearnableCurvature

__version__ = _version("hyperbolix")

__all__ = [
    "LearnableCurvature",
    "decomposition",
    "distributions",
    "manifolds",
    "nn",
    "optim",
    "utils",
]
