"""Riemannian SGD and Adam for manifold-valued parameters, as optax transformations.

Both work with ``nnx.Optimizer``. They update parameters tagged with ``ManifoldParam`` along the
manifold and give every other parameter the Euclidean update. Most layers keep all weights
Euclidean and train with plain ``optax.adam``.

References
----------
Bécigneul, Gary, and Octavian-Eugen Ganea. "Riemannian adaptive optimization methods."
ICLR 2019, arXiv:1810.00760.
"""

from ._riemannian_adam import RAdamState, riemannian_adam
from ._riemannian_sgd import RSGDState, riemannian_sgd
from .manifold_metadata import (
    ManifoldParam,
    get_manifold_info,
    has_manifold_params,
    mark_manifold_param,
)

__all__ = [
    "ManifoldParam",
    "RAdamState",
    "RSGDState",
    "get_manifold_info",
    "has_manifold_params",
    # Metadata utilities
    "mark_manifold_param",
    "riemannian_adam",
    # Optimizers
    "riemannian_sgd",
]
