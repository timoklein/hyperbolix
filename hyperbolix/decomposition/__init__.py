"""Hyperbolic dimensionality reduction: HoroPCA, CO-SNE and the Fréchet mean.

HoroPCA (Chami et al. 2021) is hyperbolic PCA by horospherical projections; CO-SNE (Guo et al.
2022) is a hyperbolic t-SNE that also preserves each point's distance to the origin;
``frechet_mean`` centers data for HoroPCA.
"""

from .cosne import (
    CoSNE,
    conditional_probabilities,
    fit_cosne,
    joint_probabilities,
    kl_divergence_loss,
    low_dim_probabilities,
    magnitude_loss,
)
from .frechet import frechet_mean
from .horopca import (
    HoroPCA,
    fit_horopca,
    horo_projection,
    horopca_loss,
    lift_ideals,
    orthonormalize_rows,
    transform_horopca,
)

__all__ = [
    "CoSNE",
    "HoroPCA",
    "conditional_probabilities",
    "fit_cosne",
    "fit_horopca",
    "frechet_mean",
    "horo_projection",
    "horopca_loss",
    "joint_probabilities",
    "kl_divergence_loss",
    "lift_ideals",
    "low_dim_probabilities",
    "magnitude_loss",
    "orthonormalize_rows",
    "transform_horopca",
]
