"""Hyperbolic neural network layers for JAX/Flax NNX."""

from . import hyperboloid_core as _hyperboloid_core
from .busemann_core import busemann_fc_poincare_output
from .busemann_linear import HypLinearHyperboloidBusemann, HypLinearPoincareBusemann
from .busemann_regression import HypRegressionHyperboloidBusemann, HypRegressionPoincareBusemann
from .gyro_normalization import (
    HyperboloidGyroBatchNorm,
    HyperboloidGyroRMSNorm,
    PoincareGyroRMSNorm,
    ProperVelocityGyroBatchNorm,
    ProperVelocityGyroRMSNorm,
)
from .hybrid_regularization import HyperPPFeatureScaling
from .hyperboloid_activations import (
    hyperboloid_gelu,
    hyperboloid_leaky_relu,
    hyperboloid_relu,
    hyperboloid_swish,
    hyperboloid_tanh,
)
from .hyperboloid_attention import (
    HyperboloidFullAttention,
    HyperboloidLinearAttention,
    HyperboloidSoftmaxAttention,
    focus_transform,
)
from .hyperboloid_conv import (
    FGGConv2D,
    HypConv2DHyperboloid,
    HypConv2DHyperboloidFHNN,
    HypConv2DHyperboloidILNN,
    LorentzConv2D,
)
from .hyperboloid_core import (
    build_spacelike_V,
    extract_patches,
    hcat_ambient_dim,
    hyperboloid_avg_pool2d,
    hyperboloid_flatten2d,
    hyperboloid_hrc,
    hyperboloid_htc,
    hyperboloid_midpoint,
    hyperboloid_scale,
    sinh_lift_to_hyperboloid,
    spatial_to_hyperboloid,
)
from .hyperboloid_embedding import LorentzEmbedding, hyperboloid_embedding_init
from .hyperboloid_linear import (
    FGGLinear,
    HyperboloidHTCLinear,
    HypLinearHyperboloidFHCNN,
    HypLinearHyperboloidFHNN,
    HypLinearHyperboloidPLFC,
)
from .hyperboloid_mla import HyperboloidMLA
from .hyperboloid_moe import (
    HyperboloidMoE,
    HyperboloidMoEGate,
    HyperboloidSwiGLU,
    MoERoutingStats,
    RoutingBias,
    moe_sequence_balance_loss,
)
from .hyperboloid_positional import HyperbolicRoPE, HypformerPositionalEncoding, hope, hope_rotate_space
from .hyperboloid_regression import FGGLorentzMLR, HypRegressionHyperboloid
from .hyperboloid_regularization import (
    HyperboloidFGGBatchNorm,
    HyperboloidHRCBatchNorm,
    HyperboloidHRCDropout,
    HyperboloidHRCLayerNorm,
    HyperboloidHRCRMSNorm,
)
from .hyperboloid_residual import LorentzResidual
from .poincare_activations import poincare_leaky_relu, poincare_relu, poincare_tanh
from .poincare_batchnorm import PoincareBatchNorm2D, frechet_variance, poincare_midpoint, poincare_weighted_midpoint
from .poincare_conv import HypConv2DPoincare
from .poincare_linear import HypLinearPoincare, HypLinearPoincarePP
from .poincare_regression import HypRegressionPoincare, HypRegressionPoincarePP
from .poincare_vq import HypVQEmbeddingPoincare, HypVQMLRPoincare, PoincareVQOutput
from .pv_conv import HypConv2DPV
from .pv_linear import HypLinearPV
from .pv_regression import HypRegressionPV

# The submodule `hyperboloid_residual` (the residual layer) has the name of the function
# `hyperboloid_core.hyperboloid_residual`; importing it above rebinds the package attribute to the
# module. The package exports the function.
hyperboloid_residual = _hyperboloid_core.hyperboloid_residual

__all__ = [
    "FGGConv2D",
    "FGGLinear",
    "FGGLorentzMLR",
    "HypConv2DHyperboloid",
    "HypConv2DHyperboloidFHNN",
    "HypConv2DHyperboloidILNN",
    "HypConv2DPV",
    "HypConv2DPoincare",
    "HypLinearHyperboloidBusemann",
    "HypLinearHyperboloidFHCNN",
    "HypLinearHyperboloidFHNN",
    "HypLinearHyperboloidPLFC",
    "HypLinearPV",
    "HypLinearPoincare",
    "HypLinearPoincareBusemann",
    "HypLinearPoincarePP",
    "HypRegressionHyperboloid",
    "HypRegressionHyperboloidBusemann",
    "HypRegressionPV",
    "HypRegressionPoincare",
    "HypRegressionPoincareBusemann",
    "HypRegressionPoincarePP",
    "HypVQEmbeddingPoincare",
    "HypVQMLRPoincare",
    "HyperPPFeatureScaling",
    "HyperbolicRoPE",
    "HyperboloidFGGBatchNorm",
    "HyperboloidFullAttention",
    "HyperboloidGyroBatchNorm",
    "HyperboloidGyroRMSNorm",
    "HyperboloidHRCBatchNorm",
    "HyperboloidHRCDropout",
    "HyperboloidHRCLayerNorm",
    "HyperboloidHRCRMSNorm",
    "HyperboloidHTCLinear",
    "HyperboloidLinearAttention",
    "HyperboloidMLA",
    "HyperboloidMoE",
    "HyperboloidMoEGate",
    "HyperboloidSoftmaxAttention",
    "HyperboloidSwiGLU",
    "HypformerPositionalEncoding",
    "LorentzConv2D",
    "LorentzEmbedding",
    "LorentzResidual",
    "MoERoutingStats",
    "PoincareBatchNorm2D",
    "PoincareGyroRMSNorm",
    "PoincareVQOutput",
    "ProperVelocityGyroBatchNorm",
    "ProperVelocityGyroRMSNorm",
    "RoutingBias",
    "build_spacelike_V",
    "busemann_fc_poincare_output",
    "extract_patches",
    "focus_transform",
    "frechet_variance",
    "hcat_ambient_dim",
    "hope",
    "hope_rotate_space",
    "hyperboloid_avg_pool2d",
    "hyperboloid_embedding_init",
    "hyperboloid_flatten2d",
    "hyperboloid_gelu",
    "hyperboloid_hrc",
    "hyperboloid_htc",
    "hyperboloid_leaky_relu",
    "hyperboloid_midpoint",
    "hyperboloid_relu",
    "hyperboloid_residual",
    "hyperboloid_scale",
    "hyperboloid_swish",
    "hyperboloid_tanh",
    "moe_sequence_balance_loss",
    "poincare_leaky_relu",
    "poincare_midpoint",
    "poincare_relu",
    "poincare_tanh",
    "poincare_weighted_midpoint",
    "sinh_lift_to_hyperboloid",
    "spatial_to_hyperboloid",
]
