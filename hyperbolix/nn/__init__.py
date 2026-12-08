"""Hyperbolic neural network layers for JAX/Flax NNX."""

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
    HyperboloidFGGConv2D,
    HyperboloidFHCNNConv2D,
    HyperboloidFHNNConv2D,
    HyperboloidHRCConv2D,
    HyperboloidILNNConv2D,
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
    hyperboloid_residual,
    hyperboloid_scale,
    sinh_lift_to_hyperboloid,
    spatial_to_hyperboloid,
)
from .hyperboloid_embedding import HyperboloidEmbedding, hyperboloid_embedding_init
from .hyperboloid_linear import (
    HyperboloidFGGLinear,
    HyperboloidFHCNNLinear,
    HyperboloidFHNNLinear,
    HyperboloidHTCLinear,
    HyperboloidPLFCLinear,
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
from .hyperboloid_positional import HyperboloidPositionalEncoding, HyperboloidRoPE, hope, hope_rotate_space
from .hyperboloid_regression import HyperboloidFGGMLR, HyperboloidFHCNNMLR
from .hyperboloid_regularization import (
    HyperboloidFGGBatchNorm,
    HyperboloidHRCBatchNorm,
    HyperboloidHRCDropout,
    HyperboloidHRCLayerNorm,
    HyperboloidHRCRMSNorm,
)
from .hyperboloid_residual_layer import HyperboloidResidual
from .poincare_activations import poincare_leaky_relu, poincare_relu, poincare_tanh
from .poincare_batchnorm import PoincareBatchNorm2D, frechet_variance, poincare_midpoint, poincare_weighted_midpoint
from .poincare_conv import HypConv2DPoincare
from .poincare_linear import HypLinearPoincare, HypLinearPoincarePP
from .poincare_regression import HypRegressionPoincare, HypRegressionPoincarePP
from .poincare_vq import HypVQEmbeddingPoincare, HypVQMLRPoincare, PoincareVQOutput
from .pv_conv import HypConv2DPV
from .pv_linear import HypLinearPV
from .pv_regression import HypRegressionPV

__all__ = [
    "HypConv2DPV",
    "HypConv2DPoincare",
    "HypLinearHyperboloidBusemann",
    "HypLinearPV",
    "HypLinearPoincare",
    "HypLinearPoincareBusemann",
    "HypLinearPoincarePP",
    "HypRegressionHyperboloidBusemann",
    "HypRegressionPV",
    "HypRegressionPoincare",
    "HypRegressionPoincareBusemann",
    "HypRegressionPoincarePP",
    "HypVQEmbeddingPoincare",
    "HypVQMLRPoincare",
    "HyperPPFeatureScaling",
    "HyperboloidEmbedding",
    "HyperboloidFGGBatchNorm",
    "HyperboloidFGGConv2D",
    "HyperboloidFGGLinear",
    "HyperboloidFGGMLR",
    "HyperboloidFHCNNConv2D",
    "HyperboloidFHCNNLinear",
    "HyperboloidFHCNNMLR",
    "HyperboloidFHNNConv2D",
    "HyperboloidFHNNLinear",
    "HyperboloidFullAttention",
    "HyperboloidGyroBatchNorm",
    "HyperboloidGyroRMSNorm",
    "HyperboloidHRCBatchNorm",
    "HyperboloidHRCConv2D",
    "HyperboloidHRCDropout",
    "HyperboloidHRCLayerNorm",
    "HyperboloidHRCRMSNorm",
    "HyperboloidHTCLinear",
    "HyperboloidILNNConv2D",
    "HyperboloidLinearAttention",
    "HyperboloidMLA",
    "HyperboloidMoE",
    "HyperboloidMoEGate",
    "HyperboloidPLFCLinear",
    "HyperboloidPositionalEncoding",
    "HyperboloidResidual",
    "HyperboloidRoPE",
    "HyperboloidSoftmaxAttention",
    "HyperboloidSwiGLU",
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
