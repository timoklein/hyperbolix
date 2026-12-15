# Neural Network Layers API

`hyperbolix.nn` holds more than 40 layer classes for the Poincaré, Hyperboloid and Proper
Velocity models, and the activations and functions that support them. These pages document
signatures and call semantics; which layer to use, initialization scales and composition
patterns are in the [layers guide](../../user-guide/nn-layers.md).

Every layer is a Flax NNX module that takes the curvature `c` at call time and no manifold
object in its constructor. Three layers also take a curvature in the constructor: the legacy
Ganea layers tag their ball-valued bias with it for the Riemannian optimizer, and
`HyperboloidEmbedding` builds its table at it. Every dimension argument equals the array's last
axis: the ambient width `d + 1` on the Hyperboloid, and the width `d` on Poincaré and Proper
Velocity.

## Pages

| Page | Contents |
|---|---|
| [Linear](linear.md) | fully connected layers of all three models, Busemann layers included |
| [Convolutional](convolutional.md) | 2D convolutions of all three models; hyperboloid pooling and flattening |
| [Normalization](normalization.md) | batch, gyro, RMS and HRC norms, HRC dropout, Euclidean input scaling |
| [Attention & Transformer](attention.md) | linear, softmax and full Lorentzian attention; HELM latent attention (`HyperboloidMLA`) |
| [Regression & MLR](regression.md) | point-to-hyperplane and Busemann (point-to-horosphere) classification heads |
| [Activations](activations.md) | hyperboloid HRC activations and Poincaré tangent-space activations |
| [Positional Encoding](positional-encoding.md) | HOPE rotary encoding, Hypformer learnable encoding, Lorentzian residual |
| [Embedding](embedding.md) | HELM hyperboloid token embedding |
| [Mixture of Curvature Experts](moe.md) | HELM-MiCE feed-forward block, balance loss and routing statistics |
| [Vector Quantization](vector-quantization.md) | Poincaré VQ-VAE bottlenecks |
| [Primitives & Helpers](primitives.md) | HTC/HRC components, point assembly, midpoints, residuals, Fréchet variance |

## References

The layers implement methods from the following papers.

| Paper | Layers and functions |
|---|---|
| Ganea et al. (2018), "Hyperbolic Neural Networks" | `PoincareGaneaLinear`, `PoincareGaneaMLR`, Poincaré activations |
| Shimizu et al. (2021), "Hyperbolic Neural Networks++" | `PoincarePPLinear`, `PoincarePPConv2D`, `PoincarePPMLR`; also the basis of `HyperboloidPLFCLinear` and `HyperboloidILNNConv2D` |
| Bdeir et al. (2024), "Fully Hyperbolic Convolutional Neural Networks for Computer Vision" | `HyperboloidFHCNNConv2D`, `HyperboloidFHCNNLinear`, `HyperboloidFHCNNMLR` |
| Chen et al. (2022), "Fully Hyperbolic Neural Networks" | `HyperboloidFHNNLinear`, `HyperboloidFHNNConv2D` |
| He, Yang & Ying (2025), "Lorentzian Residual Neural Networks" (KDD 2025) | `HyperboloidHRCConv2D`, `HyperboloidResidual` |
| Yang et al. (2024), "Hypformer: Exploring Efficient Transformer Fully in Hyperbolic Space" (KDD 2024, arXiv:2407.01290) | HTC and HRC components (`hyperboloid_htc`, `hyperboloid_hrc`, `HyperboloidHTCLinear`), the attention layers, `HyperboloidPositionalEncoding` |
| He et al. (2025), "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts" (arXiv:2505.24722) | `HyperboloidMLA`, `HyperboloidMoE` (`HyperboloidMoEGate`, `HyperboloidSwiGLU`), `HyperboloidEmbedding`, HOPE positional encoding, Lorentzian residual connections |
| Klis et al. (2026), "Fast and Geometrically Grounded Lorentz Neural Networks" | `HyperboloidFGGLinear`, `HyperboloidFGGConv2D`, `HyperboloidFGGMLR`, `HyperboloidFGGBatchNorm` |
| Chen et al. (2026), "Proper Velocity Neural Networks" | `PVLinear`, `PVConv2D`, `PVMLR` |
| Chen, Schölkopf & Sebe (2026), "Hyperbolic Busemann Neural Networks" (CVPR 2026, arXiv:2602.18858) | Busemann MLR heads and fully connected layers (`HyperboloidBusemann*`, `PoincareBusemann*`) |
| Chen et al. (2025), "HVQ-VAE: Variational auto-encoder with hyperbolic vector quantization" (CVIU 2025) | `PoincareVQEmbedding` |
| Goswami et al. (2025), "HyperVQ: MLR-based Vector Quantization in Hyperbolic Space" (TMLR) | `PoincareVQMLR` |
| Bu et al. (2026), "GGBall: Graph Generative Model on Poincaré Ball" | the hyperbolic EMA codebook update and the weighted gyromidpoint (`ema_update`, `poincare_weighted_midpoint`) |
| Shi et al. (2026), "Intrinsic Lorentz Neural Network" (ICLR 2026, arXiv:2602.23981) | `HyperboloidPLFCLinear`, `Hyperboloid.log_radius_concat`, `HyperboloidILNNConv2D` |

The Hyperbolic Layer (HL) of LResNet is the same construction as the Hyperbolic Regularization
Component (HRC) of Hypformer: both apply a Euclidean operation to the spatial coordinates and
rebuild the time coordinate from the Lorentz constraint. `HyperboloidHRCConv2D` is
`hyperboloid_hrc()` with a 2D convolution as the Euclidean operation.

See also the [Manifolds API](../manifolds.md), the [Optimizers API](../optimizers.md) and
[Training workflows](../../user-guide/training-workflows.md).
