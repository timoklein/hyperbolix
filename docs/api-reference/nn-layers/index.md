# Neural Network Layers API

`hyperbolix.nn` holds more than 40 hyperbolic layer classes for the Poincaré, Hyperboloid and
Proper Velocity models, and the activations and primitive functions that support them. Every
layer is a Flax NNX module. It takes the curvature `c` at call time and no manifold object in
its constructor. Three layers also take a curvature in the constructor: the legacy Ganea layers
tag their ball-valued bias with it for the Riemannian optimizer, and `HyperboloidEmbedding`
builds its table at it. Every dimension argument equals the array's last axis: the ambient width
`d + 1` on the Hyperboloid, and the intrinsic width `d` on Poincaré and Proper Velocity.

!!! tip "Looking for which layer to use?"
    This API reference documents signatures and call semantics. Layer selection, channel
    conventions, initialization scales and composition patterns are in the
    [NN Layers guide](../../user-guide/nn-layers.md).

## Pages

| Page | Contents |
|---|---|
| [Linear](linear.md) | Poincaré, Hyperboloid, and PV fully-connected layers, including `HyperboloidHTCLinear`, `HyperboloidFGGLinear`, and Busemann FC |
| [Convolutional](convolutional.md) | HCat, intrinsic-Lorentz (ILNN), FGG, HRC, Poincaré, and PV 2D convolutions + the conv → FC bridges `hyperboloid_avg_pool2d` / `hyperboloid_flatten2d` |
| [Normalization](normalization.md) | Poincaré BatchNorm, gyro batch/RMS norm (Hyperboloid, PV & Poincaré), HRC norms + dropout, FGG mean-only BN, Euclidean input scaling |
| [Attention & Transformer](attention.md) | Linear O(N), softmax O(N²), and full Lorentzian O(N²) attention with causal masking; HELM latent attention (`HyperboloidMLA`) |
| [Regression & MLR](regression.md) | Point-to-hyperplane and Busemann (point-to-horosphere) classification heads |
| [Activations](activations.md) | Hyperboloid HRC activations (`hyperboloid_*`, with optional curvature change `c_out`) and Poincaré tangent-space activations (`poincare_*`) |
| [Positional Encoding](positional-encoding.md) | HOPE rotary PE (`hope`, `hope_rotate_space`, `HyperboloidRoPE`), Hypformer learnable PE (`HyperboloidPositionalEncoding`), Lorentzian residual (`HyperboloidResidual`) |
| [Embedding](embedding.md) | HELM hyperboloid token embedding (`HyperboloidEmbedding`, `hyperboloid_embedding_init`) |
| [Mixture of Curvature Experts](moe.md) | HELM-MiCE feed-forward block: `HyperboloidMoE`, `HyperboloidMoEGate`, `HyperboloidSwiGLU`, sequence balance loss and routing statistics |
| [Vector Quantization](vector-quantization.md) | Poincaré VQ-VAE bottlenecks (`PoincareVQEmbedding`, `PoincareVQMLR`) |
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
Component (HRC) of Hypformer. Both apply a Euclidean operation to the spatial coordinates and
rebuild the time coordinate from the Lorentz constraint. `HyperboloidHRCConv2D` is
`hyperboloid_hrc()` with a 2D convolution as the Euclidean operation.

## See also

- [NN Layers guide](../../user-guide/nn-layers.md) — choosing layers, composition patterns, pitfalls
- [Manifolds API](../manifolds.md) — underlying geometric operations
- [Optimizers API](../optimizers.md) — training with Riemannian optimization
- [Training Workflows](../../user-guide/training-workflows.md) — complete training examples
