# Neural network layers

This page helps you choose a layer, cross between Euclidean and hyperbolic representations,
initialize layers and compose them into networks. The
[NN Layers API reference](../api-reference/nn-layers/index.md) lists every constructor and call
signature.

The code examples on this page assume these imports:

```python
import jax
import jax.numpy as jnp
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.manifolds import Hyperboloid, Poincare
from hyperbolix.nn import (
    HyperboloidFGGLinear,
    HyperboloidFHCNNMLR,
    HyperboloidHRCLayerNorm,
    HyperboloidHTCLinear,
    HyperboloidSoftmaxAttention,
    HyperPPFeatureScaling,
    PoincarePPMLR,
    hyperboloid_residual,
)

rngs = nnx.Rngs(0)
```

## Choosing a layer

Choose in three steps: pick the manifold, decide whether the network is fully hyperbolic or
hybrid, and pick a layer family on that manifold.

### Linear / fully connected

| Layer | Manifold | When to pick |
|---|---|---|
| `HyperboloidHTCLinear` | Hyperboloid | Default for hyperboloid fully connected layers; simple, robust, and supports cross-curvature maps (`c_out != c`, defaulting to `c`). `return_space=True` returns only the spatial part without computing the time coordinate. |
| `HyperboloidFGGLinear` | Hyperboloid | Single spacelike matrix product `x @ V` with an optional Euclidean activation (Klis et al. 2026); more sensitive to initialization than `HyperboloidHTCLinear`. Defaults to norm-preserving `init="fan_out"` (`init_bias=0.0`); pass `init="eye", init_bias=0.5` for the reference BatchNorm-regime init. |
| `HyperboloidPLFCLinear` | Hyperboloid | Point-to-hyperplane Lorentz FC (Shi et al. 2026), the hyperboloid analog of HNN++; optional intrinsic gyro-bias via `use_gyro_bias=True`. |
| `PoincarePPLinear` | Poincaré | Default for Poincaré FC — Euclidean weights that work with `optax.adam`, and closed-form tangent scoring with `input_space="tangent"`. |
| `PoincareGaneaLinear` | Poincaré | Legacy Ganea et al. (2018) layer with a manifold-valued bias requiring `riemannian_adam`; prefer `PoincarePPLinear`. |
| `PVLinear` | Proper Velocity | Proper-velocity networks on unconstrained $\mathbb{R}^n$ with Euclidean weights and He init. |
| `PoincareBusemannLinear` / `HyperboloidBusemannLinear` | Poincaré / Hyperboloid | Busemann FC (Chen, Schölkopf & Sebe 2026) using point-to-horosphere scores; both support `input_space="tangent"` to score tangent vectors directly. |
| `HyperboloidFHNNLinear` / `HyperboloidFHCNNLinear` | Hyperboloid | Reproducing Chen et al. (2022) or Bdeir et al. (2024). |

### Convolutional

| Layer | Manifold | When to pick |
|---|---|---|
| `HyperboloidFHCNNConv2D` | Hyperboloid | Default for hyperboloid convolutions — HCat formulation (Bdeir et al. 2024) with a fan-in init that keeps the spatial spread. |
| `HyperboloidILNNConv2D` | Hyperboloid | Intrinsic Lorentz convolution (Shi et al. 2026) — log-radius-preserving concatenation (LogCat) plus PLFC channel mixing and optional gyro-bias. |
| `HyperboloidFHNNConv2D` | Hyperboloid | HCat convolution following the FHNN formulation (Chen et al. 2022). |
| `HyperboloidFGGConv2D` | Hyperboloid | HCat expressiveness with the FGG spacelike product; shares `HyperboloidFGGLinear`'s initialization options and sensitivity. |
| `PoincarePPConv2D` | Poincaré | Standard HNN++ Poincaré 2D convolution (van Spengler et al. 2023); requires `input_space` and always returns tangent vectors. |
| `PVConv2D` | Proper Velocity | Proper-velocity 2D convolution with direct patch concatenation and no $\beta$-scaling. |
| `HyperboloidHRCConv2D` | Hyperboloid | Legacy HRC convolution kept for baseline comparisons; not recommended for new models. |

The four HCat and LogCat convolutions are `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D`,
`HyperboloidFGGConv2D` and `HyperboloidILNNConv2D`. With `padding="SAME"` they pad the border
with the manifold origin (`pad_mode="origin"`, the default); pass `pad_mode="edge"` to repeat the
border pixels instead. All four compute the convolution without building patch tensors, except
`HyperboloidFHNNConv2D` under active dropout. `HyperboloidFHNNConv2D` accepts only elementwise
activations; its constructor raises `ValueError` for any other. See the
[convolutional API reference](../api-reference/nn-layers/convolutional.md#hyperboloid).

### Regression / classification head

| Layer | When to pick |
|---|---|
| `HyperboloidFHCNNMLR` | Default for hyperboloid classification — Lorentzian hyperplane MLR. For a bfloat16 head, or inputs at a large radius near hyperplanes with large offsets, pass `score_form="combined"` ([Hyperplane heads and layers](numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers)). |
| `HyperboloidFGGMLR` | FGG hyperplane MLR head (Klis et al. 2026); pair with `HyperboloidFGGLinear` / `HyperboloidFGGConv2D`. |
| `PoincarePPMLR` | Default for Poincaré classification — HNN++ hyperplane MLR; supports `input_space="tangent"`. |
| `PVMLR` | Proper-velocity classification head with small `std = 1e-2` init. |
| `PoincareGaneaMLR` | Legacy Ganea head with a manifold-valued bias requiring `riemannian_adam`; prefer `PoincarePPMLR`. |
| `PoincareBusemannMLR` / `HyperboloidBusemannMLR` | Busemann point-to-horosphere heads; support `input_space="tangent"`. |

`HyperboloidFGGMLR`, `PoincarePPMLR`, `PVMLR` and `PoincareVQMLR` take `score_form="combined"`
as well, for inputs at a large radius near hyperplanes with large offsets. On `PoincarePPMLR` with
ball input the error still grows with the input's radius; `input_space="tangent"` avoids this.
`PoincareGaneaMLR` and the Busemann heads have no `score_form`
([Regression & MLR](../api-reference/nn-layers/regression.md#score-form)).

The combined form costs memory. Where the direct form computes one matrix product of the inputs
with the hyperplane normals, the combined form evaluates the difference of every input direction
from every normal, an array of shape (batch, classes, dim), and its gradient can hold that array
in memory. In float32 it takes 0.52 GB for a batch of 256 at 1,000 classes and dimension 512, and
4.3 GB for a `PoincareVQMLR` over 16,384 spatial tokens with 1,024 codes of dimension 64. The
default `"direct"` is therefore the choice for many classes and for large token grids, and
`"combined"` for a head whose inputs lie far from the origin near a hyperplane with a large offset.

### Vector quantization (Poincaré)

| Layer | When to pick |
|---|---|
| `PoincareVQEmbedding` | Explicit on-ball codebook updated by geometric EMA (`ema_update`, called after `optimizer.update`); no Riemannian optimizer needed, optional dead-code revival. |
| `PoincareVQMLR` | Codebook-free quantization via `PoincarePPMLR` logits and Gumbel-Softmax with plain `optax.adam`, deterministic argmax at eval (`model.eval()`), and closed-form tangent scoring. |

Both quantizers take tangent features from the encoder. Add their `output.loss` to your
reconstruction loss. `output.quantized` comes in the layer's `dtype`, which sets both the compute
and the output dtype; the default `None` uses the input's dtype. See the
[vector quantization API reference](../api-reference/nn-layers/vector-quantization.md).

### Attention, normalization, positional encoding

| Use case | Layer |
|---|---|
| Linear-complexity attention ($O(N)$) | `HyperboloidLinearAttention`; its causal scan accumulates in at least float32 when running in bfloat16 or float16. |
| Full Lorentzian attention ($O(N^2)$) | `HyperboloidFullAttention`; aggregates values with `centroid_form="gemm"` by default (cheaper) and offers `centroid_form="variance"` plus `score_dtype=jnp.float64` when values pass scaled radius `a ≈ 6` in float32 ([Attention](numerical-stability/limits-by-layer.md#attention)). |
| Spatial softmax attention | `HyperboloidSoftmaxAttention`. |
| Multi-head latent attention with decoupled HOPE (HELM) | `HyperboloidMLA`; defaults to `centroid_form="gemm"`, with `centroid_form="variance"` and `score_dtype` available for far values ([Attention](numerical-stability/limits-by-layer.md#attention)). |
| Mixture-of-curvature experts (HELM-MiCE) | `HyperboloidMoE` (with `HyperboloidMoEGate` and `HyperboloidSwiGLU`); balance routing with `moe_sequence_balance_loss` and `update_bias`. |
| Token embedding on the hyperboloid | `HyperboloidEmbedding` — a `ManifoldParam` table trained with `riemannian_adam` (`parameterization="manifold"`) or a Euclidean spatial table (`parameterization="spatial"`). Calling `emb(ids, c)` scales stored rows by `sqrt(c_table / c)`, so a traced `c` (such as `LearnableCurvature`) receives a gradient through the embedding. |
| Normalization between hyperboloid layers | `HyperboloidHRCLayerNorm`, `HyperboloidHRCRMSNorm`, `HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm`. |
| Normalization between Poincaré conv layers | `PoincareBatchNorm2D`. |
| Intrinsic batch normalization (Hyperboloid, PV) | `HyperboloidGyroBatchNorm`, `PVGyroBatchNorm`. |
| Per-sample radial normalization (batch-free, RL) | `HyperboloidGyroRMSNorm`, `PVGyroRMSNorm`, `PoincareGyroRMSNorm`. |
| Dropout on hyperboloid features | `HyperboloidHRCDropout`. |
| Residual connection (hyperboloid) | `HyperboloidResidual` / `hyperboloid_residual`. |
| Rotary positional encoding (hyperbolic) | `HyperboloidRoPE` / `hope`. |
| Learnable positional encoding (Hypformer) | `HyperboloidPositionalEncoding`. |

The five batch-normalization layers are `HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm`,
`HyperboloidGyroBatchNorm`, `PVGyroBatchNorm` and `PoincareBatchNorm2D`. All default to
`use_running_average=False`, which `model.eval()` and `model.train()` toggle. To freeze the
running statistics during training, call them with `update_running_stats=False` (the default is
`True`).

!!! tip "Recommended starting stack"
    For a new hyperbolic classifier, start with
    `HyperboloidHTCLinear` → `HyperboloidHRCLayerNorm` → `HyperboloidHTCLinear`
    → `HyperboloidFHCNNMLR` on `Hyperboloid()`, with a curvature `c` between
    0.1 and 1.0 (tuned as a hyperparameter or learned with `LearnableCurvature`).
    The HTC/HRC family has forgiving defaults and converges across a wide range
    of setups.

## Layer families at a glance

The families differ in the space their weights live in, and that space decides the optimizer:

| Family | Weight space | Optimizer | Examples | Role |
|---|---|---|---|---|
| HRC / HTC (Hypformer) | Euclidean | `optax.adam` | `HyperboloidHTCLinear`, `HyperboloidHRCLayerNorm` | Robust starting family |
| HCat (Bdeir et al. 2024) | Euclidean | `optax.adam` | `HyperboloidFHCNNConv2D`, `HyperboloidFHCNNMLR` | Standard hyperboloid conv family |
| HNN++ / ILNN (Shimizu et al. 2021; Shi et al. 2026) | Euclidean | `optax.adam` | `PoincarePPLinear`, `PoincarePPConv2D`, `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D` | Standard for Poincaré and intrinsic Lorentz nets |
| PV (Chen et al. 2026) | Euclidean | `optax.adam` | `PVLinear`, `PVConv2D`, `PVMLR` | Unconstrained $\mathbb{R}^n$ hyperbolic layers |
| FGG (Klis et al. 2026) | Euclidean | `optax.adam` | `HyperboloidFGGLinear`, `HyperboloidFGGConv2D`, `HyperboloidFGGMLR` | Single-GEMM Lorentz family; init-sensitive |
| Ganea (legacy) | Bias on Poincaré, kernel Euclidean | `riemannian_adam` | `PoincareGaneaLinear`, `PoincareGaneaMLR` | Legacy — prefer `PoincarePPLinear` / `PoincarePPMLR` |

Every layer keeps its kernel Euclidean, so `optax.adam` works for all of them
except two cases: the legacy Ganea layers (`PoincareGaneaLinear`,
`PoincareGaneaMLR`), which store a manifold-valued bias, and
`HyperboloidEmbedding` with its default `parameterization="manifold"`, which
stores its table on the hyperboloid. See the
[Riemannian Optimizers guide](optimizers.md).

## Channel conventions

Every dimension argument equals the last axis of the tensor you pass or receive (see
[Dimension and curvature conventions](manifolds.md#dimension-and-curvature-conventions)). Every
`Hyperboloid` layer, normalization, attention layer, embedding and positional encoding takes the
ambient dimension `d + 1`, with the time coordinate first; no layer takes a spatial tensor. Poincaré
and PV layers take the spatial dimension `d`, with no time coordinate.

A hyperboloid network with 32 spatial dimensions therefore has width 33:

```python
fc1 = HyperboloidFGGLinear(in_dim=33, out_dim=33, rngs=rngs)
norm = HyperboloidHRCLayerNorm(dim=33, rngs=rngs)
fc2 = HyperboloidFGGLinear(in_dim=33, out_dim=33, rngs=rngs)
```

## Initialization scales

Standard Euclidean initializations (He, Xavier) are too large for most Poincaré and hyperboloid
layers. They push the first layer's outputs toward the Poincaré boundary or far up the
hyperboloid, where distances and gradients explode. Each layer family has a default made for
hyperbolic layers; keep it unless you have a specific reason to change it.

Layers with initialization controls share three argument names for the kernel. `init` picks the
scheme, and `init_gain` multiplies the random draws (FGG layers only). `init_scale` sets one
number for the kernel or codebook, and its meaning depends on the layer:

| `init_scale` is | On |
|---|---|
| the uniform bound | `HyperboloidHTCLinear`, the three attention layers of Hypformer, `HyperboloidPositionalEncoding`, `HyperboloidMLA`, `HyperboloidMoE` and `HyperboloidSwiGLU` |
| the standard deviation | `HyperboloidILNNConv2D`, `PVLinear`, `PVConv2D`, `PoincareVQEmbedding`, and the `"fan_in"` and `"reference"` schemes |
| the target row norm | `PoincarePPLinear`, `PoincarePPConv2D` and `HyperboloidPLFCLinear` under `init="row_norm"` |
| the diagonal entry | `PoincarePPConv2D` under `init="identity"` |

`HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear` and `HyperboloidFHNNConv2D` set their sigmoid
`scale` parameter (default `2.3`) with `init_sigmoid_scale`.

| Layer | Default init | Notes and reference switch |
|---|---|---|
| `HyperboloidFGGLinear` / `HyperboloidFGGConv2D` | `init="fan_out"`, normal `std = init_gain / sqrt(out_spatial)`, `init_bias=0.0`, `init_gain=None` | `init_gain=None` selects `1` without an activation and `sqrt(2)` for `jax.nn.relu`; `HyperboloidFGGConv2D` divides both by the square root of the kernel area. This keeps `E[sinh²(√c·r)]` in unnormalized stacks of either layer; in the convolution it holds in the interior of the feature map, and because border windows contain origin padding, the radius shrinks slowly on small maps. `init_gain=1.0` draws without a gain. Under `init="fan_out"` without weight norm, any other activation raises `ValueError` unless `init_gain` is passed. Restore Klis et al. (2026) with `init="eye"` (linear) or `init="lorentz_kaiming"` (conv) and `init_bias=0.5`. |
| `HyperboloidFGGLinear` / `HyperboloidFGGConv2D` (`use_weight_norm=True`) | Column norm `softplus(sqrt(1 / (in + out)))`, about `0.7` for wide layers | `init_gain` and the `fan_out` scale are normalized away; pass `init_kernel_scale=s` to set the initial column norm to `s`. With the default `init_bias=0.0`, the default column norm shrinks the radius by about half per layer under ReLU: pass `init_kernel_scale=sqrt(2)` with ReLU, or `1.0` without an activation, to keep it. |
| `HyperboloidFGGMLR` | `init="mlr"`, normal `std = sqrt(5 / in_dim)`, `init_bias=0.5` | Matches Klis et al. (2026) Eq. 23. |
| `PoincarePPLinear` | `init="row_norm"`, rows of norm `1/2` with uniform directions, bias `0` | A ball row of norm `1/2` equals a hyperboloid hyperplane row of norm `1` (conformal factor 2 at the origin) and keeps `E[sinh²(√c·r)]` for equal widths. `init="fan_in"` draws `N(0, 1 / in_dim)`; `init="fan_in", init_scale=(2 * in_dim * out_dim)**-0.5` restores the random branch of van Spengler et al. (2023). |
| `PoincarePPConv2D` | `init="identity"` (`0.5 * eye(out_channels, K² * in_channels)`), bias `0` | Matches van Spengler et al. (2023); not a channel identity because patches are channel-major. Also accepts `init="row_norm"` (row norm `1/2`) and `init="fan_in"` (`std = 1 / sqrt(K² * in_channels)`). |
| `HyperboloidPLFCLinear` | `init="row_norm"`, rows of norm `1` with uniform directions, bias `0` | Keeps `E[sinh²(√c·r)]` for equal widths; `init="reference"` restores the Shi et al. (2026) normal `std = 0.02`, which shrinks the radius at every layer. Larger inits lower the largest stable learning rate: an unnormalized stack of depth 8 and width 256 can diverge at Adam `1e-3`, so use a smaller learning rate at large width and depth. |
| `HyperboloidILNNConv2D` | Fan-out normal `std = sqrt(1 / out_spatial)` (`init_scale=None`), bias `0` | Norm-preserving with the fixed LogCat; `init_scale=0.02` restores the Shi et al. (2026) scale. |
| `HyperboloidFHCNNLinear` | `init=None` → `"fan_out"` (`U(-sqrt(3 / (out_dim - 1)), sqrt(3 / (out_dim - 1)))`) when `normalize=False`, `"reference"` (`U(-0.02, 0.02)`) when `normalize=True`; bias `0` | `"fan_out"` keeps unnormalized stacks from collapsing toward the origin, but in a plain stack the distance from the origin grows by about 0.4 per layer. `"reference"` matches Bdeir et al. (2024). `out_dim < 2` raises `ValueError`. `init_sigmoid_scale` (default `2.3`) sets the sigmoid `scale` parameter. |
| `HyperboloidFHNNLinear` / `HyperboloidFHNNConv2D` | `U(-0.02, 0.02)` with the time column zeroed, bias `0` | Follows the Chen et al. (2022) translation code; `init_sigmoid_scale` (default `2.3`) sets the learnable sigmoid `scale`. |
| `HyperboloidFHCNNConv2D` | `init="fan_in"`, normal `std = sqrt(1 / ((C - 1) · k_h · k_w + 1))`, bias `0` | Keeps spatial spread near 1 per layer; differs from Bdeir et al. (2024)'s `U(-s, s)` with `s = sqrt(2 / ((C - 1) · k_h · k_w))`. |
| `HyperboloidHTCLinear` | Fan-in uniform `U(-sqrt(3 / in_dim), sqrt(3 / in_dim))` (`init_scale=None`), bias `0` | Unit input gain: keeps the spread of the spatial coordinates, but without an activation the distance from the origin still grows by about 0.4 per layer. Pass `init_scale=2 * math.sqrt(3 / (in_dim + out_dim - 1))` to restore the Hypformer Xavier-uniform gain-`sqrt(2)` bound. |
| `PoincareGaneaLinear` | Normal `std = 1 / sqrt(in_dim)`, `ManifoldParam` bias `N(0, 0.01²)` | Keeps initial outputs away from the ball boundary. |
| `PoincareGaneaMLR` / `PoincarePPMLR` | Normal `std = (2 · in_dim · out_dim)^{-0.5}`, bias `N(0, 0.01²)` | Prevents initial row norms from growing as `sqrt(in_dim)` and saturating logits. |
| `HyperboloidFHCNNMLR` | Normal `std = (2 · (in_dim - 1) · out_dim)^{-0.5}`, bias `N(0, 0.01²)` | Same scaling over spatial fan-in `in_dim - 1`; differs from Bdeir et al. (2024)'s `U(-1 / sqrt(in_dim - 1), 1 / sqrt(in_dim - 1))`. |
| `HyperboloidBusemannLinear` / `PoincareBusemannLinear` | Weight-norm normal `std = (2 · in_spatial · out_spatial)^{-0.5}`, bias `0` | `HyperboloidBusemannMLR` and `PoincareBusemannMLR` use `std = in_spatial^{-0.5}`, bias `0`. With `tanh` or no activation, a stack of these layers with nothing normalizing between them contracts to the origin at init: a square layer shrinks the scaled radius about 30 times at 512 dimensions and 12 times at 64, and the first layer's gradient vanishes. A normalization layer between the layers prevents this (`HyperboloidGyroBatchNorm` followed by `hyperboloid_tanh` keeps the radius between 0.34 and 0.98, although the distance between two inputs still shrinks 13 to 23 times over eight layers), and so does an activation gain that offsets the init scale (`tanh(4u)` works; `tanh(3u)` and `tanh(8u)` fail). These numbers are for `HyperboloidBusemannLinear`; `PoincareBusemannLinear` with `tanh` contracts in the same way. No init scale alone repairs it for every input radius and depth, because every logit carries the same term `alpha·log(cosh a)/√c`, quadratic in the input's scaled radius `a` near the origin: below a critical scale the stack contracts to the origin, above it every input is driven to one common radius and the distances between inputs collapse. |
| `PVLinear` / `PVConv2D` | He normal `std = sqrt(2 / fan_in)` (`init_scale=None`), bias `U(-1e-3, 1e-3)` | Proper velocity is unconstrained $\mathbb{R}^n$; `init_scale=1e-2` restores the Chen et al. (2026) MLR scale. |
| `PVMLR` | Normal `std = 1e-2`, bias `U(-1e-3, 1e-3)` | Small initial logits matching Chen et al. (2026). |

!!! warning "Do not override init with He or Xavier on hyperbolic layers"
    Re-initializing a hyperbolic layer with a default Euclidean Flax init can
    place first-layer outputs far from the origin and cause immediate
    divergence. Tune initialization with the layer's own arguments (`init`,
    `init_scale`, `init_gain`, `init_bias`, `init_kernel_scale`).

!!! warning "Too small is as fatal as too large, and quieter"
    A too-small init does not produce NaNs; it freezes training. When a layer's
    gain `g ≈ σ_w · √fan_in` is below 1, a stack shrinks the variation of its input
    as `g^depth` until float32 rounds it away, and the gradients are near zero
    from step 0. Distance resolution is not the cause: near the origin,
    `Hyperboloid.dist` resolves a spatial gap of `1e-6` in float32. See
    [Initialization and depth](numerical-stability/limits-by-layer.md#initialization-and-depth).

## The Euclidean ↔ hyperbolic boundary

Most networks are not fully hyperbolic, so you choose where they cross between Euclidean and
hyperbolic representations:

| Pattern | Boundary location | Typical use case |
|---|---|---|
| Fully hyperbolic | Inputs already lie on the manifold (e.g. `HyperboloidEmbedding` or a ball table) | Knowledge-graph embeddings, hierarchy learning, hyperbolic LMs |
| Hyperbolic head | Euclidean backbone → `expmap_0` or `spatial_to_hyperboloid` → hyperbolic head; Poincaré PP and Busemann heads accept Euclidean features directly with `input_space="tangent"` ([Pattern 2](#pattern-2-hybrid-cnn-backbone-poincare-head)) | Image classification with a hyperbolic MLR head |
| Hyperbolic backbone | Input mapped per pixel via `expmap_0` or `spatial_to_hyperboloid`, then hyperbolic convs to an MLR head | Fully hyperbolic CNNs |
| Hybrid (sandwiched) | Euclidean stem → `expmap_0` → hyperbolic block → `logmap_0` → Euclidean head | Inserting a hyperbolic block inside a Euclidean architecture |

For the lift itself, see
[Going Euclidean → manifold](manifolds.md#going-euclidean-manifold). On the hyperboloid,
`HyperPPFeatureScaling` prepares Euclidean features before `expmap_0`:

```python
hyperboloid, c, feature_dim = Hyperboloid(), 1.0, 16
x_euclidean = jax.random.normal(jax.random.PRNGKey(0), (4, feature_dim))

scale = HyperPPFeatureScaling(dim=feature_dim, rngs=rngs)
x_euclidean = scale(x_euclidean, c)  # RMSNorm + activation + dim scaling
x_manifold = jax.vmap(
    lambda v: hyperboloid.expmap_0(hyperboloid.embed_spatial_0(v), c)
)(x_euclidean)
```

### Proper Velocity: when to use `expmap_0`

`ProperVelocity` points live in unconstrained $\mathbb{R}^n$, so `expmap_0` is applied at most
once per network, not between layers:

| Architecture | Apply `expmap_0` at input? | Why |
|---|---|---|
| Fully hyperbolic PV | Yes, once at the beginning (or pass `input_space="tangent"` to the first PV layer) | Maps Euclidean tangent vectors into the proper-velocity frame |
| Hybrid PV (Euclidean backbone → PV head) | No — pass Euclidean features with `input_space="manifold"` | Every vector in $\mathbb{R}^n$ is already a valid PV point |

## Composition patterns

### Pattern 1: HTC hyperboloid classifier (recommended starter)

```python
class HTCClassifier(nnx.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int, *, rngs: nnx.Rngs):
        # Every hyperboloid width is ambient (d + 1); hidden is the spatial latent size
        self.fc1 = HyperboloidHTCLinear(in_dim=in_dim, out_dim=hidden + 1, rngs=rngs)
        self.norm = HyperboloidHRCLayerNorm(dim=hidden + 1, rngs=rngs)
        self.fc2 = HyperboloidHTCLinear(in_dim=hidden + 1, out_dim=hidden + 1, rngs=rngs)
        self.head = HyperboloidFHCNNMLR(
            in_dim=hidden + 1,
            out_dim=num_classes,
            input_space="manifold",
            rngs=rngs,
        )

    def __call__(self, x_BAi: jax.Array, c: float) -> jax.Array:
        h = self.fc1(x_BAi, c)
        h = self.norm(h, c)
        h = self.fc2(h, c)
        return self.head(h, c)  # (B, num_classes) Euclidean logits


model = HTCClassifier(in_dim=33, hidden=32, num_classes=10, rngs=rngs)
x_BAi = Hyperboloid().proj_batch(jnp.ones((4, 33)), 1.0)  # (4, 33) ambient points
logits = model(x_BAi, 1.0)  # (4, 10)
```

### Pattern 2: Hybrid CNN backbone + Poincaré head

Pass the Euclidean features to the head with `input_space="tangent"`, instead of lifting them
with `expmap_0` first. The head then scores the point that `expmap_0` would produce in closed
form, without storing a ball point. It therefore does not stop at the float32 ball ceiling,
which lies at tangent norm `t = √c · ‖v‖ ≈ 6.32`. At `t = 8`, float32 matches float64 to about
`1e-5` for `PoincarePPMLR`, and below `5e-7` for `PoincarePPConv2D` and `PoincareBusemannMLR`
(see
[Tangent inputs and large scores on the Poincaré ball](numerical-stability/limits-by-layer.md#tangent-inputs-and-large-scores-on-the-poincare-ball)).

`PoincarePPLinear`, `PoincareBusemannMLR`, `PoincareBusemannLinear` and `PoincarePPConv2D` take
the same `input_space` argument; pass `input_space="manifold"` when the input is already a ball
point. `PoincarePPConv2D` always returns tangent vectors, so every layer of a stack of Poincaré
convolutions takes `input_space="tangent"`.

```python
class HybridCNN(nnx.Module):
    def __init__(self, num_classes: int, *, rngs: nnx.Rngs):
        self.stem = nnx.Conv(3, 64, kernel_size=(3, 3), rngs=rngs)  # Euclidean
        self.pool = lambda x: jnp.mean(x, axis=(1, 2))  # GAP
        self.curvature = LearnableCurvature(init_c=0.1)
        self.head = PoincarePPMLR(
            in_dim=64,
            out_dim=num_classes,
            input_space="tangent",  # takes Euclidean features directly, no expmap_0
            rngs=rngs,
        )

    def __call__(self, images: jax.Array) -> jax.Array:
        c = self.curvature()
        features = self.pool(jax.nn.relu(self.stem(images)))  # (B, 64) Euclidean
        return self.head(features, c)  # (B, num_classes) logits


model = HybridCNN(num_classes=10, rngs=rngs)
logits = model(jnp.ones((2, 8, 8, 3)))  # (2, 10)
```

### Pattern 3: Hyperbolic transformer block

```python
class HypTransformerBlock(nnx.Module):
    def __init__(self, dim_ambient: int, n_heads: int, *, rngs: nnx.Rngs):
        d_spatial = dim_ambient - 1
        self.attn_norm = HyperboloidHRCLayerNorm(dim=dim_ambient, rngs=rngs)
        self.attn = HyperboloidSoftmaxAttention(
            in_dim=dim_ambient, out_dim=dim_ambient, num_heads=n_heads, rngs=rngs
        )
        self.mlp_norm = HyperboloidHRCLayerNorm(dim=dim_ambient, rngs=rngs)
        self.mlp_in = HyperboloidHTCLinear(in_dim=dim_ambient, out_dim=4 * d_spatial + 1, rngs=rngs)
        self.mlp_out = HyperboloidHTCLinear(
            in_dim=4 * d_spatial + 1, out_dim=dim_ambient, rngs=rngs
        )

    def __call__(self, x_BLAi: jax.Array, c: float) -> jax.Array:
        h = self.attn(self.attn_norm(x_BLAi, c), c, causal=False)
        x_BLAi = hyperboloid_residual(x_BLAi, h, c, w_y=1.0)
        h = self.mlp_out(self.mlp_in(self.mlp_norm(x_BLAi, c), c), c)
        return hyperboloid_residual(x_BLAi, h, c, w_y=1.0)


block = HypTransformerBlock(dim_ambient=9, n_heads=2, rngs=rngs)
x_BLAi = Hyperboloid().proj_batch(jnp.ones((2, 5, 9)), 1.0)  # (B=2, L=5, A=9)
y_BLAi = block(x_BLAi, 1.0)  # (2, 5, 9)
```

### Pattern 3b: HELM-style decoder block

The decoder block of HELM (He et al. 2025) pairs pre-norm, `HyperboloidMLA`,
`HyperboloidMoE`, and `HyperboloidResidual`. Here `hidden` is ambient and
`x_BSA` has shape `(B, S, hidden)`:

```python
import math
from hyperbolix.nn import (
    HyperboloidHRCRMSNorm,
    HyperboloidMLA,
    HyperboloidMoE,
    HyperboloidResidual,
)


class HELMBlock(nnx.Module):
    def __init__(self, hidden: int, *, rngs: nnx.Rngs):
        self.attn_norm = HyperboloidHRCRMSNorm(dim=hidden, rngs=rngs)
        self.attn = HyperboloidMLA(
            dim=hidden,
            num_heads=8,
            kv_lora_rank=64,
            qk_nope_head_dim=32,
            qk_rope_head_dim=17,  # ambient (spatial width 16, even)
            v_head_dim=33,  # ambient
            rngs=rngs,
        )
        self.moe_norm = HyperboloidHRCRMSNorm(dim=hidden, rngs=rngs)
        self.moe = HyperboloidMoE(
            dim=hidden, inter_dim=512, num_routed=8, num_shared=1, top_k=2, rngs=rngs
        )
        # HELM-style residual: learnable softplus weight, fixed output scale sqrt(hidden)
        self.attn_res = HyperboloidResidual(scale=True, init_gamma=math.sqrt(hidden))
        self.moe_res = HyperboloidResidual(scale=True, init_gamma=math.sqrt(hidden))

    def __call__(self, x_BSA: jax.Array, c: float):
        h = self.attn(self.attn_norm(x_BSA, c), c, causal=True)
        x_BSA = self.attn_res(x_BSA, h, c)
        h, stats = self.moe(self.moe_norm(x_BSA, c), c)
        return self.moe_res(x_BSA, h, c), stats
```

Add `moe_sequence_balance_loss(stats, alpha=1e-4)` to the loss. After each optimizer step, call
`block.moe.update_bias(stats.mask, speed)`, because the gradient does not train `RoutingBias`.
Build the token table with `HyperboloidEmbedding(num_embeddings=vocab, dim=hidden, c=c, rngs=rngs)`,
and train it with `riemannian_adam` in the same `nnx.Optimizer` as the Euclidean weights. The
curvatures of the routed experts start at `linspace(0.1, 2.0, E)` and are learnable by default;
pass `expert_curvatures=[1.0] * E, learnable_curvature=False` to match the released HELM
checkpoint.

## Common pitfalls

### Wrong channel count (ambient vs. spatial)

Every `Hyperboloid` layer, normalization, and positional encoding expects
ambient dimension `d + 1`; every `Poincare` and `ProperVelocity` layer expects
spatial dimension `d`. If a layer raises a shape error on the first call, check
whether you passed spatial `d` instead of ambient `d + 1` (or vice versa).

### A traced `smoothed` flag under JIT

`Hyperboloid.dist` and `Hyperboloid.dist_0` accept a keyword-only
`smoothed: bool = False` flag that must stay static under `jax.jit`
(`static_argnames=["smoothed"]`); passing a traced value raises `TypeError`.
See [Static vs dynamic arguments](batching-jit.md#static-vs-dynamic-arguments).

### Euclidean `Dropout` or `LayerNorm` on hyperboloid points

A point on the hyperboloid satisfies $\langle x, x \rangle_L = -1/c$. Zeroing elements or
applying a Euclidean affine normalization breaks this constraint and causes NaNs further down.
Use the hyperboloid layers instead: `HyperboloidHRCDropout`, `HyperboloidHRCLayerNorm`,
`HyperboloidHRCRMSNorm`, `HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm`,
`HyperboloidGyroBatchNorm` or `HyperboloidGyroRMSNorm`. Stacks of Poincaré convolutions use
`PoincareBatchNorm2D`.

### Hand-built inputs that are not projected

If you build a hyperboloid point by hand and feed it to a hyperbolic layer,
project it with `Hyperboloid.proj` (or build it via `spatial_to_hyperboloid`)
so it satisfies the sheet constraint:

```python
hyperboloid, c = Hyperboloid(), 1.0
x_BAi = jnp.concatenate([jnp.ones((4, 1)), 0.1 * jnp.ones((4, 32))], axis=-1)  # (4, 33)

x_BAi = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x_BAi, c)
```

`proj` is idempotent on already-valid points.

## See also

- [API reference: NN layers](../api-reference/nn-layers/index.md): every constructor and call signature.
- [Manifolds](manifolds.md): dimension and curvature conventions, lifts from Euclidean features, and isometry maps.
- [Numerical stability](numerical-stability/index.md): when to use float64, where each model stops, and the limits of each layer.
- [Riemannian optimizers](optimizers.md): the few cases that need a Riemannian optimizer.
