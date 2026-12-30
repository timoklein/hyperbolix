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
| `HyperboloidHTCLinear` | Hyperboloid | Default; robust, and maps across curvatures (`c_out`, default `c`). `return_space=True` skips the time coordinate. |
| `HyperboloidFGGLinear` | Hyperboloid | One spacelike product `x @ V` plus a Euclidean activation (Klis et al. 2026); sensitive to init. |
| `HyperboloidPLFCLinear` | Hyperboloid | Point-to-hyperplane Lorentz FC (Shi et al. 2026), the hyperboloid HNN++; optional gyro-bias (`use_gyro_bias=True`). |
| `PoincarePPLinear` | Poincaré | Default; Euclidean weights for `optax.adam`, closed-form tangent scoring with `input_space="tangent"`. |
| `PoincareGaneaLinear` | Poincaré | Legacy Ganea et al. (2018); its manifold-valued bias needs `riemannian_adam`. |
| `PVLinear` | Proper Velocity | Proper-velocity networks on unconstrained $\mathbb{R}^n$. |
| `PoincareBusemannLinear` / `HyperboloidBusemannLinear` | Poincaré / Hyperboloid | Point-to-horosphere scores (Chen, Schölkopf & Sebe 2026); both take `input_space="tangent"`. |
| `HyperboloidFHNNLinear` / `HyperboloidFHCNNLinear` | Hyperboloid | Reproducing Chen et al. (2022) or Bdeir et al. (2024). |

### Convolutional

| Layer | Manifold | When to pick |
|---|---|---|
| `HyperboloidFHCNNConv2D` | Hyperboloid | Default; HCat convolution (Bdeir et al. 2024) with a spread-preserving fan-in init. |
| `HyperboloidILNNConv2D` | Hyperboloid | Intrinsic Lorentz convolution (Shi et al. 2026): LogCat concatenation, PLFC mixing, optional gyro-bias. |
| `HyperboloidFHNNConv2D` | Hyperboloid | HCat convolution in the FHNN formulation (Chen et al. 2022). |
| `HyperboloidFGGConv2D` | Hyperboloid | HCat with the FGG spacelike product; init options as `HyperboloidFGGLinear`. |
| `PoincarePPConv2D` | Poincaré | HNN++ convolution (van Spengler et al. 2023); requires `input_space`, returns tangent vectors. |
| `PVConv2D` | Proper Velocity | Direct patch concatenation, no $\beta$-scaling. |
| `HyperboloidHRCConv2D` | Hyperboloid | Legacy HRC convolution for baselines; not for new models. |

The four HCat and LogCat convolutions (`HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D`,
`HyperboloidFGGConv2D`, `HyperboloidILNNConv2D`) pad a `padding="SAME"` border with the manifold
origin (`pad_mode="origin"`, the default); `pad_mode="edge"` repeats the border pixels instead.
All four compute the convolution without building patch tensors, except `HyperboloidFHNNConv2D`
under active dropout. The activation of `HyperboloidFHNNConv2D` must act elementwise; its
constructor rejects common functions that do not, but cannot detect every one. See the
[convolutional API reference](../api-reference/nn-layers/convolutional.md#hyperboloid).

### Regression / classification head

| Layer | When to pick |
|---|---|
| `HyperboloidFHCNNMLR` | Default for hyperboloid classification: Lorentzian hyperplane MLR. |
| `HyperboloidFGGMLR` | FGG hyperplane head (Klis et al. 2026), paired with the FGG layers. |
| `PoincarePPMLR` | Default for Poincaré classification: HNN++ hyperplane MLR; takes `input_space="tangent"`. |
| `PVMLR` | Proper-velocity head with a small `std = 1e-2` init. |
| `PoincareGaneaMLR` | Legacy Ganea head; its manifold-valued bias needs `riemannian_adam`. |
| `PoincareBusemannMLR` / `HyperboloidBusemannMLR` | Point-to-horosphere heads; take `input_space="tangent"`. |

Pass `score_form="combined"` to `HyperboloidFHCNNMLR` for a bfloat16 head, or for inputs at a
large radius near hyperplanes with large offsets
([Hyperplane heads and layers](numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers)).
`HyperboloidFGGMLR`, `PoincarePPMLR`, `PVMLR` and `PoincareVQMLR` take it as well, for the latter
case. On `PoincarePPMLR` with ball input the error still grows with the input's radius;
`input_space="tangent"` avoids this. `PoincareGaneaMLR` and the Busemann heads have no
`score_form` ([Regression & MLR](../api-reference/nn-layers/regression.md#score-form)).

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
| `PoincareVQEmbedding` | Explicit on-ball codebook updated by geometric EMA (`ema_update` after `optimizer.update`); optional dead-code revival. |
| `PoincareVQMLR` | Implicit codebook from `PoincarePPMLR` logits with Gumbel-Softmax, trained by `optax.adam`; argmax under `model.eval()`. |

Both quantizers take tangent features from the encoder; add their `output.loss` to the
reconstruction loss. `dtype` sets the compute and output dtype (default `None`: the input's). See the
[vector quantization API reference](../api-reference/nn-layers/vector-quantization.md).

### Attention, normalization, positional encoding

| Use case | Layer |
|---|---|
| Linear-complexity attention ($O(N)$) | `HyperboloidLinearAttention` |
| Full Lorentzian attention ($O(N^2)$) | `HyperboloidFullAttention` |
| Spatial softmax attention | `HyperboloidSoftmaxAttention` |
| Multi-head latent attention with decoupled HOPE (HELM) | `HyperboloidMLA` |
| Mixture-of-curvature experts (HELM-MiCE) | `HyperboloidMoE`, with `HyperboloidMoEGate` and `HyperboloidSwiGLU` |
| Token embedding on the hyperboloid | `HyperboloidEmbedding` |
| Normalization between hyperboloid layers | `HyperboloidHRCLayerNorm`, `HyperboloidHRCRMSNorm`, `HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm` |
| Normalization between Poincaré conv layers | `PoincareBatchNorm2D` |
| Intrinsic batch normalization (Hyperboloid, PV) | `HyperboloidGyroBatchNorm`, `PVGyroBatchNorm` |
| Per-sample radial normalization (batch-free, RL) | `HyperboloidGyroRMSNorm`, `PVGyroRMSNorm`, `PoincareGyroRMSNorm` |
| Dropout on hyperboloid features | `HyperboloidHRCDropout` |
| Residual connection (hyperboloid) | `HyperboloidResidual` / `hyperboloid_residual` |
| Rotary positional encoding (hyperbolic) | `HyperboloidRoPE` / `hope` |
| Learnable positional encoding (Hypformer) | `HyperboloidPositionalEncoding` |

`HyperboloidFullAttention` and `HyperboloidMLA` aggregate values with the cheaper
`centroid_form="gemm"` by default. When values pass scaled radius `a ≈ 6` in float32, pass
`centroid_form="variance"`, and `score_dtype=jnp.float64` for the scores
([Attention](numerical-stability/limits-by-layer.md#attention)). The causal scan of
`HyperboloidLinearAttention` accumulates in at least float32 under bfloat16 or float16.
`HyperboloidMoE` balances its routing with `moe_sequence_balance_loss` and `update_bias`.

`HyperboloidEmbedding` stores a `ManifoldParam` table trained with `riemannian_adam`
(`parameterization="manifold"`, the default) or a Euclidean table of spatial coordinates
(`parameterization="spatial"`). A call `emb(ids, c)` scales the stored rows by `sqrt(c_table / c)`,
so a traced `c`, such as the output of a `LearnableCurvature`, receives a gradient through the
lookup.

The five batch norms (`HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm`,
`HyperboloidGyroBatchNorm`, `PVGyroBatchNorm`, `PoincareBatchNorm2D`) default to
`use_running_average=False`, which `model.eval()` and `model.train()` toggle; call them with
`update_running_stats=False` to freeze the running statistics during training.

## Layer families at a glance

Every layer family keeps its kernel Euclidean and trains with `optax.adam`: HRC/HTC (Hypformer),
HCat (Bdeir et al. 2024), HNN++ and ILNN (Shimizu et al. 2021; Shi et al. 2026), PV (Chen et al.
2026) and FGG (Klis et al. 2026). Two cases store a parameter on the manifold and need
`riemannian_adam`: the legacy Ganea layers (`PoincareGaneaLinear`, `PoincareGaneaMLR`), whose bias
lies on the ball, and `HyperboloidEmbedding` with its default `parameterization="manifold"`. See
the [Riemannian Optimizers guide](optimizers.md).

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

Standard Euclidean initializations (He, Xavier) push the first layer's outputs toward the
Poincaré boundary or far up the hyperboloid, where distances and gradients explode. Each layer
family has a default made for hyperbolic layers; keep it unless you have a reason to change it.

`init` picks the scheme, and `init_gain` multiplies the random draws (FGG layers only).
`init_scale` sets one number for the kernel or codebook, whose meaning depends on the layer:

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
| `HyperboloidFGGLinear` / `HyperboloidFGGConv2D` | `init="fan_out"`, normal `std = init_gain / sqrt(out_spatial)`, `init_bias=0.0`, `init_gain=None` | Gain chosen from the activation (below). Klis et al. (2026): `init="eye"` (linear) or `"lorentz_kaiming"` (conv) with `init_bias=0.5`. |
| `HyperboloidFGGLinear` / `HyperboloidFGGConv2D` (`use_weight_norm=True`) | Column norm `softplus(sqrt(1 / (in + out)))`, about `0.7` for wide layers | `init_kernel_scale=s` sets the initial column norm to `s` (below). |
| `HyperboloidFGGMLR` | `init="mlr"`, normal `std = sqrt(5 / in_dim)`, `init_bias=0.5` | Klis et al. (2026) Eq. 23. |
| `PoincarePPLinear` | `init="row_norm"`, rows of norm `1/2` with uniform directions, bias `0` | `init="fan_in", init_scale=(2 * in_dim * out_dim)**-0.5` restores van Spengler et al. (2023). `init="orthogonal"` (equal widths) draws orthogonal rows of norm `1/2`. |
| `PoincarePPConv2D` | `init="identity"` (`0.5 * eye(out_channels, K² * in_channels)`), bias `0` | Matches van Spengler et al. (2023); not a channel identity, because patches are channel-major. |
| `HyperboloidPLFCLinear` | `init="row_norm"`, rows of norm `1` with uniform directions, bias `0` | `init="reference"` restores the Shi et al. (2026) normal `std = 0.02`, which shrinks the radius at every layer. `init="orthogonal"` (equal widths) draws orthogonal rows of norm `1`. |
| `HyperboloidILNNConv2D` | Fan-out normal `std = sqrt(1 / out_spatial)` (`init_scale=None`), bias `0` | `init_scale=0.02` restores the Shi et al. (2026) scale. |
| `HyperboloidFHCNNLinear` | `"fan_out"`, `U(-sqrt(3 / (out_dim - 1)), sqrt(3 / (out_dim - 1)))`, when `normalize=False`; `"reference"`, `U(-0.02, 0.02)`, when `normalize=True`; bias `0` | `"reference"` matches Bdeir et al. (2024). `init="spatial_fan_out"` (`normalize=False`) zeroes the time column of the `"fan_out"` draw. `out_dim < 2` raises `ValueError`. |
| `HyperboloidFHNNLinear` / `HyperboloidFHNNConv2D` | `U(-0.02, 0.02)` with the time column zeroed, bias `0` | Follows the Chen et al. (2022) translation code. |
| `HyperboloidFHCNNConv2D` | `init="fan_in"`, normal `std = sqrt(1 / ((C - 1) · k_h · k_w + 1))`, bias `0` | Keeps the spatial spread near 1 per layer; Bdeir et al. (2024) draw `U(-s, s)`, `s = sqrt(2 / ((C - 1) · k_h · k_w))`. |
| `HyperboloidHTCLinear` | Fan-in uniform `U(-sqrt(3 / in_dim), sqrt(3 / in_dim))` (`init_scale=None`), bias `0` | `init_scale=2 * math.sqrt(3 / (in_dim + out_dim - 1))` restores the Hypformer Xavier bound (gain `sqrt(2)`). `init="spatial_fan_out"` draws `U(-sqrt(3 / (out_dim - 1)), sqrt(3 / (out_dim - 1)))` with zero time weights. |
| `PoincareGaneaLinear` | Normal `std = 1 / sqrt(in_dim)`, `ManifoldParam` bias `N(0, 0.01²)` | |
| `PoincareGaneaMLR` / `PoincarePPMLR` | Normal `std = (2 · in_dim · out_dim)^{-0.5}`, bias `N(0, 0.01²)` | |
| `HyperboloidFHCNNMLR` | Normal `std = (2 · (in_dim - 1) · out_dim)^{-0.5}`, bias `N(0, 0.01²)` | Bdeir et al. (2024) draw `U(-1 / sqrt(in_dim - 1), 1 / sqrt(in_dim - 1))`. |
| `HyperboloidBusemannLinear` / `PoincareBusemannLinear` | Weight-norm normal `std = (2 · in_spatial · out_spatial)^{-0.5}`, bias `0` | Stacks without normalization contract at init (below). |
| `HyperboloidBusemannMLR` / `PoincareBusemannMLR` | Weight-norm normal `std = in_spatial^{-0.5}`, bias `0` | |
| `PVLinear` / `PVConv2D` | He normal `std = sqrt(2 / fan_in)` (`init_scale=None`), bias `U(-1e-3, 1e-3)` | `init_scale=1e-2` restores the Chen et al. (2026) MLR scale. |
| `PVMLR` | Normal `std = 1e-2`, bias `U(-1e-3, 1e-3)` | Chen et al. (2026). |

**FGG gain.** `init_gain=None` draws with gain 1 without an activation and `sqrt(2)` for
`jax.nn.relu` (divided by the square root of the kernel area in `HyperboloidFGGConv2D`), which
keeps `E[sinh²(√c·r)]` in unnormalized stacks; near the border of a small feature map, origin
padding still shrinks the radius slowly. Any other activation raises `ValueError` under
`init="fan_out"` without weight norm, unless you pass `init_gain` (`1.0` draws without a gain).
Weight norm normalizes `init_gain` and the `fan_out` scale away, and its default column norm
shrinks the radius by about half per layer under ReLU with `init_bias=0.0`; pass `init_kernel_scale=sqrt(2)` with ReLU, or `1.0` without an
activation.

**Row-norm inits.** A ball row of norm `1/2` equals a hyperboloid hyperplane row of norm `1`
(the conformal factor at the origin is 2), and both keep `E[sinh²(√c·r)]` for equal widths.
`PoincarePPLinear` also takes `init="fan_in"` (`N(0, 1 / in_dim)`), and `PoincarePPConv2D` takes
`"row_norm"` and `"fan_in"` (`std = 1 / sqrt(K² * in_channels)`). Larger inits lower the largest
stable learning rate: an unnormalized `HyperboloidPLFCLinear` stack of depth 8 and width 256 can
diverge at Adam `1e-3`, so use a smaller learning rate at large width and depth.

**Radius growth.** `HyperboloidHTCLinear` (unit input gain) and `HyperboloidFHCNNLinear`'s
`"fan_out"` keep unnormalized stacks from collapsing, but without an activation the distance from
the origin still grows by about 0.4 per layer.

**Busemann stacks.** With `tanh` or no activation and nothing normalizing between the layers, a
stack of Busemann linear layers contracts to the origin at init, and the first layer's gradient
vanishes: a square `HyperboloidBusemannLinear` shrinks the scaled radius about 30 times at 512
dimensions and 12 times at 64, and `PoincareBusemannLinear` with `tanh` contracts in the same way.
A normalization layer between the layers prevents this (`HyperboloidGyroBatchNorm` followed by
`hyperboloid_tanh` keeps the radius between 0.34 and 0.98, although the distance between two inputs
still shrinks 13 to 23 times over eight layers), and so does an activation gain that offsets the
init scale (`tanh(4u)` works; `tanh(3u)` and `tanh(8u)` fail). The init scale alone cannot repair
it: every logit carries the term `alpha·log(cosh a)/√c`, quadratic in the input's scaled radius
`a` near the origin, so a smaller scale contracts the stack and a larger one drives every input to
one common radius.

!!! warning "Do not override init with He or Xavier on hyperbolic layers"
    Tune initialization with the layer's own arguments (`init`, `init_scale`,
    `init_gain`, `init_bias`, `init_kernel_scale`), not a default Euclidean Flax init.

!!! warning "Too small is as fatal as too large, and quieter"
    A too-small init does not produce NaNs; it freezes training. When a layer's
    gain `g ≈ σ_w · √fan_in` is below 1, a stack shrinks the variation of its input
    as `g^depth` until float32 rounds it away, and the gradients are near zero
    from step 0. Distance resolution is not the cause: near the origin,
    `Hyperboloid.dist` resolves a spatial gap of `1e-6` in float32. See
    [Initialization and depth](numerical-stability/limits-by-layer.md#initialization-and-depth).

## The Euclidean ↔ hyperbolic boundary

Most networks are not fully hyperbolic; choose where they cross:

| Pattern | Boundary location | Typical use case |
|---|---|---|
| Fully hyperbolic | Inputs already on the manifold (an embedding table) | Hierarchies, knowledge graphs, hyperbolic LMs |
| Hyperbolic head | Euclidean backbone → lift → hyperbolic head ([Pattern 2](#pattern-2-hybrid-cnn-backbone-poincare-head)) | Classification with a hyperbolic MLR head |
| Hyperbolic backbone | Each pixel lifted, then hyperbolic convolutions | Fully hyperbolic CNNs |
| Hybrid (sandwiched) | Euclidean stem → `expmap_0` → hyperbolic block → `logmap_0` → Euclidean head | A hyperbolic block inside a Euclidean architecture |

The lift is `expmap_0` or `spatial_to_hyperboloid`
([Going Euclidean → manifold](manifolds.md#going-euclidean-manifold)). On the hyperboloid,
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
once per network:

| Architecture | Apply `expmap_0` at input? | Why |
|---|---|---|
| Fully hyperbolic PV | Yes, once at the beginning (or pass `input_space="tangent"` to the first PV layer) | Maps Euclidean tangent vectors into the proper-velocity frame |
| Hybrid PV (Euclidean backbone → PV head) | No; pass Euclidean features with `input_space="manifold"` | Every vector in $\mathbb{R}^n$ is already a valid PV point |

## Composition patterns

### Pattern 1: HTC hyperboloid classifier (recommended starter)

For a new hyperbolic classifier, start here: the HTC/HRC family has forgiving defaults. Tune the
curvature `c` between 0.1 and 1.0 as a hyperparameter, or learn it with `LearnableCurvature`.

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

Pass the Euclidean features to the head with `input_space="tangent"` instead of lifting them
with `expmap_0` first. The head then scores the point that `expmap_0` would produce in closed
form, without storing a ball point, so it does not stop at the float32 ball ceiling
([Tangent inputs and large scores on the Poincaré ball](numerical-stability/limits-by-layer.md#tangent-inputs-and-large-scores-on-the-poincare-ball)).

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

If a layer raises a shape error on its first call, check whether you passed the spatial `d`
where it expects the ambient `d + 1`, or the reverse ([Channel conventions](#channel-conventions)).

### Euclidean `Dropout` or `LayerNorm` on hyperboloid points

Zeroing elements of a hyperboloid point, or normalizing it with a Euclidean affine map, breaks
the constraint $\langle x, x \rangle_L = -1/c$ and causes NaNs further down. Use the hyperboloid
dropout and normalization layers listed under
[Attention, normalization, positional encoding](#attention-normalization-positional-encoding)
instead, and `PoincareBatchNorm2D` between Poincaré convolutions.

### Hand-built inputs that are not projected

Project a hand-built hyperboloid point with `Hyperboloid.proj` (or build it with
`spatial_to_hyperboloid`) before a layer sees it; `proj` is idempotent on points already on the
sheet:

```python
hyperboloid, c = Hyperboloid(), 1.0
x_BAi = jnp.concatenate([jnp.ones((4, 1)), 0.1 * jnp.ones((4, 32))], axis=-1)  # (4, 33)

x_BAi = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x_BAi, c)
```

## See also

- [API reference: NN layers](../api-reference/nn-layers/index.md): every constructor and call signature.
- [Manifolds](manifolds.md): dimension and curvature conventions, lifts from Euclidean features, and isometry maps.
- [Numerical stability](numerical-stability/index.md): when to use float64, where each model stops, and the limits of each layer.
- [Riemannian optimizers](optimizers.md): the few cases that need a Riemannian optimizer.
