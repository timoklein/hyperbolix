# Migrating from 1.7 to 2.0

This page maps every name, signature and default that changed from 1.7 to 2.0, and says how to
restore the 1.7 behaviour where that is possible.

## What changed

The package `hyperbolix.nn_layers` is now `hyperbolix.nn`, and every layer class is named
geometry-first (`Hyperboloid*`, `Poincare*`, `PV*`). Manifolds no longer store a curvature, and
layers no longer take a `manifold_module`, because each class fixes its own geometry; every
layer takes `dtype` (compute and output dtype, `None` follows the input) beside `param_dtype`.
The curvature `c` is a required positional argument of every manifold method, layer call and
distribution call, `Euclidean` included. Layer constructors are keyword-only, and every call
takes its tensors and `c` positionally, followed by keyword-only options. Every Hyperboloid
layer, norm, positional encoding and `Hyperboloid.origin` takes the ambient dimension `d + 1`,
so every dimension argument equals the tensor's last axis. Width, initialization and epsilon
names are unified (`in_dim`/`out_dim`/`dim`, `init`/`init_scale`/`init_gain`, `norm_eps`/`eps`),
and several layers default to norm-preserving initializations. Parameter names, parameter
shapes and seeded draws (with the restored 1.7 init options) are unchanged, so 1.7 checkpoints
load directly into 2.0 layers.

## Package and submodule renames

| 1.7 import path | 2.0 import path |
|---|---|
| `hyperbolix.nn_layers` | `hyperbolix.nn` |
| `hyperbolix.nn_layers.hyperboloid_residual` | `hyperbolix.nn.hyperboloid_residual_layer` (import `HyperboloidResidual` from `hyperbolix.nn`) |
| `hyperbolix.optim.riemannian_adam` | `hyperbolix.optim` (submodule is now private `_riemannian_adam`; import `riemannian_adam`, `RAdamState` from `hyperbolix.optim`) |
| `hyperbolix.optim.riemannian_sgd` | `hyperbolix.optim` (submodule is now private `_riemannian_sgd`; import `riemannian_sgd`, `RSGDState` from `hyperbolix.optim`) |
| `hyperbolix.nn_layers.hyperboloid_core.MATMUL_PRECISION` | `hyperbolix.utils.precision.MATMUL_PRECISION` |
| `hyperbolix.manifolds.proper_velocity.MIN_NORM` | `hyperbolix.utils.math_utils.MIN_NORM` |
| `hyperbolix.manifolds.poincare._mobius_denominator` | `hyperbolix.manifolds._gyrovector_core._mobius_denominator` |

## Renamed classes and functions

Classes and functions that keep their 1.7 name still move from `hyperbolix.nn_layers` to `hyperbolix.nn` (including `HyperboloidGyroBatchNorm`, `HyperboloidGyroRMSNorm`, `PoincareBatchNorm2D`, `PoincareGyroRMSNorm`, `HyperPPFeatureScaling`, `poincare_relu`, `poincare_leaky_relu`, `poincare_tanh`, `poincare_midpoint`, `poincare_weighted_midpoint`, `spatial_to_hyperboloid`, `extract_patches`, `focus_transform`, `hope`, `hope_rotate_space`, `build_spacelike_V`, `busemann_fc_poincare_output`, `sinh_lift_to_hyperboloid`, `frechet_variance`, `hcat_ambient_dim`, and `moe_sequence_balance_loss`).

### Manifolds

| 1.7 | 2.0 | Notes |
|---|---|---|
| `Hyperboloid.create_origin` | `Hyperboloid.origin` | `dim` is now ambient (`+1`) and keyword-only; `origin(c, *, dim)` exists on every manifold |
| `ProperVelocity.create_origin` | `ProperVelocity.origin` | `dim` is keyword-only |
| `Hyperboloid.sqdist` | `Hyperboloid.lorentzian_sqdist` | `Hyperboloid.sqdist` now computes the squared geodesic distance `d(x, y)²` |

### Hyperboloid layers (`hyperbolix.nn`)

| 1.7 (`hyperbolix.nn_layers`) | 2.0 (`hyperbolix.nn`) |
|---|---|
| `FGGConv2D` | `HyperboloidFGGConv2D` |
| `FGGLinear` | `HyperboloidFGGLinear` |
| `FGGLorentzMLR` | `HyperboloidFGGMLR` |
| `FGGMeanOnlyBatchNorm` | `HyperboloidFGGBatchNorm` |
| `HRCBatchNorm` | `HyperboloidHRCBatchNorm` |
| `HRCDropout` | `HyperboloidHRCDropout` |
| `HRCLayerNorm` | `HyperboloidHRCLayerNorm` |
| `HRCRMSNorm` | `HyperboloidHRCRMSNorm` |
| `HTCLinear` | `HyperboloidHTCLinear` |
| `HypConv2DHyperboloid` | `HyperboloidFHCNNConv2D` |
| `HypConv2DHyperboloidFHNN` | `HyperboloidFHNNConv2D` |
| `HypConv2DHyperboloidILNN` | `HyperboloidILNNConv2D` |
| `HypLinearHyperboloidBusemann` | `HyperboloidBusemannLinear` |
| `HypLinearHyperboloidFHCNN` | `HyperboloidFHCNNLinear` |
| `HypLinearHyperboloidFHNN` | `HyperboloidFHNNLinear` |
| `HypLinearHyperboloidPLFC` | `HyperboloidPLFCLinear` |
| `HypRegressionHyperboloid` | `HyperboloidFHCNNMLR` |
| `HypRegressionHyperboloidBusemann` | `HyperboloidBusemannMLR` |
| `HyperbolicFullAttention` | `HyperboloidFullAttention` |
| `HyperbolicLinearAttention` | `HyperboloidLinearAttention` |
| `HyperbolicRoPE` | `HyperboloidRoPE` |
| `HyperbolicSoftmaxAttention` | `HyperboloidSoftmaxAttention` |
| `HypformerPositionalEncoding` | `HyperboloidPositionalEncoding` |
| `LorentzConv2D` | `HyperboloidHRCConv2D` |
| `LorentzEmbedding` | `HyperboloidEmbedding` |
| `LorentzMLA` | `HyperboloidMLA` |
| `LorentzMoE` | `HyperboloidMoE` |
| `LorentzMoEGate` | `HyperboloidMoEGate` |
| `LorentzResidual` | `HyperboloidResidual` |
| `LorentzSwiGLU` | `HyperboloidSwiGLU` |

### Poincaré and proper velocity layers (`hyperbolix.nn`)

| 1.7 (`hyperbolix.nn_layers`) | 2.0 (`hyperbolix.nn`) |
|---|---|
| `HypConv2DPoincare` | `PoincarePPConv2D` |
| `HypLinearPoincare` | `PoincareGaneaLinear` |
| `HypLinearPoincareBusemann` | `PoincareBusemannLinear` |
| `HypLinearPoincarePP` | `PoincarePPLinear` |
| `HypRegressionPoincare` | `PoincareGaneaMLR` |
| `HypRegressionPoincareBusemann` | `PoincareBusemannMLR` |
| `HypRegressionPoincarePP` | `PoincarePPMLR` |
| `HypVQEmbeddingPoincare` | `PoincareVQEmbedding` |
| `HypVQMLRPoincare` | `PoincareVQMLR` |
| `HypConv2DPV` | `PVConv2D` |
| `HypLinearPV` | `PVLinear` |
| `HypRegressionPV` | `PVMLR` |
| `ProperVelocityGyroBatchNorm` | `PVGyroBatchNorm` |
| `ProperVelocityGyroRMSNorm` | `PVGyroRMSNorm` |

### Hyperboloid functions and activations (`hyperbolix.nn`)

| 1.7 (`hyperbolix.nn_layers`) | 2.0 (`hyperbolix.nn`) |
|---|---|
| `hrc` | `hyperboloid_hrc` |
| `htc` | `hyperboloid_htc` |
| `hyp_relu`, `hrc_relu` | `hyperboloid_relu` |
| `hyp_gelu`, `hrc_gelu` | `hyperboloid_gelu` |
| `hyp_swish`, `hrc_swish` | `hyperboloid_swish` |
| `hyp_tanh`, `hrc_tanh` | `hyperboloid_tanh` |
| `hyp_leaky_relu`, `hrc_leaky_relu` | `hyperboloid_leaky_relu` |
| `hyp_avg_pool2d` | `hyperboloid_avg_pool2d` |
| `hyp_flatten2d` | `hyperboloid_flatten2d` |
| `lorentz_embedding_init` | `hyperboloid_embedding_init` |
| `lorentz_midpoint` | `hyperboloid_midpoint` |
| `lorentz_residual` | `hyperboloid_residual` |
| `lorentz_scale` | `hyperboloid_scale` |

## Keyword-only constructors and positional order changes

Layer calls follow `layer(x, c, *, ...)`. The only layer calls with a different positional prefix are `HyperboloidResidual(x, y, c, *, weight=None)`, `HyperboloidRoPE(x, positions, c)`, `HyperboloidEmbedding(ids, c)`, `HyperboloidMoEGate(x)`, and `PoincareVQEmbedding.ema_update(z, indices, c, *, reset_key=None)`.

The callables below changed their positional order or made positional arguments keyword-only:

| Callable (2.0) | 1.7 signature | 2.0 signature |
|---|---|---|
| `HyperboloidSwiGLU.__call__` | `(x_NA, c_expert, c=1.0)` | `(x, c, *, c_expert)` |
| `hyperboloid_residual` | `(x, y, w_y, c, eps=1e-7)` | `(x, y, c, *, w_y, eps=1e-7)` |
| `hyperboloid_scale` | `(m, gamma, c, eps=1e-7)` | `(m, c, *, gamma, eps=1e-7)` |
| `hyperboloid_embedding_init` | `(key, num_embeddings, features, c, *, radius=1.0, dtype=...)` | `(key, c, *, num_embeddings, dim, radius=1.0, dtype=...)` |
| `extract_patches` | `(x, kernel_size, stride, padding, pad_mode="edge", c=None)` | `(x, c, *, kernel_size, stride, padding, pad_mode="origin")` |
| `hcat_ambient_dim` | `(in_channels, kernel_size)` | `(*, in_channels, kernel_size)` |
| `focus_transform` | `(x_D, temperature, power, eps=1e-7)` | `(x, *, temperature, power, eps=1e-7)` |
| `busemann_fc_poincare_output` | `(u_BO, c, v_max)` | `(u, c, *, v_max)` |
| `sinh_lift_to_hyperboloid` | `(spatial_BO, c, v_max, eps=1e-7)` | `(spatial, c, *, v_max, eps=1e-7)` |
| `spatial_to_hyperboloid` | `(spatial, c_in, c_out, eps=1e-7)` | `(spatial, c, *, c_out=None, eps=1e-7)` |
| `hyperboloid_hrc` / `hyperboloid_htc` | `(x, f_r/f_t, c_in, c_out, eps=1e-7, ...)` | `(x, f, c, *, c_out=None, eps=1e-7, ...)` |
| `hope` | `(z, positions, c=1.0, base=10000.0, eps=1e-7)` | `(z, positions, c, *, base=10000.0, eps=1e-7)` |
| `hope_rotate_space` | `(x_space, positions, base=10000.0)` | `(x_space, positions, *, base=10000.0)` |
| `hyperboloid_leaky_relu` / `poincare_leaky_relu` | `(x, c, negative_slope=0.01, ...)` | `(x, c, *, negative_slope=0.01, ...)` |
| `Manifold.origin` | `create_origin(c, dim)` / `ProductManifold.origin(c)` | `origin(c, *, dim)` |
| `uniform_poincare.sample` | `(key, n, c, R, sample_shape=(), center=None, dtype=None, manifold_module=None)` | `(key, c, *, dim, radius, sample_shape=(), center=None, dtype=None)` |
| `uniform_poincare.log_prob` | `(x, c, R, center=None, manifold_module=None)` | `(x, c, *, radius, center=None)` |
| `uniform_poincare.volume` | `(c, n, R, dtype=None)` | `(c, *, dim, radius, dtype=None)` |
| `wrapped_normal_*.sample` | `(key, mu, sigma=None, c=None, ...)` | `(key, mu, c, *, scale=None, cov=None, sample_shape=(), dtype=None)` |
| `wrapped_normal_*.log_prob` | `(z, mu, sigma=None, c=None, ...)` | `(z, mu, c, *, scale=None, cov=None)` |
| `riemannian_adam` / `riemannian_sgd` | `(learning_rate, beta1=..., ...)` / `(learning_rate, momentum=0.0, ...)` | `(learning_rate, *, beta1=..., ...)` / `(learning_rate, *, momentum=0.0, ...)` |
| `compute_hyperbolic_delta` | `(distmat, version="average")` | `(distmat, *, version="average")` |
| `get_delta` | `(points, manifold_module, c, version_idx=0, sample_size=1500, version="average", key=None)` | `(points, manifold, c, *, sample_size=1500, version="average", key=None)` |
| `CoSNE` / `HoroPCA` | `(manifold, n_components=..., ...)` | `(manifold, *, n_components=..., ...)` |

## Renamed and removed arguments

| 1.7 argument | 2.0 argument | Where |
|---|---|---|
| `manifold_module` | removed (pass `dtype=` on layers if needed; layers no longer expose a `.manifold` attribute) | All layers, `poincare_{relu,leaky_relu,tanh}`, `hyperboloid_flatten2d`, `uniform_poincare.{sample,log_prob}`, `wrapped_normal_*.{sample,log_prob}` |
| `manifold` | removed | `poincare_midpoint`, `poincare_weighted_midpoint` |
| `manifold_module` | `manifold` | `compute_pairwise_distances`, `get_delta` |
| `c` (on manifold constructor) | removed | `HalfSpace`, `Hyperboloid`, `Klein`, `Poincare`, `ProperVelocity`, `Stereographic` |
| 4-tuple `(Cls, dim, count, c)` | 3-tuple `(Cls, dim, count)` | `ProductManifold.from_signature` |
| `curvature` | `c` (init arg and `ManifoldParam.c` attribute) | `PoincareGaneaLinear`, `PoincareGaneaMLR`, `ManifoldParam`, `mark_manifold_param` |
| `c_in` | `c` | `HyperboloidHTCLinear`, `HyperboloidHRC{Batch,Layer,RMS}Norm`, `HyperboloidHRCDropout`, `HyperboloidFGGBatchNorm`, `Hyperboloid{Full,Linear,Softmax}Attention`, `hyperboloid_hrc`, `hyperboloid_htc`, `hyperboloid_*` activations (from `hrc_*`), `spatial_to_hyperboloid` |
| `c_out` (call arg) | `c` | `HyperboloidEmbedding.__call__` |
| `in_features`, `out_features` | `in_dim`, `out_dim` | `HyperboloidHTCLinear`, `HyperboloidFGGLinear`, `Hyperboloid{Full,Linear,Softmax}Attention` |
| `in_features`, `num_classes` | `in_dim`, `out_dim` | `HyperboloidFGGMLR` |
| `in_features`, `out_features` | `dim` (single ambient width) | `HyperboloidPositionalEncoding` (`dim = in_features = out_features + 1`) |
| `num_features` | `dim` | `HyperboloidFGGBatchNorm`, `HyperboloidHRC{Batch,Layer,RMS}Norm`, `HyperboloidGyro{Batch,RMS}Norm`, `PoincareBatchNorm2D`, `PoincareGyroRMSNorm`, `PVGyro{Batch,RMS}Norm` |
| `features` | `dim` | `HyperboloidEmbedding`, `hyperboloid_embedding_init` |
| `code_dim` | `dim` | `PoincareVQEmbedding`, `PoincareVQMLR` |
| `reset_params` | `init` | `HyperboloidFGGLinear`, `HyperboloidFGGConv2D`, `HyperboloidFGGMLR`, `HyperboloidFHCNNConv2D` |
| `id_init` | `init` | `PoincarePPConv2D` (`id_init=True` → `init="identity"`, `id_init=False` → `init="fan_in"`) |
| `init_bound` | `init_scale` | `HyperboloidHTCLinear`, `Hyperboloid{Full,Linear,Softmax}Attention`, `HyperboloidMLA`, `HyperboloidMoE`, `HyperboloidSwiGLU`, `HyperboloidPositionalEncoding` |
| `kernel_init_std` | `init_scale` | `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, `PVLinear`, `PVConv2D` |
| `init_scale` (sigmoid scale) | `init_sigmoid_scale` | `HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear`, `HyperboloidFHNNConv2D` |
| `gain` | `init_gain` | `HyperboloidFGGLinear`, `HyperboloidFGGConv2D` |
| `inner_activation` | `activation` | `PVLinear`, `PVConv2D` |
| `epsilon` | `position_weight` | `HyperboloidPositionalEncoding` |
| `epsilon`, `rms_epsilon`, `eps` (norms) | `norm_eps` | `HyperboloidHRC{Batch,Layer,RMS}Norm`, `HyperboloidMLA`, `HyperboloidGyro{Batch,RMS}Norm`, `PoincareBatchNorm2D`, `PoincareGyroRMSNorm`, `PVGyro{Batch,RMS}Norm` (gyro norms also replace `**kwargs` with explicit keywords) |
| `min_enorm` | `eps` | `Hyperboloid.compute_mlr`, `Poincare.compute_mlr_pp`, `ProperVelocity.compute_mlr` |
| `eps` (midpoints) | removed | `poincare_midpoint`, `poincare_weighted_midpoint` |
| `form` | `centroid_form` | `hyperboloid_midpoint`, `poincare_weighted_midpoint` |
| `f_r`, `f_t` | `f` | `hyperboloid_hrc`, `hyperboloid_htc` |
| `update_running_mean` | `update_running_stats` | `HyperboloidFGGBatchNorm.__call__` (and available on all five batch norms; `HyperboloidHRCBatchNorm` also gains constructor `use_running_average=False`) |
| `out_dtype` | removed (`dtype` sets both compute and output dtype) | `PoincareVQEmbedding`, `PoincareVQMLR` |
| `max_seq_len` | removed | `HyperboloidRoPE` |
| `sigma` | removed (pass `scale=` or `cov=`) | `wrapped_normal_hyperboloid`, `wrapped_normal_poincare` |
| `n`, `R` | `dim`, `radius` | `uniform_poincare.{sample,volume}`; `R` → `radius` on `uniform_poincare.log_prob` |
| `version_idx` | removed (`smoothed: bool = False` on Hyperboloid) | All manifold `dist`/`dist_0`, `horo_projection`, `compute_pairwise_distances`, `get_delta` |
| `x_BAi`, `x_BSA`, `x_NA`, `x_NC`, `x_BD`, `x_BHWC`, `z` (RoPE), `x_D` | `x` | Call-time input keyword on `HyperboloidFGGLinear`, `HyperboloidFGGMLR`, MLA, `HyperboloidMoEGate`, SwiGLU, VQ, `HyperPPFeatureScaling`, `PoincareBatchNorm2D`, `HyperboloidRoPE`, `poincare_midpoint`, `focus_transform` |
| `points_MC`/`weights_NM`, `z_NC`/`indices_N`, `U_IO`/`b_O`, `u_BO`, `spatial_BO` | `points`/`weights`, `z`/`indices`, `U`/`b`, `u`, `spatial` | `poincare_weighted_midpoint`, `PoincareVQEmbedding.ema_update`, `build_spacelike_V`, `busemann_fc_poincare_output`, `sinh_lift_to_hyperboloid` |

## Dimensions that are ambient now

On the hyperboloid, a point of spatial dimension `d` has ambient shape `(..., d + 1)`, time
coordinate first. The eight groups below shifted by `+1`:

| 1.7 callable | 1.7 argument (spatial `d`) | 2.0 callable | 2.0 argument (ambient `d + 1`) |
|---|---|---|---|
| `HTCLinear` | `out_features` | `HyperboloidHTCLinear` | `out_dim = out_features + 1` (`in_dim` was already ambient) |
| `Hyperbolic{Full,Linear,Softmax}Attention` | `out_features` | `Hyperboloid{Full,Linear,Softmax}Attention` | `out_dim = out_features + 1` (`in_dim` was already ambient) |
| `HRC{Batch,Layer,RMS}Norm` | `num_features` | `HyperboloidHRC{Batch,Layer,RMS}Norm` | `dim = num_features + 1` |
| `FGGMeanOnlyBatchNorm` | `num_features` | `HyperboloidFGGBatchNorm` | `dim = num_features + 1` |
| `HyperboloidGyro{Batch,RMS}Norm` | `num_features` | `HyperboloidGyro{Batch,RMS}Norm` | `dim = num_features + 1` |
| `HyperbolicRoPE` | `dim` (even `>= 2`) | `HyperboloidRoPE` | `dim = old_dim + 1` (odd `>= 3`) |
| `HypformerPositionalEncoding` | `in_features`, `out_features` | `HyperboloidPositionalEncoding` | `dim = in_features` (`= out_features + 1`) |
| `Hyperboloid.create_origin` | `dim` | `Hyperboloid.origin` | `dim = old_dim + 1` |

Every other Hyperboloid layer (`HyperboloidFGGLinear`, `HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear`, `HyperboloidPLFCLinear`, `HyperboloidBusemannLinear`, all `Hyperboloid*Conv2D` and `Hyperboloid*MLR`, `HyperboloidEmbedding`, `HyperboloidMLA`, `HyperboloidMoE`, `HyperboloidMoEGate`, `HyperboloidSwiGLU`) already took ambient input/output dimensions in 1.7 and does not shift.
Internal widths that do not appear on user-facing tensors (`kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim` in `HyperboloidMLA`, and `inter_dim` in `HyperboloidMoE` / `HyperboloidSwiGLU`) keep their 1.7 spatial meanings.

### Before and after example

```python
# 1.7 (spatial dim d = 64, ambient dim d + 1 = 65)
from flax import nnx
from hyperbolix.manifolds import Hyperboloid, Poincare
from hyperbolix.nn_layers import (
    HTCLinear,
    HRCLayerNorm,
    HyperbolicFullAttention,
    HyperbolicRoPE,
    HypformerPositionalEncoding,
    HypRegressionPoincarePP,
    hrc_leaky_relu,
)

hyp = Hyperboloid(c=1.0)
origin = hyp.create_origin(1.0, 64)                      # shape (65,)
lin = HTCLinear(65, 64, rngs=rngs)                       # in ambient, out spatial
norm = HRCLayerNorm(64, rngs=rngs)                       # spatial
attn = HyperbolicFullAttention(65, 64, num_heads=4, rngs=rngs)
rope = HyperbolicRoPE(64, max_seq_len=512)               # spatial
pos = HypformerPositionalEncoding(65, 64, epsilon=0.5, rngs=rngs)
head = HypRegressionPoincarePP(Poincare(), 64, 10, rngs=rngs)

h = norm(lin(x))                                         # c defaulted to 1.0
h = hrc_leaky_relu(h, 1.0, 1.0, 0.2)
h = pos(h)
h = rope(h, positions)
h = attn(h)                                              # causal defaulted to False
```

```python
# 2.0 (ambient dim 65 everywhere on the hyperboloid)
from flax import nnx
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import (
    HyperboloidHTCLinear,
    HyperboloidHRCLayerNorm,
    HyperboloidFullAttention,
    HyperboloidRoPE,
    HyperboloidPositionalEncoding,
    PoincarePPMLR,
    hyperboloid_leaky_relu,
)

c = 1.0
hyp = Hyperboloid()
origin = hyp.origin(c, dim=65)                           # shape (65,)
lin = HyperboloidHTCLinear(in_dim=65, out_dim=65, rngs=rngs)
norm = HyperboloidHRCLayerNorm(dim=65, rngs=rngs)
attn = HyperboloidFullAttention(in_dim=65, out_dim=65, num_heads=4, rngs=rngs)
rope = HyperboloidRoPE(dim=65)
pos = HyperboloidPositionalEncoding(dim=65, position_weight=0.5, rngs=rngs)
head = PoincarePPMLR(in_dim=64, out_dim=10, input_space="manifold", rngs=rngs)

h = norm(lin(x, c), c)
h = hyperboloid_leaky_relu(h, c, negative_slope=0.2)
h = pos(h, c)
h = rope(h, positions, c)
h = attn(h, c, causal=False)
```

## Arguments that lost their default

Each argument below is required in 2.0. Pass the 1.7 default in the right column to keep the behaviour of an existing call site.

| 2.0 callable | Argument | 1.7 default |
|---|---|---|
| Every layer `__call__` (except `HyperboloidMoEGate`), `PoincareVQEmbedding.ema_update`, `hope`, `Hyperboloid.hcat`, `Hyperboloid.log_radius_concat` | `c` | `1.0` |
| Every `Euclidean` method (`dist`, `dist_0`, `expmap`, `logmap`, `proj`, `addition`, `ptransp`, etc.) | `c` | `0.0` |
| `HyperboloidEmbedding`, `PoincareGaneaLinear`, `PoincareGaneaMLR` constructors | `c` | `1.0` (was `curvature=1.0` on Ganea layers) |
| `extract_patches` | `c` | `None` |
| `wrapped_normal_hyperboloid.{sample,log_prob}`, `wrapped_normal_poincare.{sample,log_prob}` | `c` | `None` (read `manifold_module.c`) |
| `LearnableCurvature` | `init_c` | `1.0` |
| `PoincarePPConv2D` | `input_space` | `"tangent"` |
| All other layers taking `input_space` (`Hyperboloid{FHCNN,FHNN,PLFC,Busemann}Linear`, `Hyperboloid{FHCNN,FHNN,ILNN}Conv2D`, `Hyperboloid{FHCNN,Busemann}MLR`, `Poincare{PP,Busemann,Ganea}Linear`, `Poincare{PP,Busemann,Ganea}MLR`, `PVLinear`, `PVConv2D`, `PVMLR`) | `input_space` | `"manifold"` |
| `Hyperboloid{Full,Linear,Softmax}Attention` | `num_heads` | `1` |
| `Hyperboloid{Full,Linear,Softmax}Attention.__call__` | `causal` | `False` |
| `HyperboloidMLA.__call__` | `causal` | `True` |
| `ProductManifold.origin` (and every `Manifold.origin`) | `dim` | no `dim` on `ProductManifold.origin` (pass `dim=product.total_dim`) |

## Changed defaults and behaviour

| Area / callable | 2.0 default or behaviour | How to restore 1.7 behaviour |
|---|---|---|
| All layers (`dtype`) | `dtype=None` computes and outputs in the input's dtype (matching `HyperboloidHRCConv2D` in 1.7) | Pass `dtype=manifold.dtype` (or `dtype=jnp.float32`) when 1.7 used a manifold dtype different from the input |
| `PoincareVQEmbedding`, `PoincareVQMLR` | `dtype` sets both compute and output dtype; initial codebook projection runs in `param_dtype` (at least float32) | Pass `dtype=manifold.dtype` and cast `output.quantized.astype(jnp.float32)` if downstream code expects float32 |
| `HyperboloidFGGLinear`, `HyperboloidFGGConv2D` | `init_gain=None` picks `1.0` with `activation=None` and `sqrt(2)` with `jax.nn.relu` under `init="fan_out"` without weight norm, and raises `ValueError` for any other activation. In `HyperboloidFGGConv2D` both gains are divided by the square root of the kernel area | Pass `init_gain=1.0` |
| `PoincarePPLinear` | `init="row_norm"` (rows of norm `0.5`) | Pass `init="fan_in"` (`N(0, 1 / in_dim)`) |
| `HyperboloidPLFCLinear` | `init="row_norm"` (rows of norm `1.0`) | Pass `init="reference", init_scale=0.02` (`N(0, 0.02^2)`) |
| `HyperboloidFHCNNLinear` | For `normalize=False`, `init=None` selects `"fan_out"` with uniform bound `sqrt(3 / (out_dim - 1))` (`normalize=True` keeps `"reference"`); `out_dim < 2` raises `ValueError`; `init_scale` renamed to `init_sigmoid_scale` | Pass `init="reference"` (`U(-0.02, 0.02)`) and `init_sigmoid_scale=...` for the sigmoid `scale` (default `2.3`) |
| `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D`, `extract_patches` | `pad_mode="origin"` (same default as `HyperboloidFGGConv2D` and `HyperboloidILNNConv2D`) | Pass `pad_mode="edge"` |
| `HyperboloidFHNNLinear`, `HyperboloidFHNNConv2D` | `deterministic=False` | Pass `deterministic=True` (or call `model.eval()`) |
| `HyperboloidFHNNConv2D(activation=...)` | Runs the native convolution path, which needs an elementwise `activation`; raises `ValueError` for common functions that are not, but cannot detect every one | Pass an elementwise activation, or apply a non-elementwise function after the layer |
| `Hyperboloid.sqdist` | Returns the squared geodesic distance `d(x, y)²` | Call `Hyperboloid.lorentzian_sqdist(x, y, c)` for 1.7's squared Lorentzian distance |
| `Hyperboloid.sqdist`, `Hyperboloid.lorentzian_sqdist` | At a coincident pair the Hessian is twice the metric; 1.7's `sqdist` had a zero Hessian there. `dist(x, y, c) ** 2` still has a zero Hessian there | No action needed; for second derivatives at coincident points use `sqdist`, not `dist(x, y, c) ** 2` |
| `Hyperboloid.busemann`, `HyperboloidBusemannMLR` and `HyperboloidBusemannLinear` with `input_space="manifold"`, `horo_projection` with one component | The Busemann argument is computed in chord form. For points on the sheet of the call's `c`, float32 values move at rounding level at small radius and become more accurate far out near a class direction. For a stored point off that sheet, the gradient in the ambient point and in `c` differs from 1.7's | No argument restores the 1.7 form; pass points on the sheet (`proj(x, c)`) to compare with 1.7 |
| `Hyperboloid.dist`, `Hyperboloid.sqdist`, `Hyperboloid.lorentzian_sqdist` | Rebuild each time coordinate from the spatial part: a finite stored time coordinate off the sheet no longer changes the result, and the gradient in it is 0 | Pass points on the sheet (`proj(x, c)`) to compare with 1.7 |
| `ProductManifold` | A `Hyperboloid` factor with ambient `dim=1` raises `ValueError`; every factor must share the product's `dtype` | Use ambient `dim >= 2` for Hyperboloid factors and construct factors with the same `dtype` |
| `HyperboloidEmbedding.__call__(ids, c)` | Scales the lookup table by `sqrt(c_table / c)`; a traced `c` (such as `LearnableCurvature`) receives a gradient even at `c == c_table` | Pass the table's Python float `emb.c` to return the stored rows unchanged with no gradient into `c` |
| `wrapped_normal_*.log_prob` | Computes and returns in `z.dtype` (`mu`, `c`, and noise parameters cast to `z.dtype`) | Cast `z` to the desired compute dtype before calling |
| `wrapped_normal_*.sample` | Computes in `dtype` if given, else `mu.dtype` | Pass `dtype=manifold.dtype` when 1.7 used a different manifold dtype |
| `uniform_poincare.sample` | Computes in `dtype` if given, else `center.dtype`, else JAX's default float dtype (`float64` with `jax_enable_x64`, else `float32`) | Pass `dtype=jnp.float64` (or `manifold.dtype`) explicitly |
| Functions without `manifold_module` (`poincare_{relu,leaky_relu,tanh}`, `poincare_midpoint`, `poincare_weighted_midpoint`, `hyperboloid_flatten2d`) | Compute in the input array's dtype | Cast the input array to the target dtype before calling |
| `focus_transform` | Returns `x.dtype` even if `temperature` has another dtype | Cast `x` if higher precision is required |
| `HyperboloidGyroRMSNorm` | A non-finite time coordinate produces a NaN row (was a finite point in 1.7) | Ensure inputs are finite on the sheet before normalizing |
| `PoincareGaneaLinear`, `PoincareGaneaMLR`, `HyperboloidEmbedding` | The `ManifoldParam` tags use `Poincare` / `Hyperboloid` in `jnp.promote_types(param_dtype, jnp.float32)` | No action needed unless inspecting `.manifold.dtype` with half-precision `param_dtype` |
| `compute_hyperbolic_delta`, `get_delta` | `version="smallest"` (which returned the maximum δ) is renamed `"max"`; any other value than `"average"` or `"max"` raises `ValueError` | Pass `"max"` for `"smallest"` |

## Removed variants and what to use instead

| Removed in 2.0 | Use instead |
|---|---|
| `version_idx` and `VERSION_*` constants (`VERSION_MOBIUS_DIRECT`, `VERSION_MOBIUS`, `VERSION_METRIC_TENSOR`, `VERSION_DEFAULT`, `VERSION_SMOOTHENED`) | Omit `version_idx`. For `Hyperboloid.dist`, `Hyperboloid.dist_0`, and `horo_projection`, pass `smoothed=True` in place of `VERSION_SMOOTHENED` (`1`). `compute_pairwise_distances` and `get_delta` always call `manifold.dist(x, y, c)`. |
| `Poincare.apollonian_dist` | `Poincare.dist` or `Poincare.busemann` |
| `HyperboloidFHCNNConv2D` `reset_params="uniform"` and `"default"` | `init="fan_in"` (the only scheme) |
| `Manifold.c` (all seven base models) and `ProductManifold.curvatures` | Pass `c` at every call; store a scalar or `LearnableCurvature` on your model if needed |
| `wrapped_normal_hyperboloid` / `wrapped_normal_poincare` `sigma=` | Pass `scale=` (standard deviations) or `cov=` (covariance matrix); note that draws differ from 1.7 `sigma=` |
| `HyperboloidRoPE` `max_seq_len=` | Omit `max_seq_len` (it was unused in 1.7) |
| `PoincareVQEmbedding` / `PoincareVQMLR` `out_dtype=` | Pass `dtype=` and cast `output.quantized` explicitly if a different output dtype is required |
| `poincare_midpoint` / `poincare_weighted_midpoint` `eps=` | Omit `eps`; 2.0 replaces only an all-zero weight row with the origin (equivalent to 1.7 `eps=0.0`) |
| `hrc_relu`, `hrc_gelu`, `hrc_swish`, `hrc_tanh`, `hrc_leaky_relu` | `hyperboloid_relu`, `hyperboloid_gelu`, `hyperboloid_swish`, `hyperboloid_tanh`, `hyperboloid_leaky_relu` with keyword-only `c_out=` |

## From 2.0 to 2.1: a custom manifold needs `sqdist`

2.1 adds the squared distance `sqdist(x, y, c)` to every manifold and to the `Manifold` protocol. Code
that uses the library's manifolds needs no change. A manifold class of your own that has no
`sqdist` still builds, and still works as a factor of a `ProductManifold`, until something asks for
the squared distance:

- `isinstance(m, Manifold)` is `False`;
- `frechet_variance` and `ProductManifold.sqdist` raise `AttributeError`.

Do not add `dist(x, y, c) ** 2`: its Hessian at two equal points is 0, where that of a squared
distance is twice the metric. If your `logmap` is smooth at `y = x`, the squared length of the
logarithmic map has the right value and derivatives:

```python
class MyManifold:
    ...  # your existing methods

    def sqdist(self, x, y, c):
        u = self.logmap(y, x, c)
        return self.tangent_inner(u, u, x, c)
```

## From 2.0 to 2.1: the time coordinate is rebuilt without `eps`

`spatial_to_hyperboloid` no longer floors the squared time coordinate `‖y_s‖² + 1/c` at `eps`,
and every function and layer that only passed `eps` on to it has lost the argument:
`spatial_to_hyperboloid`, `sinh_lift_to_hyperboloid`, `hyperboloid_hrc`, `hyperboloid_htc`,
`hyperboloid_residual`, `hyperboloid_scale`, `hyperboloid_avg_pool2d`, `hope`, the five
`hyperboloid_*` activations, and the constructors of `HyperboloidHTCLinear`,
`HyperboloidHRCConv2D`, `HyperboloidHRCDropout`, `HyperboloidHRCLayerNorm`,
`HyperboloidHRCRMSNorm`, `HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm`,
`HyperboloidSoftmaxAttention`, `HyperboloidSwiGLU`, `HyperboloidResidual`,
`HyperboloidPositionalEncoding` and `HyperboloidRoPE`. Passing `eps` to them raises `TypeError`;
remove it. `HyperboloidLinearAttention`, `HyperboloidFullAttention`, `HyperboloidMLA` and
`HyperboloidMoE` keep `eps`, which they use in the focus function or the midpoint.

## From 2.1 to 2.2: unused math utilities removed

2.2 removes five `hyperbolix.utils` (and `hyperbolix.utils.math_utils`) helpers that no manifold
or layer in the library uses:

| Removed in 2.2 | Use instead |
|---|---|
| `acosh` | `asinh` half-angle forms (`acosh(1 + 2t) = 2·asinh(√t)`), or `jnp.arccosh(jnp.where(x < 1 + 10 * eps, 1 + 10 * eps, x))` |
| `capped_exp` | `jnp.exp` (so a diverging parameter surfaces as a NaN loss) |
| `smooth_clamp`, `smooth_clamp_min`, `smooth_clamp_max` | Hard bounds (`jnp.where` / `jnp.clip`), or `LearnableCurvature` for bounded curvature parameters |
