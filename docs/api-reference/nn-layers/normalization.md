# Normalization

All hyperbolic normalization layers. For **which** normalizer to use
between which layers, see the
[NN Layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

!!! note "Dimension convention and batch-norm call keywords"
    Every normalization layer takes `dim` equal to the input array's last axis:
    **ambient** `d + 1` on the Hyperboloid (`HyperboloidGyro*`, `HyperboloidHRC*`,
    `HyperboloidFGGBatchNorm`), and `d` on Poincaré and Proper Velocity.

    All five batch-norm layers (`PoincareBatchNorm2D`, `HyperboloidGyroBatchNorm`,
    `PVGyroBatchNorm`, `HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm`) accept
    `use_running_average` in the constructor (toggled by `model.eval()` /
    `model.train()` and overridable at call time) and call-time
    `update_running_stats=True` (pass `False` to normalize with the batch statistics
    without mutating running state).

## Poincaré Batch Normalization

`PoincareBatchNorm2D` operates in tangent space (matching `PoincarePPConv2D` I/O),
mapping to the manifold internally for the geometric operations (Einstein midpoint,
Fréchet variance, parallel transport, variance rescaling). Use between Poincaré conv
layers following the ResNet pattern `conv → bn → relu → conv → bn → skip`. The
midpoint and variance helpers live in [Primitives](primitives.md).

!!! note "Differs from the reference"
    Unlike HELM's copy of van Spengler's batch norm (which allocates running buffers without updating or reading them and operates on ball points directly), `PoincareBatchNorm2D` maintains running-mean/variance EMAs (`momentum=0.9`) with a `use_running_average` evaluation mode, uses tangent-space I/O (`expmap_0` in, `logmap_0` out), and wraps the learned variance ratio in `safe_sqrt` so its gradient is finite at `0`.

::: hyperbolix.nn.PoincareBatchNorm2D
    options:
      heading_level: 3

## Gyro Normalization (Hyperboloid, Proper Velocity & Poincaré)

Intrinsic normalization that operates **directly on manifold points via gyrovector
operations** (`addition`, `scalar_mul`) — no tangent-space round trip for the affine
part. Batch normalization is provided for the Lorentz/Hyperboloid and Proper Velocity
models (the Poincaré ball's batch normalizer is the tangent-space `PoincareBatchNorm2D`
above); the per-sample radial RMSNorm covers all three.

- **Gyrogroup Batch Normalization** (`HyperboloidGyroBatchNorm`, `PVGyroBatchNorm`) —
  implements GyroBN (Chen et al., ICLR 2024 / 2025; Shi et al. 2026). Both compute the
  batch mean with the closed-form Lorentz centroid (`hyperboloid_midpoint`, on the exact
  hyperboloid lift for PV), center once with `gyro_difference`, read the batch variance
  and scaling radius from one norm of the centered spatial part, floor the variance at
  `min_var=1e-2` (pass `min_var=0.0` to disable) plus `norm_eps=1e-6`, and track
  running statistics with `momentum=0.9`.
- **Gyro radial RMSNorm** (`HyperboloidGyroRMSNorm`, `PVGyroRMSNorm`,
  `PoincareGyroRMSNorm`) — library-original per-sample, batch-independent counterparts
  (no running statistics, identical in train and eval, valid at batch size 1). Each
  point's geodesic radius is rescaled toward a learned target `gamma` along its own ray
  in one pass (`(gamma / (dist_0(x) + norm_eps)) ⊗ x`), with optional gyro-bias
  (`use_bias`). On `HyperboloidGyroRMSNorm`, a non-finite time coordinate (`inf` or
  NaN) produces an all-NaN output row rather than a finite point.

::: hyperbolix.nn.HyperboloidGyroBatchNorm
    options:
      heading_level: 3

::: hyperbolix.nn.PVGyroBatchNorm
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidGyroRMSNorm
    options:
      heading_level: 3

::: hyperbolix.nn.PVGyroRMSNorm
    options:
      heading_level: 3

::: hyperbolix.nn.PoincareGyroRMSNorm
    options:
      heading_level: 3

## HRC Normalization & Dropout (Hyperboloid)

HRC-wrapped normalizers and dropout for the Hyperboloid (Hypformer). They apply a
Euclidean operation to the spatial coordinates and reconstruct the time coordinate,
with curvature-change support (`c_out`). `HyperboloidFGGBatchNorm` (Klis et al. 2026,
Sec. 4.4) performs mean-only centering via `hyperboloid_hrc` (keeping the EMA running
mean in at least float32 with `stop_gradient`) and pairs with
`HyperboloidFGGLinear(use_weight_norm=True)`.

!!! note "Differs from the reference"
    `HyperboloidHRCRMSNorm` defaults to `norm_eps=1e-6` rather than HELM's `1e-8` (pass `norm_eps=1e-8` to match HELM, as `HyperboloidMLA` does) and rebuilds time with `eps=1e-7` rather than HELM's `1e-4`. `HyperboloidHRCBatchNorm` is a library HRC component wrapping `nnx.BatchNorm` (`momentum=0.99`, `norm_eps=1e-5`).

::: hyperbolix.nn.HyperboloidHRCBatchNorm
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidHRCLayerNorm
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidHRCRMSNorm
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidHRCDropout
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidFGGBatchNorm
    options:
      heading_level: 3

## Euclidean input scaling (hybrid networks)

`HyperPPFeatureScaling` is **not** an on-manifold normalizer — it runs entirely in
Euclidean space, applied after the last Euclidean layer and *before* `expmap_0` to
either manifold. It always applies `nnx.RMSNorm(dim, use_scale=False)` (`epsilon=1e-6`),
followed by a Lipschitz activation, `1/sqrt(dim)` scaling, and optional learned
rescaling that bounds the output norm by `rho_max = atanh(alpha) / sqrt(c)`. See the
[boundary-pattern recipe](../../user-guide/nn-layers.md#the-euclidean-hyperbolic-boundary).

!!! note "Differs from the reference"
    Unlike Cetin et al.'s `FeatureScaling` (where RMSNorm is an opt-in encoder option outside the layer), `HyperPPFeatureScaling` always applies `nnx.RMSNorm(dim, use_scale=False)` (`epsilon=1e-6`) inside the layer. The optional learned-scale linear projection uses `nnx.Linear(dim, 1)` at Flax's default initialization (LeCun-normal kernel, zero bias) rather than PyTorch's `nn.Linear` default.

::: hyperbolix.nn.HyperPPFeatureScaling
    options:
      heading_level: 3

## Example

```python
import jax
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidGyroBatchNorm, HyperboloidGyroRMSNorm, PVGyroRMSNorm

c = 1.0
hyp = Hyperboloid()
bn = HyperboloidGyroBatchNorm(dim=17)  # ambient D + 1
rms = HyperboloidGyroRMSNorm(dim=17)
spatial = jax.random.normal(jax.random.PRNGKey(0), (8, 16)) * 0.2
x_amb = jax.vmap(hyp.expmap_0, in_axes=(0, None))(
    jax.vmap(hyp.embed_spatial_0)(spatial), c
)  # (8, 17)
h = bn(x_amb, c)  # training (running stats updated)
h = bn(x_amb, c, use_running_average=True)  # evaluation (frozen stats)
h = rms(x_amb, c)  # per-sample, batch-free

pv_rms = PVGyroRMSNorm(dim=16, use_bias=True)
h_pv = pv_rms(jax.random.normal(jax.random.PRNGKey(1), (8, 16)) * 0.2, c)  # (8, 16)
```
