# Normalization

The hyperbolic normalization layers. Which normalizer to use between which layers is in the
[layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

!!! note "Dimension convention and batch-norm call keywords"
    Every normalization layer takes `dim` equal to the input array's last axis: the ambient
    width `d + 1` on the Hyperboloid, and `d` on Poincaré and Proper Velocity. The five batch
    norms take `use_running_average` in the constructor, which `model.eval()` and
    `model.train()` toggle and a call can override. Their calls also take
    `update_running_stats=True`; pass `False` to normalize with the batch statistics without
    changing the running state.

## Poincaré Batch Normalization

`PoincareBatchNorm2D` takes and returns tangent vectors, like `PoincarePPConv2D`, and maps to the
ball internally for the Einstein midpoint, the Fréchet variance, parallel transport and the
variance rescaling. Use it between Poincaré convolution layers in the ResNet pattern
`conv → bn → relu → conv → bn → skip`. The midpoint and variance helpers are in
[Primitives](primitives.md).

!!! note "Differs from the reference"
    HELM's copy of van Spengler's batch norm allocates running buffers but never updates or reads them, where `PoincareBatchNorm2D` keeps running averages (`momentum=0.9`) and has a `use_running_average` evaluation mode.
    HELM's copy works on ball points, where `PoincareBatchNorm2D` takes and returns tangent vectors (`expmap_0` in, `logmap_0` out).
    The learned variance ratio goes through `safe_sqrt`, so its gradient is finite at `0`.

::: hyperbolix.nn.PoincareBatchNorm2D
    options:
      heading_level: 3

## Gyro Normalization (Hyperboloid, Proper Velocity & Poincaré)

These layers normalize manifold points directly with gyrovector operations (`addition`,
`scalar_mul`), with no round trip through the tangent space for the affine part. Batch
normalization exists for the Hyperboloid and Proper Velocity models; the per-sample RMSNorm
covers all three models. All of them need `c > 0`.

`HyperboloidGyroBatchNorm` and `PVGyroBatchNorm` implement GyroBN (Chen et al., ICLR 2025 and
arXiv:2509.07115; Shi et al. 2026). They compute the batch mean as the closed-form Lorentz
centroid (`hyperboloid_midpoint`, on the exact hyperboloid lift for PV), center once with
`gyro_difference`, and read the batch variance and the scaling radius from one norm of the
centered spatial part. The variance is floored at `min_var=1e-2` (`min_var=0.0` disables the
floor), plus `norm_eps=1e-6`, and the running statistics use `momentum=0.9`.

`HyperboloidGyroRMSNorm`, `PVGyroRMSNorm` and `PoincareGyroRMSNorm` are the library's own
per-sample counterparts: they keep no running statistics, behave the same in training and
evaluation, and work at batch size 1. Each rescales a point's geodesic radius toward a learned
target `gamma` along its own ray, in one pass: `(gamma / (dist_0(x) + norm_eps)) ⊗ x`; `use_bias`
adds a gyro bias. On `HyperboloidGyroRMSNorm`, a non-finite time coordinate (`inf` or NaN) gives
an all-NaN output row rather than a finite point, and the gradients of the layer's parameters
are then NaN too, also when that row is masked out of the loss.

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

The HRC normalizers and dropout follow Hypformer's HRC pattern: they apply a Euclidean operation
to the spatial coordinates and rebuild the time coordinate, and `c_out` changes the curvature.
`HyperboloidHRCBatchNorm`, the library's own HRC component, wraps `nnx.BatchNorm` with
`momentum=0.99` and `norm_eps=1e-5`. `HyperboloidFGGBatchNorm` (Klis et al. 2026, Sec. 4.4)
centers by the mean only, through `hyperboloid_hrc`, keeps the running mean in at least float32
under `stop_gradient`, and pairs with `HyperboloidFGGLinear(use_weight_norm=True)`.

!!! note "Differs from the reference"
    `HyperboloidHRCRMSNorm` defaults to `norm_eps=1e-6` where HELM uses `1e-8`; `norm_eps=1e-8` matches HELM, as `HyperboloidMLA` passes it.
    It rebuilds the time coordinate without a floor, where HELM floors the squared time coordinate at `1e-4`; the two agree whenever `1/c >= 1e-4`.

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

`HyperPPFeatureScaling` runs in Euclidean space, after the last Euclidean layer and before
`expmap_0` to either manifold. It applies `nnx.RMSNorm(dim, use_scale=False)` (`epsilon=1e-6`), a
Lipschitz activation and a scaling by `1/sqrt(dim)`; an optional learned rescaling bounds the
output norm by `rho_max = atanh(alpha) / sqrt(c)`. See
[The Euclidean ↔ hyperbolic boundary](../../user-guide/nn-layers.md#the-euclidean-hyperbolic-boundary).

!!! note "Differs from the reference"
    In Cetin et al.'s code the RMSNorm is an optional encoder setting outside the scaling layer, while `HyperPPFeatureScaling` always applies `nnx.RMSNorm(dim, use_scale=False)` (`epsilon=1e-6`) inside the layer.
    Its optional learned-scale projection `nnx.Linear(dim, 1)` keeps Flax's default init (LeCun-normal kernel, zero bias), where Cetin et al.'s keeps PyTorch's.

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
