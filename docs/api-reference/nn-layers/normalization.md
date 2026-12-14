# Normalization

All hyperbolic normalization layers. For which normalizer to use between which layers, see the
[NN Layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

!!! note "Dimension convention and batch-norm call keywords"
    Every normalization layer takes `dim` equal to the input array's last axis: the ambient
    width `d + 1` on the Hyperboloid (`HyperboloidGyro*`, `HyperboloidHRC*`,
    `HyperboloidFGGBatchNorm`), and `d` on Poincaré and Proper Velocity.

    The five batch-norm layers (`PoincareBatchNorm2D`, `HyperboloidGyroBatchNorm`,
    `PVGyroBatchNorm`, `HyperboloidHRCBatchNorm`, `HyperboloidFGGBatchNorm`) accept
    `use_running_average` in the constructor. `model.eval()` and `model.train()` toggle it, and a
    call can override it. At call time they also accept `update_running_stats=True`; pass `False`
    to normalize with the batch statistics without changing the running state.

## Poincaré Batch Normalization

`PoincareBatchNorm2D` takes and returns tangent vectors, like `PoincarePPConv2D`. It maps to the
manifold internally for the geometric operations: the Einstein midpoint, the Fréchet variance,
parallel transport and the variance rescaling. Use it between Poincaré convolution layers in the
ResNet pattern `conv → bn → relu → conv → bn → skip`. The midpoint and variance helpers are in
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
normalization exists for the Hyperboloid and Proper Velocity models; the Poincaré ball's batch
normalizer is the tangent-space `PoincareBatchNorm2D` above. The per-sample radial RMSNorm
covers all three models.

`HyperboloidGyroBatchNorm` and `PVGyroBatchNorm` implement GyroBN (Chen et al., ICLR 2025 and
arXiv:2509.07115; Shi et al. 2026). Both compute the batch mean as the closed-form Lorentz centroid
(`hyperboloid_midpoint`, on the exact hyperboloid lift for PV), and center once with
`gyro_difference`. They read the batch variance and the scaling radius from one norm of the
centered spatial part. The variance is floored at `min_var=1e-2` (`min_var=0.0` disables the
floor), plus `norm_eps=1e-6`. Running statistics are tracked with `momentum=0.9`.

`HyperboloidGyroRMSNorm`, `PVGyroRMSNorm` and `PoincareGyroRMSNorm` are the library's own
per-sample counterparts. They keep no running statistics, behave the same in training and
evaluation, and work at batch size 1. Each rescales a point's geodesic radius toward a learned
target `gamma` along its own ray, in one pass: `(gamma / (dist_0(x) + norm_eps)) ⊗ x`. `use_bias`
adds a gyro bias. On `HyperboloidGyroRMSNorm`, a non-finite time coordinate (`inf` or NaN) gives
an all-NaN output row rather than a finite point; the gradients of the layer's parameters are
then NaN too, also when that row is masked out of the loss.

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
`HyperboloidHRCBatchNorm` is the library's own HRC component: it wraps `nnx.BatchNorm`, with
`momentum=0.99` and `norm_eps=1e-5`. `HyperboloidFGGBatchNorm` (Klis et al. 2026, Sec. 4.4)
centers by the mean only, through `hyperboloid_hrc`. It keeps the running mean in at least
float32, under `stop_gradient`, and pairs with `HyperboloidFGGLinear(use_weight_norm=True)`.

!!! note "Differs from the reference"
    `HyperboloidHRCRMSNorm` defaults to `norm_eps=1e-6` where HELM uses `1e-8`; `norm_eps=1e-8` matches HELM, as `HyperboloidMLA` passes it.
    It rebuilds the time coordinate with the floor `eps=1e-7` where HELM's floor is `1e-4`; both act only when `1/c` is below the floor.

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

`HyperPPFeatureScaling` is not an on-manifold normalizer. It runs in Euclidean space, after the
last Euclidean layer and before `expmap_0` to either manifold. It always applies
`nnx.RMSNorm(dim, use_scale=False)` (`epsilon=1e-6`), then a Lipschitz activation, then a scaling
by `1/sqrt(dim)`. An optional learned rescaling bounds the output norm by
`rho_max = atanh(alpha) / sqrt(c)`. See the
[boundary-pattern recipe](../../user-guide/nn-layers.md#the-euclidean-hyperbolic-boundary).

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
