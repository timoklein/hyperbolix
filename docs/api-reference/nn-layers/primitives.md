# Primitives & Helpers

The functions on this page back the layers on the other pages: the HTC and HRC components of
the Hyperboloid, helpers that assemble and concatenate points, midpoints, residuals, and the
statistical reductions of the normalization layers.

## HTC / HRC components

The Hyperbolic Transformation Component (HTC) applies a Euclidean function to the full point;
the Hyperbolic Regularization Component (HRC) applies it to the spatial coordinates only and
then rebuilds the time coordinate. Both can change the curvature from `c` to `c_out`, and they
underpin `HyperboloidHTCLinear`, the `HyperboloidHRC*` norms and `HyperboloidHRCConv2D`.
`hyperboloid_htc(..., return_space=True)` returns only the spatial part, bit for bit
`hyperboloid_htc(...)[..., 1:]`, without computing the time coordinate;
`HyperboloidHTCLinear(return_space=True)` uses it to skip the time coordinate's zero cotangent in
the backward pass.

::: hyperbolix.nn.hyperboloid_htc
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_hrc
    options:
      heading_level: 3

## Point assembly & concatenation

These helpers build valid hyperboloid points from spatial or tangent data, and extract
convolution patches. `busemann_fc_poincare_output` is the Poincaré counterpart of
`sinh_lift_to_hyperboloid`: both clip `sqrt(c)·u` to `±v_max` and let non-finite scores through
as NaN, and `busemann_fc_poincare_output` does not form `‖ω‖²` before it projects with
`Poincare.proj`. `hcat_ambient_dim` gives the ambient width that HCat or LogCat produce over a
receptive field, which sizes the layer after a concatenating convolution.

::: hyperbolix.nn.spatial_to_hyperboloid
    options:
      heading_level: 3

::: hyperbolix.nn.sinh_lift_to_hyperboloid
    options:
      heading_level: 3

::: hyperbolix.nn.busemann_fc_poincare_output
    options:
      heading_level: 3

::: hyperbolix.nn.build_spacelike_V
    options:
      heading_level: 3

::: hyperbolix.nn.hcat_ambient_dim
    options:
      heading_level: 3

::: hyperbolix.nn.extract_patches
    options:
      heading_level: 3

## Midpoints & residuals

`hyperboloid_midpoint` defaults to the cancellation-free `"variance"` form.

!!! note "Differs from the reference"
    `hyperboloid_midpoint` floors `-c⟨h, h⟩` at `eps=1e-7` and returns NaN where negative weights leave no midpoint, where Hypformer floors `-⟨ave, ave⟩` at `1e-8` and HELM at `1e-6` (float32) or `1e-8` (float64), and it rebuilds the time coordinate from the spatial part, so outputs stay on the sheet at large radius.
    Where HELM's `LResNet` outputs `sqrt(c)·ave/denom` in every coordinate, `hyperboloid_residual` evaluates the normalizer with the cancellation-free haversine identity and rebuilds the time coordinate from the spatial part.
    HELM takes `abs` with a `1e-4` floor and returns a finite but wrong point when a negative weight makes the combination spacelike, where `hyperboloid_residual` returns NaN; keep `w_y >= 0`.

::: hyperbolix.nn.hyperboloid_midpoint
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_residual
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_scale
    options:
      heading_level: 3

## Attention focus transform

`focus_transform` returns the input's dtype even when `temperature` has a different dtype, and
gives the same float32 results with and without `jax_enable_x64`.

::: hyperbolix.nn.focus_transform
    options:
      heading_level: 3

## Poincaré statistics & midpoints

These reductions serve `PoincareBatchNorm2D` and the Poincaré VQ codebook. `frechet_variance`,
the mean of `manifold.sqdist` to a given mean, works on any manifold. In a point that equals the
mean its Hessian is `2·g/N`, with `g` the metric there, where the mean of `dist ** 2` has a zero
Hessian. `poincare_weighted_midpoint` is the weighted gyromidpoint of GGBall, the Poincaré
analogue of `hyperboloid_midpoint`. Only a row of total weight exactly `0` maps to the origin;
rows with a tiny positive total weight get the midpoint to float32 accuracy down to a total
weight of `1e-30`, in both forms, and there is no `eps` keyword.

The default `centroid_form="variance"` is exact far out; it builds an `(N, M, C)` deviation
tensor, in row blocks when the tensor is large. The opt-in `centroid_form="gemm"` uses matrix
products only and is cheaper for clouds at moderate radius, but past scaled radius about `8` its
float32 tail error and its second derivatives in the points degrade
([Midpoints, residuals and batch statistics](../../user-guide/numerical-stability/limits-by-layer.md#midpoints-residuals-and-batch-statistics)).

::: hyperbolix.nn.poincare_midpoint
    options:
      heading_level: 3

::: hyperbolix.nn.poincare_weighted_midpoint
    options:
      heading_level: 3

::: hyperbolix.nn.frechet_variance
    options:
      heading_level: 3

## Example

```python
import jax, jax.numpy as jnp
from hyperbolix.nn import hyperboloid_residual
from hyperbolix.manifolds import Hyperboloid

hyperboloid, c, d = Hyperboloid(), 1.0, 6
x = jax.random.normal(jax.random.PRNGKey(0), (8, d + 1))
y = jax.random.normal(jax.random.PRNGKey(1), (8, d + 1))
x = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x, c)
y = jax.vmap(hyperboloid.proj, in_axes=(0, None))(y, c)
result = hyperboloid_residual(x, y, c, w_y=0.3)  # weighted Lorentzian midpoint (skip connection)
print(result.shape)  # (8, 7)
```
