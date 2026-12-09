# Primitives & Helpers

Cross-cutting functions that back the layers on the other pages — the Hyperboloid
transformation/regularization components, point-assembly and concatenation helpers,
midpoints, residuals, and the statistical reductions used by normalization. They are
collected here (rather than scattered across consumer pages) so a given helper has one
documented home.

## HTC / HRC components

The Hyperbolic Transformation Component (HTC) applies a Euclidean function to the
**full** point; the Hyperbolic Regularization Component (HRC) applies it to the
**space** components only, then reconstructs time. Both support curvature changes
(`c_in → c_out`) and underpin `HTCLinear`, the `HRC*` norms, and `LorentzConv2D`.
`htc(..., return_space=True)` (since 1.7.0) returns only the spatial part, bit for bit
`htc(...)[..., 1:]`, without computing the time coordinate; `HTCLinear(return_space=True)` uses it,
which saves the backward pass the time coordinate's zero cotangent.

::: hyperbolix.nn.hyperboloid_htc
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_hrc
    options:
      heading_level: 3

## Point assembly & concatenation

Helpers that build valid hyperboloid points from spatial/tangent data and extract
convolution patches. `busemann_fc_poincare_output` is the Poincaré counterpart of
`sinh_lift_to_hyperboloid` — the same score → manifold-point output map, landing on the
ball instead of the hyperboloid. `hcat_ambient_dim` gives the ambient width that HCat /
LogCat produce over a receptive field, which is what you need to size the layer that
consumes a concatenating conv.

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

::: hyperbolix.nn.focus_transform
    options:
      heading_level: 3

## Poincaré statistics & midpoints

Reductions used by `PoincareBatchNorm2D` and the Poincaré VQ codebook. `frechet_variance`
is manifold-agnostic (mean squared geodesic distance); `poincare_weighted_midpoint`
is the GGBall weighted gyromidpoint (the Poincaré analog of `lorentz_midpoint`). Its default
`form="variance"` is accurate far out and builds an `(N, M, C)` deviation tensor; the opt-in
`form="gemm"` (since 1.7.0) needs only matrix products and is meant for clouds at moderate radius: past
scaled radius about 8 its float32 tail error and its second derivatives in the points are worse
(see [the batch mean](../../user-guide/numerical-stability/limits-by-layer.md#midpoints-residuals-and-batch-statistics)).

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
