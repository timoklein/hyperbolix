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
(`c → c_out`) and underpin `HyperboloidHTCLinear`, the `HyperboloidHRC*` norms, and
`HyperboloidHRCConv2D`. `hyperboloid_htc(..., return_space=True)` returns only the
spatial part, bit for bit `hyperboloid_htc(...)[..., 1:]`, without computing the time
coordinate; `HyperboloidHTCLinear(return_space=True)` uses it to skip the time
coordinate's zero cotangent in the backward pass.

::: hyperbolix.nn.hyperboloid_htc
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_hrc
    options:
      heading_level: 3

## Point assembly & concatenation

Helpers that build valid hyperboloid points from spatial/tangent data and extract
convolution patches. `busemann_fc_poincare_output` is the Poincaré counterpart of
`sinh_lift_to_hyperboloid` — both clip `sqrt(c)·u` to `±v_max` while passing
non-finite scores through as NaN, and `busemann_fc_poincare_output` avoids forming
`‖ω‖²` before projecting with `Poincare.proj`. `hcat_ambient_dim` gives the ambient
width that HCat / LogCat produce over a receptive field, which sizes the layer that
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

!!! note "Differs from the reference"
    `hyperboloid_midpoint` floors `c|⟨h, h⟩|` at `eps=1e-7` (rather than Hypformer's `1e-8` or HELM's `1e-6` float32 / `1e-8` float64 on `-⟨ave, ave⟩`), defaults to the cancellation-free `"variance"` form, and rebuilds time from the spatial part so outputs stay on-sheet at large radius. Unlike HELM's `LResNet` (which takes `abs` with a `1e-4` floor and outputs `sqrt(c)·ave/denom` in every coordinate), `hyperboloid_residual` evaluates `sqrt(-c·mink)` via the cancellation-free haversine identity with no `abs` and no floor (giving NaN if `w_y < 0` makes `ave` spacelike) and rebuilds time from the spatial part. `hyperboloid_scale` (He et al. 2025) scales the spatial part by `gamma` and rebuilds time.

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

`focus_transform` returns the input's dtype even when `temperature` has a different
dtype, and gives the same float32 results with and without `jax_enable_x64`.

::: hyperbolix.nn.focus_transform
    options:
      heading_level: 3

## Poincaré statistics & midpoints

Reductions used by `PoincareBatchNorm2D` and the Poincaré VQ codebook. `frechet_variance`
is manifold-agnostic (mean squared geodesic distance); `poincare_weighted_midpoint`
is the GGBall weighted gyromidpoint (the Poincaré analog of `hyperboloid_midpoint`).
Only a row of total weight exactly `0` maps to the origin; rows with tiny positive
total weight compute the midpoint to float32 accuracy down to total weight `1e-30` in
both forms (there is no `eps` keyword). Its default `centroid_form="variance"` is
exact far out and builds an `(N, M, C)` deviation tensor (processed in row blocks when
large); the opt-in `centroid_form="gemm"` uses matrix products only and is cheaper for
clouds at moderate radius, but past scaled radius about `8` its float32 tail error and
second derivatives in the points degrade (see
[the batch mean](../../user-guide/numerical-stability/limits-by-layer.md#midpoints-residuals-and-batch-statistics)).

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
