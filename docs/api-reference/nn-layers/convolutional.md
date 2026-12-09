# Convolutional Layers

2D hyperbolic convolutions and pooling for the Hyperboloid, Poincaré, and Proper
Velocity models. For **which** conv to pick see the
[NN Layers guide](../../user-guide/nn-layers.md#convolutional).

!!! warning "Dimensional growth is internal, not in the output shape"
    `HypConv2DHyperboloid` / `HypConv2DHyperboloidFHNN` / `FGGConv2D`
    HCat-concatenate a `d+1`-ambient input over the `N`-pixel receptive field
    into a `(d×N)+1`-ambient intermediate, which the kernel projects down to
    `out_channels`. The output ambient width is always `out_channels`; a
    larger kernel costs parameters and compute, not output width.
    `LorentzConv2D` does no HCat, and its output is also `out_channels`.

## Hyperboloid

`HypConv2DHyperboloid` (the robust default) uses HCat patch concatenation + Lorentz FC
(Bdeir et al. 2023). Since 1.7.0 it, `HypConv2DHyperboloidFHNN` (without an `activation` and with
dropout inactive), `HypConv2DHyperboloidILNN` and `FGGConv2D` compute the same map without building
the patch tensor: a convolution of the spatial coordinates with the kernel's spatial rows plus each
patch's time coordinate, a window sum, times the kernel's time row. Values equal the patch
computation's to rounding; on an A100 they run in 0.21 to 0.31 of 1.6.0's forward time and 0.26 to
0.48 of its `value_and_grad` time (FGG, FHNN, ILNN; `HypConv2DHyperboloid` 0.25 to 0.31 and 0.24 to
0.29). Under `vmap` over 8 parameter sets the A100 ratios are 0.37 to 0.74, and on CPU the
`value_and_grad` under `vmap` is slower than in 1.6.0 (1.09 to 1.37×) while the forward is faster; see
the [changelog](../../changelog.md). `HypConv2DHyperboloidFHNN` with an activation or active dropout
keeps the patches, because both act on the concatenated point. It and `HypConv2DHyperboloidFHNN` pad `"SAME"` borders by replicating the
edge pixels (`pad_mode="edge"`, the default until 2.0) or with the origin (`pad_mode="origin"`).
`HypConv2DHyperboloidILNN` is the intrinsic Lorentz conv (Shi
et al. 2026): LogCat (log-radius-preserving concatenation) + PLFC, with origin
padding. `LorentzConv2D` is the HRC-based variant (Euclidean conv on the spatial part; faster,
lower accuracy — legacy/benchmarking).

::: hyperbolix.nn.HyperboloidFHCNNConv2D
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidFHNNConv2D
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidILNNConv2D
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidFGGConv2D
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidHRCConv2D
    options:
      heading_level: 3

## Poincaré

`HypConv2DPoincare` extracts patches, applies beta-concatenation (HNN++, Shimizu
et al. 2020) over the receptive field, then a `HypLinearPoincarePP` layer. The
concatenated `K²·C_in` patch is mapped to `C_out`. Input is tangent by default
(`input_space="manifold"` accepts ball points); output is always tangent vectors.

::: hyperbolix.nn.PoincarePPConv2D
    options:
      heading_level: 3

## Proper Velocity

`HypConv2DPV` (Chen et al. 2026, Sec 5.3). Because PV geometry is unconstrained
$\mathbb{R}^n$, patch concatenation coincides with Euclidean concatenation — **no
beta-scaling step**; the output width is `out_channels`. Outputs live on the PV manifold, so
Euclidean activations apply directly between conv layers.

::: hyperbolix.nn.PVConv2D
    options:
      heading_level: 3

## Pooling & flattening (conv → FC bridge)

Two ways to turn an `(B, H', W', C)` hyperboloid feature map into one point per
sample before a classification head. `hyp_avg_pool2d` averages the spatial parts over
the grid and keeps the width (`C` in → `C` out). `hyp_flatten2d` keeps every pixel by
LogCat-concatenating them, so the width grows to `H'·W'·(C−1) + 1`.

!!! warning "Do not flatten a feature map with a plain `reshape`"
    Concatenating `N = H'·W'` hyperboloid points without the LogCat digamma rescale
    inflates the flattened point's spatial radius by `≈ √(H'·W')` — the same
    dimension-widening bias `Hyperboloid.log_radius_concat` exists to correct inside
    `HypConv2DHyperboloidILNN`'s per-patch concat, but with `N` = the whole feature
    map instead of one 3×3 receptive field. Use `hyp_flatten2d`; see the
    [numerical-stability guide](../../user-guide/numerical-stability/limits-by-layer.md#convolutions-and-flattening).

::: hyperbolix.nn.hyperboloid_avg_pool2d
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_flatten2d
    options:
      heading_level: 3

## Example

```python
import jax, jax.numpy as jnp
from flax import nnx
from hyperbolix.nn import HyperboloidFHCNNConv2D
from hyperbolix.manifolds import Hyperboloid

conv = HyperboloidFHCNNConv2D(
    in_channels=17,
    out_channels=32,
    kernel_size=(3, 3),
    stride=(1, 1),
    rngs=nnx.Rngs(0),
    input_space="manifold",
    pad_mode="edge",
    dtype=jnp.float32,
)
x = jax.random.normal(jax.random.PRNGKey(1), (8, 28, 28, 16))
x_amb = jnp.concatenate([jnp.sqrt(jnp.sum(x**2, -1, keepdims=True) + 1.0), x], -1)  # (8,28,28,17)
output = conv(x_amb, 1.0)
print(output.shape)  # (8, 28, 28, 32) — output width is out_channels, independent of kernel size
```
