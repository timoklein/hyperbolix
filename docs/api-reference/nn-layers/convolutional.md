# Convolutional Layers

2D hyperbolic convolutions and pooling for the Hyperboloid, Poincaré, and Proper
Velocity models. For **which** conv to pick see the
[NN Layers guide](../../user-guide/nn-layers.md#convolutional).

!!! warning "Dimensional growth is internal, not in the output shape"
    `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D`, `HyperboloidILNNConv2D`, and
    `HyperboloidFGGConv2D` combine a `d + 1`-ambient input over an `N`-pixel receptive
    field into a `(d·N) + 1`-ambient intermediate, which the kernel projects to
    `out_channels`. The output ambient width is always `out_channels`; a larger kernel
    changes parameter count and compute, not output width. `HyperboloidHRCConv2D`
    does no HCat and also outputs `out_channels`.

## Hyperboloid

`HyperboloidFHCNNConv2D` implements HCat patch concatenation + Lorentz FC (Bdeir et al.
2023). `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D` (when dropout is inactive),
`HyperboloidILNNConv2D`, and `HyperboloidFGGConv2D` compute the exact patch-concatenated
map natively without materializing the patch tensor: a convolution of the spatial
coordinates with the kernel's spatial columns plus each patch's time coordinate (a
window sum) times the kernel's time column.

- **`HyperboloidFHNNConv2D`** takes the native convolution path both without an
  activation and with an elementwise activation (`jax.nn.relu`, `jnp.tanh`, ...); the
  constructor checks that `activation` acts elementwise and raises `ValueError`
  otherwise (for functions of the whole point such as `hyperboloid_relu`, softmax, or
  normalization). When dropout is active (`dropout_rate` set and `deterministic=False`,
  the default), the layer keeps explicit patches so each HCat patch receives its own
  mask.
- **Border padding**: all four HCat/LogCat convolutions (`HyperboloidFHCNNConv2D`,
  `HyperboloidFHNNConv2D`, `HyperboloidILNNConv2D`, `HyperboloidFGGConv2D`) default to
  `pad_mode="origin"` for `"SAME"` padding (filling borders with the manifold origin)
  and accept `pad_mode="edge"` to replicate border pixels.
- **`HyperboloidILNNConv2D`** (Shi et al. 2026) combines LogCat
  (`Hyperboloid.log_radius_concat`, shrink factor `exp(½(ψ(d/2) - ψ(Nd/2)))`) with PLFC.
- **`HyperboloidHRCConv2D`** applies a Euclidean 2D convolution to the spatial
  coordinates and reconstructs time via `hyperboloid_hrc`.

!!! note "Differs from the reference"
    `HyperboloidFHCNNConv2D` draws its kernel from `N(0, 1/((C - 1)·k_h·k_w + 1))` with zero bias rather than Bdeir et al.'s `U(-s, s)` with `s = sqrt(2/((C - 1)·k_h·k_w))` (no switch back), omits the `LFC_normalize` flag, and rebuilds HCat time from spatial coordinates (`sqrt(1/c + Σ‖x_s‖²)`). `HyperboloidFHNNConv2D` inherits `HyperboloidFHNNLinear`'s time floor `1/sqrt(c) + eps`, `dropout_rate=None`, and `deterministic=False` defaults. All four HCat/LogCat convolutions default to `pad_mode="origin"` (matching Bdeir et al.'s origin border padding) and add `pad_mode="edge"`.

For `HyperboloidILNNConv2D` (Shi et al. 2026), Hyperbolix uses the shrinking LogCat factor `exp(½(ψ(d/2) - ψ(Nd/2)))` and defaults to fan-out normal std `sqrt(1/out_spatial)` (`init_scale=0.02` overrides). For `HyperboloidFGGConv2D` (Klis et al. 2026), Hyperbolix defaults to `init="fan_out"`, `init_bias=0.0`, and `init_gain=None` (pass `init="lorentz_kaiming", init_bias=0.5` for the paper's Kaiming init) and runs `x @ V` at `MATMUL_PRECISION` (`HIGHEST`).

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

`PoincarePPConv2D` extracts patches, applies beta-concatenation (HNN++, Shimizu
et al. 2020) over the receptive field, and applies a `PoincarePPLinear` projection. The
concatenated `K²·C_in` patch is mapped to `C_out`. Input is tangent by default
(`input_space="manifold"` accepts ball points); output is always tangent vectors.

!!! note "Differs from the reference"
    `PoincarePPConv2D` keeps HELM's `0.5·I` default (`init="identity"`) and adds `init="row_norm"` and `init="fan_in"` (`init="fan_in", init_scale=(2*C_in*K*K*C_out)**-0.5` restores HELM's random branch). Unlike HELM's copy of van Spengler's conv (which returns ball points and defaults to `padding=0` with a `stride > 1` output-size error), Hyperbolix returns tangent vectors in closed form and defaults to `padding="SAME"` (pass `padding="VALID"` for unpadded output).

::: hyperbolix.nn.PoincarePPConv2D
    options:
      heading_level: 3

## Proper Velocity

`PVConv2D` (Chen et al. 2026, Sec. 5.3) operates in unconstrained $\mathbb{R}^n$, so
patch concatenation coincides with Euclidean concatenation with no beta-scaling step;
the output width is `out_channels`. Outputs live on the PV manifold, so Euclidean
activations apply directly between conv layers. Hyperbolix initializes the kernel with
He scaling `sqrt(2/(K²·C_in))` (`init_scale=1e-2` overrides), draws the bias from
`U(-1e-3, 1e-3)`, and passes non-finite pre-`sinh` scores through as NaN.

::: hyperbolix.nn.PVConv2D
    options:
      heading_level: 3

## Pooling & flattening (conv → FC bridge)

Two ways to turn a `(B, H', W', C)` hyperboloid feature map into one point per
sample before a classification head. `hyperboloid_avg_pool2d` averages the spatial
parts over the grid and keeps the width (`C` in → `C` out). `hyperboloid_flatten2d`
keeps every pixel by LogCat-concatenating them, so the width grows to
`H'·W'·(C - 1) + 1`.

!!! warning "Do not flatten a feature map with a plain `reshape`"
    Concatenating `N = H'·W'` hyperboloid points without the LogCat digamma rescale
    inflates the flattened point's spatial radius by `≈ √(H'·W')` — the same
    dimension-widening bias `Hyperboloid.log_radius_concat` corrects inside
    `HyperboloidILNNConv2D`'s per-patch concat, but with `N` equal to the whole
    feature map instead of one 3×3 receptive field. Use `hyperboloid_flatten2d`; see
    the [numerical-stability guide](../../user-guide/numerical-stability/limits-by-layer.md#convolutions-and-flattening).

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

conv = HyperboloidFHCNNConv2D(
    in_channels=17,
    out_channels=32,
    kernel_size=(3, 3),
    stride=(1, 1),
    rngs=nnx.Rngs(0),
    input_space="manifold",
)
x = jax.random.normal(jax.random.PRNGKey(1), (8, 28, 28, 16))
x_amb = jnp.concatenate([jnp.sqrt(jnp.sum(x**2, -1, keepdims=True) + 1.0), x], -1)  # (8, 28, 28, 17)
output = conv(x_amb, 1.0)
print(output.shape)  # (8, 28, 28, 32) — output width is out_channels, independent of kernel size
```
