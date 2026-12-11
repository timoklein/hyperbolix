# Convolutional Layers

2D hyperbolic convolutions and pooling for the Hyperboloid, Poincaré and Proper Velocity models.
For which convolution to pick, see the
[NN Layers guide](../../user-guide/nn-layers.md#convolutional).

!!! warning "Dimensional growth is internal, not in the output shape"
    `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D`, `HyperboloidILNNConv2D` and
    `HyperboloidFGGConv2D` concatenate the `d + 1`-ambient points of an `N`-pixel receptive
    field into one point of ambient width `(d·N) + 1`. The kernel projects that point to
    `out_channels`. The output's ambient width is therefore always `out_channels`: a larger kernel
    changes the parameter count and the compute, not the output width. `HyperboloidHRCConv2D`
    does not concatenate and also outputs `out_channels`.

## Hyperboloid

| Class | Concatenation of the receptive field | Map applied to the concatenated point |
|---|---|---|
| `HyperboloidFHCNNConv2D` | HCat | Lorentz fully connected map (Bdeir et al. 2024) |
| `HyperboloidFHNNConv2D` | HCat | the map of `HyperboloidFHNNLinear` |
| `HyperboloidFGGConv2D` | HCat | the FGG product `x @ V` |
| `HyperboloidILNNConv2D` | LogCat (`Hyperboloid.log_radius_concat`) | PLFC (Shi et al. 2026) |
| `HyperboloidHRCConv2D` | none | a Euclidean 2D convolution of the spatial coordinates; `hyperboloid_hrc` rebuilds the time coordinate |

The four concatenating layers compute the exact concatenated map without building the patch
tensor. The map becomes a convolution of the spatial coordinates with the kernel's spatial
columns, plus each patch's time coordinate (a window sum) times the kernel's time column.
`HyperboloidFHNNConv2D` takes this path only while dropout is inactive. When dropout is active
(`dropout_rate` set and `deterministic=False`, the default), it keeps explicit patches, so that
each patch receives its own mask. Its `activation` must act elementwise (`jax.nn.relu`,
`jnp.tanh`, ...). The constructor raises `ValueError` for a function of the whole point, such
as `hyperboloid_relu`, a softmax or a normalization.

The four concatenating layers default to `pad_mode="origin"`, which fills the border of
`"SAME"` padding with the manifold origin; `pad_mode="edge"` replicates the border pixels
instead. LogCat in `HyperboloidILNNConv2D` scales the radius by the shrink factor
`exp(½(ψ(d/2) - ψ(Nd/2)))`.

`HyperboloidILNNConv2D` draws its kernel from a fan-out normal with std `sqrt(1/out_spatial)`;
`init_scale=0.02` overrides it. `HyperboloidFGGConv2D` defaults to `init="fan_out"`,
`init_bias=0.0` and `init_gain=None`; `init="lorentz_kaiming", init_bias=0.5` selects the Kaiming
init. Its `x @ V` product runs at `MATMUL_PRECISION` (`HIGHEST`).

!!! note "Differs from the reference"
    `HyperboloidFHCNNConv2D` draws its kernel from `N(0, 1/((C - 1)·k_h·k_w + 1))` with a zero bias, where Bdeir et al. draw kernel and bias from `U(-s, s)` with `s = sqrt(2/((C - 1)·k_h·k_w))`; no setting restores theirs.
    It defaults to `padding="SAME"`, where Bdeir et al. use `padding=0`, and fills the border with the origin (`pad_mode="origin"`), as Bdeir et al. do.
    Chen et al.'s FHNN code has no convolution, so `HyperboloidFHNNConv2D` differs only through its linear map, `HyperboloidFHNNLinear`: the curvature-tied time floor and `dropout_rate=None`.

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

`PoincarePPConv2D` extracts patches, beta-concatenates each receptive field (HNN++, Shimizu et
al. 2020), and maps the concatenated `K²·C_in` patch to `C_out` with a `PoincarePPLinear`
projection. `input_space` is required: `"tangent"` for Euclidean or tangent features,
`"manifold"` for ball points. The output is always a tangent vector.

!!! note "Differs from the reference"
    `PoincarePPConv2D` keeps HELM's `0.5·I` default (`init="identity"`) and adds `init="row_norm"` and `init="fan_in"`; `init="fan_in", init_scale=(2*C_in*K*K*C_out)**-0.5` restores HELM's random branch.
    HELM's copy of van Spengler's convolution returns ball points and defaults to `padding=0`, where the library returns tangent vectors in closed form and defaults to `padding="SAME"` (`padding="VALID"` gives unpadded output).
    The library fixes two bugs of HELM's copy: its output size is wrong for `stride > 1`, and its conformal factor is `2(1 - c‖x‖²)` instead of `2/(1 - c‖x‖²)`, so the outputs differ from HELM's.

::: hyperbolix.nn.PoincarePPConv2D
    options:
      heading_level: 3

## Proper Velocity

`PVConv2D` (Chen et al. 2026, Sec. 5.3) operates in the unconstrained $\mathbb{R}^n$, so patch
concatenation is Euclidean concatenation, with no beta scaling. The output width is
`out_channels`. The outputs live on the PV manifold, so Euclidean activations apply directly
between convolution layers. The kernel is initialized with He scaling `sqrt(2/(K²·C_in))`
(`init_scale=1e-2` overrides it), and the bias is drawn from `U(-1e-3, 1e-3)`. Non-finite scores
before the `sinh` pass through as NaN.

::: hyperbolix.nn.PVConv2D
    options:
      heading_level: 3

## Pooling & flattening (conv → FC bridge)

Two functions turn a `(B, H', W', C)` hyperboloid feature map into one point per sample before a
classification head. `hyperboloid_avg_pool2d` averages the spatial parts over the grid and keeps
the width: `C` in, `C` out. `hyperboloid_flatten2d` keeps every pixel by concatenating them with
LogCat, so the width grows to `H'·W'·(C - 1) + 1`.

!!! warning "Do not flatten a feature map with a plain `reshape`"
    Concatenating `N = H'·W'` hyperboloid points without LogCat's digamma rescale inflates the
    spatial radius of the flattened point by about `√(H'·W')`. `Hyperboloid.log_radius_concat`
    corrects this bias inside each receptive field of `HyperboloidILNNConv2D`; flattening meets it
    with `N` equal to the whole feature map. Use `hyperboloid_flatten2d`, and see the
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
