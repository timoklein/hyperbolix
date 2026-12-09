# Positional Encoding

Position-aware layers for hyperbolic Transformers on the hyperboloid. **HOPE**
(`hope` / `HyperboloidRoPE`) is a deterministic rotary encoding with no learnable
parameters that preserves relative position (`⟨HOPE(q,i), HOPE(k,j)⟩_L` depends only
on `i - j`); **`HyperboloidPositionalEncoding`** is learnable (`HyperboloidHTCLinear`
+ Lorentzian residual). For when to prefer each, see the
[NN Layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

The `hyperboloid_residual` and `hyperboloid_scale` functions that back the residual
skip connection are documented under [Primitives](primitives.md); the
`HyperboloidResidual` NNX module wrapper is here.

## HOPE (Hyperbolic Rotary Positional Encoding)

!!! note "Differs from the reference"
    `hope` and `HyperboloidRoPE` use standard `1/base^(2i/d)` frequencies with interleaved-pair rotation and omit HELM's YaRN long-context frequency ramp.

::: hyperbolix.nn.hope
    options:
      heading_level: 3

::: hyperbolix.nn.hope_rotate_space
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidRoPE
    options:
      heading_level: 3

## Hypformer Positional Encoding

::: hyperbolix.nn.HyperboloidPositionalEncoding
    options:
      heading_level: 3

!!! note "Differs from the reference"
    `HyperboloidPositionalEncoding` keeps `position_weight=1.0` fixed and non-negative (following Hypformer's fixed `1.0` rather than HELM's learnable parameter, which can drop below `-1` and leave the upper sheet). Unlike Hypformer and HELM (which apply a linear map to raw Euclidean input features and combine via an equal-weight midpoint), Hyperbolix applies `HyperboloidHTCLinear` to the hyperboloid input `x` itself and combines via `hyperboloid_residual(x, p, c, w_y=position_weight)`.

## Lorentzian residual connection

!!! note "Differs from the reference"
    `HyperboloidResidual` constrains learnable `w_y` through `softplus` (initialized at `init_w_y=1.0`; pass `learnable_weight=False` and `weight=` for an unconstrained call-time value) so the residual cannot leave the upper sheet. Like HELM's `LResNet(use_scale=False)`, `scale=False` applies no scaling by default; when enabled, Hyperbolix defaults to `init_gamma=2.0`, `learnable_scale=False`, and `scale_parameterization="softplus"` without HELM's zero-scale skip (to match HELM's `LResNet(use_scale=True)` default of learnable `exp(4.0)`, pass `scale=True, learnable_scale=True, scale_parameterization="exp", init_gamma=math.exp(4.0)`).

::: hyperbolix.nn.HyperboloidResidual
    options:
      heading_level: 3

## Example

```python
import jax, jax.numpy as jnp
from hyperbolix.nn import hope, HyperboloidRoPE

batch, seq_len, d = 4, 16, 8
spatial = jax.random.normal(jax.random.PRNGKey(42), (batch, seq_len, d)) * 0.1
time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
z = jnp.concatenate([time, spatial], axis=-1)  # (4, 16, 9)
positions = jnp.arange(seq_len)

z_enc = hope(z, positions, 1.0)  # functional interface
rope = HyperboloidRoPE(dim=d + 1, base=10000.0)  # or the NNX module
z_enc = rope(z, positions, 1.0)
print(z_enc.shape)  # (4, 16, 9)
```
