# Positional Encoding

Position-aware layers for hyperbolic Transformers on the hyperboloid. HOPE (`hope`,
`HyperboloidRoPE`) is a deterministic rotary encoding with no learnable parameters. It preserves
relative position: `⟨HOPE(q,i), HOPE(k,j)⟩_L` depends only on `i - j`.
`HyperboloidPositionalEncoding` is learnable: a `HyperboloidHTCLinear` followed by a Lorentzian
residual. For when to prefer each, see the
[NN Layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

The functions `hyperboloid_residual` and `hyperboloid_scale` behind the residual connection are
documented under [Primitives](primitives.md); their NNX module wrapper, `HyperboloidResidual`,
is on this page.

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

!!! note "Differs from the reference"
    `HyperboloidPositionalEncoding` keeps `position_weight=1.0` fixed and non-negative, as Hypformer's fixed `1.0`; HELM's weight is learnable and can turn negative and leave the upper sheet.
    Hypformer and HELM apply a linear map to the raw Euclidean input features, while the library applies `HyperboloidHTCLinear` to the hyperboloid input `x` itself.
    Hypformer combines the two with an equal-weight midpoint and HELM with its learnable weight; the library combines them with `hyperboloid_residual(x, p, c, w_y=position_weight)`.

::: hyperbolix.nn.HyperboloidPositionalEncoding
    options:
      heading_level: 3

## Lorentzian residual connection

!!! note "Differs from the reference"
    `HyperboloidResidual` keeps its learnable `w_y` positive through `softplus`, initialized at `init_w_y=1.0`, where HELM keeps it raw, so the residual cannot leave the upper sheet; pass `weight=` at call time for an unconstrained value.
    As in HELM's `LResNet(use_scale=False)`, the default `scale=False` applies no scaling; with `scale=True` the defaults are `init_gamma=2.0`, `learnable_scale=False` and `scale_parameterization="softplus"`.
    `scale=True, learnable_scale=True, scale_parameterization="exp", init_gamma=math.exp(4.0)` reproduces HELM's `LResNet(use_scale=True)`, a learnable `exp(4.0)`.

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
