# Mixture of Curvature Experts

The feed-forward block of HELM-MiCE (He et al. 2025) is a DeepSeek-style mixture of experts on
the hyperboloid. Each routed expert works on its own hyperboloid sheet, with its own curvature.
The curvatures start on `linspace(0.1, 2.0, num_routed)` and are learnable through
`LearnableCurvature` with `curvature_parameterization="log"`. By default they are clamped to
`[c_i / 10, c_i * 10]`, and the clamp blocks only outward gradients; pass
`c_min=None, c_max=None` to disable it. One weighted Lorentzian centroid (`hyperboloid_midpoint`)
merges the routed and shared expert outputs. The gates weight the routed experts, each shared
expert has weight `1`, and no extra scale is applied.

`HyperboloidMoE` returns the block output and the routing statistics. The Lorentzian residual
with the block input is left to the caller (see
[`HyperboloidResidual`](positional-encoding.md#lorentzian-residual-connection)). Attention for
the same architecture is [`HyperboloidMLA`](attention.md#latent-attention-helm).
`routed_curvatures(dtype=...)` returns the experts' curvatures in a given dtype. Fixed curvatures
(`learnable_curvature=False`) stay float64 for a float64 `param_dtype`.

Load balancing has two parts. Add `moe_sequence_balance_loss(stats, alpha)` to the training
loss, and call `update_bias(stats.mask, speed)` after each optimizer step. `update_bias` applies
the sign rule `bias += speed * sign(mean(load) - load)` to raw token counts. The routing bias is
a `RoutingBias` state variable, not an `nnx.Param`, so gradient transforms and
`nnx.Optimizer(..., wrt=nnx.Param)` skip it.

!!! note "Differs from the reference"
    One weighted centroid replaces HELM's order-dependent pairwise `LResNet` merges, and `num_shared` separate `HyperboloidSwiGLU` experts replace HELM's one wide shared expert; `num_shared=1` matches HELM's expert structure, not its output.
    The expert curvatures start at `linspace(0.1, 2.0, E)` with the clamp to `[c_i / 10, c_i * 10]`, where HELM's code builds every expert at `c = 1`; `expert_curvatures=[1.0]*E, learnable_curvature=False` matches HELM with fixed curvatures, and `c_min=None, c_max=None` removes the clamp.
    HELM's balance loss is wrong, because it uses index values instead of token counts and a fixed `k = 2`; the library fixes it with a per-sequence loss and adds the sign-rule bias update.

## Mixture layer

::: hyperbolix.nn.HyperboloidMoE
    options:
      heading_level: 3

## Components

::: hyperbolix.nn.HyperboloidMoEGate
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidSwiGLU
    options:
      heading_level: 3

## Load balancing

::: hyperbolix.nn.moe_sequence_balance_loss
    options:
      heading_level: 3

::: hyperbolix.nn.MoERoutingStats
    options:
      heading_level: 3

::: hyperbolix.nn.RoutingBias
    options:
      heading_level: 3

## Example

```python
import jax, jax.numpy as jnp
from flax import nnx
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidMoE, moe_sequence_balance_loss

dim, c = 9, 1.0  # 8 spatial dims + 1 time
hyperboloid = Hyperboloid()
tangent = (
    jnp.zeros((2, 5, dim))
    .at[..., 1:]
    .set(jax.random.normal(jax.random.PRNGKey(0), (2, 5, dim - 1)) * 0.1)
)
x = jax.vmap(jax.vmap(hyperboloid.expmap_0, in_axes=(0, None)), in_axes=(0, None))(
    tangent, c
)  # (2, 5, 9)

moe = HyperboloidMoE(dim=dim, inter_dim=16, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0))
out, stats = moe(x, c)  # out: (2, 5, 9) on the hyperboloid
aux_loss = moe_sequence_balance_loss(stats, alpha=1e-4)
moe.update_bias(stats.mask, speed=0.005)  # after the optimizer step
print(out.shape, stats.mask.shape)  # (2, 5, 9) (2, 5, 4)
```
