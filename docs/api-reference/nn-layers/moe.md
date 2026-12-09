# Mixture of Curvature Experts

The feed-forward block of HELM-MiCE (He et al. 2025): a DeepSeek-style mixture of
experts on the hyperboloid. Each routed expert works on its own hyperboloid sheet with
its own curvature (initialized on `linspace(0.1, 2.0, num_routed)`, learnable via
`LearnableCurvature` with `curvature_parameterization="log"`, and clamped by default to
`[c_i / 10, c_i * 10]`, blocking only outward gradients; pass `c_min=None, c_max=None`
to disable clamping). The routed and shared expert outputs are merged by one weighted
Lorentzian centroid (`hyperboloid_midpoint`), with gates as routed weights, weight `1`
for each shared expert, and no extra scale. `HyperboloidMoE` returns the block output
and routing statistics; the Lorentzian residual with the block input is left to the
caller (see [`HyperboloidResidual`](positional-encoding.md#lorentzian-residual-connection)).
Attention for the same architecture is
[`HyperboloidMLA`](attention.md#latent-attention-helm). `routed_curvatures(dtype=...)`
returns the experts' curvatures in a given dtype; fixed curvatures
(`learnable_curvature=False`) stay float64 for a float64 `param_dtype`.

Load balancing follows DeepSeek-V3: add `moe_sequence_balance_loss(stats, alpha)` to
the training loss and call `update_bias(stats.mask, speed)` after each optimizer step.
`update_bias` applies the DeepSeek-V3 sign rule (`bias += speed * sign(mean(load) - load)`
on raw token counts). The routing bias is a `RoutingBias` state variable, not an
`nnx.Param`, so gradient transforms and `nnx.Optimizer(..., wrt=nnx.Param)` skip it.

!!! note "Differs from the reference"
    `HyperboloidMoE` keeps HELM's Xavier-uniform init (gain `sqrt(2)` on experts, gain `1` on the gate) but merges routed and shared outputs in a single weighted `hyperboloid_midpoint` with `num_shared` separate `HyperboloidSwiGLU` experts (`eps=1e-7`) rather than HELM's order-dependent pairwise `LResNet` merges (`num_shared=1` matches HELM's single shared expert). Unlike HELM's code (which initializes every expert at raw unconstrained `c=1.0`, renormalizes weights only for `"sigmoid"`, leaves a proportional bias update commented out, and computes the balance loss over all batch tokens with fixed `k=2` and index values), Hyperbolix uses `linspace(0.1, 2.0, num_routed)` clamped to `[c_i / 10, c_i * 10]` (`expert_curvatures=[1.0]*E, learnable_curvature=False` or `c_min=None, c_max=None` disable these), renormalizes both `"softmax"` and `"sigmoid"` weights, updates `RoutingBias` with the DeepSeek-V3 sign rule, and computes `moe_sequence_balance_loss` per sequence from the routing mask.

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
