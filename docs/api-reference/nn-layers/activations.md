# Activation Functions

Hyperbolic activations that preserve manifold constraints. Two families:
**Hyperboloid HRC** activations (`hyperboloid_*`, preserving curvature by default and
supporting curvature change via `c_out`) and **Poincaré** tangent-space wrappers
(`poincare_*`).

!!! info "How the activations work"
    Each `hyperboloid_*` activation follows the HRC pattern (Hypformer): (1) extract
    space components `x_s = x[..., 1:]`, (2) apply the activation `y_s = f(x_s)`,
    (3) when `c_out` is given, rescale `y_s = sqrt(c / c_out)·y_s`, and (4) reconstruct
    time `y_t = sqrt(max(‖y_s‖² + 1/c_out, eps))` (`eps=1e-7`). Each `poincare_*`
    activation applies `logmap_0 → activation → expmap_0` at curvature `c`.

!!! note "Differs from the reference"
    The `hyperboloid_*` activations floor the time radicand at `eps=1e-7` where Hypformer uses no floor (identical whenever `1/c_out >= eps`). Unlike HGCN's `HypAct` (which accepts separate `c_in`/`c_out` and calls `proj`), `poincare_*` operate at a single call-time curvature `c` with no extra `proj` call.

## Hyperboloid (HRC pattern)

::: hyperbolix.nn.hyperboloid_relu
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_leaky_relu
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_tanh
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_swish
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_gelu
    options:
      heading_level: 3

## Poincaré (tangent-space wrappers)

::: hyperbolix.nn.poincare_relu
    options:
      heading_level: 3

::: hyperbolix.nn.poincare_leaky_relu
    options:
      heading_level: 3

::: hyperbolix.nn.poincare_tanh
    options:
      heading_level: 3

## Example

```python
import jax, jax.numpy as jnp
from hyperbolix.nn import hyperboloid_relu

x = jax.random.normal(jax.random.PRNGKey(0), (10, 5))
x_amb = jnp.concatenate([jnp.sqrt(jnp.sum(x**2, -1, keepdims=True) + 1.0), x], -1)  # (10, 6)

y = hyperboloid_relu(x_amb, 1.0)  # curvature-preserving
y2 = hyperboloid_relu(x_amb, 1.0, c_out=2.0)  # 1.0 → 2.0
print(y.shape)  # (10, 6) — same shape, still on the hyperboloid
```
