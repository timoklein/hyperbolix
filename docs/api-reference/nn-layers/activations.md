# Activation Functions

Hyperbolic activations return points on the manifold. There are two families. The Hyperboloid
activations (`hyperboloid_*`) follow the HRC pattern; they keep the curvature by default and
change it when `c_out` is given. The Poincaré activations (`poincare_*`) apply the activation in
the tangent space at the origin.

!!! info "How the activations work"
    Each `hyperboloid_*` activation follows the HRC pattern of Hypformer:

    1. take the spatial coordinates `x_s = x[..., 1:]`;
    2. apply the activation, `y_s = f(x_s)`;
    3. when `c_out` is given, rescale `y_s = sqrt(c / c_out)·y_s`;
    4. rebuild the time coordinate `y_t = sqrt(max(‖y_s‖² + 1/c_out, eps))`, with `eps=1e-7`.

    Each `poincare_*` activation applies `logmap_0`, then the activation, then `expmap_0`, all at
    curvature `c`.

!!! note "Differs from the reference"
    The `hyperboloid_*` activations floor the time radicand at `eps=1e-7`, where Hypformer has no floor; the two agree whenever `1/c_out >= eps`.
    HGCN's `HypAct` takes separate `c_in` and `c_out` and calls `proj`, while the `poincare_*` activations take one call-time `c`, the library's convention, and call no extra `proj`.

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
