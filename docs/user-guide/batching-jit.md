# Batching & JIT Guide

How to batch and compile Hyperbolix code with JAX.

## Overview

Every manifold method operates on a single point of shape `(dim,)` (or
`(dim + 1,)` ambient for `Hyperboloid`). There are no `axis` or `keepdim`
arguments: batch with `jax.vmap`, compile with `jax.jit`, and keep
`Hyperboloid.dist`'s `smoothed` flag static. Neural network layers are the
exception: they accept batched inputs directly.

## The vmap-Native API

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

poincare = Poincare()

# Single points
x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, 0.4])
distance = poincare.dist(x, y, 1.0)  # scalar

# Batches: map over points, broadcast c with None
x_batch = jnp.array([[0.1, 0.2], [0.15, 0.25], [0.05, 0.1]])  # (3, 2)
y_batch = jnp.array([[0.3, 0.4], [0.35, 0.45], [0.2, 0.3]])  # (3, 2)
distances = jax.vmap(poincare.dist, in_axes=(0, 0, None))(x_batch, y_batch, 1.0)
print(distances.shape)  # (3,)

# One fixed point against a batch: close over it
origin = jnp.zeros(2)
distances = jax.vmap(lambda p: poincare.dist(origin, p, 1.0))(x_batch)

# Batch of tangent vectors at one base point
v_batch = 0.1 * jax.random.normal(jax.random.PRNGKey(0), (100, 2))
points = jax.vmap(poincare.expmap, in_axes=(0, None, None))(v_batch, x, 1.0)
print(points.shape)  # (100, 2)
```

`in_axes` has one entry per positional argument: `0` maps over the leading
axis, and `None` broadcasts the same value to every element.

## JIT Compilation

### Static vs Dynamic Arguments

The curvature `c` is **dynamic**: passing a new value reuses the compiled
function without recompilation. On `Hyperboloid`, `dist` and `dist_0` accept a
keyword-only `smoothed: bool = False` flag that must stay **static** under
`jax.jit` (`static_argnames=["smoothed"]`); passing a traced value raises
`TypeError`. A new input shape or a different `smoothed` value triggers a
recompile.

```python
from hyperbolix.manifolds import Hyperboloid

dist_jit = jax.jit(poincare.dist)
d1 = dist_jit(x, y, 1.0)
d2 = dist_jit(x, y, 2.5)  # new c: no recompilation

hyperboloid = Hyperboloid()
h_dist_jit = jax.jit(hyperboloid.dist, static_argnames=["smoothed"])
hx = hyperboloid.proj(jnp.array([1.0, 0.1, 0.2]), 1.0)
hy = hyperboloid.proj(jnp.array([1.0, 0.3, 0.4]), 1.0)
dh = h_dist_jit(hx, hy, 1.0, smoothed=True)
```

!!! warning "Learnable Curvature"
    Do not mark `c` static: it recompiles for every value and blocks gradients.
    Learnable curvature comes from a `LearnableCurvature` module called inside
    the model (see [Manifolds](manifolds.md#working-with-curvature)).

### Combining vmap and jit

Put `jax.jit` outermost: wrap `jax.vmap` inside `jax.jit` (or compile the whole
training step).

```python
dist_batched = jax.jit(jax.vmap(poincare.dist, in_axes=(0, 0, None)))
distances = dist_batched(x_batch, y_batch, 1.0)
print(distances.shape)  # (3,)
```

!!! tip "Why jit goes outermost"
    `jax.vmap(jax.jit(f))` produces the same numbers, but re-traces the vmapped
    wrapper on every call instead of compiling the batched computation once.

## Neural Network Layers

Layers accept batched inputs directly, with no `vmap`. Hyperboloid activations
(`hyperboloid_relu`, `hyperboloid_gelu`, `hyperboloid_swish`,
`hyperboloid_tanh`, `hyperboloid_leaky_relu`) take ambient points
`(..., dim + 1)` with any leading batch axes and apply only to hyperboloid
points (use `poincare_relu`, `poincare_leaky_relu`, or `poincare_tanh` on the
Poincaré ball).

```python
from flax import nnx
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import PoincarePPLinear, hyperboloid_relu

layer = PoincarePPLinear(
    in_dim=128, out_dim=64, input_space="manifold", rngs=nnx.Rngs(0)
)
x_in = jax.vmap(poincare.expmap_0, in_axes=(0, None))(
    0.1 * jax.random.normal(jax.random.PRNGKey(1), (32, 128)), 1.0
)
print(layer(x_in, 1.0).shape)  # (32, 64)

h_batch = Hyperboloid().proj_batch(
    jax.random.normal(jax.random.PRNGKey(0), (32, 4)), 1.0
)
print(hyperboloid_relu(h_batch, 1.0).shape)  # (32, 4)
```

## Training Step

Use `nnx.jit`, not `jax.jit`, for a training step: `jax.jit` drops the in-place
parameter and optimizer state updates, so the model never trains.

```python
import optax
from hyperbolix.nn import PoincarePPLinear

model = PoincarePPLinear(
    in_dim=16,
    out_dim=4,
    input_space="manifold",
    rngs=nnx.Rngs(0),
)
optimizer = nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param)


@nnx.jit
def train_step(model, optimizer, x_batch, y_batch, c):
    def loss_fn(model):
        preds = model(x_batch, c)
        return jnp.mean((preds - y_batch) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss


x_train = jax.vmap(poincare.expmap_0, in_axes=(0, None))(
    0.1 * jax.random.normal(jax.random.PRNGKey(0), (32, 16)), 1.0
)
y_train = 0.1 * jax.random.normal(jax.random.PRNGKey(1), (32, 4))
for step in range(5):
    loss = train_step(model, optimizer, x_train, y_train, 1.0)
    print(f"step {step}: loss = {loss:.4f}")
```

For a complete loop, see [Training Workflows](training-workflows.md).

## Common Pitfalls

- **Shape mismatch in `in_axes`.** Every argument mapped with `0` must share
  the same leading size. A per-sample `c` needs one value per point; a shared
  `c` uses `None`.
- **`jax.jit` on an NNX training step.** It drops parameter and optimizer
  updates; use `nnx.jit`.

## See Also

- [Manifolds API](../api-reference/manifolds.md): Manifold function signatures.
- [NN Layers API](../api-reference/nn-layers/index.md): Layer implementations.
- [Training Workflows](training-workflows.md): Complete training examples.
- [Numerical Stability](numerical-stability/index.md): Precision and chart limits.
