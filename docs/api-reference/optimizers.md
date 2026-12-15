# Optimizers API

`hyperbolix.optim` has two Riemannian optimizers, for parameters that live on a manifold, and
the tags that mark such parameters. Most layers keep all their weights Euclidean and need
neither; the [Riemannian optimizers guide](../user-guide/optimizers.md) says when you do.

## Overview

| Function | Update |
|---|---|
| `riemannian_sgd` | stochastic gradient descent with momentum |
| `riemannian_adam` | Adam, with the moments transported along the manifold; its float32 updates are the same with and without `jax_enable_x64` |

Both return Optax `GradientTransformation` objects that work with `nnx.Optimizer`. They detect
manifold-valued parameters (tagged with `ManifoldParam`) and give every other parameter a
Euclidean update, so one optimizer covers a mixed model:

| Parameter | Kind | Update by `riemannian_adam` |
|---|---|---|
| `nnx.Linear` kernel and bias | `nnx.Param` | Euclidean Adam |
| `PoincareGaneaLinear.kernel` | `nnx.Param` | Euclidean Adam |
| `PoincareGaneaLinear.bias` | `ManifoldParam` | Riemannian Adam |

Both take a `use_expmap` flag. The default, `True`, moves a manifold parameter with the
manifold's `expmap`; `False` uses its `retraction`, a first-order approximation
(`riemannian_adam(learning_rate=0.001, use_expmap=False)`).

!!! note "Differs from the reference"
    geoopt's `RiemannianSGD` and `RiemannianAdam` move with `proj(x + u)` on the Poincaré ball, which `use_expmap=False` restores, and with the exponential map on geoopt's `Lorentz`, which the default `use_expmap=True` already matches.
    Momentum buffers start at zero, where geoopt seeds the buffer with the first Euclidean gradient.
    `weight_decay`, `dampening`, `nesterov` and `amsgrad` are not offered, and `stabilize` is not needed because each step ends on the manifold.

## Riemannian SGD

::: hyperbolix.optim.riemannian_sgd
    options:
      show_source: true
      heading_level: 3

### Example

```python
import jax.numpy as jnp
from flax import nnx
from hyperbolix.optim import riemannian_sgd
from hyperbolix.nn import PoincareGaneaLinear

model = PoincareGaneaLinear(
    in_dim=32, out_dim=16, rngs=nnx.Rngs(0), input_space="manifold", c=1.0
)  # its bias is a ManifoldParam
optimizer = nnx.Optimizer(model, riemannian_sgd(learning_rate=0.01, momentum=0.9), wrt=nnx.Param)


# Compile with nnx.jit, not jax.jit, which drops the in-place parameter and optimizer updates
def train_step(model, optimizer, x, y):
    def loss_fn(model):
        pred = model(x, c=1.0)
        return jnp.mean((pred - y) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)

    return loss
```

## Riemannian Adam

::: hyperbolix.optim.riemannian_adam
    options:
      show_source: true
      heading_level: 3

### Example

```python
from hyperbolix.optim import riemannian_adam

optimizer = nnx.Optimizer(
    model, riemannian_adam(learning_rate=0.001, beta1=0.9, beta2=0.999, eps=1e-8), wrt=nnx.Param
)  # used as in the SGD example
```

## Manifold Metadata System

`ManifoldParam`, an `nnx.Param` subclass, tags a parameter that lives on a manifold; the
optimizers detect it with `isinstance`. For a tagged parameter they convert the gradient to a
Riemannian one, move along the manifold and transport the momentum or moments, in the
manifold's dtype; updates and moments keep the parameter's storage dtype
([Tagging your own parameters](../user-guide/optimizers.md#tagging-your-own-parameters)).

::: hyperbolix.optim.manifold_metadata
    options:
      show_source: true
      heading_level: 3
      members:
        - ManifoldParam
        - mark_manifold_param
        - get_manifold_info
        - has_manifold_params

The [optimizer guide](../user-guide/optimizers.md#the-legacy-ganea-exception) covers the layers
that tag their parameters, tagging your own, learnable curvatures and Optax composition.

## References

The Riemannian optimizers are based on:

- Bécigneul, G., & Ganea, O. (2019). "Riemannian Adaptive Optimization Methods." ICLR 2019.
- Bonnabel, S. (2013). "Stochastic gradient descent on Riemannian manifolds." IEEE TAC.
