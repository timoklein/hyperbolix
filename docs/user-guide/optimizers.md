# Riemannian optimizers

Most hyperbolix models need no Riemannian optimizer. This page says when a standard Optax
optimizer applies, when to use `riemannian_adam` or `riemannian_sgd`, and how to combine them
with a learnable curvature and with Optax transforms. The
[Optimizers API reference](../api-reference/optimizers.md) lists the signatures.

## When to use what

A parameter needs a Riemannian optimizer only if it lives on a manifold. Every other parameter,
the curvature included, is Euclidean, and `optax.adam` or any other Optax optimizer trains it.

| Parameters | Optimizer |
|---|---|
| the weights of layers with Euclidean parameters: `HyperboloidHTCLinear`, `HyperboloidFGGLinear`, `HyperboloidFHCNNConv2D`, `HyperboloidILNNConv2D`, `HyperboloidPLFCLinear`, `PoincarePPLinear`, `PVLinear`, and every attention, normalization and non-Ganea MLR layer | `optax.adam` |
| `LearnableCurvature`, on any manifold | `optax.adam` |
| a network that mixes Euclidean layers with the hyperbolic layers above | `optax.adam` |
| `HyperboloidEmbedding` with `parameterization="spatial"`, which stores a Euclidean table | `optax.adam` |
| the legacy Ganea layers `PoincareGaneaLinear` and `PoincareGaneaMLR`, whose bias lies on the Poincaré ball while their kernel stays Euclidean | `riemannian_adam` or `riemannian_sgd` |
| `HyperboloidEmbedding` with its default `parameterization="manifold"`, which stores its token table on the hyperboloid | `riemannian_adam` or `riemannian_sgd` |
| your own parameters, tagged with `ManifoldParam` | `riemannian_adam` or `riemannian_sgd` |

For a new Poincaré model, prefer `PoincarePPLinear` and `PoincarePPMLR` to the Ganea layers.
They keep every parameter Euclidean, work with `optax.adam`, and support closed-form tangent
scoring.

## Why most layers need no Riemannian optimizer

Most hyperbolic layers store their weights as Euclidean tensors and apply the hyperbolic map
inside the forward pass. Because the parameters live in flat space, the Euclidean gradient and a
standard Adam update are exact.

```python
import optax
from flax import nnx

# Standard setup — works for every Euclidean-parameterized layer family
model = HTCClassifier(...)
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## Learnable curvature is also Euclidean

`LearnableCurvature` stores a plain Euclidean `nnx.Param` and maps it to a curvature at call
time: `"log"` (the default, `c = exp(raw)`), `"softplus"` (`c = softplus(raw)`) or `"identity"`
(`c = raw`, signed, for `Stereographic`). It receives a standard Euclidean gradient, and
`optax.adam` updates it:

```python
from flax import nnx
from hyperbolix import LearnableCurvature


class Model(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.curvature = LearnableCurvature(init_c=1.0)  # raw is a plain nnx.Param
        ...


optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## The legacy Ganea exception

`PoincareGaneaLinear` and `PoincareGaneaMLR` (Ganea et al. 2018) store their bias on the
Poincaré ball, while their kernel stays a plain `nnx.Param`.
`HyperboloidEmbedding(parameterization="manifold")` stores its table on the hyperboloid. Their
constructors tag these parameters with `ManifoldParam`:

```python
from flax import nnx
from hyperbolix.nn import PoincareGaneaLinear
from hyperbolix.optim import riemannian_adam

model = PoincareGaneaLinear(
    in_dim=32, out_dim=16, input_space="manifold", c=1.0, rngs=nnx.Rngs(0)
)
optimizer = nnx.Optimizer(model, riemannian_adam(1e-3), wrt=nnx.Param)
```

Pass the curvature you call the layer with to the constructor too: a float (`c=0.1`), or, for a
learnable curvature, the `LearnableCurvature` module itself. The optimizer reads `c` from this
tag at each update, not from the call-time argument:

```python
from flax import nnx
from hyperbolix import LearnableCurvature
from hyperbolix.nn import PoincareGaneaLinear
from hyperbolix.optim import riemannian_adam


class Model(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.curvature = LearnableCurvature(init_c=0.1)
        self.fc = PoincareGaneaLinear(
            in_dim=32,
            out_dim=16,
            input_space="manifold",
            c=self.curvature,
            rngs=rngs,
        )

    def __call__(self, x):
        return self.fc(x, self.curvature())


model = Model(rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, riemannian_adam(1e-3), wrt=nnx.Param)
```

The optimizer reads `c` from the parameter tree it updates, so the curvature's parameter must be
in that tree; `wrt=nnx.Param` includes it. Each step moves the manifold parameter at the `c` its
gradient was computed with. It then carries the parameter onto the manifold of the updated `c`:
`proj` onto the new ball or sheet, with the first moment transported along.

What happens depends on what the constructor gets as `c` and on what the optimizer updates:

| Setup | What happens |
|---|---|
| a float `c` | the curvature stays fixed |
| a `LearnableCurvature` whose parameter the optimizer updates | each step reads the current `c`, as described above |
| any callable other than a `LearnableCurvature`, such as `lambda: self.curvature()` or an `nnx.Param` that holds `c` | `TypeError` at construction: under `nnx.jit` a closure would be traced once and keep stepping at the curvature of the trace |
| a `LearnableCurvature` whose parameter the optimizer does not update: left out by `wrt`, masked by `optax.masked`, or in another branch of `optax.multi_transform` | `ValueError` naming the parameter when the optimizer is built; pass a float `c` to hold the curvature fixed |
| a frozen manifold parameter that stays in the optimizer tree with a `None` gradient | it takes no step, but is still carried onto the manifold of the new `c` |
| a manifold parameter left out of the optimizer tree while its `LearnableCurvature` trains | no error; the parameter stays where it is while `c` moves, which leaves it off the sheet on the hyperboloid or outside the ball on Poincaré |

Keep each manifold parameter in the same Riemannian optimizer branch as its curvature, or project
it after each step:

```python
optimizer.update(model, grads)
model.table[...] = poincare.proj_batch(model.table[...], model.curvature())
```

### Composing with Optax transforms

Put `riemannian_adam` or `riemannian_sgd` last in an `optax.chain`. Its updates are exact moves
on the manifold, and a later rescaling or clipping transform would undo them. To split
parameters across optimizers, use `optax.multi_transform`: put the manifold parameters and their
`LearnableCurvature` in the Riemannian branch, and the Euclidean parameters in another branch.
If you use `optax.masked`, give the unmasked complement its own transform, so that no raw
gradient is applied directly.

In optax 0.2.9, `optax.MultiSteps` accumulates gradients in float32 unless you pass
`accumulator_dtype=jnp.float64`; optax 0.2.6 has no such argument. Float64 training with a
Riemannian optimizer under `MultiSteps` needs that argument.

### Tagging your own parameters

The built-in layers need no manual tagging. When you define your own manifold-valued parameter,
such as a custom embedding table, wrap it in `ManifoldParam`, or call `mark_manifold_param` on an
existing `nnx.Param`:

```python
from hyperbolix.optim import ManifoldParam

self.embedding = ManifoldParam(init_value, manifold=poincare, c=0.1)
```

`riemannian_adam` and `riemannian_sgd` walk the model state. They apply a Riemannian update to
every `ManifoldParam` leaf and a standard Euclidean Adam or SGD update to every other
`nnx.Param` leaf, so the Euclidean parameters need no separate optimizer.

!!! note "Storage vs. compute dtype"
    The Riemannian update math (`egrad2rgrad`, `expmap`, `ptransp`) runs in the
    manifold's `dtype`, and the returned parameter updates and momentum buffers
    are cast back to the parameter's storage dtype. A float32 `ManifoldParam`
    paired with `Poincare(dtype=jnp.float64)` therefore runs float64 geometry
    while keeping weights and optimizer state in float32. See
    [Precision on GPUs](numerical-stability/precision-on-gpus.md#float64-and-the-x64-mode).

## Differs from the reference

The step of geoopt's optimizers depends on the manifold: on the Poincaré ball it is the
retraction `proj(x + u)`, which `use_expmap=False` restores, and on `Lorentz` it is the
exponential map, which is the library's default (`use_expmap=True`). Momentum buffers start at
zero, where geoopt seeds the buffer with the first Euclidean gradient. `weight_decay`,
`dampening`, `nesterov` and `amsgrad` are not offered, and `stabilize` is not needed because
each step ends on the manifold.

## Learning-rate schedules

Both optimizers accept an `optax.Schedule`, any `count -> lr` callable, in place of a float, and
evaluate it at every `update()`:

```python
import optax
from flax import nnx
from hyperbolix.optim import riemannian_adam

schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3, warmup_steps=100, decay_steps=10_000
)
optimizer = nnx.Optimizer(model, riemannian_adam(schedule), wrt=nnx.Param)
```

The schedule is evaluated at the step count before the increment, as optax's
`scale_by_schedule` does: the $k$-th `update()` reads `schedule(k - 1)`, so the first update
uses `schedule(0)`. Adam's bias correction uses the count after the increment (`1 - beta**k`),
as optax's `scale_by_adam` does.

## Common pitfalls

| Mistake | What happens | Fix |
|---|---|---|
| `riemannian_adam` for layers with Euclidean weights, such as `HyperboloidHTCLinear`, `HyperboloidFGGLinear`, `PoincarePPLinear` or `PVLinear` | it adds overhead with no benefit | use `optax.adam` |
| a custom manifold-valued table left as a plain `nnx.Param` | it receives Euclidean Adam steps and can leave the manifold | wrap it in `ManifoldParam`; the built-in layers (`PoincareGaneaLinear`, `PoincareGaneaMLR`, `HyperboloidEmbedding`) tag theirs already |
| a separate optimizer for the Euclidean parameters | nothing gained | one `nnx.Optimizer(..., riemannian_adam(...), wrt=nnx.Param)` handles both `ManifoldParam` and plain `nnx.Param` leaves |

## See also

- [API reference: Optimizers](../api-reference/optimizers.md): the signatures of `riemannian_adam`, `riemannian_sgd`, `ManifoldParam` and `mark_manifold_param`.
- [Neural network layers](nn-layers.md): the layer families, and which of them have Euclidean weights.
- [Manifolds](manifolds.md#working-with-curvature): how learnable curvature works.
