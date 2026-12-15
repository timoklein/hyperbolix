# Riemannian optimizers

Most hyperbolix models need no Riemannian optimizer. This page says which parameters need
`riemannian_adam` or `riemannian_sgd`, and how to combine them with a learnable curvature and
with Optax transforms. The [Optimizers API reference](../api-reference/optimizers.md) lists the
signatures and how they differ from geoopt.

## When to use what

A parameter needs a Riemannian optimizer only if it lives on a manifold. Most hyperbolic layers
store their weights as Euclidean tensors and apply the hyperbolic map inside the forward pass;
for these, the Euclidean gradient and a standard Adam update are exact, and a Riemannian
optimizer adds overhead with no benefit. `LearnableCurvature` also stores a plain Euclidean
`nnx.Param`.

| Parameters | Optimizer |
|---|---|
| the weights of every layer except those below, including every attention, normalization, convolution and non-Ganea MLR layer | `optax.adam` |
| `LearnableCurvature`, on any manifold | `optax.adam` |
| `HyperboloidEmbedding(parameterization="spatial")`, a Euclidean table | `optax.adam` |
| the legacy `PoincareGaneaLinear` and `PoincareGaneaMLR`: ball-valued bias, Euclidean kernel | `riemannian_adam` or `riemannian_sgd` |
| `HyperboloidEmbedding` with its default `parameterization="manifold"`: table on the hyperboloid | `riemannian_adam` or `riemannian_sgd` |
| your own parameters, tagged with `ManifoldParam` | `riemannian_adam` or `riemannian_sgd` |

`riemannian_adam` and `riemannian_sgd` walk the model state. They apply a Riemannian update to
every `ManifoldParam` leaf and a standard Euclidean Adam or SGD update to every other
`nnx.Param` leaf, so one `nnx.Optimizer(..., riemannian_adam(...), wrt=nnx.Param)` trains a
mixed model, with no separate optimizer for the Euclidean parameters. For a new Poincaré model,
prefer `PoincarePPLinear` and `PoincarePPMLR` to the Ganea layers: they keep every parameter
Euclidean, work with `optax.adam`, and support closed-form tangent scoring.

## The legacy Ganea exception

`PoincareGaneaLinear` and `PoincareGaneaMLR` (Ganea et al. 2018) store their bias on the
Poincaré ball, and `HyperboloidEmbedding(parameterization="manifold")` stores its table on the
hyperboloid. Their constructors tag these parameters with `ManifoldParam`, and the optimizer
reads the curvature `c` from this tag at each update, not from the call-time argument. Pass the
constructor the curvature you call the layer with: a float (`c=0.1`), or, for a learnable
curvature, the `LearnableCurvature` module itself.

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
            c=self.curvature,  # or a float, for a fixed curvature
            rngs=rngs,
        )

    def __call__(self, x):
        return self.fc(x, self.curvature())


model = Model(rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, riemannian_adam(1e-3), wrt=nnx.Param)
```

The optimizer reads `c` from the parameter tree it updates, so the curvature's parameter must be
in that tree; `wrt=nnx.Param` includes it. Each step moves the manifold parameter at the `c` its
gradient was computed with, then carries it onto the manifold of the updated `c`: `proj` onto
the new ball or sheet, with the first moment transported along. What happens depends on what
the constructor gets as `c` and on what the optimizer updates:

| Setup | What happens |
|---|---|
| a float `c` | the curvature stays fixed |
| a `LearnableCurvature` whose parameter the optimizer updates | each step reads the current `c`, as described above |
| any other callable, such as `lambda: self.curvature()` or an `nnx.Param` that holds `c` | `TypeError` at construction (see below) |
| a `LearnableCurvature` whose parameter the optimizer does not update | `ValueError` naming the parameter when the optimizer is built |
| a frozen manifold parameter that stays in the optimizer tree with a `None` gradient | no step, but it is still carried onto the manifold of the new `c` |
| a manifold parameter left out of the optimizer tree while its `LearnableCurvature` trains | no error; the parameter stays where it is while `c` moves |

A closure is refused because under `nnx.jit` it would be traced once and keep stepping at the
curvature of the trace. A curvature parameter is not updated when `wrt` leaves it out,
`optax.masked` masks it, or it sits in another branch of `optax.multi_transform`; pass a float
`c` to hold the curvature fixed. In the last row the parameter ends up off the sheet on the
hyperboloid, or outside the ball on Poincaré. Keep each manifold parameter in the same
Riemannian optimizer branch as its curvature, or project it after each step:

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

The built-in layers tag their manifold parameters themselves. A manifold-valued parameter of
your own, such as a custom embedding table, left as a plain `nnx.Param` receives Euclidean steps
and can leave the manifold. Wrap it in `ManifoldParam`, or call `mark_manifold_param` on an
existing `nnx.Param`:

```python
from hyperbolix.optim import ManifoldParam

self.embedding = ManifoldParam(init_value, manifold=poincare, c=0.1)
```

The Riemannian update (`egrad2rgrad`, `expmap`, `ptransp`) runs in the manifold's `dtype`, and
the updates and momentum buffers are cast back to the parameter's storage dtype. A float32
`ManifoldParam` paired with `Poincare(dtype=jnp.float64)` therefore runs float64 geometry while
keeping weights and optimizer state in float32
([Float64 and the x64 mode](numerical-stability/precision-on-gpus.md#float64-and-the-x64-mode)).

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

As in optax's `scale_by_schedule`, the schedule is evaluated at the step count before the
increment: the $k$-th `update()` reads `schedule(k - 1)`, so the first update uses
`schedule(0)`. As in optax's `scale_by_adam`, Adam's bias correction uses the count after the
increment (`1 - beta**k`).

## See also

- [API reference: Optimizers](../api-reference/optimizers.md): the signatures of `riemannian_adam`, `riemannian_sgd`, `ManifoldParam` and `mark_manifold_param`, and how they differ from geoopt.
- [Neural network layers](nn-layers.md): the layer families.
- [Manifolds](manifolds.md#working-with-curvature): how learnable curvature works.
