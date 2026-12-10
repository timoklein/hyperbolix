# Riemannian Optimizers User Guide

Most Hyperbolix models do not need a Riemannian optimizer. This page explains
when standard Optax optimizers apply and when to use `riemannian_adam` or
`riemannian_sgd`.

For per-optimizer signatures, see the
[Optimizers API reference](../api-reference/optimizers.md).

## TL;DR

**Use `optax.adam` (or any Euclidean Optax optimizer)** for:

- All Euclidean-parameterized NN layers — `HyperboloidHTCLinear`,
  `HyperboloidFGGLinear`, `HyperboloidFHCNNConv2D`, `HyperboloidILNNConv2D`,
  `HyperboloidPLFCLinear`, `PoincarePPLinear`, `PVLinear`, and all attention,
  normalization, and non-Ganea MLR heads.
- Learnable curvature via `LearnableCurvature`.

**Use `riemannian_adam` or `riemannian_sgd`** only when a parameter lives
directly on a manifold:

- The legacy Ganea-style Poincaré layers (`PoincareGaneaLinear`,
  `PoincareGaneaMLR`), which store their bias on the Poincaré ball (their
  kernel stays Euclidean). Prefer `PoincarePPLinear` and `PoincarePPMLR` to
  stay with `optax.adam`.
- `HyperboloidEmbedding` with its default `parameterization="manifold"`, which
  stores its token table on the hyperboloid. Passing
  `parameterization="spatial"` stores a Euclidean table that works with
  `optax.adam`.
- Custom parameters you tag with `ManifoldParam`.

## When to Use What

| Setup | Optimizer |
|---|---|
| Any modern hyperbolic NN (`HyperboloidHTCLinear`, `HyperboloidFGG*`, `HyperboloidPLFCLinear`, `PoincarePP*`, `PV*`, norms, attention) | `optax.adam` |
| `LearnableCurvature` (any manifold) | `optax.adam` |
| Mixed Euclidean and hyperbolic networks | `optax.adam` |
| Legacy `PoincareGaneaLinear` / `PoincareGaneaMLR` | `riemannian_adam` |
| `HyperboloidEmbedding` (`parameterization="manifold"`) | `riemannian_adam` |

## Why Modern Layers Do Not Need Riemannian Optimization

Modern hyperbolic layers store their weights as Euclidean tensors and apply the
hyperbolic map inside the forward pass. Because the parameters themselves live
in flat space, Euclidean gradients and standard Adam updates are exact.

```python
import optax
from flax import nnx

# Standard setup — works for every Euclidean-parameterized layer family
model = HTCClassifier(...)
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## Learnable Curvature Is Also Euclidean

`LearnableCurvature` stores a plain Euclidean `nnx.Param` and maps it to a
curvature at call time via `"log"` (default, `c = exp(raw)`), `"softplus"`
(`c = softplus(raw)`), or `"identity"` (`c = raw`, signed for `Stereographic`).
It receives a standard Euclidean gradient and updates cleanly with `optax.adam`:

```python
from flax import nnx
from hyperbolix import LearnableCurvature


class Model(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.curvature = LearnableCurvature(init_c=1.0)  # raw is a plain nnx.Param
        ...


optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## The Legacy Ganea Exception

`PoincareGaneaLinear` and `PoincareGaneaMLR` (Ganea et al. 2018) store their
bias on the Poincaré ball (while their kernel stays a plain `nnx.Param`), and
`HyperboloidEmbedding(parameterization="manifold")` stores its table on the
hyperboloid. Their constructors tag those parameters with `ManifoldParam`
internally:

```python
from flax import nnx
from hyperbolix.nn import PoincareGaneaLinear
from hyperbolix.optim import riemannian_adam

model = PoincareGaneaLinear(
    in_dim=32, out_dim=16, input_space="manifold", c=1.0, rngs=nnx.Rngs(0)
)
optimizer = nnx.Optimizer(model, riemannian_adam(1e-3), wrt=nnx.Param)
```

Pass the curvature you call the layer with to the constructor too: either a
float (`c=0.1`), or, for learnable curvature, the `LearnableCurvature` module
itself. The optimizer reads `c` from that tag during each update rather than
from the call-time argument:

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

The optimizer reads `c` from the parameter tree it updates, so the curvature's
parameter must be included (`wrt=nnx.Param` covers it). Each step moves the
manifold parameter at the `c` its gradient was computed with, then carries it
onto the manifold of the updated `c` (`proj` onto the new ball or sheet, with
the first moment transported along). Two spellings raise errors:

- Any callable other than a `LearnableCurvature` (such as
  `lambda: self.curvature()` or an `nnx.Param` holding `c`) raises `TypeError`
  at construction, because under `nnx.jit` a closure would be traced once and
  keep stepping at the trace-time curvature.
- A `LearnableCurvature` whose parameter is not updated by the optimizer (left
  out by `wrt`, an `optax.masked` mask, or another branch of
  `optax.multi_transform`) raises `ValueError` naming the parameter when the
  optimizer is built. Pass a float `c` to hold curvature fixed.

The reverse case — a manifold parameter excluded from the optimizer tree while
its `LearnableCurvature` is trained — raises nothing. A frozen point that stays
in the optimizer tree (with a `None` gradient) takes no step but is still
carried onto the new `c`. A `ManifoldParam` excluded from the tree stays where
it is while `c` moves, leaving it off the sheet on the hyperboloid or outside
the ball on Poincaré. Keep such parameters in the same Riemannian optimizer
branch as their curvature, or project them after each step:

```python
optimizer.update(model, grads)
model.table[...] = poincare.proj_batch(model.table[...], model.curvature())
```

### Composing with Optax Transforms

Put `riemannian_adam` or `riemannian_sgd` last in an `optax.chain`: its
manifold updates are exact moves on the manifold, which a later rescaling or
clipping transform would undo. To split parameters across optimizers, use
`optax.multi_transform` (putting manifold parameters and their
`LearnableCurvature` in the Riemannian branch and Euclidean parameters in
another branch). If you use `optax.masked`, give the unmasked complement its
own transform so raw gradients are not applied directly.

From optax 0.2.7, `optax.MultiSteps` accumulates gradients in float32 unless
`accumulator_dtype=jnp.float64` is passed; float64 training with a Riemannian
optimizer under `MultiSteps` needs that argument.

### Tagging Your Own Parameters

No manual tagging is needed for built-in layers. When you define your own
manifold-valued parameter (such as a custom embedding table), wrap it with
`ManifoldParam` (or `mark_manifold_param` for an existing `nnx.Param`):

```python
from hyperbolix.optim import ManifoldParam

self.embedding = ManifoldParam(init_value, manifold=poincare, c=0.1)
```

`riemannian_adam` and `riemannian_sgd` walk the model state, apply Riemannian
updates to every `ManifoldParam` leaf, and apply standard Euclidean Adam or SGD
to all other `nnx.Param` leaves. You do not need a separate optimizer for the
Euclidean parameters.

!!! note "Storage vs. compute dtype"
    The Riemannian update math (`egrad2rgrad`, `expmap`, `ptransp`) runs in the
    manifold's `dtype`, and the returned parameter updates and momentum buffers
    are cast back to the parameter's storage dtype. A float32 `ManifoldParam`
    paired with `Poincare(dtype=jnp.float64)` therefore runs float64 geometry
    while keeping weights and optimizer state in float32. See
    [Precision on GPUs](numerical-stability/precision-on-gpus.md#float64-and-the-x64-mode).

!!! tip "Prefer `PoincarePPLinear` and `PoincarePPMLR`"
    For new Poincaré models, prefer `PoincarePPLinear` and `PoincarePPMLR` over
    `PoincareGaneaLinear` and `PoincareGaneaMLR`. The PP layers keep all
    parameters Euclidean, work with `optax.adam`, and support closed-form
    tangent scoring.

## Differs from the Reference

Compared with geoopt's Riemannian optimizers, `riemannian_sgd` and
`riemannian_adam` default to the exact exponential map (`use_expmap=True`; pass
`use_expmap=False` for geoopt's first-order retraction) and initialize the SGD
momentum buffer to zeros following optax conventions. Options such as
`weight_decay`, `dampening`, `nesterov`, `amsgrad`, and `stabilize` are
omitted; `stabilize` is unnecessary because every step already ends on the
manifold via `expmap`/`retraction` and parallel transport. In
`riemannian_adam`, the second moment computes the same `tangent_inner(g, g)`
EMA as geoopt but stores one scalar per manifold point (`(..., 1)`) instead of
broadcasting across coordinates.

## Learning-Rate Schedules

Both optimizers accept an `optax.Schedule` (any `count -> lr` callable) in
place of a float and evaluate it on every `update()`:

```python
import optax
from flax import nnx
from hyperbolix.optim import riemannian_adam

schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3, warmup_steps=100, decay_steps=10_000
)
optimizer = nnx.Optimizer(model, riemannian_adam(schedule), wrt=nnx.Param)
```

The schedule is evaluated at the pre-increment step count, matching optax's
`scale_by_schedule`: the $k$-th `update()` reads `schedule(k - 1)`, so the
first update uses `schedule(0)`. Adam bias correction uses the post-increment
count (`1 - beta**k`), matching optax's `scale_by_adam`.

## Common Pitfalls

1. **Using `riemannian_adam` for Euclidean-weighted layers.** It adds overhead
   with no benefit for `HyperboloidHTCLinear`, `HyperboloidFGGLinear`,
   `PoincarePPLinear`, `PVLinear`, or other Euclidean-weighted layers; use
   `optax.adam`.
2. **Forgetting to tag a custom manifold-valued parameter.** Built-in layers
   (`PoincareGaneaLinear`, `PoincareGaneaMLR`, `HyperboloidEmbedding`) tag
   their manifold parameters automatically. Custom manifold tables left as a
   plain `nnx.Param` receive Euclidean Adam steps and can leave the manifold.
3. **Creating a separate optimizer for Euclidean parameters.** One
   `nnx.Optimizer(..., riemannian_adam(...), wrt=nnx.Param)` handles both
   `ManifoldParam` and plain `nnx.Param` leaves via metadata dispatch.

## See Also

- **[API Reference: Optimizers](../api-reference/optimizers.md)** — full
  signatures for `riemannian_adam`, `riemannian_sgd`, `ManifoldParam`, and
  `mark_manifold_param`.
- **[NN Layers Guide](nn-layers.md)** — layer-family overview, including which
  families use Euclidean weights.
- **[Manifolds Guide](manifolds.md#working-with-curvature)** — learnable
  curvature mechanics.
