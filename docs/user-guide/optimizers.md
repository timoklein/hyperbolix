# Riemannian Optimizers User Guide

Almost no Hyperbolix user needs a Riemannian optimizer. This page exists to tell
you when you're in the rare case that does.

For per-optimizer signatures, see the
[Optimizers API reference](../api-reference/optimizers.md).

## TL;DR

**Use `optax.adam` (or any Euclidean Optax optimizer).** That includes:

- All modern NN layers — `HTCLinear`, `FGGLinear`, `HypConv2DHyperboloid*`,
  `HypLinearHyperboloidPLFC`, `HypLinearPoincarePP`, `HypLinearPV`, all
  attention / normalization / regression heads.
- Learnable curvature (via the `LearnableCurvature` module).

**The exceptions** are the layers that store a parameter *on the manifold*. They
need `riemannian_adam` (or `riemannian_sgd`):

- The legacy Ganea-style Poincaré layers (`HypLinearPoincare`,
  `HypRegressionPoincare`) parameterize their **bias** *directly on the Poincaré
  ball* (the kernel stays Euclidean). You can usually just migrate to the `PP`
  equivalents and stay with `optax.adam`.
- `LorentzEmbedding` with its default `parameterization="manifold"` stores its
  table as points on the hyperboloid. One `optax.adam` step moves the rows off
  the hyperboloid. `parameterization="spatial"` stores a Euclidean table and
  works with `optax.adam`.

## When to Use What

| Setup | Optimizer |
|---|---|
| Any modern hyperbolic NN (HTC, FGG, HCat, PP, HRC, PV) | `optax.adam` |
| Learnable curvature (any manifold) | `optax.adam` |
| Mixed Euclidean / hyperbolic networks | `optax.adam` |
| Legacy `HypLinearPoincare` / `HypRegressionPoincare` | `riemannian_adam` |
| `LorentzEmbedding` (default `parameterization="manifold"`) | `riemannian_adam` |

That's the whole decision.

## Why Modern Layers Don't Need Riemannian Optimization

Modern hyperbolic layers (HTC, FGG, HNN++, HCat, PV) store their weights as
**Euclidean tensors** and apply the hyperbolic transformation inside the
forward pass. The weights themselves never live on a manifold — they're just
flat parameter tensors with Euclidean gradients. Standard Adam handles them
correctly.

```python
import optax
from flax import nnx

# Standard setup — works for every modern layer family
model = HTCClassifier(...)
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## Learnable Curvature Is Also Euclidean

A common confusion: surely learnable curvature needs Riemannian optimization?
No. The `LearnableCurvature` module stores a plain Euclidean `nnx.Param`
that is reparameterized at call time — via `"log"` (default,
`c = exp(raw)`, scale-invariant gradient), `"softplus"` (`c = softplus(raw)`,
bounded gradient near zero), or `"identity"` (`c = raw`, an unconstrained **signed** curvature for the
`Stereographic` manifold) — to produce the curvature value. It gets a normal
Euclidean gradient and a normal Adam update — there's nothing to project,
nothing on a manifold.

```python
from hyperbolix import LearnableCurvature

class Model(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.curvature = LearnableCurvature(init_c=1.0)  # raw is a plain nnx.Param
        ...

optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
# Curvature is updated by Adam alongside all other parameters.
```

## The Legacy Ganea Exception

`HypLinearPoincare` and `HypRegressionPoincare` (Ganea et al. 2018) store
their **bias** as a point on the Poincaré ball (the kernel stays a plain
Euclidean `nnx.Param`). Each gradient step on that bias needs to respect the
ball constraint, which is exactly what `riemannian_adam` provides. The
constructors already tag the bias with `ManifoldParam` internally, so using
them is just:

```python
from hyperbolix.optim import riemannian_adam
from hyperbolix.nn import PoincareGaneaLinear

model = PoincareGaneaLinear(
    in_dim=32, out_dim=16, rngs=rngs, input_space="manifold", c=1.0, dtype=poincare.dtype
)
optimizer = nnx.Optimizer(model, riemannian_adam(1e-3), wrt=nnx.Param)
```

Pass the curvature you call the layer with to the constructor too: a float
(`curvature=0.1`), or, for a learnable curvature, the `LearnableCurvature`
module itself. The optimizer's bias update uses it, not the call-time `c`.

```python
from hyperbolix import LearnableCurvature


class Model(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.curvature = LearnableCurvature(init_c=0.1)
        self.fc = PoincareGaneaLinear(
            in_dim=32,
            out_dim=16,
            rngs=rngs,
            c=self.curvature,
            input_space="manifold",
            dtype=poincare.dtype,
        )

    def __call__(self, x):
        return self.fc(x, self.curvature())


model = Model(rngs=nnx.Rngs(0))
optimizer = nnx.Optimizer(model, riemannian_adam(1e-3), wrt=nnx.Param)  # also updates the curvature
```

The optimizer reads `c` from the parameters it updates, so the curvature's
parameter must be among them (`wrt=nnx.Param` covers it). Each step moves the
bias at the `c` its gradient was computed with, then carries it onto the
manifold of the updated `c` (`proj` onto the new ball or sheet, with the first
moment moved along). Two spellings are errors:

- Any callable other than a `LearnableCurvature`, such as
  `lambda: self.curvature()` or an `nnx.Param` holding `c`, raises `TypeError`
  at construction. Through 1.5 it was accepted, but under `nnx.jit` the closure
  is traced once, so the optimizer kept stepping at the `c` from trace time.
- A `LearnableCurvature` whose parameter the optimizer does not update (left out
  by `wrt`, by an `optax.masked` mask, or by another branch of
  `optax.multi_transform`) raises `ValueError` naming the parameter when the
  optimizer is built. To hold `c` fixed, give the layer a float curvature.

The reverse case, a point left out while its curvature is trained, raises
nothing. The optimizer carries only the points in its own parameter tree. A
frozen point that stays in that tree (a `None` gradient) takes no step but is
still carried onto the new `c`. A `ManifoldParam` excluded from the tree (by
`wrt`, by an `optax.masked` mask, by another `multi_transform` branch, or by a
separate optimizer, as a frozen pretrained table often is) stays where it is
while its `c` moves. On the
hyperboloid it is off the sheet of the current `c` after the first change; on
the Poincaré ball it is outside once a growing `c` shrinks the ball past it.
Nothing warns about it. Keep such a point in the same Riemannian optimizer as
its curvature (with `optax.multi_transform`, in the same branch), or project it
yourself after each step:

```python
optimizer.update(model, grads)
model.table[...] = poincare.proj_batch(model.table[...], model.curvature())
```

Put the Riemannian optimizer last in an `optax.chain`: its manifold updates are
exact moves on the manifold, which a later rescaling or clipping would undo.
To split the parameters between optimizers, use `optax.multi_transform`, for
example the manifold parameters and their curvature to `riemannian_adam` and
everything else to `optax.adam`. `optax.masked` works too, but it passes the
parameters outside its mask through unchanged (the raw gradient becomes their
update), so give those their own transform.

No manual tagging step is required for these built-in layers. The same holds
for `LorentzEmbedding`: its default table is a `ManifoldParam` on the
hyperboloid at the `c` given to its constructor. If you're
writing your **own** manifold-valued parameter instead — e.g. a hyperbolic
embedding table — that's when you reach for `ManifoldParam` (or the
`mark_manifold_param` convenience wrapper around an existing `nnx.Param`)
yourself:

```python
from hyperbolix.optim import ManifoldParam

# Tag your own manifold-valued parameter during model init
self.embedding = ManifoldParam(init_value, manifold=poincare, c=0.1)
```

The optimizer walks the model state, applies Riemannian updates wherever it
finds a `ManifoldParam` tag, and falls back to standard Adam everywhere else.
You don't need separate optimizers for the Euclidean and manifold parts.

!!! note "Storage vs. compute dtype"
    The Riemannian update math (`egrad2rgrad`, `expmap`, `ptransp`) runs in
    the **manifold's dtype**, but the returned parameter updates and the
    momentum buffers are cast back to the **parameter's storage dtype**. A
    float32 `ManifoldParam` paired with a `Poincare(dtype=jnp.float64)`
    manifold therefore gets float64-precision geometry while its weights and
    optimizer state stay float32. See
    [Numerical Stability](numerical-stability/precision-on-gpus.md#float64-and-the-x64-mode).

!!! tip "Prefer the `PP` migration"
    If you're picking the legacy Ganea layer for new work, almost always swap
    it for `HypLinearPoincarePP` / `HypRegressionPoincarePP` instead. The
    `PP` variants compute the same operation with Euclidean weights, removing
    the need for Riemannian optimization entirely. The numerics are typically
    cleaner and the optimizer setup is simpler.

## Learning-Rate Schedules

Both optimizers accept an `optax.Schedule` (any `count -> lr` callable) in
place of a float, and re-read it on every `update()`:

```python
import optax
from hyperbolix.optim import riemannian_adam

schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3, warmup_steps=100, decay_steps=10_000
)
optimizer = nnx.Optimizer(model, riemannian_adam(schedule), wrt=nnx.Param)
```

The schedule is resolved at the **pre-increment** step count, matching optax's
`scale_by_schedule`: the k-th `update()` reads `schedule(k - 1)`, so the very
first update uses `schedule(0)`. Adam-style bias correction deliberately keeps
the post-increment count (`1 - beta**k`), which is also what optax's
`scale_by_adam` does — the two are different counters by design. Constant
learning rates are unaffected by this distinction.

!!! warning "Behavior change after v1.0.0"
    Through v1.0.0 the schedule was resolved at the post-increment count, so a
    warmup ran one step ahead of the equivalent optax setup and `schedule(0)`
    was never used. Runs that pinned a schedule against an optax baseline will
    shift by one step.

## Common Pitfalls

1. **Using `riemannian_adam` for HTC / FGG / PP / PV layers.** Adds compute
   for no benefit (and occasionally slightly worse numerics). Use
   `optax.adam`.
2. **Forgetting to tag a hand-rolled manifold-valued parameter.** The
   built-in legacy layers (`HypLinearPoincare`, `HypRegressionPoincare`)
   already self-tag their bias with `ManifoldParam` in `__init__` — there's
   nothing to do for them. The tag matters only when *you* add your own
   manifold-valued parameter (e.g. a hyperbolic embedding table stored as a
   plain `nnx.Param`): without `ManifoldParam` / `mark_manifold_param`,
   `riemannian_adam` falls back to Euclidean Adam on it: the update ignores
   the ball's metric and can step the values off the ball.
3. **Expecting `riemannian_adam` to need a separate optimizer for the
   Euclidean parts.** It doesn't. One optimizer with `wrt=nnx.Param` handles
   everything; dispatch is via the `ManifoldParam` tag.

## See Also

- **[API Reference: Optimizers](../api-reference/optimizers.md)** — full
  signatures for `riemannian_adam`, `riemannian_sgd`, `ManifoldParam`,
  `mark_manifold_param`.
- **[NN Layers Guide](nn-layers.md)** — layer-family overview, including
  which families use Euclidean weights.
- **[Manifolds Guide](manifolds.md#working-with-curvature)** — learnable
  curvature mechanics.
