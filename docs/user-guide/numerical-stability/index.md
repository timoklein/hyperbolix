# Numerical stability

Use this guide to find where float32 or float64 stops being accurate for your model and layers,
and what to do there. Which model to use for a task is answered in
[Choosing a manifold](../manifolds.md#choosing-a-manifold).

Hyperbolic space grows exponentially with the distance from the origin, so a far point has large
coordinates, and float32 rounds away the detail that tells two far points apart. Radii are given
as the *scaled radius* `a = √c · d(0, x)`, the distance to the origin in units of the curvature
radius; a limit stated in `a` holds for every curvature `c`. `eps` is the machine epsilon of the
dtype (1.2e-7 for float32, 2.2e-16 for float64).

## How far each model reaches

--8<-- "docs/user-guide/numerical-stability/limits-by-manifold.md:reach"

## Which dtype to pick

Float32 is the default; float64 is more exact and costs more compute, by an amount that depends
on the GPU. Pick the dtype by the largest scaled radius of your points:

```python
import jax
import jax.numpy as jnp

dist_0 = jax.vmap(lambda x: manifold.dist_0(x, c))
a_max = jnp.sqrt(c) * jnp.max(dist_0(points))
```

On the Poincaré ball, the largest float32 relative error of `dist_0`, `logmap_0`, `expmap_0` and
their round trip grows with `a`:

| Largest `a` on the Poincaré ball | Largest float32 relative error | dtype |
|---|---|---|
| up to 7 | 1.5e-5 | float32 |
| 10 | 2.2e-4 | float32 for most operations; float64 where your task needs more accuracy than this |
| 12 | 1.1e-3 | float64 where your task needs more accuracy than this |
| within about 0.1 of 12.65 | the ball has capped some points | float64 is required |

On the hyperboloid the float32 error grows as `eps · sinh(a)`
([Hyperboloid](limits-by-manifold.md#hyperboloid)). To compute in float64, enable JAX's x64 mode
before building anything, then build the manifold in float64 or pass `dtype` to the layer;
casting only the data does nothing ([Float64 and the x64 mode](precision-on-gpus.md#float64-and-the-x64-mode)):

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from hyperbolix.manifolds import Poincare

manifold = Poincare(dtype=jnp.float64)
```

## Where to read on

| Page | Read it when |
|---|---|
| [Troubleshooting](troubleshooting.md) | you see a NaN loss, a stalled parameter, or results that differ between runs or devices |
| [Limits by manifold](limits-by-manifold.md) | you need the limit of one operation on one model |
| [Limits by layer](limits-by-layer.md) | a layer, an attention block or a head loses accuracy, or you pick between its options |
| [Precision on GPUs](precision-on-gpus.md) | you train on a GPU, in bfloat16 or with float64 |
| [Derivatives and curvature](derivatives-and-curvature.md) | you take second derivatives, differentiate at the origin or at coincident points, or learn the curvature |
