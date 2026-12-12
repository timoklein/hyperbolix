# Numerical stability

Hyperbolic space grows exponentially with the distance from the origin. A point far out
therefore has large coordinates, and float32 rounds away the detail that tells two far points
apart. Each model of hyperbolic space has a radius beyond which its operations lose accuracy, and
some operations and layers have limits of their own. This guide says where each limit lies and
what to do there. Which model to use for a task is a separate question, answered in
[Choosing a manifold](../manifolds.md#choosing-a-manifold).

Radii are given as the scaled radius `a = √c · d(0, x)`: the distance to the origin in units of
the curvature radius. A limit stated in `a` holds for every curvature `c`. `eps` is the machine
epsilon of the dtype (1.2e-7 for float32, 2.2e-16 for float64).

## How far each model reaches

--8<-- "docs/user-guide/numerical-stability/limits-by-manifold.md:reach"

## Which dtype to pick

Float32 is the default. Float64 is more exact and costs more compute; how much more depends on
the GPU. Pick the dtype by the largest scaled radius of your points:

```python
import jax
import jax.numpy as jnp

dist_0 = jax.vmap(lambda x: manifold.dist_0(x, c))
a_max = jnp.sqrt(c) * jnp.max(dist_0(points))
```

On the Poincaré ball the float32 error grows with `a`. The table gives the largest relative
error of `dist_0`, `logmap_0`, `expmap_0` and their round trip; compare it with the accuracy
your task needs.

| Largest `a` on the Poincaré ball | Largest float32 relative error | dtype |
|---|---|---|
| up to 7 | 1.5e-5 | float32 |
| 10 | 2.2e-4 | float32 for most operations; float64 where your task needs more accuracy than this |
| 12 | 1.1e-3 | float64 where your task needs more accuracy than this |
| within about 0.1 of 12.65 | the ball has capped some points | float64 is required |

On the hyperboloid the float32 error grows as `eps · sinh(a)` (first table above). The other models
are listed on [Limits by manifold](limits-by-manifold.md).

To compute in float64, enable JAX's x64 mode before building anything, then build the manifold
in float64, or pass `dtype` to the layer:

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from hyperbolix.manifolds import Poincare

manifold = Poincare(dtype=jnp.float64)
```

Casting only the data does nothing: a float32 manifold casts its inputs back to float32.
Without x64, a float64 manifold computes in float32 and only warns. A layer built with
`dtype=jnp.float64` keeps float32 parameters by default, which is the recommended setting:
the precision is lost in the manifold operations, not in the stored weights
([Float64 and the x64 mode](precision-on-gpus.md#float64-and-the-x64-mode)).

## Where to read on

| Page | Read it when |
|---|---|
| [Troubleshooting](troubleshooting.md) | you see a NaN loss, a stalled parameter, or results that differ between runs or devices |
| [Limits by manifold](limits-by-manifold.md) | you need the limit of one operation on one model |
| [Limits by layer](limits-by-layer.md) | a layer, an attention block or a head loses accuracy, or you pick between its options |
| [Precision on GPUs](precision-on-gpus.md) | you train on a GPU, in bfloat16 or with float64 |
| [Derivatives and curvature](derivatives-and-curvature.md) | you take second derivatives, differentiate at the origin or at coincident points, or learn the curvature |
