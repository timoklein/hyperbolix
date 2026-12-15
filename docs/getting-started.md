# Getting started

This page installs hyperbolix, computes distances on the Poincaré ball, and builds a small
network.

## Installation

Hyperbolix needs Python 3.12 or higher, JAX 0.12.1 or higher (with CPU or GPU support), Flax NNX
0.12.10 or higher and Optax 0.2.6 or higher.

```bash
pip install hyperbolix
# or, in a uv project:
uv add hyperbolix

# from source:
git clone https://github.com/timoklein/hyperbolix.git
cd hyperbolix
uv sync  # or pip install -e .
```

For GPU support, install JAX with CUDA (`uv pip install "jax[cuda12]"`) and run your commands
with `uv run --no-sync ...`: a plain `uv run` first syncs the environment to the lockfile, which
removes the CUDA plugin. In a source checkout, `uv sync --dev` installs every dependency if an
import fails.

## Manifolds, curvature and batching

A manifold is a plain Python object that holds the operations of one geometry. Its methods work
on a single point; to apply one to a batch, wrap it in `jax.vmap`. The
[manifolds guide](user-guide/manifolds.md#choosing-a-manifold) says which of the eight manifold
classes suits which task.

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

poincare = Poincare()  # Poincare(dtype=jnp.float64) needs jax_enable_x64
c = 1.0

# One pair of points; proj makes sure they lie inside the ball
x = poincare.proj(jnp.array([0.1, 0.2]), c)
y = poincare.proj(jnp.array([0.3, -0.1]), c)
distance = poincare.dist(x, y, c)

# A batch: map over the points, broadcast c with None
x_batch = jax.random.normal(jax.random.PRNGKey(0), (100, 2)) * 0.3
y_batch = jax.random.normal(jax.random.PRNGKey(1), (100, 2)) * 0.3
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x_batch, c)
y_proj = jax.vmap(poincare.proj, in_axes=(0, None))(y_batch, c)
distances = jax.vmap(poincare.dist, in_axes=(0, 0, None))(x_proj, y_proj, c)  # (100,)

# Under jax.jit, keep c a traced argument: a new value then reuses the compiled function,
# and a learnable curvature receives gradients
dist_jit = jax.jit(poincare.dist)
d1 = dist_jit(x, y, 0.5)
d2 = dist_jit(x, y, 1.0)  # no recompilation
```

A manifold stores no curvature, so every call takes `c`. A positive `c` means sectional
curvature `-c`: a larger `c` is more curved, and the geometry approaches Euclidean space as `c`
approaches 0. The hyperbolic models require `c > 0` (`Poincare().dist` returns NaN at `c = 0`);
only `Stereographic` also accepts `c = 0` and `c < 0`. Start with a curvature between 0.1 and
1.0, since the best value depends on the problem, or learn it with `LearnableCurvature`
([Working with curvature](user-guide/manifolds.md#working-with-curvature)).

## Building a neural network

A layer takes a batch and the curvature `c` at call time. This network of two
`PoincarePPLinear` layers trains with the standard `optax.adam`.

```python
import jax
from flax import nnx
from hyperbolix.manifolds import Poincare
from hyperbolix.nn import PoincarePPLinear

poincare = Poincare()


class SimpleHypNet(nnx.Module):
    def __init__(self, rngs):
        self.layer1 = PoincarePPLinear(
            in_dim=32, out_dim=16, input_space="manifold", rngs=rngs
        )
        self.layer2 = PoincarePPLinear(
            in_dim=16, out_dim=8, input_space="manifold", rngs=rngs
        )

    def __call__(self, x, c=1.0):
        x = self.layer1(x, c)
        x = self.layer2(x, c)
        return x


model = SimpleHypNet(rngs=nnx.Rngs(0))

x = jax.random.normal(jax.random.PRNGKey(1), (10, 32)) * 0.3
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x, 1.0)

output = model(x_proj, c=1.0)
print(output.shape)  # (10, 8)
```

## NaN or `inf` values

If you see NaN or `inf` values, compute in float64: enable x64, and pass `dtype=jnp.float64` to
the manifolds and the layers. [Numerical stability](user-guide/numerical-stability/index.md)
says where float32 stops for each manifold and layer.

```python
import jax
import jax.numpy as jnp
from flax import nnx
from hyperbolix.manifolds import Poincare
from hyperbolix.nn import PoincarePPLinear

jax.config.update("jax_enable_x64", True)
poincare = Poincare(dtype=jnp.float64)
layer = PoincarePPLinear(
    in_dim=32, out_dim=16, input_space="manifold", dtype=jnp.float64, rngs=nnx.Rngs(0)
)
```

## Next steps

- [Manifolds](user-guide/manifolds.md): choosing a manifold, dimension conventions and
  learnable curvature.
- [Batching and JIT](user-guide/batching-jit.md): patterns for `jax.vmap` and `jax.jit`.
- [Neural network layers](user-guide/nn-layers.md): choosing and composing hyperbolic layers.
- [Training workflows](user-guide/training-workflows.md): a complete training loop and its
  hyperparameters.
- [API reference](api-reference/manifolds.md): every class and function.
