# Getting started

This page installs hyperbolix, computes a first distance, batches it, and builds a small
network.

## Installation

Hyperbolix needs Python 3.12 or higher, JAX 0.9 or higher (with CPU or GPU support), Flax NNX
0.12.5 or higher and Optax 0.2.6 or higher.

Install the package from PyPI:

```bash
pip install hyperbolix
# or, in a uv project:
uv add hyperbolix
```

Or install it from source:

```bash
git clone https://github.com/timoklein/hyperbolix.git
cd hyperbolix
uv sync  # or pip install -e .
```

For GPU support, install JAX with CUDA:

```bash
uv pip install "jax[cuda12]"
```

Then run your commands with `uv run --no-sync ...`. A plain `uv run` first syncs the
environment to the lockfile, which removes the CUDA plugin.

## A first distance

A manifold is a plain Python object that holds the operations of one geometry. The example
computes the distance between two points on the Poincaré ball:

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

# Create manifold instance (pass dtype=jnp.float64 with jax_enable_x64 for float64)
poincare = Poincare()

# Create two points
x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, -0.1])
c = 1.0  # Curvature

# Project to manifold (ensures points lie on the Poincare ball)
x_proj = poincare.proj(x, c)
y_proj = poincare.proj(y, c)

# Compute hyperbolic distance
distance = poincare.dist(x_proj, y_proj, c)
print(f"Distance: {distance:.4f}")
```

## Batching with `jax.vmap`

A manifold method works on a single point. To apply it to a batch, wrap it in `jax.vmap`:

```python
poincare = Poincare()
c = 1.0

# Batch of 100 points
x_batch = jax.random.normal(jax.random.PRNGKey(0), (100, 2)) * 0.3
y_batch = jax.random.normal(jax.random.PRNGKey(1), (100, 2)) * 0.3

# Project each point
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x_batch, c)
y_proj = jax.vmap(poincare.proj, in_axes=(0, None))(y_batch, c)

# Compute pairwise distances
distances = jax.vmap(poincare.dist, in_axes=(0, 0, None))(x_proj, y_proj, c)
print(f"Distances shape: {distances.shape}")  # (100,)
```

## Key concepts

### Manifolds

Hyperbolix has eight manifold classes:

| Class | Model | What is particular to it |
|---|---|---|
| `Euclidean` | flat space | a baseline |
| `Poincare` | Poincaré ball | conformal: angles are preserved |
| `Hyperboloid` | hyperboloid (Lorentz) model | unbounded, and the model with the most layers |
| `ProperVelocity` | proper-velocity model (Chen et al. 2026) | unconstrained coordinates in $\mathbb{R}^n$: no projection step, and the retraction is Euclidean |
| `Stereographic` | κ-stereographic model (Bachmann et al. 2020) | signed curvature: hyperbolic (`c > 0`), flat (`c = 0`) or spherical (`c < 0`) in one model |
| `Klein` | Beltrami–Klein ball (Mao et al. 2024; Zhang et al. 2026) | geodesics are straight chords, and the gyrovector operations are Einstein's |
| `HalfSpace` | Poincaré upper half-space | the height is the last coordinate, the origin is `e_n / √c`, and the gyrovector operations go through the Cayley transform |
| `ProductManifold` | product of several factor manifolds (Gu et al. 2019) | mixed curvature |

[Choosing a manifold](user-guide/manifolds.md#choosing-a-manifold) says which one suits which
task.

### Curvature

The curvature `c` sets how strongly the space curves. A positive `c` means sectional curvature
`-c`, so a larger `c` is more curved, and the geometry approaches Euclidean space as `c`
approaches 0. The hyperbolic models require `c > 0`: `Poincare().dist` returns NaN at `c = 0`.
Only `Stereographic` accepts `c = 0` and `c < 0` (see the
[Manifolds guide](user-guide/manifolds.md)).

Start with a curvature between 0.1 and 1.0; the best value depends on the problem. You can
also learn it with `LearnableCurvature`. A manifold stores no curvature, so pass `c` at every
call:

```python
poincare = Poincare()

dist_a = poincare.dist(x_proj[0], y_proj[0], 0.5)
dist_b = poincare.dist(x_proj[0], y_proj[0], 1.0)
```

### Smoothed distance on `Hyperboloid`

`Hyperboloid.dist` and `Hyperboloid.dist_0` take a keyword-only flag `smoothed`, which is
`False` by default. `smoothed=True` adds a small positive floor in quadrature, so that the
gradient is smooth at coincident points. Keep the flag static under `jax.jit`
(`static_argnames=["smoothed"]`). See
[A distance with a positive floor](user-guide/numerical-stability/derivatives-and-curvature.md#a-distance-with-a-positive-floor).

## Building a neural network

The example builds a network of two `PoincarePPLinear` layers. A layer takes a batch and the
curvature `c` at call time. This network trains with the standard `optax.adam`.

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

## Common issues

### Import errors

If an import fails in a source checkout, install all dependencies:

```bash
uv sync --dev
```

### NaN or `inf` values

If you see NaN or `inf` values, compute in float64: enable x64, and pass `dtype=jnp.float64` to
the manifolds and the layers.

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

[Numerical stability](user-guide/numerical-stability/index.md) says where float32 stops for
each manifold and layer.

### JIT compilation

Manifold methods can be compiled with `jax.jit`. Pass the curvature `c` as a traced argument,
not as a static one. The function is then not recompiled for a new `c`, and a learnable
curvature receives gradients.

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

poincare = Poincare()
x, y = jnp.array([0.1, 0.2]), jnp.array([0.3, -0.1])


@jax.jit
def forward(x, y, c):
    return poincare.dist(x, y, c)


d1 = forward(x, y, c=0.5)
d2 = forward(x, y, c=1.0)  # No recompilation needed
```

## Next steps

- [Manifolds guide](user-guide/manifolds.md): choosing a manifold, dimension conventions and
  learnable curvature.
- [Batching and JIT guide](user-guide/batching-jit.md): patterns for `jax.vmap` and `jax.jit`.
- [NN layers guide](user-guide/nn-layers.md): choosing and composing hyperbolic layers.
- [Training workflows](user-guide/training-workflows.md): a complete training loop and its
  hyperparameters.
- [API reference](api-reference/manifolds.md): every class and function.
