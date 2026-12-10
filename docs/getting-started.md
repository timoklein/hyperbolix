# Getting Started

This guide helps you install Hyperbolix and run your first examples.

## Installation

### Requirements

- Python 3.12 or higher
- JAX 0.9+ (with CPU or GPU support)
- Flax NNX 0.12.5+
- Optax 0.2.6+

### Install from PyPI

```bash
pip install hyperbolix
# or, in a uv project:
uv add hyperbolix
```

### Install from Source

```bash
git clone https://github.com/timoklein/hyperbolix.git
cd hyperbolix
uv sync  # or pip install -e .
```

For GPU support, install JAX with CUDA:

```bash
uv pip install "jax[cuda12]"
```

Then run with `uv run --no-sync ...` so the lockfile sync does not remove the
CUDA plugin.

## Quick Start: Distance Computation

Compute distances on the Poincaré ball:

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

## Batching with vmap

Hyperbolix uses a **vmap-native API**: manifold methods operate on single
points, and you batch them with `jax.vmap`:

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

## Key Concepts

### Manifolds

Hyperbolix provides eight manifold types:

- **`Euclidean`**: Flat space (baseline)
- **`Poincare`**: Conformal ball model (angles preserved)
- **`Hyperboloid`**: Lorentz model (unbounded, broadest layer support)
- **`ProperVelocity`**: Unconstrained $\mathbb{R}^n$ model (Chen et al. 2026) — no projection step, Euclidean retraction
- **`Stereographic`**: Signed curvature — hyperbolic (`c > 0`), flat (`c = 0`), or spherical (`c < 0`) in one model (Bachmann et al. 2020)
- **`Klein`**: Beltrami–Klein ball model — geodesics are straight chords, Einstein gyrovector operations (Mao et al. 2024; Zhang et al. 2026)
- **`HalfSpace`**: Poincaré upper half-space model — height is the last coordinate, origin is `e_n / √c`, and gyrovector operations go through the Cayley transform
- **`ProductManifold`**: Mixed-curvature composition of several factor manifolds (Gu et al. 2019)

### Curvature Parameter

The curvature `c` controls how strongly the space curves (`c > 0` gives
sectional curvature `-c`):

- `c → 0`: the geometry approaches Euclidean space. Hyperbolic models require `c > 0` (`Poincare().dist` returns NaN at `c = 0`); only `Stereographic` accepts `c = 0` and `c < 0` (see the [Manifolds guide](user-guide/manifolds.md)).
- Larger `c` makes the space more curved.

Start with a curvature between 0.1 and 1.0 as a problem-dependent
hyperparameter, or learn it with `LearnableCurvature`. Manifolds store no
curvature; pass `c` explicitly at every call:

```python
poincare = Poincare()

dist_a = poincare.dist(x_proj[0], y_proj[0], 0.5)
dist_b = poincare.dist(x_proj[0], y_proj[0], 1.0)
```

### Smoothed Distance on `Hyperboloid`

`Hyperboloid.dist` and `Hyperboloid.dist_0` accept a keyword-only
`smoothed=False` flag. Setting `smoothed=True` adds a small positive floor in
quadrature for smooth gradients at coincident points; keep it static under
`jax.jit` (`static_argnames=["smoothed"]`). See the
[Numerical Stability guide](user-guide/numerical-stability/derivatives-and-curvature.md#a-distance-with-a-positive-floor).

## Building a Neural Network

A 2-layer hyperbolic network using `PoincarePPLinear` (works with standard
`optax.adam`):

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

## Next Steps

- **[Manifolds Guide](user-guide/manifolds.md)**: Choosing a manifold, dimension conventions, and learnable curvature.
- **[Batching & JIT Guide](user-guide/batching-jit.md)**: `jax.vmap` and `jax.jit` patterns.
- **[NN Layers Guide](user-guide/nn-layers.md)**: Choosing and composing hyperbolic layers.
- **[Training Workflows](user-guide/training-workflows.md)**: End-to-end training loop and hyperparameters.
- **[API Reference](api-reference/manifolds.md)**: Complete function documentation.

## Common Issues

### Import Errors

If you see import errors, install all dependencies:

```bash
uv sync --dev
```

### Float32 Precision

If you see `NaN` or `inf` values, compute in float64: enable x64 and pass
`dtype=jnp.float64` to manifolds and layers.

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

See [Numerical Stability](user-guide/numerical-stability/index.md) for details.

### JIT Compilation

Manifold methods are JIT-compatible. Keep curvature `c` dynamic (not static) so
recompilation is avoided and learnable curvature receives gradients:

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
