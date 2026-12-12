<p align="center" markdown="1">
  ![Hyperbolix](assets/hyperbolix-light.png#only-light){ width="360" }
  ![Hyperbolix](assets/hyperbolix-dark.png#only-dark){ width="360" }
</p>

<p align="center"><strong>Hyperbolic Deep Learning in JAX</strong></p>

Hyperbolix is a JAX library for hyperbolic deep learning. It provides manifold operations,
neural network layers and Riemannian optimizers, and is built on Flax NNX and Optax. Manifold
operations work on single points: batch them with `jax.vmap` and compile them with `jax.jit`.
The library does not depend on PyTorch.

This documentation describes version 2.0.0, which is stable. The [changelog](changelog.md)
lists the changes, and [Migration to 2.0](migration-2.0.md) shows how to update existing code.

## What the library contains

| Part | Contents | Reference |
|---|---|---|
| Manifolds | `Euclidean`, `Poincare`, `Hyperboloid`, `ProperVelocity`, `Stereographic` (signed curvature: hyperbolic, flat and spherical in one manifold), `Klein` (Beltrami–Klein ball), `HalfSpace` (Poincaré upper half-space) and `ProductManifold` (mixed curvature) | [Manifolds](api-reference/manifolds.md) |
| Learnable curvature | `LearnableCurvature`: a parameter with a reparameterization (softplus, log or signed identity) and an optional clamp. It trains with any `nnx.Optimizer`. | [Utilities](api-reference/utils.md) |
| Layers | linear, convolutional, regression, attention, normalization, mixture-of-experts, vector-quantization and proper-velocity layers, in `hyperbolix.nn` | [NN layers](api-reference/nn-layers/index.md) |
| Activations | ReLU, leaky ReLU and tanh for the Poincaré ball and the hyperboloid; Swish and GELU for the hyperboloid | [Activations](api-reference/nn-layers/activations.md) |
| Optimizers | Riemannian Adam and Riemannian SGD (`riemannian_adam`, `riemannian_sgd`), which detect manifold parameters automatically | [Optimizers](api-reference/optimizers.md) |
| Distributions | wrapped normal distributions, for probabilistic models on hyperbolic manifolds | [Distributions](api-reference/distributions.md) |
| Dimensionality reduction | HoroPCA (Chami et al. 2021), CO-SNE (Guo et al. 2022, a hyperbolic t-SNE) and the Fréchet mean | [Decomposition](api-reference/decomposition.md) |

## Installation

Hyperbolix needs Python 3.12 or higher, JAX 0.9 or higher, Flax 0.12.5 or higher and Optax
0.2.6 or higher.

```bash
pip install hyperbolix
```

Or install from source:

```bash
git clone https://github.com/timoklein/hyperbolix.git
cd hyperbolix
uv sync  # or pip install -e .
```

## A first example

The example computes one distance on the Poincaré ball, then a batch of distances with
`jax.vmap`.

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

# Create manifold (float32 by default, float64 for higher precision)
poincare = Poincare()

# Create points on the Poincaré ball
x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, -0.1])
c = 1.0  # Curvature parameter

# Compute distance (single point operation)
distance = poincare.dist(x, y, c)
print(f"Distance: {distance}")

# Batch operations with vmap
x_batch = jax.random.normal(jax.random.PRNGKey(0), (100, 2)) * 0.3
y_batch = jax.random.normal(jax.random.PRNGKey(1), (100, 2)) * 0.3

# Project to manifold and compute pairwise distances
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x_batch, c)
y_proj = jax.vmap(poincare.proj, in_axes=(0, None))(y_batch, c)
distances = jax.vmap(poincare.dist, in_axes=(0, 0, None))(x_proj, y_proj, c)
```

## Where to go next

- [Getting started](getting-started.md): installation and first examples.
- [User guide](user-guide/manifolds.md): concepts and patterns, including learnable curvature
  and product manifolds.
- [Training workflows](user-guide/training-workflows.md): a complete training example.
- [API reference](api-reference/manifolds.md): every class and function.

## Citation

If you use Hyperbolix in your research, please cite:

```bibtex
@software{hyperbolix2026,
  title = {Hyperbolix: Hyperbolic Deep Learning in JAX},
  author = {Klein, Timo and Lang, Thomas},
  year = {2026},
  url = {https://github.com/timoklein/hyperbolix}
}
```

## License

MIT License. See LICENSE for details.

## Acknowledgments

The library implements methods from several research papers, among them Ganea et al. (2018),
"Hyperbolic Neural Networks"; Bécigneul & Ganea (2019), "Riemannian Adaptive Optimization
Methods"; and Bdeir et al. (2024), "Fully Hyperbolic Convolutional Neural Networks". The
docstrings of the individual modules cite the others.
