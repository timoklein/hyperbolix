<p align="center" markdown="1">
  ![Hyperbolix](assets/hyperbolix-light.png#only-light){ width="360" }
  ![Hyperbolix](assets/hyperbolix-dark.png#only-dark){ width="360" }
</p>

<p align="center"><strong>Hyperbolic Deep Learning in JAX</strong></p>

Hyperbolix is a JAX library for hyperbolic deep learning, built on Flax NNX and Optax; it does
not depend on PyTorch. Manifold operations work on single points: batch them with `jax.vmap`
and compile them with `jax.jit`. This documentation describes version 2.0.0. The
[changelog](changelog.md) lists the changes, and [Migration to 2.0](migration-2.0.md) shows how
to update code written for 1.7.

## What the library contains

| Part | Contents | Reference |
|---|---|---|
| Manifolds | `Poincare`, `Hyperboloid`, `ProperVelocity`, `Klein`, `HalfSpace`, `Stereographic` (signed curvature), `Euclidean`, `ProductManifold` (mixed curvature) | [Manifolds](api-reference/manifolds.md) |
| Learnable curvature | `LearnableCurvature`, trained by any Optax optimizer | [Utilities](api-reference/utils.md) |
| Layers | linear, convolutional, regression, attention, normalization, mixture-of-experts, vector-quantization and positional-encoding layers, on the hyperboloid, the Poincaré ball and in proper-velocity coordinates | [NN layers](api-reference/nn-layers/index.md) |
| Activations | ReLU, leaky ReLU and tanh on the ball and the hyperboloid; Swish and GELU on the hyperboloid | [Activations](api-reference/nn-layers/activations.md) |
| Optimizers | `riemannian_adam` and `riemannian_sgd`, for parameters that live on a manifold | [Optimizers](api-reference/optimizers.md) |
| Distributions | wrapped normal distributions, for probabilistic models | [Distributions](api-reference/distributions.md) |
| Dimensionality reduction | HoroPCA (Chami et al. 2021), CO-SNE (Guo et al. 2022, a hyperbolic t-SNE), the Fréchet mean | [Decomposition](api-reference/decomposition.md) |

## A first example

Install with `pip install hyperbolix` ([Getting started](getting-started.md) lists the
requirements and the install from source). The example computes one distance on the Poincaré
ball, then a batch of distances:

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

poincare = Poincare()  # float32; Poincare(dtype=jnp.float64) needs jax_enable_x64
c = 1.0

x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, -0.1])
distance = poincare.dist(x, y, c)

x_batch = jax.random.normal(jax.random.PRNGKey(0), (100, 2)) * 0.3
y_batch = jax.random.normal(jax.random.PRNGKey(1), (100, 2)) * 0.3
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x_batch, c)
y_proj = jax.vmap(poincare.proj, in_axes=(0, None))(y_batch, c)
distances = jax.vmap(poincare.dist, in_axes=(0, 0, None))(x_proj, y_proj, c)  # (100,)
```

[Getting started](getting-started.md) continues with a first network. The
[user guide](user-guide/manifolds.md) explains the concepts,
[Training workflows](user-guide/training-workflows.md) gives a complete training loop, and the
[API reference](api-reference/manifolds.md) documents every class and function.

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

The library implements methods from several research papers, among them Ganea et al. (2018),
"Hyperbolic Neural Networks"; Bécigneul & Ganea (2019), "Riemannian Adaptive Optimization
Methods"; and Bdeir et al. (2024), "Fully Hyperbolic Convolutional Neural Networks". The
docstrings of the individual modules cite the others. Hyperbolix is released under the MIT
License.
