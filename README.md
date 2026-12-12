<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/timoklein/hyperbolix/main/docs/assets/hyperbolix-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/timoklein/hyperbolix/main/docs/assets/hyperbolix-light.png">
    <img src="https://raw.githubusercontent.com/timoklein/hyperbolix/main/docs/assets/hyperbolix-light.png" alt="Hyperbolix" width="360">
  </picture>
</p>

<p align="center"><strong>Hyperbolic Deep Learning in JAX</strong></p>

<p align="center">
  <a href="https://github.com/timoklein/hyperbolix/actions/workflows/ci.yaml"><img src="https://github.com/timoklein/hyperbolix/actions/workflows/ci.yaml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/timoklein/hyperbolix/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python"></a>
  <a href="https://jax.dev"><img src="https://img.shields.io/badge/JAX-compatible-orange" alt="JAX"></a>
  <a href="https://github.com/timoklein/hyperbolix/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
</p>

Hyperbolix is a JAX library for hyperbolic deep learning. It provides manifold operations,
neural network layers and Riemannian optimizers, and is built on Flax NNX and Optax.

## What it contains

| Part | Contents |
|---|---|
| Manifolds | `Euclidean`, `Poincare`, `Hyperboloid`, `ProperVelocity`, `Stereographic` (signed curvature: hyperbolic, flat and spherical in one manifold), `Klein` (Beltrami–Klein ball: geodesics are straight chords, Einstein gyrovector operations), `HalfSpace` (Poincaré upper half-space: the height is the last coordinate, Möbius gyrovector operations through the Cayley transform) and `ProductManifold` (mixed curvature) |
| Learnable curvature | `LearnableCurvature`: a parameter with a reparameterization (softplus, log or signed identity) and an optional clamp. It trains with any `nnx.Optimizer`; no Riemannian optimizer is needed. |
| Layers | linear, convolutional, regression, attention, normalization, mixture-of-experts, vector-quantization, positional-encoding and proper-velocity layers, in `hyperbolix.nn` |
| Activations | ReLU, leaky ReLU and tanh for the Poincaré ball and the hyperboloid; Swish and GELU for the hyperboloid |
| Optimizers | Riemannian Adam and Riemannian SGD (`riemannian_adam`, `riemannian_sgd`), which detect manifold parameters automatically |
| Distributions | wrapped normal distributions |
| Dimensionality reduction | HoroPCA, CO-SNE and the Fréchet mean |

Manifold operations work on single points. Batch them with `jax.vmap` and compile them with
`jax.jit`.

## Installation

Hyperbolix needs Python 3.12 or higher, JAX 0.9 or higher, Flax 0.12.5 or higher and Optax
0.2.6 or higher.

```bash
pip install hyperbolix
# or, in a uv project:
uv add hyperbolix
```

To install from source:

```bash
git clone https://github.com/timoklein/hyperbolix.git
cd hyperbolix
uv sync  # or: pip install -e .
```

## Quick start

The example computes a distance on the Poincaré ball and passes a batch of ball points through
a layer.

```python
import jax
import jax.numpy as jnp
from flax import nnx
from hyperbolix.manifolds import Poincare
from hyperbolix.nn import PoincarePPLinear

# Plain Python manifold class (optionally float64); the curvature is passed at every call
poincare = Poincare()  # dtype=jnp.float64 also needs jax.config.update("jax_enable_x64", True)

# Manifold operations (single-point; use jax.vmap for batches)
x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, -0.1])
distance = poincare.dist(x, y, 1.0)

# Neural network layer
layer = PoincarePPLinear(in_dim=128, out_dim=64, input_space="manifold", rngs=nnx.Rngs(0))
v_batch = 0.1 * jax.random.normal(jax.random.PRNGKey(0), (8, 128))
x_batch = jax.vmap(poincare.expmap_0, (0, None))(v_batch, 1.0)  # (8, 128) ball points
output = layer(x_batch, 1.0)  # (8, 64)
```

### Mixed-curvature product spaces

A `ProductManifold` combines several manifolds, each with its own curvature. A point is the
concatenation of one point per factor.

```python
from hyperbolix.manifolds import ProductManifold, Hyperboloid, Poincare, Euclidean

# H^4 (ambient 5) × P^3 × E^4 — points live in R^12, each factor keeps its own curvature
product = ProductManifold(
    (Hyperboloid(), 5),
    (Poincare(), 3),
    (Euclidean(), 4),
)
cs = (1.0, 0.1, 0.0)  # per-factor curvatures, passed at call time
x = y = product.origin(cs, dim=product.total_dim)  # (12,) points
d = product.dist(x, y, cs)  # sqrt(sum d_i^2) over factors
```

To train the curvature of a factor, keep one `LearnableCurvature` per factor on your model and
pass their outputs as the sequence of curvatures (see [Learnable curvature](#learnable-curvature)).

## Key concepts

### Manifolds are plain classes

A manifold is a plain Python class, not an `nnx.Module`. It is instantiated with a dtype and
casts its arguments to that dtype. The curvature `c` is passed at every call, so it can be a
Python float or a traced `jax.Array` that a learnable parameter on your model produces.

```python
from hyperbolix.manifolds import Poincare

poincare = Poincare()  # dtype=jnp.float64 also needs jax_enable_x64
dist = poincare.dist(x, y, 1.0)  # (dim,) → scalar
```

### Batching

A manifold method works on a single point. To apply it to a batch, wrap it in `jax.vmap`.

```python
y_batch = jax.vmap(poincare.expmap_0, (0, None))(
    0.1 * jax.random.normal(jax.random.PRNGKey(1), (8, 128)), 1.0
)
distances = jax.vmap(poincare.dist, in_axes=(0, 0, None))(
    x_batch, y_batch, 1.0
)
```

### Learnable curvature

Put one `LearnableCurvature` module on your model for each distinct curvature, and call it to
obtain `c`. A manifold lies outside the NNX state, so one manifold instance can be reused
across calls and inside `nnx.scan` and `nnx.fori_loop`. The `parameterization` argument
selects how `c` is computed from the trained parameter:

| `parameterization` | Choose it when | Default clamp of `c` |
|---|---|---|
| `"log"` (default) | `c` may span orders of magnitude | `[init_c/10, init_c·10]`, which is `[0.1, 10]` at `init_c=1.0` |
| `"softplus"` | you want a bounded gradient near zero | the same |
| `"identity"` | the curvature is signed, as in `Stereographic` | `[-10, 10]` |

Pass `c_min=None, c_max=None` to switch the clamp off. Any standard Euclidean optimizer
updates the curvature.

```python
import optax
from flax import nnx
from hyperbolix import LearnableCurvature
from hyperbolix.nn import HyperboloidPLFCLinear


class Model(nnx.Module):
    def __init__(self, rngs):
        self.curvature = LearnableCurvature(init_c=1.0)  # one per distinct c
        self.fc = HyperboloidPLFCLinear(
            in_dim=33,
            out_dim=65,
            input_space="manifold",
            rngs=rngs,
        )

    def __call__(self, x):
        c = self.curvature()  # positive, clamped
        return self.fc(x, c)


model = Model(nnx.Rngs(0))

# Updated by any standard Euclidean optimizer — no Riemannian optimizer needed.
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## Documentation

The documentation is at <https://timoklein.github.io/hyperbolix/>.

- [Getting started](https://timoklein.github.io/hyperbolix/latest/getting-started/): installation and first examples.
- [User guides](https://timoklein.github.io/hyperbolix/latest/user-guide/manifolds/): manifolds, layers, optimizers, batching and
  numerical stability.
- [Migration to 2.0](https://timoklein.github.io/hyperbolix/latest/migration-2.0/): the breaking changes, and how to update code written
  for 1.7.
- [API reference](https://timoklein.github.io/hyperbolix/latest/api-reference/manifolds/): every class and function.
- [Developer guide](https://timoklein.github.io/hyperbolix/latest/developer-guide/): development setup and workflows.

To build the documentation locally, run `uv run python scripts/vendor_mathjax.py` once per
checkout, then `uv run mkdocs serve`.

## Citation

```bibtex
@software{hyperbolix2026,
  title = {Hyperbolix: Hyperbolic Deep Learning in JAX},
  author = {Klein, Timo and Lang, Thomas},
  year = {2026},
  url = {https://github.com/timoklein/hyperbolix}
}
```

## References

The library implements methods from these papers:

- Ganea et al. (2018): Hyperbolic Neural Networks
- Bécigneul & Ganea (2019): Riemannian Adaptive Optimization
- Gu et al. (2019): Learning Mixed-Curvature Representations in Product Spaces
- Nagano et al. (2019): Wrapped Normal Distribution on Hyperbolic Space
- Bachmann et al. (2020): Constant Curvature Graph Convolutional Networks
- Shimizu et al. (2021): Hyperbolic Neural Networks++
- Chami et al. (2021): HoroPCA: Hyperbolic Dimensionality Reduction via Horospherical Projections
- Guo et al. (2022): CO-SNE: Dimensionality Reduction and Visualization for Hyperbolic Data
- Chen et al. (2022): Fully Hyperbolic Neural Networks
- van Spengler et al. (2023): Poincaré ResNet
- Bdeir et al. (2024): Fully Hyperbolic CNNs
- Mao et al. (2024): Klein Model for Hyperbolic Neural Networks
- Yang et al. (2024): Hypformer: Exploring Efficient Transformer Fully in Hyperbolic Space
- Bdeir et al. (2025): Robust Hyperbolic Learning
- Chen, Song, Wu & Sebe (2025): Gyrogroup Batch Normalization
- Chen et al. (2025): HVQ-VAE: Variational auto-encoder with hyperbolic vector quantization
- Goswami et al. (2025): HyperVQ: MLR-based Vector Quantization in Hyperbolic Space
- He et al. (2025): HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts
- He, Yang & Ying (2025): Lorentzian Residual Neural Networks
- Bu et al. (2026): GGBall: Graph Generative Model on Poincaré Ball
- Klis et al. (2026): Fast and Geometrically Grounded Lorentz Neural Networks
- Chen et al. (2026): Proper Velocity Neural Networks
- Chen, Schölkopf & Sebe (2026): Hyperbolic Busemann Neural Networks
- Shi et al. (2026): Intrinsic Lorentz Neural Network
- Zhang et al. (2026): Klein Hyperbolic Metric Learning


The docstrings of the individual modules give the full references.

## Contributing

To contribute, read the
[developer guide](https://github.com/timoklein/hyperbolix/blob/main/DEVELOPER_GUIDE.md) for
the setup and the guidelines. For bugs or questions,
[open an issue](https://github.com/timoklein/hyperbolix/issues).

## License

MIT License. See LICENSE for details.
