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

Hyperbolix is a JAX library for hyperbolic deep learning, built on Flax NNX and Optax. It
provides manifold operations, neural network layers, Riemannian optimizers, distributions and
dimensionality reduction.

## What it contains

| Part | Contents |
|---|---|
| Manifolds | `Poincare`, `Hyperboloid`, `ProperVelocity`, `Klein`, `HalfSpace`, `Stereographic` (signed curvature), `Euclidean` and `ProductManifold` (mixed curvature) |
| Learnable curvature | `LearnableCurvature`, trained by any Optax optimizer |
| Layers (`hyperbolix.nn`) | linear, convolutional, regression, attention, normalization, mixture-of-experts, vector-quantization and positional-encoding layers on the hyperboloid, the Poincaré ball and in proper-velocity coordinates, and activations |
| Optimizers | `riemannian_adam` and `riemannian_sgd`, for parameters that live on a manifold |
| Distributions | wrapped normal distributions and a uniform distribution on the Poincaré ball |
| Dimensionality reduction | HoroPCA, CO-SNE and the Fréchet mean |

## Installation

Hyperbolix needs Python 3.12 or higher, JAX 0.12.1 or higher, Flax 0.12.10 or higher and Optax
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

A manifold is a plain Python class that stores no curvature: every call takes the curvature
`c`. Its methods work on single points; batch them with `jax.vmap`. Layers take batches and `c`
at call time.

```python
import jax
import jax.numpy as jnp
from flax import nnx
from hyperbolix.manifolds import Poincare
from hyperbolix.nn import PoincarePPLinear

poincare = Poincare()  # dtype=jnp.float64 also needs jax.config.update("jax_enable_x64", True)

x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, -0.1])
distance = poincare.dist(x, y, 1.0)

layer = PoincarePPLinear(in_dim=128, out_dim=64, input_space="manifold", rngs=nnx.Rngs(0))
v_batch = 0.1 * jax.random.normal(jax.random.PRNGKey(0), (8, 128))
x_batch = jax.vmap(poincare.expmap_0, (0, None))(v_batch, 1.0)  # (8, 128) ball points
output = layer(x_batch, 1.0)  # (8, 64)
```

A `ProductManifold` combines several manifolds, each with its own curvature; a point is the
concatenation of one point per factor:

```python
from hyperbolix.manifolds import ProductManifold, Hyperboloid, Poincare, Euclidean

# H^4 (ambient 5) × P^3 × E^4: points live in R^12
product = ProductManifold((Hyperboloid(), 5), (Poincare(), 3), (Euclidean(), 4))
cs = (1.0, 0.1, 0.0)  # one curvature per factor
x = y = product.origin(cs, dim=product.total_dim)
d = product.dist(x, y, cs)  # sqrt(sum d_i^2) over the factors
```

### Learnable curvature

Put one `LearnableCurvature` module on your model for each distinct curvature, and call it to
obtain `c`. The default `parameterization="log"` and `"softplus"` keep `c` positive and clamp it
to `[init_c/10, init_c·10]`; `"identity"` gives the signed curvature of `Stereographic`, clamped
to `[-10, 10]`. Pass `c_min=None, c_max=None` to remove the clamp. Any Optax optimizer trains
the curvature. For a `ProductManifold`, pass one `LearnableCurvature` output per factor.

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
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## Documentation

The documentation is at <https://timoklein.github.io/hyperbolix/>:
[getting started](https://timoklein.github.io/hyperbolix/latest/getting-started/), the
[user guides](https://timoklein.github.io/hyperbolix/latest/user-guide/manifolds/) (manifolds,
layers, optimizers, batching, numerical stability), the
[migration guide from 1.7 to 2.0](https://timoklein.github.io/hyperbolix/latest/migration-2.0/),
the [API reference](https://timoklein.github.io/hyperbolix/latest/api-reference/manifolds/) and
the [developer guide](https://timoklein.github.io/hyperbolix/latest/developer-guide/). To build
it locally, run `uv run python scripts/vendor_mathjax.py` once per checkout, then
`uv run mkdocs serve`.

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

The [developer guide](https://github.com/timoklein/hyperbolix/blob/main/DEVELOPER_GUIDE.md)
has the setup and the guidelines. For bugs or questions,
[open an issue](https://github.com/timoklein/hyperbolix/issues).

## License

MIT License. See LICENSE for details.
