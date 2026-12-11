# Embedding

`HyperboloidEmbedding` is a token embedding table whose rows are points on the hyperboloid; it is
the `LorentzEmbeddings` table of HELM (He et al. 2025). It has two parameterizations:

| `parameterization` | Stored table | Optimizer |
|---|---|---|
| `"manifold"` (default) | a `ManifoldParam` table of ambient points, built by `hyperboloid_embedding_init` | [`riemannian_adam`](../optimizers.md) |
| `"spatial"` | a Euclidean table of spatial coordinates; the forward pass rebuilds the time coordinate | any Euclidean optimizer |

Under `parameterization="manifold"`, `emb(ids, c)` scales the looked-up ambient rows by
`sqrt(c_table / c)`. When `c` is a traced array, for example the output of `LearnableCurvature`,
`c` receives a gradient through the embedding even where `c == c_table`. Passing the table's
Python float `emb.c` returns the stored rows unchanged, with no dependence on the curvature.

!!! note "Differs from the reference"
    `hyperboloid_embedding_init` draws the direction over the `dim - 1` spatial coordinates and returns `expmap_0((0, radius·u))`, so every row lies at geodesic radius `radius` (`init_radius=1.0` in `HyperboloidEmbedding`), where HELM normalizes over all `dim` coordinates, time included, and passes a non-tangent vector to `expmap0`.
    `HyperboloidEmbedding` has no learned positional table, which HELM offers as an option and HELM-MiCE turns off (`posit_embed=False`).
    Under `parameterization="spatial"`, `spatial_to_hyperboloid` maps the `N(0, 1)` spatial table onto the call-time curvature `c`; pass the table's `c` to match HELM.

::: hyperbolix.nn.HyperboloidEmbedding
    options:
      heading_level: 3

::: hyperbolix.nn.hyperboloid_embedding_init
    options:
      heading_level: 3

## Example

```python
import jax.numpy as jnp
from flax import nnx
from hyperbolix.nn import HyperboloidEmbedding
from hyperbolix.optim import riemannian_adam

emb = HyperboloidEmbedding(num_embeddings=100, dim=9, rngs=nnx.Rngs(0), c=1.0)
ids = jnp.array([[3, 7, 7], [1, 0, 42]])
points = emb(ids, 1.0)  # (2, 3, 9) on the hyperboloid at c = 1
points_c2 = emb(ids, 2.0)  # the same rows mapped onto the c = 2 sheet

# The manifold table takes a Riemannian step; other nnx.Params take a plain Adam step.
optimizer = nnx.Optimizer(emb, riemannian_adam(1e-3), wrt=nnx.Param)
```
