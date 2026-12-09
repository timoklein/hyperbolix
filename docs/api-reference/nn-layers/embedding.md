# Embedding

`HyperboloidEmbedding` is a token embedding table whose rows are points on the
hyperboloid (the `LorentzEmbeddings` table of HELM, He et al. 2025). Two
parameterizations are available: a `ManifoldParam` table of ambient points trained with
[`riemannian_adam`](../optimizers.md) (`parameterization="manifold"`), or a Euclidean
table of spatial coordinates whose time coordinate is rebuilt in the forward pass and
trained with any Euclidean optimizer (`parameterization="spatial"`).
`hyperboloid_embedding_init` builds the manifold-parameterized table.

Under `parameterization="manifold"`, calling `emb(ids, c)` scales the looked-up ambient
rows by `sqrt(c_table / c)`. When `c` is a traced array (for example, the output of
`LearnableCurvature`), `c` receives a gradient through the embedding even where
`c == c_table`; passing the table's Python float `emb.c` returns the stored rows
unchanged with no curvature dependence.

!!! note "Differs from the reference"
    `hyperboloid_embedding_init` normalizes directions over the `dim - 1` spatial coordinates only and applies `expmap_0((0, init_radius·u))`, giving exact geodesic radius `init_radius=1.0`, whereas HELM normalizes over all `dim` coordinates (including the time slot) and passes a non-tangent vector to `expmap0`. `HyperboloidEmbedding` omits HELM's optional learned positional table (`posit_embed=False` in HELM-MiCE). Under `parameterization="spatial"`, `spatial_to_hyperboloid` maps the `N(0, 1)` spatial table onto the call-time curvature `c` (pass `c` equal to the table's `c` to match HELM).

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
