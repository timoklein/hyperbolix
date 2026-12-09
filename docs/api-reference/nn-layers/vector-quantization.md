# Vector Quantization

Hyperbolic VQ-VAE quantizer bottlenecks for the Poincaré ball. Both take encoder
features (Euclidean tangent vectors at the origin) and return a `PoincareVQOutput`
with the straight-through quantized vector for the decoder, the discrete code indices,
an auxiliary loss, and the codebook perplexity. The `dtype` argument controls both the
compute dtype and the output dtype (`out.quantized`, `out.z`, and `out.loss`); `None`
(default) uses the input's dtype. The encoder and decoder stay in user code — these
layers are *only* the quantization step. For when to pick each, see the
[NN Layers guide](../../user-guide/nn-layers.md#vector-quantization-poincare).

## Embedding VQ (HVQ-VAE, EMA codebook)

The codebook is an `nnx.Variable` **buffer** initialized from a zero-centered Gaussian
(`init_scale=1e-3`, projected at `c=1`), so `nnx.Optimizer(..., wrt=nnx.Param)` ignores
it — it moves only through `ema_update(z, indices, c)`, the hyperbolic weighted
gyromidpoint EMA (`ema_decay=0.99`) of GGBall (Bu et al. 2026). Call `ema_update` in
the train step **after** `optimizer.update`. The commitment loss defaults to
`commitment_weight * mean(d)` (Chen et al. 2025), and `squared_commitment=True` selects
`mean(d²)` (Bu et al. 2026); the STE copies gradients in tangent space. Set
`dead_code_revival=True` (with a `reset_key`) to replace stale codes with random
encoder points; float32 dead-code revival is independent of `jax_enable_x64`.

::: hyperbolix.nn.PoincareVQEmbedding
    options:
      heading_level: 3

## MLR VQ (HyperVQ, implicit codebook)

The codebook is `bias · kernel` of an internal `PoincarePPMLR` (Goswami et al. 2025),
trained by plain `optax.adam`, and `loss` is `0` (reconstruction-only). Selection is a
Gumbel-Softmax straight-through sample over the MLR scores; putting the STE on the
categorical weights (not on `z_q`) is what lets the gradient reach the MLR parameters.
A `deterministic` flag (toggled by `model.eval()` / `model.train()`) switches to an
argmax MAP estimate at inference. The layer scores its tangent input in closed form
(the tangent path of `PoincarePPMLR`), so long encoder features are not clipped at the
ball's float32 ceiling. The Gumbel noise is drawn from the `rngs` stream `default` if
there is one, else `gumbel`, else the first other stream, with `params` used only when
it is the only stream.

::: hyperbolix.nn.PoincareVQMLR
    options:
      heading_level: 3

## Output type

::: hyperbolix.nn.PoincareVQOutput
    options:
      heading_level: 3

The GGBall weighted gyromidpoint behind the EMA centroid is a reusable helper —
see `poincare_weighted_midpoint` under [Primitives](primitives.md). `ema_update` computes the
one-hot case with segment sums instead, which needs no `(codes, points, dim)` intermediate, and blends
every code with its batch midpoint in one row-wise two-point midpoint. The forward pass finds the
nearest code (the exact geodesic argmin) in one dense computation up to 2^28 query-code pair elements
`N·K·C` (1 GiB in float32) and in row blocks of tokens above that; the block size is set per call, so
under `vmap` the search's memory grows with the mapped size.

## Example

```python
import jax, jax.numpy as jnp
from flax import nnx
from hyperbolix.nn import PoincareVQEmbedding

h = jax.random.normal(jax.random.PRNGKey(1), (256, 64)) * 0.3  # encoder tangent features

vq = PoincareVQEmbedding(
    num_codes=128,
    dim=64,
    rngs=nnx.Rngs(0),
    commitment_weight=0.5,
    ema_decay=0.99,
    dead_code_revival=True,
)
out = vq(h, 1.0)
print(out.quantized.shape, out.indices.shape, float(out.loss))  # (256, 64) (256,) + commitment loss

# In the train step, AFTER optimizer.update(model, grads):
vq.ema_update(out.z, out.indices, 1.0, reset_key=jax.random.key(7))
```
