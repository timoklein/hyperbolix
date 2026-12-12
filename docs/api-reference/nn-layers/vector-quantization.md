# Vector Quantization

Hyperbolic VQ-VAE quantizers for the Poincaré ball. Both layers take encoder features, which
are Euclidean tangent vectors at the origin, and return a `PoincareVQOutput`. It holds the
straight-through quantized vector for the decoder, the discrete code indices, an auxiliary loss
and the codebook perplexity. The `dtype` argument sets both the compute dtype and the dtype of
`out.quantized`, `out.z` and `out.loss`; the default `None` uses the input's dtype. The encoder
and the decoder stay in your code: these layers are the quantization step alone. For when to
pick which, see the
[NN Layers guide](../../user-guide/nn-layers.md#vector-quantization-poincare).

## Embedding VQ (HVQ-VAE, EMA codebook)

The codebook of `PoincareVQEmbedding` is an `nnx.Variable` buffer, not an `nnx.Param`, so
`nnx.Optimizer(..., wrt=nnx.Param)` ignores it. It starts from a zero-centered Gaussian
(`init_scale=1e-3`), projected at `c=1`. It moves only through `ema_update(z, indices, c)`, the
EMA by hyperbolic weighted gyromidpoints of GGBall (Bu et al. 2026), with `ema_decay=0.99`. Call
`ema_update` in the train step after `optimizer.update`.

The commitment loss defaults to `commitment_weight * mean(d)` (Chen et al. 2025), and
`squared_commitment=True` selects `mean(d²)` (Bu et al. 2026). The straight-through estimator
copies gradients in the tangent space. `dead_code_revival=True`, with a `reset_key`, replaces
stale codes with random encoder points; in float32 it gives the same result with and without
`jax_enable_x64`.

`ema_update` computes the one-hot weighted gyromidpoint with segment sums, so it needs no
`(codes, points, dim)` intermediate, and blends every code with its batch midpoint in one
row-wise two-point midpoint. The general weighted gyromidpoint is
`poincare_weighted_midpoint` under [Primitives](primitives.md). The forward pass finds the
nearest code, the exact geodesic argmin, in one dense computation up to `2^28` query-code pair
elements `N·K·C` (1 GiB in float32), and in row blocks of tokens above that. The block size is
set per call, so under `vmap` the memory of the search grows with the mapped size.

::: hyperbolix.nn.PoincareVQEmbedding
    options:
      heading_level: 3

## MLR VQ (HyperVQ, implicit codebook)

The codebook of `PoincareVQMLR` is `bias · kernel` of an internal `PoincarePPMLR` (Goswami et
al. 2025). It is trained by plain `optax.adam`, and `loss` is `0`, because training uses the
reconstruction loss alone. A code is selected by a straight-through Gumbel-Softmax sample over the
MLR scores. The straight-through estimator sits on the categorical weights, not on `z_q`, which
lets the gradient reach the MLR parameters. The `deterministic` flag, toggled by `model.eval()`
and `model.train()`, switches to the argmax at inference. The layer scores its tangent input in
closed form through the tangent path of `PoincarePPMLR`, so long encoder features are not clipped
at the ball's float32 ceiling. The Gumbel noise comes from the `rngs` stream `default` if there
is one, else from `gumbel`, else from the first other stream; `params` is used only when it is
the only stream.

::: hyperbolix.nn.PoincareVQMLR
    options:
      heading_level: 3

## Output type

::: hyperbolix.nn.PoincareVQOutput
    options:
      heading_level: 3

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
