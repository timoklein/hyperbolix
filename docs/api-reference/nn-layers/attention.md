# Attention & Transformer

Three hyperbolic attention variants from the Hypformer paper (Yang et al. 2025,
Section 4.3). All operate on hyperboloid points and support independent curvatures for
input (`c_in`), attention computation (`c_attn`), and output (`c_out`), plus **causal
(autoregressive) masking** via `causal=True`. `c_attn` and `c_out` default to `c_in`, so
a call that passes only `c_in` keeps all three curvatures equal. For complexity/use-case trade-offs see
the [NN Layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

The supporting utilities (`spatial_to_hyperboloid`, `lorentz_midpoint`,
`focus_transform`) are documented under [Primitives](primitives.md). The Hypformer
transformation component `HTCLinear` (used for MLP sublayers) is on the
[Linear](linear.md) page; HRC normalization is on the
[Normalization](normalization.md) page.

## Attention modules

`HyperbolicFullAttention` aggregates each head's values with `lorentz_midpoint`. Since 1.7.0 its
default is the single-GEMM centroid (`centroid_form="gemm"`), several times faster and leaner than
the cancellation-free `"variance"` form, the default before; in float32 it loses accuracy once the
values pass scaled radius about 6. Pass `centroid_form="variance"` for far values, together with
`score_dtype`, or to reproduce 1.6.0's outputs bit for bit (see "Centroid form" in the class
docstring and [the attention score floor](../../user-guide/numerical-stability.md#attention-score-floor)).

::: hyperbolix.nn_layers.HyperbolicLinearAttention
    options:
      heading_level: 3

::: hyperbolix.nn_layers.HyperbolicSoftmaxAttention
    options:
      heading_level: 3

::: hyperbolix.nn_layers.HyperbolicFullAttention
    options:
      heading_level: 3

## Latent attention (HELM)

`LorentzMLA` is the attention block of HELM (He et al. 2025): DeepSeek-style
multi-head latent attention on the hyperboloid. Keys and values are decompressed from
one low-rank latent point per token, queries and keys carry a decoupled
[HOPE](positional-encoding.md)-rotated slice, and each head averages its values with
the weighted Lorentzian centroid. It takes one model curvature `c` and supports
causal, packed-sequence (`segment_ids`) and padding (`attention_mask`) masks. For
bfloat16 training, `score_dtype=jnp.float32` forms the attention scores in float32 (see
[the attention score floor](../../user-guide/numerical-stability.md#attention-score-floor)). The
mixture-of-curvature feed-forward block that pairs with it is on the
[Mixture of Curvature Experts](moe.md) page.

::: hyperbolix.nn_layers.LorentzMLA
    options:
      heading_level: 3

## Causal (autoregressive) masking

All three variants support `causal=True`: position `n` attends only to positions
`m ≤ n`, required for autoregressive tasks. Masking is JIT-compatible.

!!! info "How causal masking is implemented"
    - **`HyperbolicSoftmaxAttention`** / **`HyperbolicFullAttention`**: lower-triangular
      mask on the score matrix before softmax, which sets the masked scores to the finite
      value `-1e18` — O(N²) in both modes.
    - **`HyperbolicLinearAttention`**: a cumulative-sum recurrence (`jax.lax.scan`,
      Katharopoulos et al. 2020): `S_i = Σ_{j≤i} φ(K_j) V_jᵀ`, O(1) per step →
      **O(N) total**, well-suited to long autoregressive sequences. Since 1.7.0 the running
      sums are carried in at least float32 when the layer runs in bfloat16 or float16, so the
      bfloat16 error no longer grows with the sequence (see the class docstring).

## Example

```python
import jax, jax.numpy as jnp
from flax import nnx
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn_layers import HyperbolicLinearAttention

hyperboloid = Hyperboloid()
B, N, A_in, D_out = 4, 8, 9, 8  # 8-dim spatial + 1 time
spatial = jax.random.normal(jax.random.PRNGKey(0), (B, N, A_in - 1)) * 0.1
time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
x = jnp.concatenate([time, spatial], axis=-1)  # (B, N, A_in) on the hyperboloid

attn = HyperbolicLinearAttention(in_features=A_in, out_features=D_out, num_heads=2, power=2.0, rngs=nnx.Rngs(0))
y = attn(x, c_in=1.0, c_attn=1.0, c_out=1.0)          # bidirectional
y_causal = attn(x, c_in=1.0, c_attn=1.0, c_out=1.0, causal=True)
print(y.shape)  # (4, 8, 9) — D_out spatial + 1 time
```

See the [NN Layers guide](../../user-guide/nn-layers.md#composition-patterns)
(Pattern 3) for a full hyperbolic transformer block.
