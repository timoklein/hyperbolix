# Attention & Transformer

The three attention variants of Hypformer (Yang et al. 2024; its linear attention is Sec. 4.3)
operate on ambient hyperboloid points, with `in_dim = d_in + 1` and `out_dim = d_out + 1`. Each
takes three
curvatures: `c` for the input, `c_attn` for the attention computation and `c_out` for the output.
`c_attn` and `c_out` default to `c`, so a call that passes only `c` keeps all three equal. For
when to use which variant, see the
[NN Layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

| Class | Attention | Cost in sequence length `N` |
|---|---|---|
| `HyperboloidLinearAttention` | focused linear attention | `O(N)` |
| `HyperboloidSoftmaxAttention` | softmax over `<Q_s, K_s> / sqrt(D)`, with a spatial residual | `O(N²)` |
| `HyperboloidFullAttention` | full Lorentzian attention | `O(N²)` |

The supporting functions `spatial_to_hyperboloid`, `hyperboloid_midpoint` and `focus_transform`
are documented under [Primitives](primitives.md). `HyperboloidHTCLinear`, used for the MLP
sublayers, is on the [Linear](linear.md) page, and the HRC normalizations are on the
[Normalization](normalization.md) page.

## Attention modules

`HyperboloidFullAttention` aggregates each head's values with `hyperboloid_midpoint`. Its
default `centroid_form="gemm"` uses matrix products and less memory. `centroid_form="variance"`
is the cancellation-free option for values past scaled radius about `6` in float32 (see
"Centroid form" in the class docstring and
[the attention score floor](../../user-guide/numerical-stability/limits-by-layer.md#attention)).

!!! note "Differs from the reference: linear and softmax attention"
    `HyperboloidLinearAttention` has no focus temperature, because Hypformer's learnable `norm_scale` cancels in the kernel ratio; `eps=1e-6` restores Hypformer's ReLU floor.
    The library fixes Hypformer's kernel-ratio denominator: an added `1e-6` shrinks a head whose features sit at their floor, so the library floors the denominator at `finfo.tiny` instead.
    The spatial residual `nnx.Linear(D, D)` of `HyperboloidLinearAttention` keeps Flax's default init where Hypformer's keeps PyTorch's; `HyperboloidSoftmaxAttention` has the same residual, and Hypformer's code has no softmax variant.

!!! note "Differs from the reference: full attention"
    `HyperboloidFullAttention` keeps its temperature positive as `tau = exp(log_tau)`, initialized at Hypformer's `sqrt(out_dim - 1)`.
    It omits Hypformer's score bias, which cancels in the softmax, and uses the constant `2/c` where Hypformer hard-codes the value `2` of `c = 1`.
    It aggregates values with `centroid_form="gemm"`, flooring at `eps=1e-7` and rebuilding the time coordinate, and averages the heads with the `"variance"` midpoint.

::: hyperbolix.nn.HyperboloidLinearAttention
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidSoftmaxAttention
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidFullAttention
    options:
      heading_level: 3

## Latent attention (HELM)

`HyperboloidMLA` is the attention block of HELM (He et al. 2025): DeepSeek-style multi-head
latent attention on the hyperboloid. Keys and values are decompressed from one low-rank latent
point per token. Queries and keys carry a decoupled slice rotated by [HOPE](positional-encoding.md).
Each head averages its values with the weighted Lorentzian centroid. The layer takes one model
curvature `c`, and supports causal, packed-sequence (`segment_ids`) and padding
(`attention_mask`) masks.

The two attention-score einsums run at `MATMUL_PRECISION` by default.
`score_precision=jax.lax.Precision.DEFAULT` lowers the precision of the scores only; the centroid
product stays at `HIGHEST`. For bfloat16 training, `score_dtype=jnp.float32` forms the attention
scores in float32 (see
[the attention score floor](../../user-guide/numerical-stability/limits-by-layer.md#attention)).
The mixture-of-curvature feed-forward block that pairs with this layer is on the
[Mixture of Curvature Experts](moe.md) page.

!!! note "Differs from the reference"
    `HyperboloidMLA` keeps its temperature positive as `tau = exp(log_tau)`, initialized at HELM's `sqrt(num_heads * qk_head_dim)`, and omits HELM's score bias, which cancels in the softmax.
    It implements only HELM's direct-query path (`q_lora_rank = 0`) and has no YaRN `mscale`.
    Each head averages its values with `centroid_form="gemm"`, flooring at `eps=1e-7` and rebuilding the time coordinate; `centroid_form="variance"` stays available for far values.

::: hyperbolix.nn.HyperboloidMLA
    options:
      heading_level: 3

## Causal (autoregressive) masking

All three Hypformer variants and `HyperboloidMLA` take `causal=True`: position `n` then attends
only to positions `m ≤ n`, as autoregressive tasks require. The masks compile under `jax.jit`.

`HyperboloidSoftmaxAttention` and `HyperboloidFullAttention` apply a lower-triangular mask to the
score matrix before the softmax, which sets masked scores to the finite value `-1e18`; the cost
stays `O(N²)`. `HyperboloidLinearAttention` runs a cumulative-sum recurrence in `jax.lax.scan`
(Katharopoulos et al. 2020), `S_i = Σ_{j≤i} φ(K_j) V_jᵀ`, at `O(1)` per step and `O(N)` in
total, which suits long autoregressive sequences. When the layer runs in bfloat16 or float16, the
running sums are carried in at least float32, so that their rounding error does not grow with
the sequence length.

## Example

```python
import jax, jax.numpy as jnp
from flax import nnx
from hyperbolix.nn import HyperboloidLinearAttention

B, N, A_in, D_out = 4, 8, 9, 8  # 8-dim spatial + 1 time
spatial = jax.random.normal(jax.random.PRNGKey(0), (B, N, A_in - 1)) * 0.1
time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
x = jnp.concatenate([time, spatial], axis=-1)  # (B, N, A_in) on the hyperboloid

attn = HyperboloidLinearAttention(
    in_dim=A_in, out_dim=D_out + 1, num_heads=2, power=2.0, rngs=nnx.Rngs(0)
)
y = attn(x, 1.0, c_attn=1.0, c_out=1.0, causal=False)  # bidirectional
y_causal = attn(x, 1.0, c_attn=1.0, c_out=1.0, causal=True)
print(y.shape)  # (4, 8, 9) — D_out spatial + 1 time
```

See the [NN Layers guide](../../user-guide/nn-layers.md#composition-patterns)
(Pattern 3) for a full hyperbolic transformer block.
