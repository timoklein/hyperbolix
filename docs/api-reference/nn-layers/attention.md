# Attention & Transformer

Three hyperbolic attention variants from the Hypformer paper (Yang et al. 2025,
Section 4.3). All operate on ambient hyperboloid points (`in_dim = d_in + 1`,
`out_dim = d_out + 1`) and support independent curvatures for input (`c`),
attention computation (`c_attn`), and output (`c_out`), plus **causal
(autoregressive) masking** via `causal=True`. `c_attn` and `c_out` default to `c`, so
a call that passes only `c` keeps all three curvatures equal. For complexity and
use-case trade-offs see the
[NN Layers guide](../../user-guide/nn-layers.md#attention-normalization-positional-encoding).

The supporting utilities (`spatial_to_hyperboloid`, `hyperboloid_midpoint`,
`focus_transform`) are documented under [Primitives](primitives.md).
`HyperboloidHTCLinear` (used for MLP sublayers) is on the
[Linear](linear.md) page; HRC normalization is on the
[Normalization](normalization.md) page.

## Attention modules

`HyperboloidFullAttention` aggregates each head's values with `hyperboloid_midpoint`.
Its default `centroid_form="gemm"` uses matrix products and lowers memory use, while
`centroid_form="variance"` is the cancellation-free option for values past scaled
radius about `6` in float32 (see "Centroid form" in the class docstring and
[the attention score floor](../../user-guide/numerical-stability/limits-by-layer.md#attention)).

!!! note "Differs from the reference"
    `HyperboloidLinearAttention` fixes the focus temperature at `1` (omitting Hypformer's learnable `norm_scale`, which cancels in the kernel ratio), uses `eps=1e-7` (`eps=1e-6` matches Hypformer's ReLU floor) plus a norm eps in the rescale, and floors the denominator with `max(denominator, finfo.tiny)` rather than `+ 1e-6`. Both `HyperboloidLinearAttention` and `HyperboloidSoftmaxAttention` share one `nnx.Linear(D, D)` spatial residual pinned to `HIGHEST` at Flax's default init (LeCun-normal kernel, zero bias) rather than PyTorch's `nn.Linear` default. `HyperboloidFullAttention` uses `tau = exp(log_tau)` (always positive, initialized at `sqrt(out_dim - 1)`), omits Hypformer's redundant score bias, uses `2/c` instead of `2`, and aggregates values with `centroid_form="gemm"` (`eps=1e-7`, time rebuilt; `centroid_form="variance"` gives the cancellation-free form) followed by a `"variance"` head-averaging midpoint.

`HyperboloidSoftmaxAttention` implements softmax attention over `<Q_s, K_s> / sqrt(D)` with a spatial residual (Yang et al. 2025, Sec. 4.3).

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

`HyperboloidMLA` is the attention block of HELM (He et al. 2025): DeepSeek-style
multi-head latent attention on the hyperboloid. Keys and values are decompressed from
one low-rank latent point per token, queries and keys carry a decoupled
[HOPE](positional-encoding.md)-rotated slice, and each head averages its values with
the weighted Lorentzian centroid. It takes one model curvature `c` and supports
causal, packed-sequence (`segment_ids`) and padding (`attention_mask`) masks. For
bfloat16 training, `score_dtype=jnp.float32` forms the attention scores in float32 (see
[the attention score floor](../../user-guide/numerical-stability/limits-by-layer.md#attention)). The
mixture-of-curvature feed-forward block that pairs with it is on the
[Mixture of Curvature Experts](moe.md) page.

!!! note "Differs from the reference"
    `HyperboloidMLA` keeps HELM's Xavier-uniform gain `sqrt(2)` projection init, parameterizes temperature as `tau = exp(log_tau)` (same init `sqrt(num_heads * qk_head_dim)`), and omits HELM's redundant score bias. It implements only HELM's direct-query path (`q_lora_rank = 0`, no YaRN `mscale`), uses `centroid_form="gemm"` with `eps=1e-7` and time reconstruction (`"variance"` stays available for far values), and pins attention-score einsums to `MATMUL_PRECISION` by default (`score_precision=jax.lax.Precision.DEFAULT` restores default precision for the scores only; the centroid GEMM stays `HIGHEST`).

::: hyperbolix.nn.HyperboloidMLA
    options:
      heading_level: 3

## Causal (autoregressive) masking

All three Hypformer variants and `HyperboloidMLA` support `causal=True`: position `n`
attends only to positions `m ≤ n`, required for autoregressive tasks. Masking is
JIT-compatible.

!!! info "How causal masking is implemented"
    - **`HyperboloidSoftmaxAttention`** / **`HyperboloidFullAttention`**: lower-triangular
      mask on the score matrix before softmax, setting masked scores to the finite
      value `-1e18` — O(N²) in both modes.
    - **`HyperboloidLinearAttention`**: a cumulative-sum recurrence (`jax.lax.scan`,
      Katharopoulos et al. 2020): `S_i = Σ_{j≤i} φ(K_j) V_jᵀ`, O(1) per step →
      **O(N) total**, suited to long autoregressive sequences. Running sums are
      carried in at least float32 when the layer runs in bfloat16 or float16 so
      low-precision accumulation error does not grow with sequence length.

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
