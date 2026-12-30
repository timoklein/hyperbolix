# Precision on GPUs

Use this page to decide what to set when you train on a GPU, in bfloat16 or in float64. On a
GPU a float32 result depends on more than the formula: on the precision XLA picks for matrix
products, on the size of a product and on the program the compiler chose.

## TF32 in float32 matrix products

On Ampere and Hopper GPUs, XLA runs float32 matrix products in TF32 by default. Its 10-bit
mantissa silently costs three to four of float32's seven significant digits: about 3e-4
relative error in a product of zero-mean matrices.

| Product | What happens | From where | What to do |
|---|---|---|---|
| geometry products (below) | They always run at full float32, because their results cancel. | | nothing: the precision is fixed |
| weight products (below) | They follow JAX's setting, TF32 by default; the gradient error grows with depth. | a `HyperboloidHTCLinear` stack: gradient error 1.5 % at depth 16 | `"highest"` (next section) for a deep or gradient-sensitive stack |
| the two score products of `HyperboloidMLA` at `score_precision=DEFAULT` | TF32 rounding adds to the score's cancellation; the centroid product stays at `HIGHEST`. | softmax error 0.16 at `a = 6` | keep the default `HIGHEST` once queries and keys pass about `a = 4` |
| any product, one sample against a batch | XLA runs small float32 products at full precision and larger ones in TF32. | `HyperboloidMLA`: 3.3e-3 | `"highest"` when single and batched results must agree; on CPU they are bitwise equal |

The geometry products are the manifold vector dots, both midpoints, the attention scores and
aggregation einsums, the point-to-hyperplane products of the MLR heads and of the PLFC,
Poincaré++ and proper-velocity layers (one convolution in `HyperboloidILNNConv2D` and in
`PoincarePPConv2D`), the product `x @ V` of `HyperboloidFGGLinear` and `HyperboloidFGGConv2D`, and
the patch extraction of `PVConv2D` and of `HyperboloidFHNNConv2D` with active dropout. The weight products are those of `HyperboloidHTCLinear` (also the attention
projections), `HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear`, the convolutions of
`HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D` and `HyperboloidHRCConv2D`,
`PoincareGaneaLinear`, and the codebook product of the vector quantizer. `score_precision=DEFAULT`
is roughly 1.6× faster in float32 than the default.

## Full float32 everywhere

```python
import jax

jax.config.update("jax_default_matmul_precision", "highest")  # the whole program

with jax.default_matmul_precision("highest"):                  # one block
    loss, grads = jax.value_and_grad(loss_fn)(params)
```

Both spellings are part of the JIT cache key, so changing them re-traces. `"highest"` replaces
each TF32 pass with a three-pass float32 emulation, adding up to roughly 15 % to a
value-and-gradient step. It changes nothing on CPU, which has no TF32 path, and nothing in
float64.

## Bfloat16

| Operation | What happens | From where | What to do |
|---|---|---|---|
| stored hyperboloid points `(x_0, x_s)` | Bfloat16's 7-bit mantissa (~0.8 % step) shifts `-x_0^2 + ‖x_s‖^2` off `-1/c` by `O(eps · cosh^2(a) / c)` — about ±1.2 at `‖x_s‖ = 10`, `c = 1`, pushing stored points spacelike. | `‖x_s‖ ≳ 10` (`a ≳ 3`) | keep activations in float32 and set `BF16_BF16_F32` (next section) |
| points of `Poincare`, `Stereographic` with `c > 0` and `Klein` | They stop at the projection cap `√c·‖x‖ = 1 − eps^0.75`, 0.97265625 after rounding. | scaled radius 4.28 (`Klein` 2.14) | float32 for points this far out |
| attention scores of `HyperboloidMLA` | A score is off by up to a few times `2^-8 · cosh(a_q) · cosh(a_k) / (c · τ)`, with `a_q`, `a_k` the scaled radii of query and key and `τ` the temperature. | largest score error 2.4 at `a = 4` | `score_dtype=jnp.float32` (below), or float32 + `BF16_BF16_F32` |
| scalar / curvature backward reductions (e.g. `spatial_to_hyperboloid` with `c != c_out`, `HyperboloidResidual`, `HyperboloidMoE` routed curvatures) | JAX promotes forward `jnp.sum(bf16)` to float32, but the backward transpose of a bfloat16 scalar broadcast sums across all `N·D` entries in raw bfloat16; `HyperboloidMoE` also casts routed curvatures to bfloat16. | ~55–58 % gradient error on `dL/dc_out` and `dL/dgamma_raw` at `N = 1,024`, `D = 909`; `1e-4` curvature steps truncate to 0 | keep activations in float32 and set `BF16_BF16_F32` (next section) |
| logit of `HyperboloidFHCNNMLR` near a hyperplane | The error of [Hyperplane heads and layers](limits-by-layer.md#hyperplane-heads-and-layers), with bfloat16's `eps`. | largest logit error passes 0.1 near `a + |ρ| ≈ 4` and 1 near 6 | `score_form="combined"`: at `a = 4`, `ρ = 2` the largest error falls from 0.86 to 0.032 |
| Busemann score of `Hyperboloid.busemann` and of the hyperboloid Busemann layers with manifold input | Loses accuracy for an input exactly aligned with a class direction. | A100, width 512: largest error 0.31 at `a = 6`, 2.2 at `a = 8` | none; in float32 nothing is needed |
| eager gradient of `HyperboloidGyroBatchNorm`, `HyperboloidGyroRMSNorm`, `PVGyroBatchNorm` or `PVGyroRMSNorm`, on a CPU with AVX2 and without AVX-512 | The process aborts while jaxlib 0.12.1 compiles a bfloat16 `pad` (LLVM: `Cannot select: v8bf16 = X86ISD::VBROADCAST`). GPUs and AVX-512 CPUs are not affected. | every size | set `XLA_FLAGS=--xla_cpu_max_isa=AVX` before JAX starts |

Below float32, `spatial_to_hyperboloid`, `Hyperboloid.hcat`, `Hyperboloid.log_radius_concat`, the
patch time rebuilds of `HyperboloidFHCNNConv2D` / `HyperboloidFHNNConv2D` / `HyperboloidHRCConv2D`
(`_hcat_conv_operands`), and `HyperboloidILNNConv2D` square, reduce, add `1/c`, and take `sqrt` in
float32 before rounding once to the input dtype.

In `hyperboloid_midpoint`, `centroid_form="gemm"` on sub-float32 inputs keeps the spatial contraction
`weights @ s` in the input dtype with float32 accumulation (`preferred_element_type`), rebuilds each
positive finite time coordinate in float32, and evaluates the normalizer, lower-bound floor, division,
and output time rebuild in float32 before rounding once (`centroid_form="variance"` stays in the
input dtype so its `O(N·M·D)` intermediate does not double in memory). In `HyperboloidMLA`,
`score_dtype=jnp.float32` rebuilds the query and key time coordinates and forms the scores in float32
before casting the attention weights back; a `score_dtype` narrower than the input raises `ValueError`.
On a trained HELM-MiCE 120M checkpoint on an A100 (32 Wikipedia rows × 2,048 tokens across all 6
attention layers, vs float64), pairing `score_dtype=jnp.float32` with the promoted `"gemm"` centroid
cuts the largest output error from 1.79 nats (1.85 with `score_dtype=jnp.float32` alone) to 0.155
nats (`mice1` input-gradient error 6.89 % → 1.64 %), matching or beating `centroid_form="variance"`
(0.171 nats) with no `O(S·T·V)` intermediate.

### Mixed precision on the hyperboloid (`float32` stream + `BF16_BF16_F32`)

For deep or wide hyperboloid models (e.g. HELM / `HyperboloidMLA` stacks), the recommended
mixed-precision recipe is to **keep activations and parameters in `float32`** and accelerate the
unpinned weight GEMMs with JAX's `BF16_BF16_F32` dot algorithm:

```python
import jax

jax.config.update("jax_default_matmul_precision", "BF16_BF16_F32")  # the whole program

with jax.default_matmul_precision("BF16_BF16_F32"):                  # one block
    loss, grads = jax.value_and_grad(loss_fn)(params)
```

Do **not** pass `"bfloat16"`: JAX maps `"bfloat16"` to `Precision.DEFAULT` (TF32 on Ampere/Hopper
GPUs for float32 inputs), not `BF16_BF16_F32`.

**Why this beats casting activations to bfloat16.** Inside weight GEMMs (such as `HyperboloidHTCLinear`),
`BF16_BF16_F32` still rounds operands (including `x_0`) to bfloat16 with float32 accumulation on
Tensor Cores. The advantage is that every geometry operation (attention scores, midpoints, residuals,
norms, `dist`, curvature scaling) receives exact on-sheet float32 points (`~1e-7` constraint error
instead of `O(1)` sheet violations), and scalar/curvature backward reductions stay in float32
without bfloat16 `reduce_sum` swamping or curvature-step truncation.

On a clean A100-SXM4-40GB (`jax 0.12.1`), one forward + backward step of a full HELM-1B transformer
block (`2 × 2,048`) takes **19.85 ms** in `float32` + `BF16_BF16_F32` — only 12 % slower than
accurate bfloat16 (`score_dtype=jnp.float32` + promoted `"gemm"` midpoint, **17.72 ms**), 10 % faster
than float32 TF32 (**22.03 ms**), and 34 % faster than float32 `HIGHEST` (**29.99 ms**) — while
reducing the trained HELM-MiCE 120M error further to **0.134 nats** max (0.099 on positions ≥ 16) and
**0.91 %** `mice1` input-gradient error (vs 0.155 nats / 1.64 % for accurate bfloat16, and 1.79 nats /
6.89 % for unpromoted bfloat16 at 8.64 ms).

**Layer coverage and caveats under `BF16_BF16_F32`:**

- **Accelerated (`BF16_BF16_F32` fwd + bwd):** `HyperboloidHTCLinear` (including `HyperboloidMLA`
  Q/K/V/O projections, `HyperboloidSwiGLU`, and `HyperboloidMoE`), `HyperboloidMoEGate`,
  `HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear`, `PoincareGaneaLinear`, and `PoincareVQMLR`.
- **Pinned `HIGHEST` by design:** all geometry contractions listed in the first section
  (`HyperboloidMLA` scores and midpoint, `HyperboloidFullAttention`, `HyperboloidFGG*`,
  `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, `PoincarePP*`, `PV*`).
- **Convolutions:** in JAX 0.12.1, `stablehlo.convolution` ops (`HyperboloidHRCConv2D`,
  `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D`) lower under `BF16_BF16_F32` to `DEFAULT` (TF32)
  rather than `BF16_BF16_F32`.
- **Parameters:** keep `param_dtype=jnp.float32` for training; `param_dtype=jnp.bfloat16` is suitable
  for inference or when the optimizer maintains float32 master weights.

## Float64 and the x64 mode

Float64 needs JAX's x64 mode. Without it, a float64 manifold computes in float32 and only warns.
With it, a manifold casts its inputs to its own dtype, and a layer computes in its `dtype`
argument (the input's dtype when `dtype` is `None`). Casting only the data therefore does
nothing: a float32 manifold casts its inputs back to float32.

The precision is lost in the manifold operations, not in the stored weights. A float64 compute
dtype with float32 parameters therefore gives full precision where the geometry needs it, at
half the memory of float64 parameters and optimizer state:

```python
import jax

jax.config.update("jax_enable_x64", True)  # before building anything

import jax.numpy as jnp
from flax import nnx
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidHTCLinear

manifold = Hyperboloid(dtype=jnp.float64)
layer = HyperboloidHTCLinear(in_dim=65, out_dim=65, rngs=nnx.Rngs(0), dtype=jnp.float64)
```

The layer's `param_dtype` (default `jnp.float32`) sets the parameters and the persistent state
(batch-norm statistics, codebooks); a float32 parameter is promoted to float64 for the
computation only. The Riemannian optimizers compute in the manifold's dtype and cast updates and
momentum buffers back to the parameter's dtype. Use `param_dtype=jnp.float64` only for
reproducibility studies or numerical debugging.

A seed draws the same initial weights with and without x64. Two computations still round
differently under x64, so compare their runs under the same setting: `fit_horopca`, because
optax's Adam forms its bias correction in float64 under x64, and `HyperboloidGyroBatchNorm` and
`PVGyroBatchNorm` in training mode on a GPU, whose float32 outputs differ in their last digits
(on CPU they are bit-equal).

## Differences between backends and processes

Besides TF32 and the size of a product (first section), two causes make float32 results differ
between backends or processes.

| Cause | What happens | From where | What to do |
|---|---|---|---|
| XLA's fusion autotuner | While it compiles, XLA times two code generators for each reduction. A process that compiles on a busy GPU can get a different program, with different rounding, and keeps it for every later call of that shape. | a GPU busy with other work while XLA compiles | `XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false` gives one program per input program |
| float32 subnormal numbers | GPUs keep them; XLA on CPU flushes them to zero. `safe_sqrt` treats a subnormal argument as zero on every backend: value, first and second derivative are 0 there. | squared norms of float32 radii of about 4e-23 to 1.1e-19 | nothing |
