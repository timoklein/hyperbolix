# Precision on GPUs

On a GPU, a float32 result depends on more than the formula: on the precision XLA picks for
matrix products, on the size of a product and on the program the compiler chose. This page says
which products the library keeps at full float32, which follow JAX's setting, and what to set
when results must agree. It ends with bfloat16 and float64.

## TF32 in float32 matrix products

On Ampere and Hopper GPUs, XLA runs float32 matrix products in TF32 by default. Its 10-bit
mantissa silently costs three to four of float32's seven significant digits: about 3e-4
relative error in a product of zero-mean matrices.

| Product | What happens | From where | What to do |
|---|---|---|---|
| geometry products: the manifold vector dots, `hyperboloid_midpoint`, `poincare_weighted_midpoint`, the patch extraction of the Poincaré and proper-velocity convolutions and of `HyperboloidFHNNConv2D` with active dropout, the attention score and aggregation einsums, the point-to-hyperplane products of the MLR heads and of the PLFC, Poincaré++ and proper-velocity layers (in `HyperboloidILNNConv2D`, one convolution), and the product `x @ V` of `HyperboloidFGGLinear` and `HyperboloidFGGConv2D` | They always run at full float32, whatever JAX's setting, because their results cancel. | | nothing: the precision is fixed |
| weight products: `HyperboloidHTCLinear` (also the query, key and value projections of the attention layers), `HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear`, the convolutions of `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D` and `HyperboloidHRCConv2D`, `PoincareGaneaLinear`, the codebook product of the vector quantizer | They follow JAX's setting and run in TF32 by default. The gradient error grows with depth. | a `HyperboloidHTCLinear` stack: the same training as full float32 at depth 2; gradient error 1.5 % at depth 16, against 2.5e-6 at full float32 | set `"highest"` (next section) for a deep or gradient-sensitive stack |
| the two score products of `HyperboloidMLA` (`score_precision`) | The default is `HIGHEST`. `DEFAULT` (TF32) adds its own rounding to the score's cancellation, and the error grows with the radius. The centroid product stays at `HIGHEST`. | softmax error at `a = 6`: 0.16 at `DEFAULT`, at most 2.1e-4 at `HIGHEST` | `DEFAULT` is cheaper (roughly 1.6× faster in float32) and reasonable while queries and keys stay below about `a = 4`; past that keep `HIGHEST` |
| any product, one sample against a batch | XLA runs small float32 products at full precision and larger ones in TF32. A sample evaluated alone can differ from the same sample inside a batch by the TF32 error. | `HyperboloidMLA`: 3.3e-3 between one call on two sequences and two calls on one each; at most 7.6e-6 under `"highest"` | set `"highest"` when single and batched results must agree; on CPU they are bitwise equal |

## Full float32 everywhere

```python
import jax

jax.config.update("jax_default_matmul_precision", "highest")  # the whole program

with jax.default_matmul_precision("highest"):                  # one block
    loss, grads = jax.value_and_grad(loss_fn)(params)
```

Both spellings are part of the JIT cache key, so changing them re-traces. `"highest"` replaces
each TF32 pass with a three-pass float32 emulation, adding up to roughly 15 % to a
value-and-gradient step in exchange for full float32 precision. It changes nothing on CPU, which has no TF32 path,
and nothing in float64.

## Bfloat16

| Operation | What happens | From where | What to do |
|---|---|---|---|
| attention scores of `HyperboloidMLA` in bfloat16 | A score is off by up to a few times `2^-8 · cosh(a_q) · cosh(a_k) / (c · τ)`, with `a_q`, `a_k` the scaled radii of query and key and `τ` the temperature. | largest score error 2.4 at `a = 4` | `score_dtype=jnp.float32`: the time coordinates are rebuilt and the scores formed in float32, then the attention weights are cast back, so the rest of the layer stays bfloat16. The error drops to 4.9e-5. A `score_dtype` narrower than the input raises `ValueError`. |
| logit of `HyperboloidFHCNNMLR` near a hyperplane in bfloat16 | The error of [Hyperplane heads and layers](limits-by-layer.md#hyperplane-heads-and-layers), with bfloat16's `eps`. | largest logit error passes 0.1 near `a + |ρ| ≈ 4` and 1 near 6 | `score_form="combined"`: at `a = 4`, `ρ = 2` the largest error falls from 0.86 to 0.032 |
| Busemann score of `Hyperboloid.busemann` and of the hyperboloid Busemann layers with manifold input, for an input aligned with a class direction, in bfloat16 | The chord form of the Busemann argument loses more at exact alignment than the quotient form of 1.7 ([Busemann layers](limits-by-layer.md#busemann-layers)). | on an A100, width 512, exact alignment: largest error 0.31 against 1.7's 0.06 at `a = 6`, 2.2 against 0.18 at `a = 8` | |
| the attention centroid in bfloat16 | Bfloat16's `eps` is 2^16 times float32's, and both centroid forms lose accuracy with it. | | |
| eager gradient of `HyperboloidGyroBatchNorm`, `HyperboloidGyroRMSNorm`, `PVGyroBatchNorm` or `PVGyroRMSNorm` in bfloat16, on a CPU with AVX2 and without AVX-512 | The process aborts while XLA compiles a bfloat16 `pad` (LLVM: `Cannot select: v8bf16 = X86ISD::VBROADCAST`). The fault is in the CPU backend of jaxlib 0.12.1, not in the layer. GPUs and CPUs with AVX-512 are not affected. | every size | Set `XLA_FLAGS=--xla_cpu_max_isa=AVX` before JAX starts. |

## Float64 and the x64 mode

Float64 needs JAX's x64 mode. Without it, a float64 manifold computes in float32 and only warns.
With it, a manifold casts its inputs to its own dtype, and a layer computes in its `dtype`
argument (the input's dtype when `dtype` is `None`).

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

The layer's `param_dtype` (default `jnp.float32`) sets the parameters and the persistent state:
batch-norm statistics and codebooks. A float32 parameter is promoted to float64 for the
computation only. The Riemannian optimizers compute in the manifold's dtype and cast updates and
momentum buffers back to the parameter's dtype. Use `param_dtype=jnp.float64` only for
reproducibility studies or numerical debugging. Float64 compute costs more than float32 compute;
how much depends on the GPU.

A seed draws the same initial weights with and without x64. Two computations still round
differently under x64:

| Computation | What happens | What to do |
|---|---|---|
| `fit_horopca` | optax's Adam forms its bias correction in float64 under x64, so the fit rounds differently. | compare runs under the same x64 setting |
| `HyperboloidGyroBatchNorm`, `PVGyroBatchNorm` in training mode, on a GPU | The float32 outputs differ in their last digits between a process with x64 and one without. On CPU they are bit-equal. | as above |

## Differences between backends and processes

| Cause | What happens | From where | What to do |
|---|---|---|---|
| TF32 and the size of a product | See the first table. | Ampere and Hopper GPUs | `"highest"` |
| XLA's fusion autotuner | While it compiles, XLA times two code generators for each reduction. A process that compiles while other work keeps the GPU busy can get a different program, with different rounding, and keeps it for every later call of that shape. | a GPU busy with other work while XLA compiles | `XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false` gives one program per input program, independent of the load |
| float32 subnormal numbers | GPUs keep them; XLA on CPU flushes them to zero. `safe_sqrt` treats a subnormal argument as zero on every backend: value, first and second derivative are 0 there. | a squared norm is subnormal for float32 radii of about 4e-23 to 1.1e-19 | nothing |
