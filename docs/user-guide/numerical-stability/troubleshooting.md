# Troubleshooting

Use this page when training misbehaves: find what you observe in the table, most common first,
and follow the link for the details. The library lets a non-finite value propagate instead of
replacing it with a finite one, so a diverging model shows a NaN loss. Clipping points, inputs or
the curvature to keep values finite hides that signal; find where the value diverged instead
(last section).

| Symptom | Cause | Fix |
|---|---|---|
| The loss becomes NaN at one minibatch. | A layer input diverged: on the hyperboloid, a spatial part past 1.84e19 (`a ≈ 45` at `c = 1`) has an infinite time coordinate, which most layers pass on as NaN. | Monitor `dist_0` at the failing layer's input and bound the radius of what feeds it ([Inputs past the float32 coordinate limit](limits-by-layer.md#inputs-past-the-float32-coordinate-limit)). |
| The scale and bias of `HyperboloidGyroRMSNorm` get NaN gradients, though the NaN row is masked out of the loss. | A non-finite input time coordinate gives an all-NaN output row, which reaches the parameters' gradients. | Find the diverged input, as in the first row. |
| Gradients are about 0 from step 0, with no NaN and no warning. | The init is too small: per-layer gains below 1 compound over depth until float32 rounds the input variation away. | Keep each layer's default init ([Initialization and depth](limits-by-layer.md#initialization-and-depth)). |
| Training diverges within a few steps after re-initializing layers with He or Xavier. | Euclidean inits are too large for most hyperbolic layers. | Keep each layer's default, tuned with its own `init` and `init_scale` ([Initialization scales](../nn-layers.md#initialization-scales)). |
| Float32 results drift from float64, or accuracy drops for far points. | Some points lie beyond the radius the model holds in float32. | Compare the largest `a = √c · dist_0(x, c)` with [How far each model reaches](limits-by-manifold.md#how-far-each-model-reaches); past it, use float64 or a model that reaches further. |
| Results did not change after switching to float64. | Only the data was cast, or x64 mode is off. | Enable x64 and build the manifold or the layer with `dtype=jnp.float64` ([Float64](precision-on-gpus.md#float64-and-the-x64-mode)). |
| A layer's output suddenly collapses to the origin, to zero or to its bias. | A few sites turn an input near 1.84e19 (float32) into a finite point; only a diverging model gets there. | Treat it as divergence ([Inputs past the float32 coordinate limit](limits-by-layer.md#inputs-past-the-float32-coordinate-limit)). |
| Attention weights are wrong but finite for far queries and keys. | The Lorentzian score cancels in float32 from about `a = 8`. | A `HyperboloidGyroRMSNorm` in front, a smaller `c`, or `score_dtype=jnp.float64` ([Attention](limits-by-layer.md#attention)). |
| A hyperboloid head after a convolutional trunk sees points far beyond what its init expects. | Flattening with `reshape` or `Hyperboloid.hcat` inflates the radius by about `√(H'·W')`. | Flatten with `hyperboloid_flatten2d` ([Convolutions and flattening](limits-by-layer.md#convolutions-and-flattening)). |
| A parameter stops moving, and its gradient is exactly 0. | The argument of the library's `cosh` or `sinh` passed their clip at ±87.8 (float32) or ±702.7 (float64), and has already diverged. | Bound what feeds the operation; inside the range the clip changes nothing. |
| A parameter behind `jnp.arcsinh` or `jnp.arccosh` in your own code stops moving. | On jax 0.9 their derivative squares the argument, which overflows past 1.84e19 (float32) to a zero derivative (jax-ml/jax#40634); jax 0.12 does not. | Use `hyperbolix.utils.math_utils.asinh`. |
| The curvature stops moving. | It is clipped with `jnp.clip`, whose gradient is 0 past the bound. | Use `LearnableCurvature` ([Learnable curvature](derivatives-and-curvature.md#learnable-curvature)). |
| Hyperboloid points drift off the sheet during training. | A Euclidean update of all ambient coordinates breaks the constraint. | `proj`, `spatial_to_hyperboloid(x[..., 1:], c)`, or `ProperVelocity` ([Projection](limits-by-manifold.md#projection-and-membership-checks)). |
| GPU and CPU give different float32 results, or a sample alone differs from the same sample in a batch. | TF32 in matrix products on Ampere and Hopper GPUs, applied only to larger products. | Set the matrix-product precision to `"highest"` ([TF32](precision-on-gpus.md#tf32-in-float32-matrix-products)). |
| GPU and CPU still differ under `"highest"`, for tiny norms. | GPUs keep float32 subnormal numbers; XLA on CPU flushes them to zero. | Nothing ([Backends and processes](precision-on-gpus.md#differences-between-backends-and-processes)). |
| The same code rounds differently in two GPU processes. | XLA's fusion autotuner picked a different program on a busy GPU. | `XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false` ([Backends and processes](precision-on-gpus.md#differences-between-backends-and-processes)). |
| Runs that differ only in `jax_enable_x64` give different float32 results. | A few computations round differently under x64. | Compare such runs under the same setting ([Float64](precision-on-gpus.md#float64-and-the-x64-mode)). |

## Finding where a value diverged

1. Check the data for NaN and `inf` with `jnp.isfinite`.
2. Check the manifold constraint over the batch: `jax.vmap` of `is_in_manifold`.
3. Check the largest scaled radius of the points against the limit of their model
   ([How far each model reaches](limits-by-manifold.md#how-far-each-model-reaches)).
4. Switch to float64: enable x64 and build the manifold, or the layer, with `dtype=jnp.float64`.
   If the problem disappears, it was precision; if not, look for a bug or a diverging model.
