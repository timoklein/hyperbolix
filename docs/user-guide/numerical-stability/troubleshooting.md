# Troubleshooting

This page starts from what you observe. Find the symptom in the table, then follow the link in
the last column for the details. The rows are ordered from the most common problem to the
rarest.

The library lets a non-finite value propagate instead of replacing it with a finite one, so a
model that diverges shows a NaN loss. Clipping points, inputs or the curvature to keep values
finite hides that signal; find where the value diverged instead (last section of this page).

| Symptom | Cause | Fix |
|---|---|---|
| The loss becomes NaN at one minibatch. | A layer input diverged. On the hyperboloid, a point whose spatial part passes 1.84e19 (`a ≈ 45` at `c = 1`) has an infinite time coordinate. `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, `HyperboloidBusemannLinear` and `HyperboloidGyroRMSNorm` pass it on as NaN, and `PoincarePPLinear`, `PoincarePPConv2D` and `PoincareBusemannLinear` give a NaN row for a non-finite score. The NaN row of `HyperboloidGyroRMSNorm` also makes the gradients of its scale and bias NaN, even when that row is masked out of the loss. | Monitor `dist_0` (or the time coordinate) at the input of the failing layer, and bound the radius of the part of the model that feeds it. See [Inputs past the float32 coordinate limit](limits-by-layer.md#inputs-past-the-float32-coordinate-limit). |
| Training never starts: gradients are about 0 from step 0, with no NaN and no warning. | The init is too small. Each layer multiplies the input variation by a gain below 1, the gains compound over depth, and float32 rounds the variation away: the stack becomes a constant map. | Keep each layer's default init: most defaults scale with fan-in or fan-out. `HyperboloidFHNNLinear` and `HyperboloidFHNNConv2D` keep their paper's fixed `U(−0.02, 0.02)`, which can freeze a deep unnormalized stack. See [Initialization and depth](limits-by-layer.md#initialization-and-depth). |
| Training diverges within a few steps after re-initializing layers with a standard Flax init (He, Xavier). | Euclidean inits are too large for most hyperbolic layers: the first outputs land near the Poincaré boundary or far up the hyperboloid, where distances and gradients explode. | Keep each layer's default, and tune it with the layer's own `init` and `init_scale` ([Initialization scales](../nn-layers.md#initialization-scales)). |
| Float32 results drift from float64 results, or accuracy drops for points far from the origin. | Some points lie beyond the radius that the model holds in float32. | Compute the largest scaled radius `a = √c · dist_0(x, c)` of your points and compare it with [How far each model reaches](limits-by-manifold.md#how-far-each-model-reaches). Past it, use float64 or a model that reaches further. |
| Results did not change after switching to float64. | Casting only the data does nothing: a float32 manifold casts its inputs back to float32. Without `jax_enable_x64`, a float64 manifold computes in float32 and only warns. | Enable x64 and build the manifold with `dtype=jnp.float64`, or pass `dtype=jnp.float64` to the layer ([Float64](precision-on-gpus.md#float64-and-the-x64-mode)). |
| A layer's output suddenly collapses to the origin, to zero or to its bias. | A few sites turn an absurdly large finite input (near 1.84e19 in float32) into a finite point. Only a diverging model reaches them. | Treat the collapse as divergence and check the radius of the layer's input. The sites are listed in [Inputs past the float32 coordinate limit](limits-by-layer.md#inputs-past-the-float32-coordinate-limit). |
| Attention weights are wrong but finite, for queries and keys far from the origin. | The Lorentzian attention score cancels in float32 from about `a = 8`. | A `HyperboloidGyroRMSNorm` in front of the layer, a smaller `c`, or `score_dtype=jnp.float64` ([Attention](limits-by-layer.md#attention)). |
| A hyperboloid head after a convolutional trunk sees points an order of magnitude farther out than its init expects. | Flattening with `reshape` or `Hyperboloid.hcat` inflates the radius by about `√(H'·W')` for an `H' × W'` feature map. | Flatten with `hyperboloid_flatten2d` ([Convolutions and flattening](limits-by-layer.md#convolutions-and-flattening)). |
| A parameter stops moving, and its gradient is exactly 0. | The argument of the library's `cosh` or `sinh` passed their clip at ±87.8 (float32) or ±702.7 (float64): past it the value is constant. The argument has already diverged. | Bound what feeds the operation. Inside the valid range the clip changes neither value nor gradient. |
| A parameter behind `jnp.arcsinh` or `jnp.arccosh` in your own code stops moving. | On jax 0.9, JAX's derivative rules square the argument. Past 1.84e19 (float32) the square overflows and the derivative is exactly 0, while the value is right (jax-ml/jax#40634). jax 0.12 does not show it. | Use `hyperbolix.utils.math_utils.asinh` wherever the argument can grow exponentially; every library call goes through it. |
| The curvature stops moving. | It is clipped with `jnp.clip`, whose gradient is 0 past the bound. | Learn the curvature with `LearnableCurvature`, whose clamp passes gradients that point back inside ([Curvature](derivatives-and-curvature.md#learnable-curvature)). |
| Hyperboloid points drift off the sheet during training. | A Euclidean update of all ambient coordinates does not keep the constraint. | Call `proj` on the updated points, rebuild them from their spatial part with `spatial_to_hyperboloid(x[..., 1:], c)`, or use `ProperVelocity`, which has no constraint ([Projection](limits-by-manifold.md#projection-and-membership-checks)). |
| GPU and CPU give different float32 results. | TF32 in matrix products on Ampere and Hopper GPUs, the size of a product, the fusion autotuner, or subnormal numbers. | See [Precision on GPUs](precision-on-gpus.md). |
| One sample evaluated alone differs from the same sample inside a batch, on a GPU. | XLA runs small float32 products at full precision and larger ones in TF32. | Set the matrix-product precision to `"highest"` ([TF32](precision-on-gpus.md#tf32-in-float32-matrix-products)). |
| The same code gives different rounding in two GPU processes. | XLA's fusion autotuner can pick a different program when the GPU is busy while it compiles. | Set `XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false` ([Backends and processes](precision-on-gpus.md#differences-between-backends-and-processes)). |
| Two runs that differ only in `jax_enable_x64` give different float32 results. | A few computations round differently under x64 (listed in [Float64](precision-on-gpus.md#float64-and-the-x64-mode)). | Compare such runs under the same x64 setting. |

## Finding where a value diverged

1. Check the data for NaN and `inf` with `jnp.isfinite`.
2. Check the manifold constraint over the batch: `jax.vmap` of `is_in_manifold`.
3. Check the largest scaled radius of the points against the limit of their model
   ([How far each model reaches](limits-by-manifold.md#how-far-each-model-reaches)).
4. Switch to float64: enable x64 and build the manifold, or the layer, with `dtype=jnp.float64`.
   If the problem disappears, it was precision; if not, look for a bug or a diverging model.
