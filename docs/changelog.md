# Changelog

All notable changes to Hyperbolix will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Below float32 (bfloat16, float16), `spatial_to_hyperboloid`, `Hyperboloid.hcat`, `Hyperboloid.log_radius_concat`, `_hcat_conv_operands` (used by `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D` and `HyperboloidHRCConv2D`), and `HyperboloidILNNConv2D` now square, sum, add `1/c`, and take `sqrt` in float32 before rounding the rebuilt time coordinate once to the input dtype. Float32 and float64 are unchanged bit for bit.
- Below float32, `hyperboloid_midpoint(..., centroid_form="gemm")` keeps the spatial contraction `weights @ s` in the input dtype with float32 accumulation (`preferred_element_type`), rebuilds each positive finite time coordinate from its spatial part in float32, and evaluates `h_0`, the lower-bound floor, the normalizer, division, and the output time rebuild in float32 before rounding once (guarding `weights` with `jax.lax.optimization_barrier` so XLA:GPU does not elide `f32 -> bf16 -> f32` on the mixed-dtype time contraction). On a trained HELM-MiCE 120M model on an A100 (32 sequences × 2,048 tokens across 6 layers, vs float64), pairing this with `score_dtype=jnp.float32` reduces `HyperboloidMLA`'s largest bfloat16 output error from 1.79 nats (1.85 with `score_dtype=jnp.float32` alone) to 0.155 nats (`mice1` input-gradient error 6.89 % → 1.64 %). Float32, float64, and `centroid_form="variance"` are unchanged bit for bit.
- Documented the recommended mixed-precision recipe for deep/wide hyperboloid models (`float32` activation and parameter stream + `jax_default_matmul_precision="BF16_BF16_F32"`, keeping geometry contractions pinned at `HIGHEST`) in [Precision on GPUs](user-guide/numerical-stability/precision-on-gpus.md) and [Training workflows](user-guide/training-workflows.md).

## [2.2.0] - 2026-12-23

### Breaking changes
- Removed the unused `hyperbolix.utils` (and `hyperbolix.utils.math_utils`) helpers `acosh`, `capped_exp`, `smooth_clamp`, `smooth_clamp_min` and `smooth_clamp_max`, which no manifold or layer in the library uses ([migration](migration-2.0.md#from-21-to-22-unused-math-utilities-removed)).

### Changed
- The source distribution is written in the pax tar format, which PyPI will require for new uploads; 2.1.0 was uploaded with GNU-style headers. Building from source now needs `uv_build` 0.13.0 or newer.
- `Poincare.ptransp` and `Poincare.gyration` build only the `c > 0` form of their gyration denominator, as `Poincare.addition` already did, avoiding the `c ≤ 0` branch's second pass over the inputs. A `c ≤ 0` passed to the ball (outside its documented range) now takes the `c > 0` form, as in `addition`.
- On GPUs and other non-CPU accelerators, `safe_norm` and the hyperboloid polar frame reduce the rescaled sum of squares `Σ(v/d)²` in the same read of `v` as `max|v|`: fixed-scale sibling sums (two sums in the floored hyperboloid frame up to 32 float32 entries and 65,536+ float64 entries; three sums otherwise, covering float32 and float64 rows up to 10^6 entries) are reduced beside the maximum and rescaled by an exact power of two. CPU keeps the literal two-pass form via `jax.lax.platform_dependent`. All derivatives use the literal form's tangent, matching 2.1.0 in value and derivatives (up to GPU reduction order).
- `Hyperboloid.expmap_0` computes its time coordinate `x₀ = √(1/c + ratio·(ratio·‖v_s‖²))` directly from the already-reduced spatial squared norm instead of calling `_proj`, avoiding a re-reduction that XLA:GPU lowered to a serial lane-0 loop inside `input_concatenate_fusion`.
- `Hyperboloid.ptransp` unifies the near-origin and polar-frame spatial branches into one `v_s + scale·(x_s + y_s)` expression with scalar time-slot masking, and places an optimization barrier on the recomputed time coordinate `res₀` before `concatenate` so XLA:GPU keeps the tangency dot in a parallel reduction fusion rather than a serial lane-0 concatenate loop.
- `hyperboloid_residual` averages only the spatial coordinates before rebuilding the time coordinate via `spatial_to_hyperboloid`, avoiding a discarded ambient time-slot average and reducing concatenate fusions on GPU.
- `math_utils.asinh` retains its `1/hypot(1, x)` custom JVP so `asinh''` stays accurate past `|x| ~ 3.49e12` in float32 and `~2.82e102` in float64 on CPU (where JAX's built-in `_asinh_jvp` flushes `-0.5·rsqrt(x² + 1)/(x² + 1)` below `finfo.tiny`).
- `math_utils._tanhc` and `math_utils._artanhc` call far-branch helpers without the unreachable `|x| < 1/8` Maclaurin series (bitwise identical above the `1/4` seam).
- Scalar/elementwise `math_utils` helpers (`tanh`, `atanh`, `sinh`, `cosh`, `safe_sqrt`, `safe_hypot`, `_even_ratio` ratios, and Maclaurin series helpers) are wrapped with `jax.checkpoint(..., prevent_cse=False)` so reverse-mode AD saves only their inputs instead of 15–25 internal intermediates per call (eliminating per-intermediate `dynamic_update_slice` residual kernels inside `lax.scan` / `nnx.scan` while leaving non-scan `value_and_grad` unchanged). Values and derivatives agree to floating-point rounding (up to ~1.7e-7 relative on float32 composite layers on CPU and ~3.8e-7 on GPU because XLA fuses the rematerialized backward differently).
- `PoincareBatchNorm2D` in training mode shares one `logmap` pass with the Fréchet variance via `poincare._logmap_and_sqdist`, computing `d(x, μ)² = 4·‖x − μ‖²·(arsinhc(u²)/B_μ)·(arsinhc(u²)/B_x)` from the chord, boundary gaps and `arsinhc` already evaluated by `logmap` instead of running a separate `frechet_variance` (`vmap(sqdist)`) pass. Values, first derivatives and the `2·g/N` coincident-point Hessian agree to floating-point rounding; `Poincare.logmap` and public `frechet_variance` are unchanged.

## [2.1.0] - 2026-12-19

### Breaking changes
- `sqdist(x, y, c)` is now part of the `Manifold` protocol. A user-defined manifold without it no longer passes `isinstance(m, Manifold)`, and `frechet_variance` and `ProductManifold.sqdist` raise `AttributeError` for it; building a `ProductManifold` with it as a factor, and the other methods of that product, still work. Add a `sqdist` method ([example](migration-2.0.md#from-20-to-21-a-custom-manifold-needs-sqdist)).
- `spatial_to_hyperboloid` no longer floors the squared time coordinate `‖y_s‖² + 1/c` at `eps`, and the functions and layers that only passed `eps` on to it no longer take it: `spatial_to_hyperboloid`, `sinh_lift_to_hyperboloid`, `hyperboloid_hrc`, `hyperboloid_htc`, `hyperboloid_residual`, `hyperboloid_scale`, `hyperboloid_avg_pool2d`, `hope`, the five `hyperboloid_*` activations, and the constructors of `HyperboloidHTCLinear`, `HyperboloidHRCConv2D`, the HRC dropout and normalization layers, `HyperboloidFGGBatchNorm`, `HyperboloidSoftmaxAttention`, `HyperboloidSwiGLU`, `HyperboloidResidual`, `HyperboloidPositionalEncoding` and `HyperboloidRoPE` ([migration](migration-2.0.md#from-20-to-21-the-time-coordinate-is-rebuilt-without-eps)). With the default `eps = 1e-7` the floor acted only where `‖y_s‖² + 1/c < 1e-7`, which needs an output curvature `c` above 1e7 or below 0: above 1e7 the time coordinate is now exact, and below 0, where there is no sheet, it can be NaN. Elsewhere values and gradients are unchanged bit for bit on CPU. A call that passed a larger `eps` had the floor act from `c > 1/eps`, where the time coordinate is now exact too.

### Added
- `Poincare.sqdist(x, y, c)` returns the squared geodesic distance, with the Hessian of a squared distance at a coincident pair: twice the metric, `2·λ_x²·I`. `dist(x, y, c) ** 2` has a zero Hessian there. Close pairs take a series in `c·‖x − y‖²/((1 − c‖x‖²)(1 − c‖y‖²))` and farther pairs the square of `dist`'s expression, so the value keeps the accuracy of `dist`; at `c = 0` it is `4‖x − y‖²`.
- `Stereographic.sqdist(x, y, c)` does the same at both signs of `c` and at `c = 0`, and its derivatives in `c` are continuous across zero.
- `Klein.sqdist(x, y, c)` does the same for the Klein metric, built from the cancellation-free quantity of `Klein.dist`; at `c = 0` it is `‖x − y‖²`, because Klein coordinates at `c = 0` are twice the Poincaré ones.
- `ProperVelocity.sqdist(x, y, c)` lifts both points to the hyperboloid, as `ProperVelocity.dist` does, and returns the hyperboloid's squared distance. 2.0.0 did not have this method.
- `Euclidean.sqdist`, `HalfSpace.sqdist` and `ProductManifold.sqdist` give every manifold a squared distance, and `sqdist(x, y, c)` is part of the `Manifold` protocol. `Euclidean.sqdist` is `‖x − y‖²`. `HalfSpace.sqdist` is built from the scaled chord of `HalfSpace.dist`, as a series near a coincident pair, so its Hessian there is twice the metric, `2·I/(c·x_n²)`; like `dist`, it needs `c > 0`. `ProductManifold.sqdist` is the sum of the factors' `sqdist`, the square of `dist`.
- New tests check these three against `dist ** 2` (within 4.8 ulp on CPU and on an A100, as for every manifold of the generic suite), their Hessian at a coincident pair against twice the metric (4.1e-16 in float64, 2.0e-7 in float32), their float64 Hessian against fourth-order finite differences of the value (1.2e-9 on `HalfSpace`, 7.5e-8 on a product of four chart models), and float32 against float64 at coincident pairs, pairs 1e-12 to 1e-3 apart and far pairs (at most 3.8e-6, in the Hessian of the product at a far pair). The derivative of `HalfSpace.sqdist` in `c` is `−sqdist/c`, as it should be.
- New tests take first and second derivatives of `dist`, `sqdist`, `logmap`, `ptransp`, `gyro_difference` and `addition` on `Poincare`, `Stereographic` (both signs of `c`), `Klein` and `ProperVelocity`, at the origin, at coincident pairs, on one ray and at equal radii, with the pairs near scaled radius 1 and the origin paired with a point at scaled radius 4 (2 in `Klein` and on the sphere). On CPU and on an A100, the float64 Hessians agree with finite differences to 8.7e-9, float32 derivatives agree with float64 to 1.5e-3 (the largest error, in a mixed derivative in `c` of `ProperVelocity.sqdist` near a coincident pair), and the Hessian of `sqdist` at a coincident pair agrees with twice the metric to 4.3e-16 in float64 and 2.6e-7 in float32.

### Changed
- `frechet_mean`'s default `tol` depends on the dtype: `1e-8` in float64 as before; in float32 and below the loop stops once the scaled update `√c·δ` is at most `16·eps`. In float32 the update norm never fell below 1e-8, so every call ran all `max_iters = 100` iterations; it now stops after a median of 5, and the mean is within about 8 eps (scaled distance) of the converged one, inside the scatter of the iterates the old default returned (Hyperboloid, Poincaré and PV, `c` from 0.1 to 100, spread up to 2). For a wide spread far from the origin it still runs all 100. `HoroPCA(frechet_tol=None)` passes the default on.
- `Hyperboloid.expmap_0` ignores the time slot of its tangent vector, as `expmap`, `ptransp_0`, `tangent_norm` and `tangent_inner` already did. It read it through the Minkowski norm `√max(‖v_s‖² − v₀², 0)`, which sent a row with `|v₀| ≥ ‖v_s‖` to the origin. A hyperboloid layer with `input_space="tangent"` fed a raw feature tensor now uses its first column nowhere; for a tangent vector with `v₀ = 0` (`embed_spatial_0`) values and first derivatives are unchanged bit for bit.
- The hyperboloid pair distances no longer take a maximum over the coordinates of every pair. `Hyperboloid.dist`, `sqdist`, `lorentzian_sqdist` and `logmap`, `ProperVelocity.dist` and `logmap`, and the layers built on them now square the Klein chord `x_s/x₀ − y_s/y₀` after scaling it by the power of two at or below the pair's factor `√c·√(x₀·y₀)/2`, instead of rescaling it to its largest coordinate, which took a maximum over the coordinates of every pair. The scale is capped at 2^60 (float32), and the remaining factor is applied after the sum, so the sum stays finite for every pair of stored points. On an A100, a training step of an InfoNCE loss with a learned curvature (batch 2,048, dimension 64) takes 18 % less time than in 2.0.0 on squared hyperboloid distances and 16 % less on distances; stacks of 4 and 8 residual blocks (width 512) take the same time as in 2.0.0, which is 5 % more than in 1.7.0. Both scales are powers of two, so only the rounding can change. On an A100, values and all derivatives were bitwise unchanged in our accuracy set, and `dist` values in batches of 4,096 pairs; in batches of 256 pairs XLA compiled the two forms differently, and values moved by up to 3.7 ulp (for close pairs, within the rounding of the stored points) and gradients by up to 6.3 ulp of their largest entry. On CPU the values are unchanged and derivatives move by a few ulp. The error against float64 is the same as before. One float32 limit moves. Two points closer than about `2e-19/√c` (up to `√d` times that when the difference is spread over `d` coordinates) lose their distance: on CPU the distance from a tiny point to the origin is 0 with a zero gradient, where 2.0.0 resolved it down to about 2.5e-32, and on a GPU it is inexact down to about 3e-23. Float64 is unchanged apart from the close-pair floor, about `3e-154/√c`. In float16, which the docs do not cover, `dist` and `sqdist` overflow from a geodesic angle of about 22.2, where 2.0.0 stayed finite up to the float16 limit of one point, and once the two scaled radii add up to more than about 9, close pairs can lose their distance and get non-finite gradients, which 2.0.0 kept finite. [Limits by manifold](user-guide/numerical-stability/limits-by-manifold.md) lists the close-pair limit.
- `frechet_variance` takes the mean of `manifold.sqdist` instead of the mean of `manifold.dist ** 2`, so in a point that equals the mean its Hessian is `2·g/N`, with `g` the metric there, instead of 0. With a fixed `c` the values change by rounding. On an A100, on `PoincareBatchNorm2D` inputs (batch 128, 16×16, 64 channels, `c` = 0.1 and 1, three spreads and one tight batch), the float32 output is bit for bit the same in two of three processes and differs by 2.5 eps of its largest entry in the third, where 2.0.0's own variance came out differently; in float64 the variance moves by at most 1.6 eps and the output by 2.7 eps. The gradient in a learnable `c` changes by more, and is now right: in float32 the derivative of `Poincare.dist` in `c` loses accuracy as the scaled radius `√c·‖x‖` shrinks (on an A100, 1.4e-3 relative at `c = 1e-4` for two points 0.1 apart at radius 0.37), while that of `Poincare.sqdist` stays within 1.1e-7. At `c = 0`, outside the documented range, `PoincareBatchNorm2D` now returns the flat limit instead of NaN. On an A100 in float32, a 16-step training scan of `PoincareBatchNorm2D` at that size takes 1.000 [0.995, 1.010] of its 2.0.0 time, against 1.001 [0.994, 1.004] between two runs of the same code.
- `Hyperboloid.ptransp` and `ProperVelocity.ptransp` are back on the two-region structure of 1.5.2, built on the 2.0 polar frame: the closed form `v + scale·(x + y)` when either point lies within scaled radius 0.1 of the origin, and elsewhere the same sum with its scale read off the polar frame. The spatial helper has 23 lines of code instead of 60, and its first and second derivatives stay right at coincident points, on one ray and at the origin. This withdraws 1.7.0's isometric radial transport: the sum cancels along the base point's direction whenever the geodesic passes closer to the origin than the base point, that is for a long inward transport and for two far points at a wide angle, so in float32 such a transport is accurate to the order of `eps·cosh(a)` relative to `‖v‖`, `a` the larger scaled radius of the two points. Against the exact transport (`c = 1`, `D = 8`, largest of 16 draws, A100), a unit radial tangent carried to the origin is off by 1.2e-3 from `a = 10` and 1.7e-2 from `a = 12` (2.0.0: 4.5e-4 and 2.9e-3), and a transport between two points at `a = 10`, 90° apart, by 4.1e-3 (2.0.0: 5.6e-4). The short steps of the Riemannian optimizers and radially outward transports keep their 2.0.0 accuracy, and float64 stays within 5.4e-12 at `a = 10` (2.0.0: 2.3e-12). The time coordinate is still read off tangency at `y`. On an A100 in float32, a 16-step scan of Riemannian Adam on a 10,000-row hyperboloid embedding takes 0.92 of its 2.0.0 time, and one transport of 10^5 or 10^6 pairs at `D = 16` takes 0.73 or 0.84.
- `PoincareVQEmbedding(squared_commitment=True)` and CO-SNE with `exact_cauchy=True` take the squared distance from `Poincare.sqdist` instead of `dist ** 2`. Their second derivatives are now right at a query that equals its code and at two embedding points with the same coordinates, where `dist ** 2` has Hessian 0. Values and gradients move by rounding; the default losses are unchanged.
- `PoincarePPConv2D` no longer builds the patches. It takes the products of the patches with the kernel from one convolution and the patch norms from a window sum, and evaluates the same score from them. On an A100 in float32, a training step of a Poincaré ResNet-20 (batch 128, 32×32 images) takes 0.77 of its previous time at widths 16, 32 and 64 and 0.92 at widths 4, 8 and 16, with 26 % and 19 % less temporary memory; the gradient of one 3×3 layer takes 0.33 of its time on 32×32 images with 16 channels and 0.51 on 8×8 with 64. Outputs and gradients move by rounding. The network's float32 gradient is as close to float64 as before (64 seeds), but from 128 channels on the GPU library picks another algorithm for the gradient of a 3×3 kernel, whose largest error is 7e-6 of its largest entry instead of 4e-7. A patch norm past 1.8e19 (256 in float16) now gives NaN, where the rescaled norm stayed finite.
- `wrapped_normal_poincare.log_prob` scales `logmap(z, mu)` by the conformal factor of the mean instead of transporting it to the origin, which is the same vector. Values are unchanged; gradients move by rounding.
- Guards and repeated work that never acted on inputs float32 can represent are gone, so these operations do less work: the power-of-two rescale of a tangent input in `PoincarePPLinear`, `PoincarePPMLR` and `PoincareVQMLR`, as in `PoincarePPConv2D` above; a second rescale in the output map of `PoincareBusemannLinear`; the overflow-free column norm of `HyperboloidFGGLinear`, `HyperboloidFGGConv2D` and `HyperboloidFGGMLR`, whose bias gate was already NaN wherever that norm could act; the rescaled radius in `log_prob` of both wrapped normals; a closed form that `scalar_mul` on `Poincare`, `ProperVelocity` and `Stereographic` and the GyroBN and GyroRMSNorm layers computed and then discarded; a second root in `Klein.logmap_0`; repeated evaluations of `1/β` in `ProperVelocity.tangent_inner` and `tangent_norm`; and a rescaled norm that HoroPCA squared. On CPU every value is unchanged bit for bit, except HoroPCA's, which move by rounding. First and second derivatives move by rounding, about 1e-7 of the largest entry in float32 and 1e-16 in float64; the float32 gradient of a saturated `PoincareBusemannLinear`, which was already off by up to half its largest entry, moves by up to 1.6e-2. On CPU and on an A100 the float32 error against float64 is the same as before, and no output changes between finite and non-finite. A tangent input to the Poincaré++ layers and heads with a norm past 1.8e19 (256 in float16) now gives ±inf scores and NaN layer outputs, where the rescaled norm kept them finite.
- `hyperboloid_midpoint` and `poincare_weighted_midpoint` return NaN for a row whose weighted sum has no midpoint, instead of a finite point that looked plausible: on the hyperboloid a sum that is spacelike, past-pointing, or zero in time but not in space; on the ball, for `c > 0`, a negative spread or a total weight that is negative, or zero with mass left over. Only negative weights, which neither function supports, make such a row. Rows with non-negative weights, the all-zero row included, signed rows whose sum is valid, and `poincare_weighted_midpoint` at `c < 0` are unchanged bit for bit.
- The FGG layers (`HyperboloidFGGLinear`, `HyperboloidFGGConv2D` and both score forms of `HyperboloidFGGMLR`) no longer clip the hyperplane offset `beta` to ±100. In float32 and bfloat16 nothing changes, because `sinh` and `cosh` already clip their argument at 88.72 (88.5 in bfloat16). In float64 the bias gradient for `|beta|` between 100 and 709.78, where the same clip binds, is no longer 0.
- In bfloat16, `math_utils.atanh` clamps its argument at `1 − min(10·eps, eps^0.75/2)`, 0.988 after rounding instead of 0.922, and `math_utils.tanh` no longer clips its output. Bfloat16 `Poincare`, `Stereographic` and `Klein` points therefore reach the projection cap at scaled radius 4.28 (`Klein` 2.14), where they stopped at 3.20 (1.60) with a zero radial gradient, and bfloat16 `tanh` follows the true value up to its input clip at 2.77 (0.964 at 2, where it returned 0.921875). In float16, which the docs do not cover, the margin moves too, from 9.8e-3 to 2.8e-3. Float32 and float64 `atanh` are unchanged bit for bit, and their `tanh` changes only in the saturated tail, by at most 1.07e-6 in float32.
- The ball models (`Poincare`, `Stereographic`, `Klein`) and the isometry maps no longer floor the boundary gap `1 − c‖x‖²`. A point that was never projected, such as a stored point while a learned `c` grows or a point mapped into Klein, is read at its own radius past the cap: an unprojected float64 Poincaré point at scaled radius 30 reads 30.0, where it read 28.4. A point on the boundary is infinitely far from every other point, and the maps to the hyperboloid and to proper velocity send it to `inf` or NaN. The distance between a point outside the ball and one inside is NaN; between two points outside it is a finite number with no meaning, and no check is added.
- `Klein` reads far points mapped in from another model at their own radius instead of at 6.67 (float32) / 14.21 (float64, both at `c = 1`). In float32 at `c = 1`, a point mapped from the hyperboloid at scaled radius 8 reads within a median 0.038, and from about 8.5 a growing share of directions gives `inf` or NaN ([Limits by manifold](user-guide/numerical-stability/limits-by-manifold.md#klein)). `Klein.expmap` of a step whose squared norm overflows returns NaN instead of the base point.
- `hyperboloid_to_klein` returns NaN for a point whose time coordinate is 0, such as an all-zero row, where it returned the Klein origin, and `hyperboloid_to_poincare` returns `inf` for `√c·x₀ = −1`, where it returned a finite point of norm 5e14. On the sphere (`c < 0`), `Stereographic.geodesic_unit` at `t = inf` returns NaN instead of a finite point, and `Stereographic.expmap_0` of a tangent vector with an infinite entry is NaN in every coordinate, not only in that entry. Its derivatives on the sphere move by rounding (about 1 ulp in the gradient), since the `tan` ratio no longer caps its argument.
- `Hyperboloid.expmap_0` of a tangent vector longer than 1.84e19 (float32) returns a point with time coordinate `inf` instead of the origin.
- A hyperboloid point on the lower sheet (`x₀ < 0`) away from the origin gives NaN in `Hyperboloid.logmap`, `ptransp` and `gyro_difference`, where `logmap` and `ptransp` returned a finite, wrong result.
- `HalfSpace.retraction` no longer projects its result. On CPU, a downward step with `v_n/x_n` below −87.3 (float32) / −708.4 (float64) underflows the height to 0, and `dist` to the result is NaN; it was pinned at distance 87.34 / 708.40.
- `LearnableCurvature(parameterization="log")` no longer caps its exponent. With `c_max=None`, a raw parameter past 88.72 (float32) gives `c = inf`, where it gave `c = 1.4e38` with gradient 0; with bounds, `c` stays at `c_max` and the gradient is non-finite instead of 0.
- The gyro normalization layers (`HyperboloidGyroBatchNorm`, `PVGyroBatchNorm` and the three GyroRMSNorm layers) no longer guard `c = 0`. They need `c > 0`; at `c = 0`, `PoincareGyroRMSNorm` and `PVGyroRMSNorm` return NaN.
- `HyperboloidILNNConv2D` no longer floors its rebuilt time coordinate, so an input off the sheet of the call's `c`, or `c < 0`, can give NaN.
- `poincare_weighted_midpoint` (also the batch mean of `PoincareBatchNorm2D`), the codebook update of `PoincareVQEmbedding` and `Klein.einstein_midpoint` no longer project their result. With non-negative weights the midpoint stays inside the ball; for a cluster of points on the cap it can lie a few ulp past the cap.
- `HoroPCA.explained_variance_ratio_` is NaN when every point coincides, where it was 0.
- `uniform_poincare.sample` returns NaN for `n ≥ 3` once `√c·R` reaches 45.05 in float32 (355.6 in float64), where its rejection loop cannot run; it returned points on the chart edge, with radii from an exponential tail. For `n = 2` it is NaN past 89.42 (710.5), as before, and `n = 1` radii are exact at any `R`. Points past the chart ceiling (12.65 in float32) still lie on the chart edge.
- Floors, selects, projections and `stop_gradient`s that never act on in-range input are gone from the manifolds, the shared ball code, the isometry maps, the layers, `frechet_mean`, HoroPCA, CO-SNE and `uniform_poincare`; among them the second projection after the gyro bias of `PoincareGyroRMSNorm` and the smoothed distance in the HoroPCA loss. In range, values are unchanged bit for bit or move by rounding, and the float32 error against float64 is the same as before. On an A100 the training steps that run through these operations take between 1.2 % less time (Poincaré BatchNorm2D) and 1.5 % more (an MLP with ProperVelocity GyroBN) than before.

### Fixed
- In float32, the derivative in `c` of `dist` and `dist_0` on `Poincare`, `Klein` and `Stereographic` (both signs of `c`) lost accuracy as the scaled distance `√c·d` shrank, because the closed form `2·asinh(√c·s)/√c` makes it a difference of two nearly equal terms. Below a scaled distance of about 0.5 (0.25 in `Klein`) the two methods now evaluate the Maclaurin series of `arsinh(z)/z`, or of `artanh(z)/z` for `dist_0`, as `sqdist` does; farther pairs keep the closed form. On an A100, for two points 0.1 apart at radius 0.37 and `c = 1e-4`, the relative error of the derivative in `c` falls from 1.4e-3 to 7.8e-8 on `Poincare`, from 3.4e-3 to 3.6e-8 on `Klein` and from 5.6e-3 to 2.5e-8 on `Stereographic` at `c = -1e-4`; for two points at radius 1e-3 and `c = 1e-2`, from 3.2 to 2.2e-8 on `Poincare` and from 10 to 1.5e-7 on `Klein`; for `dist_0` at radius 1e-3 and `c = 1e-2` it was 100 % on `Poincare` and 50 % on `Klein`. For `|c|` from 1e-6 to 1 every tested case is now within 7.6e-7 of float64, on CPU and on an A100. Below the seam values move by at most 2.73 ulp, and `dist` moves by at most 2.89 ulp up to scaled radius 7 (CPU and A100). Above the seam `dist_0` evaluates the same closed form as before, but compiled together with the series it can round differently, and near the cap the conditioning of `artanh` (78 at scaled radius 7) amplifies a one-ulp difference: from scaled radius about 4.5 to 7, at `c = 1e-4`, a value moves by up to 75.2 ulp in float32 and 73.2 ulp in float64 on CPU (`Stereographic`, under `vmap` without `jit`) and by up to 72.0 and 77.7 ulp on an A100 (`Poincare`), and by up to 39.0 ulp at `c = 1` (CPU and A100). Which model and calling context round differently depends on the device and, on the A100, on the process; in another A100 process `Stereographic.dist_0` moved by up to 116 ulp in float32 at `c = 1e-4`. The largest error against a higher-precision reference stays the same size, for example 28.0 ulp after against 45.8 before for float32 `Poincare.dist_0` at `c = 1` on an A100. At `c = 0`, outside the documented range, `Poincare.dist` and `dist_0` now return the flat `2‖x − y‖` and `2‖x‖`, and `Klein`'s `‖x − y‖` and `‖x‖`, instead of NaN. On an A100 in float32, a 16-step training scan of a 10,000 × 64 Poincaré embedding table whose InfoNCE loss takes `dist` over all 2,048 × 2,048 pairs of a batch, as pairwise-distance losses and `compute_pairwise_distances` do, takes 1.034 [1.024, 1.052] of its 2.0.0 time, against 1.003 [0.997, 1.024] between two runs of the same code. The gradient of `dist` alone costs more: 1.185 for the 2,048 × 2,048 matrix in one call, and 1.15 to 1.65 through 64 chained calls at batch 2,048 (width 64 and 512, `Poincare` and `Stereographic` at `c = -1`). The forward pass, which is all that `PoincareVQEmbedding`'s lookup between every input and every codebook vector runs, takes 1.026 for the 2,048 × 2,048 matrix and 0.94 to 1.01 through 64 chained calls.
- `HyperboloidGyroBatchNorm` and `PVGyroBatchNorm` in training mode: the batch variance has the right second derivative in a row that lies exactly on the batch mean. Each row's term `d(μ, x)²` was `(asinh(√c·‖x_s‖)/√c)²`, read through the norm of the centered row, whose Hessian is 0 where that row is exactly 0, so the row dropped out of every second derivative of the variance. In float64 at `c = 1`, for the rows `0`, `e₁`, `−e₁` and the first output coordinate of the `e₁` row, the second derivative in the first row's `e₂` coordinate was −0.212 instead of −1.008, and the gap equals that row's missing variance term. The term is now `‖x_s‖²·arsinhc(c·‖x_s‖²)²`: the Maclaurin series below `c·‖x_s‖² = 1/16`, as `sqdist` does, and the previous closed form above. A row whose centered coordinates are not exactly 0 already had the right Hessian, even 1e-18 away from the mean. The float32 derivative in `c` of the term no longer cancels at a small `c·‖x_s‖²` (relative error 1.6e-2 before at `c = 1e-4` and radius 0.37); the layer's own derivative in `c` at a small `c` stays limited by the centering on the hyperboloid, as [Derivatives and curvature](user-guide/numerical-stability/derivatives-and-curvature.md) describes. Outputs move by at most 3.06 eps of a row's largest entry on CPU and 2.84 eps on an A100, in float32 and float64, and a training step takes the same time as in 2.0.0 on an A100.
- `focus_transform`, and with it `HyperboloidLinearAttention`, takes plain Euclidean norms, as Hypformer's `fp` does. It took both norms as `sqrt(sum + eps)`, which floored the norm of `s^p` at `√eps` and shrank every token with small features below the norm `‖s‖` that the focus function keeps, and that token's weight as a key with it. In a 16-dimensional head at the default `eps = 1e-7`, a token whose ReLU part has norm 0.03 kept 1.6 % of its norm at power 3 (76 % at power 2), and one of norm 0.01 kept 0.11 % (18 % at power 2); at Hypformer's `eps = 1e-6`, a token of norm 0.1 kept 27 % at power 3. **Values change** at powers above 1 wherever a token's features are small; at power 1 the two norms are equal and nothing changes. The norms keep their power-of-two rescaling, so a large activation cannot overflow them, and the divisor is floored at the smallest normal number, which acts only where `s^p` underflows. In bfloat16 and float16 the function runs in float32 and rounds its result to the input's dtype; in float16 on CPU, `s^p` underflowed to 0 for a token with no positive feature, and its head returned 0 instead of its attention average. On an A100 in float32, `HyperboloidLinearAttention` takes the same time as before within 1 %, forward and with its gradient, in a loop of 16 calls at batch 8 × 1,024 tokens and on a graph of 16,384 nodes with one head of width 256.
- `math_utils.sinh` and `cosh` clipped their argument at `0.99·log(finfo.max)`, 87.84 in float32 and 702.7 in float64, so float32 values were 15 % low at 88.0 and 58 % low at 88.7, with gradient 0. The clip is now at `log(finfo.max)` rounded down: 88.72 in float32, 709.78 in float64 and 88.5 in bfloat16. A float32 `HalfSpace.expmap` of a horizontal step of length 88.0 from the origin landed at distance 87.84 and is now exact.
- `HyperboloidMoEGate`: when every selected expert's float32 score underflowed to 0, the routing weights were 0 and the token's routed output was the origin. The weights are now a softmax of the selected log-scores, as in float64: for two selected experts with logits −120 and −105 they are 3.1e-7 and 0.9999997. With `score_func="sigmoid"`, the affinities of the balance loss come from the log-scores too and stay right when every score underflows.
- `PVLinear` and `PVConv2D`: a score `v` with `√c·|v|` past the argument clip of `math_utils.sinh` gave the finite, saturated output `7.0e37/√c`. The output is now `sinh(√c·v)/√c` up to float32's overflow at 89.42, and `±inf` past it.
- `Hyperboloid.logmap` from a base point near the float32 coordinate ceiling to a target near the origin: the gradient was NaN from scaled radius 44.75 (`c = 1`) and the value NaN from 45.9 (`c = 10`). Both now follow float64 up to the ceiling.
- The series of `asinh(S)/S` that `Klein.logmap`, `HalfSpace.logmap` and `PoincarePPConv2D` use near `S = 0` had too few terms: at `S = 0.1` its float32 first derivative was off by 2.7e-6 and its second by 1.3e-4. It now takes the series of `arsinhc` in `math_utils`, off by 1.5e-9 and 2.2e-8.
- The Busemann score of a tangent input (`input_space="tangent"` on `PoincareBusemannLinear`, `PoincareBusemannMLR` and their hyperboloid counterparts) had a wrong Hessian at `v = 0`. At `c = 0.7`, with the class direction along the first axis, the Poincaré diagonal was (−1.67, 1.67, 1.67) instead of (0, 3.35, 3.35), and the hyperboloid one lacked `√c/2·I`. Near `v = 0` the score is now a series, and its Hessian matches central differences of the score.
- `Stereographic.antipode` of a point with `0 < ‖x‖ < 1e-15` returned a wrong finite point, `−1e10` instead of `−1e20` at `‖x‖ = 1e-20` and `c = −1`; it is now the exact inversion `x/(c‖x‖²)`. At `c < 0` the antipode of the origin is the point at infinity, `inf` in every coordinate, instead of the origin.
- For `0 < c < 1e-15`, `proj` on the ball models capped points at norm 3.2e7 instead of `(1 − eps^0.75)/√c`; the cap is now right at every `c > 0`. `Stereographic` reaches this range when a learned curvature crosses 0.
- `Stereographic`'s closed forms of `tan_κ` and `tan_κ⁻¹` took `√|c|` from `|c|` floored at 1e-15, so for `0 < |c| < 1e-15` with `|c|·‖x‖²` past the series range, `dist`, `sqdist`, `dist_0`, `expmap_0`, `logmap_0` and the maps built on them were wrong: at `|c| = 1e-20`, float32 `dist_0` returned scaled distance 0.045 for a point at 1 or 3. They now take the true `√|c|`, and `1` where the series is selected, so the derivatives at `c = 0` stay finite. Values and derivatives are bit-identical for `c = 0` and `|c| ≥ 1e-15`.

### Documentation
- [Derivatives and curvature](user-guide/numerical-stability/derivatives-and-curvature.md) describes the float32 error of the derivative in `c` of `dist` and `sqdist` on `Hyperboloid` and `ProperVelocity` at a small curvature, about `eps/(c·r·sep)` for spatial parts of norm `r` that are `sep` apart (on an A100, 5.4e-3 for `sqdist` at `c = 0.01`, `r = 0.37`, `sep = 0.01`), and recommends float64 when a learned curvature goes below about 1e-3. This is not fixed: the error comes from the time coordinates, which grow as `1/√c`. The same page describes the derivative in `c` through a `HyperboloidHTCLinear` followed by a `HyperboloidGyroBatchNorm`, which needs `"highest"` matrix products on a GPU.
- The `activation` of `HyperboloidFHNNConv2D` must act elementwise. The docs now say that the constructor rejects common functions that do not, and cannot detect every one.

### Tests
- `test_derivatives_at_a_tiny_spatial_part` tests spatial parts up to 1e-17 (float32) and 1e-151 (float64) instead of 1e-20, and expects `dist` to the origin to keep its value from there on; it skips the band below, where the scaled chord sum loses the distance on CPU and is inexact on a GPU. The new `test_float32_far_pair_with_a_tiny_klein_chord` holds far pairs whose Klein chord is down to 4e-22 to float64 in the values of the three distances and in the gradient of `logmap`; an unscaled chord sum fails it. `test_float32_far_pair_distance_matches_float64` holds `dist` and `sqdist` under `jit` to float64 for pairs whose scaled radii add up to 90 to 169. `test_float32_near_collinear_pairs_past_the_chord_scale_cap` holds `dist` to float64, with a finite gradient, for two points at scaled radius 88 a small chord apart.
- `test_bn_one_frame_second_derivatives` holds the pure second derivative at a coincident batch in training mode to central differences again.
- New tests hold `focus_transform` to a float64 transcription of Hypformer's `fp` for tokens of norm 1e-3 to 1e10 at powers 1 to 3, in float32 and float64, and keep a token with no positive feature finite at powers 3 and 6.
- New tests check that both midpoint functions return NaN for rows without a midpoint and keep a signed row with a valid sum, that `poincare_weighted_midpoint` at `c = -1` matches the mean of the sphere points, and that the FGG offset enters `V` and the bias gradient unclipped at `|beta| = 120` in float64, in both MLR score forms.
- `test_linear_attention_degenerate_query_gets_attention_average` scales the keys on its degenerate head to norm about 1e-3. With the corrected focus function, a query with no positive feature no longer brings the kernel-ratio denominator far below `eps` by itself, and the test checks that its input still exposes the `den + eps` spelling it guards against.
- Each fix of the `sinh` clip, the MoE gate, the PV output, the far-base `logmap`, the `asinh(S)/S` series, the tangent Busemann Hessian, the antipode and the small-`c` cap has a regression test that fails on the code before it, against an independent float64, closed-form or finite-difference oracle. The new `tests/test_ball_past_cap.py` holds points past the cap, and a point on the boundary, to the closed forms evaluated in 50-digit decimal arithmetic.

## [2.0.0] - 2026-12-15

2.0 redesigns the API of the manifolds, the layers and the utilities. [Migration to 2.0](migration-2.0.md) lists every rename, default and dimension change, with the argument that reproduces the 1.7 behaviour where one exists.

### Breaking changes
- The layers live in `hyperbolix.nn` and are named `<Manifold><Family><Kind>`, for example `HyperboloidHTCLinear` and `PoincarePPConv2D`.
- The curvature `c` is a required argument of every manifold method and every layer call, `Euclidean` included. Manifolds store no curvature, and layers no longer take `manifold_module`.
- Layer constructors, and the call arguments after `c`, are keyword-only. `in_dim`/`out_dim`/`dim`, `init`, `init_scale`, `init_gain`, `dtype` and `norm_eps` mean the same on every layer.
- Every `Hyperboloid` layer, normalization, pooling and positional encoding takes the ambient dimension `d + 1`. Hyperboloid layers and product factors raise `ValueError` for an ambient dimension below 2.
- `Hyperboloid.sqdist` returns the squared geodesic distance; 1.7's squared Lorentzian distance is `Hyperboloid.lorentzian_sqdist`.
- `version_idx` is removed. `Hyperboloid.dist` and `dist_0` take `smoothed: bool = False` instead.
- `compute_hyperbolic_delta` and `get_delta` call the maximum δ `version="max"`; `"smallest"`, which returned it, raises `ValueError`.
- Removed without replacement: the wrapped normal's `sigma=`, `ProductManifold.curvatures`, `poincare_weighted_midpoint(..., eps=)` and `hyperbolix.utils.delta`.
- Changed defaults: `pad_mode="origin"` on the four HCat and LogCat convolutions, `deterministic=False` on the FHNN layers, and `update_running_stats` on all five batch norms.
- `PoincareVQEmbedding` computes and returns in its `dtype`.
- Changed init defaults: `PoincarePPLinear` and `HyperboloidPLFCLinear` draw with `init="row_norm"`, and `HyperboloidFHCNNLinear` with `"fan_out"` when `normalize=False`. Each has a setting that restores the 1.7 draw bit for bit.
- Under `init="fan_out"` the FGG layers pick `init_gain` from the activation: 1 without one and `sqrt(2)` with ReLU, both divided by the square root of the kernel area in `HyperboloidFGGConv2D`. A setting restores the 1.7 draw bit for bit.
- The sigmoid scale of the FHCNN and FHNN layers is named `init_sigmoid_scale` (default `2.3`), apart from the kernel's `init_scale`.
- `HyperboloidEmbedding` raises `ValueError` for a non-finite `c` or `init_radius`.
- The minimum versions are JAX 0.12.1 and Flax 0.12.10 (were 0.9 and 0.12.5, which were never tested). Flax 0.12.5 to 0.12.9 do not import with JAX 0.11 or later, and JAX 0.10.0 to 0.12.0 fail hyperboloid derivative tests at the origin that 0.12.1 passes. A weekly CI run now tests the oldest and the newest allowed versions.

### Added
- `HyperboloidHRCConv2D` takes `eps` (default `1e-7`), the floor of the time rebuild, as the other HRC layers do; it replaces a fixed `1e-8`, and outputs are unchanged for `c` below 1e7 (below 65504 in float16).
- `uniform_poincare.sample`, `log_prob` and `volume` raise `ValueError` for a dimension that is not a positive integer, `bool` included.
- `Hyperboloid.compute_mlr` and `HyperboloidFHCNNMLR` take `score_form="combined"`, whose float32 error does not grow with the hyperplane offset: near a hyperplane at scaled radius 10 and scaled offset 4, the largest logit error falls from 0.15 to below 1e-4 on an A100. It costs 1 to 3 % of a ResNet-18 training step as a classification head and 2.5 to 12 times the direct form inside stacked hyperplane layers, so the default stays `score_form="direct"`.
- `score_form="combined"` is also on `ProperVelocity.compute_mlr` and `PVMLR`, `Poincare.compute_mlr_pp` and `PoincarePPMLR` (ball and tangent input), `PoincareVQMLR` and `HyperboloidFGGMLR`; the default stays `"direct"`, bit for bit. Near a hyperplane at scaled radius 10 and scaled offset 4, the largest float32 logit error on an A100, direct against combined, is 0.15 against 8.0e-5 for `PVMLR`, 0.30 against 4.1e-4 for `HyperboloidFGGMLR`, 0.13 against 6.3e-4 for `PoincarePPMLR` with ball input and 0.14 against 7.6e-5 with tangent input. With ball input `PoincarePPMLR` keeps an error that grows with the input's radius. `PoincareGaneaMLR`, the Busemann heads and the stacked hyperplane layers do not take the option.
- As a ResNet-18 head on an A100, `score_form="combined"` costs 1.0 to 1.4 % of a training step at 100 classes and 2.9 to 3.0 % at 1,000 classes, about the same for every head; the head alone takes 1.2 to 5.8 times as long as with the direct form.

### Changed
- `dist`, `sqdist`, `lorentzian_sqdist`, `logmap` and `gyro_difference` of `Hyperboloid`, and `dist`, `logmap` and `gyro_difference` of `ProperVelocity`, have correct second derivatives, and mixed derivatives in the curvature, at the origin, at coincident pairs and on one ray. In float64 the gradient and Hessian agree with a multiprecision reference in all 1,244 tested cases; 1.7's Hessian is wrong in 258.
- `sqdist` and `lorentzian_sqdist` have the Hessian of a squared distance at a coincident pair, twice the metric. `dist(x, y, c) ** 2` has a zero Hessian there, as 1.7's `sqdist` had.
- `dist`, `sqdist` and `lorentzian_sqdist` are computed from the spatial parts of the two points. A stored time coordinate changes the result only when it is not finite, and its gradient is 0 ([Derivatives and curvature](user-guide/numerical-stability/derivatives-and-curvature.md)).
- Float32 `dist` of a close pair on a coordinate axis is accurate to the rounding of the stored points, no longer beyond it: a pair 1e-4 apart at scaled radius 5 has relative error 5e-4, where 1.7 had 1e-7. The error stays inside the storage floor `eps·sinh(a)/√c`; close pairs off the axes keep 1.7's accuracy.
- On an A100 at batch 2,048 in float32, a gradient through 64 chained calls of `dist`, `sqdist`, `lorentzian_sqdist` or the proper-velocity `dist` takes 0.88 to 1.08 times as long as in 1.7 (`sqdist` against 1.7's `dist ** 2`). The gradient of a 2,048 by 2,048 pair matrix takes 1.13 to 1.21 times as long for `dist`, in the same memory, and 1.27 times as long for `sqdist` as 1.7's `dist ** 2`, in 1.16 times the memory.
- `Poincare.dist` and `Hyperboloid.dist` compile a single variant.
- `Hyperboloid.busemann` forms `x₀ − ⟨x_s, v⟩` in chord form, `1/(c(x₀ + R)) + (R/2)‖x_s/R − v‖²` with `R = ‖x_s‖`, instead of 1.7's quotient `(1/c + ‖x_s − q·v‖²)/(x₀ + q)` with `q = ⟨x_s, v⟩`. This moves `HyperboloidBusemannMLR` and `HyperboloidBusemannLinear` with `input_space="manifold"` and `horo_projection` with one component (so `HoroPCA` with one component); the tangent-input and Poincaré Busemann layers and the MLR heads are unchanged. In a single layer at scaled radius up to 2.9, float32 outputs move by at most 9.5e-7, the input gradient along the sheet by at most 4.7e-7 and parameter gradients by at most 1.9e-6.
- On an A100 in float32 at width 513 and batch 2,048, a training step with the chord form takes 0.57 times as long as with the quotient form for a 1,000-class Busemann head, 0.61 for one wide `HyperboloidBusemannLinear`, 0.51 for a stack of 4 layers, and 0.54 (4 layers) and 0.63 (8 layers) with `HyperboloidGyroBatchNorm` between the layers. A network of 4 layers of width 129 at batch 256 is within 1 % at 16 steps per dispatch. Stepped one dispatch at a time it ran 13 to 18 % slower with the chord form, but the GPU then stayed below its boost clock and ran at a lower clock in the chord form's processes (about 810 MHz against 1,020 MHz), which alone accounts for the gap; whether the code causes it is not settled.
- For an input whose direction is aligned with the class direction, the largest float32 logit error of the hyperboloid Busemann layers on an A100 is 2 to 17 times smaller than with the quotient form at exact alignment and 2.2 to 9.6 times smaller at 1e-6 rad; from 1e-4 rad the two forms agree within 0.8 to 1.3 times. In bfloat16 the chord form is worse at exact alignment: at width 512, a largest error of 0.31 against 0.06 at scaled radius 6, and 2.2 against 0.18 at 8.
- In float32 on CPU and on an A100, the gradient through a far hyperboloid point in the Busemann layers stays within 2e-6 of float64 for random directions until the point overflows, at scaled radius 45 to 46 (`c = 1`) and 44.5 (`c = 0.3`).
- For a stored input off the sheet of the call's `c`, the gradient of `Hyperboloid.busemann` and the hyperboloid Busemann layers in the ambient input and in `c` differs from 1.7's by a multiple of the sheet constraint's gradient. Inputs built with the same `c` are unaffected.
- `HyperboloidFHNNConv2D` applies an elementwise activation inside the native convolution, without building the patch tensor. The activation must act elementwise; the constructor raises `ValueError` for common functions that do not, but cannot detect every one.
- `HyperboloidEmbedding` called with a traced `c` scales its table by `sqrt(c_table / c)`, so a learnable curvature receives a gradient through the lookup.
- The Riemannian optimizers update a half-precision `HyperboloidEmbedding` table in float32.
- `Stereographic.addition` uses less temporary memory in the backward pass on JAX 0.12.
- `uv.lock` moves to JAX 0.12.1, Flax 0.12.12, Optax 0.2.9, NumPy 2.5.5 and SciPy 1.18.1.

### Fixed
- `poincare_weighted_midpoint` stays accurate in float32 down to a total weight of `1e-30`. Only a total weight of exactly zero returns the origin.
- `wrapped_normal_poincare` and `wrapped_normal_hyperboloid` sample correctly from a batch of `cov=` matrices.
- `focus_transform`, `riemannian_adam` and the code revival of `PoincareVQEmbedding` give the same float32 values with and without `jax_enable_x64`.
- `HyperboloidGyroRMSNorm` returns a NaN row, and NaN scale and bias gradients, for a non-finite time coordinate instead of a finite row.
- The two-point operations of `Hyperboloid` return NaN for an infinite time coordinate. In 1.7, `gyro_difference` returned a finite value for `+inf`, and `dist` and `logmap` did for `-inf`.
- `HyperboloidHRCBatchNorm` no longer triggers JAX's dtype warning for float64 input on float32 running statistics.
- The Busemann layers and `PVLinear` draw a float32 kernel under `jax_enable_x64` when their sizes are NumPy integers; 1.7 drew a float64 kernel.
- An exactly-zero kernel row of `PoincareBusemannLinear` and `PoincareBusemannMLR` (both input spaces), and of `HyperboloidBusemannLinear` and `HyperboloidBusemannMLR` with `input_space="tangent"`, scores `-alpha·log(cosh a)/√c + b` (`a` the input's scaled radius), as the hyperboloid layers with point input already did. 1.7 used `log(sinh²(a/2))/√c` for the Busemann function there (on tangent input only below `a = 2`, with a jump at that radius), so the score was `+inf` at the origin. Every other row gives the same bits on CPU; the float32 gradient of a direct `Poincare.busemann` call in the direction `v` can move by 1 to 2 ulp under `jit(vmap)`.

### Known limitations

- On CPU (jaxlib 0.12.1), a training step that differentiates through a convolution (every native-convolution layer here, and a plain `flax.nnx.Conv`) runs about 10× slower per step at batch 32 and about 25× slower at batch 256 inside `jax.lax.scan` or a `lax.cond` branch than jitted alone: XLA:CPU rewrites backward convolutions into its fast form only outside nested computations. GPUs and the forward pass are not affected. On CPU, unroll the scan fully (`unroll=` equal to its length) or call the jitted step outside the scan. In 1.7 this applied to the convolution layers without patch extraction; `HyperboloidFHNNConv2D` with an activation is newly affected in 2.0.
- On a CPU with AVX2 and without AVX-512, jaxlib 0.12.1 aborts when it compiles a bfloat16 `pad`, which the eager gradient of `HyperboloidGyroBatchNorm`, `HyperboloidGyroRMSNorm`, `PVGyroBatchNorm` and `PVGyroRMSNorm` reaches. `XLA_FLAGS=--xla_cpu_max_isa=AVX` avoids it; CI sets the flag for the bfloat16 layer tests on such runners.

### Documentation
- The numerical-stability guide is split into six pages, starting at [Numerical stability](user-guide/numerical-stability/index.md).
- Every API page states how a layer differs from its reference implementation, checked against the reference code where a public copy exists.
- [Migration to 2.0](migration-2.0.md) is new.
- Docstrings, comments and the docs pages are rewritten to be shorter and self-contained: the package's docstrings shrink from 14,969 to 10,513 lines and the docs from 75,346 to 47,822 words, with every number and contract kept.
- The stability guide gives the logit-error factor of the Poincaré++ heads as `2‖z‖/√c` (it said `‖z‖/√c`) and the scaled offset of the FGG hyperplane as `−√c·b/‖w‖` (the sign was missing), and lists `PoincareGaneaMLR` among the heads whose float32 score cancels near a far hyperplane.
- [Initialization scales](user-guide/nn-layers.md#initialization-scales) states that a stack of Busemann linear layers with `tanh` or no activation and nothing normalizing between them contracts to the origin at init, and what prevents it.

## [1.7.0] - 2026-12-05

### Added
- `htc(..., *, return_space=False)` returns only the spatial part without computing the time coordinate (used by `HTCLinear(return_space=True)`).
- `poincare_weighted_midpoint(..., form="gemm")` computes midpoint moments from one GEMM with a floored spread normalizer as an opt-in alternative to the default `form="variance"`.

### Changed
- Native convolutions in `FGGConv2D`, `HypConv2DHyperboloid`, `HypConv2DHyperboloidILNN`, and `HypConv2DHyperboloidFHNN` (without activation or active dropout) replace explicit patch materialization; `HypConv2DHyperboloidILNN` no longer dispatches through manifold method overrides.
- `HypVQEmbeddingPoincare` blocks nearest-code search above `2^28` query-code pair elements, maps codes once, counts usage with a segment sum, and blends the codebook in one row-wise midpoint.
- One-pass `HyperboloidGyroRMSNorm`, `PoincareGyroRMSNorm`, and `ProperVelocityGyroRMSNorm` read each point's radius once and fix small-radius second derivatives and eager rounding drift.
- One-pass `HyperboloidGyroBatchNorm` and `ProperVelocityGyroBatchNorm` center each point once, read batch variance from the spatial coordinates, drop the trailing `proj`, and fix the origin variance Hessian.
- Hyperboloid `gyro_difference` and `addition` use a shared spatial helper reused directly by `ProperVelocity.gyro_difference`.
- HNN++ tangent scores (`HypLinearPoincarePP`, `HypConv2DPoincare`, `HypRegressionPoincarePP` with `input_space="tangent"`) read `‖v‖` and `‖v‖²` from one rescaled reduction with a small-argument `cosh` series.
- `HyperbolicFullAttention` defaults to `centroid_form="gemm"` (pass `centroid_form="variance"` to restore 1.6.0 outputs for far values).
- Causal `HyperbolicLinearAttention` accumulates its running scan sums in float32 when inputs are bfloat16 or float16.
- Removed private helpers `_ptransp_cartesian`, `_ptransp_frame`, `_gyro_difference_cartesian`, and `_gyro_difference_frame` from `hyperbolix.manifolds.hyperboloid`.

### Fixed
- `Poincare.expmap` and `Stereographic.expmap` remove long-inward-step saturation and the spherical `tan` pole at `π`, add smooth small-step second derivatives, and materialize both Gram-Schmidt passes with `optimization_barrier` so GPU fusions stay inside the ball.
- `Poincare.logmap` and `Stereographic.logmap` use cancellation-free forms with finite second derivatives at coincident points and accurate spherical targets near the antipode (`Stereographic.logmap` returns NaN at the exact antipode).
- Private helpers `poincare._expmap`/`_logmap` and `stereographic._expmap`/`_logmap` cast `c` to the points' dtype.
- `Hyperboloid.ptransp` and `ProperVelocity.ptransp` keep radial transport isometric and derive the time coordinate from tangency; `Hyperboloid.expmap` and `ProperVelocity.expmap` fix zero- and small-tangent second derivatives; `ProperVelocity` `expmap`, `ptransp`, and `gyro_difference` call the hyperboloid spatial helpers directly.
- `lorentz_midpoint(form="gemm")` floors its normalizer at the exact lower bound `T·Σw/t` for non-negative weights and returns NaN for infinite time coordinates.
- HNN++ tangent score uses a small-argument series for `sinh(T)/‖v‖` so its Hessian stays accurate near zero.
- CO-SNE `low_dim_probabilities` and `kl_divergence_loss` preserve the embedding's dtype when `c` is float64.
- `safe_sqrt` flushes subnormal inputs to zero across all backends, fixing NaN GPU float32 second derivatives in `Poincare.proj` and `PoincareGyroRMSNorm`.

### Known limitations
- `Stereographic.logmap` float32 mixed curvature derivative `∂²/∂c∂y` loses accuracy near the ball boundary.
- Second derivatives of the hyperboloid polar frame (`dist`, `logmap`, `gyro_difference`, and `ProperVelocity` through it) are inaccurate on degenerate pairs (same ray, coincident, or at the origin); `ProperVelocity.logmap` has NaN float32 second derivatives at tiny separations.

### Tests & Documentation
- Added `tests/test_polar_two_point_maps.py`, GPU-aware `on_gpu` test bounds, and `optimization_barrier` jaxpr guards; updated the numerical-stability guide and layer API pages.

## [1.6.0] - 2026-12-03

### Added
- `scale=` and `cov=` on `sample` and `log_prob` of `wrapped_normal_poincare` and `wrapped_normal_hyperboloid` (`sigma` deprecated with `None` default).
- `pad_mode=` (`"edge"` default, `"origin"` opt-in) on `HypConv2DHyperboloid` and `HypConv2DHyperboloidFHNN`.
- `LorentzMLA(score_dtype=None)` to form attention scores in a wider dtype (such as float32 under bfloat16 training).
- `LorentzMoE.routed_curvatures(dtype=None)` and `LearnableCurvature.eval_from_raw(raw)`.

### Changed
- `ManifoldParam` curvature accepts only a float, scalar array, float sequence, or `LearnableCurvature` (other callables raise `TypeError`); a `LearnableCurvature` tag must be updated by the same optimizer (`ValueError` otherwise).
- `riemannian_adam` stores `ManifoldParam` second moments as `(..., 1)` instead of `(..., D)` (restore 1.5 checkpoints by re-initializing optimizer state or slicing `m2[..., :1]`).
- `Poincare.proj` and `Klein.proj` use a relative ball margin (`√c‖x‖ ≤ 1 − eps^0.75`) and `c`-independent divisor floors so the float32/float64 ceiling does not depend on `c`.
- `uniform_poincare.volume` evaluates `exp(log_volume)` to avoid float32 underflow at higher dimensions.
- `HypLinearHyperboloidFHCNN` and `HypLinearHyperboloidFHNN` compute manifold-space inputs in the manifold's dtype.
- Added `ValueError` validation for invalid arguments in `uniform_poincare`, CO-SNE, `compute_hyperbolic_delta`/`get_delta`, `v_max`, `extract_patches`, and mismatched leaf counts in Riemannian optimizers.
- HRC norms, `HyperPPFeatureScaling`, and hyperboloid BatchNorm pass `promote_dtype=` to wrapped Flax norms.

### Deprecated
- `sigma` on `wrapped_normal_poincare` and `wrapped_normal_hyperboloid` `sample`/`log_prob` (replaced by `scale=` and `cov=`, removed in 2.0).

### Fixed
- Riemannian optimizers read `LearnableCurvature` from the updated parameter tree under `nnx.jit`, transport points and first moments when `c` changes, handle `None` update leaves and partial `optax.masked`/`multi_transform` masks, and preserve float32 Euclidean parameter dtypes under `jax_enable_x64`.
- Wrapped normals avoid `sinh` log-determinant overflow and return exact `n = 1` and `c = 0` derivatives; `uniform_poincare` fixes `n = 1` sampling and large-`n`/large-radius log-volume quadrature; both respect manifold dtype.
- CO-SNE shifts conditional-probability squared distances to preserve target perplexity far from the origin and casts scalar arguments to the data dtype; `frechet_mean` iterates `ProductManifold` factor by factor; `ProductManifold.combine` returns the product's dtype.
- Smooth series forms for `expmap_0`, `logmap_0`, and `scalar_mul` across Poincaré, Klein, proper-velocity, hyperboloid, and κ-stereographic models fix origin second derivatives and `c = 0` limits; `scalar_mul` handles large `r` with tiny `x`; `math_utils.tanh` preserves bfloat16; `Hyperboloid` `dist` and `logmap_0` propagate NaNs.
- Closed-form Möbius denominator for `c > 0`, sanitized `proj`/`addition` clamps, smooth `HalfSpace` `expmap`, and small-operand `c ≤ 0` Möbius denominator fix second derivatives at tiny inputs; `Hyperboloid.hcat` builds its time coordinate from the concatenated spatial coordinates.
- Log-space rescaling prevents float32 overflow in HNN++ tangent scores and lifts; `HypRegressionPoincare` scores via two GEMMs without materializing `(B, P, D)` additions; `poincare_weighted_midpoint` lifts through the Lorentz centroid without a Klein ceiling; `PoincareBatchNorm2D` uses `safe_sqrt` for zero variance; `HypVQMLRPoincare` scores tangent inputs in closed form and accepts `Rngs` without a `default` stream; `busemann_fc_poincare_output` supports arbitrary leading batch shapes.
- Fixed dtype promotion across Poincaré, PV, FGG, HRC, attention, and MoE layers; stored EMA/running statistics (`PoincareBatchNorm2D`, gyro batch norms, `HypVQEmbeddingPoincare`, `FGGMeanOnlyBatchNorm`, `LorentzMoEGate`) in at least float32 so bfloat16 updates do not stall; ran bfloat16 VQ EMA updates on a float32 manifold copy.
- `LorentzConv2D` treats an integer `kernel_size` or `stride` as a 2-D `(k, k)` pair; `FGGMeanOnlyBatchNorm` wraps its running-mean update in `stop_gradient`; `HypLinearHyperboloidFHCNN(normalize=True)` computes the exact on-sheet time coordinate `hypot(scale, 1/√c)`.

### Removed
- Private helper `proper_velocity._safe_norm` and incidental `poincare.cap_at` attribute.

### Tests, Tooling & Documentation
- Added bfloat16, init-identity, and second-derivative test suites; switched pre-commit import sorting to Ruff rule `I`; updated the numerical-stability, optimizer, distribution, and manifolds guides.

## [1.5.2] - 2026-11-27

A seed now gives the same float32 weights with and without `jax_enable_x64`. Values change only with x64 on and float32 or lower-precision parameters, by one float32 rounding step; without x64 all values are bit-identical to 1.5.1, except `uniform_poincare.sample` in bfloat16 or float16.

### Fixed
- **Values change with x64 on, by one float32 rounding step.** Init scales computed by JAX ops on Python numbers (`jnp.sqrt(5.0 / in_features)`) ran in float64 under x64 and rounded differently at 11 to 30 % of layer sizes; they are now computed in float32 (float64 for a float64 `param_dtype`). Affected: `FGGLinear` and `FGGConv2D` (every random `reset_params`, and the weight-norm `kernel_scale`), `FGGLorentzMLR(reset_params="mlr")`, the three regression heads, `HypConv2DHyperboloid(reset_params="fan_in")`, `HypLinearPoincare`, `HypLinearPoincarePP` and `HypConv2DPoincare(id_init=False)`.
- The digamma scale of `Hyperboloid.log_radius_concat` (so of `HypConv2DHyperboloidILNN`) is computed in float32 (float64 for a float64 manifold) and rounded to the manifold's dtype.
- The origin fallback of `HypLinearHyperboloidFHNN` and the `n >= 3` radius sampler of `uniform_poincare.sample` cast a Python-float `c` to the working dtype before the square root; they differed at `c = 0.9`, `1.8`, `2.7`, among others.
- `uniform_poincare.sample` with `dtype=jnp.bfloat16` or `float16` and `n >= 3` takes `sqrt(c)` in that dtype, as the `n = 2` sampler already did. This is the one value change without x64.
- The FGG init test under x64 compares against a fresh process without x64 on the installed JAX; its constants printed under jax 0.9.1 failed under jax 0.12, whose float32 normal sampler moves some draws by 1 to 2 ulps.

### Documentation
- Corrections to the [numerical-stability guide](user-guide/numerical-stability/index.md) and to docstrings. No behaviour changes.
    - The hyperboloid's float32 `dist` errors (5e-4 at `a = 12`, 6e-2 at 16.6) hold for two points in different directions, both at radius `a` and at distance 1 from each other; two points in the same direction have about ten times less error at `a = 12`.
    - The float32 error of an attention score is typically about `eps·cosh(a_q)·cosh(a_k)/(c·τ)` and at worst about 6 times that, for `HyperbolicFullAttention` and `LorentzMLA` alike. The guide said half of it and the `LorentzMLA` docstring twice.
    - The list of operations that still lose accuracy at large radius includes `LorentzMLA`'s scores, its default `"gemm"` centroid and the FGG product `x @ V`. `tangent_proj` and `egrad2rgrad` are no longer called cancellation-free.
    - The 1.4.0 bound on the float64 change of Poincaré `dist` and `logmap` (1.3e-13) holds within scaled radius 5; far pairs changed by up to 3.9e-10.

## [1.5.1] - 2026-11-16

Fixes from an audit of 1.5.0. Two defaults change: `HypConv2DHyperboloid`'s init, and the output curvature of layers that take `c_in` and `c_out`. A manifold's dtype now also decides for a float64 `c` and for NumPy input. Otherwise float32 results with a Python-float `c` and x64 off are unchanged on jax 0.9.1, except for rounding-level changes in `uniform_poincare.log_prob` and in the gradient of `lorentz_residual` in a learnable `c`. On jax 0.12 the input gradients of `sinh_lift_to_hyperboloid`, `HypLinearHyperboloidPLFC` and `HypRegressionPoincare` also change in the last bit (relative 3e-7 at most) for a `c` that float32 does not represent exactly.

### Changed
- **Values change:** `HypConv2DHyperboloid` defaults to `reset_params="fan_in"` (normal, `std = sqrt(1/hcat_out_ambient_dim)`, zero bias). The old `U(-0.02, 0.02)` shrank the spread of the spatial coordinates by a factor of 0.13 to 0.14 per layer, so a default-built stack froze without a NaN; `fan_in` keeps each layer between 0.98 and 1.09. `reset_params="uniform"` (alias `"default"`) restores the old init.
- **Values change:** `c_out` and `c_attn` default to `c_in` instead of 1.0 in `HTCLinear`, the four HRC layers, `FGGMeanOnlyBatchNorm` and the three attention layers. A call that passed only `c_in=0.1` used to put its output on the `c = 1` sheet without an error. Calls that pass every curvature, or none, are unchanged.
- **Values change with x64 on:** `FGGLinear` and `FGGConv2D` draw their initial weights in float32 (float64 for a float64 `param_dtype`), so a seed gives the same weights with and without x64 (`FGGConv2D` with `"kaiming"` or `"xavier"` to one float32 rounding step). `FGGLorentzMLR` was not affected. Without x64 the weights are bit-identical.
- The minimum Flax version is 0.12.5 (was 0.12.0): at the old floor `import hyperbolix` failed, and `nnx.view` reaches the layers only from 0.12.5.
- The three gyro RMS norms raise `ValueError` when the input's last axis does not match `num_features` (plus the time slot on the hyperboloid); without a bias a wrong width passed silently.
- **Values change at the 1e-6 level:** `HypConv2DPoincare` and `Poincare.beta_concat` take their beta-function scale as one Python float from `math.lgamma` (`beta_concat_scale`), the same with and without x64. In float32 the old scale lay up to 1.3e-6 relative from the true ratio; under x64 a float64 scale moves by up to 6e-7.
- Layers check the manifold's class and raise `TypeError` for another model's manifold: 13 of the 29 layers that take one checked only method names and computed with the wrong geometry. Subclasses stay accepted, and so does `Stereographic` in `HypLinearPoincare` and `HypRegressionPoincare`.
- `hope` and `hope_rotate_space` raise `ValueError` on an odd spatial dimension.
- `sample` of both wrapped normals names the problem when given a stack of covariances; `log_prob` takes one covariance per mean, as before.
- `ProductManifold` raises `ValueError` when a factor was built with another dtype than the product; a float64 factor in a product with the default `dtype=jnp.float32` returned float64 under x64. Build the factors with the product's dtype, or pass theirs to `ProductManifold`; `ProductManifold.from_signature` already matched them.

### Fixed
- A float64 `c` promoted float32 outputs to float64 under x64 in most hyperboloid layers and functional ops, `HypConv2DPoincare`, `HypRegressionPoincare`, the Busemann layers, `HyperPPFeatureScaling`, three isometry maps, both wrapped-normal `log_prob`s, `HoroPCA` (whose `fit` raised `TypeError`) and `CoSNE`; a float64 input did the same in the Busemann heads. All now cast at the function boundary, which also rounds `c` to a bfloat16/float16 input's dtype.
- `HRCBatchNorm(param_dtype=jnp.float64)` creates its running statistics in float64; Flax's `nnx.BatchNorm` kept them in float32 (3e-8 relative). Float64 checkpoints saved before restore their float32 statistics.
- A float64 weight `w_y` promoted `lorentz_residual`'s float32 output under x64; array weights are cast to the input's dtype.
- NumPy points are cast to the manifold's dtype: they gave float64 output from a float32 manifold under x64, and `Hyperboloid.egrad2rgrad`, `HalfSpace.proj` and `ProductManifold.egrad2rgrad` raised `AttributeError` on them.
- Wrapped-normal `log_prob` broadcasts one point against a batch of means; the Poincaré version returned wrong numbers without an error when the batch size equalled the dimension and raised otherwise, and the hyperboloid version raised for every batch size.
- Float32 `uniform_poincare.log_prob` was `-inf` inside the ball once the volume overflowed (`n = 11`, `R = 10`: now −93.80); the log-volume is computed in log space.
- **Values change for `score_dtype` users:** `HyperbolicFullAttention(score_dtype=jnp.float64)` casts only the spatial parts and rebuilds both time coordinates in float64. At `a = 8` (`c = 1`, `τ = 1`) the largest attention-weight error against a float64 layer drops from 0.14 to 3.4e-5 (float32 default: 0.21). See [the attention score floor](user-guide/numerical-stability/limits-by-layer.md#attention).
- `LorentzMoE` closed over inside `jax.jit`, `jax.vmap` or `jax.lax.scan` no longer raises flax's trace-level error.
- `HypConv2DPoincare` can be built inside `jax.jit` or `nnx.jit`; its constructor called `float()` on a traced ratio.
- `HypVQEmbeddingPoincare` projects its codebook at the call-time `c` in the forward and `ema_update`, not only at init at `c = 1`; with `init_scale=0.3` and `c = 2.5`, 52 of 64 codes lay off the ball.
- `HyperbolicRoPE` checks `dim`: an odd `dim` raises `ValueError` at construction and a mismatched input at call time. `max_seq_len` is documented as having no effect.
- `LorentzEmbedding`'s docstring said every out-of-range id gives NaN rows; ids from −V to −1 wrap around like Python indices.

### Removed
- The unused private helper `hyperboloid._ptransp_to_0`.

### Tests
- The suite passes on an A100 at JAX's default matmul precision: 18 float32 tests of `LorentzMLA` and `LorentzMoE` that compared TF32 weight GEMMs at 2e-5 or tighter pin full float32 products, and one batch-shape comparison gets a GPU tolerance of 5e-5 (was 1e-6). No library code changed.

### Packaging
- The wheel and sdist ship `py.typed` and the `LICENSE` file (PEP 639 `license = "MIT"`); the metadata lists Python 3.13.
- `chex` is no longer a dependency; nothing imported it.
- The README installs with `pip install hyperbolix`, and its logo and links are absolute URLs, so they also work on PyPI.
- `RAdamState` and `RSGDState` are exported from `hyperbolix.optim`.

### Documentation
- Numerical-stability guide: the hyperboloid's float32 limit is an error law, `dist` error growing as `eps·sinh(a)` (median 5e-4 at `a = 12` and 6e-2 at 16.6 for pairs at distance 1), and new sentences cover effects below or outside training radii.
- Numerical-stability guide, TF32: on an A100 at the JAX default, small float32 products run in full precision and larger ones in TF32, so a sample alone can differ from the same sample in a batch (3.3e-3 for `LorentzMLA`, against at most 7.6e-6 under `"highest"`).
- Numerical-stability guide: corrections from re-measuring it, among them the old slot-2 `acosh` form of `Poincare.dist_0`, which flattened float32 radii below 7.7e-4/√c onto the constant 1.5e-3/√c, and gyro `addition`, no longer listed as cancellation-free.
- Numerical-stability guide: new limits outside the documented working ranges (the far-point gradient of hyperboloid `dist` on CPU within about 2 of the float32 coordinate limit, half-space and Möbius derivative edge cases).
- Numerical-stability guide: GPU numbers re-measured on an A100; a 4096 × 4096 matmul runs at 15 TFLOP/s in float64, 17 in full float32 and 90 to 100 at the TF32 default.
- `lorentz_midpoint`'s docstring says the weights of a row should sum to about 1: below `sqrt(eps)` ≈ 3e-4 the floor can bind and move the midpoint toward the origin.
- Docstring examples run as written, the init table gains rows for `HypConv2DHyperboloid` and `HypRegressionHyperboloid`, and the API reference documents `Curvature`, `ScalarCurvature`, `AUTO` and `Auto`.

## [1.5.0] - 2026-10-30

Train/eval modes reach every batch-norm and dropout layer through `model.eval()`, `model.train()` and `nnx.view`. The FGG layers compute their Minkowski product in full float32 on Ampere/Hopper GPUs, and several base-point Jacobians near the origin are fixed. Two HELM options that could give NaN are removed (breaking).

### Added
- `LorentzMLA(score_precision=...)` sets the precision of the two attention-score einsums, default `MATMUL_PRECISION` (`HIGHEST`, outputs unchanged). At the radii of the trained HELM-MiCE 120M model, `DEFAULT` took 0.74× the time and gave a worst-token error of 0.035 against 0.017 nats. The centroid GEMM stays pinned (lowering it cost 0.26 nats). It is the one geometry dot a user can lower.
- `FGGMeanOnlyBatchNorm(use_running_average=...)` is a constructor attribute, as in `nnx.BatchNorm`, so `model.eval()`, `model.train()` and `nnx.view` reach the layer; the call argument defaults to `None`, which uses it, and the constructor default stays `False`.
- `FGGMeanOnlyBatchNorm(..., update_running_mean=False)` at call time centers with the batch mean without writing the running mean, for a call inside a transform that does not carry the module as state.
- `set_view` on `PoincareBatchNorm2D`, `HyperboloidGyroBatchNorm`, `ProperVelocityGyroBatchNorm`, `FGGMeanOnlyBatchNorm` and `HypVQMLRPoincare`, so `nnx.view(model, use_running_average=True)` (or `deterministic=True`) reaches them.
- `HRCDropout`, `HypLinearHyperboloidFHNN` and `HypConv2DHyperboloidFHNN` follow `model.eval()`/`model.train()`/`nnx.view`: the call-time `deterministic` defaults to `None`, and a constructor `deterministic` sets the start value (`HRCDropout` drops, the FHNN layers do not). Before, `model.eval()` left `HRCDropout` dropping.
- `FGGLinear(init_kernel_scale=...)` and `FGGConv2D(init_kernel_scale=...)` set each output column's norm at init under `use_weight_norm=True`. The default `None` keeps the reference init, a column norm of `softplus(sqrt(1/(in+out)))`, about 0.7.
- `hyperbolix.__version__`, read from the installed package metadata.

### Changed
- **Behavior change on Ampere/Hopper GPUs:** `FGGLinear` and `FGGConv2D` compute `x @ V` in full float32 (`MATMUL_PRECISION`) instead of TF32; a single `FGGLinear`'s float32 output there changes by 2.6e-4 relative. In a float64 replay of a Procgen PPO agent with 16 FGG layers (`c = 0.1`), TF32 changed the greedy action 120 times and, in runs without a cap on the feature radius, put actor logits up to 0.14 off; under `"highest"` no action changed. See [TF32 on Ampere and Hopper GPUs](user-guide/numerical-stability/precision-on-gpus.md#tf32-in-float32-matrix-products).
- On one H100 in float32, forward plus backward of `FGGLinear` and `FGGConv2D` takes 1.05 to 1.16 times as long as before, and 1.09 times for an IMPALA-ResNet of FGG layers at batch 1,024. CPU and float64 results are unchanged, and so is a run that already sets `jax_default_matmul_precision="highest"`.
- `HTCLinear`, the FHCNN/FHNN linears, `HypLinearPoincare` and `LorentzConv2D` still follow the JAX default matmul precision.

### Removed
- **Breaking:** `LorentzResidual(weight_parameterization="identity")`, `LorentzResidual.project_w_y()` and `project_residual_weights(model)`. The identity mode, from HELM's released code, gives NaN once `w_y < 0`; a learnable `w_y` is always softplus-constrained, and passing `weight_parameterization` raises `TypeError`.
- **Breaking:** `LorentzMoEGate.update_bias(rule=...)` and `LorentzMoE.update_bias(rule=...)`. Only DeepSeek-V3's sign rule, the one the HELM paper cites, remains.

### Fixed
- `HypLinearHyperboloidPLFC`, `HypConv2DHyperboloidILNN`, `HypLinearHyperboloidBusemann` and `HypLinearPoincareBusemann` can be built inside `jax.jit` or `nnx.jit`. The `v_max` check compares with `asinh(sqrt(finfo(float32).max)) ≈ 45.05` in plain Python and rejects a NaN `v_max`.
- Float32 `wrapped_normal_hyperboloid.log_prob` lost accuracy for a mean far from the origin, without a NaN; it now reads `log_μ(z)` off `log_0((⊖μ) ⊕ z)`. Gradient error in the mean against float64 (median over 16 directions; `z` at scaled radius 1, `n = 10`, `c = 0.1`, scalar σ): 1.7e-4 → 1.1e-6 at scaled mean radius 12, 1.8e3 → 2.0e-6 at 20.
- **Values change** in `wrapped_normal_hyperboloid.log_prob`: by rounding in float64 (≤ 2.9e-15 relative at scaled mean radius ≤ 3) and by the accuracy gained in float32. Its raw ambient `jax.grad`, with a point's time and spatial slots as independent inputs, changes along the sheet's normal only; chart and Riemannian gradients are unchanged.
- `jax.hessian` of the wrapped-normal `log_prob` at `z = μ` is `−(1/σ² + (n−1)c/3)·I`; it was `−I/σ²` (hyperboloid at any mean, Poincaré with the mean at the origin).
- Hyperboloid `logmap`'s float32 Jacobian in a base point near the origin, for a mapped point further than `√c·d ≈ 0.96` away, had a relative error of about 1 to 5 times `eps/(√c‖x_s‖)`, with correct values; a base point with `√c‖x_s‖ ≤ 0.1` now takes the displacement form, within 1e-6 down to `‖x_s‖ = 1e-15`. **Values change** by a few ulp there.
- For a nonzero base point below `MIN_NORM = 1e-15`, hyperboloid `logmap`'s value for a far pair was off by half and is now right; the Jacobian in such a base point stays unreliable. See [Origin derivatives](user-guide/numerical-stability/derivatives-and-curvature.md#hyperboloid-and-proper-velocity).
- Hyperboloid and proper-velocity `expmap` lost their base-point Jacobian near the origin, and `tangent_norm`/`tangent_inner` their base-point gradient (an absolute error of about `eps/(√c‖x_s‖)`); a base point with `√c‖x_s‖ ≤ 0.1` now uses the Cartesian transport, within about 1e-6, which also fixes `wrapped_normal_hyperboloid.sample`'s Jacobian in the mean. **Values change** by rounding there; just below `MIN_NORM` the three functions were off by up to 30 % and are now right.
- Every manifold method casts `c` to the manifold's dtype (`ManifoldBase._cast_c`), so a float64 0-d `c` no longer promotes a float32 manifold's output under x64. Values are unchanged for a Python-float `c`.

### Documentation
- The HELM layers are described as the HELM paper's form, with their docstrings listing the differences from HELM's released code. `LorentzResidual` matches LResNet in the forward pass for `w_y >= 0`; its input gradients differ along the hyperboloid normal only.
- The float32 limit of the hyperplane MLR heads is corrected in the [numerical stability guide](user-guide/numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers): near a hyperplane the logit is off by about `eps·e^(a+|ρ|)/4`, 1e-3 at `a + |ρ| ≈ 10.4`, 1e-2 at 12.7 and 0.1 at 15.0. The earlier rule (0.1 % at `a + ρ ≈ 15`) was the median gradient error exactly on the hyperplane.
- Off the hyperplane the relative error of an MLR head's gradient is about `|tanh δ|·eps·e^(a+|ρ|)/4`, with `δ` the scaled distance to the hyperplane. A float64 head removes the offset's share only if the time coordinate is also rebuilt in float64 from the spatial part.

## [1.4.0] - 2026-10-01

Two new models, Klein and HalfSpace. Far-pair Poincaré and Stereographic operations are cancellation-free, and the Poincaré and Busemann layers score tangent input in closed form. `LearnableCurvature`'s clamp keeps the gradient that points back inside, and non-finite input stays non-finite. The HELM decoder layers (`LorentzMLA`, `LorentzMoE`, `LorentzEmbedding`) are new.

### Added
- **Klein manifold** (`hyperbolix.manifolds.Klein`), the Beltrami–Klein model (Mao et al. 2024; Zhang et al. 2026), with `gyro_difference`, `lorentz_factor` and `einstein_midpoint`. Its `dist` is cancellation-free (median float32 relative error 1.19e-05 at `a = 4`, against 4.33e-02 for Eq. 4 of Zhang et al.), and the chart holds half the Poincaré radius (`a = 6.32` float32 / `13.86` float64 at `c = 1`). `Klein.expmap` keeps the factor `c` the reference `_klein_expmap` omits. See [Klein](user-guide/numerical-stability/limits-by-manifold.md#klein).
- **HalfSpace manifold** (`hyperbolix.manifolds.HalfSpace`), the upper half-space model with HTorch's convention (height `x_n > 0` last, origin `e_n/√c`). Its pairwise operations are cancellation-free and return `inf`/NaN past `√c·d ≈ 88.7` in float32 (`709.8` in float64); unlike HTorch's, its `ptransp` is an isometry. See [Half-Space](user-guide/numerical-stability/limits-by-manifold.md#half-space).
- Isometry maps between Klein and Poincaré, Hyperboloid and PV, and between HalfSpace and Poincaré (the Cayley transform), Hyperboloid, Klein and PV. None projects its output; call `Klein.proj` after mapping far points in. See [The Chart Ceiling and Floor](user-guide/numerical-stability/limits-by-manifold.md#klein).
- `HoroPCA` and `CoSNE` accept `ProperVelocity`, `Klein` and `HalfSpace` input, mapped by isometry and returned in the input's model.
- **HELM layers** (He et al. 2025, arXiv:2505.24722).
    - `LorentzMLA`, multi-head latent attention: keys and values from one low-rank latent point per token, HOPE on a decoupled slice, and the negative squared Lorentzian distance over `tau = exp(log_tau)` as the score; causal, segment and padding masks; only `q_lora_rank = 0`; default `centroid_form="gemm"`. See [the attention score floor](user-guide/numerical-stability/limits-by-layer.md#attention).
    - `LorentzEmbedding` and `lorentz_embedding_init`: a `ManifoldParam` table on `Hyperboloid` (default, trained with `riemannian_adam`) or a Euclidean table of spatial coordinates (`"spatial"`); `c_out` maps the looked-up points onto another sheet.
    - `LorentzMoE`, `LorentzMoEGate`, `LorentzSwiGLU`, `moe_sequence_balance_loss`, `MoERoutingStats` and `RoutingBias`: the paper's mixture of curvature experts, with top-k routing, one `LearnableCurvature` per expert starting at `linspace(0.1, 2.0, E)`, and DeepSeek-V3's auxiliary-loss-free bias. `expert_curvatures=[1.0] * E, learnable_curvature=False` matches the released 120M checkpoint. Experts run densely (`E / top_k` times a sparse dispatch's work).
- Opt-in building blocks for HELM-style blocks, defaults unchanged: `hope_rotate_space`, `HTCLinear(return_space=True)`, `HRCRMSNorm(space_only=True)`, broadcastable `positions` in `hope`/`HyperbolicRoPE`, per-token weights, `LorentzResidual(weight_parameterization="identity", scale_parameterization="exp")` and a call-time `weight=` in `lorentz_residual`/`LorentzResidual`, and the single-GEMM centroid `lorentz_midpoint(form="gemm")`/`HyperbolicFullAttention(centroid_form="gemm")`.
- `project_residual_weights(model)` and `LorentzResidual.project_w_y()` set every identity-mode `w_y` to `max(w_y, 0)` after an optimizer step.
- `hyperbolix.utils.math_utils.asinh`, `jnp.arcsinh` with an overflow-safe derivative, exported from `hyperbolix.utils`.
- `hyperbolix.utils.AUTO`/`Auto`, the default of `c_min`/`c_max` in `LearnableCurvature` and `LorentzMoE`, replacing the private `_AUTO`/`_Auto`.

### Changed
- **Breaking:** `LearnableCurvature`'s clamp passes, on or outside a bound, only a gradient that moves `c` back inside. The old clamp pinned `c` at a bound once a step crossed it, which in float32 froze `LearnableCurvature(init_c=0.1)` under `log` from step 0. `jax.jvp`/`jax.jacfwd` through a clamped instance raise `TypeError`. See [Choosing a parameterization](user-guide/manifolds.md#choosing-a-parameterization).
- **Breaking:** the default `softplus`/`log` bounds of `LearnableCurvature` are `[init_c / 10, init_c * 10]`, unchanged at `init_c=1.0`; `identity` keeps `[-10, 10]`.
- **Behavior change:** `ProperVelocityGyroBatchNorm`'s batch mean is the Lorentz centroid of the hyperboloid lift instead of the log-Euclidean mean; the output's Fréchet mean missed the bias point by 0.73 for a batch centered at radius 2 (float64, `c = 1`), against 8.2e-3 now.
- **Behavior change:** non-finite input stays non-finite. `ProperVelocity.proj` is the identity (it applied `jnp.nan_to_num`), and `HypLinearPV`/`HypConv2DPV`, `sinh_lift_to_hyperboloid` and `HypLinearPoincareBusemann` pass a non-finite score through instead of clipping it, which gave a finite loss with all-NaN kernel gradients. See [Input Overflow](user-guide/numerical-stability/limits-by-layer.md#inputs-past-the-float32-coordinate-limit).
- **Behavior change:** float32 `uniform_poincare.sample` with `n = 2` returns `inf` radii past `√c·R ≈ 89.42`.
- **Behavior change:** `frechet_mean` divides the Karcher step by `mean_i(a_i·coth a_i)`, `a_i = √c·d(x_i, μ)`, and `step_size` is a multiplier on that step. Over 60 Hyperboloid/PV cells (float64) the fixed step left 24 unconverged after 100 iterations, the new step none. The iterates change whenever a point is away from the current mean.
- **Behavior change:** the Poincaré HNN++ layers with `input_space="tangent"`, `HypConv2DPoincare`, and the Poincaré and Hyperboloid Busemann layers with `input_space="tangent"` score tangent input in closed form instead of lifting it with `expmap_0`. At `t = √c‖v‖ = 8` the float32 regression-score error drops from 2.04e-1 to 1.47e-6. See [Tangent Inputs](user-guide/numerical-stability/limits-by-layer.md#tangent-inputs-and-large-scores-on-the-poincare-ball).
- The Hyperboloid Busemann layers now require the manifold's `_busemann_tangent`. At small `t` their float32 kernel gradient on tangent input grows like `1/t`, as on the Poincaré side.
- **Behavior change:** the FHCNN/FHNN scale and the Busemann layers' `alpha` use plain `exp`, so a runaway scale overflows to `inf` (float32 past `ln(FLT_MAX) ≈ 88.72`) and the loss goes NaN instead of saturating with a zero gradient. `capped_exp` stays exported.
- **Behavior change:** `lorentz_residual` normalizes by `sqrt(-c<ave, ave>_L)` without `abs()` or the `eps` floor. Outputs are bit-identical for `w_y >= 0`; a negative weight that makes the combination spacelike gives NaN instead of the finite point of the HELM/LResNet reference. A past-directed combination (`w_y < -1`) still comes back as a finite upper-sheet point.
- **Breaking:** `HyperbolicFullAttention` stores its temperature as `log_tau` (`τ = exp(log_tau)`), starting at `τ = √out_features` (`init_tau`); scores are `(2/c + 2⟨Q,K⟩_L)/τ`. `scale` and `attn_bias` are gone, so old checkpoints do not load; `init_tau=1.0` gives the old attention at init.
- **Behavior change:** `HyperbolicLinearAttention` floors its denominator at the smallest normal number instead of adding `eps`. A query with spatial part ≤ 0 on a head got ≈ 0 from it (at head dim 4, 2 of 4 random seeds, errors 0.74 to 0.81) and now gets its attention average.
- **Behavior change:** the attention layers keep bfloat16/float16 in and out and run their softmax in at least float32 (mask fill `-1e18`). Float32 and float64 results are bit-identical.
- Poincaré `dist` slot 2 (`VERSION_METRIC_TENSOR`) runs slot 0's function; the two are bitwise equal in value and gradient. See [Slot 2](user-guide/numerical-stability/limits-by-manifold.md#poincare-ball).
- On CPU most rewritten Poincaré operations got faster (slot 0 `dist` forward+backward 0.292–0.335× the old time); the slowest is `ptransp`, 1.112–1.117× forward.

### Removed
- `LearnableCurvature(straight_through_clamp=...)`; passing it raises `TypeError`. The private `Poincare._dist_metric_tensor` is removed too.
- `HyperbolicFullAttention.attn_bias` and `HyperbolicLinearAttention.temperature`, two parameters without effect (the bias cancels in the softmax, the temperature in the kernel ratio). Outputs at init are unchanged.

### Fixed
- Poincaré `dist` and `logmap` use `asinh(√c‖x − y‖/√(B_x·B_y))` instead of `atanh(√c‖(-x) ⊕ y‖)`: two points at scaled radius 7.2 on opposite sides (true distance 14.4, `c = 1`) gave a float32 `dist` of 14.332947 with a zero gradient, now 14.400112. `ptransp` and `apollonian_dist` no longer cancel near the boundary. **Values change** for most pairs, by at most 1.3e-13 relative in float64 (5e-5 in float32) within scaled radius 5 and up to 3.9e-10 in float64 for far pairs. Slot 1 (`VERSION_MOBIUS`) is unchanged and still saturates. See [Far pairs](user-guide/numerical-stability/limits-by-manifold.md#poincare-ball).
- `Stereographic` `dist`, `logmap` and `geodesic` use the same `asinh` identity at `c > 0`; at the same far pair float32 `dist` goes from 12.656 to 14.39999. **Values change** for every pair at `c > 0`; at `c ≤ 0`, `logmap` and `geodesic` are bit-identical and `dist` moves by ≤ 3.1e-7 relative (float32).
- Poincaré divisors `1 − c‖x‖²` are floored at half their value at the `proj` cap, which no measured capped point reaches at `c ∈ {0.1, 0.3, 1, 2.5}` (very small `c` can); the float32 `tangent_norm` gradient error at capped points drops from 1.0 to 3.7e-2. Klein's `g_x` and the isometry maps use the same floor. Float32 `expmap` and `⊕` gradients at capped points stay wrong, for other reasons. See [Divisor Floors](user-guide/numerical-stability/derivatives-and-curvature.md#poincare-ball-and-stereographic-model).
- `HypLinearPoincarePP` and `HypConv2DPoincare` collapsed rows to the origin with a zero gradient once an HNN++ score reached `√c·v ≈ 44` in float32, and `HypLinearPoincareBusemann` once `O·sinh²(v_max)/c > FLT_MAX`; a shared power-of-two rescaling lands such rows at the ball's edge. See [Silent overflow](user-guide/numerical-stability/limits-by-layer.md#inputs-past-the-float32-coordinate-limit).
- JAX's `asinh`/`acosh` derivatives are exactly `0.0` in float32 for `|x| > 1.84e19`; every library call site uses `math_utils.asinh` (tangent `1/hypot(1, x)`) or the fixed `acosh` wrapper. The hyperboloid MLR had zero bias and input gradients at bias `r = 60`. Reported upstream as [jax-ml/jax#40634](https://github.com/jax-ml/jax/issues/40634).
- `wrapped_normal_hyperboloid.log_prob` transports to the origin without the cancelling Cartesian `ptransp` branch, and the FHNN layers read the output's spatial norm off the height directly.
- `HoroPCA` centers with `Hyperboloid.gyro_difference` instead of the Lorentz boost matrix: at scaled radius 8, float32 `transform` error 0.377 → 1.66e-4 nats. **Values change** whenever `center_data=True`.
- Float32 `uniform_poincare.sample` put samples up to 1.5441·R outside a ball at `√c·R = 1e-3`, and its `n ≥ 3` rejection loop could hang; both directions of the radius map use a half-angle form.
- `_inv_softplus` is exact above 20: `LearnableCurvature(init_c=20.5, parameterization="softplus")` in float64 came back 351887 ulp high.
- The four Busemann layers raise `TypeError` for the other model's manifold, which they accepted by method names.
- `hope` and `HyperbolicRoPE` rotate in at least float32 on bfloat16/float16 input; the worst rotation error of a bfloat16 input at `S = 1000` drops from 4.67 to 0.028.

### Documentation
- New sections in the numerical stability guide: [the MLR score at a large hyperplane offset](user-guide/numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers) (a half-angle rewrite costing 1.9–2.5× was not adopted), [input overflow](user-guide/numerical-stability/limits-by-layer.md#inputs-past-the-float32-coordinate-limit), the divisor floors and the tangent-input paths. The Poincaré chart ceiling is stated per curvature (12.65 / 27.73 at `c = 1`).
- Corrected docs and docstrings: the `gyro_difference`/`ptransp` chart rule (Cartesian whenever either endpoint's scaled spatial radius is at most 1e-1), an accuracy warning on `Hyperboloid.minkowski_inner`, and `_assert_v_max_safe` (`v_max ≲ 45.05`).
- The HELM citation is He et al. 2025, "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts" (arXiv:2505.24722); LResNet cites He, Yang & Ying (2025), KDD 2025.
- `riemannian_adam`'s docstring explains why it has no geoopt-style `stabilize` option.
- User guide and API pages checked against the code; the hybrid examples pass Euclidean features with `input_space="tangent"`.

## [1.3.0] - 2026-09-09

### Changed
- **Breaking:** `LearnableCurvature`'s default `parameterization` is `"log"` (was `"softplus"`); pass `parameterization="softplus"` to keep the old behaviour. The softplus form is geoopt's convention, not that of van Spengler et al. 2023, who used fixed curvatures.
- `is_in_manifold`/`is_in_tangent_space` on the hyperboloid bound `|x₀ − √(1/c + ‖x_s‖²)|` (or the `v₀` residual) by `atol`, instead of the Lorentz form, which grew like `2·x₀` times that.
- `lorentz_midpoint`'s normalizer costs one `(…, N, M, D)` broadcast difference.
- Cost of the hyperboloid cancellation fixes below (float32, batch 4096, measured before the origin-derivative repairs): every consumer of the gyro addition is about 2× faster on CPU and unchanged on an A100; the batched Busemann score's forward+backward takes 2.45× (K=256) to 4.43× (K=1000) on the A100, and `HyperbolicFullAttention`'s forward 1.62×. On CPU some sites got slower, among them `HyperbolicFullAttention`, the Busemann head, `lorentz_midpoint` and `LorentzResidual`.
- The batched Busemann head (`_busemann_score`) and the Busemann layers use `Hyperboloid.busemann`'s projected-coordinate formula.
- `Hyperboloid._addition` builds its time slot directly, bit-identical; on an A100 the forward+backward kernels of `HypLinearHyperboloidPLFC(65, 65, use_gyro_bias=True)` drop from 2052.2 µs/call to 356.4 µs/call.

### Fixed
- Origin derivatives follow the Cartesian chart: `Hyperboloid.gyro_difference` and `ptransp` use Cartesian formulas when either endpoint's scaled spatial radius is at most 1e-1, `logmap` at an exact origin endpoint, `busemann` has the origin gradient `-v` again, and `lorentz_midpoint` keeps an origin point's derivative. `ProperVelocity` inherits these through its hyperboloid lift.
- Signed Möbius operations have the literal curvature derivative at `c = 0` for nonzero operands; the `abs(c)` factorization gave a signed learnable curvature the wrong slope there.
- The Poincaré/κ-stereographic Möbius denominator `1 ± 2c⟨x,y⟩ + c²‖x‖²‖y‖²` (behind `dist`, `logmap`, `addition`, `gyr`) uses signed factorizations of the radial gap and sum, so it no longer cancels at the ball's ceiling.
- `expmap`, `ptransp`/`ptransp_0`, `tangent_proj`, `tangent_inner`, `egrad2rgrad`, gyro `addition` and `busemann` of `Hyperboloid` formed an O(1) result as the difference of two O(e^{2a}) Minkowski terms; they read the radius off the spatial part now. Float32 gyro-addition error at `a=10` (4-seed median): 6.557e-02 → 6.802e-04; `riemannian_adam` on a `ManifoldParam` stays finite through `a=16` (NaN by `a=9` before). `expmap`'s landing error at `a=14` is worse: 3.500e-02 against 2.410e-02.
- `lorentz_midpoint`'s normalizer is a time/velocity variance that avoids the cancelling Lorentz square and keeps an origin point's derivative. Weights must be non-negative; an all-zero weight row returns the origin.
- `ProperVelocity` `expmap`, `addition`, `gyro_difference` and `ptransp` go through the exact hyperboloid lift `X = (sqrt(1/c+‖x‖²), x)`, and `ProperVelocityGyroBatchNorm` centers with `gyro_difference`.
- HoroPCA's `horo_projection` inherited the Busemann cancellation: float32 error 3.660e+00 → 8.633e-03 at `a=12`.
- `ProperVelocity.tangent_inner`/`tangent_norm` inherited the same cancellation: `|⟨v,v⟩-1|` on a unit radial tangent 1.536e+03 → 5.192e-05 at `a=12`.
- `HyperboloidGyroBatchNorm` centers with `Hyperboloid.gyro_difference` instead of the cancelling general boost.
- `ProperVelocity.dist`/`logmap` of nearby points at large radius go through the hyperboloid lift's polar frame. Float32, `c=0.5`, a radial step of true length 0.1: old `dist` 1.056287e+01 at `a=12`, new relative error 4.62e-07; `dist(x,x)` and `logmap(x,x)` are exactly 0 with a finite gradient.
- `_logmap_direction` (behind hyperboloid `logmap`, `ptransp`, `gyro_difference` and PV `logmap`) normalized a vector that vanishes on collinear pairs, an O(1) gradient error there: float64 `∇‖log‖²` on collinear pairs 2.81 → 1.8e-10. Float64 values agree with the old ones to 5.8e-14 at `a ≤ 6`.

### Added
- `ProperVelocity.gyro_difference(x, y, c)`, the PV gyrovector difference `(⊖x) ⊕ y` through the hyperboloid lift, for centering.
- `HyperbolicFullAttention(score_dtype=...)` forms the Lorentzian score in a wider dtype and casts it back before the softmax; `None` (default) leaves the score path unchanged. Past `a ≈ 8` (`c=1`, `scale=1`) the float32 score error `eps·cosh(a_q)·cosh(a_k)/(c·scale)` exceeds what softmax resolves.
- `Hyperboloid.gyro_difference(x, y, c)`, `(⊖x) ⊕ y` without the boost's cancellation, for centering a batch on its mean.

## [1.2.1] - 2026-09-06

### Fixed
- The origin Jacobian of `Hyperboloid.expmap`/`expmap_0` was `√c·I` instead of `I` for every `c < 1` whenever `‖v‖ ≲ 1e-15/√c`, the zero tangent included, so a zero-initialised gyro-bias got its first gradient scaled by 0.32 at `c = 0.1`: the `sinh(t)/t` divisor carried a second `MIN_NORM` floor.
- In float64 on CUDA, the rescale divisor of `safe_norm`, `safe_hypot`, `safe_hypot_norm` and `safe_normalize` was not an exact power of two (one ulp low for 75 of 600 binades on an A100); it now masks the mantissa bits. Float32 and CPU values are bit-identical.

### Changed
- Float32 matmul precision is split by what a dot computes, with no hyperbolix setting: `MATMUL_PRECISION = HIGHEST` is pinned on geometry dots (manifold reductions, HoroPCA, the midpoint normalizers, conv patch extraction, attention scores and aggregation, and point-to-hyperplane einsums, including the PLFC, PP, PV and ILNN layers' weight GEMM). On an A100, `lorentz_midpoint`'s float32-vs-float64 error is 4.6e-5 … 2.6e-4 at the TF32 default against 2.6e-8 … 1.6e-7 under `HIGHEST`.
- The `HypRegressionHyperboloid` pin costs 2.6x (D=128) and 2.0x (D=32) of 1.1.2's forward alone at B=1e7 on an H100, and 1.05x in a training step at B=262144, D=128, once the GEMM pin and the norms are given back.
- The layer weight GEMMs (`HTCLinear` and the attention projections, `FGGLinear`/`FGGConv2D`, FHCNN/FHNN, `HypLinearPoincare`) follow `jax_default_matmul_precision`, TF32 on Ampere/Hopper. `jax.default_matmul_precision("highest")` runs the whole package in full float32 (+5.5 % on a jitted attention forward); on an A100, `FGGLinear` carries 2.6e-4 error at the TF32 default against 6.8e-8 under `HIGHEST`.
- The per-sample norms 1.2.0 made slower (it measured hyperboloid `expmap_0` at 1.28x and `HTCLinear` forward+backward at 1.12x) are a single reduction again: hyperboloid `proj`/`proj_batch`/`dist_0`, the gyrovector `proj`, `Poincare.expmap`, `spatial_to_hyperboloid` and the FHCNN and FGG forwards. Elsewhere the max-scaled norm stays, at ≤ ~1.05x in a training step.
- Past float32 coordinate 1.8e19 (geodesic radius ~45 at `c = 1`, ~139 at `c = 0.1`) these sites return `inf` or a non-finite FGG output; the Poincaré and κ-stereographic boundary clamps return the origin and `Poincare.expmap` the base point.
- `proj` and `dist_0` represent radius up to ~45 in float32 / ~356 in float64 at `c = 1` (was ~89 / ~710); `logmap_0` keeps 89.416 / 710.476 and pairwise `dist`/`logmap` 88.72 / 709.78.
- `safe_norm`, `safe_hypot_norm` and `safe_normalize` stay public for the unconverted sites and weight norms.
- **Values change:** the hyperboloid time slot is `sqrt(1/c + sum(x_s**2))`, one rounding fewer; other sites move by 0 to 2 ulp.
- The hyperboloid time slot has a `custom_jvp` with an `optimization_barrier` that restores 1.1.2's GPU fusion of the backward; without it `jax.grad` of `expmap_0` at B=1e7, D=128 ran 1.76x slower than 1.1.2 on an H100. Values are bit-identical.
- One float32 test row at radius 45 moved to float64, where the converted `dist_0` returns `inf` by policy.

### Removed
- **Breaking:** the `smooth_clamp` on every MLR head's `asinh` argument, with the `clamping_factor` and `smoothing_factor` parameters of `compute_mlr`, `compute_mlr_pp` and every layer that forwarded them. Its float32 bound (±16.6355, against ±36.7368 in float64) put float32 logits 1.8e-1 off float64 (`c = 1`, radius 5, D = 32) with exactly zero input gradients on clamped cells; they now agree to 4.6e-7. An overflowed point gives an `inf` logit and a NaN loss.
- Three float32 overflow tests of the removed guard are replaced by float64 tests of the algorithm and a test that `expmap_0` past the `sinh` cap gives `x0 = inf` without NaN.
- `Hyperboloid.dist`/`dist_0` slots 2 and 3 (`VERSION_LEGACY`, `VERSION_LEGACY_SMOOTHENED`); a `version_idx` outside `{0, 1}` raises `ValueError`. `hyperbolix==1.1.1` reproduces pre-fix numbers.

## [1.2.0] - 2026-09-04

### Fixed
- **Retraining changes results:** every zero-initialised hyperboloid gyro-bias (`HypLinearHyperboloidPLFC`, `HypConv2DHyperboloidILNN`, `HypLinearHyperboloidBusemann`) was frozen: `∂(x ⊕ b)/∂b` at `b = origin` was exactly zero in both dtypes, through a bitwise `at_origin` short-circuit in `dist_0`. Float32 gyro-bias gradient L2 at init (`c = 1`): 0.0 → 1.37 (PLFC). The Poincaré `HypLinearPoincareBusemann` gyro-bias was never affected.
- Hyperboloid `dist_0`/`logmap_0` read the radius off the spatial part, `arcsinh(√c·‖x_s‖)/√c`, instead of `acosh(√c·x₀)`, which flattened every float32 radius below 1.5441e-3 onto that value; the smoothened slot had a floor of `0.16632/√c` in both dtypes. Float32 `dist_0` median relative error at radius 1e-6 (`c = 1`): 1.5e3 → 2.5e-9. Gyro addition, `scalar_mul` and `HyperboloidGyroRMSNorm` inherit the fix.
- On Ampere/Hopper GPUs, `lorentz_midpoint` and the three hyperbolic attention layers ran their cancellation-sensitive matmuls in TF32; they now carry `precision=HIGHEST` through `MATMUL_PRECISION`. `lorentz_midpoint`'s float32-vs-float64 error on an A100: 4.6e-5 … 2.6e-4 → 2.6e-8 … 1.6e-7, at +5.5 % on a jitted `HyperbolicFullAttention` forward.
- The hyperboloid MLR's forward dot is pinned to `HIGHEST`; the eager float32 gradient of `_compute_mlr` on an A100 improves from 1.5e-4 to 2.7e-7 relative.
- The remaining float32 dots on manifold data are pinned too (87 in all, 70 new), among them `x @ V` in `FGGLinear`, `FGGLorentzMLR` and `HypRegressionHyperboloid`, and the HoroPCA and Poincaré MLR contractions; `MATMUL_PRECISION` moves to `hyperbolix.utils.precision`. `FGGLinear`'s A100 float32-vs-float64 error: 2.6e-4 → 6.8e-8. CPU results are bit-identical.
- On GPU, the `jnp.maximum` floor on `‖z‖` in the hyperboloid MLR dropped the `∂‖z‖` gradient branch of one output channel in about two of three process launches (its JVP tests bit equality of operand and result, which XLA:GPU computed twice with different emitters); it is a `where` against the constant now. Jitted gradient error on an A100: 1.0e-2 → 1.5e-7.
- The same hazard is closed at 76 other constant floors and clamps, rewritten with the new `floor_at`, `cap_at` and `clamp_to`; forward values are identical for every input, and a saturated `sinh`/`cosh`/`tanh` no longer leaks `0 * inf = NaN` into a squared downstream gradient.
- Both hyperbolic MLR heads returned an all-NaN kernel gradient once one hyperplane normal was exactly zero; they use `safe_norm` now. **Values change:** forward and gradient move by up to 3.6e-7 relative to each array's own scale in float32 and 6.1e-16 in float64.
- Pairwise hyperboloid `dist`/`sqdist`/`logmap` lost `eps·x₀` in the polar frame's gap term, an `O(eps/r)` relative error near the origin; the gap comes from the spatial radii now. Float32 `dist(origin, x)` median relative error at spatial radius 1e-6: 4.6e-2 → 1.9e-8. No large-radius cell regresses beyond ulp noise, and `dist(x, y) == dist(y, x)` stays exact.
- `Poincare.dist_0(..., version_idx=2)` was floored to `acosh(1 + 10·eps)/√c ≈ 1.5e-3/√c` for every float32 radius below ~7.7e-4/√c and to zero for every float64 radius below 2.2e-8/√c, with a zero gradient; it uses the identical `2·arcsinh` half-angle form now. Float32 median relative error at `r=1e-6`: 7.7e2 → 1.4e-8.
- The pairwise `Poincare.dist(..., version_idx=2)` returned 0 with a zero gradient for two points closer than ~1.2e-3/√c in float32; it uses `2·arcsinh(√t)/√c` now, and 23 of 60 probed gradient cells that were zero have the analytic gradient.
- `Hyperboloid.logmap_0` returns `±inf` on an infinite spatial entry instead of an all-NaN vector.
- Every additive-epsilon norm `sqrt(sum(x**2) + MIN_NORM**2)` (59 sites) is replaced by `safe_norm`, `safe_hypot`, the new `safe_hypot_norm` or `safe_sqrt`. It overflowed float32 above coordinate 1.8e19 and floored small vectors (float32 `Poincare.dist_0` at radius 1e-15 returned 2.83e-15 for 2.00e-15). Single-point ops called on a batch now give the per-row result instead of a Frobenius norm.
- `Euclidean.dist`, `dist_0`, `tangent_norm`, `ProperVelocity.tangent_norm` and the three `ProductManifold` methods that call them have a zero gradient at the zero vector instead of NaN.
- New `math_utils.safe_sqrt`, `sqrt` with an exactly zero derivative at 0, exported from `hyperbolix.utils`.
- `Hyperboloid.proj`, `proj_batch` and `expmap_0` returned `x₀ = inf` past float32 spatial radius 1.8e19, and a Minkowski residual of 0 instead of `-1/c` just below; the constraint now holds to 1e-6 relative up to radius 1e20.
- The Poincaré boundary clamp projected a float32 point past coordinate 1.8e19 onto the origin; it lands on the boundary now (`‖proj(x)‖` 0.0 → 0.99999 at radius 1e20).
- `ProperVelocity._beta`, behind every PV gyro-operation, collapsed to 0 past `‖x‖ = 1.8e19/√c` (geodesic radius ≈ 45), and `pv_to_poincare` mapped such points to the ball origin.
- The FHNN linear and conv forward returned an all-`inf` spatial row for a float32 time coordinate past `y0 = 1.844e19`; the factored `sqrt(y0 - 1/√c)·sqrt(y0 + 1/√c)` is finite through `y0 = 3e38`. **Values change** by at most 3.1e-6 relative in float32.

### Changed
- The hot-path half of the norm conversion (`proj`, `proj_batch`, `expmap_0`, `logmap_0`, PV `_beta`) costs one XLA kernel and one reduction on an A100 (Poincaré `expmap_0` 3/1 → 5/2 kernels/reductions).
- The other norm replacements move float32 values by 1 to 3 ulp and leave kernel and reduction counts unchanged on all 11 probed A100 ops; ball points use `safe_sqrt`, since their norm cannot overflow.
- Pairwise `dist`/`sqdist`/`logmap` take the radial gap from the spatial radii, so an off-sheet input gets the gap of its spatial part. A raw `jax.grad(dist)` moves its support from the time slot to the spatial slot; the Riemannian gradient is unchanged.
- **Breaking:** `dist_0(..., version_idx=2)` and `version_idx=3` return the pre-fix `acosh` arms (`VERSION_LEGACY`, `VERSION_LEGACY_SMOOTHENED`). Code that passed 2 or 3 and expected default behavior must pass `VERSION_DEFAULT` (0), or `VERSION_SMOOTHENED` (1) for the smoothed distance.
- `dist_0` and `logmap_0` read the radius off `x_s` and ignore `x₀`, so a raw `jax.grad(dist_0)` has its support on `x_s`; the Riemannian gradient is unchanged.
- `Poincare.expmap_0` clamps on the scalar instead of re-projecting its output (3 kernels and 1 reduction instead of 5 and 2 on an A100); clamped rows move by at most 3.4e-7 relative in float32 and 6.0e-16 in float64.
- Möbius addition computes its output norm from input reductions through the regrouped numerator `B·(x+y) + c‖x+y‖²·x` (3 kernels instead of 5 on an A100). Over 2.7M adversarial rows the worst overshoot of `max_norm` is 10 ulps, against up to 3.5e5 ulps for the textbook three-dot norm.
- **Values change:** Möbius addition moves well-conditioned rows by at most 5.7e-7 (float32) / 1.5e-15 (float64) of the ball radius, and `x ⊕ (−x)` is exactly zero.
- Float32 `math_utils.tanh` and `atanh` are closer to correctly rounded (an odd series below 1/8, an `expm1` form for `tanh` above): max ulp error on [1e-4, 0.125] 4 → 1 on GPU and CPU. The float32 Poincaré round trip at radius 1e-3 on CPU goes from 2.4e-7 to exactly 0 (median relative error, dim 32, `c = 1`).
- **Values change:** `Poincare.scalar_mul` and `Poincare.expmap` use the `math_utils.tanh` wrapper, moving float32 values by at most 3.2e-7 relative (2 to 3 ulp).
- Developer tooling: pyright analyses the package again (it analysed 0 of 57 modules) and runs in `basic` mode with 0 errors; Ruff's `F821` is on for `tests/`, and `tests/test_imports.py` imports every module.
- Every single manifold and the `Manifold` protocol declare `c: ScalarCurvature` (exported from `hyperbolix.manifolds`); only `ProductManifold` keeps the `Curvature` union.
- Fixed with the pyright pass: the `Manifold` protocol lacked `version_idx` and `atol`, `from hyperbolix.utils import *` raised `AttributeError`, and `hyp_pad2d(pad_mode="origin")` without `c` raises `ValueError`.
- The API reference covers the full `hyperbolix.utils` export surface and `hyperbolix.utils.precision`.

### Notes
- Four tests and one test oracle assert what GPU backends deliver (XLA:GPU's float32 divide is only faithfully rounded, and its reduce kernels are chosen per shape); no tolerance that guards a library defect moved. Float32 cannot resolve collinearity in the ambient chart past radius ≈16 on any backend.
- Near-origin float32 accuracy depends on the backend's transcendental kernels (XLA's float32 `tanh` up to 4 ulp on GPU and CPU); quote the backend with any near-origin float32 accuracy number.
- `proj`'s `eps**0.75` margin caps the Poincaré geodesic radius at `≈ 12.65/√c` (float32) / `27.7/√c` (float64) at `c = 1`. The largest returned tangent norm, in units of `1/√c`, is 6.32 / 13.86, against 3.11 / 6.10 for geoopt and hypLL.
- The float64 CPU `log1p` hole that 1.1.1's `atanh` rewrite worked around is fixed upstream (openxla/xla#46765, jax ≥ 0.11.1); the rewrite stays.
- The tautological test `test_hyperboloid_scalar_mul_eq2` is removed; a closed-form test covers the property.

## [1.1.2] - 2026-08-25

### Fixed
- Hyperboloid `dist`/`logmap`/`sqdist`/`tangent_norm` are cancellation-free for two far, close points: the Minkowski product loses every digit once `√c·(d₀(x)+d₀(y)-d(x,y))` passes 15.9 (float32) / 36.0 (float64), and float32 `dist` returned `0.0015` for a true `1.0` at radius 10. `dist`, `sqdist` and `logmap` share a half-angle `_polar_frame`; `tangent_norm` is exact to radius ~15 float32 / ~25 float64 (was ~8/~20).
- `dist` slots `VERSION_LEGACY` (2) and `VERSION_LEGACY_SMOOTHENED` (3) reproduce the pre-fix `acosh` arms bit for bit; the new `VERSION_SMOOTHENED` floor is `2·arcsinh(10·eps)/√c ≈ 2.4e-6/√c` in float32. See the [numerical-stability guide](user-guide/numerical-stability/derivatives-and-curvature.md#a-distance-with-a-positive-floor).
- `expmap` (two-point), `ptransp`, `tangent_proj`, `tangent_inner`, `egrad2rgrad` and `is_in_manifold` still go through the Minkowski product and are unsafe past the same threshold.
- New `hyperbolix.utils.safe_norm`/`safe_hypot`/`safe_normalize`, overflow- and underflow-free norm primitives.
- `lorentz_residual` and `lorentz_midpoint` evaluate `<h,h>_L` through exact identities on the sheet instead of `-h_0^2 + ||h_s||^2`, whose float32 error grew as `eps32·c·||s||²` and inflated the output up to `≈ 6325×` past `||s|| ~ 1e4` without a NaN. Residual float32 error at `||s||=1e4` (`c = 0.1`): `6.4e3` → `2.1e-5` forward. Both rebuild `x_0` from the spatial part.

## [1.1.1] - 2026-08-04

### Added
- `hyperbolix.utils.capped_exp`, `exp` with the argument capped at `0.99*log(finfo.max)` and a zero gradient past the cap, bit-identical below it; used for the Busemann FC `alpha` and the FHCNN/FHNN time-coordinate scale.

### Fixed
- `math_utils.atanh`, `sinh` and `cosh` are rewritten (single-`log1p` `atanh`, `expm1` `sinh`, `exp` `cosh` with a `custom_jvp`): XLA's CPU float64 `atanh` was up to ~129 ulps off for `x` in `~[0.28, 0.53]`, and `sinh`/`cosh` ~496 ulps for `|x|` in `[512, 710]` (float64) and ~24.5 ulps in float32. Raw `jnp.sinh`/`cosh`/`acosh` call sites use the wrappers now.

## [1.1.0] - 2026-08-01

A correctness release. An audit of the test suite replaced shape-only checks and self-comparisons with independent NumPy/SciPy oracles, and every defect it exposed is fixed below; breaking corrections are marked.

### Added
- `hyp_flatten2d`, a radius-preserving flatten of an NHWC hyperboloid feature map, `(B, H, W, A) → (B, H·W·(A−1)+1)`, via `Hyperboloid.log_radius_concat`; reshape plus `hcat` inflates the spatial radius by `≈ √(H·W)`.
- `Poincare.proj_batch`, bit-identical to `vmap(proj)`; HoroPCA and CO-SNE use it.
- `hyperbolix.manifolds._base.default_atol(dtype) = sqrt(finfo(dtype).eps)` (float32 3.45e-4, float64 1.49e-8), the default tolerance of `is_in_manifold`/`is_in_tangent_space` on every manifold.
- `HypformerPositionalEncoding` accepts `param_dtype`; float64 models were impossible.
- New exports: `hcat_ambient_dim` and `busemann_fc_poincare_output` from `hyperbolix.nn_layers`, `lift_ideals` and `orthonormalize_rows` from `hyperbolix.decomposition`.

### Fixed
- **Behavior change:** `Hyperboloid.log_radius_concat` had its digamma arguments swapped and inflated the spatial radius by `≈ √N` instead of shrinking it by `≈ 1/√N` (≈9.4× per 3×3 conv in `HypConv2DHyperboloidILNN`, the only affected layer). The Shi et al. 2026 reference has the same error.
- `hyperbolix.optim.has_manifold_params` always returned `False`; the Riemannian optimizers were not affected.
- Wrapped-normal `log_prob` crashed on `sample()`'s own output with a batched mean and a non-empty `sample_shape`.
- The Poincaré wrapped-normal `log_prob` gradient at `z == mu` was NaN in both dtypes.
- `smooth_clamp` overshot a narrow window by up to `ln(1+e^(−βw))/β`; the two-sided clamp is `min + softplus_β(x−min) − softplus_β(x−max)` now, and the smoothened hyperboloid distance is monotone with floor `≈ 0.166/√c`.
- `Euclidean.is_in_manifold` returned `True` for NaN/Inf; `is_in_tangent_space` of `Euclidean`, `Poincare` and `Stereographic` check finiteness too.
- The wrapped normal's log-det Taylor gate sits at `(10³·eps)^(1/6)` per dtype instead of a float32 threshold in both.
- `LearnableCurvature`'s straight-through clamp scaled clamped-region gradients by `dc/draw` (up to `e^15` under `log`); it divides by `max(dc/draw, 1)` now.
- `ProperVelocity.dist`/`dist_0` had NaN gradients at the origin.
- `uniform_poincare.log_prob` returns `x.dtype` (it was always float64) at any rank, `sample` infers its dtype, and `import hyperbolix` no longer warns when x64 is off.
- The two `hyperbolix.utils.helpers` docstring examples raised `AttributeError`.

### Changed
- **Behavior change:** `HypConv2DHyperboloidILNN`'s kernel init defaults to `kernel_init_std=None`, `std = sqrt(1 / out_spatial)`. With the fixed LogCat the old `0.02` contracts the spatial norm 7–15× per layer (per-layer ratios 0.05–0.15, against 0.82–0.95 now). `kernel_init_std=0.02` restores the Shi et al. 2026 draw.
- **Breaking:** `LorentzConv2D` requires `manifold_module` as its first positional argument.
- **Breaking:** Riemannian optimizer learning-rate schedules are read at the pre-increment step count, as in optax: the first update uses `schedule(0)`. Constant learning rates are unaffected, and Adam's bias correction keeps the post-increment count, as in optax.
- **Breaking:** `HypRegressionPoincare` draws its kernel with `std = (2·in_dim·out_dim)^{-0.5}` instead of `normal(0, 1)`; the logit std at init at 128→64 drops from 74 to 0.58. No flag restores the old init.
- **Breaking:** one `atol` convention: `is_in_manifold`/`is_in_tangent_space` take `atol: float | None = None`, resolved by `default_atol` and never floored. Ball membership tests `c‖x‖² − 1`; float64 hyperboloid points past distance ~11 need an explicit `atol`.
- **Breaking (widening):** `Euclidean`, `Stereographic` and `ProductManifold` `dist`/`dist_0` accept and ignore a trailing `version_idx`, so `compute_pairwise_distances` and `get_delta` work with all six manifolds. `ProductManifold` cannot forward it to heterogeneous factors; use `component_dist`.
- `import hyperbolix` exposes all six subpackages in `__all__`.
- **Breaking:** the root re-export `hyperbolix.PoincareBatchNorm2D` is removed; import it from `hyperbolix.nn_layers`.
- **Breaking:** internal plumbing is private: `_init_weight_norm_params`, `_busemann_score`, `_GyroBatchNormBase`, `_GyroRMSNormBase`.
- The `1e-15` gradient-safety floor lives in `math_utils.MIN_NORM`, and duplicated helpers are merged, bit-identical.
- The unused `_dist` module-API fallback of the distance helpers is removed.

### Documentation
- Doc examples that raised on construction or call now run, checked by hand once across `docs/`, `README.md` and `DEVELOPER_GUIDE.md`.
- The layer init-scale table matches the defaults, and the ambient-versus-spatial channel convention is consistent.
- Citations and attributions corrected (Hypformer, LResNet), and placeholder tutorial notebooks removed.
- New sections on the `atol` convention ([Numerical Stability](user-guide/numerical-stability/limits-by-manifold.md#projection-and-membership-checks)) and learning-rate-schedule timing ([Optimizers](user-guide/optimizers.md#learning-rate-schedules)).
- Layer and test counts in `README.md` and `docs/index.md` corrected: 40+ layers, 3,551 test items across 735 test functions.

## [1.0.0] - 2026-07-24

First stable release. The public API is considered complete and stable; future changes follow semantic versioning.

### Added
- **CO-SNE** (`hyperbolix.decomposition.CoSNE`; Guo et al. 2022), hyperbolic t-SNE with an sklearn-style `fit`/`fit_transform` over a JIT-friendly functional core; it is non-parametric, so it has no out-of-sample `transform`. It adds the magnitude loss `H = (1/N)·Σᵢ(‖xᵢ‖² − ‖yᵢ‖²)²` that preserves each point's distance to the origin, and uses exact autodiff gradients instead of the reference's hand gradients, so the reference learning rates do not transfer (default `0.5`).
- **HoroPCA** (`hyperbolix.decomposition.HoroPCA`; Chami et al. 2021), dimensionality reduction by horospherical projections, with `fit`/`transform`/`fit_transform` over a JIT-friendly functional core. It computes on the hyperboloid and maps Poincaré input `(N, D)` to `(N, K)` ball coordinates and Hyperboloid input `(N, A)` to `(N, K+1)`. It supports `K = 1` in closed form and exposes `components_`, `mean_`, `boost_`, `losses_` and `explained_variance_ratio_`.
- `hyperbolix.decomposition.frechet_mean`, a manifold-generic Karcher mean in a `lax.while_loop`.
- `Hyperboloid.lorentz_boost(mu, c)`, the Lorentz boost matrix `B` with `B @ mu = origin`.

## [0.11.1] - 2026-07-21

### Changed
- **Behavior change:** `HTCLinear`'s default init is fan-in `U(-√(3/in), √(3/in))` (`init_bound=None`), per-layer gain ≈ 1. The old `U(-0.02, 0.02)` (gain ≈ 0.09 at fan-in 65) made stacks of 2 or more layers a constant map with ≈0 gradients. The attention layers and `HypformerPositionalEncoding` inherit it; `init_bound=0.02` restores the old init.

## [0.11.0] - 2026-07-14

### Added
- **κ-Stereographic manifold** (`hyperbolix.manifolds.Stereographic`; Bachmann et al. 2020), one model for hyperbolic, Euclidean and spherical geometry with a signed curvature `c`: `c > 0` reproduces `Poincare(c)` bit for bit, `c < 0` is the sphere. The sign is flipped against the paper and geoopt (`κ = -c`).
- `hyperbolix.utils.tanh`, a clamped `tanh` whose output stays inside `(-1, 1)`, so `atanh(tanh(x))` never reaches the pole.
- `LearnableCurvature(parameterization="identity")`, a signed curvature `c = raw` for learning its sign with `Stereographic`, with default clamp `[-10.0, 10.0]`; the `log` scheme's exponent is capped at `0.99·log(finfo.max)`.

## [0.10.2] - 2026-07-02

### Changed
- The legacy Ganea layers (`HypLinearPoincare`, `HypRegressionPoincare`) take a `curvature` constructor argument for their manifold-valued `bias` tag, which must match the call-time `c`; at any `c ≠ 1.0` the Riemannian optimizer applied the wrong correction to the bias.

### Fixed
- `HypRegressionHyperboloid` uses the fan-scaled kernel init of `HypRegressionPoincarePP`, and `HypConv2DHyperboloid` gains an opt-in `reset_params="fan_in"` for BatchNorm-free encoders.
- `GyroBatchNormBase` gains a `min_var` floor that prevents collapsed-variance saturation.
- `FGGConv2D` docstring stated the default weight init is `"kaiming"`; the actual default is `"lorentz_kaiming"`.
- `PoincareBatchNorm2D` documents that its learned variance is an unconstrained scalar under a sqrt (NaN if driven negative), as in the van Spengler reference.

## [0.10.1] - 2026-06-30

### Added
- **`GyroBatchNorm` and `GyroRMSNorm`** normalization layers for the Hyperboloid and Proper Velocity manifolds

## [0.10.0] - 2026-06-29

### Added
- **LResNet `lorentz_scale` (He et al. 2025, Eq. 10)**, which slides a hyperboloid point along the geodesic ray from the origin to control its norm, and a constrained `LorentzResidual` module built on it.
- **Busemann MLR and BFC layers** (Chen et al. 2026)

### Changed
- **Behavior change:** `FGGLinear` and `FGGConv2D` default to the norm-preserving `reset_params="fan_out"` (`std=sqrt(1/out_spatial)`) with `init_bias=0.0` and a new `gain=1.0`, so the output spatial norm tracks the input in unnormalized stacks. The Klis et al. 2026 init (`reset_params="eye"` / `"lorentz_kaiming"` with `init_bias=0.5`) assumes BatchNorm; `FGGLorentzMLR` is unchanged.

## [0.9.0] - 2026-06-23

### Changed
- Performance improvements across the hyperboloid layers
- Unified the patch-extraction path into a shared `hyperboloid_core._extract_patches` helper (deduplication, no behavior change)

## [0.8.2] - 2026-06-12

### Changed
- **Renamed `HypConv2DHyperboloidPP` → `HypConv2DHyperboloidILNN`** — the Shi et al. 2026 Lorentz convolution (LogCat via `log_radius_concat` + PLFC), with origin padding (`pad_mode="origin"`) and ILNN improvements

## [0.8.1] - 2026-06-12

### Changed
- **Renamed `HypLinearHyperboloidPP` → `HypLinearHyperboloidPLFC`** with PLFC (parametrized Lorentz fully-connected) improvements (Shi et al. 2026)

## [0.8.0] - 2026-06-11

### Added
- **Poincaré vector quantization layers** (`hyperbolix.nn_layers`):
    - `HypVQEmbeddingPoincare`: the HVQ-VAE quantizer (Chen et al. 2025), an on-ball codebook buffer updated by hyperbolic EMA (GGBall, Bu et al. 2026) through `ema_update`, with optional dead-code revival.
    - `HypVQMLRPoincare`: the HyperVQ quantizer (Goswami et al. 2025), an implicit codebook from an internal `HypRegressionPoincarePP` with Gumbel-Softmax selection and a `deterministic` flag.
    - `PoincareVQOutput`: the shared `NamedTuple` return type `(quantized, indices, loss, perplexity, z)`.
    - `poincare_weighted_midpoint`: the Poincaré weighted gyromidpoint (GGBall Eq. 41).
    - `squared_commitment` on `HypVQEmbeddingPoincare` (default `False`) picks the commitment penalty `d` (HVQ-VAE) or `d²` (GGBall).
- **`Hyperboloid.log_radius_concat`**, log-radius-preserving concatenation of N Lorentz points (Shi et al. 2026, Sec. 4.3).
- Isometry maps between all three models: `pv_to_poincare`, `poincare_to_pv`, `pv_to_hyperboloid`, `hyperboloid_to_pv`, exact at every curvature; the direct `pv_to_hyperboloid` avoids the ball's near-boundary blow-up.
- Self-hosted MathJax with a CI external-host allowlist guard

### Changed
- All NN layers take `param_dtype` (default `jnp.float32`) for the storage dtype of parameters and persistent state; the manifold's `dtype` sets the compute precision, and the Riemannian optimizers cast updates back to the storage dtype. See [Numerical Stability — Storage vs. Compute Dtype](user-guide/numerical-stability/precision-on-gpus.md#float64-and-the-x64-mode). **Breaking changes:**
    - `FGGMeanOnlyBatchNorm(dtype=...)` renamed to `param_dtype=...`
    - `PoincareBatchNorm2D` and `HypVQEmbeddingPoincare` state defaults to float32; pass `param_dtype=manifold.dtype` for the old behaviour
    - Checkpoints saved under global x64 before this change carry float64 leaves; re-initialize or cast the state tree on load
- **Breaking:** `Hyperboloid.addition` is the Lorentz gyrovector addition `x ⊕ y = Exp_x(PT_{0→x}(Log_0(y)))` (Chen et al. 2025b; Shi et al. 2026, Eq. 1), and `ProductManifold.addition` delegates it per factor. The earlier coordinate-wise formula was wrong at every curvature (`origin ⊕ y ≠ y`).
- **Breaking:** `VERSION_LORENTZIAN_PROXY` is removed from the Poincaré manifold; it returned `dist(x, x) = -2/c` for ball points. Map to the hyperboloid with `poincare_to_hyperboloid` for a Lorentzian proxy.

### Fixed
- **Poincaré ↔ Hyperboloid isometry maps were only correct at `c=1`**; they are curvature-correct at every `c` now.
- **Test fixture `uniform_points` generated hyperboloid points at the wrong geodesic radius for `c ≠ 1`.**
- **Silent float64 promotion under x64 in hyperboloid layers:** runtime buffers and the scalar attention parameters take their dtype from the input.

## [0.7.2] - 2026-05-22

### Changed
- **Breaking:** every `ProductManifold` geometry method takes a positional `c` that is a sequence of one curvature per factor, without default or scalar broadcast; `ProductManifold` satisfies the `Manifold` protocol.

### Fixed
- Corrected the `ProductManifold` API examples and the protocol-conformance claim in the documentation

## [0.7.1] - 2026-05-21

### Added
- **`LearnableCurvature(nnx.Module)`**, trainable curvature in `hyperbolix.utils.curvature` (also `from hyperbolix import LearnableCurvature`), with the `softplus` (default) and `log` reparameterizations and a default clamp `[0.1, 10.0]` on the recovered `c`. Any Euclidean `nnx.Optimizer` updates it.

### Changed
- **Manifolds are now plain Python classes** (not `nnx.Module`). This structurally prevents shared-manifold bugs in `nnx.scan`/`nnx.fori_loop` — manifolds become static graphdef attributes with no state pytree entries
- **`learnable=True` removed** from manifold constructors. Use the `LearnableCurvature` module instead — assign one instance per distinct curvature on your model. See the [Manifolds User Guide](user-guide/manifolds.md#static-vs-learnable)
- **`ProductManifold`** is now a plain class; `from_signature` accepts 3- and 4-tuple specs only (5-tuple `learnable` override removed)
- **Breaking:** the `learnable_curvature()`/`get_curvature()` helpers are replaced by `LearnableCurvature`; call sites change from `c = get_curvature(self.c_raw)` to `c = self.curvature()`.

## [0.7.0] - 2026-05-18

### Added
- **Product manifold** (`hyperbolix.manifolds.ProductManifold`; Gu et al. 2019), a product of base manifolds with one curvature each, passed as a sequence at call time; flat concatenated points, the L2 distance plus `dist_l1`/`dist_min`/`component_dist`, and a `from_signature` factory.
- **Learnable curvature via an `nnx.Module`** — first-class trainable curvature assigned per distinct curvature on the model (later canonicalized into `LearnableCurvature` in v0.7.1)

## [0.6.0] - 2026-04-20

### Added
- **Proper Velocity (PV) manifold** (`hyperbolix.manifolds.ProperVelocity`) — unconstrained $\mathbb{R}^n$ model of hyperbolic geometry from Chen et al. (2026), with complete geometric operations: `addition`, `scalar_mul`, `dist`, `expmap`/`logmap` (at origin and arbitrary base points), `ptransp`/`ptransp_0`, `egrad2rgrad`, and Riemannian inner product
- **Proper Velocity neural-network layers**:
    - `HypLinearPV`: PV fully-connected layer (Thm 5.3 / Eq. 22)
    - `HypConv2DPV`: PV 2D convolution with raw Euclidean patch concatenation (Sec 5.3) — no beta-scaling, dimension-preserving
    - `HypRegressionPV`: PV multinomial-logistic-regression head (Thm 5.2 / Eq. 19)

## [0.5.3] - 2026-04-14

### Added
- Hyperbolic average-pooling layer

## [0.5.2] - 2026-04-02

### Added
- `HypLinearHyperboloidFHNN` and `HypConv2DHyperboloidFHNN` layers (fully-hyperbolic neural network, Bdeir et al. 2023)

## [0.5.1] - 2026-03-27

### Added
- **`PoincareBatchNorm2D`** — Poincaré ball BatchNorm between conv layers (van Spengler et al. 2023)

## [0.5.0] - 2026-03-26

### Removed
- `HypRegressionPoincareHDRL` layer and its tests

## [0.4.2] - 2026-03-24

### Changed
- Removed `HypConv3DHyperboloid`; `beta_scale` is now wrapped in `float`

## [0.4.1] - 2026-03-19

### Changed
- Flattened conv-layer parameter paths via forward-function extraction (cleaner param trees, no behavior change)

## [0.4.0] - 2026-03-17

### Added
- MkDocs Material documentation system
- Complete API reference documentation
- Getting Started guide
- CI/CD workflow for documentation builds

### Changed
- Adopted Flax NNX layer naming convention (`kernel`/`bias`) across all layers

## [0.3.0] - 2026-03-10

### Added
- **FGG-LNN layers** (`FGGLinear`, `FGGConv2D`, `FGGLorentzMLR`) — fully-generalized Lorentz layers (Klis et al. 2026)

## [0.2.1] - 2026-03-06

### Changed
- Migrated benchmarks to Grain data loading

## [0.2.0] - 2026-03-05

### Added
- Class-based manifold API with automatic dtype casting (`Poincare`, `Hyperboloid`, `Euclidean`)
- `Manifold` structural protocol for type-safe manifold dispatch
- Poincaré convolution layers
- Positional encoding layers for hyperbolic Transformers:
    - `lorentz_residual`: Lorentzian midpoint-based residual connection
    - `hope`: Hyperbolic Rotary Positional Encoding (functional)
    - `HyperbolicRoPE`: NNX module wrapper for HOPE
    - `HypformerPositionalEncoding`: Learnable positional encoding with HTCLinear
- **Causal attention masking** (`causal=True`) for all three hyperbolic attention variants:
    - `HyperbolicSoftmaxAttention`: lower-triangular `-inf` mask before softmax
    - `HyperbolicFullAttention`: lower-triangular `-inf` mask on Lorentzian similarity scores
    - `HyperbolicLinearAttention`: O(N) cumulative-sum recurrence via `jax.lax.scan` (Katharopoulos et al. 2020), keeping O(N) complexity in causal mode
- Tiny Shakespeare character-level benchmark (`benchmarks/bench_shakespeare_attention.py`) comparing all four model variants (Euclidean + 3 hyperbolic) with causal attention

### Changed
- **Breaking**: Manifold public functions renamed to private (`dist()` → `_dist()`); use class methods instead
- Replaced `with_precision()` wrapper with the `Poincare(dtype=jnp.float64)` pattern
- **Breaking: `HypformerPositionalEncoding.epsilon` is no longer a learnable `nnx.Param`** — it is a fixed, non-negative constructor float (default 1.0), matching the Hypformer reference (which keeps it a plain non-trainable tensor). A learnable epsilon could be driven below -1 by gradient descent, where `x + epsilon * p` leaves the upper hyperboloid sheet and the `abs()` in the `lorentz_residual` normalizer silently masks the violation. `lorentz_residual` now documents the `w_y >= 0` requirement

## [0.1.4] - 2026-02-10

### Added
- Pure JAX implementation of hyperbolic manifolds (Euclidean, Poincaré, Hyperboloid)
- 13+ neural network layers (linear, convolutional, regression)
- Hypformer components: HTC/HRC with curvature-change support
- 4 hyperbolic activation functions (ReLU, Leaky ReLU, Tanh, Swish)
- Riemannian optimizers (RSGD, RAdam) with automatic manifold detection
- Isometry mappings between the Poincaré ball and hyperboloid models
- Wrapped normal distributions for VAEs
- Comprehensive test suite (1,400+ tests)
- CI/CD pipeline with benchmarking
- vmap-native API design

### Changed
- Migrated from PyTorch to pure JAX/Flax NNX
- Unified package structure: `hyperbolix_jax` → `hyperbolix`

### References
- Based on research by Ganea et al. (2018), Bécigneul & Ganea (2019), Bdeir et al. (2023)

[Unreleased]: https://github.com/timoklein/hyperbolix/compare/v2.2.0...HEAD
[2.2.0]: https://github.com/timoklein/hyperbolix/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/timoklein/hyperbolix/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/timoklein/hyperbolix/compare/v1.7.0...v2.0.0
[1.7.0]: https://github.com/timoklein/hyperbolix/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/timoklein/hyperbolix/compare/v1.5.2...v1.6.0
[1.5.2]: https://github.com/timoklein/hyperbolix/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/timoklein/hyperbolix/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/timoklein/hyperbolix/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/timoklein/hyperbolix/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/timoklein/hyperbolix/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/timoklein/hyperbolix/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/timoklein/hyperbolix/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/timoklein/hyperbolix/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/timoklein/hyperbolix/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/timoklein/hyperbolix/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/timoklein/hyperbolix/compare/v0.11.1...v1.0.0
[0.11.1]: https://github.com/timoklein/hyperbolix/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/timoklein/hyperbolix/compare/v0.10.2...v0.11.0
[0.10.2]: https://github.com/timoklein/hyperbolix/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/timoklein/hyperbolix/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/timoklein/hyperbolix/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/timoklein/hyperbolix/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/timoklein/hyperbolix/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/timoklein/hyperbolix/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/timoklein/hyperbolix/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/timoklein/hyperbolix/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/timoklein/hyperbolix/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/timoklein/hyperbolix/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/timoklein/hyperbolix/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/timoklein/hyperbolix/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/timoklein/hyperbolix/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/timoklein/hyperbolix/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/timoklein/hyperbolix/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/timoklein/hyperbolix/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/timoklein/hyperbolix/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/timoklein/hyperbolix/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/timoklein/hyperbolix/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/timoklein/hyperbolix/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/timoklein/hyperbolix/compare/v0.1.4...v0.2.0
[0.1.4]: https://github.com/timoklein/hyperbolix/releases/tag/v0.1.4
