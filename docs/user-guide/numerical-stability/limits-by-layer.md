# Limits by layer

A layer inherits the limits of the manifold it computes on ([Limits by manifold](limits-by-manifold.md)).
This page lists the limits a layer adds: a quantity it forms that cancels in float32, a sum
that overflows, and the options that move the limit. Radii are scaled radii `a = √c · d(0, x)`,
as on the other pages.

## Attention

Queries, keys and values lie on the hyperboloid at scaled radius `a`. The score of a query and a
key comes from a matrix product of Minkowski terms of size `cosh(a_q) · cosh(a_k) / c`, and no
spelling of that product avoids the cancellation. The absolute error of one score is about
`eps · cosh(a_q) · cosh(a_k) / (c · τ)`, with `τ` the temperature.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| scores of `HyperboloidFullAttention` and `HyperboloidMLA` | With the default temperature the score error exceeds the spread that softmax must resolve. The attention weights come out wrong while staying finite. | float32, from `a ≈ 8`; score error 0.26 at `a = 8` (`c = 1`, `τ = 1`) | cheapest first: a `HyperboloidGyroRMSNorm` in front of the layer, or a smaller `c`; otherwise `score_dtype=jnp.float64` |
| `score_dtype=jnp.float64` | The scores are computed in float64 from the spatial parts, with both time coordinates rebuilt there, and cast back before the softmax. What remains is the rounding of the stored spatial parts. The value centroid is not covered. Without `jax_enable_x64` the cast returns float32 with a JAX warning. | largest attention-weight error at `a = 8`: 0.21 by default, 3.4e-5 with float64 scores | enable x64, and pair it with `centroid_form="variance"` |
| value centroid, `centroid_form="gemm"` (the default of both layers) | One matrix product, the cheaper form. Its error grows as `eps · cosh²(a)`, so in float32 it loses the centroid once the values pass `a ≈ 6`, even when the scores are accurate. A floor at an exact lower bound removes the rows whose normalizer rounds to zero or below, for non-negative weights and `c > 0` only; the other rows keep the error. | median output error at `a = 10`: 0.18, against at most 1.1e-6 for `"variance"` | `centroid_form="variance"` when the values pass `a ≈ 6` in float32; it is more exact and costs more compute and compile time |

`HyperboloidMLA` also has `score_precision` for the score products on GPUs, and `score_dtype`
for bfloat16 training: see [Precision on GPUs](precision-on-gpus.md).

## Hyperplane heads and layers

The MLR heads `HyperboloidFHCNNMLR`, `HyperboloidFGGMLR`, `PVMLR`, `PoincarePPMLR` and
`PoincareVQMLR` score an input by its signed distance to a hyperplane. The same expression sits
in `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, `PVLinear`, `PVConv2D`, the Poincaré++
layers and the FGG product `x @ V` (`HyperboloidFGGLinear`, `HyperboloidFGGConv2D`,
`HyperboloidFGGMLR`). A hyperplane far from the origin costs as many digits as an input far from
the origin. Near a hyperplane the float32 error of `A`, the `asinh` argument of the score
written for a unit normal, is about

`eps · e^(a + |ρ|) / 4`,

with `a` the input's scaled radius and `ρ` the hyperplane's scaled offset: `√c · r` for the
hyperboloid and PV heads, `2√c · r` for the Poincaré++ layers, and `−√c · b / ‖w‖` for the FGG
product, whose hyperplane has its foot at scaled distance `ρ` along the kernel column `w`. The
logit error is this error times `‖z‖ / √c` for the hyperboloid and PV heads, `2‖z‖ / √c` for the
Poincaré++ heads and `‖w‖ / √c` for `HyperboloidFGGMLR`, with `z` the hyperplane's normal.
`PoincareGaneaMLR` cancels in the same way: its float32 error near a hyperplane also grows with
the hyperplane's distance from the origin. The numbers below were measured on the hyperboloid
head, except where a row names another head.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| logit of an input near a hyperplane | Off by the amount above. | 1e-3 at `a + |ρ| ≈ 10.4`; 1e-4 at 8.1, 1e-2 at 12.7 | for the heads that take it: `score_form="combined"` (third row). Otherwise keep `a + |ρ|` below the value for the accuracy you need: bound the radius of the trunk and weight-decay the head's bias; or a float64 head (last row) |
| gradient of a logit with respect to the input | Its relative error is about `|tanh δ|` times the logit error, with `δ` the scaled signed distance to the hyperplane. Exactly on the hyperplane it is far smaller, so a check made only there understates it. | largest relative error 3.4e-3 to 6.6e-3 at offset 2, `a = 10` | as above |
| `score_form="combined"` (`HyperboloidFHCNNMLR`, `HyperboloidFGGMLR`, `PVMLR`, `PoincarePPMLR`, `PoincareVQMLR`, and `Hyperboloid.compute_mlr`, `ProperVelocity.compute_mlr`, `Poincare.compute_mlr_pp`) | The score is regrouped so that the offset no longer multiplies the error of an input near its hyperplane. The gain grows with the offset: it is small up to `|ρ| ≈ 1`, and below `|ρ| ≈ 0.5` the two forms are about equal, with the combined form's largest error up to 1.5 times the direct form's in some cells. A hyperboloid input must lie on the hyperboloid of the `c` passed at call time; a PV point is unconstrained. A Poincaré ball input still limits the gain: the float32 evaluation of the conformal factor keeps an error that grows as `e^a`, as the direct form's does at offset 0. A tangent input to `PoincarePPMLR`, and the input of `PoincareVQMLR`, avoids that limit, because no ball point is formed. The default, `"direct"`, is unchanged. | largest logit error near a hyperplane on an A100, `"direct"` against `"combined"`, for `HyperboloidFHCNNMLR`: float32 at `a = 10`, `ρ = 4`: 0.149 against below 1e-4; bfloat16 at `a = 4`, `ρ = 2`: 0.86 against 0.032. Float32 at `a = 10`, `ρ = 4` for the other heads: 0.15 against 8.0e-5 (`PVMLR`), 0.30 against 4.1e-4 (`HyperboloidFGGMLR`), 0.13 against 6.3e-4 (`PoincarePPMLR`, ball input), 0.14 against 7.6e-5 (`PoincarePPMLR`, tangent input). The direct form's values vary by about 40 % between runs and seeds | use it for a float32 head whose inputs reach a large `a + |ρ|`, and for a bfloat16 `HyperboloidFHCNNMLR`. As a ResNet-18 head it costs a few percent of a training step for `HyperboloidFHCNNMLR`, and TODO-AUDIT(cost as a share of a ResNet-18 training step on an A100, per head: HyperboloidFGGMLR, PVMLR, PoincarePPMLR) for the other heads |
| inputs far from every hyperplane | The `asinh` of the score compresses the error. | 99.9 % of logits within 1.1e-4 at every `a ≤ 14` and offset ≤ 8 | nothing |
| a float64 head on a float32 trunk | The head computes in its `dtype`. The offset multiplies the rounding of a stored float32 time coordinate by `sinh |ρ|`, so rebuild the time coordinate in float64 from the spatial part. | at `a = 10`, `ρ = 2`, in 32 dimensions: largest error 2e-4 with the rebuilt time coordinate, against 8e-3 to 1.6e-2 in float32 | enable x64, build the head with `dtype=jnp.float64`, and pass it `spatial_to_hyperboloid(x[..., 1:].astype(jnp.float64), c)` |

Only the heads and manifold methods of the third row take `score_form`. `PoincareGaneaMLR` does
not, and the Busemann heads have no hyperplane offset to split off. The stacked hyperplane
layers (`HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, the PV, FGG and Poincaré++ linear and
convolution layers) keep the direct form, because inside a stack the combined form costs several
times as much. Their score error follows the law above: in float32 it reaches the values of the first row, and in bfloat16 it passes 0.1
near `a + |ρ| ≈ 4` and 1 near `a + |ρ| ≈ 6`. To stay below these, bound the radius of what feeds
them and weight-decay their bias.

## Tangent inputs and large scores on the Poincaré ball

The Poincaré++ layers (`PoincarePPLinear`, `PoincarePPMLR`, `PoincarePPConv2D`, `PoincareVQMLR`)
compute each large factor of the score in log space, so scores stay accurate far past the
overflow of float32's `sinh`. A non-finite score gives a NaN output row.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| tangent inputs: `PoincarePPMLR`, `PoincarePPLinear` and the four Busemann layers with `input_space="tangent"`, and `PoincarePPConv2D` | These layers score the tangent vector in closed form and never form the ball point, so the ball's ceiling does not bind them: past it the scores keep growing, and the convolution's tangent output is not capped. `PoincarePPLinear` returns a ball point, so its output still stops at the ceiling. | ceiling in tangent norm `t = √c · ‖v‖ ≈ 6.32` (float32); at `t = 8`, float32 matches float64 to about 1e-5 (`PoincarePPMLR`) and below 5e-7 (`PoincarePPConv2D`, `PoincareBusemannMLR`) | feed tangent vectors when the inputs may pass the ceiling |
| large scores of wide layers | What is left is the float32 rounding of the input's projection on the normal. | width 2,048: median error 4e-8 and 99th percentile 2.5e-7 of the largest score; up to 3e-3 for an input almost on a hyperplane | nothing |
| an input exactly on a hyperplane, far out | The score is not 0 but off by about `eps · e^m`, with `m = max(T − 20, 0) + max(|d| − 20, 0)`, `T` the input's scaled radius and `d` the hyperplane's scaled offset. For `m > m_0` it equals `2‖z‖ · (m − m_0) / √c`, about the score of an input one rounding step from the hyperplane. | 8e-4 at `m = 10`, 0.3 at `m = 15` (`‖z‖ = c = 1`); `m_0` = 16.6 (float32), 36.7 (float64) | nothing |

## Busemann layers

`Hyperboloid.busemann` and the hyperboloid Busemann layers with `input_space="manifold"` compute
the argument `x₀ − ⟨x_s, ω⟩` of the Busemann log, with `ω` the unit class direction, in chord
form: `1/(c(x₀ + R)) + (R/2)‖x̂ − ω‖²`, with `R = ‖x_s‖` and `x̂ = x_s / R`. Both terms are
non-negative, so the sum does not cancel for a far input whose direction is close to `ω`, where
the argument shrinks to about `e^(−a)/√c`. The form uses the sheet constraint
`x₀² − ‖x_s‖² = 1/c`. A point near the origin (`√c · R ≤ 0.1`) takes the literal difference,
which does not cancel there.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `HyperboloidBusemannLinear`, `HyperboloidBusemannMLR` with `input_space="manifold"`: gradient at a far point | With jax 0.12 the float32 gradient stays accurate, for random class directions, until the point itself overflows. With jax 0.9 on CPU the input gradient degrades earlier; the kernel gradients stay accurate. The Poincaré Busemann layers never get there, because the ball caps a stored point at 12.65. | jax 0.12.1 on CPU and on an A100: within 2e-6 of float64 up to the overflow, between `a = 45` and 46 at `c = 1` (44.5 at `c = 0.3`). jax 0.9.1 on CPU: the input gradient degrades from `a ≈ 40` through the MLR head and from 43 through the linear layer | with jax 0.9, `input_space="tangent"`, which scores without forming the point |
| a far input whose direction is within a small angle of a class direction `ω` | In float32 the chord form loses less than the quotient form `(1/c + ‖x_s − q·ω‖²)/(x₀ + q)` of 1.7, with `q = ⟨x_s, ω⟩`, at exact and near-exact alignment. In bfloat16 at exact alignment it loses more. | float32 on an A100: the largest logit error is 2 to 17 times smaller than 1.7's at exact alignment and 2.2 to 9.6 times smaller at 1e-6 rad; from 1e-4 rad the two agree within 0.8 to 1.3 times. Bfloat16 on an A100, width 512, exact alignment: largest error 0.31 against 1.7's 0.06 at `a = 6`, 2.2 against 0.18 at `a = 8` | nothing in float32 |
| `Hyperboloid.busemann` and the hyperboloid Busemann layers on a stored input that does not lie on the sheet of the call's `c` | The chord form uses the sheet constraint, so the gradient in the ambient input, and in `c`, differs from 1.7's by a multiple of the constraint's gradient. The gradient along the sheet is the same. | any input built with another `c`, or moved off the sheet | build inputs with the `c` of the call (`proj(x, c)`, `spatial_to_hyperboloid`) |
| hyperboloid Busemann layers with a tangent input along a class direction `ω` | For random `ω` the outputs and gradients stay accurate. For `ω` within float32 rounding of the input's direction, the score depends on a misalignment times `sinh t`, which float32 cannot resolve. | within 1.2e-6 of float64 from `t = 1` to 50 for random `ω`; aligned `ω` at `t = 20`: `√c · B` off by 0.1 to 3 | nothing |
| `Hyperboloid.busemann(x, v, c)` | `v` must be a unit vector. Near the origin the value is accurate to an absolute `eps`, not a relative one: at radius 1e-8 along `v`, float32 returns 0 where the exact value is −1e-8. The gradient stays right. | | normalize learned directions before the call |

## Ganea head

`PoincareGaneaMLR` forms its score from two pinned matrix products. An exactly zero kernel row
scores 0 and keeps its gradient, so a zero-initialized or pruned row can still train.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| inputs close to a far class base point `p` | A small factor near the base point cancels, so the float32 error grows as `eps · λ_p²`, with `λ_p` the conformal factor at `p`. With `p` at 7.5 the error is as large as the scores. | inputs at distance 0.1 from `p`: score error 7e-3 of their largest score with `p` at 5, 1.1 with `p` at 7.5; input gradient off by 8e-2 of its largest entry at 7.5 | float64, which is unaffected |

## Midpoints, residuals and batch statistics

`hyperboloid_residual` and `hyperboloid_midpoint(centroid_form="variance")` avoid the literal
Minkowski cancellation. They sit behind `HyperboloidResidual`, `HyperboloidPositionalEncoding`,
the head averaging of `HyperboloidFullAttention`, the batch mean of `HyperboloidGyroBatchNorm`
and `PVGyroBatchNorm`, the hyperboloid Fréchet mean and the centroid of `HyperboloidMoE`.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `hyperboloid_residual`, `hyperboloid_midpoint(centroid_form="variance")`, two points in one direction | The limit that remains is the difference `x − y` itself, which float32 rounds away for two points sharing a direction at very large radius. | spatial norm 1e4 (`c = 0.1`, `x ≈ y`): about 2e-5 on the value, 6e-4 on the gradient | float64 for such points |
| `hyperboloid_residual` with a negative weight | If the combination becomes spacelike, the result is NaN rather than a wrong point. | | use non-negative weights |
| `poincare_weighted_midpoint`, and the batch mean of `PoincareBatchNorm2D` | The mean is the Lorentz centroid of the lifted points, in a form with only non-negative terms: it has no Klein ceiling and the right radial derivative. A row of total weight exactly 0 returns the origin; a tiny positive total weight still gives the midpoint. | float32: a 64-point cluster at `a = 7` lies 1.3e-4 from the float64 mean (1.0e-3 at `a = 9`); total weights down to 1e-30 | nothing |
| `poincare_weighted_midpoint(centroid_form=...)` | `"variance"` (the default) builds an `(N, M, C)` tensor for `N` weight rows over `M` points of dimension `C`, in row blocks above 2^24 elements, and is accurate. `"gemm"` builds none, but its normalizer cancels far out; its floor repairs the median error, not the tail. No library layer calls the midpoint with more than one weight row. | largest error at `a = 10`: 2.2e-3 for `"variance"`, 1.8 for `"gemm"` | `"variance"` (roughly 3–7× slower than `"gemm"`) for tight groups past `a ≈ 8`, and wherever second derivatives in the points matter |
| `poincare_weighted_midpoint` and the nearest-code search of `PoincareVQEmbedding` under `jax.vmap` | Both choose their block size per call, and `vmap` runs the block of every mapped instance in the same step, so temporary memory grows with the mapped size. The code search is one dense computation up to 2^28 query-code pairs (1 GiB in float32) and runs in row blocks above. | | budget temporary memory by the mapped size |
| `HyperboloidGyroBatchNorm`, `PVGyroBatchNorm` | Both centre the batch with `gyro_difference` and read the variance and the rescaled radius from the spatial part of the centred point, with no trailing `proj`. Points whose time coordinate was built at another curvature than the call's `c` therefore give a different variance. | 32 points at `a = 9`: output error 4e-3 | pass points that lie on the sheet of the call's `c` |

## Convolutions and flattening

| Operation | What happens | From where | What to do |
|---|---|---|---|
| flattening a hyperboloid feature map | `reshape` treats the `H' · W'` time coordinates as features, which is wrong. `Hyperboloid.hcat` stays on the manifold but inflates the radius by about `√(H' · W')`. `hyperboloid_flatten2d` reshapes the grid and applies LogCat (`Hyperboloid.log_radius_concat`), which shrinks each of the `N` blocks by about `1/√N` before it rebuilds the time coordinate. | every flatten | `hyperboloid_flatten2d` |
| width after `hyperboloid_flatten2d` and `hyperboloid_avg_pool2d` | Flattening grows the ambient dimension from `A` per pixel to `H' · W' · (A − 1) + 1`: `in_dim = 129` for a 4 × 4 map of ambient dimension 9. Average pooling keeps `A` but discards the spatial layout. | | size the head for the flattened width |
| `Hyperboloid.hcat`, `Hyperboloid.log_radius_concat` | Both rebuild the time coordinate from the concatenated spatial part, as `proj` does. The spelling of Qu & Zou (2022) and Bdeir et al. (2024) has the same value but cancels near the origin. | `hcat` within about 1 `eps` (3 `eps` for wide blocks far out); `log_radius_concat` at most 2.2 `eps` for up to 64 blocks of up to 16 coordinates | nothing |
| `HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D` (dropout inactive), `HyperboloidFGGConv2D`, `HyperboloidILNNConv2D` | They compute the time coordinate of each patch from window sums of squared spatial norms instead of building patches. The values equal the patch formulation's up to rounding relative to the largest entry; small entries can differ more. A non-finite input time coordinate still makes every output that reads it NaN. In bfloat16 and float16 the window sums run in float32 and are rounded once. The activation of `HyperboloidFHNNConv2D` must act elementwise; the constructor raises `ValueError` otherwise. | outputs within 5e-7, gradients within 4.1e-6 of the largest entry; small entries up to 2.4e-3 (outputs) and 0.25 (gradients) | nothing |

## Wrapped normal and HoroPCA

`horo_projection` preserves every Busemann coordinate, so it has the accuracy of `busemann`.
`HoroPCA` centres its data with `gyro_difference`: at `a = 8` the largest error of the centred
points is 3.7e-4.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `wrapped_normal_hyperboloid.log_prob`, gradient with respect to a far mean | The value holds. The gradient with respect to the mean is limited by the float32 storage of the two points, so float64 arithmetic on the same stored points does no better. With the sample at scaled radius 1 the ambient gradient stays accurate; converting it to a Riemannian gradient at the far mean loses all digits past the storage floor. | sample 0.5 from the mean, displaced across the mean's ray: gradient off by about 5e-3 at `a = 12`, 0.3 at 16, 1 at 20 | none in float32: the stored points set the error |
| the same, near the float32 coordinate limit | At `a = 44` the value is still right, but with jax 0.9 the ambient gradient is off by a factor of about 45; jax 0.12 does not show it. Past the limit, `expmap_0` gives the mean an infinite time coordinate and the result is NaN. | `a ≈ 44` (float32, `c = 1`) | keep the mean well inside the limit: with the sample at scaled radius 1, the ambient gradient stays within about 1e-5 of float64 through `a = 40` |

## Inputs past the float32 coordinate limit

A float32 coordinate cannot pass 1.84e19, because its square overflows; on the hyperboloid this
is `a ≈ 45` at `c = 1`. Only a model that has already diverged gets there. Most layers then
return NaN, which is the intended signal. The sites below return a finite value instead, so a
sudden collapse of a layer's output to the origin, to zero or to its bias means divergence.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, `HyperboloidBusemannLinear` | They pass the infinite time coordinate on: the loss is NaN at the minibatch where it happens. | a spatial part past 1.84e19 | bound the radius of what feeds the layer; monitor `dist_0` at its input |
| `spatial_to_hyperboloid` (in `HyperboloidHTCLinear`), `HyperboloidFHCNNLinear` | The time coordinate is `inf`, with no NaN. `HyperboloidFGGLinear` gives a NaN or `inf` output. | a coordinate past 1.84e19 | as above |
| `Poincare.expmap(v, x, c)` | It returns a finite point: the capped Möbius double of the base point, or the origin when the base point is the origin. | `‖v‖ > 1.84e19` | the model has diverged: bound what feeds the operation |
| `HyperPPFeatureScaling` | The mean of squares in its RMS norm overflows; the row becomes zero, the origin after `expmap_0`. | a row with `‖x‖ > 1.84e19` | as above |
| `HyperboloidHRCBatchNorm`, training mode | A feature whose batch sum of squares overflows equals its bias in every row, and its running variance becomes `inf` for good, so evaluation mode does the same. This starts below the coordinate limit. | `1.84e19 / √N` for `N` rows: 1.15e18 at `N = 256` | as above; a running variance stuck at `inf` is the sign |
| `HyperboloidHRCLayerNorm`, `HyperboloidHRCRMSNorm` | They read only the spatial part, so the infinite time coordinate is dropped; the mean of squares then overflows and the row becomes the bias or the origin. | `‖x_s‖ > 1.84e19` | as above |
| `hyperboloid_residual` with `w_y ≤ 1` | The term `4h²/c` in its normalizer, `h = sinh(√c · d(x, y) / 2)`, overflows and the output is the origin, for example for two points at spatial radius 1.5e19, 120° apart. | `h > √(min(c, 1) · FLT_MAX) / 2`, with `FLT_MAX` the largest float32: 9.2e18 at `c = 1` | as above |
| `hyperboloid_midpoint` with `c > 1` | The normalizer of a widely spread cloud overflows and the output is the origin. For `c ≤ 1` this lies past the coordinate limit. | time coordinates of about `1.84e19 / √c` | as above |
| `HyperboloidFHCNNLinear(normalize=True)` | The output gets spatial part 0 and a finite time coordinate: a finite point off the hyperboloid, whose spatial part gets a zero gradient. | output spatial norm past 1.84e19 | as above |

## Initialization and depth

A too-small init fails silently. The input-Jacobian gain of one layer is about
`g ≈ σ_w · √fan_in` for weights of standard deviation `σ_w`, and a stack of `L` layers
multiplies it to `g^L`. With `g < 1` the input variation shrinks geometrically until float32
rounds it away: the gradients are about 0 from the first step, with no NaN. The distance is not
the cause, since near the origin `Hyperboloid.dist` resolves a spatial gap of 1e-6 in float32. A too-large init
is loud: NaN within a few steps.

A fixed init scale therefore assumes a width. `U(−0.02, 0.02)` gives `g ≈ 0.09` at fan-in 65 and
reaches `g ≈ 1` only near fan-in 7,500. Layers followed by a LayerNorm or BatchNorm tolerate
`g > 1`; unnormalized stacks, common in reinforcement learning, do not. Standard Euclidean inits
(He, Xavier) are too large for most hyperbolic layers. Most defaults scale with fan-in or
fan-out. `HyperboloidFHNNLinear` and `HyperboloidFHNNConv2D` keep their paper's fixed
`U(−0.02, 0.02)`: they set the radius of their output with a sigmoid and rescale the spatial part
to match, so the size of the kernel does not set the size of the output.
[Initialization scales](../nn-layers.md#initialization-scales) lists the
defaults, with the `init` or `init_scale` value that restores each paper's init, where one exists.
