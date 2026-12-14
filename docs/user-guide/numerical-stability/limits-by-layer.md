# Limits by layer

Use this page when a layer, an attention block or a head loses accuracy, to find where its limit
lies and which option or input moves it. A layer inherits the limits of the manifold it computes
on ([Limits by manifold](limits-by-manifold.md)). This page lists only what a layer adds: a
quantity it forms that cancels in float32, a sum that overflows, and the options that move the
limit. Radii are scaled radii `a = √c · d(0, x)`, the distance to the origin in units of the
curvature radius, and `eps` is the machine epsilon of the dtype ([Numerical stability](index.md)).

## Attention

In `HyperboloidFullAttention` and `HyperboloidMLA`, queries, keys and values lie on the
hyperboloid. The score of a query at scaled radius `a_q` and a key at `a_k` comes from a matrix
product of Minkowski terms of size `cosh(a_q) · cosh(a_k) / c`, and no spelling of that product
avoids the cancellation. One score is off by about `eps · cosh(a_q) · cosh(a_k) / (c · τ)`, with
`τ` the temperature. The centroid that aggregates the values has a limit of its own.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| attention scores | The score error exceeds the spread the softmax must resolve: weights wrong but finite. | float32, `a ≈ 8`; score error 0.26 at `a = 8` (`c = 1`, `τ = 1`) | normalize the input, a smaller `c`, or `score_dtype=jnp.float64` |
| value centroid, `centroid_form="gemm"` (the default) | The error grows as `eps · cosh²(a)`, even when the scores are accurate. | float32, values past `a ≈ 6`; median error 0.18 at `a = 10` | `centroid_form="variance"`: at most 1.1e-6 there |

The cheapest remedies for the scores are a `HyperboloidGyroRMSNorm` in front of the layer or a
smaller `c`. Otherwise, `score_dtype=jnp.float64` rebuilds both time coordinates in float64 from
the spatial parts, forms the scores there and casts them back before the softmax. The largest
attention-weight error at `a = 8` then falls from 0.21 to 3.4e-5; what remains is the rounding of
the stored spatial parts. Float64 scores need `jax_enable_x64`, without which the cast returns
float32 with a JAX warning. They do not cover the value centroid, so pair them with
`centroid_form="variance"`.

The default centroid, `"gemm"`, is one matrix product and the cheaper form. A floor at the
normalizer's exact lower bound removes the rows whose normalizer rounds to zero or below, for
non-negative weights and `c > 0` only; the other rows keep the error. `"variance"` is more exact
and costs more compute and compile time.

`HyperboloidMLA` also takes `score_precision` for the score products on GPUs and `score_dtype`
for bfloat16 training ([Precision on GPUs](precision-on-gpus.md)).

## Hyperplane heads and layers

The MLR heads `HyperboloidFHCNNMLR`, `HyperboloidFGGMLR`, `PVMLR`, `PoincarePPMLR` and
`PoincareVQMLR` score an input by its signed distance to a hyperplane. The same expression sits
in `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, `PVLinear`, `PVConv2D`, the Poincaré++
layers and the FGG product `x @ V` (`HyperboloidFGGLinear`, `HyperboloidFGGConv2D`,
`HyperboloidFGGMLR`). A hyperplane far from the origin costs as many digits as an input far from
the origin. Near a hyperplane the float32 error of `A`, the `asinh` argument of the score
written for a unit normal, is about

`eps · e^(a + |ρ|) / 4`,

with `a` the input's scaled radius and `ρ` the hyperplane's *scaled offset*: `√c · r` for the
hyperboloid and PV heads, `2√c · r` for the Poincaré++ layers, and `−√c · b / ‖w‖` for the FGG
product, whose hyperplane has its foot at scaled distance `ρ` along the kernel column `w`. The
logit error is this error times `‖z‖ / √c` for the hyperboloid and PV heads, `2‖z‖ / √c` for the
Poincaré++ heads and `‖w‖ / √c` for `HyperboloidFGGMLR`, with `z` the hyperplane's normal.
`PoincareGaneaMLR` cancels in the same way: its float32 error near a hyperplane also grows with
the hyperplane's distance from the origin. The numbers in this section were measured on the
hyperboloid head, except where the text names another head.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| logit of an input near a hyperplane | It is off by the error above. | float32: 1e-4 at `a + |ρ| ≈ 8.1`, 1e-3 at 10.4, 1e-2 at 12.7 | `score_form="combined"`, a smaller `a + |ρ|`, or a float64 head |
| gradient of that logit in the input | Its relative error is about `|tanh δ|` times the logit error. | offset 2, `a = 10`: largest relative error 3.4e-3 to 6.6e-3 | as above |
| logit of an input far from every hyperplane | The `asinh` of the score compresses the error. | 99.9 % of logits within 1.1e-4 at every `a ≤ 14` and offset ≤ 8 | nothing |

In the gradient row, `δ` is the input's scaled signed distance to the hyperplane. Exactly on the
hyperplane the gradient error is far smaller, so a check made only there understates it. Without
`score_form`, keep `a + |ρ|` below the value for the accuracy you need: bound the radius of the
trunk and weight-decay the head's bias.

### The combined score form

`score_form="combined"` regroups the score so that the offset no longer multiplies the error of an
input near its hyperplane. The heads `HyperboloidFHCNNMLR`, `HyperboloidFGGMLR`, `PVMLR`,
`PoincarePPMLR` and `PoincareVQMLR` take it, and so do `Hyperboloid.compute_mlr`,
`ProperVelocity.compute_mlr` and `Poincare.compute_mlr_pp`; the default is `"direct"`. Use
`"combined"` for a float32 head whose inputs reach a large `a + |ρ|`, and for a bfloat16
`HyperboloidFHCNNMLR`; its cost as a head is on the
[Regression](../../api-reference/nn-layers/regression.md) page. The table gives the
largest logit error near a hyperplane on an A100; the direct form's values vary by about 40 %
between runs and seeds.

| Head | Setting | `"direct"` | `"combined"` |
|---|---|---|---|
| `HyperboloidFHCNNMLR` | float32, `a = 10`, `ρ = 4` | 0.149 | below 1e-4 |
| `HyperboloidFHCNNMLR` | bfloat16, `a = 4`, `ρ = 2` | 0.86 | 0.032 |
| `PVMLR` | float32, `a = 10`, `ρ = 4` | 0.15 | 8.0e-5 |
| `HyperboloidFGGMLR` | float32, `a = 10`, `ρ = 4` | 0.30 | 4.1e-4 |
| `PoincarePPMLR`, ball input | float32, `a = 10`, `ρ = 4` | 0.13 | 6.3e-4 |
| `PoincarePPMLR`, tangent input | float32, `a = 10`, `ρ = 4` | 0.14 | 7.6e-5 |

The gain grows with the offset. It is small up to `|ρ| ≈ 1`, and below `|ρ| ≈ 0.5` the two forms
are about equal, with the combined form's largest error up to 1.5 times the direct form's in
some settings. A hyperboloid input must lie on the hyperboloid of the `c` passed at call time; a
PV point is unconstrained. A Poincaré ball input still limits the gain: the float32 evaluation of
the conformal factor keeps an error that grows as `e^a`, as the direct form's does at offset 0.
A tangent input to `PoincarePPMLR`, and the input of `PoincareVQMLR`, avoid that limit, because
no ball point is formed.

Only these heads and methods take `score_form`. `PoincareGaneaMLR` does not, and the Busemann
heads have no hyperplane offset to split off. The stacked hyperplane layers
(`HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, the PV, FGG and Poincaré++ linear and
convolution layers) keep the direct form, because inside a stack the combined form costs several
times as much. Their score error follows the law above: in float32 it reaches the values of the
first table, and in bfloat16 it passes 0.1 near `a + |ρ| ≈ 4` and 1 near `a + |ρ| ≈ 6`. To stay
below these, bound the radius of what feeds them and weight-decay their bias.

### A float64 head on a float32 trunk

A head computes in its `dtype`, but the offset multiplies the rounding of a stored float32 time
coordinate by `sinh |ρ|`. Enable x64, build the head with `dtype=jnp.float64`, and pass it the
input with its time coordinate rebuilt in float64 from the spatial part,
`spatial_to_hyperboloid(x[..., 1:].astype(jnp.float64), c)`. At `a = 10`, `ρ = 2`, in 32
dimensions, the largest error is then 2e-4, against 8e-3 to 1.6e-2 in float32.

## Tangent inputs and large scores on the Poincaré ball

The Poincaré++ layers (`PoincarePPLinear`, `PoincarePPMLR`, `PoincarePPConv2D`, `PoincareVQMLR`)
compute each large factor of the score in log space, so scores stay accurate far past the
overflow of float32's `sinh`. A non-finite score gives a NaN output row.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| tangent input (see below) | No ball point is formed, so the ball's ceiling does not bind. | tangent norm `t = √c · ‖v‖ ≈ 6.32` (float32) | feed tangent vectors when the inputs may pass the ceiling |
| large scores of wide layers | Only the float32 rounding of the input's projection on the normal remains. | width 2,048: median error 4e-8 of the largest score; up to 3e-3 almost on a hyperplane | nothing |
| an input exactly on a hyperplane, far out | The score is about `eps · e^m` instead of 0. | 8e-4 at `m = 10`, 0.3 at `m = 15` (`‖z‖ = c = 1`) | nothing |

The layers that take a tangent input are `PoincarePPMLR`, `PoincarePPLinear` and the four
Busemann layers with `input_space="tangent"`, and `PoincarePPConv2D`. They score the tangent
vector `v` in closed form, so past the ceiling their scores keep growing and the convolution's
tangent output is not capped. `PoincarePPLinear` returns a ball point, so its output still stops
at the ceiling. At `t = 8`, float32 matches float64 to about 1e-5 (`PoincarePPMLR`) and below
5e-7 (`PoincarePPConv2D`, `PoincareBusemannMLR`).

For an input on a hyperplane, `m = max(T − 20, 0) + max(|d| − 20, 0)`, with `T` the input's
scaled radius and `d` the hyperplane's scaled offset. For `m > m_0`, with `m_0` = 16.6 in float32
and 36.7 in float64, the score equals `2‖z‖ · (m − m_0) / √c`, about the score of an input one
rounding step from the hyperplane.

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
| gradient at a far point, `input_space="manifold"` | Accurate until the point overflows; with jax 0.9 on CPU the input gradient degrades earlier. | jax 0.9.1 on CPU: `a ≈ 40` (MLR head), 43 (linear layer) | with jax 0.9, `input_space="tangent"` |
| input off the sheet of the call's `c` | The gradient in the ambient input and in `c` differs from 1.7's; along the sheet it is the same. | any input built with another `c`, or moved off the sheet | build inputs with the call's `c` (`proj(x, c)`, `spatial_to_hyperboloid`) |
| tangent input, `ω` aligned with its direction | The score depends on a misalignment times `sinh t`, which float32 cannot resolve. | `ω` within float32 rounding of the direction: `√c · B` off by 0.1 to 3 at `t = 20` | nothing |
| `Hyperboloid.busemann(x, v, c)` near the origin | The value is accurate to an absolute `eps`, not a relative one; the gradient stays right. | radius 1e-8 along `v`: float32 returns 0 for −1e-8 | nothing |

With jax 0.12.1, on CPU and on an A100, the float32 gradient of `HyperboloidBusemannLinear` and
`HyperboloidBusemannMLR` at a far point stays within 2e-6 of float64, for random class
directions, up to the overflow of the point itself: between `a = 45` and 46 at `c = 1`, and at
44.5 at `c = 0.3`. Under jax 0.9.1 the kernel gradients stay accurate too; `input_space="tangent"`
avoids the input-gradient loss because it scores without forming the point. The Poincaré Busemann
layers never get there, because the ball caps a stored point at 12.65. The off-sheet difference
comes from the sheet constraint in the chord form: the two gradients differ by a multiple of the
constraint's gradient. With a tangent input and random `ω`, outputs and gradients stay within
1.2e-6 of float64 from `t = 1` to 50.

`Hyperboloid.busemann(x, v, c)` takes a unit vector `v`, so normalize learned directions before
the call. A far manifold input aligned with a class direction needs nothing in float32; in
bfloat16 the chord form loses more at exact alignment
([Precision on GPUs](precision-on-gpus.md#bfloat16)).

## Ganea head

`PoincareGaneaMLR` forms its score from two pinned matrix products. An exactly zero kernel row
scores 0 and keeps its gradient, so a zero-initialized or pruned row can still train.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| inputs close to a far class base point `p` | A small factor near `p` cancels; the error grows as `eps · λ_p²`. | float32, `p` at 7.5: the error is as large as the scores | float64, which is unaffected |

Here `λ_p` is the conformal factor at `p`. For inputs at distance 0.1 from `p`, the score error is
7e-3 of their largest score with `p` at 5 and 1.1 with `p` at 7.5, where the input gradient is off
by 8e-2 of its largest entry.

## Midpoints, residuals and batch statistics

`hyperboloid_residual` and `hyperboloid_midpoint(centroid_form="variance")` avoid the literal
Minkowski cancellation. They sit behind `HyperboloidResidual`, `HyperboloidPositionalEncoding`,
the head averaging of `HyperboloidFullAttention`, the batch mean of `HyperboloidGyroBatchNorm`
and `PVGyroBatchNorm`, the hyperboloid Fréchet mean and the centroid of `HyperboloidMoE`.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `hyperboloid_residual`, `hyperboloid_midpoint(centroid_form="variance")` | Float32 rounds away the difference `x − y` of two far points sharing a direction. | spatial norm 1e4 (`c = 0.1`, `x ≈ y`): about 2e-5 on the value, 6e-4 on the gradient | float64 for such points |
| `hyperboloid_residual` with a negative weight | A spacelike combination gives NaN rather than a wrong point. | | use non-negative weights |
| `poincare_weighted_midpoint`, batch mean of `PoincareBatchNorm2D` | Accurate; no Klein ceiling, the right radial derivative. | float32: a 64-point cluster at `a = 7` lies 1.3e-4 from the float64 mean (1.0e-3 at `a = 9`) | nothing |
| `poincare_weighted_midpoint(centroid_form="gemm")` | The normalizer cancels far out. | largest error at `a = 10`: 1.8, against 2.2e-3 for `"variance"` | `"variance"` (the default) |
| `poincare_weighted_midpoint`, `PoincareVQEmbedding` under `jax.vmap` | Temporary memory grows with the mapped size. | | budget temporary memory by the mapped size |
| `HyperboloidGyroBatchNorm`, `PVGyroBatchNorm` | Points off the sheet of the call's `c` give a different variance. | 32 points at `a = 9`: output error 4e-3 | pass points on the sheet of the call's `c` |

`poincare_weighted_midpoint` computes the Lorentz centroid of the lifted points, in a form with
only non-negative terms. A row of total weight exactly 0 returns the origin; a positive total
weight down to 1e-30 still gives the midpoint. The default `centroid_form="variance"` builds an
`(N, M, C)` tensor for `N` weight rows over `M` points of dimension `C`, in row blocks above 2^24
elements. `"gemm"` builds none, and its floor repairs the median error, not the tail. Keep
`"variance"` for tight groups past `a ≈ 8` and wherever second derivatives in the points matter.
No library layer calls the midpoint with more than one weight row.

Under `jax.vmap`, `poincare_weighted_midpoint` and the nearest-code search of
`PoincareVQEmbedding` choose their block size per call, and `vmap` runs the block of every mapped
instance in the same step. The code search is one dense computation up to 2^28 query-code pairs
(1 GiB in float32) and runs in row blocks above that.

`HyperboloidGyroBatchNorm` and `PVGyroBatchNorm` centre the batch with `gyro_difference` and read
the variance and the rescaled radius from the spatial part of the centred point, with no trailing
`proj`. A time coordinate built at another curvature than the call's `c` therefore changes the
variance.

## Convolutions and flattening

| Operation | What happens | From where | What to do |
|---|---|---|---|
| flattening a hyperboloid feature map | `reshape` treats time coordinates as features; `Hyperboloid.hcat` inflates the radius by about `√(H' · W')`. | every flatten | `hyperboloid_flatten2d` |
| width after `hyperboloid_flatten2d` | The ambient dimension grows from `A` per pixel to `H' · W' · (A − 1) + 1`. | | size the head for the flattened width |
| `Hyperboloid.hcat`, `Hyperboloid.log_radius_concat` | They rebuild the time coordinate from the spatial part, as `proj` does. | `hcat` within about 1 `eps`; `log_radius_concat` at most 2.2 `eps` | nothing |
| window-sum convolutions (below) | Equal to building patches, up to rounding relative to the largest entry. | outputs within 5e-7, gradients within 4.1e-6 | nothing |

`hyperboloid_flatten2d` reshapes the grid and applies LogCat (`Hyperboloid.log_radius_concat`),
which shrinks each of the `N` blocks by about `1/√N` before it rebuilds the time coordinate. A
4 × 4 map of ambient dimension 9 flattens to `in_dim = 129`. `hyperboloid_avg_pool2d` keeps `A`
but discards the spatial layout.

The spelling of `hcat` in Qu & Zou (2022) and Bdeir et al. (2024) has the same value but cancels
near the origin. For wide blocks far out `hcat` is within 3 `eps`; the bound of
`log_radius_concat` holds for up to 64 blocks of up to 16 coordinates.

`HyperboloidFHCNNConv2D`, `HyperboloidFHNNConv2D` (dropout inactive), `HyperboloidFGGConv2D` and
`HyperboloidILNNConv2D` compute the time coordinate of each patch from window sums of squared
spatial norms instead of building patches. Small entries can differ more than the table's bounds,
up to 2.4e-3 in the outputs and 0.25 in the gradients. A non-finite input time coordinate still
makes every output that reads it NaN. In bfloat16 and float16 the window sums run in float32 and
are rounded once. The activation of `HyperboloidFHNNConv2D` must act elementwise; the
constructor raises `ValueError` otherwise.

## Wrapped normal and HoroPCA

`horo_projection` preserves every Busemann coordinate, so it has the accuracy of `busemann`.
`HoroPCA` centres its data with `gyro_difference`: at `a = 8` the largest error of the centred
points is 3.7e-4.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `wrapped_normal_hyperboloid.log_prob`, gradient in a far mean | The value holds; the stored float32 points limit the gradient. | sample 0.5 from the mean, across its ray: about 5e-3 at `a = 12`, 0.3 at 16, 1 at 20 | none in float32 |
| the same, near the float32 coordinate limit | The value holds; with jax 0.9 the ambient gradient is off by a factor of about 45. | `a ≈ 44` (float32, `c = 1`) | keep the mean well inside the limit |

Float64 arithmetic on the same stored points does no better, because the error comes from their
float32 storage. With the sample at scaled radius 1 the ambient gradient stays accurate, but
converting it to a Riemannian gradient at the far mean loses all digits past the storage floor.
Jax 0.12 does not show the error at `a ≈ 44`, and with the sample at scaled radius 1 the ambient
gradient stays within about 1e-5 of float64 through `a = 40`. Past the limit, `expmap_0` gives
the mean an infinite time coordinate and the result is NaN.

## Inputs past the float32 coordinate limit

A float32 coordinate cannot pass 1.84e19, because its square overflows; on the hyperboloid this
is `a ≈ 45` at `c = 1`. Only a model that has already diverged gets there. Most layers then
return NaN, which is the intended signal. The sites below return a finite value instead, so a
sudden collapse of a layer's output to the origin, to zero or to its bias means divergence. The
remedy is always to bound the radius of what feeds the layer.

| Operation | What happens | From where |
|---|---|---|
| `HyperboloidPLFCLinear`, `HyperboloidILNNConv2D`, `HyperboloidBusemannLinear` | They pass the infinite time coordinate on: the loss is NaN at that minibatch. | a spatial part past 1.84e19 |
| `spatial_to_hyperboloid` (in `HyperboloidHTCLinear`), `HyperboloidFHCNNLinear` | The time coordinate is `inf`, with no NaN. `HyperboloidFGGLinear` gives a NaN or `inf` output. | a coordinate past 1.84e19 |
| `Poincare.expmap(v, x, c)` | A finite point: the capped Möbius double of `x`, or the origin when `x` is the origin. | `‖v‖ > 1.84e19` |
| `HyperPPFeatureScaling` | The mean of squares in its RMS norm overflows; the row becomes zero, the origin after `expmap_0`. | a row with `‖x‖ > 1.84e19` |
| `HyperboloidHRCBatchNorm`, training mode | A feature whose batch sum of squares overflows equals its bias in every row. | below the limit: `1.84e19 / √N` for `N` rows, 1.15e18 at `N = 256` |
| `HyperboloidHRCLayerNorm`, `HyperboloidHRCRMSNorm` | They drop the infinite time coordinate; the mean of squares overflows; the row becomes the bias or the origin. | `‖x_s‖ > 1.84e19` |
| `hyperboloid_residual` with `w_y ≤ 1` | The term `4h²/c` of its normalizer overflows; the output is the origin. | `h > √(min(c, 1) · FLT_MAX) / 2`: 9.2e18 at `c = 1` |
| `hyperboloid_midpoint` with `c > 1` | The normalizer of a widely spread cloud overflows; the output is the origin. | time coordinates of about `1.84e19 / √c` |
| `HyperboloidFHCNNLinear(normalize=True)` | Spatial part 0 and a finite time coordinate, off the hyperboloid; the spatial part gets a zero gradient. | output spatial norm past 1.84e19 |

For the first site, monitor `dist_0` at the layer's input. In `HyperboloidHRCBatchNorm` the
running variance of the overflowing feature becomes `inf` for good, so evaluation mode does the
same; a running variance stuck at `inf` is the sign. In `hyperboloid_residual`,
`h = sinh(√c · d(x, y) / 2)` and `FLT_MAX` is the largest float32; two points at spatial radius
1.5e19, 120° apart, pass it. For `hyperboloid_midpoint` with `c ≤ 1` the overflow lies past the
coordinate limit.

## Initialization and depth

A too-small init fails silently. The input-Jacobian gain of one layer is about
`g ≈ σ_w · √fan_in` for weights of standard deviation `σ_w`, and a stack of `L` layers
multiplies it to `g^L`. With `g < 1` the input variation shrinks geometrically until float32
rounds it away: the gradients are about 0 from the first step, with no NaN. The distance is not
the cause, since near the origin `Hyperboloid.dist` resolves a spatial gap of 1e-6 in float32. A
too-large init is loud: NaN within a few steps.

A fixed init scale therefore assumes a width. `U(−0.02, 0.02)` gives `g ≈ 0.09` at fan-in 65 and
reaches `g ≈ 1` only near fan-in 7,500. Layers followed by a LayerNorm or BatchNorm tolerate
`g > 1`; unnormalized stacks, common in reinforcement learning, do not. Standard Euclidean inits
(He, Xavier) are too large for most hyperbolic layers. Most defaults scale with fan-in or
fan-out. `HyperboloidFHNNLinear` and `HyperboloidFHNNConv2D` keep their paper's fixed
`U(−0.02, 0.02)`: they set the radius of their output with a sigmoid and rescale the spatial part
to match, so the size of the kernel does not set the size of the output.
[Initialization scales](../nn-layers.md#initialization-scales) lists the defaults, with the
`init` or `init_scale` value that restores each paper's init, where one exists.
