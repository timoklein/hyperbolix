# Derivatives and curvature

Use this page when you take second derivatives, differentiate at special inputs or train the
curvature. A formula that is exact in value can still have a wrong or non-finite derivative at
the origin, at two coincident points, at two points on one ray, or at `c = 0`. Models reach
these inputs through zero-initialized branches, padding with the origin, rows zeroed by a ReLU
and a curvature learned across zero.

## Hyperboloid and proper velocity

`dist`, `sqdist`, `logmap` and `gyro_difference` have correct first and second derivatives,
mixed derivatives in `c` included, at every input: at the origin, at coincident points and on
one ray. `ProperVelocity` computes through them and has the same derivatives. `expmap` has a
correct Hessian at `v = 0` and at tiny tangents.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `dist(x, y, c)` at a coincident pair | The distance has a kink: by convention value, gradient and Hessian are 0, so `dist ** 2` has a zero Hessian. | `y = x` exactly | `sqdist(x, y, c)` for second derivatives |
| stored ambient points trained as free parameters | The raw derivatives depend on which coordinates an operation reads (below); the Riemannian gradient is right. | all ambient coordinates trained, for example under a Euclidean optimizer | a Riemannian optimizer, or `HyperboloidEmbedding(parameterization="spatial")` |
| derivative in `c` of `dist` and `sqdist` at a small curvature | Its relative error grows about as `eps / (c · r · sep)` (see below the table). | float32, `c` below about 1e-3 | keep `c` in the recommended range of 0.1 to 1, or use float64 |
| `dist`, `sqdist`, `lorentzian_sqdist`, `logmap` at a tiny curvature | The value and the gradient are NaN once `c` is subnormal. A pair whose scaled coordinates `√c·x_s` are all tiny has distance 0, as at `c = 1`. | float32 on CPU: NaN for `c` below 1.2e-38; distance 0 at `√c·|x_s|` of 3e-20 | keep the curvature away from 0 |
| any operation at `c = 0` | The hyperboloid has no finite map at `c = 0`. | `c = 0` exactly | do not let a hyperboloid curvature reach 0 |
| `Hyperboloid.hcat`, derivative in `c` at fixed inputs | It is `−1/(2c²t)`, with `t` the rebuilt time coordinate; the papers' spelling gives `(N−1)/(2c²t)` for `N` blocks. | inputs that do not depend on `c` | nothing; the Riemannian gradient is the same |

In float32 the derivative in `c` of `dist` and `sqdist` loses accuracy at a small curvature, on
`Hyperboloid` and on `ProperVelocity`, which lifts its points to the hyperboloid. Both are built
from the product `x₀·y₀·‖w‖²`, in which the time coordinates grow as `1/√c` and `w`, the
difference of the two points' Klein coordinates, shrinks as `√c`. The derivatives in `c` of the
two factors nearly cancel and leave a much smaller true derivative. The relative error grows about
as `eps / (c · r · sep)`, with `r` the norm of the spatial parts and `sep` their separation,
within a factor of 4 while `√c · r` is below 1 (CPU, `r` from 0.037 to 3.7, `sep` from 0.001 to
0.1, median over 16 directions). On an A100,
for fixed spatial parts of norm 0.37 that are 0.01 apart, the relative error of the derivative of
`sqdist` is 4.7e-5 at `c = 1`, 5.4e-3 at `c = 0.01` and 1.2 at `c = 1e-4`; for `dist` it is
3.9e-6, 3.1e-3 and 0.49. Where the points sit near the origin the gradient in `c` is negligible
anyway: a contrastive loss over the squared distances of 256 points at `c = 1`, with coordinates
drawn uniformly from ±1e-3 in 16 dimensions, has `|dL/dc|` below 4e-13, far below Adam's `eps` of
1e-8, and once the coordinates spread to ±0.1 its float32 error is 1.8e-5 (A100).
`LearnableCurvature` with the `"log"` or `"softplus"` parameterization clamps `c` to
`[init_c / 10, 10 · init_c]` by default, so with the recommended `init_c` of 0.1 to 1 the curvature
stays at or above 0.01. Use float64 when a learned curvature goes below about 1e-3.

A network that learns its curvature through `HyperboloidHTCLinear` followed by
`HyperboloidGyroBatchNorm` should run under `jax.default_matmul_precision("highest")` on a GPU.
The linear layer multiplies the time coordinate, about `1/√c` and nearly the same for every
point, and the batch norm subtracts that common part again, so the true derivative of the loss in
`c` is small and the TF32 rounding of the product is large beside it. In a two-layer classifier on
an A100 (16 seeds), the median relative error of that derivative is 1.3 % at `c = 0.1` and 17 %
at `c = 0.01` with JAX's default, and 1.6e-5 and 3.3e-4 with `"highest"`. After 50 Adam steps the
curvature itself had moved as in float64 to within 0.1 % and 0.8 % of its change (median). `PVGyroBatchNorm`
does not have this error, because proper velocity stores no time coordinate.

For stored ambient points, `dist`, `sqdist` and `lorentzian_sqdist` differentiate through
`proj(x, c)`, so the gradient in a stored time coordinate is 0. `logmap`, `gyro_difference` and
`ptransp` read the stored time coordinate: their raw gradient has a component normal to the
manifold, and their derivative in `c` at fixed coordinates has no geometric meaning, because
such a point does not follow the curvature. To train `c`, let the points follow it: layer
outputs and `HyperboloidEmbedding` do, and so does `proj(x, c)` inside the loss.

## Origin maps

`expmap_0`, `logmap_0` and `scalar_mul` of the Poincaré, Klein, proper-velocity, hyperboloid and
stereographic models evaluate their scale factor as a series in `z² = c‖v‖²` below `z² = 1/16` and in closed form above. Every
derivative in `v`, `c` and the scalar of `scalar_mul` is finite and exact at the origin, mixed
and second derivatives in `c` included. At `c = 0` the Poincaré, Klein and proper-velocity maps
return the Euclidean limit, with finite derivatives in `c`; the hyperboloid has none. Just past
the switch, the second derivative in `z²` of the closed forms (`arsinh(z)/z`, `arctan(z)/z`,
also in the Poincaré and stereographic `logmap`) loses float32 accuracy; nothing needs doing.

## Poincaré ball and stereographic model

`expmap` takes short steps as a series with no norm or root, so its first and second
derivatives in `(v, x, c)` are right at `v = 0` and at tiny tangents, and across `c = 0` for
`Stereographic`. `logmap` normalizes no direction, so its derivatives are right at coincident
points and tiny separations, at every `c`.

`sqdist` returns the squared distance as one smooth function: near a coincident pair it is a
series in `c·s²`, with `s² = ‖x − y‖² / ((1 − c‖x‖²)(1 − c‖y‖²))`, and farther apart the square
of `dist`. Its Hessian at a coincident pair is twice the metric, at every `c`, `c = 0` included.
`dist` and `dist_0` take the same kind of series near a coincident pair and near the origin, so
in float32 their derivative in `c` stays within 7.6e-7 of float64, relative, for `|c|` from 1e-6
to 1 (A100; pairs 0.1 and 0.01 apart at radius 0.37, a pair at radius 1e-3, and `dist_0` at radius
0.37 and 1e-3; `Poincare`, `Klein` and `Stereographic` at both signs of `c`).
`Klein.sqdist` and `HalfSpace.sqdist` are built the same way, `Euclidean.sqdist` is
`‖x − y‖²`, and `ProductManifold.sqdist` is the sum of its factors' `sqdist`. On `Poincare`,
`Stereographic` (both signs of `c`) and `Klein`, the first and second derivatives of `sqdist`,
`logmap`, `ptransp`, `gyro_difference` and `addition`, and of `dist` away from a coincident
pair, mixed derivatives in `c` included, are right at the origin, at coincident pairs, on one ray and at equal radii. The tests place
these pairs near scaled radius 1 (the partner at about 1.3, in `Klein` 1.85), and pair the origin
with one point at scaled radius 4 (2 in `Klein` and on the sphere).

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `dist(x, y, c)` at a coincident pair, on `Poincare`, `Stereographic` and `Klein` | The distance has a kink, so `dist ** 2` has a zero Hessian. | `y = x` exactly | `sqdist(x, y, c)` for second derivatives |
| Jacobian of `Poincare.expmap` in the tangent, below the ceiling | The relative error is of the order of `eps · λ_x`, with `λ_x` the conformal factor at the base point; for long steps `eps · sinh(θ) / 2`, with `θ` the scaled step length. | float32, median 7.8e-5 to 9.6e-5 at `a = 10` | float64 for far base points |
| gradients at points on the `proj` cap: `Poincare.expmap` and `Klein.expmap` in the base point, `Poincare.addition` in `y`, `Klein.addition` with one capped point | Some float32 gradients are wrong, from the rounding of the capped inputs. | relative error up to 1.0 (1.3 for `Klein.addition`) | keep points below the ceiling: float64, or the hyperboloid |
| derivative in `c` of `dist_0` at a capped point | The cap is a relative margin, so `∂d_0/∂c = −atanh(1 − eps^0.75) / c^1.5`. | | nothing |
| `Stereographic.logmap`, mixed derivative `∂²/∂c∂y` of far pairs | It loses accuracy as `eps · e^(2a) / 16`. | float32, by this law: 1.2e-3 at `a = 6`, 6.6e-2 at `a = 8` | float64 for curvature second derivatives of far pairs |
| `Stereographic.addition` with `c < 0`, second derivatives near the spherical pole | A small operand next to a far one gives poor float32 second derivatives. | Hessian in `y`: 23 % off at `‖x‖ = 10^3`, NaN or wrong by orders of magnitude at `10^6` | none in float32 |

## Hyperplane scores, midpoints and the half-space

The Poincaré++ score has an exact Hessian, and an exact mixed derivative in `c` and `v`, at
`v = 0`. The Busemann score of a tangent input, in the four Busemann layers with
`input_space="tangent"`, is a series near `v = 0`, so its Hessian there is right too.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| Poincaré++ layers, an input exactly on a hyperplane far out (`m` as in [Limits by layer](limits-by-layer.md#tangent-inputs-and-large-scores-on-the-poincare-ball)) | Reverse-over-reverse second derivatives (`jax.grad` of `jax.grad`) become non-finite; float32 first derivatives and forward-over-reverse ones (`jax.jacfwd` of `jax.grad`) hold out longer. | reverse-over-reverse from `m ≈ 24` (float32), 232 (float64); float32 first and forward-over-reverse: 1e-3 off at `m = 40`, wrong from `m ≈ 44` | forward-over-reverse |
| `hyperboloid_midpoint(centroid_form="gemm")`, the default centroid of the attention layers | On a far tight cluster, where the normalizer floor binds, the second derivative in the weights is lost. | float32, `a = 10`: median error 345; none systematic at `a = 8` | `centroid_form="variance"` for second derivatives through such a cluster |
| `poincare_weighted_midpoint(centroid_form="gemm")` | Rows that take the floor lose the derivatives of the spread term. | float64: mixed second derivative in `c` and the points off by about 0.7, in a narrow window of spread | `centroid_form="variance"` (the default) |
| `HalfSpace`, an exactly vertical upward step: `expmap_0`, `gyro_difference` | The value is right, but the float32 Jacobian is not finite; a step 1e-6 off the vertical has a finite one. | float32, steps from about 33 (reverse mode) or 47 (forward mode); float64 finite to 80 | float64 for long vertical steps |

## A distance with a positive floor

`Hyperboloid.dist(x, y, c, smoothed=True)` and `Hyperboloid.dist_0(x, c, smoothed=True)` add a
strictly positive floor, so coincident points get the floor and a well-defined gradient; use it
when a later `1 / dist` or `log(dist)` would divide by zero. The floor is
`2 · asinh(10 · eps) / √c` for `dist` and `asinh(20 · eps) / √c` for `dist_0`: about
`2.4e-6 / √c` in float32 and `4.4e-15 / √c` in float64. The default, `smoothed=False`, is
exactly 0 at coincidence and at the origin.

## Norms in your own code

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `jnp.linalg.norm` at the zero vector | Its gradient is NaN. | `v = 0` | `safe_norm` (full float32 range) or, on hot per-sample paths, `safe_sqrt(jnp.sum(v**2))`, which overflows past a coordinate of 1.84e19 and flushes below 1.1e-19 |
| a norm used as a divisor inside `jnp.where` | A floor under the square root still leaves `sqrt'(0) = inf` on the untaken branch, and `0 × inf` is NaN in the gradient. | the zero vector | floor around the root: `floor_at(safe_sqrt(jnp.sum(x**2)), MIN_NORM)` |
| `sinh(t) / t` with a floored `t` | Flooring only the denominator gives 0 at `t = 0` instead of 1. | `t = 0` | floor `t` itself |
| derivative of `math_utils.tanh` in its tail | It loses accuracy, of the same order as `jnp.tanh`'s. | float32, `|x|` from 4 | nothing |

`safe_norm` and `safe_sqrt` live in `hyperbolix.utils.math_utils`. Both return 0 with a zero
gradient at the zero vector and pass a non-finite input through as `inf`.

## Curvature near zero

`Stereographic` covers negative, zero and positive curvature. Its distances, origin maps,
`expmap` and `logmap` evaluate a series in the signed curvature near zero, so their derivatives in
`c` are smooth across `c = 0`. Only `geodesic` and `geodesic_unit` still switch their `tan_κ` and `tan_κ^{-1}` to a
degree-5 Taylor series where `|c| · ‖x‖² < 0.01`, so points at extreme radii keep the closed form.
There the values stay accurate and the curvature gets a gradient of the right sign at exactly
`c = 0`, but the derivative in the curvature degrades.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `Stereographic.geodesic` and `geodesic_unit` near `c = 0` | The derivative in `c` degrades. | `|c| < 1e-5` (float32), `|c| < 1e-9` (float64) | `Stereographic(dtype=jnp.float64)` when a signed curvature is trained and may cross zero |

## Learnable curvature

Learn the curvature with `LearnableCurvature`. Its clamp lets through only gradients that point
back inside, whereas `jnp.clip` has a zero gradient past its bound, so a curvature clipped by
hand stops moving. Without `c_max`, a runaway `"log"` curvature overflows to `inf` once its raw
parameter passes 88.72 (float32), so the loss turns NaN instead of the curvature freezing. The
parameterization `"identity"` is the only one that reaches `c = 0`, which the hyperboloid cannot
take. The bounds of each parameterization are in
[Choosing a parameterization](../manifolds.md#choosing-a-parameterization).
