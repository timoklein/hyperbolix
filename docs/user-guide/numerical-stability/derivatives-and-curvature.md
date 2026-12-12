# Derivatives and curvature

A formula that is exact in value can still have a wrong or non-finite derivative at a few
special inputs: the origin, two coincident points, two points on one ray, and `c = 0`. Models
reach these inputs in practice, through zero-initialized branches, padding with the origin,
rows zeroed by a ReLU, and a curvature learned across zero. This page says which derivatives
hold there, where they stop, and how to train the curvature.

## Hyperboloid and proper velocity

`dist`, `sqdist`, `logmap` and `gyro_difference` have correct first and second derivatives,
mixed derivatives in `c` included, at every input: at the origin, at coincident points and on
one ray. `ProperVelocity` computes through them and has the same derivatives. `expmap` has a
correct Hessian at `v = 0` and at tiny tangents.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `dist(x, y, c)` at a coincident pair | By convention the value, the gradient and the Hessian are 0: the distance has a kink there. `dist(x, y, c) ** 2` therefore has a zero Hessian at coincidence. | `y = x` exactly | for second derivatives of a squared distance, use `sqdist(x, y, c)` |
| stored ambient points, for example an embedding table that a Euclidean optimizer updates | `dist`, `sqdist` and `lorentzian_sqdist` rebuild each time coordinate from the spatial part. The gradient in a stored time coordinate is therefore 0, and every derivative is the one through `proj(x, c)`. `logmap`, `gyro_difference` and `ptransp` read the stored time coordinate. Their raw gradient has a component normal to the manifold, and their derivative in `c` with the stored coordinates held fixed has no geometric meaning, because such a point does not follow the curvature. The Riemannian gradient is right for all of them. | all ambient coordinates trained as free parameters | a Riemannian optimizer, or `HyperboloidEmbedding(parameterization="spatial")`. To train `c`, let the points follow it: layer outputs and `HyperboloidEmbedding` do, and so does `proj(x, c)` inside the loss |
| derivative in `c` of a distance at a small curvature | Its relative error is about `eps / c`, with `eps` the machine epsilon: about 1e-3 at `c = 1e-4` in float32. The derivatives in the points stay accurate. | float32, `c` below about 1e-3 | keep the curvature in the recommended range of 0.1 to 1, or use float64 |
| `dist`, `sqdist`, `lorentzian_sqdist` and `logmap` at a tiny curvature, one point near the origin | The value and the gradient are NaN. | float32: `c` below 2e-13 when every spatial coordinate of the point is below 2e-13, and a much smaller `c` for points farther out | keep the curvature away from 0 |
| any operation at `c = 0` | The hyperboloid has no finite map at `c = 0`. | `c = 0` exactly | do not let a hyperboloid curvature reach 0; only `LearnableCurvature(parameterization="identity")` can reach it |
| `Hyperboloid.hcat`, derivative in `c` with the input points held fixed | The time coordinate is rebuilt from the spatial part, so its derivative in `c` is `−1/(2c²t)`, with `t` the time coordinate; the papers' spelling gives `(N−1)/(2c²t)` for `N` blocks. The Riemannian gradient is the same. | inputs that do not depend on the trained `c` | nothing |

## Origin maps

`expmap_0`, `logmap_0` and `scalar_mul` of the Poincaré, Klein, proper-velocity, hyperboloid and
stereographic models evaluate their scale factor as a series in `z² = c‖v‖²` below
`z² = 1/16` and in closed form above. Every derivative in `v`, `c` and the scalar `r` of `scalar_mul` is finite and exact at
the origin, the mixed and second derivatives in `c` included. Below the switch the float32
values lie within 0.7 to 1.8 `eps` of float64.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| origin maps at `c = 0` | The Poincaré, Klein and proper-velocity maps return the Euclidean limit, with finite derivatives in `c`. The hyperboloid has none. | `c = 0` exactly | see the hyperboloid table |
| the closed forms just past the switch (`arsinh(z)/z`, `arctan(z)/z`, used by the Poincaré and stereographic `logmap` and the origin maps) | The second derivative in `z²` loses float32 accuracy. | float32, `z²` just above 1/16: 1.8e-4 relative (2.3e-7 just below) | nothing |

## Poincaré ball and stereographic model

`expmap` takes short steps as a series with no norm or root: every first and second derivative
in `(v, x, c)` is finite and right at `v = 0` and at tiny tangents, and across `c = 0` for
`Stereographic`. `logmap` normalizes no direction, so its first and second derivatives are
finite and right at coincident points and tiny separations, at every `c`.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| Jacobian of `Poincare.expmap` in the tangent, below the ceiling | The relative error is of the order of `eps · λ_x`, with `λ_x` the conformal factor at the base point; for long steps `eps · sinh(θ) / 2`, with `θ` the scaled step length. | float32, median 7.8e-5 to 9.6e-5 at `a = 10`, 2.8e-4 to 6.3e-4 at 12 | float64 for far base points |
| gradients at points on the `proj` cap: `Poincare.expmap` and `Klein.expmap` in the base point, `Poincare.addition` in `y`, `Klein.addition` with one capped point | Some float32 gradients are wrong, from the rounding of the capped inputs, not from the formula. | relative error up to 1.0 (1.3 for `Klein.addition`) | keep points below the ceiling: float64, or the hyperboloid |
| derivative in `c` of `dist_0` at a capped point | The cap is a relative margin, so `∂d_0/∂c = −atanh(1 − eps^0.75) / c^1.5`. | −13.86 (float64, `c = 1`) | nothing |
| `Stereographic.logmap`, mixed derivative `∂²/∂c∂y` of far pairs | It loses accuracy as `eps / B² ≈ eps · e^(2a) / 16`, with `B = 1 − c‖y‖²`, from the rounding of `‖y‖²`. | float32, by this law: 1.2e-3 at `a = 6`, 6.6e-2 at `a = 8` | float64 for curvature second derivatives of far pairs |
| `Stereographic.addition` with `c < 0`, second derivatives near the spherical pole | A small operand next to a far one reaches a form whose float32 second derivatives are poor. | Hessian of `x ⊕ y` in `y`: 23 % off at `‖x‖ = 10^3`, NaN or wrong by orders of magnitude at `‖x‖ = 10^6` | none in float32 |

## Hyperplane scores, midpoints and the half-space

The Poincaré++ score has an exact Hessian, and an exact mixed derivative in `c` and `v`, at
`v = 0`.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| Poincaré++ layers, an input exactly on a hyperplane far out (`m` as in [Limits by layer](limits-by-layer.md#tangent-inputs-and-large-scores-on-the-poincare-ball)) | Reverse-over-reverse second derivatives (`jax.grad` of `jax.grad`, `jax.jacrev` of `jax.grad`) become non-finite. Float32 first derivatives and forward-over-reverse second derivatives (`jax.jacfwd` of `jax.grad`) hold out longer. | reverse-over-reverse from `m ≈ 24` (float32), 232 (float64); float32 first and forward-over-reverse: 1e-3 off at `m = 40`, wrong from `m ≈ 44` | forward-over-reverse |
| `hyperboloid_midpoint(centroid_form="gemm")`, the default centroid of the attention layers | Where the normalizer floor binds, on a far tight cluster, the second derivative in the weights is lost. | float32, `a = 10`: median error 345; no systematic change at `a = 8` | `centroid_form="variance"` for second derivatives through a far, tight cluster |
| `poincare_weighted_midpoint(centroid_form="gemm")` | Rows that take the floor lose the derivatives of the spread term. In float64 the floor binds only in a narrow window of angular spread; there the mixed second derivative in `c` and the points is off. | float64: mixed second derivative off by about 0.7 | `centroid_form="variance"` (the default) wherever second derivatives in the points matter |
| `HalfSpace`, an exactly vertical upward step: `expmap_0`, `gyro_difference` on a vertical pair | The value is right, but the float32 Jacobian is not finite. A step 1e-6 off the vertical has a finite Jacobian. | float32, step length from about 33 in reverse mode, and in forward mode from 44 (jax 0.9) or 47 (jax 0.12); float64 finite up to 80 | float64 for long vertical steps |

## A distance with a positive floor

`Hyperboloid.dist(x, y, c, smoothed=True)` and `Hyperboloid.dist_0(x, c, smoothed=True)` add a
strictly positive floor, so coincident points return the floor with a well-defined gradient. Use
it when a later `1 / dist` or `log(dist)` would otherwise divide by zero. The floor is
`2 · asinh(10 · eps) / √c` for `dist` and `asinh(20 · eps) / √c` for `dist_0`: about
`2.4e-6 / √c` in float32 and `4.4e-15 / √c` in float64. The default, `smoothed=False`, is
exactly 0 at coincidence and at the origin. `smoothed` is a Python bool and stays static under
`jax.jit`.

## Norms in your own code

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `jnp.linalg.norm` at the zero vector | Its gradient is NaN. `safe_norm` and `safe_sqrt(jnp.sum(v**2))` (`hyperbolix.utils.math_utils`) return 0 with a zero gradient, and pass a non-finite input through as `inf`. | `v = 0` | `safe_norm` for the full float32 exponent range (it scales by the largest entry first); `safe_sqrt(jnp.sum(v**2))` on hot per-sample paths, which overflows past a coordinate of 1.84e19 and flushes below 1.1e-19 |
| a norm used as a divisor inside `jnp.where` | Flooring under the square root still leaves `sqrt'(0) = inf` on the branch `where` does not take, and `0 × inf` is NaN in the gradient. | the zero vector | floor around the square root: `floor_at(safe_sqrt(jnp.sum(x**2)), MIN_NORM)` |
| `sinh(t) / t` with a floored `t` | Flooring only the denominator makes the ratio 0 at `t = 0` instead of 1. | `t = 0` | floor `t` itself |
| derivative of `math_utils.tanh` in its tail | Off by up to 9e-3 relative for `|x|` in [4, 6) and up to 9e-2 in [6, 7.15), the same order as `jnp.tanh`. | float32 | nothing |

## Curvature near zero

`Stereographic` covers negative, zero and positive curvature. Near `c = 0` every closed form
becomes `0/0`, so its `tan_κ` and `tan_κ^{-1}` switch to a degree-5 Taylor series. The values
stay accurate there; the derivative in the curvature is what degrades. At exactly `c = 0` the
curvature gets a gradient of the right sign. Float32 is fine at a fixed curvature with
`|c| ≳ 1e-4` and moderate radii.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `Stereographic` near `c = 0` | The Taylor series replaces the closed forms, but only where `|c| · ‖x‖² < 0.01`: points at extreme radii keep the closed form. The values stay accurate; the derivative in `c` degrades. | `|c| < 1e-5` (float32), `|c| < 1e-9` (float64) | `Stereographic(dtype=jnp.float64)` when a signed curvature is trained and may cross zero |
| derivative in `c`, all points close to the origin, for example at initialization with a learnable curvature (`Stereographic` above the Taylor branch, and `Poincare`) | Its relative error is up to about `3 · eps / u`, with `u = |c| · ‖x‖²`. It matters only while every point sits that close to the origin. | float32: 0.3 at `u = 1e-6`, 3e-3 at `u = 1e-4` | float64 while all points sit near the origin |

## Learnable curvature

`LearnableCurvature` keeps the curvature inside a clamp whose backward pass lets through only
gradients that point back inside. `jnp.clip` has a zero gradient past its bound, so a curvature
clipped by hand stops moving. With the default parameterization `"log"`, the bounds are
`[init_c / 10, init_c · 10]`. The parameterization `"identity"` is signed, with the clamp
`[−10, 10]`; it includes 0 on purpose, since a curvature that crosses zero passes from
hyperbolic through flat to spherical geometry. It is the only parameterization that reaches
`c = 0`, which the hyperboloid cannot take (first table).
