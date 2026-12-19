# Limits by manifold

Use this page to find where an operation on one model of hyperbolic space stops being accurate,
and what to do there. Radii are scaled radii `a = √c · d(0, x)`, and `eps` is the machine
epsilon of the dtype ([Numerical stability](index.md)).

## How far each model reaches

<!-- --8<-- [start:reach] -->
| Model | float32 | float64 | What sets the limit |
|---|---|---|---|
| `Hyperboloid` | no fixed radius: the error grows with `a` ([Hyperboloid](limits-by-manifold.md#hyperboloid)); coordinates overflow at `a ≈ 45` | overflow at `a ≈ 356` | the rounding of the stored point, `eps · sinh(a) / √c` |
| `ProperVelocity` | as `Hyperboloid`, but `dist` and `sqdist` stay finite up to `a ≈ 88` | as `Hyperboloid` | its operations run on the hyperboloid, and the conversion is exact |
| `Poincare` | `a = 12.65` | `a = 27.73` | beyond it a point cannot be told from the boundary |
| `Stereographic`, `c > 0` | as `Poincare` | as `Poincare` | the same coordinates |
| `Klein` | `a = 6.32` | `a = 13.86` | half the ball's radius, and an error that grows as `e^(2a)` |
| `HalfSpace` | pair distances up to 88.7 | up to 709.8 | the float range; accuracy depends on the distance to the vertical axis |

If your points need a larger radius than a model reaches in float32, instantiate the manifold
in float64 (`Poincare(dtype=jnp.float64)`, with `jax_enable_x64`), or move to the hyperboloid
or the proper-velocity model, which have no ceiling.
<!-- --8<-- [end:reach] -->

## Hyperboloid

Below these limits, `dist`, `sqdist`, `logmap`, `expmap`, `ptransp`, `tangent_inner`,
`tangent_norm`, `busemann` and `gyro_difference` lose no digits to cancellation, also for two far
points that lie close together. The one exception is `ptransp` between two points whose geodesic
passes closer to the origin than the base point, the `ptransp` row below.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| any operation on a stored point | Storing rounds the point: a displacement below `eps · sinh(a) / √c` is lost, and no formula recovers it. | float32: a distance of 1 between two points at the same radius in different directions is off by a median 4e-4 at `a = 12` and a few percent at `a = 16.6` | float64 for points this far out |
| your own formula with `minkowski_inner(x, y)` | It subtracts two huge numbers; every digit of the result is noise. | `√c · (d(0,x) + d(0,y) − d(x,y))` above 15.9 (float32) or 36.0 (float64) | build it from `dist`, `logmap`, `ptransp`, `gyro_difference` or `busemann` |
| `addition(neg(x), y)` for far `x ≈ y` | The error is `eps · cosh²(a) / √c`, however close the two points are. | float32: 0.9 to 2.6 at `a = 9` | `gyro_difference(x, y, c)` |
| `ptransp(v, x, y)` with `y` much closer to the origin than `x`, or two far points at a wide angle | The part of `v` along `x`'s direction cancels: the error is of order `eps · cosh(a)` relative to `‖v‖`, `a` the larger scaled radius. Short steps and radially outward transports are not affected. | float32, `c = 1`, A100: 1.2e-3 from `a = 10` to the origin, 1.7e-2 from `a = 12`; 4.1e-3 between two points at `a = 10`, 90° apart | float64 for long transports between far points |
| `tangent_proj`, `egrad2rgrad` on an arbitrary ambient vector | They lose digits at large radius; the digits were never in the vector, so no formula does better. | large `a` | pass a vector that is tangent already: the output of `logmap` or `ptransp` |
| `proj`, `dist_0` | The time coordinate, or the distance, becomes `inf`. | `a ≈ 45` (float32), 356 (float64) | a model that gets here has diverged: bound what feeds the layer |
| `logmap_0` | The result becomes `inf`. | `a ≈ 89` (float32), 710 (float64) | as above |
| `expmap_0(v, c)` with `‖v‖ > 1.84e19` | The time coordinate becomes `inf`. | float32 | as above |
| `dist_0` when every coordinate is tiny | It returns 0 with a zero gradient, on CPU. | float32, all coordinates below 1.1e-19 | `logmap_0`, or `ProperVelocity.dist_0` |
| `dist(x, y)` for two points closer than about `2e-19 / √c`, or up to `√d` times that when the difference is spread over `d` coordinates | On CPU the distance can be lost: from a tiny point to the origin it is 0 with a zero gradient. On a GPU it is inexact. | float32; float64 below about `3e-154 / √c` | float64 |
| `hyperboloid_midpoint` with negative weights | Not supported. A row whose weighted sum has no midpoint, which only negative weights make, returns NaN. A row of all-zero weights returns the origin. | | use non-negative weights |

To build a point that lies exactly on the sheet, compute it from its spatial part with
`spatial_to_hyperboloid`. A NaN or `inf` in a coordinate or in `c` stays NaN or `inf` in the
result, so a diverged model shows. A point away from the origin on the lower sheet, with
`x₀ < 0`, gives NaN in `logmap`, `ptransp` and `gyro_difference`, and a point whose time
coordinate is 0 maps to NaN in Klein.

## Proper velocity

Every operation converts to the hyperboloid, computes there and converts back, and the
conversion is exact. The hyperboloid table therefore holds for `ProperVelocity` too, except that
`ProperVelocity.dist_0` stays correct when every coordinate is below 1.1e-19. `dist(x, x)`,
`sqdist(x, x)` and `logmap(x, x)` are exactly zero with a finite gradient.

## Poincaré ball

Below the ceiling, `dist`, `sqdist`, `logmap`, `addition`, `expmap` and `ptransp` lose no digits near
the boundary. `addition`, `expmap` and the layers already project their result.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| storing a point: `proj`, `expmap_0` | A point beyond the ceiling is stored at the ceiling, so `logmap_0(expmap_0(v))` returns the ceiling. | `a = 12.65` (float32), 27.73 (float64), at every `c` | float64, or the hyperboloid |
| the conformal factor `λ(x) = 2 / (1 − c‖x‖²)` | It grows as `e^a / 2` and scales every gradient. `proj` caps it. | cap 1.6e5 (float32), 5.5e11 (float64) | for larger radii change the model; do not shrink the margin of `proj` |
| `expmap` from a far base point | A long step does not saturate; the rounding of the base point remains. | float32: 6.6e-4 relative at `a = 10` | float64 for far base points |
| `expmap` that ends at the ceiling | The result can lie a few `eps` outside the bound that `proj` enforces. | float32 | call `proj` if the point must satisfy the bound exactly |
| `proj(x, c)` with `‖x‖ > 1.84e19` | It returns the origin, with a zero gradient and no error. | float32 | a model that gets here has diverged |
| `dist_0`, and `dist` to the origin, when every coordinate is tiny | They return 0 with a zero gradient, on CPU. | float32, all coordinates below 1.1e-19 | none on the ball; `ProperVelocity.dist_0` is correct at such radii |

All three ball models, `Poincare`, `Stereographic` with `c > 0` and `Klein`, read a point that
was never projected at its own radius, even past the cap. Raw parameters, points stored while a
learned `c` grows and points mapped in from another model are such points. A point on the
boundary is infinitely far from every other point, and the distance between a point outside the
ball and one inside is NaN. Two points that are both outside the ball give a finite distance that
means nothing, and no check catches it, so project the points you build
([Projection and membership checks](#projection-and-membership-checks)).

## Stereographic

For `c > 0` the model is the Poincaré ball and the table above holds. `geodesic(t, x, y, c)`
stores a point at distance `t · d(x, y)` from `x`, which float32 caps at the ceiling; `t = 1/2`
is always inside it. For `c < 0` the model is a sphere, with one point the coordinates cannot
represent: the antipode of the origin. `antipode` returns it as `inf` in every coordinate, which
`dist_0` reads at `π / √|c|`.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `logmap(y, x, c)` with `y` the antipode of `x` | NaN: the map has no value there. | exactly antipodal | none needed 0.01 rad short of it |
| `dist` and `sqdist` of a nearly antipodal pair | The distance saturates at `π / √|c|` and its gradient vanishes. | approaching antipodal | do not optimize through nearly antipodal pairs |

## Klein

`dist`, `sqdist`, `logmap`, `ptransp` and `gyro_difference` lose no digits to cancellation, and their
error does not depend on how close the two points are.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| any two-point operation | The error is `eps · cosh²(a)`. | float32: 1e-5 at `a = 4`, 1e-3 at `a = 6` | `Klein(dtype=jnp.float64)`, or the hyperboloid |
| mapping points in: `poincare_to_klein`, `hyperboloid_to_klein`, `pv_to_klein` | The maps do not project. A point past the cap is read at its own radius, with the error of the row above, until its gap `1 − c‖x‖²` rounds to 0 or below; it then gives `inf` or NaN. | past the cap, `a = 6.32` (float32), 13.86 (float64); `inf` or NaN for some directions from `a ≈ 8.5` (float32) | call `Klein.proj` on the mapped points |
| `expmap(v, x, c)` with `‖v‖ > 1.84e19` | It returns NaN. | float32 | a model that gets here has diverged |

Where the gap rounds away depends on the model the points come from and on the dimension. For
points mapped from the hyperboloid in float32 at `c = 1` (CPU, dimensions 3 and 8), the
median error of `dist_0` is 0.011 at `a = 7`, 0.038 at `a = 8` and 0.24 at `a = 8.7`, and the
share of directions that give `inf` or NaN is 1.0 % and 0.4 % at `a = 8.5`, 45 % and 48 % at
`a = 9` and 88 % and 92 % at `a = 9.5`.

## Half-space

`dist` and `logmap` are computed from the exact difference of the two points and keep small
separations. `ptransp` preserves the length of the transported vector.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| any operation on a stored point | The rounding grows with the point's distance `δ` from the vertical axis through `e_n / √c`, not with its height: about `0.2 · eps · cosh(√c · δ) / √c`. | grows with `δ` | float64 for points far from the axis |
| `dist` of a far pair | `inf`; `logmap`, `ptransp` and `gyro_difference` return `inf` or NaN. | `√c · d` above 88.72 (float32), 709.78 (float64) | this is the float range |
| `expmap` with an exactly vertical upward step | The height becomes `inf` and the other coordinates NaN. | step longer than 87.34 (float32), 708.40 (float64) | this is the float range |
| a step taken as `x + v` | It leaves the half-space for large downward steps. | large downward steps | `retraction(v, x, c)` |
| `retraction(v, x, c)` or `expmap` with a long downward step | The factor that scales the height underflows: the height becomes 0, the boundary at infinity, and `dist` to the result is NaN. | a factor below `e^(−87.3)` (float32, on CPU) or `e^(−708.4)` (float64) | this is the float range |
| the isometry maps from and to the half-space | None of them projects its result. | far points | call `proj` of the target model on the mapped points |

## Projection and membership checks

The library applies `proj` wherever its own operations need it. Call it yourself only on points
you build: raw parameters, data loaded from disk, ambient vectors made by hand, and points mapped
in from another model.

`is_in_manifold` and `is_in_tangent_space` use the tolerance `sqrt(eps)` when `atol` is `None`
(3.45e-4 in float32, 1.49e-8 in float64) and a value you pass as given. On the hyperboloid a
point on the sheet passes the default at every radius. `ProperVelocity`, `HalfSpace` and
`Euclidean` have no constraint to relax: they accept `atol` and ignore it.
