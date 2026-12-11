# Limits by manifold

Each model of hyperbolic space stores a point in different coordinates, and the coordinates
decide how far from the origin a point can lie before rounding destroys it. This page lists,
for each model, where its operations stop and what to do there.

Radii are given as the scaled radius `a = √c · d(0, x)`: the distance to the origin in units of
the curvature radius. A limit stated in `a` holds for every curvature `c`. `eps` is the machine
epsilon of the dtype (1.2e-7 for float32, 2.2e-16 for float64).

## How far each model reaches

<!-- --8<-- [start:reach] -->
| Model | float32 | float64 | What sets the limit |
|---|---|---|---|
| `Hyperboloid` | no fixed radius: the error grows with `a` (first row of the [Hyperboloid](limits-by-manifold.md#hyperboloid) table); coordinates overflow at `a ≈ 45` | overflow at `a ≈ 356` | the rounding of the stored point, `eps · sinh(a) / √c` |
| `ProperVelocity` | as `Hyperboloid` | as `Hyperboloid` | its operations run on the hyperboloid, and the conversion is exact |
| `Poincare` | `a = 12.65` | `a = 27.73` | beyond it a point cannot be told from the boundary |
| `Stereographic`, `c > 0` | as `Poincare` | as `Poincare` | the same coordinates |
| `Klein` | `a = 6.32`; the error is already 1e-3 at `a = 6` | `a = 13.86` | half the ball's radius, and an error that grows as `e^(2a)` |
| `HalfSpace` | pair distances up to 88.7 | up to 709.8 | the float range; accuracy depends on the distance to the vertical axis |

If your points need a larger radius than a model reaches in float32, instantiate the manifold
in float64 (`Poincare(dtype=jnp.float64)`, with `jax_enable_x64`), or move to the hyperboloid
or the proper-velocity model, which have no ceiling.
<!-- --8<-- [end:reach] -->

## Hyperboloid

Below the limits in this table, `dist`, `sqdist`, `logmap`, `expmap`, `ptransp`,
`tangent_inner`, `tangent_norm`, `busemann` and `gyro_difference` lose no digits to
cancellation, also for two far points that lie close together.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| any operation on a stored point | The point itself is rounded when it is stored. A displacement below `eps · sinh(a) / √c` is lost, and no formula recovers it. | float32: a distance of 1 between two points at the same radius in different directions is off by a median 5e-4 at `a = 12` and about 7e-2 at `a = 16.6` | float64 for points this far out |
| your own formula with `minkowski_inner(x, y)` | It subtracts two huge numbers. Every digit of the result is noise. | `√c · (d(0,x) + d(0,y) − d(x,y))` above 15.9 (float32) or 36.0 (float64) | build it from `dist`, `logmap`, `ptransp`, `gyro_difference` or `busemann` |
| `addition(neg(x), y)` for far `x ≈ y` | The error is `eps · cosh²(a) / √c`, however close the two points are. | float32: 0.9 to 2.6 at `a = 9` | `gyro_difference(x, y, c)` |
| `tangent_proj`, `egrad2rgrad` on an arbitrary ambient vector | They lose digits at large radius. The lost digits were never in the vector, so no formula does better. | large `a` | pass a vector that is tangent already: the output of `logmap` or `ptransp` |
| `dist`: gradient with respect to a far point | The value is right and the gradient is wrong, on CPU with jax 0.9; jax 0.12 does not show it. | float32, `c = 1`: off by 0.5 to 4 % at `a = 43`, wrong at 44 | keep points below `a ≈ 42`, or use float64 |
| `busemann`: gradient at a far stored point | The value is right and the gradient underflows, on CPU with jax 0.9; jax 0.12 does not show it. | float32: `a ≈ 29.8` at `c = 1` | in the Busemann layers, pass tangent vectors (`input_space="tangent"`) |
| `proj`, `dist_0` | The time coordinate, or the distance, becomes `inf`. | `a ≈ 45` (float32), 356 (float64) | a model that gets here has diverged: bound what feeds the layer |
| `logmap_0` | The result becomes `inf`. | `a ≈ 89` (float32), 710 (float64) | as above |
| `expmap_0(v, c)` with `‖v‖ > 1.84e19` | It returns the origin, with no error. | float32 | as above |
| `dist_0` when every coordinate is tiny | It returns 0 with a zero gradient, on CPU. | float32, all coordinates below 1.1e-19 | `logmap_0`, or `ProperVelocity.dist_0` |
| `hyperboloid_midpoint` with negative weights | Not supported. A row of all-zero weights returns the origin. | | use non-negative weights |

To build a point that lies exactly on the sheet, compute it from its spatial part with
`spatial_to_hyperboloid`. A NaN or `inf` in a coordinate or in `c` stays NaN or `inf` in the
result: the library does not replace it with a finite number, so a diverged model shows.

## Proper velocity

Every operation converts to the hyperboloid, computes there and converts back, and the
conversion is exact. The table above therefore holds for `ProperVelocity` too, with one
difference: `ProperVelocity.dist_0` stays correct when every coordinate is below 1.1e-19.
`dist(x, x)` and `logmap(x, x)` are exactly zero with a finite gradient.

## Poincaré ball

Below the ceiling, `dist`, `logmap`, `addition`, `expmap` and `ptransp` lose no digits near
the boundary. `addition`, `expmap` and the layers already project their result, so no extra
`proj` call is needed after them.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| storing a point: `proj`, `expmap_0` | A point beyond the ceiling is stored at the ceiling. Radii 14 and 20 give the same point, and `logmap_0(expmap_0(v))` returns the ceiling instead of `v`. | `a = 12.65` (float32), 27.73 (float64), at every `c` | float64, or the hyperboloid |
| the conformal factor `λ(x) = 2 / (1 − c‖x‖²)` | It grows as `e^a / 2`, and every gradient is scaled by it. `proj` caps it. | cap 1.6e5 (float32), 5.5e11 (float64) | for larger radii change the model; do not shrink the margin of `proj` |
| `expmap` from a far base point | A long step does not saturate. The error that remains is the rounding of the base point. | float32: 6.6e-4 relative at `a = 10` | float64 for far base points |
| `expmap` that ends at the ceiling | The result can lie a few `eps` outside the bound that `proj` enforces. | float32 | call `proj` if the point must satisfy the bound exactly |
| `proj(x, c)` with `‖x‖ > 1.84e19` | It returns the origin, with a zero gradient and no error. | float32 | a model that gets here has diverged |
| `dist_0`, and `dist` to the origin, when every coordinate is tiny | They return 0 with a zero gradient, on CPU. | float32, all coordinates below 1.1e-19 | none on the ball; `ProperVelocity.dist_0` is correct at such radii |

## Stereographic

For `c > 0` the model is the Poincaré ball and the table above holds. `geodesic(t, x, y, c)`
stores a point at distance `t · d(x, y)` from `x`, which float32 caps at the ceiling;
`t = 1/2` is always inside it.

For `c < 0` the model is a sphere. It has no boundary, but one point that the coordinates
cannot represent: the antipode of the origin.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| `logmap(y, x, c)` with `y` the antipode of `x` | NaN: the map has no value there. | exactly antipodal | none needed next to it: 0.01 rad short of the antipode the float32 error is at most 5.7e-5 |
| `dist` of a nearly antipodal pair | The distance saturates at `π / √|c|` and its gradient vanishes. | approaching antipodal | do not optimize through nearly antipodal pairs |

## Klein

`dist`, `logmap`, `ptransp` and `gyro_difference` lose no digits to cancellation, and their
error does not depend on how close the two points are.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| any two-point operation | The error is `eps · cosh²(a)`. | float32: 1e-5 at `a = 4`, 1e-3 at `a = 6` | `Klein(dtype=jnp.float64)`, or the hyperboloid |
| mapping points in: `poincare_to_klein`, `hyperboloid_to_klein`, `pv_to_klein` | The maps do not project. A far point is then read at a smaller radius than its own. | beyond `a ≈ 6.67` (float32), 14.21 (float64) | call `Klein.proj` on the mapped points |
| `expmap(v, x, c)` with `‖v‖ > 1.84e19` | It returns the base point, with no error. | float32 | a model that gets here has diverged |

## Half-space

`dist` and `logmap` are computed from the exact difference of the two points and keep small
separations. `ptransp` preserves the length of the transported vector.

| Operation | What happens | From where | What to do |
|---|---|---|---|
| any operation on a stored point | The rounding of a stored point grows with its distance `δ` from the vertical axis through `e_n / √c`, not with its height: about `0.2 · eps · cosh(√c · δ) / √c`. | grows with `δ` | float64 for points far from the axis |
| `dist` of a far pair | `inf`; `logmap`, `ptransp` and `gyro_difference` return `inf` or NaN. | `√c · d` above 88.72 (float32), 709.78 (float64) | this is the float range |
| `expmap` with an exactly vertical upward step | The height becomes `inf` and the other coordinates NaN. | step longer than 87.34 (float32), 708.40 (float64) | this is the float range |
| a step taken as `x + v` | It leaves the half-space for large downward steps. | 33 % of random steps of length 3 | `retraction(v, x, c)` |
| the isometry maps from and to the half-space | None of them projects its result. | far points | call `proj` of the target model on the mapped points |

## Projection and membership checks

The library applies `proj` wherever its own operations need it. Call it yourself only on points
you build: raw parameters, data loaded from disk, ambient vectors made by hand.

`is_in_manifold` and `is_in_tangent_space` use the tolerance `sqrt(eps)` when `atol` is `None`:
3.45e-4 in float32 and 1.49e-8 in float64. A value you pass is used as given. On the
hyperboloid a point on the sheet passes the default at every radius. `ProperVelocity`,
`HalfSpace` and `Euclidean` have no constraint to relax: they accept `atol` and ignore it.
