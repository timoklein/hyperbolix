# Manifolds API

A manifold class holds the operations of one geometry: distances, the exponential and
logarithmic maps, parallel transport and the gyrovector operations. This page lists the
classes, says what is particular to each one, and gives every signature. Which model suits a
task is answered in [Choosing a manifold](../user-guide/manifolds.md#choosing-a-manifold).

## The manifold classes

| Class | Model | A point is |
|---|---|---|
| `Euclidean` | flat space, as a baseline | any vector of $\mathbb{R}^n$ |
| `Poincare` | Poincaré ball: a conformal model of hyperbolic space | a vector inside the ball $\lVert x\rVert < 1/\sqrt{c}$ |
| `Hyperboloid` | hyperboloid (Lorentz) model, with Minkowski geometry | `d + 1` coordinates, the time coordinate first |
| `ProperVelocity` | proper-velocity model: hyperbolic space in unconstrained coordinates (Chen et al. 2026) | any vector of $\mathbb{R}^n$ |
| `Stereographic` | κ-stereographic model: hyperbolic, Euclidean and spherical geometry under one signed curvature (Bachmann et al. 2020) | a ball point for `c > 0`, any vector otherwise |
| `Klein` | Beltrami–Klein ball: geodesics are straight chords, and the gyrovector operations are Einstein's (Mao et al. 2024; Zhang et al. 2026) | a vector inside the same ball as `Poincare` |
| `HalfSpace` | Poincaré upper half-space | a vector whose last coordinate, the height, is positive |
| `ProductManifold` | product of several of the classes above, each with its own curvature (Gu et al. 2019) | the concatenation of one point per factor |

## Conventions

All eight classes satisfy the `Manifold` protocol and follow the same conventions.

A method works on a single point: it maps arrays of shape `(dim,)` to a scalar or to an array
of shape `(dim,)`. Batch a method with `jax.vmap`. The exceptions are `proj_batch`,
`embed_spatial_0` and `conformal_factor`, which accept any leading batch axes. Every method can
be compiled with `jax.jit`.

A manifold is instantiated with a dtype, and every method casts its arguments to that dtype.
The default is float32. `dtype=jnp.float64` needs `jax_enable_x64`.

A manifold stores no curvature. Every method takes the curvature `c` as a required positional
argument. `Euclidean` takes it too and ignores it, so that all classes have the same
signatures. The hyperbolic models take `c > 0`, which means sectional curvature `-c`; only
`Stereographic` also accepts `c = 0` and `c < 0`. Choose a starting curvature between `0.1`
and `1.0`; the best value depends on the problem.

A curvature passed as a `jax.Array` is differentiable. To train the curvature, put a
`LearnableCurvature` module on your model and pass its output as `c`. Its `parameterization`
decides the sign of `c` and the default clamp:

| `parameterization` | Sign of `c` | Default clamp |
|---|---|---|
| `"softplus"`, `"log"` | positive | `[init_c/10, init_c·10]` |
| `"identity"` | signed | `[-10, 10]` |

## The `Manifold` protocol

The protocol types `c` as `ScalarCurvature`, which is `float | jax.Array`. Every single
manifold takes such a scalar: `Poincare`, `Hyperboloid`, `ProperVelocity`, `Klein`,
`HalfSpace`, `Stereographic` and `Euclidean`. `ProductManifold` takes a sequence with one
scalar per factor. Its methods are typed with `Curvature`, the union
`ScalarCurvature | Sequence[ScalarCurvature]`.

::: hyperbolix.manifolds.protocol.Manifold
    options:
      show_source: true
      heading_level: 3

The two curvature types are exported from `hyperbolix.manifolds`:

::: hyperbolix.manifolds.protocol.ScalarCurvature
    options:
      heading_level: 3

::: hyperbolix.manifolds.protocol.Curvature
    options:
      heading_level: 3

## Euclidean

Flat space, in which every operation is the Euclidean one. Each method takes the positional
`c` that the `Manifold` protocol requires and ignores its value.

::: hyperbolix.manifolds.euclidean.Euclidean
    options:
      show_source: true
      heading_level: 3

## Poincaré ball

The Poincaré ball model with the Möbius operations.

`Poincare.dist(x, y, c)` computes the distance in a form with `asinh` that loses no digits to
cancellation:

$$d(x, y) = \frac{2}{\sqrt{c}}\operatorname{arcsinh}\!\left(\frac{\sqrt{c}\,\lVert x-y\rVert}{\sqrt{(1-c\lVert x\rVert^2)(1-c\lVert y\rVert^2)}}\right)$$

It is accurate up to the ceiling of the ball, the radius beyond which a stored point cannot be
told from the boundary. See
[Poincaré ball limits](../user-guide/numerical-stability/limits-by-manifold.md#poincare-ball).

`busemann(x, v, c)` returns the point-to-horosphere coordinate $B^v(x)$ in closed form, for a
unit ideal direction $v\in\mathbb{S}^{n-1}$ (Chen et al. 2026, "Hyperbolic Busemann Neural
Networks"). It is the counterpart for horospheres of the point-to-hyperplane scores
`compute_mlr` and `compute_mlr_pp`. `v` must have unit norm; the method does not
normalize it. On the ball $\mathbb{P}^n$ and on the hyperboloid $\mathbb{L}^n$, where a point
has the time coordinate $x_t$ and the spatial part $x_s$, the coordinate is

$$\mathbb{P}^n:\ B^v(x) = \tfrac{1}{\sqrt c}\log\!\frac{\lVert v-\sqrt c\,x\rVert^2}{1-c\lVert x\rVert^2}
\qquad\quad \mathbb{L}^n:\ B^v(x) = \tfrac{1}{\sqrt c}\log\!\big(\sqrt c\,(x_t-\langle x_s,v\rangle)\big)$$

The coordinate does not depend on the model: `Poincare.busemann` and `Hyperboloid.busemann`
agree under `poincare_to_hyperboloid`, and $B^v(\text{origin})=0$. `Hyperboloid.busemann`
computes $x_t-\langle x_s,v\rangle$ in chord form, as
$1/(c\,(x_t+R)) + (R/2)\,\lVert x_s/R - v\rVert^2$ with $R=\lVert x_s\rVert$: two non-negative
terms, which do not cancel for a far point whose direction is close to $v$. The form uses the
sheet constraint, so `x` must lie on the hyperboloid of the `c` passed. The layers
`PoincareBusemannLinear`, `PoincareBusemannMLR`, `HyperboloidBusemannLinear` and
`HyperboloidBusemannMLR` are built on it.

!!! note "Differs from the reference"
    `Poincare.proj` clips the norm to `(1 - eps**0.75) / sqrt(c)`, a relative margin of `6.4e-6` in float32 and `1.8e-12` in float64, where geoopt and HGCN leave `4e-3` and `1e-5`, so a point can lie closer to the boundary than in those libraries. HELM's copy of the `PoincareMLR` of van Spengler et al. writes the conformal factor as `2·(1 - c‖x‖²)`, which is wrong; `compute_mlr_pp` uses `2 / (1 - c‖x‖²)`, the factor of HNN++, so its logits differ from HELM's. No argument restores the margin of geoopt and HGCN or the factor of HELM.

::: hyperbolix.manifolds.poincare.Poincare
    options:
      show_source: true
      heading_level: 3

## Stereographic

`Stereographic` is one manifold of constant curvature that covers hyperbolic, Euclidean and
spherical geometry through a signed curvature `c` (Bachmann et al. 2020). It extends the
Poincaré ball across zero curvature with the functions $\tan_\kappa$ and $\tan_\kappa^{-1}$,
which generalize the tangent and its inverse to every curvature. A network can therefore learn
the sign of the curvature from data.

The other manifolds require $c > 0$. `Stereographic` takes a signed `c`, and the sectional
curvature is $-c$:

| `c` | Sectional curvature | Geometry |
|---|---|---|
| $> 0$ | $< 0$ | hyperbolic: the geometry of `Poincare` at curvature `c` |
| $= 0$ | $0$ | Euclidean, with a factor of 2 (see below) |
| $< 0$ | $> 0$ | spherical: the stereographic projection of the sphere |

!!! note "Differs from the reference"
    `Stereographic` takes `c = -κ` (`c > 0` hyperbolic, `c < 0` spherical), the opposite sign to Bachmann et al. (2020) and geoopt, so that `Stereographic` matches `Poincare` for `c > 0`. Pass `-κ` as `c` to match the paper or geoopt.

For `c > 0` most operations return the same bits as `Poincare`. `dist`, `dist_0`, `logmap`,
`expmap`, `expmap_0`, `logmap_0` and `scalar_mul` agree with `Poincare` only to rounding.

The Euclidean limit carries a factor of 2 in distances and norms. The conformal factor is
$\lambda^\kappa_x = 2/(1 - c\lVert x\rVert^2)$, so $\lambda^\kappa_0 = 2$ and the metric at
$c = 0$ is $4\cdot I$, not $I$. As $c \to 0$, `addition`, `expmap` and `logmap` reduce to the
plain Euclidean $x{+}y$, $x{+}v$ and $y{-}x$, but `dist` $\to 2\lVert x-y\rVert$ and
`tangent_norm` $\to 2\lVert v\rVert$ (Bachmann et al. 2020, Thm. 3). This matches `Poincare`,
whose `dist_0` $\to 2\lVert x\rVert$. The separate `Euclidean` manifold has the metric $I$, so its
`dist` does not carry the factor. Use `Euclidean` for flat geometry without the factor, and
`Stereographic` at $c=0$ only as the continuous limit of the curved family.

The Möbius operations are differentiable in `c` across $c=0$. Their common denominator is
computed in one form for $c > 0$ and in another for $c \le 0$. At $c=0$ both forms have the
value and the derivative in `c` of the plain polynomial, also when an operand is zero. How
accurate this derivative is near zero is described in
[Curvature near zero](../user-guide/numerical-stability/derivatives-and-curvature.md#curvature-near-zero).

Beyond the `Manifold` protocol, `Stereographic` provides `conformal_factor`, `gyration`,
`geodesic`, `geodesic_unit` and `antipode`. The $\kappa$-GCN layers of Bachmann et al. and
their building blocks (`mobius_matvec`, the weighted gyromidpoint, `dist2plane`, `sproj`,
`inv_sproj`) are not included. To train a signed curvature, use
`LearnableCurvature(parameterization="identity")`, whose default clamp is symmetric around
zero; the parameterizations `"softplus"` and `"log"` stay positive. Bachmann et al. recommend
double precision: `Stereographic(dtype=jnp.float64)`.

::: hyperbolix.manifolds.stereographic.Stereographic
    options:
      show_source: true
      heading_level: 3

## Hyperboloid

The hyperboloid (Lorentz) model with Minkowski geometry.

`Hyperboloid.dist(x, y, c, *, smoothed=False)` and `Hyperboloid.dist_0(x, c, *, smoothed=False)`
take a keyword-only flag `smoothed`. It must be a static Python `bool`: any other value, a
tracer included, raises `TypeError`.

| `smoothed` | What `dist` and `dist_0` return |
|---|---|
| `False` (default) | `dist` returns the hyperbolic-haversine distance, which loses no digits to cancellation. `dist_0` returns `arcsinh(√c·‖x_s‖)/√c`, read off the spatial part `x_s` with no domain clamp. |
| `True` | The same distance with a strictly positive floor, `arcsinh(20·eps)/√c`, added in quadrature. The gradient then stays smooth at coincident points and at the origin. |

There are two squared distances. `sqdist(x, y, c)` returns the squared geodesic distance
$d(x, y)^2$. `lorentzian_sqdist(x, y, c)` returns the squared Lorentzian distance
$d_L^2(x, y) = -2/c - 2\langle x, y\rangle_L$ (Law et al. 2019), with
$\langle\cdot,\cdot\rangle_L$ the Minkowski inner product. It is evaluated without
cancellation as $(4/c)\sinh^2(\theta/2)$, where `θ = √c · d(x, y)`. See
[A distance with a positive floor](../user-guide/numerical-stability/derivatives-and-curvature.md#a-distance-with-a-positive-floor)
and [Hyperboloid limits](../user-guide/numerical-stability/limits-by-manifold.md#hyperboloid).

`Hyperboloid` also has the operations that the convolutional layers need:

| Method | What it computes |
|---|---|
| `lorentz_boost` | a Lorentz boost |
| `hcat` | the Lorentz direct concatenation of several points into one |
| `log_radius_concat` | a concatenation of $N$ points of dimension $d$ that preserves the log-radius, through the shrink factor $\exp(\tfrac{1}{2}(\psi(d/2) - \psi(Nd/2)))$ with $\psi$ the digamma function (Shi et al. 2026, Sec. 4.3) |

`compute_mlr(x, z, r, c, *, eps=1e-15, score_form="direct")` scores a batch of points against
hyperplanes with normals `z` and offsets `r`; `HyperboloidFHCNNMLR` is built on it.
`score_form` is a static choice of how the score is computed. The default, `"direct"`, is
unchanged; near a hyperplane its float32 or bfloat16 score loses accuracy as `e^(a + |ρ|)`
grows, with `a` the point's scaled radius and `ρ = √c · r` the scaled offset. `"combined"`
regroups the score so that the offset no longer multiplies this error. The combined score alone
takes up to several times as long as the direct one; as a classification head it costs a few
percent of a training step. It needs `x` on the hyperboloid of the `c` passed.
`ProperVelocity.compute_mlr` and `Poincare.compute_mlr_pp` take the same `score_form`. On the
ball the combined form still loses accuracy as the point's radius grows, because the conformal
factor is evaluated in float32 from the stored point. See
[Hyperplane heads and layers](../user-guide/numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers).

!!! note "Differs from the reference"
    `sqdist`, `proj`, `expmap` and `logmap` use cancellation-free forms without the guards of HGCN (a cap `d² <= 50`, floors at `1 + eps`, `eps` and `min_norm`, a clamp at `max_norm = 1e6`), so small separations stay accurate and an overflow stays visible. `compute_mlr` uses `‖z‖` directly where HyperbolicCV computes `sqrt(‖w_s‖² - w_t²)`, which avoids a cancellation. `hcat` rebuilds the time coordinate from the concatenated spatial coordinates as `sqrt(1/c + Σ‖x_s‖²)`, where Bdeir et al. (2024) use `sqrt(Σ t_i² - (N - 1)/c)`; this removes a cancellation near the origin and changes the partial derivative in `c` at fixed inputs.

`gyro_difference`, `ptransp` and `logmap` keep correct derivatives with respect to a point at
the origin under ordinary automatic differentiation. They switch to another formula when the
scaled spatial radius of either point is at most 1e-1, and `logmap` also for two close points;
the derivatives are correct on both sides of the switch. `dist`, `sqdist` and
`lorentzian_sqdist` use one formula for every pair and compute it from the spatial parts of the
two points: a stored time coordinate changes the result only when it is not finite. `busemann` has two branches, whose values and
first derivatives along the sheet agree where the branches meet. See
[Hyperboloid and proper velocity](../user-guide/numerical-stability/derivatives-and-curvature.md#hyperboloid-and-proper-velocity).

::: hyperbolix.manifolds.hyperboloid.Hyperboloid
    options:
      show_source: true
      heading_level: 3

## Proper velocity

The proper-velocity (PV) model represents hyperbolic space in unconstrained coordinates
$\mathbb{R}^n$. It comes from the proper velocity of special relativity (Ungar 2009;
Chen et al. 2026). As a gyrovector space it is isomorphic to the Poincaré ball through
$\pi(x) = (\beta_x / (1 + \beta_x)) \cdot x$, and its Riemannian metric makes that isomorphism
an isometry. The curvature convention is that of the other hyperbolic models: `c > 0` and
sectional curvature `-c`, with $\beta_x = 1/\sqrt{1 + c\|x\|^2}$.

A point of the Poincaré ball must stay inside the ball, and a point of the hyperboloid must
satisfy $\langle x, x \rangle_L = -1/c$. A PV point is any vector of $\mathbb{R}^n$. No
projection is therefore needed after an update, and there is no boundary and no constraint
that a point can drift from. A Euclidean optimizer can update PV points directly, because the
retraction is $x + v$. Only the coordinates change: the metric
$g_x(u,v) = \langle u, v\rangle - c\beta_x^2\langle x,u\rangle\langle x,v\rangle$ still has
sectional curvature $-c$.

`dist`, `logmap`, `expmap`, `addition`, `gyro_difference` and `ptransp` are computed on the
hyperboloid, through the isometry $x\mapsto(\sqrt{1/c+\lVert x\rVert^2},x)$. A tangent vector
$v\in T_x$ lifts to $(\langle x,v\rangle/X_0,v)$, with $X_0$ the time coordinate of the lifted
point. The PV result is the spatial part of the hyperboloid result, and no conversion to the
Poincaré ball takes place. The accuracy is therefore the hyperboloid's, and `gyro_difference`,
`ptransp` and `logmap` have the hyperboloid's derivatives at the origin. `ptransp_0` uses the
closed PV formula directly (Chen et al. 2026). `PVGyroBatchNorm` centers with
`gyro_difference`. See
[Proper velocity](../user-guide/numerical-stability/limits-by-manifold.md#proper-velocity).

::: hyperbolix.manifolds.proper_velocity.ProperVelocity
    options:
      show_source: true
      heading_level: 3

## Klein

The Beltrami–Klein model uses the same open ball $\lVert x\rVert < 1/\sqrt{c}$ as the Poincaré
ball, with sectional curvature $-c$, but its geodesics are the straight chords of the ball.
The metric is not conformal:

$$g_x(u, v) = \frac{\langle u, v\rangle}{g_x} + \frac{c\,\langle x, u\rangle\langle x, v\rangle}{g_x^2}, \qquad g_x = 1 - c\lVert x\rVert^2.$$

The gyrovector structure is the Einstein gyrovector space of Ungar (2009): `addition` is
Einstein addition $\oplus_E$ and `scalar_mul` is Einstein scalar multiplication $\otimes_E$.

A Klein point at geodesic distance $d_0$ from the origin has
$\sqrt{c}\,\lVert x\rVert = \tanh(\sqrt{c}\,d_0)$, where a Poincaré point has
$\tanh(\sqrt{c}\,d_0/2)$. `isometry_mappings` holds the maps to the other models:

| Function | Formula |
|---|---|
| `klein_to_poincare(k)` | $k/(1 + \sqrt{g_k})$, which is $\tfrac12 \otimes_E k$ |
| `poincare_to_klein(p)` | $2p/(1 + c\lVert p\rVert^2)$, which is $2 \otimes_M p$ |
| `klein_to_hyperboloid(k)` | $\big(1/(\sqrt{c}\sqrt{g_k}),\ k/\sqrt{g_k}\big)$ |
| `hyperboloid_to_klein(x)` | $x_s/(\sqrt{c}\,x_0)$ |
| `klein_to_pv(k)` | $k/\sqrt{g_k}$ |
| `pv_to_klein(x)` | $x/\sqrt{1 + c\lVert x\rVert^2}$ |

The first two maps are the Einstein half and the Möbius double, and under them Einstein
addition corresponds to Möbius addition. Einstein and Möbius scalar multiplication have the
same formula, and so do the `expmap_0` of the two models. `Klein` reuses the code of `Poincare`
for both.

`dist` has a single formulation, which loses no digits to cancellation. With $w = y - x$,

$$d(x, y) = \frac{1}{\sqrt{c}}\,\operatorname{arsinh}\sqrt{\frac{c\,\big[g_x\lVert w\rVert^2 + c\,\langle x, w\rangle^2\big]}{g_x\, g_y}},$$

whose numerator is a sum of non-negative terms. The formula never forms
$1 - c\langle x, y\rangle$ and needs no `acosh` or `atanh` near 1. `logmap` and `ptransp` are
built from the same quantity. `expmap` holds for every curvature `c` and is also evaluated
without cancellation (Mao et al. 2024; Zhang et al. 2026).

Beyond the protocol, `Klein` provides three Einstein operations:

| Method | What it returns |
|---|---|
| `gyro_difference(x, y, c)` | $(\ominus x) \oplus_E y$, evaluated without the $1 - c\langle x, y\rangle$ cancellation |
| `lorentz_factor(x, c)` | $\gamma_x = 1/\sqrt{g_x}$, which is the hyperboloid's $\sqrt{c}\,X_0$ |
| `einstein_midpoint(x_ND, weights_N, c)` | $\sum_i w_i \gamma_i x_i / \sum_i w_i \gamma_i$, with uniform weights for `weights_N=None`. It equals the normalized weighted Lorentz centroid, mapped to the Klein ball. |

`Klein` reaches half the radius of the Poincaré ball. `Klein.proj` uses the boundary margin of
`Poincare.proj`, `eps**0.75`, but a Klein point sits at $\tanh(a)$ where a Poincaré point sits
at $\tanh(a/2)$ ($a = \sqrt{c}\,d_0$, the scaled radius). The ceiling of `proj` at every $c$ is
therefore $a = \operatorname{atanh}(1 - \varepsilon^{0.75})$: 6.32 in float32 and 13.86 in
float64, half of the 12.65 and 27.73 of `Poincare`. The maps into Klein (`poincare_to_klein`,
`hyperboloid_to_klein`, `pv_to_klein`) do not project. Call `Klein.proj` after mapping far
points in. See [Klein limits](../user-guide/numerical-stability/limits-by-manifold.md#klein).

::: hyperbolix.manifolds.klein.Klein
    options:
      show_source: true
      heading_level: 3

## Half-space

The Poincaré upper half-space model stores a point as $x = (x_s, x_n)$ with the height
$x_n > 0$ in the last coordinate. The sectional curvature is $-c$ and the metric is conformal:

$$g_x(u, v) = \frac{\langle u, v\rangle}{c\,x_n^2}.$$

The origin is $o = e_n/\sqrt{c}$, not 0, and every `_0` method is the general method evaluated
at $o$. Geodesics are vertical lines and half-circles orthogonal to the boundary $x_n = 0$. In
these coordinates `expmap`, `logmap` and `ptransp` do not depend on $c$, because a constant
factor on the metric leaves the Christoffel symbols unchanged. Only the origin, distances,
norms and inner products depend on $c$.

The Cayley transform `halfspace_to_poincare` maps $o$ to the ball origin with differential
$\tfrac12 I$. It maps the vertical axis through $o$ onto the $e_n$ diameter,
$x_n \to \infty$ to the north pole $e_n/\sqrt{c}$, and $x_n \to 0$ to the boundary sphere.
`isometry_mappings` holds the maps to the other models. In the table,
$g_k = 1 - c\lVert k\rVert^2$, and a hyperboloid point is written $(X_0, X_{\mathrm{mid}}, X_n)$
with the time coordinate $X_0$ first.

| Function | Formula |
|---|---|
| `halfspace_to_poincare(x)` | $\big(2x_s,\ (c\lVert x\rVert^2 - 1)/\sqrt{c}\big)\big/\big(c\lVert x_s\rVert^2 + (1 + \sqrt{c}\,x_n)^2\big)$ |
| `poincare_to_halfspace(p)` | $\big(2p_s,\ (1 - c\lVert p\rVert^2)/\sqrt{c}\big)\big/\big(c\lVert p_s\rVert^2 + (\sqrt{c}\,p_n - 1)^2\big)$ |
| `halfspace_to_hyperboloid(x)` | $\big(c\lVert x\rVert^2 + 1,\ 2\sqrt{c}\,x_s,\ c\lVert x\rVert^2 - 1\big)/(2c\,x_n)$ |
| `hyperboloid_to_halfspace(X)` | $\big(X_{\mathrm{mid}},\ 1/\sqrt{c}\big)\big/\big(\sqrt{c}\,(X_0 - X_n)\big)$ |
| `halfspace_to_klein(x)` | $\big(2x_s,\ (c\lVert x\rVert^2 - 1)/\sqrt{c}\big)/(1 + c\lVert x\rVert^2)$ |
| `klein_to_halfspace(k)` | $\big(k_s,\ \sqrt{g_k}/\sqrt{c}\big)/(1 - \sqrt{c}\,k_n)$ |
| `halfspace_to_pv(x)` | $\big(2\sqrt{c}\,x_s,\ c\lVert x\rVert^2 - 1\big)/(2c\,x_n)$, the spatial part of the hyperboloid point |
| `pv_to_halfspace(u)` | $\big(u_s,\ 1/\sqrt{c}\big)\big/\big(\sqrt{c}\,(\sqrt{1/c + \lVert u\rVert^2} - u_n)\big)$ |

The table gives the formulas. The code rearranges the differences that would cancel. For
example, it evaluates $c\lVert x\rVert^2 - 1$ as
$c\lVert x_s\rVert^2 + (\sqrt{c}\,x_n - 1)(\sqrt{c}\,x_n + 1)$, and for $X_n \ge 0$ the gap
$X_0 - X_n$ as $(1/c + \lVert X_{\mathrm{mid}}\rVert^2)/(X_0 + X_n)$. None of the maps projects
its output.

The gyrovector operations are the Möbius operations of the Poincaré ball, carried over by
`halfspace_to_poincare`:

| Operation | Definition |
|---|---|
| `addition(x, y)` | $x \oplus y = \exp_x\!\big(P_{o\to x}(\log_o y)\big)$ |
| `gyro_difference(x, y)` | $(\ominus x) \oplus y = \exp_o\!\big(P_{x\to o}(\log_x y)\big)$ |
| `scalar_mul(r, x)` | $r \otimes x = \exp_o(r\,\log_o x)$ |
| the gyro-inverse | $\ominus x = (-x_s,\ x_n)/(c\lVert x\rVert^2)$ |

`gyro_difference` is built from $\log_x y$, so two close points give a point close to $o$
without cancellation. Unlike on `Poincare`, the identity element is $o = e_n/\sqrt{c}$, and
$\ominus x \ne -x$.

`dist` has a single formulation, which loses no digits to cancellation. With
$r = \big((y - x)/\sqrt{x_n}\big)/\sqrt{y_n}$, where the two divisions are done one after the
other so that $x_n y_n$ is never formed,

$$d(x, y) = \frac{2}{\sqrt{c}}\,\operatorname{arsinh}\!\Big(\tfrac12\lVert r\rVert\Big).$$

This is the same function as the textbook
$\operatorname{arcosh}\!\big(1 + \lVert y - x\rVert^2/(2x_n y_n)\big)/\sqrt{c}$, without its
`acosh` of a number close to 1 for close pairs. `logmap` builds $\theta/\sinh\theta$ from the
same $r$. `expmap` evaluates its denominator in a second form, which does not cancel, for
nearly vertical upward steps. `ptransp` is a rational formula with no transcendental function.

The error that remains is the rounding of a stored point. As a distance it is about
$0.2\,\varepsilon\cosh(\sqrt{c}\,\delta)/\sqrt{c}$, where $\delta$ is the distance to the
vertical geodesic through $o$ and $\cosh(\sqrt{c}\,\delta) = \lVert x\rVert/x_n$. On that axis
the error does not grow with the height. Two cases return `inf` or NaN at a finite radius:

| Operation | What happens | From where |
|---|---|---|
| the two-point operations on a far pair | $\lVert r\rVert^2$ overflows. | past a scaled distance $\sqrt{c}\,d = 88.72$ in float32, 709.78 in float64 |
| `expmap` with an exactly vertical upward step | $e^{-\theta}$ underflows. | a step longer than $\theta = 87.34$ in float32, 708.40 in float64 |

See [Half-space limits](../user-guide/numerical-stability/limits-by-manifold.md#half-space).

`proj` floors the height at the smallest normal number of the dtype,
`jnp.finfo(dtype).tiny`, so a valid point is returned bit for bit. `retraction` is
`proj((x_s + v_s, x_n·exp(v_n/x_n)))`. It is of first order, exact for vertical steps, and
never leaves the half-space, which the plain `x + v` does for large downward steps.
`is_in_manifold` checks that `x` is finite with `x_n > 0`; it accepts `atol` and does not use
it, as in `ProperVelocity`.

::: hyperbolix.manifolds.halfspace.HalfSpace
    options:
      show_source: true
      heading_level: 3

## Product manifold

`ProductManifold` is a product space $P = M_1 \times M_2 \times \dots \times M_n$ in which
each factor $M_i$ is one of the single manifolds (`Poincare`, `Hyperboloid`,
`ProperVelocity`, `Klein`, `HalfSpace`, `Stereographic`, `Euclidean`) with its own curvature
$c_i$ (Gu et al. 2019). A point is the flat concatenation of its factor points, an array of
shape `(total_dim,)`.

The geodesic distance on a product of Riemannian manifolds is Pythagorean in the distances of
the factors:

$$d_P(x, y) \;=\; \sqrt{\sum_{i=1}^{n} d_{M_i}(x_i, y_i)^2}$$

where $x_i$, $y_i$ are the slices of the flat points that belong to factor $i$.

Every geometry method takes a required positional `c`: a sequence with one curvature per
factor, of length `n_factors`. It has no default, and a scalar is not broadcast. Pass a tuple
of floats for fixed curvatures, or a tuple of `LearnableCurvature` outputs for trainable ones.
The pattern is shown in
[Curvature in ProductManifold](../user-guide/manifolds.md#curvature-in-productmanifold).

Each `Hyperboloid` factor needs an ambient dimension of at least `2`: `dim < 2` raises
`ValueError`. Every other factor needs `dim >= 1`.

`Manifold` types `c` as `ScalarCurvature`. `ProductManifold` declares the wider `Curvature`,
and `isinstance(product, Manifold)` is still `True`.

::: hyperbolix.manifolds.product.ProductManifold
    options:
      show_source: true
      heading_level: 3

## Isometry mappings

`isometry_mappings` holds the distance-preserving maps between the five models of hyperbolic
space. For every ordered pair of models there is a function `<source>_to_<target>(x, c)`, for
example `poincare_to_hyperboloid` and `klein_to_pv`. The models appear in the function names
as follows:

| Model | Name in the functions |
|---|---|
| Poincaré ball | `poincare` |
| hyperboloid | `hyperboloid` |
| proper velocity | `pv` |
| Klein | `klein` |
| half-space | `halfspace` |

The maps between the Poincaré ball and the proper-velocity model follow Eq. 4 of Chen et al.
(2026). The maps between the hyperboloid and the proper-velocity model are direct, because PV
coordinates are the space-like part of the 4-velocity. The formulas of the Klein and
half-space maps are in the sections [Klein](#klein) and [Half-space](#half-space).

None of the half-space maps projects its output. They differ in what they do at the edge of
their domain:

| Function | At the edge of its domain |
|---|---|
| `poincare_to_halfspace` | It floors the gap $1 - c\lVert\cdot\rVert^2$ of the ball, as the other maps out of a ball do, so the height it returns is positive. It returns `inf` or NaN at the north pole $e_n/\sqrt{c}$, the point at infinity of the half-space. A point projected by `Poincare.proj` never reaches the pole. |
| `klein_to_halfspace` | It floors the same gap, and maps every point of the closed Klein ball, the north pole included, to a finite point. Its accuracy is limited by the rounding of the Klein point: a relative error of $\varepsilon\cosh^2(a)$ at scaled radius $a$, however the map is written (see [Klein limits](../user-guide/numerical-stability/limits-by-manifold.md#klein)). |
| `hyperboloid_to_halfspace`, `pv_to_halfspace` | They do not floor $x_n$. |

::: hyperbolix.manifolds.isometry_mappings
    options:
      show_source: true
      heading_level: 3

## Usage examples

### Distance between two points

```python
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

poincare = Poincare()

x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, -0.1])
c = 1.0

# Compute distance
distance = poincare.dist(x, y, c)
```

### Float64 precision

```python
import jax

jax.config.update("jax_enable_x64", True)  # float64 needs x64 enabled

from hyperbolix.manifolds import Poincare
import jax.numpy as jnp

# High-precision manifold
poincare_f64 = Poincare(dtype=jnp.float64)

x = jnp.array([0.1, 0.2], dtype=jnp.float32)  # float32 input
y = jnp.array([0.3, -0.1], dtype=jnp.float32)
distance = poincare_f64.dist(x, y, 1.0)  # automatically cast to float64
print(distance.dtype)  # float64
```

### Batching with `jax.vmap`

```python
import jax
from hyperbolix.manifolds import Hyperboloid

hyperboloid = Hyperboloid()
c = 1.0

# Batch of ambient points (d+1 dimensions)
x_batch = jax.random.normal(jax.random.PRNGKey(0), (100, 4))
y_batch = jax.random.normal(jax.random.PRNGKey(1), (100, 4))

# Project to hyperboloid
x_proj = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x_batch, c)
y_proj = jax.vmap(hyperboloid.proj, in_axes=(0, None))(y_batch, c)

# Compute distances
distances = jax.vmap(hyperboloid.dist, in_axes=(0, 0, None))(x_proj, y_proj, c)
```

### Exponential and logarithmic maps

```python
from hyperbolix.manifolds import Poincare
import jax.numpy as jnp

poincare = Poincare()

# Point on manifold
x = poincare.proj(jnp.array([0.2, 0.3]), c=1.0)

# Tangent vector
v = jnp.array([0.1, -0.05])

# Exponential map (move along geodesic)
y = poincare.expmap(v, x, c=1.0)

# Logarithmic map (inverse operation)
v_recovered = poincare.logmap(y, x, c=1.0)
```

### Proper-velocity operations

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import ProperVelocity

pv = ProperVelocity()
c = 1.0

# Points live in unconstrained R^n — no projection step needed
x = jnp.array([0.3, 0.5])
y = jnp.array([-0.2, 0.4])

# Geodesic distance (asinh form — stable over all of R^n)
d = pv.dist(x, y, c)

# Exp/log maps at the origin
v = jnp.array([0.1, -0.2])
y_moved = pv.expmap_0(v, c)
v_recovered = pv.logmap_0(y_moved, c)

# Euclidean gradient -> Riemannian gradient under the PV metric
grad_euc = jnp.array([1.0, 0.0])
grad_riem = pv.egrad2rgrad(grad_euc, x, c)

# Retraction is exact Euclidean addition (PV is unconstrained)
x_next = pv.retraction(v, x, c)
assert jnp.allclose(x_next, x + v)
```

### Klein operations

```python
import jax.numpy as jnp
from hyperbolix.manifolds import Klein, isometry_mappings

klein = Klein()
c = 1.0

x = jnp.array([0.3, 0.5])   # points in the ball c‖x‖² < 1
y = jnp.array([-0.2, 0.4])

d = klein.dist(x, y, c)          # cancellation-free arsinh form
v = klein.logmap(y, x, c)        # parallel to the chord y - x
y_rec = klein.expmap(v, x, c)    # back to y

gamma = klein.lorentz_factor(x, c)                         # 1/√(1 - c‖x‖²)
m = klein.einstein_midpoint(jnp.stack([x, y]), None, c)    # = Lorentz centroid

# Einstein addition in Klein = Möbius addition in Poincaré, through the isometry
p = isometry_mappings.klein_to_poincare(x, c)
x_back = isometry_mappings.poincare_to_klein(p, c)
```

### HalfSpace operations

```python
import jax.numpy as jnp
from hyperbolix.manifolds import HalfSpace, Poincare, isometry_mappings

halfspace = HalfSpace()
c = 1.0

x = jnp.array([0.1, 1.0])   # (x_s, x_n): the height x_n > 0 is the last coordinate
y = jnp.array([0.3, 0.5])

d = halfspace.dist(x, y, c)                # (2/√c)·asinh(‖r‖/2), cancellation-free
v = halfspace.logmap(y, x, c)              # tangent_norm(v, x, c) equals d
y_rec = halfspace.expmap(v, x, c)          # back to y
o = halfspace.expmap_0(jnp.zeros(2), c)    # the origin e_n/√c = [0, 1]

# The Cayley transform to the Poincaré ball preserves the distance
p_x = isometry_mappings.halfspace_to_poincare(x, c)
p_y = isometry_mappings.halfspace_to_poincare(y, c)
d_ball = Poincare().dist(p_x, p_y, c)                     # equals d
x_back = isometry_mappings.poincare_to_halfspace(p_x, c)  # round trip to x
```

### Product manifolds with mixed curvature

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import (
    ProductManifold,
    Hyperboloid,
    Poincare,
    Euclidean,
)

# Build P = H^5(c=1.0) x P^3(c=0.1) x E^4
product = ProductManifold(
    (Hyperboloid(), 5),  # 5 = ambient dim (d+1) for hyperboloid
    (Poincare(), 3),  # 3 = spatial dim for poincaré
    (Euclidean(), 4),  # 4 = standard euclidean dim
)

# Per-factor curvatures must be passed at call time as a sequence.
c = (1.0, 0.1, 0.0)  # one curvature per factor
o = product.origin(c, dim=product.total_dim)  # shape (12,)

# Pythagorean product distance: d_P = sqrt(sum d_i^2)
x = product.origin(c, dim=product.total_dim)
y = product.origin(c, dim=product.total_dim)  # generated elsewhere; here we use o for illustration
d_l2 = product.dist(x, y, c)  # scalar
d_per_factor = product.component_dist(x, y, c)  # shape (3,) per-factor distances

# Batch with vmap: broadcast c with None across the batch.
dist_batch = jax.vmap(product.dist, in_axes=(0, 0, None))
# distances = dist_batch(xs, ys, c)

# Repeated-factor construction via from_signature
mixed = ProductManifold.from_signature(
    (Hyperboloid, 5, 4),  # 4 copies of H^4
    (Poincare, 3, 2),  # 2 copies of P^3
    (Euclidean, 4, 1),  # 1 copy of E^4
)
# For learnable curvature, build the sequence from LearnableCurvature calls on
# your nnx.Module:
#   c = (self.curv_h(), self.curv_p(), 0.0)
#   d = product.dist(x, y, c)
```

### Converting between models

```python
from hyperbolix.manifolds import isometry_mappings
import jax.numpy as jnp

# Hyperboloid point (ambient coordinates, d+1 dims)
x_hyperboloid = isometry_mappings.pv_to_hyperboloid(jnp.array([0.5, 0.3]), c=1.0)  # on the hyperboloid

# Map to Poincaré ball (intrinsic coordinates, d dims)
x_poincare = isometry_mappings.hyperboloid_to_poincare(x_hyperboloid, c=1.0)

# Map back (round-trip)
x_hyperboloid_recovered = isometry_mappings.poincare_to_hyperboloid(x_poincare, c=1.0)
```

## Where each model stops

How far from the origin a point can lie before rounding destroys it depends on the model and
on the dtype. The table gives that distance as the scaled radius `a = √c · d(0, x)`, so it
holds for every curvature `c`. `eps` is the machine epsilon of the dtype.

| Model | float32 | float64 | What sets the limit |
|---|---|---|---|
| `Hyperboloid` | no fixed radius: a distance of 1 between two far points is off by a few percent at `a = 16.6` (median, two points at the same radius in different directions); coordinates overflow at `a ≈ 45` | overflow at `a ≈ 356` | the rounding of the stored point, which grows as `eps · sinh(a) / √c` |
| `ProperVelocity` | as `Hyperboloid` | as `Hyperboloid` | its two-point operations are computed on the hyperboloid |
| `Poincare` | `a = 12.65` | `a = 27.73` | beyond it a point cannot be told from the boundary |
| `Klein` | `a = 6.32` | `a = 13.86` | half the radius of the Poincaré ball |
| `HalfSpace` | pair distances up to `√c · d = 88.72` | up to 709.78 | the float range |

Past these limits, instantiate the manifold in float64 (`dtype=jnp.float64`, with
`jax_enable_x64`). The
[numerical-stability guide](../user-guide/numerical-stability/index.md) lists the limits of
each operation and what to do at each one.
