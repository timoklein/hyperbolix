# Numerical Stability Guide

Best practices for maintaining numerical precision in hyperbolic operations.

## Overview

Hyperbolic geometry presents unique numerical challenges due to the exponential growth of the conformal factor near the boundary and the involvement of hyperbolic functions (cosh, sinh, atanh). This guide explains these challenges and provides strategies to maintain numerical stability.

!!! warning "Key Challenges"
    - **Conformal factor explosion**: λ(x) grows exponentially as points approach the boundary
    - **Float32 limitations**: ~7 significant digits, not enough for critical operations past scaled radius $a = \sqrt{c}\,d \approx 10$ from the origin (see the [table](#precision-requirements-by-distance) below)
    - **Hyperbolic function overflow**: cosh/sinh overflow for large arguments
    - **Division by near-zero**: Operations involving 1 - c||x||² near the boundary

    These challenges are specific to the Poincaré ball. The hyperboloid is covered [below](#the-hyperboloids-two-point-cancellation-failure-mode); Klein and the half-space model have their own limits, see [Klein](#klein-numerics) and [Half-Space](#halfspace-numerics).

Each model's pairwise operations hold up to a scaled radius $a = \sqrt{c}\,d$ (at $c = 1$; the
Poincaré and Klein ceilings are the same at every $c$). Past it
the chart cannot represent the point; that is a property of the chart, not a bug. The hyperboloid
has no such ceiling below $a \approx 45$, where computing its float32 time coordinate overflows;
its float32 error grows with the radius instead, and its size depends on how the two points lie.
The hyperboloid numbers below are for two points in different directions: both at scaled radius
$a$, at distance 1 from each other (median `dist` error, $c = 1$). Two points in the same
direction from the origin are the favourable case. Their error is about ten times smaller at
$a = 12$ (5e-5), and by $a = 16$ the difference is gone.

| Model | Good to $a$ (float32 / float64) | What sets the limit |
|---|---|---|
| Hyperboloid | float32 error $\propto \varepsilon\sinh a$: 5e-4 at 12, 6e-2 at 16.6 / much further | the storage floor $\varepsilon\sinh(a)/\sqrt{c}$ of a stored point, which reaches 1 at 16.6 |
| Poincaré | 12.65 / 27.73 at every $c$ | the ball chart's ceiling, see [The Round-Trip Ceiling](#poincare-roundtrip-ceiling) |
| Klein | 6.32 / 13.86 at every $c$ | half the Poincaré radius, and the floor $\varepsilon\cosh^2(a)$, see [Klein](#klein-chart-ceiling) |
| HalfSpace | `inf`/NaN past 88.7 / 709.8 | a stored point's rounding, which grows with the distance to the vertical axis, see [Half-Space](#halfspace-numerics) |

## Float Precision: Float32 vs Float64

### When to Use Each

**Float32 (default)**:

- Sufficient up to scaled radius $a = \sqrt{c}\,d \approx 7$, and up to $a \approx 10$ outside critical operations
- Much faster on GPU for large matrix products: on an A100 a 4096 × 4096 matmul runs at 90 to
  100 TFLOP/s in float32 at the JAX default (TF32), 17 in full float32 (`"highest"`) and 15 in
  float64. Small stacks of hyperbolic layers (width 256, batch 2,048, forward plus backward) take
  0.1 to 0.6 ms per step, and there the gap is much smaller: four `HTCLinear` or `FGGLinear` layers
  cost 5 to 25 % more in float64, and the ratio varies with the stack (two `HTCLinear` layers:
  about 1.9×, 0.2 ms against 0.1 ms). Consumer cards run float64 at 1/32–1/64 of their float32 rate (vendor
  specifications)
- Lower memory footprint (important for large models)
- ~7 significant decimal digits

**Float64 (high precision)**:

- Recommended for critical operations from $a \approx 10$; required past the float32 chart ceiling, $a \approx 12.65$ at every $c$
- Better numerical stability in edge cases
- ~15-16 significant decimal digits
- Use for research, validation, or stability-critical applications

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

# Float32 (default)
poincare_f32 = Poincare()
x = jnp.array([0.1, 0.2])
y = jnp.array([0.8, 0.5])
dist = poincare_f32.dist(x, y, c=1.0)

# Float64 (high precision) — inputs are automatically cast
jax.config.update("jax_enable_x64", True)  # required for float64
poincare_f64 = Poincare(dtype=jnp.float64)
dist = poincare_f64.dist(x, y, c=1.0)  # returns float64
```

### Precision Requirements by Distance

| Scaled radius $a = \sqrt{c}\,d$ | Float32 relative error, median / max | Recommended Precision |
|----------------------|------------------|----------------------|
| 1 | 6.1e-8 / 2.5e-7 | float32 |
| 3 | 1.2e-7 / 5.1e-7 | float32 |
| 5 | 2.7e-7 / 2.4e-6 | float32 |
| 7 | 5.8e-6 / 1.5e-5 | float32 |
| 10 | 4.6e-5 / 2.2e-4 | float32; float64 for critical ops |
| 12 | 4.8e-4 / 1.1e-3 | float64 for critical ops |
| 12.5 | 8.2e-4 / 2.5e-3 | float64 for critical ops |
| ≥ 12.65 | past the float32 chart ceiling: the ball cannot store the point | **float64 required** |

*Poincaré ball only: float32 against float64 for `dist_0`, `logmap_0`, `expmap_0` and their
round trip, the worst of the four and of $c \in \{0.1, 1\}$. The last row is the ceiling, the
same at every $c$ (see [The Round-Trip Ceiling](#poincare-roundtrip-ceiling)). For the
hyperboloid, see [The Hyperboloid Origin Chart](#hyperboloid-origin-chart) and the
[two-point section](#the-hyperboloids-two-point-cancellation-failure-mode) below.*

!!! tip "Quick Check"
    Compute the largest scaled radius $a = \sqrt{c}\,d_0$ of your embeddings with your own $c$.
    From $a \approx 10$, use float64 for critical operations. A float32 point cannot sit past the
    chart ceiling $2\,\mathrm{atanh}(1 - \varepsilon^{0.75}) = 12.65$, the same at every $c$ (see
    [The Round-Trip Ceiling](#poincare-roundtrip-ceiling)), so a maximum within ~0.1 of it means
    the ball has capped points, and float64 is required:

    ```python
    import math

    import jax
    import jax.numpy as jnp
    from hyperbolix.manifolds import Poincare

    c = 0.1  # the curvature your model uses
    poincare = Poincare()
    v_batch = jax.random.normal(jax.random.PRNGKey(0), (256, 16))  # stand-in for your features
    x_batch = jax.vmap(lambda v: poincare.expmap_0(v, c))(v_batch)  # ... and embeddings

    a = jnp.sqrt(c) * jax.vmap(lambda x: poincare.dist_0(x, c))(x_batch)  # scaled radius
    eps = float(jnp.finfo(jnp.float32).eps)
    # proj caps √c‖x‖ at 1 - eps**0.75, at every c
    a_ceiling = 2 * math.atanh(1 - eps**0.75)  # float32: 12.65
    print(f"max a = {float(a.max()):.2f}, float32 ceiling = {a_ceiling:.2f}")
    # max a > 10: create Poincare(dtype=jnp.float64) for critical ops;
    # max a within ~0.1 of the ceiling: the ball has capped points, float64 is required
    ```

### TF32 on Ampere and Hopper GPUs

XLA:GPU runs float32 matmuls in **TF32** by default. Its 10-bit mantissa has a machine
epsilon of ~1e-3 against float32's ~1e-7 and leaves about 3e-4 relative error in a product of
zero-mean matrices, so it silently costs three to four of your seven significant digits.

hyperbolix splits its float32 dot products in two:

- **Geometry is pinned** to `jax.lax.Precision.HIGHEST` and is not configurable, with one named exception
  (`LorentzMLA(score_precision=...)`, for its two score einsums only; the default keeps the pin): the manifold
  vector dots, the Lorentz and Poincaré midpoints, the conv patch extraction (used by the Poincaré
  and proper-velocity convolutions and by `HypConv2DHyperboloidFHNN` with an activation or active
  dropout; the other hyperboloid convolutions build no patches since 1.7.0), the attention
  score and aggregation einsums, the point-to-hyperplane einsums of the MLR heads and of the
  PLFC, Poincaré++ and proper-velocity linear and conv layers (`HypConv2DHyperboloidILNN`'s
  product is one pinned convolution), and the Minkowski product `x @ V`
  of `FGGLinear`/`FGGConv2D` (in `FGGConv2D` one pinned convolution of the spatial coordinates
  with `V`'s spatial rows, plus the time term added elementwise in float32). These dots cancel, and apart from the FGG product they are not
  where the throughput is. The FGG pin measured 2 % on the forward pass and 9 % on forward plus
  backward for an IMPALA-ResNet of FGG layers at batch 1,024 (one H100; single layers 5 to 16 %
  on forward plus backward).
- **The other layer weight GEMMs follow JAX**: `HTCLinear` (the attention Q/K/V projections
  included), the FHCNN/FHNN linears and the convolutions of `HypConv2DHyperboloid` and
  `HypConv2DHyperboloidFHNN` that replace their patch einsum since 1.7.0, `HypLinearPoincare`, `LorentzConv2D`'s convolution, the VQ
  codebook matmul. On an Ampere or Hopper card these run in TF32 unless you say otherwise.

To run everything in full float32, set JAX's own knob:

```python
jax.config.update("jax_default_matmul_precision", "highest")

# or scoped to a block (both spellings are jit-cache aware — changing them re-traces):
with jax.default_matmul_precision("highest"):
    logits = model(x)
```

What TF32 costs on one layer was measured on the FGG product before it was pinned: on an A100
(float32 against a float64 reference), the relative error of `FGGLinear` was **2.6e-4** at TF32
against **6.8e-8** under `HIGHEST`. `HIGHEST` replaces one TF32 pass with a three-pass float32
emulation, measured **+10 % to +25 %** on a jitted `HyperbolicFullAttention` forward on an A100
with `centroid_form="variance"`, the default before 1.7.0
(B = 8, N = 256, 4 heads of 64; the two ends come from two sessions on the same card and code),
and +1 to +3 % with `centroid_form="gemm"`, the default since 1.7.0, inside the run-to-run spread.

**Depth decides whether you need it.** At depth 2 the default and `HIGHEST` train identically; the
float32 gradient error grows with depth (1.5 % at depth 16 for an `HTCLinear` stack against 2.5e-6
under `HIGHEST`). For a deep or gradient-sensitive stack of these layers, set the global knob.
Details: [`hyperbolix.utils.precision`](../api-reference/utils.md#matmul-precision).

**The size of a product decides whether it runs in TF32.** At the JAX default, XLA compiled small
float32 products into a fused loop, which is full precision, and larger ones into a GEMM kernel,
which is TF32. Measured on an A100 (jax 0.9.1) with a bare `jnp.einsum("bi,oi->bo", x, w)`: a
single row was full float32 at every width tried, 5 to 512 (relative error about 1e-7). The switch
to TF32 (about 3e-4) came between 7 and 8 rows for a 5 → 12 product, between 4 and 5 rows for
8 → 8, and between 1 and 2 rows for 9 → 14, 64 → 64 and 512 → 512. With the default, a sample
evaluated alone can therefore differ from the same sample inside a batch by the TF32 error. `LorentzMLA` at the size its tests use (model width 9, 6 tokens) differed by 3.3e-3
between one call on two sequences and two calls on one sequence each; under `"highest"` the
difference was at most 7.6e-6, which is float32 rounding (on CPU the two are bitwise equal).

**Why the FGG product is pinned.** `FGGLinear` and `FGGConv2D` used to follow JAX as well. A
float64 replay of a trained network changed that: a Procgen PPO agent (BigFish) with an encoder
of 15 `FGGConv2D` and one `FGGLinear` (`c = 0.1`, trained on an A100 under the JAX default), 72
checkpoints of 2,048 states each. At the JAX default the greedy action changed 120 times, and in
the runs trained without a cap on the feature radius the actor logits were up to **0.14** off
float64 (median 2.8e-4 to 1.0e-3 from 32k training steps on, 8.7e-3 at initialisation). With `jax_default_matmul_precision="highest"`, which in
that network changes only the 16 FGG products, no greedy action changed and the logits were
within **1.03e-4**. The relative error entered at the first conv stage (4e-4) and stayed near
1e-3; it did not accumulate with depth. The effect on the return was not measured.

`HIGHEST` is a no-op on CPU (there is no TF32 path) and for float64 anywhere.

### Running the test suite on a GPU {#gpu-test-suite}

The float32 bounds in the tests are measured on CPU, which CI uses. Since 1.7.0 the suite also passes on an
A100 (one full run with 12 xdist workers on an A100-SXM4-40GB, jax 0.9.1, Vega job 52520787: 10,669
passed, 120 skipped, 0 failed; 72 of the skips are parametrizations that skip on CPU too, the other 48 are
float32 bit-equality checks that run only on CPU). A few tests cannot hold their CPU bound there; the session fixture `on_gpu`
(`tests/conftest.py`, true when JAX's default backend is a GPU) gives them a GPU bound or reference, and on
CPU every test checks what it checked before. Each GPU bound on an error covers the value measured on an A100
by a factor of about 1.5 to 2, and the test states both:

- a weight product that runs in TF32: `tests/nn_layers/test_hyperboloid_linear_fhnn.py::test_fhcnn_normalize_float32_matches_float64` compares under `jax.default_matmul_precision("highest")` (the FHCNN weight GEMM follows the JAX default on purpose; in TF32 it was off by 2.1e-3 and 1.4e-2 against a bound of 2e-6), as the native-vs-patch convolution tests do; on CPU the compared arrays are bit-identical with and without it;
- float32 bounds that GPU rounding misses by a small factor (1.6.0 gives the same values where the test exists there): `tests/nn_layers/test_poincare_vq.py::test_weighted_midpoint_far_identical_points_f32` (4e-3 for 2.513e-3; CPU 2e-3) and `::test_weighted_midpoint_is_the_lorentz_centroid_f64`, float32 part (1e-3 for 6.146e-4; CPU 5e-4); the space part of `log_radius_concat` in `tests/test_hyperboloid_concat.py::test_concat_time_near_origin_matches_float64` (6 eps for up to 4.14e-7, 3.5 eps; CPU 2 eps); `_tanc` and `_cosh_sqrt` in `tests/test_math_utils.py::test_even_ratios_match_a_longdouble_reference` (6 eps for 4.008e-7 and 3.580e-7; CPU 3 eps); the float32 logits of `tests/test_manifold_oracles.py::test_hyperboloid_mlr_values_pinned` (2e-6 relative for 1.097e-6; CPU 1e-6); the sphere's near-antipode pair in `tests/test_polar_two_point_maps.py::test_stereographic_logmap_derivatives_match_finite_differences` (7e-5 for 4.4e-5 in the blocks in `c`; CPU 3e-5);
- bit equality between separately compiled programs or separate processes: the float32 HNN++ tangent scores at `c = 1` in `tests/nn_layers/test_regression_layers.py::test_hyp_regression_poincare_pp_tangent_scores_unchanged_below_the_seam` and `::test_hyp_regression_poincare_pp_tangent_scores_match_v160_on_both_sides_of_the_seam`, and the draws of `tests/test_wrapped_normal.py::test_sigma_is_deprecated_and_keeps_its_meaning` (float64), are held to 2 eps times the array's largest entry (measured 0.69 and 1.13, and 0.68 and 1.28, of that unit; the second HNN++ test differed only in some launches, because the autotuner picks fusion emitters per launch, and its far rows at `c = 0.3` are held to 5 eps relative instead of 2 for 2.77 eps in one launch); `tests/nn_layers/test_dtype_respected_x64.py::test_seeded_init_and_logcat_scale_same_with_and_without_x64` computes its 1.7.0 forward entries on the CPU device in both processes, because two GPU launches of one program differ by up to 735 ulp (the `lorentz_midpoint` gemm form) with x64 off in both, and a tolerance that wide would miss the 1-ulp differences the test is for; the inits stay on the default device and bit-equal;
- a count of a rounding event: `tests/nn_layers/test_poincare_vq.py::test_weighted_midpoint_gemm_floor_is_exact_on_coincident_points_far_out_f32` requires the gemm floor to bind in at least 3 of 8 rows on CPU (4 or 5 measured), and in at least 1 on a GPU, so that its accuracy assertions on the floored rows still run. Which rows' GEMM value rounds below the floor varies between processes on an A100 (2 to 6 of 8; 2 for `[8.0-coincident]` and `[8.0-one-hot]` in some processes), while every accuracy assertion on the floored rows held.

On an A100 the two gyro batch norms in training mode give float32 outputs 92 and 56 ulp apart with and without
x64, in every launch; on CPU they are bit-equal. The cause was not traced, and the x64 test no longer sees it,
since it runs those entries on the CPU device.

**Subnormals.** An A100 keeps float32 subnormal numbers; XLA on CPU flushes them to zero. Since 1.7.0
`safe_sqrt` treats a subnormal argument as zero on every backend, as XLA on CPU already did: value, first and
second derivative are 0 there. Before, a squared norm that was subnormal (float32 radii of about 1e-22 to
3e-20) had an infinite derivative through `safe_sqrt` on a GPU, and the second derivatives of `Poincare.proj`
and `PoincareGyroRMSNorm` were NaN at those radii (1.6.0 too). CPU values are bit-identical.

A compiled program on a GPU can depend on the load at compile time: XLA:GPU's fusion autotuner times the
native and the Triton emitter for each reduction fusion while it compiles, so a process that compiles while
other work keeps the GPU busy can get a different program, with different rounding, from the same code, and
keeps it for every later call of that shape (the `expmap` overshoot that the barrier on its first Gram-Schmidt
pass removes arose this way). `XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false` switches the
autotuner off and gives one program per input program (for each of the two `expmap` test calls, all 120
processes compiling under an 8-way load on an A100 got the same program), for users who want compile
results that do not depend on GPU load.

### The Hyperboloid's Two-Point Cancellation Failure Mode

The table above is for the Poincaré ball. For the hyperboloid, being far from the origin is not
the problem by itself; two points far from the origin **and close together** is. The literal
Minkowski inner product $\langle x, y\rangle_L = -x_0y_0 + \langle x_s, y_s\rangle$ subtracts two
terms of size about $e^{\sqrt{c}\,(d_0(x) + d_0(y))}$ to leave a result of size
$e^{\sqrt{c}\,d(x,y)}$. The digits lost are set by the **Gromov-product-like quantity**

$$
\sqrt{c}\,\bigl(d_0(x) + d_0(y) - d(x, y)\bigr),
$$

and once it exceeds $\ln(1/\epsilon)$ (15.9 for float32, 36.0 for float64) every digit of the
result is cancellation noise. Nearby points on a shared geodesic ray, or clustered leaf embeddings
in a deep hierarchy, reach it easily.

hyperbolix never forms that product in its two-point primitives. `dist`, `logmap`, `sqdist` and
`tangent_norm` are cancellation-free under both version slots (`VERSION_DEFAULT` /
`VERSION_SMOOTHENED`, see [Hyperboloid Distance Versions](#hyperboloid-distance-versions)). The
single-point operations are covered in [The Hyperboloid Origin Chart](#hyperboloid-origin-chart),
and the places that still lose accuracy are listed below.

#### Known Limitations {#hyperboloid-known-limitations}

`ptransp`, `tangent_inner` and `busemann` are also cancellation-free. So is `expmap`, with one
exception that costs nothing in practice: the coordinate of an inward step along the base point's ray
still cancels, but for a base point in a general direction that loss stays below the conditioning of
the step itself, `eps·e^(a+θ)/4` for a step of scaled length `θ`, so only inputs aligned with a
coordinate axis see it. `tangent_proj`
and `egrad2rgrad` are a different case. They take an arbitrary ambient vector `v` and compute
the Minkowski product $\langle x, v\rangle_L$ directly. At large radius that product loses
digits, but only digits that `v` did not carry in the first place, so no other formula would do
better. In practice: at large radius, use a vector that is tangent by construction (the output of
`logmap` or `ptransp`) instead of projecting an ambient one. Gyro `addition` is not
cancellation-free when its result lies much closer to the origin than its
operands: with `x` at scaled radius 8 and `y` at 7.5 on the opposite ray, the float32 result (at
scaled radius 0.5) is off by 3 to 22 %, depending on the direction, and by about 2e-10 in float64. That case is what `gyro_difference` is
for (see [Gyro-Difference and GyroBatchNorm Centering at Large Radius](#gyro-difference)). `is_in_manifold` and `is_in_tangent_space` compare the
stored time slot with the value the spatial part implies, so an on-sheet point passes a fixed
`atol` far out (see [The `atol` Convention](#the-atol-convention)).

Six places still lose accuracy at large radius:

1. **`ptransp`'s direction below the float32 angular resolution.** A transport step shorter than
   the point-representation floor `eps·sinh(a)/√c` is lost in the endpoints' storage rounding, and
   no formula recovers it.
2. **Attention scores and the `"gemm"` centroid.** The Lorentzian similarity score of
   `HyperbolicFullAttention` and `LorentzMLA` forms `2/c + 2⟨Q,K⟩_L` from a matrix product, and a
   GEMM cannot be made cancellation-free the way a single pairwise `dist` can — see
   [Full Attention's Float32 Score Floor](#attention-score-floor) below. The value aggregation
   `lorentz_midpoint(form="gemm")`, the default centroid of `LorentzMLA` and, since 1.7.0, of
   `HyperbolicFullAttention`, normalizes the weighted
   sum `h` of the values by the literal `c·(h_0² − ‖h_s‖²)`, whose relative error grows as
   `eps·cosh²(a)` with the radius `a` of the values; `form="variance"` (`centroid_form="variance"`
   on both layers) avoids it (see the paragraph on the value aggregation in that section). Since 1.7.0 that normalizer is floored at
   its cancellation-free lower bound, which repairs the rows whose value rounds below it; rows that
   round above it keep the error.
3. **Transport to the origin from a far point.** Since 1.7.0 the generic
   `Hyperboloid.ptransp(v, far_point, origin)` no longer cancels: the component along the result is
   at rounding (float32, unit radial-inward tangent, largest over 8 random base-point directions:
   1.95e-7 at scaled radius 10 and 1.2e-7 at 12), and the isometry error is 2.2e-7 and 7.0e-6 there
   (1.6.0: 1.8e-3 and 1.45e-2). A tangent with a component across the ray keeps its norm to 6.4e-5
   at radius 10 (1.6.0: 4.9e-4). The total error against a high-precision reference, at most 4.3e-4
   at `a = 10` and 3.75e-3 at 12 over the same directions (1.6.0: 1.8e-3 and 1.45e-2), lies across the result: it is the rounding
   of the stored tangent itself, below the floor `eps·sinh(a)`. The wrapped-normal `log_prob` does not use it: it reads
   the origin-tangent vector off `gyro_difference` and never stores a tangent vector at the mean.
   What limits it is the storage of the two points. With `z` within O(1) of a mean at scaled
   radius $a$, the stored float32 points are themselves rounded at $\varepsilon\sinh a$, and no
   formula recovers what that removes. For `z` at scaled distance 0.5 from the mean, displaced
   across the mean's ray, the float32 gradient with respect to the mean, compared with float64 at
   the unrounded points, is off by about 5e-3 at $a = 12$, 0.3 at $a = 16$ and 1 at $a = 20$
   (relative Euclidean error of the gradient in the mean's spatial coordinates, medians over 16
   directions, `n = 10`, `c = 1`). Up to $a = 16$ float64 arithmetic on the same float32-stored
   points is off by as much, so the error comes from the storage; the float32 arithmetic adds
   about a tenth of it at $a = 12$ and about half of it from $a \approx 18$. With `z` at scaled
   radius 1 the ambient (Euclidean) gradient with respect to the mean stays within about 1e-5 of
   float64 through $a = 40$; converting it to a Riemannian gradient at the far mean is a two-point
   quantity again and has no digits left past the storage floor (off by a factor of about 20 at
   $a = 20$). Just below the float32 coordinate limit of 1.84e19 ($a \approx 45$ at `c = 1`) one
   finite wrong output remains: with the mean at $a = 44$ the float32 value is still right while
   the ambient gradient is off by a factor of about 45. Past the limit, float32 `expmap_0` gives
   the mean an `inf` time coordinate and the result is NaN. A mean stored with a finite time
   coordinate, cast from float64 for example, still gives the right value up to $a \approx 87$
   (from about 87.2 it is off, by up to 0.3 %, with no error raised), but its gradient is wrong by
   orders of magnitude, and non-finite from $a \approx 84.5$.
4. **The MLR score, when the hyperplane itself sits far from the origin.** The reference Lorentz
   MLR assembles an `O(1)` score from parts of size up to `e^(a+|ρ|)/4`, with `ρ` the scaled
   hyperplane offset, so a large bias costs as many digits as a large input radius: near a
   hyperplane the float32 logit is off by about 1e-3 at `a + |ρ| ≈ 10.4`, and in the worst case
   measured from 9 — see
   [The MLR Score at a Large Hyperplane Offset](#mlr-large-bias) below. The FGG product `x @ V`
   (the hidden product of `FGGLinear` and `FGGConv2D`, and the logits of `FGGLorentzMLR`) forms
   the same expression in one matrix product, with the offset `√c·b/‖w‖` set by the bias `b` and
   the weight column `w`.
5. **Busemann gradients at a far stored point.** When the Busemann layers score a stored float32
   point, from scaled radius $a \approx 29.8$ at $c = 1$ ($29.4$ at $c = 0.3$) the gradients of the
   scores with $\langle x_s, \omega\rangle \ge 0$ can be up to about 1 off relative to their largest
   entry while the scores stay right (measured on CPU; see
   [Tangent Inputs to the HNN++ and Busemann Layers](#poincare-tangent-input)).
6. **Float32 gradients of `dist` within about 2 of the coordinate limit (measured on CPU).** The
   squared time coordinate overflows float32 at $a \approx 45$ for $c = 1$ and at 43.9 for
   $c = 0.1$. Shortly below that, the gradient of `dist` with respect to the far point goes wrong
   while the value is still right. At $c = 1$ the reverse-mode gradient is off by a relative 0.2
   at $a = 44$ to 44.25 in dimension 2 and by 0.6 to 1 at $a = 44$ in dimension 64, where it is
   already off by 0.5 to 4 % at $a = 43$; the forward-mode derivative is right up to $a = 44.25$
   and off by 0.7 to 1 at 44.5. At $c = 0.1$ the reverse-mode gradient at $a = 43$ is right in
   dimension 2 and off by 3 to 8 % in dimension 8 and by 0.3 to 0.5 in dimension 64, and both
   modes are off by 0.7 to 1 from 43.5. On an A100 the same gradients agree with float64 to 6e-7
   up to the limit. The A100 keeps float32 subnormals, which XLA's CPU backend flushes to zero, so
   that flushing is the likely cause.

See also [Gyro-Difference and GyroBatchNorm Centering at Large Radius](#gyro-difference) and
[ProperVelocity `dist`/`logmap` Through the Exact Lift](#pv-dist-lift) below.

#### Full Attention's Float32 Score Floor {#attention-score-floor}

`HyperbolicFullAttention`'s scores are `(2/c + 2⟨Q,K⟩_L)/τ`, and `⟨Q,K⟩_L` is a difference of two
Minkowski terms each of size `cosh(a_q)·cosh(a_k)/c`. A matrix product returns the Gram matrix only
to absolute `eps`, so no GEMM spelling avoids the cancellation. The absolute error on one score
has the size `eps·cosh(a_q)·cosh(a_k)/(c·τ)`: in float32 (`c = 1`, `τ = 1`) 4.8e-3 at `a = 6`, 0.26
at `a = 8`, and 2.0 at `a = 9`. `LorentzMLA` computes the same score and has the same error.
Compared with float64, a typical float32 score is off by about this quantity and the worst ones
by 3 to 6 times it (16 dimensions, scaled radius 4 to 10).
`HyperbolicFullAttention`'s default `τ = √out_features` divides the error and the score spread
alike, so from `a ≈ 8` the error still exceeds the spread softmax is meant to resolve, and the
weights come out wrong while staying finite.

The cheaper first remedy is a `HyperboloidGyroRMSNorm` in front of the layer, or a smaller `c`.
`HyperbolicFullAttention(score_dtype=jnp.float64)` computes the scores as a float64 island
(`LorentzMLA(score_dtype=jnp.float64)` does the same for its two score einsums): it casts the spatial parts of
the queries and keys, rebuilds both time coordinates from them in float64, and casts the scores
back before the softmax. Its scores are those of a float64 layer fed the same float32 spatial
coordinates; what remains is the rounding of the stored spatial part. Against a float64 layer on
the unrounded points (`c = 1`, `τ = 1`, 16 spatial dimensions, 12 tokens, query and key clouds at
scaled radius `a` whose directions lie within about `8/sinh(a)` of each other, worst of three
draws), the largest attention-weight error at `a = 4 / 8 / 12` is 7.5e-5 / 0.21 / 1.0 by default
and 9.4e-7 / 3.4e-5 / 1.7e-3 with the island; other draws move these maxima by up to a factor
of 2. The value aggregation still runs in float32: with `centroid_form="variance"`, in
self-attention the island's output lies
1.2e-4 from the float64 output at `a = 8` and 7.7e-3 at `a = 12` (geodesic distance), against
6e-4 to 1e-2 (depending on the draw) and 4.2 without the island. The island does not reach the
`"gemm"` centroid, the default since 1.7.0, whose float32 error depends on the values' radius alone
(next paragraph): pair `score_dtype` with `centroid_form="variance"`. Up to 1.5.0 the island also cast the
stored float32 time coordinates, which carry their own rounding into the cancelling difference,
and gained at most about 2× over the default (nothing in the attention weights at `a = 12`).

The value aggregation has its own form, `lorentz_midpoint(form=...)`, set by `centroid_form` on
`HyperbolicFullAttention` and `LorentzMLA`. `"variance"` (the default of `lorentz_midpoint`, and of
`HyperbolicFullAttention` before 1.7.0) is accurate for far-out values but costs `O(N·M·D)` work and compiles
slowly on an A100. The forward-plus-backward step of `LorentzMLA` at S = 512 takes about 55 s
against 9 s (jax 0.9.1) and did not finish at S = 2048 in 10 min; a forward-only jit at S = 512
takes about 9 min against 3 s. `HyperbolicFullAttention` at N = 512 takes 15 s against 5 s
(forward only: 12 s against 2 s). `"gemm"` (the default of
`LorentzMLA`, as in HELM, and of `HyperbolicFullAttention` since 1.7.0) is one GEMM, but in float32
it loses the centroid once the *values* pass
`a ≈ 6`, even when the scores are accurate: in 1.6.0, values at `a ≈ 9` that lie on one geodesic
ray (measured at `c = 0.5`) put the centroid 11.4 off in geodesic distance, against 6.4e-4 for
`"variance"`. bfloat16 activations (`eps` 2^16 times float32's) make both worse. For
`HyperbolicFullAttention` (float32 against float64 on the same stored input, batch 8, 128 tokens,
8 heads of width 64, inputs at scaled radius `a` with spread directions, values at about
`a + 0.35`), the median output error of `"gemm"` is 4.2e-8 / 2.4e-5 / 5.1e-4 / 2.1e-2 / 0.18 at
`a = 2 / 4 / 6 / 8 / 10`, the worst of three seeds, against 1.1e-6 or less for `"variance"`
(inputs with spread directions; 3.2e-6 or less with directions within 0.1 rad).
In the same layer `"gemm"` on the 1.7 tree takes 0.15× the forward time and 0.29× the
`value_and_grad` time of `"variance"` on the 1.6.0 tree at S = 128 and 0.12× and 0.21× at S = 512
on the CPU, both rows from one interleaved timing run. On an A100 the two rows come from one timing
campaign but from different jobs: at S = 128 two jobs on the same node (3 pairs; the
`value_and_grad` pair ratios spread from 0.60 to 0.89), at S = 1024 two jobs on two different A100
nodes, so the difference between the cards is not measured. There `"gemm"` takes about 0.63× (both
modes) at S = 128, and about 0.24× forward and 0.37× `value_and_grad` at S = 1024. Pass `centroid_form="variance"` when the values go past `a ≈ 6` in float32.

Since 1.7.0 `"gemm"` floors its normalizer at an exact lower bound. With `t_m` the values' time
coordinates and `T` the time coordinate of their weighted sum, `c·(h_0² − ‖h_s‖²) ≥ T·Σ_m w_m/t_m`
for non-negative weights and `c > 0`, with equality for coincident values, and the bound has no
cancellation. Where float32 rounding takes the GEMM value below the bound, the bound replaces it; the
correction applies to the value only, so the derivatives are the GEMM form's, evaluated at the
corrected value. This removes the catastrophic rows (a value rounded to or below zero): over 64
clusters of 16 values (dimension 32, `c = 1`) and over 13 seeds, the largest geodesic error of
coincident clusters at `a = 8` drops from 0.69–8.06 to 0.28–0.35. For clusters spread along one ray at
`a = 10` the median error drops from 1.36–1.63 to 8.3e-4–1.01 (`"variance"`: 6.8e-4): it is about 1e-3
only when more than half the rows take the floor, and 0.74 on independent clusters.
`LorentzMLA`'s centroid at `a = 10` drops from 11 to 2.9. Rows whose value
rounds above the bound keep the `eps·cosh²(a)` error, and the bound does not see angular spread, so
medians at `a = 10` are still 1.4 for coincident and for angularly spread clusters, against 7e-4 for
`"variance"`: the advice to use `"variance"` for values past `a ≈ 6` in float32 stands. In floored
rows the first derivatives improve. The second derivative in the weights was measured on coincident
clusters (4 values of dimension 8, on the seeds out of 80 where the floor binds). At `a = 8` it shows no
systematic change: over 19 seeds the median error is 0.29 and the largest 3.15, against 0.29 and 7.05
in 1.6.0. At `a = 10` the Hessian in the weights is lost in floored rows: over 53 seeds the median error
is 345 and the largest 2.5e3, against 0.14 and 3.8 in 1.6.0, whose centroid value was wrong there.
Code that needs second derivatives through a far, tight cluster should use `form="variance"`. Rows
where the floor does not bind are bit-identical to 1.6.0. The bound is one more
pinned contraction (`weights @ (1/t)`), and that is the price of the accuracy above. On an A100 against
1.6.0, the bare `lorentz_midpoint(form="gemm")` (64 groups of 512 weight rows over 512 points of ambient
dimension 65) takes 1.47× forward, on an operation that took 0.37 ms, and 1.10× `value_and_grad`.
Float32 `LorentzMLA` takes 1.07× forward and 1.05× `value_and_grad` at S = 128, and at S = 512 its
forward is not measurably different and its `value_and_grad` 0.89×. Bfloat16 `LorentzMLA` at S = 512
takes 1.17× forward, with `value_and_grad` not measurably different. `HyperbolicFullAttention` with
`centroid_form="gemm"` and 8 heads is not measurably different at S = 128, 512 and 1024, except
`value_and_grad` at S = 128 (0.87×).

`LorentzMLA(score_precision=...)` sets the precision of its two score einsums only. The default keeps
them at `HIGHEST`. A lower value (`DEFAULT` is TF32 on Ampere/Hopper) adds its own rounding to the
cancellation above. The centroid GEMM always stays at `HIGHEST`.

`LorentzMLA(score_dtype=...)` sets the dtype the scores are formed in (default `None`, the working
dtype, bit-identical to earlier releases). It is meant for bfloat16 training. A bfloat16 forward
rounds the stored time coordinates and both einsum outputs to bfloat16 before
$-q_0 k_0 + \langle q_s, k_s\rangle$ cancels, so a score is off by up to a few times
$2^{-8}\cosh(a_q)\cosh(a_k)/(c\,\tau)$. With `score_dtype=jnp.float32` the layer casts the spatial
parts of the queries and keys to float32, rebuilds both time coordinates there, runs the two score
einsums (at `score_precision`) and the scaling in float32, and casts the attention weights back to
the working dtype, so the rest of the layer stays bfloat16. On bfloat16 query and key clouds at
scaled radius $a = 2$ ($c = 1$), the largest score error against float64 drops from 5.3e-2 to
7.0e-7; at $a = 4$, from 2.4 to 4.9e-5 (score spreads 5.5 and 310). A `score_dtype` narrower than
the input dtype raises `ValueError`.

The measurement is in float32, on one `LorentzMLA` with the weights of the trained HELM-MiCE 120M
model (Zenodo record 18729608 with its trailing optimizer step undone; the released file gives the
same radii), on 256 Wikipedia rows of 2,048 tokens, on an A100, with `c = 1`. There the queries and
keys stay below scaled radius `a = 3.9` and the values below 2.83. With the score einsums at `DEFAULT`
(TF32 on Ampere/Hopper), the worst-token output error is 0.035 nats, against 0.017 nats at `HIGHEST`.
Both include the error of the TF32 Q/K/V and output projections, which follow JAX's default. With
every GEMM at `HIGHEST` it is 8.7e-4 nats. The softmax weights of the layer are off by up to 3.9e-3 at
`DEFAULT` against 2.3e-3 at `HIGHEST`. On random points, the `DEFAULT` softmax error grows with
radius: 2.6e-4 at `a = 3`, 3.9e-3 at `a = 4` and 0.16 at `a = 6` (median over 5 seeds of the per-seed
maximum, `tau = sqrt(300)`). `HIGHEST` stays at or below 2.1e-4 through `a = 6`. Forward plus backward
of the layer at 4 × 2,048 tokens took 0.74× the `HIGHEST` time (A/A 1.00). Lowering the centroid GEMM
as well was measured at 0.26 nats on the worst token (0.13 to 0.18 at positions 16 and later), which
is why it stays pinned. With bfloat16 inputs the precision setting made no material accuracy
difference (scores and centroid lowered together). So `DEFAULT` is a reasonable choice while queries
and keys stay below about `a = 4`. Past that, keep the pin. For full float32 everywhere, set
`jax_default_matmul_precision="highest"`.

#### The MLR Score at a Large Hyperplane Offset {#mlr-large-bias}

The hyperplane MLR heads (`HypRegressionHyperboloid`, `HypRegressionPV`, `HypRegressionPoincarePP`)
evaluate the reference Lorentz MLR score of Bdeir et al. 2023,

$$
\alpha = -x_0\sinh(\sqrt{c}\,r)\,\lVert z\rVert + \cosh(\sqrt{c}\,r)\,\langle z, x_s\rangle,
$$

for a hyperplane with normal `z` and offset `r`. Writing `a = √c·d` for the scaled radius of the
input point, `ρ = √c·r` for the scaled offset, and `θ` for the angle between the point and the
hyperplane normal, that is

$$
\sinh(a)\cosh(\rho)\cos\theta \;-\; \cosh(a)\sinh(\rho),
$$

an `O(1)` number near the hyperplane, assembled from parts of size up to `e^(a+|ρ|)/4`: the terms
of the dot product, which cancel among themselves, and the offset term. In our measurements **the
float32 logit of a point near a hyperplane is off by about `eps·e^(a+|ρ|)/4`**, with `eps = 2^-23`
(for `c = 1` and `‖z‖ = 1`, where the logit is a signed distance; multiply by `‖z‖/√c` otherwise).
A hyperplane far from the origin costs as many digits as an input far from the origin. The same
expression sits in the PLFC / ILNN layers, the Poincaré++ MLR (where `ρ = 2√c·r`), and
`FGGLinear`'s spacelike-`V` GEMM; the numbers below are measured on the hyperboloid head only.

| Float32 logit error | 1e-4 | 1e-3 | 1e-2 | 0.1 |
| --- | --- | --- | --- | --- |
| reached at $a + \lvert\rho\rvert \approx$ | 8.1 | 10.4 | 12.7 | 15.0 |

Measured on the hyperboloid head (CPU, `c = 1`, 15 classes with unit normals, 32 and 512
dimensions, `|ρ| ≤ a`), the largest error was 0.6–4 times this law while the law's value is below
about 2; a factor 4 is 1.4 units of `a + |ρ|`. Past that the `asinh` compresses the error, which
then grows only logarithmically. Largest logit error for inputs placed exactly on a class
hyperplane, by the largest offset `ρ` in the head (32 dimensions; draws vary by up to 1.6×):

| `a` \ `ρ` | 0 | 0.2 | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 1e-4 | 1e-4 | 5e-4 | 1e-3 | 1e-2 | 0.25 |
| 10 | 5e-4 | 9e-4 | 3e-3 | 1e-2 | 7e-2 | 2 |
| 12 | 4e-3 | 7e-3 | 3e-2 | 8e-2 | 0.5 | 3.9 |

At `ρ = 0` an error remains (the first column). Only part of it is beyond the head's reach: at
`a = 10` the float32 rounding of the stored input alone moves the exact logit by 2e-4 at 32
dimensions and by 5e-5 at 512, against a head error of 5e-4. The offset lifts the error further,
roughly in proportion to `e^|ρ|` (measured 1–7 times `e^|ρ|`).

The gradient follows the logit. Off the hyperplane, the relative error of that class's logit
gradient with respect to the input is about `|tanh δ|` times the logit error, with `δ` the scaled
signed distance from the point to the hyperplane (measured within 2 % for `a ≤ 12` and offsets up
to 2, and within a factor 0.7–1.25 up to `a = 14` and offset 4). Largest relative gradient error
for inputs within a scaled distance of 2 of their hyperplane (32 dimensions, ranges over five
seeds; up to 1.5× larger at 512 dimensions):

| largest offset | `a = 8` | 10 | 12 |
| --- | --- | --- | --- |
| 0.2 | 4.9e-5–7.2e-5 | 3.8e-4–4.4e-4 | 2.5e-3–3.3e-3 |
| 2 | 5.4e-4–8.0e-4 | 3.4e-3–6.6e-3 | 3.1e-2–4.6e-2 |

Exactly on the hyperplane the first-order term vanishes and the gradient error is far smaller (at
most 1.1e-4 at `a = 10` and 7e-3 at `a = 12` for offsets up to 2), so a measurement taken only there
understates it.

It takes a point close to a hyperplane. Far from all hyperplanes the `asinh` compresses the error:
for inputs in random directions (32 and 512 dimensions, 15 classes), 99.9 % of all logits were
within 1.1e-4 at every radius up to `a = 14` and every offset up to 8, with rare largest errors of
9e-3 at `a = 12` and 4e-2 at `a = 14`. With normalized features (`a ≲ 8`) and offsets up to 1 the
logit error stays below 1e-3; at offset 2 it reaches 2e-3–3e-3.

Neither trained head measured so far shows the error. A Lorentz ResNet-18 on CIFAR-100 (HCNN
reference code, three runs) has offsets of 0.4–0.6 with inputs up to `a = 5.7`. A Procgen
actor-critic agent trained without a radius cap (three seeds, `c = 0.1`) has offsets of at most
0.15 with inputs up to `a = 10`, so its `a + |ρ|` reaches 10.1; its largest actor-logit error was
4.6e-5. Recomputing each head at higher precision on its stored inputs changed none of the
3 × 10,000 test predictions and none of the 36,864 greedy actions.

Remedies: keep `a + |ρ|` under the value for the accuracy you need, by bounding the trunk's radius
and weight-decaying the head's bias, or run the head in float64. For that, enable x64 and build the
head on `Hyperboloid(dtype=jnp.float64)`: the head computes in its manifold's dtype, and without
x64 a float64 manifold computes in float32 with only a warning. Also rebuild the time coordinate in
float64 from the spatial part, `x_0 = √(1/c + ‖x_s‖²)`, because the offset multiplies the rounding
of a stored float32 time coordinate by `sinh|ρ|`. At `a = 10`, `ρ = 2` the largest error against the
unrounded input is 8e-3–1.6e-2 in float32, 2e-3–2.6e-3 with a float64 head on the stored point,
and 2e-4 (32 dimensions) or 5e-5 (512) with the time coordinate rebuilt, which is the rounding of
the spatial coordinates themselves. With float64 inputs as well, the law puts a logit error of 1e-3
at `a + |ρ| ≈ 30.5`; measured there it was 2e-3–6e-3. A cancellation-free half-angle form was
measured at 1.8–2.5× the cost (forward plus backward, on an H100) and not adopted.
`FGGLinear`'s spacelike `V` has a related `eps` floor on its column norm, which matters only for a
small weight column with a large bias.

#### Input Overflow {#input-overflow-fingerprint}

A hyperboloid point whose spatial part passes float32's `1.84e19` has an `inf` time coordinate
(scaled radius `a ≈ 45` at `c = 1`; see [Norms](#safe-norms) for where this ceiling comes from).
`HypLinearHyperboloidPLFC`, `HypConv2DHyperboloidILNN` and `HypLinearHyperboloidBusemann` pass the
resulting non-finite score through their sinh lift, so the loss is NaN at the minibatch where it
happens. In 1.3.0 and earlier the lift clipped it to a finite, saturated point: the loss stayed
finite and the next kernel and bias gradient was 100 % NaN.

hyperbolix adds no input-side bound here, so as not to hide the divergence. Monitor `dist_0` (or
the time coordinate) at the layer's input and bound the trunk that feeds it in your model.

#### Where Float32 Overflow Still Collapses Silently {#silent-overflow-sites}

The library lets non-finite values propagate so that a diverging model fails loudly. At the sites
below, a float32 sum of squares or a clip still turns an absurdly large finite input into a
finite point. Each needs an input at or near the float32
coordinate ceiling `√FLT_MAX ≈ 1.84e19` (see [Norms](#safe-norms)), which only an already-diverging
model reaches, so the code is left as it is.

- **Poincaré and κ-stereographic `proj`:** a finite `x` with `‖x‖ > 1.84e19` becomes the zero vector.
- **`Poincare.expmap`, `Klein.expmap`:** `‖v‖ > 1.84e19` returns a finite point: Klein the base point, Poincaré the capped Möbius double of the base point, $(1 - \varepsilon^{0.75})\,2x/(1 + c\lVert x\rVert^2)$.
- **`Hyperboloid.expmap_0`:** `‖v‖ > 1.84e19` returns the origin; a shorter `v` whose image passes the ceiling gets an `inf` time slot, as intended.
- **`HyperPPFeatureScaling`:** the mean of squares in its Flax `RMSNorm` overflows for a row with `‖x‖ > 1.84e19`; the row becomes zero, i.e. the origin after `expmap_0`.
- **`HRCBatchNorm` (train mode):** a feature whose batch sum of squares overflows equals its BatchNorm bias in every row, and its running variance becomes `inf` for good, so eval mode does the same. This starts below the ceiling, at `1.84e19/√N` for `N` rows near one value (1.15e18 at `N = 256`).
- **HRC (`HRCLayerNorm`, `HRCRMSNorm`, …):** reads only the spatial part, so the `inf` time slot of a point past the ceiling is dropped; the LayerNorm/RMSNorm mean of squares then overflows (`‖x_s‖ > 1.84e19`) and the row becomes the LayerNorm bias or the origin.
- **`lorentz_residual` (`w_y ≤ 1`):** the `4h²/c` in its normalizer, `h = sinh(√c·d(x, y)/2)`, overflows once `h > √(min(c, 1)·FLT_MAX)/2` (9.2e18 at `c = 1`), and the output is the origin — e.g. two points at spatial radius 1.5e19, 120° apart.
- **`lorentz_midpoint` with `c > 1`:** its normalizer, about `c·x₀²` times the weighted variance of the directions `x_s/x₀` (at most 1), overflows in a widely spread cloud from time coordinates of about `1.84e19/√c`, and the output is the origin. For `c ≤ 1` that is past the ceiling.
- **FHCNN `normalize=True`:** a linear output whose spatial norm exceeds 1.84e19 gets spatial part 0 and a finite time slot — a finite point off the hyperboloid; its spatial part has zero gradient (the time slot's sigmoid gate still gets one).

Up to 1.5.2 the list also held `HypLinearPoincarePP` and `HypConv2DPoincare`, whose `sinh` argument
clip at `±0.99·ln FLT_MAX ≈ ±87.8` turned an `inf` score into a finite point at the ball's edge (or a
finite tangent vector with `√c‖out‖ = 43.9`). They now compute the score and the lift without that
clip (see [Tangent Inputs](#poincare-tangent-input)): a finite input gives a finite, accurate score,
and a non-finite score gives a NaN output row. `HypLinearPoincareBusemann`'s `v_max` clip passes an
`inf` logit through as a NaN row as well.

### The Hyperboloid Origin Chart {#hyperboloid-origin-chart}

The time coordinate $x_0 = \cosh(\sqrt{c}\,d)/\sqrt{c} \approx (1 + c\,d^2/2)/\sqrt{c}$ cannot
resolve a small radius. `dist_0` and `logmap_0` therefore read the radius off the **spatial**
part:

$$
d_0(x) = \frac{\operatorname{arcsinh}(\sqrt{c}\,\lVert x_s\rVert)}{\sqrt{c}},
\qquad
\log_0(y) = \Bigl[0,\; \frac{\operatorname{arcsinh}(u)}{u}\, y_s\Bigr],\quad u = \sqrt{c}\,\lVert y_s\rVert .
$$

$\lVert \log_0(y)\rVert = d_0(y)$ holds by construction at every radius, with float32 median
relative error ≤ 1e-7 from radius 1e-6 to 40 ($c = 1$). The pairwise `dist` reads its radial gap
off the spatial part too, so float32 `dist(origin, x)` agrees with `dist_0(x)` to 3.1e-7 at every
radius from 1e-8 up; `dist_0` stays marginally cheaper and tighter. An `inf` spatial entry gives an
infinite tangent vector from `logmap_0`, not NaN. A NaN spatial entry or a NaN curvature gives NaN.
`logmap_0` never reads the time coordinate, so a NaN there still gives a finite result. Up to 1.5.2
the guards in `logmap_0` and the polar frame tested `isfinite`: `logmap_0` passed the other entries
of a point with a NaN spatial entry through unscaled and gave a finite result for a NaN curvature,
and `dist` of a NaN point was `inf`. `dist` of one point with an `inf` time coordinate is
`inf`, and of two such points NaN (1.5.2: `inf`).

### Norms: One Reduction, Gradient-Safe at Zero {#safe-norms}

The per-sample Euclidean norms in hyperbolix are either `safe_sqrt(sum(v**2))`, a single pass over
the data, or the max-scaled two-pass `safe_norm`. Both return an exact `0` with an **exactly zero**
VJP at the zero vector, where `jnp.linalg.norm`'s VJP is NaN, and both pass a non-finite input
through as `inf` rather than NaN.

The single reduction overflows once a coordinate passes $\sqrt{\texttt{finfo.max}}$
($1.84\times10^{19}$ in float32). On the hyperboloid that is scaled radius $a \approx 45$
(float32) / $356$ (float64) for `proj` and `dist_0`; `logmap_0` uses the two-pass norm and reaches
$\approx 89$ / $710$. Typical embeddings sit far inside these limits. Past the ceiling
(float32, $c = 1$) the single-reduction sites return:

| Operation | Past coordinate $1.84\times10^{19}$ |
|---|---|
| `Hyperboloid.proj`, `proj_batch` | $x_0 = \infty$, spatial part unchanged, no NaN |
| `Hyperboloid.dist_0` (both version slots) | $\infty$ |
| `spatial_to_hyperboloid` (`HTCLinear`), FHCNN linear forward | $x_0 = \infty$, no NaN |
| FGG linear forward | non-finite (NaN or $\infty$, depending on the input) |
| Poincaré and $\kappa$-stereographic `proj` (the boundary clamp) | the **origin**, a finite point with a finite (exactly zero) gradient |
| `Poincare.expmap` | the capped Möbius double of the **base point**, $(1 - \varepsilon^{0.75})\,2x/(1 + c\lVert x\rVert^2)$, a finite point (the origin, when the base is the origin) |

At the small end, the float32 square of a coordinate below $1.1\times10^{-19}$ (the square root of
the smallest normal float32) is flushed to zero (measured on CPU), so for a point whose coordinates
all lie below it, `Hyperboloid.dist_0`, Poincaré `dist_0`, and Poincaré and Klein `dist` to the
origin return 0 with a zero gradient (Klein `dist` is already off when only some coordinates lie below
it). `ProperVelocity.dist_0` and `Hyperboloid.logmap_0` use the two-pass norm and are right there.

Where a norm is a *divisor*, floor it multiplicatively **around** the square root,
`floor_at(safe_sqrt(sum(x**2)), MIN_NORM)`, not under it: under the `sqrt`, the untaken branch of
the surrounding `where` still has `sqrt'(0) = inf`, and $0 \times \infty$ is NaN. When the floored
norm feeds a $\sinh(t)/t$, floor $t$ itself, not only the denominator, or the ratio is $0$ at
$t = 0$ instead of $1$.

In your own code (all primitives are in `hyperbolix.utils.math_utils`), use `safe_norm` where you
need the full float32 exponent range, and `safe_sqrt(sum(v**2))` on hot per-sample paths.

## Storage vs. Compute Dtype

- **Compute precision** is the dtype manifold operations run in, set by the
  manifold's `dtype` (e.g. `Poincare(dtype=jnp.float64)`). Manifold methods
  cast their array arguments and the curvature `c` to it on entry, so the output
  dtype is the manifold's whatever the dtype of the points or of `c`.
- **Storage dtype** is the dtype of a layer's parameters and persistent state
  (batch-norm statistics, VQ codebooks), set by the `param_dtype` argument on
  every NN layer (default `jnp.float32`, as in Flax).

A float32 parameter entering a float64 manifold operation is promoted for that
computation only. The Riemannian optimizers run in the manifold dtype and cast
updates and momentum buffers back to the parameter's dtype.

**The recommended high-precision recipe** is float64 *compute* with float32
*storage*: full precision where the geometry needs it, at half the
parameter/optimizer-state memory:

```python
import jax.numpy as jnp
from flax import nnx
from hyperbolix.manifolds import Poincare
from hyperbolix.nn_layers import HypLinearPoincarePP

# Requires global x64 (JAX_ENABLE_X64=1) for the float64 compute path.
manifold = Poincare(dtype=jnp.float64)            # compute: float64
layer = HypLinearPoincarePP(manifold, 64, 32, rngs=nnx.Rngs(0))  # storage: float32 (default)

# Fully-float64 networks are an explicit opt-in:
layer_f64 = HypLinearPoincarePP(manifold, 64, 32, rngs=nnx.Rngs(0), param_dtype=jnp.float64)
```

!!! note "Parameter dtype rarely matters"
    Precision in hyperbolic networks is lost in the manifold operations, not
    in weight storage. Use `param_dtype=jnp.float64` only for reproducibility
    studies or numerical debugging.

## The Conformal Factor Problem

The **conformal factor** of the Poincaré ball, $\lambda(x) = 2/(1 - c\lVert x\rVert^2)$, scales
tangent vectors in the exponential and logarithmic maps and converts Euclidean gradients to
Riemannian ones.

### Exponential Growth

As points move toward the boundary ($\lVert x\rVert \to 1/\sqrt{c}$), λ(x) explodes. A point at
scaled radius $a = \sqrt{c}\,d_0$ has $\sqrt{c}\,\lVert x\rVert = \tanh(a/2)$, so
$\lambda(x) = 2\cosh^2(a/2) = 1 + \cosh a$, which grows like $e^a/2$:

```python
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

poincare = Poincare()
c = 1.0  # at c = 1 the scaled radius a is the distance from the origin

for a in [0, 2, 4, 6, 8, 10, 12, 14, 20]:
    # expmap_0(v) lands at distance 2‖v‖ from the origin, so ask for ‖v‖ = a/2
    x = poincare.expmap_0(jnp.array([a / 2, 0.0]), c=c)
    norm = jnp.linalg.norm(x)
    lambda_x = 2.0 / (1.0 - c * norm**2)
    print(f"a={a:2d}: ||x||={norm:.6f}, λ(x)={lambda_x:9.1f}, dist_0(x)={poincare.dist_0(x, c):.4f}")
```

Output:
```
a= 0: ||x||=0.000000, λ(x)=      2.0, dist_0(x)=0.0000
a= 2: ||x||=0.761594, λ(x)=      4.8, dist_0(x)=2.0000
a= 4: ||x||=0.964028, λ(x)=     28.3, dist_0(x)=4.0000
a= 6: ||x||=0.995055, λ(x)=    202.7, dist_0(x)=6.0000
a= 8: ||x||=0.999329, λ(x)=   1491.6, dist_0(x)=8.0000
a=10: ||x||=0.999909, λ(x)=  11008.7, dist_0(x)=9.9995
a=12: ||x||=0.999988, λ(x)=  81442.8, dist_0(x)=12.0008
a=14: ||x||=0.999994, λ(x)= 155344.6, dist_0(x)=12.6465
a=20: ||x||=0.999994, λ(x)= 155344.6, dist_0(x)=12.6465
```

Each step of 2 in $a$ multiplies λ by about $e^2 \approx 7.4$. Past the float32 [chart ceiling](#poincare-roundtrip-ceiling),
$a \approx 12.65$ at $c = 1$, `expmap_0` caps the point, so $a = 14$ and $a = 20$ give the same
point.

Pick the dtype from the scaled radius ([table above](#precision-requirements-by-distance)); for
float64, enable `jax_enable_x64` and use `Poincare(dtype=jnp.float64)`. `addition`, `expmap` and
the layers already project their outputs.

Near the origin, float32 accuracy depends on the backend's transcendental kernels, which are a few
ulps off; hyperbolix's own `tanh`/`atanh` wrappers (float32: odd series below 1/8, `expm1`/`log1p`
forms above) make the CPU backend match the GPU there. In the tail the float32 derivative of
`math_utils.tanh` is off by up to 9e-3 (relative) for $\lvert x\rvert$ in $[4, 6)$ and up to
9e-2 in $[6, 7.15)$, just below the output clamp. That is the same order as `jnp.tanh`'s (1.2e-2
and 0.15 there); it is left as it is, because the fix would be a custom derivative inside a
transcendental.

### The Round-Trip Ceiling {#poincare-roundtrip-ceiling}

`proj` keeps points inside $1/\sqrt{c}$ by a relative margin of `eps**0.75`
(`_gyrovector_core._max_norm`): a stored point has
$\sqrt{c}\,\lVert x\rVert \le 1 - \varepsilon^{0.75}$, and the ceiling in scaled radius is

$$
a_{\max} = \sqrt{c}\,d_0 = 2\,\mathrm{atanh}\bigl(1 - \varepsilon^{0.75}\bigr),
$$

12.65 in float32 and 27.73 in float64 at every curvature. Because of its own rounding, a stored
float32 point at the cap reads anywhere from 12.62 to 12.68, depending on its direction (`proj`,
`expmap_0` and the round trip below alike; 64 directions, $c$ from $10^{-6}$ to 100).

Until 1.5.2 the margin was absolute, $1/\sqrt{c} - \varepsilon^{0.75}$, and the ceiling moved with
the curvature as $a_{\max}(1) - \ln\sqrt{c}$: 13.80 / 28.88 at $c = 0.1$ and 10.35 / 25.42 at
$c = 100$. In float32 that margin fell below the `tanh`/`atanh` wrappers' clip at
$1 - 10\varepsilon$ for $c \lesssim 0.035$, where `logmap_0` and `dist_0` of a capped point stopped
at 14.33 with a wrong radial gradient (relative error 1.0) while the point lay farther out, and for
$c \lesssim 6\cdot10^{-5}$ it rounded away, leaving capped points on the boundary itself (from
$c \approx 10^{-4}$ the stored coordinates' own rounding already put some there). The two
margins give the same values at $c = 1$, bit for bit. For $c < 1$ the relative one lowers the
ceiling by $\ln(1/\sqrt{c})$, 1.15 at $c = 0.1$; for $c > 1$ it raises it. The curvature
gradient at a capped point changes at every $c$, $c = 1$ included: the old cap
$\sqrt{c}\,\lVert x\rVert = 1 - \sqrt{c}\,\varepsilon^{0.75}$ moved with $c$, the new one does not, so
$\partial d_0/\partial c$ of a capped Poincaré point is now $-\mathrm{atanh}(1 - \varepsilon^{0.75})/c^{1.5}$
($-13.86$ in float64 at $c = 1$, where 1.5.2 gave $-14.36$). A point that 1.5.2 capped at $c < 1$
lies past the new cap, with $1 - c\lVert x\rVert^2 \approx 2\sqrt{c}\,\varepsilon^{0.75}$. For
$c \le 0.25$ that is below the divisor floor ($\approx \varepsilon^{0.75}$, see
[Gradients at Capped Points](#poincare-divisor-floors)), and until `proj` maps the point back, the
floored divisor drops the radial term of its gradients (at $c = 0.1$, float32, the first component
of the `dist` gradient is 1.18 where the stored point's exact value is $3.0\cdot10^5$). Pass
Poincaré and Klein points stored by 1.5 at $c \le 0.25$ through `proj` once after upgrading.

Past the ceiling `expmap_0` saturates, and `logmap_0(expmap_0(v))` returns the ceiling instead of
`v`.

The margin caps the conformal factor near $1/\varepsilon^{0.75}$: 1.6e5 in float32 and 5.5e11 in
float64, at every $c$. If your embeddings need larger radii, switch to the hyperboloid or to
`ProperVelocity` rather than shrinking the margin.

### Pairwise Operations Near the Boundary {#factored-mobius-denominator}

<a id="poincare-far-pairs"></a>

The Poincaré pairwise operations are cancellation-free up to the chart ceiling; past it the ball
cannot store the point.

- **Distance.** `dist` slots 0 and 2 (the default and the metric-tensor slot) evaluate, with
  $B_x = 1 - c\lVert x\rVert^2$,

    $$
    d(x, y) = \frac{2}{\sqrt{c}}\operatorname{arcsinh}\!\left(\frac{\sqrt{c}\,\lVert x - y\rVert}{\sqrt{B_x B_y}}\right),
    $$

    which has no domain to clip. Two float32 points on opposite sides at scaled radius 7.2 each
    (true $\sqrt{c}\,d = 14.4$, $c = 1$) give 14.400112. Slot 1 (`VERSION_MOBIUS`) forms
    $(-x) \oplus y$, a point at the full pair distance, and saturates at the ceiling: 12.637 for a
    true 14.4, with gradient relative error 1.0.
- **Möbius denominator.** `logmap`, `addition` and `gyr` divide by
  $D = 1 + 2sc\langle x, y\rangle + c^2\lVert x\rVert^2\lVert y\rVert^2$. For $c > 0$
  `_mobius_denominator` evaluates it as $B_x B_y + c\lVert x + s\,y\rVert^2$, with
  $B_x = 1 - c\lVert x\rVert^2$: inside the ball a sum of two non-negative terms, so nothing
  cancels near the boundary, and a polynomial in $x$, $y$ and $c$, so its derivatives of every
  order are exact, at tiny and exactly zero operands too. `logmap` takes its length from the same
  `arcsinh` argument as `dist`: since 1.7.0 Poincaré `logmap` is
  $\operatorname{arsinhc}\bigl(c\lVert d\rVert^2/(B_x B_y)\bigr)\sqrt{B_x/(B_y D_-)}\,(B_x d - c\lVert d\rVert^2 x)$
  with $d = y - x$ and $D_- = B_x B_y + c\lVert d\rVert^2$, from three reductions and without a
  normalized direction, and it no longer inherits `addition`'s clamp for pairs farther apart than the
  cap distance (their length grows by up to $\varepsilon^{0.75}$ relative, to the right value). For $c \le 0$ (`Stereographic`) it uses the same polynomial
  wherever $\lvert t\rvert = \lvert c\rvert r_x r_y < 1/4$ ($r_x = \lVert x\rVert$), where it is
  at least $(1 - \lvert t\rvert)^2$ and cannot cancel, and near the spherical antipode only the
  factored form $(1 + t)^2 - t\,\lVert\hat x - s\,\hat y\rVert^2$ with $t = c\,r_x r_y$ and both
  norms floored at `MIN_NORM` $= 10^{-15}$, whose terms are non-negative there. Until 1.5.2 the
  factored form served every $c \le 0$ pair, and its derivatives run through the unit directions
  $\hat x$, $\hat y$ ($c = -1$, float64, $\lVert x\rVert = 0.5$): the Jacobian of `addition` with
  respect to an operand of norm 1e-16 was 2e-2 off and at 9e-16 0.18, the Hessian at an exactly
  zero operand up to about 4e14 and that of `expmap` at a zero tangent 2e14; all now agree with finite
  differences to 1e-10. In float32 its second derivative in a small operand $y$ has a relative
  error of about $\varepsilon\,r_x/r_y$ (the Hessian of $x \oplus y$ in $y$, $y$ along $x$,
  relative to its largest entry, $c = -1$, $\lVert x\rVert = 0.3$: 3 to 6 % at $\lVert y\rVert = 10^{-6}$,
  3 to 6 times its size at $10^{-8}$, 240 to 470 times at $10^{-10}$, NaN below about 1e-13). A small operand
  now reaches the factored form only next to one at $1/(4\lvert c\rvert r_y)$ or farther, that is
  near the spherical pole, where float32 second derivatives are poor under either form (the same
  Hessian 23 % off at $\lVert x\rVert = 10^3$, $\lvert t\rvert = 0.24$, under the polynomial; NaN at
  $\lVert x\rVert = 10^6$). Until
  1.5.2 the same held for $c > 0$, the Poincaré ball included (`addition` Jacobian 0.42 off at
  norm 9e-16, a Hessian 3e14 off at a zero operand, and an `expmap` Jacobian 7.9 off at a tangent of norm
  1e-20 at a base point at scaled radius 8). Up to 1.6.0, in float32 the Hessian of `expmap` in a
  small tangent was unreliable in general: NaN for norms of 1e-15 to 1e-13, wrong by orders of
  magnitude at 1e-10, off by up to order 1 at 1e-6 (0.003 to 1.4, depending on direction and model)
  and by up to a few 1e-4 at 1e-3 (float64 at norm 1e-10: 2e-6 on the Poincaré ball, 5e-5 for
  Stereographic), and the float32 Hessian of Stereographic `logmap` in its base point was NaN at
  coincident points. Since 1.7.0 Poincaré and Stereographic `expmap` evaluate short steps
  ($\theta < 1/2$, below) as a series in the signed $c\lVert v\rVert^2/B_x^2$, with no norm or
  root: every first and second derivative in $(v, x, c)$ is finite and right at $v = 0$ and at
  tangent norms 1e-20 to 1e-3, and across $c = 0$ for Stereographic; the largest error against
  finite differences is 2e-5 in float32. Neither model's `logmap` normalizes a direction any more
  (below), so their derivatives are finite and right at coincident points too.
- **Exponential map.** `Poincare.expmap` and `Stereographic.expmap` share one body. With
  $\theta = \sqrt{\lvert c\rvert}\,\lambda_x\lVert v\rVert$ the scaled length of the step, a short
  step ($\theta < 1/2$) is $x \oplus u$ written out, with $\tanh(\theta/2)/(\theta/2)$ as a series. A
  long step on the ball is assembled in the frame of $\hat v$ and the part of $x$ across it, from
  scalars in $e^{-\theta}$, and never forms the ball point $\tanh(\theta/2)\,\hat v/\sqrt c$, whose
  gap $1 - \tanh(\theta/2)$ float cannot hold. On the sphere a long step uses half angles and has no
  $\tan$ pole at $\theta = \pi$. Up to 1.6.0 `expmap` added that ball point with `addition` and
  saturated from $\theta \approx 14.3$ (float32) / 34.4 (float64), the `tanh` clip at $1 - 10\varepsilon$:
  in float32 an inward step of length 18 from scaled radius 10 landed at radius 4.34 instead of 8.0.
  It now lands at 8.0 to within 2e-3 (on a coordinate axis, step lengths 12 to 18), and in float64
  steps of 36 and 40 from radius 20 are right to about 7e-8, about 6 ulp of the output (1.6.0: 5.6
  for step 40). What remains is the rounding of the inputs:
  $\varepsilon/B_x$ relative in distance ($\varepsilon\,e^a/4$, 6.6e-4 at radius 10 in float32), and
  $\varepsilon\sinh(\theta)/2$ from the direction of $v$ relative to $x$, which the stored inputs fix only to
  about $\varepsilon$ radians and which matters for nearly antiparallel steps (0.16 at radius 10 and step 15;
  measured 5e-2 there, where 1.6.0 was 0.4 to 1.0 off). A capped result is clamped on the scalar
  $1 - c\lVert y\rVert^2$ instead of by a trailing `proj`, so its norm can exceed `proj`'s bound by a few
  eps that grow with the dimension: 2.5 / 5.8 / 11.0 / 18.6 eps at dimension 16 / 512 / 2,048 / 4,096 (float32;
  the ball's edge is 54 eps above the bound, and a later `proj` moves the point by as many ulp). The scalar
  describes the returned vector only if every consumer of $x_\perp$ reads one copy, so both Gram-Schmidt
  passes that form it are materialized (two `optimization_barrier`s). The second pass's result is read by
  the clamp (through $\lVert x_\perp\rVert^2$) and by the result; without its barrier an A100 recomputed
  $x_\perp$ in each fusion, and tiny steps exactly antiparallel to a base point at the cap landed up to 16 %
  outside the ball (1.3e6 eps above the bound). The first pass's result is read by the reduction
  $\langle x_\perp, v\rangle$ and by the second pass. When a process compiles `expmap` while the GPU is
  busy, XLA's fusion autotuner, which picks the native or the Triton emitter for each reduction by timing
  it, can choose Triton for that reduction, and the Triton kernel recomputes the first pass with other
  rounding; without a barrier on the first pass the second pass then no longer removes the component along $v$,
  and float32 results left the ball by up to 13 % (1.1e6 eps) in those processes, on every call of the
  compiled shape. With both barriers the bound holds on the GPU too: on an A100 the same test batches (tiny
  antiparallel steps from projected and unprojected base points, dimension 16 and 512) exceed it by at most
  0.77 eps; under an 8-way load, 165 freshly compiling processes per batch at dimension 16, 3 and 5 of them
  with Triton on that reduction, stayed within 0.77 and 0.44 eps (the code without the first-pass barrier,
  in 131 processes under the same load: every one of its 3 and 7 processes with that choice over the
  bound, by 1.1e6 and 8.0e5 eps); the cap excess above is at most 2.5 eps at dimension 16 to 4,096 (CPU:
  the figures above). The two barriers cost 1.08 to 1.11× in `value_and_grad` at dimension 512 on an A100
  against the same code without them, with 1.50× the compiled memory there; the forward pass and
  dimension 16 are not measurably slower. On CPU, `expmap` compiled on its own gives the same values and
  first derivatives with and without them, and its jitted second derivatives of unbatched calls move at
  rounding level (at most 1.1e-6 relative in float32 and 2.4e-15 in float64, from the second barrier; the
  first-pass barrier alone changes nothing there). Inside a larger jitted program the barriers change how XLA
  fuses the surrounding operations, so results move at rounding level: a 10-step Poincaré ResNet training run
  on CPU ends at loss 2.0986938 with the first-pass barrier and 2.0986972 without it (1.5e-6 relative). On the
  sphere, float32 against float64 is at most 6e-6 in scaled spherical distance for base radius 0 to 3.1 and
  $\theta$ from 1 to $2\pi - 0.1$.
- **Transport.** `ptransp` uses the gyration regrouped in $s = x + y$ ($= y - x$ for the transport), where each coefficient is
  $O(1 - c\lVert x\rVert^2)$ on its own; `ptransp(v, x, x)` returns `v` exactly. In
  dimension 1, where the gyration is exactly the identity, `gyration` of two operands on opposite
  sides near the chart ceiling is off by about 1e-6 to 1e-5 (relative, float64, scaled radii near
  27 and 26, $c = 0.1$), far above the inputs' rounding.
- **`apollonian_dist`** writes its $G^2$ as $B_x B_y + c\lVert x - y\rVert^2$, a sum of two
  non-negative terms.

The 1.7.0 forms of these maps, and of the hyperboloid and proper-velocity maps, were tuned on an A100.
On CPU some of them are slower than in 1.6.0, mostly rows that are faster or not measurably different
on the A100. In `value_and_grad` at dimension
512, `Poincare.expmap` runs at 1.15× (A100 1.03×, measured before the two barriers above) and `Hyperboloid.expmap` at 1.49× (A100 0.67×);
proper velocity's `ptransp` and `gyro_difference` run at 1.30 to 2.02× at dimensions 16 and 512 (A100
0.72 to 0.80× at 512, not measurably different at 16). The full list is in the 1.7.0 changelog.

### Gradients at Capped Points {#poincare-divisor-floors}

Divisors built from $B = 1 - c\lVert x\rVert^2$ are floored at half the value `proj` leaves at the
cap (`_boundary_divisor_floor`), which no projected point reaches, so the floor does not zero the
gradients of capped points. Some float32 gradients at capped points stay wrong, with relative error
up to 1.0 (1.3 for Klein `addition`): Poincaré `expmap` with respect to its base point, Poincaré `addition` with respect to
$y$, Klein `expmap` with respect to its base point, and Klein `addition` on pairs of one capped and
one free point. The floor is not the cause. For Poincaré `expmap` this is the rounding of the capped
inputs, not the formula: at capped base points (dimension 4, steps of length 0.1 to 3) the float32
Jacobian in the base point has median relative error 0.18 to 0.23 and maximum 0.81 to 0.84 in 1.7.0,
against 0.14 to 0.23 and 0.66 to 0.85 in 1.6.0.

Below the cap, the Jacobian of Poincaré `expmap` with respect to the tangent carries a relative
error of the order of $\varepsilon\lambda_x$, with $\lambda_x = 2/(1 - c\lVert x\rVert^2)$ the conformal
factor at the base point. Median relative error in float32 (for steps whose result stays below the cap,
$c = 1$ and 0.1): 2.4e-5 to 2.8e-5 at scaled radius 8, 7.8e-5 to 9.6e-5 at 10 and 2.8e-4 to 6.3e-4 at 12
(largest 3.6e-3); in float64 4.8e-9 to 6.3e-9 at 20 and 1.2e-6 to 1.5e-6 at 26. In 1.6.0 the medians were
2 to 11 times larger (float32 3.0e-3 to 3.8e-3 at 12). For long steps the limit is now the direction's
rounding, $\varepsilon\sinh(\theta)/2$, not a saturation.

### Tangent Inputs to the HNN++ and Busemann Layers {#poincare-tangent-input}

`HypRegressionPoincarePP` and `HypLinearPoincarePP` with `input_space="tangent"`,
`HypConv2DPoincare` (tangent in, tangent out), and the four Busemann layers with
`input_space="tangent"` score the tangent vector in closed form and never form the ball point.
For the Poincaré layers, with $t = \sqrt{c}\,\lVert v\rVert$, the scores use
$\lambda_x\sqrt{c}\,\langle x, \hat{z}\rangle = \sinh(2t)\,\langle v, \hat{z}\rangle/\lVert v\rVert$
and $\lambda_x - 1 = \cosh(2t)$, and `HypConv2DPoincare` maps its output back with `logmap_0` of
the lift in closed form.

These layers are therefore not bound by the ball's ceiling,
$t = \mathrm{atanh}(1 - \varepsilon^{0.75})$ ≈ 6.32 at every $c$: past it the scores keep
growing, and the conv output's norm is not capped. At $t = 8$ the float32 outputs match
float64 to about 1e-5 or better for `HypRegressionPoincarePP` (9e-7 to 1.2e-5, depending on the
draw) and to below 5e-7 for `HypConv2DPoincare` and `HypRegressionPoincareBusemann` (max-abs
error over max-abs value). `HypLinearPoincarePP` returns a ball point, so its output still stops
at the chart ceiling: at $t = 8$ its float32 output sits at scaled radius 12.66 and its float64
output at 27.73.

**Large scores.** The HNN++ score is $\mathrm{asinh}(A)$ with
$A = \sinh(T)\cos\theta\cosh(d) - \cosh(T)\sinh(d)$, where $T = 2t$ is the input's scaled radius,
$d = 2\sqrt{c}\,r$ the scaled hyperplane offset and $\theta$ the angle between $v$ and the
hyperplane normal. The factors overflow float32 once $T + \lvert d\rvert \gtrsim 89$, and so does
$\sinh(u)$ of a score $u$ past about 89 in the lift. A wide layer reaches both at default init: a
512-wide $N(0, 1)$ input gives scores up to about 100, and a 2048-wide one overflows the score
itself. Since 1.6
`HypLinearPoincarePP`, `HypRegressionPoincarePP`, `HypConv2DPoincare` and `HypVQMLRPoincare` carry
each factor past a seam of 20 as an $e^{-m}$-scaled value and take the $\mathrm{asinh}$ in log
space, element by element, with no branch that couples the rows of a batch. Below the seam
($T \le 20$ and $\lvert d\rvert \le 20$) the scores are bit-identical to 1.5.2 at $c = 1$. In
float32 at input width 2048, the score error as a fraction of the largest score has median 4e-8
and 99th percentile 2.5e-7 (64 × 2048 scores against float64; 1.5.2: 5e-2), and up to $T = 400$,
$\lvert d\rvert = 390$, where 1.5.2 returned NaN or `inf`, the scores stay within about 1e-7 of the
largest score. The error left is the float32 rounding of $\langle v, \hat z\rangle$: a few 1e-6 of
the largest score at width 512, the same as in 1.5.2, and up to 3e-3 for an input almost on a
hyperplane ($\lvert\cos\theta\rvert \lesssim 10^{-5}$). The lift of the scores onto the ball
(`HypLinearPoincarePP`) and the tangent output of `HypConv2DPoincare` start from the score $u$ with
a per-row $e^{-\max\lvert u\rvert}$ rescaling and never form $\sinh(u)$, so output directions are
exact: at default init with $N(0, 1)$ tangent input of width 512 and 2048, the smallest row cosine
between float32 and float64 outputs is 1.0000, where 1.5.2 gave row cosines as low as 0.06. A non-finite
score gives a NaN output row. At a row with $v = 0$ exactly, the Hessian of the score and its mixed
derivative in $c$ and $v$ are exact.

The log-space $\mathrm{asinh}$ carries its own derivative rule, as `math_utils.asinh` does: with
$m = \max(T - 20, 0) + \max(\lvert d\rvert - 20, 0)$ and $\tilde A = e^{-m}A$, the differential of
$\mathrm{asinh}(e^{m}\tilde A)$ is $(d\tilde A + \tilde A\,dm)/\sqrt{\tilde A^2 + e^{-2m}}$, which
never forms $A$.

One input is an exception to the numbers above: an input exactly on a hyperplane ($A = 0$ exactly)
past the seam. Its float32 score is not 0 but off by about $\varepsilon\,e^{m}$ (8e-4 at $m = 10$,
0.3 at $m = 15$, for $\lVert z\rVert = c = 1$), and for $m > m_0$, with $m_0 = 16.6$ in float32 and
36.7 in float64, it is $2\lVert z\rVert\,(m - m_0)/\sqrt{c}$, about the score of an input within one
rounding step of the hyperplane. Its derivatives degrade as well: reverse-over-reverse second
derivatives in $v$ and $r$ (`jax.grad` of `jax.grad`, `jax.jacrev` of `jax.grad`) are non-finite
from $m \approx 24$ (232 in float64), and in float32 the first derivatives and the
forward-over-reverse second derivatives (`jax.jacfwd` of `jax.grad`) lose accuracy from
$m \approx 38$ (1e-3 at $m = 40$, wrong by order 1 from $m \approx 44$), where $e^{-2m}$ approaches
the smallest normal number.

The Hyperboloid Busemann layers place $v = (0, v_s)$ at scaled radius $t = \sqrt{c}\,\lVert v_s\rVert$
and score $\sqrt{c}\,B^\omega = \log(\cosh t - \sinh t\,\langle\omega, \hat v\rangle)$. For random $\omega$ their float32 outputs and gradients stay within 1.2e-6 of float64 from
$t = 1$ to $t = 50$. One limit remains on every route: for $\omega$ within float32 rounding of
$\hat v$, the score depends on the misalignment of $\omega$ and $\hat v$ times $\sinh t$, which
float32 cannot resolve at large $t$ (at $t = 20$, $\sqrt{c}\,B$ is off by 0.1 to 3, median 0.8,
over 32 draws of $\omega$ rounded from $\hat v$).

The Busemann layers check the manifold at construction and raise a `TypeError` for a wrong one:
`HypRegressionPoincareBusemann` and `HypLinearPoincareBusemann` accept only a `Poincare`,
`HypRegressionHyperboloidBusemann` and `HypLinearHyperboloidBusemann` only a `Hyperboloid`.

### The Ganea MLR Head (`HypRegressionPoincare`) {#poincare-ganea-mlr}

`HypRegressionPoincare` scores Ganea et al.'s Eq. 25, $\lambda_p\lVert a\rVert/\sqrt{c}\cdot
\mathrm{asinh}\bigl(2\sqrt{c}\,\langle w, \hat a\rangle/(1 - c\lVert w\rVert^2)\bigr)$ with
$w = (-p) \oplus x$. Up to 1.5.2 it formed $w$ for every pair of input and class, a $(B, P, D)$
tensor whose float32 value cannot pass the ball's ceiling. For two points at scaled radius 7.5 on
opposite sides it saturated, and the float32 input gradient had the wrong sign (its radial
component −463 where the true value is +59); a kernel row of norm below 1e-15 came back inflated,
in both dtypes, by a factor that depends on the input and the base point (1.1× near the origin, up
to 33× with base points at scaled radius 2.8). Since 1.6 the Möbius denominator cancels out of the ratio, and the argument is

$$
\sqrt{c}\,\lambda_x\Bigl(\langle x, \hat a\rangle - \tfrac{\lambda_p}{2}\bigl(1 + c\lVert x\rVert^2 - 2c\langle x, p\rangle\bigr)\langle p, \hat a\rangle\Bigr),
$$

two GEMMs ($x\hat a^\top$ and $xp^\top$, pinned to `HIGHEST`) and no $(B, P, D)$ tensor: at $B = 2048$,
512 input dimensions and $P = 1000$ classes the compiled `value_and_grad` needs 80 MiB instead of
24 GiB, and at $P = 10$ it takes 0.02 of the 1.5.2 time on CPU, and 0.33 (`value_and_grad`) to 0.85 (forward) on an A100. At small radius
the scores change by rounding (at most 4.1e-7 relative to the largest entry).

One regime is worse than before. For an input $x$ close to a far base point $p$, the factor
$1 + c\lVert x\rVert^2 - 2c\langle x, p\rangle = B_p + c\lVert x - p\rVert^2$ is small but formed from
GEMM terms of size one, so it cancels: the float32 error grows as $\varepsilon\lambda_p^2$, with
$\lambda_p = 2/(1 - c\lVert p\rVert^2)$, where the per-pair Möbius form had $\varepsilon\lambda_p$.
For inputs at distance 0.1 from $p$ (dimension 16, the worst of 5 seeds), the float32 score error
as a fraction of the largest of their scores is 1.3e-5, 3.3e-4, 7e-3 and 1.1 with $p$ at scaled
radius 1.8, 3.5, 5 and 7.5, against 4e-7, 2e-6, 6e-6 and 1.3e-4 in 1.5.2. With $p$ at 7.5 the error
is as large as the scores themselves, and the input gradient is off by 8e-2 of its largest entry
(1.5.2: 1.8e-4). Float64 is unaffected. Measured against the largest score of a batch, the new
form is still the more accurate one: over 8 classes whose base points lie at the same scaled
radius, with the inputs at distance 0.1 from one of them, its largest error is 7.7e-6 of the
batch's largest score against 1.5.2's 2.6e-4 at radius 5, and 4.8e-4 against 1.2e-1 at radius 7.5.
An exactly zero kernel row scores 0 and keeps the gradient it had in 1.5.2, so a zero-initialized
or pruned row can still train.

### `PoincareBatchNorm2D`'s Batch Mean at Large Radius {#poincare-batchnorm-mean}

`PoincareBatchNorm2D` takes the batch mean with `poincare_weighted_midpoint`, the weighted Einstein
midpoint $\tfrac12 \otimes_c \bigl[\sum w\lambda x/\sum w(\lambda - 1)\bigr]$. Up to 1.5.2 it formed
the bracket, a Klein point, and projected it with `proj`, so a batch mean could not sit farther out
than the Klein chart's float32 ceiling of 6.32 and had a zero radial gradient there. For a cluster
at scaled radius 7 ($c = 1$) the float32 batch mean read 6.31–6.33 and lay 0.68 from the float64
one. Since 1.6 the midpoint is the Lorentz centroid of the lifted points, evaluated in closed form
on the ball: with $\gamma = \lambda - 1$, $A = \sum w\lambda x$ and $D = \sum w\gamma$, the mean is
$A/(D + S)$ with

$$
S^2 = D^2 - c\lVert A\rVert^2 = D \sum w\,\bigl(1/\gamma + c\,\gamma\,\lVert k - \bar k\rVert^2\bigr),
$$

$k = \lambda x/\gamma$ the Klein points and $\bar k = A/D$. The second form has only non-negative
terms for non-negative weights, so nothing cancels. It has no Klein ceiling: in float32, four
identical points at $a = 9$ return their own radius to within 2e-3, with the correct radial
derivative (2 per unit of tangent norm), and a
64-point cluster at $a = 7$ (directions within about 1e-4) gives a mean at 6.991 that lies 1.3e-4
from the float64 mean (1.0e-3 for the same cluster at $a = 9$). In float64 it agrees with
`hyperboloid_to_poincare(lorentz_midpoint(...))` of the lifted points to 1e-12. The batch norm's
train step costs 0.97 to 1.04× (forward) and 0.69 to 0.93× (`value_and_grad`) its 1.5.2 time (A100 and CPU).

The variance form needs the deviations $k - \bar k$ of every point from every midpoint, an
$(N, M, C)$ tensor for $N$ weight rows over $M$ points of dimension $C$, like `lorentz_midpoint`'s
default form. `poincare_weighted_midpoint` builds it whole up to $2^{24}$ elements (64 MiB in
float32), which covers the batch norm ($N = 1$), and in blocks of rows above that: at
$N = 512$, $M = 8192$, $C = 64$ the compiled forward needs 68 MiB of temporary memory, where 1.5.2's
Klein average, which formed no such tensor, needed 2.1 MiB. The block size is set per call, and `vmap`
runs every mapped instance's block in the same step, so the temporary memory grows with the mapped
size, also for calls below the cap. Used as an attention aggregator over 8 heads ($N = M = 1024$,
$C = 64$, `vmap` over the heads), the compiled forward needs 566 MiB and `value_and_grad` 1.1 GiB, against
2.1 and 11 MiB in 1.5.2 (XLA:CPU). No library layer calls it with more than one weight row. For one-hot weights (a codebook update) the VQ layer uses segment sums instead:
`HypVQEmbeddingPoincare.ema_update` at $K = 512$ codes, $N = 8192$, $C = 64$ takes 18 MiB and 5.4 ms
(1.5.2: 34 MiB and 28.6 ms; CPU, measured before the release merge).
Since 1.7.0 the update blends each code with its batch midpoint in one row-wise two-point midpoint
instead of $K$ separate calls. The layer's nearest-code search (the exact geodesic argmin, with the
same indices and ties as before) is one dense computation up to $2^{28}$ query-code pair elements
$N K C$ (1 GiB in float32) and runs in row blocks of tokens above that: at $K = 512$, $C = 64$ it needs
1,056 MiB of compiled temporaries for $N = 8192$, as in 1.6.0, and 1,058 MiB for $N = 32768$, where
1.6.0 needs 4,224 MiB (XLA:CPU). On an A100 the forward at $N = 8192$ over 12 pairs has median ratio
1.07× against 1.01× for the A/A run, whose range spans 0.85 to 1.28. The per-process forward time is
bimodal, 0.64 or 0.82 ms, and the dense 1.7.0 search ran in the slow mode in 7 of 12 processes, 1.6.0
in 6 of 24, so this measurement cannot tell the two releases apart. The block size is set per call, so under `vmap` the search's memory grows with the mapped size.

`form="gemm"` (opt-in, since 1.7.0) needs no $(N, M, C)$ tensor: it takes
$S^2 = D^2 - c\lVert A\rVert^2$ from the contractions that form $A$ and $D$. That difference cancels far
out, with a float32 relative rounding of about $\varepsilon\,e^{2a}/4$. In rows where it cancels
($c\lVert A\rVert^2 \ge D^2/2$, $c > 0$, non-negative weights) it is floored at the exact lower bound
$D\sum w/\gamma$, the second form above without its spread term, which is exact on coincident points.
The floor repairs the median and the outward error, not the tail: for one cluster of coincident points
(float32, $c = 1$) the median distance error is 2.4e-4 at $a = 8$ and 1.5e-3 at $a = 10$. The 90th
percentile and the largest error depend on the draw: one draw gave 0.15 / 0.26 (90th percentile / largest) at $a = 8$ and
1.3 / 1.8 at $a = 10$, another 0.20 / 0.35 and 1.39 / 1.84, where `"variance"` stays at or below about
3e-4 and 2.2e-3 to 2.3e-3. Rows that take the floor on tight far clusters lose the spread term's
derivatives. In float64 the floor binds only in a narrow window, angular spreads of about 1e-9 to 1e-8
at $a = 10$: there the first derivative in the points is off by at most 7.2e-5 relative, the mixed
second derivative in $c$ and the points by up to 0.68, and the point Hessian lacks the spread term; at
spreads of 3e-8 and more `"gemm"` equals `"variance"` in float64. Use
`"variance"` for tight groups past $a \approx 8$ or wherever second derivatives in the points matter.

## Init Scale vs. Depth

Weight-init failures on hyperbolic layers come in two flavors, and only one of
them is loud. A **too-large** init pushes outputs toward the Poincaré
boundary or far up the hyperboloid, and you see `NaN` within a few steps. A **too-small** init fails *silently*:
for a linear-in-the-matmul layer (e.g. `HTCLinear`, whose `htc` tail applies no
nonlinearity), the per-layer input-Jacobian gain is

$$
g \approx \sigma_w \cdot \sqrt{\text{fan\_in}},
$$

and a stack compounds it as $g^{\text{depth}}$. When $g < 1$, the input variation the outputs
carry shrinks geometrically until float32 rounds it away. The stack is then a constant map:
gradients are ≈0 from step 0 and training never starts, with no `NaN` or warning to point at. This
freeze was observed: `HTCLinear` with `init_bound=0.02` froze stacks of depth ≥ 2. The distance is not the cause
(`Hyperboloid.dist` resolves a spatial gap of 1e-6 in float32). A likely cause, not yet measured:
`htc` multiplies the full point, time coordinate included, so every output carries an $O(1)$
offset from $x_0 \approx 1/\sqrt{c}$, and variation smaller than $\varepsilon$ times that offset is
rounded away.

!!! warning "Fixed bounds cannot be width-independent"
    A hard-coded init bound bakes in a width: `U(-0.02, 0.02)` has
    $g \approx 0.09$ at fan-in 65 (frozen by depth 2) but $g \approx 1$ only
    near fan-in 7,500. Hold $g \approx 1$ instead by scaling with fan-in —
    e.g. `HTCLinear`'s default `init_bound = sqrt(3 / in_features)`. Layers
    followed by normalization (LayerNorm/BatchNorm absorb magnitude) tolerate
    $g > 1$; unnormalized stacks — typical in RL — do not.

See the [initialization scales table](nn-layers.md#initialization-scales) for
each layer family's default and how to recover reference inits.

## Flattening a Conv Feature Map: Use LogCat, Not `reshape` {#logcat-flatten}

At the **conv → FC boundary** of a hyperboloid CNN, an `(B, H', W', C)` feature map (one point
per pixel) must become one point per sample. `x.reshape(B, H' * W' * C)` concatenates `H'·W'`
time coordinates as if they were features. `Hyperboloid.hcat`, which stacks only the spatial parts
and rebuilds one time coordinate, stays on the manifold but inflates the radius.

<a id="hcat-time-coordinate"></a>

`hcat` builds that time coordinate from the concatenated spatial part, $\sqrt{1/c + \lVert y_s\rVert^2}$,
as `proj` does. The papers' spelling $\sqrt{\sum_i x_{i,0}^2 - (N-1)/c}$ (Qu & Zou 2022, Bdeir et al.
2023), which `hcat` used up to 1.5.2, has the same value on the sheet but cancels near the origin,
where each $x_{i,0}^2$ is $1/c$ plus a term below float32 resolution: its float32 time coordinate was
up to 70 eps off for $N = 64$ blocks, where the rebuilt one stays within about 1 eps (up to 3 eps for
wide blocks far from the origin, where the old spelling had 1.2). The Riemannian gradient is the
same for both. With the input points held fixed, the partial derivative in $c$ differs
($-1/(2c^2 t)$ against $(N-1)/(2c^2 t)$, $t$ the time coordinate), which changes the curvature
gradient only for inputs that do not depend on the trained $c$. `log_radius_concat` keeps its 1.5.2
formula: its block scaling by about $1/\sqrt{N}$ damps the cancellation (at most 2.2 eps for up to 64
blocks of up to 16 coordinates).

Since 1.7.0 the hyperboloid convolutions apply these formulas without building the patches.
`HypConv2DHyperboloid`, `HypConv2DHyperboloidFHNN` (without an activation and with dropout inactive)
and `FGGConv2D` take each patch's HCat time coordinate as $\sqrt{1/c + S}$, with $S$ a window sum of
the pixels' squared spatial norms, and multiply it by the kernel's time row next to a convolution of
the spatial coordinates; they add $0 \cdot$ (the window sum of the input time coordinates), so a
non-finite input time coordinate still makes every output that reads it NaN, as `hcat` does.
`HypConv2DHyperboloidILNN` takes each patch's LogCat time coordinate from a window sum of
$t_i^2 - 1/c$ and its spatial product from one pinned convolution. Values equal the patch path's to
rounding: measured as the largest difference over the array's largest entry, float32 outputs are within
5e-7 and gradients within 4.1e-6; element by element, small entries differ by up to 2.4e-3 in the
outputs and 0.25 in the gradients. In bfloat16 and float16 the
window sums and the time term are summed in float32 and rounded once, which keeps the native path's
median error against float64 within about 13 % of the patch path's.

The inflation is a dimension effect. For Gaussian-ish spatial parts
$\|v\|^2 \sim \chi^2_k$, so

$$
\mathbb{E}[\log \|v\|] = \tfrac{1}{2}\left(\psi(k/2) + \log 2\right),
$$

which **grows with the dimension $k$**. Concatenating $N = H' \cdot W'$ blocks widens
$k$ from $d$ to $N\,d$ and lifts the expected log spatial radius by $\approx \tfrac12 \log N$
— a radius inflation of $\approx \sqrt{H' \cdot W'}$. LogCat
(`Hyperboloid.log_radius_concat`, Shi et al. 2026 Sec. 4.3) cancels it by shrinking
every block first:

$$
s = \exp\!\left(\tfrac{1}{2}\left(\psi(d/2) - \psi(N d/2)\right)\right) \approx \frac{1}{\sqrt{N}},
$$

then recomputing the time coordinate so the result stays on the (widened) hyperboloid.

!!! warning "Why this bites harder at the FC boundary than inside a conv"
    Inside `HypConv2DHyperboloidILNN`, LogCat covers a receptive field of $N = 9$. At the
    flatten, $N$ is the **entire feature map** (tens to low hundreds), so a naive flatten
    hands the head a point an order of magnitude farther out than its init expects. The
    observed symptom, from before the MLR `asinh` clamp was removed, was an MLR head
    whose logits all sat at that clamp at step 0 with near-zero gradients. The
    symptom cleared when the flatten used LogCat.

Use `hyp_flatten2d`, which reshapes the grid to the per-sample point sequence and
applies LogCat for you:

```python
import jax
import jax.numpy as jnp
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn_layers import HypConv2DHyperboloidILNN, HypRegressionHyperboloid, hyp_flatten2d

hyperboloid, c = Hyperboloid(), 1.0
conv = HypConv2DHyperboloidILNN(
    manifold_module=hyperboloid, in_channels=17, out_channels=9,
    kernel_size=3, stride=2, rngs=nnx.Rngs(0),
)
head = HypRegressionHyperboloid(
    manifold_module=hyperboloid, in_dim=4 * 4 * 8 + 1, out_dim=10, rngs=nnx.Rngs(1),
)

v = 0.1 * jax.random.normal(jax.random.PRNGKey(2), (8, 8, 8, 17))
x = jax.vmap(jax.vmap(jax.vmap(hyperboloid.expmap_0, in_axes=(0, None)), in_axes=(0, None)), in_axes=(0, None))(
    v.at[..., 0].set(0.0), c
)                                          # (8, 8, 8, 17) on-manifold feature map

feat = conv(x, c)                          # (8, 4, 4, 9)  — 9 ambient = 8 spatial + time
flat = hyp_flatten2d(feat, hyperboloid, c)  # (8, 129)     — 4*4*8 spatial + one time
logits = head(flat, c)                     # (8, 10)
```

**Width bookkeeping.** `hyp_flatten2d` grows the ambient dimension from `A` per pixel
to `H'·W'·(A − 1) + 1`; size the head for it (`in_dim = 129` above). `hyp_avg_pool2d` keeps
the width at `A` but discards the spatial layout. Both are on the
[convolutional API page](../api-reference/nn-layers/convolutional.md#pooling-flattening-conv-fc-bridge).

## Proper Velocity: The Hyperboloid Without a Constraint

The Proper Velocity (PV) model (Chen et al. 2026) stores a point as the spatial part of a
hyperboloid point, in **unconstrained $\mathbb{R}^n$**: any finite vector is a valid point. It has
the hyperboloid's accuracy, and no better: `dist` and `logmap` go through the exact hyperboloid
lift (see [below](#pv-dist-lift)), and its tangent-space metric shares the hyperboloid's
formulation (see [below](#pv-tangent-metric)). What PV adds is convenience:

- no projection and no constraint drift after an update;
- a bounded factor $\beta_x = 1/\sqrt{1 + c\|x\|^2} \in (0, 1]$ in place of a conformal factor
  that blows up at a boundary;
- plain `optax` optimizers train PV layers without a Riemannian wrapper.

The PV distance from the origin, $d(0, x) = \mathrm{asinh}(\sqrt{c}\,\|x\|)/\sqrt{c}$, stays finite
in float32 for $\|x\|$ up to at least $10^2$ (checked by `test_pv_stability_at_large_norms`).

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import ProperVelocity

pv = ProperVelocity()
c = 1.0

# Any finite vector is a PV point; there is no boundary to project onto.
x_large = jnp.array([50.0, 0.0, 0.0])
d = pv.dist_0(x_large, c)      # asinh(50) ≈ 4.61
y = pv.logmap_0(x_large, c)    # finite tangent vector
x_rec = pv.expmap_0(y, c)      # round-trips to x_large
```

!!! note "Training PV layers"
    `HypLinearPV`, `HypConv2DPV`, and `HypRegressionPV` store their weights as plain `nnx.Param` (not `ManifoldParam`). Use a standard `nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)` — no `riemannian_adam` / `riemannian_sgd` wrapper is required.

### Where Each Model Stops

Pairwise operations hold to the scaled radius $a = \sqrt{c}\,d$ below ($c = 1$). Past it the chart
cannot represent the point, which is not a bug. The hyperboloid has no such ceiling below
$a \approx 45$, where computing its float32 time coordinate overflows; its float32 error grows
with the radius instead (the numbers are the median `dist` error for two points at the same
radius and at distance 1 from each other; see the [Overview](#overview)).
To choose a manifold by use case, see [Choosing a manifold](manifolds.md#choosing-a-manifold).

| Model | Good to $a$ (float32 / float64) | Limit |
| --- | --- | --- |
| Hyperboloid | float32 error $\propto \varepsilon\sinh a$: 5e-4 at 12, 6e-2 at 16.6 / much further | the storage floor $\varepsilon\sinh(a)/\sqrt{c}$, which reaches 1 at 16.6; the constraint can drift under Euclidean updates ([The `atol` Convention](#the-atol-convention), [Known Limitations](#hyperboloid-known-limitations)) |
| ProperVelocity | as the hyperboloid | the hyperboloid's storage floor |
| Poincaré | 12.65 / 27.73 at every $c$ | the [ball chart's ceiling](#poincare-roundtrip-ceiling); float32 is fine to $a \approx 7$ ([table](#precision-requirements-by-distance)) |
| κ-Stereographic, $c > 0$ | as Poincaré | plus the Taylor band near $c = 0$ ([below](#stereographic-near-zero-curvature)) |
| Klein | 6.32 / 13.86 at every $c$ | half the Poincaré radius, and the floor $\varepsilon\cosh^2(a)$ ([below](#klein-numerics)) |
| HalfSpace | `inf`/NaN past 88.7 / 709.8 | the floor $\approx 0.4\,(\varepsilon/2)\cosh(\sqrt{c}\,\delta)/\sqrt{c}$ ([below](#halfspace-numerics)) |

## κ-Stereographic: Numerics Near Zero Curvature {#stereographic-near-zero-curvature}

Signed curvature adds a regime the other manifolds lack: near $c = 0$ every closed form becomes
$0/0$, and `Stereographic` switches to Taylor series. This matters when you train a *signed*
learnable curvature that may cross zero.

For $c > 0$ the Poincaré sections above apply: `addition`, `gyration`, `proj` and the conformal
factor are the functions `Poincare` calls, and `dist`, `logmap` and `geodesic` use the
[asinh form](#poincare-far-pairs) of Poincaré's default `dist`. `dist` has no counterpart of
Poincaré's saturating slot 1. `geodesic(t, x, y)` stores $t \otimes ((-x) \oplus y)$, a point at
radius $t\,d$ that float32 caps once $\sqrt{c}\,t\,d$ passes the
[chart ceiling](#poincare-roundtrip-ceiling); $t = 1/2$ stays inside for any two points the ball
stores. See the [κ-Stereographic API reference](../api-reference/manifolds.md) for the sign
convention and the factor-2 flat limit.

### The Taylor Cutover Is dtype-Dependent

The curvature-generalized trig functions ($\tan_\kappa$, $\tan_\kappa^{-1}$) use their exact closed forms away from zero and a truncated Taylor series (degree 5 in $\kappa\lVert x\rVert^2$) near zero. The cutover differs by precision:

| dtype | Taylor branch used when | Why |
|-------|-------------------------|-----|
| float64 | $\lvert\kappa\rvert < 10^{-9}$ | closed forms accurate down to ~$10^{-9}$ |
| float32 | $\lvert\kappa\rvert < 10^{-5}$ | catastrophic cancellation in the closed-form **curvature gradient** below this |

In float32 the *values* stay accurate well below $10^{-5}$; it is $\partial(\cdot)/\partial c$
computed through the closed forms that degrades. The wider float32 window gives finite,
well-behaved gradients below the cutover at the cost of a seam just above it: there the curvature
gradient has relative error of order $\varepsilon/(\lvert\kappa\rvert\,\lVert x\rVert^2)$, with
median 1–2 % and worst case 8–30 % (up to 450 % for `logmap`) over 200 points with
$\lVert x\rVert \approx 0.85$, and `logmap`'s gradient changed sign on 1–2 of them.
The same error holds at every $\lvert c\rvert$ above the cutover, not only next to it, and in
every `Poincare` operation, which has no Taylor branch: with $u = \lvert c\rvert\,\lVert x\rVert^2$
it is up to about $3\varepsilon/u$, in float32 0.3 at $u = 10^{-6}$ and 3e-3 at
$u = 10^{-4}$ (`dist`, `dist_0`, `expmap_0` and `logmap_0`, $\lvert c\rvert$ from $10^{-5}$ to 1).
It matters only while every point sits that close to the origin, for example at initialization
with a learnable curvature.

The Taylor branch is additionally gated on its convergence region $\lvert\kappa\rvert\,\lVert x\rVert^2 < 0.01$: points at extreme chart radii ($\lVert x\rVert \sim 1/\sqrt{\lvert\kappa\rvert}$, e.g. spherical points far from the chart origin) always keep the exact closed form, no matter how small $\lvert\kappa\rvert$ is.

At exactly $c = 0$ the Möbius denominator's signed factorizations have the literal curvature slope
$2s\langle x, y\rangle$ for nonzero operands, so a signed learnable curvature gets a gradient of
the right sign on its flat step.

### Spherical Regime ($c < 0$) Cautions

- **The chart has no boundary, but it has a pole.** Stereographic coordinates cover the sphere minus one point; near-antipodal pairs have chart norms $\sim 1/\sqrt{\lvert c\rvert}$ and the metric shrinks accordingly. `antipode` itself is exact (closed form $x/(c\lVert x\rVert^2)$), but *optimizing through* near-antipodal configurations concentrates precision loss the same way the Poincaré boundary does.
- **`logmap` at the exact antipode of the base point is NaN** (until 1.7.0 the zero vector, a finite
  wrong answer: the map is singular there). Next to the antipode the result is accurate up to the
  conditioning, $1/\sin$ of the angle: in float32 0.01 rad short of the antipode the scaled error is
  1.2e-6 (1.6.0: 3.3e-4) for a target on the ray through the origin opposite the base point; for
  random directions it is at most 5.7e-5, with medians 6.5e-6 to 1.1e-5 (1.6.0: up to 1.3e-4).
  In float64 1e-8 rad short on a coordinate axis it is 2.2e-16 relative (1.6.0:
  1.4e-7). A base point far out in the chart keeps its accuracy: float32 relative error 1e-7 to 3e-7 at
  chart radius 1e4 to 1e8, where 1.6.0 was 7e-4 off at 1e4 and 1.5 at 1e8.
- **Distances saturate at $\pi R = \pi/\sqrt{\lvert c\rvert}$.** Gradients of `dist` vanish as a pair approaches antipodal, analogous to `atanh` saturation in the hyperbolic regime.

### Recommendations

- Use `Stereographic(dtype=jnp.float64)` when training a signed curvature that may cross zero, per Bachmann et al. (2020). Float32 is fine at fixed moderate curvature ($\lvert c\rvert \gtrsim 10^{-4}$) and moderate radii.
- With `LearnableCurvature(parameterization="identity")`, the default clamp $[-10, 10]$ includes 0 by design — a curvature crossing zero is a *feature* (the geometry interpolates hyperbolic → flat → spherical smoothly), not an error state.

## Klein: Cancellation-Free Distance on a Half-Radius Chart {#klein-numerics}

`Klein` stores points in the same Euclidean ball as `Poincare`, with the same `proj`, and its
two-point operations (`dist`, `logmap`, `ptransp`, `gyro_difference`) are cancellation-free. The
chart limits it: a Klein point reaches the boundary at half the Poincaré radius, and
$g_x = 1 - c\lVert x\rVert^2$, which every formula divides by, is only as accurate as its own
rounding. Below, $a = \sqrt{c}\,d_0$ is the scaled radius and
$\varepsilon$ the machine epsilon (1.19e-7 in float32, 2.22e-16 in float64).

### The Distance Without Cancellation

The textbook spellings lose digits: the hyperboloid form lifted to Klein takes `acosh` of a number
close to 1 for close points, and the Einstein-sum form of Zhang et al. (2026), Eq. 4, builds
$(-x)\oplus_E y$ from $O(1)$ terms that cancel. `Klein.dist` follows Zhang et al. (2026), Appendix
Eqs. 12 and 14. With $w = y - x$ (exact for close points, by Sterbenz's lemma), the Lagrange and
Einstein gamma identities give

$$
N = g_x\lVert w\rVert^2 + c\,\langle x, w\rangle^2, \qquad
S^2 = \sinh^2(\sqrt{c}\,d) = \frac{c\,N}{g_x\, g_y}, \qquad
d(x, y) = \frac{\operatorname{arsinh}(S)}{\sqrt{c}}.
$$

$N$ is a sum of two non-negative terms, and no `acosh` or `atanh` is evaluated near 1. At $x = y$,
$w$ is exactly zero, so `dist` is exactly 0 with a finite zero gradient. `logmap` and `ptransp` are
built from the same $N$.

### Measured Accuracy

Float32 relative error of `dist` (median / max over 200 pairs, dimension 8, $c = 1$), for $y$ a
step of 1 % of $x$'s Euclidean gap to the boundary, against a high-precision evaluation at the
stored points:

| $a$ | `Klein.dist` | literal `acosh` | Zhang et al. Eq. 4 (`artanh`) | $\varepsilon\cosh^2(a)$ |
|---|---|---|---|---|
| 0.5 | 3.35e-08 / 1.48e-07 | 1.18e-03 / 4.29e-03 | 5.44e-07 / 2.57e-06 | 1.5e-07 |
| 2 | 1.94e-07 / 8.29e-07 | 7.73e-02 / 1.00e+00 | 1.42e-04 / 9.33e-04 | 1.7e-06 |
| 4 | 1.19e-05 / 5.15e-05 | 1.00e+00 / 4.23e+01 | 4.33e-02 / 3.58e-01 | 8.9e-05 |
| 6 | 7.48e-04 / 3.01e-03 | 1.00e+00 / 1.04e+03 | 9.97e-01 / 9.21e+01 | 4.9e-03 |

`Klein.dist`'s error does not depend on the separation, and it stays at or below the chart
floor $\varepsilon\cosh^2(a)$ (last column, explained [below](#klein-chart-ceiling)). `Klein.logmap`'s error is the
same size. `Klein.dist` forward+backward also runs in about half the
time of the Eq. 4 spelling on an A100 (1e6 pairs; at 2,048 pairs the two do not separate).

### The Chart Ceiling and Floor {#klein-chart-ceiling}

**Ceiling.** `proj` caps $\sqrt{c}\,\lVert x\rVert$ at $1 - \varepsilon^{0.75}$, the Poincaré
ball's [margin](#poincare-roundtrip-ceiling). A Klein point has
$\sqrt{c}\,\lVert x\rVert = \tanh(a)$ where a Poincaré point has $\tanh(a/2)$, so at every $c$ the
ceiling is $a = \operatorname{atanh}(1 - \varepsilon^{0.75})$ = **6.32** in float32 and
**13.86** in float64, half the Poincaré ball's 12.65 / 27.73.

`poincare_to_klein`, `hyperboloid_to_klein` and `pv_to_klein` do not project. Because the Klein operations floor the gap $g_k$
at half its value on the margin, a mapped-in point reads at its own radius up to $a \approx 6.67$
and as 6.67 beyond (float32, every $c$; float64: 14.21). **Call `Klein.proj` after
mapping far points in**, so that the stored point is the one the operations use.

**Floor.** $g_x = 1 - c\lVert x\rVert^2 = \operatorname{sech}^2(a)$. Computing it subtracts
$c\lVert x\rVert^2 \approx 1$ from 1, so $g_x$ carries an absolute error of about $\varepsilon$,
a relative error of $\varepsilon/g_x = \varepsilon\cosh^2(a)$. The pairwise formulas and the metric
divide by $g_x$ or its square root, so this is the chart's relative error floor. It scales as
$e^{2a}$, where the Poincaré ball's and the hyperboloid's scale as $e^{a}$.

In practice, float32 `Klein` is accurate to about 1e-5 at $a = 4$ and 1e-3 at $a = 6$. For larger
radii use `Klein(dtype=jnp.float64)`, or the hyperboloid.

`Klein.expmap` evaluates its denominator as a sum of non-negative terms, so inward steps also stay near
the chart floor. It keeps the factor $c$ that the reference implementation's `_klein_expmap` omits,
so it is correct for every $c$, not only $c = 1$.

## Half-Space: Cancellation-Free Pairwise Operations {#halfspace-numerics}

`HalfSpace` (height $x_n > 0$ in the last coordinate, metric $\lVert dx\rVert^2/(c\,x_n^2)$,
origin $o = e_n/\sqrt{c}$) builds its two-point operations from $w = y - x$, which is exact in
floating point for close points. The textbook distance
$\operatorname{arcosh}\!\big(1 + \lVert y - x\rVert^2/(2x_n y_n)\big)/\sqrt{c}$ takes `acosh` of a
number close to 1 for close pairs and loses the separation. `HalfSpace.dist` evaluates the same
function as $(2/\sqrt{c})\operatorname{arsinh}(\lVert r\rVert/2)$ with
$r = \big((y - x)/\sqrt{x_n}\big)/\sqrt{y_n}$, and `logmap` builds $\theta/\sinh\theta$ from the
same $r$. In float32 at scaled separation $10^{-5}$, the
literal `acosh` has median relative error 1.00 (eager, or jitted on GPU), and `HalfSpace.dist` a median of at most 4.24e-8
at scaled radii from 0.5 to 12, $c = 1$. (The reference implementation, HTorch, uses the literal
`acosh`, and its `ptransp` is not an isometry; hyperbolix implements the correct transport.)

The remaining error is a stored point's own rounding, about
$0.4\,(\varepsilon/2)\cosh(\sqrt{c}\,\delta)/\sqrt{c}$, with $\delta$ the distance to the vertical
geodesic through $o$; along that axis it does not grow with the height.

Three cases return `inf`/NaN instead of a finite wrong value:

- the squared chord $\lVert r\rVert^2$ overflows past a scaled distance $\sqrt{c}\,d$ of 88.72 in
  float32 (709.78 in float64); past it `dist` returns `inf`, and `logmap`, `ptransp` and
  `gyro_difference` return non-finite values;
- `logmap` can return a non-finite vector earlier, once $x_n e^{\sqrt{c}\,d}$ passes the largest
  float;
- an exactly vertical upward `expmap` step longer than $\theta = \ln(1/\text{tiny})$, where tiny is
  the smallest normal number (87.34 in float32, 708.40 in float64), returns an infinite height with
  NaN horizontal coordinates. The gyro operations inherit this limit through $\exp_o$.

The reverse-mode gradient of such a step fails earlier. For an exactly vertical upward step the
float32 `jax.jacrev` of `expmap_0`, and of `gyro_difference` on a vertical pair, is not finite
from $\theta \approx 33$ on, while the value is right and float64 is finite (tried up to 80); from
$\theta \approx 44$ forward mode fails too. A step $10^{-6}$ off the vertical has a finite Jacobian.

## The `math_utils` Wrappers {#hyperbolic-function-overflow}

The manifolds call the transcendentals in `hyperbolix.utils.math_utils`, not the `jnp` builtins.
Each has a guard that changes neither value nor gradient inside its valid range:

- `cosh` and `sinh` clip their argument at $\pm 0.99\ln(\texttt{finfo.max})$ (≈ ±87.8 in float32,
  ±702.7 in float64), so the value cannot overflow. Past the clip the value is constant and the
  gradient is exactly 0.
- `acosh` floors its argument at $1 + 10\,\varepsilon$, and `atanh` clamps it to
  $\pm(1 - 10\,\varepsilon)$, where the builtin derivatives are infinite.

An argument in the clipped range means the model has already diverged. The clip only keeps that
one value finite; it is not a regime to train in.

### `asinh` and `acosh`: The Derivative Overflows Before the Value Does {#asinh-acosh-wrappers}

JAX's derivative rules for `asinh` and `acosh` are `g·rsqrt(x² + 1)` and `g·rsqrt(x² − 1)`. In
float32, `x²` overflows once $|x| > 1.84\times10^{19}$, and `rsqrt(inf)` is 0, so the derivative
comes back exactly 0.0 while the forward value is correct and no warning is raised: at
`x = 1e22`, `jax.grad(jnp.arcsinh)` returns `0.0` instead of `1e-22`. A parameter downstream of an
`asinh` whose argument grows exponentially stops moving.

The wrappers keep `jnp.arcsinh`'s forward value bit for bit and spell the derivatives as
`1/hypot(1, x)` and `1/(√(x−1)·√(x+1))`, which never form `x²`. Every
library `asinh` call site — the manifolds' `dist`/`dist_0`/`logmap` forms, `asinhc`, the
proper-velocity operations, the samplers and every MLR head — goes through the wrapper. The
hyperboloid MLR reaches this regime at a large hyperplane offset (see
[The MLR Score at a Large Hyperplane Offset](#mlr-large-bias)). In your own code, use
`math_utils.asinh` wherever the argument can grow exponentially.

This is an upstream bug, reported as
[jax-ml/jax#40634](https://github.com/jax-ml/jax/issues/40634). Once JAX stops squaring the
argument, the wrappers can go and the call sites can return to `jnp.arcsinh`.

## Lorentz Residual and Midpoint at Large Radius {#lorentz-residual-midpoint}

`lorentz_residual` (the two-point combination behind `LorentzResidual` and
`HypformerPositionalEncoding`) and `lorentz_midpoint` (the weighted aggregation behind
`HyperbolicFullAttention`, `HyperboloidGyroBatchNorm`/`ProperVelocityGyroBatchNorm`'s batch mean,
and the hyperboloid Fréchet mean) both form a raw ambient vector $h = (h_0, h_s)$ — time
coordinate $h_0$, spatial part $h_s$ — and pull it back onto the sheet by dividing by
$\sqrt{-c\,\langle h,h\rangle_L}$. The midpoint takes the absolute value
$\sqrt{c\,\lvert\langle h,h\rangle_L\rvert}$; the residual does not, so a negative weight that
makes $h$ spacelike gives NaN rather than a wrong point on the sheet. Computing that Minkowski
square directly,

$$
\langle h, h\rangle_L = -h_0^2 + \lVert h_s\rVert^2,
$$

cancels. On the sheet both terms are of size $\lVert s\rVert^2$, the squared spatial radius of the
inputs, while their difference is only $O(1/c)$, so the float32 relative error grows as
$\varepsilon_{32}\, c\, \lVert s\rVert^2$ ($\varepsilon_{32} \approx 1.19\times10^{-7}$). At
$c = 0.1$ it reaches $10^{-3}$ at a spatial radius of about 290, where the gradient's error is about
three times that of the residual's output, and past $\lVert s\rVert \sim 10^4$ the computed square
flips sign.

Hyperbolix instead evaluates $\langle h,h\rangle_L$ from exact identities, valid for any weights
as long as the inputs are on the sheet. For the residual $h = x + w\,y$ with scalar weight $w$:

$$
\langle h,h\rangle_L = -\frac{(1+w)^2}{c} - w\,\langle x-y,\; x-y\rangle_L .
$$

For the midpoint of $M$ points, write $h=\sum_m w_m x_m$, $t_m=x_{m,0}$, $z_m=x_{m,s}/t_m$,
$T=h_0$ and $\bar z=h_s/T$. The normalizer is

$$
D^2 = T\sum_m w_m\left(\frac{1}{t_m}+c\,t_m\lVert z_m-\bar z\rVert^2\right)
     = c\left(T^2-\lVert h_s\rVert^2\right),
$$

where the equality follows from the sheet identity $1-\lVert z_m\rVert^2=1/(c t_m^2)$. The
variance is evaluated from coordinate differences, so every term is non-negative for non-negative
weights. Negative weights are unsupported; an all-zero weight row returns the origin.

The residual's float32 error against float64 at $\lVert s\rVert = 10^4$ is about
$2\times10^{-5}$ on the value and $6\times10^{-4}$ on the gradient ($c = 0.1$, $x \approx y$). The
limit that remains is the difference $x - y$ itself: when two points share a direction at
$\lVert s\rVert \gtrsim 10^4$, float32 rounding swallows the subtraction before the formula sees
it, and that regime needs float64.

### Busemann Coordinates at Large Radius {#busemann-large-radius}

`Hyperboloid.busemann(x, v, c)` (the horosphere coordinate behind
`HypLinearHyperboloidBusemann`/`HypRegressionHyperboloidBusemann` and HoroPCA) is
`log(√c·arg)/√c` with `arg = x_0 - ⟨x_s, v⟩`. Along the branch aligned with the ideal direction
$v$, `x_0` and `⟨x_s,v⟩` are both $O(\cosh a)$ and nearly equal, so the literal subtraction
cancels. With $q=\langle x_s,v\rangle$ and $p=x_s-qv$, the library evaluates

$$
\mathrm{arg}=\begin{cases}
(1/c+\lVert p\rVert^2)/(x_0+q),&q\ge0,\\
x_0-q,&q<0.
\end{cases}
$$

The direction $v$ must be a unit vector: normalize learned directions before the call. At the
origin the spatial gradient is exactly $-v$ in exact arithmetic. Near the origin the value is
accurate to an absolute $\varepsilon$, not a relative one: for a point at radius 1e-8 along $v$,
float32 returns 0 where the exact value is $-10^{-8}$, while the gradient stays right. The batched score
`nn_layers.busemann_core._busemann_score`, used by the Busemann MLR/FC layers, applies the same
formula.

For a model that needs float64 only in the score, use a float64 island: cast $\hat x$ and the class
directions to float64, run the one similarity GEMM there, compute
$\mathrm{arg} = 1/(c(x_0+r)) + r(1-g)$, with $r = \lVert x_s\rVert$ and
$g = \langle \hat x_s, v\rangle$, and its `log` in float64, then cast back. This is a pattern, not
a library option; the `score_dtype` of `HyperbolicFullAttention` and `LorentzMLA` (see
[above](#attention-score-floor)) is the library's version of the same idea for the Lorentzian
score.

### HoroPCA Projection at Large Radius

`horo_projection`, the ideal-point projection behind `hyperbolix.decomposition.horopca`, preserves
every Busemann coordinate of its input, so it has the accuracy of `busemann` above. `HoroPCA`
centres its data with `Hyperboloid.gyro_difference` rather than a Lorentz-boost matrix product,
which cancels for points close to a far centre: at $a = 8$ in float32, the largest error of the
centred points is 3.7e-4 scaled nats, against 0.58 with the boost.

### Gyro-Difference and GyroBatchNorm Centering at Large Radius {#gyro-difference}

`Hyperboloid.gyro_difference(x, y, c)` computes $(\ominus x)\oplus y$, the operation
`HyperboloidGyroBatchNorm` needs to center a batch on its mean and any layer needs for the
difference of two far points. The general `addition(neg(x), y)` (the Lorentz boost
$\Lambda_{\ominus x}\,y$ — see [above](#the-hyperboloids-two-point-cancellation-failure-mode)) is
accurate almost everywhere except here: at $y \approx x$ the boost's spatial part is a sum of three
terms, each $O(e^{2a})$, that cancel at $y = x$, so its absolute error is `eps·cosh²(a)/√c` however
close $y$ is to $x$.

`gyro_difference` instead uses the transvection carrying $x$ back to the origin,

$$
(\ominus x) \oplus y = \Lambda_x^{-1} y = \mathrm{Exp}_0\big(\mathrm{PT}_{x\to 0}(\mathrm{Log}_x y)\big) ,
$$

which the polar frame evaluates with no cancellation. What limits it at $y \approx x$ is the
inputs: two float32 points whose directions are $\psi$ radians apart fix the direction of their
difference only to `eps32·√D/ψ` relative, and a result far from the origin to one ulp of its own
radius, `eps32·sinh(√c·d₀)/√c`. Measured at $a \in \{9, 12\}$, `gyro_difference` stays within
these floors, while the boost's error at $a = 9$ is 0.9 to 2.6 nats whatever the true answer.

`HyperboloidGyroBatchNorm` and `ProperVelocityGyroBatchNorm` center with `gyro_difference`. The
boost's error there is finite and plausible, not a NaN: centering 32 points at $a = 9$ with it
gives output errors up to 5.2 nats, against 4e-3 with `gyro_difference`.

Since 1.7.0 both layers centre each point once and read the batch variance and the radius they
rescale from one norm of the centred point's spatial part, with no trailing `proj`. For points on the
sheet of the call's `c` the result agrees with 1.6.0 to rounding (2.3e-13 in float64, the largest
difference over the array's largest entry). For points whose
time coordinate was built at another curvature it does not: for `c = 1` points called at `c = 0.8`
the batch variance and the outputs differ from 1.6.0's, by an amount that depends on the distribution
of the input points. At a batch point exactly at the origin, the Hessian of the batch-variance statistic, about 2e15 in
1.6.0 (through `dist`), is now right; measured through the layer output, the second derivative was
3.7e14 in 1.6.0 and is 0.876 now.

### Origin derivatives and the Cartesian chart {#origin-derivatives}

<a id="geodesic-frame"></a>

`gyro_difference` uses a Cartesian formula when either endpoint's scaled spatial radius is at most
1e-1, the inverse Lorentz boost with reconstructed time, and the stable geodesic frame otherwise.
`ptransp` (since 1.7.0) uses the closed-form geodesic transport when the base point's scaled radius
is at most 1e-1, with the input tangent's time coordinate taken as
$v_0=\langle x_s,v_s\rangle/x_0$; the base point's radial split with plain products of the target when
only the target is that close; and the geodesic frame otherwise. In the last two, the coordinate along
the base point's ray is set to its closed form where the plain form would lose more than a factor 2.
The output's time coordinate is the tangency value $\langle y_s, w_s\rangle/y_0$.

`logmap` uses the Cartesian expression when either endpoint is exactly the origin and the polar
frame otherwise. With the frame's separation $S=\sinh(\sqrt c\,d(x,y)/2)$, it uses the equivalent
spatial displacement $\operatorname{asinhc}(S)((y_s-x_s)-2S^2x_s)/\sqrt{1+S^2}$ in two cases: for
close pairs ($S\le0.5$), and at every separation for a base point $x$ with scaled spatial radius
$\sqrt c\,\lVert x_s\rVert\le$ 1e-1. At coincidence the Jacobians through spatial lifts are $+I$
for the target and $-I$ for the base.

The second case is there for the derivative, not for the value. The frame builds the result from
two legs that each depend on $\hat x_s$, whose derivative grows like $1/\lVert x_s\rVert$, and
only their sum is smooth in $x_s$. The Jacobian with respect to the base point therefore lost
about $\varepsilon/(\sqrt c\,\lVert x_s\rVert)$: in float32 a relative error of 4e-4 at scaled
radius 3e-4 and above 1 at 1e-7, with a correct value. With the displacement form it is within
1e-6. Just outside the neighbourhood the frame's error is up to 9e-6 and falls like
$1/\lVert x_s\rVert$.

A nonzero point closer to the origin than `MIN_NORM` $=10^{-15}$ is below what the frame
resolves, because it floors the radius there. `logmap` still returns the right value for such a
point, but its Jacobian with respect to that point is off by order 1. The exact origin is not
affected in `logmap`, but it is in `Hyperboloid.dist` and `ProperVelocity.dist`: with one
endpoint at the exact origin, the distance carries a constant absolute error of `MIN_NORM/2` =
5e-16 at `c = 1` (a relative error of 5e-6 at radius 1e-10), and below radius 1e-15 it comes out
a factor 1.414 too large. `Hyperboloid.sqdist` squares that distance, so it is a factor 2 too
large there. `dist_0` has no such error, so use it for a distance from the origin. In float32
the error is below rounding from radius 1e-8 up.

`tangent_norm`, `tangent_inner` and the geodesic length inside `expmap` have the same property
with respect to the base point: their radial/perpendicular split of the tangent vector divides by
$\lVert x_s\rVert$. For a base point with scaled spatial radius at most 1e-1 they take the
Cartesian form of the transport to the origin,
$v_s - \dfrac{v_0}{x_0 + 1/\sqrt c}\,x_s$ with $v_0=\langle x_s,v_s\rangle/x_0$, whose Euclidean
products are the tangent inner products at $x$. Before, the float32 Jacobian of `expmap` with
respect to such a base point was off by 7e-4 at scaled radius 1e-3 and above 1 at 1e-7 for a step
of scaled length 10, with a correct value; now it is within 1e-6. The reparameterized
`wrapped_normal_hyperboloid.sample` goes through this `expmap` at the mean. The proper-velocity
`tangent_norm`, `tangent_inner` and `expmap` do the same.

The polar frame never normalizes a direction that vanishes on a collinear pair (two points on one
ray, $y = x$ included). Its angular leg is a non-negative combination of $\hat y_s - \hat x_s$ and
$\hat x_s + \hat y_s$, which is exactly zero on both degenerate rays, so `logmap`, `ptransp` and
`gyro_difference` have correct gradients there as well as correct values. `ptransp`'s Hessian is right on
one ray too since 1.7.0 (1.6.0: 0.42 off at $y = x$ and 1.0 on the ray). Three second-derivative defects
of the frame remain, all present in 1.6.0 as well, with values and first derivatives right:

- On one ray, the Hessian in $y$ of `dist`, `logmap` and `gyro_difference` has relative error 0.3 to 0.8
  (float64; it is right 1e-3 off the ray).
- At an exactly coincident pair away from the origin, the Hessian of `logmap` has relative error 1.0 in
  float32 and float64 (measured at radius 1 and 0.3), and the second derivative of `gyro_difference`
  0.60 (radius 1).
- At and near the origin, the pure second derivative of `dist` is wrong: exactly at the origin it is
  $-4.8\cdot10^{14}$ where finite differences give $-0.885$, and at radius 1e-12 its relative error is
  5.6e-4 in float64 and 1.5e5 in float32, so in float32 the defect covers a neighbourhood of the
  origin, not only the origin itself.

Proper velocity inherits all three.

PV `logmap`, `gyro_difference` and `ptransp` inherit this through their exact lifts (below). The
tests check these derivatives against analytic or finite-difference references.

<a id="smooth-origin-maps"></a>

**Smooth origin maps.** The origin maps `expmap_0`, `logmap_0` and `scalar_mul` of the Poincaré,
Klein, proper-velocity, hyperboloid and κ-stereographic models evaluate their scale factor
$f(z)/z$ as a function of $z^2 = c\lVert v\rVert^2$ ($\lvert c\rvert\lVert v\rVert^2$ for
`Stereographic`). Below $z^2 = 1/16$ they sum the Maclaurin series in $z^2$, with 5 to 10 terms in
float32 and 8 to 17 in float64; above it they use the closed form, whose values equal 1.5.2's to
rounding (for `Stereographic`, rounding amplified by the map's conditioning near the boundary and
the pole). Every derivative in $v$, $r$ and $c$ is therefore finite and exact at the origin,
including the mixed and second derivatives in $c$ that a second-order method with a learnable
curvature takes at a ReLU-zeroed row, at origin padding or at a zero-initialized branch. Up to
1.5.2 these maps floored the norm at `MIN_NORM` $= 10^{-15}$, and in float32 the reverse-mode
$\partial^2/\partial c\,\partial v$ and $\partial^2/\partial c^2$ at $v = 0$ were NaN for Poincaré,
Klein (`expmap_0`, `scalar_mul`), proper velocity and the hyperboloid, the point Hessian at
$\lVert v\rVert = 10^{-8}$ was wrong by orders of magnitude in all five models (errors of order 1 to
10 where most true entries are of order 1e-8; even in float64 up to about 20 times its size), and a
`hyp_relu`-zeroed row fed to `Hyperboloid.logmap_0` gave a NaN $\partial^2 L/\partial c^2$. Below the
seam the float32 values are also closer to float64 than before: within 0.7 to 1.8 eps, against 1.2
to 3.8 eps. At
$c = 0$ the Poincaré, Klein and proper-velocity maps return the Euclidean limit with finite
derivatives in $c$ (1.5.2 returned NaN values there, except Klein `logmap_0`, and its float32
derivative in $c$ at the exact origin was already NaN at $c = 10^{-10}$); the hyperboloid has no
finite map at $c = 0$. `scalar_mul` with a huge $r$ and a tiny $x$ is right ($r = 10^{20}$,
$\lVert x\rVert = 10^{-25}$ in float32 gives 4.8e-6, the float64 value, where 1.5.2 gave 4.8e-11 on the
Poincaré ball and `inf` or NaN in proper velocity).

Up to 1.6.0 some float32 second derivatives were NaN while the values and first derivatives were
right. All sat at a zero or tiny tangent or difference vector away from the origin, where the maps
normalized a direction ($v/\lVert v\rVert$), which overflows float32 in the second derivative. For
`expmap(x, v)` at a base point $x \neq 0$: at $v = 0$, $\partial^2/\partial c^2$ and the
reverse-over-reverse $\partial^2/\partial c\,\partial v$ were NaN for Poincaré, proper velocity and
the hyperboloid, and for tangents of norm about 1e-15 to 1e-13 nearly every second derivative was
NaN for those three models and $\partial^2/\partial v^2$ for Stereographic; the hyperboloid's Hessian
was wrong in float64 as well (error 0.65 to 1.0). For `logmap(y, x)` with $y - x$ of norm about 1e-15
to 1e-13, every second derivative was NaN for Poincaré and Stereographic, and at $y = x = 0$
Stereographic's $\partial^2/\partial c^2$ and reverse-mode $\partial^2/\partial c\,\partial y$ were NaN
at every $c$ (measured at $c = 1$ and 0.1, and 0 and $-1$ for Stereographic). Release 1.7.0 removes
these, per model:

- **Poincaré and Stereographic `expmap`** evaluate short steps as a series in the signed
  $c\lVert v\rVert^2/B_x^2$ ([Pairwise Operations Near the Boundary](#factored-mobius-denominator)):
  every first and second derivative in $(v, x, c)$ is finite and right at $v = 0$ and at tangent norms
  1e-20 to 1e-3, and across $c = 0$ for Stereographic (largest error against finite differences 2e-5 in
  float32).
- **Poincaré and Stereographic `logmap`** normalize no direction: second derivatives are finite and
  right at coincident points and tiny separations, at every $c$ and in both dtypes (Stereographic,
  float32, $c = 0.1$, base point $x = \tanh(6)/\sqrt c\;e_1$ at scaled radius 12 and
  $y = x + 4\cdot10^{-20}\,e_2$: relative error 5e-16, where 1.6.0 was 0.39 off).
- **Hyperboloid and proper-velocity `expmap`** feed $\theta^2$ as a polynomial in $v$ into the smooth
  $\cosh(\sqrt{\cdot})$ and $\sinh(\sqrt{\cdot})/\sqrt{\cdot}$: the Hessian at $v = 0$ and at tiny tangents
  is within 1.7e-11 (float64) and 7.4e-8 (float32) of finite differences, and right for an exactly
  radial tangent, where 1.6.0 was off by 0.99 (float32) and 1.0 to 1.72 (float64) at scaled radius 1.
  In float32, 1.6.0's Hessian was NaN at tangent norms 1e-15 and 1e-13, finite but wrong (error 1.0)
  at 0 and 1e-20, and off by 1.9e3 at 1e-10, 6.7 at 1e-8 and 0.15 at 1e-6.

What remains:

- **Proper-velocity `logmap`** goes through the hyperboloid's polar frame: for $y - x$ of norm about
  1e-15 to 1e-13, its float32 $\partial^2/\partial y^2$ and $\partial^2/\partial c\,\partial y$ are NaN.
  The frame's second-derivative defects on one ray, at and near the origin and at a coincident pair
  are listed above.
- **The float32 mixed curvature derivative of Stereographic `logmap` near the boundary.**
  $\partial^2/\partial c\,\partial y$ of a far pair loses accuracy like
  $\varepsilon/B^2 \approx \varepsilon\,e^{2a}/16$, from the rounding of $\lVert y\rVert^2$; the law gives
  1.2e-3 at scaled radius 6 and 6.6e-2 at 8. Measured on 12 far pairs per $c$ ($c$ = 0.1, 1 and 2.5,
  dimension 4): at radius 6 the median error is 8e-4 to 1.0e-3 and the maximum up to 1.4e-2, at
  radius 8 the median is 2.7e-2 to 3.5e-2 and the maximum 8.2e-2 to 9.5e-2. 1.6.0 has the same limit:
  on these pairs its median is 3e-4 to 6e-4 at radius 6, 1.5 to 3 times smaller than 1.7.0's, and 3e-2
  at radius 8, the same as 1.7.0's. With FMA disabled the errors stay in the same range.
- **The closed forms of $\operatorname{arsinh}(z)/z$ and $\arctan(z)/z$ just past their series seam**
  ($\lvert z^2\rvert = 1/16$) lose float32 accuracy in the second derivative in $z^2$ (1.8e-4 relative
  just past it, 2.3e-7 just before; the second derivative in $z$ is off by about 1e-5 just past it), in
  1.6.0 too. Poincaré and Stereographic `logmap` and the origin maps use them; at
  $\lvert c\rvert < 10^{-2}$, just past the seam, $\partial^2/\partial c^2$ of Stereographic `logmap` is right
  to about 7e-5.

### ProperVelocity Through the Hyperboloid Lift {#pv-operation-lifts}

<a id="pv-dist-lift"></a>
<a id="pv-tangent-metric"></a>

Proper-velocity coordinates are the hyperboloid's spatial part, so the lift

$$
X = \Big(\sqrt{1/c + \lVert x\rVert^2},\; x\Big)
$$

is exact, and a PV tangent $v$ lifts to $(\langle x,v\rangle/X_0,\,v)$. PV `dist`, `logmap` and gyro
`addition` lift their inputs, run the hyperboloid operation, and return its spatial part; PV `expmap`,
`ptransp` and `gyro_difference` (since 1.7.0) lift only the points and call the hyperboloid's spatial
helpers on them, so they form neither the tangent's nor the result's time coordinate. No Poincaré
chart conversion is involved.
`tangent_inner`/`tangent_norm` share the hyperboloid's `radial_perp_decomposition`. So PV has the
hyperboloid's accuracy and its remaining limits, including transport of directions below float32
angular resolution.

Measured at $c = 0.5$: the float32 `dist` of a radial step of length 0.1 at $a = 10$ has relative
error 8e-7 along a coordinate axis, about the storage floor of the input pair (1.1e-4 for one
random direction, whose floor is 1.4e-5), and the unit radial tangent's
$\lvert\langle v,v\rangle - 1\rvert$ has median 5.2e-5 at $a = 12$. `dist(x, x)` and `logmap(x, x)` are
exactly 0, with a finite gradient. Code built on PV `dist` inherits this, e.g.
`utils.helpers.compute_pairwise_distances` and `nn_layers.poincare_batchnorm.frechet_variance`.
`ProperVelocityGyroBatchNorm` no longer calls it since 1.7.0: it reads the batch variance from the norm
of the centred points.

## Version Parameters

Several manifold operations have more than one formula for the same quantity. The `version_idx`
argument selects which one runs.

### Poincaré Ball Distance Versions

```python
from hyperbolix.manifolds import Poincare
import jax.numpy as jnp

poincare = Poincare()
x = jnp.array([0.1, 0.2])
y = jnp.array([0.3, 0.4])
c = 1.0

# Version 0: Direct Möbius distance (default)
d0 = poincare.dist(x, y, c, version_idx=poincare.VERSION_MOBIUS_DIRECT)

# Version 1: Möbius via addition
d1 = poincare.dist(x, y, c, version_idx=poincare.VERSION_MOBIUS)

# Version 2: metric-tensor form; `dist` runs version 0's body (identical values)
d2 = poincare.dist(x, y, c, version_idx=poincare.VERSION_METRIC_TENSOR)

print(f"Version 0: {d0:.6f}")
print(f"Version 1: {d1:.6f}")
print(f"Version 2: {d2:.6f}")
# 0 and 2 are identical; 1 agrees here but saturates on far pairs
```

| slot | `dist` | `dist_0` |
| --- | --- | --- |
| `VERSION_MOBIUS_DIRECT` (0), default | $\frac{2}{\sqrt c}\operatorname{arcsinh}\big(\sqrt c\lVert x-y\rVert/\sqrt{B_x B_y}\big)$, $B_x = 1 - c\lVert x\rVert^2$ | $\frac{2}{\sqrt c}\operatorname{atanh}(\sqrt c\lVert x\rVert)$ |
| `VERSION_MOBIUS` (1) | the norm of $(-x)\oplus y$; saturates on far pairs | same as slot 0 |
| `VERSION_METRIC_TENSOR` (2) | runs slot 0's body | the `arcsinh` form below |

#### Slot 2 Reads the Radius Through `arcsinh` {#poincare-metric-tensor-dist-0}

The metric-tensor distance is
$d_0(x) = \frac{1}{\sqrt{c}}\operatorname{acosh}\big(1 + \frac{2c\lVert x\rVert^2}{1 - c\lVert x\rVert^2}\big)$,
whose whole radial signal is a small perturbation of a leading 1: through `acosh`'s domain floor
(`1 + 10·eps`), every float32 radius below $\approx 7.7\times10^{-4}/\sqrt{c}$ would read as the same
distance, $\operatorname{acosh}(1 + 10\,\varepsilon_{32})/\sqrt{c} \approx 1.5\times10^{-3}/\sqrt{c}$, with
zero gradient. Slot 2 therefore evaluates it with the half-angle identity
$\operatorname{acosh}(1 + 2t) = 2\operatorname{arcsinh}(\sqrt{t})$,

$$
d_0(x) = \frac{2}{\sqrt{c}}\operatorname{arcsinh}\!\left(\frac{\sqrt{c}\,\lVert x\rVert}{\sqrt{1 - c\lVert x\rVert^2}}\right),
$$

whose argument is linear in the radius near the origin. Its median float32 relative error against
a 60-digit reference is below 1e-7 from radius 1e-8 to $0.9/\sqrt c$ ($c = 1$), and it equals
slot 0 to rounding. The pairwise `dist` uses the same identity with
$t = c\lVert x - y\rVert^2/\big((1 - c\lVert x\rVert^2)(1 - c\lVert y\rVert^2)\big)$; that is
slot 0's body. `dist(x, x)` is exactly 0, with gradient 0.

### Which Version to Use? {#which-version-to-use}

Use `VERSION_MOBIUS_DIRECT` (version 0), the default.

- `VERSION_METRIC_TENSOR` (version 2): for `dist` it runs slot 0's body and returns the same
  values; `dist_0`'s slot 2 is the `arcsinh` form, equal to slot 0 to rounding (see
  [above](#poincare-metric-tensor-dist-0)).
- `VERSION_MOBIUS` (version 1) saturates on far pairs: in float32 it returns 12.637 for a true
  distance of 14.4 (two points at scaled radius 7.2 on opposite sides, $c = 1$), with a gradient
  relative error of 1.0. In float64 it saturates at $\sqrt{c}\,d \approx 27.7$.
- Far points: no version helps. From $a = \sqrt{c}\,d \approx 10$, use float64 or the hyperboloid
  (see the [table](#precision-requirements-by-distance)); the ball cannot store a point past
  $a = 12.65$ (float32) / 27.73 (float64) at every $c$ (see
  [The Round-Trip Ceiling](#poincare-roundtrip-ceiling)). The hyperboloid has no such
  ceiling up to $a \approx 45$ at $c = 1$, where computing the time coordinate overflows (see
  [Input Overflow](#input-overflow-fingerprint)); its float32 error grows as $\varepsilon\sinh a$,
  to a median `dist` error of 5e-4 at $a = 12$ and 6e-2 at 16.6 for two points at the same
  radius and at distance 1 from each other (see the [Overview](#overview)). Convert with
  `isometry_mappings.poincare_to_hyperboloid`.

### Hyperboloid Distance Versions {#hyperboloid-distance-versions}

The Hyperboloid has its own two-way `version_idx`. The same two slots select an arm of both the
pairwise `dist` and the origin distance `dist_0`, which are different implementations. A
`version_idx` outside {0, 1} raises `ValueError`:

| slot | `dist` arm | `dist_0` arm | floor |
| --- | --- | --- | --- |
| `VERSION_DEFAULT` (0) | cancellation-free hyperbolic haversine | `arcsinh(√c·‖x_s‖)/√c` | none: exactly 0 at coincidence / at the origin |
| `VERSION_SMOOTHENED` (1) | the same, floored in quadrature | the same, with `‖x_s‖` floored in quadrature | `2·arcsinh(10·eps)/√c` and `arcsinh(20·eps)/√c`, equal to first order: ≈2.4e-6/√c (float32), ≈4.4e-15/√c (float64) |

```python
from hyperbolix.manifolds import Hyperboloid
import jax.numpy as jnp

hyperboloid = Hyperboloid()
x = hyperboloid.proj(jnp.array([1.0, 0.1, 0.2]), c=1.0)
y = hyperboloid.proj(jnp.array([1.0, 0.3, 0.4]), c=1.0)
c = 1.0

# VERSION_DEFAULT (0): cancellation-free hyperbolic-haversine distance — the default.
d0 = hyperboloid.dist(x, y, c, version_idx=hyperboloid.VERSION_DEFAULT)

# VERSION_SMOOTHENED (1): same evaluation, with a strictly-positive floor at coincidence.
d1 = hyperboloid.dist(x, y, c, version_idx=hyperboloid.VERSION_SMOOTHENED)
```

Use `VERSION_DEFAULT` for new code. Use `VERSION_SMOOTHENED` when a downstream `1/dist` or
`log dist` would otherwise divide by zero: coincident points then return the floor above, with a
well-defined gradient.

### Using Versions with JIT

Keep `version_idx` static (bake it into the function, or `static_argnames`): a traced index still
compiles, but every variant ends up in one `lax.switch`. Batch the single-point operations with
`jax.vmap` and compile with `jax.jit`; see [Batching & JIT](batching-jit.md#combining-vmap-and-jit)
for the patterns.

## Projection {#projection-strategies}

The library applies `proj` where its operations need it: Poincaré `addition` clamps its output,
layers such as `HypLinearPoincare` end in that `addition`, and the Riemannian optimizers move
parameters by `expmap` or retraction. Call `proj` yourself only on points you build: raw
parameters, data loaded from disk, and hand-made ambient vectors.

## Checking Manifold Constraints

### Validation Functions

Each manifold provides `is_in_manifold` for validation:

```python
from hyperbolix.manifolds import Poincare, Hyperboloid
from hyperbolix.nn_layers import spatial_to_hyperboloid
import jax.numpy as jnp

poincare = Poincare()
hyperboloid = Hyperboloid()

# Poincaré ball: c·||x||² < 1
x = jnp.array([0.5, 0.3])
assert poincare.is_in_manifold(x, c=1.0)

# Hyperboloid: -x₀² + Σxᵢ² = -1/c  (with x₀ > 0). Building the ambient point
# from its spatial part is the only way to land on the sheet exactly:
# x₀ = sqrt(||x_spatial||² + 1/c).
x_ambient = spatial_to_hyperboloid(jnp.array([0.2, 0.3, 0.1]), 1.0, 1.0)  # (dim+1,)
assert hyperboloid.is_in_manifold(x_ambient, c=1.0)
```

### The `atol` Convention {#the-atol-convention}

`is_in_manifold` and `is_in_tangent_space` take `atol: float | None = None`. Left as `None`, every
manifold resolves it through
`hyperbolix.manifolds._base.default_atol(dtype) = sqrt(finfo(dtype).eps)` — `3.45e-4` in float32,
`1.49e-8` in float64. An explicit value is used as given: it is never floored, clamped or ignored.
Ball membership tests the dimensionless residual `c||x||² - 1`, so one tolerance means the same
thing at every curvature. On the hyperboloid the check compares the stored `x₀` with
`√(1/c + ‖x_s‖²)` and uses the tolerance as both `rtol` and `atol`, so on-sheet points pass the
default at any radius (see [above](#hyperboloid-known-limitations)).

### Batch Validation

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare

poincare = Poincare()

def validate_batch(x_batch, c=1.0, atol=1e-5):
    """Check if all points in batch satisfy manifold constraint."""
    valid = jax.vmap(lambda x: poincare.is_in_manifold(x, c, atol))(x_batch)
    num_valid = jnp.sum(valid)
    total = len(x_batch)

    if num_valid < total:
        print(f"WARNING: {total - num_valid}/{total} points off manifold")
        violations = jnp.where(~valid)[0]
        print(f"Violating indices: {violations[:10]}")  # Show first 10

    return jnp.all(valid)
```

## Best Practices Summary

!!! success "Numerical Stability Checklist"
    - **Choose the dtype by the scaled radius** $a = \sqrt{c}\,d$. On the Poincaré ball, float32
      is fine to $a \approx 10$; use float64 for critical operations from there, and float64 is
      required past the float32 chart ceiling ($a \approx 12.65$ at every $c$; see the
      [table](#precision-requirements-by-distance)).
    - **For large radii, use the hyperboloid or `ProperVelocity`.** The hyperboloid's float32
      error grows as $\varepsilon\sinh a$ (median `dist` error 5e-4 at $a = 12$ and 6e-2 at 16.6
      for two points at the same radius and at distance 1; see
      [Known Limitations](#hyperboloid-known-limitations));
      `ProperVelocity` lives in unconstrained $\mathbb{R}^n$ and trains with plain `optax.adam`.
    - **Use `VERSION_MOBIUS_DIRECT` for Poincaré distance** (the default). `VERSION_MOBIUS`
      saturates on far pairs, past $\sqrt{c}\,d \approx 12.6$ in float32 and 27.7 in float64 at
      every $c$.
    - **Learn curvature with `LearnableCurvature`** (default log parameterization, bounds
      $[\texttt{init\_c}/10,\ \texttt{init\_c}\cdot10]$; its clamp passes only gradients that
      point back inside). Don't `jnp.clip` the curvature yourself: past the bound the gradient of
      `jnp.clip` is 0, and the curvature stops moving.
    - **Keep the default initializations.** A too-small init freezes a deep stack without any NaN;
      see [Initialization Scales](nn-layers.md#initialization-scales).
    - **A NaN loss is the intended signal of divergence.** Don't clip or clamp points, inputs or
      curvature to keep values finite; find where the value diverged instead (below).

## Debugging Numerical Issues

1. **Check for NaN/Inf**:
   ```python
   assert jnp.all(jnp.isfinite(x_batch)), "NaN or Inf detected in data"
   ```

2. **Verify manifold constraints** with `validate_batch` from above:
   ```python
   validate_batch(x_batch, c=1.0, atol=1e-5)
   ```

3. **Check the scaled radius** of your points against the model's limit (the
   [Quick Check](#precision-requirements-by-distance) computes it for the Poincaré ball).

4. **Switch to float64**: enable `jax.config.update("jax_enable_x64", True)` and build the
   manifold with `dtype=jnp.float64` — casting only the data does nothing, since a float32
   manifold casts its inputs back. Switching the Poincaré `version_idx` does not help (see
   [Which Version to Use?](#which-version-to-use)):
   ```python
   import jax
   import jax.numpy as jnp
   from hyperbolix.manifolds import Poincare

   jax.config.update("jax_enable_x64", True)
   poincare_f64 = Poincare(dtype=jnp.float64)
   x, y = jnp.array([0.1, 0.2]), jnp.array([0.3, 0.4])
   dist = poincare_f64.dist(x, y, 1.0)
   ```

## See Also

- [Batching & JIT](batching-jit.md): Performance optimization patterns
- [Manifolds API](../api-reference/manifolds.md): Manifold function reference
- [Training Workflows](training-workflows.md): End-to-end training examples
