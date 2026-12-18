# Utilities API

This page documents the guarded math functions for your own manifold code, the pinned matrix
product precision, the learnable curvature module, and helpers for pairwise distances and
delta-hyperbolicity.

## Math Utilities

The hyperbolic functions carry domain and overflow guards:

| Function | Guard |
|---|---|
| `acosh`, `atanh` | clamp the argument into the open domain |
| `cosh`, `sinh` | clip the argument where `exp` overflows, at `±log(finfo.max)` rounded down |
| `asinh`, `acosh` | overflow-free derivatives |

The max-scaled `safe_norm`, `safe_hypot_norm` and `safe_normalize` read the input twice and are
safe over the full float32 range; use them in your own code. Most per-sample norms in the
library use them, and a few frequently called operations (`proj`, `Hyperboloid.dist_0`,
`Poincare.expmap`, `HyperboloidHTCLinear`, `HyperboloidFHCNNLinear`, `HyperboloidFGGLinear`) use
a single reduction instead. See
[Norms: one reduction, gradient-safe at zero](../user-guide/numerical-stability/derivatives-and-curvature.md#norms-in-your-own-code).

::: hyperbolix.utils.math_utils
    options:
      show_source: true
      heading_level: 3
      members:
        - cosh
        - sinh
        - tanh
        - acosh
        - asinh
        - atanh
        - safe_norm
        - safe_normalize
        - safe_sqrt
        - safe_hypot
        - safe_hypot_norm
        - smooth_clamp
        - smooth_clamp_min
        - smooth_clamp_max
        - capped_exp

`smooth_clamp` is a differentiable clamp for your own code, for example to bound a parameter;
the library itself does not use it. `capped_exp` caps its argument at `0.99·log(finfo.max)`,
about `87.8` in float32 and `702.7` in float64, and past the cap returns a finite value with zero
gradient. It too is meant for your own code. The library does not use it: its scale parameters
and the `"log"` parameterization of `LearnableCurvature` go through plain `exp`, so that a
runaway parameter shows up as a NaN loss.

## Matmul Precision

`MATMUL_PRECISION` pins the geometry dots to `jax.lax.Precision.HIGHEST`, so that the TF32
rounding XLA:GPU uses by default does not hit the cancellations they rely on: the manifold
reductions, the midpoints, the attention scores, the MLR heads, the point-to-hyperplane layers,
and the `x @ V` product of `HyperboloidFGGLinear` and `HyperboloidFGGConv2D`. The pin is not
user-configurable, except that `HyperboloidMLA(score_precision=...)` sets the precision of its
two attention-score einsums, by default the pin.

The weight GEMMs of the other layers (`HyperboloidHTCLinear`, `HyperboloidFHCNNLinear`,
`HyperboloidFHNNLinear`, `PoincareGaneaLinear`, `HyperboloidHRCConv2D`) follow JAX's
`jax_default_matmul_precision`, which means TF32 on Ampere and Hopper GPUs. To run them in full
float32 too:

```python
import jax

# JAX-wide (jit-cache aware — changing it re-traces)
jax.config.update("jax_default_matmul_precision", "highest")

# or scoped to a block
with jax.default_matmul_precision("highest"):
    ...
```

The full list of pinned sites is in [TF32 in float32 matrix products](../user-guide/numerical-stability/precision-on-gpus.md#tf32-in-float32-matrix-products).

::: hyperbolix.utils.precision
    options:
      show_source: true
      heading_level: 3

## Learnable Curvature

`LearnableCurvature` is an `nnx.Module` that holds a Euclidean raw parameter, maps it to the
curvature `c` (`"log"`, the default: `exp(raw)`; `"softplus"`; or the signed `"identity"` for
`Stereographic`), and clamps `c`, by default to `[init_c/10, init_c·10]` for the positive
parameterizations and to `[-10, 10]` for `"identity"`. Pass `c_min=None, c_max=None` to disable
the clamp. Give your model one instance per distinct curvature, and call it in the forward pass
to obtain `c`. [Working with curvature](../user-guide/manifolds.md#working-with-curvature)
explains the parameterizations, the clamp and the per-factor use with `ProductManifold`.

`eval_from_raw(raw)` maps a given raw value to its curvature without reading the module's own
parameter. The Riemannian optimizers use it to evaluate the `c` of a `ManifoldParam` tagged with
this module from the parameter tree they update
([Riemannian optimizers](../user-guide/optimizers.md#the-legacy-ganea-exception)).

!!! note "Differs from the reference"
    geoopt's `PoincareBall` uses an unclamped `softplus` and HGCN a raw `nn.Parameter` initialized at `1.0`, where `LearnableCurvature` defaults to `parameterization="log"` (`c = exp(raw)`) for a scale-invariant gradient.
    It also clamps `c` to `[init_c / 10, init_c * 10]`, and the clamp blocks only outward gradients, so `c` is not pinned at a bound.
    `parameterization="softplus"` (geoopt's `PoincareBall`) or `"identity"` (HGCN and geoopt's `Stereographic`, signed), with `c_min=None, c_max=None`, restores the references.

::: hyperbolix.utils.curvature.LearnableCurvature
    options:
      show_source: true
      heading_level: 3

`AUTO`, the default of `c_min` and `c_max`, resolves each bound from the parameterization as
described above; `Auto` is its type.

::: hyperbolix.utils.curvature.AUTO
    options:
      heading_level: 3

::: hyperbolix.utils.curvature.Auto
    options:
      heading_level: 3

## Helper Functions

`compute_pairwise_distances` computes all pairwise distances of a point set, and `get_delta`
measures how close the data are to a tree with the Gromov delta: a delta near 0 means a
tree-like, hyperbolic structure. The relative delta divides the delta by the diameter of the
point set.

::: hyperbolix.utils.helpers
    options:
      show_source: true
      heading_level: 3
      members:
        - compute_pairwise_distances
        - compute_hyperbolic_delta
        - get_delta

### Usage Example

```python
import jax
from hyperbolix.manifolds import Poincare
from hyperbolix.utils.helpers import compute_pairwise_distances, get_delta

poincare = Poincare()
points = jax.random.normal(jax.random.PRNGKey(0), (100, 2)) * 0.3
points = jax.vmap(poincare.proj, in_axes=(0, None))(points, 1.0)

dist_matrix = compute_pairwise_distances(points, poincare, 1.0)  # (100, 100)

delta, diameter, rel_delta = get_delta(
    points,
    poincare,
    1.0,
    sample_size=50,  # at most this many points are used (default 1500); smaller is faster
    key=jax.random.PRNGKey(42),  # used only when len(points) > sample_size
)

# To jit a helper, close over the manifold:
distances_jit = jax.jit(lambda p, c: compute_pairwise_distances(p, poincare, c))
```

## References

- Gromov, M. (1987). "Hyperbolic groups." (the Gromov delta)

See also the [Manifolds API](manifolds.md) and the
[numerical-stability guide](../user-guide/numerical-stability/index.md).
