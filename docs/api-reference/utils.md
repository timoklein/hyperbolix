# Utilities API

Utility functions for hyperbolic deep learning.

## Math Utilities

The hyperbolic functions carry domain and overflow guards:

| Function | Guard |
|---|---|
| `acosh`, `atanh` | clamp the argument into the open domain |
| `cosh`, `sinh` | clip the argument at `±0.99·log(finfo.max)` |
| `asinh`, `acosh` | overflow-free derivatives |

Most per-sample norms in the library use the max-scaled `safe_norm`, `safe_hypot_norm` and
`safe_normalize`. They read the input twice and are safe over the full float32 range; use them in
your own code. A few frequently called operations use a single reduction instead: `proj`,
`Hyperboloid.dist_0`, `Poincare.expmap`, `HyperboloidHTCLinear`, `HyperboloidFHCNNLinear` and
`HyperboloidFGGLinear`. See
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

### Usage Example

```python
from hyperbolix.utils.math_utils import acosh
import jax.numpy as jnp

x = jnp.array([1.5, 2.0, 10.0])
y = acosh(x)  # argument clamped into the open domain near 1.0
```

`smooth_clamp` is a differentiable clamp for your own code, for example to bound a parameter. The
library itself does not use it.

`capped_exp` caps its argument at `0.99·log(finfo.max)`, about `87.8` in float32 and `702.7` in
float64. Past the cap it returns a finite value with zero gradient. It is meant for your own
code. The library's layers do not use it, so that a runaway scale parameter shows up as a NaN
loss.

## Matmul Precision

`MATMUL_PRECISION` pins the geometry dots to `jax.lax.Precision.HIGHEST`, so that the TF32
rounding XLA:GPU uses by default does not hit the cancellations they rely on. The pinned dots are
the manifold reductions, the midpoints, the attention scores, the MLR heads, the
point-to-hyperplane layers, and the `x @ V` product of `HyperboloidFGGLinear` and
`HyperboloidFGGConv2D`. The pin is not user-configurable, with one exception:
`HyperboloidMLA(score_precision=...)` sets the precision of its two attention-score einsums, and
defaults to the pin.

The weight GEMMs of the other layers (`HyperboloidHTCLinear`, `HyperboloidFHCNNLinear`,
`HyperboloidFHNNLinear`, `PoincareGaneaLinear`, `HyperboloidHRCConv2D`) pass no `precision`.
They follow JAX's `jax_default_matmul_precision`, which means TF32 on Ampere and Hopper GPUs. To
run them in full float32 too, set:

```python
import jax

# JAX-wide (jit-cache aware — changing it re-traces)
jax.config.update("jax_default_matmul_precision", "highest")

# or scoped to a block
with jax.default_matmul_precision("highest"):
    ...
```

The full list of pinned sites is in [TF32 on Ampere and Hopper GPUs](../user-guide/numerical-stability/precision-on-gpus.md#tf32-in-float32-matrix-products).

::: hyperbolix.utils.precision
    options:
      show_source: true
      heading_level: 3

## Learnable Curvature

`LearnableCurvature` is an `nnx.Module` that holds a Euclidean raw parameter, maps it to the
curvature `c`, and clamps `c` to `[c_min, c_max]`. The map is set by `parameterization`:

| `parameterization` | `c` | Default clamp |
|---|---|---|
| `"log"` (default) | `exp(raw)`, positive | `[init_c/10, init_c·10]` |
| `"softplus"` | `softplus(raw)`, positive | `[init_c/10, init_c·10]` |
| `"identity"` | `raw`, signed, for `Stereographic` | `[-10, 10]` |

Pass `c_min=None, c_max=None` to disable the clamp. Start with an `init_c` between `0.1` and
`1.0`; the best value depends on the problem. Give your model one instance per distinct
curvature, and call it in the forward pass to obtain `c`.

`eval_from_raw(raw)` maps a given raw value to its curvature without reading the module's own
parameter. The Riemannian optimizers use it to evaluate the `c` of a `ManifoldParam` tagged with
this module from the parameter tree they update (see the
[optimizer guide](../user-guide/optimizers.md)).

!!! note "Differs from the reference"
    geoopt's `PoincareBall` uses an unclamped `softplus` and HGCN a raw `nn.Parameter` initialized at `1.0`, where `LearnableCurvature` defaults to `parameterization="log"` (`c = exp(raw)`) for a scale-invariant gradient.
    It also clamps `c` to `[init_c / 10, init_c * 10]`, and the clamp blocks only outward gradients, so `c` is not pinned at a bound.
    `parameterization="softplus"` (geoopt's `PoincareBall`) or `"identity"` (HGCN and geoopt's `Stereographic`, signed), with `c_min=None, c_max=None`, restores the references.

::: hyperbolix.utils.curvature.LearnableCurvature
    options:
      show_source: true
      heading_level: 3

`AUTO` is the default of `c_min` and `c_max`: it resolves each bound from the parameterization, as
described above. `Auto` is its type.

::: hyperbolix.utils.curvature.AUTO
    options:
      heading_level: 3

::: hyperbolix.utils.curvature.Auto
    options:
      heading_level: 3

### Usage Example

```python
from flax import nnx
import optax
from hyperbolix import LearnableCurvature
from hyperbolix.nn import HyperboloidPLFCLinear


class Model(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.curvature = LearnableCurvature(  # one per distinct c
            init_c=1.0,
            parameterization="log",  # default; or "softplus"
        )
        self.fc = HyperboloidPLFCLinear(
            in_dim=33,
            out_dim=65,
            rngs=rngs,
            input_space="manifold",
        )

    def __call__(self, x):
        c = self.curvature()  # positive, clamped to [init_c / 10, init_c * 10]
        return self.fc(x, c)


# Updated by any standard Euclidean optimizer — no Riemannian optimizer needed.
model = Model(nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

See the [Manifolds User Guide — Working with Curvature](../user-guide/manifolds.md#working-with-curvature) for the full discussion of parameterizations, clamping, the `nnx.scan` sharing rule, and per-factor `ProductManifold` usage.

## Helper Functions

Helper utilities for distance computation and delta-hyperbolicity analysis.

::: hyperbolix.utils.helpers
    options:
      show_source: true
      heading_level: 3
      members:
        - compute_pairwise_distances
        - compute_hyperbolic_delta
        - get_delta

### Usage Examples

#### Pairwise Distances

```python
import jax
import jax.numpy as jnp
from hyperbolix.utils.helpers import compute_pairwise_distances
from hyperbolix.manifolds import Poincare

poincare = Poincare()

# Set of points on Poincaré ball
points = jnp.array([[0.1, 0.2], [0.3, -0.1], [-0.2, 0.4], [0.0, 0.0]])

# Compute all pairwise distances
dist_matrix = compute_pairwise_distances(points, poincare, 1.0)

# Result: (4, 4) matrix of distances
print(dist_matrix.shape)  # (4, 4)
```

#### Delta-Hyperbolicity

Measure how "hyperbolic" a dataset is using the Gromov delta metric:

```python
import jax
import jax.numpy as jnp
from hyperbolix.utils.helpers import get_delta
from hyperbolix.manifolds import Poincare

poincare = Poincare()

# Generate random points
key = jax.random.PRNGKey(0)
points = jax.random.normal(key, (100, 2)) * 0.3

# Project to Poincaré ball
points_proj = jax.vmap(poincare.proj, in_axes=(0, None))(points, 1.0)

# Compute delta-hyperbolicity
delta, diameter, rel_delta = get_delta(
    points_proj,
    poincare,
    1.0,
    sample_size=500,  # at most this many points are used (default 1500)
    key=jax.random.PRNGKey(42),  # Only used when len(points) > sample_size
)

print(f"Delta: {delta:.4f}")
print(f"Diameter: {diameter:.4f}")
print(f"Relative delta: {rel_delta:.4f}")
```

The Gromov delta measures how close the data are to a tree. A delta near 0 means a tree-like,
hyperbolic structure, and a larger delta a less tree-like one. The relative delta divides the
delta by the diameter of the point set.

## Performance Tips

!!! tip "JIT Compilation"
    The helpers can be jitted by closing over the manifold, as below:

    ```python
    import jax
    from hyperbolix.manifolds import Poincare
    from hyperbolix.utils.helpers import compute_pairwise_distances

    poincare = Poincare()


    @jax.jit
    def compute_all_distances(points, c):
        return compute_pairwise_distances(points, poincare, c)
    ```

!!! note "Subsampling"
    For large datasets, a smaller `sample_size` makes delta-hyperbolicity faster:

    ```python
    delta, diameter, rel_delta = get_delta(
        points,
        poincare,
        1.0,
        sample_size=100,  # default sample_size is 1500
        key=jax.random.PRNGKey(42),
    )
    ```

## References

- Gromov, M. (1987). "Hyperbolic groups." (the Gromov delta)

See also:

- [Manifolds API](manifolds.md): Core geometric operations
- [Numerical Stability Guide](../user-guide/numerical-stability/index.md): Best practices
