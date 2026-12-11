# Manifolds

This page helps you choose a model of hyperbolic space, set its curvature, map Euclidean
features onto it and convert between models. The
[Manifolds API reference](../api-reference/manifolds.md) lists every method with its signature.

## Choosing a manifold

The models differ in how far from the origin a float32 point can lie and in which layers exist
for them. The reach is given as the scaled radius `a = √c · d(0, x)`, as on
[Limits by manifold](numerical-stability/limits-by-manifold.md#how-far-each-model-reaches).

| Manifold | Choose it when | Float32 reach | Layers |
|---|---|---|---|
| `Hyperboloid` | you want unbounded hyperbolic space, or the widest choice of architectures (CNNs, transformers, mixture of experts) | no fixed ceiling: the rounding of a stored point grows with `a`, and coordinates overflow near `a ≈ 45` ([Hyperboloid](numerical-stability/limits-by-manifold.md#hyperboloid)) | linear (`HyperboloidHTCLinear`, `HyperboloidFGGLinear`, `HyperboloidPLFCLinear`, `HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear`, `HyperboloidBusemannLinear`), 2D convolutions, attention, `HyperboloidMLA`, `HyperboloidMoE`, `HyperboloidEmbedding`, normalization, residual, positional encodings |
| `ProperVelocity` | you want unconstrained $\mathbb{R}^n$ coordinates, with no projection step and no drift off a constraint | as `Hyperboloid`, because every operation converts exactly to the hyperboloid and back ([Proper velocity](numerical-stability/limits-by-manifold.md#proper-velocity)) | `PVLinear`, `PVConv2D`, `PVMLR`, `PVGyroBatchNorm`, `PVGyroRMSNorm` |
| `Poincare` | you want a bounded conformal ball: hierarchies of bounded depth, visualization, HNN++ and Poincaré ResNet models | `a = 12.65`; beyond it a point cannot be told from the boundary ([Poincaré ball](numerical-stability/limits-by-manifold.md#poincare-ball)) | linear (`PoincarePPLinear`, `PoincareBusemannLinear`, `PoincareGaneaLinear`), `PoincarePPConv2D`, MLR heads, `PoincareBatchNorm2D`, `PoincareGyroRMSNorm`, vector quantization (`PoincareVQEmbedding`, `PoincareVQMLR`) |
| `Klein` | you need geodesics that are straight chords, or the closed-form Einstein midpoint `einstein_midpoint` | `a = 6.32`; the error is already 1e-3 at `a = 6` ([Klein](numerical-stability/limits-by-manifold.md#klein)) | none: manifold operations and isometry maps only |
| `HalfSpace` | you work with horospheres centered at infinity (`x_n = const`) or with vertical geodesics | pair distances up to `√c · d = 88.7`; the accuracy depends on the distance from the vertical axis through `e_n / √c` ([Half-space](numerical-stability/limits-by-manifold.md#half-space)) | none: manifold operations and isometry maps only |
| `Stereographic` | you have spherical or cyclic data, or want to learn the sign of the curvature: hyperbolic (`c > 0`), flat (`c = 0`) or spherical (`c < 0`) | as `Poincare` for `c > 0`; for `c < 0` there is no boundary, but the antipode of the origin cannot be represented ([Stereographic](numerical-stability/limits-by-manifold.md#stereographic)) | none: manifold operations only |
| `ProductManifold` | your data mixes structures, such as trees, cycles and flat subspaces, in one product space | set by each factor's own model and dtype ([Limits by manifold](numerical-stability/limits-by-manifold.md#how-far-each-model-reaches)) | none: manifold operations with one curvature per factor |

If you are unsure, start with `Hyperboloid()`, or with `ProperVelocity()` when you want
unconstrained coordinates. Treat the curvature `c` as a hyperparameter between 0.1 and 1.0; the
best value depends on the problem.

## Dimension and curvature conventions

Every dimension argument equals the last axis of the tensor you pass or receive. On the
hyperboloid this is the ambient dimension `d + 1`, with the time coordinate at index 0, for every
`Hyperboloid` layer, normalization, pooling and positional encoding. On `Poincare`,
`ProperVelocity`, `Klein`, `HalfSpace`, `Stereographic` and `Euclidean` it is the spatial
dimension `d`. The exceptions are widths that never appear on a tensor you pass: the head and
latent widths inside `HyperboloidMLA`, and the hidden width `inter_dim` of `HyperboloidSwiGLU` and
`HyperboloidMoE`. Their classes document them.

Every manifold takes the curvature `c` at call time, including `Euclidean`, which accepts `c`
and ignores it. A positive `c` means sectional curvature `-c`, so a larger `c` is more curved.
`Stereographic` extends this convention across zero: `c > 0` is hyperbolic and matches
`Poincare`, `c = 0` is Euclidean, and `c < 0` is spherical.

!!! note "Differs from the reference (`Stereographic`)"
    Bachmann et al. (2020) and geoopt parameterize the stereographic model by
    sectional curvature `κ` (`κ > 0` spherical, `κ < 0` hyperbolic). Hyperbolix
    uses `c = -κ` so `Stereographic` shares the library-wide `c > 0` hyperbolic
    convention with `Poincare`. Pass `-κ` as `c` to match the paper.

## Working with curvature

### Static vs. learnable

A manifold is a plain Python class, not an `nnx.Module`, and it stores no curvature: pass `c`
at every geometry or layer call. For a learnable curvature, put one `LearnableCurvature` module
on your model for each distinct curvature:

```python
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.manifolds import Hyperboloid, Poincare
from hyperbolix.nn import HyperboloidFGGLinear

# Manifolds store no curvature: c is passed at every call
hyperboloid = Hyperboloid()
poincare = Poincare()


# Learnable curvature: one LearnableCurvature per distinct c on your model
class Model(nnx.Module):
    def __init__(self, rngs):
        self.curvature = LearnableCurvature(init_c=1.0)  # nnx.Module on the model
        self.fc = HyperboloidFGGLinear(in_dim=33, out_dim=65, rngs=rngs)

    def __call__(self, x):
        c = self.curvature()  # exp -> positive, clamped
        return self.fc(x, c)
```

The module's raw parameter is Euclidean, so a standard `nnx.Optimizer` trains it, and no
Riemannian optimizer is needed:

```python
import optax

model = Model(nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
# self.curvature.raw is optimized alongside other params automatically.
```

### Choosing a parameterization

| Parameterization | Formula | Range | Gradient with respect to `raw` | When to prefer it |
|---|---|---|---|---|
| `"log"` (default) | `c = exp(raw)` | `c > 0` | `c`: scale-invariant | compiled loops, or a `c` that spans orders of magnitude |
| `"softplus"` | `c = softplus(raw)` | `c > 0` | `sigmoid(raw) ∈ (0, 1)`: bounded | matching the convention of geoopt's `PoincareBall` |
| `"identity"` | `c = raw` | any sign | `1`: crosses zero | `Stereographic`, to learn hyperbolic, Euclidean or spherical geometry from data |

```python
self.curvature = LearnableCurvature(init_c=1.0, parameterization="log")
# Signed curvature for Stereographic (c < 0 spherical, 0 Euclidean, c > 0 hyperbolic):
self.kappa = LearnableCurvature(init_c=-1.0, parameterization="identity")
```

The positive parameterizations clamp the recovered `c`, not the raw parameter, to a decade on
either side of `init_c`: `[init_c / 10, init_c * 10]`. This is a hard stability guard.
`"identity"` instead caps the magnitude at `[-10.0, 10.0]`, which contains 0, so it never rules
out the Euclidean or the spherical half. Pass `c_min` and `c_max` to set other bounds, or `None`
to remove a bound. The clamp blocks only a gradient that pushes `c` outward at a bound, so `c`
moves back inside as soon as the loss pulls it inward. This is projected gradient descent, with
no extra step in the training loop.

!!! note "Differs from the reference (`LearnableCurvature`)"
    geoopt's `PoincareBall` learns `c` through an unclamped `softplus`. geoopt's
    `Stereographic` and HGCN learn it as a raw parameter with no clamp. `LearnableCurvature` defaults to `"log"` for a
    scale-invariant gradient, and clamps `c` as a stability guard. Pass
    `parameterization="softplus"` (or `"identity"`) with `c_min=None, c_max=None`
    to match those references.

### Choosing a starting curvature

Start with a curvature between 0.1 and 1.0. The best value depends on the problem, so treat `c`
as a hyperparameter or learn it with `LearnableCurvature`.

On `Hyperboloid` and `ProperVelocity` the points have no boundary, and a wide range of
curvatures works. On `Poincare` the choice matters more. The conformal factor
`λ(x) = 2 / (1 − c‖x‖²)` grows without bound toward the boundary, and the float32 ball stops at
scaled radius `a = 12.65`. In a deep ball network, tune `c` within 0.1 to 1.0 or learn one
curvature per layer, as this residual block does:

```python
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.nn import PoincarePPConv2D


class HypResNetBlock(nnx.Module):
    def __init__(self, in_channels: int, out_channels: int, *, rngs: nnx.Rngs):
        self.curv_a = LearnableCurvature(init_c=0.1, parameterization="softplus")
        self.curv_b = LearnableCurvature(init_c=0.1, parameterization="softplus")
        self.conv_a = PoincarePPConv2D(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            input_space="tangent",
            rngs=rngs,
        )
        self.conv_b = PoincarePPConv2D(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            input_space="tangent",
            rngs=rngs,
        )

    def __call__(self, x):
        h = self.conv_a(x, self.curv_a())
        return self.conv_b(h, self.curv_b())
```

### Curvature in `ProductManifold`

A `ProductManifold` has no single `c`. Every geometry method takes a positional sequence `c`
with one curvature per factor, of length `n_factors`. There is no scalar fallback, and neither
the product nor its factors store a curvature. The protocol type `Curvature` covers both a
scalar and a per-factor sequence, while the `Manifold` protocol types `c` as a scalar
(`ScalarCurvature`). Annotate code that passes a per-factor sequence as `ProductManifold`.

```python
from hyperbolix.manifolds import Hyperboloid, Poincare, ProductManifold

product = ProductManifold((Hyperboloid(), 5), (Poincare(), 3))
c = (1.0, 0.1)  # one curvature per factor, passed at every call
x = y = product.origin(c, dim=product.total_dim)  # flat points of shape (8,)
d = product.dist(x, y, c)
per_factor = product.component_dist(x, y, c)  # per-factor distances before reduction
```

For learnable curvatures, put one `LearnableCurvature` per factor on your model and build the
tuple in `__call__`:

```python
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.manifolds import Hyperboloid, Poincare, ProductManifold


class Model(nnx.Module):
    def __init__(self):
        self.pm = ProductManifold(
            (Hyperboloid(), 3),
            (Poincare(), 2),
        )
        self.curv_h = LearnableCurvature(init_c=1.0)
        self.curv_p = LearnableCurvature(init_c=0.5)

    @property
    def c(self):
        return (self.curv_h(), self.curv_p())

    def __call__(self, x, y):
        return self.pm.dist(x, y, self.c)
```

The curvature tuple is a JAX pytree, so `jax.jit(self.pm.dist)(x, y, c)` needs no
`static_argnames`. To map over batched points that share the factor curvatures, broadcast the
tuple with `None`: `jax.vmap(self.pm.dist, in_axes=(0, 0, None))(xs, ys, c)`.

### Learnable curvature under `nnx.scan` and `nnx.fori_loop`

One `LearnableCurvature` instance assigned to several attributes is a single parameter, so all
of them learn the same `c`. Create a new `LearnableCurvature` for each attribute that should
learn its own `c`. A manifold holds no NNX state, so one manifold instance can be shared across
layers, also inside `nnx.scan` and `nnx.fori_loop`.

```python
import optax
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.nn import PoincarePPLinear


class HypPolicy(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        # Log parameterization: scale-invariant gradient (dc/draw = c).
        # The default clamp [init_c / 10, init_c * 10] guards against drift.
        self.curvature = LearnableCurvature(init_c=0.1, parameterization="log")
        # l1 takes the Euclidean observation as a tangent vector; l2 takes l1's ball point.
        self.l1 = PoincarePPLinear(
            in_dim=4,
            out_dim=4,
            input_space="tangent",
            rngs=rngs,
        )
        self.l2 = PoincarePPLinear(
            in_dim=4,
            out_dim=4,
            input_space="manifold",
            rngs=rngs,
        )

    def __call__(self, x):  # x: (B, 4) Euclidean observations
        c = self.curvature()
        h = self.l1(x, c)
        return self.l2(h, c)


model = HypPolicy(nnx.Rngs(0))
# Standard Euclidean optimizer — self.curvature.raw is updated like any param.
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

## Going Euclidean → manifold

Four operations put a vector onto a manifold, and they are not interchangeable:

| Operation | When to use it | Caveats |
|---|---|---|
| `manifold.expmap_0(v, c)` | Euclidean features of small norm, near the origin (pattern A below) | uses $\sinh$ and $\cosh$, so a large norm grows exponentially |
| `spatial_to_hyperboloid(x, c)`, hyperboloid only: `[sqrt(\|\|x\|\|² + 1/c), x]` | features of large norm, or CNN feature maps (pattern B below) | not a geodesic; it enforces the Lorentz constraint and equals `pv_to_hyperboloid` |
| `manifold.proj(x, c)` | removing numerical drift from a point already near the manifold | identity for `Euclidean` and `ProperVelocity`; a clip to the ball for `Poincare` and `Klein`; a floor on the height for `HalfSpace`; rebuilds the time coordinate from the spatial part for `Hyperboloid` |
| `manifold.expmap(v, x, c)` | moving along a geodesic from a point `x` on the manifold | `x` must lie on the manifold |

```python
import jax
import jax.numpy as jnp
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import spatial_to_hyperboloid

hyperboloid = Hyperboloid()

# Pattern A: small-norm features (typical for an embedding layer or MLP head)
x_euclidean = nnx.Linear(input_dim, 32, rngs=rngs)(x)
x_manifold = jax.vmap(
    lambda v: hyperboloid.expmap_0(hyperboloid.embed_spatial_0(v), c)
)(x_euclidean)

# Pattern B: large-norm features (typical for a CNN backbone)
features = cnn_stem(images)
x_manifold = spatial_to_hyperboloid(features, c)
```

A hybrid network, with a Euclidean stem and a hyperbolic head, uses pattern A after a bounded
Euclidean embedding. The Poincaré PP and Busemann heads can instead take the Euclidean features
directly with `input_space="tangent"`. A fully hyperbolic CNN applies pattern B to every pixel.

## Switching models: use the isometry

To switch models, for example from a `Hyperboloid` backbone to a `Poincare` head or into
`ProperVelocity` coordinates, use the direct isometries in
`hyperbolix.manifolds.isometry_mappings`. They are exact and preserve distances. A route through
`logmap_0` and `expmap_0` instead accumulates rounding error in the tangent space.

```python
from hyperbolix.manifolds import isometry_mappings

# Hyperboloid (d+1) <-> Poincare (d)
x_poincare = isometry_mappings.hyperboloid_to_poincare(x_hyperboloid, c)
x_hyperboloid = isometry_mappings.poincare_to_hyperboloid(x_poincare, c)

# ProperVelocity (d) <-> Poincare (d)
x_pv = isometry_mappings.poincare_to_pv(x_poincare, c)
x_poincare = isometry_mappings.pv_to_poincare(x_pv, c)

# ProperVelocity (d) <-> Hyperboloid (d+1): add or drop the time coordinate
x_hyperboloid = isometry_mappings.pv_to_hyperboloid(x_pv, c)
x_pv = isometry_mappings.hyperboloid_to_pv(x_hyperboloid, c)

# Klein (d) <-> Poincare (d): Einstein addition in Klein equals Mobius addition in Poincare
x_poincare = isometry_mappings.klein_to_poincare(x_klein, c)
x_klein = isometry_mappings.poincare_to_klein(x_poincare, c)

# Klein (d) <-> Hyperboloid (d+1) and <-> ProperVelocity (d)
x_hyperboloid = isometry_mappings.klein_to_hyperboloid(x_klein, c)
x_klein = isometry_mappings.hyperboloid_to_klein(x_hyperboloid, c)
x_pv = isometry_mappings.klein_to_pv(x_klein, c)
x_klein = isometry_mappings.pv_to_klein(x_pv, c)

# HalfSpace (d, height last) <-> Poincare (d): Cayley transform, origin e_n/sqrt(c) <-> 0
x_poincare = isometry_mappings.halfspace_to_poincare(x_halfspace, c)
x_halfspace = isometry_mappings.poincare_to_halfspace(x_poincare, c)

# HalfSpace (d) <-> Hyperboloid (d+1), <-> Klein (d), and <-> ProperVelocity (d)
x_hyperboloid = isometry_mappings.halfspace_to_hyperboloid(x_halfspace, c)
x_halfspace = isometry_mappings.hyperboloid_to_halfspace(x_hyperboloid, c)
x_klein = isometry_mappings.halfspace_to_klein(x_halfspace, c)
x_halfspace = isometry_mappings.klein_to_halfspace(x_klein, c)
x_pv = isometry_mappings.halfspace_to_pv(x_halfspace, c)
x_halfspace = isometry_mappings.pv_to_halfspace(x_pv, c)
```

Every isometry takes a single point; batch it with `jax.vmap(fn, in_axes=(0, None))`. The maps
are mutually consistent: `pv_to_hyperboloid` equals
`poincare_to_hyperboloid ∘ pv_to_poincare`, `klein_to_hyperboloid` equals
`pv_to_hyperboloid ∘ klein_to_pv`, and `halfspace_to_pv` is the spatial part of
`halfspace_to_hyperboloid`.

!!! warning "Mapping into Klein halves the representable radius"
    A point past scaled radius 6.32 (float32) or 13.86 (float64), at every `c`,
    lands outside the margin of `Klein.proj`, and the maps into Klein do not
    project. Call `Klein.proj` after mapping far points in. See
    [Klein](numerical-stability/limits-by-manifold.md#klein).

!!! note "The half-space model: height last, origin at `e_n / √c`"
    A `HalfSpace` point stores its height `x_n > 0` in the last coordinate, and
    its origin is `e_n / √c`, not 0. Use `expmap_0` and `logmap_0`, which start
    from `e_n / √c`. None of the maps into `HalfSpace` projects, and
    `HalfSpace.proj` floors the height at the dtype's smallest normal number. A
    worked example is in the [API reference](../api-reference/manifolds.md#halfspace-operations).

## Common pitfalls

### Textbook formulas instead of the manifold's primitives

The textbook `acosh` and `atanh` forms lose small separations in float32, even with a clamp on
their domain:

```python
# Loses small separations in float32, even with a domain clamp
d = jnp.arccosh(-c * hyperboloid.minkowski_inner(x, y)) / jnp.sqrt(c)

# Cancellation-free: use the manifold's own primitive
d = hyperboloid.dist(x, y, c)
```

A distance written from scratch has the same problem, and can also saturate:

```python
# Hand-rolled — likely to lose digits or saturate
norm_sq = jnp.sum((x - y) ** 2, axis=-1)
d = some_formula(norm_sq)

# Use the manifold's vetted, dtype-aware implementation
d = poincare.dist(x, y, c)
```

Build custom operations from the manifold's own primitives (`dist`, `logmap`,
`gyro_difference`, `ptransp`) or from `asinh` forms.

### A Riemannian optimizer for layers that do not need one

Most layers store their weights in Euclidean space: `HyperboloidHTCLinear`,
`HyperboloidFGGLinear`, `HyperboloidPLFCLinear`, `PoincarePPLinear`, `PVLinear`, and every
attention, normalization, convolution and non-Ganea MLR layer. Train them with a standard Optax
optimizer:

```python
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

Use `riemannian_adam` or `riemannian_sgd` only for parameters that live on the manifold:
`HyperboloidEmbedding` with `parameterization="manifold"`, your own tables wrapped in
`ManifoldParam(value, manifold=..., c=...)`, and the legacy Ganea layers `PoincareGaneaLinear`
and `PoincareGaneaMLR`, whose bias lies on the Poincaré ball. `PoincarePPLinear` and
`PoincarePPMLR` avoid Riemannian optimization altogether; prefer them.

### Skipping `proj` after updating all ambient coordinates

A point drifts off the hyperboloid when all its ambient coordinates are updated directly, for
example by a manual update to an embedding table. `manifold.proj(x, c)` rebuilds the time
coordinate `x_0 = sqrt(1/c + ||x_s||^2)` from the spatial part, and it is idempotent on points
that are already valid:

```python
x = manifold.proj(x, c)
```

## See also

- [API reference: Manifolds](../api-reference/manifolds.md): every method with its signature and docstring.
- [Numerical stability](numerical-stability/index.md): when to use float64, and where each model stops.
- [Batching and JIT](batching-jit.md): `jax.vmap` patterns, and static and dynamic arguments under `jax.jit`.
- [Training workflows](training-workflows.md): a complete training loop.
