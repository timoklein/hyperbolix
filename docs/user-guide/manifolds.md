# Manifolds User Guide

This guide covers how to choose a manifold, apply Hyperbolix's dimension and
curvature conventions, work with static and learnable curvature, map Euclidean
features onto a manifold, and convert between models.

For per-method signatures and the full API surface, see the
[Manifolds API reference](../api-reference/manifolds.md).

## Choosing a Manifold

The table below summarizes each model's use case, its float32 reach in scaled
radius `a = √c · d(0, x)` (matching
[Limits by manifold](numerical-stability/limits-by-manifold.md#how-far-each-model-reaches)),
and the neural-network layers built for it.

| Manifold | Choose it when | Float32 reach | Available layers |
|---|---|---|---|
| `Hyperboloid` | You want unbounded hyperbolic space or the broadest set of architectures (CNNs, transformers, MoE). | No fixed radius ceiling; stored-point rounding grows with `a` and coordinates overflow near `a ≈ 45` ([Hyperboloid](numerical-stability/limits-by-manifold.md#hyperboloid)). | Linear (`HyperboloidHTCLinear`, `HyperboloidFGGLinear`, `HyperboloidPLFCLinear`, `HyperboloidFHCNNLinear`, `HyperboloidFHNNLinear`, `HyperboloidBusemannLinear`), 2D convolutions, attention, `HyperboloidMLA`, `HyperboloidMoE`, `HyperboloidEmbedding`, normalization, residual, and positional encodings. |
| `ProperVelocity` | You want unconstrained $\mathbb{R}^n$ coordinates with no projection step or constraint drift. | Same as `Hyperboloid`, because operations convert exactly to the hyperboloid and back ([Proper velocity](numerical-stability/limits-by-manifold.md#proper-velocity)). | `PVLinear`, `PVConv2D`, `PVMLR`, `PVGyroBatchNorm`, and `PVGyroRMSNorm`. |
| `Poincare` | You want a bounded conformal ball for bounded-depth hierarchies, visualization, or HNN++ and Poincaré ResNet models. | Stops at `a = 12.65`, beyond which points cannot be distinguished from the boundary ([Poincaré ball](numerical-stability/limits-by-manifold.md#poincare-ball)). | Linear (`PoincarePPLinear`, `PoincareBusemannLinear`, `PoincareGaneaLinear`), `PoincarePPConv2D`, MLR heads, `PoincareBatchNorm2D`, `PoincareGyroRMSNorm`, and vector quantization (`PoincareVQEmbedding`, `PoincareVQMLR`). |
| `Klein` | You need straight-chord geodesics or the closed-form Einstein midpoint (`einstein_midpoint`). | Stops at `a = 6.32`, with error already 1e-3 at `a = 6` ([Klein](numerical-stability/limits-by-manifold.md#klein)). | None; manifold operations and isometry maps only. |
| `HalfSpace` | You work with horospheres centered at infinity (`x_n = const`) or vertical geodesics. | Pair distances reach `√c · d = 88.7`, with accuracy set by distance from the vertical axis through `e_n / √c` ([Half-space](numerical-stability/limits-by-manifold.md#half-space)). | None; manifold operations and isometry maps only. |
| `Stereographic` | You have spherical or cyclic data, or want to learn the sign of curvature across hyperbolic (`c > 0`), flat (`c = 0`), and spherical (`c < 0`) geometry. | Matches `Poincare` (`a = 12.65`) for `c > 0`; spherical (`c < 0`) has no boundary but cannot represent the origin's antipode ([Stereographic](numerical-stability/limits-by-manifold.md#stereographic)). | None; manifold operations only. |
| `ProductManifold` | Your data mixes heterogeneous structures (trees, cycles, and flat subspaces) in one product space. | Governed by each factor's own model and dtype ([Limits by manifold](numerical-stability/limits-by-manifold.md#how-far-each-model-reaches)). | None; manifold operations with per-factor curvatures only. |

If you are unsure which model to pick, start with `Hyperboloid()` (or
`ProperVelocity()` when you want unconstrained coordinates) and treat the
curvature `c` as a problem-dependent hyperparameter starting between 0.1 and 1.0.

## Dimension and Curvature Conventions

Every dimension argument equals the last axis of the tensor you pass or receive:
ambient `d + 1` (with the time coordinate at index 0) for every `Hyperboloid`
layer, normalization, pooling, and positional encoding, and spatial `d` for
`Poincare`, `ProperVelocity`, `Klein`, `HalfSpace`, `Stereographic`, and
`Euclidean`. The only internal widths that do not appear on user-facing tensors
are the head and latent dimensions inside `HyperboloidMLA` and the expert
`inter_dim` of `HyperboloidMoE`, which are documented on those classes.

Curvature is passed at call time on every manifold, including `Euclidean` (which
accepts `c` and ignores it). Positive `c > 0` means sectional curvature `-c`, so
larger `c` is more curved. `Stereographic` extends this convention across zero:
`c > 0` is hyperbolic (matching `Poincare`), `c = 0` is Euclidean, and `c < 0`
is spherical.

!!! note "Differs from the reference (`Stereographic`)"
    Bachmann et al. (2020) and geoopt parameterize the stereographic model by
    sectional curvature `κ` (`κ > 0` spherical, `κ < 0` hyperbolic). Hyperbolix
    uses `c = -κ` so `Stereographic` shares the library-wide `c > 0` hyperbolic
    convention with `Poincare`. Pass `-κ` as `c` to match the paper.

## Working with Curvature

### Static vs. learnable

Manifolds are pure geometric utilities (plain Python classes, not `nnx.Module`)
and store no curvature. Pass `c` explicitly at every geometry or layer call.
For learnable curvature, attach one `LearnableCurvature` module per distinct
curvature on your model:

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

The underlying raw parameter is Euclidean and works with any standard
`nnx.Optimizer` (no Riemannian optimizer required):

```python
import optax

model = Model(nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
# self.curvature.raw is optimized alongside other params automatically.
```

### Choosing a parameterization

| Parameterization | Formula | Range | Gradient w.r.t. raw | When to prefer |
|---|---|---|---|---|
| `"log"` (default) | `c = exp(raw)` | `c > 0` | `c` — scale-invariant | Compiled loops or when `c` spans orders of magnitude |
| `"softplus"` | `c = softplus(raw)` | `c > 0` | `sigmoid(raw) ∈ (0, 1)` — bounded | Matching geoopt's `Stereographic` / `PoincareBall` convention |
| `"identity"` | `c = raw` | signed (`c ⋛ 0`) | `1` — crosses zero | `Stereographic` manifold: learn hyperbolic, Euclidean, or spherical geometry from data |

```python
self.curvature = LearnableCurvature(init_c=1.0, parameterization="log")
# Signed curvature for Stereographic (c < 0 spherical, 0 Euclidean, c > 0 hyperbolic):
self.kappa = LearnableCurvature(init_c=-1.0, parameterization="identity")
```

Positive parameterizations clamp the recovered `c` (not the raw parameter) to a
decade either side of `init_c`, `[init_c / 10, init_c * 10]`, as a hard
stability guard. `"identity"` instead uses a symmetric magnitude cap
`[-10.0, 10.0]` that includes `0`, so it never forbids the Euclidean or
spherical half. Pass `c_min` and `c_max` to set other bounds, or `None` to
disable either bound. The clamp blocks only an outward gradient on a bound, so
`c` moves back inside as soon as the loss pulls it inward (projected gradient
descent with no extra step in the training loop).

!!! note "Differs from the reference (`LearnableCurvature`)"
    geoopt uses unconstrained `softplus` and HGCN uses an unconstrained raw
    parameter, neither with a clamp. `LearnableCurvature` defaults to
    `parameterization="log"` for a scale-invariant gradient and clamps `c` to
    `[init_c / 10, init_c * 10]` (or `[-10.0, 10.0]` for `"identity"`) as a
    stability guard. Pass `parameterization="softplus"` (or `"identity"`) with
    `c_min=None, c_max=None` to match those references.

### Choosing a starting curvature

Start with a curvature between 0.1 and 1.0. The best value depends on the
problem, so treat `c` as a hyperparameter or learn it with `LearnableCurvature`.

On `Hyperboloid` and `ProperVelocity`, points are unbounded and tolerate a wide
range of curvatures without a boundary ceiling. On `Poincare`, the conformal
factor `λ(x) = 2 / (1 − c‖x‖²)` grows without bound near the boundary and the
float32 chart stops at scaled radius `a = 12.65`, so tuning `c` within 0.1–1.0
or using per-layer `LearnableCurvature` is especially important in deep ball
networks. For example, van Spengler et al. (2023) sweep `c ∈ {1, 0.1, 0.01}`
and use per-layer learnable softplus curvature in their Poincaré ResNet code:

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

A `ProductManifold` has no single scalar `c`: it takes one curvature per factor.
Every geometry method requires a positional `c` sequence of length `n_factors`,
with no scalar fallback and no stored curvatures on the product or its factors.
The `Curvature` protocol type unions scalar curvatures (used by single
manifolds) with sequences (used by `ProductManifold`); annotate code that
passes a per-factor sequence as `ProductManifold`.

```python
from hyperbolix.manifolds import Hyperboloid, Poincare, ProductManifold

product = ProductManifold((Hyperboloid(), 5), (Poincare(), 3))
c = (1.0, 0.1)  # one curvature per factor, passed at every call
x = y = product.origin(c, dim=product.total_dim)  # flat points of shape (8,)
d = product.dist(x, y, c)
per_factor = product.component_dist(x, y, c)  # per-factor distances before reduction
```

For learnable per-factor curvatures, instantiate one `LearnableCurvature` per
factor on your model and build the tuple in `__call__`:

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

The curvature tuple is a JAX pytree, so `jax.jit(self.pm.dist)(x, y, c)` and
`jax.vmap(self.pm.dist, in_axes=(0, 0, None))(xs, ys, c)` work without
`static_argnames`: broadcast the tuple with `None` to map over batched points
with shared factor curvatures.

### Learnable curvature in compiled training loops (`nnx.scan` / `nnx.fori_loop`)

Assigning the same `LearnableCurvature` instance to multiple attributes creates
a shared reference in the NNX pytree, which breaks `nnx.scan` and
`nnx.fori_loop` with `ValueError: Dict key mismatch`. Instantiate a fresh
`LearnableCurvature` per attribute where you want a distinct learnable `c`.
Manifold objects are plain Python classes with no NNX state, so sharing a
manifold instance across layers is always safe.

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

## Going Euclidean → Manifold

There are several ways to map a Euclidean feature vector onto a hyperbolic
manifold, and they are not interchangeable:

| Pattern | When to use | Caveats |
|---|---|---|
| `manifold.expmap_0(v, c)` | Small-norm Euclidean features near the origin | Involves $\sinh$/$\cosh$; large norms grow exponentially |
| `spatial_to_hyperboloid(x, c)` (Hyperboloid only): `[sqrt(\|\|x\|\|² + 1/c), x]` | Large-norm features or CNN feature maps | Not a geodesic; enforces the Lorentz constraint (equivalent to `pv_to_hyperboloid`) |
| `manifold.proj(x, c)` | Cleaning numerical drift on a point already near the manifold | Identity for `Euclidean` and `ProperVelocity`; ball clip for `Poincare` and `Klein`; height floor for `HalfSpace`; rebuilds time from the spatial part for `Hyperboloid` |
| `manifold.expmap(v, x, c)` | Moving along a geodesic from an existing manifold point `x` | Requires `x` to lie on the manifold |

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

In practice, a hybrid network (Euclidean stem → hyperbolic head) uses Pattern A
after a bounded Euclidean embedding (or `input_space="tangent"` on Poincaré PP
and Busemann heads), while a fully hyperbolic CNN uses Pattern B per pixel.

## Switching Models: Use the Isometry

When you need to switch models (for example, from a `Hyperboloid` backbone to a
`Poincare` head, or into unconstrained `ProperVelocity` coordinates), do not
route through `logmap_0 → expmap_0`. Use the direct isometries in
`hyperbolix.manifolds.isometry_mappings`, which are exact and distance-preserving:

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

All isometries are single-point functions; batch them with
`jax.vmap(fn, in_axes=(0, None))`.

Routing through `logmap_0 → expmap_0` accumulates tangent-space rounding error.
The direct isometries are exact and mutually consistent: `pv_to_hyperboloid`
equals `poincare_to_hyperboloid ∘ pv_to_poincare`, `klein_to_hyperboloid` equals
`pv_to_hyperboloid ∘ klein_to_pv`, and `halfspace_to_pv` is the spatial part of
`halfspace_to_hyperboloid`.

!!! warning "Mapping into Klein halves the representable radius"
    A point past scaled radius 6.32 (float32) or 13.86 (float64), at every `c`,
    lands outside `Klein.proj`'s margin, and the maps into Klein do not project.
    Call `Klein.proj` after mapping far points in. See
    [Klein](numerical-stability/limits-by-manifold.md#klein).

!!! note "The half-space model: height last, origin at `e_n / √c`"
    A `HalfSpace` point stores its height `x_n > 0` in the last coordinate, and
    its origin is `e_n / √c`, not 0. Use `expmap_0` and `logmap_0`, which start
    from `e_n / √c`. None of the maps into `HalfSpace` projects; `HalfSpace.proj`
    floors the height at the dtype's smallest normal number. A worked example is
    in the [API reference](../api-reference/manifolds.md#halfspace-operations).

## Common Pitfalls

### 1. Textbook `acosh` / `atanh` forms instead of the manifold's primitives

```python
# Loses small separations in float32, even with a domain clamp
d = jnp.arccosh(-c * hyperboloid.minkowski_inner(x, y)) / jnp.sqrt(c)

# Cancellation-free: use the manifold's own primitive
d = hyperboloid.dist(x, y, c)
```

Build custom operations from the manifold's own primitives (`dist`, `logmap`,
`gyro_difference`, `ptransp`) or from `asinh` forms. Calling `acosh(1 + t)` or
`atanh` near 1 loses small separations in float32 even with a domain clamp.

### 2. Re-implementing distance from scratch

```python
# Hand-rolled — likely to lose digits or saturate
norm_sq = jnp.sum((x - y) ** 2, axis=-1)
d = some_formula(norm_sq)

# Use the manifold's vetted, dtype-aware implementation
d = poincare.dist(x, y, c)
```

### 3. Using a Riemannian optimizer for layers that do not need one

Most layers (`HyperboloidHTCLinear`, `HyperboloidFGGLinear`,
`HyperboloidPLFCLinear`, `PoincarePPLinear`, `PVLinear`, and all attention,
normalization, convolution, and non-Ganea MLR layers) store their weights in
Euclidean space. Train them with a standard Optax optimizer:

```python
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

Use `riemannian_adam` or `riemannian_sgd` only when parameters live directly on
the manifold: `HyperboloidEmbedding` with `parameterization="manifold"`,
custom tables wrapped in `ManifoldParam(value, manifold=..., c=...)`, or the
legacy Ganea layers (`PoincareGaneaLinear` and `PoincareGaneaMLR`, whose bias
lives on the Poincaré ball). Prefer `PoincarePPLinear` and `PoincarePPMLR` to
avoid Riemannian optimization altogether.

### 4. Skipping `proj` after updating all ambient coordinates

Points drift off the hyperboloid when all ambient coordinates are updated
directly, for example by a manual update to an embedding table.
`manifold.proj(x, c)` rebuilds `x_0 = sqrt(1/c + ||x_s||^2)` from the spatial
part and is idempotent on already-valid points:

```python
x = manifold.proj(x, c)
```

## See Also

- **[API Reference: Manifolds](../api-reference/manifolds.md)** — full method signatures and docstrings.
- **[Numerical Stability Guide](numerical-stability/index.md)** — when to use float64, the conformal factor, and where each model's chart stops.
- **[Batching & JIT Guide](batching-jit.md)** — `jax.vmap` patterns and static vs. dynamic JIT arguments.
- **[Training Workflows](training-workflows.md)** — end-to-end training examples.
