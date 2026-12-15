# Manifolds

This page helps you choose a model of hyperbolic space, set or learn its curvature, map
Euclidean features onto it and convert between models. The
[Manifolds API reference](../api-reference/manifolds.md) lists every method with its signature.

## Choosing a manifold

The models differ in how far from the origin a float32 point can lie and in which layers exist
for them. The reach is given as the *scaled radius* `a = √c · d(0, x)`, the distance to the
origin in units of the curvature radius
([Limits by manifold](numerical-stability/limits-by-manifold.md#how-far-each-model-reaches)).

| Manifold | Choose it when | Float32 reach | Layers |
|---|---|---|---|
| `Hyperboloid` | you want unbounded space, or the widest choice of architectures | no fixed ceiling; coordinates overflow near `a ≈ 45` | most: linear, convolution, attention, MLA, mixture of experts, embedding, normalization, residual, positional encoding |
| `ProperVelocity` | you want unconstrained $\mathbb{R}^n$ coordinates, with no projection step | as `Hyperboloid` | linear, convolution, MLR head, normalization |
| `Poincare` | you want a bounded conformal ball: hierarchies of bounded depth, visualization, HNN++ or Poincaré ResNet models | `a = 12.65` | linear, convolution, MLR heads, normalization, vector quantization |
| `Klein` | you need geodesics that are straight chords, or the closed-form `einstein_midpoint` | `a = 6.32` | none |
| `HalfSpace` | you work with horospheres centered at infinity (`x_n = const`) or vertical geodesics | pair distances up to `√c · d = 88.7` | none |
| `Stereographic` | you have spherical or cyclic data, or want to learn the sign of the curvature | as `Poincare` for `c > 0` | none |
| `ProductManifold` | your data mixes structures, such as trees, cycles and flat subspaces | set by each factor | none |

`Klein` and `HalfSpace` offer the manifold operations and the isometry maps; `Stereographic`
and `ProductManifold` offer the manifold operations. If you are unsure, start with
`Hyperboloid()`, or with `ProperVelocity()` for unconstrained coordinates. The [layers guide](nn-layers.md) lists the layers of each model.

## Dimension and curvature conventions

Every dimension argument equals the last axis of the tensor you pass or receive. On the
hyperboloid this is the ambient dimension `d + 1`, with the time coordinate at index 0, for every
`Hyperboloid` layer, normalization, pooling and positional encoding. On `Poincare`,
`ProperVelocity`, `Klein`, `HalfSpace`, `Stereographic` and `Euclidean` it is the spatial
dimension `d`. The exceptions are widths that never appear on a tensor you pass: the head and
latent widths inside `HyperboloidMLA`, and the hidden width `inter_dim` of `HyperboloidSwiGLU` and
`HyperboloidMoE`. Their classes document them.

Every manifold takes the curvature `c` at call time, `Euclidean` included, which accepts `c`
and ignores it. A positive `c` means sectional curvature `-c`, so a larger `c` is more curved.
`Stereographic` extends this convention across zero: `c > 0` is hyperbolic and matches
`Poincare`, `c = 0` is Euclidean, and `c < 0` is spherical. This is the opposite sign of the
`κ` of Bachmann et al. (2020) and geoopt: pass `-κ` as `c` to match them.

## Working with curvature

### Static vs. learnable

A manifold is a plain Python class, not an `nnx.Module`, and it stores no curvature: pass `c`
at every geometry or layer call. For a learnable curvature, put one `LearnableCurvature` module
on your model for each distinct curvature, and call it once per forward pass. Its raw parameter
is Euclidean, so a standard Optax optimizer trains it:

```python
import optax
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.nn import HyperboloidFGGLinear


class Model(nnx.Module):
    def __init__(self, rngs):
        self.curvature = LearnableCurvature(init_c=1.0)
        self.fc = HyperboloidFGGLinear(in_dim=33, out_dim=65, rngs=rngs)

    def __call__(self, x):
        c = self.curvature()  # exp(raw), clamped
        return self.fc(x, c)


model = Model(nnx.Rngs(0))
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
```

One `LearnableCurvature` instance assigned to several attributes is a single parameter, so all
of them learn the same `c`; create one instance per curvature that should be learned on its
own, for example one per layer. A manifold holds no NNX state, so one manifold instance can be
shared across layers, also inside `nnx.scan` and `nnx.fori_loop`.

### Choosing a parameterization

| Parameterization | Formula | Range | Gradient with respect to `raw` | When to prefer it |
|---|---|---|---|---|
| `"log"` (default) | `c = exp(raw)` | `c > 0` | `c`: scale-invariant | compiled loops, or a `c` that spans orders of magnitude |
| `"softplus"` | `c = softplus(raw)` | `c > 0` | `sigmoid(raw) ∈ (0, 1)`: bounded | matching geoopt's `PoincareBall` |
| `"identity"` | `c = raw` | any sign | `1`: crosses zero | `Stereographic`, to learn hyperbolic, Euclidean or spherical geometry |

```python
self.curvature = LearnableCurvature(init_c=1.0, parameterization="log")
# Signed curvature for Stereographic (c < 0 spherical, 0 Euclidean, c > 0 hyperbolic):
self.kappa = LearnableCurvature(init_c=-1.0, parameterization="identity")
```

The positive parameterizations clamp the recovered `c`, not the raw parameter, to a decade on
either side of `init_c`: `[init_c / 10, init_c * 10]`. `"identity"` caps the magnitude at
`[-10.0, 10.0]`, which contains 0, so it never rules out the Euclidean or the spherical half.
Pass `c_min` and `c_max` to set other bounds, or `None` to remove a bound. The clamp blocks only
a gradient that pushes `c` outward at a bound, so `c` moves back inside as soon as the loss
pulls it inward: this is projected gradient descent, with no extra step in the training loop.
How the defaults differ from geoopt and HGCN is noted in the
[Utilities API](../api-reference/utils.md#learnable-curvature).

### Choosing a starting curvature

Start with a curvature between 0.1 and 1.0. The best value depends on the problem, so treat `c`
as a hyperparameter or learn it. On `Hyperboloid` and `ProperVelocity` the points have no
boundary, and a wide range of curvatures works. On `Poincare` the choice matters more: the
conformal factor `λ(x) = 2 / (1 − c‖x‖²)` grows without bound toward the boundary, and the
float32 ball stops at scaled radius `a = 12.65`. In a deep ball network, tune `c` within 0.1 to
1.0 or learn one curvature per layer.

### Curvature in `ProductManifold`

A `ProductManifold` has no single `c`. Every geometry method takes a positional sequence `c`
with one curvature per factor, of length `n_factors`; a scalar is not broadcast, and neither the
product nor its factors store a curvature. The protocol type `Curvature` covers both a scalar
and a per-factor sequence, while the `Manifold` protocol types `c` as a scalar
(`ScalarCurvature`), so annotate code that passes a per-factor sequence as `ProductManifold`.

```python
from hyperbolix.manifolds import Hyperboloid, Poincare, ProductManifold

product = ProductManifold((Hyperboloid(), 5), (Poincare(), 3))
c = (1.0, 0.1)  # one curvature per factor, passed at every call
x = y = product.origin(c, dim=product.total_dim)  # flat points of shape (8,)
d = product.dist(x, y, c)
per_factor = product.component_dist(x, y, c)  # per-factor distances before reduction

# Learnable: one LearnableCurvature per factor on your model, called in __call__
#   d = self.pm.dist(x, y, (self.curv_h(), self.curv_p()))
```

The curvature tuple is a JAX pytree, so `jax.jit(product.dist)(x, y, c)` needs no
`static_argnames`. To map over batched points that share the factor curvatures, broadcast the
tuple with `None`: `jax.vmap(product.dist, in_axes=(0, 0, None))(xs, ys, c)`.

## Going Euclidean → manifold

Four operations put a vector onto a manifold, and they are not interchangeable:

| Operation | When to use it | Caveats |
|---|---|---|
| `manifold.expmap_0(v, c)` | Euclidean features of small norm (pattern A below) | `sinh` and `cosh` grow exponentially with the norm |
| `spatial_to_hyperboloid(x, c)`: `[sqrt(‖x‖² + 1/c), x]` | features of large norm, or CNN feature maps (pattern B) | hyperboloid only; not a geodesic map; equals `pv_to_hyperboloid` |
| `manifold.proj(x, c)` | removing numerical drift from a point already near the manifold | see below |
| `manifold.expmap(v, x, c)` | moving along a geodesic from a point `x` | `x` must lie on the manifold |

`proj` is the identity on `Euclidean` and `ProperVelocity`, clips to the ball on `Poincare` and
`Klein`, floors the height on `HalfSpace`, and rebuilds the time coordinate from the spatial
part on `Hyperboloid`.

```python
import jax
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import spatial_to_hyperboloid

hyperboloid = Hyperboloid()

# Pattern A: small-norm features (an embedding layer or MLP head)
x_euclidean = nnx.Linear(input_dim, 32, rngs=rngs)(x)
x_manifold = jax.vmap(
    lambda v: hyperboloid.expmap_0(hyperboloid.embed_spatial_0(v), c)
)(x_euclidean)

# Pattern B: large-norm features (a CNN backbone)
features = cnn_stem(images)
x_manifold = spatial_to_hyperboloid(features, c)
```

A hybrid network, with a Euclidean stem and a hyperbolic head, uses pattern A after a bounded
Euclidean embedding. The Poincaré PP and Busemann layers and heads can instead take the
Euclidean features directly with `input_space="tangent"`. A fully hyperbolic CNN applies
pattern B to every pixel.

## Switching models: use the isometry

To switch models, for example from a `Hyperboloid` backbone to a `Poincare` head, use the direct
isometries in `hyperbolix.manifolds.isometry_mappings`. They are exact and preserve distances,
where a route through `logmap_0` and `expmap_0` accumulates rounding error. For every ordered
pair of the five hyperbolic models there is a map `<source>_to_<target>(x, c)`, with the models
named `poincare`, `hyperboloid`, `pv`, `klein` and `halfspace`. Each takes a single point; batch
it with `jax.vmap(fn, in_axes=(0, None))`.

```python
from hyperbolix.manifolds import isometry_mappings

x_poincare = isometry_mappings.hyperboloid_to_poincare(x_hyperboloid, c)  # (d+1,) -> (d,)
x_hyperboloid = isometry_mappings.poincare_to_hyperboloid(x_poincare, c)  # (d,) -> (d+1,)
x_pv = isometry_mappings.hyperboloid_to_pv(x_hyperboloid, c)  # drops the time coordinate
x_klein = isometry_mappings.poincare_to_klein(x_poincare, c)
x_halfspace = isometry_mappings.poincare_to_halfspace(x_poincare, c)  # Cayley transform
```

!!! warning "Mapping into Klein halves the representable radius"
    A point past scaled radius 6.32 (float32) or 13.86 (float64), at every `c`, lands outside the
    margin of `Klein.proj`, half the Poincaré ball's reach, and the maps into Klein do not project. Call `Klein.proj` after mapping far points in. See
    [Klein](numerical-stability/limits-by-manifold.md#klein).

!!! note "The half-space model: height last, origin at `e_n / √c`"
    A `HalfSpace` point stores its height `x_n > 0` in the last coordinate, and its origin is
    `e_n / √c`, not 0. Use `expmap_0` and `logmap_0`, which start from `e_n / √c`. None of the
    maps into `HalfSpace` projects, and `HalfSpace.proj` floors the height at the dtype's
    smallest normal number. A worked example is in the
    [API reference](../api-reference/manifolds.md#halfspace-operations).

## Common pitfalls

**Textbook formulas instead of the manifold's primitives.** The textbook `acosh` and `atanh`
forms lose small separations in float32, even with a clamp on their domain, and a distance
written from scratch can also saturate. Build custom operations from the manifold's own
primitives (`dist`, `logmap`, `gyro_difference`, `ptransp`) or from `asinh` forms:

```python
# Loses small separations in float32, even with a domain clamp
d = jnp.arccosh(-c * hyperboloid.minkowski_inner(x, y)) / jnp.sqrt(c)

# Cancellation-free
d = hyperboloid.dist(x, y, c)
```

**A Riemannian optimizer for layers that do not need one.** Most layers store Euclidean weights
and train with a standard Optax optimizer. Only parameters that live on a manifold need
`riemannian_adam` or `riemannian_sgd`; [Riemannian optimizers](optimizers.md) lists them.

**Skipping `proj` after updating all ambient coordinates.** A point drifts off the hyperboloid
when all its ambient coordinates are updated directly, for example by a manual update to an
embedding table. `manifold.proj(x, c)` rebuilds the time coordinate
`x_0 = sqrt(1/c + ‖x_s‖²)` from the spatial part, and it is idempotent on valid points.

## See also

- [API reference: Manifolds](../api-reference/manifolds.md): every method with its signature and docstring.
- [Numerical stability](numerical-stability/index.md): when to use float64, and where each model stops.
- [Batching and JIT](batching-jit.md): `jax.vmap` patterns, and static and dynamic arguments under `jax.jit`.
- [Training workflows](training-workflows.md): a complete training loop.
