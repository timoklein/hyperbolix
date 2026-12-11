# Decomposition API

This module reduces the dimension of hyperbolic data. `HoroPCA` (Chami et al. 2021) fits a set
of ideal points and projects the data onto them along horospheres, which preserves the Busemann
coordinates. `CoSNE` (Guo et al. 2022) is the hyperbolic analogue of t-SNE: it adds a magnitude
loss that preserves each point's distance to the origin, its depth in the hierarchy.
`frechet_mean` computes the Fréchet mean, the centering step that `HoroPCA` builds on.

!!! tip "Use float64 for fitting"
    `HoroPCA` fits a non-convex objective with Adam, and its horospherical projection and
    Fréchet iteration are most accurate in float64. `CoSNE` runs projected gradient descent near
    the ball boundary, where float32 runs out of resolution. Enable x64 (`JAX_ENABLE_X64=1`) and
    build the manifold as `Hyperboloid(dtype=jnp.float64)` or `Poincare(dtype=jnp.float64)`.

## HoroPCA

`HoroPCA` is a thin sklearn-style class over the functional core below. `fit` finds the
components at a chosen curvature, and `transform` maps points to their low-dimensional
embedding. The output stays in the model of the input:

| Input manifold | Input shape | Output |
|---|---|---|
| `Poincare` | `(N, D)` | `(N, K)` ball coordinates |
| `Hyperboloid` | `(N, A)` | `(N, K+1)` hyperboloid points |
| `ProperVelocity`, `Klein`, `HalfSpace` | `(N, D)` | `(N, K)` points of the same model |

Every model is carried onto the hyperboloid by its direct isometry, and the result is carried
back. The input is projected onto its model first; `ProperVelocity` needs no projection.

`fit_horopca` optimizes the ideal points with Adam. Its defaults are `lr=1e-3`, a global-norm
clip of `1e5` and `max_steps=100`. For `n_components=1` it uses the closed form
`expmap_0(-B_q(x)·[0, q])`. A float32 fit can differ slightly with and without
`jax_enable_x64`, because Optax forms Adam's bias correction in float64 under x64.

::: hyperbolix.decomposition.horopca.HoroPCA
    options:
      show_source: true
      heading_level: 3
      merge_init_into_class: true

### Usage Example

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.decomposition import HoroPCA

# HoroPCA optimizes Busemann coordinates near the ideal boundary — request x64
# before the first array is created, or every float64 below truncates to float32.
jax.config.update("jax_enable_x64", True)

manifold = Hyperboloid(dtype=jnp.float64)
key = jax.random.PRNGKey(0)

# x: (N, A) points on the hyperboloid (A = spatial dim + 1)
x = manifold.proj_batch(jax.random.normal(key, (256, 11), dtype=jnp.float64), c=1.0)

model = HoroPCA(manifold, n_components=2, max_steps=500, lr=1e-2)
model.fit(x, c=1.0, key=jax.random.PRNGKey(1))

z = model.transform(x)                       # (256, 3) — K=2 components + time
print(model.explained_variance_ratio_)       # fraction of pairwise variance retained
```

## Functional core

The pure functions underneath `HoroPCA`. Each can be used on its own and under `jax.jit`.

::: hyperbolix.decomposition.horopca
    options:
      show_source: true
      heading_level: 3
      members:
        - horo_projection
        - horopca_loss
        - fit_horopca
        - transform_horopca
        - lift_ideals
        - orthonormalize_rows

## CO-SNE

`CoSNE` (Guo et al. 2022) embeds hyperbolic data in a low-dimensional Poincaré ball. It
preserves pairwise similarities through the t-SNE KL term, and each point's distance to the
origin through the magnitude loss `H = (1/N)·Σᵢ(‖xᵢ‖² − ‖yᵢ‖²)²` (paper Eq. 10). Like
`HoroPCA` it is a thin sklearn-style class over a functional core. It is non-parametric, so it
has `fit` and `fit_transform` but no out-of-sample `transform`, as sklearn's `TSNE`. It takes the
same inputs and returns the same shapes as `HoroPCA` (table above). Every model is carried onto
the ball by its direct isometry, after the input is projected onto its model; `ProperVelocity`
needs no projection.

`fit_cosne` uses the exact `jax.grad` of the KL and magnitude losses. The KL gradient is scaled
to the Riemannian gradient and the magnitude gradient stays Euclidean. Iterates are projected
back into the ball after each step. The curvature `c` is passed at fit time. The run has two
stages of fixed length, with no early stopping and no per-point gains, and the probabilities have
a float64 floor even in float32.

| Argument | Default | What it sets |
|---|---|---|
| `exploration_n_iter` | `500` | length of the first stage, the KL term alone |
| `n_iter` | `1000` | total number of iterations; the second stage adds the magnitude loss |
| `learning_rate` | `0.5` | step size of the KL gradient |
| `learning_rate_h` | `0.01` | step size of the magnitude gradient |
| `exact_cauchy` | `False` | `False`: kernel on `u = d / γ²`; `True`: paper Eq. 9's `u = d² / γ²` |

::: hyperbolix.decomposition.cosne.CoSNE
    options:
      show_source: true
      heading_level: 3
      merge_init_into_class: true

### Usage Example

```python
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Poincare
from hyperbolix.decomposition import CoSNE

jax.config.update("jax_enable_x64", True)

manifold = Poincare(dtype=jnp.float64)
key = jax.random.PRNGKey(0)

# x: (N, D) points on the Poincaré ball (single-point proj, batched via vmap)
x = jax.vmap(manifold.proj, in_axes=(0, None))(0.3 * jax.random.normal(key, (200, 10), dtype=jnp.float64), 1.0)

model = CoSNE(manifold, n_components=2)
z = model.fit_transform(x, c=1.0, key=jax.random.PRNGKey(1))  # (200, 2) ball coordinates
print(model.kl_divergence_)                                   # final KL on the unexaggerated P
```

### Functional core

The pure functions underneath `CoSNE`. Each can be used on its own and under `jax.jit`. If
you already have the distances (for example from HycoCLIP), call `fit_cosne` directly with the
input distance matrix and the squared ball norms.

::: hyperbolix.decomposition.cosne
    options:
      show_source: true
      heading_level: 4
      members:
        - conditional_probabilities
        - joint_probabilities
        - low_dim_probabilities
        - kl_divergence_loss
        - magnitude_loss
        - fit_cosne

## Fréchet mean

`frechet_mean` computes the Fréchet mean (the Riemannian center of mass) by Karcher's
fixed-point iteration; use it to center data before fitting. It works on `Hyperboloid`,
`Poincare`, `ProperVelocity`, `Klein`, `HalfSpace`, `Euclidean` and `ProductManifold`; on a
`ProductManifold`, pass the per-factor curvature sequence as `c`.

Each step is divided by the mean of `a·coth(a)` over the points, where `a = √c·d` is the scaled
distance to the current estimate. The iteration therefore converges on widely spread batches,
where the plain Karcher step overshoots. `step_size` multiplies this step. On a
`ProductManifold`, each factor runs its own iteration with its own `c`, initial estimate, step and
stopping test, up to `max_iters` steps each, and the factor means are concatenated.

::: hyperbolix.decomposition.frechet.frechet_mean
    options:
      show_source: true
      heading_level: 3

### Usage Example

```python
import functools
import jax
import jax.numpy as jnp
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.decomposition import frechet_mean

jax.config.update("jax_enable_x64", True)

manifold = Hyperboloid(dtype=jnp.float64)
x = manifold.proj_batch(jax.random.normal(jax.random.PRNGKey(0), (64, 6), dtype=jnp.float64), c=1.0)

mean = frechet_mean(x, manifold, c=1.0)

# To JIT, close over the (unhashable) manifold argument:
fmean = jax.jit(functools.partial(frechet_mean, manifold=manifold, c=1.0))
mean_jit = fmean(x)
```

## References

- Chami, Gu, Nguyen, Ré. "HoroPCA: Hyperbolic Dimensionality Reduction via Horospherical
  Projections." ICML 2021.
- Guo, Guo, Yu. "CO-SNE: Dimensionality Reduction and Visualization for Hyperbolic Data."
  CVPR 2022.
- van der Maaten, Hinton. "Visualizing Data using t-SNE." JMLR 2008.
- Karcher, H. "Riemannian center of mass and mollifier smoothing." Comm. Pure Appl. Math. 1977.

See also:

- [Manifolds API](manifolds.md): the underlying geometry (`Hyperboloid.gyro_difference`
  for centering, `Hyperboloid.busemann`).
- [Utilities API](utils.md): `compute_pairwise_distances` and delta-hyperbolicity metrics.
