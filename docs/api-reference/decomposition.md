# Decomposition API

Hyperbolic dimensionality reduction. HoroPCA (Chami et al. 2021) reduces the dimension of
hyperbolic data — given on the hyperboloid, the Poincaré ball, or in the ProperVelocity, Klein or
half-space model — by jointly optimizing a set of ideal points and projecting the data
horospherically, preserving Busemann coordinates. CO-SNE (Guo et al. 2022)
is the hyperbolic analogue of t-SNE, adding a magnitude loss that preserves each point's
distance-to-origin (the hierarchy depth). The Fréchet mean is the data-centering primitive
HoroPCA builds on.

!!! tip "Use float64 for fitting"
    HoroPCA fits a non-convex objective with Adam; the horospherical projection and Fréchet
    iteration are most accurate in `dtype=jnp.float64`. CO-SNE likewise fits most reliably in
    float64 — its projected gradient descent operates near the ball boundary, where float32
    resolution runs out. Enable x64 (`JAX_ENABLE_X64=1`) and build the manifold with
    `Hyperboloid(dtype=jnp.float64)` / `Poincare(dtype=jnp.float64)` for reliable fits.

## HoroPCA

A thin sklearn-style class over the functional core: `fit` the components at a chosen
curvature, then `transform` points to their low-dimensional embedding (Chami et al.
2021). Poincaré input `(N, D)` maps to `(N, K)` ball coordinates; Hyperboloid input
`(N, A)` maps to `(N, K+1)` hyperboloid points; `ProperVelocity`, `Klein`, and
`HalfSpace` input `(N, D)` maps to `(N, K)` points of the same model. Every model is
carried onto the hyperboloid by its direct isometry (input is projected onto its model
first; ProperVelocity needs no projection) and the result is carried back.

!!! note "Implementation details"
    `HoroPCA` / `fit_horopca` optimizes ideal points with Adam (`lr=1e-3`, global-norm clip `1e5`, `max_steps=100` by default) and uses the closed form `expmap_0(-B_q(x)·[0, q])` when `n_components=1`. In float32, `fit_horopca` results can differ slightly with `jax_enable_x64` enabled because Optax's Adam bias correction is formed in float64 under x64.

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

The pure functions underneath `HoroPCA` — independently usable and JIT-friendly.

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

Hyperbolic t-SNE (Guo et al. 2022): a low-dimensional Poincaré ball embedding that preserves
both pairwise similarities (the t-SNE KL term) and each point's distance-to-origin — the
hierarchy depth — via an added magnitude loss `H = (1/N)·Σᵢ(‖xᵢ‖² − ‖yᵢ‖²)²` (paper Eq. 10).
A thin sklearn-style class over the functional core; being non-parametric it has `fit` /
`fit_transform` but no out-of-sample `transform` (matching sklearn's `TSNE`). Poincaré input
`(N, D)` embeds to `(N, K)` ball coordinates; Hyperboloid input `(N, A)` embeds to `(N, K+1)`;
`ProperVelocity`, `Klein` and `HalfSpace` input `(N, D)` embeds to `(N, K)` points of the same
model (mapped onto the ball by the direct isometry; input is projected onto its model first,
except ProperVelocity, which needs no projection).

!!! note "Implementation details"
    `CoSNE` / `fit_cosne` (Guo et al. 2022) computes exact `jax.grad` of the KL and magnitude losses (Riemannian scaling on the KL gradient only, Euclidean magnitude gradient), projects iterates with `_proj`, takes curvature `c` at fit time, and runs fixed-length `jax.lax.scan` stages (`exploration_n_iter=500`, then KL + magnitude up to `n_iter=1000`, with no early stopping or per-point gains). It uses `learning_rate=0.5`, `learning_rate_h=0.01`, a float64 probability floor even in float32, and defaults to `exact_cauchy=False` (`u = d / γ²`; pass `exact_cauchy=True` for paper Eq. 9's `u = d² / γ²`).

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

The pure functions underneath `CoSNE` — independently usable and JIT-friendly. For a
precomputed-distance workflow (e.g. HycoCLIP), call `fit_cosne` directly with the input
distance matrix and squared ball norms.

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

The Karcher fixed-point Fréchet (Riemannian center of mass) mean, used to center data before
fitting. Manifold-generic — works for `Hyperboloid`, `Poincare`, `ProperVelocity`, `Klein`,
`HalfSpace`, `Euclidean` and `ProductManifold` (pass the per-factor curvature sequence as `c`).
The step is divided by the mean of `a·coth(a)` over the points (`a = √c·d` to the current
estimate), so it converges on widely spread batches where the plain Karcher step overshoots;
`step_size` multiplies that step. On a `ProductManifold` each factor runs its own iteration with
its own `c`, initial estimate, step and stopping test (up to `max_iters` each), and the factor
means are concatenated.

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
