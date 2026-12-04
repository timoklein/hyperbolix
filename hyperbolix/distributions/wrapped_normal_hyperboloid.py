"""Wrapped normal distribution on hyperboloid manifold.

Implementation of the wrapped normal distribution that wraps a Gaussian from the
tangent space at the origin onto the hyperboloid via parallel transport and exponential map.

Dimension key:
  S: sample dimensions (from sample_shape)
  B: batch dimensions (from mu batch shape)
  D: spatial dimension (n)
  A: ambient dimension (n+1, hyperboloid time+space)

References:
    Mathieu et al. "Continuous Hierarchical Representations with Poincaré Variational Auto-Encoders"
    NeurIPS 2019. https://arxiv.org/abs/1901.06033
"""

import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from ..manifolds.hyperboloid import Hyperboloid
from ..manifolds.hyperboloid import _gyro_difference as _hyperboloid_gyro_difference
from ..manifolds.protocol import ScalarCurvature
from ..utils.math_utils import safe_norm
from ._common import check_noise_arguments, sample_tangent_noise, tangent_noise_log_prob
from ._wrapped_normal_base import _batched_transform, _log_det_jacobian_from_r, _vmap_sample_and_batch


def sample(
    key: PRNGKeyArray,
    mu: Float[Array, "... n_plus_1"],
    sigma: Float[Array, "..."] | float | None = None,
    c: float | None = None,
    sample_shape: tuple[int, ...] = (),
    dtype=None,
    manifold_module: Hyperboloid | None = None,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
) -> Float[Array, "..."]:
    """Sample from wrapped normal distribution on hyperboloid.

    Implements Algorithm 1 from the paper:
    1. Sample v_bar ~ N(0, Σ) ∈ R^n
    2. Embed as tangent vector v = [0, v_bar] ∈ T_{μ₀}ℍⁿ at origin
    3. Parallel transport to mean: u = PT_{μ₀→μ}(v) ∈ T_μℍⁿ
    4. Map to manifold: z = exp_μ(u) ∈ ℍⁿ

    Give the noise as exactly one of ``scale=`` and ``cov=`` (or the deprecated ``sigma``), in spatial
    coordinates (n, not n+1).

    Args:
        key: JAX random key
        mu: Mean point on hyperboloid, shape (..., n+1) in ambient coordinates
        sigma: Deprecated (removed in 2.0), emits a ``DeprecationWarning``; use ``scale=`` or ``cov=``. A scalar
            or 1-D array of length n is a standard deviation (as ``scale=``), a 2-D (n, n) array a covariance
            (as ``cov=``). It takes one covariance only, so a (B, n) batch of standard deviations is misread.
        c: Curvature (positive scalar). Required; the ``None`` default only lets ``sigma`` be left out.
        sample_shape: Shape of samples to draw, prepended to output. Default: ()
        dtype: Output dtype. Default: infer from mu
        manifold_module: Optional Hyperboloid instance. Default: Hyperboloid(dtype)
        scale: Standard deviations of the spatial tangent noise (keyword-only): a scalar (isotropic), shape (n,)
            (one per coordinate) or (..., n) / (..., 1), whose leading axes are batch axes paired with the means'
            batch axes (a (B, n) array gives each of B means its own diagonal standard deviations).
        cov: Full covariance of the spatial tangent noise (keyword-only), shape (n, n) or a stack (..., n, n)
            paired with the means' batch axes. Must be symmetric positive definite.

    Returns:
        Samples from wrapped normal distribution, shape ``sample_shape + B + (n+1,)``, where ``B`` is the
        broadcast of ``mu``'s batch axes with those of ``scale``/``cov`` (``mu.shape[:-1]`` for ``sigma``).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from hyperbolix.distributions import wrapped_normal_hyperboloid
        >>>
        >>> # Single sample with isotropic noise
        >>> key = jax.random.PRNGKey(0)
        >>> mu = jnp.array([1.0, 0.0, 0.0])  # Origin in H^2
        >>> z = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=0.1)
        >>> z.shape
        (3,)
        >>>
        >>> # Multiple samples with one standard deviation per spatial coordinate
        >>> z = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=jnp.array([0.1, 0.2]), sample_shape=(5,))
        >>> z.shape
        (5, 3)
        >>>
        >>> # Batch of means, each with its own standard deviations
        >>> mu_batch = jnp.array([[1.0, 0.0, 0.0], [1.0, 0.1, 0.1]])  # (2, 3)
        >>> z = wrapped_normal_hyperboloid.sample(key, mu_batch, c=1.0, scale=jnp.array([[0.1, 0.1], [0.2, 0.3]]))
        >>> z.shape
        (2, 3)
    """
    c = check_noise_arguments("sample", sigma, scale, cov, c)
    # Use provided manifold module or default class instance
    if manifold_module is not None:
        manifold = manifold_module
    else:
        # Determine output dtype first for class instantiation
        _dtype = dtype if dtype is not None else mu.dtype
        manifold = Hyperboloid(dtype=_dtype)

    # Determine output dtype
    if dtype is None:
        dtype = mu.dtype

    # Extract spatial dimension
    n = mu.shape[-1] - 1  # Spatial dimension (n for H^n in R^(n+1))

    # Determine batch shape from mu (all dims except the last one)
    # mu.shape = batch_shape + (n+1,)
    mu_batch_shape = mu.shape[:-1]

    # Step 1: Sample v_bar ~ N(0, Σ) ∈ R^n, shape (*S, *B, D). The batch axes B of a batched scale/cov
    # broadcast with mu's; mu is broadcast to them.
    v_spatial_SBD, batch_shape = sample_tangent_noise(key, sigma, scale, cov, n, sample_shape, mu_batch_shape, dtype)
    mu = jnp.broadcast_to(mu, (*batch_shape, n + 1))

    # Step 2: Embed as tangent vector v = [0, v_bar] ∈ T_{μ₀}ℍⁿ at origin
    # Shape: (*S, *B, A) where A = n+1
    v_SBA = manifold.embed_spatial_0(v_spatial_SBD)

    # Step 3 & 4: Parallel transport and exponential map

    def transform_single(v_A, mu_A):
        """Transform a single (v, mu) pair."""
        u_A = manifold.ptransp_0(v_A, mu_A, c)  # Step 3: parallel transport to mu
        z_A = manifold.expmap(u_A, mu_A, c)  # Step 4: exponential map at mu
        return z_A

    return _batched_transform(transform_single, v_SBA, mu, sample_shape, batch_shape)


def log_prob(
    z: Float[Array, "... n_plus_1"],
    mu: Float[Array, "... n_plus_1"],
    sigma: Float[Array, "..."] | float | None = None,
    c: ScalarCurvature | None = None,
    manifold_module: Hyperboloid | None = None,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
) -> Float[Array, "..."]:
    """Compute log probability of wrapped normal distribution.

    Implements Algorithm 2 from the paper:
    1. Map z to u = exp_μ⁻¹(z) ∈ T_μℍⁿ (logarithmic map)
    2. Move u to v = PT_{μ→μ₀}(u) ∈ T_{μ₀}ℍⁿ (parallel transport to origin)
    3. Calculate log p(z) = log p(v) - log det(∂proj_μ(v)/∂v)

    Args:
        z: Sample point(s) on hyperboloid, shape (..., n+1)
        mu: Mean point on hyperboloid, shape (..., n+1). ``z`` and ``mu`` broadcast against
            each other: mu's batch axes pair with z's trailing batch axes, and any further
            leading axes of ``z`` are sample axes that share the mean.
        sigma: Deprecated (removed in 2.0), emits a ``DeprecationWarning``; use ``scale=`` or ``cov=``. A scalar
            or 1-D array of length n is a standard deviation (as ``scale=``), any 2-D array a covariance (as
            ``cov=``), so a (B, n) batch of standard deviations is misread as one covariance.
        c: Curvature (positive scalar). Required; the ``None`` default only lets ``sigma`` be left out.
        manifold_module: Optional Hyperboloid instance. Default: Hyperboloid(z.dtype)
        scale: Standard deviations of the spatial tangent noise (keyword-only): a scalar, shape (n,), or
            (..., n) / (..., 1) with batch axes that broadcast against those of ``z`` and ``mu``. O(n) per point.
        cov: Full covariance of the spatial tangent noise (keyword-only), shape (n, n) or a stack (..., n, n)
            that broadcasts against the batch axes of ``z`` and ``mu``.

    Returns:
        Log probability, shape (...) (manifold dimension removed), in the manifold's dtype: ``z``, ``mu``, ``c``
        and the noise parameters are cast to it.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from hyperbolix.distributions import wrapped_normal_hyperboloid
        >>>
        >>> # Compute log probability of samples
        >>> key = jax.random.PRNGKey(0)
        >>> mu = jnp.array([1.0, 0.0, 0.0])
        >>> z = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=0.1)
        >>> log_p = wrapped_normal_hyperboloid.log_prob(z, mu, c=1.0, scale=0.1)
        >>> log_p.shape
        ()
        >>>
        >>> # Batch computation
        >>> z_batch = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=0.1, sample_shape=(10,))
        >>> log_p_batch = wrapped_normal_hyperboloid.log_prob(z_batch, mu, c=1.0, scale=0.1)
        >>> log_p_batch.shape
        (10,)
    """
    c = check_noise_arguments("log_prob", sigma, scale, cov, c)
    # Use provided manifold module or default class instance
    if manifold_module is not None:
        manifold = manifold_module
    else:
        manifold = Hyperboloid(dtype=z.dtype)

    # The manifold's dtype decides: z, mu, c and the noise parameters are cast to it, so neither a float64 `c`
    # nor float64 points promote a float32 manifold's result, and float32 points do not run a float64
    # manifold's Gaussian term in float32.
    dtype = manifold.dtype
    z = manifold._cast(z)
    mu = manifold._cast(mu)
    c = manifold._cast_c(c)

    # Extract spatial dimension
    n = mu.shape[-1] - 1  # Spatial dimension

    # Batching layout: z is (*S, *B, A) and mu is (*B, A). The mean's batch axes pair with z's
    # trailing axes; the leading sample axes broadcast the mean. Steps 1 and 2 must use the
    # *same* layout — vmapping u and mu together over axis 0 (as step 2 used to) pairs a sample
    # axis with a batch axis and fails on sample()'s own output whenever both are present.
    # Both are first broadcast to that layout: a `z` with fewer leading axes than `mu` (one point
    # against a batch of means) would otherwise have its coordinate axis vmapped against mu's
    # batch axis, which is silently wrong when the batch size equals the dimension.
    full_shape = jnp.broadcast_shapes(z.shape, mu.shape)
    z = jnp.broadcast_to(z, full_shape)
    mu = jnp.broadcast_to(mu, full_shape[len(full_shape) - mu.ndim :])
    n_sample_dims = z.ndim - mu.ndim
    n_batch_dims = mu.ndim - 1

    # Steps 1 and 2 as one map: v = PT_{μ→μ₀}(log_μ(z)) = log_0((⊖μ) ⊕ z), the identity in
    # `_gyro_difference`'s docstring, shape (..., A). The composition `logmap` -> transport it replaces
    # stored u = log_μ(z) in the ambient chart at μ, whose components are cosh(a) times the vector's
    # length (a = scaled radius of the mean), so float32 lost eps·cosh(a) of v.
    # `close_pairs=True` reads a close pair off z_s - μ_s; the public `gyro_difference` leaves that
    # branch off because of its cost in the stacked layers, and here only correctness counts.
    def _origin_tangent_single(z_A, mu_A):
        centred_A = _hyperboloid_gyro_difference(manifold._cast(mu_A), manifold._cast(z_A), c, close_pairs=True)
        return manifold.logmap_0(centred_A, c)

    v_SBA = _vmap_sample_and_batch(_origin_tangent_single, n_sample_dims, n_batch_dims)(z, mu)

    # Step 3: Extract spatial components: v = [0, v_bar] at origin
    v_spatial_SBD = v_SBA[..., 1:]

    # Step 4: Compute log p(v) where v ~ N(0, Σ)
    log_p_v_SB = tangent_noise_log_prob(v_spatial_SBD, sigma, scale, cov, n, dtype)

    # Step 5: Compute log det Jacobian
    # Minkowski norm at origin: r = ||v_spatial|| (since v = [0, v_bar]). `safe_norm` gives the
    # finite (zero) gradient at z == mu that the old `floor_at(sum(v**2), MIN_NORM)` was there
    # for, without flooring r at 3.16e-8 and without `sum(v**2)` overflowing float32.
    # `_log_det_jacobian_from_r` is already NaN-free and stationary at r = 0. Its Taylor branch reads
    # the un-rooted `sum(v**2)`, which keeps the log-det's second derivative at z == mu.
    r_SB = safe_norm(v_spatial_SBD)
    r_sq_SB = jnp.sum(v_spatial_SBD**2, axis=-1)
    log_det_jac_SB = _log_det_jacobian_from_r(r_SB, c, n, r_sq=r_sq_SB)

    # Step 6: log p(z) = log p(v) - log det(∂proj_μ(v)/∂v)
    log_p_z_SB = log_p_v_SB - log_det_jac_SB

    return log_p_z_SB
