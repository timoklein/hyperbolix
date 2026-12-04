"""Wrapped normal distribution on Poincaré ball.

Simpler implementation than hyperboloid: ``sample`` needs no parallel transport, just the
exponential map at the origin and a Möbius addition. ``log_prob`` still parallel-transports
the log-map back to the origin, exactly as the hyperboloid version does.

Dimension key:
  S: sample dimensions (from sample_shape)
  B: batch dimensions (from mu batch shape)
  D: spatial/manifold dimension (n)

References:
    Mathieu et al. "Continuous Hierarchical Representations with Poincaré Variational Auto-Encoders"
    NeurIPS 2019. https://arxiv.org/abs/1901.06033
"""

import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from hyperbolix.manifolds import Manifold
from hyperbolix.manifolds.protocol import ScalarCurvature
from hyperbolix.utils.math_utils import safe_norm

from ._common import check_noise_arguments, sample_tangent_noise, tangent_noise_log_prob
from ._wrapped_normal_base import _batched_transform, _log_det_jacobian_from_r, _vmap_sample_and_batch


def sample(
    key: PRNGKeyArray,
    mu: Float[Array, "... n"],
    sigma: Float[Array, "..."] | float | None = None,
    c: float | None = None,
    sample_shape: tuple[int, ...] = (),
    dtype=None,
    manifold_module: Manifold | None = None,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
) -> Float[Array, "..."]:
    """Sample from wrapped normal distribution on Poincaré ball.

    Simpler than hyperboloid version - no parallel transport needed!

    Algorithm:
    1. Sample v ~ N(0, Σ) ∈ R^n (directly in tangent space, no embedding)
    2. Map to ball at origin: z_0 = exp_0(v)
    3. Move to mean: z = μ ⊕ z_0 (Möbius addition)

    Give the noise as exactly one of ``scale=`` and ``cov=`` (or the deprecated ``sigma``).

    Args:
        key: JAX random key
        mu: Mean point on Poincaré ball, shape (..., n)
        sigma: Deprecated (removed in 2.0), emits a ``DeprecationWarning``; use ``scale=`` or ``cov=``. A scalar
            or 1-D array of length n is a standard deviation (as ``scale=``), a 2-D (n, n) array a covariance
            (as ``cov=``). It takes one covariance only, so a (B, n) batch of standard deviations is misread.
        c: Curvature (positive scalar). Required; the ``None`` default only lets ``sigma`` be left out.
        sample_shape: Shape of samples to draw, prepended to output. Default: ()
        dtype: Output dtype. Default: infer from mu
        manifold_module: Optional Poincare instance. Default: Poincare(dtype)
        scale: Standard deviations of the tangent noise (keyword-only): a scalar (isotropic), shape (n,) (one per
            coordinate) or (..., n) / (..., 1), whose leading axes are batch axes paired with the means' batch
            axes (a (B, n) array gives each of B means its own diagonal standard deviations).
        cov: Full covariance of the tangent noise (keyword-only), shape (n, n) or a stack (..., n, n) paired
            with the means' batch axes. Must be symmetric positive definite.

    Returns:
        Samples from wrapped normal distribution, shape ``sample_shape + B + (n,)``, where ``B`` is the
        broadcast of ``mu``'s batch axes with those of ``scale``/``cov`` (``mu.shape[:-1]`` for ``sigma``).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from hyperbolix.distributions import wrapped_normal_poincare
        >>>
        >>> # Single sample with isotropic noise
        >>> key = jax.random.PRNGKey(0)
        >>> mu = jnp.array([0.0, 0.0])  # Origin in Poincaré ball
        >>> z = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=0.1)
        >>> z.shape
        (2,)
        >>>
        >>> # Multiple samples with one standard deviation per coordinate
        >>> z = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=jnp.array([0.1, 0.2]), sample_shape=(5,))
        >>> z.shape
        (5, 2)
        >>>
        >>> # Batch of means, each with its own standard deviations
        >>> mu_batch = jnp.array([[0.0, 0.0], [0.1, 0.1]])  # (2, 2)
        >>> z = wrapped_normal_poincare.sample(key, mu_batch, c=1.0, scale=jnp.array([[0.1, 0.1], [0.2, 0.3]]))
        >>> z.shape
        (2, 2)
    """
    c = check_noise_arguments("sample", sigma, scale, cov, c)
    # Use provided manifold module or default class instance
    if manifold_module is not None:
        manifold = manifold_module
    else:
        from ..manifolds.poincare import Poincare

        _dtype = dtype if dtype is not None else mu.dtype
        manifold = Poincare(dtype=_dtype)

    # Determine output dtype
    if dtype is None:
        dtype = mu.dtype

    # Extract dimension
    n = mu.shape[-1]  # Dimension of Poincaré ball

    # Determine batch shape from mu (all dims except the last one)
    # mu.shape = batch_shape + (n,)
    mu_batch_shape = mu.shape[:-1]

    # Step 1: Sample v ~ N(0, Σ) ∈ R^n (directly in tangent space at origin), shape (*S, *B, D). The batch
    # axes B of a batched scale/cov broadcast with mu's; mu is broadcast to them.
    v_SBD, batch_shape = sample_tangent_noise(key, sigma, scale, cov, n, sample_shape, mu_batch_shape, dtype)
    mu = jnp.broadcast_to(mu, (*batch_shape, n))

    # Scale Euclidean tangent vector to Riemannian tangent space coordinates.
    # At origin, the conformal factor λ(0) = 2/(1 - c·0) = 2, so Riemannian
    # coordinates require dividing by λ(0). This matches the reference (Mathieu et al.
    # 2019) which does v = v / lambda_x(zero) before the exponential map.
    v_SBD = v_SBD / 2.0

    # Step 2: Map to ball at origin: z_0 = exp_0(v)
    # Step 3: Move to mean: z = μ ⊕ z_0

    def transform_single(v_D, mu_D):
        """Transform a single (v, mu) pair."""
        z_0_D = manifold.expmap_0(v_D, c)
        z_D = manifold.addition(mu_D, z_0_D, c)
        return z_D

    return _batched_transform(transform_single, v_SBD, mu, sample_shape, batch_shape)


def log_prob(
    z: Float[Array, "... n"],
    mu: Float[Array, "... n"],
    sigma: Float[Array, "..."] | float | None = None,
    c: ScalarCurvature | None = None,
    manifold_module: Manifold | None = None,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
) -> Float[Array, "..."]:
    """Compute log probability of wrapped normal distribution on Poincaré ball.

    Implements Algorithm 2 from the paper adapted for Poincaré ball:
    1. Map z to u = log_μ(z) ∈ T_μB^n (logarithmic map)
    2. Move u to v = PT_{μ→0}(u) ∈ T_0B^n (parallel transport to origin)
    3. Calculate log p(z) = log p(v) - log det(∂proj_μ(v)/∂v)

    Args:
        z: Sample point(s) on Poincaré ball, shape (..., n)
        mu: Mean point on Poincaré ball, shape (..., n). ``z`` and ``mu`` broadcast against
            each other: mu's batch axes pair with z's trailing batch axes, and any further
            leading axes of ``z`` are sample axes that share the mean.
        sigma: Deprecated (removed in 2.0), emits a ``DeprecationWarning``; use ``scale=`` or ``cov=``. A scalar
            or 1-D array of length n is a standard deviation (as ``scale=``), any 2-D array a covariance (as
            ``cov=``), so a (B, n) batch of standard deviations is misread as one covariance.
        c: Curvature (positive scalar). Required; the ``None`` default only lets ``sigma`` be left out.
        manifold_module: Optional Poincare instance. Default: Poincare(z.dtype)
        scale: Standard deviations of the tangent noise (keyword-only): a scalar, shape (n,), or (..., n) /
            (..., 1) with batch axes that broadcast against those of ``z`` and ``mu``. O(n) per point.
        cov: Full covariance of the tangent noise (keyword-only), shape (n, n) or a stack (..., n, n) that
            broadcasts against the batch axes of ``z`` and ``mu``.

    Returns:
        Log probability, shape (...) (spatial dimension removed), in the manifold's dtype: ``z``, ``mu``, ``c``
        and the noise parameters are cast to it.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from hyperbolix.distributions import wrapped_normal_poincare
        >>>
        >>> # Compute log probability of samples
        >>> key = jax.random.PRNGKey(0)
        >>> mu = jnp.array([0.0, 0.0])
        >>> z = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=0.1)
        >>> log_p = wrapped_normal_poincare.log_prob(z, mu, c=1.0, scale=0.1)
        >>> log_p.shape
        ()
        >>>
        >>> # Batch computation
        >>> z_batch = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=0.1, sample_shape=(10,))
        >>> log_p_batch = wrapped_normal_poincare.log_prob(z_batch, mu, c=1.0, scale=0.1)
        >>> log_p_batch.shape
        (10,)
    """
    c = check_noise_arguments("log_prob", sigma, scale, cov, c)

    # Use provided manifold module or default class instance
    if manifold_module is not None:
        manifold = manifold_module
    else:
        from ..manifolds.poincare import Poincare

        manifold = Poincare(dtype=z.dtype)

    # The manifold's dtype decides: z, mu, c and the noise parameters are cast to it, so neither a float64 `c`
    # nor float64 points promote a float32 manifold's result, and float32 points do not run a float64
    # manifold's Gaussian term in float32.
    dtype = manifold.dtype
    z = manifold._cast(z)
    mu = manifold._cast(mu)
    c = jnp.asarray(c, dtype=dtype)

    # Extract dimension
    n = mu.shape[-1]  # Dimension of Poincaré ball

    # Batching layout: z is (*S, *B, D) and mu is (*B, D). The mean's batch axes pair with z's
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

    # Step 1: Map z to tangent space at mu: u = log_μ(z), shape (..., D)
    def _logmap_single(z_D, mu_D):
        return manifold.logmap(z_D, mu_D, c)

    u_SBD = _vmap_sample_and_batch(_logmap_single, n_sample_dims, n_batch_dims)(z, mu)

    # Step 2: Parallel transport from mu to origin: v = PT_{μ→0}(u)
    mu_0_D = jnp.zeros(n, dtype=dtype)

    def _ptransp_single(u_D, mu_D):
        return manifold.ptransp(u_D, mu_D, mu_0_D, c)

    v_SBD = _vmap_sample_and_batch(_ptransp_single, n_sample_dims, n_batch_dims)(u_SBD, mu)

    # Step 3: Compute log p(v) where v ~ N(0, Σ)
    # Scale to Riemannian coordinates: v_riem = λ(0) · v_euclid = 2 · v
    v_riem_SBD = v_SBD * 2.0
    log_p_v_SB = tangent_noise_log_prob(v_riem_SBD, sigma, scale, cov, n, dtype)

    # Step 4: Compute log det Jacobian
    # Riemannian norm r = λ(0) · ||v||_E = 2 · ||v||_E, via `safe_norm`. It supplies exactly what
    # the old `sqrt(floor_at(sum(v**2), MIN_NORM))` was there for — a finite (zero) gradient at
    # z == mu, where sqrt'(0) is infinite — without the floor's side effect: flooring the *squared*
    # norm at 1e-15 pinned r at 2·3.16e-8 for every tangent vector shorter than that, and
    # `sum(v**2)` overflowed float32 past ||v|| = 1.8e19. `_log_det_jacobian_from_r` is already
    # NaN-free and stationary at r = 0 (double-`where` plus the Taylor branch), so r = 0 is safe.
    # The Taylor branch reads the un-rooted `sum(v**2)`, which keeps the log-det's second derivative
    # at z == mu.
    r_SB = 2.0 * safe_norm(v_SBD)
    r_sq_SB = 4.0 * jnp.sum(v_SBD**2, axis=-1)
    log_det_jac_SB = _log_det_jacobian_from_r(r_SB, c, n, r_sq=r_sq_SB)

    # Step 5: log p(z) = log p(v) - log det(∂proj_μ(v)/∂v)
    log_p_z_SB = log_p_v_SB - log_det_jac_SB

    return log_p_z_SB
