"""Wrapped normal distribution on the hyperboloid (Nagano et al., ICML 2019, arXiv:1902.02992).

Dimension key: S sample axes (``sample_shape``), B batch axes of the mean, D spatial dimension
``n``, A ambient dimension ``n + 1``.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from ..manifolds.hyperboloid import Hyperboloid
from ..manifolds.hyperboloid import _gyro_difference as _hyperboloid_gyro_difference
from ..manifolds.protocol import ScalarCurvature
from ..utils.math_utils import safe_sqrt
from ._common import check_noise_arguments, sample_tangent_noise, tangent_noise_log_prob
from ._wrapped_normal_base import _batched_transform, _log_det_jacobian_from_r, _vmap_sample_and_batch


def sample(
    key: PRNGKeyArray,
    mu: Float[Array, "... n_plus_1"],
    c: ScalarCurvature,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
    sample_shape: tuple[int, ...] = (),
    dtype=None,
) -> Float[Array, "..."]:
    """Sample the wrapped normal on the hyperboloid.

    Draws ``v̄ ~ N(0, Σ)`` in ``R^n``, embeds it as the tangent vector ``v = (0, v̄)`` at the origin,
    transports it to the mean, ``u = PT_{μ₀→μ}(v)``, and maps it to the manifold, ``z = exp_μ(u)``.
    Give the noise as exactly one of ``scale=`` and ``cov=``, in spatial coordinates (``n``, not
    ``n + 1``).

    Parameters
    ----------
    key : PRNGKeyArray
        Random key.
    mu : Array
        Mean on the hyperboloid in ambient coordinates, shape ``(..., n+1)``.
    c : ScalarCurvature
        Curvature, a positive scalar.
    scale : array, float or None, optional
        Standard deviations of the spatial tangent noise: a scalar (isotropic), shape ``(n,)`` (one
        per coordinate), or ``(..., n)`` or ``(..., 1)`` with leading axes paired with the batch axes
        of the means (a ``(B, n)`` array gives each of ``B`` means its own standard deviations).
    cov : Array or None, optional
        Full covariance of the spatial tangent noise, symmetric positive definite, shape ``(n, n)``
        or a stack ``(..., n, n)`` paired with the batch axes of the means.
    sample_shape : tuple of int, optional
        Shape of the samples, prepended to the output (default: ``()``).
    dtype : dtype or None, optional
        Compute and output dtype (default: the dtype of ``mu``).

    Returns
    -------
    Array
        Samples of shape ``sample_shape + B + (n+1,)``, where ``B`` broadcasts the batch axes of
        ``mu`` with those of ``scale`` or ``cov``.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.distributions import wrapped_normal_hyperboloid
    >>>
    >>> key = jax.random.PRNGKey(0)
    >>> mu = jnp.array([1.0, 0.0, 0.0])  # origin of H^2
    >>> z = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=0.1)
    >>> z.shape
    (3,)
    >>> z = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=jnp.array([0.1, 0.2]), sample_shape=(5,))
    >>> z.shape
    (5, 3)
    >>> mu_batch = jnp.array([[1.0, 0.0, 0.0], [1.0, 0.1, 0.1]])
    >>> z = wrapped_normal_hyperboloid.sample(key, mu_batch, c=1.0, scale=jnp.array([[0.1, 0.1], [0.2, 0.3]]))
    >>> z.shape
    (2, 3)
    """
    c = check_noise_arguments("sample", scale, cov, c)
    manifold = Hyperboloid(dtype=dtype if dtype is not None else mu.dtype)

    if dtype is None:
        dtype = mu.dtype

    n = mu.shape[-1] - 1
    mu_batch_shape = mu.shape[:-1]

    # v_bar ~ N(0, Σ), shape (*S, *B, D); the batch axes of a batched scale/cov broadcast with mu's.
    v_spatial_SBD, batch_shape = sample_tangent_noise(key, scale, cov, n, sample_shape, mu_batch_shape, dtype)
    mu = jnp.broadcast_to(mu, (*batch_shape, n + 1))

    # v = (0, v_bar) at the origin, shape (*S, *B, A)
    v_SBA = manifold.embed_spatial_0(v_spatial_SBD)

    def transform_single(v_A, mu_A):
        """Transform a single (v, mu) pair."""
        u_A = manifold.ptransp_0(v_A, mu_A, c)
        z_A = manifold.expmap(u_A, mu_A, c)
        return z_A

    return _batched_transform(transform_single, v_SBA, mu, sample_shape, batch_shape)


def log_prob(
    z: Float[Array, "... n_plus_1"],
    mu: Float[Array, "... n_plus_1"],
    c: ScalarCurvature,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
) -> Float[Array, "..."]:
    """Log-density of the wrapped normal on the hyperboloid.

    Maps ``z`` to the origin tangent vector ``v = PT_{μ→μ₀}(log_μ(z))`` and returns
    ``log p(z) = log p(v̄) - (n-1)·log(sinh(√c·r)/(√c·r))`` with ``r = ‖v̄‖``. The map is computed as
    ``log_0((⊖μ) ⊕ z)``, which avoids the float32 loss of ``eps·cosh(a)`` that the ambient
    ``log_μ(z)`` suffers at a mean of scaled radius ``a``.

    Parameters
    ----------
    z : Array
        Points on the hyperboloid, shape ``(..., n+1)``.
    mu : Array
        Mean on the hyperboloid, shape ``(..., n+1)``. Its batch axes pair with the trailing batch
        axes of ``z``; further leading axes of ``z`` are sample axes that share the mean.
    c : ScalarCurvature
        Curvature, a positive scalar.
    scale : array, float or None, optional
        Standard deviations of the spatial tangent noise: a scalar, shape ``(n,)``, or ``(..., n)`` or
        ``(..., 1)`` with batch axes that broadcast against those of ``z`` and ``mu``. O(n) per point.
    cov : Array or None, optional
        Full covariance of the spatial tangent noise, shape ``(n, n)`` or a stack ``(..., n, n)`` that
        broadcasts against the batch axes of ``z`` and ``mu``.

    Returns
    -------
    Array
        Log-density, shape ``(...)``, in the manifold's dtype (that of ``z``); ``mu``, ``c`` and the
        noise parameters are cast to it.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.distributions import wrapped_normal_hyperboloid
    >>>
    >>> key = jax.random.PRNGKey(0)
    >>> mu = jnp.array([1.0, 0.0, 0.0])
    >>> z = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=0.1)
    >>> log_p = wrapped_normal_hyperboloid.log_prob(z, mu, c=1.0, scale=0.1)
    >>> log_p.shape
    ()
    >>> z_batch = wrapped_normal_hyperboloid.sample(key, mu, c=1.0, scale=0.1, sample_shape=(10,))
    >>> log_p_batch = wrapped_normal_hyperboloid.log_prob(z_batch, mu, c=1.0, scale=0.1)
    >>> log_p_batch.shape
    (10,)
    """
    c = check_noise_arguments("log_prob", scale, cov, c)
    manifold = Hyperboloid(dtype=z.dtype)

    # z's dtype decides: mu, c and the noise parameters are cast to it, so neither a float64 `c` nor a
    # float64 mean promotes a float32 result.
    dtype = manifold.dtype
    z = manifold._cast(z)
    mu = manifold._cast(mu)
    c = manifold._cast_c(c)

    n = mu.shape[-1] - 1

    # Batching layout: z is (*S, *B, A) and mu is (*B, A); mu's batch axes pair with z's trailing axes and
    # the sample axes broadcast the mean. Both inputs are broadcast to it first: a z with fewer leading axes
    # than mu would otherwise have its coordinate axis vmapped against mu's batch axis, silently wrong when
    # the batch size equals the dimension.
    full_shape = jnp.broadcast_shapes(z.shape, mu.shape)
    z = jnp.broadcast_to(z, full_shape)
    mu = jnp.broadcast_to(mu, full_shape[len(full_shape) - mu.ndim :])
    n_sample_dims = z.ndim - mu.ndim
    n_batch_dims = mu.ndim - 1

    # v = PT_{μ→μ₀}(log_μ(z)) = log_0((⊖μ) ⊕ z), shape (..., A). Do not go through u = log_μ(z): its ambient
    # components are cosh(a) times its length (a the scaled radius of the mean), so float32 loses eps·cosh(a)
    # of v. `close_pairs=True` reads a close pair off z_s - μ_s, which the public `gyro_difference` skips
    # for cost.
    def _origin_tangent_single(z_A, mu_A):
        centred_A = _hyperboloid_gyro_difference(manifold._cast(mu_A), manifold._cast(z_A), c, close_pairs=True)
        return manifold.logmap_0(centred_A, c)

    v_SBA = _vmap_sample_and_batch(_origin_tangent_single, n_sample_dims, n_batch_dims)(z, mu)

    # v = (0, v_bar) at the origin
    v_spatial_SBD = v_SBA[..., 1:]

    log_p_v_SB = tangent_noise_log_prob(v_spatial_SBD, scale, cov, n, dtype)

    # Log-det-Jacobian at r = ||v_bar||, the root of the un-rooted sum(v**2) that the Taylor branch reads (which
    # keeps the second derivative at z == mu). ||v_bar|| is the geodesic distance of two float32 points, so the
    # sum cannot overflow. `safe_sqrt` gives a zero gradient at z == mu, and below the Taylor gate r only
    # selects the branch.
    r_sq_SB = jnp.sum(v_spatial_SBD**2, axis=-1)
    r_SB = safe_sqrt(r_sq_SB)
    log_det_jac_SB = _log_det_jacobian_from_r(r_SB, c, n, r_sq=r_sq_SB)

    log_p_z_SB = log_p_v_SB - log_det_jac_SB

    return log_p_z_SB
