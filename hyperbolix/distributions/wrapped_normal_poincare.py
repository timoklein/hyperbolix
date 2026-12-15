"""Wrapped normal distribution on the Poincaré ball (Mathieu et al., NeurIPS 2019, arXiv:1901.06033).

Dimension key: S sample axes (``sample_shape``), B batch axes of the mean, D dimension ``n``.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from hyperbolix.manifolds.protocol import ScalarCurvature
from hyperbolix.utils.math_utils import safe_norm

from ._common import check_noise_arguments, sample_tangent_noise, tangent_noise_log_prob
from ._wrapped_normal_base import _batched_transform, _log_det_jacobian_from_r, _vmap_sample_and_batch


def sample(
    key: PRNGKeyArray,
    mu: Float[Array, "... n"],
    c: ScalarCurvature,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
    sample_shape: tuple[int, ...] = (),
    dtype=None,
) -> Float[Array, "..."]:
    """Sample the wrapped normal on the Poincaré ball.

    Draws ``v ~ N(0, Σ)`` in the tangent space at the origin, maps it to the ball with
    ``z₀ = exp_0(v)`` and moves it to the mean with the Möbius addition ``z = μ ⊕ z₀``; no parallel
    transport is needed. ``Σ`` is given in Riemannian coordinates: the Euclidean tangent vector is
    ``v/2``, since the conformal factor at the origin is ``λ(0) = 2``, as in the reference. Give the
    noise as exactly one of ``scale=`` and ``cov=``.

    Parameters
    ----------
    key : PRNGKeyArray
        Random key.
    mu : Array
        Mean on the Poincaré ball, shape ``(..., n)``.
    c : ScalarCurvature
        Curvature, a positive scalar.
    scale : array, float or None, optional
        Standard deviations of the tangent noise: a scalar (isotropic), shape ``(n,)`` (one per
        coordinate), or ``(..., n)`` or ``(..., 1)`` with leading axes paired with the batch axes of
        the means (a ``(B, n)`` array gives each of ``B`` means its own standard deviations).
    cov : Array or None, optional
        Full covariance of the tangent noise, symmetric positive definite, shape ``(n, n)`` or a stack
        ``(..., n, n)`` paired with the batch axes of the means.
    sample_shape : tuple of int, optional
        Shape of the samples, prepended to the output (default: ``()``).
    dtype : dtype or None, optional
        Compute and output dtype (default: the dtype of ``mu``).

    Returns
    -------
    Array
        Samples of shape ``sample_shape + B + (n,)``, where ``B`` broadcasts the batch axes of ``mu``
        with those of ``scale`` or ``cov``.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.distributions import wrapped_normal_poincare
    >>>
    >>> key = jax.random.PRNGKey(0)
    >>> mu = jnp.array([0.0, 0.0])
    >>> z = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=0.1)
    >>> z.shape
    (2,)
    >>> z = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=jnp.array([0.1, 0.2]), sample_shape=(5,))
    >>> z.shape
    (5, 2)
    >>> mu_batch = jnp.array([[0.0, 0.0], [0.1, 0.1]])
    >>> z = wrapped_normal_poincare.sample(key, mu_batch, c=1.0, scale=jnp.array([[0.1, 0.1], [0.2, 0.3]]))
    >>> z.shape
    (2, 2)
    """
    c = check_noise_arguments("sample", scale, cov, c)
    from ..manifolds.poincare import Poincare

    manifold = Poincare(dtype=dtype if dtype is not None else mu.dtype)

    if dtype is None:
        dtype = mu.dtype

    n = mu.shape[-1]
    mu_batch_shape = mu.shape[:-1]

    # v ~ N(0, Σ) at the origin, shape (*S, *B, D); the batch axes of a batched scale/cov broadcast with mu's.
    v_SBD, batch_shape = sample_tangent_noise(key, scale, cov, n, sample_shape, mu_batch_shape, dtype)
    mu = jnp.broadcast_to(mu, (*batch_shape, n))

    # Riemannian to Euclidean tangent coordinates at the origin: divide by λ(0) = 2, as the reference does.
    v_SBD = v_SBD / 2.0

    def transform_single(v_D, mu_D):
        """Transform a single (v, mu) pair."""
        z_0_D = manifold.expmap_0(v_D, c)
        z_D = manifold.addition(mu_D, z_0_D, c)
        return z_D

    return _batched_transform(transform_single, v_SBD, mu, sample_shape, batch_shape)


def log_prob(
    z: Float[Array, "... n"],
    mu: Float[Array, "... n"],
    c: ScalarCurvature,
    *,
    scale: Float[Array, "..."] | float | None = None,
    cov: Float[Array, "... n n"] | None = None,
) -> Float[Array, "..."]:
    """Log-density of the wrapped normal on the Poincaré ball.

    Maps ``z`` to ``u = log_μ(z)``, transports it to the origin, ``v = PT_{μ→0}(u)``, and returns
    ``log p(z) = log p(v) - (n-1)·log(sinh(√c·r)/(√c·r))`` with ``r`` the Riemannian norm of ``v``.

    Parameters
    ----------
    z : Array
        Points on the Poincaré ball, shape ``(..., n)``.
    mu : Array
        Mean on the Poincaré ball, shape ``(..., n)``. Its batch axes pair with the trailing batch
        axes of ``z``; further leading axes of ``z`` are sample axes that share the mean.
    c : ScalarCurvature
        Curvature, a positive scalar.
    scale : array, float or None, optional
        Standard deviations of the tangent noise: a scalar, shape ``(n,)``, or ``(..., n)`` or
        ``(..., 1)`` with batch axes that broadcast against those of ``z`` and ``mu``. O(n) per point.
    cov : Array or None, optional
        Full covariance of the tangent noise, shape ``(n, n)`` or a stack ``(..., n, n)`` that
        broadcasts against the batch axes of ``z`` and ``mu``.

    Returns
    -------
    Array
        Log-density, shape ``(...)``, in the dtype of ``z``; ``mu``, ``c`` and the noise parameters
        are cast to it.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.distributions import wrapped_normal_poincare
    >>>
    >>> key = jax.random.PRNGKey(0)
    >>> mu = jnp.array([0.0, 0.0])
    >>> z = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=0.1)
    >>> log_p = wrapped_normal_poincare.log_prob(z, mu, c=1.0, scale=0.1)
    >>> log_p.shape
    ()
    >>> z_batch = wrapped_normal_poincare.sample(key, mu, c=1.0, scale=0.1, sample_shape=(10,))
    >>> log_p_batch = wrapped_normal_poincare.log_prob(z_batch, mu, c=1.0, scale=0.1)
    >>> log_p_batch.shape
    (10,)
    """
    c = check_noise_arguments("log_prob", scale, cov, c)

    from ..manifolds.poincare import Poincare

    manifold = Poincare(dtype=z.dtype)

    # z's dtype decides: mu, c and the noise parameters are cast to it, so neither a float64 `c` nor a
    # float64 mean promotes a float32 result.
    dtype = manifold.dtype
    z = manifold._cast(z)
    mu = manifold._cast(mu)
    c = jnp.asarray(c, dtype=dtype)

    n = mu.shape[-1]

    # Batching layout: z is (*S, *B, D) and mu is (*B, D); mu's batch axes pair with z's trailing axes and
    # the sample axes broadcast the mean. Both maps below must use this same layout. Both inputs are
    # broadcast to it first: a z with fewer leading axes than mu would otherwise have its coordinate axis
    # vmapped against mu's batch axis, silently wrong when the batch size equals the dimension.
    full_shape = jnp.broadcast_shapes(z.shape, mu.shape)
    z = jnp.broadcast_to(z, full_shape)
    mu = jnp.broadcast_to(mu, full_shape[len(full_shape) - mu.ndim :])
    n_sample_dims = z.ndim - mu.ndim
    n_batch_dims = mu.ndim - 1

    # u = log_μ(z), shape (..., D)
    def _logmap_single(z_D, mu_D):
        return manifold.logmap(z_D, mu_D, c)

    u_SBD = _vmap_sample_and_batch(_logmap_single, n_sample_dims, n_batch_dims)(z, mu)

    # v = PT_{μ→0}(u)
    mu_0_D = jnp.zeros(n, dtype=dtype)

    def _ptransp_single(u_D, mu_D):
        return manifold.ptransp(u_D, mu_D, mu_0_D, c)

    v_SBD = _vmap_sample_and_batch(_ptransp_single, n_sample_dims, n_batch_dims)(u_SBD, mu)

    # log p(v) in Riemannian coordinates at the origin, v_riem = λ(0)·v = 2·v
    v_riem_SBD = v_SBD * 2.0
    log_p_v_SB = tangent_noise_log_prob(v_riem_SBD, scale, cov, n, dtype)

    # Log-det-Jacobian at the Riemannian norm r = 2·||v||. `safe_norm` gives a zero gradient at z == mu
    # without a floor on r; the Taylor branch reads the un-rooted sum(v**2), which keeps the second
    # derivative at z == mu.
    r_SB = 2.0 * safe_norm(v_SBD)
    r_sq_SB = 4.0 * jnp.sum(v_SBD**2, axis=-1)
    log_det_jac_SB = _log_det_jacobian_from_r(r_SB, c, n, r_sq=r_sq_SB)

    log_p_z_SB = log_p_v_SB - log_det_jac_SB

    return log_p_z_SB
