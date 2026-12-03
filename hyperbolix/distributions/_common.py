"""Common utilities for wrapped normal distributions.

Dimension key:
  D: spatial/manifold dimension (n)
"""

import math
import warnings

import jax
import jax.numpy as jnp
from jax.scipy.stats import multivariate_normal
from jaxtyping import Array, Float, PRNGKeyArray

_SIGMA_DEPRECATION = (
    "`sigma` is deprecated and will be removed in hyperbolix 2.0. Pass `scale=` (standard deviations, shape () or "
    "(..., n); a (B, n) array gives each mean its own) or `cov=` (a full covariance, shape (..., n, n)) instead. "
    "`sigma` keeps its meaning until then: a scalar or 1-D array is a standard deviation, any 2-D array a covariance."
)


def check_noise_arguments[C](fn_name: str, sigma, scale, cov, c: C | None) -> C:
    """Validate the noise parameterization of a wrapped-normal ``sample``/``log_prob`` call.

    Exactly one of ``sigma`` (deprecated), ``scale`` and ``cov`` must be given, and ``c`` is required (it has a
    ``None`` default only so that ``sigma`` before it can be left out). ``sigma`` emits a ``DeprecationWarning``
    attributed to the caller of ``fn_name``.

    Returns:
        ``c``, known to be set.

    Raises:
        TypeError: If ``c`` is missing, or not exactly one of ``sigma``/``scale``/``cov`` is given.
    """
    if c is None:
        raise TypeError(f"{fn_name}() missing required argument: 'c'")
    given = [name for name, value in (("sigma", sigma), ("scale", scale), ("cov", cov)) if value is not None]
    if len(given) != 1:
        raise TypeError(
            f"{fn_name}() takes exactly one of sigma (deprecated), scale= or cov=, got "
            f"{' and '.join(given) if given else 'none of them'}"
        )
    if sigma is not None:
        # stacklevel 3: warn -> check_noise_arguments -> sample/log_prob -> the caller's line.
        warnings.warn(_SIGMA_DEPRECATION, DeprecationWarning, stacklevel=3)
    return c


def scale_to_std(scale: Float[Array, "..."] | float, n: int, dtype) -> Float[Array, "..."]:
    """Cast ``scale`` (standard deviations) to ``dtype`` and check that it broadcasts against ``(..., n)``.

    Args:
        scale: Standard deviations: a scalar (isotropic), or an array whose last axis has length ``n`` (one
            standard deviation per coordinate) or 1 (isotropic per row). Leading axes are batch axes. The sign is
            irrelevant (the distribution is ``N(0, diag(scale²))``); a zero gives a degenerate density.
        n: Spatial dimension.
        dtype: Output dtype.

    Returns:
        ``scale`` as an array of ``dtype``, shape unchanged.

    Raises:
        ValueError: If the last axis has a length other than ``n`` or 1.
    """
    std = jnp.asarray(scale, dtype=dtype)
    if std.ndim > 0 and std.shape[-1] not in (1, n):
        raise ValueError(f"scale must have shape () or (..., {n}) (or (..., 1)), got {std.shape}")
    return std


def check_cov(cov: Float[Array, "... n n"], n: int, dtype) -> Float[Array, "... n n"]:
    """Cast a covariance (or a stack of them) to ``dtype`` and check its shape is ``(..., n, n)``."""
    cov_arr = jnp.asarray(cov, dtype=dtype)
    if cov_arr.ndim < 2 or cov_arr.shape[-2:] != (n, n):
        raise ValueError(f"cov must have shape (..., {n}, {n}), got {cov_arr.shape}")
    return cov_arr


def diagonal_gaussian_log_prob(v: Float[Array, "... n"], std: Float[Array, "..."]) -> Float[Array, "..."]:
    """Log-density of a zero-mean Gaussian with independent coordinates, ``N(0, diag(std²))``.

    log p(v) = -n/2·log(2π) - Σ_i log|std_i| - 1/2·Σ_i (v_i / std_i)²

    The density depends on ``std²`` only, so a negative standard deviation means its absolute value, as in
    sampling (``std·noise``) and as for the deprecated ``sigma`` (which is squared into a covariance).

    ``std`` is a scalar or broadcasts against ``v`` (``(..., n)`` or ``(..., 1)``); its batch axes and ``v``'s
    broadcast. O(n) per point, no Cholesky factorization.

    Args:
        v: Vector(s), shape (..., n).
        std: Standard deviations, from :func:`scale_to_std`.

    Returns:
        Log probability, shape: the broadcast batch shape of ``v`` and ``std``.
    """
    n = v.shape[-1]
    std_full_D = jnp.broadcast_to(std, jnp.broadcast_shapes(jnp.shape(std), (n,)))  # (..., n)
    log_det_half = jnp.sum(jnp.log(jnp.abs(std_full_D)), axis=-1)  # Σ log|std_i| = 1/2·log|Σ|
    mahalanobis = jnp.sum((v / std) ** 2, axis=-1)
    return -0.5 * mahalanobis - log_det_half - 0.5 * n * math.log(2.0 * math.pi)


def sigma_to_cov(
    sigma: Float[Array, "..."] | float,
    n: int,
    dtype,
) -> Float[Array, "n n"]:
    """Convert sigma parameterization to covariance matrix.

    Args:
        sigma: Covariance parameterization. Can be:
            - Scalar: isotropic covariance sigma^2 I (n x n)
            - 1D array of length n: diagonal covariance diag(sigma_1^2, ..., sigma_n^2)
            - 2D array (n, n): full covariance matrix (must be SPD)
        n: Spatial dimension
        dtype: Output dtype

    Returns:
        Covariance matrix of shape (n, n)

    Raises:
        ValueError: If sigma dimensions don't match expected dimension n

    A stack of covariances ``(..., n, n)`` passes through unchanged. ``log_prob`` broadcasts it
    against the batch (one covariance per mean); sampling takes one covariance only and rejects
    a stack in :func:`sample_gaussian`.
    """
    sigma_arr = jnp.asarray(sigma, dtype=dtype)

    if sigma_arr.ndim == 0:  # Scalar -> isotropic covariance sigma^2 I
        return (sigma_arr**2) * jnp.eye(n, dtype=dtype)
    elif sigma_arr.ndim == 1:  # Vector -> diagonal covariance
        if sigma_arr.shape[0] != n:
            raise ValueError(f"Diagonal sigma must have length {n}, got {sigma_arr.shape[0]}")
        return jnp.diag(sigma_arr**2)
    else:  # Matrix -> full covariance
        if sigma_arr.shape[-2:] != (n, n):
            raise ValueError(f"Covariance matrix must be ({n}, {n}), got {sigma_arr.shape}")
        return sigma_arr


def sample_gaussian(
    key: PRNGKeyArray,
    cov: Float[Array, "n n"],
    sample_shape: tuple[int, ...] = (),
    dtype=None,
) -> Float[Array, "..."]:
    """Sample from zero-mean multivariate normal with given covariance.

    Args:
        key: JAX random key
        cov: Covariance matrix, shape (n, n)
        sample_shape: Shape of samples to draw, prepended to output
        dtype: Output dtype

    Returns:
        Samples from N(0, cov), shape sample_shape + (n,)

    Raises:
        ValueError: If ``cov`` is a stack of covariances. The dimension is read off its first
            axis, so a stack would otherwise fail inside ``jax.random.multivariate_normal`` with
            a message about mismatched shapes.
    """
    if cov.ndim != 2:
        raise ValueError(
            f"sampling takes one covariance (a scalar, a vector of length n or an (n, n) matrix), got a stack of "
            f"shape {cov.shape}; draw per covariance with jax.vmap, or pass sample_shape for more samples"
        )
    n = cov.shape[0]
    mean_D = jnp.zeros(n, dtype=dtype or cov.dtype)
    return jax.random.multivariate_normal(key, mean_D, cov, shape=sample_shape, dtype=dtype)


def gaussian_log_prob(
    v: Float[Array, "... n"],
    sigma: Float[Array, "..."] | float,
    n: int,
    dtype,
) -> Float[Array, "..."]:
    """Compute log probability of zero-mean Gaussian.

    For v ~ N(0, Sigma), computes:
    log p(v) = -n/2 * log(2pi) - 1/2 * log|Sigma| - 1/2 * v^T Sigma^(-1) v

    Args:
        v: Vector(s) in tangent space, shape (..., n)
        sigma: Covariance parameterization (scalar, 1D, or 2D)
        n: Dimension
        dtype: Data type

    Returns:
        Log probability, shape (...)
    """
    cov_DD = sigma_to_cov(sigma, n, dtype)
    mean_D = jnp.zeros(n, dtype=dtype)
    return jnp.asarray(multivariate_normal.logpdf(v, mean_D, cov_DD))


def sample_tangent_noise(
    key: PRNGKeyArray,
    sigma: Float[Array, "..."] | float | None,
    scale: Float[Array, "..."] | float | None,
    cov: Float[Array, "... n n"] | None,
    n: int,
    sample_shape: tuple[int, ...],
    mu_batch_shape: tuple[int, ...],
    dtype,
) -> tuple[Float[Array, "..."], tuple[int, ...]]:
    """Draw the origin-tangent noise of a wrapped normal from whichever of sigma/scale/cov was given.

    The batch axes of ``scale`` (all but its last) or of ``cov`` (all but its last two) broadcast against the
    means' batch axes ``mu_batch_shape``; ``sigma`` takes one covariance only (:func:`sample_gaussian`).

    Args:
        key: JAX random key.
        sigma: Deprecated parameterization (see :func:`sigma_to_cov`), or None.
        scale: Standard deviations (see :func:`scale_to_std`), or None.
        cov: Covariance ``(..., n, n)``, or None.
        n: Spatial dimension.
        sample_shape: Leading sample axes S.
        mu_batch_shape: Batch axes of the means.
        dtype: Output dtype.

    Returns:
        ``(v, batch_shape)``: noise of shape ``(*S, *batch_shape, n)`` and the batch shape ``B`` the means must be
        broadcast to. A scalar or ``(n,)`` scale and an ``(n, n)`` covariance give the same draws as the
        equivalent ``sigma`` (the diagonal case multiplies the same normal draws by the standard deviations, which
        is what the Cholesky factor of a diagonal covariance does).
    """
    if scale is not None:
        std = scale_to_std(scale, n, dtype)
        batch_shape = (
            tuple(jnp.broadcast_shapes(tuple(mu_batch_shape), std.shape[:-1])) if std.ndim > 0 else tuple(mu_batch_shape)
        )
        noise_SBD = jax.random.normal(key, (*sample_shape, *batch_shape, n), dtype=dtype)
        return std * noise_SBD, batch_shape
    if cov is not None:
        cov_BDD = check_cov(cov, n, dtype)
        batch_shape = tuple(jnp.broadcast_shapes(tuple(mu_batch_shape), cov_BDD.shape[:-2]))
        mean_D = jnp.zeros(n, dtype=dtype)
        noise_SBD = jax.random.multivariate_normal(key, mean_D, cov_BDD, shape=(*sample_shape, *batch_shape), dtype=dtype)
        return noise_SBD, batch_shape
    cov_DD = sigma_to_cov(sigma, n, dtype)  # type: ignore[arg-type]  # check_noise_arguments: sigma is set here
    noise_SBD = sample_gaussian(key, cov_DD, sample_shape=(*sample_shape, *mu_batch_shape), dtype=dtype)
    return noise_SBD, tuple(mu_batch_shape)


def tangent_noise_log_prob(
    v: Float[Array, "... n"],
    sigma: Float[Array, "..."] | float | None,
    scale: Float[Array, "..."] | float | None,
    cov: Float[Array, "... n n"] | None,
    n: int,
    dtype,
) -> Float[Array, "..."]:
    """Log-density of the origin-tangent noise ``v`` under whichever of sigma/scale/cov was given.

    ``scale`` takes the O(n) diagonal form (:func:`diagonal_gaussian_log_prob`); ``cov`` and ``sigma`` the
    Cholesky-based :func:`gaussian_log_prob`. Batch axes broadcast against ``v``'s.
    """
    if scale is not None:
        return diagonal_gaussian_log_prob(v, scale_to_std(scale, n, dtype))
    if cov is not None:
        return gaussian_log_prob(v, check_cov(cov, n, dtype), n, dtype)
    return gaussian_log_prob(v, sigma, n, dtype)  # type: ignore[arg-type]  # check_noise_arguments: sigma is set here
