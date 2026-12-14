"""Gaussian noise and log-densities shared by the wrapped normal distributions.

Dimension key: S sample axes, B batch axes, D spatial dimension ``n``.
"""

import math

import jax
import jax.numpy as jnp
from jax.scipy.stats import multivariate_normal
from jaxtyping import Array, Float, PRNGKeyArray


def check_noise_arguments[C](fn_name: str, scale, cov, c: C | None) -> C:
    """Validate the noise arguments of a wrapped-normal ``sample`` or ``log_prob`` call.

    Exactly one of ``scale`` and ``cov`` must be given, and ``c`` is required.

    Args:
        fn_name: Name of the calling function, for the error message.
        scale: Standard deviations, or None.
        cov: Covariance, or None.
        c: The curvature.

    Returns:
        ``c``, known to be set.

    Raises:
        TypeError: If ``c`` is missing, or not exactly one of ``scale`` and ``cov`` is given.
    """
    if c is None:
        raise TypeError(f"{fn_name}() missing required argument: 'c'")
    given = [name for name, value in (("scale", scale), ("cov", cov)) if value is not None]
    if len(given) != 1:
        raise TypeError(
            f"{fn_name}() takes exactly one of scale= or cov=, got {' and '.join(given) if given else 'none of them'}"
        )
    return c


def scale_to_std(scale: Float[Array, "..."] | float, n: int, dtype) -> Float[Array, "..."]:
    """Cast ``scale`` (standard deviations) to ``dtype`` and check that it broadcasts against ``(..., n)``.

    Args:
        scale: Standard deviations: a scalar (isotropic), or an array whose last axis has length ``n`` (one per
            coordinate) or 1 (isotropic per row); leading axes are batch axes. The sign is irrelevant, since the
            distribution is ``N(0, diag(scale²))``; a zero gives a degenerate density.
        n: Spatial dimension.
        dtype: Output dtype.

    Returns:
        ``scale`` as an array of ``dtype``, of unchanged shape.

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
    """Log-density of ``N(0, diag(std²))``, in O(n) per point without a Cholesky factorization.

    ``log p(v) = -n/2·log(2π) - Σ_i log|std_i| - 1/2·Σ_i (v_i/std_i)²``. The density depends on
    ``std²`` only, so a negative standard deviation means its absolute value, as in sampling.

    Args:
        v: Vectors, shape ``(..., n)``.
        std: Standard deviations from ``scale_to_std``: a scalar, or broadcastable against ``v`` (``(..., n)`` or
            ``(..., 1)``).

    Returns:
        Log-density, with the broadcast batch shape of ``v`` and ``std``.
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
    """Covariance matrix from a scalar, diagonal or full ``sigma``.

    Args:
        sigma: A scalar gives ``sigma²·I``; a vector of length ``n`` gives ``diag(sigma²)``; an ``(n, n)`` matrix,
            which must be symmetric positive definite, or a stack ``(..., n, n)`` of them, passes through unchanged.
        n: Spatial dimension.
        dtype: Output dtype.

    Returns:
        Covariance matrix of shape ``(n, n)``, or the given stack.

    Raises:
        ValueError: If the shape of ``sigma`` does not match ``n``.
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


def gaussian_log_prob(
    v: Float[Array, "... n"],
    sigma: Float[Array, "..."] | float,
    n: int,
    dtype,
) -> Float[Array, "..."]:
    """Log-density of ``N(0, Σ)``: ``-n/2·log(2π) - 1/2·log|Σ| - 1/2·vᵀΣ⁻¹v``.

    Args:
        v: Tangent vectors, shape ``(..., n)``.
        sigma: Covariance as accepted by ``sigma_to_cov``.
        n: Dimension.
        dtype: Working dtype.

    Returns:
        Log-density, shape ``(...)``.
    """
    cov_DD = sigma_to_cov(sigma, n, dtype)
    mean_D = jnp.zeros(n, dtype=dtype)
    return jnp.asarray(multivariate_normal.logpdf(v, mean_D, cov_DD))


def sample_tangent_noise(
    key: PRNGKeyArray,
    scale: Float[Array, "..."] | float | None,
    cov: Float[Array, "... n n"] | None,
    n: int,
    sample_shape: tuple[int, ...],
    mu_batch_shape: tuple[int, ...],
    dtype,
) -> tuple[Float[Array, "..."], tuple[int, ...]]:
    """Draw the origin-tangent noise of a wrapped normal from whichever of ``scale`` and ``cov`` is given.

    The batch axes of ``scale`` (all but its last) or of ``cov`` (all but its last two) broadcast
    against the batch axes of the means.

    Args:
        key: Random key.
        scale: Standard deviations (see ``scale_to_std``).
        cov: Covariance, shape ``(..., n, n)``.
        n: Spatial dimension.
        sample_shape: Leading sample axes ``S``.
        mu_batch_shape: Batch axes of the means.
        dtype: Output dtype.

    Returns:
        ``(v, batch_shape)``: noise of shape ``(*S, *batch_shape, n)`` and the batch shape the means must be
            broadcast to.
    """
    if scale is not None:
        std = scale_to_std(scale, n, dtype)
        batch_shape = (
            tuple(jnp.broadcast_shapes(tuple(mu_batch_shape), std.shape[:-1])) if std.ndim > 0 else tuple(mu_batch_shape)
        )
        noise_SBD = jax.random.normal(key, (*sample_shape, *batch_shape, n), dtype=dtype)
        return std * noise_SBD, batch_shape
    cov_BDD = check_cov(cov, n, dtype)  # type: ignore[arg-type]  # check_noise_arguments: cov is set here
    batch_shape = tuple(jnp.broadcast_shapes(tuple(mu_batch_shape), cov_BDD.shape[:-2]))
    mean_D = jnp.zeros(n, dtype=dtype)
    noise_SBD = jax.random.multivariate_normal(key, mean_D, cov_BDD, shape=(*sample_shape, *batch_shape), dtype=dtype)
    return noise_SBD, batch_shape


def tangent_noise_log_prob(
    v: Float[Array, "... n"],
    scale: Float[Array, "..."] | float | None,
    cov: Float[Array, "... n n"] | None,
    n: int,
    dtype,
) -> Float[Array, "..."]:
    """Log-density of the origin-tangent noise ``v`` under whichever of ``scale`` and ``cov`` is given.

    ``scale`` uses the O(n) ``diagonal_gaussian_log_prob``, ``cov`` the Cholesky-based
    ``gaussian_log_prob``. Batch axes broadcast against those of ``v``.
    """
    if scale is not None:
        return diagonal_gaussian_log_prob(v, scale_to_std(scale, n, dtype))
    return gaussian_log_prob(v, check_cov(cov, n, dtype), n, dtype)  # type: ignore[arg-type]  # cov is set here
