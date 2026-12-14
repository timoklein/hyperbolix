"""Log-det-Jacobian and batching shared by the wrapped normals on the Poincaré ball and the hyperboloid.

Dimension key: S sample axes (``sample_shape``), B batch axes of the mean.
"""

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from hyperbolix.manifolds.protocol import ScalarCurvature

# Taylor gate for log(sinh(x)/x), where the error of the two-term Taylor series (~x^6/2835) meets the
# cancellation error of the direct form (~eps·|log x|): a threshold (K·eps)**(1/6). K = 1e3 minimizes the
# worst relative error of value and derivative and puts the gate at x = 0.222 (float32) and 7.8e-3
# (float64), with a worst relative error of the value of 2.1e-5 in float32 and 3.2e-11 in float64.
_TAYLOR_GATE_EPS_FACTOR = 1.0e3


def _taylor_gate_threshold(dtype: jnp.dtype) -> float:
    """The ``x = sqrt(c)·r`` below which the Taylor branch of ``log(sinh(x)/x)`` is the more accurate.

    Args:
        dtype: Floating dtype of the log-det.

    Returns:
        The threshold, a Python float, so the comparison with a traced array is jit-safe.
    """
    return float(_TAYLOR_GATE_EPS_FACTOR * jnp.finfo(dtype).eps) ** (1.0 / 6.0)


def _log_det_jacobian_from_r(
    r: Float[Array, "..."],
    c: ScalarCurvature,
    n: int,
    r_sq: Float[Array, "..."] | None = None,
) -> Float[Array, "..."]:
    """Log-determinant of the wrapped normal's Jacobian, ``(n-1)·log(sinh(x)/x)`` with ``x = sqrt(c)·r``.

    Above the Taylor gate the ratio is ``x + log(-expm1(-2x)) - log 2 - log x``, which does not
    overflow at large ``x`` and needs no clip. Do not route it through the clipped ``sinh``: past the
    clip the value freezes and the gradient becomes ``-(n-1)/x`` instead of
    ``(n-1)·(coth x - 1/x)``. Below the gate the direct form loses every digit (two ``O(|log x|)``
    terms cancel to ``O(x²/6)``), so ``x²/6 - x⁴/180`` takes over. Its unselected direct branch is fed
    ``c = r = 1`` (a double ``where``), since at ``r = 0`` or ``c = 0`` it would put a NaN into the
    gradient.

    Args:
        r: Riemannian norm of the tangent vector, shape ``(...)``.
        c: Curvature, non-negative.
        n: Spatial dimension.
        r_sq: ``r**2`` formed without a square root (``sum(v**2)``), read by the Taylor branch instead of squaring
            ``r``. A norm has no second derivative at zero, so with ``r`` alone the Hessian of the log-det at ``r =
            0`` is 0 instead of ``(n-1)·c/3``.

    Returns:
        Log-determinant, shape ``(...)``; exactly zero for ``n == 1``, where the map is an isometry.
    """
    if n == 1:
        return jnp.zeros_like(r)

    sqrt_c_r = jnp.sqrt(c) * r

    # Static in dtype, so the comparison against the traced array stays jit-friendly.
    threshold = _taylor_gate_threshold(sqrt_c_r.dtype)
    small = sqrt_c_r < threshold

    # Direct branch, fed c = r = 1 where the Taylor branch wins: at r = 0 it is log(0) - log(0) = NaN and at
    # c = 0 sqrt(c) has an infinite derivative, either of which meets the where's zero cotangent as NaN.
    c_direct = jnp.where(small, jnp.ones_like(sqrt_c_r), c)
    r_direct = jnp.where(small, jnp.ones_like(sqrt_c_r), r)
    x_direct = jnp.sqrt(c_direct) * r_direct
    log_ratio_standard = x_direct + jnp.log(-jnp.expm1(-2.0 * x_direct)) - math.log(2.0) - jnp.log(x_direct)

    # Taylor: a polynomial in x^2 = c·r^2, formed without sqrt(c) so its c-derivative is finite at c = 0.
    if r_sq is None:
        x2 = c * jnp.where(small, r, jnp.zeros_like(r)) ** 2
    else:
        # Zero where the standard branch wins: `sum(v**2)` overflows float32 past ||v|| = 1.8e19, and
        # the polynomial's derivative would turn that inf into a NaN under the unselected `where`.
        x2 = c * jnp.where(small, r_sq, jnp.zeros_like(r_sq))
    log_ratio_taylor = x2 * (1.0 / 6.0 - x2 / 180.0)

    log_ratio = jnp.where(small, log_ratio_taylor, log_ratio_standard)

    return (n - 1) * log_ratio


def _vmap_sample_and_batch(fn, n_sample_dims: int, n_batch_dims: int):
    """Lift a single-point ``fn(x_dim, mu_dim)`` to inputs shaped ``(*S, *B, dim)`` and ``(*B, dim)``.

    The mean's batch axes ``B`` pair elementwise with the trailing axes of ``x``; the leading sample
    axes ``S`` broadcast the mean. The vmaps are built inside out (batch first, then samples), so the
    outermost vmap maps the outermost axis. This is the one batching rule for sampling and density.

    Args:
        fn: Single-point function ``(x_dim, mu_dim) -> out``.
        n_sample_dims: Number of leading sample axes ``S``, over which the mean is broadcast.
        n_batch_dims: Number of batch axes ``B`` of the mean.

    Returns:
        ``(x, mu) -> out`` on the batched shapes.
    """
    for _ in range(n_batch_dims):
        fn = jax.vmap(fn)
    for _ in range(n_sample_dims):
        fn = jax.vmap(fn, in_axes=(0, None))
    return fn


def _batched_transform(
    transform_single,
    v: Float[Array, "..."],
    mu: Float[Array, "..."],
    sample_shape: tuple[int, ...],
    mu_batch_shape: tuple[int, ...],
) -> Float[Array, "..."]:
    """Apply ``transform_single(v, mu)`` with the sample/batch layout of ``_vmap_sample_and_batch``.

    Args:
        transform_single: ``(v_single, mu_single) -> z_single``.
        v: Tangent vectors, shape ``(*S, *B, dim)``.
        mu: Means, shape ``(*B, dim)``.
        sample_shape: Sample axes ``S``.
        mu_batch_shape: Batch axes ``B`` of the mean.

    Returns:
        Transformed points, shape ``(*S, *B, dim)``.
    """
    return _vmap_sample_and_batch(transform_single, len(sample_shape), len(mu_batch_shape))(v, mu)
