"""Shared utilities for wrapped normal distributions on Poincaré ball and hyperboloid.

Contains the common Gaussian log-probability, log-det-Jacobian formula,
and batched vmap transform logic used by both distribution implementations.

Dimension key:
  S: sample dimensions (from sample_shape)
  B: batch dimensions (from mu batch shape)
"""

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from hyperbolix.manifolds.protocol import ScalarCurvature

# Taylor gate for ``log(sinh(x)/x)``: the switch point is set where the two branches' error
# curves cross, which depends on the working precision, so it is derived from the dtype's eps
# rather than fixed.
#
#   Taylor truncation (2 terms kept)  ~ x^6 / 2835      (first dropped series term)
#   direct-branch cancellation        ~ eps * |log x|   (two O(|log x|) terms differencing to
#                                                        an O(x^2/6) result)
#
# Balancing them gives a threshold of the form (K * eps)**(1/6). The constant was fitted by
# sweeping x over [1e-6, 0.6] against a 60-digit Decimal oracle (value *and* d/dr, both dtypes)
# and picking the K that minimises the worst relative error on either side of the gate:
# K = 1e3 lands at x = 0.222 (float32) and x = 7.8e-3 (float64), with worst-case relative error
# 2.1e-5 / 1.5e-5 (value / grad) in float32 and 3.2e-11 / 2.1e-11 in float64. Shrinking K walks
# the gate into the direct branch's cancellation zone; growing it walks into Taylor truncation.
_TAYLOR_GATE_EPS_FACTOR = 1.0e3


def _taylor_gate_threshold(dtype: jnp.dtype) -> float:
    """Return the x = sqrt(c)*r below which the Taylor branch beats the direct formula.

    Args:
        dtype: Floating dtype the log-det is being evaluated in.

    Returns:
        Python float threshold (static — safe to compare against a traced array under jit).
    """
    return float(_TAYLOR_GATE_EPS_FACTOR * jnp.finfo(dtype).eps) ** (1.0 / 6.0)


def _log_det_jacobian_from_r(
    r: Float[Array, "..."],
    c: ScalarCurvature,
    n: int,
    r_sq: Float[Array, "..."] | None = None,
) -> Float[Array, "..."]:
    """Compute log determinant of projection Jacobian given Riemannian norm r.

    Formula: log det = (n-1) * log(sinh(sqrt(c)*r) / (sqrt(c)*r))

    Above the Taylor gate the ratio is formed as ``x + log(-expm1(-2x)) - log 2 - log x``
    (x = sqrt(c)*r), which neither overflows for large x nor needs a clip. The earlier
    ``log(sinh(x)) - log(x)`` went through the clipped ``math_utils.sinh``: past its clip
    (x = 87.8 in float32, 702.7 in float64) the value froze and the gradient became
    ``-(n-1)/x`` instead of ``(n-1)·(coth x - 1/x)``.

    For small x the direct form differences two O(|log x|) terms down to an O(x^2/6) result and
    loses every significant digit, so a two-term Taylor expansion takes over below a
    dtype-dependent threshold:
        log(sinh(x)/x) = x^2/6 - x^4/180 + O(x^6)

    Args:
        r: Riemannian norm of tangent vector, shape (...)
        c: Curvature (non-negative scalar)
        n: Spatial/manifold dimension
        r_sq: Optional ``r**2`` formed without a square root (``sum(v**2)``), shape (...). The Taylor
            branch then reads it instead of squaring ``r``. A norm has no second derivative at zero
            and ``safe_norm`` returns zero for it, so with ``r`` alone the Hessian of the log-det at
            ``r = 0`` came out as 0 instead of ``(n-1)·c/3``.

    Returns:
        Log determinant of Jacobian, shape (...). Exactly zero for ``n == 1``, where the projection
        is an isometry (``(n-1)·log_ratio`` was ``0·inf = NaN`` at ``r = inf``).
    """
    if n == 1:
        return jnp.zeros_like(r)

    sqrt_c_r = jnp.sqrt(c) * r

    # Static in dtype, so the comparison against the traced array stays jit-friendly.
    threshold = _taylor_gate_threshold(sqrt_c_r.dtype)
    small = sqrt_c_r < threshold

    # Direct branch, fed dummy inputs c = r = 1 wherever the Taylor branch wins (double-where):
    # reverse-mode AD multiplies the *unselected* side of a jnp.where by a zero cotangent, and at
    # r = 0 that side is log(0) - log(0) = NaN, at c = 0 the derivative of sqrt(c) is infinite;
    # either way 0·NaN or 0·inf = NaN. Where the direct branch is selected, c > 0 and r > 0.
    c_direct = jnp.where(small, jnp.ones_like(sqrt_c_r), c)
    r_direct = jnp.where(small, jnp.ones_like(sqrt_c_r), r)
    x_direct = jnp.sqrt(c_direct) * r_direct
    log_ratio_standard = x_direct + jnp.log(-jnp.expm1(-2.0 * x_direct)) - math.log(2.0) - jnp.log(x_direct)

    # Taylor: log(sinh(x)/x) = x^2/6 - x^4/180 + O(x^6). A plain polynomial in x^2 = c·r^2 (formed
    # without sqrt(c), so its c-derivative is finite at c = 0), NaN-free for every finite r, and its
    # r-gradient is exactly 0 at r = 0.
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
    """Lift a single-point ``fn(x_dim, mu_dim)`` to inputs shaped ``(*S, *B, dim)`` / ``(*B, dim)``.

    The mean's own batch axes ``B`` pair elementwise with the trailing axes of ``x``; the
    leading sample axes ``S`` broadcast the mean. Building the vmaps inside-out (batch first,
    then samples) is what makes the outermost vmap correspond to the outermost axis.

    This is the single batching rule for both directions: :func:`_batched_transform` (the
    sampling side) is a thin shape-tuple wrapper around it.

    Args:
        fn: Single-point function ``(x_dim, mu_dim) -> out``.
        n_sample_dims: Number of leading sample axes S (mean broadcast over these).
        n_batch_dims: Number of mean batch axes B (paired).

    Returns:
        A callable ``(x, mu) -> out`` accepting the batched shapes.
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
    """Apply ``transform_single(v, mu)`` with the shared sample/batch vmap layout.

    Convenience wrapper over :func:`_vmap_sample_and_batch` for callers that hold the shape
    tuples rather than the axis counts. Both empty-tuple cases fall out of the general form:
    with zero vmaps the lifted function *is* ``transform_single``.

    Args:
        transform_single: Function (v_single, mu_single) -> z_single
        v: Tangent vectors, shape (*S, *B, dim)
        mu: Mean points, shape (*B, dim)
        sample_shape: Sample dimensions S
        mu_batch_shape: Batch dimensions B from mu

    Returns:
        Transformed points, shape (*S, *B, dim)
    """
    return _vmap_sample_and_batch(transform_single, len(sample_shape), len(mu_batch_shape))(v, mu)
