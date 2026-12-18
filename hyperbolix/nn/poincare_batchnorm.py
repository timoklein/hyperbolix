"""Poincaré batch normalization (van Spengler et al. 2023) and the Poincaré weighted midpoint.

Dimension key:
  B: batch size
  H: height          W: width
  C: channels        N: flattened batch+spatial (B*H*W)
  M: points of a weighted midpoint (N midpoints of M points)
  K: segments (codes) of a one-hot midpoint
"""

from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.manifolds.protocol import Manifold
from hyperbolix.utils.math_utils import safe_sqrt
from hyperbolix.utils.precision import MATMUL_PRECISION

# Largest (rows, M, C) Klein-deviation block `poincare_weighted_midpoint` forms at once, in elements
# (64 MiB in float32). Below it the deviations are one dense tensor; above it they go in row blocks.
_MIDPOINT_DEVIATION_BUDGET = 1 << 24


def poincare_midpoint(
    x: Float[Array, "N C"],
    c: float,
) -> Float[Array, "C"]:
    """Einstein gyromidpoint of Poincaré ball points.

    ``poincare_weighted_midpoint`` with uniform weights::

        mu = (1/2) ⊗_c [ Σ λ(x_n)·x_n / Σ (λ(x_n) - 1) ]

    Parameters
    ----------
    x : Array, shape (N, C)
        Points on the Poincaré ball; the midpoint is computed in their dtype.
    c : float
        Curvature (positive).

    Returns
    -------
    Array, shape (C,)
        Gyromidpoint on the Poincaré ball.
    """
    weights_1N = jnp.ones((1, x.shape[0]), dtype=x.dtype)  # (1, N) uniform
    return poincare_weighted_midpoint(x, weights_1N, c, centroid_form="variance")[0]


def poincare_weighted_midpoint(
    points: Float[Array, "M C"],
    weights: Float[Array, "N M"],
    c: float,
    *,
    centroid_form: Literal["variance", "gemm"] = "variance",
) -> Float[Array, "N C"]:
    """Weighted Poincaré gyromidpoints of M points, one per weight row (GGBall Eq. 41).

    For the weight row ``w_n``::

        mu_n = (1/2) ⊗_c [ Σ_m w_nm · λ(x_m) · x_m  /  Σ_m w_nm · (λ(x_m) - 1) ]

    with ``λ(x) = 2 / (1 - c‖x‖²)`` the conformal factor and ``⊗_c`` Möbius scalar multiplication.
    It is the Poincaré counterpart of ``hyperboloid_midpoint`` and is evaluated in closed form on the
    ball, without the float32 ceiling of a Beltrami-Klein round trip. With ``gamma_m = λ_m - 1``,
    ``k_m = λ_m·x_m/gamma_m`` (Klein), ``A_n = Σ_m w_nm λ_m x_m``, ``D_n = Σ_m w_nm gamma_m`` and
    ``k̄_n = A_n/D_n``::

        mu_n = A_n / (D_n + S_n),   S_n² = D_n² - c‖A_n‖²
                                         = D_n · Σ_m w_nm (1/gamma_m + c·gamma_m·‖k_m - k̄_n‖²).

    For VQ codebook centroids (GGBall, Bu et al. 2026), pass the assigned encoder points as
    ``points`` and the transposed one-hot assignment ``(num_codes, N)`` as ``weights``.

    Parameters
    ----------
    points : Array, shape (M, C)
        Points on the Poincaré ball with curvature ``c``. The weights, ``c`` and the result are cast
        to their dtype.
    weights : Array, shape (N, M)
        Combination weights, one row per midpoint. Negative weights are not supported: for ``c > 0`` a
        row whose weighted sum has no midpoint returns NaN. A row with any positive
        mass gets its midpoint, however small that mass (both forms tested down to ``1e-30`` in
        float32); an all-zero row gives the origin. In float32 the ``"gemm"`` form returns a wrong midpoint or NaN once ``D_n``
        passes about ``1.8e19``, which points near the boundary reach at a smaller total weight.
    c : float
        Curvature (positive).
    centroid_form : {"variance", "gemm"}
        How ``S_n²`` is evaluated, a static choice. ``"variance"`` (the default) evaluates the
        second form, whose terms are non-negative: it is cancellation-free but builds an
        ``(N, M, C)`` intermediate, in row blocks above ``2^24`` elements (under ``vmap`` the memory
        grows with the mapped size). ``"gemm"`` uses contractions only, faster and with little memory,
        but its ``D_n² - c‖A_n‖²`` cancels at large radius (relative error ``~ eps · e^(2a) / 4`` for
        tight groups at scaled radius ``a``); for non-negative weights, rows where it cancels are
        floored at ``D_n · Σ_m w_nm / gamma_m``, which drops the spread term's derivatives.
        ``"variance"`` holds while ``D_n`` is finite. Keep ``"variance"`` for tight clusters far from
        the origin and for second derivatives.

    Returns
    -------
    Array, shape (N, C)
        Weighted gyromidpoints on the Poincaré ball.

    Raises
    ------
    ValueError
        If ``centroid_form`` is not ``"variance"`` or ``"gemm"``.
    """
    if centroid_form not in ("variance", "gemm"):
        raise ValueError(f"centroid_form must be 'variance' or 'gemm', got {centroid_form!r}")
    points_MC = jnp.asarray(points)
    manifold = Poincare(dtype=points_MC.dtype)  # the points' dtype decides
    weights_NM, gamma_M, inv_gamma_M, klein_MC, numerator_NC, denom_safe_N, c_arr, scale_N, zero_total_N = _weighted_moments(
        points_MC, weights, manifold, c
    )
    if centroid_form == "gemm":
        raw_N, floor_N = _gemm_spread_sq_terms(weights_NM, inv_gamma_M, numerator_NC, denom_safe_N, c_arr, scale_N)
        spread_sq_N = _floored_spread_sq(raw_N, floor_N, weights_NM, numerator_NC, denom_safe_N, c_arr)  # (N,), S_n²
        # For c > 0 no midpoint exists where S_n² < 0, D_n < 0, or D_n = 0 with A_n ≠ 0, which only negative
        # weights make. With every weight negative, S_n² = D_n·var_n is a product of two negatives and positive,
        # so D_n is tested as well (the variance form's two roots see it). On the sphere (c < 0) D_n and var_n
        # are both negative for points past radius 1/√|c|, and |S_n²| is right there. Every other row is
        # unchanged bit for bit.
        lost_mass_N = zero_total_N & jnp.any(numerator_NC != 0, axis=-1)  # (N,)
        no_midpoint_N = (spread_sq_N < 0) | (denom_safe_N < 0) | lost_mass_N  # (N,)
        spread_sq_N = jnp.where(c_arr > 0, jnp.where(no_midpoint_N, jnp.nan, spread_sq_N), jnp.abs(spread_sq_N))
        return _midpoint_from_spread(numerator_NC, denom_safe_N, safe_sqrt(spread_sq_N))
    klein_mean_NC = numerator_NC / denom_safe_N[:, None]  # (N, C), Einstein midpoint k̄_n in Klein

    # Σ_m w_nm (1/gamma_m + c·gamma_m·‖k_m - k̄_n‖²), the differences taken directly (no expanded squares).
    num_rows, num_points, dim = weights_NM.shape[0], points_MC.shape[0], points_MC.shape[1]
    rows_per_block = max(1, _MIDPOINT_DEVIATION_BUDGET // max(1, num_points * dim))
    if num_rows <= rows_per_block:
        sq_dev_NM = jnp.sum((klein_MC[None, :, :] - klein_mean_NC[:, None, :]) ** 2, axis=-1)  # (N, M)
        var_N = jnp.sum(weights_NM * (inv_gamma_M[None, :] + c_arr * gamma_M[None, :] * sq_dev_NM), axis=-1)  # (N,)
    else:
        # Many rows (e.g. (num_codes, M) one-hot weights): the (N, M, C) deviations would not fit, so take
        # them in blocks of rows. `checkpoint` keeps the backward from storing every block's deviations.
        def row_variance(mean_and_weights: tuple[Array, Array]) -> Array:
            mean_C, w_M = mean_and_weights
            sq_dev_M = jnp.sum((klein_MC - mean_C[None, :]) ** 2, axis=-1)  # (M,)
            return jnp.sum(w_M * (inv_gamma_M + c_arr * gamma_M * sq_dev_M))  # scalar

        var_N = jax.lax.map(jax.checkpoint(row_variance), (klein_mean_NC, weights_NM), batch_size=rows_per_block)  # (N,)
    return _midpoint_from_moments(numerator_NC, denom_safe_N, scale_N * var_N, c_arr)


def _weighted_moments(
    points_MC: Array, weights_NM: Array, manifold: Poincare, c: float
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Cast the inputs and form ``A_n``, ``D_n`` (empty rows set to 1) and the per-point lift.

    Returns ``(weights_NM, gamma_M, 1/gamma_M, klein_MC, A_NC, D_safe_N, c, scale_N, D_N == 0)``, in the manifold's
    dtype. ``A_n`` and ``D_n`` are multiplied by the row's ``scale_N`` (``_tiny_row_scale``); every other
    weight sum of the row must be multiplied by it too.
    """
    points_MC = manifold._cast(jnp.asarray(points_MC))
    weights_NM = manifold._cast(jnp.asarray(weights_NM))
    c_arr = manifold._cast_c(c)  # scalar in the manifold's dtype
    lambda_M, gamma_M, inv_gamma_M, klein_MC = _klein_lift(points_MC, manifold, c_arr)

    # A_n = Σ_m w_nm λ_m x_m and D_n = Σ_m w_nm gamma_m. Both contractions are pinned HIGHEST: this is the
    # Poincaré counterpart of `hyperboloid_midpoint`, and λ grows without bound near the boundary, so a
    # TF32 ~1e-3 relative error on either sum lands directly on the midpoint (see hyperbolix.utils.precision).
    numerator_NC = jnp.einsum("nm,mc->nc", weights_NM, lambda_M[:, None] * points_MC, precision=MATMUL_PRECISION)  # (N, C)
    denom_N = jnp.einsum("nm,m->n", weights_NM, gamma_M, precision=MATMUL_PRECISION)  # (N,)
    # Rows of tiny weight are brought to D_n in [1/4, 1) by an exact power of 4, applied to the contractions'
    # results (the same bits as scaling the weights, without an (N, M) copy).
    scale_N = _tiny_row_scale(denom_N)  # (N,), 1 except in rows of tiny weight
    numerator_NC = scale_N[:, None] * numerator_NC  # (N, C)
    denom_N = scale_N * denom_N  # (N,)
    # An empty row (D_n = 0) has 1 in place of D_n, on the rescaled weight scale: scale_n.
    denom_safe_N = _empty_rows_to_one(denom_N, one_N=scale_N)  # (N,)
    zero_total_N = denom_N == 0  # (N,), for the gemm form's test of a signed row whose mass cancels
    return weights_NM, gamma_M, inv_gamma_M, klein_MC, numerator_NC, denom_safe_N, c_arr, scale_N, zero_total_N


def _tiny_row_scale(denom_N: Array) -> Array:
    """The exact power of 4 by which a row's weight sums are multiplied: 1, or more where the row's weight is tiny.

    A row whose ``|D_n|`` is positive but below ``tiny**(1/4)`` of the dtype (float32: 3.3e-10) gets the factor
    that brings it into ``[1/4, 1)``; ``D_n`` is at least the row's total weight for non-negative weights.

    The midpoint does not depend on a row's common weight scale, but the arithmetic does: in float32 a row
    of total weight below about 1e-18 underflows ``D_n²`` (the ``"gemm"`` form), and below about 5e-20 the
    backward of ``A_n/(D_n + S_n)`` and ``sqrt(D_n)`` overflows, which turns the gradient of every point NaN.
    A power of 4 scales every weight sum of the row (``A_n``, ``D_n``, ``var_n``, and with them ``sqrt(D_n)``)
    exactly, so the midpoint's value is unchanged; it is a constant to the derivative, which is right because the
    midpoint does not change along the scale. Every other row is multiplied by exactly 1 and keeps its bits.
    ``tiny**(1/4)`` keeps ``D_n²``, ``1/D_n²`` and ``1/sqrt(D_n)`` of an unscaled row a quarter of the exponent
    range from either end. The factor is taken from ``D_n``, not from the weights, so it adds no reduction over the
    ``(N, M)`` weights.
    """
    finfo = jnp.finfo(denom_N.dtype)
    size_N = jax.lax.stop_gradient(jnp.abs(denom_N))  # (N,), the factor is a constant to the derivative
    tiny_N = (size_N > 0) & (size_N < float(finfo.tiny) ** 0.25)  # (N,)
    mantissa_N, exponent_N = jnp.frexp(size_N)  # |D| = m·2^e, m in [1/2, 1)
    # 2^e exactly (the true quotient is representable), or 2^(e+1) for odd e, so the factor is a power of 4;
    # the floor at the smallest normal keeps 1/power finite for a subnormal D_n. Rows outside `tiny_N` (an empty
    # row gives 0/0 here) are replaced by 1 below, and `size_N` carries no derivative.
    power_N = (size_N / mantissa_N) * jnp.where(exponent_N % 2 == 0, 1.0, 2.0).astype(size_N.dtype)  # (N,)
    power_N = jnp.maximum(power_N, jnp.asarray(finfo.tiny, size_N.dtype))  # (N,)
    return jnp.where(tiny_N, 1.0 / power_N, jnp.ones_like(power_N))  # (N,), 4^k, or 1


def _empty_rows_to_one(denom_N: Array, one_N: Array | None = None) -> Array:
    """``D_n`` with the rows ``D_n = 0`` set to 1, so that an empty row maps to the origin instead of 0/0.

    An empty row has ``A_n = 0`` and spread 0, so it gives ``0/(1 + 0)``. Any row with positive mass has
    ``D_n >= Σ_m w_nm > 0`` (``gamma >= 1``), so it is left alone, down to the smallest positive total weight.
    ``one_N`` replaces the 1 for rows whose weight sums were rescaled (``_tiny_row_scale``).
    """
    one_N = jnp.ones_like(denom_N) if one_N is None else one_N
    return jnp.where(denom_N == 0, one_N, denom_N)  # (N,)


def _gemm_spread_sq_terms(
    weights_NM: Array, inv_gamma_M: Array, numerator_NC: Array, denom_N: Array, c_arr: Array, scale_N: Array
) -> tuple[Array, Array]:
    """``(D_n² - c‖A_n‖², D_n·Σ_m w_nm/gamma_m)``: ``S_n²`` from the contractions, and its floor.

    The floor is the variance identity's first term alone. For non-negative weights every dropped
    term is non-negative, so it is a lower bound on ``S_n²``, and it is exact when a row's weight
    sits on coincident points (one point, in particular).
    """
    raw_N = denom_N * denom_N - c_arr * jnp.sum(numerator_NC * numerator_NC, axis=-1)  # (N,), cancels far out
    inv_sum_N = scale_N * jnp.einsum("nm,m->n", weights_NM, inv_gamma_M, precision=MATMUL_PRECISION)  # (N,)
    return raw_N, denom_N * inv_sum_N


def _floored_spread_sq(
    raw_N: Array, floor_N: Array, weights_NM: Array, numerator_NC: Array, denom_N: Array, c_arr: Array
) -> Array:
    """``max(D_n² - c‖A_n‖², D_n·Σ_m w_nm/gamma_m)`` in rows whose GEMM value cancels, else the GEMM value.

    The floor bounds ``S_n²`` from below only for ``c > 0`` and a row without negative weights. At ``c = 0``
    the two agree for every cloud (each dropped term carries a factor ``c``) and only the GEMM value has
    the right derivative in ``c``; for ``c < 0`` (a ``Stereographic`` sphere) the dropped terms are not
    signed. A row takes the floor only where the GEMM value cancels at least half of ``D_n²``
    (``c‖A_n‖² ≥ D_n²/2``, a fixed ratio that implies ``c > 0``): elsewhere it is accurate to a few
    rounding errors, but a spread term below that rounding (a small ``c``, or a small cloud near the
    origin) would let rounding pick the floor, whose derivative in ``c`` misses the spread term's, an
    O(1) share of the total there. A tie keeps the GEMM value and its derivative (``where``, not
    ``maximum``, whose derivative splits a tie between the two).
    """
    # (N,) selectors only: no derivative flows through them.
    cancels_N = 2.0 * c_arr * jnp.sum(numerator_NC * numerator_NC, axis=-1) >= denom_N * denom_N  # c‖A‖² ≥ D²/2
    floor_valid_N = cancels_N & (jnp.min(weights_NM, axis=-1) >= 0)  # the row's smallest weight
    return jnp.where(floor_valid_N & (raw_N < floor_N), floor_N, raw_N)  # (N,)


def _klein_lift(points_MC: Array, manifold: Poincare, c_arr: Array) -> tuple[Array, Array, Array, Array]:
    """``(λ_m, gamma_m, 1/gamma_m, k_m)`` of ball points, with ``gamma = λ - 1`` and ``k = λ·x/gamma`` (Klein)."""
    # λ per point (conformal_factor is batched and returns (M, 1)), then gamma = λ - 1 = (1 + c‖x‖²)·λ/2
    # and 1/gamma = 2/((1 + c‖x‖²)·λ), both without a subtraction.
    lambda_M = manifold.conformal_factor(points_MC, c_arr)[:, 0]  # (M,)
    one_plus_M = 1.0 + c_arr * jnp.sum(points_MC**2, axis=-1)  # (M,)
    gamma_M = 0.5 * one_plus_M * lambda_M  # (M,), >= 1
    inv_gamma_M = 2.0 / (one_plus_M * lambda_M)  # (M,), in (0, 1]
    klein_MC = (2.0 / one_plus_M)[:, None] * points_MC  # (M, C), k_m = λ_m·x_m/gamma_m
    return lambda_M, gamma_M, inv_gamma_M, klein_MC


def _midpoint_from_moments(numerator_NC: Array, denom_N: Array, var_N: Array, c_arr: Array) -> Array:
    """``mu_n = A_n/(D_n + S_n)`` with ``S_n = sqrt(D_n·var_n)``."""
    # S_n² = D_n·var_n. For c > 0 a negative D_n or var_n (only negative weights make one) has no midpoint:
    # safe_sqrt returns NaN there, and keeps the zero derivative of an all-zero row. On the sphere (c < 0) both
    # are negative for points past radius 1/√|c|, and the roots of their absolute values are right.
    positive_c = c_arr > 0
    denom_root_N = safe_sqrt(jnp.where(positive_c, denom_N, jnp.abs(denom_N)))  # (N,)
    spread_N = denom_root_N * safe_sqrt(jnp.where(positive_c, var_N, jnp.abs(var_N)))  # (N,), S_n
    return _midpoint_from_spread(numerator_NC, denom_N, spread_N)


def _midpoint_from_spread(numerator_NC: Array, denom_N: Array, spread_N: Array) -> Array:
    """``mu_n = A_n/(D_n + S_n)``.

    Not projected: for non-negative weights the Einstein midpoint is a convex combination of the Klein points, so
    its norm is at most the largest input norm. It passes ``proj``'s cap only by the rounding of a cluster at the
    cap (a few ulp), still well inside the ball.
    """
    return numerator_NC / (denom_N + spread_N)[:, None]  # (N, C)


def _poincare_segment_midpoint(
    points_MC: Float[Array, "M C"],
    segment_ids_M: Array,
    num_segments: int,
    manifold: Poincare,
    c: float,
) -> Float[Array, "K C"]:
    """``poincare_weighted_midpoint`` with one-hot weights ``w_km = [segment_ids_m == k]``.

    The same midpoint per segment, from segment sums instead of the dense ``(K, M)`` weights, so the direct Klein
    deviations take ``O(M·C)`` memory instead of ``(K, M, C)``. Used by the VQ codebook EMA update. An empty
    segment maps to the origin.
    """
    points_MC = manifold._cast(jnp.asarray(points_MC))
    c_arr = manifold._cast_c(c)  # scalar in the manifold's dtype
    lambda_M, gamma_M, inv_gamma_M, klein_MC = _klein_lift(points_MC, manifold, c_arr)

    numerator_KC = jax.ops.segment_sum(lambda_M[:, None] * points_MC, segment_ids_M, num_segments)  # (K, C)
    denom_K = jax.ops.segment_sum(gamma_M, segment_ids_M, num_segments)  # (K,)
    denom_safe_K = _empty_rows_to_one(denom_K)  # (K,), an empty segment -> origin
    klein_mean_KC = numerator_KC / denom_safe_K[:, None]  # (K, C)

    # Each point's deviation from its own segment's Klein mean, taken directly.
    sq_dev_M = jnp.sum((klein_MC - klein_mean_KC[segment_ids_M]) ** 2, axis=-1)  # (M,)
    var_K = jax.ops.segment_sum(inv_gamma_M + c_arr * gamma_M * sq_dev_M, segment_ids_M, num_segments)  # (K,)
    return _midpoint_from_moments(numerator_KC, denom_safe_K, var_K, c_arr)


def _poincare_pair_midpoint(
    x_KC: Float[Array, "K C"],
    y_KC: Float[Array, "K C"],
    weight_x: float | Array,
    manifold: Poincare,
    c: float,
) -> Float[Array, "K C"]:
    """Row-wise two-point ``poincare_weighted_midpoint`` of ``{x_k, y_k}`` with weights ``(weight_x, 1 - weight_x)``.

    The same moments, sums of two terms taken elementwise over all K rows at once instead of K two-point
    contractions under ``vmap``. Used by the VQ codebook EMA blend.
    """
    x_KC = manifold._cast(jnp.asarray(x_KC))
    y_KC = manifold._cast(jnp.asarray(y_KC))
    c_arr = manifold._cast_c(c)  # scalar in the manifold's dtype
    w_x = manifold._cast(jnp.asarray(weight_x))  # scalar in the manifold's dtype
    w_y = 1.0 - w_x  # scalar
    lambda_x_K, gamma_x_K, inv_gamma_x_K, klein_x_KC = _klein_lift(x_KC, manifold, c_arr)
    lambda_y_K, gamma_y_K, inv_gamma_y_K, klein_y_KC = _klein_lift(y_KC, manifold, c_arr)

    numerator_KC = w_x * lambda_x_K[:, None] * x_KC + w_y * lambda_y_K[:, None] * y_KC  # (K, C)
    denom_K = w_x * gamma_x_K + w_y * gamma_y_K  # (K,), >= 1 for weight_x in [0, 1]: no empty row
    klein_mean_KC = numerator_KC / denom_K[:, None]  # (K, C)

    sq_dev_x_K = jnp.sum((klein_x_KC - klein_mean_KC) ** 2, axis=-1)  # (K,)
    sq_dev_y_K = jnp.sum((klein_y_KC - klein_mean_KC) ** 2, axis=-1)  # (K,)
    var_K = w_x * (inv_gamma_x_K + c_arr * gamma_x_K * sq_dev_x_K) + w_y * (inv_gamma_y_K + c_arr * gamma_y_K * sq_dev_y_K)
    return _midpoint_from_moments(numerator_KC, denom_K, var_K, c_arr)


def frechet_variance(
    x_NC: Float[Array, "N C"],
    mean_C: Float[Array, "C"],
    manifold: Manifold,
    c: float,
) -> Float[Array, ""]:
    """Fréchet variance: the mean squared geodesic distance to ``mean_C``.

    Computes ``mean_i sqdist(x_i, mean_C)`` and uses only ``manifold.sqdist``, so any ``Manifold`` works.
    Where a point equals the mean, the Hessian in that point is ``2·g/N``, with ``g`` the metric there. The
    mean of ``dist(x_i, mean_C) ** 2`` has the same value and gradient but a zero Hessian there.

    Parameters
    ----------
    x_NC : Array, shape (N, C)
        Points on the manifold.
    mean_C : Array, shape (C,)
        Mean point on the manifold.
    manifold : Manifold
        Any manifold satisfying the ``Manifold`` protocol.
    c : float
        Curvature (positive).

    Returns
    -------
    Array, scalar
        Mean of the squared geodesic distances.
    """
    sq_dists_N = jax.vmap(manifold.sqdist, in_axes=(0, None, None))(x_NC, mean_C, c)
    return jnp.mean(sq_dists_N)


class PoincareBatchNorm2D(nnx.Module):
    """Poincaré batch normalization of 2D feature maps (Poincaré ResNet).

    Takes and returns tangent vectors at the origin, like the Poincaré convolutions. Each feature
    vector is mapped to the ball, logmapped at the batch midpoint, transported to the learned mean
    ``expmap_0(mean)``, rescaled by ``sqrt(var / (batch_var + norm_eps))``, expmapped there and
    mapped back with ``logmap_0``. The batch midpoint is ``poincare_midpoint`` and the batch variance
    the Fréchet variance; evaluation mode uses their running averages.

    The learned ``var`` is unconstrained, as in the reference: if it turns negative the square root
    gives NaN. If that happens, reparameterize it (e.g. by softplus) or clamp it after each step.

    Parameters
    ----------
    dim : int
        Number of channels (ball dimension per pixel).
    use_running_average : bool
        If True, use the running statistics instead of the batch statistics (default: False).
        Overridable at call time.
    momentum : float
        Momentum of the running statistics (default: 0.9).
    norm_eps : float
        The epsilon of ``sqrt(var / (batch_var + norm_eps))`` (default: 1e-6).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32) and of the running statistics, which
        never go below float32.

    References
    ----------
    van Spengler et al. "Poincaré ResNet." ICCV 2023.
    """

    def __init__(
        self,
        *,
        dim: int,
        use_running_average: bool = False,
        momentum: float = 0.9,
        norm_eps: float = 1e-6,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.dim = dim
        self.use_running_average = use_running_average
        self.momentum = momentum
        self.norm_eps = norm_eps
        self.dtype = dtype

        # Tangent-space parameters; manifold operations cast them to the compute dtype.
        self.mean = nnx.Param(jnp.zeros((dim,), dtype=param_dtype))  # learned mean
        self.var = nnx.Param(jnp.ones((), dtype=param_dtype))  # learned variance (scalar)

        # Running statistics (tangent space), never below float32: a bfloat16 moving average with
        # momentum 0.9 stops moving once the update falls under its resolution.
        stats_dtype = jnp.promote_types(param_dtype, jnp.float32)
        self.running_mean = nnx.BatchStat(jnp.zeros((dim,), dtype=stats_dtype))
        self.running_var = nnx.BatchStat(jnp.ones((), dtype=stats_dtype))

    def __call__(
        self,
        x: Float[Array, "B H W C"],
        c: float,
        *,
        use_running_average: bool | None = None,
        update_running_stats: bool = True,
    ) -> Float[Array, "B H W C"]:
        """Apply Poincaré batch normalization.

        Parameters
        ----------
        x : Array, shape (B, H, W, C)
            Tangent vectors at the origin.
        c : float
            Curvature (positive).
        use_running_average : bool or None
            Overrides the constructor's setting; None uses it.
        update_running_stats : bool
            If False, a training-mode call leaves the running statistics untouched (default: True). Use
            it to freeze them, or inside a JAX transform that does not carry the module as state (e.g.
            closed over in ``nnx.fori_loop``), where the in-place write raises ``TraceContextError``.

        Returns
        -------
        Array, shape (B, H, W, C)
            Normalized tangent vectors.
        """
        if use_running_average is None:
            use_running_average = self.use_running_average

        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        B, H, W, C = x.shape

        x_NC = x.reshape(-1, C)  # (N, C)

        x_manifold_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_NC, c)  # (N, C)

        if use_running_average:
            batch_mean_tangent_C = self.running_mean[...]  # (C,)
            batch_var = self.running_var[...]  # scalar
        else:
            batch_midpoint_C = poincare_midpoint(x_manifold_NC, c)  # (C,)
            batch_var = frechet_variance(x_manifold_NC, batch_midpoint_C, manifold, c)  # scalar

            batch_mean_tangent_C = manifold.logmap_0(batch_midpoint_C, c)  # (C,)

            if update_running_stats:
                # EMA without gradient, cast back from the compute dtype to the storage dtype.
                new_running_mean_C = self.momentum * self.running_mean[...] + (1.0 - self.momentum) * batch_mean_tangent_C
                self.running_mean[...] = jax.lax.stop_gradient(new_running_mean_C).astype(self.running_mean[...].dtype)
                new_running_var = self.momentum * self.running_var[...] + (1.0 - self.momentum) * batch_var
                self.running_var[...] = jax.lax.stop_gradient(new_running_var).astype(self.running_var[...].dtype)

        if use_running_average:
            input_mean_C = manifold.expmap_0(batch_mean_tangent_C, c)  # (C,)
            current_var = batch_var
        else:
            input_mean_C = batch_midpoint_C  # (C,)
            current_var = batch_var

        learned_mean_C = manifold.expmap_0(self.mean[...], c)  # (C,)

        # logmap at the input mean, transport to the learned mean, rescale, expmap there, back to tangent.
        v_NC = jax.vmap(manifold.logmap, in_axes=(0, None, None))(x_manifold_NC, input_mean_C, c)  # (N, C)

        v_NC = jax.vmap(manifold.ptransp, in_axes=(0, None, None, None))(v_NC, input_mean_C, learned_mean_C, c)  # (N, C)

        # In the compute dtype. `safe_sqrt`: at var == 0 the plain sqrt's infinite derivative gives a NaN
        # gradient; a negative var still gives NaN.
        manifold_cast = manifold._cast
        scale = safe_sqrt(manifold_cast(self.var[...]) / (manifold_cast(current_var) + self.norm_eps))  # scalar
        v_NC = v_NC * scale  # (N, C)

        out_NC = jax.vmap(manifold.expmap, in_axes=(0, None, None))(v_NC, learned_mean_C, c)  # (N, C)

        out_NC = jax.vmap(manifold.logmap_0, in_axes=(0, None))(out_NC, c)  # (N, C)

        return out_NC.reshape(B, H, W, C)

    def set_view(self, use_running_average: bool | None = None):
        """Set the eval/train mode for ``nnx.view``, as ``nnx.BatchNorm.set_view``.

        Parameters
        ----------
        use_running_average : bool or None, optional
            If True, use the running statistics. None leaves it unchanged.
        """
        if use_running_average is not None:
            self.use_running_average = use_running_average
