"""Poincaré ball manifold: the class ``Poincare`` and the single-point functions behind it.

The ball is ``‖x‖² < 1/c`` with ``c > 0``, of sectional curvature ``-c``. Every operation takes
single points of shape ``(dim,)``; batch with ``jax.vmap``. Keep ``c`` a traced argument, not a
static one, so that it can be learned.

Examples
--------
>>> import jax
>>> import jax.numpy as jnp
>>> from hyperbolix.manifolds.poincare import Poincare
>>> manifold = Poincare(dtype=jnp.float32)
>>> x = jnp.array([0.1, 0.2])
>>> y = jnp.array([0.3, 0.4])
>>> distance = manifold.dist(x, y, 1.0)
>>> x_batch = jnp.array([[0.1, 0.2], [0.15, 0.25]])  # (batch, dim)
>>> y_batch = jnp.array([[0.3, 0.4], [0.35, 0.45]])
>>> distances = jax.vmap(manifold.dist, in_axes=(0, 0, None))(x_batch, y_batch, 1.0)
>>> distance = jax.jit(manifold.dist)(x, y, 1.0)

``dist``, ``logmap`` and ``ptransp`` are cancellation-free up to the ball chart's ceiling, a scaled radius
``√c·d(0, x)`` of 12.65 in float32 and 27.73 in float64 at every ``c``; what remains is the
rounding of ``1 - c‖x‖²``, ``eps/(1 - c‖x‖²)`` relative. Past the ceiling a point cannot be told
from the boundary: use float64 or the hyperboloid
(``docs/user-guide/numerical-stability/limits-by-manifold.md#poincare-ball``).

References
----------
Ganea, Bécigneul and Hofmann. "Hyperbolic neural networks." NeurIPS 2018.
Shimizu, Mukuta and Harada. "Hyperbolic neural networks++." ICLR 2021, arXiv:2006.08210.
"""

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import (
    MIN_NORM,
    _arsinhc,
    _arsinhc_series,
    _artanhc,
    _artanhc_series,
    _cosh_sqrt,
    _origin_far_c,
    _origin_series_mask,
    _safe_sq_norm_and_norm,
    _scalar_mul_ratio,
    _sinhc,
    _tanhc,
    _tanhc_series,
    asinh,
    atanh,
    cosh,
    floor_at,
    safe_norm,
    safe_sqrt,
    sinh,
    tanh,
)
from ..utils.precision import MATMUL_PRECISION
from ._base import ManifoldBase, _point_dim, default_atol
from ._gyrovector_core import (
    _addition,
    _conformal_factor,
    _conformal_factor_batch,
    _expmap_polar,
    _gyration,
    _max_norm,
    _proj,
    _proj_batch,
)
from ._mlr_common import _check_mlr_score_form, _mlr_busemann_w_chord, _mlr_combined_arg, _offset_sign
from .protocol import ScalarCurvature


def _scalar_mul(r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Scalar multiplication r ⊗ x on Poincaré ball.

    Args:
        r: Scalar factor
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Scaled point r ⊗ x, shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    # r ⊗ x = tanh(r·artanh(z))/z · x with z = √c‖x‖. Below the series seam (z² < 1/16) the factor
    # is a smooth function of r and the polynomial z² = c‖x‖² (`_scalar_mul_ratio`), so every
    # derivative in x, r and c is finite and right at x = 0 and r = 0; do not restore a floored
    # norm. The root's arguments, ‖x‖² and c, are set to 1 where the series is selected, so the
    # unselected closed form never differentiates `sqrt` at 0. A plain sum of squares suffices: for
    # a ball point, or a difference of two, it is at most 4/c. `keepdims` makes the factor per row
    # for the (B, dim) inputs some callers pass.
    x_sq = jnp.sum(x**2, axis=-1, keepdims=True)
    z_sq = c * x_sq
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq), jnp.ones_like(x_sq), x_sq))

    # The math_utils `tanh` stays below 1 (its argument is clipped) and `atanh` clamps its own argument, so a round
    # trip stays off the pole.
    def closed_form(r_, z_):
        return tanh(r_ * atanh(z_)) / z_

    ratio = _scalar_mul_ratio(r, z_sq, z, ratio=_tanhc, inverse_series=_artanhc_series, closed_form=closed_form)
    res = ratio * x
    res = _proj(res, c)
    return res


def _embed_spatial_0(v_spatial: Float[Array, "... n"]) -> Float[Array, "... n"]:
    """Identity: the ball has no time coordinate to prepend.

    Exists so that the gyro-normalization layers lift a bias the same way on every manifold.
    """
    return v_spatial


# Distance implementations
def _pair_invariants(
    x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """``(‖x - y‖², B_x·B_y)``, ``B_x = 1 - c‖x‖²``, shared by ``_dist_mobius_direct`` and ``_sqdist``.

    ``B_x`` and ``B_y`` are taken directly, not as ``2/λ``, which would round twice. They are not floored: a
    projected point keeps ``B ≥ eps**0.75`` up to its rounding, and a point that was never projected is read at
    its own radius, with an infinite distance on the boundary and NaN for a pair with one point outside the ball.
    """
    diff_sq = jnp.sum((y - x) ** 2)
    one_minus_cx = 1.0 - c * jnp.dot(x, x, precision=MATMUL_PRECISION)
    one_minus_cy = 1.0 - c * jnp.dot(y, y, precision=MATMUL_PRECISION)
    return diff_sq, one_minus_cx * one_minus_cy


def _dist_mobius_direct(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance in the ``arcsinh`` form ``2·arcsinh(√t)/√c``.

    The Möbius form is ``2·atanh(u)/√c`` with ``u = √c‖x - y‖/√D₋`` and
    ``D₋ = 1 - 2c⟨x,y⟩ + c²‖x‖²‖y‖²``. Writing ``B_x = 1 - c‖x‖²`` (``= 2/λ_x``), the identity
    ``D₋ = B_x·B_y + c‖x - y‖²`` gives ``1 - u² = B_x·B_y/D₋``, and ``atanh(u) = arcsinh(u/√(1 - u²))``
    turns the distance into::

        √t = √c‖x - y‖ / √(B_x·B_y),   d(x, y) = 2·arcsinh(√t)/√c

    This is also the metric-tensor distance ``acosh(1 + 2t)/√c``, by ``acosh(1 + 2t) = 2·arcsinh(√t)``.
    Do not restore either literal spelling: the ``atanh`` one saturates for far pairs at the float32
    domain clip (two points at scaled radius 7.2 on opposite sides give 14.333 for 14.4, with a zero
    gradient), and the ``acosh`` one pins every pair with ``t < 5·eps`` to a constant with a zero
    gradient. ``arcsinh`` has no domain to clip; what is left is the rounding of ``B_x`` and ``B_y``.

    Below the series seam (``t < 1/16``) the value is ``2·s·arsinhc(t)``, ``s = ‖x - y‖/√(B_x·B_y)``,
    with the Maclaurin series of ``arsinhc``: ``c`` enters only through ``t`` and the gaps. The closed
    form's derivative in ``c`` is a difference of two terms near 1, with relative error about
    ``eps/t``; do not use it below the seam. At ``c = 0`` the series gives the flat ``2‖x - y‖``. A
    double ``where`` gives the closed form ``c = 1`` where the series is selected, so ``√c`` is never
    differentiated at 0.
    """
    # `safe_sqrt`, not `safe_norm`: a difference of two ball points has a sum of squares <= 4/c, so
    # max-scaling is not needed. A numerator, so no floor: `dist(x, x)` is an exact 0 with a zero gradient.
    diff_sq, gap_prod = _pair_invariants(x, y, c)
    num = safe_sqrt(diff_sq)
    t = c * (diff_sq / gap_prod)
    series = _origin_series_mask(t)  # False on NaN: a NaN pair takes the closed form and stays NaN
    near = 2.0 * (num / jnp.sqrt(gap_prod)) * _arsinhc_series(jnp.where(series, t, jnp.zeros_like(t)))
    sqrt_c = jnp.sqrt(_origin_far_c(t, c))
    sqrt_t = sqrt_c * num / jnp.sqrt(gap_prod)
    return jnp.where(series, near, 2.0 * asinh(sqrt_t) / sqrt_c)


def _dist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance ``d(x, y)`` (``_dist_mobius_direct``).

    Args:
        x: Poincaré ball point, shape (dim,)
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    return _dist_mobius_direct(x, y, c)


def _sqdist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared geodesic distance ``d(x, y)² = 4·s²·arsinhc(c·s²)²``, with ``s² = ‖x - y‖²/(B_x·B_y)``.

    ``_dist_mobius_direct`` is ``d = 2·arcsinh(√t)/√c`` with ``t = c·s²``, and ``arcsinh(√t)² = t·arsinhc(t)²``.
    Below the series seam (``t < 1/16``) the value is the rational ``s²`` times the Maclaurin series of
    ``arcsinh(√t)/√t``, squared: no root, so it is exactly 0 at ``x == y`` and its Hessian there is ``2·λ_x²·I``,
    twice the metric. Above the seam it is ``_dist_mobius_direct``'s expression squared, built from the same
    ``_pair_invariants``, so far pairs keep ``dist``'s accuracy; do not form ``1 - c⟨x, y⟩``.
    A double ``where`` gives the unselected closed form ``‖x - y‖² = 1`` and ``c = 1``, so ``sqrt`` is never
    differentiated at 0, at a coincident pair or at ``c = 0``, where the value is the flat ``4‖x - y‖²``.

    Args:
        x: Poincaré ball point, shape (dim,)
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    diff_sq, gap_prod = _pair_invariants(x, y, c)
    s_sq = diff_sq / gap_prod
    t = c * s_sq
    series = _origin_series_mask(t)  # False on NaN: a NaN pair takes the closed form and stays NaN
    zero = jnp.zeros_like(t)
    ratio = _arsinhc_series(jnp.where(series, t, zero))  # its argument is below the seam
    near = 4.0 * ((s_sq * ratio) * ratio)
    sqrt_c = jnp.sqrt(_origin_far_c(t, c))
    num = jnp.sqrt(jnp.where(series, jnp.ones_like(diff_sq), diff_sq))
    far_dist = 2.0 * asinh(sqrt_c * num / jnp.sqrt(gap_prod)) / sqrt_c
    return jnp.where(series, near, far_dist * far_dist)


def _dist_0_mobius(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Möbius distance from origin, ``2·atanh(√c‖x‖)/√c``.

    Below the series seam (``z² = c‖x‖² < 1/16``) it is ``2‖x‖·artanhc(z²)`` with the Maclaurin series,
    whose derivative in ``c`` does not cancel as the closed form's does (see ``_dist_mobius_direct``),
    and the flat ``2‖x‖`` at ``c = 0``.
    """
    # `safe_sqrt`, not `safe_norm`: a ball point cannot overflow the sum of squares. No floor on
    # the value: a floor collapses every smaller radius onto one value.
    x_sq = jnp.sum(x**2)
    x_norm = safe_sqrt(x_sq)
    z_sq = c * x_sq
    series = _origin_series_mask(z_sq)
    # No safe argument for the series: z² ≤ 1 inside the ball, where the polynomial and its derivative are finite.
    near = 2.0 * x_norm * _artanhc_series(z_sq)
    sqrt_c = jnp.sqrt(_origin_far_c(z_sq, c))
    dist_c = atanh(sqrt_c * x_norm)
    return jnp.where(series, near, 2 * dist_c / sqrt_c)


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance from the origin ``d(0, x)`` (``_dist_0_mobius``).

    Args:
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    return _dist_0_mobius(x, c)


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map ``exp_x(v)``.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    # `x ⊕ tanh(θ/2)·v̂/√c` without forming the ball point of the step (`_expmap_polar`). Do not build
    # that point and add it with `_addition`: its gap 1 - tanh(θ/2) is not representable for long
    # steps, which then saturate.
    return _expmap_polar(v, x, c, positive_c=True)


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map from the origin, ``exp_0(v) = tanh(√c‖v‖)·v/(√c‖v‖)``, capped at ``proj``'s radius.

    Args:
        v: Tangent vector at origin, shape (dim,)
        c: Curvature (positive)
    """
    # exp_0(v) = _tanhc(c‖v‖²)·v, a smooth function of the polynomial z² = c‖v‖² below the series
    # seam, so every derivative in v and c is finite and right at v = 0; do not restore a floored
    # norm. Above the seam the root comes from the max-scaled `safe_norm`, not from z²: `v` is an
    # unbounded tangent vector, and sum(v**2) overflows float32 above coordinate 1.8e19 (a huge `v`
    # must land on the cap, not at the origin).
    v_sq, v_norm = _safe_sq_norm_and_norm(v)
    z_sq = c * v_sq[..., None]
    # c is set to 1 where the series is selected: √c's derivative at c = 0 would otherwise reach the
    # c-gradient as 0·inf = NaN through the unselected closed form.
    c_far = _origin_far_c(z_sq, c)
    sqrt_c = jnp.sqrt(c_far)
    z = sqrt_c * v_norm[..., None]
    # The boundary cap on the scalar, min(tanh(z), √c·max_norm)/z, gives ‖res‖ <= max_norm, which is
    # `_proj`'s postcondition, without a second reduction over the output. `tanh`'s largest output
    # lies above √c·max_norm = 1 - eps**0.75 in every dtype, so the cap is what binds.
    res = _tanhc(z_sq, z, cap=sqrt_c * _max_norm(z, c_far)) * v
    return res


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Retraction ``proj(x + v)``, a first-order approximation of ``exp_x(v)`` (Bécigneul & Ganea 2019).

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    res = x + v
    res = _proj(res, c)
    return res


def _logmap_parts(
    y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
) -> tuple[Float[Array, "dim"], Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """Shared arithmetic of ``_logmap`` and ``_logmap_and_sqdist``.

    Returns ``(log_x(y), ‖y - x‖², 1 - c‖x‖², 1 - c‖y‖², arsinhc(u²))`` so callers that need
    both ``log_x(y)`` and ``d(x, y)²`` evaluate the chord, boundary gaps and ``_arsinhc`` once,
    while ``_logmap`` alone computes no extra scalar ops.
    """
    c = jnp.asarray(c, dtype=x.dtype)  # the points' dtype decides, also for a Python or float64 c
    diff_D = y - x
    diff_sq = jnp.sum(diff_D * diff_D)
    x_sq = jnp.dot(x, x, precision=MATMUL_PRECISION)
    y_sq = jnp.dot(y, y, precision=MATMUL_PRECISION)
    gap_x = 1.0 - c * x_sq
    gap_y = 1.0 - c * y_sq
    gap_prod = gap_x * gap_y
    c_diff_sq = c * diff_sq
    denom = gap_prod + c_diff_sq  # D₋, both terms non-negative
    arsinhc = _arsinhc(c_diff_sq / gap_prod)
    scale = arsinhc * jnp.sqrt(gap_x / (gap_y * denom))
    return scale * (gap_x * diff_D - c_diff_sq * x), diff_sq, gap_x, gap_y, arsinhc


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map ``log_x(y)``.

    With ``B = 1 - c‖·‖²``, ``u² = c‖y - x‖²/(B_x·B_y)`` and ``D₋ = B_x·B_y + c‖y - x‖²``::

        log_x(y) = arsinhc(u²)·√(B_x/(B_y·D₋))·(B_x·(y - x) - c‖y - x‖²·x)

    The bracket and ``D₋`` are the numerator and denominator of ``(-x) ⊕ y`` regrouped in
    ``y - x``, and ``asinh(u)`` is ``dist``'s argument, so far pairs do not cancel.
    ``arsinhc(u²) = asinh(u)/u`` is a smooth function of ``u²``, so every derivative is finite and
    right at ``y = x``; do not normalize ``(-x) ⊕ y`` by a floored norm instead. ``B_x`` and ``B_y``
    are not floored, as in ``_pair_invariants``.

    Args:
        y: Poincaré ball point, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    return _logmap_parts(y, x, c)[0]


def _logmap_and_sqdist(
    y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
) -> tuple[Float[Array, "dim"], Float[Array, ""]]:
    """``(log_x(y), d(x, y)²)`` sharing the chord, boundary gaps and ``_arsinhc`` evaluation.

    With ``B = 1 - c‖·‖²`` and ``u² = c‖y - x‖²/(B_x·B_y)``,
    ``d(x, y)² = 4·‖y - x‖²·(arsinhc(u²)/B_x)·(arsinhc(u²)/B_y)``. Splitting the divisor keeps both
    factors O(1) near the boundary so ``d²`` neither overflows nor underflows, while remaining
    smooth in ``(y, x, c)`` with Hessian ``2·λ_x²·I`` at ``y = x`` and flat limit ``4‖y - x‖²`` at
    ``c = 0``. Used by ``PoincareBatchNorm2D`` on projected interior points so training mode does
    not repeat the chord and ``arsinhc`` work in a separate ``frechet_variance`` pass. Do not
    replace ``_sqdist`` with this helper: on the boundary ``c‖·‖² = 1`` it returns NaN (as
    ``_logmap`` does) rather than ``inf``.
    """
    v_D, diff_sq, gap_x, gap_y, arsinhc = _logmap_parts(y, x, c)
    sq_dist = 4.0 * diff_sq * ((arsinhc / gap_x) * (arsinhc / gap_y))
    return v_D, sq_dist


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map from the origin, ``log_0(y) = artanh(√c‖y‖)·y/(√c‖y‖)``.

    Args:
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    # _artanhc(c‖y‖²)·y, smooth in the polynomial c‖y‖², so every derivative in y and c is right at
    # y = 0 (see _expmap_0); the `sqrt` arguments are set to 1 where the series is selected. A plain
    # sum of squares: a ball point cannot overflow it. `keepdims` as in _scalar_mul.
    y_sq = jnp.sum(y**2, axis=-1, keepdims=True)
    z_sq = c * y_sq
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq), jnp.ones_like(y_sq), y_sq))
    res = _artanhc(z_sq, z) * y
    return res


def _ptransp(
    v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Parallel transport of ``v`` from ``x`` to ``y``, ``gyr[y, -x]v·λ_x/λ_y``.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    lambda_x = _conformal_factor(x, c)
    lambda_y = _conformal_factor(y, c)
    return _gyration(y, -x, v, c, positive_c=True) * (lambda_x / lambda_y)


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Parallel transport of ``v`` from the origin to ``y``, ``(2/λ_y)·v``.

    Args:
        v: Tangent vector at origin, shape (dim,)
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    lambda_y = _conformal_factor(y, c)
    conformal_frac = 2 / lambda_y
    return conformal_frac * v


def _tangent_inner(
    u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, ""]:
    """Riemannian inner product ``<u, v>_x = λ_x²·⟨u, v⟩``.

    Args:
        u: Tangent vector at x, shape (dim,)
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    lambda_x = _conformal_factor(x, c)
    return lambda_x**2 * jnp.dot(u, v, precision=MATMUL_PRECISION)


def _tangent_norm(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Riemannian norm ``‖v‖_x = λ_x·‖v‖``.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    lambda_x = _conformal_factor(x, c)
    # `safe_norm`: an exact 0 with a zero VJP at v = 0, where jnp.linalg.norm's VJP is NaN. Not a
    # divisor, so no floor.
    return lambda_x * safe_norm(v)


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Riemannian gradient ``grad/λ_x²`` from the Euclidean gradient.

    Args:
        grad: Euclidean gradient, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)
    """
    lambda_x = _conformal_factor(x, c)
    return grad / (lambda_x**2)


def _tangent_proj(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity: the tangent space of the ball is all of ``R^d``.

    Args:
        v: Vector to project, shape (dim,)
        x: Poincaré ball point (ignored), shape (dim,)
        c: Curvature (ignored)
    """
    return v


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Whether ``c‖x‖² < 1 + atol``.

    The dimensionless form makes one tolerance mean the same at every curvature. The slack lets a
    point at ``proj``'s cap pass, whose square can round a hair above ``1/c`` in float32.

    Args:
        x: Point to check, shape (dim,)
        c: Curvature (positive)
        atol: Absolute tolerance on ``c‖x‖² - 1``; ``None`` is ``default_atol(x.dtype)``.
    """
    x_sqnorm = jnp.dot(x, x, precision=MATMUL_PRECISION)
    tol = default_atol(x.dtype) if atol is None else atol
    return c * x_sqnorm < 1.0 + tol


def _is_in_tangent_space(
    v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
) -> Array:
    """Whether every entry of ``v`` is finite: the tangent space is all of ``R^d``.

    Args:
        v: Vector to check, shape (dim,)
        x: Poincaré ball point (ignored), shape (dim,)
        c: Curvature (ignored)
        atol: Unused; taken for the common signature
    """
    del x, c, atol
    return jnp.all(jnp.isfinite(v))


# ---------------------------------------------------------------------------
# Batch-compatible helpers (used by NN layers)
# ---------------------------------------------------------------------------


def _compute_mlr_pp(
    x: Float[Array, "batch in_dim"],
    z: Float[Array, "out_dim in_dim"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    eps: float = 1e-15,
    score_form: str = "direct",
) -> Float[Array, "batch out_dim"]:
    """HNN++ MLR scores ``2‖z‖·asinh(A)/√c`` of ball points (see ``Poincare.compute_mlr_pp``).

    Args:
        x: Poincare ball point(s), shape (batch, in_dim)
        z: Hyperplane tangent normals at origin, shape (out_dim, in_dim)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        eps: Floor on ‖z‖ when normalizing z
        score_form: Static: ``"direct"`` (the code below) or ``"combined"``
            (``_mlr_pp_combined_argument``)

    Returns:
        MLR scores, shape (batch, out_dim)
    """
    _check_mlr_score_form(score_form)
    sqrt_c = jnp.sqrt(c)
    sqrt_c2r_1P = 2 * sqrt_c * r.T  # (1, P) — r is (P, 1), .T broadcasts

    # A divisor, hence the floor at `eps`; `safe_norm` cannot overflow.
    z_norm_P1 = floor_at(safe_norm(z)[:, None], eps)  # (P, 1)

    # λ(x) = 2/(1 - c‖x‖²) (HNN++ Eq. 26). Do not "restore" poincare-resnet's 2·(1 - c‖x‖²), a bug.
    lam_B1 = _conformal_factor_batch(x, c)  # (B, 1)

    # Pinned HIGHEST: a decision quantity, entering the asinh argument as a difference.
    z_unitx_BP = jnp.einsum("bi,oi->bo", x, z / z_norm_P1, precision=MATMUL_PRECISION)  # (B, P)
    if score_form == "combined":
        asinh_arg_BP = _mlr_pp_combined_argument(x, z, z_norm_P1, lam_B1, z_unitx_BP, sqrt_c, sqrt_c2r_1P, eps)
        return 2 * z_norm_P1.T * (asinh(asinh_arg_BP) / sqrt_c)  # (B, P)
    asinh_arg_BP = sqrt_c * lam_B1 * z_unitx_BP * cosh(sqrt_c2r_1P) - (lam_B1 - 1) * sinh(sqrt_c2r_1P)  # (B, P)

    # No clamp on the asinh argument: `asinh` is defined on all of R, and an infinite argument comes
    # only from an input that has already diverged, which must stay loud.
    signed_dist2hyp_BP = asinh(asinh_arg_BP) / sqrt_c  # (B, P)
    res_BP = 2 * z_norm_P1.T * signed_dist2hyp_BP  # z_norm.T broadcasts (1, P) over (B, P)
    return res_BP


# Rows of the combined PP score with `√c·‖x‖` at most this take `w = (λ - 1) - s·Q` as written
# (`w ≥ 0.8·(λ - 1)` there, nothing cancels); see `_mlr_pp_combined_argument`.
_MLR_PP_NEAR_ORIGIN = 0.1


def _mlr_pp_combined_argument(
    x: Float[Array, "batch in_dim"],
    z: Float[Array, "out_dim in_dim"],
    z_norm_P1: Float[Array, "out_dim 1"],
    lam_B1: Float[Array, "batch 1"],
    z_unitx_BP: Float[Array, "batch out_dim"],
    sqrt_c: Float[Array, ""],
    d_1P: Float[Array, "1 out_dim"],
    eps: float,
) -> Float[Array, "batch out_dim"]:
    """The HNN++ ``asinh`` argument with the offset's exponential growth split off (``score_form="combined"``).

    Dimension key: B batch, P hyperplanes (out_dim), D dim.

    The direct form is ``A = Q·cosh(d) - (λ - 1)·sinh(d)`` with ``Q = √c·λ·⟨x, ẑ⟩``, ``ẑ = z/‖z‖``,
    ``d = 2√c·r`` and ``λ = 2/(1 - c‖x‖²)``. The core in ``_mlr_common`` evaluates it as
    ``e^{-|d|}·Q - sinh(d)·w`` with ``w = (λ - 1) - s·Q`` (``s = sign(d)``, ``+1`` at 0) in chord form,
    fed ``sum = λ - 1``, ``gap = λ·(1 - u)²/2``, ``radial = λ·u`` and ``x̂ = x/‖x‖``, ``u = √c‖x‖``.
    The gap identity ``λ - 1 - λ·u = λ·(1 - u)²/2`` holds exactly when ``λ = 2/(1 - u²)``, so both
    terms carry the same computed ``λ``, whose rounding then scales ``A`` instead of being amplified.

    Invariants: ``‖z‖`` is floored at ``eps`` as in the direct form, and a row below the floor
    (``‖ẑ‖ < 1``) adds the deficit ``1 - ‖ẑ‖²`` to its chord. Rows with ``u <= _MLR_PP_NEAR_ORIGIN``
    take ``w = (λ - 1) - s·Q`` as written, and the unselected chord branch is fed ``u = 1`` and
    ``x̂ = 0``: the two chord terms each have a kink at ``x = 0`` and only their sum is smooth.
    ``λ`` is the direct form's,
    so inside the projected ball both forms agree in value and in their derivatives in ``x``, ``z``,
    ``r`` and ``c``. Outside the ball the identity fails and the two return different finite
    numbers, neither a distance. A non-finite ``x`` gives a non-finite argument.
    """
    zh_PD = z / z_norm_P1  # unit normals, ‖ẑ‖ < 1 on rows below the floor
    below_floor_P1 = safe_norm(z)[:, None] < eps
    zh_sq_P1 = jnp.sum(zh_PD * zh_PD, axis=-1, keepdims=True)
    deficit_1P = jnp.where(below_floor_P1, 1.0 - zh_sq_P1, jnp.zeros_like(zh_sq_P1)).T  # 1 - ‖ẑ‖², 0 above the floor
    sign_1P = _offset_sign(d_1P)
    q_BP = sqrt_c * lam_B1 * z_unitx_BP  # Q = √c·λ·⟨x, ẑ⟩, the direct form's product

    norm_B1 = safe_norm(x)[:, None]  # ‖x‖
    near_B1 = sqrt_c * norm_B1 <= _MLR_PP_NEAR_ORIGIN  # False on NaN
    norm_far_B1 = jnp.where(near_B1, 1.0 / sqrt_c, norm_B1)
    u_far_B1 = sqrt_c * norm_far_B1  # u, and 1 on near rows
    x_hat_BD = jnp.where(near_B1, jnp.zeros_like(x), x / norm_far_B1)
    gap_B1 = 0.5 * lam_B1 * (1.0 - u_far_B1) ** 2  # (λ - 1) - λ·u
    radial_B1 = lam_B1 * u_far_B1
    w_BP = _mlr_busemann_w_chord(near_B1, lam_B1 - 1, gap_B1, radial_B1, q_BP, sign_1P, x_hat_BD, zh_PD[None], deficit_1P)
    return _mlr_combined_arg(q_BP, w_BP, jnp.exp(-(sign_1P * d_1P)), sinh(d_1P))


# Scaled-radius seam of `_compute_mlr_pp_tangent`. At or below it, a factor's sinh/cosh are taken as
# they are; above it, they are carried as e^{-(x - seam)}·sinh(x) and e^{-(x - seam)}·cosh(x), and
# the removed e^{(x - seam)} goes into the log-space asinh. Two factors at the seam bound the scaled
# argument by e^{40}/2 ≈ 1.2e17, whose square stays finite in float32. `_mlr_pp_log_seam` lowers it
# for a dtype whose range cannot hold that (float16).
_MLR_PP_LOG_SEAM = 20.0


def _mlr_pp_log_seam(dtype: jnp.dtype) -> float:
    """``_MLR_PP_LOG_SEAM``, lowered to ``log(finfo(dtype).max)/4`` where that is smaller.

    The scaled argument is bounded by ``e^{2·seam}/2`` and is squared, and the constant
    ``e^{seam}/2`` is formed for every element, so both must stay finite: an ``inf`` constant in the
    unselected ``where`` branch turns every gradient NaN (``0·inf``) while the score stays finite.
    float32, bfloat16 and float64 keep 20 (their bound is 22.2 and 177); float16's is 2.77.
    """
    return min(_MLR_PP_LOG_SEAM, 0.25 * math.log(float(jnp.finfo(dtype).max)))


def _scaled_sinh_cosh(
    x: Float[Array, "..."], seam: float
) -> tuple[Float[Array, "..."], Float[Array, "..."], Float[Array, "..."], Float[Array, "..."], Float[Array, "..."]]:
    """``(sinh(x)·e^{-m}, cosh(x)·e^{-m}, m, e^{-2m}, e^{-2m} - 1)`` with ``m = max(|x| - seam, 0)``.

    For ``|x| <= seam`` (``m = 0``) the first two are ``math_utils.sinh``/``cosh`` themselves, bit
    for bit, and the last two are exactly 1 and 0. Above the seam they are
    ``±e^{seam}·(1 ∓ e^{-2|x|})/2``, finite for every finite ``x`` (the plain ``sinh``/``cosh`` clip at
    ``|x| ≈ 88.72`` in float32 and their gradient dies there). Both branches are finite everywhere, so
    one ``where`` suffices. The ``m``-factors are per row or per column; the caller combines them
    into per-element ``e^{-2m}`` by products, without a per-element ``exp``.
    """
    abs_x = jnp.abs(x)
    big = abs_x > seam
    m = jnp.where(big, abs_x - seam, jnp.zeros_like(x))
    half_e_seam = jnp.asarray(0.5 * math.exp(seam), dtype=x.dtype)
    one_minus_e2 = -jnp.expm1(-2.0 * abs_x)  # 1 - e^{-2|x|}, in [0, 1)
    sinh_scaled = jnp.where(big, jnp.sign(x) * half_e_seam * one_minus_e2, sinh(x))
    cosh_scaled = jnp.where(big, half_e_seam * (2.0 - one_minus_e2), cosh(x))
    return sinh_scaled, cosh_scaled, m, jnp.exp(-2.0 * m), jnp.expm1(-2.0 * m)


def _scaled_asinh_hyp(arg: Array, e_neg2m: Array) -> Array:
    """``sqrt(Ã² + e^{-2m})``, the scaled ``sqrt(1 + A²)``: shared by ``_scaled_asinh`` and its JVP rule."""
    return jnp.sqrt(arg * arg + e_neg2m)


@jax.custom_jvp
def _scaled_asinh(arg: Array, m: Array, e_neg2m: Array, em1: Array) -> Array:
    """``asinh(e^m·Ã)`` from ``Ã = arg``, ``m >= 0``, ``e_neg2m = e^{-2m}`` (plus ``tiny``) and ``em1 = e^{-2m} - 1``.

    Value: ``sign(Ã)·(m + log1p(|Ã| + (Ã² + em1)/(1 + hyp)))`` with ``hyp = sqrt(Ã² + e^{-2m})``
    (the identity in ``_compute_mlr_pp_tangent``); at ``m = 0`` this is ``jnp.arcsinh``'s own
    expansion. ``sign`` is +1 at ``Ã = 0``. The ``log1p`` argument is floored one ulp above -1, which
    binds for ``|Ã| ≲ e^{-m}`` at ``m > 16.6`` (float32) or ``36.7`` (float64): the value is then
    ``m + log(epsneg)``, also for an exactly zero ``Ã``, where the rounding of ``Ã`` leaves ``A``
    unknown to more than 1 anyway.

    Derivative (the JVP rule): ``(dÃ + Ã·dm)/hyp``, the exact derivative of ``asinh(e^m·Ã)``, with
    ``Ã/hyp`` spelled ``sign·(1 - q)``, ``q = e^{-2m}/(hyp·(hyp + |Ã|))``. The tangents of
    ``e_neg2m`` and ``em1`` are dropped, since ``dm`` carries their dependence, so the rule is exact
    only for consistent arguments; every caller passes them. Second derivatives go through the
    caller's ``exp(-2m)``. At an exactly zero ``Ã`` they are finite in forward-over-reverse and
    forward-over-forward mode; reverse-over-reverse returns ``inf`` or NaN once ``1/hyp³``
    overflows (``m > 29.6`` in float32, ``236.6`` in float64; in ``_compute_mlr_pp_tangent`` from
    ``m ≈ 24`` and ``232``).
    """
    sign = jnp.where(arg >= 0, 1.0, -1.0).astype(arg.dtype)
    abs_arg = sign * arg
    hyp = _scaled_asinh_hyp(arg, e_neg2m)
    neg_one_up = jnp.asarray(-1.0 + float(jnp.finfo(arg.dtype).epsneg), dtype=arg.dtype)
    log1p_arg = floor_at(abs_arg + (arg * arg + em1) / (hyp + 1.0), neg_one_up)  # |Ã| + hyp - 1
    return sign * (m + jnp.log1p(log1p_arg))


@_scaled_asinh.defjvp
def _scaled_asinh_jvp(primals, tangents):
    arg, m, e_neg2m, em1 = primals
    d_arg, d_m, _, _ = tangents  # e_neg2m, em1: functions of m, carried by d_m (see the docstring)
    sign = jnp.where(arg >= 0, 1.0, -1.0).astype(arg.dtype)
    hyp = _scaled_asinh_hyp(arg, e_neg2m)
    # Ã/hyp spelled sign·(1 - q) (from hyp² - Ã² = e^{-2m}): differentiated again it gives -sign·dq,
    # where Ã/hyp would give two terms that cancel at large |Ã|. q from the primals only, so no
    # cotangent is divided by hyp twice; two divisions, not one by hyp·(hyp + |Ã|), so q's own
    # derivative stays finite at Ã = 0 down to e^{-2m} ≈ the smallest normal.
    q = (e_neg2m / hyp) / (hyp + sign * arg)  # 1 - |Ã|/hyp, in (0, 1]
    tangent = sign * (1.0 - q) * d_m + d_arg / hyp
    return _scaled_asinh(arg, m, e_neg2m, em1), tangent


def _compute_mlr_pp_tangent(
    v: Float[Array, "batch in_dim"],
    z: Float[Array, "out_dim in_dim"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    eps: float = 1e-15,
) -> Float[Array, "batch out_dim"]:
    """``_compute_mlr_pp`` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v`` itself.

    Dimension key: B batch, P hyperplanes (out_dim).

    With ``t = √c‖v‖`` the point sits at scaled radius ``T = 2t``, and both conformal-factor terms
    of the HNN++ argument are closed-form in ``T``::

        λ_x·√c·⟨x, ẑ⟩ = sinh(T)·⟨v, ẑ⟩/‖v‖,        λ_x - 1 = cosh(T)

    so the ball point, whose float32 lift stops at the ceiling ``t ≈ 6.32`` (``c = 1``), is never
    formed. What remains is one rounding of ``⟨v, ẑ⟩`` amplified by about ``e^{T}/2`` near a
    hyperplane, the floor of the stored input.

    The argument ``A = sinh(T)·cosθ·cosh(d) - cosh(T)·sinh(d)`` (``cosθ = ⟨v̂, ẑ⟩``, ``d = 2√c·r``) grows like
    ``e^{T + |d|}/4``, and a tangent input is unbounded: at default init a 512-wide N(0, 1) input to
    ``PoincarePPLinear`` already reaches ``T ≈ 64``, where the float32 ``sinh``/``cosh`` clip at 88.72
    would freeze the radial gradient. Each factor above the seam
    ``_MLR_PP_LOG_SEAM`` is therefore carried as ``e^{-m}·sinh`` or ``e^{-m}·cosh``
    (``_scaled_sinh_cosh``), so ``Ã = e^{-m}·A`` is finite with ``m = m_T + m_d``, and every element
    takes the one formula, exact for any ``m >= 0``::

        asinh(A) = sign(Ã)·(m + log(|Ã| + sqrt(Ã² + e^{-2m})))
                 = sign(Ã)·(m + log1p(|Ã| + (Ã² + (e^{-2m} - 1))/(1 + sqrt(Ã² + e^{-2m})))).

    Where ``m = 0`` this is the direct formula bit for bit. No branch switches regime per row, so
    rows never couple under ``vmap``. Rows with ``T < 1/4`` take ``sinh(T)/‖v‖`` and ``cosh(T)``
    from their series in ``T²``, so the Jacobian at ``v = 0`` is ``4·z`` for every ``r`` and the
    second derivatives are exact at and near ``v = 0``.

    Args:
        v: Tangent vector(s) at the origin, shape (batch, in_dim)
        z: Hyperplane tangent normals at origin, shape (out_dim, in_dim)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        eps: Floor on ‖z‖ when normalizing z

    Returns:
        MLR scores, shape (batch, out_dim)
    """
    z_norm_P1 = floor_at(safe_norm(z)[:, None], eps)  # (P, 1), as in `_compute_mlr_pp`

    # ‖v‖² as the plain sum of squares, the polynomial Σv² in every derivative down to v = 0. It overflows
    # past ‖v‖ = 1.8e19 in float32 (256 in float16), where finite scores would be about as large; the score is
    # then ±inf, and the output of `PoincarePPLinear` NaN.
    q_B1 = jnp.sum(v**2, axis=-1, keepdims=True)  # (B, 1)

    # Pinned HIGHEST, as in `_compute_mlr_pp`.
    z_unitv_BP = jnp.einsum("bi,oi->bo", v, z / z_norm_P1, precision=MATMUL_PRECISION)  # (B, P)
    return _mlr_pp_tangent_from_products(z_unitv_BP, q_B1, z_norm_P1, r, c)


def _mlr_pp_tangent_from_products(
    z_unitv_BP: Float[Array, "batch out_dim"],
    q_B1: Float[Array, "batch 1"],
    z_norm_P1: Float[Array, "out_dim 1"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
) -> Float[Array, "batch out_dim"]:
    """The score of ``_compute_mlr_pp_tangent`` from the two reductions over the tangent vectors ``v``.

    Dimension key: B batch, P hyperplanes (out_dim).

    Split off so that ``PoincarePPConv2D`` can form the reductions over its patches without the patch tensor.

    Args:
        z_unitv_BP: ``⟨v, ẑ⟩`` for every vector and unit normal
        q_B1: ``‖v‖²``, a sum of squares
        z_norm_P1: Norms of the hyperplane normals, floored
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)

    Returns:
        MLR scores, shape (batch, out_dim)
    """
    seam = _mlr_pp_log_seam(q_B1.dtype)
    sqrt_c = jnp.sqrt(c)
    sqrt_c2r_1P = 2 * sqrt_c * r.T  # (1, P) — r is (P, 1), .T broadcasts
    one = jnp.asarray(1.0, dtype=q_B1.dtype)

    # Rows with T < 1/4 (zero padding, zero-init branches) take sinh(T)/‖v‖ and cosh(T) from their
    # series in T² = 4c‖v‖², smooth through v = 0. Do not divide by the norm there: the ratio's
    # Hessian loses eps/‖v‖, and cosh of a floored norm has no curvature at v = 0.
    near_B1 = _origin_series_mask(4 * c * q_B1)  # (B, 1)
    t2_B1 = jnp.where(near_B1, 4 * c * q_B1, jnp.zeros_like(q_B1))  # (B, 1): T²

    # The other rows, T >= 1/4. `sqrt` is kept off q = 0 on the near rows, whose T is set to 0 so
    # that their m_T is 0.
    v_norm_B1 = jnp.sqrt(jnp.where(near_B1, one, q_B1))  # (B, 1): ‖v‖ where T >= 1/4
    two_t_B1 = jnp.where(near_B1, jnp.zeros_like(q_B1), 2 * sqrt_c * v_norm_B1)  # (B, 1): scaled radius of expmap_0(v)

    # Per-row and per-column factors, each scaled by e^{-m} past the seam (m = 0, bit-identical,
    # at or below it).
    sinh_T_B1, cosh_T_B1, m_T_B1, e_T_B1, em1_T_B1 = _scaled_sinh_cosh(two_t_B1, seam)  # (B, 1) each
    sinh_d_1P, cosh_d_1P, m_d_1P, e_d_1P, em1_d_1P = _scaled_sinh_cosh(sqrt_c2r_1P, seam)  # (1, P) each
    sinh_T_over_v_B1 = jnp.where(near_B1, 2 * sqrt_c * _sinhc(t2_B1), sinh_T_B1 / v_norm_B1)  # (B, 1)
    cosh_T_B1 = jnp.where(near_B1, _cosh_sqrt(t2_B1), cosh_T_B1)  # (B, 1)

    # Ã = e^{-m}·A, the direct formula's own expression (A itself wherever m = 0).
    asinh_arg_BP = sinh_T_over_v_B1 * z_unitv_BP * cosh_d_1P - cosh_T_B1 * sinh_d_1P  # (B, P)

    # No clamp on the asinh argument, as in `_compute_mlr_pp`. e^{-2m} = e_T·e_d and
    # e^{-2m} - 1 = (e_T - 1)·e_d + (e_d - 1) from the row and column factors, with no per-element exp;
    # exactly 1 and 0 where m = 0. `tiny` keeps sqrt(Ã² + e^{-2m}) positive once e^{-2m} underflows.
    m_BP = m_T_B1 + m_d_1P  # (B, P), >= 0
    tiny = jnp.asarray(jnp.finfo(asinh_arg_BP.dtype).tiny, dtype=asinh_arg_BP.dtype)
    e_neg2m_BP = e_T_B1 * e_d_1P + tiny  # (B, P)
    em1_BP = em1_T_B1 * e_d_1P + em1_d_1P  # (B, P): e^{-2m} - 1, no cancellation (both terms <= 0)
    asinh_BP = _scaled_asinh(asinh_arg_BP, m_BP, e_neg2m_BP, em1_BP)  # (B, P): asinh(A)

    signed_dist2hyp_BP = asinh_BP / sqrt_c  # (B, P)
    res_BP = 2 * z_norm_P1.T * signed_dist2hyp_BP  # z_norm.T broadcasts (1, P) over (B, P)
    return res_BP


def _compute_mlr_pp_tangent_combined(
    v: Float[Array, "batch in_dim"],
    z: Float[Array, "out_dim in_dim"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    eps: float = 1e-15,
) -> Float[Array, "batch out_dim"]:
    """``_compute_mlr_pp_tangent`` with the offset's exponential growth split off (``score_form="combined"``).

    Dimension key: B batch, P hyperplanes (out_dim), I in_dim.

    With ``T = 2√c‖v‖``, ``d = 2√c·r``, ``cosθ = ⟨v̂, ẑ⟩`` and ``s = sign(d)`` (``+1`` at 0), the
    identity ``cosh d = e^{-|d|} + s·sinh d`` regroups the direct argument as::

        A = e^{-|d|}·sinh(T)·cosθ - sinh(d)·W,        W = e^{-T} + sinh(T)·‖v̂ - s·ẑ‖²/2,

    with two non-negative terms in ``W``, so the error is that of the stored ``v`` and ``z``, about
    ``eps·e^T``, and no longer grows with ``|d|``. ``W`` and ``A`` come from the core in
    ``_mlr_common``, fed ``sum = cosh T``, ``gap = e^{-T}`` and ``radial = sinh T``. Invariants:

    * Factors past the seam carry ``e^{-m_T}`` (rows) and ``e^{-m_d}`` (columns), and ``A`` is linear
      in each, so it comes out as ``Ã = e^{-m}·A`` for ``_scaled_asinh``.
    * Rows with ``T < 1/4`` take ``W = cosh T - s·sinh(T)·cosθ`` from the direct function's series
      (``W > 0.77``, nothing cancels); the unselected far branch, whose two terms each have a kink
      at ``v = 0``, gets ``v̂ = 0`` and ``T = 0``.
    * A normal below the ``eps`` floor adds the deficit ``1 - ‖ẑ‖²`` to the chord, which gives the
      row the direct function's value and derivatives.
    * ``|d|`` is ``s·d``, not ``abs(d)``, whose zero derivative at 0 would drop a term of ``∂A/∂d``.
    * ``⟨v, ẑ⟩`` is pinned at ``MATMUL_PRECISION``. Everything computes in ``v``'s dtype; a non-finite
      ``v``, ``z`` or ``r`` gives a non-finite score in its row or column.

    Args:
        v: Tangent vector(s) at the origin, shape (batch, in_dim)
        z: Hyperplane tangent normals at origin, shape (out_dim, in_dim)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        eps: Floor on ‖z‖ when normalizing z

    Returns:
        MLR scores, shape (batch, out_dim)
    """
    dtype = v.dtype
    z, r, c = jnp.asarray(z, dtype), jnp.asarray(r, dtype), jnp.asarray(c, dtype)
    seam = _mlr_pp_log_seam(dtype)
    sqrt_c = jnp.sqrt(c)
    d_1P = 2 * sqrt_c * r.T  # (1, P)

    # Hyperplanes: unit normals, the deficit of the rows below the norm floor, the sign of d.
    z_enorm_P1 = safe_norm(z)[:, None]  # (P, 1)
    z_norm_P1 = floor_at(z_enorm_P1, eps)  # (P, 1), as in `_compute_mlr_pp`
    zh_PI = z / z_norm_P1  # (P, I), ‖ẑ‖ < 1 below the floor
    zh_sq_P1 = jnp.sum(zh_PI * zh_PI, axis=-1, keepdims=True)  # (P, 1)
    deficit_1P = jnp.where(z_enorm_P1 < eps, 1.0 - zh_sq_P1, jnp.zeros_like(zh_sq_P1)).T  # (1, P)
    sign_1P = _offset_sign(d_1P)  # (1, P), +1 at d = 0

    # ‖v‖², the near mask, T² and ‖v‖ exactly as in `_compute_mlr_pp_tangent` and
    # `_mlr_pp_tangent_from_products` (see the comments there).
    one = jnp.asarray(1.0, dtype=dtype)
    q_B1 = jnp.sum(v**2, axis=-1, keepdims=True)  # (B, 1): ‖v‖²
    near_B1 = _origin_series_mask(4 * c * q_B1)  # (B, 1): T < 1/4
    t2_B1 = jnp.where(near_B1, 4 * c * q_B1, jnp.zeros_like(q_B1))  # (B, 1): T²
    v_norm_B1 = jnp.sqrt(jnp.where(near_B1, one, q_B1))  # (B, 1): ‖v‖ where T >= 1/4
    two_t_B1 = jnp.where(near_B1, jnp.zeros_like(q_B1), 2 * sqrt_c * v_norm_B1)  # (B, 1): T, 0 on near rows

    # Row factors scaled by e^{-m_T} and column factors by e^{-m_d} (m = 0, unscaled, at or below the seam).
    sinh_T_B1, cosh_T_B1, m_T_B1, e_T_B1, em1_T_B1 = _scaled_sinh_cosh(two_t_B1, seam)  # (B, 1) each
    sinh_d_1P, _, m_d_1P, e_d_1P, em1_d_1P = _scaled_sinh_cosh(d_1P, seam)  # (1, P) each
    sinh_T_over_v_B1 = jnp.where(near_B1, 2 * sqrt_c * _sinhc(t2_B1), sinh_T_B1 / v_norm_B1)  # (B, 1)
    cosh_T_B1 = jnp.where(near_B1, _cosh_sqrt(t2_B1), cosh_T_B1)  # (B, 1)
    gap_B1 = jnp.exp(-(two_t_B1 + m_T_B1))  # (B, 1): e^{-m_T}·e^{-T}
    exp_neg_abs_d_1P = jnp.exp(-(sign_1P * d_1P + m_d_1P))  # (1, P): e^{-m_d}·e^{-|d|}
    v_hat_BI = jnp.where(near_B1, jnp.zeros_like(v), v / v_norm_B1)  # (B, I), 0 on near rows

    # Pinned HIGHEST, as in `_compute_mlr_pp_tangent`.
    z_unitv_BP = jnp.einsum("bi,oi->bo", v, zh_PI, precision=MATMUL_PRECISION)  # (B, P): ⟨v, ẑ⟩
    q_BP = sinh_T_over_v_B1 * z_unitv_BP  # (B, P): e^{-m_T}·sinh(T)·cosθ
    # The shared core of `_mlr_common`, fed sum = cosh T, gap = e^{-T}, radial = sinh T (each times e^{-m_T}).
    w_BP = _mlr_busemann_w_chord(
        near_B1, cosh_T_B1, gap_B1, sinh_T_B1, q_BP, sign_1P, v_hat_BI, zh_PI[None], deficit_1P
    )  # (B, P): e^{-m_T}·W
    asinh_arg_BP = _mlr_combined_arg(q_BP, w_BP, exp_neg_abs_d_1P, sinh_d_1P)  # (B, P): Ã = e^{-m}·A

    # As in `_compute_mlr_pp_tangent`: e^{-2m} and e^{-2m} - 1 from the row and column factors.
    m_BP = m_T_B1 + m_d_1P  # (B, P), >= 0
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    e_neg2m_BP = e_T_B1 * e_d_1P + tiny  # (B, P)
    em1_BP = em1_T_B1 * e_d_1P + em1_d_1P  # (B, P)
    asinh_BP = _scaled_asinh(asinh_arg_BP, m_BP, e_neg2m_BP, em1_BP)  # (B, P): asinh(A)
    return 2 * z_norm_P1.T * (asinh_BP / sqrt_c)


# ---------------------------------------------------------------------------
# Beta-concatenation (HNN++, Shimizu et al. 2021)
# ---------------------------------------------------------------------------


def beta_concat_scale(n: int, n_i: int) -> float:
    """Tangent-space scale ``B(n/2, 1/2) / B(n_i/2, 1/2)`` of the beta-concatenation.

    ``n`` is the concatenated dimension and ``n_i`` the dimension of one part. Both are static
    shapes, so the ratio is a Python float from ``math.lgamma`` in double precision: the same with
    and without ``jax_enable_x64``, and safe inside a ``jax.jit`` trace. Do not switch to
    ``jax.scipy.special.beta``, which computes in JAX's default dtype and differs between x64 and
    non-x64 processes.
    """

    def log_beta(a: float, b: float) -> float:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    return math.exp(log_beta(n / 2.0, 0.5) - log_beta(n_i / 2.0, 0.5))


def _beta_concat(points: Float[Array, "M n_i"], c: ScalarCurvature) -> Float[Array, "n"]:
    """HNN++ beta-concatenation of M ball points: ``expmap_0`` of the concatenated, beta-scaled ``logmap_0``.

    Args:
        points: M points on the Poincaré ball of equal dimension, shape (M, n_i)
        c: Curvature (positive)

    Returns:
        Concatenated point on the Poincaré ball, shape (M * n_i,)
    """
    M, n_i = points.shape
    n = M * n_i  # concatenated dimension

    scale = jnp.asarray(beta_concat_scale(n, n_i), dtype=points.dtype)

    tangent_MD = jax.vmap(_logmap_0, in_axes=(0, None))(points, c)  # (M, n_i)

    v_N = (scale * tangent_MD).reshape(n)  # (M*n_i,)

    return _expmap_0(v_N, c)  # (M*n_i,)


def _zero_direction_deficit(v: Float[Array, "dim"]) -> Float[Array, ""]:
    """``1 - ‖v‖²`` for the zero direction (value 1, derivative 0, second derivative ``-2I``), else 0.

    ``safe_normalize`` returns an exact zero row for a dead kernel row. Added to ``‖v - y‖²``, the
    deficit makes it ``1 + ‖y‖² - 2⟨v, y⟩``, its value for a unit ``v``, so the zero direction gets
    that formula's value and derivatives: ``_busemann`` and ``_busemann_tangent_core`` then score it
    ``log(cosh a)/√c`` (``a`` the point's scaled radius), as ``hyperboloid._busemann_arg`` does.
    """
    return jnp.where(jnp.all(v == 0), 1.0 - jnp.sum(v**2), jnp.zeros((), dtype=v.dtype))


def _busemann(x: Float[Array, "dim"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Poincaré Busemann function ``B^v(x) = log(‖v - √c·x‖²/(1 - c‖x‖²))/√c`` (Chen et al. 2026, Eq. 3).

    ``v`` must be a unit ideal direction and is not normalized here, or the zero vector that
    ``safe_normalize`` returns for a zero kernel row; the zero vector scores ``log(cosh a)/√c``
    (``a = √c·d(0, x)``) through ``_zero_direction_deficit``, as on the hyperboloid.
    ``B^v(0) = 0`` for unit ``v``, and the value agrees with ``Hyperboloid.busemann`` under the
    isometry.

    Args:
        x: Poincaré ball point, shape (dim,)
        v: Unit ideal direction, or the zero vector, shape (dim,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    # The deficit depends on `v` only, so under the layers' vmaps it is computed once per direction.
    num = jnp.sum((v - sqrt_c * x) ** 2) + _zero_direction_deficit(v)
    # Not floored, as in `_pair_invariants`: a point on the boundary gets no finite score.
    denom = 1.0 - c * jnp.dot(x, x, precision=MATMUL_PRECISION)
    return jnp.log(num / denom) / sqrt_c


def _busemann_tangent_core(
    h: Float[Array, ""],
    v_norm: Float[Array, ""],
    v: Float[Array, "dim"],
    omega: Float[Array, "dim"],
    h_per_norm: Float[Array, ""],
) -> Float[Array, ""]:
    """``√c·B^ω`` of the point at scaled radius ``2h`` in direction ``v/v_norm``, without forming it.

    Shared by ``_busemann_tangent`` (``h = √c‖v‖``) and ``hyperboloid._busemann_tangent``
    (``h = √c‖v_s‖/2``). With the ball point ``√c·x = tanh(h)·v̂`` and a unit ``ω``::

        √c·B^ω = log(cosh 2h - sinh 2h·⟨ω, v̂⟩)
               = log(cosh²(h)·‖ω - tanh(h)·v̂‖²)                   h ≤ 1
               = 2h + log(e^{-4h} + (1 - e^{-4h})·‖ω - v̂‖²/4)      h > 1

    ``h`` must be a fixed multiple of the same floored ``v_norm``, so ``tanh(h)/v_norm`` is finite at
    ``v = 0``. A zero ``ω`` gets the deficit of ``_zero_direction_deficit``, so both forms give
    ``log cosh 2h``, continuous across the seam. Why each form sits on its side of ``h = 1``:
    ``_busemann_tangent``.

    With ``h_per_norm = h/‖v‖`` the ``h ≤ 1`` form takes ``tanh(h)/‖v‖`` and ``tanh²(h)`` from the series
    of ``tanh(h)/h`` in the polynomial ``h² = Σ(h_per_norm·v)²`` below the series seam (``h² < 1/16``), so
    its second derivative at ``v = 0`` keeps the curvature of ``2·log cosh h``, which ``h`` built from the
    floored norm drops.

    Args:
        h: Half the point's scaled radius, built from ``v_norm``
        v_norm: ``‖v‖`` floored at ``MIN_NORM``
        v: Direction vector (only ``v/v_norm`` enters), shape (dim,)
        omega: Unit ideal direction, or the zero vector, shape (dim,)
        h_per_norm: ``h/‖v‖`` (``√c`` or ``√c/2``), for the series near ``v = 0``

    Returns:
        ``√c·B^ω`` of that point, scalar
    """
    far = h > 1.0
    # The h ≤ 1 form reads h ≤ 1 on every row (double `where`), so its offset -log1p(-tanh²h) stays finite
    # on the far rows, whatever `tanh` returns at large arguments.
    tanh_h = tanh(jnp.where(far, jnp.ones_like(h), h))
    ratio = jnp.where(far, 1.0, tanh_h) / v_norm  # h > 1: 1/‖v‖;  h ≤ 1: tanh(h)/‖v‖
    tanh_sq = tanh_h**2
    # h² as a polynomial in v: `h_per_norm` multiplies before squaring, so a huge v overflows only the
    # squares, whose cotangent is zero off the series, never their finite derivative.
    h_sq = jnp.sum((h_per_norm * v) ** 2)
    series = _origin_series_mask(h_sq)
    h_sq_series = jnp.where(series, h_sq, jnp.zeros_like(h_sq))
    tanhc = _tanhc_series(h_sq_series)  # tanh(h)/h
    ratio = jnp.where(series, h_per_norm * tanhc, ratio)
    tanh_sq = jnp.where(series, (h_sq_series * tanhc) * tanhc, tanh_sq)
    w = ratio * v  # h > 1: v̂;  h ≤ 1: tanh(h)·v̂
    n = jnp.sum((omega - w) ** 2) + _zero_direction_deficit(omega)
    # Both forms as offset + log(n + shift) with per-point offset and shift, so the pair's cotangent
    # is 1/(n + shift); `log(a + b·n)` recomputes the per-point `b` for every element of the backward
    # pass. The h > 1 form reads `h` floored at the seam, because it divides by 1 - e^{-4h} = 0 at
    # v = 0 and the unselected `where` branch must stay finite. The h ≤ 1 offset is
    # 2·log(cosh h) = -log1p(-tanh²h).
    exp_m4h = jnp.exp(-4.0 * floor_at(h, 1.0))
    offset = jnp.where(far, 2.0 * h + jnp.log(0.25 * (1.0 - exp_m4h)), -jnp.log1p(-tanh_sq))
    shift = jnp.where(far, 4.0 * exp_m4h / (1.0 - exp_m4h), 0.0)
    return offset + jnp.log(n + shift)


def _busemann_tangent(v: Float[Array, "dim"], omega: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``_busemann`` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v`` itself.

    With ``t = √c‖v‖`` the point sits at scaled radius ``2t``, and ``_busemann_tangent_core`` takes
    ``√c·B^ω = log(cosh 2t - sinh 2t·⟨ω, v̂⟩)`` in closed form, so the ball point, whose float32 lift
    stops at the ceiling ``t ≈ 6.32`` (``c = 1``), is never formed. The ``t > 1`` form is
    cancellation-free (non-negative terms and the difference norm ``‖ω - v̂‖``) and cannot overflow;
    only a row exactly on ``ω`` past ``t ≈ 22`` in float32 returns ``-inf``. It cannot serve near the
    origin, where its ``t`` and ``v̂`` have cone singularities whose derivatives cancel only in the
    sum. The ``t ≤ 1`` form is smooth there, and ``‖ω - tanh(t)·v̂‖ >= 1 - tanh(1) = 0.24`` bounds its
    rounding; below ``t = 1/4`` it is a series in ``c‖v‖²``, so the Hessian at ``v = 0`` is right. For
    ``ω`` aligned with ``v̂`` the float32 input and kernel gradients are off by 0.1 or more from ``t = 5``,
    as on the ball route.

    ``ω`` must be unit or the zero vector. The ``t > 1`` form uses ``‖ω‖ = 1``, so its ``ω``-gradient
    differs from the ball route's by a multiple of ``ω``, which the row normalization of the Busemann
    layers projects out.

    Args:
        v: Tangent vector at the origin, shape (dim,)
        omega: Unit ideal direction, or the zero vector, shape (dim,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    # The only reduction over the point besides the series argument. The floor makes tanh(t)/‖v‖ finite
    # at v = 0 in the closed form.
    v_norm = floor_at(safe_norm(v), MIN_NORM)
    # h = t: this `expmap_0` reaches scaled radius 2t, and `w` is then √c·expmap_0(v) for t ≤ 1.
    return _busemann_tangent_core(sqrt_c * v_norm, v_norm, v, omega, sqrt_c) / sqrt_c


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class Poincare(ManifoldBase):
    """Poincaré ball ``‖x‖² < 1/c`` of curvature ``-c``.

    Every operation casts its floating arguments, ``c`` included, to the manifold's dtype and
    computes and returns in it. The curvature is an argument of every operation, not stored.

    Parameters
    ----------
    dtype : DTypeLike, optional
        Compute and output dtype of every operation (default: jnp.float32).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>> manifold = Poincare(dtype=jnp.float64)
    >>> d = manifold.dist(jnp.array([0.1, 0.2]), jnp.array([0.3, 0.4]), 0.1)
    """

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The origin, the zero vector of length ``dim``; ``c`` is taken for the common signature."""
        del c
        return jnp.zeros(_point_dim(dim), dtype=self.dtype)

    def proj(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project point onto Poincaré ball by clipping norm."""
        return _proj(self._cast(x), self._cast_c(c))

    def proj_batch(self, x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... dim"]:
        """``proj`` over any leading dimensions, without a ``vmap``."""
        return _proj_batch(self._cast(x), self._cast_c(c))

    def gyration(
        self, x: Float[Array, "dim"], y: Float[Array, "dim"], z: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Compute gyration gyr[x,y]z to restore commutativity."""
        return _gyration(self._cast(x), self._cast(y), self._cast(z), self._cast_c(c), positive_c=True)

    def addition(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Möbius gyrovector addition x ⊕ y."""
        return _addition(self._cast(x), self._cast(y), self._cast_c(c), positive_c=True)

    def gyro_difference(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Möbius gyro-difference ``(-x) ⊕ y``: the point ``y`` seen from ``x`` moved to the origin.

        The numerator is regrouped in ``y - x`` and the denominator is ``B_x·B_y + c‖x - y‖²``
        (``B = 1 - c‖·‖²``), so two close points do not cancel. The norm is
        ``tanh(√c·d(x, y)/2)/√c`` up to the ball chart's ceiling, a scaled distance of about 12.65 in
        float32 and 27.73 in float64 at every ``c``; a pair farther apart gives a point capped at that
        radius, so ``dist_0(gyro_difference(x, y)) < dist(x, y)``, without an error.
        """
        return _addition(-self._cast(x), self._cast(y), self._cast_c(c), positive_c=True)

    def scalar_mul(self, r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Scalar multiplication r ⊗ x on Poincaré ball."""
        x = self._cast(x)
        r_cast = jnp.asarray(r, dtype=x.dtype)
        return _scalar_mul(r_cast, x, self._cast_c(c))  # type: ignore[arg-type]

    def dist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Geodesic distance ``2·arcsinh(√c‖x - y‖/√(B_x·B_y))/√c``, ``B_x = 1 - c‖x‖²``."""
        return _dist(self._cast(x), self._cast(y), self._cast_c(c))

    def dist_0(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Geodesic distance from the origin, ``2·atanh(√c‖x‖)/√c``."""
        return _dist_0(self._cast(x), self._cast_c(c))

    def sqdist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared geodesic distance ``d(x, y)²``.

        Computes ``4·s²·arsinhc(c·s²)²`` with ``s² = ‖x - y‖²/((1 - c‖x‖²)(1 - c‖y‖²))`` and
        ``arsinhc(t) = arcsinh(√t)/√t``, which is the square of ``dist``. Use it for squared distances in
        losses and second-order methods. At a coincident pair its Hessian is twice the metric,
        ``2·λ_x²·I``, while ``dist(x, y, c) ** 2`` has Hessian 0 there, because ``dist`` has a kink at
        ``x == y`` where its value and gradient are 0. Close pairs take a series without a root; farther
        pairs take ``dist``'s cancellation-free expression, squared, so the accuracy is ``dist``'s up to
        the ball's ceiling.

        Parameters
        ----------
        x : Array, shape (dim,)
            Point of the ball.
        y : Array, shape (dim,)
            Point of the ball.
        c : float or Array
            Curvature (positive).

        Returns
        -------
        Array, scalar
            ``d(x, y)²``.
        """
        return _sqdist(self._cast(x), self._cast(y), self._cast_c(c))

    def expmap(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map: map tangent vector v at point x to manifold."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map from origin: map tangent vector v at origin to manifold."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def retraction(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Retraction: first-order approximation of exponential map."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    def logmap(self, y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map: map point y to tangent space at point x."""
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map from origin: map point y to tangent space at origin."""
        return _logmap_0(self._cast(y), self._cast_c(c))

    def ptransp(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Parallel transport tangent vector v from point x to point y."""
        return _ptransp(self._cast(v), self._cast(x), self._cast(y), self._cast_c(c))

    def ptransp_0(self, v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Parallel transport tangent vector v from origin to point y."""
        return _ptransp_0(self._cast(v), self._cast(y), self._cast_c(c))

    def tangent_inner(
        self, u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Compute inner product of tangent vectors u and v at point x."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Compute norm of tangent vector v at point x."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(self, grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Convert Euclidean gradient to Riemannian gradient."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    def tangent_proj(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project vector v onto tangent space at point x."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def is_in_manifold(self, x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Whether ``c‖x‖² < 1 + atol`` (``atol`` default: ``default_atol`` of the dtype)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check that v has finite entries (T_x B = R^d, so there is no other constraint)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)

    def conformal_factor(self, x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... 1"]:
        """Conformal factor ``λ(x) = 2/(1 - c‖x‖²)`` over any leading dimensions."""
        return _conformal_factor_batch(self._cast(x), self._cast_c(c))

    def embed_spatial_0(self, v_spatial: Float[Array, "... n"]) -> Float[Array, "... n"]:
        """Identity: the ball has no time coordinate to prepend."""
        return _embed_spatial_0(self._cast(v_spatial))

    def compute_mlr_pp(
        self,
        x: Float[Array, "batch in_dim"],
        z: Float[Array, "out_dim in_dim"],
        r: Float[Array, "out_dim 1"],
        c: ScalarCurvature,
        *,
        eps: float = 1e-15,
        score_form: str = "direct",
    ) -> Float[Array, "batch out_dim"]:
        """HNN++ multinomial linear regression scores of ball points (Shimizu et al. 2021).

        The score of ``x`` for hyperplane ``k`` is ``2‖z_k‖·asinh(A)/√c`` with
        ``A = √c·λ·⟨x, ẑ⟩·cosh(d) - (λ - 1)·sinh(d)``, ``ẑ = z_k/‖z_k‖``, ``λ = 2/(1 - c‖x‖²)`` and the
        scaled offset ``d = 2√c·r_k``. Unlike the single-point operations, it takes a batch.

        Inside the ball as ``proj`` leaves it, the two score forms agree in value and in their
        derivatives in ``x``, ``z``, ``r`` and ``c``; outside it they differ, and neither is a
        distance. At scaled radius ``a = 10`` of ``x`` and ``d = 4``, the largest float32 logit error
        near a hyperplane is 0.13 for ``"direct"`` and 6.3e-4 for ``"combined"`` on an A100
        (``c = 1``, width 512); see
        ``docs/user-guide/numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers``.
        Past ``|d|`` of 88.72 (float32) both forms compute with the clipped ``sinh`` of
        ``math_utils``. For tangent input see ``PoincarePPMLR``.

        Parameters
        ----------
        x : Array, shape (batch, in_dim)
            Ball points.
        z : Array, shape (out_dim, in_dim)
            Hyperplane normals, tangent vectors at the origin.
        r : Array, shape (out_dim, 1)
            Hyperplane offsets.
        c : float
            Curvature (positive).
        eps : float, optional
            Floor on ``‖z‖`` (default: 1e-15).
        score_form : {"direct", "combined"}, optional
            How ``A`` is evaluated; static, and any other value raises ``ValueError``. ``"direct"``
            (the default) forms the two products, and near its hyperplane loses about
            ``eps·e^{a+|d|}/4`` in float32 (``a`` the scaled radius of ``x``). ``"combined"`` regroups
            ``A`` so that the offset no longer multiplies the error, at the cost of one
            (batch, out_dim, in_dim) array of differences; the float32 conformal factor still makes
            its error grow as ``e^a``. Feed far points to a hyperboloid or PV head instead.

        Returns
        -------
        Array, shape (batch, out_dim)
            The scores.
        """
        _check_mlr_score_form(score_form)
        return _compute_mlr_pp(self._cast(x), self._cast(z), self._cast(r), self._cast_c(c), eps, score_form)

    def _compute_mlr_pp_tangent(
        self,
        v: Float[Array, "batch in_dim"],
        z: Float[Array, "out_dim in_dim"],
        r: Float[Array, "out_dim 1"],
        c: ScalarCurvature,
        *,
        eps: float = 1e-15,
        score_form: str = "direct",
    ) -> Float[Array, "batch out_dim"]:
        """``compute_mlr_pp(expmap_0(v), z, r, c)`` from the tangent vector ``v``, without the ball point.

        Private: the tangent-input path of the HNN++ layers. ``score_form`` (static; any other value
        raises ``ValueError``) selects ``_compute_mlr_pp_tangent`` (``"direct"``) or
        ``_compute_mlr_pp_tangent_combined`` (``"combined"``). Since no ball point is read, the
        combined form's error is that of the stored inputs, about ``eps·e^T`` with ``T = 2√c‖v‖``,
        whatever the offset.
        """
        _check_mlr_score_form(score_form)
        args = (self._cast(v), self._cast(z), self._cast(r), self._cast_c(c), eps)
        if score_form == "combined":
            return _compute_mlr_pp_tangent_combined(*args)
        return _compute_mlr_pp_tangent(*args)

    def beta_concat(self, points: Float[Array, "M n_i"], c: ScalarCurvature) -> Float[Array, "n"]:
        """Beta-concatenation of M equal-dimensional Poincaré ball points."""
        return _beta_concat(self._cast(points), self._cast_c(c))

    def busemann(self, x: Float[Array, "dim"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Busemann function ``B^v(x) = log(‖v - √c·x‖²/(1 - c‖x‖²))/√c`` (Chen et al. 2026, Eq. 3).

        The point-to-horosphere coordinate of ``x`` for the ideal direction ``v``. ``v`` must be a
        unit vector, which is not normalized here, or the zero vector, which gives
        ``log(cosh a)/√c`` with ``a = √c·d(0, x)``. ``B^v(0) = 0``, and the value matches
        ``Hyperboloid.busemann`` under the isometry. Single point to scalar; ``jax.vmap`` over points
        and directions.
        """
        return _busemann(self._cast(x), self._cast(v), self._cast_c(c))

    def _busemann_tangent(self, v: Float[Array, "dim"], omega: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """``busemann(expmap_0(v), omega, c)`` from the tangent vector ``v``, without the ball point.

        Private: the tangent-input path of the Busemann layers (see ``_busemann_tangent``).
        ``omega`` must be a unit direction or the zero vector.
        """
        return _busemann_tangent(self._cast(v), self._cast(omega), self._cast_c(c))
