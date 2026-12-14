"""Poincaré Ball manifold - class-based API with dtype control.

Provides a Poincare class for manifold operations with automatic dtype casting.
All operations work on single points with shape (dim,). Use jax.vmap for batching.

Convention: ||x||^2 < 1/c with c > 0 and sectional curvature -c.

JIT Compilation & Batching
---------------------------
Create a Poincare instance with desired dtype, then use its methods:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>>
    >>> # Create manifold with float32 (default) or float64
    >>> manifold = Poincare(dtype=jnp.float32)
    >>>
    >>> # Single point operations
    >>> x = jnp.array([0.1, 0.2])
    >>> y = jnp.array([0.3, 0.4])
    >>> distance = manifold.dist(x, y, 1.0)
    >>>
    >>> # Batch operations with vmap
    >>> x_batch = jnp.array([[0.1, 0.2], [0.15, 0.25]])  # (batch, dim)
    >>> y_batch = jnp.array([[0.3, 0.4], [0.35, 0.45]])
    >>> dist_batched = jax.vmap(manifold.dist, in_axes=(0, 0, None))
    >>> distances = dist_batched(x_batch, y_batch, 1.0)
    >>>
    >>> # JIT compilation
    >>> dist_jit = jax.jit(manifold.dist)
    >>> distance = dist_jit(x, y, 1.0)

The distance is the arcsinh form 2·arcsinh(√c||x - y||/√(B_x·B_y))/√c with B_x = 1 - c||x||².

Note: Keep curvature parameter 'c' dynamic to support learnable curvature.

Numerical Precision and Float32 Limitations
-------------------------------------------
Operations involving points near the boundary (||x|| ≈ 1/√c) can suffer from
numerical instability, especially with float32. The conformal factor λ(x) = 2/(1-c||x||²)
grows exponentially as points approach the boundary:

- At d(0,x) ≈ 5: λ(x) ≈ 100
- At d(0,x) ≈ 7: λ(x) ≈ 1,000
- At d(0,x) ≈ 10: λ(x) ≈ 10,000+

Float32 (~7 significant digits) loses precision in operations like:
- logmap/tangent_norm: scale by 1 - c||x||² = 2/λ(x), then by λ(x)
- expmap: multiplies by large λ(x) values
- addition: combines terms with vastly different scales

For numerical accuracy with large distances or near-boundary points:
- Use Poincare(dtype=jnp.float64)
- Far pairs: dist, logmap and ptransp stay accurate up to the ball
  chart's ceiling, scaled radius √c·d(0,x) ≈ 12.6 per point in float32 (27.7 in float64) at
  c = 1. What is left is the rounding of 1 - c||x||², eps/(1 - c||x||²) relative (ptransp up to
  1.7 times that). Two float32 points at scaled radius 7.2 on opposite sides (true √c·d = 14.4,
  c = 1) give 14.400112.
- Consider projection after operations to maintain manifold constraints
"""

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import (
    MIN_NORM,
    _arsinhc,
    _artanhc,
    _cosh_sqrt,
    _origin_far_c,
    _origin_series_mask,
    _pow2_divisor,
    _safe_sq_norm_and_norm,
    _scalar_mul_ratio,
    _sinhc,
    _tanhc,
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
    _boundary_divisor_floor,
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
    # r ⊗ x = tanh(r·artanh(z))/z · x with z = √c‖x‖. Near x = 0 the factor is evaluated as the
    # smooth function r·_artanhc(z²)·_tanhc(r²·z²·_artanhc(z²)²) of r and the polynomial
    # z² = c‖x‖² (`_scalar_mul_ratio`), so every derivative in x, r and c is finite and right at
    # x = 0 and at r = 0. The floored spelling z = √c·max(‖x‖, MIN_NORM) gave NaN mixed and second
    # c-derivatives at x = 0 in float32, and wrong x-Hessians at ‖x‖ ~ 1e-8.
    # Past the series seam (z² ≥ 1/16) the factor is the closed form below, the floored spelling's own
    # formula, so it equals that spelling to rounding. One plain sum of squares: `x` is a **ball point** (or a difference
    # of two), so `sum(x**2) <= 4/c` and the max-scaled `safe_norm` would pay a second reduction for an
    # overflow that cannot happen. The root's arguments, ‖x‖² and c, are set to 1 where the series is
    # selected (`_origin_far_c`), so the closed form never differentiates `sqrt` at 0, ‖x‖ = 0 or c = 0.
    # `axis=-1, keepdims=True` rather than the whole-array reduction: for the single point this
    # function is contracted for it is the same value in a shape-(1,) box (bit-identical, same
    # kernel), but it makes the factor a *per-row* scale for the (B, dim) inputs callers pass
    # anyway, instead of one whole-array Frobenius norm.
    x_sq = jnp.sum(x**2, axis=-1, keepdims=True)
    z_sq = c * x_sq
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq), jnp.ones_like(x_sq), x_sq))

    # `tanh` is the math_utils wrapper (matching _expmap_0; _expmap forms no tanh), not XLA's kernel: more
    # accurate in float32, and its ±(1 - 10·eps) output clip pairs with `atanh`'s own domain guard
    # so a round trip through the two cannot reach the pole. The trailing _proj still bounds the
    # result, so the clip is at worst redundant here.
    def closed_form(r_, z_):
        return tanh(r_ * atanh(z_)) / z_

    ratio = _scalar_mul_ratio(r, z_sq, z, ratio=_tanhc, inverse_ratio=_artanhc, closed_form=closed_form)
    res = ratio * x
    res = _proj(res, c)
    return res


def _embed_spatial_0(v_spatial: Float[Array, "... n"]) -> Float[Array, "... n"]:
    """Identity embedding for the Poincaré ball: no time coord to prepend.

    Kept for API parity with Hyperboloid/ProperVelocity so the gyro-normalization
    layers can treat every manifold uniformly (the bias-lift step). On the ball a
    tangent-at-origin vector *is* the spatial vector, so this is the identity.
    """
    return v_spatial


# Distance implementations
def _dist_mobius_direct(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance in the ``arcsinh`` form ``2·arcsinh(√t)/√c``.

    The Möbius form is ``2·atanh(u)/√c`` with ``u = √c‖x - y‖/√D₋`` and
    ``D₋ = 1 - 2c⟨x,y⟩ + c²‖x‖²‖y‖²``. Writing ``B_x = 1 - c‖x‖²`` (``= 2/λ_x``), the identity
    ``D₋ = B_x·B_y + c‖x - y‖²`` gives ``1 - u² = B_x·B_y/D₋``, and ``atanh(u) = arcsinh(u/√(1 - u²))``
    turns the distance into::

        √t = √c‖x - y‖ / √(B_x·B_y),   d(x, y) = 2·arcsinh(√t)/√c

    The metric-tensor integral gives ``acosh(1 + 2t)/√c`` with the same
    ``t = c‖x - y‖²/((1 - c‖x‖²)(1 - c‖y‖²))``, and the half-angle identity
    ``acosh(1 + 2t) = 2·arcsinh(√t)`` lands on the same expression, so this body is that distance too.
    Each literal spelling had its own defect. The ``atanh`` one saturated for far pairs, where ``u → 1``
    and the float32 domain clip at ``1 - 10·eps`` took over: two points on opposite sides at scaled
    radius 7.2 each (true ``√c·d = 14.4``, c = 1) came back 14.333 with an exactly zero gradient, and
    at 9 each (true 18.0) still 14.333 — both pairs well inside the float32 chart. The ``acosh`` one
    put the whole separation into a perturbation of a leading 1: ``math_utils.acosh``'s ``1 + 10·eps``
    domain clamp pinned every pair with ``t < 5·eps`` to a constant floor with a zero gradient (in
    float32 closer than ``sqrt(5·eps/c)·(1 - c·r²)`` for two points at radius ``r``, 7.7e-4/√c at
    the origin). ``arcsinh`` has no domain to clip and a derivative bounded by 1: the far float32
    pairs now give 14.40011 and 17.99972 (float64 of the same inputs: 14.40006, 17.99968) with
    gradients within 2.8e-5 and 2.3e-5 relative. What is left is the chart's own floor, the float32
    rounding of ``B_x``, ``B_y`` (``eps/B`` relative).

    It is also the cheaper body: three reductions (``‖x - y‖²``, ``‖x‖²``, ``‖y‖²``) where the
    factored ``D₋`` took five with a traced ``c`` (its ``‖x‖²``, ``‖y‖²`` and both chord/sum
    reductions of ``_mobius_denominator``) and the metric-tensor body four (``safe_norm``'s max-scaling
    pass, which a difference of two ball points does not need), plus a second rounding of each
    ``B`` taken as ``2/λ``.
    """
    sqrt_c = jnp.sqrt(c)
    # `safe_sqrt`, not `safe_norm`: the argument is a **ball point** (or a difference of two),
    # so `sum(.**2) <= 4/c` and the max-scaling `safe_norm` pays a second reduction for is
    # unreachable here. `safe_sqrt`'s double-`where` supplies the same finite (zero) derivative
    # at 0 that the old `+ MIN_NORM**2` did, without its 1e-15 floor on the value.
    # This is a numerator, not a divisor, so no floor is needed: the old `+ MIN_NORM**2` was purely
    # the sqrt-gradient guard and it cost a 1e-15 floor on every genuinely small separation.
    # `dist(x, x)` is therefore an exact 0 with an exactly-zero gradient.
    num = safe_sqrt(jnp.sum((y - x) ** 2))
    # B_x, B_y floored below the cap's rounding band (`_boundary_divisor_floor`), so an unprojected
    # point outside the ball cannot drive the divisor to 0 while a capped one keeps its gradient.
    # The analytic minimum `_boundary_floor` sat inside that band and bound for 11-76 % (mean 39 %;
    # float32 and float64, c in {0.1, 0.3, 1, 2.5}) of the capped points, zeroing the dominant
    # 2c·x/B_x term of their gradient.
    # Taken directly rather than as `2/λ`, which would round twice.
    floor_b = _boundary_divisor_floor(x, c)
    one_minus_cx = floor_at(1.0 - c * jnp.dot(x, x, precision=MATMUL_PRECISION), floor_b)
    one_minus_cy = floor_at(1.0 - c * jnp.dot(y, y, precision=MATMUL_PRECISION), floor_b)
    sqrt_t = sqrt_c * num / jnp.sqrt(one_minus_cx * one_minus_cy)
    return 2.0 * asinh(sqrt_t) / sqrt_c


def _dist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Compute geodesic distance between Poincaré ball points (:func:`_dist_mobius_direct`).

    Args:
        x: Poincaré ball point, shape (dim,)
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Geodesic distance d(x, y), scalar

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    return _dist_mobius_direct(x, y, c)


def _dist_0_mobius(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Möbius distance from origin, ``2·atanh(√c‖x‖)/√c``."""
    sqrt_c = jnp.sqrt(c)
    # `safe_sqrt`, not `safe_norm`: the argument is a **ball point** (or a difference of two),
    # so `sum(.**2) <= 4/c` and the max-scaling `safe_norm` pays a second reduction for is
    # unreachable here. `safe_sqrt`'s double-`where` supplies the same finite (zero) derivative
    # at 0 that the old `+ MIN_NORM**2` did, without its 1e-15 floor on the value.
    # The old `+ MIN_NORM**2` put a hard floor of 1e-15 on the radius, so d_0 of a float32 point at
    # radius 1e-15 came back 40 % too large and every radius below that collapsed onto one value.
    x_norm = safe_sqrt(jnp.sum(x**2))
    dist_c = atanh(sqrt_c * x_norm)
    return 2 * dist_c / sqrt_c


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Compute geodesic distance from Poincaré ball origin (:func:`_dist_0_mobius`).

    Args:
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Geodesic distance d(0, x), scalar

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    return _dist_0_mobius(x, c)


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map: map tangent vector v at point x to manifold.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Point exp_x(v), shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    # `x ⊕ tanh(θ/2)·v̂/√c` without forming the ball point of the step (`_gyrovector_core._expmap_polar`).
    # The form before 1.7.0 built that point and added it with `_addition`: its gap `1 - tanh(θ/2)` is not
    # representable once e^{-θ} falls below a few eps, and the `tanh` wrapper's clip at 1 - 10·eps made long
    # inward steps saturate from θ ≈ 14.3 (float32) / 34.4 (float64); float32, radius 10, inward step 18
    # returned radius 4.34 for 8.0. Its normalised direction and floored norm also gave NaN or wrong second
    # derivatives at v = 0 and tiny v, which the series region of the new body removes.
    return _expmap_polar(v, x, c, positive_c=True)


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map from origin: map tangent vector v at origin to manifold.

    Args:
        v: Tangent vector at origin, shape (dim,)
        c: Curvature (positive)

    Returns:
        Point exp_0(v), shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    # exp_0(v) = _tanhc(c‖v‖²)·v with _tanhc(z²) = tanh(z)/z (`math_utils._tanhc`): a smooth function
    # of the polynomial z² = c·‖v‖², so every derivative in v and c is finite and right at v = 0
    # (the floored-norm spelling `tanh(z)/z, z = √c·max(‖v‖, MIN_NORM)` gave NaN mixed and second
    # c-derivatives there in float32, and wrong v-Hessians at ‖v‖ ~ 1e-8).
    # The closed form, used from z² = 1/16 up, takes its root from `safe_norm`, not from z²: `v` is
    # a *tangent* vector of unbounded magnitude, and `sum(v**2)` overflows float32 above
    # coordinate 1.8e19 while the max-scaled norm does not (so a huge `v` still lands on the cap,
    # not at the origin). The two-pass form is not free: in isolation the max-scaled `safe_norm`
    # costs about 1.2-1.35x the one-pass `safe_sqrt(sum(v**2))` (forward, float32, measured on an
    # A100 with jax 0.9.1; no controlled H100 A/B of this site exists), and at most ~1 % inside a
    # training step for this site. It stays because the full-range guarantee is worth a second
    # reduction here, unlike the ball-point sites. `[..., None]` keeps the per-row scalars
    # broadcastable against the `(..., dim)` operand (see _gyrovector_core._proj).
    v_sq, v_norm = _safe_sq_norm_and_norm(v)
    z_sq = c * v_sq[..., None]
    # c is set to 1 where the series is selected (`_origin_far_c`): √c's derivative at c = 0 would
    # reach the c-gradient as 0·inf = NaN through the unselected closed form and its cap.
    c_far = _origin_far_c(z_sq, c)
    sqrt_c = jnp.sqrt(c_far)
    z = sqrt_c * v_norm[..., None]
    # Boundary clamp applied to the *scalar* instead of via _proj on the (dim,) result: the closed
    # form is min(tanh(z), √c·max_norm)/z, so ‖res‖ ≤ max_norm — exactly _proj's postcondition —
    # while a trailing _proj(res, c) would re-reduce ‖res‖ over the op's own output, i.e. one extra
    # XLA reduction kernel over (B, dim)-sized data under jit(vmap). The cap only binds far above
    # the series seam (tanh(1/4) = 0.245). `tanh` is the clamped wrapper (input clip at
    # ±0.5·log(2/eps), output clip at 1 - 10·eps). At every c that output bound sits *above*
    # √c·max_norm = 1 - eps**0.75 (the margin is relative: 54 eps in float32, 8192 eps in float64),
    # so the cap is what binds.
    # _max_norm takes `z` only for its dtype — the dtype the removed _proj would have seen on `res`.
    # Above the seam it is the floored spelling's closed form, equal to it to rounding.
    res = _tanhc(z_sq, z, cap=sqrt_c * _max_norm(z, c_far)) * v
    return res


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Retraction: first-order approximation of exponential map.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Point retr_x(v) ≈ exp_x(v), shape (dim,)

    References:
        Bécigneul & Ganea. "Riemannian adaptive optimization." ICLR 2019.
    """
    res = x + v
    res = _proj(res, c)
    return res


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map: map point y to tangent space at point x.

    Args:
        y: Poincaré ball point, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Tangent vector log_x(y), shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    # Three reductions, ‖y - x‖², ‖x‖², ‖y‖², and no normalised direction:
    #
    #   log_x(y) = arsinhc(u²)·√(B_x/(B_y·D₋))·(B_x·(y - x) - c‖y - x‖²·x),
    #   u² = c‖y - x‖²/(B_x·B_y),  D₋ = B_x·B_y + c‖y - x‖²,  B = 1 - c‖·‖².
    #
    # The bracket is the numerator of (-x) ⊕ y in `_addition`'s grouping (A - B = c‖y - x‖² exactly), and
    # D₋ its denominator (`_mobius_denominator`'s c > 0 form). √c‖(-x) ⊕ y‖ = √(c‖y - x‖²/D₋), and artanh of
    # that is asinh(u), `dist`'s argument (cancellation-free for far pairs, where the artanh form hit
    # its float32 domain clip). `arsinhc` (`math_utils._arsinhc`) is asinh(u)/u as a smooth function of the
    # squared u², rational in (x, y, c), so every derivative is finite and right at y = x. The form before
    # 1.7.0 normalised (-x) ⊕ y by a floored norm: same values, but NaN (float32) or wrong second derivatives
    # at ‖y - x‖ of 1e-15 to 1e-8, and about twice the cost (`_addition`'s reductions and clamp on top).
    # B_x and B_y are floored below the cap's rounding band as in `_dist_mobius_direct`
    # (see `_boundary_divisor_floor`); D₋ is then at least that floor squared.
    c = jnp.asarray(c, dtype=x.dtype)  # the points' dtype decides, also for a Python or float64 c
    diff_D = y - x
    diff_sq = jnp.sum(diff_D * diff_D)
    x_sq = jnp.dot(x, x, precision=MATMUL_PRECISION)
    y_sq = jnp.dot(y, y, precision=MATMUL_PRECISION)
    floor_b = _boundary_divisor_floor(x, c)
    gap_x = floor_at(1.0 - c * x_sq, floor_b)
    gap_y = floor_at(1.0 - c * y_sq, floor_b)
    gap_prod = gap_x * gap_y
    c_diff_sq = c * diff_sq
    denom = gap_prod + c_diff_sq  # D₋, both terms non-negative
    scale = _arsinhc(c_diff_sq / gap_prod) * jnp.sqrt(gap_x / (gap_y * denom))
    return scale * (gap_x * diff_D - c_diff_sq * x)


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map from origin: map point y to tangent space at origin.

    Args:
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Tangent vector log_0(y), shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    # log_0(y) = _artanhc(c‖y‖²)·y with _artanhc(z²) = artanh(z)/z (`math_utils._artanhc`), a smooth
    # function of the polynomial z² = c‖y‖², so every derivative in y and c is finite and right at
    # y = 0 (see _expmap_0). One plain sum of squares: `y` is a ball point (`sum(y**2) <= 1/c`), so
    # the max-scaled `safe_norm` would pay a second reduction for an overflow that cannot happen.
    # The closed form's root √c·√‖y‖² is the spelling this replaced, so past the series seam the
    # value equals it to rounding; its `sqrt` arguments are set to 1 where the series is selected.
    # `axis=-1, keepdims=True` keeps the factor per-row and broadcastable against `y`; see _scalar_mul.
    y_sq = jnp.sum(y**2, axis=-1, keepdims=True)
    z_sq = c * y_sq
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq), jnp.ones_like(y_sq), y_sq))
    res = _artanhc(z_sq, z) * y
    return res


def _ptransp(
    v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Parallel transport tangent vector v from point x to point y.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Parallel transported tangent vector, shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    lambda_x = _conformal_factor(x, c)
    lambda_y = _conformal_factor(y, c)
    return _gyration(y, -x, v, c) * (lambda_x / lambda_y)


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Parallel transport tangent vector v from origin to point y.

    Args:
        v: Tangent vector at origin, shape (dim,)
        y: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Parallel transported tangent vector, shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    lambda_y = _conformal_factor(y, c)
    conformal_frac = 2 / lambda_y
    return conformal_frac * v


def _tangent_inner(
    u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, ""]:
    """Compute inner product of tangent vectors u and v at point x.

    Args:
        u: Tangent vector at x, shape (dim,)
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Riemannian inner product <u, v>_x, scalar

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    lambda_x = _conformal_factor(x, c)
    return lambda_x**2 * jnp.dot(u, v, precision=MATMUL_PRECISION)


def _tangent_norm(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Compute norm of tangent vector v at point x.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Riemannian norm ||v||_x, scalar

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    lambda_x = _conformal_factor(x, c)
    # `safe_norm`: exact 0 with an exactly-zero VJP at v = 0 (a bare jnp.linalg.norm has VJP
    # 0/0 = NaN there). Returned, not divided by, so no floor — ‖0‖_x is exactly 0. Kept on the
    # two-pass form: nothing measured slower here, so the full-range guarantee costs nothing.
    return lambda_x * safe_norm(v)


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Convert Euclidean gradient to Riemannian gradient.

    Args:
        grad: Euclidean gradient, shape (dim,)
        x: Poincaré ball point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Riemannian gradient, shape (dim,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    lambda_x = _conformal_factor(x, c)
    return grad / (lambda_x**2)


def _tangent_proj(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Project vector v onto tangent space at point x.

    In Poincaré ball, tangent space equals ambient space (identity).

    Args:
        v: Vector to project, shape (dim,)
        x: Poincaré ball point (ignored), shape (dim,)
        c: Curvature (ignored, kept for consistency)

    Returns:
        Projected vector v (unchanged), shape (dim,)
    """
    return v


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Check if point x lies in Poincaré ball.

    The constraint is tested in its dimensionless form ``c‖x‖² < 1`` rather than as
    ``‖x‖² < 1/c``, so one tolerance means the same thing at every curvature (``1/c`` spans
    orders of magnitude; the residual ``c‖x‖² - 1`` does not).

    Args:
        x: Point to check, shape (dim,)
        c: Curvature (positive)
        atol: Absolute tolerance on the dimensionless residual ``c‖x‖² - 1``. ``None``
            resolves to :func:`~hyperbolix.manifolds._base.default_atol` for ``x.dtype``.

    Returns:
        True if ``c‖x‖² < 1 + atol``

    Notes:
        The slack is what makes the check agree with ``_proj``: projection clamps the norm to
        ``(1 - eps**0.75)/√c``, and re-squaring that in float32 can land a hair above ``1/c``.
        A point genuinely outside the ball misses by far more than ``atol``.
    """
    x_sqnorm = jnp.dot(x, x, precision=MATMUL_PRECISION)
    tol = default_atol(x.dtype) if atol is None else atol
    return c * x_sqnorm < 1.0 + tol


def _is_in_tangent_space(
    v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
) -> Array:
    """Check if vector v lies in tangent space at point x.

    The ball is an open subset of R^d, so its tangent space at every point is all of R^d and
    the only thing to check is that ``v`` is finite. (This used to return the constant ``True``,
    which accepted NaN and Inf — the same defect fixed for ``Euclidean.is_in_manifold``.)

    Args:
        v: Vector to check, shape (dim,)
        x: Poincaré ball point (ignored — the tangent space does not depend on it), shape (dim,)
        c: Curvature (ignored, kept for consistency)
        atol: Accepted for signature uniformity across manifolds; a finiteness test has no
            tolerance to slacken, so it is unused.

    Returns:
        True iff every entry of v is finite.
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
    """Compute HNN++ multinomial linear regression on the Poincare ball.

    Args:
        x: Poincare ball point(s), shape (batch, in_dim)
        z: Hyperplane tangent normals at origin, shape (out_dim, in_dim)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        eps: Floor on ‖z‖ when normalizing z (avoids division by zero)
        score_form: Static: ``"direct"`` (default) is the code below, ``"combined"`` is
            :func:`_mlr_pp_combined_argument`. See :meth:`Poincare.compute_mlr_pp`.

    Returns:
        MLR scores, shape (batch, out_dim)

    References:
        Shimizu et al. "Hyperbolic neural networks++." ICLR 2021, arXiv:2006.08210.
    """
    _check_mlr_score_form(score_form)
    sqrt_c = jnp.sqrt(c)
    sqrt_c2r_1P = 2 * sqrt_c * r.T  # (1, P) — r is (P, 1), .T broadcasts

    # `safe_norm` + `floor_at`: `z_norm_P1` is a divisor below (`z / z_norm_P1`), so the floor at
    # `eps` is the deliberate part; the max-scaling removes the old spelling's float32
    # overflow and its 1e-15 floor on small hyperplane normals. Mirrors
    # `poincare_regression._compute_mlr`'s `floor_at(safe_norm(a)[:, None], eps)`.
    z_norm_P1 = floor_at(safe_norm(z)[:, None], eps)  # (P, 1)

    # Conformal factor lam(x) = 2 / (1 - c||x||²) per HNN++ Eq. 26 (boundary-clamped).
    # NOTE: van Spengler's poincare-resnet repo has 2*(1 - c||x||²) here — a
    # transcription bug the same author fixed in hypll. Do not "restore" it.
    lam_B1 = _conformal_factor_batch(x, c)  # (B, 1)

    # Pinned HIGHEST: the MLR logits are a decision quantity, and this dot enters the asinh
    # argument as a difference of a radial and an angular term. Measured f32-vs-f64 relative
    # error of compute_mlr_pp on an A100: 3.8e-5 … 1.4e-4 under TF32, 6.0e-8 … 2.2e-7 here.
    z_unitx_BP = jnp.einsum("bi,oi->bo", x, z / z_norm_P1, precision=MATMUL_PRECISION)  # (B, P)
    if score_form == "combined":
        asinh_arg_BP = _mlr_pp_combined_argument(x, z, z_norm_P1, lam_B1, z_unitx_BP, sqrt_c, sqrt_c2r_1P, eps)
        return 2 * z_norm_P1.T * (asinh(asinh_arg_BP) / sqrt_c)  # (B, P)
    asinh_arg_BP = sqrt_c * lam_B1 * z_unitx_BP * cosh(sqrt_c2r_1P) - (lam_B1 - 1) * sinh(sqrt_c2r_1P)  # (B, P)

    # No clamp on the asinh argument — same reason as in `manifolds/hyperboloid._compute_mlr`;
    # see there. λ(x) puts this argument past the old float32 bound sooner than the hyperboloid
    # one does: λ ≈ 75 already at geodesic radius 5, c = 1.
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

    Dimension key:
        B: batch    P: hyperplanes (out_dim)    D: dim

    The direct form evaluates ``A = Q·cosh(d) - (λ - 1)·sinh(d)`` with ``Q = √c·λ·⟨x, ẑ⟩``,
    ``ẑ = z/‖z‖``, the scaled offset ``d = 2√c·r`` and ``λ = 2/(1 - c‖x‖²)``. It is the hyperboloid
    argument of the same point: with ``u = √c·‖x‖ = tanh(a/2)`` (``a`` the scaled radius),
    ``λ - 1 = cosh a`` and ``λ·u = sinh a``. The chart-independent core in ``_mlr_common`` evaluates
    it as ``e^{-|d|}·Q - sinh(d)·w`` with ``w = (λ - 1) - s·Q`` (``s = sign(d)``, ``+1`` at 0) in
    chord form, fed

        sum = λ - 1,    gap = λ·(1 - u)²/2,    radial = λ·u,    x̂ = x/‖x‖,

    which holds because ``λ - 1 - λ·u = λ·(1 - u)²/2`` exactly when ``λ = 2/(1 - u²)``. So

        w = (λ/2)·((1 - u)² + u·(‖x̂ - s·ẑ‖² + deficit)),

    and both terms of ``A`` carry the same computed ``λ``, whose rounding then scales ``A`` instead
    of being amplified by the cancellation.

    Guards, each on a finite input, as in the hyperboloid combined form: ``‖z‖`` is floored at
    ``eps`` as in the direct form, and the deficit ``1 - ‖ẑ‖²`` is added to the chord of a row below
    that floor (``ẑ = z/eps``, short); ``|d|`` is ``s·d``; and rows with ``u ≤ _MLR_PP_NEAR_ORIGIN``
    take ``w = (λ - 1) - s·Q`` as written, through a ``where`` whose unselected chord branch is fed
    ``‖x‖ = 1/√c`` (``u = 1``) and ``x̂ = 0``. The two chord terms each have a kink at ``x = 0`` and
    only their sum is smooth, so without that switch the second derivatives at the origin would be
    wrong.

    Domain: ``λ`` is ``_conformal_factor_batch``'s, the direct form's. Its floor on ``1 - c‖x‖²`` is
    inactive for every point ``proj`` leaves unchanged (half the cap margin below it), so inside the
    projected ball the form has the direct form's value and, since ``λ``, ``u`` and ``x̂`` are all
    functions of ``x`` and ``c`` with no constraint between them, its derivatives in ``x``, ``z``,
    ``r`` and ``c``. For a point outside the ball (``u ≥ 1``, never projected) the floor binds, the
    identity above fails, and the two forms return different finite numbers, neither of them a
    distance. A non-finite ``x`` gives a non-finite argument (``x̂ = inf/inf``).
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
    ``|x| ≈ 87.8`` in float32 and their gradient dies there). Both branches are finite everywhere, so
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
    """``sqrt(Ã² + e^{-2m})``, the scaled ``sqrt(1 + A²)``: shared by :func:`_scaled_asinh` and its JVP rule."""
    return jnp.sqrt(arg * arg + e_neg2m)


@jax.custom_jvp
def _scaled_asinh(arg: Array, m: Array, e_neg2m: Array, em1: Array) -> Array:
    """``asinh(e^m·Ã)`` from ``Ã = arg``, ``m >= 0``, ``e_neg2m = e^{-2m}`` (plus ``tiny``) and ``em1 = e^{-2m} - 1``.

    Value: ``sign(Ã)·(m + log1p(|Ã| + (Ã² + em1)/(1 + hyp)))`` with ``hyp = sqrt(Ã² + e^{-2m})``, the second
    line of the identity in :func:`_compute_mlr_pp_tangent`; for ``m = 0`` this is ``jnp.arcsinh``'s own
    expansion. ``sign`` is a ``where`` (+1 at ``Ã = 0``), and the log1p argument is floored one ulp above -1.
    It rounds to -1 once ``|Ã| + hyp`` falls below half a rounding step, that is for ``|Ã| ≲ e^{-m}`` at
    ``m > 16.6`` (float32) or ``36.7`` (float64); the value is then the floor's ``m + log(epsneg)``, not
    ``asinh(A)``. A computed ``Ã`` carries rounding of about ``eps``, so ``A`` is unknown to more than 1 there
    anyway; an exactly zero ``Ã`` (an input exactly on the hyperplane, that far past the seam) returns the
    same floor value instead of 0.

    Derivative (the JVP rule below): ``(dÃ + Ã·dm)/hyp``, the exact total derivative of ``asinh(e^m·Ã)``
    (``dA/sqrt(1 + A²)`` with ``A = e^m·Ã``, both sides divided by ``e^m``), with ``Ã/hyp`` spelled
    ``sign·(1 - q)``, ``q = e^{-2m}/(hyp·(hyp + |Ã|))``. The tangents of ``e_neg2m`` and ``em1`` are dropped:
    they are functions of ``m``, whose whole dependence the ``dm`` term already carries. The rule is therefore
    exact only for consistent arguments, which every caller passes. ``hyp`` and ``q`` are taken from the
    primals, so differentiating the rule again (second derivatives) goes through ``e_neg2m``'s own derivative
    ``-2·e^{-2m}·dm``, which the caller's ``exp(-2m)`` supplies. The value inside the rule is this function
    again, so every order of derivative of the value comes from this rule, and it is the derivative of
    ``asinh(e^m·Ã)`` (at the floored values above too, where it is therefore not the derivative of the
    returned value). At an exactly zero ``Ã`` the second derivatives are finite in forward-over-reverse and
    forward-over-forward mode, and correct while ``e^{-2m}`` stays well above ``tiny`` (``m ≲ 40`` in
    float32); reverse-over-reverse (``grad(grad)``) returns ``inf`` or NaN there once ``1/hyp³ = e^{3m}``
    overflows (``m > 29.6`` in float32, ``236.6`` in float64), because the transposed ``dÃ/hyp`` forms
    ``1/hyp³`` before it multiplies by ``Ã = 0``; in :func:`_compute_mlr_pp_tangent`, whose ``dÃ`` carries a
    factor of about ``e^{seam}/2``, from ``m ≈ 24`` (float32) and ``232`` (float64). One ``log1p`` per element and
    no derivative through the ``log1p`` argument, whose ``1 + (...)`` cancels where ``m > 0`` and
    ``|Ã| ≲ e^{-m}``.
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
    # (dÃ + Ã·dm)/hyp with the dm coefficient Ã/hyp spelled sign·(1 - q), q = e^{-2m}/(hyp·(hyp + |Ã|))
    # (from hyp² - Ã² = e^{-2m}). Differentiated again, sign·(1 - q) gives -sign·dq, computed to relative
    # accuracy; Ã/hyp gives dÃ/hyp - Ã²·dÃ/hyp³, two terms that cancel at large |Ã| (measured: the mixed
    # d²/dv dr past the seam then lost up to ~2 float32 rounding steps of the gradient). q is formed from
    # the primals only, so the linearized map never divides a cotangent by hyp twice (which overflowed
    # float32 at an exactly zero Ã once e^{-2m} underflowed to `tiny`). Two divisions rather than one by
    # hyp·(hyp + |Ã|): q's own derivative then squares hyp, not hyp², so it stays finite at Ã = 0 down to
    # e^{-2m} ≈ the dtype's smallest normal (float64 at m = 180 underflowed hyp⁴ to 0).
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
    """:func:`_compute_mlr_pp` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v`` itself.

    With ``t = √c‖v‖`` the point ``x`` sits at scaled radius ``T = 2t``, and both conformal-factor
    terms of the HNN++ argument are closed-form in ``t``::

        λ_x·√c·⟨x, ẑ⟩ = sinh(2t)·⟨v, ẑ⟩/‖v‖,        λ_x - 1 = cosh(2t)

    so the ball point is never formed. That route read ``λ_x = 2/(1 - c‖x‖²)`` back off the stored
    point, a relative error ≈ ``eps·e^{2t}/4``, and in float32 its lift stopped at the ball's
    ceiling ``t ≈ 6.32`` (c = 1), past which the scores were constant with a zero radial gradient.
    Measured through ``PoincarePPMLR`` (float32 vs float64 on the same inputs, relative
    to the largest entry, c ∈ {0.3, 1}): at t = 6 scores 1.1e-3 → 8.4e-7 and input gradients
    1.4e-3 → 1.3e-5; at t = 8 2.0e-1 → 1.5e-6 and 3.8e-1 → 2.8e-5. What remains is bounded above by
    one float32 rounding of ``⟨v, ẑ⟩``, amplified by ≈ ``e^{2t}/2`` in a cell near its hyperplane —
    the point-representation floor, which the ball route shared. The bound is loose: 1.3e-2 in the
    worst cell at t = 8 (c = 1, 20 seeds), where 8.5e-4 was measured.

    **Large arguments.** The argument ``A = sinh(T)·cosθ·cosh(d) - cosh(T)·sinh(d)`` (``d = 2√c·r``)
    grows like ``e^{T + |d|}/4``. A tangent input is unbounded, and at default init a 512-wide
    N(0, 1) input to ``PoincarePPLinear`` already reaches ``T ≈ 64``: evaluated directly, the
    float32 ``sinh``/``cosh`` clip at 87.8 froze the radial gradient and their product overflowed
    once ``T + |d| ≳ 89``. Here each factor above the seam ``_MLR_PP_LOG_SEAM = 20`` is carried as
    ``e^{-m}·sinh``/``e^{-m}·cosh`` (:func:`_scaled_sinh_cosh`), so the computed ``Ã = e^{-m}·A`` is
    finite, with ``m = m_T + m_d`` the removed exponents, and every element takes one formula,
    exact for any ``m >= 0``::

        asinh(A) = sign(Ã)·(m + log(|Ã| + sqrt(Ã² + e^{-2m})))
                 = sign(Ã)·(m + log1p(|Ã| + (Ã² + (e^{-2m} - 1))/(1 + sqrt(Ã² + e^{-2m})))).

    Where ``m = 0`` (``T <= 20`` and ``|d| <= 20``) ``Ã`` is the direct formula's argument bit for
    bit and the second line is ``jnp.arcsinh``'s own expansion term for term. There is no regime
    branch over rows, so rows never couple and nothing changes under ``vmap``. The Jacobian at
    ``v = 0`` stays ``4·z`` for every ``r``, and the second derivatives are exact there and at small
    ``‖v‖``, where ``sinh(T)/‖v‖`` and ``cosh(T)`` are taken from their series in ``T²`` (``T < 1/4``;
    see the code).

    Args:
        v: Tangent vector(s) at the origin, shape (batch, in_dim)
        z: Hyperplane tangent normals at origin, shape (out_dim, in_dim)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        eps: Floor on ‖z‖ when normalizing z (avoids division by zero)

    Returns:
        MLR scores, shape (batch, out_dim)

    References:
        Shimizu et al. "Hyperbolic neural networks++." ICLR 2021, arXiv:2006.08210.
    """
    seam = _mlr_pp_log_seam(v.dtype)
    sqrt_c = jnp.sqrt(c)
    sqrt_c2r_1P = 2 * sqrt_c * r.T  # (1, P) — r is (P, 1), .T broadcasts
    z_norm_P1 = floor_at(safe_norm(z)[:, None], eps)  # (P, 1), as in `_compute_mlr_pp`

    # One reduction over the input gives ‖v‖ and ‖v‖²: `safe_norm`'s power-of-two rescale (`v` is a
    # tangent vector of unbounded magnitude, see `_expmap_0`) with its divisor D clamped below at 1, as
    # in `_poincare_sinh_lift`, so only rows with max|v| >= 2 are scaled. ‖v‖ = D·sqrt(q) is then
    # `safe_norm`'s bit for bit wherever no square is subnormal (a power-of-two scale commutes with
    # rounding); it is used only on rows with T = 2√c‖v‖ >= 1/4. ‖v‖² = D²·q is the polynomial Σv² in
    # every derivative, D a gradient-free constant >= 1: nothing in it flushes or overflows down to v = 0
    # (`_safe_sq_norm_and_norm`'s divisor² is subnormal in float32 below ‖v‖ ≈ 1e-19, and its
    # forward-over-forward second derivative there is 0·inf = NaN). The route through the ball paid the
    # same two passes inside `_expmap_0` plus λ's `sum(x**2)`.
    one = jnp.asarray(1.0, dtype=v.dtype)
    scale_B1 = jax.lax.stop_gradient(floor_at(jnp.max(jnp.abs(v), axis=-1, keepdims=True), one))  # (B, 1)
    divisor_B1 = _pow2_divisor(scale_B1)  # (B, 1), exact power of two >= 1
    q_B1 = jnp.sum((v / divisor_B1) ** 2, axis=-1, keepdims=True)  # (B, 1): ‖v‖²/D², < 4·I

    # Rows near the origin, T < 1/4 (zero padding, zero-init branches, small inputs; m_T = 0 there),
    # take sinh(T)/‖v‖ and cosh(T) from their Maclaurin series in T² = 4c·‖v‖², smooth through v = 0 in
    # every derivative. Divided by the norm, the ratio's derivatives subtract terms of size 1/‖v‖
    # (first) and 1/‖v‖³ (second) whose difference is O(‖v‖), so its Hessian lost eps/‖v‖ (float64: 5e-3
    # at ‖v‖ = 1e-13; float32: 0.1 at 1e-6) and was `inf` in float32 just above a 1e-15 norm floor; and
    # cosh of a floored norm has no curvature at v = 0, where cosh(2√c‖v‖) has Hessian 4c·I. D is
    # replaced by 1 on the other rows, where D² can overflow (their series argument is unused).
    near_B1 = _origin_series_mask(4 * c * (divisor_B1 * divisor_B1) * q_B1)  # (B, 1)
    divisor_near_B1 = jnp.where(near_B1, divisor_B1, one)  # (B, 1)
    t2_B1 = jnp.where(near_B1, 4 * c * (divisor_near_B1 * divisor_near_B1) * q_B1, jnp.zeros_like(q_B1))  # (B, 1): T²

    # The other rows, T >= 1/4: the norm and the scaled factors of T (`sqrt` kept off q = 0 on the near
    # rows, whose T is set to 0: their m_T must be 0). Past the seam sinh(T) carries e^{-m_T}, which the
    # series does not.
    v_norm_B1 = divisor_B1 * jnp.sqrt(jnp.where(near_B1, one, q_B1))  # (B, 1): ‖v‖ where T >= 1/4
    two_t_B1 = jnp.where(near_B1, jnp.zeros_like(q_B1), 2 * sqrt_c * v_norm_B1)  # (B, 1): scaled radius of expmap_0(v)

    # Per-row and per-column factors, each scaled by e^{-m} past the seam (m = 0, bit-identical,
    # at or below it).
    sinh_T_B1, cosh_T_B1, m_T_B1, e_T_B1, em1_T_B1 = _scaled_sinh_cosh(two_t_B1, seam)  # (B, 1) each
    sinh_d_1P, cosh_d_1P, m_d_1P, e_d_1P, em1_d_1P = _scaled_sinh_cosh(sqrt_c2r_1P, seam)  # (1, P) each
    sinh_T_over_v_B1 = jnp.where(near_B1, 2 * sqrt_c * _sinhc(t2_B1), sinh_T_B1 / v_norm_B1)  # (B, 1)
    cosh_T_B1 = jnp.where(near_B1, _cosh_sqrt(t2_B1), cosh_T_B1)  # (B, 1)

    # Pinned HIGHEST: the decision quantity of `_compute_mlr_pp`'s einsum, now taken on v.
    z_unitv_BP = jnp.einsum("bi,oi->bo", v, z / z_norm_P1, precision=MATMUL_PRECISION)  # (B, P)
    # Ã = e^{-m}·A, the direct formula's own expression (A itself wherever m = 0).
    asinh_arg_BP = sinh_T_over_v_B1 * z_unitv_BP * cosh_d_1P - cosh_T_B1 * sinh_d_1P  # (B, P)

    # No clamp on the asinh argument, as in `_compute_mlr_pp`. e^{-2m} and e^{-2m} - 1 from the row
    # and column factors (no per-element exp): e^{-2m} = e_T·e_d, e^{-2m} - 1 = (e_T - 1)·e_d + (e_d - 1),
    # exactly 1 and 0 where m = 0. `tiny` (the smallest normal) keeps sqrt(Ã² + e^{-2m}) positive once
    # e^{-2m} underflows (m > 44 in float32); it changes nothing else. |Ã| <= e^{2·seam}/2, so Ã² is
    # finite. The value is the log1p form (it keeps a small asinh's relative accuracy where
    # log(1 + small) loses it); every derivative comes from `_scaled_asinh`'s JVP rule,
    # (dÃ + Ã·dm)/sqrt(Ã² + e^{-2m}), which is exact at Ã = 0 and needs no second transcendental.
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
    """:func:`_compute_mlr_pp_tangent` with the offset's exponential growth split off (``score_form="combined"``).

    Dimension key:
        B: batch    P: hyperplanes (out_dim)    I: in_dim

    With ``T = 2√c‖v‖``, ``d = 2√c·r``, the unit normal ``ẑ = z/‖z‖``, ``v̂ = v/‖v‖``, ``cosθ = ⟨v̂, ẑ⟩``
    and ``s = sign(d)`` (``+1`` at ``d = 0``), the direct function evaluates

        A = sinh(T)·cosθ·cosh(d) - cosh(T)·sinh(d),        score = 2‖z‖·asinh(A)/√c.

    Near the hyperplane ``A`` is O(1) while both products are about ``e^{T+|d|}/4``, so float32 loses
    about ``eps·e^{T+|d|}/4`` in ``A``. ``cosh d = e^{-|d|} + s·sinh d`` regroups the same number as

        A = e^{-|d|}·sinh(T)·cosθ - sinh(d)·W,        W = cosh(T) - s·sinh(T)·cosθ,

    and on the sheet ``cosh T - sinh T = e^{-T}`` and ``1 - s·cosθ = ‖v̂ - s·ẑ‖²/2`` give

        W = e^{-T} + sinh(T)·‖v̂ - s·ẑ‖²/2,

    two non-negative terms whatever the sign of ``cosθ`` (verified against the direct form to 1e-60 in
    60-digit arithmetic, zero and sub-floor normal rows included). Near the hyperplane (``T > |d|``)
    both products of ``A`` are about ``e^{T-|d|}·tanh|d|/2``, and every remaining rounding is relative
    to a factor or to the chord's components: the error is that of the stored ``v`` and ``z``, about
    ``eps·e^T``, and no longer grows with ``|d|``. Nothing is read off a stored ball point. ``W`` and
    ``A`` come from the chart-independent core in ``_mlr_common`` (:func:`_mlr_busemann_w_chord`, fed
    ``sum = cosh T``, ``gap = e^{-T}``, ``radial = sinh T``, then :func:`_mlr_combined_arg`); its
    pairwise part is one (B, P, I) array of differences.

    Measured on an A100 and on CPU (c = 1, width 512, 1,280 inputs within scaled distance 2 of a
    hyperplane, through ``PoincarePPMLR(input_space="tangent")``; largest logit error against a long-double
    reference on the stored values; direct → combined, with the storage floor, the largest logit change
    when every stored array moves by half an ulp):

    ====================  ==================  ==================  ===============
    dtype, T, d           A100                CPU                 storage floor
    ====================  ==================  ==================  ===============
    float32, 10, 2        1.1e-2 → 3.6e-4     4.3e-2 → 1.5e-3     5.7e-4
    float32, 10, 4        0.14 → 7.6e-5       0.39 → 2.9e-4       2.2e-4
    float32, 12, 4        0.85 → 6.6e-4       2.5 → 1.6e-3        1.6e-3
    bfloat16, 3, 2        0.44 → 2.0e-2       0.43 → 2.7e-2       3.8e-2
    bfloat16, 4, 2        0.87 → 3.9e-2       1.6 → 5.3e-2        9.2e-2
    ====================  ==================  ==================  ===============

    At ``d = 0`` the two functions agree to rounding. The combined form stops where the stored input
    does: its error grows as ``eps·e^T``, about 1e-3 at ``T = 12`` in float32.

    **Large arguments.** As in the direct function, each factor above ``_MLR_PP_LOG_SEAM`` is carried
    scaled by ``e^{-m_T}`` (row) or ``e^{-m_d}`` (column), and :func:`_scaled_asinh` takes
    ``asinh(e^m·Ã)`` with ``m = m_T + m_d``. The argument is linear in the row factors ``sinh(T)·cosθ``,
    ``cosh T``, ``e^{-T}``, ``sinh T`` and in the column factors ``e^{-|d|}``, ``sinh d``, so it is
    ``Ã = e^{-m}·A`` when each row factor carries ``e^{-m_T}`` and each column factor ``e^{-m_d}``.
    The two new factors are ``e^{-(T + m_T)}`` and ``e^{-(|d| + m_d)}``, one ``exp`` per row and per
    column, both in (0, 1]; past the seam they are ``e^{seam - 2T}`` and ``e^{seam - 2|d|}``. They
    underflow (to subnormals, then 0) for ``T`` or ``|d|`` above 53.7 in float32 (364 in float64).
    That is harmless: ``e^{-T}`` is the floor of ``W`` and matters only when the chord's own rounding
    (``eps²``) is below ``e^{-2T}``; ``e^{-|d|}·sinh(T)·cosθ`` matters only for ``T ≳ |d|``, so both
    factors are lost only where ``m > 67`` and an O(1) ``A`` is already lost in ``Ã`` and in
    :func:`_scaled_asinh` (its ``log1p`` argument rounds to ``-1`` for ``|Ã| ≲ e^{-m}`` once ``m > 16.6``
    in float32). ``|Ã|`` stays below ``e^{2·seam}/2`` (``chord + deficit <= 4``), so ``Ã²`` is finite.

    Guards, each on a finite input:

    * Rows with ``T < 1/4`` (the near mask of the direct function; zero padding and zero-init branches
      are such rows) take ``W = cosh T - s·sinh(T)·cosθ`` as written, with ``sinh(T)/‖v‖`` and
      ``cosh T`` from their series in ``T²``: ``W >= e^{-T} > 0.77`` there, so nothing cancels. The far form's
      two terms each have a kink at ``v = 0`` and only their sum is smooth; through the series the
      Jacobian at ``v = 0`` is ``4·z`` for every ``r`` and the second derivatives are exact at and near
      ``v = 0``. The unselected far branch gets ``v̂ = 0`` and ``T = 0`` there, finite in every order.
    * ``‖z‖`` is ``safe_norm`` floored at ``eps``, as in the direct function. Below the floor ``‖ẑ‖ < 1``
      (``ẑ = 0`` for a zero row), so the deficit ``1 - ‖ẑ‖²`` is added to the chord: that makes
      ``chord + deficit = 2 - 2s·cosθ`` exactly, and the row's value and derivatives those of the
      direct function. A zero row's gradient is the direct function's: zero through the norm,
      ``eps``-scaled through ``⟨v, z⟩``.
    * ``|d|`` is ``s·d`` with ``s = +1`` at ``d = 0``, not ``abs``: ``abs`` has derivative 0 at 0, which
      would drop the ``-sinh(T)·cosθ`` of ``e^{-|d|}`` that cancels the ``s·sinh(T)·cosθ`` inside ``W``
      in ``∂A/∂d``. Each sign gives an analytic
      function equal to the direct one, so every derivative at ``d = 0`` is right.
    * ``⟨v, ẑ⟩`` is pinned at ``MATMUL_PRECISION``, as in the direct function.

    The function computes in ``v``'s dtype: ``z``, ``r`` and ``c`` are cast to it. A non-finite ``v``,
    ``z`` or ``r`` gives a non-finite score in its row or column (``v̂`` or ``ẑ`` is ``inf/inf``), and
    ``c = 0`` gives ``0/0``, as in the direct function.

    Args:
        v: Tangent vector(s) at the origin, shape (batch, in_dim)
        z: Hyperplane tangent normals at origin, shape (out_dim, in_dim)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        eps: Floor on ‖z‖ when normalizing z (avoids division by zero)

    Returns:
        MLR scores, shape (batch, out_dim)

    References:
        Shimizu et al. "Hyperbolic neural networks++." ICLR 2021, arXiv:2006.08210.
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

    # ‖v‖, ‖v‖², the near mask and T exactly as in `_compute_mlr_pp_tangent` (see the comments there).
    one = jnp.asarray(1.0, dtype=dtype)
    scale_B1 = jax.lax.stop_gradient(floor_at(jnp.max(jnp.abs(v), axis=-1, keepdims=True), one))  # (B, 1)
    divisor_B1 = _pow2_divisor(scale_B1)  # (B, 1), exact power of two >= 1
    q_B1 = jnp.sum((v / divisor_B1) ** 2, axis=-1, keepdims=True)  # (B, 1): ‖v‖²/D²
    near_B1 = _origin_series_mask(4 * c * (divisor_B1 * divisor_B1) * q_B1)  # (B, 1): T < 1/4
    divisor_near_B1 = jnp.where(near_B1, divisor_B1, one)  # (B, 1)
    t2_B1 = jnp.where(near_B1, 4 * c * (divisor_near_B1 * divisor_near_B1) * q_B1, jnp.zeros_like(q_B1))  # (B, 1): T²
    v_norm_B1 = divisor_B1 * jnp.sqrt(jnp.where(near_B1, one, q_B1))  # (B, 1): ‖v‖ where T >= 1/4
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
    shapes, so the ratio is a Python float computed with :func:`math.lgamma` in double precision:
    the same value with and without ``jax_enable_x64``, and safe to compute inside a ``jax.jit``
    trace. ``jax.scipy.special.beta`` computes in JAX's default dtype instead, which put the
    float32 result up to 1.3e-6 relative (12 to 17 rounding steps, depending on the kernel size)
    from the true ratio and made it differ between x64 and non-x64 processes. The three ``lgamma``
    terms cancel a little at large ``n``: the result is within 4e-11 relative of the true ratio up
    to ``n = 2048 * 49``.
    """

    def log_beta(a: float, b: float) -> float:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    return math.exp(log_beta(n / 2.0, 0.5) - log_beta(n_i / 2.0, 0.5))


def _beta_concat(points: Float[Array, "M n_i"], c: ScalarCurvature) -> Float[Array, "n"]:
    """Beta-concatenation of M equal-dimensional Poincaré ball points.

    Concatenates M points in the tangent space at the origin with a scaling
    correction based on the Euler beta function, then maps back to the manifold.

    Args:
        points: M points on the Poincaré ball, shape (M, n_i). All points
                must have the same dimension n_i.
        c: Curvature (positive)

    Returns:
        Concatenated point on the Poincaré ball, shape (M * n_i,)

    References:
        Shimizu et al. "Hyperbolic neural networks++." ICLR 2021, arXiv:2006.08210.
    """
    M, n_i = points.shape
    n = M * n_i  # concatenated dimension

    # Euler beta function ratio B(n/2, 1/2) / B(n_i/2, 1/2), a Python float from static shapes.
    scale = jnp.asarray(beta_concat_scale(n, n_i), dtype=points.dtype)

    # Map all points to tangent space at origin
    tangent_MD = jax.vmap(_logmap_0, in_axes=(0, None))(points, c)  # (M, n_i)

    # Scale and concatenate in tangent space
    v_N = (scale * tangent_MD).reshape(n)  # (M*n_i,)

    # Map back to manifold
    return _expmap_0(v_N, c)  # (M*n_i,)


def _busemann(x: Float[Array, "dim"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Closed-form Poincaré Busemann function ``B^v(x)`` (point-to-horosphere coordinate).

    For a unit ideal direction ``v ∈ S^{n-1}`` and a ball point ``x`` (``‖x‖ < 1/√c``), with
    curvature ``c = -K > 0`` (Chen et al. 2026, Eq. 3)::

        B^v(x) = (1/√c) · log( ‖v - √c·x‖² / (1 - c·‖x‖²) )

    Numerator and denominator are both strictly positive inside the ball; the denominator is
    floored exactly as in :func:`_conformal_factor`'s ``1 - c‖x‖²``. ``B^v(origin) = 0`` for
    unit ``v``. Under the Poincaré↔Hyperboloid isometry this agrees with the Lorentz Busemann
    function for the same ``v``.

    ``v`` is assumed unit-norm and is **not** normalized here — callers normalize their
    direction set to the sphere. The one other direction accepted is the zero vector, which
    ``safe_normalize`` returns for a zero kernel row: the numerator gets the deficit ``1 - ‖v‖²`` of
    :func:`_zero_direction_deficit`, so it is ``1 + c‖x‖² - 2√c·⟨v, x⟩`` exactly, and the value is
    ``log((1 + c‖x‖²)/(1 - c‖x‖²))/√c = log(cosh a)/√c`` (``a = √c·d(0, x)``; 0 at the origin), as
    on the hyperboloid, with the derivatives of ``log(cosh a - sinh a·⟨v, x̂⟩)/√c`` at ``v = 0``.

    Args:
        x: Poincaré ball point, shape (dim,)
        v: Unit ideal direction, or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        Busemann coordinate B^v(x), scalar

    References:
        Chen, Schölkopf, and Sebe. "Hyperbolic Busemann Neural Networks." 2026, Eq. 3.
    """
    sqrt_c = jnp.sqrt(c)
    # The deficit is 0 for every non-zero `v`, and depends on `v` only: under the layers' vmaps it is
    # computed once per direction, and the pair pays one add.
    num = jnp.sum((v - sqrt_c * x) ** 2) + _zero_direction_deficit(v)
    # `_boundary_divisor_floor`, not `MIN_NORM`: this is the `1 - c‖x‖²` of `_conformal_factor`, and
    # the docstring above has always claimed the same floor. `MIN_NORM = 1e-15` sits below the
    # analytic minimum of this quantity in both dtypes (1.3e-5 float32 / 3.6e-12 float64 at c = 1),
    # so it never bit: a float32 point at the ball ceiling could reach the divisor with pure rounding
    # noise and return a Busemann coordinate tens of nats too large. That analytic minimum itself
    # bound for 11-76 % of the capped points and zeroed the dominant 2c·x/B term of ∂B^v/∂x there
    # (relative error 1.0); half of it is below every capped point's rounding band.
    denom = floor_at(1.0 - c * jnp.dot(x, x, precision=MATMUL_PRECISION), _boundary_divisor_floor(x, c))
    return jnp.log(num / denom) / sqrt_c


def _busemann_tangent_core(
    h: Float[Array, ""], v_norm: Float[Array, ""], v: Float[Array, "dim"], omega: Float[Array, "dim"]
) -> Float[Array, ""]:
    """``√c·B^ω`` of the point at scaled radius ``2h`` in direction ``v/v_norm``, without forming it.

    The shared core of the two tangent-input Busemann paths: :func:`_busemann_tangent` here, with
    ``h = √c‖v‖`` (the ball's origin metric is ``4·I``, so ``expmap_0`` reaches scaled radius
    ``2√c‖v‖``), and ``hyperboloid._busemann_tangent``, with ``h = √c‖v_s‖/2``. In the ball the point
    is ``√c·x = tanh(h)·v̂``, the two models' Busemann functions agree under the isometry, and for a
    unit ``ω``::

        √c·B^ω = log(cosh 2h - sinh 2h·⟨ω, v̂⟩)
               = log(cosh²(h)·‖ω - tanh(h)·v̂‖²)                   h ≤ 1
               = 2h + log(e^{-4h} + (1 - e^{-4h})·‖ω - v̂‖²/4)      h > 1

    ``v_norm`` is ``‖v‖`` floored at ``MIN_NORM`` by the caller, and ``h`` a fixed multiple of that
    same floored value, so ``tanh(h)/v_norm`` is finite and equals its limit at ``v = 0``. Why each
    form is used on its side of ``h = 1``: :func:`_busemann_tangent`.

    A zero ``ω`` (``safe_normalize`` of a zero kernel row) gets the deficit ``1 - ‖ω‖²`` of
    :func:`_zero_direction_deficit` in ``‖ω - ·‖²``, which makes it ``1 + ‖·‖² - 2⟨ω, ·⟩`` exactly, so
    both forms give ``log cosh 2h`` (``cosh²h·(1 + tanh²h)`` and ``e^{2h}·(1 + e^{-4h})/2``), with the
    derivatives of ``log(cosh 2h - sinh 2h·⟨ω, v̂⟩)`` at ``ω = 0``: 0 at ``v = 0`` and continuous across
    the seam.

    Args:
        h: Half the point's scaled radius, built from ``v_norm``
        v_norm: ``‖v‖`` floored at ``MIN_NORM``
        v: Direction vector (only ``v/v_norm`` enters), shape (dim,)
        omega: Unit ideal direction, or the zero vector, shape (dim,)

    Returns:
        ``√c·B^ω`` of that point, scalar
    """
    far = h > 1.0
    tanh_h = tanh(h)
    # Scaled per point, so the pair below pays one difference norm, as `_busemann` does.
    w = (jnp.where(far, 1.0, tanh_h) / v_norm) * v  # h > 1: v̂;  h ≤ 1: tanh(h)·v̂
    # Plus the zero-direction deficit (0 for a unit ω, computed once per direction under the vmaps).
    n = jnp.sum((omega - w) ** 2) + _zero_direction_deficit(omega)
    # Both forms as `offset + log(n + shift)` with per-point `offset` and `shift`, so the pair's
    # cotangent is 1/(n + shift). Spelled `log(a + b·n)`, the per-point `b` in that cotangent was
    # fused into the backward pass over the (pair, dim) difference and recomputed for every element.
    # The h > 1 form reads `h` floored at the seam: it divides by 1 - e^{-4h} = 0 at v = 0, and the
    # unselected branch of a `where` must stay finite, or its zero cotangent times an infinite
    # derivative is a NaN gradient. The h ≤ 1 offset 2·log(cosh h) = -log(1 - tanh²h) reuses the
    # tanh of `w`, finite on every row because `tanh` caps its output at 1 - 10·eps.
    exp_m4h = jnp.exp(-4.0 * floor_at(h, 1.0))
    offset = jnp.where(far, 2.0 * h + jnp.log(0.25 * (1.0 - exp_m4h)), -jnp.log1p(-(tanh_h**2)))
    shift = jnp.where(far, 4.0 * exp_m4h / (1.0 - exp_m4h), 0.0)
    return offset + jnp.log(n + shift)


def _busemann_tangent(v: Float[Array, "dim"], omega: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """:func:`_busemann` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v`` itself.

    With ``t = √c‖v‖`` the point sits at scaled radius ``2t``, ``√c·x = tanh(t)·v̂`` and
    ``1 - c‖x‖² = 1/cosh²(t)``, so for a unit ``ω`` both forms below equal
    ``√c·B^ω(x) = log(cosh 2t - sinh 2t·⟨ω, v̂⟩)``::

        t ≤ 1:  log(cosh²(t) · ‖ω - tanh(t)·v̂‖²)
        t > 1:  2t + log(e^{-4t} + (1 - e^{-4t}) · ‖ω - v̂‖²/4)

    and the ball point is never formed. That route read ``1 - c‖x‖²`` back off the stored point, a
    relative error ≈ ``eps·e^{2t}/4``, and in float32 its lift stopped at the ball's ceiling
    ``t ≈ 6.32`` (c = 1), past which the coordinate was constant with a zero radial gradient.

    The ``t > 1`` form is the cancellation-free one: every term is non-negative, ``‖ω - v̂‖²`` is a
    difference norm (exact near ``ω``, where ``1 - ⟨ω, v̂⟩`` cancels) and nothing overflows for any
    ``t``; only a row exactly on ``ω`` (``‖ω - v̂‖ = 0``) past t ≈ 22 in float32, where ``e^{-4t}``
    underflows, returns ``-inf``. Its pieces ``t`` and ``v̂`` have cone singularities at ``v = 0`` that cancel only in the
    sum, so autodiff there returns 0 instead of ``-2ω``. The ``t ≤ 1`` form is the ball route's own
    ratio with the denominator in closed form: ``tanh(t)/‖v‖·v = √c·expmap_0(v)`` is smooth through
    the origin, and ``‖ω - tanh(t)·v̂‖ ≥ 1 - tanh(1) = 0.24`` bounds its rounding amplification.
    Both forms are exact identities, so the value and its derivative are continuous across the
    seam. Measured through ``PoincareBusemannMLR`` (float32 vs float64 on the same inputs
    and parameters, relative to the largest entry, c ∈ {0.3, 1}, random ``ω``): at t = 5 scores
    2.3e-4 → 2.4e-7 and input gradients 1.4e-3 → 2.1e-7; at t = 8 2.2e-1 → 2.0e-7 and 1.0 (no radial
    derivative) → 2.6e-7. For ``ω`` aligned with ``v̂`` the input and kernel gradients are off by 0.1
    or more from t = 5, on the ball route too.

    ``ω`` must be unit or the zero vector, as for :func:`_busemann`. The ``t > 1`` form uses ``‖ω‖ = 1``, so its
    ``ω``-gradient differs from the ball route's by a multiple of ``ω``, which the row normalization
    of the Busemann layers projects out.

    Args:
        v: Tangent vector at the origin, shape (dim,)
        omega: Unit ideal direction, or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        Busemann coordinate B^omega(expmap_0(v)), scalar
    """
    sqrt_c = jnp.sqrt(c)
    # The only reduction over the point: the ball route paid `_expmap_0`'s `safe_norm` plus the
    # `sum(x**2)` of `_busemann`. The floor makes `tanh(t)/‖v‖ = √c` at v = 0.
    v_norm = floor_at(safe_norm(v), MIN_NORM)
    # h = t: this `expmap_0` reaches scaled radius 2t, and `w` is then √c·expmap_0(v) for t ≤ 1.
    return _busemann_tangent_core(sqrt_c * v_norm, v_norm, v, omega) / sqrt_c


# Scaled radius ``a`` at or below which the centered tangent score takes ``1 - tanh(a)·⟨ω, v̂⟩`` as
# written (it is at least ``1 - tanh(0.1) ≈ 0.9`` there, so nothing cancels); above it, the chord form.
_CENTERED_NEAR_ORIGIN = 0.1


def _zero_direction_deficit(v: Float[Array, "dim"]) -> Float[Array, ""]:
    """``1 - ‖v‖²`` for the zero direction (value 1, derivative 0, second derivative ``-2I``), else 0.

    ``safe_normalize`` returns an exact zero row for a dead kernel row. Added to a chord
    ``‖v - u‖²`` with a unit ``u``, the deficit turns it into ``2 - 2⟨v, u⟩`` exactly, so the centered
    Busemann argument is then ``1 - T·⟨v, x̂⟩ = 1`` with the derivatives of that formula. Every other
    ``v`` is taken as unit, as in :func:`hyperboloid._busemann_arg`.
    """
    return jnp.where(jnp.all(v == 0), 1.0 - jnp.sum(v**2), jnp.zeros((), dtype=v.dtype))


def _centered_busemann(x: Float[Array, "dim"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """The Busemann function minus its direction-independent part, ``B^v(x) - log(cosh a)/√c``.

    With ``a = √c·d(0, x)`` and ``x̂ = x/‖x‖``, ``√c·B^v(x) = log cosh a + log(1 - tanh(a)·⟨v, x̂⟩)``
    for a unit ``v``; the first term is the same for every direction. In the ball
    ``cosh a = (1 + c‖x‖²)/(1 - c‖x‖²)``, so the remaining term is :func:`_busemann`'s numerator
    over ``1 + c‖x‖²`` instead of ``1 - c‖x‖²``::

        B^v(x) - log(cosh a)/√c = (1/√c)·log(‖v - √c·x‖² / (1 + c·‖x‖²))

    The numerator is summed from the difference, as in :func:`_busemann`, and the denominator is at
    least 1, so the form has no cancellation, no floor and no branch: it never forms ``x̂``, is smooth
    through the origin (value 0 there for unit ``v``) and does not read ``1 - c‖x‖²`` off the stored
    point. Its argument lies in ``[1 - tanh a, 1 + tanh a]``.

    A zero ``v`` (a dead kernel row after ``safe_normalize``) gets the deficit ``1 - ‖v‖²`` of
    :func:`_zero_direction_deficit` in the numerator, so the value is ``log(1) = 0`` and the
    derivatives are those of ``-log(1 - tanh(a)·⟨v, x̂⟩)/√c`` at ``v = 0``. (:func:`_busemann` adds the
    same deficit and returns ``log(cosh a)/√c`` for a zero ``v``.) The denominator is summed like the
    numerator, so the two cancel exactly for a zero ``v``.
    A non-finite coordinate gives NaN or ``inf``.

    Args:
        x: Poincaré ball point, shape (dim,)
        v: Unit ideal direction, or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        ``B^v(x) - log(cosh a)/√c``, scalar
    """
    sqrt_c = jnp.sqrt(c)
    y = sqrt_c * x  # √c·x
    num = jnp.sum((v - y) ** 2) + _zero_direction_deficit(v)
    den = 1.0 + jnp.sum(y**2)
    return jnp.log(num / den) / sqrt_c


def _centered_busemann_tangent_core(
    a: Float[Array, ""], v_norm: Float[Array, ""], v: Float[Array, "dim"], omega: Float[Array, "dim"]
) -> Float[Array, ""]:
    """``log(1 - tanh(a)·⟨ω, v̂⟩)`` for the point at scaled radius ``a`` in direction ``v̂ = v/v_norm``.

    That is ``√c·B^ω - log cosh a``, the centered Busemann score scaled by ``√c``, shared by the two
    tangent-input paths (:func:`_centered_busemann_tangent` here, with ``a = 2√c‖v‖``, and
    ``hyperboloid._centered_busemann_tangent``, with ``a = √c‖v_s‖``). With ``T = tanh a`` the
    argument is evaluated by the chord core :func:`~hyperbolix.manifolds._mlr_common._mlr_busemann_w_chord`::

        a ≤ 0.1:  1 - ⟨ω, (T/v_norm)·v⟩
        a > 0.1:  (1 - T) + T·(‖ω - v̂‖² + deficit)/2

    The far form is a sum of two non-negative terms, with ``1 - T = 2e^{-2a}/(1 + e^{-2a})`` and
    ``T = (1 - e^{-2a})/(1 + e^{-2a})`` formed without a subtraction that cancels: for the aligned
    direction it is ``1 - T`` itself, exact out to where ``e^{-2a}`` underflows (``e^{-2a}``, not
    ``2/(e^{2a} + 1)``: ``e^{2a}`` overflows in float32 past ``a ≈ 44``, and the derivative of the
    quotient is then ``inf/inf``). The near form is the formula as written (at least
    ``1 - tanh(0.1)``, so nothing cancels); ``(T/v_norm)·v`` is smooth through ``v = 0`` because ``a``
    is a fixed multiple of the same floored ``v_norm``, so the derivative there is the analytic one,
    which the far form's ``v̂`` would lose. The far form's unselected branch sees ``v̂ = 0`` (from
    ``v/1``) on near rows and the near form is finite everywhere, so neither feeds the ``where`` an
    infinite derivative. ``deficit`` is :func:`_zero_direction_deficit`: a zero ``ω`` scores
    ``log(1) = 0`` on both sides of the seam. Only a row exactly on ``ω`` past the underflow of
    ``e^{-2a}`` (float32: ``a ≈ 44``) returns ``-inf``, as in :func:`_busemann_tangent_core`.

    Args:
        a: The point's scaled radius, built from ``v_norm``
        v_norm: ``‖v‖`` floored at ``MIN_NORM``
        v: Direction vector (only ``v/v_norm`` enters), shape (dim,)
        omega: Unit ideal direction, or the zero vector, shape (dim,)

    Returns:
        ``log(1 - tanh(a)·⟨ω, v̂⟩)``, scalar
    """
    near_11 = (a <= _CENTERED_NEAR_ORIGIN)[None, None]
    # Near rows: q = T·⟨ω, v̂⟩ from the smooth T·v̂ (math_utils.tanh is exact at small a).
    q = jnp.dot(omega, (tanh(a) / v_norm) * v, precision=MATMUL_PRECISION)
    # Far rows: 1 - T and T from e^{-2a} ≤ 1, finite with finite derivatives for every a ≥ 0.
    exp_m2a = jnp.exp(-2.0 * a)
    gap = 2.0 * exp_m2a / (1.0 + exp_m2a)  # 1 - tanh a
    radial = (1.0 - exp_m2a) / (1.0 + exp_m2a)  # tanh a (no cancellation for a > 0.1)
    # Double where: near rows divide by 1, so no derivative of 1/v_norm reaches the unselected branch.
    v_hat = jnp.where(near_11[0], jnp.zeros_like(v), v / jnp.where(near_11[0, 0], 1.0, v_norm))  # (dim,)
    one_11 = jnp.ones_like(q)[None, None]
    w_11 = _mlr_busemann_w_chord(
        near_11,
        one_11,
        gap[None, None],
        radial[None, None],
        q[None, None],
        one_11,
        v_hat[None],
        omega[None, None],
        _zero_direction_deficit(omega)[None, None],
    )
    return jnp.log(w_11[0, 0])


def _centered_busemann_tangent(v: Float[Array, "dim"], omega: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """:func:`_centered_busemann` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v`` itself.

    With ``t = √c‖v‖`` the point sits at scaled radius ``a = 2t`` (the ball's origin metric is
    ``4·I``), so the score is ``log(1 - tanh(2t)·⟨ω, v̂⟩)/√c``, evaluated by
    :func:`_centered_busemann_tangent_core` without forming the ball point (whose float32 lift stops
    at the ceiling ``t ≈ 6.32`` at ``c = 1``, see :func:`_busemann_tangent`).

    Args:
        v: Tangent vector at the origin, shape (dim,)
        omega: Unit ideal direction, or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        ``B^omega(expmap_0(v)) - log(cosh 2t)/√c``, scalar
    """
    sqrt_c = jnp.sqrt(c)
    v_norm = floor_at(safe_norm(v), MIN_NORM)
    return _centered_busemann_tangent_core(2.0 * (sqrt_c * v_norm), v_norm, v, omega) / sqrt_c


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class Poincare(ManifoldBase):
    """Poincaré ball manifold with automatic dtype casting.

    Provides all manifold operations with automatic casting of array inputs
    to the specified dtype. This eliminates the need for manual casting and
    provides better numerical stability control.

    Args:
        dtype: Target JAX dtype for computations (default: jnp.float32)

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds.poincare import Poincare
        >>>
        >>> # Create manifold with float64 for better precision
        >>> manifold = Poincare(dtype=jnp.float64)
        >>>
        >>> # The curvature is an argument of every operation, not a property of the manifold
        >>> d = manifold.dist(jnp.array([0.1, 0.2]), jnp.array([0.3, 0.4]), 0.1)
    """

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The origin, the zero vector of length ``dim``, in the manifold's dtype.

        ``c`` does not move it; it is taken so that every model's ``origin`` has the same signature.
        """
        del c
        return jnp.zeros(_point_dim(dim), dtype=self.dtype)

    def proj(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project point onto Poincaré ball by clipping norm."""
        return _proj(self._cast(x), self._cast_c(c))

    def proj_batch(self, x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... dim"]:
        """Project batched points onto the ball (handles arbitrary leading dimensions).

        Batched sibling of :meth:`proj`, matching ``Hyperboloid.proj_batch``. Equivalent to
        ``jax.vmap(proj, in_axes=(0, None))`` on a 2D input, without materializing the vmap.
        """
        return _proj_batch(self._cast(x), self._cast_c(c))

    def gyration(
        self, x: Float[Array, "dim"], y: Float[Array, "dim"], z: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Compute gyration gyr[x,y]z to restore commutativity."""
        return _gyration(self._cast(x), self._cast(y), self._cast(z), self._cast_c(c))

    def addition(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Möbius gyrovector addition x ⊕ y."""
        return _addition(self._cast(x), self._cast(y), self._cast_c(c), positive_c=True)

    def gyro_difference(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Möbius gyro-difference ``(⊖x) ⊕ y`` with ``⊖x = -x``: the point ``y`` seen from ``x`` moved to the origin.

        ``addition`` at ``(-x, y)``. Its numerator is already regrouped in ``s = y - x``
        (``B_x·s - c‖s‖²·x``, ``B_x = 1 - c‖x‖²``) and its denominator is ``B_x·B_y + c‖x - y‖²``,
        so two close points give a small result without the ``1 - c⟨x, y⟩`` cancellation. Its norm is
        ``tanh(√c·d(x, y)/2)/√c`` up to the ball chart's ceiling, a scaled distance ``√c·d(x, y)`` of about 12.65
        in float32 and 27.73 in float64 at every ``c``: for a pair farther apart the result is a point capped at
        that radius, so ``dist_0(gyro_difference(x, y)) < dist(x, y)``, and no error is raised.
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
        """Check if point x lies in Poincaré ball (``atol`` default: :func:`default_atol`)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check that v has finite entries (T_x B = R^d, so there is no other constraint)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)

    def conformal_factor(self, x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... 1"]:
        """Numerically stable conformal factor lambda(x) = 2 / (1 - c||x||^2).

        Batch-compatible version that handles arbitrary leading dimensions.
        """
        return _conformal_factor_batch(self._cast(x), self._cast_c(c))

    def embed_spatial_0(self, v_spatial: Float[Array, "... n"]) -> Float[Array, "... n"]:
        """Identity embedding (the ball has no time coordinate). Kept for API parity."""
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
        """Compute HNN++ multinomial linear regression on the Poincare ball.

        The score is ``2‖z‖·asinh(A)/√c`` with ``A = √c·λ·⟨x, ẑ⟩·cosh(d) - (λ - 1)·sinh(d)``,
        ``ẑ = z/‖z‖``, ``λ = 2/(1 - c‖x‖²)`` and ``d = 2√c·r`` the scaled offset. ``score_form`` is a
        static choice of how ``A`` is evaluated; any other value raises ``ValueError``:

        - ``"direct"`` (default): the two products as written. Near its hyperplane a float32 score
          loses about ``eps·e^{a+|d|}/4`` in ``A`` (``a`` the scaled radius of ``x``): at ``a = 10``,
          ``d = 4`` a largest logit error of about 0.13 on an A100 and 0.3 on CPU (``c = 1``,
          width 512).
        - ``"combined"``: ``A = e^{-|d|}·Q - sinh(d)·w`` with ``Q = √c·λ·⟨x, ẑ⟩`` and
          ``w = (λ - 1) - sign(d)·Q`` formed without the subtraction, as
          ``(λ/2)·((1 - u)² + u·‖x/‖x‖ - sign(d)·ẑ‖²)`` with ``u = √c‖x‖``
          (:func:`_mlr_pp_combined_argument`). The offset no longer multiplies the error, but the
          float32 evaluation of the conformal factor ``λ = 2/(1 - c‖x‖²)`` still limits it, so the
          error keeps growing as ``e^a``, whatever the offset: near a hyperplane at ``c = 1``,
          width 512 and ``d = 4``, a largest float32 logit error of 6.3e-4 at ``a = 10`` and
          5.5e-3 at ``a = 12`` on an A100 (6.9e-4 and 5.4e-3 on CPU, where a correctly rounded
          factor brings the value at ``a = 12`` down to 1.5e-3). That is 5.5 to 7.9 times the
          combined error of the PV head on the A100. Feed a far point to a hyperboloid or PV
          head for more. It evaluates batch·out_dim·dim
          differences elementwise, where the direct form is one matrix product.

        Inside the ball as ``proj`` leaves it, the two forms agree in value and in their
        derivatives in ``x``, ``z``, ``r`` and ``c``; outside it they differ, and neither is a
        distance. Past ``|d|`` of 87.8 (float32) both compute with the clipped ``sinh`` of
        ``math_utils``. For tangent input see ``PoincarePPMLR``.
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

        Private: the tangent-input path of the HNN++ layers. ``score_form`` is a static choice of how the
        ``asinh`` argument is evaluated; any other value raises ``ValueError``:

        - ``"direct"`` (default): :func:`_compute_mlr_pp_tangent`, the two products as written. Near its
          hyperplane a float32 score loses about ``eps·e^{T+|d|}/4`` in the argument (``T = 2√c‖v‖``,
          ``d = 2√c·r``).
        - ``"combined"``: :func:`_compute_mlr_pp_tangent_combined`, the argument regrouped so that the offset
          no longer multiplies the error. Nothing is read off a ball point, so unlike the ball-input
          combined form it stays, on an A100, below the logit change that a half-ulp move of the stored
          ``v``, ``z`` and ``r`` produces (called the floor below), which grows as ``eps·e^T`` whatever the
          offset; on CPU in float32 it is at 1.0 to 1.5 times that value at ``d = 4``. Largest float32
          logit error near a hyperplane on an A100 (``c = 1``, ``‖z‖`` from 0.25 to 0.75, width 512),
          direct → combined: 0.14 → 7.6e-5
          (floor 2.2e-4) at ``T = 10``, ``d = 4``; 0.85 → 6.6e-4 (floor 1.6e-3) at ``T = 12``, ``d = 4``; in
          bfloat16, 0.44 → 2.0e-2 (floor 3.8e-2) at ``T = 3``, ``d = 2``. It evaluates one
          (batch, out_dim, in_dim) array of differences, where the direct form is one matrix product.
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
        """Closed-form Poincaré Busemann function ``B^v(x) = (1/√c)·log(‖v - √c·x‖²/(1 - c‖x‖²))``.

        Point-to-horosphere coordinate (Chen et al. 2026, Eq. 3). ``v`` must be a *unit*
        direction (it is **not** normalized internally) or the zero vector, which gives
        ``log(cosh a)/√c`` with ``a = √c·d(0, x)``, the value of
        ``log(cosh a - sinh a·⟨v, x̂⟩)/√c`` at ``v = 0``. Single point ``(d,)`` → scalar; use
        :func:`jax.vmap` for batching and over a direction set. ``B^v(origin) = 0``, and it
        matches :meth:`Hyperboloid.busemann` under the Poincaré↔Hyperboloid isometry.

        See Also
        --------
        For an *asymmetric* quasimetric energy, compose this Busemann coordinate with an
        external Euclidean quasimetric (e.g. IQE/MRN).
        """
        return _busemann(self._cast(x), self._cast(v), self._cast_c(c))

    def _busemann_tangent(self, v: Float[Array, "dim"], omega: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """``busemann(expmap_0(v), omega, c)`` from the tangent vector ``v``, without the ball point.

        Private: the tangent-input path of the Busemann layers (see :func:`_busemann_tangent`).
        ``omega`` must be a unit direction or the zero vector.
        """
        return _busemann_tangent(self._cast(v), self._cast(omega), self._cast_c(c))

    def _centered_busemann(self, x: Float[Array, "dim"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """``busemann(x, v, c) - log(cosh a)/√c``, ``a = √c·d(0, x)``: the direction-dependent part.

        Private: the score of the Busemann linear layer with ``centered_score=True`` (see
        :func:`_centered_busemann`). ``v`` must be a unit direction or the zero vector.
        """
        return _centered_busemann(self._cast(x), self._cast(v), self._cast_c(c))

    def _centered_busemann_tangent(
        self, v: Float[Array, "dim"], omega: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """``_centered_busemann(expmap_0(v), omega, c)`` from the tangent vector ``v``, without the ball point.

        Private: the tangent-input path of ``centered_score=True`` (see :func:`_centered_busemann_tangent`).
        """
        return _centered_busemann_tangent(self._cast(v), self._cast(omega), self._cast_c(c))
