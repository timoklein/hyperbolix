"""κ-stereographic model: hyperbolic, Euclidean and spherical geometry under one signed curvature.

The model of Bachmann, Bécigneul & Ganea (2020) interpolates across zero curvature through the
κ-generalized trigonometric functions. hyperbolix uses ``c = -κ``, the opposite sign of the paper
and geoopt, so that ``c > 0`` is hyperbolic as in every other hyperbolix manifold: ``c > 0`` is the
Poincaré ball ``‖x‖ < 1/√c``, ``c = 0`` flat space with metric ``4·I``, and ``c < 0`` the
stereographic projection of the sphere, all of R^d. The private functions set ``k = -c`` once and
then follow the paper's formulas. For ``c > 0``, ``addition``, ``gyration``, ``proj``,
``conformal_factor``, ``ptransp``, ``ptransp_0``, ``tangent_inner``, ``tangent_norm``,
``egrad2rgrad``, ``retraction`` and ``dist_0`` are identical to ``Poincare``'s; ``dist``,
``logmap``, ``expmap``, ``expmap_0``, ``logmap_0`` and ``scalar_mul`` agree with it to rounding.

References:
    Bachmann, Bécigneul & Ganea. "Constant Curvature Graph Convolutional Networks." ICML 2020.
    (arXiv:1911.05076). Equation numbers below refer to this paper.
    geoopt ``geoopt/manifolds/stereographic/math.py``, the PyTorch reference this ports.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import (
    _ORIGIN_SERIES_SEAM,
    MIN_NORM,
    _arctanc,
    _arctanc_series,
    _arsinhc,
    _arsinhc_series,
    _artanhc,
    _artanhc_series,
    _origin_series_mask,
    _safe_sq_norm_and_norm,
    _scalar_mul_ratio,
    _tanc,
    _tanhc,
    asinh,
    atanh,
    clamp_to,
    floor_at,
    safe_norm,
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
    _mobius_denominator,
    _proj,
)
from .protocol import ScalarCurvature

# Below this |κ| (and |κ|·x² below `_TAYLOR_MAX_U`) the κ-trig functions switch to their Taylor series in the
# signed κ, whose κ-gradient is right where the closed forms' cancels. The cutover depends on the dtype: in float32 the
# closed-form κ-gradient of `atanh(√|κ|·x)/√|κ|` cancels for |κ| up to ~1e-5 (and is wrong-signed below
# ~1e-8), so float32 hands over four decades earlier than float64, or a signed `LearnableCurvature`
# crossing zero gets a corrupted gradient.
K_ZERO_EPS = 1e-9  # float64
_K_ZERO_EPS_F32 = 1e-5  # float32 (and any dtype with ≤ 32 significand+exponent bits)

# The series also needs |u| = |κ|·x² < _TAYLOR_MAX_U. Some callers feed x ~ 1/√|κ| (the spherical
# antipode, far spherical points), where the series diverges at every small |κ|; those go to the closed
# forms, whose κ-gradient cancels only for |u| ≪ 1 (relative error ~3·eps/|u|, ≲ 4e-5 in float32 at this
# gate). At |u| = 0.01 the series' truncation error is below float32 resolution, so the seam is continuous.
_TAYLOR_MAX_U = 0.01
# Clamp on u inside the series: keeps the unselected Taylor branch finite for any argument, or its
# overflow leaks NaN into the selected branch's gradient through `jnp.where`. Far above the gate.
_TAYLOR_U_CLIP = 1.0


def _k_zero_eps(dtype: jnp.dtype) -> float:
    """Taylor cutover in ``|κ|`` for ``dtype``: ``_K_ZERO_EPS_F32`` up to 32 bits, else ``K_ZERO_EPS``."""
    return _K_ZERO_EPS_F32 if jnp.finfo(dtype).bits <= 32 else K_ZERO_EPS


# ---------------------------------------------------------------------------
# κ-trigonometry. Each `_*_k(x, k)` takes the paper's signed `k = κ`: a hyperbolic form for k < 0, a
# spherical one for k > 0, and a Taylor series in the signed k that equals both in the limit. The closed forms
# take the true `√|k|`, and 1 where the series is selected (`_sqrt_abs_k`), so the unselected branch stays finite
# at k = 0.
# ---------------------------------------------------------------------------


def _sqrt_abs_k(k: ScalarCurvature, series: Array) -> Float[Array, "..."]:
    """``√|k|`` for the closed forms, with 1 in its place wherever ``series`` selects the series instead.

    The closed forms are selected only where ``|k|`` (times ``x²``) is large enough to need them, so they take the
    true ``√|k|`` however small ``|k|`` is; a floor on ``|k|`` would make them wrong at tiny ``|k|`` with large
    ``x``. Where the series is selected, the 1 keeps the unselected closed form and its derivatives finite at
    ``k = 0``, so ``√|k|`` is never differentiated there. Shaped like ``series``.
    """
    return jnp.sqrt(jnp.where(series, jnp.ones_like(series, dtype=jnp.result_type(k)), jnp.abs(jnp.asarray(k))))


def _tan_k_zero_taylor(x: Float[Array, "..."], k: ScalarCurvature) -> Float[Array, "..."]:
    """Order-5 series of ``tan_k`` in the signed ``u = k·x²`` (Horner form); equals both branches as ``k → 0``.

    Written in ``u``, not in powers of ``x``: ``x**11`` overflows float32 from ``x ≈ 3e3`` and gives
    ``0·inf = NaN`` at ``k = 0``. The clamp on ``u`` keeps discarded evaluations finite under
    ``jnp.where``."""
    u = clamp_to(jnp.asarray(k) * x**2, -_TAYLOR_U_CLIP, _TAYLOR_U_CLIP)
    poly = 1.0 + u * (1.0 / 3.0 + u * (2.0 / 15.0 + u * (17.0 / 315.0 + u * (62.0 / 2835.0 + u * (1382.0 / 155925.0)))))
    return x * poly


def _artan_k_zero_taylor(x: Float[Array, "..."], k: ScalarCurvature) -> Float[Array, "..."]:
    """Order-5 series of ``artan_k`` in the signed ``u = k·x²``, written as ``_tan_k_zero_taylor``."""
    u = clamp_to(jnp.asarray(k) * x**2, -_TAYLOR_U_CLIP, _TAYLOR_U_CLIP)
    poly = 1.0 - u * (1.0 / 3.0 - u * (1.0 / 5.0 - u * (1.0 / 7.0 - u * (1.0 / 9.0 - u * (1.0 / 11.0)))))
    return x * poly


def _use_taylor(x: Float[Array, "..."], k: ScalarCurvature) -> Array:
    """Taylor gate, elementwise in ``x``: ``|k|`` below the dtype cutover and ``|k|·x² < _TAYLOR_MAX_U``."""
    k_arr = jnp.asarray(k)
    small_k = jnp.abs(k_arr) < _k_zero_eps(jnp.asarray(x).dtype)
    return small_k & (jnp.abs(k_arr * x**2) < _TAYLOR_MAX_U)


def _tan_k(x: Float[Array, "..."], k: ScalarCurvature) -> Float[Array, "..."]:
    """κ-tangent: ``tanh(√|k|·x)/√|k|`` (k<0), ``tan(√k·x)/√k`` (k>0), Taylor (k→0). Paper ``tan_κ``."""
    taylor = _use_taylor(x, k)
    sqrt_abs_k = _sqrt_abs_k(k, taylor)
    scaled = sqrt_abs_k * x
    neg = tanh(scaled) / sqrt_abs_k
    # No clamp on the `tan` argument: a finite one wraps through the poles, as the sphere requires, and an
    # infinite one gives NaN rather than a finite point.
    pos = jnp.tan(scaled) / sqrt_abs_k
    nonzero = jnp.where(jnp.asarray(k) > 0, pos, neg)
    return jnp.where(taylor, _tan_k_zero_taylor(x, k), nonzero)


def _artan_k_closed(x: Float[Array, "..."], k: ScalarCurvature, series: Array) -> Float[Array, "..."]:
    """``_artan_k`` without its Taylor branch, for a caller whose own ``series`` mask covers the rows it selects."""
    sqrt_abs_k = _sqrt_abs_k(k, series)
    scaled = sqrt_abs_k * x
    neg = atanh(scaled) / sqrt_abs_k
    pos = jnp.arctan(scaled) / sqrt_abs_k
    return jnp.where(jnp.asarray(k) > 0, pos, neg)


def _artan_k(x: Float[Array, "..."], k: ScalarCurvature) -> Float[Array, "..."]:
    """κ-arctangent: ``atanh(√|k|·x)/√|k|`` (k<0), ``arctan(√k·x)/√k`` (k>0), Taylor (k→0). Paper ``tan_κ⁻¹``."""
    taylor = _use_taylor(x, k)
    return jnp.where(taylor, _artan_k_zero_taylor(x, k), _artan_k_closed(x, k, taylor))


def _artan_k_pair(r: Float[Array, "..."], s: Float[Array, "..."], k: ScalarCurvature) -> Float[Array, "..."]:
    """``tan_κ⁻¹(r)`` of a Möbius-difference norm ``r = ‖(-x) ⊕_κ y‖``, accurate for far pairs at ``c > 0``.

    ``_artan_k`` with its ``c > 0`` branch spelled ``asinh(√c·s)/√c``, where the caller passes
    ``s = ‖x - y‖/√(B_x·B_y)``, ``B = 1 - c‖·‖²``, from the two input points. Since
    ``r = ‖x - y‖/√(B_x·B_y + c‖x - y‖²)``, ``s = r/√(1 - c·r²)`` exactly and
    ``atanh(√c·r) = asinh(√c·s)``. Do not return to ``atanh(√c·r)``: ``√c·r = tanh(√c·d/2)``
    reaches the ball's float32 ceiling at pair distance ``√c·d ≈ 12.66`` although both points lie well
    inside, while ``√c·s = sinh(√c·d/2)`` has no ceiling. The Taylor branch and the ``c < 0`` branch
    ``arctan(√|c|·r)/√|c|`` stay on ``r``; the ``asin`` form from ``s`` loses accuracy near antipodes.
    Every branch is finite at every ``c``, so the discarded ones put no NaN into the gradient; ``s``
    is finite because both ``B`` factors are positive inside the ball for ``c > 0`` and ``≥ 1`` for
    ``c ≤ 0``. ``_dist`` and ``_sqdist`` call ``_artan_k_pair_closed``, the same without the Taylor branch,
    which their own series covers.
    """
    taylor = _use_taylor(r, k)
    return jnp.where(taylor, _artan_k_zero_taylor(r, k), _artan_k_pair_closed(r, s, k, taylor))


def _artan_k_pair_closed(
    r: Float[Array, "..."], s: Float[Array, "..."], k: ScalarCurvature, series: Array
) -> Float[Array, "..."]:
    """``_artan_k_pair`` without its Taylor branch, for a caller whose own ``series`` mask covers the rows it selects."""
    sqrt_abs_k = _sqrt_abs_k(k, series)
    neg = asinh(sqrt_abs_k * s) / sqrt_abs_k
    pos = jnp.arctan(sqrt_abs_k * r) / sqrt_abs_k
    return jnp.where(jnp.asarray(k) > 0, pos, neg)


def _sin_k_half_dist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``s = ‖x - y‖/√(B_x·B_y)``, floored at ``MIN_NORM``, for ``_artan_k_pair`` in ``_geodesic``.

    The three squared norms are reduced exactly as ``_addition`` reduces them for ``(-x) ⊕ y``, so
    XLA computes each once for both. The caller divides by the Möbius-difference norm floored at
    ``MIN_NORM``; flooring ``s`` the same way keeps ``tan_κ⁻¹(r)/r = 1`` and the Jacobian in ``y``
    (``t·I`` for the geodesic) at ``y = x``. The floor is on the square, so the root never meets an
    exact 0, whose infinite derivative would reach the gradient as ``0·inf``.
    """
    neg_x = -x
    diff_D = neg_x + y
    diff_sqnorm = jnp.dot(diff_D, diff_D, precision=MATMUL_PRECISION)
    x_sqnorm = jnp.dot(neg_x, neg_x, precision=MATMUL_PRECISION)
    y_sqnorm = jnp.dot(y, y, precision=MATMUL_PRECISION)
    b_prod = (1.0 - c * x_sqnorm) * (1.0 - c * y_sqnorm)
    return jnp.sqrt(floor_at(diff_sqnorm / b_prod, MIN_NORM**2))


# ---------------------------------------------------------------------------
# Manifold operations (single point, shape (dim,)). Each takes the signed `c` and sets k = -c.
# ---------------------------------------------------------------------------


def _origin_norms(v: Float[Array, "... dim"], c: ScalarCurvature) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """``(c‖v‖², √|c|·‖v‖)`` for the origin maps: the signed series argument and the closed-form root.

    ``c‖v‖²`` is a polynomial in ``v`` and ``c``, which keeps ``_tanhc`` and its siblings smooth at
    ``v = 0`` and across ``c = 0``. The root uses the max-scaled norm because ``v`` is unbounded (a
    tangent vector, or a point of the ``c < 0`` chart near the antipode) and ``‖v‖²`` overflows float32
    past coordinate 1.8e19. ``|c|`` is set to 1 wherever the series is selected, so ``√|c|`` is never
    differentiated at ``c = 0``. Both keep the last axis: a ``(B, dim)`` input gets per-row scalars.
    """
    v_sq, v_norm = _safe_sq_norm_and_norm(v)
    z_sq = c * v_sq[..., None]
    abs_c = jnp.where(_origin_series_mask(z_sq), jnp.ones_like(z_sq), jnp.abs(c))
    return z_sq, jnp.sqrt(abs_c) * v_norm[..., None]


def _signed_origin_ratio(
    z_sq: Float[Array, "..."], z: Float[Array, "..."], c: ScalarCurvature, hyperbolic, spherical
) -> Float[Array, "..."]:
    """``hyperbolic(c‖v‖²)`` for ``c > 0``, ``spherical(-c‖v‖²)`` for ``c ≤ 0``: one ratio smooth across ``c = 0``.

    The two series are reflections of each other (``_tanc(w) = _tanhc(-w)``), so value and every
    derivative agree from both sides of ``c = 0``. Each branch gets 0 where the other is selected.
    """
    hyp = jnp.asarray(c) > 0
    zero = jnp.zeros_like(z_sq)
    return jnp.where(hyp, hyperbolic(jnp.where(hyp, z_sq, zero), z), spherical(jnp.where(hyp, zero, -z_sq), z))


def _scalar_mul(r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """κ-scalar multiplication ``r ⊗_κ x = tan_κ(r·tan_κ⁻¹(‖x‖))·x/‖x‖`` (paper Eq. 3, ``κ = -c``).

    Near ``x = 0`` the factor is the series ``r·g(z²)·f(r²·z²·g(z²)²)`` in the signed ``z² = c‖x‖²``
    (``f``, ``g`` = ``_tanhc``, ``_artanhc`` for ``c > 0`` and ``_tanc``, ``_arctanc`` for ``c ≤ 0``), so
    every derivative in ``x``, ``r`` and ``c`` is right at ``x = 0``, ``r = 0`` and across ``c = 0``.
    Past the series seam it is the closed form.
    """
    z_sq, z = _origin_norms(x, c)
    r = jnp.asarray(r, dtype=x.dtype)

    def hyperbolic(w_sq, w):
        return _scalar_mul_ratio(r, w_sq, w, ratio=_tanhc, inverse_series=_artanhc_series, closed_form=_hyperbolic_scale)

    def spherical(w_sq, w):
        return _scalar_mul_ratio(r, w_sq, w, ratio=_tanc, inverse_series=_arctanc_series, closed_form=_spherical_scale)

    return _proj(_signed_origin_ratio(z_sq, z, c, hyperbolic, spherical) * x, c)


def _hyperbolic_scale(r: Float[Array, "..."], z: Float[Array, "..."]) -> Float[Array, "..."]:
    """``tanh(r·artanh(z))/z``, the ``c > 0`` scalar-multiplication factor at ``z = √c‖x‖``."""
    return tanh(r * atanh(z)) / z


def _spherical_scale(r: Float[Array, "..."], z: Float[Array, "..."]) -> Float[Array, "..."]:
    """``tan(r·arctan(z))/z``, the ``c < 0`` factor at ``z = √|c|‖x‖`` (``tan`` argument unclamped, as in ``_tan_k``)."""
    return jnp.tan(r * jnp.arctan(z)) / z


def _pair_invariants(
    x: Float[Array, "dim"], y: Float[Array, "dim"], diff_sq: Float[Array, ""], c: ScalarCurvature
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """``(B_x·B_y, G)`` of a pair, ``B = 1 - c‖·‖²`` and ``G²`` the Möbius denominator of ``(-x) ⊕ y``.

    Shared by ``_dist`` and ``_sqdist``, which pass their own ``diff_sq = ‖x - y‖²``: ``_dist`` squares a
    max-scaled norm, ``_sqdist`` needs the polynomial. ``G²`` comes from ``_mobius_denominator``, so it does
    not cancel at either sign of ``c`` and has the literal slope in ``c`` at ``c = 0``. ``B`` is not floored:
    it is at least 1 for ``c ≤ 0``, and for ``c > 0`` a point past the cap is read at its own radius.
    """
    x_sqnorm = jnp.dot(x, x, precision=MATMUL_PRECISION)
    y_sqnorm = jnp.dot(y, y, precision=MATMUL_PRECISION)
    b_prod = (1.0 - c * x_sqnorm) * (1.0 - c * y_sqnorm)
    g_sq = _mobius_denominator(x, y, c, sign=-1, x_sqnorm=x_sqnorm, y_sqnorm=y_sqnorm, signed_sum_sqnorm=diff_sq)
    return b_prod, jnp.sqrt(g_sq)


def _dist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance ``d_κ(x, y) = 2·tan_κ⁻¹(‖(-x) ⊕_κ y‖)`` (paper Eq. 4, ``κ = -c``).

    Reduces to ``2‖x - y‖`` as ``c → 0``, since the metric at the origin is ``4·I``. The Möbius
    difference is never formed as a point: it lies at the full pair distance from the origin, which
    float32 cannot store for a far pair even with both inputs well inside the chart. Its norm is
    ``r = ‖x - y‖/G`` with ``G²`` the Möbius denominator, and for ``c > 0`` the distance is
    ``2·asinh(√c‖x - y‖/√(B_x·B_y))/√c``, ``B = 1 - c‖·‖²`` (``_artan_k_pair``), the expression of
    ``Poincare.dist``. What is left is the chart's own floor, the float32 rounding of ``B_x`` and
    ``B_y`` (``eps/B`` relative). ``dist(x, x)`` is an exact 0 with an exactly zero gradient.

    Below the series seam (``|c|·s² < 1/16``, ``s = ‖x - y‖/√(B_x·B_y)``) the value is ``2·s·arsinhc(c·s²)``
    with the Maclaurin series, which ``sqdist`` squares: ``arsinhc(-w²) = arcsin(w)/w`` covers ``c < 0``, and
    ``2‖x - y‖`` is ``c = 0``. The closed forms' derivative in ``c`` is a difference of two terms near 1, with
    relative error about ``eps/(|c|·s²)``, and the Taylor branch of ``_artan_k_pair`` takes over only below
    ``|c| = 1e-5`` (float32). Above the seam that branch is never selected, since there ``|c|·r² ≥ 1/17``,
    so the closed forms are called without it.
    """
    # `safe_norm`: exact 0 and zero VJP at x == y, and no overflow in the unbounded c < 0 chart.
    num = safe_norm(y - x)
    num_sq = num * num
    b_prod, denom = _pair_invariants(x, y, num_sq, c)
    sqrt_bb = jnp.sqrt(b_prod)
    u_sq = c * (num_sq / b_prod)  # signed
    series = _origin_series_mask(u_sq)  # False on NaN: a NaN pair takes the closed form and stays NaN
    near = 2.0 * (num / sqrt_bb) * _arsinhc_series(jnp.where(series, u_sq, jnp.zeros_like(u_sq)))
    # Where the series is selected `_artan_k_pair_closed` takes √|c| = 1, so its derivatives stay finite; the Möbius
    # denominator is positive there (|u²| < 1/16).
    return jnp.where(series, near, 2.0 * _artan_k_pair_closed(num / denom, num / sqrt_bb, -c, series))


def _sqdist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared geodesic distance ``d_κ(x, y)² = 4·s²·arsinhc(c·s²)²``, ``s² = ‖x - y‖²/(B_x·B_y)``, at every sign of ``c``.

    With ``u² = c·s²``: for ``c > 0``, ``u² = sinh²(√c·d/2)`` and ``d = 2·arcsinh(u)/√c``; for ``c < 0``,
    ``u² = -sin²(√|c|·d/2)``, and ``arsinhc(-w²) = arcsin(w)/w`` is the same analytic function; at ``c = 0`` the
    value is ``4‖x - y‖²``. Below the series seam (``|u²| < 1/16``) it is the rational ``s²`` times the Maclaurin
    series of ``arsinhc``, squared: no root, so it is exactly 0 at ``x == y``, its Hessian there is ``2·λ_x²·I``, twice
    the metric, and every derivative in ``c`` is smooth across ``c = 0``. Above the seam it is ``_dist``'s
    expression squared, from the same pieces: ``asinh`` of ``s`` for ``c > 0``, which has no ceiling, and
    ``arctan`` of the Möbius-difference norm for ``c < 0``, which stays accurate next to the antipode where
    ``arcsin`` does not. A double ``where`` gives the unselected closed form ``‖x - y‖ = 1``, so ``sqrt`` is never
    differentiated at 0. ``_mobius_denominator`` reads the true ``‖x - y‖²``: with 1 in its place it could be
    negative for ``c < 0``. Where the series is selected the true value is positive, since ``|u²| < 1/16`` keeps
    the pair away from the antipode.
    """
    diff_D = y - x
    diff_sq = jnp.dot(diff_D, diff_D, precision=MATMUL_PRECISION)
    b_prod, denom = _pair_invariants(x, y, diff_sq, c)
    s_sq = diff_sq / b_prod
    u_sq = c * s_sq  # signed
    series = _origin_series_mask(u_sq)  # False on NaN: a NaN pair takes the closed form and stays NaN
    zero = jnp.zeros_like(u_sq)
    ratio = _arsinhc_series(jnp.where(series, u_sq, zero))  # its argument is inside the seam
    near = 4.0 * ((s_sq * ratio) * ratio)
    num = jnp.sqrt(jnp.where(series, jnp.ones_like(diff_sq), diff_sq))
    far_dist = 2.0 * _artan_k_pair_closed(num / denom, num / jnp.sqrt(b_prod), -c, series)
    return jnp.where(series, near, far_dist * far_dist)


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance to the origin ``d_κ(0, x) = 2·tan_κ⁻¹(‖x‖)``. Reduces to ``2‖x‖`` as ``c → 0``.

    Below the series seam (``|c|·‖x‖² < 1/16``) it is ``2‖x‖·artanhc(c‖x‖²)`` with the Maclaurin series in the
    signed ``c‖x‖²`` (``arctan(w)/w`` for ``c < 0``), as in ``_dist``; above it, ``_artan_k``'s closed forms,
    whose Taylor branch the series covers.
    """
    k = -c
    # `safe_norm`: exact 0 at the origin, and no 1e-15 floor on a genuinely small radius. Its square is
    # max-scaled too: the c < 0 chart is unbounded.
    x_sq, x_norm = _safe_sq_norm_and_norm(x)
    z_sq = c * x_sq  # signed
    series = _origin_series_mask(z_sq)
    near = 2.0 * x_norm * _artanhc_series(jnp.where(series, z_sq, jnp.zeros_like(z_sq)))
    return jnp.where(series, near, 2.0 * _artan_k_closed(x_norm, k, series))


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map ``exp^κ_x(v) = x ⊕_κ (tan_κ(λ^κ_x‖v‖/2)·v/‖v‖)`` (paper Eq. 6, ``κ = -c``).

    Evaluated by ``_expmap_polar``, the body of ``Poincare.expmap`` too: a series for short steps,
    smooth at ``v = 0`` and across ``c = 0``; a form that does not saturate for long steps at ``c > 0``;
    and a half-angle form with no ``tan`` pole at step angle π for ``c < 0``.
    """
    return _expmap_polar(v, x, c)


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map at the origin ``exp^κ_0(v) = tan_κ(‖v‖)·v/‖v‖``. Reduces to ``v`` as ``c → 0``.

    Evaluated as ``_tanhc(c‖v‖²)·v`` for ``c > 0`` and ``_tanc(-c‖v‖²)·v`` for ``c ≤ 0``, smooth in
    every derivative at ``v = 0`` and across ``c = 0``; the series is used wherever ``|c|‖v‖² < 1/16``.
    """
    z_sq, z = _origin_norms(v, c)
    return _proj(_signed_origin_ratio(z_sq, z, c, _tanhc, _tanc) * v, c)


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """First-order retraction ``retr_x(v) = proj(x + v)`` (used by Euclidean-parameter optimizers)."""
    return _proj(x + v, c)


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map ``log^κ_x(y) = (2/λ^κ_x)·tan_κ⁻¹(‖s‖)·s/‖s‖`` with ``s = (-x) ⊕_κ y`` (paper Eq. 7).

    Evaluated without forming ``s`` or normalizing a direction. With ``d = y - x``, ``B = 1 - c‖·‖²``,
    ``rho = √(B_x/B_y)``, ``q = c‖d‖²/B_x`` and the signed ``u² = q/B_y`` (``sinh²`` of half the scaled
    distance for ``c > 0``, ``-sin²`` of half the angle for ``c < 0``; rational in ``(x, y, c)``)::

        log_x(y) = rho·coef·n,        n = rho·(d - q·x)

    ``n`` is the numerator of ``s`` over ``√(B_x·B_y)``. Both regions run on every input, each fed a
    safe argument where the other is selected:

    - main (``c ≥ 0``, and ``c < 0`` while ``u² > -1/16``): ``coef = arsinhc(u²)/√(1 + u²)``, with
      ``_arsinhc`` in its series for ``|u²| < 1/16``. No root of a quantity that vanishes at ``y = x``,
      so every derivative is right at ``y = x``, at ``x = y = 0`` and across ``c = 0``.
    - far on the sphere (``u² ≤ -1/16``): ``coef = arctanc(-u²·S)·S`` with ``S = ‖d‖²/‖n‖²``, because
      ``1 + u²`` cancels towards the antipode. At the antipode itself ``n = 0`` and the result is NaN:
      the map is singular there.

    For ``c < 0`` with ``4‖y‖² < ‖x‖²`` the direction is spelled ``y - p·x``, ``p = 1 + q`` from its own
    dot product, because ``d - q·x`` cancels for a base point far out in the sphere chart. The two
    spellings are one function, so the switch is no seam for derivatives.

    Dimension key: D manifold dimension.
    """
    c = jnp.asarray(c, dtype=x.dtype)  # the points' dtype decides, also for a Python or float64 c
    diff_D = y - x
    diff_sq = jnp.sum(diff_D * diff_D)
    x_sq = jnp.dot(x, x, precision=MATMUL_PRECISION)
    y_sq = jnp.dot(y, y, precision=MATMUL_PRECISION)
    zero = jnp.zeros_like(x_sq)
    one = jnp.ones_like(x_sq)
    gap_x = 1.0 - c * x_sq  # B_x = 2/λ_x, not floored (see `_pair_invariants`)
    gap_y = 1.0 - c * y_sq
    rho = jnp.sqrt(gap_x / gap_y)
    q = c * diff_sq / gap_x
    u_sq = q / gap_y  # signed; rational in (x, y, c)
    sph_far = u_sq <= -_ORIGIN_SERIES_SEAM  # implies c < 0; False on NaN

    # n = rho·(d - q·x); for c < 0 and 4‖y‖² < ‖x‖² as rho·(y - p·x), p = 1 + q from its own dot product
    xy = jnp.dot(x, y, precision=MATMUL_PRECISION)
    use_y = (c < 0) & (4.0 * y_sq < x_sq)
    # 1 + q without its cancellation. Do not share c*y_sq with gap_y: XLA's CPU backend then fuses it
    # into a multiply-add in one use only, which costs float32 accuracy in the mixed d2/(dc dy) at far
    # pairs near the boundary. The effect depends on the backend.
    p = (1.0 + c * (y_sq - 2.0 * xy)) / gap_x
    num_D = rho * jnp.where(use_y, y, diff_D) - (rho * jnp.where(use_y, p, q)) * x

    # main region; a far-sphere row sees u² = 0 (else sqrt(1 + u²) meets a negative number next to the antipode)
    u_sq_main = jnp.where(sph_far, zero, u_sq)
    coef_main = _arsinhc(u_sq_main) / jnp.sqrt(1.0 + u_sq_main)

    # far on the sphere; every other row sees ‖n‖² = 1 and ‖d‖² = 0, hence S = 0 and tan² = 0 (else ‖n‖² = 0 at y = x)
    num_sq = jnp.where(sph_far, jnp.dot(num_D, num_D, precision=MATMUL_PRECISION), one)
    sec_sq = jnp.where(sph_far, diff_sq, zero) / num_sq  # S = ‖d‖²/‖n‖²; no floor: ‖n‖ = 0 only at the antipode
    coef_far = _arctanc(-u_sq * sec_sq) * sec_sq

    return (rho * jnp.where(sph_far, coef_far, coef_main)) * num_D


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map at the origin ``log^κ_0(y) = tan_κ⁻¹(‖y‖)·y/‖y‖``. Reduces to ``y`` as ``c → 0``.

    ``_artanhc(c‖y‖²)·y`` for ``c > 0``, ``_arctanc(-c‖y‖²)·y`` for ``c ≤ 0``; smooth as ``_expmap_0``.
    """
    # The chart radius is unbounded for c < 0, so the root is max-scaled (see _origin_norms).
    z_sq, z = _origin_norms(y, c)
    return _signed_origin_ratio(z_sq, z, c, _artanhc, _arctanc) * y


def _ptransp(
    v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Parallel transport of ``v`` from ``x`` to ``y``: ``gyr[y, -x]v · λ^κ_x/λ^κ_y``."""
    lambda_x = _conformal_factor(x, c)
    lambda_y = _conformal_factor(y, c)
    return _gyration(y, -x, v, c) * (lambda_x / lambda_y)


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Parallel transport of ``v`` from the origin to ``y``: ``(2/λ^κ_y)·v = (1 - c‖y‖²)·v``."""
    lambda_y = _conformal_factor(y, c)
    return (2.0 / lambda_y) * v


def _tangent_inner(
    u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, ""]:
    """Riemannian inner product ``⟨u, v⟩_x = (λ^κ_x)²·⟨u, v⟩``."""
    lambda_x = _conformal_factor(x, c)
    return lambda_x**2 * jnp.dot(u, v, precision=MATMUL_PRECISION)


def _tangent_norm(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Riemannian norm ``‖v‖_x = λ^κ_x·‖v‖``."""
    lambda_x = _conformal_factor(x, c)
    # `safe_norm`: exact 0 with an exactly-zero VJP at v = 0; returned, not divided by.
    return lambda_x * safe_norm(v)


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Euclidean → Riemannian gradient ``∇_x = ∇^E_x / (λ^κ_x)²``."""
    lambda_x = _conformal_factor(x, c)
    return grad / (lambda_x**2)


def _tangent_proj(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Project ``v`` onto the tangent space at ``x`` (identity: tangent space = ambient space)."""
    return v


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Membership test: ``c‖x‖² < 1 + atol`` for ``c > 0`` (ball); finiteness for ``c ≤ 0`` (all of R^d).

    The dimensionless form ``c‖x‖² < 1`` gives one tolerance the same meaning at every curvature.
    ``atol`` defaults to ``default_atol(x.dtype)`` and has no effect for ``c ≤ 0``.
    """
    x2 = jnp.dot(x, x, precision=MATMUL_PRECISION)
    c_arr = jnp.asarray(c)
    tol = default_atol(x.dtype) if atol is None else atol
    finite = jnp.all(jnp.isfinite(x))
    inside_ball = c_arr * x2 < 1.0 + tol
    return jnp.where(c_arr > 0, inside_ball, finite)


def _is_in_tangent_space(
    v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
) -> Array:
    """Every finite vector is a valid tangent vector (tangent space = ambient space = R^d).

    ``atol`` is accepted for a uniform signature and ignored.
    """
    del x, c, atol
    return jnp.all(jnp.isfinite(v))


def _geodesic(t: Float[Array, ""], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Point at time ``t`` on the geodesic ``x → y``: ``gamma(t) = x ⊕_κ (t ⊗_κ ((-x) ⊕_κ y))`` (paper Eq. 5).

    ``t ⊗ v`` for ``v = (-x) ⊕ y`` is ``_scalar_mul`` written out, with the half distance
    ``tan_κ⁻¹(‖v‖)`` from ``_artan_k_pair``, which for ``c > 0`` reads ``‖x - y‖/√(B_x·B_y)`` instead
    of ``‖v‖``: ``v`` lies at the full pair distance ``d`` and is capped in float32 for a far pair, and
    only its direction survives the cap. The intermediate ``t ⊗ v`` lies at radius ``t·d`` and is
    capped past the ceiling (``√c·t·d ≈ 12.6`` in float32 at every ``c``); ``t = 1/2`` stays inside
    for every pair of representable points, ``t`` near 1 or past it on a far pair does not.
    """
    k = -c
    v = _addition(-x, y, c)
    # `safe_norm` + `floor_at`, as in `_scalar_mul`: `v_norm` divides below, so the floor stays.
    v_norm = floor_at(safe_norm(v)[..., None], MIN_NORM)
    half_dist = _artan_k_pair(v_norm, _sin_k_half_dist(x, y, c), k)
    tv = _proj(_tan_k(t * half_dist, k) * (v / v_norm), c)
    return _addition(x, tv, c)


def _geodesic_unit(
    t: Float[Array, ""], x: Float[Array, "dim"], u: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Unit-speed geodesic ``gamma(t) = x ⊕_κ (tan_κ(t/2)·u/‖u‖)`` from ``x`` in direction ``u``."""
    k = -c
    # `safe_norm` + `floor_at`: `u_norm` divides on the next line, so the floor stays.
    u_norm = floor_at(safe_norm(u)[..., None], MIN_NORM)
    second_term = _tan_k(t / 2.0, k) * (u / u_norm)
    return _addition(x, second_term, c)


def _antipode(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Antipode: for ``c < 0`` the point diametrically opposite ``x``, for ``c ≥ 0`` simply ``-x``.

    On the sphere it is the inversion ``x/(c·‖x‖²)`` through the circle of radius ``1/√|c|``, an exact
    involution. Do not route it through ``geodesic_unit``: that evaluates ``tan`` at its pole and feeds
    the Taylor series an argument outside its range for small ``|c|``. ``dist(x, antipode(x))`` is an
    unavoidable ``0/0`` of the chart (as in geoopt). The antipode of the origin is the point at
    infinity, returned as ``inf`` in every coordinate (``dist_0`` reads it at ``π/√|c|``); as ``c → 0⁻``
    the antipode diverges."""
    c_arr = jnp.asarray(c)
    is_spherical = c_arr < 0
    # (x/r)/(c·r) with r = ‖x‖: nothing is squared, so a far point does not overflow float32, and a tiny
    # one is inverted exactly. Rows that do not invert (c ≥ 0, or the origin) divide by r = 1 and a
    # benign curvature instead (double `where`), so no NaN gradient leaks through the `where`s.
    r = safe_norm(x)[..., None]
    nonzero = r > 0
    r_safe = jnp.where(is_spherical & nonzero, r, jnp.ones_like(r))
    safe_c = jnp.where(is_spherical, c_arr, -jnp.ones_like(c_arr))
    spherical = jnp.where(nonzero, (x / r_safe) / (safe_c * r_safe), jnp.full_like(x, jnp.inf))
    return jnp.where(is_spherical, spherical, -x)


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class Stereographic(ManifoldBase):
    """κ-stereographic model (Bachmann et al. 2020): one manifold for every sign of the curvature.

    The signed curvature ``c`` gives sectional curvature ``-c``: ``c > 0`` is the Poincaré ball
    ``‖x‖ < 1/√c``, ``c = 0`` flat space, ``c < 0`` the stereographic projection of the sphere (all
    of R^d). The paper's ``κ`` is ``-c``. The metric is ``(2/(1 - c‖x‖²))²·I``, so at ``c = 0`` it is
    ``4·I``: ``dist``, ``dist_0`` and ``tangent_norm`` tend to twice their Euclidean values, while
    ``addition``, ``expmap`` and ``logmap`` tend to ``x + y``, ``x + v`` and ``y - x``. Use
    ``Euclidean`` for flat geometry without the factor. Bachmann et al. recommend float64; prefer it
    for distances ≳ 7 near the hyperbolic boundary or for spherical points near the ``tan`` pole,
    while float32 is fine for moderate points.

    Parameters
    ----------
    dtype : jnp.dtype, optional
        Dtype of every computation (default: ``jnp.float32``; float64 recommended).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import Stereographic
    >>> m = Stereographic(dtype=jnp.float64)
    >>> x, y = jnp.array([0.1, 0.2]), jnp.array([0.3, 0.4])
    >>> d_hyp = m.dist(x, y, c=1.0)      # hyperbolic
    >>> d_sph = m.dist(x, y, c=-1.0)     # spherical
    """

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The origin, the zero vector of length ``dim``, in the manifold's dtype.

        ``c`` does not move it; it is taken so that every model's ``origin`` has the same signature.
        """
        del c
        return jnp.zeros(_point_dim(dim), dtype=self.dtype)

    def proj(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project point onto the manifold (identity for ``c ≤ 0``)."""
        return _proj(self._cast(x), self._cast_c(c))

    def conformal_factor(self, x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... 1"]:
        """Conformal factor ``λ^κ_x = 2/(1 - c‖x‖²)``, batch-compatible over arbitrary leading dims."""
        return _conformal_factor_batch(self._cast(x), self._cast_c(c))

    def gyration(
        self, x: Float[Array, "dim"], y: Float[Array, "dim"], z: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Gyration ``gyr[x, y]z``."""
        return _gyration(self._cast(x), self._cast(y), self._cast(z), self._cast_c(c))

    def addition(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """κ-Möbius gyrovector addition ``x ⊕_κ y`` (paper Eq. 2)."""
        return _addition(self._cast(x), self._cast(y), self._cast_c(c))

    def gyro_difference(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """κ-Möbius gyro-difference ``(⊖x) ⊕ y`` with ``⊖x = -x``: the point ``y`` seen from ``x`` moved to the origin.

        ``addition`` at ``(-x, y)``, regrouped so that two close points give a small result without the
        ``1 - c⟨x, y⟩`` cancellation; at ``c = 0`` it is ``y - x``. For ``c > 0`` its norm is
        ``tanh(√c·d(x, y)/2)/√c`` up to the ball's ceiling, a scaled distance ``√c·d(x, y)`` of about
        12.65 in float32 and 27.73 in float64 at every ``c``. A pair farther apart gives a point capped at
        that radius, so ``dist_0(gyro_difference(x, y)) < dist(x, y)``, and no error is raised.
        """
        return _addition(-self._cast(x), self._cast(y), self._cast_c(c))

    def scalar_mul(self, r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """κ-scalar multiplication ``r ⊗_κ x`` (paper Eq. 3)."""
        x = self._cast(x)
        r_cast = jnp.asarray(r, dtype=x.dtype)
        return _scalar_mul(r_cast, x, self._cast_c(c))

    def dist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Geodesic distance ``d_κ(x, y)`` (paper Eq. 4). Note ``→ 2‖x - y‖`` as ``c → 0``."""
        return _dist(self._cast(x), self._cast(y), self._cast_c(c))

    def dist_0(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Geodesic distance to the origin ``d_κ(0, x)``.

        Note ``→ 2‖x‖`` as ``c → 0``.
        """
        return _dist_0(self._cast(x), self._cast_c(c))

    def sqdist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared geodesic distance ``d_κ(x, y)²``, at every sign of ``c``.

        Computes ``4·s²·arsinhc(c·s²)²`` with ``s² = ‖x - y‖²/((1 - c‖x‖²)(1 - c‖y‖²))`` and
        ``arsinhc(t) = arcsinh(√t)/√t``, extended analytically to ``t < 0``, where it is ``arcsin(√-t)/√-t``.
        This is the square of ``dist`` for ``c > 0`` and ``c < 0``, and ``4‖x - y‖²`` at ``c = 0``. Use it for
        squared distances in losses and second-order methods. At a coincident pair its Hessian is twice the
        metric, ``2·λ^κ_x²·I``, while ``dist(x, y, c) ** 2`` has Hessian 0 there, because ``dist`` has a kink at
        ``x == y`` where its value and gradient are 0. Close pairs take a series without a root, which is
        smooth in ``c`` across 0; farther pairs take ``dist``'s expression, squared, with its accuracy.

        Parameters
        ----------
        x : Array, shape (dim,)
            Point of the model.
        y : Array, shape (dim,)
            Point of the model.
        c : float or Array
            Signed curvature: hyperbolic for ``c > 0``, flat at 0, spherical for ``c < 0``.

        Returns
        -------
        Array, scalar
            ``d_κ(x, y)²``.
        """
        return _sqdist(self._cast(x), self._cast(y), self._cast_c(c))

    def expmap(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map ``exp^κ_x(v)`` (paper Eq. 6)."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map at the origin ``exp^κ_0(v)``."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def retraction(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """First-order retraction ``proj(x + v)``."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    def logmap(self, y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map ``log^κ_x(y)`` (paper Eq. 7)."""
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map at the origin ``log^κ_0(y)``."""
        return _logmap_0(self._cast(y), self._cast_c(c))

    def ptransp(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Parallel transport ``v`` from ``x`` to ``y``."""
        return _ptransp(self._cast(v), self._cast(x), self._cast(y), self._cast_c(c))

    def ptransp_0(self, v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Parallel transport ``v`` from the origin to ``y``."""
        return _ptransp_0(self._cast(v), self._cast(y), self._cast_c(c))

    def tangent_inner(
        self, u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Riemannian inner product ``⟨u, v⟩_x``."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Riemannian norm ``‖v‖_x``."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(self, grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Euclidean → Riemannian gradient."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    def tangent_proj(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project ``v`` onto the tangent space at ``x`` (identity)."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def is_in_manifold(self, x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Check whether ``x`` lies on the manifold (``atol`` default: ``default_atol``)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check that ``v`` has finite entries (the tangent space is all of R^d)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)

    def geodesic(
        self, t: Float[Array, ""], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Point at time ``t`` on the geodesic through ``x`` and ``y`` (paper Eq. 5)."""
        x = self._cast(x)
        t_cast = jnp.asarray(t, dtype=x.dtype)
        return _geodesic(t_cast, x, self._cast(y), self._cast_c(c))

    def geodesic_unit(
        self, t: Float[Array, ""], x: Float[Array, "dim"], u: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Point at time ``t`` on the unit-speed geodesic from ``x`` in direction ``u``."""
        x = self._cast(x)
        t_cast = jnp.asarray(t, dtype=x.dtype)
        return _geodesic_unit(t_cast, x, self._cast(u), self._cast_c(c))

    def antipode(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Antipode of ``x`` (diametrically-opposite point for ``c < 0``; ``-x`` otherwise)."""
        return _antipode(self._cast(x), self._cast_c(c))
