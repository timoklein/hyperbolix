"""Beltrami-Klein ball: the ball ``c‖x‖² < 1``, sectional curvature ``-c``.

The model is included for completeness, with cancellation-free closed forms and plain autodiff (no
custom derivatives). Geodesics are straight chords, and the metric is not conformal::

    g_x(u, v) = (u·v)/g_x + c(x·u)(x·v)/g_x²,     g_x := 1 - c‖x‖²  (the boundary gap)

The isometry to the hyperboloid ``-X₀² + ‖X_s‖² = -1/c`` is ``X = (1/(√c·√g_x), x/√g_x)``, so
``1/√g_x`` is the Einstein Lorentz factor ``gamma_x``. The gyrovector structure is Einstein
addition ``⊕_E``; scalar multiplication and ``expmap_0`` are Poincaré's formulas.

Every two-point quantity is built from ``w = y - x`` and the sum of non-negative terms::

    N  = g_x‖w‖² + c(x·w)²,          S² = c·N/(g_x·g_y) = sinh²(√c·d(x, y))

which never forms the cancelling ``1 - c x·y`` or ``‖x‖²‖y‖² - (x·y)²`` of the literal formulas
(Zhang et al. 2026, App. Eqs. 12 and 14, with the Lagrange identity).

Dimension key:
    N: number of points (``einstein_midpoint`` only)
    D: manifold dimension (``dim``)

References
----------
Zhang et al. "Klein Hyperbolic Metric Learning." ICML 2026.
Mao et al. "Klein Model for Hyperbolic Neural Networks." arXiv:2410.16813 (2024).
Ungar. "A Gyrovector Space Approach to Hyperbolic Geometry." 2009.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import (
    _arsinhc,
    _arsinhc_series,
    _origin_far_c,
    _origin_series_mask,
    asinh,
    floor_at,
    safe_hypot_norm,
    safe_norm,
    safe_sqrt,
)
from ..utils.precision import MATMUL_PRECISION
from ._base import ManifoldBase, _point_dim, default_atol
from ._gyrovector_core import _boundary_divisor_floor, _proj, _proj_batch
from .hyperboloid import _asinhc
from .poincare import _expmap_0 as _poincare_expmap_0
from .poincare import _scalar_mul as _poincare_scalar_mul
from .protocol import ScalarCurvature

# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _gap(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Boundary gap ``g_x = 1 - c‖x‖² = 1/gamma_x²``, floored below the rounding band of a capped point.

    The chart is Poincaré's ball with Poincaré's cap, so the floor is Poincaré's,
    ``_boundary_divisor_floor``. Do not floor at the gap's analytic value on the cap: capped points
    round below it, and a binding floor zeroes the derivative ``-2c·x``, the dominant term of every
    gradient at a capped point. An unprojected point past the cap (the maps into Klein do not
    project) still meets the floor, which reads it at scaled radius ≈ 6.67 (float32) / 14.21
    (float64) at ``c = 1``.
    """
    x2 = jnp.dot(x, x, precision=MATMUL_PRECISION)
    return floor_at(1.0 - c * x2, _boundary_divisor_floor(x, c))


def _pair(
    x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, "dim"], Float[Array, ""]]:
    """Pair quantities ``(g_x, g_y, w, S²)`` shared by ``_dist``, ``_logmap`` and ``_ptransp``.

    ``w = y - x`` is formed first (exact for close points) and both terms of ``N`` are non-negative,
    so the separation never sits in a difference of O(1) terms; at ``x == y``, ``S²`` is exactly 0.
    """
    g_x = _gap(x, c)
    g_y = _gap(y, c)
    w_D = y - x
    w2 = jnp.dot(w_D, w_D, precision=MATMUL_PRECISION)
    xw = jnp.dot(x, w_D, precision=MATMUL_PRECISION)
    n = g_x * w2 + c * xw * xw
    s2 = c * n / (g_x * g_y)
    return g_x, g_y, w_D, s2


def _xcothx_minus_x(theta: Float[Array, "..."]) -> Float[Array, "..."]:
    """``A(θ) = θ·coth θ - θ = 2θ·e^{-2θ}/(1 - e^{-2θ})`` for finite ``θ ≥ 0``: value 1, slope -1 at 0.

    Below ``(945·eps/2)^(1/6)`` (0.196 in float32, 6.9e-3 in float64), where the first dropped term
    falls under one rounding, the series ``1 - θ + θ²/3 - θ⁴/45`` is used; above it the exponential
    form, which only underflows. Do not use ``2θ/expm1(2θ)``: its derivative is NaN once ``expm1``
    overflows. The exponential form is ``0/0`` at ``θ = 0``, so its argument gets a safe value there
    (double ``where``). At ``θ = inf`` the value is NaN; ``_expmap`` selects around it.
    """
    threshold = (945.0 / 2.0 * float(jnp.finfo(theta.dtype).eps)) ** (1.0 / 6.0)
    small = theta < threshold
    theta_safe = jnp.where(small, jnp.ones_like(theta), theta)
    t2 = theta * theta
    series = 1.0 - theta + t2 / 3.0 - t2 * t2 / 45.0
    e = jnp.exp(-2.0 * theta_safe)
    return jnp.where(small, series, 2.0 * theta_safe * e / (1.0 - e))


# ---------------------------------------------------------------------------
# Gyro-operations
# ---------------------------------------------------------------------------


def _addition(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Einstein gyrovector addition ``x ⊕_E y`` (non-commutative, non-associative).

    Literal form (Ungar 2009; Mao et al. 2024), ``gamma_x = 1/√g_x``::

        x ⊕_E y = (x + y/gamma_x + c·gamma_x/(1 + gamma_x)·(x·y)·x) / (1 + c x·y)

    Evaluated with ``s = x + y`` as ``(√g_x·s + c(x·s)·x/(1 + √g_x)) / (g_x + c(x·s))``: the
    coefficient of ``x`` collapses via ``√g_x + c‖x‖²/(1 + √g_x) = 1``, so at ``y ≈ -x`` nothing
    subtracts two O(1) terms. Algebraically identical to the literal form.
    """
    g_x = _gap(x, c)
    sqrt_g_x = jnp.sqrt(g_x)
    s_D = x + y
    xs = jnp.dot(x, s_D, precision=MATMUL_PRECISION)
    num_D = sqrt_g_x * s_D + (c * xs / (1.0 + sqrt_g_x)) * x
    return _proj(num_D / (g_x + c * xs), c)


def _gyro_difference(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Einstein gyro-difference ``(⊖x) ⊕_E y`` with ``⊖x = -x``.

    ``_addition`` at ``(-x, y)`` with ``s = w = y - x`` formed first::

        (√g_x·w + c(x·w)·x/(1 + √g_x)) / (g_x - c(x·w))

    so two close points give a small result without cancellation (the literal ``addition(-x, y)``
    forms ``1 - c x·y`` near the boundary). Its norm is ``tanh(√c·d(x, y))/√c``.
    """
    g_x = _gap(x, c)
    sqrt_g_x = jnp.sqrt(g_x)
    w_D = y - x
    xw = jnp.dot(x, w_D, precision=MATMUL_PRECISION)
    num_D = sqrt_g_x * w_D + (c * xw / (1.0 + sqrt_g_x)) * x
    return _proj(num_D / (g_x - c * xw), c)


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


def _dist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance ``d(x, y) = arsinh(S)/√c``, ``S² = c·N/(g_x·g_y)``.

    The same function as Zhang et al. 2026 Eq. 4, ``artanh(√c‖(-x) ⊕_E y‖)/√c``, and as the
    hyperboloid ``arcosh(-c⟨X, Y⟩_L)/√c``; see the module docstring for the derivation. ``arsinh``
    needs no domain clamp and ``S`` is linear in ``‖w‖``, so short distances keep full relative
    accuracy. ``safe_sqrt`` gives ``d(x, x) = 0`` exactly with a zero (finite) gradient.

    Below the series seam (``S² < 1/16``) the value is ``√q·arsinhc(S²)``, ``q = N/(g_x·g_y)``, with the
    Maclaurin series of ``arsinhc``, and ``‖x - y‖`` at ``c = 0``: the closed form's derivative in ``c`` is a
    difference of two terms near 1, with relative error about ``eps/S²``. A double ``where`` gives the closed
    form ``S² = 1`` and ``c = 1`` where the series is selected, so ``sqrt`` is never differentiated at 0.
    """
    g_x = _gap(x, c)
    g_y = _gap(y, c)
    w_D = y - x
    w2 = jnp.dot(w_D, w_D, precision=MATMUL_PRECISION)
    xw = jnp.dot(x, w_D, precision=MATMUL_PRECISION)
    n = g_x * w2 + c * xw * xw
    g_prod = g_x * g_y
    s2 = c * n / g_prod
    series = _origin_series_mask(s2)  # False on NaN: a NaN pair takes the closed form and stays NaN
    near = safe_sqrt(n / g_prod) * _arsinhc_series(jnp.where(series, s2, jnp.zeros_like(s2)))
    far = asinh(jnp.sqrt(jnp.where(series, jnp.ones_like(s2), s2))) / jnp.sqrt(_origin_far_c(s2, c))
    return jnp.where(series, near, far)


def _sqdist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared geodesic distance ``d(x, y)² = q·arsinhc(S²)²``, with ``q = N/(g_x·g_y)`` and ``S² = c·q``.

    ``_dist`` is ``arsinh(S)/√c``, and ``arsinh(S)² = S²·arsinhc(S²)²``, so ``d² = q·arsinhc(S²)²`` without a
    division by ``c``. Below the series seam (``S² < 1/16``) the value is the rational ``q``, a sum of
    non-negative terms over the gaps, times the Maclaurin series of ``arsinh(S)/S``, squared: no root, so it is
    exactly 0 at ``x == y`` and its Hessian there is twice the Klein metric. Above the seam it is ``_dist``
    squared, from ``_pair``'s pieces in ``_pair``'s spelling, so far pairs keep ``dist``'s accuracy. A double
    ``where`` gives the unselected closed form ``S² = 1`` and ``c = 1``, so ``sqrt`` is never differentiated at 0,
    at a coincident pair or at ``c = 0``, where the value is the flat ``‖x - y‖²``.
    """
    g_x = _gap(x, c)
    g_y = _gap(y, c)
    w_D = y - x
    w2 = jnp.dot(w_D, w_D, precision=MATMUL_PRECISION)
    xw = jnp.dot(x, w_D, precision=MATMUL_PRECISION)
    n = g_x * w2 + c * xw * xw
    g_prod = g_x * g_y
    s2 = c * n / g_prod
    series = _origin_series_mask(s2)  # False on NaN: a NaN pair takes the closed form and stays NaN
    zero = jnp.zeros_like(s2)
    ratio = _arsinhc_series(jnp.where(series, s2, zero))  # its argument is below the seam
    near = (jnp.where(series, n / g_prod, zero) * ratio) * ratio
    far_dist = asinh(jnp.sqrt(jnp.where(series, jnp.ones_like(s2), s2))) / jnp.sqrt(_origin_far_c(s2, c))
    return jnp.where(series, near, far_dist * far_dist)


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Distance from the origin, ``arsinh(√c‖x‖/√g_x)/√c`` (``= artanh(√c‖x‖)/√c``, ``_dist`` at ``0``).

    Below the series seam (``s² = c‖x‖²/g_x < 1/16``) it is ``(‖x‖/√g_x)·arsinhc(s²)`` with the series, as
    in ``_dist``, and ``‖x‖`` at ``c = 0``.
    """
    x_norm = safe_norm(x)
    g_x = _gap(x, c)
    s_sq = c * jnp.dot(x, x, precision=MATMUL_PRECISION) / g_x
    series = _origin_series_mask(s_sq)
    near = x_norm / jnp.sqrt(g_x) * _arsinhc_series(jnp.where(series, s_sq, jnp.zeros_like(s_sq)))
    sqrt_c = jnp.sqrt(_origin_far_c(s_sq, c))
    return jnp.where(series, near, asinh(sqrt_c * x_norm / jnp.sqrt(g_x)) / sqrt_c)


# ---------------------------------------------------------------------------
# Exp / log maps
# ---------------------------------------------------------------------------


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map ``exp_x(v) = x + v / (θ·coth θ + u)``, ``θ = √c·‖v‖_x``, ``u = c(x·v)/g_x``.

    Geodesics are chords, so ``exp_x(v)`` lies on the ray ``x + t·v``; the scalar is the hyperboloid
    geodesic pulled back through the isometry. The denominator is formed as a sum of two non-negative
    terms, ``A = θ·coth θ - θ`` (``_xcothx_minus_x``) and ``B = θ + u``. For an inward step (``u < 0``)
    ``B`` cancels, so it is formed as ``q/(θ - u)`` with ``q = θ² - u² = c‖v‖²/g_x``. Both forms of
    ``B`` are the same function; the double ``where`` keeps the untaken one finite in reverse mode.

    Zhang et al.'s reference code omits the ``c`` in the second denominator term, which is Mao et
    al.'s formula for ``c = 1``; this form holds at every ``c``. A tangent vector past coordinate
    ~1.8e19 overflows float32 and returns the base point ``x`` with a NaN gradient.
    """
    g_x = _gap(x, c)
    xv = jnp.dot(x, v, precision=MATMUL_PRECISION)
    v2 = jnp.dot(v, v, precision=MATMUL_PRECISION)
    m = c * xv
    r = jnp.sqrt(c) * safe_sqrt(g_x * v2 + m * xv)  # g_x·θ
    theta = r / g_x
    inward = xv < 0
    den_in = jnp.where(inward, r - m, jnp.ones_like(r))  # g_x·(θ - u), a sum of positives when inward
    b = jnp.where(inward, c * v2 / den_in, (r + m) / g_x)  # θ + u
    den = jnp.where(theta < jnp.inf, _xcothx_minus_x(theta) + b, theta)
    return _proj(x + v / den, c)


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """``exp_0(v) = tanh(√c‖v‖)·v/(√c‖v‖)``.

    Identical to Poincaré's: the Klein metric at the origin is ``I`` and a point at distance ``d`` has
    ``√c‖x‖ = tanh(√c·d)``, where Poincaré has ``4·I`` and ``tanh(√c·d/2)``; the factors of 2 cancel.
    """
    return _poincare_expmap_0(v, c)


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Retraction ``proj(x + v)`` — the first-order approximation of ``_expmap``."""
    return _proj(x + v, c)


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map ``log_x(y) = d(x, y)·w/‖w‖_x = arsinhc(S)·√(g_x/g_y)·w``.

    The direction is the chord ``w = y - x`` (geodesics are straight) and ``‖w‖_x = √N/g_x``, so
    ``d/‖w‖_x`` collapses to ``arsinh(S)/S·√(g_x/g_y)``. ``_asinhc`` is analytic at ``S = 0``, so
    no origin or coincidence special case is needed and the gradient at ``y = x`` is finite.
    """
    g_x, g_y, w_D, s2 = _pair(x, y, c)
    return _asinhc(safe_sqrt(s2)) * jnp.sqrt(g_x / g_y) * w_D


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """``log_0(y) = arsinhc(s)·y/√g_y``, ``s = √c‖y‖/√g_y`` (``_logmap`` at ``x = 0``)."""
    # Last-axis reductions with `keepdims` rather than `_gap`'s `jnp.dot`, so a `(B, dim)` input gives
    # per-row results; the gap takes `_gap`'s floor.
    # The series takes s² = c‖y‖²/g_y, smooth in y and c, so every derivative is right at y = 0 (the
    # root s has a zero derivative there). The closed form, from s² = 1/16 up, keeps the root; `c` in
    # it is set to 1 where the series is selected, so `c = 0` has a finite c-gradient.
    y2 = jnp.sum(y**2, axis=-1, keepdims=True)
    g_y = floor_at(1.0 - c * y2, _boundary_divisor_floor(y, c))
    sqrt_g_y = jnp.sqrt(g_y)
    s_sq = c * y2 / g_y
    s = jnp.sqrt(_origin_far_c(s_sq, c)) * safe_norm(y)[..., None] / sqrt_g_y
    return _arsinhc(s_sq, s) * y / sqrt_g_y


# ---------------------------------------------------------------------------
# Parallel transport
# ---------------------------------------------------------------------------


def _ptransp(
    v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Parallel transport along the chord from ``x`` to ``y``: ``√(g_y/g_x)·(v - κ·w)``.

    ``κ = [c(x·v)/g_x + c(y·v)/√(g_x·g_y)] / (1 + cosh(√c·d))`` with ``cosh(√c·d) = √(1 + S²)``;
    the hyperboloid transport ``V + ⟨Y, V⟩_L/(1/c - ⟨X, Y⟩_L)·(X + Y)`` pulled back through the
    isometry. Preserves the Klein metric.
    """
    g_x, g_y, w_D, s2 = _pair(x, y, c)
    xv = jnp.dot(x, v, precision=MATMUL_PRECISION)
    yv = jnp.dot(y, v, precision=MATMUL_PRECISION)
    kappa = (c * xv / g_x + c * yv / jnp.sqrt(g_x * g_y)) / (1.0 + jnp.sqrt(1.0 + s2))
    return jnp.sqrt(g_y / g_x) * (v - kappa * w_D)


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Transport from the origin: ``√g_y·v - c(y·v)·√g_y/(1 + √g_y)·y`` (``_ptransp`` at ``x = 0``)."""
    sqrt_g_y = jnp.sqrt(_gap(y, c))
    yv = jnp.dot(y, v, precision=MATMUL_PRECISION)
    return sqrt_g_y * v - (c * yv * sqrt_g_y / (1.0 + sqrt_g_y)) * y


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------


def _tangent_inner(
    u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, ""]:
    """Klein metric ``g_x(u, v) = [g_x(u·v) + c(x·u)(x·v)] / g_x²``."""
    g_x = _gap(x, c)
    uv = jnp.dot(u, v, precision=MATMUL_PRECISION)
    xu = jnp.dot(x, u, precision=MATMUL_PRECISION)
    xv = jnp.dot(x, v, precision=MATMUL_PRECISION)
    return (g_x * uv + c * xu * xv) / (g_x * g_x)


def _tangent_norm(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``‖v‖_x = sqrt(g_x‖v‖² + c(x·v)²)/g_x``.

    ``safe_hypot_norm``: ``v`` is unbounded, so no overflow, and an exact 0 with zero VJP at ``v = 0``.
    """
    g_x = _gap(x, c)
    xv = jnp.dot(x, v, precision=MATMUL_PRECISION)
    return safe_hypot_norm(jnp.sqrt(g_x) * v, jnp.sqrt(c) * xv) / g_x


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Riemannian gradient via the inverse Klein metric: ``g_x·(grad - c(x·grad)·x)``."""
    g_x = _gap(x, c)
    xg = jnp.dot(x, grad, precision=MATMUL_PRECISION)
    return g_x * (grad - (c * xg) * x)


def _tangent_proj(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity: the ball is an open subset of R^d, so ``T_x K = R^d``."""
    del x, c
    return v


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """``c‖x‖² < 1 + atol`` — the dimensionless form of Poincaré's check (same ball, same ``_proj``)."""
    x_sqnorm = jnp.dot(x, x, precision=MATMUL_PRECISION)
    tol = default_atol(x.dtype) if atol is None else atol
    return c * x_sqnorm < 1.0 + tol


def _is_in_tangent_space(
    v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
) -> Array:
    """``T_x K = R^d``, so the only check is that every entry of ``v`` is finite."""
    del x, c, atol
    return jnp.all(jnp.isfinite(v))


# ---------------------------------------------------------------------------
# Einstein extras
# ---------------------------------------------------------------------------


def _lorentz_factor(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Einstein Lorentz factor ``gamma_x = 1/√(1 - c‖x‖²)`` (the hyperboloid ``√c·X₀``)."""
    return 1.0 / jnp.sqrt(_gap(x, c))


def _einstein_midpoint(
    x_ND: Float[Array, "N dim"], weights_N: Float[Array, "N"] | None, c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Weighted Einstein midpoint ``Σ wᵢ·gammaᵢ·xᵢ / Σ wᵢ·gammaᵢ`` of N Klein points (Ungar 2009).

    Equal to the normalized weighted Lorentz centroid mapped to Klein. With non-negative weights the
    denominator cannot cancel; the numerator can, for points on opposite sides.
    """
    if weights_N is None:
        weights_N = jnp.ones(x_ND.shape[0], dtype=x_ND.dtype)
    x2_N = jnp.einsum("nd,nd->n", x_ND, x_ND, precision=MATMUL_PRECISION)  # (N,)
    g_N = floor_at(1.0 - c * x2_N, _boundary_divisor_floor(x_ND, c))  # (N,), `_gap`'s floor
    wg_N = weights_N / jnp.sqrt(g_N)  # (N,) wᵢ·gammaᵢ
    num_D = jnp.einsum("n,nd->d", wg_N, x_ND, precision=MATMUL_PRECISION)  # (D,)
    return _proj(num_D / jnp.sum(wg_N), c)


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class Klein(ManifoldBase):
    """Beltrami-Klein ball (sectional curvature ``-c``, radius ``1/√c``).

    Points lie in the same ball ``c‖x‖² < 1`` as ``Poincare``'s, but geodesics are straight chords
    and the metric ``g_x(u, v) = (u·v)/g_x + c(x·u)(x·v)/g_x²`` (``g_x = 1 - c‖x‖²``) is not
    conformal. The gyrovector structure is Einstein addition; ``scalar_mul`` and ``expmap_0`` are
    Poincaré's formulas.

    A Klein point at scaled radius ``a = √c·d`` has ``√c‖x‖ = tanh(a)``, where a Poincaré point has
    ``tanh(a/2)``, so with Poincaré's boundary margin the ceiling is half Poincaré's: ``a ≈ 6.3`` in
    float32 and ``≈ 13.9`` in float64, at every ``c``. Below it the two-point operations lose no digits
    to cancellation; the stored gap carries a relative error of ``eps·cosh²(a)``.

    Parameters
    ----------
    dtype : jnp.dtype, optional
        Dtype of every computation (default: ``jnp.float32``).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import Klein
    >>>
    >>> manifold = Klein(dtype=jnp.float64)
    >>> x = jnp.array([0.1, 0.2])
    >>> y = jnp.array([0.3, 0.4])
    >>> d = manifold.dist(x, y, c=1.0)
    >>> dists = jax.vmap(manifold.dist, in_axes=(0, 0, None))(jnp.stack([x, y]), jnp.stack([y, x]), 1.0)

    References
    ----------
    Zhang et al. "Klein Hyperbolic Metric Learning." ICML 2026.
    Mao et al. "Klein Model for Hyperbolic Neural Networks." arXiv:2410.16813 (2024).
    Ungar. "A Gyrovector Space Approach to Hyperbolic Geometry." 2009.
    """

    # -- Projection ----------------------------------------------------------

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The origin, the zero vector of length ``dim``, in the manifold's dtype.

        ``c`` does not move it; it is taken so that every model's ``origin`` has the same signature.
        """
        del c
        return jnp.zeros(_point_dim(dim), dtype=self.dtype)

    def proj(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project a point onto the Klein ball by clipping its norm (same clamp as Poincaré)."""
        return _proj(self._cast(x), self._cast_c(c))

    def proj_batch(self, x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... dim"]:
        """Project batched points onto the ball (arbitrary leading dimensions)."""
        return _proj_batch(self._cast(x), self._cast_c(c))

    # -- Gyro-operations -----------------------------------------------------

    def addition(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Einstein gyrovector addition ``x ⊕_E y``."""
        return _addition(self._cast(x), self._cast(y), self._cast_c(c))

    def gyro_difference(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Einstein gyro-difference ``(⊖x) ⊕_E y``, evaluated without the ``1 - c x·y`` cancellation.

        Mathematically identical to ``addition(-x, y)``; use it when the result is expected much
        closer to the origin than the operands (centering, differences of two close points).
        """
        return _gyro_difference(self._cast(x), self._cast(y), self._cast_c(c))

    def scalar_mul(self, r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Einstein scalar multiplication ``r ⊗ x = tanh(r·artanh(√c‖x‖))·x/(√c‖x‖)``.

        The same formula as Möbius scalar multiplication (Ungar 2009): both scale the origin
        distance by ``r``, and each model's radial coordinate is ``tanh`` of its own multiple of
        that distance.
        """
        x = self._cast(x)
        r_cast = jnp.asarray(r, dtype=x.dtype)
        return _poincare_scalar_mul(r_cast, x, self._cast_c(c))  # type: ignore[arg-type]

    # -- Distance ------------------------------------------------------------

    def dist(
        self,
        x: Float[Array, "dim"],
        y: Float[Array, "dim"],
        c: ScalarCurvature,
    ) -> Float[Array, ""]:
        """Geodesic distance ``arsinh(S)/√c`` between Klein points (single implementation)."""
        return _dist(self._cast(x), self._cast(y), self._cast_c(c))

    def dist_0(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Geodesic distance from the origin."""
        return _dist_0(self._cast(x), self._cast_c(c))

    def sqdist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared geodesic distance ``d(x, y)²``.

        Computes ``q·arsinhc(c·q)²`` with ``q = (g_x‖y - x‖² + c⟨x, y - x⟩²)/(g_x·g_y)``, ``g_x = 1 - c‖x‖²``
        and ``arsinhc(t) = arcsinh(√t)/√t``, which is the square of ``dist``. Use it for squared distances in
        losses and second-order methods. At a coincident pair its Hessian is twice the Klein metric, while
        ``dist(x, y, c) ** 2`` has Hessian 0 there, because ``dist`` has a kink at ``x == y`` where its value
        and gradient are 0. Close pairs take a series without a root; farther pairs take ``dist``'s
        cancellation-free expression, squared, so the accuracy is ``dist``'s up to the ball's ceiling.

        Parameters
        ----------
        x : Array, shape (dim,)
            Point of the Klein ball.
        y : Array, shape (dim,)
            Point of the Klein ball.
        c : float or Array
            Curvature (positive).

        Returns
        -------
        Array, scalar
            ``d(x, y)²``.
        """
        return _sqdist(self._cast(x), self._cast(y), self._cast_c(c))

    # -- Exp / log maps ------------------------------------------------------

    def expmap(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map: tangent vector v at x to the manifold."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map from the origin (the Poincaré formula; see ``_expmap_0``)."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def retraction(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Retraction ``proj(x + v)``."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    def logmap(self, y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map: point y to the tangent space at x."""
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map from the origin."""
        return _logmap_0(self._cast(y), self._cast_c(c))

    # -- Parallel transport --------------------------------------------------

    def ptransp(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Parallel transport of v from x to y."""
        return _ptransp(self._cast(v), self._cast(x), self._cast(y), self._cast_c(c))

    def ptransp_0(self, v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Parallel transport of v from the origin to y."""
        return _ptransp_0(self._cast(v), self._cast(y), self._cast_c(c))

    # -- Metric --------------------------------------------------------------

    def tangent_inner(
        self, u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Klein metric ``g_x(u, v)``."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Riemannian norm ``‖v‖_x``."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(self, grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Convert a Euclidean gradient to the Riemannian gradient (inverse Klein metric)."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    def tangent_proj(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project v onto the tangent space at x (identity)."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def is_in_manifold(self, x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Check ``c‖x‖² < 1 + atol`` (``atol`` default: ``default_atol``)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check that v has finite entries (``T_x K = R^d``, so there is no other constraint)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)

    # -- Einstein extras -----------------------------------------------------

    def lorentz_factor(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Einstein Lorentz factor ``gamma_x = 1/√(1 - c‖x‖²)``, scalar."""
        return _lorentz_factor(self._cast(x), self._cast_c(c))

    def einstein_midpoint(
        self, x_ND: Float[Array, "N dim"], weights_N: Float[Array, "N"] | None, c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Weighted Einstein midpoint ``Σ wᵢ·gammaᵢ·xᵢ / Σ wᵢ·gammaᵢ`` of N points.

        Parameters
        ----------
        x_ND : Array, shape (N, dim)
            Klein points.
        weights_N : Array, shape (N,), or None
            Non-negative weights; ``None`` for uniform weights.
        c : float or Array
            Curvature (positive).

        Returns
        -------
        Array, shape (dim,)
            The midpoint: the normalized weighted Lorentz centroid mapped to Klein.
        """
        weights = None if weights_N is None else self._cast(weights_N)
        return _einstein_midpoint(self._cast(x_ND), weights, self._cast_c(c))
