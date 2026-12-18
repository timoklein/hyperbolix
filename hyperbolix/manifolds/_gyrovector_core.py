"""Curvature-generic Möbius algebra shared by the Poincaré ball and the κ-stereographic model.

Each function serves the Poincaré ball (``c > 0``) and the stereographic model (signed ``c``:
hyperbolic, Euclidean or spherical) with one formula, so a stability fix lands in both models at
once. Operations take a single point of shape ``(dim,)``; batch with ``jax.vmap``. ``_proj_batch``
and ``_conformal_factor_batch`` broadcast over leading dimensions instead.

The pairwise operations stay accurate near the ball's boundary. ``_addition`` and ``_gyration``
regroup their numerator ``A·x + B·y`` as ``(A - B)·x + B·s`` with ``s = x + y``, and
``_mobius_denominator`` forms ``1 ± 2c⟨x,y⟩ + c²‖x‖²‖y‖²`` as a sum of non-negative terms. Do not
restore the textbook forms: their terms cancel near the boundary, and in float32 the result is
rounding noise from scaled radius about 8. ``_expmap_polar`` is the exponential map of both models;
it never forms the ball point ``tanh(θ/2)·v̂/√c`` of the step, whose gap ``1 - tanh(θ/2)`` float
cannot hold for long steps.

Dimension key:
    dim: manifold (ambient == spatial for these models) dimension; D in shape suffixes (``v_D``)
"""

from typing import cast

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import _ORIGIN_SERIES_SEAM, MIN_NORM, _tanhc_series, floor_at, safe_sqrt
from ..utils.precision import MATMUL_PRECISION
from .protocol import ScalarCurvature


def _get_max_norm_eps(x: Float[Array, "dim"]) -> float:
    """Maximum-norm epsilon for the array's dtype (``eps**0.75`` — empirically stable, scales with precision)."""
    return float(jnp.finfo(x.dtype).eps ** 0.75)


def _max_norm(x: Float[Array, "..."], c: ScalarCurvature) -> Float[Array, ""]:
    """Largest row norm ``_proj`` admits: ``(1 - eps**0.75)/√c`` for ``c > 0``, ``1e15`` for ``c ≤ 0``.

    The margin is relative, so a capped point sits at scaled radius ``2·atanh(1 - eps**0.75)``,
    12.65 (float32) / 27.73 (float64), at every ``c``, and ``d dist_0/dc`` of a capped Poincaré point
    is ``-atanh(1 - eps**0.75)/c**1.5``. Do not restore the absolute margin ``1/√c - eps**0.75``: in
    float32 it rounds away for small ``c`` and puts capped points on the boundary. The root reads
    ``c`` itself for every ``c > 0``, however small, and 1 elsewhere, so its derivative at ``c = 0``
    never reaches the ``c``-gradient. Do not floor ``c`` instead: a floor at ``MIN_NORM`` put the cap
    of ``0 < c < 1e-15`` at ``3.2e7``. A caller that knows the norm it is about to produce caps that
    scalar with this bound instead of reducing over its result (``poincare._expmap_0``). Only ``x``'s
    dtype is read, never its values.
    """
    max_norm_eps = _get_max_norm_eps(x)
    c_arr = jnp.asarray(c)
    hyperbolic = c_arr > 0
    inv_sqrt_c = 1.0 / jnp.sqrt(jnp.where(hyperbolic, c_arr, jnp.ones_like(c_arr)))
    return jnp.where(hyperbolic, inv_sqrt_c - max_norm_eps * inv_sqrt_c, jnp.asarray(1e15, dtype=x.dtype))


def _boundary_floor(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Analytic minimum of ``1 - c‖x‖²`` over ``_proj``-projected points, for ``c > 0``.

    With the cap at ``(1 - eps**0.75)/√c`` this is ``2·eps**0.75 - eps**1.5`` at every ``c``: 1.3e-5
    (float32) / 3.6e-12 (float64). ``MIN_NORM = 1e-15`` is no substitute: squared into the Möbius
    denominator, the float64 value is eight orders below it, so a ``MIN_NORM`` floor there clamps
    legitimate pairs from scaled radius about 18. ``_expmap_polar`` tests its cap against this value.
    Divisors floor at half of it, ``_boundary_divisor_floor``, never at it. Built on ``ones_like(|c|)``
    so dtype and weak type follow ``c``; only ``x``'s dtype is read.
    """
    max_norm_eps = _get_max_norm_eps(x)
    one = jnp.ones_like(jnp.abs(jnp.asarray(c)))
    return 2.0 * one * max_norm_eps - one * max_norm_eps**2


def _boundary_divisor_floor(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Floor for a divisor ``1 - c‖x‖²``: half of ``_boundary_floor``, for ``c > 0``.

    The cap rounds the stored coordinates, so the computed ``1 - c‖x‖²`` of a capped point lands a
    few eps on either side of the analytic ``_boundary_floor``. Do not floor at the analytic value:
    a floor that binds returns a constant, which zeroes the radial term ``2c·x/(1 - c‖x‖²)`` of every
    gradient at the point (``dist``'s gradient then has relative error 1.0). Half the analytic value
    sits ``eps**0.75`` below the cap, 54 eps (float32) / 8192 eps (float64) at every ``c``, out of
    reach of any projected point. It binds only for a point that was never projected (past the cap or
    outside the ball), where it keeps the divisor positive and drops the radial term of the point's
    gradients until ``proj`` maps it back.
    """
    return 0.5 * _boundary_floor(x, c)


def _conformal_factor(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Conformal factor ``λ_x = 2 / (1 - c‖x‖²)``.

    For ``c > 0`` the denominator is floored at ``_boundary_divisor_floor``, below the rounding band
    of capped points, so ``∂λ/∂x`` survives there; for ``c ≤ 0`` it is at least 1 and the
    ``MIN_NORM`` floor never binds. ``λ`` grows like ``e^a`` at scaled radius ``a``, so everything
    that reads it shares the ball chart's ceiling (``a ≈ 12.65`` float32 / 27.73 float64 at every
    ``c``); by design there is no guard beyond the floor.
    """
    x2 = jnp.dot(x, x, precision=MATMUL_PRECISION)
    denom = floor_at(1.0 - c * x2, jnp.where(jnp.asarray(c) > 0, _boundary_divisor_floor(x, c), MIN_NORM))
    return 2.0 / denom


def _mobius_denominator(
    x_D: Float[Array, "dim"],
    y_D: Float[Array, "dim"],
    c: ScalarCurvature,
    sign: int,
    x_sqnorm: Float[Array, ""] | None = None,
    y_sqnorm: Float[Array, ""] | None = None,
    signed_sum_sqnorm: Float[Array, ""] | None = None,
    positive_c: bool = False,
) -> Float[Array, ""]:
    """The Möbius denominator ``1 + sign·2c⟨x,y⟩ + c²‖x‖²‖y‖²``, formed without cancellation.

    Near the boundary the result is ``O(e^{-2a})`` while the literal terms are ``O(1)``; in float32
    the literal spelling is rounding noise from scaled radius about 8. Three forms replace it.

    ``c > 0``
        ``B_x·B_y + c‖x + sign·y‖²`` with ``B_x = 1 - c‖x‖²``, equal to the literal one by expansion.
        Both terms are non-negative inside the ball, and as a polynomial in ``(x, y, c)`` it has exact
        derivatives of every order, the origin included. Do not factor it through unit directions
        with floored norms: that gave O(1) gradient errors for operands of norm below ``MIN_NORM``.
    ``c ≤ 0``, ``|t| ≥ 1/4`` with ``t = c‖x‖‖y‖``
        ``(1 + t)² - t·‖x̂ - sign·ŷ‖²``, all terms non-negative, so the spherical antipode
        (``t = -1``, where the denominator is 0) comes out without cancellation.
    ``c ≤ 0``, ``|t| < 1/4``
        The literal polynomial: it is at least ``1/2`` there and cannot cancel, while the factored
        form's second derivatives cancel for a small operand.

    The floor is ``_boundary_divisor_floor`` squared for ``c > 0``, which no projected pair reaches
    and which keeps the result positive for a point outside the ball, and ``MIN_NORM`` for ``c ≤ 0``.

    ``sign``: static ``+1`` (``⊕`` and ``gyr``) or ``-1`` (``(-x) ⊕ y`` in ``dist`` and ``logmap``).
    ``x_sqnorm``, ``y_sqnorm``, ``signed_sum_sqnorm``: ``‖x‖²``, ``‖y‖²`` and ``‖x + sign·y‖²``, if the
    caller already reduced them. ``positive_c``: static promise that ``c > 0``; only the ``c > 0`` form
    is built, where a traced ``c`` otherwise runs both under a ``where``. That form is the same
    polynomial at every ``c``, so a non-positive ``c`` under ``positive_c`` is not wrong, only exposed
    to cancellation at the spherical antipode. ``_gyration`` does not pass ``positive_c``.
    """
    c_arr = jnp.asarray(c)
    if x_sqnorm is None:
        x_sqnorm = jnp.dot(x_D, x_D, precision=MATMUL_PRECISION)
    if y_sqnorm is None:
        y_sqnorm = jnp.dot(y_D, y_D, precision=MATMUL_PRECISION)
    if signed_sum_sqnorm is None:
        signed_sum_D = x_D + sign * y_D
        signed_sum_sqnorm = jnp.dot(signed_sum_D, signed_sum_D, precision=MATMUL_PRECISION)
    # c > 0. Both terms are symmetric in x and y, so `d(x, y) == d(y, x)` holds bitwise.
    positive_denom = (1.0 - c_arr * x_sqnorm) * (1.0 - c_arr * y_sqnorm) + c_arr * signed_sum_sqnorm
    if positive_c:
        return floor_at(positive_denom, _boundary_divisor_floor(x_D, c) ** 2)

    # c ≤ 0 and |t| < 1/4: the literal polynomial. `t² = (c‖x‖²)(c‖y‖²)` needs no root, is 0 at c = 0
    # even when the norms' product overflows, and is symmetric in x and y. It reads `c` through
    # `where(c > 0, 0, c)`: reading `c` itself lets XLA merge `c·‖x‖²` with the c > 0 form's and round
    # that form without its fused multiply-add, which moves c > 0 values by ulps.
    c_nonpos = jnp.where(c_arr > 0, jnp.zeros_like(c_arr), c_arr)
    t_sq = (c_nonpos * x_sqnorm) * (c_nonpos * y_sqnorm)
    # c ≤ 0 and |t| ≥ 1/4: the factored form. Where it is not selected it reads squared norms set to 1
    # (double `where`), so no `0·inf` reaches the `where`s below. The floor sits outside the root
    # because `r_x` divides. `(r_x * r_y)` keeps its parentheses, or the product is not symmetric in x
    # and y.
    use_factored = (c_arr <= 0) & (t_sq >= 0.0625)
    r_x = floor_at(safe_sqrt(jnp.where(use_factored, x_sqnorm, jnp.ones_like(x_sqnorm))), MIN_NORM)
    r_y = floor_at(safe_sqrt(jnp.where(use_factored, y_sqnorm, jnp.ones_like(y_sqnorm))), MIN_NORM)
    signed_t = c_arr * (r_x * r_y)
    negative_gap = 1.0 + signed_t
    # Scalar reciprocals rather than `x_D / r_x`: the division's VJP saves the vector quotient, the
    # multiplication only the scalar.
    negative_w_D = x_D * (1.0 / r_x) - sign * (y_D * (1.0 / r_y))
    # One reduction serves both forms: `‖w‖²` where the factored form is used, `⟨x,y⟩` elsewhere (a
    # separate `⟨x,y⟩` changes XLA's fusion and moves c > 0 `dist` values by an ulp). The `where`
    # selects between the products, not their factors, so the backward pass saves fewer vectors.
    gram = jnp.sum(jnp.where(use_factored, negative_w_D * negative_w_D, x_D * y_D))
    factored_denom = negative_gap * negative_gap - signed_t * gram
    literal_denom = 1.0 + (2.0 * sign) * (c_nonpos * gram) + t_sq
    negative_denom = jnp.where(use_factored, factored_denom, literal_denom)

    denom = jnp.where(c_arr > 0, positive_denom, negative_denom)
    return floor_at(denom, jnp.where(c_arr > 0, _boundary_divisor_floor(x_D, c) ** 2, MIN_NORM))


def _proj(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Clamp ``x`` into the ball ``‖x‖ ≤ _max_norm`` for ``c > 0``; the identity for ``c ≤ 0``."""
    # One reduction over `x`. It overflows float32 past coordinate 1.8e19, where a network is already
    # diverging; the clamp then returns the zero vector, unguarded by design. `keepdims=True` gives a
    # (B, dim) input, which some callers pass, the per-row clamp.
    return _clamp_norm(x, jnp.sum(x**2, axis=-1, keepdims=True), c)


def _clamp_norm(x: Float[Array, "... dim"], sq_norm: Float[Array, "... 1"], c: ScalarCurvature) -> Float[Array, "... dim"]:
    """The clamp of ``_proj`` and ``_proj_batch``, given ``sq_norm = sum(x**2)`` over the last axis.

    The test ``norm > max_norm`` reads a floored root, and no derivative flows through it. The
    division branch takes its norm from a second root of ``sq_norm`` set to 1 wherever the branch is
    not selected (double ``where``). Do not divide by the tested norm: at norms of about 1e-15 to
    1e-13 the second derivative of ``max_norm/norm`` overflows float32 and meets the ``where``'s zero
    cotangent as ``0·inf = NaN``, in ``proj`` and every op it closes. Where the branch is selected the
    two roots are the same number. The second root is a ``safe_sqrt`` because past ``c ≈ 1e30`` the
    branch is selected at the origin itself.
    """
    norm = floor_at(safe_sqrt(sq_norm), MIN_NORM)  # (..., 1)
    max_norm = _max_norm(x, c)
    cond = norm > max_norm
    norm_clamped = floor_at(safe_sqrt(jnp.where(cond, sq_norm, jnp.ones_like(sq_norm))), MIN_NORM)  # (..., 1)
    return jnp.where(cond, x * (max_norm / norm_clamped), x)


def _proj_batch(x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... dim"]:
    """``_proj`` over arbitrary leading dims: ``_proj_batch(X, c)[i] == _proj(X[i], c)``."""
    return _clamp_norm(x, jnp.sum(x**2, axis=-1, keepdims=True), c)


def _addition(
    x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature, positive_c: bool = False
) -> Float[Array, "dim"]:
    """Möbius addition ``x ⊕ y`` at any sign of ``c``.

    The numerator ``A·x + B·y`` (``A = 1 + 2c⟨x,y⟩ + c‖y‖²``, ``B = 1 - c‖x‖²``) is formed as
    ``B·s + c‖s‖²·x`` with ``s = x + y``, using ``A - B = c‖s‖²`` exactly. For a near-antipodal pair at
    the boundary ``A·x`` and ``B·y`` cancel to ``O(B²)``, while the regrouped terms are that size on
    their own. The result gets ``_proj``'s clamp, decided from reductions over the inputs, so the
    unprojected result is never materialized and reduced again under ``jit(vmap)``. ``positive_c``
    (static) promises ``c > 0`` and is passed to ``_mobius_denominator``.

    References:
        Ungar. "A gyrovector space approach to hyperbolic geometry." 2009.
    """
    x2 = jnp.dot(x, x, precision=MATMUL_PRECISION)
    y2 = jnp.dot(y, y, precision=MATMUL_PRECISION)
    s_D = x + y
    s2 = jnp.dot(s_D, s_D, precision=MATMUL_PRECISION)
    xs = jnp.dot(x, s_D, precision=MATMUL_PRECISION)

    coef_b = 1 - c * x2  # B
    coef_g = c * s2  # A - B
    num_D = coef_b * s_D + coef_g * x
    denom = _mobius_denominator(x, y, c, sign=1, x_sqnorm=x2, y_sqnorm=y2, signed_sum_sqnorm=s2, positive_c=positive_c)

    # ‖num‖² expanded in the coefficients that built `num_D`, so the clamp decision matches the vector
    # it scales. An independently derived norm (‖x+y‖/√denom) disagrees near the boundary and can
    # leave a row outside the ball.
    t_ss = coef_b * coef_b * s2
    t_sx = 2 * coef_b * coef_g * xs
    t_xx = coef_g * coef_g * x2
    norm2 = t_ss + t_sx + t_xx
    # `terms` is the rounding scale of that sum and an upper bound on ‖num‖². Where norm2 has no
    # significant bits left (`lost`), fall back to it: over-clamping is safe, a row escaping the ball
    # is not. For y = -x, `norm` is 0 and the row is not clamped; sqrt'(0) reaches no derivative,
    # since `norm` only feeds the test.
    terms = jnp.abs(t_ss) + jnp.abs(t_sx) + jnp.abs(t_xx)
    mach_eps = jnp.finfo(num_D.dtype).eps
    lost = norm2 <= 16 * mach_eps * terms
    norm2_safe = jnp.where(lost, terms, norm2)
    norm = jnp.sqrt(norm2_safe) / denom
    max_norm = _max_norm(num_D, c)
    cond = norm > max_norm
    # The clamp branch divides by its own root of `norm2_safe`, set to 1 where the row is not clamped
    # (double `where`, as in `_clamp_norm`). Dividing by the tested `norm` makes float32 second
    # derivatives NaN for results of norm about 1e-15 to 1e-13 (`0·inf` at the `where`). The floor at 0
    # never binds; it stops XLA rewriting the division into an `rsqrt`, which rounds capped rows
    # differently. Do not test the cap in squared form: it flips the decision for rows on the cap.
    root_clamped = floor_at(jnp.sqrt(jnp.where(cond, norm2_safe, jnp.ones_like(norm2_safe))), 0.0)
    # Rows that are not clamped are multiplied by an exact 1.0, i.e. they are exactly `num_D/denom`.
    scale = jnp.where(cond, max_norm / (root_clamped / denom), jnp.ones_like(norm))
    return scale * (num_D / denom)


def _expmap_polar(
    v_D: Float[Array, "dim"], x_D: Float[Array, "dim"], c: ScalarCurvature, positive_c: bool = False
) -> Float[Array, "dim"]:
    """``exp_x(v)`` on the Poincaré ball (``c > 0``) and the κ-stereographic model (signed ``c``).

    The result is ``y = coef_v·v + coef_w·w`` with ``w = x`` or ``w = x_⊥``. The two scalars come from
    one of three regions of the signed ``half_sq = c‖v‖²/B_x² = ±(θ/2)²``, where ``θ = √|c|·λ_x‖v‖``
    is the scaled length of the step and ``B_x = 1 - c‖x‖² = 2/λ_x``.

    near (``|half_sq| < 1/16``, any sign of ``c``)
        ``x ⊕ (tanhc(half_sq)·v/B_x)`` written out, with tanhc by its series. Rational in
        ``(x, v, c)``, so every derivative is finite and right at ``v = 0``, ``x = 0`` and ``c = 0``.
    far, ``c > 0``
        Scalars of the orthogonal frame ``(v̂, x_⊥)``, ``x_⊥ = x - ⟨x,v̂⟩v̂``, in ``e^{-θ}``. The vector
        is ``beta·x + kappa·v̂/√c`` while its terms do not cancel, ``along·v̂/√c + beta·x_⊥`` where
        they do.
    far, ``c < 0`` (absent under ``positive_c``)
        The half-angle form with ``cos(θ/2)`` kept out of the denominator: no ``tan`` pole at ``θ = π``.

    Every region runs on every row under ``jnp.where``, so each receives safe inputs on the rows it
    does not own (``half_sq = 0``, ``‖v‖ = 1``, ``c = ±1``, ``x = 0``); no unselected branch may produce
    ``inf``/NaN values or derivatives. The result is clamped to ``_proj``'s bound through the scalar
    ``1 - c‖y‖²``, without a reduction over ``y``, so its norm can exceed the bound by an amount that
    grows with the dimension: in float32, for long random and nearly antiparallel steps from base
    points out to scaled radius 16 projected to the cap, at most 2.5 eps at dimension 16, 5.5 at
    512, 11 at 2048 and 19 at 4096, while the ball's edge is 54 eps above the bound. A base point
    with a floored ``B_x`` (never projected) takes ``c‖y‖²`` from the coefficients instead. ``‖v‖²``
    is one plain sum of squares, so a tangent of norm above 1.84e19 overflows float32 (outside the
    supported range): the result is then ``(1 - eps^0.75)·2x/(1 + c‖x‖²)`` for ``c > 0`` and NaN for
    ``c < 0``. ``positive_c`` (static) promises ``c > 0``. ``c`` is cast to the points' dtype.
    """
    c = jnp.asarray(c, dtype=x_D.dtype)  # the points' dtype decides, also for a Python or float64 c
    x_sq = jnp.dot(x_D, x_D, precision=MATMUL_PRECISION)
    v_sq = jnp.sum(v_D * v_D)
    xv = jnp.dot(x_D, v_D, precision=MATMUL_PRECISION)
    zero = jnp.zeros_like(x_sq)
    one = jnp.ones_like(x_sq)
    if positive_c:
        floor_b = _boundary_divisor_floor(x_D, c)
        floor_d = floor_b * floor_b
    else:
        hyperbolic = c > 0
        floor_b = jnp.where(hyperbolic, _boundary_divisor_floor(x_D, c), MIN_NORM)
        floor_d = jnp.where(hyperbolic, floor_b * floor_b, MIN_NORM)
    raw_gap_x = 1.0 - c * x_sq
    gap_x = floor_at(raw_gap_x, floor_b)  # B_x = 2/λ_x
    half_sq = c * v_sq / (gap_x * gap_x)  # signed (θ/2)², rational in (x, v, c)
    near = jnp.abs(half_sq) < _ORIGIN_SERIES_SEAM
    far = jnp.logical_not(near)
    hyp_far = far if positive_c else far & hyperbolic

    # ---- near: x ⊕ (h·v/B_x) written out; a far row sees half_sq = 0 and ⟨x,v⟩ = 0 ----
    half_sq_near = jnp.where(near, half_sq, zero)
    h = _tanhc_series(half_sq_near)
    xi = c * h * jnp.where(near, xv, zero) / gap_x  # c⟨x,u⟩
    tau = half_sq_near * h * h  # c‖u‖² = tanh²(θ/2) (-tan²(θ/2) on the sphere)
    inv_near = 1.0 / floor_at(1.0 + 2.0 * xi + c * x_sq * tau, floor_d)
    coef_v = h * inv_near
    coef_w = 1.0 + tau * gap_x * inv_near  # (1 + 2ξ + τ)/den, as 1 + small: keeps the stored x to the last bit
    gap_y = gap_x * (1.0 - tau) * inv_near  # 1 - c‖y‖²

    # ---- far rows normalise the direction; a near row sees ‖v‖ = 1 ----
    v_norm = jnp.sqrt(jnp.where(near, one, v_sq))
    inv_norm = 1.0 / v_norm
    inv_sq = inv_norm * inv_norm
    # x_⊥ = x - ⟨x,v̂⟩v̂ in far c > 0 rows (x elsewhere), by two Gram-Schmidt passes: the first leaves
    # about eps·‖x‖ along v, which `beta` (up to 4/B_x) amplifies until gap_y no longer describes y.
    xv_far = jnp.where(hyp_far, xv, zero)
    perp_D = x_D - (xv_far * inv_sq) * v_D
    # Do not remove either barrier. Each pass's x_⊥ has two consumers that must read one copy; without
    # the barrier XLA:GPU may recompute it inside each consumer's fusion with different rounding, and
    # float32 results left the ball by up to 13 % (this barrier) and 16 % (the next) on an A100.
    perp_D = cast(Array, jax.lax.optimization_barrier(perp_D))
    resid = jnp.where(hyp_far, jnp.dot(perp_D, v_D, precision=MATMUL_PRECISION), zero)
    perp_D = perp_D - (resid * inv_sq) * v_D
    # Second barrier: the clamp reads perp_sq, the output reads perp_D.
    perp_D = cast(Array, jax.lax.optimization_barrier(perp_D))
    perp_sq = jnp.dot(perp_D, perp_D, precision=MATMUL_PRECISION)

    # ---- far, c > 0: every other row sees c = 1, x = 0, ‖v‖ = 1 ----
    sqrt_c = jnp.sqrt(jnp.where(hyp_far, c, one))
    gap_f = jnp.where(hyp_far, gap_x, one)
    sigma = sqrt_c * xv_far * inv_norm  # √c⟨x, v̂⟩ in (-1, 1)
    # c‖x_⊥‖² from the vector: c‖x‖² - σ² is known only to absolute eps, and the denominator below can be
    # as small as B_x²/4
    q = jnp.where(hyp_far, c * perp_sq, zero)
    theta = 2.0 * sqrt_c * (v_norm if positive_c else jnp.where(hyp_far, v_norm, one)) / gap_f
    e1 = jnp.exp(-theta)
    one_m_e = 1.0 - e1  # θ ≥ 1/2 in far rows: no cancellation
    # k± = 1 ± sigma. The small one is (B_x + q)/(the large one): 1 - sigma² = B_x + q, a sum of
    # non-negative terms tied to the stored gap B_x, where 1 - |sigma| would cancel to absolute eps. `where`,
    # not `abs`: the derivative at sigma = 0 (x = 0, or x ⟂ v) has to be the selected side's.
    pos = sigma >= 0
    k_big = jnp.where(pos, 1.0 + sigma, 1.0 - sigma)
    k_small = (gap_f + q) / k_big
    k_plus = jnp.where(pos, k_big, k_small)
    k_minus = jnp.where(pos, k_small, k_big)
    k_sum = k_plus + e1 * k_minus
    inv_far = 1.0 / (k_sum * k_sum + one_m_e * one_m_e * q)
    beta = 1.0 + gap_f * one_m_e * one_m_e * inv_far  # coefficient of x and of x_⊥, as 1 + small
    kappa = gap_f * one_m_e * (1.0 + e1) * inv_far  # coefficient of v̂/√c next to x
    # Coefficient of v̂/√c next to x_⊥. The difference cancels only where y's component along v̂ is
    # itself small against 1.
    along = ((k_plus - e1 * k_minus) * k_sum - one_m_e * (1.0 + e1) * q) * inv_far
    # The Cartesian form keeps the stored x and is right to rounding while kappa is small; past
    # kappa = 1/4 its terms cancel along v̂ and the frame form takes over. Do not use the frame form
    # everywhere: it re-derives x's component along v̂ from a rounded dot and loses accuracy outward.
    frame = hyp_far & (kappa > 0.25)
    coef_v = jnp.where(hyp_far, jnp.where(frame, along, kappa) * inv_norm / sqrt_c, coef_v)
    coef_w = jnp.where(hyp_far, beta, coef_w)
    gap_y = jnp.where(hyp_far, 4.0 * gap_f * e1 * inv_far, gap_y)
    w_D = jnp.where(frame, perp_D, x_D)

    # ---- far, c < 0: half-angle trig form; every other row sees k = 1, x = 0, ‖v‖ = 1 ----
    if not positive_c:
        sph_far = far & jnp.logical_not(hyperbolic)
        sqrt_k = jnp.sqrt(jnp.where(sph_far, -c, one))
        gap_s = jnp.where(sph_far, gap_x, one)
        half = sqrt_k * jnp.where(sph_far, v_norm, one) / gap_s  # θ/2
        cz, sz = jnp.cos(half), jnp.sin(half)
        sig_s = sqrt_k * jnp.where(sph_far, xv, zero) * inv_norm  # √k⟨x, v̂⟩
        k_x_sq = jnp.where(sph_far, -c * x_sq, zero)  # k‖x‖²
        cross = 2.0 * sig_s * cz * sz
        # ‖cos·v̂ - √k·sin·x‖². No floor: it is legitimately as small as ~1e-33 (float64, θ = π), and
        # it is 0 only at the chart's point at infinity, where inf is the right answer.
        den_s = cz * cz - cross + k_x_sq * sz * sz
        coef_v = jnp.where(sph_far, gap_s * cz * sz * inv_norm / (sqrt_k * den_s), coef_v)
        coef_w = jnp.where(sph_far, ((cz - sz) * (cz + sz) - cross) / den_s, coef_w)

    # Scalar clamp to `_proj`'s bound: ‖y‖² = (1 - gap_y)/c, so no reduction over y. This needs the true
    # B_x; a row whose gap_x was floored takes c‖y‖² from the coefficients over the input reductions
    # instead (⟨v, x_⊥⟩ = 0 after the two passes). The double `where` hands every other row zeros: a
    # spherical coef_v can be ~1e33, and its square would meet the zero cotangent as inf·0.
    floored = raw_gap_x < floor_b
    coef_v_fl = jnp.where(floored, coef_v, zero)
    coef_w_fl = jnp.where(floored, coef_w, zero)
    vw = jnp.where(frame, zero, xv)  # ⟨v, w⟩
    ww = jnp.where(frame, perp_sq, x_sq)  # ‖w‖²
    cy_sq_fl = c * (coef_v_fl * coef_v_fl * v_sq + 2.0 * coef_v_fl * coef_w_fl * vw + coef_w_fl * coef_w_fl * ww)
    gap_y = jnp.where(floored, 1.0 - cy_sq_fl, gap_y)
    cy_sq = jnp.where(floored, cy_sq_fl, 1.0 - gap_y)
    capped = gap_y < _boundary_floor(x_D, c)
    if not positive_c:
        capped = capped & hyperbolic
    scale = jnp.where(capped, (1.0 - _get_max_norm_eps(x_D)) / jnp.sqrt(jnp.where(capped, cy_sq, one)), one)
    return (scale * coef_v) * v_D + (scale * coef_w) * w_D


def _gyration(
    x: Float[Array, "dim"], y: Float[Array, "dim"], z: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Gyration ``gyr[x, y]z`` at any sign of ``c``; parallel transport is built on it.

    The closed form is ``z + 2(A·x + B·y)/D`` with ``A = -c²⟨x,z⟩‖y‖² + c⟨y,z⟩ + 2c²⟨x,y⟩⟨y,z⟩``,
    ``B = -c²⟨y,z⟩‖x‖² - c⟨x,z⟩`` and ``D`` the ``⊕`` denominator. Substituting ``s = x + y`` gives,
    exactly at every ``c``,

        A·x + B·y = (A - B)·x + B·s,
        A - B = c·(⟨s,z⟩·(1 - c‖y‖²) + c‖s‖²·⟨y,z⟩),   B = -c·(⟨s,z⟩ - (1 - c‖x‖²)·⟨y,z⟩).

    ``ptransp(v, x, y)`` is ``gyr[y, -x]v``, so ``s = y - x``: for two nearby points near the boundary
    each regrouped term is ``O(1 - c‖x‖²)`` on its own, where ``A·x`` and ``B·y`` cancel to that size
    and ``D`` amplifies their rounding by ``1/(1 - c‖x‖²)²``. At ``s = 0`` the correction is exactly 0,
    so ``ptransp(v, x, x)`` returns ``v`` bit for bit. ``⟨s,z⟩`` and ``‖s‖²`` must be dots on ``s``
    itself; re-forming them from ``⟨x,z⟩ + ⟨y,z⟩`` brings the cancellation back.

    References:
        Ungar. "A gyrovector space approach to hyperbolic geometry." 2009.
    """
    x_sqnorm = jnp.dot(x, x, precision=MATMUL_PRECISION)  # scalar
    y_sqnorm = jnp.dot(y, y, precision=MATMUL_PRECISION)  # scalar
    s_D = x + y  # (dim,)
    s_sqnorm = jnp.dot(s_D, s_D, precision=MATMUL_PRECISION)  # scalar
    sz = jnp.dot(s_D, z, precision=MATMUL_PRECISION)  # scalar
    yz = jnp.dot(y, z, precision=MATMUL_PRECISION)  # scalar

    coeff_x = c * (sz * (1 - c * y_sqnorm) + c * s_sqnorm * yz)  # A - B, scalar
    coeff_s = -c * (sz - (1 - c * x_sqnorm) * yz)  # B, scalar
    num_D = 2 * (coeff_x * x + coeff_s * s_D)  # (dim,)
    # No `positive_c` here: the static path measured slower for `ptransp`'s forward.
    denom = _mobius_denominator(x, y, c, sign=1, x_sqnorm=x_sqnorm, y_sqnorm=y_sqnorm, signed_sum_sqnorm=s_sqnorm)

    return z + num_D / denom


def _conformal_factor_batch(x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... 1"]:
    """``_conformal_factor`` over arbitrary leading dims, floored the same way (for the NN layers)."""
    dtype = x.dtype
    c_arr = jnp.asarray(c, dtype=dtype)
    x2 = jnp.sum(x**2, axis=-1, keepdims=True)  # (..., 1)
    floor = jnp.where(c_arr > 0, _boundary_divisor_floor(x, c_arr), MIN_NORM)
    denom = floor_at(jnp.asarray(1.0, dtype=dtype) - c_arr * x2, floor)
    return 2.0 / denom
