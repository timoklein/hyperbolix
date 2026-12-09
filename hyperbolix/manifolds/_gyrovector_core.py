"""Shared gyrovector core — single source of truth for the curvature-generic Möbius algebra.

These operations are **sign-agnostic**: the same formulas serve the Poincaré ball (``c > 0``, hyperbolic)
and the κ-stereographic model (signed ``c`` — hyperbolic / Euclidean / spherical). Both
:mod:`hyperbolix.manifolds.poincare` and :mod:`hyperbolix.manifolds.stereographic` import from here so a
stability fix lands in exactly one place instead of silently diverging between two hand-mirrored copies.

Every function is curvature-generic (one formula at any sign of ``c``); ``_conformal_factor`` /
``_conformal_factor_batch`` / ``_proj`` carry a ``jnp.where(c > 0, …)`` / ``abs(c)`` generalization. For
``_proj`` the ``c > 0`` branch is exactly the historical Poincaré expression, bit-for-bit. The only
theoretical departure there is a ``√|c|`` floor at ``√MIN_NORM``: for ``0 < c < 1e-15`` (a Poincaré ball
of radius ``1/√c > 3e7`` — never used) the boundary floor is marginally more conservative than a bare
``√c``. The two conformal factors depart once more: they floor the divisor ``1 - c‖x‖²`` at
:func:`_boundary_divisor_floor`, half the value it takes at the projection cap, where the historical
expression floored at that value itself (:func:`_boundary_floor`). They still agree bit-for-bit wherever
the computed ``1 - c‖x‖²`` is at or above the cap value, i.e. everywhere except on capped points that
round below it and on unprojected points past the cap.

``_addition`` and ``_gyration`` are *not* bit-for-bit the historical expressions. Both regroup their
numerator ``A·x + B·y`` as ``(A - B)·x + B·s`` with ``s = x + y`` (see their implementation notes):
where ``s`` is small near the boundary, ``A·x`` and ``B·y`` cancel down to the size of their sum, while
the regrouped terms are that size on their own. ``_addition`` also clamps on a scalar. Both take their
denominator from :func:`_mobius_denominator`, which forms ``1 ± 2c⟨x,y⟩ + c²‖x‖²‖y‖²`` as a sum of
non-negative terms instead of a cancelling difference and floors it at the square of
:func:`_boundary_divisor_floor`. Away from the boundary these changes move the last ulps; near it they
are more accurate, by orders of magnitude where the old forms cancelled (measured in :func:`_gyration`
and :func:`_mobius_denominator`).

All operations act on a single point of shape ``(dim,)``; batch with :func:`jax.vmap`. The
``_conformal_factor_batch`` (for the NN layers) and ``_proj_batch`` helpers are the exceptions — they
broadcast over arbitrary leading dims.

``_expmap_polar`` is the one exponential map of both models (``Poincare._expmap`` and
``Stereographic._expmap``). It never forms the ball point of the step, ``tanh(θ/2)·v̂/√c``, whose gap
``1 - tanh(θ/2)`` float cannot hold for long steps.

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
    """Largest row norm :func:`_proj` admits: ``(1 - eps**0.75)/√c`` for ``c > 0``, else unbounded.

    The margin is **relative**: a capped point sits at ``√c‖x‖ = 1 - eps**0.75``, scaled radius
    ``2·atanh(1 - eps**0.75)`` = 12.65 (float32) / 27.73 (float64) at every ``c``. It used to be the
    absolute ``1/√c - eps**0.75``, i.e. ``√c‖x‖ = 1 - √c·eps**0.75``, whose margin shrank with
    ``√c``: in float32 it rounded away entirely for ``c ≲ 6e-5`` (the cap evaluated to ``1/√c``, a
    point on the boundary with a zero radial gradient), and for ``c ≤ 0.035`` it fell below the
    ``atanh`` wrapper's ``1 - 10·eps`` clip, so ``logmap_0``/``dist_0`` of a capped point stopped at
    14.33 while the point lay farther out. The ceiling moved with ``-ln√c`` (13.80 at ``c = 0.1``,
    10.35 at ``c = 100``).

    At ``c = 1`` the two forms have the same value bit for bit: the spelling below,
    ``1/√c - eps**0.75·(1/√c)``, rounds exactly as the old ``1/√c - eps**0.75`` there, for an array
    ``c`` of the manifold's dtype and for a weakly typed Python float alike. Their derivatives in
    ``c`` differ, also at ``c = 1``: a capped point now sits at a ``c``-independent scaled radius, so
    ``d dist_0/dc`` of a capped Poincaré point is ``-atanh(1 - eps**0.75)/c**1.5``, where the
    absolute cap added ``-1/(2c**1.5)`` (-13.86 against -14.36 in float64, -6.33 against -6.83 in
    float32, at ``c = 1``). A learnable curvature with points on the cap gets that gradient.

    Factored out of :func:`_proj` so a caller that already knows the norm it is about to produce can
    apply the same bound *on the scalar* instead of re-reducing over a ``(…, dim)`` result — see
    ``poincare._expmap_0``. Same ``√|c|`` floor at ``√MIN_NORM`` and same ``1e15`` stand-in for the
    boundary-free ``c ≤ 0`` case as before. Only ``x``'s dtype is read, never its values.
    """
    max_norm_eps = _get_max_norm_eps(x)
    sqrt_abs_c = jnp.sqrt(floor_at(jnp.abs(jnp.asarray(c)), MIN_NORM))
    inv_sqrt_c = 1.0 / sqrt_abs_c
    return jnp.where(jnp.asarray(c) > 0, inv_sqrt_c - max_norm_eps * inv_sqrt_c, jnp.asarray(1e15, dtype=x.dtype))


def _boundary_floor(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Smallest value ``1 - c‖x‖²`` can take on a :func:`_proj`-projected point, for ``c > 0``.

    ``_proj`` caps the radius at ``max_norm = (1 - eps**0.75)/√c`` (:func:`_max_norm`), so
    ``1 - c‖x‖² ≥ 1 - c·max_norm² = 2·eps**0.75 - eps**1.5`` — that is this expression, the same at
    every ``c``. It is the *analytic* minimum of the quantity, so anything below it on a projected
    point is rounding noise, and that is what makes it the right floor rather than a dtype-blind
    constant. It is 1.3e-5 (float32) / 3.6e-12 (float64); ``MIN_NORM = 1e-15`` sits below both (it
    corresponds to scaled radius 36, which no float64 ball point reaches), so on this quantity the
    old floor never bit and a float32 cancellation could reach the divisor.

    The direction flips once the value is **squared** into the Möbius denominator: 1.6e-10
    (float32) is above ``MIN_NORM`` but 1.3e-23 (float64) is eight orders below it, so there the
    old floor was the one clamping legitimate pairs — from scaled radius √c·d ≈ 18, well inside the
    float64 chart itself, which ends at √c·d ≈ 27.7. See :func:`_mobius_denominator`.

    With the absolute margin it was ``2√c·eps**0.75 - c·eps**1.5``; at ``c = 1`` the two agree bit
    for bit. The value is built on ``ones_like(|c|)`` so its dtype and weak type follow ``c`` as
    they did. Only ``x``'s dtype is read, never its values. No site floors at it any more: the
    floored divisors (:func:`_conformal_factor`, :func:`_mobius_denominator` squared, the Poincaré
    ``B``'s and ``poincare._busemann``), the Klein chart's gap and the gaps the isometry maps read
    off a Poincaré or Klein point take half of it, :func:`_boundary_divisor_floor`.
    """
    max_norm_eps = _get_max_norm_eps(x)
    one = jnp.ones_like(jnp.abs(jnp.asarray(c)))
    return 2.0 * one * max_norm_eps - one * max_norm_eps**2


def _boundary_divisor_floor(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Floor for a ``1 - c‖x‖²`` that divides: half of :func:`_boundary_floor`, for ``c > 0``.

    :func:`_boundary_floor` is where a capped point sits in exact arithmetic, not where its
    *computed* ``1 - c‖x‖²`` lands. The cap (``_proj``, ``_expmap_0``'s scalar cap, ``_addition``'s
    clamp) rounds the stored coordinates, and the computed value of a capped point lands from 6.2 eps
    below the analytic floor to 6 eps above it (Poincaré ``expmap`` at c ≤ 0.3 also returns points
    farther inside, up to 17 eps above in float32), over 20000 capped points per producer, dtype and
    c in {0.1, 0.3, 1, 2.5}, and below it for 11-76 % of them (mean 39 %;
    ``logs/2026-09-29_cancellation-free/floorfix/probe_band.py``). A floor that binds returns a
    constant, so every derivative through it is zero. On those points the dominant radial term
    ``2c·x/(1 - c‖x‖²)`` of a distance gradient vanished, and ``dist``'s gradient came back with
    relative error 1.0. CO-SNE, which throws most points onto the float64 cap, then diverged
    between two runs 1e-15 apart (``tests/test_cosne.py``).

    Half the analytic floor sits ``eps**0.75`` below the cap value, 54 eps (float32) / 8192 eps
    (float64), at every ``c`` since the margin is relative (:func:`_max_norm`). No projected point
    reaches it: with this floor the float64 ``dist`` gradient at capped points is bit-identical to
    the unfloored one. Only a point that was never projected still meets the floor: one outside the
    ball, for which it keeps the divisor positive, or one past the cap, such as a point that 1.5.2
    capped at ``c < 1`` (gap ``2√c·eps**0.75``, below this floor for ``c < 1/4``). There the floor
    drops the radial term of the point's gradients until ``proj`` maps it back. With the absolute
    margin the distance shrank
    with ``√c`` and the float32 one exceeded the measured band only for c ≳ 0.013.
    """
    return 0.5 * _boundary_floor(x, c)


def _conformal_factor(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Conformal factor ``λ_x = 2 / (1 - c‖x‖²)``.

    For ``c > 0`` the denominator → 0 at the ball boundary and is floored at
    :func:`_boundary_divisor_floor`, below every capped point's rounding band; for ``c ≤ 0`` the
    denominator is ``≥ 1`` and the ``MIN_NORM`` floor never bites. The floor used to be the analytic
    cap value ``_boundary_floor`` itself, which bound for 11-76 % of the capped points and zeroed
    ``∂λ/∂x = 4c·x/(1 - c‖x‖²)²`` there, the dominant term of every gradient that reads ``λ`` at a
    capped point: ``tangent_norm``, ``egrad2rgrad``, ``ptransp`` (relative error 1.0) and
    ``expmap`` (0.47, float64).

    ``λ`` grows like ``e^a`` at scaled radius ``a``, and every quantity that inherits it — the Möbius
    operations, the Poincaré MLR score, ``_conformal_factor_batch`` — shares this ball chart's
    representation ceiling (``a ≈ 12.65`` float32 / ``27.73`` float64 at every c, :func:`_max_norm`);
    the library adds no guard beyond that floor, by design (loud divergence over silent saturation,
    see CLAUDE.md).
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

    ``sign`` is a **static** Python ``+1``/``-1``: ``+1`` is the denominator of ``⊕`` and of
    ``gyr[x,y]``, ``-1`` the one under ``dist``/``logmap``'s ``(-x) ⊕ y``.

    Why not the literal spelling: near the boundary the result is ``O(e^{-2a})`` while the literal
    terms are ``O(1)``, so float32 loses it entirely from scaled radius ≈ 8.

    **c > 0: the closed form.** With ``B_x = 1 - c‖x‖²`` (``= 2/λ_x``), expanding both sides shows::

        1 + sign·2c⟨x,y⟩ + c²‖x‖²‖y‖² = B_x·B_y + c‖x + sign·y‖²

    Inside the ball both terms are non-negative, so nothing cancels, and the right side is a
    polynomial in ``(x, y, c)``: no norm, floor, square root or division, hence exact derivatives of
    every order at every input, the origin included. The form it replaces factored the polynomial
    through the unit directions ``x/‖x‖``, ``y/‖y‖`` with both norms floored at ``MIN_NORM = 1e-15``.
    The floor left a spurious ``(c·‖y‖/MIN_NORM)‖x‖²`` term, so for an operand of norm strictly
    between 0 and 1e-15 the gradient was wrong by O(1) (-0.1 for an exact -1.0 at ``‖x‖ = 9e-16``,
    ``c = 1``, and 25 % on an entry of ``jacrev(Poincare.logmap)``), and at an exact zero operand
    the Hessian was 1e15 where the exact entry is ``2c²‖y‖²`` (audit B4). The closed form is just
    as cancellation-free near the boundary: ``B`` is stored to absolute ``eps``, the same chart floor
    the factored ``(1 - c‖x‖‖y‖)²`` had, and ``x + sign·y`` is exact for nearly coincident (``-``)
    and nearly antipodal (``+``) pairs, where it is small.

    **c ≤ 0: the factored form near the antipode, the literal polynomial elsewhere.** With
    ``r_x = ‖x‖``, ``r_y = ‖y‖``, ``x̂``, ``ŷ`` the unit directions and ``t = c·r_x r_y``::

        1 + sign·2c⟨x,y⟩ + c²r_x²r_y² = (1 + t)² - t·‖x̂ - sign·ŷ‖²

    Every term on the right is non-negative for ``t ≤ 0``, so the spherical antipode (``t = -1``),
    where the denominator is legitimately 0, comes out without cancellation; ``B_x·B_y + c‖·‖²``
    would cancel there. That form is used where ``|t| ≥ 1/4``. Below, the literal left side is used:
    there it is at least ``(1 - |t|)² > 1/2`` and its terms are at most ``1 + 2|t| + t²``, so it
    cannot cancel, and as a polynomial it has exact derivatives of every order. The factored form
    does not: its second derivative in an operand is a difference of terms of order
    ``|c|·r_x/r_y`` that cancel to ``O(c²r_x²)``, a relative error of about ``eps·r_x/r_y``. Before
    1.6.0 the float32 Hessian of ``x ⊕ y`` in ``y`` next to ``‖x‖ = 0.3`` (``c = -1``, ``y`` along
    ``x``, error relative to the Hessian's largest entry) was 3 to 6 % off at ``‖y‖ = 1e-6``, 3 to 6
    times its size at ``1e-8``, 240 to 470 times at ``1e-10`` and NaN from about ``1e-13`` down (where
    the ``1/r³`` terms overflow); the ``MIN_NORM`` floors also gave its first derivatives an error for
    operands of norm below 1e-15. Values move by rounding only (at most 4.5 float32 eps of the largest
    entry), except float64 ``0 ⊕ x`` with a zero or tiny first operand, where the polynomial is the
    more accurate one: the old form was off by about ``4.5·r`` eps for ``x`` at radius ``r/√|c|``
    through the norm floor. Both forms give the literal slope ``∂D/∂c = 2·sign·⟨x,y⟩`` at ``c = 0``.
    A small operand reaches the factored form only next to one at ``1/(4|c|·r_y)`` or farther, that
    is near the spherical pole, where float32 second derivatives are poor under either form (23 %
    off at ``‖x‖ = 1e3``, ``|t| = 0.24``, literal form; NaN at ``‖x‖ = 1e6``).

    Measured on a radial pair 0.1 apart at ``c = 1``
    (``logs/2026-09-08_hyperboloid_tangent_primitives/step3_equivalence.py``): at geodesic radius 10
    in float32 ``dist`` was 2.9e-2 wrong with the literal spelling and 4.3e-6 with the factored one;
    at radius 20 in float64, 7.519e-02 and 5.367e-10 (``probe_poincare_mobius_ebebd09.out``, table
    D.i). The closed form keeps that accuracy (``tests/test_gyrovector_core.py``).

    The floor is :func:`_boundary_divisor_floor` **squared**, a quarter of the analytic minimum of
    the denominator over projected points (both radii at the cap, ``x + sign·y = 0``). No projected
    pair reaches it: the minimum itself sat inside the capped points' rounding band and, as a floor,
    dropped ``∂D/∂x`` from ``logmap``, ``ptransp`` and ``⊕`` for capped pairs up to ``√c·d ≈ 0.29-0.45``
    (float32) / ``0.02-0.04`` (float64) from coincidence or antipodality
    (``logs/2026-09-29_cancellation-free/floorfix/``); the quartered floor is slack for every capped
    pair. It stays for a point outside the ball, which was never projected and could drive ``B_x·B_y``
    negative. For ``c ≤ 0`` the floor is ``MIN_NORM``.

    ``x_sqnorm``/``y_sqnorm``/``signed_sum_sqnorm`` (``‖x + sign·y‖²``) let a caller that already
    reduced them for its numerator hand them over. ``_addition`` and ``_gyration`` reduce all three,
    so the ``c > 0`` form costs them no reduction.

    ``positive_c`` (static) is for a caller whose curvature is positive by contract, the Poincaré
    ball: it returns the ``c > 0`` form alone. ``c`` is traced, so otherwise both branches run under
    a ``where``, and the ``c ≤ 0`` one costs a reduction and the unit-direction temporaries; dropping
    it made Poincaré ``logmap``'s ``value_and_grad`` 0.55-0.74x as long (float32, B = 2048, CPU).
    ``_gyration`` does not take it: there the static path made the forward slower.
    The value is the same either way for ``c > 0``. The closed form is the same polynomial at every
    ``c``, so a non-positive ``c`` under ``positive_c`` is not wrong, only exposed to cancellation
    at the spherical antipode.
    """
    c_arr = jnp.asarray(c)
    if x_sqnorm is None:
        x_sqnorm = jnp.dot(x_D, x_D, precision=MATMUL_PRECISION)
    if y_sqnorm is None:
        y_sqnorm = jnp.dot(y_D, y_D, precision=MATMUL_PRECISION)
    if signed_sum_sqnorm is None:
        signed_sum_D = x_D + sign * y_D
        signed_sum_sqnorm = jnp.dot(signed_sum_D, signed_sum_D, precision=MATMUL_PRECISION)
    # c > 0. `B_x * B_y` is one product of two O(B) terms, symmetric in x and y, so `d(x, y) ==
    # d(y, x)` holds bitwise as it must (test_dist_properties); `‖x - y‖²` is symmetric too, since
    # `x - y` is the exact negation of `y - x`.
    positive_denom = (1.0 - c_arr * x_sqnorm) * (1.0 - c_arr * y_sqnorm) + c_arr * signed_sum_sqnorm
    if positive_c:
        return floor_at(positive_denom, _boundary_divisor_floor(x_D, c) ** 2)

    # c ≤ 0 and |t| < 1/4: the literal polynomial. `t² = (c‖x‖²)(c‖y‖²)` needs no root, is 0 at c = 0
    # even for norms whose product overflows, and commutes, so the form stays bitwise symmetric in x
    # and y (`dist`). It reads `c` through `where(c > 0, 0, c)`, the same value wherever it is used,
    # with exact derivatives at c = 0. Reading `c` itself would let XLA merge `c·‖x‖²` here with the
    # one in the c > 0 form above and round that form's `1 - c‖x‖²` without its fused multiply-add,
    # which moved c > 0 values by ulps.
    c_nonpos = jnp.where(c_arr > 0, jnp.zeros_like(c_arr), c_arr)
    t_sq = (c_nonpos * x_sqnorm) * (c_nonpos * y_sqnorm)
    # c ≤ 0 and |t| ≥ 1/4: the factored form, as it was. Wherever it is not selected (c > 0, or
    # |t| < 1/4) it reads squared norms sanitised to 1 (double `where`), so its derivatives stay
    # finite there and no `0·inf` reaches the `where`s below. `floor_at(safe_sqrt(·), MIN_NORM)`, the
    # `_proj` idiom: the floor sits *outside* the sqrt because `r_x` divides below.
    # `(r_x * r_y)` keeps its parentheses: `c_arr * r_x * r_y` associates as `(c_arr * r_x) * r_y`,
    # which is not invariant under swapping x and y.
    use_factored = (c_arr <= 0) & (t_sq >= 0.0625)
    r_x = floor_at(safe_sqrt(jnp.where(use_factored, x_sqnorm, jnp.ones_like(x_sqnorm))), MIN_NORM)
    r_y = floor_at(safe_sqrt(jnp.where(use_factored, y_sqnorm, jnp.ones_like(y_sqnorm))), MIN_NORM)
    signed_t = c_arr * (r_x * r_y)
    negative_gap = 1.0 + signed_t
    # Scalar reciprocals rather than `x_D / r_x`: JAX 0.12's division VJP saves the vector quotient,
    # raising Stereographic.addition backward temp memory 1.3-2.0x; multiplying by `1.0 / r_x` saves
    # only the scalar.
    negative_w_D = x_D * (1.0 / r_x) - sign * (y_D * (1.0 / r_y))
    # One reduction serves both forms: `‖w‖²` where the factored form is used, `⟨x,y⟩` elsewhere. A
    # separate `⟨x,y⟩` reduction would cost one more pass, and it changed how XLA fused the other
    # reductions, moving c > 0 `dist` values by an ulp. The `where` picks between the two products, not
    # between their factors: the backward pass then keeps `w` (as the factored form always did) and the
    # inputs, where `where(·, w, x) * where(·, w, y)` kept both selected vectors as well. That spelling
    # had the same values but `value_and_grad` of Poincaré `ptransp` and Stereographic `addition` used
    # 1.18-1.29x the compiled temp memory of 1.5.2 (float32, B = 2048, d16 and d512); this one 1.00-1.02x.
    gram = jnp.sum(jnp.where(use_factored, negative_w_D * negative_w_D, x_D * y_D))
    factored_denom = negative_gap * negative_gap - signed_t * gram
    literal_denom = 1.0 + (2.0 * sign) * (c_nonpos * gram) + t_sq
    negative_denom = jnp.where(use_factored, factored_denom, literal_denom)

    denom = jnp.where(c_arr > 0, positive_denom, negative_denom)
    return floor_at(denom, jnp.where(c_arr > 0, _boundary_divisor_floor(x_D, c) ** 2, MIN_NORM))


def _proj(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Project onto the manifold. A boundary exists only for ``c > 0`` (``‖x‖ < 1/√c``); for ``c ≤ 0``
    (Euclidean / spherical) the space is all of R^d and this is the identity."""
    # One reduction, `sum(x**2)`: this runs on every sample of every Poincare/stereographic forward,
    # so it reads `x` once; the clamp itself is :func:`_clamp_norm`.
    # `sum(x**2)` overflows float32 past coordinate 1.8e19 (`x` here is unprojected, so it is the
    # one site where an out-of-range input is conceivable); that is far outside the ball of any
    # curvature this library is used at, so a network feeding it is already diverging. There
    # `norm = inf` and the clamp `x * (max_norm / inf)` returns the ZERO VECTOR -- the pre-1.2.0
    # behaviour, documented in the changelog rather than guarded.
    # `axis=-1, keepdims=True` is what makes the clamp broadcast against `x`: the reduction removes
    # the last axis, so it must be re-added before the result multiplies a `(..., dim)` operand --
    # exactly as :func:`_proj_batch` does. For the single point this function is contracted for it
    # is a shape-(1,) scalar and the result is bit-identical either way; it is the (B, dim) inputs
    # that several call sites and tests pass anyway that need it, and they get the per-row clamp
    # instead of the pre-sweep whole-array Frobenius one.
    return _clamp_norm(x, jnp.sum(x**2, axis=-1, keepdims=True), c)


def _clamp_norm(x: Float[Array, "... dim"], sq_norm: Float[Array, "... 1"], c: ScalarCurvature) -> Float[Array, "... dim"]:
    """The clamp of :func:`_proj` and :func:`_proj_batch`, given ``sq_norm = sum(x**2)`` over the last axis.

    The test ``norm > max_norm`` reads ``norm = floor_at(safe_sqrt(sq_norm), MIN_NORM)``, as before
    1.6.0; no derivative flows through it. The division branch takes its norm from a second root, of
    ``sq_norm`` sanitised to 1 wherever the branch is not selected (double ``where``). That is every
    small norm, where the derivatives of ``sqrt`` and of ``max_norm/norm`` overflow float32 (the
    second derivative of ``max_norm/norm`` is ``2·max_norm/norm³``) and would meet the ``where``'s
    zero cotangent as ``0·inf = NaN``. Before 1.6.0 the branch divided by the tested ``norm``, which
    made the float32 second derivatives (in ``x`` and ``c``) of ``proj`` and of the ops it closes
    (Poincaré and Klein ``scalar_mul``, Stereographic ``expmap_0`` and ``scalar_mul``) NaN at norms
    of about 1e-15 to 1e-13 (to 1e-12 for ``c ≤ 0``, whose ``max_norm`` is the ``1e15`` stand-in).
    Where the branch is selected the two roots are the same number, and the ``MIN_NORM`` floor
    (binding only if ``max_norm < MIN_NORM``, i.e. ``c > 1e30``) is the tested norm's, so projected
    values are unchanged bit for bit. The second root is a ``safe_sqrt`` too: past ``c ≈ 1e30`` the
    floored tested norm selects the branch at the origin itself, where a plain ``sqrt``'s infinite
    derivative would meet the floor's zero cotangent as NaN. First derivatives past the cap equal
    the pre-1.6.0 ones when run eagerly; under ``jit`` XLA rounds them differently, by a few ulps
    of the row's gradient scale at most.
    """
    # `safe_sqrt` and the floor outside it: the tested norm's value as before 1.6.0.
    norm = floor_at(safe_sqrt(sq_norm), MIN_NORM)  # (..., 1)
    max_norm = _max_norm(x, c)
    cond = norm > max_norm
    norm_clamped = floor_at(safe_sqrt(jnp.where(cond, sq_norm, jnp.ones_like(sq_norm))), MIN_NORM)  # (..., 1)
    return jnp.where(cond, x * (max_norm / norm_clamped), x)


def _proj_batch(x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... dim"]:
    """Project onto the manifold over arbitrary leading dims (batched :func:`_proj`).

    Same clamp as :func:`_proj`, applied along the last axis, so
    ``_proj_batch(X, c)[i] == _proj(X[i], c)`` elementwise. Mirrors
    ``Hyperboloid._proj_batch`` and the ``_conformal_factor_batch`` helper below.

    The bound comes from :func:`_max_norm`, which is the expression this used to inline verbatim —
    it reads only ``x``'s dtype, so it is a scalar either way and the clamp is bit-identical (probed
    over a (64, 16) batch, both dtypes, ``c`` in {0.3, 1, 2.5}, rows inside and past the boundary).
    """
    # One reduction, `sum(x**2)` over the last axis; see :func:`_proj` for what happens past float32
    # coordinate 1.8e19 and :func:`_clamp_norm` for the clamp.
    return _clamp_norm(x, jnp.sum(x**2, axis=-1, keepdims=True), c)


def _addition(
    x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature, positive_c: bool = False
) -> Float[Array, "dim"]:
    """Möbius gyrovector addition ``x ⊕ y`` (curvature-generic; non-commutative, non-associative).

    Result is kept on the manifold by the same boundary clamp :func:`_proj` applies, but computed
    from reductions over the *inputs* — see the implementation notes below. ``positive_c`` (static)
    promises ``c > 0`` and is passed on to :func:`_mobius_denominator`.

    References:
        Ungar. "A gyrovector space approach to hyperbolic geometry." 2022.
    """
    x2 = jnp.dot(x, x, precision=MATMUL_PRECISION)
    y2 = jnp.dot(y, y, precision=MATMUL_PRECISION)
    # s = x + y is one extra (dim,)-sized elementwise op; ``s2`` and ``xs`` are the two extra
    # *input* reductions that make ‖num‖ computable without ever touching the (dim,) output. That
    # is the whole point: the old `_proj(num/denom, c)` re-reduced the op's own result, which under
    # jit(vmap) forces XLA to materialise the unprojected (B, dim) array and read it back.
    s_D = x + y
    s2 = jnp.dot(s_D, s_D, precision=MATMUL_PRECISION)
    xs = jnp.dot(x, s_D, precision=MATMUL_PRECISION)

    # A - B = (1 + 2c·xy + c·y2) - (1 - c·x2) = c(x2 + 2xy + y2) = c‖x+y‖² *exactly*, so the
    # historical numerator A·x + B·y is identically B·s + (c·s2)·x. This grouping is the one that
    # survives near-boundary antipodal inputs (‖x‖ → 1/√c, y ≈ -x): there A·x and B·y each have
    # magnitude ε·‖x‖ (ε := 1 - c‖x‖²) but their sum is O(ε²), so fl(A·x) + fl(B·y) loses a factor
    # eps/ε of accuracy, while B·s and (c·s2)·x are individually of the same order as their sum.
    coef_b = 1 - c * x2  # B
    coef_g = c * s2  # A - B
    num_D = coef_b * s_D + coef_g * x
    # `_mobius_denominator` replaces `1 + 2c·xy + c²·x2·y2`: near-antipodal boundary operands make
    # that an O(ε²) difference of O(1) terms, which float32 cannot resolve at all (the whole value
    # is rounding noise from geodesic radius ≈ 8). For c > 0 it is `B_x·B_y + c·s2` from `x2`, `y2`
    # and `s2` above; the c ≤ 0 branch adds one reduction, so the op costs five over the inputs.
    denom = _mobius_denominator(x, y, c, sign=1, x_sqnorm=x2, y_sqnorm=y2, signed_sum_sqnorm=s2, positive_c=positive_c)

    # ‖num‖² expanded in the same two coefficients that built `num_D`, so the clamp decision is
    # consistent with the vector it is applied to (an independently derived norm, e.g. the equally
    # valid ‖x⊕y‖ = ‖x+y‖/√denom, is not: near the boundary the two disagree by eps/ε and a row
    # can then be scaled to sit *outside* the ball).
    t_ss = coef_b * coef_b * s2
    t_sx = 2 * coef_b * coef_g * xs
    t_xx = coef_g * coef_g * x2
    norm2 = t_ss + t_sx + t_xx
    # `terms` is both the rounding-error scale of that sum and, since |Σt| ≤ Σ|t|, an upper bound
    # on ‖num‖². Where norm2 has no significant bits left (or went negative), `lost`, fall back to
    # `terms`: over-clamping is safe, letting a row escape the ball is not. A row with num_D
    # identically zero (y = -x) has terms == 0, so `lost` holds and `norm2_safe` is 0: `norm` is 0,
    # the row is not clamped, and the infinite sqrt'(0) in `norm` reaches no derivative, because
    # `norm` only feeds the test below and the clamp branch takes its own root.
    terms = jnp.abs(t_ss) + jnp.abs(t_sx) + jnp.abs(t_xx)
    mach_eps = jnp.finfo(num_D.dtype).eps
    lost = norm2 <= 16 * mach_eps * terms
    norm2_safe = jnp.where(lost, terms, norm2)
    norm = jnp.sqrt(norm2_safe) / denom
    max_norm = _max_norm(num_D, c)
    cond = norm > max_norm
    # The clamp branch divides by its own norm, from `norm2_safe` sanitised to 1 wherever the row is
    # not clamped (double `where`, as in :func:`_clamp_norm`, which does not fit here: its norm is a
    # floored root of the vector's own square, this one is `√norm2_safe/denom`). `norm` above only
    # feeds the test. Dividing by it made the float32 second derivatives (in the points and in `c`)
    # NaN for a result of norm about 1e-15 to 1e-13: `max_norm/norm` and `sqrt` have second
    # derivatives of order `1/norm³` there, which overflow and meet the `where`'s zero cotangent as
    # `0·inf`. Where the row is clamped the two norms are the same number, so eager values are
    # unchanged bit for bit. Under `jit`, XLA:CPU fuses this clamp differently from 1.5.2's and 1 to
    # 10 of about 2400 capped rows in 4096 round differently, by at most 2 eps of the row's largest
    # entry (expmap, addition, `PoincareGaneaLinear`); 1.5.2's own jitted values differ from eager in
    # most rows and change with the number of cores XLA:CPU splits a fusion over.
    # The floor at 0 never binds (a root is non-negative). It keeps XLA dividing by the root, as it
    # did by the tested norm's, instead of rewriting `max_norm·denom / sqrt(·)` into
    # `max_norm·denom·rsqrt(·)`, which rounds differently: without it about half the capped rows
    # moved by up to 3 eps. Testing the cap in squared form (`norm2_safe > (max_norm·denom)²`) would
    # save this second root but flips the decision for rows on the cap, whose gradients then change
    # outright. The `PoincareGaneaLinear` forward at width 16 on tangent input takes about 1.17x as
    # long on a multi-core CPU as in 1.5.2, with or without this second root: XLA:CPU splits its
    # fusions over threads differently. On one core the two take the same time.
    root_clamped = floor_at(jnp.sqrt(jnp.where(cond, norm2_safe, jnp.ones_like(norm2_safe))), 0.0)
    # Rows that are not clamped are multiplied by an exact 1.0, i.e. they are exactly `num_D/denom`.
    scale = jnp.where(cond, max_norm / (root_clamped / denom), jnp.ones_like(norm))
    return scale * (num_D / denom)


def _expmap_polar(
    v_D: Float[Array, "dim"], x_D: Float[Array, "dim"], c: ScalarCurvature, positive_c: bool = False
) -> Float[Array, "dim"]:
    """``exp_x(v)`` on the Poincaré ball (``c > 0``) and the κ-stereographic model (signed ``c``).

    One vector expression, ``y = coef_v·v + coef_w·w`` with ``w = x`` or ``w = x_⊥``, whose two scalars come
    from one of three regions of the signed ``half_sq = c‖v‖²/B_x²`` (``= ±(θ/2)²``, ``θ = √|c|·λ_x‖v‖`` the
    scaled geodesic length of the step, ``B_x = 1 - c‖x‖² = 2/λ_x``):

    near (``|half_sq| < 1/16``, i.e. ``θ < 1/2``, any sign of c, always at c = 0)
        ``x ⊕ u`` with ``u = tanhc(half_sq)·v/B_x`` written out, tanhc by its series in the signed
        ``half_sq`` (:func:`~hyperbolix.utils.math_utils._tanhc_series`). Rational in ``(x, v, c)``: no norm,
        no root, so every derivative is finite and right at ``v = 0``, at ``x = 0`` and across ``c = 0``.
    far, c > 0
        scalars of the orthogonal frame ``(v̂, x_⊥)``, ``x_⊥ = x - ⟨x,v̂⟩v̂``, in ``E = e^{-θ}``; they never
        form the ball point ``tanh(θ/2)·v̂/√c`` whose gap ``1 - tanh`` float cannot hold (the form before
        1.7.0 saturated from θ ≈ 14.3 in float32 and 34.4 in float64). The vector is
        ``beta·x + kappa·v̂/√c`` while its two terms do not cancel and ``along·v̂/√c + beta·x_⊥`` where they do.
    far, c < 0 (absent under ``positive_c``)
        the half-angle form with ``cos(θ/2)`` kept out of the denominator: no ``tan`` pole at ``θ = π``.

    Under ``jnp.where`` every region is evaluated on every point, so each one receives sanitised inputs on
    the rows it does not own (``half_sq = 0``, ``⟨x,v⟩ = 0``, ``‖v‖ = 1``, ``c = ±1``, ``x = 0``): no unselected
    branch produces ``inf``/NaN values or derivatives. The result is clamped to :func:`_proj`'s bound on the
    scalar ``1 - c‖y‖²`` that both hyperbolic regions know, as in :func:`_addition`: no reduction over ``y``,
    and the norm can exceed the bound by a few eps, growing with the dimension (float32, 3000 rows of long
    random and nearly antiparallel steps from base points to scaled radius 16 projected to the cap: at most
    2.5 eps at dimension 16, 5.5 at 512, 11 at 2048, 19 at 4096; a later ``proj`` moves the point by as many
    ulp of its largest entry; the ball's edge is 54 eps above the bound). A base point that was never
    projected and whose gap ``1 - c‖x‖²`` lies below the divisor floor (past the cap, on the boundary or
    outside the ball) has a floored ``B_x``; its row takes ``c‖y‖²`` from the coefficients over the input
    reductions instead, and lands at the bound to the same few eps (it sat 26 eps above it, and outside the
    ball for a base point outside it, without this).

    Five reductions over the inputs: ``‖x‖²``, ``‖v‖²``, ``⟨x, v⟩`` and two over ``x_⊥``. ``‖v‖²`` is one plain
    sum of squares, so a tangent of norm above 1.84e19 overflows float32 (outside the supported range): the
    result is then ``(1 - eps^0.75)·2x/(1 + c‖x‖²)`` for c > 0 and NaN for c < 0. ``positive_c`` (static)
    promises ``c > 0`` and drops the spherical region. ``c`` is cast to the points' dtype.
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
    # x_⊥ = x - ⟨x,v̂⟩v̂ in far c > 0 rows (x itself elsewhere), by two Gram-Schmidt passes against v: the
    # first leaves a component of about eps·‖x‖ along v, which `beta` (up to 4/B_x) amplifies until the
    # scalar gap_y no longer describes the vector (rows left the ball without the second pass).
    xv_far = jnp.where(hyp_far, xv, zero)
    perp_D = x_D - (xv_far * inv_sq) * v_D
    # Two barriers, one per pass, each because its pass's result has two consumers that must see one copy.
    # This one: the first pass's x_⊥ feeds the reduction `resid` and the second pass's subtraction below. XLA:GPU
    # may fuse `x - (xv/‖v‖²)·v` into each consumer; its fusion autotuner times the native and the Triton emitter
    # per reduction and, when the GPU is busy while the call compiles, can pick Triton for `resid`. The Triton
    # kernel recomputes x_⊥ with other rounding than the copy the second pass reads, so the second pass no
    # longer removes the component along v that `resid` measured; beta amplifies what is left, the scalar clamp
    # misses it, and float32 results left the ball by up to 13 % on an A100 (programs fixed per process).
    perp_D = cast(Array, jax.lax.optimization_barrier(perp_D))
    resid = jnp.where(hyp_far, jnp.dot(perp_D, v_D, precision=MATMUL_PRECISION), zero)
    perp_D = perp_D - (resid * inv_sq) * v_D
    # The second barrier: the clamp below reads perp_sq, the output reads perp_D, and both must see the same
    # vector. Without it XLA:GPU recomputes perp_D inside each consumer's fusion with its own rounding; where
    # x_⊥ is itself rounding noise (a tiny step exactly antiparallel to a base point at the cap, ~eps·‖x‖
    # amplified by beta ~ 6e5) the copies differed by percents and results left the ball by up to 16 % on an A100.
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
    # Cartesian, y = beta·x + kappa·v̂/√c, keeps the stored x and is right to rounding while kappa is
    # small. Past kappa = 1/4 its two terms cancel along v̂ (by up to 1/(1 - √c‖x‖)) and the frame form
    # y = along·v̂/√c + beta·x_⊥ takes over. The frame form everywhere re-derives x's component along v̂
    # from a rounded dot product and lost up to 8x the inputs' rounding floor on outward steps.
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
        # ‖cos·v̂ - √k·sin·x‖². No floor: it is legitimately as small as cos²(θ/2) ~ 1e-33 (float64, x = 0,
        # θ = π), where a floor at MIN_NORM returned a point 3.0 away; it is 0 only where the geodesic
        # reaches the chart's point at infinity, and inf is the right loud answer there.
        den_s = cz * cz - cross + k_x_sq * sz * sz
        coef_v = jnp.where(sph_far, gap_s * cz * sz * inv_norm / (sqrt_k * den_s), coef_v)
        coef_w = jnp.where(sph_far, ((cz - sz) * (cz + sz) - cross) / den_s, coef_w)

    # Scalar clamp to the bound `_proj` applies: ‖y‖² = (1 - gap_y)/c exactly, so no reduction over y.
    # The scalar describes the returned vector only if both read the same perp_D (through perp_sq and w_D);
    # the second barrier above guarantees it, the GPU otherwise recomputes perp_D per fusion.
    # The identity also needs the true B_x. A base point that was never projected, past the cap with its gap
    # below `floor_b` or outside the ball, has a floored gap_x, and gap_y then describes a point other than
    # the one built (it put the result 26 eps above the bound past the cap and left a point outside the ball
    # outside it). Those rows take c‖y‖² from the coefficients instead, ‖coef_v·v + coef_w·w‖² over the
    # input reductions (⟨v, x_⊥⟩ = 0 after the two passes). The double `where` hands every other row
    # zeros: in the spherical region coef_v can be ~1e33, and its square would meet the `where`'s zero
    # cotangent as inf·0. Rows whose gap is not floored, every projected point among them, keep gap_y.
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
    """Gyration ``gyr[x, y]z`` — restores the (broken) commutativity/associativity of ``⊕``.

    Curvature-generic simplified closed form ``z + 2(A·x + B·y)/D``, with
    ``A = -c²⟨x,z⟩‖y‖² + c⟨y,z⟩ + 2c²⟨x,y⟩⟨y,z⟩``, ``B = -c²⟨y,z⟩‖x‖² - c⟨x,z⟩`` and ``D`` the ``⊕``
    denominator; underlies parallel transport. The numerator is evaluated grouped in ``s = x + y``
    (see the implementation notes), which is the same function at every real ``c``.

    References:
        Ungar. "A gyrovector space approach to hyperbolic geometry." 2022.
    """
    x_sqnorm = jnp.dot(x, x, precision=MATMUL_PRECISION)  # scalar
    y_sqnorm = jnp.dot(y, y, precision=MATMUL_PRECISION)  # scalar
    # A·x + B·y = (A - B)·x + B·s with s = x + y, the device `_addition` uses. Substituting
    # ⟨x,z⟩ = ⟨s,z⟩ - ⟨y,z⟩ and ‖s‖² = ‖x‖² + 2⟨x,y⟩ + ‖y‖² gives, exactly and for either sign of c,
    #     A - B = c·(⟨s,z⟩·(1 - c‖y‖²) + c·‖s‖²·⟨y,z⟩),   B = -c·(⟨s,z⟩ - (1 - c‖x‖²)·⟨y,z⟩).
    # `ptransp(v, x, y)` is gyr[y, -x]v, so s = y - x: for two nearby points near the boundary every
    # term above is O(1 - c‖x‖²) on its own, where A·x and B·y were O(1) terms cancelling to that
    # size — and D is O((1 - c‖x‖²)²), so the rounding of the O(1) terms came back amplified by
    # eps/(1 - c‖x‖²)². Measured on a 0.05-nat step at scaled radius 8 (c = 1, float32 vs float64,
    # max over 20 directions): ptransp 1.9e-1 relative wrong before, 6.6e-5 after (the float32
    # floor eps/(1 - c‖x‖²) is 9e-5 there). At s = 0 the correction is an exact 0, so
    # ptransp(v, x, x) returns v bit-for-bit (was 8.4e-2 off in float32, 9.9e-11 in float64).
    # ⟨s,z⟩ and ‖s‖² must be dots on s itself: re-forming them from ⟨x,z⟩ + ⟨y,z⟩ or from
    # ‖x‖² + 2⟨x,y⟩ + ‖y‖² would bring the cancellation straight back.
    s_D = x + y  # (dim,)
    s_sqnorm = jnp.dot(s_D, s_D, precision=MATMUL_PRECISION)  # scalar
    sz = jnp.dot(s_D, z, precision=MATMUL_PRECISION)  # scalar
    yz = jnp.dot(y, z, precision=MATMUL_PRECISION)  # scalar

    coeff_x = c * (sz * (1 - c * y_sqnorm) + c * s_sqnorm * yz)  # A - B, scalar
    coeff_s = -c * (sz - (1 - c * x_sqnorm) * yz)  # B, scalar
    num_D = 2 * (coeff_x * x + coeff_s * s_D)  # (dim,)
    # Same denominator, and the same cancellation, as `_addition`; see `_mobius_denominator`. The
    # five reductions above replace ‖x‖², ‖y‖², ⟨x,y⟩, ⟨x,z⟩, ⟨y,z⟩ one for one; the c > 0
    # denominator reuses ‖x‖², ‖y‖², ‖s‖², and its c ≤ 0 branch adds one reduction.
    # Always the signed `where` dispatch: Poincaré's static `positive_c` path made `ptransp`'s
    # forward 1.09-1.15x as long at D = 512-2048 (float32, B = 2048, CPU), against 0.85-0.95x here.
    denom = _mobius_denominator(x, y, c, sign=1, x_sqnorm=x_sqnorm, y_sqnorm=y_sqnorm, signed_sum_sqnorm=s_sqnorm)

    return z + num_D / denom


def _conformal_factor_batch(x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... 1"]:
    """Conformal factor ``λ_x = 2 / (1 - c‖x‖²)`` over arbitrary leading dims (for the NN layers).

    Floored as :func:`_conformal_factor` is. At the analytic cap value the floor bound for capped
    inputs and zeroed the ``λ`` term of the Poincaré MLR score's input gradient (relative error 1.0).
    """
    dtype = x.dtype
    c_arr = jnp.asarray(c, dtype=dtype)
    x2 = jnp.sum(x**2, axis=-1, keepdims=True)  # (..., 1)
    floor = jnp.where(c_arr > 0, _boundary_divisor_floor(x, c_arr), MIN_NORM)
    denom = floor_at(jnp.asarray(1.0, dtype=dtype) - c_arr * x2, floor)
    return 2.0 / denom
