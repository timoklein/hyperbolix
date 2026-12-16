"""Proper velocity (PV) model of hyperbolic space, the unconstrained ``R^n`` chart.

A PV point is the spatial part of a hyperboloid point, so every finite ``x ∈ R^n`` is a point and
the origin is the zero vector. Chen et al. (2026) write the curvature as ``K < 0``; here
``K = -c`` with ``c > 0``, so the beta factor is ``β_x = 1/√(1 + c·‖x‖²)`` and the metric is
``g_x(u, v) = ⟨u, v⟩ - c·β_x²·⟨x, u⟩·⟨x, v⟩``. The map ``π(x) = β_x/(1 + β_x)·x`` is an isometry
onto the Poincaré ball.

The two-point operations (``addition``, ``gyro_difference``, ``dist``, ``expmap``, ``logmap``,
``ptransp``) lift both points to the hyperboloid with ``pv_to_hyperboloid``, compute there, and
return the spatial part. The lift is exact, so they inherit the hyperboloid's cancellation-free
forms and its float32 limits. The paper's closed PV formulas are not evaluated: for far points
they cancel (see ``_dist`` and ``_expmap``). Do not restore them.

Operations take single points; batch with ``jax.vmap``:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.proper_velocity import ProperVelocity
    >>> manifold = ProperVelocity(dtype=jnp.float32)
    >>> x = jnp.array([0.1, 0.2])
    >>> y = jnp.array([0.3, 0.4])
    >>> d = manifold.dist(x, y, c=1.0)
    >>> x_batch = jnp.array([[0.1, 0.2], [0.15, 0.25]])
    >>> dist_batched = jax.vmap(manifold.dist, in_axes=(0, 0, None))
    >>> distances = dist_batched(x_batch, jnp.roll(x_batch, 1, axis=0), 1.0)

References
----------
Chen et al. "Proper Velocity Neural Networks." ICLR 2026.
Ungar. "A Gyrovector Space Approach to Hyperbolic Geometry." Morgan & Claypool, 2009.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import (
    _arsinhc,
    _origin_far_c,
    _safe_sq_norm_and_norm,
    _scalar_mul_ratio,
    _sinhc,
    asinh,
    cosh,
    floor_at,
    radial_perp_decomposition,
    safe_hypot_norm,
    safe_norm,
    sinh,
)
from ..utils.precision import MATMUL_PRECISION
from ._base import ManifoldBase, _point_dim
from ._mlr_common import _check_mlr_score_form
from .hyperboloid import _addition as _hyperboloid_addition
from .hyperboloid import _compute_mlr_combined as _hyperboloid_compute_mlr_combined
from .hyperboloid import _dist_squared as _hyperboloid_dist_squared
from .hyperboloid import _dist_stable as _hyperboloid_dist
from .hyperboloid import _expmap_spatial as _hyperboloid_expmap_spatial
from .hyperboloid import _gyro_difference_spatial as _hyperboloid_gyro_difference_spatial
from .hyperboloid import _logmap as _hyperboloid_logmap
from .hyperboloid import _ptransp_spatial as _hyperboloid_ptransp_spatial
from .isometry_mappings import pv_to_hyperboloid
from .protocol import ScalarCurvature

# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _create_origin(c: ScalarCurvature, dim: int, dtype=jnp.float32) -> Float[Array, "dim"]:
    """Create PV origin: the zero vector in R^n."""
    del c  # curvature is irrelevant: the PV origin is always 0.
    return jnp.zeros(dim, dtype=dtype)


def _beta(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """PV beta factor ``β_x = 1/√(1 + c·‖x‖²)``, the reciprocal of ``_beta_inv``."""
    return 1.0 / _beta_inv(x, c)


def _beta_inv(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Reciprocal of the PV beta factor, ``1/β_x = √(1 + c·‖x‖²)``.

    Evaluated as ``safe_hypot_norm(√c·x, 1)``, which never forms ``‖x‖²``. PV coordinates are
    unconstrained, so ``dot(x, x)`` does reach the float32 overflow at ``‖x‖ = 1.8e19`` (scaled
    radius about 45); the literal ``sqrt(1 + c·dot(x, x))`` then returns ``inf`` and silently zeroes
    every coefficient built from ``β_x``. Do not restore it, and do not use the two-leg
    ``safe_hypot(1, √c·safe_norm(x))``, which rounds ``‖x‖`` and squares it again. Scaling the
    components by ``√c`` cannot overflow where the result does not, since
    ``1/β_x ≥ √c·max|xᵢ|``.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=x.dtype))
    return safe_hypot_norm(sqrt_c * x, jnp.asarray(1.0, dtype=x.dtype))


def _dpi_x(x: Float[Array, "dim"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Differential of the chart map π: PV → Poincaré (paper Eq. 7 with ``K = -c``).

        dπ_x(v) = β_x/(1+β_x)·v - c·β_x³/(1+β_x)²·⟨x, v⟩·x

    Kept as the chart's differential only; no transport or exponential map may use it. For a radial
    ``v`` the two terms cancel to a factor ``β_x ≈ e^{-a}`` of their size, so the relative error grows
    as ``eps·e^a`` at scaled radius ``a``.
    """
    beta_x = _beta(x, c)
    xv = jnp.dot(x, v, precision=MATMUL_PRECISION)
    one_plus_beta = 1.0 + beta_x
    term1 = (beta_x / one_plus_beta) * v
    term2 = (c * beta_x**3 / one_plus_beta**2) * xv * x
    return term1 - term2


# ---------------------------------------------------------------------------
# PV gyro-operations
# ---------------------------------------------------------------------------


def _addition(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """PV gyroaddition ``x ⊕_U y`` (paper Eq. 2 with ``K = -c``), as the spatial part of the Lorentz boost.

    Paper Eq. 2, ``x ⊕ y = x + y + {(1/β_y - 1) + c·β_x/(1+β_x)·⟨x, y⟩}·x``, is term for term the
    spatial part of the hyperboloid transvection ``Λ_X Y`` (``hyperboloid._addition``) on the lifts
    ``X``, ``Y``, because ``√c·X₀ = 1/β_x``. Computing it on the lift keeps every PV two-point
    operation on one code path.

    ``0 ⊕ y = y`` bit for bit; ``x ⊕ 0`` is ``x`` to one ulp in float32 (``√c·√(1/c)`` rounds). For
    ``(⊖x) ⊕ y`` with ``y ≈ x`` far out, the three terms cancel in this form as in the paper's: use
    ``_gyro_difference``.
    """
    return _hyperboloid_addition(pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)[1:]


def _gyro_difference(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """PV gyro-difference ``(⊖x) ⊕ y``, as the spatial part of the hyperboloid gyro-difference.

    ``⊖x = -x`` in PV, so this equals ``addition(-x, y)``, but that boost loses the small
    difference of two far points. On the exact lift ``x ↦ X = (√(1/c + ‖x‖²), x)``,
    ``(⊖x) ⊕_U y = ((⊖X) ⊕_H Y)[1:]``, and ``hyperboloid._gyro_difference_spatial`` evaluates the
    right side without cancellation: a Cartesian inverse boost when either point has scaled radius
    ``√c·‖x‖ ≤ 0.1`` (it keeps the derivative in the base point at the origin), the polar frame
    otherwise.

    Args:
        x: PV point, shape (dim,) — the point subtracted
        y: PV point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Gyrovector difference ``(⊖x) ⊕ y``, shape (dim,)
    """
    return _hyperboloid_gyro_difference_spatial(pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)


def _scalar_mul(t: Float[Array, ""] | float, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """PV scalar multiplication ``t ⊗_U x`` (paper Eq. 3 with ``K = -c``).

        t ⊗ x = sinh(t · asinh(√c·‖x‖)) · x / (√c·‖x‖),     t ⊗ 0 = 0

    Near ``x = 0`` the factor is a smooth series in ``t`` and ``z² = c‖x‖²`` (``_scalar_mul_ratio``),
    so every derivative in ``x``, ``t`` and ``c`` is finite and correct at ``x = 0`` and ``t = 0``.
    Past the series seam it is the closed form on ``z = √c·safe_norm(x)``, which does not overflow
    for unbounded ``x``. ``_origin_far_c`` sets ``c`` to 1 inside the root where the series is
    selected, so ``c = 0`` has a finite ``c``-gradient.
    """
    x_sq, x_norm = _safe_sq_norm_and_norm(x)
    z_sq = c * x_sq[..., None]
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * x_norm[..., None]

    # sinh is the overflow-protected variant; asinh is stable on all of R.
    def closed_form(t_, z_):
        return sinh(t_ * asinh(z_)) / z_

    scale = _scalar_mul_ratio(t, z_sq, z, ratio=_sinhc, inverse_ratio=_arsinhc, closed_form=closed_form)
    return scale * x


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


def _dist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance ``d(x, y)`` on PV, through the exact hyperboloid lift.

    Paper Eq. 13, ``(1/√c)·asinh(√c·‖(⊖x) ⊕ y‖)``, is not evaluated: the gyro-difference is a sum of
    three terms of size ``e^(a+b)/√c`` (``a``, ``b`` the scaled radii of ``x`` and ``y``) that must
    cancel to ``sinh(θ)/√c``, ``θ = √c·d(x, y)``. All digits are gone once ``a + b - θ`` passes
    ``ln(1/eps)``, 15.9 in float32 and 36.0 in float64, as for the literal Minkowski product on the
    hyperboloid. Do not restore it.

    The lift only appends the time coordinate ``√(1/c + ‖x‖²)``, a sum of positives, so
    ``d_PV(x, y) = d_H(X, Y)`` exactly, and the hyperboloid distance forms ``sinh²(θ/2)`` as a sum
    of two non-negative terms (``hyperboloid._half_angle``). ``d(x, x)`` is exactly 0 with an exactly
    zero gradient.
    """
    return _hyperboloid_dist(pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)


def _sqdist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared geodesic distance ``d(x, y)²`` on PV, the hyperboloid's ``_dist_squared`` of the exact lifts.

    ``d_PV(x, y) = d_H(X, Y)`` exactly (``_dist``), so the squared distance is the hyperboloid's: a series in the
    polynomial ``sinh²(θ/2)`` near a coincident pair, with value 0 and Hessian twice the metric at ``x == y``, and
    ``(4/c)·arcsinh(S)²`` farther out. Do not square ``_dist``: its Hessian at a coincident pair is 0.
    """
    return _hyperboloid_dist_squared(pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance from the PV origin, ``d(0, x) = (1/√c)·asinh(√c·‖x‖)`` (paper Thm 4.3).

    ``safe_norm``, not ``jnp.linalg.norm``, whose VJP at ``x = 0`` is NaN, and the origin is where
    this is most often differentiated. The norm is not floored at ``MIN_NORM``: it is no divisor
    here, so ``d(0, 0)`` is exactly 0 and a tiny radius is reported exactly.
    """
    sqrt_c = jnp.sqrt(c)
    x_norm = safe_norm(x)
    return asinh(sqrt_c * x_norm) / sqrt_c


# ---------------------------------------------------------------------------
# Exp / log maps
# ---------------------------------------------------------------------------


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map from the origin, ``exp_0(v) = sinh(√c·‖v‖)·v/(√c·‖v‖)`` (paper Thm 4.3).

    Evaluated as ``_sinhc(c‖v‖²)·v``, smooth in the polynomial ``c‖v‖²``, so every derivative in
    ``v`` and ``c`` is finite and correct at ``v = 0``; a norm floored at ``MIN_NORM`` gives NaN
    second ``c``-derivatives there in float32. Past the series seam (``c‖v‖² ≥ 1/16``) the root
    comes from ``safe_norm``, since ``‖v‖²`` overflows float32 past coordinate 1.8e19.
    ``_origin_far_c`` sets ``c`` to 1 inside the root where the series is selected.
    """
    v_sq, v_norm = _safe_sq_norm_and_norm(v)
    z_sq = c * v_sq[..., None]
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * v_norm[..., None]
    return _sinhc(z_sq, z) * v


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map to the origin, ``log_0(y) = asinh(√c·‖y‖)·y/(√c·‖y‖)`` (paper Thm 4.3).

    Evaluated as ``_arsinhc(c‖y‖²)·y``, smooth at ``y = 0`` in every derivative, with the closed
    form's root from ``safe_norm`` as in ``_expmap_0``: ``c‖y‖²`` overflows float32 at scaled radius
    ``a ≈ 44.4``, while the root stays finite up to the ``a ≈ 45`` ceiling.
    """
    y_sq, y_norm = _safe_sq_norm_and_norm(y)
    z_sq = c * y_sq[..., None]
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * y_norm[..., None]
    return _arsinhc(z_sq, z) * y


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map at ``x``, as the spatial part of the hyperboloid map.

    Paper Eq. 10, ``exp_x(v) = x ⊕ ((1+β_x)/β_x·sinhc(√c·‖v‖_x)·dπ_x(v))``, is not evaluated: for a
    radial ``v`` the two terms of ``dπ_x(v)`` cancel to a factor ``β_x ≈ e^{-a}`` of their size, so
    the relative error of the direction grows like ``eps·e^a`` at scaled radius ``a``, and the landing ``x ⊕ ·`` adds
    ``eps·e^{2a}``. The result stays finite and plausible, so the error is silent. Do not restore it.

    A PV tangent ``v`` at ``x`` lifts to the hyperboloid tangent ``V = (⟨x, v⟩/X₀, v)`` at
    ``X = (√(1/c + ‖x‖²), x)``, and ``exp^PV_x(v) = exp^H_X(V)[1:]`` exactly.
    ``hyperboloid._expmap_spatial`` reads only spatial parts and ``X₀``, so it takes ``(v, X)``
    without forming ``V₀``. It lands ``cosh(θ)·x + sinhc(θ)·v`` with
    ``θ² = c·‖v_⊥‖² + (⟨v, x̂⟩/X₀)²`` fed to series-backed ``cosh(√·)`` and ``sinhc``: correct first
    and second derivatives at ``v = 0``, and ``exp_x(0) = x`` bit for bit.
    """
    return _hyperboloid_expmap_spatial(v, pv_to_hyperboloid(x, c), c)


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map at ``x``, as the spatial part of the hyperboloid log.

    Paper Eq. 11, ``log_x(y) = asinhc(√c·‖z‖)·(z + c·β_x/(1+β_x)·⟨x, z⟩·x)`` with
    ``z = (⊖x) ⊕ y``, is not evaluated: it is built on the ``z`` of ``_dist`` and cancels the same
    way, in its length and in its direction. Do not restore it.

    The lift's differential is the identity on spatial parts, so ``log^PV_x(y) = log^H_X(Y)[1:]``
    exactly. ``hyperboloid._logmap`` takes its displacement form for a close pair
    (``sinh(θ/2) ≤ 0.5``) or when either point has scaled radius ``√c·‖x‖ ≤ 0.1``, and its
    polar-frame form otherwise; both are analytic where selected, so autodiff gives correct
    derivatives at the origin, in the base point too. ``‖log_x(y)‖_x = d(x, y)`` to rounding.
    """
    return _hyperboloid_logmap(pv_to_hyperboloid(y, c), pv_to_hyperboloid(x, c), c)[1:]


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Euclidean retraction ``x + v``, a first-order approximation of ``_expmap``; PV needs no projection."""
    del c  # PV is unconstrained -- no projection needed.
    return x + v


# ---------------------------------------------------------------------------
# Parallel transport
# ---------------------------------------------------------------------------


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Parallel transport from the origin to ``y`` (paper Thm 4.3 with ``K = -c``).

        PT_{0→y}(v) = v + c·β_y/(1+β_y)·⟨y, v⟩·y

    Evaluated in closed form: it never forms ``dπ_x`` and its two terms have the same sign along
    ``y``, so it has no cancellation.
    """
    beta_y = _beta(y, c)
    yv = jnp.dot(y, v, precision=MATMUL_PRECISION)
    coef = c * beta_y / (1.0 + beta_y)
    return v + coef * yv * y


def _ptransp(
    v: Float[Array, "dim"],
    x: Float[Array, "dim"],
    y: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Parallel transport from ``T_x`` to ``T_y``, as the spatial part of the hyperboloid transport.

    Paper Eq. 12 routes ``v`` through ``dπ_x``, whose terms cancel to a factor ``β_x ≈ e^{-a}`` on a
    radial ``v``, multiplies the residue back up by ``(1+β_x)/β_x ≈ e^a``, and applies a Möbius
    gyration in the Poincaré chart. In float32 (``c = 0.5``) it returned radial transported vectors
    pointing backwards at ``a = 10`` and 12, finite and of plausible size. Do not restore it.

    With the tangent lift of ``_expmap``, ``PT^PV_{x→y}(v) = PT^H_{X→Y}(V)[1:]`` exactly, and
    ``hyperboloid._ptransp_spatial`` takes ``(v, X, Y)`` without forming ``V₀``. It uses the
    closed form when either point has scaled radius ``≤ 0.1`` and the polar frame of the pair
    otherwise; both have correct first and second derivatives. Where the geodesic passes closer to the
    origin than ``x`` (a long inward transport, or two far points at a wide angle), the float32 error is of
    order ``eps·cosh(a)`` relative to ``‖v‖``, ``a`` the larger scaled radius of the two points.

    Args:
        v: PV tangent vector at x, shape (dim,)
        x: PV point, shape (dim,)
        y: PV point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Parallel transported tangent vector at y, shape (dim,)
    """
    return _hyperboloid_ptransp_spatial(v, pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)


# ---------------------------------------------------------------------------
# Tangent space
# ---------------------------------------------------------------------------


def _tangent_at_origin_cartesian(
    v: Float[Array, "dim"], x: Float[Array, "dim"], near_origin: Array, c: ScalarCurvature
) -> Float[Array, "dim"]:
    """``PT_{x→origin}(v)`` in the Cartesian chart, for a base point near the origin.

    The PV form of the hyperboloid helper of the same name, with ``1/β_x = √c·x₀``:
    ``v - c·⟨x, v⟩/((1/β_x)·(1/β_x + 1))·x``. Transport is an isometry onto the Euclidean metric at
    the origin, so Euclidean products of these vectors are the tangent inner products at ``x``.
    ``_tangent_norm`` and ``_tangent_inner`` use them for ``√c·‖x‖ ≤ 0.1``, where the
    radial/perpendicular split divides by ``‖x‖`` and its gradient in ``x`` loses about
    ``eps/(√c·‖x‖)``. Where ``near_origin`` is false this arm gets the zero vector, so its
    coefficients stay finite however far ``x`` is.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: PV point, shape (dim,)
        near_origin: Scalar bool, whether ``x`` is inside the neighborhood
        c: Curvature (positive)

    Returns:
        The transported vector, shape (dim,)
    """
    cartesian_x = jnp.where(near_origin, x, jnp.zeros_like(x))
    beta_inv = _beta_inv(cartesian_x, c)
    xv = jnp.dot(cartesian_x, v, precision=MATMUL_PRECISION)
    # Cast c: a strongly typed float64 curvature must not promote float32 points (the split arm does not).
    return v - (jnp.asarray(c, dtype=x.dtype) * xv / (beta_inv * (beta_inv + 1.0))) * cartesian_x


def _tangent_inner(
    u: Float[Array, "dim"],
    v: Float[Array, "dim"],
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, ""]:
    """Riemannian inner product ``⟨u, v⟩_x`` (paper Eq. 1 with ``K = -c``), free of cancellation.

    The literal ``g_x(u, v) = ⟨u, v⟩ - c·β_x²·⟨x, u⟩·⟨x, v⟩`` loses ``eps·cosh²(a)`` of relative
    accuracy at scaled radius ``a``, as ``Hyperboloid._tangent_inner`` does. Splitting ``u`` and
    ``v`` into ``radial(u) = ⟨u, x̂⟩`` and ``perp(u) = u - radial(u)·x̂`` makes the metric diagonal:

        g_x(u, v) = ⟨perp(u), perp(v)⟩ + (β_x·radial(u))·(β_x·radial(v)),

    a sum with nothing subtracted. ``β_x`` enters as a division by ``1/β_x ≥ 1`` (``_beta_inv``),
    which needs no floor and never forms ``‖x‖²``. At ``x = 0`` ``radial_perp_decomposition``
    returns ``radial = 0`` and ``perp = u``, the Euclidean limit. A base point with
    ``√c·‖x‖ ≤ 0.1`` takes the Cartesian arm (``_tangent_at_origin_cartesian``) for the gradient
    in ``x``.

    Args:
        u: Tangent vector at x, shape (dim,)
        v: Tangent vector at x, shape (dim,)
        x: PV point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Riemannian inner product ⟨u, v⟩_x, scalar
    """
    radial_u, perp_u_D = radial_perp_decomposition(u, x)
    radial_v, perp_v_D = radial_perp_decomposition(v, x)
    beta_inv = _beta_inv(x, c)  # 1/β_x = √(1 + c‖x‖²) ≥ 1, so no floor is needed
    polar = jnp.dot(perp_u_D, perp_v_D, precision=MATMUL_PRECISION) + (radial_u / beta_inv) * (radial_v / beta_inv)
    # A base point near the origin takes the Cartesian chart, for the derivative with respect to x:
    # see `_tangent_at_origin_cartesian`.
    near_origin = jnp.sqrt(jnp.asarray(c, dtype=x.dtype)) * safe_norm(x) <= 1e-1  # the hyperboloid's `_NEAR_ORIGIN`
    cartesian = jnp.dot(
        _tangent_at_origin_cartesian(u, x, near_origin, c),
        _tangent_at_origin_cartesian(v, x, near_origin, c),
        precision=MATMUL_PRECISION,
    )
    return jnp.where(near_origin, cartesian, polar)


def _tangent_norm(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Riemannian norm ``‖v‖_x = √g_x(v, v)``, as the hypotenuse of two non-negative legs.

    The split of ``_tangent_inner`` gives ``√(‖perp(v)‖² + (β_x·radial(v))²)``, which
    ``safe_hypot_norm`` evaluates in one reduction without forming either square. Its double
    ``where`` gives an exact 0 with a zero derivative at ``v = 0``, so no ``safe_sqrt`` or floor is
    needed. Do not take the root of the literal ``g_x(v, v)``: in float32 at ``c = 1`` it is off by
    0.59 for a unit radial vector at ``a = 8``.

    Args:
        v: Tangent vector at x, shape (dim,)
        x: PV point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Riemannian norm ‖v‖_x, scalar
    """
    radial, perp_D = radial_perp_decomposition(v, x)
    polar = safe_hypot_norm(perp_D, radial / _beta_inv(x, c))
    # A base point near the origin takes the Cartesian chart, for the derivative with respect to x:
    # see `_tangent_at_origin_cartesian`. `safe_norm` keeps the exact zero and the zero gradient at
    # v = 0.
    near_origin = jnp.sqrt(jnp.asarray(c, dtype=x.dtype)) * safe_norm(x) <= 1e-1  # the hyperboloid's `_NEAR_ORIGIN`
    cartesian = safe_norm(_tangent_at_origin_cartesian(v, x, near_origin, c))
    return jnp.where(near_origin, cartesian, polar)


def _tangent_proj(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Tangent-space projection, the identity: ``T_x PV = R^n``."""
    del x, c
    return v


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Riemannian gradient under the PV metric, ``rgrad = grad + c·⟨x, grad⟩·x``.

    The metric is ``g_x(u, v) = ⟨u, A(x)v⟩`` with ``A(x) = I - c·β_x²·x xᵀ``, and Sherman-Morrison
    gives ``A(x)⁻¹ = I + c·x xᵀ``.
    """
    xg = jnp.dot(x, grad, precision=MATMUL_PRECISION)
    return grad + c * xg * x


# ---------------------------------------------------------------------------
# Projection & validation
# ---------------------------------------------------------------------------


def _proj(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Projection onto PV, the identity (PV is all of ``R^n``); a non-finite point passes through and stays loud."""
    del c
    return x


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Whether ``x`` is finite: every finite point of ``R^n`` is on PV. ``atol`` is accepted for API parity and unused."""
    del c, atol
    return jnp.all(jnp.isfinite(x))


def _is_in_tangent_space(
    v: Float[Array, "dim"],
    x: Float[Array, "dim"],
    c: ScalarCurvature,
    atol: float | None = None,
) -> Array:
    """Whether ``v`` is finite: every finite vector is tangent at every PV point. ``atol`` is unused."""
    del x, c, atol
    return jnp.all(jnp.isfinite(v))


def _embed_spatial_0(v_spatial: Float[Array, "... n"]) -> Float[Array, "... n"]:
    """Identity embedding: PV has no time coordinate to prepend (kept for API parity)."""
    return v_spatial


# ---------------------------------------------------------------------------
# Batch-compatible helpers (used by NN layers)
# ---------------------------------------------------------------------------


def _compute_mlr(
    x: Float[Array, "batch in_dim"],
    z: Float[Array, "out_dim in_dim"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    min_enorm: float = 1e-15,
    score_form: str = "direct",
) -> Float[Array, "batch out_dim"]:
    """PV multinomial logistic regression (paper Thm 5.2, Eq. 19 with ``K = -c``).

    For class ``k`` with parameters ``(z_k, r_k)`` the signed margin to the PV hyperplane is

        v_k(x) = (‖z_k‖/√c) · asinh(cosh(√c·r_k)·√c/‖z_k‖·⟨x, z_k⟩ - sinh(√c·r_k)·√(1 + c·‖x‖²))

    The ``asinh`` argument is not clamped, as in the Poincaré and hyperboloid MLR helpers.

    Args:
        x: PV points, shape (batch, in_dim).
        z: Per-class spatial directions, shape (out_dim, in_dim).
        r: Per-class scalar offsets, shape (out_dim, 1).
        c: Curvature (positive).
        min_enorm: Floor on ‖z‖ when normalizing z.
        score_form: Static. ``"direct"`` (default) is the formula above; ``"combined"`` is
            ``hyperboloid._compute_mlr_combined`` on the lift ``(x₀, x)``, ``x₀ = √(1 + c‖x‖²)/√c``.
            See ``ProperVelocity.compute_mlr``.

    Returns:
        MLR scores, shape (batch, out_dim).
    """
    _check_mlr_score_form(score_form)
    sqrt_c = jnp.sqrt(c)
    sr_1P = sqrt_c * r.T  # (1, P)

    # `z_norm_P1` divides below, hence the floor; `safe_norm` does not overflow float32.
    z_norm_P1 = floor_at(safe_norm(z)[:, None], min_enorm)  # (P, 1)

    # sqrt(1 + c*||x||^2) without forming ||x||^2, which overflows float32; see `_beta_inv`.
    beta_inv_x_B1 = safe_hypot_norm(sqrt_c * x, jnp.asarray(1.0, dtype=x.dtype))[:, None]  # (B, 1)

    # Pinned HIGHEST: the MLR logits are a decision quantity, and this dot enters the asinh
    # argument as a difference of a radial and an angular term (see hyperbolix.utils.precision).
    xz_BP = jnp.einsum("bi,oi->bo", x, z, precision=MATMUL_PRECISION)  # (B, P)
    if score_form == "combined":
        # The PV score is the hyperboloid score of the lift (x₀, x): √c·x₀ = √(1 + c‖x‖²) is
        # `beta_inv_x_B1`, and ⟨x, z⟩ is the hyperboloid's spatial product.
        return _hyperboloid_compute_mlr_combined(beta_inv_x_B1 / sqrt_c, x, xz_BP, z, r, c, min_enorm)

    # Eq. 19 asinh argument, in (B, P).
    term_A_BP = cosh(sr_1P) * (sqrt_c / z_norm_P1.T) * xz_BP
    term_B_BP = sinh(sr_1P) * beta_inv_x_B1
    asinh_arg_BP = term_A_BP - term_B_BP

    # No clamp on the asinh argument: asinh is defined on all of R, and a clamp would turn an
    # overflowed input into a finite logit (see `hyperboloid._compute_mlr_from_products`).
    return (z_norm_P1.T / sqrt_c) * asinh(asinh_arg_BP)


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class ProperVelocity(ManifoldBase):
    """Proper velocity (PV) model of hyperbolic space with curvature ``-c``.

    A point is any vector of ``R^n``: the spatial part of a hyperboloid point, or a relativistic
    proper velocity (Ungar 2009). The two-point operations (``dist``, ``addition``,
    ``gyro_difference``, ``expmap``, ``logmap``, ``ptransp``) run on the exact lift to the
    hyperboloid, so in float32 they have the hyperboloid's accuracy and limits at large radius
    (``docs/user-guide/numerical-stability/limits-by-manifold.md#proper-velocity``).

    Args:
        dtype: Target JAX dtype for computations (default: ``jnp.float32``).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds.proper_velocity import ProperVelocity
        >>>
        >>> manifold = ProperVelocity(dtype=jnp.float64)
        >>> x = jnp.array([0.1, 0.2], dtype=jnp.float32)
        >>> y = jnp.array([0.3, 0.4], dtype=jnp.float32)
        >>> with jax.enable_x64(True):  # float64 needs x64 enabled
        ...     d = manifold.dist(x, y, c=1.0)
        >>> d.dtype
        dtype('float64')
    """

    # -- Structural helpers --------------------------------------------------

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The PV origin, the zero vector of length ``dim``, in the manifold's dtype (``c`` does not move it)."""
        return _create_origin(self._cast_c(c), _point_dim(dim), self.dtype)

    def beta(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """PV beta factor β_x = 1/√(1 + c·||x||²)."""
        return _beta(self._cast(x), self._cast_c(c))

    # -- Gyro-operations -----------------------------------------------------

    def proj(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Projection onto PV: the identity (PV is R^n; non-finite entries pass through)."""
        return _proj(self._cast(x), self._cast_c(c))

    def addition(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """PV gyroaddition x ⊕_U y."""
        return _addition(self._cast(x), self._cast(y), self._cast_c(c))

    def gyro_difference(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """PV gyro-difference ``(⊖x) ⊕ y``, free of cancellation.

        Equal to ``addition(scalar_mul(-1, x), y)``, which loses digits when the result lies much
        closer to the origin than the operands. Use this to center a batch or to compare two far
        points. Plain autodiff gives the right derivatives at the origin, the base point's included.
        """
        return _gyro_difference(self._cast(x), self._cast(y), self._cast_c(c))

    def scalar_mul(self, r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """PV scalar multiplication r ⊗_U x."""
        x = self._cast(x)
        r_cast = jnp.asarray(r, dtype=x.dtype)
        return _scalar_mul(r_cast, x, self._cast_c(c))  # type: ignore[arg-type]

    # -- Distance ------------------------------------------------------------

    def dist(
        self,
        x: Float[Array, "dim"],
        y: Float[Array, "dim"],
        c: ScalarCurvature,
    ) -> Float[Array, ""]:
        """Geodesic distance between PV points."""
        return _dist(self._cast(x), self._cast(y), self._cast_c(c))

    def dist_0(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Geodesic distance from the PV origin."""
        return _dist_0(self._cast(x), self._cast_c(c))

    def sqdist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared geodesic distance ``d(x, y)²``, through the exact hyperboloid lift.

        Computes ``Hyperboloid.sqdist`` of the lifts ``(√(1/c + ‖x‖²), x)`` and ``(√(1/c + ‖y‖²), y)``:
        ``(4/c)·arcsinh(S)²`` with ``S = sinh(√c·d/2)`` formed without cancellation, which is the square of
        ``dist``. Use it for squared distances in losses and second-order methods. At a coincident pair its
        Hessian is twice the metric, while ``dist(x, y, c) ** 2`` has Hessian 0 there, because ``dist`` has a
        kink at ``x == y`` where its value and gradient are 0. Accuracy and limits are the hyperboloid's.

        Parameters
        ----------
        x : Array, shape (dim,)
            PV point.
        y : Array, shape (dim,)
            PV point.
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
        """Exponential map at x."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map from the origin."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def logmap(self, y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map at x, through the exact hyperboloid lift.

        Plain autodiff gives the right derivatives at the origin, the base point's included.
        """
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map to the origin."""
        return _logmap_0(self._cast(y), self._cast_c(c))

    def retraction(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Euclidean retraction ``x + v``, a first-order approximation of ``expmap``; PV needs no projection."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    # -- Parallel transport --------------------------------------------------

    def ptransp(
        self,
        v: Float[Array, "dim"],
        x: Float[Array, "dim"],
        y: Float[Array, "dim"],
        c: ScalarCurvature,
    ) -> Float[Array, "dim"]:
        """Parallel transport of v from T_x PV to T_y PV, through the exact hyperboloid lift."""
        return _ptransp(self._cast(v), self._cast(x), self._cast(y), self._cast_c(c))

    def ptransp_0(self, v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Parallel transport v from T_0 PV to T_y PV."""
        return _ptransp_0(self._cast(v), self._cast(y), self._cast_c(c))

    # -- Tangent space -------------------------------------------------------

    def tangent_inner(
        self,
        u: Float[Array, "dim"],
        v: Float[Array, "dim"],
        x: Float[Array, "dim"],
        c: ScalarCurvature,
    ) -> Float[Array, ""]:
        """Riemannian inner product ⟨u, v⟩_x."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Riemannian norm ||v||_x."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_proj(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Tangent-space projection (identity for PV)."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(self, grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Convert Euclidean gradient to Riemannian gradient."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    # -- Validation ----------------------------------------------------------

    def is_in_manifold(self, x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Check that all entries are finite (PV has no constraint, so ``atol`` is unused)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check that v has finite entries (T_x PV = R^n, so ``atol`` is unused)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)

    def embed_spatial_0(self, v_spatial: Float[Array, "... n"]) -> Float[Array, "... n"]:
        """Identity embedding (no time coordinate). Kept for API parity."""
        return _embed_spatial_0(self._cast(v_spatial))

    # -- Batch helpers -------------------------------------------------------

    def compute_mlr(
        self,
        x: Float[Array, "batch in_dim"],
        z: Float[Array, "out_dim in_dim"],
        r: Float[Array, "out_dim 1"],
        c: ScalarCurvature,
        *,
        eps: float = 1e-15,
        score_form: str = "direct",
    ) -> Float[Array, "batch out_dim"]:
        """PV multinomial logistic regression (paper Thm 5.2).

        The score is ``(‖z‖/√c)·asinh(A)`` with ``A = cosh(rho)·√c·q - sinh(rho)·√(1 + c‖x‖²)``,
        ``rho = √c·r`` the scaled offset and ``q = ⟨x, z/‖z‖⟩``: the hyperboloid score of the lift
        ``(x₀, x)``, ``x₀ = √(1/c + ‖x‖²)``. ``score_form`` is a static choice of how ``A`` is evaluated;
        any other value raises ``ValueError``:

        - ``"direct"`` (default): the two products as written. Near its hyperplane a float32 score
          loses about ``eps·e^{a+|rho|}/4`` in ``A`` (``a`` the scaled radius of ``x``): at ``a = 10``,
          ``rho = 4`` a largest logit error of about 0.15 on an A100 (``c = 1``, width 512).
        - ``"combined"``: the combined form of ``Hyperboloid.compute_mlr`` on the lift. Its two
          products are of size ``e^{a-|rho|}``, so the offset no longer adds to the error; what is
          left is the size of a half-ulp change of the stored input and parameters. It evaluates
          batch·out_dim·dim differences elementwise, where the direct form is one matrix product.
          Value and derivatives (in ``x``, ``z``, ``r`` and ``c``) are the direct form's.

        Past a scaled offset ``|√c·r|`` of 87.8 (float32), both forms compute with the clipped ``sinh``
        of ``math_utils``, as described at ``Hyperboloid.compute_mlr``.
        """
        _check_mlr_score_form(score_form)
        return _compute_mlr(self._cast(x), self._cast(z), self._cast(r), self._cast_c(c), eps, score_form)
