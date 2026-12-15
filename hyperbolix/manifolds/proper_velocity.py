"""Proper Velocity (PV) manifold - class-based API with dtype control.

JAX port with vmap-native API. All functions operate on single points/vectors
in R^n. Use jax.vmap for batch operations.

Convention
----------
Paper (Chen et al. 2026) uses curvature ``K < 0`` with
``β_x = 1/√(1 - K·||x||²)``. We keep hyperbolix's ``c > 0`` convention
(sectional curvature ``-c``), substituting ``K = -c``. All formulas below
are expressed in the ``c > 0`` form:

- PV beta factor: ``β_x = 1/√(1 + c·||x||²)``
- Riemannian metric: ``g_x(u, v) = ⟨u, v⟩ - c·β_x²·⟨x, u⟩·⟨x, v⟩``
- Origin: the zero vector ``0 ∈ R^n`` (PV has no time coordinate; unlike
  the Hyperboloid model, points are not constrained).

The PV space is an **unconstrained** ``R^n`` model of hyperbolic geometry
rooted in special relativity's proper velocity. It is algebraically a
gyrovector space (isomorphic to the Poincaré ball via
``π(x) = (β_x / (1 + β_x)) · x``) and carries a Riemannian metric that
makes that isomorphism an isometry.

JIT Compilation & Batching
---------------------------
All functions work on single points and return scalars or vectors.
Use jax.vmap for batching and jax.jit for compilation:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.proper_velocity import ProperVelocity
    >>>
    >>> manifold = ProperVelocity(dtype=jnp.float32)
    >>> x = jnp.array([0.1, 0.2])
    >>> y = jnp.array([0.3, 0.4])
    >>> d = manifold.dist(x, y, c=1.0)
    >>>
    >>> # Batch operations via vmap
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
    """PV beta factor β_x = 1/√(1 + c·||x||²). Reciprocal of :func:`_beta_inv`, see there."""
    return 1.0 / _beta_inv(x, c)


def _beta_inv(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Reciprocal of the PV beta factor: 1/β_x = √(1 + c·||x||²).

    Evaluated as ``safe_hypot_norm(√c·x, 1)`` rather than ``sqrt(1 + c·dot(x, x))``.
    Proper-velocity coordinates are unconstrained -- that is the point of the model -- so
    ``dot(x, x)`` genuinely reaches the float32 overflow at ``‖x‖ = 1.8e19`` (geodesic radius
    ``arcsinh(1.8e19) ≈ 45``), where the old form returned ``inf`` and ``_beta`` collapsed to 0,
    silently zeroing every coefficient built from it. ``safe_hypot_norm`` never materialises the
    square either, and unlike the two-leg ``safe_hypot(1, √c·safe_norm(x))`` it does not round
    ``‖x‖`` to the dtype and then square it again. Measured against an 80-bit reference over
    ``c ∈ {0.3, 1, 2.5}``, dims 2/8/16, both dtypes, radii 1e-3…1e3: mean 0.25 ulp and max 2,
    against 0.32 and max 3 for the two-leg form.

    ``√c·x``, not ``√c·‖x‖``: scaling the components cannot overflow where the result does not,
    because ``1/β_x ≥ √c·‖x‖ ≥ √c·max|xᵢ|``. The alternative that scales the scalar leg instead,
    ``√c·safe_hypot_norm(x, 1/√c)``, is exact at ``c = 1`` but loses to this one at ``c = 2.5``
    (mean 0.45 ulp in float64), where ``1/√c`` is itself inexact.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=x.dtype))
    return safe_hypot_norm(sqrt_c * x, jnp.asarray(1.0, dtype=x.dtype))


def _dpi_x(x: Float[Array, "dim"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Differential of π: PV → Poincaré (paper Eq. 7 with K = -c).

    dπ_x(v) = β_x/(1+β_x)·v - c·β_x³/(1+β_x)²·⟨x, v⟩·x

    **No longer on any transport or exponential path.** For a radial ``v`` the two terms' radial
    coefficients cancel down to a factor ``β_x ≈ e^{-a}`` of the operands, so the relative error of
    the result grows like ``eps·e^{a}`` (quantified at :func:`_expmap`). :func:`_expmap` and
    :func:`_ptransp` both went through it and now go through the exact hyperboloid lift instead.
    What is left is the chart map's own differential, which is what
    ``tests/test_pv_manifold.py::test_pv_dpi_norm_identity`` pins: ``‖dπ_x(v)‖`` is the Poincaré
    image of the PV tangent norm, an identity of the chart, not a step anything takes.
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
    """PV gyroaddition ``x ⊕_U y`` (paper Eq. 2 with K = -c), as the spatial part of the Lorentz boost.

    **The identity.** Ungar builds the proper-velocity gyrogroup out of the Lorentz boosts, and the
    two spellings are the same expression term for term, not merely the same map. Paper Eq. 2 is
    ``x ⊕ y = x + y + {(1/β_y - 1) + c·β_x/(1+β_x)·⟨x, y⟩}·x``;
    :func:`~hyperbolix.manifolds.hyperboloid._addition` is the transvection ``Λ_X Y``, whose spatial
    part is ``√c·x·Y₀ + y + c·⟨x, y⟩/(1 + √c·X₀)·x``. On the exact lift
    ``X = pv_to_hyperboloid(x, c) = (√(1/c + ‖x‖²), x)`` (see :func:`_expmap`) one has
    ``√c·X₀ = √(1 + c‖x‖²) = 1/β_x`` and ``√c·Y₀ = 1/β_y``, so the two agree coefficient by
    coefficient; the ambient form only splits ``(1/β_y)·x`` into ``x + (1/β_y - 1)·x``. Measured in
    float64 over ``c ∈ {0.1, 0.5, 1, 3}``, dims 2/5/64, five pair geometries and 5 seeds:
    ≤1.4e-13 relative at ``a ≤ 3`` and ≤5.8e-12 at ``a ≤ 6`` — the two forms' own rounding on the
    anti-parallel case, not a difference of law.

    **Why the boost.** It is the same result read off the hyperboloid, so the PV gyro-ops and
    :func:`_dist`/:func:`_logmap`/:func:`_expmap` now all speak through one lift instead of two
    parallel ambient spellings, and :func:`_expmap` needs the lift anyway; the boost's own
    conditioning is documented at :func:`~hyperbolix.manifolds.hyperboloid._addition`. Accuracy is
    a wash to slightly better: against an 80-bit ``np.longdouble`` reference on the same grid the
    worst case is the anti-parallel pair, 8.8e-14 for this form against 1.6e-13 for the ambient one
    at ``a ≤ 3`` and 2.4e-11 against 2.9e-11 at ``a ≤ 6``; every other geometry is at 1e-15 for both.

    ``x ⊕ 0`` and ``0 ⊕ y`` stay exact up to one ulp: with ``y = 0`` the boost's second and third
    terms vanish and the first is ``(√c·Y₀)·x`` with ``√c·Y₀ = √c·√(1/c)``, which is 1 only to
    within the curvature round trip — measured 0 ulp in float64 and 1 ulp in float32 over
    ``c ∈ {0.1, 0.5, 1, 3}``, against 0 ulp for the ambient form, which reached ``x`` by adding an
    exactly-zero coefficient. With ``x = 0`` every term carrying ``x_s`` is exactly zero and the
    result is ``y`` bit for bit in both dtypes.

    **The near-identity limit is not covered here.** ``(⊖x) ⊕ y`` with ``y ≈ x`` cancels the boost's
    three ``O(e^{2a})`` terms identically — the configuration
    :func:`~hyperbolix.manifolds.hyperboloid._gyro_difference` exists for. The ambient PV spelling
    cancels in exactly the same place, so this is unchanged by the rewrite; :func:`_gyro_difference`
    is the spelling to reach for there, and it is what ``PVGyroBatchNorm`` centres with.
    """
    return _hyperboloid_addition(pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)[1:]


def _gyro_difference(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """PV gyro-difference ``(⊖x) ⊕ y``, as the spatial part of the hyperboloid gyro-difference.

    ``⊖x = (-1) ⊗ x = -x`` in PV, so the result is mathematically identical to
    ``addition(scalar_mul(-1, x), y)``. That ambient boost spelling can lose the small
    difference of two far points, so it is not evaluated here. The exact isometry
    ``x ↦ X = (√(1/c + ‖x‖²), x)`` gives

        (⊖x) ⊕_U y = ((⊖X) ⊕_H Y)[1:]

    exactly. The lifted hyperboloid operation uses its Cartesian inverse boost
    when either endpoint's scaled spatial radius is at most 1e-1 and the stable
    polar frame otherwise. The Cartesian branch preserves the base-point derivative
    at the origin; the earlier value-only origin fallback erased it. PV inherits both
    branches and their derivatives through the lift. Since 1.7 this calls the hyperboloid's spatial
    helper :func:`~hyperbolix.manifolds.hyperboloid._gyro_difference_spatial`, so the result's time
    slot (one reduction and one square root) is no longer formed and dropped.

    Args:
        x: PV point, shape (dim,) — the point subtracted
        y: PV point, shape (dim,)
        c: Curvature (positive)

    Returns:
        Gyrovector difference ``(⊖x) ⊕ y``, shape (dim,)
    """
    return _hyperboloid_gyro_difference_spatial(pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)


def _scalar_mul(t: Float[Array, ""] | float, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """PV scalar multiplication t ⊗_U x (paper Eq. 3 with K = -c).

    t ⊗ x = sinh(t · asinh(√c·||x||)) · x / (√c·||x||),     t ⊗ 0 = 0

    Near ``x = 0`` the factor is the smooth ``t·_arsinhc(z²)·_sinhc(t²·z²·_arsinhc(z²)²)`` of ``t``
    and ``z² = c‖x‖²`` (:func:`~hyperbolix.utils.math_utils._scalar_mul_ratio`), so every
    derivative in ``x``, ``t`` and ``c`` is finite and right at ``x = 0`` and at ``t = 0``. Past the
    series seam it is the closed form below on ``z = √c·safe_norm(x)`` (``x`` is unbounded), equal to
    the floored spelling this replaced to rounding (it is the same formula; XLA fuses the shared
    reduction differently, which moves about 4 % of the entries by up to 7 ulp, with the same error
    against a longdouble reference). ``c`` inside the root is set to 1 where the series is selected
    (:func:`~hyperbolix.utils.math_utils._origin_far_c`), so ``c = 0`` has a finite ``c``-gradient.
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
    """Geodesic distance d(x, y) on PV (paper Eq. 13), evaluated through the exact hyperboloid lift.

    Paper Eq. 13 is ``(1/√c)·asinh(√c·‖z‖)`` with the gyro-difference ``z = (⊖x) ⊕ y``,
    algebraically equal to the atanh form ``(2/√c)·atanh(√c·‖π(z)‖)`` by the sinh/tanh half-angle
    identity. **Neither is evaluated here.**

    **Why the gyro-difference form cancels.** ``z = -x + y + {(1/β_y - 1) + c·β_x/(1+β_x)·⟨-x, y⟩}·(-x)``
    is a sum of three terms each of size ``e^(a+b)/√c`` -- with ``a = √c·d(0, x)``, ``b = √c·d(0, y)``
    -- that has to cancel down to ``sinh(θ)/√c``, ``θ = √c·d(x, y)``. The surviving significand is
    ``e^(a + b - θ)`` times smaller than the operands, i.e. twice the Gromov product, so all
    precision is gone once ``a + b - θ`` passes ``ln(1/eps)``: 15.9 in float32, 36.0 in float64.
    This is the failure of the literal Minkowski inner product ``⟨x, y⟩_L`` on the hyperboloid, for a
    concrete reason: PV coordinates *are* the hyperboloid spatial part. Measured at ``c = 0.5``, dim 16, on
    two points a true 0.1 apart along a coordinate axis (which survives the float32 cast exactly, so only the
    arithmetic is measured), Eq. 13 in float32 returns **0.0599 at a = 8**, **4.30 at a = 10** and **8.74 at a = 12**.

    **Why the lift is exact.** ``pv_to_hyperboloid`` is an isometry that appends the on-sheet time
    slot ``√(1/c + ‖x‖²)`` -- a sum of positives, no cancellation of its own -- and leaves the
    coordinates alone, so ``d_PV(x, y) = d_H(X, Y)`` holds *exactly*, not to some tolerance. The
    hyperboloid distance forms ``sinh²(θ/2)`` as a sum of two non-negative terms, a radial gap read off the
    spatial norms and the Beltrami-Klein chord (:func:`~hyperbolix.manifolds.hyperboloid._half_angle`). Same
    construction, same points: float32 relative error 8e-7 at ``a = 8``, 1e-6 at ``a = 10`` and 7e-7 at
    ``a = 12``. On a generic ray the chord is a rounding residue whose contribution grows as ``(eps·e^a)²``
    relative to ``sinh²(θ/2)``, so a short radial step at a large radius is the hardest case: the same 0.1 step
    has a median error of 6e-5 at ``a = 10`` and 4e-3 at ``a = 12``, and two points a unit apart have 4e-7 at
    ``a = 10`` (:func:`~hyperbolix.manifolds.hyperboloid._half_angle`, Accuracy).

    ``d(x, x)`` is exactly 0 with an exactly zero gradient. Identical inputs make the radial gap and the chord
    exactly zero (on a GPU through a test for bitwise-equal spatial parts, see ``_half_angle``), so ``sinh²(θ/2)``
    is exactly 0, and the root is taken through a double ``where`` that returns 0 with a zero derivative there.
    """
    return _hyperboloid_dist(pv_to_hyperboloid(x, c), pv_to_hyperboloid(y, c), c)


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance from the PV origin (paper Thm 4.3 simplified).

    d(0, x) = (1/√c) · asinh(√c · ||x||)

    Uses ``safe_norm`` because ``jnp.linalg.norm``'s VJP at
    ``x = 0`` is ``0/0 = NaN``, and the origin is exactly where this function is most often
    differentiated (it is the PV analogue of the wrapped-normal NaN-at-the-mean bug). Not a
    norm floored at ``MIN_NORM``: the norm is not a divisor here, so ``d(0, 0)`` is exactly 0 and a
    small radius is reported exactly rather than floored at ``1e-15``.
    """
    sqrt_c = jnp.sqrt(c)
    x_norm = safe_norm(x)
    return asinh(sqrt_c * x_norm) / sqrt_c


# ---------------------------------------------------------------------------
# Exp / log maps
# ---------------------------------------------------------------------------


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map from the origin (paper Thm 4.3 simplified).

    exp_0(v) = sinh(√c·||v||) · v / (√c·||v||)

    Evaluated as ``_sinhc(c‖v‖²)·v`` (:func:`~hyperbolix.utils.math_utils._sinhc`), a smooth function
    of the polynomial ``c‖v‖²``, so every derivative in ``v`` and ``c`` is finite and right at
    ``v = 0``; the floored ``√c·max(‖v‖, MIN_NORM)`` spelling gave NaN second ``c``-derivatives
    there in float32. The closed form takes its root from ``safe_norm``: ``v`` is unbounded, and
    ``‖v‖²`` overflows float32 past coordinate 1.8e19 while the max-scaled norm does not. Past the
    series seam (``c‖v‖² ≥ 1/16``) the value is the floored spelling's closed form, equal to it to
    rounding. ``c`` inside the root is set to 1 where the series is selected (``_origin_far_c``).
    """
    v_sq, v_norm = _safe_sq_norm_and_norm(v)
    z_sq = c * v_sq[..., None]
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * v_norm[..., None]
    return _sinhc(z_sq, z) * v


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map to the origin (paper Thm 4.3 simplified).

    log_0(y) = asinh(√c·||y||) · y / (√c·||y||)

    Evaluated as ``_arsinhc(c‖y‖²)·y``, smooth at ``y = 0`` in every derivative, with the closed
    form's root from ``safe_norm``, as in :func:`_expmap_0`. A PV point at scaled radius ``a`` has
    ``√c‖y‖ = sinh(a)``, so ``c‖y‖²`` overflows float32 at ``a ≈ 44.4`` while the root stays finite
    up to the documented ``a ≈ 45`` ceiling.
    """
    y_sq, y_norm = _safe_sq_norm_and_norm(y)
    z_sq = c * y_sq[..., None]
    z = jnp.sqrt(_origin_far_c(z_sq, c)) * y_norm[..., None]
    return _arsinhc(z_sq, z) * y


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map at x (paper Eq. 10 with K = -c), as the spatial part of the hyperboloid map.

    Paper Eq. 10, simplified with ``(1+β_x)/β_x·‖dπ_x(v)‖ = √g_x(v, v)``, reads
    ``exp_x(v) = x ⊕ ((1+β_x)/β_x · sinhc(√c·‖v‖_x) · dπ_x(v))`` with ``sinhc(t) = sinh(t)/t``.
    **That form is not evaluated here.** Its geodesic *length* was already cancellation-free (it
    comes from :func:`_tangent_norm`), but the *direction* is not: for a radial ``v`` the two terms
    of ``dπ_x(v) = β_x/(1+β_x)·v - c·β_x³/(1+β_x)²·⟨x, v⟩·x`` have radial coefficients
    ``β_x/(1+β_x)`` and ``β_x(1-β_x)/(1+β_x)``, which cancel down to ``β_x²/(1+β_x)`` — a factor
    ``β_x ≈ e^{-a}`` of the operands, so the relative error of the direction grows like ``eps·e^a``.
    The landing ``x ⊕ ·`` then adds its own ``eps·e^{2a}`` (the boost's three-term conditioning,
    see :func:`_addition`). Measured at ``c = 0.5``, dim 16, on a radial step of true length 0.1:
    the ambient spelling's ``dπ`` is 5.9e-5 relative off at ``a = 8`` and 5.9e-4 at ``a = 10`` in
    float32, and
    the step it landed measured 0.100011573 at ``a = 8``, 0.099952025 on the CPU and 0.099870228 on
    an A100 at ``a = 10``, and 0.098831346 at ``a = 12`` — the ``a = 10`` figure is 1.3x the
    ``rel=1e-3`` bound of
    ``test_pv_expmap_step_length_matches_the_tangent_norm_at_large_radius[10.0]``, which is how the
    cancellation surfaced. The output stayed finite and plausible — a step length, positive, of the
    right order — so the assert is on accuracy against float64, not on finiteness.

    **The lift.** ``pv_to_hyperboloid`` sends ``x ↦ X = (√(1/c + ‖x‖²), x)``, exactly and without
    cancellation of its own, and a PV tangent vector ``v`` at ``x`` lifts to the unique hyperboloid
    tangent ``V = (⟨x, v⟩/X₀, v)``. The lift is an isometry and its differential is exact on spatial
    parts, so

        exp^PV_x(v) = exp^H_X(V)[1:]

    holds *exactly*. The hyperboloid map is a function of the spatial parts alone (it reads the
    tangent's radial component off ``v`` and ``X₀``, never ``V₀``), so this calls its spatial helper
    :func:`~hyperbolix.manifolds.hyperboloid._expmap_spatial` on ``(v, X)`` directly: no tangent time
    slot on the way in, no rebuilt time slot on the way out. Until 1.6 the wrapper formed
    ``V₀ = ⟨x, v⟩/X₀`` and dropped the rebuilt slot; the spatial part is the same computation.
    The helper lands ``cosh(θ)·x + sinhc(θ)·v`` with ``θ² = c·‖v_⊥‖² + (⟨v, x̂⟩/X₀)²`` fed to the
    smooth series-backed ``cosh(√·)`` and ``sinhc``, so the step has correct first and second
    derivatives at ``v = 0`` and at tiny steps (1.6: wrong or NaN Hessians there), and a two-term
    combination with no ``O(e^{a})`` cancellation in the direction.

    **Measured.** Float32 landing error ``|d(x, exp_x(v)) - ‖v‖_x| / ‖v‖_x`` against a float64
    yardstick, ``c = 0.5``, dim 16, radial tangent of Riemannian length 0.1, worst over 4 random
    base directions per radius, CPU / A100::

        a       ambient            this form          float32 storage floor of the pair
        8       3.4e-4 / 2.3e-4    3.2e-7 / 3.2e-7    2.5e-7
        10      1.2e-3 / 4.9e-4    2.7e-5 / 3.1e-5    2.8e-5
        12      1.5e-2 / 6.1e-3    1.7e-3 / 1.4e-3    6.0e-4

    The floor is the geodesic error of the float32-*stored* exact landing point, which no arithmetic
    can remove; this form sits within 2.9x of it at every radius, where the ambient one was 25x to
    1400x above it. On a *generic* tangent direction the two are indistinguishable (both at the
    floor): the ``dπ_x`` cancellation is radial-only, and a generic step's storage floor is ``e^a``
    times larger relative to the step, so it swamps the arithmetic.

    In float64 the new and old spellings agree to ≤3.2e-14 relative at ``a ≤ 3`` over
    ``c ∈ {0.1, 0.5, 1, 3}``, dims 2/5/64, five tangent geometries and step lengths 1e-3…1, which
    pins this to a re-spelling; at ``a ≤ 6`` an 80-bit reference puts this form at 6.0e-15 and the
    ambient one at 3.9e-14. Its float32
    gradients track float64 to ≤1.3e-6 relative with no non-finite entry, against ≤6.4e-6 for the
    ambient form.

    The float64 round trip ``exp_x(log_x(y)) = y`` is *not* what this improves: 1.6e-13 at ``a ≤ 3``
    and 7.5e-10 at ``a ≤ 6``, against 2.5e-13 and 6.5e-10 for the ambient form. That composition is
    limited by neither map's spelling but by the conditioning of ``exp_x`` for a *long* step, and
    the same 80-bit check leaves 2.2e-13 when the exponential map is taken out of it — see
    ``tests/test_pv_manifold.py::test_pv_logmap_carries_the_distance_and_inverts_expmap_in_float64``.

    The measurements above were taken on the 1.6 wrapper; the step length and landing are
    unchanged by the 1.7 helper up to rounding.

    ``exp_x(0) = x`` stays bit-exact: at ``θ² = 0`` the series gives ``cosh = 1`` exactly and the
    ``sinhc`` term multiplies an exactly-zero ``v``, so the result is ``1.0·x``.
    """
    return _hyperboloid_expmap_spatial(v, pv_to_hyperboloid(x, c), c)


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map at x (paper Eq. 11 with K = -c), as the spatial part of the hyperboloid log.

    Paper Eq. 11, simplified with the half-angle identity
    ``2·atanh(√c·‖π(z)‖) = asinh(√c·‖z‖)``, reads
    ``log_x(y) = asinhc(√c·‖z‖)·(z + (β_x·c/(1+β_x))·⟨x, z⟩·x)`` with ``z = (⊖x) ⊕ y`` and
    ``asinhc(t) = asinh(t)/t``. **That form is not evaluated here**: it is built on the same
    ``z`` as :func:`_dist`, so it inherits the same three-way ``O(e^(a+b))`` cancellation described
    there in full, once in ``‖z‖`` and once in the direction vector.

    **The lift.** ``pv_to_hyperboloid`` lifts ``x ↦ X = (√(1/c + ‖x‖²), x)`` and its differential is
    the identity on spatial parts (``dX = (⟨x, dx⟩/X₀, dx)``), so the hyperboloid tangent vector at
    ``X`` carries the PV tangent vector as its spatial part and

        log^PV_x(y) = log^H_X(Y)[1:]

    holds *exactly*. :func:`~hyperbolix.manifolds.hyperboloid._logmap` takes its displacement form
    for a close pair (``sinh(θ/2) ≤ 0.5``) or a pair with either scaled spatial radius ``√c·‖x‖`` at
    most 0.1, and its polar-frame form elsewhere. Both are analytic where they are selected, so plain
    autodiff gives the right derivatives at the origin, the base point's included.

    Historical measurements of the lift: at ``c = 0.5``, dim 16, on two points a
    true 0.1 apart along a coordinate axis, float32
    ``‖log_x(y)‖_x``: the old spelling returned **0.0599 at a = 8**, **4.383 at a = 10** and
    **10.56 at a = 12**; this one is within **≤1.0e-6 relative** at all three, against a float32
    storage floor of 9.2e-7. In float64 the two agree to ≤8.1e-14 in
    PV tangent norm at ``a ≤ 3``, dims 2/5/64, ``c ∈ {0.1, 0.5, 1, 3}``, and against an 80-bit
    reference at ``a ≤ 6`` the new form is within 4.4e-14 *relative* and the old within 2.7e-11.

    ``‖log_x(y)‖_x = d(x, y)`` holds to rounding: the distance reads the hyperboloid's
    :func:`~hyperbolix.manifolds.hyperboloid._half_angle`, and so does the displacement form, while
    the polar-frame form takes its length from the frame's ``sinh(θ/2)``, equal to it to rounding.
    Measured in float64 over ``c ∈ {0.1, 0.5, 1, 3}``, dims 2/5/64 and scaled radii up to 6: at
    most 2.0e-15 relative on random pairs, and up to 2.6e-9 on pairs 1e-3 apart (dim 2).

    **Historical collinear-gradient repair.** When ``x`` and ``y`` lie on *exactly* the same ray through the
    origin, the angular unit vector ``n̂ = normalize(ŷ_s - ⟨x̂_s, ŷ_s⟩·x̂_s)`` that
    :func:`~hyperbolix.manifolds.hyperboloid._logmap_direction` used to build normalized a vector
    that is zero up to rounding, so its derivative was arbitrary; multiplied by a ``sin φ`` that is
    itself only ``O(rounding)`` rather than exactly 0, it left an ``O(1)`` error in the *gradient*
    while the forward value stayed correct. Measured on ``∇ ‖log_x(y)‖²`` against an 80-bit finite
    difference, that spelling was 0.12 relative in float64 and 11 in float32 on a same-ray pair,
    against 2.5e-11 / 4.2e-6 for the pre-lift PV form.
    The helper now returns the unnormalized ``perp_y`` instead, which is smooth on the whole
    collinear set. Re-measured with both arms against the *same* 80-bit reference on the same grid
    (``c ∈ {0.5, 1}``, dims 5/64, ``a ≤ 3``, same-ray and anti-ray): the lift is **3.3e-10** in
    float64 and **2.2e-5** in float32, the pre-lift ambient form 3.3e-10 and 4.1e-5 — identical in
    float64, where both sit on the reference's own floor, and 1.9x better in float32.
    """
    return _hyperboloid_logmap(pv_to_hyperboloid(y, c), pv_to_hyperboloid(x, c), c)[1:]


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Euclidean retraction ``x + v``, a first-order approximation of :func:`_expmap`.

    PV is unconstrained, so the sum needs no projection. Kept separate from expmap to match the
    other manifolds' APIs; use ``expmap`` for the exact Riemannian map.
    """
    del c  # PV is unconstrained -- no projection needed.
    return x + v


# ---------------------------------------------------------------------------
# Parallel transport
# ---------------------------------------------------------------------------


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Parallel transport from the origin to y (paper Thm 4.3, K = -c).

    PT_{0→y}(v) = v + c·β_y/(1+β_y) · ⟨y, v⟩ · y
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
    """Parallel transport from T_x PV to T_y PV, as the spatial part of the hyperboloid transport.

    Paper Eq. 12 with ``K = -c`` reads
    ``PT_{x→y}(v) = (1+β_x)/β_x · ṽ + c·(1+β_x)·β_y/((1+β_y)·β_x) · ⟨y, ṽ⟩ · y``
    with ``ṽ = gyr_M[ȳ, -x̄](dπ_x(v))`` the Möbius gyration in the Poincaré ball acting on
    ``dπ_x(v)``, ``x̄ = β_x/(1+β_x)·x`` and ``ȳ = β_y/(1+β_y)·y``. **That form is not evaluated
    here.** It routes the tangent vector through :func:`_dpi_x`, whose two terms cancel to a factor
    ``β_x ≈ e^{-a}`` of the operands on a radial ``v`` (see :func:`_expmap` for the same
    cancellation on the exponential map's direction), and the ``(1+β_x)/β_x ≈ e^{a}`` prefactor then
    multiplies the surviving error back up; the Möbius gyration in between is evaluated in the
    Poincaré chart, whose own conformal factor grows like ``e^{a}``.

    **The lift.** ``pv_to_hyperboloid`` sends ``x ↦ X = (√(1/c + ‖x‖²), x)``, exactly, and a PV
    tangent vector ``v`` at ``x`` lifts to the unique hyperboloid tangent ``V = (⟨x, v⟩/X₀, v)``
    (the same lift :func:`_expmap` takes, see there). The lift is an isometry and its differential is
    the identity on spatial parts, so parallel transport commutes with it and

        PT^PV_{x→y}(v) = PT^H_{X→Y}(V)[1:]

    holds *exactly*. The hyperboloid transport is a function of the spatial parts alone, so this
    calls its spatial helper :func:`~hyperbolix.manifolds.hyperboloid._ptransp_spatial` on
    ``(v, X, Y)`` directly (until 1.6 the wrapper formed ``V₀`` and dropped the rebuilt time slot).
    The helper takes the Cartesian closed form when ``x`` is within scaled radius 1e-1 of the origin,
    a hybrid form when only ``y`` is, and otherwise the polar frame of the pair, with the coordinate
    along ``x``'s ray measured and set from the closed form when a target nearer the origin would
    make it cancel; every region has correct first and second derivatives (see the hyperboloid
    helper for the formulas and measurements). Transport to the origin from scaled radius 10 is an
    isometry to 1.7e-7 in float32 (1.6: 9.8e-4).

    :func:`_ptransp_0` is untouched: ``PT_{0→y}(v) = v + c·β_y/(1+β_y)·⟨y, v⟩·y`` never forms
    ``dπ_x`` and is a sum of two same-sign terms, so it has no cancellation to remove.

    **Historical measurement.** These results cover the preceding lift and
    polar-frame repair, before the current Cartesian origin branch. Float32
    isometry defect ``|‖PT v‖_y/‖v‖_x - 1|`` on random-direction operands,
    ``c = 0.5``, dim 16, transport step 0.05 and 1 nat, worst over 4 seeds and both ``v``
    geometries; the transported *direction* is the angle to a float64 leg fed the same float32
    numbers, taken in the PV metric at ``y``::

        a     ambient isometry    this      ambient direction    this
        8     3.4e-1              9.4e-6    1.2e-1 rad           4.0e-5 rad
        10    2.3e+1              4.2e-5    3.10 rad             3.3e-4 rad
        12    7.8e+2              4.8e-4    3.11 rad             2.4e-3 rad
        14    7.0e+3              1.5e-3    2.49 rad             1.5e-2 rad

    An angle of π is a transported momentum pointing backwards: the ambient spelling returned one
    at ``a ∈ {10, 12}``, finite and of a plausible magnitude. The defect is radial-only, as the
    ``dπ_x`` cancellation is — on a generic ``v`` the two spellings differ by at most 2x. What is
    left at ``a = 14`` is not the lift: transporting the same lifted operands with
    :func:`~hyperbolix.manifolds.hyperboloid._ptransp` directly measures 1.803e-3 against this
    map's 1.804e-3, so the residue is the hyperboloid primitive's own float32 behaviour near the
    representation floor.

    In float64 the new and old spellings agree to 1.2e-14 relative at ``a ≤ 3`` over
    ``c ∈ {0.1, 0.5, 1, 3}``, dims 2/5/64, four pair and three tangent geometries, and
    ``ptransp(v, 0, y)`` matches :func:`_ptransp_0` to 2.0e-16.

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

    The PV spelling of the hyperboloid helper of the same name, with ``1/β_x = √c·x₀``:
    ``v - c·⟨x, v⟩/((1/β_x)·(1/β_x + 1))·x``. Transport is an isometry and the metric at the origin
    is Euclidean, so Euclidean products of these vectors are the tangent inner products at ``x``.
    :func:`_tangent_norm` and :func:`_tangent_inner` take them for a base point within scaled radius
    ``√c·‖x‖ <= 1e-1``, because the radial/perpendicular split divides by ``‖x‖`` and its gradient
    with respect to a near-origin base point loses about ``eps/(√c·‖x‖)`` of its natural scale
    (see ``Hyperboloid``'s helper). The arm is fed the zero vector where ``near_origin`` is false, so
    its coefficients stay finite however far ``x`` is.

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
    """Riemannian inner product ⟨u, v⟩_x (paper Eq. 1 with K = -c), free of cancellation.

    The literal ``g_x(u, v) = ⟨u, v⟩ - c·β_x²·⟨x, u⟩·⟨x, v⟩`` subtracts two ``O(‖u‖·‖v‖)`` terms
    that are individually as large as ``‖x‖²·β_x²`` times the answer's radial part, so at scaled
    geodesic radius ``a`` it loses ``cosh²(a)·eps`` of relative accuracy — exactly the failure
    ``Hyperboloid._tangent_inner`` documents, and for the same reason: PV coordinates *are* the
    hyperboloid spatial part, with ``β_x² = 1/(1 + c‖x‖²) = 1/(c·x₀²)``.

    Splitting ``u`` and ``v`` along and across ``x`` makes the metric diagonal, hence a sum of
    products of same-signed factors. With ``x̂ = x/‖x‖``, ``radial(u) = ⟨u, x̂⟩`` and
    ``perp(u) = u - radial(u)·x̂``, ``⟨x, u⟩ = ‖x‖·radial(u)`` gives::

        g_x(u, v) = ⟨perp(u), perp(v)⟩ + radial(u)·radial(v)·(1 - c·β_x²·‖x‖²)
                  = ⟨perp(u), perp(v)⟩ + (β_x·radial(u))·(β_x·radial(v))

    using ``1 - c‖x‖²/(1 + c‖x‖²) = β_x²``. Nothing is subtracted, and ``β_x`` is applied as a
    *division by* ``1/β_x = √(1 + c‖x‖²)`` (:func:`_beta_inv`) rather than as a squared factor, so
    no ``‖x‖²`` is ever materialized — it overflows float32 at ``‖x‖ = 1.8e19``, geodesic radius
    ~45, while the quantity itself stays representable. ``1/β_x ≥ 1`` always, so it needs no floor.

    The one guard is the ``MIN_NORM`` floor under ``x̂`` inside
    :func:`~hyperbolix.utils.math_utils.radial_perp_decomposition`: at ``x = 0`` it returns the
    exact zero vector, so ``radial = 0`` and ``perp = u`` — the right limit, where the metric is
    the Euclidean one.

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
    """Riemannian norm ``‖v‖_x = √g_x(v, v)``, computed as a hypotenuse of two non-negative legs.

    The radial/perp split of :func:`_tangent_inner` applied to ``v`` twice makes the metric norm
    ``√(‖perp(v)‖² + (β_x·radial(v))²)``, which :func:`~hyperbolix.utils.math_utils.safe_hypot_norm`
    evaluates in one reduction without materializing either square. That replaces the old
    ``safe_sqrt(floor_at(g_x(v, v), 0))``: the form it took the root of was the literal difference,
    whose relative error grows like ``cosh²(a)·eps`` — measured on an *exactly unit* radial tangent
    vector at ``c = 1``, float32, it returned a norm off by 0.59 at scaled radius ``a = 8``, 3.9 at
    9 and 30 at 10, against ≤1.4e-5 for this form.

    Both of the old guards go with it. ``floor_at(., 0.0)`` clipped a form that had rounded
    *negative*; a sum of two squares cannot. ``safe_sqrt``'s job — a finite (zero) derivative at
    ``v = 0``, where ``sqrt'`` is infinite and reverse-mode AD forms ``0 * inf = NaN`` — is what
    ``safe_hypot_norm``'s own double-``where`` already provides, with an exact ``0`` forward value.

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
    """Tangent-space projection. T_x PV = R^n, so the projection is identity."""
    del x, c
    return v


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Convert Euclidean gradient to Riemannian gradient under the PV metric.

    From g_x(u, v) = ⟨u, A(x) v⟩ with A(x) = I - c·β_x²·x xᵀ, the Riemannian
    gradient satisfies A(x) rgrad = grad. Sherman-Morrison gives
    A(x)⁻¹ = I + c·x xᵀ (the 1 - c·β_x²·||x||² factor cancels with β_x²), so

        rgrad = grad + c · ⟨x, grad⟩ · x.
    """
    xg = jnp.dot(x, grad, precision=MATMUL_PRECISION)
    return grad + c * xg * x


# ---------------------------------------------------------------------------
# Projection & validation
# ---------------------------------------------------------------------------


def _proj(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Projection onto PV: the identity.

    PV is all of R^n, so every finite point is already on the manifold. Non-finite entries pass
    through unchanged, so a diverged point stays loud.
    """
    del c
    return x


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Every finite point in R^n lies on the PV manifold.

    ``atol`` is accepted for signature uniformity across manifolds; PV is unconstrained, so
    the check is exact finiteness and there is no tolerance to slacken.
    """
    del c, atol
    return jnp.all(jnp.isfinite(x))


def _is_in_tangent_space(
    v: Float[Array, "dim"],
    x: Float[Array, "dim"],
    c: ScalarCurvature,
    atol: float | None = None,
) -> Array:
    """Every finite vector in R^n is a tangent vector at any PV point (``atol`` unused, as above)."""
    del x, c, atol
    return jnp.all(jnp.isfinite(v))


def _embed_spatial_0(v_spatial: Float[Array, "... n"]) -> Float[Array, "... n"]:
    """Identity embedding for PV: no time coord to prepend (kept for API parity)."""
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
    """PV multinomial logistic regression (paper Thm 5.2, Eq. 19 with K = -c).

    For each class k with parameters ``(z_k, r_k)`` the signed margin to the
    PV hyperplane is

        v_k(x) = (||z_k|| / √c) · asinh(
                    cosh(√c·r_k) · √c/||z_k|| · ⟨x, z_k⟩
                    - sinh(√c·r_k) · √(1 + c·||x||²)
                 )

    The asinh argument is unclamped, matching the convention used by the
    Poincaré and Hyperboloid MLR helpers.

    Args:
        x: PV points, shape (batch, in_dim).
        z: Per-class spatial directions, shape (out_dim, in_dim).
        r: Per-class scalar offsets, shape (out_dim, 1).
        c: Curvature (positive).
        min_enorm: Multiplicative floor on ‖z‖ when normalizing z.
        score_form: Static: ``"direct"`` (default) is the code below; ``"combined"`` is the
            hyperboloid's combined form (:func:`~hyperbolix.manifolds.hyperboloid._compute_mlr_combined`)
            on the lift ``(x₀, x)``, ``x₀ = √(1 + c‖x‖²)/√c``. See :meth:`ProperVelocity.compute_mlr`.

    Returns:
        MLR scores, shape (batch, out_dim).
    """
    _check_mlr_score_form(score_form)
    sqrt_c = jnp.sqrt(c)
    sr_1P = sqrt_c * r.T  # (1, P)

    # `safe_norm` + `floor_at`: `z_norm_P1` divides below, so the floor at `min_enorm` is the
    # deliberate part; the max-scaling removes the old spelling's float32 overflow and its
    # `min_enorm` floor on genuinely small direction rows.
    z_norm_P1 = floor_at(safe_norm(z)[:, None], min_enorm)  # (P, 1)

    # sqrt(1 + c*||x||^2) via `safe_hypot_norm`: no `sum(x**2)` to overflow float32 at
    # ||x|| > 1.8e19/sqrt(c), where the old spelling returned inf and drove the score to inf, and
    # one reduction rather than a rounded `safe_norm(x)` that is squared again. Same form and same
    # measurement as `_beta_inv`; see there.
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

    # No clamp on the asinh argument — same reason as in `manifolds/hyperboloid._compute_mlr`;
    # see there. PV coordinates are unconstrained, so this argument grows like `sinh(r)` with no
    # bounded factor in front of it.
    return (z_norm_P1.T / sqrt_c) * asinh(asinh_arg_BP)


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class ProperVelocity(ManifoldBase):
    """Proper Velocity (PV) manifold with automatic dtype casting.

    PV is an unconstrained representation of hyperbolic geometry rooted in
    special relativity's proper velocity (Ungar 2009). Points live
    in R^n without any manifold constraint; Chen et al. 2026 (Tables 1-3) report
    better numerical stability for large radii than with the bounded Poincaré ball or the
    constrained hyperboloid. Here the two-point operations (``dist``, ``addition``,
    ``gyro_difference``, ``expmap``, ``logmap``, ``ptransp``) are evaluated through the exact lift to
    the hyperboloid, so in float32 they share the hyperboloid's limits at large radius.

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
        """PV gyro-difference ``(⊖x) ⊕ y``, evaluated without the ambient cancellation.

        Mathematically identical to ``addition(scalar_mul(-1, x), y)``; use this whenever the
        result is expected much closer to the origin than the operands (centering a batch,
        differences of two far points). The exact hyperboloid lift uses a Cartesian
        inverse boost when either endpoint's scaled spatial radius is at most 1e-1
        and the stable polar frame otherwise. See :func:`_gyro_difference`.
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

    # -- Exp / log maps ------------------------------------------------------

    def expmap(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map at x."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map from the origin."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def logmap(self, y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map at x through the exact hyperboloid lift.

        A close pair or a pair with either scaled spatial radius ``√c·‖x‖`` at most 0.1 takes the
        hyperboloid's displacement form, any other pair its polar-frame form. Plain autodiff gives the
        right derivatives at the origin, the base point's included.
        """
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map to the origin."""
        return _logmap_0(self._cast(y), self._cast_c(c))

    def retraction(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Euclidean retraction ``x + v``: a first-order approximation of :meth:`expmap`, which needs no projection on PV."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    # -- Parallel transport --------------------------------------------------

    def ptransp(
        self,
        v: Float[Array, "dim"],
        x: Float[Array, "dim"],
        y: Float[Array, "dim"],
        c: ScalarCurvature,
    ) -> Float[Array, "dim"]:
        """Parallel transport v from T_x PV to T_y PV through the exact lift.

        The lifted hyperboloid transport takes its Cartesian closed form when the scaled spatial
        radius ``√c·‖x‖`` is at most 0.1, a hybrid form when only ``y``'s is, and the polar frame of
        the pair otherwise.
        """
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
          ``rho = 4`` a largest logit error of about 0.15 on an A100 and 0.4 on CPU (``c = 1``,
          width 512).
        - ``"combined"``: :meth:`Hyperboloid.compute_mlr`'s combined form on the lift, with ``x₀``
          formed by ``safe_hypot_norm`` as in the direct form. Its two products are of size
          ``e^{a-|rho|}``, so the offset no longer adds to the error; what is left is of the size of
          a half-ulp change of the stored input and parameters. It evaluates batch·out_dim·dim
          differences elementwise, where the direct form is one matrix product. PV points are
          unconstrained, so the lift is on the sheet by construction, and value and derivatives (in
          ``x``, ``z``, ``r`` and ``c``) are the direct form's.

        Past a scaled offset ``|√c·r|`` of 87.8 (float32), both forms compute with the clipped ``sinh``
        of ``math_utils``, as described at :meth:`Hyperboloid.compute_mlr`.
        """
        _check_mlr_score_form(score_form)
        return _compute_mlr(self._cast(x), self._cast(z), self._cast(r), self._cast_c(c), eps, score_form)
