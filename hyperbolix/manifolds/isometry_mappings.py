"""Isometries between the five models of hyperbolic space with curvature ``-c``, ``c > 0``.

The models are the hyperboloid (``⟨x, x⟩_L = -1/c`` in ``R^(d+1)``, time coordinate first), the
Poincaré and Beltrami-Klein balls (``‖x‖² < 1/c``), the proper-velocity model (all of ``R^d``)
and the half-space (last coordinate ``x_n > 0``, origin ``e_n/√c``). Every ordered pair has a
map ``<source>_to_<target>(x, c)``; all are exact and mutually consistent. They take single
points; batch with ``jax.vmap``.

No map projects its result. A Klein point has ``√c·‖k‖ = tanh(a)`` at scaled radius
``a = √c·d(0, ·)`` where a Poincaré point has ``tanh(a/2)``, so the Klein chart holds half the
Poincaré radius. Past ``a ≈ 6.3`` (float32) or 13.9 (float64) a mapped point lands beyond the
``Klein.proj`` margin; Klein operations read it at its own radius up to ``a ≈ 6.67`` (14.21 in
float64, ``c = 1``) and as 6.67 beyond, and from ``a ≈ 10`` in float32 (``c = 1``) ``‖k‖`` rounds to
``1/√c``.
Call the target model's ``proj`` after mapping far points in.

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import Hyperboloid, isometry_mappings
    >>> x_hyp = Hyperboloid().proj(jnp.array([0.0, 0.1, 0.2]), 1.0)  # lift onto the sheet
    >>> y_poinc = isometry_mappings.hyperboloid_to_poincare(x_hyp, c=1.0)
    >>> x_batch = jax.vmap(Hyperboloid().proj, in_axes=(0, None))(jnp.array([[0.0, 0.1, 0.2], [0.0, 0.15, 0.25]]), 1.0)
    >>> convert_batch = jax.vmap(isometry_mappings.hyperboloid_to_poincare, in_axes=(0, None))
    >>> y_batch = convert_batch(x_batch, 1.0)

References:
    Wikipedia: Hyperboloid model
    https://en.wikipedia.org/wiki/Hyperboloid_model#Relation_to_other_models
    Chen et al. "Proper Velocity Neural Networks." ICLR 2026 (PV ↔ Poincaré, Eq. 4).
    Ferreira. "Harmonic Analysis on the Proper Velocity Gyrogroup." Banach J.
    Math. Anal. 11(1), 21-49, 2017 (PV ↔ Hyperboloid projection Π, Sec. 2).
    Ungar. "Analytic Hyperbolic Geometry: Mathematical Foundations and
    Applications." World Scientific, 2005 (PV gyrogroup, Def. 3.40; the
    Einstein ↔ Möbius gyrovector-space isomorphism behind Klein ↔ Poincaré).
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import MIN_NORM, floor_at, safe_hypot_norm
from ..utils.precision import MATMUL_PRECISION
from ._gyrovector_core import _boundary_divisor_floor
from .protocol import ScalarCurvature


def hyperboloid_to_poincare(
    x: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a hyperboloid point to the Poincaré ball by stereographic projection from ``[-1/√c, 0, ..., 0]``.

    Formula:
        y_i = x_i / (√c·x₀ + 1)

    Args:
        x: Point on hyperboloid, shape (dim+1,). Should satisfy ⟨x,x⟩_L = -1/c.
        c: Curvature (positive)

    Returns:
        Point in Poincaré ball, shape (dim,). Satisfies ||y||² < 1/c.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Convert hyperboloid origin to Poincaré origin
        >>> x_origin = jnp.array([1.0, 0.0, 0.0])  # c=1.0 origin
        >>> y = isometry_mappings.hyperboloid_to_poincare(x_origin, c=1.0)
        >>> bool(jnp.allclose(y, jnp.zeros(2)))
        True
    """
    c = jnp.asarray(c, dtype=x.dtype)
    sqrt_c = jnp.sqrt(c)
    t = x[0]
    x_spatial = x[1:]

    # √c·t ≥ 1 on the sheet, so the denominator is ≥ 2; the floor only guards an off-sheet input.
    denominator = floor_at(sqrt_c * t + 1.0, MIN_NORM)
    return x_spatial / denominator


def poincare_to_hyperboloid(
    y: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim_plus_1"]:
    """Convert a Poincaré ball point to the hyperboloid by inverse stereographic projection.

    Formula:
        x₀  = (1 + c·||y||²) / ((1 - c·||y||²)·√c)
        x_i = 2·y_i / (1 - c·||y||²)

    ``1 - c·||y||²`` is floored at ``_boundary_divisor_floor``, half its smallest value on a
    ``Poincare.proj``-projected point, so an unprojected point outside the ball stays finite.

    Args:
        y: Point in Poincaré ball, shape (dim,). Should satisfy ||y||² < 1/c.
        c: Curvature (positive)

    Returns:
        Point on hyperboloid, shape (dim+1,). Satisfies ⟨x,x⟩_L = -1/c.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Convert Poincaré origin to hyperboloid origin
        >>> y_origin = jnp.array([0.0, 0.0])
        >>> x = isometry_mappings.poincare_to_hyperboloid(y_origin, c=1.0)
        >>> bool(jnp.allclose(x, jnp.array([1.0, 0.0, 0.0])))
        True
    """
    c = jnp.asarray(c, dtype=y.dtype)
    y_sqnorm = jnp.dot(y, y, precision=MATMUL_PRECISION)
    sqrt_c = jnp.sqrt(c)

    # Floor at half the analytic minimum over projected points (as `_conformal_factor` does), below
    # the few-eps rounding band of a capped point. Do not raise it to the minimum itself: it would
    # bind on many capped points and zero the Jacobian's dominant 4c·y/(1 - c‖y‖²)² terms.
    one_minus = floor_at(1.0 - c * y_sqnorm, _boundary_divisor_floor(y, c))

    t = (1.0 + c * y_sqnorm) / (one_minus * sqrt_c)
    x_spatial = 2.0 * y / one_minus

    return jnp.concatenate([t[None], x_spatial])


def pv_to_poincare(
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a proper-velocity point to the Poincaré ball (Chen et al. 2026, Eq. 4, with ``K = -c``).

    Formula:
        y = β_x/(1 + β_x)·x = x / (1 + √(1 + c·||x||²))

    The second form has a denominator ≥ 2, so every finite PV point lands inside the ball.

    Args:
        x: Point in PV space (unconstrained R^n), shape (dim,).
        c: Curvature (positive).

    Returns:
        Point in the Poincaré ball, shape (dim,). Satisfies ||y||² < 1/c.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # PV origin (0) maps to Poincaré origin (0)
        >>> y = isometry_mappings.pv_to_poincare(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(y, jnp.zeros(2)))
        True

    References:
        Chen et al. "Proper Velocity Neural Networks." ICLR 2026, Eq. 4.
    """
    # √(1 + c·||x||²) without forming ||x||², as `proper_velocity._beta_inv`: a float32 overflow
    # past ||x|| = 1.8e19/√c would map a far PV point to the origin instead of near the boundary.
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=x.dtype))
    beta_inv = safe_hypot_norm(sqrt_c * x, jnp.asarray(1.0, dtype=x.dtype))  # 1/β_x
    return x / (1.0 + beta_inv)


def poincare_to_pv(
    y: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Poincaré ball point to proper-velocity space, the inverse of ``pv_to_poincare``.

    Formula:
        x = λ(y)·y = 2·y / (1 - c·||y||²)

    with ``λ`` the Poincaré conformal factor. The image grows without bound towards the boundary.
    The denominator is floored as in ``poincare_to_hyperboloid``.

    Args:
        y: Point in the Poincaré ball, shape (dim,). Should satisfy ||y||² < 1/c.
        c: Curvature (positive).

    Returns:
        Point in PV space (unconstrained R^n), shape (dim,).

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Poincaré origin (0) maps to PV origin (0)
        >>> x = isometry_mappings.poincare_to_pv(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(x, jnp.zeros(2)))
        True

    References:
        Chen et al. "Proper Velocity Neural Networks." ICLR 2026, Eq. 4.
    """
    # The floor of `poincare_to_hyperboloid`; see there.
    c = jnp.asarray(c, dtype=y.dtype)
    denominator = floor_at(1.0 - c * jnp.dot(y, y, precision=MATMUL_PRECISION), _boundary_divisor_floor(y, c))
    return 2.0 * y / denominator


def pv_to_hyperboloid(
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim_plus_1"]:
    """Convert a proper-velocity point to the hyperboloid by rebuilding the time coordinate.

    Formula:
        z = [√(1/c + ||x||²), x_1, ..., x_n]

    PV coordinates are the spatial part of the hyperboloid point. The map equals
    ``poincare_to_hyperboloid(pv_to_poincare(x, c), c)`` but avoids that route's
    ``1/(1 - c·||y||²)`` blow-up near the boundary; use it for this conversion.

    Args:
        x: Point in PV space (unconstrained R^n), shape (dim,).
        c: Curvature (positive).

    Returns:
        Point on the hyperboloid, shape (dim+1,). Satisfies ⟨z,z⟩_L = -1/c, z₀ > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # PV origin maps to the hyperboloid origin [1/√c, 0, ...]
        >>> z = isometry_mappings.pv_to_hyperboloid(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(z, jnp.array([1.0, 0.0, 0.0])))
        True

    References:
        Ferreira. "Harmonic Analysis on the Proper Velocity Gyrogroup." Banach
        J. Math. Anal. 11(1), 21-49, 2017, Sec. 2.
    """
    # √(1/c + ||x||²) without forming ||x||², which overflows float32 past ||x|| = 1.8e19 while the
    # time coordinate is representable. Not `safe_hypot(safe_norm(x), .)`, which rounds the norm and
    # squares it again: the constraint check cancels against `sum(x**2)`.
    time = safe_hypot_norm(x, jnp.asarray(1.0, dtype=x.dtype) / jnp.sqrt(jnp.asarray(c, dtype=x.dtype)))
    return jnp.concatenate([time[None], x])


def hyperboloid_to_pv(
    x: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a hyperboloid point to proper-velocity space by dropping the time coordinate.

    Formula:
        x = [z_1, ..., z_n]

    Args:
        x: Point on the hyperboloid, shape (dim+1,). Should satisfy ⟨x,x⟩_L = -1/c.
        c: Curvature (positive). Unused.

    Returns:
        Point in PV space (unconstrained R^n), shape (dim,).

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Hyperboloid origin [1/√c, 0, ...] maps to the PV origin (0)
        >>> x = isometry_mappings.hyperboloid_to_pv(jnp.array([1.0, 0.0, 0.0]), c=1.0)
        >>> bool(jnp.allclose(x, jnp.zeros(2)))
        True

    References:
        Ferreira. "Harmonic Analysis on the Proper Velocity Gyrogroup." Banach
        J. Math. Anal. 11(1), 21-49, 2017, Sec. 2.
    """
    del c  # curvature-independent: PV coords are the hyperboloid spatial part
    return x[1:]


def _klein_gap(k: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Klein gap ``g_k = 1 - c·||k||² = 1/gamma_k²``, floored at ``_boundary_divisor_floor(k, c)``.

    The floor is half the analytic minimum on a ``Klein.proj``-projected point, as in
    ``poincare_to_hyperboloid`` and ``klein._gap``. Do not raise it to the minimum itself: it would
    bind on many capped points and zero the dominant term of every Klein map's Jacobian. On a Klein
    point ``g_k = sech²(a)``, so at c = 1 the ``proj`` margin sits at ``a ≈ 6.3`` (float32) / 13.9
    (float64) and the floor at ``a ≈ 6.7`` / 14.2. The cancellation in ``1 - c·||k||²`` costs a
    relative error of ``eps·cosh²(a)``, the Klein chart's own floor.
    """
    k_sqnorm = jnp.dot(k, k, precision=MATMUL_PRECISION)
    return floor_at(1.0 - c * k_sqnorm, _boundary_divisor_floor(k, c))


def klein_to_poincare(
    k: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Beltrami-Klein point to the Poincaré ball, the Einstein half ``p = (1/2) ⊗_E k``.

    Formula:
        p = gamma_k/(1 + gamma_k)·k = k / (1 + √(1 - c·||k||²)),   gamma_k = 1/√(1 - c·||k||²)

    The denominator is in [1, 2]; the gap is floored as in ``_klein_gap``.

    Args:
        k: Point in the Klein ball, shape (dim,). Should satisfy ||k||² < 1/c.
        c: Curvature (positive).

    Returns:
        Point in the Poincaré ball, shape (dim,). Satisfies ||p||² < 1/c.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Klein origin maps to Poincaré origin
        >>> p = isometry_mappings.klein_to_poincare(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(p, jnp.zeros(2)))
        True
    """
    c = jnp.asarray(c, dtype=k.dtype)
    # The gap is floored strictly positive, so the plain square root is safe and its derivative finite.
    return k / (1.0 + jnp.sqrt(_klein_gap(k, c)))


def poincare_to_klein(
    p: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Poincaré ball point to the Beltrami-Klein model.

    Inverse of ``klein_to_poincare``: the Möbius doubling ``k = 2 ⊗_M p``.

    Formula:
        k = 2·p / (1 + c·||p||²)

    The denominator is in [1, 2], so no floor is needed. The result is not projected: call
    ``Klein.proj`` on points beyond scaled radius ≈ 6.3 (float32) / 13.9 (float64), see the module
    docstring.

    Args:
        p: Point in the Poincaré ball, shape (dim,). Should satisfy ||p||² < 1/c.
        c: Curvature (positive).

    Returns:
        Point in the closed Klein ball, shape (dim,). In float32, ``||k||`` can round
        to ``1/√c`` beyond a ≈ 10; call ``Klein.proj`` before using such points.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Poincaré origin maps to Klein origin
        >>> k = isometry_mappings.poincare_to_klein(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(k, jnp.zeros(2)))
        True
    """
    c = jnp.asarray(c, dtype=p.dtype)
    return 2.0 * p / (1.0 + c * jnp.dot(p, p, precision=MATMUL_PRECISION))


def klein_to_hyperboloid(
    k: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim_plus_1"]:
    """Convert a Beltrami-Klein point to the hyperboloid, inverting the central projection onto ``x₀ = 1/√c``.

    Formula:
        x_s = k / √(1 - c·||k||²) = gamma_k·k
        x₀  = 1 / (√c·√(1 - c·||k||²)) = √(1/c + ||x_s||²)

    The spatial part is ``klein_to_pv``, and ``x₀`` is rebuilt from it by the second formula as in
    ``pv_to_hyperboloid``, so the result is on the sheet to rounding even where the gap is floored.

    Args:
        k: Point in the Klein ball, shape (dim,). Should satisfy ||k||² < 1/c.
        c: Curvature (positive).

    Returns:
        Point on the hyperboloid, shape (dim+1,). Satisfies ⟨x,x⟩_L = -1/c, x₀ > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Klein origin maps to the hyperboloid origin [1/√c, 0, ...]
        >>> x = isometry_mappings.klein_to_hyperboloid(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(x, jnp.array([1.0, 0.0, 0.0])))
        True
    """
    return pv_to_hyperboloid(klein_to_pv(k, c), c)


def hyperboloid_to_klein(
    x: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a hyperboloid point to the Beltrami-Klein model by central projection onto ``x₀ = 1/√c``.

    Formula:
        k = x_s / (√c·x₀)

    ``hyperboloid_core.hyperboloid_scale`` writes the same map as ``x_s/x₀``, the unit-ball Klein
    coordinate ``√c·k``. The result is not projected: call ``Klein.proj`` on points beyond scaled
    radius ≈ 6.3 (float32) / 13.9 (float64), see the module docstring.

    Args:
        x: Point on the hyperboloid, shape (dim+1,). Should satisfy ⟨x,x⟩_L = -1/c.
        c: Curvature (positive).

    Returns:
        Point in the closed Klein ball, shape (dim,). In float32, ``||k||`` can round
        to ``1/√c`` beyond a ≈ 10; call ``Klein.proj`` before using such points.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Hyperboloid origin maps to the Klein origin
        >>> k = isometry_mappings.hyperboloid_to_klein(jnp.array([1.0, 0.0, 0.0]), c=1.0)
        >>> bool(jnp.allclose(k, jnp.zeros(2)))
        True
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=x.dtype))
    # √c·x₀ ≥ 1 on the sheet; the floor only guards an off-sheet input.
    return x[1:] / floor_at(sqrt_c * x[0], MIN_NORM)


def klein_to_pv(
    k: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Beltrami-Klein point to proper-velocity space: the Einstein velocity times its Lorentz factor.

    Formula:
        x = gamma_k·k = k / √(1 - c·||k||²)

    The image grows without bound towards the boundary. The gap is floored as in ``_klein_gap``;
    the floor binds from scaled radius ``a ≈ 6.7`` (float32) / 14.2 (float64) at c = 1.

    Args:
        k: Point in the Klein ball, shape (dim,). Should satisfy ||k||² < 1/c.
        c: Curvature (positive).

    Returns:
        Point in PV space (unconstrained R^n), shape (dim,).

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Klein origin maps to the PV origin
        >>> x = isometry_mappings.klein_to_pv(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(x, jnp.zeros(2)))
        True
    """
    c = jnp.asarray(c, dtype=k.dtype)
    # The gap is floored strictly positive, so the plain square root is safe and its derivative finite.
    return k / jnp.sqrt(_klein_gap(k, c))


def pv_to_klein(
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a proper-velocity point to the Beltrami-Klein model, the inverse of ``klein_to_pv``.

    Formula:
        k = β_x·x = x / √(1 + c·||x||²)

    Every finite PV point lands inside the Klein ball in exact arithmetic. The result is not
    projected: call ``Klein.proj`` on points beyond scaled radius ≈ 6.3 (float32) / 13.9 (float64),
    see the module docstring.

    Args:
        x: Point in PV space (unconstrained R^n), shape (dim,).
        c: Curvature (positive).

    Returns:
        Point in the closed Klein ball, shape (dim,). In float32, ``||k||`` can round
        to ``1/√c`` beyond a ≈ 10; call ``Klein.proj`` before using such points.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # PV origin maps to the Klein origin
        >>> k = isometry_mappings.pv_to_klein(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(k, jnp.zeros(2)))
        True
    """
    # √(1 + c·||x||²) without forming ||x||², as in `pv_to_poincare`.
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=x.dtype))
    beta_inv = safe_hypot_norm(sqrt_c * x, jnp.asarray(1.0, dtype=x.dtype))  # 1/β_x
    return x / beta_inv


# ---------------------------------------------------------------------------
# Half-space ↔ Poincaré
# ---------------------------------------------------------------------------


def halfspace_to_poincare(
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Poincaré half-space point to the Poincaré ball (the Cayley transform).

    With ``x = (x_s, x_n)``, ``x_n > 0`` (last coordinate), scaled coordinates
    ``s = √c·x`` and

    Formula:
        q   = c·||x_s||² + (√c·x_n - 1)(√c·x_n + 1)       (= c·||x||² - 1)
        den = ||s_s||² + (1 + s_n)²
        p   = (2·s_s, q) / (√c·den)

    The half-space origin ``e_n/√c`` maps to the ball origin with differential ``½·I``;
    ``x_n → ∞`` maps to the north pole ``e_n/√c`` and ``x_n → 0`` to the boundary sphere.

    ``den ≥ 1`` on the half-space, so it needs no floor, and ``q`` is a product so it does not
    cancel near the sphere ``c·||x||² = 1``. The result is not projected: call ``Poincare.proj`` on
    points past the ball's ceiling (scaled radius ``a ≈ 12.6`` float32 / 27.7 float64). Past float32
    ``|s| ≈ 1.8e19`` the squares overflow and the output is NaN.

    Args:
        x: Point in the half-space, shape (dim,). Should satisfy x_n > 0.
        c: Curvature (positive).

    Returns:
        Point in the Poincaré ball, shape (dim,). Satisfies ||p||² < 1/c.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Half-space origin e_n/√c maps to the Poincaré origin
        >>> p = isometry_mappings.halfspace_to_poincare(jnp.array([0.0, 0.0, 2.0]), c=0.25)
        >>> bool(jnp.allclose(p, jnp.zeros(3)))
        True

    References:
        HTorch (github.com/ydtydr/HTorch), ``manifolds/halfspace.py`` — ``HalfSpace.to_poincare``.
    """
    c = jnp.asarray(c, dtype=x.dtype)
    sqrt_c = jnp.sqrt(c)
    s_s = sqrt_c * x[:-1]
    s_n = sqrt_c * x[-1]
    s_s_sqnorm = jnp.dot(s_s, s_s, precision=MATMUL_PRECISION)

    # q = ||s||² - 1 as a product: the difference (s_n - 1) is exact near s_n = 1, so q keeps
    # its relative precision on the sphere ||s|| = 1 that maps to the equatorial plane p_n = 0.
    q = s_s_sqnorm + (s_n - 1.0) * (s_n + 1.0)
    den = s_s_sqnorm + (1.0 + s_n) ** 2  # ≥ 1 for s_n > 0: no floor
    return jnp.concatenate([2.0 * s_s, q[None]]) / (sqrt_c * den)


def poincare_to_halfspace(
    p: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Poincaré ball point to the Poincaré half-space (inverse Cayley transform).

    Inverse of ``halfspace_to_poincare``. With scaled coordinates ``s = √c·p``,

    Formula:
        g   = 1 - ||s||²                                  (= 1 - c·||p||²)
        den = ||s_s||² + (s_n - 1)²                       (= ||s - e_n||²)
        x   = (2·s_s, g) / (√c·den)

    The ball origin maps to the half-space origin ``e_n/√c``; the north pole ``e_n/√c`` is the
    half-space's point at infinity, and every other boundary point lands on ``x_n = 0``.

    ``g`` is floored as in ``poincare_to_hyperboloid``, which keeps ``x_n > 0`` for an unprojected
    point outside the ball. ``den`` is not floored: it vanishes only at the north pole, which the
    half-space cannot hold, so the output there is ``inf``/NaN. On a projected point
    ``den ≥ (1 - ||s||)²``, about ``eps**1.5`` at the margin, so the division is finite wherever the
    ball is.

    Args:
        p: Point in the Poincaré ball, shape (dim,). Should satisfy ||p||² < 1/c.
        c: Curvature (positive).

    Returns:
        Point in the half-space, shape (dim,). Satisfies x_n > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Poincaré origin maps to the half-space origin e_n/√c
        >>> x = isometry_mappings.poincare_to_halfspace(jnp.zeros(3), c=0.25)
        >>> bool(jnp.allclose(x, jnp.array([0.0, 0.0, 2.0])))
        True

    References:
        HTorch (github.com/ydtydr/HTorch), ``manifolds/halfspace.py`` — the inverse of
        ``HalfSpace.to_poincare``.
    """
    c = jnp.asarray(c, dtype=p.dtype)
    sqrt_c = jnp.sqrt(c)
    s_s = sqrt_c * p[:-1]
    s_n = sqrt_c * p[-1]
    s_s_sqnorm = jnp.dot(s_s, s_s, precision=MATMUL_PRECISION)

    # `_boundary_divisor_floor`: the floor `_conformal_factor` puts on `1 - c‖p‖²`; see
    # `poincare_to_hyperboloid`. Here the gap is a numerator: the floor keeps `x_n > 0`.
    gap = floor_at(1.0 - c * jnp.dot(p, p, precision=MATMUL_PRECISION), _boundary_divisor_floor(p, c))
    den = s_s_sqnorm + (s_n - 1.0) ** 2  # zero only at the north pole (x_n = ∞): no floor
    return jnp.concatenate([2.0 * s_s, gap[None]]) / (sqrt_c * den)


# ---------------------------------------------------------------------------
# Half-space ↔ Hyperboloid
# ---------------------------------------------------------------------------


def halfspace_to_hyperboloid(
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim_plus_1"]:
    """Convert a Poincaré half-space point to the hyperboloid model.

    With ``x = (x_s, x_n)``, ``x_n > 0`` (last coordinate), metric ``||dx||²/(c·x_n²)`` and
    origin ``e_n/√c``, the map sends the origin to the hyperboloid origin ``[1/√c, 0, ..., 0]``
    and the vertical axis to the ``(X₀, X_n)`` plane. Let ``u_n = √c·x_n``.

    Formula:
        X_mid = x_s / (√c·x_n)                                    (n-1 entries)
        X_n   = (c·||x||² - 1) / (2c·x_n)
              = ||x_s||²/(2·x_n) + (u_n - 1)(u_n + 1)/(2c·x_n)
        X₀    = (c·||x||² + 1) / (2c·x_n) = √(1/c + ||X_mid||² + X_n²)
        X = [X₀, X_mid, X_n]

    ``X₀`` is rebuilt from the spatial part as in ``pv_to_hyperboloid``, so ``⟨X,X⟩_L = -1/c``
    holds to one rounding of ``X₀``. ``X_n`` keeps ``c·x_n² - 1`` factored as
    ``(u_n - 1)(u_n + 1)``, which keeps its relative accuracy near the origin when ``√c`` is exact
    (``c`` a power of 4); the literal ``c·||x||² - 1`` loses it. Where ``c·||x||² ≈ 1`` away from
    the axis every spelling cancels, to ``~eps·X₀``, the hyperboloid's own storage floor. ``x_n`` is
    not floored: ``x_n ≤ 0`` is off the model and returns ``inf``/NaN. The result is not projected.

    Args:
        x: Point in the half-space, shape (dim,). Should satisfy x_n = x[-1] > 0.
        c: Curvature (positive).

    Returns:
        Point on the hyperboloid, shape (dim+1,). Satisfies ⟨X,X⟩_L = -1/c, X₀ > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Half-space origin e_n/√c maps to the hyperboloid origin [1/√c, 0, ...]
        >>> X = isometry_mappings.halfspace_to_hyperboloid(jnp.array([0.0, 2.0]), c=0.25)
        >>> bool(jnp.allclose(X, jnp.array([2.0, 0.0, 0.0])))
        True

    References:
        HTorch (github.com/ydtydr/HTorch), ``manifolds/halfspace.py`` — ``HalfSpace.to_lorentz``
        (time coordinate last there; first here).
    """
    c = jnp.asarray(c, dtype=x.dtype)
    sqrt_c = jnp.sqrt(c)
    x_s, x_n = x[:-1], x[-1]
    u_n = sqrt_c * x_n
    x_mid = x_s / u_n
    x_last = jnp.dot(x_s, x_s, precision=MATMUL_PRECISION) / (2.0 * x_n) + (u_n - 1.0) * ((u_n + 1.0) / (2.0 * c * x_n))
    x_spatial = jnp.concatenate([x_mid, x_last[None]])
    # √(1/c + ||X_s||²) in one overflow-free reduction; see `pv_to_hyperboloid`.
    time = safe_hypot_norm(x_spatial, jnp.asarray(1.0, dtype=x.dtype) / sqrt_c)
    return jnp.concatenate([time[None], x_spatial])


def hyperboloid_to_halfspace(
    x: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a hyperboloid point to the Poincaré half-space model.

    Inverse of ``halfspace_to_hyperboloid``. With ``X = [X₀, X_mid, X_n]`` and
    ``Δ = X₀ - X_n > 0``:

    Formula:
        x_s = X_mid / (√c·Δ)
        x_n = 1 / (c·Δ)

    The literal ``Δ`` cancels for ``X_n ≈ X₀`` (far up the vertical axis, or along the horosphere
    through the origin), so for ``X_n ≥ 0`` it is evaluated as
    ``Δ = (1/c + ||X_mid||²)/(X₀ + X_n)``; for ``X_n < 0`` the literal form is a sum. Both branches
    have finite reverse-mode derivatives, and ``Δ > 0`` on the sheet needs no floor. The result is
    not projected.

    Args:
        x: Point on the hyperboloid, shape (dim+1,). Should satisfy ⟨x,x⟩_L = -1/c.
        c: Curvature (positive).

    Returns:
        Point in the half-space, shape (dim,). Satisfies x_n > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Hyperboloid origin [1/√c, 0, ...] maps to the half-space origin e_n/√c
        >>> x = isometry_mappings.hyperboloid_to_halfspace(jnp.array([2.0, 0.0, 0.0]), c=0.25)
        >>> bool(jnp.allclose(x, jnp.array([0.0, 2.0])))
        True

    References:
        HTorch (github.com/ydtydr/HTorch), ``manifolds/halfspace.py`` — the inverse of
        ``HalfSpace.to_lorentz``.
    """
    c = jnp.asarray(c, dtype=x.dtype)
    sqrt_c = jnp.sqrt(c)
    x0, x_mid, x_last = x[0], x[1:-1], x[-1]
    nonnegative = x_last >= 0
    denominator = x0 + jnp.where(nonnegative, x_last, jnp.zeros_like(x_last))
    rationalized = (1.0 / c + jnp.dot(x_mid, x_mid, precision=MATMUL_PRECISION)) / denominator
    gap = jnp.where(nonnegative, rationalized, x0 - x_last)  # Δ = X₀ - X_n
    return jnp.concatenate([x_mid / (sqrt_c * gap), (1.0 / (c * gap))[None]])


# ---------------------------------------------------------------------------
# Half-space ↔ Klein
# ---------------------------------------------------------------------------


def halfspace_to_klein(
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Poincaré half-space point to the Beltrami-Klein model.

    The half-space → hyperboloid lift followed by ``hyperboloid_to_klein``, collapsed into one
    rational map. With ``x = (x_s, x_n)``, ``x_n > 0``:

    Formula:
        k = (2·x_s, (c·||x||² - 1)/√c) / (1 + c·||x||²)

    The half-space origin ``e_n/√c`` maps to the Klein origin, ``x_n → ∞`` on the axis to the north
    pole ``e_n/√c`` and ``x_n → 0`` to the south pole. The numerator ``c·||x||² - 1`` is evaluated
    as ``c·||x_s||² + (√c·x_n - 1)(√c·x_n + 1)``, which keeps the relative accuracy of ``k_n`` near
    the origin when ``√c·x_n`` is exact (``c`` a power of 4); the literal form loses it.

    The result is not projected: call ``Klein.proj`` on points beyond scaled radius ≈ 6.3
    (float32) / 13.9 (float64), see the module docstring. Past ``√c·||x|| ≈ 1.8e19`` (float32,
    scaled radius ≈ 44) ``c·||x||²`` overflows and ``k_n`` is NaN.

    Args:
        x: Point in the half-space, shape (dim,). Should satisfy x_n = x[-1] > 0.
        c: Curvature (positive).

    Returns:
        Point in the closed Klein ball, shape (dim,). In float32, ``||k||`` can round
        to ``1/√c`` beyond a ≈ 10; call ``Klein.proj`` before using such points.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Half-space origin e_n/√c maps to the Klein origin
        >>> k = isometry_mappings.halfspace_to_klein(jnp.array([0.0, 1.0]), c=1.0)
        >>> bool(jnp.allclose(k, jnp.zeros(2)))
        True
    """
    c = jnp.asarray(c, dtype=x.dtype)
    sqrt_c = jnp.sqrt(c)
    x_s, x_n = x[:-1], x[-1]
    c_xs_sqnorm = c * jnp.dot(x_s, x_s, precision=MATMUL_PRECISION)
    c_x_sqnorm = c_xs_sqnorm + c * x_n * x_n
    q = c_xs_sqnorm + (sqrt_c * x_n - 1.0) * (sqrt_c * x_n + 1.0)  # c·||x||² - 1 without cancellation
    # 1 + c·||x||² ≥ 1, so no floor is needed.
    return jnp.concatenate([2.0 * x_s, (q / sqrt_c)[None]]) / (1.0 + c_x_sqnorm)


def klein_to_halfspace(
    k: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Beltrami-Klein point to the Poincaré half-space model.

    Inverse of ``halfspace_to_klein``. With ``k = (k_s, k_n)`` and the Klein gap
    ``g_k = 1 - c·||k||²``:

    Formula:
        Δ = 1 - √c·k_n
        x = (k_s/Δ, √g_k/(√c·Δ))

    ``Δ`` vanishes at the north pole ``e_n/√c``. For ``k_n > 0`` it is evaluated as
    ``Δ = (g_k + c·||k_s||²)/(1 + √c·k_n)``, so the only cancellation left is that of ``g_k``, the
    Klein chart's own floor ``eps·cosh²(a)``, which limits every spelling; the literal
    ``1 - √c·k_n`` adds rounding on top. ``g_k`` is floored as in ``_klein_gap``, so every point of
    the closed ball, the north pole included, maps to a finite point with ``x_n > 0``; points past
    the floor land at scaled radius ≈ 6.67 (float32) / 14.21 (float64) at c = 1.

    Args:
        k: Point in the Klein ball, shape (dim,). Should satisfy ||k||² < 1/c.
        c: Curvature (positive).

    Returns:
        Point in the half-space, shape (dim,). Satisfies x_n = x[-1] > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Klein origin maps to the half-space origin e_n/√c
        >>> x = isometry_mappings.klein_to_halfspace(jnp.zeros(2), c=1.0)
        >>> bool(jnp.allclose(x, jnp.array([0.0, 1.0])))
        True
    """
    c = jnp.asarray(c, dtype=k.dtype)
    sqrt_c = jnp.sqrt(c)
    k_s, k_n = k[:-1], k[-1]
    gap = _klein_gap(k, c)
    # Double where: the unselected branch divides by 1 + √c·k_n, which is 0 at the south pole.
    k_n_pos = jnp.where(k_n > 0, k_n, 0.0)
    delta_north = (gap + c * jnp.dot(k_s, k_s, precision=MATMUL_PRECISION)) / (1.0 + sqrt_c * k_n_pos)
    delta = jnp.where(k_n > 0, delta_north, 1.0 - sqrt_c * k_n)
    # The gap is floored strictly positive, so the plain square root is safe and its derivative finite.
    return jnp.concatenate([k_s / delta, (jnp.sqrt(gap) / (sqrt_c * delta))[None]])


# ---------------------------------------------------------------------------
# Half-space ↔ PV
# ---------------------------------------------------------------------------


def halfspace_to_pv(
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Poincaré half-space point to Proper Velocity space.

    The spatial part of the half-space → hyperboloid lift. With ``x = (x_s, x_n)``, ``x_n > 0``:

    Formula:
        u_s = x_s / (√c·x_n)
        u_n = (c·||x||² - 1) / (2c·x_n)
            = ½·(||x_s||²/x_n + (x_n - 1/√c)·(x_n + 1/√c)/x_n)

    The second spelling of ``u_n`` is evaluated: the factored ``x_n² - 1/c`` keeps the relative
    accuracy of ``u_n`` near the origin, and ``||x_s||²/x_n`` is formed as ``(x_s/x_n)·x_s``.
    Nothing is squared before a division by ``x_n``, so nothing overflows where ``u`` is
    representable (float32 ``c·||x||²`` would at ``x_n = 1.8e19/√c``, scaled radius ≈ 44). ``x_n``
    is not floored: ``x_n = 0`` is off the model and returns ``inf``.

    Args:
        x: Point in the half-space, shape (dim,). Should satisfy x_n > 0.
        c: Curvature (positive).

    Returns:
        Point in PV space (unconstrained R^n), shape (dim,).

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # Half-space origin e_n/√c maps to the PV origin (0)
        >>> u = isometry_mappings.halfspace_to_pv(jnp.array([0.0, 2.0]), c=0.25)
        >>> bool(jnp.allclose(u, jnp.zeros(2)))
        True
    """
    c = jnp.asarray(c, dtype=x.dtype)
    inv_sqrt_c = 1.0 / jnp.sqrt(c)
    x_s, x_n = x[:-1], x[-1]
    w_s = x_s / x_n  # √c·u_s
    # `dot` of an empty `x_s` (dim = 1) is exactly 0, so no dimension special case is needed.
    sq_s_over_n = jnp.dot(w_s, x_s, precision=MATMUL_PRECISION)  # ||x_s||²/x_n
    u_n = 0.5 * (sq_s_over_n + (x_n - inv_sqrt_c) * ((x_n + inv_sqrt_c) / x_n))
    return jnp.concatenate([w_s * inv_sqrt_c, u_n[None]])


def pv_to_halfspace(
    u: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Convert a Proper Velocity point to the Poincaré half-space.

    Inverse of ``halfspace_to_pv``. With ``u = (u_s, u_n)`` and the hyperboloid time
    coordinate ``X₀ = √(1/c + ||u||²)``:

    Formula:
        Δ = X₀ - u_n   (> 0)
        x = (u_s / (√c·Δ), 1 / (c·Δ))

    For ``u_n > 0`` the literal ``Δ`` cancels, so it is evaluated as
    ``Δ = (1/c)/s + (u_s/s)·u_s`` with ``s = X₀ + u_n``: every term is non-negative and
    ``|u_s/s| ≤ 1``, so ``||u_s||²`` is never formed. For ``u_n ≤ 0`` the literal form is a sum.
    The result is finite wherever it is representable.

    Args:
        u: Point in PV space (unconstrained R^n), shape (dim,).
        c: Curvature (positive).

    Returns:
        Point in the half-space, shape (dim,). Satisfies x_n > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds import isometry_mappings
        >>> # PV origin maps to the half-space origin e_n/√c
        >>> x = isometry_mappings.pv_to_halfspace(jnp.zeros(2), c=0.25)
        >>> bool(jnp.allclose(x, jnp.array([0.0, 2.0])))
        True
    """
    c = jnp.asarray(c, dtype=u.dtype)
    inv_c = 1.0 / c
    u_s, u_n = u[:-1], u[-1]
    # √(1/c + ||u||²) without forming ||u||², as in `pv_to_hyperboloid`.
    time = safe_hypot_norm(u, jnp.sqrt(inv_c))
    upper = u_n > 0.0
    # Double `where`: on the `u_n ≤ 0` side `time + u_n` can round to 0 (u_n ≪ 0, u_s ≈ 0), and the
    # unselected branch's infinite derivative would still meet a zero cotangent as NaN.
    s = jnp.where(upper, time + u_n, time)
    delta_upper = inv_c / s + jnp.dot(u_s / s, u_s, precision=MATMUL_PRECISION)
    delta = jnp.where(upper, delta_upper, time - u_n)
    return jnp.concatenate([u_s / (jnp.sqrt(c) * delta), (1.0 / (c * delta))[None]])
