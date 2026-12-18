"""Poincaré upper half-space: points ``(x_s, x_n)`` with height ``x_n > 0``.

The model is included for completeness, with cancellation-free closed forms and plain autodiff (no
custom derivatives). The sectional curvature is ``-c`` and the metric is conformal,
``g_x(u, v) = (u·v)/(c·x_n²)``. The origin is ``o = e_n/√c``, and every ``_0`` operation is the
general one evaluated at ``o``. In chart coordinates ``expmap``, ``logmap`` and ``ptransp`` do not
depend on ``c``. The gyrovector structure is Möbius addition carried over from the Poincaré ball
by the Cayley transform:
``x ⊕ y = exp_x(PT_{o→x}(log_o y))``, ``r ⊗ x = exp_o(r·log_o x)``, ``⊖x = (-x_s, x_n)/(c‖x‖²)``.

Every two-point quantity is built from ``w = y - x`` and the scaled chord ``r = (w/√x_n)/√y_n``,
whose half-norm is ``sinh(√c·d/2)``. The two divisions are sequential, so ``x_n·y_n`` is never
formed and cannot overflow or underflow. HTorch's literal formulas cancel for close pairs and
near-vertical steps, clamp ``sqdist`` at 50, and its ``ptransp`` and ``mobius_add`` are not
isometries; these forms fix all three.

Dimension key:
    D: manifold dimension (``dim``); the height is the last coordinate

References
----------
Cannon, Floyd, Kenyon, Parry. "Hyperbolic Geometry." Flavors of Geometry, MSRI Publ. 31, 1997.
Yu & De Sa. HTorch (github.com/ydtydr/HTorch), ``manifolds/halfspace.py``.
Ungar. "A Gyrovector Space Approach to Hyperbolic Geometry." 2009.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import (
    _arsinhc_series,
    _cosh_sqrt,
    _origin_series_mask,
    _sinhc,
    asinh,
    floor_at,
    safe_sqrt,
)
from ..utils.precision import MATMUL_PRECISION
from ._base import ManifoldBase, _point_dim
from .hyperboloid import _asinhc
from .protocol import ScalarCurvature

# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _origin_like(x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... dim"]:
    """The origin ``o = e_n/√c`` with the shape and dtype of ``x`` (the one spelling of ``o``)."""
    o_n = 1.0 / jnp.sqrt(jnp.asarray(c, dtype=x.dtype))
    return jnp.zeros_like(x).at[..., -1].set(o_n)


def _proj(x: Float[Array, "... dim"]) -> Float[Array, "... dim"]:
    """Floor the height at the smallest normal number; every valid point is left bit-identical.

    The reference clamps ``x_n`` at an absolute ``1e-7`` (float32) / ``1e-15`` (float64), which
    moves valid points: ``(0, 1e-8)`` sits 18.4 nats from ``o`` at ``c = 1``. A NaN height passes
    through (``floor_at`` compares with ``<``).
    """
    return x.at[..., -1].set(floor_at(x[..., -1], jnp.finfo(x.dtype).tiny))


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


def _dist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance ``(2/√c)·arsinh(‖r‖/2)``, ``r = ((y - x)/√x_n)/√y_n``.

    The same function as ``arcosh(1 + ‖x - y‖²/(2x_n y_n))/√c``, whose ``1 + tiny`` rounds the
    separation of a close pair away. ``dist(x, x)`` is 0 with a zero gradient. ``‖r‖²`` overflows past
    ``√c·d ≈ 88.7`` (float32) / 709.8 (float64), and the distance is then ``inf``.
    """
    c = jnp.asarray(c, dtype=x.dtype)
    r_D = ((y - x) / jnp.sqrt(x[..., -1:])) / jnp.sqrt(y[..., -1:])
    return 2.0 * asinh(0.5 * safe_sqrt(jnp.sum(r_D * r_D, axis=-1))) / jnp.sqrt(c)


def _sqdist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared geodesic distance ``d² = (‖r‖²/c)·arsinhc(‖r‖²/4)²``, ``r = ((y - x)/√x_n)/√y_n``.

    ``_dist`` is ``2·arsinh(S)/√c`` with ``S = ‖r‖/2``, and ``arsinh(S)² = S²·arsinhc(S²)²``. Below the series seam
    (``S² < 1/16``) the value is ``‖r‖²``, a plain sum of squares, times the Maclaurin series of ``arsinh(S)/S``,
    squared: no root, so it is exactly 0 at ``x == y`` and its Hessian there is twice the metric, ``2·I/(c·x_n²)``.
    Above the seam it is ``_dist`` squared, from the same ``r`` in ``_dist``'s spelling. A double ``where`` gives the
    unselected closed form ``‖r‖² = 1``, so ``sqrt`` is never differentiated at 0. Both branches divide by ``√c``,
    not by ``c``: at ``c ≤ 0`` the value is NaN or ``inf`` wherever ``_dist``'s is, never a finite negative number.
    """
    c = jnp.asarray(c, dtype=x.dtype)
    # `_dist`'s chord: two sequential divisions, so `x_n·y_n` is never formed.
    r_D = ((y - x) / jnp.sqrt(x[..., -1:])) / jnp.sqrt(y[..., -1:])
    r_sq = jnp.sum(r_D * r_D, axis=-1)
    s_sq = 0.25 * r_sq
    series = _origin_series_mask(s_sq)  # False on NaN: a NaN pair takes the closed form and stays NaN
    zero = jnp.zeros_like(s_sq)
    sqrt_c = jnp.sqrt(c)
    ratio_c = _arsinhc_series(jnp.where(series, s_sq, zero)) / sqrt_c  # its argument is below the seam
    near = (r_sq * ratio_c) * ratio_c
    far_dist = 2.0 * asinh(0.5 * jnp.sqrt(jnp.where(series, jnp.ones_like(r_sq), r_sq))) / sqrt_c
    return jnp.where(series, near, far_dist * far_dist)


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Distance from the origin, ``_dist`` at ``o``."""
    return _dist(_origin_like(x, c), x, c)


# ---------------------------------------------------------------------------
# Exp / log maps
# ---------------------------------------------------------------------------


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map, ``c``-independent in chart coordinates.

    With ``p = v/x_n``, ``θ = ‖p‖`` (the scaled step length ``√c·‖v‖_x``) and ``sc = sinh θ/θ``::

        E = cosh θ - sc·p_n,        exp_x(v) = (x_s + x_n·(sc·p_s)/E, x_n/E)

    ``E`` cancels for near-vertical upward steps (it is ``e^{-θ}`` for an exactly vertical one), so
    for ``p_n > 0`` and ``θ > 0.5`` it is formed as ``e^{-θ} + sc·‖p_s‖²/(θ + p_n)``, a sum of
    non-negative terms. The ``θ > 0.5`` guard keeps tiny steps on the direct branch, where ``E`` cannot
    cancel; without it the float64 Jacobian at ``v = 1e-300·e_n`` is NaN. ``sc`` and ``cosh θ`` are
    smooth functions of ``θ²`` (``_sinhc``, ``_cosh_sqrt``), so every derivative, second ones
    included, is right at ``v = 0``; do not take them of ``θ = sqrt(θ²)``, whose derivative there is
    0. ``‖p_s‖²`` is built from the same ``p_s = v_s/x_n`` the output uses, so ``θ`` and the step
    direction agree to the bit. Keep the grouping ``(sc·p_s)/E``: ``sc/E`` overflows float32 for a vertical step from
    ``θ ≈ 50``. ``v = 0`` returns ``x`` with Jacobian ``I`` to an ulp on CPU; XLA:GPU's float32
    divide is approximate, so there the float32 Jacobian is ``I`` only to rounding. An exactly
    vertical upward step longer than ``θ = 87.34`` (float32) / 708.40 (float64) underflows ``e^{-θ}``.
    """
    del c
    x_n = x[..., -1:]
    v_s = v[..., :-1]
    p_s = v_s / x_n
    p_n = v[..., -1:] / x_n
    ps2 = jnp.sum(p_s * p_s, axis=-1, keepdims=True)
    theta_sq = ps2 + p_n * p_n
    sc = _sinhc(theta_sq)
    # `θ` itself only for the branch test (no derivative flows through a comparison).
    up = (p_n > 0) & (jnp.sqrt(theta_sq) > 0.5)
    # Double `where`: the upward branch's `θ²` is set to 1 where the branch is not selected, so `sqrt`'s
    # infinite derivative at 0 never meets the `where`'s zero cotangent as 0·inf = NaN.
    theta_up = jnp.sqrt(jnp.where(up, theta_sq, jnp.ones_like(theta_sq)))
    den = jnp.where(up, theta_up + p_n, jnp.ones_like(theta_up))
    e = jnp.where(up, jnp.exp(-theta_up) + sc * ps2 / den, _cosh_sqrt(theta_sq) - sc * p_n)
    y_s = x[..., :-1] + x_n * ((sc * p_s) / e)
    return jnp.concatenate([y_s, x_n / e], axis=-1)


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Exponential map from the origin, ``_expmap`` at ``o``."""
    return _expmap(v, _origin_like(v, c), c)


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Retraction ``(x_s + v_s, x_n·exp(v_n/x_n))``.

    First order, exact for vertical steps, and never leaves the half-space, which the plain ``x + v``
    does for large downward steps. A downward step longer than about 87.3 (float32) / 708.4 (float64)
    underflows the height to 0, the boundary at infinity, and distances to the result are not finite.
    """
    del c
    x_n = x[..., -1:]
    y_n = x_n * jnp.exp(v[..., -1:] / x_n)
    return jnp.concatenate([x[..., :-1] + v[..., :-1], y_n], axis=-1)


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map, ``c``-independent in chart coordinates.

    With ``w = y - x``, ``r = (w/√x_n)/√y_n``, ``s = ‖r‖/2 = sinh(θ/2)`` and
    ``k = θ/sinh θ = arsinhc(s)/√(1 + s²)``::

        log_x(y) = ((k·(x_n/y_n))·w_s,  (k/2)·(x_n‖r_s‖² + w_n + (x_n/y_n)·w_n))

    The height component is the reference's ``x_n(θ·coth θ - (θ/sinh θ)(x_n/y_n))`` with
    ``cosh θ - x_n/y_n`` expanded in ``w``, so it never subtracts two O(1) terms. ``arsinhc`` is
    analytic at ``s = 0``, so at ``y = x`` the Jacobian is exactly ``I`` in ``y`` and ``-I`` in ``x``
    (on CPU). That needs ``x_n`` to enter only through the ratio ``x_n/y_n``; ``x_n·(w/x_n)`` misses 1
    by an ulp. Past ``√c·d ≈ 88.7`` (float32) ``‖r‖²`` overflows and the result is NaN.
    """
    del c
    x_n = x[..., -1:]
    y_n = y[..., -1:]
    w_D = y - x
    w_s = w_D[..., :-1]
    w_n = w_D[..., -1:]
    r_s = (w_s / jnp.sqrt(x_n)) / jnp.sqrt(y_n)
    r_n = (w_n / jnp.sqrt(x_n)) / jnp.sqrt(y_n)
    rs2 = jnp.sum(r_s * r_s, axis=-1, keepdims=True)
    s = 0.5 * safe_sqrt(rs2 + r_n * r_n)
    k = _asinhc(s) / jnp.sqrt(1.0 + s * s)  # s <= 9.2e18 while ‖r‖² is finite, so s² cannot overflow
    v_s = (k * (x_n / y_n)) * w_s
    v_n = 0.5 * k * (x_n * rs2 + w_n + (x_n / y_n) * w_n)
    return jnp.concatenate([v_s, v_n], axis=-1)


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Logarithmic map at the origin, ``_logmap`` at ``o``."""
    return _logmap(y, _origin_like(y, c), c)


# ---------------------------------------------------------------------------
# Parallel transport
# ---------------------------------------------------------------------------


def _ptransp(
    v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Parallel transport along the geodesic from ``x`` to ``y``, ``c``-independent in chart coordinates.

    With ``ω = w_s/(x_n + y_n)``, ``k = 2/(1 + ‖ω‖²)`` and ``a = v_s·ω``::

        PT_{x→y}(v) = (y_n/x_n)·(v_s + k(v_n - a)·ω,  v_n - k(a + ‖ω‖²·v_n))

    the conformal scale ``y_n/x_n`` times the rotation by ``-2·atan(‖w_s‖/(x_n + y_n))`` in the
    vertical 2-plane through ``x`` and ``y``. It preserves the metric exactly and is the identity at
    ``x = y``, bit for bit on CPU and to rounding in float32 on GPU, where ``y_n/x_n`` is an
    approximate divide.
    HTorch applies the hyperboloid formula to chart coordinates, which is not an isometry: at ``c = 1``
    it maps ``(1, 0)`` at ``(0, 1)`` to ``(1, 0)`` at ``(0, 2)`` instead of ``(2, 0)``.
    """
    del c
    x_n = x[..., -1:]
    y_n = y[..., -1:]
    omega = (y[..., :-1] - x[..., :-1]) / (x_n + y_n)
    o2 = jnp.sum(omega * omega, axis=-1, keepdims=True)
    k = 2.0 / (1.0 + o2)
    v_s = v[..., :-1]
    v_n = v[..., -1:]
    a = jnp.sum(v_s * omega, axis=-1, keepdims=True)
    out_s = v_s + (k * (v_n - a)) * omega
    out_n = v_n - k * (a + o2 * v_n)
    return (y_n / x_n) * jnp.concatenate([out_s, out_n], axis=-1)


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Parallel transport from the origin, ``_ptransp`` at ``x = o``."""
    return _ptransp(v, _origin_like(y, c), y, c)


# ---------------------------------------------------------------------------
# Gyro-operations
# ---------------------------------------------------------------------------


def _addition(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Gyro addition ``x ⊕ y = exp_x(PT_{o→x}(log_o y))`` (Möbius addition through the Cayley map).

    HTorch's ``mobius_add`` has this structure, but its transport is not an isometry, so its sum is
    off the Möbius sum.
    """
    o = _origin_like(x, c)
    return _expmap(_ptransp(_logmap(y, o, c), o, x, c), x, c)


def _gyro_difference(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Gyro difference ``(⊖x) ⊕ y = exp_o(PT_{x→o}(log_x y))``.

    Built from ``log_x y``, so two close points give a point close to ``o`` without cancellation.
    """
    o = _origin_like(x, c)
    return _expmap(_ptransp(_logmap(y, x, c), x, o, c), o, c)


def _scalar_mul(r: Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Gyro scalar multiplication ``r ⊗ x = exp_o(r·log_o x)``."""
    o = _origin_like(x, c)
    return _expmap(r * _logmap(x, o, c), o, c)


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------


def _tangent_inner(
    u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, ""]:
    """Metric ``g_x(u, v) = (u/x_n)·(v/x_n)/c`` (``x_n²`` is never formed, so it cannot under/overflow)."""
    c = jnp.asarray(c, dtype=x.dtype)
    x_n = x[-1]
    return jnp.dot(u / x_n, v / x_n, precision=MATMUL_PRECISION) / c


def _tangent_norm(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``‖v‖_x = ‖v/x_n‖/√c``: ``safe_sqrt`` of a plain sum of squares (exact 0 with zero VJP at ``v = 0``;
    ``inf`` once ``‖v/x_n‖`` passes ``√(max float)``, 1.8e19 in float32)."""
    c = jnp.asarray(c, dtype=x.dtype)
    p = v / x[..., -1:]
    return safe_sqrt(jnp.sum(p * p, axis=-1)) / jnp.sqrt(c)


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Riemannian gradient via the inverse metric, ``c·x_n·(x_n·grad)``."""
    c = jnp.asarray(c, dtype=x.dtype)
    x_n = x[..., -1:]
    return c * x_n * (x_n * grad)


def _tangent_proj(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity: the half-space is an open subset of R^n, so ``T_x H = R^n``."""
    del x, c
    return v


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Every finite point with positive height lies on the half-space; ``atol`` is ignored."""
    del c, atol
    return jnp.all(jnp.isfinite(x)) & (x[-1] > 0)


def _is_in_tangent_space(
    v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
) -> Array:
    """``T_x H = R^n``, so the only check is that every entry of ``v`` is finite."""
    del x, c, atol
    return jnp.all(jnp.isfinite(v))


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class HalfSpace(ManifoldBase):
    """Poincaré upper half-space (sectional curvature ``-c``).

    Points are ``x = (x_s, x_n)`` with height ``x_n > 0`` in the last coordinate, metric
    ``‖dx‖²/(c·x_n²)`` and origin ``o = e_n/√c``. The gyrovector structure is Möbius addition carried
    over from the Poincaré ball by the Cayley transform.

    The two-point operations and ``expmap`` lose no digits to cancellation. What remains is a stored
    point's own rounding, ``≈ 0.4·(eps/2)·cosh(√c·δ)/√c`` as a distance, with ``δ`` the distance to
    the vertical geodesic through ``o``. The two-point operations return inf/NaN past a scaled
    distance ``√c·d ≈ 88.7`` (float32; float64 ``709.8``), where the squared chord overflows. Along
    the vertical axis ``logmap`` overflows earlier, once ``x_n·e^{√c·d}`` exceeds the largest float.

    Parameters
    ----------
    dtype : jnp.dtype, optional
        Dtype of every computation (default: ``jnp.float32``).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import HalfSpace
    >>>
    >>> manifold = HalfSpace(dtype=jnp.float64)
    >>> x = jnp.array([0.1, 1.0])
    >>> y = jnp.array([0.3, 0.5])
    >>> d = manifold.dist(x, y, c=1.0)
    >>> dists = jax.vmap(manifold.dist, in_axes=(0, 0, None))(jnp.stack([x, y]), jnp.stack([y, x]), 1.0)

    References
    ----------
    Cannon, Floyd, Kenyon, Parry. "Hyperbolic Geometry." Flavors of Geometry, MSRI Publ. 31, 1997.
    Yu & De Sa. HTorch (github.com/ydtydr/HTorch), ``manifolds/halfspace.py``.
    """

    # -- Projection ----------------------------------------------------------

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The origin ``o = e_n/√c`` of length ``dim``, in the manifold's dtype."""
        return _origin_like(jnp.zeros(_point_dim(dim), dtype=self.dtype), self._cast_c(c))

    def proj(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Floor the height at the dtype's smallest normal number; valid points never move."""
        del c
        return _proj(self._cast(x))

    def proj_batch(self, x: Float[Array, "... dim"], c: ScalarCurvature) -> Float[Array, "... dim"]:
        """Project batched points (arbitrary leading dimensions); the same op as ``proj``."""
        del c
        return _proj(self._cast(x))

    # -- Gyro-operations -----------------------------------------------------

    def addition(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Gyro addition ``x ⊕ y = exp_x(PT_{o→x}(log_o y))`` (Möbius addition via the Cayley map)."""
        return _addition(self._cast(x), self._cast(y), self._cast_c(c))

    def gyro_difference(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Gyro difference ``(⊖x) ⊕ y``, evaluated from ``log_x y`` without cancellation.

        Mathematically identical to ``addition(⊖x, y)`` with ``⊖x = (-x_s, x_n)/(c‖x‖²)``; use it when
        the result is expected much closer to the origin than the operands (centering, differences
        of two close points).
        """
        return _gyro_difference(self._cast(x), self._cast(y), self._cast_c(c))

    def scalar_mul(self, r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Gyro scalar multiplication ``r ⊗ x = exp_o(r·log_o x)`` (scales the distance to ``o`` by ``r``)."""
        x = self._cast(x)
        r_cast = jnp.asarray(r, dtype=x.dtype)
        return _scalar_mul(r_cast, x, self._cast_c(c))

    # -- Distance ------------------------------------------------------------

    def dist(
        self,
        x: Float[Array, "dim"],
        y: Float[Array, "dim"],
        c: ScalarCurvature,
    ) -> Float[Array, ""]:
        """Geodesic distance ``(2/√c)·arsinh(‖r‖/2)`` (single implementation)."""
        return _dist(self._cast(x), self._cast(y), self._cast_c(c))

    def sqdist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared geodesic distance ``d(x, y)²``.

        Computes ``(‖r‖²/c)·arsinhc(‖r‖²/4)²`` with ``r = (y - x)/√(x_n·y_n)`` and
        ``arsinhc(t) = arcsinh(√t)/√t``, which is the square of ``dist``. Use it for squared distances in
        losses and second-order methods. At a coincident pair its Hessian is twice the metric,
        ``2·I/(c·x_n²)``, while ``dist(x, y, c) ** 2`` has Hessian 0 there, because ``dist`` has a kink at
        ``x == y`` where its value and gradient are 0. Close pairs take a series without a root; farther
        pairs take ``dist``'s cancellation-free expression, squared, so the accuracy is ``dist``'s. Like
        ``dist``, it needs ``c > 0``: at ``c ≤ 0`` it returns NaN or ``inf``.

        Parameters
        ----------
        x : Array, shape (dim,)
            Point of the half-space.
        y : Array, shape (dim,)
            Point of the half-space.
        c : float or Array
            Curvature (positive).

        Returns
        -------
        Array, scalar
            ``d(x, y)²``.
        """
        return _sqdist(self._cast(x), self._cast(y), self._cast_c(c))

    def dist_0(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Geodesic distance from the origin ``o = e_n/√c``."""
        return _dist_0(self._cast(x), self._cast_c(c))

    # -- Exp / log maps ------------------------------------------------------

    def expmap(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map: tangent vector v at x to the manifold."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map from the origin."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def retraction(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Retraction ``proj((x_s + v_s, x_n·exp(v_n/x_n)))``."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    def logmap(self, y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map: point y to the tangent space at x."""
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map at the origin."""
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
        """Metric ``g_x(u, v) = (u·v)/(c·x_n²)``."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Riemannian norm ``‖v‖_x = ‖v‖/(√c·x_n)``."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(self, grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Convert a Euclidean gradient to the Riemannian gradient, ``c·x_n²·grad``."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    def tangent_proj(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project v onto the tangent space at x (identity)."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def is_in_manifold(self, x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Check that x is finite with ``x_n > 0`` (``atol`` accepted and unused: the constraint is exact)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check that v has finite entries (``T_x H = R^n``, so there is no other constraint)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)
