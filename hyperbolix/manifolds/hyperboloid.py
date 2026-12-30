"""Hyperboloid (Lorentz) model of hyperbolic space.

Points live in ambient ``R^(dim+1)`` on the upper sheet ``-x₀² + ‖x_s‖² = -1/c``, ``x₀ > 0``, with
sectional curvature ``-c``; ``x₀`` is the time coordinate and ``x_s`` the spatial part. The geometric
functions take single points; batch with ``jax.vmap`` (the batched exceptions are listed on
``Hyperboloid``). Keep ``c`` a traced argument so it can be learned.

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.hyperboloid import Hyperboloid
    >>> manifold = Hyperboloid(dtype=jnp.float32)
    >>> x = manifold.proj(jnp.array([1.0, 0.1, 0.2]), c=1.0)
    >>> y = manifold.proj(jnp.array([1.0, 0.3, 0.4]), c=1.0)
    >>> distance = manifold.dist(x, y, 1.0)
    >>> x_batch = jnp.array([[1.0, 0.1, 0.2], [1.0, 0.15, 0.25]])  # (batch, dim+1)
    >>> y_batch = jnp.array([[1.0, 0.3, 0.4], [1.0, 0.35, 0.45]])
    >>> distances = jax.vmap(manifold.dist, in_axes=(0, 0, None))(x_batch, y_batch, 1.0)
    >>> dist_jit = jax.jit(manifold.dist, static_argnames=["smoothed"])  # `smoothed` stays static
    >>> distance = dist_jit(x, y, 1.0, smoothed=True)

The pairwise operations never form the literal Minkowski inner product ``-x₀y₀ + ⟨x_s, y_s⟩`` of two
far points: its two terms are ``O(cosh²(a)/c)`` at scaled radius ``a`` and cancel. They read the result
off the spatial parts instead (chord formula, hyperbolic haversine in the polar frame, boosts with positive
divisors).

Dimension key: A ambient (dim+1)  D spatial (dim)  B batch  P hyperplanes (out_dim)  N points
"""

import functools
from typing import NamedTuple

import jax
import jax.lax as lax
import jax.numpy as jnp
from jax.scipy.special import digamma
from jaxtyping import Array, Float

from ..utils.math_utils import (
    MIN_NORM,
    _arsinhc,
    _arsinhc_series,
    _cosh_sqrt,
    _frame_divisor_floor,
    _max_and_sq_over_pow2,
    _origin_series_mask,
    _pow2_divisor,
    _safe_sq_norm_and_norm,
    _sinhc,
    asinh,
    cosh,
    floor_at,
    radial_perp_decomposition,
    safe_hypot,
    safe_norm,
    safe_sqrt,
    sinh,
)
from ..utils.precision import MATMUL_PRECISION
from ._base import ManifoldBase, _point_dim, default_atol
from ._mlr_common import _MLR_SCORE_FORMS as _MLR_SCORE_FORMS  # re-exported: the layers import both from here
from ._mlr_common import _check_mlr_score_form as _check_mlr_score_form
from ._mlr_common import _mlr_busemann_w_chord, _mlr_combined_arg, _offset_sign
from .poincare import _busemann_tangent_core
from .protocol import ScalarCurvature


def _create_origin(c: ScalarCurvature, dim: int, dtype=jnp.float32) -> Float[Array, "dim_plus_1"]:
    """Create hyperboloid origin [1/√c, 0, ..., 0]."""
    sqrt_c = jnp.sqrt(c)
    origin = jnp.zeros(dim + 1, dtype=dtype)
    origin = origin.at[0].set(jnp.asarray(1.0 / sqrt_c, dtype=dtype))
    return origin


def _minkowski_inner(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"]) -> Float[Array, ""]:
    """Compute Minkowski inner product ⟨x, y⟩_L = -x₀y₀ + ⟨x_rest, y_rest⟩.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
    """
    x0y0 = x[0] * y[0]
    x_rest_y_rest = jnp.dot(x[1:], y[1:], precision=MATMUL_PRECISION)
    return -x0y0 + x_rest_y_rest


def _embed_spatial_0(v_spatial: Float[Array, "... n"]) -> Float[Array, "... n_plus_1"]:
    """Embed a spatial vector as the tangent vector ``[0, v]`` at the origin.

    Args:
        v_spatial: Spatial vector(s), shape (..., n)

    Examples:
        >>> v_spatial = jnp.array([0.1, 0.2])
        >>> v_tangent = _embed_spatial_0(v_spatial)
        >>> v_tangent
        Array([0. , 0.1, 0.2], dtype=float32)
    """
    zeros = jnp.zeros((*v_spatial.shape[:-1], 1), dtype=v_spatial.dtype)
    return jnp.concatenate([zeros, v_spatial], axis=-1)


def _sqnorm(v: Float[Array, "... n"]) -> Float[Array, "..."]:
    """``sum(v**2)`` over the last axis, the reduction shared by ``_norm`` and ``_time_slot``.

    One spelling lets XLA eliminate the common sum when both are traced into one graph. It overflows
    float32 once a coordinate passes 1.8e19 (geodesic radius ~45 at ``c = 1``) and returns ``inf`` there,
    the intended signal of a diverged network.
    """
    return jnp.sum(v**2, axis=-1)


def _norm(v: Float[Array, "... n"]) -> Float[Array, "..."]:
    """``sqrt(sum(v**2))`` over the last axis in one reduction, exactly 0 with a zero VJP at ``v = 0``.

    ``safe_sqrt``'s double ``where`` keeps ``sqrt'(0) = inf`` out of the VJP.
    """
    return safe_sqrt(_sqnorm(v))


@jax.custom_jvp
def _time_slot(x_spatial: Float[Array, "... n"], inv_c: Float[Array, "..."]) -> Float[Array, "..."]:
    """Time coordinate ``x₀ = sqrt(1/c + ‖x_s‖²)`` in one reduction.

    The custom JVP states the derivative autodiff would derive, ``∂x₀/∂x_s = x_s/x₀`` and
    ``∂x₀/∂(1/c) = 1/(2x₀)``, and changes no forward bit. It exists for the ``optimization_barrier`` on
    ``1/x₀``. The effect is conditional: in float32 on jax 0.9.1, at batch sizes of 1e6 and above, and only
    for a backward that materialises the full ``(B, n)`` cotangent (``jax.grad`` of a sum over the output,
    or a backward whose output is the gradient itself), XLA:GPU fused the backward's reduction with that
    cotangent and left the ``pad`` that re-embeds the spatial cotangent as a standalone copy of the batch,
    which slowed ``proj`` gradients. When the gradient feeds a scalar loss such as
    ``mean(proj(x)**2)``, the ``pad`` fuses into the loss reduction and the barrier changes nothing. Do not
    remove the barrier.

    Args:
        x_spatial: Spatial part ``x_s``, reduced over the last axis
        inv_c: ``1/c``, broadcast against ``x_spatial.shape[:-1]``
    """
    return jnp.sqrt(inv_c + _sqnorm(x_spatial))


@_time_slot.defjvp
def _time_slot_jvp(primals, tangents):
    """``dx₀ = (⟨x_s, dx_s⟩ + d(1/c)/2) · (1/x₀)``, reusing the forward's ``x₀`` as the residual."""
    x_spatial, inv_c = primals
    dx_spatial, dinv_c = tangents
    x0 = jnp.sqrt(inv_c + _sqnorm(x_spatial))
    # Barrier on the reciprocal, not on `x0`: at the end of the per-row scalar chain, so the divide
    # fuses with the cotangent multiply instead of landing in a kernel of its own.
    inv_x0 = lax.optimization_barrier(jnp.asarray(1.0, dtype=x0.dtype) / x0)
    dx0 = (jnp.sum(x_spatial * dx_spatial, axis=-1) + 0.5 * dinv_c) * inv_x0
    return x0, dx0


def _proj(x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Project a point onto the hyperboloid by rebuilding its time coordinate from the spatial part.

    Args:
        x: Point to project, shape (dim+1,)
        c: Curvature (positive)

    Notes:
        ``x₀ = sqrt(1/c + sum(x_s**2))`` adds the constant under the ``sqrt``, so the membership check
        ``-x₀² + ‖x_s‖²`` cancels the rounding of the sum against itself; rounding ``‖x_s‖`` first and
        re-squaring does not. The argument is at least ``1/c > 0``, so plain ``jnp.sqrt`` needs no zero
        guard. Past a float32 coordinate of 1.8e19 the result is ``x₀ = inf``, deliberately not clamped.
        The reduction goes through ``_time_slot``, whose custom JVP keeps the backward fast on GPU.
    """
    x_rest = x[1:]
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    x0_new = _time_slot(x_rest, inv_c)
    return jnp.concatenate([x0_new[None], x_rest])


def _proj_batch(x: Float[Array, "... dim_plus_1"], c: ScalarCurvature) -> Float[Array, "... dim_plus_1"]:
    """Project batched points onto the hyperboloid; ``_proj`` over arbitrary leading dimensions.

    Args:
        x: Points to project, shape (..., dim+1)
        c: Curvature (positive)
    """
    x_rest = x[..., 1:]  # Shape: (..., dim)
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    x0_new = _time_slot(x_rest, inv_c)[..., None]  # Shape: (..., 1)
    return jnp.concatenate([x0_new, x_rest], axis=-1)


def _addition(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Lorentz gyrovector addition ``x ⊕ y = Exp_x(PT_{0→x}(Log_0(y)))`` (Chen et al. 2025; Shi et al. 2026, Eq. 1).

    Evaluated as the Lorentz boost ``Λ_x y`` carrying the origin to ``x``, the same map in one step. With
    ``gamma = √c·x₀`` the spatial part is::

        s = √c·x_s·y₀ + y_s + c·⟨x_s, y_s⟩·x_s/(1 + gamma)

    and the time coordinate is rebuilt from ``s``. Every term is read off the spatial parts and the positive
    time coordinates, over the one divisor ``1 + gamma ≥ 2``. The ``Log_0 → PT → Exp`` chain formed ``O(1)``
    quantities from ``O(cosh² a)`` Minkowski terms and gave wrong gyro-bias gradients from radius ~8 in
    float32. For ``(⊖x) ⊕ y`` with ``y`` close to ``x`` the boost cancels; use ``_gyro_difference``.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    References:
        Chen et al. "Riemannian batch normalization: A gyro approach." arXiv:2509.07115v2, 2025, Eq. (26).
        Shi et al. "Intrinsic Lorentz Neural Network." ICLR 2026, Eq. (1).
    """
    res_s_D = _addition_spatial(x, y, c)
    # `_time_slot` directly, not `_proj(concatenate([0, s]))`: the round trip slows the GPU backward.
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    return jnp.concatenate([_time_slot(res_s_D, inv_c)[None], res_s_D])


def _addition_spatial(
    x_A: Float[Array, "dim_plus_1"], y_A: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Spatial part of the boost ``x ⊕ y`` (see ``_addition``), without the time slot.

    Proper velocity calls this on lifted points, because its coordinates are the spatial part.
    """
    sqrt_c = jnp.sqrt(c)
    x_s_D, y_s_D = x_A[1:], y_A[1:]
    gamma = sqrt_c * x_A[0]  # Lorentz factor cosh(√c·d₀(x)) ≥ 1

    xy = jnp.dot(x_s_D, y_s_D, precision=MATMUL_PRECISION)
    # 1 + gamma ≥ 2 on the upper sheet — a sum of positives, so no floor.
    return sqrt_c * y_A[0] * x_s_D + y_s_D + (c * xy / (1.0 + gamma)) * x_s_D


# Scaled spatial radius √c·‖x_s‖ at or below which a point counts as near the origin, where the maps switch
# from the polar frame to a Cartesian or displacement form.
_NEAR_ORIGIN = 1e-1


def _gyro_difference_spatial(
    x_A: Float[Array, "dim_plus_1"], y_A: Float[Array, "dim_plus_1"], c: ScalarCurvature, close_pairs: bool = False
) -> Float[Array, "dim"]:
    """Spatial part of ``(⊖x) ⊕ y`` (see ``_gyro_difference``), without the time slot.

    Near the origin (either scaled spatial radius at most ``_NEAR_ORIGIN``) it takes the inverse boost in
    the Cartesian chart, elsewhere the polar frame. Proper velocity calls this on lifted points.
    ``close_pairs`` (static) adds the coordinate-difference branch described in ``_gyro_difference``.
    """
    frame = _polar_frame(x_A, y_A, c)
    # near_sel, not pair_near: an overflowed x₀ = inf in `_addition_spatial` divides by 1 + inf and
    # returns a finite point; the polar frame propagates it.
    use_cartesian = frame.near_sel
    origin_A = _create_origin(c, x_A.shape[0] - 1, dtype=x_A.dtype)
    # Keep the unused ambient calculation finite for reverse mode at large radii.
    cart_x_A = jnp.where(use_cartesian, x_A, origin_A)
    cart_y_A = jnp.where(use_cartesian, y_A, origin_A)
    cartesian_s_D = _addition_spatial(cart_x_A.at[1:].multiply(-1), cart_y_A, c)

    s_cos_phi, perp_y_D = _logmap_direction(frame)
    radial_far = (-2.0 / frame.sqrt_c) * frame.cosh_half * s_cos_phi
    # x_dir_D is x̂ wherever the frame arm is selected (a far pair).
    if not close_pairs:
        frame_s_D = radial_far * frame.x_dir_D + perp_y_D
    else:
        # Close pairs (S <= 0.5): both parts from d = y_s - x_s (see the docstring of `_gyro_difference`).
        # S² is zero where unselected; √c·x₀ >= 1 on the sheet, so the divisor needs no floor.
        close_pair = frame.sinh_half <= 0.5
        s_sq_close = _sq_where(frame.sinh_half_sq, close_pair & ~use_cartesian)
        diff_D = y_A[1:] - x_A[1:]
        diff_radial = jnp.dot(diff_D, frame.x_dir_D, precision=MATMUL_PRECISION)
        perp_close_D = diff_D - diff_radial * frame.x_dir_D
        radial_close = (diff_radial - (2.0 * s_sq_close) * frame.r_x_dir) / (frame.sqrt_c * frame.x_time)

        # A pair whose two unit directions are bitwise equal (chord² == 0) keeps `perp_y_D`, which is exactly
        # zero there; d - <d, x̂>·x̂ would leave eps·|d| of the cancelled radial part across x̂.
        perp_D = jnp.where(close_pair & (frame.chord_sq > 0), perp_close_D, perp_y_D)
        radial = jnp.where(close_pair, radial_close, radial_far)
        # Whatever of `perp_D` lies along x̂ is rounding, not signal (~eps·r_y in the unit-vector form):
        # measure it and take it out of the radial coefficient.
        residue = jnp.dot(perp_D, frame.x_dir_D, precision=MATMUL_PRECISION)
        frame_s_D = perp_D + (radial - residue) * frame.x_dir_D
    return jnp.where(use_cartesian, cartesian_s_D, frame_s_D)


def _gyro_difference(
    x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature, close_pairs: bool = False
) -> Float[Array, "dim_plus_1"]:
    """Gyro-difference ``(⊖x) ⊕ y`` of ``_addition``, without the ambient cancellation.

    The inverse transvection carrying ``x`` to the origin realizes parallel transport along the geodesic
    ``x → 0``, so ``(⊖x) ⊕ y = Exp_0(PT_{x→0}(Log_x(y)))``. In the polar frame (``S = sinh(θ/2)``,
    ``C = cosh(θ/2)``, ``θ = √c·d(x, y)``, the outputs of ``_logmap_direction``)::

        s = -(2/√c)·C·(S·cos φ)·x̂ + perp_y

    with the time coordinate rebuilt from ``s``; ``y = x`` gives the origin exactly. The boost
    ``addition(scalar_mul(-1, x), y)`` forms this ``O(1)`` result from three ``O(e^{2a})`` terms, with
    absolute error ``eps·cosh²(a)/√c`` however close the points are; this form is limited by the operands'
    own rounding. ``_addition`` keeps the boost, which is accurate when the result is as far out as ``x``.
    Near the origin (``_NEAR_ORIGIN``) the inverse boost in the Cartesian chart is used, for its derivatives.

    ``close_pairs=True`` (static; set by ``wrapped_normal_hyperboloid.log_prob``) reads a close pair
    (``S <= 0.5``) off ``d = y_s - x_s``, ``s = (d - ⟨d, x̂⟩·x̂) + (⟨d, x̂⟩ - 2·S²·r_x)/(√c·x₀)·x̂``, which rounds
    at ``eps·‖d‖`` instead of ``eps·r_y``. It is off by default because the gyro batch norm layers stack this
    primitive and the branch costs time there.

    Args:
        x: Hyperboloid point, shape (dim+1,) — the point subtracted
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
        close_pairs: Static flag for the coordinate-difference branch of close pairs

    References:
        Chen et al. "Riemannian batch normalization: A gyro approach." arXiv:2509.07115v2, 2025, Eq. (26).
        Shi et al. "Intrinsic Lorentz Neural Network." ICLR 2026, Eq. (1).
    """
    res_s_D = _gyro_difference_spatial(x, y, c, close_pairs)
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    return jnp.concatenate([_time_slot(res_s_D, inv_c)[None], res_s_D])


def _scalar_mul(r: float | Float[Array, ""], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Scalar multiplication r ⊗ x on hyperboloid (Ganea et al. 2018).

    Args:
        r: Scalar factor
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    # r ⊗ x = exp_0(r · log_0(x)), Shi et al. 2026, Eq. 2. Do not normalize and rescale `log_0(x)`: a floor on
    # its norm scales points near the origin by the wrong factor.
    v = _logmap_0(x, c)
    res = _expmap_0(r * v, c)
    return res


def _divisor_floor(dtype) -> float:
    """Smallest rescaling divisor of the frame's reductions (``_frame_divisor_floor``)."""
    return _frame_divisor_floor(dtype)


def _scaled_sq(v_D: Float[Array, "dim"]) -> tuple[Float[Array, ""], Float[Array, "dim"], Float[Array, ""]]:
    """``(lo, u_D, sq)`` with ``u_D = v/lo``, ``sq = sum(u_D**2)`` and ``lo`` a constant power of two near ``max|v|``.

    ``safe_norm``'s rescaled reduction with the divisor floored at ``_divisor_floor``. The norm is
    ``lo*sqrt(sq)``; the polynomial ``sum(v**2)`` is ``(sq*lo)*lo``, which has the right second derivative at
    the zero vector, where the square of a norm has a zero one. ``lo`` is a constant for autodiff, and ``sq`` is
    reduced beside the max in one read of ``v`` on GPU (``_max_and_sq_over_pow2``).
    """
    _, lo, sq = _max_and_sq_over_pow2(True, v_D)
    return lo, v_D / lo, sq


def _half_angle_scalars(
    half_lo: Float[Array, ""], half_sq: Float[Array, ""]
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """``(S, S rescaled, S², C)`` from ``S² = half_sq·half_lo²``, ``half_lo`` a constant power of two near ``S``.

    ``S = half_lo·√half_sq`` through a double ``where``: zero value and zero derivative where ``half_sq`` is 0
    or subnormal. ``S² = (half_sq·half_lo)·half_lo`` is the polynomial. ``C = hi·√(half_sq·(half_lo/hi)² +
    1/hi²)``, ``hi = max(half_lo, 1)``, is ``√(1 + S²)`` without ever taking ``√0``.

    The rescaled ``S`` takes its root of ``half_sq/k²`` in ``[1, 4)`` with ``k`` a power of two, so it equals
    ``S`` with all derivatives, but its second derivative stays finite at a tiny ``half_sq`` where ``S``'s
    overflows. The closed-form ``arcsinh(S)`` arms read it, because an unselected arm multiplies that overflow
    by a zero cotangent and gives a NaN Hessian.
    """
    dtype = half_sq.dtype
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    root_floor = jnp.asarray(2.0 ** (jnp.finfo(dtype).minexp // 2), dtype=dtype)  # √(smallest normal)
    # A coincident pair, or a subnormal `half_sq` (False on NaN). XLA:CPU flushes subnormal results to 0, XLA:GPU keeps
    # them, and the root's second derivative at a subnormal overflows; below the smallest normal both backends give 0.
    is_zero = half_sq < jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    safe_sq = jnp.where(is_zero, one, half_sq)
    sinh_half = jnp.where(is_zero, zero, half_lo * jnp.sqrt(safe_sq))
    root_k = jnp.maximum(_pow2_divisor(jax.lax.stop_gradient(jnp.sqrt(safe_sq))), root_floor)
    sinh_half_rescaled = jnp.where(is_zero, zero, (half_lo * root_k) * jnp.sqrt(safe_sq / (root_k * root_k)))
    sinh_half_sq = (half_sq * half_lo) * half_lo
    half_hi = jnp.maximum(half_lo, one)
    cosh_half = half_hi * jnp.sqrt(half_sq * (half_lo / half_hi) ** 2 + (one / half_hi) ** 2)
    return sinh_half, sinh_half_rescaled, sinh_half_sq, cosh_half


class _HalfAngle(NamedTuple):
    """``S = sinh(θ/2)`` and ``C = cosh(θ/2)``, ``θ = √c·d(x, y)``, of a hyperboloid point pair (see ``_half_angle``).

    Read by the distances and the displacement arm of ``_logmap_impl``.
    """

    sqrt_c: Float[Array, ""]
    half_lo: Float[Array, ""]  # constant power of two near S
    half_sq: Float[Array, ""]  # S²/half_lo², a polynomial in the coordinates and the per-pair scalars
    sinh_half_sq: Float[Array, ""]  # S² = (half_sq·half_lo)·half_lo
    sinh_half: Float[Array, ""]  # S; zero value and zero derivative at a coincident pair
    sinh_half_rescaled: Float[Array, ""]  # S, with a second derivative that stays finite at a tiny S
    cosh_half: Float[Array, ""]  # C = sqrt(1 + S²), smooth on every pair


def _half_angle(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> _HalfAngle:
    """``S = sinh(θ/2)``, ``θ = √c·d(x, y)``, of the pair ``(x, y)`` in one form for every pair, ``S²`` a polynomial.

    On the sheet::

        S² = g² + k²·‖w‖²,   g = (x₀ - y₀)/(2·√x₀·√y₀),   k = √c·√x₀·√y₀/2,   w = x_s/x₀ - y_s/y₀

    with ``w`` the scaled Beltrami-Klein chord: the chord formula of the distance. Both terms are non-negative
    and none is a root of a norm, so ``S²`` is analytic at the origin, at a coincident pair and on every ray.
    Invariants:

    * ``x₀`` is rebuilt from ``x_s``, so the gradient in a stored time coordinate is 0; the stored one is
      read only so that a non-finite one gives a non-finite ``S``.
    * The gap is ``1/x₀ - 1/y₀ = t_y - t_x`` from the sums of squares, through
      ``x₀ - y₀ = (r_x² - r_y²)/(x₀ + y₀)``, never a difference of time coordinates.
    * Each quotient ends in a division: a product with a reciprocal would be contracted into an FMA,
      breaking ``w(y, x) == -w(x, y)``. A coincident pair gives ``S = 0`` exactly.

    A close pair is resolved to the stored points' own rounding while the entries of ``v = K·w`` stay above about
    1.1e-19 (float32; 1.5e-154 float64), the root of the smallest normal number. ``K`` is the power of two at or below
    ``k``, at least 1, so ``‖v‖`` is within a factor 2 of the chord's term ``k·‖w‖`` of ``S``: the floor is a distance
    of about ``2e-19/√c`` along one axis, up to ``√d`` times that for a difference spread over ``d`` coordinates. Below
    it the squares are subnormal. On CPU, which flushes subnormal results to 0, the chord's term is then lost and ``S``
    keeps only the gap term; against a point at the origin ``S`` is 0 with every derivative 0, as at a coincident pair.
    A GPU keeps them: down to about 3e-23 (2e-162 float64) the value loses accuracy gradually, and the Hessian overflows
    under ``jax.hessian`` and reverse over reverse, while ``jacfwd(jacfwd)`` stays finite. ``K`` is capped at 2^60
    (float32; 2^508 float64), so the sum stays finite for every pair of stored points. The cap binds only when the two
    scaled radii add up to more than about 87.3. There a chord entry below about 1e-37 has a subnormal square: CPU drops
    it, and a GPU keeps it inexactly, with a gradient that can overflow. Such a pair is far closer than the rounding of
    points stored that far out in a generic direction; only a point with a small coordinate stored exactly can get
    there. At small curvature the spatial rescaling also accounts for the time coordinate at the origin,
    so a tiny spatial entry does not overflow the rescaled squared time.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    dtype = x.dtype
    sg = jax.lax.stop_gradient
    c = jnp.asarray(c, dtype=dtype)
    sqrt_c = jnp.sqrt(c)
    one = jnp.ones((), dtype=dtype)
    x_time, y_time = x[0], y[0]

    # u = x_s/lo, sq = ‖u‖², a = lo/x₀ with x₀ = √(1/c + ‖x_s‖²) rebuilt from sq. Not `rsqrt`: its derivative forms
    # rsqrt(z)/z, subnormal in float32 near the origin (a ≈ √c·lo, lo down to 2^-42).
    # Keep the rescale: with lo = 1 the cotangent of x0 = lo/a is O(x₀³), which overflows float32 in the gradient of
    # `lorentzian_sqdist` from scaled radius 30 (c = 1), and proper velocity loses its distances past radius 45.
    # For small c, 1/(c·lo²) can overflow even with finite time and well-resolved distance.
    # Require sqrt(c)·lo >= floor as well as lo >= floor. Rounding sqrt(c) down to a power of
    # two makes the scale conversion exact in the normal range and independent of autodiff.
    floor = jnp.asarray(_divisor_floor(dtype), dtype=dtype)
    min_lo = floor / jnp.minimum(one, _pow2_divisor(sg(sqrt_c)))

    def spatial_terms(v_D):
        _, old_lo, sq = _max_and_sq_over_pow2(True, v_D)
        lo = jnp.maximum(old_lo, min_lo)
        ratio = old_lo / lo
        return lo, v_D / lo, (sq * ratio) * ratio

    lo_x, u_x_D, sq_x = spatial_terms(x[1:])
    lo_y, u_y_D, sq_y = spatial_terms(y[1:])
    inv_c = one / c
    root_x = jnp.sqrt(sq_x + inv_c / (lo_x * lo_x))  # x₀/lo
    root_y = jnp.sqrt(sq_y + inv_c / (lo_y * lo_y))
    a_x, a_y = one / root_x, one / root_y
    x0, y0 = lo_x / a_x, lo_y / a_y
    inv_x0, inv_y0 = a_x / lo_x, a_y / lo_y

    # δ = 1/x₀ - 1/y₀ from the sums of squares. Each term ends in a division, not a product (no FMA residue at x = y).
    t_x = ((sq_x * a_x * a_x) * inv_y0) / (one + y0 * inv_x0)
    t_y = ((sq_y * a_y * a_y) * inv_x0) / (one + x0 * inv_y0)
    inv_gap = t_y - t_x

    # w = x_s/x₀ - y_s/y₀. Each quotient ends in a division, not a product: an FMA would break w(y, x) == -w(x, y).
    klein_x_D = u_x_D / root_x
    klein_y_D = u_y_D / root_y
    w_D = klein_x_D - klein_y_D

    # A coincident pair (bitwise-equal spatial parts) gets the gap and the chord exactly 0 in value, their derivatives
    # unchanged (`v - sg(v)`). XLA:GPU lowers the same per-point expression differently by kernel context (an
    # in-kernel `1/sqrt` becomes `rsqrt`, a loaded root is divided), so the two operands' chains need not agree there.
    same = jnp.all(x[1:] == y[1:])  # False on NaN
    inv_gap = jnp.where(same, inv_gap - sg(inv_gap), inv_gap)
    w_D = jnp.where(same, w_D - sg(w_D), w_D)

    # S² = g² + k²·‖w‖², rescaled by the constant power of two `half_lo` near S. The gap's sign is not used.
    root = jnp.sqrt(x0) * jnp.sqrt(y0)
    loud = jnp.where(x_time < y_time, jnp.inf, jnp.where(x_time > y_time, -jnp.inf, jnp.nan))
    gap = jnp.where(jnp.isfinite(x_time) & jnp.isfinite(y_time), (0.5 * root) * inv_gap, loud)
    k = (0.5 * sqrt_c) * root

    # k²·‖w‖²/half_lo² = (k/P)²·‖v‖²·(E/half_lo)², with P the power of two at or below k (at least 1), v = K·w, K =
    # min(P, k_cap) and E = P/K. k/P is in [1/2, 2), and below the cap (E = 1) ‖v‖ is of the order of S, so a far pair's
    # small chord (w ≈ d/x₀) does not underflow and every cotangent is S²'s times O(1). Do not multiply an unnormalized
    # ‖v‖² or ‖w‖² by (k/half_lo)², and do not move E into k/P: a factor above O(1) multiplies S²'s cotangent and
    # overflows it in float32 (`logmap`'s gradient from radius 31, `lorentzian_sqdist`'s for a partner at radius 60 to
    # 80), and it shrinks the chord's term below the smallest normal number for near-collinear far pairs. The cap (2^60
    # float32) keeps the sum below 2^124, since ‖w‖ < 2. Without it the sum overflows to inf, for pairs whose distance
    # is finite, only above c = 1: a point's ceiling is a = 45.05 + ½·ln c, so at c = 1 two stored points add up to at
    # most about 90, where nothing overflows, while at c = 10 two points at 45.9 overflow. It binds once the two scaled
    # radii add up to about 87.3, at any c. There the sum's
    # cotangent is S²'s times E²: for `dist`, about E²/(√c·S²), which keeps it a normal number (CPU flushes a subnormal
    # one to 0, and the gradient with it); for a large cotangent of S² (`logmap`, `sqdist`) it overflows at a coincident
    # pair from scaled radius about 58, and 2·v·inf with v = 0 makes the gradient NaN. P, K, E and half_lo are exact
    # powers of two, so value and derivatives are those of the per-pair rescale to max|w| (`_scaled_sq`), without its
    # max reduction, a large share of the cost of a pairwise distance matrix. The sum underflows below S of about 1e-19
    # (see the docstring). half_lo is capped at the largest power of two whose square is finite (2^63 float32): under
    # `jit` XLA rewrites a division `(sq_v/half_lo)/half_lo` into `sq_v/(half_lo·half_lo)`, and a square that overflows
    # silently zeroes the chord's term.
    pow2_k = jnp.maximum(_pow2_divisor(sg(k)), one)
    k_cap = jnp.asarray(2.0 ** ((jnp.finfo(dtype).maxexp - 8) // 2), dtype=dtype)
    scale = jnp.minimum(pow2_k, k_cap)  # K
    excess = pow2_k / scale  # power of two, 1 below the cap
    sq_v = jnp.sum((scale * w_D) ** 2, axis=-1)
    k_rest = k / pow2_k  # in [1/2, 2)
    q_est = sg(k_rest * (excess * jnp.sqrt(sq_v)))
    ceil = jnp.asarray(2.0 ** ((jnp.finfo(dtype).maxexp - 1) // 2), dtype=dtype)
    half_lo = jnp.minimum(jnp.maximum(_pow2_divisor(jnp.maximum(q_est, jnp.abs(sg(gap)))), floor), ceil)
    ratio = excess / half_lo  # power of two
    half_sq = (gap / half_lo) ** 2 + (k_rest * ((sq_v * ratio) * ratio)) * k_rest

    sinh_half, sinh_half_rescaled, sinh_half_sq, cosh_half = _half_angle_scalars(half_lo, half_sq)
    return _HalfAngle(
        sqrt_c=sqrt_c,
        half_lo=half_lo,
        half_sq=half_sq,
        sinh_half_sq=sinh_half_sq,
        sinh_half=sinh_half,
        sinh_half_rescaled=sinh_half_rescaled,
        cosh_half=cosh_half,
    )


class _PolarFrame(NamedTuple):
    """Polar decomposition of a hyperboloid point pair (see ``_polar_frame``).

    Read by ``_logmap_direction``, the frame arm of ``_logmap_impl``, ``_gyro_difference_spatial`` and
    ``_ptransp_spatial``.

    Dimension key:
        D: spatial dim
    """

    sqrt_c: Float[Array, ""]
    # --- per point
    x_time: Float[Array, ""]  # x₀ = cosh(a)/√c, the stored time coordinate
    sinh_half_gap: Float[Array, ""]  # P = sinh((a - b)/2); ±inf or NaN for an overflowed time coordinate
    # --- regions
    pair_near: Array  # either scaled spatial radius at most _NEAR_ORIGIN
    near_sel: Array  # pair_near and no overflowed time coordinate: every reader takes another form
    # --- the unit vectors and their chord; divisor 1 for a near point where near_sel
    x_dir_D: Float[Array, "dim"]  # x_s / r_x_dir
    y_dir_D: Float[Array, "dim"]
    w_D: Float[Array, "dim"]  # x̂ - ŷ
    r_x_dir: Float[Array, ""]  # r_x, or 1 where near_sel and x is near the origin
    r_y_dir: Float[Array, ""]
    q_scale: Float[Array, ""]  # k = √c·√r_x·√r_y/2
    chord_sq: Float[Array, ""]  # ‖x̂ - ŷ‖² as a sum of squares
    # --- S = sinh(θ/2) and C = cosh(θ/2), θ = √c·d(x, y)
    sinh_half_sq: Float[Array, ""]  # S², a polynomial in the chord and P
    sinh_half: Float[Array, ""]  # S; zero value and zero derivative at a coincident pair
    sinh_half_rescaled: Float[Array, ""]  # S, with a second derivative that stays finite at a tiny S
    cosh_half: Float[Array, ""]  # C = sqrt(1 + S²), smooth on every pair


def _polar_frame(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> _PolarFrame:
    """Polar decomposition of the pair ``(x, y)``: radial gap, unit directions, chord, ``S`` and ``C``.

    Dimension key:
        D: spatial dim

    With ``a``, ``b`` the scaled radii, ``θ = √c·d(x, y)``, ``S = sinh(θ/2)``, ``P = sinh((a - b)/2)`` and
    ``x̂ = x_s/r_x``, the hyperbolic haversine::

        S² = P² + k²·‖x̂ - ŷ‖²,      k = √c·√r_x·√r_y/2

    replaces ``cosh θ = -c⟨x, y⟩_L``, which loses every digit once ``a + b - θ`` exceeds ``ln(1/eps)``. The
    squared chord is a sum of squares, never the square of a norm (zero Hessian at the zero vector).
    Invariants:

    * ``P = ½·(u_x - u_y)/(√u_x·√u_y)``, ``u_x = x₀ + r_x``, with separate roots: ``u_x·u_y`` overflows float32
      once ``a + b > 88.72``.
    * ``u_x - u_y = (r_x - r_y)·(1 + (r_x + r_y)/(x₀ + y₀))``, from the radii, not the stored time
      coordinates; bitwise antisymmetric in ``x`` and ``y``.
    * An overflowed time coordinate gives ``P = ±inf`` (one point) or NaN (both). Nothing is floored, so a
      lower-sheet point (``u < 0``) gives NaN.
    * A pair with a point near the origin (``near_sel``) takes another form in every reader. That point's
      radius is replaced by the divisor 1, so derivatives through the unselected arm stay finite.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    dtype = x.dtype
    c = jnp.asarray(c, dtype=dtype)
    sqrt_c = jnp.sqrt(c)
    x_time, y_time = x[0], y[0]
    x_s_D, y_s_D = x[1:], y[1:]
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    # A point with `sq` below floor**1.5 is near the origin at every finite c; its radius feeds only unselected scalars.
    tiny_sq = _divisor_floor(dtype) ** 1.5

    def radius(v_s_D):
        lo, _, sq = _scaled_sq(v_s_D)
        # The double `where` tests `sq` itself, which underflows before the vector is zero. Below `tiny_sq` the root
        # reads `sq` through `stop_gradient`: the second derivative of `sqrt(sq)` overflows there and becomes NaN.
        zero_sq = sq == 0.0
        safe_sq = jnp.where(zero_sq, one, sq)
        r = jnp.where(zero_sq, zero, lo * jnp.sqrt(jnp.where(sq < tiny_sq, jax.lax.stop_gradient(safe_sq), safe_sq)))
        near = sqrt_c * r <= _NEAR_ORIGIN  # False on NaN
        return r, near

    r_x, x_near = radius(x_s_D)
    r_y, y_near = radius(y_s_D)
    pair_near = x_near | y_near

    # --- radial gap, on the stored time coordinates -------------------------------------------------------
    # No floors: u and x₀ + y₀ are at least 1/√c on the sheet, and a lower-sheet x₀ must give NaN, not a finite gap.
    u_x = x_time + r_x
    u_y = y_time + r_y
    u_gap = (r_x - r_y) * (1.0 + (r_x + r_y) / (x_time + y_time))
    overflowed = jnp.isinf(u_x) | jnp.isinf(u_y)
    sinh_half_gap = jnp.where(
        overflowed,
        jnp.where(u_x > u_y, jnp.inf, jnp.where(u_x < u_y, -jnp.inf, jnp.nan)),
        0.5 * u_gap / (jnp.sqrt(u_x) * jnp.sqrt(u_y)),
    )

    # --- unit vectors and chord; divisor 1 in a pair that every reader takes elsewhere ------------------------
    near_sel = pair_near & ~overflowed
    # Divisor 1 only for the point near the origin: a far partner keeps its own radius, or its unselected products
    # reach ‖y_s‖³ and overflow float32 past scaled radius 30 (a NaN gradient through the select).
    # Only this select keeps a zero radius out of the divisor: r < MIN_NORM implies the point is near the origin,
    # and the pair escapes it only when a time coordinate overflowed, whose output is inf or NaN anyway.
    r_x_dir = jnp.where(near_sel & x_near, one, r_x)
    r_y_dir = jnp.where(near_sel & y_near, one, r_y)
    q_scale = (0.5 * sqrt_c) * (jnp.sqrt(r_x_dir) * jnp.sqrt(r_y_dir))
    x_dir_D = x_s_D / r_x_dir
    y_dir_D = y_s_D / r_y_dir
    w_D = x_dir_D - y_dir_D
    lo, _, sq_w = _scaled_sq(w_D)
    chord_sq = (sq_w * lo) * lo  # unit vectors: between 0 and 4

    # S² = P² + k²·‖w‖², rescaled by the constant power of two `half_lo` near S
    floor = jnp.asarray(_divisor_floor(dtype), dtype=dtype)
    q_est = jax.lax.stop_gradient(q_scale * jnp.sqrt(chord_sq))
    half_lo = jnp.maximum(_pow2_divisor(jnp.maximum(q_est, jnp.abs(jax.lax.stop_gradient(sinh_half_gap)))), floor)
    half_sq = (sinh_half_gap / half_lo) ** 2 + ((q_scale / half_lo) * chord_sq) * (q_scale / half_lo)
    sinh_half, sinh_half_rescaled, sinh_half_sq, cosh_half = _half_angle_scalars(half_lo, half_sq)

    return _PolarFrame(
        sqrt_c=sqrt_c,
        x_time=x_time,
        sinh_half_gap=sinh_half_gap,
        pair_near=pair_near,
        near_sel=near_sel,
        x_dir_D=x_dir_D,
        y_dir_D=y_dir_D,
        w_D=w_D,
        r_x_dir=r_x_dir,
        r_y_dir=r_y_dir,
        q_scale=q_scale,
        chord_sq=chord_sq,
        sinh_half_sq=sinh_half_sq,
        sinh_half=sinh_half,
        sinh_half_rescaled=sinh_half_rescaled,
        cosh_half=cosh_half,
    )


def _sq_where(s_sq: Float[Array, ""], selected: Array) -> Float[Array, ""]:
    """The polynomial ``S²`` where ``selected``, the constant 0 elsewhere (an overflowed value stays out)."""
    return jnp.where(selected, s_sq, jnp.zeros_like(s_sq))


# Distance implementations
def _dist_stable(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic distance ``d = 2·arcsinh(S)/√c`` with ``S = sinh(θ/2)`` of ``_half_angle``.

    No ``acosh`` and no domain clamp: ``arcsinh`` is exact near 0, where an ``acosh(1 + 10·eps)`` clamp
    cannot represent distances below ~1.5e-3 in float32. At a coincident pair ``S = 0`` exactly, so the
    value, gradient and Hessian are 0 (``d`` has a cone there). Hence ``dist(x, y)**2`` has Hessian 0 at
    ``y = x``; second derivatives of a squared distance need ``_dist_squared``.
    """
    half = _half_angle(x, y, c)
    return 2.0 * asinh(half.sinh_half) / half.sqrt_c


def _dist_stable_smoothened(
    x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, ""]:
    """``_dist_stable`` with a strictly positive floor: ``S`` becomes ``√(S² + ε²)``, ``ε = 10·eps``.

    The floor ``2·arcsinh(ε)/√c`` keeps the gradient defined at a coincident pair; in quadrature the
    perturbation is ``O(ε²/S)``. ``ε`` is rescaled by the power of two ``half_lo`` that already scales ``S²``;
    ``half_lo`` is at least ``_divisor_floor``, so ``(ε/half_lo)²`` cannot overflow, and where it underflows ``S``
    dominates.
    Do not use a softplus floor: its ``log(2)/beta`` remainder shifts every distance by ~0.028.
    """
    half = _half_angle(x, y, c)
    eps = jnp.asarray(10.0 * float(jnp.finfo(x.dtype).eps), dtype=x.dtype)
    sinh_half_floored = half.half_lo * jnp.sqrt(half.half_sq + (eps / half.half_lo) ** 2)
    return 2.0 * asinh(sinh_half_floored) / half.sqrt_c


def _validate_smoothed(smoothed: bool) -> bool:
    """Check that ``smoothed`` is a static Python bool (a traced value or int raises)."""
    if not isinstance(smoothed, bool):
        raise TypeError(f"smoothed must be a Python bool (static under jit), got {type(smoothed).__name__}")
    return smoothed


def _dist(
    x: Float[Array, "dim_plus_1"],
    y: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
    smoothed: bool = False,
) -> Float[Array, ""]:
    """Geodesic distance between hyperboloid points (Nickel & Kiela 2017).

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
        smoothed: Static Python bool. ``True`` selects ``_dist_stable_smoothened`` (a strictly
            positive floor), ``False`` ``_dist_stable``. A traced value raises at trace time.
    """
    if _validate_smoothed(smoothed):
        return _dist_stable_smoothened(x, y, c)
    return _dist_stable(x, y, c)


def _sqdist(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared Lorentzian distance ``d_L²(x, y) = -2/c - 2⟨x, y⟩_L`` (Law et al. 2019).

    Evaluated as ``4·S²/c`` with the polynomial ``S² = sinh²(θ/2)`` of ``_half_angle``; the literal form
    subtracts two terms of size ``e^(a+b)/(2c)`` and loses every digit for far, close pairs. The result is
    non-negative by construction, exactly 0 at ``x == y``, with the right Hessian there. It is
    ``(2/c)(cosh(√c·d) - 1)``, monotone in the geodesic distance but not its square (``_dist_squared``) and
    not a metric.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    # d_L² = ||x - y||²_L = (4/c)·sinh²(θ/2). Non-negative by construction — no clip needed.
    half = _half_angle(x, y, c)
    return 4.0 * half.sinh_half_sq / jnp.asarray(c, dtype=x.dtype)


def _dist_squared(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared geodesic distance ``d(x, y)² = (4/c)·arcsinh(S)²``, ``S = sinh(θ/2)`` of ``_half_angle``.

    ``d²`` has Hessian twice the metric at a coincident pair, which no autodiff of ``dist**2`` can return.
    Below the series seam (``S² < 1/16``) it is ``S²·asinhc(S)²`` with the polynomial ``S²`` and the
    Maclaurin series of ``arcsinh(S)/S``, so the value is exactly 0 at ``x == y`` and every derivative is
    right. Above the seam it is ``arcsinh(S)²``, because ``S²`` leaves the float32 range before ``d²`` does.
    A double ``where`` feeds the unselected arm a safe argument. ``4/c`` is applied last, since ``(4/c)·S²``
    alone overflows float32 where ``d²`` is about 7,900 (``θ = 88.7`` at ``c = 1``).

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    half = _half_angle(x, y, c)
    return _dist_squared_tail(half.half_lo, half.half_sq, jnp.asarray(c, dtype=x.dtype))


@functools.partial(jax.checkpoint, prevent_cse=False)
def _dist_squared_tail(half_lo: Float[Array, ""], half_sq: Float[Array, ""], c: Float[Array, ""]) -> Float[Array, ""]:
    """The scalar part of ``_dist_squared`` from ``(half_lo, half_sq, c)``, recomputed in the backward pass.

    The checkpoint saves only the three inputs instead of about 30 per-pair intermediates, which matters
    for gradients through a ``lax.scan``. ``prevent_cse`` is off, so no ``optimization_barrier`` is added.
    """
    _, sinh_half_rescaled, s_sq, _ = _half_angle_scalars(half_lo, half_sq)
    series = _origin_series_mask(s_sq)  # False on NaN: a NaN pair takes the closed form and stays NaN
    zero = jnp.zeros_like(s_sq)
    s_sq_near = jnp.where(series, s_sq, zero)
    ratio = _arsinhc_series(s_sq_near)  # its argument is below the seam
    near = (s_sq_near * ratio) * ratio
    far = asinh(jnp.where(series, jnp.ones_like(s_sq), sinh_half_rescaled)) ** 2
    return (4.0 / c) * jnp.where(series, near, far)


# Distance from origin implementations
def _dist_0_stable(x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Geodesic radius read off the spatial part: ``d₀ = arcsinh(√c·‖x_s‖)/√c``.

    On the sheet this equals ``acosh(√c·x₀)``, but ``x₀ ≈ (1 + c·d²/2)/√c`` stores ``d`` only to
    ``sqrt(eps)`` resolution near the origin; do not restore the ``acosh`` form. ``arcsinh`` needs no
    clamp and has derivative at most 1; ``_norm`` gives an exact zero value and VJP at the origin. An
    off-sheet input gets the radius of its ``_proj`` projection.
    """
    sqrt_c = jnp.sqrt(c)
    # `safe_sqrt` inside `_norm`: x_s is exactly zero at the origin. Past a float32 coordinate of
    # 1.8e19 the sum overflows and `arcsinh(inf) = inf` is returned, the intended signal.
    return asinh(sqrt_c * _norm(x[1:])) / sqrt_c


def _dist_0_stable_smoothened(x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """``_dist_0_stable`` with a strictly positive floor: the scaled radius becomes ``hypot(u, ε)``, ``ε = 20·eps``.

    The floor ``arcsinh(20·eps)/√c`` matches the pairwise ``2·arcsinh(10·eps)/√c`` to first order. Do not
    use a softplus floor: its ``log(2)/beta`` remainder adds a ``0.16632/√c`` floor under every point.
    """
    sqrt_c = jnp.sqrt(c)
    eps = 20.0 * float(jnp.finfo(x.dtype).eps)
    radius_floored = safe_hypot(sqrt_c * _norm(x[1:]), jnp.asarray(eps, dtype=x.dtype))
    return asinh(radius_floored) / sqrt_c


def _dist_0(x: Float[Array, "dim_plus_1"], c: ScalarCurvature, smoothed: bool = False) -> Float[Array, ""]:
    """Geodesic distance from the hyperboloid origin (Nickel & Kiela 2017).

    Both arms read the radius off the spatial part ``x_s`` and ignore ``x₀``, so a raw ``jax.grad`` has
    its support on ``x_s``; it differs from the gradient through ``x₀`` by a multiple of the constraint
    normal, so after ``_egrad2rgrad`` or ``_tangent_proj`` the Riemannian gradient is identical and
    optimizers are unaffected.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
        smoothed: Static Python bool; ``True`` selects ``_dist_0_stable_smoothened``.
    """
    if _validate_smoothed(smoothed):
        return _dist_0_stable_smoothened(x, c)
    return _dist_0_stable(x, c)


def _expmap_spatial(v_s_D: Float[Array, "dim"], x_A: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Spatial part of ``exp_x(v)``; ``_expmap`` adds the time slot, proper velocity returns this as is.

    ``cosh(θ)·x_s + sinhc(θ)·v_s``, ``θ = √c·‖v‖_x``, with ``_cosh_sqrt`` and ``_sinhc`` of the polynomial::

        θ² = c·‖u‖²                 if √c·r_x <= 0.1,   u = PT_{x→origin}(v) (_tangent_at_origin_cartesian)
           = c·‖perp‖² + τ²         otherwise,          v_s = rho·x̂ + perp,  τ = rho/x₀

    Nothing divides by ``‖v‖``, so every derivative is right at ``v = 0``. Both forms are sums of non-negative
    terms. The literal ``sqrt(⟨v, v⟩_L)`` subtracts two numbers of size ``(cosh(a)·‖v‖)²``: in float32 at
    ``c = 1``, on the unit radial tangent scaled to Riemannian norm 1e-3, it returns 8.457e-4 at ``a = 8`` and
    exactly 0 from ``a = 11`` on, where the map degenerates into ``x + v``. The sums of squares are plain
    ``_sqnorm``, since the rescaled norm loses the float32 second derivative below a norm of 1e-19.

    Args:
        v_s_D: Spatial part of a tangent vector at x, shape (dim,)
        x_A: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    c = jnp.asarray(c, dtype=x_A.dtype)
    sqrt_c = jnp.sqrt(c)
    x_time, x_s_D = x_A[0], x_A[1:]
    r_x = safe_norm(x_s_D)
    near_origin = sqrt_c * r_x <= _NEAR_ORIGIN

    # Radial/perpendicular split of the tangent (the spelling of `radial_perp_decomposition`).
    x_hat_D = x_s_D / floor_at(r_x, MIN_NORM)
    rho = jnp.dot(v_s_D, x_hat_D, precision=MATMUL_PRECISION)
    perp_D = v_s_D - rho * x_hat_D
    # tau = sqrt(c) * (intrinsic radial component): <v, e_out>_x = rho/(sqrt(c)*x0); x0 >= 1/sqrt(c) on the sheet.
    tau = rho / x_time
    perp_sq = _sqnorm(perp_D)

    # theta**2 = c*||v||_x**2 as a polynomial in v: split form away from the origin, and the Cartesian
    # transport to the origin near it (`_tangent_norm`'s two arms, squared instead of rooted).
    u_D = _tangent_at_origin_cartesian(v_s_D, x_A, c)
    u_sq = _sqnorm(u_D)
    theta_sq = jnp.where(near_origin, c * u_sq, c * perp_sq + tau * tau)

    cosh_theta = _cosh_sqrt(theta_sq)
    sinhc_theta = _sinhc(theta_sq)
    return cosh_theta * x_s_D + sinhc_theta * v_s_D


def _expmap(v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Exponential map ``exp_x(v) = cosh(θ)·x + sinhc(θ)·v`` with ``θ = √c·‖v‖_x`` (Ganea et al. 2018).

    The spatial part comes from ``_expmap_spatial`` and the time coordinate is rebuilt from it; ``v₀`` is
    never read. The Jacobian at ``x`` = origin, ``v = 0`` is the identity for every ``c``. The coordinate
    along the base point's ray still cancels for a long inward step, below the step's own conditioning
    except for inputs aligned with a coordinate axis.

    Args:
        v: Tangent vector at x, shape (dim+1,); the time slot is ignored
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    res_s_D = _expmap_spatial(v[1:], x, c)
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    return jnp.concatenate([_time_slot(res_s_D, inv_c)[None], res_s_D])


def _expmap_0(v: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Exponential map from the origin (Ganea et al. 2018).

    The time slot ``v₀`` is ignored, as in ``_expmap`` and ``_ptransp_0``: a tangent vector at the origin has
    ``v₀ = 0``, and its norm is that of the spatial part. Past a float32 tangent norm of 1.8e19 the result's time
    coordinate is ``inf``.

    Args:
        v: Tangent vector at origin in ambient representation, shape (dim+1,); the time slot is ignored
        c: Curvature (positive)
    """
    v_sqnorm = jnp.dot(v[1:], v[1:], precision=MATMUL_PRECISION)
    # sinh(z)/z as `_sinhc` of the polynomial z² = c·‖v_s‖², so every derivative in v and c is right at
    # v = 0; do not floor z instead. The closed form's `sqrt` gets 1 where the series is selected.
    z_sq = c * v_sqnorm
    z = jnp.sqrt(c) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq), jnp.ones_like(v_sqnorm), v_sqnorm))
    # Past a float32 norm of 1.8e19 the sum of squares overflows and sinh(z)/z would be 0, the origin. finfo.max
    # instead sends every nonzero component to inf and keeps zero ones at 0 (inf·0 would be NaN).
    ratio = jnp.where(jnp.isinf(v_sqnorm), jnp.finfo(v_sqnorm.dtype).max, _sinhc(z_sq, z))
    res_rest = ratio * v[1:]
    # Rebuild x0 from the already-reduced `v_sqnorm`: `ratio >= 1` sandwiches `ratio * v_sqnorm` between `v_sqnorm`
    # and `||res_rest||^2`, so neither factor overflows before `||res_rest||^2` itself does. Avoids re-reducing
    # `res_rest` inside `_proj`, which XLA:GPU lowers to a serial lane-0 loop inside `input_concatenate_fusion`.
    inv_c = jnp.asarray(1.0, dtype=res_rest.dtype) / jnp.asarray(c, dtype=res_rest.dtype)
    x0 = jnp.sqrt(inv_c + ratio * (ratio * v_sqnorm))
    return jnp.concatenate([x0[None], res_rest])


def _retraction(
    v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim_plus_1"]:
    """Retraction ``proj(x + v)``, a first-order approximation of the exponential map (Bécigneul & Ganea 2019).

    Args:
        v: Tangent vector at x, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    res = x + v
    res = _proj(res, c)
    return res


def _asinhc(s: Float[Array, "..."]) -> Float[Array, "..."]:
    """``arcsinh(S)/S``, smooth and even, with value 1 and slope 0 at ``S = 0``.

    Evaluating the ratio as one function removes the ``1/S`` denominators of the geodesic-frame
    primitives, so value and derivative are right at ``S = 0`` without a floor. It is ``_arsinhc`` of
    ``S²`` with the root ``S`` itself (``arcsinh(S)/S`` is even, so a negative ``S`` gives the same value):
    the Maclaurin series below ``S² = 1/16``, with enough terms for ``eps/4`` in value, first and second
    derivative, and ``asinh(S)/S`` above it. Do not truncate the series to a fixed short length: three terms
    below a seam at 0.118 left float32 derivative errors of order 1e-4.

    Args:
        s: ``S = sinh(θ/2)``, any shape
    """
    return _arsinhc(s * s, s)


def _logmap_direction(frame: _PolarFrame) -> tuple[Float[Array, ""], Float[Array, "dim"]]:
    """``(S·cos φ, perp_y)``: the unnormalized direction of the geodesic from ``x`` toward ``y``, for a far pair.

    Dimension key:
        D: spatial dim

    ``φ`` is the angle of the geodesic to the inward radial direction at ``x``, ``ψ`` the angle between ``x̂``
    and ``ŷ``. ``S·cos φ = P·(hypot(1, P)/C) + ((k/C)·‖x̂ - ŷ‖²)·k·(x₀/r_x)`` forms each ratio before its
    product, so no factor exceeds the result's scale. ``perp_y = y_s - ⟨x̂, y_s⟩·x̂``, and by the law of sines
    ``sin φ·n̂ = (√c/(2·S·C))·perp_y``; each consumer's prefactor cancels the remaining ``S``.

    Do not normalize ``perp_y``: a normalized direction has an arbitrary derivative on a pair on one ray.
    It is spelled as ``ŷ - cos ψ·x̂ = (‖x̂ + ŷ‖²/4)·(ŷ - x̂) + (‖x̂ - ŷ‖²/4)·(x̂ + ŷ)``, a non-negative combination
    of orthogonal vectors with squared norms as sums of squares, so it cannot cancel and its Hessian is
    right on the rays.

    Args:
        frame: The shared ``_polar_frame`` decomposition of the pair ``(x, y)``
    """
    cos_phi_gap = safe_hypot(jnp.ones_like(frame.sinh_half_gap), frame.sinh_half_gap) / frame.cosh_half
    # q²/C as ((k/C)·chord²)·k: k/C <= 1/chord, so no factor exceeds the result's own scale.
    q_sq_over_cosh = ((frame.q_scale / frame.cosh_half) * frame.chord_sq) * frame.q_scale
    s_cos_phi = frame.sinh_half_gap * cos_phi_gap + q_sq_over_cosh * (frame.x_time / frame.r_x_dir)
    sum_D = frame.x_dir_D + frame.y_dir_D
    csum_sq = _sqnorm(sum_D)  # ‖x̂ + ŷ‖² as a plain sum of squares
    # w = x̂ - ŷ, so -(csum²/4)·w = (csum²/4)·(ŷ - x̂)
    perp_y_D = frame.r_y_dir * ((0.25 * frame.chord_sq) * sum_D - (0.25 * csum_sq) * frame.w_D)
    return s_cos_phi, perp_y_D


def _logmap_impl(
    y: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim_plus_1"]:
    """Logarithmic map of ``y`` at the base point ``x``, the second argument (Ganea et al. 2018).

    The textbook ``y + c·⟨x, y⟩_L·x`` subtracts two ambient vectors of size ``e^(a+b)`` and returns NaN from
    radius ~10 in float32. Instead, per pair:

    * **Displacement form**, for a close pair (``S <= 0.5``) or a point near the origin:
      ``u_s = (asinhc(S)/C)·((y_s - x_s) - 2·S²·x_s)``, ``u_0 = ⟨x_s/x₀, u_s⟩``, with the polynomial ``S²`` of
      ``_half_angle`` and ``asinhc`` a function of ``S²``. The map is analytic: its Jacobian at a coincident
      pair is the identity, and every derivative is right at the origin and on every ray.
    * **Frame form** elsewhere: ``asinhc(S)·(2/√c)·(S·cos φ)·e_rad + (asinhc(S)/C)·(0, perp_y)`` with the inward
      unit radial tangent ``e_rad = -√c·(r_x, x₀·x̂)`` and ``_logmap_direction``. Both coefficients are bounded.

    The result is tangent by construction and is not passed through ``_tangent_proj``.

    Args:
        y: Hyperboloid point to map, shape (dim+1,)
        x: Hyperboloid point serving as the base of the tangent space, shape (dim+1,)
        c: Curvature (positive)
    """
    frame = _polar_frame(x, y, c)
    half = _half_angle(x, y, c)
    x_s_D, y_s_D = x[1:], y[1:]
    use_displacement = (frame.sinh_half <= 0.5) | frame.pair_near
    s_sq_disp = _sq_where(half.sinh_half_sq, use_displacement)
    # asinh(S)/S and C once for both arms, on scalars selected per arm. The series argument is 1 where the frame
    # arm is selected (S > 0.5 there), so its closed form is taken.
    series_arg = jnp.where(use_displacement, s_sq_disp, jnp.ones_like(s_sq_disp))
    asinhc_s = _arsinhc(series_arg, jnp.where(use_displacement, half.sinh_half_rescaled, frame.sinh_half_rescaled))
    cosh_sel = jnp.where(use_displacement, half.cosh_half, frame.cosh_half)
    scale = asinhc_s / cosh_sel

    # For a far x and a near-origin y, (2·S²)·x_s reaches e^(2a)/4 and overflows float32 (the gradient from a ≈ 44.75
    # at c = 1), and so would the cotangent of `scale` in scale·(2·S²). Form scale·2·S² = 2·asinhc(S)·S²/C ≈ 2·arcsinh(S)
    # first: it is O(a), and no factor or cotangent exceeds e^(1.5·a).
    radial_disp = ((2.0 * asinhc_s) * s_sq_disp) / cosh_sel
    disp_s_D = scale * (y_s_D - x_s_D) - radial_disp * x_s_D
    # Divide first: the unscaled dot product can overflow even when the tangent is representable.
    disp_time = jnp.dot(x_s_D / x[0], disp_s_D, precision=MATMUL_PRECISION)
    disp_A = jnp.concatenate([disp_time[None], disp_s_D])

    s_cos_phi, perp_y_D = _logmap_direction(frame)
    # Inward unit radial direction, exactly tangent at x (r_x_dir = r_x, x_dir_D = x̂ wherever this arm is selected).
    e_rad_A = -frame.sqrt_c * jnp.concatenate([frame.r_x_dir[None], frame.x_time * frame.x_dir_D])
    # perp_y is orthogonal to x̂_s analytically, so this leg is tangent at x.
    perp_A = jnp.concatenate([jnp.zeros(1, dtype=x.dtype), perp_y_D])
    # d·cos φ = asinhc(S)·(2/√c)·(S·cos φ), grouped so that the bounded arcsinh(S)·cos φ is formed before it
    # meets e_rad's O(cosh a) entries.
    radial_coeff = (asinhc_s * (2.0 / frame.sqrt_c)) * s_cos_phi
    frame_A = radial_coeff * e_rad_A + scale * perp_A
    return jnp.where(use_displacement, disp_A, frame_A)


def _logmap(y: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Logarithmic map with ordinary autodiff through its selected region (``_logmap_impl``)."""
    return _logmap_impl(y, x, c)


def _logmap_0(y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Logarithmic map from the origin, ``log_0(y) = [0, arcsinh(u)/u · y_s]``, ``u = √c·‖y_s‖`` (Ganea et al. 2018).

    Read off the spatial part alone, like ``_dist_0_stable``, so ``‖log_0(y)‖ = d₀(y)`` holds by
    construction. ``arcsinh(u)/u`` is ``_arsinhc`` of ``u²``, smooth in every derivative at the origin, where
    the Jacobian is the identity (the zero-init gyro-bias path of the PLFC and Busemann layers relies on
    it). The result is tangent by construction; ``_tangent_proj`` would turn an ``inf`` input into NaN.

    An infinitely far point maps to an infinite tangent vector: ``scale = where(isinf(u), 1, ...)`` passes
    ``±inf`` entries through, with the time slot exactly 0. The test is ``isinf``, not ``~isfinite``, so a
    NaN entry or ``c = NaN`` still gives NaN.

    Args:
        y: Hyperboloid point in ambient representation, shape (dim+1,)
        c: Curvature (positive)
    """
    y_rest = y[1:]
    # `_arsinhc` of the polynomial u² = c‖y_s‖²: every derivative in y and c, mixed ones included, is
    # right at the origin; do not floor u. The closed form takes its root from the two-pass norm, not
    # from u²: at float32 radius 45 the sum of squares overflows while the norm is representable.
    y_rest_sq, y_rest_norm = _safe_sq_norm_and_norm(y_rest)
    u_sq = c * y_rest_sq
    u = jnp.sqrt(c) * y_rest_norm
    # `isinf`, not `~isfinite`: an infinite u passes ±inf through, a NaN u must stay NaN.
    scale = jnp.where(jnp.isinf(u), 1.0, _arsinhc(u_sq, u))

    v0 = jnp.zeros(1, dtype=y.dtype)
    v_rest = scale * y_rest
    return jnp.concatenate([v0, v_rest])


def _ptransp_spatial(
    v_s_D: Float[Array, "dim"],
    x_A: Float[Array, "dim_plus_1"],
    y_A: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Spatial part of ``PT_{x→y}(v)``; ``_ptransp`` adds the time slot, proper velocity returns this as is.

    Dimension key:
        D: spatial dim

    The transport is ``v + scale·(x + y)`` with ``scale = ⟨v, y⟩_L/(1/c - ⟨x, y⟩_L)``. For two far points both
    Minkowski products cancel from ``O(cosh²a)`` operands, so the scale is read off the polar frame. Write
    ``θ = √c·d(x, y)``, ``S = sinh(θ/2)``, ``C = cosh(θ/2)``, split ``v_s = rho·x̂ + perp(v)``, and take ``S·cos φ``
    and ``perp_y`` from ``_logmap_direction``. Since ``1/c - ⟨x, y⟩_L = 2·C²/c`` and ``⟨v, y⟩_L`` is
    ``sinh(θ)/√c`` times the component of ``v`` along the geodesic, eliminating ``v₀`` through tangency gives::

        scale = -(S·cos φ/C)·rho/x₀ + (c/2)·⟨perp(v), perp_y⟩/C²

    Every factor is bounded and no ``S`` is divided by. Where either point is within ``_NEAR_ORIGIN`` of the
    origin the literal closed form is taken instead, with ``v₀ = ⟨x_s/x₀, v_s⟩``: nothing cancels there, and
    the frame's unit directions have derivatives that grow like ``1/r`` at a point near the origin.
    Invariants:

    * ``perp_y`` meets ``perp(v)``, never ``v_s``: below angular resolution ``perp_y`` carries a radial
      component of rounding size, which ``v``'s radial part would amplify into the scale.
    * The angular term divides by ``C`` twice: ``C² ≈ e^θ/4`` is at the edge of the float32 range for the
      farthest pairs whose time coordinates are representable.
    * The closed form is fed the origin and ``v_s = 0`` where it is not selected, so its products stay finite
      at any radius and pass no NaN into the gradient.
    * The selection is ``near_sel``, not ``pair_near``: an overflowed time coordinate on a small spatial part
      goes to the frame, which propagates it, instead of the closed form, which divides by it and returns
      ``v_s``.
    * Do not use the closed form for every pair: for two far points its denominator ``1/c + x₀y₀ - ⟨x_s, y_s⟩``
      cancels from ``O(cosh²a)`` operands and can reach zero, an ``inf`` result, at scaled radius 10 in float32.

    The sum ``v_s + scale·(x_s + y_s)`` cancels along ``x̂`` whenever the geodesic from ``x`` to ``y`` passes
    closer to the origin than ``x``: for a target closer to the origin, and for two far points at a wide angle.
    There the float32 error is of order ``eps·cosh(a)`` relative to ``‖v‖``, ``a`` the larger scaled radius of
    the two points. Short steps and radially outward transports keep the rounding of the stored tangent.

    Args:
        v_s_D: Spatial part of a tangent vector at x, shape (dim,)
        x_A: Hyperboloid point, shape (dim+1,)
        y_A: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    dtype = x_A.dtype
    c = jnp.asarray(c, dtype=dtype)
    inv_c = jnp.asarray(1.0, dtype=dtype) / c
    x_s_D, y_s_D = x_A[1:], y_A[1:]
    frame = _polar_frame(x_A, y_A, c)
    near = frame.near_sel

    # Either point near the origin: the literal closed form, fed the origin where it is not selected.
    inv_sqrt_c = jnp.asarray(1.0, dtype=dtype) / frame.sqrt_c
    zero_D = jnp.zeros_like(x_s_D)
    cart_x0 = jnp.where(near, x_A[0], inv_sqrt_c)
    cart_y0 = jnp.where(near, y_A[0], inv_sqrt_c)
    cart_x_s_D = jnp.where(near, x_s_D, zero_D)
    cart_y_s_D = jnp.where(near, y_s_D, zero_D)
    cart_v_s_D = jnp.where(near, v_s_D, zero_D)
    cart_v0 = jnp.dot(cart_x_s_D / cart_x0, cart_v_s_D, precision=MATMUL_PRECISION)  # tangency at x
    cart_xy = jnp.dot(cart_x_s_D, cart_y_s_D, precision=MATMUL_PRECISION)
    cart_vy = -cart_v0 * cart_y0 + jnp.dot(cart_v_s_D, cart_y_s_D, precision=MATMUL_PRECISION)  # ⟨v, y⟩_L
    cart_scale = cart_vy / (inv_c + cart_x0 * cart_y0 - cart_xy)

    # Elsewhere: the scale from the polar frame. x_dir_D is x̂ wherever this arm is selected.
    s_cos_phi, perp_y_D = _logmap_direction(frame)
    rho = jnp.dot(v_s_D, frame.x_dir_D, precision=MATMUL_PRECISION)
    perp_v_D = v_s_D - rho * frame.x_dir_D
    angular_v = jnp.dot(perp_v_D, perp_y_D, precision=MATMUL_PRECISION)
    frame_scale = (
        -(s_cos_phi / frame.cosh_half) * rho / frame.x_time + (0.5 * c) * (angular_v / frame.cosh_half) / frame.cosh_half
    )

    # Both arms share the same spatial form v_s + scale·(x_s + y_s).
    final_scale = jnp.where(near, cart_scale, frame_scale)
    return v_s_D + final_scale * (x_s_D + y_s_D)


def _ptransp(
    v: Float[Array, "dim_plus_1"],
    x: Float[Array, "dim_plus_1"],
    y: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
) -> Float[Array, "dim_plus_1"]:
    """Parallel transport of the tangent vector ``v`` from ``x`` to ``y`` (Lou et al. 2020).

    ``PT_{x→y}(v) = v + ⟨v, y⟩_L/(1/c - ⟨x, y⟩_L)·(x + y)``. The literal spelling cancels from geodesic
    radius ~8 in float32; ``_ptransp_spatial`` reads the scale off the polar frame and returns the spatial
    part ``w_s``. The time slot is read off tangency at ``y``, ``w₀ = ⟨y_s/y₀, w_s⟩``, and ``v₀`` is never
    read. Do not carry the time slot through ``v₀ + scale·(x₀ + y₀)``: for a target closer to the origin it
    cancels like the coordinate along ``x̂``, and the result leaves the tangent space at ``y`` (in float32, a
    residual of order 1 relative to ``‖w_s‖`` for a transport from scaled radius 16 to scaled radius 1).

    Every first and second derivative is right, at ``y = x``, on one ray and at the origin included. The
    float32 error is the rounding of the stored tangent for short steps and radially outward transports. Where
    the geodesic passes closer to the origin than ``x`` (a long inward transport, or two far points at a wide
    angle) it is of order ``eps·cosh(a)`` relative to ``‖v‖``, ``a`` the larger scaled radius of the two points.

    Args:
        v: Tangent vector at x, shape (dim+1,); the time slot is ignored
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    res_s_D = _ptransp_spatial(v[1:], x, y, c)
    # Divide first: the unscaled dot product can overflow while the tangent is representable.
    # An overflowed or NaN x₀ gives a NaN spatial part (the frame takes such a pair, see `near_sel`), and the dot
    # carries it into the time slot. Barrier on `res0` keeps XLA:GPU from pulling the dot reduction into the
    # trailing concatenate fusion (where it lowers to a serial one-thread-per-row loop).
    res0 = lax.optimization_barrier(jnp.dot(y[1:] / y[0], res_s_D, precision=MATMUL_PRECISION))
    return jnp.concatenate([res0[None], res_s_D])


def _ptransp_0(v: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Parallel transport of a tangent vector from the origin to ``y``, the differential of the boost (Lou et al. 2020).

    On ``v = [0, v_s]``, with ``vy = ⟨v_s, y_s⟩``::

        res_s = v_s + c·vy·y_s/(1 + √c·y₀),      res₀ = √c·vy

    This reads only the spatial parts, needs no ``_tangent_proj`` (it is tangent at ``y`` by construction),
    and its divisor ``1 + √c·y₀ ≥ 2`` is a sum of positives. Do not divide by a measured ``⟨y, y⟩_L``, which
    is 0 in float32 past radius ~9. A non-zero ``v₀`` is ignored.

    Args:
        v: Tangent vector at origin, shape (dim+1,); the time slot is ignored
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    y_s_D = y[1:]
    v_s_D = v[1:]

    vy = jnp.dot(v_s_D, y_s_D, precision=MATMUL_PRECISION)
    # 1 + √c·y₀ = 1 + cosh(a) ≥ 2 on the upper sheet — a sum of positives, so no floor.
    res_s_D = v_s_D + (c * vy / (1.0 + sqrt_c * y[0])) * y_s_D
    res0 = sqrt_c * vy
    return jnp.concatenate([res0[None], res_s_D])


def _tangent_at_origin_cartesian(
    v_s_D: Float[Array, "dim"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Spatial part of ``PT_{x→origin}(v)`` in the Cartesian chart, for a base point near the origin.

    ``v_s - (v₀/(x₀ + 1/√c))·x_s`` with ``v₀ = ⟨x_s, v_s⟩/x₀``. The metric at the origin is Euclidean, so
    Euclidean products of these vectors are the tangent inner products at ``x``. ``_tangent_norm``,
    ``_tangent_inner`` and ``_expmap_spatial`` use it for ``√c·‖x_s‖ <= _NEAR_ORIGIN``: the radial split
    divides by ``‖x_s‖``, and its gradient in a near-origin base point carries an absolute error of about
    ``eps/(√c·‖x_s‖)`` times its natural scale ``√c·‖u‖·‖v‖``, while the true gradient there is
    ``O(‖x_s‖)``. This form has no such divisor; at large radius it would cancel, so the split stays
    there. Both coefficients, ``x_s/x₀`` and ``v₀/(x₀ + 1/√c)``, are bounded at any radius, so the arm needs no
    guard where the caller does not select it.

    Args:
        v_s_D: Spatial part of a tangent vector at x, shape (dim,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    v0 = jnp.dot(x[1:] / x[0], v_s_D, precision=MATMUL_PRECISION)
    return v_s_D - (v0 / (x[0] + 1.0 / sqrt_c)) * x[1:]


def _tangent_inner(
    u: Float[Array, "dim_plus_1"], v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, ""]:
    """Riemannian inner product ``⟨u, v⟩_x`` of two vectors assumed tangent at ``x``.

    With the time slots eliminated through tangency, ``radial(u) = ⟨u_s, x̂⟩`` and
    ``perp(u) = u_s - radial(u)·x̂``::

        ⟨u, v⟩_L = ⟨perp(u), perp(v)⟩ + radial(u)·radial(v)/(c·x₀²)

    The literal ``-u₀v₀ + ⟨u_s, v_s⟩`` is worthless past radius ~9 in float32. ``1/(c·x₀²)`` is applied as
    two divisions by ``√c·x₀``, whose square overflows float32 near radius 44. Near the origin the
    Cartesian chart ``_tangent_at_origin_cartesian`` is used.

    Args:
        u: Tangent vector at x, shape (dim+1,)
        v: Tangent vector at x, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    x_s_D = x[1:]
    radial_u, perp_u_D = radial_perp_decomposition(u[1:], x_s_D)
    radial_v, perp_v_D = radial_perp_decomposition(v[1:], x_s_D)
    time_scale = sqrt_c * x[0]  # >= 1 on the sheet
    polar = jnp.dot(perp_u_D, perp_v_D, precision=MATMUL_PRECISION) + (radial_u / time_scale) * (radial_v / time_scale)
    # Near the origin the Cartesian chart, for the derivative in x (`_tangent_at_origin_cartesian`).
    near_origin = sqrt_c * safe_norm(x_s_D) <= _NEAR_ORIGIN
    cartesian = jnp.dot(
        _tangent_at_origin_cartesian(u[1:], x, c),
        _tangent_at_origin_cartesian(v[1:], x, c),
        precision=MATMUL_PRECISION,
    )
    return jnp.where(near_origin, cartesian, polar)


def _tangent_norm(v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Riemannian norm ``‖v‖_x`` of a vector assumed tangent at ``x``, without cancellation.

    With ``t = ⟨v_s, x̂⟩``, ``‖v‖²_L = ‖v_s - t·x̂‖² + (t/(√c·x₀))²``, two non-negative terms; the literal
    ``-v₀² + ‖v_s‖²`` cancels. The remaining ``√c·x₀·eps`` relative error is the ambient chart's own.
    ``safe_norm``/``safe_hypot`` give ``v = 0`` an exact zero with a zero gradient. Near the origin the
    Cartesian chart ``_tangent_at_origin_cartesian`` is used.

    Args:
        v: Tangent vector at x, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    # The radial/perp split, with its `floor_at(‖x_s‖, MIN_NORM)` guard on x̂, is shared with `_tangent_inner`.
    radial, perp_D = radial_perp_decomposition(v[1:], x[1:])
    perp_norm = safe_norm(perp_D)
    polar = safe_hypot(perp_norm, radial / (sqrt_c * x[0]))  # √c·x₀ >= 1 on the sheet
    # Near the origin the Cartesian chart, for the derivative in x (`_tangent_at_origin_cartesian`).
    near_origin = sqrt_c * safe_norm(x[1:]) <= _NEAR_ORIGIN
    cartesian = safe_norm(_tangent_at_origin_cartesian(v[1:], x, c))
    return jnp.where(near_origin, cartesian, polar)


def _egrad2rgrad(
    grad: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim_plus_1"]:
    """Convert a Euclidean gradient to the Riemannian gradient ``g_L + c·⟨x, g_L⟩_L·x`` (Ganea et al. 2018).

    ``g_L`` is the gradient with its time component negated (the index raised by the Minkowski metric).
    The projector uses ``⟨x, x⟩_L = -1/c`` exactly instead of dividing by the measured Lorentz norm, which
    has no significant bits past radius ~9 in float32. The remaining ``⟨x, g_L⟩_L`` cancels only down to
    the input's own normal component; pass a vector that is tangent by construction (``_logmap``,
    ``_ptransp``) directly instead of through this projection.

    Args:
        grad: Euclidean gradient, shape (dim+1,)
        x: Hyperboloid point **on the sheet**, shape (dim+1,)
        c: Curvature (positive)
    """
    # Raise the index with the Minkowski metric: negate the time component before projecting.
    grad_lorentz = grad.at[0].set(-grad[0])
    return grad_lorentz + c * _minkowski_inner(x, grad_lorentz) * x


def _tangent_proj(
    v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim_plus_1"]:
    """Project ``v`` onto the tangent space at ``x``: ``v + c·⟨x, v⟩_L·x``.

    Assumes ``x`` is on the sheet, so ``⟨x, x⟩_L = -1/c`` replaces the division by the measured Lorentz norm,
    which has no significant bits at radius ~9 (float32) / ~19 (float64); do not restore that division. The
    remaining ``⟨x, v⟩_L`` cancels down to ``v``'s own normal component, which is what the projection
    removes. A vector that is tangent by construction (``_logmap``, ``_ptransp``) needs no projection.

    Args:
        v: Vector to project, shape (dim+1,)
        x: Hyperboloid point **on the sheet**, shape (dim+1,)
        c: Curvature (positive)
    """
    return v + c * _minkowski_inner(x, v) * x


def _is_in_manifold(x: Float[Array, "dim_plus_1"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Check whether ``x`` lies on the hyperboloid: the stored ``x₀`` against ``√(1/c + ‖x_s‖²)``.

    The residual is taken on the time slot, not on ``⟨x, x⟩_L + 1/c``, which grows like ``cosh²(a)`` and
    rejects on-sheet points from radius ~7 in float32. The check is exact on any output of ``_proj``. The
    tolerance is both ``rtol`` and ``atol``, since ``x₀`` grows like ``cosh(a)``. ``isfinite(x₀)`` is
    explicit because ``isclose(inf, inf)`` is true.

    Args:
        x: Point to check, shape (dim+1,)
        c: Curvature (positive)
        atol: Tolerance on the time-slot residual, used as both ``rtol`` and ``atol``. ``None``
            resolves to ``default_atol`` for ``x.dtype``.
    """
    tol = default_atol(x.dtype) if atol is None else atol
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    x0_ref = _time_slot(x[1:], inv_c)

    valid_constraint = jnp.isclose(x[0], x0_ref, rtol=tol, atol=tol)
    valid_x0 = jnp.isfinite(x[0]) & (x[0] > 0)

    return jnp.logical_and(valid_constraint, valid_x0)


def _is_in_tangent_space(
    v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature, atol: float | None = None
) -> Array:
    """Check whether ``v`` lies in the tangent space at ``x``: ``v₀`` against ``⟨x_s, v_s⟩/x₀``.

    Tangency ``v₀·x₀ = ⟨v_s, x_s⟩`` is divided by ``x₀`` so the residual of an exactly tangent vector does
    not grow with ``cosh(a)``. The tolerance is ``rtol`` plus an ``atol`` scaled by ``max(1, ‖v_s‖)``, which
    keeps the check scale-free in ``v``. A non-finite ``v₀`` or ``v_s`` fails.

    Args:
        v: Vector to check, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
        atol: Tolerance on the time-slot residual, used as ``rtol`` and (scaled by
            ``max(1, ‖v_s‖)``) as ``atol``. ``None`` resolves to ``default_atol`` for ``v.dtype``.
    """
    del c
    tol = default_atol(v.dtype) if atol is None else atol
    v_s_D = v[1:]
    # No floor on x₀ (≥ 1/√c on the sheet): a degenerate x₀ = 0 must fail the check.
    v0_ref = jnp.dot(x[1:], v_s_D, precision=MATMUL_PRECISION) / x[0]
    return jnp.isclose(v[0], v0_ref, rtol=tol, atol=tol * floor_at(safe_norm(v_s_D), 1.0))


def _hcat(
    points: Float[Array, "N n"],
    c: ScalarCurvature,
) -> Float[Array, "dN_plus_1"]:
    """Lorentz direct concatenation of ``N`` hyperboloid points into one point (Qu & Zou 2022; Bdeir et al. 2024).

    ``y = [sqrt(1/c + ‖y_s‖²), y_s]`` with ``y_s = [x_1[1:], ..., x_N[1:]]``. On the sheet this equals the
    papers' ``sqrt(Σ x_i[0]² - (N-1)/c)``, which cancels near the origin. The partial derivative in ``c`` at
    fixed inputs therefore differs from the papers' (``-1/(2c²·t)`` against ``(N-1)/(2c²·t)``); total
    gradients agree when the inputs are built with the same ``c``. The input time coordinates enter only as
    ``0·Σ x_i[0]``, so a non-finite block stays non-finite.

    Args:
        points: N points in (d+1)-dimensional ambient space, shape (N, d+1).
                Each point satisfies: -x[0]^2 + sum(x[1:]^2) = -1/c
        c: Manifold curvature (positive)
    """
    time_N = points[:, 0]  # (N,)
    space_ND = points[:, 1:]  # (N, d)
    inv_c = jnp.asarray(1.0, dtype=points.dtype) / jnp.asarray(c, dtype=points.dtype)
    # sqrt(1/c + ‖space‖²) needs no floor: the argument is at least 1/c. Plus 0·Σtᵢ, which only
    # carries a non-finite input time through.
    time_new = jnp.sqrt(inv_c + jnp.sum(space_ND**2)) + 0.0 * jnp.sum(time_N)  # scalar

    result_A = jnp.concatenate([time_new[None], space_ND.reshape(-1)])  # (1 + N*d,) = (dN+1,)

    return result_A


def _log_radius_concat(
    points: Float[Array, "N n"],
    c: ScalarCurvature,
) -> Float[Array, "dN_plus_1"]:
    """Log-radius-preserving concatenation of ``N`` hyperboloid points (Shi et al. 2026, Sec. 4.3).

    The analog of the Poincaré β-concatenation (Shimizu et al. 2021). Stacking blocks as ``_hcat`` does
    raises the expected log spatial radius with the dimension, so each block's spatial part is shrunk by
    ``s = exp(½·(ψ(nᵢ/2) - ψ(n/2))) ≈ 1/√N``, with ψ the digamma function, ``nᵢ = d`` and ``n = N·d``. The time
    coordinate is the reference spelling ``sqrt(1/c + s²·Σᵢ (tᵢ² - 1/c))``, whose cancellation near the
    origin ``s² ≈ 1/N`` damps to a few eps in float32. ``N = 1`` reduces exactly to ``_hcat``.

    The digamma difference is a shrink (``s ≤ 1``). The Shi et al. 2026 reference implementation had the two
    arguments the other way round, which amplifies the radius by ≈ √N per concatenation; the init coupled to
    this order is ``HyperboloidILNNConv2D.init_scale``.

    Args:
        points: N points in (d+1)-dimensional ambient space, shape (N, d+1).
                Each point satisfies -x[0]² + ||x[1:]||² = -1/c.
        c: Manifold curvature (positive).
    """
    N, ambient_dim = points.shape
    d = ambient_dim - 1  # per-block spatial dimension (nᵢ)
    n_total = N * d  # post-concat spatial dimension (n)

    # Computed in float32 (float64 for float64 points), then cast: `digamma` of a Python float would
    # depend on `jax_enable_x64`, and computing it in half precision would change half-precision values.
    scale_dtype = jnp.float64 if points.dtype == jnp.float64 else jnp.float32
    half_d, half_n = jnp.asarray(d / 2.0, dtype=scale_dtype), jnp.asarray(n_total / 2.0, dtype=scale_dtype)
    scale_wide = jnp.exp(0.5 * (digamma(half_d) - digamma(half_n)))
    scale, scale_sq = scale_wide.astype(points.dtype), (scale_wide**2).astype(points.dtype)

    time_N = points[:, 0]  # (N,)
    space_ND = points[:, 1:]  # (N, d)

    space_scaled_flat = (scale * space_ND).reshape(-1)  # (N*d,)

    # Recompute the time coordinate so the scaled point lies on the (dN)-dim hyperboloid.
    time_sq = 1.0 / c + scale_sq * jnp.sum(time_N**2 - 1.0 / c)  # scalar
    time_new = jnp.sqrt(time_sq)  # scalar; at least 1/c up to the rounding of the sum

    result_A = jnp.concatenate([time_new[None], space_scaled_flat])  # (1 + N*d,) = (dN+1,)
    return result_A


# ---------------------------------------------------------------------------
# Batch-compatible helpers (used by NN layers)
# ---------------------------------------------------------------------------


# `_MLR_SCORE_FORMS`, `_check_mlr_score_form` and the combined form's core live in `_mlr_common`,
# shared with the Poincaré heads (which cannot import this module).


def _compute_mlr(
    x: Float[Array, "batch in_dim"],
    z: Float[Array, "out_dim in_dim_minus_1"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    min_enorm: float = 1e-15,
    score_form: str = "direct",
) -> Float[Array, "batch out_dim"]:
    """FHCNN multinomial linear regression scores on the hyperboloid (Bdeir et al. 2024).

    Args:
        x: Hyperboloid point(s), shape (batch, in_dim)
        z: Hyperplane tangent normals at origin (time coord omitted), shape (out_dim, in_dim-1)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        min_enorm: Minimum norm to avoid division by zero
        score_form: Static choice of how the ``asinh`` argument is evaluated; see
            ``Hyperboloid.compute_mlr``. ``"direct"`` (default) is ``_compute_mlr_from_products``,
            ``"combined"`` is ``_compute_mlr_combined``.
    """
    _check_mlr_score_form(score_form)
    x0_B1 = x[:, 0:1]  # time coordinate
    x_rem_BD = x[:, 1:]  # space coordinates, D = in_dim-1
    # Pinned HIGHEST: this feeds the cancelling alpha_BP difference, where TF32 rounding (the XLA:GPU
    # default on Ampere/Hopper) would survive the cancellation.
    zx_rem_BP = jnp.einsum("bi,oi->bo", x_rem_BD, z, precision=MATMUL_PRECISION)
    if score_form == "combined":
        return _compute_mlr_combined(x0_B1, x_rem_BD, zx_rem_BP, z, r, c, min_enorm)
    return _compute_mlr_from_products(x0_B1, zx_rem_BP, z, r, c, min_enorm)


class _MLRRowTerms(NamedTuple):
    """The per-hyperplane quantities that the direct and the combined form share.

    Dimension key:
        P: hyperplanes (out_dim)
    """

    sqrt_c: Float[Array, ""]
    sqrt_cr_1P: Float[Array, "1 out_dim"]  # scaled offsets rho
    z_enorm_P1: Float[Array, "out_dim 1"]  # ‖z‖, not floored
    z_norm_1P: Float[Array, "1 out_dim"]  # ‖z‖ floored at min_enorm


def _mlr_row_terms(
    z: Float[Array, "out_dim in_dim_minus_1"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    min_enorm: float,
) -> _MLRRowTerms:
    """``√c``, the scaled offsets ``rho = √c·r`` and ``‖z‖`` (raw and floored), as both MLR forms compute them."""
    sqrt_c = jnp.sqrt(c)
    sqrt_cr_1P = sqrt_c * r.T  # r:(P,1) → r.T:(1,P)
    # `safe_norm`, not `jnp.linalg.norm`: a zero normal (a dead output channel) is an ordinary input,
    # and `linalg.norm`'s VJP there is 0/0 = NaN for the whole kernel gradient, which no floor removes.
    # `floor_at`, not `jnp.maximum`: on jax <= 0.11.1 `maximum`'s JVP tests the operand for bit equality
    # with the result, and XLA:GPU may compute the norm twice with a 1-ulp difference, silently zeroing
    # the row's `d‖z‖` gradient (jax-ml/jax#40564).
    z_enorm_P1 = safe_norm(z)[:, None]  # (P,1)
    z_norm_1P = floor_at(z_enorm_P1, min_enorm).T  # (1,P)
    return _MLRRowTerms(sqrt_c, sqrt_cr_1P, z_enorm_P1, z_norm_1P)


class _MLRDirectArgument(NamedTuple):
    """The direct form's ``asinh`` argument and the per-hyperplane quantities it is built from.

    Dimension key:
        B: batch    P: hyperplanes (out_dim)
    """

    sqrt_c: Float[Array, ""]
    sqrt_cr_1P: Float[Array, "1 out_dim"]  # scaled offsets rho
    z_norm_1P: Float[Array, "1 out_dim"]  # ‖z‖ floored at min_enorm
    asinh_arg_BP: Float[Array, "batch out_dim"]


def _mlr_direct_argument(
    x0_B1: Float[Array, "batch 1"],
    zx_rem_BP: Float[Array, "batch out_dim"],
    z: Float[Array, "out_dim in_dim_minus_1"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    min_enorm: float,
) -> _MLRDirectArgument:
    """``A = √c·(cosh(rho)·⟨x_s, z⟩ - sinh(rho)·x₀·‖z‖)/‖z‖`` as the direct form evaluates it, op for op."""
    sqrt_c, sqrt_cr_1P, _, z_norm_1P = _mlr_row_terms(z, r, c, min_enorm)
    alpha_BP = -x0_B1 * sinh(sqrt_cr_1P) * z_norm_1P + cosh(sqrt_cr_1P) * zx_rem_BP
    asinh_arg_BP = sqrt_c * alpha_BP / z_norm_1P
    return _MLRDirectArgument(sqrt_c, sqrt_cr_1P, z_norm_1P, asinh_arg_BP)


def _compute_mlr_from_products(
    x0_B1: Float[Array, "batch 1"],
    zx_rem_BP: Float[Array, "batch out_dim"],
    z: Float[Array, "out_dim in_dim_minus_1"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    min_enorm: float = 1e-15,
) -> Float[Array, "batch out_dim"]:
    """``_compute_mlr`` from the time coordinate and the spatial product, op for op.

    ``_compute_mlr`` forms ``zx_rem_BP = x[:, 1:] @ z.T`` and calls this. ``HyperboloidILNNConv2D`` calls it
    directly with a time coordinate from a window sum and the product from a convolution, never building
    the point. Such a caller must form ``zx_rem_BP`` at ``MATMUL_PRECISION``, since the score cancels.

    Args:
        x0_B1: Time coordinates of the points, shape (batch, 1).
        zx_rem_BP: ``⟨x_s, z_p⟩`` for every point and hyperplane, shape (batch, out_dim).
        z: Hyperplane tangent normals at origin (time coord omitted), shape (out_dim, in_dim-1).
        r: Hyperplane translations, shape (out_dim, 1).
        c: Manifold curvature (positive).
        min_enorm: Minimum norm to avoid division by zero.
    """
    arg = _mlr_direct_argument(x0_B1, zx_rem_BP, z, r, c, min_enorm)
    # No clamp on the asinh argument: `asinh` is defined on all of R, and the only infinite argument
    # comes from an overflowed point, which must stay loud.
    signed_dist2hyp_BP = asinh(arg.asinh_arg_BP) / arg.sqrt_c
    res_BP = arg.z_norm_1P * signed_dist2hyp_BP
    return res_BP


def _mlr_combined_hyperboloid_w(
    x0_B1: Float[Array, "batch 1"],
    x_s_BD: Float[Array, "batch dim"],
    q_BP: Float[Array, "batch out_dim"],
    zh_PD: Float[Array, "out_dim dim"],
    deficit_1P: Float[Array, "1 out_dim"],
    sign_1P: Float[Array, "1 out_dim"],
    sqrt_c: Float[Array, ""],
    c: ScalarCurvature,
) -> Float[Array, "batch out_dim"]:
    """The hyperboloid adapter of ``_mlr_busemann_w_chord``: ``w = x₀ - s·q`` without the subtraction.

    With ``R = ‖x_s‖``, ``x̂ = x_s/R`` and ``q = ⟨x_s, ẑ⟩``, the sheet gives ``x₀ - R = 1/(c·(x₀ + R))``, so a far
    row (``√c·R > _NEAR_ORIGIN``) gets ``w = 1/(c·(x₀ + R)) + (R/2)·(‖x̂ - s·ẑ‖² + deficit)``. Near rows take
    ``x₀ - s·q`` as written and feed the unselected chord branch ``R = 1/√c``, so ``x̂ = √c·x_s`` stays short and
    the branch finite at every order. A non-finite time coordinate gives NaN. Shared by the FHCNN, proper-velocity
    and FGG heads and, with one point and ``s = +1``, by ``_busemann_arg``.

    Dimension key:
        B: batch    P: hyperplanes (out_dim)    D: spatial dim
    """
    x0_w_B1 = jnp.where(jnp.isfinite(x0_B1), x0_B1, jnp.nan)  # see `_compute_mlr_combined`
    radius_B1 = safe_norm(x_s_BD)[:, None]  # R
    near_B1 = sqrt_c * radius_B1 <= _NEAR_ORIGIN  # False on NaN
    radius_far_B1 = jnp.where(near_B1, 1.0 / sqrt_c, radius_B1)
    x_hat_BD = x_s_BD / radius_far_B1  # √c·x_s on near rows, bounded
    gap_B1 = 1.0 / (c * (x0_w_B1 + radius_far_B1))  # x₀ - R on the sheet
    return _mlr_busemann_w_chord(near_B1, x0_w_B1, gap_B1, radius_far_B1, q_BP, sign_1P, x_hat_BD, zh_PD[None], deficit_1P)


def _compute_mlr_combined(
    x0_B1: Float[Array, "batch 1"],
    x_s_BD: Float[Array, "batch dim"],
    zx_rem_BP: Float[Array, "batch out_dim"],
    z: Float[Array, "out_dim dim"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    min_enorm: float,
) -> Float[Array, "batch out_dim"]:
    """The FHCNN MLR score with the offset's exponential growth split off (``score_form="combined"``).

    Dimension key:
        B: batch    P: hyperplanes (out_dim)    D: spatial dim

    With ``ẑ = z/‖z‖``, ``rho = √c·r``, ``q = ⟨x_s, ẑ⟩`` and ``s = sign(rho)`` (``+1`` at 0), the direct argument
    ``A = √c·(cosh(rho)·q - sinh(rho)·x₀)`` has products of size ``e^{a+|rho|}/4`` near the hyperplane. Since
    ``cosh rho = e^{-|rho|} + sinh|rho|``::

        A = √c·(e^{-|rho|}·q - sinh(rho)·w),        w = x₀ - s·q = 1/(c·(x₀ + R)) + (R/2)·‖x̂ - s·ẑ‖²

    with products of size ``e^{a-|rho|}``, provided ``w`` is formed from the two non-negative terms
    (``_mlr_combined_hyperboloid_w``). ``x`` must lie on the sheet of ``c``. Invariants:

    * A row with ``‖z‖ < min_enorm`` has ``‖ẑ‖ < 1``; adding the deficit ``1 - ‖ẑ‖²`` to the chord keeps its
      value and derivatives those of the direct form.
    * ``|rho|`` is ``s·rho``, not ``abs``, whose zero derivative at 0 would drop a term of ``∂A/∂rho``.
    * Near rows (``√c·R ≤ _NEAR_ORIGIN``) take ``x₀ - s·q``, since each polar term has a kink at ``x_s = 0``.
    * A non-finite time coordinate gives NaN, not a finite score.

    Past ``|rho| = 88.72`` (float32; 709.78 float64) both forms use the clipped ``sinh``, outside every trained
    range.
    """
    sqrt_c, rho_1P, z_enorm_P1, z_norm_1P = _mlr_row_terms(z, r, c, min_enorm)

    zh_PD = z / z_norm_1P.T  # unit normals, ‖ẑ‖ < 1 on rows below the floor
    below_floor_P1 = z_enorm_P1 < min_enorm
    zh_sq_P1 = jnp.sum(zh_PD * zh_PD, axis=-1, keepdims=True)
    deficit_1P = jnp.where(below_floor_P1, 1.0 - zh_sq_P1, jnp.zeros_like(zh_sq_P1)).T  # 1 - ‖ẑ‖², 0 above the floor
    sign_1P = _offset_sign(rho_1P)
    q_BP = zx_rem_BP / z_norm_1P  # ⟨x_s, ẑ⟩ from the pinned product

    w_BP = _mlr_combined_hyperboloid_w(x0_B1, x_s_BD, q_BP, zh_PD, deficit_1P, sign_1P, sqrt_c, c)
    asinh_arg_BP = sqrt_c * _mlr_combined_arg(q_BP, w_BP, jnp.exp(-(sign_1P * rho_1P)), sinh(rho_1P))

    # No clamp on the asinh argument, as in `_compute_mlr_from_products`.
    return z_norm_1P * (asinh(asinh_arg_BP) / sqrt_c)


def _busemann_arg(x: Float[Array, "dim_plus_1"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``x₀ - ⟨x_s, v⟩`` for unit ``v`` (or ``v = 0``), as two non-negative terms.

    The literal form subtracts two ``O(sinh a)`` numbers to get ``O(e^{-a})`` for the aligned direction.
    With ``R = ‖x_s‖`` and ``x̂ = x_s/R`` it is ``1/(c·(x₀ + R)) + (R/2)·‖x̂ - v‖²``, evaluated by
    ``_mlr_combined_hyperboloid_w`` (``s = +1``); the chord is summed from ``x̂ - v``, never from
    ``2 - 2⟨x̂, v⟩``. Points near the origin take the literal form. A zero ``v`` gets the deficit
    ``1 - ‖v‖²``, so its value is ``x₀`` with the right derivatives. ``x`` must lie on the sheet of ``c``; a
    non-finite time coordinate gives NaN.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        v: Unit ideal direction (spatial), or the zero vector, shape (dim,)
        c: Curvature (positive)
    """
    x_s_D = x[1:]
    q = jnp.dot(x_s_D, v, precision=MATMUL_PRECISION)  # read only on the near branch
    # 1 - ‖v‖² for the zero direction (value 1, derivative 0, second derivative -2I), else 0.
    deficit = jnp.where(jnp.all(v == 0), 1.0 - _sqnorm(v), jnp.zeros_like(q))
    unit_11 = jnp.ones_like(q)[None, None]  # s = +1, one point, one direction
    w_11 = _mlr_combined_hyperboloid_w(
        x[None, :1], x_s_D[None], q[None, None], v[None], deficit[None, None], unit_11, jnp.sqrt(c), c
    )
    return w_11[0, 0]


def _busemann(x: Float[Array, "dim_plus_1"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """Closed-form Lorentz Busemann function ``B^v(x) = (1/√c)·log(√c·(x₀ - ⟨x_s, v⟩))`` (Chen et al. 2026, Eq. 4).

    The argument is ``-⟨x, (1, v)⟩_L``, strictly positive on the upper sheet and tending to 0 only as ``x``
    runs to the ideal point ``v``; ``_busemann_arg`` forms it without cancellation, so no floor is needed.
    ``B^v(origin) = 0``. ``v`` is assumed unit and is not normalized here; the zero vector is also accepted
    and gives ``log(√c·x₀)/√c``.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        v: Unit ideal direction (spatial), shape (dim,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    return jnp.log(sqrt_c * _busemann_arg(x, v, c)) / sqrt_c


def _busemann_tangent(v: Float[Array, "dim_plus_1"], omega: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``_busemann`` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v = (0, v_s)`` itself.

    With ``t = √c‖v_s‖``, ``√c·B^ω(x) = log(cosh t - sinh t·⟨ω, v̂⟩)``, the Poincaré tangent form with ``2t``
    replaced by ``t``, evaluated by ``_busemann_tangent_core`` at ``h = t/2``. The lifted point is never
    formed, so the float32 overflow of the point near ``t ≈ 45`` does not apply; a row exactly on ``ω``
    returns ``-inf`` once ``e^{-2t}`` leaves the float32 range. An ``ω`` close to ``v̂`` stays ill-conditioned:
    a direction error ``δ`` moves ``√c·B`` by up to ``δ·sinh t``. ``ω`` must be unit or zero; ``v[0]`` is not
    read.

    Args:
        v: Tangent vector at the origin in ambient representation, shape (dim+1,)
        omega: Unit ideal direction (spatial), or the zero vector, shape (dim,)
        c: Curvature (positive)
    """
    sqrt_c = jnp.sqrt(c)
    v_s = v[1:]
    # The floor makes `tanh(t/2)/‖v_s‖ = √c/2` at v = 0.
    v_norm = floor_at(safe_norm(v_s), MIN_NORM)
    return _busemann_tangent_core(0.5 * (sqrt_c * v_norm), v_norm, v_s, omega, 0.5 * sqrt_c) / sqrt_c


def _lorentz_boost(mu: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1 dim_plus_1"]:
    """Lorentz boost matrix ``B`` with ``B @ mu = origin``, for Fréchet-mean centering in HoroPCA (Chami et al. 2021).

    The symmetric, proper, orthochronous boost carrying ``mu`` to ``[1/√c, 0, ..., 0]``. With
    ``gamma = √c·mu₀`` and ``v = mu_s/mu₀``::

        B = [[ gamma,       -gamma·vᵀ                    ],
             [-gamma·v,   I_d + gamma²/(1+gamma)·(v vᵀ)      ]]

    Boost a batch of row vectors with ``x_NA @ B.T`` and follow with ``_proj_batch`` to remove the rounding
    off the sheet. The inverse is the boost of ``[mu₀, -mu_s]``.

    Args:
        mu: Hyperboloid point to send to the origin, shape (dim+1,).
        c: Curvature (positive).
    """
    sqrt_c = jnp.sqrt(c)
    mu_t = mu[0]  # time coordinate mu₀ ≥ 1/√c > 0
    mu_s = mu[1:]  # spatial coordinates
    dim = mu.shape[0] - 1

    gamma = sqrt_c * mu_t  # Lorentz factor gamma = √c·mu₀ ≥ 1
    v_D = mu_s / mu_t  # coordinate velocity, ‖v‖ < 1 (division by mu₀ > 0 is safe)

    top_row_A = jnp.concatenate([gamma[None], -gamma * v_D])  # (A,)
    bottom_left_D1 = (-gamma * v_D)[:, None]  # (D, 1)
    eye_DD = jnp.eye(dim, dtype=mu.dtype)  # (D, D)
    bottom_right_DD = eye_DD + (gamma**2 / (1.0 + gamma)) * jnp.outer(v_D, v_D)  # (D, D)
    bottom_DA = jnp.concatenate([bottom_left_D1, bottom_right_DD], axis=1)  # (D, A)
    boost_AA = jnp.concatenate([top_row_A[None, :], bottom_DA], axis=0)  # (A, A)
    return boost_AA


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class Hyperboloid(ManifoldBase):
    """Hyperboloid (Lorentz) model ``-x₀² + ‖x_s‖² = -1/c``, ``x₀ > 0``, with sectional curvature ``-c``.

    Every operation casts its array inputs and ``c`` to the manifold's dtype and computes in it. Points
    have ``dim + 1`` ambient coordinates, the time coordinate first. The geometric operations take single
    points; batch them with ``jax.vmap``. The exceptions are ``proj_batch`` and ``embed_spatial_0`` (any
    leading dimensions), ``compute_mlr`` (a batch of points), and ``hcat`` and ``log_radius_concat`` (``N``
    points into one). The curvature is an argument of every operation, not stored on the manifold.

    Parameters
    ----------
    dtype : DTypeLike, optional
        Dtype of every computation and output (default: jnp.float32).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.hyperboloid import Hyperboloid
    >>> manifold = Hyperboloid(dtype=jnp.float64)
    >>> o = manifold.origin(0.5, dim=3)  # `dim` of origin is the ambient length: a point of H^2 in R^3
    """

    _MIN_POINT_DIM = 2  # the time coordinate and at least one spatial coordinate

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The origin ``[1/√c, 0, ..., 0]`` with ``dim`` ambient coordinates.

        ``origin(c, dim=3)`` is a point of the 2-dimensional hyperboloid in R^3. The smallest is ``dim=2``;
        ``dim=1`` raises ``ValueError``.
        """
        return _create_origin(self._cast_c(c), _point_dim(dim, self._MIN_POINT_DIM) - 1, self.dtype)

    def minkowski_inner(self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"]) -> Float[Array, ""]:
        """Minkowski inner product ``⟨x, y⟩_L = -x₀y₀ + ⟨x_s, y_s⟩``, in its literal form.

        Its two terms are each ``O(cosh²(a)/c)`` and cancel, so its absolute error is about ``eps·cosh²(a)/c``
        (float32, ``c = 1``: 0.26 at ``a = 8``, 1 at ``a ≈ 8.7``). Do not use it to form distances, check
        membership or recover ``⟨x, x⟩_L = -1/c``: ``dist``, ``sqdist``, ``tangent_inner`` and ``is_in_manifold``
        are cancellation-free. See ``docs/user-guide/numerical-stability/limits-by-manifold.md#hyperboloid``;
        the layers that still form ``⟨x, y⟩_L`` by a matrix product, and carry this error at large radius, are
        listed in ``docs/user-guide/numerical-stability/limits-by-layer.md``.
        """
        return _minkowski_inner(self._cast(x), self._cast(y))

    def proj(self, x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
        """Project a point onto the hyperboloid by rebuilding ``x₀ = sqrt(1/c + ‖x_s‖²)`` from the spatial part."""
        return _proj(self._cast(x), self._cast_c(c))

    def proj_batch(self, x: Float[Array, "... dim_plus_1"], c: ScalarCurvature) -> Float[Array, "... dim_plus_1"]:
        """``proj`` over arbitrary leading dimensions."""
        return _proj_batch(self._cast(x), self._cast_c(c))

    def addition(
        self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Lorentz gyrovector addition ``x ⊕ y = Exp_x(PT_{0→x}(Log_0(y)))`` (Chen et al. 2025; Shi et al. 2026, Eq. 1).

        The gyrogroup has the origin as identity and inverse ``⊖x = scalar_mul(-1, x) = [x₀, -x_s]``; it
        matches Möbius addition under the isometry to the Poincaré ball. For ``(⊖x) ⊕ y`` use
        ``gyro_difference``.
        """
        return _addition(self._cast(x), self._cast(y), self._cast_c(c))

    def gyro_difference(
        self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Gyro-difference ``(⊖x) ⊕ y``, evaluated without the ambient cancellation.

        Equal to ``addition(scalar_mul(-1, x), y)``, but use this whenever the result lies much closer to the
        origin than the operands (centering a batch, differences of far points), where the boost loses
        ``eps·cosh²(a)/√c`` however close the points are.
        """
        return _gyro_difference(self._cast(x), self._cast(y), self._cast_c(c))

    def scalar_mul(
        self, r: float | Float[Array, ""], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Gyro scalar multiplication ``r ⊗ x = exp_0(r·log_0(x))``."""
        x = self._cast(x)
        r_cast = jnp.asarray(r, dtype=x.dtype)
        return _scalar_mul(r_cast, x, self._cast_c(c))  # type: ignore[arg-type]

    def dist(
        self,
        x: Float[Array, "dim_plus_1"],
        y: Float[Array, "dim_plus_1"],
        c: ScalarCurvature,
        *,
        smoothed: bool = False,
    ) -> Float[Array, ""]:
        """Geodesic distance between two points, computed from their spatial parts without cancellation.

        ``smoothed=True`` adds a floor ``2·arcsinh(10·eps)/√c`` in quadrature, so the gradient at coincident
        points is defined. It is a static Python bool; a traced value raises. At a coincident pair the
        default returns 0 with gradient 0, so ``dist(x, y)**2`` has Hessian 0 there: use ``sqdist`` for the
        squared distance.
        """
        return _dist(self._cast(x), self._cast(y), self._cast_c(c), smoothed)

    def dist_0(self, x: Float[Array, "dim_plus_1"], c: ScalarCurvature, *, smoothed: bool = False) -> Float[Array, ""]:
        """Geodesic distance from the origin, ``arcsinh(√c·‖x_s‖)/√c``.

        Read off the spatial part; ``x₀`` is ignored, so an off-sheet input gets the radius of its ``proj``. A
        raw ``jax.grad`` therefore lives on ``x_s``; the Riemannian gradient is unaffected. ``smoothed=True``
        floors the spatial radius in quadrature (floor ``arcsinh(20·eps)/√c``).
        """
        return _dist_0(self._cast(x), self._cast_c(c), smoothed)

    def sqdist(self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared geodesic distance ``d(x, y)²``.

        Twice differentiable everywhere: at a coincident pair its Hessian is twice the metric, where
        ``dist(x, y)**2`` has Hessian 0. Use it for losses and second-order methods on squared distances. For
        the squared Lorentzian distance see ``lorentzian_sqdist``.
        """
        return _dist_squared(self._cast(x), self._cast(y), self._cast_c(c))

    def chord_terms(
        self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> tuple[Float[Array, ""], Float[Array, ""]]:
        """The pair ``(S, Z)`` with ``S = sinh(√c·d(x, y)/2)`` and ``Z = S²``, computed without cancellation.

        ``2·Z`` is the excess ``cosh(√c·d(x, y)) - 1 = -c·<x, y>_L - 1``: take it from here for a loss or
        a score of nearby points, because ``1 + 2·Z`` rounds an excess below ``eps`` away. ``Z`` is the sum
        of squares that ``S`` is the root of, so it is twice differentiable at a coincident pair, where
        ``S`` has value 0 and gradient 0 as ``dist`` does. As in ``dist``, the time coordinates are rebuilt
        from the spatial parts.
        """
        half = _half_angle(self._cast(x), self._cast(y), self._cast_c(c))
        return half.sinh_half, half.sinh_half_sq

    def lorentzian_sqdist(
        self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Squared Lorentzian distance ``d_L²(x, y) = -2/c - 2⟨x, y⟩_L`` (Law et al. 2019).

        Evaluated cancellation-free as ``(4/c)·sinh²(√c·d/2)``, not by the literal subtraction. It is monotone
        in the geodesic distance, ``d_L² = (2/c)(cosh(√c·d) - 1)``, but is neither the squared geodesic distance
        (``sqdist``) nor a metric. Use it where a smooth monotone proxy suffices (contrastive losses, attention
        scores).
        """
        return _sqdist(self._cast(x), self._cast(y), self._cast_c(c))

    def expmap(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Exponential map of the tangent vector ``v`` at ``x``; the time slot of ``v`` is not read."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
        """Exponential map from the origin; the time slot of ``v`` is ignored."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def retraction(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Retraction ``proj(x + v)``, a first-order approximation of ``expmap``."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    def logmap(
        self, y: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Logarithmic map of the point ``y`` into the tangent space at ``x``."""
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
        """Logarithmic map from the origin, ``[0, arcsinh(√c‖y_s‖)/(√c‖y_s‖) · y_s]``.

        Like ``dist_0`` it reads the spatial part and ignores ``y₀``. ``‖log_0(y)‖ = dist_0(y)`` holds by
        construction at every radius.
        """
        return _logmap_0(self._cast(y), self._cast_c(c))

    def ptransp(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Parallel transport of the tangent vector ``v`` from ``x`` to ``y``."""
        return _ptransp(self._cast(v), self._cast(x), self._cast(y), self._cast_c(c))

    def ptransp_0(
        self, v: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Parallel transport of the tangent vector ``v`` from the origin to ``y``."""
        return _ptransp_0(self._cast(v), self._cast(y), self._cast_c(c))

    def tangent_inner(
        self, u: Float[Array, "dim_plus_1"], v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Riemannian inner product of the tangent vectors ``u`` and ``v`` at ``x``."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Riemannian norm of the tangent vector ``v`` at ``x``."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(
        self, grad: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Convert a Euclidean gradient at ``x`` to the Riemannian gradient."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    def tangent_proj(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Project the ambient vector ``v`` onto the tangent space at ``x``."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def is_in_manifold(self, x: Float[Array, "dim_plus_1"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Check whether ``x`` lies on the hyperboloid (``atol`` default: ``default_atol``)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check whether ``v`` lies in the tangent space at ``x`` (``atol`` default: ``default_atol``)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)

    def hcat(
        self,
        points: Float[Array, "N n"],
        c: ScalarCurvature,
    ) -> Float[Array, "dN_plus_1"]:
        """Lorentz direct concatenation of ``N`` points into one point."""
        return _hcat(self._cast(points), self._cast_c(c))

    def log_radius_concat(
        self,
        points: Float[Array, "N n"],
        c: ScalarCurvature,
    ) -> Float[Array, "dN_plus_1"]:
        """Log-radius-preserving concatenation of ``N`` points (Shi et al. 2026, Sec. 4.3).

        Like ``hcat``, but shrinks each block's spatial part by ``s = exp(½·(ψ(d/2) - ψ(N·d/2))) ≈ 1/√N``, with
        ψ the digamma function, so the expected log spatial radius does not grow with ``N``. Reduces to
        ``hcat`` when ``N == 1``.
        """
        return _log_radius_concat(self._cast(points), self._cast_c(c))

    def embed_spatial_0(self, v_spatial: Float[Array, "... n"]) -> Float[Array, "... n_plus_1"]:
        """Embed a spatial vector as the tangent vector ``[0, v]`` at the origin."""
        return _embed_spatial_0(self._cast(v_spatial))

    def compute_mlr(
        self,
        x: Float[Array, "batch in_dim"],
        z: Float[Array, "out_dim in_dim_minus_1"],
        r: Float[Array, "out_dim 1"],
        c: ScalarCurvature,
        *,
        eps: float = 1e-15,
        score_form: str = "direct",
    ) -> Float[Array, "batch out_dim"]:
        """FHCNN multinomial linear regression scores of a batch of points against hyperplanes.

        ``score_form`` is a static choice of how the score's ``asinh`` argument
        ``A = √c·(cosh(rho)·q - sinh(rho)·x₀)`` is evaluated, with ``rho = √c·r`` the scaled offset and
        ``q = ⟨x_s, z/‖z‖⟩``; any other value raises ``ValueError``:

        - ``"direct"`` (default): the two products as written. Near its hyperplane a float32 score
          loses accuracy as ``e^{a+|rho|}`` grows (``a`` the scaled radius of ``x``).
        - ``"combined"``: ``A = √c·(e^{-|rho|}·q - sinh(rho)·w)`` with ``w = x₀ - sign(rho)·q`` formed
          without the subtraction, so the offset does not add to the error of a far input near its
          hyperplane. It uses the sheet constraint, so ``x`` must lie on the hyperboloid of ``c``, and it
          evaluates batch·out_dim·dim differences elementwise where the direct form is one matrix product.

        For an ``x`` on the sheet of the ``c`` passed, the combined form gives the direct form's value, and
        its derivatives when ``x`` is built from that ``c``. At a fixed stored ``x`` its derivative in ``c``
        differs, and its gradient in ``x`` differs by a multiple of the sheet's normal.

        In float32, past a scaled offset ``|√c·r|`` of 88.72, both forms use the clipped ``sinh`` of
        ``math_utils`` until its product with ``x₀`` (combined: with ``w``) overflows to ``inf`` or NaN. That is
        outside every trained range, and no check is added.
        """
        _check_mlr_score_form(score_form)
        return _compute_mlr(self._cast(x), self._cast(z), self._cast(r), self._cast_c(c), eps, score_form)

    def busemann(self, x: Float[Array, "dim_plus_1"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Lorentz Busemann function ``B^v(x) = (1/√c)·log(√c·(x₀ - ⟨x_s, v⟩))`` (Chen et al. 2026, Eq. 4).

        The point-to-horosphere coordinate of ``x`` toward the ideal direction ``v``. ``v`` must be a unit
        spatial vector (``d`` coordinates) and is not normalized internally. ``B^v(origin) = 0``. The argument
        is formed without cancellation, so a far point aligned with ``v`` keeps its accuracy.

        See Also
        --------
        For an *asymmetric* quasimetric energy, compose this Busemann coordinate with an
        external Euclidean quasimetric (e.g. IQE/MRN).
        """
        return _busemann(self._cast(x), self._cast(v), self._cast_c(c))

    def _busemann_tangent(
        self, v: Float[Array, "dim_plus_1"], omega: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """``busemann(expmap_0(v), omega, c)`` from the tangent vector ``v = (0, v_s)``, without the lifted point.

        Private: the tangent-input path of the Busemann layers. ``omega`` must be a unit spatial direction or
        the zero vector; ``v[0]`` is not read.
        """
        return _busemann_tangent(self._cast(v), self._cast(omega), self._cast_c(c))

    def lorentz_boost(self, mu: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1 dim_plus_1"]:
        """Lorentz boost matrix ``B`` with ``B @ mu = origin``.

        Symmetric, proper and orthochronous. Boost a batch of row vectors with ``x_NA @ B.T`` followed by
        ``proj_batch``; the inverse is the boost of ``[mu₀, -mu_s]``. Used to center data on its Fréchet mean
        for HoroPCA (Chami et al. 2021).
        """
        return _lorentz_boost(self._cast(mu), self._cast_c(c))
