"""Hyperboloid manifold - class-based API with dtype control.

JAX port with vmap-native API. All functions operate on single points/vectors
in ambient (dim+1)-dimensional space. Use jax.vmap for batch operations.

Convention: -x₀² + ||x_rest||² = -1/c with c > 0, x₀ > 0, and sectional curvature -c.

JIT Compilation & Batching
---------------------------
All functions work with single points and return scalars or vectors.
Use jax.vmap for batching and jax.jit for compilation:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.hyperboloid import Hyperboloid
    >>>
    >>> # Single point operations (points in ambient R^(dim+1))
    >>> x = jnp.array([1.0, 0.1, 0.2])  # Will be projected
    >>> y = jnp.array([1.0, 0.3, 0.4])
    >>> manifold = Hyperboloid(dtype=jnp.float32)
    >>> x = manifold.proj(x, c=1.0)
    >>> y = manifold.proj(y, c=1.0)
    >>> distance = manifold.dist(x, y, 1.0)
    >>>
    >>> # Batch operations with vmap
    >>> x_batch = jnp.array([[1.0, 0.1, 0.2], [1.0, 0.15, 0.25]])  # (batch, dim+1)
    >>> y_batch = jnp.array([[1.0, 0.3, 0.4], [1.0, 0.35, 0.45]])
    >>> dist_batched = jax.vmap(manifold.dist, in_axes=(0, 0, None))
    >>> distances = dist_batched(x_batch, y_batch, 1.0)
    >>>
    >>> # JIT compilation; `smoothed` is a Python bool and stays static
    >>> dist_jit = jax.jit(manifold.dist, static_argnames=['smoothed'])
    >>> distance = dist_jit(x, y, 1.0, smoothed=True)

Distances:
    ``smoothed=False`` (default):
        ``dist``: cancellation-free hyperbolic-haversine distance (hard floor at 0). Accurate at
        any representable radius — see the numerical-stability guide.
        ``dist_0``: ``arcsinh(√c·‖x_s‖)/√c``, read off the spatial part. Exact at every radius,
        no domain clamp, derivative bounded by 1.
    ``smoothed=True``:
        ``dist``: the same cancellation-free evaluation with a strictly-positive floor of
        ``2·arcsinh(10·eps)/√c`` applied in quadrature.
        ``dist_0``: the default with the spatial radius floored in quadrature, giving a floor
        of ``arcsinh(20·eps)/√c`` — the same floor to first order.

Note: Keep curvature parameter 'c' dynamic to support learnable curvature.
"""

import functools
import math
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
from .poincare import _busemann_tangent_core, _centered_busemann_tangent_core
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

    Returns:
        Minkowski inner product, scalar
    """
    x0y0 = x[0] * y[0]
    x_rest_y_rest = jnp.dot(x[1:], y[1:], precision=MATMUL_PRECISION)
    return -x0y0 + x_rest_y_rest


def _embed_spatial_0(v_spatial: Float[Array, "... n"]) -> Float[Array, "... n_plus_1"]:
    """Embed spatial vector as tangent vector at origin by prepending zero.

    Creates tangent vector v = [0, v_bar] ∈ T_{μ₀}ℍⁿ from spatial vector v_bar ∈ ℝⁿ.
    This is used to embed Gaussian samples from spatial coordinates into the tangent
    space at the origin before parallel transport.

    Args:
        v_spatial: Spatial vector(s), shape (..., n)

    Returns:
        Tangent vector(s) at origin, shape (..., n+1)

    Examples:
        >>> v_spatial = jnp.array([0.1, 0.2])
        >>> v_tangent = _embed_spatial_0(v_spatial)
        >>> v_tangent
        Array([0. , 0.1, 0.2], dtype=float32)
    """
    zeros = jnp.zeros((*v_spatial.shape[:-1], 1), dtype=v_spatial.dtype)
    return jnp.concatenate([zeros, v_spatial], axis=-1)


def _sqnorm(v: Float[Array, "... n"]) -> Float[Array, "..."]:
    """``sum(v**2)`` over the last axis: the one reduction the module's one-pass norms share.

    Sharing the spelling is what lets XLA common-subexpression-eliminate the sum when
    :func:`_norm` (hence ``dist_0``, both version slots) and :func:`_time_slot` / :func:`_proj` are
    traced into the same graph. ``logmap_0`` spells its norm as the two-pass ``safe_norm`` and
    ``_polar_frame`` sums scaled coordinates, so neither CSEs with this. It overflows float32 once
    a coordinate passes 1.8e19 — geodesic radius ~45 at ``c = 1``, ~139 at ``c = 0.1`` — and a
    network whose points sit there is already diverging; past that it propagates as ``inf``, which
    is the intended signal, rather than as a quietly saturated value.
    """
    return jnp.sum(v**2, axis=-1)


def _norm(v: Float[Array, "... n"]) -> Float[Array, "..."]:
    """``sqrt(sum(v**2))`` over the last axis, in one reduction, exact and zero-VJP at ``v = 0``.

    ``safe_sqrt`` supplies the double-``where`` that keeps ``sqrt'(0) = inf`` out of the VJP; the
    value is bit-identical to ``jnp.linalg.norm`` wherever the sum neither overflows nor
    underflows.
    """
    return safe_sqrt(_sqnorm(v))


@jax.custom_jvp
def _time_slot(x_spatial: Float[Array, "... n"], inv_c: Float[Array, "..."]) -> Float[Array, "..."]:
    """``x₀ = sqrt(1/c + ‖x_s‖²)``: the hyperboloid time coordinate, in one reduction.

    The value is exactly ``jnp.sqrt(inv_c + _sqnorm(x_spatial))`` — see :func:`_proj` for why the
    constant goes *under* the ``sqrt``, why the ``sqrt`` needs no zero-guard, and what happens past
    float32 coordinate 1.8e19. The custom derivative below changes no forward bit.

    The rule states the derivatives reverse-mode AD already derives — ``∂x₀/∂x_s = x_s/x₀`` and
    ``∂x₀/∂(1/c) = 1/(2x₀)``. What it adds, on top of a bit-identical forward, is the
    ``optimization_barrier`` on the per-row factor ``1/x₀``.

    The effect is a conditional observation, not a general property. It appeared in float32 on
    jax/jaxlib 0.9.1 at batch ``B ≥ 1e6``, at both ambient width 33 (``D = 32``) and 129
    (``D = 128``), and only for a backward that materialises the full ``(B, n)`` cotangent —
    ``jax.grad`` of a sum over the output, or any backward whose output is the gradient itself.
    There XLA:GPU emits the backward's reduction and the broadcast that consumes it as one Triton
    block-level fusion, and the trailing ``pad`` that re-embeds the spatial cotangent into the
    ambient slot is left as a standalone full-tensor copy — one extra read and one extra write of
    the whole batch; in ``expmap_0`` the ``sinh``/``cosh`` chain is recomputed inside each such
    fusion as well. Materialising ``1/x₀`` as a ``(B,)`` buffer puts the reduction back in a plain
    reduce and lets the ``pad`` fuse into the elementwise kernel that already reads ``x``.

    Measured on an H100 against v1.1.2: at ``B = 1e7`` the rule-free spelling runs ``proj.grad``
    1.35x and ``expmap_0.grad`` 1.76x slower at ``D = 128``, and 1.35x / 1.60x at ``D = 32``; at
    ``B = 1e6, D = 32`` it is 1.94x / 1.74x; at ``B = 1e5`` the effect is absent (0.98x at
    ``D = 128``). With the barrier the same ratios are 1.015x / 0.995x at ``D = 128`` and
    1.00x / 0.98x at ``D = 32``. The before and after timings were taken on two different H100
    hosts (galadriel, and dgx-h100-em2), each ratio against a v1.1.2 arm measured on the same host
    in the same run, so no ratio crosses cards; 3-5 timing rounds, round-to-round spread 0.3-3 % on
    the ``B = 1e7`` rows and on all dgx-h100-em2 rows, up to ~50 % on the galadriel ``B <= 1e6``
    rows, where the ratio is still several times the spread. The A100 record is a compile record only (kernel
    list, no timing): XLA picks a Triton ``kCustom`` fusion at *both* widths, and only the
    kernel/reduction count delta is ``D = 128``-specific — ``proj.grad`` goes 2/1 → 3/1 and
    ``expmap_0.grad`` 5/3 → 7/3, while at ``D = 32`` the counts are unchanged (2/1 and 4/3) and
    only the fusion kind changes, from ``kCustom`` to ``kLoop``.

    Outside those conditions the barrier does nothing. If the gradient feeds a scalar loss (e.g.
    ``mean(proj(x)**2)``) the ``pad`` fuses into the loss reduction with or without it; an
    independent A100 measurement (jax 0.9.1, ``B ≤ 262144``) put the barrier within ~1 % of the
    rule-free spelling for ``expmap_0`` forward+backward at ``B = 262144, D = 128`` (1.003-1.006 at
    both ``c = 1`` and ``c = 0.1``, against either spelling without the barrier; the ``proj`` rows
    of the same run are noisier, one round contaminated), and up to ~5 % at ``B = 4096, D = 32``,
    where the whole forward plus backward is under 0.1 ms.

    Args:
        x_spatial: Spatial part ``x_s``, reduced over the last axis
        inv_c: ``1/c``, broadcast against ``x_spatial.shape[:-1]``

    Returns:
        ``sqrt(1/c + ‖x_s‖²)``, shape ``x_spatial.shape[:-1]``
    """
    return jnp.sqrt(inv_c + _sqnorm(x_spatial))


@_time_slot.defjvp
def _time_slot_jvp(primals, tangents):
    """``dx₀ = (⟨x_s, dx_s⟩ + d(1/c)/2) · (1/x₀)``, reusing the forward's ``x₀`` as the residual."""
    x_spatial, inv_c = primals
    dx_spatial, dinv_c = tangents
    x0 = jnp.sqrt(inv_c + _sqnorm(x_spatial))
    # Barrier on the reciprocal, not on `x0`: it has to sit at the *end* of the per-row scalar
    # chain, or the divide it guards lands in a kernel of its own instead of fusing with the
    # cotangent multiply. `1/x0` then a multiply is also the arithmetic XLA emits for `.../x0`.
    inv_x0 = lax.optimization_barrier(jnp.asarray(1.0, dtype=x0.dtype) / x0)
    dx0 = (jnp.sum(x_spatial * dx_spatial, axis=-1) + 0.5 * dinv_c) * inv_x0
    return x0, dx0


def _proj(x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Project point onto hyperboloid by adjusting temporal component.

    Args:
        x: Point to project, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Projected point with -x₀² + ||x_rest||² = -1/c, x₀ > 0, shape (dim+1,)

    Notes:
        ``x₀ = sqrt(1/c + ‖x_s‖²)`` is one fused reduction over ``x_s``: the constant is added to
        ``sum(x_s**2)`` under the ``sqrt``, so the sum of squares is kept intact and the constraint
        check ``-x₀² + ‖x_s‖² = -1/c`` cancels the rounding of the sum against itself (rounding
        ``‖x_s‖`` first and re-squaring it does not). This is the hot path: ``proj`` runs on every
        sample of every hyperboloid forward, so it reads the spatial data once.

        Plain ``jnp.sqrt``, not ``safe_sqrt``: the argument is ``1/c + ‖x_s‖² ≥ 1/c > 0`` for every
        admissible curvature, so it is never 0 and ``sqrt``'s derivative is never infinite. The
        constant is ``1/c``, not ``(1/√c)²``, which avoids one rounding.

        ``sum(x_s**2)`` overflows float32 once a spatial coordinate passes 1.8e19 — geodesic radius
        ~45 at ``c = 1``, ~139 at ``c = 0.1`` — and a network whose points sit there is already
        diverging; there it returns ``x₀ = inf``, the intended signal, rather
        than a quietly saturated time slot, which is the library's convention for keeping an
        out-of-range point visibly degenerate. No ``MIN_NORM`` floor: it was inactive on the finite
        domain (``1/c > MIN_NORM`` unless ``c > 1e15``) and clamping ``inf`` is not wanted.

        The reduction is spelled through :func:`_time_slot`, which carries a ``custom_jvp``. It
        states the same derivative reverse-mode AD would derive and leaves every forward bit
        unchanged; what it adds is a fusion barrier that, under the conditions listed there, keeps
        the backward's reduction out of the full-width cotangent kernel, so the ``concatenate``'s
        transposed ``pad`` still fuses with the multiply instead of becoming a standalone copy of
        the whole batch. See there.
    """
    x_rest = x[1:]
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    x0_new = _time_slot(x_rest, inv_c)
    return jnp.concatenate([x0_new[None], x_rest])


def _proj_batch(x: Float[Array, "... dim_plus_1"], c: ScalarCurvature) -> Float[Array, "... dim_plus_1"]:
    """Project batched points onto hyperboloid by adjusting temporal component.

    Batch-compatible version of _proj() that handles arbitrary leading dimensions.

    Args:
        x: Points to project, shape (..., dim+1)
        c: Curvature (positive)

    Returns:
        Projected points with -x₀² + ||x_rest||² = -1/c, x₀ > 0, shape (..., dim+1)

    Notes:
        Same one-reduction ``sqrt(1/c + sum(x_s**2))`` reconstruction as :func:`_proj`, over the
        last axis; see there for why the ``sqrt`` needs no zero-guard, why the ``MIN_NORM`` floor
        was inactive, what happens past float32 coordinate 1.8e19, and what the :func:`_time_slot`
        ``custom_jvp`` does for the backward.
    """
    x_rest = x[..., 1:]  # Shape: (..., dim)
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    x0_new = _time_slot(x_rest, inv_c)[..., None]  # Shape: (..., 1)
    return jnp.concatenate([x0_new, x_rest], axis=-1)


def _addition(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Lorentz gyrovector addition ``x ⊕ y`` on the Hyperboloid.

    Implements the gyroaddition of Chen et al. (2025), adopted as the intrinsic Lorentz
    addition by Shi et al. (2026), Eq. (1)::

        x ⊕ y = Exp_x( PT_{0→x}( Log_0(y) ) )

    i.e. take the tangent vector at the origin that maps to ``y`` (``Log_0(y)``), parallel
    transport it from the origin to ``x``, then follow the geodesic from ``x``. This forms a
    gyrocommutative gyrogroup: ``0 ⊕ x = x ⊕ 0 = x`` and ``(⊖x) ⊕ x = x ⊕ (⊖x) = 0`` with
    inverse ``⊖x = (-1) ⊙ x = [x₀, -x_s]`` (see ``_scalar_mul``). Under the stereographic
    isometry it coincides with Möbius addition on the Poincaré ball.

    **Evaluated as the Lorentz boost** ``x ⊕ y = Λ_x y``, where ``Λ_x`` is the transvection carrying
    the origin to ``x`` (:func:`_lorentz_boost` with ``v → -v``). The two definitions are the same
    map: transvections along the geodesic ``0 → x`` *realise* parallel transport along it, so
    boosting ``y`` performs the ``Log_0 → PT_{0→x} → Exp_x`` round trip in one step. With
    ``gamma = √c·x₀ = cosh(√c·d₀(x))`` the spatial part is::

        s = √c·x_s·y₀ + y_s + c·⟨x_s, y_s⟩·x_s/(1 + gamma)

    and the time slot is rebuilt from ``s`` by :func:`_time_slot`, the same
    ``sqrt(1/c + ‖s‖²)`` reduction :func:`_proj` performs. Every term is read off the spatial
    parts and the (positive) time coordinates; the one divisor ``1 + gamma ≥ 2`` is a sum of
    positives. The round-trip spelling instead chained three maps that each formed an ``O(1)``
    quantity as a difference of ``O(cosh² a)`` Minkowski terms, so its float32 accuracy collapsed
    from geodesic radius ~8 — a long finite-but-wrong phase before the eventual 0/0, which is the
    hard part: this is the hot path of every gyro-bias in the library, and a bias that has stopped
    receiving a correct gradient looks exactly like one that has converged. Measured: in float64
    the two spellings agree to 3.7e-16 relative at radius ≤ 1
    and 1.0e-9 relative at radius ≤ 5 (the growth is the *old* form's ``eps·cosh²(a)``
    conditioning); in float32 at ``c = 0.5``, ``D = 64``, ``a ∈ {8, 10, 12}``, ``x ⊕ exp_0(b)``
    with ``‖b‖ = 0.5`` is 9.7e-5 / 7.8e-4 / 8.0e-3 in geodesic error against the float64 result and
    its ``jax.grad`` w.r.t. ``b`` is within 1.4e-7 relative, where the previous spelling's gradient
    was off by 0.53 at ``a = 8`` and 1.9 at ``a = 10``.

    Calling :func:`_time_slot` directly rather than ``_proj(concatenate([0, s]))`` is a spelling
    choice with a measured GPU cost behind it, not a tidy-up. Under ``vmap`` + reverse-mode the
    dummy zero slot leaves a ``pad``/``slice`` pair in the backward, and with it XLA:GPU schedules
    the *shared* operand's cotangent — ``∂L/∂y₀``, a full sum over a ``(B, D)`` tensor — as a
    batch-axis **column** reduction ``f32[4096,64] -> f32[64]``, then makes that reduction the root
    of the multi-output fusion that also emits the seven ``(B, D)`` cotangents of the layer around
    it. XLA's column-reduction emitter tiles that whole fusion, and the one kernel costs 1770 µs
    against 88 µs for the same fusion rooted in a row reduction. Without the round trip the root is
    the ``f32[512]`` first stage of a flat sum and the kernel is fast again. Measured on an A100
    (jax 0.9.1, float32, ``c = 0.5``, ``B = 4096``, ``D = 64``, radius ~3) on
    ``HyperboloidPLFCLinear(in_dim=65, out_dim=65, use_gyro_bias=True, ...)`` forward+backward: 2.41 ms -> 0.58 ms,
    against 0.61 ms for the pre-boost round-trip spelling; the forward is unchanged at ~0.21 ms.
    Bit-identical output and bit-identical ``∂L/∂gyro_bias`` (max relative deviation 0.0 on both),
    so nothing numerical rides on it.

    The one configuration no ambient spelling can serve is the **gyro-difference** ``(⊖x) ⊕ y``
    with ``y`` close to ``x``, where the boost's three ``O(e^{2a})`` terms cancel identically —
    use :func:`_gyro_difference` there, which reads the same result off the polar frame.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Gyrovector sum x ⊕ y, shape (dim+1,)

    References:
        Chen et al. "Riemannian batch normalization: A gyro approach." arXiv:2509.07115v2, 2025, Eq. (26).
        Shi et al. "Intrinsic Lorentz Neural Network." ICLR 2026, Eq. (1).
    """
    res_s_D = _addition_spatial(x, y, c)
    # Time slot from the spatial part: `_time_slot` is exactly the reduction `_proj` performs,
    # called on `res_s_D` directly instead of through `_proj(concatenate([0, res_s_D]))`. Same two
    # ops, bit-identical value and gradient — `_proj` slices the dummy slot-0 zero straight back
    # off — minus a dead `concatenate`/`slice` round trip. See the GPU note below for why the
    # round trip was not free.
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    return jnp.concatenate([_time_slot(res_s_D, inv_c)[None], res_s_D])


def _addition_spatial(
    x_A: Float[Array, "dim_plus_1"], y_A: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Spatial part of the boost ``x ⊕ y`` (see :func:`_addition`), without the time slot.

    Proper velocity calls this on lifted points, because its coordinates are the spatial part.
    """
    sqrt_c = jnp.sqrt(c)
    x_s_D, y_s_D = x_A[1:], y_A[1:]
    gamma = sqrt_c * x_A[0]  # Lorentz factor cosh(√c·d₀(x)) ≥ 1

    xy = jnp.dot(x_s_D, y_s_D, precision=MATMUL_PRECISION)
    # 1 + gamma ≥ 2 on the upper sheet — a sum of positives, so no floor.
    return sqrt_c * y_A[0] * x_s_D + y_s_D + (c * xy / (1.0 + gamma)) * x_s_D


# Scaled spatial radius √c·‖x_s‖ at or below which a point counts as near the origin. A pair with a near point
# takes the displacement form of `_logmap_impl` and the Cartesian chart of `_gyro_difference_spatial`, and
# `_polar_frame` gives its near point the divisor 1; a near base point takes the Cartesian chart of `_expmap_spatial` and
# `_ptransp_spatial`.
_NEAR_ORIGIN = 1e-1


def _gyro_difference_spatial(
    x_A: Float[Array, "dim_plus_1"], y_A: Float[Array, "dim_plus_1"], c: ScalarCurvature, close_pairs: bool = False
) -> Float[Array, "dim"]:
    """Spatial part of ``(⊖x) ⊕ y`` (see :func:`_gyro_difference`), without the time slot.

    Near the origin (either scaled spatial radius at most ``_NEAR_ORIGIN``) the inverse boost in the Cartesian
    chart; elsewhere the polar frame. Proper velocity calls this on lifted points. The time slot of a ``where``
    over two on-sheet results is the time slot of the selected spatial part, so the hyperboloid wrapper
    computes the same operations in the same order as before the split.

    ``close_pairs`` (static) adds the coordinate-difference branch described in :func:`_gyro_difference`.
    """
    frame = _polar_frame(x_A, y_A, c)
    # Use near_sel (pair_near & ~overflowed), not pair_near: an overflowed time coordinate
    # (x_0 = inf) routed into _addition_spatial divides by (1 + inf) and silently returns a
    # finite point instead of propagating non-finiteness through the far polar frame.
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
        # Close pairs (S <= 0.5, the seam of `_logmap_impl`'s displacement form) keep the coordinate difference
        # d = y_s - x_s explicit. The boost along x̂ leaves the part of y_s across x̂ unchanged, so
        # perp_y = d - <d, x̂>·x̂, and the component along x̂ is (<d, x̂> - 2·S²·r_x)/(√c·x₀): the transport of the
        # displacement-form tangent d - 2·S²·x_s to the origin. Both round at eps·|d|, where `perp_y_D` and the
        # radial gap behind `s_cos_phi` round at eps·r_y. S² is the frame's polynomial, zero where unselected;
        # √c·x₀ = cosh a >= 1 on the sheet, so its floor only guards a degenerate all-zero "point".
        close_pair = frame.sinh_half <= 0.5
        s_sq_close = _sq_where(frame.sinh_half_sq, close_pair & ~use_cartesian)
        diff_D = y_A[1:] - x_A[1:]
        diff_radial = jnp.dot(diff_D, frame.x_dir_D, precision=MATMUL_PRECISION)
        perp_close_D = diff_D - diff_radial * frame.x_dir_D
        radial_close = (diff_radial - (2.0 * s_sq_close) * frame.r_x_dir) / floor_at(frame.sqrt_c * frame.x_time, MIN_NORM)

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
    """Gyro-difference ``(⊖x) ⊕ y`` on the Hyperboloid, free of the ambient cancellation.

    ``Λ_x^{-1}`` — the transvection carrying ``x`` back to the origin — is an isometry whose
    differential along the geodesic ``x → 0`` *is* parallel transport, so exactly::

        (⊖x) ⊕ y = Λ_x^{-1} y = Exp_0( PT_{x→0}( Log_x(y) ) )

    and in the polar frame of :func:`_polar_frame` the transport is free. Writing
    ``θ = √c·d(x, y)`` and ``Log_x(y) = d·(cos φ·e_rad + sin φ·e_ang)`` as :func:`_logmap` does
    (``e_rad`` the *inward* unit radial tangent at ``x``, ``e_ang = (0, n̂)`` the in-plane angular
    one), transport along the radial geodesic sends ``e_rad`` to the outward direction continuing
    that geodesic past the origin, ``-x̂``, and leaves ``n̂`` alone. So the spatial part is just::

        s = (sinh θ / √c)·(-cos φ·x̂ + sin φ·n̂),      sinh θ = 2·sinh(θ/2)·cosh(θ/2)

    and with the unnormalized returns of :func:`_logmap_direction` — ``S·cos φ`` and
    ``sin φ·n̂ = (√c/(2·S·C))·perp_y`` — the ``sinh θ = 2·S·C`` cancels both denominators outright::

        s = -(2/√c)·C·(S·cos φ)·x̂ + perp_y

    with the time slot rebuilt on-sheet from ``s``. No transcendental beyond the frame's own, no
    normalization, and ``2·S·C·cos φ/√c = sinh(θ)·cos φ/√c`` overflows exactly where the result's
    own spatial radius ``sinh(θ)/√c`` does, not sooner. Cases: ``y`` at the origin gives
    ``S·C·cos φ = sinh(a)/2`` and ``perp_y = 0``, hence ``s = -x_s``; ``y = x`` gives ``S·cos φ = 0``
    and ``perp_y = 0`` exactly, hence the origin exactly.

    **When to use it instead of** ``addition(neg(x), y)``: whenever the result is expected much
    closer to the origin than the operands — centering a batch on its mean, differences of two far
    points, distances built from a difference. There the boost ``Λ_{⊖x} y`` forms an ``O(1)``
    result as a sum of three ``O(e^{2a})`` terms that cancel *identically* at ``y = x``, so its
    absolute error is ``eps·cosh²(a)/√c`` no matter how close ``y`` is to ``x``. Measured at
    ``c = 0.5``, ``D = 64``, ``a = 9``, float32, over 4 seeds with ``y`` a ψ-radian rotation of
    ``x`` — median absolute error of the boost, worst of this spelling::

        psi        true result      boost      this
        1e-2       10.5 nats        0.89       3.2e-4     (10 % vs 3.1e-5 relative)
        1e-6       5.7e-3 nats      2.05       1.0e-3     (57 500 % vs 18 % relative)

    **The floor.** What limits this is not the arithmetic but the operands: two float32 points
    whose directions are ψ radians apart pin the *direction* of their difference only to
    ``eps32·√D/ψ`` relative, so that is the accuracy of the result. At ``D = 64`` that is 9.5e-5 at
    ψ = 1e-2 and 0.95 at ψ = 1e-6 — the ψ = 1e-6 column above is entirely this floor, not a defect
    of the formula. When the result is *far* from the origin the binding floor is instead one
    float32 ulp of its own spatial radius, ``eps32·sinh(√c·d₀)/√c``. Over ``a ∈ {9, 12}`` and
    ψ ∈ {1e-2, 1e-4, 1e-6} the measured error is 0.13x to 0.54x the larger of the two floors, i.e.
    input-limited everywhere. This table describes the polar frame only; inside the near-origin
    neighborhood below (scaled spatial radius ≤ 1e-1) the Cartesian chart is used instead, where
    accuracy is limited to one float32 ulp of the operand radius, not this relative floor.

    The general :func:`_addition` deliberately keeps the ambient boost: for the ordinary gyro-bias
    ``x ⊕ exp_0(b)``, whose result is as far out as its base point, the boost is the accurate
    spelling and needs no frame.

    **Close pairs can keep the coordinate difference** (``close_pairs=True``, a static flag that only
    ``wrapped_normal_hyperboloid.log_prob`` sets). It is off by default because of its cost where the
    primitive is stacked: the gyro batch norm layers measured 1.21x to 1.33x on forward plus backward
    (CPU); with the flag
    off the code is the one before this branch existed. With it on, for ``sinh(θ/2) <= 0.5`` (the seam
    of :func:`_logmap_impl`'s displacement form) both parts are read off ``d = y_s - x_s``::

        s = (d - ⟨d, x̂⟩·x̂) + (⟨d, x̂⟩ - 2·S²·r_x)/(√c·x₀)·x̂

    which is the same vector: the boost leaves the part of ``y_s`` across ``x̂`` unchanged, and the
    component along ``x̂`` is the transport of the close-pair tangent ``d - 2·S²·x_s`` to the origin. It
    rounds at ``eps·‖d‖`` where ``perp_y`` and the radial gap behind ``S·cos φ`` round at ``eps·r_y``.
    With the flag on, in both branches the part of the perpendicular term that rounding leaves along
    ``x̂`` is measured and taken out of the radial coefficient; in the frame spelling it was ``eps·r_y``, larger than a
    close pair's whole result at large radius. Float32 against a high-precision reference on the same
    stored points, separations 1e-2 to 0.6 at scaled base radius 6-8: median relative error about
    4e-4 → 1e-5 (3e-6 for displacements across ``x̂``, 2e-5 for displacements along it), worst pair
    1.6e-2 → 6.7e-5, and no pair worse than before. A pair whose two unit directions are bitwise
    equal keeps ``perp_y``, which is exactly zero there. The numbers in the two paragraphs above were
    measured before this branch existed.

    When either scaled spatial radius is at most 1e-1, the inverse boost supplies well-conditioned
    Cartesian derivatives. Outside that neighborhood, the polar frame preserves precision near coincidence, including
    small radii.

    The preceding all-polar-frame implementation was verified against ``addition(neg(x), y)`` in
    float64 over dims 2/5/64, ``c ∈ {0.1, 0.5, 1, 3}``, random / parallel / anti-parallel /
    perpendicular operand pairs and the three degenerate cases: worst relative disagreement 2.3e-15
    on the committed oracle's scale, and against a ``np.longdouble`` reference the result was always
    inside the float64 representation floor of its own radius (worst 0.62x).

    Args:
        x: Hyperboloid point, shape (dim+1,) — the point subtracted
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Gyrovector difference ``(⊖x) ⊕ y``, shape (dim+1,)

    References:
        Chen et al. "Riemannian batch normalization: A gyro approach." arXiv:2509.07115v2, 2025, Eq. (26).
        Shi et al. "Intrinsic Lorentz Neural Network." ICLR 2026, Eq. (1).
    """
    res_s_D = _gyro_difference_spatial(x, y, c, close_pairs)
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    return jnp.concatenate([_time_slot(res_s_D, inv_c)[None], res_s_D])


def _scalar_mul(r: float | Float[Array, ""], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Scalar multiplication r ⊗ x on hyperboloid.

    Args:
        r: Scalar factor
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Scaled point r ⊗ x, shape (dim+1,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    # r ⊗ x = exp_0(r · log_0(x)) — the paper's Eq. 2 verbatim. ``_logmap_0`` already carries both
    # the geodesic radius (‖log_0 x‖ = d₀(x) by construction) and the direction, so the
    # normalize-then-rescale detour this replaced was an identity times a ``sqrt(maximum(‖v‖²,
    # MIN_NORM))`` floor. That floor pinned ‖log_0 x‖ at 3.16e-8 and made every point inside that
    # radius come back scaled by the wrong factor — invisible only while ``dist_0`` had its own,
    # larger acosh floor in front of it.
    v = _logmap_0(x, c)
    res = _expmap_0(r * v, c)
    return res


def _divisor_floor(dtype) -> float:
    """Smallest rescaling divisor of the frame's reductions: ``2**(minexp // 3)`` (2^-42 float32, 2^-340 float64).

    With it ``lo**2`` stays far above the smallest normal number, so ``(sq*lo)*lo`` with ``sq = sum((v/lo)**2)``
    is the polynomial ``sum(v**2)`` in value and in both derivatives, under forward and reverse mode: the second
    derivative ``2/lo**2`` is finite, and a cotangent times ``lo**2`` is no subnormal. (With the floor at the
    smallest normal number, the divisor of :func:`~hyperbolix.utils.math_utils.safe_norm`, a float32 Hessian
    at a norm of 1e-20 was wrong by 0.4.) A vector whose largest entry is below ``floor * sqrt(tiny)``
    (2.5e-32 float32, 1e-258 float64) loses its smallest squares; ``safe_norm`` does not.
    """
    return 2.0 ** (-((-jnp.finfo(dtype).minexp) // 3))


def _scaled_sq(v_D: Float[Array, "dim"]) -> tuple[Float[Array, ""], Float[Array, "dim"], Float[Array, ""]]:
    """``(lo, u_D, sq)`` with ``u_D = v/lo``, ``sq = sum(u_D**2)`` and ``lo`` a constant power of two near ``max|v|``.

    ``safe_norm``'s rescaled reduction with the divisor floored at :func:`_divisor_floor`. The norm is
    ``lo*sqrt(sq)``, the polynomial ``sum(v**2)`` is ``(sq*lo)*lo``: a polynomial has the right second
    derivative at the zero vector, where the square of a norm has a zero one.

    ``lo`` is a constant for autodiff. The ``stop_gradient`` sits on the vector, before ``abs`` and ``max``, so
    that no backward chain of either is traced.
    """
    scale = jnp.max(jnp.abs(jax.lax.stop_gradient(v_D)), axis=-1)
    lo = jnp.maximum(_pow2_divisor(scale), jnp.asarray(_divisor_floor(v_D.dtype), dtype=v_D.dtype))
    u_D = v_D / lo
    return lo, u_D, jnp.sum(u_D**2, axis=-1)


def _half_angle_scalars(
    half_lo: Float[Array, ""], half_sq: Float[Array, ""]
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """``(S, S rescaled, S², C)`` from ``S² = half_sq·half_lo²``, ``half_lo`` a constant power of two near ``S``.

    ``S = half_lo·√half_sq`` through a double ``where``: zero value and zero derivative where ``half_sq`` is 0 (a
    coincident pair) or subnormal (flushed to 0 on CPU anyway). ``S² = (half_sq·half_lo)·half_lo`` is the polynomial.
    ``C = hi·√(half_sq·(half_lo/hi)² + 1/hi²)``, ``hi = max(half_lo, 1)``, is ``√(1 + S²)`` in one expression for
    small and large ``S`` that never takes ``√0``, so it is smooth on every pair.

    The rescaled ``S`` takes its root of ``half_sq/k²`` in ``[1, 4)``, ``k = 2^⌊log2 √half_sq⌋`` (``k ≥ √tiny``
    keeps ``k²`` normal; ``k = 1`` at 0, inf and NaN). Powers of two scale exactly, so its value and derivatives
    equal those of ``S``, but the root's second derivative stays finite at a tiny ``half_sq``, where ``S``'s
    overflows (a point within 1e-26 of a partner at the origin, float32). The arms that take ``arcsinh(S)`` in
    closed form read it, and they are not selected there: an unselected arm multiplied the overflow by its zero
    cotangent (NaN Hessian). ``dist`` reads ``S``: in its selected arm the rescaled root makes ``jacfwd(jacfwd)``
    overflow up to 1e-19.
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
    """``S = sinh(θ/2)`` and ``C = cosh(θ/2)``, ``θ = √c·d(x, y)``, of a hyperboloid point pair (see :func:`_half_angle`).

    Read by ``_dist_stable``, ``_dist_stable_smoothened``, ``_sqdist``, ``_dist_squared`` and the displacement arm of
    ``_logmap_impl``. ``NamedTuple`` is a pytree, so this is jit- and vmap-clean and costs nothing at trace time.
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

    Dimension key:
        D: spatial dim

    **The form.** On the sheet ``c·x₀² - c·‖x_s‖² = 1``::

        S² = g² + k²·‖w‖²,   g = (x₀ - y₀)/(2·√x₀·√y₀),   k = √c·√x₀·√y₀/2,   w = x_s/x₀ - y_s/y₀

    (``w`` is the chord of the two points in the Beltrami-Klein model, scaled by ``√c``). Both terms are
    non-negative and nothing is a square root of a spatial norm, so ``S²`` is analytic at the origin, at a
    coincident pair (where its Hessian is ``c/2`` times the Minkowski metric of ``dx - dy``) and on every ray.

    **Time coordinates from the spatial parts.** Each point is read as ``u = x_s/lo`` and ``sq = ‖u‖²``
    (:func:`_scaled_sq`, ``lo`` a constant power of two near ``max|x_s|``), and ``x₀ = √(1/c + ‖x_s‖²)`` enters
    only as ``a = lo/x₀ = 1/√(sq + 1/(c·lo²))``, at most 1 (``√c·lo`` at the origin). So the result is that of the
    projected points, smooth at the origin, and its gradient with respect to a stored time coordinate is 0. The
    stored time coordinates are read only so that a non-finite one stays loud (below).

    **The radial gap** is not a difference of time coordinates (it cancels for a close pair) but of the spatial
    sums of squares, through ``x₀ - y₀ = (r_x² - r_y²)/(x₀ + y₀)``::

        δ = 1/x₀ - 1/y₀ = t_y - t_x,   t_x = r_x²/(x₀·y₀·(x₀ + y₀)) = (sq_x·a_x²)/(1 + y₀/x₀) · (1/y₀)

    every factor at most 1 (``1/y₀`` at most ``√c``), and ``g = -δ·√x₀·√y₀/2``. No factor overflows and no
    divisor of a derivative exceeds ``1 + y₀/x₀``, for a partner up to the float32 coordinate limit.

    **The chord** is the difference of two per-point arrays, ``w = x_s/x₀ - y_s/y₀`` with ``x_s/x₀ = u_x/√(sq_x +
    1/(c·lo_x²))``, plain autodiff. Each quotient is one division: a product with a reciprocal would be contracted
    with the subtraction into a fused multiply-add, which breaks ``w(y, x) == -w(x, y)`` and leaves a rounding residue
    at ``x = y``, and on a coordinate axis ``m/√(m·m)`` is exactly 1 where ``(1/m)·m`` need not be. So ``S`` is bitwise
    symmetric, a coincident pair gives ``w = 0`` exactly (value 0, gradient 0), and two points on one coordinate axis
    give ``w = 0`` exactly once both quotients round to ±1, past a scaled radius of about 9 in float32. Each quotient
    has norm ``tanh`` of the point's scaled radius, below 1, the derivatives are those of the plain expression at
    every order, and the gradient is continuous everywhere. Under a vmap over all pairs of two point sets the
    quotients stay one array per point, and only the per-pair difference is recomputed inside the reductions over
    ``w``.

    **Non-finite inputs.** A stored time coordinate that is ``±inf`` or NaN replaces ``g`` by ``±inf`` (exactly one
    point infinitely far) or NaN (two, or a NaN), so ``S`` is not finite. A NaN spatial entry or ``c`` gives NaN.

    **Accuracy.** Each quotient is rounded to ``eps/2`` relative, so a close pair is resolved to about
    ``eps·r/‖x_s - y_s‖``, ``r`` the spatial norm: the stored points' own rounding, at every radius. The rounding of
    ``w`` enters ``S`` multiplied by ``k ≈ e^((a+b)/2)/2`` (``a``, ``b`` the scaled radii), in quadrature with ``g``.
    For two points on a generic ray, where ``S`` is ``|g|`` and ``w`` is a rounding residue, the float32 relative error
    grows as ``(eps·e^a)²/(4·S²)``: for two points a unit apart (median / max, ``c = 1`` and 0.1) 4e-7 / 6e-6 at
    ``a = 10``, 3e-6 / 4e-5 at 11, 2e-5 / 3e-4 at 12, 2e-4 / 2e-3 at 13, 1e-3 / 1e-2 at 14. On a coordinate axis the
    error stays below 2e-7 from ``a = 6`` to 16. Past the float32 storage floor (``a ≈ 16.6``) the result is no
    longer accurate for pairs on a generic ray.

    **Limits.** The rebuilt time coordinate divides by ``c·lo²``, ``lo`` the power of two near a point's largest
    spatial entry (at least ``2^-42`` float32, ``2^-340`` float64, and 1 at the exact origin), so under ``jit``
    ``dist`` and its gradient are NaN once ``c·lo²`` falls below the smallest normal number (eagerly once its
    reciprocal overflows, about 4 times lower). In float32 that is ``c`` below 2.2e-13 for a point whose largest
    spatial entry is under 2.3e-13, below 1.8e-37 at spatial norm 0.8, and a subnormal ``c`` at the exact origin; in
    float64, ``c`` below about 1e-103 for a point within ``2^-340`` of the origin. A spatial part whose largest entry
    is below ``2.5e-32`` (float32, ``1e-258`` float64) loses its smallest squares (:func:`_divisor_floor`), and
    ``dist`` against a point at the origin returns 0 with every derivative 0, the derivatives of the value returned.
    The Hessian of ``dist`` against a point at the origin, whose true size is ``1/r``, overflows in its intermediates
    under forward over reverse (``jax.hessian``) and forward over forward for a spatial part from about 3e-32 to
    6e-26 (float32; 1e-256 to 7e-206 float64). Reverse over reverse is finite there.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        The :class:`_HalfAngle` of the pair.
    """
    dtype = x.dtype
    sg = jax.lax.stop_gradient
    c = jnp.asarray(c, dtype=dtype)
    sqrt_c = jnp.sqrt(c)
    one = jnp.ones((), dtype=dtype)
    x_time, y_time = x[0], y[0]

    # u = x_s/lo, sq = ‖u‖², a = lo/x₀ with x₀ = √(1/c + ‖x_s‖²) rebuilt from sq. Not `rsqrt`: its derivative forms
    # rsqrt(z)/z, subnormal in float32 near the origin (a ≈ √c·lo, lo down to 2^-42).
    lo_x, u_x_D, sq_x = _scaled_sq(x[1:])
    lo_y, u_y_D, sq_y = _scaled_sq(y[1:])
    inv_c = one / c
    root_x = jnp.sqrt(sq_x + inv_c / (lo_x * lo_x))  # x₀/lo
    root_y = jnp.sqrt(sq_y + inv_c / (lo_y * lo_y))
    a_x, a_y = one / root_x, one / root_y
    x0, y0 = lo_x / a_x, lo_y / a_y
    inv_x0, inv_y0 = a_x / lo_x, a_y / lo_y

    # δ = 1/x₀ - 1/y₀ from the sums of squares (see the docstring). Each term ends in a division: a product would be
    # contracted with the subtraction into a fused multiply-add, which leaves its rounding residue at x = y.
    t_x = ((sq_x * a_x * a_x) * inv_y0) / (one + y0 * inv_x0)
    t_y = ((sq_y * a_y * a_y) * inv_x0) / (one + x0 * inv_y0)
    inv_gap = t_y - t_x

    # w = x_s/x₀ - y_s/y₀, the difference of two per-point arrays. Each ends in a division: a product would be
    # contracted with the subtraction into a fused multiply-add, which breaks w(y, x) == -w(x, y) and leaves a rounding
    # residue at x = y.
    klein_x_D = u_x_D / root_x
    klein_y_D = u_y_D / root_y
    w_D = klein_x_D - klein_y_D

    # A coincident pair (bitwise-equal spatial parts) gets the gap and the chord exactly 0 in value, their derivatives
    # unchanged (`v - sg(v)`). XLA:GPU lowers the same per-point expression differently by kernel context (an
    # in-kernel `1/sqrt` becomes `rsqrt`, a loaded root is divided), so the two operands' chains need not agree there.
    same = jnp.all(x[1:] == y[1:])  # False on NaN
    inv_gap = jnp.where(same, inv_gap - sg(inv_gap), inv_gap)
    w_D = jnp.where(same, w_D - sg(w_D), w_D)

    # ‖w‖² = (sq_w·lo)·lo, `lo` the constant power of two near max|w|
    floor = jnp.asarray(_divisor_floor(dtype), dtype=dtype)
    lo, _, sq_w = _scaled_sq(w_D)

    # S² = g² + (k·lo)²·sq_w, rescaled by the constant power of two `half_lo` near S. The gap's sign is not used.
    root = jnp.sqrt(x0) * jnp.sqrt(y0)
    loud = jnp.where(x_time < y_time, jnp.inf, jnp.where(x_time > y_time, -jnp.inf, jnp.nan))
    gap = jnp.where(jnp.isfinite(x_time) & jnp.isfinite(y_time), (0.5 * root) * inv_gap, loud)
    k_lo = ((0.5 * sqrt_c) * root) * lo
    q_est = sg(k_lo * jnp.sqrt(sq_w))
    half_lo = jnp.maximum(_pow2_divisor(jnp.maximum(q_est, jnp.abs(sg(gap)))), floor)
    half_sq = (gap / half_lo) ** 2 + ((k_lo / half_lo) * sq_w) * (k_lo / half_lo)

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
    """Polar decomposition of a hyperboloid point pair whose points are both away from the origin (see :func:`_polar_frame`).

    Read by ``_logmap_direction``, the frame arm of ``_logmap_impl``, ``_gyro_difference_spatial`` and
    ``_ptransp_spatial``. ``NamedTuple`` is a pytree, so this is jit- and vmap-clean and costs nothing at trace time.

    Dimension key:
        D: spatial dim
    """

    sqrt_c: Float[Array, ""]
    # --- per point; `_ptransp_spatial` reads these, each only for a point outside the near region
    r_x: Float[Array, ""]  # ‖x_s‖ = sinh(a)/√c
    r_y: Float[Array, ""]
    r_x_pos: Float[Array, ""]  # max(r_x, MIN_NORM)
    r_y_pos: Float[Array, ""]
    x_hat_D: Float[Array, "dim"]  # x_s / r_x_pos (zero vector at the origin)
    y_hat_D: Float[Array, "dim"]
    x_time: Float[Array, ""]  # x₀ = cosh(a)/√c, the stored time coordinate
    sinh_half_gap: Float[Array, ""]  # P = sinh((a - b)/2); ±inf or NaN for an overflowed time coordinate
    # --- regions
    pair_near: Array  # either scaled spatial radius at most _NEAR_ORIGIN
    near_sel: Array  # pair_near and no overflowed time coordinate: every reader takes another form
    # --- the unit vectors and their chord; divisor 1 for a near point where near_sel
    x_dir_D: Float[Array, "dim"]  # x_s / r_x_dir
    y_dir_D: Float[Array, "dim"]
    w_D: Float[Array, "dim"]  # x̂ - ŷ
    r_x_dir: Float[Array, ""]  # r_x_pos, or 1 where near_sel and x is near the origin
    r_y_dir: Float[Array, ""]
    q_scale: Float[Array, ""]  # k = √c·√r_x·√r_y/2
    chord_sq: Float[Array, ""]  # ‖x̂ - ŷ‖² as a sum of squares
    # --- S = sinh(θ/2) and C = cosh(θ/2), θ = √c·d(x, y)
    sinh_half_sq: Float[Array, ""]  # S², a polynomial in the chord and P
    sinh_half: Float[Array, ""]  # S; zero value and zero derivative at a coincident pair
    sinh_half_rescaled: Float[Array, ""]  # S, with a second derivative that stays finite at a tiny S
    cosh_half: Float[Array, ""]  # C = sqrt(1 + S²), smooth on every pair


def _polar_frame(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> _PolarFrame:
    """Polar decomposition of the pair ``(x, y)`` for the maps: radial gap, unit directions, chord, ``S`` and ``C``.

    Dimension key:
        D: spatial dim

    Notation: ``a = asinh(√c·r_x)`` and ``b`` the scaled radii (``sinh a = √c·r_x``, ``cosh a = √c·x₀``),
    ``θ = √c·d(x, y)``, ``S = sinh(θ/2)``, ``C = cosh(θ/2)``, ``P = sinh((a - b)/2)``, ``x̂ = x_s/r_x``.

    **The problem.** Every ambient-chart formula built on ``⟨x, y⟩_L = -x₀y₀ + ⟨x_s, y_s⟩`` subtracts two
    positive numbers of size ``e^(a+b)/(4c)`` to obtain ``cosh(θ)/c``. The surviving significand is
    ``e^(a + b - θ)`` times smaller than the operands (twice the Gromov product), so all precision is gone
    once ``a + b - θ`` exceeds ``ln(1/eps)``: 15.9 in float32, 36.0 in float64.

    **The decomposition** (both scaled spatial radii ``√c·r`` above ``_NEAR_ORIGIN``): the hyperbolic haversine
    sum, two non-negative terms, from ``cosh θ = cosh a cosh b - sinh a sinh b cos ψ``::

        S² = P² + k²·‖x̂ - ŷ‖²,      k = √c·√r_x·√r_y/2

    The squared chord is a sum of squares, never the square of a norm: a norm has zero gradient and zero
    Hessian at the zero vector, so its square has Hessian 0 where the true one is ``2·I``, on every pair whose
    unit vectors are bitwise equal (``y = x``, ``y_s = 2^k·x_s``). The maps need the unit directions and ``P``
    themselves, which is why they read this frame; the distances read :func:`_half_angle`, which needs neither.

    **A pair with a point near the origin** (``near_sel``) takes another form in every reader: the Cartesian chart
    in ``_gyro_difference_spatial``, the displacement form in ``_logmap_impl``, the Cartesian or hybrid form in
    ``_ptransp_spatial``. Its frame scalars are computed with the divisor 1 in place of the radius of a point near the
    origin (a scalar select; a far partner keeps its own radius), so that the first and second derivatives through
    the unselected arm stay finite at any radius.

    **What is computed.** Three rescaled reductions (:func:`_scaled_sq`): one per point (its norm) and one of
    ``x̂ - ŷ``. Everything after the reductions is scalar (:func:`_half_angle_scalars`).

    **Operation orderings of P that are load-bearing** (each measured):

    * ``P = ½·(u_x - u_y)/(√u_x·√u_y)`` with ``u_x = x₀ + r_x`` (``e^a = √c·u_x``), and ``√u_x``, ``√u_y``
      taken separately: ``u_x·u_y = e^(a+b)/c`` overflows float32 once ``a + b > 88.72`` at ``c = 1``.
    * The numerator is built from the spatial radii, ``u_x - u_y = (r_x - r_y)·(1 + (r_x + r_y)/(x₀ + y₀))``,
      through the on-sheet identity ``x₀ - y₀ = (r_x² - r_y²)/(x₀ + y₀)``. ``x₀`` is stored with absolute
      error ``eps·x₀``, so subtracting the ``u``'s directly loses ``O(eps/r)`` relative on ``P`` near the
      origin; the radii subtract exactly (Sterbenz) when close, and the bracket runs from 1 to 2. It is also
      bitwise antisymmetric under swapping ``x`` and ``y`` (``k`` is grouped ``√r_x·√r_y`` for the same reason).
    * A point past the dtype's representable radius has ``x₀ = inf``. When exactly one point has overflowed,
      ``P = ±inf``; when both have, ``P`` is NaN. The branch tests ``isinf`` on ``u_x``, ``u_y`` and both time
      coordinates, so ``x₀ = -inf``, which the floor on ``u`` would turn into a finite value, is caught too, and a
      NaN input stays NaN. Such a pair keeps this frame in ``_gyro_difference_spatial`` (``near_sel`` excludes it);
      ``_logmap_impl`` and ``_ptransp_spatial`` select their form without testing for an overflowed coordinate.

    ``r_x``, ``r_x_pos``, ``x_hat_D``, ``x_time`` and ``sinh_half_gap`` keep these operations because
    :func:`_ptransp_spatial` reads them, also for a pair with a point near the origin. A spatial part whose largest
    entry is below ``2.5e-32`` (float32, ``1e-258`` float64) loses its smallest squares (:func:`_divisor_floor`). A
    radius below about 7e-23 (float32; 1e-179 float64) carries no derivative; only the frame scalars of a near pair
    and the unselected regions of ``_ptransp_spatial`` read it.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        The shared :class:`_PolarFrame`.
    """
    dtype = x.dtype
    c = jnp.asarray(c, dtype=dtype)
    sqrt_c = jnp.sqrt(c)
    x_time, y_time = x[0], y[0]
    x_s_D, y_s_D = x[1:], y[1:]
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    # A point whose `sq` is below floor**1.5 has radius below floor**1.75 (2^-73.5 float32, 2^-595 float64): it is near
    # the origin at every finite c. Its radius feeds only scalars that are not selected.
    tiny_sq = _divisor_floor(dtype) ** 1.5

    def radius(v_s_D):
        lo, _, sq = _scaled_sq(v_s_D)
        # The double `where` tests `sq` itself, not the zero vector: `sq` underflows to 0 below a largest entry of
        # 2.5e-32 (float32). Below `tiny_sq` the root reads `sq` through `stop_gradient`: the second derivative of
        # `sqrt(sq)` overflows there, and an unselected scalar turned it into a NaN derivative. Same value.
        zero_sq = sq == 0.0
        safe_sq = jnp.where(zero_sq, one, sq)
        r = jnp.where(zero_sq, zero, lo * jnp.sqrt(jnp.where(sq < tiny_sq, jax.lax.stop_gradient(safe_sq), safe_sq)))
        near = sqrt_c * jax.lax.stop_gradient(r) <= _NEAR_ORIGIN  # False on NaN
        return r, near

    r_x, x_near = radius(x_s_D)
    r_y, y_near = radius(y_s_D)
    pair_near = x_near | y_near

    # --- radial gap, on the stored time coordinates -------------------------------------------------------
    r_x_pos = floor_at(r_x, MIN_NORM)
    r_y_pos = floor_at(r_y, MIN_NORM)
    u_x = floor_at(x_time + r_x, MIN_NORM)
    u_y = floor_at(y_time + r_y, MIN_NORM)
    time_sum = floor_at(x_time + y_time, MIN_NORM)
    u_gap = (r_x - r_y) * (1.0 + (r_x + r_y) / time_sum)
    # x₀ = -inf is tested on the time coordinates: the floor on u turns it into a finite MIN_NORM.
    overflowed = jnp.isinf(u_x) | jnp.isinf(u_y) | jnp.isinf(x_time) | jnp.isinf(y_time)
    sinh_half_gap = jnp.where(
        overflowed,
        jnp.where(u_x > u_y, jnp.inf, jnp.where(u_x < u_y, -jnp.inf, jnp.nan)),
        0.5 * u_gap / (jnp.sqrt(u_x) * jnp.sqrt(u_y)),
    )
    x_hat_D = x_s_D / r_x_pos
    y_hat_D = y_s_D / r_y_pos

    # --- unit vectors and chord; divisor 1 in a pair that every reader takes elsewhere ------------------------
    near_sel = pair_near & ~overflowed
    # Divisor 1 only for the point near the origin: a far partner keeps its own radius, or its unselected products
    # reach ‖y_s‖³ and overflow float32 past scaled radius 30 (a NaN gradient through the select).
    r_x_dir = jnp.where(near_sel & x_near, one, r_x_pos)
    r_y_dir = jnp.where(near_sel & y_near, one, r_y_pos)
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
        r_x=r_x,
        r_y=r_y,
        r_x_pos=r_x_pos,
        r_y_pos=r_y_pos,
        x_hat_D=x_hat_D,
        y_hat_D=y_hat_D,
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
    """Cancellation-free geodesic distance, ``d = 2·arcsinh(S)/√c`` with ``S = sinh(θ/2)`` of :func:`_half_angle`.

    No ``acosh``, no domain clamp and no resolution floor: ``arcsinh`` is exact near 0, where the ``acosh``
    form's ``1 + 10·eps`` clamp made every distance below ~1.5e-3 (float32) unrepresentable. ``asinh`` is the
    overflow-safe wrapper of ``hyperbolix.utils.math_utils`` (derivative ``1/hypot(1, S)``).

    At a coincident pair ``w = 0`` exactly, hence ``S = 0``, ``d = 0``, and gradient 0 and Hessian 0.
    ``d`` is not differentiable there (a cone), and 0 is the finite, direction-free choice. Consequently
    ``dist(x, y)**2`` has Hessian 0 at ``y = x``, where the true one is twice the metric: for second
    derivatives of a squared distance use :func:`_dist_squared` (``Hyperboloid.sqdist``).
    """
    half = _half_angle(x, y, c)
    return 2.0 * asinh(half.sinh_half) / half.sqrt_c


def _dist_stable_smoothened(
    x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, ""]:
    """:func:`_dist_stable` with a strictly positive floor: ``S`` is replaced by ``√(S² + ε²)``, ``ε = 10·eps``.

    The floor ``2·arcsinh(ε)/√c`` is ≈ 2.4e-6 (float32) / 4.4e-15 (float64): a distance that is never exactly
    zero, smooth through a coincident pair. In quadrature the perturbation is ``O(ε²/S)``, invisible above the
    floor. ``S²`` enters as the polynomial of :func:`_half_angle`, rescaled by ``m = max(half_lo, 2^⌊log2 ε⌋)``
    (``half_lo`` is that function's power-of-two scale of ``S``) so no square under- or overflows.

    ``smooth_clamp_min`` is deliberately not used: its softplus remainder adds ``log(2)/β = 0.0139`` at the
    clamp point and never decays, so it would shift every distance by ~0.028.
    """
    half = _half_angle(x, y, c)
    eps_py = 10.0 * float(jnp.finfo(x.dtype).eps)
    eps = jnp.asarray(eps_py, dtype=x.dtype)
    m = jnp.maximum(half.half_lo, jnp.asarray(2.0 ** math.floor(math.log2(eps_py)), dtype=x.dtype))
    sinh_half_floored = m * jnp.sqrt(half.half_sq * (half.half_lo / m) ** 2 + (eps / m) ** 2)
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
    """Compute geodesic distance between hyperboloid points.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
        smoothed: Static Python bool. ``True`` selects :func:`_dist_stable_smoothened` (a strictly
            positive floor), ``False`` :func:`_dist_stable`. A traced value raises at trace time.

    Returns:
        Geodesic distance d(x, y), scalar

    References:
        Nickel & Kiela. "Poincaré embeddings for learning hierarchical representations." NeurIPS 2017.
    """
    if _validate_smoothed(smoothed):
        return _dist_stable_smoothened(x, y, c)
    return _dist_stable(x, y, c)


def _sqdist(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared Lorentzian distance between hyperboloid points.

    Computes the squared Lorentzian distance of Law et al. (2019):

        d_L²(x, y) = -2/c - 2 * ⟨x, y⟩_L

    evaluated **cancellation-free** as ``d_L² = (4/c)·sinh²(θ/2) = 4·S²/c`` with ``S = sinh(θ/2)``,
    ``θ = √c·d(x, y)``, of :func:`_half_angle`. The two expressions
    are algebraically identical on the manifold, but the literal one subtracts two positive numbers
    of size ``e^(a+b)/(2c)`` to obtain a result of size ``e^θ/c`` and so loses all precision past
    the ``ln(1/eps)`` Gromov-product threshold described in :func:`_polar_frame`. ``S²`` is a
    polynomial, not the square of a norm, so the result is non-negative by construction, exactly 0 at
    ``x == y``, and its Hessian is right there (twice the Minkowski metric of ``dx - dy``) and on every ray.

    This is **not** the square of the geodesic distance :func:`_dist` (that is :func:`_dist_squared`,
    ``Hyperboloid.sqdist``). Since ⟨x,x⟩_L = ⟨y,y⟩_L =
    -1/c on the manifold, the two are related by a monotone closed form:

        d_L²(x, y) = (2/c) * (cosh(√c * d(x, y)) - 1) = (4/c) * sinh²(√c * d(x, y) / 2)

    so it is zero iff x == y, non-negative, symmetric, and strictly increasing in the geodesic
    distance d(x, y). That makes it a drop-in dissimilarity wherever a *monotone* distance proxy
    suffices (contrastive / commitment / k-NN / attention scores).

    Unlike :func:`_dist` it is smooth at ``x == y`` (no infinite-gradient knee). The trade-off: it is
    not a true metric (no triangle inequality); use :func:`_dist` when the geodesic length itself is
    required.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Squared Lorentzian distance d_L²(x, y), scalar

    References:
        Law et al. "Lorentzian Distance Learning for Hyperbolic Representations." ICML 2019.
    """
    # d_L² = ||x - y||²_L = (4/c)·sinh²(θ/2). Non-negative by construction — no clip needed.
    half = _half_angle(x, y, c)
    return 4.0 * half.sinh_half_sq / jnp.asarray(c, dtype=x.dtype)


def _dist_squared(x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Squared geodesic distance ``d(x, y)² = (4/c)·arcsinh(S)²``, ``S = sinh(θ/2)`` of :func:`_half_angle`.

    ``d²`` is smooth at a coincident pair (its Hessian there is twice the metric) although ``d`` is not, and
    no autodiff of ``dist(x, y)**2`` can return that Hessian: it is ``2·d·H(d) + 2·∇d ∇dᵀ`` with ``d = 0`` and
    the zero gradient :func:`_dist_stable` returns there. Below the series seam (``S² < 1/16``) it is therefore
    ``S²·asinhc(S)²`` with ``S²`` the polynomial of :func:`_half_angle` and ``asinhc(S) = arcsinh(S)/S`` the
    Maclaurin series in ``S²`` (:func:`~hyperbolix.utils.math_utils._arsinhc`), so the value is exactly 0 at
    ``x == y`` and every derivative is right on every pair, at the origin and on every ray. Above the seam it is
    ``arcsinh(S)²``, whose derivatives are those of :func:`_dist_stable`: ``S²`` and ``1/S²`` leave the float32
    range before ``d²`` does (``S² > 8.5e37`` once ``θ > 88.7``), and a ``c`` partial or a cotangent formed through
    them would overflow. The two arms are selected by a double ``where``, so the unselected one gets a safe
    argument. The factor ``4/c`` comes last: ``(4/c)·S²`` alone overflows float32 where ``d²`` is about 7,900
    (``θ = 88.7`` at ``c = 1``).
    Everything after :func:`_half_angle` is scalar and is recomputed in the backward pass, not saved
    (:func:`_dist_squared_tail`).

    Args:
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Squared geodesic distance ``d(x, y)²``, scalar
    """
    half = _half_angle(x, y, c)
    return _dist_squared_tail(half.half_lo, half.half_sq, jnp.asarray(c, dtype=x.dtype))


@functools.partial(jax.checkpoint, prevent_cse=False)
def _dist_squared_tail(half_lo: Float[Array, ""], half_sq: Float[Array, ""], c: Float[Array, ""]) -> Float[Array, ""]:
    """The scalar part of :func:`_dist_squared` from ``(half_lo, half_sq, c)``, recomputed in the backward pass.

    The checkpoint saves only the three inputs. Without it reverse mode saves about 30 per-pair values more (the
    series terms, both arms, their masks), and a gradient taken through a ``lax.scan`` stacks every saved value over
    the iterations. Measured on an A100 (batch 2,048, float32, one gradient through 64 chained calls, with respect
    to both points): with the checkpoint the gradient takes 0.72 (width 64) and 0.81 (width 512) of the time it takes
    without. A training step that calls the function once gains nothing from the checkpoint; its gain comes from
    :func:`~hyperbolix.utils.math_utils._arsinhc_series`. No ``optimization_barrier``, since ``prevent_cse`` is off.

    Against the tail evaluated inline through ``_arsinhc``, values and reverse-mode gradients are the same bit for
    bit on CPU (120,000 pairs per dtype). Forward-mode first derivatives differ by a few ulp (largest seen: 13 in
    float32, 3 in float64), which comes from the series helper, and second derivatives differ at rounding level.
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
    """Geodesic radius read off the *spatial* part: ``d₀ = arcsinh(√c·‖x_s‖)/√c``.

    On the upper sheet ``√c·x₀ = sqrt(1 + c·‖x_s‖²)``, so ``acosh(√c·x₀) = arcsinh(√c·‖x_s‖)``
    exactly — the same number, obtained from the coordinate that still resolves it near the origin.
    The ``x₀`` route cannot: ``x₀ = cosh(√c·d)/√c ≈ (1 + c·d²/2)/√c`` stores ``d`` only to
    ``sqrt(eps)`` resolution (relative error ``eps/(2·c·d²)``), and ``acosh``'s ``1 + 10·eps``
    domain clamp then flattens every radius below ``sqrt(20·eps)/√c`` — 1.5e-3 in float32 — onto
    that one value. Measured at ``c = 1``, float32, dim 8 (median relative error, old acosh form →
    this):
    1.5e3 → 2.5e-9 at ``r = 1e-6``, 5.4e-1 → 9.8e-8 at 1e-3, 5.0e-4 → 2.7e-8 at 1e-2, 3.5e-6 →
    1.8e-8 at 0.1 (the ``eps/(2·c·d²)`` term), and ≤7.1e-8 → ≤5.2e-8 over ``r ∈ [1, 40]``
    (A100, jax 0.9.1).

    ``arcsinh`` needs no domain clamp (its argument is a norm, so the whole real half-line is
    valid) and its derivative ``1/sqrt(1 + u²)`` is bounded by 1 everywhere, so the singularity
    that motivated the old soft clamp is gone rather than smoothed.
    :func:`_norm` supplies the exactly-zero value *and* exactly-zero VJP at the origin, which is
    what keeps ``jax.grad(dist_0)`` finite there without a ``where``-guard.

    Reads only ``x_s``: an off-sheet input gets the radius of its :func:`_proj` projection, which
    is the same source of truth ``_proj`` itself uses (it reconstructs ``x₀`` from ``x_s``) and
    what ``ProperVelocity._dist_0`` already does.
    """
    sqrt_c = jnp.sqrt(c)
    # One reduction (:func:`_norm` = ``safe_sqrt(sum(x_s**2))``); the spatial part can be exactly
    # zero at the origin, which is why it is `safe_sqrt` rather than a plain `sqrt`. `sum(x_s**2)`
    # overflows float32 past coordinate 1.8e19 — geodesic radius ~45 at c = 1, ~139 at c = 0.1 — and
    # a network whose points sit there is already diverging. It propagates as `inf`, the intended
    # signal, and `arcsinh(inf) = inf` is the correct limit.
    return asinh(sqrt_c * _norm(x[1:])) / sqrt_c


def _dist_0_stable_smoothened(x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """:func:`_dist_0_stable` with a strictly-positive floor: the radius becomes ``hypot(u, ε)``.

    ``ε = 20·eps`` puts the floor at ``arcsinh(20·eps)/√c`` ≈ 2.4e-6 (float32) / 4.4e-15
    (float64) — to first order the pairwise smoothened arm's ``2·arcsinh(10·eps)/√c``, so the two
    smoothened arms agree on what "never exactly zero" means. Applied in quadrature like
    :func:`_dist_stable_smoothened`, the perturbation is ``O(ε²/u)`` and invisible above the floor.

    ``smooth_clamp_min`` (the old approach) is deliberately not used: its ``log(2)/β``
    softplus remainder put a **0.16632/√c** floor under every non-origin point in *both* dtypes.
    """
    sqrt_c = jnp.sqrt(c)
    eps = 20.0 * float(jnp.finfo(x.dtype).eps)
    # Same one-reduction radius as :func:`_dist_0_stable`; the scalar `safe_hypot` that applies the
    # ε floor stays (it composes two already-reduced scalars, so it costs no extra pass).
    radius_floored = safe_hypot(sqrt_c * _norm(x[1:]), jnp.asarray(eps, dtype=x.dtype))
    return asinh(radius_floored) / sqrt_c


def _dist_0(x: Float[Array, "dim_plus_1"], c: ScalarCurvature, smoothed: bool = False) -> Float[Array, ""]:
    """Compute geodesic distance from hyperboloid origin.

    Both arms read the geodesic radius off the **spatial** part ``x_s`` and ignore ``x₀``; an
    off-sheet input therefore gets the radius of its :func:`_proj` projection. A raw
    ``jax.grad(dist_0)`` consequently has its support on ``x_s`` rather than on ``x₀``; the two
    differ by a multiple of the constraint normal, so after :func:`_egrad2rgrad` /
    :func:`_tangent_proj` the Riemannian gradient is identical and optimizers are unaffected.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
        smoothed: Static Python bool; ``True`` selects :func:`_dist_0_stable_smoothened`.

    Returns:
        Geodesic distance d(origin, x), scalar

    References:
        Nickel & Kiela. "Poincaré embeddings for learning hierarchical representations." NeurIPS 2017.
    """
    if _validate_smoothed(smoothed):
        return _dist_0_stable_smoothened(x, c)
    return _dist_0_stable(x, c)


def _expmap_spatial(v_s_D: Float[Array, "dim"], x_A: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Spatial part of ``exp_x(v)``; :func:`_expmap` adds the time slot, proper velocity returns this as is.

    The Cartesian form ``cosh(θ)·x_s + sinhc(θ)·v_s`` with ``sinhc(θ) = sinh(θ)/θ`` and ``θ = √c·‖v‖_x``, where
    ``cosh`` and ``sinhc`` are the smooth functions :func:`~hyperbolix.utils.math_utils._cosh_sqrt` and
    :func:`~hyperbolix.utils.math_utils._sinhc` of the polynomial ``θ²``::

        θ² = c·‖u‖²                 if √c·r_x <= 0.1,   u = PT_{x→origin}(v) (:func:`_tangent_at_origin_cartesian`)
           = c·‖perp‖² + τ²         otherwise,          v_s = rho·x̂ + perp,  τ = rho/x₀

    Nothing divides by ``‖v‖`` and no direction is normalized, so every derivative is finite and right at
    ``v = 0`` and for tiny tangents. The sums of squares are plain (``_sqnorm``): the rescaled
    ``_safe_sq_norm_and_norm`` multiplies by a subnormal divisor squared for a float32 norm below 1e-19,
    which costs the second derivative its digits; a tangent longer than 1.8e19 is not a use. Both forms of
    ``θ²`` are sums of non-negative terms (``τ²`` is ``c`` times the squared radial component), so the
    geodesic length does not cancel; the near-origin form keeps the base-point Jacobian accurate where
    the split's ``x̂`` changes at a rate ``1/r_x`` (see :func:`_tangent_at_origin_cartesian`).

    Args:
        v_s_D: Spatial part of a tangent vector at x, shape (dim,)
        x_A: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Spatial part of ``exp_x(v)``, shape (dim,)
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
    # tau = sqrt(c) * (intrinsic radial component): <v, e_out>_x = rho/(sqrt(c)*x0). On the sheet
    # x0 >= 1/sqrt(c), so the floor only guards an all-zero "point" (as in `_tangent_norm`).
    tau = rho / floor_at(x_time, MIN_NORM)
    perp_sq = _sqnorm(perp_D)

    # theta**2 = c*||v||_x**2 as a polynomial in v: split form away from the origin, and the Cartesian
    # transport to the origin near it (`_tangent_norm`'s two arms, squared instead of rooted).
    u_D = _tangent_at_origin_cartesian(v_s_D, x_A, near_origin, c)
    u_sq = _sqnorm(u_D)
    theta_sq = jnp.where(near_origin, c * u_sq, c * perp_sq + tau * tau)

    cosh_theta = _cosh_sqrt(theta_sq)
    sinhc_theta = _sinhc(theta_sq)
    return cosh_theta * x_s_D + sinhc_theta * v_s_D


def _expmap(v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Exponential map: map tangent vector v at point x to manifold.

    ``exp_x(v) = cosh(θ)·x + sinhc(θ)·v`` with ``θ = √c·‖v‖_x``: the spatial part comes from
    :func:`_expmap_spatial`, and the time slot is rebuilt from it (the reduction :func:`_proj` performs).
    ``v₀`` is never read.

    The geodesic length is a sum of two non-negative terms (see :func:`_expmap_spatial`). The literal
    ``sqrt(⟨v, v⟩_L)`` subtracts two numbers of size ``(cosh(a)·‖v‖)²``: measured in float32 at ``c = 1``
    on the exact unit radial tangent scaled to Riemannian norm 1e-3, it returns 8.457e-4 at ``a = 8`` and
    **exactly 0** from ``a = 11`` on, where the map silently degenerates into ``x + v``.

    Since 1.7.0, ``θ²`` enters as a polynomial in ``v`` into the smooth ``cosh(√·)`` and ``sinh(√·)/√·``,
    instead of the floored norm ``θ`` dividing ``sinh(θ)·v``. Values move by rounding; the second
    derivatives at ``v = 0`` and for tiny tangents, which were NaN in float32 (tangent norms up to 1e-13,
    every base point) and wrong in float64 (relative error 1.0 at ``v = 0`` to 1e-15 away from the origin),
    and at an exactly radial tangent of any length, whose component across ``x̂`` is exactly 0 in floating
    point (1.6.0 took ``safe_norm`` of it; relative error 0.3 to 1.0, both dtypes), are finite and right
    in both dtypes. The Jacobian at ``x`` = origin, ``v = 0`` is the identity for
    every ``c``, pinned by ``tests/test_manifold_oracles.py::
    test_hyperboloid_expmap_at_the_origin_has_the_identity_jacobian``.

    The coordinate along the base point's ray, ``cosh(θ)·r_x + sinhc(θ)·rho``, still cancels for a long
    inward step. For a base point in a general direction that loss is below the conditioning of the step
    itself (``eps·e^(a+θ)/4``); only inputs aligned with a coordinate axis see it.

    Args:
        v: Tangent vector at x, shape (dim+1,); the time slot is ignored
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Point exp_x(v), shape (dim+1,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    res_s_D = _expmap_spatial(v[1:], x, c)
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(c, dtype=x.dtype)
    return jnp.concatenate([_time_slot(res_s_D, inv_c)[None], res_s_D])


def _expmap_0(v: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Exponential map from origin: map tangent vector v at origin to manifold.

    Args:
        v: Tangent vector at origin in ambient representation, shape (dim+1,)
            (first component should be 0)
        c: Curvature (positive)

    Returns:
        Point exp_0(v) in ambient representation, shape (dim+1,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    v_sqnorm = floor_at(_minkowski_inner(v, v), 0.0)
    # The spatial part is _sinhc(c·‖v‖²_L)·v_s with _sinhc(z²) = sinh(z)/z (`math_utils._sinhc`), a
    # smooth function of the polynomial z² = c·‖v‖²_L, so every derivative in v and c is finite and
    # right at v = 0; the floored spelling z = √c·max(√‖v‖²_L, MIN_NORM) gave NaN mixed and second
    # c-derivatives there in float32. The ratio is 1 at v = 0 for every c, so the spatial Jacobian
    # there is the identity, pinned by
    # test_manifold_oracles.py::test_hyperboloid_expmap_at_the_origin_has_the_identity_jacobian
    # and ::test_hyperboloid_gyro_bias_at_the_origin_has_a_nonzero_jacobian.
    # The closed form, used from z² = 1/16 up, takes the root √c·√‖v‖²_L the floored spelling used
    # (equal to it to rounding), with the `sqrt` argument set to 1 where the series is selected.
    z_sq = c * v_sqnorm
    z = jnp.sqrt(c) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq), jnp.ones_like(v_sqnorm), v_sqnorm))
    res_rest = _sinhc(z_sq, z) * v[1:]
    # The time slot is rebuilt from the spatial part by `_proj`, so no time value is formed here (the
    # `cosh(z)/√c + _sinhc·v₀` this used to compute was discarded by `_proj`).
    res = jnp.concatenate([jnp.zeros((1,), dtype=res_rest.dtype), res_rest])
    res = _proj(res, c)
    return res


def _retraction(
    v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim_plus_1"]:
    """Retraction: first-order approximation of exponential map.

    Args:
        v: Tangent vector at x, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Point retr_x(v) ≈ exp_x(v), shape (dim+1,)

    References:
        Bécigneul & Ganea. "Riemannian adaptive optimization." ICLR 2019.
    """
    res = x + v
    res = _proj(res, c)
    return res


def _asinhc(s: Float[Array, "..."]) -> Float[Array, "..."]:
    """``arcsinh(S)/S`` — smooth, even, with value ``1`` and slope ``0`` at ``S = 0``.

    The geodesic-frame primitives all carry a factor ``d(x, y)/(2·sinh(θ/2)) = arcsinh(S)/(√c·S)``
    that their own ``1/S`` denominators used to cancel against. Evaluating the ratio *as one
    function* is what removes those denominators: the quotient is analytic at the origin, so both
    the value and the derivative are right at ``S = 0`` and no floor is needed.

    Below ``(336·eps/15)^(1/6)`` — 4.1e-3 in float64, 0.118 in float32 — the two-term Maclaurin
    series ``1 - S²/6 + 3S⁴/40`` is used. That threshold is where the first dropped term,
    ``15·S⁶/336``, falls under one rounding, and it is also low enough that the direct branch never
    has to differentiate through its own cancellation: ``d/dS (arcsinh S/S)`` is formed as
    ``1/(S·√(1+S²)) - arcsinh(S)/S²``, a difference of two ``O(1/S)`` terms whose ``O(S/3)`` result
    carries a relative error ``~3·eps/S²``. At the threshold that is 3.9e-11 (float64) / 2.6e-5
    (float32) on a term whose weight in the total derivative is only ``O(S)``.

    Args:
        s: ``S = sinh(θ/2)``, any shape

    Returns:
        ``arcsinh(S)/S``
    """
    threshold = (336.0 / 15.0 * float(jnp.finfo(s.dtype).eps)) ** (1.0 / 6.0)
    small = jnp.abs(s) < threshold
    # Double `where`: the direct branch is 0/0 = NaN at S = 0 and its derivative is NaN there too,
    # which `where`'s VJP would multiply by a zero cotangent. Sanitising the *argument* — not just
    # the output — keeps the NaN from ever being created.
    s_safe = jnp.where(small, jnp.ones_like(s), s)
    s_sq = s * s
    series = 1.0 - s_sq / 6.0 + 0.075 * s_sq * s_sq
    return jnp.where(small, series, asinh(s_safe) / s_safe)


def _logmap_direction(frame: _PolarFrame) -> tuple[Float[Array, ""], Float[Array, "dim"]]:
    """``(S·cos φ, perp_y)``: the *unnormalized* geodesic direction data from ``x`` toward ``y``, for a far pair.

    Dimension key:
        D: spatial dim

    ``φ`` is the angle between the geodesic ``x → y`` and the *inward* radial direction ``e_rad`` of
    :func:`_logmap_impl`, and ``ψ`` the angle between ``x̂_s`` and ``ŷ_s``. Writing ``A := S·C·cos φ`` for the
    law of cosines in half-angle form, the two returns are

    * ``A/C = S·cos φ``. Since ``A = P·cosh((a - b)/2) + q²·coth a`` with ``q² = k²·‖x̂ - ŷ‖²``, this is
      ``P·(hypot(1, P)/C) + ((k/C)·‖x̂ - ŷ‖²)·k·(x₀/r_x)``: every ratio is formed before the product (``k/C``
      is at most ``1/‖x̂ - ŷ‖``), so no factor exceeds the result's scale.
    * ``perp_y := y_s - ⟨x̂_s, y_s⟩·x̂_s``, the component of ``y_s`` orthogonal to ``x̂_s`` (norm ``r_y·sin ψ``).

    Every consumer's own prefactor cancels the remaining ``S``, so neither return needs one (see
    :func:`_logmap_impl`, :func:`_gyro_difference`). By the hyperbolic law of sines the angular leg of the
    frame is ``sin φ · n̂ = (√c/(2·S·C))·perp_y``.

    **Why nothing is normalized.** A normalized ``n̂ = normalize(ŷ_s - ⟨x̂_s, ŷ_s⟩·x̂_s)`` has an arbitrary
    derivative on a pair that shares a ray (``ψ = 0`` or ``π``, ``y = x`` included), and it left an ``O(1)``
    error in the gradient of every consumer while the forward value stayed correct. ``perp_y`` is smooth
    everywhere, and it is spelled in the orthogonal basis ``ŷ_s - x̂_s``, ``x̂_s + ŷ_s``::

        ŷ_s - cos ψ·x̂_s = (‖x̂ + ŷ‖²/4)·(ŷ_s - x̂_s) + (‖x̂ - ŷ‖²/4)·(x̂_s + ŷ_s)

    a non-negative combination of two orthogonal vectors, which cannot cancel; both degenerate rays come out
    exactly zero. Both squared norms are sums of squares (never squares of norms), so the Hessian is right on
    the rays too.

    Args:
        frame: The shared :func:`_polar_frame` decomposition of the pair ``(x, y)``

    Returns:
        ``(S·cos φ, perp_y)``, the second of shape ``(dim,)``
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
    """Logarithmic map: map point y to tangent space at **x** (the second argument is the base point).

    Built on :func:`_half_angle` and :func:`_polar_frame` instead of from ``y + c·⟨x, y⟩_L·x``, whose direction
    vector is a difference of two ambient vectors of size ``e^(a+b)`` and returns NaN from radius ~10 in float32 /
    ~20 in float64. Two regions, chosen per pair:

    **Displacement form**, for a close pair (``S <= 0.5``) or a pair with either point near the origin::

        u_s = (asinhc(S)/C)·((y_s - x_s) - 2·S²·x_s),      u_0 = ⟨x_s/x₀, u_s⟩

    with ``S``, ``C`` and the polynomial ``S²`` of :func:`_half_angle` and ``asinhc(S) = arcsinh(S)/S`` evaluated
    as a function of ``S²`` (:func:`~hyperbolix.utils.math_utils._arsinhc`), so the map is analytic in the
    coordinates: its Jacobian at a coincident pair is exactly the identity, and every derivative is right at the
    origin and on every ray. The time component comes from tangency. Near the origin ``2·S²·x_s`` is at most a
    tenth of the result. The region includes a far base point with a mapped point near the origin. Its values
    there match the frame form's to rounding, but its backward pass runs through ``S²`` and has less headroom: in
    float32 the gradient of ``sum(log_x(y)**2)``, whose cotangent is the result itself, is non-finite from a base
    point at scaled radius 28 (``c = 0.1``) to 30 (``c = 4``), past the storage floor at 16.6; with a unit
    cotangent it stays finite to the storage limit.

    **Frame form** elsewhere (both points far from the origin, ``S > 0.5`` by the frame's ``S``), in an
    orthonormal geodesic frame at ``x`` that is exactly tangent analytically::

        e_rad = -√c·(r_x, x₀·x̂_s)        unit, Minkowski-orthogonal to x, pointing at the origin
        log_x(y) = asinhc(S)·(2/√c)·(S·cos φ)·e_rad + (asinhc(S)/C)·(0, perp_y)

    with ``S·cos φ`` and ``perp_y`` from :func:`_logmap_direction`, and ``S``, ``C`` from the same
    :func:`_polar_frame`, so that the direction it combines and the length it multiplies come from one
    computation. ``d = 2·arcsinh(S)/√c`` supplies one
    ``1/S`` and the law of sines the other, so neither is divided out; both coefficients are bounded
    (``asinhc(S)·S·cos φ = (θ/2)·cos φ``, ``asinhc(S)/C ≤ 1``), so no intermediate exceeds the result's scale.

    The result is not passed through :func:`_tangent_proj`: it is tangent by construction (relative residual
    ``|⟨u, x⟩_L|/(‖u‖∞·‖x‖∞)`` at the rounding floor of the ambient chart). ``‖log_x(y)‖_x = d(x, y)`` holds
    to rounding: in the displacement form both read :func:`_half_angle`, in the frame form ``d`` is the frame's
    ``S`` (equal to :func:`_half_angle`'s to rounding).

    Args:
        y: Hyperboloid point to map, shape (dim+1,)
        x: Hyperboloid point serving as the base of the tangent space, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Tangent vector log_x(y) at x, shape (dim+1,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    frame = _polar_frame(x, y, c)
    half = _half_angle(x, y, c)
    x_s_D, y_s_D = x[1:], y[1:]
    use_displacement = (frame.sinh_half <= 0.5) | frame.pair_near
    s_sq_disp = _sq_where(half.sinh_half_sq, use_displacement)
    # asinh(S)/S and C once for both arms, on scalars selected per arm: the displacement arm reads the half-angle,
    # the frame arm the frame. The series argument is S² where the displacement arm is selected and the constant 1
    # elsewhere (S > 0.5 there, so the closed form on the frame's S is taken).
    series_arg = jnp.where(use_displacement, s_sq_disp, jnp.ones_like(s_sq_disp))
    asinhc_s = _arsinhc(series_arg, jnp.where(use_displacement, half.sinh_half_rescaled, frame.sinh_half_rescaled))
    scale = asinhc_s / jnp.where(use_displacement, half.cosh_half, frame.cosh_half)

    disp_s_D = scale * ((y_s_D - x_s_D) - (2.0 * s_sq_disp) * x_s_D)
    # Divide first: the unscaled dot product can overflow even when the tangent is representable.
    disp_time = jnp.dot(x_s_D / x[0], disp_s_D, precision=MATMUL_PRECISION)
    disp_A = jnp.concatenate([disp_time[None], disp_s_D])

    s_cos_phi, perp_y_D = _logmap_direction(frame)
    # Inward unit radial direction, exactly tangent at x (r_x_dir = r_x_pos, x_dir_D = x̂ wherever this arm is selected).
    e_rad_A = -frame.sqrt_c * jnp.concatenate([frame.r_x_dir[None], frame.x_time * frame.x_dir_D])
    # perp_y is orthogonal to x̂_s analytically, so this leg is tangent at x.
    perp_A = jnp.concatenate([jnp.zeros(1, dtype=x.dtype), perp_y_D])
    # d·cos φ = asinhc(S)·(2/√c)·(S·cos φ), grouped so that the bounded arcsinh(S)·cos φ is formed before it
    # meets e_rad's O(cosh a) entries.
    radial_coeff = (asinhc_s * (2.0 / frame.sqrt_c)) * s_cos_phi
    frame_A = radial_coeff * e_rad_A + scale * perp_A
    return jnp.where(use_displacement, disp_A, frame_A)


def _logmap(y: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Logarithmic map with ordinary autodiff through its selected region (:func:`_logmap_impl`)."""
    return _logmap_impl(y, x, c)


def _logmap_0(y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Logarithmic map from origin: ``log_0(y) = [0, arcsinh(u)/u · y_s]`` with ``u = √c·‖y_s‖``.

    Built from the spatial part alone, the same source of truth :func:`_dist_0_stable` uses (see
    its docstring for why ``x₀`` cannot resolve a small radius). The scale ``arcsinh(u)/u`` *is*
    ``d₀(y)/‖y_s‖``, so ``‖log_0(y)‖ = d₀(y)`` holds by construction rather than by cancelling a
    floored numerator against an un-floored denominator — the arrangement this replaced, which
    returned an exactly-zero radial Jacobian entry below float32 radius 1.5e-3 (the ``acosh``
    clamp) and one ~1500 times too large at 1e-6 (the floored 1.5e-3 divided by 1e-6). The ratio
    ``arcsinh(u)/u`` is evaluated as :func:`~hyperbolix.utils.math_utils._arsinhc` of ``u²``, whose
    series below ``u² = 1/16`` is never 0/0 and is smooth in every derivative at the origin.

    The result is **not** passed through :func:`_tangent_proj`, because it is tangent by
    construction: at the origin the tangent space *is* the ``v₀ = 0`` hyperplane, and this returns
    an exact 0 there. The projection would be the identity on such a vector (verified bitwise over
    magnitudes 1e-20…1e10, with an identity VJP) while being worse conditioned than the vector it
    corrects — it routes through :func:`_minkowski_inner`, which turns an ``inf`` spatial input into
    an all-NaN result instead of leaving the time slot intact.

    **An infinitely far point maps to an infinite tangent vector, not to NaN.** ``safe_norm``
    deliberately passes an ``inf`` spatial entry through as ``inf`` (see its docstring), which made
    ``u = inf`` and the scale ``arcsinh(inf)/inf = inf/inf`` a NaN that then poisoned the whole
    vector — the time slot included. The pairwise :func:`dist` / :func:`_polar_frame` convention for
    an out-of-range input is ``±inf``, not NaN, and this now matches: ``scale`` is ``where(isinf(u),
    1, arcsinh(u)/u)``, so an ``inf`` spatial entry comes back as ``±inf`` with its sign, the finite
    entries keep their own values, and the time slot stays exactly 0. That is the right limit — the
    tangent vector toward an infinitely far point has infinite norm, and its direction is the unit
    vector along the infinite coordinate, so the infinite entries are what carry the answer. A NaN
    spatial entry or a NaN curvature gives NaN out: the guard tests ``isinf``, so a NaN ``u`` takes
    the quotient (the earlier ``isfinite`` test sent it to the scale 1 and returned a finite
    ``[0, y_s]`` for ``c = NaN``). The time coordinate is never read, so a NaN there still gives a
    finite result.

    The guard is a ``where`` on the *scalar* ``u``, so the finite path is unchanged: ``where``
    selects ``arcsinh(u)/u`` untouched, and its cotangent routes to that branch while the constant
    branch contributes nothing.

    Args:
        y: Hyperboloid point in ambient representation, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Tangent vector log_0(y) in ambient representation, shape (dim+1,)
        (first component is 0)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    y_rest = y[1:]
    # The scale arcsinh(u)/u = d₀(y)/‖y_s‖, u = √c‖y_s‖, is `_arsinhc(u²)` (`math_utils._arsinhc`), a
    # smooth function of the polynomial u² = c‖y_s‖², so every derivative in y and c is finite and
    # right at the origin, including the mixed c-derivatives a second-order method with a learnable
    # c takes at an origin input (a ReLU-zeroed row); the floored u = √c·max(‖y_s‖, MIN_NORM) gave
    # NaN there in float32. The Jacobian at y = origin is the identity, which matters for the
    # gyro-bias path of the PLFC / Busemann FC layers, whose bias point is the origin at zero init.
    # The closed form, used from u² = 1/16 up, takes its root from ``safe_norm``, not from u²: the
    # spatial part of a float32 point at radius 45 is 1.75e19, whose sum of squares overflows to inf
    # while the norm itself is representable, so u² = inf there still selects the closed form on
    # the finite root. The two-pass norm is not free: in isolation it costs about 1.2-1.35x the
    # one-pass form (float32 forward, A100, jax 0.9.1; no controlled H100 A/B of this site exists),
    # about 1.05x inside a step that charts an HTC stack through `logmap_0`. The point can sit at any
    # radius the sheet allows, so the full-range guarantee stays. Past the seam the value is
    # equal to the floored spelling to rounding.
    y_rest_sq, y_rest_norm = _safe_sq_norm_and_norm(y_rest)
    u_sq = c * y_rest_sq
    u = jnp.sqrt(c) * y_rest_norm
    # The `where` fires only on an infinite `u`, where the quotient would be inf/inf = NaN; the
    # scale 1 there hands the ±inf spatial entries straight through. It tests `isinf`, not
    # `~isfinite`: a NaN `u` (a NaN entry, or c = NaN) must give NaN, not the finite [0, y_s].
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
    """Spatial part of ``PT_{x→y}(v)``; :func:`_ptransp` adds the time slot, proper velocity returns this as is.

    The closed form is ``v + scale·(x + y)`` with ``scale = ⟨v, y⟩_L/(1/c - ⟨x, y⟩_L)``. With
    ``v_s = rho·x̂ + perp`` (``rho = ⟨v_s, x̂⟩``, ``x̂ = x_s/r_x``) and ``scale = scale_rad·rho + scale_perp``, the
    coordinate of the result along ``x̂`` contains ``rho + scale_rad·rho·r_x``, and for a target closer to the
    origin than ``x`` these two cancel down to ``e^(b-a)`` of ``rho`` (``a``, ``b`` the scaled radii of ``x``
    and ``y``). Their sum has the closed form::

        rad_rem = rho + scale_rad·rho·r_x = (rho/x₀)·(x₀ + y₀)/(2·C²),      C² = cosh²(θ/2) = c·(1/c - ⟨x, y⟩_L)/2

    The ratio ``rad_rem/rho = (x₀ + y₀)/(2·C²·x₀)`` lies in (0, 2] and depends on the two points only. Where
    it is at least 1/2 (close pairs, outward targets, a base point within ``a = 1.3`` of the origin) the
    closed form loses at most a factor 2 along ``x̂`` and is kept, as ``v_s + scale·(y_s + x_s)``.
    Elsewhere::

        t   = v_s + (rad_rem - rho)·x̂                 # v_s kept; its coordinate along x̂ moved to rad_rem
        w_s = t + (rad_rem - ⟨t, x̂⟩)·x̂ + scale_perp·x_s + scale·y_s

    The second line measures the coordinate of ``t`` along ``x̂`` and sets it to ``rad_rem``: the float
    ``t`` carries a rounding of size ``eps·|rho|`` there, which is ``e^(a-b)`` times the coordinate itself for
    a target near the origin (the cancellation of the plain form). Both cases are one expression with
    selected scalar coefficients, so only one ``(dim,)`` assembly is differentiated.

    Three regions for the scalars ``scale``, ``scale_perp``, ``rad_rem`` and ``C²``, with the threshold
    ``√c·r <= 0.1`` (``_NEAR_ORIGIN``):

    1. ``√c·r_x <= 0.1``: the Cartesian closed form, the operations of 1.6.0's Cartesian chart. Nothing
       cancels when ``x`` is near the origin, whatever ``y`` is, and no ``x̂`` is differentiated there.
    2. ``x`` away from the origin, ``√c·r_y <= 0.1``: ``x``'s radial split and plain products with ``y``,
       ``denom = 1/c + x₀·y₀ - r_x·⟨x̂, y_s⟩`` (``<x_s, y_s> <= 0.1·x₀·y₀``, nothing cancels). No ``ŷ`` is
       formed, and the form is rational in ``y``, so its derivatives at ``y`` = origin are exact.
    3. both away from the origin: the gap ``g = sinh((a - b)/2)`` and the unit directions of
       :func:`_polar_frame`, with the chord entering as a sum of squares::

           chord² = ‖ŷ - x̂‖²,   q² = (c/4)·r_x·r_y·chord²,   C² = 1 + g² + q²
           S·cos φ/C = (g·√(1 + g²) + q²·x₀/r_x)/C²
           scale_perp = (c/2)·⟨perp, perp_y⟩/C²,   scale = -(S·cos φ/C)·rho/x₀ + scale_perp

       with ``perp_y`` the spelling of :func:`_logmap_direction`. 1.6.0's transport took the chord, ``q``,
       ``S`` and ``C`` as norms, and a squared norm ``safe_norm(p)**2`` has a zero Hessian
       at ``p = 0`` where the true one is ``2·I``: built on them, 1.6.0's transport had wrong second
       derivatives at a pair on one ray, ``y = x`` included (relative error 0.3 to 0.4, both dtypes).

    Regions 1 and 2 are fed the origin where they are not selected, so their products stay finite at any
    radius and their unselected branches pass no NaN into the gradient.

    Args:
        v_s_D: Spatial part of a tangent vector at x, shape (dim,)
        x_A: Hyperboloid point, shape (dim+1,)
        y_A: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Spatial part of the transported vector, shape (dim,)
    """
    dtype = x_A.dtype
    c = jnp.asarray(c, dtype=dtype)
    sqrt_c = jnp.sqrt(c)
    inv_c = jnp.asarray(1.0, dtype=dtype) / c
    x_s_D, y_s_D = x_A[1:], y_A[1:]
    x_near = sqrt_c * safe_norm(x_s_D) <= _NEAR_ORIGIN
    y_near = sqrt_c * safe_norm(y_s_D) <= _NEAR_ORIGIN
    origin_A = _create_origin(c, x_A.shape[0] - 1, dtype=dtype)

    # --- region 1: Cartesian (1.6.0's Cartesian chart, spatial part) -----------------------------
    # Fed the origin where it is not selected, so its products stay finite at any radius.
    cart_x_A = jnp.where(x_near, x_A, origin_A)
    cart_y_A = jnp.where(x_near, y_A, origin_A)
    cart_v_s_D = jnp.where(x_near, v_s_D, jnp.zeros_like(v_s_D))
    cart_v0 = jnp.dot(cart_x_A[1:] / cart_x_A[0], cart_v_s_D, precision=MATMUL_PRECISION)
    cart_xy = jnp.dot(cart_x_A[1:], cart_y_A[1:], precision=MATMUL_PRECISION)
    cart_vy = -cart_v0 * cart_y_A[0] + jnp.dot(cart_v_s_D, cart_y_A[1:], precision=MATMUL_PRECISION)
    cart_scale = cart_vy / (inv_c + cart_x_A[0] * cart_y_A[0] - cart_xy)
    cartesian_s_D = cart_v_s_D + cart_scale * (cart_x_A[1:] + cart_y_A[1:])

    # --- shared by regions 2 and 3: the split of v along and across x_hat ------------------------
    # `perp_D` only ever meets another vector in a dot product; the result keeps `v_s_D` itself.
    frame = _polar_frame(x_A, y_A, c)
    x_hat_D = frame.x_hat_D  # x_s / floor_at(r_x, MIN_NORM)
    x_time_pos = floor_at(frame.x_time, MIN_NORM)
    rho = jnp.dot(v_s_D, x_hat_D, precision=MATMUL_PRECISION)
    perp_D = v_s_D - rho * x_hat_D

    rho_over_time = rho / x_time_pos  # tau = sqrt(c) * (intrinsic radial component)

    # --- region 2 scalars: x far, y near the origin ----------------------------------------------
    use_hybrid = (~x_near) & y_near
    hyb_y_A = jnp.where(use_hybrid, y_A, origin_A)
    hyb_y_time, hyb_y_s_D = hyb_y_A[0], hyb_y_A[1:]
    hyb_xy = jnp.dot(x_hat_D, hyb_y_s_D, precision=MATMUL_PRECISION)  # <x_hat, y_s>
    hyb_denom = inv_c + frame.x_time * hyb_y_time - frame.r_x * hyb_xy  # 1/c - <x, y>_L > 0.9*x0*y0
    hyb_perp_y = jnp.dot(perp_D, hyb_y_s_D, precision=MATMUL_PRECISION)
    hyb_scale_perp = hyb_perp_y / hyb_denom
    # <v, y>_L = rho*(<x_hat, y_s> - (r_x/x0)*y0) + <perp, y_s>, after eliminating v0 through tangency.
    hyb_scale = (rho * hyb_xy - rho_over_time * (frame.r_x * hyb_y_time) + hyb_perp_y) / hyb_denom
    hyb_cosh_half_sq = (0.5 * c) * hyb_denom  # C**2 = c*denom/2
    hyb_rad_rem = rho_over_time * (0.5 * (frame.x_time + hyb_y_time) / hyb_cosh_half_sq)

    # --- region 3 scalars: both far --------------------------------------------------------------
    # The frame's scalars, rebuilt from sums of squares (a squared norm has a zero Hessian where the
    # true one is 2*I, at a pair on one ray, y = x included). Here C**2 = 1 + g**2 + q**2
    # and S*cos(phi)*C = g*sqrt(1 + g**2) + q**2*x0/r_x are polynomial in `chord_sq`.
    gap = frame.sinh_half_gap  # g = sinh((a - b)/2), cancellation-free
    diff_D = frame.y_hat_D - x_hat_D
    sum_D = x_hat_D + frame.y_hat_D
    chord_sq = _sqnorm(diff_D)  # 4*sin^2(psi/2)
    csum_sq = _sqnorm(sum_D)  # 4*cos^2(psi/2)
    q_half = (0.5 * sqrt_c) * (jnp.sqrt(frame.r_x_pos) * jnp.sqrt(frame.r_y_pos))
    q_sq = (q_half * q_half) * chord_sq  # sinh(a)*sinh(b)*sin^2(psi/2)
    cosh_half_sq = 1.0 + gap * gap + q_sq  # C**2 = cosh^2(theta/2) >= 1
    # S*cos(phi)/C, a ratio of sums bounded by coth(a) <= 10 in this region.
    s_cos_phi_over_cosh = (gap * jnp.sqrt(1.0 + gap * gap) + q_sq * (frame.x_time / frame.r_x_pos)) / cosh_half_sq
    # perp_y = r_y*[(csum^2/4)*(y_hat - x_hat) + (chord^2/4)*(x_hat + y_hat)] (`_logmap_direction`'s form).
    perp_y_D = frame.r_y_pos * ((0.25 * csum_sq) * diff_D + (0.25 * chord_sq) * sum_D)
    # `perp_y` must meet `perp(v)`, never `v_s`: below angular resolution `perp_y` can carry a
    # rounding-sized radial component, which v's radial part would amplify into the scale.
    angular_v = jnp.dot(perp_D, perp_y_D, precision=MATMUL_PRECISION)
    scale_perp = (0.5 * c) * angular_v / cosh_half_sq
    scale = -s_cos_phi_over_cosh * rho_over_time + scale_perp
    rad_rem = rho_over_time * (0.5 * (frame.x_time + y_A[0]) / cosh_half_sq)  # (rho/x0)*(x0 + y0)/(2*C^2)

    # --- regions 2 and 3: select the scalars, assemble once ----------------------------------------
    far_scale_perp = jnp.where(y_near, hyb_scale_perp, scale_perp)
    far_scale = jnp.where(y_near, hyb_scale, scale)
    far_rad_rem = jnp.where(y_near, hyb_rad_rem, rad_rem)
    far_cosh_half_sq = jnp.where(y_near, hyb_cosh_half_sq, cosh_half_sq)
    # rad_rem/rho = (x0 + y0)/(2*C^2*x0) >= 1/2: the closed form v_s + scale*(x_s + y_s) loses at most
    # a factor 2 along x_hat and is kept. Written so that a NaN takes the other arm.
    keep_closed = (frame.x_time + y_A[0]) >= frame.x_time * far_cosh_half_sq
    zero, one = jnp.zeros_like(rho), jnp.ones_like(rho)
    shift = jnp.where(keep_closed, zero, far_rad_rem - rho)
    kept_D = v_s_D + shift * x_hat_D  # v_s itself where the closed form is kept
    measured = jnp.dot(kept_D, x_hat_D, precision=MATMUL_PRECISION)
    correction = jnp.where(keep_closed, zero, far_rad_rem - measured)
    # Closed form kept:  v_s + scale*(y_s + x_s)                (1.6.0's grouping)
    # otherwise:         t + (rad_rem - <t, x_hat>)*x_hat + scale_perp*x_s + scale*y_s
    x_alone = jnp.where(keep_closed, zero, far_scale_perp)
    x_with_y = jnp.where(keep_closed, one, zero)
    far_s_D = kept_D + correction * x_hat_D + x_alone * x_s_D + far_scale * (y_s_D + x_with_y * x_s_D)

    return jnp.where(x_near, cartesian_s_D, far_s_D)


def _ptransp(
    v: Float[Array, "dim_plus_1"],
    x: Float[Array, "dim_plus_1"],
    y: Float[Array, "dim_plus_1"],
    c: ScalarCurvature,
) -> Float[Array, "dim_plus_1"]:
    """Parallel transport tangent vector v from point x to point y.

    The closed form is ``PT_{x→y}(v) = v + ⟨v, y⟩_L/(1/c - ⟨x, y⟩_L)·(x + y)``. Its Minkowski inner
    products cancel down to ``O(1)`` from ``O(cosh² a)`` operands, so the literal spelling loses float32
    from geodesic radius ~8; and for a target closer to the origin than ``x``, the result's coordinate
    along ``x``'s ray cancels as well. :func:`_ptransp_spatial` evaluates the spatial part free of both
    (see there for the three regions and the formulas); the time slot is then read off tangency at ``y``,
    ``w₀ = ⟨y_s/y₀, w_s⟩`` (divided first: the unscaled product can overflow while the tangent is
    representable). ``v₀`` is never read.

    Measured, float32 against a 90-digit reference on the stored inputs, ``c = 1``, ``D = 8``, a unit
    radial-inward tangent at scaled radius ``a`` in a random direction, median of 8 draws (``max``: the
    largest), 1.6.0 → this form::

        a    target                     error along the result    isometry defect (max)    floor eps·sinh a
        10   origin                     8.8e-4 → 7.2e-8           2.2e-3 → 2.2e-7          1.3e-3
        10   radius 1 on x's ray        4.2e-4 → 3.6e-7           1.5e-3 → 5.4e-7          1.3e-3
        12   origin                     7.0e-3 → 3.9e-8           9.9e-3 → 4.1e-6          9.7e-3
        16   origin                     0.53   → 1.1e-7           0.58   → 9.5e-3          0.53

    What remains of the total error (1.7e-4 at ``a = 10``, 1.5e-3 at 12) lies across the result: it is
    ``eps·|rho|`` in a random direction, the rounding of the stored tangent itself, which no formula in
    working precision removes. The time slot's tangency residual ``|w₀ - ⟨y_s, w_s⟩/y₀|/‖w_s‖``, which
    1.6.0 carried through the closed form (0.54 at ``a = 16``), is at most 1.7e-7. Every second
    derivative is finite and right, at ``y = x`` and on ``x``'s ray included.

    Args:
        v: Tangent vector at x, shape (dim+1,); the time slot is ignored
        x: Hyperboloid point, shape (dim+1,)
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Parallel transported tangent vector, shape (dim+1,)

    References:
        Aaron Lou, et al. "Differentiating through the fréchet mean."
            International conference on machine learning (2020).
    """
    res_s_D = _ptransp_spatial(v[1:], x, y, c)
    # Divide first: the unscaled dot product can overflow while the tangent is representable.
    res0 = jnp.dot(y[1:] / y[0], res_s_D, precision=MATMUL_PRECISION)
    # An off-sheet x with x₀ = inf on a small spatial part (1/c overflowed, say) divides every scale by
    # inf, and the spatial part comes out as v_s; this slot never reads x₀. Keep such an input loud: 1.6.0
    # returned NaN here through 0·inf in scale·(x₀ + y₀). (y₀ = inf already gives NaN on its own.)
    res0 = jnp.where(jnp.isfinite(x[0]), res0, jnp.nan)
    return jnp.concatenate([res0[None], res_s_D])


def _ptransp_0(v: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
    """Parallel transport a tangent vector from the origin to ``y`` — the differential of the boost.

    Transport along the geodesic ``0 → y`` *is* the Lorentz boost that carries the origin to ``y``
    (:func:`_lorentz_boost` with ``v → -v``), and its differential acts on the purely spatial
    tangent vector ``v = [0, v_s]`` as::

        vy = ⟨v_s, y_s⟩
        res_s = v_s + c·vy·y_s/(1 + √c·y₀)
        res₀   = √c·vy

    which is the closed form ``v + ⟨v, y⟩_L/(1/c - ⟨0, y⟩_L)·(y + origin)`` with the ``origin`` and
    the ``1/c`` terms collected analytically. Written this way it reads **only the spatial parts**:
    no Minkowski inner product, no division by a difference of ``O(cosh² a)`` numbers, and no final
    :func:`_tangent_proj` — the result is exactly tangent at ``y`` by construction (``⟨y_s, res_s⟩ =
    y₀·res₀`` holds identically, using ``‖y_s‖² = y₀² - 1/c``). The previous spelling divided the
    projection by the *measured* ``⟨y, y⟩_L``, which is exactly 0 in float32 past geodesic radius
    ~9, so the whole transport was NaN there.

    The remaining divisor ``1 + √c·y₀ ≥ 2`` needs no floor: it is a sum of positive numbers, bounded
    away from zero on the whole upper sheet.

    A non-zero ``v₀`` is **ignored**: the spatial part is the source of truth, the same convention
    :func:`_dist_0` and :func:`_logmap_0` follow. For a genuinely origin-tangent input ``v₀`` is 0
    anyway, and the old spelling's use of it (through ``⟨v, y⟩_L = -v₀y₀ + ⟨v_s, y_s⟩``) is where
    the transport picked up the base point's cancellation.

    Args:
        v: Tangent vector at origin, shape (dim+1,); the time slot is ignored
        y: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Parallel transported tangent vector, shape (dim+1,)

    References:
        Aaron Lou, et al. "Differentiating through the fréchet mean."
            International conference on machine learning (2020).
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
    v_s_D: Float[Array, "dim"], x: Float[Array, "dim_plus_1"], near_origin: Array, c: ScalarCurvature
) -> Float[Array, "dim"]:
    """Spatial part of ``PT_{x→origin}(v)`` in the Cartesian chart, for a base point near the origin.

    The closed form of the transport with the origin as target: ``v_s - (v₀/(x₀ + 1/√c))·x_s`` with the
    tangency time slot ``v₀ = ⟨x_s, v_s⟩/x₀``. Transport is an isometry and the metric at the origin is
    Euclidean, so Euclidean products of these vectors are the tangent inner products at ``x``. :func:`_tangent_norm`
    and :func:`_tangent_inner` take them for a base point within scaled spatial radius
    ``√c·‖x_s‖ <= 1e-1``.

    The reason is the derivative with respect to ``x``, not the value. The radial/perpendicular split
    divides by ``‖x_s‖``: its two terms each change with ``x̂_s`` at a rate ``1/‖x_s‖`` and only their
    sum is smooth in ``x_s``, so the gradient of the split form with respect to a near-origin base
    point carries an absolute error of about ``eps/(√c·‖x_s‖)`` times its natural scale
    ``√c·‖u‖·‖v‖``, while the true gradient there is ``O(‖x_s‖)``. :func:`_expmap_spatial` forms its
    squared geodesic length from the same two arms; with the split alone, ``expmap``'s base-point
    Jacobian lost the same factor. Measured in
    float32 against float64 on the same inputs (``D`` = 8 and 64, ``c`` = 0.1 and 1, steps of scaled
    length 0.3 to 10, 16 pairs, largest relative error): the Jacobian of ``expmap`` with respect to the
    base point was off by 7e-4 at scaled radius 1e-3, 4e-2 at 1e-5 and 4 at 1e-7, and is within about
    1e-6 with this arm (largest measured 1.2e-6, at the inside edge of the neighborhood for a step of
    length 10). Just outside the neighborhood the split's error is 4e-6 for ``expmap`` and falls
    like ``1/‖x_s‖``. The raw gradient with respect to the ambient point differs between the two arms
    along the sheet's normal, which the lift or ``egrad2rgrad`` removes.

    This form has no ``‖x_s‖`` in a denominator. Its subtraction removes at most ``(√c·‖x_s‖)²/2`` of
    ``v_s``, 0.5 % inside the neighborhood; at large radius it would cancel like the literal
    Minkowski form, which is why the split stays everywhere else.

    The arm is fed the origin where ``near_origin`` is false, so its coefficients stay finite however
    far ``x`` is.

    Args:
        v_s_D: Spatial part of a tangent vector at x, shape (dim,)
        x: Hyperboloid point, shape (dim+1,)
        near_origin: Scalar bool, whether ``x`` is inside the neighborhood
        c: Curvature (positive)

    Returns:
        Spatial part of the transported vector, shape (dim,)
    """
    sqrt_c = jnp.sqrt(c)
    origin = _create_origin(c, x.shape[0] - 1, dtype=x.dtype)
    cartesian_x = jnp.where(near_origin, x, origin)
    v0 = jnp.dot(cartesian_x[1:] / cartesian_x[0], v_s_D, precision=MATMUL_PRECISION)
    return v_s_D - (v0 / (cartesian_x[0] + 1.0 / sqrt_c)) * cartesian_x[1:]


def _tangent_inner(
    u: Float[Array, "dim_plus_1"], v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, ""]:
    """Riemannian inner product ``⟨u, v⟩_x`` of two vectors **assumed tangent at x**.

    The polarised form of :func:`_tangent_norm`, built on the same radial/perpendicular split and
    for the same reason. Eliminating the time slots through tangency (``u₀·x₀ = ⟨u_s, x_s⟩``)
    gives, with ``radial(u) = ⟨u_s, x̂_s⟩`` and ``perp(u) = u_s - radial(u)·x̂_s``::

        ⟨u, v⟩_L = ⟨perp(u), perp(v)⟩ + radial(u)·radial(v)·(x₀² - r²)/x₀²
                 = ⟨perp(u), perp(v)⟩ + radial(u)·radial(v)/(c·x₀²)

    using ``x₀² - ‖x_s‖² = 1/c`` on the sheet. The literal ambient ``-u₀v₀ + ⟨u_s, v_s⟩`` instead
    subtracts two numbers of size ``cosh²(a)·‖u‖·‖v‖`` to obtain an ``O(‖u‖·‖v‖)`` result, so its
    relative error grows like ``c·x₀²·eps`` and it is worthless past geodesic radius ~9 in float32
    — the same failure :func:`_tangent_norm` documents, one power of ``x₀`` worse than what the
    chart itself imposes.

    ``1/(c·x₀²)`` is applied as two divisions by ``√c·x₀`` rather than one by its square: the
    square overflows float32 at radius ~44 while the quantity itself stays representable. The two
    guards are :func:`_tangent_norm`'s: the ``MIN_NORM`` floor under ``x̂_s`` (inside
    :func:`~hyperbolix.utils.math_utils.radial_perp_decomposition`) and under ``√c·x₀``, both no-ops
    for every valid base point.

    A base point within scaled spatial radius ``1e-1`` takes the Cartesian chart instead
    (:func:`_tangent_at_origin_cartesian`): the split is value-exact there, but its gradient with
    respect to the base point is not.

    Args:
        u: Tangent vector at x, shape (dim+1,)
        v: Tangent vector at x, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Riemannian inner product ⟨u, v⟩_x, scalar
    """
    sqrt_c = jnp.sqrt(c)
    x_s_D = x[1:]
    radial_u, perp_u_D = radial_perp_decomposition(u[1:], x_s_D)
    radial_v, perp_v_D = radial_perp_decomposition(v[1:], x_s_D)
    # √c·x₀ = cosh a >= 1 on the upper sheet, so the floor is a no-op for every valid base point;
    # it only keeps a degenerate x (x₀ = 0) from dividing by zero.
    time_scale = floor_at(sqrt_c * x[0], MIN_NORM)
    polar = jnp.dot(perp_u_D, perp_v_D, precision=MATMUL_PRECISION) + (radial_u / time_scale) * (radial_v / time_scale)
    # A base point near the origin takes the Cartesian chart, for the derivative with respect to x:
    # see `_tangent_at_origin_cartesian`.
    near_origin = sqrt_c * safe_norm(x_s_D) <= _NEAR_ORIGIN
    cartesian = jnp.dot(
        _tangent_at_origin_cartesian(u[1:], x, near_origin, c),
        _tangent_at_origin_cartesian(v[1:], x, near_origin, c),
        precision=MATMUL_PRECISION,
    )
    return jnp.where(near_origin, cartesian, polar)


def _tangent_norm(v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
    """Riemannian norm ``‖v‖_x`` of a vector **assumed tangent at x**, computed without cancellation.

    ``v`` is required to satisfy ``⟨v, x⟩_L = 0``; the base point ``x`` is what makes that
    assumption usable. Eliminating ``v₀`` through it (``v₀·x₀ = ⟨v_s, x_s⟩``) turns the Lorentz
    norm into a sum of two non-negative terms::

        t = ⟨v_s, x̂_s⟩                                       (radial component of v_s)
        ‖v‖²_L = ‖v_s - t·x̂_s‖² + (t/(√c·x₀))²               (√c·x₀ = cosh a ≥ 1)

    The literal ambient form ``-v₀² + ‖v_s‖²`` instead subtracts two numbers of size
    ``(√c·x₀·‖v‖)²``, so its relative error grows like ``c·x₀²·eps``: measured on an *exactly unit*
    radial tangent vector it returns 0.87 at radius 8 and 1e-15 (i.e. the ``MIN_NORM`` floor, a
    100% error) at radius 10 in float32, and collapses the same way past radius 20 in float64.
    The form above errs like ``√c·x₀·eps`` instead — one power of ``x₀`` better, which roughly
    doubles the usable radius (float32: exact to radius ~15; float64: to ~25).

    That remaining ``√c·x₀·eps`` term is *not* an artifact of this formula but of the ambient chart:
    at radius ``a`` the tangent vector's ambient components are ``e^a`` times its Riemannian length,
    so one ulp of the representation already costs that much. No implementation reading only
    ``(v, x)`` can do better.

    ``safe_norm``/``safe_hypot`` compose the two terms, so nothing overflows at large radius and
    ``v = 0`` returns exactly 0 with an exactly-zero (hence finite) gradient — the ``MIN_NORM²``
    floor the previous implementation needed for that is no longer required.

    A base point within scaled spatial radius ``1e-1`` takes the Cartesian chart instead
    (:func:`_tangent_at_origin_cartesian`): the split is value-exact there, but its gradient with
    respect to the base point is not.

    Args:
        v: Tangent vector at x, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Riemannian norm ||v||_x, scalar
    """
    sqrt_c = jnp.sqrt(c)
    # The radial/perp split is shared with `_tangent_inner` (and, outside this
    # module, with the Lorentz midpoint and the proper-velocity metric); it carries the same
    # `floor_at(‖x_s‖, MIN_NORM)` guard on x̂ this function has always used.
    radial, perp_D = radial_perp_decomposition(v[1:], x[1:])
    perp_norm = safe_norm(perp_D)
    # √c·x₀ = cosh a >= 1 on the upper sheet, so the floor is a no-op for every valid base point;
    # it only keeps a degenerate x (x₀ = 0) from dividing by zero.
    polar = safe_hypot(perp_norm, radial / floor_at(sqrt_c * x[0], MIN_NORM))
    # A base point near the origin takes the Cartesian chart, for the derivative with respect to x:
    # see `_tangent_at_origin_cartesian`. `safe_norm` keeps the exact zero and the zero gradient at
    # v = 0.
    near_origin = sqrt_c * safe_norm(x[1:]) <= _NEAR_ORIGIN
    cartesian = safe_norm(_tangent_at_origin_cartesian(v[1:], x, near_origin, c))
    return jnp.where(near_origin, cartesian, polar)


def _egrad2rgrad(
    grad: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim_plus_1"]:
    """Convert Euclidean gradient to Riemannian gradient: ``g_L + c·⟨x, g_L⟩_L·x``.

    ``g_L`` is the Euclidean gradient with its time component sign-flipped (raising the index with
    the Minkowski metric ``J = diag(-1, 1, …, 1)``, which is what makes it a *vector* rather than a
    covector); the second term is the tangent projection of :func:`_tangent_proj`, written out
    here for the same reason it is written out there — on the sheet ``⟨x, x⟩_L = -1/c`` exactly, so
    the projector needs no division by the measured Lorentz norm, which is the quantity that has no
    significant bits left past geodesic radius ~9 in float32.

    The projection removes the normal component analytically through this closed form, so any
    normal component still present in the result is exactly the rounding of ``grad_lorentz``'s own
    normal contamination scaled by ``cosh²(a)`` at scaled radius ``a``, not an artifact of the
    projector; a vector that is already tangent by construction (an output of :func:`_logmap` or
    :func:`_ptransp`) should be used directly rather than passed back through this projection.

    This is the NumPy oracle in ``tests/test_manifold_oracles.py::
    test_hyperboloid_egrad2rgrad_equals_minkowski_projection``, verbatim.

    Args:
        grad: Euclidean gradient, shape (dim+1,)
        x: Hyperboloid point **on the sheet**, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Riemannian gradient, shape (dim+1,)

    References:
        Ganea et al. "Hyperbolic neural networks." NeurIPS 2018.
    """
    # In Lorentzian signature the temporal component carries a negative sign.
    # Flip it before projecting so we project the Riemannian gradient, matching PyTorch.
    grad_lorentz = grad.at[0].set(-grad[0])
    return grad_lorentz + c * _minkowski_inner(x, grad_lorentz) * x


def _tangent_proj(
    v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
) -> Float[Array, "dim_plus_1"]:
    """Project vector v onto the tangent space at x: ``v + c·⟨x, v⟩_L·x``.

    **Assumes x is on the sheet**, where ``⟨x, x⟩_L = -1/c`` exactly, so the analytic projector
    ``v - ⟨x, v⟩_L/⟨x, x⟩_L·x`` is the expression above with no division at all. The spelling this
    replaced divided by the *measured* ``⟨x, x⟩_L``, and that divisor is the file's worst
    cancellation: ``-x₀² + ‖x_s‖²`` subtracts two numbers of size ``cosh²(a)/c`` to get ``1/c``, so
    it has no significant bits left at geodesic radius ``a ≈ 9`` (float32) / ``19`` (float64), and
    once it collapses the projection is a division by (the floor under) zero. Measured: with the
    previous spelling the chain ``egrad2rgrad → expmap → ptransp`` returns NaN at ``a = 10`` in
    float32, where the new one preserves the transport isometry to 1.3e-6. Renormalising ``x``
    by that same measured norm first cannot help — it is the division that fails, not the scale.

    One ``_minkowski_inner`` remains, on ``⟨x, v⟩_L``. That one cancels too, but only down to the
    *input's own* accuracy: for a ``v`` that is already nearly tangent the true value is ``O(eps·
    cosh²(a)·‖v‖)`` — the normal contamination sitting in ``v``'s time slot, not an artifact of this
    spelling — and the projection removes exactly that. Callers that need a tangent vector at large
    radius should build it tangent by construction (``_logmap``, ``_ptransp``) rather than project
    a contaminated one; this helper is for the ambient-gradient and public-API cases where the
    input genuinely is off the tangent space.

    The projection above removes the normal component analytically, so any normal component still
    present after it is exactly the rounding of ``v``'s own normal contamination scaled by
    ``cosh²(a)`` at scaled radius ``a``; a vector that is already tangent by construction (an output
    of ``_logmap``, ``_ptransp``) should be used directly rather than passed back through this
    projector.

    No caller inside this module remains: ``_logmap``/``_logmap_0`` return tangent vectors by
    construction and ``_ptransp``/``_ptransp_0`` now do too. The remaining users are the public
    :meth:`Hyperboloid.tangent_proj` and, through it, ``ProductManifold.tangent_proj``; the
    Riemannian optimizers go through :func:`_egrad2rgrad` instead, which carries the same projector
    inline. ``ProperVelocity._egrad2rgrad`` is the in-repo precedent for this spelling.

    Args:
        v: Vector to project, shape (dim+1,)
        x: Hyperboloid point **on the sheet**, shape (dim+1,)
        c: Curvature (positive)

    Returns:
        Projected vector onto tangent space, shape (dim+1,)
    """
    return v + c * _minkowski_inner(x, v) * x


def _is_in_manifold(x: Float[Array, "dim_plus_1"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """Check if point x lies on hyperboloid: the stored ``x₀`` against ``√(1/c + ‖x_s‖²)``.

    **The residual is on the time slot, not on the Lorentz form.** The old check compared
    ``⟨x, x⟩_L`` against ``-1/c``, i.e. a residual of ``x₀² - x₀(x_s)² ≈ 2·x₀·(x₀ - x₀(x_s))``: it
    scaled the honest time-slot discrepancy by ``2·x₀ = 2·cosh(a)/√c`` *and* obtained it as the
    difference of two ``O(cosh² a)`` numbers, so a perfectly on-sheet point stopped passing an
    absolute tolerance from geodesic radius ~7 (float32) / ~11 (float64). Comparing the time slot against the
    spatial part directly removes both factors, and makes the check exact on anything :func:`_proj`
    produced (``_proj`` computes precisely this reference through :func:`_time_slot`).

    The tolerance is applied as *both* ``rtol`` and ``atol`` — the quantity compared now grows like
    ``cosh(a)``, so a purely absolute slack would have the same radius ceiling in a milder form.
    ``isfinite(x₀)`` is explicit because ``isclose(inf, inf)`` is true: an overflowed time slot must
    fail the check, not pass it.

    Args:
        x: Point to check, shape (dim+1,)
        c: Curvature (positive)
        atol: Tolerance on the time-slot residual, used as both ``rtol`` and ``atol``. ``None``
            resolves to :func:`~hyperbolix.manifolds._base.default_atol` for ``x.dtype``.

    Returns:
        True if x₀ = √(1/c + ‖x_s‖²) (within tolerance), x₀ > 0 and x₀ is finite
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
    """Check if vector v lies in tangent space at point x: ``v₀`` against ``⟨x_s, v_s⟩/x₀``.

    Tangency is ``⟨v, x⟩_L = 0``, i.e. ``v₀·x₀ = ⟨v_s, x_s⟩``. **The residual is taken on the time
    slot**, dividing that identity by ``x₀`` instead of comparing the Lorentz form itself. The old
    check tested ``|⟨v, x⟩_L| < atol`` absolutely; both of its terms are ``O(cosh(a)·‖v‖)``, so the
    residual of an *exactly* tangent vector still grows like ``cosh(a)`` and a valid vector stopped
    passing from geodesic radius ~7-9. Dividing by ``x₀`` removes that growth, and the reference
    ``⟨x_s, v_s⟩/x₀`` is the same "spatial part is the source of truth" convention
    :func:`_dist_0`, :func:`_proj` and :func:`_ptransp_0` follow — the vectors those return satisfy
    it exactly rather than to a tolerance.

    The tolerance is applied as ``rtol`` plus an ``atol`` scaled by ``max(1, ‖v_s‖)``: the check has
    to stay scale-free in ``v`` (tangency is a homogeneous condition), while a ``v`` of norm well
    below 1 must not be held to a tighter absolute bound than one of norm 1. A non-finite ``v₀`` or
    ``v_s`` fails, since ``isclose`` is false against NaN and against a mismatched ``inf``.

    Args:
        v: Vector to check, shape (dim+1,)
        x: Hyperboloid point, shape (dim+1,)
        c: Curvature (positive)
        atol: Tolerance on the time-slot residual, used as ``rtol`` and (scaled by
            ``max(1, ‖v_s‖)``) as ``atol``. ``None`` resolves to
            :func:`~hyperbolix.manifolds._base.default_atol` for ``v.dtype``.

    Returns:
        True if v₀ ≈ ⟨x_s, v_s⟩/x₀
    """
    del c
    tol = default_atol(v.dtype) if atol is None else atol
    v_s_D = v[1:]
    # No floor on x₀: on the upper sheet it is ≥ 1/√c > 0, and a degenerate x₀ = 0 should make the
    # check fail loudly (inf/NaN reference) rather than be rescued by a 1e-15 constant.
    v0_ref = jnp.dot(x[1:], v_s_D, precision=MATMUL_PRECISION) / x[0]
    return jnp.isclose(v[0], v0_ref, rtol=tol, atol=tol * floor_at(safe_norm(v_s_D), 1.0))


def _hcat(
    points: Float[Array, "N n"],
    c: ScalarCurvature,
) -> Float[Array, "dN_plus_1"]:
    """Lorentz direct concatenation for Hyperboloid points.

    Given N points on a d-dimensional Hyperboloid manifold (living in (d+1)-dimensional
    ambient space), concatenates them into a single point on a (dN)-dimensional Hyperboloid
    manifold (living in (dN+1)-dimensional ambient space).

    The formula is:
    y = [sqrt(1/c + ‖y_s‖²), y_s],   y_s = [x_1[1:], ..., x_N[1:]]

    where x_i[1:] are the space components. On the sheet ``1/c + ‖y_s‖² = Σ x_i[0]² - (N-1)/c``,
    the time coordinate of Qu & Zou (2022) and Bdeir et al. (2024).

    Args:
        points: N points in (d+1)-dimensional ambient space, shape (N, d+1).
                Each point satisfies: -x[0]^2 + sum(x[1:]^2) = -1/c
        c: Manifold curvature (positive)

    Returns:
        Single point in (dN+1)-dimensional ambient space, shape (dN+1,).
        - Time coordinate: sqrt(1/c + ‖y_s‖²), from the concatenated space part
        - Space coordinates: concatenation of all input space components

    References:
        Qu, E., & Zou, D. (2022). Lorentzian Fully Hyperbolic Generative Adversarial Network.
            arXiv:2201.12825 (later versions titled "Autoencoding Hyperbolic Representation for
            Adversarial Generation").
        Ahmad Bdeir, et al. "Fully hyperbolic convolutional neural networks for computer vision."
            ICLR 2024 (arXiv:2303.15919).

    Notes:
        The output satisfies the Lorentz constraint for the (dN)-dimensional manifold by
        construction: its time coordinate is rebuilt from its own space part, as :func:`_proj`
        builds it, and the input time coordinates are not read. The papers' spelling
        ``sqrt(Σ x_i[0]² - (N-1)/c)`` cancels near the origin, where each ``x_i[0]²`` is ``1/c``
        plus a spatial term below float32 resolution: 64 blocks of four spatial coordinates 1e-4
        (``c = 1``) gave a time coordinate of exactly 1.0 for a true ``1 + 1.28e-6`` (11 eps).
        Off the sheet the two spellings differ by the inputs' constraint residuals; the ambient
        gradient then flows through the space parts only, which leaves the Riemannian gradient
        unchanged. So does the partial derivative in ``c`` with the input points held fixed:
        ``-1/(2c²·t)`` here, ``(N-1)/(2c²·t)`` for the papers' spelling. When the inputs are built
        with the same ``c`` (an ``expmap_0`` or ``proj`` upstream), the total gradients in ``c`` and
        in the inputs are the same for both; they differ for inputs that do not depend on ``c``
        (precomputed points, a ``stop_gradient``, points built with another curvature).

        The sum of squares runs over the ``(N, d)`` block layout. In the conv layers built on
        ``hcat`` (float32, single-threaded CPU) it ran as fast as the papers' spelling for blocks of
        up to 32 spatial coordinates (0.92-1.08x), where reducing the flattened copy
        (``_time_slot(space.reshape(-1), 1/c)``) cost 1.2-1.5x. With 64 or 128 coordinates per
        block it still costs 1.2-1.35x the forward and 1.1-1.3x the ``value_and_grad``: the
        reduction reads every patch once more.

        The input time coordinates still reach the output through ``0·Σ x_i[0]``: zero for finite
        inputs (the value is bit-identical to the space-only form), NaN when a block's time
        coordinate is ``inf`` or NaN. A diverged block thus stays loud instead of being rebuilt
        into a finite, plausible point (CLAUDE.md, loud divergence).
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
    """Log-radius-preserving concatenation of N Hyperboloid points.

    A hyperboloid analog of the Poincaré β-concatenation (Shimizu et al. 2021), introduced by
    Shi et al. (2026, Sec. 4.3). Naively stacking the spatial parts of N blocks (as ``_hcat``
    does) biases the expected spatial radius upward with the post-concat dimension: for
    Gaussian spatial parts ``‖v‖² ~ χ²_k``, so ``E[log‖v‖] = ½·(ψ(k/2) + log 2)`` grows with
    the dimension ``k``. To keep the expected *log* spatial radius invariant, each block's
    spatial part is rescaled by the ratio of the two chi radii,

        s = exp( ½ · ( ψ(nᵢ / 2) - ψ(n / 2) ) )   (≈ 1/√N, so s < 1 for N > 1),

    where ψ is the digamma function, ``nᵢ = d`` is the per-block spatial dimension and
    ``n = N · d`` is the total post-concat spatial dimension. The single time coordinate is then
    recomputed so the scaled point stays on the hyperboloid (here ``1/c`` equals the reference
    ``k = -1/K``):

        t' = sqrt( 1/c + s² · Σᵢ (tᵢ² - 1/c) ).

    The ``tᵢ² - 1/c`` terms cancel near the origin as :func:`_hcat`'s did, but ``s² ≈ 1/N`` damps the
    lost digits: for up to 64 blocks of up to 16 spatial coordinates, at block radii from 1e-4 to 5,
    the float32 time coordinate stayed within 2.2 eps of float64, where ``hcat``'s reference
    spelling was off by up to 70 eps. Many wide blocks add a few eps of summation error, not
    cancellation: 6.4 eps at ``N = 256``, ``d = 64`` and 3.9 eps at ``N = 1024``, ``d = 8`` (block
    radius 5, ``c = 1``). So this keeps the reference spelling, which reads only the ``N`` time
    coordinates: rebuilding the time from the flattened scaled space part with ``_time_slot`` gave
    the same LogCat outputs bit for bit and cost 1.3x the patch-based ILNN conv forward of
    hyperbolix 1.6.0 (float32, CPU). ``HyperboloidILNNConv2D`` now forms this same time formula
    as a window sum over ``t_i^2 - 1/c`` (``_ilnn_conv_forward``).

    When ``N = 1`` the scale is ``1`` and this reduces exactly to ``_hcat``.

    .. note::
       The digamma difference is a *shrink* (``s ≤ 1``). Both the Shi et al. 2026 reference
       implementation and hyperbolix ≤ 0.11 had the two arguments the other way round, which
       amplifies the spatial radius by ≈ √N per concatenation — worse than plain ``_hcat``,
       which it was meant to correct. Fixed 2026-07-31; see
       ``HyperboloidILNNConv2D.init_scale`` for the coupled init change.

    Args:
        points: N points in (d+1)-dimensional ambient space, shape (N, d+1).
                Each point satisfies -x[0]² + ||x[1:]||² = -1/c.
        c: Manifold curvature (positive).

    Returns:
        Single point in (dN+1)-dimensional ambient space, shape (dN+1,).
        - Time coordinate: sqrt(1/c + s² · Σ(tᵢ² - 1/c))
        - Space coordinates: each block's space part scaled by ``s``, then concatenated.

    References:
        Shi et al. "Intrinsic Lorentz Neural Network." ICLR 2026, Sec. 4.3.
        Shimizu et al. "Hyperbolic Neural Networks++." ICLR 2021 (β-concatenation analog).
    """
    N, ambient_dim = points.shape
    d = ambient_dim - 1  # per-block spatial dimension (nᵢ)
    n_total = N * d  # post-concat spatial dimension (n)

    # Digamma scale keeps E[log‖v_spatial‖] constant across the concat dim; s == 1 when N == 1.
    # Computed in float32 (float64 for float64 points), then rounded to the points' dtype:
    # `digamma(d / 2.0)` on a Python float is float64 under x64 and float32 without it, which gave a
    # float32 manifold different values depending on the flag. Computing it in bfloat16/float16
    # instead would change the half-precision values, which always came from the float32 scale.
    scale_dtype = jnp.float64 if points.dtype == jnp.float64 else jnp.float32
    half_d, half_n = jnp.asarray(d / 2.0, dtype=scale_dtype), jnp.asarray(n_total / 2.0, dtype=scale_dtype)
    scale_wide = jnp.exp(0.5 * (digamma(half_d) - digamma(half_n)))
    scale, scale_sq = scale_wide.astype(points.dtype), (scale_wide**2).astype(points.dtype)

    time_N = points[:, 0]  # (N,)
    space_ND = points[:, 1:]  # (N, d)

    space_scaled_flat = (scale * space_ND).reshape(-1)  # (N*d,)

    # Recompute the time coordinate so the scaled point lies on the (dN)-dim hyperboloid.
    time_sq = 1.0 / c + scale_sq * jnp.sum(time_N**2 - 1.0 / c)  # scalar
    time_new = jnp.sqrt(floor_at(time_sq, MIN_NORM))  # scalar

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
    """Compute FHCNN multinomial linear regression on the hyperboloid.

    Args:
        x: Hyperboloid point(s), shape (batch, in_dim)
        z: Hyperplane tangent normals at origin (time coord omitted), shape (out_dim, in_dim-1)
        r: Hyperplane translations, shape (out_dim, 1)
        c: Manifold curvature (positive)
        min_enorm: Minimum norm to avoid division by zero
        score_form: Static choice of how the ``asinh`` argument is evaluated; see
            :meth:`Hyperboloid.compute_mlr`. ``"direct"`` (default) is the code below,
            ``"combined"`` is :func:`_compute_mlr_combined`.

    Returns:
        MLR scores, shape (batch, out_dim)

    References:
        Ahmad Bdeir, et al. "Fully hyperbolic convolutional neural networks for computer vision."
            ICLR 2024 (arXiv:2303.15919).
    """
    _check_mlr_score_form(score_form)
    x0_B1 = x[:, 0:1]  # time coordinate
    x_rem_BD = x[:, 1:]  # space coordinates, D = in_dim-1
    # Pinned HIGHEST: this feeds the alpha_BP difference in `_compute_mlr_from_products`, and the
    # MLR logits are a decision quantity. Measured on an A100, the eager float32 gradient of
    # _compute_mlr goes from 1.5e-4 (TF32, the XLA:GPU default on Ampere/Hopper) to 2.7e-7 relative
    # vs a float64 reference.
    zx_rem_BP = jnp.einsum("bi,oi->bo", x_rem_BD, z, precision=MATMUL_PRECISION)
    if score_form == "combined":
        return _compute_mlr_combined(x0_B1, x_rem_BD, zx_rem_BP, z, r, c, min_enorm)
    return _compute_mlr_from_products(x0_B1, zx_rem_BP, z, r, c, min_enorm)


class _MLRDirectArgument(NamedTuple):
    """The direct form's ``asinh`` argument and the per-hyperplane quantities it is built from.

    Dimension key:
        B: batch    P: hyperplanes (out_dim)
    """

    sqrt_c: Float[Array, ""]
    sqrt_cr_1P: Float[Array, "1 out_dim"]  # scaled offsets rho
    z_enorm_P1: Float[Array, "out_dim 1"]  # ‖z‖, not floored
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
    sqrt_c = jnp.sqrt(c)
    sqrt_cr_1P = sqrt_c * r.T  # r:(P,1) → r.T:(1,P)
    # `safe_norm`, not `jnp.linalg.norm`: an all-zero hyperplane normal (one dead output channel,
    # or a class that was pruned to zero) is a perfectly ordinary input here, and `linalg.norm`'s
    # VJP at the zero vector is `z/‖z‖ = 0/0 = NaN`. The floor below cannot remove that — the NaN
    # is created inside the norm's own VJP, and the `where`'s zero cotangent meets it as
    # `0 * NaN = NaN`, poisoning the whole kernel gradient, not just that row. `safe_norm`'s
    # double-`where` gives an exact 0 value and an exactly-zero VJP there, so the dead row simply
    # receives no gradient.
    # The floor itself is `floor_at` — a `where` on a comparison against the constant — not
    # `clip`/`jnp.maximum`. On jax <= 0.11.1, `jnp.maximum(n, eps)` carries the tie-breaking JVP
    # `g * [n == ans] / (1 + [eps == ans])` (jax's `_balanced_eq`), which tests the *operand* for
    # bit equality with the *result*. That is safe only while both are the same value in the
    # compiled graph. XLA:GPU emits `n = sqrt(sum(z*z))` twice here — once as its own fusion, once
    # recomputed inside the backward fusion — and its per-process fusion autotuner may pick
    # different emitters for the two (NATIVE_EMITTER vs BLOCK_LEVEL_EMITTER/Triton). The two copies
    # then differ by 1 ulp, `[n == ans]` is false, and the entire `d‖z‖` branch of the gradient is
    # silently zeroed for that output row — measured 1.0e-2 relative on
    # `test_gradient_contract[linear_plfc-f32]`, firing in ~2 of 3 process launches on an A100.
    # Reported as jax-ml/jax#40564 and fixed upstream by jax-ml/jax#40578 (merged 2026-09-09,
    # first release after 0.11.1): the rule now compares the two operands, `n` against `eps`,
    # which is exactly what `floor_at` does. `floor_at` compares `n` against `min_enorm` (0.027 vs
    # 1e-15 here), which no 1-ulp disagreement can flip, keeps `maximum`'s NaN propagation, and
    # stays because the library supports `jax>=0.9`; the fixed `maximum` would be no cheaper.
    z_enorm_P1 = safe_norm(z)[:, None]  # (P,1)
    z_norm_1P = floor_at(z_enorm_P1, min_enorm).T  # (1,P)
    alpha_BP = -x0_B1 * sinh(sqrt_cr_1P) * z_norm_1P + cosh(sqrt_cr_1P) * zx_rem_BP
    asinh_arg_BP = sqrt_c * alpha_BP / z_norm_1P
    return _MLRDirectArgument(sqrt_c, sqrt_cr_1P, z_enorm_P1, z_norm_1P, asinh_arg_BP)


def _compute_mlr_from_products(
    x0_B1: Float[Array, "batch 1"],
    zx_rem_BP: Float[Array, "batch out_dim"],
    z: Float[Array, "out_dim in_dim_minus_1"],
    r: Float[Array, "out_dim 1"],
    c: ScalarCurvature,
    min_enorm: float = 1e-15,
) -> Float[Array, "batch out_dim"]:
    """:func:`_compute_mlr` from the time coordinate and the spatial product, op for op.

    :func:`_compute_mlr` forms ``zx_rem_BP = x[:, 1:] @ z.T`` and calls this, so its value and
    derivatives are unchanged. A caller that already holds the two quantities without the points
    themselves calls it directly: ``HyperboloidILNNConv2D`` computes the LogCat time coordinate
    of every patch with a window sum and the spatial product with a convolution, never building
    the LogCat point. Such a caller must form ``zx_rem_BP`` at ``MATMUL_PRECISION``, as
    :func:`_compute_mlr` does.

    Args:
        x0_B1: Time coordinates of the points, shape (batch, 1).
        zx_rem_BP: ``⟨x_s, z_p⟩`` for every point and hyperplane, shape (batch, out_dim).
        z: Hyperplane tangent normals at origin (time coord omitted), shape (out_dim, in_dim-1).
        r: Hyperplane translations, shape (out_dim, 1).
        c: Manifold curvature (positive).
        min_enorm: Minimum norm to avoid division by zero.

    Returns:
        MLR scores, shape (batch, out_dim).
    """
    arg = _mlr_direct_argument(x0_B1, zx_rem_BP, z, r, c, min_enorm)
    # No clamp on the asinh argument: `asinh` is defined on all of R with derivative
    # `1/√(1+x²) ≤ 1`, and the only infinite argument comes from a point that has already
    # overflowed the float32 manifold — the retired `smooth_clamp` to ±log(2/eps) turned that
    # into a finite, plausible logit and hid the divergence. Its bound was dtype-dependent, so
    # at c = 1, radius 5, default init the float32 logits sat 9.4e-2 (D = 128) / 1.8e-1
    # (D = 32) from the float64 ones relative to the largest logit, and every clamped cell had
    # an exactly-zero input gradient.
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
    """The hyperboloid adapter of :func:`~hyperbolix.manifolds._mlr_common._mlr_busemann_w_chord`: ``w = x₀ - s·q``.

    With ``R = ‖x_s‖`` and ``x̂ = x_s/R``: ``sum = x₀``, ``radial = R``, and ``gap = x₀ - R = 1/(c·(x₀ + R))``
    on the sheet, so a far row (``√c·R > _NEAR_ORIGIN``) gets ``w = 1/(c·(x₀ + R)) + (R/2)·(‖x̂ - s·ẑ‖² +
    deficit)``. Near rows take ``x₀ - s·q`` and feed the unselected chord branch ``R = 1/√c`` and
    ``x̂ = 0``, finite at every curvature and every order. ``q = ⟨x_s, ẑ⟩``. An infinite or NaN time
    coordinate gives NaN (the ``where`` on ``x₀``; see :func:`_compute_mlr_combined`). Shared by the
    FHCNN, Proper Velocity and FGG heads, and, with one point and one direction at ``s = +1``, by the
    Busemann argument :func:`_busemann_arg`.

    Dimension key:
        B: batch    P: hyperplanes (out_dim)    D: spatial dim
    """
    x0_w_B1 = jnp.where(jnp.isfinite(x0_B1), x0_B1, jnp.nan)  # see `_compute_mlr_combined`
    radius_B1 = safe_norm(x_s_BD)[:, None]  # R
    near_B1 = sqrt_c * radius_B1 <= _NEAR_ORIGIN  # False on NaN
    radius_far_B1 = jnp.where(near_B1, 1.0 / sqrt_c, radius_B1)
    x_hat_BD = jnp.where(near_B1, jnp.zeros_like(x_s_BD), x_s_BD / radius_far_B1)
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

    With the unit normal ``ẑ = z/‖z‖``, the scaled offset ``rho = √c·r``, ``q = ⟨x_s, ẑ⟩`` and
    ``s = sign(rho)`` (``+1`` at ``rho = 0``), the direct form evaluates

        A = √c·(cosh(rho)·q - sinh(rho)·x₀),        score = ‖z‖·asinh(A)/√c.

    Near the hyperplane ``A`` is O(1) while both products are about ``e^{a+|rho|}/4`` (``a`` the scaled
    radius of ``x``). ``cosh rho = e^{-|rho|} + sinh|rho|`` regroups the same number as

        A = √c·(e^{-|rho|}·q - sinh(rho)·w),        w = x₀ - s·q,

    whose two products are about ``e^{a-|rho|}·tanh|rho|/2`` there, provided ``w`` (the Busemann
    argument of ``x`` towards ``s·ẑ``) is not formed by that subtraction. With ``R = ‖x_s‖`` and
    ``x̂ = x_s/R``, ``x₀ - R = 1/(c·(x₀ + R))`` on the sheet and ``R - s·q = (R/2)·‖x̂ - s·ẑ‖²``, so

        w = 1/(c·(x₀ + R)) + (R/2)·‖x̂ - s·ẑ‖²,

    two non-negative terms for every pair whatever the sign of ``q`` (:func:`_mlr_combined_hyperboloid_w`,
    the hyperboloid adapter of the chart-independent core in ``_mlr_common``). A row
    with ``√c·R ≤ _NEAR_ORIGIN`` takes ``w = x₀ - s·q`` as written, which loses nothing there
    (``w ≥ 0.9·x₀``). ``q`` is the direct form's product divided by ``‖z‖``.

    The form uses ``x₀² - ‖x_s‖² = 1/c``, so ``x`` must lie on the sheet of curvature ``c``. Its value
    and its derivatives along the sheet are those of the direct form; the partial derivatives in
    ``x₀`` alone, or in ``c`` at a fixed ambient ``x``, differ from them by a multiple of the
    constraint's gradient on the far rows (and so jump at ``√c·R = _NEAR_ORIGIN``), which cancels for
    any ``x`` that upstream code keeps on the sheet.

    Every pair is evaluated in this form, with one (B, P, D) array of differences. Plain autodiff
    throughout.

    Guards, each on a finite input:

    * ``‖z‖`` is ``safe_norm`` floored at ``min_enorm``, as in the direct form. For a row with
      ``‖z‖ < min_enorm`` that leaves ``‖ẑ‖ < 1`` (``ẑ = 0`` for a zero row), and the chord identity
      needs a unit ``ẑ``: the deficit ``1 - ‖ẑ‖²`` is added to the chord there, which makes
      ``chord + deficit = 2 - 2s·⟨x̂, ẑ⟩`` exactly and the row's value and derivatives of every order
      those of the direct form (``ẑ = z/min_enorm`` is linear in ``z`` there).
    * ``|rho|`` is ``s·rho`` with ``s = +1`` at ``rho = 0``, not ``abs``: ``abs`` has derivative 0 at 0,
      which would drop the ``-s·q`` that cancels the ``s·q`` inside ``w`` in ``∂A/∂rho``.
    * The per-row ``where`` on ``√c·R ≤ _NEAR_ORIGIN``. The two terms of the polar ``w`` each have a
      kink in ``R`` at ``x_s = 0``, and only their sum is smooth: sharing one floored ``R`` between
      the unit vector and the chord prefactor gives the right value and first derivative there,
      but a Hessian in ``x_s`` of ``I/MIN_NORM``. For the near rows the unselected polar branch is
      fed ``R = 1/√c`` and ``x̂ = 0``, finite at every curvature and every order.

    An infinite or NaN time coordinate gives NaN scores for its row (the ``where`` on ``x₀``):
    otherwise ``x₀ = ±inf`` on a finite spatial part would divide the radial term to zero and
    return a finite score. Every other non-finite input propagates through the arithmetic. Past a
    scaled offset ``|rho|`` of 87.8 (float32; 702.7 in float64) both forms compute with the clipped
    ``sinh`` of ``math_utils`` and return the score of the clipped offset, until the product of that
    ``sinh`` with ``x₀`` (here with ``w``) overflows; the score is then ``inf`` or NaN. That is outside
    every trained range, and no check is added to the transcendentals.
    """
    arg = _mlr_direct_argument(x0_B1, zx_rem_BP, z, r, c, min_enorm)
    sqrt_c, rho_1P, z_norm_1P = arg.sqrt_c, arg.sqrt_cr_1P, arg.z_norm_1P

    zh_PD = z / z_norm_1P.T  # unit normals, ‖ẑ‖ < 1 on rows below the floor
    below_floor_P1 = arg.z_enorm_P1 < min_enorm
    zh_sq_P1 = jnp.sum(zh_PD * zh_PD, axis=-1, keepdims=True)
    deficit_1P = jnp.where(below_floor_P1, 1.0 - zh_sq_P1, jnp.zeros_like(zh_sq_P1)).T  # 1 - ‖ẑ‖², 0 above the floor
    sign_1P = _offset_sign(rho_1P)
    q_BP = zx_rem_BP / z_norm_1P  # ⟨x_s, ẑ⟩ from the pinned product

    w_BP = _mlr_combined_hyperboloid_w(x0_B1, x_s_BD, q_BP, zh_PD, deficit_1P, sign_1P, sqrt_c, c)
    asinh_arg_BP = sqrt_c * _mlr_combined_arg(q_BP, w_BP, jnp.exp(-(sign_1P * rho_1P)), sinh(rho_1P))

    # No clamp on the asinh argument, as in `_compute_mlr_from_products`.
    return z_norm_1P * (asinh(asinh_arg_BP) / sqrt_c)


def _busemann_arg(x: Float[Array, "dim_plus_1"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``x₀ - ⟨x_s, v⟩`` for unit ``v`` (or ``v = 0``), as two non-negative terms (the chord form).

    This is the argument of the Busemann log (:func:`_busemann`) and of the horospherical
    projection that reuses it. Written literally it is a difference of two ``O(sinh a)`` numbers
    whose result is ``O(e^{-a})`` for the aligned direction. With ``R = ‖x_s‖`` and ``x̂ = x_s/R``,
    the sheet gives ``x₀ - R = 1/(c·(x₀ + R))`` and the unit norms give
    ``R - ⟨x_s, v⟩ = (R/2)·‖x̂ - v‖²``, so::

        x₀ - ⟨x_s, v⟩ = 1/(c·(x₀ + R)) + (R/2)·‖x̂ - v‖²,

    two non-negative terms whatever the sign of ``⟨x_s, v⟩``. It is the ``w`` of the combined MLR
    score towards ``s·ẑ = v``, and is evaluated by the same code: the hyperboloid adapter
    :func:`_mlr_combined_hyperboloid_w` (one point, one direction, ``s = +1``) of the chart-free core
    :func:`~hyperbolix.manifolds._mlr_common._mlr_busemann_w_chord`. The chord is summed from the
    difference ``x̂ - v``, never from the expanded ``2 - 2⟨x̂, v⟩``. A point with
    ``√c·R ≤ _NEAR_ORIGIN`` takes ``x₀ - ⟨x_s, v⟩`` as written, which loses nothing there (the value
    is at least ``0.9·x₀``); its unselected chord branch is fed ``R = 1/√c`` and ``x̂ = 0``, finite at
    every order.

    A zero ``v`` (the row ``safe_normalize`` returns for a zero kernel row) is short on purpose: it
    gets the core's ``deficit = 1 - ‖v‖²``, which makes ``‖x̂ - v‖² + deficit = 2 - 2⟨x̂, v⟩`` exactly,
    so the value is ``x₀`` and the derivatives of every order are those of ``x₀ - ⟨x_s, v⟩``. Every
    other ``v`` is taken as unit (``deficit = 0``): the chord then absorbs the rounding of ``‖v‖``
    (see the core's docstring).

    The form uses ``x₀² - ‖x_s‖² = 1/c``, so ``x`` must lie on the sheet of curvature ``c``. Its value
    and its derivatives along the sheet are those of ``x₀ - ⟨x_s, v⟩``; the partial derivatives in
    ``x₀`` alone, or in ``c`` at a fixed ambient ``x``, differ from them by a multiple of the
    constraint's gradient on the far points (and jump at ``√c·R = _NEAR_ORIGIN``). An infinite or NaN
    time coordinate gives NaN; every other non-finite input propagates through the arithmetic. No
    floor (the divisor ``x₀ + R`` is at least ``1/√c``), plain autodiff.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        v: Unit ideal direction (spatial), or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        ``x₀ - ⟨x_s, v⟩``, scalar and non-negative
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
    """Closed-form Lorentz Busemann function ``B^v(x)`` (point-to-horosphere coordinate).

    For a unit ideal direction ``v ∈ S^{n-1}`` (a *spatial* unit vector, dim ``d``) and a
    hyperboloid point ``x`` (ambient dim ``d+1``, time first), with curvature ``c = -K > 0``
    (Chen et al. 2026, Eq. 4)::

        B^v(x) = (1/√c) · log( √c · (x_t - ⟨x_s, v⟩) )

    with ``x_t = x[0]``, ``x_s = x[1:]``. The argument ``x_t - ⟨x_s, v⟩`` equals ``-⟨x, ω⟩_L``
    for the null lift ``ω = (1, v)`` and is strictly positive on the upper sheet
    (Cauchy-Schwarz: ``x_t = √(1/c + ‖x_s‖²) ≥ ‖x_s‖ ≥ ⟨x_s, v⟩``); it → 0 only as ``x``
    runs off to the ideal point ``v``. :func:`_busemann_arg` evaluates it as the sum of two
    non-negative terms ``1/(c·(x_t + R)) + (R/2)·‖x̂ - v‖²`` (``R = ‖x_s‖``, ``x̂ = x_s/R``; as
    written within ``√c·R ≤ 0.1``), so no ``MIN_NORM`` floor is needed and a direction aligned with
    ``x_s`` keeps its float32 accuracy far out. ``B^v(origin) = 0`` for unit ``v``.

    ``v`` is assumed unit-norm and is **not** normalized here — callers (the BMLR/BFC layers,
    or a downstream horospherical projection) normalize their direction set to the sphere. The one
    other direction accepted is the zero vector, which ``safe_normalize`` returns for a zero kernel
    row: it gives ``B = log(√c·x_t)/√c``.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        v: Unit ideal direction (spatial), shape (dim,)
        c: Curvature (positive)

    Returns:
        Busemann coordinate B^v(x), scalar

    References:
        Chen, Schölkopf, and Sebe. "Hyperbolic Busemann Neural Networks." 2026, Eq. 4.
    """
    sqrt_c = jnp.sqrt(c)
    return jnp.log(sqrt_c * _busemann_arg(x, v, c)) / sqrt_c


def _busemann_tangent(v: Float[Array, "dim_plus_1"], omega: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """:func:`_busemann` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v = (0, v_s)`` itself.

    With ``t = √c‖v_s‖`` the point sits at scaled radius ``t``: ``√c·x₀ = cosh t`` and
    ``√c·x_s = sinh(t)·v̂``, so for a unit ``ω`` the Busemann coordinate is
    ``√c·B^ω(x) = log(cosh t - sinh t·⟨ω, v̂⟩)``. That is the Poincaré tangent form
    (:func:`poincare._busemann_tangent`) with ``2t`` replaced by ``t``: the ball's origin metric is
    ``4·I``, so its ``expmap_0`` reaches twice the scaled radius. It is evaluated by the same core,
    :func:`poincare._busemann_tangent_core`, at ``h = t/2`` (the point's image in the ball is
    ``tanh(t/2)·v̂/√c``)::

        t ≤ 2:  log(cosh²(t/2) · ‖ω - tanh(t/2)·v̂‖²)
        t > 2:  t + log(e^{-2t} + (1 - e^{-2t}) · ‖ω - v̂‖²/4)

    and the lifted point is never formed. The value and the derivative at ``v = 0`` and across the
    seam are handled by the core, and in float64 ``√c·B`` agrees with ``busemann(expmap_0(v))`` to
    ≤ 1e-14 for a random ``ω`` (an ``ω`` close to ``v̂`` is ill-conditioned there too, see below).

    In float32 the route through the lifted point now holds as far as the point does: with the
    chord form of :func:`_busemann_arg` its gradient for a generic ``ω`` stays within 2e-6 of
    float64 until the float32 point overflows (between ``t = 45`` and 46 at ``c = 1``, at 44.5 at
    ``c = 0.3``), on
    CPU and on an A100 with jax 0.12.1 and on an A100 with jax 0.9.1 (measured, through
    ``busemann(expmap_0(v))`` and through both Busemann layers). On CPU with jax 0.9.1 the input
    gradient passes 1e-5 at ``t ≈ 40`` to 41, reaches 3e-3 to 8e-3 at ``t = 42`` and 1.0 at 44 (cause
    not isolated; the kernel gradients stay within 2e-6, and through ``HyperboloidBusemannLinear``
    the input gradient holds to ``t = 42``). The quotient form
    ``(1/c + ‖x_s - q·v‖²)/(x₀ + q)`` that :func:`_busemann_arg` used before broke much earlier: on
    CPU with jax 0.9.1, whose reverse rule for division multiplies the cotangent by the squared
    divisor, its backward pass flushed an ``~e^{-3t}`` intermediate to zero past ``t ≈ 29.4`` at
    ``c = 0.3`` and ``29.8`` at ``c = 1``, and the input and direction gradients of the Busemann
    layers were then off by 5e-2 to 1.07 relative to their largest entry with the scores still
    right (through the MLR head the input gradient was already off by 3e-3 to 1e-2 at ``t = 28``;
    on an A100 with jax 0.9.1 from ``t ≈ 35``; on CPU with jax 0.12.1 from 41 to 44.5,
    depending on the size of the incoming cotangent). Past ``t ≈ 45`` (``c = 1``) the lifted point
    itself overflows and the scores are NaN. The closed form here has neither limit. Its only
    non-finite case is a row exactly on ``ω`` (``‖ω - v̂‖ = 0``), which returns ``-inf`` once
    ``e^{-2t}`` leaves the float32 range: from ``t ≈ 43.7`` where subnormals are flushed, 51.7
    where they are kept.

    Neither route removes the conditioning of an ``ω`` close to ``v̂``. Its misalignment is read off
    float32 directions, and a direction error ``δ`` moves ``√c·B`` by up to ~``δ·sinh t``. For ``ω``
    and ``v̂`` that agree up to float32 rounding, the float32 ``√c·B`` sits 9e-5 to 1.2e-4 from
    float64 at ``t = 12`` and 0.1 to 3 away at ``t = 20`` (median 0.8 over 32 draws). The lift route
    with the chord form is no worse at ``t = 12`` (largest error over 32 draws 1.4e-4 for both routes
    in a later probe, 3.5e-4 with the quotient form) and is 0.5 to 3.7 away at ``t = 20`` (median 1.2).

    ``ω`` must be unit, as for :func:`_busemann`. Both forms use ``‖ω‖ = 1``, so the ``ω``-gradient
    differs from the lift route's by a multiple of ``ω``, which the row normalization of the Busemann
    layers projects out. At small ``t`` that multiple is ~``2ω`` against a tangential part of size
    ~``t``, so after the projection the direction gradient carries a relative float32 error that
    grows like ``1/t`` (4 to 9 times ``eps/t``), as in the Poincaré form: through the regression head
    1.0e-3 at ``t = 1e-3`` and 4.6e-6 at ``t = 0.1``, where the lift route had 2e-7.

    The time slot ``v[0]`` of a tangent vector at the origin is zero and is not read; ``expmap_0``
    folds a non-zero ``v[0]`` into a Minkowski norm instead.

    Args:
        v: Tangent vector at the origin in ambient representation, shape (dim+1,)
        omega: Unit ideal direction (spatial), or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        Busemann coordinate B^omega(expmap_0(v)), scalar
    """
    sqrt_c = jnp.sqrt(c)
    v_s = v[1:]
    # One norm per point and one difference norm per pair; the lift route paid `_expmap_0`'s
    # Minkowski norm and `_proj`'s time slot per point, and `_busemann_arg`'s dot and perpendicular
    # norm per pair. The floor makes `tanh(t/2)/‖v_s‖ = √c/2` at v = 0.
    v_norm = floor_at(safe_norm(v_s), MIN_NORM)
    return _busemann_tangent_core(0.5 * (sqrt_c * v_norm), v_norm, v_s, omega) / sqrt_c


def _centered_busemann(x: Float[Array, "dim_plus_1"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """The Busemann function minus its direction-independent part, ``B^v(x) - log(cosh a)/√c``.

    With ``a = √c·d(0, x)`` and ``x̂ = x_s/‖x_s‖``, ``√c·B^v(x) = log cosh a + log(1 - tanh(a)·⟨v, x̂⟩)``
    for a unit ``v``; the first term is the same for every direction. On the sheet
    ``cosh a = √c·x₀``, so the remaining term is the Busemann argument of :func:`_busemann` over the
    time coordinate, where :func:`_busemann` multiplies it by ``√c``::

        B^v(x) - log(cosh a)/√c = (1/√c)·log((x₀ - ⟨x_s, v⟩) / x₀)

    The numerator is :func:`_busemann_arg`, so its chord form, its near-origin branch
    (``√c·‖x_s‖ ≤ 0.1``) and its deficit for a zero ``v`` carry over: divided by ``x₀`` the far form
    is ``(1 - T) + T·‖x̂ - v‖²/2`` with ``T = ‖x_s‖/x₀ = tanh a`` and ``1 - T = 1/(c·x₀·(x₀ + ‖x_s‖))``,
    two non-negative terms, and a zero ``v`` scores ``log(1) = 0``. ``x₀ ≥ 1/√c`` on the sheet, so the
    division needs no floor. The value and the derivatives along the sheet are those of the literal
    quotient (the caveats of :func:`_busemann_arg` for derivatives off the sheet apply). An infinite
    or NaN coordinate gives NaN.

    Args:
        x: Hyperboloid point, shape (dim+1,)
        v: Unit ideal direction (spatial), or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        ``B^v(x) - log(cosh a)/√c``, scalar
    """
    sqrt_c = jnp.sqrt(c)
    return jnp.log(_busemann_arg(x, v, c) / x[0]) / sqrt_c


def _centered_busemann_tangent(
    v: Float[Array, "dim_plus_1"], omega: Float[Array, "dim"], c: ScalarCurvature
) -> Float[Array, ""]:
    """:func:`_centered_busemann` of ``x = expmap_0(v)``, evaluated on the tangent vector ``v = (0, v_s)`` itself.

    With ``t = √c‖v_s‖`` the point sits at scaled radius ``a = t``, so the score is
    ``log(1 - tanh(t)·⟨ω, v̂⟩)/√c``, evaluated by
    :func:`poincare._centered_busemann_tangent_core` without forming the lifted point::

        t ≤ 0.1:  1 - ⟨ω, (tanh(t)/‖v_s‖)·v_s⟩
        t > 0.1:  (1 - tanh t) + tanh(t)·‖ω - v̂‖²/2,   1 - tanh t = 2e^{-2t}/(1 + e^{-2t})

    The time slot ``v[0]`` is not read.

    Args:
        v: Tangent vector at the origin in ambient representation, shape (dim+1,)
        omega: Unit ideal direction (spatial), or the zero vector, shape (dim,)
        c: Curvature (positive)

    Returns:
        ``B^omega(expmap_0(v)) - log(cosh t)/√c``, scalar
    """
    sqrt_c = jnp.sqrt(c)
    v_s = v[1:]
    v_norm = floor_at(safe_norm(v_s), MIN_NORM)
    return _centered_busemann_tangent_core(sqrt_c * v_norm, v_norm, v_s, omega) / sqrt_c


def _lorentz_boost(mu: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1 dim_plus_1"]:
    """Lorentz boost matrix ``B`` that sends ``mu`` to the origin (``B @ mu = origin``).

    Builds the pure Lorentz boost — a symmetric, proper, orthochronous Lorentz
    transformation — carrying the hyperboloid point ``mu`` to the manifold origin
    ``[1/√c, 0, ..., 0]``. With the Lorentz factor ``gamma = √c·mu₀`` (≥ 1) and the
    coordinate velocity ``v = mu_s / mu₀`` (``‖v‖ < 1``)::

        B = [[ gamma,       -gamma·vᵀ                    ],
             [-gamma·v,   I_d + gamma²/(1+gamma)·(v vᵀ)      ]]

    ``B`` is symmetric, so a batch of row-vector points is boosted by ``x_NA @ B.T``
    (equivalently ``x_NA @ B``); always follow with :func:`_proj_batch` to clear the
    float rounding off the constraint surface. The inverse boost is the boost of
    ``[mu₀, -mu_s]`` (i.e. ``B`` with ``v → -v``). The ``gamma → 1`` limit (``mu`` at the
    origin) is benign: ``v → 0`` and ``B → I``.

    Args:
        mu: Hyperboloid point to send to the origin, shape (dim+1,).
        c: Curvature (positive).

    Returns:
        Boost matrix ``B``, shape (dim+1, dim+1), with ``B @ mu = origin``.

    References:
        Chami et al. "HoroPCA: Hyperbolic dimensionality reduction via horospherical
            projections." ICML 2021 (Fréchet-mean centering).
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
    """Hyperboloid manifold with automatic dtype casting.

    Provides all manifold operations with automatic casting of array inputs
    to the specified dtype. This eliminates the need for manual casting and
    provides better numerical stability control.

    Args:
        dtype: Target JAX dtype for computations (default: jnp.float32)

    Examples:
        >>> import jax.numpy as jnp
        >>> from hyperbolix.manifolds.hyperboloid import Hyperboloid
        >>>
        >>> # Create manifold with float64 for better precision
        >>> manifold = Hyperboloid(dtype=jnp.float64)
        >>>
        >>> # The curvature is an argument of every operation, not a property of the manifold
        >>> o = manifold.origin(0.5, dim=3)
    """

    _MIN_POINT_DIM = 2  # the time coordinate and at least one spatial coordinate

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The hyperboloid origin ``[1/√c, 0, ..., 0]`` of ambient length ``dim`` (time coordinate included).

        ``dim`` is the length of the returned point, ``spatial + 1``: ``origin(c, dim=3)`` is a point of the
        2-dimensional hyperboloid in R^3. The smallest is ``dim=2``, a point of the hyperbolic line; ``dim=1``
        (a time coordinate alone) raises ``ValueError``.
        """
        return _create_origin(self._cast_c(c), _point_dim(dim, self._MIN_POINT_DIM) - 1, self.dtype)

    def minkowski_inner(self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"]) -> Float[Array, ""]:
        """Compute Minkowski inner product ⟨x, y⟩_L = -x₀y₀ + ⟨x_rest, y_rest⟩.

        This is the literal form ``-x₀·y₀ + ⟨x_s, y_s⟩``, whose two terms are each
        ``O(cosh²(a)/c)`` and cancel, so the absolute rounding error is about ``eps·cosh²(a)/c``
        (float32: 0.26 at ``a = 8``, reaching 1 at ``a ≈ 8.7`` for ``c = 1``). The library's own
        pairwise operations do not use this form. It remains inside ``tangent_proj`` and
        ``egrad2rgrad``, where no more accurate formula exists, and in the layers that form
        ``<x, y>_L`` through a matrix product (attention scores, the MLR heads, the FGG product
        ``x @ V``), which carry this error at large radius
        (``docs/user-guide/numerical-stability/limits-by-layer.md``). Do not
        use it to recover ``⟨x, x⟩_L = -1/c``, to check manifold membership, or to form distances —
        use ``dist``/``sqdist``/``tangent_inner``/``is_in_manifold``, which are cancellation-free
        (see ``docs/user-guide/numerical-stability/index.md``).
        """
        return _minkowski_inner(self._cast(x), self._cast(y))

    def proj(self, x: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
        """Project point onto hyperboloid."""
        return _proj(self._cast(x), self._cast_c(c))

    def proj_batch(self, x: Float[Array, "... dim_plus_1"], c: ScalarCurvature) -> Float[Array, "... dim_plus_1"]:
        """Project batched points onto hyperboloid (handles arbitrary leading dimensions)."""
        return _proj_batch(self._cast(x), self._cast_c(c))

    def addition(
        self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Lorentz gyrovector addition ``x ⊕ y = Exp_x(PT_{0→x}(Log_0(y)))``.

        The intrinsic Lorentz addition of Chen et al. (2025) / Shi et al. (2026, Eq. 1).
        Forms a gyrocommutative gyrogroup with identity = origin and inverse
        ``⊖x = (-1) ⊙ x = [x₀, -x_s]``; matches Poincaré Möbius addition under the
        stereographic isometry. ``scalar_mul`` provides the companion gyro scaling (Eq. 2).
        """
        return _addition(self._cast(x), self._cast(y), self._cast_c(c))

    def gyro_difference(
        self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Gyro-difference ``(⊖x) ⊕ y``, evaluated without the ambient cancellation.

        Mathematically identical to ``addition(scalar_mul(-1, x), y)``; use this whenever the
        result is expected much closer to the origin than the operands (centering a batch,
        differences, distances between far points). See :func:`_gyro_difference`.
        """
        return _gyro_difference(self._cast(x), self._cast(y), self._cast_c(c))

    def scalar_mul(
        self, r: float | Float[Array, ""], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Scalar multiplication on hyperboloid."""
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
        """Geodesic distance between hyperboloid points.

        ``smoothed=True`` adds a strictly positive floor ``2·arcsinh(10·eps)/√c`` in quadrature, so the
        gradient at coincident points is defined (used by ``HoroPCA``). It is a Python bool and stays
        static under JIT; a traced value raises.

        At a coincident pair ``dist`` is not differentiable and returns 0 with gradient 0, so
        ``dist(x, y)**2`` has Hessian 0 there, where the true one is twice the metric: use :meth:`sqdist`
        for the squared distance.
        """
        return _dist(self._cast(x), self._cast(y), self._cast_c(c), smoothed)

    def dist_0(self, x: Float[Array, "dim_plus_1"], c: ScalarCurvature, *, smoothed: bool = False) -> Float[Array, ""]:
        """Geodesic distance from the origin, ``arcsinh(√c·‖x_s‖)/√c``.

        Read off the **spatial** part; ``x₀`` is ignored, so an off-sheet input gets the radius of
        its :meth:`proj` projection (the same convention ``proj`` itself follows). A raw
        ``jax.grad`` of this therefore has its support on ``x_s`` rather than ``x₀``; the two
        differ by a multiple of the constraint normal, so the Riemannian gradient after
        :meth:`egrad2rgrad` / :meth:`tangent_proj` is identical and optimizers are unaffected.

        ``smoothed=True`` floors the spatial radius in quadrature (floor ``arcsinh(20·eps)/√c``).
        """
        return _dist_0(self._cast(x), self._cast_c(c), smoothed)

    def sqdist(self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared geodesic distance ``d(x, y)²``.

        Twice differentiable on every pair: at a coincident pair its Hessian is twice the metric, where
        ``dist(x, y)**2`` has Hessian 0. Use it for losses and second-order methods on squared distances.
        Evaluated as ``(4/c)·arcsinh(S)²`` with ``S = sinh(√c·d/2)`` from :func:`_half_angle`
        (:func:`_dist_squared`). For the squared Lorentzian dissimilarity ``-2/c - 2⟨x, y⟩_L``,
        see :meth:`lorentzian_sqdist`.
        """
        return _dist_squared(self._cast(x), self._cast(y), self._cast_c(c))

    def lorentzian_sqdist(
        self, x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Squared Lorentzian distance ``d_L²(x, y) = -2/c - 2⟨x,y⟩_L`` (Law et al. 2019).

        That is the mathematical definition; it is evaluated cancellation-free as
        ``d_L² = 4·sinh²(√c·d(x,y)/2)/c`` with ``sinh²(√c·d/2)`` from :func:`_half_angle` instead of the
        literal ``-2/c - 2⟨x,y⟩_L`` subtraction, whose two terms cancel for close pairs, as do the two
        terms of ``⟨x,y⟩_L`` at large radius
        (see :func:`_sqdist`'s docstring for the full derivation).

        A fast, ``acosh``-free dissimilarity that is monotone in the geodesic :meth:`dist`
        (``d_L² = (2/c)(cosh(√c·d) - 1)``) but is **not** the squared geodesic distance (that is
        :meth:`sqdist`) and **not** a true metric. Prefer it where a smooth monotone distance proxy
        suffices (contrastive / commitment / attention scores).
        """
        return _sqdist(self._cast(x), self._cast(y), self._cast_c(c))

    def expmap(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Exponential map: map tangent vector v at point x to manifold."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
        """Exponential map from origin."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def retraction(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Retraction: first-order approximation of exponential map."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    def logmap(
        self, y: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Logarithmic map: map point y to tangent space at point x."""
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1"]:
        """Logarithmic map from the origin, ``[0, arcsinh(√c‖y_s‖)/(√c‖y_s‖) · y_s]``.

        Like :meth:`dist_0` it reads the radius off the **spatial** part and ignores ``y₀``, so an
        off-sheet input is treated as its :meth:`proj` projection. ``‖log_0(y)‖ = dist_0(y)`` holds
        by construction at every radius.
        """
        return _logmap_0(self._cast(y), self._cast_c(c))

    def ptransp(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Parallel transport tangent vector v from point x to point y."""
        return _ptransp(self._cast(v), self._cast(x), self._cast(y), self._cast_c(c))

    def ptransp_0(
        self, v: Float[Array, "dim_plus_1"], y: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Parallel transport tangent vector v from origin to point y."""
        return _ptransp_0(self._cast(v), self._cast(y), self._cast_c(c))

    def tangent_inner(
        self, u: Float[Array, "dim_plus_1"], v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Compute inner product of tangent vectors u and v at point x."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Compute norm of tangent vector v at point x."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(
        self, grad: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Convert Euclidean gradient to Riemannian gradient."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    def tangent_proj(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature
    ) -> Float[Array, "dim_plus_1"]:
        """Project vector v onto tangent space at point x."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def is_in_manifold(self, x: Float[Array, "dim_plus_1"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Check if point x lies on hyperboloid (``atol`` default: :func:`default_atol`)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim_plus_1"], x: Float[Array, "dim_plus_1"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check if vector v lies in tangent space at point x (``atol`` default: :func:`default_atol`)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)

    def hcat(
        self,
        points: Float[Array, "N n"],
        c: ScalarCurvature,
    ) -> Float[Array, "dN_plus_1"]:
        """Hyperbolic concatenation of N points into one point."""
        return _hcat(self._cast(points), self._cast_c(c))

    def log_radius_concat(
        self,
        points: Float[Array, "N n"],
        c: ScalarCurvature,
    ) -> Float[Array, "dN_plus_1"]:
        """Log-radius-preserving concatenation of N points (Shi et al. 2026, Sec. 4.3).

        Like :meth:`hcat`, but shrinks each block's spatial part by the digamma factor
        ``s = exp(½·(ψ(d/2) - ψ(N·d/2))) ≈ 1/√N`` so the expected log spatial radius is
        invariant to the number of concatenated blocks. Reduces to :meth:`hcat` when
        ``N == 1``.
        """
        return _log_radius_concat(self._cast(points), self._cast_c(c))

    def embed_spatial_0(self, v_spatial: Float[Array, "... n"]) -> Float[Array, "... n_plus_1"]:
        """Embed spatial vector as tangent vector at origin."""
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
        """Compute multinomial linear regression on hyperboloid.

        ``score_form`` is a static choice of how the score's ``asinh`` argument
        ``A = √c·(cosh(rho)·q - sinh(rho)·x₀)`` is evaluated, with ``rho = √c·r`` the scaled offset and
        ``q = ⟨x_s, z/‖z‖⟩``; any other value raises ``ValueError``:

        - ``"direct"`` (default): the two products as written. Near its hyperplane a float32 score
          loses accuracy as ``e^{a+|rho|}`` grows (``a`` the scaled radius of ``x``).
        - ``"combined"``: ``A = √c·(e^{-|rho|}·q - sinh(rho)·w)`` with ``w = x₀ - sign(rho)·q`` formed
          without the subtraction, as ``1/(c·(x₀ + R)) + (R/2)·‖x_s/R - sign(rho)·z/‖z‖‖²`` with
          ``R = ‖x_s‖``. Its two products are of size ``e^{a-|rho|}``, so, unlike in the direct form,
          the offset does not add to the error of a far input near its hyperplane: it helps a head
          with large offsets. It uses
          the sheet constraint, so ``x`` must lie on the hyperboloid of curvature ``c``, and it
          evaluates batch·out_dim·dim differences elementwise, where the direct form is one
          matrix product.

        The combined form gives the direct form's value for an ``x`` on the sheet of the ``c`` that
        is passed, and its derivatives for an ``x`` built from that ``c`` (by a layer that takes
        ``c``, or from ``x_s`` with ``x₀ = √(1/c + ‖x_s‖²)``). At a fixed stored ``x`` the derivative
        in ``c`` differs from the direct form's, and the gradient in ``x`` differs from it by a
        multiple of the sheet's normal (in every coordinate, not only ``x₀``).

        In float32, past a scaled offset ``|√c·r|`` of 87.8, both forms compute with the clipped
        ``sinh`` of ``math_utils`` and return the score of the clipped offset, until the product of
        that ``sinh`` with ``x₀`` (in the combined form with ``w``, at most ``2·x₀``) overflows; the
        score is then ``inf`` or NaN. That is outside every trained range, and no check is added.
        """
        _check_mlr_score_form(score_form)
        return _compute_mlr(self._cast(x), self._cast(z), self._cast(r), self._cast_c(c), eps, score_form)

    def busemann(self, x: Float[Array, "dim_plus_1"], v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Closed-form Lorentz Busemann function ``B^v(x) = (1/√c)·log(√c·(x_t - ⟨x_s, v⟩))``.

        Point-to-horosphere coordinate (Chen et al. 2026, Eq. 4). ``v`` must be a *unit*
        spatial direction (dim ``d``) — it is **not** normalized internally. Single point
        ``(d+1,)`` → scalar; use :func:`jax.vmap` for batching and over a direction set.
        ``B^v(origin) = 0``.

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

        Private: the tangent-input path of the Busemann layers (see :func:`_busemann_tangent`).
        ``omega`` must be a unit spatial direction or the zero vector; the time slot ``v[0]`` is not read.
        """
        return _busemann_tangent(self._cast(v), self._cast(omega), self._cast_c(c))

    def _centered_busemann(
        self, x: Float[Array, "dim_plus_1"], v: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """``busemann(x, v, c) - log(cosh a)/√c``, ``a = √c·d(0, x)``: the direction-dependent part.

        Private: the score of the Busemann linear layer with ``centered_score=True`` (see
        :func:`_centered_busemann`). ``v`` must be a unit spatial direction or the zero vector.
        """
        return _centered_busemann(self._cast(x), self._cast(v), self._cast_c(c))

    def _centered_busemann_tangent(
        self, v: Float[Array, "dim_plus_1"], omega: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """``_centered_busemann(expmap_0(v), omega, c)`` from the tangent vector ``v = (0, v_s)``, without the lifted point.

        Private: the tangent-input path of ``centered_score=True`` (see :func:`_centered_busemann_tangent`).
        The time slot ``v[0]`` is not read.
        """
        return _centered_busemann_tangent(self._cast(v), self._cast(omega), self._cast_c(c))

    def lorentz_boost(self, mu: Float[Array, "dim_plus_1"], c: ScalarCurvature) -> Float[Array, "dim_plus_1 dim_plus_1"]:
        """Lorentz boost matrix ``B`` with ``B @ mu = origin`` (sends ``mu`` to the origin).

        Symmetric, proper, orthochronous Lorentz transformation. Boost a batch of
        row-vector points with ``x_NA @ B.T`` followed by :meth:`proj_batch`; the inverse
        boost is the boost of ``[mu₀, -mu_s]``. Used to Fréchet-mean-center data for
        HoroPCA (Chami et al. 2021). See :func:`_lorentz_boost`.
        """
        return _lorentz_boost(self._cast(mu), self._cast_c(c))
