"""Guarded transcendentals, overflow-free norms and smooth clamps for hyperbolic operations.

Dimension key: B leading (batch) axes, any number including none; D spatial dimension.
"""

import functools
import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Literal

import jax
import jax.nn as nn
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float

from .precision import MATMUL_PRECISION


def _jit[**P, R](fun: Callable[P, R], **jit_kwargs) -> Callable[P, R]:
    """``jax.jit`` that keeps the wrapped function's declared return type.

    ``jax.jit`` is annotated to return ``jax.stages.Wrapped``, whose ``__call__`` returns ``Any``, and
    pyright then widens expressions far from the call site. This returns exactly the object
    ``jax.jit`` returns and forwards ``jit_kwargs`` unchanged.
    """
    return jax.jit(fun, **jit_kwargs)


def _remat[**P, R](fun: Callable[P, R]) -> Callable[P, R]:
    """``jax.checkpoint(..., prevent_cse=False)`` keeping the wrapped function's declared type.

    Scalar/elementwise helpers with Horner series, branch masks, or ``expm1``/``log1p`` rewrites
    otherwise save 15-25 internal intermediates per call on reverse-mode tapes (inside ``lax.scan``,
    each saved intermediate becomes a separate ``dynamic_update_slice`` kernel). Recomputing the
    cheap scalar body from its input cuts saved residuals to the inputs while ``prevent_cse=False``
    lets XLA fuse/CSE freely outside scans.
    """
    return jax.checkpoint(fun, prevent_cse=False)  # type: ignore[return-value]


# Gradient-safety floor for norms and denominators, used library-wide: `sqrt(sum(x**2) + MIN_NORM**2)`
# has a finite VJP at x = 0, and `floor_at(denom, MIN_NORM)` keeps a division finite. `MIN_NORM**2 = 1e-30`
# is still a normal float32 number (smallest normal 1.2e-38), so squaring it does not flush to zero.
MIN_NORM = 1e-15


def floor_at(x: Float[Array, "..."], min_value: ArrayLike) -> Float[Array, "..."]:
    """``max(x, min_value)`` written as a ``where``, for floors on differentiated paths.

    Same value as ``jnp.maximum(x, min_value)`` for every input; a NaN passes through. At a tie the
    whole cotangent goes to ``x``. Comparing ``x`` with ``min_value`` directly, rather than testing
    ``x == max(x, min_value)``, avoids a silently zeroed gradient under XLA GPU recomputation on
    JAX ``<= 0.11.1``.

    Parameters
    ----------
    x : Array
        Input of any shape.
    min_value : ArrayLike
        Lower bound, a constant or an array broadcastable against ``x``.

    Returns
    -------
    Array
        ``x`` where it exceeds ``min_value``, ``min_value`` elsewhere.
    """
    return jnp.where(x < min_value, min_value, x)


def cap_at(x: Float[Array, "..."], max_value: ArrayLike) -> Float[Array, "..."]:
    """``min(x, max_value)`` written as a ``where``; the mirror of ``floor_at``.

    A NaN passes through. On JAX ``<= 0.11.1``, ``jnp.minimum``'s gradient carries the same hazard
    as ``jnp.maximum``'s (see ``floor_at``); this spelling avoids it.

    Parameters
    ----------
    x : Array
        Input of any shape.
    max_value : ArrayLike
        Upper bound, a constant or an array broadcastable against ``x``.

    Returns
    -------
    Array
        ``x`` where it is below ``max_value``, ``max_value`` elsewhere.
    """
    return jnp.where(x > max_value, max_value, x)


def clamp_to(x: Float[Array, "..."], min_value: ArrayLike, max_value: ArrayLike) -> Float[Array, "..."]:
    """``jnp.clip(x, min_value, max_value)`` written as two ``where`` calls; see ``floor_at``.

    Composed in ``clip``'s order, ``min(max(x, lo), hi)``, so it agrees with ``jnp.clip`` bit for
    bit, also for ``lo > hi`` (both return ``hi``). ``jnp.clip`` is ``minimum(maximum(...))``
    underneath, so it carries the gradient hazard on JAX ``<= 0.11.1`` that ``floor_at`` describes.

    Parameters
    ----------
    x : Array
        Input of any shape.
    min_value : ArrayLike
        Lower bound.
    max_value : ArrayLike
        Upper bound.

    Returns
    -------
    Array
        ``x`` clamped into ``[min_value, max_value]``.
    """
    return cap_at(floor_at(x, min_value), max_value)


def _softplus_tail(u: Float[Array, "..."], smoothing_factor: float) -> Float[Array, "..."]:
    """``log(1 + exp(-beta·|u|))/beta``, the bounded remainder of the scaled softplus.

    With ``sp(u) = log(1 + exp(beta·u))/beta`` and ``beta = smoothing_factor``, the split
    ``sp(u) = max(u, 0) + _softplus_tail(u)`` is exact, and ``0 < tail <= log(2)/beta`` for every
    ``u``. The smooth clamps add these bounded remainders to an exact hard clip instead of
    evaluating ``sp``: the literal ``min + sp(x - min) - sp(x - max)`` subtracts two large, nearly
    equal numbers once ``x >> max``, and its rounding error can exceed the width of a narrow window,
    so the result can fall outside ``[min, max]``. Do not restore the literal form.

    ``-|u|`` is spelled ``minimum(u, -u)``: JAX splits ``minimum``'s derivative evenly at ``u = 0``,
    so the clamp's derivative at its bound is the analytic ``sigmoid(0) = 1/2``. With ``-abs(u)``
    it would be wrong by 1/2.

    The split is exact in value and first derivative only. At exactly ``x == min_value`` (or
    ``max_value``) an autodiff second derivative misses the near bound's ``beta/4``; one ulp away
    it is exact.
    """
    return nn.softplus(smoothing_factor * jnp.minimum(u, -u)) / smoothing_factor


@functools.partial(_jit, static_argnames=["smoothing_factor"])
def smooth_clamp_min(x: Float[Array, "..."], min_value: float, smoothing_factor: float = 50.0) -> Float[Array, "..."]:
    """Smooth lower clamp ``min_value + sp(x - min_value)``, with ``sp(u) = log(1 + exp(beta·u))/beta``.

    ``beta`` is ``smoothing_factor``. The output is strictly above ``min_value`` and infinitely
    differentiable, with derivative ``sigmoid(beta·(x - min_value))`` in ``(0, 1)``, exactly 1/2 at
    the bound. Above the bound it exceeds ``x`` by about ``exp(-beta·d)/beta`` at distance ``d``; at
    ``beta = 50`` that is below float32 rounding for ``d >~ 0.3``.

    Parameters
    ----------
    x : Array
        Input of any shape.
    min_value : float
        Lower bound.
    smoothing_factor : float, optional
        ``beta``; larger values give a sharper transition (default: 50.0).

    Returns
    -------
    Array
        ``x`` smoothly clamped above ``min_value``.
    """
    # max(x, min) + tail(x - min) == min + sp(x - min), without evaluating sp directly.
    return jnp.maximum(x, min_value) + _softplus_tail(x - min_value, smoothing_factor)


@functools.partial(_jit, static_argnames=["smoothing_factor"])
def smooth_clamp_max(x: Float[Array, "..."], max_value: float, smoothing_factor: float = 50.0) -> Float[Array, "..."]:
    """Smooth upper clamp ``max_value - sp(max_value - x)``; the mirror of ``smooth_clamp_min``.

    The output is strictly below ``max_value`` and infinitely differentiable, with derivative
    ``sigmoid(beta·(max_value - x))`` in ``(0, 1)``.

    Parameters
    ----------
    x : Array
        Input of any shape.
    max_value : float
        Upper bound.
    smoothing_factor : float, optional
        ``beta``; larger values give a sharper transition (default: 50.0).

    Returns
    -------
    Array
        ``x`` smoothly clamped below ``max_value``.
    """
    # min(x, max) - tail(x - max) == max - sp(max - x); tail is even, so the same helper serves.
    return jnp.minimum(x, max_value) - _softplus_tail(x - max_value, smoothing_factor)


@functools.partial(_jit, static_argnames=["smoothing_factor"])
def smooth_clamp(
    x: Float[Array, "..."], min_value: float, max_value: float, smoothing_factor: float = 50.0
) -> Float[Array, "..."]:
    """Smooth two-sided clamp ``min_value + sp(x - min_value) - sp(x - max_value)``.

    ``sp(u) = log(1 + exp(beta·u))/beta`` with ``beta = smoothing_factor``. A difference of
    softplus terms rather than a composition of ``smooth_clamp_min`` and ``smooth_clamp_max``: the
    output stays strictly inside the window for every width and every ``beta``, while the
    composition overshoots windows narrower than ``log(2)/beta``. The clamp is infinitely
    differentiable and monotone, with derivative ``sigmoid(beta·(x - min_value)) -
    sigmoid(beta·(x - max_value))`` in ``(0, 1)``. Inside the window it differs from ``x`` by about
    ``(exp(-beta·d_min) - exp(-beta·d_max))/beta``, with ``d_min`` and ``d_max`` the distances to the
    bounds; at ``beta = 50`` that is below float32 rounding once ``x`` is about 0.3 from both. Far
    outside the window the output equals the bound exactly.

    Parameters
    ----------
    x : Array
        Input of any shape.
    min_value : float
        Lower bound.
    max_value : float
        Upper bound.
    smoothing_factor : float, optional
        ``beta``; larger values give a sharper transition (default: 50.0).

    Returns
    -------
    Array
        ``x`` smoothly clamped into ``(min_value, max_value)``.
    """
    # clip(x) + tail(x - min) - tail(x - max) == min + sp(x - min) - sp(x - max); the clip supplies the
    # hinge part exactly and in range.
    return (
        jnp.clip(x, min_value, max_value)
        + _softplus_tail(x - min_value, smoothing_factor)
        - _softplus_tail(x - max_value, smoothing_factor)
    )


@functools.cache
def _two_sum_frame_scales(dtype_name: str, n: int) -> tuple[tuple[int, int], int] | None:
    """Exponents ``(c_hi, c_lo)`` and threshold ``t_hi`` on ``log2 m`` for the two-sum hyperboloid frame path.

    Because the hyperboloid frame floors its divisor at ``_frame_divisor_floor`` (``2^-42`` float32, ``2^-340``
    float64), setting ``c_lo`` to that floor exponent covers ``(-inf, c_lo + b]`` with zero underflow mismatch
    against the literal ``Σ(v/d)²`` (bit-identical below the floor), and a single high scale ``c_hi`` covers
    ``[c_hi - a, maxexp)`` whenever the two windows overlap (float32 up to 32 entries, float64 up to 65,536+).
    Using two sums instead of three keeps a hyperboloid pair's Pass-1 reductions at ``3 + 3 + 1 = 7`` (within
    XLA:GPU's 8-output reduction fusion limit). Returns ``None`` where three sums are needed instead.
    """
    fi = np.finfo(np.dtype(dtype_name))
    log2_n = max(1, math.ceil(math.log2(max(n, 1))))
    c_lo = -((-fi.minexp) // 3)
    c_hi = (fi.maxexp + log2_n + 1) // 2
    max_t_lo = c_lo + (fi.maxexp - log2_n - 1) // 2
    min_t_hi = c_hi + math.ceil((fi.minexp + fi.nmant + 1 + log2_n) / 2)
    if min_t_hi > max_t_lo or c_hi >= fi.maxexp or c_lo <= fi.minexp:
        return None
    return (c_hi, c_lo), (min_t_hi + max_t_lo) // 2


@functools.cache
def _one_pass_scales(dtype_name: str, n: int) -> tuple[tuple[int, int, int], tuple[int, int]] | None:
    """Exponents ``(c_hi, 0, c_lo)`` of ``_sq_over_pow2``'s three sums, and thresholds ``(t_hi, t_lo)`` on ``log2 m``.

    The sum at scale ``2**-c`` is used for rows whose largest magnitude ``m`` has ``log2 m`` in ``[c - a, c + b]``:
    there the largest square is at least ``2**-2a``, so any squares below the smallest normal number stay below the
    sum's rounding even under flush-to-zero, and ``n`` squares stay below ``2**(maxexp - 2)``. Setting
    ``c_lo = min_exp + (-minexp - 2) // 2`` keeps even the smallest subnormal's scaled square normal (``>= 2**(minexp+2)``)
    while leaving wide overlap with the unscaled window for row lengths up to 10^6 in float32 and float64. Returns
    ``None`` for dtypes narrower than float32 or unsupported lengths.
    """
    fi = np.finfo(np.dtype(dtype_name))
    log2_n = max(1, math.ceil(math.log2(max(n, 1))))
    min_exp = fi.minexp - fi.nmant  # log2 of the smallest subnormal
    a = (-fi.minexp - (fi.nmant + 1) - 2 - log2_n) // 2
    b = (fi.maxexp - 2 - log2_n) // 2
    c_hi = fi.maxexp - b
    c_lo = min_exp + (-fi.minexp - 2) // 2
    if a < 8 or b < 8 or c_hi - a > b - 4 or c_lo + b < -a + 4:
        return None
    return (c_hi, 0, c_lo), ((c_hi - a + b) // 2, (c_lo + b - a) // 2)


def _frame_divisor_floor(dtype) -> float:
    """Smallest rescaling divisor of the hyperboloid frame: ``2**-((-minexp) // 3)`` (2^-42 float32, 2^-340 float64).

    With it ``lo**2`` stays far above the smallest normal number, so ``(sq*lo)*lo`` with ``sq = sum((v/lo)**2)``
    is the polynomial ``sum(v**2)`` in value and in its first and second derivatives under both modes. Do not
    lower it to the smallest normal number (the divisor of ``safe_norm``): float32 Hessians at tiny norms go
    wrong. A vector whose largest entry is below 2.5e-32 (float32; 6.6e-257 float64) loses its smallest squares
    under the literal and two-sum paths (the three-sum fallback keeps them).
    """
    return 2.0 ** (-((-jnp.finfo(dtype).minexp) // 3))


def _combine_two_pow2_sums(sums: tuple[Array, Array], plan: tuple[tuple[int, int], int], m: Array, divisor: Array) -> Array:
    """``Σ(v/divisor)²`` from two fixed-scale sums ``Σ(v·2**-c)²`` for the floored hyperboloid frame.

    Non-finite ``m`` takes the ``c_lo`` sum (whose rescale factor ``2**c_lo/1`` is finite and positive), so ``inf``
    and NaN pass through as in ``Σ(v/1)²``. Unselected rescales are set to 1 so an overflowed unselected sum stays
    out of the result.
    """
    (c_hi, c_lo), t_hi = plan
    sum_hi, sum_lo = sums
    dtype = sum_lo.dtype
    pow2 = lambda e: jnp.asarray(2.0**e, dtype=dtype)  # noqa: E731
    use_hi = (m >= pow2(t_hi)) & (m <= jnp.finfo(dtype).max)
    one = jnp.ones_like(divisor)
    r_hi = jnp.where(use_hi, pow2(c_hi) / divisor, one)
    r_lo = jnp.where(use_hi, one, pow2(c_lo) / divisor)
    return jnp.where(use_hi, (sum_hi * r_hi) * r_hi, (sum_lo * r_lo) * r_lo)


def _combine_pow2_sums(
    sums: tuple[Array, Array, Array], plan: tuple[tuple[int, int, int], tuple[int, int]], m: Array, divisor: Array
) -> Array:
    """``Σ(v/divisor)²`` from three fixed-scale sums ``Σ(v·2**-c)²``, for ``m = max|v|``.

    Picks the sum whose scale keeps the row's largest square in range and rescales it by the exact power of two
    ``(2**c/divisor)²``. A non-finite ``m`` takes the unscaled sum, so ``inf`` and NaN pass through as in ``Σ(v/1)²``.
    The unselected rescales are set to 1, so an unselected sum that overflowed stays out of the result.
    """
    (c_hi, c_mid, c_lo), (t_hi, t_lo) = plan
    sum_hi, sum_mid, sum_lo = sums
    dtype = sum_mid.dtype
    pow2 = lambda e: jnp.asarray(2.0**e, dtype=dtype)  # noqa: E731
    use_hi = (m >= pow2(t_hi)) & (m <= jnp.finfo(dtype).max)
    use_lo = m < pow2(t_lo)  # False on NaN
    one = jnp.ones_like(divisor)
    r_hi = jnp.where(use_hi, pow2(c_hi) / divisor, one)
    r_mid = jnp.where(use_hi | use_lo, one, pow2(c_mid) / divisor)
    r_lo = jnp.where(use_lo, pow2(c_lo) / divisor, one)
    return jnp.where(use_hi, (sum_hi * r_hi) * r_hi, jnp.where(use_lo, (sum_lo * r_lo) * r_lo, (sum_mid * r_mid) * r_mid))


_TwoSumPlan = tuple[tuple[int, int], int]
_ThreeSumPlan = tuple[tuple[int, int, int], tuple[int, int]]


def _one_pass_plan(frame_floor: bool, v: Array) -> tuple[Literal[2], _TwoSumPlan] | tuple[Literal[3], _ThreeSumPlan] | None:
    """Return ``(2, two_sum_plan)`` or ``(3, three_sum_plan)`` for ``v``, or ``None`` if two-pass is required."""
    if v.dtype not in (jnp.float32, jnp.float64):
        return None
    dtype_name = jnp.dtype(v.dtype).name
    n = int(v.shape[-1])
    if frame_floor:
        plan2 = _two_sum_frame_scales(dtype_name, n)
        if plan2 is not None:
            return 2, plan2
    plan3 = _one_pass_scales(dtype_name, n)
    if plan3 is not None:
        return 3, plan3
    return None


def _sq_over_divisor(v: Array, m: Array, d: Array) -> Array:
    """The literal ``Σ(v/d)²``; ``m`` is unused (same signature as the one-pass helper)."""
    del m
    return jnp.sum((v / d[..., None]) ** 2, axis=-1)


def _sq_over_pow2_one_pass(frame_floor: bool, v: Array, m: Array, d: Array) -> Array:
    """``Σ(v/d)²`` from fixed-scale sibling sums that do not wait for ``m = max|v|``."""
    spec = _one_pass_plan(frame_floor, v)
    assert spec is not None
    if spec[0] == 2:
        plan2 = spec[1]
        sums2 = (
            jnp.sum((v * jnp.asarray(2.0 ** -plan2[0][0], dtype=v.dtype)) ** 2, axis=-1),
            jnp.sum((v * jnp.asarray(2.0 ** -plan2[0][1], dtype=v.dtype)) ** 2, axis=-1),
        )
        return _combine_two_pow2_sums(sums2, plan2, m, d)
    plan3 = spec[1]
    sums3 = (
        jnp.sum((v * jnp.asarray(2.0 ** -plan3[0][0], dtype=v.dtype)) ** 2, axis=-1),
        jnp.sum((v * jnp.asarray(2.0 ** -plan3[0][1], dtype=v.dtype)) ** 2, axis=-1),
        jnp.sum((v * jnp.asarray(2.0 ** -plan3[0][2], dtype=v.dtype)) ** 2, axis=-1),
    )
    return _combine_pow2_sums(sums3, plan3, m, d)


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _sq_over_pow2(frame_floor: bool, v: Array, m: Array, d: Array) -> Array:
    """``Σ(v/d)²`` for ``m = max|v|`` and a constant power of two ``d``; one read of ``v`` off the CPU.

    A CPU is bound by arithmetic, not by reads, so the extra fixed-scale sums cost more there than the read they
    save: CPU keeps the literal two-pass form, while GPUs and other accelerators take the one-read form.

    Autodiff: the tangent is JAX's own derivative of the literal form with ``m`` and ``d`` held constant, so every
    derivative order is that of ``Σ(v/d)²``. Differentiating the fixed-scale sums instead would overflow float32:
    the scale-up sum's tangent ``2·(v·s)·(dv·s)`` passes ``finfo.max`` before the rescale brings it back.
    """
    return jax.lax.platform_dependent(
        v,
        m,
        d,
        cpu=_sq_over_divisor,
        default=functools.partial(_sq_over_pow2_one_pass, frame_floor),
    )


@_sq_over_pow2.defjvp
def _sq_over_pow2_jvp(frame_floor: bool, primals: tuple[Array, Array, Array], tangents: tuple[Array, Array, Array]):
    v, m, d = primals
    dv, _, _ = tangents  # m and d come from stop_gradient: their tangents are zero
    m_c, d_c = jax.lax.stop_gradient(m), jax.lax.stop_gradient(d)
    _, dsq = jax.jvp(lambda u: _sq_over_divisor(u, m_c, d_c), (v,), (dv,))
    return _sq_over_pow2(frame_floor, v, m, d), dsq


def _max_and_sq_over_pow2(frame_floor: bool, v: Array) -> tuple[Array, Array, Array]:
    """``m = max|v|``, ``d = 2**floor(log2 m)`` (floored at ``_frame_divisor_floor`` if ``frame_floor``) and ``Σ(v/d)²``.

    Over the last axis. ``d`` comes from ``m``, so the literal ``Σ(v/d)²`` waits for the ``max`` reduction, and under
    XLA's GPU fusion that dependent reduction is a second pass over ``v`` in memory. Here fixed-scale sibling sums
    (two sums when ``frame_floor`` and the windows overlap, else three) are reduced beside the ``max``, which XLA
    fuses into one read of ``v``, and the matching sum is rescaled by an exact power of two. Do not merge the sums
    into a variadic ``lax.reduce``: XLA:CPU sums it sequentially and its GPU kernel is slower than sibling sums.
    CPU and narrow dtypes (float16, bfloat16) keep the literal two-pass form. Under eager execution ``platform_dependent``
    follows the default backend, not the array's device; under ``jit`` it follows the target device.

    ``m`` and ``d`` carry no derivative (``stop_gradient`` sits outside the custom JVP so zero tangents never meet
    ``inf`` or NaN in higher derivatives).
    """
    m = jax.lax.stop_gradient(jnp.max(jnp.abs(v), axis=-1))
    d = _pow2_divisor(m)
    if frame_floor:
        d = jnp.maximum(d, jnp.asarray(_frame_divisor_floor(v.dtype), dtype=v.dtype))
    if _one_pass_plan(frame_floor, v) is None:
        return m, d, _sq_over_divisor(v, m, d)
    return m, d, _sq_over_pow2(frame_floor, v, m, d)


def _pow2_divisor(m: Float[Array, "..."]) -> Float[Array, "..."]:
    """``2**floor(log2 m)``, the exact power-of-two divisor of the safe-norm family.

    Dividing and multiplying by a power of two only shifts the exponent, so the rescale adds no
    rounding of its own and the scaled sum of squares cannot overflow. The safe norms therefore
    match ``sqrt(sum(v**2))`` wherever that neither overflows nor underflows, up to the 1 to 2 ulp
    by which XLA's reduction order can differ between two programs. Dividing by ``m`` itself would
    add 1 to 2 ulp, which callers see when they recompute the same sum of squares (the hyperboloid
    constraint ``-x₀² + ‖x_s‖² = -1/c``).

    The divisor masks the mantissa bits off ``m``, which is exact on every backend. Do not use
    ``jnp.ldexp``: it lowers to an XLA ``power``, which CUDA evaluates only to about 1 ulp in
    float64. The exponent is ``floor(log2 m)``, not one higher, which would be ``inf`` in the top
    binade. The divisor is floored at ``finfo.tiny``, since masking a subnormal leaves 0. Where
    ``m`` is zero or non-finite the divisor is 1, so an ``inf`` input passes through as ``inf``.
    The zero case is not covered by the ``tiny`` floor: ``tiny²`` underflows to 0, and a divisor of
    ``tiny`` at ``v = 0`` zeroes the second derivative of ``_safe_sq_norm_and_norm``'s ``Σv²`` there.

    Args:
        m: Largest magnitude of the operands, any shape, already ``stop_gradient``-ed.

    Returns:
        An exact power of two in ``[finfo.tiny, 2**(finfo.maxexp - 1)]``, of the shape of ``m``.
    """
    m_safe = jnp.where((m > 0.0) & jnp.isfinite(m), m, jnp.ones_like(m))
    uint_dtype = jnp.dtype(f"uint{8 * m.dtype.itemsize}")
    mantissa_mask = jnp.asarray((1 << jnp.finfo(m.dtype).nmant) - 1, dtype=uint_dtype)
    bits = jax.lax.bitcast_convert_type(m_safe, uint_dtype)
    truncated = jax.lax.bitcast_convert_type(bits & ~mantissa_mask, m.dtype)
    return jnp.maximum(truncated, jnp.asarray(jnp.finfo(m.dtype).tiny, dtype=m.dtype))


@_jit
def safe_norm(v: Float[Array, "... n"]) -> Float[Array, "..."]:
    """Euclidean norm over the last axis, without overflow, underflow or a NaN gradient at zero.

    The vector is divided by the power of two just below ``max|v|`` before squaring, so the result
    matches ``sqrt(sum(v**2))`` wherever that neither overflows nor underflows. The common
    ``sqrt(sum(v**2) + MIN_NORM**2)`` fails both ways: ``sum(v**2)`` overflows float32 once
    ``|v| > 1.8e19``, which the spatial part of a hyperboloid point reaches at geodesic radius about
    45 (``c = 1``), and the ``1e-30`` floor turns a float32 norm of ``1e-34`` into ``1e-15``.

    The VJP is exactly ``v/‖v‖``. At ``v = 0`` the value and the VJP are exactly 0: a double
    ``where`` keeps ``sqrt``'s infinite derivative at 0 out of the VJP. An ``inf`` entry returns
    ``inf``, not NaN.

    Parameters
    ----------
    v : Array
        Input, reduced over the last axis.

    Returns
    -------
    Array
        ``‖v‖₂`` over the last axis, of shape ``v.shape[:-1]``.
    """
    return _safe_sq_norm_and_norm(v)[1]


def _safe_sq_norm_and_norm(v: Float[Array, "... n"]) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """``(‖v‖², ‖v‖)`` over the last axis from one rescaled reduction; the norm is ``safe_norm``'s.

    The squared norm is ``divisor²·Σ(v/divisor)²`` with a constant power-of-two divisor, so every
    derivative is that of the polynomial ``Σv²``, finite and exact at ``v = 0``. The origin maps use
    it as their series argument next to the overflow-free norm, reading ``v`` once for both.

    Where ``‖v‖²`` overflows (float32 past ``‖v‖ ≈ 1.8e19``) it is returned as ``finfo.max``, not
    ``inf``. Callers only need it to stay large there, but it is differentiated with a zero
    cotangent, and an ``inf`` would meet that zero as ``0·inf = NaN`` in the gradients although
    ``‖v‖`` is finite.

    Args:
        v: Input, reduced over the last axis.

    Returns:
        ``(‖v‖², ‖v‖)``, each of shape ``v.shape[:-1]``; ``‖v‖²`` is ``finfo.max`` where it would overflow, ``‖v‖``
            keeps ``safe_norm``'s range.
    """
    # max|v|, its power-of-two divisor (constants for autodiff) and Σ(v/divisor)² in one read of v on GPU.
    scale, divisor, sq = _max_and_sq_over_pow2(False, v)
    is_zero = scale == 0.0
    # Double-where, first half: sqrt'(0) = inf would become 0*inf = NaN in the VJP below.
    sq_safe = jnp.where(is_zero, jnp.ones_like(sq), sq)
    # Double-where, second half: exact 0 forward, exactly-zero VJP at v = 0.
    norm = jnp.where(is_zero, jnp.zeros_like(sq), divisor * jnp.sqrt(sq_safe))
    # Double-where again: the product's VJP multiplies by divisor², so an overflowed divisor² is
    # replaced by 1 inside it, and the overflowed result by finfo.max outside it.
    divisor_sq = divisor * divisor
    overflow = jnp.isinf(divisor_sq * sq)
    sq_norm = jnp.where(overflow, jnp.ones_like(sq), divisor_sq) * sq
    return jnp.where(overflow, jnp.full_like(sq, jnp.finfo(sq.dtype).max), sq_norm), norm


@_jit
@_remat
def safe_hypot(p: Float[Array, "..."], q: Float[Array, "..."]) -> Float[Array, "..."]:
    """``sqrt(p² + q²)`` without intermediate overflow or underflow.

    The two-argument ``safe_norm``, with the same power-of-two rescale (``safe_hypot(1e30, 1.0)`` is
    finite in float32) and the same exact 0 value and gradient at ``p = q = 0``. A non-finite input
    returns ``inf``, not NaN.

    Parameters
    ----------
    p : Array
        First leg, broadcast against ``q``.
    q : Array
        Second leg.

    Returns
    -------
    Array
        ``sqrt(p² + q²)``.
    """
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.abs(p), jnp.abs(q)))
    is_zero = scale == 0.0
    divisor = _pow2_divisor(scale)
    sq = (p / divisor) ** 2 + (q / divisor) ** 2
    sq_safe = jnp.where(is_zero, jnp.ones_like(sq), sq)
    return jnp.where(is_zero, jnp.zeros_like(sq), divisor * jnp.sqrt(sq_safe))


@_jit
def safe_hypot_norm(v: Float[Array, "... n"], q: Float[Array, "..."]) -> Float[Array, "..."]:
    """``sqrt(‖v‖² + q²)`` over the last axis, in one reduction.

    Not ``safe_hypot(safe_norm(v), q)``, which rounds ``‖v‖`` and squares it again. This appends
    ``q²`` to the rescaled sum of squares and matches ``sqrt(sum(v**2) + q**2)`` wherever that
    neither overflows nor underflows. Callers rely on it: a hyperboloid time coordinate
    ``x₀ = sqrt(‖x_s‖² + 1/c)`` built from the same sum of squares as the constraint check
    ``-x₀² + ‖x_s‖² = -1/c`` leaves a residual of one rounding of ``x₀``. Built from a re-squared
    norm it does not cancel, and at ``x₀ ≈ 34`` in float32 one ulp of ``x₀²`` is 1.2e-4, above a
    membership tolerance of 1e-4.

    As in ``safe_norm``, nothing overflows (a float32 spatial part of norm 1e20 gives a finite
    ``x₀``), the value and VJP are exactly 0 where ``v`` and ``q`` are both zero, and an ``inf``
    input returns ``inf``.

    Parameters
    ----------
    v : Array
        Vector leg, reduced over the last axis.
    q : Array
        Scalar leg, broadcast against ``v.shape[:-1]``.

    Returns
    -------
    Array
        ``sqrt(‖v‖₂² + q²)``, of shape ``broadcast(v.shape[:-1], q.shape)``.
    """
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.max(jnp.abs(v), axis=-1), jnp.abs(q)))
    is_zero = scale == 0.0
    divisor = _pow2_divisor(scale)
    # `sum(...) + (q/divisor)**2`, not one reduction over the concatenation: this association matches
    # `sum(v**2) + q**2` bit for bit.
    sq = jnp.sum((v / divisor[..., None]) ** 2, axis=-1) + (q / divisor) ** 2
    sq_safe = jnp.where(is_zero, jnp.ones_like(sq), sq)
    return jnp.where(is_zero, jnp.zeros_like(sq), divisor * jnp.sqrt(sq_safe))


@_jit
@_remat
def safe_sqrt(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """``sqrt(x)`` with an exactly zero derivative at ``x = 0`` instead of ``inf``.

    For quantities that arrive already squared, such as a Minkowski or Riemannian quadratic form
    ``g_x(v, v)``, which cannot go through ``safe_norm``. At ``x = 0`` the derivative
    ``1/(2·sqrt(x))`` is infinite and meets the zero cotangent of the usual ``v = 0`` case as
    ``0·inf = NaN``; a double ``where`` prevents that. Adding ``MIN_NORM**2`` under the root
    instead would turn a form of ``1e-40`` into ``1e-15``.

    A negative ``x`` gives NaN, as in ``jnp.sqrt``: wrap a form that rounding can make slightly
    negative in ``floor_at(x, 0.0)`` first. ``inf`` passes through.

    Parameters
    ----------
    x : Array
        Non-negative input of any shape.

    Returns
    -------
    Array
        ``sqrt(x)``, with derivative 0 wherever ``x`` is zero; a subnormal ``x`` counts as zero on
        every backend.
    """
    # Zero test below the smallest normal, not `x == 0`: XLA:CPU flushes a float32 subnormal to zero but a GPU
    # keeps it, and sqrt' of a subnormal made second derivatives inf/NaN there. `abs`, so a negative x stays NaN.
    is_zero = jnp.abs(x) < jnp.finfo(x.dtype).tiny
    # Double-where, first half: sqrt'(0) = inf would become 0*inf = NaN in the VJP below.
    x_safe = jnp.where(is_zero, jnp.ones_like(x), x)
    # Double-where, second half: exact 0 forward, exactly-zero VJP at x = 0.
    return jnp.where(is_zero, jnp.zeros_like(x), jnp.sqrt(x_safe))


@_jit
def safe_normalize(v: Float[Array, "... n"]) -> Float[Array, "... n"]:
    """``v/‖v‖`` over the last axis, and the exact zero vector at ``v = 0``.

    Built like ``safe_norm``, so the result is a unit vector for every nonzero ``v``, however large
    or small, and the gradient at ``v = 0`` is finite (zero). The denominator has no ``MIN_NORM``
    floor on purpose: callers normalize the angular direction of a geodesic frame, whose length
    ``sin(ψ)`` can be ``1e-19``, and a ``1e-15`` floor would shrink that direction ``1e4``-fold.

    Parameters
    ----------
    v : Array
        Input, normalized over the last axis.

    Returns
    -------
    Array
        ``v/‖v‖₂``, or the zero vector where ``v`` is zero.
    """
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(v), axis=-1, keepdims=True))
    is_zero = scale == 0.0
    divisor = _pow2_divisor(scale)
    scaled = v / divisor
    sq = jnp.sum(scaled**2, axis=-1, keepdims=True)
    sq_safe = jnp.where(is_zero, jnp.ones_like(sq), sq)
    return jnp.where(is_zero, jnp.zeros_like(v), scaled / jnp.sqrt(sq_safe))


@_jit
def radial_perp_decomposition(
    v_s_BD: Float[Array, "... n"], x_s_BD: Float[Array, "... n"]
) -> tuple[Float[Array, "..."], Float[Array, "... n"]]:
    """Split ``v_s`` into its component along ``x_s`` and the remainder orthogonal to it.

    With ``x̂ = x_s/‖x_s‖``, ``radial = ⟨v_s, x̂⟩`` and ``perp = v_s - radial·x̂``. On the upper sheet a
    tangent vector's time coordinate depends only on its radial part (``v₀·x₀ = ⟨v_s, x_s⟩``), so in
    this split every Minkowski quadratic form is a sum of non-negative radial and perpendicular
    terms, not a difference of two ``O(cosh² a)`` numbers, which loses float32 accuracy from
    geodesic radius about 9. ``Hyperboloid``'s ``tangent_norm``, ``tangent_inner`` and ``ptransp``,
    the Lorentz midpoint and the proper-velocity metric are written in it.

    Acts on the last axis and broadcasts over leading axes. The dot is pinned to
    ``MATMUL_PRECISION``. At ``x_s = 0`` the floored divisor makes ``x̂`` the zero vector, so
    ``radial = 0`` and ``perp = v_s``, the right limit.

    Parameters
    ----------
    v_s_BD : Array
        Spatial vectors to decompose, reduced over the last axis.
    x_s_BD : Array
        Spatial part of the base point, broadcast against ``v_s_BD``.

    Returns
    -------
    tuple of Array
        ``(radial, perp)``, of shapes ``v_s_BD.shape[:-1]`` and ``v_s_BD.shape``.
    """
    x_hat_BD = x_s_BD / floor_at(safe_norm(x_s_BD), MIN_NORM)[..., None]
    radial_B = jnp.einsum("...d,...d->...", v_s_BD, x_hat_BD, precision=MATMUL_PRECISION)
    perp_BD = v_s_BD - radial_B[..., None] * x_hat_BD
    return radial_B, perp_BD


@_jit
def capped_exp(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """``exp`` with its argument capped at ``0.99·log(finfo.max)``, so the result is always finite.

    The cap is about 87.8 in float32 and 702.7 in float64. Capping the argument rather than the
    output keeps ``inf`` out of the forward pass and the VJP. Below the cap the value and gradient
    equal ``jnp.exp``'s bit for bit. Above it the gradient is exactly 0, so a parameter past the cap
    gets no signal to come back and the divergence is hidden. The library does not use
    ``capped_exp``: its scale parameters and ``LearnableCurvature``'s ``"log"`` parameterization go
    through plain ``jnp.exp``, so a runaway parameter overflows to ``inf`` and shows up as a NaN loss.

    Parameters
    ----------
    x : Array
        Input of any shape.

    Returns
    -------
    Array
        ``exp(x)`` with the argument capped.
    """
    clamp = jnp.log(jnp.finfo(x.dtype).max) * 0.99
    return jnp.exp(cap_at(x, clamp))


@jax.custom_jvp
def _cosh_stable(x):
    return 0.5 * (jnp.exp(x) + jnp.exp(-x))


@_cosh_stable.defjvp
def _cosh_stable_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    return _cosh_stable(x), (0.5 * (jnp.expm1(x) - jnp.expm1(-x))) * t


def _exp_overflow_bound(dtype) -> float:
    """The largest ``dtype`` number at or below ``log(finfo.max)``, so ``exp`` of it is finite.

    88.72283 in float32, 709.78271 in float64, 88.5 in bfloat16. Rounded down, not to nearest: the
    float32 number nearest to ``log(finfo.max)`` lies above it, and ``exp`` of it overflows. At the
    bound ``exp`` stays below ``finfo.max`` by a relative 61 eps in float32 and 106 eps in float64,
    far more than a backend's rounding of ``exp``.
    """
    log_max = math.log(float(jnp.finfo(dtype).max))
    bound = np.asarray(log_max, dtype=dtype)
    if float(bound) > log_max:
        bound = np.nextafter(bound, np.zeros_like(bound))
    return float(bound)


@_jit
@_remat
def cosh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Hyperbolic cosine with its argument clipped where ``exp(x)`` overflows.

    The clip, at ``±log(finfo.max)`` rounded down (±88.72 in float32, ±709.78 in float64), is the
    identity in value and gradient wherever ``exp(|x|)`` is finite. Past it the value saturates at
    about ``finfo.max/2`` and the gradient is 0; ``cosh`` itself overflows only ``log 2`` further
    out. A hard clip rather than ``smooth_clamp`` costs nothing. The value is
    ``(exp(x) + exp(-x))/2``, more accurate than XLA:CPU's ``jnp.cosh``, and a custom JVP takes the
    derivative from the cancellation-free ``(expm1(x) - expm1(-x))/2``.

    Parameters
    ----------
    x : Array
        Input of any shape.

    Returns
    -------
    Array
        ``cosh(x)`` with the argument clipped.
    """
    clamp = _exp_overflow_bound(x.dtype)
    x = clamp_to(x, -clamp, clamp)
    # Exp-form value, more accurate than XLA:CPU's cosh; the custom_jvp above keeps the derivative on the
    # expm1-form sinh instead of the cancelling exp-form derivative.
    return _cosh_stable(x)


@_jit
@_remat
def sinh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Hyperbolic sine with its argument clipped where ``exp(x)`` overflows.

    The clip behaves as in ``cosh``. The value is the cancellation-free
    ``(expm1(x) - expm1(-x))/2``, accurate near zero and more accurate than XLA:CPU's ``jnp.sinh``;
    its autodiff derivative is the exp-form ``cosh``.

    Parameters
    ----------
    x : Array
        Input of any shape.

    Returns
    -------
    Array
        ``sinh(x)`` with the argument clipped.
    """
    clamp = _exp_overflow_bound(x.dtype)
    x = clamp_to(x, -clamp, clamp)
    # expm1 form: cancellation-free everywhere. Its autodiff derivative is already the accurate exp-form
    # cosh, so no custom_jvp is needed (contrast cosh above).
    return 0.5 * (jnp.expm1(x) - jnp.expm1(-x))


@jax.custom_jvp
def _asinh_stable(x):
    return jnp.arcsinh(x)


@_asinh_stable.defjvp
def _asinh_stable_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    # Rescale by max(1, |x|) with hardware rsqrt instead of JAX's built-in `_asinh_jvp`, which only
    # scales past 2^(maxexp//2 - 2): below that threshold `rsqrt`'s JVP computes `rsqrt(w)/w` with
    # `w = x^2 + 1`, underflowing `asinh''` to 0 from |x| ~ 4.4e12 (float32) / ~1.6e102 (float64).
    one = jnp.ones_like(x)
    abs_x = jnp.abs(x)
    scale = jax.lax.stop_gradient(jnp.where(jnp.isfinite(abs_x), jnp.maximum(one, abs_x), one))
    xs = x / scale
    inv_s = one / scale
    return _asinh_stable(x), t * (jax.lax.rsqrt(xs * xs + inv_s * inv_s) / scale)


@_jit
def asinh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Inverse hyperbolic sine whose first and second derivatives avoid overflow and premature underflow.

    The value is ``jnp.arcsinh``'s. A custom JVP rescales ``(x, 1)`` by ``max(1, |x|)`` before
    ``rsqrt``, keeping ``asinh'`` accurate up to the dtype ceiling and keeping ``asinh''`` nonzero
    past ``|x| ~ 4.4e12`` (float32) / ``~1.6e102`` (float64), where JAX's built-in ``_asinh_jvp``
    underflows ``rsqrt(x² + 1)/(x² + 1)`` to 0.

    Parameters
    ----------
    x : Array
        Input of any shape.

    Returns
    -------
    Array
        ``asinh(x)``.
    """
    return _asinh_stable(x)


@_jit
@_remat
def acosh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Inverse hyperbolic cosine with its argument floored at ``1 + 10·eps``.

    ``eps`` is the dtype's machine epsilon. The floor sits above 1 because ``acosh'(1) = inf``: an
    argument exactly at 1, such as the distance argument at ``x == y``, would put a NaN into the
    VJP that no later ``where`` removes. The margin bounds the derivative at about
    ``1/sqrt(2·margin)`` and costs a forward error of ``sqrt(2·margin)``, about 1.5e-3 in float32
    and 6.6e-8 in float64. Delegates to ``jnp.arccosh``, whose JVP is overflow-safe in JAX >= 0.12.1.

    Parameters
    ----------
    x : Array
        Input of any shape.

    Returns
    -------
    Array
        ``acosh(x)`` of the floored argument.
    """
    eps = 10.0 * float(jnp.finfo(x.dtype).eps)
    x = floor_at(x, 1.0 + eps)
    return jnp.arccosh(x)


def _is_low_precision(dtype) -> bool:
    """True for float32 and narrower dtypes, False for float64; static at trace time.

    ``atanh``'s series and ``tanh``'s ``expm1`` seam gate on it: both rewrites pay off only where
    the working precision hides their extra error. The ``1e-10`` threshold lies between float32's
    eps (1.2e-7) and float64's (2.2e-16); float16 and bfloat16 fall on the float32 side.
    """
    return float(jnp.finfo(dtype).eps) > 1e-10


# Below |x| = 1/8 the odd Maclaurin series `x + x^3/3 + ... + x^9/9` is exact to float32 rounding (first
# dropped term 1.1e-11 relative at x = 1/8), but not to float64 rounding, hence the `_is_low_precision` gate.
_ATANH_SERIES_SEAM = 0.125


def _atanh_margin(dtype) -> float:
    """Distance from ±1 at which ``atanh`` clamps: ``10·eps``, at most half the ball's margin ``eps**0.75``.

    ``10·eps`` in float32 and float64. In bfloat16 and float16 ``10·eps`` (0.078 and 0.0098) would lie inside
    the ball models' cap at ``1 - eps**0.75`` (0.974 and 0.9945), so the clamp would bind on stored points;
    half the ball's margin (0.013 and 0.0028, which the two dtypes round to 0.0117 and 0.0029) leaves three
    bfloat16 numbers, and five float16 numbers, between the cap and the clamp.
    """
    eps = float(jnp.finfo(dtype).eps)
    return min(10.0 * eps, 0.5 * eps**0.75)


@_jit
@_remat
def atanh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Inverse hyperbolic tangent with its argument clamped to ``±(1 - margin)``.

    The margin is ``10·eps`` in float32 and float64, with ``eps`` the dtype's machine epsilon, and
    0.0117 in bfloat16 (0.0029 in float16), where ``10·eps`` would bind inside the ball models' cap at
    ``1 - eps**0.75``. It keeps the clamped value representable away from ±1, where the float grid
    is coarsest, and bounds ``atanh'`` at about ``1/(2·margin)``. The value is
    ``sign(x)·log1p(2|x|/(1 - |x|))/2``, which keeps the ``log1p`` argument non-negative and so
    avoids the inaccuracy of XLA's CPU float64 ``log1p`` on negative arguments; the sign is restored
    with a ``where``, so the derivative at 0 is 1. In float32 and narrower dtypes, ``|x| < 1/8``
    uses the odd Maclaurin polynomial through ``x**9``.

    Parameters
    ----------
    x : Array
        Input of any shape.

    Returns
    -------
    Array
        ``atanh(x)`` of the clamped argument.
    """
    margin = _atanh_margin(x.dtype)
    x = clamp_to(x, -1.0 + margin, 1.0 - margin)
    # jnp.atanh is 0.5*(log1p(x) - log1p(-x)), and XLA's float64 log1p is inaccurate on [-0.53, -0.28].
    # The single-log1p form keeps the argument non-negative for either sign of x; restoring the sign with
    # `where` (not sign(x)*...) keeps the gradient at x == 0 exact.
    abs_x = jnp.abs(x)
    # The clip above is also this branch's sanitized argument: 1 - abs_x >= margin keeps the quotient, the
    # log1p and their gradients finite, since jnp.where below would leak a NaN from the unselected branch.
    half_log1p = 0.5 * jnp.log1p(2.0 * abs_x / (1.0 - abs_x))
    out = jnp.where(x >= 0, half_log1p, -half_log1p)
    if not _is_low_precision(x.dtype):
        return out
    # Odd Maclaurin series through x**9, Horner in x**2; bounded with its derivative on |x| <= 1, so it needs
    # no sanitizing.
    x2 = x * x
    series = x * (1.0 + x2 * (1.0 / 3.0 + x2 * (1.0 / 5.0 + x2 * (1.0 / 7.0 + x2 / 9.0))))
    return jnp.where(abs_x >= _ATANH_SERIES_SEAM, out, series)


# Where `tanh(x) = expm1(2x)/(expm1(2x) + 2)` takes over. Below the seam float32 uses the odd Maclaurin
# series and float64 `jnp.tanh`. The expm1 form is less accurate than `jnp.tanh` below 1/16 in float32
# (CPU) and below 1/2 in float64 (GPU), and at least as accurate above the seams.
_TANH_EXPM1_SEAM_LOW_PRECISION = 0.125
_TANH_EXPM1_SEAM_FLOAT64 = 0.5

# Below the float32 seam the odd Maclaurin series `x - x^3/3 + 2x^5/15 - 17x^7/315` is exact to float32
# rounding (first dropped term 1.3e-9 relative at x = 1/8), but not to float64 rounding, hence the
# `_is_low_precision` gate.


@_jit
@_remat
def tanh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Hyperbolic tangent whose output stays strictly inside ``(-1, 1)``.

    The input is clipped at ``±0.5·log(2/eps)`` (about ±8.3 in float32, ±18.4 in float64, ±2.8 in
    bfloat16), where ``1 - tanh`` reaches the machine epsilon ``eps``; past it the gradient is 0.
    The clipped input keeps the output at most ``1 - eps`` in every dtype, so a downstream ``atanh``
    never meets its pole and no output clip is needed.

    Above ``|x| = 1/8`` in float32 and narrower dtypes, and above ``1/2`` in float64, the value is
    the cancellation-free ``expm1(2|x|)/(expm1(2|x|) + 2)``. Below, float32 uses the odd Maclaurin
    polynomial through ``x**7`` and float64 ``jnp.tanh``. The sign is restored with a ``where``, so
    the function is odd bit for bit and its derivative at 0 is 1.

    Parameters
    ----------
    x : Array
        Input of any shape.

    Returns
    -------
    Array
        ``tanh(x)``, strictly inside ``(-1, 1)``.
    """
    # 1 - tanh(x) ≈ 2*exp(-2x) ≥ eps gives x ≤ 0.5*log(2/eps). A Python float, not
    # `jnp.log(2.0 / finfo.eps)`: for bfloat16 that is a strong float32 scalar, which would promote the
    # whole computation and result to float32.
    clamp = 0.5 * math.log(2.0 / float(jnp.finfo(x.dtype).eps))
    # The clip is also the expm1 branch's sanitized argument: unclipped, expm1(2x) overflows past x = 44
    # (f32) / 355 (f64), and jnp.where would leak the unselected branch's inf/inf = NaN into the cotangent.
    x_safe = clamp_to(x, -clamp, clamp)
    seam = _TANH_EXPM1_SEAM_LOW_PRECISION if _is_low_precision(x.dtype) else _TANH_EXPM1_SEAM_FLOAT64
    # Evaluated on |x| with the sign restored by `where`, as in `atanh`: expm1(2x) and expm1(-2x) are not
    # exact negatives, so this makes tanh(-x) == -tanh(x) bitwise, and `sign(x)*...` would give a zero
    # gradient at x == 0 (jnp.abs' VJP at 0 is +1).
    abs_x = jnp.abs(x_safe)
    t = jnp.expm1(2.0 * abs_x)
    if _is_low_precision(x.dtype):
        # Degree-7 odd Maclaurin series, Horner in abs_x**2; finite with its derivative on the clipped
        # |x| <= 8.32, so it needs no sanitizing.
        x2 = abs_x * abs_x
        below_seam = abs_x * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 - x2 * (17.0 / 315.0))))
    else:
        below_seam = jnp.tanh(abs_x)
    magnitude = jnp.where(abs_x >= seam, t / (t + 2.0), below_seam)
    return jnp.where(x_safe >= 0, magnitude, -magnitude)


# ---------------------------------------------------------------------------------------------------
# Smooth even ratios at the origin: f(z)/z as a function of z2 = z**2
# ---------------------------------------------------------------------------------------------------
#
# The origin maps (`expmap_0`, `logmap_0`, `scalar_mul`) scale their argument by a ratio f(z)/z with
# z = √c·‖v‖ (tanh, artanh, sinh, arsinh, and tan/arctan in the spherical chart). Each ratio is even
# and analytic in z, hence analytic in z2 = c·‖v‖², a polynomial in v and c. Spelled f(z)/z with a
# floored norm, only the value and first derivative at v = 0 are right: the c-derivative runs through
# (1/MIN_NORM)**3, inf in float32, and a second-order method with a learnable c (MAML) gets NaN at
# every exact-origin input.
#
# The functions below take z2. Below the seam |z2| < 1/16 they evaluate the Maclaurin series in z2, so
# every derivative is finite and exact at 0; above it, the closed form f(z)/z. The series keeps as
# many terms as value, first and second derivative need to be accurate to eps/4 at the seam
# (`_series_terms`). The seam is not lower because the closed form's derivatives cancel near 0 (error
# about eps/z2 in the first, eps/z2**2 in the second), so the second derivative jumps across the seam
# by up to 2600 eps (30000 eps for `_sinhc`).
#
# Both branches are evaluated and one is selected with a double `where`: the series sees 0 where the
# closed form is selected and the closed form sees z = 1 where the series is, so neither forms a 0/0
# or an overflowing polynomial whose infinite derivative would meet the zero cotangent as 0·inf = NaN.
#
# The closed form takes its root from the optional argument `z`, else from sqrt(z2). Pass `z` when z2
# can overflow while z cannot, or to keep a call site's spelling. `z` is differentiated everywhere,
# with a zero cotangent below the seam, so its derivatives must stay finite as z → 0: build it from
# `safe_norm`, never from the sqrt of a value that can be 0.

_ORIGIN_SERIES_SEAM = 0.0625
_ORIGIN_SERIES_MAX_TERMS = 40


def _tan_maclaurin(n_terms: int) -> list[Fraction]:
    """Coefficients ``t_n`` of ``tan(z) = Σ t_n z^(2n+1)``, exact.

    ``tan' = 1 + tan²`` gives ``(2n + 1)·t_n = Σ_{i+j=n-1} t_i·t_j`` with ``t_0 = 1``; ``tanh`` has
    ``(-1)^n·t_n``.
    """
    t = [Fraction(1)]
    for n in range(1, n_terms):
        t.append(sum((t[i] * t[n - 1 - i] for i in range(n)), Fraction(0)) / (2 * n + 1))
    return t


def _even_ratio_coefficients() -> dict[str, tuple[float, ...]]:
    """Maclaurin coefficients in ``z2`` of each ratio ``f(z)/z = Σ a_n·z2^n`` and of ``cosh(z)``, each rounded once."""
    n = _ORIGIN_SERIES_MAX_TERMS
    t = _tan_maclaurin(n)
    exact = {
        "_tanc": t,
        "_tanhc": [(-1) ** k * t[k] for k in range(n)],
        "_artanhc": [Fraction(1, 2 * k + 1) for k in range(n)],
        "_arctanc": [Fraction((-1) ** k, 2 * k + 1) for k in range(n)],
        "_sinhc": [Fraction(1, math.factorial(2 * k + 1)) for k in range(n)],
        "_cosh_sqrt": [Fraction(1, math.factorial(2 * k)) for k in range(n)],
        "_arsinhc": [Fraction((-1) ** k * math.comb(2 * k, k), 4**k * (2 * k + 1)) for k in range(n)],
    }
    return {name: tuple(float(a) for a in coeffs) for name, coeffs in exact.items()}


_EVEN_RATIO_COEFFS = _even_ratio_coefficients()


@functools.cache
def _series_terms(name: str, eps: float) -> int:
    """Fewest terms whose dropped tail at the seam is below ``eps/4`` in value, first and second derivative.

    The bound for derivative order ``j`` is ``Σ_{k ≥ N} k!/(k-j)!·|a_k|·U^(k-j) ≤ (eps/4)·j!·|a_j|``
    with ``U`` the seam, so it is relative to the derivative's own value at 0. Static: ``eps``
    comes from the dtype at trace time.
    """
    coeffs = _EVEN_RATIO_COEFFS[name]
    seam = _ORIGIN_SERIES_SEAM
    for n_terms in range(1, len(coeffs)):
        fits = True
        for order in range(3):
            tail = sum(
                abs(coeffs[k]) * math.perm(k, order) * seam ** (k - order) for k in range(max(n_terms, order), len(coeffs))
            )
            fits = fits and tail <= 0.25 * eps * math.factorial(order) * abs(coeffs[order])
        if fits:
            return n_terms
    return len(coeffs)


def _horner(z2: Float[Array, "..."], coeffs: Sequence[float]) -> Float[Array, "..."]:
    """``Σ coeffs[n]·z2^n`` by Horner's rule; the Python-float coefficients keep ``z2``'s dtype."""
    out = jnp.full_like(z2, coeffs[-1])
    for a in reversed(coeffs[:-1]):
        out = out * z2 + a
    return out


def _origin_series_mask(z2: Float[Array, "..."]) -> Bool[Array, "..."]:
    """True where the ``*c`` ratios below evaluate their series (``|z2| < 1/16``), False elsewhere and on NaN.

    A caller that computes its own closed-form root ``z`` sanitizes the argument of its ``sqrt``
    with this mask (``sqrt(where(mask, 1, s))``), so the root's derivative stays finite where the
    series is selected.
    """
    return jnp.abs(z2) < _ORIGIN_SERIES_SEAM


def _origin_far_c(z2: Float[Array, "..."], c: ArrayLike) -> Float[Array, "..."]:
    """``c`` where the ``*c`` ratios below take their closed form, 1 where they take the series.

    For a caller whose closed-form root is ``√c·‖v‖``: the root is differentiated with a zero
    cotangent where the series is selected, and ``√c``'s infinite derivative at ``c = 0`` (where
    ``z2 = 0`` always selects the series) would meet it as ``0·inf = NaN`` in the ``c``-gradient.
    Past the seam it is ``c`` itself, so the closed form is unchanged.
    """
    return jnp.where(_origin_series_mask(z2), jnp.ones_like(z2), c)


def _even_ratio(
    name: str,
    z2: Float[Array, "..."],
    z: Float[Array, "..."] | None,
    closed_form: Callable[[Float[Array, "..."]], Float[Array, "..."]],
) -> Float[Array, "..."]:
    """Shared body of the ``*c`` ratios: series in ``z2`` below the seam, ``closed_form(z)`` above it."""
    z2 = jnp.asarray(z2)
    coeffs = _EVEN_RATIO_COEFFS[name][: _series_terms(name, float(jnp.finfo(z2.dtype).eps))]
    near = _origin_series_mask(z2)
    # The series of the sanitised argument: far from 0 its polynomial (and derivative) could overflow.
    series = _horner(jnp.where(near, z2, jnp.zeros_like(z2)), coeffs)
    if z is None:
        # The root of the sanitised argument: `sqrt`'s infinite derivative at 0 is never formed. A negative
        # z2 past the seam has no closed form here and gives NaN.
        z_far = jnp.sqrt(jnp.where(near, jnp.ones_like(z2), z2))
    else:
        z_far = jnp.where(near, jnp.ones_like(z), z)
    return jnp.where(near, series, closed_form(z_far))


def _atanh_far(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Clamped ``atanh`` without the ``|x| < 1/8`` series branch, for callers guaranteed ``|x| >= 1/4``."""
    margin = _atanh_margin(x.dtype)
    x = clamp_to(x, -1.0 + margin, 1.0 - margin)
    abs_x = jnp.abs(x)
    half_log1p = 0.5 * jnp.log1p(2.0 * abs_x / (1.0 - abs_x))
    return jnp.where(x >= 0, half_log1p, -half_log1p)


def _tanh_far(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Clamped ``tanh`` without the low-precision ``|x| < 1/8`` series branch, for callers guaranteed ``|x| >= 1/4``."""
    clamp = 0.5 * math.log(2.0 / float(jnp.finfo(x.dtype).eps))
    x_safe = clamp_to(x, -clamp, clamp)
    abs_x = jnp.abs(x_safe)
    t = jnp.expm1(2.0 * abs_x)
    if _is_low_precision(x.dtype):
        magnitude = t / (t + 2.0)
    else:
        magnitude = jnp.where(abs_x >= _TANH_EXPM1_SEAM_FLOAT64, t / (t + 2.0), jnp.tanh(abs_x))
    return jnp.where(x_safe >= 0, magnitude, -magnitude)


@_jit
@_remat
def _tanhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None, cap: ArrayLike | None = None) -> Float[Array, "..."]:
    """``tanh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    Maclaurin series in ``z2`` below ``z2 = 1/16``, the clamped ``tanh`` over ``z`` above it. The
    section comment above gives the seam, the term counts and the rules for ``z``.

    Args:
        z2: Squared argument, ``z2 ≥ 0``.
        z: ``√z2`` for the closed form: an overflow-free root, or a call site's existing spelling. Its derivatives
            must stay finite as ``z → 0``.
        cap: Upper bound on ``tanh(z)`` in the closed form, which then returns ``min(tanh(z), cap)/z``: the Poincaré
            ball's radius cap. It must not bind below the seam (``tanh(1/4) ≈ 0.245``).

    Returns:
        ``tanh(√z2)/√z2``, 1 at ``z2 = 0``.
    """
    # Closed form only runs for z_far >= sqrt(1/16) = 1/4 > 1/8, so `_tanh_far` avoids a dead nested Horner series.
    if cap is None:
        return _even_ratio("_tanhc", z2, z, lambda z_far: _tanh_far(z_far) / z_far)
    return _even_ratio("_tanhc", z2, z, lambda z_far: cap_at(_tanh_far(z_far), cap) / z_far)


@_jit
@_remat
def _tanhc_series(w: Float[Array, "..."]) -> Float[Array, "..."]:
    """The Maclaurin series of ``_tanhc`` in the signed ``w``, without the closed-form branch.

    ``tanh(√w)/√w`` for ``w ≥ 0`` and ``tan(√-w)/√-w`` for ``w < 0`` are one entire function of
    ``w`` (``_tanc(w) = _tanhc(-w)``). Same coefficients and term count as ``_tanhc``, so it is
    accurate to ``eps/4`` in value, first and second derivative only for ``|w| < 1/16``; a caller
    that selects it there with a ``where`` feeds it 0 elsewhere. A polynomial: every derivative is
    finite everywhere and exact at 0. Used by the near region of ``_gyrovector_core._expmap_polar``,
    whose argument has either sign.
    """
    coeffs = _EVEN_RATIO_COEFFS["_tanhc"][: _series_terms("_tanhc", float(jnp.finfo(w.dtype).eps))]
    return _horner(w, coeffs)


@_jit
@_remat
def _tanc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``tan(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The spherical counterpart of ``_tanhc``: the series are reflections, ``_tanc(w) = _tanhc(-w)``,
    so ``where(c > 0, _tanhc(c·r²), _tanc(-c·r²))`` is smooth across ``c = 0``. Past ``π/2`` the
    closed form wraps through the poles, as the spherical chart requires; an infinite ``z`` gives NaN.

    Args:
        z2: Squared argument, ``z2 ≥ 0``.
        z: ``√z2`` for the closed form (see ``_tanhc``).

    Returns:
        ``tan(√z2)/√z2``, 1 at ``z2 = 0``.
    """
    return _even_ratio("_tanc", z2, z, lambda z_far: jnp.tan(z_far) / z_far)


@_jit
@_remat
def _artanhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``artanh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The closed form is the clamped ``atanh``, so ``z ≥ 1`` returns the clamped value, as
    ``atanh(z)/z`` does.

    Args:
        z2: Squared argument, ``0 ≤ z2 < 1``.
        z: ``√z2`` for the closed form (see ``_tanhc``).

    Returns:
        ``artanh(√z2)/√z2``, 1 at ``z2 = 0``.
    """
    # Closed form only runs for z_far >= sqrt(1/16) = 1/4 > 1/8, so `_atanh_far` avoids a dead nested Horner series.
    return _even_ratio("_artanhc", z2, z, lambda z_far: _atanh_far(z_far) / z_far)


@_jit
@_remat
def _arctanc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``arctan(z)/z`` as a smooth function of ``z2 = z²``; the reflection ``_arctanc(w) = _artanhc(-w)``.

    Args:
        z2: Squared argument, ``z2 ≥ 0``.
        z: ``√z2`` for the closed form (see ``_tanhc``).

    Returns:
        ``arctan(√z2)/√z2``, 1 at ``z2 = 0``.
    """
    return _even_ratio("_arctanc", z2, z, lambda z_far: jnp.arctan(z_far) / z_far)


@_jit
@_remat
def _sinhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``sinh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The closed form is the clamped ``sinh``, whose numerator stays finite, so ``z2 = inf`` returns
    0 rather than ``inf``: callers multiply the ratio by the vector whose norm overflowed, and
    ``0·inf = NaN`` keeps that loud.

    Args:
        z2: Squared argument, ``z2 ≥ 0``.
        z: ``√z2`` for the closed form (see ``_tanhc``).

    Returns:
        ``sinh(√z2)/√z2``, 1 at ``z2 = 0``.
    """
    return _even_ratio("_sinhc", z2, z, lambda z_far: sinh(z_far) / z_far)


@_jit
@_remat
def _cosh_sqrt(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``cosh(z)`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    Not a ratio, but built like the ``*c`` ratios: ``cosh(√z2) = Σ z2^n/(2n)!`` is analytic in
    ``z2``, while the spelling ``cosh(√z2)`` differentiates through ``sqrt``'s infinite derivative
    at 0. The closed form is the clamped ``cosh``.

    Args:
        z2: Squared argument, ``z2 ≥ 0``.
        z: ``√z2`` for the closed form (see ``_tanhc``).

    Returns:
        ``cosh(√z2)``, 1 at ``z2 = 0``.
    """
    return _even_ratio("_cosh_sqrt", z2, z, cosh)


@_jit
@_remat
def _arsinhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``arsinh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The closed form is ``asinh``, whose derivative does not overflow. A negative ``z2`` with
    ``-1/16 < z2 < 0`` is valid too: the series gives ``arcsin(w)/w`` at ``z2 = -w²``, the same
    analytic function (``z2 ≤ -1/16`` gives NaN).

    Args:
        z2: Squared argument, ``z2 ≥ 0``, or ``-1/16 < z2 < 0``.
        z: ``√z2`` for the closed form (see ``_tanhc``).

    Returns:
        ``arsinh(√z2)/√z2``, 1 at ``z2 = 0``.
    """
    return _even_ratio("_arsinhc", z2, z, lambda z_far: asinh(z_far) / z_far)


@_jit
@_remat
def _arsinhc_series(z2: Float[Array, "..."]) -> Float[Array, "..."]:
    """The Maclaurin series of ``_arsinhc`` in ``z2``, without the closed-form branch.

    Same coefficients and term count as ``_arsinhc``, and valid only for ``|z2| < 1/16``: above the
    seam the truncated series is wrong without any signal, so a caller masks its argument first.
    Below the seam the value and the reverse-mode gradient are ``_arsinhc``'s bit for bit (checked
    through ``Hyperboloid.sqdist`` on CPU), and forward-mode derivatives agree to a few ulp. It
    spares a caller whose argument is already below the seam the mask, root and closed form that
    ``_arsinhc`` computes for every element.

    Jitted like ``_arsinhc``: the call boundary fixes the order in which reverse mode sums the
    cotangents of ``z2`` from the Horner steps. Inlined, the float32 gradients differed by up to
    thousands of ulp where the sum cancels.
    """
    coeffs = _EVEN_RATIO_COEFFS["_arsinhc"][: _series_terms("_arsinhc", float(jnp.finfo(z2.dtype).eps))]
    return _horner(z2, coeffs)


@_jit
@_remat
def _artanhc_series(z2: Float[Array, "..."]) -> Float[Array, "..."]:
    """The Maclaurin series of ``_artanhc`` in ``z2``, without the closed-form branch.

    Valid only for ``|z2| < 1/16``, like ``_arsinhc_series``, whose rules it follows. A negative
    ``z2 = -w²`` gives ``arctan(w)/w`` (``_arctanc(w²) = _artanhc(-w²)``), so one call covers both
    signs of a signed curvature.
    """
    coeffs = _EVEN_RATIO_COEFFS["_artanhc"][: _series_terms("_artanhc", float(jnp.finfo(z2.dtype).eps))]
    return _horner(z2, coeffs)


@_jit
@_remat
def _arctanc_series(z2: Float[Array, "..."]) -> Float[Array, "..."]:
    """The Maclaurin series of ``_arctanc`` in ``z2``, without the closed-form branch.

    Valid only for ``|z2| < 1/16``, like ``_arsinhc_series``, whose rules it follows. Same coefficients and term
    count as ``_arctanc``.
    """
    coeffs = _EVEN_RATIO_COEFFS["_arctanc"][: _series_terms("_arctanc", float(jnp.finfo(z2.dtype).eps))]
    return _horner(z2, coeffs)


_RatioFn = Callable[..., Float[Array, "..."]]


def _scalar_mul_ratio(
    r: ArrayLike,
    z_sq: Float[Array, "..."],
    z: Float[Array, "..."],
    *,
    ratio: _RatioFn,
    inverse_series: Callable[[Float[Array, "..."]], Float[Array, "..."]],
    closed_form: Callable[[Float[Array, "..."], Float[Array, "..."]], Float[Array, "..."]],
) -> Float[Array, "..."]:
    """The factor ``(r ⊗ x)/x = F(r·G(z))/z`` of a gyrovector scalar multiplication, smooth at ``x = 0`` and ``r = 0``.

    ``F`` is the model's forward function and ``G`` its inverse (``tanh``/``artanh`` on the Poincaré
    ball, ``sinh``/``arsinh`` for proper velocity, ``tan``/``arctan`` on the sphere), and
    ``z = √c·‖x‖``. With ``ratio(w²) = F(w)/w`` and ``g = G(z)/z``, a function of ``z²``, the factor is::

        F(r·G(z))/z = r·g·ratio(r²·z²·g²)

    a composition of smooth functions of ``r`` and ``z²``, used below the seam in ``z²``; above it
    ``closed_form(r, z)`` gives the same value to rounding. ``ratio``'s closed form takes the root
    ``|w| = |r|·g·√(z²)``, not ``√(w²)``, so a large ``|r|`` does not overflow ``w²`` into a zero
    factor.

    Args:
        r: Scalar factor, broadcast against ``z_sq``.
        z_sq: ``c·‖x‖²``.
        z: ``√c·‖x‖`` for ``closed_form``, replaced by 1 wherever ``z_sq`` is below the seam. Its own derivatives
            must stay finite as ``z → 0`` (see the section comment above ``_tanhc``).
        ratio: Forward ratio ``(w2, w) -> F(w)/w``, e.g. ``_tanhc``. It keeps its own seam test: a large ``|r|``
            takes ``w²`` past the seam although ``z²`` is below it.
        inverse_series: Maclaurin series of the inverse ratio ``z2 -> G(z)/z`` (e.g. ``_artanhc_series``), with no
            closed form: it only ever sees ``z²`` below the seam.
        closed_form: ``(r, z) -> F(r·G(z))/z``, evaluated only where ``z²`` is past the seam.

    Returns:
        ``F(r·G(z))/z``, equal to ``r`` at ``x = 0``.
    """
    r = jnp.asarray(r, dtype=z_sq.dtype)
    near = _origin_series_mask(z_sq)
    # The closed form sees z = 1 below the seam: at z = 0 its value is 0/0, and at a tiny z its
    # derivatives (~1/z²) overflow, either of which meets the `where`'s zero cotangent as 0·NaN.
    far = closed_form(r, jnp.where(near, jnp.ones_like(z), z))
    # The composite only ever sees z² below the seam (0 elsewhere), so an overflowed or NaN z² of
    # the closed-form rows cannot reach its derivatives as 0·NaN.
    z_sq_near = jnp.where(near, z_sq, jnp.zeros_like(z_sq))
    g = inverse_series(z_sq_near)
    # w² = r·(r·(z²·g²)), not (r·r)·z²·g²: r·r overflows float32 for |r| ≥ 1.8e19 and gives NaN in the
    # value or VJP. In this order a partial product overflows only where w² itself does.
    w_sq = r * (r * (z_sq_near * (g * g)))
    w_root = jnp.abs(r) * g * jnp.sqrt(jnp.where(_origin_series_mask(w_sq), jnp.ones_like(z_sq), z_sq_near))
    return jnp.where(near, r * g * ratio(w_sq, w_root), far)
