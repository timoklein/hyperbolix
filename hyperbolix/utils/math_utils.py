"""Math utils functions for hyperbolic operations with numerically stable limits.

Direct JAX port of PyTorch math_utils.py with type annotations using jaxtyping.
"""

import functools
import math
from collections.abc import Callable, Sequence
from fractions import Fraction

import jax
import jax.nn as nn
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float

from .precision import MATMUL_PRECISION


def _jit[**P, R](fun: Callable[P, R], **jit_kwargs) -> Callable[P, R]:
    """``jax.jit`` with the wrapped function's declared return type kept intact.

    ``jax.jit`` is annotated as returning ``jax.stages.Wrapped``, whose ``__call__`` returns
    ``Any``, so every ``@jax.jit``-decorated helper in this module used to hand its callers an
    untyped value. That is invisible where it happens and surfaces somewhere else: a
    ``jnp.where(cond, a, safe_norm(x))`` three modules away widens to
    ``Array | tuple[Array, ...]`` (pyright unions every overload when an argument is ``Any``)
    and the error lands on whatever declared type that union eventually reaches.

    This is a re-annotation and nothing else: it returns exactly the object ``jax.jit``
    returns, so tracing, the compilation cache, ``__name__``, ``__doc__`` and
    ``lower``/``trace`` are all untouched. ``**jit_kwargs`` is forwarded verbatim, which is
    what the ``static_argnames`` decorators below need.
    """
    return jax.jit(fun, **jit_kwargs)


# Canonical gradient-safety floor for norms and denominators, shared library-wide
# (`manifolds/`, `nn_layers/`, `distributions/`, `decomposition/` all import this name).
# Two uses, both about derivatives rather than values:
#   * `sqrt(sum(x**2) + MIN_NORM**2)` has a finite VJP at x = 0, unlike `linalg.norm`, whose
#     VJP there is 0/0 = NaN.
#   * `floor_at(denom, MIN_NORM)` keeps a division finite when the denominator collapses.
# 1e-15 is small enough to be invisible next to any float32 or float64 quantity the library
# works with (float64 eps is 2.2e-16), and `MIN_NORM**2 = 1e-30` is still normal in both
# dtypes (float32's smallest normal is 1.2e-38), so squaring it does not flush to zero.
MIN_NORM = 1e-15


def floor_at(x: Float[Array, "..."], min_value: ArrayLike) -> Float[Array, "..."]:
    """``max(x, min_value)`` written as a ``where``, for floors on differentiated paths.

    Same value as ``jnp.maximum(x, min_value)`` / ``jnp.clip(x, min_value, None)`` for **every**
    input, NaN and ±inf included: ``NaN < min_value`` is false, so a NaN ``x`` is selected and
    propagates exactly as ``maximum`` propagates it. The comparison direction is deliberately
    ``<`` for that reason — ``where(x > min_value, x, min_value)`` would silently replace a NaN
    with the floor.

    What changes is the **gradient**, and only on jax <= 0.11.1. There ``jnp.maximum``'s JVP is
    the tie-breaking ``_balanced_eq``, ``g * [x == ans] / (1 + [min_value == ans])``: it tests the
    *operand* ``x`` for **bit** equality with the *result* ``ans``. That is sound only while the
    two are the same value in the compiled graph, and on XLA:GPU they need not be — the backward
    fusion may **recompute** ``x`` (typically a reduction such as a norm) with a different emitter
    than the forward copy, chosen per process by the fusion autotuner. The two copies then differ
    by 1 ulp, ``[x == ans]`` is false, and the *whole* gradient branch through ``x`` is silently
    zeroed — no NaN, no warning, bit-identical within a process, different across launches.
    Measured on an A100 at ``manifolds/hyperboloid._compute_mlr``: 1.0e-2 relative gradient
    error, firing in ~2 of 3 launches (see ``logs/2026-09-03_plfc_jit_grad/``). Reported as
    jax-ml/jax#40564; fixed upstream by jax-ml/jax#40578 (merged 2026-09-09, first release after
    0.11.1), which rewrites the rule as ``_balanced_cmp(x, min_value)`` — a comparison of the two
    *operands*, i.e. the same predicate this helper uses.

    ``where`` compares against the *constant*, which no 1-ulp disagreement can flip, on every jax
    the library supports (``jax>=0.9``), and it lowers to the same compare-and-select the fixed
    rule does, so there is nothing to gain by converting call sites back once the fix ships. The
    only gradient differences against ``maximum`` sit on measure-zero inputs: at an exact tie
    ``x == min_value`` ``maximum`` splits 0.5/0.5 while this routes the full cotangent to ``x``,
    and on a NaN ``x`` ``maximum`` (fixed or not) returns gradient 0 while this passes the cotangent
    through to the NaN.

    Args:
        x: Input array of any shape
        min_value: Lower bound (a Python/NumPy constant, or an array broadcastable against ``x``)

    Returns:
        ``x`` where it exceeds ``min_value``, ``min_value`` elsewhere
    """
    return jnp.where(x < min_value, min_value, x)


def cap_at(x: Float[Array, "..."], max_value: ArrayLike) -> Float[Array, "..."]:
    """``min(x, max_value)`` written as a ``where``. Mirror of :func:`floor_at`; same rationale.

    NaN-preserving for the same reason (``NaN > max_value`` is false, so ``x`` is selected), and
    the same version story: ``jnp.minimum``'s JVP shared ``_balanced_eq`` on jax <= 0.11.1 and
    shares ``_balanced_cmp`` after jax-ml/jax#40578.

    Args:
        x: Input array of any shape
        max_value: Upper bound (a Python/NumPy constant, or an array broadcastable against ``x``)

    Returns:
        ``x`` where it is below ``max_value``, ``max_value`` elsewhere
    """
    return jnp.where(x > max_value, max_value, x)


def clamp_to(x: Float[Array, "..."], min_value: ArrayLike, max_value: ArrayLike) -> Float[Array, "..."]:
    """``jnp.clip(x, min_value, max_value)`` written as two ``where``s. See :func:`floor_at`.

    Composed in ``clip``'s own order, ``min(max(x, lo), hi)``, so the two agree bit-for-bit even
    for the degenerate ``lo > hi`` (both return ``hi``). ``jnp.clip`` is ``minimum(maximum(...))``
    underneath, so it carried the jax <= 0.11.1 gradient hazard described in :func:`floor_at` and
    is covered by the same upstream fix.

    Args:
        x: Input array of any shape
        min_value: Lower bound
        max_value: Upper bound

    Returns:
        ``x`` clamped into ``[min_value, max_value]``
    """
    return cap_at(floor_at(x, min_value), max_value)


def _softplus_tail(u: Float[Array, "..."], smoothing_factor: float) -> Float[Array, "..."]:
    """``log(1 + exp(-beta*|u|)) / beta`` — the bounded remainder of the scaled softplus.

    Writing ``sp(u) = log(1 + exp(beta*u))/beta`` for the scaled softplus (``beta =
    smoothing_factor``), the exact hinge/remainder split is::

        sp(u) = max(u, 0) + _softplus_tail(u)

    The first term is the hard hinge; this one is the smooth remainder, and ``0 < tail <=
    log(2)/beta`` for **every** ``u``. All three clamps below are built from a hard ``jnp.clip`` /
    ``maximum`` / ``minimum`` (which is exactly representable and exactly in range) plus these
    bounded remainders, rather than from the scaled softplus directly. That is what makes the bound
    hold in floating point: evaluating ``min + sp(x - min) - sp(x - max)`` literally subtracts two
    nearly equal large numbers once ``x >> max``, and the cancellation error is unbounded relative
    to a narrow window (measured: float32, window ``[0, 0.01]``, beta=50 -> the literal form returns
    ``min`` at ``x = 1e6`` and overshoots ``max`` by 2.3e-7 elsewhere).

    ``-|u|`` is spelled ``minimum(u, -u)`` rather than ``-abs(u)`` deliberately. The two agree in
    value, but JAX's tie-breaking splits ``minimum``'s derivative evenly at ``u == 0``, so this term
    contributes exactly 0 there and the hinge's own 1/2 is the whole derivative — which is
    ``sigmoid(0) = 1/2``, the analytic value. ``-abs(u)`` has derivative ``+1`` at 0 in JAX, which
    would make the derivative *at the clamp boundary* wrong by 1/2.

    Caveat, first derivatives only: the split is exact in value and slope, not in curvature. At
    exactly ``x == min_value`` (or ``max_value``) a *second* derivative taken by autodiff sees the
    hinge's kink as flat and returns only the far bound's contribution, missing the near bound's
    ``beta/4``. Everywhere else — including one ulp away from the bound — it is exact.
    """
    return nn.softplus(smoothing_factor * jnp.minimum(u, -u)) / smoothing_factor


@functools.partial(_jit, static_argnames=["smoothing_factor"])
def smooth_clamp_min(x: Float[Array, "..."], min_value: float, smoothing_factor: float = 50.0) -> Float[Array, "..."]:
    """Smoothly clamp array values to a minimum using softplus. Range=(min_value, inf).

    Implements the gate-free lower clamp (``beta = smoothing_factor``)::

        smooth_clamp_min(x) = min_value + sp(x - min_value),   sp(u) = log(1 + exp(beta*u)) / beta

    evaluated in the numerically stable hinge + remainder form (see ``_softplus_tail``). Properties,
    for every ``beta > 0``:

    * **Bounded**: ``sp > 0`` everywhere, so the output is strictly above ``min_value``.
    * **Smooth and monotone**: ``C^inf`` with derivative ``sigmoid(beta*(x - min_value))`` in
      ``(0, 1)`` — including *at* ``min_value``, where it is exactly 1/2.
    * **Identity away from the bound**: above the bound the output exceeds ``x`` by
      ``log(1 + exp(-beta*d))/beta ~ exp(-beta*d)/beta`` with ``d = x - min_value``; at ``beta=50``
      that is below the float32 noise floor for ``d >~ 0.3``.

    This replaces a ``jnp.where(x < min_value + eps, softplus_branch, x)`` gate. That gate was
    discontinuous: ``sp(0) = log(2)/beta``, not 0, so the softplus branch did not glue onto the
    identity branch at the switch point but jumped by ``log(2)/beta`` (0.0139 at the default
    ``beta=50``). Composing the two gated one-sided clamps is what let the old ``smooth_clamp``
    leave its own window.

    Args:
        x: Input array of any shape
        min_value: Minimum value to clamp to
        smoothing_factor: Beta parameter for softplus (higher = sharper transition)

    Returns:
        Array with values smoothly clamped above min_value
    """
    # max(x, min) + tail(x - min) == min + sp(x - min), without evaluating sp directly.
    return jnp.maximum(x, min_value) + _softplus_tail(x - min_value, smoothing_factor)


@functools.partial(_jit, static_argnames=["smoothing_factor"])
def smooth_clamp_max(x: Float[Array, "..."], max_value: float, smoothing_factor: float = 50.0) -> Float[Array, "..."]:
    """Smoothly clamp array values to a maximum using softplus. Range=(-inf, max_value).

    The mirror image of :func:`smooth_clamp_min` (``beta = smoothing_factor``)::

        smooth_clamp_max(x) = max_value - sp(max_value - x),  sp(u) = log(1 + exp(beta*u)) / beta

    so the output is strictly below ``max_value``, ``C^inf``, monotone increasing with derivative
    ``sigmoid(beta*(max_value - x))`` in ``(0, 1)``, and falls short of ``x`` below the bound by
    ``log(1 + exp(-beta*d))/beta`` with ``d = max_value - x``. Gate-free for the same reason as the
    min-side clamp — see :func:`smooth_clamp_min`.

    Args:
        x: Input array of any shape
        max_value: Maximum value to clamp to
        smoothing_factor: Beta parameter for softplus (higher = sharper transition)

    Returns:
        Array with values smoothly clamped below max_value
    """
    # min(x, max) - tail(x - max) == max - sp(max - x); tail is even, so the same helper serves.
    return jnp.minimum(x, max_value) - _softplus_tail(x - max_value, smoothing_factor)


@functools.partial(_jit, static_argnames=["smoothing_factor"])
def smooth_clamp(
    x: Float[Array, "..."], min_value: float, max_value: float, smoothing_factor: float = 50.0
) -> Float[Array, "..."]:
    """Smoothly clamp array values to a range [min_value, max_value]. Range=(min_value, max_value).

    The two-sided clamp is a *difference* of scaled softplus terms, **not** a composition of
    :func:`smooth_clamp_min` and :func:`smooth_clamp_max` (``beta = smoothing_factor``)::

        smooth_clamp(x) = min_value + sp(x - min_value) - sp(x - max_value)

    with ``sp(u) = log(1 + exp(beta*u)) / beta``, evaluated in the stable hinge + remainder form
    (see ``_softplus_tail``). For every window width ``w = max_value - min_value > 0`` and every
    ``beta > 0``:

    * **Bounded**: ``sp`` is increasing so the output is above ``min_value``, and
      ``sp(u) - sp(u - beta*w) < w`` reduces to ``1 < exp(beta*w)`` — true for any positive window.
      The output is therefore strictly inside the window, with no constraint linking ``w`` to
      ``beta``.
    * **Smooth and monotone**: ``C^inf`` with derivative ``sigmoid(beta*(x - min_value)) -
      sigmoid(beta*(x - max_value))`` in ``(0, 1)``, exact at the two bounds as well.
    * **Identity in the interior**: the output differs from ``x`` by ``[exp(-beta*d_min) -
      exp(-beta*d_max)]/beta`` up to higher order, where ``d_min``/``d_max`` are the distances to
      the two bounds; at ``beta=50`` that is below the float32 noise floor once ``x`` is ~0.3 from
      both.

    The composition ``smooth_clamp_min(smooth_clamp_max(x))`` this replaces could return values
    **outside** the window whenever ``w < log(2)/beta`` (0.0139 at the default ``beta=50``), because
    each gated one-sided clamp displaced its boundary input by ``log(2)/beta`` rather than by ~0
    (see :func:`smooth_clamp_min`). Concretely, window ``[0, 0.01]`` at ``beta=50`` returned 0.01386
    for ``x = 0.0`` — 39% above ``max_value`` for an input that needed no clamping at all. Note that
    a *composition* of gate-free one-sided clamps does not fix this: it still overshoots by
    ``log(1 + exp(-beta*w))/beta``, which is of order the window itself in that regime. The
    difference form above is the one that is provably bounded.

    In floating point the strictness degrades only in the saturated tails, where the remainder terms
    underflow to 0 and the output equals ``min_value``/``max_value`` exactly. That is an
    *underflow* of ``exp(-beta*d)``, not an overflow: it happens past ``-log(smallest_subnormal)``,
    measured at ``beta*d`` ~104 in float32 and ~745 in float64. Inclusion in
    ``[min_value, max_value]`` always holds.

    Args:
        x: Input array of any shape
        min_value: Minimum value to clamp to
        max_value: Maximum value to clamp to
        smoothing_factor: Beta parameter for softplus (higher = sharper transition)

    Returns:
        Array with values smoothly clamped to [min_value, max_value]
    """
    # clip(x) + tail(x - min) - tail(x - max) == min + sp(x - min) - sp(x - max). The clip supplies
    # the hinge part exactly (and exactly in range); the two remainders are each <= log(2)/beta.
    return (
        jnp.clip(x, min_value, max_value)
        + _softplus_tail(x - min_value, smoothing_factor)
        - _softplus_tail(x - max_value, smoothing_factor)
    )


def _pow2_divisor(m: Float[Array, "..."]) -> Float[Array, "..."]:
    """The rescaling divisor the safe-norm family shares: ``2**floor(log2 m)``, the binade floor of ``m``.

    A **power of two**, not ``m`` itself. That is the whole point: dividing and multiplying by a
    power of two only shifts the exponent, so both operations are exact and the rescale contributes
    **no rounding of its own** — while still never forming a quantity that can overflow. (It is not
    an unconditional bit-identity to ``sqrt(sum(v**2))``: XLA picks the association of a last-axis
    reduction per fusion, so the two programs agree exactly at most dimensions and differ by 1 to 2
    ulp at the rest. Measured mean ulp distance: 0.000 at dim 2/4/16/64 and 0.13-0.17 at dim 8,
    against 0.34-0.62 at *every* dim for the divide-by-max scaler.)

    Dividing by ``m`` is inexact, and the 1 to 2 ulp it puts into the result is visible where the
    caller's next step recomputes the same sum of squares: the
    hyperboloid time slot ``x₀ = sqrt(‖s‖² + 1/c)`` is checked against ``-x₀² + ‖s‖² = -1/c``, where
    at ``x₀ ≈ 34`` one ulp of ``x₀²`` is 1.2e-4 and the rounding no longer cancels.

    The divisor is built by **masking the mantissa bits off** ``m``, which leaves
    ``2**floor(log2 m)`` exactly on every backend. It is not built with ``jnp.ldexp``: ``ldexp``
    computes ``m * 2**e`` and lowers to an XLA ``power``, which CUDA evaluates as a transcendental
    accurate to ~1 ulp rather than exactly. In float64 on an A100 that is off by an ulp for 75 of
    the 600 binades ``k ∈ [-300, 300)`` — ``ldexp(1.0, -33)`` returns one ulp *below* ``2**-33`` —
    and an inexact divisor puts a rounding into every division it scales, which is the whole thing
    this helper exists to avoid. (float32 is exact on both backends; the measurements are in
    ``logs/2026-09-06_numerics_review_followup/gpu_norm_rescale/``.)

    ``2**floor(log2 m)``, never ``2 * 2**floor(log2 m)``: the larger choice is ``+inf`` for an ``m``
    in the top binade (float32 ``m ≥ 2**127``) while ``2**floor(log2 m) ≤ 2**127`` is always
    representable. Scaled magnitudes then land in ``[1, 2)`` rather than ``[0.5, 1)``, so the sum of
    squares sits in ``[1, 4n)`` — as overflow-free as before.

    The divisor is floored at the smallest **normal** power of two (``finfo.tiny``): a subnormal
    ``m`` has all its significant bits in the mantissa field, so masking leaves 0 and the division
    would be ``0/0``. Below that floor the scaled values are simply ``< 1``, which overflows
    nothing.

    ``m`` is sanitized to ``1.0`` where it is zero or non-finite, which reproduces the previous
    ``jnp.where((scale > 0) & isfinite(scale), scale, 1)`` guard exactly: 0 would give ``0/0`` and
    ``inf`` would give ``inf/inf``, whereas with divisor 1 the ``inf`` case flows through as
    ``sum(v**2) = inf -> inf``, the library's convention for keeping a degenerate point visible.

    Args:
        m: Largest magnitude of the operands, any shape. Callers pass it already
            ``stop_gradient``-ed; nothing here is differentiated.

    Returns:
        An exact power of two in ``[finfo.tiny, 2**(finfo.maxexp - 1)]``, same shape as ``m``
    """
    m_safe = jnp.where((m > 0.0) & jnp.isfinite(m), m, jnp.ones_like(m))
    uint_dtype = jnp.dtype(f"uint{8 * m.dtype.itemsize}")
    mantissa_mask = jnp.asarray((1 << jnp.finfo(m.dtype).nmant) - 1, dtype=uint_dtype)
    bits = jax.lax.bitcast_convert_type(m_safe, uint_dtype)
    truncated = jax.lax.bitcast_convert_type(bits & ~mantissa_mask, m.dtype)
    return jnp.maximum(truncated, jnp.asarray(jnp.finfo(m.dtype).tiny, dtype=m.dtype))


@_jit
def safe_norm(v: Float[Array, "... n"]) -> Float[Array, "..."]:
    """Euclidean norm over the last axis, computed on a rescaled vector. Domain=R^n, Range=[0, inf).

    Divides by the power of two just below ``max|v|`` (:func:`_pow2_divisor`) before squaring, so
    the sum of squares always sits in ``[1, 4n)`` no matter how large or small ``v`` is. The
    divisor being a power of two is what keeps this **bit-identical to** ``sqrt(sum(v**2))``
    wherever that neither overflows nor underflows -- see :func:`_pow2_divisor`. That is what the library's older
    ``sqrt(sum(v**2) + MIN_NORM**2)`` idiom cannot do, in *both* directions:

    * **Overflow**: ``sum(v**2)`` overflows float32 once ``|v| > 1.8e19`` — reached by the spatial
      part of a hyperboloid point at geodesic radius ~45 (``arcsinh(1.8e19) = 45.03`` at ``c = 1``;
      radius 44 is only coordinate ``6.4e18``), while the norm itself, ``1.8e19``, is perfectly
      representable.
    * **Underflow**: the ``+ MIN_NORM**2 = 1e-30`` floor *dominates* any genuinely small vector.
      A float32 chord of ``1e-34`` (a legitimate angular separation between two nearly parallel
      unit vectors) comes back as ``1e-15``, i.e. 19 orders of magnitude too large.

    The scale is wrapped in ``stop_gradient``, which makes the VJP exactly ``v/‖v‖`` — the analytic
    derivative, with no contribution from differentiating the scaling itself.

    At ``v == 0`` the result is exactly ``0`` and the VJP is exactly ``0`` (the derivative does not
    exist there; zero is the finite, direction-free choice). Both need the **double** ``where``
    below: sanitizing only the output leaves ``sqrt(0)``'s infinite derivative inside the VJP,
    where it meets the outer ``where``'s zero cotangent as ``0 * inf = NaN``. The first ``where``
    replaces the *argument* of the ``sqrt`` so the infinite derivative is never created.

    Non-finite inputs are passed through rather than turned into NaN: a vector holding an ``inf``
    returns ``inf``. Callers use that to keep an out-of-range point visibly degenerate instead of
    silently NaN-poisoning everything downstream.

    Args:
        v: Input array, norm taken over the last axis

    Returns:
        ``‖v‖₂`` over the last axis, shape ``v.shape[:-1]``
    """
    return _safe_sq_norm_and_norm(v)[1]


def _safe_sq_norm_and_norm(v: Float[Array, "... n"]) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """``(‖v‖², ‖v‖)`` over the last axis from one rescaled reduction: the norm is :func:`safe_norm`'s.

    The squared norm is ``divisor²·Σ(v/divisor)²`` with the same power-of-two ``divisor``, a
    constant under differentiation, so it is the polynomial ``Σv²`` in every derivative (``2v``,
    ``2I``, …, finite and exact at ``v = 0``) and bit-identical to ``sum(v**2)`` wherever that
    neither overflows nor underflows. The origin maps take it as their series argument next to the
    overflow-free norm; reading ``v`` once for both keeps them at the cost of :func:`safe_norm`
    alone (a second ``sum(v*v)`` reduction cost up to 1.7x on the ``expmap_0`` forward on CPU).

    Where ``‖v‖²`` overflows (float32 past ``‖v‖ ≈ 1.8e19``) it is returned as ``finfo.max``, not
    ``inf``. The callers only use it as the series argument ``c·‖v‖²``, which there is far past the
    seam, so its value only has to stay large; but it is differentiated with a zero cotangent, and an
    ``inf`` (or the ``divisor² = inf`` it comes from once ``max|v| ≥ 2**64``) would meet that zero as
    ``0·inf = NaN`` in the ``v``- and ``c``-gradients, where ``‖v‖`` itself is finite.

    Args:
        v: Input array, reduced over the last axis

    Returns:
        ``(‖v‖², ‖v‖)``, each of shape ``v.shape[:-1]``; ``‖v‖²`` is ``finfo.max`` where it would
        overflow (an ``inf`` entry included), while ``‖v‖`` keeps :func:`safe_norm`'s range
    """
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(v), axis=-1))
    is_zero = scale == 0.0
    divisor = _pow2_divisor(scale)
    sq = jnp.sum((v / divisor[..., None]) ** 2, axis=-1)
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
def safe_hypot(p: Float[Array, "..."], q: Float[Array, "..."]) -> Float[Array, "..."]:
    """``sqrt(p² + q²)`` without intermediate overflow or underflow. Range=[0, inf).

    The two-argument form of :func:`safe_norm`, with the same power-of-two rescaling and the same double
    ``where``: exact ``0`` and exactly-zero gradient at ``p == q == 0``, no ``p**2`` materialized
    (so ``safe_hypot(1e30, 1.0)`` is finite in float32 even though ``1e30**2`` is not), and
    non-finite inputs pass through as ``inf`` rather than NaN.

    Used to build a hyperbolic ``sinh(θ/2)`` out of two non-negative contributions whose squares
    routinely straddle the dtype's whole exponent range.

    Args:
        p: First leg (any shape, broadcast against ``q``)
        q: Second leg

    Returns:
        ``sqrt(p² + q²)``
    """
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.abs(p), jnp.abs(q)))
    is_zero = scale == 0.0
    divisor = _pow2_divisor(scale)
    sq = (p / divisor) ** 2 + (q / divisor) ** 2
    sq_safe = jnp.where(is_zero, jnp.ones_like(sq), sq)
    return jnp.where(is_zero, jnp.zeros_like(sq), divisor * jnp.sqrt(sq_safe))


@_jit
def safe_hypot_norm(v: Float[Array, "... n"], q: Float[Array, "..."]) -> Float[Array, "..."]:
    """``sqrt(‖v‖² + q²)`` over the last axis, in **one** reduction. Range=[0, inf).

    Not ``safe_hypot(safe_norm(v), q)``. That spelling rounds ``‖v‖`` to the dtype and then squares
    it again, so the ``sum(v**2)`` it started from is not recoverable: ``r = round(sqrt(S))`` gives
    ``r² = S(1 + 2δ)``, an error of up to one ulp *of S*. This form keeps the sum of squares intact
    and appends ``q²`` to it, exactly as the pre-``safe_norm`` idiom ``sqrt(sum(v**2) + q**2)`` did,
    so it is bit-identical to that idiom wherever it neither overflows nor underflows — the same
    guarantee :func:`_pow2_divisor` gives :func:`safe_norm`, and for the same reason.

    That matters because the library's callers **recompute the same sum of squares** right after.
    The hyperboloid time slot is ``x₀ = sqrt(‖x_s‖² + 1/c)`` and its own constraint is
    ``-x₀² + ‖x_s‖² = -1/c``: when ``x₀`` is built from the same ``sum(x_s**2)`` the check forms,
    the rounding cancels and the residual is one rounding of ``x₀``; when it is built from a
    re-squared ``‖x_s‖`` the two no longer cancel. At ``x₀ ≈ 34`` in float32 one ulp of ``x₀²`` is
    1.2e-4, which is larger than the 1e-4 tolerance the manifold checks use
    (``tests/nn_layers/test_hypformer.py::test_hrc_*_extreme_curvatures``).

    Overflow-free in the same way as :func:`safe_norm`: nothing is squared before the exact
    power-of-two rescale, so a spatial part at float32 radius 1e20 still returns a finite ``x₀``.
    Same double ``where``: exact ``0`` and an exactly-zero VJP where ``v`` and ``q`` are both zero,
    and a non-finite input passes through as ``inf`` rather than becoming NaN.

    Args:
        v: Vector leg, norm taken over the last axis
        q: Scalar leg, broadcast against ``v.shape[:-1]``

    Returns:
        ``sqrt(‖v‖₂² + q²)``, shape ``broadcast(v.shape[:-1], q.shape)``
    """
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.max(jnp.abs(v), axis=-1), jnp.abs(q)))
    is_zero = scale == 0.0
    divisor = _pow2_divisor(scale)
    # `sum(...) + (q/divisor)**2`, not one reduction over the concatenation: this reproduces the
    # association of the idiom it replaces, `sum(v**2) + q**2`, which is what makes it bit-identical.
    sq = jnp.sum((v / divisor[..., None]) ** 2, axis=-1) + (q / divisor) ** 2
    sq_safe = jnp.where(is_zero, jnp.ones_like(sq), sq)
    return jnp.where(is_zero, jnp.zeros_like(sq), divisor * jnp.sqrt(sq_safe))


@_jit
def safe_sqrt(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """``sqrt(x)`` with an exactly-zero derivative at ``x == 0`` instead of ``inf``. Range=[0, inf).

    The scalar counterpart of :func:`safe_norm`, for the quantities that are already a squared
    magnitude when they arrive: a Minkowski or Riemannian quadratic form ``g_x(v, v)``, a sum of
    per-factor squared distances. Those cannot be routed through ``safe_norm`` (its input is the
    *vector*, and a Minkowski form is not a Euclidean norm), yet they hit the same wall: at
    ``x = 0`` the true derivative ``1/(2*sqrt(x))`` is infinite, and reverse-mode AD multiplies it
    by the incoming cotangent — which for the usual ``v = 0`` case is exactly ``0``, giving
    ``0 * inf = NaN`` for the whole row.

    The library's older answer was to add ``MIN_NORM**2`` under the ``sqrt``, which has the same
    two defects :func:`safe_norm` documents: the ``1e-30`` floor dominates a genuinely small ``x``
    (a form of ``1e-40`` comes back as ``1e-15``), and it does nothing about a large one.

    Same **double** ``where`` as :func:`safe_norm`: the first replaces the *argument* so the
    infinite derivative is never created, the second restores the exact ``0`` forward value. A
    negative ``x`` still yields NaN (as ``jnp.sqrt`` does) — callers that can produce a slightly
    negative form from rounding wrap the argument in ``floor_at(x, 0.0)`` first, which is the
    honest place for that decision. ``inf`` passes through as ``inf``.

    Args:
        x: Non-negative input array of any shape

    Returns:
        ``sqrt(x)``, with derivative ``0`` (not ``inf``) wherever ``x == 0``; a subnormal ``x`` counts as zero
        on every backend
    """
    # Zero test below the smallest normal, not `x == 0`: a float32 subnormal (a squared norm of 1e-20, say) is
    # flushed to zero by XLA:CPU but kept by a GPU, where sqrt'(x) ~ 1/sqrt(1e-40) then turned second derivatives
    # downstream inf/NaN. `abs`, so a negative x still yields NaN.
    is_zero = jnp.abs(x) < jnp.finfo(x.dtype).tiny
    # Double-where, first half: sqrt'(0) = inf would become 0*inf = NaN in the VJP below.
    x_safe = jnp.where(is_zero, jnp.ones_like(x), x)
    # Double-where, second half: exact 0 forward, exactly-zero VJP at x = 0.
    return jnp.where(is_zero, jnp.zeros_like(x), jnp.sqrt(x_safe))


@_jit
def safe_normalize(v: Float[Array, "... n"]) -> Float[Array, "... n"]:
    """``v/‖v‖`` over the last axis, returning the **exact zero vector** at ``v == 0``.

    Same power-of-two-rescaled, double-``where`` construction as :func:`safe_norm`, so the result is a unit
    vector for every non-zero ``v`` (including magnitudes that would overflow or flush a
    sum-of-squares) and exactly ``0`` with a finite (zero) gradient at ``v == 0``.

    There is deliberately **no** ``maximum(‖v‖, MIN_NORM)`` floor on the denominator. This is used
    to build the *angular* unit vector of a geodesic frame, whose pre-normalization length is
    ``sin(ψ)`` for the angle ``ψ`` between two points; a ``1e-15`` floor against a genuine
    ``sin(ψ) = 1e-19`` would shrink the resulting direction by a factor of ``1e4`` instead of
    returning a unit vector. The exact-zero return at ``v == 0`` is the well-defined case
    (``ψ = 0``: no angular direction exists, and the frame's angular coefficient is zero there),
    which is why the floor is not needed.

    Args:
        v: Input array, normalized over the last axis

    Returns:
        ``v/‖v‖₂``, or the zero vector where ``v`` is zero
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
    """Split ``v_s`` into the component along ``x_s`` and the remainder orthogonal to it.

    Dimension key:
        B: leading (batch) axes, any number including none    D: spatial dim (the reduced axis)

    With ``x̂ = x_s/‖x_s‖``::

        radial = ⟨v_s, x̂⟩            perp = v_s - radial·x̂

    This is the one decomposition every cancellation-free hyperboloid tangent formula is written
    in. On the upper sheet a tangent vector's time slot is determined by its radial part alone
    (``v₀·x₀ = ⟨v_s, x_s⟩``), so once ``v_s`` is split this way every Minkowski quadratic form
    becomes a sum of non-negative terms — the radial and the perpendicular contribution — instead
    of the difference of two ``O(cosh² a)`` numbers that loses float32 at geodesic radius ~9. Its
    callers are ``Hyperboloid``'s ``tangent_norm`` / ``tangent_inner`` / ``ptransp``, the Lorentz
    midpoint and the proper-velocity metric.

    Operates on the **last** axis and broadcasts over leading axes, so batched callers need no
    ``vmap``. The reduction is pinned to :data:`~hyperbolix.utils.precision.MATMUL_PRECISION`, like
    every other dot product that computes geometry.

    ``x_s = 0`` (the base point at the origin, where no radial direction exists) is handled by the
    same ``floor_at(‖x_s‖, MIN_NORM)`` guard the hyperboloid's ``tangent_norm`` has always used:
    ``x̂`` is then the exact zero vector, giving ``radial = 0`` and ``perp = v_s``, which is the
    right limit — at the origin the whole of ``v_s`` is "perpendicular" and the radial term of the
    metric drops out. The floor is on the divisor only; ``safe_norm`` itself returns an exact 0
    with an exactly-zero VJP there, so nothing differentiates through a ``0/0``.

    Args:
        v_s_BD: Spatial vector(s) to decompose, reduced over the last axis
        x_s_BD: Spatial part of the base point, broadcast against ``v_s_BD``

    Returns:
        ``(radial, perp)`` with shapes ``v_s_BD.shape[:-1]`` and ``v_s_BD.shape``
    """
    x_hat_BD = x_s_BD / floor_at(safe_norm(x_s_BD), MIN_NORM)[..., None]
    radial_B = jnp.einsum("...d,...d->...", v_s_BD, x_hat_BD, precision=MATMUL_PRECISION)
    perp_BD = v_s_BD - radial_B[..., None] * x_hat_BD
    return radial_B, perp_BD


@_jit
def capped_exp(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Exponential with an overflow cap on the argument. Domain=(-inf, inf).

    Computes ``exp(minimum(x, 0.99*log(finfo.max)))`` (cap ≈ 87.8 for f32, ≈ 702.7 for f64), so the
    result cannot overflow to ``+inf``. The argument is capped rather than the output
    (``clip(exp(x), max)``): an output clip still materializes ``exp(x) = inf`` in the forward pass
    and ``inf`` in its VJP.

    Below the cap this is a bitwise value- and gradient-identity to ``jnp.exp``. Above the cap the
    gradient is exactly 0 (the ``minimum`` selects the constant side), so a parameter past the cap
    receives no gradient signal to come back down: the saturation hides the divergence and is not
    recoverable. ``LearnableCurvature``'s ``"log"`` parameterization caps its exponent the same
    way. The library's layers do not use ``capped_exp``: their scale parameters go through plain
    ``jnp.exp``, so a runaway scale overflows to ``inf`` and shows up as a NaN loss.

    Args:
        x: Input array of any shape

    Returns:
        exp(x) with the argument capped so the result is always finite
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


@_jit
def cosh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Hyperbolic cosine with overflow protection. Domain=(-inf, inf).

    Hard-clips the input to ``±0.99*log(finfo.max)`` (≈±87.8 for f32, ±702.7 for f64) before
    computing the value so the result cannot overflow the dtype. This is a *pure overflow guard*:
    for any input that is not about to overflow the clip is a value- and gradient-identity, so the
    forward pass and the VJP match an unguarded ``cosh`` throughout the entire valid regime.

    A hard ``jnp.clip`` is used deliberately rather than a softplus ``smooth_clamp``: it matches the
    domain guards in ``acosh``/``atanh`` below, is free on accelerators, and avoids the ~2 extra
    ``exp`` per call that the smooth clamp evaluated on every element with no benefit. The only
    difference is in the saturated tail (|x| ≥ clamp), where the clip's gradient is 0 instead of a
    tiny nonzero value — acceptable, because that regime is already degenerate (the output is ~1e37)
    and you never want gradients pushing further into overflow.

    XLA's CPU ``jnp.cosh`` is inaccurate: ~17 ulps off for ``|x|`` in ``[16, 512]`` and ~496 ulps for
    ``[512, 710]`` (f64; the jump sits exactly at the power-of-two boundary 512 — NumPy's ``cosh`` is
    ≤1.8 ulps throughout), and ~24.5 ulps in f32. The exp-form identity ``cosh(x) = 0.5*(exp(x) +
    exp(-x))`` has no cancellation (both terms are positive) and measures ≤1.8 ulps f64 / ≤1.4 ulps
    f32 against an extended-precision reference. But its *naive* autodiff derivative is ``0.5*(exp(x) - exp(-x))``, which
    cancels near 0 (relative error ~eps/|x|) — the same failure mode the ``atanh`` rewrite above
    avoids for its own function. ``_cosh_stable`` fixes this with a ``custom_jvp`` that routes
    ``d/dx cosh`` to the accurate expm1-form ``sinh`` below (``0.5*(expm1(x) - expm1(-x))``) instead
    of differentiating the exp-form value expression.

    Args:
        x: Input array of any shape

    Returns:
        cosh(x) with overflow protection
    """
    # cosh(x) ≈ exp(x)/2 for large x, so the overflow boundary is x = log(max).
    clamp = jnp.log(jnp.finfo(x.dtype).max) * 0.99
    x = clamp_to(x, -clamp, clamp)
    # exp-form value (≤1.8 ulps f64 / ≤1.4 ulps f32 vs XLA CPU cosh's 17-496 / 24.5 ulps); the
    # custom_jvp above keeps the gradient on the accurate expm1-form sinh instead of the naive
    # cancelling exp-form derivative.
    return _cosh_stable(x)


@_jit
def sinh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Hyperbolic sine with overflow protection. Domain=(-inf, inf).

    Hard-clips the input to ``±0.99*log(finfo.max)`` (≈±87.8 for f32, ±702.7 for f64) before
    computing the value so the result cannot overflow the dtype. This is a *pure overflow guard*:
    for any input that is not about to overflow the clip is a value- and gradient-identity, so the
    forward pass and the VJP match an unguarded ``sinh`` throughout the entire valid regime.

    A hard ``jnp.clip`` is used deliberately rather than a softplus ``smooth_clamp``: it matches the
    domain guards in ``acosh``/``atanh`` below, is free on accelerators, and avoids the ~2 extra
    ``exp`` per call that the smooth clamp evaluated on every element with no benefit. The only
    difference is in the saturated tail (|x| ≥ clamp), where the clip's gradient is 0 instead of a
    tiny nonzero value — acceptable, because that regime is already degenerate (the output is ~1e37)
    and you never want gradients pushing further into overflow.

    XLA's CPU ``jnp.sinh`` is inaccurate the same way ``jnp.cosh`` is: ~17 ulps off for ``|x|`` in
    ``[16, 512]`` and ~496 ulps for ``[512, 710]`` (f64, jump at the power-of-two boundary 512;
    NumPy's ``sinh`` is ≤1.8 ulps throughout), and ~24.5 ulps in f32. The expm1-form identity
    ``sinh(x) = 0.5*(expm1(x) - expm1(-x))`` is cancellation-free *everywhere*, including near 0 —
    unlike the naive exp-form ``0.5*(exp(x) - exp(-x))``, the two ``expm1`` terms have opposite signs
    (``expm1(x) >= 0`` and ``-expm1(-x) >= 0`` for ``x >= 0``, and symmetrically for ``x < 0``), so
    the subtraction adds magnitudes instead of cancelling them. This measures ≤3.9 ulps f64 / ≤4.2
    ulps f32 against an extended-precision reference, everywhere, and is faster than ``jnp.sinh``. Unlike ``cosh`` above,
    ``sinh`` needs no ``custom_jvp``: its natural autodiff derivative is exactly the accurate exp-form
    ``0.5*(exp(x) + exp(-x))`` (``_cosh_stable``'s value expression), which has no cancellation to
    begin with.

    Args:
        x: Input array of any shape

    Returns:
        sinh(x) with overflow protection
    """
    # sinh(x) ≈ exp(x)/2 for large x, so the overflow boundary is x = log(max).
    clamp = jnp.log(jnp.finfo(x.dtype).max) * 0.99
    x = clamp_to(x, -clamp, clamp)
    # expm1-form: cancellation-free everywhere (opposite-signed terms), ≤3.9 ulps f64 vs XLA CPU
    # sinh's 17-496 ulps, and faster than the builtin. Autodiff of this expression is already the
    # accurate exp-form cosh, so no custom_jvp is needed here (contrast cosh above).
    return 0.5 * (jnp.expm1(x) - jnp.expm1(-x))


@jax.custom_jvp
def _asinh_stable(x):
    return jnp.arcsinh(x)


@_asinh_stable.defjvp
def _asinh_stable_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    # 1/hypot(1, x), not jax's rsqrt(x*x + 1): see the `asinh` docstring.
    return _asinh_stable(x), t / safe_hypot(jnp.ones_like(x), x)


@_jit
def asinh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Inverse hyperbolic sine with an overflow-free derivative. Domain=(-inf, inf).

    Forward value is ``jnp.arcsinh`` unchanged — bit-identical, same op, no clamp, no domain
    guard (``asinh`` has no domain boundary). Only the derivative differs.

    JAX's JVP rule for ``asinh_p`` is ``g * rsqrt(x*x + 1)`` (``jax/_src/lax/lax.py``, ~:4746 in
    0.11.1 and unchanged in the installed 0.9.1). It materializes ``x*x``, which overflows float32
    for ``|x| > 1.84e19``: ``rsqrt(inf) = 0``, so the returned derivative is **exactly 0.0** while
    the true value ``1/hypot(1, x) ≈ 1/|x|`` is an ordinary normal float down to ``|x| ≈ 8.5e37``.
    Nothing warns — forward values stay correct and the gradient silently freezes. The library hits
    this in ``manifolds/hyperboloid._compute_mlr``, whose score ``‖z‖·asinh(√c·alpha/‖z‖)/√c`` pushes
    ``asinh`` argument past 1.8e19 whenever ``‖z‖`` collapses, freezing the MLR bias and its input
    gradient (``logs/2026-09-11_plfc_residual_nan/``).

    The ``custom_jvp`` above spells the same derivative as ``1/hypot(1, x)`` via :func:`safe_hypot`,
    which rescales by an exact power of two instead of squaring, so no intermediate can overflow.
    Identical to the builtin rule wherever the builtin is finite, correct where it is not, and
    exactly ``1.0`` at ``x = 0``. The only remaining floor is the dtype's: above ``|x| ≈ 8.5e37`` in
    float32 the true tangent is subnormal and XLA flushes it to zero — a representation limit, not
    a cancellation.

    **Removable.** This wrapper exists only to work around the upstream rule (bug report:
    ``logs/2026-09-11_plfc_residual_nan/jax_issue_asinh_jvp.md``). Once JAX computes the ``asinh``
    JVP without squaring its argument, ``_asinh_stable`` can be deleted and every call site can go
    back to ``jnp.arcsinh``.

    Args:
        x: Input array of any shape

    Returns:
        ``asinh(x)``, with a derivative that does not overflow at large ``|x|``
    """
    return _asinh_stable(x)


@jax.custom_jvp
def _acosh_stable(x):
    return jnp.acosh(x)


@_acosh_stable.defjvp
def _acosh_stable_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    # 1/(sqrt(x-1)*sqrt(x+1)), not jax's rsqrt(x*x - 1): see the `acosh` docstring.
    return _acosh_stable(x), t / (safe_sqrt(x - 1.0) * safe_sqrt(x + 1.0))


@_jit
def acosh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Inverse hyperbolic cosine with domain clamping. Domain=[1, inf).

    Clamps to ``1 + 10*machine_eps`` — NOT exactly 1.0. ``acosh'(1) = inf``,
    so a hard clip at 1.0 lets inputs that land exactly on 1.0 (e.g. the
    distance argument at x == y) reach the singular derivative and produce
    NaN gradients; post-hoc ``jnp.where`` guards cannot remove them because
    the NaN cotangent already exists inside the VJP (0*inf = NaN). The
    margin bounds the derivative at ~1/sqrt(2*margin) and keeps the forward
    error sqrt(2*margin) below test tolerances (f32: ~1.5e-3, f64: ~6.6e-8).

    The forward value is ``jnp.acosh`` on the floored argument, unchanged. What ``_acosh_stable``
    above changes is the derivative at the *other* end of the domain: JAX's JVP rule for ``acosh_p``
    is ``g * rsqrt(x*x - 1)`` (``jax/_src/lax/lax.py``, ~:4753 in 0.11.1, unchanged in the installed
    0.9.1), and ``x*x`` overflows float32 for ``x > 1.84e19``, making the derivative exactly ``0.0``
    where the true ``1/(sqrt(x-1)·sqrt(x+1)) ≈ 1/x`` is still an ordinary float. The factored
    spelling never materializes ``x²``. It agrees with the builtin rule to within a float32 ulp near
    the boundary (measured at ``x = 1 + 1e-3``: 2.23545685e1 vs 2.23545704e1, true 2.23550917e1 —
    both dominated by the float32 rounding of ``x`` itself) and is the only correct one at ``1e22``.
    :func:`safe_sqrt` keeps the ``x = 1`` end free of the ``0 * inf = NaN`` the floor already guards
    against. Same removability note as :func:`asinh`.

    Args:
        x: Input array of any shape

    Returns:
        acosh(x) with domain and gradient protection
    """
    eps = 10.0 * float(jnp.finfo(x.dtype).eps)
    x = floor_at(x, 1.0 + eps)
    return _acosh_stable(x)


def _is_low_precision(dtype) -> bool:
    """True for float32 and narrower, False for float64. Static: ``dtype`` is known at trace time.

    Both accuracy rewrites below (``atanh``'s truncated series, ``tanh``'s ``expm1`` seam) are
    profitable only when the working precision is coarse enough to hide their extra error, so both
    gate on this. The 1e-10 threshold sits in the empty gap between float32's eps (1.2e-7) and
    float64's (2.2e-16); float16/bfloat16 land on the float32 side, which is the correct side for
    them (their eps is coarser still).
    """
    return float(jnp.finfo(dtype).eps) > 1e-10


# Below |x| = 1/8 the odd Maclaurin series `x + x^3/3 + ... + x^9/9` is exact to float32 rounding:
# the first dropped term is x^11/11, i.e. 1.1e-11 relative to x at x = 1/8 (float32 eps is 1.2e-7),
# and smaller for smaller x. It is NOT below float64 eps, hence the `_is_low_precision` gate.
_ATANH_SERIES_SEAM = 0.125


@_jit
def atanh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Inverse hyperbolic tangent with domain clamping. Domain=(-1, 1).

    Clamps input to ``±(1 - 10*machine_eps)``. The factor 10 keeps the
    clamped value safely representable away from ±1.0 (where the float grid
    is coarsest) and bounds ``atanh'`` at ~1/(2*margin) instead of letting
    inputs ride the last representable value before the singularity.

    XLA evaluates ``jnp.atanh`` as ``0.5*(log1p(x) - log1p(-x))``, and XLA's CPU float64
    ``log1p`` is up to ~129 ulps off for arguments in ``[-0.53, -0.28]`` (NumPy's ``log1p`` is <1
    ulp there) — ``jnp.atanh`` inherits ~129 ulp error for ``x`` in ~``[0.28, 0.53]``, peaking at
    ``sqrt(2) - 1``. Float32 is unaffected. The single-log1p identity
    ``atanh(|x|) = 0.5*log1p(2|x|/(1 - |x|))``, computed on ``|x|`` with the sign restored via
    ``jnp.where``, keeps the ``log1p`` argument non-negative (outside the bad window) for either
    sign of ``x``. The plain (non-odd) rewrite ``0.5*log1p(2x/(1-x))`` is wrong for negative ``x``
    — its inner argument re-enters the bad ``log1p`` window and still errs by ~211 ulps; a
    ``jnp.sign(x)*...`` spelling is also wrong (its product-rule gradient at ``x == 0`` collapses
    to 0 instead of the analytic 1). This form measures at max 2.8 ulps (f64, both signs),
    bit-identical to the builtin at the clip boundary, exact gradients, and ~1.7x faster than
    ``jnp.atanh`` (one ``log1p`` instead of two). Upstream fixed the ``log1p`` hole in jax 0.11.1
    (openxla/xla#46765, jax-ml/jax#39707), but the rewrite is kept: it costs nothing, and it is
    what protects users still on jax <= 0.11.0.

    Below ``|x| = 1/8`` **in float32** the ``log1p`` form is replaced by the odd Maclaurin series
    ``x + x^3/3 + x^5/5 + x^7/7 + x^9/9`` (Horner in ``x**2``, evaluated on ``x`` itself so it is
    odd by construction). The series is exact to float32 rounding there — the first dropped term
    is ``x^11/11``, 1.1e-11 relative at ``x = 1/8`` against a float32 eps of 1.2e-7 — and it
    removes the rounding that the division ``2|x|/(1 - |x|)`` costs the ``log1p`` form near zero.
    Measured on 20k log-uniform float32 inputs in ``[1e-4, 0.125]``: max ulp 3 -> 1 (mean 0.48 ->
    0.33) on XLA GPU, 2 -> 1 (mean 0.28 -> 0.33) on XLA CPU. float64 keeps the ``log1p`` form on
    the whole domain: 1.1e-11 relative is ~5e4 float64 ulps, so the series is unusable there.

    Args:
        x: Input array of any shape

    Returns:
        atanh(x) with domain and gradient protection
    """
    eps = 10.0 * float(jnp.finfo(x.dtype).eps)
    x = clamp_to(x, -1.0 + eps, 1.0 - eps)
    # XLA evaluates jnp.atanh as 0.5*(log1p(x) - log1p(-x)), and XLA's float64 log1p is up to
    # ~129 ulps off for arguments in [-0.53, -0.28] (numpy's: <1 ulp) — jnp.atanh inherits this
    # for x in ~[0.28, 0.53], peaking at sqrt(2)-1. The single-log1p identity
    # atanh(|x|) = 0.5*log1p(2|x|/(1 - |x|)) keeps the log1p argument non-negative (outside the
    # bad window) for either sign of x; restoring the sign via where (not sign(x)*...) keeps
    # the gradient at x == 0 exact. Measured: 129 -> 2.8 ulps max (f64), value- and
    # gradient-identical at the clip boundary, and ~1.7x faster (one log1p instead of two).
    abs_x = jnp.abs(x)
    # The clip above IS the sanitised argument this branch needs: it leaves 1 - abs_x >= 10*eps
    # (1.19e-6 in f32, 2.2e-15 in f64), so the quotient, the log1p and their gradients are finite
    # for every real input — required because jnp.where below evaluates BOTH branches and their
    # gradients, and a NaN in the unselected one would leak into the selected one's cotangent.
    half_log1p = 0.5 * jnp.log1p(2.0 * abs_x / (1.0 - abs_x))
    out = jnp.where(x >= 0, half_log1p, -half_log1p)
    if not _is_low_precision(x.dtype):
        return out
    # Odd Maclaurin series through x**9, Horner in x**2. Needs no sanitising of its own: a
    # degree-9 polynomial on |x| <= 1 is bounded (|series| <= 1.788), as is its derivative.
    x2 = x * x
    series = x * (1.0 + x2 * (1.0 / 3.0 + x2 * (1.0 / 5.0 + x2 * (1.0 / 7.0 + x2 / 9.0))))
    return jnp.where(abs_x >= _ATANH_SERIES_SEAM, out, series)


# Where `tanh(x) = expm1(2x)/(expm1(2x) + 2)` takes over, per precision. Below the seam float32
# uses the odd Maclaurin series (see the comment under the constants) and float64 uses `jnp.tanh`.
# Measured with exact bit-pattern ulps on 20k log-uniform inputs per cell against a
# correctly-rounded reference (XLA GPU jax 0.9.1 and 0.11.0; XLA CPU), max ulp `jnp.tanh` ->
# `expm1` form:
#   float32  [1e-4, 0.0625] 4 -> 6 (CPU, a REGRESSION), [0.0625, 0.125] 4 -> 4,
#            [0.125, 0.25] 4 -> 4, [0.25, 0.5] 3 -> 2, [0.5, 0.9] 2 -> 1, [0.9, 7] 4 -> 1 (CPU);
#            [0.9, 8] 4 -> 2 (GPU). So float32 hands over at 1/8: the last bin that is a wash and
#            the first one above the regression.
#   float64  XLA's own tanh is already <= 1 ulp on GPU across the whole range, and the expm1 form
#            is 2 ulp below 0.5 there (a regression); from 0.5 up it ties on GPU (max 1, mean
#            0.055 -> 0.053 on [0.9, 7]) and strictly wins on CPU ([0.5, 0.9] 3 -> 2,
#            [0.9, 7] 5 -> 1). So float64 hands over at 1/2, not 1/8.
_TANH_EXPM1_SEAM_LOW_PRECISION = 0.125
_TANH_EXPM1_SEAM_FLOAT64 = 0.5

# Below the float32 seam neither kernel above is used: the odd Maclaurin series
# `x - x^3/3 + 2x^5/15 - 17x^7/315` is exact to float32 rounding there. The first dropped term is
# `62 x^9 / 2835`, i.e. 1.6e-10 absolute (1.3e-9 relative) at x = 1/8 against a float32 eps of
# 1.2e-7, and smaller for smaller x. It is NOT below float64 eps (1.3e-9 relative is ~6e6 float64
# ulps), hence the `_is_low_precision` gate, exactly as for `atanh`'s series above.


@_jit
def tanh(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Hyperbolic tangent clamped so the output stays strictly inside (-1, 1). Domain=(-inf, inf).

    Clips the input to ``±0.5*log(2/machine_eps)`` (≈±8.3 for f32, ≈±18.4 for f64) AND clips the output to
    ``±(1 - 10*machine_eps)``. The input clip is the analytic point where ``1 - tanh`` reaches ``eps``; the
    output clip is required *in addition* because XLA's float32 ``tanh`` saturates to **exactly** ``1.0``
    slightly earlier (≈ x = 8), which the input clip alone does not prevent — and an exact ``1.0`` would make
    a downstream ``atanh`` singular. The output bound matches ``atanh``'s own ``±(1 - 10*eps)`` domain guard,
    so ``atanh(tanh(x))`` can never reach the pole. Outside the saturated tail the guards are a value- and
    gradient-identity (the tail's gradient is 0, as for ``cosh``/``sinh``). Mirrors the domain-guard
    philosophy of ``acosh``/``atanh`` above and the ``tanh(clamp)`` guard in the geoopt κ-stereographic
    reference.

    Away from zero the value comes from the algebraic identity ``tanh(x) = expm1(2x)/(expm1(2x) +
    2)`` rather than XLA's rational approximation to ``tanh``. Evaluated on ``|x|`` (sign restored
    by ``jnp.where``, so the result is odd to the last bit), the form is cancellation-free —
    numerator and denominator are both positive and the denominator never drops below 2 — and it
    keeps the saturating tail accurate, where the whole signal lives in
    ``1 - tanh(x) = 2/(expm1(2|x|) + 2)``. It is *worse* than the builtin near zero (where
    ``expm1(2x) ≈ 2x`` and the division adds roundings the builtin does not pay), so it is used
    only above a measured, precision-dependent seam: 1/8 in float32, 1/2 in float64 (see the
    ``_TANH_EXPM1_SEAM_*`` comment above for the ulp table behind both). Measured on 20k
    log-uniform float32 inputs, max ulp: ``[0.9, 7]`` 4 -> 2 on XLA GPU and 4 -> 1 on XLA CPU.

    Below ``|x| = 1/8`` **in float32** neither kernel is used: the value comes from the odd
    Maclaurin series ``x - x^3/3 + 2x^5/15 - 17x^7/315`` (Horner in ``x**2``, evaluated on
    ``|x|`` so the sign restoration below keeps it odd to the last bit), mirroring ``atanh``'s
    series branch above. The series is exact to float32 rounding on that range — the first
    dropped term is ``62 x^9/2835``, 1.6e-10 absolute (1.3e-9 relative) at ``x = 1/8`` against a
    float32 eps of 1.2e-7 — so it replaces XLA's 4 ulp rational approximation with a polynomial
    whose only error is its own rounding, and unlike the ``expm1`` form it does not pay a
    division near zero. Measured on 20k log-uniform float32 inputs in ``[1e-4, 0.125]``, max /
    mean ulp: 4 / 0.96 -> 1 / 0.16 on XLA CPU and 4 / 0.87 -> 1 / 0.16 on XLA GPU (the
    ``expm1`` form on that same range is 3 on GPU but **6** on CPU, which is why the seam does
    not simply move down). float64 keeps XLA's ``tanh`` below its own 1/2 seam: 1.3e-9 relative
    is ~6e6 float64 ulps, so the series is unusable there.

    Args:
        x: Input array of any shape

    Returns:
        tanh(x) clamped strictly inside (-1, 1)
    """
    # 1 - tanh(x) ≈ 2*exp(-2x); require it ≥ eps ⇒ x ≤ 0.5*log(2/eps) is the analytic bound.
    # A Python float, not `jnp.log(2.0 / finfo.eps)`: for bfloat16 `2.0 / finfo.eps` is a NumPy
    # float32 scalar, and the strong float32 clamp promoted the whole bfloat16 computation and result
    # to float32, with or without `jax_enable_x64`. The Python value rounds to the same float32 and
    # float64 constant bit for bit.
    clamp = 0.5 * math.log(2.0 / float(jnp.finfo(x.dtype).eps))
    # This clip is also the sanitised argument the expm1 branch needs. jnp.where evaluates BOTH
    # branches and their gradients, and expm1(2x) overflows to inf for x > 44 (f32) / 355 (f64),
    # where inf/inf = NaN would leak into the *selected* branch's cotangent. Clipping first bounds
    # the branch argument at ±8.32 (f32) / ±18.4 (f64), so expm1(2x) tops out at 1.7e7 / 9.5e15 —
    # finite in both dtypes, for every real input including ±inf.
    x_safe = clamp_to(x, -clamp, clamp)
    seam = _TANH_EXPM1_SEAM_LOW_PRECISION if _is_low_precision(x.dtype) else _TANH_EXPM1_SEAM_FLOAT64
    # Evaluated on |x| with the sign restored via `where`, exactly as `atanh` above: `expm1(2x)`
    # and `expm1(-2x)` are not negatives of each other, so the raw quotient is not an odd function
    # to the last bit. Restoring the sign this way (rather than with `sign(x)*...`, whose
    # product-rule gradient at x == 0 would collapse to 0) makes tanh(-x) == -tanh(x) bitwise for
    # every input, and keeps the gradient at 0 exactly 1 (jnp.abs' VJP at 0 is +1). The two
    # below-the-seam branches are odd on |x| for the same reason: XLA's own tanh is already
    # bitwise odd, and the series' leading factor is abs_x.
    abs_x = jnp.abs(x_safe)
    t = jnp.expm1(2.0 * abs_x)
    if _is_low_precision(x.dtype):
        # Degree-7 odd Maclaurin series, Horner in abs_x**2. Needs no sanitising of its own: on
        # the clipped |x| <= 8.32 the polynomial and its derivative are bounded (~1.5e5 and
        # ~1.3e5), so the branch jnp.where does not select is still finite in value and cotangent.
        x2 = abs_x * abs_x
        below_seam = abs_x * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 - x2 * (17.0 / 315.0))))
    else:
        below_seam = jnp.tanh(abs_x)
    magnitude = jnp.where(abs_x >= seam, t / (t + 2.0), below_seam)
    out = jnp.where(x_safe >= 0, magnitude, -magnitude)
    # Also clamp the output: XLA's float32 tanh reaches exactly 1.0 before the input bound bites.
    max_out = 1.0 - 10.0 * float(jnp.finfo(x.dtype).eps)
    return clamp_to(out, -max_out, max_out)


# ---------------------------------------------------------------------------------------------------
# Smooth even ratios at the origin: f(z)/z as a function of z2 = z**2
# ---------------------------------------------------------------------------------------------------
#
# The origin maps (`expmap_0`, `logmap_0`, `scalar_mul`) scale their argument by a ratio f(z)/z with
# z = √c·‖v‖: tanh(z)/z, artanh(z)/z, sinh(z)/z, arsinh(z)/z, and tan/arctan in the spherical
# chart. Each ratio is an even analytic function of z, hence an analytic function of z2 = c·‖v‖²,
# which is a polynomial in v and c. Spelled f(z)/z with z = √c·max(‖v‖, MIN_NORM), the ratio has
# the right value and first derivative at v = 0, but not the higher derivatives: the floored norm's
# derivative there is 0 instead of the analytic value, and the c-derivative chain runs through
# (1/MIN_NORM)**3 = 1e45, which is inf in float32 and reaches the result as 0·inf = NaN. A
# second-order method with a learnable c (MAML) hits that at every exact-origin input: a
# ReLU-zeroed row, origin padding, a zero-initialised branch.
#
# The functions below take z2 itself. Below the seam |z2| < 1/16 they evaluate the Maclaurin series
# in z2, a polynomial, so every derivative is finite and exact at 0. Above it they evaluate the
# closed form f(z)/z. The series keeps as many terms as the dtype needs for its value, first and
# second derivative to be accurate to eps/4 at the seam (`_series_terms`): 5 (`_sinhc`) to 10 terms
# in float32, 8 to 17 in float64; below the seam all three are within 4 eps of the exact series.
# The seam sits at z = 1/4 because the closed form's own derivatives cancel near 0 (d/dz of
# tanh(z)/z is two O(1/z) terms whose difference is O(z)), so their error grows like eps/z2 in the
# first derivative and eps/z2**2 in the second, about 45 times more for `_sinhc`, whose
# numerator z·cosh(z) - sinh(z) cancels to z³/3. Measured just above the seam (z2 in
# [1/16, 1.02/16], 400 points, against the exact series in longdouble), the closed form is within
# 3 eps in value, 50 to 160 eps in the first derivative and 750 to 2600 eps in the second; `_sinhc`'s
# second derivative is 30000 eps off (3.6e-3 in float32). The same holds in float64 in its own eps.
# The second derivative therefore jumps by up to that much across the seam. Above the seam the
# closed form is the one the origin maps used before the series, so its error is not new.
#
# Both branches are evaluated and one is selected with a double `where`: the series sees 0 where
# the closed form is selected and the closed form sees z = 1 where the series is selected, so
# neither branch forms a 0/0 or an overflowing polynomial whose infinite derivative would meet the
# `where`'s zero cotangent as 0·inf = NaN.
#
# The closed form takes its root z from the optional argument `z` when the caller passes one, else
# from sqrt(|z2|). A caller passes `z` when z2 can overflow while z cannot (a `safe_norm`-based
# root of an unbounded tangent vector), or to keep its existing closed-form spelling. `z` is
# differentiated everywhere, with a zero cotangent below the seam, so its own derivatives must stay
# finite as z → 0: build it from `safe_norm`, or from the sqrt of an argument that cannot be 0
# there, never from the sqrt of a value that can be 0.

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
    with ``U`` the seam, i.e. relative to the derivative's own value at 0. Static: ``eps`` comes from
    the dtype at trace time.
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

    For a caller that computes its own closed-form root ``z``: it sanitises the argument of its
    ``sqrt`` with this mask (``sqrt(where(mask, 1, s))``), so the root's derivative stays finite
    where the series is selected.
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
        # The root of the sanitised argument: `sqrt`'s infinite derivative at 0 is never formed.
        z_far = jnp.sqrt(jnp.abs(jnp.where(near, jnp.ones_like(z2), z2)))
    else:
        z_far = jnp.where(near, jnp.ones_like(z), z)
    return jnp.where(near, series, closed_form(z_far))


@_jit
def _tanhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None, cap: ArrayLike | None = None) -> Float[Array, "..."]:
    """``tanh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    Maclaurin series in ``z2`` below ``z2 = 1/16``, the clamped :func:`tanh` over ``z`` above it.
    The section comment above this function gives the seam, the term counts and the rules for ``z``.

    Args:
        z2: Squared argument, ``z2 ≥ 0``
        z: Optional ``√z2`` for the closed form: an overflow-free root, or a call site's existing
            spelling. Its derivatives must stay finite as ``z → 0``.
        cap: Optional upper bound on ``tanh(z)`` in the closed form, which then returns
            ``min(tanh(z), cap)/z``: the Poincaré ball's radius cap. It must not bind below the seam
            (``tanh(1/4) ≈ 0.245``).

    Returns:
        ``tanh(√z2)/√z2``, 1 at ``z2 = 0``
    """
    if cap is None:
        return _even_ratio("_tanhc", z2, z, lambda z_far: tanh(z_far) / z_far)
    return _even_ratio("_tanhc", z2, z, lambda z_far: cap_at(tanh(z_far), cap) / z_far)


def _tanhc_series(w: Float[Array, "..."]) -> Float[Array, "..."]:
    """The Maclaurin series of :func:`_tanhc` in the **signed** ``w``, without its closed-form branch.

    ``tanh(√w)/√w`` for ``w ≥ 0`` and ``tan(√-w)/√-w`` for ``w < 0``: the two are one entire function of
    ``w`` (``_tanc(w) = _tanhc(-w)``). Same coefficients and term count as :func:`_tanhc`, so it is right to
    ``eps/4`` in value, first and second derivative only for ``|w| < 1/16`` (``_ORIGIN_SERIES_SEAM``); a caller
    that selects it below the seam with a ``where`` feeds it 0 elsewhere. A polynomial: every derivative is
    finite everywhere and exact at 0. Used by the near region of
    :func:`~hyperbolix.manifolds._gyrovector_core._expmap_polar`, whose argument has either sign.
    """
    coeffs = _EVEN_RATIO_COEFFS["_tanhc"][: _series_terms("_tanhc", float(jnp.finfo(w.dtype).eps))]
    return _horner(w, coeffs)


@_jit
def _tanc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``tan(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The spherical counterpart of :func:`_tanhc`: their series are reflections of each other,
    ``_tanc(w) = _tanhc(-w)``, so ``where(c > 0, _tanhc(c·r²), _tanc(-c·r²))`` is smooth across
    ``c = 0``. The closed form caps the ``tan`` argument at ``1e30``, as the κ-stereographic
    ``tan_κ`` does, so an infinite ``z`` stays out of ``tan``; past ``π/2`` it wraps through the
    poles, as the spherical chart requires.

    Args:
        z2: Squared argument, ``z2 ≥ 0``
        z: Optional ``√z2`` for the closed form (see :func:`_tanhc`)

    Returns:
        ``tan(√z2)/√z2``, 1 at ``z2 = 0``
    """
    return _even_ratio("_tanc", z2, z, lambda z_far: jnp.tan(cap_at(z_far, 1e30)) / z_far)


@_jit
def _artanhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``artanh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The closed form is the clamped :func:`atanh`, so ``z ≥ 1`` returns the clamped value, as
    ``atanh(z)/z`` does.

    Args:
        z2: Squared argument, ``0 ≤ z2 < 1``
        z: Optional ``√z2`` for the closed form (see :func:`_tanhc`)

    Returns:
        ``artanh(√z2)/√z2``, 1 at ``z2 = 0``
    """
    return _even_ratio("_artanhc", z2, z, lambda z_far: atanh(z_far) / z_far)


@_jit
def _arctanc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``arctan(z)/z`` as a smooth function of ``z2 = z²``; the reflection of :func:`_artanhc`, ``_arctanc(w) = _artanhc(-w)``.

    Args:
        z2: Squared argument, ``z2 ≥ 0``
        z: Optional ``√z2`` for the closed form (see :func:`_tanhc`)

    Returns:
        ``arctan(√z2)/√z2``, 1 at ``z2 = 0``
    """
    return _even_ratio("_arctanc", z2, z, lambda z_far: jnp.arctan(z_far) / z_far)


@_jit
def _sinhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``sinh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The closed form is the clamped :func:`sinh` (input clip at ``±0.99·log(finfo.max)``). Its
    numerator therefore stays finite, so ``z2 = inf`` returns ``0`` rather than ``inf``: callers
    multiply the ratio by the vector whose norm overflowed, and ``0·inf = NaN`` keeps that loud.

    Args:
        z2: Squared argument, ``z2 ≥ 0``
        z: Optional ``√z2`` for the closed form (see :func:`_tanhc`)

    Returns:
        ``sinh(√z2)/√z2``, 1 at ``z2 = 0``
    """
    return _even_ratio("_sinhc", z2, z, lambda z_far: sinh(z_far) / z_far)


@_jit
def _cosh_sqrt(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``cosh(z)`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    Not a ratio, but the same construction as the ``*c`` ratios above: ``cosh`` is even, so
    ``cosh(√z2) = Σ z2^n/(2n)!`` is analytic in ``z2``. Spelled ``cosh(√z2)``, its derivatives in
    ``z2`` run through ``sqrt``'s infinite ones at 0. The closed form is the clamped :func:`cosh`.

    Args:
        z2: Squared argument, ``z2 ≥ 0``
        z: Optional ``√z2`` for the closed form (see :func:`_tanhc`)

    Returns:
        ``cosh(√z2)``, 1 at ``z2 = 0``
    """
    return _even_ratio("_cosh_sqrt", z2, z, cosh)


@_jit
def _arsinhc(z2: Float[Array, "..."], z: Float[Array, "..."] | None = None) -> Float[Array, "..."]:
    """``arsinh(z)/z`` as a smooth function of ``z2 = z²``, with every derivative finite and exact at 0.

    The closed form is :func:`asinh`, whose derivative does not overflow. A negative ``z2`` with
    ``-1/16 < z2 < 0`` is valid too: the series gives ``arcsin(w)/w`` at ``z2 = -w²``, the same analytic
    function (the closed form would be wrong for ``z2 ≤ -1/16``).

    Args:
        z2: Squared argument, ``z2 ≥ 0``, or ``-1/16 < z2 < 0``
        z: Optional ``√z2`` for the closed form (see :func:`_tanhc`)

    Returns:
        ``arsinh(√z2)/√z2``, 1 at ``z2 = 0``
    """
    return _even_ratio("_arsinhc", z2, z, lambda z_far: asinh(z_far) / z_far)


_RatioFn = Callable[..., Float[Array, "..."]]


def _scalar_mul_ratio(
    r: ArrayLike,
    z_sq: Float[Array, "..."],
    z: Float[Array, "..."],
    *,
    ratio: _RatioFn,
    inverse_ratio: _RatioFn,
    closed_form: Callable[[Float[Array, "..."], Float[Array, "..."]], Float[Array, "..."]],
) -> Float[Array, "..."]:
    """The factor ``(r ⊗ x)/x = F(r·G(z))/z`` of a gyrovector scalar multiplication, smooth at ``x = 0`` and ``r = 0``.

    ``F`` is the model's forward function and ``G`` its inverse (``tanh``/``artanh`` on the
    Poincaré ball, ``sinh``/``arsinh`` for proper velocity, ``tan``/``arctan`` on the sphere), and
    ``z = √c·‖x‖``. With ``ratio(w²) = F(w)/w`` and ``inverse_ratio(z²) = G(z)/z`` the factor is::

        F(r·G(z))/z = r·g·ratio(r²·z²·g²),      g = inverse_ratio(z²)

    a composition of smooth functions of ``r`` and ``z²``. That form is used below the seam in
    ``z²``; above it ``closed_form(r, z)``, the caller's existing ``F(r·G(z))/z`` (its value to rounding).
    ``ratio``'s own closed form takes the root ``|w| = |r|·g·√(z²)`` (the ``sqrt`` sanitised to 1
    wherever ``ratio`` uses its series), not ``√(w²)``, so a large ``|r|`` does not overflow ``w²``
    into a zero factor.

    Args:
        r: Scalar factor, broadcast against ``z_sq``
        z_sq: ``c·‖x‖²``
        z: ``√c·‖x‖`` for ``closed_form``. It is replaced by 1 wherever ``z_sq`` is below the seam, so
            ``closed_form`` never divides by a zero or tiny root there; its own derivatives must stay
            finite as ``z → 0`` (see the section comment above :func:`_tanhc`)
        ratio: Forward ratio ``(w2, w) -> F(w)/w`` (e.g. :func:`_tanhc`)
        inverse_ratio: Inverse ratio ``z2 -> G(z)/z`` (e.g. :func:`_artanhc`)
        closed_form: ``(r, z) -> F(r·G(z))/z``, evaluated on ``z`` only where ``z²`` is past the seam

    Returns:
        ``F(r·G(z))/z``, equal to ``r`` at ``x = 0``
    """
    r = jnp.asarray(r, dtype=z_sq.dtype)
    near = _origin_series_mask(z_sq)
    # The closed form sees z = 1 below the seam: at z = 0 its value is 0/0, and at a tiny z its
    # derivatives (~1/z²) overflow, either of which meets the `where`'s zero cotangent as 0·NaN.
    far = closed_form(r, jnp.where(near, jnp.ones_like(z), z))
    # The composite only ever sees z² below the seam (0 elsewhere), so an overflowed or NaN z² of
    # the closed-form rows cannot reach its derivatives as 0·NaN.
    z_sq_near = jnp.where(near, z_sq, jnp.zeros_like(z_sq))
    g = inverse_ratio(z_sq_near)
    # w² = r·(r·(z²·g²)), not (r·r)·z²·g²: r·r overflows float32 for |r| ≥ 1.8e19, which gave
    # inf·0 = NaN at a z² that underflows to 0 and 0·inf = NaN in the VJP elsewhere. In this order a
    # partial product overflows only where w² itself does, and every VJP factor is r or z²·g².
    w_sq = r * (r * (z_sq_near * (g * g)))
    w_root = jnp.abs(r) * g * jnp.sqrt(jnp.where(_origin_series_mask(w_sq), jnp.ones_like(z_sq), z_sq_near))
    return jnp.where(near, r * g * ratio(w_sq, w_root), far)
