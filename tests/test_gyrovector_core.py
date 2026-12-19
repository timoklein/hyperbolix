"""Regression tests for the shared gyrovector core (``hyperbolix/manifolds/_gyrovector_core.py``).

Two defects, both from the 2026-12-03 audit:

- **B4**, the Möbius denominator ``1 + 2sc⟨x,y⟩ + c²‖x‖²‖y‖²``. Its old factored form divided both
  operands by their norms floored at ``MIN_NORM = 1e-15``. For an operand whose norm lies strictly
  between 0 and 1e-15 the floor left a spurious term in the gradient (``∂D/∂x`` came back -0.1 for an
  exact -1.0 at ``‖x‖ = 9e-16``), and at an exact zero operand the Hessian was 1e15 for an exact 0.5.
  For ``c > 0`` the denominator is now ``B_x·B_y + c‖x + s·y‖²`` (``B = 1 - c‖·‖²``), a polynomial.
- **B6a**, the ball margin. ``proj`` capped the norm at ``1/√c - eps**0.75``, an absolute margin: in
  float32 it rounded back to ``1/√c`` for ``c ≤ 2e-5`` and fell below the ``atanh`` clip
  ``1 - 10·eps`` for ``c ≤ 0.035``. The cap is now ``(1 - eps**0.75)/√c``, one scaled-radius ceiling
  for every ``c``. Its value is bit-identical at ``c = 1``; its ``c``-derivative at capped points is
  not, since the old cap moved with ``c``.

The oracles never call the library: the literal polynomial and its derivatives in NumPy float64, and
central finite differences of the float64 manifold at the input under test.

Dimension key:
    N: batch of points
    D: manifold dimension
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Klein, Poincare, Stereographic
from hyperbolix.manifolds import _gyrovector_core as core
from hyperbolix.utils.math_utils import MIN_NORM

_SIGNS = (1, -1)


def _np_dtype(dtype) -> type:
    return np.float32 if jnp.dtype(dtype) == jnp.float32 else np.float64


def _margin(dtype) -> float:
    """``eps**0.75`` of the dtype, the relative ball margin, rounded as the library rounds it.

    The power is taken on NumPy's ``finfo(dtype).eps`` scalar, so in float32 it is rounded to float32
    before the conversion to a Python float (6.4155306e-06, not 6.4155305e-06).
    """
    return float(jnp.finfo(dtype).eps ** 0.75)


# ---------------------------------------------------------------------------
# B4: the Möbius denominator at tiny and zero operands
# ---------------------------------------------------------------------------


def _np_denominator(x_D: np.ndarray, y_D: np.ndarray, c: float, sign: int) -> float:
    """The literal polynomial ``1 + 2sc⟨x,y⟩ + c²‖x‖²‖y‖²`` in float64 (the oracle)."""
    return 1.0 + 2.0 * sign * c * float(x_D @ y_D) + c**2 * float(x_D @ x_D) * float(y_D @ y_D)


def _np_fd_grad(f, z_D: np.ndarray, h: float) -> np.ndarray:
    """Central differences of a float64 scalar function. Exact up to rounding for a quadratic."""
    out_D = np.zeros_like(z_D)
    for i in range(z_D.size):
        e_D = np.zeros_like(z_D)
        e_D[i] = h
        out_D[i] = (f(z_D + e_D) - f(z_D - e_D)) / (2.0 * h)
    return out_D


def _np_fd_hessian(f, z_D: np.ndarray, h: float) -> np.ndarray:
    """Central second differences of a float64 scalar function. Exact up to rounding for a quadratic."""
    n = z_D.size
    out_DD = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            e_i = np.zeros(n)
            e_j = np.zeros(n)
            e_i[i] = h
            e_j[j] = h
            out_DD[i, j] = (f(z_D + e_i + e_j) - f(z_D + e_i - e_j) - f(z_D - e_i + e_j) + f(z_D - e_i - e_j)) / (4 * h * h)
    return out_DD


@pytest.mark.parametrize("sign", _SIGNS)
@pytest.mark.parametrize("x_norm", [0.0, 1e-16, 5e-16, 9e-16])
def test_mobius_denominator_gradient_at_tiny_operand(dtype, sign: int, x_norm: float) -> None:
    """``∂D/∂x`` and ``∂D/∂y`` at an operand of norm 0 to 9e-16 match central differences (B4).

    Before the closed form, the ``MIN_NORM`` floor on ``‖x‖`` left the term ``(c·r_y/MIN_NORM)‖x‖²``
    in ``D``, whose gradient ``2c·r_y·x/MIN_NORM`` is O(1) here: at ``‖x‖ = 9e-16`` the gradient was
    -0.1 where the exact value is -1.0 (sign +1), in both dtypes. The exact zero was already right.
    """
    c = 1.0
    np_dtype = _np_dtype(dtype)
    x_D = np.array([x_norm, 0.0, 0.0], dtype=np_dtype)
    y_D = np.array([-0.5, 0.3, 0.1], dtype=np_dtype)
    x64_D, y64_D = x_D.astype(np.float64), y_D.astype(np.float64)

    grad_x_D, grad_y_D = jax.grad(core._mobius_denominator, argnums=(0, 1))(
        jnp.asarray(x_D), jnp.asarray(y_D), jnp.asarray(c, dtype=dtype), sign
    )
    fd_x_D = _np_fd_grad(lambda z: _np_denominator(z, y64_D, c, sign), x64_D, h=1e-3)
    fd_y_D = _np_fd_grad(lambda z: _np_denominator(x64_D, z, c, sign), y64_D, h=1e-3)

    tol = 2e-6 if dtype == jnp.float32 else 1e-11
    np.testing.assert_allclose(np.asarray(grad_x_D, np.float64), fd_x_D, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(grad_y_D, np.float64), fd_y_D, rtol=tol, atol=tol)


@pytest.mark.parametrize("sign", _SIGNS)
@pytest.mark.parametrize("where", ["origin", "tiny", "coincident"])
def test_mobius_denominator_second_derivatives(dtype, sign: int, where: str) -> None:
    """The Hessian in ``(x, y)`` and the mixed ``∂²D/∂c∂x`` match central differences (B4).

    ``origin``: ``x = 0`` exactly, where the old floor put 1e15 on the Hessian's diagonal (the exact
    value is ``2c²‖y‖² = 0.7``). ``tiny``: ``‖x‖ = 5e-16``. ``coincident``: the pair the denominator is
    smallest at for this sign, ``y = x`` (sign -1) or ``y = -x`` (sign +1), at scaled radius 1.1.
    """
    c = 1.0
    np_dtype = _np_dtype(dtype)
    y_D = np.array([-0.5, 0.3, 0.1], dtype=np_dtype)
    if where == "origin":
        x_D = np.zeros(3, dtype=np_dtype)
    elif where == "tiny":
        x_D = np.array([5e-16, 0.0, 0.0], dtype=np_dtype)
    else:
        x_D = (-sign * y_D).astype(np_dtype)
    xy64_D = np.concatenate([x_D, y_D]).astype(np.float64)

    def denom_xy(xy_D, c_val):
        return core._mobius_denominator(xy_D[:3], xy_D[3:], c_val, sign)

    c_arr = jnp.asarray(c, dtype=dtype)
    hess_DD = jax.hessian(denom_xy)(jnp.asarray(np.concatenate([x_D, y_D])), c_arr)
    fd_hess_DD = _np_fd_hessian(lambda z: _np_denominator(z[:3], z[3:], c, sign), xy64_D, h=1e-3)

    mixed_D = jax.jacfwd(jax.grad(denom_xy, argnums=0), argnums=1)(jnp.asarray(np.concatenate([x_D, y_D])), c_arr)
    h_c = 1e-3
    fd_mixed_D = (
        _np_fd_grad(lambda z: _np_denominator(z[:3], z[3:], c + h_c, sign), xy64_D, h=1e-3)
        - _np_fd_grad(lambda z: _np_denominator(z[:3], z[3:], c - h_c, sign), xy64_D, h=1e-3)
    ) / (2 * h_c)

    tol = 2e-5 if dtype == jnp.float32 else 1e-8
    assert bool(jnp.all(jnp.isfinite(hess_DD))) and bool(jnp.all(jnp.isfinite(mixed_D)))
    np.testing.assert_allclose(np.asarray(hess_DD, np.float64), fd_hess_DD, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(mixed_D, np.float64), fd_mixed_D, rtol=tol, atol=tol)


@pytest.mark.parametrize("x_D", [[9e-16, 0.0], [5e-16, 3e-16], [0.0, 0.0]])
def test_poincare_logmap_jacobian_in_tiny_base_point(dtype, x_D) -> None:
    """``jacrev(Poincare.logmap)`` in a base point of norm below 1e-15 matches float64 differences (B4).

    The audit's repro: ``y = (-0.5, 0)``, ``x = (9e-16, 0)``, ``c = 1``. The Jacobian's first entry was
    -0.753 where the exact value is -1.0 (both dtypes), through the denominator's floored norms.
    """
    c = 1.0
    manifold = Poincare(dtype=dtype)
    ref = Poincare(dtype=jnp.float64)
    y_D = jnp.asarray([-0.5, 0.0], dtype=dtype)
    x0_D = jnp.asarray(x_D, dtype=dtype)

    jac_DD = jax.jacrev(lambda x: manifold.logmap(y_D, x, c))(x0_D)

    x64_D = np.asarray(x0_D, np.float64)
    y64_D = jnp.asarray(np.asarray(y_D, np.float64))
    h = 1e-6
    fd_DD = np.zeros((2, 2))
    for j in range(2):
        e_D = np.zeros(2)
        e_D[j] = h
        plus = np.asarray(ref.logmap(y64_D, jnp.asarray(x64_D + e_D), c))
        minus = np.asarray(ref.logmap(y64_D, jnp.asarray(x64_D - e_D), c))
        fd_DD[:, j] = (plus - minus) / (2 * h)

    tol = 2e-6 if dtype == jnp.float32 else 1e-8
    np.testing.assert_allclose(np.asarray(jac_DD, np.float64), fd_DD, rtol=tol, atol=tol)


def test_poincare_addition_hessian_at_zero_operand(dtype) -> None:
    """The Hessian of ``x ⊕ y`` in ``y`` at ``y = 0`` matches float64 second differences (B4).

    The guide recorded this one as wrong by up to 6e14 (``‖x‖ = 0.5``, ``c = 1``, both dtypes) where the
    true entries are of order 1.
    """
    c = 1.0
    manifold = Poincare(dtype=dtype)
    ref = Poincare(dtype=jnp.float64)
    x_D = jnp.asarray([0.3, -0.4], dtype=dtype)
    zero_D = jnp.zeros(2, dtype=dtype)

    hess_KDD = jax.hessian(lambda y: manifold.addition(x_D, y, c))(zero_D)

    x64_D = jnp.asarray(np.asarray(x_D, np.float64))
    fd_KDD = np.zeros((2, 2, 2))
    for k in range(2):
        fd_KDD[k] = _np_fd_hessian(lambda z, k=k: float(ref.addition(x64_D, jnp.asarray(z), c)[k]), np.zeros(2), h=1e-4)

    tol = 1e-4 if dtype == jnp.float32 else 1e-7
    assert bool(jnp.all(jnp.isfinite(hess_KDD)))
    np.testing.assert_allclose(np.asarray(hess_KDD, np.float64), fd_KDD, rtol=tol, atol=tol)


@pytest.mark.parametrize("sign", _SIGNS)
def test_mobius_denominator_positive_c_path_matches_the_signed_dispatch(dtype, sign: int) -> None:
    """``positive_c=True`` (Poincaré's static path) returns the ``where`` dispatch's bits for ``c > 0``.

    Values and gradients in ``(x, y, c)``, bitwise, on random pairs out to scaled radius 12 and at the
    origin. The static path only drops the ``c ≤ 0`` branch the ``where`` discards.
    """
    rng = np.random.default_rng(8)
    dirs_ND = rng.normal(size=(64, 5))
    dirs_ND /= np.linalg.norm(dirs_ND, axis=1, keepdims=True)
    c = 0.4
    radii_N1 = np.tanh(rng.uniform(0, 6, size=(64, 1))) / math.sqrt(c)
    x_ND = jnp.asarray(dirs_ND * radii_N1, dtype=dtype).at[0].set(0.0)
    y_ND = jnp.asarray(np.roll(dirs_ND, 1, axis=0) * radii_N1[::-1], dtype=dtype)
    c_arr = jnp.asarray(c, dtype=dtype)

    def both(positive_c):
        def f(x_D, y_D, c_val):
            return core._mobius_denominator(x_D, y_D, c_val, sign, positive_c=positive_c)

        value_N = jax.vmap(f, in_axes=(0, 0, None))(x_ND, y_ND, c_arr)
        grads = jax.vmap(jax.grad(f, argnums=(0, 1, 2)), in_axes=(0, 0, None))(x_ND, y_ND, c_arr)
        return [value_N, *grads]

    for static, dispatched in zip(both(True), both(False), strict=True):
        assert np.asarray(static).tobytes() == np.asarray(dispatched).tobytes()


@pytest.mark.parametrize("a", [2.0, 6.0, 10.0, 12.0])
@pytest.mark.parametrize("sign", _SIGNS)
def test_mobius_denominator_float32_accuracy_near_its_minimum(sign: int, a: float) -> None:
    """Float32 against float64 where the denominator is smallest, up to the float32 ceiling.

    The pairs are both at scaled radius ``a`` and 1e-3 to 1 nat from the configuration that minimizes
    ``D`` for this sign (``y`` near ``x`` for sign -1, near ``-x`` for sign +1). There
    ``D ≈ B_x·B_y + c‖x + s·y‖²`` is ``O(B²)`` while the literal terms are ``O(1)``; the reference is
    the float64 factored form of the float32-stored inputs, a formula independent of the closed form.
    The bound is the chart floor: ``B`` itself is stored to absolute ``eps``, so ``D`` carries a
    relative error of a few ``eps/B``.
    """
    c = 1.0
    rng = np.random.default_rng(1234)
    eps = float(np.finfo(np.float32).eps)
    radius = math.tanh(a / 2.0) / math.sqrt(c)
    worst = 0.0
    for delta in (1e-3, 1e-2, 1e-1, 1.0):
        for _ in range(16):
            u_D = rng.normal(size=8)
            u_D /= np.linalg.norm(u_D)
            w_D = rng.normal(size=8)
            w_D -= (w_D @ u_D) * u_D
            w_D /= np.linalg.norm(w_D)
            # Rotate by an angle that moves the point about `delta` nats at radius `a`.
            theta = delta / math.sinh(a)
            v_D = math.cos(theta) * u_D + math.sin(theta) * w_D
            x32_D = (radius * u_D).astype(np.float32)
            y32_D = (-sign * radius * v_D).astype(np.float32)
            d32 = float(core._mobius_denominator(jnp.asarray(x32_D), jnp.asarray(y32_D), jnp.float32(c), sign))
            x_D, y_D = x32_D.astype(np.float64), y32_D.astype(np.float64)
            r_x, r_y = np.linalg.norm(x_D), np.linalg.norm(y_D)
            t = c * r_x * r_y
            ref = (1 - t) ** 2 + t * np.sum((x_D / r_x + sign * y_D / r_y) ** 2)
            b_min = 1.0 - c * max(x_D @ x_D, y_D @ y_D)
            worst = max(worst, abs(d32 - ref) / ref / (eps / b_min))
    assert worst <= 8.0, f"a={a}, sign={sign}: worst error {worst:.2f} eps/B"


# ---------------------------------------------------------------------------
# B6a: the curvature-relative ball margin
# ---------------------------------------------------------------------------


def _far_points(dtype, c: float, n: int = 16, dim: int = 4) -> jnp.ndarray:
    """``n`` points 1.5x to 1e3x outside the ball of curvature ``c``, random directions."""
    rng = np.random.default_rng(77)
    dirs_ND = rng.normal(size=(n, dim))
    dirs_ND /= np.linalg.norm(dirs_ND, axis=1, keepdims=True)
    scales_N1 = np.geomspace(1.5, 1e3, n)[:, None] / math.sqrt(c)
    return jnp.asarray((dirs_ND * scales_N1).astype(_np_dtype(dtype)))


@pytest.mark.parametrize("c", [1e-6, 1e-5, 1e-3, 0.01, 0.03])
def test_poincare_capped_point_at_small_curvature_matches_float64(c: float) -> None:
    """A float32 point capped at small ``c`` keeps its margin, and reads the same in float64 (B6a).

    The stored float32 point, its curvature rounded to float32, is evaluated again in float64: the gap
    ``1 - c‖x‖²`` must keep at least half the margin ``2m - m²`` (``m = eps**0.75``), and ``dist_0`` and
    its gradient must agree with float64. With the absolute margin the cap rounded onto the boundary
    for ``c ≤ 2e-5`` (gap ≤ 0, float64 ``dist_0`` infinite or NaN), and for ``c ≤ 0.035`` the float32
    ``dist_0`` stopped at the ``atanh`` clip (``2·atanh(1 - 10·eps) = 14.33``) while the stored point
    lies farther out (16.5 at ``c = 1e-3``), with gradient relative error 1.0.

    The tolerances are the chart's own floor, the same at ``c = 1``: the float32 gap ``≈ 2m`` is
    stored to a few ``eps``, i.e. to about 1 %, which moves ``a = √c·dist_0`` by about 0.01 and the
    gradient by about 1 % (measured, 64 points per ``c`` from 1e-6 to 100: at most 0.019 and 1.9e-2;
    ``logs/2026-12-03_gemini-audit/1d-gyro-core/probe_b6a_capped_new.out``).
    """
    p32, p64 = Poincare(dtype=jnp.float32), Poincare(dtype=jnp.float64)
    c32 = float(np.float32(c))
    x32_ND = jax.vmap(p32.proj, in_axes=(0, None))(_far_points(jnp.float32, c), c)
    x64_ND = jnp.asarray(np.asarray(x32_ND, np.float64))
    m = _margin(jnp.float32)

    gap_N = 1.0 - c32 * np.sum(np.asarray(x64_ND) ** 2, axis=1)
    assert gap_N.min() >= 0.5 * (2 * m - m * m), f"c={c}: smallest gap {gap_N.min():.3e}"

    d32_N = np.asarray(jax.vmap(p32.dist_0, in_axes=(0, None))(x32_ND, c), np.float64)
    d64_N = np.asarray(jax.vmap(p64.dist_0, in_axes=(0, None))(x64_ND, c32))
    np.testing.assert_allclose(math.sqrt(c) * d32_N, math.sqrt(c) * d64_N, rtol=0, atol=4e-2)

    g32_ND = np.asarray(jax.vmap(jax.grad(p32.dist_0), in_axes=(0, None))(x32_ND, c), np.float64)
    g64_ND = np.asarray(jax.vmap(jax.grad(p64.dist_0), in_axes=(0, None))(x64_ND, c32))
    rel_N = np.linalg.norm(g32_ND - g64_ND, axis=1) / np.linalg.norm(g64_ND, axis=1)
    assert rel_N.max() <= 4e-2, f"c={c}: gradient relative error {rel_N.max():.3e}"


@pytest.mark.parametrize("c", [1e-3, 0.1, 1.0, 10.0, 100.0])
def test_poincare_and_klein_ceiling_is_one_scaled_radius_for_every_curvature(dtype, c: float) -> None:
    """``√c·dist_0`` of a capped point is ``2·atanh(1 - m)`` (Poincaré) and ``atanh(1 - m)`` (Klein) at every ``c``.

    12.65 / 27.73 (float32 / float64) on the Poincaré ball, 6.32 / 13.86 in Klein. With the absolute
    margin it moved with ``c`` as ``-ln√c``: 13.80 at ``c = 0.1``, 10.35 at ``c = 100``, and 14.33 (the
    float32 ``atanh`` clip) at ``c = 1e-3``. Tolerance: the stored point's rounding moves the gap
    ``≈ 2m`` by a few ``eps``, which is 1e-2 in float32 and 1e-4 in float64 on ``a``.
    """
    m = _margin(dtype)
    tol = 5e-2 if dtype == jnp.float32 else 1e-3
    far_ND = _far_points(dtype, c)
    for manifold, expected in ((Poincare(dtype=dtype), 2 * math.atanh(1 - m)), (Klein(dtype=dtype), math.atanh(1 - m))):
        capped_ND = jax.vmap(manifold.proj, in_axes=(0, None))(far_ND, c)
        a_N = math.sqrt(c) * np.asarray(jax.vmap(manifold.dist_0, in_axes=(0, None))(capped_ND, c), np.float64)
        np.testing.assert_allclose(a_N, expected, rtol=0, atol=tol, err_msg=f"{type(manifold).__name__}, c={c}")


@pytest.mark.parametrize("c_kind", ["array", "python"])
def test_margin_helpers_bit_identical_at_unit_curvature(dtype, c_kind: str) -> None:
    """At ``c = 1`` the relative cap and its gap equal the old absolute expressions bit for bit.

    Values only: their ``c``-derivatives differ (``test_capped_point_curvature_gradient``).

    The old spellings, ``1/√c - m`` and ``2√c·m - c·m²``, are restated literally; the comparison is
    bitwise, for ``c`` given as a manifold-dtype array (what every public method passes) and as a
    Python float (what the private functions accept).
    """
    x_D = jnp.zeros(3, dtype=dtype)
    m = _margin(dtype)
    c = jnp.asarray(1.0, dtype=dtype) if c_kind == "array" else 1.0
    sqrt_abs_c = jnp.sqrt(jnp.maximum(jnp.abs(jnp.asarray(c)), MIN_NORM))
    old_max_norm = jnp.where(jnp.asarray(c) > 0, (1.0 / sqrt_abs_c) - m, jnp.asarray(1e15, dtype=dtype))
    old_floor = 2.0 * sqrt_abs_c * m - jnp.abs(jnp.asarray(c)) * m**2
    new_max_norm = core._max_norm(x_D, c)
    new_floor = core._boundary_floor(x_D, c)
    assert new_max_norm.dtype == old_max_norm.dtype and new_floor.dtype == old_floor.dtype
    assert np.asarray(new_max_norm).tobytes() == np.asarray(old_max_norm).tobytes()
    assert np.asarray(new_floor).tobytes() == np.asarray(old_floor).tobytes()


@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
def test_capped_point_curvature_gradient(dtype, c: float) -> None:
    """``d/dc`` of ``dist_0(proj(x, c), c)`` at a capped point is ``-atanh(1 - m)/c**1.5`` (Poincaré).

    The relative cap holds every capped point at ``√c‖x‖ = 1 - m``, so ``√c·dist_0`` is the constant
    ``2·atanh(1 - m)`` and the ``c``-derivative is ``-atanh(1 - m)/c**1.5`` (Klein: half of it). At
    ``c = 1`` the value is unchanged from the absolute margin but this derivative is not: the old cap
    ``√c‖x‖ = 1 - √c·m`` moved with ``c`` and added ``-1/(2c**1.5)``, -14.363 for -13.863 in float64.

    Oracles: the closed form, and in float64 central differences of the float64 manifold. The step
    ``h = 1e-2·c`` keeps the rounding of ``1 - m`` (``eps/m`` relative in ``atanh'``) below 1e-3 of the
    derivative. The AD chain cancels ``d(√c)/dc·‖x‖`` against ``√c·d‖x‖/dc`` under
    ``atanh' ≈ 1/(2m)``, so it carries a relative error of order ``eps/m``: up to 1e-2 in float32 and
    7e-6 in float64. The old derivative was off by ``1/(2·atanh(1 - m))``: 7.9 % / 3.6 %.
    """
    m = _margin(dtype)
    far_ND = _far_points(dtype, c, n=4)
    for manifold, half in ((Poincare(dtype=dtype), 1.0), (Klein(dtype=dtype), 0.5)):
        manifold_64 = type(manifold)(dtype=jnp.float64)

        def dist_0_capped(x_D, c_, manifold=manifold):
            return manifold.dist_0(manifold.proj(x_D, c_), c_)

        grad_N = np.asarray(jax.vmap(jax.grad(dist_0_capped, argnums=1), in_axes=(0, None))(far_ND, jnp.asarray(c, dtype)))
        expected = -half * math.atanh(1 - m) / c**1.5
        rtol = 2e-2 if dtype == jnp.float32 else 1e-4
        np.testing.assert_allclose(grad_N, expected, rtol=rtol, err_msg=f"{type(manifold).__name__}, c={c}")
        if dtype == jnp.float64:

            def fd(x_D, manifold_64=manifold_64, h=1e-2 * c):
                f = lambda c_: manifold_64.dist_0(manifold_64.proj(x_D, c_), c_)  # noqa: E731
                return (f(c + h) - f(c - h)) / (2 * h)

            fd_N = np.asarray(jax.vmap(fd)(far_ND))
            np.testing.assert_allclose(grad_N, fd_N, rtol=1e-3, err_msg=f"{type(manifold).__name__}, c={c}: vs central FD")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [1e-20, 1e-16])
def test_proj_cap_at_curvature_below_min_norm(dtype, c: float) -> None:
    """For ``0 < c < 1e-15`` the cap is still ``(1 - eps**0.75)/√c``, as at every other ``c``.

    A learned curvature reaches this range when ``Stereographic``'s sign crosses 0. A point at scaled radius 0.01
    (``√c‖x‖ = tanh(0.005)``) is inside the ball and ``proj`` returns it unchanged; a point at ``√c‖x‖ = 2`` lands
    on the cap. Oracle: the closed form. Fails on 2.1.0, which floored ``c`` at ``MIN_NORM`` inside the root and
    so put the cap at ``(1 - eps**0.75)/√MIN_NORM = 3.2e7`` for every such ``c``: at ``c = 1e-20`` the point at
    scaled radius 0.01 (norm 5e7) came back at norm 3.2e7.
    """
    m = _margin(dtype)
    g_D = np.array([0.48, -0.6, 0.64])
    sqrt_c = math.sqrt(float(np.asarray(c, dtype=_np_dtype(dtype))))
    inside_D = jnp.asarray(math.tanh(0.005) / sqrt_c * g_D, dtype)
    outside_D = jnp.asarray(2.0 / sqrt_c * g_D, dtype)
    for manifold in (Poincare(dtype=dtype), Stereographic(dtype=dtype)):
        name = type(manifold).__name__
        np.testing.assert_array_equal(np.asarray(manifold.proj(inside_D, c)), np.asarray(inside_D), err_msg=name)
        capped = float(jnp.linalg.norm(manifold.proj(outside_D, c).astype(jnp.float64))) * sqrt_c
        assert capped == pytest.approx(1.0 - m, rel=4 * float(jnp.finfo(dtype).eps)), name


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_conformal_factor_and_denominator_past_the_cap_are_exact(dtype) -> None:
    """A point past ``proj``'s cap but inside the ball gets its exact ``λ`` and Möbius denominator; one outside the
    ball gets a negative ``λ``, not a finite positive one.

    ``proj`` never stores such a point; it reaches the core when a learnable ``c`` grows under a stored point. Here
    ``1 - c‖x‖²`` is a quarter of the smallest gap a projected point has. Oracle: the closed forms in float64 on the
    same stored point, ``λ = 2/(1 - c‖x‖²)``, ``∂λ/∂x = 4c·x/(1 - c‖x‖²)²``, and ``D(x, -x) = (1 - c‖x‖²)²``. The
    float32 tolerance is ``eps`` over that gap, about 4 %. Fails on 2.1.0, which floored the gap at half the
    projected minimum: ``λ`` came out at about half its value with a zero radial derivative, and ``D`` was floored too.
    """
    c = 1.0
    g_D = np.array([0.48, -0.6, 0.64])
    gap = 0.25 * (2.0 * _margin(dtype) - _margin(dtype) ** 2)
    x_D = jnp.asarray(math.sqrt(1.0 - gap) * g_D, dtype)
    x64 = np.asarray(x_D, np.float64)
    gap64 = 1.0 - c * float(x64 @ x64)
    rtol = 0.1 if dtype == jnp.float32 else 1e-6
    lam = float(core._conformal_factor(x_D, c))
    assert lam == pytest.approx(2.0 / gap64, rel=rtol)
    grad = np.asarray(jax.grad(core._conformal_factor)(x_D, c), np.float64)
    np.testing.assert_allclose(grad, 4.0 * c * x64 / gap64**2, rtol=2 * rtol)
    lam_batch = np.asarray(core._conformal_factor_batch(jnp.stack([x_D, x_D]), c), np.float64)
    np.testing.assert_allclose(lam_batch, 2.0 / gap64, rtol=rtol)
    denom = float(core._mobius_denominator(x_D, -x_D, c, sign=1, positive_c=True))
    assert denom == pytest.approx(gap64**2, rel=2 * rtol)
    assert float(core._conformal_factor(jnp.asarray(1.2 * g_D, dtype), c)) < 0.0
