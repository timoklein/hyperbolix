"""Regression tests for the shared gyrovector core (``hyperbolix/manifolds/_gyrovector_core.py``).

From the 2026-12-03 audit:

- **B4**, the Möbius denominator ``1 + 2sc⟨x,y⟩ + c²‖x‖²‖y‖²``. Its old factored form divided both
  operands by their norms floored at ``MIN_NORM = 1e-15``. For an operand whose norm lies strictly
  between 0 and 1e-15 the floor left a spurious term in the gradient (``∂D/∂x`` came back -0.1 for an
  exact -1.0 at ``‖x‖ = 9e-16``), and at an exact zero operand the Hessian was 1e15 for an exact 0.5.
  For ``c > 0`` the denominator is now ``B_x·B_y + c‖x + s·y‖²`` (``B = 1 - c‖·‖²``), a polynomial.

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

from hyperbolix.manifolds import Poincare
from hyperbolix.manifolds import _gyrovector_core as core

_SIGNS = (1, -1)


def _np_dtype(dtype) -> type:
    return np.float32 if jnp.dtype(dtype) == jnp.float32 else np.float64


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
