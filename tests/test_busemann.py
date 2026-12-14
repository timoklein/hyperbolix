"""Tests for the closed-form Busemann function on the Hyperboloid and Poincaré models.

The Busemann function ``B^v(x)`` (Chen et al. 2026, Eqs. 3/4) is a point-to-horosphere
coordinate. Correctness anchors used here:

- ``B^v(origin) = 0`` for unit ``v`` (both models).
- Cross-model isometry consistency: ``B`` is intrinsic, so the Poincaré and Lorentz formulas
  agree under ``poincare_to_hyperboloid`` (to machine precision).
- Busemann definition along the ideal ray: ``B^v(gamma(t)) = -t`` for the unit-speed geodesic ray
  gamma from the origin toward the ideal point ``v`` — pins the sign and the curvature scaling.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Hyperboloid, Poincare
from hyperbolix.manifolds import isometry_mappings as iso
from hyperbolix.utils.math_utils import safe_norm, safe_normalize

# The Busemann identities below are algebraic and hold pointwise, and each item already
# checks them on many (point, direction) pairs — so the seed axis buys nothing and is folded
# into the bodies (extra draws) instead of parametrized. ``dim`` enters only as a summation
# length (no dim-dependent branch); {2, 10} keeps the degenerate-ball edge and a wide case.
# The ``c`` axis IS load-bearing: dropping the 1/√c factor from the Poincaré Busemann fails
# the ray and cross-model tests at c ∈ {0.3, 2.5} and is a no-op at c = 1.0.
SEED = 10
DIMS = [2, 10]
ALL_DIMS = [2, 5, 10]
CURVATURES = [0.3, 1.0, 2.5]


def _tol(dtype: jnp.dtype) -> tuple[float, float]:
    return (4e-3, 4e-3) if dtype == jnp.float32 else (1e-7, 1e-7)


def _unit_dirs(rng: np.random.Generator, n: int, dim: int, dtype) -> jnp.ndarray:
    np_dtype = np.dtype(dtype)
    v = rng.normal(size=(n, dim)).astype(np_dtype)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return jnp.asarray(v, dtype=dtype)


def _ball_points(rng: np.random.Generator, n: int, dim: int, c: float, dtype) -> jnp.ndarray:
    """Random points strictly inside the Poincaré ball of radius 1/√c."""
    np_dtype = np.dtype(dtype)
    dirs = rng.normal(size=(n, dim)).astype(np_dtype)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    radii = rng.random((n, 1)).astype(np_dtype) ** (1.0 / dim) * (0.9 / np.sqrt(c))
    return jnp.asarray(dirs * radii, dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [1.0, 2.5])
def test_busemann_origin_is_zero(dtype, c):
    """B^v(origin) = 0 for unit v, both models.

    ``log(‖v‖²/1)/√c = 0`` and ``log(√c·(1/√c))/√c = 0`` are identically zero for every ``c``
    and every ``dim``, so the dims are looped in-body and only two curvatures are kept — this
    anchor cannot discriminate on either axis (verified: the ``1/√c`` mutation passes it 18/18).
    """
    atol, _ = _tol(dtype)
    H, P = Hyperboloid(dtype=dtype), Poincare(dtype=dtype)
    rng = np.random.default_rng(0)

    for dim in ALL_DIMS:
        v = _unit_dirs(rng, 4, dim, dtype)
        oH = H.origin(c, dim=dim + 1)
        oP = jnp.zeros(dim, dtype=dtype)
        bH = jax.vmap(H.busemann, in_axes=(None, 0, None))(oH, v, c)
        bP = jax.vmap(P.busemann, in_axes=(None, 0, None))(oP, v, c)
        assert jnp.allclose(bH, 0.0, atol=atol)
        assert jnp.allclose(bP, 0.0, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("dim", DIMS)
def test_busemann_cross_model_consistency(dtype, c, dim):
    """Poincaré and Lorentz Busemann agree under the stereographic isometry (intrinsic quantity)."""
    atol, rtol = _tol(dtype)
    H, P = Hyperboloid(dtype=dtype), Poincare(dtype=dtype)
    rng = np.random.default_rng(SEED)

    xP = jax.vmap(P.proj, in_axes=(0, None))(_ball_points(rng, 16, dim, c, dtype), c)
    xL = jax.vmap(iso.poincare_to_hyperboloid, in_axes=(0, None))(xP, c)
    v = _unit_dirs(rng, 6, dim, dtype)

    bP = jax.vmap(jax.vmap(P.busemann, in_axes=(None, 0, None)), in_axes=(0, None, None))(xP, v, c)
    bL = jax.vmap(jax.vmap(H.busemann, in_axes=(None, 0, None)), in_axes=(0, None, None))(xL, v, c)
    assert jnp.allclose(bP, bL, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("dim", DIMS)
def test_busemann_along_ideal_ray(dtype, c, dim):
    """B^v(gamma) = -d_0(gamma) along the geodesic ray from the origin toward the ideal point v.

    This is the coordinate-free Busemann identity (the ray toward v is the steepest descent of
    B^v, and B^v(origin) = 0), so it holds without assuming either model's exp-map is unit-speed.

    The old ``seed`` axis drew exactly one direction per item; the three directions are drawn
    in-body and vmapped over instead, which keeps the same coverage in one item.
    """
    # f32 Busemann drifts at large geodesic distance; keep the ray length modest.
    atol = 5e-3 if dtype == jnp.float32 else 1e-6
    H, P = Hyperboloid(dtype=dtype), Poincare(dtype=dtype)
    rng = np.random.default_rng(SEED)
    v_MD = _unit_dirs(rng, 3, dim, dtype)  # M ideal directions
    ss = jnp.asarray(np.linspace(0.0, 1.5, 7), dtype=dtype)  # S ray parameters

    # Lorentz ray toward v: expmap_0 of the spatial tangent [0, v] scaled by s.
    tangentL_MA = H.embed_spatial_0(v_MD)
    ptsL_MSA = jax.vmap(lambda t_A: jax.vmap(lambda s: H.expmap_0(s * t_A, c))(ss))(tangentL_MA)
    bL = jax.vmap(jax.vmap(H.busemann, in_axes=(0, None, None)), in_axes=(0, 0, None))(ptsL_MSA, v_MD, c)
    dL = jax.vmap(jax.vmap(H.dist_0, in_axes=(0, None)), in_axes=(0, None))(ptsL_MSA, c)
    assert jnp.allclose(bL, -dL, atol=atol)

    # Poincaré ray toward v: expmap_0 of the tangent v scaled by s.
    ptsP_MSD = jax.vmap(lambda v_D: jax.vmap(lambda s: P.expmap_0(s * v_D, c))(ss))(v_MD)
    bP = jax.vmap(jax.vmap(P.busemann, in_axes=(0, None, None)), in_axes=(0, 0, None))(ptsP_MSD, v_MD, c)
    dP = jax.vmap(jax.vmap(P.dist_0, in_axes=(0, None)), in_axes=(0, None))(ptsP_MSD, c)
    assert jnp.allclose(bP, -dP, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("manifold_cls, is_lorentz", [(Hyperboloid, True), (Poincare, False)])
def test_busemann_jit_vmap_finite_dtype(dtype, manifold_cls, is_lorentz):
    """busemann is jittable, vmappable, finite, and preserves the manifold dtype."""
    c = 1.0
    M = manifold_cls(dtype=dtype)
    rng = np.random.default_rng(0)
    dim = 5
    v = _unit_dirs(rng, 3, dim, dtype)

    xP = jax.vmap(Poincare(dtype=dtype).proj, in_axes=(0, None))(_ball_points(rng, 8, dim, c, dtype), c)
    x = jax.vmap(iso.poincare_to_hyperboloid, in_axes=(0, None))(xP, c) if is_lorentz else xP

    double_vmap = jax.vmap(jax.vmap(M.busemann, in_axes=(None, 0, None)), in_axes=(0, None, None))
    b = jax.jit(double_vmap)(x, v, c)
    assert b.shape == (x.shape[0], v.shape[0])
    assert jnp.isfinite(b).all()
    assert b.dtype == dtype

    # jit must reproduce eager to machine precision — without this the assertions above are
    # the eager sibling's assertions re-run, and a jit-only divergence would be invisible.
    # (Not bit-exact: XLA fuses the log/dot chain differently from the eager path, which
    # moves the Poincaré result by a few ULP.)
    ulps = 10.0 * float(jnp.finfo(dtype).eps)
    assert jnp.allclose(b, double_vmap(x, v, c), atol=ulps, rtol=ulps)

    # Gradient w.r.t. the input point is finite.
    g = jax.grad(lambda xi: M.busemann(xi, v[0], c))(x[0])
    assert jnp.isfinite(g).all()


# ---------------------------------------------------------------------------
# The log argument at large radius, on the direction the horosphere is most confident about
# (bb0a170).
#
# ``x₀ - ⟨x_s, v⟩`` is O(e^{-a}) for the aligned direction and a difference of two O(sinh a)
# numbers if written literally, so float32 loses it entirely from a ≈ 8 — and the old spelling
# then saturated on a ``MIN_NORM`` floor, returning log(1e-15)/√c with an exactly zero gradient
# for exactly the points a Busemann layer is most certain about. It is now the sum of positives
# ``1/(c(x₀ + r)) + r‖x̂ - v‖²/2``.
# ---------------------------------------------------------------------------

_LD = np.longdouble
"""x86 80-bit extended: eps 1.1e-19, three decimal digits below float64."""


def _busemann_longdouble(x_A: jnp.ndarray, v_D: jnp.ndarray, c: float) -> float:
    """``log(√c·(1/(c(x₀ + r)) + r‖x̂ - v‖²/2))/√c`` from the STORED coordinates, in longdouble."""
    x_s = np.asarray(np.asarray(x_A, dtype=np.float64)[1:], dtype=_LD)
    v = np.asarray(np.asarray(v_D, dtype=np.float64), dtype=_LD)
    c_ld, sqrt_c = _LD(c), np.sqrt(_LD(c))
    r = np.sqrt(np.dot(x_s, x_s))
    x0 = np.sqrt(_LD(1.0) / c_ld + np.dot(x_s, x_s))
    chord = x_s / r - v
    arg = _LD(1.0) / (c_ld * (x0 + r)) + _LD(0.5) * r * np.dot(chord, chord)
    return float(np.log(sqrt_c * arg) / sqrt_c)


@pytest.mark.parametrize("angle", [0.0, 1e-3], ids=["aligned", "1e-3rad"])
def test_busemann_is_float32_accurate_at_radius_10_toward_its_own_ideal_point(angle: float):
    """``B^v(x)`` within 1e-5 relative of a longdouble reference at ``√c·d₀ = 10``, c = 1.

    The aligned direction is the hard case: ``x₀ - ⟨x_s, v⟩`` is then 1/(c(x₀ + r)) ≈ 4.5e-5 while
    both of its terms are 1.1e4, so the literal difference has no bits left. Measured relative
    error: 1.9e-7 (aligned) and 4.5e-8 (1e-3 rad off), i.e. 50-220x of margin. The pre-bb0a170
    spelling is 2.5 (250 %) aligned and 6.8e-2 at 1e-3 rad: it hit the ``MIN_NORM`` floor and
    returned log(1e-15)/√c = -34.5 for a true value of -10.0.

    The gradient leg is what a Busemann layer actually consumes. Measured 4.3e-6 (aligned) /
    2.1e-5 (1e-3 rad) relative to the float64 gradient, against a 1e-3 bound; the old spelling's
    aligned gradient is **exactly zero** — the floor is flat — and its 1e-3-rad gradient is off
    by a factor 500.
    """
    c, dim, a = 1.0, 16, 10.0
    manifold32, manifold64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=jnp.float64)
    e1_D = np.ones(dim) / np.sqrt(dim)
    e2_D = np.zeros(dim)
    e2_D[0], e2_D[1] = 1.0, -1.0
    e2_D /= np.linalg.norm(e2_D)

    x_s_D = np.asarray((np.sinh(a) / np.sqrt(c)) * e1_D, dtype=np.float32)
    x0 = np.sqrt(1.0 / c + float(np.dot(x_s_D.astype(np.float64), x_s_D.astype(np.float64))))
    x_A = np.concatenate([[x0], x_s_D.astype(np.float64)])
    v_D = np.cos(angle) * e1_D + np.sin(angle) * e2_D
    v_D /= np.linalg.norm(v_D)

    x32_A, x64_A = jnp.asarray(x_A.astype(np.float32)), jnp.asarray(x_A)
    v32_D, v64_D = jnp.asarray(v_D.astype(np.float32)), jnp.asarray(v_D)

    expected = _busemann_longdouble(x32_A, v32_D, c)
    got = float(manifold32.busemann(x32_A, v32_D, c))
    assert abs(got - expected) <= 1e-5 * abs(expected), f"angle={angle}: {got} vs {expected}"

    def grad_wrt_spatial(manifold, x_A, v_D):
        return jax.grad(lambda x_s: manifold.busemann(jnp.concatenate([x_A[:1], x_s]), v_D, c))(x_A[1:])

    grad32_D = np.asarray(grad_wrt_spatial(manifold32, x32_A, v32_D), dtype=np.float64)
    grad64_D = np.asarray(grad_wrt_spatial(manifold64, x64_A, v64_D), dtype=np.float64)
    assert np.max(np.abs(grad32_D)) > 0.0, "the log argument saturated: zero gradient"
    rel = float(np.max(np.abs(grad32_D - grad64_D)) / np.max(np.abs(grad64_D)))
    assert rel <= 1e-3, f"angle={angle}: gradient off by {rel:.3e}"


# ---------------------------------------------------------------------------
# Derivatives of the hyperboloid Busemann function at the special points of its chord form.
#
# ``_busemann_arg`` evaluates ``x₀ - ⟨x_s, v⟩`` as ``1/(c(x₀ + R)) + (R/2)‖x̂ - v‖²`` for
# ``√c·R > 0.1`` and as written below that, and gives a zero ``v`` the deficit ``1 - ‖v‖²``.
# The oracle is central finite differences of the literal ``log(√c·(x₀ - ⟨x_s, v⟩))/√c`` in
# float64, with ``x₀ = √(1/c + ‖x_s‖²)`` (the point kept on the sheet) and ``v = k/‖k‖``: it
# shares no code with the form, and it is smooth across the switch.
# ---------------------------------------------------------------------------

_FD_STEP = 1e-6


def _literal_busemann(s_D: np.ndarray, k_D: np.ndarray, c: float, normalize: bool = True) -> float:
    """``log(√c·(x₀ - ⟨s, v⟩))/√c`` with ``x₀ = √(1/c + ‖s‖²)``; ``v = k/‖k‖`` (``k`` itself if not ``normalize``)."""
    v_D = k_D / np.linalg.norm(k_D) if normalize else k_D
    x0 = np.sqrt(1.0 / c + np.dot(s_D, s_D))
    return float(np.log(np.sqrt(c) * (x0 - np.dot(s_D, v_D))) / np.sqrt(c))


def _central_gradient(fn, x_D: np.ndarray, h: float = _FD_STEP) -> np.ndarray:
    steps_DD = h * np.eye(x_D.size)
    return np.asarray([(fn(x_D + e_D) - fn(x_D - e_D)) / (2.0 * h) for e_D in steps_DD])


def _library_busemann(s_D, k_D, c, normalize: bool = True):
    """``Hyperboloid.busemann`` at the sheet point over ``s_D``, direction ``safe_normalize(k_D)`` (``k_D`` if not)."""
    manifold = Hyperboloid(dtype=jnp.float64)
    x_A = jnp.concatenate([jnp.sqrt(1.0 / c + jnp.dot(s_D, s_D))[None], s_D])
    return manifold.busemann(x_A, safe_normalize(k_D) if normalize else k_D, c)


def _switch_point(c: float) -> np.ndarray:
    """A float64 ``s = (r, 0, 0)`` with ``√c·safe_norm(s) == 0.1`` exactly as the library computes it (the near branch's edge).

    Along an axis ``safe_norm`` is exact, and some ``r`` within a few ulp of ``0.1/√c`` hits 0.1
    (off an axis it can be skipped: at c = 0.3 the products step by more than one ulp of 0.1).
    """
    r = 0.1 / np.sqrt(c)
    for _ in range(8):
        for candidate in (r, np.nextafter(r, 0.0), np.nextafter(r, 1.0)):
            s_D = np.array([candidate, 0.0, 0.0])
            if float(jnp.sqrt(jnp.float64(c)) * safe_norm(jnp.asarray(s_D))) == 0.1:
                return s_D
        r = np.nextafter(r, 1.0)
    raise AssertionError("no float64 point sits exactly on the switch")


_U_D = np.array([0.48, -0.6, 0.64])  # unit
_W_D = np.array([0.8, 0.36, -0.48])  # unit, orthogonal to _U_D
_GENERIC_K_D = np.array([0.3, 1.1, -0.7])


def _derivative_points(c: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``(s_D, k_D)`` per special point; ``k_D`` is the unnormalized direction."""
    switch_D = _switch_point(c)
    return {
        "origin": (np.zeros(3), _GENERIC_K_D),
        "q=0": ((1.0 / np.sqrt(c)) * _U_D, 2.0 * _W_D),
        "switch": (switch_D, _GENERIC_K_D),
        "above-switch": (switch_D * (1.0 + 1e-6), _GENERIC_K_D),
        "aligned-above-switch": (switch_D * (1.0 + 1e-6), np.array([1.5, 0.0, 0.0])),
        "far": ((np.sinh(3.0) / np.sqrt(c)) * _U_D, _GENERIC_K_D),
    }


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("point", ["origin", "q=0", "switch", "above-switch", "aligned-above-switch", "far"])
def test_hyperboloid_busemann_derivatives_match_fd_of_the_literal_form(c, point):
    """Value and gradients in the point, the direction and ``c`` against FD of the literal, float64.

    Covers the origin (where both chord terms have a kink in ``R`` and only the near branch serves),
    ``q = ⟨x_s, v⟩ = 0``, the switch radius ``√c·R = 0.1`` itself (near branch) and a relative 1e-6
    above it (chord branch), with a generic and an aligned direction. The direction enters as the
    layers feed it, ``safe_normalize`` of a raw kernel row.
    """
    s_D, k_D = _derivative_points(c)[point]
    if point == "switch":
        assert float(jnp.sqrt(jnp.float64(c)) * safe_norm(jnp.asarray(s_D))) == 0.1
    s, k = jnp.asarray(s_D), jnp.asarray(k_D)

    np.testing.assert_allclose(float(_library_busemann(s, k, c)), _literal_busemann(s_D, k_D, c), rtol=1e-13, atol=1e-14)
    got_s_D, got_k_D, got_c = jax.grad(_library_busemann, argnums=(0, 1, 2))(s, k, jnp.float64(c))
    fd_s_D = _central_gradient(lambda z: _literal_busemann(z, k_D, c), s_D)
    fd_k_D = _central_gradient(lambda z: _literal_busemann(s_D, z, c), k_D)
    fd_c = (_literal_busemann(s_D, k_D, c + _FD_STEP) - _literal_busemann(s_D, k_D, c - _FD_STEP)) / (2.0 * _FD_STEP)
    # FD truncation and rounding are about 1e-10 here; 1e-8 is far below any branch or sign error.
    np.testing.assert_allclose(got_s_D, fd_s_D, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(got_k_D, fd_k_D, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(got_c, fd_c, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("radius", [0.0, 0.05, 2.0], ids=["origin", "near", "far"])
def test_hyperboloid_busemann_zero_direction_is_the_time_coordinate(c, radius):
    """A zero direction (``safe_normalize`` of a zero kernel row) gives ``log(√c·x₀)/√c``, with the literal's derivatives.

    The chord form needs a unit ``v``; the zero direction gets the deficit ``1 - ‖v‖²``, which makes
    the argument ``x₀ - ⟨x_s, v⟩`` exactly to every order. Checked against FD of the literal (with
    ``v`` used as given, not normalized): the value, the gradients in the point, ``c`` and ``v``
    itself (``-x_s/(√c·x₀)``, which a constant deficit of 1 also gets right), and the Hessian in
    ``v`` (``-x_s x_sᵀ/(√c·x₀²)``, to which a constant deficit of 1 would add ``R·I/(√c·x₀)`` on the
    chord branch).
    """
    s_D = (radius / np.sqrt(c)) * _U_D if radius > 0 else np.zeros(3)
    zero_D = np.zeros(3)
    s, zero = jnp.asarray(s_D), jnp.asarray(zero_D)

    def literal(s_D, v_D, c):
        return _literal_busemann(s_D, v_D, c, normalize=False)

    def library(s_D, v_D, c):
        return _library_busemann(s_D, v_D, c, normalize=False)

    x0 = np.sqrt(1.0 / c + np.dot(s_D, s_D))
    np.testing.assert_allclose(float(library(s, zero, c)), np.log(np.sqrt(c) * x0) / np.sqrt(c), rtol=1e-14, atol=1e-15)
    got_s_D, got_v_D, got_c = jax.grad(library, argnums=(0, 1, 2))(s, zero, jnp.float64(c))
    np.testing.assert_allclose(got_s_D, _central_gradient(lambda z: literal(z, zero_D, c), s_D), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(got_v_D, _central_gradient(lambda z: literal(s_D, z, c), zero_D), rtol=1e-8, atol=1e-8)
    fd_c = (literal(s_D, zero_D, c + _FD_STEP) - literal(s_D, zero_D, c - _FD_STEP)) / (2.0 * _FD_STEP)
    np.testing.assert_allclose(got_c, fd_c, rtol=1e-8, atol=1e-8)

    # The literal's Hessian in v, -s sᵀ/(√c·(x₀ - ⟨s, v⟩)²), in closed form at v = 0.
    hess_vv_DD = jax.hessian(library, argnums=1)(s, zero, jnp.float64(c))
    np.testing.assert_allclose(hess_vv_DD, -np.outer(s_D, s_D) / (np.sqrt(c) * x0**2), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hyperboloid_busemann_mixed_curvature_point_derivative_at_the_origin(c):
    """``∂²B/∂c∂x_s`` at the origin against nested central FD of the literal, float64.

    The sheet gradient at the origin is ``-v`` for every ``c``, so the mixed derivative is 0; a
    form whose origin value or slope leaned on a ``c``-dependent floor would show here (MAML-style
    second derivatives reach it).
    """
    s_D, k_D = np.zeros(3), _GENERIC_K_D
    got_D = jax.jacfwd(jax.grad(_library_busemann, argnums=0), argnums=2)(jnp.asarray(s_D), jnp.asarray(k_D), jnp.float64(c))
    h = 1e-4

    def fd_gradient_s(cc):
        return _central_gradient(lambda z: _literal_busemann(z, k_D, cc), s_D, h)

    fd_D = (fd_gradient_s(c + h) - fd_gradient_s(c - h)) / (2.0 * h)
    np.testing.assert_allclose(got_D, fd_D, atol=1e-7)
    np.testing.assert_allclose(got_D, 0.0, atol=1e-14)


def test_hyperboloid_busemann_float32_manifold_computes_in_float32():
    """A float64 ``c`` or direction does not promote a float32 manifold's ``busemann``.

    The result is float32 and bit-identical to the call with float32 arguments, and no operation
    after the boundary casts produces a float64 value (the shared chord core included).
    """
    manifold = Hyperboloid(dtype=jnp.float32)
    s_D = np.asarray(np.sinh(3.0) * _U_D, dtype=np.float32)
    x32_A = jnp.asarray(np.concatenate([[np.sqrt(1.0 + np.dot(s_D, s_D))], s_D]), dtype=jnp.float32)
    v64_D = jnp.asarray(_GENERIC_K_D / np.linalg.norm(_GENERIC_K_D), dtype=jnp.float64)
    c64 = jnp.asarray(0.7, dtype=jnp.float64)

    got = manifold.busemann(x32_A, v64_D, c64)
    expected = manifold.busemann(x32_A, v64_D.astype(jnp.float32), jnp.float32(0.7))
    assert got.dtype == jnp.float32
    assert np.asarray(got).tobytes() == np.asarray(expected).tobytes()

    def float64_outputs(jaxpr) -> list[str]:
        found = []
        for eqn in jaxpr.eqns:
            if eqn.primitive.name != "convert_element_type":
                found += [str(eqn.primitive) for var in eqn.outvars if var.aval.dtype == jnp.float64]
            for param in eqn.params.values():
                sub = getattr(param, "jaxpr", param)
                if hasattr(sub, "eqns"):
                    found += float64_outputs(sub)
        return found

    closed = jax.make_jaxpr(jax.grad(manifold.busemann, argnums=(0, 1, 2)))(x32_A, v64_D, c64)
    assert float64_outputs(closed.jaxpr) == []


@pytest.mark.parametrize(
    "bad_A",
    [
        [np.inf, 0.3, 0.2, -0.1],
        [-np.inf, 0.3, 0.2, -0.1],
        [np.nan, 0.3, 0.2, -0.1],
        [1.2, np.nan, 0.2, -0.1],
        [np.nan, 0.0, 0.0, 0.0],
    ],
    ids=["inf-time", "neg-inf-time", "nan-time", "nan-spatial", "nan-time-at-origin"],
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyperboloid_busemann_non_finite_input_gives_non_finite_output(bad_A, dtype):
    """An infinite or NaN coordinate gives a non-finite ``B``, also on the near-origin branch.

    Without the NaN on a non-finite time coordinate, ``x₀ = inf`` would divide the chord form's
    first term to zero and return a finite value from a finite spatial part.
    """
    manifold = Hyperboloid(dtype=dtype)
    v_D = jnp.asarray(_GENERIC_K_D / np.linalg.norm(_GENERIC_K_D), dtype=dtype)
    assert not bool(jnp.isfinite(manifold.busemann(jnp.asarray(bad_A, dtype=dtype), v_D, 1.0)))
