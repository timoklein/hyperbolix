"""Closed-form value oracles for manifold internals that the property suites cannot pin.

Companion to ``tests/test_manifolds.py`` (generic identities over the fixture point clouds) and
``tests/test_class_based_manifolds.py`` (jit/vmap/grad/dtype contracts). Everything here compares a
library call against an **independent** expression — a hand-derived closed form, a NumPy/SciPy
transcription, or a finite-difference estimate — rather than against another library call.

Audit specs covered (F6-M1): M1-01 MLR value oracles, M1-02 exact Riemannian-gradient leg,
M1-04 projection boundary clamp, M1-08 sinh lift, M1-09 beta-concatenation, M1-10 conformal factor
at signed curvature, M1-11 protocol conformance, M1-12 isometry gradients, M1-14 Lorentz boost,
M1-16 Klein ball (Decimal dist/logmap battery, analytic configurations, longdouble gyro/transport),
M1-17 Poincaré half-space (Decimal dist/logmap/expmap/ptransp battery, analytic configurations).

Dimension key:
    B: batch          P: number of MLR classes / hyperplanes
    D: spatial dim    A: ambient dim (= D + 1 on the hyperboloid, time coordinate first)
"""

from __future__ import annotations

import decimal
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special

from hyperbolix.manifolds import (
    Euclidean,
    HalfSpace,
    Hyperboloid,
    Klein,
    Manifold,
    Poincare,
    ProductManifold,
    ProperVelocity,
    Stereographic,
)
from hyperbolix.manifolds import hyperboloid as hyp_impl
from hyperbolix.manifolds import isometry_mappings as iso
from hyperbolix.manifolds._gyrovector_core import _conformal_factor, _conformal_factor_batch, _proj
from hyperbolix.manifolds.hyperboloid import _compute_mlr, _compute_mlr_from_products, _polar_frame
from hyperbolix.nn.hyperboloid_core import sinh_lift_to_hyperboloid, spatial_to_hyperboloid
from hyperbolix.utils.math_utils import MIN_NORM, clamp_to, floor_at
from hyperbolix.utils.math_utils import sinh as safe_sinh
from hyperbolix.utils.precision import MATMUL_PRECISION

jax.config.update("jax_enable_x64", True)

# Float64 instances throughout: the oracles below are exact algebraic identities, so the f32
# parametrization would only measure rounding. Precision behavior is owned by test_precision.py.
F64 = jnp.float64

# Curvatures far from 1.0 in both directions — a c-independent bug (a dropped √c, a wrong power)
# is invisible at c = 1.0, where every √c factor equals one.
CURVATURES = [0.3, 1.0, 2.5]


# =============================================================================================
# M1-01 — compute_mlr value oracles (Hyperboloid + ProperVelocity)
#
# Ported from the Poincaré ``compute_mlr_pp`` oracles in tests/test_precision.py, which had no
# hyperboloid/PV counterpart: both siblings were covered only by shape + isfinite + dtype checks,
# so a sign flip or a dropped cosh/sinh term in either passed the whole suite.
#
# Both models put the hyperplane's closest point to the origin at the SAME place along the unit
# normal ẑ, at PV/spatial coordinate ``sinh(√c·r)/√c``:
#
#   Hyperboloid (Bdeir et al. 2023): logit = ‖z‖·asinh(√c·alpha/‖z‖)/√c,
#       alpha = cosh(√c·r)·⟨x_s, z⟩ - x_t·sinh(√c·r)·‖z‖
#   ProperVelocity (Chen et al. 2026 Thm 5.2): logit = (‖z‖/√c)·asinh(beta),
#       beta = cosh(√c·r)·(√c/‖z‖)·⟨x, z⟩ - sinh(√c·r)·√(1 + c‖x‖²)
#
# Substituting x = (sinh(√c·r)/√c)·ẑ (with the hyperboloid time coordinate cosh(√c·r)/√c fixed by
# the constraint) makes alpha and beta vanish identically — that is the zero-on-hyperplane oracle.
# =============================================================================================


def _hyperplane_offset(c: float, r: float) -> float:
    """Spatial coordinate along ẑ of the hyperplane point closest to the origin: sinh(√c·r)/√c."""
    sqrt_c = np.sqrt(c)
    return float(np.sinh(sqrt_c * r) / sqrt_c)


def _hyperboloid_point_on_hyperplane(z_D: jnp.ndarray, c: float, r: float) -> jnp.ndarray:
    """Hyperboloid point ``(cosh(√c·r)/√c, sinh(√c·r)/√c · ẑ)`` — on the decision boundary."""
    sqrt_c = np.sqrt(c)
    z_hat_D = z_D / jnp.linalg.norm(z_D)
    x_t = float(np.cosh(sqrt_c * r) / sqrt_c)
    x_s_D = _hyperplane_offset(c, r) * z_hat_D
    return jnp.concatenate([jnp.array([x_t], dtype=F64), x_s_D])


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("r_val", [-0.6, 0.0, 0.4])
def test_hyperboloid_mlr_vanishes_on_its_own_hyperplane(c: float, r_val: float):
    """The logit is zero exactly on the decision boundary, at every curvature and offset.

    The ``r != 0`` cases are the discriminating ones: at ``r = 0`` the ``x_t·sinh(√c·r)`` term
    drops out entirely, so a sign flip on it (or on ``x_t``) survives. Running all three offsets
    together also pins the relative sign of the two terms in ``alpha``.
    """
    manifold = Hyperboloid(dtype=F64)
    z_PD = jnp.array([[0.7, -0.3, 0.2]], dtype=F64)
    r_P1 = jnp.array([[r_val]], dtype=F64)
    x_A = _hyperboloid_point_on_hyperplane(z_PD[0], c, r_val)

    # The constructed point must genuinely be on the manifold, else "logit == 0" proves nothing.
    assert bool(manifold.is_in_manifold(x_A, c, atol=1e-10))

    logit = manifold.compute_mlr(x_A[None], z_PD, r_P1, c)

    assert float(logit[0, 0]) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_mlr_matches_closed_form_at_zero_offset(c: float):
    """At ``r = 0``: logit = ‖z‖·asinh(√c·⟨x_s, z⟩/‖z‖)/√c, transcribed in NumPy.

    Pins the two factors the zero-on-hyperplane test cannot see: the outer ``‖z‖`` multiplier
    (dropping it leaves the boundary at zero) and the ``1/√c`` scaling of the asinh.
    """
    manifold = Hyperboloid(dtype=F64)
    z_PD = jnp.array([[0.7, -0.3, 0.2], [-0.4, 0.9, 0.1]], dtype=F64)
    r_P1 = jnp.zeros((2, 1), dtype=F64)
    x_s_D = jnp.array([0.2, -0.1, 0.15], dtype=F64)
    x_A = jnp.concatenate([jnp.array([np.sqrt(1.0 / c + float(jnp.dot(x_s_D, x_s_D)))], dtype=F64), x_s_D])

    logits_BP = manifold.compute_mlr(x_A[None], z_PD, r_P1, c)

    sqrt_c = np.sqrt(c)
    z_np = np.asarray(z_PD, dtype=np.float64)
    z_norm_P = np.linalg.norm(z_np, axis=-1)
    expected_P = z_norm_P * np.arcsinh(sqrt_c * (z_np @ np.asarray(x_s_D)) / z_norm_P) / sqrt_c

    assert np.allclose(np.asarray(logits_BP[0]), expected_P, rtol=1e-12, atol=1e-14)


def _mlr_pin_inputs(dtype):
    """Fixed inputs of the two tests below: origin, a near point and a far point; a dead kernel row."""
    c = 0.7
    xs_BD = np.array([[0.0, 0.0, 0.0], [0.3, -0.2, 0.5], [2.5, 1.0, -3.0]])
    x_BA = np.concatenate([np.sqrt(1.0 / c + np.sum(xs_BD**2, axis=-1, keepdims=True)), xs_BD], axis=-1)
    z_PD = np.array([[0.7, -0.3, 0.2], [0.0, 0.0, 0.0], [-1.1, 0.4, 0.9]])
    r_P1 = np.array([[0.4], [-0.2], [-0.6]])
    return tuple(jnp.asarray(a, dtype=dtype) for a in (x_BA, z_PD, r_P1, c))


@pytest.mark.parametrize("dtype", [jnp.float32, F64])
def test_hyperboloid_mlr_values_pinned(dtype, on_gpu):
    """``_compute_mlr`` keeps the values of hyperbolix 1.6.0 (e9a89b3) on fixed inputs.

    The expected numbers are the float64 output of hyperbolix 1.6.0's ``_compute_mlr`` (commit
    e9a89b3, before it was split into ``_compute_mlr`` and ``_compute_mlr_from_products``) on
    ``_mlr_pin_inputs(float64)``: load ``git show e9a89b3:hyperbolix/manifolds/hyperboloid.py`` as a
    module and call its ``_compute_mlr`` on these inputs, and ``jax.grad`` of the summed logits in
    ``c`` for ``expected_dc``. The split compared bit for bit with that function in values,
    gradients and second derivatives in ``c``, eager and under jit, both dtypes.

    On a GPU the float32 logits are held to 2e-6 relative instead of 1e-6: the A100 gives 1.097e-6 on one logit.
    """
    expected_BP = np.array(
        [
            [-0.31496031496047244, 2e-16, 0.8858893836140038],
            [0.02987395895308535, 2.2475799085336423e-16, 1.0255993125713263],
            [-0.22847264442942866, 6.710381093916941e-16, -1.9967009470257147],
        ]
    )
    expected_dc = 1.324719437906505
    rtol = 1e-14 if dtype == F64 else 1e-6
    x_BA, z_PD, r_P1, c = _mlr_pin_inputs(dtype)
    manifold = Hyperboloid(dtype=dtype)

    logits_BP = manifold.compute_mlr(x_BA, z_PD, r_P1, c)
    dc = jax.grad(lambda c_: jnp.sum(manifold.compute_mlr(x_BA, z_PD, r_P1, c_)))(c)

    assert logits_BP.dtype == dtype
    logits_rtol = 2e-6 if on_gpu and dtype == jnp.float32 else rtol
    np.testing.assert_allclose(np.asarray(logits_BP, dtype=np.float64), expected_BP, rtol=logits_rtol, atol=0)
    assert float(dc) == pytest.approx(expected_dc, rel=rtol)


@pytest.mark.parametrize("dtype", [jnp.float32, F64])
@pytest.mark.parametrize("use_jit", [False, True])
def test_hyperboloid_mlr_from_products_is_compute_mlr(dtype, use_jit):
    """``_compute_mlr_from_products`` fed ``x0`` and the HIGHEST product ``x_s @ z.T`` is ``_compute_mlr``.

    Bit for bit, in value and in the gradients in every argument: the ILNN convolution computes
    both inputs natively (window sum, convolution) and relies on this being the same function.
    """
    x_BA, z_PD, r_P1, c = _mlr_pin_inputs(dtype)

    def via_products(x_BA, z_PD, r_P1, c):
        zx_BP = jnp.einsum("bi,oi->bo", x_BA[:, 1:], z_PD, precision=MATMUL_PRECISION)
        return _compute_mlr_from_products(x_BA[:, 0:1], zx_BP, z_PD, r_P1, c)

    def loss(f):
        return lambda *args: jnp.sum(jnp.sin(f(*args)))

    wrap = jax.jit if use_jit else (lambda f: f)
    pairs = [(wrap(_compute_mlr)(x_BA, z_PD, r_P1, c), wrap(via_products)(x_BA, z_PD, r_P1, c))]
    grads_ref = wrap(jax.grad(loss(_compute_mlr), argnums=(0, 1, 2, 3)))(x_BA, z_PD, r_P1, c)
    grads_new = wrap(jax.grad(loss(via_products), argnums=(0, 1, 2, 3)))(x_BA, z_PD, r_P1, c)
    pairs += list(zip(grads_ref, grads_new, strict=True))
    for ref, new in pairs:
        assert np.asarray(ref).tobytes() == np.asarray(new).tobytes()


@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_mlr_sign_follows_side_and_margin_is_monotone(c: float):
    """Sliding the point along ẑ through the boundary flips the logit sign and grows |logit|.

    Distinguishes a genuine signed margin from ``|margin|`` or from a constant: an implementation
    that returned ``asinh(|alpha|)`` would still vanish on the hyperplane.
    """
    manifold = Hyperboloid(dtype=F64)
    z_PD = jnp.array([[0.7, -0.3, 0.2]], dtype=F64)
    r_val = 0.4
    r_P1 = jnp.array([[r_val]], dtype=F64)
    z_hat_D = z_PD[0] / jnp.linalg.norm(z_PD[0])
    base = _hyperplane_offset(c, r_val)

    offsets = np.array([-0.5, -0.2, 0.0, 0.2, 0.5])
    logits = []
    for delta in offsets:
        x_s_D = (base + float(delta)) * z_hat_D
        x_t = np.sqrt(1.0 / c + float(jnp.dot(x_s_D, x_s_D)))
        x_A = jnp.concatenate([jnp.array([x_t], dtype=F64), x_s_D])
        logits.append(float(manifold.compute_mlr(x_A[None], z_PD, r_P1, c)[0, 0]))

    assert logits[0] < logits[1] < logits[2] < logits[3] < logits[4], "margin is not monotone along ẑ"
    assert logits[0] < 0.0 and logits[1] < 0.0, "points on the origin side must score negative"
    assert logits[3] > 0.0 and logits[4] > 0.0, "points on the far side must score positive"
    assert logits[2] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("r_val", [-0.6, 0.0, 0.4])
def test_pv_mlr_vanishes_on_its_own_hyperplane(c: float, r_val: float):
    """PV sibling of the hyperboloid boundary oracle (Chen et al. 2026, Thm 5.2 / Eq. 19).

    Same construction, same closed-form offset ``sinh(√c·r)/√c`` — PV has no time coordinate, so
    the boundary point is just that multiple of ẑ. The ``beta`` terms cancel only if the ``cosh``,
    ``sinh`` and ``√(1 + c‖x‖²)`` factors are all in place with the right relative sign.
    """
    manifold = ProperVelocity(dtype=F64)
    z_PD = jnp.array([[0.7, -0.3, 0.2]], dtype=F64)
    r_P1 = jnp.array([[r_val]], dtype=F64)
    z_hat_D = z_PD[0] / jnp.linalg.norm(z_PD[0])
    x_D = _hyperplane_offset(c, r_val) * z_hat_D

    logit = manifold.compute_mlr(x_D[None], z_PD, r_P1, c)

    assert float(logit[0, 0]) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("c", CURVATURES)
def test_pv_mlr_matches_closed_form_at_zero_offset(c: float):
    """At ``r = 0``: logit = (‖z‖/√c)·asinh(√c·⟨x, z⟩/‖z‖), transcribed in NumPy."""
    manifold = ProperVelocity(dtype=F64)
    z_PD = jnp.array([[0.7, -0.3, 0.2], [-0.4, 0.9, 0.1]], dtype=F64)
    r_P1 = jnp.zeros((2, 1), dtype=F64)
    x_D = jnp.array([0.2, -0.1, 0.15], dtype=F64)

    logits_BP = manifold.compute_mlr(x_D[None], z_PD, r_P1, c)

    sqrt_c = np.sqrt(c)
    z_np = np.asarray(z_PD, dtype=np.float64)
    z_norm_P = np.linalg.norm(z_np, axis=-1)
    expected_P = (z_norm_P / sqrt_c) * np.arcsinh(sqrt_c * (z_np @ np.asarray(x_D)) / z_norm_P)

    assert np.allclose(np.asarray(logits_BP[0]), expected_P, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("c", CURVATURES)
def test_pv_mlr_sign_follows_side_and_margin_is_monotone(c: float):
    """PV sibling of the signed-margin oracle."""
    manifold = ProperVelocity(dtype=F64)
    z_PD = jnp.array([[0.7, -0.3, 0.2]], dtype=F64)
    r_val = 0.4
    r_P1 = jnp.array([[r_val]], dtype=F64)
    z_hat_D = z_PD[0] / jnp.linalg.norm(z_PD[0])
    base = _hyperplane_offset(c, r_val)

    offsets = np.array([-0.5, -0.2, 0.0, 0.2, 0.5])
    x_BD = jnp.stack([(base + float(d)) * z_hat_D for d in offsets])
    logits = np.asarray(manifold.compute_mlr(x_BD, z_PD, r_P1, c)[:, 0])

    assert np.all(np.diff(logits) > 0.0), "margin is not monotone along ẑ"
    assert logits[0] < 0.0 and logits[1] < 0.0
    assert logits[3] > 0.0 and logits[4] > 0.0
    assert logits[2] == pytest.approx(0.0, abs=1e-12)


# =============================================================================================
# M1-02 — exact Riemannian gradient (extends the metric-duality leg landed in F2)
#
# ``tests/test_manifolds.py::test_egrad2rgrad_is_metric_dual`` pins the defining property
# ⟨g, v⟩_euclid = g_x(rgrad, v) against tangent-projected probes v. That is a *relational* check:
# it constrains rgrad only on the tangent space, so on the Poincaré ball (where the tangent space
# is everything) it is tight but on the Hyperboloid it says nothing about the normal component
# convention. The two tests below pin the VALUES outright from each model's own formula.
# =============================================================================================


@pytest.mark.parametrize("c", CURVATURES)
def test_poincare_egrad2rgrad_equals_grad_over_lambda_squared(c: float):
    """Poincaré: rgrad = g/λ_x² = g·(1 - c‖x‖²)²/4, transcribed in NumPy.

    The conformal metric is g_x = λ_x²·I, so the dual of a Euclidean gradient divides by λ_x².
    A wrong power (λ instead of λ², the historical ``2(1 - c‖x‖²)`` transcription) changes the
    value at every non-origin point but still yields a "tangent" vector.
    """
    manifold = Poincare(dtype=F64)
    x_D = jnp.array([0.2, -0.15, 0.3], dtype=F64) / np.sqrt(c)
    g_D = jnp.array([1.0, -2.0, 0.5], dtype=F64)

    rgrad_D = manifold.egrad2rgrad(g_D, x_D, c)

    x_np, g_np = np.asarray(x_D), np.asarray(g_D)
    lam = 2.0 / (1.0 - c * float(x_np @ x_np))
    expected_D = g_np / lam**2

    assert np.allclose(np.asarray(rgrad_D), expected_D, rtol=1e-12, atol=1e-14)
    # The λ² denominator must actually bite: at these points it is far from 1.
    assert not np.allclose(np.asarray(rgrad_D), g_np, rtol=1e-3)


@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_egrad2rgrad_equals_minkowski_projection(c: float):
    """Hyperboloid: rgrad = g_L + c·⟨x, g_L⟩_L·x with g_L the time-sign-flipped Euclidean gradient.

    Independent NumPy transcription using the explicit Minkowski form J = diag(-1, 1, …, 1). The
    metric-duality test is blind to the normal component here because it probes only with tangent
    vectors, for which ⟨·, x⟩_L = 0.
    """
    manifold = Hyperboloid(dtype=F64)
    x_A = manifold.proj(jnp.array([1.5, 0.3, -0.4, 0.2], dtype=F64), c)
    g_A = jnp.array([0.7, 1.0, -2.0, 0.5], dtype=F64)

    rgrad_A = manifold.egrad2rgrad(g_A, x_A, c)

    x_np = np.asarray(x_A)
    g_lorentz = np.asarray(g_A).copy()
    g_lorentz[0] = -g_lorentz[0]
    minkowski = np.diag([-1.0] + [1.0] * (x_np.shape[0] - 1))
    expected_A = g_lorentz + c * float(x_np @ minkowski @ g_lorentz) * x_np

    assert np.allclose(np.asarray(rgrad_A), expected_A, rtol=1e-10, atol=1e-12)
    # Must be Minkowski-orthogonal to x, i.e. genuinely tangent.
    assert float(np.asarray(rgrad_A) @ minkowski @ x_np) == pytest.approx(0.0, abs=1e-10)


# =============================================================================================
# M1-04 — the boundary-clamp branch of the shared gyrovector projection
#
# ``_proj`` is the only guard keeping downstream ``1/(1 - c‖x‖²)`` divisions finite. Its clamp
# branch (``norm > max_norm``) is never exercised by the fixture point clouds, which are sampled
# strictly inside the ball, so nothing pinned the dtype-scaled safety margin.
# =============================================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", [1.0, 4.0])
def test_proj_clamps_outside_points_strictly_inside_the_ball(dtype, c: float):
    """A point far outside lands at radius ``(1 - eps**0.75)/√c``, strictly inside, direction kept.

    ``c‖proj(x)‖² < 1`` *strictly* is the property that matters: a clamp to exactly ``1/√c`` would
    make the conformal factor's denominator zero and every downstream division singular.
    """
    outside_D = jnp.array([10.0, 0.0, 0.0], dtype=dtype)

    projected_D = _proj(outside_D, c)

    margin = float(jnp.finfo(dtype).eps ** 0.75)
    radius = 1.0 / np.sqrt(c)
    norm = float(jnp.linalg.norm(projected_D))
    assert norm == pytest.approx(radius * (1.0 - margin), rel=1e-6)
    assert float(c * jnp.sum(projected_D.astype(jnp.float64) ** 2)) < 1.0
    # Direction preserved: the clamp is a pure radial rescale.
    assert np.allclose(np.asarray(projected_D)[1:], 0.0, atol=1e-12)
    assert float(projected_D[0]) > 0.0


@pytest.mark.parametrize("c", [1.0, 4.0])
def test_proj_is_identity_strictly_inside_the_ball(c: float):
    """Interior points pass through bit-for-bit — the clamp must not shrink everything."""
    inside_D = jnp.array([0.1, -0.2, 0.05], dtype=F64) / np.sqrt(c)

    assert np.array_equal(np.asarray(_proj(inside_D, c)), np.asarray(inside_D))


def test_proj_boundary_margin_scales_with_dtype_precision():
    """The safety margin is ``eps**0.75``, so float32's is orders of magnitude wider than float64's.

    A hard-coded constant margin (or a margin dropped entirely) would make these two equal.
    """
    outside_f32 = jnp.array([10.0, 0.0, 0.0], dtype=jnp.float32)
    outside_f64 = jnp.array([10.0, 0.0, 0.0], dtype=F64)

    margin_f32 = 1.0 - float(jnp.linalg.norm(_proj(outside_f32, 1.0)))
    margin_f64 = 1.0 - float(jnp.linalg.norm(_proj(outside_f64, 1.0)))

    assert margin_f32 > 0.0 and margin_f64 > 0.0
    assert margin_f32 > 1000.0 * margin_f64


@pytest.mark.parametrize("c", [0.0, -0.5, -2.0])
def test_proj_has_no_boundary_for_nonpositive_curvature(c: float):
    """For ``c <= 0`` (Euclidean / spherical κ-stereographic) the space is all of R^d: identity."""
    far_D = jnp.array([10.0, -7.0, 3.0], dtype=F64)

    assert np.array_equal(np.asarray(_proj(far_D, c)), np.asarray(far_D))


# =============================================================================================
# M1-10 — conformal factor across the sign of the curvature, single point vs batch
# =============================================================================================


@pytest.mark.parametrize("c", [2.0, 0.5, 0.0, -0.5, -2.0])
def test_conformal_factor_matches_closed_form_at_signed_curvature(c: float):
    """λ_x = 2/(1 - c‖x‖²) at hyperbolic, Euclidean and spherical curvature.

    The ``c <= 0`` half is the point of the sweep: with ``c < 0`` the denominator is ``1 + |c|‖x‖²``
    and λ < 2, so any ``abs(c)`` "generalization" of the formula (a natural-looking edit, since the
    boundary floor beside it genuinely uses ``|c|``) inverts the correction. At ``c = 0`` the factor
    is exactly 2 — the gyrovector Euclidean-limit convention, not 1.
    """
    x_D = jnp.array([0.2, -0.1], dtype=F64)

    lam_single = float(_conformal_factor(x_D, c))
    lam_batch = float(_conformal_factor_batch(x_D, c)[0])

    expected = 2.0 / (1.0 - c * float(jnp.dot(x_D, x_D)))
    assert lam_single == pytest.approx(expected, rel=1e-14)
    assert lam_batch == pytest.approx(expected, rel=1e-14)
    if c == 0.0:
        assert lam_single == pytest.approx(2.0, rel=1e-14)


@pytest.mark.parametrize("c", [2.0, 0.0, -0.5])
def test_conformal_factor_accessor_broadcasts_and_matches_the_single_point_helper(c: float):
    """``Stereographic.conformal_factor`` keeps a trailing 1-axis and agrees row-by-row.

    Guards the accessor wiring (batch helper vs single-point helper) and the ``(..., 1)`` shape the
    NN layers rely on for broadcasting against ``(..., dim)`` features.
    """
    manifold = Stereographic(dtype=F64)
    x_BD = jnp.array([[0.2, -0.1], [0.0, 0.0], [0.35, 0.15]], dtype=F64)

    lam_B1 = manifold.conformal_factor(x_BD, c)

    assert lam_B1.shape == (3, 1)
    per_point = np.array([float(_conformal_factor(x_BD[i], c)) for i in range(3)])
    assert np.allclose(np.asarray(lam_B1)[:, 0], per_point, rtol=1e-14)
    # Origin row: λ_0 = 2 at every curvature.
    assert float(lam_B1[1, 0]) == pytest.approx(2.0, rel=1e-14)


# =============================================================================================
# M1-08 — sinh lift to the hyperboloid (shared output map of the PLFC and Busemann linear layers)
# =============================================================================================


@pytest.mark.parametrize("c", CURVATURES)
def test_sinh_lift_is_elementwise_sinh_over_sqrt_c_with_lorentz_time(c: float):
    """y_s = sinh(√c·s)/√c elementwise, y_t fixed by ⟨y, y⟩_L = -1/c.

    The ``/√c`` and the ``√c`` inside the ``sinh`` are separate factors that both vanish at c = 1;
    the two off-unit curvatures are what make this a real check.
    """
    v_max = 5.0
    spatial_BO = jnp.array([[0.3, -0.5, 0.1], [0.0, 0.2, -0.05]], dtype=F64)

    lifted_BA = sinh_lift_to_hyperboloid(spatial_BO, c, v_max=v_max)

    sqrt_c = np.sqrt(c)
    expected_spatial = np.sinh(sqrt_c * np.asarray(spatial_BO)) / sqrt_c
    assert np.allclose(np.asarray(lifted_BA)[:, 1:], expected_spatial, rtol=1e-12, atol=1e-14)

    time_B = np.asarray(lifted_BA)[:, 0]
    space_sq_B = np.sum(np.asarray(lifted_BA)[:, 1:] ** 2, axis=-1)
    assert np.allclose(time_B**2 - space_sq_B, 1.0 / c, rtol=1e-12)
    assert np.all(time_B > 0.0), "must land on the upper sheet"


@pytest.mark.parametrize("c", [0.3, 2.5])
def test_sinh_lift_saturates_at_v_max(c: float):
    """Past the clip bound the output stops moving: the overflow guard is a hard clip on √c·s.

    Without it ``sinh`` exponentiates an unbounded score. Doubling an already-saturated input must
    change nothing, and the saturated spatial value must equal ``sinh(v_max)/√c``.
    """
    v_max = 5.0
    big_BO = jnp.array([[100.0, -200.0]], dtype=F64)

    lifted_once = sinh_lift_to_hyperboloid(big_BO, c, v_max=v_max)
    lifted_twice = sinh_lift_to_hyperboloid(2.0 * big_BO, c, v_max=v_max)

    assert np.allclose(np.asarray(lifted_once), np.asarray(lifted_twice), rtol=1e-14)
    saturated = np.sinh(v_max) / np.sqrt(c)
    assert float(lifted_once[0, 1]) == pytest.approx(saturated, rel=1e-12)
    assert float(lifted_once[0, 2]) == pytest.approx(-saturated, rel=1e-12)


def _old_sinh_lift(spatial_BO, c: float, v_max: float, eps: float = 1e-7):
    """The pre-pass-through spelling of ``sinh_lift_to_hyperboloid``: clip, always.

    Transcribed rather than imported, so the bit-equality assertion below keeps its meaning if the
    library spelling moves again. On a non-finite score this is the bug the pass-through replaced:
    ``clamp_to(-inf, -v_max, v_max)`` is ``-v_max``, and the caller gets a plausible on-sheet point
    back from a row that has already diverged.

    ``c`` is cast to the input's dtype first, as the library does since 1.5.1 (a float64 ``c`` must
    not promote float32 input). Without the cast the two spellings still agree in value, but under
    jax 0.12 the gradient of a division by a weakly typed Python scalar rounds differently in the
    last bit from a division by a float32 array, and the bit-equality below would test that
    instead of the pass-through.
    """
    c = jnp.asarray(c, dtype=spatial_BO.dtype)
    sqrt_c = jnp.sqrt(c)
    sinh_arg_BO = clamp_to(sqrt_c * spatial_BO, -v_max, v_max)
    res_rem_BO = safe_sinh(sinh_arg_BO) / sqrt_c
    return spatial_to_hyperboloid(res_rem_BO, c, c_out=c, eps=eps)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("dtype", [jnp.float32, F64])
@pytest.mark.parametrize("c", CURVATURES)
def test_sinh_lift_is_bit_identical_to_the_old_spelling_on_finite_scores(c: float, dtype, seed: int):
    """The non-finite pass-through is free on finite input: same bits in value and in ``jax.grad``.

    The two ``where``s branch on ``isfinite`` alone, so every finite row must take the old
    expression op-for-op — not merely to tolerance. Scores are drawn on ±3·``v_max``, so roughly
    two thirds of them land in the clipped tail and both sides of the guard are exercised.
    """
    v_max = 5.0
    key_s, key_w = jax.random.split(jax.random.PRNGKey(seed))
    spatial_BO = jax.random.uniform(key_s, (6, 4), dtype=dtype, minval=-3.0 * v_max, maxval=3.0 * v_max)
    weight_BA = jax.random.normal(key_w, (6, 5), dtype=dtype)

    def contraction(lift):
        return lambda s: jnp.sum(weight_BA * lift(s, c, v_max=v_max))

    new_BA = sinh_lift_to_hyperboloid(spatial_BO, c, v_max=v_max)
    old_BA = _old_sinh_lift(spatial_BO, c, v_max)
    grad_new_BO = jax.grad(contraction(sinh_lift_to_hyperboloid))(spatial_BO)
    grad_old_BO = jax.grad(contraction(_old_sinh_lift))(spatial_BO)

    assert new_BA.dtype == old_BA.dtype == dtype
    assert np.asarray(new_BA).tobytes() == np.asarray(old_BA).tobytes()
    assert np.asarray(grad_new_BO).tobytes() == np.asarray(grad_old_BO).tobytes()
    # The clipped tail has to be present, or the test passes on the trivial branch alone.
    assert bool(jnp.any(jnp.abs(jnp.sqrt(c) * spatial_BO) > v_max))


@pytest.mark.parametrize("c", CURVATURES)
def test_sinh_lift_passes_a_non_finite_score_through_instead_of_clipping_it(c: float):
    """An ``inf``/NaN score reaches the output as ``inf``/NaN, not as ``±sinh(v_max)/√c``.

    A score is non-finite only when the point that produced it has already left the representable
    manifold; clipping it to the guard bound would hand the caller a finite, on-sheet point and a
    finite loss while the parameter gradient goes NaN. The diverged row must also leave its
    neighbours' bits alone — that is what the inner ``where`` buys.
    """
    v_max = 5.0
    good_O = jnp.array([0.4, -0.2, 0.7, 0.3], dtype=F64)
    bad_O = jnp.array([jnp.inf, -jnp.inf, jnp.nan, 0.3], dtype=F64)

    lifted_BA = sinh_lift_to_hyperboloid(jnp.stack([good_O, bad_O]), c, v_max=v_max)
    finite_only_BA = sinh_lift_to_hyperboloid(good_O[None, :], c, v_max=v_max)

    bad_A = np.asarray(lifted_BA[1])
    assert np.isposinf(bad_A[1]) and np.isneginf(bad_A[2]) and np.isnan(bad_A[3])
    assert not np.isfinite(bad_A[0]), "the time slot must go non-finite with the spatial ones"
    assert bad_A[4] == pytest.approx(np.sinh(0.3 * np.sqrt(c)) / np.sqrt(c), rel=1e-12)

    # Neighbouring row: untouched, bit for bit.
    assert np.asarray(lifted_BA[0]).tobytes() == np.asarray(finite_only_BA[0]).tobytes()
    # The finite column of the diverged row itself: also the value an all-finite call would give.
    healthy_BA = sinh_lift_to_hyperboloid(bad_O.at[:3].set(good_O[:3])[None, :], c, v_max=v_max)
    assert np.asarray(lifted_BA[1, 4]).tobytes() == np.asarray(healthy_BA[0, 4]).tobytes()


# =============================================================================================
# M1-09 — beta-concatenation (HNN++, Shimizu et al. 2020)
# =============================================================================================


@pytest.mark.parametrize("c", CURVATURES)
def test_beta_concat_applies_the_scipy_beta_ratio_in_the_tangent_space(c: float):
    """expmap_0( B(n/2, ½)/B(n_i/2, ½) · concat(logmap_0(p_i)) ), with the ratio from SciPy.

    The beta ratio is the entire content of the operation — drop it (scale = 1) and the result is
    a plain tangent-space concatenation, which still lands on the ball and still has the right
    shape. Only a value oracle separates the two.
    """
    manifold = Poincare(dtype=F64)
    points_MD = jnp.array([[0.1, 0.2], [0.3, -0.1], [0.05, 0.05]], dtype=F64) / np.sqrt(c)

    result_N = manifold.beta_concat(points_MD, c)

    n_factors, dim_i = points_MD.shape
    scale = scipy.special.beta(n_factors * dim_i / 2.0, 0.5) / scipy.special.beta(dim_i / 2.0, 0.5)
    tangent_N = jnp.concatenate([scale * manifold.logmap_0(p, c) for p in points_MD])
    expected_N = manifold.expmap_0(tangent_N, c)

    assert result_N.shape == (n_factors * dim_i,)
    assert np.allclose(np.asarray(result_N), np.asarray(expected_N), rtol=1e-12, atol=1e-14)
    assert scale == pytest.approx(0.5333333333333333, rel=1e-12), "M=3, n_i=2 -> B(3,.5)/B(1,.5)"
    assert bool(manifold.is_in_manifold(result_N, c, atol=1e-10))


def test_beta_concat_does_not_leak_float64_from_the_scipy_beta_call():
    """A float32 input stays float32 under global x64.

    ``jax.scipy.special.beta`` returns a *strongly*-typed float64 scalar (unlike most scalar math,
    which stays weakly typed), so without an explicit cast the ratio silently promotes the whole
    computation. Covered for the layer path in test_dtype_respected_x64.py; pinned here on the
    manifold method itself, next to the value oracle that explains why the cast exists.
    """
    manifold = Poincare(dtype=jnp.float32)
    points_MD = jnp.array([[0.1, 0.2], [0.3, -0.1]], dtype=jnp.float32)

    assert manifold.beta_concat(points_MD, 1.0).dtype == jnp.float32


# =============================================================================================
# M1-14 — Lorentz boost (HoroPCA Fréchet-mean centering)
#
# tests/test_horopca.py checks that the boost sends the mean to the origin and preserves distances
# *after* ``proj_batch``, which re-normalizes onto the constraint surface and so hides an
# almost-Lorentz matrix. The algebraic invariants below are checked on the raw matrix.
# =============================================================================================


@pytest.mark.parametrize("c", CURVATURES)
def test_lorentz_boost_is_a_symmetric_lorentz_transformation(c: float):
    """BᵀJB = J with J = diag(-1, 1, …, 1), and B = Bᵀ (a *pure* boost, no rotation part).

    No ``proj`` anywhere: this is the defining identity of the Lorentz group, so a wrong
    ``gamma²/(1 + gamma)`` coefficient in the spatial block fails here even though the boosted
    points would still be re-projected onto the hyperboloid downstream.
    """
    manifold = Hyperboloid(dtype=F64)
    mu_A = manifold.proj(jnp.array([2.0, 0.3, -0.4, 0.5], dtype=F64), c)

    boost_AA = manifold.lorentz_boost(mu_A, c)

    boost_np = np.asarray(boost_AA)
    minkowski = np.diag([-1.0, 1.0, 1.0, 1.0])
    assert np.allclose(boost_np, boost_np.T, rtol=1e-12, atol=1e-14), "boost must be symmetric"
    assert np.allclose(boost_np.T @ minkowski @ boost_np, minkowski, rtol=1e-10, atol=1e-12)
    assert float(np.linalg.det(boost_np)) == pytest.approx(1.0, rel=1e-10), "proper (det = +1)"
    assert boost_np[0, 0] > 0.0, "orthochronous (preserves the time direction)"


@pytest.mark.parametrize("c", CURVATURES)
def test_lorentz_boost_sends_mu_to_the_origin_without_projection(c: float):
    """B @ mu == origin exactly, straight out of the matrix product."""
    manifold = Hyperboloid(dtype=F64)
    mu_A = manifold.proj(jnp.array([2.0, 0.3, -0.4, 0.5], dtype=F64), c)

    boosted_A = manifold.lorentz_boost(mu_A, c) @ mu_A

    assert np.allclose(np.asarray(boosted_A), np.asarray(manifold.create_origin(c, 3)), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("c", CURVATURES)
def test_lorentz_boost_inverse_is_the_boost_of_the_time_reflected_point(c: float):
    """The inverse boost is the boost of ``[mu_t, -mu_s]``: B(-v) @ B(v) == I, no ``proj``.

    This is the documented way to undo a HoroPCA centering; asserting it on the bare product keeps
    a projection from papering over an inverse that is only approximately right.
    """
    manifold = Hyperboloid(dtype=F64)
    mu_A = manifold.proj(jnp.array([2.0, 0.3, -0.4, 0.5], dtype=F64), c)
    mu_reflected_A = jnp.concatenate([mu_A[:1], -mu_A[1:]])

    boost_AA = manifold.lorentz_boost(mu_A, c)
    inverse_AA = manifold.lorentz_boost(mu_reflected_A, c)

    assert np.allclose(np.asarray(inverse_AA @ boost_AA), np.eye(4), rtol=1e-10, atol=1e-12)
    assert np.allclose(np.asarray(boost_AA @ inverse_AA), np.eye(4), rtol=1e-10, atol=1e-12)


def test_lorentz_boost_of_the_origin_is_the_identity():
    """The ``gamma -> 1`` limit is benign: boosting by the origin does nothing."""
    manifold = Hyperboloid(dtype=F64)
    c = 1.3

    boost_AA = manifold.lorentz_boost(manifold.create_origin(c, 3), c)

    assert np.allclose(np.asarray(boost_AA), np.eye(4), rtol=1e-12, atol=1e-14)


# =============================================================================================
# M1-11 — protocol conformance sweep
# =============================================================================================


@pytest.mark.parametrize(
    "manifold",
    [
        Euclidean(),
        Poincare(),
        Hyperboloid(),
        ProperVelocity(),
        Stereographic(),
        Klein(),
        HalfSpace(),
        ProductManifold((Poincare(), 2), (Hyperboloid(), 3)),
    ],
    ids=["Euclidean", "Poincare", "Hyperboloid", "ProperVelocity", "Stereographic", "Klein", "HalfSpace", "Product"],
)
def test_every_manifold_satisfies_the_manifold_protocol(manifold):
    """Every shipped manifold is a structural ``Manifold``.

    ``Manifold`` is the public type hint for "any manifold" across the layer and optimizer APIs, so
    a method renamed or dropped on one model silently narrows what those APIs accept.
    """
    assert isinstance(manifold, Manifold)


def test_manifold_protocol_rejects_a_non_manifold():
    """The protocol is not vacuous: an arbitrary object is not a ``Manifold``.

    ``runtime_checkable`` protocols only check method *presence*, so without this the sweep above
    would pass even if ``Manifold`` had been emptied of its members.
    """

    class NotAManifold:
        dtype = jnp.float32

    assert not isinstance(NotAManifold(), Manifold)
    assert not isinstance(object(), Manifold)


# =============================================================================================
# M1-12 — isometry-mapping gradients at degenerate inputs
#
# The model-conversion maps sit between every hybrid layer and its manifold. Each one divides or
# takes a square root at the origin or at the ball boundary, i.e. exactly where a naive
# implementation produces a NaN cotangent that no forward-value test can see.
# =============================================================================================

_DEGENERATE_CASES = [
    ("pv_to_poincare", iso.pv_to_poincare, jnp.zeros(3, dtype=F64)),
    ("poincare_to_pv", iso.poincare_to_pv, jnp.zeros(3, dtype=F64)),
    ("pv_to_hyperboloid", iso.pv_to_hyperboloid, jnp.zeros(3, dtype=F64)),
    ("hyperboloid_to_pv", iso.hyperboloid_to_pv, jnp.array([1.0, 0.0, 0.0, 0.0], dtype=F64)),
    ("poincare_to_hyperboloid", iso.poincare_to_hyperboloid, jnp.zeros(3, dtype=F64)),
    ("hyperboloid_to_poincare", iso.hyperboloid_to_poincare, jnp.array([1.0, 0.0, 0.0, 0.0], dtype=F64)),
    ("klein_to_poincare", iso.klein_to_poincare, jnp.zeros(3, dtype=F64)),
    ("poincare_to_klein", iso.poincare_to_klein, jnp.zeros(3, dtype=F64)),
    ("klein_to_hyperboloid", iso.klein_to_hyperboloid, jnp.zeros(3, dtype=F64)),
    ("hyperboloid_to_klein", iso.hyperboloid_to_klein, jnp.array([1.0, 0.0, 0.0, 0.0], dtype=F64)),
    ("klein_to_pv", iso.klein_to_pv, jnp.zeros(3, dtype=F64)),
    ("pv_to_klein", iso.pv_to_klein, jnp.zeros(3, dtype=F64)),
    # Half-space origin at c = 1: e_n/√c = (0, 0, 1).
    ("halfspace_to_poincare", iso.halfspace_to_poincare, jnp.array([0.0, 0.0, 1.0], dtype=F64)),
    ("poincare_to_halfspace", iso.poincare_to_halfspace, jnp.zeros(3, dtype=F64)),
    ("halfspace_to_hyperboloid", iso.halfspace_to_hyperboloid, jnp.array([0.0, 0.0, 1.0], dtype=F64)),
    ("hyperboloid_to_halfspace", iso.hyperboloid_to_halfspace, jnp.array([1.0, 0.0, 0.0, 0.0], dtype=F64)),
    ("halfspace_to_klein", iso.halfspace_to_klein, jnp.array([0.0, 0.0, 1.0], dtype=F64)),
    ("klein_to_halfspace", iso.klein_to_halfspace, jnp.zeros(3, dtype=F64)),
    ("halfspace_to_pv", iso.halfspace_to_pv, jnp.array([0.0, 0.0, 1.0], dtype=F64)),
    ("pv_to_halfspace", iso.pv_to_halfspace, jnp.zeros(3, dtype=F64)),
]


@pytest.mark.parametrize(("name", "fn", "x_at_origin"), _DEGENERATE_CASES, ids=[c[0] for c in _DEGENERATE_CASES])
def test_isometry_gradients_are_finite_at_the_origin(name: str, fn, x_at_origin):
    """Every model conversion has a finite, non-zero gradient at its own origin."""
    grad = jax.grad(lambda v: jnp.sum(fn(v, 1.0)))(x_at_origin)

    assert bool(jnp.all(jnp.isfinite(grad))), f"{name} has a non-finite gradient at the origin"
    assert float(jnp.sum(jnp.abs(grad))) > 0.0, f"{name} gradient collapsed to zero at the origin"


# c = 1, float64. Just inside the boundary the gap 1 - ‖x‖² is 2.0e-12, above the
# `_boundary_divisor_floor` (1.82e-12), so the floor does not bind there; exactly on it the gap is 0
# and only the floor keeps the divisor positive.
_BOUNDARY_POINTS = [(1.0 - 1e-12, 0.0), (1.0, 0.0)]
_BOUNDARY_IDS = ["inside", "on"]


@pytest.mark.parametrize("point", _BOUNDARY_POINTS, ids=_BOUNDARY_IDS)
def test_isometry_gradients_are_finite_at_the_poincare_boundary(point):
    """``poincare_to_pv`` blows up in value at ‖y‖ -> 1/√c but must keep a finite gradient.

    On the boundary the ``_boundary_divisor_floor`` on ``1 - c‖y‖²`` is what makes this hold;
    removing it turns the boundary cotangent into a NaN that propagates through any hybrid model
    touching the ball edge. The point just inside, where the floor does not bind, checks the
    unfloored divisor next to the boundary.
    """
    boundary_D = jnp.array(point, dtype=F64)

    grad = jax.grad(lambda v: jnp.sum(iso.poincare_to_pv(v, 1.0)))(boundary_D)

    assert bool(jnp.all(jnp.isfinite(grad)))


@pytest.mark.parametrize("point", _BOUNDARY_POINTS, ids=_BOUNDARY_IDS)
@pytest.mark.parametrize("fn", [iso.klein_to_pv, iso.klein_to_hyperboloid, iso.klein_to_poincare], ids=lambda f: f.__name__)
def test_isometry_gradients_are_finite_at_the_klein_boundary(fn, point):
    """The Klein maps divide by ``√(1 - c‖k‖²)``, whose derivative is infinite at ‖k‖ -> 1/√c.

    On the boundary the ``_boundary_divisor_floor`` on the gap keeps the cotangent finite, as it
    does for ``poincare_to_pv`` above; without it the gradient is NaN there. The point just inside,
    where the floor does not bind, checks the unfloored gap next to the boundary.
    """
    boundary_D = jnp.array(point, dtype=F64)

    grad = jax.grad(lambda v: jnp.sum(fn(v, 1.0)))(boundary_D)

    assert bool(jnp.all(jnp.isfinite(grad)))


@pytest.mark.parametrize("c", CURVATURES)
def test_pv_to_poincare_jacobian_matches_central_differences(c: float):
    """Autodiff Jacobian of ``pv_to_poincare`` vs a central-difference estimate.

    Anchors the derivative itself, not just its finiteness: a mapping whose forward pass is right
    but whose ``jnp.sqrt`` guard silently changes the local slope would pass every round-trip test
    in test_isometry_mappings.py and fail here.
    """
    x_D = jnp.array([0.4, -0.7, 0.25], dtype=F64)

    jacobian = np.asarray(jax.jacfwd(lambda v: iso.pv_to_poincare(v, c))(x_D))

    eps = 1e-6
    numeric = np.zeros_like(jacobian)
    for j in range(x_D.shape[0]):
        step = np.zeros(x_D.shape[0])
        step[j] = eps
        plus = np.asarray(iso.pv_to_poincare(x_D + jnp.asarray(step), c))
        minus = np.asarray(iso.pv_to_poincare(x_D - jnp.asarray(step), c))
        numeric[:, j] = (plus - minus) / (2.0 * eps)

    assert np.allclose(jacobian, numeric, rtol=1e-6, atol=1e-9)
    # Non-trivial map: the Jacobian is not a scaled identity at a generic off-axis point.
    off_diagonal = jacobian - np.diag(np.diag(jacobian))
    assert np.max(np.abs(off_diagonal)) > 1e-3


@pytest.mark.parametrize("c", CURVATURES)
def test_klein_to_poincare_jacobian_matches_central_differences(c: float):
    """Autodiff Jacobian of ``klein_to_poincare`` vs a central-difference estimate.

    Same check as for ``pv_to_poincare``: pins the slope through the floored ``√(1 - c‖k‖²)``,
    which no round-trip test sees. The point sits at ``√c‖k‖ = 0.42``, inside the Klein ball at
    every curvature and far from the floor.
    """
    x_D = jnp.array([0.4, -0.7, 0.25], dtype=F64) * (0.5 / np.sqrt(c))

    jacobian = np.asarray(jax.jacfwd(lambda v: iso.klein_to_poincare(v, c))(x_D))

    eps = 1e-6
    numeric = np.zeros_like(jacobian)
    for j in range(x_D.shape[0]):
        step = np.zeros(x_D.shape[0])
        step[j] = eps
        plus = np.asarray(iso.klein_to_poincare(x_D + jnp.asarray(step), c))
        minus = np.asarray(iso.klein_to_poincare(x_D - jnp.asarray(step), c))
        numeric[:, j] = (plus - minus) / (2.0 * eps)

    assert np.allclose(jacobian, numeric, rtol=1e-6, atol=1e-9)
    # Non-trivial map: the Jacobian is not a scaled identity at a generic off-axis point.
    off_diagonal = jacobian - np.diag(np.diag(jacobian))
    assert np.max(np.abs(off_diagonal)) > 1e-3


# =============================================================================================
# M1-15 — Hyperboloid ambient-chart stability: 250-digit Decimal oracles for dist / logmap
#
# Every ambient formula built on ``⟨x, y⟩_L = -x₀y₀ + ⟨x_s, y_s⟩`` subtracts two positive numbers
# of size ``e^(a+b)/(4c)`` to obtain ``cosh(θ)/c``, where ``a = √c·d₀(x)``, ``b = √c·d₀(y)`` and
# ``θ = √c·d(x, y)``. The surviving significand shrinks by ``e^(a + b - θ)`` — twice the Gromov
# product — so all precision is gone past ``ln(1/eps)``: 15.9 in float32, 36.0 in float64.
# The pre-fix ``dist`` returned 0.0015 for a true distance of 1.0 at radius 10 in float32, and
# ``logmap`` returned NaN from radius ~10 (f32) / ~20 (f64).
#
# Unlike the rest of this file these oracles run in BOTH dtypes: the whole point is how the error
# grows with the radius, and that is dtype-specific.
#
# The reference is a pure-stdlib ``decimal`` computation of ``d = arcosh(-c⟨x, y⟩_L)/√c`` and
# ``log_x(y) = (θ/sinh θ)·(y - cosh(θ)·x)`` at a precision chosen so the cancellation cannot
# reach the result. Three construction rules matter, and violating any of them measures input
# rounding instead of algorithm error:
#
#   1. the SPATIAL parts are float arrays (in the dtype under test) and the time coordinate is
#      derived from them IN Decimal, so the oracle's point is exactly on the manifold;
#   2. the shared direction ``e1`` has all components equal, so two points on the same ray
#      normalize to the same unit vector and the angle between them is exactly 0;
#   3. tolerances carry an explicit input-resolution term (see ``_hyperboloid_input_resolution``)
#      — one ulp of an ambient coordinate is worth a finite amount of geodesic length, and no
#      implementation reading only the ambient coordinates can beat it.
# =============================================================================================

_HYP_RADII = (0.01, 3.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0)
"""``√c·d₀`` of the first point. 80 is the last radius whose ``x₀ = cosh(80)`` fits float32."""

_HYP_CONFIGS = (
    # ("radial", Δ): second point further out along the SAME ray, √c·d = Δ.
    ("radial", 1e-6),
    ("radial", 1e-3),
    ("radial", 1.0),
    ("radial", 10.0),
    # ("angular", ψ): second point at the SAME radius, angle ψ at the origin.
    ("angular", 1e-3),
    ("angular", 0.1),
    ("angular", 1.0),
    ("angular", np.pi),
    # both at once
    ("generic", 0.5),
)


class _HyperboloidCase(NamedTuple):
    """One (x, y) pair plus its Decimal-oracle truth. See ``_hyperboloid_case``."""

    x_A: jnp.ndarray
    y_A: jnp.ndarray
    d_ref: float
    u_ref_A: np.ndarray  # log_x(y), Decimal oracle cast to float64
    resolution: float  # absolute geodesic uncertainty implied by one ulp of the inputs
    label: str


def _hyperboloid_basis(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal spatial directions; ``e1`` has all components equal.

    **This does not make a scaled pair collinear in the dtype under test**, and an earlier version
    of this docstring wrongly claimed it did. ``s1·e1`` and ``s2·e1`` are proportional in exact
    arithmetic, but each is *rounded independently* to the dtype, so the stored vectors are only
    proportional to within an ulp per component and ``fl(x_s/‖x_s‖)`` and ``fl(y_s/‖y_s‖)`` agree
    bit-for-bit only by luck. The angular term amplifies a 1-ulp disagreement by
    ``sqrt(r_x r_y) ~ e^((a+b)/2)/(2 sqrt(c))``, so past radius ~10 the coin flip decides whether a
    shared-ray assertion passes. Measured over radius 1..45 step 0.5 x ``c`` in {0.3, 1.0, 2.5} x
    ``dim`` in {2, 4, 5, 10, 15} (1335 cells, ``logs/2026-09-03_collinearity_tests/``): this
    construction resolves the pair in 84.2 % of cells on CPU and 62.6 % on an A100 in float32, and
    **91.0 % on both backends in float64** — the float64 misses are all past radius 25. It is an
    artifact of the construction, not of the library: the rounded inputs do not contain the angular
    information the assertion needs.

    Tests that need an exactly collinear pair must therefore build one, not scale one twice — see
    :func:`_hyperboloid_ray_pair`. The ``radial`` configurations of the oracle grid keep this
    construction on purpose: they compare against the Decimal oracle of the *stored* pair with the
    :func:`_hyperboloid_input_resolution` allowance, so they assert what the inputs contain rather
    than assuming collinearity.
    """
    e1 = np.ones(dim) / np.sqrt(dim)
    e2 = np.zeros(dim)
    e2[0], e2[1] = 1.0, -1.0
    e2 /= np.linalg.norm(e2)
    return e1, e2


def _hyperboloid_decimal_oracle(x_s: np.ndarray, y_s: np.ndarray, c: float, prec: int):
    """``(d, log_x(y))`` in ``prec``-digit decimal arithmetic, from the spatial parts alone.

    The time coordinates are derived here as ``x₀ = sqrt(1/c + Σx_s²)``, so the oracle's points are
    exactly on the manifold. ``arg = c·(x₀y₀ - ⟨x_s, y_s⟩) = -c⟨x, y⟩_L = cosh θ`` (note the sign),
    ``θ = ln(arg + sqrt(arg² - 1))``, ``d = θ/√c``, and ``log_x(y) = (θ/sinh θ)·(y - arg·x)``.
    """
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        c_d = decimal.Decimal(float(c))
        xs = [decimal.Decimal(float(v)) for v in x_s]
        ys = [decimal.Decimal(float(v)) for v in y_s]
        x0 = (1 / c_d + sum(v * v for v in xs)).sqrt()
        y0 = (1 / c_d + sum(v * v for v in ys)).sqrt()
        arg = c_d * (x0 * y0 - sum(a * b for a, b in zip(xs, ys, strict=True)))
        theta = (arg + (arg * arg - 1).sqrt()).ln() if arg > 1 else decimal.Decimal(0)
        d = theta / c_d.sqrt()
        if theta == 0:
            u = [decimal.Decimal(0)] * (len(xs) + 1)
        else:
            factor = theta / ((theta.exp() - (-theta).exp()) / 2)
            u = [factor * (y0 - arg * x0)] + [factor * (b - arg * a) for a, b in zip(xs, ys, strict=True)]
        return d, u, x0, y0


def _hyperboloid_input_resolution(a: float, b: float, c: float, d_ref: float, eps: float) -> float:
    """Absolute geodesic uncertainty of ``d(x, y)`` implied by one ulp of the ambient inputs.

    Two independent legs, both first-order perturbations of the haversine decomposition
    ``sinh(θ/2) = hypot(P, q)``:

    * **angular** — the unit directions ``x̂_s``, ``ŷ_s`` are only defined to ~eps per component, so
      the chord ``‖x̂_s - ŷ_s‖`` carries an absolute error ~eps and ``q = ½√c·√(r_x·r_y)·chord``
      carries ``q_eps = ½√c·√(r_x·r_y)·eps``. Propagating through ``S² = P² + q²`` gives
      ``(2·q·q_eps + q_eps²)/(√c·C·S)``. The quadratic term is what dominates for nearly collinear
      pairs at large radius, where the *fake* eps-angle can exceed the true one.
    * **radial** — one ulp of the time coordinate ``x₀`` perturbs ``P = sinh((a - b)/2)`` by ~eps/2,
      worth ``eps/(√c·C)`` of geodesic length.

    This is a property of the ambient chart, not of any implementation: at radius ``a`` an ambient
    coordinate has an ulp of ``eps·e^a``, and no function of ``(x, y)`` alone can resolve two points
    closer together than that. Cases where the bound exceeds 10% of the true distance are simply not
    representable and are skipped.
    """
    sqrt_c = np.sqrt(c)
    half = sqrt_c * d_ref / 2.0
    if half > 350.0 or d_ref == 0.0:
        return np.inf
    sinh_half, cosh_half = np.sinh(half), np.cosh(half)
    p = np.sinh((a - b) / 2.0)
    q = np.sqrt(max(sinh_half**2 - p * p, 0.0))
    r_x, r_y = np.sinh(a) / sqrt_c, np.sinh(b) / sqrt_c
    q_eps = 0.5 * sqrt_c * np.sqrt(r_x * r_y) * eps
    angular = (2.0 * q * q_eps + q_eps**2) / (sqrt_c * cosh_half * sinh_half)
    radial = eps / (sqrt_c * cosh_half)
    return float(angular + radial)


def _hyperboloid_case(a: float, kind: str, param: float, c: float, dim: int, dtype) -> _HyperboloidCase | None:
    """Build one oracle case, or ``None`` if it is not representable in ``dtype``."""
    if kind == "radial":
        b, psi = a + param, 0.0
    elif kind == "angular":
        b, psi = a, param
    else:
        b, psi = a + 1.0, param
    # Conservative float32 cap, just under the first thing that leaves the dtype: the polar frame's
    # u = x0 + r_x = e^a, which overflows past log(finfo.max) = 88.72. (cosh(a) itself survives to
    # log(2*finfo.max) = 89.42; cosh(88) = 8.3e37 is still finite.)
    if max(a, b) > 88.0:
        return None

    e1, e2 = _hyperboloid_basis(dim)
    sqrt_c = np.sqrt(c)
    x_s = np.asarray((np.sinh(a) / sqrt_c) * e1, dtype=dtype)
    direction = e1 if psi == 0.0 else np.cos(psi) * e1 + np.sin(psi) * e2
    y_s = np.asarray((np.sinh(b) / sqrt_c) * direction, dtype=dtype)
    if not (np.all(np.isfinite(x_s)) and np.all(np.isfinite(y_s))):
        return None

    prec = int(4.0 * max(a, b) / np.log(10.0)) + 40
    d_dec, u_dec, x0, y0 = _hyperboloid_decimal_oracle(x_s, y_s, c, prec)
    d_ref = float(d_dec)
    if d_ref == 0.0:
        return None
    x_A = np.concatenate([[float(x0)], x_s]).astype(dtype)
    y_A = np.concatenate([[float(y0)], y_s]).astype(dtype)
    u_ref_A = np.array([float(v) for v in u_dec])
    if not (np.all(np.isfinite(x_A)) and np.all(np.isfinite(y_A)) and np.all(np.isfinite(u_ref_A))):
        return None

    eps = float(np.finfo(dtype).eps)
    resolution = _hyperboloid_input_resolution(a, b, c, d_ref, eps)
    label = f"c={c} dim={dim} a={a} {kind}({param:g}) d={d_ref:.6g}"
    return _HyperboloidCase(jnp.asarray(x_A), jnp.asarray(y_A), d_ref, u_ref_A, resolution, label)


def _hyperboloid_cases(c: float, dtype):
    """Every representable, resolvable case of the (radius x configuration x dim) grid."""
    for dim in (2, 10):
        for a in _HYP_RADII:
            for kind, param in _HYP_CONFIGS:
                case = _hyperboloid_case(a, kind, param, c, dim, dtype)
                if case is None or case.resolution > 0.1 * case.d_ref:
                    continue
                yield case


_HYP_DTYPES = [(jnp.float32, 2e-6), (jnp.float64, 1e-13)]
_HYP_DTYPE_IDS = ["f32", "f64"]


@pytest.mark.parametrize(("dtype", "rtol"), _HYP_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_dist_matches_the_decimal_oracle(dtype, rtol: float, c: float):
    """``dist`` vs a 250-digit reference across radii 0.01 .. 80 and separations 1e-6 .. 2·radius.

    Measured worst case over the grid: 19% of the tolerance below (float64) and 14% (float32), i.e.
    a factor 5-7 of margin (was 30%/46% before the radial gap term was rewritten to subtract only
    the spatial radii). The pre-fix ``acosh(-c⟨x, y⟩_L)`` arm is wrong by 100% on most of this
    grid past radius 10 — it returns 0 wherever the clipped argument rounds to exactly 1.
    """
    manifold = Hyperboloid(dtype=dtype)
    n_checked = 0
    for case in _hyperboloid_cases(c, dtype):
        n_checked += 1
        d = float(manifold.dist(case.x_A, case.y_A, c))
        tol = rtol * case.d_ref + 4.0 * case.resolution
        assert abs(d - case.d_ref) <= tol, f"{case.label}: {d} vs {case.d_ref} (tol {tol})"
    assert n_checked >= 40, f"grid collapsed to {n_checked} cases"


@pytest.mark.parametrize(("dtype", "rtol"), _HYP_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_logmap_matches_the_decimal_oracle(dtype, rtol: float, c: float):
    """``logmap`` vs the same reference, scaled by ``‖u_ref‖∞``.

    The input-resolution term is weighted 8x more heavily than for ``dist``: the tangent vector is
    ``d·(cos φ·e_rad + sin φ·e_ang)``, and near a purely radial geodesic ``cos φ ≈ ±1``, so a
    *relative* perturbation of ``sinh(θ/2)`` lands on ``cos φ`` at full size while it reaches ``d``
    only after division by ``√c·C·d``.

    The weight is 64, twice the original 32, because the resolution model's angular leg assumes a
    chord error of ``eps``, while two unit vectors that are each normalized to within one ulp can
    differ by two ulps per component. Measured on ``c=1 dim=2 a=30 radial(10)`` in float64, where
    the true chord is 0: with jax 0.12 the eager ``ŷ = y_s/r_y`` rounds one ulp higher than with
    jax 0.9 (``0.7071067811865477`` against ``…476``), the computed chord becomes ``√2·eps``
    instead of ``eps/√2``, and the angular leg, quadratic in the chord error, doubles. That case
    then reaches 38x the resolution (119% of the old bound, 59% of this one); with jax 0.9 it
    reached 9.5x. Measured worst case with jax 0.9: 37% (float64) / 19% (float32) of the old tol.
    """
    manifold = Hyperboloid(dtype=dtype)
    for case in _hyperboloid_cases(c, dtype):
        u = np.asarray(manifold.logmap(case.y_A, case.x_A, c), dtype=np.float64)
        scale = float(np.max(np.abs(case.u_ref_A)))
        tol = (rtol + 64.0 * case.resolution / case.d_ref) * scale
        assert np.max(np.abs(u - case.u_ref_A)) <= tol, f"{case.label}: max|u - u_ref| too large"


@pytest.mark.parametrize(("dtype", "rtol"), _HYP_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_logmap_is_tangent_relative_to_its_own_scale(dtype, rtol: float, c: float):
    """``|⟨u, x⟩_L| / (‖u‖∞·‖x‖∞)`` stays at the rounding floor — a RELATIVE tangency test.

    An absolute ``atol`` on ``⟨u, x⟩_L`` is meaningless here: at radius 30 both ``u`` and ``x`` have
    ambient components of order 1e13, so a perfectly tangent vector still shows an inner product of
    order 1e10. No correct implementation passes an absolute test.

    This also pins that :func:`_logmap` does *not* call ``_tangent_proj``. Since bb0a170 that
    helper is ``v + c⟨x, v⟩_L·x`` — finite everywhere, no longer the division by a measured
    ``⟨x, x⟩_L`` that returned NaN from radius ~10 (float32) — but it is still the worse
    conditioned route: its one remaining ``_minkowski_inner`` cancels, so it can only reproduce
    the tangency already present in its input, while the frame-built vector is tangent by
    construction.
    """
    manifold = Hyperboloid(dtype=dtype)
    tang_rtol = 3e-7 if dtype is jnp.float32 else 5e-15
    for case in _hyperboloid_cases(c, dtype):
        u = np.asarray(manifold.logmap(case.y_A, case.x_A, c), dtype=np.float64)
        x = np.asarray(case.x_A, dtype=np.float64)
        assert np.all(np.isfinite(u)), f"{case.label}: logmap is not finite"
        inner = -u[0] * x[0] + float(np.dot(u[1:], x[1:]))
        relative = abs(inner) / (np.max(np.abs(u)) * np.max(np.abs(x)))
        tol = tang_rtol + 8.0 * case.resolution / case.d_ref
        assert relative <= tol, f"{case.label}: relative tangency {relative:.3e} > {tol:.3e}"


@pytest.mark.parametrize(("dtype", "rtol"), _HYP_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_tangent_norm_of_logmap_equals_dist(dtype, rtol: float, c: float):
    """``‖log_x(y)‖_x == d(x, y)`` wherever the ambient chart can still represent it.

    ``tangent_norm``'s own resolution limit is ``eps·√c·x₀`` *relative* — one power of ``x₀`` worse
    than ``dist``'s, because a tangent vector's ambient components are ``e^a`` times its Riemannian
    length, so the radial/angular split it needs is destroyed by input rounding first. Cases past
    ``eps·√c·x₀ > 0.05`` (radius ~28 in float64, ~13 in float32) are therefore skipped: they are
    not representable, not wrong. Within the representable range the measured worst case is 12%
    (float64) / 8.9% (float32) of the tolerance (was 30%/45% before the radial gap term was
    rewritten to subtract only the spatial radii).
    """
    manifold = Hyperboloid(dtype=dtype)
    eps = float(np.finfo(dtype).eps)
    n_checked = 0
    for case in _hyperboloid_cases(c, dtype):
        chart_limit = eps * np.sqrt(c) * float(case.x_A[0])
        if chart_limit > 0.05:
            continue
        n_checked += 1
        u = manifold.logmap(case.y_A, case.x_A, c)
        norm = float(manifold.tangent_norm(u, case.x_A, c))
        tol = rtol * case.d_ref + 4.0 * case.resolution + 4.0 * chart_limit * case.d_ref
        assert abs(norm - case.d_ref) <= tol, f"{case.label}: ‖log‖ = {norm} vs d = {case.d_ref}"
    assert n_checked >= 20, f"grid collapsed to {n_checked} cases"


@pytest.mark.parametrize(("dtype", "rtol"), _HYP_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_sqdist_matches_the_oracle_closed_form(dtype, rtol: float, c: float):
    """``d_L² = (2/c)·(cosh(√c·d) - 1)`` with ``d`` from the Decimal oracle (Law et al. 2019).

    Restricted to ``√c·d < 30`` so the closed form itself does not overflow; the point is the
    *identity*, and the cancellation being tested lives at every scale.
    """
    manifold = Hyperboloid(dtype=dtype)
    for case in _hyperboloid_cases(c, dtype):
        theta = np.sqrt(c) * case.d_ref
        if theta > 30.0:
            continue
        # 4·sinh²(θ/2)/c, not (2/c)(cosh θ - 1): the latter cancels for small θ (at θ = 1e-6 it
        # loses 12 digits) and would measure the reference's rounding, not the library's.
        expected = 4.0 * np.sinh(theta / 2.0) ** 2 / c
        got = float(manifold.sqdist(case.x_A, case.y_A, c))
        # d_L² = 4·S²/c, so its relative error is twice that of S = sinh(θ/2). Converting the
        # distance tolerance into an S tolerance costs a factor C/S = coth(θ/2): the same input
        # resolution buys a much tighter distance than it does a squared Lorentzian distance.
        sinh_half, cosh_half = np.sinh(theta / 2.0), np.cosh(theta / 2.0)
        rel = (rtol * case.d_ref + 4.0 * case.resolution) * np.sqrt(c) * cosh_half / sinh_half
        rel_floor = 16.0 * float(np.finfo(dtype).eps)  # plain rounding of the squaring itself
        assert got == pytest.approx(expected, rel=4.0 * rel + rel_floor, abs=1e-300)


@pytest.mark.parametrize(("dtype", "rtol"), _HYP_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_dist_is_bitwise_symmetric(dtype, rtol: float, c: float):
    """``d(x, y) == d(y, x)`` to the bit, on every grid case.

    The haversine form is symmetric by construction only if the two arguments enter symmetrically:
    ``P`` flips sign (and ``S = |hypot(P, q)|`` does not), ``chord`` and ``√r_x·√r_y`` are
    symmetric. A one-sided floor or a ``x₀/r_x`` factor leaking into the distance would break it.
    """
    manifold = Hyperboloid(dtype=dtype)
    for case in _hyperboloid_cases(c, dtype):
        forward = np.asarray(manifold.dist(case.x_A, case.y_A, c))
        backward = np.asarray(manifold.dist(case.y_A, case.x_A, c))
        assert np.array_equal(forward, backward), case.label


# ---------------------------------------------------------------------------------------------
# Configurations with an analytic answer — no oracle needed, so nothing can be circular.
# ---------------------------------------------------------------------------------------------


def _hyperboloid_point(a: float, c: float, direction: np.ndarray, dtype) -> jnp.ndarray:
    """Point at geodesic radius ``a/√c`` along the unit spatial ``direction``."""
    sqrt_c = np.sqrt(c)
    return jnp.asarray(np.concatenate([[np.cosh(a) / sqrt_c], (np.sinh(a) / sqrt_c) * direction]).astype(dtype))


def _hyperboloid_stored_radius(x_s: np.ndarray, c: float) -> float:
    """``√c·d₀`` of the point whose **stored** spatial part is ``x_s``, to float64 accuracy.

    ``arcsinh(√c·‖x_s‖)``, evaluated in float64 from the exact stored values, so it is the radius
    of the point the library is actually handed rather than of the real-arithmetic point it was
    meant to be. Relative accuracy ~1e-16, seven orders below the tolerances it is compared at.
    """
    s64 = np.asarray(x_s, dtype=np.float64)
    return float(np.arcsinh(np.sqrt(c) * np.sqrt(float(np.dot(s64, s64)))))


def _hyperboloid_ray_pair(a: float, log2_ratio: int, c: float, direction: np.ndarray, dtype):
    """Two points on one ray whose **stored** spatial parts are proportional *in float*, not just
    in the reals. Returns ``(x_A, y_A, a_stored, b_stored)`` with the two ``√c·d₀`` radii.

    ``x_s`` is the dtype rounding of ``sinh(a)/√c · direction`` — any value at all — and
    ``y_s = ldexp(x_s, log2_ratio)``, an exact power-of-two rescale: every mantissa is unchanged and
    only the exponent moves. That is what makes the pair collinear **by construction**:

    * ``safe_norm`` divides by ``max|v|``, and ``max|2^k·x_s| = 2^k·max|x_s|`` exactly, so the two
      max-scaled vectors that enter the sum of squares are related by the same exact power of two;
    * a float divide is *exponent-invariant* — ``fl((2^k·p)/(2^k·q)) == fl(p/q)`` — because the
      exact quotient is unchanged and the exponent is handled separately from the mantissa. So the
      two max-scaled vectors, hence ``sum(v²)``, hence ``sqrt`` of it, come back **bit-identical**,
      ``r_y = 2^k·r_x`` exactly, and ``x_hat = x_s/r_x`` and ``y_s/r_y`` are bit-identical again;
    * therefore ``chord = ‖x_hat - y_hat‖`` is **exactly 0**, ``q_angular`` is exactly 0, and
      ``dist`` reduces to ``2·arcsinh|P|/√c`` on the radial gap term alone — which is
      cancellation-free and well conditioned at every radius.

    Exponent invariance is the one step that needs measuring rather than assuming: XLA:GPU's float32
    divide is only *faithfully* rounded, and ``x/x != 1`` for 15.3 % of float32 values on an A100.
    Measured anyway (``logs/2026-09-03_collinearity_tests/divide_invariance_*.json``): **0 of
    200 000 x 7 exponent shifts** disagree, on CPU and on the A100, in both dtypes, and 0 of 12 000
    draws of the full ``safe_norm``-then-normalize chain. Faithful rounding costs correctness of the
    quotient, not invariance of it under a power-of-two rescale.

    Consequence for the caller: the radius ratio is fixed at ``2^k``, so the radius *difference* is
    ``arcsinh(2^k·sinh a) - a`` (→ ``k·ln 2`` as ``a`` grows) rather than a round number. Both radii
    are returned so the expected distance stays an analytic fact about the stored pair.

    Measured pass rate of ``dist == b_stored - a_stored`` at ``rel = 1e-6`` over the same 1335-cell
    grid as :func:`_hyperboloid_basis`: **100 % on CPU and on the A100, in both dtypes**, with
    ``chord == 0.0`` in every cell, against 84.2 % / 62.6 % (float32) and 91.0 % / 91.0 % (float64)
    for the twice-scaled construction. Worst relative error 3.8e-7 (float32) / 3.0e-15 (float64).
    """
    sqrt_c = np.sqrt(c)
    x_s = np.asarray((np.sinh(a) / sqrt_c) * direction, dtype=dtype)
    y_s = np.ldexp(x_s, log2_ratio).astype(dtype)  # exact: mantissas unchanged, exponent shifted
    assert np.all(np.isfinite(y_s)) and np.all(x_s != 0.0), f"ray pair not representable: a={a} c={c}"
    return (
        _hyperboloid_point_from_spatial(x_s, c, dtype),
        _hyperboloid_point_from_spatial(y_s, c, dtype),
        _hyperboloid_stored_radius(x_s, c),
        _hyperboloid_stored_radius(y_s, c),
    )


@pytest.mark.parametrize(("dtype", "rtol"), _HYP_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("a", [0.5, 5.0, 20.0, 45.0])
def test_hyperboloid_dist_on_a_shared_ray_is_the_radius_difference(dtype, rtol: float, c: float, a: float):
    """ψ = 0: ``d = |a - b|/√c`` exactly, at every radius. ψ = π: ``d = (a + b)/√c``.

    Both are one-dimensional facts about the geodesic through the origin, so they need no oracle at
    all — and they are precisely the configurations the cancelling ``acosh`` form gets worst, since
    the Gromov product ``a + b - θ`` equals ``2·min(a, b)`` on a shared ray.

    **The pair is collinear by construction, not by rounding luck.** Scaling one direction twice
    (``sinh(a)·e1`` and ``sinh(b)·e1``, each rounded on its own) leaves the two stored spatial parts
    proportional only to within an ulp, and the angular term amplifies that by
    ``sqrt(r_x r_y) ~ e^((a+b)/2)/(2 sqrt(c))`` — a coin flip past radius ~10 that this test used to
    ride, restricting float32 to ``a <= 5`` and passing at ``a = 45`` in float64 only for the
    particular ``c`` and ``dim`` in the parametrization. Measured over 1335 (radius x ``c`` x
    ``dim``) cells, that construction resolves the pair in 84.2 % of cells on CPU / 62.6 % on an
    A100 in float32 and 91.0 % on both in float64. :func:`_hyperboloid_ray_pair` instead makes the
    far point an exact power-of-two rescale of the near one, which forces ``chord`` to exactly 0
    through the divide's exponent invariance and leaves only the well-conditioned radial gap term:
    100 % of the same 1335 cells on CPU and on the A100, in both dtypes, so **both dtypes now run
    every radius** (``logs/2026-09-03_collinearity_tests/``).

    The price is that the radius ratio is fixed at 2, so the gap is ``arcsinh(2·sinh a) - a`` (0.86
    at ``a = 0.5``, → ``ln 2`` at large ``a``) rather than a round 1.5; both stored radii come back
    from the helper so the expected value stays an analytic fact about the pair on the sheet.
    """
    e1, _ = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    tol = max(rtol, 1e-6)

    x_A, y_A, a_stored, b_stored = _hyperboloid_ray_pair(a, 1, c, e1, dtype)
    # The construction's premise, asserted rather than assumed: with the two stored spatial parts an
    # exact power of two apart, ``_polar_frame``'s two unit directions are bit-identical, so there is
    # no fake angle for sqrt(r_x·r_y) to amplify. If this ever fires, the pair is not collinear in
    # the dtype and the two value assertions below are measuring luck again.
    assert float(_polar_frame(x_A, y_A, c).chord) == 0.0, "ray pair is not collinear in this dtype"

    same_ray = float(manifold.dist(x_A, y_A, c))
    assert same_ray == pytest.approx((b_stored - a_stored) / np.sqrt(c), rel=tol)

    # ψ = π: the far point mirrored through the origin. Negation is exact, so the mirrored spatial
    # part is still an exact power of two times ``-x_s`` and both radii are unchanged. This leg was
    # never the fragile one — ``chord ≈ 2`` there, so a 1-ulp direction error is not amplified.
    _, y_opposite_A, _, b_mirrored = _hyperboloid_ray_pair(a, 1, c, -e1, dtype)
    assert b_mirrored == b_stored
    opposite = float(manifold.dist(x_A, y_opposite_A, c))
    assert opposite == pytest.approx((a_stored + b_stored) / np.sqrt(c), rel=tol)


# The radius grid is per-dtype: float32 stops at 43, float64 keeps 45. A point at radius ``a`` has
# spatial coordinate ``sinh(a)/√c``, which at ``a = 45, c = 0.3`` is 3.2e19 — past the 1.845e19
# where a one-pass ``sum(x_s**2)`` overflows float32, so ``dist_0`` there is ``inf`` by policy (see
# the norm-policy section below). That band is the retired float32 overflow guard, so the radius
# moves to float64 rather than the assertion being loosened. 43.0 is the repo's existing float32
# radial ceiling (``tests/test_manifolds.py``). Tolerances are unchanged.
_ORIGIN_RADII = {
    jnp.float32: [1e-4, 1e-3, 1e-2, 0.5, 5.0, 20.0, 43.0],
    jnp.float64: [1e-4, 1e-3, 1e-2, 0.5, 5.0, 20.0, 45.0],
}
_ORIGIN_CASES = [(dtype, rtol, a) for dtype, rtol in _HYP_DTYPES for a in _ORIGIN_RADII[dtype]]
_ORIGIN_IDS = [
    f"{a:g}-{dtype_id}" for (dtype, _), dtype_id in zip(_HYP_DTYPES, _HYP_DTYPE_IDS, strict=True) for a in _ORIGIN_RADII[dtype]
]


@pytest.mark.parametrize(("dtype", "rtol", "a"), _ORIGIN_CASES, ids=_ORIGIN_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_dist_and_logmap_to_the_origin_match_the_origin_variants(dtype, rtol: float, c: float, a: float):
    """``dist(x, origin) == dist_0(x)`` and ``logmap(origin, x) == d·e_rad``.

    ``dist_0``/``logmap_0`` read the geodesic radius off the spatial part, which resolves it at
    every radius, so they are an independent reference for the general two-point code path. The log
    map to the origin must be exactly the inward unit radial direction scaled by the distance.

    The ``20·eps/a`` slack on the pairwise comparison (a no-op for ``a >~ 1``; ``dist_0`` is always
    held to the full tolerance against the analytic ``a/√c``) dates from when ``_polar_frame``
    formed ``u_x - u_y = (x₀ + r_x) - (y₀ + r_y)`` directly, losing ``eps·x₀`` and leaving an
    O(eps/a) relative error — 2.5e-4 at ``a = 1e-4`` in float32 and 5.4e-12 in float64, against a
    ``dist_0`` exact to 4.1e-8 / 0 there. With the gap read off the spatial radii the same cells
    measure 7.4e-8 (float32) and 7.9e-12 (float64), and the worst cell on the whole ``a`` grid is
    2.1e-7 (float32). What is left in float64 is no longer the gap but the ``MIN_NORM`` floor on
    ``r_y`` at the origin, worth ``½·MIN_NORM/a`` relative — 5e-12 at ``a = 1e-4``, which is why
    the float64 column does not fall to zero. The slack is kept as it is; it is now several orders
    wider than what either arm needs.
    """
    e1, _ = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    x_A = _hyperboloid_point(a, c, e1, dtype)
    origin_A = manifold.create_origin(c, 4)

    tight = max(rtol, 1e-6)
    pairwise_rel = max(tight, 20.0 * float(jnp.finfo(dtype).eps) / a)

    d = float(manifold.dist(x_A, origin_A, c))
    d_0 = float(manifold.dist_0(x_A, c))
    assert d_0 == pytest.approx(a / np.sqrt(c), rel=tight)
    assert d == pytest.approx(d_0, rel=pairwise_rel)
    assert d == pytest.approx(a / np.sqrt(c), rel=pairwise_rel)

    sqrt_c = np.sqrt(c)
    e_rad_A = -sqrt_c * np.concatenate([[np.sinh(a) / sqrt_c], (np.cosh(a) / sqrt_c) * e1])
    u = np.asarray(manifold.logmap(origin_A, x_A, c), dtype=np.float64)
    assert np.allclose(u, d * e_rad_A, rtol=max(rtol, 1e-6) * 10.0, atol=0.0)

    # The reverse direction uses an equivalent Cartesian chart, with independent rounding. Over
    # this whole grid the two charts differ by at most 2 ulps of the dtype (measured 0.50-1.71
    # ulps in float32, 0.50-1.90 in float64, most cells below 1 ulp) with no radius or curvature
    # trend -- worst 2.040e-07 (float32) and 4.213e-16 (float64), on GPU and CPU alike
    # (`logs/2026-09-10_v130_evidence_close/probe_logmap_origin_chart_gap.out`). The parametrized
    # rtol covers that on its own, so this carries no floor: a 1e-12 floor would only have
    # loosened the float64 arm from its 1e-13 to 1e-12.
    u0 = np.asarray(manifold.logmap(x_A, origin_A, c), dtype=np.float64)
    assert np.allclose(u0, np.asarray(manifold.logmap_0(x_A, c), dtype=np.float64), rtol=rtol, atol=0.0)


# ---------------------------------------------------------------------------------------------
# dist_0 / logmap_0 read the radius off the spatial part (WS-A follow-up to the pairwise fix).
#
# The ``acosh(√c·x₀)`` arm these replaced could not resolve a small radius at all: ``acosh``'s
# ``1 + 10·eps`` domain clamp flattened every float32 radius below ``sqrt(20·eps) = 1.5e-3`` onto
# that single value (54% error at 1e-3, 1500x at 1e-6), and above it ``x₀ = cosh(√c·d)/√c`` still
# only stores ``d`` to ``sqrt(eps)`` resolution.
# ---------------------------------------------------------------------------------------------

# Spatial radii spanning the formerly-unrepresentable regime (1e-8 … 1e-3) and the working range.
# The geodesic radius of such a point is ``arcsinh(√c·r)/√c ≤ 4.9/√c`` even at r = 40, so nothing
# here approaches a float32 overflow for the curvatures under test.
_DIST_0_RADII = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 5.0, 20.0, 40.0]
# Tighter than ``_HYP_DTYPES``: the arcsinh arm is accurate to ~1e-7 (float32) / ~3e-16 (float64)
# at every radius above, so there is no reason to allow the two-point arm's slack here.
_DIST_0_RTOL = {jnp.float32: 1e-6, jnp.float64: 1e-14}


def _hyperboloid_point_from_spatial(x_s: np.ndarray, c: float, dtype) -> jnp.ndarray:
    """Ambient point carrying ``x_s`` **unchanged**, with ``x₀`` completed from the constraint.

    ``x_s`` is expected to be already rounded to ``dtype``; float32 -> float64 -> float32
    round-trips exactly, so the stored spatial part is bit-identical to the one handed in. The
    constraint is evaluated in float64 because ``sum(x_s²)`` overflows float32 at spatial radius
    1.8e19 (geodesic radius ~45 at ``c = 1``) even though ``x₀`` itself is representable out to
    3.4e38 — the same limit that stops the library's own ``proj``/``expmap_0`` there.
    """
    s_64 = np.asarray(x_s, dtype=np.float64)
    x0 = np.sqrt(1.0 / c + float(np.dot(s_64, s_64)))
    return jnp.asarray(np.concatenate([[x0], s_64]).astype(dtype))


def _hyperboloid_point_at_spatial_radius(r: float, c: float, direction: np.ndarray, dtype) -> jnp.ndarray:
    """Point with spatial part ``r·direction``; ``x₀`` completed from the constraint.

    Its geodesic radius is ``arcsinh(√c·r)/√c`` — the value ``dist_0`` must return. Built from the
    spatial part rather than from ``cosh(a)``/``sinh(a)`` so the small radius survives the cast: at
    ``r = 1e-6`` the ``cosh`` time coordinate is 1.0 to the last float32 bit, which is exactly the
    information loss under test.
    """
    return _hyperboloid_point_from_spatial(r * direction, c, dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_dist_0_matches_the_arcsinh_closed_form_at_every_radius(dtype, c: float):
    """``dist_0(x) == arcsinh(√c‖x_s‖)/√c`` (slot 0) and its floored twin (slot 1).

    The identity is exact on the sheet, so this is an oracle rather than a cross-check: slot 1's
    own closed form is ``arcsinh(hypot(√c‖x_s‖, 20·eps))/√c``, which is the same number to well
    inside the tolerance once the radius clears the floor.
    """
    manifold = Hyperboloid(dtype=dtype)
    sqrt_c = np.sqrt(c)
    eps = float(jnp.finfo(dtype).eps)
    rtol = _DIST_0_RTOL[dtype]
    rng = np.random.default_rng(11)

    for r in _DIST_0_RADII:
        direction = rng.normal(size=8)
        direction /= np.linalg.norm(direction)
        x_A = _hyperboloid_point_at_spatial_radius(r, c, direction, dtype)

        expected = np.arcsinh(sqrt_c * r) / sqrt_c
        assert float(manifold.dist_0(x_A, c, version_idx=0)) == pytest.approx(expected, rel=rtol), f"r={r}"

        expected_floored = np.arcsinh(np.hypot(sqrt_c * r, 20.0 * eps)) / sqrt_c
        assert float(manifold.dist_0(x_A, c, version_idx=1)) == pytest.approx(expected_floored, rel=rtol), f"r={r}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_logmap_0_is_the_radius_along_the_input_direction(dtype, c: float):
    """``log_0(x) = [0, d₀(x)·x̂_s]``: time slot exactly 0, direction preserved, norm ``= dist_0``."""
    manifold = Hyperboloid(dtype=dtype)
    sqrt_c = np.sqrt(c)
    rtol = _DIST_0_RTOL[dtype]
    rng = np.random.default_rng(12)

    for r in _DIST_0_RADII:
        direction = rng.normal(size=8)
        direction /= np.linalg.norm(direction)
        x_A = _hyperboloid_point_at_spatial_radius(r, c, direction, dtype)

        v_A = np.asarray(manifold.logmap_0(x_A, c), dtype=np.float64)
        assert v_A[0] == 0.0, f"r={r}: log_0 must be tangent at the origin, so its time slot is 0"

        norm = float(np.linalg.norm(v_A[1:]))
        assert norm == pytest.approx(np.arcsinh(sqrt_c * r) / sqrt_c, rel=rtol), f"r={r}"
        assert np.allclose(v_A[1:] / norm, direction, rtol=rtol, atol=rtol), f"r={r}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
def test_hyperboloid_logmap_0_inverts_expmap_0_across_the_paper_radius_grid(dtype):
    """``log_0(exp_0(v)) == v`` at every radius on the paper grid, dim 8.

    Pre-fix float32 medians were 1.5e3 at ``r = 1e-6`` and 5.4e-1 at ``r = 1e-3`` — the round trip
    did not merely lose precision, it returned a different point. The float64 tolerance is pinned
    two orders below the measured median (1.4e-16) rather than at the plan's 1e-13.
    """
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    rtol = 1e-6 if dtype == jnp.float32 else 1e-14
    rng = np.random.default_rng(13)

    for r in (1e-3, 1e-2, 0.1, 1.0, 5.0, 10.0, 20.0):
        directions_ND = rng.normal(size=(64, 8))
        directions_ND /= np.linalg.norm(directions_ND, axis=-1, keepdims=True)
        v_NA = jnp.asarray(np.concatenate([np.zeros((64, 1)), r * directions_ND], axis=-1).astype(dtype))

        points_NA = jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_NA, c)
        back_NA = jax.vmap(manifold.logmap_0, in_axes=(0, None))(points_NA, c)

        residual_N = np.linalg.norm(np.asarray(back_NA - v_NA, dtype=np.float64), axis=-1) / r
        assert float(np.median(residual_N)) < rtol, f"r={r}: median relative round-trip error"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("a", [5.0, 30.0])
def test_hyperboloid_dist_is_exactly_zero_with_an_exactly_zero_gradient_at_coincidence(dtype, a: float):
    """``d(x, x) == 0`` and ``∇d(x, x) == 0`` bit for bit, at any radius.

    The haversine form gets this for free — ``P`` and ``chord`` are both exactly 0 — so the
    ``where(x == y, 0.0, ...)`` guard the ``acosh`` arm needs is gone. That guard only ever fixed
    the *forward* value; the gradient still had to survive ``acosh'`` near its pole.
    """
    e1, _ = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    c = 1.3
    x_A = _hyperboloid_point(a, c, e1, dtype)

    assert float(manifold.dist(x_A, x_A, c)) == 0.0
    assert float(manifold.sqdist(x_A, x_A, c)) == 0.0
    grad = np.asarray(jax.grad(lambda p: manifold.dist(p, x_A, c))(x_A))
    assert np.all(grad == 0.0), grad


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_dist_gradient_at_the_origin_is_the_inward_unit_direction(dtype, c: float):
    """At ``x`` = origin, ``∇_{x_s} d(x, y) = -ŷ_s`` with ``|∇| = 1``.

    This is the test that pins the ``MIN_NORM`` *floor* on the spatial radius (rather than an
    exact-zero ``where``): at the origin ``q ∝ √MIN_NORM`` while ``∂chord/∂x_s ∝ 1/MIN_NORM``, and
    ``∂S/∂q = q/S`` restores the last ``√MIN_NORM``. The floors cancel exactly and the gradient is
    floor-independent. An exact-zero guard would return 0 here and freeze every parameter
    initialized at the origin.
    """
    e1, _ = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    origin_A = manifold.create_origin(c, 4)
    y_A = _hyperboloid_point(2.0, c, e1, dtype)

    grad = np.asarray(jax.grad(lambda p: manifold.dist(p, y_A, c))(origin_A), dtype=np.float64)

    assert np.all(np.isfinite(grad))
    assert np.allclose(grad[1:], -e1, rtol=1e-5, atol=1e-6)
    assert float(np.linalg.norm(grad[1:])) == pytest.approx(1.0, rel=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", [0.1, 1.0])
def test_hyperboloid_gyro_bias_at_the_origin_has_a_nonzero_jacobian(dtype, c: float):
    """A zero-initialized gyro-bias must receive gradient. On 1.1.2 it received exactly none.

    ``x ⊕ exp_0([0, b])`` goes through ``_logmap_0``, whose ``dist_0`` carried a bitwise
    ``where(x == origin, 0, ...)`` guard. At ``b = 0`` the guard selected the constant branch, so
    ``∂(x ⊕ ·)/∂b`` was the **exactly zero matrix** in both dtypes (measured Frobenius norm 0.0,
    float32 and float64), freezing every origin-initialized hyperboloid gyro-bias at its init
    value — ``hyperboloid_linear.py``, ``hyperboloid_conv.py`` and both Busemann FC layers.
    With the radius read off the spatial part the guard is gone; the same Jacobian now has
    Frobenius norm 3.2806 for the point below at ``c = 1``.
    """
    manifold = Hyperboloid(dtype=dtype)
    dim = 8
    rng = np.random.default_rng(0)
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction)
    x_A = _hyperboloid_point(1.0, c, direction, dtype)  # on-sheet, geodesic radius 1

    def biased(b_D):
        bias_pt_A = manifold.expmap_0(jnp.concatenate([jnp.zeros((1,), b_D.dtype), b_D]), c)
        return manifold.addition(x_A, bias_pt_A, c)

    jac_AD = np.asarray(jax.jacfwd(biased)(jnp.zeros((dim,), dtype=dtype)), dtype=np.float64)
    assert np.all(np.isfinite(jac_AD))
    assert float(np.linalg.norm(jac_AD)) > 0.0, "zero-initialized gyro-bias receives no gradient"

    # The companion guarantee: dist_0's own gradient at the origin must stay finite for both
    # arms (safe_norm / safe_hypot give an exactly-zero, hence finite, VJP there).
    origin_A = manifold.create_origin(c, dim)
    for version_idx in (0, 1):
        g_A = jax.grad(lambda p, v=version_idx: manifold.dist_0(p, c, version_idx=v))(origin_A)
        assert bool(jnp.all(jnp.isfinite(g_A))), f"non-finite dist_0 gradient at the origin, slot {version_idx}"


_EXPMAP_ORIGIN_JACOBIAN_ATOL = {jnp.float32: 1e-6, jnp.float64: 1e-12}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", [0.1, 0.3, 1.0, 2.5])
def test_hyperboloid_expmap_at_the_origin_has_the_identity_jacobian(dtype, c: float):
    """``d exp_0`` at the zero tangent is the identity on the spatial block, for every curvature.

    Pins the sinhc at the floored zero tangent to 1 rather than ``√c``: the divisor of
    ``sinh(t)/t`` carried a second ``MIN_NORM`` floor that the numerator did not, so for ``c < 1``
    the whole spatial Jacobian came out ``√c·I`` (0.32·I at ``c = 0.1``).
    """
    manifold = Hyperboloid(dtype=dtype)
    dim = 5  # ambient dim 6
    atol = _EXPMAP_ORIGIN_JACOBIAN_ATOL[dtype]
    zero_A = jnp.zeros((dim + 1,), dtype=dtype)
    # The time row and column are zero: `_proj` rebuilds the time slot from the spatial part, so it
    # does not respond to a first-order spatial perturbation and ignores the tangent's time slot.
    expected_AA = np.diag([0.0] + [1.0] * dim)

    jac_AA = np.asarray(jax.jacfwd(lambda v_A: manifold.expmap_0(v_A, c))(zero_A), dtype=np.float64)
    np.testing.assert_allclose(jac_AA, expected_AA, atol=atol)

    origin_A = manifold.create_origin(c, dim)
    jac_at_origin_AA = np.asarray(jax.jacfwd(lambda v_A: manifold.expmap(v_A, origin_A, c))(zero_A), dtype=np.float64)
    np.testing.assert_allclose(jac_at_origin_AA, expected_AA, atol=atol)


# ---------------------------------------------------------------------------------------------
# The pairwise radial gap is built from the spatial radii too (A6 follow-up to the origin chart).
#
# ``_polar_frame`` needs ``u_x - u_y`` with ``u = x₀ + ‖x_s‖``. Forming that difference directly
# throws away ``eps·x₀``, which near the origin is the whole answer; the identity
# ``x₀ - y₀ = (r_x² - r_y²)/(x₀ + y₀)`` moves the subtraction onto the spatial radii, where it is
# Sterbenz-exact. The two tests below pin the near-origin regime the fix targets.
# ---------------------------------------------------------------------------------------------

_PAIRWISE_ORIGIN_RTOL = {jnp.float32: 1e-6, jnp.float64: 1e-13}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("r", [1e-6, 1e-4, 1e-2])
def test_hyperboloid_pairwise_dist_to_the_origin_matches_dist_0_near_the_origin(dtype, c: float, r: float):
    """``dist(x, origin) == dist_0(x)`` inside the radius where the ambient chart stops resolving.

    ``dist_0`` reads ``arcsinh(√c‖x_s‖)/√c`` off the spatial part and is exact here, so it is an
    independent oracle for the two-point path. With ``u_x - u_y`` formed directly this fails in
    float32 by 4.6e-2 relative at ``r = 1e-6``, 1.4e-4 at 1e-4 and 9.8e-6 at 1e-2 — the ``eps·x₀``
    that the subtraction discards, divided by a gap of size ``r``. Reading the gap off the spatial
    radii brings all three to ≤1.9e-7 relative (measured over the three curvatures here; ≤3.1e-7
    over the wider probe grid).

    The point is built from its spatial part, never from ``cosh(a)``: at ``r = 1e-6`` the time
    coordinate is 1.0 to the last float32 bit, which is precisely the information the pairwise arm
    used to depend on.

    The tolerance carries an absolute ``MIN_NORM`` term, and it is the **float32** arm that this
    test discriminates. At ``y`` exactly at the origin ``r_y`` hits the ``MIN_NORM`` floor that
    :func:`_polar_frame` needs for its origin gradient, and the resulting angular term
    ``q = ½√c·√(r_x·MIN_NORM)`` adds ``½·MIN_NORM/r_x`` *relative* — a flat ``MIN_NORM/(2√c)`` ≈
    5e-16 of absolute distance, independent of the gap term and present before and after this fix.
    That floor sits above the float64 rtol at these radii but three to seven orders below the
    float32 one, so only the float32 assertions can fail on the gap term.
    """
    manifold = Hyperboloid(dtype=dtype)
    rng = np.random.default_rng(21)
    direction = rng.normal(size=8)
    direction /= np.linalg.norm(direction)
    x_A = _hyperboloid_point_at_spatial_radius(r, c, direction, dtype)
    origin_A = manifold.create_origin(c, 8)

    d = float(manifold.dist(x_A, origin_A, c))
    d_0 = float(manifold.dist_0(x_A, c))
    analytic = np.arcsinh(np.sqrt(c) * r) / np.sqrt(c)
    tol = _PAIRWISE_ORIGIN_RTOL[dtype] * d_0 + MIN_NORM
    assert abs(d - d_0) <= tol, f"dist(x, origin) = {d} vs dist_0 = {d_0} (tol {tol})"
    # ...and against the analytic value too, so this cannot pass by two matching wrong answers.
    assert abs(d - analytic) <= tol, f"dist(x, origin) = {d} vs arcsinh form {analytic} (tol {tol})"


@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_pairwise_dist_between_two_nearby_near_origin_points_is_float32_exact(c: float):
    """Two points at spatial radius 1e-3, a separation of ~1e-3 apart: float32 within 1e-6 of float64.

    Neither point is at the origin, so the ``MIN_NORM`` floor of the previous test is absent and the
    gap term is the only thing under test. The float64 evaluation of the *same* float32 inputs is
    the reference — it isolates the algorithm from the input rounding, which at this radius is
    ~1e-4 relative. Directly subtracting ``u_x - u_y`` puts the float32 answer 3.3e-5 off here;
    from the spatial radii it is 1.5e-7 (worst over the three curvatures).

    The float64 leg builds its own float64 points (so the float32 ``x₀`` cannot leak in) and goes
    against the 60-digit ``Decimal`` oracle, which is what makes this test non-vacuous in that
    dtype: the direct subtraction is off by up to 9.4e-14 relative there, against ≤4.4e-16 from the
    spatial radii.
    """
    rng = np.random.default_rng(22)
    d1 = rng.normal(size=8)
    d1 /= np.linalg.norm(d1)
    d2 = rng.normal(size=8)
    d2 /= np.linalg.norm(d2)

    r, sep = 1e-3, 1e-3
    x_s = r * d1
    y_s = x_s + sep * d2

    x_32 = _hyperboloid_point_from_spatial(x_s, c, jnp.float32)
    y_32 = _hyperboloid_point_from_spatial(y_s, c, jnp.float32)
    # Same numbers, evaluated in float64: any difference is the float32 arithmetic, not the input.
    x_64 = jnp.asarray(np.asarray(x_32, dtype=np.float64))
    y_64 = jnp.asarray(np.asarray(y_32, dtype=np.float64))

    got = float(Hyperboloid(dtype=jnp.float32).dist(x_32, y_32, c))
    reference = float(Hyperboloid(dtype=jnp.float64).dist(x_64, y_64, c))
    assert reference > 0.0
    assert abs(got - reference) / reference < 1e-6

    # And the float64 arm itself, on float64 points, against a reference that shares no arithmetic
    # with it: the Decimal oracle derives x₀ from the spatial part in 60-digit precision.
    x_f64 = _hyperboloid_point_from_spatial(x_s, c, jnp.float64)
    y_f64 = _hyperboloid_point_from_spatial(y_s, c, jnp.float64)
    got_64 = float(Hyperboloid(dtype=jnp.float64).dist(x_f64, y_f64, c))
    exact = float(_hyperboloid_decimal_oracle(np.asarray(x_f64[1:]), np.asarray(y_f64[1:]), c, 60)[0])
    assert abs(got_64 - exact) / exact < 1e-14


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("a", [2.0, 8.0, 10.0, 30.0, 45.0])
def test_hyperboloid_dist_and_logmap_derivatives_stay_finite_and_bounded(dtype, a: float):
    """``|∇_x d|∞ ≤ 1`` and a finite ``logmap`` Jacobian, out to radius 45 in both dtypes.

    The distance is 1-Lipschitz in the Riemannian metric; in the ambient chart the metric only
    contracts, so the ambient gradient can never exceed 1 in magnitude. A NaN or an exploding
    entry here is the signature of the old ``acosh``/``_minkowski_inner`` path, which returns NaN
    gradients from radius ~10 in float32.
    """
    e1, e2 = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    x_A = _hyperboloid_point(a, c, e1, dtype)
    y_A = _hyperboloid_point(a, c, np.cos(0.3) * e1 + np.sin(0.3) * e2, dtype)

    grad = np.asarray(jax.grad(lambda p: manifold.dist(p, y_A, c))(x_A), dtype=np.float64)
    assert np.all(np.isfinite(grad))
    assert np.max(np.abs(grad)) <= 1.0 + 1e-5

    jac = jax.jacobian(lambda p: manifold.logmap(y_A, p, c))(x_A)
    assert bool(jnp.all(jnp.isfinite(jac))), f"logmap Jacobian is not finite at radius {a}"
    jac_y = jax.jacobian(lambda p: manifold.logmap(p, x_A, c))(y_A)
    assert bool(jnp.all(jnp.isfinite(jac_y)))


@pytest.mark.parametrize("a", [1.0, 4.0, 8.0])
def test_hyperboloid_dist_gradient_agrees_between_float32_and_float64(a: float):
    """The float32 gradient tracks the float64 one where float32 can still represent the geometry."""
    e1, e2 = _hyperboloid_basis(4)
    c = 1.0
    y_dir = np.cos(0.7) * e1 + np.sin(0.7) * e2

    grads = {}
    for dtype in (jnp.float32, jnp.float64):
        manifold = Hyperboloid(dtype=dtype)
        x_A = _hyperboloid_point(a, c, e1, dtype)
        y_A = _hyperboloid_point(a + 0.5, c, y_dir, dtype)
        grads[dtype] = np.asarray(jax.grad(lambda p, m=manifold, y=y_A: m.dist(p, y, c))(x_A), dtype=np.float64)

    scale = np.max(np.abs(grads[jnp.float64]))
    assert np.max(np.abs(grads[jnp.float32] - grads[jnp.float64])) <= 2e-5 * scale


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
def test_hyperboloid_smoothened_arm_has_a_strictly_positive_floor(dtype):
    """version_idx 1 never returns 0, and equals the plain arm everywhere above its floor.

    The floor is ``2·arcsinh(10·eps)/√c``: 2.4e-6 in float32, 4.4e-15 in float64. It is applied in
    quadrature (``hypot(S, ε)``), not through ``smooth_clamp_min``, whose ``log(2)/β`` softplus
    remainder would shift *every* distance in the working range by ~0.028.
    """
    e1, e2 = _hyperboloid_basis(3)
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    x_A = _hyperboloid_point(2.0, c, e1, dtype)

    floor = float(manifold.dist(x_A, x_A, c, version_idx=1))
    expected_floor = 2.0 * np.arcsinh(10.0 * float(jnp.finfo(dtype).eps))
    assert floor > 0.0
    assert floor == pytest.approx(expected_floor, rel=1e-5)

    y_A = _hyperboloid_point(2.0, c, np.cos(0.4) * e1 + np.sin(0.4) * e2, dtype)
    assert float(manifold.dist(x_A, y_A, c, version_idx=1)) == pytest.approx(
        float(manifold.dist(x_A, y_A, c, version_idx=0)), rel=1e-6
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_dist_0_smoothened_arm_has_a_strictly_positive_floor(dtype, c: float):
    """``dist_0(origin, version_idx=1)`` equals ``arcsinh(20·eps)/√c``, and slot 0 is exactly 0.

    2.4e-6 (float32) / 4.4e-15 (float64) at ``c = 1`` — first-order the pairwise smoothened arm's
    ``2·arcsinh(10·eps)/√c``, so the two agree on what "never exactly zero" means. The old
    ``smooth_clamp_min`` approach put the floor at 0.16632/√c instead, i.e. 80% error at a true
    radius of 0.1, in **both** dtypes.
    """
    manifold = Hyperboloid(dtype=dtype)
    origin_A = manifold.create_origin(c, 8)

    floor = float(manifold.dist_0(origin_A, c, version_idx=1))
    expected_floor = float(np.arcsinh(20.0 * float(jnp.finfo(dtype).eps)) / np.sqrt(c))
    assert floor > 0.0
    assert floor == pytest.approx(expected_floor, rel=1e-6)

    # The plain arm has a hard zero at the origin (safe_norm returns exactly 0 there).
    assert float(manifold.dist_0(origin_A, c, version_idx=0)) == 0.0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
def test_hyperboloid_dist_obeys_the_triangle_inequality_at_radius_30(dtype):
    """Random triples deep in the formerly-broken regime still satisfy ``d(x,z) ≤ d(x,y) + d(y,z)``.

    At radius 30 the pre-fix float32 ``dist`` returned 0 for most pairs, which passes the triangle
    inequality vacuously — so this is paired with a check that the distances are not degenerate.
    """
    rng = np.random.default_rng(0)
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    for _ in range(20):
        pts = []
        for _ in range(3):
            direction = rng.normal(size=4)
            direction /= np.linalg.norm(direction)
            pts.append(_hyperboloid_point(30.0, c, direction, dtype))
        d_xy = float(manifold.dist(pts[0], pts[1], c))
        d_yz = float(manifold.dist(pts[1], pts[2], c))
        d_xz = float(manifold.dist(pts[0], pts[2], c))
        assert d_xz <= d_xy + d_yz + 1e-4 * max(1.0, d_xz)
        assert d_xy > 1.0, "distances collapsed — the regime is not being exercised"


def test_hyperboloid_dist_matches_the_oracle_at_tiny_curvature():
    """c = 1e-6: the ``√c`` factors are 1e-3 apart from 1, which a c-independent bug hides.

    ``√c·d₀ = 10`` here means a *geodesic* radius of 1e4 and a spatial radius of ~1.1e7 — the one
    corner of the parameter space where the ``1/√c`` scaling and the exponential growth pull in
    opposite directions.
    """
    c = 1e-6
    case = _hyperboloid_case(10.0, "angular", 0.3, c, 4, np.float64)
    assert case is not None
    manifold = Hyperboloid(dtype=jnp.float64)
    d = float(manifold.dist(case.x_A, case.y_A, c))
    assert abs(d - case.d_ref) <= 1e-13 * case.d_ref + 4.0 * case.resolution


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
def test_hyperboloid_dist_and_logmap_are_jit_and_vmap_clean(dtype):
    """Jitted == eager for the new arms, and a vmapped call equals the Python loop to one ulp.

    ``version_idx`` is static, so the switch must be resolved at trace time; the frame is a
    ``NamedTuple`` (a pytree), which is what keeps it traceable at all.

    The vmapped ``dist`` is compared to one ulp, not bitwise: with jax 0.12 (not 0.9) the batched
    float64 distance at radius 5 comes out one ulp above the eager one (``7.069482043668053``
    against ``…052``; no NaN, no sign change), while jit stays bit-identical.
    """
    e1, e2 = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    xs = jnp.stack([_hyperboloid_point(a, c, e1, dtype) for a in (0.5, 5.0, 12.0)])
    ys = jnp.stack([_hyperboloid_point(a + 0.3, c, np.cos(0.4) * e1 + np.sin(0.4) * e2, dtype) for a in (0.5, 5.0, 12.0)])

    for version_idx in (0, 1):
        eager = np.array([float(manifold.dist(x, y, c, version_idx=version_idx)) for x, y in zip(xs, ys, strict=True)])
        jitted = jax.jit(manifold.dist, static_argnames=["version_idx"])
        assert np.array_equal(
            np.array([float(jitted(x, y, c, version_idx=version_idx)) for x, y in zip(xs, ys, strict=True)]), eager
        )
        batched = jax.vmap(manifold.dist, in_axes=(0, 0, None, None))(xs, ys, c, version_idx)
        batched_np = np.asarray(batched)
        eager_np = eager.astype(batched_np.dtype)
        assert np.all(np.abs(batched_np - eager_np) <= np.spacing(np.abs(eager_np))), (batched_np, eager_np)

    logs_eager = np.stack([np.asarray(manifold.logmap(y, x, c)) for x, y in zip(xs, ys, strict=True)])
    logs_vmap = np.asarray(jax.vmap(manifold.logmap, in_axes=(0, 0, None))(ys, xs, c))
    assert np.allclose(logs_vmap, logs_eager, rtol=1e-6, atol=0.0)
    assert np.allclose(np.asarray(jax.jit(manifold.logmap)(ys[0], xs[0], c)), logs_eager[0], rtol=1e-6, atol=0.0)


def test_hyperboloid_dist_survives_the_last_representable_float32_radius():
    """Radius 85 (``x₀ = 4.1e36``, one step below float32's 3.4e38 ceiling) computes cleanly.

    The intermediate ``√u_x·√u_y`` is 8e36 here, while the "simplification" ``√(u_x·u_y)`` would
    need 6.4e73 and overflow. Beyond representability (``x₀`` already inf) the result must be inf,
    never NaN — an inf stays visible, a NaN poisons every parameter it reaches.
    """
    e1, e2 = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=jnp.float32)
    c = 1.0
    x_A = _hyperboloid_point(85.0, c, e1, jnp.float32)
    y_A = _hyperboloid_point(84.0, c, np.cos(0.5) * e1 + np.sin(0.5) * e2, jnp.float32)
    assert np.isfinite(float(x_A[0])) and float(x_A[0]) > 1e36

    d = float(manifold.dist(x_A, y_A, c))
    assert np.isfinite(d)
    assert d == pytest.approx(85.0 + 84.0 - 2.0 * np.log(1.0 / np.sin(0.25)), rel=1e-3)

    overflowed_A = x_A.at[0].set(jnp.inf)
    d_inf = float(manifold.dist(overflowed_A, y_A, c))
    assert np.isinf(d_inf), f"expected inf for an unrepresentable point, got {d_inf}"


# ---------------------------------------------------------------------------------------------
# tangent_norm: the ambient Minkowski norm is wrong by 100% on unit tangent vectors at radius 10.
# ---------------------------------------------------------------------------------------------


def _ambient_lorentz_norm(v: np.ndarray) -> float:
    """The pre-fix body: ``sqrt(clip(-v₀² + ‖v_s‖², 0) + MIN_NORM²)``, which ignores ``x`` entirely."""
    return float(np.sqrt(max(-(v[0] ** 2) + float(np.dot(v[1:], v[1:])), 0.0) + 1e-15**2))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("a", [0.5, 4.0, 8.0, 12.0])
def test_hyperboloid_tangent_norm_is_one_on_exactly_unit_tangent_vectors(dtype, c: float, a: float):
    """``‖e_rad‖_x = ‖e_ang‖_x = ‖(e_rad + e_ang)/√2‖_x = 1``, built analytically.

    The frame vectors are unit by construction (``⟨e_rad, e_rad⟩_L = c·(x₀² - r_x²) = 1``), so this
    needs no oracle. Eliminating ``v₀`` through the tangency condition costs one power of ``x₀`` in
    the error instead of two, which is the entire fix.
    """
    e1, e2 = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    sqrt_c = np.sqrt(c)
    x_A = _hyperboloid_point(a, c, e1, dtype)
    e_rad = -sqrt_c * np.concatenate([[np.sinh(a) / sqrt_c], (np.cosh(a) / sqrt_c) * e1])
    e_ang = np.concatenate([[0.0], e2])

    tol = 1e-4 if dtype is jnp.float32 else 1e-9
    for v_np in (e_rad, e_ang, (e_rad + e_ang) / np.sqrt(2.0)):
        v = jnp.asarray(v_np.astype(dtype))
        assert float(manifold.tangent_norm(v, x_A, c)) == pytest.approx(1.0, abs=tol)


def test_hyperboloid_tangent_norm_beats_the_ambient_minkowski_form_at_large_radius():
    """Regression pin: at radius 20 the ambient form collapses to the ``MIN_NORM`` floor.

    ``-v₀² + ‖v_s‖²`` subtracts two numbers of size ``(√c·x₀)² = 2.4e16`` to get 1, so in float64
    the difference is pure rounding — it clips to 0 and the old ``+ MIN_NORM²`` floor returns 1e-15
    for a vector whose true norm is exactly 1. The base-point form returns 1.
    """
    e1, _ = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=jnp.float64)
    c, a = 1.0, 20.0
    x_A = _hyperboloid_point(a, c, e1, jnp.float64)
    e_rad = -np.concatenate([[np.sinh(a)], np.cosh(a) * e1])

    assert float(manifold.tangent_norm(jnp.asarray(e_rad), x_A, c)) == pytest.approx(1.0, abs=1e-9)
    assert _ambient_lorentz_norm(e_rad) < 1e-3, "the ambient form no longer fails — pin is stale"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
def test_hyperboloid_tangent_norm_is_zero_with_a_finite_gradient_at_the_zero_vector(dtype):
    """``‖0‖_x == 0`` exactly, with a finite (zero) gradient — no ``MIN_NORM²`` floor needed."""
    e1, _ = _hyperboloid_basis(4)
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    x_A = _hyperboloid_point(3.0, c, e1, dtype)
    zero = jnp.zeros_like(x_A)

    assert float(manifold.tangent_norm(zero, x_A, c)) == 0.0
    grad = np.asarray(jax.grad(lambda v: manifold.tangent_norm(v, x_A, c))(zero))
    assert np.all(np.isfinite(grad))


# =============================================================================================
# Hyperboloid parallel transport — a VALUE oracle for the general x -> y transport
#
# Not one of the F6-M1 audit specs: it closes a gap this file left. ``ptransp`` was covered only by
# *property* tests in tests/test_manifolds.py (it is an isometry, it round-trips, it agrees with
# ``ptransp_0`` at the origin). Those constrain the map up to a rotation of the target tangent
# space: a transport that is *an* isometry T_xM -> T_yM but not the Levi-Civita one — say the
# correct formula composed with a spatial rotation, or one built from the wrong pair of points —
# satisfies every one of them. Only a value oracle separates them.
#
# The closed form (Lou et al. 2020, "Differentiating through the Fréchet mean", the same reference
# the implementation cites; standard for the Lorentz model since Nickel & Kiela 2018):
#
#     PT_{x->y}(v) = v + ⟨y, v⟩_L / (1/c - ⟨x, y⟩_L) · (x + y),   ⟨a, b⟩_L = -a₀b₀ + ⟨a_s, b_s⟩
#
# Independence, on the same terms as the rest of this file: the expression is transcribed into
# NumPy float64 here, and *every operand it is fed is also built in NumPy* — the base points come
# from the NumPy ``exp_0`` closed form ``cosh(√c‖v_s‖)/√c · e₀ + sinh(√c‖v_s‖)/(√c‖v_s‖) · v``
# rather than from ``manifold.expmap_0``, and the tangent vectors are Minkowski-projected in NumPy
# (``v = w + c⟨x, w⟩_L·x``, which annihilates ⟨x, ·⟩_L because ⟨x, x⟩_L = -1/c). No hyperbolix call
# appears anywhere upstream of ``expected_BA``, so this is library-vs-reference, not
# library-vs-itself.
#
# This is the oracle used for the ``Hyperboloid``/``ptransp`` row of the reproduction repo's
# Table 2, where its own tangency invariant ⟨y, PT v⟩_L = 0 was checked to 1e-14..1e-15 over the
# whole (curvature x dimension) grid; ``test_..._oracle_is_tangent_at_the_target`` re-runs that
# guard here so the oracle cannot rot silently underneath the comparison.
# =============================================================================================

_PTRANSP_DIMS = [2, 10]
"""Spatial dimensions: the minimal case plus one generic value, as in tests/conftest.py."""

_PTRANSP_N = 64
"""Sampled (x, y, v) triples per cell."""


def _np_lorentz(x_BA: np.ndarray, y_BA: np.ndarray) -> np.ndarray:
    """⟨x, y⟩_L = -x₀y₀ + ⟨x_s, y_s⟩, time coordinate first. Pure NumPy, float64."""
    return -x_BA[..., 0] * y_BA[..., 0] + np.sum(x_BA[..., 1:] * y_BA[..., 1:], axis=-1)


def _np_hyperboloid_expmap_0(v_BA: np.ndarray, c: float) -> np.ndarray:
    """NumPy ``exp_0``: builds the sample points without calling the library's own map."""
    sqrt_c = np.sqrt(c)
    arg_B1 = sqrt_c * np.linalg.norm(v_BA[..., 1:], axis=-1, keepdims=True)
    time_B1 = np.cosh(arg_B1) / sqrt_c
    space_BD = np.sinh(arg_B1) / arg_B1 * v_BA[..., 1:]
    return np.concatenate([time_B1, space_BD], axis=-1)


def _np_hyperboloid_ptransp(v_BA: np.ndarray, x_BA: np.ndarray, y_BA: np.ndarray, c: float) -> np.ndarray:
    """``PT_{x->y}(v) = v + ⟨y, v⟩_L/(1/c - ⟨x, y⟩_L)·(x + y)``, transcribed in NumPy float64."""
    coef_B1 = (_np_lorentz(y_BA, v_BA) / (1.0 / c - _np_lorentz(x_BA, y_BA)))[..., None]
    return v_BA + coef_B1 * (x_BA + y_BA)


def _np_sample_hyperboloid_points(rng: np.random.Generator, n: int, dim: int, c: float) -> np.ndarray:
    """``n`` points at geodesic radius in ``[0.05, 2]/√c``, via the NumPy ``exp_0`` oracle.

    Radii are capped at ``2/√c`` on purpose: past that the ambient chart's own cancellation starts
    to dominate (that regime is what the Decimal-oracle section above is for), and this test is
    about the transport formula, not about the conditioning of ⟨x, y⟩_L.
    """
    direction_BD = rng.normal(size=(n, dim))
    direction_BD /= np.linalg.norm(direction_BD, axis=-1, keepdims=True)
    radius_B1 = (0.05 + 1.95 * rng.random((n, 1))) / np.sqrt(c)
    v_BA = np.concatenate([np.zeros((n, 1)), direction_BD * radius_B1], axis=-1)
    return _np_hyperboloid_expmap_0(v_BA, c)


def _np_sample_tangent_at(rng: np.random.Generator, x_BA: np.ndarray, c: float) -> np.ndarray:
    """Generic tangent vectors at ``x``, Minkowski-projected and rescaled to Riemannian norm ~1.

    ``v = w + c⟨x, w⟩_L·x`` is exactly tangent because ⟨x, x⟩_L = -1/c, so the correction cancels
    ⟨x, w⟩_L. The ambient ``w`` has a non-zero time component, so ``v`` is a *generic* tangent
    vector rather than one of the purely spatial ones ``ptransp_0`` is usually fed — a transport
    that mishandles the time coordinate has nowhere to hide.
    """
    w_BA = rng.normal(size=x_BA.shape)
    v_BA = w_BA + c * _np_lorentz(x_BA, w_BA)[..., None] * x_BA
    norm_B1 = np.sqrt(_np_lorentz(v_BA, v_BA))[..., None]  # positive: the metric is Riemannian on T_xM
    return v_BA / norm_B1


def _ptransp_case(c: float, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(x, y, v, PT_{x->y}v)`` for one cell — everything NumPy float64, seeded per cell."""
    # Positional integer stream ids, not hash(): str/float hashing is salted per process, so a
    # hash-derived seed would silently change the sampled grid from run to run.
    rng = np.random.default_rng([0, dim, round(1000 * c)])
    x_BA = _np_sample_hyperboloid_points(rng, _PTRANSP_N, dim, c)
    y_BA = _np_sample_hyperboloid_points(rng, _PTRANSP_N, dim, c)
    v_BA = _np_sample_tangent_at(rng, x_BA, c)
    return x_BA, y_BA, v_BA, _np_hyperboloid_ptransp(v_BA, x_BA, y_BA, c)


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("dim", _PTRANSP_DIMS)
def test_hyperboloid_ptransp_oracle_is_tangent_at_the_target(c: float, dim: int):
    """Guards the oracle itself: ⟨y, PT v⟩_L == 0 and the transport is a Lorentz isometry.

    Both hold identically for the closed form given ⟨x, v⟩_L = 0, so a mistranscription (a sign, a
    ``1/c`` turned into ``c``, ``x + y`` written as ``x - y``) breaks them — and the value
    comparison below would otherwise be measuring a broken reference.
    """
    x_BA, y_BA, v_BA, expected_BA = _ptransp_case(c, dim)

    assert np.max(np.abs(_np_lorentz(x_BA, v_BA))) < 1e-12, "the sampled v is not tangent at x"
    assert np.max(np.abs(_np_lorentz(y_BA, expected_BA))) < 1e-12, "PT v is not tangent at y"
    # An isometry: the Riemannian norm is carried across unchanged.
    assert np.allclose(_np_lorentz(expected_BA, expected_BA), _np_lorentz(v_BA, v_BA), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("dim", _PTRANSP_DIMS)
def test_hyperboloid_ptransp_matches_the_numpy_oracle(c: float, dim: int):
    """``Hyperboloid.ptransp(v, x, y, c)`` equals the NumPy closed form to 1e-12 absolute.

    Argument order is the library's own: ``ptransp(v, x, y, c)`` transports ``v`` *from* ``x`` *to*
    ``y``, and the ambient layout keeps the time coordinate at index 0. Measured worst case over the
    grid: 1.9e-14, i.e. ~2% of the tolerance — in line with the 5.5e-14 the reproduction repo
    records for this operation over a comparable float64 grid.
    """
    manifold = Hyperboloid(dtype=F64)
    x_BA, y_BA, v_BA, expected_BA = _ptransp_case(c, dim)

    ptransp_batch = jax.vmap(manifold.ptransp, in_axes=(0, 0, 0, None))
    got_BA = np.asarray(ptransp_batch(jnp.asarray(v_BA), jnp.asarray(x_BA), jnp.asarray(y_BA), c), dtype=np.float64)

    assert np.max(np.abs(got_BA - expected_BA)) <= 1e-12
    # Non-degenerate: the transport genuinely moves the vector, so "matches" is not "is the
    # identity". At these radii the correction term is of order the vector itself.
    assert np.max(np.abs(expected_BA - v_BA)) > 0.1


# =============================================================================================
# The boost form of ``addition`` / ``ptransp_0``, and the float32 accuracy of the rewritten
# tangent primitives at geodesic radius 9-14 (bb0a170).
#
# Every one of these operations used to form an O(1) quantity as a difference of two
# O(cosh² a) Minkowski terms, a = √c·d₀(x). In float32 that leaves no significant bits from
# a ≈ 8-9 — but the results stay *finite* for another two or three nats, so a finiteness
# assertion sees nothing: the failure that motivated the rewrite was a gyro-bias whose gradient
# was 0.4 % wrong at a = 6, garbage from a = 8, and NaN only at a ≈ 10-11. Every test below
# therefore asserts a VALUE against a float64 or numpy-longdouble reference.
#
# The two float64 oracles are transcribed in ``np.longdouble`` (x86 80-bit, eps 1.1e-19) from
# the closed forms, and every operand they read is built in NumPy, so nothing upstream of the
# reference calls the library.
# =============================================================================================

_LD = np.longdouble
"""x86 80-bit extended: 64-bit significand, eps 1.1e-19 — three decimal digits below float64."""

_BOOST_DIMS = (2, 5, 64)
_BOOST_DIRECTION_KINDS = ("random", "parallel", "anti_parallel", "perpendicular")
_BOOST_RADII = ((0.3, 5.0), (5.0, 2.0), (5.0, 5.0), (1.0, 1.0))
"""``(a, b)`` scaled radii of the two operands, all ≤ 5 — the regime where float64 is exact."""


def _boost_direction_pair(kind: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Two unit spatial directions in the named relative configuration."""
    rng = np.random.default_rng([7, dim])
    d1 = rng.normal(size=dim)
    d1 /= np.linalg.norm(d1)
    if kind == "parallel":
        return d1, d1
    if kind == "anti_parallel":
        return d1, -d1
    d2 = rng.normal(size=dim)
    if kind == "perpendicular":
        d2 = d2 - np.dot(d2, d1) * d1
    return d1, d2 / np.linalg.norm(d2)


def _ld_time_slot(x_s_D: np.ndarray, c: float) -> np.longdouble:
    """``x₀ = sqrt(1/c + ‖x_s‖²)`` in longdouble."""
    s = np.asarray(x_s_D, dtype=_LD)
    return np.sqrt(_LD(1.0) / _LD(c) + np.dot(s, s))


def _ld_lorentz_boost(x_s_D: np.ndarray, y_s_D: np.ndarray, c: float) -> np.ndarray:
    """``Λ_x y`` — the transvection carrying the origin to ``x``, applied to ``y``, in longdouble.

    ``s = √c·x_s·y₀ + y_s + c·⟨x_s, y_s⟩·x_s/(1 + √c·x₀)``, time slot rebuilt from ``s``.
    """
    c_ld, sqrt_c = _LD(c), np.sqrt(_LD(c))
    x_s, y_s = np.asarray(x_s_D, dtype=_LD), np.asarray(y_s_D, dtype=_LD)
    x0, y0 = _ld_time_slot(x_s, c), _ld_time_slot(y_s, c)
    s_D = sqrt_c * y0 * x_s + y_s + (c_ld * np.dot(x_s, y_s) / (_LD(1.0) + sqrt_c * x0)) * x_s
    return np.concatenate([[np.sqrt(_LD(1.0) / c_ld + np.dot(s_D, s_D))], s_D])


def _ld_boost_differential(v_s_D: np.ndarray, y_s_D: np.ndarray, c: float) -> np.ndarray:
    """``dΛ_y`` applied to the origin-tangent ``[0, v_s]``, in longdouble.

    ``vy = ⟨v_s, y_s⟩``, ``res_s = v_s + c·vy·y_s/(1 + √c·y₀)``, ``res₀ = √c·vy``.
    """
    c_ld, sqrt_c = _LD(c), np.sqrt(_LD(c))
    v_s, y_s = np.asarray(v_s_D, dtype=_LD), np.asarray(y_s_D, dtype=_LD)
    vy = np.dot(v_s, y_s)
    res_s_D = v_s + (c_ld * vy / (_LD(1.0) + sqrt_c * _ld_time_slot(y_s, c))) * y_s
    return np.concatenate([[sqrt_c * vy], res_s_D])


@pytest.mark.parametrize("kind", _BOOST_DIRECTION_KINDS)
@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
def test_hyperboloid_addition_matches_the_longdouble_lorentz_boost(c: float, kind: str):
    """``x ⊕ y == Λ_x y`` to 1e-12 of the largest term in the boost sum, radii ≤ 5, float64.

    The comparison scale is ``max(1, ‖Λ_x y‖∞, √c·y₀·‖x_s‖∞)`` — the size of the largest *term*
    in the sum, not of its result. For the anti-parallel equal-radius pair ``x ⊕ (⊖x)`` is the
    origin, so O(1e4) terms cancel to O(1) and a tolerance read off the result alone would be
    asserting a cancellation the formula is entitled to lose bits in.

    Measured worst case over the grid: 2.6e-16 (random) / 1.7e-16 (parallel) / 1.6e-15
    (anti-parallel) / 2.4e-16 (perpendicular), i.e. 625x of margin at worst. The round-trip
    spelling this replaced (``exp_x ∘ PT_{0→x} ∘ log_0``) is 1.1e-12 / 4.8e-12 / 4.7e-12 /
    1.1e-14 on the same rows — over the bound even in float64 on three of the four direction
    cases, because each of its three maps forms an O(1) quantity as a difference of O(cosh² a)
    Minkowski terms. (The perpendicular row is the one configuration where nothing cancels, and
    it is under the bound for either spelling.)
    """
    manifold = Hyperboloid(dtype=F64)
    sqrt_c = np.sqrt(c)
    n_checked = 0
    for dim in _BOOST_DIMS:
        d1_D, d2_D = _boost_direction_pair(kind, dim)
        for a, b in _BOOST_RADII:
            x_s_D = (np.sinh(a) / sqrt_c) * d1_D
            y_s_D = (np.sinh(b) / sqrt_c) * d2_D
            x_A = _hyperboloid_point_from_spatial(x_s_D, c, np.float64)
            y_A = _hyperboloid_point_from_spatial(y_s_D, c, np.float64)
            expected_A = _ld_lorentz_boost(x_s_D, y_s_D, c)
            term = sqrt_c * float(y_A[0]) * float(np.max(np.abs(x_s_D)))
            scale = max(1.0, float(np.max(np.abs(expected_A))), term)
            got_A = np.asarray(manifold.addition(x_A, y_A, c), dtype=_LD)
            err = float(np.max(np.abs(got_A - expected_A))) / scale
            assert err <= 1e-12, f"c={c} {kind} dim={dim} a={a} b={b}: {err:.3e}"
            n_checked += 1
    assert n_checked == len(_BOOST_DIMS) * len(_BOOST_RADII)


@pytest.mark.parametrize("kind", _BOOST_DIRECTION_KINDS)
@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
def test_hyperboloid_gyro_difference_equals_the_addition_of_the_gyro_inverse(c: float, kind: str):
    """``gyro_difference(x, y) == addition(⊖x, y)`` to 1e-12 of the largest boost term, float64.

    Same grid, same comparison scale and same reason for that scale as the sibling
    ``test_hyperboloid_addition_matches_the_longdouble_lorentz_boost``: for a parallel equal-radius
    pair the difference *is* the origin, so O(1e4) terms cancel to O(1) and a tolerance read off the
    result alone would be asserting a cancellation the boost is entitled to lose bits in — which is
    the very thing ``gyro_difference`` exists to avoid.

    This is an identity check, not an accuracy claim: it pins that the polar-frame spelling computes
    the same map, signs included (the transported radial leg is ``-x̂``, not ``x̂``). Its accuracy
    claim is ``test_hyperboloid_gyro_difference_is_float32_accurate_at_radius_9_and_12``.

    Measured worst over the grid: 7.8e-16, i.e. 1280x of margin. Against a ``np.longdouble``
    reference on a wider grid (c = 0.5 and scaled radii up to 6 as well) the two arms are 2.3e-15
    apart on this scale, and ``gyro_difference`` is always inside the float64 representation floor
    of the result's own radius while ``addition(⊖x, y)`` is up to 21x outside it — on exactly the
    cancelling rows. Evidence:
    ``logs/2026-09-08_hyperboloid_tangent_primitives/step2c_gyro_difference_equivalence.out``.
    """
    manifold = Hyperboloid(dtype=F64)
    sqrt_c = np.sqrt(c)
    n_checked = 0
    for dim in _BOOST_DIMS:
        d1_D, d2_D = _boost_direction_pair(kind, dim)
        for a, b in _BOOST_RADII:
            x_s_D = (np.sinh(a) / sqrt_c) * d1_D
            y_s_D = (np.sinh(b) / sqrt_c) * d2_D
            x_A = _hyperboloid_point_from_spatial(x_s_D, c, np.float64)
            y_A = _hyperboloid_point_from_spatial(y_s_D, c, np.float64)
            neg_x_A = jnp.concatenate([x_A[:1], -x_A[1:]])
            expected_A = np.asarray(manifold.addition(neg_x_A, y_A, c), dtype=_LD)
            term = sqrt_c * float(y_A[0]) * float(np.max(np.abs(x_s_D)))
            scale = max(1.0, float(np.max(np.abs(expected_A))), term)
            got_A = np.asarray(manifold.gyro_difference(x_A, y_A, c), dtype=_LD)
            err = float(np.max(np.abs(got_A - expected_A))) / scale
            assert err <= 1e-12, f"c={c} {kind} dim={dim} a={a} b={b}: {err:.3e}"
            n_checked += 1
    assert n_checked == len(_BOOST_DIMS) * len(_BOOST_RADII)

    # The three degenerate cases, against their closed forms rather than against ``addition``:
    # y = x -> origin, y = origin -> ⊖x, x = origin -> y.
    dim = 5
    d_D, _ = _boost_direction_pair("random", dim)
    x_A = _hyperboloid_point_from_spatial((np.sinh(3.0) / sqrt_c) * d_D, c, np.float64)
    origin_A = manifold.create_origin(c, dim)
    neg_x_A = jnp.concatenate([x_A[:1], -x_A[1:]])
    for label, xx_A, yy_A, want_A in (
        ("y = x", x_A, x_A, origin_A),
        ("y = origin", x_A, origin_A, neg_x_A),
        ("x = origin", origin_A, x_A, x_A),
    ):
        got_A = manifold.gyro_difference(xx_A, yy_A, c)
        assert float(manifold.dist(got_A, want_A, c)) <= 1e-12, f"c={c} {label}"


@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
@pytest.mark.parametrize("dim", _BOOST_DIMS)
def test_hyperboloid_ptransp_0_matches_the_longdouble_boost_differential(c: float, dim: int):
    """``PT_{0→y}`` is the boost differential, to 1e-12, and its output is exactly tangent.

    The tangency identity ``⟨y_s, res_s⟩ = y₀·res₀`` holds *identically* for the closed form
    (it is ``‖y_s‖² = y₀² - 1/c`` rearranged), so the second assertion pins that the result needs
    no projection — which is what let the closing ``_tangent_proj``, and its division by the
    measured ``⟨y, y⟩_L``, be dropped.

    Measured worst case: 1.0e-15 against the oracle and 5.5e-16 on the tangency identity. The
    spelling this replaced is 3.4e-12 against the same oracle — over the bound in float64.
    """
    manifold = Hyperboloid(dtype=F64)
    sqrt_c = np.sqrt(c)
    rng = np.random.default_rng([11, dim, round(1000 * c)])
    for a in (0.3, 2.0, 5.0):
        d_D = rng.normal(size=dim)
        y_s_D = (np.sinh(a) / sqrt_c) * (d_D / np.linalg.norm(d_D))
        v_s_D = rng.normal(size=dim)
        y_A = _hyperboloid_point_from_spatial(y_s_D, c, np.float64)
        v_A = jnp.asarray(np.concatenate([[0.0], v_s_D]))
        expected_A = _ld_boost_differential(v_s_D, y_s_D, c)
        scale = np.maximum(_LD(1.0), np.abs(expected_A))
        got_A = np.asarray(manifold.ptransp_0(v_A, y_A, c), dtype=_LD)
        assert float(np.max(np.abs(got_A - expected_A) / scale)) <= 1e-12, f"c={c} dim={dim} a={a}"

        # ⟨y_s, res_s⟩ = y₀·res₀, relative to the size of either side.
        lhs = float(np.dot(np.asarray(got_A[1:], dtype=np.float64), y_s_D))
        rhs = float(y_A[0]) * float(got_A[0])
        assert abs(lhs - rhs) <= 1e-12 * max(abs(rhs), 1.0), f"c={c} dim={dim} a={a}: not tangent"


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("a", [0.5, 2.0, 3.0])
def test_hyperboloid_tangent_inner_equals_the_minkowski_inner_of_tangent_vectors(c: float, a: float):
    """``⟨u, v⟩_x == ⟨u, v⟩_L`` for tangent ``u``, ``v``, to 1e-12 of ``‖u‖_x·‖v‖_x``, float64.

    ``u`` and ``v`` come from ``logmap``, so they are tangent by construction rather than by
    projection. The reference is the ambient ``-u₀v₀ + ⟨u_s, v_s⟩`` of the *stored* float64
    vectors, evaluated in longdouble; the scale is the Cauchy-Schwarz one, since a nearly
    orthogonal pair has no relative accuracy of its own.

    This is a value oracle for the radial/perpendicular split, not a large-radius test: at
    ``a ≤ 3`` the ambient spelling it replaced is equally accurate (measured 1.4e-14 against
    7.6e-14 here). The base radius is capped at 3 because the identity itself only holds for
    *exactly* tangent vectors, and float64 ``logmap`` output is tangent only to O(eps·cosh² a) —
    at ``a = 5`` that residue alone is 2.9e-12, above the bound, for either spelling. The
    large-radius behaviour is pinned by
    ::test_hyperboloid_tangent_inner_of_a_unit_radial_vector_is_one_in_float32 instead.
    Measured worst case here: 7.6e-14, i.e. 13x of margin.
    """
    manifold = Hyperboloid(dtype=F64)
    sqrt_c = np.sqrt(c)
    for dim in _BOOST_DIMS:
        rng = np.random.default_rng([13, dim, round(1000 * c)])
        direction_D = rng.normal(size=dim)
        x_A = _hyperboloid_point_from_spatial((np.sinh(a) / sqrt_c) * direction_D / np.linalg.norm(direction_D), c, np.float64)
        targets_A = [
            _hyperboloid_point(r, c, d_D / np.linalg.norm(d_D), np.float64)
            for r, d_D in ((3.0, rng.normal(size=dim)), (4.0, rng.normal(size=dim)))
        ]
        u_A, v_A = (manifold.logmap(t_A, x_A, c) for t_A in targets_A)
        u_ld, v_ld = np.asarray(u_A, dtype=_LD), np.asarray(v_A, dtype=_LD)
        expected = float(-u_ld[0] * v_ld[0] + np.dot(u_ld[1:], v_ld[1:]))
        scale = float(manifold.tangent_norm(u_A, x_A, c)) * float(manifold.tangent_norm(v_A, x_A, c))
        got = float(manifold.tangent_inner(u_A, v_A, x_A, c))
        assert abs(got - expected) <= 1e-12 * scale, f"c={c} dim={dim} a={a}: {got} vs {expected}"


# ---------------------------------------------------------------------------------------------
# float32 at geodesic radius 9-14. ``c = 0.5`` throughout, so the scaled radius √c·d and the
# geodesic distance differ by a factor √2 and a dropped √c cannot hide.
# ---------------------------------------------------------------------------------------------

_LARGE_RADIUS_C = 0.5
_F32_EPS = float(np.finfo(np.float32).eps)


def _f32_pair_at(a: float, c: float, direction_D: np.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``(x_f32, x_f64)`` carrying the SAME stored spatial part, at scaled radius ``a``.

    Rounding the spatial part once and completing ``x₀`` from it in each dtype keeps the two
    points the same *point*, so what the comparison measures is the operation's float32
    arithmetic and not the rounding of its input.
    """
    x_s_D = np.asarray((np.sinh(a) / np.sqrt(c)) * direction_D, dtype=np.float32)
    return (
        _hyperboloid_point_from_spatial(x_s_D, c, np.float32),
        _hyperboloid_point_from_spatial(x_s_D, c, np.float64),
    )


def _representation_floor(a: float, c: float) -> float:
    """``eps·sinh(a)/√c`` — one float32 ulp of the ambient spatial radius at scaled radius ``a``.

    No operation reading only the ambient coordinates can place a point more accurately than
    this, so it is the natural unit for a large-radius geodesic tolerance.
    """
    return _F32_EPS * np.sinh(a) / np.sqrt(c)


@pytest.mark.parametrize("a", [9.0, 10.0, 12.0])
def test_hyperboloid_addition_is_float32_accurate_at_radius_9_to_12(a: float):
    """``x ⊕ exp_0(b)`` at ``√c·d`` in 9-12: the point within 4 representation floors of float64,
    and its ``jax.grad`` w.r.t. ``b`` within 1e-5 relative.

    This is the gyro-bias hot path: every hyperboloid bias in the library is one ``⊕``, and a
    bias that has stopped receiving a correct gradient looks exactly like one that has converged.

    Measured (D = 64, ‖b‖ = 0.5): geodesic error 2.7e-4 / 7.6e-4 / 4.4e-3 at a = 9 / 10 / 12,
    against a bound of 2.7e-3 / 7.4e-3 / 5.5e-2 — a factor 10-13 of margin. The gradient is
    within 3.4e-7 relative at every radius. The round-trip spelling this replaced is
    9.2e-2 / 1.6e-1 / 8.7e-2 in geodesic error and 0.31 / 2.0 / 0.93 in relative gradient error:
    finite, plausible, and useless.
    """
    c, dim = _LARGE_RADIUS_C, 64
    manifold32, manifold64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=F64)
    rng = np.random.default_rng([17, dim])
    direction_D = rng.normal(size=dim)
    direction_D /= np.linalg.norm(direction_D)
    b_D = rng.normal(size=dim)
    b_D = 0.5 * b_D / np.linalg.norm(b_D)
    w_D = rng.normal(size=dim)
    w_D /= np.linalg.norm(w_D)
    x32_A, x64_A = _f32_pair_at(a, c, direction_D)

    def biased(b_D, manifold, x_A):
        """``x ⊕ exp_0([0, b])`` — the gyro-bias of a hyperboloid layer."""
        v_A = jnp.concatenate([jnp.zeros((1,), dtype=b_D.dtype), b_D])
        return manifold.addition(x_A, manifold.expmap_0(v_A, c), c)

    got_A = biased(jnp.asarray(b_D, dtype=jnp.float32), manifold32, x32_A)
    expected_A = biased(jnp.asarray(b_D), manifold64, x64_A)
    geodesic = float(manifold64.dist(jnp.asarray(np.asarray(got_A), dtype=F64), expected_A, c))
    assert geodesic <= 4.0 * _representation_floor(a, c), f"a={a}: {geodesic:.3e}"

    def loss(b_D, manifold, x_A, w_D):
        return jnp.dot(biased(b_D, manifold, x_A)[1:], w_D)

    grad32_D = np.asarray(
        jax.grad(loss)(jnp.asarray(b_D, dtype=jnp.float32), manifold32, x32_A, jnp.asarray(w_D, dtype=jnp.float32)),
        dtype=np.float64,
    )
    grad64_D = np.asarray(jax.grad(loss)(jnp.asarray(b_D), manifold64, x64_A, jnp.asarray(w_D)), dtype=np.float64)
    rel = float(np.max(np.abs(grad32_D - grad64_D)) / np.max(np.abs(grad64_D)))
    assert rel <= 1e-5, f"a={a}: gradient off by {rel:.3e}"


@pytest.mark.parametrize(("a", "bound"), [(9.0, 1.5e-4), (12.0, 8.0e-3)])
def test_hyperboloid_gyro_difference_is_float32_accurate_at_radius_9_and_12(a: float, bound: float):
    """``(⊖x) ⊕ y`` with ``y`` one 1e-2-rad rotation of ``x``, both at ``√c·d`` in {9, 12}.

    The configuration no ambient spelling can serve. ``addition(⊖x, y)`` is the Lorentz boost, and
    at ``y = x`` its three ``O(e^{2a})`` terms cancel *identically*, so its absolute error is
    ``eps·cosh²(a)/√c`` however close ``y`` is to ``x``. ``gyro_difference`` reads the same result
    off the polar frame, where every factor is small and accurate.

    Measured error relative to the true result's geodesic radius, over the 4 seeds below at
    ``D = 64``: 2.8e-5 at ``a = 9`` and 1.5e-3 at ``a = 12``, against the bounds below — a factor
    5.2-5.3 of margin. ``addition(⊖x, y)`` on the same inputs is 0.11 and 0.90 relative, i.e. 1.1
    and 17 nats absolute.

    **Why the two bounds differ by 50x.** At ``a = 12`` and this rotation the true result is not
    near the origin at all — it sits at geodesic radius 19 — so what binds is one float32 ulp of the
    *result's own* spatial radius, ``_representation_floor(√c·19, c) = 5.6e-2`` nats = 2.9e-3
    relative, and the measured 2.9e-2 nats is 0.52x of it. At ``a = 9`` the result is at radius 10.5
    and the binding floor is instead the operands' angular resolution ``eps32·√D/ψ = 9.5e-5``
    relative = 1.0e-3 nats, of which the measured 3.0e-4 is 0.30x. Over the wider probe grid
    (``ψ ∈ {1e-2, 1e-4, 1e-6}``) the error is 0.13x to 0.54x the larger of those two floors at every
    cell, i.e. input-limited rather than algorithm-limited. Evidence:
    ``logs/2026-09-08_hyperboloid_tangent_primitives/step2c_gyro_difference_accuracy.out`` and
    ``step2c_committed_configs.out`` (this configuration exactly).
    """
    c, dim, psi = _LARGE_RADIUS_C, 64, 1e-2
    manifold32, manifold64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=F64)
    worst = 0.0
    for seed in range(4):
        rng = np.random.default_rng([29, seed])
        e_D = rng.normal(size=dim)
        e_D /= np.linalg.norm(e_D)
        f_D = rng.normal(size=dim)
        f_D -= np.dot(f_D, e_D) * e_D
        f_D /= np.linalg.norm(f_D)

        radius = np.sinh(a) / np.sqrt(c)
        x_s_D = np.asarray(radius * e_D, dtype=np.float32)
        y_s_D = np.asarray(radius * (np.cos(psi) * e_D + np.sin(psi) * f_D), dtype=np.float32)
        x32_A = _hyperboloid_point_from_spatial(x_s_D, c, np.float32)
        y32_A = _hyperboloid_point_from_spatial(y_s_D, c, np.float32)

        # Reference: the longdouble boost Λ_{⊖x} y, fed exactly the float32 spatial parts stored
        # above, then read back in float64 (its own geodesic floor here is ~1e-13 nats).
        expected_A = jnp.asarray(np.asarray(_ld_lorentz_boost(-x_s_D, y_s_D, c), dtype=np.float64))
        got_A = jnp.asarray(np.asarray(manifold32.gyro_difference(x32_A, y32_A, c), dtype=np.float64))
        geodesic = float(manifold64.dist(got_A, expected_A, c))
        true_radius = float(manifold64.dist_0(expected_A, c))
        worst = max(worst, geodesic / true_radius)
    assert worst <= bound, f"a={a}: {worst:.3e} relative to the true result radius"


@pytest.mark.parametrize("a", [9.0, 12.0])
def test_hyperboloid_egrad2rgrad_is_float32_accurate_at_large_radius(a: float):
    """``egrad2rgrad`` within 1e-4 relative of float64 at ``√c·d`` in {9, 12}.

    The projector is ``g_L + c⟨x, g_L⟩_L·x``: on the sheet ``⟨x, x⟩_L = -1/c`` exactly, so it
    needs no division by the measured Lorentz norm — the quantity with no significant bits left
    past ``a ≈ 9`` in float32. Measured 3.9e-7 / 1.4e-6 (a factor 70-260 of margin); the spelling
    this replaced, which renormalised ``x`` by that measured norm and divided by it, is 0.70 at
    a = 9 and 1.00 at a = 12.
    """
    c, dim = _LARGE_RADIUS_C, 16
    manifold32, manifold64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=F64)
    e1_D, _ = _hyperboloid_basis(dim)
    x32_A, x64_A = _f32_pair_at(a, c, e1_D)
    grad_A = np.random.default_rng([19, dim]).normal(size=dim + 1)

    got_A = np.asarray(manifold32.egrad2rgrad(jnp.asarray(grad_A, dtype=jnp.float32), x32_A, c), dtype=np.float64)
    expected_A = np.asarray(manifold64.egrad2rgrad(jnp.asarray(grad_A), x64_A, c), dtype=np.float64)
    rel = float(np.max(np.abs(got_A - expected_A)) / np.max(np.abs(expected_A)))
    assert rel <= 1e-4, f"a={a}: {rel:.3e}"


@pytest.mark.parametrize("a", [9.0, 12.0])
def test_hyperboloid_tangent_inner_of_a_unit_radial_vector_is_one_in_float32(a: float):
    """``⟨e_rad, e_rad⟩_x == 1`` in float32 at ``√c·d`` in {9, 12}, built analytically.

    The tolerance carries an explicit input-resolution term. A nominally radial ambient vector
    rounded to float32 at radius ``a`` keeps a perpendicular residue of ~``eps·√c·x₀`` (measured
    0.0205 at a = 12, where ``eps·cosh(12) = 0.0097``), and ``tangent_inner`` adds its **square**
    to the result — that is the chart's own resolution, not the algorithm's, so the bound is
    ``1e-4 + 20·(eps·√c·x₀)²`` = 1.05e-4 at a = 9 and 1.98e-3 at a = 12.

    Measured |value - 1|: 9.5e-7 and 4.2e-4, i.e. 110x and 4.7x of margin. The literal ambient
    ``-u₀v₀ + ⟨u_s, v_s⟩`` this replaced returns **exactly 0** at both radii — a 100 % error, with
    the metric silently reporting a unit vector as null.
    """
    c, dim = _LARGE_RADIUS_C, 16
    manifold = Hyperboloid(dtype=jnp.float32)
    sqrt_c = np.sqrt(c)
    e1_D, _ = _hyperboloid_basis(dim)
    x_A, _ = _f32_pair_at(a, c, e1_D)
    # ⟨e_rad, e_rad⟩_L = c·(x₀² - r²) = 1 exactly, so this needs no oracle.
    e_rad_A = -sqrt_c * np.concatenate([[np.sinh(a) / sqrt_c], (np.cosh(a) / sqrt_c) * e1_D])
    v_A = jnp.asarray(e_rad_A.astype(np.float32))

    resolution = _F32_EPS * sqrt_c * float(x_A[0])
    got = float(manifold.tangent_inner(v_A, v_A, x_A, c))
    assert abs(got - 1.0) <= 1e-4 + 20.0 * resolution**2, f"a={a}: {got}"


@pytest.mark.parametrize("a", [9.0, 12.0])
def test_hyperboloid_ptransp_preserves_the_tangent_norm_in_float32_at_large_radius(a: float):
    """``‖PT_{x→y} v‖_y / ‖v‖_x`` within 1e-4 of 1 in float32, ``y`` one 0.05-nat step from ``x``.

    ``v`` is the unit angular tangent ``[0, e2]`` (exactly tangent, since ``⟨x_s, e2⟩ = 0``) and
    the step is angular too, so the transport is non-degenerate: it moves ``v`` by 143 (a = 9) /
    2906 (a = 12) in ambient components. ``y`` is built by the float64 ``expmap`` and cast, so the
    pair is a well-defined float32 pair and only the transport is under test.

    Measured |ratio - 1|: 1.6e-6 at a = 9 and 2.2e-5 at a = 12 (62x / 4.5x of margin). The
    literal ``v + ⟨v, y⟩_L/(1/c - ⟨x, y⟩_L)·(x + y)`` followed by the old ``_tangent_proj`` gives
    9.8e-4 at a = 9 and NaN at a = 12, where that projection divided by a measured ``⟨y, y⟩_L``
    of exactly 0.
    """
    c, dim = _LARGE_RADIUS_C, 16
    manifold32, manifold64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=F64)
    e1_D, e2_D = _hyperboloid_basis(dim)
    x32_A, x64_A = _f32_pair_at(a, c, e1_D)
    e_ang_A = np.concatenate([[0.0], e2_D])
    y64_A = manifold64.expmap(jnp.asarray(0.05 * e_ang_A), x64_A, c)
    y32_A = jnp.asarray(np.asarray(y64_A), dtype=jnp.float32)
    v_A = jnp.asarray(e_ang_A.astype(np.float32))

    transported_A = manifold32.ptransp(v_A, x32_A, y32_A, c)
    ratio = float(manifold32.tangent_norm(transported_A, y32_A, c)) / float(manifold32.tangent_norm(v_A, x32_A, c))
    assert abs(ratio - 1.0) <= 1e-4, f"a={a}: ratio {ratio}"
    # Non-degenerate: a transport that returned its input would pass the ratio test trivially.
    assert float(np.max(np.abs(np.asarray(transported_A, dtype=np.float64) - e_ang_A))) > 1.0


# ---------------------------------------------------------------------------------------------
# Hyperboloid ptransp toward the origin (1.7.0). The closed form ``v + scale·(x + y)`` adds, along
# x̂, ``rho`` and ``scale_rad·rho·r_x``, which cancel down to ``e^(b-a)`` of ``rho`` for a target closer to
# the origin than ``x``; 1.6 lost that coordinate (float32, unit radial-inward tangent, target the
# origin: isometry defect 2.2e-3 at a = 10, 9.9e-3 at a = 12) and carried the time slot through the
# same cancellation. 1.7 sums the coordinate along x̂ in closed form there and rebuilds the time
# slot from tangency at y. ``c = 1``, ``D = 8``, base point in a seeded random direction, the
# tangent built in float64 from the stored point. The float64 reference is the same call on the
# float32-stored inputs; norms and inner products are taken in float64 in the split form
# ``‖perp‖² + rho²/(c·p₀²)``, which does not cancel.
# ---------------------------------------------------------------------------------------------

_PT_C, _PT_DIM, _PT_DRAWS = 1.0, 8, 8


def _tangent_inner64(u_s: np.ndarray, w_s: np.ndarray, p_s: np.ndarray, c: float) -> float:
    """``⟨u, w⟩_p`` of two tangents at ``p`` given by their spatial parts, in float64 without cancellation."""
    u_s, w_s, p_s = (np.asarray(t, dtype=np.float64) for t in (u_s, w_s, p_s))
    r = float(np.linalg.norm(p_s))
    if r == 0.0:
        return float(u_s @ w_s)
    p_hat = p_s / r
    p0_sq = 1.0 / c + r * r
    rho_u, rho_w = float(u_s @ p_hat), float(w_s @ p_hat)
    return float((u_s - rho_u * p_hat) @ (w_s - rho_w * p_hat)) + rho_u * rho_w / (c * p0_sq)


def _unit_D(rng: np.random.Generator, dim: int) -> np.ndarray:
    g = rng.normal(size=dim)
    return g / np.linalg.norm(g)


def _inward_ptransp_case(a: float, target: str, seed: int, axis: bool = False):
    """Float32 ``(v, x, y)`` and their float64 copies (same stored values) for a unit radial-inward ``v``.

    ``target``: ``"origin"``, ``"near"`` (scaled radius 0.05, random direction) or ``"ray1"`` (scaled
    radius 1 on x's ray). ``axis`` puts ``x`` on the first coordinate axis, so the pair is exactly collinear.
    """
    c, dim = _PT_C, _PT_DIM
    sqrt_c = np.sqrt(c)
    rng = np.random.default_rng(7000 + seed)
    e_D = np.eye(dim)[0] if axis else _unit_D(rng, dim)
    x32_A, x64_A = _f32_pair_at(a, c, e_D)
    # The unit inward radial tangent has spatial part -√c·x₀·x̂ = -cosh(a)·e, built in float64 from the exact
    # direction e, as the stored x_s = fl(sinh(a)/√c·e) is. Built from the stored point instead, -coth(a)·x_s
    # rounds to exactly -x_s at c = 1, an input on which 1.6 is already accurate.
    v_s32 = (-np.cosh(a) * e_D).astype(np.float32)
    if target == "origin":
        y_s32 = np.zeros(dim, dtype=np.float32)
    elif target == "near":
        y_s32 = ((0.05 / sqrt_c) * _unit_D(rng, dim)).astype(np.float32)
    else:
        y_s32 = ((np.sinh(1.0) / sqrt_c) * e_D).astype(np.float32)
    y32_A = _hyperboloid_point_from_spatial(y_s32, c, np.float32)
    y64_A = _hyperboloid_point_from_spatial(y_s32, c, np.float64)
    v32_A = jnp.asarray(np.concatenate([[0.0], v_s32]).astype(np.float32))
    v64_A = jnp.asarray(np.asarray(v32_A, dtype=np.float64))
    return (v32_A, x32_A, y32_A), (v64_A, x64_A, y64_A)


def _inward_ptransp_errors(a: float, target: str, seed: int, axis: bool = False) -> dict[str, float]:
    """Isometry defect, error along the reference, relative error and tangency residual of the float32 transport."""
    c = _PT_C
    (v32, x32, y32), (v64, x64, y64) = _inward_ptransp_case(a, target, seed, axis)
    w32 = np.asarray(Hyperboloid(dtype=jnp.float32).ptransp(v32, x32, y32, c), dtype=np.float64)
    w64 = np.asarray(Hyperboloid(dtype=F64).ptransp(v64, x64, y64, c))
    v_s, x_s, y_s = np.asarray(v64[1:]), np.asarray(x64[1:]), np.asarray(y64[1:])
    w_s, ref_s = w32[1:], w64[1:]
    delta_s = w_s - ref_s
    v_norm = np.sqrt(_tangent_inner64(v_s, v_s, x_s, c))
    ref_sq = _tangent_inner64(ref_s, ref_s, y_s, c)
    y0 = float(y64[0])
    return {
        "isometry": abs(np.sqrt(_tangent_inner64(w_s, w_s, y_s, c)) / v_norm - 1.0),
        "along": abs(_tangent_inner64(delta_s, ref_s, y_s, c)) / ref_sq,
        "relative": np.sqrt(_tangent_inner64(delta_s, delta_s, y_s, c) / ref_sq),
        "tangency": abs(w32[0] - float(y_s @ w_s) / y0) / float(np.linalg.norm(w_s)),
    }


@pytest.mark.parametrize(("a", "isometry_bound"), [(10.0, 2e-6), (12.0, 4e-5)])
def test_hyperboloid_ptransp_to_the_origin_is_an_isometry_in_float32(a: float, isometry_bound: float):
    """A unit radial-inward tangent carried from scaled radius 10 / 12 to the origin keeps its length.

    Bounds 2e-6 / 4e-5 on the isometry defect and 3e-6 on the error along the float64 result (the
    radial coordinate that cancelled), largest of 8 draws. Measured on these draws: isometry 1.7e-7 /
    6.8e-6, along 1.2e-7 / 1.5e-7. 1.6 gave isometry 1.4e-3 / 9.4e-3, along 1.4e-3 / 9.4e-3.
    """
    errors = [_inward_ptransp_errors(a, "origin", seed) for seed in range(_PT_DRAWS)]
    isometry = max(e["isometry"] for e in errors)
    along = max(e["along"] for e in errors)
    assert isometry <= isometry_bound, f"a={a}: isometry defect {isometry:.2e}"
    assert along <= 3e-6, f"a={a}: error along the reference {along:.2e}"


@pytest.mark.parametrize(("a", "isometry_bound"), [(10.0, 3e-4), (12.0, 1e-3)])
def test_hyperboloid_ptransp_toward_a_point_near_the_origin_is_an_isometry_in_float32(a: float, isometry_bound: float):
    """The same transport to a target at scaled radius 0.05 in a random direction (the region of a far
    base point and a near target). Bounds 3e-4 / 1e-3 on the largest of 8 draws. Measured on these draws:
    3.9e-5 / 5.2e-4 (the a = 12 row has 1.9x of margin; the spec's draws gave 2.7e-4); 1.6 gave 7.5e-4 /
    9.7e-3.
    """
    isometry = max(_inward_ptransp_errors(a, "near", seed)["isometry"] for seed in range(_PT_DRAWS))
    assert isometry <= isometry_bound, f"a={a}: isometry defect {isometry:.2e}"


@pytest.mark.parametrize("a", [10.0, 12.0, 16.0])
def test_hyperboloid_ptransp_along_an_axis_toward_the_origin_matches_float64(a: float):
    """Base point on a coordinate axis, target at scaled radius 1 on the same axis: the pair is exactly
    collinear and the transport is the closed-form coordinate along x̂ alone. Relative error against
    float64 within 1e-6 (measured 2.7e-7 / 1.1e-7 / 3.5e-8); 1.6 gave 5.6e-4 / 2.5e-3 / 2.8e-2.
    """
    relative = _inward_ptransp_errors(a, "ray1", 0, axis=True)["relative"]
    assert relative <= 1e-6, f"a={a}: relative error {relative:.2e}"


@pytest.mark.parametrize("a", [10.0, 12.0])
@pytest.mark.parametrize("target", ["ray1", "near"])
def test_hyperboloid_ptransp_returns_a_tangent_time_slot(a: float, target: str):
    """The returned time slot is ``⟨y_s, w_s⟩/y₀`` to rounding, measured in float64 on the float32 output.

    Targets: scaled radius 1 on x's ray, and scaled radius 0.05 in a random direction (at the origin
    itself both sides are exactly 0, so that target could not fail). Bound 1e-6 relative to ``‖w_s‖``
    (measured at most 1.3e-7 for the ray target, 3.7e-9 for the near one). 1.6 carried the time slot
    through the closed form and gave 9.0e-4 / 6.8e-3 for the ray target and 8.0e-4 / 4.6e-3 for the near one.
    """
    tangency = max(_inward_ptransp_errors(a, target, seed)["tangency"] for seed in range(_PT_DRAWS))
    assert tangency <= 1e-6, f"a={a}, target={target}: tangency residual {tangency:.2e}"


# Region boundaries of ptransp (D = 3, c = 0.7): crossed at a relative offset of 1e-3 on either side.
_SEAM_C = float(np.float32(0.7))
_SEAM_E1 = np.array([0.48, -0.6, 0.64])
_SEAM_E2 = np.array([0.6, 0.48, 0.0]) / np.hypot(0.6, 0.48)  # orthogonal to _SEAM_E1
_SEAM_MID = 0.6 * _SEAM_E1 + 0.8 * _SEAM_E2
_SEAM_V = np.array([0.3, -0.7, 0.5])
_SEAM_W = np.array([0.2, 0.9, -0.4])  # weights of the scalar loss


def _seam_point(radius: float, direction: np.ndarray = _SEAM_E1) -> np.ndarray:
    """Spatial part at scaled spatial radius ``radius``, float32-representable."""
    return (radius / np.sqrt(_SEAM_C) * direction).astype(np.float32).astype(np.float64)


def _seam_cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cases = {}
    for side, f in (("-", 1.0 - 1e-3), ("+", 1.0 + 1e-3)):
        cases[f"x=0.1{side} y=1"] = (_seam_point(0.1 * f), _seam_point(1.0, _SEAM_E2))
        cases[f"x=0.1{side} y=0.05"] = (_seam_point(0.1 * f), _seam_point(0.05, _SEAM_MID))
        cases[f"x=0.1{side} y=origin"] = (_seam_point(0.1 * f), _seam_point(0.0))
        cases[f"y=0.1{side} x=1"] = (_seam_point(1.0), _seam_point(0.1 * f, _SEAM_MID))
        # rad_rem/rho = 1/cosh(a) with y at the origin: the closed form is kept up to cosh(a) = 2
        cases[f"a=acosh2{side} y=origin"] = (_seam_point(np.sinh(np.arccosh(2.0) * f)), _seam_point(0.0))
    return cases


def _seam_loss(dtype):
    manifold = Hyperboloid(dtype=dtype)
    w_D = jnp.asarray(_SEAM_W, dtype=dtype)

    def lift(p_s, c):
        return jnp.concatenate([jnp.sqrt(1.0 / c + p_s @ p_s)[None], p_s])

    def transported_s(z):
        v_s, x_s, y_s, c = z[0:3], z[3:6], z[6:9], z[9]
        x_A, y_A = lift(x_s, c), lift(y_s, c)
        v_A = jnp.concatenate([(x_s @ v_s / x_A[0])[None], v_s])
        return manifold.ptransp(v_A, x_A, y_A, c)[1:]

    return jax.jit(lambda z: w_D @ transported_s(z)), jax.jit(jax.jacfwd(transported_s))


def _seam_errors(case: str) -> dict[str, float]:
    """Float32 value and Jacobian against float64, relative to ``max(1, |reference|)``; non-finite counts as inf."""
    x_s, y_s = _seam_cases()[case]
    z64 = np.concatenate([_SEAM_V.astype(np.float32), x_s, y_s, [_SEAM_C]])
    (loss32, jac32), (loss64, jac64) = _seam_loss(jnp.float32), _seam_loss(F64)
    errors = {}
    for name, got, want in (
        ("value", loss32(jnp.asarray(z64, jnp.float32)), loss64(jnp.asarray(z64))),
        ("jacobian", jac32(jnp.asarray(z64, jnp.float32)), jac64(jnp.asarray(z64))),
    ):
        got, want = np.asarray(got, dtype=np.float64), np.asarray(want)
        scale = max(1.0, float(np.max(np.abs(want))))
        errors[name] = float(np.max(np.abs(got - want))) / scale if np.all(np.isfinite(got)) else float("inf")
    return errors


@pytest.mark.parametrize("case", list(_seam_cases()))
def test_hyperboloid_ptransp_is_continuous_across_its_region_boundaries(case: str):
    """Float32 value and Jacobian (in ``v, x, y, c``, time slots rebuilt inside) against float64 on the
    float32-stored inputs, on either side of each region boundary: x's scaled radius 0.1, y's scaled
    radius 0.1 with x far, and the edge where the closed form is no longer kept. Bound 5e-6 relative to
    ``max(1, |reference|)`` (spec: ≤ 5e-7 for values, ≤ 3e-7 for derivatives). 1.6 passes it too.
    """
    errors = _seam_errors(case)
    assert max(errors.values()) <= 5e-6, f"{case}: {errors}"


@pytest.mark.parametrize("dtype", [jnp.float32, F64], ids=["f32", "f64"])
@pytest.mark.parametrize("where", ["v", "x", "y", "c", "y_time_inf", "x_time_inf_x_near", "x_time_inf_y_near"])
def test_hyperboloid_ptransp_keeps_non_finite_inputs_non_finite(where: str, dtype):
    """A NaN in ``v``, ``x``, ``y`` or ``c``, or a point whose time slot overflowed, gives a non-finite result.

    The two ``x_time_inf`` cases put ``x₀ = inf`` on a small spatial part (``x`` near the origin, or ``x``
    far with ``y`` near the origin): there every scale divides by ``inf`` and the spatial part comes out as
    ``v_s``, finite. 1.6 returned a NaN time slot (``0·inf`` in ``scale·(x₀ + y₀)``), and so must this.
    """
    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    x_A = manifold.expmap_0(jnp.asarray([0.0, 2.0, -1.0, 0.5], dtype=dtype), c)
    y_A = manifold.expmap_0(jnp.asarray([0.0, -0.5, 1.5, 1.0], dtype=dtype), c)
    if where == "x_time_inf_x_near":
        x_A = manifold.expmap_0(jnp.asarray([0.0, 0.02, -0.01, 0.005], dtype=dtype), c)
    elif where == "x_time_inf_y_near":
        y_A = manifold.expmap_0(jnp.asarray([0.0, -0.005, 0.015, 0.01], dtype=dtype), c)
    v_A = manifold.tangent_proj(jnp.asarray([0.0, 0.3, 0.4, -0.2], dtype=dtype), x_A, c)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    if where.startswith("x_time_inf"):
        x_A = x_A.at[0].set(jnp.inf)
    elif where == "v":
        v_A = v_A.at[2].set(nan)
    elif where == "x":
        x_A = x_A.at[1].set(nan)
    elif where == "y":
        y_A = y_A.at[3].set(nan)
    elif where == "c":
        c = nan
    elif where == "y_time_inf":
        y_A = y_A.at[0].set(jnp.inf)
    out = np.asarray(manifold.ptransp(v_A, x_A, y_A, c))
    assert not np.all(np.isfinite(out)), f"NaN/inf in {where} gave the finite {out}"


@pytest.mark.parametrize("a", [9.0, 11.0, 12.0, 14.0])
def test_hyperboloid_expmap_lands_at_the_tangent_norm_in_float32_at_large_radius(a: float):
    """``d(x, exp_x(v)) == ‖v‖_x`` in float32 for a radial ``v`` of Riemannian length 0.1.

    The geodesic length ``exp`` steps along comes from ``tangent_norm``. The literal
    ``sqrt(⟨v, v⟩_L)`` it replaced subtracts two numbers of size ``(cosh(a)·‖v‖)²``: it returns
    **exactly 0** here at every radius on this grid, so ``sinh(0)/0 → 1`` and the map degenerates
    into the finite, plausible ``x + v`` — a first-order retraction wearing an exponential map's
    name. That silent degeneracy is what this test exists to catch; the old spelling lands
    3.7e-2 relative away from ‖v‖_x at all four radii, 37x the bound.

    Both sides are read in float64 off the float32 result: the float32 ``dist`` costs 2.2e-3 of
    its own at a = 12, and at a = 14 a 0.1-nat *angular* separation would be 1.6 float32 ulps of
    an ambient coordinate (the step here is radial, which is the well-conditioned direction).
    Measured: 1.1e-7 / 8.6e-7 / 6.4e-7 / 5.1e-4 at a = 9 / 11 / 12 / 14. The a = 14 row has only
    2x of margin under the 1e-3 bound — it sits at the float32 chart's own resolution limit, and
    is kept because a = 14 is where ``tangent_norm``'s own float32 error starts to be visible
    (0.68 % on this vector) while the map still lands correctly.
    """
    c, dim = _LARGE_RADIUS_C, 16
    manifold32, manifold64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=F64)
    sqrt_c = np.sqrt(c)
    e1_D, _ = _hyperboloid_basis(dim)
    x32_A, x64_A = _f32_pair_at(a, c, e1_D)
    e_rad_A = -sqrt_c * np.concatenate([[np.sinh(a) / sqrt_c], (np.cosh(a) / sqrt_c) * e1_D])
    v32_A = jnp.asarray((0.1 * e_rad_A).astype(np.float32))
    v64_A = jnp.asarray(np.asarray(v32_A, dtype=np.float64))

    landed_A = jnp.asarray(np.asarray(manifold32.expmap(v32_A, x32_A, c), dtype=np.float64))
    landing = float(manifold64.dist(x64_A, landed_A, c))
    expected = float(manifold64.tangent_norm(v64_A, x64_A, c))
    assert abs(landing - expected) <= 1e-3 * expected, f"a={a}: {landing} vs {expected}"


# ---------------------------------------------------------------------------------------------
# Poincaré dist_0 slot 2 (VERSION_METRIC_TENSOR) at small radius.
#
# The arm used to evaluate ``acosh(1 + 2c‖x‖²/(1 - c‖x‖²))/√c``, whose whole radial signal sits in
# a perturbation of a leading 1: ``math_utils.acosh``'s ``1 + 10·eps`` domain clamp flattened every
# float32 radius below ``sqrt(5·eps/c)`` ≈ 7.7e-4/√c onto the constant ``acosh(1 + 10·eps)/√c``
# ≈ 1.5e-3/√c, and a second ``arg < 1 + MIN_NORM`` guard zeroed the band below
# ``sqrt(MIN_NORM/2c)`` ≈ 2.2e-8/√c in float64.
# Measured median relative error against a 60-digit ``decimal`` reference at c = 1, dim 8,
# before → after: 7.7e4 → 1.4e-8 at r = 1e-8, 7.7e2 → 1.4e-8 at 1e-6, 6.6e-3 → 5.3e-8 at 1e-3
# (float32); 1.0 → 1.7e-16 at 1e-8, 1.1e-5 → 0 at 1e-6 (float64). The ``jax.grad`` magnitude in the
# floored band was exactly 0 instead of the analytic 2
# (``logs/2026-09-03_poincare_origin_numerics/``).
#
# It is now the algebraically identical half-angle form ``2·arcsinh(√t)/√c``, ``t = c‖x‖²/(1-c‖x‖²)``,
# whose argument is linear in r near the origin. Same function, so this is not a new version slot.
# ---------------------------------------------------------------------------------------------

# Radii spanning the two formerly-zeroed bands (1e-8 … 1e-3) and the working range up to 0.9/√c.
_POINCARE_DIST_0_RADII = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5]
_POINCARE_DIST_0_RTOL = {jnp.float32: 1e-6, jnp.float64: 1e-14}


def _poincare_dist_0_decimal(r: float, c: float, prec: int = 60) -> float:
    """``2·atanh(√c·r)/√c`` at ``prec`` decimal digits.

    ``decimal`` has no ``atanh``, so it is built from the definition
    ``2·atanh(z) = ln((1+z)/(1-z))``; ``Decimal.ln`` and ``Decimal.sqrt`` are correctly rounded at
    the working precision, so the result is exact to far beyond float64.
    """
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        sqrt_c = decimal.Decimal(repr(c)).sqrt()
        z = sqrt_c * decimal.Decimal(repr(r))
        return float(((1 + z) / (1 - z)).ln() / sqrt_c)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", CURVATURES)
def test_poincare_metric_tensor_dist_0_matches_the_decimal_oracle_near_the_origin(dtype, c: float):
    """Slot 2 of ``Poincare.dist_0`` against a 60-digit ``decimal`` reference, r down to 1e-8.

    The reference is evaluated for the radius the *cast* point actually has, so the assertion
    measures the formula and not the float32 rounding of the input coordinates. Slot 0 rides along
    as an unchanged control: it was always accurate here, and it is what slot 2 must reproduce.
    """
    manifold = Poincare(dtype=dtype)
    rtol = _POINCARE_DIST_0_RTOL[dtype]
    rng = np.random.default_rng(23)

    for r in _POINCARE_DIST_0_RADII:
        direction = rng.normal(size=8)
        direction /= np.linalg.norm(direction)
        x_D = jnp.asarray((r * direction).astype(dtype))
        r_cast = float(np.linalg.norm(np.asarray(x_D, dtype=np.float64)))
        expected = _poincare_dist_0_decimal(r_cast, c)

        got_slot2 = float(manifold.dist_0(x_D, c, version_idx=2))
        got_slot0 = float(manifold.dist_0(x_D, c, version_idx=0))
        assert got_slot2 == pytest.approx(expected, rel=rtol), f"slot 2, r={r}"
        assert got_slot0 == pytest.approx(expected, rel=rtol), f"slot 0, r={r}"
        # The two arms are the same function; they must agree to rounding, not merely to tolerance.
        assert got_slot2 == pytest.approx(got_slot0, rel=10.0 * float(jnp.finfo(dtype).eps)), f"r={r}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", CURVATURES)
def test_poincare_metric_tensor_dist_0_gradient_is_two_at_the_origin(dtype, c: float):
    """``∂d₀/∂r → 2`` as r → 0, and the gradient stays finite at the exact origin.

    ``d₀ = 2·atanh(√c·r)/√c`` has ``dd₀/dr = 2/(1 - c·r²)``, i.e. exactly 2 at r = 0, so the
    gradient's magnitude is a direct read-out of the floor: the old arm returned **0** for every
    float32 radius ≤ 1e-6 (and ≤ 1e-3 at c = 0.3), because the ``where``-guard and the ``acosh``
    clamp both flatten the output there. At the exact origin the derivative does not exist; the
    library's convention (``safe_norm``) is the finite, direction-free 0.
    """
    manifold = Poincare(dtype=dtype)
    grad_fn = jax.grad(lambda z: manifold.dist_0(z, c, version_idx=2))

    direction = np.zeros(8)
    direction[0] = 1.0
    for r in [1e-8, 1e-6, 1e-4, 1e-3, 1e-2]:
        g_D = np.asarray(grad_fn(jnp.asarray((r * direction).astype(dtype))), dtype=np.float64)
        assert np.all(np.isfinite(g_D)), f"r={r}"
        assert float(np.linalg.norm(g_D)) == pytest.approx(2.0 / (1.0 - c * r**2), rel=1e-5), f"r={r}"

    g0_D = np.asarray(grad_fn(jnp.zeros(8, dtype=dtype)), dtype=np.float64)
    assert np.all(np.isfinite(g0_D))
    assert float(manifold.dist_0(jnp.zeros(8, dtype=dtype), c, version_idx=2)) == 0.0


# ---------------------------------------------------------------------------------------------
# Poincaré pairwise dist slot 2 (VERSION_METRIC_TENSOR) at small separation.
#
# The pairwise twin of the dist_0 defect above, and the same fix. The arm evaluated
# ``acosh(1 + 2t)/√c`` with ``t = c‖x - y‖²/((1 - c‖x‖²)(1 - c‖y‖²))``, so ``acosh``'s
# ``1 + 10·eps`` clamp flattened every pair with ``t < 5·eps`` onto exactly zero and an
# ``arg < 1 + MIN_NORM`` short-circuit zeroed a second band below ``t = MIN_NORM/2``. For two
# points at radius r the float32 separation floor is ``sqrt(5·eps/c)·(1 - c·r²)``: 1.2e-3/√c at the
# origin. Measured median relative error vs a 60-digit ``decimal`` reference at c = 1, dim 8,
# radius 1e-2, before → after: 7.7e4 → 3.0e-8 at separation 1e-8, 7.7e2 → 2.6e-8 at 1e-6, 6.7 →
# 2.3e-8 at 1e-4 (float32); 1.0 → 1.7e-16 at 1e-8, 5.4e-8 → 2.1e-16 at 1e-6 (float64). 23 of 60
# probed gradient cells had an exactly-zero gradient that is now the analytic λ(y)
# (``logs/2026-09-03_poincare_origin_numerics/``).
# ---------------------------------------------------------------------------------------------

_POINCARE_DIST_SEPARATIONS = [1e-8, 1e-6, 1e-4, 1e-2]
_POINCARE_DIST_RADII = [1e-2, 0.5]


def _poincare_dist_decimal(x_D: np.ndarray, y_D: np.ndarray, c: float, prec: int = 60) -> float:
    """``2·atanh(√c‖(-x) ⊕ y‖)/√c`` at ``prec`` decimal digits.

    Deliberately routed through **Möbius addition**, not the metric-tensor integral, so the oracle
    is independent of the formula under test. With ``u = -x``, ``v = y`` the Möbius numerator is
    ``A·(-x) + B·y`` and the denominator ``D``::

        A = 1 - 2c⟨x,y⟩ + c‖y‖²,  B = 1 - c‖x‖²,  D = 1 - 2c⟨x,y⟩ + c²‖x‖²‖y‖²
        ‖(-x) ⊕ y‖² = (A²‖x‖² - 2AB⟨x,y⟩ + B²‖y‖²) / D²

    Every input is a dot product of the exact float64 coordinates, and ``Decimal.ln``/``sqrt`` are
    correctly rounded at the working precision, so the result is exact far beyond float64.
    """
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dc = decimal.Decimal(repr(c))
        xx = sum((decimal.Decimal(float(v)) ** 2 for v in x_D), decimal.Decimal(0))
        yy = sum((decimal.Decimal(float(v)) ** 2 for v in y_D), decimal.Decimal(0))
        xy = sum(
            (decimal.Decimal(float(a)) * decimal.Decimal(float(b)) for a, b in zip(x_D, y_D, strict=True)),
            decimal.Decimal(0),
        )

        a_num = 1 - 2 * dc * xy + dc * yy
        b_num = 1 - dc * xx
        d_den = 1 - 2 * dc * xy + dc * dc * xx * yy
        norm = (a_num * a_num * xx - 2 * a_num * b_num * xy + b_num * b_num * yy).sqrt() / d_den

        sqrt_c = dc.sqrt()
        z = sqrt_c * norm
        return float(((1 + z) / (1 - z)).ln() / sqrt_c)


def _poincare_nearby_pair(r: float, s: float, dtype, seed: int = 41) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Two points at ball radius ``r``, separated by exactly ``s`` along an orthogonal direction."""
    rng = np.random.default_rng(seed)
    base_D = rng.normal(size=8)
    base_D /= np.linalg.norm(base_D)
    off_D = rng.normal(size=8)
    off_D -= np.dot(off_D, base_D) * base_D
    off_D /= np.linalg.norm(off_D)
    return jnp.asarray((base_D * r).astype(dtype)), jnp.asarray((base_D * r + off_D * s).astype(dtype))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("r", _POINCARE_DIST_RADII)
def test_poincare_metric_tensor_dist_matches_the_decimal_oracle_at_small_separation(dtype, c: float, r: float):
    """Slot 2 of ``Poincare.dist`` against a 60-digit Möbius-route reference, separations to 1e-8.

    Slot 0 rides along as an unchanged control: it was always accurate here, and it is what slot 2
    must reproduce — the two are the same function.
    """
    manifold = Poincare(dtype=dtype)
    rtol = _POINCARE_DIST_0_RTOL[dtype]

    for s in _POINCARE_DIST_SEPARATIONS:
        x_D, y_D = _poincare_nearby_pair(r, s, dtype)
        expected = _poincare_dist_decimal(np.asarray(x_D, dtype=np.float64), np.asarray(y_D, dtype=np.float64), c)

        got_slot2 = float(manifold.dist(x_D, y_D, c, version_idx=2))
        got_slot0 = float(manifold.dist(x_D, y_D, c, version_idx=0))
        assert got_slot2 > 0.0, f"r={r} s={s}: the acosh floor used to return exactly 0 here"
        assert got_slot2 == pytest.approx(expected, rel=rtol), f"slot 2, r={r} s={s}"
        assert got_slot0 == pytest.approx(expected, rel=rtol), f"slot 0, r={r} s={s}"
        assert got_slot2 == pytest.approx(got_slot0, rel=10.0 * float(jnp.finfo(dtype).eps)), f"r={r} s={s}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("r", _POINCARE_DIST_RADII)
def test_poincare_metric_tensor_dist_gradient_is_the_conformal_factor_at_small_separation(dtype, c: float, r: float):
    """``‖∂d(x,y)/∂y‖ → λ(y) = 2/(1 - c‖y‖²)`` as ``y → x``, and is exactly 0 at ``y == x``.

    The Riemannian unit-speed statement in Euclidean coordinates: the gradient magnitude of the
    geodesic distance is the conformal factor. It is a direct read-out of the floor — the old arm
    returned exactly **0** for every separation inside the `acosh` clamp, so a loss pulling two
    nearby points apart through slot 2 received no gradient at all. At ``y == x`` the derivative
    does not exist and the library's convention (`safe_norm`) is the finite, direction-free 0.
    """
    manifold = Poincare(dtype=dtype)
    grad_fn = jax.grad(lambda b, a: manifold.dist(a, b, c, version_idx=2))

    for s in _POINCARE_DIST_SEPARATIONS:
        x_D, y_D = _poincare_nearby_pair(r, s, dtype)
        g_D = np.asarray(grad_fn(y_D, x_D), dtype=np.float64)
        assert np.all(np.isfinite(g_D)), f"r={r} s={s}"
        lambda_y = 2.0 / (1.0 - c * float(np.dot(np.asarray(y_D, dtype=np.float64), np.asarray(y_D, dtype=np.float64))))
        assert float(np.linalg.norm(g_D)) == pytest.approx(lambda_y, rel=1e-4), f"r={r} s={s}"

    # Coincident: exactly 0 distance, and a finite (zero) gradient rather than a NaN.
    x_D, _ = _poincare_nearby_pair(r, 0.0, dtype)
    assert float(manifold.dist(x_D, x_D, c, version_idx=2)) == 0.0
    assert np.all(np.isfinite(np.asarray(grad_fn(x_D, x_D), dtype=np.float64)))


# ---------------------------------------------------------------------------------------------
# Norm policy on the hot path — one reduction, gradient-safe at zero, no additive floor.
#
# Every per-sample norm in the library is free of the additive floor: ``safe_sqrt(sum(v**2))``
# where the input can be exactly zero, a plain ``sqrt(const + sum(v**2))`` where a strictly
# positive constant is added, and ``floor_at(., MIN_NORM)`` *around* either where the norm is a
# divisor. That replaces two older idioms, but not to the same extent:
#
#   * the additive ``sqrt(sum(x**2) + MIN_NORM**2)``, whose ``1e-30`` floor dominates a genuinely
#     small vector — relative residual ``MIN_NORM²/(2r²)``: 5.0e-15 at float64 radius 1e-8, and
#     41 % at float32 radius 1e-15 (2.83e-15 returned where 2.00e-15 is correct). That defect is
#     what the tiny-radius oracles below still gate. It is gone from every site.
#   * the max-scaled two-reduction ``safe_norm``/``safe_hypot_norm``, which reads the data twice to
#     buy an overflow guard that only fires past float32 coordinate 1.8e19 — geodesic radius ~45
#     at ``c = 1``, ~139 at ``c = 0.1``, where a network is already diverging and the ``inf`` is the
#     intended signal. It gave way to the single reduction only on the
#     hot-path sites where the second memory pass measured slower; ``logmap_0``, every
#     ProperVelocity site, both PV isometries, the FHNN forward and the linear-attention
#     ``focus_transform`` keep it and stay finite past that coordinate.
#
# Past that coordinate the *converted* sites are loud rather than saturated, and what each one
# gives was measured rather than argued (float32, ``c = 1``; see
# ``logs/2026-09-04_safe_norm_hot_path_revert/contract/out_of_range_31403c2.log``): the hyperboloid
# ``proj``/``proj_batch``/``dist_0``, and the layers built on ``spatial_to_hyperboloid``, return
# ``inf`` with no NaN; the Poincaré/stereographic boundary clamp returns the origin, a finite point
# (the pre-1.2.0 behaviour, documented in the changelog), and ``Poincare.expmap`` inherits that
# clamp; ``FGGLinear`` returns non-finite values — NaN or ``inf``, depending on the input.
#
# The extreme-radius oracles below therefore test the *algorithm*, not float32's range: the two
# that can be stated exactly run in float64, and the one that cannot (``expmap_0`` past the
# ``sinh`` cap, where the capped spatial value squared overflows in float64 too) asserts the
# weaker but real contract — ``inf``, never NaN.
#
# ``safe_sqrt``'s double-``where`` is what supplies the exact ``0`` and the exactly-zero VJP at the
# zero vector; the zero-gradient oracle at the end of this section is the regression guard for the
# whole conversion. See ``logs/2026-09-03_safe_norm_sweep/inventory.md`` for the full site list.
# ---------------------------------------------------------------------------------------------

# Radii chosen so the residual is the *only* error term: at these radii atanh(z) == z to well
# beyond float64, so the analytic form is exact in both dtypes.
_TINY_RADIUS = {jnp.float32: 1e-15, jnp.float64: 1e-8}
# float32: the parent returns 2.83e-15 for 2.00e-15 (41 % off). float64: the parent's residual is
# MIN_NORM²/(2r²) = 5.0e-15, so 1e-14 would not gate it — 1e-15 does, and the sweep lands at ~1e-16.
_TINY_RADIUS_RTOL = {jnp.float32: 1e-6, jnp.float64: 1e-15}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("c", CURVATURES)
def test_poincare_dist_0_matches_the_analytic_form_at_a_tiny_radius(dtype, c: float):
    """``dist_0(x) == 2·atanh(√c‖x‖)/√c`` at a radius where the old ``+ MIN_NORM²`` dominated.

    The additive floor made ``‖x‖`` come back as ``sqrt(r² + 1e-30)``. At float32 ``r = 1e-15``
    that is ``1.41e-15``, i.e. a 41 % overestimate of the radius and of the distance; at float64
    ``r = 1e-8`` it is a 5e-15 relative overestimate. ``safe_norm`` returns ``r`` exactly.
    """
    manifold = Poincare(dtype=dtype)
    r = _TINY_RADIUS[dtype]
    x_D = jnp.zeros(4, dtype=dtype).at[0].set(dtype(r))

    expected = 2.0 * np.arctanh(np.sqrt(c) * r) / np.sqrt(c)
    got = float(manifold.dist_0(x_D, c))
    assert got == pytest.approx(expected, rel=_TINY_RADIUS_RTOL[dtype]), f"c={c} r={r}"

    # The same statement for the pairwise arm, whose numerator is the same norm.
    y_D = jnp.zeros(4, dtype=dtype)
    assert float(manifold.dist(y_D, x_D, c)) == pytest.approx(expected, rel=_TINY_RADIUS_RTOL[dtype])


# Above spatial radius sqrt(1/(2*c*eps)) -- 3.7e3 at c = 0.3 in float32, 6.7e7 in float64 --
# NO float of that dtype satisfies -x0² + ‖x_s‖² = -1/c: consecutive floats near x0 are 2·x0²·eps
# apart in the squared domain, and 1/c is smaller than that gap. (`nn/hyperboloid_core.py`
# documents the same limit.) So the enormous-radius band is checked against the *time slot*,
# x0 = sqrt(1/c + ‖x_s‖²), and the constraint itself at a radius the dtype can represent.
_OVERFLOW_RADII = [5e19, 1e20]  # far past float32's 1.8e19; representable in float64
_REPRESENTABLE_RADII = [1.0, 10.0, 100.0]


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("r", _OVERFLOW_RADII)
def test_hyperboloid_proj_time_slot_is_exact_at_an_enormous_radius(c: float, r: float):
    """``proj`` at spatial radius 5e19 to 1e20: ``x0 = sqrt(1/c + r²)`` to the dtype's rounding.

    This guards the *algorithm*, not float32's range. The radii are far past the float32 ceiling of
    1.8e19 — geodesic radius ~45 at ``c = 1``, ~139 at ``c = 0.1`` — where a network is already
    diverging; float64 is used so ``1/c + r²`` is representable and the assertion can be an
    equality against the reference value. What it would catch is a time slot built by rounding
    ``‖x_s‖`` and re-squaring it. It does *not* gate the ``1/c`` term: at ``r = 5e19`` that term is
    far below one float64 ulp of ``r²`` (≈ 5e23), so a time slot that lost it would pass here
    bit-identically. The ``_REPRESENTABLE_RADII`` control below is what gates ``1/c``.
    """
    manifold = Hyperboloid(dtype=jnp.float64)
    x_A = jnp.zeros(4, dtype=jnp.float64).at[1].set(jnp.float64(r))

    x0 = float(np.asarray(manifold.proj(x_A, c), dtype=np.float64)[0])
    reference = float(np.sqrt(1.0 / c + np.float64(r) ** 2))
    assert np.isfinite(x0), f"c={c} r={r}: x0={x0}"
    assert x0 == reference, f"c={c} r={r}: x0={x0:.6e} != sqrt(1/c + r^2)={reference:.6e}"

    # proj_batch must agree with proj row for row.
    batch = jnp.stack([x_A, x_A])
    x0_batch = np.asarray(manifold.proj_batch(batch, c), dtype=np.float64)[:, 0]
    assert np.all(x0_batch == reference), f"c={c} r={r}: {x0_batch}"


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize("r", _REPRESENTABLE_RADII)
def test_hyperboloid_proj_still_satisfies_the_constraint_in_the_ordinary_band(c: float, r: float):
    """The control: where float32 *can* represent ``-x0² + ‖x_s‖² = -1/c``, it still holds.

    Guards the overflow fix against having traded the ordinary regime for the extreme one.
    """
    manifold = Hyperboloid(dtype=jnp.float32)
    x_A = jnp.zeros(4, dtype=jnp.float32).at[1].set(jnp.float32(r))

    p64 = np.asarray(manifold.proj(x_A, c), dtype=np.float64)
    assert p64[0] > 0.0, "the time slot must stay on the upper sheet"
    minkowski = -(p64[0] ** 2) + float(np.dot(p64[1:], p64[1:]))
    assert minkowski == pytest.approx(-1.0 / c, rel=1e-3), f"c={c} r={r}"


@pytest.mark.parametrize("c", CURVATURES)
def test_hyperboloid_expmap_0_past_the_sinh_cap_is_infinite_not_nan(c: float):
    """``expmap_0`` of a length-1e19 tangent vector: ``x0 = inf``, spatial finite, no NaN.

    Unlike the two oracles around it this one cannot be restated in float64: ``sinh`` clips its
    argument at ``0.99·log(finfo.max)`` in *both* dtypes, so the capped spatial value (7.0e37 at
    ``c = 1``) squared overflows the time slot's ``1/c + sum(x_s**2)`` in float64 as well. The
    contract is therefore the weaker but real one — the point is loudly out of range rather than
    quietly saturated, and an ``inf`` stays visible downstream where a NaN would silently poison
    every parameter it touches.

    A tangent vector this long is 20 orders of magnitude past anything a training run produces;
    what this guards is that the failure mode stays ``inf``.
    """
    manifold = Hyperboloid(dtype=jnp.float32)
    v_A = jnp.zeros(4, dtype=jnp.float32).at[1].set(jnp.float32(1e19))

    y64 = np.asarray(manifold.expmap_0(v_A, c), dtype=np.float64)
    assert not np.any(np.isnan(y64)), f"c={c}: {y64}"
    assert np.isinf(y64[0]) and y64[0] > 0.0, f"c={c}: x0={y64[0]}"
    assert np.all(np.isfinite(y64[1:])), f"c={c}: {y64}"
    assert float(np.linalg.norm(y64[1:])) > 0.0, f"c={c}: {y64}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("traced_c", [False, True], ids=["static_c", "traced_c"])
def test_hyperboloid_time_slot_custom_jvp_matches_plain_autodiff(dtype, traced_c: bool, monkeypatch):
    """``_time_slot``'s ``custom_jvp`` reproduces what AD derives from ``sqrt(1/c + sum(x_s**2))``.

    The rule is there for the backward's XLA fusion shape, not for its arithmetic, so what this
    checks is that none of the arithmetic moved: the forward value bit for bit, and ``jax.grad``
    and ``jax.jvp`` of ``proj``, ``proj_batch`` and ``expmap_0`` equal the plain-autodiff values to
    the dtype's rounding. The cases are the ones a hand-written rule can get wrong where AD cannot:
    an exactly-zero tangent, the zero vector (where ``x0 = sqrt(1/c)`` is still positive), and a
    traced curvature, whose cotangent ``1/(2·x0)`` the rule states by hand and ``LearnableCurvature``
    consumes.
    """
    from hyperbolix.manifolds import hyperboloid as hyp_mod

    tol = 1e-6 if dtype is jnp.float32 else 1e-13
    manifold = Hyperboloid(dtype=dtype)
    c = jnp.asarray(0.7, dtype=dtype) if traced_c else 0.7
    x_A = jax.random.normal(jax.random.key(0), (5,), dtype=dtype)
    cases = [(x_A, jnp.ones_like(x_A)), (x_A, jnp.zeros_like(x_A)), (jnp.zeros_like(x_A), jnp.ones_like(x_A))]
    ops = {
        "proj": lambda z, cc: manifold.proj(z, cc),
        "proj_batch": lambda z, cc: manifold.proj_batch(jnp.stack([z, 2.0 * z]), cc),
        "expmap_0": lambda z, cc: manifold.expmap_0(z, cc),
    }

    def measure(fn, x_D, t_D) -> list:
        """``[value, d/dx, jvp along t, d/dc]`` of one op at one point; ``d/dc`` only if traced."""

        def loss(z, cc):
            return jnp.sum(jnp.sin(fn(z, cc)))

        row = [
            np.asarray(fn(x_D, c)),
            np.asarray(jax.grad(loss)(x_D, c)),
            np.asarray(jax.jvp(lambda z: fn(z, c), (x_D,), (t_D,))[1]),
        ]
        if traced_c:
            row.append(np.asarray(jax.grad(loss, argnums=1)(x_D, c)))
        return row

    got = {name: [measure(fn, x, t) for x, t in cases] for name, fn in ops.items()}
    # The reference: the same time slot with no custom rule, so JAX differentiates it itself.
    monkeypatch.setattr(hyp_mod, "_time_slot", lambda x_s, inv_c: jnp.sqrt(inv_c + jnp.sum(x_s**2, axis=-1)))

    for name, fn in ops.items():
        for i, ((x, t), new) in enumerate(zip(cases, got[name], strict=True)):
            ref = measure(fn, x, t)
            np.testing.assert_array_equal(new[0], ref[0], err_msg=f"{name} case {i} forward")
            labels = ("d/dx", "jvp", "d/dc")[: len(new) - 1]
            for label, a, b in zip(labels, new[1:], ref[1:], strict=True):
                np.testing.assert_allclose(a, b, rtol=tol, atol=tol, err_msg=f"{name} case {i} {label}")


@pytest.mark.parametrize("r", [1e19, 1e20])
def test_poincare_proj_clamps_a_far_point_to_the_boundary_not_to_the_origin(r: float):
    """``_proj`` of a point at radius 1e19 to 1e20 must land on the ball boundary, not on the origin.

    This guards the *clamp*, not the dtype's range, so it runs in float64 where ``sum(x**2)`` is
    representable at these radii. The failure it gates is a norm that comes back non-finite: the
    clamp is then ``x · (max_norm / inf) = 0`` and the farthest possible input produces the
    *origin*, the point that is farthest from where it belongs. (In float32 past coordinate 1.8e19
    that is exactly what happens, deliberately — see the section comment.)
    """
    c = 1.0
    x_D = jnp.zeros(4, dtype=jnp.float64).at[0].set(jnp.float64(r))
    p_D = np.asarray(_proj(x_D, c), dtype=np.float64)

    max_norm = (1.0 - float(np.finfo(np.float64).eps) ** 0.75) / np.sqrt(c)
    assert float(np.linalg.norm(p_D)) == pytest.approx(max_norm, rel=1e-5), f"r={r}"


def _zero_gradient_cases() -> list[tuple[str, object, object]]:
    """``(name, fn, x0)`` triples whose gradient at ``x0`` must be exactly zero, not NaN."""
    c = 1.0
    zeros_D = jnp.zeros(4, dtype=F64)
    zeros_6 = jnp.zeros(6, dtype=F64)
    euc, poi, pv = Euclidean(dtype=F64), Poincare(dtype=F64), ProperVelocity(dtype=F64)
    hyp, ster = Hyperboloid(dtype=F64), Stereographic(dtype=F64)
    prod = ProductManifold((Poincare(dtype=F64), 3), (Euclidean(dtype=F64), 3), dtype=F64)
    origin_A = hyp.create_origin(c, 3)
    return [
        ("euclidean.dist_0", lambda v: euc.dist_0(v, c), zeros_D),
        ("euclidean.dist(x, x)", lambda v: euc.dist(v, v, c), zeros_D),
        ("euclidean.tangent_norm", lambda v: euc.tangent_norm(v, zeros_D, c), zeros_D),
        ("poincare.dist_0", lambda v: poi.dist_0(v, c), zeros_D),
        ("poincare.dist(x, x)", lambda v: poi.dist(v, v, c), zeros_D),
        ("poincare.tangent_norm", lambda v: poi.tangent_norm(v, zeros_D, c), zeros_D),
        ("stereographic.dist_0", lambda v: ster.dist_0(v, c), zeros_D),
        ("stereographic.tangent_norm", lambda v: ster.tangent_norm(v, zeros_D, c), zeros_D),
        ("pv.dist_0", lambda v: pv.dist_0(v, c), zeros_D),
        ("pv.tangent_norm", lambda v: pv.tangent_norm(v, zeros_D, c), zeros_D),
        ("hyperboloid.tangent_norm", lambda v: hyp.tangent_norm(v, origin_A, c), jnp.zeros(4, dtype=F64)),
        ("product.dist_0", lambda v: prod.dist_0(v, [c, 0.0]), zeros_6),
        ("product.dist(x, x)", lambda v: prod.dist(v, v, [c, 0.0]), zeros_6),
        ("product.tangent_norm", lambda v: prod.tangent_norm(v, zeros_6, [c, 0.0]), zeros_6),
    ]


@pytest.mark.parametrize("name,fn,x0", _zero_gradient_cases(), ids=[c[0] for c in _zero_gradient_cases()])
def test_converted_norms_have_an_exactly_zero_gradient_at_the_zero_vector(name, fn, x0):
    """Every norm site below gives ``grad == 0`` at the zero vector — not NaN, not inf.

    The 14 paths deliberately span both spellings the library uses, because the guarantee has to
    hold either way: the one-pass ``safe_sqrt(sum(v**2))`` at the sites that were converted, and
    the max-scaled two-pass ``safe_norm``/``safe_hypot_norm`` at the sites that kept it. Both are
    the same double-``where`` construction, and both produce zero — the finite, direction-free
    choice at a point where the derivative does not exist. Measured on the parent, the Euclidean,
    Proper-Velocity ``tangent_norm`` and every ``ProductManifold`` entry returned NaN (bare
    ``jnp.linalg.norm``, or ``sqrt'(0) = inf`` meeting a zero cotangent).
    """
    g = np.asarray(jax.grad(fn)(x0), dtype=np.float64)
    assert np.all(np.isfinite(g)), f"{name}: {g}"
    assert np.all(g == 0.0), f"{name}: {g}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_safe_sqrt_is_exact_and_zero_gradient_at_zero(dtype):
    """The new ``math_utils.safe_sqrt``: value of ``jnp.sqrt``, derivative 0 (not inf) at 0."""
    from hyperbolix.utils.math_utils import safe_sqrt

    x = jnp.asarray([0.0, 1e-30, 1e-8, 1.0, 4.0, 1e30], dtype=dtype)
    np.testing.assert_array_equal(np.asarray(safe_sqrt(x)), np.asarray(jnp.sqrt(x)))

    g = np.asarray(jax.grad(lambda v: safe_sqrt(v))(jnp.asarray(0.0, dtype=dtype)))
    assert g == 0.0
    # Away from zero it is the ordinary derivative.
    g1 = float(jax.grad(lambda v: safe_sqrt(v))(jnp.asarray(4.0, dtype=dtype)))
    assert g1 == pytest.approx(0.25, rel=1e-6)


_COLLINEAR_SCALES = (1.0, 2.0, 1.7, 0.3)
"""``r_y/r_x`` along the shared ray. ``1.0`` on the same ray is ``y = x`` exactly."""


@pytest.mark.parametrize("dtype", [jnp.float32, F64], ids=["f32", "f64"])
@pytest.mark.parametrize(("kind", "sign"), [("same_ray", 1.0), ("anti_ray", -1.0)])
def test_hyperboloid_logmap_squared_norm_gradient_is_exact_on_the_collinear_set(kind, sign, dtype):
    """``∇_{y_s} ‖log_x(y)‖²_x`` against its closed form when ``x`` and ``y`` share a ray.

    ``‖log_x(y)‖_x = d(x, y)`` by construction, so the reference is the closed form of ``∇d²``,
    evaluated in 80-bit from the *stored* spatial parts with the time slots rebuilt there::

        u = c·(x₀y₀ - ⟨x_s, y_s⟩),   d = arccosh(u)/√c,
        ∇_{y_s} d² = 2·d·√c·(x₀·y_s/y₀ - x_s)/√(u² - 1)

    It assumes nothing about the pair's geometry, which matters here: rounding ``λ·x_s`` to the dtype
    scatters ``y_s`` off the ray by an angle ``ψ ~ eps``, and a reference that assumed exact
    collinearity would charge the code for the resulting (genuine) transverse gradient. At ``y = x``
    exactly, ``d = 0`` and the gradient is identically zero — the ``arccosh`` form is not used there,
    since ``u`` is only ``1`` to within one rounding of ``cosh²(a)``.

    The comparison scale is the reference's own max-norm, floored at ``1/(√c·y₀)`` = ``∂d²/∂r_y``
    per unit ``d``, so the ``y = x`` cell still has a physical scale to divide by.

    This is the configuration where the geodesic frame's angular leg used to be
    ``normalize(ŷ_s - ⟨x̂_s, ŷ_s⟩·x̂_s)``: that argument is zero up to rounding, so the
    normalization's derivative was arbitrary, and multiplied by a ``sin φ`` that was itself only
    ``O(rounding)`` it left an **O(1)** error in the gradient while the forward value stayed right.
    :func:`~hyperbolix.manifolds.hyperboloid._logmap_direction` now returns the unnormalized
    ``perp_y``, which is smooth across the whole collinear set.

    Measured worst over the grid: 3.8e-15 (float64) and 1.4e-6 (float32), against the bounds below —
    5.2x and 4.4x of margin. The spelling this replaced is **6.3e-1 (float64) and 1.1 (float32)** on
    exactly this grid: on a collinear pair its gradient was wrong by 63 % and 114 %, in both dtypes,
    at every radius.

    **Why the radii stop at 2.** The transverse part of the true ``∇d²`` at a rounding-level ``ψ`` is
    ``ψ·sinh(a)·cosh(b)/sinh θ`` relative to the radial part, and ``ψ`` is itself only pinned to one
    ``eps`` by the stored coordinates — so above ``a ≈ 3`` no implementation reading those
    coordinates can resolve it. The per-radius table in
    ``logs/2026-09-08_hyperboloid_tangent_primitives/step2e_test_bounds.out`` shows that floor
    entering: this spelling runs 2.2e-15 / 3.8e-15 / 2.5e-14 / 1.4e-12 in float64 at
    ``a = 0.5 / 2 / 3 / 5`` while the previous one stays at 3.6e-1 throughout.
    """
    bound = 2e-14 if dtype is F64 else 6e-6
    manifold = Hyperboloid(dtype=dtype)

    def logsq(y_s_D, x_A, cc):
        # Differentiate w.r.t. the SPATIAL part with the time slot rebuilt on-sheet: that is the
        # gradient of the function restricted to the manifold. A raw ``jax.grad`` w.r.t. the ambient
        # point would split the radial support between ``y₀`` and ``y_s`` (see ``_polar_frame``).
        y_A = manifold.proj(jnp.concatenate([jnp.zeros(1, dtype=y_s_D.dtype), y_s_D]), cc)
        return manifold.tangent_norm(manifold.logmap(y_A, x_A, cc), x_A, cc) ** 2

    for c in CURVATURES:
        c_ld, sqrt_c_ld = _LD(c), np.sqrt(_LD(c))
        for dim in (5, 64):
            rng = np.random.default_rng([97, dim])
            e_D = rng.normal(size=dim)
            e_D /= np.linalg.norm(e_D)
            for a in (0.5, 1.0, 2.0):
                x_s_D = np.asarray((np.sinh(a) / np.sqrt(c)) * e_D, dtype=dtype)
                for scale in _COLLINEAR_SCALES:
                    coincident = kind == "same_ray" and scale == 1.0
                    y_s_D = x_s_D if coincident else np.asarray(sign * scale * x_s_D, dtype=dtype)
                    x_A = _hyperboloid_point_from_spatial(x_s_D, c, dtype)

                    x_ld = np.asarray(x_s_D, dtype=_LD)
                    y_ld = np.asarray(y_s_D, dtype=_LD)
                    x0 = np.sqrt(_LD(1.0) / c_ld + np.sum(x_ld * x_ld))
                    y0 = np.sqrt(_LD(1.0) / c_ld + np.sum(y_ld * y_ld))
                    if coincident:
                        expected_D = np.zeros(dim, dtype=np.float64)
                    else:
                        u = c_ld * (x0 * y0 - np.sum(x_ld * y_ld))
                        d_ld = np.arccosh(max(u, _LD(1.0))) / sqrt_c_ld
                        expected_D = np.asarray(
                            (2.0 * d_ld * sqrt_c_ld / np.sqrt(u * u - _LD(1.0))) * (x0 * y_ld / y0 - x_ld),
                            dtype=np.float64,
                        )
                    comparison = max(float(np.max(np.abs(expected_D))), float(1.0 / (sqrt_c_ld * y0)))

                    got_D = np.asarray(jax.grad(logsq)(jnp.asarray(y_s_D), x_A, c), dtype=np.float64)
                    err = float(np.max(np.abs(got_D - expected_D))) / comparison
                    assert err <= bound, f"c={c} dim={dim} a={a} r_y/r_x={sign * scale}: {err:.3e}"


# =============================================================================================
# M1-16 — Klein ball: Decimal oracle battery for dist / logmap
#
# The Klein chart is the Poincaré ball's Euclidean ball with straight-chord geodesics and the
# non-conformal metric ``g_x(u, v) = (u·v)/g_x + c(x·u)(x·v)/g_x²``, ``g_x = 1 - c‖x‖²``. A point at
# scaled radius ``a = √c·d₀`` has ``√c‖x‖ = tanh(a)`` and ``g_x = sech²(a)``, so the chart ends where
# ``sech²(a)`` reaches ``_proj``'s boundary floor: ``a ≈ 6.3`` (float32) / ``13.9`` (float64) at
# ``c = 1``. The library ``dist`` is ``asinh(√(c·N/(g_x·g_y)))/√c`` with ``N = g_x‖w‖² + c(x·w)²``,
# ``w = y - x`` — a sum of non-negative terms, where the literal
# ``acosh((1 - c x·y)/√(g_x·g_y))`` subtracts two O(1) numbers to get ``cosh(√c·d) - 1``.
#
# The oracle mirrors the M1-15 hyperboloid battery: the points are STORED in the dtype under test,
# and every dependent quantity (``g_x``, ``g_y``, ``w``, ``N``) is formed from the stored coordinates
# in 80-digit Decimal, so input rounding is never charged to the library. What is charged is the
# arithmetic error of any float evaluation of the chart, whose dominant term is the boundary gap —
# see :func:`_klein_gap_rounding`.
# =============================================================================================

_KLEIN_RADII = {
    jnp.float32: (0.01, 1.0, 3.0, 5.0, 6.0),
    jnp.float64: (0.01, 1.0, 3.0, 5.0, 6.0, 10.0, 13.0),
}
"""Scaled radius ``a = √c·d₀`` of the first point, per dtype, capped below the chart's ceiling."""

_KLEIN_CONFIGS = (
    # ("radial", Δ): second point on the SAME ray at scaled radius a + Δ (Δ < 0 goes inward, and
    # through the origin to the mirrored side when a + Δ < 0).
    ("radial", 1e-6),
    ("radial", 1e-3),
    ("radial", 1.0),
    ("radial", -1.0),
    # ("angular", ψ): second point at the SAME radius, angle ψ at the origin.
    ("angular", 1e-3),
    ("angular", 0.1),
    ("angular", 1.0),
    ("angular", np.pi),
    # ("generic", t): y = x + t·(1 - tanh a)/√c·v, v a fixed random unit vector — a step of a fixed
    # fraction of the Euclidean distance to the boundary, i.e. a CLOSE pair at every radius.
    ("generic", 1e-2),
    ("generic", 0.3),
)


class _KleinCase(NamedTuple):
    """One stored (x, y) pair plus its Decimal-oracle truth. See ``_klein_case``."""

    x_D: jnp.ndarray
    y_D: jnp.ndarray
    d_ref: float
    u_ref_D: np.ndarray  # log_x(y), Decimal oracle cast to float64
    g_x: float  # 1 - c‖x‖² of the stored x, Decimal oracle cast to float64
    g_y: float
    label: str


def _klein_gap_floor(c: float, dtype) -> float:
    """``_gyrovector_core._boundary_floor`` restated: the smallest gap on a ``_proj``-ected point.

    ``_proj`` caps the norm at ``(1 - m)/√c`` with ``m = eps**0.75``, so ``1 - c‖x‖² ≥ 2m - m²`` at every
    ``c`` (it was ``2√c·m - c·m²`` under the absolute margin ``1/√c - m``, the same at c = 1). The
    library floors ``g_x`` at half of it; a case whose stored gap sits near it is past the chart's
    ceiling and is skipped rather than measured against the floor.
    """
    del c  # the relative margin leaves the same gap at every curvature
    m = float(np.finfo(dtype).eps) ** 0.75
    return 2.0 * m - m * m


def _klein_gap_rounding(g_x: float, g_y: float, eps: float) -> float:
    """Relative error of a float evaluation of the boundary gaps: ``eps/min(g_x, g_y)`` = ``eps·cosh²(a)``.

    Forming ``c‖x‖²`` costs one rounding of an O(1) number — an absolute error ``~eps`` — and the
    subtraction ``1 - c‖x‖²`` hands that absolute error to a result of size ``g_x = sech²(a)``, so
    the gap is known only to relative ``eps/g_x = eps·cosh²(a)``. Every Klein pair quantity divides
    by ``g_x·g_y`` (``S²`` in ``dist``, ``√(g_x/g_y)`` in ``logmap``, ``g_x²`` in ``tangent_norm``) and
    inherits it; the farther point dominates. This is not input rounding (the oracle reads the
    stored coordinates) but the arithmetic floor of the chart itself: the gap is the one quantity
    the ball chart has to form by subtraction.

    Worked number: float32 at ``a = 4``, ``g = sech²(4) = 1.34e-3``, so
    ``eps/g = 1.19e-7/1.34e-3 = 8.9e-5``; at ``a = 6`` it is ``4.8e-3``. Float64 at ``a = 13``:
    ``2.2e-16·cosh²(13) = 1.5e-5``. The measured library error tracks it (probe
    ``logs/2026-09-28_klein-manifold/probe_klein.out``: median 1.2e-5 at ``a = 4``, 7.5e-4 at
    ``a = 6`` in float32).
    """
    return eps / min(g_x, g_y)


def _klein_decimal_oracle(x_D: np.ndarray, y_D: np.ndarray, c: float, prec: int = 80):
    """``(d, log_x(y), g_x, g_y)`` in ``prec``-digit Decimal from the stored coordinates.

    ``sinh²(√c·d) = c·N/(g_x·g_y)`` with ``N = g_x‖w‖² + c(x·w)²``, ``w = y - x``;
    ``d = ln(s + √(s² + 1))/√c`` with ``s = sinh(√c·d)``. Klein geodesics are straight chords, so
    ``log_x(y) = d·w/‖w‖_x`` with ``‖w‖_x = √N/g_x``. Converting a binary float to ``Decimal`` is
    exact, and at 80 digits the gap's cancellation (11 digits at ``a = 13``) cannot reach the result.
    """
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        c_d = decimal.Decimal(float(c))
        xs = [decimal.Decimal(float(v)) for v in x_D]
        ys = [decimal.Decimal(float(v)) for v in y_D]
        ws = [b - a for a, b in zip(xs, ys, strict=True)]
        g_x = 1 - c_d * sum(v * v for v in xs)
        g_y = 1 - c_d * sum(v * v for v in ys)
        xw = sum(a * b for a, b in zip(xs, ws, strict=True))
        n = g_x * sum(v * v for v in ws) + c_d * xw * xw
        s2 = c_d * n / (g_x * g_y)
        s = s2.sqrt()
        d = (s + (s2 + 1).sqrt()).ln() / c_d.sqrt()
        coef = d * g_x / n.sqrt() if n > 0 else decimal.Decimal(0)
        return d, [coef * v for v in ws], g_x, g_y


def _klein_generic_direction(dim: int) -> np.ndarray:
    """Fixed random unit vector for the ``generic`` configurations."""
    v = np.random.default_rng([23, dim]).normal(size=dim)
    return v / np.linalg.norm(v)


def _klein_case(a: float, kind: str, param: float, c: float, dim: int, dtype) -> _KleinCase | None:
    """Build one oracle case, or ``None`` if the stored pair coincides or leaves the chart."""
    e1, e2 = _hyperboloid_basis(dim)
    sqrt_c = np.sqrt(c)
    x64 = (np.tanh(a) / sqrt_c) * e1
    if kind == "radial":
        y64 = (np.tanh(a + param) / sqrt_c) * e1
    elif kind == "angular":
        y64 = (np.tanh(a) / sqrt_c) * (np.cos(param) * e1 + np.sin(param) * e2)
    else:
        y64 = x64 + param * (1.0 - np.tanh(a)) / sqrt_c * _klein_generic_direction(dim)
    # Built in float64, THEN rounded: the oracle below reads the rounded values.
    x_D = np.asarray(x64, dtype=dtype)
    y_D = np.asarray(y64, dtype=dtype)

    d_dec, u_dec, g_x_dec, g_y_dec = _klein_decimal_oracle(x_D, y_D, c)
    d_ref, g_x, g_y = float(d_dec), float(g_x_dec), float(g_y_dec)
    if d_ref == 0.0 or min(g_x, g_y) < 2.0 * _klein_gap_floor(c, dtype):
        return None
    u_ref_D = np.array([float(v) for v in u_dec])
    label = f"c={c} dim={dim} a={a} {kind}({param:g}) d={d_ref:.6g}"
    return _KleinCase(jnp.asarray(x_D), jnp.asarray(y_D), d_ref, u_ref_D, g_x, g_y, label)


@functools.cache
def _klein_cases(c: float, dtype) -> tuple[_KleinCase, ...]:
    """Every case of the (radius x configuration x dim) grid that the stored pair can represent."""
    cases = []
    for dim in (2, 10):
        for a in _KLEIN_RADII[dtype]:
            for kind, param in _KLEIN_CONFIGS:
                case = _klein_case(a, kind, param, c, dim, dtype)
                if case is not None:
                    cases.append(case)
    return tuple(cases)


_KLEIN_DTYPES = [(jnp.float32, 8.0 * float(np.finfo(np.float32).eps)), (jnp.float64, 8.0 * float(np.finfo(np.float64).eps))]
"""``(dtype, rtol)``: the dtype constant of every Klein bound, ``8·eps`` — its value at the origin.

Measured worst relative error over the cases with ``g_min > 0.5`` (``a < 0.66``): 2.5e-7 = 2.1 eps
(float32) and 4.3e-16 = 2.0 eps (float64), across ``dist``, ``logmap``, ``tangent_norm`` and the
symmetry gap (``logs/2026-09-28_klein-manifold/probe_klein_oracle_bounds.out``)."""

_KLEIN_K = 4.0
"""Multiplier ``K`` of :func:`_klein_gap_rounding`, one value for every battery quantity.

Calibrated on the cases with ``g_min < 0.1`` (``a > 1.8``) after removing the ``8·eps`` constant:
the worst ``err/(eps/g_min)`` is 1.08 (float64, ``c = 2.5``, ``a = 10``, ``dist`` of a radial 1e-6
pair) and 0.93 (float32, ``c = 0.3``, ``a = 5``), with a median of 0.06-0.22 depending on the
quantity (``logs/2026-09-28_klein-manifold/probe_klein_oracle_k_far.out``). ``K = 4`` leaves
~3.7x of margin over the worst case."""


def _klein_tol(case: _KleinCase, dtype, rtol: float) -> float:
    """Relative bound ``rtol + K·eps·cosh²(a)`` of one battery case."""
    eps = float(np.finfo(dtype).eps)
    return rtol + _KLEIN_K * _klein_gap_rounding(case.g_x, case.g_y, eps)


@pytest.mark.parametrize(("dtype", "rtol"), _KLEIN_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_dist_matches_the_decimal_oracle(dtype, rtol: float, c: float):
    """``dist`` vs the 80-digit reference at the stored points, relative error ``≤ rtol + K·eps·cosh²(a)``."""
    manifold = Klein(dtype=dtype)
    cases = _klein_cases(c, dtype)
    assert len(cases) >= 40, f"grid collapsed to {len(cases)} cases"
    for case in cases:
        d = float(manifold.dist(case.x_D, case.y_D, c))
        tol = _klein_tol(case, dtype, rtol)
        assert abs(d - case.d_ref) <= tol * case.d_ref, f"{case.label}: {d} vs {case.d_ref} (rel tol {tol:.3e})"


@pytest.mark.parametrize(("dtype", "rtol"), _KLEIN_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_logmap_matches_the_decimal_oracle(dtype, rtol: float, c: float):
    """``logmap`` vs ``d·w·g_x/√N`` from the same reference, relative vector error in the max-norm."""
    manifold = Klein(dtype=dtype)
    cases = _klein_cases(c, dtype)
    assert len(cases) >= 40, f"grid collapsed to {len(cases)} cases"
    for case in cases:
        u = np.asarray(manifold.logmap(case.y_D, case.x_D, c), dtype=np.float64)
        scale = float(np.max(np.abs(case.u_ref_D)))
        err = float(np.max(np.abs(u - case.u_ref_D))) / scale
        tol = _klein_tol(case, dtype, rtol)
        assert err <= tol, f"{case.label}: relative logmap error {err:.3e} > {tol:.3e}"


@pytest.mark.parametrize(("dtype", "rtol"), _KLEIN_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_tangent_norm_of_logmap_equals_dist(dtype, rtol: float, c: float):
    """``‖log_x(y)‖_x == d(x, y)``, both library calls, held to the Decimal ``d_ref``'s bound."""
    manifold = Klein(dtype=dtype)
    cases = _klein_cases(c, dtype)
    assert len(cases) >= 40, f"grid collapsed to {len(cases)} cases"
    for case in cases:
        u = manifold.logmap(case.y_D, case.x_D, c)
        norm = float(manifold.tangent_norm(u, case.x_D, c))
        tol = _klein_tol(case, dtype, rtol)
        assert abs(norm - case.d_ref) <= tol * case.d_ref, f"{case.label}: ‖log‖ = {norm} vs d = {case.d_ref}"


@pytest.mark.parametrize(("dtype", "rtol"), _KLEIN_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_dist_is_symmetric_to_the_battery_bound(dtype, rtol: float, c: float):
    """``d(x, y) == d(y, x)`` to the ``dist`` bound — not bitwise.

    ``N = g_x‖w‖² + c(x·w)²`` is not symmetric term by term (``g_y‖w‖² + c(y·w)²`` is the same number
    only in exact arithmetic), so the two orders round differently. Each order sits inside the
    oracle bound on its own, so their gap could in principle need twice it; measured, it needs at
    most 0.92 of ``eps/g_min`` (median ~1e-4 of it), so one bound is asserted.
    """
    manifold = Klein(dtype=dtype)
    for case in _klein_cases(c, dtype):
        forward = float(manifold.dist(case.x_D, case.y_D, c))
        backward = float(manifold.dist(case.y_D, case.x_D, c))
        tol = _klein_tol(case, dtype, rtol)
        assert abs(forward - backward) <= tol * case.d_ref, f"{case.label}: {forward} vs {backward}"


@pytest.mark.parametrize(("dtype", "rtol"), _KLEIN_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_literal_acosh_dist_violates_the_battery_bound(dtype, rtol: float, c: float):
    """Negative control: the literal ``acosh((1 - c x·y)/√(g_x·g_y))/√c`` fails the bound on close far pairs.

    Evaluated in the dtype under test on the same stored cases. For a close pair the argument is
    ``cosh(√c·d) = 1 + O(d²)``, formed as a quotient of two O(g) numbers that each carry an
    absolute ``eps`` error — so ``acosh`` reads ``d`` off a difference buried at relative
    ``eps·cosh²(a)/(c·d²)``. A battery the literal could pass would have no teeth.

    "Close far pair": ``√c·d ≤ 1e-2`` with the farther point at ``g ≤ 0.01`` (``a ≥ 2.3``), 8-28
    cases per cell. Measured: the literal violates the bound on every one of them in every cell,
    with a median of 381-6300x the bound (float32) and 6.8e4-1.0e5x (float64), worst 2.0e4-8.2e4x
    and 1.4e11-2.5e11x; the library ``dist`` stays at ≤ 0.27x on the whole grid. The least-violated
    single case is 1.07x (float32, ``c = 2.5``), so the assertion is on the median, not on every case.
    """
    sqrt_c = np.sqrt(c)

    def literal(x_D, y_D):
        g_x = 1.0 - c * jnp.dot(x_D, x_D)
        g_y = 1.0 - c * jnp.dot(y_D, y_D)
        arg = (1.0 - c * jnp.dot(x_D, y_D)) / jnp.sqrt(g_x * g_y)
        return jnp.arccosh(jnp.maximum(arg, 1.0)) / sqrt_c

    close_far = [
        case for case in _klein_cases(c, dtype) if np.sqrt(c) * case.d_ref <= 1e-2 and min(case.g_x, case.g_y) <= 0.01
    ]
    assert len(close_far) >= 6, f"only {len(close_far)} close far pairs"
    ratios = []
    for case in close_far:
        d = float(literal(case.x_D, case.y_D))
        ratios.append(abs(d - case.d_ref) / (_klein_tol(case, dtype, rtol) * case.d_ref))
    assert float(np.median(ratios)) >= 10.0, f"literal median is only {np.median(ratios):.1f}x the bound"
    assert max(ratios) >= 100.0, f"literal worst is only {max(ratios):.1f}x the bound"


# ---------------------------------------------------------------------------------------------
# Klein configurations with an analytic answer
# ---------------------------------------------------------------------------------------------


def _decimal_atanh(z: decimal.Decimal) -> decimal.Decimal:
    """``artanh(z) = ½·ln((1 + z)/(1 - z))`` in the ambient Decimal context."""
    return ((1 + z) / (1 - z)).ln() / 2


def _decimal_scaled_norm(x_D: np.ndarray, c: float) -> decimal.Decimal:
    """``√c·‖x‖`` of the stored coordinates, in the ambient Decimal context."""
    return (decimal.Decimal(float(c)) * sum(decimal.Decimal(float(v)) ** 2 for v in x_D)).sqrt()


_KLEIN_RAY_CASES = [(dtype, rtol, a) for dtype, rtol in _KLEIN_DTYPES for a in (0.5, *_KLEIN_RADII[dtype][2:])]
_KLEIN_RAY_IDS = [f"{a:g}-{'f32' if dtype is jnp.float32 else 'f64'}" for dtype, _, a in _KLEIN_RAY_CASES]


@pytest.mark.parametrize(("dtype", "rtol", "a"), _KLEIN_RAY_CASES, ids=_KLEIN_RAY_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_dist_on_a_shared_ray_is_the_atanh_radius_difference(dtype, rtol: float, c: float, a: float):
    """Same ray: ``d = |artanh(√c·r_y) - artanh(√c·r_x)|/√c``; opposite rays: the sum.

    One-dimensional facts about the geodesic through the origin. ``y = x/2`` is an exact halving
    of every stored component, so the stored pair is collinear by construction (no rounding-level
    angle) and ``r_y = r_x/2`` exactly; ``-y`` is exact too. The expected values are evaluated in
    Decimal from the stored ``r_x``, since float64 ``artanh`` at ``√c·r = 1 - 1e-11`` (``a = 13``)
    would itself lose five digits. Same relative bound as the battery, with ``g`` of the stored x.
    """
    manifold = Klein(dtype=dtype)
    direction = np.random.default_rng([31, round(10 * a)]).normal(size=4)
    x_D = np.asarray((np.tanh(a) / np.sqrt(c)) * direction / np.linalg.norm(direction), dtype=dtype)
    y_D = np.ldexp(x_D, -1).astype(dtype)  # exact halving
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        z_x = _decimal_scaled_norm(x_D, c)
        sqrt_c = decimal.Decimal(float(c)).sqrt()
        same = float((_decimal_atanh(z_x) - _decimal_atanh(z_x / 2)) / sqrt_c)
        opposite = float((_decimal_atanh(z_x) + _decimal_atanh(z_x / 2)) / sqrt_c)
        g_x = float(1 - z_x * z_x)
    eps = float(np.finfo(dtype).eps)
    tol = rtol + _KLEIN_K * _klein_gap_rounding(g_x, g_x, eps)

    x, y = jnp.asarray(x_D), jnp.asarray(y_D)
    for label, got, want in (
        ("x->y", manifold.dist(x, y, c), same),
        ("y->x", manifold.dist(y, x, c), same),
        ("x->-y", manifold.dist(x, -y, c), opposite),
    ):
        assert abs(float(got) - want) <= tol * want, f"{label}: {float(got)} vs {want} (rel tol {tol:.3e})"


def _klein_dist_0_bound(a: float, eps: float) -> float:
    """Derived relative error of ``dist_0`` at scaled radius ``a``: ``½·eps·cosh²(a)·tanh(a)/a``.

    ``dist_0 = asinh(S)/√c`` with ``S = √c‖x‖/√g``. The gap carries relative error ``eps·cosh²(a)``
    (:func:`_klein_gap_rounding`), so ``S`` carries half of it, and ``asinh`` maps a relative error
    of ``S`` to one of ``d`` with gain ``S/(√(1 + S²)·asinh S) = tanh(a)/a`` (≤ 1, → 1 at the
    origin). Worked numbers: float32 at ``a = 1`` is 4.4e-8, at ``a = 3`` 2.0e-6 — so the 1e-6
    float32 target holds only out to ``a ≈ 2.5`` (``√c·r ≈ 0.987``); float64 meets 1e-14 out to
    ``a ≈ 3.3``.
    """
    return 0.5 * eps * np.cosh(a) ** 2 * np.tanh(a) / a


_KLEIN_DIST_0_Z = {
    jnp.float32: (1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99998),
    jnp.float64: (1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0 - 1e-6, 1.0 - 1e-9, 1.0 - 1e-11),
}
"""``√c·‖x‖`` from the origin to just inside each dtype's chart ceiling."""
_KLEIN_DIST_0_RTOL = {jnp.float32: 1e-6, jnp.float64: 1e-14}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_dist_0_matches_the_decimal_atanh_from_1e_8_to_the_ceiling(dtype, c: float):
    """``dist_0(x) = artanh(√c‖x‖)/√c`` against Decimal, rtol 1e-6 (f32) / 1e-14 (f64) where it is attainable.

    The tolerance is ``max(rtol, 4·bound(a))`` with the derived bound of :func:`_klein_dist_0_bound`:
    the fixed rtol is asserted exactly at the radii where the derivation says the chart can meet it,
    and the derived bound (not a guess) takes over beyond. At least five radii per case must be held
    to the fixed rtol, so the test cannot drift into asserting only the loose tail.
    """
    manifold = Klein(dtype=dtype)
    eps = float(np.finfo(dtype).eps)
    rtol = _KLEIN_DIST_0_RTOL[dtype]
    floor = _klein_gap_floor(c, dtype)
    rng = np.random.default_rng(17)
    n_tight = 0
    for z in _KLEIN_DIST_0_Z[dtype]:
        direction = rng.normal(size=8)
        x_D = np.asarray((z / np.sqrt(c)) * direction / np.linalg.norm(direction), dtype=dtype)
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            z_stored = _decimal_scaled_norm(x_D, c)
            expected = float(_decimal_atanh(z_stored) / decimal.Decimal(float(c)).sqrt())
            g = float(1 - z_stored * z_stored)
        if g < 2.0 * floor:
            continue
        a = float(np.sqrt(c)) * expected
        derived = 4.0 * _klein_dist_0_bound(a, eps)
        n_tight += derived <= rtol
        tol = max(rtol, derived)
        got = float(manifold.dist_0(jnp.asarray(x_D), c))
        assert abs(got - expected) <= tol * expected, f"z={z}: {got} vs {expected} (rel tol {tol:.3e})"
    assert n_tight >= 5, f"only {n_tight} radii held to rtol {rtol}"


@pytest.mark.parametrize(("dtype", "rtol"), _KLEIN_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_klein_pairwise_dist_to_the_origin_matches_dist_0_and_the_decimal_atanh(dtype, rtol: float, c: float):
    """``dist(0, y) == dist(y, 0) == dist_0(y) == artanh(√c‖y‖)/√c`` (Decimal) at every battery radius.

    The two-point code path at a zero endpoint: ``w = ±y`` and ``N = ‖y‖²`` whichever endpoint is
    the origin (``g_0 = 1``; with the origin second, ``N = g_y‖y‖² + c‖y‖⁴ = ‖y‖²``), so the pair
    form must reduce to the origin form without a special case.
    """
    manifold = Klein(dtype=dtype)
    eps = float(np.finfo(dtype).eps)
    origin = jnp.zeros(6, dtype=dtype)
    direction = np.random.default_rng(29).normal(size=6)
    for a in _KLEIN_RADII[dtype]:
        y_D = np.asarray((np.tanh(a) / np.sqrt(c)) * direction / np.linalg.norm(direction), dtype=dtype)
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            z = _decimal_scaled_norm(y_D, c)
            expected = float(_decimal_atanh(z) / decimal.Decimal(float(c)).sqrt())
            g = float(1 - z * z)
        if g < 2.0 * _klein_gap_floor(c, dtype):
            continue
        tol = rtol + _KLEIN_K * _klein_gap_rounding(g, g, eps)
        y = jnp.asarray(y_D)
        for label, got in (
            ("dist(0, y)", manifold.dist(origin, y, c)),
            ("dist(y, 0)", manifold.dist(y, origin, c)),
            ("dist_0(y)", manifold.dist_0(y, c)),
        ):
            assert abs(float(got) - expected) <= tol * expected, f"a={a} {label}: {float(got)} vs {expected}"


# ---------------------------------------------------------------------------------------------
# Klein gyro-operations and transport against longdouble oracles
#
# float64 library vs an ``np.longdouble`` (x86 80-bit, eps 1.1e-19) transcription of the literal
# closed forms, with every operand built in NumPy. The transport and exponential oracles go
# through the hyperboloid: a Klein pair ``(k, u)`` is pushed to ``(X, V)`` with
# ``X = (G/√c, G·k)``, ``V = (√c·G³(k·u), G·u + c·G³(k·u)·k)`` (the differential of the isometry,
# ``G = 1/√(1 - c‖k‖²)`` the Lorentz factor), the hyperboloid formula is applied, and the result is
# pulled back by ``k = Y_s/(√c·Y₀)``, ``u' = (V_s - √c·V₀·k)/G``. None of these share code with the library's
# chord formulas. Radii stop at 4: the float64 gap alone is worth ``eps·cosh²(4) = 1.6e-13``
# relative there (6x under the 1e-12 bound), and ``2.2e-16·cosh²(5) = 1.2e-12`` would already
# exceed it — the Klein chart's precision limit, not an oracle limit.
# ---------------------------------------------------------------------------------------------

_KLEIN_LD_RADII = ((0.3, 4.0), (4.0, 2.0), (3.0, 3.0), (1.0, 1.0))
"""``(a, b)`` scaled radii of the two operands, all ≤ 4."""


def _klein_point_np(a: float, c: float, direction_D: np.ndarray) -> np.ndarray:
    """float64 Klein point at scaled radius ``a`` along the unit ``direction_D``."""
    return (np.tanh(a) / np.sqrt(c)) * direction_D


def _ld_gamma(k_D: np.ndarray, c: float) -> np.longdouble:
    """Einstein Lorentz factor ``1/√(1 - c‖k‖²)`` in longdouble."""
    k = np.asarray(k_D, dtype=_LD)
    return _LD(1.0) / np.sqrt(_LD(1.0) - _LD(c) * np.dot(k, k))


def _ld_klein_einstein_addition(x_D: np.ndarray, y_D: np.ndarray, c: float) -> np.ndarray:
    """Literal ``x ⊕_E y = (x + y/G_x + c·G_x/(1 + G_x)·(x·y)·x)/(1 + c x·y)``, ``G_x`` the Lorentz factor, in longdouble."""
    c_ld = _LD(c)
    x, y = np.asarray(x_D, dtype=_LD), np.asarray(y_D, dtype=_LD)
    gamma_x = _ld_gamma(x, c)
    xy = np.dot(x, y)
    return (x + y / gamma_x + (c_ld * gamma_x / (_LD(1.0) + gamma_x) * xy) * x) / (_LD(1.0) + c_ld * xy)


def _ld_klein_push(k_D: np.ndarray, u_D: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """``(X, V)``: the Klein point and tangent pushed to the hyperboloid, in longdouble."""
    c_ld, sqrt_c = _LD(c), np.sqrt(_LD(c))
    k, u = np.asarray(k_D, dtype=_LD), np.asarray(u_D, dtype=_LD)
    gamma = _ld_gamma(k, c)
    ku = np.dot(k, u)
    x_A = np.concatenate([[gamma / sqrt_c], gamma * k])
    v_A = np.concatenate([[sqrt_c * gamma**3 * ku], gamma * u + (c_ld * gamma**3 * ku) * k])
    return x_A, v_A


def _ld_klein_pull_point(x_A: np.ndarray, c: float) -> np.ndarray:
    """``k = X_s/(√c·X₀)``."""
    return x_A[1:] / (np.sqrt(_LD(c)) * x_A[0])


def _ld_klein_pull_tangent(y_A: np.ndarray, v_A: np.ndarray, c: float) -> np.ndarray:
    """``u' = (V_s - √c·V₀·k_y)/G_y`` with the Lorentz factor ``G_y = √c·Y₀``."""
    sqrt_c = np.sqrt(_LD(c))
    k_y = _ld_klein_pull_point(y_A, c)
    return (v_A[1:] - sqrt_c * v_A[0] * k_y) / (sqrt_c * y_A[0])


def _ld_minkowski(u_A: np.ndarray, v_A: np.ndarray) -> np.longdouble:
    """``⟨u, v⟩_L = -u₀v₀ + ⟨u_s, v_s⟩``."""
    return -u_A[0] * v_A[0] + np.dot(u_A[1:], v_A[1:])


def _ld_klein_ptransp(v_D: np.ndarray, x_D: np.ndarray, y_D: np.ndarray, c: float) -> np.ndarray:
    """Klein transport via the hyperboloid: ``V + ⟨Y, V⟩_L/(1/c - ⟨X, Y⟩_L)·(X + Y)``, pulled back at y."""
    x_A, v_A = _ld_klein_push(x_D, v_D, c)
    y_A, _ = _ld_klein_push(y_D, np.zeros_like(np.asarray(y_D)), c)
    moved_A = v_A + (_ld_minkowski(y_A, v_A) / (_LD(1.0) / _LD(c) - _ld_minkowski(x_A, y_A))) * (x_A + y_A)
    return _ld_klein_pull_tangent(y_A, moved_A, c)


def _ld_klein_expmap(v_D: np.ndarray, x_D: np.ndarray, c: float) -> np.ndarray:
    """Klein exponential via the hyperboloid: ``cosh(θ)X + sinh(θ)/θ·V``, ``θ = √c‖V‖_L``, pulled back."""
    x_A, v_A = _ld_klein_push(x_D, v_D, c)
    theta = np.sqrt(_LD(c)) * np.sqrt(_ld_minkowski(v_A, v_A))
    y_A = np.cosh(theta) * x_A + (np.sinh(theta) / theta) * v_A
    return _ld_klein_pull_point(y_A, c)


def _rel_max_err(got, expected_ld: np.ndarray) -> float:
    """``max|got - expected|/max|expected|`` evaluated in longdouble."""
    got_ld = np.asarray(got, dtype=_LD)
    return float(np.max(np.abs(got_ld - expected_ld)) / np.max(np.abs(expected_ld)))


@pytest.mark.parametrize("kind", _BOOST_DIRECTION_KINDS)
@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
def test_klein_addition_matches_the_longdouble_einstein_formula(c: float, kind: str):
    """``x ⊕_E y`` vs the literal Einstein formula in longdouble, float64, radii ≤ 4.

    The comparison scale is the ball radius ``1/√c`` floored by the result's own max-norm: for the
    anti-parallel equal-radius pair ``x ⊕ (-x) = 0`` exactly (the library forms ``s = x + y = 0``;
    the literal cancels to ~1e-17), so a result-relative scale would divide by zero.
    """
    manifold = Klein(dtype=F64)
    n_checked = 0
    for dim in _BOOST_DIMS:
        d1_D, d2_D = _boost_direction_pair(kind, dim)
        for a, b in _KLEIN_LD_RADII:
            x_D, y_D = _klein_point_np(a, c, d1_D), _klein_point_np(b, c, d2_D)
            expected_D = _ld_klein_einstein_addition(x_D, y_D, c)
            got_D = np.asarray(manifold.addition(jnp.asarray(x_D), jnp.asarray(y_D), c), dtype=_LD)
            scale = max(float(np.max(np.abs(expected_D))), 1.0 / np.sqrt(c))
            err = float(np.max(np.abs(got_D - expected_D))) / scale
            assert err <= 1e-12, f"c={c} {kind} dim={dim} a={a} b={b}: {err:.3e}"
            n_checked += 1
    assert n_checked == len(_BOOST_DIMS) * len(_KLEIN_LD_RADII)


@pytest.mark.parametrize("kind", _BOOST_DIRECTION_KINDS)
@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
def test_klein_gyro_difference_matches_the_longdouble_einstein_formula(c: float, kind: str):
    """``(⊖x) ⊕_E y`` vs the literal Einstein formula at ``(-x, y)`` in longdouble, relative to the result.

    Here the scale IS the result: ``gyro_difference`` exists to give two close points a small,
    accurate difference, so a ball-radius scale would hide exactly the cancellation it avoids.
    Its norm is ``tanh(√c·d)/√c``, bounded below by the pair's distance, so the scale never
    vanishes on this grid (the parallel equal-radius pair has ``y = x`` and is handled below).
    """
    manifold = Klein(dtype=F64)
    for dim in _BOOST_DIMS:
        d1_D, d2_D = _boost_direction_pair(kind, dim)
        for a, b in _KLEIN_LD_RADII:
            x_D, y_D = _klein_point_np(a, c, d1_D), _klein_point_np(b, c, d2_D)
            if np.array_equal(x_D, y_D):
                continue
            expected_D = _ld_klein_einstein_addition(-x_D, y_D, c)
            got = manifold.gyro_difference(jnp.asarray(x_D), jnp.asarray(y_D), c)
            err = _rel_max_err(got, expected_D)
            assert err <= 1e-12, f"c={c} {kind} dim={dim} a={a} b={b}: {err:.3e}"

    # Degenerate cases against their closed forms: y = x -> 0, x = 0 -> y, y = 0 -> -x.
    x_D = jnp.asarray(_klein_point_np(3.0, c, _boost_direction_pair("random", 5)[0]))
    zero_D = jnp.zeros(5, dtype=F64)
    assert float(jnp.max(jnp.abs(manifold.gyro_difference(x_D, x_D, c)))) == 0.0
    np.testing.assert_allclose(np.asarray(manifold.gyro_difference(zero_D, x_D, c)), np.asarray(x_D), rtol=1e-15)
    np.testing.assert_allclose(np.asarray(manifold.gyro_difference(x_D, zero_D, c)), -np.asarray(x_D), rtol=1e-12)


@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
@pytest.mark.parametrize("dim", _BOOST_DIMS)
def test_klein_ptransp_0_matches_the_longdouble_hyperboloid_transport(c: float, dim: int):
    """``PT_{0→y}`` vs the hyperboloid transport from the origin, pulled back, relative to the result."""
    manifold = Klein(dtype=F64)
    rng = np.random.default_rng([41, dim, round(1000 * c)])
    for a in (0.3, 2.0, 4.0):
        d_D = rng.normal(size=dim)
        y_D = _klein_point_np(a, c, d_D / np.linalg.norm(d_D))
        v_D = rng.normal(size=dim)
        expected_D = _ld_klein_ptransp(v_D, np.zeros(dim), y_D, c)
        got = manifold.ptransp_0(jnp.asarray(v_D), jnp.asarray(y_D), c)
        err = _rel_max_err(got, expected_D)
        assert err <= 1e-12, f"c={c} dim={dim} a={a}: {err:.3e}"


@pytest.mark.parametrize("kind", _BOOST_DIRECTION_KINDS)
@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
def test_klein_ptransp_matches_the_longdouble_hyperboloid_transport(c: float, kind: str):
    """``PT_{x→y}`` vs the pushed / transported / pulled-back hyperboloid formula, relative to the result."""
    manifold = Klein(dtype=F64)
    for dim in _BOOST_DIMS:
        d1_D, d2_D = _boost_direction_pair(kind, dim)
        v_D = np.random.default_rng([43, dim]).normal(size=dim)
        for a, b in _KLEIN_LD_RADII:
            x_D, y_D = _klein_point_np(a, c, d1_D), _klein_point_np(b, c, d2_D)
            expected_D = _ld_klein_ptransp(v_D, x_D, y_D, c)
            got = manifold.ptransp(jnp.asarray(v_D), jnp.asarray(x_D), jnp.asarray(y_D), c)
            err = _rel_max_err(got, expected_D)
            assert err <= 1e-12, f"c={c} {kind} dim={dim} a={a} b={b}: {err:.3e}"


_KLEIN_EXPMAP_STEPS = ((0.3, 1e-3), (0.3, 0.5), (0.3, 3.0), (2.0, 1.0), (3.0, 1e-3), (3.0, 0.1), (3.0, 1.0))
"""``(a, τ)``: base scaled radius and scaled Riemannian step ``τ = √c·‖v‖_x``. ``τ = 1e-3`` sits on
the float64 series branch of ``_xcothx_minus_x`` (threshold 6.9e-3); every target stays at scaled radius ≤ 4."""


@pytest.mark.parametrize("c", [0.1, 1.0, 3.0])
@pytest.mark.parametrize("dim", _BOOST_DIMS)
def test_klein_expmap_matches_the_longdouble_hyperboloid_exponential(c: float, dim: int):
    """``exp_x(v)`` vs the hyperboloid exponential of the pushed vector, mapped back, relative to the result."""
    manifold = Klein(dtype=F64)
    rng = np.random.default_rng([47, dim, round(1000 * c)])
    for a, tau in _KLEIN_EXPMAP_STEPS:
        d_D = rng.normal(size=dim)
        x_D = _klein_point_np(a, c, d_D / np.linalg.norm(d_D))
        v_D = rng.normal(size=dim)
        g_x = 1.0 - c * float(np.dot(x_D, x_D))
        norm_x = np.sqrt(g_x * float(np.dot(v_D, v_D)) + c * float(np.dot(x_D, v_D)) ** 2) / g_x
        v_D = v_D * (tau / (np.sqrt(c) * norm_x))
        expected_D = _ld_klein_expmap(v_D, x_D, c)
        got = manifold.expmap(jnp.asarray(v_D), jnp.asarray(x_D), c)
        err = _rel_max_err(got, expected_D)
        assert err <= 1e-12, f"c={c} dim={dim} a={a} tau={tau}: {err:.3e}"


# =============================================================================================
# M1-17 — Poincaré half-space: Decimal oracle battery for dist / logmap / expmap / ptransp
#
# Points ``x = (x_s, x_n)``, ``x_n > 0``, metric ``‖dx‖²/(c·x_n²)``, origin ``o = e_n/√c``. The library
# builds every two-point quantity from ``w = y - x`` (exact by Sterbenz for close points) and the
# scaled chord ``r = (w/√x_n)/√y_n``, so ``dist``/``logmap``/``ptransp`` are cancellation-free: a few
# ulp relative to the exact value AT THE STORED INPUTS, at any radius and separation. What a stored
# point cannot escape is its own rounding, ``≈ 0.4·(eps/2)·cosh(√c·δ)`` scaled distance with
# ``cosh(√c·δ) = ‖x‖/x_n`` (``δ`` the distance to the vertical geodesic through ``o``) — the oracle
# reads the stored coordinates, so that floor is never charged to the library except where an op's
# own OUTPUT is a point (``expmap``, measured in units of the output's floor).
#
# The oracle is independent of the library's algebra: it lifts the stored points to the
# hyperboloid in 100-digit Decimal, ``X = ((‖x‖² + 1/c)/(2x_n), x_s/(√c·x_n), (‖x‖² - 1/c)/(2x_n))``,
# evaluates the Minkowski-space ``acosh``/``exp``/``log``/transport there, and pulls tangents back
# with the chart's differential. The lift cancels ~26 digits at scaled radius 30 and the Minkowski
# inner product of a 1e-9 pair another ~18, which 100 digits absorbs with > 50 to spare.
# =============================================================================================

_HS_PREC = 100

_HS_RADII = {
    jnp.float32: (0.5, 2.0, 6.0, 12.0),
    jnp.float64: (0.5, 2.0, 6.0, 12.0, 20.0, 30.0),
}
"""Scaled distance ``a = √c·d(o, x)`` of the base point, per dtype."""

_HS_PLACEMENTS = ("axis-up", "axis-down", "generic")
"""Where the base point sits at scaled radius ``a``: on the vertical axis through ``o`` above it
(``x_n = e^a/√c``, ``x_s = 0``) or below it (``e^{-a}/√c``), both at the storage floor's minimum, or
along a fixed generic direction from ``o`` (off the axis, ``cosh(√c·δ)`` up to ``~e^a``)."""

_HS_DIRECTIONS = ("vertical", "horizontal", "generic", "near-vertical")
"""Euclidean unit direction of the step from ``x``: ``+e_n`` (along the vertical geodesic), ``e_1``
(along the horosphere ``x_n = const``), a fixed random unit vector, and ``+e_n`` tilted by
``_HS_NEAR_VERTICAL_ANGLE`` towards ``e_1`` (the direction the literal ``expmap`` cancels in)."""

_HS_NEAR_VERTICAL_ANGLE = 1e-3

_HS_SEPARATIONS = {
    jnp.float32: (1e-1, 1e-3, 1e-5),
    jnp.float64: (1e-1, 1e-3, 1e-5, 1e-9),
}
"""Scaled length ``t = √c·d(x, y)`` of the step from ``x`` to the second point."""

_HS_LONG_STEPS = {
    jnp.float32: (1.0, 10.0),
    jnp.float64: (1.0, 10.0, 30.0),
}
"""Extra ``expmap``-only step lengths ``θ``: the literal form's denominator cancels only for long
near-vertical upward steps, so the pair separations above alone would not exercise it."""

_HS_DTYPES = [jnp.float32, jnp.float64]


def _hs_dvec(a) -> list[decimal.Decimal]:
    """Exact Decimal copy of a stored float vector."""
    return [decimal.Decimal(float(v)) for v in np.asarray(a).ravel()]


def _hs_ddot(a, b) -> decimal.Decimal:
    return sum((p * q for p, q in zip(a, b, strict=True)), decimal.Decimal(0))


def _hs_mink(a, b) -> decimal.Decimal:
    """Minkowski inner product, time coordinate first."""
    return -a[0] * b[0] + _hs_ddot(a[1:], b[1:])


def _hs_dasinh(z: decimal.Decimal) -> decimal.Decimal:
    return (z + (z * z + 1).sqrt()).ln()


def _hs_dcosh_sinhc(theta: decimal.Decimal) -> tuple[decimal.Decimal, decimal.Decimal]:
    """``(cosh θ, sinh θ/θ)``; ``θ`` is never below 1e-9 here, where 100 digits keep ``sinh`` exact."""
    e, inv = theta.exp(), (-theta).exp()
    return (e + inv) / 2, (e - inv) / (2 * theta)


def _hs_lift(x, c: decimal.Decimal) -> list[decimal.Decimal]:
    """Half-space point -> hyperboloid point (time first), in the ambient Decimal context."""
    n2, sqrt_c, x_n = _hs_ddot(x, x), c.sqrt(), x[-1]
    return [(n2 + 1 / c) / (2 * x_n)] + [v / (sqrt_c * x_n) for v in x[:-1]] + [(n2 - 1 / c) / (2 * x_n)]


def _hs_unlift(X, c: decimal.Decimal) -> list[decimal.Decimal]:
    x_n = 1 / (c * (X[0] - X[-1]))
    return [c.sqrt() * x_n * v for v in X[1:-1]] + [x_n]


def _hs_push(x, v, c: decimal.Decimal) -> list[decimal.Decimal]:
    """Differential of the lift at ``x`` applied to ``v`` (term-by-term derivative of ``_hs_lift``)."""
    X, xv, x_n, v_n, sqrt_c = _hs_lift(x, c), _hs_ddot(x, v), x[-1], v[-1], c.sqrt()
    spatial = [vi / (sqrt_c * x_n) - xi * v_n / (sqrt_c * x_n * x_n) for xi, vi in zip(x[:-1], v[:-1], strict=True)]
    return [xv / x_n - X[0] * v_n / x_n, *spatial, xv / x_n - X[-1] * v_n / x_n]


def _hs_pull(X, V, c: decimal.Decimal) -> list[decimal.Decimal]:
    """Inverse differential: hyperboloid tangent ``V`` at ``X`` -> half-space tangent."""
    x_n = 1 / (c * (X[0] - X[-1]))
    dx_n = -c * x_n * x_n * (V[0] - V[-1])
    return [c.sqrt() * (dx_n * Xi + x_n * Vi) for Xi, Vi in zip(X[1:-1], V[1:-1], strict=True)] + [dx_n]


def _hs_oracle_pair(x_D, y_D, w_D, c: float):
    """``(d(x, y), log_x(y), PT_{x→y}(w))`` on the hyperboloid, from the stored coordinates."""
    with decimal.localcontext() as ctx:
        ctx.prec = _HS_PREC
        c_d = decimal.Decimal(float(c))
        x, y, w = _hs_dvec(x_D), _hs_dvec(y_D), _hs_dvec(w_D)
        X, Y = _hs_lift(x, c_d), _hs_lift(y, c_d)
        xy = _hs_mink(X, Y)
        z = -c_d * xy
        d = (z + (z * z - 1).sqrt()).ln() / c_d.sqrt()
        U = [b + c_d * xy * a for a, b in zip(X, Y, strict=True)]
        U_norm = _hs_mink(U, U).sqrt()
        log = _hs_pull(X, [d * u / U_norm for u in U], c_d)
        W = _hs_push(x, w, c_d)
        coef = _hs_mink(Y, W) / (1 / c_d - xy)
        pt = _hs_pull(Y, [a + coef * (p + q) for a, p, q in zip(W, X, Y, strict=True)], c_d)
        return float(d), np.array([float(v) for v in log]), np.array([float(v) for v in pt])


def _hs_oracle_expmap(x_D, v_D, c: float) -> tuple[decimal.Decimal, ...]:
    """``exp_x(v)`` on the hyperboloid from the stored coordinates, as a Decimal half-space point."""
    with decimal.localcontext() as ctx:
        ctx.prec = _HS_PREC
        c_d = decimal.Decimal(float(c))
        x, v = _hs_dvec(x_D), _hs_dvec(v_D)
        X, V = _hs_lift(x, c_d), _hs_push(x, v, c_d)
        theta = c_d.sqrt() * _hs_mink(V, V).sqrt()
        cosh_t, sinhc_t = _hs_dcosh_sinhc(theta)
        return tuple(_hs_unlift([cosh_t * a + sinhc_t * b for a, b in zip(X, V, strict=True)], c_d))


def _hs_scaled_gap(got_D, ref) -> float:
    """Scaled geodesic distance ``2·asinh(‖got - ref‖/(2√(got_n·ref_n)))`` between a float and a Decimal point."""
    got = np.asarray(got_D, dtype=np.float64)
    if not np.all(np.isfinite(got)) or got[-1] <= 0.0:
        return float("inf")
    with decimal.localcontext() as ctx:
        ctx.prec = _HS_PREC
        g = _hs_dvec(got)
        diff = [a - b for a, b in zip(g, ref, strict=True)]
        return float(2 * _hs_dasinh(_hs_ddot(diff, diff).sqrt() / (2 * (g[-1] * ref[-1]).sqrt())))


def _hs_unit(dim: int, seed: int) -> np.ndarray:
    v = np.random.default_rng([seed, dim]).normal(size=dim)
    return v / np.linalg.norm(v)


def _hs_base_point(a: float, placement: str, c: float, dim: int) -> np.ndarray:
    """Float64 point at scaled radius ``a`` from ``o``, built in closed form (no library call)."""
    sqrt_c = np.sqrt(c)
    if placement == "axis-up":
        return np.concatenate([np.zeros(dim - 1), [np.exp(a) / sqrt_c]])
    if placement == "axis-down":
        return np.concatenate([np.zeros(dim - 1), [np.exp(-a) / sqrt_c]])
    # Cayley image of the ball point √c·b = tanh(a/2)·u: with t = √c·b + e_n, x = (2t/‖t‖² - e_n)/√c,
    # and x_n = sech²(a/2)/(‖t‖²√c) written without the 1 - ‖√c·b‖² cancellation.
    u = _hs_unit(dim, 41)
    t = np.tanh(a / 2.0) * u
    t[-1] += 1.0
    t2 = float(np.dot(t, t))
    return np.concatenate([2.0 * t[:-1] / (t2 * sqrt_c), [1.0 / (np.cosh(a / 2.0) ** 2 * t2 * sqrt_c)]])


def _hs_direction(kind: str, dim: int) -> np.ndarray:
    e_1, e_n = np.eye(dim)[0], np.eye(dim)[-1]
    if kind == "vertical":
        return e_n
    if kind == "horizontal":
        return e_1
    if kind == "near-vertical":
        return np.cos(_HS_NEAR_VERTICAL_ANGLE) * e_n + np.sin(_HS_NEAR_VERTICAL_ANGLE) * e_1
    return _hs_unit(dim, 43)


def _hs_float64_expmap(v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Direct-form float64 exponential map, only to BUILD second points from steps ``θ ≤ 0.1``."""
    p = v / x[-1]
    theta = np.linalg.norm(p)
    sinhc = np.sinh(theta) / theta
    e = np.cosh(theta) - sinhc * p[-1]
    return np.concatenate([x[:-1] + x[-1] * sinhc * p[:-1] / e, [x[-1] / e]])


class _HalfSpacePairCase(NamedTuple):
    """One stored (x, y) pair, a stored tangent ``w`` at x, and the Decimal-oracle truths."""

    x_D: jnp.ndarray
    y_D: jnp.ndarray
    w_D: jnp.ndarray  # transported by ptransp
    d_ref: float
    log_ref_D: np.ndarray
    pt_ref_D: np.ndarray
    t: float  # nominal scaled separation (the stored pair's actual one is d_ref)
    label: str


class _HalfSpaceStepCase(NamedTuple):
    """One stored (x, v) and the Decimal ``exp_x(v)``, with the output's rounding floor."""

    x_D: jnp.ndarray
    v_D: jnp.ndarray
    theta: float  # nominal scaled step length √c·‖v‖_x
    direction: str
    y_ref: tuple[decimal.Decimal, ...]
    floor: float  # (eps/2)·max(0.4·‖y‖/y_n, θ), scaled distance — see _hs_step_floor
    label: str


def _hs_step_floor(y_ref, theta: float, eps: float) -> float:
    """Rounding floor of an ``expmap`` output, as a scaled distance: ``(eps/2)·max(0.4·‖y‖/y_n, θ)``.

    The first term is the output's own storage floor (a float point is known to ``≈ 0.4·(eps/2)·
    cosh(√c·δ)``, ``cosh(√c·δ) = ‖y‖/y_n``). The second is the step length's: ``θ = ‖v/x_n‖`` is
    formed in the dtype, and a relative ``eps/2`` in ``θ`` moves the endpoint by ``θ·eps/2`` along the
    geodesic — the same term the hyperboloid's ``expmap`` carries. Worked number, float32 at
    ``θ = 10`` from an axis point: ``max(0.4, 10)·6e-8 = 6.0e-7``.
    """
    with decimal.localcontext() as ctx:
        ctx.prec = _HS_PREC
        storage = float(0.4 * float(_hs_ddot(y_ref, y_ref).sqrt() / y_ref[-1]))
    return 0.5 * eps * max(storage, theta)


@functools.cache
def _halfspace_pair_cases(c: float, dtype) -> tuple[_HalfSpacePairCase, ...]:
    """Every (dim x radius x placement x direction x separation) pair the stored inputs can resolve."""
    cases = []
    for dim in (2, 10):
        for a in _HS_RADII[dtype]:
            for placement in _HS_PLACEMENTS:
                x_D = np.asarray(_hs_base_point(a, placement, c, dim), dtype=dtype)
                x64 = x_D.astype(np.float64)
                w_D = np.asarray(x64[-1] * _hs_unit(dim, 47), dtype=dtype)
                for kind in _HS_DIRECTIONS:
                    for t in _HS_SEPARATIONS[dtype]:
                        # Built in float64 from the STORED x, then rounded: the oracle reads the rounded y.
                        y_D = np.asarray(_hs_float64_expmap(t * x64[-1] * _hs_direction(kind, dim), x64), dtype=dtype)
                        if np.array_equal(x_D, y_D):
                            continue
                        d_ref, log_ref_D, pt_ref_D = _hs_oracle_pair(x_D, y_D, w_D, c)
                        label = f"c={c} dim={dim} a={a} {placement} {kind} t={t:g} d={d_ref:.6g}"
                        cases.append(
                            _HalfSpacePairCase(
                                jnp.asarray(x_D), jnp.asarray(y_D), jnp.asarray(w_D), d_ref, log_ref_D, pt_ref_D, t, label
                            )
                        )
    return tuple(cases)


@functools.cache
def _halfspace_step_cases(c: float, dtype) -> tuple[_HalfSpaceStepCase, ...]:
    """``expmap`` inputs: the pair battery's steps plus the long steps of ``_HS_LONG_STEPS``."""
    eps = float(np.finfo(dtype).eps)
    cases = []
    for dim in (2, 10):
        for a in _HS_RADII[dtype]:
            for placement in _HS_PLACEMENTS:
                x_D = np.asarray(_hs_base_point(a, placement, c, dim), dtype=dtype)
                x_n = float(x_D[-1])
                for kind in _HS_DIRECTIONS:
                    for theta in (*_HS_SEPARATIONS[dtype], *_HS_LONG_STEPS[dtype]):
                        v_D = np.asarray(theta * x_n * _hs_direction(kind, dim), dtype=dtype)
                        y_ref = _hs_oracle_expmap(x_D, v_D, c)
                        label = f"c={c} dim={dim} a={a} {placement} {kind} θ={theta:g}"
                        floor = _hs_step_floor(y_ref, theta, eps)
                        cases.append(_HalfSpaceStepCase(jnp.asarray(x_D), jnp.asarray(v_D), theta, kind, y_ref, floor, label))
    return tuple(cases)


def _hs_rel_vec_err(got_D, ref_D: np.ndarray) -> float:
    """``‖got - ref‖/‖ref‖`` (the metric is conformal, so this is also the Riemannian relative error)."""
    got = np.asarray(got_D, dtype=np.float64)
    return float(np.linalg.norm(got - ref_D) / np.linalg.norm(ref_D))


_HS_K_DIST = 6.0
"""``dist`` bound in eps (relative). Worst measured over the battery, jitted on CPU: 1.85 eps
(float32, ``c = 2.5``) and 2.67 eps (float64, ``c = 0.3``); medians 0.0-0.6 eps
(``logs/2026-09-28_halfspace-manifold/oracle_battery_bounds.out``). ``K = 6`` leaves 2.2x margin."""

_HS_K_LOG = 4.0
"""``logmap`` bound in eps (relative vector error). Worst measured: 1.54 eps (float32), 1.87 eps
(float64); medians 0.02-0.32 eps; 2.1x margin."""

_HS_K_PT = 3.0
"""``ptransp`` bound in eps (relative vector error). Worst measured: 0.88 eps (float32), 1.00 eps
(float64); 3x margin."""

_HS_K_EXP = 24.0
"""``expmap`` bound in output rounding floors (:func:`_hs_step_floor`). Worst measured: 3.67 floors
(float32) and 10.4 floors (float64, a ``θ = 10`` horizontal step to ``‖y‖/y_n ≈ 4000``, where the
output's ``y_s`` is 1.9 ulp off — ``0.4·(eps/2)`` is the MEDIAN rounding of a stored point, so one
ulp of the largest coordinate is already 5 floors); medians 0.7-1.1. 2.3x margin
(``logs/2026-09-28_halfspace-manifold/oracle_expmap_f64_worst.out``)."""


def _hs_jit(fn):
    """Jitted library call, as a user runs it (the literal controls below run in eager NumPy instead)."""
    return jax.jit(fn)


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_dist_matches_the_decimal_oracle(dtype, c: float):
    """``dist`` vs the 100-digit hyperboloid ``acosh`` at the stored points: relative error ``≤ K·eps``."""
    manifold = HalfSpace(dtype=dtype)
    dist = _hs_jit(lambda x, y: manifold.dist(x, y, c))
    eps = float(np.finfo(dtype).eps)
    cases = _halfspace_pair_cases(c, dtype)
    assert len(cases) >= 40, f"grid collapsed to {len(cases)} cases"
    for case in cases:
        d = float(dist(case.x_D, case.y_D))
        err = abs(d - case.d_ref) / case.d_ref
        assert err <= _HS_K_DIST * eps, f"{case.label}: {d} vs {case.d_ref} ({err / eps:.2f} eps)"


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_logmap_matches_the_decimal_oracle(dtype, c: float):
    """``logmap`` vs the hyperboloid log pulled back through the chart: relative vector error ``≤ K·eps``."""
    manifold = HalfSpace(dtype=dtype)
    logmap = _hs_jit(lambda y, x: manifold.logmap(y, x, c))
    eps = float(np.finfo(dtype).eps)
    cases = _halfspace_pair_cases(c, dtype)
    assert len(cases) >= 40, f"grid collapsed to {len(cases)} cases"
    for case in cases:
        err = _hs_rel_vec_err(logmap(case.y_D, case.x_D), case.log_ref_D)
        assert err <= _HS_K_LOG * eps, f"{case.label}: relative logmap error {err / eps:.2f} eps"


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_ptransp_matches_the_decimal_oracle(dtype, c: float):
    """``ptransp`` vs the hyperboloid transport pulled back through the chart: relative error ``≤ K·eps``."""
    manifold = HalfSpace(dtype=dtype)
    ptransp = _hs_jit(lambda w, x, y: manifold.ptransp(w, x, y, c))
    eps = float(np.finfo(dtype).eps)
    cases = _halfspace_pair_cases(c, dtype)
    assert len(cases) >= 40, f"grid collapsed to {len(cases)} cases"
    for case in cases:
        err = _hs_rel_vec_err(ptransp(case.w_D, case.x_D, case.y_D), case.pt_ref_D)
        assert err <= _HS_K_PT * eps, f"{case.label}: relative ptransp error {err / eps:.2f} eps"


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_expmap_matches_the_decimal_oracle(dtype, c: float):
    """``expmap`` vs the hyperboloid exponential: geodesic error ``≤ K`` output rounding floors."""
    manifold = HalfSpace(dtype=dtype)
    expmap = _hs_jit(lambda v, x: manifold.expmap(v, x, c))
    cases = _halfspace_step_cases(c, dtype)
    assert len(cases) >= 40, f"grid collapsed to {len(cases)} cases"
    for case in cases:
        gap = _hs_scaled_gap(expmap(case.v_D, case.x_D), case.y_ref)
        assert gap <= _HS_K_EXP * case.floor, f"{case.label}: {gap:.3e} = {gap / case.floor:.2f} floors"


def _hs_literal_dist(x_D, y_D, c: float) -> float:
    """HTorch's ``arcosh(1 + ‖x - y‖²/(2x_n·y_n))/√c``, eager NumPy in the stored dtype.

    NumPy rather than ``jax.jit``: XLA:CPU's ``jit`` rewrites ``arccosh(1 + a)`` into an accurate form
    (XLA:GPU's does not), so the jitted literal would measure the compiler, not the formula.
    """
    x, y = np.asarray(x_D), np.asarray(y_D)
    one = x.dtype.type(1.0)
    with np.errstate(all="ignore"):
        arg = one + np.sum((x - y) ** 2) / (x.dtype.type(2.0) * x[-1] * y[-1])
        return float(np.arccosh(arg) / np.sqrt(x.dtype.type(c)))


def _hs_literal_expmap(v_D, x_D) -> np.ndarray:
    """HTorch's ``y_s = x_s + x_n·p_s/(θ·coth θ - p_n)``, ``y_n = x_n/(cosh θ - (sinh θ/θ)·p_n)``, eager NumPy."""
    x, v = np.asarray(x_D), np.asarray(v_D)
    with np.errstate(all="ignore"):
        p = v / x[-1]
        theta = np.sqrt(np.sum(p * p))
        y_s = x[:-1] + x[-1] * p[:-1] / (theta / np.tanh(theta) - p[-1])
        y_n = x[-1] / (np.cosh(theta) - (np.sinh(theta) / theta) * p[-1])
    return np.concatenate([y_s, [y_n]])


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_literal_acosh_dist_violates_the_battery_bound(dtype, c: float):
    """Negative control: the literal ``arcosh`` distance fails the ``dist`` bound on every close pair.

    For ``t ≤ 1e-3`` the argument is ``1 + O(t²)``, and the rounding of ``1 + tiny`` hands ``arcosh``
    an argument known only to ``eps``, i.e. a distance known only to ``√eps``. Measured on the same
    stored cases: at least 1.15e4 eps (float64) / 3.2e4 eps (float32) on every ``t ≤ 1e-3`` pair,
    median 4.3e5-1.9e8 eps (``oracle_battery_bounds.out``), against the library's ≤ 2.7 eps.
    """
    eps = float(np.finfo(dtype).eps)
    close = [case for case in _halfspace_pair_cases(c, dtype) if case.t <= 1e-3]
    assert len(close) >= 40, f"only {len(close)} close pairs"
    ratios = []
    for case in close:
        err = abs(_hs_literal_dist(case.x_D, case.y_D, c) - case.d_ref) / case.d_ref
        ratios.append(err / (_HS_K_DIST * eps) if np.isfinite(err) else np.inf)
    assert min(ratios) > 1.0, f"literal passes the bound on a close pair ({min(ratios):.2f}x)"
    assert float(np.median(ratios)) >= 1e3, f"literal median is only {np.median(ratios):.1f}x the bound"


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_literal_expmap_violates_the_battery_bound(dtype, c: float):
    """Negative control: the literal ``expmap`` fails the bound on long (near-)vertical upward steps.

    Its height denominator ``cosh θ - sinh θ·cos φ`` is ``e^{-θ} + sinh θ·(1 - cos φ)``, formed by
    subtracting two numbers of size ``e^θ/2``, so at ``θ = 10`` float32 keeps no digit of it (NaN or
    a negative height) and float64 keeps ~8. Measured on the ``θ ≥ 10`` vertical and near-vertical
    cases: float32 violates the bound on every case (least 5.6e4 floors, half of them NaN); float64
    on 94-96 % of them (median 4.2e6 floors), with a few cases where the difference happens to round
    exactly (least 0.02 floors) — so float64 asserts the median and the violated fraction.
    """
    cases = [
        case
        for case in _halfspace_step_cases(c, dtype)
        if case.theta >= 10.0 and case.direction in ("vertical", "near-vertical")
    ]
    assert len(cases) >= 24, f"only {len(cases)} long near-vertical steps"
    ratios = np.array([_hs_scaled_gap(_hs_literal_expmap(case.v_D, case.x_D), case.y_ref) / case.floor for case in cases])
    violated = ratios > _HS_K_EXP
    assert float(np.median(ratios)) >= 1e3, f"literal median is only {np.median(ratios):.1f} floors"
    if dtype is jnp.float32:
        assert bool(np.all(violated)), f"literal float32 passes on {int(np.sum(~violated))} cases"
    else:
        assert float(np.mean(violated)) >= 0.75, f"literal float64 violates only {np.mean(violated):.0%} of cases"

    # The same cases, library expmap: all inside the bound (the battery test covers them too).
    manifold = HalfSpace(dtype=dtype)
    expmap = _hs_jit(lambda v, x: manifold.expmap(v, x, c))
    worst = max(_hs_scaled_gap(expmap(case.v_D, case.x_D), case.y_ref) / case.floor for case in cases)
    assert worst <= _HS_K_EXP, f"library expmap {worst:.2f} floors on the literal's failure cases"


# ---------------------------------------------------------------------------------------------
# Half-space configurations with an analytic answer
# ---------------------------------------------------------------------------------------------

_HS_HEIGHT_EXPONENTS = {jnp.float32: range(-30, 31, 5), jnp.float64: range(-300, 301, 50)}
"""``log10`` of the base height on the vertical line; ``x_n·y_n`` leaves float32's range from ``|·| ≈ 19``."""

_HS_HEIGHT_RATIOS = (1.001, 0.5, 1e3, 1e-3)


def _hs_check_vertical_line(dtype, c: float, heights: list[tuple[float, float]]) -> None:
    """Assert ``dist == |ln(y_n/x_n)|/√c`` (Decimal, stored heights) for every pair, both orders, two ``x_s``."""
    manifold = HalfSpace(dtype=dtype)
    dist = _hs_jit(lambda x, y: manifold.dist(x, y, c))
    eps = float(np.finfo(dtype).eps)
    for x_s in (np.zeros(2), np.array([0.37, -1.2])):
        for h_x, h_y in heights:
            x_D = np.asarray(np.append(x_s, h_x), dtype=dtype)
            y_D = np.asarray(np.append(x_s, h_y), dtype=dtype)
            with decimal.localcontext() as ctx:
                ctx.prec = 60
                ratio = decimal.Decimal(float(y_D[-1])) / decimal.Decimal(float(x_D[-1]))
                want = float(abs(ratio.ln()) / decimal.Decimal(float(c)).sqrt())
            for a_D, b_D in ((x_D, y_D), (y_D, x_D)):
                got = float(dist(jnp.asarray(a_D), jnp.asarray(b_D)))
                assert abs(got - want) <= _HS_K_DIST * eps * want, f"dist({a_D}, {b_D}) = {got} vs {want}"


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_dist_on_a_shared_vertical_line_is_the_log_height_ratio(dtype, c: float):
    """Same ``x_s``: ``d = |ln(y_n/x_n)|/√c``, for heights across the dtype's range.

    A vertical line is a geodesic and the metric on it is ``dx_n/(√c·x_n)``, so the distance is the
    log height ratio. ``x_s`` is shared bit-for-bit (``w_s = 0`` exactly), at 0 and at a generic
    value. Base heights run from 1e-30 to 1e30 (float32) and 1e-300 to 1e300 (float64), paired at
    ratios ``1.001`` to ``1e±3``, in both orders; this pins the sequential division
    ``(w/√x_n)/√y_n``: a spelling that forms ``x_n·y_n`` (or ``x_n·(y_n - x_n)``) overflows or flushes
    to zero for ``|log10 x_n| ≳ 19`` in float32. The expected value is Decimal ``ln`` of the stored
    heights, the bound the battery's. Pairs on either side of the pairwise ceiling are the next two tests.
    """
    heights = [(10.0**e, 10.0**e * k) for e in _HS_HEIGHT_EXPONENTS[dtype] for k in _HS_HEIGHT_RATIOS]
    _hs_check_vertical_line(dtype, c, heights)


_HS_CEILING_PAIRS = {
    "inside": {jnp.float32: (1e-19, 1e19), jnp.float64: (1e-152, 1e152)},
    "past": {jnp.float32: (1e-30, 1e30), jnp.float64: (1e-160, 1e160)},
}
"""Axis heights on either side of the pairwise ceiling ``‖r‖ = √(max float)``, i.e. ``√c·d = ln(max float)``:
88.723 (float32) / 709.783 (float64), measured in
``logs/2026-09-28_halfspace-manifold/timing_pass/ceiling_check.out``. The chord ``r = ((y - x)/√x_n)/√y_n``
does not depend on ``c``, so neither does the ceiling in ``√c·d``. Inside: ``√c·d = ln(1e38) = 87.50`` /
``ln(1e304) = 699.99``. Past: ``ln(1e60) = 138.2`` / ``ln(1e320) = 736.8``."""


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_dist_just_inside_the_pairwise_ceiling_is_the_log_height_ratio(dtype, c: float):
    """The vertical-line identity at ``√c·d = 87.50`` (float32) / ``699.99`` (float64), both argument orders.

    Axis heights ``1e∓19`` / ``1e∓152``, 1.2 / 9.8 nats of scaled distance below the ceiling where the
    plain sum of squares ``‖r‖²`` overflows: the chord is formed without overflow right up to it, and
    ``dist`` keeps the battery's ``K·eps`` relative bound there (measured 0.3-0.7 eps in float32).
    """
    lo, hi = _HS_CEILING_PAIRS["inside"][dtype]
    _hs_check_vertical_line(dtype, c, [(lo, hi)])


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_pairwise_ops_past_the_ceiling_are_loud(dtype, c: float):
    """Past the ceiling ``dist`` is ``inf`` and ``logmap`` non-finite, in both orders — never a finite value.

    Axis heights ``1e∓30`` (float32, ``√c·d = 138.2``) / ``1e∓160`` (float64, ``736.8``). The true
    distance is representable, but ``‖r‖²`` is a plain sum of squares (the timing pass's spelling) and
    overflows; what this pins is that the overflow reaches the output as ``inf``/NaN rather than as a
    saturated, plausible-looking value.
    """
    manifold = HalfSpace(dtype=dtype)
    dist = _hs_jit(lambda x, y: manifold.dist(x, y, c))
    logmap = _hs_jit(lambda y, x: manifold.logmap(y, x, c))
    lo, hi = _HS_CEILING_PAIRS["past"][dtype]
    for x_s in (np.zeros(2), np.array([0.37, -1.2])):
        lo_D = jnp.asarray(np.append(x_s, lo), dtype=dtype)
        hi_D = jnp.asarray(np.append(x_s, hi), dtype=dtype)
        for a_D, b_D in ((lo_D, hi_D), (hi_D, lo_D)):
            d = float(dist(a_D, b_D))
            assert d == np.inf, f"dist({a_D}, {b_D}) = {d}, not inf"
            log_D = np.asarray(logmap(b_D, a_D))
            assert not np.all(np.isfinite(log_D)), f"logmap({b_D}, {a_D}) = {log_D} is finite"


@pytest.mark.parametrize("dtype", _HS_DTYPES, ids=_HYP_DTYPE_IDS)
@pytest.mark.parametrize("c", CURVATURES)
def test_halfspace_dist_0_matches_the_decimal_oracle(dtype, c: float):
    """``dist_0`` vs ``arcosh(√c·X₀)/√c``, ``X₀ = (‖x‖² + 1/c)/(2x_n)`` the lifted time coordinate, in Decimal.

    Points: every base point of the battery (radii up to 12 / 30, on and off the axis) plus axis
    points at the extreme heights of the vertical-line test. The oracle uses the exact origin
    ``1/√c``; the library stores ``o_n = fl(1/√c)``, which moves ``o`` by up to ~1.5 eps of scaled
    distance, an ABSOLUTE error — so the bound is ``K·eps·max(1, √c·d)``, relative above
    ``√c·d = 1`` and absolute (scaled) below it.
    """
    manifold = HalfSpace(dtype=dtype)
    dist_0 = _hs_jit(lambda x: manifold.dist_0(x, c))
    eps = float(np.finfo(dtype).eps)
    sqrt_c = float(np.sqrt(c))
    points = [
        np.asarray(_hs_base_point(a, placement, c, dim), dtype=dtype)
        for dim in (2, 10)
        for a in _HS_RADII[dtype]
        for placement in _HS_PLACEMENTS
    ]
    points += [np.asarray([0.0, 0.0, 10.0**e], dtype=dtype) for e in _HS_HEIGHT_EXPONENTS[dtype]]
    for x_D in points:
        with decimal.localcontext() as ctx:
            ctx.prec = _HS_PREC
            c_d = decimal.Decimal(float(c))
            x = _hs_dvec(x_D)
            z = (c_d * _hs_ddot(x, x) + 1) / (2 * c_d.sqrt() * x[-1])
            want = float((z + (z * z - 1).sqrt()).ln() / c_d.sqrt())
        got = float(dist_0(jnp.asarray(x_D)))
        bound = _HS_K_DIST * eps * max(1.0, sqrt_c * want)
        assert sqrt_c * abs(got - want) <= bound, f"x={x_D}: {got} vs {want} ({sqrt_c * abs(got - want) / eps:.2f} eps)"


def _gyro_difference_1_6(x_A, y_A, c, close_pairs: bool = False):
    """Hyperboloid ``gyro_difference`` as 1.6.0 spelled it (Cartesian boost near the origin, polar frame elsewhere),
    on the library's own primitives: the reference that pins the 1.7.0 rebuild on ``_gyro_difference_spatial``."""
    use_cartesian = hyp_impl._pair_near_origin(x_A, y_A, c)
    origin_A = hyp_impl._create_origin(c, x_A.shape[0] - 1, dtype=x_A.dtype)
    cart_x_A = jnp.where(use_cartesian, x_A, origin_A)
    cart_y_A = jnp.where(use_cartesian, y_A, origin_A)
    cartesian_A = hyp_impl._addition(cart_x_A.at[1:].multiply(-1), cart_y_A, c)
    frame = hyp_impl._polar_frame(x_A, y_A, c)
    s_cos_phi, perp_y_D = hyp_impl._logmap_direction(frame)
    radial_far = (-2.0 / frame.sqrt_c) * frame.cosh_half * s_cos_phi
    inv_c = jnp.asarray(1.0, dtype=x_A.dtype) / jnp.asarray(c, dtype=x_A.dtype)
    if not close_pairs:
        res_s_D = radial_far * frame.x_hat_D + perp_y_D
    else:
        close_pair = frame.sinh_half <= 0.5
        small_s = jnp.where(close_pair, frame.sinh_half, 0.0)
        diff_D = y_A[1:] - x_A[1:]
        diff_radial = jnp.dot(diff_D, frame.x_hat_D, precision=MATMUL_PRECISION)
        perp_close_D = diff_D - diff_radial * frame.x_hat_D
        radial_close = (diff_radial - (2.0 * small_s**2) * frame.r_x) / floor_at(frame.sqrt_c * frame.x_time, MIN_NORM)
        perp_D = jnp.where(close_pair & (frame.chord > 0), perp_close_D, perp_y_D)
        radial = jnp.where(close_pair, radial_close, radial_far)
        residue = jnp.dot(perp_D, frame.x_hat_D, precision=MATMUL_PRECISION)
        res_s_D = perp_D + (radial - residue) * frame.x_hat_D
    frame_A = jnp.concatenate([hyp_impl._time_slot(res_s_D, inv_c)[None], res_s_D])
    return jnp.where(use_cartesian, cartesian_A, frame_A)


def _gyro_difference_1_6_gaps(dtype, close_pairs: bool) -> dict[str, float]:
    """Hyperboloid ``gyro_difference`` against :func:`_gyro_difference_1_6`: asserts bit-identity without jit, returns
    the ``jit(vmap)`` gaps in eps of each pair's largest entry (value, and ``jacfwd`` in ``x, y``)."""
    c, dim = 0.7, 6
    c_typed = jnp.asarray(c, dtype)
    gen = np.random.default_rng(12)
    radii = [0.0, 1e-3, 0.0999, 0.1001, 1.0, 6.0]
    xs, ys = [], []
    for r1 in radii:
        for r2 in [*radii, "close", None]:
            d1 = gen.normal(size=dim)
            x_D = np.sinh(r1) / np.sqrt(c) * d1 / np.linalg.norm(d1)
            if r2 is None:
                y_D = x_D
            elif r2 == "close":
                y_D = x_D + 1e-2 / np.sqrt(c) * gen.normal(size=dim)
            else:
                d2 = gen.normal(size=dim)
                y_D = np.sinh(r2) / np.sqrt(c) * d2 / np.linalg.norm(d2)
            xs.append(iso.pv_to_hyperboloid(jnp.asarray(x_D, dtype), c))
            ys.append(iso.pv_to_hyperboloid(jnp.asarray(y_D, dtype), c))
    x_NA, y_NA = jnp.stack(xs), jnp.stack(ys)

    def new(x_A, y_A):
        return hyp_impl._gyro_difference(x_A, y_A, c_typed, close_pairs)

    def old(x_A, y_A):
        return _gyro_difference_1_6(x_A, y_A, c_typed, close_pairs)

    with jax.disable_jit():
        for x_A, y_A in zip(xs, ys, strict=True):
            assert np.asarray(new(x_A, y_A)).tobytes() == np.asarray(old(x_A, y_A)).tobytes()
    eps = float(jnp.finfo(dtype).eps)
    gaps = {}
    for name, fn in (("value", lambda f: f), ("jacobian", lambda f: jax.jacfwd(f, argnums=(0, 1)))):
        got = jax.jit(jax.vmap(fn(new)))(x_NA, y_NA)
        want = jax.jit(jax.vmap(fn(old)))(x_NA, y_NA)
        gaps[name] = 0.0
        for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
            g, w = np.asarray(g, np.float64).reshape(len(xs), -1), np.asarray(w, np.float64).reshape(len(xs), -1)
            scale = np.maximum(np.max(np.abs(w), axis=1), 1e-30)
            gaps[name] = max(gaps[name], float(np.max(np.max(np.abs(g - w), axis=1) / scale)) / eps)
    return gaps


@pytest.mark.parametrize("close_pairs", [False, True], ids=["default", "close_pairs"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyperboloid_gyro_difference_matches_the_1_6_spelling(dtype, close_pairs: bool) -> None:
    """The hyperboloid ``gyro_difference``, rebuilt in 1.7.0 on ``_gyro_difference_spatial`` (shared with PV), against
    the 1.6.0 spelling above: bit-identical without jit, and under ``jit(vmap)`` within 5 eps of each pair's largest
    entry in value and 10 eps in the ``jacfwd`` Jacobian in ``x, y`` (XLA fuses the two programs differently; measured
    at most 1.5 / 2.0 eps, both dtypes; 1.6 itself gives 0). Pairs on both sides of the 1e-1 Cartesian threshold, close
    pairs and coincident points."""
    gaps = _gyro_difference_1_6_gaps(dtype, close_pairs)
    assert gaps["value"] <= 5.0, gaps
    assert gaps["jacobian"] <= 10.0, gaps
