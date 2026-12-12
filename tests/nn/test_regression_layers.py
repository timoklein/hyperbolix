"""Tests for hyperbolic regression neural network layers.

The shared forward / on-manifold / JIT / gradient / tangent-input contract for
every layer in the library lives in ``test_layer_contract.py``; only
HypRegression{Poincare,PoincarePP,Hyperboloid}-specific tests stay here.
"""

import decimal
from decimal import Decimal as Dec

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.nn import HyperboloidFHCNNMLR, PoincareGaneaMLR, PoincarePPMLR


def get_poincare(dtype: jnp.dtype) -> Poincare:
    """Get dtype-specific Poincaré manifold instance."""
    return Poincare(dtype=dtype)


def get_hyperboloid(dtype: jnp.dtype) -> Hyperboloid:
    """Get dtype-specific Hyperboloid manifold instance."""
    return Hyperboloid(dtype=dtype)


# --------------------------------------------------------------------------- #
# MLR decision-boundary oracles (audit A9-06)
#
# A hyperbolic MLR head returns a *signed* distance to a learned hyperplane. The
# three properties below are the definition of that object and are independent of
# how the library computes it, so they pin the logit sign that the shape/finiteness
# tests (and the shared layer contract) leave completely free:
#   1. zero on the hyperplane,
#   2. sign follows the side of the hyperplane the point is on,
#   3. magnitude grows monotonically with the geodesic margin.
# --------------------------------------------------------------------------- #
_MARGINS = jnp.array([-0.6, -0.3, -0.1, 0.1, 0.3, 0.6])


def _assert_signed_distance_semantics(logits_T, margins_T):
    """Logits must be negative/positive on the two sides and increase with the margin."""
    assert bool(jnp.all(logits_T[margins_T < 0] < 0.0)), f"expected negative logits below the hyperplane: {logits_T}"
    assert bool(jnp.all(logits_T[margins_T > 0] > 0.0)), f"expected positive logits above the hyperplane: {logits_T}"
    assert bool(jnp.all(jnp.diff(logits_T) > 0.0)), f"logit not monotone in the margin: {logits_T}"


@pytest.mark.parametrize("c", [0.5, 1.0])
def test_hyp_regression_poincare_pp_decision_boundary(c):
    """HNN++ head (Shimizu et al. 2021): signed-distance semantics of the logits."""
    dtype = jnp.float64
    manifold = get_poincare(dtype)
    in_dim, out_dim = 3, 2

    layer = PoincarePPMLR(
        in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), param_dtype=dtype, input_space="manifold", dtype=manifold.dtype
    )
    kernel_PD = jnp.array([[0.7, -0.3, 0.2], [-0.4, 0.5, 0.1]], dtype=dtype)
    bias_P1 = jnp.array([[0.4], [-0.25]], dtype=dtype)
    layer.kernel[...] = kernel_PD
    layer.bias[...] = bias_P1

    for k in range(out_dim):
        # The hyperplane of class k passes through q_k = exp_0(r_k * z_hat_k),
        # oriented along z_hat_k; walking along that direction crosses it at r_k.
        z_hat_D = kernel_PD[k] / jnp.linalg.norm(kernel_PD[k])
        offsets_T = bias_P1[k, 0] + _MARGINS

        q_D = manifold.expmap_0(bias_P1[k, 0] * z_hat_D, c)
        assert abs(float(layer(q_D[None, :], c)[0, k])) < 1e-10

        pts_TD = jax.vmap(manifold.expmap_0, in_axes=(0, None))(offsets_T[:, None] * z_hat_D[None, :], c)
        _assert_signed_distance_semantics(layer(pts_TD, c)[:, k], _MARGINS)


@pytest.mark.parametrize("c", [0.5, 1.0])
def test_hyp_regression_poincare_decision_boundary(c):
    """Ganea et al. 2018 head: signed-distance semantics of the logits.

    Here the hyperplane is stored explicitly as a base point ``p`` plus a tangent
    normal that the layer parallel-transports to ``p``, so the boundary is ``p``
    itself and the margin axis is the transported normal.
    """
    dtype = jnp.float64
    manifold = get_poincare(dtype)
    in_dim, out_dim = 3, 2

    layer = PoincareGaneaMLR(
        in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), c=c, param_dtype=dtype, input_space="manifold", dtype=manifold.dtype
    )
    kernel_PD = jnp.array([[0.7, -0.3, 0.2], [-0.4, 0.5, 0.1]], dtype=dtype)
    bias_PD = jnp.array([[0.15, 0.05, -0.1], [-0.2, 0.1, 0.05]], dtype=dtype)
    layer.kernel[...] = kernel_PD
    layer.bias[...] = bias_PD

    for k in range(out_dim):
        p_D = manifold.proj(bias_PD[k], c)
        assert abs(float(layer(p_D[None, :], c)[0, k])) < 1e-10

        a_D = manifold.ptransp_0(kernel_PD[k], p_D, c)
        a_hat_D = a_D / jnp.linalg.norm(a_D)
        pts_TD = jax.vmap(manifold.expmap, in_axes=(0, None, None))(_MARGINS[:, None] * a_hat_D[None, :], p_D, c)
        _assert_signed_distance_semantics(layer(pts_TD, c)[:, k], _MARGINS)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyp_regression_poincare_kernel_init_std(dtype):
    """Kernel init matches its Poincaré siblings: std = (2 * in_dim * out_dim)^{-0.5}.

    The Ganea head used a bare ``normal(0, 1)``. The ``||a||`` factors cancel inside the
    ``asinh`` of ``_compute_mlr`` but reappear as the outer ``||a||`` multiplier, so the
    logits scale linearly with the row norm ``~= sqrt(in_dim)`` — the same failure the
    HNN++ and Hyperboloid heads already guard against.
    """
    in_dim, out_dim = 65, 10
    layer = PoincareGaneaMLR(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(42),
        param_dtype=dtype,
        input_space="manifold",
        c=1.0,
        dtype=get_poincare(dtype).dtype,
    )

    kernel_std = jnp.std(layer.kernel[...])
    expected_std = 1.0 / jnp.sqrt(2.0 * in_dim * out_dim)
    assert jnp.abs(kernel_std - expected_std) < 0.2 * expected_std

    # Row norms must be O(1)-small, not O(sqrt(in_dim)) as with the unscaled init.
    row_norms = jnp.linalg.norm(layer.kernel[...], axis=-1)
    assert float(jnp.max(row_norms)) < 1.0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyp_regression_hyperboloid_kernel_init_std(dtype):
    """Kernel init is fan-scaled by the spatial fan-in (in_dim - 1); an unscaled N(0,1)
    would give row norms ~= sqrt(in_dim - 1), overwhelming the MLR output scaling."""
    in_dim, out_dim = 65, 10
    rngs = nnx.Rngs(42)
    layer = HyperboloidFHCNNMLR(
        in_dim=in_dim, out_dim=out_dim, rngs=rngs, input_space="manifold", dtype=get_hyperboloid(dtype).dtype
    )

    kernel_std = jnp.std(layer.kernel[...])
    expected_std = 1.0 / jnp.sqrt(2.0 * (in_dim - 1) * out_dim)
    assert jnp.abs(kernel_std - expected_std) < 0.2 * expected_std


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_linear_then_regression_poincare(dtype):
    """Test linear layer followed by regression layer."""
    from hyperbolix.nn import PoincareGaneaLinear

    key = jax.random.PRNGKey(42)
    batch_size, in_dim, hidden_dim, out_dim = 4, 5, 8, 3

    # Create input
    x = jax.random.normal(key, (batch_size, in_dim), dtype=dtype) * 0.1
    x = get_poincare(dtype).proj(x, c=1.0)

    # Create layers
    rngs = nnx.Rngs(42)
    linear = PoincareGaneaLinear(
        in_dim=in_dim, out_dim=hidden_dim, rngs=rngs, input_space="manifold", c=1.0, dtype=get_poincare(dtype).dtype
    )
    regression = PoincarePPMLR(
        in_dim=hidden_dim, out_dim=out_dim, rngs=rngs, input_space="manifold", dtype=get_poincare(dtype).dtype
    )

    # Forward pass
    h = linear(x, 1.0)
    y = regression(h, 1.0)

    # Check output shape
    assert y.shape == (batch_size, out_dim)
    # Check output is finite
    assert jnp.isfinite(y).all()


# --------------------------------------------------------------------------- #
# Zero-row hyperplane normal (a dead output channel)
#
# Both MLR helpers divide by the Euclidean norm of the per-class hyperplane
# normal and floor that norm. The floor makes the *forward* value finite, but a
# bare ``jnp.linalg.norm`` has VJP ``z/‖z‖ = 0/0 = NaN`` at the zero vector, and
# the floor cannot remove it: the NaN is created inside the norm's own VJP and
# the floor's zero cotangent meets it as ``0 * NaN = NaN``, which then poisons
# the gradient of *every* row, not just the dead one. ``safe_norm``'s
# double-``where`` gives an exact 0 value and an exactly-zero VJP there.
# --------------------------------------------------------------------------- #
_ZERO_ROW = 1


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyperboloid_mlr_gradient_finite_with_a_zero_normal_row(dtype, jit):
    """``compute_mlr``: an exactly-zero row of ``z`` gives a finite gradient, zero on that row."""
    c, batch, dim, out_dim = 1.0, 6, 4, 3
    manifold = get_hyperboloid(dtype)

    key_x, key_z, key_r = jax.random.split(jax.random.PRNGKey(0), 3)
    spatial_BD = jax.random.normal(key_x, (batch, dim), dtype=dtype) * 0.5
    x_BA = jax.vmap(manifold.proj, in_axes=(0, None))(jnp.concatenate([jnp.zeros((batch, 1), dtype), spatial_BD], axis=-1), c)
    z_PD = jax.random.normal(key_z, (out_dim, dim), dtype=dtype).at[_ZERO_ROW].set(0.0)
    r_P1 = jax.random.normal(key_r, (out_dim, 1), dtype=dtype) * 0.3

    def loss(z):
        return jnp.sum(manifold.compute_mlr(x_BA, z, r_P1, c) ** 2)

    grad_fn = jax.jit(jax.grad(loss)) if jit else jax.grad(loss)
    g_PD = grad_fn(z_PD)

    assert jnp.isfinite(g_PD).all(), f"non-finite gradient with a zero normal row: {g_PD}"
    # The norm branch contributes exactly nothing (``safe_norm``'s VJP at 0 is 0). What is left
    # for the dead row is the genuine ``d⟨x_s, z⟩`` path, which is real but scaled by the whole
    # expression's ``min_enorm`` prefactor: measured max |g| 1.8e-15 (f32) / 3.0e-15 (f64) here,
    # against ~10 for the live rows. So this bound is "the dead row is inert", not a tolerance.
    assert jnp.max(jnp.abs(g_PD[_ZERO_ROW])) < 1e-12, f"zero row is not inert: {g_PD[_ZERO_ROW]}"
    # The live rows must still get a real gradient — a finite-but-all-zero result would
    # pass the two assertions above while being just as broken.
    assert jnp.max(jnp.abs(jnp.delete(g_PD, _ZERO_ROW, axis=0))) > 1e-3


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_regression_gradient_finite_with_a_zero_normal_row(dtype, jit):
    """``HypRegressionPoincare``: an exactly-zero row of ``a`` gives a finite gradient."""
    c, batch, in_dim, out_dim = 1.0, 6, 4, 3
    manifold = get_poincare(dtype)
    layer = PoincareGaneaMLR(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        input_space="manifold",
        c=1.0,
        dtype=manifold.dtype,
    )

    x_BD = jax.vmap(manifold.proj, in_axes=(0, None))(
        jax.random.normal(jax.random.PRNGKey(0), (batch, in_dim), dtype=dtype) * 0.5, c
    )
    a_PD = jnp.asarray(layer.kernel[...]).at[_ZERO_ROW].set(0.0)
    p_PD = jax.vmap(manifold.proj, in_axes=(0, None))(jnp.asarray(layer.bias[...]), c)

    def loss(a):
        return jnp.sum(layer._compute_mlr(x_BD, a, p_PD, c) ** 2)

    grad_fn = jax.jit(jax.grad(loss)) if jit else jax.grad(loss)
    g_PD = grad_fn(a_PD)

    assert jnp.isfinite(g_PD).all(), f"non-finite gradient with a zero normal row: {g_PD}"
    assert jnp.all(g_PD[_ZERO_ROW] == 0.0), f"zero row must receive an exactly-zero gradient: {g_PD[_ZERO_ROW]}"
    assert jnp.any(jnp.abs(jnp.delete(g_PD, _ZERO_ROW, axis=0)) > 0.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_poincare_regression_zero_normal_row_keeps_its_linearized_gradient(dtype):
    """``HypRegressionPoincare``: under a loss linear in the scores, an exactly-zero row of ``a`` (a
    zero-initialised or pruned head row) gets the v1.5.2 gradient ``Σ_b w_b·λ_p·λ_w·w`` with
    ``w = (-p) ⊕ x_b``, so the row can train. The score is 1-homogeneous in ``a`` and has no gradient
    at 0; this is the gradient of its linearization, which v1.5.2's floored ``‖a‖`` produced. The
    oracle goes through Möbius addition (float64), not the two-GEMM form under test."""
    c, batch, in_dim, out_dim = 1.0, 6, 4, 3
    manifold, m64 = get_poincare(dtype), get_poincare(jnp.float64)
    layer = PoincareGaneaMLR(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        input_space="manifold",
        c=1.0,
        dtype=manifold.dtype,
    )
    x_BD = jax.random.normal(jax.random.PRNGKey(0), (batch, in_dim), dtype=dtype) * 0.2  # ‖x‖ ≈ 0.4
    a_PD = jnp.asarray(layer.kernel[...]).at[_ZERO_ROW].set(0.0)
    p_PD = jnp.asarray(layer.bias[...]) + 0.2  # ‖p‖ ≈ 0.4
    w_B = jax.random.normal(jax.random.PRNGKey(1), (batch,), dtype=dtype)

    g_PD = jax.grad(lambda a: jnp.sum(layer._compute_mlr(x_BD, a, p_PD, c)[:, _ZERO_ROW] * w_B))(a_PD)

    x64_BD, p64_D, w64_B = (np.asarray(t, np.float64) for t in (x_BD, p_PD[_ZERO_ROW], w_B))
    sub_BD = np.asarray(jax.vmap(m64.addition, in_axes=(None, 0, None))(jnp.asarray(-p64_D), jnp.asarray(x64_BD), c))
    lam_p = 2.0 / (1.0 - c * np.sum(p64_D**2))
    lam_sub_B = 2.0 / (1.0 - c * np.sum(sub_BD**2, axis=-1))
    expected_D = np.sum((w64_B * lam_p * lam_sub_B)[:, None] * sub_BD, axis=0)

    assert np.abs(expected_D).max() > 1.0
    tol = 1e-5 if dtype == jnp.float32 else 1e-12
    err = np.max(np.abs(np.asarray(g_PD[_ZERO_ROW], np.float64) - expected_D)) / np.max(np.abs(expected_D))
    assert err < tol, (err, g_PD[_ZERO_ROW], expected_D)


# --------------------------------------------------------------------------- #
# A far point still gets a gradient
#
# The retired `smooth_clamp` on the asinh argument had slope `exp(-50·d)` past its bound, so a
# float32 point whose argument cleared the dtype-dependent bound (16.6355) received an *exactly
# zero* gradient and could never move again under SGD. With the shipped init at c = 1, D = 128,
# that bound bit from geodesic radius 4.75 and had 73% of the (batch, class) cells frozen by
# radius 7 (logs/2026-09-04_safe_norm_hot_path_revert/precision/mlr_clamp).
# --------------------------------------------------------------------------- #


def test_hyperboloid_mlr_gradient_survives_a_far_point():
    """A float32 point at geodesic radius 7 gets an input gradient of the same order as one at
    radius 1, not the zero the retired asinh-argument clamp handed it."""
    c, in_dim, out_dim = 1.0, 128, 10
    dtype = jnp.float32
    manifold = get_hyperboloid(dtype)
    layer = HyperboloidFHCNNMLR(
        in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), param_dtype=dtype, input_space="manifold", dtype=manifold.dtype
    )

    direction_S = jax.random.normal(jax.random.PRNGKey(0), (in_dim - 1,), dtype=dtype)
    direction_S = direction_S / jnp.linalg.norm(direction_S)

    def max_logit_at_radius(radius):
        v_D = jnp.concatenate([jnp.zeros((1,), dtype), radius * direction_S])
        return jnp.max(layer(manifold.expmap_0(v_D, c)[None], c))

    g_near = float(jnp.abs(jax.grad(max_logit_at_radius)(jnp.asarray(1.0, dtype))))
    g_far = float(jnp.abs(jax.grad(max_logit_at_radius)(jnp.asarray(7.0, dtype))))

    assert g_far > 0.0, "a far point must still receive a gradient"
    assert g_far > 0.1 * g_near, f"far-point gradient collapsed: {g_far} vs {g_near} at radius 1"


# --------------------------------------------------------------------------- #
# HypRegressionPoincarePP scores a tangent input without lifting it onto the ball
#
# With x = expmap_0(v) and t = √c‖v‖, the HNN++ argument's λ_x·√c·⟨x, ẑ⟩ is sinh(2t)·⟨v, ẑ⟩/‖v‖ and
# λ_x - 1 is cosh(2t), so `input_space="tangent"` evaluates the score from v itself. The old route
# (expmap_0, then λ read back off the stored point) capped float32 inputs at the ball ceiling
# t ≈ 6.33 (c = 1), past which the scores were constant with a zero radial gradient
# (logs/2026-09-29_cancellation-free/1b/).
# --------------------------------------------------------------------------- #


def _max_rel_err(a, b):
    """``max|a - b| / max|b|`` in float64 — the error relative to the largest reference entry."""
    a, b = jnp.asarray(a, jnp.float64), jnp.asarray(b, jnp.float64)
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def _tangent_rows(key, batch, in_dim, t_B1, c):
    """Rows of scaled norm ``√c‖v‖ = t`` in random directions, float64."""
    u_BI = jax.random.normal(key, (batch, in_dim), dtype=jnp.float64)
    return t_B1 / jnp.sqrt(c) * u_BI / jnp.linalg.norm(u_BI, axis=-1, keepdims=True)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hyp_regression_poincare_pp_tangent_input_matches_the_expmap_route(c):
    """float64, t ≤ 3: scores and input gradients equal ``compute_mlr_pp(expmap_0(v))`` to 1e-12."""
    dtype, batch, in_dim, out_dim = jnp.float64, 32, 16, 10
    manifold = get_poincare(dtype)
    layer = PoincarePPMLR(
        in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), input_space="tangent", param_dtype=dtype, dtype=manifold.dtype
    )
    layer.bias[...] = 0.3 * jax.random.normal(jax.random.PRNGKey(1), (out_dim, 1), dtype=dtype)
    key_u, key_t, key_w = jax.random.split(jax.random.PRNGKey(2), 3)
    t_B1 = jax.random.uniform(key_t, (batch, 1), dtype=dtype, minval=0.05, maxval=3.0)
    v_BI = _tangent_rows(key_u, batch, in_dim, t_B1, c)
    w_BO = jax.random.normal(key_w, (batch, out_dim), dtype=dtype)

    def expmap_route(v_BI):
        x_BI = jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_BI, c)
        return manifold.compute_mlr_pp(x_BI, layer.kernel[...], layer.bias[...], c)

    y_err = _max_rel_err(layer(v_BI, c), expmap_route(v_BI))
    g_new_BI = jax.grad(lambda v: jnp.sum(w_BO * layer(v, c)))(v_BI)
    g_old_BI = jax.grad(lambda v: jnp.sum(w_BO * expmap_route(v)))(v_BI)
    assert y_err < 1e-12, y_err
    assert _max_rel_err(g_new_BI, g_old_BI) < 1e-12, _max_rel_err(g_new_BI, g_old_BI)


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_hyp_regression_poincare_pp_tangent_input_origin_jacobian(c):
    """At v = 0 the tangent-input Jacobian is 4·kernel for any bias, and matches central differences.

    At v = 0 the argument's slope is 2√c·cosh(2√c·r)·ẑ and asinh' is 1/cosh(2√c·r), so
    d score/dv = (2‖z‖/√c)·2√c·ẑ = 4·z. That needs sinh(2t)/‖v‖ → 2√c from the floored norm: a floor
    on the divisor alone scales it by √c, and a normalized spelling gives 0.
    """
    dtype, in_dim, out_dim = jnp.float64, 6, 4
    layer = PoincarePPMLR(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(3),
        input_space="tangent",
        param_dtype=dtype,
        dtype=get_poincare(dtype).dtype,
    )
    layer.bias[...] = 0.4 * jax.random.normal(jax.random.PRNGKey(4), (out_dim, 1), dtype=dtype)

    def scores_O(v_I):
        return layer(v_I[None, :], c)[0]

    jac_OI = jax.jacrev(scores_O)(jnp.zeros((in_dim,), dtype=dtype))
    h = 1e-6
    fd_OI = jnp.stack([(scores_O(h * e_I) - scores_O(-h * e_I)) / (2 * h) for e_I in jnp.eye(in_dim, dtype=dtype)], axis=1)

    assert jnp.allclose(jac_OI, fd_OI, rtol=0.0, atol=1e-8), jnp.max(jnp.abs(jac_OI - fd_OI))
    assert jnp.allclose(jac_OI, 4.0 * layer.kernel[...], rtol=0.0, atol=1e-12), jnp.max(
        jnp.abs(jac_OI - 4.0 * layer.kernel[...])
    )


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hyp_regression_poincare_pp_tangent_input_far_point_f32(c):
    """float32 at t = √c‖v‖ = 8 scores like float64 on the same inputs and parameters.

    The ball lift capped this input at t ≈ 6.33 (c = 1): scores 1.7e-1 … 2.0e-1 off relative to the
    largest one, input gradients 1.1e-1 … 3.8e-1 (probe_old.out). Here 1.0e-6 / 1.2e-5 at most. The bounds
    are not eps-sized because at radius 2t = 16 one float32 rounding of ⟨v, ẑ⟩ is amplified by
    ≈ e^{2t}/2 in a cell near its hyperplane; other input seeds reach 1e-4 / 1.5e-3 there, the same
    with the float64 dot rounded once to float32 (logs/2026-09-29_cancellation-free/1b/).
    """
    batch, in_dim, out_dim, t = 32, 16, 10, 8.0
    head32, head64 = (
        PoincarePPMLR(
            in_dim=in_dim,
            out_dim=out_dim,
            rngs=nnx.Rngs(0),
            input_space="tangent",
            param_dtype=dt,
            dtype=get_poincare(dt).dtype,
        )
        for dt in (jnp.float32, jnp.float64)
    )
    head64.kernel[...] = head32.kernel[...].astype(jnp.float64)
    head64.bias[...] = head32.bias[...].astype(jnp.float64)
    v32_BI = _tangent_rows(jax.random.PRNGKey(0), batch, in_dim, t, c).astype(jnp.float32)
    w32_BO = jax.random.normal(jax.random.PRNGKey(1), (batch, out_dim), dtype=jnp.float32)

    def scores_and_grad(head, v_BI, w_BO):
        return head(v_BI, c), jax.grad(lambda v: jnp.sum(w_BO * head(v, c)))(v_BI)

    y32, g32 = scores_and_grad(head32, v32_BI, w32_BO)
    y64, g64 = scores_and_grad(head64, v32_BI.astype(jnp.float64), w32_BO.astype(jnp.float64))

    assert _max_rel_err(y32, y64) < 1e-5, _max_rel_err(y32, y64)
    assert _max_rel_err(g32, g64) < 3e-4, _max_rel_err(g32, g64)


# --------------------------------------------------------------------------- #
# Large tangent inputs: the HNN++ score in log space (B19)
#
# The argument A = sinh(T)·cosθ·cosh(d) - cosh(T)·sinh(d), T = 2√c‖v‖, d = 2√c·r, grows like
# e^{T + |d|}/4. Evaluated directly it overflowed float32 once T + |d| ≳ 89 and froze the radial
# gradient past the sinh clip at T ≈ 87.8; a 2048-wide N(0, 1) input at default init has T ≈ 90.
# --------------------------------------------------------------------------- #

_DECIMAL_DIGITS = 50


def _decimal_pp_scores(v_BI, z_PI, r_P1, c):
    """HNN++ tangent scores 2‖z‖/√c·asinh(A) in 50-digit decimal on the float64 values of the inputs."""
    decimal.getcontext().prec = _DECIMAL_DIGITS

    def sinh(x):
        return (x.exp() - (-x).exp()) / 2

    def cosh(x):
        return (x.exp() + (-x).exp()) / 2

    def asinh(x):
        val = (abs(x) + (x * x + 1).sqrt()).ln()
        return val if x >= 0 else -val

    sqrt_c = Dec(float(c)).sqrt()
    z = [[Dec(float(e)) for e in row] for row in np.asarray(z_PI, np.float64)]
    z_norm = [sum(e * e for e in row).sqrt() for row in z]
    d = [2 * sqrt_c * Dec(float(e)) for e in np.asarray(r_P1, np.float64)[:, 0]]
    out = np.zeros((v_BI.shape[0], len(z)))
    for b, row in enumerate(np.asarray(v_BI, np.float64)):
        v = [Dec(float(e)) for e in row]
        v_norm = sum(e * e for e in v).sqrt()
        t = 2 * sqrt_c * v_norm
        for p in range(len(z)):
            cos_theta = sum(e * f for e, f in zip(v, z[p], strict=True)) / (v_norm * z_norm[p]) if v_norm > 0 else Dec(0)
            arg = sinh(t) * cos_theta * cosh(d[p]) - cosh(t) * sinh(d[p])
            out[b, p] = float(2 * z_norm[p] / sqrt_c * asinh(arg))
    return out


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyp_regression_poincare_pp_tangent_scores_at_large_arguments_match_decimal(dtype, c):
    """Tangent-input HNN++ scores at T = 2√c‖v‖ up to 400 and |d| = 2√c|r| up to 390 match a
    50-digit decimal reference, aligned (cosθ = ±1) rows included.

    v1.5.2 returned NaN/inf in both dtypes on this grid (float32 from T + |d| ≈ 89 on). Measured
    here: ~1e-7 (float32) / ~1e-16 (float64) relative to the largest score
    (logs/2026-12-03_gemini-audit/1e-poincare-layers/b19_score_accuracy_v2.out).
    """
    rng = np.random.default_rng(0)
    in_dim = 8
    t_B = np.r_[0.0, np.linspace(1.0, 15.0, 4), np.linspace(20.0, 60.0, 4), np.linspace(80.0, 200.0, 3)]
    dirs_BI = rng.standard_normal((t_B.size, in_dim))
    v_BI = dirs_BI / np.linalg.norm(dirs_BI, axis=1, keepdims=True) * (t_B / np.sqrt(c))[:, None]
    z_PI = rng.standard_normal((8, in_dim))
    z_PI[0] = v_BI[-1] / np.linalg.norm(v_BI[-1])  # cosθ = 1 with the farthest row
    z_PI[1] = -z_PI[0]  # cosθ = -1
    r_P1 = np.array([0.0, 0.0, 5.0, -5.0, 12.0, -40.0, 195.0, -195.0])[:, None] / np.sqrt(c)
    v_BI, z_PI, r_P1 = (jnp.asarray(a, jnp.float32).astype(dtype) for a in (v_BI, z_PI, r_P1))
    manifold = get_poincare(dtype)

    got_BP = np.asarray(jax.jit(manifold._compute_mlr_pp_tangent)(v_BI, z_PI, r_P1, c), np.float64)
    ref_BP = _decimal_pp_scores(v_BI, z_PI, r_P1, c)

    assert np.isfinite(got_BP).all(), got_BP
    tol = 1e-6 if dtype == jnp.float32 else 1e-14
    err = np.max(np.abs(got_BP - ref_BP)) / np.max(np.abs(ref_BP))
    assert err < tol, err


@pytest.mark.parametrize("in_dim", [512, 2048])
def test_hyp_regression_poincare_pp_wide_tangent_input_f32_matches_f64(in_dim):
    """Default init, N(0, 1) tangent input. At in_dim = 2048 the scaled radius T ≈ 90 passed the
    float32 sinh clip, and v1.5.2's float32 scores were 4.9e-2 off float64 (relative to the
    largest); now 5e-5."""
    batch, out_dim, c = 16, 10, 1.0
    head32, head64 = (
        PoincarePPMLR(
            in_dim=in_dim,
            out_dim=out_dim,
            rngs=nnx.Rngs(0),
            input_space="tangent",
            param_dtype=dt,
            dtype=get_poincare(dt).dtype,
        )
        for dt in (jnp.float32, jnp.float64)
    )
    head64.kernel[...] = head32.kernel[...].astype(jnp.float64)
    head64.bias[...] = head32.bias[...].astype(jnp.float64)
    v32_BI = jax.random.normal(jax.random.PRNGKey(1), (batch, in_dim), dtype=jnp.float32)

    y32, y64 = head32(v32_BI, c), head64(v32_BI.astype(jnp.float64), c)
    assert jnp.all(jnp.isfinite(y32))
    assert _max_rel_err(y32, y64) < 2e-4, _max_rel_err(y32, y64)


def _assert_jacobian_matches_central_differences(f, x, h=1e-6, atol=1e-7):
    """jacrev of f (float64) against central differences, scaled by the largest entry (at least 1)."""
    jac = np.asarray(jax.jacrev(f)(x))
    flat = np.asarray(x).reshape(-1)
    fd = np.zeros((*jac.shape[: jac.ndim - x.ndim], flat.size))
    for i in range(flat.size):
        e = np.zeros_like(flat)
        e[i] = h
        step = jnp.asarray(e.reshape(x.shape), x.dtype)
        fd[..., i] = (np.asarray(f(x + step)) - np.asarray(f(x - step))) / (2 * h)
    jac = jac.reshape(fd.shape)
    scale = max(1.0, float(np.max(np.abs(fd))))
    assert np.allclose(jac, fd, rtol=0.0, atol=atol * scale), np.max(np.abs(jac - fd)) / scale


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hyp_regression_poincare_pp_tangent_score_derivatives_across_the_log_seam(c):
    """float64: the score's derivatives w.r.t. v and r match central differences with T = 2√c‖v‖ and
    |d| = 2√c|r| on both sides of the log-space seam at 20 (19.9 … 20.1), and far past it (T = 150,
    |d| = 120)."""
    dtype = jnp.float64
    manifold = get_poincare(dtype)
    key_u, key_z = jax.random.split(jax.random.PRNGKey(5))
    t_B1 = jnp.array([19.9, 20.0, 20.1, 150.0], dtype=dtype)[:, None] / 2
    v_BI = _tangent_rows(key_u, 4, 5, t_B1, c)
    z_PI = jax.random.normal(key_z, (4, 5), dtype=dtype)
    r_P1 = jnp.array([9.95, -10.0, 10.05, 60.0], dtype=dtype)[:, None] / jnp.sqrt(c)

    _assert_jacobian_matches_central_differences(lambda v: manifold._compute_mlr_pp_tangent(v, z_PI, r_P1, c), v_BI)
    _assert_jacobian_matches_central_differences(lambda r: manifold._compute_mlr_pp_tangent(v_BI, z_PI, r, c), r_P1)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hyp_regression_poincare_pp_tangent_origin_jacobian_past_the_seam(c):
    """At v = 0 with |d| = 2√c|r| = 100, past the log-space seam, the Jacobian is still exactly 4·z
    and matches central differences, and the float32 score is finite and equals -4‖z‖·r (v1.5.2:
    NaN in float32 there)."""
    dtype, in_dim, out_dim = jnp.float64, 5, 3
    manifold = get_poincare(dtype)
    z_PI = jax.random.normal(jax.random.PRNGKey(6), (out_dim, in_dim), dtype=dtype)
    r_P1 = jnp.array([50.0, -50.0, 3.0], dtype=dtype)[:, None] / jnp.sqrt(c)

    def scores_O(v_I):
        return manifold._compute_mlr_pp_tangent(v_I[None, :], z_PI, r_P1, c)[0]

    zero_I = jnp.zeros((in_dim,), dtype=dtype)
    jac_OI = jax.jacrev(scores_O)(zero_I)
    assert jnp.allclose(jac_OI, 4.0 * z_PI, rtol=0.0, atol=1e-12), jnp.max(jnp.abs(jac_OI - 4.0 * z_PI))
    _assert_jacobian_matches_central_differences(scores_O, zero_I)

    s32_O = get_poincare(jnp.float32)._compute_mlr_pp_tangent(
        jnp.zeros((1, in_dim), jnp.float32), z_PI.astype(jnp.float32), r_P1.astype(jnp.float32), c
    )[0]
    expected_O = -4.0 * jnp.linalg.norm(z_PI, axis=-1) * r_P1[:, 0]
    assert jnp.allclose(s32_O, expected_O, rtol=1e-6, atol=0.0), (s32_O, expected_O)


def test_hyp_regression_poincare_pp_tangent_float16_gradient_is_finite():
    """float16 (undocumented, but accepted): the log-space seam's constant e^20/2 is inf in float16,
    and the unselected `where` branch then turned every gradient NaN (0·inf) while the score stayed
    finite. The seam now drops to log(finfo.max)/4 for float16; score and gradient match float64 on
    the same float16 inputs to float16 rounding."""
    key_v, key_z, key_w = jax.random.split(jax.random.PRNGKey(11), 3)
    v_BI = (0.05 * jax.random.normal(key_v, (4, 8))).astype(jnp.float16)
    z_PI = (0.05 * jax.random.normal(key_z, (3, 8))).astype(jnp.float16)
    r_P1 = jnp.asarray([[0.1], [-0.2], [0.0]], dtype=jnp.float16)
    w_BP = jax.random.normal(key_w, (4, 3))

    def loss(manifold, v, z, r):
        return jnp.sum(manifold._compute_mlr_pp_tangent(v, z, r, 1.0).astype(jnp.float32) * w_BP)

    m16, m64 = get_poincare(jnp.float16), get_poincare(jnp.float64)
    val16, grads16 = jax.value_and_grad(lambda *a: loss(m16, *a), argnums=(0, 1, 2))(v_BI, z_PI, r_P1)
    to64 = [a.astype(jnp.float64) for a in (v_BI, z_PI, r_P1)]
    val64, grads64 = jax.value_and_grad(lambda *a: loss(m64, *a), argnums=(0, 1, 2))(*to64)
    assert np.isfinite(float(val16)) and abs(float(val16) - float(val64)) < 1e-2 * max(1.0, abs(float(val64)))
    for g16, g64 in zip(grads16, grads64, strict=True):
        assert jnp.all(jnp.isfinite(g16)), g16
        assert _max_rel_err(g16, g64) < 2e-2, _max_rel_err(g16, g64)


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hyp_regression_poincare_pp_tangent_origin_second_derivatives_match_central_differences(c):
    """float64, v = 0 (zero padding, zero-init branches), r != 0: the Hessian of each score in v and
    the mixed ∂²/∂c∂v match second-order central differences of the score values. The floored
    ‖v‖ gave cosh(2√c‖v‖) zero curvature there, so the Hessian missed -4c·sinh(d)·(2‖z‖/√c)/cosh(d)·I
    (relative error up to 2.7 against the true Hessian)."""
    dtype, in_dim = jnp.float64, 4
    manifold = get_poincare(dtype)
    z_PI = jax.random.normal(jax.random.PRNGKey(12), (3, in_dim), dtype=dtype)
    r_P1 = jnp.array([0.3, -0.7, 0.0], dtype=dtype)[:, None] / np.sqrt(c)

    def scores_O(v_I, cc):
        return manifold._compute_mlr_pp_tangent(v_I[None, :], z_PI, r_P1, cc)[0]

    zero_I = jnp.zeros((in_dim,), dtype=dtype)
    cc = jnp.asarray(c, dtype)
    hess_OII = np.asarray(jax.hessian(scores_O)(zero_I, cc))
    mixed_OI = np.asarray(jax.jacfwd(jax.jacrev(scores_O), argnums=1)(zero_I, cc))

    h = 1e-4
    eye_II = np.eye(in_dim) * h
    fd_OII = np.zeros_like(hess_OII)
    fd_mixed_OI = np.zeros_like(mixed_OI)
    for j in range(in_dim):
        for k in range(in_dim):
            pp, pm, mp, mm = (
                np.asarray(scores_O(jnp.asarray(sj * eye_II[j] + sk * eye_II[k]), cc))
                for sj, sk in ((1, 1), (1, -1), (-1, 1), (-1, -1))
            )
            fd_OII[:, j, k] = (pp - pm - mp + mm) / (4 * h * h)
        ej = jnp.asarray(eye_II[j])
        f = [np.asarray(scores_O(sv * ej, cc + sc * h)) for sv, sc in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
        fd_mixed_OI[:, j] = (f[0] - f[1] - f[2] + f[3]) / (4 * h * h)
    scale = max(1.0, float(np.max(np.abs(fd_OII))))
    assert np.allclose(hess_OII, fd_OII, rtol=0.0, atol=1e-5 * scale), np.max(np.abs(hess_OII - fd_OII)) / scale
    assert np.allclose(mixed_OI, fd_mixed_OI, rtol=0.0, atol=1e-5), np.max(np.abs(mixed_OI - fd_mixed_OI))

    # float32 forward-over-forward: dividing by the 1e-15 norm floor formed 1/floor³ = inf (NaN Hessian).
    m32 = get_poincare(jnp.float32)
    z32_PI, r32_P1 = z_PI.astype(jnp.float32), r_P1.astype(jnp.float32)

    def scores32_O(v_I):
        return m32._compute_mlr_pp_tangent(v_I[None, :], z32_PI, r32_P1, c)[0]

    hess32_OII = np.asarray(jax.jacfwd(jax.jacfwd(scores32_O))(jnp.zeros((in_dim,), jnp.float32)))
    assert np.isfinite(hess32_OII).all(), hess32_OII
    assert np.allclose(hess32_OII, fd_OII, rtol=0.0, atol=1e-4 * scale), np.max(np.abs(hess32_OII - fd_OII)) / scale


def _score_derivatives_by_differences(scores_BO, v_I, c, h):
    """Richardson-extrapolated central differences of float64 score values at (v, c): the Hessian in v
    (O, I, I), the mixed ∂²/∂c∂v (O, I), ∂²/∂c² (O,), and the first derivatives in v (O, I) and c (O,).
    Only values of ``scores_BO(v_BI, c_B)`` enter, never a derivative of the code under test."""
    in_dim = v_I.shape[0]
    eye_II = np.eye(in_dim)
    signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))

    def at_step(hh):
        pts = [
            (v_I + hh * (sj * eye_II[j] + sk * eye_II[k]), c) for j in range(in_dim) for k in range(in_dim) for sj, sk in signs
        ]
        pts += [(v_I + sv * hh * eye_II[j], c + sc * hh) for j in range(in_dim) for sv, sc in signs]
        pts += [(v_I + sv * hh * eye_II[j], c) for j in range(in_dim) for sv in (1, -1)]
        pts += [(v_I, c + sc * hh) for sc in (2, 0, -2, 1, -1)]
        f = np.asarray(scores_BO(jnp.asarray(np.stack([p[0] for p in pts])), jnp.asarray([p[1] for p in pts])))
        quad = f[: 4 * in_dim * in_dim].reshape(in_dim, in_dim, 4, -1)
        hess_OII = np.moveaxis(quad[:, :, 0] - quad[:, :, 1] - quad[:, :, 2] + quad[:, :, 3], -1, 0) / (4 * hh * hh)
        f = f[4 * in_dim * in_dim :]
        mix = f[: 4 * in_dim].reshape(in_dim, 4, -1)
        mixed_OI = (mix[:, 0] - mix[:, 2] - mix[:, 1] + mix[:, 3]).T / (4 * hh * hh)
        f = f[4 * in_dim :]
        lin = f[: 2 * in_dim].reshape(in_dim, 2, -1)
        grad_v_OI = (lin[:, 0] - lin[:, 1]).T / (2 * hh)
        f = f[2 * in_dim :]
        return hess_OII, mixed_OI, (f[0] - 2 * f[1] + f[2]) / (4 * hh * hh), grad_v_OI, (f[3] - f[4]) / (2 * hh)

    coarse, fine = at_step(h), at_step(h / 2)
    return [(4 * b - a) / 3 for a, b in zip(coarse, fine, strict=True)]


_SMALL_NORM_POINTS = [("norm", n) for n in (0.0, 1e-20, 1e-15, 1e-13, 1e-10, 1e-6, 1e-3, 1.0)] + [
    ("T", t) for t in (19.9, 20.0, 20.1)
]


@pytest.mark.parametrize("point", _SMALL_NORM_POINTS, ids=[f"{k}={x:g}" for k, x in _SMALL_NORM_POINTS])
@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hyp_regression_poincare_pp_tangent_second_derivatives_at_small_norms(c, point):
    """Second derivatives of the tangent score along a ray, from ‖v‖ = 0 through ‖v‖ just above the
    1e-15 norm floor to T = 2√c‖v‖ across the log seam at 20. float64: the Hessian in v (all three AD
    modes), ∂²/∂c∂v, ∂²/∂c² and the first derivatives against differences of float64 values; float32
    against float64 on the same inputs. ``sinh(T)/‖v‖`` divided by the norm lost ``eps/‖v‖`` in the
    Hessian: float64 2e-6 at ‖v‖ = 1e-10 and 5e-3 at 1e-13, float32 0.2 at 1e-6, 6e2 at 1e-10 and
    ``inf`` (1/‖v‖³ overflowed) just above the floor."""
    kind, x = point
    in_dim = 4
    rng = np.random.default_rng(0)
    u_I = rng.normal(size=in_dim)
    u_I /= np.linalg.norm(u_I)
    z_PI = rng.normal(size=(3, in_dim))
    r_P1 = np.array([[0.3], [-0.7], [0.0]]) / np.sqrt(c)
    norm = x if kind == "norm" else x / (2 * np.sqrt(c))
    v_I = np.asarray(norm * u_I, np.float32).astype(np.float64)  # float32-representable, for both dtypes

    def derivatives(dtype):
        manifold = get_poincare(dtype)
        z, r = jnp.asarray(z_PI, dtype), jnp.asarray(r_P1, dtype)

        def s_O(v, cc):
            return manifold._compute_mlr_pp_tangent(v[None, :], z, r, cc)[0]

        v, cc = jnp.asarray(v_I, dtype), jnp.asarray(c, dtype)
        out = (
            jax.jacfwd(jax.jacrev(s_O))(v, cc),
            jax.jacfwd(jax.jacfwd(s_O))(v, cc),
            jax.jacrev(jax.jacrev(s_O))(v, cc),
            jax.jacfwd(jax.jacrev(s_O), argnums=1)(v, cc),
            jax.jacfwd(jax.jacrev(s_O, argnums=1), argnums=1)(v, cc),
            jax.jacrev(s_O)(v, cc),
            jax.jacrev(s_O, argnums=1)(v, cc),
        )
        return [np.asarray(a, np.float64) for a in out], s_O

    def err(a, ref):
        return float(np.max(np.abs(a - ref)) / max(1.0, np.max(np.abs(ref))))

    (h_fr, h_ff, h_rr, mixed, h_cc, g_v, g_c), s64_O = derivatives(jnp.float64)
    fd = _score_derivatives_by_differences(jax.jit(jax.vmap(s64_O)), v_I, c, h=2e-3)
    for name, a, ref in (
        ("H fwd-over-rev", h_fr, fd[0]),
        ("H fwd-over-fwd", h_ff, fd[0]),
        ("H rev-over-rev", h_rr, fd[0]),
        ("d2/dc dv", mixed, fd[1]),
        ("d2/dc2", h_cc, fd[2]),
    ):
        assert err(a, ref) < 1e-7, (name, err(a, ref))
    assert err(g_v, fd[3]) < 1e-9 and err(g_c, fd[4]) < 1e-9, (err(g_v, fd[3]), err(g_c, fd[4]))

    # float32 against float64 at the same inputs: rounding of the float32 evaluation only. Near T = 20
    # the argument's own rounding is amplified (≈ 4e-5 measured). ∂²/∂c² is nearly 0 here (with r fixed
    # the score at v = 0 does not depend on c) but sums terms of size c^{-5/2}, so its float32 error is
    # an absolute ≈ 2e-5 at c = 0.3 for every ‖v‖ ≤ 0.1, before and after the series fix.
    tol32 = 1e-5 if kind == "norm" else 1e-4
    (h_fr32, h_ff32, _, mixed32, h_cc32, _, _), _ = derivatives(jnp.float32)
    for name, a in (("H fwd-over-rev", h_fr32), ("H fwd-over-fwd", h_ff32)):
        assert np.isfinite(a).all() and err(a, h_fr) < tol32, (name, err(a, h_fr))
    assert err(mixed32, mixed) < tol32 and err(h_cc32, h_cc) < 1e-4, (err(mixed32, mixed), err(h_cc32, h_cc))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyp_regression_poincare_pp_tangent_scores_unchanged_below_the_seam(dtype, on_gpu):
    """Below the seam (T <= 20, |d| <= 20) the score is the v1.5.2 direct formula: bit for bit at
    c = 1, and within a few roundings at other c (measured: 1 ulp in ~35 % of the cells). Rows with
    0 < T < 1/4 take ``sinh(T)/‖v‖`` from its series in T² instead of the division (smooth second
    derivatives), which moves a few cells by up to 2 ulps at c = 1 (measured: ≤ 0.5 % of the cells).

    On a GPU the two separately jitted programs are fused and contracted differently, so "bit for bit" becomes
    2 eps times the largest score: the A100 gives 7.63e-6 in float32 at c = 1 (0.69 eps times the largest score,
    93.2; 1.6.0 gives the same value)."""
    from hyperbolix.utils.math_utils import MIN_NORM, asinh, cosh, floor_at, safe_norm, sinh
    from hyperbolix.utils.precision import MATMUL_PRECISION

    def v152_score(v, z, r, c):
        sqrt_c = jnp.sqrt(c)
        d_1P = 2 * sqrt_c * r.T
        z_norm_P1 = floor_at(safe_norm(z)[:, None], 1e-15)
        n_B1 = floor_at(safe_norm(v)[:, None], MIN_NORM)
        t_B1 = 2 * sqrt_c * n_B1
        dot_BP = jnp.einsum("bi,oi->bo", v, z / z_norm_P1, precision=MATMUL_PRECISION)
        arg_BP = (sinh(t_B1) / n_B1) * dot_BP * cosh(d_1P) - cosh(t_B1) * sinh(d_1P)
        return 2 * z_norm_P1.T * asinh(arg_BP) / sqrt_c

    manifold = get_poincare(dtype)
    for c in (1.0, 0.3):
        key_t, key_u, key_z, key_r = jax.random.split(jax.random.PRNGKey(7), 4)
        t_B1 = jax.random.uniform(key_t, (64, 1), dtype=jnp.float64, minval=0.0, maxval=10.0)
        v_BI = _tangent_rows(key_u, 64, 12, t_B1, c).astype(dtype).at[:2].set(0.0)
        z_PI = (jax.random.normal(key_z, (16, 12), dtype=jnp.float64) / 3).astype(dtype)
        r_P1 = (jax.random.uniform(key_r, (16, 1), dtype=jnp.float64, minval=-9.9, maxval=9.9) / np.sqrt(c)).astype(dtype)
        cc = jnp.asarray(c, dtype)
        new_BP = jax.jit(manifold._compute_mlr_pp_tangent)(v_BI, z_PI, r_P1, cc)
        old_BP = jax.jit(v152_score)(v_BI, z_PI, r_P1, cc)
        if c == 1.0 and on_gpu and dtype == jnp.float32:
            bound = 2 * float(jnp.finfo(dtype).eps) * float(jnp.max(jnp.abs(old_BP)))
            assert float(jnp.max(jnp.abs(new_BP - old_BP))) <= bound, jnp.max(jnp.abs(new_BP - old_BP))
        elif c == 1.0:
            assert jnp.array_equal(new_BP, old_BP), jnp.max(jnp.abs(new_BP - old_BP))
        else:
            assert jnp.allclose(new_BP, old_BP, rtol=4 * float(jnp.finfo(dtype).eps), atol=0.0), jnp.max(
                jnp.abs(new_BP - old_BP)
            )

        # The series rows, 1e-9 <= t < 1/8 (T < 1/4).
        t_B1 = 10 ** jax.random.uniform(key_t, (64, 1), dtype=jnp.float64, minval=-9.0, maxval=np.log10(0.125))
        v_BI = _tangent_rows(key_u, 64, 12, t_B1, c).astype(dtype)
        new_BP = jax.jit(manifold._compute_mlr_pp_tangent)(v_BI, z_PI, r_P1, cc)
        old_BP = jax.jit(v152_score)(v_BI, z_PI, r_P1, cc)
        ulps = 2 if c == 1.0 else 4
        assert jnp.allclose(new_BP, old_BP, rtol=ulps * float(jnp.finfo(dtype).eps), atol=0.0), jnp.max(
            jnp.abs(new_BP - old_BP) / jnp.abs(old_BP)
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyp_regression_poincare_pp_tangent_scores_match_v160_on_both_sides_of_the_seam(dtype, on_gpu):
    """The score reads ‖v‖ and ‖v‖² from one rescaled reduction (1.7) instead of `safe_norm` plus a
    separate pass over the floor rows (1.6.0, kept below as the reference). Under jit, wherever
    T = 2√c‖v‖ >= 1/4, across and far past the log seam (T up to 64, |d| up to 40), the scores equal
    1.6.0's bit for bit at c = 1 and within 2 ulp at other c (XLA associates the √c products
    differently; measured 1 ulp). Rows with T < 1/4 take sinh(T)/‖v‖ and cosh(T) from their series
    and move by at most 4 ulp.

    On a GPU the autotuner picks the two programs' fusion emitters per launch, so "bit for bit" becomes 2 eps
    times the largest score: the A100 gave 4.58e-5 in float32 at c = 1 in 2 of 4 launches (1.13 eps times the
    largest score, 340) and bit equality in the others. For the same reason the far rows at c = 0.3 are held to
    5 eps instead of 2 on a GPU: one A100 launch gave 3.30e-7 relative (2.77 eps) there."""
    from hyperbolix.manifolds.poincare import _mlr_pp_log_seam, _scaled_asinh, _scaled_sinh_cosh
    from hyperbolix.utils.math_utils import MIN_NORM, floor_at, safe_norm
    from hyperbolix.utils.precision import MATMUL_PRECISION

    def v160_score(v, z, r, c):
        seam = _mlr_pp_log_seam(v.dtype)
        sqrt_c = jnp.sqrt(c)
        sinh_d, cosh_d, m_d, e_d, em1_d = _scaled_sinh_cosh(2 * sqrt_c * r.T, seam)
        z_norm_P1 = floor_at(safe_norm(z)[:, None], 1e-15)
        n_raw_B1 = safe_norm(v)[:, None]
        n_B1 = floor_at(n_raw_B1, MIN_NORM)
        sinh_t, cosh_t, m_t, e_t, em1_t = _scaled_sinh_cosh(2 * sqrt_c * n_B1, seam)
        at_floor = n_raw_B1 < MIN_NORM
        ratio = jnp.where(at_floor, 2 * sqrt_c * jnp.ones_like(n_B1), sinh_t / jnp.where(at_floor, 1.0, n_B1))
        v_floor = jnp.where(at_floor, v, jnp.zeros_like(v))
        sq_floor = jnp.sum(v_floor * v_floor, axis=-1, keepdims=True)
        cosh_t = cosh_t + 2 * c * (sq_floor - jax.lax.stop_gradient(sq_floor))
        dot_BP = jnp.einsum("bi,oi->bo", v, z / z_norm_P1, precision=MATMUL_PRECISION)
        arg = ratio * dot_BP * cosh_d - cosh_t * sinh_d
        tiny = jnp.asarray(jnp.finfo(arg.dtype).tiny, dtype=arg.dtype)
        asinh_BP = _scaled_asinh(arg, m_t + m_d, e_t * e_d + tiny, em1_t * e_d + em1_d)
        return 2 * z_norm_P1.T * asinh_BP / sqrt_c

    manifold = get_poincare(dtype)
    eps = float(jnp.finfo(dtype).eps)
    for c in (1.0, 0.3):
        key_t, key_s, key_u, key_z, key_r = jax.random.split(jax.random.PRNGKey(17), 5)
        big_T = jax.random.uniform(key_t, (96, 1), dtype=jnp.float64, minval=0.25, maxval=64.0)
        small_T = 10 ** jax.random.uniform(key_s, (32, 1), dtype=jnp.float64, minval=-12.0, maxval=np.log10(0.25))
        t_B1 = jnp.concatenate([big_T, small_T]) / 2
        v_BI = _tangent_rows(key_u, 128, 24, t_B1, c).astype(dtype).at[-2:].set(0.0)
        z_PI = (jax.random.normal(key_z, (16, 24), dtype=jnp.float64) / 3).astype(dtype)
        r_P1 = (jax.random.uniform(key_r, (16, 1), dtype=jnp.float64, minval=-20.0, maxval=20.0) / np.sqrt(c)).astype(dtype)
        cc = jnp.asarray(c, dtype)
        new_BP = np.asarray(jax.jit(manifold._compute_mlr_pp_tangent)(v_BI, z_PI, r_P1, cc), np.float64)
        old_BP = np.asarray(jax.jit(v160_score)(v_BI, z_PI, r_P1, cc), np.float64)
        T_B = 2 * np.sqrt(c) * np.linalg.norm(np.asarray(v_BI, np.float64), axis=-1)
        far = T_B >= 0.26  # clear of the 1/4 switch by more than the norm's rounding
        if c == 1.0 and on_gpu and dtype == jnp.float32:
            bound = 2 * eps * np.max(np.abs(old_BP[far]))
            assert np.max(np.abs(new_BP[far] - old_BP[far])) <= bound, np.max(np.abs(new_BP[far] - old_BP[far]))
        elif c == 1.0:
            assert np.array_equal(new_BP[far], old_BP[far]), np.max(np.abs(new_BP[far] - old_BP[far]))
        else:
            far_rtol = 5 * eps if on_gpu and dtype == jnp.float32 else 2 * eps
            assert np.allclose(new_BP[far], old_BP[far], rtol=far_rtol, atol=0.0), np.max(
                np.abs(new_BP[far] - old_BP[far]) / np.abs(old_BP[far])
            )
        assert np.allclose(new_BP[~far], old_BP[~far], rtol=4 * eps, atol=0.0), np.max(
            np.abs(new_BP[~far] - old_BP[~far]) / np.abs(old_BP[~far])
        )


# --------------------------------------------------------------------------- #
# Ganea MLR in two GEMMs (B12)
# --------------------------------------------------------------------------- #


def _decimal_ganea_scores_and_grad(x_BD, k_PD, p_PD, c, w_P):
    """Ganea et al. 2018 Eq. 25 in 50-digit decimal, through the Möbius addition w = (-p) ⊕ x and
    a = ptransp_0(k, p) = (1 - c‖p‖²)·k, independent of the library's algebra. Returns the scores
    (B, P) and the gradient of sum_p w_p·score_p w.r.t. x by central differences (h = 1e-20)."""
    decimal.getcontext().prec = _DECIMAL_DIGITS
    cd = Dec(float(c))

    def dot(a, b):
        return sum(e * f for e, f in zip(a, b, strict=True))

    def score(x, k, p):
        cp = cd * dot(p, p)
        a = [(1 - cp) * e for e in k]
        u = [-e for e in p]
        uy, uu, yy = dot(u, x), dot(u, u), dot(x, x)
        den = 1 + 2 * cd * uy + cd * cd * uu * yy
        w = [((1 + 2 * cd * uy + cd * yy) * ue + (1 - cd * uu) * xe) / den for ue, xe in zip(u, x, strict=True)]
        a_norm = dot(a, a).sqrt()
        arg = 2 * cd.sqrt() * dot(w, a) / ((1 - cd * dot(w, w)) * a_norm)
        asinh = (abs(arg) + (arg * arg + 1).sqrt()).ln() * (1 if arg >= 0 else -1)
        return 2 / (1 - cp) * a_norm / cd.sqrt() * asinh

    def to_dec(arr):
        return [[Dec(float(e)) for e in row] for row in np.asarray(arr, np.float64)]

    X, K, P = to_dec(x_BD), to_dec(k_PD), to_dec(p_PD)
    W = [Dec(float(e)) for e in np.asarray(w_P, np.float64)]
    S = np.array([[float(score(x, k, p)) for k, p in zip(K, P, strict=True)] for x in X])
    h = Dec("1e-20")
    G = np.zeros(np.asarray(x_BD).shape)
    for b, x in enumerate(X):
        for d in range(len(x)):
            xp, xm = list(x), list(x)
            xp[d] += h
            xm[d] -= h
            diff = sum(wt * (score(xp, k, p) - score(xm, k, p)) for wt, k, p in zip(W, K, P, strict=True))
            G[b, d] = float(diff / (2 * h))
    return S, G


def _ball_point(a, direction, c=1.0):
    """A float32-representable ball point at scaled radius a along direction, as float64."""
    u = np.asarray(direction, np.float64)
    return np.asarray(np.tanh(a / 2) / np.sqrt(c) * u / np.linalg.norm(u), np.float32).astype(np.float64)


def _ganea_head_scores_and_grad(dtype, x_BD, k_PD, p_PD, w_P, c=1.0):
    layer = PoincareGaneaMLR(
        in_dim=k_PD.shape[1],
        out_dim=k_PD.shape[0],
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        input_space="manifold",
        c=1.0,
        dtype=get_poincare(dtype).dtype,
    )
    layer.kernel[...] = jnp.asarray(k_PD, dtype)
    layer.bias[...] = jnp.asarray(p_PD, dtype)
    x = jnp.asarray(x_BD, dtype)
    w = jnp.asarray(w_P, dtype)
    s = np.asarray(layer(x, c), np.float64)
    g = np.asarray(jax.grad(lambda xx: jnp.sum(layer(xx, c) * w))(x), np.float64)
    return s, g


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyp_regression_poincare_far_opposite_pair_matches_eq25(dtype):
    """x and the hyperplane base point p at scaled radius 7.5 on opposite sides (√c·d(x, p) = 15).

    The per-pair Möbius difference (-p) ⊕ x cannot pass the float32 ball's ceiling: v1.5.2's float32
    score was 1.6e-1 off and its input gradient had the wrong sign. The two-GEMM form: 1.7e-6 /
    1.4e-5 (float32), 2e-16 / 3e-15 (float64), relative to the largest entry.
    """
    rng = np.random.default_rng(0)
    e1 = np.eye(4)[0]
    x_BD = np.stack([_ball_point(7.5, e1)])
    p_PD = np.stack([_ball_point(7.5, -e1), _ball_point(1.0, rng.standard_normal(4))])
    k_PD = np.asarray(np.stack([e1 + 0.1 * rng.standard_normal(4), rng.standard_normal(4)]) * 0.3, np.float32)
    w_P = np.cos(np.arange(2))
    ref_S, ref_G = _decimal_ganea_scores_and_grad(x_BD, k_PD, p_PD, 1.0, w_P)

    s, g = _ganea_head_scores_and_grad(dtype, x_BD, k_PD, p_PD, w_P)

    assert np.all(np.sign(g) == np.sign(ref_G)), (g, ref_G)
    tol_s, tol_g = (1e-5, 1e-4) if dtype == jnp.float32 else (1e-13, 1e-12)
    assert np.max(np.abs(s - ref_S)) / np.max(np.abs(ref_S)) < tol_s
    assert np.max(np.abs(g - ref_G)) / np.max(np.abs(ref_G)) < tol_g


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hyp_regression_poincare_tiny_kernels_match_eq25(dtype):
    """1e-18-scale kernels with base points at scaled radius 2.8 (λ_p ≈ 16): scores and input
    gradients match Eq. 25.

    v1.5.2 floored ‖ptransp_0(k)‖ at 1e-15 and multiplied the floor back by λ_p: 31x too large in
    both dtypes. The normalization here has no floor.
    """
    rng = np.random.default_rng(1)
    x_BD = np.stack([_ball_point(a, rng.standard_normal(4)) for a in (0.5, 2.0, 4.0)])
    p_PD = np.stack([_ball_point(2.8, rng.standard_normal(4)) for _ in range(3)])
    k_PD = np.asarray(rng.standard_normal((3, 4)) * 1e-18, np.float32)
    w_P = np.cos(np.arange(3))
    ref_S, ref_G = _decimal_ganea_scores_and_grad(x_BD, k_PD, p_PD, 1.0, w_P)

    s, g = _ganea_head_scores_and_grad(dtype, x_BD, k_PD, p_PD, w_P)

    tol = 1e-6 if dtype == jnp.float32 else 1e-13
    assert np.max(np.abs(s - ref_S)) / np.max(np.abs(ref_S)) < tol
    assert np.max(np.abs(g - ref_G)) / np.max(np.abs(ref_G)) < tol
