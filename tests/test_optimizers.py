"""Tests for Riemannian optimizers.

This module tests the Riemannian SGD and Adam optimizers with:
1. Metadata detection and attachment
2. Simple convergence on Poincaré ball
3. Momentum transport verification
4. Mixed Euclidean/Riemannian parameters
5. Integration with nnx.Optimizer wrapper
6. Both expmap and retraction modes
"""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.nn import PoincareGaneaLinear, PoincareGaneaMLR
from hyperbolix.optim import (
    ManifoldParam,
    RAdamState,
    RSGDState,
    get_manifold_info,
    has_manifold_params,
    mark_manifold_param,
    riemannian_adam,
    riemannian_sgd,
)

poincare = Poincare(dtype=jnp.float64)
hyperboloid = Hyperboloid(dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Independent reference arithmetic
#
# Deliberately transcribed from the papers in NumPy rather than obtained from
# ``Poincare.egrad2rgrad`` / ``Poincare.tangent_inner``: replacing ``egrad2rgrad``
# with the identity (dropping the metric factor 1/λ², i.e. the entire curvature
# dependence of the gradient) used to pass all 27 items of this file, because the
# Poincaré Riemannian gradient is a positive rescale of the Euclidean one and both
# optimizers' success criteria are scale-insensitive.
# ---------------------------------------------------------------------------


def _lam(x, c: float) -> float:
    """Conformal factor λ_x = 2/(1 - c‖x‖²) (Ganea et al. 2018, Eq. 1)."""
    x_np = np.asarray(x, dtype=np.float64)
    return 2.0 / (1.0 - c * float(np.dot(x_np, x_np)))


def _rgrad(g, x, c: float) -> jnp.ndarray:
    """Riemannian gradient of the conformal Poincaré metric: rgrad = g/λ_x²."""
    return jnp.asarray(np.asarray(g, dtype=np.float64) / _lam(x, c) ** 2)


def _tangent_sqnorm(v, x, c: float) -> float:
    """⟨v, v⟩_x = λ_x²·‖v‖² — the Riemannian norm RAdam accumulates in its second moment."""
    v_np = np.asarray(v, dtype=np.float64)
    return _lam(x, c) ** 2 * float(np.dot(v_np, v_np))


def _minkowski(u, v) -> float:
    """⟨u, v⟩_L = -u₀v₀ + Σᵢ uᵢvᵢ — the hyperboloid's ambient (and tangent) metric."""
    u_np = np.asarray(u, dtype=np.float64)
    v_np = np.asarray(v, dtype=np.float64)
    return float(-u_np[0] * v_np[0] + np.dot(u_np[1:], v_np[1:]))


def _hyp_rgrad(g, x, c: float) -> jnp.ndarray:
    """Hyperboloid Riemannian gradient: flip the time sign, then Minkowski-project onto T_xH.

    ``g_L = (-g₀, g₁…)``; with ⟨x, x⟩_L = -1/c the orthogonal projection is
    ``g_L - (⟨x, g_L⟩_L / ⟨x, x⟩_L)·x = g_L + c·⟨x, g_L⟩_L·x`` (Nickel & Kiela 2018).
    """
    g_np = np.asarray(g, dtype=np.float64).copy()
    g_np[0] = -g_np[0]
    x_np = np.asarray(x, dtype=np.float64)
    return jnp.asarray(g_np + c * _minkowski(x_np, g_np) * x_np)


def test_mark_and_retrieve_metadata():
    """Test marking a parameter and retrieving metadata."""
    # Create a parameter and mark it
    param = mark_manifold_param(
        nnx.Param(jnp.array([0.1, 0.2])),
        manifold=poincare,
        c=1.0,
    )

    # Retrieve metadata
    manifold_info = get_manifold_info(param)
    assert manifold_info is not None
    manifold_instance, c = manifold_info
    assert manifold_instance is poincare
    assert c == 1.0


def test_unmarked_parameter():
    """Test that unmarked parameters return None."""
    param = nnx.Param(jnp.array([0.1, 0.2]))
    manifold_info = get_manifold_info(param)
    assert manifold_info is None


def test_has_manifold_params_bare_param():
    """A bare ManifoldParam is detected.

    Regression: ``nnx.Variable`` is a registered pytree node whose child is the
    raw array, so an unguarded ``tree_leaves`` unwraps the ManifoldParam into an
    ArrayImpl and the detection returns False for *every* input.
    """
    param = ManifoldParam(jnp.array([0.1, 0.2]), manifold=poincare, c=1.0)
    assert has_manifold_params(param)


def test_has_manifold_params_in_containers():
    """Detection works through plain dict/list containers."""
    param = ManifoldParam(jnp.array([0.1, 0.2]), manifold=poincare, c=1.0)
    assert has_manifold_params({"bias": param})
    assert has_manifold_params([nnx.Param(jnp.zeros(3)), param])


def test_has_manifold_params_on_model_state():
    """The documented usage — nnx.state(model, nnx.Param) — and the model itself."""
    layer = PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=poincare.dtype)

    assert has_manifold_params(nnx.state(layer, nnx.Param))
    assert has_manifold_params(layer)


def test_has_manifold_params_negative_cases():
    """No false positives on Euclidean params, raw arrays, or empty pytrees."""
    euclidean_layer = nnx.Linear(5, 3, rngs=nnx.Rngs(0))

    assert not has_manifold_params(nnx.state(euclidean_layer, nnx.Param))
    assert not has_manifold_params(nnx.Param(jnp.zeros(3)))
    assert not has_manifold_params({"kernel": jnp.zeros((5, 3))})
    assert not has_manifold_params({})


def test_learnable_curvature_tag_reads_the_current_value():
    """``get_manifold_info`` evaluates a LearnableCurvature tag to its current c (eagerly).

    Replaces the 1.5 test of a ``lambda`` curvature, which now raises ``TypeError``
    (``test_raw_callable_curvature_raises_type_error``).
    """
    curv = LearnableCurvature(init_c=2.0, param_dtype=jnp.float64)
    param = mark_manifold_param(nnx.Param(jnp.array([0.1, 0.2])), manifold=poincare, c=curv)
    _, c = cast(tuple, get_manifold_info(param))
    assert jnp.allclose(c, 2.0, rtol=0, atol=1e-12)
    curv.raw[...] = jnp.log(0.5)
    _, c = cast(tuple, get_manifold_info(param))
    assert jnp.allclose(c, 0.5, rtol=0, atol=1e-12)


def test_layer_bias_has_metadata():
    """Test that the PoincareGaneaLinear bias has manifold metadata: a Poincaré ball of the
    parameters' dtype, whatever the compute dtype."""
    layer = PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=poincare.dtype)

    # Check that bias has manifold metadata
    bias_info = get_manifold_info(layer.bias)
    assert bias_info is not None
    manifold_instance, c = bias_info
    assert isinstance(manifold_instance, Poincare)
    assert manifold_instance.dtype == jnp.float32 == layer.bias[...].dtype
    assert c == 1.0

    # Check that weight does NOT have manifold metadata
    weight_info = get_manifold_info(layer.kernel)
    assert weight_info is None


@pytest.mark.parametrize("layer_cls", [PoincareGaneaLinear, PoincareGaneaMLR])
@pytest.mark.parametrize("param_dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
def test_ganea_bias_tag_is_at_least_float32(layer_cls, param_dtype):
    """The Ganea bias tag is a Poincaré ball of ``param_dtype``, and of float32 when that is
    narrower: in 1.7 the tag was the user's (float32 by default) manifold, so a half-precision
    bias was updated in float32 and cast back. A tag of the storage dtype silently moved the
    Riemannian update to half precision. The steps must match a bias tagged float32 bit for bit."""
    layer = layer_cls(in_dim=5, out_dim=3, input_space="manifold", c=1.0, rngs=nnx.Rngs(0), param_dtype=param_dtype)
    expected = jnp.promote_types(param_dtype, jnp.float32)
    tag, _ = get_manifold_info(layer.bias)
    assert tag.dtype == expected
    assert layer.bias[...].dtype == jnp.dtype(param_dtype)

    # Same layer with the bias re-tagged by hand: the update must follow the tag's dtype
    reference = nnx.clone(layer)
    reference.bias = ManifoldParam(reference.bias[...], manifold=Poincare(dtype=expected), c=1.0)
    # bias away from the origin, so that the Riemannian terms of the update matter
    for m in (layer, reference):
        m.bias[...] = (0.5 * jax.random.uniform(jax.random.key(2), m.bias[...].shape, minval=-1.0, maxval=1.0)).astype(
            param_dtype
        )
    x = (0.3 * jax.random.normal(jax.random.key(1), (8, 5))).astype(param_dtype)

    def loss_fn(model):
        return jnp.sum(model(x, 1.0).astype(jnp.float32) ** 2)

    optimizers = [nnx.Optimizer(m, riemannian_adam(learning_rate=0.05), wrt=nnx.Param) for m in (layer, reference)]
    for _ in range(5):
        for m, opt in zip((layer, reference), optimizers, strict=True):
            opt.update(m, nnx.grad(loss_fn)(m))
    np.testing.assert_array_equal(
        np.asarray(layer.bias[...].astype(jnp.float32)), np.asarray(reference.bias[...].astype(jnp.float32))
    )
    assert layer.bias[...].dtype == jnp.dtype(param_dtype)


@pytest.mark.parametrize("use_expmap", [True, False])
def test_rsgd_single_step_equals_literal_riemannian_step(use_expmap):
    """One RSGD step equals ``move(-lr·g/λ_x², x)`` with λ transcribed independently.

    This is the file's only assertion that distinguishes a Riemannian step from a Euclidean
    one. Every other criterion here (loss decreased, point still in the ball, moments
    non-zero) survives ``egrad2rgrad → identity``, because on the Poincaré ball that
    mutation is a positive rescale of the descent direction — and for RAdam it is not even
    that, the step is *exactly* invariant to it.
    """
    c = 1.0
    lr = 0.1
    x0 = jnp.array([0.3, -0.4])
    g = jnp.array([0.7, 0.2])

    param = mark_manifold_param(nnx.Param(x0), manifold=poincare, c=c)
    tx = riemannian_sgd(learning_rate=lr, momentum=0.0, use_expmap=use_expmap)
    updates, _ = tx.update(g, tx.init(param), param)

    move = poincare.expmap if use_expmap else poincare.retraction
    expected = move(-lr * _rgrad(g, x0, c), x0, c)
    assert jnp.allclose(x0 + updates, expected, rtol=0, atol=1e-12)

    # And the mutation this pins is not a no-op: the Euclidean step is far away.
    euclidean_step = move(-lr * g, x0, c)
    assert not jnp.allclose(expected, euclidean_step, atol=1e-3)


def test_rsgd_flat_limit_is_optax_sgd_at_a_quarter_of_the_learning_rate():
    """As c → 0 one RSGD step collapses onto ``optax.sgd(lr/4)``.

    The Poincaré metric is λ_x²·g_E with λ_x = 2/(1 - c‖x‖²), so its flat limit is 4·g_E,
    **not** g_E: the Riemannian step tends to ``x - (lr/4)·g`` — exactly a quarter of the
    Euclidean step, and ``x ⊕ v → x + v``.  The ¼ is the discriminating part.  Dropping
    ``egrad2rgrad`` would land on ``optax.sgd(lr)``, which the second assertion rejects,
    and the reference here is optax's own implementation rather than a rewrite of the
    library's update rule.
    """
    c = 1e-10  # 1/λ² deviates from ¼ by O(c‖x‖²) ≈ 3e-11 here, well inside the atol
    lr = 0.1
    x0 = jnp.array([0.3, -0.4])
    g = jnp.array([0.7, 0.2])

    param = mark_manifold_param(nnx.Param(x0), manifold=poincare, c=c)
    tx = riemannian_sgd(learning_rate=lr, momentum=0.0)
    updates, _ = tx.update(g, tx.init(param), param)

    flat = optax.sgd(lr / 4.0)
    flat_update, _ = flat.update(g, flat.init(x0), x0)
    assert jnp.allclose(updates, flat_update, rtol=0, atol=1e-11)

    unscaled = optax.sgd(lr)
    unscaled_update, _ = unscaled.update(g, unscaled.init(x0), x0)
    assert not jnp.allclose(updates, unscaled_update, rtol=0, atol=1e-3)


def test_retraction_is_a_first_order_approximation_of_the_expmap():
    """``use_expmap=False`` disagrees at a large step and its error decays as O(lr²).

    ``use_expmap`` is parametrized all over this file but never *compared*: both branches
    move the point somewhere sensible, so a retraction that silently ran the expmap (or
    vice versa) passed everywhere.  A retraction is by definition a first-order agreement
    with the exponential map, so the discriminating statement is the *rate*: halving the
    step must quarter the gap.  A Richardson ratio near 4 rules out both "the two branches
    are the same function" (ratio undefined / gap ≡ 0) and "the retraction is not even
    first-order correct" (ratio near 2).
    """
    c = 1.0
    x0 = jnp.array([0.3, -0.4])
    g = jnp.array([0.7, 0.2])

    def endpoint(lr, use_expmap):
        param = mark_manifold_param(nnx.Param(x0), manifold=poincare, c=c)
        tx = riemannian_sgd(learning_rate=lr, momentum=0.0, use_expmap=use_expmap)
        updates, _ = tx.update(g, tx.init(param), param)
        return x0 + updates

    def gap(lr):
        return float(jnp.linalg.norm(endpoint(lr, True) - endpoint(lr, False)))

    # Large step: the two moves are genuinely different points, not a relabelled branch.
    assert gap(2.0) > 1e-2

    # Small step: second-order convergence. Both decades are checked so a single lucky
    # pair cannot carry the assertion.
    for lr in (1e-2, 1e-3):
        assert 3.9 < gap(lr) / gap(lr / 2.0) < 4.1


@pytest.mark.parametrize("use_expmap", [True, False])
def test_rsgd_convergence_to_target(use_expmap):
    """Test RSGD can move a point toward a target on Poincaré ball."""
    # Target point on Poincaré ball
    target = jnp.array([0.3, 0.4])
    c = 1.0

    # Starting point
    x_init = jnp.array([0.1, 0.1])

    # Create a parameter and mark it as manifold
    param = mark_manifold_param(
        nnx.Param(x_init),
        manifold=poincare,
        c=c,
    )

    # Create optimizer
    tx = riemannian_sgd(learning_rate=0.1, momentum=0.0, use_expmap=use_expmap)
    opt_state = tx.init(param)

    # Loss: distance to target
    def loss_fn(x):
        return poincare.dist(x, target, c) ** 2

    # Run optimization steps
    initial_loss = loss_fn(param[...])
    for _ in range(50):
        # Compute gradient
        grad = jax.grad(loss_fn)(param[...])

        # Apply update
        updates, opt_state = tx.update(grad, opt_state, param)
        param[...] = param[...] + updates  # type: ignore[operator]

    # Check that loss decreased
    final_loss = loss_fn(param[...])
    assert final_loss < initial_loss * 0.1, f"Loss did not decrease sufficiently: {initial_loss} -> {final_loss}"

    # Check that point is still on manifold
    assert poincare.is_in_manifold(param[...], c)


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_rsgd_momentum_transport(momentum):
    """Two RSGD steps reproduce a hand-computed, parallel-transported momentum buffer.

    Both parametrizations now assert. The old body ran ten steps and then executed *zero*
    assertions at ``momentum=0.0``; at ``0.9`` it only checked ``‖m‖ > 0``, which Poincaré
    ``ptransp`` (a positive rescale ``v ↦ (2/λ_y)·v``) cannot violate — deleting the transport
    call entirely passed.
    """
    target = jnp.array([0.3, 0.4])
    c = 1.0
    lr = 0.1
    x0 = jnp.array([0.1, 0.1])

    param = mark_manifold_param(nnx.Param(x0), manifold=poincare, c=c)
    tx = riemannian_sgd(learning_rate=lr, momentum=momentum, use_expmap=True)
    opt_state = tx.init(param)

    def loss_fn(x):
        return poincare.dist(x, target, c) ** 2

    for _ in range(2):
        grad = jax.grad(loss_fn)(param[...])
        updates, opt_state = tx.update(grad, opt_state, param)
        param[...] = param[...] + updates  # type: ignore[operator]

    # Two-step reference. riemannian_sgd only transports the buffer when momentum > 0
    # (_riemannian_sgd.py:117), so at momentum = 0 the stored buffer is the raw second-step
    # Riemannian gradient — an exact equality, not a "should be non-zero".
    def transport(m, x_from, x_to):
        return poincare.ptransp(m, x_from, x_to, c) if momentum > 0.0 else m

    m1 = _rgrad(jax.grad(loss_fn)(x0), x0, c)
    x1 = poincare.expmap(-lr * m1, x0, c)
    m2 = momentum * transport(m1, x0, x1) + _rgrad(jax.grad(loss_fn)(x1), x1, c)
    x2 = poincare.expmap(-lr * m2, x1, c)

    assert jnp.allclose(param[...], x2, rtol=0, atol=1e-12)
    state = cast(RSGDState, opt_state)
    assert jnp.allclose(state.momentum, transport(m2, x1, x2), rtol=0, atol=1e-12)


def test_rsgd_mixed_parameters():
    """Each leaf of a mixed model takes its own exactly-predicted step.

    The old assertions were ``not allclose(param, initial)`` — satisfied by any non-zero
    garbage update, including applying the raw Euclidean gradient to the manifold leaf.
    """
    c = 1.0
    lr = 0.1

    class MixedModel(nnx.Module):
        def __init__(self, rngs):
            self.euclidean = nnx.Param(jnp.array([1.0, 2.0]))
            self.manifold = mark_manifold_param(
                nnx.Param(jnp.array([0.1, 0.1])),
                manifold=poincare,
                c=c,
            )

    model = MixedModel(rngs=nnx.Rngs(0))
    tx = riemannian_sgd(learning_rate=lr, momentum=0.0, use_expmap=True)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    def loss_fn(m):
        return jnp.sum(m.euclidean[...] ** 2) + jnp.sum(m.manifold[...] ** 2)

    initial_euclidean = model.euclidean[...].copy()
    initial_manifold = model.manifold[...].copy()

    _, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)

    # Euclidean leaf: plain SGD on ∂(Σx²)/∂x = 2x, no momentum ⇒ x ← x - lr·2x.
    assert jnp.allclose(model.euclidean[...], initial_euclidean - lr * 2.0 * initial_euclidean, rtol=0, atol=1e-12)

    # Manifold leaf: expmap of the *Riemannian* gradient, λ transcribed independently.
    g_manifold = 2.0 * initial_manifold
    expected = poincare.expmap(-lr * _rgrad(g_manifold, initial_manifold, c), initial_manifold, c)
    assert jnp.allclose(model.manifold[...], expected, rtol=0, atol=1e-12)
    assert not jnp.allclose(expected, poincare.expmap(-lr * g_manifold, initial_manifold, c), atol=1e-3)


@pytest.mark.parametrize("use_expmap", [True, False])
def test_radam_convergence_to_target(use_expmap):
    """Test RAdam can move a point toward a target on Poincaré ball."""
    target = jnp.array([0.3, 0.4])
    c = 1.0
    x_init = jnp.array([0.1, 0.1])

    param = mark_manifold_param(
        nnx.Param(x_init),
        manifold=poincare,
        c=c,
    )

    tx = riemannian_adam(learning_rate=0.1, use_expmap=use_expmap)
    opt_state = tx.init(param)

    def loss_fn(x):
        return poincare.dist(x, target, c) ** 2

    initial_loss = loss_fn(param[...])
    for _ in range(50):
        grad = jax.grad(loss_fn)(param[...])
        updates, opt_state = tx.update(grad, opt_state, param)
        param[...] = param[...] + updates  # type: ignore[operator]

    final_loss = loss_fn(param[...])
    assert final_loss < initial_loss * 0.1, f"Loss did not decrease sufficiently: {initial_loss} -> {final_loss}"
    assert poincare.is_in_manifold(param[...], c)


def test_radam_moment_transport():
    """Two RAdam steps reproduce hand-computed, parallel-transported moment buffers.

    The old body asserted ``‖m1‖ > 0`` and ``‖m2‖ > 0``, which removing the ``ptransp(m1, …)``
    call cannot violate — ``m1`` stays non-zero either way. Here the full recursion is written
    out: ``m1`` is transported to the new point after each step, ``m2`` accumulates the
    *Riemannian* inner product ⟨rgrad, rgrad⟩_x (a scalar broadcast, not elementwise g²) and is
    not transported.
    """
    target = jnp.array([0.3, 0.4])
    c = 1.0
    lr = 0.1
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    x0 = jnp.array([0.1, 0.1])

    param = mark_manifold_param(nnx.Param(x0), manifold=poincare, c=c)
    tx = riemannian_adam(learning_rate=lr, beta1=beta1, beta2=beta2, eps=eps, use_expmap=True)
    opt_state = tx.init(param)

    def loss_fn(x):
        return poincare.dist(x, target, c) ** 2

    for _ in range(2):
        grad = jax.grad(loss_fn)(param[...])
        updates, opt_state = tx.update(grad, opt_state, param)
        param[...] = param[...] + updates  # type: ignore[operator]

    # Two-step reference (Bécigneul & Ganea 2018 / _riemannian_adam.py's documented recursion).
    x, m1, m2 = x0, jnp.zeros(2), jnp.zeros(2)
    for step in (1, 2):
        rgrad = _rgrad(jax.grad(loss_fn)(x), x, c)
        m1 = beta1 * m1 + (1 - beta1) * rgrad
        m2 = beta2 * m2 + (1 - beta2) * _tangent_sqnorm(rgrad, x, c)
        m1_hat = m1 / (1 - beta1**step)
        m2_hat = m2 / (1 - beta2**step)
        x_new = poincare.expmap(-lr * m1_hat / (jnp.sqrt(m2_hat) + eps), x, c)
        m1 = poincare.ptransp(m1, x, x_new, c)  # m1 is transported, m2 is not
        x = x_new

    state = cast(RAdamState, opt_state)
    assert jnp.allclose(param[...], x, rtol=0, atol=1e-12)
    assert jnp.allclose(state.m1, m1, rtol=0, atol=1e-12)
    assert jnp.allclose(state.m2, m2, rtol=0, atol=1e-12)
    assert state.count == 2


def test_radam_mixed_parameters():
    """Each leaf takes its own exactly-predicted step: optax.adam for Euclidean, the
    Riemannian recursion for the manifold leaf.

    The Euclidean oracle is an independent implementation (``optax.adam``), not a rewrite of
    ``euclidean_leaf_fn``; the old assertions were only ``not allclose(param, initial)``.
    """
    c = 1.0
    lr = 0.01
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    class MixedModel(nnx.Module):
        def __init__(self, rngs):
            self.euclidean = nnx.Param(jnp.array([1.0, 2.0]))
            self.manifold = mark_manifold_param(
                nnx.Param(jnp.array([0.1, 0.1])),
                manifold=poincare,
                c=c,
            )

    model = MixedModel(rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, riemannian_adam(learning_rate=lr), wrt=nnx.Param)

    def loss_fn(m):
        return jnp.sum(m.euclidean[...] ** 2) + jnp.sum(m.manifold[...] ** 2)

    initial_euclidean = model.euclidean[...].copy()
    initial_manifold = model.manifold[...].copy()

    _, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)

    # Euclidean leaf must bit-match a plain optax.adam step on the same gradient.
    adam = optax.adam(lr)
    g_euclidean = 2.0 * initial_euclidean
    adam_update, _ = adam.update(g_euclidean, adam.init(initial_euclidean), initial_euclidean)
    assert jnp.allclose(model.euclidean[...], initial_euclidean + adam_update, rtol=0, atol=1e-12)

    # Manifold leaf: first RAdam step, bias corrections cancel to m1_hat = rgrad and
    # m2_hat = ⟨rgrad, rgrad⟩_x, so the step is expmap(-lr·rgrad/(√⟨rgrad,rgrad⟩_x + eps)).
    g_manifold = 2.0 * initial_manifold
    rgrad = _rgrad(g_manifold, initial_manifold, c)
    m1_hat = (1 - beta1) * rgrad / (1 - beta1)
    m2_hat = (1 - beta2) * _tangent_sqnorm(rgrad, initial_manifold, c) / (1 - beta2)
    expected = poincare.expmap(-lr * m1_hat / (jnp.sqrt(m2_hat) + eps), initial_manifold, c)
    assert jnp.allclose(model.manifold[...], expected, rtol=0, atol=1e-12)


def test_hyplinear_poincare_with_rsgd():
    """Test PoincareGaneaLinear with RSGD via nnx.Optimizer."""
    # Create layer
    layer = PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=poincare.dtype)

    # Create optimizer (smaller LR for stability with scaled weight init)
    tx = riemannian_sgd(learning_rate=0.001, momentum=0.9)
    optimizer = nnx.Optimizer(layer, tx, wrt=nnx.Param)

    # Dummy input and loss. Scale down so features stay well inside the
    # Poincaré ball: an unscaled normal pushes the layer output onto the
    # boundary (‖y‖→1/√c), where ``proj`` clamps and the gradient vanishes,
    # leaving the loss frozen and the test passing or failing on init luck.
    x = jax.random.normal(jax.random.key(1), (8, 5)) * 0.1

    def loss_fn(model):
        y = model(x, c=1.0)
        return jnp.sum(y**2)

    # Initial loss
    initial_loss = loss_fn(layer)

    # Training steps
    for _ in range(100):
        _, grads = nnx.value_and_grad(loss_fn)(layer)
        optimizer.update(layer, grads)

    # Check loss decreased
    final_loss = loss_fn(layer)
    assert final_loss < initial_loss

    # Check bias is still on manifold
    assert poincare.is_in_manifold(layer.bias[...], 1.0)


def test_hyplinear_poincare_with_radam():
    """Test PoincareGaneaLinear with RAdam via nnx.Optimizer."""
    layer = PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=poincare.dtype)

    # Smaller LR for stability with scaled weight init
    tx = riemannian_adam(learning_rate=0.001)
    optimizer = nnx.Optimizer(layer, tx, wrt=nnx.Param)

    x = jax.random.normal(jax.random.key(1), (8, 5))

    def loss_fn(model):
        y = model(x, c=1.0)
        return jnp.sum(y**2)

    initial_loss = loss_fn(layer)

    # Training steps
    for _ in range(100):
        _, grads = nnx.value_and_grad(loss_fn)(layer)
        optimizer.update(layer, grads)

    final_loss = loss_fn(layer)
    assert final_loss < initial_loss
    assert poincare.is_in_manifold(layer.bias[...], 1.0)


def test_jit_compilation():
    """Five jitted train steps land on the same parameters as five eager ones.

    ``assert isfinite(loss)`` (the old body) passes for an optimizer that returns zeros;
    ``nnx.jit`` is semantics-preserving, so without an eager arm the test only re-ran the
    eager path.
    """
    x = jax.random.normal(jax.random.key(1), (8, 5))

    def _build():
        layer = PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=poincare.dtype)
        return layer, nnx.Optimizer(layer, riemannian_sgd(learning_rate=0.01), wrt=nnx.Param)

    def loss_fn(m):
        return jnp.sum(m(x, c=1.0) ** 2)

    def step(model, opt):
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        opt.update(model, grads)
        return loss

    layer_jit, opt_jit = _build()
    layer_eager, opt_eager = _build()
    jit_step = nnx.jit(step)

    for _ in range(5):
        loss = jit_step(layer_jit, opt_jit)
        step(layer_eager, opt_eager)

    assert jnp.isfinite(loss)
    assert jnp.allclose(layer_jit.kernel[...], layer_eager.kernel[...], rtol=0, atol=1e-10)
    assert jnp.allclose(layer_jit.bias[...], layer_eager.bias[...], rtol=0, atol=1e-10)


def test_params_required_error():
    """Test that optimizers raise error when params not provided."""
    param = mark_manifold_param(
        nnx.Param(jnp.array([0.1, 0.2])),
        manifold=poincare,
        c=1.0,
    )

    tx = riemannian_sgd(learning_rate=0.1)
    opt_state = tx.init(param)

    grad = jnp.array([0.1, 0.1])

    # Should raise error when params=None
    with pytest.raises(ValueError, match="requires params"):
        tx.update(grad, opt_state, params=None)


def test_no_nan_over_many_updates_near_boundary():
    """100 updates starting at ‖x‖ ≈ 0.7 stay finite and drive the loss down monotonically.

    Renamed from ``test_parameter_stays_on_manifold``: ``_expmap`` is documented as landing
    strictly inside the ball (‖second_term‖ = |tanh(·)|/√c < 1/√c) and ``_retraction`` ends in
    ``_proj``, so ``is_in_manifold`` after a move is true by construction for *any* direction
    and can only fire on NaN. That NaN guard near the boundary is the real content; the
    monotone loss is what makes the direction itself checkable.
    """
    c = 1.0
    param = mark_manifold_param(
        nnx.Param(jnp.array([0.5, 0.5])),  # Start closer to boundary
        manifold=poincare,
        c=c,
    )

    tx = riemannian_sgd(learning_rate=0.1, use_expmap=True)
    opt_state = tx.init(param)

    target = jnp.array([0.7, 0.7])

    def loss_fn(x):
        return poincare.dist(x, target, c) ** 2

    losses = [float(loss_fn(param[...]))]
    for _ in range(100):
        grad = jax.grad(loss_fn)(param[...])
        updates, opt_state = tx.update(grad, opt_state, param)
        param[...] = param[...] + updates  # type: ignore[operator]

        assert jnp.all(jnp.isfinite(param[...])), f"Parameter went non-finite: {param[...]}"
        assert poincare.is_in_manifold(param[...], c), f"Parameter left manifold: {param[...]}"
        losses.append(float(loss_fn(param[...])))

    # Strictly monotone over the first 20 steps; past that the loss is at the float64 noise
    # floor (the step contracts the geodesic distance by a constant factor each iteration).
    assert all(losses[i + 1] < losses[i] for i in range(20)), f"Loss not monotone: {losses[:21]}"
    assert losses[-1] < 1e-9 * losses[0], f"Loss did not converge: {losses[0]} -> {losses[-1]}"


def test_zero_gradient():
    """Test optimizer handles zero gradients gracefully."""
    param = mark_manifold_param(
        nnx.Param(jnp.array([0.1, 0.2])),
        manifold=poincare,
        c=1.0,
    )

    tx = riemannian_sgd(learning_rate=0.1)
    opt_state = tx.init(param)

    # Zero gradient
    grad = jnp.zeros_like(param[...])
    updates, opt_state = tx.update(grad, opt_state, param)

    # Parameter should not change
    new_value = param[...] + updates  # type: ignore[operator]
    assert jnp.allclose(new_value, param[...])


# ---------------------------------------------------------------------------
# Regression guards: manifold dispatch through nnx.Optimizer
#
# Flax's nnx.Optimizer (>= 0.12.5) strips Variables to raw arrays before the
# optax update, so isinstance(leaf, ManifoldParam) inside update_fn can never
# fire on that path. The metadata is now captured by init_fn instead. These
# tests pin the behaviors that the old in-update dispatch silently broke.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("make_tx", [lambda: riemannian_adam(0.1), lambda: riemannian_sgd(0.1, momentum=0.9)])
def test_nnx_optimizer_boundary_point_stays_on_manifold(make_tx):
    """A near-boundary point must take a Riemannian step through nnx.Optimizer.

    Regression guard: the old in-update isinstance dispatch never fired through
    nnx.Optimizer, so EVERY parameter silently took a Euclidean step — this
    exact setup sent ||x|| = 0.9 to ||x|| = 1.4, off the manifold, with no error.
    """
    c = 1.0

    class BoundaryModel(nnx.Module):
        def __init__(self):
            self.x = mark_manifold_param(
                nnx.Param(jnp.array([0.9, 0.0])),
                manifold=poincare,
                c=c,
            )

    model = BoundaryModel()
    optimizer = nnx.Optimizer(model, make_tx(), wrt=nnx.Param)
    target = jnp.array([0.0, 0.5])

    def loss_fn(m):
        return poincare.dist(m.x[...], target, c) ** 2

    grads = nnx.grad(loss_fn)(model)
    optimizer.update(model, grads)

    assert jnp.linalg.norm(model.x[...]) < 1.0, f"Point left the ball: {model.x[...]}"
    assert poincare.is_in_manifold(model.x[...], c)


def test_nnx_optimizer_embedding_table():
    """(N, dim) manifold leaves work through nnx.Optimizer and stay on the ball.

    Regression guard: the manifold branch was single-point only — multi-point
    embedding tables crashed in egrad2rgrad with a matmul shape error.
    """
    c = 1.0

    class EmbModel(nnx.Module):
        def __init__(self):
            init = jax.random.normal(jax.random.key(0), (8, 4)) * 0.2
            init = jax.vmap(poincare.proj, in_axes=(0, None))(init, c)
            self.emb = mark_manifold_param(nnx.Param(init), manifold=poincare, c=c)
            self.head = nnx.Param(jnp.ones((4,)))  # mixed Euclidean param

    model = EmbModel()
    optimizer = nnx.Optimizer(model, riemannian_adam(learning_rate=0.05), wrt=nnx.Param)
    target = jnp.zeros(4).at[0].set(0.6)

    def loss_fn(m):
        dists = jax.vmap(poincare.dist, in_axes=(0, None, None))(m.emb[...], target, c)
        return jnp.sum(dists**2) + jnp.sum((m.head[...] - 2.0) ** 2)

    initial_loss = loss_fn(model)
    initial_head = model.head[...].copy()
    for _ in range(30):
        grads = nnx.grad(loss_fn)(model)
        optimizer.update(model, grads)

    assert loss_fn(model) < 0.2 * initial_loss
    assert not jnp.allclose(model.head[...], initial_head)  # Euclidean branch also updates
    on_ball = jax.vmap(lambda row: poincare.is_in_manifold(row, c))(model.emb[...])
    assert jnp.all(on_ball)


def test_raw_array_init_raises_instead_of_silent_euclidean():
    """Initializing with raw arrays (no Variable metadata) must fail loudly at
    update time rather than silently applying Euclidean updates to everything."""
    tx = riemannian_adam(learning_rate=0.1)
    raw = jnp.array([0.1, 0.2])
    opt_state = tx.init(raw)

    with pytest.raises(ValueError, match="no Variable metadata"):
        tx.update(raw * 0.1, opt_state, raw)


# ---------------------------------------------------------------------------
# Euclidean fallback: a model with no ManifoldParam must be plain optax
# ---------------------------------------------------------------------------


class _EuclideanOnlyModel(nnx.Module):
    """Two ordinary ``nnx.Param`` leaves — no ManifoldParam anywhere in the tree."""

    def __init__(self):
        self.a = nnx.Param(jnp.array([1.0, -2.0, 0.5]))
        self.b = nnx.Param(jnp.array([[0.3, 0.7], [-1.1, 0.2]]))


def _euclidean_loss(model):
    """Non-quadratic so the gradient changes every step (a constant gradient would let a
    frozen moment buffer masquerade as a correct one)."""
    return jnp.sum(jnp.sin(model.a[...]) ** 2) + jnp.sum(model.b[...] ** 3)


@pytest.mark.parametrize(
    "make_riemannian,make_optax,atol",
    [
        (lambda: riemannian_sgd(0.05, momentum=0.9), lambda: optax.sgd(0.05, momentum=0.9), 0.0),
        (lambda: riemannian_adam(0.05), lambda: optax.adam(0.05), 1e-14),
    ],
    ids=["sgd", "adam"],
)
def test_pure_euclidean_model_tracks_optax_step_by_step(make_riemannian, make_optax, atol):
    """With no manifold leaf, five steps of the Riemannian optimizer equal five optax steps.

    ``atol=0`` for SGD: ``momentum·m + g`` then ``-lr·m`` is bit-identical to optax's
    ``trace`` + ``scale(-lr)``.  Adam is compared at ~2 ulp instead of bit-for-bit because
    the two implementations apply the ``-lr`` factor at different points of the same
    expression (``(-lr·m̂)/(√v̂+ε)`` here, ``(m̂/(√v̂+ε))·(-lr)`` in optax), which IEEE
    does not guarantee to round identically.

    This is the only test that exercises the ``euclidean_leaf_fn`` path end-to-end over
    several steps; the mixed-parameter tests check one step of it against optax but cannot
    see moment-buffer drift.
    """
    model_r = _EuclideanOnlyModel()
    model_o = _EuclideanOnlyModel()
    opt_r = nnx.Optimizer(model_r, make_riemannian(), wrt=nnx.Param)
    opt_o = nnx.Optimizer(model_o, make_optax(), wrt=nnx.Param)

    for step in range(5):
        opt_r.update(model_r, nnx.grad(_euclidean_loss)(model_r))
        opt_o.update(model_o, nnx.grad(_euclidean_loss)(model_o))
        for name in ("a", "b"):
            got = getattr(model_r, name)[...]
            want = getattr(model_o, name)[...]
            if atol == 0.0:
                assert jnp.array_equal(got, want), f"step {step}, leaf {name}"
            else:
                assert jnp.allclose(got, want, rtol=0, atol=atol), f"step {step}, leaf {name}"

    # Non-vacuousness: the parameters actually moved a long way from their init.
    assert not jnp.allclose(model_r.a[...], _EuclideanOnlyModel().a[...], atol=1e-3)


# ---------------------------------------------------------------------------
# Learning-rate schedules and callable (learnable) curvature
# ---------------------------------------------------------------------------


def test_lr_schedule_changes_the_step_size_each_update():
    """A schedule is re-read on every update and scales both the Euclidean and the
    manifold branch.

    Both branches are checked against the *same* explicit lr table: a schedule resolved
    once at construction, or resolved only for Euclidean leaves, produces a constant step
    on one of them.

    The schedule is evaluated at the PRE-increment count, matching optax's
    ``scale_by_schedule.update_fn`` (``step_size_fn(state.count)``, then increment): the
    first update uses ``schedule(0)``, the k-th update uses ``schedule(k - 1)``.
    """
    c = 1.0
    lr_table = jnp.array([10.0, 1.0, 0.5, 0.25, 0.125])

    def schedule(count):
        return lr_table[jnp.clip(count, 0, lr_table.shape[0] - 1)]

    class SchedModel(nnx.Module):
        def __init__(self):
            self.euclidean = nnx.Param(jnp.array([1.0, 2.0]))
            self.manifold = mark_manifold_param(
                nnx.Param(jnp.array([0.1, -0.05])),
                manifold=poincare,
                c=c,
            )

    model = SchedModel()
    optimizer = nnx.Optimizer(model, riemannian_sgd(learning_rate=schedule, momentum=0.0), wrt=nnx.Param)
    g_euclidean = jnp.array([1.0, -1.0])
    g_manifold = jnp.array([0.4, 0.3])
    grads = nnx.State({"euclidean": nnx.Param(g_euclidean), "manifold": nnx.Param(g_manifold)})

    euclidean_steps = []
    for step in range(1, 4):
        x_prev = model.manifold[...].copy()
        e_prev = model.euclidean[...].copy()
        optimizer.update(model, grads)

        lr = float(lr_table[step - 1])  # optax scale_by_schedule timing: schedule(count) pre-increment.
        assert jnp.allclose(model.euclidean[...], e_prev - lr * g_euclidean, rtol=0, atol=1e-12)
        expected = poincare.expmap(-lr * _rgrad(g_manifold, x_prev, c), x_prev, c)
        assert jnp.allclose(model.manifold[...], expected, rtol=0, atol=1e-12)
        euclidean_steps.append(float(jnp.linalg.norm(model.euclidean[...] - e_prev)))

    # The step size genuinely varied — a constant learning rate would give three equal norms.
    assert euclidean_steps[0] > euclidean_steps[1] > euclidean_steps[2]


def test_learnable_curvature_is_reevaluated_on_every_update():
    """Changing a LearnableCurvature between two updates changes the step.

    ``ManifoldParam`` keeps the curvature module, and the optimizer evaluates it from the
    parameter tree at every update; a version that resolved it once at ``init`` would keep
    taking c = 1.0 steps after the switch, which the final assertion rejects. The curvature
    gets a zero gradient, so this optimizer leaves it where it was set.
    """
    lr = 0.1
    x0 = jnp.array([0.3, -0.4])
    g = jnp.array([0.7, 0.2])
    curv = LearnableCurvature(init_c=1.0, param_dtype=jnp.float64)
    params = {"point": mark_manifold_param(nnx.Param(x0), manifold=poincare, c=curv), "curv": curv.raw}
    grads = {"point": g, "curv": jnp.zeros(())}
    tx = riemannian_sgd(learning_rate=lr, momentum=0.0)
    state = tx.init(params)

    updates, state = tx.update(grads, state, params)
    x1 = x0 + updates["point"]
    assert jnp.allclose(x1, poincare.expmap(-lr * _rgrad(g, x0, 1.0), x0, 1.0), rtol=0, atol=1e-12)

    curv.raw[...] = jnp.log(0.2)
    params["point"][...] = x1
    updates, state = tx.update(grads, state, params)
    x2 = x1 + updates["point"]
    assert jnp.allclose(x2, poincare.expmap(-lr * _rgrad(g, x1, 0.2), x1, 0.2), rtol=0, atol=1e-12)
    assert not jnp.allclose(x2, poincare.expmap(-lr * _rgrad(g, x1, 1.0), x1, 1.0), atol=1e-4)


# ---------------------------------------------------------------------------
# Guard rails on malformed parameter trees
# ---------------------------------------------------------------------------


def test_scalar_manifold_param_raises():
    """A 0-d ManifoldParam is not a manifold point and must be rejected, not vmapped."""
    param = mark_manifold_param(nnx.Param(jnp.array(0.3)), manifold=poincare, c=1.0)
    tx = riemannian_sgd(learning_rate=0.1)
    opt_state = tx.init(param)

    with pytest.raises(ValueError, match="at least one dimension"):
        tx.update(jnp.array(0.1), opt_state, param)


def test_leaf_count_mismatch_raises():
    """Reusing one optimizer instance across two differently-shaped models must raise.

    The metadata captured at ``init`` is positional, so a tree with a different number of
    leaves would silently mis-assign manifolds to parameters.
    """
    tx = riemannian_sgd(learning_rate=0.1)
    two_leaves = {
        "a": mark_manifold_param(nnx.Param(jnp.array([0.1, 0.2])), manifold=poincare, c=1.0),
        "b": nnx.Param(jnp.zeros(3)),
    }
    opt_state = tx.init(two_leaves)

    # Raw arrays (the nnx.Optimizer calling convention) with one extra leaf.
    three_leaves = {"a": jnp.array([0.1, 0.2]), "b": jnp.zeros(3), "c": jnp.zeros(3)}
    with pytest.raises(ValueError, match="captured for 2 leaves"):
        tx.update(three_leaves, opt_state, three_leaves)


# ---------------------------------------------------------------------------
# Hyperboloid: momentum transport and the shape of the Adam second moment
#
# The Poincaré tests above cannot see either property: its tangent space is the
# whole ambient space (so "stayed tangent" is vacuous) and ``ptransp`` there is a
# positive rescale.  On the hyperboloid the tangent space is a genuine hyperplane
# ⟨v, x⟩_L = 0 and the metric is indefinite, so both become checkable.
# ---------------------------------------------------------------------------


def test_hyperboloid_momentum_stays_minkowski_tangent_after_transport():
    """The stored momentum is tangent at the *new* point after each transported step.

    Each step also computes the momentum the optimizer would have stored *without* the
    ``ptransp`` call and asserts that vector is measurably non-tangent at the new point —
    so the tolerance below is not just "everything is roughly zero here".
    """
    c = 1.0
    lr = 0.05
    mom = 0.9
    x0 = hyperboloid.proj(jnp.array([1.0, 0.4, -0.3]), c)
    target = hyperboloid.proj(jnp.array([1.0, -0.8, 0.6]), c)

    param = mark_manifold_param(nnx.Param(x0), manifold=hyperboloid, c=c)
    tx = riemannian_sgd(learning_rate=lr, momentum=mom, use_expmap=True)
    state = tx.init(param)

    def loss_fn(z):
        return hyperboloid.dist(z, target, c) ** 2

    for step in range(6):
        x_prev = param[...].copy()
        m_prev = cast(RSGDState, state).momentum
        grad = jax.grad(loss_fn)(x_prev)

        updates, state = tx.update(grad, state, param)
        param[...] = param[...] + updates  # type: ignore[operator]
        x_new = param[...]

        m_stored = cast(RSGDState, state).momentum
        assert jnp.linalg.norm(m_stored) > 0.1, f"degenerate momentum at step {step}"
        assert hyperboloid.is_in_manifold(x_new, c, atol=1e-9)

        # Transport-free momentum: tangent at x_prev, hence NOT at x_new.
        m_untransported = mom * m_prev + _hyp_rgrad(grad, x_prev, c)
        assert abs(_minkowski(m_untransported, x_new)) > 1e-3, f"step {step} is not discriminating"
        assert abs(_minkowski(m_stored, x_new)) < 1e-9, f"momentum left the tangent space at step {step}"


def test_radam_second_moment_is_the_riemannian_norm_not_the_elementwise_square():
    """RAdam's ``m2`` is the scalar ⟨g, g⟩_x broadcast over the leaf, not ``g²`` per entry.

    On the hyperboloid ⟨u, v⟩_x is the *Minkowski* inner product, so the two candidates
    differ in sign structure as well as in magnitude — an elementwise ``rgrad**2`` here is
    [3.0e-4, 5.2e-4, 1.2e-3] against the correct constant 1.4e-3.  The step itself is
    checked too, so the value is load-bearing on the output and not merely on the state.
    """
    c = 1.0
    lr = 0.01
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    x0 = hyperboloid.proj(jnp.array([1.0, 0.4, -0.3]), c)
    g = jnp.array([0.9, 0.2, -0.7])

    param = mark_manifold_param(nnx.Param(x0), manifold=hyperboloid, c=c)
    tx = riemannian_adam(learning_rate=lr, beta1=beta1, beta2=beta2, eps=eps)
    updates, state = tx.update(g, tx.init(param), param)

    rgrad = _hyp_rgrad(g, x0, c)
    riemannian_sq = _minkowski(rgrad, rgrad)
    expected_m2 = jnp.full_like(x0, (1 - beta2) * riemannian_sq)
    elementwise_m2 = (1 - beta2) * rgrad**2

    m2 = cast(RAdamState, state).m2
    assert m2.shape == (1,)  # one scalar per manifold point, not one per coordinate
    assert jnp.allclose(m2, expected_m2, rtol=0, atol=1e-14)
    # The discriminating case: the two candidate second moments are far apart here.
    assert not jnp.allclose(expected_m2, elementwise_m2, rtol=0.05)

    # First-step bias corrections cancel, so the move is expmap(-lr·rgrad/(√⟨g,g⟩_x + eps)).
    m1_hat = (1 - beta1) * rgrad / (1 - beta1)
    m2_hat = (1 - beta2) * riemannian_sq / (1 - beta2)
    expected = hyperboloid.expmap(-lr * m1_hat / (jnp.sqrt(m2_hat) + eps), x0, c)
    assert jnp.allclose(x0 + updates, expected, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Large-radius float32 descent (bb0a170)
#
# The optimizers touch four hyperboloid primitives — ``egrad2rgrad``, ``expmap``/``retraction``,
# ``ptransp`` and (RAdam) ``tangent_inner``. Each one used to form an O(1) quantity as a
# difference of two O(cosh² a) Minkowski terms, a = √c·d₀(x), so in float32 they lose every
# significant bit from a ≈ 8-9 and a parameter parked out there stops descending. The spellings
# they replaced put the whole trajectory at NaN within three steps.
# ---------------------------------------------------------------------------

_LARGE_RADIUS_STEPS = 30
_LARGE_RADIUS_LR = 1e-2


def _hyp_point_at_scaled_radius(a: float, c: float, dim: int, dtype) -> jnp.ndarray:
    """Ambient point at scaled geodesic radius ``a = √c·d₀`` along the all-equal direction.

    The direction has all components equal so that two points built at different radii are
    exactly collinear in the dtype under test rather than only to within an ulp per component.
    """
    sqrt_c = np.sqrt(c)
    spatial = (np.sinh(a) / sqrt_c) * np.ones(dim) / np.sqrt(dim)
    return jnp.asarray(np.concatenate([[np.cosh(a) / sqrt_c], spatial]).astype(dtype))


def _descend_from_large_radius(tx, dtype) -> tuple[jnp.ndarray, list[float], bool]:
    """30 steps of ``tx`` on ``d(x, target)`` from a = 10, returning (final point, losses, finite)."""
    c, dim = 0.5, 16
    manifold = Hyperboloid(dtype=dtype)
    x0 = _hyp_point_at_scaled_radius(10.0, c, dim, dtype)
    # 0.5 nats further out along the same ray: a_target = 10 + 0.5·√c.
    target = _hyp_point_at_scaled_radius(10.0 + 0.5 * np.sqrt(c), c, dim, dtype)

    param = mark_manifold_param(nnx.Param(x0), manifold=manifold, c=c)
    state = tx.init(param)

    def loss_fn(z):
        return manifold.dist(z, target, c)

    losses = [float(loss_fn(param[...]))]
    finite = True
    for _ in range(_LARGE_RADIUS_STEPS):
        updates, state = tx.update(jax.grad(loss_fn)(param[...]), state, param)
        param[...] = param[...] + updates  # type: ignore[operator]
        finite = finite and bool(jnp.all(jnp.isfinite(param[...])))
        losses.append(float(loss_fn(param[...])))
    return param[...], losses, finite


@pytest.mark.parametrize(
    "make_tx",
    [
        lambda: riemannian_sgd(learning_rate=_LARGE_RADIUS_LR),
        lambda: riemannian_adam(learning_rate=_LARGE_RADIUS_LR),
    ],
    ids=["rsgd", "radam"],
)
def test_float32_descent_from_scaled_radius_10_tracks_float64(make_tx) -> None:
    """30 float32 steps from ``√c·d₀ = 10`` descend, and land where float64 lands.

    The parameter starts 0.5 nats inside a fixed target on the same ray, so the loss is a pure
    geodesic distance with a unit-norm Riemannian gradient and 30 steps at lr = 1e-2 must remove
    0.3 of it. Finiteness is asserted but is not the point — the discriminating assertion is that
    the float32 trajectory ends within 1e-2 geodesic of the float64 one.

    Measured: the loss goes 0.500 → 0.200 in both dtypes and the final points are 3.4e-7 (RSGD) /
    2.1e-6 (RAdam) apart — a factor 4800-29000 of margin under the bound. With the b586169
    spellings of ``egrad2rgrad``/``expmap``/``ptransp``/``tangent_inner`` the same run is NaN
    from step 3 (RSGD) and step 1 (RAdam), so the finiteness leg is discriminating here too.
    """
    c = 0.5
    final32, losses32, finite32 = _descend_from_large_radius(make_tx(), jnp.float32)
    final64, losses64, _ = _descend_from_large_radius(make_tx(), jnp.float64)

    assert finite32, "a float32 iterate left the manifold"
    assert losses32[0] - losses32[-1] >= 0.2, f"no descent: {losses32[0]} -> {losses32[-1]}"
    assert losses64[0] - losses64[-1] >= 0.2, f"float64 reference did not descend either: {losses64}"

    gap = float(hyperboloid.dist(jnp.asarray(np.asarray(final32), dtype=jnp.float64), final64, c))
    assert gap <= 1e-2, f"float32 trajectory ended {gap:.3e} away from the float64 one"


# ---------------------------------------------------------------------------
# Learnable curvature read from the parameter tree (B1)
#
# A ManifoldParam tied to a learnable curvature used to read c through a Python closure. Under
# nnx.jit that closure saw the concrete value from trace time, so every jitted step ran at the
# initial c; and even eagerly the point was stepped on the manifold of the old c while c itself
# moved in the same update, which leaves a hyperboloid point off the new sheet and a ball point
# past the new boundary.
# ---------------------------------------------------------------------------


def _learnable_c_case(name: str, near_boundary: bool = False):
    """(manifold, x0 on the c = 1 manifold, target) for a float64 point tied to a LearnableCurvature."""
    if name == "poincare":
        if near_boundary:
            # ‖x0‖ = 0.96: inside the c = 1 ball, outside the ball of c ≥ 1.09 (radius 1/√c). The
            # target sits next to it, so the pull of c towards 2 dominates the loss and c grows.
            return poincare, jnp.array([0.96, 0.0]), jnp.array([0.959, 0.002])
        return poincare, jnp.array([0.3, -0.2]), jnp.array([-0.1, 0.4])
    return hyperboloid, hyperboloid.proj(jnp.array([0.0, 0.5, -0.3]), 1.0), hyperboloid.proj(jnp.array([0.0, -0.4, 0.6]), 1.0)


class _CurvedPoint(nnx.Module):
    """A manifold-valued point whose curvature is a trained LearnableCurvature, next to a Euclidean weight."""

    def __init__(self, manifold, x0):
        self.curv = LearnableCurvature(init_c=1.0, param_dtype=jnp.float64)
        self.point = ManifoldParam(x0, manifold=manifold, c=self.curv)
        self.w = nnx.Param(jnp.array([0.5, -1.0]))


def _curved_step(manifold, target, pull_c: bool = True):
    """One optimizer step on dist(point, target)² (+ a pull of c towards 2 that moves c every step).

    The fixed target is projected at the current c inside the loss, as the docs ask for stored points under a
    learnable c: the near-boundary Poincaré target leaves the ball of c ≥ 1.09, where its distance is NaN.
    """

    def loss_fn(model):
        c = model.curv()
        loss = manifold.dist(model.point[...], manifold.proj(target, c), c) ** 2 + jnp.sum(model.w[...] ** 2)
        return loss + (c - 2.0) ** 2 if pull_c else loss

    def step(model, optimizer):
        optimizer.update(model, nnx.grad(loss_fn)(model))

    return step


def _mask_all(params):
    # Built by mapping over the Variables' raw arrays, as a user-written mask typically is: optax.masked
    # then hands the inner transform *new* Variable objects that hold the same arrays.
    return jax.tree.map(lambda _: True, params)


_LEARNABLE_C_TRANSFORMS = {
    "plain": lambda: riemannian_adam(0.05),
    "chain": lambda: optax.chain(optax.clip_by_global_norm(10.0), riemannian_adam(0.05)),
    "multisteps": lambda: optax.MultiSteps(riemannian_adam(0.05), every_k_schedule=2),
    "masked": lambda: optax.masked(riemannian_adam(0.05), _mask_all),
}


@pytest.mark.parametrize("transform", list(_LEARNABLE_C_TRANSFORMS))
@pytest.mark.parametrize("name", ["poincare", "hyperboloid"])
def test_learnable_curvature_jit_equals_eager(name, transform):
    """Five nnx.jit steps equal five eager steps when the point's curvature is a trained LearnableCurvature.

    On 1.5.2 the jitted run kept stepping the point at the initial c = 1 (the closure was traced as
    a constant) and ended 4e-4 (Poincaré) / 9e-2 (hyperboloid) away from the eager run.
    """
    manifold, x0, target = _learnable_c_case(name)
    step = _curved_step(manifold, target)
    jit_step = nnx.jit(step)
    model_e, model_j = _CurvedPoint(manifold, x0), _CurvedPoint(manifold, x0)
    opt_e = nnx.Optimizer(model_e, _LEARNABLE_C_TRANSFORMS[transform](), wrt=nnx.Param)
    opt_j = nnx.Optimizer(model_j, _LEARNABLE_C_TRANSFORMS[transform](), wrt=nnx.Param)

    for _ in range(5):
        step(model_e, opt_e)
        jit_step(model_j, opt_j)

    assert jnp.allclose(model_j.point[...], model_e.point[...], rtol=0, atol=1e-12)
    assert jnp.allclose(model_j.curv.raw[...], model_e.curv.raw[...], rtol=0, atol=1e-12)
    assert jnp.allclose(model_j.w[...], model_e.w[...], rtol=0, atol=1e-12)
    # Non-vacuous: c moved (the pull towards 2), and so did the point.
    assert float(model_e.curv()) > 1.05
    assert not jnp.allclose(model_e.point[...], x0, atol=1e-3)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("name", ["poincare", "hyperboloid"])
def test_learnable_curvature_point_stays_on_manifold_of_current_c(name, jit):
    """After every step the point lies on the manifold of the curvature it will be used with next.

    The Poincaré point starts at ‖x‖ = 0.96 while c grows from 1, so the ball shrinks past it
    within two steps; the hyperboloid sheet ⟨x, x⟩_L = -1/c moves with every change of c. On 1.5.2
    both fail from the first step at which c changed.
    """
    manifold, x0, target = _learnable_c_case(name, near_boundary=True)
    model = _CurvedPoint(manifold, x0)
    optimizer = nnx.Optimizer(model, riemannian_adam(0.05), wrt=nnx.Param)
    step = _curved_step(manifold, target)
    step = nnx.jit(step) if jit else step

    c_values = []
    for k in range(5):
        step(model, optimizer)
        c = model.curv()
        c_values.append(float(c))
        assert manifold.is_in_manifold(model.point[...], c, atol=1e-12), f"step {k + 1}: off the manifold of c = {c}"
    assert max(c_values) > 1.09, c_values  # c moved far enough that the c = 1 point left the ball


@pytest.mark.parametrize("name", ["poincare", "hyperboloid"])
def test_jitted_step_reads_curvature_changed_after_tracing(name):
    """A curvature set from outside after the step was compiled is the one the compiled step uses.

    On 1.5.2 the compiled step had c = 1 baked in as a constant and kept using it. The new values
    are strongly typed float64 like the old ones, so the second call reuses the compiled step (a
    weakly typed value would retrace it, and a retrace would read the new c even on 1.5.2).
    """
    manifold, x0, target = _learnable_c_case(name)
    step = _curved_step(manifold, target, pull_c=False)
    traces = []

    def counted_step(model, optimizer):
        traces.append(None)
        step(model, optimizer)

    jit_step = nnx.jit(counted_step)
    model_e, model_j = _CurvedPoint(manifold, x0), _CurvedPoint(manifold, x0)
    opt_e = nnx.Optimizer(model_e, riemannian_adam(0.05), wrt=nnx.Param)
    opt_j = nnx.Optimizer(model_j, riemannian_adam(0.05), wrt=nnx.Param)
    step(model_e, opt_e)
    jit_step(model_j, opt_j)  # traced and compiled here

    for model in (model_e, model_j):
        model.curv.raw[...] = jnp.asarray(np.log(3.0), dtype=jnp.float64)
        model.point[...] = manifold.proj(model.point[...], 3.0)
    step(model_e, opt_e)
    jit_step(model_j, opt_j)

    assert len(traces) == 1, "the second call retraced, so it does not test the compiled step"
    assert jnp.allclose(model_j.point[...], model_e.point[...], rtol=0, atol=1e-12)
    assert manifold.is_in_manifold(model_j.point[...], model_j.curv(), atol=1e-12)
    assert abs(float(model_j.curv()) - 3.0) < 0.2


def _carried_step_from_scaled_radius(a: float, dtype) -> tuple[jnp.ndarray, jnp.ndarray, float, float]:
    """Three RAdam steps of a hyperboloid point at scaled radius ``a`` while its linked c grows each step.

    Both dtypes start from the same float32-rounded point and see the same gradients, so the
    float32 run's distance from the float64 one is the arithmetic's own error. Returns the point,
    its first moment, the c the last step was taken at, and the c after it.
    """
    c0, dim = 0.5, 8
    spatial = np.sinh(a) / np.sqrt(c0) * np.ones(dim) / np.sqrt(dim)
    x0 = jnp.asarray(np.concatenate([[np.cosh(a) / np.sqrt(c0)], spatial]).astype(np.float32)).astype(dtype)
    curv = LearnableCurvature(init_c=c0, param_dtype=dtype)
    params = {"point": mark_manifold_param(nnx.Param(x0), manifold=Hyperboloid(dtype=dtype), c=curv), "curv": curv.raw}
    tx = riemannian_adam(learning_rate=0.01)
    state = tx.init(params)
    rng = np.random.default_rng(0)
    for _ in range(3):
        c_step = float(curv())
        grads = {"point": jnp.asarray(rng.standard_normal(dim + 1), dtype=dtype), "curv": jnp.asarray(-1.0, dtype=dtype)}
        updates, state = tx.update(grads, state, params)
        params["point"][...] = params["point"][...] + updates["point"]
        params["curv"][...] = params["curv"][...] + updates["curv"]
    return params["point"][...], cast(RAdamState, state).m1["point"], c_step, float(curv())


def test_float32_carry_to_new_curvature_tracks_float64_at_scaled_radius_8():
    """Carrying the point and its first moment onto the new curvature loses no float32 accuracy far out.

    The moment is carried by the derivative of ``proj``, which on the hyperboloid rebuilds its time
    slot from the spatial part. The Minkowski projection ``tangent_proj(m, x, c_new)`` cancels two
    O(x₀²) terms instead: with it, this run's float32 moment is 3.4e-1 (relative) away from float64
    and the point 6.2e-4; with the derivative of ``proj``, 4.2e-7 and 7.7e-8
    (``logs/2026-12-03_gemini-audit/1a-optim/probe_carry_end_to_end.out``).

    The float64 point must also lie on the sheet of the c after the update and off the sheet of
    the c its last step was taken at: without a carry (as on 1.5.2) the float32-vs-float64
    comparison alone would pass too.
    """
    point32, m1_32, _, _ = _carried_step_from_scaled_radius(8.0, jnp.float32)
    point64, m1_64, c_step, c_new = _carried_step_from_scaled_radius(8.0, jnp.float64)

    def rel(x32, x64):
        return float(jnp.linalg.norm(x32.astype(jnp.float64) - x64) / jnp.linalg.norm(x64))

    assert rel(m1_32, m1_64) <= 1e-5
    assert rel(point32, point64) <= 1e-5
    # The carry happened: on the new sheet, off the old one (the time slots differ by 2.2e-9 relative
    # at this radius, far above float64 rounding), and the moment tangent there.
    assert c_new > c_step * 1.005
    assert hyperboloid.is_in_manifold(point64, c_new, atol=1e-12)
    assert not hyperboloid.is_in_manifold(point64, c_step, atol=1e-12)
    assert hyperboloid.is_in_tangent_space(m1_64, point64, c_new, atol=1e-9)


def test_stereographic_learnable_curvature_crosses_zero_jit_equals_eager():
    """A signed LearnableCurvature (``identity``) can carry a Stereographic point from c > 0 through 0 to c < 0.

    The loss pulls c to -0.5; eager and nnx.jit agree, every iterate is finite, and c ends negative.
    """
    from hyperbolix.manifolds import Stereographic

    manifold = Stereographic(dtype=jnp.float64)
    target = jnp.array([0.3, 0.4])

    class SignedPoint(nnx.Module):
        def __init__(self):
            self.curv = LearnableCurvature(init_c=0.1, parameterization="identity", param_dtype=jnp.float64)
            self.point = ManifoldParam(jnp.array([0.1, -0.1]), manifold=manifold, c=self.curv)

    def loss_fn(model):
        c = model.curv()
        return manifold.dist(model.point[...], target, c) ** 2 + (c + 0.5) ** 2

    def step(model, optimizer):
        optimizer.update(model, nnx.grad(loss_fn)(model))

    jit_step = nnx.jit(step)
    model_e, model_j = SignedPoint(), SignedPoint()
    opt_e = nnx.Optimizer(model_e, riemannian_adam(0.05), wrt=nnx.Param)
    opt_j = nnx.Optimizer(model_j, riemannian_adam(0.05), wrt=nnx.Param)
    for _ in range(10):
        step(model_e, opt_e)
        jit_step(model_j, opt_j)
        assert jnp.all(jnp.isfinite(model_e.point[...]))

    assert float(model_e.curv()) < -0.1
    assert jnp.allclose(model_j.point[...], model_e.point[...], rtol=0, atol=1e-12)
    assert jnp.allclose(model_j.curv.raw[...], model_e.curv.raw[...], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "make_curvature", [lambda: lambda: 1.0, lambda: nnx.Param(jnp.array(1.0))], ids=["lambda", "variable"]
)
def test_raw_callable_curvature_raises_type_error(make_curvature):
    """Only a float (or array) or a LearnableCurvature can be a ManifoldParam's curvature.

    Any other callable, an nnx.Variable included, was evaluated through a closure the optimizer
    cannot see under jit; it now fails at construction, with the supported spelling in the message.
    """
    with pytest.raises(TypeError, match="LearnableCurvature"):
        ManifoldParam(jnp.array([0.1, 0.2]), manifold=poincare, c=make_curvature())
    with pytest.raises(TypeError, match="LearnableCurvature"):
        mark_manifold_param(nnx.Param(jnp.array([0.1, 0.2])), manifold=poincare, c=make_curvature())


def _mask_out_curvature(params):
    return jax.tree_util.tree_map_with_path(lambda path, _: "curv" not in jax.tree_util.keystr(path), params)


@pytest.mark.parametrize(
    "make_optimizer",
    [
        lambda model: nnx.Optimizer(model, riemannian_adam(0.05), wrt=ManifoldParam),
        lambda model: nnx.Optimizer(model, optax.masked(riemannian_adam(0.05), _mask_out_curvature), wrt=nnx.Param),
        lambda model: nnx.Optimizer(
            model,
            optax.multi_transform(
                {"riemannian": riemannian_adam(0.05), "adam": optax.adam(0.05)},
                lambda p: jax.tree.map(lambda keep: "riemannian" if keep else "adam", _mask_out_curvature(p)),
            ),
            wrt=nnx.Param,
        ),
        lambda model: riemannian_adam(0.05).init({"point": model.point}),
    ],
    ids=["wrt", "mask", "multi_transform", "direct"],
)
def test_learnable_curvature_outside_the_optimized_tree_raises(make_optimizer):
    """The optimizer reads c from the tree it updates; a curvature it cannot see is an error naming the point.

    Reading it any other way would give the value from trace time under jit (the 1.5.2 bug).
    """
    model = _CurvedPoint(poincare, jnp.array([0.3, -0.2]))
    with pytest.raises(ValueError, match=r"point.*LearnableCurvature"):
        make_optimizer(model)


# ---------------------------------------------------------------------------
# Partial masks: optax.masked and optax.multi_transform under nnx.Optimizer
#
# nnx.Optimizer initializes the transform with the model's Variables, so optax.masked hands its
# inner transform Variables that wrap an optax.MaskedNode where the mask is False. At update time
# the same positions are bare MaskedNodes (empty subtrees). Up to the 1.6 review, the Riemannian
# init treated the wrapped MaskedNode as a parameter and crashed on it (TypeError), with a static
# curvature as well as a learnable one.
# ---------------------------------------------------------------------------


def _is_riemannian_leaf(path) -> bool:
    key = jax.tree_util.keystr(path)
    return "point" in key or "curv" in key


def _riemannian_labels(params):
    return jax.tree_util.tree_map_with_path(lambda path, _: "riemannian" if _is_riemannian_leaf(path) else "adam", params)


def _riemannian_mask(params):
    return jax.tree_util.tree_map_with_path(lambda path, _: _is_riemannian_leaf(path), params)


def _euclidean_mask(params):
    return jax.tree_util.tree_map_with_path(lambda path, _: not _is_riemannian_leaf(path), params)


_PARTIAL_MASK_TRANSFORMS = {
    "multi_transform": lambda: optax.multi_transform(
        {"riemannian": riemannian_adam(0.05), "adam": optax.adam(0.05)}, _riemannian_labels
    ),
    "masked": lambda: optax.chain(
        optax.masked(riemannian_adam(0.05), _riemannian_mask), optax.masked(optax.adam(0.05), _euclidean_mask)
    ),
}


class _StaticPoint(nnx.Module):
    """A manifold-valued point at a fixed c = 1 next to a Euclidean weight."""

    def __init__(self, manifold, x0):
        self.point = ManifoldParam(x0, manifold=manifold, c=1.0)
        self.w = nnx.Param(jnp.array([0.5, -1.0]))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("transform", list(_PARTIAL_MASK_TRANSFORMS))
@pytest.mark.parametrize("curvature", ["learnable", "static"])
@pytest.mark.parametrize("name", ["poincare", "hyperboloid"])
def test_partial_mask_sends_each_leaf_to_its_own_transform(name, curvature, transform, jit):
    """A Riemannian optimizer behind a partial mask updates its leaves as it would without the mask.

    The point (and its LearnableCurvature) go to riemannian_adam, the Euclidean weight to
    optax.adam. The point and c must end where riemannian_adam over the whole model puts them, and
    the weight where optax.adam over the whole model puts it (the loss is separable, so each leaf's
    trajectory depends only on its own transform).
    """
    manifold, x0, target = _learnable_c_case(name)
    learnable = curvature == "learnable"

    def make_model():
        return _CurvedPoint(manifold, x0) if learnable else _StaticPoint(manifold, x0)

    def loss_fn(model):
        c = model.curv() if learnable else 1.0
        loss = manifold.dist(model.point[...], target, c) ** 2 + jnp.sum(model.w[...] ** 2)
        return loss + (c - 2.0) ** 2 if learnable else loss

    def step(model, optimizer):
        optimizer.update(model, nnx.grad(loss_fn)(model))

    run_step = nnx.jit(step) if jit else step
    model, model_riemannian, model_adam = make_model(), make_model(), make_model()
    optimizer = nnx.Optimizer(model, _PARTIAL_MASK_TRANSFORMS[transform](), wrt=nnx.Param)
    opt_riemannian = nnx.Optimizer(model_riemannian, riemannian_adam(0.05), wrt=nnx.Param)
    opt_adam = nnx.Optimizer(model_adam, optax.adam(0.05), wrt=nnx.Param)

    for _ in range(5):
        run_step(model, optimizer)
        step(model_riemannian, opt_riemannian)
        step(model_adam, opt_adam)

    assert jnp.allclose(model.point[...], model_riemannian.point[...], rtol=0, atol=1e-12)
    assert jnp.allclose(model.w[...], model_adam.w[...], rtol=0, atol=1e-12)
    c = model.curv() if learnable else 1.0
    assert manifold.is_in_manifold(model.point[...], c, atol=1e-12)
    # Non-vacuous: the point and the weight moved.
    assert not jnp.allclose(model.point[...], x0, atol=1e-3)
    assert not jnp.allclose(model.w[...], jnp.array([0.5, -1.0]), atol=1e-2)
    if learnable:
        assert jnp.allclose(model.curv.raw[...], model_riemannian.curv.raw[...], rtol=0, atol=1e-12)
        assert float(model.curv()) > 1.05


# ---------------------------------------------------------------------------
# None leaves in the update tree (B2) and dtypes under x64 (D1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frozen", ["manifold", "euclidean"])
@pytest.mark.parametrize("pure", [False, True], ids=["variables", "arrays"])
def test_none_gradient_leaves_keep_every_other_leaf_in_place(frozen, pure):
    """A None update (a frozen parameter) leaves that parameter alone and does not shift the others.

    1.5.2 flattened the update tree without its None leaves, so the remaining gradients were paired
    with the wrong parameters, moments and manifolds: with the manifold point frozen, the Euclidean
    weight received a Poincaré step computed at the point.
    """
    lr = 0.1
    x0, g_point = jnp.array([0.1, 0.2]), jnp.array([0.3, -0.4])
    w0, g_w = jnp.array([1.0, 2.0]), jnp.array([0.5, 0.5])
    params = {
        "point": mark_manifold_param(nnx.Param(x0), manifold=poincare, c=1.0),
        "w": nnx.Param(w0),
    }
    tx = riemannian_adam(learning_rate=lr)
    state = tx.init(params)
    grads = {"point": None, "w": g_w} if frozen == "manifold" else {"point": g_point, "w": None}
    call_params = {"point": x0, "w": w0} if pure else params

    updates, state = tx.update(grads, state, call_params)
    state = cast(RAdamState, state)

    # First Adam step: m̂ = g, v̂ = g², so the move is -lr·g/(|g| + eps) (Riemannian norm on the point).
    if frozen == "manifold":
        assert updates["point"] is None
        assert jnp.allclose(updates["w"], -lr * g_w / (jnp.abs(g_w) + 1e-8), rtol=0, atol=1e-12)
        assert jnp.array_equal(state.m1["point"], jnp.zeros(2))
        assert jnp.allclose(state.m1["w"], 0.1 * g_w, rtol=0, atol=1e-15)
    else:
        assert updates["w"] is None
        rgrad = _rgrad(g_point, x0, 1.0)
        direction = -lr * rgrad / (np.sqrt(_tangent_sqnorm(rgrad, x0, 1.0)) + 1e-8)
        assert jnp.allclose(x0 + updates["point"], poincare.expmap(direction, x0, 1.0), rtol=0, atol=1e-12)
        assert jnp.array_equal(state.m1["w"], jnp.zeros(2))


class _PointAndWeight(nnx.Module):
    def __init__(self, dtype):
        self.point = ManifoldParam(jnp.array([0.3, -0.2], dtype=dtype), manifold=Poincare(dtype=dtype), c=1.0)
        self.w = nnx.Param(jnp.array([0.5, -1.0], dtype=dtype))


def _point_and_weight_loss(model):
    target = jnp.array([-0.1, 0.4], dtype=model.w[...].dtype)
    return model.point.manifold.dist(model.point[...], target, 1.0) ** 2 + jnp.sum(jnp.sin(model.w[...]) ** 2)


@pytest.mark.parametrize(
    "make_tx",
    [lambda: riemannian_adam(0.01), lambda: optax.MultiSteps(riemannian_adam(0.01), every_k_schedule=2)],
    ids=["radam", "multisteps"],
)
def test_float32_params_keep_float32_updates_and_moments_under_x64(make_tx):
    """With jax_enable_x64 on (as in this test session), float32 parameters keep float32 state.

    The Euclidean branch did not cast its update and moments back, so they promoted to float64
    (the bias correction ``1 - beta**count`` is a float64 array under x64), and inside
    optax.MultiSteps the two branches of its lax.cond then disagreed on dtype and raised.
    The float32 run also lands where the float64 run lands, to float32 rounding.

    Only the ``multisteps`` case fails on 1.5.2. The ``radam`` case is a control: eagerly,
    ``optax.apply_updates`` casts a promoted update back to the parameter dtype, so it passed
    there too (the traced case is ``test_traced_update_keeps_float32_dtype_under_x64``).

    The float32 run checks every float leaf of the optimizer state. The float64 run, the reference
    trajectory, checks the RAdam state and the parameters only: from optax 0.2.7 ``MultiSteps`` keeps
    its gradient accumulator in its own ``accumulator_dtype``, float32 by default, whatever the
    parameter dtype, so that leaf's dtype is optax's choice, not the optimizer's.
    """
    finals = {}
    for dtype in (jnp.float32, jnp.float64):
        model = _PointAndWeight(dtype)
        optimizer = nnx.Optimizer(model, make_tx(), wrt=nnx.Param)
        for _ in range(4):
            optimizer.update(model, nnx.grad(_point_and_weight_loss)(model))
        opt_state = optimizer.opt_state
        if dtype == jnp.float64 and isinstance(opt_state, optax.MultiStepsState):
            opt_state = opt_state.inner_opt_state
        assert isinstance(opt_state, (RAdamState, optax.MultiStepsState)), type(opt_state)
        leaves = jax.tree.leaves(opt_state) + jax.tree.leaves(nnx.state(model, nnx.Param))
        float_leaves = [leaf for leaf in leaves if jnp.issubdtype(leaf.dtype, jnp.floating)]
        assert float_leaves and all(leaf.dtype == dtype for leaf in float_leaves), [leaf.dtype for leaf in float_leaves]
        finals[dtype] = (model.point[...], model.w[...])

    for got, want in zip(finals[jnp.float32], finals[jnp.float64], strict=True):
        assert jnp.allclose(got.astype(jnp.float64), want, rtol=0, atol=1e-6)
    assert not jnp.allclose(finals[jnp.float64][1], jnp.array([0.5, -1.0]), atol=1e-3)  # the weight moved


@pytest.mark.parametrize(
    "make_tx", [lambda: riemannian_adam(0.01), lambda: riemannian_sgd(0.01, momentum=0.9)], ids=["radam", "rsgd"]
)
def test_traced_update_keeps_float32_dtype_under_x64(make_tx):
    """Traced (as under jit or inside a lax.cond), the update of a float32 leaf is float32.

    With a traced step count, 1.5.2's Euclidean Adam update came out float64 under x64 (the eager
    path hid it because ``optax.apply_updates`` casts back to the parameter dtype).
    """
    model = _PointAndWeight(jnp.float32)
    tx = make_tx()
    state = tx.init(nnx.state(model, nnx.Param))
    params = nnx.pure(nnx.state(model, nnx.Param))
    grads = nnx.pure(nnx.grad(_point_and_weight_loss)(model))
    updates, new_state = jax.jit(tx.update)(grads, state, params)
    dtypes = [leaf.dtype for leaf in jax.tree.leaves((updates, new_state)) if jnp.issubdtype(leaf.dtype, jnp.floating)]
    assert dtypes and all(dtype == jnp.float32 for dtype in dtypes), dtypes


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_radam_bfloat16_leaf_bias_corrects_in_float32(jit):
    """A bfloat16 leaf's Adam step is formed in float32 from its stored moments and cast once.

    The bias-corrected moments ``m / (1 - beta**t)`` and the step direction are float32; the
    oracle replays that op by op from the stored bfloat16 moments, and the update must match it bit
    for bit, with and without x64. Rounding the correction ``1 - beta**t`` to bfloat16 before the
    division, as the code before the fix did, misses the oracle by up to 2 bfloat16 ulp in 143 of
    the 320 updates here, eagerly and jitted.

    The jitted case compiles with ``xla_allow_excess_precision`` off. With it on (XLA's default),
    XLA divides the new moment before rounding it to its stored bfloat16 value, so the update
    misses this oracle by 1 ulp in 62 of 320 updates by design. That default-jit update is the one
    1.7.0 produced under jit with x64 off, bit for bit; run eagerly, 1.7.0 rounded the correction
    and the quotient to bfloat16 and misses the oracle in 143 of 320 updates.
    """
    lr, beta1, beta2, eps = 1e-2, 0.9, 0.999, 1e-8
    tx = riemannian_adam(lr, beta1=beta1, beta2=beta2, eps=eps)
    update = jax.jit(tx.update, compiler_options={"xla_allow_excess_precision": False}) if jit else tx.update
    params = {"w": jnp.asarray(np.linspace(-1.0, 1.0, 64, dtype=np.float32)).astype(jnp.bfloat16)}
    state = cast(RAdamState, tx.init({"w": nnx.Param(params["w"])}))
    rng = np.random.default_rng(0)
    for step in range(1, 6):
        grad = jnp.asarray(rng.normal(size=64).astype(np.float32) * 10.0 ** rng.uniform(-3, 1, 64)).astype(jnp.bfloat16)
        updates, state = update({"w": grad}, state, params)
        state = cast(RAdamState, state)
        count = jnp.int32(step)
        m1_hat = state.m1["w"].astype(jnp.float32) / (1 - jnp.float32(beta1) ** count)
        m2_hat = state.m2["w"].astype(jnp.float32) / (1 - jnp.float32(beta2) ** count)
        want = (-np.float32(lr) * m1_hat / (jnp.sqrt(m2_hat) + np.float32(eps))).astype(jnp.bfloat16)
        assert updates["w"].dtype == jnp.bfloat16
        np.testing.assert_array_equal(np.asarray(updates["w"], np.float32), np.asarray(want, np.float32))


# ---------------------------------------------------------------------------
# RAdam second moment: one scalar per manifold point
# ---------------------------------------------------------------------------


def test_radam_second_moment_is_one_scalar_per_manifold_point():
    """An (N, D) manifold table stores its RAdam second moment as (N, 1); a Euclidean leaf keeps its shape.

    The value per row is (1 - β₂)·⟨g, g⟩_x, and the first step equals the literal per-row update.
    """
    c, lr, beta2, eps = 1.0, 0.05, 0.999, 1e-8
    table0 = jnp.array([[0.1, 0.2, -0.3], [0.4, -0.1, 0.0]])
    g_table = jnp.array([[0.3, -0.4, 0.1], [-0.2, 0.5, 0.7]])
    params = {
        "table": mark_manifold_param(nnx.Param(table0), manifold=poincare, c=c),
        "w": nnx.Param(jnp.array([1.0, 2.0, 3.0])),
    }
    tx = riemannian_adam(learning_rate=lr, beta2=beta2, eps=eps)
    state = cast(RAdamState, tx.init(params))
    assert state.m2["table"].shape == (2, 1)
    assert state.m1["table"].shape == (2, 3)
    assert state.m2["w"].shape == (3,)

    updates, state = tx.update({"table": g_table, "w": jnp.array([0.1, 0.2, 0.3])}, state, params)
    state = cast(RAdamState, state)
    assert state.m2["table"].shape == (2, 1)
    for row in range(2):
        rgrad = _rgrad(g_table[row], table0[row], c)
        sq = _tangent_sqnorm(rgrad, table0[row], c)
        assert jnp.allclose(state.m2["table"][row, 0], (1 - beta2) * sq, rtol=0, atol=1e-14)
        expected = poincare.expmap(-lr * rgrad / (np.sqrt(sq) + eps), table0[row], c)
        assert jnp.allclose(table0[row] + updates["table"][row], expected, rtol=0, atol=1e-12)


def test_radam_accepts_a_second_moment_saved_with_the_full_point_shape():
    """A state saved by 1.5 (manifold ``m2`` broadcast to ``(..., D)``) still steps, to the same result.

    The per-point scalar was stored repeated over the point's coordinates; dividing by it
    broadcasts either way, so the step and the moments are unchanged.
    """
    c = 1.0
    table0 = jnp.array([[0.1, 0.2, -0.3], [0.4, -0.1, 0.0]])
    params = {"table": mark_manifold_param(nnx.Param(table0), manifold=poincare, c=c)}
    tx = riemannian_adam(learning_rate=0.05)

    def loss_fn(t):
        return jnp.sum(jax.vmap(poincare.dist, in_axes=(0, None, None))(t, jnp.array([0.0, 0.3, 0.1]), c) ** 2)

    state = cast(RAdamState, tx.init(params))
    for _ in range(2):  # a state with non-zero moments
        updates, state = tx.update({"table": jax.grad(loss_fn)(params["table"][...])}, state, params)
        params["table"][...] = params["table"][...] + updates["table"]
    state = cast(RAdamState, state)
    old_layout = state._replace(m2={"table": jnp.broadcast_to(state.m2["table"], table0.shape)})

    grads = {"table": jax.grad(loss_fn)(params["table"][...])}
    updates_new, state_new = tx.update(grads, state, params)
    updates_old, state_old = tx.update(grads, old_layout, params)
    assert jnp.array_equal(updates_old["table"], updates_new["table"])
    assert jnp.array_equal(cast(RAdamState, state_old).m1["table"], cast(RAdamState, state_new).m1["table"])
    assert jnp.array_equal(
        cast(RAdamState, state_old).m2["table"], jnp.broadcast_to(cast(RAdamState, state_new).m2["table"], table0.shape)
    )


def test_optimizers_require_learning_rate_and_take_options_by_keyword():
    """2.0 signature: ``riemannian_sgd(learning_rate, *, ...)`` and ``riemannian_adam(learning_rate, *, ...)``."""
    with pytest.raises(TypeError):
        riemannian_sgd()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        riemannian_adam()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        riemannian_sgd(0.1, 0.9)  # type: ignore[misc]
    with pytest.raises(TypeError):
        riemannian_adam(0.1, 0.9)  # type: ignore[misc]
    riemannian_sgd(0.1, momentum=0.9)
    riemannian_adam(0.1, beta1=0.9)
