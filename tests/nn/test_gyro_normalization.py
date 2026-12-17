"""Tests for gyrogroup normalization layers (GyroBatchNorm + radial GyroRMSNorm).

Covers both families across their manifolds:

- GyroBatchNorm (Hyperboloid, Proper Velocity): shape/flex-shape, on-manifold
  output, running-stat updates, train-vs-eval, finite gradients, jit, and the
  degenerate identical-batch case. (Poincaré BatchNorm is the separate tangent-space
  ``PoincareBatchNorm2D``, tested in ``test_poincare_batchnorm.py``.)
- Gyro radial RMSNorm (Hyperboloid, Proper Velocity, Poincaré): shape, on-manifold
  output, the radius-normalization property (the core correctness check), per-sample
  batch independence, absence of batch state, gradients, jit, and the origin-input
  edge case.

Dimension key:
  B: batch size     N: flattened batch     D: spatial feature dim
  F: input feature dim (ambient: D+1 Hyperboloid, D PV/Poincaré)
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.decomposition import frechet_mean
from hyperbolix.manifolds import Hyperboloid, Poincare, ProperVelocity
from hyperbolix.nn import (
    HyperboloidGyroBatchNorm,
    HyperboloidGyroRMSNorm,
    PoincareGyroRMSNorm,
    PVGyroBatchNorm,
    PVGyroRMSNorm,
    frechet_variance,
)
from hyperbolix.nn.gyro_normalization import _sinh_ray, _sq_radius
from hyperbolix.utils.math_utils import floor_at

# ============================================================================
# Per-manifold configuration + input helpers
# ============================================================================


def _hyp_points(key, shape, c, dtype):
    """Random hyperboloid points: expmap_0 of small spatial tangent vectors.

    ``shape`` is the *spatial* shape ``(..., D)``; output is ``(..., D+1)``.
    """
    m = Hyperboloid(dtype=dtype)
    v_D = jax.random.normal(key, shape, dtype=dtype) * 0.2
    v_amb = m.embed_spatial_0(v_D)
    flat = v_amb.reshape(-1, v_amb.shape[-1])
    pts = jax.vmap(m.expmap_0, in_axes=(0, None))(flat, c)
    return pts.reshape(*shape[:-1], shape[-1] + 1)


def _pv_points(key, shape, c, dtype):
    """Random PV points: unconstrained R^D (already on the manifold)."""
    return jax.random.normal(key, shape, dtype=dtype) * 0.2


def _poincare_points(key, shape, c, dtype):
    """Random Poincaré-ball points: expmap_0 of small spatial tangent vectors.

    The ball has no time coordinate, so ``shape`` is already the ambient shape ``(..., D)``.
    """
    m = Poincare(dtype=dtype)
    v_D = jax.random.normal(key, shape, dtype=dtype) * 0.2
    flat = v_D.reshape(-1, v_D.shape[-1])
    pts = jax.vmap(m.expmap_0, in_axes=(0, None))(flat, c)
    return pts.reshape(shape)


def _lorentz_centroid_ref(manifold, x_NF, c):
    """Uniform Lorentz centroid, transcribed from the definition (HELM).

    ``mu = s / (sqrt(c)·sqrt(-⟨s,s⟩_L))`` with ``s = Σ x_i`` — the ambient sum
    renormalized back onto the ``⟨mu,mu⟩_L = -1/c`` sheet. Independent of
    ``lorentz_midpoint``.
    """
    s_F = jnp.sum(x_NF, axis=0)
    minkowski_sq = -(s_F[0] ** 2) + jnp.sum(s_F[1:] ** 2)
    return s_F / (jnp.sqrt(c) * jnp.sqrt(-minkowski_sq))


def _pv_lorentz_centroid_ref(manifold, x_ND, c):
    """Uniform Lorentz centroid of PV points: lift ``x -> (sqrt(1/c + ||x||²), x)``, centroid, drop time."""
    time_N1 = jnp.sqrt(1.0 / c + jnp.sum(x_ND**2, axis=-1, keepdims=True))
    return _lorentz_centroid_ref(manifold, jnp.concatenate([time_N1, x_ND], axis=-1), c)[1:]


def _log_euclidean_mean_ref(manifold, x_NF, c):
    """``expmap_0(mean_i logmap_0(x_i))`` — the PV batch mean before the Lorentz centroid."""
    v_NF = jax.vmap(manifold.logmap_0, in_axes=(0, None))(x_NF, c)
    return manifold.expmap_0(jnp.mean(v_NF, axis=0), c)


class _LogEuclideanPVGyroBatchNorm(PVGyroBatchNorm):
    """``PVGyroBatchNorm`` with the previous log-Euclidean batch mean (negative control)."""

    def _batch_mean(self, manifold, x_NF, c):
        return _log_euclidean_mean_ref(manifold, x_NF, c)


CONFIGS = {
    "hyperboloid": dict(
        make=lambda dt: Hyperboloid(dtype=dt),
        bn=HyperboloidGyroBatchNorm,
        rms=HyperboloidGyroRMSNorm,
        points=_hyp_points,
        origin=lambda m, dim, dt: m.origin(1.0, dim=dim + 1),
        batch_mean=_lorentz_centroid_ref,
        time=1,  # ambient = D + time
    ),
    "pv": dict(
        make=lambda dt: ProperVelocity(dtype=dt),
        bn=PVGyroBatchNorm,
        rms=PVGyroRMSNorm,
        points=_pv_points,
        origin=lambda m, dim, dt: m.origin(1.0, dim=dim),
        batch_mean=_pv_lorentz_centroid_ref,
        time=0,
    ),
    "poincare": dict(
        make=lambda dt: Poincare(dtype=dt),
        bn=None,  # Poincaré BatchNorm is the tangent-space PoincareBatchNorm2D (tested elsewhere)
        rms=PoincareGyroRMSNorm,
        points=_poincare_points,
        origin=lambda m, dim, dt: jnp.zeros((dim,), dtype=dt),  # ball origin is the zero vector
        time=0,
    ),
}


@pytest.fixture(params=["hyperboloid", "pv"])
def cfg(request):
    """BatchNorm-family manifolds (Hyperboloid, PV)."""
    return CONFIGS[request.param]


@pytest.fixture(params=["hyperboloid", "pv", "poincare"])
def cfg_rms(request):
    """RMSNorm-family manifolds (Hyperboloid, PV, Poincaré)."""
    return CONFIGS[request.param]


DTYPES = [jnp.float32, jnp.float64]
DIMS = [2, 5, 10, 15]
DIM_IDS = [f"dim{d}" for d in DIMS]
# RMSNorm's radial rescale is a scalar operation on the geodesic radius, so the
# feature width only needs a narrow and a wide representative.
RMS_DIMS = [2, 10]
RMS_DIM_IDS = [f"dim{d}" for d in RMS_DIMS]


def _tol(dtype):
    return (4e-3, 4e-3) if dtype == jnp.float32 else (1e-7, 1e-7)


# ============================================================================
# GyroBatchNorm
# ============================================================================


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", DIMS, ids=DIM_IDS)
def test_bn_shape_and_on_manifold(cfg, dim, dtype):
    """Output preserves shape and stays on the manifold."""
    manifold = cfg["make"](dtype)
    bn = cfg["bn"](dim=dim + cfg["time"], dtype=manifold.dtype)
    x = cfg["points"](jax.random.PRNGKey(0), (16, dim), 1.0, dtype)

    out = bn(x, c=1.0)
    assert out.shape == x.shape
    assert jnp.all(jnp.isfinite(out))
    checks = jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(out, 1.0)
    assert jnp.all(checks)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(8, 5), (4, 3, 5), (2, 3, 3, 5)], ids=["2d", "3d", "4d"])
def test_bn_flexible_leading_dims(cfg, shape, dtype):
    """Works for (B,F), (B,L,F) and (B,H,W,F) inputs; shape preserved, on-manifold."""
    manifold = cfg["make"](dtype)
    D = shape[-1]
    bn = cfg["bn"](dim=D + cfg["time"], dtype=manifold.dtype)
    x = cfg["points"](jax.random.PRNGKey(1), shape, 1.0, dtype)

    out = bn(x, c=1.0)
    assert out.shape == x.shape
    flat = out.reshape(-1, out.shape[-1])
    assert jnp.all(jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(flat, 1.0))


@pytest.mark.parametrize("dtype", DTYPES)
def test_bn_running_stats_update(cfg, dtype):
    """Running stats change in train mode, are frozen in eval mode."""
    manifold = cfg["make"](dtype)
    bn = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    x = cfg["points"](jax.random.PRNGKey(2), (16, 6), 1.0, dtype)

    init_mean = bn.running_mean[...].copy()
    init_var = bn.running_var[...].copy()

    _ = bn(x, c=1.0, use_running_average=False)
    assert not jnp.allclose(bn.running_mean[...], init_mean)
    assert not jnp.allclose(bn.running_var[...], init_var)

    frozen_mean = bn.running_mean[...].copy()
    frozen_var = bn.running_var[...].copy()
    _ = bn(x, c=1.0, use_running_average=True)
    assert jnp.array_equal(bn.running_mean[...], frozen_mean)
    assert jnp.array_equal(bn.running_var[...], frozen_var)


def test_bn_update_running_stats(cfg):
    """``update_running_stats=False`` normalizes with the batch statistics and leaves the running ones alone.

    The default (``True``) moves them, ``False`` gives the same output, it is ignored with the running
    statistics, and a module closed over in ``nnx.fori_loop`` runs with it, where the default's write raises.
    """
    import flax

    manifold = cfg["make"](jnp.float32)
    x = cfg["points"](jax.random.PRNGKey(2), (16, 6), 1.0, jnp.float32)
    updated = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    frozen = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    y_updated = updated(x, 1.0)
    assert not jnp.allclose(updated.running_mean[...], 0.0) and float(updated.running_var[...]) != 1.0
    assert jnp.array_equal(frozen(x, 1.0, update_running_stats=False), y_updated)
    assert jnp.all(frozen.running_mean[...] == 0.0) and float(frozen.running_var[...]) == 1.0
    assert jnp.array_equal(
        updated(x, 1.0, use_running_average=True, update_running_stats=False), updated(x, 1.0, use_running_average=True)
    )

    def run(update):
        bn = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)

        def body(i, acc):
            return acc + jnp.sum(bn(x, 1.0, update_running_stats=update))

        return nnx.fori_loop(0, 2, body, jnp.zeros((), dtype=x.dtype)), bn

    with pytest.raises(flax.errors.TraceContextError):
        run(True)
    out, bn = run(False)
    assert jnp.isfinite(out)
    assert jnp.all(bn.running_mean[...] == 0.0) and float(bn.running_var[...]) == 1.0


def test_bn_bfloat16_running_stats_keep_moving(cfg):
    """``param_dtype=bfloat16``: the running statistics are stored in float32, so a momentum-0.999
    EMA keeps moving (bfloat16 storage froze it once the update fell under bfloat16's resolution);
    float32 parameters keep float32 statistics."""
    manifold = cfg["make"](jnp.float32)
    bn = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype, momentum=0.999, param_dtype=jnp.bfloat16)
    assert bn.running_mean[...].dtype == jnp.float32 and bn.running_var[...].dtype == jnp.float32
    assert bn.gamma[...].dtype == jnp.bfloat16
    x = cfg["points"](jax.random.PRNGKey(2), (16, 6), 1.0, jnp.float32) * 5.0
    x = jax.vmap(manifold.proj, in_axes=(0, None))(x, 1.0)
    for _ in range(3):
        bn(x, c=1.0, use_running_average=False)
    assert float(jnp.max(jnp.abs(bn.running_mean[...]))) > 0.0
    assert float(bn.running_var[...]) != 1.0
    f32 = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    assert f32.running_mean[...].dtype == jnp.float32


def test_bn_computes_in_the_manifold_dtype(cfg):
    """float64 inputs and float64 parameters on a float32 manifold: train and eval mode return
    float32, equal to float32 inputs and parameters holding the same values. The batch mean and the
    eval-mode scale used to run in the input/parameter dtype."""
    manifold = cfg["make"](jnp.float32)
    x32 = cfg["points"](jax.random.PRNGKey(3), (16, 6), 1.0, jnp.float32)
    bn64 = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype, param_dtype=jnp.float64)
    bn32 = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype, param_dtype=jnp.float32)
    for bn in (bn64, bn32):
        bn.gamma[...] = jnp.asarray(0.8, bn.gamma[...].dtype)
    out64 = bn64(x32.astype(jnp.float64), c=1.0, use_running_average=False)
    out32 = bn32(x32, c=1.0, use_running_average=False)
    assert out64.dtype == jnp.float32
    assert jnp.array_equal(out64, out32)
    for bn in (bn64, bn32):
        bn.running_var[...] = jnp.asarray(0.37, bn.running_var[...].dtype)
        bn.running_mean[...] = jnp.asarray([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3], jnp.float32).astype(bn.running_mean[...].dtype)
    eval64 = bn64(x32.astype(jnp.float64), c=1.0, use_running_average=True)
    eval32 = bn32(x32, c=1.0, use_running_average=True)
    assert eval64.dtype == jnp.float32
    assert jnp.array_equal(eval64, eval32)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bn_train_vs_eval(cfg, dtype):
    """Train and eval outputs differ after running stats diverge from the batch."""
    manifold = cfg["make"](dtype)
    bn = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    for i in range(3):
        x_i = cfg["points"](jax.random.PRNGKey(10 + i), (16, 6), 1.0, dtype)
        _ = bn(x_i, c=1.0, use_running_average=False)

    x = cfg["points"](jax.random.PRNGKey(99), (16, 6), 1.0, dtype)
    out_train = bn(x, c=1.0, use_running_average=False)
    out_eval = bn(x, c=1.0, use_running_average=True)
    assert not jnp.allclose(out_train, out_eval)


def test_bn_nnx_view_sets_eval_mode(cfg):
    """``nnx.view(..., use_running_average=True)`` reaches the layer through ``set_view``."""
    manifold = cfg["make"](jnp.float64)
    bn = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    x = cfg["points"](jax.random.PRNGKey(2), (16, 6), 1.0, jnp.float64)
    _ = bn(x, c=1.0)
    bn_view = nnx.view(bn, use_running_average=True)
    assert bn_view.use_running_average
    assert not bn.use_running_average
    assert jnp.array_equal(bn_view(x, c=1.0), bn(x, c=1.0, use_running_average=True))


@pytest.mark.parametrize("dtype", DTYPES)
def test_bn_gradients_and_jit_matches_eager(cfg, dtype):
    """Finite gradients for (bias, gamma), and ``nnx.jit`` reproduces eager values.

    The jit leg is folded in here (was a separate shape-only ``jitted`` test):
    two freshly built layers are compared so the BatchStat mutation in the first
    call cannot make the comparison trivially unequal.
    """
    manifold = cfg["make"](dtype)
    bn = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    x = cfg["points"](jax.random.PRNGKey(3), (16, 6), 1.0, dtype)

    def loss_fn(bn):
        return jnp.sum(bn(x, c=1.0) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(bn)
    assert jnp.isfinite(loss)
    assert jnp.all(jnp.isfinite(grads.bias[...]))
    assert jnp.isfinite(grads.gamma[...])

    bn_eager = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)
    bn_jit = cfg["bn"](dim=6 + cfg["time"], dtype=manifold.dtype)

    @nnx.jit
    def forward(bn, x):
        return bn(x, c=1.0)

    out_eager = bn_eager(x, c=1.0)
    out_jit = forward(bn_jit, x)
    atol, _ = _tol(dtype)
    assert jnp.allclose(out_jit, out_eager, atol=atol)
    assert jnp.allclose(bn_jit.running_var[...], bn_eager.running_var[...], atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bn_centers_scales_and_biases(cfg, dtype):
    """``d(y_i, w) == (gamma/sqrt(var+eps)) · d(x_i, mu)`` — the whole GyroBN pipeline.

    ``y = w ⊕ ((gamma/sqrt(var+eps)) ⊗ ((⊖mu) ⊕ x))``. Gyro-translation by ``w`` is
    an isometry taking the origin to ``w``, and ``scalar_mul`` scales geodesic
    radius linearly, so the geodesic radius of the output about the bias point is
    *exactly* the scaled input radius about the batch mean. Same closed-form style
    as the RMSNorm sibling's radius oracle, and it pins all three GyroBN steps at
    once:

    * centering — the batch is deliberately gyro-translated off the origin, so
      dropping ``(⊖mu) ⊕ ·`` measures radii about the wrong point;
    * scaling — the factor is checked by value, not just for finiteness;
    * bias — the radii are measured about ``w``, not the origin.

    ``mu`` and ``var`` are recomputed here (the Lorentz centroid, taken on the
    hyperboloid lift for PV, transcribed in ``CONFIGS[...]["batch_mean"]``, variance straight from
    ``manifold.dist``), so a ``frechet_variance ≡ 0`` mutation also fails: the
    library would then use the ``min_var`` floor while the reference uses the
    true variance.
    """
    c = 1.0
    D = 6
    manifold = cfg["make"](dtype)
    bn = cfg["bn"](dim=D + cfg["time"], dtype=manifold.dtype, param_dtype=dtype)
    bn.bias[...] = jnp.array([0.2, -0.1, 0.05, 0.3, -0.25, 0.15], dtype=dtype)
    bn.gamma[...] = jnp.asarray(1.5, dtype=dtype)

    # Gyro-translate a random batch away from the origin so the batch mean is a
    # genuinely non-origin point (at the origin, centering would be a no-op).
    pts_NF = cfg["points"](jax.random.PRNGKey(12), (16, D), c, dtype)
    shift_F = manifold.expmap_0(manifold.embed_spatial_0(jnp.full((D,), 0.35, dtype=dtype)), c)
    x_NF = jax.vmap(manifold.addition, in_axes=(None, 0, None))(shift_F, pts_NF, c)

    out_NF = bn(x_NF, c=c, use_running_average=False)

    mu_F = cfg["batch_mean"](manifold, x_NF, c)
    assert float(manifold.dist_0(mu_F, c)) > 0.5  # centering is not a no-op here
    d_in_N = jax.vmap(manifold.dist, in_axes=(0, None, None))(x_NF, mu_F, c)
    var = jnp.maximum(jnp.mean(d_in_N**2), bn.min_var)
    factor = bn.gamma[...] / jnp.sqrt(var + bn.norm_eps)

    bias_pt_F = manifold.expmap_0(manifold.embed_spatial_0(bn.bias[...]), c)
    d_out_N = jax.vmap(manifold.dist, in_axes=(0, None, None))(out_NF, bias_pt_F, c)

    atol, _ = _tol(dtype)
    assert jnp.allclose(d_out_N, factor * d_in_N, atol=atol)
    # Fréchet std about the bias point is gamma (up to the eps in the denominator).
    frechet_std = jnp.sqrt(jnp.mean(d_out_N**2))
    assert jnp.allclose(frechet_std, bn.gamma[...] * jnp.sqrt(var / (var + bn.norm_eps)), atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bn_degenerate_identical_batch(cfg, dtype):
    """Identical points (var == 0) must not produce NaN and must stay on-manifold.

    Stresses the var->0 path: the scale factor ``gamma / sqrt(var + eps)`` is now
    floored at ``gamma / sqrt(min_var)`` (see ``test_bn_degenerate_batch_variance_floor``
    for the bound itself), but the origin is a fixed point of ``scalar_mul`` and the
    output is re-projected, so the result is a finite, valid manifold point (no NaN /
    no escape off the manifold). Note: unlike Euclidean BN, the gyro centering does
    not cancel to the origin in exact float, so the output is not literally the bias
    point — only finiteness and on-manifold validity are guaranteed here.
    """
    manifold = cfg["make"](dtype)
    D = 5
    bn = cfg["bn"](dim=D + cfg["time"], dtype=manifold.dtype)
    bn.bias[...] = jnp.full((D,), 0.1, dtype=bn.bias[...].dtype)

    single = cfg["points"](jax.random.PRNGKey(5), (D,), 1.0, dtype)
    x = jnp.broadcast_to(single, (12, single.shape[-1]))
    out = bn(x, c=1.0)

    assert jnp.all(jnp.isfinite(out))
    assert jnp.all(jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(out, 1.0))


@pytest.mark.parametrize("dtype", DTYPES)
def test_bn_degenerate_batch_variance_floor(cfg, dtype):
    """A collapsed (identical-point) batch floors Fréchet variance at min_var, bounding
    the scale factor (and gamma's gradient) by 1/sqrt(min_var) instead of saturating
    near 1/sqrt(eps) (eps=1e-6 -> ~1000x; min_var=1e-2 -> ~10x), and never lets a
    collapsed batch write a sub-floor value into running_var.
    """
    manifold = cfg["make"](dtype)
    D = 5
    min_var = 1e-2
    bn = cfg["bn"](dim=D + cfg["time"], dtype=manifold.dtype, min_var=min_var)

    single = cfg["points"](jax.random.PRNGKey(5), (D,), 1.0, dtype)
    x = jnp.broadcast_to(single, (12, single.shape[-1]))

    def loss_fn(bn):
        return jnp.sum(bn(x, c=1.0) ** 2)

    _, grads = nnx.value_and_grad(loss_fn)(bn)

    bound = float(jnp.abs(bn.gamma[...])) / jnp.sqrt(min_var) * 20  # generous margin
    assert jnp.abs(grads.gamma[...]) < bound
    assert bn.running_var[...] >= min_var


def test_bn_hyperboloid_float32_tracks_float64_at_scaled_radius_9():
    """Train-mode GyroBN in float32 stays accurate at scaled geodesic radius ``a = √c·d = 9``.

    Accuracy, not finiteness: on the pre-fix ``_addition`` this same configuration returns a
    perfectly finite, plausible batch of points that is 0.56 geodesic nats away from the right
    one (and NaN on other seeds), which is invisible to every other test in this file. Both legs
    are handed **bit-identical** inputs — the points are rounded to float32 and then widened for
    the float64 leg — so the only difference between them is the arithmetic precision.

    Where the radius bites: ``_addition(x, y)`` is the Lorentz boost ``Λ_x y``, and it is the
    *base point* ``x`` that sets the conditioning. GyroBN calls it twice, ``(⊖mu) ⊕ x`` and
    ``w ⊕ x_scaled``, so a far batch is not enough on its own — 32 points in random directions at
    ``a = 9`` have their Lorentz centroid back near the origin, and even the pre-fix spelling is
    accurate to 4e-7 on that. The learned gyro-bias is the base point that is genuinely far here:
    ``bias`` has spatial norm ``9/√c``, so ``w = expmap_0(bias)`` sits at ``a = 9`` and the output
    does too (measured ``a`` range 8.77 to 9.75). That is the case the ``_addition`` docstring calls
    the hot path of every gyro-bias in the library.

    Measured max geodesic error between the two legs: 7.8e-4 (bound 4e-3, ≈ 5.1x); the pre-fix
    spelling gives 0.56. Measured max relative error of the ``bias`` gradient: 1.5e-7 (bound 1e-5,
    ≈ 66x); the pre-fix spelling is 15% off.
    Evidence: ``logs/2026-09-08_hyperboloid_tangent_primitives/probe_final_configs.py``.
    """
    c, a, D, n_points = 0.5, 9.0, 16, 32
    hyp32, hyp64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=jnp.float64)
    radius = a / jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))

    dirs_ND = jax.random.normal(jax.random.PRNGKey(31), (n_points, D), dtype=jnp.float64)
    dirs_ND /= jnp.linalg.norm(dirs_ND, axis=-1, keepdims=True)
    x_NF = jax.vmap(hyp64.expmap_0, in_axes=(0, None))(hyp64.embed_spatial_0(radius * dirs_ND), c)
    x_NF_32 = jax.vmap(hyp32.proj, in_axes=(0, None))(x_NF.astype(jnp.float32), c)
    x_NF_64 = x_NF_32.astype(jnp.float64)  # same numbers, wider arithmetic

    radii_N = jax.vmap(hyp64.dist_0, in_axes=(0, None))(x_NF_64, c) * jnp.sqrt(c)
    assert jnp.allclose(radii_N, a, atol=1e-3), "inputs are not at the radius the test intends"

    bias_D = jax.random.normal(jax.random.PRNGKey(41), (D,), dtype=jnp.float64)
    bias_D = radius * bias_D / jnp.linalg.norm(bias_D)  # target mean point also at a = 9

    def build(dtype):
        bn = HyperboloidGyroBatchNorm(dim=D + 1, param_dtype=dtype, dtype=dtype)
        bn.bias[...] = bias_D.astype(dtype)
        bn.gamma[...] = jnp.asarray(1.3, dtype=dtype)
        return bn

    out_NF_32 = build(jnp.float32)(x_NF_32, c=c, use_running_average=False)
    out_NF_64 = build(jnp.float64)(x_NF_64, c=c, use_running_average=False)
    assert jnp.all(jnp.isfinite(out_NF_32))

    err_N = jax.vmap(hyp64.dist, in_axes=(0, 0, None))(out_NF_32.astype(jnp.float64), out_NF_64, c)
    assert float(jnp.max(err_N)) < 4e-3, f"float32 output is {float(jnp.max(err_N)):.3e} nats off the float64 one"

    # The gradient is the quantity that failed silently: a bias that stopped receiving a correct
    # one looks exactly like a converged bias. ``nnx.value_and_grad``, not the merged-module
    # ``jax.value_and_grad``, which raises on the running-statistic write.
    def loss_fn(bn, x):
        return jnp.sum(bn(x, c=c, use_running_average=False) ** 2)

    _, g32 = nnx.value_and_grad(lambda bn: loss_fn(bn, x_NF_32))(build(jnp.float32))
    _, g64 = nnx.value_and_grad(lambda bn: loss_fn(bn, x_NF_64))(build(jnp.float64))
    scale = jnp.max(jnp.abs(g64.bias[...]))
    rel = float(jnp.max(jnp.abs(g32.bias[...].astype(jnp.float64) - g64.bias[...])) / scale)
    assert rel < 1e-5, f"float32 bias gradient is {rel:.3e} relative off the float64 one"


def test_bn_hyperboloid_float32_tracks_float64_on_a_tight_cluster_at_scaled_radius_9():
    """The far batch of the test above, but angularly CLUSTERED — the centering's hard case.

    The test above spreads its 32 points over random directions at ``a = 9``, so their Lorentz
    centroid falls back near the origin and the centering ``(⊖mu) ⊕ x`` never cancels; what it
    stresses is the gyro-bias ``w ⊕ x``. Cluster the points instead and the mean lands *among*
    them: both operands of the centering sit at ``a = 9`` while the result is ``O(1)``, which is
    where the ambient Lorentz boost's three ``O(e^{2a})`` terms cancel identically and float32 has
    nothing left. ``HyperboloidGyroBatchNorm`` therefore centers with
    ``Hyperboloid.gyro_difference``, which reads the same result off the polar frame.

    Accuracy, not finiteness — the ambient spelling returns a perfectly plausible batch here. Both
    legs get **bit-identical** inputs (rounded to float32, then widened), so the only difference is
    the arithmetic precision.

    Angular spread is set from the target geodesic separation through
    ``cosh(sep) ≈ 1 + sinh²(a)·θ²/2``; this configuration lands at mean pairwise separation 1.84.
    Measured max geodesic error between the legs: 9.6e-4 with this centering against a bound of
    4e-3 (4.2x), where the ambient spelling gives 1.77 nats. The bias gradient goes the same way:
    7.1e-4 relative here against a bound of 1e-2 (14x), and 0.97 with the ambient centering. A
    sweep over the separation shows the gap widening as the cluster tightens — 2.14 vs 9.0e-4 nats
    at separation 1.80, 5.22 vs 4.0e-3 at 0.56 — and closing as it spreads, 1.5e-3 vs 1.8e-5 at
    11.7, which is why the shipped random-direction test above does not see it. Evidence:
    ``logs/2026-09-08_hyperboloid_tangent_primitives/step2c_gyro_bn_centering.out`` (the sweep) and
    ``step2c_committed_configs.out`` (this configuration exactly).
    """
    c, a, D, n_points, target_sep = 0.5, 9.0, 16, 32, 1.0
    hyp32, hyp64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=jnp.float64)
    radius = a / jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))

    # theta = sqrt(2(cosh(sep) - 1))/sinh(a) is the angular spread giving that geodesic separation.
    theta = jnp.sqrt(2.0 * (jnp.cosh(jnp.asarray(target_sep, dtype=jnp.float64)) - 1.0)) / jnp.sinh(a)
    k_dir, k_jitter = jax.random.split(jax.random.PRNGKey(53))
    u_D = jax.random.normal(k_dir, (D,), dtype=jnp.float64)
    u_D /= jnp.linalg.norm(u_D)
    w_ND = u_D[None, :] + (theta / jnp.sqrt(D)) * jax.random.normal(k_jitter, (n_points, D), dtype=jnp.float64)
    w_ND /= jnp.linalg.norm(w_ND, axis=-1, keepdims=True)

    x_NF = jax.vmap(hyp64.expmap_0, in_axes=(0, None))(hyp64.embed_spatial_0(radius * w_ND), c)
    x_NF_32 = jax.vmap(hyp32.proj, in_axes=(0, None))(x_NF.astype(jnp.float32), c)
    x_NF_64 = x_NF_32.astype(jnp.float64)  # same numbers, wider arithmetic

    radii_N = jax.vmap(hyp64.dist_0, in_axes=(0, None))(x_NF_64, c) * jnp.sqrt(c)
    assert jnp.allclose(radii_N, a, atol=1e-3), "inputs are not at the radius the test intends"
    seps_NN = jax.vmap(lambda p: jax.vmap(hyp64.dist, in_axes=(0, None, None))(x_NF_64, p, c))(x_NF_64)
    assert 1.0 < float(jnp.mean(seps_NN)) < 3.0, "the batch is not the tight cluster the test intends"

    bias_D = 0.2 * jax.random.normal(jax.random.PRNGKey(61), (D,), dtype=jnp.float64)

    def build(dtype):
        bn = HyperboloidGyroBatchNorm(dim=D + 1, param_dtype=dtype, dtype=dtype)
        bn.bias[...] = bias_D.astype(dtype)
        bn.gamma[...] = jnp.asarray(1.3, dtype=dtype)
        return bn

    out_NF_32 = build(jnp.float32)(x_NF_32, c=c, use_running_average=False)
    out_NF_64 = build(jnp.float64)(x_NF_64, c=c, use_running_average=False)
    assert jnp.all(jnp.isfinite(out_NF_32))

    err_N = jax.vmap(hyp64.dist, in_axes=(0, 0, None))(out_NF_32.astype(jnp.float64), out_NF_64, c)
    assert float(jnp.max(err_N)) < 4e-3, f"float32 output is {float(jnp.max(err_N)):.3e} nats off the float64 one"

    def loss_fn(bn, x):
        return jnp.sum(bn(x, c=c, use_running_average=False) ** 2)

    _, g32 = nnx.value_and_grad(lambda bn: loss_fn(bn, x_NF_32))(build(jnp.float32))
    _, g64 = nnx.value_and_grad(lambda bn: loss_fn(bn, x_NF_64))(build(jnp.float64))
    rel = float(jnp.max(jnp.abs(g32.bias[...].astype(jnp.float64) - g64.bias[...])) / jnp.max(jnp.abs(g64.bias[...])))
    assert rel < 1e-2, f"float32 bias gradient is {rel:.3e} relative off the float64 one"


def test_bn_pv_float32_tracks_float64_on_a_tight_cluster_at_scaled_radius_9():
    """The PV twin of the hyperboloid tight-cluster test above -- the centering's hard case.

    PV gyroaddition *is* the spatial part of the Lorentz boost (see
    ``ProperVelocity._addition``), so a clustered far batch puts
    ``PVGyroBatchNorm``'s centering in exactly the regime the hyperboloid one is in:
    the batch mean lands *among* the points, both operands sit at ``a = 9`` and the
    result is ``O(1)``, where the boost's three ``O(e^{2a})`` terms cancel identically.
    ``PVGyroBatchNorm`` therefore centres with
    :meth:`ProperVelocity.gyro_difference`.

    Accuracy, not finiteness -- the ambient spelling returns a perfectly plausible batch here.
    Both legs get **bit-identical** inputs (rounded to float32, then widened), so the only
    difference is the arithmetic precision.

    Measured on this configuration (mean pairwise separation 1.84) with the Lorentz-centroid batch
    mean, on the CPU: max geodesic error between the legs 8.0e-4 against a bound of 2.6e-3 (3.3x);
    max relative error of ``∂loss/∂bias`` 6.0e-4 against a bound of 2e-3 (3.3x)
    (``logs/2026-09-29_follow-ups/1b_gyrobn/gyrobn_pv_mean.log``, section D). The previous
    log-Euclidean mean gave 6.3e-4 / 4.9e-4 on the CPU and 5.7e-4 / 4.7e-4 on an A100
    (``logs/2026-09-08_hyperboloid_tangent_primitives/step2c_pv_new_test_measurements{,_gpu}.out``,
    section 4). With that mean and the base class's ambient centering the configuration gives 2.75 nats and
    a bias gradient 6.7 relative off at ``a = 9``, and 10.9 nats / 2.9e+4 at ``a = 12``; the
    spread batch (random directions, mean back near the origin) is 3.4e-7 either way, which is why
    a far batch alone does not see this
    (``step2c_pv_gyro_difference_accuracy.out``, section B).
    """
    c, a, D, n_points, target_sep = 0.5, 9.0, 16, 32, 1.0
    pv64 = ProperVelocity(dtype=jnp.float64)

    # theta = sqrt(2(cosh(sep) - 1))/sinh(a) is the angular spread giving that geodesic separation.
    theta = jnp.sqrt(2.0 * (jnp.cosh(jnp.asarray(target_sep, dtype=jnp.float64)) - 1.0)) / jnp.sinh(a)
    k_dir, k_jitter = jax.random.split(jax.random.PRNGKey(53))
    u_D = jax.random.normal(k_dir, (D,), dtype=jnp.float64)
    u_D /= jnp.linalg.norm(u_D)
    w_ND = u_D[None, :] + (theta / jnp.sqrt(D)) * jax.random.normal(k_jitter, (n_points, D), dtype=jnp.float64)
    w_ND /= jnp.linalg.norm(w_ND, axis=-1, keepdims=True)

    # PV coordinates: scaled radius a means ||x|| = sinh(a)/sqrt(c).
    x_ND = (jnp.sinh(jnp.asarray(a, dtype=jnp.float64)) / jnp.sqrt(c)) * w_ND
    x_ND_32 = x_ND.astype(jnp.float32)
    x_ND_64 = x_ND_32.astype(jnp.float64)  # same numbers, wider arithmetic

    radii_N = jax.vmap(pv64.dist_0, in_axes=(0, None))(x_ND_64, c) * jnp.sqrt(c)
    assert jnp.allclose(radii_N, a, atol=1e-3), "inputs are not at the radius the test intends"
    seps_NN = jax.vmap(lambda p: jax.vmap(pv64.dist, in_axes=(0, None, None))(x_ND_64, p, c))(x_ND_64)
    assert 1.0 < float(jnp.mean(seps_NN)) < 3.0, "the batch is not the tight cluster the test intends"

    bias_D = 0.2 * jax.random.normal(jax.random.PRNGKey(61), (D,), dtype=jnp.float64)

    def build(dtype):
        bn = PVGyroBatchNorm(dim=D, param_dtype=dtype, dtype=dtype)
        bn.bias[...] = bias_D.astype(dtype)
        bn.gamma[...] = jnp.asarray(1.3, dtype=dtype)
        return bn

    out_ND_32 = build(jnp.float32)(x_ND_32, c=c, use_running_average=False)
    out_ND_64 = build(jnp.float64)(x_ND_64, c=c, use_running_average=False)
    assert jnp.all(jnp.isfinite(out_ND_32))

    err_N = jax.vmap(pv64.dist, in_axes=(0, 0, None))(out_ND_32.astype(jnp.float64), out_ND_64, c)
    assert float(jnp.max(err_N)) < 2.6e-3, f"float32 output is {float(jnp.max(err_N)):.3e} nats off the float64 one"

    def loss_fn(bn, x):
        return jnp.sum(bn(x, c=c, use_running_average=False) ** 2)

    _, g32 = nnx.value_and_grad(lambda bn: loss_fn(bn, x_ND_32))(build(jnp.float32))
    _, g64 = nnx.value_and_grad(lambda bn: loss_fn(bn, x_ND_64))(build(jnp.float64))
    rel = float(jnp.max(jnp.abs(g32.bias[...].astype(jnp.float64) - g64.bias[...])) / jnp.max(jnp.abs(g64.bias[...])))
    assert rel < 2e-3, f"float32 bias gradient is {rel:.3e} relative off the float64 one"


def test_bn_pv_output_frechet_mean_sits_at_the_bias():
    """Train-mode PV GyroBN puts the output's Fréchet mean at the bias point, with spread ``gamma``.

    The batch is ``ctr ⊕ expmap_0(v_i)``: 256 points of spread ≈ 1 around a centre at distance 2
    from the origin (``c = 1``, ``D = 16``). The oracle is the Karcher-iteration Fréchet mean,
    asserted converged; ``step_size=0.5`` because the default step 1 stalls at output spread 2
    (residual 0.50 after 500 iterations). Gyro-translation by the bias is an isometry, so the drift
    is measured from ``expmap_0(bias)``.

    Measured: drift 2.9e-3 (bound 2e-2) and spread 0.999994 (bound 1e-3) with the Lorentz
    centroid; the previous log-Euclidean mean gives drift 0.35 and spread 0.92, and is asserted to
    fail the drift bound so the test cannot pass vacuously
    (``logs/2026-09-29_follow-ups/1b_gyrobn/gyrobn_pv_mean.log``, sections E and G).
    """
    c, D, N, R, s = 1.0, 16, 256, 2.0, 1.0
    pv = ProperVelocity(dtype=jnp.float64)
    k_dir, k_pts, k_bias = jax.random.split(jax.random.PRNGKey(7), 3)
    u_D = jax.random.normal(k_dir, (D,), dtype=jnp.float64)
    u_D /= jnp.linalg.norm(u_D)
    ctr_D = pv.expmap_0(R * u_D, c)
    v_ND = (s / jnp.sqrt(D)) * jax.random.normal(k_pts, (N, D), dtype=jnp.float64)
    pts_ND = jax.vmap(pv.expmap_0, in_axes=(0, None))(v_ND, c)
    x_ND = jax.vmap(pv.addition, in_axes=(None, 0, None))(ctr_D, pts_ND, c)
    bias_D = 0.3 * jax.random.normal(k_bias, (D,), dtype=jnp.float64)
    bias_pt_D = pv.expmap_0(bias_D, c)

    def drift_and_spread(bn_cls):
        bn = bn_cls(dim=D, dtype=pv.dtype, param_dtype=jnp.float64)
        bn.bias[...] = bias_D
        y_ND = bn(x_ND, c=c, use_running_average=False)
        m_D = frechet_mean(y_ND, pv, c, step_size=0.5, max_iters=500, tol=1e-12)
        grad_D = jnp.mean(jax.vmap(pv.logmap, in_axes=(0, None, None))(y_ND, m_D, c), axis=0)
        assert float(pv.tangent_norm(grad_D, m_D, c)) < 1e-10, "the Fréchet-mean oracle did not converge"
        d_N = jax.vmap(pv.dist, in_axes=(0, None, None))(y_ND, m_D, c)
        return float(pv.dist(m_D, bias_pt_D, c)), float(jnp.sqrt(jnp.mean(d_N**2)))

    drift, spread = drift_and_spread(PVGyroBatchNorm)
    assert drift < 2e-2, f"output Fréchet mean is {drift:.3e} from the bias point"
    assert abs(spread - 1.0) < 1e-3, f"output spread is {spread:.6f}, gamma is 1"

    drift_old, _ = drift_and_spread(_LogEuclideanPVGyroBatchNorm)
    assert drift_old > 2e-2, f"negative control: the log-Euclidean mean drifts only {drift_old:.3e}"


# ----------------------------------------------------------------------------
# The one-frame train/eval path (1.7) against the composition it replaced
# ----------------------------------------------------------------------------

BN_MODELS = ["hyperboloid", "pv"]


def _layer_manifold(layer, x):
    """The manifold a layer computes on for the input ``x`` (the layers build it at call time)."""
    return layer._manifold_cls(dtype=jnp.result_type(x) if layer.dtype is None else layer.dtype)


def _bn_composition(bn, x_NF, c, use_running_average, gamma=None, bias=None):
    """The 1.6 ``_GyroBatchNormBase.__call__``: ``frechet_variance``, ``gyro_difference``, ``scalar_mul``,
    ``addition``, ``proj``. Returns the output and the running statistics it would store."""
    m = _layer_manifold(bn, x_NF)
    gamma = bn.gamma[...] if gamma is None else gamma
    bias = bn.bias[...] if bias is None else bias
    if use_running_average:
        mu_F = m.expmap_0(m.embed_spatial_0(bn.running_mean[...]), c)
        var = floor_at(bn.running_var[...], bn.min_var)
        new_mean_D, new_var = bn.running_mean[...], bn.running_var[...]
    else:
        mu_F = bn._batch_mean(m, x_NF, c)
        var = floor_at(frechet_variance(x_NF, mu_F, m, c), bn.min_var)
        new_mean_D = bn.momentum * bn.running_mean[...] + (1.0 - bn.momentum) * bn._lower(m.logmap_0(mu_F, c))
        new_var = bn.momentum * bn.running_var[...] + (1.0 - bn.momentum) * var
    x_cent_NF = jax.vmap(m.gyro_difference, in_axes=(None, 0, None))(mu_F, x_NF, c)
    factor = m._cast(gamma) / jnp.sqrt(m._cast(var) + bn.norm_eps)
    x_scaled_NF = jax.vmap(m.scalar_mul, in_axes=(None, 0, None))(factor, x_cent_NF, c)
    bias_pt_F = m.expmap_0(m.embed_spatial_0(bias), c)
    x_out_NF = jax.vmap(m.addition, in_axes=(None, 0, None))(bias_pt_F, x_scaled_NF, c)
    return jax.vmap(m.proj, in_axes=(0, None))(x_out_NF, c), new_mean_D, new_var


def _bn_cluster(model, a, spread, n, dim, c, dtype, seed):
    """``n`` points within ``spread`` (geodesic, scaled) of a centre at scaled radius ``a``, built in float64."""
    key_c, key_d = jax.random.split(jax.random.PRNGKey(seed))
    centre_D = np.array(jax.random.normal(key_c, (dim,), dtype=jnp.float64))
    centre_D *= a / np.sqrt(c) / np.linalg.norm(centre_D)
    m64 = Hyperboloid(dtype=jnp.float64)
    centre_A = m64.expmap_0(m64.embed_spatial_0(jnp.asarray(centre_D)), c)
    steps_ND = np.array(jax.random.normal(key_d, (n, dim), dtype=jnp.float64)) * spread / np.sqrt(c) / np.sqrt(dim)
    tangent_NA = jax.vmap(m64.ptransp_0, in_axes=(0, None, None))(
        jax.vmap(m64.embed_spatial_0)(jnp.asarray(steps_ND)), centre_A, c
    )
    x_NA = jax.vmap(m64.expmap, in_axes=(0, None, None))(tangent_NA, centre_A, c)
    x_NF = x_NA if model == "hyperboloid" else x_NA[:, 1:]
    return jnp.asarray(x_NF, dtype=dtype)


# The jitted float32 layer's error against float64 in train mode at scaled radius 9, c = 0.1 (relative to the row's
# largest coordinate or 1). Most of it is the far-form centring's float32 rounding (about eps * sinh(a)); the
# centring and the batch mean (`hyperboloid_midpoint`) are code the layer and the composition share, so the ratio
# check against the jitted composition cannot see an error there grow. This direct bound keeps a doubled error
# failing. Measured at this test's input with jax 0.12.1 (`logs/2026-12-11_v2.0-final-pass/3_tests`):
# CPU 4.17e-4 (hyperboloid) and 1.452e-3 (PV), bounds 1.44 times that;
# A100 4.856e-4 (hyperboloid; 4.821e-4 in some processes) and 2.910e-3 (PV) in every one of 15 processes, under load,
# idle and with the fusion autotuner off, bounds 1.5 times that.
_BN_JIT_FAR_BOUND = {
    False: {"hyperboloid": 6e-4, "pv": 2.1e-3},
    True: {"hyperboloid": 7.3e-4, "pv": 4.4e-3},
}


@pytest.mark.parametrize("use_running_average", [False, True], ids=["train", "eval"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("model", BN_MODELS)
def test_bn_one_frame_matches_the_composition(model, dtype, use_running_average, on_gpu):
    """One frame per point equals ``frechet_variance`` + ``gyro_difference`` + ``scalar_mul`` + ``addition`` + ``proj``.

    Clusters of spread 0.05 to 2 centred at scaled radius 0 to 9 (the Cartesian near-origin branch and the polar
    frame), ``c`` 0.1 and 1, gain 1.3, a nonzero bias, a running mean and variance away from their init; output and
    stored running statistics (kept in at least float32), eager and under jit. Both are compared with the composition
    in float64 on the same inputs; float32 may be as far from it as the matching (eager or jitted) float32 composition
    is (times 1.25). Comparing jitted layer against jitted composition avoids a platform-specific constant: at scaled
    radius 9, ``c = 0.1`` in train mode, CPU and A100 draw different float32 rounding errors (1.45e-3 vs 2.91e-3 on
    PV), while layer/composition stays within 0.93-1.03x on both backends.

    That ratio cannot see an error the layer and the composition share (the centring, the batch mean). The jitted
    layer in train mode at scaled radius 9, ``c = 0.1`` is therefore also bounded against float64 directly
    (``_BN_JIT_FAR_BOUND``, with a separate A100 bound from ``on_gpu``), so a doubled error fails there whichever
    code it comes from.

    The float64 tolerance is 4e-12 on CPU (measured maximum 2.5e-12, at scaled radius 9). On an A100 the jitted
    layer at scaled radius 9, ``c = 1`` takes one of a few values per process, up to 3.9e-12 alone and 5.04e-12
    inside a loaded test run, so the GPU tolerance is 1e-11.
    """
    cfg = CONFIGS[model]
    tol = 1e-5 if dtype == jnp.float32 else (1e-11 if on_gpu else 4e-12)
    for c in (0.1, 1.0):
        for a, spread in ((0.0, 0.05), (0.02, 0.01), (1.0, 0.5), (4.0, 2.0), (9.0, 0.3)):
            x_NF = _bn_cluster(model, a, spread, 12, 5, c, dtype, seed=int(10 * a) + int(10 * c))
            layers = []
            for dt in (dtype, jnp.float64):
                bn = cfg["bn"](dim=5 + cfg["time"], dtype=dt)
                bn.gamma[...] = jnp.asarray(1.3, dtype=bn.gamma[...].dtype)
                bn.bias[...] = jnp.asarray(np.linspace(-0.2, 0.3, 5), dtype=bn.bias[...].dtype)
                bn.running_mean[...] = jnp.asarray(np.linspace(0.3, -0.1, 5), dtype=bn.running_mean[...].dtype)
                bn.running_var[...] = jnp.asarray(0.7, dtype=bn.running_var[...].dtype)
                layers.append(bn)
            bn, bn64 = layers
            ref_NF, ref_mean_D, ref_var = _bn_composition(bn64, jnp.asarray(x_NF, jnp.float64), c, use_running_average)
            ref_NF = np.asarray(ref_NF)
            scale_N = np.maximum(1.0, np.max(np.abs(ref_NF), axis=-1))
            stats_before = (bn.running_mean[...], bn.running_var[...])
            for jit in (False, True):
                allowed = tol
                if dtype == jnp.float32:
                    bn.running_mean[...], bn.running_var[...] = stats_before
                    if jit:
                        comp_NF = np.asarray(
                            nnx.jit(lambda bn, x, c: _bn_composition(bn, x, c, use_running_average)[0])(bn, x_NF, c),
                            np.float64,
                        )
                    else:
                        comp_NF = np.asarray(_bn_composition(bn, x_NF, c, use_running_average)[0], np.float64)
                    allowed = max(tol, 1.25 * float(np.max(np.max(np.abs(comp_NF - ref_NF), axis=-1) / scale_N)))
                bn.running_mean[...], bn.running_var[...] = stats_before  # each call starts from the same statistics
                if jit:
                    out_NF = nnx.jit(lambda bn, x, c: bn(x, c=c, use_running_average=use_running_average))(bn, x_NF, c)
                else:
                    out_NF = bn(x_NF, c=c, use_running_average=use_running_average)
                assert out_NF.dtype == dtype
                err_N = np.max(np.abs(np.asarray(out_NF, dtype=np.float64) - ref_NF), axis=-1)
                where = (c, a, spread, jit, float(np.max(err_N / scale_N)))
                assert np.all(err_N <= allowed * scale_N), (*where, allowed)
                if dtype == jnp.float32 and not use_running_average and jit and (c, a) == (0.1, 9.0):
                    far = _BN_JIT_FAR_BOUND[on_gpu][model]
                    assert np.all(err_N <= far * scale_N), (*where, far)
                # The statistics are stored in at least float32: compare against the reference as stored.
                stat_dtype = bn.running_mean[...].dtype
                stat_tol = max(tol, 4 * float(jnp.finfo(stat_dtype).eps))
                for got, want in ((bn.running_mean[...], ref_mean_D), (bn.running_var[...], ref_var)):
                    want = np.asarray(jnp.asarray(want, stat_dtype), np.float64)
                    assert np.allclose(np.asarray(got, np.float64), want, rtol=stat_tol, atol=stat_tol), where


def _bn_loss_fn(model, dtype, one_frame, use_running_average):
    """``(s, gamma, bias, c) -> <w, out>`` through the layer or the 1.6 composition, float64-jitted.

    The input is the spatial part ``s``; a hyperboloid point gets its time slot ``sqrt(1/c + |s|^2)`` here, as an
    upstream layer forms it. The ambient gradient's component normal to the sheet is not defined by the layer's
    values (the one-frame path and the composition read the time slot differently off the sheet,
    ``logs/2026-12-04_v1.7/C-norms/n2_ambient_split.out``); the derivative along the sheet is.
    """
    cfg = CONFIGS[model]
    manifold = cfg["make"](dtype)

    def loss(s_ND, gamma, bias, c):
        if cfg["time"]:
            x_NF = jnp.concatenate([jnp.sqrt(1 / c + jnp.sum(s_ND**2, axis=-1, keepdims=True)), s_ND], axis=-1)
        else:
            x_NF = s_ND
        bn = cfg["bn"](dim=bias.shape[0] + cfg["time"], dtype=manifold.dtype, param_dtype=dtype)  # built at this trace level
        bn.running_mean[...] = jnp.linspace(0.3, -0.1, bias.shape[0], dtype=dtype)
        bn.running_var[...] = jnp.asarray(0.7, dtype=dtype)
        if one_frame:
            bn.gamma[...] = gamma
            bn.bias[...] = bias
            out_NF = bn(x_NF, c=c, use_running_average=use_running_average)
        else:
            out_NF = _bn_composition(bn, x_NF, c, use_running_average, gamma=gamma, bias=bias)[0]
        w_NF = jnp.cos(jnp.arange(out_NF.size, dtype=dtype)).reshape(out_NF.shape)
        return jnp.sum(w_NF * out_NF)

    return jax.jit(loss)


def _bn_batch(model, batch, c, dtype):
    """Spatial parts of the four-point batches the derivative tests use."""
    t = CONFIGS[model]["time"]
    if batch == "coincident":
        return jnp.broadcast_to(_bn_cluster(model, 1.2, 0.0, 1, 3, c, dtype, seed=1)[:, t:], (4, 3))
    if batch == "origin":
        return _bn_cluster(model, 0.0, 0.0, 4, 3, c, dtype, seed=2)[:, t:]
    s_ND = _bn_cluster(model, 1.5, 0.8, 4, 3, c, dtype, seed=3)[:, t:]
    return s_ND.at[0].set(0.0) if batch == "mixed" else s_ND


BN_BATCHES = ["coincident", "origin", "spread", "mixed"]


@pytest.mark.parametrize("use_running_average", [False, True], ids=["train", "eval"])
@pytest.mark.parametrize("batch", BN_BATCHES)
@pytest.mark.parametrize("model", BN_MODELS)
def test_bn_one_frame_gradients_match_finite_differences(model, batch, use_running_average):
    """Gradients in the input (its spatial part), the gain, the shift and ``c`` at a coincident batch, at the origin,
    at a spread batch and at a spread batch with one point at the origin: central differences of float64 values, and
    the composition's autodiff, agree with the layer's.

    At a coincident batch every centred point is the origin (the series of the scaling factor and a floored
    variance); at the origin batch the mean is the origin (the Cartesian centring branch).
    """
    dtype = jnp.float64
    c = 0.7
    args = (
        _bn_batch(model, batch, c, dtype),
        jnp.asarray(1.3, dtype),
        jnp.asarray([0.2, -0.1, 0.05], dtype),
        jnp.asarray(c, dtype),
    )
    new = _bn_loss_fn(model, dtype, True, use_running_average)
    old = _bn_loss_fn(model, dtype, False, use_running_average)
    grads_new = jax.grad(new, argnums=(0, 1, 2, 3))(*args)
    grads_old = jax.grad(old, argnums=(0, 1, 2, 3))(*args)
    h = 1e-6
    for i, (g_new, g_old) in enumerate(zip(grads_new, grads_old, strict=True)):
        flat = np.asarray(args[i], np.float64).reshape(-1)
        fd = np.empty_like(flat)
        for k in range(flat.size):
            plus, minus = flat.copy(), flat.copy()
            plus[k] += h
            minus[k] -= h
            args_p, args_m = list(args), list(args)
            args_p[i] = jnp.asarray(plus.reshape(np.shape(args[i])), dtype)
            args_m[i] = jnp.asarray(minus.reshape(np.shape(args[i])), dtype)
            fd[k] = (float(new(*args_p)) - float(new(*args_m))) / (2 * h)
        g_new = np.asarray(g_new, np.float64).reshape(-1)
        g_old = np.asarray(g_old, np.float64).reshape(-1)
        scale = 1.0 + np.max(np.abs(fd))
        assert np.all(np.isfinite(g_new)), (i, g_new)
        assert np.max(np.abs(g_new - fd)) <= 1e-6 * scale, (i, g_new, fd)
        assert np.max(np.abs(g_new - g_old)) <= 1e-11 * scale, (i, g_new, g_old)


@pytest.mark.parametrize("use_running_average", [False, True], ids=["train", "eval"])
@pytest.mark.parametrize("batch", BN_BATCHES)
@pytest.mark.parametrize("model", BN_MODELS)
def test_bn_one_frame_second_derivatives(model, batch, use_running_average):
    """Mixed ``∂²L/∂c∂s``, ``∂²L/∂gamma∂s`` and pure ``∂²L/∂s²`` (along fixed directions) against central differences
    of the layer's own gradient and against the composition's autodiff, float64.

    At a batch with one point exactly at the origin, ``dist``'s pure second derivative is ~1e15, which the 1.6
    variance used and the layer does not, so there the layer is not held to the composition.
    """
    dtype = jnp.float64
    c0 = 0.7
    s_ND = _bn_batch(model, batch, c0, dtype)
    gamma, bias_D, c = jnp.asarray(1.3, dtype), jnp.asarray([0.2, -0.1, 0.05], dtype), jnp.asarray(c0, dtype)
    rng = np.random.default_rng(0)
    u_ND = jnp.asarray(rng.normal(size=s_ND.shape), dtype)
    v_ND = jnp.asarray(rng.normal(size=s_ND.shape), dtype)
    h = 1e-5

    def quantities(loss, with_fd):
        grad_s = jax.grad(loss)

        def gs_u(s, g, c):
            return jnp.sum(grad_s(s, g, bias_D, c) * u_ND)

        ad = {
            "d_cx": float(jax.grad(gs_u, 2)(s_ND, gamma, c)),
            "d_gx": float(jax.grad(gs_u, 1)(s_ND, gamma, c)),
            "d_xx": float(jnp.sum(jax.jvp(lambda s: grad_s(s, gamma, bias_D, c), (s_ND,), (v_ND,))[1] * u_ND)),
        }
        if not with_fd:
            return ad, None
        fd = {
            "d_cx": float(gs_u(s_ND, gamma, c + h) - gs_u(s_ND, gamma, c - h)) / (2 * h),
            "d_gx": float(gs_u(s_ND, gamma + h, c) - gs_u(s_ND, gamma - h, c)) / (2 * h),
            "d_xx": float(gs_u(s_ND + h * v_ND, gamma, c) - gs_u(s_ND - h * v_ND, gamma, c)) / (2 * h),
        }
        return ad, fd

    ad_new, fd = quantities(_bn_loss_fn(model, dtype, True, use_running_average), with_fd=True)
    ad_old, _ = quantities(_bn_loss_fn(model, dtype, False, use_running_average), with_fd=False)
    for k in ("d_cx", "d_gx", "d_xx"):
        assert np.isfinite(ad_new[k]), (k, ad_new)
        broken_dist = batch == "mixed" and not use_running_average and k == "d_xx"
        assert abs(ad_new[k] - fd[k]) <= 1e-7 * (1 + abs(fd[k])), (k, ad_new[k], fd[k])
        if not broken_dist:
            assert abs(ad_new[k] - ad_old[k]) <= 1e-12 * (1 + abs(ad_old[k])), (k, ad_new[k], ad_old[k])


# (c, radius): c·radius² below the series seam 1/16, and one closed-form case far above it. Just above the seam the
# closed form's float32 derivative in c still cancels (up to ~1e-5 relative), which this test does not cover.
BN_VARIANCE_DC_CASES = [
    (1.0, 1e-3),
    (1e-2, 1e-3),
    (1e-2, 0.37),
    (1e-4, 0.37),
    (1e-6, 0.37),
    (1e-4, 3.0),
    (1e-6, 3.0),
    (1.0, 3.0),
]


@pytest.mark.parametrize(("c", "radius"), BN_VARIANCE_DC_CASES)
def test_bn_variance_term_float32_derivative_in_c_matches_float64(c, radius):
    """The batch variance's per-row term ``d₀²`` keeps its float32 derivative in ``c`` at a small ``c·‖x_s‖²``.

    ``(asinh(√c·‖x_s‖)/√c)²`` makes that derivative a difference of two nearly equal terms (1.6e-2 relative error at
    ``c = 1e-4``, radius 0.37), and so does ``z²·arsinhc(z²)²/c``; ``‖x_s‖²·arsinhc(c·‖x_s‖²)²`` does not. Compared with
    float64 at the same stored float32 point.
    """
    x_D = np.asarray(np.linspace(-1.0, 0.8, 8), np.float32)
    x_D = (x_D / np.linalg.norm(x_D) * radius).astype(np.float32)

    def term(x, cc):
        a_N1, z_sq_N1, _, sq_N1 = _sinh_ray(x[None], cc)
        return _sq_radius(a_N1, z_sq_N1, sq_N1, cc)[0, 0]

    g32 = float(jax.grad(term, argnums=1)(jnp.asarray(x_D, jnp.float32), jnp.asarray(c, jnp.float32)))
    g64 = float(jax.grad(term, argnums=1)(jnp.asarray(x_D, jnp.float64), jnp.asarray(c, jnp.float64)))
    assert abs(g32 - g64) <= 2e-6 * abs(g64), (g32, g64)


# ============================================================================
# Gyro radial RMSNorm
# ============================================================================


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", RMS_DIMS, ids=RMS_DIM_IDS)
@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
def test_rms_radius_normalization(cfg_rms, dim, gamma, dtype):
    """Core property: ``scalar_mul`` sends each radius to ``gamma * r / (r + eps)``.

    The eps regularizer makes the target ``gamma * r / (r + eps)`` rather than exactly
    ``gamma`` (a ~gamma*eps/r shortfall, negligible for r >> eps). Asserting against
    the exact target validates the radial-scaling math to full f64 precision. This is
    the test that proves Möbius (Poincaré) and Lorentz/PV ``scalar_mul`` scale geodesic
    radius identically.

    The shape / on-manifold assertions of the old ``test_rms_shape_and_on_manifold``
    are folded in: a radius oracle that also checks the output is a valid point of
    the right shape subsumes it. The dim axis is {2, 10} — the radial rescale is a
    scalar operation, so extra feature widths only duplicate items.
    """
    manifold = cfg_rms["make"](dtype)
    rms = cfg_rms["rms"](dim=dim + cfg_rms["time"], dtype=manifold.dtype)
    rms.gamma[...] = jnp.asarray(gamma, dtype=rms.gamma[...].dtype)
    x = cfg_rms["points"](jax.random.PRNGKey(7), (16, dim), 1.0, dtype)

    out = rms(x, c=1.0)
    assert out.shape == x.shape
    assert jnp.all(jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(out, 1.0))

    r_in = jax.vmap(manifold.dist_0, in_axes=(0, None))(x, 1.0)
    radii = jax.vmap(manifold.dist_0, in_axes=(0, None))(out, 1.0)
    expected = gamma * r_in / (r_in + rms.norm_eps)
    atol, _ = _tol(dtype)
    assert jnp.allclose(radii, expected, atol=atol)


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("input_radius", [1e-4, 1e-2])
def test_rms_radius_normalization_from_a_tiny_input_radius_float32(gamma, input_radius):
    """Samples inside the old float32 ``dist_0`` floor still normalize to ``gamma``.

    ``HyperboloidGyroRMSNorm`` divides by ``dist_0(x)``. The pre-fix ``acosh`` arm reported
    1.5441e-3 for *every* float32 radius below that, so a batch at radius 1e-4 was rescaled by a
    factor ~15x too small and came out at ~0.065·gamma instead of gamma; at 1e-2 the ``x₀``
    resolution alone cost ~5e-4 relative. Float32 only — this is a float32 failure mode.

    ``eps`` is set to 1e-9 rather than the 1e-6 default so the regularizer's deliberate
    ``gamma·r/(r + eps)`` shortfall (1% at r = 1e-4 with the default) does not mask the effect
    under test; the exact target is asserted as well, exactly as in ``test_rms_radius_normalization``.
    """
    dtype = jnp.float32
    manifold = Hyperboloid(dtype=dtype)
    rms = HyperboloidGyroRMSNorm(dim=9, norm_eps=1e-9, dtype=manifold.dtype)
    rms.gamma[...] = jnp.asarray(gamma, dtype=rms.gamma[...].dtype)

    # Points at an exact geodesic radius: expmap_0 of a tangent vector of that spatial norm.
    directions_ND = jax.random.normal(jax.random.PRNGKey(21), (16, 8), dtype=dtype)
    directions_ND /= jnp.linalg.norm(directions_ND, axis=-1, keepdims=True)
    v_NA = manifold.embed_spatial_0(input_radius * directions_ND)
    x_NA = jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_NA, 1.0)

    out_NA = rms(x_NA, 1.0)
    assert jnp.all(jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(out_NA, 1.0))

    r_in_N = jax.vmap(manifold.dist_0, in_axes=(0, None))(x_NA, 1.0)
    radii_N = jax.vmap(manifold.dist_0, in_axes=(0, None))(out_NA, 1.0)

    assert jnp.allclose(r_in_N, input_radius, rtol=1e-4), "input radius is not what the test intends"
    assert jnp.allclose(radii_N, gamma, rtol=1e-4)
    assert jnp.allclose(radii_N, gamma * r_in_N / (r_in_N + rms.norm_eps), rtol=1e-4)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_batch_independence(cfg_rms, dtype):
    """A point's output is identical whether normalized alone or inside a batch."""
    manifold = cfg_rms["make"](dtype)
    rms = cfg_rms["rms"](dim=6 + cfg_rms["time"], dtype=manifold.dtype)
    batch = cfg_rms["points"](jax.random.PRNGKey(8), (10, 6), 1.0, dtype)

    out_batch = rms(batch, c=1.0)
    out_single = rms(batch[3:4], c=1.0)
    atol, _ = _tol(dtype)
    assert jnp.allclose(out_single[0], out_batch[3], atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_no_batch_state(cfg_rms, dtype):
    """RMSNorm holds no running statistics (no nnx.BatchStat leaves)."""
    manifold = cfg_rms["make"](dtype)
    rms = cfg_rms["rms"](dim=6 + cfg_rms["time"], dtype=manifold.dtype)
    batch_stats = nnx.state(rms, nnx.BatchStat)
    assert len(jax.tree.leaves(batch_stats)) == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_use_bias(cfg_rms, dtype):
    """use_bias=True applies a learned gyro-bias and keeps gradients finite."""
    manifold = cfg_rms["make"](dtype)
    rms = cfg_rms["rms"](dim=6 + cfg_rms["time"], dtype=manifold.dtype, use_bias=True)
    rms.bias[...] = jnp.full((6,), 0.1, dtype=rms.bias[...].dtype)
    x = cfg_rms["points"](jax.random.PRNGKey(9), (8, 6), 1.0, dtype)

    rms_nobias = cfg_rms["rms"](dim=6 + cfg_rms["time"], dtype=manifold.dtype, use_bias=False)
    out_bias = rms(x, c=1.0)
    out_nobias = rms_nobias(x, c=1.0)
    assert out_bias.shape == x.shape
    assert not jnp.allclose(out_bias, out_nobias)  # bias shifts the output

    def loss_fn(rms):
        return jnp.sum(rms(x, c=1.0) ** 2)

    _, grads = nnx.value_and_grad(loss_fn)(rms)
    assert jnp.all(jnp.isfinite(grads.bias[...]))
    assert jnp.isfinite(grads.gamma[...])


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_gradients_and_jit(cfg_rms, dtype):
    """Finite gradient for gamma, and the jitted forward reproduces eager values.

    RMSNorm is stateless, so the jit leg can be the strict ``jitted == eager``
    comparison rather than the old shape-and-finiteness check.
    """
    manifold = cfg_rms["make"](dtype)
    rms = cfg_rms["rms"](dim=6 + cfg_rms["time"], dtype=manifold.dtype)
    x = cfg_rms["points"](jax.random.PRNGKey(11), (8, 6), 1.0, dtype)

    def loss_fn(rms):
        return jnp.sum(rms(x, c=1.0) ** 2)

    _, grads = nnx.value_and_grad(loss_fn)(rms)
    assert jnp.isfinite(grads.gamma[...])

    @nnx.jit
    def forward(rms, x):
        return rms(x, c=1.0)

    out_eager = rms(x, c=1.0)
    out = forward(rms, x)
    assert out.shape == x.shape
    assert jnp.allclose(out, out_eager, atol=_tol(dtype)[0])


@pytest.mark.parametrize("use_bias", [False, True], ids=["no_bias", "bias"])
def test_rms_rejects_wrong_feature_width(cfg_rms, use_bias):
    """An input whose last axis does not match ``dim`` raises, with or without a bias.

    Regression: without a bias nothing read the width, so a Hyperboloid layer built for
    D = 4 returned a (8, 4) spatial tensor as if it were 3-dim points with a time slot, and the PV
    and Poincaré layers built for D = 4 accepted width 5. Dtype is fixed: the check is on shapes.
    """
    dtype = jnp.float32
    manifold = cfg_rms["make"](dtype)
    rms = cfg_rms["rms"](dim=4 + cfg_rms["time"], dtype=manifold.dtype, use_bias=use_bias)
    good = cfg_rms["points"](jax.random.PRNGKey(12), (8, 4), 1.0, dtype)  # (8, 4 + time)
    assert rms(good, c=1.0).shape == good.shape
    # One coordinate short (Hyperboloid: the spatial part without its time slot) and one too many.
    for bad in (good[:, 1:], jnp.concatenate([good, good[:, :1]], axis=-1)):
        with pytest.raises(ValueError, match="ambient coordinates"):
            rms(bad, c=1.0)


@pytest.mark.parametrize(
    "model, kind",
    [("hyperboloid", "bn"), ("pv", "bn"), ("hyperboloid", "rms"), ("pv", "rms"), ("poincare", "rms")],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_gyro_norms_default_dtype_is_the_inputs(model, kind, dtype):
    """``dtype=None`` (the default) computes in the input's dtype: a float64 input under x64 gives
    float64 output bit-identical to ``dtype=jnp.float64``, a float32 input gives float32 output
    bit-identical to ``dtype=jnp.float32``, and a float64 ``c`` does not promote the output."""
    cfg = CONFIGS[model]
    dim = 5 + cfg["time"]
    kw = {"use_bias": True} if kind == "rms" else {}
    layers = [cfg[kind](dim=dim, **kw), cfg[kind](dim=dim, dtype=dtype, **kw)]
    for layer in layers:  # a non-zero bias, so that the gyro-translation is exercised too
        layer.bias[...] = jnp.linspace(-0.2, 0.3, 5, dtype=jnp.float32)
    x = cfg["points"](jax.random.PRNGKey(7), (8, 5), 0.7, dtype)
    out_default, out_explicit = (layer(x, 0.7) for layer in layers)
    assert out_default.dtype == out_explicit.dtype == jnp.dtype(dtype)
    assert jnp.array_equal(out_default, out_explicit)
    assert layers[0](x, jnp.asarray(0.7, dtype=jnp.float64)).dtype == jnp.dtype(dtype)


@pytest.mark.parametrize("use_running_average", [False, True], ids=["train", "eval"])
def test_bn_rejects_wrong_feature_width(cfg, use_running_average):
    """An input whose last axis does not match ``dim`` raises a ``ValueError`` that names ``dim``, in
    train and eval mode.

    The likely migration mistake is a 1.7 spatial ``num_features`` carried over as ``dim`` on the
    hyperboloid (``dim`` is ambient now). It used to fail deep inside the computation, with errors
    such as "dot_general requires contracting dimensions" or "Incompatible shapes for broadcasting".
    """
    dtype = jnp.float32
    bn = cfg["bn"](dim=4 + cfg["time"], dtype=dtype, use_running_average=use_running_average)
    good = cfg["points"](jax.random.PRNGKey(12), (8, 4), 1.0, dtype)  # (8, 4 + time)
    assert bn(good, c=1.0).shape == good.shape
    # One coordinate short (Hyperboloid: the spatial width passed as dim) and one too many.
    for bad in (good[:, 1:], jnp.concatenate([good, good[:, :1]], axis=-1)):
        with pytest.raises(ValueError, match=f"dim={4 + cfg['time']} coordinates on its last axis"):
            bn(bad, c=1.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_origin_input_stays_finite(cfg_rms, dtype):
    """A point at the origin (radius 0) stays at the origin — no gamma/eps blow-up."""
    manifold = cfg_rms["make"](dtype)
    rms = cfg_rms["rms"](dim=6 + cfg_rms["time"], dtype=manifold.dtype)
    origin = cfg_rms["origin"](manifold, 6, dtype)
    x = jnp.broadcast_to(origin, (4, origin.shape[-1]))

    out = rms(x, c=1.0)
    assert jnp.all(jnp.isfinite(out))
    atol, _ = _tol(dtype)
    assert jnp.allclose(out, jnp.broadcast_to(origin, out.shape), atol=atol)


# ----------------------------------------------------------------------------
# The one-pass radial rescale (1.7) against the composition it replaced
# ----------------------------------------------------------------------------

RMS_MODELS = ["hyperboloid", "pv", "poincare"]


def _rms_composition(layer, x_NF, c, gamma=None):
    """The 1.6 ``_GyroRMSNormBase.__call__``: ``dist_0``, ``scalar_mul`` by ``gamma/(r + eps)``, bias, ``proj``."""
    m = _layer_manifold(layer, x_NF)
    gamma = layer.gamma[...] if gamma is None else gamma
    r_N = jax.vmap(m.dist_0, in_axes=(0, None))(x_NF, c)
    out_NF = jax.vmap(m.scalar_mul, in_axes=(0, 0, None))(gamma / (r_N + layer.norm_eps), x_NF, c)
    if layer.use_bias:
        bias_pt_F = m.expmap_0(m.embed_spatial_0(layer.bias[...]), c)
        out_NF = jax.vmap(m.addition, in_axes=(None, 0, None))(bias_pt_F, out_NF, c)
    return jax.vmap(m.proj, in_axes=(0, None))(out_NF, c)


def _rms_composition_exact(layer, x_NF, c):
    """``_rms_composition`` with its rescale (``dist_0``, then ``scalar_mul``) evaluated exactly and rounded once.

    The rescale is the closed form of ``_rms_decimal_rescale`` at 60 digits from the float64 inputs; the bias and the
    final ``proj`` stay float64 library calls, well conditioned there (the rescaled points sit at scaled radius
    ``gamma``·√c ≤ 2). The float64 composition itself is no reference near the ball's edge: ``dist_0`` and
    ``scalar_mul`` each evaluate ``atanh`` at ``u = √c‖x‖``, whose rounding is amplified by about ``1/(1 - u)``
    (8e4 at scaled radius 12), and the two errors do not cancel, so it lands up to 7e-13 off the exact value, by an
    amount that moves with the last bits of the input (7e-13 at the float64 draws of jax 0.12.1, 1.7e-14 at those
    of jax 0.9.1).
    """
    import decimal

    m = _layer_manifold(layer, x_NF)
    time = 1 if isinstance(m, Hyperboloid) else 0
    gamma, eps, c_dec = decimal.Decimal(float(layer.gamma[...])), decimal.Decimal(layer.norm_eps), decimal.Decimal(float(c))
    model = "poincare" if isinstance(m, Poincare) else "sinh"
    rows = []
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        for x_F in np.asarray(x_NF, dtype=np.float64):
            out_D = _rms_decimal_rescale(model, [decimal.Decimal(float(t)) for t in x_F[time:]], gamma, c_dec, eps)
            if time:
                out_D = [(1 / c_dec + sum(o * o for o in out_D)).sqrt(), *out_D]
            rows.append([float(o) for o in out_D])
    out_NF = jnp.asarray(rows, dtype=jnp.float64)
    if layer.use_bias:
        bias_pt_F = m.expmap_0(m.embed_spatial_0(layer.bias[...]), c)
        out_NF = jax.vmap(m.addition, in_axes=(None, 0, None))(bias_pt_F, out_NF, c)
    return jax.vmap(m.proj, in_axes=(0, None))(out_NF, c)


def _points_at_scaled_radius(model, a_N, dim, c, dtype, seed):
    """Points at the scaled radii ``a = √c·dist_0`` along random directions, built in float64 and cast."""
    dir_ND = np.array(jax.random.normal(jax.random.PRNGKey(seed), (len(a_N), dim), dtype=jnp.float64))
    dir_ND /= np.linalg.norm(dir_ND, axis=-1, keepdims=True)
    a_N1 = np.asarray(a_N, dtype=np.float64)[:, None]
    if model == "poincare":
        return jnp.asarray(np.tanh(a_N1 / 2) / np.sqrt(c) * dir_ND, dtype=dtype)
    s_ND = np.sinh(a_N1) / np.sqrt(c) * dir_ND
    if model == "hyperboloid":
        s_ND = np.concatenate([np.sqrt(1 / c + np.sum(s_ND**2, axis=-1, keepdims=True)), s_ND], axis=-1)
    return jnp.asarray(s_ND, dtype=dtype)


@pytest.mark.parametrize("use_bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("model", RMS_MODELS)
def test_rms_one_pass_matches_the_composition(model, dtype, use_bias):
    """The one-pass rescale equals ``dist_0`` + ``scalar_mul`` + ``proj`` to rounding, eager and under jit.

    Scaled input radius 0 to 20 (to the float32 ball ceiling 12 on the Poincaré ball), gains 0.5 and 2, ``c`` 0.1
    and 1, widths 2 and 64, with and without the gyro-bias. The reference is the composition on the same (rounded)
    inputs with its rescale evaluated exactly (``_rms_composition_exact``): the float32 composition's own eager
    result sits up to 2.8e-4 off it at far Poincaré points, where its two ``atanh`` evaluations round differently
    (not under jit), and the float64 composition up to 7e-13, so neither is a reference at rounding level there.
    Measured largest difference on this grid, relative to the row's largest coordinate or 1: float32 3.4e-7, float64
    7.2e-16 (jax 0.9.1 and 0.12.1; ``logs/2026-12-07_ci-481/check_5_margins.out``).
    """
    cfg = CONFIGS[model]
    manifold, manifold64 = cfg["make"](dtype), cfg["make"](jnp.float64)
    a_max = 12.0 if model == "poincare" else 20.0
    a_N = np.repeat([0.0, 1e-20, 1e-9, 1e-4, 0.1, 1.0, 4.0, 8.0, a_max], 2)
    tol = 1e-6 if dtype == jnp.float32 else 1e-13
    for c in (0.1, 1.0):
        for dim in (2, 64):
            x_NF = _points_at_scaled_radius(model, a_N, dim, c, dtype, seed=dim)
            for gamma in (0.5, 2.0):
                layers = []
                for m in (manifold, manifold64):
                    rms = cfg["rms"](dim=dim + cfg["time"], dtype=m.dtype, use_bias=use_bias)
                    rms.gamma[...] = jnp.asarray(gamma, dtype=rms.gamma[...].dtype)
                    if use_bias:
                        rms.bias[...] = jnp.asarray(np.linspace(-0.3, 0.4, dim), dtype=rms.bias[...].dtype)
                    layers.append(rms)
                rms, rms64 = layers
                ref_NF = np.asarray(_rms_composition_exact(rms64, jnp.asarray(x_NF, dtype=jnp.float64), c))
                for out_NF in (rms(x_NF, c=c), nnx.jit(lambda rms, x, c: rms(x, c=c))(rms, x_NF, c)):
                    assert out_NF.dtype == dtype
                    err_N = np.max(np.abs(np.asarray(out_NF, dtype=np.float64) - ref_NF), axis=-1)
                    scale_N = np.maximum(1.0, np.max(np.abs(ref_NF), axis=-1))
                    assert np.all(err_N <= tol * scale_N), (c, dim, gamma, float(np.max(err_N / scale_N)))


# Oracle of the derivatives: central finite differences, at 150 significant digits (`decimal`), of the layer's closed
# form written from its definition — independent of autodiff and of the library. With rho = ‖x_s‖:
#   hyperboloid / PV:  a = asinh(√c·rho), f = gamma/(a/√c + eps),  out_s = sinh(f·a)/(√c·rho)·x_s
#                      (the hyperboloid adds x0 = sqrt(1/c + ‖out_s‖²))
#   Poincaré:          a = atanh(√c·rho), f = gamma/(2a/√c + eps), out   = tanh(f·a)/(√c·rho)·x
# and out = 0 at rho = 0. Float64 differences of float64 values cannot resolve the second derivatives below radius
# ~1e-12: the steps must stay below rho, and the roundoff eps·|L|/h² then exceeds the derivative.
_RMS_DIR_D = np.array([0.48, -0.6, 0.64])  # direction of the small-radius points
_RMS_U_D = np.array([0.6, 0.0, -0.8])  # derivative directions
_RMS_V_D = np.array([0.0, 0.8, 0.6])
_RMS_W_D = np.array([0.3, -0.7, 0.5])  # weights of the scalar loss <w, out>
_RMS_W_TIME = 0.4  # weight of the hyperboloid time slot
_RMS_GAMMA = 1.5


def _rms_decimal_rescale(model, x_D, gamma, c, eps):
    """The closed form above, in the ``decimal`` context's precision: the spatial output for a spatial input."""
    import decimal

    sqrt_c = c.sqrt()
    rho = sum(t * t for t in x_D).sqrt()
    if rho == 0:
        return [decimal.Decimal(0)] * len(x_D)
    if model == "poincare":
        u = sqrt_c * rho
        a = ((1 + u) / (1 - u)).ln() / 2
        f = gamma / (2 * a / sqrt_c + eps)
        e2 = (2 * f * a).exp()
        return [(e2 - 1) / (e2 + 1) / (sqrt_c * rho) * t for t in x_D]
    u = sqrt_c * rho
    a = (u + (u * u + 1).sqrt()).ln()
    f = gamma / (a / sqrt_c + eps)
    return [((f * a).exp() - (-f * a).exp()) / 2 / (sqrt_c * rho) * t for t in x_D]


def _rms_decimal_loss(model, x_D, gamma, c, eps):
    import decimal

    out_D = _rms_decimal_rescale(model, x_D, gamma, c, eps)
    loss = sum(decimal.Decimal(float(w)) * o for w, o in zip(_RMS_W_D, out_D, strict=True))
    if model == "hyperboloid":
        loss += decimal.Decimal(_RMS_W_TIME) * (1 / c + sum(o * o for o in out_D)).sqrt()
    return loss


def _rms_oracle(model, x_D, c, eps):
    """``d_x = ∂L/∂x·u``, ``d_g = ∂L/∂gamma``, ``d_c = ∂L/∂c``, ``d_cx = ∂²L/∂c∂x·u``, ``d_xx = uᵀ(∂²L/∂x²)v``."""
    import decimal

    Dec = decimal.Decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 150
        x0_D = [Dec(float(t)) for t in x_D]
        g0, c0, eps_ = Dec(_RMS_GAMMA), Dec(float(c)), Dec(eps)
        rho = float(np.linalg.norm(x_D))
        h = Dec(rho) * Dec("1e-12") if rho > 0 else Dec("1e-40")  # inside the radius: the origin is a cone
        hc = Dec("1e-15")

        def loss(du=0, dv=0, dg=0, dc=0):
            p_D = [t + du * Dec(float(u)) + dv * Dec(float(v)) for t, u, v in zip(x0_D, _RMS_U_D, _RMS_V_D, strict=True)]
            return _rms_decimal_loss(model, p_D, g0 + dg, c0 + dc, eps_)

        out = {
            "d_x": (loss(du=h) - loss(du=-h)) / (2 * h),
            "d_g": (loss(dg=hc) - loss(dg=-hc)) / (2 * hc),
            "d_c": (loss(dc=hc) - loss(dc=-hc)) / (2 * hc),
            "d_cx": (loss(du=h, dc=hc) - loss(du=h, dc=-hc) - loss(du=-h, dc=hc) + loss(du=-h, dc=-hc)) / (4 * h * hc),
            "d_xx": (loss(du=h, dv=h) - loss(du=h, dv=-h) - loss(du=-h, dv=h) + loss(du=-h, dv=-h)) / (4 * h * h),
        }
        return {k: float(v) for k, v in out.items()}


def _rms_ad_suite(model, dtype, one_pass):
    """Jitted autodiff of the same five quantities, through the layer or through the 1.6 composition."""
    cfg = CONFIGS[model]
    manifold = cfg["make"](dtype)
    time = cfg["time"]
    w_F = jnp.asarray(np.concatenate([[_RMS_W_TIME], _RMS_W_D]) if time else _RMS_W_D, dtype=dtype)
    u_D, v_D = jnp.asarray(_RMS_U_D, dtype=dtype), jnp.asarray(_RMS_V_D, dtype=dtype)

    def loss(x_D, gamma, c):
        x_F = jnp.concatenate([jnp.sqrt(1 / c + jnp.sum(x_D**2))[None], x_D]) if time else x_D
        rms = cfg["rms"](dim=3 + cfg["time"], dtype=manifold.dtype, param_dtype=dtype)  # built at this trace level
        rms.gamma[...] = gamma
        out_F = rms(x_F[None], c=c)[0] if one_pass else _rms_composition(rms, x_F[None], c, gamma=gamma)[0]
        return jnp.dot(w_F, out_F)

    grad_x = jax.grad(loss, 0)

    def suite(x_D, gamma, c):
        return {
            "d_x": jnp.dot(grad_x(x_D, gamma, c), u_D),
            "d_g": jax.grad(loss, 1)(x_D, gamma, c),
            "d_c": jax.grad(loss, 2)(x_D, gamma, c),
            "d_cx": jax.grad(lambda x_D, gamma, c: jnp.dot(grad_x(x_D, gamma, c), u_D), 2)(x_D, gamma, c),
            "d_xx": jnp.dot(jax.jvp(lambda x_D: grad_x(x_D, gamma, c), (x_D,), (v_D,))[1], u_D),
        }

    return jax.jit(suite)


@pytest.mark.parametrize("model", RMS_MODELS)
def test_rms_derivatives_at_and_near_the_origin(model):
    """Derivatives of the one-pass rescale at the origin and at radius 1e-20 to 1e-3 against the decimal oracle.

    A rescale along the ray normalizes a direction, the kind of site that can be value-correct with a zero or
    wrong derivative at the origin. First derivatives in the input, the gain and ``c``, the mixed ``∂²/∂c∂x`` and
    the pure ``∂²/∂x²``, at ``c`` = 1 and 0.3. The map depends on the radius ``|x|``, so it is a cone at the origin
    (its second derivatives do not exist there); the symmetric differences and the zero subgradient of the norm
    both give the odd part's 0 there. Float64 to 1e-10 relative to ``|oracle| + scale`` (``scale`` the quantity's
    size at the origin: gamma/eps for ``d_x``, gamma/eps² for ``d_xx``, 1/eps for ``d_g``, 1 for the c-derivatives);
    measured ≤ 1e-13, as the composition. Float32 finite and no further from the oracle than the composition
    plus 1e-4: the composition itself is 0.34 (hyperboloid, which this improves to 1e-8) and 0.42 (Poincaré, the
    squared norm underflows in both) off ``d_xx`` at radius 1e-20. Where the composition's value is not finite it
    gives no bound and the layer is held to the oracle within 1e-4 (never on CPU; on an A100 the hyperboloid
    composition's ``d_xx`` is NaN at radius 1e-20, where the layer's equals the CPU value).
    """
    eps = 1e-6
    scale = {"d_x": _RMS_GAMMA / eps, "d_g": 1.0 / eps, "d_c": 1.0, "d_cx": 1.0, "d_xx": _RMS_GAMMA / eps**2}
    suites = {(dt, one): _rms_ad_suite(model, dt, one) for dt in DTYPES for one in (True, False)}
    for c in (1.0, 0.3):
        for radius in (0.0, 1e-20, 1e-12, 1e-6, 1e-3):
            for dtype in DTYPES:
                x_D = jnp.asarray(radius * _RMS_DIR_D, dtype=dtype)
                c_dt = jnp.asarray(c, dtype=dtype)
                oracle = _rms_oracle(model, np.asarray(x_D, dtype=np.float64), np.asarray(c_dt, dtype=np.float64), eps)
                gamma = jnp.asarray(_RMS_GAMMA, dtype=dtype)
                new = {k: float(v) for k, v in suites[(dtype, True)](x_D, gamma, c_dt).items()}
                old = {k: float(v) for k, v in suites[(dtype, False)](x_D, gamma, c_dt).items()}
                for k, o in oracle.items():
                    err_new = abs(new[k] - o) / (abs(o) + scale[k])
                    err_old = abs(old[k] - o) / (abs(o) + scale[k])
                    where = (model, c, radius, np.dtype(dtype).name, k, new[k], old[k], o)
                    assert np.isfinite(new[k]), where
                    if dtype == jnp.float64:
                        assert err_new <= 1e-10, where
                    elif np.isfinite(err_old):
                        assert err_new <= err_old + 1e-4, where
                    else:
                        # The composition is not finite (a GPU keeps the float32 subnormal squared norms at radius
                        # 1e-22 to 1e-20 that the CPU flushes to zero): no bound from it; the oracle with the same 1e-4.
                        assert err_new <= 1e-4, where


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("model", RMS_MODELS)
def test_rms_non_finite_input_stays_non_finite(model, dtype):
    """A row with a NaN or an infinite coordinate comes out non-finite; the finite rows are unaffected."""
    cfg = CONFIGS[model]
    rms = cfg["rms"](dim=3 + cfg["time"], dtype=dtype, use_bias=True)
    rows_ND = np.array([[0.1, -0.2, 0.05], [0.1, np.nan, 0.05], [0.1, np.inf, 0.05], [0.1, -np.inf, 0.05]])
    if cfg["time"]:
        rows_ND = np.concatenate([np.sqrt(1 + np.sum(rows_ND**2, axis=-1, keepdims=True)), rows_ND], axis=-1)
    x_NF = jnp.asarray(rows_ND, dtype=dtype)
    out_NF = np.asarray(rms(x_NF, c=1.0), dtype=np.float64)
    assert np.all(np.isfinite(out_NF[0]))
    assert np.allclose(out_NF[0], np.asarray(_rms_composition(rms, x_NF[:1], 1.0)[0], dtype=np.float64), atol=_tol(dtype)[0])
    for row in out_NF[1:]:
        assert not np.all(np.isfinite(row))


@pytest.mark.parametrize("model", RMS_MODELS)
@pytest.mark.parametrize("param_dtype", [jnp.float32, jnp.float64, jnp.bfloat16])
def test_rms_dtypes_follow_the_manifold_and_param_dtype(model, param_dtype):
    """Float32 points, a float64 ``c`` (x64 on): the output is float32, the gain and its gradient ``param_dtype``."""
    cfg = CONFIGS[model]
    rms = cfg["rms"](dim=3 + cfg["time"], dtype=jnp.float32, use_bias=True, param_dtype=param_dtype)
    x_NF = cfg["points"](jax.random.PRNGKey(3), (4, 3), 1.0, jnp.float32)
    c64 = jnp.asarray(1.0, dtype=jnp.float64)
    out_NF = rms(x_NF, c=c64)
    assert out_NF.dtype == jnp.float32
    assert rms.gamma[...].dtype == param_dtype
    grads = nnx.grad(lambda rms: jnp.sum(rms(x_NF, c=c64)))(rms)
    assert grads.gamma[...].dtype == param_dtype
    assert grads.bias[...].dtype == param_dtype


# ============================================================================
# End-to-end composition in a real network
# ============================================================================


@pytest.mark.parametrize("dtype", DTYPES)
def test_end_to_end_hyperboloid(dtype):
    """HyperboloidHTCLinear -> GyroBatchNorm -> GyroRMSNorm -> HypRegression: finite loss/grads."""
    from hyperbolix.nn import HyperboloidFHCNNMLR, HyperboloidHTCLinear

    manifold = Hyperboloid(dtype=dtype)
    c = 1.0
    rngs = nnx.Rngs(0)
    fc = HyperboloidHTCLinear(in_dim=7, out_dim=7, rngs=rngs)  # ambient 7 (D=6) in and out
    bn = HyperboloidGyroBatchNorm(dim=7, dtype=manifold.dtype)
    rms = HyperboloidGyroRMSNorm(dim=7, dtype=manifold.dtype)
    head = HyperboloidFHCNNMLR(in_dim=7, out_dim=3, rngs=rngs, input_space="manifold", dtype=manifold.dtype)
    x = _hyp_points(jax.random.PRNGKey(1), (8, 6), c, dtype)  # ambient (8, 7)

    def loss_fn(fc, bn, rms, head):
        h = fc(x, c, c_out=c)
        h = bn(h, c=c)
        h = rms(h, c=c)
        return jnp.sum(head(h, c) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn, argnums=(0, 1, 2, 3))(fc, bn, rms, head)
    assert jnp.isfinite(loss)
    assert jnp.all(jnp.isfinite(grads[1].gamma[...]))
    assert jnp.all(jnp.isfinite(grads[2].gamma[...]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_end_to_end_poincare(dtype):
    """GyroRMSNorm -> PoincarePPMLR: finite loss/grads on on-ball inputs.

    Poincaré has no gyro BatchNorm (that role is the tangent-space PoincareBatchNorm2D),
    so the radial RMSNorm feeds the on-ball regression head directly.
    """
    from hyperbolix.nn import PoincarePPMLR

    manifold = Poincare(dtype=dtype)
    c = 1.0
    rngs = nnx.Rngs(0)
    rms = PoincareGyroRMSNorm(dim=6, dtype=manifold.dtype)
    head = PoincarePPMLR(in_dim=6, out_dim=3, rngs=rngs, input_space="manifold", dtype=manifold.dtype)
    x = _poincare_points(jax.random.PRNGKey(1), (8, 6), c, dtype)  # on-ball (8, 6)

    def loss_fn(rms, head):
        h = rms(x, c=c)
        return jnp.sum(head(h, c) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn, argnums=(0, 1))(rms, head)
    assert jnp.isfinite(loss)
    assert jnp.all(jnp.isfinite(grads[0].gamma[...]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_end_to_end_pv(dtype):
    """PVLinear -> PVGyroBatchNorm -> PVGyroRMSNorm -> PVMLR: finite loss/grads."""
    from hyperbolix.nn import PVMLR, PVLinear

    manifold = ProperVelocity(dtype=dtype)
    c = 1.0
    rngs = nnx.Rngs(0)
    fc = PVLinear(in_dim=6, out_dim=6, rngs=rngs, input_space="manifold", dtype=manifold.dtype)
    bn = PVGyroBatchNorm(dim=6, dtype=manifold.dtype)
    rms = PVGyroRMSNorm(dim=6, dtype=manifold.dtype)
    head = PVMLR(in_dim=6, out_dim=3, rngs=rngs, input_space="manifold", dtype=manifold.dtype)
    x = _pv_points(jax.random.PRNGKey(1), (8, 6), c, dtype)

    def loss_fn(fc, bn, rms, head):
        h = fc(x, c)
        h = bn(h, c=c)
        h = rms(h, c=c)
        return jnp.sum(head(h, c) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn, argnums=(0, 1, 2, 3))(fc, bn, rms, head)
    assert jnp.isfinite(loss)
    assert jnp.all(jnp.isfinite(grads[1].gamma[...]))
    assert jnp.all(jnp.isfinite(grads[2].gamma[...]))


@pytest.mark.parametrize(
    "model, kind",
    [("hyperboloid", "bn"), ("pv", "bn"), ("hyperboloid", "rms"), ("pv", "rms"), ("poincare", "rms")],
)
def test_gyro_norms_require_their_arguments(model, kind):
    """``dim`` has no default, the constructor takes no positional argument and no manifold, and a call
    without ``c`` raises ``TypeError``; the batch norms take ``use_running_average`` by keyword only."""
    cfg = CONFIGS[model]
    layer_cls = cfg[kind]
    dim = 5 + cfg["time"]
    with pytest.raises(TypeError):
        layer_cls()
    with pytest.raises(TypeError):
        layer_cls(dim)
    with pytest.raises(TypeError):
        layer_cls(cfg["make"](jnp.float32), dim=dim)
    layer = layer_cls(dim=dim)
    x = cfg["points"](jax.random.PRNGKey(0), (4, 5), 1.0, jnp.float32)
    with pytest.raises(TypeError):
        layer(x)
    if kind == "bn":
        with pytest.raises(TypeError):
            layer(x, 1.0, True)
    assert layer(x, 1.0).shape == x.shape
