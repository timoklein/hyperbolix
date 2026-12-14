"""Busemann-specific behaviour of the BFC layers ({Hyperboloid,Poincare}BusemannLinear).

The shared forward/gradient/JIT/tangent contract for all four Busemann layers
(the BMLR heads {Hyperboloid,Poincare}BusemannMLR included) lives in
``test_layer_contract.py``; only the tests that are specific to this family stay
here.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.nn import HyperboloidBusemannLinear, HyperboloidBusemannMLR, PoincareBusemannLinear, PoincareBusemannMLR

C = 0.7


def get_hyperboloid(dtype):
    return Hyperboloid(dtype=dtype)


def get_poincare(dtype):
    return Poincare(dtype=dtype)


def _make_hyperboloid_points(key, n, in_dim, dtype, c=C):
    """n points on the hyperboloid with ambient dim in_dim (= spatial + 1)."""
    H = get_hyperboloid(dtype)
    v_spatial = jax.random.normal(key, (n, in_dim - 1), dtype=dtype) * 0.2
    return jax.vmap(H.expmap_0, in_axes=(0, None))(H.embed_spatial_0(v_spatial), c)


def _make_ball_points(key, n, in_dim, dtype, c=C):
    """n points inside the Poincaré ball with spatial dim in_dim."""
    P = get_poincare(dtype)
    v = jax.random.normal(key, (n, in_dim), dtype=dtype) * 0.2
    return jax.vmap(P.expmap_0, in_axes=(0, None))(v, c)


# --------------------------------------------------------------------------- #
# Construction: required arguments
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "layer_cls, make_pts, in_dim",
    [
        (PoincareBusemannMLR, _make_ball_points, 4),
        (PoincareBusemannLinear, _make_ball_points, 4),
        (HyperboloidBusemannMLR, _make_hyperboloid_points, 5),
        (HyperboloidBusemannLinear, _make_hyperboloid_points, 5),
    ],
    ids=["bmlr-poincare", "bfc-poincare", "bmlr-hyperboloid", "bfc-hyperboloid"],
)
def test_busemann_layers_require_their_arguments(layer_cls, make_pts, in_dim):
    """Each required constructor argument has no default, the constructor takes no positional
    argument, and a call without ``c`` raises ``TypeError``. The class fixes the model: no layer
    takes a manifold."""
    required = {"in_dim": in_dim, "out_dim": 3, "input_space": "manifold", "rngs": nnx.Rngs(0)}
    for name in required:
        with pytest.raises(TypeError):
            layer_cls(**{k: v for k, v in required.items() if k != name})
    with pytest.raises(TypeError):
        layer_cls(*required.values())
    with pytest.raises(TypeError):
        layer_cls(get_poincare(jnp.float32), **required)
    layer = layer_cls(**required)
    with pytest.raises(TypeError):
        layer(make_pts(jax.random.PRNGKey(0), 2, in_dim, jnp.float32))


# --------------------------------------------------------------------------- #
# BMLR logit sign / value oracle (audit A9-06 + M3-G16)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "layer_cls, manifold_fn, in_dim, embed_tangent, lambda_0",
    [
        # Hyperboloid: tangent vectors carry the Minkowski norm, so exp_0(t*v) sits at
        # geodesic distance t. Poincare: lambda_0 = 2/(1 - c*0) = 2, so the Riemannian
        # length of the tangent vector t*v is 2t and exp_0(t*v) sits at distance 2t.
        (HyperboloidBusemannMLR, get_hyperboloid, 9, True, 1.0),
        (PoincareBusemannMLR, get_poincare, 8, False, 2.0),
    ],
    ids=["hyperboloid", "poincare"],
)
def test_bmlr_logit_is_affine_along_the_ideal_ray(layer_cls, manifold_fn, in_dim, embed_tangent, lambda_0):
    """``u_k`` grows by ``alpha_k`` per unit of geodesic distance toward the ideal point ``v_k``.

    Closed-form oracle, independent of the library: along the unit-speed geodesic
    ray toward ``v``, the Busemann function is ``B^v = -distance`` (both models),
    so Chen et al. 2026 Eq. 8, ``u_k(x) = -alpha_k*B^{v_k}(x) + b_k``, becomes

        u_k(exp_0(t*v_k)) = alpha_k * lambda_0 * t + b_k,   alpha_k = exp(log_scale_k).

    This pins the logit *sign* (a flipped sign makes the logit fall toward the
    ideal point), the magnitude ``alpha_k``, the bias offset at the origin
    (``B^v(origin) = 0``), and the direction normalization of the kernel rows.
    """
    dtype = jnp.float64
    manifold = manifold_fn(dtype)
    out_dim = 4
    layer = layer_cls(in_dim=in_dim, out_dim=out_dim, input_space="manifold", rngs=nnx.Rngs(0), param_dtype=dtype, dtype=dtype)

    kernel_KI = np.asarray(layer.kernel[...], dtype=np.float64)
    alpha_K = np.exp(np.asarray(layer.log_scale[...], dtype=np.float64))
    bias_K = np.asarray(layer.bias[...], dtype=np.float64)

    t_T = jnp.array([0.0, 0.3, 0.7, 1.2], dtype=dtype)
    for k in range(out_dim):
        v_I = jnp.asarray(kernel_KI[k] / np.linalg.norm(kernel_KI[k]), dtype=dtype)
        tangent_TI = t_T[:, None] * v_I[None, :]
        if embed_tangent:
            tangent_TI = jax.vmap(manifold.embed_spatial_0)(tangent_TI)
        pts_TI = jax.vmap(manifold.expmap_0, in_axes=(0, None))(tangent_TI, C)

        logits_T = np.asarray(layer(pts_TI, C)[:, k], dtype=np.float64)
        expected_T = alpha_K[k] * lambda_0 * np.asarray(t_T, dtype=np.float64) + bias_K[k]

        assert np.allclose(logits_T, expected_T, atol=1e-9), f"class {k}: {logits_T} != {expected_T}"
        assert np.all(np.diff(logits_T) > 0.0)  # rises toward the ideal point


# --------------------------------------------------------------------------- #
# BFC layers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "layer_cls, manifold_fn, in_dim, make_pts",
    [
        (HyperboloidBusemannLinear, get_hyperboloid, 9, _make_hyperboloid_points),
        (PoincareBusemannLinear, get_poincare, 8, _make_ball_points),
    ],
)
def test_bfc_gyro_bias_is_noop_at_init(layer_cls, manifold_fn, in_dim, make_pts):
    """Zero-initialized gyro-bias is the gyrogroup identity → identical output to no gyro-bias."""
    dtype = jnp.float64
    x = make_pts(jax.random.PRNGKey(3), 5, in_dim, dtype)
    kwargs = dict(in_dim=in_dim, out_dim=6, input_space="manifold", dtype=manifold_fn(dtype).dtype)
    no_bias = layer_cls(rngs=nnx.Rngs(0), use_gyro_bias=False, **kwargs)
    with_bias = layer_cls(rngs=nnx.Rngs(0), use_gyro_bias=True, **kwargs)
    assert jnp.allclose(no_bias(x, C), with_bias(x, C), atol=1e-9)


@pytest.mark.parametrize(
    "layer_cls, manifold_fn, in_dim, make_pts",
    [
        (HyperboloidBusemannLinear, get_hyperboloid, 9, _make_hyperboloid_points),
        (PoincareBusemannLinear, get_poincare, 8, _make_ball_points),
    ],
)
def test_bfc_activation(layer_cls, manifold_fn, in_dim, make_pts):
    """A bounded activation (tanh) keeps the BFC output a valid manifold point."""
    dtype = jnp.float32
    x = make_pts(jax.random.PRNGKey(4), 6, in_dim, dtype)
    manifold = manifold_fn(dtype)
    layer = layer_cls(in_dim=in_dim, out_dim=6, input_space="manifold", rngs=nnx.Rngs(0), activation=jax.nn.tanh, dtype=dtype)
    y = layer(x, C)
    assert y.shape == (6, 6)
    assert jnp.isfinite(y).all()
    assert jax.vmap(manifold.is_in_manifold, in_axes=(0, None))(y, C).all()


# --------------------------------------------------------------------------- #
# Far-field accuracy of the Lorentz Busemann layers
# --------------------------------------------------------------------------- #
FAR_A = 9.5  # scaled geodesic radius a = sqrt(c) * d_0(x)
FAR_A_SUB = 6.5  # subdominant output channels, ~3 nats below the radius-carrying one
FAR_THETA = 1e-3  # angle between the near-aligned direction v_0 and the input point direction


def _far_points_BAi(a_B, in_dim, dtype, seed, one_ray, c=C):
    """Hyperboloid points at the scaled radii ``a_B = sqrt(c)*d``, built in closed form.

    ``one_ray``: every point shares a direction (one geodesic ray); otherwise the directions are
    drawn independently. Built directly rather than through ``expmap_0`` so the radius is exact.
    """
    key = jax.random.PRNGKey(seed)
    if one_ray:
        dir_BI = jax.random.normal(key, (in_dim - 1,), dtype=jnp.float64)[None, :]
    else:
        dir_BI = jax.random.normal(key, (len(a_B), in_dim - 1), dtype=jnp.float64)
    dir_BI = dir_BI / jnp.linalg.norm(dir_BI, axis=-1, keepdims=True)
    a_B = jnp.asarray(a_B, dtype=jnp.float64)
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))
    time_B1 = (jnp.cosh(a_B) / sqrt_c)[:, None]
    return jnp.concatenate([time_B1, (jnp.sinh(a_B)[:, None] / sqrt_c) * dir_BI], axis=-1).astype(dtype)


def _tilted_rows_KI(seed, n_out, in_spatial, x_hat_I, theta):
    """Unit direction rows; row 0 is rotated to sit ``theta`` radians from ``x_hat_I``."""
    rows_KI = jax.random.normal(jax.random.PRNGKey(seed), (n_out, in_spatial), dtype=jnp.float64)
    rows_KI = rows_KI / jnp.linalg.norm(rows_KI, axis=-1, keepdims=True)
    perp_I = rows_KI[0] - jnp.dot(rows_KI[0], x_hat_I) * x_hat_I
    perp_I = perp_I / jnp.linalg.norm(perp_I)
    v0_I = jnp.cos(theta) * x_hat_I + jnp.sin(theta) * perp_I
    return rows_KI.at[0].set(v0_I / jnp.linalg.norm(v0_I))


def _scaled_radius(x_BA, c=C):
    """``a = sqrt(c)*d_0(x) = arcsinh(sqrt(c)*||x_s||)``, read off the spatial part."""
    return jnp.arcsinh(jnp.sqrt(c) * jnp.linalg.norm(jnp.asarray(x_BA, dtype=jnp.float64)[..., 1:], axis=-1))


def _max_rel(a32, a64):
    """Max-abs difference normalized by the max-abs of the float64 array."""
    a32, a64 = np.asarray(a32, dtype=np.float64), np.asarray(a64, dtype=np.float64)
    return float(np.max(np.abs(a32 - a64)) / np.max(np.abs(a64)))


def test_bfc_hyperboloid_far_field_matches_float64():
    """float32 Lorentz BFC with a gyro-bias tracks float64 at scaled geodesic radius a ~ 9.5.

    Two rewritten primitives meet here: ``busemann`` reads the input at a = 9.5 (channel 0 points
    within 1e-3 rad of the input direction, where ``x_t - <x_s, v>`` is a cancelling difference of
    two numbers of size cosh(a)), and the gyro-bias boosts the output point, also at a ~ 9.5. The
    pre-2026-09-08 spelling of ``busemann`` — the literal difference, floored at ``MIN_NORM`` —
    stays finite and is wrong by 9.9e-1 in geodesic distance and 1.3e-1 relative in the kernel
    gradient; the old ``addition`` returns NaN at this radius.

    Measured float32-vs-float64 error of the current spelling (float64 reference on the same
    float32-rounded inputs and parameters): 1.3e-3 geodesic distance, 1.5e-5 relative on the
    kernel gradient (the other three parameters are at 8e-7)
    (``logs/2026-09-08_hyperboloid_tangent_primitives/probe_layers_far_field5.out``).
    """
    in_dim, out_dim = 17, 9
    manifold64 = get_hyperboloid(jnp.float64)

    # The float64 reference must see exactly the points the float32 layer sees, so it runs on the
    # float32-rounded values cast back up: only the compute precision differs.
    x32_BAi = _far_points_BAi([9.5, 9.4, 9.3], in_dim, jnp.float32, seed=20, one_ray=True)
    x64_BAi = x32_BAi.astype(jnp.float64)

    x_hat_I = x64_BAi[0, 1:] / jnp.linalg.norm(x64_BAi[0, 1:])
    kernel_OI = _tilted_rows_KI(21, out_dim - 1, in_dim - 1, x_hat_I, FAR_THETA)
    busemann_O = jax.vmap(manifold64.busemann, in_axes=(None, 0, None))(x64_BAi[0], kernel_OI, C)
    # ``u_k = -alpha_k * B^{v_k}(x)`` is linear in ``alpha_k = exp(log_scale_k) > 0``, so one
    # division per channel puts sqrt(c)*|u_k| at a chosen target. Channel 1 (a generic direction)
    # carries the output radius; the near-aligned channel 0 is kept subdominant, since its output
    # coordinate is the one whose float32 error is transverse to the output direction.
    target_O = jnp.asarray([3.0, FAR_A] + [FAR_A_SUB] * (out_dim - 3), dtype=jnp.float64)
    log_scale_O = jnp.log(target_O / (jnp.sqrt(C) * jnp.abs(busemann_O)))

    gyro_O = jax.random.normal(jax.random.PRNGKey(22), (out_dim - 1,), dtype=jnp.float64)
    gyro_O = 0.2 * gyro_O / jnp.linalg.norm(gyro_O)

    def run(dtype, x_BAi):
        layer = HyperboloidBusemannLinear(
            in_dim=in_dim,
            out_dim=out_dim,
            rngs=nnx.Rngs(0),
            use_gyro_bias=True,
            param_dtype=dtype,
            input_space="manifold",
            dtype=get_hyperboloid(dtype).dtype,
        )
        # Round to float32 first in both runs: the float64 reference must differ from the float32
        # layer only in compute precision, not in the parameter values it was handed.
        layer.kernel[...] = jnp.asarray(kernel_OI, dtype=jnp.float32).astype(dtype)
        layer.log_scale[...] = jnp.asarray(log_scale_O, dtype=jnp.float32).astype(dtype)
        layer.gyro_bias[...] = jnp.asarray(gyro_O, dtype=jnp.float32).astype(dtype)
        x_BAi = jnp.asarray(x_BAi, dtype=dtype)

        def loss_fn(model):
            return jnp.sum(model(x_BAi, c=C)[:, 1:])

        _, grads = nnx.value_and_grad(loss_fn)(layer)
        return layer(x_BAi, C), (grads.kernel[...], grads.log_scale[...], grads.bias[...], grads.gyro_bias[...])

    y64_BAo, grads64 = run(jnp.float64, x64_BAi)
    y32_BAo, grads32 = run(jnp.float32, x32_BAi)

    # The regime is the test: a construction that drifted back to small radius would pass vacuously.
    a_out_B = _scaled_radius(y64_BAo)
    assert 9.0 < float(jnp.min(a_out_B)) and float(jnp.max(a_out_B)) < 10.0, a_out_B

    dist_B = jax.vmap(manifold64.dist, in_axes=(0, 0, None))(
        manifold64.proj_batch(y32_BAo.astype(jnp.float64), C), manifold64.proj_batch(y64_BAo, C), C
    )
    assert jnp.isfinite(y32_BAo).all()
    assert float(jnp.max(dist_B)) < 6e-3  # measured 1.3e-3; old busemann 9.9e-1, old addition NaN
    for g32, g64 in zip(grads32, grads64, strict=True):
        assert _max_rel(g32, g64) < 1e-4  # measured 1.5e-5; old busemann 1.3e-1


def test_bmlr_hyperboloid_far_field_matches_float64():
    """float32 Lorentz BMLR logits and cross-entropy gradients track float64 at a ~ 9.5.

    Class 0's ideal direction sits ``1e-3`` rad from the input point direction, the cancelling case
    for the Busemann argument ``x_t - <x_s, v>``: at a = 9.5 both terms are of size cosh(a) ~ 6.7e3
    and their difference is ~3e-3, so the literal float32 subtraction keeps no significant digits.
    The pre-2026-09-08 spelling stays finite and is wrong by 3.7e-3 relative in the logits and
    7.1e-2 relative in the kernel gradient. The labels avoid class 0 on purpose: with it as the
    target the softmax saturates and the cancelling row receives no gradient at all.

    Measured float32-vs-float64 error of the current spelling (float64 reference on the same
    float32-rounded inputs and parameters): 1.1e-7 relative on the logits, 2.3e-5 relative on the
    kernel gradient (log_scale and bias are at 1.4e-7)
    (``logs/2026-09-08_hyperboloid_tangent_primitives/probe_layers_far_field5.out``).
    """
    in_dim, out_dim, batch = 17, 8, 4

    x32_BAi = _far_points_BAi([FAR_A] * batch, in_dim, jnp.float32, seed=30, one_ray=False)
    x64_BAi = x32_BAi.astype(jnp.float64)

    x_hat_I = x64_BAi[0, 1:] / jnp.linalg.norm(x64_BAi[0, 1:])
    dir_KI = _tilted_rows_KI(31, out_dim, in_dim - 1, x_hat_I, FAR_THETA)
    # Reference parameterization: alpha_k = ||kernel_k||, i.e. log_scale_k = log ||kernel_k||.
    norm_K1 = jnp.abs(jax.random.normal(jax.random.PRNGKey(32), (out_dim, 1), dtype=jnp.float64)) + 0.5
    kernel_KI = norm_K1 * dir_KI
    log_scale_K = jnp.log(jnp.linalg.norm(kernel_KI, axis=-1))
    label_B = (jnp.arange(batch) + 1) % out_dim

    def run(dtype, x_BAi):
        layer = HyperboloidBusemannMLR(
            in_dim=in_dim,
            out_dim=out_dim,
            rngs=nnx.Rngs(0),
            param_dtype=dtype,
            input_space="manifold",
            dtype=get_hyperboloid(dtype).dtype,
        )
        # Round to float32 first in both runs: the float64 reference must differ from the float32
        # layer only in compute precision, not in the parameter values it was handed.
        layer.kernel[...] = jnp.asarray(kernel_KI, dtype=jnp.float32).astype(dtype)
        layer.log_scale[...] = jnp.asarray(log_scale_K, dtype=jnp.float32).astype(dtype)
        x_BAi = jnp.asarray(x_BAi, dtype=dtype)

        def loss_fn(model):
            logits_BK = model(x_BAi, c=C)
            return -jnp.mean(jax.nn.log_softmax(logits_BK, axis=-1)[jnp.arange(batch), label_B])

        _, grads = nnx.value_and_grad(loss_fn)(layer)
        return layer(x_BAi, C), (grads.kernel[...], grads.log_scale[...], grads.bias[...])

    logits64_BK, grads64 = run(jnp.float64, x64_BAi)
    logits32_BK, grads32 = run(jnp.float32, x32_BAi)

    # The regime is the test: a construction that drifted back to small radius would pass vacuously.
    a_in_B = _scaled_radius(x64_BAi)
    assert np.allclose(np.asarray(a_in_B), FAR_A, atol=1e-6), a_in_B

    assert jnp.isfinite(logits32_BK).all()
    assert _max_rel(logits32_BK, logits64_BK) < 1e-6  # measured 1.1e-7; old busemann 3.7e-3
    for g32, g64 in zip(grads32, grads64, strict=True):
        assert _max_rel(g32, g64) < 2e-4  # measured 2.3e-5; old busemann 7.1e-2


def test_bmlr_hyperboloid_aligned_far_point_float32_matches_float64():
    """float32 logits within 5e-4 of float64 at a = 12 for directions aligned with the input to float32 rounding.

    Input b sits at scaled radius 12 (c = 1, 64 spatial dims) along a random unit u_b, and kernel row b
    is u_b rounded to float32, so every target pair is aligned up to the rounding of the stored values:
    there ``x₀ - ⟨x_s, v⟩ ≈ 1/(2R) ≈ 6e-6`` while both terms are 8e4. The float64 reference is the same
    layer on the same float32 inputs and parameters. Largest logit error over the 128 x 128 pairs
    (measured, jax 0.12.1): the chord form 1.1e-4 on CPU and 9.3e-5 on an A100; the quotient form it
    replaced, ``(1/c + ‖x_s - q·v‖²)/(x₀ + q)``, 1.2e-3 on CPU and 1.3e-3 on an A100
    (``logs/2026-12-14_v2.0-finalize/10_busemann_default/regcell``, seed 0 of 8 there). On CPU with
    jax 0.9.1 the chord form reads 2.9e-4 at this seed, which is why the bound is 5e-4 and not lower
    (``13_busemann_release_audit/regression_cell.out`` in the same folder).
    """
    c, spatial, a, batch = 1.0, 64, 12.0, 128
    rng = np.random.default_rng([0, spatial, int(a)])
    u_BI = rng.standard_normal((batch, spatial))
    u_BI /= np.linalg.norm(u_BI, axis=-1, keepdims=True)
    x_s_BI = (np.sinh(a) / np.sqrt(c) * u_BI).astype(np.float32)
    x0_B1 = np.sqrt(1.0 / c + np.sum(x_s_BI.astype(np.float64) ** 2, -1, keepdims=True)).astype(np.float32)
    x32_BAi = np.concatenate([x0_B1, x_s_BI], -1)

    def logits(dtype):
        layer = HyperboloidBusemannMLR(
            in_dim=spatial + 1, out_dim=batch, rngs=nnx.Rngs(0), input_space="manifold", param_dtype=dtype, dtype=dtype
        )
        layer.kernel[...] = jnp.asarray(u_BI.astype(np.float32), dtype=dtype)
        layer.log_scale[...] = jnp.zeros((batch,), dtype=dtype)
        return np.asarray(layer(jnp.asarray(x32_BAi, dtype=dtype), c), dtype=np.float64)

    logits64_BK = logits(jnp.float64)
    assert np.allclose(np.diag(logits64_BK), a, atol=1e-3)  # the regime: aligned targets at a = 12
    err = float(np.max(np.abs(logits(jnp.float32) - logits64_BK)))
    assert err < 5e-4, err


def _np_bmlr_logits(s_D, kernel_KI, log_scale_K, bias_K, c):
    """The BMLR logits from the literal Busemann function, NumPy float64; a zero row scores ``log(√c·x₀)/√c``."""
    x0 = np.sqrt(1.0 / c + np.dot(s_D, s_D))
    norms_K = np.linalg.norm(kernel_KI, axis=-1)
    v_KI = np.where(norms_K[:, None] > 0, kernel_KI / np.where(norms_K > 0, norms_K, 1.0)[:, None], 0.0)
    busemann_K = np.log(np.sqrt(c) * (x0 - v_KI @ s_D)) / np.sqrt(c)
    return -np.exp(log_scale_K) * busemann_K + bias_K


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("radius", [0.0, 0.05, 2.0], ids=["origin", "near", "far"])
def test_bmlr_hyperboloid_zero_kernel_row_value_and_derivatives_match_fd(c, radius):
    """float64: a zero kernel row scores ``-alpha·log(√c·x₀)/√c + b``, with the derivatives of that.

    ``safe_normalize`` turns a zero kernel row into a zero direction, and the Busemann argument
    ``x₀ - ⟨x_s, v⟩`` is then ``x₀`` (the chord form adds the deficit ``1 - ‖v‖²`` for it). Logits,
    the Jacobian in the input point (moved along the sheet), the derivative in ``c`` and the
    ``log_scale`` gradient match central differences of a NumPy layer built on the literal formula,
    at the origin, on the near-origin branch and on the chord branch. The kernel gradient of the zero
    row is exactly zero (``safe_normalize``'s choice: the derivative of ``k/‖k‖`` does not exist at 0).
    """
    dtype, in_dim, h = jnp.float64, 4, 1e-6
    layer = HyperboloidBusemannMLR(
        in_dim=in_dim, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", param_dtype=dtype, dtype=dtype
    )
    kernel_KI = np.array([[0.0, 0.0, 0.0], [0.4, -1.2, 0.5], [-0.3, 0.2, 0.9]])
    log_scale_K, bias_K = np.array([0.3, -0.2, 0.1]), np.array([0.25, -0.1, 0.05])
    for name, value in (("kernel", kernel_KI), ("log_scale", log_scale_K), ("bias", bias_K)):
        getattr(layer, name)[...] = jnp.asarray(value, dtype)
    s_D = (radius / np.sqrt(c)) * np.array([0.48, -0.6, 0.64])

    def logits_K(s_D, cc):
        x_A = jnp.concatenate([jnp.sqrt(1.0 / cc + jnp.dot(s_D, s_D))[None], s_D])
        return layer(x_A[None], cc)[0]

    def np_logits_K(s_D, cc):
        return _np_bmlr_logits(s_D, kernel_KI, log_scale_K, bias_K, cc)

    x0 = np.sqrt(1.0 / c + np.dot(s_D, s_D))
    got_K = np.asarray(logits_K(jnp.asarray(s_D), c))
    np.testing.assert_allclose(got_K, np_logits_K(s_D, c), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(got_K[0], -np.exp(0.3) * np.log(np.sqrt(c) * x0) / np.sqrt(c) + 0.25, rtol=1e-14, atol=1e-15)

    jac_KD = np.asarray(jax.jacobian(logits_K)(jnp.asarray(s_D), jnp.float64(c)))
    fd_KD = np.stack([(np_logits_K(s_D + e, c) - np_logits_K(s_D - e, c)) / (2 * h) for e in h * np.eye(3)], -1)
    np.testing.assert_allclose(jac_KD, fd_KD, rtol=1e-8, atol=1e-8)
    dc_K = np.asarray(jax.jacobian(logits_K, argnums=1)(jnp.asarray(s_D), jnp.float64(c)))
    np.testing.assert_allclose(dc_K, (np_logits_K(s_D, c + h) - np_logits_K(s_D, c - h)) / (2 * h), rtol=1e-8, atol=1e-8)

    x_A = jnp.asarray(np.concatenate([[x0], s_D]))
    grads = nnx.grad(lambda m: m(x_A[None], c)[0, 0])(layer)
    assert np.all(np.asarray(grads.kernel[...])[0] == 0.0)
    step_K = np.array([h, 0.0, 0.0])
    fd_log_scale = (
        _np_bmlr_logits(s_D, kernel_KI, log_scale_K + step_K, bias_K, c)[0]
        - _np_bmlr_logits(s_D, kernel_KI, log_scale_K - step_K, bias_K, c)[0]
    ) / (2 * h)
    np.testing.assert_allclose(float(grads.log_scale[...][0]), fd_log_scale, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("layer_cls", [HyperboloidBusemannMLR, HyperboloidBusemannLinear], ids=["bmlr", "bfc"])
def test_hyperboloid_busemann_gradients_through_the_lifted_point_f32(layer_cls, c):
    """float32 at t = √c‖v_s‖ ∈ {30, 39}, input ``expmap_0(v)``: outputs and gradients match float64 on the same inputs.

    The manifold-input route behind the tangent-input layers' far-point test. With the quotient
    form of the Busemann argument the float32 input and kernel gradients here were off by 0.65 to 0.9
    relative to their largest entry from t = 29.5 on jax 0.9.1 (the backward pass of its division
    flushed an ~e^{-3t} intermediate to zero); the chord form measured ≤ 1.1e-6 at both radii on jax
    0.9.1 and 0.12.1 (``logs/2026-12-14_v2.0-finalize/10_busemann_default/limits_cpu``). On jax 0.12.1
    the quotient form also passes here; it failed from t ≈ 41 to 42 instead. The directions are random.
    """
    batch, in_dim, out_dim = 32, 17, 12
    layer32, layer64 = (
        layer_cls(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), input_space="manifold", param_dtype=dt, dtype=dt)
        for dt in (jnp.float32, jnp.float64)
    )
    n_rows = layer32.bias[...].shape[0]
    layer32.log_scale[...] = jnp.full((n_rows,), jnp.log(0.15), dtype=jnp.float32)
    layer32.bias[...] = 0.3 * jax.random.normal(jax.random.PRNGKey(2), (n_rows,), dtype=jnp.float32)
    _copy_params(layer64, layer32, jnp.float64)
    w32_BO = jax.random.normal(jax.random.PRNGKey(1), (batch, out_dim), dtype=jnp.float32)

    def lift_route(manifold):
        return lambda model, v_BA: model(jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_BA, c), c)

    for t in (30.0, 39.0):
        v32_BA = _ambient_tangent_rows(jax.random.PRNGKey(0), batch, in_dim, jnp.full((batch, 1), t), c).astype(jnp.float32)
        y32, g32, params32 = _out_and_grads(lift_route(get_hyperboloid(jnp.float32)), layer32, v32_BA, w32_BO)
        y64, g64, params64 = _out_and_grads(
            lift_route(get_hyperboloid(jnp.float64)), layer64, v32_BA.astype(jnp.float64), w32_BO.astype(jnp.float64)
        )
        assert jnp.isfinite(y32).all() and jnp.isfinite(g32).all(), t
        assert _max_rel(y32, y64) < 1e-5, (t, _max_rel(y32, y64))
        assert _max_rel(g32[:, 1:], g64[:, 1:]) < 1e-5, (t, _max_rel(g32[:, 1:], g64[:, 1:]))
        for p32, p64 in zip(params32, params64, strict=True):
            assert _max_rel(p32, p64) < 1e-5, (t, _max_rel(p32, p64))


@pytest.mark.parametrize("layer_cls", [HyperboloidBusemannLinear, HyperboloidBusemannMLR], ids=["bfc", "bmlr"])
@pytest.mark.parametrize(
    "bad_time, bad_spatial",
    [(np.inf, 0.3), (np.nan, 0.3), (1.3, np.nan)],
    ids=["inf-time", "nan-time", "nan-spatial"],
)
def test_busemann_row_with_non_finite_coordinate_stays_non_finite(layer_cls, bad_time, bad_spatial):
    """A diverged input row comes out non-finite, and leaves its batch neighbours bit-identical.

    ``HyperboloidBusemannLinear`` shares ``sinh_lift_to_hyperboloid`` with the PLFC layer, so it
    inherits the same contract: the ``±v_max`` clip guards finite scores only, and a Busemann logit
    that has already gone ``inf``/NaN is passed through rather than clipped to a plausible point.
    An infinite time coordinate on a finite spatial part would make the first term of the chord form
    ``1/(c(x₀ + R))`` zero, so the Busemann argument turns a non-finite time coordinate into NaN.
    """
    in_dim, out_dim, dtype = 5, 4, jnp.float32
    kwargs = {"use_gyro_bias": True} if layer_cls is HyperboloidBusemannLinear else {}
    layer = layer_cls(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        input_space="manifold",
        dtype=get_hyperboloid(dtype).dtype,
        **kwargs,
    )
    if layer_cls is HyperboloidBusemannLinear:
        layer.gyro_bias[...] = jnp.full_like(layer.gyro_bias[...], 0.1)  # zero-init would be a no-op

    good_BAi = _make_hyperboloid_points(jax.random.PRNGKey(0), 4, in_dim, dtype)
    bad_Ai = jnp.asarray([bad_time, bad_spatial] + [0.3] * (in_dim - 2), dtype=dtype)

    y_BAo = layer(jnp.concatenate([good_BAi, bad_Ai[None, :]], axis=0), C)
    # The same batch shape with a finite fifth row: one compiled program, so the comparison is bitwise
    # (a 4-row batch is a different program, whose GEMMs may round differently on a GPU).
    good_only_BAo = layer(jnp.concatenate([good_BAi, good_BAi[:1]], axis=0), C)

    assert not bool(jnp.isfinite(y_BAo[4]).any()), f"diverged row must stay loud, got {y_BAo[4]}"
    assert np.asarray(y_BAo[:4]).tobytes() == np.asarray(good_only_BAo[:4]).tobytes()


@pytest.mark.parametrize(
    "layer_cls, manifold_fn, make_pts, in_dim",
    [
        (HyperboloidBusemannMLR, get_hyperboloid, _make_hyperboloid_points, 5),
        (HyperboloidBusemannLinear, get_hyperboloid, _make_hyperboloid_points, 5),
        (PoincareBusemannMLR, get_poincare, _make_ball_points, 4),
        (PoincareBusemannLinear, get_poincare, _make_ball_points, 4),
    ],
    ids=["bmlr-hyperboloid", "bfc-hyperboloid", "bmlr-poincare", "bfc-poincare"],
)
def test_busemann_runaway_log_scale_is_non_finite_f32(layer_cls, manifold_fn, make_pts, in_dim):
    """A ``log_scale`` past float32 ``exp`` overflow (~88.7) gives a non-finite output.

    Regression: ``alpha = capped_exp(log_scale)`` saturated at ``exp(87.8)``, so a runaway parameter
    gave a finite logit with an exactly-zero ``log_scale`` gradient. ``PoincareBusemannLinear``'s
    output map clipped the resulting ``±inf`` logits to ``±v_max``, so it stayed finite.
    """
    dtype = jnp.float32
    layer = layer_cls(
        in_dim=in_dim, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0), param_dtype=dtype, dtype=manifold_fn(dtype).dtype
    )
    layer.log_scale[...] = jnp.full_like(layer.log_scale[...], 100.0)
    x_BI = make_pts(jax.random.PRNGKey(0), 4, in_dim, dtype)

    y_BO = layer(x_BI, C)

    assert not bool(jnp.isfinite(y_BO).any()), f"runaway log_scale saturated finite: {y_BO}"


@pytest.mark.parametrize("c", [0.01, 1.0])
def test_bfc_poincare_saturated_scores_stay_at_boundary_f32(c):
    """Saturated Busemann scores must lift to the ball's edge in float32, not collapse to the origin.

    Regression: the Poincaré output map squared ω = sinh(√c·u)/√c, so ``sum(ω**2)`` overflowed once
    O·sinh²(v_max)/c passed FLT_MAX (here v_max = 44, O = 64: sinh(44)² ≈ 4e37), and the output became
    exactly the origin with an exactly-zero gradient and no NaN. ``log_scale + log(1e6)`` scales every
    ``alpha_k`` by 1e6, which pushes most of the √c·u past the ``v_max`` clip.
    """
    in_dim, out_dim, v_max = 16, 64, 44.0
    layer = PoincareBusemannLinear(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(0),
        v_max=v_max,
        input_space="manifold",
        dtype=get_poincare(jnp.float32).dtype,
    )
    u_BI = jax.random.normal(jax.random.PRNGKey(0), (4, in_dim), dtype=jnp.float32)
    x_BI = 0.9 / jnp.sqrt(c) * u_BI / jnp.linalg.norm(u_BI, axis=-1, keepdims=True)  # 0.9 of the ball radius
    layer.log_scale[...] = layer.log_scale[...] + jnp.log(1e6)

    def loss_fn(m):
        return jnp.sum(m(x_BI, c))

    y_BO = nnx.jit(lambda m: m(x_BI, c))(layer)
    _loss, grads = nnx.jit(nnx.value_and_grad(loss_fn))(layer)
    radius_B = jnp.sqrt(c) * jnp.linalg.norm(y_BO, axis=-1)

    assert jnp.all(jnp.isfinite(y_BO)), "non-finite output"
    assert jnp.all(radius_B > 0.99), f"rows left the ball's edge (√c·‖y‖ = {radius_B})"
    for _, value in jax.tree_util.tree_flatten_with_path(nnx.state(grads, nnx.Param))[0]:
        assert jnp.all(jnp.isfinite(value)), "gradients contain NaN or Inf"


# --------------------------------------------------------------------------- #
# Poincaré tangent input: scored from v, without the ball point expmap_0(v)
# --------------------------------------------------------------------------- #
POINCARE_LAYERS = [PoincareBusemannMLR, PoincareBusemannLinear]
POINCARE_IDS = ["bmlr", "bfc"]


def _tangent_rows(key, batch, in_dim, t_B1, c):
    """Float64 rows of scaled norm ``t = √c‖v‖`` in random directions."""
    u_BI = jax.random.normal(key, (batch, in_dim), dtype=jnp.float64)
    return jnp.asarray(t_B1, dtype=jnp.float64) / jnp.sqrt(c) * u_BI / jnp.linalg.norm(u_BI, axis=-1, keepdims=True)


def _copy_params(layer, source, dtype):
    """Copy ``source``'s kernel, log_scale and bias into ``layer``, cast to ``dtype``."""
    for name in ("kernel", "log_scale", "bias"):
        getattr(layer, name)[...] = getattr(source, name)[...].astype(dtype)


def _out_and_grads(route, layer, v_BI, w_BO):
    """``route(layer, v)`` and the gradients of ``sum(w * route(layer, v))`` wrt ``v`` and the parameters."""
    grads, g_BI = nnx.grad(lambda m, v: jnp.sum(w_BO * route(m, v)), argnums=(0, 1))(layer, v_BI)
    return route(layer, v_BI), g_BI, (grads.kernel[...], grads.log_scale[...], grads.bias[...])


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("layer_cls", POINCARE_LAYERS, ids=POINCARE_IDS)
def test_poincare_busemann_tangent_input_matches_the_ball_route(layer_cls, c):
    """float64, t = √c‖v‖ ≤ 3: the tangent-input layer equals the route through the ball it replaced.

    That route lifted v first: expmap_0, then the manifold-input layer. The rows straddle the t = 1
    seam between the two closed forms of ``Poincare._busemann_tangent``, three of them within 1e-7 of
    it. Outputs, input gradients and parameter gradients agree to 1e-12 relative to their largest
    entry (measured ≤ 3e-14).
    """
    dtype, batch, in_dim, out_dim = jnp.float64, 32, 12, 8
    manifold = get_poincare(dtype)
    kwargs = dict(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), param_dtype=dtype, dtype=dtype)
    tangent = layer_cls(input_space="tangent", **kwargs)
    ball = layer_cls(input_space="manifold", **{**kwargs, "rngs": nnx.Rngs(0)})
    key_s, key_b, key_t, key_u, key_w = jax.random.split(jax.random.PRNGKey(1), 5)
    # Move alpha and the bias off their init so every parameter gradient is exercised.
    tangent.log_scale[...] = tangent.log_scale[...] + 0.3 * jax.random.normal(key_s, (out_dim,), dtype=dtype)
    tangent.bias[...] = 0.3 * jax.random.normal(key_b, (out_dim,), dtype=dtype)
    _copy_params(ball, tangent, dtype)
    seam_B1 = jnp.array([[1.0 - 1e-7], [1.0], [1.0 + 1e-7]], dtype=dtype)
    t_B1 = jnp.concatenate([jax.random.uniform(key_t, (batch - 3, 1), dtype=dtype, minval=0.05, maxval=3.0), seam_B1])
    v_BI = _tangent_rows(key_u, batch, in_dim, t_B1, c)
    w_BO = jax.random.normal(key_w, (batch, out_dim), dtype=dtype)

    def ball_route(model, v_BI):
        return model(jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_BI, c), c)

    y_new, g_new, params_new = _out_and_grads(lambda m, v: m(v, c), tangent, v_BI, w_BO)
    y_old, g_old, params_old = _out_and_grads(ball_route, ball, v_BI, w_BO)
    assert _max_rel(y_new, y_old) < 1e-12, _max_rel(y_new, y_old)
    assert _max_rel(g_new, g_old) < 1e-12, _max_rel(g_new, g_old)
    for p_new, p_old in zip(params_new, params_old, strict=True):
        assert _max_rel(p_new, p_old) < 1e-12, _max_rel(p_new, p_old)


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("layer_cls", POINCARE_LAYERS, ids=POINCARE_IDS)
def test_poincare_busemann_tangent_input_origin_jacobian(layer_cls, c):
    """float64: the input Jacobian at v = 0 matches central finite differences.

    The cancellation-free form of ``Poincare._busemann_tangent`` is built from t = √c‖v‖ and
    v̂ = v/‖v‖, whose cone singularities at the origin cancel only in the sum. Differentiated as
    written it returns a zero Jacobian there, which would silently stop the gradient to whatever
    produced an all-zero feature row. The BMLR Jacobian is also closed-form, ∂u_k/∂v = 2·alpha_k·ω_k,
    since B^ω(expmap_0(v)) = -2⟨ω, v⟩ + O(‖v‖²).
    """
    dtype, in_dim, out_dim, h = jnp.float64, 12, 8, 1e-6
    layer = layer_cls(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), input_space="tangent", param_dtype=dtype, dtype=dtype)
    layer.bias[...] = 0.3 * jax.random.normal(jax.random.PRNGKey(2), (out_dim,), dtype=dtype)

    def layer_O(v_I):
        return layer(v_I[None, :], c)[0]

    jac_OI = jax.jacobian(layer_O)(jnp.zeros((in_dim,), dtype=dtype))
    fd_OI = jnp.stack([(layer_O(h * e_I) - layer_O(-h * e_I)) / (2 * h) for e_I in jnp.eye(in_dim, dtype=dtype)], axis=-1)
    assert _max_rel(jac_OI, fd_OI) < 1e-7, _max_rel(jac_OI, fd_OI)  # measured ≤ 2.2e-10 (FD rounding, ~eps/h)
    if layer_cls is PoincareBusemannMLR:
        kernel_OI = layer.kernel[...]
        omega_OI = kernel_OI / jnp.linalg.norm(kernel_OI, axis=-1, keepdims=True)
        expected_OI = 2 * jnp.exp(layer.log_scale[...])[:, None] * omega_OI
        assert _max_rel(jac_OI, expected_OI) < 1e-12, _max_rel(jac_OI, expected_OI)


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("layer_cls", POINCARE_LAYERS, ids=POINCARE_IDS)
def test_poincare_busemann_tangent_input_far_point_f32(layer_cls, c):
    """float32 at t = √c‖v‖ = 8: outputs and input gradients match float64 on the same inputs and parameters.

    The lift onto the ball capped this input at the float32 ceiling t ≈ 6.33 (c = 1), past which the
    score was constant along the ray: outputs 6.3e-2 … 2.1e-1 and input gradients 1.0 … 1.2 off
    relative to their largest entry, the radial derivative being zero. Here 4.8e-7 and 1.3e-6 at most.
    """
    batch, in_dim, out_dim, t = 32, 16, 12, 8.0
    layer32, layer64 = (
        layer_cls(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), input_space="tangent", param_dtype=dt, dtype=dt)
        for dt in (jnp.float32, jnp.float64)
    )
    layer32.bias[...] = 0.3 * jax.random.normal(jax.random.PRNGKey(2), (out_dim,), dtype=jnp.float32)
    _copy_params(layer64, layer32, jnp.float64)
    v32_BI = _tangent_rows(jax.random.PRNGKey(0), batch, in_dim, jnp.full((batch, 1), t), c).astype(jnp.float32)
    w32_BO = jax.random.normal(jax.random.PRNGKey(1), (batch, out_dim), dtype=jnp.float32)

    def out_and_grad(layer, v_BI, w_BO):
        return layer(v_BI, c), jax.grad(lambda v: jnp.sum(w_BO * layer(v, c)))(v_BI)

    y32_BO, g32_BI = out_and_grad(layer32, v32_BI, w32_BO)
    y64_BO, g64_BI = out_and_grad(layer64, v32_BI.astype(jnp.float64), w32_BO.astype(jnp.float64))
    assert jnp.isfinite(y32_BO).all() and jnp.isfinite(g32_BI).all()
    assert _max_rel(y32_BO, y64_BO) < 5e-6, _max_rel(y32_BO, y64_BO)
    assert _max_rel(g32_BI, g64_BI) < 2e-5, _max_rel(g32_BI, g64_BI)


# --------------------------------------------------------------------------- #
# Hyperboloid tangent input: scored from v, without the lifted point expmap_0(v)
# --------------------------------------------------------------------------- #
HYPERBOLOID_LAYERS = [HyperboloidBusemannMLR, HyperboloidBusemannLinear]
HYPERBOLOID_IDS = ["bmlr", "bfc"]


def _ambient_tangent_rows(key, batch, in_dim, t_B1, c):
    """Float64 tangent vectors ``(0, v_s)`` at the origin, ``t = √c‖v_s‖``, random directions."""
    return jnp.pad(_tangent_rows(key, batch, in_dim - 1, t_B1, c), ((0, 0), (1, 0)))


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("layer_cls", HYPERBOLOID_LAYERS, ids=HYPERBOLOID_IDS)
def test_hyperboloid_busemann_tangent_input_matches_the_lift_route(layer_cls, c):
    """float64, t = √c‖v_s‖ ≤ 12: the tangent-input layer equals the route through the lifted point it replaced.

    That route lifted v first: expmap_0, then the manifold-input layer. The rows straddle the t = 2
    seam between the two closed forms of ``Hyperboloid._busemann_tangent``, three of them within 1e-7
    of it. Outputs, input gradients and parameter gradients agree to 1e-12 relative to their largest
    entry (measured ≤ 1.4e-15).
    """
    dtype, batch, in_dim, out_dim = jnp.float64, 32, 13, 9
    manifold = get_hyperboloid(dtype)
    kwargs = dict(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), param_dtype=dtype, dtype=dtype)
    tangent = layer_cls(input_space="tangent", **kwargs)
    lifted = layer_cls(input_space="manifold", **{**kwargs, "rngs": nnx.Rngs(0)})
    n_rows = tangent.bias[...].shape[0]
    key_s, key_b, key_t, key_u, key_w = jax.random.split(jax.random.PRNGKey(1), 5)
    # Move alpha and the bias off their init so every parameter gradient is exercised.
    tangent.log_scale[...] = tangent.log_scale[...] + 0.3 * jax.random.normal(key_s, (n_rows,), dtype=dtype)
    tangent.bias[...] = 0.3 * jax.random.normal(key_b, (n_rows,), dtype=dtype)
    _copy_params(lifted, tangent, dtype)
    seam_B1 = jnp.array([[2.0 - 1e-7], [2.0], [2.0 + 1e-7]], dtype=dtype)
    t_B1 = jnp.concatenate([jax.random.uniform(key_t, (batch - 3, 1), dtype=dtype, minval=0.05, maxval=12.0), seam_B1])
    v_BA = _ambient_tangent_rows(key_u, batch, in_dim, t_B1, c)
    w_BO = jax.random.normal(key_w, (batch, out_dim), dtype=dtype)

    def lift_route(model, v_BA):
        return model(jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_BA, c), c)

    y_new, g_new, params_new = _out_and_grads(lambda m, v: m(v, c), tangent, v_BA, w_BO)
    y_old, g_old, params_old = _out_and_grads(lift_route, lifted, v_BA, w_BO)
    assert _max_rel(y_new, y_old) < 1e-12, _max_rel(y_new, y_old)
    assert _max_rel(g_new, g_old) < 1e-12, _max_rel(g_new, g_old)
    for p_new, p_old in zip(params_new, params_old, strict=True):
        assert _max_rel(p_new, p_old) < 1e-12, _max_rel(p_new, p_old)


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("layer_cls", HYPERBOLOID_LAYERS, ids=HYPERBOLOID_IDS)
def test_hyperboloid_busemann_tangent_input_derivatives_at_origin_and_seam(layer_cls, c):
    """float64: the input Jacobian at v = 0 and at the t = 2 seam matches central finite differences.

    The points lie on one ray ``s·u``; kernel row 0 is ``u`` (aligned) and row 1 is ``-u``
    (anti-aligned). At t = 2 the stencil straddles the seam between the two closed forms of
    ``Hyperboloid._busemann_tangent``; t = 2 ± 1e-3 test each side. The cancellation-free form is built
    from t = √c‖v_s‖ and v̂, whose cone singularities at the origin cancel only in the sum:
    differentiated as written it would return a zero Jacobian at v = 0. The BMLR Jacobian is also
    closed-form there, and on the two ray-aligned rows at every point: B^{±u}(expmap_0(s·u)) = ∓s, so
    ∂u_k/∂v_s = alpha_k·ω_k for those rows, and for every row at v = 0. The time slot is not read.
    """
    dtype, in_dim, out_dim, h = jnp.float64, 13, 9, 1e-6
    layer = layer_cls(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), input_space="tangent", param_dtype=dtype, dtype=dtype)
    n_rows = layer.bias[...].shape[0]
    key_u, key_b = jax.random.split(jax.random.PRNGKey(2))
    u_I = jax.random.normal(key_u, (in_dim - 1,), dtype=dtype)
    u_I = u_I / jnp.linalg.norm(u_I)
    layer.kernel[...] = layer.kernel[...].at[0].set(0.7 * u_I).at[1].set(-1.3 * u_I)
    layer.bias[...] = 0.3 * jax.random.normal(key_b, (n_rows,), dtype=dtype)
    omega_KI = layer.kernel[...] / jnp.linalg.norm(layer.kernel[...], axis=-1, keepdims=True)
    alpha_K = jnp.exp(layer.log_scale[...])

    def layer_O(v_A):
        return layer(v_A[None, :], c)[0]

    for t in (0.0, 2.0 - 1e-3, 2.0, 2.0 + 1e-3):
        v_A = jnp.concatenate([jnp.zeros((1,), dtype=dtype), (t / jnp.sqrt(c)) * u_I])
        jac_OA = jax.jacobian(layer_O)(v_A)
        fd_OA = jnp.stack(
            [(layer_O(v_A + h * e_A) - layer_O(v_A - h * e_A)) / (2 * h) for e_A in jnp.eye(in_dim, dtype=dtype)], -1
        )
        assert _max_rel(jac_OA, fd_OA) < 1e-7, (t, _max_rel(jac_OA, fd_OA))  # measured ≤ 2.2e-9 (FD rounding)
        assert bool(jnp.all(jac_OA[:, 0] == 0.0)), (t, jac_OA[:, 0])
        if layer_cls is HyperboloidBusemannMLR:
            rows = slice(None) if t == 0.0 else slice(0, 2)
            expected_OI = alpha_K[:, None] * omega_KI
            assert _max_rel(jac_OA[rows, 1:], expected_OI[rows]) < 1e-12, (t, _max_rel(jac_OA[rows, 1:], expected_OI[rows]))


@pytest.mark.parametrize("c", [0.3, 1.0])
@pytest.mark.parametrize("layer_cls", HYPERBOLOID_LAYERS, ids=HYPERBOLOID_IDS)
def test_hyperboloid_busemann_tangent_input_far_point_f32(layer_cls, c):
    """float32 at t = √c‖v_s‖ ∈ {12, 20, 40, 50}: outputs and all gradients match float64 on the same inputs and parameters.

    Through the lifted point, with the quotient form that ``hyperboloid._busemann_arg`` used before
    the chord form, the float32 gradients broke from t = 30 on CPU with jax 0.9.1: the backward pass
    of its division flushed a ~e^{-3t} intermediate to zero, so the input and kernel gradients were
    5e-2 … 1.07 off relative to their largest entry while the scores stayed right (the chord form
    holds there to t ≈ 40, and to the overflow of the point on jax 0.12.1; see
    ``test_hyperboloid_busemann_gradients_through_the_lifted_point_f32``). At t = 50 the lifted point
    overflows and the outputs are NaN. Here every
    quantity is within 1.4e-6 (measured). The directions are random: an ω within float32 rounding of
    v̂ is ill-conditioned by either route (see ``Hyperboloid._busemann_tangent``). alpha = 0.15 keeps
    the BFC's √c·u below its v_max clip at t = 50.
    """
    batch, in_dim, out_dim = 32, 17, 12
    layer32, layer64 = (
        layer_cls(in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), input_space="tangent", param_dtype=dt, dtype=dt)
        for dt in (jnp.float32, jnp.float64)
    )
    n_rows = layer32.bias[...].shape[0]
    layer32.log_scale[...] = jnp.full((n_rows,), jnp.log(0.15), dtype=jnp.float32)
    layer32.bias[...] = 0.3 * jax.random.normal(jax.random.PRNGKey(2), (n_rows,), dtype=jnp.float32)
    _copy_params(layer64, layer32, jnp.float64)
    w32_BO = jax.random.normal(jax.random.PRNGKey(1), (batch, out_dim), dtype=jnp.float32)

    for t in (12.0, 20.0, 40.0, 50.0):
        v32_BA = _ambient_tangent_rows(jax.random.PRNGKey(0), batch, in_dim, jnp.full((batch, 1), t), c).astype(jnp.float32)
        y32, g32, params32 = _out_and_grads(lambda m, v: m(v, c), layer32, v32_BA, w32_BO)
        y64, g64, params64 = _out_and_grads(
            lambda m, v: m(v, c), layer64, v32_BA.astype(jnp.float64), w32_BO.astype(jnp.float64)
        )
        assert jnp.isfinite(y32).all() and jnp.isfinite(g32).all(), t
        assert _max_rel(y32, y64) < 1e-5, (t, _max_rel(y32, y64))
        assert _max_rel(g32, g64) < 1e-5, (t, _max_rel(g32, g64))
        for p32, p64 in zip(params32, params64, strict=True):
            assert _max_rel(p32, p64) < 1e-5, (t, _max_rel(p32, p64))


@pytest.mark.parametrize("shape", [(5,), (2, 3, 5)], ids=["1d", "3d"])
def test_busemann_fc_poincare_output_accepts_any_leading_shape(shape):
    """``busemann_fc_poincare_output`` maps any ``(..., O)`` array row by row: a single row and a
    (2, 3, O) stack equal the 2D call on the flattened rows. v1.5.2 indexed ``[:, 0]`` and crashed."""
    from hyperbolix.nn import busemann_fc_poincare_output

    u = 3.0 * jax.random.normal(jax.random.PRNGKey(0), shape, dtype=jnp.float64)
    got = busemann_fc_poincare_output(u, C, v_max=10.0)
    flat = busemann_fc_poincare_output(u.reshape(-1, shape[-1]), C, v_max=10.0)
    assert got.shape == shape
    assert jnp.array_equal(got.reshape(-1, shape[-1]), flat)


def test_busemann_layers_reject_degenerate_dimensions():
    """Ambient Hyperboloid dims < 2 and Poincaré dims < 1 raise ValueError instead of ZeroDivisionError."""
    with pytest.raises(ValueError, match="in_dim"):
        HyperboloidBusemannLinear(in_dim=1, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="out_dim"):
        HyperboloidBusemannLinear(in_dim=4, out_dim=1, input_space="manifold", rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="in_dim"):
        HyperboloidBusemannMLR(in_dim=1, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="in_dim"):
        PoincareBusemannLinear(in_dim=0, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="out_dim"):
        PoincareBusemannLinear(in_dim=4, out_dim=0, input_space="manifold", rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="in_dim"):
        PoincareBusemannMLR(in_dim=0, out_dim=4, input_space="manifold", rngs=nnx.Rngs(0))


# --------------------------------------------------------------------------- #
# centered_score=True: the Busemann score without its direction-independent part
# --------------------------------------------------------------------------- #
CENTERED_CASES = [("hyperboloid", "manifold"), ("hyperboloid", "tangent"), ("poincare", "manifold"), ("poincare", "tangent")]
CENTERED_IDS = [f"{m}-{s}" for m, s in CENTERED_CASES]


def _centered_input(manifold_name, input_space, z_BD, c):
    """The layer input for free coordinates ``z``: ``(√(1/c + ‖z‖²), z)`` or ``(0, z)`` on the hyperboloid, else ``z``."""
    if manifold_name == "poincare":
        return z_BD
    if input_space == "tangent":
        return jnp.pad(z_BD, ((0, 0), (1, 0)))
    x0_B1 = jnp.sqrt(1.0 / c + jnp.sum(z_BD**2, axis=-1, keepdims=True))
    return jnp.concatenate([x0_B1, z_BD], axis=-1)


def _centered_coords(manifold_name, input_space, a_B, u_BD, c):
    """Free coordinates ``z`` of the point at scaled radius ``a`` in the unit direction ``u`` (NumPy float64)."""
    a_B1, sqrt_c = np.asarray(a_B, dtype=np.float64)[:, None], np.sqrt(c)
    scale = {
        ("hyperboloid", "manifold"): np.sinh(a_B1),  # x_s
        ("hyperboloid", "tangent"): a_B1,  # v_s, the point sits at a = √c‖v_s‖
        ("poincare", "manifold"): np.tanh(a_B1 / 2),  # the ball point
        ("poincare", "tangent"): a_B1 / 2,  # v, the point sits at a = 2√c‖v‖
    }[(manifold_name, input_space)]
    return scale / sqrt_c * np.asarray(u_BD, dtype=np.float64)


def _np_centered_scores(manifold_name, input_space, z_D, kernel_KD, log_scale_K, bias_K, c):
    """``-(alpha/√c)·log(1 - ⟨v_k, tanh(a)·x̂⟩) + b`` written literally in NumPy float64, an oracle independent of the code.

    ``tanh(a)·x̂`` from ``z``: ``x_s/x₀`` (hyperboloid point), ``tanh(√c‖v‖)·v̂`` (hyperboloid tangent),
    ``2√c·x/(1 + c‖x‖²)`` (ball point), ``tanh(2√c‖v‖)·v̂`` (ball tangent). A zero kernel row is the zero direction.
    """
    sqrt_c, n = np.sqrt(c), np.linalg.norm(z_D)
    if (manifold_name, input_space) == ("hyperboloid", "manifold"):
        p_D = z_D / np.sqrt(1.0 / c + np.dot(z_D, z_D))
    elif (manifold_name, input_space) == ("poincare", "manifold"):
        p_D = 2 * sqrt_c * z_D / (1.0 + c * np.dot(z_D, z_D))
    else:
        k = 1.0 if manifold_name == "hyperboloid" else 2.0
        p_D = np.tanh(k * sqrt_c * n) / n * z_D if n > 0 else np.zeros_like(z_D)
    norms_K = np.linalg.norm(kernel_KD, axis=-1)
    v_KD = kernel_KD / np.where(norms_K > 0, norms_K, 1.0)[:, None]
    return -np.exp(log_scale_K) / sqrt_c * np.log(1.0 - v_KD @ p_D) + bias_K


def _centered_score_fn(manifold_name, input_space, dtype, centered=True):
    """``(z, c, kernel, log_scale, bias) -> scores`` of one point through ``_busemann_score(..., centered=centered)``."""
    from hyperbolix.nn.busemann_core import _busemann_score

    manifold = get_hyperboloid(dtype) if manifold_name == "hyperboloid" else get_poincare(dtype)

    def fn(z_D, c, kernel_KD, log_scale_K, bias_K):
        x_1I = _centered_input(manifold_name, input_space, z_D[None], c)
        return _busemann_score(manifold, x_1I, kernel_KD, log_scale_K, bias_K, c, input_space, centered=centered)[0]

    return fn


@pytest.mark.parametrize(
    "layer_cls, in_dim", [(HyperboloidBusemannLinear, 9), (PoincareBusemannLinear, 8)], ids=["hyp", "poi"]
)
def test_centered_score_init_is_fan_out_weight_norm(layer_cls, in_dim):
    """``centered_score=True`` draws the kernel at ``std = out_spatial**-0.5`` from the same key as the default, with
    ``log_scale = log‖row‖`` and a zero bias; ``centered_score=False`` is the default layer's parameters bit for bit."""
    out_dim = 33 if layer_cls is HyperboloidBusemannLinear else 32  # out_spatial = 32
    in_spatial = 8
    kw = dict(in_dim=in_dim, out_dim=out_dim, input_space="manifold", param_dtype=jnp.float32)
    default = layer_cls(rngs=nnx.Rngs(3), **kw)
    explicit_off = layer_cls(rngs=nnx.Rngs(3), centered_score=False, **kw)
    centered = layer_cls(rngs=nnx.Rngs(3), centered_score=True, **kw)
    for name in ("kernel", "log_scale", "bias"):
        assert np.asarray(getattr(explicit_off, name)[...]).tobytes() == np.asarray(getattr(default, name)[...]).tobytes()
    # Same normal draw, rescaled: (2·in·out)^{-1/2} → out^{-1/2}.
    ratio = (2 * in_spatial * 32) ** 0.5 / 32**0.5
    np.testing.assert_allclose(centered.kernel[...], default.kernel[...] * ratio, rtol=1e-6)
    np.testing.assert_allclose(centered.log_scale[...], jnp.log(jnp.linalg.norm(centered.kernel[...], axis=-1)), rtol=1e-6)
    assert np.all(np.asarray(centered.bias[...]) == 0.0)
    alpha_median = float(jnp.median(jnp.exp(centered.log_scale[...])))
    assert 0.6 * (in_spatial / 32) ** 0.5 < alpha_median < 1.4 * (in_spatial / 32) ** 0.5, alpha_median


@pytest.mark.parametrize("manifold_name, input_space", CENTERED_CASES, ids=CENTERED_IDS)
def test_centered_score_is_busemann_minus_log_cosh_f64(manifold_name, input_space):
    """float64: the centered score equals ``-alpha·(B^v(x) - log(cosh a)/√c) + b`` of the default score.

    Random points at scaled radius 0 to 8 and random kernel rows; the default score (``centered=False``) is the
    library's Busemann function, ``a`` is the radius the point was built at. Also equals the literal formula.
    """
    from hyperbolix.nn.busemann_core import _busemann_score

    dtype, batch, dim, n_out, c = jnp.float64, 48, 6, 5, C
    key_u, key_a, key_k, key_s, key_b = jax.random.split(jax.random.PRNGKey(7), 5)
    u_BD = jax.random.normal(key_u, (batch, dim), dtype=dtype)
    u_BD = u_BD / jnp.linalg.norm(u_BD, axis=-1, keepdims=True)
    a_B = jax.random.uniform(key_a, (batch,), dtype=dtype, minval=0.0, maxval=8.0).at[0].set(0.0)
    z_BD = jnp.asarray(_centered_coords(manifold_name, input_space, a_B, u_BD, c))
    x_BI = _centered_input(manifold_name, input_space, z_BD, c)
    kernel_KD = jax.random.normal(key_k, (n_out, dim), dtype=dtype)
    log_scale_K = 0.3 * jax.random.normal(key_s, (n_out,), dtype=dtype)
    bias_K = 0.3 * jax.random.normal(key_b, (n_out,), dtype=dtype)
    manifold = get_hyperboloid(dtype) if manifold_name == "hyperboloid" else get_poincare(dtype)

    centered_BK = _busemann_score(manifold, x_BI, kernel_KD, log_scale_K, bias_K, c, input_space, centered=True)
    default_BK = _busemann_score(manifold, x_BI, kernel_KD, log_scale_K, bias_K, c, input_space)
    log_cosh_B1 = (jnp.log(jnp.cosh(a_B)) / jnp.sqrt(c))[:, None]
    expected_BK = default_BK + jnp.exp(log_scale_K)[None, :] * log_cosh_B1
    assert _max_rel(centered_BK, expected_BK) < 1e-12, _max_rel(centered_BK, expected_BK)
    literal_BK = np.stack(
        [
            _np_centered_scores(
                manifold_name,
                input_space,
                np.asarray(z),
                np.asarray(kernel_KD),
                np.asarray(log_scale_K),
                np.asarray(bias_K),
                c,
            )
            for z in z_BD
        ]
    )
    assert _max_rel(centered_BK, literal_BK) < 1e-12, _max_rel(centered_BK, literal_BK)


@pytest.mark.parametrize("manifold_name, input_space", CENTERED_CASES, ids=CENTERED_IDS)
def test_centered_score_far_points_float32_matches_float64(manifold_name, input_space):
    """float32 vs float64 on the same float32 inputs and kernel, at scaled radius 6 to 10, random and aligned directions.

    The aligned rows are the input's own direction, where the argument ``1 - tanh(a)·⟨v, x̂⟩`` is ``1 - tanh a``,
    about ``2e^{-2a}``. On the ball the stored point is the limit there: ``‖v - √c·x‖²`` reads ``1 - √c‖x‖ ≈ 2e^{-a}``
    off ``√c·x``, whose rounding is ``eps`` (as for the default score), so the aligned bound is ``8·eps·e^a``. The
    naive ``busemann - log(cosh a)/√c`` of the ball point cancels two ``log(1 - c‖x‖²)`` read off the stored point,
    and fails the random-direction bound by orders of magnitude; on the hyperboloid and for tangent input it does
    not fail.
    """
    from hyperbolix.nn.busemann_core import _busemann_score

    batch, dim, n_rand, c = 32, 8, 6, C
    key_u, key_a, key_k = jax.random.split(jax.random.PRNGKey(11), 3)
    u_BD = jax.random.normal(key_u, (batch, dim), dtype=jnp.float64)
    u_BD = u_BD / jnp.linalg.norm(u_BD, axis=-1, keepdims=True)
    a_B = jax.random.uniform(key_a, (batch,), dtype=jnp.float64, minval=6.0, maxval=10.0)
    z32_BD = jnp.asarray(_centered_coords(manifold_name, input_space, a_B, u_BD, c), dtype=jnp.float32)
    rand_KD = jax.random.normal(key_k, (n_rand, dim), dtype=jnp.float32)
    zero_K = jnp.zeros((batch,), dtype=jnp.float32)  # log_scale = bias = 0: the score is -centered

    def scores(dtype, kernel_KD):
        manifold = get_hyperboloid(dtype) if manifold_name == "hyperboloid" else get_poincare(dtype)
        x_BI = _centered_input(manifold_name, input_space, z32_BD.astype(jnp.float64), c).astype(dtype)
        if manifold_name == "hyperboloid" and input_space == "manifold":
            x_BI = _centered_input(manifold_name, input_space, z32_BD, c)  # the float32 time coordinate is the input
        k = kernel_KD.astype(dtype)
        return _busemann_score(
            manifold,
            x_BI.astype(dtype),
            k,
            zero_K[: k.shape[0]].astype(dtype),
            zero_K[: k.shape[0]].astype(dtype),
            c,
            input_space,
            centered=True,
        )

    # Random rows, then per point its own direction (aligned): row b of the second kernel for point b.
    s32_BK, s64_BK = scores(jnp.float32, rand_KD), scores(jnp.float64, rand_KD)
    err_rand = float(jnp.max(jnp.abs(s32_BK - s64_BK)))
    aligned_BD = z32_BD / jnp.linalg.norm(z32_BD, axis=-1, keepdims=True)
    al32_B = jnp.diagonal(scores(jnp.float32, aligned_BD))
    al64_B = jnp.diagonal(scores(jnp.float64, aligned_BD))
    err_al_B = jnp.abs(al32_B - al64_B)
    eps32 = float(jnp.finfo(jnp.float32).eps)
    assert jnp.isfinite(s32_BK).all() and jnp.isfinite(al32_B).all()
    assert err_rand < 2e-6, err_rand
    if manifold_name == "poincare" and input_space == "manifold":
        assert bool(jnp.all(err_al_B < 8 * eps32 * jnp.exp(a_B) / jnp.sqrt(c))), float(jnp.max(err_al_B / jnp.exp(a_B)))
        # Naive: the default score's Busemann function minus log(cosh a)/√c, all in float32.
        manifold32 = get_poincare(jnp.float32)
        x32_BI = z32_BD
        a32_B = jnp.sqrt(jnp.float32(c)) * jax.vmap(manifold32.dist_0, in_axes=(0, None))(x32_BI, c)
        busemann_BK = _busemann_score(manifold32, x32_BI, rand_KD, zero_K[:n_rand], zero_K[:n_rand], c, input_space)
        naive_BK = busemann_BK + (jnp.log(jnp.cosh(a32_B)) / jnp.sqrt(jnp.float32(c)))[:, None]
        err_naive = float(jnp.max(jnp.abs(naive_BK - s64_BK)))
        assert err_naive > 50 * 2e-6, err_naive
    else:
        assert float(jnp.max(err_al_B)) < 2e-5, float(jnp.max(err_al_B))


# Points per case, as (scaled radius a, label): the origin, each side of every branch seam (the hyperboloid point
# switches at √c‖x_s‖ = sinh a = 0.1, the tangent forms at a = 0.1; the ball form has none) and a far point.
_SEAM_A = {
    ("hyperboloid", "manifold"): float(np.arcsinh(0.1)),
    ("hyperboloid", "tangent"): 0.1,
    ("poincare", "tangent"): 0.1,
}


@pytest.mark.parametrize("c", [0.7, 1e-3], ids=["c0.7", "c1e-3"])
@pytest.mark.parametrize("manifold_name, input_space", CENTERED_CASES, ids=CENTERED_IDS)
def test_centered_score_derivatives_match_fd_of_the_formula(manifold_name, input_space, c):
    """float64: derivatives of the centered score in the input, c, kernel, log_scale and bias match central
    differences of the literal formula (``_np_centered_scores``), an oracle that shares no spelling with the code.

    Rows: a zero kernel row (dead output: score ``b``, zero kernel gradient from ``safe_normalize``), a row along the
    input's direction, one against it, and a generic one. Points: the origin (tangent input exactly zero), each side of
    the near-origin seam and a far point. At the origin the mixed derivative ``∂²/∂c∂z`` is also checked against
    central differences in ``c`` of the autodiff Jacobian (second-order methods with a learnable ``c``).
    """
    dtype, sqrt_c = jnp.float64, np.sqrt(c)
    u_D = np.array([0.48, -0.6, 0.64, 0.0])
    kernel_KD = np.array([[0.0, 0.0, 0.0, 0.0], 0.7 * u_D, -1.3 * u_D, [0.4, -1.2, 0.5, 0.3]])
    log_scale_K, bias_K = np.array([0.3, -0.2, 0.1, 0.25]), np.array([0.25, -0.1, 0.05, 0.4])
    fn = _centered_score_fn(manifold_name, input_space, dtype)
    jargs = (jnp.asarray(kernel_KD), jnp.asarray(log_scale_K), jnp.asarray(bias_K))

    def ref(z_D, cc, kernel=kernel_KD, log_scale=log_scale_K, bias=bias_K):
        return _np_centered_scores(manifold_name, input_space, z_D, kernel, log_scale, bias, cc)

    seam = _SEAM_A.get((manifold_name, input_space))
    radii = [0.0, 2.0] + ([] if seam is None else [seam - 1e-3, seam + 1e-3])
    if seam is None:
        radii.append(0.05)
    for a in radii:
        z_D = _centered_coords(manifold_name, input_space, [a], u_D[None], c)[0]
        hz, hc = 1e-6 / sqrt_c, 1e-5 * c  # steps in the units of z (1/√c) and relative in c
        got_K = np.asarray(fn(jnp.asarray(z_D), c, *jargs))
        np.testing.assert_allclose(got_K, ref(z_D, c), rtol=1e-12, atol=1e-13 / sqrt_c, err_msg=f"value a={a}")
        assert abs(got_K[0] - bias_K[0]) < 1e-15 / sqrt_c, (a, got_K[0])  # dead row: the bias, up to rounding

        jac_KD = np.asarray(jax.jacobian(fn, argnums=0)(jnp.asarray(z_D), c, *jargs))
        fd_KD = np.stack([(ref(z_D + e, c) - ref(z_D - e, c)) / (2 * hz) for e in hz * np.eye(4)], -1)
        assert _max_rel(jac_KD, fd_KD) < 1e-7, (a, _max_rel(jac_KD, fd_KD))
        assert np.max(np.abs(jac_KD[0])) < 1e-14, (a, jac_KD[0])

        dc_K = np.asarray(jax.jacobian(fn, argnums=1)(jnp.asarray(z_D), jnp.float64(c), *jargs))
        fd_c_K = (ref(z_D, c + hc) - ref(z_D, c - hc)) / (2 * hc)
        assert np.max(np.abs(dc_K - fd_c_K)) <= 1e-6 * max(np.max(np.abs(fd_c_K)), 1e-3), (a, dc_K, fd_c_K)

        jk_KKD, jl_KK, jb_KK = (np.asarray(j) for j in jax.jacobian(fn, argnums=(2, 3, 4))(jnp.asarray(z_D), c, *jargs))
        assert np.all(jk_KKD[:, 0] == 0.0)  # zero kernel row: safe_normalize's zero VJP
        h = 1e-6
        for k in range(1, 4):
            for d in range(4):
                step = np.zeros_like(kernel_KD)
                step[k, d] = h
                fd = (ref(z_D, c, kernel=kernel_KD + step) - ref(z_D, c, kernel=kernel_KD - step)) / (2 * h)
                assert np.max(np.abs(jk_KKD[:, k, d] - fd)) < 1e-7 * max(1.0, np.max(np.abs(fd))), (a, k, d)
        fd_l_KK = np.stack(
            [
                (ref(z_D, c, log_scale=log_scale_K + e) - ref(z_D, c, log_scale=log_scale_K - e)) / (2 * h)
                for e in h * np.eye(4)
            ],
            -1,
        )
        assert np.max(np.abs(jl_KK - fd_l_KK)) < 1e-7 * max(1.0, np.max(np.abs(fd_l_KK))), (a, jl_KK, fd_l_KK)
        np.testing.assert_array_equal(jb_KK, np.eye(4))

        if a == 0.0:
            jac_z = jax.jacobian(fn, argnums=0)
            mixed_KD = np.asarray(jax.jacfwd(jac_z, argnums=1)(jnp.asarray(z_D), jnp.float64(c), *jargs))
            fd_mixed_KD = (
                np.asarray(jac_z(jnp.asarray(z_D), c + hc, *jargs)) - np.asarray(jac_z(jnp.asarray(z_D), c - hc, *jargs))
            ) / (2 * hc)
            assert np.all(np.isfinite(mixed_KD))
            assert np.max(np.abs(mixed_KD - fd_mixed_KD)) < 1e-6 * max(1.0, np.max(np.abs(fd_mixed_KD))), (
                mixed_KD,
                fd_mixed_KD,
            )


def _stack_radius_and_grads(layer_cls, centered, dtype=jnp.float32, depth=8, width=64, a_in=1.0, c=1.0, batch=128):
    """Median scaled radius at the input and the output of an unnormalized stack, and the first/last kernel gradient norms."""
    hyp = layer_cls is HyperboloidBusemannLinear
    manifold64 = get_hyperboloid(jnp.float64) if hyp else get_poincare(jnp.float64)
    dim = width + 1 if hyp else width
    rngs = nnx.Rngs(0)
    model = nnx.List(
        [
            layer_cls(
                in_dim=dim,
                out_dim=dim,
                input_space="manifold",
                rngs=rngs,
                centered_score=centered,
                param_dtype=dtype,
                dtype=dtype,
            )
            for _ in range(depth)
        ]
    )
    key = jax.random.PRNGKey(0)
    u_BD = jax.random.normal(key, (batch, width), dtype=jnp.float64)
    u_BD = u_BD / jnp.linalg.norm(u_BD, axis=-1, keepdims=True)
    r_B = a_in * jax.random.uniform(jax.random.fold_in(key, 1), (batch,), dtype=jnp.float64, minval=0.75, maxval=1.25)
    tangent_BI = u_BD * (r_B / jnp.sqrt(c))[:, None]
    tangent_BI = jnp.pad(tangent_BI, ((0, 0), (1, 0))) if hyp else tangent_BI / 2
    x_BI = jax.vmap(manifold64.expmap_0, in_axes=(0, None))(tangent_BI, c).astype(dtype)
    readout_D = (jax.random.normal(jax.random.fold_in(key, 2), (width,), dtype=jnp.float64) / width**0.5).astype(dtype)

    def forward(model, x):
        for layer in model:
            x = layer(x, c)
        return x

    def loss(model):
        feat = forward(model, x_BI)[:, 1:] if hyp else forward(model, x_BI)
        return jnp.mean((feat @ readout_D) ** 2) + jnp.mean(feat @ readout_D)

    def radius(x):
        return float(jnp.median(jnp.sqrt(c) * jax.vmap(manifold64.dist_0, in_axes=(0, None))(x.astype(jnp.float64), c)))

    grads = nnx.grad(loss)(model)
    g_first = float(jnp.linalg.norm(grads[0]["kernel"][...]))
    g_last = float(jnp.linalg.norm(grads[depth - 1]["kernel"][...]))
    return radius(x_BI), radius(forward(model, x_BI)), g_first, g_last


@pytest.mark.parametrize("layer_cls", [HyperboloidBusemannLinear, PoincareBusemannLinear], ids=["hyp", "poi"])
def test_centered_score_keeps_an_unnormalized_stack_alive_at_init(layer_cls):
    """float32, 8 layers of width 64, no activation, no normalization, input radius about 1, c = 1.

    The default score carries ``alpha·log(cosh a)/√c`` in every output, which makes the radius of such a stack collapse
    to the origin (output radius below 1e-6) with a vanishing first-layer gradient. With ``centered_score=True`` (score
    and fan-out init) the output radius stays within a factor 5 of the input's and the first and last layers' kernel
    gradient norms within a factor 10 of each other.
    """
    a_in, a_out, g_first, g_last = _stack_radius_and_grads(layer_cls, centered=True)
    assert a_in / 5 < a_out < a_in * 5, (a_in, a_out)
    assert 0.1 < g_first / g_last < 10.0, (g_first, g_last)
    assert np.isfinite(g_first) and g_first > 0
    _, a_out_default, _, _ = _stack_radius_and_grads(layer_cls, centered=False)
    assert a_out_default < 1e-6, a_out_default


@pytest.mark.parametrize("input_space", ["manifold", "tangent"])
@pytest.mark.parametrize(
    "layer_cls, in_dim", [(HyperboloidBusemannLinear, 5), (PoincareBusemannLinear, 4)], ids=["hyp", "poi"]
)
def test_centered_score_non_finite_input_is_non_finite(layer_cls, in_dim, input_space):
    """An ``inf`` or NaN coordinate gives a non-finite output row with ``centered_score=True`` (no guard hides it),
    and leaves the other rows of the batch finite."""
    dtype = jnp.float32
    layer = layer_cls(
        in_dim=in_dim,
        out_dim=4,
        input_space=input_space,
        rngs=nnx.Rngs(0),
        centered_score=True,
        param_dtype=dtype,
        dtype=dtype,
    )
    good_BI = 0.1 * jax.random.normal(jax.random.PRNGKey(0), (3, in_dim), dtype=dtype)
    if layer_cls is HyperboloidBusemannLinear:
        good_BI = (
            _make_hyperboloid_points(jax.random.PRNGKey(0), 3, in_dim, dtype)
            if input_space == "manifold"
            else good_BI.at[:, 0].set(0.0)
        )
    for bad in (np.inf, -np.inf, np.nan):
        for slot in (0, 1):
            if layer_cls is HyperboloidBusemannLinear and input_space == "tangent" and slot == 0:
                continue  # the time slot of a tangent vector is not read
            bad_I = good_BI[0].at[slot].set(bad)
            y_BO = layer(jnp.concatenate([good_BI, bad_I[None]], axis=0), C)
            assert bool(jnp.isfinite(y_BO[:3]).all())
            assert not bool(jnp.isfinite(y_BO[3]).any()), (bad, slot, y_BO[3])


# --------------------------------------------------------------------------- #
# A zero kernel row (a dead output after safe_normalize) on the default score
# --------------------------------------------------------------------------- #
# Scaled radii: the origin, a point near it, each side of the tangent seam (both tangent forms switch at a = 2:
# h = √c‖v‖ = 1 on the ball, h = √c‖v_s‖/2 = 1 on the hyperboloid) and a far point.
_ZERO_ROW_A = [0.0, 1e-3, 2.0 - 1e-3, 2.0 + 1e-3, 6.0]
_ZERO_ROW_KERNEL_KD = np.array([[0.0, 0.0, 0.0, 0.0], [0.4, -1.2, 0.5, 0.3], [-0.3, 0.2, 0.9, -0.5]])
_ZERO_ROW_LOG_SCALE_K = np.array([0.3, -0.2, 0.1])
_ZERO_ROW_BIAS_K = np.array([0.25, -0.1, 0.05])
_ZERO_ROW_U_D = np.array([0.48, -0.6, 0.64, 0.0])  # unit


def _np_radius_and_direction(manifold_name, input_space, z_D, c):
    """Scaled radius ``a`` and unit direction ``x̂`` (0 at the origin) of the point at free coordinates ``z`` (NumPy)."""
    n = np.linalg.norm(z_D)
    a = {
        ("hyperboloid", "manifold"): np.arcsinh,
        ("hyperboloid", "tangent"): lambda t: t,
        ("poincare", "manifold"): lambda t: 2.0 * np.arctanh(t),
        ("poincare", "tangent"): lambda t: 2.0 * t,
    }[(manifold_name, input_space)](np.sqrt(c) * n)
    return a, (z_D / n if n > 0 else np.zeros_like(z_D))


def _np_busemann_scores(manifold_name, input_space, z_D, kernel_KD, log_scale_K, bias_K, c):
    """``-(alpha/√c)·log(cosh a - sinh a·⟨v_k, x̂⟩) + b``, the Lorentz Busemann logit written in ``a`` and ``x̂``.

    NumPy float64, an oracle independent of the code. It is linear in ``v`` inside the log, so a zero kernel row (the
    zero direction) scores ``-(alpha/√c)·log(cosh a) + b``, as the hyperboloid's ``x₀ - ⟨x_s, v⟩`` gives.
    """
    a, x_hat_D = _np_radius_and_direction(manifold_name, input_space, z_D, c)
    norms_K = np.linalg.norm(kernel_KD, axis=-1)
    v_KD = kernel_KD / np.where(norms_K > 0, norms_K, 1.0)[:, None]
    return -np.exp(log_scale_K) / np.sqrt(c) * np.log(np.cosh(a) - np.sinh(a) * (v_KD @ x_hat_D)) + bias_K


def _np_linear_output(manifold_name, u_BK, c, v_max=10.0):
    """The Busemann linear layers' output map applied to scores ``u`` (no activation), NumPy float64."""
    sqrt_c = np.sqrt(c)
    s_BK = np.sinh(np.clip(sqrt_c * u_BK, -v_max, v_max)) / sqrt_c
    if manifold_name == "hyperboloid":
        return np.concatenate([np.sqrt(np.sum(s_BK**2, axis=-1, keepdims=True) + 1.0 / c), s_BK], axis=-1)
    return s_BK / (1.0 + np.sqrt(1.0 + c * np.sum(s_BK**2, axis=-1, keepdims=True)))


def _zero_row_layer(
    manifold_name, kind, input_space, dtype, centered_score=False, kernel_KD=None, log_scale_K=None, bias_K=None
):
    """A Busemann layer (``kind`` "mlr" or "linear") on 4 spatial input dims, with the given (or the zero-row) parameters."""
    kernel_KD = _ZERO_ROW_KERNEL_KD if kernel_KD is None else kernel_KD
    log_scale_K = _ZERO_ROW_LOG_SCALE_K if log_scale_K is None else log_scale_K
    bias_K = _ZERO_ROW_BIAS_K if bias_K is None else bias_K
    n_out, dim = kernel_KD.shape
    hyp = manifold_name == "hyperboloid"
    kw = dict(in_dim=dim + 1 if hyp else dim, input_space=input_space, rngs=nnx.Rngs(0), param_dtype=dtype, dtype=dtype)
    if kind == "mlr":
        layer = (HyperboloidBusemannMLR if hyp else PoincareBusemannMLR)(out_dim=n_out, **kw)
    else:
        cls = HyperboloidBusemannLinear if hyp else PoincareBusemannLinear
        layer = cls(out_dim=n_out + 1 if hyp else n_out, centered_score=centered_score, **kw)
    for name, value in (("kernel", kernel_KD), ("log_scale", log_scale_K), ("bias", bias_K)):
        getattr(layer, name)[...] = jnp.asarray(value, dtype)
    return layer


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("kind", ["mlr", "linear"])
@pytest.mark.parametrize("manifold_name, input_space", CENTERED_CASES, ids=CENTERED_IDS)
def test_zero_kernel_row_scores_minus_alpha_log_cosh(manifold_name, input_space, kind, dtype):
    """A zero kernel row scores ``-alpha·log(cosh a)/√c + b`` on every default path, the hyperboloid point's value.

    ``safe_normalize`` turns the row into the zero direction, for which the Busemann argument ``cosh a - sinh a·⟨v, x̂⟩``
    is ``cosh a``. The hyperboloid point path always gave that (its chord form adds the deficit ``1 - ‖v‖²``); the ball
    point path gave ``log(sinh²(a/2))/√c`` (``-inf`` at the origin, so the score was ``+inf``), and both tangent paths
    the same below their seam at ``a = 2`` and ``(a - log 4 + log(1 + 3e^{-2a}))/√c`` above it, a jump of about
    ``0.34/√c`` at the seam. Checked at the origin (the score is the bias there), near it, on both sides of the seam and
    at ``a = 6``,
    with two generic rows beside it, against ``_np_busemann_scores``; the linear layers through their output map.
    float32 is compared with the oracle at the float32-rounded input.
    """
    eps = float(jnp.finfo(dtype).eps)
    for c in (0.3, 1.0):
        layer = _zero_row_layer(manifold_name, kind, input_space, dtype)
        z_BD = np.asarray(
            jnp.asarray(_centered_coords(manifold_name, input_space, _ZERO_ROW_A, np.tile(_ZERO_ROW_U_D, (5, 1)), c), dtype),
            dtype=np.float64,
        )
        out = np.asarray(layer(_centered_input(manifold_name, input_space, jnp.asarray(z_BD, dtype), c), c), np.float64)
        u_BK = np.stack(
            [
                _np_busemann_scores(
                    manifold_name, input_space, z, _ZERO_ROW_KERNEL_KD, _ZERO_ROW_LOG_SCALE_K, _ZERO_ROW_BIAS_K, c
                )
                for z in z_BD
            ]
        )
        a_B = np.array([_np_radius_and_direction(manifold_name, input_space, z, c)[0] for z in z_BD])
        np.testing.assert_allclose(
            u_BK[:, 0], -np.exp(0.3) * np.log(np.cosh(a_B)) / np.sqrt(c) + 0.25, rtol=1e-14, atol=1e-14
        )  # the oracle's zero row is the formula
        assert np.all(np.isfinite(out)), (c, out)
        expected = u_BK if kind == "mlr" else _np_linear_output(manifold_name, u_BK, c)
        # The ball point's 1 - c‖x‖² carries the stored point's rounding, eps/(1 - c‖x‖²) ≈ eps·cosh²(a/2) relative.
        stored = 8 * eps * np.cosh(a_B / 2) ** 2 if (manifold_name, input_space) == ("poincare", "manifold") else 0.0
        tol_B1 = np.asarray(64 * eps + stored, dtype=np.float64).reshape(-1, 1) * (1.0 + np.abs(expected))
        assert np.all(np.abs(out - expected) <= tol_B1), (c, np.max(np.abs(out - expected) / tol_B1), out, expected)
        if kind == "mlr":
            assert abs(out[0, 0] - 0.25) <= 4 * eps, (c, out[0, 0])  # at the origin: the bias


@pytest.mark.parametrize("c", [0.7, 1e-3], ids=["c0.7", "c1e-3"])
@pytest.mark.parametrize("manifold_name, input_space", CENTERED_CASES, ids=CENTERED_IDS)
def test_zero_kernel_row_derivatives_match_fd_of_the_formula(manifold_name, input_space, c):
    """float64: the derivatives of a zero row's default score in the input and in ``c`` match central differences of
    ``_np_busemann_scores``, at the origin (a zero tangent input on the tangent paths), near it, on both sides of the
    tangent seam and at a far point. The two generic rows beside it are held to the same bound."""
    dtype, sqrt_c = jnp.float64, np.sqrt(c)
    fn = _centered_score_fn(manifold_name, input_space, dtype, centered=False)
    jargs = tuple(jnp.asarray(p) for p in (_ZERO_ROW_KERNEL_KD, _ZERO_ROW_LOG_SCALE_K, _ZERO_ROW_BIAS_K))

    def ref(z_D, cc):
        return _np_busemann_scores(
            manifold_name, input_space, z_D, _ZERO_ROW_KERNEL_KD, _ZERO_ROW_LOG_SCALE_K, _ZERO_ROW_BIAS_K, cc
        )

    for a in _ZERO_ROW_A:
        z_D = _centered_coords(manifold_name, input_space, [a], _ZERO_ROW_U_D[None], c)[0]
        hz, hc = 1e-6 / sqrt_c, 1e-5 * c  # steps in the units of z (1/√c) and relative in c
        got_K = np.asarray(fn(jnp.asarray(z_D), c, *jargs))
        np.testing.assert_allclose(got_K, ref(z_D, c), rtol=1e-12, atol=1e-13 / sqrt_c, err_msg=f"value a={a}")

        jac_KD = np.asarray(jax.jacobian(fn, argnums=0)(jnp.asarray(z_D), c, *jargs))
        fd_KD = np.stack([(ref(z_D + e, c) - ref(z_D - e, c)) / (2 * hz) for e in hz * np.eye(4)], -1)
        dc_K = np.asarray(jax.jacobian(fn, argnums=1)(jnp.asarray(z_D), jnp.float64(c), *jargs))
        fd_c_K = (ref(z_D, c + hc) - ref(z_D, c - hc)) / (2 * hc)
        for k in range(3):
            assert np.max(np.abs(jac_KD[k] - fd_KD[k])) < 1e-7 * max(1.0, np.max(np.abs(fd_KD[k]))), (
                a,
                k,
                jac_KD[k],
                fd_KD[k],
            )
            assert abs(dc_K[k] - fd_c_K[k]) <= 1e-6 * max(abs(fd_c_K[k]), 1e-3 / c), (a, k, dc_K[k], fd_c_K[k])


@pytest.mark.parametrize("kind", ["mlr", "linear"])
@pytest.mark.parametrize(
    "manifold_name, input_space",
    [("hyperboloid", "tangent"), ("poincare", "manifold"), ("poincare", "tangent")],
    ids=["hyperboloid-tangent", "poincare-manifold", "poincare-tangent"],
)
def test_zero_kernel_row_non_finite_input_is_non_finite(manifold_name, input_space, kind):
    """An ``inf`` or NaN coordinate gives an output row with no finite entry on the default paths that score a zero row
    with the deficit ``1 - ‖v‖²`` (the zero row included), and the other rows of the batch stay finite."""
    dtype = jnp.float32
    layer = _zero_row_layer(manifold_name, kind, input_space, dtype)
    z_BD = jnp.asarray(_centered_coords(manifold_name, input_space, [0.0, 0.5, 3.0], np.tile(_ZERO_ROW_U_D, (3, 1)), C), dtype)
    good_BI = _centered_input(manifold_name, input_space, z_BD, C)
    first = 1 if manifold_name == "hyperboloid" else 0  # the time slot of a tangent vector is not read
    for bad in (np.inf, -np.inf, np.nan):
        for slot in (first, first + 1):
            for row in (0, 2):  # at the origin and at a far point
                bad_I = good_BI[row].at[slot].set(bad)
                y_BO = layer(jnp.concatenate([good_BI, bad_I[None]], axis=0), C)
                assert bool(jnp.isfinite(y_BO[:3]).all())
                assert not bool(jnp.isfinite(y_BO[3]).any()), (bad, slot, row, y_BO[3])


@pytest.mark.parametrize("manifold_name", ["hyperboloid", "poincare"])
def test_linear_layer_centered_flag_selects_the_score(manifold_name):
    """float64: ``centered_score=True`` outputs the centered score ``-(alpha/√c)·log(1 - tanh(a)·⟨v, x̂⟩) + b`` and
    ``centered_score=False`` the Busemann score ``-(alpha/√c)·log(cosh a - sinh a·⟨v, x̂⟩) + b``, each through the
    output map, on both input spaces, against NumPy (generic rows; a layer that ignored the flag was caught before only
    by the stack test)."""
    dtype, c, n_out, dim = jnp.float64, C, 5, 4
    key_u, key_k, key_s, key_b = jax.random.split(jax.random.PRNGKey(5), 4)
    u_BD = np.array(jax.random.normal(key_u, (6, dim), dtype=dtype))
    u_BD /= np.linalg.norm(u_BD, axis=-1, keepdims=True)
    kernel_KD = np.asarray(jax.random.normal(key_k, (n_out, dim), dtype=dtype))
    log_scale_K = np.asarray(0.3 * jax.random.normal(key_s, (n_out,), dtype=dtype))
    bias_K = np.asarray(0.3 * jax.random.normal(key_b, (n_out,), dtype=dtype))
    for input_space in ("manifold", "tangent"):
        z_BD = _centered_coords(manifold_name, input_space, [0.0, 0.05, 0.4, 1.5, 3.0, 5.0], u_BD, c)
        x_BI = _centered_input(manifold_name, input_space, jnp.asarray(z_BD), c)
        for centered, oracle in ((True, _np_centered_scores), (False, _np_busemann_scores)):
            layer = _zero_row_layer(manifold_name, "linear", input_space, dtype, centered, kernel_KD, log_scale_K, bias_K)
            u_BK = np.stack([oracle(manifold_name, input_space, z, kernel_KD, log_scale_K, bias_K, c) for z in z_BD])
            got = np.asarray(layer(x_BI, c))
            assert _max_rel(got, _np_linear_output(manifold_name, u_BK, c)) < 1e-12, (input_space, centered)
