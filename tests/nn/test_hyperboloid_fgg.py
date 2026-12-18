"""Tests for FGG-LNN layers (Klis et al. 2026).

Tests cover:
- build_spacelike_V: shape, spacelike property, ||v||_L = ||w||_E identity, zero-bias
- HyperboloidFGGLinear: manifold constraint, shape, activations, weight norm, gradients, JIT
- HyperboloidFGGMLR: output shape, finite gradients, JIT
- HyperboloidFGGConv2D: output shape, manifold constraint, gradients, JIT
- Cancellation verification: simplified vs full chain numerical equivalence

Dimension key: B=batch, I=in_spatial, O=out_spatial, Ai=in_ambient, Ao=out_ambient, K=classes
"""

import json
import os
import subprocess
import sys

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import (
    HyperboloidFGGBatchNorm,
    HyperboloidFGGConv2D,
    HyperboloidFGGLinear,
    HyperboloidFGGMLR,
    HyperboloidHRCConv2D,
    build_spacelike_V,
    extract_patches,
)

jax.config.update("jax_enable_x64", True)

hyperboloid = Hyperboloid(dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_hyperboloid_points(key, batch, ambient_dim, c=1.0):
    """Create valid hyperboloid points: x_0 = sqrt(||x_s||^2 + 1/c)."""
    spatial = jax.random.normal(key, (batch, ambient_dim - 1), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0 / c)
    return jnp.concatenate([time, spatial], axis=-1)


def _check_on_hyperboloid(x, c, atol=1e-5):
    """Check Minkowski constraint: -x0^2 + ||x_s||^2 = -1/c."""
    mink = -(x[..., 0:1] ** 2) + jnp.sum(x[..., 1:] ** 2, axis=-1, keepdims=True)
    return jnp.allclose(mink, -1.0 / c, atol=atol)


def _ref_spacelike_V(U_IO, b_O, c):
    """Independent NumPy transcription of Klis et al. 2026 Eq. 12.

    The bias is transported along the geodesic in the direction of the (unit)
    weight vector, which is where the curvature enters::

        arg   = -sqrt(c) * b / ||w||
        v_t   = ||w|| * sinh(arg)      (returned negated: Minkowski metric absorbed)
        v_s   = w * cosh(arg)

    Written without the library's eps floor / zero-column gate; callers therefore
    pass ``eps`` tiny and keep every column norm well away from zero.
    """
    U = np.asarray(U_IO, dtype=np.float64)
    b = np.asarray(b_O, dtype=np.float64)
    norm_O = np.sqrt((U**2).sum(axis=0))
    arg_O = -np.sqrt(c) * b / norm_O
    v_time_mink_O = -norm_O * np.sinh(arg_O)
    v_space_IO = U * np.cosh(arg_O)[None, :]
    return np.concatenate([v_time_mink_O[None, :], v_space_IO], axis=0)


def _ref_fgg_forward(x_BAi, U_IO, b_O, c, activation=None):
    """Independent NumPy transcription of the whole FGG forward (Eq. 12 + matmul + time)."""
    V_AiO = _ref_spacelike_V(U_IO, b_O, c)
    z_BO = np.asarray(x_BAi, dtype=np.float64) @ V_AiO
    if activation is not None:
        z_BO = activation(z_BO)
    y_0_B1 = np.sqrt((z_BO**2).sum(-1, keepdims=True) + 1.0 / c)
    return np.concatenate([y_0_B1, z_BO], axis=-1)


def _make_image(key, batch, hw, in_channels, c):
    """Image-shaped hyperboloid points: (batch, hw, hw, in_channels)."""
    spatial = jax.random.normal(key, (batch, hw, hw, in_channels - 1), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0 / c)
    return jnp.concatenate([time, spatial], axis=-1)


# ===========================================================================
# build_spacelike_V tests
# ===========================================================================


@pytest.mark.parametrize("beta", [120.0, -120.0])
def test_build_spacelike_V_offset_is_not_clipped(beta):
    """float64: an offset ``|beta| = 120`` enters ``V`` as is, so ``V`` equals Klis et al. Eq. 12 and the bias derivative
    is finite and nonzero. Fails with the former clip of ``beta`` to ``±100``, which gave ``V`` at ``beta = ±100`` and a
    zero bias derivative. (In float32 ``math_utils`` ``sinh`` and ``cosh`` clip their argument at 87.8, before 100.)"""
    c = 1.0
    U_IO = jnp.asarray([[1.0, 0.5], [0.0, 1.0], [0.5, -0.5]], jnp.float64)
    norm_O = np.linalg.norm(np.asarray(U_IO), axis=0)
    b_O = jnp.asarray(-beta * norm_O / np.sqrt(c), jnp.float64)  # beta = -sqrt(c) * b / ||w||
    V_AO = build_spacelike_V(U_IO, b_O, c, eps=1e-30)
    np.testing.assert_allclose(np.asarray(V_AO), _ref_spacelike_V(U_IO, b_O, c), rtol=1e-12)
    grad_O = jax.grad(lambda b: jnp.sum(build_spacelike_V(U_IO, b, c, eps=1e-30)[0]))(b_O)
    assert np.all(np.isfinite(grad_O)) and np.all(np.asarray(grad_O) != 0.0), grad_O


@pytest.mark.parametrize("score_form", ["direct", "combined"])
def test_fgg_mlr_bias_gradient_past_the_former_offset_clip(score_form):
    """float64 ``HyperboloidFGGMLR`` with offsets ``beta = ±120``: in both score forms the logits are finite and agree,
    and the bias gradient is finite and nonzero. Fails with the former ``±100`` clip, whose bias derivative was 0."""
    c = 1.0
    x_BA = _make_hyperboloid_points(jax.random.PRNGKey(3), 4, 4, c).astype(jnp.float64)
    logits = {}
    for form in ("direct", "combined"):
        mlr = HyperboloidFGGMLR(in_dim=4, out_dim=2, rngs=nnx.Rngs(0), param_dtype=jnp.float64, score_form=form)
        norm_O = jnp.linalg.norm(mlr.kernel[...], axis=0)
        mlr.bias[...] = -jnp.asarray([120.0, -120.0], jnp.float64) * norm_O / jnp.sqrt(c)
        logits[form] = mlr(x_BA, c)
        if form == score_form:
            graphdef, params, rest = nnx.split(mlr, nnx.Param, ...)

            def loss(p, graphdef=graphdef, rest=rest):
                return jnp.sum(nnx.merge(graphdef, p, rest)(x_BA, c))

            grad_O = np.asarray(jax.grad(loss)(params)["bias"][...])
    assert np.all(np.isfinite(np.asarray(logits[score_form])))
    np.testing.assert_allclose(np.asarray(logits["direct"]), np.asarray(logits["combined"]), rtol=1e-9)
    assert np.all(np.isfinite(grad_O)) and np.all(grad_O != 0.0), grad_O


def test_build_spacelike_V_shape():
    """V matrix has shape (Ai, O) = (I+1, O)."""
    U = jnp.eye(4, 3, dtype=jnp.float64)
    b = jnp.zeros(3, dtype=jnp.float64)
    V = build_spacelike_V(U, b, 1.0)
    assert V.shape == (5, 3)  # (4+1, 3)


def test_build_spacelike_V_spacelike():
    """Columns of V (before metric absorption) should be spacelike: <v,v>_L > 0."""
    key = jax.random.PRNGKey(0)
    U = jax.random.normal(key, (8, 5), dtype=jnp.float64)
    b = jax.random.normal(jax.random.PRNGKey(1), (5,), dtype=jnp.float64)
    V = build_spacelike_V(U, b, 1.0)  # (9, 5)

    # V has metric absorbed: time row is negated. Undo for norm check.
    # v_time_mink = -v_time, so v_time = -V[0, :]
    v_time = -V[0, :]  # (5,)
    v_space = V[1:, :]  # (8, 5)

    # Lorentzian norm^2: -v_time^2 + ||v_space||^2 (should be > 0 for spacelike)
    lorentz_norm_sq = -(v_time**2) + jnp.sum(v_space**2, axis=0)
    assert jnp.all(lorentz_norm_sq > 0), f"Some columns are not spacelike: {lorentz_norm_sq}"


def test_build_spacelike_V_lorentz_norm_equals_euclidean_norm():
    """Key identity: ||v||_L = ||w||_E for the FGG construction."""
    key = jax.random.PRNGKey(42)
    U = jax.random.normal(key, (6, 4), dtype=jnp.float64)
    b = jax.random.normal(jax.random.PRNGKey(1), (4,), dtype=jnp.float64)
    V = build_spacelike_V(U, b, 1.0)

    # Undo metric absorption for time
    v_time = -V[0, :]
    v_space = V[1:, :]

    # ||v||_L = sqrt(-v_time^2 + ||v_space||^2) should equal ||w||_E = ||U column||
    lorentz_norm = jnp.sqrt(-(v_time**2) + jnp.sum(v_space**2, axis=0))
    euclidean_norm = jnp.sqrt(jnp.sum(U**2, axis=0))

    assert jnp.allclose(lorentz_norm, euclidean_norm, atol=1e-10)


def test_build_spacelike_V_zero_bias():
    """With b=0, V should be (0, w) — sinh(0)=0, cosh(0)=1."""
    U = jax.random.normal(jax.random.PRNGKey(0), (5, 3), dtype=jnp.float64)
    b = jnp.zeros(3, dtype=jnp.float64)
    V = build_spacelike_V(U, b, 1.0)

    # Time row (with metric negation): should be ≈ 0 since sinh(0) = 0
    assert jnp.allclose(V[0, :], 0.0, atol=1e-12)
    # Spatial rows: should be U * cosh(0) = U * 1 = U
    assert jnp.allclose(V[1:, :], U, atol=1e-12)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_build_spacelike_V_matches_eq12(c):
    """V equals the independent Eq. 12 transcription, curvature factor included."""
    U = jax.random.normal(jax.random.PRNGKey(0), (4, 3), dtype=jnp.float64)
    b = jnp.array([0.5, -0.8, 1.3], dtype=jnp.float64)

    V = build_spacelike_V(U, b, c, eps=1e-14)

    assert V.shape == (5, 3)
    assert jnp.allclose(V, _ref_spacelike_V(U, b, c), atol=1e-10)


def test_build_spacelike_V_bias_transport_depends_on_curvature():
    """The Eq. 12 bias transport scales with sqrt(c) -- V must vary with curvature.

    Regression guard: dropping the ``sqrt(c)`` factor from ``arg`` makes V (and hence
    every FGG layer's weights) curvature-independent. Shape / finiteness / on-manifold
    checks all still pass, because the time coordinate is reconstructed downstream
    from whatever spatial values come out.
    """
    U = jax.random.normal(jax.random.PRNGKey(0), (4, 3), dtype=jnp.float64)
    b = jnp.array([0.5, -0.8, 1.3], dtype=jnp.float64)

    V_low = build_spacelike_V(U, b, 0.5, eps=1e-14)
    V_high = build_spacelike_V(U, b, 2.0, eps=1e-14)

    assert not jnp.allclose(V_low, V_high, atol=1e-6), "V is curvature-independent (sqrt(c) bias transport lost)"

    # The dependence is exactly the sqrt(c) rescaling of arg: arg(4c) == 2 * arg(c),
    # so the ratio of transport arguments recovered from the time row must be 2.
    norm_O = jnp.sqrt(jnp.sum(U**2, axis=0))
    arg_c1 = jnp.arcsinh(-build_spacelike_V(U, b, 1.0, eps=1e-14)[0, :] / norm_O)
    arg_c4 = jnp.arcsinh(-build_spacelike_V(U, b, 4.0, eps=1e-14)[0, :] / norm_O)
    assert jnp.allclose(arg_c4, 2.0 * arg_c1, atol=1e-10)


def test_build_spacelike_V_zero_bias_is_curvature_free():
    """With b = 0 the transport vanishes, so V is the same at every curvature."""
    U = jax.random.normal(jax.random.PRNGKey(0), (4, 3), dtype=jnp.float64)
    b = jnp.zeros(3, dtype=jnp.float64)

    assert jnp.allclose(build_spacelike_V(U, b, 0.5), build_spacelike_V(U, b, 2.0), atol=1e-12)


# ===========================================================================
# HyperboloidFGGLinear tests
# ===========================================================================


def test_fgg_linear_on_manifold():
    """HyperboloidFGGLinear output satisfies the hyperboloid constraint, eagerly and jitted."""
    layer = HyperboloidFGGLinear(in_dim=17, out_dim=33, rngs=nnx.Rngs(0), init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 16, 17)
    y = layer(x, 1.0)
    assert y.shape == (16, 33)
    assert _check_on_hyperboloid(y, c=1.0, atol=1e-8)

    @nnx.jit
    def forward(model, inputs, curvature):
        return model(inputs, c=curvature)

    assert jnp.allclose(forward(layer, x, 1.0), y, atol=1e-12)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_fgg_linear_curvatures(c):
    """HyperboloidFGGLinear output is on hyperboloid for various curvatures."""
    layer = HyperboloidFGGLinear(in_dim=9, out_dim=17, rngs=nnx.Rngs(0), init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 8, 9, c=c)
    y = layer(x, c)
    assert _check_on_hyperboloid(y, c=c, atol=1e-7)


def test_fgg_linear_with_activation():
    """HyperboloidFGGLinear with ReLU activation still produces valid output."""
    layer = HyperboloidFGGLinear(in_dim=17, out_dim=33, rngs=nnx.Rngs(0), activation=jax.nn.relu, init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 8, 17)
    y = layer(x, 1.0)
    assert y.shape == (8, 33)
    assert _check_on_hyperboloid(y, c=1.0, atol=1e-8)


def test_fgg_linear_weight_norm():
    """HyperboloidFGGLinear with weight normalization produces valid output."""
    layer = HyperboloidFGGLinear(in_dim=17, out_dim=33, rngs=nnx.Rngs(0), use_weight_norm=True, init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 8, 17)
    y = layer(x, 1.0)
    assert y.shape == (8, 33)
    assert _check_on_hyperboloid(y, c=1.0, atol=1e-8)


@pytest.mark.parametrize("init", ["eye", "xavier", "kaiming", "lorentz_kaiming", "fan_out", "mlr"])
def test_fgg_linear_init_schemes(init):
    """All initialization schemes produce valid outputs."""
    layer = HyperboloidFGGLinear(in_dim=17, out_dim=33, rngs=nnx.Rngs(0), init=init, init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 17)
    y = layer(x, 1.0)
    assert y.shape == (4, 33)
    assert jnp.all(jnp.isfinite(y))


def test_fgg_linear_dimension_change():
    """HyperboloidFGGLinear handles in_features != out_features."""
    # Upsample
    layer_up = HyperboloidFGGLinear(in_dim=5, out_dim=33, rngs=nnx.Rngs(0), init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 5)
    y = layer_up(x, 1.0)
    assert y.shape == (4, 33)

    # Downsample
    layer_down = HyperboloidFGGLinear(in_dim=33, out_dim=5, rngs=nnx.Rngs(0), init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 33)
    y = layer_down(x, 1.0)
    assert y.shape == (4, 5)


def test_fgg_linear_gradients():
    """HyperboloidFGGLinear has finite gradients."""
    layer = HyperboloidFGGLinear(in_dim=17, out_dim=33, rngs=nnx.Rngs(0), init_gain=1.0)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 17)

    def loss_fn(model):
        y = model(x, c=1.0)
        return jnp.sum(y**2)

    loss, grads = nnx.value_and_grad(loss_fn)(layer)
    assert jnp.isfinite(loss)
    # Check all parameter gradients are finite
    flat_grads = jax.tree.leaves(grads)
    for g in flat_grads:
        assert jnp.all(jnp.isfinite(g)), f"Non-finite gradient: {g}"


# ===========================================================================
# FGG forward numeric oracles (Eq. 12 + matmul + time reconstruction)
# ===========================================================================


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_fgg_linear_forward_matches_reference(c):
    """HyperboloidFGGLinear reproduces the independent NumPy transcription of the forward pass.

    Regression guard: collapsing the spatial output to the origin (``z * 0``) leaves
    a perfectly valid hyperboloid point at every pixel, so the manifold-constraint,
    shape, gradient and JIT tests all still pass while the layer computes nothing.
    """
    layer = HyperboloidFGGLinear(
        in_dim=7, out_dim=5, rngs=nnx.Rngs(0), init_bias=0.4, eps=1e-14, param_dtype=jnp.float64, init_gain=1.0
    )
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 7, c=c)

    got = layer(x, c)
    expected = _ref_fgg_forward(x, layer.kernel[...], layer.bias[...], c)

    assert jnp.allclose(got, expected, atol=1e-10)
    # The reference itself must be non-trivial (guards against an all-origin oracle).
    assert np.max(np.abs(expected[:, 1:])) > 1e-3


def test_fgg_linear_forward_matches_reference_with_activation():
    """The Euclidean activation is applied to the Minkowski scores, not to the time coordinate."""
    layer = HyperboloidFGGLinear(
        in_dim=7,
        out_dim=5,
        rngs=nnx.Rngs(0),
        init_bias=0.4,
        activation=jax.nn.relu,
        eps=1e-14,
        param_dtype=jnp.float64,
        init_gain=1.0,
    )
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 7)

    got = layer(x, 1.0)
    expected = _ref_fgg_forward(x, layer.kernel[...], layer.bias[...], 1.0, activation=lambda z: np.maximum(z, 0.0))

    assert jnp.allclose(got, expected, atol=1e-10)


def test_fgg_linear_is_not_constant():
    """Distinct inputs give distinct outputs, and the origin is not a fixed output."""
    c = 1.0
    layer = HyperboloidFGGLinear(in_dim=7, out_dim=5, rngs=nnx.Rngs(0), init_bias=0.4, init_gain=1.0)
    x_a = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 7, c=c)
    x_b = _make_hyperboloid_points(jax.random.PRNGKey(2), 4, 7, c=c)

    y_a = layer(x_a, c)
    origin = jnp.concatenate([jnp.full((4, 1), 1.0 / jnp.sqrt(c)), jnp.zeros((4, 4))], axis=-1)

    assert not jnp.allclose(y_a, layer(x_b, c), atol=1e-6)
    assert not jnp.allclose(y_a, origin, atol=1e-6)


# ===========================================================================
# HyperboloidFGGMLR tests
# ===========================================================================


def test_fgg_mlr_finite_output():
    """HyperboloidFGGMLR produces finite logits of the right shape, eagerly and jitted."""
    mlr = HyperboloidFGGMLR(in_dim=33, out_dim=5, rngs=nnx.Rngs(0))
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 16, 33)
    logits = mlr(x, 1.0)
    assert logits.shape == (16, 5)
    assert jnp.all(jnp.isfinite(logits))

    @nnx.jit
    def forward(model, inputs, curvature):
        return model(inputs, c=curvature)

    assert jnp.allclose(forward(mlr, x, 1.0), logits, atol=1e-12)


def test_fgg_mlr_gradients():
    """HyperboloidFGGMLR has finite gradients."""
    mlr = HyperboloidFGGMLR(in_dim=17, out_dim=5, rngs=nnx.Rngs(0))
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 17)

    def loss_fn(model):
        logits = model(x, c=1.0)
        return jnp.sum(logits**2)

    loss, grads = nnx.value_and_grad(loss_fn)(mlr)
    assert jnp.isfinite(loss)
    flat_grads = jax.tree.leaves(grads)
    for g in flat_grads:
        assert jnp.all(jnp.isfinite(g))


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_fgg_mlr_curvatures(c):
    """HyperboloidFGGMLR works for various curvatures."""
    mlr = HyperboloidFGGMLR(in_dim=17, out_dim=5, rngs=nnx.Rngs(0))
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 4, 17, c=c)
    logits = mlr(x, c)
    assert jnp.all(jnp.isfinite(logits))


# ===========================================================================
# HyperboloidFGGConv2D tests
# ===========================================================================


def test_fgg_conv2d_output_shape():
    """HyperboloidFGGConv2D produces correct output shape."""
    conv = HyperboloidFGGConv2D(
        in_channels=5, out_channels=9, kernel_size=3, rngs=nnx.Rngs(0), padding="SAME", init_gain=1.0, dtype=hyperboloid.dtype
    )
    # Create image-like hyperboloid input: (B, H, W, C)
    key = jax.random.PRNGKey(1)
    spatial = jax.random.normal(key, (2, 8, 8, 4), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)  # (2, 8, 8, 5)

    y = conv(x, 1.0)
    assert y.shape == (2, 8, 8, 9)


def test_fgg_conv2d_on_manifold():
    """HyperboloidFGGConv2D output satisfies the hyperboloid constraint at each pixel, eagerly and jitted."""
    conv = HyperboloidFGGConv2D(
        in_channels=5, out_channels=9, kernel_size=3, rngs=nnx.Rngs(0), init_gain=1.0, dtype=hyperboloid.dtype
    )
    x = _make_image(jax.random.PRNGKey(1), 2, 6, 5, c=1.0)

    y = conv(x, 1.0)
    # Flatten to (N, C) and check each point
    y_flat = y.reshape(-1, 9)
    assert y.shape == (2, 6, 6, 9)
    assert _check_on_hyperboloid(y_flat, c=1.0, atol=1e-7)

    @nnx.jit
    def forward(model, inputs, curvature):
        return model(inputs, c=curvature)

    assert jnp.allclose(forward(conv, x, 1.0), y, atol=1e-12)


def test_fgg_conv2d_stride():
    """HyperboloidFGGConv2D with stride reduces spatial dimensions."""
    conv = HyperboloidFGGConv2D(
        in_channels=5,
        out_channels=9,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        stride=2,
        padding="SAME",
        init_gain=1.0,
        dtype=hyperboloid.dtype,
    )
    spatial = jax.random.normal(jax.random.PRNGKey(1), (2, 8, 8, 4), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)

    y = conv(x, 1.0)
    assert y.shape == (2, 4, 4, 9)


def test_fgg_conv2d_valid_padding():
    """HyperboloidFGGConv2D with VALID padding reduces spatial dimensions."""
    conv = HyperboloidFGGConv2D(
        in_channels=5, out_channels=9, kernel_size=3, rngs=nnx.Rngs(0), padding="VALID", init_gain=1.0, dtype=hyperboloid.dtype
    )
    spatial = jax.random.normal(jax.random.PRNGKey(1), (2, 8, 8, 4), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)

    y = conv(x, 1.0)
    assert y.shape == (2, 6, 6, 9)  # 8 - 3 + 1 = 6


def test_fgg_conv2d_gradients():
    """HyperboloidFGGConv2D has finite gradients."""
    conv = HyperboloidFGGConv2D(
        in_channels=3, out_channels=5, kernel_size=3, rngs=nnx.Rngs(0), init_gain=1.0, dtype=hyperboloid.dtype
    )
    spatial = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 4, 2), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)

    def loss_fn(model):
        y = model(x, c=1.0)
        return jnp.sum(y**2)

    loss, grads = nnx.value_and_grad(loss_fn)(conv)
    assert jnp.isfinite(loss)
    flat_grads = jax.tree.leaves(grads)
    for g in flat_grads:
        assert jnp.all(jnp.isfinite(g))


@pytest.mark.parametrize("c", [0.5, 2.0])
def test_fgg_conv2d_forward_matches_reference(c):
    """HyperboloidFGGConv2D equals HCat-of-patches followed by the reference FGG linear forward.

    Independent legs: ``extract_patches`` + ``manifold.hcat`` (both separately
    oracle-tested in test_hyperboloid_conv.py) feed the NumPy Eq. 12 transcription.
    Catches an origin-collapsed conv forward, which the on-manifold/shape/JIT tests
    accept because the origin is itself a valid hyperboloid point.
    """
    conv = HyperboloidFGGConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=2,
        rngs=nnx.Rngs(0),
        padding="VALID",
        init_bias=0.3,
        eps=1e-14,
        param_dtype=jnp.float64,
        init_gain=1.0,
        dtype=hyperboloid.dtype,
    )
    x = _make_image(jax.random.PRNGKey(2), 1, 3, 4, c=c)

    got = conv(x, c)

    patches = extract_patches(
        x, c, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, pad_mode=conv.pad_mode
    )
    batch, out_h, out_w, kh, kw, in_c = patches.shape
    hcat_NA = jax.vmap(hyperboloid.hcat, in_axes=(0, None))(patches.reshape(-1, kh * kw, in_c), c)
    expected = _ref_fgg_forward(hcat_NA, conv.kernel[...], conv.bias[...], c).reshape(batch, out_h, out_w, conv.out_channels)

    assert got.shape == expected.shape
    assert jnp.allclose(got, expected, atol=1e-10)
    assert np.max(np.abs(expected[..., 1:])) > 1e-3


def test_fgg_conv2d_is_not_constant():
    """The conv responds to its input: an all-origin map and a random map differ."""
    c = 1.0
    conv = HyperboloidFGGConv2D(
        in_channels=4, out_channels=6, kernel_size=3, rngs=nnx.Rngs(0), init_gain=1.0, dtype=hyperboloid.dtype
    )
    origin = jnp.zeros((1, 4, 4, 4), dtype=jnp.float64).at[..., 0].set(1.0 / jnp.sqrt(c))
    x = _make_image(jax.random.PRNGKey(3), 1, 4, 4, c=c)

    assert not jnp.allclose(conv(origin, c), conv(x, c), atol=1e-6)


# ===========================================================================
# Cancellation verification
# ===========================================================================


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_cancellation_equivalence(c):
    """Verify the sinh/arcsinh cancellation: simplified ≈ full chain.

    Full chain:  x -> arcsinh(sqrt(c) * <x,v>_L) / sqrt(c)  [= Lorentz distance]
                 -> sinh(sqrt(c) * activation(distance)) / sqrt(c)  [= Lorentz act]
                 -> reconstruct time

    Simplified:  x -> <x,v>_L  (matmul)
                 -> activation  (Euclidean)
                 -> reconstruct time  [spatial = z, time = sqrt(||z||^2 + 1/c)]

    When activation = identity, sinh(arcsinh(z)) = z exactly.
    The spatial output is z (no division by sqrt(c)), matching the reference.
    """
    key = jax.random.PRNGKey(0)
    in_features, out_features = 9, 5
    batch = 4

    # Create layer with no activation (identity)
    layer = HyperboloidFGGLinear(in_dim=in_features, out_dim=out_features, rngs=nnx.Rngs(0), init_gain=1.0)
    x = _make_hyperboloid_points(key, batch, in_features, c=c)

    # Simplified path (what HyperboloidFGGLinear computes)
    y_simplified = layer(x, c)

    # Full chain path: arcsinh -> identity -> sinh -> reconstruct
    U_IO = layer._get_kernel()
    V_AiO = build_spacelike_V(U_IO, layer.bias[...], c, eps=layer.eps)
    z_BO = x @ V_AiO  # Minkowski inner products

    sqrt_c = jnp.sqrt(c)
    dist_BO = jnp.arcsinh(sqrt_c * z_BO) / sqrt_c  # Lorentz distance
    # identity activation (skip)
    # sinh(arcsinh(√c·z)) / √c = √c·z / √c = z
    spatial_BO = jnp.sinh(sqrt_c * dist_BO) / sqrt_c  # = z
    y_0_full_B1 = jnp.sqrt(jnp.sum(spatial_BO**2, axis=-1, keepdims=True) + 1.0 / c)
    y_full = jnp.concatenate([y_0_full_B1, spatial_BO], axis=-1)

    assert jnp.allclose(y_simplified, y_full, atol=1e-10), (
        f"Cancellation failed at c={c}: max diff = {jnp.max(jnp.abs(y_simplified - y_full))}"
    )


# ===========================================================================
# Weight normalization init tests
# ===========================================================================


def test_fgg_linear_weight_norm_init_magnitude():
    """Weight norm g is initialized to fixed sqrt(1/(I+O)), not column norms of U."""
    in_features, out_features = 33, 65
    layer = HyperboloidFGGLinear(
        in_dim=in_features, out_dim=out_features, rngs=nnx.Rngs(0), use_weight_norm=True, init_gain=1.0
    )

    g_expected = jnp.sqrt(1.0 / (in_features + out_features))
    assert jnp.allclose(layer.kernel_scale[...], g_expected), (
        f"kernel_scale init should be {g_expected}, got {layer.kernel_scale[...]}"
    )


def test_fgg_linear_weight_norm_softplus_positive():
    """Weight norm effective magnitude (softplus(g)) is always positive."""
    # Use kaiming init so all columns are non-zero (eye has zero cols when O > I)
    layer = HyperboloidFGGLinear(in_dim=17, out_dim=33, rngs=nnx.Rngs(0), use_weight_norm=True, init="kaiming", init_gain=1.0)
    U_IO = layer._get_kernel()
    col_norms = jnp.sqrt(jnp.sum(U_IO**2, axis=0))
    assert jnp.all(col_norms > 0), "All effective column magnitudes must be positive"


@pytest.mark.parametrize("scale", [0.1, 1.0, 3.0])
def test_fgg_weight_norm_init_kernel_scale_sets_column_norm(scale):
    """``init_kernel_scale=s`` gives every effective column of U norm ``s``, for the FGG linear and conv layers."""
    layer = HyperboloidFGGLinear(
        in_dim=17, out_dim=33, rngs=nnx.Rngs(0), use_weight_norm=True, init_kernel_scale=scale, init_gain=1.0
    )
    col_norms_O = jnp.linalg.norm(layer._get_kernel(), axis=0)  # (O,)
    np.testing.assert_allclose(col_norms_O, scale, rtol=1e-6)

    conv = HyperboloidFGGConv2D(
        in_channels=5,
        out_channels=9,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        use_weight_norm=True,
        init_kernel_scale=scale,
        init_gain=1.0,
        dtype=hyperboloid.dtype,
    )
    np.testing.assert_allclose(jax.nn.softplus(conv.kernel_scale[...]), scale, rtol=1e-6)


def test_fgg_weight_norm_init_kernel_scale_default_and_misuse():
    """``None`` keeps the reference ``kernel_scale``; without weight norm the argument is rejected."""
    default = HyperboloidFGGLinear(in_dim=33, out_dim=65, rngs=nnx.Rngs(0), use_weight_norm=True, init_gain=1.0)
    explicit = HyperboloidFGGLinear(
        in_dim=33, out_dim=65, rngs=nnx.Rngs(0), use_weight_norm=True, init_kernel_scale=None, init_gain=1.0
    )
    assert jnp.array_equal(explicit.kernel_scale[...], default.kernel_scale[...])
    with pytest.raises(ValueError, match="use_weight_norm"):
        HyperboloidFGGLinear(in_dim=33, out_dim=65, rngs=nnx.Rngs(0), init_kernel_scale=1.0, init_gain=1.0)
    with pytest.raises(ValueError, match="use_weight_norm"):
        HyperboloidFGGConv2D(
            in_channels=5,
            out_channels=9,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            init_kernel_scale=1.0,
            init_gain=1.0,
            dtype=hyperboloid.dtype,
        )


# ===========================================================================
# fan_out / norm-preserving init tests (the new FGG default)
# ===========================================================================


def test_fgg_linear_default_is_fan_out_zero_bias():
    """HyperboloidFGGLinear now defaults to the norm-preserving fan_out init with zero bias."""
    layer = HyperboloidFGGLinear(in_dim=33, out_dim=257, rngs=nnx.Rngs(0), init_gain=1.0)  # out_spatial = 256
    # bias defaults to 0.0 (was 0.5 in the pre-deviation reference init)
    assert jnp.allclose(layer.bias[...], 0.0)
    # kernel std ~ sqrt(1/out_spatial) (init_gain=1.0 default)
    expected_std = jnp.sqrt(1.0 / 256)
    kernel_std = jnp.std(layer.kernel[...])
    assert jnp.abs(kernel_std - expected_std) < 0.1 * expected_std, (
        f"default kernel std={kernel_std:.5f} should be near fan_out {expected_std:.5f}"
    )


@pytest.mark.parametrize("gain", [1.0, 0.5])
def test_fgg_linear_fan_out_std(gain):
    """fan_out effective column std is gain / sqrt(out_spatial)."""
    out_features = 257  # out_spatial = 256, large for a tight empirical std
    layer = HyperboloidFGGLinear(in_dim=33, out_dim=out_features, rngs=nnx.Rngs(0), init="fan_out", init_gain=gain)
    kernel_std = jnp.std(layer.kernel[...])
    expected_std = gain * jnp.sqrt(1.0 / (out_features - 1))
    assert jnp.abs(kernel_std - expected_std) < 0.1 * expected_std, (
        f"fan_out (gain={gain}) std={kernel_std:.5f} should be near {expected_std:.5f}"
    )


def test_fgg_fan_out_norm_preservation():
    """A deep fan_out stack preserves the spatial norm; the old fan-in default grows it.

    Regression guard for the downstream IMPALA-ResNet saturation bug: the fan-in
    default init inflates the output spatial norm with width/depth, saturating a
    bounded downstream projection. fan_out + bias=0 keeps ||z|| ~= ||x_spatial||.
    """
    width = 128  # ambient = width + 1
    n_layers = 6
    c = 1.0
    x = _make_hyperboloid_points(jax.random.PRNGKey(0), batch=64, ambient_dim=width + 1, c=c)
    n_in = jnp.mean(jnp.linalg.norm(x[:, 1:], axis=-1))

    # fan_out (new default): norm-preserving, identity activation
    h = x
    for i in range(n_layers):
        layer = HyperboloidFGGLinear(
            in_dim=width + 1, out_dim=width + 1, rngs=nnx.Rngs(i), init="fan_out", init_gain=1.0, init_bias=0.0
        )
        h = layer(h, c)
        assert _check_on_hyperboloid(h, c=c, atol=1e-7)
    n_out_fan_out = jnp.mean(jnp.linalg.norm(h[:, 1:], axis=-1))

    # Old fan-in reference style: norm grows with width/depth + the 0.5 bias term
    h = x
    for i in range(n_layers):
        layer = HyperboloidFGGLinear(
            in_dim=width + 1, out_dim=width + 1, rngs=nnx.Rngs(i), init="lorentz_kaiming", init_bias=0.5, init_gain=1.0
        )
        h = layer(h, c)
    n_out_fan_in = jnp.mean(jnp.linalg.norm(h[:, 1:], axis=-1))

    # fan_out stays within a constant band of the input norm...
    assert 0.25 * n_in < n_out_fan_out < 4.0 * n_in, f"fan_out norm {n_out_fan_out:.3f} should track input norm {n_in:.3f}"
    # ...while the fan-in default is substantially larger (the saturation failure mode).
    assert n_out_fan_in > 2.0 * n_out_fan_out, f"fan-in norm {n_out_fan_in:.3f} should dwarf fan_out norm {n_out_fan_out:.3f}"


@pytest.mark.parametrize("gain", [0.25, 0.5])
def test_fgg_fan_out_gain_scales_norm(gain):
    """With identity activation and bias=0, output spatial norm scales linearly with gain."""
    c = 1.0
    x = _make_hyperboloid_points(jax.random.PRNGKey(0), batch=64, ambient_dim=65, c=c)

    layer_1 = HyperboloidFGGLinear(in_dim=65, out_dim=65, rngs=nnx.Rngs(0), init="fan_out", init_gain=1.0, init_bias=0.0)
    layer_g = HyperboloidFGGLinear(in_dim=65, out_dim=65, rngs=nnx.Rngs(0), init="fan_out", init_gain=gain, init_bias=0.0)

    n_1 = jnp.mean(jnp.linalg.norm(layer_1(x, c)[:, 1:], axis=-1))
    n_g = jnp.mean(jnp.linalg.norm(layer_g(x, c)[:, 1:], axis=-1))

    # z = x_spatial @ U scales exactly with gain (same seed -> same direction).
    assert jnp.abs(n_g - gain * n_1) < 0.2 * gain * n_1, f"gain={gain}: norm {n_g:.4f} should be ~{gain} x {n_1:.4f}"


def test_fgg_fan_out_weight_norm_gain_noop():
    """Under use_weight_norm, gain (and the fan_out scale) are renormalized away."""
    layer_g1 = HyperboloidFGGLinear(
        in_dim=17, out_dim=33, rngs=nnx.Rngs(0), init="fan_out", init_gain=1.0, use_weight_norm=True
    )
    layer_g8 = HyperboloidFGGLinear(
        in_dim=17, out_dim=33, rngs=nnx.Rngs(0), init="fan_out", init_gain=8.0, use_weight_norm=True
    )
    # softplus(kernel_scale) * dir / ||dir|| is invariant to a global scale on dir.
    assert jnp.allclose(layer_g1._get_kernel(), layer_g8._get_kernel(), atol=1e-10)


def test_fgg_conv2d_default_is_fan_out():
    """HyperboloidFGGConv2D defaults to fan_out + zero bias and stays on-manifold."""
    conv = HyperboloidFGGConv2D(
        in_channels=5, out_channels=65, kernel_size=3, rngs=nnx.Rngs(0), init_gain=1.0, dtype=hyperboloid.dtype
    )
    assert jnp.allclose(conv.bias[...], 0.0)
    spatial = jax.random.normal(jax.random.PRNGKey(1), (2, 6, 6, 4), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)
    y = conv(x, 1.0)
    assert y.shape == (2, 6, 6, 65)
    assert _check_on_hyperboloid(y.reshape(-1, 65), c=1.0, atol=1e-6)

    # The previous reference-style init is still reachable and valid.
    conv_ref = HyperboloidFGGConv2D(
        in_channels=5,
        out_channels=9,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        init="lorentz_kaiming",
        init_bias=0.5,
        init_gain=1.0,
        dtype=hyperboloid.dtype,
    )
    assert jnp.allclose(conv_ref.bias[...], 0.5)
    y_ref = conv_ref(x, 1.0)
    assert _check_on_hyperboloid(y_ref.reshape(-1, 9), c=1.0, atol=1e-6)


_FGG_INIT_KERNELS_CODE = """
import json
import jax.numpy as jnp
import numpy as np
from flax import nnx
from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidFGGConv2D, HyperboloidFGGLinear

kernels = {
    "linear": HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), init_gain=1.0).kernel[...],
    "linear_wn": HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), use_weight_norm=True, init_gain=1.0).kernel_dir[
        ...
    ],
    "conv": HyperboloidFGGConv2D(
        in_channels=4, out_channels=5, kernel_size=3, rngs=nnx.Rngs(0), init_gain=1.0, dtype=jnp.float32
    ).kernel[...],
}
print(json.dumps({k: [str(v.dtype), [float(x).hex() for x in np.asarray(v).ravel()]] for k, v in kernels.items()}))
"""


def test_fgg_init_same_weights_with_and_without_x64():
    """A seed gives the same float32 FGG weights whether or not x64 is on.

    Up to 1.5.0 ``_fgg_weight_init`` drew in the default float dtype and cast afterwards, so
    under x64 (which this file enables) it drew from the float64 stream: the same seed gave
    weights up to 1.34 (``HyperboloidFGGLinear``) and 2.19 (``HyperboloidFGGConv2D``) away from a float32 user's.

    The reference is computed by a fresh interpreter WITHOUT x64 on the installed JAX, and
    every kernel entry must match bit for bit (Rngs(0), default ``init="fan_out"``,
    float32 params). The constants below, the first three entries without x64 under jax 0.9.1,
    guard the seed stream itself, at ``rtol=1e-6``: jax 0.12 changed its float32 normal sampler,
    which moves some entries by 1-2 ulps (1.6e-7 relative) with and without x64 alike
    (``logs/2026-11-25_ci-newest-deps/probe_fgg_init_x64.py``), while the 1.5.0 bug moved them
    by order one.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _FGG_INIT_KERNELS_CODE],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "JAX_ENABLE_X64": "0"},
    )
    assert proc.returncode == 0, proc.stderr
    reference = json.loads(proc.stdout.strip().splitlines()[-1])

    kernels = {
        "linear": HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), init_gain=1.0).kernel[...],
        "linear_wn": HyperboloidFGGLinear(
            in_dim=6, out_dim=8, rngs=nnx.Rngs(0), use_weight_norm=True, init_gain=1.0
        ).kernel_dir[...],
        "conv": HyperboloidFGGConv2D(
            in_channels=4, out_channels=5, kernel_size=3, rngs=nnx.Rngs(0), init_gain=1.0, dtype=jnp.float32
        ).kernel[...],
    }
    for name, kernel in kernels.items():
        ref_dtype, ref_hex = reference[name]
        assert ref_dtype == "float32" and kernel.dtype == jnp.float32, (name, ref_dtype, kernel.dtype)
        np.testing.assert_array_equal(
            np.asarray(kernel).ravel(), np.float32([float.fromhex(h) for h in ref_hex]), err_msg=name
        )

    expected_linear = np.float32([0.379481703042984, -0.342563271522522, -0.28278252482414246])
    expected_conv = np.float32([0.5020071268081665, -0.4531686007976532, -0.3740861117839813])
    for name, expected in [("linear", expected_linear), ("linear_wn", expected_linear), ("conv", expected_conv)]:
        np.testing.assert_allclose(np.asarray(kernels[name]).ravel()[:3], expected, rtol=1e-6, atol=0, err_msg=name)


@pytest.mark.parametrize("param_dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("init", ["fan_out", "xavier", "lorentz_kaiming"])
def test_fgg_init_half_precision_params_round_the_float32_draw(param_dtype, init):
    """Half-precision FGG weights are the float32 draw of the same seed, rounded.

    That is what 1.5.0 gave without x64 (draw in float32, cast afterwards). Drawing directly in
    bfloat16/float16 would be a different random stream and change every seeded init.
    """
    half = HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), init=init, param_dtype=param_dtype, init_gain=1.0)
    single = HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), init=init, param_dtype=jnp.float32, init_gain=1.0)

    assert half.kernel[...].dtype == param_dtype
    np.testing.assert_array_equal(
        np.asarray(half.kernel[...].astype(jnp.float32)),
        np.asarray(single.kernel[...].astype(param_dtype).astype(jnp.float32)),
    )


def test_fgg_invalid_init_errors():
    """Unknown init raises ValueError listing the valid schemes incl. fan_out."""
    with pytest.raises(ValueError, match="fan_out"):
        HyperboloidFGGLinear(in_dim=17, out_dim=33, rngs=nnx.Rngs(0), init="bogus", init_gain=1.0)


# ===========================================================================
# HyperboloidFGGMLR init tests
# ===========================================================================


def test_fgg_mlr_mlr_init():
    """HyperboloidFGGMLR with mlr init uses normal distribution with correct std."""
    mlr = HyperboloidFGGMLR(in_dim=65, out_dim=10, rngs=nnx.Rngs(0), init="mlr")
    # z should be N(0, sqrt(5/64)), check std is in a reasonable range
    kernel_std = jnp.std(mlr.kernel[...])
    expected_std = jnp.sqrt(5.0 / 64)
    assert jnp.abs(kernel_std - expected_std) < 0.1 * expected_std, (
        f"kernel std={kernel_std:.4f} should be near {expected_std:.4f}"
    )
    # bias should be constant 0.5
    assert jnp.allclose(mlr.bias[...], 0.5)


def test_fgg_mlr_default_init():
    """HyperboloidFGGMLR with default init uses uniform distribution."""
    mlr = HyperboloidFGGMLR(in_dim=65, out_dim=10, rngs=nnx.Rngs(0), init="default")
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 8, 65)
    logits = mlr(x, 1.0)
    assert logits.shape == (8, 10)
    assert jnp.all(jnp.isfinite(logits))


# ===========================================================================
# HyperboloidFGGConv2D origin padding tests
# ===========================================================================


def test_fgg_conv2d_origin_padding():
    """HyperboloidFGGConv2D with origin padding fills borders with manifold origin."""
    conv = HyperboloidFGGConv2D(
        in_channels=5,
        out_channels=9,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        padding="SAME",
        pad_mode="origin",
        init_gain=1.0,
        dtype=hyperboloid.dtype,
    )
    spatial = jax.random.normal(jax.random.PRNGKey(1), (2, 8, 8, 4), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)

    y = conv(x, 1.0)
    assert y.shape == (2, 8, 8, 9)
    y_flat = y.reshape(-1, 9)
    assert _check_on_hyperboloid(y_flat, c=1.0, atol=1e-6)


def test_fgg_conv2d_edge_padding():
    """HyperboloidFGGConv2D with edge padding still produces valid output."""
    conv = HyperboloidFGGConv2D(
        in_channels=5,
        out_channels=9,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        padding="SAME",
        pad_mode="edge",
        init_gain=1.0,
        dtype=hyperboloid.dtype,
    )
    spatial = jax.random.normal(jax.random.PRNGKey(1), (2, 8, 8, 4), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)

    y = conv(x, 1.0)
    assert y.shape == (2, 8, 8, 9)
    y_flat = y.reshape(-1, 9)
    assert _check_on_hyperboloid(y_flat, c=1.0, atol=1e-6)


# ===========================================================================
# HyperboloidFGGBatchNorm tests
# ===========================================================================


def test_fgg_mean_only_bn_output_shape():
    """HyperboloidFGGBatchNorm preserves input shape."""
    bn = HyperboloidFGGBatchNorm(dim=33)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 16, 33)
    y = bn(x, 1.0, c_out=1.0)
    assert y.shape == (16, 33)


def test_fgg_mean_only_bn_on_manifold():
    """HyperboloidFGGBatchNorm output is on the hyperboloid."""
    bn = HyperboloidFGGBatchNorm(dim=33)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 16, 33)
    y = bn(x, 1.0, c_out=1.0)
    assert _check_on_hyperboloid(y, c=1.0, atol=1e-8)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_fgg_mean_only_bn_curvatures(c):
    """HyperboloidFGGBatchNorm works for various curvatures."""
    bn = HyperboloidFGGBatchNorm(dim=9)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 16, 9, c=c)
    y = bn(x, c, c_out=c)
    assert _check_on_hyperboloid(y, c=c, atol=1e-7)


def test_fgg_mean_only_bn_no_variance_division():
    """Mean-only BN subtracts mean but does NOT divide by variance.

    Compare: if we subtract mean and add bias=0, the spatial norms should
    NOT be normalized to unit variance (unlike standard BatchNorm).
    """
    bn = HyperboloidFGGBatchNorm(dim=33)
    # Use spatially varied inputs
    key = jax.random.PRNGKey(42)
    spatial = jax.random.normal(key, (64, 32), dtype=jnp.float64) * 3.0
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)  # (64, 33)

    y = bn(x, 1.0, c_out=1.0)
    y_spatial = y[:, 1:]

    # After mean subtraction, spatial variance should be close to input variance
    # (not normalized to ~1 like standard BN)
    input_var = jnp.var(spatial, axis=0)
    output_var = jnp.var(y_spatial, axis=0)
    # Mean-only BN preserves variance (centering doesn't change variance)
    assert jnp.allclose(input_var, output_var, atol=0.1)


def test_fgg_mean_only_bn_running_mean_update():
    """Running mean is updated during training and used during eval."""
    bn = HyperboloidFGGBatchNorm(dim=5)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 32, 5)

    # Initial running mean is zeros
    assert jnp.allclose(bn.running_mean[...], 0.0)

    # Forward pass in training mode updates running mean
    _ = bn(x, 1.0, c_out=1.0, use_running_average=False)
    assert not jnp.allclose(bn.running_mean[...], 0.0), "Running mean should be updated"

    # Training vs eval should give different results
    y_train = bn(x, 1.0, c_out=1.0, use_running_average=False)
    y_eval = bn(x, 1.0, c_out=1.0, use_running_average=True)
    assert not jnp.allclose(y_train, y_eval, atol=1e-6)


def test_fgg_mean_only_bn_eval_train_and_view_reach_the_layer():
    """``model.eval()``/``model.train()`` and ``nnx.view`` set the mode, as for ``nnx.BatchNorm``."""
    bn = HyperboloidFGGBatchNorm(dim=5)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 32, 5)
    _ = bn(x, 1.0)  # move the running mean off zero
    y_train = bn(x, 1.0, use_running_average=False, update_running_stats=False)
    y_eval = bn(x, 1.0, use_running_average=True)

    bn.eval()
    assert bn.use_running_average
    assert jnp.array_equal(bn(x, 1.0), y_eval)
    bn.train()
    assert not bn.use_running_average
    assert jnp.array_equal(bn(x, 1.0, update_running_stats=False), y_train)

    bn_view = nnx.view(bn, use_running_average=True)
    assert jnp.array_equal(bn_view(x, 1.0), y_eval)
    assert not bn.use_running_average  # the view leaves the original in training mode


def test_fgg_mean_only_bn_update_running_stats_false():
    """``update_running_stats=False`` centers with the batch mean and leaves the running mean alone."""
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 32, 5)
    bn_update = HyperboloidFGGBatchNorm(dim=5)
    bn_frozen = HyperboloidFGGBatchNorm(dim=5)

    y_update = bn_update(x, 1.0)
    y_frozen = bn_frozen(x, 1.0, update_running_stats=False)
    assert jnp.array_equal(y_frozen, y_update)
    assert jnp.array_equal(bn_frozen.running_mean[...], jnp.zeros(4))
    assert not jnp.allclose(bn_update.running_mean[...], 0.0)
    # The 1.7 name is gone: every batch norm spells the switch `update_running_stats`.
    with pytest.raises(TypeError, match="update_running_mean"):
        bn_frozen(x, 1.0, update_running_mean=False)


def test_fgg_mean_only_bn_closed_over_in_fori_loop():
    """A module closed over in ``nnx.fori_loop`` raises on the write; ``update_running_stats=False`` runs.

    This is how an RL agent calls its actor for target-policy smoothing inside the critic's loop.
    """
    bn = HyperboloidFGGBatchNorm(dim=5)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 8, 5)

    def run(update_running_stats):
        def body(i, acc):
            return acc + jnp.sum(bn(x, 1.0, update_running_stats=update_running_stats))

        return nnx.fori_loop(0, 2, body, jnp.zeros((), dtype=x.dtype))

    with pytest.raises(flax.errors.TraceContextError):
        run(update_running_stats=True)
    out = run(update_running_stats=False)
    assert jnp.isfinite(out)
    assert jnp.array_equal(bn.running_mean[...], jnp.zeros(4))


def test_fgg_mean_only_bn_gradients():
    """HyperboloidFGGBatchNorm has finite gradients."""
    bn = HyperboloidFGGBatchNorm(dim=33)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 16, 33)

    def loss_fn(model):
        y = model(x, 1.0, c_out=1.0)
        return jnp.sum(y**2)

    loss, grads = nnx.value_and_grad(loss_fn)(bn)
    assert jnp.isfinite(loss)
    flat_grads = jax.tree.leaves(grads)
    for g in flat_grads:
        assert jnp.all(jnp.isfinite(g))


def test_fgg_mean_only_bn_jit():
    """HyperboloidFGGBatchNorm is JIT-compatible."""
    bn = HyperboloidFGGBatchNorm(dim=33)
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 16, 33)

    @nnx.jit
    def forward(model, inputs, c):
        return model(inputs, c, c_out=c)

    y = forward(bn, x, 1.0)
    assert y.shape == (16, 33)
    assert _check_on_hyperboloid(y, c=1.0, atol=1e-8)


def test_fgg_mean_only_bn_spatial_dims():
    """HyperboloidFGGBatchNorm works with spatial dimensions (conv feature maps)."""
    bn = HyperboloidFGGBatchNorm(dim=9)
    # Simulate conv output: (B, H, W, C) where C=9 (8 spatial + 1 time)
    key = jax.random.PRNGKey(1)
    spatial = jax.random.normal(key, (2, 4, 4, 8), dtype=jnp.float64) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)  # (2, 4, 4, 9)

    y = bn(x, 1.0, c_out=1.0)
    assert y.shape == (2, 4, 4, 9)
    y_flat = y.reshape(-1, 9)
    assert _check_on_hyperboloid(y_flat, c=1.0, atol=1e-7)


def test_fgg_conv2d_origin_padding_preserves_float32():
    """SAME/origin padding buffer follows the input dtype.

    Regression: the padding buffer was created with jnp.zeros without dtype,
    which under x64 is float64 and silently promoted a float32 input (and the
    entire downstream convolution) to float64.
    """
    conv = HyperboloidFGGConv2D(
        in_channels=5,
        out_channels=9,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        padding="SAME",
        pad_mode="origin",
        init_gain=1.0,
        dtype=hyperboloid.dtype,
    )
    key = jax.random.PRNGKey(1)
    spatial = jax.random.normal(key, (2, 8, 8, 4), dtype=jnp.float32) * 0.3
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0)
    x = jnp.concatenate([time, spatial], axis=-1)  # (2, 8, 8, 5) float32

    patches = extract_patches(
        x, 1.0, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, pad_mode=conv.pad_mode
    )
    assert patches.dtype == jnp.float32


def test_fgg_mean_only_bn_running_mean_carries_no_gradient():
    """The running-mean EMA is state: no gradient flows from it back to the input.

    Without a stop_gradient on the update, d(running_mean)/dx was (1 - momentum)/N per entry
    (0.005 at N = 2), which reached the parameters' gradients whenever the same loss also read the
    running mean (an eval-mode call after a train-mode call of the same layer).
    """
    x = _make_hyperboloid_points(jax.random.PRNGKey(1), 2, 5)

    def running_mean_after_train_step(x):
        bn = HyperboloidFGGBatchNorm(dim=5)
        bn(x, 1.0, c_out=1.0)
        return bn.running_mean[...]

    jac = jax.jacobian(running_mean_after_train_step)(x)
    assert np.array_equal(np.asarray(jac), np.zeros_like(np.asarray(jac)))
    # The update itself is unchanged: one step from zero is (1 - momentum) * batch mean (stored in float32).
    np.testing.assert_allclose(
        np.asarray(running_mean_after_train_step(x)), 0.01 * np.mean(np.asarray(x)[:, 1:], axis=0), rtol=1e-6
    )


def test_fgg_mean_only_bn_eval_after_train_gradient_treats_running_mean_as_constant():
    """A loss that reads the running mean after a train step differentiates it as a constant."""
    x = _make_hyperboloid_points(jax.random.PRNGKey(2), 4, 5)

    def loss(x):
        bn = HyperboloidFGGBatchNorm(dim=5)
        bn(x, 1.0, c_out=1.0)
        return jnp.sum(bn(x, 1.0, c_out=1.0, use_running_average=True)[..., 1:])

    # Eval output spatial part is x_s - running_mean + bias: with the mean constant, d/dx_s = 1.
    grad = np.asarray(jax.grad(loss)(x))
    np.testing.assert_array_equal(grad[:, 1:], np.ones_like(grad[:, 1:]))
    np.testing.assert_array_equal(grad[:, 0], np.zeros_like(grad[:, 0]))


# ===========================================================================
# HyperboloidFGGConv2D native convolution (1.7) against the 1.6 patch path
# ===========================================================================
def _fgg_conv_patch_path(conv, x, c):
    """HyperboloidFGGConv2D as computed up to 1.6: patch tensor, one `hcat` per patch, `_fgg_linear_forward`."""
    from hyperbolix.nn.hyperboloid_linear import _fgg_linear_forward, _get_effective_kernel, _layer_hyperboloid

    patches = extract_patches(
        x, c, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, pad_mode=conv.pad_mode
    )
    batch, out_h, out_w, kh, kw, in_c = patches.shape
    hcat_NA = jax.vmap(_layer_hyperboloid(conv.dtype, x).hcat, in_axes=(0, None))(patches.reshape(-1, kh * kw, in_c), c)
    U_IO = _get_effective_kernel(
        conv.kernel[...] if not conv.use_weight_norm else None,
        conv.kernel_dir[...] if conv.use_weight_norm else None,
        conv.kernel_scale[...] if conv.use_weight_norm else None,
        conv.use_weight_norm,
        conv.eps,
        dtype=jnp.promote_types(conv.bias[...].dtype, hcat_NA.dtype),
    )
    out_NC = _fgg_linear_forward(hcat_NA, U_IO, conv.bias[...], c, conv.activation, conv.eps)
    return out_NC.reshape(batch, out_h, out_w, conv.out_channels)


def _image(shape, c, dtype, seed=0, scale=0.4):
    space = np.random.default_rng(seed).standard_normal((*shape[:-1], shape[-1] - 1)) * scale
    time = np.sqrt(np.sum(space**2, axis=-1, keepdims=True) + 1.0 / c)
    return jnp.asarray(np.concatenate([time, space], axis=-1), dtype=dtype)


def _max_rel_diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# (kernel, stride, padding, pad_mode, (H, W), layer kwargs)
FGG_NATIVE_CASES = [
    (3, 1, "SAME", "origin", (6, 6), {}),
    (3, 2, "SAME", "edge", (7, 5), {"activation": jax.nn.relu}),
    (2, 1, "SAME", "origin", (5, 4), {"init": "lorentz_kaiming"}),
    ((2, 3), (2, 1), "VALID", "origin", (6, 7), {"use_weight_norm": True}),
    (3, 1, "SAME", "edge", (4, 6), {"init": "eye"}),
    (1, 1, "SAME", "origin", (3, 4), {"init": "xavier"}),
    (3, 1, "SAME", "origin", (5, 5), {"init": "kaiming", "use_weight_norm": True, "init_kernel_scale": 0.5}),
    (3, 1, "SAME", "origin", (5, 5), {"init": "mlr"}),
]


def _case_id(case):
    kernel, stride, padding, pad_mode, (height, width), kwargs = case
    return f"k{kernel}-s{stride}-{padding}-{pad_mode}-{height}x{width}-" + "+".join(sorted(kwargs)) or "default"


def _fgg_native_conv(case, dtype, seed=0):
    kernel, stride, padding, pad_mode, _, kwargs = case
    return HyperboloidFGGConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=kernel,
        rngs=nnx.Rngs(seed),
        stride=stride,
        padding=padding,
        pad_mode=pad_mode,
        init_bias=0.3,  # a nonzero bias gives V a nonzero time row, so the patch-time term is exercised
        init_gain=1.0,
        dtype=dtype,
        param_dtype=dtype,
        **kwargs,
    )


@pytest.mark.parametrize("case", FGG_NATIVE_CASES, ids=_case_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_fgg_conv2d_native_matches_patch_path(case, dtype):
    """The native convolution gives the 1.6 patch-path output: float64 to 1e-12, float32 to rounding."""
    c = 0.7
    conv = _fgg_native_conv(case, dtype)
    x = _image((2, *case[4], 4), c, dtype)
    got, expected = conv(x, c), _fgg_conv_patch_path(conv, x, c)
    assert got.dtype == expected.dtype == dtype and got.shape == expected.shape
    assert _max_rel_diff(got, expected) <= (1e-12 if dtype == jnp.float64 else 2e-6)


@pytest.mark.parametrize("case", FGG_NATIVE_CASES[:4], ids=_case_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_fgg_conv2d_native_gradients_match_patch_path(case, dtype):
    """d/dx, d/d(parameters) and d/dc of a weighted output sum equal those of the patch path."""
    c = jnp.asarray(0.7, dtype=dtype)
    conv = _fgg_native_conv(case, dtype)
    x = _image((2, *case[4], 4), 0.7, dtype)
    graphdef, params = nnx.split(conv)
    probe = jnp.asarray(np.random.default_rng(5).standard_normal(conv(x, c).shape), dtype=dtype)

    def grads(forward):
        def loss(params, x, c):
            return jnp.sum(forward(nnx.merge(graphdef, params), x, c) * probe)

        return jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(params, x, c)  # jit: the training case

    g_new = grads(lambda m, x, c: m(x, c))
    g_old = grads(_fgg_conv_patch_path)
    tol = 1e-11 if dtype == jnp.float64 else 2e-5
    for new, old in zip(jax.tree.leaves(g_new), jax.tree.leaves(g_old), strict=True):
        assert np.all(np.isfinite(np.asarray(new)))
        assert _max_rel_diff(new, old) <= tol


def test_fgg_conv2d_native_jit_and_vmap_over_parameters():
    """A vmap over stacked parameter sets (a grouped convolution) compiles and matches each set alone."""
    c, dtype = 0.7, jnp.float64
    case = FGG_NATIVE_CASES[0]
    convs = [_fgg_native_conv(case, dtype, seed=s) for s in range(3)]
    graphdef = nnx.split(convs[0])[0]
    stacked = jax.tree.map(lambda *a: jnp.stack(a), *[nnx.split(m)[1] for m in convs])
    x = _image((2, *case[4], 4), c, dtype)

    batched = jax.jit(jax.vmap(lambda p: nnx.merge(graphdef, p)(x, c)))(stacked)
    for i, conv in enumerate(convs):
        assert _max_rel_diff(batched[i], _fgg_conv_patch_path(conv, x, c)) <= 1e-12
    # A vmap over parameters and inputs together (a population, each member with its own input).
    xs = jnp.stack([_image((2, *case[4], 4), c, dtype, seed=s) for s in range(3)])
    both = jax.jit(jax.vmap(lambda p, x: nnx.merge(graphdef, p)(x, c)))(stacked, xs)
    for i, conv in enumerate(convs):
        assert _max_rel_diff(both[i], _fgg_conv_patch_path(conv, xs[i], c)) <= 1e-12


@pytest.mark.parametrize("bad", [np.inf, np.nan])
@pytest.mark.parametrize("pad_mode", ["origin", "edge"])
def test_fgg_conv2d_non_finite_time_coordinate_stays_non_finite(bad, pad_mode):
    """An inf or NaN time coordinate in one pixel makes every output that reads it NaN, as with `hcat`.

    `hcat` carries a non-finite input time through `0 * sum(time)`; the native path's window sum of
    the input time coordinates must do the same, or a diverged pixel would come out as a finite point.
    """
    c, dtype = 1.0, jnp.float32
    conv = HyperboloidFGGConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        pad_mode=pad_mode,
        param_dtype=dtype,
        init_gain=1.0,
        dtype=dtype,
    )
    x = _image((1, 5, 5, 4), c, dtype).at[0, 2, 2, 0].set(bad)
    got, expected = np.asarray(conv(x, c)), np.asarray(_fgg_conv_patch_path(conv, x, c))
    reads_bad = np.zeros((5, 5), dtype=bool)
    reads_bad[1:4, 1:4] = True  # the 3x3 windows (stride 1, SAME) that contain pixel (2, 2)
    assert np.all(np.isnan(got[0][reads_bad]))
    assert np.all(np.isfinite(got[0][~reads_bad]))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))


def _bf16_bit_equal_fraction(a, b):
    return float(np.mean(np.asarray(a.view(jnp.uint16)) == np.asarray(b.view(jnp.uint16))))


def test_fgg_conv2d_native_rounds_like_patch_path_in_bfloat16():
    """In bfloat16 the native path rounds close to the one matmul it replaces.

    Splitting `hcat(patch) @ W` into a convolution plus a time term, and the patch's squared norm
    into a per-pixel and a per-window sum, added bfloat16 roundings of terms that cancel. The window
    sums now run in float32 and are rounded once, as `hcat`'s sum is, and the time term is added to
    the convolution in float32: one extra rounding instead of two. On this input (CPU) the share of
    outputs bitwise equal to the patch path rose from 0.60 to 0.73.
    """
    c, dtype = 0.7, jnp.bfloat16
    conv = HyperboloidFGGConv2D(
        in_channels=9,
        out_channels=12,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        init_bias=0.3,
        param_dtype=dtype,
        init_gain=1.0,
        dtype=dtype,
    )
    x = _image((4, 8, 8, 9), c, dtype, scale=1.0)
    got, expected = conv(x, c), _fgg_conv_patch_path(conv, x, c)
    assert got.dtype == expected.dtype == dtype
    assert _bf16_bit_equal_fraction(got, expected) >= 0.68
    assert _max_rel_diff(got, expected) <= 2.0**-7


# --------------------------------------------------------------------------- #
# 2.0 signatures: keyword-only constructors, required arguments, curvature required at call time
# --------------------------------------------------------------------------- #
# (class, constructor keywords without rngs, input shape, required constructor arguments)
_SIGNATURE_CASES = {
    "fgg_linear": (HyperboloidFGGLinear, {"in_dim": 5, "out_dim": 4}, (3, 5), ("in_dim", "out_dim", "rngs")),
    "fgg_conv": (
        HyperboloidFGGConv2D,
        {"in_channels": 4, "out_channels": 5, "kernel_size": 3},
        (2, 4, 4, 4),
        ("in_channels", "out_channels", "kernel_size", "rngs"),
    ),
    "fgg_mlr": (HyperboloidFGGMLR, {"in_dim": 5, "out_dim": 3}, (3, 5), ("in_dim", "out_dim", "rngs")),
    "hrc_conv": (
        HyperboloidHRCConv2D,
        {"in_channels": 4, "out_channels": 5, "kernel_size": 3},
        (2, 4, 4, 4),
        ("in_channels", "out_channels", "kernel_size", "rngs"),
    ),
}


@pytest.mark.parametrize("name", sorted(_SIGNATURE_CASES))
def test_signature_requires_arguments_and_curvature(name):
    """A constructor without one of its required arguments, a positional constructor and a call without ``c``
    raise ``TypeError`` instead of running with a silent default."""
    cls, kwargs, x_shape, required = _SIGNATURE_CASES[name]
    full = {**kwargs, "rngs": nnx.Rngs(0)}
    layer = cls(**full)
    x = jnp.zeros(x_shape, dtype=jnp.float32).at[..., 0].set(1.0)  # the origin at c = 1
    assert layer(x, 1.0).shape[:-1] == x_shape[:-1]
    with pytest.raises(TypeError, match="'c'"):
        layer(x)
    for arg in required:
        with pytest.raises(TypeError, match=f"'{arg}'"):
            cls(**{k: v for k, v in full.items() if k != arg})
    with pytest.raises(TypeError, match="positional"):
        cls(*kwargs.values(), rngs=nnx.Rngs(0))
