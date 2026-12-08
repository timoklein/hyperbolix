"""Tests for hyperboloid positional encoding layers."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn.hyperboloid_core import hyperboloid_residual
from hyperbolix.nn.hyperboloid_positional import HyperboloidPositionalEncoding, HyperboloidRoPE, hope, hope_rotate_space

hyperboloid = Hyperboloid()

# ============================================================================
# Helper: batch-aware Minkowski inner product
# ============================================================================


def _minkowski_inner_batch(x, y):
    """Minkowski inner product, batched: <x,y>_L = -x_0*y_0 + dot(x_s, y_s)."""
    return -x[..., 0] * y[..., 0] + jnp.sum(x[..., 1:] * y[..., 1:], axis=-1)


def _proj_batch(x, c):
    """Batch-compatible projection onto the hyperboloid."""
    # Flatten all leading dims, vmap proj, reshape back
    original_shape = x.shape
    x_flat = x.reshape(-1, original_shape[-1])
    projected = jax.vmap(hyperboloid.proj, in_axes=(0, None))(x_flat, c)
    return projected.reshape(original_shape)


def _make_hyperboloid_points(key, shape, c=1.0, scale=0.1):
    """Generate valid hyperboloid points: shape = (..., dim) for spatial dims."""
    v = jax.random.normal(key, shape) * scale
    # expmap_0 expects (dim+1,) with v[0]=0, but we use proj for simplicity
    # Build ambient vectors: prepend a 1.0 for time, then project
    time = jnp.ones((*shape[:-1], 1))
    ambient = jnp.concatenate([time, v], axis=-1)  # (..., dim+1)
    return _proj_batch(ambient, c)


def _make_hyperboloid_seq(key, batch, seq_len, d, c=1.0, scale=0.1):
    """Generate (batch, seq_len, d+1) valid hyperboloid points."""
    return _make_hyperboloid_points(key, (batch, seq_len, d), c=c, scale=scale)


# ============================================================================
# Lorentz Residual Tests
# ============================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_lorentz_residual_manifold_constraint(dtype, c):
    """Output of lorentz_residual lies on the hyperboloid."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(42))
    x = _make_hyperboloid_points(key1, (8, 4), c=c).astype(dtype)
    y = _make_hyperboloid_points(key2, (8, 4), c=c).astype(dtype)

    out = hyperboloid_residual(x, y, c, w_y=0.5)

    is_valid = jax.vmap(hyperboloid.is_in_manifold, in_axes=(0, None))(out, c)
    assert is_valid.all(), f"Manifold constraint violated for c={c}, dtype={dtype}"


@pytest.mark.parametrize("w_y", [0.0, 0.1, 0.5, 1.0, 2.0])
def test_lorentz_residual_various_weights(w_y):
    """Manifold constraint holds for a range of w_y values."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(99))
    c = 1.0
    x = _make_hyperboloid_points(key1, (8, 6), c=c)
    y = _make_hyperboloid_points(key2, (8, 6), c=c)

    out = hyperboloid_residual(x, y, c, w_y=w_y)

    is_valid = jax.vmap(hyperboloid.is_in_manifold, in_axes=(0, None))(out, c)
    assert is_valid.all(), f"Manifold constraint violated for w_y={w_y}"


def test_lorentz_residual_w_y_zero():
    """With w_y=0, output = x / sqrt(c * |<x,x>_L|) = x / sqrt(c * 1/c) = x."""
    key = jax.random.PRNGKey(7)
    c = 1.0
    x = _make_hyperboloid_points(key, (4, 6), c=c)
    y = jnp.zeros_like(x)  # y doesn't matter when w_y=0

    out = hyperboloid_residual(x, y, c, w_y=0.0)

    # For valid hyperboloid points: <x,x>_L = -1/c, so denom = sqrt(c * 1/c) = 1
    assert jnp.allclose(out, x, atol=1e-5), "w_y=0 should return input (up to normalization)"


def test_lorentz_residual_batch_seq_shape():
    """Lorentz residual preserves (batch, seq, d+1) shape."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(11))
    c = 1.0
    x = _make_hyperboloid_seq(key1, 2, 10, 8, c=c)
    y = _make_hyperboloid_seq(key2, 2, 10, 8, c=c)

    out = hyperboloid_residual(x, y, c, w_y=0.3)
    assert out.shape == x.shape


# ============================================================================
# HOPE / HyperboloidRoPE Tests
# ============================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_hope_manifold_constraint_batch(dtype, c):
    """HOPE output for a batch of sequences lies on the hyperboloid."""
    key = jax.random.PRNGKey(55)
    batch, seq_len, d = 4, 12, 6
    z = _make_hyperboloid_seq(key, batch, seq_len, d, c=c).astype(dtype)
    positions = jnp.arange(seq_len)

    out = hope(z, positions, c)

    assert out.shape == z.shape
    for b in range(batch):
        for s in range(seq_len):
            assert hyperboloid.is_in_manifold(out[b, s], c, atol=1e-4), f"Failed at batch={b}, seq={s}, c={c}, dtype={dtype}"


def test_hope_spatial_norm_preservation():
    """Rotation is an isometry: ||R * z_s|| == ||z_s|| for each point."""
    key = jax.random.PRNGKey(77)
    batch, seq_len, d = 2, 10, 8
    c = 1.0
    z = _make_hyperboloid_seq(key, batch, seq_len, d, c=c)
    positions = jnp.arange(seq_len)

    out = hope(z, positions, c)

    original_norms = jnp.linalg.norm(z[..., 1:], axis=-1)  # (batch, seq)
    rotated_norms = jnp.linalg.norm(out[..., 1:], axis=-1)  # (batch, seq)

    assert jnp.allclose(original_norms, rotated_norms, atol=1e-5), (
        f"Spatial norms not preserved: max diff = {jnp.max(jnp.abs(original_norms - rotated_norms))}"
    )


def test_hope_identity_at_position_zero():
    """HOPE with position=0 should be the identity (rotation by 0 = no-op)."""
    key = jax.random.PRNGKey(88)
    seq_len, d = 1, 8
    c = 1.0
    z = _make_hyperboloid_seq(key, 1, seq_len, d, c=c)  # (1, 1, d+1)
    positions = jnp.array([0])

    out = hope(z, positions, c)

    assert jnp.allclose(out, z, atol=1e-6), f"Position 0 should be identity, max diff = {jnp.max(jnp.abs(out - z))}"


def test_hope_relative_position_property():
    """<HOPE(q, i), HOPE(k, j)>_L depends only on (i - j)."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(123))
    d = 8
    c = 1.0

    # Create two distinct hyperboloid points
    q = _make_hyperboloid_points(key1, (d,), c=c)  # (d+1,)
    k = _make_hyperboloid_points(key2, (d,), c=c)  # (d+1,)

    # Test pairs with the same relative offset = 3
    pairs = [(0, 3), (5, 8), (17, 20), (100, 103)]
    inner_products = []

    for i, j in pairs:
        # hope expects (..., seq, d+1) so add batch and seq dims
        q_enc = hope(q[None, None, :], jnp.array([i]), c)[0, 0]
        k_enc = hope(k[None, None, :], jnp.array([j]), c)[0, 0]
        ip = _minkowski_inner_batch(q_enc, k_enc)
        inner_products.append(ip)

    # All inner products should be equal (same relative offset)
    for idx, ip in enumerate(inner_products[1:], start=1):
        assert jnp.allclose(inner_products[0], ip, atol=1e-5), (
            f"Relative position property violated: pair 0 ip={inner_products[0]:.6f}, pair {idx} ip={ip:.6f}"
        )


def test_hope_different_offsets_differ():
    """<HOPE(q, i), HOPE(k, j)>_L differs for different relative offsets."""
    key1, key2 = jax.random.split(jax.random.PRNGKey(456))
    d = 8
    c = 1.0

    q = _make_hyperboloid_points(key1, (d,), c=c)
    k = _make_hyperboloid_points(key2, (d,), c=c)

    # Offset = 0 vs offset = 5
    q0 = hope(q[None, None, :], jnp.array([0]), c)[0, 0]
    k0 = hope(k[None, None, :], jnp.array([0]), c)[0, 0]
    ip_offset_0 = _minkowski_inner_batch(q0, k0)

    q5 = hope(q[None, None, :], jnp.array([0]), c)[0, 0]
    k5 = hope(k[None, None, :], jnp.array([5]), c)[0, 0]
    ip_offset_5 = _minkowski_inner_batch(q5, k5)

    assert not jnp.allclose(ip_offset_0, ip_offset_5, atol=1e-4), "Different offsets should yield different inner products"


def test_hope_shape_preservation():
    """HOPE preserves input shape."""
    key = jax.random.PRNGKey(10)
    batch, seq_len, d = 3, 7, 10
    c = 1.0
    z = _make_hyperboloid_seq(key, batch, seq_len, d, c=c)
    positions = jnp.arange(seq_len)

    out = hope(z, positions, c)
    assert out.shape == (batch, seq_len, d + 1)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hope_gradient_flow(dtype):
    """Gradients through HOPE are finite."""
    key = jax.random.PRNGKey(42)
    batch, seq_len, d = 2, 8, 6
    c = 1.0
    z = _make_hyperboloid_seq(key, batch, seq_len, d, c=c).astype(dtype)
    positions = jnp.arange(seq_len)

    def loss_fn(z):
        out = hope(z, positions, c)
        return jnp.sum(out**2)

    grad = jax.grad(loss_fn)(z)

    assert jnp.isfinite(grad).all()
    assert grad.shape == z.shape


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hope_jit_compatibility(dtype):
    """HOPE works under JIT compilation."""
    key = jax.random.PRNGKey(42)
    batch, seq_len, d = 2, 8, 6
    c = 1.0
    z = _make_hyperboloid_seq(key, batch, seq_len, d, c=c).astype(dtype)
    positions = jnp.arange(seq_len)

    @jax.jit
    def apply_hope(z):
        return hope(z, positions, c)

    out = apply_hope(z)
    out_eager = hope(z, positions, c)

    assert jnp.allclose(out, out_eager, atol=1e-6)


def test_hyperbolic_rope_module():
    """HyperboloidRoPE module produces valid output."""
    key = jax.random.PRNGKey(42)
    batch, seq_len, d = 2, 8, 6
    c = 1.0
    z = _make_hyperboloid_seq(key, batch, seq_len, d, c=c)
    positions = jnp.arange(seq_len)

    rope = HyperboloidRoPE(dim=d + 1)
    out = rope(z, positions, c)

    assert out.shape == z.shape
    # Check manifold
    for b in range(batch):
        for s in range(seq_len):
            assert hyperboloid.is_in_manifold(out[b, s], c, atol=1e-4)


@pytest.mark.parametrize("dim", [1, 4, 6])  # ambient: spatial 0, 3, 5
def test_hyperbolic_rope_rejects_odd_or_zero_dim(dim):
    # Regression: an odd dim was accepted and failed only at call time inside a reshape (TypeError).
    with pytest.raises(ValueError, match="must be even"):
        HyperboloidRoPE(dim=dim)


@pytest.mark.parametrize("d", [1, 3, 5])
def test_hope_rejects_odd_spatial_dim(d):
    # Regression: the functional forms failed on an odd spatial dimension inside a reshape (TypeError).
    z = _make_hyperboloid_seq(jax.random.PRNGKey(0), 2, 4, d)
    positions = jnp.arange(4)
    with pytest.raises(ValueError, match="must be even, got"):
        hope_rotate_space(z[..., 1:], positions)
    with pytest.raises(ValueError, match="must be even, got"):
        hope(z, positions, 1.0)
    with pytest.raises(ValueError, match="must be even, got"):
        jax.jit(hope)(z, positions, 1.0)


@pytest.mark.parametrize("d_input", [4, 8])
def test_hyperbolic_rope_rejects_wrong_spatial_dim(d_input):
    # Regression: the rotary layer built for spatial dimension 6 rotated points of any even spatial dimension without error.
    z = _make_hyperboloid_seq(jax.random.PRNGKey(0), 2, 5, d_input)
    with pytest.raises(ValueError, match="ambient coordinates"):
        HyperboloidRoPE(dim=7)(z, jnp.arange(5), 1.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hope_batched_positions_match_per_row(dtype):
    """(B, S) positions give each batch row the result of hope with that row's (S,) positions."""
    batch, seq_len, d, c = 3, 7, 8, 0.5
    z = _make_hyperboloid_seq(jax.random.PRNGKey(21), batch, seq_len, d, c=c).astype(dtype)
    positions_BS = jnp.arange(seq_len)[None, :] + jnp.array([0, 5, 113])[:, None]  # distinct offsets per row

    out = hope(z, positions_BS, c)
    out_module = HyperboloidRoPE(dim=d + 1)(z, positions_BS, c)

    assert out.shape == z.shape
    assert jnp.array_equal(out_module, out)
    for b in range(batch):
        assert jnp.array_equal(out[b], hope(z[b], positions_BS[b], c))


def _helm_apply_rotary_emb_np(x, positions, base):
    """Numpy transcription of HELM's precompute_freqs_cis (no YaRN) + apply_rotary_emb on (S, d) or (..., S, d)."""
    d = x.shape[-1]
    freqs = 1.0 / (base ** (np.arange(0, d, 2, dtype=np.float64) / d))
    freqs_cis = np.exp(1j * np.outer(positions, freqs))  # torch.polar(ones, angles): (S, F)
    x_c = x.reshape(*x.shape[:-1], -1, 2)  # view_as_complex over adjacent pairs
    x_c = x_c[..., 0] + 1j * x_c[..., 1]  # (..., S, F)
    y_c = x_c * freqs_cis
    return np.stack([y_c.real, y_c.imag], axis=-1).reshape(x.shape)  # view_as_real(...).flatten


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hope_rotate_space_matches_helm_complex_rotation(dtype):
    """hope_rotate_space equals HELM's complex rotation, keeps norms and dtype, and is hope's spatial part."""
    batch, seq_len, d, base = 2, 9, 12, 10000.0
    x = jax.random.normal(jax.random.PRNGKey(5), (batch, seq_len, d), dtype=dtype)
    positions = jnp.arange(seq_len) * 31

    out = hope_rotate_space(x, positions, base=base)
    expected = _helm_apply_rotary_emb_np(np.asarray(x, dtype=np.float64), np.asarray(positions), base)

    assert out.shape == x.shape
    assert out.dtype == dtype
    atol = 1e-4 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(np.asarray(out), expected, atol=atol)

    # Norm-preserving per rotated pair (hence per vector).
    pair_norms_in = jnp.linalg.norm(x.reshape(batch, seq_len, -1, 2), axis=-1)
    pair_norms_out = jnp.linalg.norm(out.reshape(batch, seq_len, -1, 2), axis=-1)
    rtol = 1e-6 if dtype == jnp.float32 else 1e-14
    assert jnp.allclose(pair_norms_in, pair_norms_out, rtol=rtol, atol=0.0)

    # HELM's (B, S, H, d) layout: positions (S, 1) line the sequence axis up past the head axis.
    x_BSHD = jnp.stack([x, 2.0 * x], axis=2)  # (B, S, 2, d)
    out_BSHD = hope_rotate_space(x_BSHD, positions[:, None], base=base)
    np.testing.assert_allclose(np.asarray(out_BSHD[:, :, 0]), expected, atol=atol)

    # hope rotates the spatial part with this function, then rebuilds time.
    z = _make_hyperboloid_seq(jax.random.PRNGKey(6), batch, seq_len, d).astype(dtype)
    assert jnp.array_equal(hope(z, positions, 1.0)[..., 1:], hope_rotate_space(z[..., 1:], positions))


@pytest.mark.parametrize("low_dtype", [jnp.bfloat16, jnp.float16])
def test_hope_rotate_space_low_precision_computes_in_float32(low_dtype):
    """bf16/f16 input is rotated in float32 and cast back once, as HELM's x.float() ... .to(dtype)."""
    x = jax.random.normal(jax.random.PRNGKey(8), (2, 16, 8), dtype=jnp.float32).astype(low_dtype)
    positions = jnp.arange(16) * 97  # large angles, where a low-precision angle would be visibly off

    out = hope_rotate_space(x, positions)
    expected = hope_rotate_space(x.astype(jnp.float32), positions).astype(low_dtype)

    assert out.dtype == low_dtype
    assert jnp.array_equal(out, expected)


# ============================================================================
# HyperboloidPositionalEncoding Tests
# ============================================================================


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("leading", [(8,), (2, 10)], ids=["rank2", "rank3"])
def test_hypformer_pe_manifold_constraint(c, leading):
    """HypformerPE output lies on the hyperboloid for rank-2 and rank-3 inputs."""
    key = jax.random.PRNGKey(42)
    d = 6  # spatial dim
    in_features = d + 1  # ambient dim
    x = _make_hyperboloid_points(key, (*leading, d), c=c)  # (..., d+1)

    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))
    out = pe(x, c)

    assert out.shape == x.shape
    flat = out.reshape(-1, d + 1)
    is_valid = jax.vmap(hyperboloid.is_in_manifold, in_axes=(0, None))(flat, c)
    assert is_valid.all(), f"Manifold constraint violated for c={c}, shape={leading}"


@pytest.mark.parametrize("c", [0.5, 1.0])
def test_hypformer_pe_output_depends_on_encoding(c):
    """The HyperboloidHTCLinear position encoding must actually enter the output.

    Regression guard for a silent no-op: dropping the ``w_y * y`` term from
    ``lorentz_residual`` leaves ``ave = x``, whose normalization returns ``x``
    unchanged for on-manifold inputs -- the encoding becomes the identity while
    every shape / manifold / gradient test still passes. position_weight=0 is the
    documented "no position contribution" setting and pins the other direction.
    """
    d = 6
    in_features = d + 1
    x = _make_hyperboloid_points(jax.random.PRNGKey(42), (8, d), c=c)

    pe_a = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))
    pe_b = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(7))
    out_a = pe_a(x, c)

    assert not jnp.allclose(out_a, x, atol=1e-5), "positional encoding is a no-op (residual ignores the HTC branch)"
    assert not jnp.allclose(out_a, pe_b(x, c), atol=1e-5), "output is invariant to the HyperboloidHTCLinear weights"

    # position_weight = 0 switches the position contribution off exactly.
    pe_off = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0), position_weight=0.0)
    assert jnp.allclose(pe_off(x, c), x, atol=1e-5)


def test_hypformer_pe_shape_preservation():
    """HypformerPE preserves input shape for various dimensions."""
    key = jax.random.PRNGKey(10)
    for d in [4, 8, 16]:
        in_features = d + 1
        x = _make_hyperboloid_points(key, (5, d), c=1.0)
        pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))
        out = pe(x, 1.0)
        assert out.shape == x.shape, f"Shape mismatch for d={d}"


def test_hypformer_pe_fixed_position_weight():
    """position_weight is a fixed scalar (Hypformer reference), untouched by training.

    The reference keeps position_weight a plain tensor fixed at 1.0; a learnable
    position_weight could be driven below -1, where lorentz_residual returns NaN for a
    spacelike combination and a valid-looking but wrong point for a past-directed one.
    """
    d = 6
    in_features = d + 1
    key = jax.random.PRNGKey(42)
    x = _make_hyperboloid_points(key, (4, d), c=1.0)

    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))
    assert not isinstance(pe.position_weight, nnx.Variable), "position_weight must not be trainable"
    assert pe.position_weight == 1.0

    # A gradient step must leave position_weight untouched.
    optimizer = nnx.Optimizer(pe, optax.adam(1e-2), wrt=nnx.Param)

    def loss_fn(model):
        out = model(x, c=1.0)
        return jnp.sum(out**2)

    _loss, grads = nnx.value_and_grad(loss_fn)(pe)
    optimizer.update(pe, grads)
    assert pe.position_weight == 1.0


def test_hypformer_pe_rejects_negative_position_weight():
    """A negative position_weight can leave the upper hyperboloid sheet."""
    with pytest.raises(ValueError, match="position_weight must be >= 0"):
        HyperboloidPositionalEncoding(dim=7, rngs=nnx.Rngs(0), position_weight=-0.5)


def test_hypformer_pe_custom_position_weight_on_manifold():
    """A custom non-negative position_weight still produces valid hyperboloid points."""
    d = 6
    in_features = d + 1
    key = jax.random.PRNGKey(7)
    x = _make_hyperboloid_points(key, (4, d), c=1.0)

    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0), position_weight=0.3)
    out = pe(x, 1.0)
    for i in range(out.shape[0]):
        assert hyperboloid.is_in_manifold(out[i], 1.0, atol=1e-4)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypformer_pe_param_dtype(dtype):
    """``param_dtype`` reaches the internal HyperboloidHTCLinear, so a float64 model can be built.

    Without the forward the HyperboloidHTCLinear weights are pinned to float32 regardless of the
    requested storage dtype, and ``htc`` casts them down to the input dtype -- silently
    truncating a float64 model to float32 precision.
    """
    d = 6
    in_features = d + 1
    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0), param_dtype=dtype)

    assert pe.htc_linear.kernel[...].dtype == dtype
    assert pe.htc_linear.bias is not None
    assert pe.htc_linear.bias[...].dtype == dtype

    x = _make_hyperboloid_points(jax.random.PRNGKey(3), (4, d), c=1.0).astype(dtype)
    assert pe(x, 1.0).dtype == dtype


def test_hypformer_pe_has_htclinear_params():
    """HypformerPE contains HyperboloidHTCLinear kernel and bias parameters."""
    d = 6
    in_features = d + 1
    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))

    assert hasattr(pe.htc_linear, "kernel")
    assert isinstance(pe.htc_linear.kernel, nnx.Param)
    assert hasattr(pe.htc_linear, "bias")
    assert isinstance(pe.htc_linear.bias, nnx.Param)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypformer_pe_gradient_flow(dtype):
    """Gradients through HypformerPE are finite."""
    key = jax.random.PRNGKey(42)
    d = 6
    in_features = d + 1
    x = _make_hyperboloid_points(key, (4, d), c=1.0).astype(dtype)

    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))

    def loss_fn(model):
        out = model(x, c=1.0)
        return jnp.sum(out**2)

    loss, grads = nnx.value_and_grad(loss_fn)(pe)

    assert jnp.isfinite(loss)
    # Check all parameter gradients are finite
    params = nnx.state(grads, nnx.Param)
    flat_params = jax.tree.leaves(params)
    for p in flat_params:
        assert jnp.isfinite(p).all(), "Non-finite gradient found"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypformer_pe_jit_compatibility(dtype):
    """HypformerPE works under JIT compilation."""
    key = jax.random.PRNGKey(42)
    d = 6
    in_features = d + 1
    x = _make_hyperboloid_points(key, (4, d), c=1.0).astype(dtype)

    pe = HyperboloidPositionalEncoding(dim=in_features, rngs=nnx.Rngs(0))

    @nnx.jit
    def apply_pe(model, x):
        return model(x, c=1.0)

    out_jit = apply_pe(pe, x)
    out_eager = pe(x, 1.0)

    assert jnp.allclose(out_jit, out_eager, atol=1e-6)


# ---------------------------------------------------------------------------
# 2.0 signatures: required arguments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["dim", "rngs"])
def test_positional_encoding_constructor_without_required_argument_raises_type_error(missing):
    kwargs = {"dim": 5, "rngs": nnx.Rngs(0)}
    del kwargs[missing]
    with pytest.raises(TypeError, match=missing):
        HyperboloidPositionalEncoding(**kwargs)


def test_positional_layers_need_c_and_keyword_dim():
    x = _make_hyperboloid_seq(jax.random.PRNGKey(0), 2, 4, 4)
    with pytest.raises(TypeError, match="'c'"):
        HyperboloidPositionalEncoding(dim=5, rngs=nnx.Rngs(0))(x)
    with pytest.raises(TypeError, match="'c'"):
        HyperboloidRoPE(dim=5)(x, jnp.arange(4))
    with pytest.raises(TypeError, match="dim"):
        HyperboloidRoPE()
    with pytest.raises(TypeError):
        HyperboloidRoPE(5)  # keyword-only
    with pytest.raises(TypeError):
        HyperboloidPositionalEncoding(5, rngs=nnx.Rngs(0))  # keyword-only
