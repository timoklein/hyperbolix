"""Tests for HyperboloidFHNNConv2D (Chen et al. 2021 hyperboloid conv layer).

The shared forward / on-manifold / JIT / gradient / tangent-input contract for
every layer in the library lives in ``test_layer_contract.py``; only
HyperboloidFHNNConv2D-specific tests stay here.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import HyperboloidFHNNConv2D, hyperboloid_relu, hyperboloid_tanh


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_time_floor(dtype):
    """Test that FHNN conv time coordinate y0 >= 1/sqrt(c) always holds."""
    key = jax.random.PRNGKey(42)
    manifold = Hyperboloid(dtype=dtype)
    batch_size, height, width, in_channels, out_channels = 2, 4, 4, 3, 3
    c = 1.0

    x = jax.random.normal(key, (batch_size, height, width, in_channels), dtype=dtype) * 0.1
    x_manifold = jax.vmap(jax.vmap(jax.vmap(lambda p: manifold.proj(p, c))))(x)

    rngs = nnx.Rngs(42)
    layer = HyperboloidFHNNConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=2,
        rngs=rngs,
        input_space="manifold",
        pad_mode="edge",
        deterministic=True,
        dtype=manifold.dtype,
    )

    y = layer(x_manifold, c)

    assert (y[..., 0] >= 1.0 / jnp.sqrt(c)).all()


def test_dropout_mode_follows_eval_train_and_view():
    """The constructor default is training mode (``deterministic=False``; 1.7: ``True``), as ``nnx.Dropout``:
    without a call-time flag a layer with a ``dropout_rate`` drops; ``deterministic=True`` in the constructor
    restores the 1.7 layer, and ``train()``/``eval()``/``nnx.view`` switch it."""
    manifold = Hyperboloid(dtype=jnp.float64)
    x = jax.random.normal(jax.random.PRNGKey(42), (2, 4, 4, 3), dtype=jnp.float64) * 0.1
    x_manifold = jax.vmap(jax.vmap(jax.vmap(lambda p: manifold.proj(p, 1.0))))(x)
    kwargs = {"in_channels": 3, "out_channels": 5, "kernel_size": 2, "input_space": "manifold", "dtype": manifold.dtype}
    layer = HyperboloidFHNNConv2D(**kwargs, dropout_rate=0.5, rngs=nnx.Rngs(params=42, dropout=43))
    assert not layer.dropout.deterministic
    y_eval = layer(x_manifold, 1.0, deterministic=True)

    assert not jnp.allclose(layer(x_manifold, 1.0), y_eval, atol=1e-4)  # the default: dropout active
    assert jnp.array_equal(nnx.view(layer, deterministic=True)(x_manifold, c=1.0), y_eval)
    layer.eval()
    assert jnp.array_equal(layer(x_manifold, 1.0), y_eval)
    layer.train()
    assert not jnp.allclose(layer(x_manifold, 1.0), y_eval, atol=1e-4)

    # The 1.7 default, passed explicitly: no dropout until model.train().
    layer_17 = HyperboloidFHNNConv2D(**kwargs, dropout_rate=0.5, deterministic=True, rngs=nnx.Rngs(params=42, dropout=43))
    assert jnp.array_equal(layer_17(x_manifold, 1.0), y_eval)
    layer_17.train()
    assert not jnp.allclose(layer_17(x_manifold, 1.0), y_eval, atol=1e-4)

    # Without a dropout_rate the switch changes nothing.
    assert jnp.array_equal(
        HyperboloidFHNNConv2D(**kwargs, rngs=nnx.Rngs(0))(x_manifold, 1.0),
        HyperboloidFHNNConv2D(**kwargs, deterministic=True, rngs=nnx.Rngs(0))(x_manifold, 1.0),
    )


@pytest.mark.parametrize("c", [0.5, 1.0])
def test_conv_fhnn_1x1_matches_numpy_transcription(c):
    """A 1x1 conv is HCat(single point) = identity followed by the FHNN linear map.

    Value oracle (audit A6-02): the Chen et al. 2021 formulas transcribed in NumPy,

        z  = W x + b,   y0 = exp(s)*sigmoid(z0) + 1/sqrt(c) + eps,
        ys = sqrt(y0^2 - 1/c) * z_s/||z_s||,

    so negating (or zeroing) the spatial branch fails here. Without it the FHNN
    conv only checked the time floor, which a sign flip leaves untouched.
    """
    dtype = jnp.float64
    manifold = Hyperboloid(dtype=dtype)
    batch, height, width, in_channels, out_channels = 2, 3, 3, 4, 5
    eps = 1e-5

    v = jax.random.normal(jax.random.PRNGKey(0), (batch, height, width, in_channels), dtype=dtype) * 0.3
    v = v.at[..., 0].set(0.0)
    x = jax.vmap(jax.vmap(jax.vmap(lambda p: manifold.expmap_0(p, c))))(v)

    layer = HyperboloidFHNNConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=1,
        padding="VALID",
        eps=eps,
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        input_space="manifold",
        pad_mode="edge",
        deterministic=True,
        dtype=manifold.dtype,
    )
    layer.kernel[...] = jax.random.normal(jax.random.PRNGKey(1), (out_channels, in_channels), dtype=dtype) * 0.4
    layer.bias[...] = jax.random.normal(jax.random.PRNGKey(2), (1, out_channels), dtype=dtype) * 0.2

    y = layer(x, c)

    x_NC = np.asarray(x, dtype=np.float64).reshape(-1, in_channels)
    z_NO = x_NC @ np.asarray(layer.kernel[...], dtype=np.float64).T + np.asarray(layer.bias[...], dtype=np.float64)
    z0_N1, zs_ND = z_NO[:, 0:1], z_NO[:, 1:]
    scale = float(layer.scale[...])
    y0_N1 = np.exp(scale) / (1.0 + np.exp(-z0_N1)) + 1.0 / np.sqrt(c) + eps
    ys_ND = np.sqrt(y0_N1**2 - 1.0 / c) * zs_ND / np.linalg.norm(zs_ND, axis=-1, keepdims=True)
    expected = np.concatenate([y0_N1, ys_ND], axis=-1).reshape(batch, height, width, out_channels)

    assert np.allclose(np.asarray(y), expected, atol=1e-11)


@pytest.mark.parametrize("pad_mode", ["edge", "origin"])
def test_pad_mode_matches_padding_by_hand(pad_mode):
    """SAME with ``pad_mode`` equals VALID on the input padded by hand."""
    c = 0.5
    manifold = Hyperboloid(dtype=jnp.float64)
    space = np.random.default_rng(0).standard_normal((2, 5, 6, 3)) * 0.4
    x = jnp.asarray(np.concatenate([np.sqrt(np.sum(space**2, -1, keepdims=True) + 1 / c), space], -1))
    kwargs = {"param_dtype": jnp.float64}  # a fresh nnx.Rngs(0) per layer: the same weights
    conv_kw = {"in_channels": 4, "out_channels": 5, "kernel_size": 3, "input_space": "manifold", "dtype": manifold.dtype}
    same = HyperboloidFHNNConv2D(**conv_kw, padding="SAME", pad_mode=pad_mode, rngs=nnx.Rngs(0), **kwargs)
    valid = HyperboloidFHNNConv2D(**conv_kw, padding="VALID", rngs=nnx.Rngs(0), **kwargs)
    widths = ((0, 0), (1, 1), (1, 1), (0, 0))
    if pad_mode == "edge":
        x_padded = jnp.pad(x, widths, mode="edge")
    else:
        origin = jnp.zeros(4, dtype=x.dtype).at[0].set(1 / np.sqrt(c))
        x_padded = jnp.broadcast_to(origin, (2, 7, 8, 4)).at[:, 1:-1, 1:-1, :].set(x)
    np.testing.assert_allclose(np.asarray(same(x, c)), np.asarray(valid(x_padded, c)), rtol=1e-13, atol=1e-13)


def test_pad_mode_default_is_origin_and_invalid_raises():
    """The 2.0 default is ``"origin"`` (1.7: ``"edge"``); ``pad_mode="edge"`` still gives the 1.7 layer."""
    c = 0.5
    space = np.random.default_rng(0).standard_normal((2, 5, 6, 3)) * 0.4
    x = jnp.asarray(np.concatenate([np.sqrt(np.sum(space**2, -1, keepdims=True) + 1 / c), space], -1), jnp.float32)
    conv_kw = {"in_channels": 4, "out_channels": 5, "kernel_size": 3, "input_space": "manifold"}
    default = HyperboloidFHNNConv2D(**conv_kw, rngs=nnx.Rngs(0))
    edge = HyperboloidFHNNConv2D(**conv_kw, pad_mode="edge", rngs=nnx.Rngs(0))
    assert default.pad_mode == "origin"
    y_default, y_edge = default(x, c), edge(x, c)
    assert jnp.array_equal(y_default, HyperboloidFHNNConv2D(**conv_kw, pad_mode="origin", rngs=nnx.Rngs(0))(x, c))
    assert jnp.array_equal(y_default[:, 1:-1, 1:-1], y_edge[:, 1:-1, 1:-1])  # the interior reads no padding
    assert not jnp.allclose(y_default, y_edge)
    valid = HyperboloidFHNNConv2D(**conv_kw, padding="VALID", rngs=nnx.Rngs(0))
    x_edge = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    np.testing.assert_allclose(np.asarray(y_edge), np.asarray(valid(x_edge, c)), rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="pad_mode"):
        HyperboloidFHNNConv2D(**conv_kw, pad_mode="zeros", rngs=nnx.Rngs(0))


# --------------------------------------------------------------------------- #
# Native convolution (dropout inactive) against the patch path
# --------------------------------------------------------------------------- #
# (kernel, stride, padding, pad_mode, (H, W)): odd/even and non-square kernels, stride 1 and 2,
# SAME and VALID, both pad modes, non-square inputs.
FHNN_NATIVE_GEOMETRIES = [
    (3, 1, "SAME", "edge", (5, 6)),
    (3, 1, "SAME", "origin", (5, 6)),
    (3, 2, "SAME", "origin", (7, 6)),
    (2, 1, "SAME", "edge", (5, 4)),
    ((2, 3), (2, 1), "SAME", "origin", (6, 5)),
    (3, 1, "VALID", "edge", (5, 6)),
    ((2, 2), (2, 2), "VALID", "origin", (6, 7)),
]


def _geometry_id(geometry):
    kernel, stride, padding, pad_mode, (height, width) = geometry
    return f"k{kernel}-s{stride}-{padding}-{pad_mode}-{height}x{width}"


def _image(shape, c, dtype, seed=0, scale=0.4):
    space = np.random.default_rng(seed).standard_normal((*shape[:-1], shape[-1] - 1)) * scale
    time = np.sqrt(np.sum(space**2, axis=-1, keepdims=True) + 1.0 / c)
    return jnp.asarray(np.concatenate([time, space], axis=-1), dtype=dtype)


def _max_rel_diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _fhnn_conv(geometry, dtype, seed=0, **kwargs):
    kernel, stride, padding, pad_mode, _ = geometry
    conv = HyperboloidFHNNConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=kernel,
        input_space="manifold",
        dtype=dtype,
        rngs=nnx.Rngs(params=seed, dropout=seed + 100),
        stride=stride,
        padding=padding,
        pad_mode=pad_mode,
        param_dtype=dtype,
        **kwargs,
    )
    # The init zeroes the kernel's time column and the bias: give both weight, so the native
    # path's time and bias terms are exercised.
    rng = np.random.default_rng(seed + 7)
    conv.kernel[...] = conv.kernel[...].at[:, 0].set(jnp.asarray(rng.uniform(-0.3, 0.3, 6), dtype=dtype))
    conv.bias[...] = jnp.asarray(rng.uniform(-0.2, 0.2, (1, 6)), dtype=dtype)
    return conv


@pytest.mark.parametrize("geometry", FHNN_NATIVE_GEOMETRIES, ids=_geometry_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_native_matches_patch_path(geometry, dtype):
    """The native convolution gives the patch-path output: float64 to 1e-12, float32 to rounding.

    Both paths run under matmul precision "highest": the patch path's weight GEMM follows the JAX default on
    purpose (TF32 on an A100, ~1e-4 relative), and this test is about the two paths computing the same
    function, not about the precision mode. A no-op on CPU.
    """
    c = 0.7
    conv = _fhnn_conv(geometry, dtype)
    x = _image((2, *geometry[4], 4), c, dtype)
    with jax.default_matmul_precision("highest"):
        got, expected = conv(x, c), conv._patch_forward(x, c, None)
    assert got.dtype == expected.dtype == dtype and got.shape == expected.shape
    assert _max_rel_diff(got, expected) <= (1e-12 if dtype == jnp.float64 else 2e-6)


def test_native_path_is_taken_unless_dropout_is_active(monkeypatch):
    """Which configurations take the native path (all but active dropout, an activation included), and that a
    deterministic dropout agrees with no dropout."""
    c, dtype = 0.7, jnp.float64
    geometry = FHNN_NATIVE_GEOMETRIES[1]
    x = _image((2, *geometry[4], 4), c, dtype)
    plain = _fhnn_conv(geometry, dtype)
    # Same seed: the same weights. Built deterministic (the default is training mode).
    with_dropout = _fhnn_conv(geometry, dtype, dropout_rate=0.3, deterministic=True)
    with_activation = _fhnn_conv(geometry, dtype, activation=jnp.tanh)

    calls = []
    native = HyperboloidFHNNConv2D._native_forward
    monkeypatch.setattr(HyperboloidFHNNConv2D, "_native_forward", lambda self, *a: calls.append("native") or native(self, *a))
    y_plain = plain(x, c)
    y_det = with_dropout(x, c)  # deterministic from the constructor
    y_det_call = with_dropout(x, c, deterministic=True)
    y_act = with_activation(x, c)
    assert calls == ["native"] * 4
    np.testing.assert_array_equal(np.asarray(y_det), np.asarray(y_plain))
    np.testing.assert_array_equal(np.asarray(y_det_call), np.asarray(y_plain))
    assert np.all(np.isfinite(np.asarray(y_act)))

    calls.clear()
    y_drop = with_dropout(x, c, deterministic=False)
    nnx.view(with_dropout, deterministic=False)(x, c)
    assert calls == []  # active dropout keeps the patch path
    assert not np.allclose(np.asarray(y_drop), np.asarray(y_plain), atol=1e-4)
    # The patch path with dropout off is the native value to rounding.
    assert _max_rel_diff(with_dropout._patch_forward(x, c, True), y_plain) <= 1e-12


def _shifted_tanh(z):
    """An elementwise activation with f(0) != 0: the origin padding must go through it as in the patch path."""
    return jnp.tanh(z) + 0.25


FHNN_ACTIVATIONS = [jax.nn.relu, jnp.tanh, jax.nn.gelu, jax.nn.softplus, _shifted_tanh]


@pytest.mark.parametrize("activation", FHNN_ACTIVATIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("geometry", [FHNN_NATIVE_GEOMETRIES[i] for i in (0, 2, 4, 6)], ids=_geometry_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_native_with_activation_matches_patch_path(geometry, dtype, activation):
    """With an elementwise activation the native path gives the patch-path output: float64 to 1e-12, float32
    to rounding. The activation acts on every HCat coordinate, the padding (edge or origin) included."""
    c = 0.7
    conv = _fhnn_conv(geometry, dtype, activation=activation)
    x = _image((2, *geometry[4], 4), c, dtype)
    with jax.default_matmul_precision("highest"):
        got, expected = conv(x, c), conv._patch_forward(x, c, None)
    assert got.dtype == expected.dtype == dtype and got.shape == expected.shape
    assert _max_rel_diff(got, expected) <= (1e-12 if dtype == jnp.float64 else 2e-6)


@pytest.mark.parametrize(
    "activation",
    [
        functools.partial(hyperboloid_relu, c=0.7),
        functools.partial(hyperboloid_tanh, c=0.7),
        jax.nn.softmax,
        lambda z: z / jnp.linalg.norm(z, axis=-1, keepdims=True),
        lambda z: z - jnp.mean(z, axis=0),
        lambda z: jnp.sort(z, axis=-1),
        lambda z: jax.lax.cummax(z, axis=z.ndim - 1),
        lambda z: jnp.maximum(z, z[..., :1]),
    ],
    ids=[
        "hyperboloid_relu",
        "hyperboloid_tanh",
        "softmax",
        "normalize_last_axis",
        "center_first_axis",
        "sort_last_axis",
        "cummax_last_axis",
        "max_with_first_entry",
    ],
)
def test_non_elementwise_activation_raises(activation):
    """An activation that is not elementwise raises at construction: the native path applies it to the padded
    spatial map and to the time coordinate separately, so a function of the whole point (a hyperboloid
    activation, a softmax, a normalization) would give a different layer, O(1) off, without an error, and
    train and eval would compute different functions (active dropout keeps the patch path)."""
    with pytest.raises(ValueError, match="elementwise"):
        _fhnn_conv(FHNN_NATIVE_GEOMETRIES[0], jnp.float32, activation=activation)


@pytest.mark.parametrize(
    "activation",
    [jax.nn.relu, jnp.tanh, jax.nn.gelu, jax.nn.softplus, functools.partial(jax.nn.leaky_relu, negative_slope=0.1)],
    ids=["relu", "tanh", "gelu", "softplus", "leaky_relu_partial"],
)
def test_elementwise_activation_accepted(activation):
    """Common elementwise activations pass the construction-time check."""
    conv = _fhnn_conv(FHNN_NATIVE_GEOMETRIES[0], jnp.float32, activation=activation)
    assert conv.activation is activation


def test_elementwise_check_skips_activation_closing_over_a_tracer():
    """An elementwise activation that closes over a traced value (a leaky-ReLU slope traced by jit) cannot be
    evaluated at construction: the check is skipped instead of rejecting it as not elementwise, and the layer
    computes the patch-path value."""
    geometry = FHNN_NATIVE_GEOMETRIES[0]
    x = _image((2, *geometry[4], 4), 0.7, jnp.float32)

    def build_and_apply(slope, x):
        activation = functools.partial(jax.nn.leaky_relu, negative_slope=slope)
        conv = HyperboloidFHNNConv2D(
            in_channels=4, out_channels=6, kernel_size=3, input_space="manifold", rngs=nnx.Rngs(0), activation=activation
        )
        return conv(x, 0.7)

    got = jax.jit(build_and_apply)(jnp.asarray(0.1, dtype=jnp.float32), x)
    expected = build_and_apply(0.1, x)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-5, atol=1e-6)


def test_elementwise_check_chains_other_errors():
    """An activation that fails for a reason other than tracing raises ValueError with the cause chained."""

    def broken(z):
        raise RuntimeError("broken activation")

    with pytest.raises(ValueError, match="elementwise") as info:
        _fhnn_conv(FHNN_NATIVE_GEOMETRIES[0], jnp.float32, activation=broken)
    assert isinstance(info.value.__cause__, RuntimeError)


def test_elementwise_check_runs_under_tracing():
    """The construction-time check also works when the layer is built abstractly or under jit."""
    geometry = FHNN_NATIVE_GEOMETRIES[0]

    def build(activation):
        return HyperboloidFHNNConv2D(
            in_channels=4, out_channels=6, kernel_size=3, input_space="manifold", rngs=nnx.Rngs(0), activation=activation
        )

    abstract = nnx.eval_shape(lambda: build(jax.nn.relu))
    assert abstract.activation is jax.nn.relu
    with pytest.raises(ValueError, match="elementwise"):
        nnx.eval_shape(lambda: build(jax.nn.softmax))
    x = _image((2, *geometry[4], 4), 0.7, jnp.float32)
    out = jax.jit(lambda x: build(jax.nn.gelu)(x, 0.7))(x)
    assert np.all(np.isfinite(np.asarray(out)))


@pytest.mark.parametrize("activation", [jax.nn.relu, _shifted_tanh], ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_native_with_activation_gradients_match_patch_path(dtype, activation):
    """d/dx, d/d(kernel, bias, scale) and d/dc with an activation equal those of the patch path."""
    geometry = FHNN_NATIVE_GEOMETRIES[2]
    c = jnp.asarray(0.7, dtype=dtype)
    conv = _fhnn_conv(geometry, dtype, activation=activation)
    x = _image((2, *geometry[4], 4), 0.7, dtype)
    graphdef, params = nnx.split(conv)
    probe = jnp.asarray(np.random.default_rng(5).standard_normal(conv(x, c).shape), dtype=dtype)

    def grads(forward):
        def loss(params, x, c):
            return jnp.sum(forward(nnx.merge(graphdef, params), x, c) * probe)

        return jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(params, x, c)

    with jax.default_matmul_precision("highest"):
        g_new = grads(lambda m, x, c: m(x, c))
        g_old = grads(lambda m, x, c: m._patch_forward(x, c, None))
    tol = 1e-11 if dtype == jnp.float64 else 2e-5
    for new, old in zip(jax.tree.leaves(g_new), jax.tree.leaves(g_old), strict=True):
        assert np.all(np.isfinite(np.asarray(new)))
        assert _max_rel_diff(new, old) <= tol


@pytest.mark.parametrize("geometry", FHNN_NATIVE_GEOMETRIES[:3] + FHNN_NATIVE_GEOMETRIES[6:], ids=_geometry_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_native_gradients_match_patch_path(geometry, dtype):
    """d/dx, d/d(kernel, bias, scale) and d/dc of a weighted output sum equal those of the patch path.

    Both paths run under matmul precision "highest": the patch path's weight GEMM follows the JAX default on
    purpose (TF32 on an A100, ~1e-4 relative), and this test is about the two paths computing the same
    function, not about the precision mode. A no-op on CPU.
    """
    c = jnp.asarray(0.7, dtype=dtype)
    conv = _fhnn_conv(geometry, dtype)
    x = _image((2, *geometry[4], 4), 0.7, dtype)
    graphdef, params = nnx.split(conv)
    probe = jnp.asarray(np.random.default_rng(5).standard_normal(conv(x, c).shape), dtype=dtype)

    def grads(forward):
        def loss(params, x, c):
            return jnp.sum(forward(nnx.merge(graphdef, params), x, c) * probe)

        return jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(params, x, c)  # jit: the training case

    with jax.default_matmul_precision("highest"):  # set while the jitted gradients are traced
        g_new = grads(lambda m, x, c: m(x, c))
        g_old = grads(lambda m, x, c: m._patch_forward(x, c, None))
    tol = 1e-11 if dtype == jnp.float64 else 2e-5
    for new, old in zip(jax.tree.leaves(g_new), jax.tree.leaves(g_old), strict=True):
        assert np.all(np.isfinite(np.asarray(new)))
        assert _max_rel_diff(new, old) <= tol


def test_native_jit_and_vmap_over_parameters():
    """A vmap over stacked parameter sets (a grouped convolution) compiles and matches each set alone."""
    c, dtype = 0.7, jnp.float64
    geometry = FHNN_NATIVE_GEOMETRIES[1]
    convs = [_fhnn_conv(geometry, dtype, seed=s) for s in range(3)]
    graphdef = nnx.split(convs[0])[0]
    stacked = jax.tree.map(lambda *a: jnp.stack(a), *[nnx.split(m)[1] for m in convs])
    x = _image((2, *geometry[4], 4), c, dtype)

    batched = jax.jit(jax.vmap(lambda p: nnx.merge(graphdef, p)(x, c)))(stacked)
    for i, conv in enumerate(convs):
        assert _max_rel_diff(batched[i], conv._patch_forward(x, c, None)) <= 1e-12
    xs = jnp.stack([_image((2, *geometry[4], 4), c, dtype, seed=s) for s in range(3)])
    both = jax.jit(jax.vmap(lambda p, x: nnx.merge(graphdef, p)(x, c)))(stacked, xs)
    for i, conv in enumerate(convs):
        assert _max_rel_diff(both[i], conv._patch_forward(xs[i], c, None)) <= 1e-12


@pytest.mark.parametrize("bad", [np.inf, np.nan])
@pytest.mark.parametrize("pad_mode", ["origin", "edge"])
def test_non_finite_time_coordinate_stays_non_finite(bad, pad_mode):
    """An inf or NaN time coordinate in one pixel makes every output that reads it NaN, as with `hcat`.

    At init the kernel's time column is zero, and 0 * NaN is still NaN: the default layer is loud too.
    """
    c, dtype = 1.0, jnp.float32
    conv = HyperboloidFHNNConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        pad_mode=pad_mode,
        input_space="manifold",
        deterministic=True,
        dtype=dtype,
    )
    x = _image((1, 5, 5, 4), c, dtype).at[0, 2, 2, 0].set(bad)
    got, expected = np.asarray(conv(x, c)), np.asarray(conv._patch_forward(x, c, None))
    reads_bad = np.zeros((5, 5), dtype=bool)
    reads_bad[1:4, 1:4] = True  # the 3x3 windows (stride 1, SAME) that contain pixel (2, 2)
    assert np.all(np.isnan(got[0][reads_bad]))
    assert np.all(np.isfinite(got[0][~reads_bad]))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))


def test_native_rounds_like_patch_path_in_bfloat16():
    """In bfloat16 the native path rounds close to the one matmul it replaces.

    Splitting `hcat(patch) @ W` into a convolution plus a time term, and the patch's squared norm
    into a per-pixel and a per-window sum, added bfloat16 roundings of terms that cancel. The window
    sums now run in float32 and are rounded once, as `hcat`'s sum is, and the time term is added to
    the convolution in float32: one extra rounding instead of two. On this input (CPU) the share of
    outputs bitwise equal to the patch path rose from 0.70 to 0.97.
    """
    c, dtype = 0.7, jnp.bfloat16
    conv = HyperboloidFHNNConv2D(
        in_channels=9,
        out_channels=12,
        kernel_size=3,
        rngs=nnx.Rngs(params=0, dropout=1),
        param_dtype=dtype,
        input_space="manifold",
        pad_mode="edge",
        deterministic=True,
        dtype=dtype,
    )
    rng = np.random.default_rng(7)
    conv.kernel[...] = conv.kernel[...].at[:, 0].set(jnp.asarray(rng.uniform(-0.3, 0.3, 12), dtype=dtype))
    conv.bias[...] = jnp.asarray(rng.uniform(-0.2, 0.2, (1, 12)), dtype=dtype)
    x = _image((4, 8, 8, 9), c, dtype, scale=1.0)
    got, expected = conv(x, c), conv._patch_forward(x, c, None)
    assert got.dtype == expected.dtype == dtype
    bit_equal = float(np.mean(np.asarray(got.view(jnp.uint16)) == np.asarray(expected.view(jnp.uint16))))
    assert bit_equal >= 0.85
    assert _max_rel_diff(got, expected) <= 2.0**-7


# --------------------------------------------------------------------------- #
# 2.0 signatures: keyword-only constructors, required arguments, curvature required at call time
# --------------------------------------------------------------------------- #
# (class, constructor keywords without rngs, input shape, required constructor arguments)
_SIGNATURE_CASES = {
    "fhnn_conv": (
        HyperboloidFHNNConv2D,
        {"in_channels": 4, "out_channels": 5, "kernel_size": 3, "input_space": "manifold"},
        (2, 4, 4, 4),
        ("in_channels", "out_channels", "kernel_size", "input_space", "rngs"),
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
