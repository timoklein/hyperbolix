"""Tests for PVConv2D (Proper Velocity conv, Chen et al. 2026, Sec 5.3).

The shared forward / on-manifold / JIT / gradient / tangent-input contract for
every layer in the library lives in ``test_layer_contract.py``; only
PVConv2D-specific tests stay here.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import ProperVelocity
from hyperbolix.nn import PVConv2D, PVLinear


def _manifold(dtype: jnp.dtype) -> ProperVelocity:
    return ProperVelocity(dtype=dtype)


def _manifold_input(dtype: jnp.dtype, shape: tuple[int, ...], seed: int = 0) -> jnp.ndarray:
    """Gaussian samples: valid PV points (PV is unconstrained)."""
    return jax.random.normal(jax.random.PRNGKey(seed), shape, dtype=dtype) * 0.3


def _pv_fc_reference(x_BI, kernel_OI, bias_O1, c, inner_activation=None):
    """NumPy transcription of the PV FC forward (Chen et al. 2026, Eq. 19 + Eq. 22).

    Independent of the library:

        beta_inv(x) = sqrt(1 + c*||x||^2)
        v_k(x)      = (||z_k||/sqrt(c)) * asinh( cosh(sqrt(c) r_k)*sqrt(c)/||z_k||*<x, z_k>
                                                 - sinh(sqrt(c) r_k)*beta_inv(x) )   (Eq. 19)
        y_k         = sinh(sqrt(c) * sigma(v_k(x))) / sqrt(c)                        (Eq. 22)

    Duplicated from ``test_pv_linear`` so this file's mutation coverage stands alone.
    """
    x_BI = np.asarray(x_BI, dtype=np.float64)
    z_OI = np.asarray(kernel_OI, dtype=np.float64)
    r_O1 = np.asarray(bias_O1, dtype=np.float64)
    sqrt_c = np.sqrt(c)

    z_norm_1O = np.linalg.norm(z_OI, axis=-1)[None, :]
    sqrt_cr_1O = sqrt_c * r_O1.T
    beta_inv_B1 = np.sqrt(1.0 + c * np.sum(x_BI**2, axis=-1, keepdims=True))

    asinh_arg_BO = np.cosh(sqrt_cr_1O) * (sqrt_c / z_norm_1O) * (x_BI @ z_OI.T) - np.sinh(sqrt_cr_1O) * beta_inv_B1
    v_BO = (z_norm_1O / sqrt_c) * np.arcsinh(asinh_arg_BO)
    if inner_activation is not None:
        v_BO = inner_activation(v_BO)
    return np.sinh(sqrt_c * v_BO) / sqrt_c


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pv_conv_tangent_matches_manual_lift(dtype):
    """input_space='tangent' must equal manual expmap_0 + input_space='manifold'."""
    batch_size, height, width, in_channels, out_channels = 2, 4, 4, 3, 4
    manifold = _manifold(dtype)
    v = _manifold_input(dtype, (batch_size, height, width, in_channels))

    # Manually lift per-pixel.
    v_flat = v.reshape(-1, in_channels)
    x_flat = jax.vmap(manifold.expmap_0, in_axes=(0, None))(v_flat, 1.0)
    x = x_flat.reshape(v.shape)

    manifold_layer = PVConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=3,
        rngs=nnx.Rngs(7),
        input_space="manifold",
        dtype=manifold.dtype,
    )
    tangent_layer = PVConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=3,
        rngs=nnx.Rngs(7),
        input_space="tangent",
        dtype=manifold.dtype,
    )

    y_manual = manifold_layer(x, 1.0)
    y_tangent = tangent_layer(v, 1.0)

    atol = 1e-5 if dtype == jnp.float32 else 1e-10
    assert jnp.allclose(y_manual, y_tangent, atol=atol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pv_conv_init_default_he(dtype):
    """Default kernel init is He(fan_in); bias is uniform U(-1e-3, 1e-3).

    Default changed from the paper's z ~ N(0, 1e-2) to He scaling so deep
    fully-hyperbolic PV conv stacks preserve variance under ReLU. Use the
    ``init_scale`` override to restore the paper recipe.
    """
    in_channels, out_channels, kernel_size = 3, 4, 3
    rngs = nnx.Rngs(42)
    layer = PVConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        rngs=rngs,
        input_space="manifold",
        dtype=_manifold(dtype).dtype,
    )

    kernel = layer.kernel[...]
    bias = layer.bias[...]

    concat_dim = kernel_size * kernel_size * in_channels
    assert kernel.shape == (out_channels, concat_dim)
    assert bias.shape == (out_channels, 1)
    # He default: std ≈ sqrt(2/concat_dim). For fan_in=27, target std ≈ 0.272.
    expected_std = (2.0 / concat_dim) ** 0.5
    empirical_std = float(jnp.std(kernel))
    assert 0.5 * expected_std < empirical_std < 1.5 * expected_std, (
        f"kernel std {empirical_std:.3e} not within 0.5x..1.5x He target {expected_std:.3e}"
    )
    # Uniform |bias| <= 1e-3.
    assert jnp.max(jnp.abs(bias)) <= 1e-3


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pv_conv_init_paper_override(dtype):
    """``init_scale=1e-2`` reproduces the paper's PVManifoldMLR recipe."""
    in_channels, out_channels, kernel_size = 3, 4, 3
    rngs = nnx.Rngs(42)
    layer = PVConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        rngs=rngs,
        init_scale=1e-2,
        input_space="manifold",
        dtype=_manifold(dtype).dtype,
    )

    kernel = layer.kernel[...]
    # std ~ 1e-2 → each entry well within |0.1| for 42-seeded RNG.
    assert jnp.max(jnp.abs(kernel)) < 0.1, f"kernel too large for std=1e-2 override: max={jnp.max(jnp.abs(kernel))}"


@pytest.mark.parametrize("c", [0.5, 1.0])
@pytest.mark.parametrize("inner_activation", [None, jnp.tanh], ids=["no_inner_act", "tanh_inner_act"])
def test_pv_conv_1x1_matches_eq22_transcription(c, inner_activation):
    """A 1x1 conv is the PV FC applied per pixel: Chen et al. 2026 Eq. 19 + Eq. 22 in NumPy.

    Value oracle (audit A9-07). Pins the outer ``sinh`` of Eq. 22, which every
    previous test in this file (shape, finiteness, on-manifold -- PV is
    unconstrained, so that check is vacuous) left free, and also pins the
    ``inner_activation`` position: inside the sinh, applied to the Eq. 19 margin.
    """
    dtype = jnp.float64
    batch, height, width, in_channels, out_channels = 2, 3, 3, 4, 5

    x = jax.random.normal(jax.random.PRNGKey(0), (batch, height, width, in_channels), dtype=dtype) * 0.5
    layer = PVConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=1,
        padding="VALID",
        rngs=nnx.Rngs(42),
        activation=inner_activation,
        param_dtype=dtype,
        input_space="manifold",
        dtype=_manifold(dtype).dtype,
    )
    layer.kernel[...] = jax.random.normal(jax.random.PRNGKey(1), (out_channels, in_channels), dtype=dtype)
    layer.bias[...] = jax.random.normal(jax.random.PRNGKey(2), (out_channels, 1), dtype=dtype) * 0.3

    y = layer(x, c)

    np_activation = np.tanh if inner_activation is not None else None
    expected = _pv_fc_reference(
        np.asarray(x).reshape(-1, in_channels), layer.kernel[...], layer.bias[...], c, inner_activation=np_activation
    ).reshape(batch, height, width, out_channels)

    assert np.allclose(np.asarray(y), expected, atol=1e-11)
    # The outer sinh must be doing visible work here (it is what a "sinh deleted"
    # mutation removes, and asinh(sqrt(c)*y)/sqrt(c) recovers the bare margin v).
    v_of_y = np.arcsinh(np.sqrt(c) * expected) / np.sqrt(c)
    assert np.max(np.abs(expected - v_of_y)) > 0.02


def test_pv_conv_different_curvatures():
    """Curvature reaches the forward: the three outputs are pairwise different."""
    dtype = jnp.float64
    batch_size, height, width, in_channels, out_channels = 2, 4, 4, 3, 3
    manifold = _manifold(dtype)
    x = _manifold_input(dtype, (batch_size, height, width, in_channels))

    layer = PVConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=2,
        rngs=nnx.Rngs(42),
        param_dtype=dtype,
        input_space="manifold",
        dtype=manifold.dtype,
    )
    cs = (0.1, 1.0, 2.0)
    outputs = [layer(x, c) for c in cs]

    for c, y in zip(cs, outputs, strict=True):
        assert jnp.isfinite(y).all()
        assert bool(jax.vmap(partial(manifold.is_in_manifold, c=c))(y.reshape(-1, out_channels)).all())
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            assert not jnp.allclose(outputs[i], outputs[j], atol=1e-8)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pv_conv_chained_with_activation(dtype):
    """Chain two PV convs with relu applied directly on PV points (Sec 5.3)."""
    manifold = _manifold(dtype)
    batch_size, height, width = 2, 8, 8
    c = 1.0

    x = _manifold_input(dtype, (batch_size, height, width, 3))

    conv1 = PVConv2D(
        in_channels=3, out_channels=8, kernel_size=3, stride=2, rngs=nnx.Rngs(42), input_space="manifold", dtype=manifold.dtype
    )
    conv2 = PVConv2D(
        in_channels=8,
        out_channels=16,
        kernel_size=3,
        stride=2,
        rngs=nnx.Rngs(43),
        input_space="manifold",
        dtype=manifold.dtype,
    )

    y = conv1(x, c)
    y = jax.nn.relu(y)
    y = conv2(y, c)
    y = jax.nn.relu(y)

    expected_h = (height + 1) // 2
    expected_h2 = (expected_h + 1) // 2
    assert y.shape == (batch_size, expected_h2, expected_h2, 16)
    assert jnp.isfinite(y).all()

    def loss_fn(m1, m2):
        h = m1(x, c)
        h = jax.nn.relu(h)
        h = m2(h, c)
        return jnp.sum(h**2)

    loss, (grads1, grads2) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(conv1, conv2)
    assert jnp.isfinite(loss)
    assert jnp.isfinite(grads1.kernel[...]).all()
    assert jnp.isfinite(grads2.kernel[...]).all()


def test_pv_conv_rejects_bad_padding():
    with pytest.raises(ValueError, match="padding"):
        PVConv2D(
            in_channels=3,
            out_channels=4,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            padding="REFLECT",
            input_space="manifold",
            dtype=_manifold(jnp.float32).dtype,
        )


def test_pv_conv_rejects_bad_input_space():
    with pytest.raises(ValueError, match="input_space"):
        PVConv2D(
            in_channels=3,
            out_channels=4,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            input_space="nope",
            dtype=_manifold(jnp.float32).dtype,
        )


def test_pv_conv_requires_its_arguments():
    """Each required constructor argument has no default, the constructor takes no positional
    argument and no manifold, and a call without ``c`` raises ``TypeError``."""
    required = {"in_channels": 3, "out_channels": 4, "kernel_size": 3, "input_space": "manifold", "rngs": nnx.Rngs(0)}
    for name in required:
        with pytest.raises(TypeError):
            PVConv2D(**{k: v for k, v in required.items() if k != name})
    with pytest.raises(TypeError):
        PVConv2D(*required.values())
    with pytest.raises(TypeError):
        PVConv2D(_manifold(jnp.float32), **required)
    layer = PVConv2D(**required)
    with pytest.raises(TypeError):
        layer(jnp.zeros((1, 4, 4, 3), jnp.float32))


@pytest.mark.parametrize("input_space", ["manifold", "tangent"])
def test_pv_conv_computes_in_its_dtype(input_space):
    """float64 input with ``dtype=float32``: the patches and the output are float32, equal to the
    float32 input (the layer's dtype decides)."""
    layer = PVConv2D(
        in_channels=3, out_channels=4, kernel_size=3, rngs=nnx.Rngs(0), input_space=input_space, dtype=jnp.float32
    )
    x64 = 0.5 * jax.random.normal(jax.random.PRNGKey(0), (2, 5, 5, 3), dtype=jnp.float64)
    out = layer(x64, 1.0)
    assert out.dtype == jnp.float32
    assert jnp.array_equal(out, layer(x64.astype(jnp.float32), 1.0))


@pytest.mark.parametrize(
    "make",
    [
        lambda **kw: PVConv2D(in_channels=2, out_channels=3, kernel_size=2, input_space="tangent", **kw),
        lambda **kw: PVLinear(in_dim=4, out_dim=3, input_space="tangent", **kw),
    ],
    ids=["conv", "linear"],
)
@pytest.mark.parametrize("param_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("as_scalar", [np.float64, partial(jnp.asarray, dtype=jnp.float64)], ids=["np", "jnp"])
def test_pv_init_scale_never_promotes_the_kernel(make, param_dtype, as_scalar):
    """A strongly typed float64 ``init_scale`` (here under x64) gives the kernel of the Python float:
    same dtype (``param_dtype``) and same bits."""
    reference = make(rngs=nnx.Rngs(0), param_dtype=param_dtype, init_scale=0.3).kernel[...]
    kernel = make(rngs=nnx.Rngs(0), param_dtype=param_dtype, init_scale=as_scalar(0.3)).kernel[...]
    assert reference.dtype == kernel.dtype == jnp.dtype(param_dtype)
    assert jnp.array_equal(kernel, reference)
