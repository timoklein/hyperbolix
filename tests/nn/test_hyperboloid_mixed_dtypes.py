"""Mixed-dtype regressions of the hyperboloid layers (hyperbolix 1.6.0).

Each test pins one way a parameter, curvature or state dtype used to leak into a hyperboloid
layer's arithmetic:

- parameter-derived quantities (FGG's spacelike ``V``, the weight-norm kernel, the residual's
  softplus/exp weights) computed in ``param_dtype`` and only then cast to the input dtype, so
  float32 parameters cost a float64 input nine digits and bfloat16 parameters rounded a float32
  ``V`` to bfloat16;
- wrapped Flax modules (``nnx.LayerNorm``, ``nnx.RMSNorm``, ``nnx.BatchNorm``, ``nnx.Conv``,
  ``nnx.Linear``) promoting a bfloat16 input to their float32 parameters, and a float32 input to
  float64 parameters;
- ``1/c`` (or ``c_in/c_out``) evaluated in a float32 curvature's dtype before the cast to a float64
  input;
- float32 hard-coded where the layer's own dtype belongs;
- bfloat16 running statistics and routing biases whose small EMA/sign updates round away.

Each comparison is against the same layer evaluated with its parameters (or curvature) cast
exactly to the wider dtype, so the parameter values are identical and only the arithmetic dtype
differs.

Dimension key:
  B batch  H height  W width  A ambient dim  D spatial dim  E experts
"""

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
    HyperboloidFHCNNLinear,
    HyperboloidFHNNLinear,
    HyperboloidHRCBatchNorm,
    HyperboloidHRCConv2D,
    HyperboloidHRCLayerNorm,
    HyperboloidHRCRMSNorm,
    HyperboloidResidual,
    HyperPPFeatureScaling,
    build_spacelike_V,
    extract_patches,
    hyperboloid_residual,
    hyperboloid_scale,
    spatial_to_hyperboloid,
)
from hyperbolix.nn._helpers import quotient_in_input_dtype
from hyperbolix.nn.hyperboloid_moe import HyperboloidMoE, HyperboloidMoEGate
from hyperbolix.utils.curvature import LearnableCurvature
from hyperbolix.utils.math_utils import asinh
from hyperbolix.utils.precision import MATMUL_PRECISION

jax.config.update("jax_enable_x64", True)

F32, F64, BF16 = jnp.float32, jnp.float64, jnp.bfloat16
C_VAL = 0.3


def _points(shape, c=C_VAL, dtype=F64, scale=0.5, seed=0):
    """Hyperboloid points of shape ``(*shape[:-1], A)``, time rebuilt in float64, then cast."""
    rng = np.random.default_rng(seed)
    space = rng.standard_normal((*shape[:-1], shape[-1] - 1)) * scale
    time = np.sqrt(np.sum(space**2, axis=-1, keepdims=True) + 1.0 / c)
    return jnp.asarray(np.concatenate([time, space], axis=-1), dtype=dtype)


def _cast_state(layer, dtype):
    """A copy of ``layer`` with every floating Variable cast to ``dtype`` (values kept exactly)."""
    graphdef, state = nnx.split(layer)
    state = jax.tree.map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, state)
    return nnx.merge(graphdef, state)


def _max_rel_err(out, ref):
    out, ref = np.asarray(out, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    return float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))


# ---------------------------------------------------------------------------
# Parameter-derived quantities are computed in the wider of the parameter and input dtypes
# ---------------------------------------------------------------------------


def _fgg_linear(pd):
    return HyperboloidFGGLinear(in_dim=9, out_dim=7, rngs=nnx.Rngs(0), init_bias=0.3, param_dtype=pd, init_gain=1.0)


def _fgg_linear_weight_norm(pd):
    return HyperboloidFGGLinear(
        in_dim=9, out_dim=7, rngs=nnx.Rngs(0), init_bias=0.3, use_weight_norm=True, param_dtype=pd, init_gain=1.0
    )


def _fgg_conv(pd, manifold_dtype):
    return HyperboloidFGGConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        init_bias=0.3,
        param_dtype=pd,
        init_gain=1.0,
        dtype=manifold_dtype,
    )


def _fgg_conv_weight_norm(pd, manifold_dtype):
    return HyperboloidFGGConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        init_bias=0.3,
        use_weight_norm=True,
        param_dtype=pd,
        init_gain=1.0,
        dtype=manifold_dtype,
    )


def _residual(pd, parameterization):
    return HyperboloidResidual(
        init_w_y=0.7, scale=True, learnable_scale=True, init_gamma=1.3, scale_parameterization=parameterization, param_dtype=pd
    )


# name -> (build(param_dtype, input_dtype), call(layer, x))
D2_CASES = {
    "FGGLinear": (lambda pd, xd: _fgg_linear(pd), lambda layer, x: layer(x[:, 0, 0], C_VAL)),
    "FGGLinear[weight_norm]": (lambda pd, xd: _fgg_linear_weight_norm(pd), lambda layer, x: layer(x[:, 0, 0], C_VAL)),
    "FGGConv2D": (lambda pd, xd: _fgg_conv(pd, xd), lambda layer, x: layer(x[..., :4], C_VAL)),
    "FGGConv2D[weight_norm]": (lambda pd, xd: _fgg_conv_weight_norm(pd, xd), lambda layer, x: layer(x[..., :4], C_VAL)),
    "FGGLorentzMLR": (
        lambda pd, xd: HyperboloidFGGMLR(in_dim=9, out_dim=5, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda layer, x: layer(x[:, 0, 0], C_VAL),
    ),
    "LorentzResidual[softplus]": (
        lambda pd, xd: _residual(pd, "softplus"),
        lambda layer, x: layer(x[:, 0, 0], x[:, 1, 1], C_VAL),
    ),
    "LorentzResidual[exp]": (lambda pd, xd: _residual(pd, "exp"), lambda layer, x: layer(x[:, 0, 0], x[:, 1, 1], C_VAL)),
}


def _d2_input(dtype):
    # (B, H, W, A) with A = 9; FGGConv2D reads the first 4 channels of a re-lifted copy.
    x = _points((3, 4, 4, 9), dtype=F64)
    x_conv = jnp.concatenate([jnp.sqrt(jnp.sum(x[..., 1:4] ** 2, -1, keepdims=True) + 1.0 / C_VAL), x[..., 1:4]], -1)
    x = x.at[..., :4].set(x_conv)
    return x.astype(dtype)


@pytest.mark.parametrize("name", sorted(D2_CASES))
def test_float32_params_with_float64_input_compute_in_float64(name):
    """Float32 parameters and a float64 input give the float64 layer's output on the same weights."""
    build, call = D2_CASES[name]
    layer = build(F32, F64)
    x = _d2_input(F64)
    out = call(layer, x)
    ref = call(_cast_state(layer, F64), x)
    assert out.dtype == F64
    # Before: V / softplus / exp ran in float32 and lost ~9 digits (relative error ~5e-8).
    assert _max_rel_err(out, ref) < 1e-13, name


@pytest.mark.parametrize("name", sorted(D2_CASES))
def test_bfloat16_params_with_float32_input_compute_in_float32(name, full_float32_matmul):
    """Bfloat16 parameters and a float32 input give the float32 layer's output on the same weights."""
    build, call = D2_CASES[name]
    layer = build(BF16, F32)
    x = _d2_input(F32)
    out = call(layer, x)
    ref = call(_cast_state(layer, F32), x)
    assert out.dtype == F32
    # Before: V / softplus / exp ran in bfloat16 (relative error ~1e-3).
    assert _max_rel_err(out, ref) < 1e-5, name


def _fgg_linear_float32_v_oracle(layer, x):
    """FGGLinear's forward with V formed from the float32 parameters and rounded to ``x.dtype`` once."""
    V_AiO = build_spacelike_V(layer.kernel[...], layer.bias[...], C_VAL, eps=layer.eps).astype(x.dtype)  # (Ai, O)
    z_BO = jnp.matmul(x, V_AiO, precision=MATMUL_PRECISION)  # (B, O)
    inv_c = jnp.asarray(1.0, dtype=x.dtype) / jnp.asarray(C_VAL, dtype=x.dtype)
    return jnp.concatenate([jnp.sqrt(jnp.sum(z_BO**2, axis=-1, keepdims=True) + inv_c), z_BO], axis=-1)


def _fgg_mlr_float32_v_oracle(layer, x):
    """FGGLorentzMLR's forward with V formed from the float32 parameters and rounded to ``x.dtype`` once."""
    c = jnp.asarray(C_VAL, dtype=x.dtype)
    V_AiK = build_spacelike_V(layer.kernel[...], layer.bias[...], c, eps=layer.eps).astype(x.dtype)  # (Ai, K)
    mink_BK = jnp.matmul(x, V_AiK, precision=MATMUL_PRECISION)  # (B, K)
    return asinh(jnp.sqrt(c) * mink_BK) / jnp.sqrt(c)


def _residual_float32_weight_oracle(layer, x, y):
    """LorentzResidual's forward with the softplus weights formed in float32 and rounded to ``x.dtype`` once."""
    w_y = jax.nn.softplus(layer.w_y_raw[...]).astype(x.dtype)
    gamma = jax.nn.softplus(layer.gamma_raw[...]).astype(x.dtype)
    return hyperboloid_scale(hyperboloid_residual(x, y, C_VAL, w_y=w_y, eps=layer.eps), C_VAL, gamma=gamma, eps=layer.eps)


FLOAT32_PARAM_ORACLES = {
    "FGGLinear": lambda layer, x: _fgg_linear_float32_v_oracle(layer, x[:, 0, 0]),
    "FGGLorentzMLR": lambda layer, x: _fgg_mlr_float32_v_oracle(layer, x[:, 0, 0]),
    "LorentzResidual[softplus]": lambda layer, x: _residual_float32_weight_oracle(layer, x[:, 0, 0], x[:, 1, 1]),
}


@pytest.mark.parametrize("name", sorted(FLOAT32_PARAM_ORACLES))
def test_float32_params_with_bfloat16_input_keep_float32_parameter_arithmetic(name):
    """The usual mixed-precision setup (float32 parameters, bfloat16 activations) is unchanged.

    The parameter-derived quantity (V, the softplus weights) is formed in float32 and rounded to
    bfloat16 once, so the output equals, bit for bit, the forward spelled out with that quantity.
    Forming it in bfloat16 instead changes 37-80 % of the output elements.
    """
    build, call = D2_CASES[name]
    layer = build(F32, BF16)
    x = _d2_input(BF16)
    out = call(layer, x)
    assert out.dtype == BF16
    expected = FLOAT32_PARAM_ORACLES[name](layer, x)
    assert expected.dtype == BF16
    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(expected, np.float32))


# ---------------------------------------------------------------------------
# FHCNN/FHNN on manifold input compute in the manifold's dtype
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda m: HyperboloidFHCNNLinear(
            in_dim=7, out_dim=5, rngs=nnx.Rngs(0), input_space="manifold", init="reference", dtype=m.dtype
        ),
        lambda m: HyperboloidFHCNNLinear(
            in_dim=7, out_dim=5, rngs=nnx.Rngs(0), normalize=True, input_space="manifold", init="reference", dtype=m.dtype
        ),
        lambda m: HyperboloidFHNNLinear(
            in_dim=7, out_dim=5, rngs=nnx.Rngs(0), input_space="manifold", deterministic=True, dtype=m.dtype
        ),
    ],
    ids=["FHCNN", "FHCNN[normalize]", "FHNN"],
)
def test_fhcnn_fhnn_manifold_input_follow_the_manifold_dtype(build):
    """A float64 input on a float32 manifold is cast to float32, as with ``input_space="tangent"``."""
    layer = build(Hyperboloid(dtype=F32))
    x = _points((6, 7), dtype=F64)
    out = layer(x, C_VAL)
    assert out.dtype == F32
    assert jnp.array_equal(out, layer(x.astype(F32), C_VAL))


# ---------------------------------------------------------------------------
# Wrapped Flax modules cast their parameters to the input dtype
# ---------------------------------------------------------------------------


def _hrc_bn_eval(pd):
    bn = HyperboloidHRCBatchNorm(dim=7, rngs=nnx.Rngs(0), param_dtype=pd)
    bn(_points((16, 7), dtype=F32, seed=3), C_VAL, use_running_average=False)  # move the running stats off init
    return bn


D4_CASES = {
    "HRCLayerNorm": (
        lambda pd: HyperboloidHRCLayerNorm(dim=7, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda layer, x: layer(x, C_VAL),
    ),
    "HRCRMSNorm": (
        lambda pd: HyperboloidHRCRMSNorm(dim=7, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda layer, x: layer(x, C_VAL),
    ),
    "HRCRMSNorm[space_only]": (
        lambda pd: HyperboloidHRCRMSNorm(dim=7, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda layer, x: layer(x[..., 1:], C_VAL, space_only=True),
    ),
    "HRCBatchNorm[train]": (
        lambda pd: HyperboloidHRCBatchNorm(dim=7, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda layer, x: layer(x, C_VAL, use_running_average=False),
    ),
    "HRCBatchNorm[eval]": (_hrc_bn_eval, lambda layer, x: layer(x, C_VAL, use_running_average=True)),
    "LorentzConv2D": (
        lambda pd: HyperboloidHRCConv2D(in_channels=7, out_channels=5, kernel_size=3, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda layer, x: layer(x.reshape(2, 2, 4, 7), C_VAL),
    ),
    "HyperPPFeatureScaling[alpha]": (
        lambda pd: HyperPPFeatureScaling(dim=7, alpha=0.9, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda layer, x: layer(x, C_VAL),
    ),
}


@pytest.mark.parametrize("name", sorted(D4_CASES))
def test_wrapped_flax_modules_keep_a_bfloat16_input_in_bfloat16(name):
    """Float32 parameters no longer promote a bfloat16 forward to float32."""
    build, call = D4_CASES[name]
    layer = build(F32)
    x = _points((16, 7), dtype=F32, seed=1)
    out = call(layer, x.astype(BF16))
    assert out.dtype == BF16, name
    ref = call(layer, x.astype(BF16).astype(F32))
    assert _max_rel_err(out, ref) < 3e-2, name


@pytest.mark.parametrize("name", sorted(D4_CASES))
def test_wrapped_flax_modules_keep_a_float32_input_in_float32(name, full_float32_matmul):
    """Float64 parameters no longer promote a float32 forward to float64."""
    build, call = D4_CASES[name]
    layer = build(F64)
    x = _points((16, 7), dtype=F32, seed=1)
    out = call(layer, x)
    assert out.dtype == F32, name
    ref = call(_cast_state(layer, F32), x)
    assert _max_rel_err(out, ref) < 1e-6, name


@pytest.mark.parametrize("name", sorted(D4_CASES))
def test_wrapped_flax_modules_promote_an_integer_input_as_flax_does(name):
    """An integer input is promoted to the float32 parameters (Flax's rule), not the parameters truncated to int."""
    build, call = D4_CASES[name]
    layer = build(F32)
    # Non-integer parameters (the default unit scale and zero bias survive truncation to int).
    nnx.update(layer, jax.tree.map(lambda a: a * 0.6 + 0.35, nnx.state(layer, nnx.Param)))
    x_int = jnp.round(_points((16, 7), dtype=F32, seed=1) * 4.0).astype(jnp.int32)
    out = call(layer, x_int)
    ref = call(layer, x_int.astype(F32))
    assert out.dtype == F32, name
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))


def test_hrc_batchnorm_bfloat16_eval_normalizes_with_float32_statistics():
    """In eval mode the float32 running statistics are not rounded to bfloat16 before use.

    A bfloat16 eval forward equals the float32 eval forward on the same bfloat16 input, rounded
    to bfloat16 once (the batch statistics of train mode are float32 as well).
    """
    bn = _hrc_bn_eval(F32)
    x = _points((16, 7), dtype=BF16, seed=1)
    out = bn(x, C_VAL, use_running_average=True)
    ref = bn(x.astype(F32), C_VAL, use_running_average=True)
    assert out.dtype == BF16
    np.testing.assert_array_equal(np.asarray(out[..., 1:], np.float32), np.asarray(ref[..., 1:].astype(BF16), np.float32))


# ---------------------------------------------------------------------------
# 1/c in the input's dtype (a float32 curvature with a float64 input)
# ---------------------------------------------------------------------------

C32 = np.float32(C_VAL)  # a float32 curvature, e.g. a LearnableCurvature's output
C32_AS_PY = float(C32)  # the same value as a Python float, which runs in float64


def test_extract_patches_origin_fill_uses_float64_for_a_float32_curvature():
    x = _points((2, 3, 3, 5), dtype=F64)
    out = extract_patches(x, jnp.asarray(C32), kernel_size=(3, 3), stride=(1, 1), padding="SAME", pad_mode="origin")
    ref = extract_patches(x, C32_AS_PY, kernel_size=(3, 3), stride=(1, 1), padding="SAME", pad_mode="origin")
    assert out.dtype == F64
    # Before: 1/c ran in float32 (relative error 1.45e-8 on the fill's time coordinate).
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))


def test_spatial_to_hyperboloid_curvature_ratio_in_float64():
    space = _points((5, 7), dtype=F64)[..., 1:]
    c_in, c_out = np.float32(0.3), np.float32(0.7)
    out = spatial_to_hyperboloid(space, jnp.asarray(c_in), c_out=jnp.asarray(c_out))
    ref = spatial_to_hyperboloid(space, float(c_in), c_out=float(c_out))
    assert out.dtype == F64
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-15, atol=0)


def test_lorentz_residual_sheet_term_in_float64():
    x, y = _points((5, 7), dtype=F64, seed=1), _points((5, 7), dtype=F64, seed=2)
    out = hyperboloid_residual(x, y, jnp.asarray(C32), w_y=0.5)
    ref = hyperboloid_residual(x, y, C32_AS_PY, w_y=0.5)
    assert out.dtype == F64
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-15, atol=0)


def test_quotient_of_numpy_curvatures_divides_in_double_without_x64():
    """A NumPy float64 ``c`` (scalar or 0-d array) is divided on the host, as ``jnp.asarray(1/c, dtype)`` was.

    Without x64, JAX would canonicalize it to float32 before the division, and ``1/c`` changed by
    one float32 ulp for about a quarter of the curvatures.
    """
    c_N = np.random.default_rng(0).uniform(0.05, 5.0, 2000)
    with jax.enable_x64(False):
        old_N = np.asarray([jnp.asarray(1.0 / ci, dtype=F32) for ci in c_N])  # the 1.5.2 spelling
        for to_host in (np.float64, np.asarray):
            new_N = np.asarray([quotient_in_input_dtype(1.0, to_host(ci), F32) for ci in c_N])
            np.testing.assert_array_equal(new_N, old_N)
        ratio_old_N = np.asarray([jnp.asarray(ci / 0.7, dtype=F32) for ci in c_N])
        ratio_new_N = np.asarray([quotient_in_input_dtype(np.float64(ci), np.float64(0.7), F32) for ci in c_N])
        np.testing.assert_array_equal(ratio_new_N, ratio_old_N)


def test_quotient_of_a_numpy_float32_curvature_runs_in_float64_for_a_float64_input():
    """A host float32 ``c`` with a float64 input is divided in float64 (D5), not in float32."""
    out = quotient_in_input_dtype(1.0, C32, F64)
    assert out.dtype == F64
    assert float(out) == 1.0 / C32_AS_PY


@pytest.mark.parametrize("site", ["extract_patches", "spatial_to_hyperboloid", "lorentz_residual", "FHCNN[normalize]"])
def test_numpy_float64_curvature_matches_python_float_without_x64(site):
    """Without x64, a NumPy float64 curvature gives the Python float's output, bit for bit, at every 1/c site.

    Each site rounds the quotient differently, so several curvatures are tried; on the code before
    the fix every site differed for at least one of them.
    """
    with jax.enable_x64(False):
        x = _points((2, 3, 3, 5), dtype=F32)
        if site == "extract_patches":
            run = lambda c: extract_patches(x, c, kernel_size=(3, 3), stride=(1, 1), padding="SAME", pad_mode="origin")  # noqa: E731
        elif site == "spatial_to_hyperboloid":
            run = lambda c: spatial_to_hyperboloid(x[..., 1:], c, c_out=0.7)  # noqa: E731
        elif site == "lorentz_residual":
            run = lambda c: hyperboloid_residual(x[0, 0], x[1, 1], c, w_y=0.5)  # noqa: E731
        else:
            # Zero weights send every row to the origin, whose time coordinate is sqrt(1/c).
            layer = HyperboloidFHCNNLinear(
                in_dim=5, out_dim=4, rngs=nnx.Rngs(0), normalize=True, input_space="manifold", init="reference", dtype=F32
            )
            nnx.update(layer, jax.tree.map(jnp.zeros_like, nnx.state(layer, nnx.Param)))
            run = lambda c: layer(x[0, 0], c)  # noqa: E731
        for c in (0.12, 0.13, 0.91):
            out, ref = run(np.float64(c)), run(c)
            assert out.dtype == F32
            np.testing.assert_array_equal(np.asarray(out), np.asarray(ref), err_msg=f"c={c}")


# ---------------------------------------------------------------------------
# No hard-coded float32
# ---------------------------------------------------------------------------


def test_moe_fixed_curvatures_are_exact_in_a_float64_forward():
    """Fixed expert curvatures enter a float64 forward unrounded, as float64 LearnableCurvatures do."""
    curvatures = (0.1, 0.7, 1.3, 1.9)  # none of them is a float32 number
    fixed = HyperboloidMoE(
        dim=9,
        inter_dim=6,
        num_routed=4,
        num_shared=1,
        top_k=2,
        rngs=nnx.Rngs(0),
        expert_curvatures=curvatures,
        learnable_curvature=False,
    )
    reference = HyperboloidMoE(
        dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0), expert_curvatures=curvatures
    )
    reference.curvatures = nnx.List(
        [
            LearnableCurvature(init_c=ci, parameterization="identity", c_min=None, c_max=None, param_dtype=F64)
            for ci in curvatures
        ]
    )
    x = _points((2, 4, 9), dtype=F64)
    out, _ = fixed(x, C_VAL)
    ref, _ = reference(x, C_VAL)
    assert out.dtype == F64
    # Before: the fixed curvatures were rounded to float32 first (relative error ~1e-8).
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-14, atol=0)


def test_moe_routed_curvatures_follow_float64_param_dtype():
    moe = HyperboloidMoE(
        dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0), learnable_curvature=False, param_dtype=F64
    )
    c_E = moe.routed_curvatures()
    assert c_E.dtype == F64
    np.testing.assert_array_equal(np.asarray(c_E), np.linspace(0.1, 2.0, 4))


def test_fgg_mlr_default_init_bound_in_float64_for_float64_params():
    """``reset_params="default"`` draws from ``U(-1/sqrt(in), 1/sqrt(in))`` with the bound in float64."""
    in_features = 7  # 1/sqrt(7) is not a float32 number
    layer = HyperboloidFGGMLR(in_dim=in_features, out_dim=3, rngs=nnx.Rngs(0), init="default", param_dtype=F64)
    bound = 1.0 / np.sqrt(in_features)
    expected = jax.random.uniform(nnx.Rngs(0).params(), (in_features - 1, 3), dtype=F64, minval=-bound, maxval=bound)
    np.testing.assert_array_equal(np.asarray(layer.kernel[...]), np.asarray(expected))


# ---------------------------------------------------------------------------
# bfloat16 running statistics and routing state are stored in float32
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("input_dtype", [BF16, F32])
def test_fgg_mean_only_bn_bfloat16_running_mean_does_not_stall(input_dtype):
    """With bfloat16 parameters the EMA keeps moving: 300 steps toward a batch mean of 1 reach 1 - 0.99**300.

    A bfloat16 running mean stalled near 0.84, where the per-step increment ``0.01 * (1 - m)``
    falls below half a bfloat16 spacing.
    """
    bn = HyperboloidFGGBatchNorm(dim=5, param_dtype=BF16)
    space = jnp.ones((8, 4), dtype=F32)
    x = jnp.concatenate([jnp.sqrt(jnp.sum(space**2, -1, keepdims=True) + 1.0 / C_VAL), space], -1).astype(input_dtype)

    @nnx.jit
    def step(bn, x):
        bn(x, C_VAL)

    for _ in range(300):
        step(bn, x)
    assert bn.running_mean[...].dtype == F32
    assert bn.bias[...].dtype == BF16
    np.testing.assert_allclose(np.asarray(bn.running_mean[...]), 1.0 - 0.99**300, rtol=1e-3)


def test_fgg_mean_only_bn_float32_and_float64_state_dtypes_unchanged():
    assert HyperboloidFGGBatchNorm(dim=5).running_mean[...].dtype == F32
    assert HyperboloidFGGBatchNorm(dim=5, param_dtype=F64).running_mean[...].dtype == F64


def test_moe_gate_bfloat16_routing_bias_keeps_moving():
    """700 sign-rule updates at DeepSeek-V3's speed 0.001 move the bias by 0.7; bfloat16 stalled at 0.5."""
    gate = HyperboloidMoEGate(dim=9, num_experts=4, top_k=2, rngs=nnx.Rngs(0), param_dtype=BF16)
    mask_NE = jnp.asarray([[1.0, 1.0, 0.0, 0.0]] * 4)  # experts 0, 1 overloaded; 2, 3 underloaded

    @nnx.jit
    def step(gate, mask):
        gate.update_bias(mask, 0.001)

    for _ in range(700):
        step(gate, mask_NE)
    assert gate.bias[...].dtype == F32
    assert gate.kernel[...].dtype == BF16
    np.testing.assert_allclose(np.asarray(gate.bias[...]), [-0.7, -0.7, 0.7, 0.7], rtol=1e-4)
    # The gate still routes a bfloat16 input.
    weights_NK, _, _ = gate(_points((5, 9), dtype=BF16))
    assert weights_NK.dtype == F32
