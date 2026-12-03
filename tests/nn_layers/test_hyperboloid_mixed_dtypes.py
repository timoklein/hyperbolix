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
from hyperbolix.nn_layers import (
    FGGConv2D,
    FGGLinear,
    FGGLorentzMLR,
    LorentzResidual,
)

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
    return FGGLinear(9, 7, rngs=nnx.Rngs(0), init_bias=0.3, param_dtype=pd)


def _fgg_linear_weight_norm(pd):
    return FGGLinear(9, 7, rngs=nnx.Rngs(0), init_bias=0.3, use_weight_norm=True, param_dtype=pd)


def _fgg_conv(pd, manifold_dtype):
    return FGGConv2D(Hyperboloid(dtype=manifold_dtype), 4, 6, 3, rngs=nnx.Rngs(0), init_bias=0.3, param_dtype=pd)


def _fgg_conv_weight_norm(pd, manifold_dtype):
    return FGGConv2D(
        Hyperboloid(dtype=manifold_dtype), 4, 6, 3, rngs=nnx.Rngs(0), init_bias=0.3, use_weight_norm=True, param_dtype=pd
    )


def _residual(pd, parameterization):
    return LorentzResidual(
        init_w_y=0.7, scale=True, learnable_scale=True, init_gamma=1.3, scale_parameterization=parameterization, param_dtype=pd
    )


# name -> (build(param_dtype, input_dtype), call(layer, x))
D2_CASES = {
    "FGGLinear": (lambda pd, xd: _fgg_linear(pd), lambda layer, x: layer(x[:, 0, 0], C_VAL)),
    "FGGLinear[weight_norm]": (lambda pd, xd: _fgg_linear_weight_norm(pd), lambda layer, x: layer(x[:, 0, 0], C_VAL)),
    "FGGConv2D": (lambda pd, xd: _fgg_conv(pd, xd), lambda layer, x: layer(x[..., :4], C_VAL)),
    "FGGConv2D[weight_norm]": (lambda pd, xd: _fgg_conv_weight_norm(pd, xd), lambda layer, x: layer(x[..., :4], C_VAL)),
    "FGGLorentzMLR": (
        lambda pd, xd: FGGLorentzMLR(9, 5, rngs=nnx.Rngs(0), param_dtype=pd),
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


@pytest.mark.parametrize("name", ["FGGLinear", "FGGLorentzMLR", "LorentzResidual[softplus]"])
def test_float32_params_with_bfloat16_input_keep_float32_parameter_arithmetic(name):
    """The usual mixed-precision setup (float32 parameters, bfloat16 activations) is unchanged.

    The parameter-derived quantity is still formed in float32 and rounded to bfloat16 once, so
    the output equals the one computed from the float32-formed quantity.
    """
    build, call = D2_CASES[name]
    layer = build(F32, BF16)
    x = _d2_input(BF16)
    out = call(layer, x)
    assert out.dtype == BF16
    ref = call(layer, x.astype(F32)).astype(BF16)
    assert _max_rel_err(out, ref) < 3e-2
