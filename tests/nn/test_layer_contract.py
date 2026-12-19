"""Shared forward/gradient/JIT contract for every hyperbolic NN layer.

This module replaces the six-slot boilerplate template
(``forward_shape`` / ``on_manifold`` / ``jitted_forward`` / ``gradient`` /
``jitted_gradient`` / ``tangent_input`` [+ ``stride`` / ``different_curvatures``
for convs]) that used to be copy-pasted, once per layer class, across twelve
test files.  Every layer is described by one :class:`LayerSpec` row and the
contract tests below are parametrized over the table.

The contract is *stronger* than the clones it replaces:

* ``test_forward_contract`` asserts ``jit(layer)(x) == layer(x)``; the old
  ``test_jitted_forward`` clones only re-asserted shape/finiteness and never
  compared against the eager result.
* ``test_gradient_contract`` asserts at least one kernel gradient entry is
  nonzero (previously only ``test_pv_regression.py`` did this) and that the
  jitted gradient equals the eager gradient (previously never compared).
* ``test_tangent_input_contract`` asserts the two ``input_space`` branches
  *agree* — ``layer(v, input_space="tangent") == layer(expmap_0(v),
  input_space="manifold")`` — instead of merely checking that both branches run.
* ``test_output_on_manifold_across_curvatures`` sweeps curvature for every
  manifold-valued layer, not only for the three conv files that happened to have
  a curvature ``for``-loop (whose first failure also hid the later curvatures).

Dtype parametrization follows the audit's B1 rule: the ``dtype`` axis is kept
only where float32-vs-float64 can change the outcome (the gradient tests, where
float32 is the NaN-prone path).  Shape/structural assertions run at float32
only — output shape and the jit/eager equality are dtype-independent code paths
— and the tangent-branch equality runs at float64, where the two branches must
agree to ~1e-10 rather than ~1e-5.

Per-layer deviations that are *not* cosmetic live in the spec table as data:
the extra parameters some layers own (``scale`` on the FHNN family,
``log_scale``/``gyro_bias`` on the Busemann family, the nested
``xi_theta.kernel``/``xi_theta.bias`` of ``HyperPPFeatureScaling``) are listed
in ``grad_paths`` and asserted finite by ``test_gradient_contract``; whether a
layer returns a manifold point or Euclidean logits is ``output_is_manifold_point``;
whether it has an ``input_space`` option is ``has_input_space``.

Layers whose call signature is not ``layer(x, c=c) -> array`` (the HELM MoE returns
``(out, stats)``, the embedding takes integer ids and names its curvature ``c_out``, the
SwiGLU expert needs an expert curvature) are wrapped in the small adapter modules below;
an adapter only fixes the call shape, and every parameter is still reached through
``grad_paths``.  ``LayerSpec.make_input`` replaces the lifted-tangent input for the
embedding, whose input is token ids, and for the layers that take a tangent vector
(``PoincareBatchNorm2D``, the VQ layers).  The same holds for the Hypformer attention layers (one
curvature for ``c_in``/``c_attn``/``c_out``), ``LorentzResidual`` (its second input is the batch
rolled by one), ``HyperbolicRoPE`` (positions ``0 .. S-1``), the VQ layers (their ``quantized``
output), the functional activations, the ``(x, c_in, c_out)`` layers (``HTCLinear``, the HRC norms,
``FGGMeanOnlyBatchNorm``; run at ``c_in = c_out``) and ``HRCDropout`` (train mode, rebuilt with a
fixed seed on every call so that eager and jit draw the same mask).  Rows without parameters (``grad_paths=()``) are left out
of the gradient contract; a row that exposes a known library bug carries a strict xfail on that
one test (``_KNOWN_FAILURES``).

Dimension key:
  B: batch size        H, W: feature-map height/width
  I: input dim         O: output dim
  C: channels          N: flattened points (B*H*W)
  S: sequence length   A: ambient dim (spatial + 1)   K: experts selected per token
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial, reduce

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid, Poincare, ProperVelocity
from hyperbolix.nn import (
    PVMLR,
    HyperboloidBusemannLinear,
    HyperboloidBusemannMLR,
    HyperboloidEmbedding,
    HyperboloidFGGBatchNorm,
    HyperboloidFGGConv2D,
    HyperboloidFGGLinear,
    HyperboloidFGGMLR,
    HyperboloidFHCNNConv2D,
    HyperboloidFHCNNLinear,
    HyperboloidFHCNNMLR,
    HyperboloidFHNNConv2D,
    HyperboloidFHNNLinear,
    HyperboloidFullAttention,
    HyperboloidGyroBatchNorm,
    HyperboloidGyroRMSNorm,
    HyperboloidHRCBatchNorm,
    HyperboloidHRCConv2D,
    HyperboloidHRCDropout,
    HyperboloidHRCLayerNorm,
    HyperboloidHRCRMSNorm,
    HyperboloidHTCLinear,
    HyperboloidILNNConv2D,
    HyperboloidLinearAttention,
    HyperboloidMLA,
    HyperboloidMoE,
    HyperboloidMoEGate,
    HyperboloidPLFCLinear,
    HyperboloidPositionalEncoding,
    HyperboloidResidual,
    HyperboloidRoPE,
    HyperboloidSoftmaxAttention,
    HyperboloidSwiGLU,
    HyperPPFeatureScaling,
    PoincareBatchNorm2D,
    PoincareBusemannLinear,
    PoincareBusemannMLR,
    PoincareGaneaLinear,
    PoincareGaneaMLR,
    PoincareGyroRMSNorm,
    PoincarePPConv2D,
    PoincarePPLinear,
    PoincarePPMLR,
    PoincareVQEmbedding,
    PoincareVQMLR,
    PVConv2D,
    PVGyroBatchNorm,
    PVGyroRMSNorm,
    PVLinear,
    hyperboloid_gelu,
    hyperboloid_leaky_relu,
    hyperboloid_relu,
    hyperboloid_swish,
    hyperboloid_tanh,
    poincare_leaky_relu,
    poincare_relu,
    poincare_tanh,
)

# Busemann layers were tested at c=0.7 upstream; keep that curvature so the
# consolidated contract still exercises a non-unit curvature for them.
C_BUSEMANN = 0.7

# Conv geometry shared by every conv spec (small on purpose: 18 specs x jit).
CONV_B, CONV_HW = 2, 4


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _hyperboloid(dtype):
    return Hyperboloid(dtype=dtype)


def _poincare(dtype):
    return Poincare(dtype=dtype)


def _proper_velocity(dtype):
    return ProperVelocity(dtype=dtype)


def _tangent(shape, dtype, *, zero_time: bool = False, scale: float = 0.1, seed: int = 0):
    """Tangent vector(s) at the origin, last axis = ambient/embedding dim.

    ``zero_time`` zeroes coordinate 0, which the hyperboloid model requires of a
    tangent vector at the origin (``<v, e_0>_L = 0``).
    """
    v = jax.random.normal(jax.random.PRNGKey(seed), shape, dtype=dtype) * scale
    if zero_time:
        v = v.at[..., 0].set(0.0)
    return v


def _lift(v, manifold, c):
    """``expmap_0`` every vector along the last axis (works for (B, I) and (B, H, W, C))."""
    flat_ND = v.reshape(-1, v.shape[-1])
    lifted_ND = jax.vmap(manifold.expmap_0, in_axes=(0, None))(flat_ND, c)
    return lifted_ND.reshape(v.shape)


def _resolve(obj, path: str):
    """Follow a dotted attribute path, e.g. ``"xi_theta.kernel"``; a numeric part indexes a list
    (``"query_projections.0.kernel"``)."""
    return reduce(lambda o, part: o[int(part)] if part.isdigit() else getattr(o, part), path.split("."), obj)


def _tol(dtype, f32, f64):
    return f32 if dtype == jnp.float32 else f64


# --------------------------------------------------------------------------- #
# Spec table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LayerSpec:
    """One row per layer class: how to build it, feed it, and what it promises."""

    id: str
    make_layer: Callable  # (dtype, input_space) -> nnx.Module
    make_tangent: Callable  # (dtype) -> tangent-space input array
    out_shape: tuple[int, ...]
    grad_paths: tuple[str, ...]
    manifold_fn: Callable | None  # (dtype) -> manifold instance; None => no manifold
    output_is_manifold_point: bool
    has_input_space: bool = True
    c: float = 1.0
    # Conv-only: (dtype, kernel_size, padding, stride) -> nnx.Module
    make_conv: Callable | None = None
    conv_in_channels: int = 3
    conv_out_channels: int = 3
    # (dtype, c) -> layer input; None => a lifted tangent draw (see ``_make_input``).
    make_input: Callable | None = None


class _MoEOutput(nnx.Module):
    """``LorentzMoE`` returns ``(out, stats)``; the contract checks the ``out`` point."""

    def __init__(self, moe: HyperboloidMoE):
        self.moe = moe

    def __call__(self, x, c=1.0):
        out, _stats = self.moe(x, c)
        return out


class _GateWeights(nnx.Module):
    """``LorentzMoEGate`` takes no curvature and returns ``(weights, indices, stats)``; check the weights."""

    def __init__(self, gate: HyperboloidMoEGate):
        self.gate = gate

    def __call__(self, x, c=1.0):
        weights, _indices, _stats = self.gate(x)
        return weights


class _SwiGLUAtDoubleCurvature(nnx.Module):
    """``LorentzSwiGLU`` needs an expert curvature; run it on a sheet of twice the model curvature."""

    def __init__(self, expert: HyperboloidSwiGLU):
        self.expert = expert

    def __call__(self, x, c=1.0):
        return self.expert(x, c, c_expert=2.0 * c)


class _CausalMLA(nnx.Module):
    """``HyperboloidMLA`` takes ``causal`` at every call; the contract runs it causal (its 1.7 default)."""

    def __init__(self, mla: HyperboloidMLA):
        self.mla = mla

    def __call__(self, x, c=1.0):
        return self.mla(x, c, causal=True)


class _EmbeddingAtCurvature(nnx.Module):
    """``HyperboloidEmbedding``'s call takes the output curvature; the table sits at c = 1."""

    def __init__(self, embedding: HyperboloidEmbedding):
        self.embedding = embedding

    def __call__(self, ids, c=1.0):
        return self.embedding(ids, c)


class _AttentionAtOneCurvature(nnx.Module):
    """The Hypformer attention layers take ``(x, c, *, c_attn, c_out)``; the contract uses one ``c`` for all three."""

    def __init__(self, attention):
        self.attention = attention

    def __call__(self, x, c=1.0):
        return self.attention(x, c, c_attn=c, c_out=c, causal=False)


class _ResidualWithRolledBatch(nnx.Module):
    """``LorentzResidual`` combines two points; the second is the input with its batch rolled by one."""

    def __init__(self, residual: HyperboloidResidual):
        self.residual = residual

    def __call__(self, x, c=1.0):
        return self.residual(x, jnp.roll(x, 1, axis=0), c)


class _RoPEAtTokenIndex(nnx.Module):
    """``HyperbolicRoPE`` takes the token positions; the contract uses ``0 .. S-1``."""

    def __init__(self, rope: HyperboloidRoPE):
        self.rope = rope

    def __call__(self, x_BSA, c=1.0):
        return self.rope(x_BSA, jnp.arange(x_BSA.shape[-2]), c)


class _VQQuantized(nnx.Module):
    """The VQ layers return a ``PoincareVQOutput`` tuple; the contract checks its ``quantized`` tangent vector."""

    def __init__(self, vq):
        self.vq = vq

    def __call__(self, x, c=1.0):
        return self.vq(x, c).quantized


class _AtOneCurvature(nnx.Module):
    """The HRC/HTC layers take ``(x, c, *, c_out)``; the contract uses one ``c`` for both."""

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, x, c=1.0):
        return self.layer(x, c, c_out=c)


class _DropoutFreshMask(nnx.Module):
    """``HRCDropout`` in train mode, rebuilt with ``Rngs(0)`` on every call so eager and jit draw the same mask."""

    def __init__(self, rate: float):
        self.rate = rate

    def __call__(self, x, c=1.0):
        return HyperboloidHRCDropout(rate=self.rate, rngs=nnx.Rngs(0))(x, c, c_out=c)


class _Activation(nnx.Module):
    """A functional activation ``fn(x, c)`` as a parameter-free module."""

    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, x, c=1.0):
        return self.fn(x, c)


def _vq_mlr_eval(dtype):
    # Eval mode: deterministic argmax instead of a Gumbel sample, so eager and jit select the same
    # codes without an rngs argument; the straight-through one-hot keeps the MLR differentiable.
    vq = PoincareVQMLR(num_codes=6, dim=5, rngs=nnx.Rngs(0), param_dtype=dtype, dtype=dtype)
    vq.eval()
    return _VQQuantized(vq)


def _module_spec(
    id_,
    make_module,
    tangent_shape,
    *,
    manifold_fn,
    grad_paths=(),
    output_is_manifold_point=True,
    zero_time=False,
    out_shape=None,
    make_input=None,
):
    """Spec for a layer without an ``input_space`` option, built by ``make_module(dtype)``.

    ``grad_paths=()`` marks a layer without parameters; it is left out of the gradient contract.
    """
    return LayerSpec(
        id=id_,
        make_layer=lambda dtype, input_space: make_module(dtype),
        make_tangent=lambda dtype: _tangent(tangent_shape, dtype, zero_time=zero_time, scale=0.2),
        out_shape=out_shape or tangent_shape,
        grad_paths=grad_paths,
        manifold_fn=manifold_fn,
        output_is_manifold_point=output_is_manifold_point,
        has_input_space=False,
        make_input=make_input,
    )


def _activation_specs():
    """One row per activation: the hyperboloid ``hyperboloid_*(x, c)`` and ``hyperboloid_*(x, c, c_out=c)``,
    and the Poincaré ones."""
    specs = []
    for fn in (hyperboloid_relu, hyperboloid_leaky_relu, hyperboloid_tanh, hyperboloid_swish, hyperboloid_gelu):
        specs.append(
            _module_spec(
                f"act_{fn.__name__}",
                lambda dtype, fn=fn: _Activation(fn),
                (8, 6),
                manifold_fn=_hyperboloid,
                zero_time=True,
            )
        )
    for fn in (hyperboloid_relu, hyperboloid_leaky_relu, hyperboloid_tanh, hyperboloid_swish, hyperboloid_gelu):
        specs.append(
            _module_spec(
                f"act_{fn.__name__}_c_out",
                lambda dtype, fn=fn: _Activation(lambda x, c: fn(x, c, c_out=c)),
                (8, 6),
                manifold_fn=_hyperboloid,
                zero_time=True,
            )
        )
    for fn in (poincare_relu, poincare_leaky_relu, poincare_tanh):
        specs.append(
            _module_spec(
                f"act_{fn.__name__}",
                lambda dtype, fn=fn: _Activation(fn),
                (8, 5),
                manifold_fn=_poincare,
            )
        )
    return tuple(specs)


def _linear_spec(
    layer_cls,
    *,
    id_,
    manifold_fn,
    in_dim,
    out_dim,
    output_is_manifold_point,
    grad_paths=("kernel", "bias"),
    zero_time=False,
    c=1.0,
    batch=8,
    ctor_kwargs=None,
):
    """Spec for a layer with the ``(in_dim=, out_dim=, input_space=)`` signature, computing in ``dtype``."""
    kwargs = dict(ctor_kwargs or {})
    return LayerSpec(
        id=id_,
        make_layer=lambda dtype, input_space: layer_cls(
            in_dim=in_dim, out_dim=out_dim, rngs=nnx.Rngs(0), input_space=input_space, dtype=dtype, **kwargs
        ),
        make_tangent=lambda dtype: _tangent((batch, in_dim), dtype, zero_time=zero_time, scale=0.2),
        out_shape=(batch, out_dim),
        grad_paths=grad_paths,
        manifold_fn=manifold_fn,
        output_is_manifold_point=output_is_manifold_point,
        c=c,
    )


def _conv_spec(
    layer_cls,
    *,
    id_,
    manifold_fn,
    in_channels=3,
    out_channels=3,
    grad_paths=("kernel", "bias"),
    zero_time=False,
    has_input_space=True,
    ctor_kwargs=None,
):
    """Spec for a conv layer with the keyword ``(in_channels=, out_channels=, kernel_size=, ...)`` signature.

    ``has_input_space=False`` for the convs without an ``input_space`` option (``HyperboloidHRCConv2D``,
    ``HyperboloidFGGConv2D``): they take manifold points only. ``ctor_kwargs`` pins the 1.7 defaults
    that 2.0 changed.
    """

    def make_conv(dtype, kernel_size, padding, stride, input_space="manifold"):
        space_kwargs = {"input_space": input_space} if has_input_space else {}
        dtype_kwargs = {"dtype": dtype} if has_input_space else {}  # HRC and FGG convs compute in the input's dtype
        return layer_cls(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            rngs=nnx.Rngs(0),
            **space_kwargs,
            **dtype_kwargs,
            **dict(ctor_kwargs or {}),
        )

    return LayerSpec(
        id=id_,
        make_layer=lambda dtype, input_space: make_conv(dtype, 2, "SAME", 1, input_space),
        make_tangent=lambda dtype: _tangent((CONV_B, CONV_HW, CONV_HW, in_channels), dtype, zero_time=zero_time, scale=0.2),
        out_shape=(CONV_B, CONV_HW, CONV_HW, out_channels),
        grad_paths=grad_paths,
        manifold_fn=manifold_fn,
        output_is_manifold_point=True,
        has_input_space=has_input_space,
        make_conv=make_conv,
        conv_in_channels=in_channels,
        conv_out_channels=out_channels,
    )


def _lorentz_conv2d_pairs(*, kernel_size, stride, **kwargs):
    """``LorentzConv2D`` with ``kernel_size`` and ``stride`` spelled as pairs.

    It hands an int ``kernel_size``/``stride`` to ``nnx.Conv`` unchanged, which makes it a 1-D
    convolution over the width axis (``test_lorentz_conv2d_int_kernel_size_convolves_both_axes``);
    the pair spelling is the 2-D convolution the row checks.
    """
    return HyperboloidHRCConv2D(kernel_size=(kernel_size, kernel_size), stride=(stride, stride), **kwargs)


SPECS: tuple[LayerSpec, ...] = (
    # --- Proper Velocity (unconstrained model: is_in_manifold reduces to isfinite,
    #     so the on-manifold check here is structural, not a numeric oracle) ---
    _linear_spec(
        PVLinear,
        id_="pv_linear",
        manifold_fn=_proper_velocity,
        in_dim=5,
        out_dim=3,
        output_is_manifold_point=True,
    ),
    _linear_spec(
        PVMLR,
        id_="pv_regression",
        manifold_fn=_proper_velocity,
        in_dim=5,
        out_dim=3,
        output_is_manifold_point=False,
    ),
    _conv_spec(PVConv2D, id_="pv_conv", manifold_fn=_proper_velocity),
    # --- Poincare regression heads (Euclidean logits) ---
    _linear_spec(
        PoincareGaneaMLR,
        id_="regression_poincare",
        ctor_kwargs={"c": 1.0},
        manifold_fn=_poincare,
        in_dim=5,
        out_dim=3,
        output_is_manifold_point=False,
    ),
    _linear_spec(
        PoincarePPMLR,
        id_="regression_poincare_pp",
        manifold_fn=_poincare,
        in_dim=5,
        out_dim=3,
        output_is_manifold_point=False,
    ),
    _linear_spec(
        HyperboloidFHCNNMLR,
        id_="regression_hyperboloid",
        manifold_fn=_hyperboloid,
        in_dim=5,
        out_dim=3,
        output_is_manifold_point=False,
        zero_time=True,
    ),
    # --- Poincare linear layers (manifold points) ---
    _linear_spec(
        PoincareGaneaLinear,
        id_="linear_poincare",
        ctor_kwargs={"c": 1.0},
        manifold_fn=_poincare,
        in_dim=5,
        out_dim=3,
        output_is_manifold_point=True,
    ),
    _linear_spec(
        PoincarePPLinear,
        id_="linear_poincare_pp",
        ctor_kwargs={"init": "fan_in"},
        manifold_fn=_poincare,
        in_dim=5,
        out_dim=3,
        output_is_manifold_point=True,
    ),
    # --- Busemann heads (logits) and BFC layers (manifold points) ---
    _linear_spec(
        HyperboloidBusemannMLR,
        id_="bmlr_hyperboloid",
        manifold_fn=_hyperboloid,
        in_dim=9,
        out_dim=5,
        output_is_manifold_point=False,
        grad_paths=("kernel", "log_scale", "bias"),
        zero_time=True,
        c=C_BUSEMANN,
    ),
    _linear_spec(
        PoincareBusemannMLR,
        id_="bmlr_poincare",
        manifold_fn=_poincare,
        in_dim=8,
        out_dim=5,
        output_is_manifold_point=False,
        grad_paths=("kernel", "log_scale", "bias"),
        c=C_BUSEMANN,
    ),
    _linear_spec(
        HyperboloidBusemannLinear,
        id_="bfc_hyperboloid",
        manifold_fn=_hyperboloid,
        in_dim=9,
        out_dim=7,
        output_is_manifold_point=True,
        grad_paths=("kernel", "log_scale", "bias", "gyro_bias"),
        zero_time=True,
        c=C_BUSEMANN,
        ctor_kwargs={"use_gyro_bias": True},
    ),
    _linear_spec(
        PoincareBusemannLinear,
        id_="bfc_poincare",
        manifold_fn=_poincare,
        in_dim=8,
        out_dim=6,
        output_is_manifold_point=True,
        grad_paths=("kernel", "log_scale", "bias", "gyro_bias"),
        c=C_BUSEMANN,
        ctor_kwargs={"use_gyro_bias": True},
    ),
    # --- Hyperboloid linear layers ---
    _linear_spec(
        HyperboloidFHNNLinear,
        id_="linear_fhnn",
        ctor_kwargs={"deterministic": True},
        manifold_fn=_hyperboloid,
        in_dim=6,
        out_dim=10,
        output_is_manifold_point=True,
        grad_paths=("kernel", "bias", "scale"),
        zero_time=True,
    ),
    _linear_spec(
        HyperboloidPLFCLinear,
        id_="linear_plfc",
        ctor_kwargs={"init": "reference", "init_scale": 0.02},
        manifold_fn=_hyperboloid,
        in_dim=6,
        out_dim=10,
        output_is_manifold_point=True,
        zero_time=True,
    ),
    # --- Hyperboloid conv layers ---
    _conv_spec(
        HyperboloidFHNNConv2D,
        id_="conv_fhnn",
        manifold_fn=_hyperboloid,
        ctor_kwargs={"pad_mode": "edge", "deterministic": True},
        grad_paths=("kernel", "bias", "scale"),
        zero_time=True,
    ),
    _conv_spec(HyperboloidILNNConv2D, id_="conv_ilnn", manifold_fn=_hyperboloid, zero_time=True),
    _conv_spec(
        HyperboloidFHCNNConv2D,
        id_="conv_hyperboloid",
        manifold_fn=_hyperboloid,
        zero_time=True,
        ctor_kwargs={"pad_mode": "edge"},
    ),
    _conv_spec(
        _lorentz_conv2d_pairs,
        id_="conv_lorentz",
        manifold_fn=_hyperboloid,
        grad_paths=("conv.kernel", "conv.bias"),
        zero_time=True,
        has_input_space=False,
    ),
    _conv_spec(
        HyperboloidFGGConv2D,
        id_="conv_fgg",
        manifold_fn=_hyperboloid,
        zero_time=True,
        has_input_space=False,
        ctor_kwargs={"init_gain": 1.0},
    ),
    _linear_spec(
        HyperboloidFHCNNLinear,
        id_="linear_fhcnn",
        ctor_kwargs={"init": "reference"},
        manifold_fn=_hyperboloid,
        in_dim=6,
        out_dim=10,
        output_is_manifold_point=True,
        zero_time=True,
    ),
    # --- Hyperboloid layers with (x, c_in, c_out) or (x, c): ambient in, ambient out (HTCLinear: spatial
    #     out_features), the HRC norms and dropout on the spatial part (num_features = ambient - 1) ---
    _module_spec(
        "fgg_linear",
        lambda dtype: HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), param_dtype=dtype, init_gain=1.0),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("kernel", "bias"),
        zero_time=True,
        out_shape=(8, 8),
    ),
    _module_spec(
        "fgg_lorentz_mlr",
        lambda dtype: HyperboloidFGGMLR(in_dim=6, out_dim=3, rngs=nnx.Rngs(0), param_dtype=dtype),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("kernel", "bias"),
        output_is_manifold_point=False,
        zero_time=True,
        out_shape=(8, 3),
    ),
    _module_spec(
        "htc_linear",
        lambda dtype: _AtOneCurvature(HyperboloidHTCLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), param_dtype=dtype)),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("layer.kernel", "layer.bias"),
        zero_time=True,
        out_shape=(8, 8),
    ),
    # Train mode for the two batch norms (their default), so the batch statistics are in the forward.
    _module_spec(
        "fgg_mean_only_batchnorm",
        lambda dtype: _AtOneCurvature(HyperboloidFGGBatchNorm(dim=6, param_dtype=dtype)),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("layer.bias",),
        zero_time=True,
    ),
    _module_spec(
        "hrc_batchnorm",
        lambda dtype: _AtOneCurvature(HyperboloidHRCBatchNorm(dim=6, rngs=nnx.Rngs(0), param_dtype=dtype)),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("layer.bn.scale", "layer.bn.bias"),
        zero_time=True,
    ),
    _module_spec(
        "hrc_layernorm",
        lambda dtype: _AtOneCurvature(HyperboloidHRCLayerNorm(dim=6, rngs=nnx.Rngs(0), param_dtype=dtype)),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("layer.ln.scale", "layer.ln.bias"),
        zero_time=True,
    ),
    _module_spec(
        "hrc_rmsnorm",
        lambda dtype: _AtOneCurvature(HyperboloidHRCRMSNorm(dim=6, rngs=nnx.Rngs(0), param_dtype=dtype)),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("layer.rms.scale",),
        zero_time=True,
    ),
    _module_spec(
        "hrc_dropout",
        lambda dtype: _DropoutFreshMask(0.3),
        (8, 6),
        manifold_fn=_hyperboloid,
        zero_time=True,
    ),
    # --- Hybrid: Euclidean feature scaling, no manifold and no input_space ---
    LayerSpec(
        id="hyperpp_feature_scaling",
        make_layer=lambda dtype, input_space: HyperPPFeatureScaling(dim=16, alpha=0.9, rngs=nnx.Rngs(0)),
        make_tangent=lambda dtype: _tangent((8, 16), dtype, scale=1.0),
        out_shape=(8, 16),
        grad_paths=("xi_theta.kernel", "xi_theta.bias"),
        manifold_fn=None,
        output_is_manifold_point=False,
        has_input_space=False,
    ),
    # --- HELM layers on the hyperboloid: no input_space option, fixed-shape wrappers where the
    #     signature is not ``layer(x, c=c)`` (see the module docstring) ---
    LayerSpec(
        id="helm_mla",
        make_layer=lambda dtype, input_space: _CausalMLA(
            HyperboloidMLA(
                dim=9,
                num_heads=2,
                kv_lora_rank=4,
                qk_nope_head_dim=3,
                qk_rope_head_dim=5,
                v_head_dim=4,
                rngs=nnx.Rngs(0),
                param_dtype=dtype,
            )
        ),  # dim, heads, kv_rank, nope, rope (ambient), v_head (ambient)
        make_tangent=lambda dtype: _tangent((2, 5, 9), dtype, zero_time=True, scale=0.2),
        out_shape=(2, 5, 9),
        grad_paths=("mla.wq.kernel", "mla.wkv_a.kernel", "mla.wkv_b.kernel", "mla.wo.kernel", "mla.log_tau"),
        manifold_fn=_hyperboloid,
        output_is_manifold_point=True,
        has_input_space=False,
    ),
    LayerSpec(
        id="helm_moe",
        make_layer=lambda dtype, input_space: _MoEOutput(
            HyperboloidMoE(dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0), param_dtype=dtype)
        ),
        make_tangent=lambda dtype: _tangent((2, 5, 9), dtype, zero_time=True, scale=0.2),
        out_shape=(2, 5, 9),
        grad_paths=("moe.experts.w1.kernel", "moe.experts.w2.kernel", "moe.shared_experts.w3.kernel", "moe.gate.kernel"),
        manifold_fn=_hyperboloid,
        output_is_manifold_point=True,
        has_input_space=False,
    ),
    LayerSpec(
        id="helm_swiglu",
        make_layer=lambda dtype, input_space: _SwiGLUAtDoubleCurvature(
            HyperboloidSwiGLU(dim=9, inter_dim=6, rngs=nnx.Rngs(0), param_dtype=dtype)
        ),
        make_tangent=lambda dtype: _tangent((8, 9), dtype, zero_time=True, scale=0.2),
        out_shape=(8, 9),
        grad_paths=("expert.w1.kernel", "expert.w2.kernel", "expert.w3.kernel"),
        manifold_fn=_hyperboloid,
        output_is_manifold_point=True,
        has_input_space=False,
    ),
    # The gate returns Euclidean routing weights, not a point.
    LayerSpec(
        id="helm_moe_gate",
        make_layer=lambda dtype, input_space: _GateWeights(
            HyperboloidMoEGate(dim=9, num_experts=6, top_k=2, rngs=nnx.Rngs(0), param_dtype=dtype)
        ),
        make_tangent=lambda dtype: _tangent((8, 9), dtype, zero_time=True, scale=0.2),
        out_shape=(8, 2),
        grad_paths=("gate.kernel",),
        manifold_fn=_hyperboloid,
        output_is_manifold_point=False,
        has_input_space=False,
    ),
    # Token ids in, points out: the input is not a lifted tangent draw.
    LayerSpec(
        id="helm_embedding",
        make_layer=lambda dtype, input_space: _EmbeddingAtCurvature(
            HyperboloidEmbedding(num_embeddings=16, dim=9, rngs=nnx.Rngs(0), param_dtype=dtype, c=1.0)
        ),
        make_tangent=lambda dtype: jnp.zeros((2, 5), dtype=jnp.int32),  # unused: make_input replaces it
        out_shape=(2, 5, 9),
        grad_paths=("embedding.embedding",),
        manifold_fn=_hyperboloid,
        output_is_manifold_point=True,
        has_input_space=False,
        make_input=lambda dtype, c: jax.random.randint(jax.random.PRNGKey(0), (2, 5), 0, 16),
    ),
    # --- Hypformer attention on (B, S, A) sequences, one curvature for c_in / c_attn / c_out ---
    _module_spec(
        "hypformer_full_attention",
        lambda dtype: _AttentionAtOneCurvature(
            HyperboloidFullAttention(in_dim=9, out_dim=9, num_heads=2, rngs=nnx.Rngs(0), param_dtype=dtype)
        ),
        (2, 5, 9),
        manifold_fn=_hyperboloid,
        grad_paths=(
            "attention.query_projections.0.kernel",
            "attention.key_projections.1.kernel",
            "attention.value_projections.0.kernel",
            "attention.log_tau",
        ),
        zero_time=True,
    ),
    _module_spec(
        "hypformer_full_attention_variance",
        lambda dtype: _AttentionAtOneCurvature(
            HyperboloidFullAttention(
                in_dim=9, out_dim=9, num_heads=2, rngs=nnx.Rngs(0), param_dtype=dtype, centroid_form="variance"
            )
        ),
        (2, 5, 9),
        manifold_fn=_hyperboloid,
        grad_paths=(
            "attention.query_projections.0.kernel",
            "attention.key_projections.1.kernel",
            "attention.value_projections.0.kernel",
            "attention.log_tau",
        ),
        zero_time=True,
    ),
    _module_spec(
        "hypformer_linear_attention",
        lambda dtype: _AttentionAtOneCurvature(
            HyperboloidLinearAttention(in_dim=9, out_dim=9, num_heads=2, rngs=nnx.Rngs(0), param_dtype=dtype)
        ),
        (2, 5, 9),
        manifold_fn=_hyperboloid,
        grad_paths=(
            "attention.query_projections.0.kernel",
            "attention.key_projections.1.kernel",
            "attention.value_projections.0.kernel",
            "attention.residual_proj.kernel",
        ),
        zero_time=True,
    ),
    _module_spec(
        "hypformer_softmax_attention",
        lambda dtype: _AttentionAtOneCurvature(
            HyperboloidSoftmaxAttention(in_dim=9, out_dim=9, num_heads=2, rngs=nnx.Rngs(0), param_dtype=dtype)
        ),
        (2, 5, 9),
        manifold_fn=_hyperboloid,
        grad_paths=(
            "attention.query_projections.0.kernel",
            "attention.key_projections.1.kernel",
            "attention.value_projections.0.kernel",
            "attention.residual_proj.kernel",
        ),
        zero_time=True,
    ),
    # Learnable weight and learnable scale, so both parameters reach the gradient contract.
    _module_spec(
        "lorentz_residual",
        lambda dtype: _ResidualWithRolledBatch(
            HyperboloidResidual(scale=True, init_gamma=3.0, learnable_scale=True, param_dtype=dtype)
        ),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("residual.w_y_raw", "residual.gamma_raw"),
        zero_time=True,
    ),
    _module_spec(
        "hypformer_positional_encoding",
        lambda dtype: HyperboloidPositionalEncoding(dim=9, rngs=nnx.Rngs(0), param_dtype=dtype),
        (2, 5, 9),
        manifold_fn=_hyperboloid,
        grad_paths=("htc_linear.kernel", "htc_linear.bias"),
        zero_time=True,
    ),
    _module_spec(
        "hyperbolic_rope",
        lambda dtype: _RoPEAtTokenIndex(HyperboloidRoPE(dim=9)),
        (2, 5, 9),
        manifold_fn=_hyperboloid,
        zero_time=True,
    ),
    # --- Poincaré conv (default id_init) ---
    _conv_spec(PoincarePPConv2D, id_="conv_poincare", manifold_fn=_poincare),
    # --- Gyro normalizations (train mode for the batch norms), on manifold points ---
    _module_spec(
        "gyro_bn_hyperboloid",
        lambda dtype: HyperboloidGyroBatchNorm(dim=6, param_dtype=dtype, dtype=_hyperboloid(dtype).dtype),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("gamma", "bias"),
        zero_time=True,
    ),
    _module_spec(
        "gyro_bn_pv",
        lambda dtype: PVGyroBatchNorm(dim=5, param_dtype=dtype, dtype=_proper_velocity(dtype).dtype),
        (8, 5),
        manifold_fn=_proper_velocity,
        grad_paths=("gamma", "bias"),
    ),
    _module_spec(
        "gyro_rms_hyperboloid",
        lambda dtype: HyperboloidGyroRMSNorm(dim=6, use_bias=True, param_dtype=dtype, dtype=_hyperboloid(dtype).dtype),
        (8, 6),
        manifold_fn=_hyperboloid,
        grad_paths=("gamma", "bias"),
        zero_time=True,
    ),
    _module_spec(
        "gyro_rms_pv",
        lambda dtype: PVGyroRMSNorm(dim=5, use_bias=True, param_dtype=dtype, dtype=_proper_velocity(dtype).dtype),
        (8, 5),
        manifold_fn=_proper_velocity,
        grad_paths=("gamma", "bias"),
    ),
    _module_spec(
        "gyro_rms_poincare",
        lambda dtype: PoincareGyroRMSNorm(dim=5, use_bias=True, param_dtype=dtype, dtype=_poincare(dtype).dtype),
        (8, 5),
        manifold_fn=_poincare,
        grad_paths=("gamma", "bias"),
    ),
    # --- Tangent in, tangent out: the input is the tangent draw itself, not its lift ---
    _module_spec(
        "poincare_batchnorm2d",
        lambda dtype: PoincareBatchNorm2D(dim=3, param_dtype=dtype, dtype=_poincare(dtype).dtype),
        (CONV_B, CONV_HW, CONV_HW, 3),
        manifold_fn=_poincare,
        grad_paths=("mean", "var"),
        output_is_manifold_point=False,
        make_input=lambda dtype, c: _tangent((CONV_B, CONV_HW, CONV_HW, 3), dtype, scale=0.2),
    ),
    # The embedding VQ's codebook is an EMA buffer, not a Param, so it has no gradient row.
    _module_spec(
        "vq_embedding_poincare",
        lambda dtype: _VQQuantized(
            PoincareVQEmbedding(num_codes=6, dim=5, rngs=nnx.Rngs(0), init_scale=0.3, param_dtype=dtype, dtype=dtype)
        ),
        (16, 5),
        manifold_fn=_poincare,
        output_is_manifold_point=False,
        make_input=lambda dtype, c: _tangent((16, 5), dtype, scale=0.3),
    ),
    _module_spec(
        "vq_mlr_poincare",
        _vq_mlr_eval,
        (16, 5),
        manifold_fn=_poincare,
        grad_paths=("vq.mlr.kernel", "vq.mlr.bias"),
        output_is_manifold_point=False,
        make_input=lambda dtype, c: _tangent((16, 5), dtype, scale=0.3),
    ),
    *_activation_specs(),
)

CONV_SPECS = tuple(s for s in SPECS if s.make_conv is not None)
MANIFOLD_SPECS = tuple(s for s in SPECS if s.output_is_manifold_point)
TANGENT_SPECS = tuple(s for s in SPECS if s.has_input_space)
# Parameter-free rows (activations, HyperbolicRoPE, the EMA-codebook VQ) have no gradient to check.
GRAD_SPECS = tuple(s for s in SPECS if s.grad_paths)
# ProperVelocity is unconstrained (``is_in_manifold`` == ``isfinite``), so a
# curvature sweep of its membership check carries no information.
CURVATURE_SPECS = tuple(s for s in MANIFOLD_SPECS if s.manifold_fn is not _proper_velocity)


def _ids(specs):
    return [s.id for s in specs]


# Library bugs a row exposes, one contract test each, kept as strict xfails so the fix flips them:
# (test name, spec id) -> (cause, the exception it raises).
# (test name, row id) -> (reason, exception type). Empty at present: the one entry it held,
# `HypConv2DPoincare` raising ConcretizationTypeError when built inside a jit trace, is fixed.
_KNOWN_FAILURES: dict[tuple[str, str], tuple[str, type[Exception]]] = {}


def _params_with_known_failures(specs, test_name):
    """``specs`` as pytest params, with a strict xfail on the rows listed in ``_KNOWN_FAILURES`` for ``test_name``."""
    params = []
    for s in specs:
        known = _KNOWN_FAILURES.get((test_name, s.id))
        marks = (pytest.mark.xfail(strict=True, reason=known[0], raises=known[1]),) if known else ()
        params.append(pytest.param(s, id=s.id, marks=marks))
    return params


def _make_input(spec, dtype, c):
    """The layer's ``input_space="manifold"`` input: a lifted tangent draw."""
    if spec.make_input is not None:
        return spec.make_input(dtype, c)
    v = spec.make_tangent(dtype)
    if spec.manifold_fn is None:
        return v
    return _lift(v, spec.manifold_fn(dtype), c)


def _assert_on_manifold(spec, y, dtype, c):
    manifold = spec.manifold_fn(dtype)
    y_ND = y.reshape(-1, y.shape[-1])
    on = jax.vmap(partial(manifold.is_in_manifold, c=c))(y_ND)
    assert bool(on.all()), f"{spec.id}: output left the manifold at c={c}"


# --------------------------------------------------------------------------- #
# Contract 1 — forward: shape, dtype, finiteness, manifold membership, jit == eager
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec", SPECS, ids=_ids(SPECS))
def test_forward_contract(spec):
    """Shape/dtype/finiteness of the forward, and that ``nnx.jit`` reproduces it exactly.

    Structural assertions, so float32 only (B1): output shape and the jit/eager
    code path do not branch on dtype, and float32 is the stricter dtype check
    (it is the one that a silent x64 promotion would break).
    """
    dtype = jnp.float32
    layer = spec.make_layer(dtype, "manifold")
    x = _make_input(spec, dtype, spec.c)

    y = layer(x, spec.c)

    assert y.shape == spec.out_shape
    assert y.dtype == dtype
    assert jnp.isfinite(y).all()
    if spec.output_is_manifold_point:
        _assert_on_manifold(spec, y, dtype, spec.c)

    @nnx.jit
    def forward(module, inputs, curvature):
        return module(inputs, c=curvature)

    y_jit = forward(layer, x, spec.c)
    assert y_jit.shape == y.shape
    assert jnp.allclose(y_jit, y, atol=1e-5, rtol=1e-5), f"{spec.id}: jitted forward differs from eager"


@pytest.mark.parametrize("jit", [jax.jit, nnx.jit], ids=["jax.jit", "nnx.jit"])
@pytest.mark.parametrize("spec", _params_with_known_failures(SPECS, "test_builds_inside_jit"))
def test_builds_inside_jit(spec, jit):
    """The constructor runs inside a jit trace and builds the same parameters as eagerly.

    RL libraries build their networks inside the jitted train function, where every ``jnp`` op is
    a tracer: a constructor check that needs a concrete value (``float(jnp.sinh(v_max))`` used to)
    raises ``ConcretizationTypeError`` there. The compiled init rounds differently from the eager
    one in the last bit, so the parameters are compared to float32 rounding, not bitwise.
    """
    dtype = jnp.float32

    def build():
        return jax.tree.leaves(nnx.state(spec.make_layer(dtype, "manifold"), nnx.Param))

    params_jit = jit(build)()
    params_eager = build()
    assert len(params_jit) == len(params_eager)
    for p_jit, p_eager in zip(params_jit, params_eager, strict=True):
        assert jnp.allclose(p_jit, p_eager, rtol=1e-6, atol=1e-6), f"{spec.id}: parameters built inside jit differ from eager"


# --------------------------------------------------------------------------- #
# Contract 2 — manifold membership across curvatures
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("c", [0.5, 2.0])
@pytest.mark.parametrize("spec", CURVATURE_SPECS, ids=_ids(CURVATURE_SPECS))
def test_output_on_manifold_across_curvatures(spec, c):
    """A manifold-valued layer must return manifold points at non-unit curvature too."""
    dtype = jnp.float32
    layer = spec.make_layer(dtype, "manifold")
    x = _make_input(spec, dtype, c)

    y = layer(x, c=c)

    assert jnp.isfinite(y).all()
    _assert_on_manifold(spec, y, dtype, c)


# --------------------------------------------------------------------------- #
# Contract 3 — gradients: finite, nonzero, and jit == eager
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("spec", GRAD_SPECS, ids=_ids(GRAD_SPECS))
def test_gradient_contract(spec, dtype):
    """Every declared parameter gets a finite gradient, the first one is nonzero,
    and ``nnx.jit`` produces the same gradient as the eager computation.

    The dtype axis is load-bearing here: float32 is where an unguarded ``norm``
    or ``atanh`` at a singular point turns a gradient into NaN.
    """
    layer = spec.make_layer(dtype, "manifold")
    x = _make_input(spec, dtype, spec.c)

    def loss_fn(model):
        return jnp.sum(model(x, spec.c) ** 2)

    loss, grads_eager = nnx.value_and_grad(loss_fn)(layer)

    assert jnp.isfinite(loss)
    for path in spec.grad_paths:
        g = _resolve(grads_eager, path)[...]
        assert jnp.isfinite(g).all(), f"{spec.id}: non-finite gradient for {path}"

    # Non-trivial signal: at least one entry of the primary parameter moves.
    primary = _resolve(grads_eager, spec.grad_paths[0])[...]
    assert jnp.any(jnp.abs(primary) > 0), f"{spec.id}: gradient for {spec.grad_paths[0]} is identically zero"

    @nnx.jit
    def jitted_grad(module, inputs, curvature):
        return nnx.grad(lambda m: jnp.sum(m(inputs, c=curvature) ** 2))(module)

    grads_jit = jitted_grad(layer, x, spec.c)

    # Gradient entries within one kernel span several orders of magnitude, so the
    # jit/eager tolerance is scaled by the largest entry rather than absolute. XLA fusion
    # reassociation noise on the small (cancellation-dominated) entries measures up to
    # ~1.2e-5 of the largest entry in f32 depending on host, hence 1e-4 headroom.
    rel = _tol(dtype, 1e-4, 1e-11)
    for path in spec.grad_paths:
        g_e = _resolve(grads_eager, path)[...]
        g_j = _resolve(grads_jit, path)[...]
        atol = rel * float(jnp.maximum(jnp.max(jnp.abs(g_e)), 1.0))
        assert jnp.allclose(g_j, g_e, atol=atol, rtol=1e-4), f"{spec.id}: jitted gradient differs for {path}"


# --------------------------------------------------------------------------- #
# Contract 4 — the two input_space branches must agree
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec", TANGENT_SPECS, ids=_ids(TANGENT_SPECS))
def test_tangent_input_contract(spec):
    """``input_space="tangent"`` is exactly an internal ``expmap_0`` then the manifold branch.

    The old ``test_tangent_input`` / ``test_input_space`` clones only checked
    that each branch produced a finite on-manifold output; they never checked
    that the branches agree, so a dropped or wrongly-curved internal lift would
    have survived.  float64 only: this is an exact-agreement assertion, and at
    float32 the tolerance would have to be loosened by five orders of magnitude.
    """
    dtype = jnp.float64
    manifold = spec.manifold_fn(dtype)
    v = spec.make_tangent(dtype)
    x = _lift(v, manifold, spec.c)

    layer_tangent = spec.make_layer(dtype, "tangent")
    layer_manifold = spec.make_layer(dtype, "manifold")

    y_tangent = layer_tangent(v, spec.c)
    y_manifold = layer_manifold(x, spec.c)

    assert y_tangent.shape == spec.out_shape
    assert jnp.allclose(y_tangent, y_manifold, atol=1e-9), (
        f"{spec.id}: input_space='tangent' disagrees with an explicit expmap_0 + 'manifold'"
    )


# --------------------------------------------------------------------------- #
# Contract 5 — conv spatial arithmetic (kernel size, padding, stride)
# --------------------------------------------------------------------------- #
_CONV_SHAPE_CASES = [
    # (kernel_size, padding, stride)
    (1, "SAME", 1),
    (3, "VALID", 1),
    (3, "SAME", 2),
]


@pytest.mark.parametrize("kernel_size, padding, stride", _CONV_SHAPE_CASES)
@pytest.mark.parametrize("spec", CONV_SPECS, ids=_ids(CONV_SPECS))
def test_conv_spatial_shape(spec, kernel_size, padding, stride):
    """Output spatial size follows the padding/stride arithmetic (dtype-independent)."""
    dtype = jnp.float32
    height = width = 8
    v = _tangent(
        (CONV_B, height, width, spec.conv_in_channels),
        dtype,
        zero_time=spec.manifold_fn is _hyperboloid,
        scale=0.2,
    )
    x = _lift(v, spec.manifold_fn(dtype), 1.0)

    layer = spec.make_conv(dtype, kernel_size, padding, stride)
    y = layer(x, c=1.0)

    if padding == "SAME":
        expected_h = (height + stride - 1) // stride
        expected_w = (width + stride - 1) // stride
    else:
        expected_h = (height - kernel_size) // stride + 1
        expected_w = (width - kernel_size) // stride + 1

    assert y.shape == (CONV_B, expected_h, expected_w, spec.conv_out_channels)
    assert jnp.isfinite(y).all()


def test_lorentz_conv2d_int_kernel_size_convolves_both_axes():
    """``LorentzConv2D(..., kernel_size=3)`` is a 3x3 convolution, as its docstring says (int or pair).

    Up to 1.5.2 the int went to ``nnx.Conv`` unchanged, and Flax reads an int as a 1-tuple: a 1-D
    convolution over the width axis with kernel ``(3, C_in - 1, C_out - 1)``.
    """
    dtype = jnp.float32
    layer = HyperboloidHRCConv2D(in_channels=3, out_channels=3, kernel_size=3, rngs=nnx.Rngs(0), padding="VALID")
    v = _tangent((CONV_B, 8, 8, 3), dtype, zero_time=True, scale=0.2)
    y = layer(_lift(v, _hyperboloid(dtype), 1.0), 1.0)
    assert y.shape == (CONV_B, 6, 6, 3)
    assert layer.conv.kernel[...].shape == (3, 3, 2, 2)
    strided = HyperboloidHRCConv2D(in_channels=3, out_channels=3, kernel_size=3, rngs=nnx.Rngs(0), stride=2, padding="VALID")
    assert strided(_lift(v, _hyperboloid(dtype), 1.0), 1.0).shape == (CONV_B, 3, 3, 3)


def test_hrc_conv2d_rebuilds_the_time_coordinate_without_a_floor():
    """``HyperboloidHRCConv2D`` rebuilds ``sqrt(‖y_s‖² + 1/c)`` with no floor, and takes no ``eps``.

    A zero convolution maps every pixel to the origin, whose time coordinate is ``sqrt(1/c)`` at every
    ``c > 0``. At ``c = 1e8`` the former floor at ``1e-7`` returned ``sqrt(1e-7) = 3.2e-4``, off the
    sheet, instead of ``1e-4``.
    """
    dtype = jnp.float32
    with pytest.raises(TypeError):
        HyperboloidHRCConv2D(in_channels=3, out_channels=4, kernel_size=3, rngs=nnx.Rngs(0), eps=1e-7)
    zero = HyperboloidHRCConv2D(in_channels=3, out_channels=4, kernel_size=3, rngs=nnx.Rngs(0))
    zero.conv.kernel[...] = jnp.zeros_like(zero.conv.kernel[...])
    zero.conv.bias[...] = jnp.zeros_like(zero.conv.bias[...])
    for c in (10.0, 1e8):
        # Scaled radius 0.2 at every c, so the lifted input stays finite.
        v = _tangent((CONV_B, 6, 6, 3), dtype, zero_time=True, scale=0.2 / c**0.5)
        y = zero(_lift(v, _hyperboloid(dtype), c), c)
        origin_time = jnp.sqrt(jnp.asarray(1.0, dtype) / jnp.asarray(c, dtype))
        assert bool(jnp.all(y[..., 0] == origin_time)) and bool(jnp.all(y[..., 1:] == 0.0)), c
