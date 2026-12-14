"""Regression guards: float32 NN layers must stay float32 under global x64.

``tests/conftest.py`` enables ``jax_enable_x64`` globally. Under that flag any
array built without an explicit ``dtype=`` (weight inits via ``jax.random.*``,
``jnp.zeros/full``, and ``jnp.arange``) is float64. If a layer then combines such
a value with a float32 input in a raw einsum/matmul/concat — i.e. *before* a
``_cast``-ing manifold method — the whole computation silently promotes to
float64, ignoring the manifold dtype contract.

Each test below constructs a float32 manifold + layer, feeds an explicitly
float32 input, and asserts the output (and any persistent state) stays float32.
These would fail on the un-cast code paths the boundary casts now guard.

The same leak enters through a float64 *curvature*: a Python-float ``c`` is weak-typed and
adopts float32, but ``np.float64(c)`` or a float64 ``jnp`` scalar is strong and promoted every
layer that used ``c`` before casting it. ``test_float64_curvature_keeps_float32`` covers every
public layer and functional op with both spellings.

Dimension key: B batch  S sequence  H W feature-map height/width  A ambient dim (spatial + 1)
  D spatial dim  M points averaged  N midpoints  I O in/out dim
"""

import functools
import json
import os
import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from jax.scipy.special import digamma

from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.manifolds.proper_velocity import ProperVelocity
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
    build_spacelike_V,
    busemann_fc_poincare_output,
    extract_patches,
    hope,
    hope_rotate_space,
    hyperboloid_avg_pool2d,
    hyperboloid_gelu,
    hyperboloid_hrc,
    hyperboloid_htc,
    hyperboloid_leaky_relu,
    hyperboloid_midpoint,
    hyperboloid_relu,
    hyperboloid_residual,
    hyperboloid_scale,
    hyperboloid_swish,
    hyperboloid_tanh,
    poincare_weighted_midpoint,
    sinh_lift_to_hyperboloid,
    spatial_to_hyperboloid,
)
from hyperbolix.optim import mark_manifold_param, riemannian_adam, riemannian_sgd

F32 = jnp.float32
F64 = jnp.float64


def _hyperboloid_points(key, batch, ambient, c=1.0):
    """A batch of float32 points on the hyperboloid of ambient dim ``ambient``."""
    v = jax.random.normal(key, (batch, ambient), dtype=F32) * 0.1
    return jax.vmap(Hyperboloid(dtype=F32).expmap_0, in_axes=(0, None))(v, c)


def test_x64_is_globally_enabled():
    """Sanity check: the leaks only matter when x64 is on (conftest enables it)."""
    assert jax.config.jax_enable_x64 is True


def test_hope_respects_float32():
    # HOPE rotary encoding: jnp.arange(0, d, 2)/d previously forced float64 freqs.
    key = jax.random.PRNGKey(0)
    batch, seq, d = 2, 6, 8  # spatial d must be even; ambient = d + 1
    tangent = jax.random.normal(key, (batch, seq, d + 1), dtype=F32) * 0.1
    z = jax.vmap(jax.vmap(Hyperboloid(dtype=F32).expmap_0, in_axes=(0, None)), in_axes=(0, None))(tangent, 1.0)
    positions = jnp.arange(seq)  # int — must not drag the output to float64

    out = hope(z, positions, 1.0)
    assert out.dtype == F32


def test_hope_rotate_space_respects_float32():
    # The rotation angles positions * theta come from jnp.arange / a float base; they must not promote.
    space = jax.random.normal(jax.random.PRNGKey(0), (2, 6, 8), dtype=F32)
    assert hope_rotate_space(space, jnp.arange(6)).dtype == F32  # (S,) positions
    assert hope_rotate_space(space, jnp.tile(jnp.arange(6), (2, 1))).dtype == F32  # (B, S) positions


def test_htclinear_respects_float32():
    # HTCLinear: out = z @ kernel; kernel is float64 under x64 without the cast.
    x = _hyperboloid_points(jax.random.PRNGKey(1), batch=8, ambient=5)
    layer = HyperboloidHTCLinear(in_dim=5, out_dim=9, rngs=nnx.Rngs(0))
    assert layer(x, 1.0, c_out=1.0).dtype == F32


def test_lorentz_mla_respects_float32():
    # HOPE angles, the score temperature, the softmax and the centroid all mix float32 data with
    # scalars/tables that are float64 under x64 unless cast.
    x = _hyperboloid_points(jax.random.PRNGKey(10), batch=2 * 5, ambient=9).reshape(2, 5, 9)
    layer = HyperboloidMLA(
        dim=9, num_heads=2, kv_lora_rank=4, qk_nope_head_dim=3, qk_rope_head_dim=5, v_head_dim=4, rngs=nnx.Rngs(0)
    )
    assert layer(x, 1.0, causal=True).dtype == F32
    assert layer(x, 1.0, positions=jnp.tile(jnp.arange(5), (2, 1)), causal=True).dtype == F32


def test_lorentz_moe_respects_float32():
    # Learnable expert curvatures are float32 params; the gate scores, one-hot weights and the
    # stacked-expert vmap must keep the float32 activations.
    x = _hyperboloid_points(jax.random.PRNGKey(11), batch=2 * 5, ambient=9).reshape(2, 5, 9)
    moe = HyperboloidMoE(dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0))
    out, stats = moe(x, 1.0)
    assert out.dtype == F32
    assert stats.affinity.dtype == F32
    assert stats.mask.dtype == F32
    weights, _, _ = moe.gate(x.reshape(-1, 9))
    assert weights.dtype == F32


def test_lorentz_swiglu_respects_float32():
    x = _hyperboloid_points(jax.random.PRNGKey(12), batch=8, ambient=9)
    expert = HyperboloidSwiGLU(dim=9, inter_dim=6, rngs=nnx.Rngs(0))
    assert expert(x, 1.0, c_expert=0.5).dtype == F32


@pytest.mark.parametrize("parameterization", ["manifold", "spatial"])
def test_lorentz_embedding_respects_float32(parameterization):
    # The table init (jax.random.normal) and the sqrt(c / c_out) map are the promotion sites.
    emb = HyperboloidEmbedding(num_embeddings=16, dim=9, rngs=nnx.Rngs(0), parameterization=parameterization, c=1.0)
    ids = jnp.arange(6).reshape(2, 3)
    assert emb.embedding[...].dtype == F32
    assert emb(ids, 1.0).dtype == F32
    assert emb(ids, 0.5).dtype == F32


def test_fhcnn_linear_respects_float32():
    # _fhcnn_forward: einsum(x, kernel) + bias before spatial_to_hyperboloid.
    manifold = Hyperboloid(dtype=F32)
    x = _hyperboloid_points(jax.random.PRNGKey(2), batch=8, ambient=6)
    layer = HyperboloidFHCNNLinear(
        in_dim=6, out_dim=10, rngs=nnx.Rngs(0), input_space="manifold", init="reference", dtype=manifold.dtype
    )
    assert layer(x, 1.0).dtype == F32


def test_fhnn_linear_respects_float32():
    # _fhnn_forward: same einsum-before-reconstruction path as FHCNN.
    manifold = Hyperboloid(dtype=F32)
    x = _hyperboloid_points(jax.random.PRNGKey(3), batch=8, ambient=6)
    layer = HyperboloidFHNNLinear(
        in_dim=6, out_dim=10, rngs=nnx.Rngs(0), input_space="manifold", deterministic=True, dtype=manifold.dtype
    )
    assert layer(x, 1.0).dtype == F32


def test_poincare_linear_respects_float32():
    # HypLinearPoincare: jnp.einsum(x_BI, kernel) in tangent space.
    manifold = Poincare(dtype=F32)
    x = jax.random.normal(jax.random.PRNGKey(4), (8, 5), dtype=F32) * 0.1  # tangent input
    layer = PoincareGaneaLinear(in_dim=5, out_dim=3, input_space="tangent", rngs=nnx.Rngs(0), c=1.0, dtype=manifold.dtype)
    assert layer(x, 1.0).dtype == F32


def test_poincare_batchnorm_respects_float32():
    # var / running stats were float64 params; the tangent-space scaling promoted.
    manifold = Poincare(dtype=F32)
    bn = PoincareBatchNorm2D(dim=8, dtype=manifold.dtype)
    x = jax.random.normal(jax.random.PRNGKey(5), (2, 4, 4, 8), dtype=F32) * 0.1  # tangent input
    out = bn(x, 1.0)  # train mode (default) — also updates running stats
    assert out.dtype == F32
    # Persistent state must not silently become float64 either.
    assert bn.running_mean[...].dtype == F32
    assert bn.running_var[...].dtype == F32
    assert bn.var[...].dtype == F32


def test_fgg_mean_only_batchnorm_respects_float32():
    # bias / running_mean were float64; z - mean + bias promoted under x64.
    bn = HyperboloidFGGBatchNorm(dim=9)
    x = _hyperboloid_points(jax.random.PRNGKey(6), batch=16, ambient=9)
    out = bn(x, 1.0, c_out=1.0)  # train mode — updates running_mean
    assert out.dtype == F32
    assert bn.running_mean[...].dtype == F32


def test_beta_concat_respects_float32():
    # jax.scipy.special.beta returns a STRONG float64 scalar under x64 (most
    # scalar math stays weak-typed); the unscaled ratio promoted the tangent
    # concat to float64 even for a float32 manifold.
    manifold = Poincare(dtype=F32)
    points = jax.random.uniform(jax.random.PRNGKey(7), (4, 3), dtype=F32, minval=-0.1, maxval=0.1)
    assert manifold.beta_concat(points, 1.0).dtype == F32


def _one_adam_step(layer, x, c):
    """Run a single Adam step so weak-typed scalar params turn strong float64.

    Init-time forwards cannot catch the scale-param leak: jnp.array(2.3) is
    weak-typed and adopts float32 in the forward. Optimizer arithmetic drops
    the weak flag, so from step 2 onward an un-cast scale promotes the layer.
    """
    optimizer = nnx.Optimizer(layer, optax.adam(1e-3), wrt=nnx.Param)
    grads = nnx.grad(lambda model: jnp.sum(model(x, c=c) ** 2))(layer)
    optimizer.update(layer, grads)


def test_fhcnn_learnable_scale_respects_float32_after_optimizer_step():
    # learnable_scale=True + normalize=True exercises jnp.exp(scale) in
    # _fhcnn_forward; kernel/bias were cast but the scale param was not.
    manifold = Hyperboloid(dtype=F32)
    x = _hyperboloid_points(jax.random.PRNGKey(8), batch=8, ambient=6)
    layer = HyperboloidFHCNNLinear(
        in_dim=6,
        out_dim=10,
        rngs=nnx.Rngs(0),
        learnable_scale=True,
        normalize=True,
        input_space="manifold",
        init="reference",
        dtype=manifold.dtype,
    )
    _one_adam_step(layer, x, c=1.0)
    assert layer(x, 1.0).dtype == F32


def test_fhnn_linear_respects_float32_after_optimizer_step():
    # FHNN's scale is always learnable and always used (time coordinate).
    manifold = Hyperboloid(dtype=F32)
    x = _hyperboloid_points(jax.random.PRNGKey(9), batch=8, ambient=6)
    layer = HyperboloidFHNNLinear(
        in_dim=6, out_dim=10, rngs=nnx.Rngs(0), input_space="manifold", deterministic=True, dtype=manifold.dtype
    )
    _one_adam_step(layer, x, c=1.0)
    assert layer(x, 1.0).dtype == F32


# ---------------------------------------------------------------------------
# A float64 curvature (np.float64 or a float64 jnp scalar) must not promote a
# float32 layer. Each case below is fn(c) -> output on float32 inputs and, where
# the entry point has one, a float32 manifold; it is called once with the
# Python float C_VAL (the reference) and once with each float64 spelling.
# ---------------------------------------------------------------------------

C_VAL = 0.7
C64_SPELLINGS = {
    "np.float64": np.float64,
    "jnp_f64": lambda value: jnp.asarray(value, dtype=F64),
}


def _like_c(c, value):
    """``value`` spelled like ``c`` (Python float, np.float64 or float64 jnp scalar)."""
    if isinstance(c, jax.Array):
        return jnp.asarray(value, dtype=c.dtype)
    if isinstance(c, np.floating):
        return type(c)(value)
    return value


@functools.cache
def _h(shape, seed=0):
    """Float32 hyperboloid points on the C_VAL sheet; ``shape`` ends in the ambient dim A."""
    ambient = shape[-1]
    batch = int(np.prod(shape[:-1]))
    return _hyperboloid_points(jax.random.PRNGKey(100 + seed), batch, ambient, c=C_VAL).reshape(shape)


@functools.cache
def _t(shape, seed=0, scale=0.3):
    """Float32 Euclidean / tangent draw."""
    return jax.random.normal(jax.random.PRNGKey(200 + seed), shape, dtype=F32) * scale


@functools.cache
def _p(shape, seed=0):
    """Float32 Poincaré-ball points at curvature C_VAL."""
    flat_ND = _t(shape, seed).reshape(-1, shape[-1])
    return jax.vmap(Poincare(dtype=F32).expmap_0, in_axes=(0, None))(flat_ND, C_VAL).reshape(shape)


def _rngs():
    return nnx.Rngs(0)


H32 = Hyperboloid(dtype=F32)
P32 = Poincare(dtype=F32)
PV32 = ProperVelocity(dtype=F32)
SEQ_A = 9  # ambient dim of the sequence layers (attention, MLA, MoE, ...)


def _core_cases():
    x_BA, y_BA = _h((4, 6)), _h((4, 6), seed=1)
    x_BHWA = _h((2, 4, 4, 4), seed=2)
    x_BMA = _h((2, 5, 6), seed=3)
    w_BNM = jnp.abs(_t((2, 3, 5), seed=4))
    U_IO, b_O = _t((5, 7), seed=5), _t((7,), seed=6)
    s_BD = _t((4, 5), seed=7, scale=1.0)
    W_AD = _t((6, 5), seed=8)
    return {
        "core.build_spacelike_V": lambda c: build_spacelike_V(U_IO, b_O, c),
        "core.spatial_to_hyperboloid": lambda c: spatial_to_hyperboloid(s_BD, c, c_out=c),
        "core.sinh_lift_to_hyperboloid": lambda c: sinh_lift_to_hyperboloid(s_BD, c, v_max=10.0),
        "core.lorentz_midpoint[variance]": lambda c: hyperboloid_midpoint(x_BMA, w_BNM, c),
        "core.lorentz_midpoint[gemm]": lambda c: hyperboloid_midpoint(x_BMA, w_BNM, c, centroid_form="gemm"),
        "core.lorentz_residual": lambda c: hyperboloid_residual(x_BA, y_BA, c, w_y=0.7),
        # gamma is spelled like c, so the float64 legs also pass a float64 gamma.
        "core.lorentz_scale": lambda c: hyperboloid_scale(x_BA, c, gamma=_like_c(c, 1.5)),
        "core.hyp_avg_pool2d": lambda c: hyperboloid_avg_pool2d(x_BHWA, c),
        "core.hrc": lambda c: hyperboloid_hrc(x_BA, jax.nn.relu, c, c_out=c),
        "core.htc": lambda c: hyperboloid_htc(x_BA, lambda z_BA: z_BA @ W_AD, c, c_out=c),
        "core.htc[return_space]": lambda c: hyperboloid_htc(x_BA, lambda z_BA: z_BA @ W_AD, c, c_out=c, return_space=True),
        # np.float64 c used to raise a JAX FutureWarning here; the test turns it into an error.
        "core.extract_patches[origin]": lambda c: extract_patches(
            x_BHWA, c, kernel_size=(3, 3), stride=(1, 1), padding="SAME", pad_mode="origin"
        ),
    }


def _activation_cases():
    x_BA = _h((4, 6))
    cases = {
        f"act.{f.__name__}": functools.partial(f, x_BA)
        for f in (hyperboloid_relu, hyperboloid_leaky_relu, hyperboloid_tanh, hyperboloid_swish, hyperboloid_gelu)
    }
    for f in (hyperboloid_relu, hyperboloid_leaky_relu, hyperboloid_tanh, hyperboloid_swish, hyperboloid_gelu):
        cases[f"act.{f.__name__}[c_out]"] = functools.partial(lambda f_, c: f_(x_BA, c, c_out=c), f)
    return cases


def _hyperboloid_layer_cases():
    x_BA = _h((4, 6))
    x_BHWA = _h((2, 4, 4, 4), seed=2)
    return {
        "hyp.FHCNN[normalize]": lambda c: HyperboloidFHCNNLinear(
            in_dim=6, out_dim=8, rngs=_rngs(), normalize=True, input_space="manifold", init="reference", dtype=H32.dtype
        )(x_BA, c),
        "hyp.PLFC": lambda c: HyperboloidPLFCLinear(
            in_dim=6, out_dim=8, rngs=_rngs(), input_space="manifold", init="reference", init_scale=0.02, dtype=H32.dtype
        )(x_BA, c),
        "hyp.HTCLinear": lambda c: HyperboloidHTCLinear(in_dim=6, out_dim=8, rngs=_rngs())(x_BA, c, c_out=c),
        "hyp.HTCLinear[return_space]": lambda c: HyperboloidHTCLinear(in_dim=6, out_dim=8, rngs=_rngs())(
            x_BA, c, c_out=c, return_space=True
        ),
        "hyp.LorentzConv2D": lambda c: HyperboloidHRCConv2D(in_channels=4, out_channels=5, kernel_size=3, rngs=_rngs())(
            x_BHWA, c
        ),
        "hyp.HypConv2DHyperboloid": lambda c: HyperboloidFHCNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            input_space="manifold",
            pad_mode="edge",
            dtype=H32.dtype,
        )(x_BHWA, c),
        "hyp.HypConv2DHyperboloid[origin]": lambda c: HyperboloidFHCNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            pad_mode="origin",
            input_space="manifold",
            dtype=H32.dtype,
        )(x_BHWA, c),
        "hyp.ILNN": lambda c: HyperboloidILNNConv2D(
            in_channels=4, out_channels=5, kernel_size=3, rngs=_rngs(), input_space="manifold", dtype=H32.dtype
        )(x_BHWA, c),
        "hyp.FGGLinear": lambda c: HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=_rngs(), init_gain=1.0)(x_BA, c),
        "hyp.FGGConv2D": lambda c: HyperboloidFGGConv2D(
            in_channels=4, out_channels=5, kernel_size=3, rngs=_rngs(), init_gain=1.0, dtype=H32.dtype
        )(x_BHWA, c),
        "hyp.FGGLorentzMLR": lambda c: HyperboloidFGGMLR(in_dim=6, out_dim=3, rngs=_rngs())(x_BA, c),
        # Train mode: the same Rngs(0) seed draws the same mask in every leg.
        "hyp.HRCDropout": lambda c: HyperboloidHRCDropout(rate=0.3, rngs=_rngs())(x_BA, c, c_out=c),
        "hyp.HRCLayerNorm": lambda c: HyperboloidHRCLayerNorm(dim=6, rngs=_rngs())(x_BA, c, c_out=c),
        "hyp.HRCRMSNorm": lambda c: HyperboloidHRCRMSNorm(dim=6, rngs=_rngs())(x_BA, c, c_out=c),
        "hyp.HRCBatchNorm": lambda c: HyperboloidHRCBatchNorm(dim=6, rngs=_rngs())(x_BA, c, c_out=c),
        "hyp.FGGMeanOnlyBatchNorm": lambda c: HyperboloidFGGBatchNorm(dim=6)(x_BA, c, c_out=c),
    }


def _sequence_cases():
    a = SEQ_A
    x_BSA, y_BSA = _h((2, 5, a), seed=10), _h((2, 5, a), seed=11)
    ids_BS = jnp.arange(10).reshape(2, 5)
    positions_S = jnp.arange(5)
    return {
        "seq.HyperbolicFullAttention": lambda c: HyperboloidFullAttention(in_dim=a, out_dim=a, num_heads=2, rngs=_rngs())(
            x_BSA, c, c_attn=c, c_out=c, causal=False
        ),
        "seq.HyperbolicFullAttention[variance]": lambda c: HyperboloidFullAttention(
            in_dim=a, out_dim=a, num_heads=2, centroid_form="variance", rngs=_rngs()
        )(x_BSA, c, c_attn=c, c_out=c, causal=False),
        "seq.HyperbolicLinearAttention": lambda c: HyperboloidLinearAttention(in_dim=a, out_dim=a, num_heads=2, rngs=_rngs())(
            x_BSA, c, c_attn=c, c_out=c, causal=False
        ),
        "seq.HyperbolicSoftmaxAttention": lambda c: HyperboloidSoftmaxAttention(
            in_dim=a, out_dim=a, num_heads=2, rngs=_rngs()
        )(x_BSA, c, c_attn=c, c_out=c, causal=False),
        "seq.LorentzMLA": lambda c: HyperboloidMLA(
            dim=a, num_heads=2, kv_lora_rank=4, qk_nope_head_dim=3, qk_rope_head_dim=5, v_head_dim=4, rngs=_rngs()
        )(x_BSA, c, causal=True),
        "seq.LorentzSwiGLU": lambda c: HyperboloidSwiGLU(dim=a, inter_dim=6, rngs=_rngs())(x_BSA, c, c_expert=2.0 * c),
        "seq.LorentzResidual": lambda c: HyperboloidResidual()(x_BSA, y_BSA, c),
        "seq.LorentzResidual[scaled]": lambda c: HyperboloidResidual(scale=True, init_gamma=3.0, learnable_scale=True)(
            x_BSA, y_BSA, c
        ),
        "seq.HypformerPositionalEncoding": lambda c: HyperboloidPositionalEncoding(dim=a, rngs=_rngs())(x_BSA, c),
        "seq.HyperbolicRoPE": lambda c: HyperboloidRoPE(dim=a)(x_BSA, positions_S, c),
        "seq.hope": lambda c: hope(x_BSA, positions_S, c),
        "seq.LorentzMoE": lambda c: HyperboloidMoE(dim=a, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=_rngs())(
            x_BSA, c
        )[0],
        "seq.LorentzEmbedding": lambda c: HyperboloidEmbedding(num_embeddings=16, dim=a, c=c, rngs=_rngs())(ids_BS, c),
    }


def _poincare_busemann_cases():
    x5_BI, x6_BI = _p((8, 5)), _p((8, 6), seed=1)
    x7_BA = _h((8, 7), seed=12)
    v_BHWC = _t((2, 4, 4, 3), seed=13)
    x_BHWC = _p((2, 4, 4, 3), seed=13)
    return {
        "poincare.HypConv2DPoincare[tangent]": lambda c: PoincarePPConv2D(
            in_channels=3, out_channels=4, kernel_size=2, rngs=_rngs(), input_space="tangent", init="fan_in", dtype=P32.dtype
        )(v_BHWC, c),
        "poincare.HypConv2DPoincare[manifold]": lambda c: PoincarePPConv2D(
            in_channels=3, out_channels=4, kernel_size=2, rngs=_rngs(), input_space="manifold", init="fan_in", dtype=P32.dtype
        )(x_BHWC, c),
        "poincare.HypRegressionPoincare": lambda c: PoincareGaneaMLR(
            in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", c=1.0, dtype=P32.dtype
        )(x5_BI, c),
        "poincare.HypLinearPoincarePP": lambda c: PoincarePPLinear(
            in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", init="fan_in", dtype=P32.dtype
        )(x5_BI, c),
        "busemann.HypLinearPoincareBusemann": lambda c: PoincareBusemannLinear(
            in_dim=6, out_dim=4, rngs=_rngs(), use_gyro_bias=True, input_space="manifold", dtype=P32.dtype
        )(x6_BI, c),
        "busemann.HypLinearHyperboloidBusemann[gyro_bias]": lambda c: HyperboloidBusemannLinear(
            in_dim=7, out_dim=5, rngs=_rngs(), use_gyro_bias=True, input_space="manifold", dtype=H32.dtype
        )(x7_BA, c),
        "busemann.HypLinearHyperboloidBusemann": lambda c: HyperboloidBusemannLinear(
            in_dim=7, out_dim=5, rngs=_rngs(), input_space="manifold", dtype=H32.dtype
        )(x7_BA, c),
        "busemann.HypRegressionPoincareBusemann": lambda c: PoincareBusemannMLR(
            in_dim=6, out_dim=4, rngs=_rngs(), input_space="manifold", dtype=P32.dtype
        )(x6_BI, c),
        "busemann.HypRegressionHyperboloidBusemann": lambda c: HyperboloidBusemannMLR(
            in_dim=7, out_dim=4, rngs=_rngs(), input_space="manifold", dtype=H32.dtype
        )(x7_BA, c),
        "busemann.busemann_fc_poincare_output": lambda c: busemann_fc_poincare_output(
            _t((8, 4), seed=14, scale=2.0), c, v_max=10.0
        ),
        "hybrid.HyperPPFeatureScaling[alpha]": lambda c: HyperPPFeatureScaling(dim=5, alpha=0.9, rngs=_rngs())(
            _t((8, 5), seed=15, scale=1.0), c
        ),
    }


def _vq_mlr_eval():
    # Eval mode: a deterministic argmax instead of a Gumbel sample, so every leg selects the same codes.
    vq = PoincareVQMLR(num_codes=6, dim=5, rngs=_rngs(), dtype=jnp.float32)
    vq.eval()
    return vq


def _manifold_layer_cases():
    """Layers holding a manifold that the tables above miss: PV, the gyro norms, the VQ layers, ..."""
    x_BA = _h((8, 6))
    x_BHWA = _h((2, 4, 4, 4), seed=2)
    x5_BI = _p((8, 5))
    pv_BI = _t((8, 5), seed=16, scale=1.0)
    pv_BHWC = _t((2, 4, 4, 3), seed=17, scale=1.0)
    v_NC = _t((16, 5), seed=18)
    v_BHWC = _t((2, 4, 4, 3), seed=19)
    p_MC, w_NM = _p((6, 5), seed=20), jnp.abs(_t((3, 6), seed=21))
    return {
        "poincare.poincare_weighted_midpoint[variance]": lambda c: poincare_weighted_midpoint(p_MC, w_NM, c),
        "poincare.poincare_weighted_midpoint[gemm]": lambda c: poincare_weighted_midpoint(p_MC, w_NM, c, centroid_form="gemm"),
        "hyp.FHNN": lambda c: HyperboloidFHNNLinear(
            in_dim=6, out_dim=8, rngs=_rngs(), input_space="manifold", deterministic=True, dtype=H32.dtype
        )(x_BA, c),
        "hyp.HypConv2DHyperboloidFHNN": lambda c: HyperboloidFHNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            input_space="manifold",
            pad_mode="edge",
            deterministic=True,
            dtype=H32.dtype,
        )(x_BHWA, c),
        # An activation keeps the patch path (the default above runs the native convolution).
        "hyp.HypConv2DHyperboloidFHNN[patches]": lambda c: HyperboloidFHNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            activation=jnp.tanh,
            input_space="manifold",
            pad_mode="edge",
            deterministic=True,
            dtype=H32.dtype,
        )(x_BHWA, c),
        "hyp.HypRegressionHyperboloid": lambda c: HyperboloidFHCNNMLR(
            in_dim=6, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=H32.dtype
        )(x_BA, c),
        "poincare.HypLinearPoincare": lambda c: PoincareGaneaLinear(
            in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", c=1.0, dtype=P32.dtype
        )(x5_BI, c),
        "poincare.HypRegressionPoincarePP": lambda c: PoincarePPMLR(
            in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=P32.dtype
        )(x5_BI, c),
        "poincare.PoincareBatchNorm2D": lambda c: PoincareBatchNorm2D(dim=3, dtype=P32.dtype)(v_BHWC, c),
        # The VQ layers compute in `dtype`; the case reads the lifted points `z`.
        "poincare.HypVQEmbeddingPoincare": lambda c: (
            PoincareVQEmbedding(num_codes=6, dim=5, rngs=_rngs(), init_scale=0.3, dtype=jnp.float32)(v_NC, c).z
        ),
        "poincare.HypVQMLRPoincare": lambda c: _vq_mlr_eval()(v_NC, c).z,
        "pv.HypLinearPV": lambda c: PVLinear(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=PV32.dtype)(
            pv_BI, c
        ),
        "pv.HypRegressionPV": lambda c: PVMLR(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=PV32.dtype)(
            pv_BI, c
        ),
        "pv.HypConv2DPV": lambda c: PVConv2D(
            in_channels=3, out_channels=4, kernel_size=2, rngs=_rngs(), input_space="manifold", dtype=PV32.dtype
        )(pv_BHWC, c),
        # Train mode (the default) for the batch norms, so the batch statistics go through c.
        "gyro.HyperboloidGyroBatchNorm": lambda c: HyperboloidGyroBatchNorm(dim=6, dtype=H32.dtype)(x_BA, c),
        "gyro.HyperboloidGyroRMSNorm": lambda c: HyperboloidGyroRMSNorm(dim=6, use_bias=True, dtype=H32.dtype)(x_BA, c),
        "gyro.PoincareGyroRMSNorm": lambda c: PoincareGyroRMSNorm(dim=5, use_bias=True, dtype=P32.dtype)(x5_BI, c),
        "gyro.ProperVelocityGyroBatchNorm": lambda c: PVGyroBatchNorm(dim=5, dtype=PV32.dtype)(pv_BI, c),
        "gyro.ProperVelocityGyroRMSNorm": lambda c: PVGyroRMSNorm(dim=5, use_bias=True, dtype=PV32.dtype)(pv_BI, c),
    }


def _c64_cases():
    return {
        **_core_cases(),
        **_activation_cases(),
        **_hyperboloid_layer_cases(),
        **_sequence_cases(),
        **_poincare_busemann_cases(),
        **_manifold_layer_cases(),
    }


C64_CASE_NAMES = (
    "core.build_spacelike_V",
    "core.spatial_to_hyperboloid",
    "core.sinh_lift_to_hyperboloid",
    "core.lorentz_midpoint[variance]",
    "core.lorentz_midpoint[gemm]",
    "core.lorentz_residual",
    "core.lorentz_scale",
    "core.hyp_avg_pool2d",
    "core.hrc",
    "core.htc",
    "core.htc[return_space]",
    "core.extract_patches[origin]",
    *(
        f"act.{f.__name__}"
        for f in (hyperboloid_relu, hyperboloid_leaky_relu, hyperboloid_tanh, hyperboloid_swish, hyperboloid_gelu)
    ),
    *(
        f"act.{f.__name__}[c_out]"
        for f in (hyperboloid_relu, hyperboloid_leaky_relu, hyperboloid_tanh, hyperboloid_swish, hyperboloid_gelu)
    ),
    "hyp.FHCNN[normalize]",
    "hyp.PLFC",
    "hyp.HTCLinear",
    "hyp.HTCLinear[return_space]",
    "hyp.LorentzConv2D",
    "hyp.HypConv2DHyperboloid",
    "hyp.HypConv2DHyperboloid[origin]",
    "hyp.ILNN",
    "hyp.FGGLinear",
    "hyp.FGGConv2D",
    "hyp.FGGLorentzMLR",
    "hyp.HRCDropout",
    "hyp.HRCLayerNorm",
    "hyp.HRCRMSNorm",
    "hyp.HRCBatchNorm",
    "hyp.FGGMeanOnlyBatchNorm",
    "seq.HyperbolicFullAttention",
    "seq.HyperbolicFullAttention[variance]",
    "seq.HyperbolicLinearAttention",
    "seq.HyperbolicSoftmaxAttention",
    "seq.LorentzMLA",
    "seq.LorentzSwiGLU",
    "seq.LorentzResidual",
    "seq.LorentzResidual[scaled]",
    "seq.HypformerPositionalEncoding",
    "seq.HyperbolicRoPE",
    "seq.hope",
    "seq.LorentzMoE",
    "seq.LorentzEmbedding",
    "poincare.HypConv2DPoincare[tangent]",
    "poincare.HypConv2DPoincare[manifold]",
    "poincare.HypRegressionPoincare",
    "poincare.HypLinearPoincarePP",
    "busemann.HypLinearPoincareBusemann",
    "busemann.HypLinearHyperboloidBusemann[gyro_bias]",
    "busemann.HypLinearHyperboloidBusemann",
    "busemann.HypRegressionPoincareBusemann",
    "busemann.HypRegressionHyperboloidBusemann",
    "busemann.busemann_fc_poincare_output",
    "hybrid.HyperPPFeatureScaling[alpha]",
    "hyp.FHNN",
    "hyp.HypConv2DHyperboloidFHNN",
    "hyp.HypConv2DHyperboloidFHNN[patches]",
    "hyp.HypRegressionHyperboloid",
    "poincare.HypLinearPoincare",
    "poincare.HypRegressionPoincarePP",
    "poincare.poincare_weighted_midpoint[variance]",
    "poincare.poincare_weighted_midpoint[gemm]",
    "poincare.PoincareBatchNorm2D",
    "poincare.HypVQEmbeddingPoincare",
    "poincare.HypVQMLRPoincare",
    "pv.HypLinearPV",
    "pv.HypRegressionPV",
    "pv.HypConv2DPV",
    "gyro.HyperboloidGyroBatchNorm",
    "gyro.HyperboloidGyroRMSNorm",
    "gyro.PoincareGyroRMSNorm",
    "gyro.ProperVelocityGyroBatchNorm",
    "gyro.ProperVelocityGyroRMSNorm",
)


def test_c64_case_names_match_the_table():
    # The parametrize ids are spelled out so collection builds no arrays; keep them in sync.
    assert sorted(C64_CASE_NAMES) == sorted(_c64_cases())


def _assert_float32_like(out, ref, what):
    assert out.dtype == F32, f"{what}: output is {out.dtype}, expected float32"
    # Both legs compute in float32 from the same float32 inputs (the boundary casts turn every
    # float64 c into the same float32 value a Python float becomes); measured bit-identical on
    # CPU, the tolerance leaves a few float32 ulps.
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-6, atol=1e-6, err_msg=what)


@pytest.mark.parametrize("spelling", sorted(C64_SPELLINGS))
@pytest.mark.parametrize("name", C64_CASE_NAMES)
def test_float64_curvature_keeps_float32(name, spelling):
    fn = _c64_cases()[name]
    ref = fn(C_VAL)
    assert ref.dtype == F32, f"{name}: Python-float c already gives {ref.dtype}"
    with warnings.catch_warnings():
        # extract_patches(pad_mode="origin") built its padding value from c with a FutureWarning.
        warnings.simplefilter("error", FutureWarning)
        out = fn(C64_SPELLINGS[spelling](C_VAL))
    _assert_float32_like(out, ref, f"{name} with c as {spelling}")


def _vq_z(vq):
    """The VQ layers' lifted points ``z``, in the layer's compute dtype."""
    return lambda x, c: vq(x, c).z


# Layers with a manifold: a float64 input array (what jnp.asarray(numpy_array) gives under x64),
# a manifold point or a tangent vector, must still compute in the manifold's float32.
# busemann_fc_poincare_output and HyperPPFeatureScaling have no manifold, so their output
# legitimately follows a float64 input and they are not listed; neither is LorentzConv2D, whose
# manifold only validates the input family (its docstring: compute follows the input's dtype).
FLOAT64_INPUT_CASES = {
    "HypLinearHyperboloidFHCNN": lambda: (
        HyperboloidFHCNNLinear(in_dim=6, out_dim=8, rngs=_rngs(), input_space="manifold", init="reference", dtype=H32.dtype),
        _h((4, 6)),
    ),
    "HypLinearHyperboloidFHCNN[tangent]": lambda: (
        HyperboloidFHCNNLinear(in_dim=6, out_dim=8, rngs=_rngs(), input_space="tangent", init="reference", dtype=H32.dtype),
        _t((4, 6)).at[:, 0].set(0.0),
    ),
    "HypLinearHyperboloidFHNN": lambda: (
        HyperboloidFHNNLinear(in_dim=6, out_dim=8, rngs=_rngs(), input_space="manifold", deterministic=True, dtype=H32.dtype),
        _h((4, 6)),
    ),
    "HypLinearHyperboloidPLFC": lambda: (
        HyperboloidPLFCLinear(
            in_dim=6, out_dim=8, rngs=_rngs(), input_space="manifold", init="reference", init_scale=0.02, dtype=H32.dtype
        ),
        _h((4, 6)),
    ),
    "HypRegressionHyperboloid": lambda: (
        HyperboloidFHCNNMLR(in_dim=6, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=H32.dtype),
        _h((4, 6)),
    ),
    "HypConv2DHyperboloid": lambda: (
        HyperboloidFHCNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            input_space="manifold",
            pad_mode="edge",
            dtype=H32.dtype,
        ),
        _h((2, 4, 4, 4), seed=2),
    ),
    "HypConv2DHyperboloid[origin]": lambda: (
        HyperboloidFHCNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            pad_mode="origin",
            input_space="manifold",
            dtype=H32.dtype,
        ),
        _h((2, 4, 4, 4), seed=2),
    ),
    "HypConv2DHyperboloidFHNN": lambda: (
        HyperboloidFHNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            input_space="manifold",
            pad_mode="edge",
            deterministic=True,
            dtype=H32.dtype,
        ),
        _h((2, 4, 4, 4), seed=2),
    ),
    "HypConv2DHyperboloidFHNN[patches]": lambda: (
        HyperboloidFHNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=_rngs(),
            activation=jnp.tanh,
            input_space="manifold",
            pad_mode="edge",
            deterministic=True,
            dtype=H32.dtype,
        ),
        _h((2, 4, 4, 4), seed=2),
    ),
    "HypConv2DHyperboloidILNN": lambda: (
        HyperboloidILNNConv2D(
            in_channels=4, out_channels=5, kernel_size=3, rngs=_rngs(), input_space="manifold", dtype=H32.dtype
        ),
        _h((2, 4, 4, 4), seed=2),
    ),
    "FGGConv2D": lambda: (
        HyperboloidFGGConv2D(in_channels=4, out_channels=5, kernel_size=3, rngs=_rngs(), init_gain=1.0, dtype=H32.dtype),
        _h((2, 4, 4, 4), seed=2),
    ),
    "HyperboloidGyroBatchNorm": lambda: (HyperboloidGyroBatchNorm(dim=6, dtype=H32.dtype), _h((8, 6))),
    "HyperboloidGyroRMSNorm": lambda: (HyperboloidGyroRMSNorm(dim=6, use_bias=True, dtype=H32.dtype), _h((8, 6))),
    "HypLinearPoincare": lambda: (
        PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", c=1.0, dtype=P32.dtype),
        _p((8, 5)),
    ),
    "HypLinearPoincarePP": lambda: (
        PoincarePPLinear(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", init="fan_in", dtype=P32.dtype),
        _p((8, 5)),
    ),
    "HypLinearPoincarePP[tangent]": lambda: (
        PoincarePPLinear(in_dim=5, out_dim=3, rngs=_rngs(), input_space="tangent", init="fan_in", dtype=P32.dtype),
        _t((8, 5)),
    ),
    "HypRegressionPoincare": lambda: (
        PoincareGaneaMLR(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", c=1.0, dtype=P32.dtype),
        _p((8, 5)),
    ),
    "HypRegressionPoincarePP": lambda: (
        PoincarePPMLR(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=P32.dtype),
        _p((8, 5)),
    ),
    "HypConv2DPoincare": lambda: (
        PoincarePPConv2D(
            in_channels=3, out_channels=4, kernel_size=2, rngs=_rngs(), init="fan_in", input_space="tangent", dtype=P32.dtype
        ),
        _p((2, 4, 4, 3), seed=13),
    ),
    "HypConv2DPoincare[tangent]": lambda: (
        PoincarePPConv2D(
            in_channels=3, out_channels=4, kernel_size=2, rngs=_rngs(), input_space="tangent", init="fan_in", dtype=P32.dtype
        ),
        _t((2, 4, 4, 3), seed=13),
    ),
    "PoincareGyroRMSNorm": lambda: (PoincareGyroRMSNorm(dim=5, use_bias=True, dtype=P32.dtype), _p((8, 5))),
    "PoincareBatchNorm2D": lambda: (PoincareBatchNorm2D(dim=3, dtype=P32.dtype), _t((2, 4, 4, 3), seed=19)),
    "HypVQEmbeddingPoincare": lambda: (
        _vq_z(PoincareVQEmbedding(num_codes=6, dim=5, rngs=_rngs(), init_scale=0.3, dtype=jnp.float32)),
        _t((16, 5)),
    ),
    "HypVQMLRPoincare": lambda: (_vq_z(_vq_mlr_eval()), _t((16, 5))),
    "HypLinearPV": lambda: (
        PVLinear(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=PV32.dtype),
        _t((8, 5), seed=16, scale=1.0),
    ),
    "HypLinearPV[tangent]": lambda: (
        PVLinear(in_dim=5, out_dim=3, rngs=_rngs(), input_space="tangent", dtype=PV32.dtype),
        _t((8, 5), seed=16, scale=1.0),
    ),
    "HypRegressionPV": lambda: (
        PVMLR(in_dim=5, out_dim=3, rngs=_rngs(), input_space="manifold", dtype=PV32.dtype),
        _t((8, 5), seed=16, scale=1.0),
    ),
    "HypConv2DPV": lambda: (
        PVConv2D(in_channels=3, out_channels=4, kernel_size=2, rngs=_rngs(), input_space="manifold", dtype=PV32.dtype),
        _t((2, 4, 4, 3), seed=17, scale=1.0),
    ),
    "ProperVelocityGyroBatchNorm": lambda: (PVGyroBatchNorm(dim=5, dtype=PV32.dtype), _t((8, 5), seed=16, scale=1.0)),
    "ProperVelocityGyroRMSNorm": lambda: (
        PVGyroRMSNorm(dim=5, use_bias=True, dtype=PV32.dtype),
        _t((8, 5), seed=16, scale=1.0),
    ),
    "HypRegressionPoincareBusemann": lambda: (
        PoincareBusemannMLR(in_dim=6, out_dim=4, rngs=_rngs(), input_space="manifold", dtype=P32.dtype),
        _p((8, 6), seed=1),
    ),
    "HypRegressionHyperboloidBusemann": lambda: (
        HyperboloidBusemannMLR(in_dim=7, out_dim=4, rngs=_rngs(), input_space="manifold", dtype=H32.dtype),
        _h((8, 7), seed=12),
    ),
    "HypLinearHyperboloidBusemann": lambda: (
        HyperboloidBusemannLinear(in_dim=7, out_dim=5, rngs=_rngs(), input_space="manifold", dtype=H32.dtype),
        _h((8, 7), seed=12),
    ),
    "HypLinearHyperboloidBusemann[gyro_bias]": lambda: (
        HyperboloidBusemannLinear(
            in_dim=7, out_dim=5, rngs=_rngs(), use_gyro_bias=True, input_space="manifold", dtype=H32.dtype
        ),
        _h((8, 7), seed=12),
    ),
    "HypLinearPoincareBusemann": lambda: (
        PoincareBusemannLinear(in_dim=6, out_dim=4, rngs=_rngs(), input_space="manifold", dtype=P32.dtype),
        _p((8, 6), seed=1),
    ),
    "HypLinearPoincareBusemann[gyro_bias]": lambda: (
        PoincareBusemannLinear(in_dim=6, out_dim=4, rngs=_rngs(), use_gyro_bias=True, input_space="manifold", dtype=P32.dtype),
        _p((8, 6), seed=1),
    ),
}


@pytest.mark.parametrize("name", sorted(FLOAT64_INPUT_CASES))
def test_float64_input_on_float32_manifold_keeps_float32(name):
    layer, x_BI = FLOAT64_INPUT_CASES[name]()
    ref = layer(x_BI, C_VAL)
    out = layer(x_BI.astype(F64), C_VAL)
    _assert_float32_like(out, ref, f"{name} with a float64 input")


# ---------------------------------------------------------------------------
# param_dtype storage contract: param_dtype (default float32) controls the
# STORAGE dtype of all trainable params and persistent state; ``dtype`` (1.7: the
# manifold's dtype) controls the COMPUTE precision. The tests below all compute
# in float64 to prove the two are decoupled.
# ---------------------------------------------------------------------------


def _assert_param_leaves(layer, dtype):
    leaves = jax.tree.leaves(nnx.state(layer, nnx.Param))
    assert leaves, "expected at least one Param leaf"
    for leaf in leaves:
        assert leaf.dtype == dtype, f"param leaf is {leaf.dtype}, expected {dtype}"


def test_param_storage_float32_with_float64_manifold():
    # One representative layer per family/init-path: random.normal kernels,
    # random.uniform kernels, jnp.eye/jnp.full inits (FGG), scalar params
    # (attention), wrapped nnx built-ins (LorentzConv2D, HRCBatchNorm), and a
    # ManifoldParam bias (HypLinearPoincare).
    p64 = Poincare(dtype=F64)
    h64 = Hyperboloid(dtype=F64)
    layers = [
        PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=p64.dtype),
        HyperboloidFGGLinear(in_dim=5, out_dim=9, rngs=nnx.Rngs(0), use_weight_norm=True, init_gain=1.0),
        HyperboloidHTCLinear(in_dim=5, out_dim=9, rngs=nnx.Rngs(0)),
        HyperboloidFGGMLR(in_dim=9, out_dim=4, rngs=nnx.Rngs(0)),
        HyperboloidFHCNNConv2D(
            in_channels=4,
            out_channels=8,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            input_space="manifold",
            pad_mode="edge",
            dtype=h64.dtype,
        ),
        HyperboloidHRCConv2D(in_channels=4, out_channels=8, kernel_size=(3, 3), rngs=nnx.Rngs(0)),
        HyperboloidFullAttention(in_dim=5, out_dim=5, num_heads=2, rngs=nnx.Rngs(0)),
        HyperboloidHRCBatchNorm(dim=9, rngs=nnx.Rngs(0)),
        HyperboloidMLA(
            dim=9, num_heads=2, kv_lora_rank=4, qk_nope_head_dim=3, qk_rope_head_dim=5, v_head_dim=4, rngs=nnx.Rngs(0)
        ),
        HyperboloidMoE(dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0)),
        HyperboloidSwiGLU(dim=9, inter_dim=6, rngs=nnx.Rngs(0)),
        HyperboloidMoEGate(dim=9, num_experts=4, top_k=2, rngs=nnx.Rngs(0)),
        HyperboloidEmbedding(num_embeddings=16, dim=9, rngs=nnx.Rngs(0), c=1.0),
        HyperboloidEmbedding(num_embeddings=16, dim=9, rngs=nnx.Rngs(0), parameterization="spatial", c=1.0),
    ]
    for layer in layers:
        _assert_param_leaves(layer, F32)


def test_poincare_batchnorm_state_float32_with_float64_manifold():
    # Stats are computed via manifold ops (float64 here); the EMA update must
    # cast back to the float32 storage dtype at store time.
    p64 = Poincare(dtype=F64)
    bn = PoincareBatchNorm2D(dim=8, dtype=p64.dtype)
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 4, 4, 8), dtype=F32) * 0.1
    bn(x, 1.0)  # train mode — updates running stats
    assert bn.mean[...].dtype == F32
    assert bn.var[...].dtype == F32
    assert bn.running_mean[...].dtype == F32
    assert bn.running_var[...].dtype == F32


def test_vq_embedding_state_float32_with_float64_manifold():
    # The EMA codebook update runs in the dtype of the points it is given (float64 here: the layer
    # computes in float64, 1.7's float64 manifold); the codebook/cluster-size buffers must keep their
    # float32 storage.
    vq = PoincareVQEmbedding(num_codes=6, dim=3, rngs=nnx.Rngs(0), dtype=jnp.float64)
    assert vq.codebook[...].dtype == F32
    assert vq.cluster_size[...].dtype == F32
    x = jax.random.normal(jax.random.PRNGKey(1), (12, 3), dtype=F64) * 0.1
    out = vq(x, 1.0)
    assert out.z.dtype == F64
    vq.ema_update(out.z, out.indices, 1.0)
    assert vq.codebook[...].dtype == F32
    assert vq.cluster_size[...].dtype == F32


def test_riemannian_adam_update_and_moments_keep_param_dtype():
    # Direct tx.update: optax.apply_updates casts updates to the param dtype
    # at apply time, which would MASK a float64 update through nnx.Optimizer.
    # The transformation contract itself (updates and moments in the param's
    # storage dtype) is what this asserts. The (N, D) table covers the
    # vmapped point_update path.
    manifold = Poincare(dtype=F64)
    # mark_manifold_param RETURNS the tagged param (it does not mutate).
    p = mark_manifold_param(nnx.Param(jax.random.normal(jax.random.PRNGKey(0), (4, 3), dtype=F32) * 0.01), manifold, 1.0)
    params = {"emb": p}
    tx = riemannian_adam(1e-2)
    state = tx.init(params)
    grads = {"emb": jax.random.normal(jax.random.PRNGKey(1), (4, 3), dtype=F32)}
    updates, new_state = tx.update(grads, state, params)
    assert updates["emb"].dtype == F32
    assert new_state[0]["emb"].dtype == F32  # m1
    assert new_state[1]["emb"].dtype == F32  # m2


def test_riemannian_sgd_momentum_keeps_param_dtype():
    # SGD momentum buffers are parallel-transported through manifold.ptransp,
    # whose output is manifold.dtype (float64 here) — without the storage
    # cast-back the optimizer state would silently turn float64 after step 1.
    manifold = Poincare(dtype=F64)
    p = mark_manifold_param(nnx.Param(jax.random.normal(jax.random.PRNGKey(2), (4, 3), dtype=F32) * 0.01), manifold, 1.0)
    params = {"emb": p}
    tx = riemannian_sgd(1e-2, momentum=0.9)
    state = tx.init(params)
    grads = {"emb": jax.random.normal(jax.random.PRNGKey(3), (4, 3), dtype=F32)}
    updates, new_state = tx.update(grads, state, params)
    assert updates["emb"].dtype == F32
    assert new_state[0]["emb"].dtype == F32  # momentum


def test_hyplinear_poincare_params_float32_after_riemannian_step():
    # End-to-end nnx path: kernel (Euclidean update) and bias (ManifoldParam,
    # Riemannian update through float64 expmap) both keep float32 storage.
    manifold = Poincare(dtype=F64)
    layer = PoincareGaneaLinear(in_dim=5, out_dim=3, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=manifold.dtype)
    optimizer = nnx.Optimizer(layer, riemannian_adam(1e-2), wrt=nnx.Param)
    x = jax.random.normal(jax.random.PRNGKey(4), (4, 5), dtype=F32) * 0.1
    grads = nnx.grad(lambda m: jnp.sum(m(x, c=1.0) ** 2))(layer)
    optimizer.update(layer, grads)
    assert layer.kernel[...].dtype == F32
    assert layer.bias[...].dtype == F32
    # Optimizer state (Adam moments) must stay float32 too — optax's
    # apply_updates casts param updates but nothing downstream rescues moments.
    for leaf in jax.tree.leaves(nnx.state(optimizer)):
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating):
            assert leaf.dtype == F32, f"optimizer state leaf is {leaf.dtype}"


def test_param_dtype_float64_opt_in():
    # Explicit param_dtype=float64 must reach every creation site, including
    # the renamed FGGMeanOnlyBatchNorm argument (previously ``dtype``).
    p64 = Poincare(dtype=F64)
    layer = PoincarePPLinear(
        in_dim=5, out_dim=3, rngs=nnx.Rngs(0), param_dtype=F64, input_space="manifold", init="fan_in", dtype=p64.dtype
    )
    _assert_param_leaves(layer, F64)
    bn = PoincareBatchNorm2D(dim=8, param_dtype=F64, dtype=p64.dtype)
    assert bn.running_mean[...].dtype == F64
    mla = HyperboloidMLA(
        dim=9,
        num_heads=2,
        kv_lora_rank=4,
        qk_nope_head_dim=3,
        qk_rope_head_dim=5,
        v_head_dim=4,
        rngs=nnx.Rngs(0),
        param_dtype=F64,
    )
    _assert_param_leaves(mla, F64)
    # The routed experts' raw curvatures stay float32 by design, so fix them here.
    moe = HyperboloidMoE(
        dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0), param_dtype=F64, learnable_curvature=False
    )
    _assert_param_leaves(moe, F64)
    _assert_param_leaves(HyperboloidEmbedding(num_embeddings=16, dim=9, rngs=nnx.Rngs(0), param_dtype=F64, c=1.0), F64)
    fgg_bn = HyperboloidFGGBatchNorm(dim=9, param_dtype=F64)
    assert fgg_bn.bias[...].dtype == F64
    assert fgg_bn.running_mean[...].dtype == F64


# Builds every layer whose init scale was a JAX op on Python numbers (`jnp.sqrt(k / n)`), at a size
# where float32 and float64 round that scale differently (`np.float32(np.sqrt(k / n))` against
# `np.sqrt(np.float32(k / n))`), plus the LogCat digamma scale and the two sites that took `jnp.sqrt`
# of a Python-float `c`, at c = 0.9, which float32 and float64 round differently there. The forward passes
# of the 1.7.0 sites follow at the same c: the native hyperboloid convolutions (window-summed HCat and LogCat
# time coordinates), the `lorentz_midpoint` gemm floor, `htc(return_space=True)` and the one-pass gyro norms.
# Run in two fresh interpreters, x64 off and x64 on, with the XLA:GPU fusion autotuner off (`_X64_BUILD_XLA_FLAG`).
_SEEDED_X64_BUILD = """
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from hyperbolix.distributions import uniform_poincare
from hyperbolix.manifolds import Hyperboloid, Poincare, ProperVelocity
from hyperbolix.nn import (
    HyperboloidFGGConv2D,
    HyperboloidFGGLinear,
    HyperboloidFGGMLR,
    HyperboloidFHCNNConv2D,
    HyperboloidFHNNConv2D,
    HyperboloidILNNConv2D,
    PoincarePPConv2D,
    HyperboloidFHCNNLinear,
    HyperboloidFHNNLinear,
    HyperboloidPLFCLinear,
    PoincareGaneaLinear,
    PoincarePPLinear,
    HyperboloidFHCNNMLR,
    PoincareGaneaMLR,
    PoincarePPMLR,
    HyperboloidGyroBatchNorm,
    HyperboloidGyroRMSNorm,
    PoincareGyroRMSNorm,
    PVGyroBatchNorm,
    PVGyroRMSNorm,
    hyperboloid_htc,
    hyperboloid_midpoint,
    poincare_weighted_midpoint,
)
from hyperbolix.nn import (
    HyperboloidBusemannLinear,
    HyperboloidBusemannMLR,
    HyperboloidHRCConv2D,
    HyperboloidMoE,
    PoincareBusemannLinear,
    PoincareBusemannMLR,
    PoincareVQEmbedding,
    PVConv2D,
    PVLinear,
    focus_transform,
)
from hyperbolix.optim import ManifoldParam, riemannian_adam


class AdamModel(nnx.Module):
    def __init__(self, point, w):
        self.point = ManifoldParam(point, manifold=Poincare(dtype=jnp.float32), c=0.9)
        self.w = nnx.Param(w)


def on_sheet(space, c):
    # Hyperboloid points from a NumPy spatial part, time coordinate in NumPy float32.
    space = np.asarray(space, dtype=np.float32)
    inv_c = np.float32(1) / np.float32(c)
    time = np.sqrt(inv_c + np.sum(space**2, axis=-1, keepdims=True, dtype=np.float32))
    return jnp.asarray(np.concatenate([time, space], -1))


def build():
    hyp, poi = Hyperboloid(dtype=jnp.float32), Poincare(dtype=jnp.float32)
    r = lambda: nnx.Rngs(0)
    out = {}
    # FGG: (reset_params, in_features, out_features), each at a size its scale formula leaks at.
    for rp, i, o in [("fan_out", 6, 24), ("xavier", 14, 16), ("kaiming", 15, 8), ("lorentz_kaiming", 23, 8), ("mlr", 7, 8)]:
        out[f"FGGLinear-{rp}"] = HyperboloidFGGLinear(in_dim=i, out_dim=o, rngs=r(), init=rp, init_gain=1.0).kernel[...]
    out["FGGLinear-weight-norm-scale"] = HyperboloidFGGLinear(
        in_dim=14, out_dim=16, rngs=r(), use_weight_norm=True, init_gain=1.0
    ).kernel_scale[...]
    out["FGGConv2D-fan_out"] = HyperboloidFGGConv2D(
        in_channels=4, out_channels=24, kernel_size=3, rngs=r(), init_gain=1.0, dtype=hyp.dtype
    ).kernel[...]
    # FGG automatic gain with a ReLU: the factor 2 ** 0.5 on a fan-out size that leaks a JAX-op scale.
    out["FGGLinear-relu-auto-gain"] = HyperboloidFGGLinear(in_dim=6, out_dim=24, rngs=r(), activation=jax.nn.relu).kernel[...]
    out["FGGConv2D-relu-auto-gain"] = HyperboloidFGGConv2D(
        in_channels=4, out_channels=24, kernel_size=3, rngs=r(), activation=jax.nn.relu, dtype=hyp.dtype
    ).kernel[...]
    out["FGGConv2D-mlr"] = HyperboloidFGGConv2D(
        in_channels=4, out_channels=5, kernel_size=3, rngs=r(), init="mlr", init_gain=1.0, dtype=hyp.dtype
    ).kernel[...]
    out["FGGConv2D-weight-norm-scale"] = HyperboloidFGGConv2D(
        in_channels=4, out_channels=11, kernel_size=3, rngs=r(), use_weight_norm=True, init_gain=1.0, dtype=hyp.dtype
    ).kernel_scale[...]
    out["FGGLorentzMLR-mlr"] = HyperboloidFGGMLR(in_dim=7, out_dim=3, rngs=r()).kernel[...]
    out["HypRegressionHyperboloid"] = HyperboloidFHCNNMLR(
        in_dim=4, out_dim=3, rngs=r(), input_space="manifold", dtype=hyp.dtype
    ).kernel[...]
    out["HypRegressionPoincare"] = PoincareGaneaMLR(
        in_dim=3, out_dim=3, rngs=r(), input_space="manifold", c=1.0, dtype=poi.dtype
    ).kernel[...]
    out["HypRegressionPoincarePP"] = PoincarePPMLR(
        in_dim=3, out_dim=3, rngs=r(), input_space="manifold", dtype=poi.dtype
    ).kernel[...]
    out["HypConv2DHyperboloid-fan_in"] = HyperboloidFHCNNConv2D(
        in_channels=10,
        out_channels=4,
        kernel_size=3,
        rngs=r(),
        init="fan_in",
        input_space="manifold",
        pad_mode="edge",
        dtype=hyp.dtype,
    ).kernel[...]
    out["HypLinearPoincare"] = PoincareGaneaLinear(
        in_dim=6, out_dim=3, rngs=r(), input_space="manifold", c=1.0, dtype=poi.dtype
    ).kernel[...]
    out["HypLinearPoincarePP"] = PoincarePPLinear(
        in_dim=6, out_dim=3, rngs=r(), input_space="manifold", init="fan_in", dtype=poi.dtype
    ).kernel[...]
    out["HypConv2DPoincare-random"] = PoincarePPConv2D(
        in_channels=2, out_channels=3, kernel_size=3, rngs=r(), init="fan_in", input_space="tangent", dtype=poi.dtype
    ).kernel[...]
    # FHCNN fan-out bound sqrt(3/(out_dim - 1)) at out_dim = 7 and 24 (Python floats).
    for i, o in [(5, 7), (6, 24)]:
        out[f"HyperboloidFHCNNLinear-fan_out-{o}"] = HyperboloidFHCNNLinear(
            in_dim=i, out_dim=o, rngs=r(), input_space="manifold", dtype=hyp.dtype
        ).kernel[...]
    # FHNN origin fallback: a zero kernel sends every row to the origin, whose time coordinate is 1/sqrt(c).
    fhnn = HyperboloidFHNNLinear(in_dim=4, out_dim=3, rngs=r(), input_space="manifold", deterministic=True, dtype=hyp.dtype)
    fhnn.kernel[...] = jnp.zeros_like(fhnn.kernel[...])
    x_1A = np.float32([[np.sqrt(np.float32(1) / np.float32(0.9)), 0.0, 0.0, 0.0]])
    out["HypLinearHyperboloidFHNN-origin"] = fhnn(jnp.asarray(x_1A), 0.9)
    # Rejection sampler (n >= 3): sqrt(c) sets u_max and so every draw.
    out["uniform_poincare.sample-n3"] = uniform_poincare.sample(
        jax.random.key(0), 0.9, dim=3, radius=1.0, sample_shape=(6,), dtype=jnp.float32
    )
    # LogCat of 3 points with 4 spatial dims, built in NumPy float32 so both processes get the same input.
    space_ND = np.linspace(-0.9, 1.3, 12, dtype=np.float32).reshape(3, 4)
    time_N1 = np.sqrt(np.float32(1) + np.sum(space_ND**2, axis=-1, keepdims=True, dtype=np.float32))
    out["Hyperboloid.log_radius_concat"] = hyp.log_radius_concat(jnp.asarray(np.concatenate([time_N1, space_ND], -1)), 1.0)
    # Weighted midpoint at c = 0.9: 4 copies of a point at scaled radius 9 (the gemm form's floor competes with the
    # GEMM value there), a spread far group and one point near the origin, as NumPy float32 so both processes get the
    # same input.
    u_MC = np.array([[0.6, -0.48, 0.64]] * 4 + [[0.62, -0.48, 0.64], [0.6, -0.51, 0.64], [0.6, -0.48, 0.64]])
    radii_M1 = np.array([9.0, 9.0, 9.0, 9.0, 8.5, 9.5, 1.0])[:, None]
    pts_MC = (np.tanh(radii_M1 / 2) / np.sqrt(0.9) * u_MC / np.linalg.norm(u_MC, axis=-1, keepdims=True)).astype(np.float32)
    w_NM = np.float32([[1, 1, 1, 1, 0, 0, 0], [0, 0, 0.5, 0, 1, 1, 0], [0.2, 0, 0, 0, 0, 0, 1]])
    for form in ("variance", "gemm"):
        out[f"poincare_weighted_midpoint-{form}"] = poincare_weighted_midpoint(pts_MC, w_NM, 0.9, centroid_form=form)
    # NumPy-integer sizes (from `x.shape` of a NumPy array, `np.prod`, a config file). A scale formed from them,
    # `(2 * in_spatial * out_spatial) ** -0.5`, was a strongly typed NumPy float64 and promoted the float32 draw
    # to float64 under x64; an int kernel size or stride of the conv layers and the MoE expert count raised instead.
    n = np.int64
    params = lambda m: jnp.concatenate([jnp.ravel(v) for v in jax.tree.leaves(nnx.state(m, nnx.Param))])
    # The Busemann layers and PVLinear at float32 and bfloat16 parameters, each built twice from the same seed: from
    # NumPy-integer and from Python-int sizes. The test requires the two builds to agree bit for bit, per parameter
    # and on the forward output (values and dtype). At bfloat16 a NumPy float64 scale promoted the draw to float32
    # even without x64. Inputs: 2 points at c = 0.9, in NumPy float32, cast to the parameter dtype.
    space_23 = np.linspace(-0.4, 0.5, 6, dtype=np.float32).reshape(2, 3)
    x_by_model = {
        "Hyperboloid": on_sheet(space_23, 0.9),
        "Poincare": jnp.asarray(np.linspace(-0.4, 0.45, 8, dtype=np.float32).reshape(2, 4)),
        "PV": jnp.asarray(np.linspace(-0.8, 1.1, 8, dtype=np.float32).reshape(2, 4)),
    }
    for param_dtype in (jnp.float32, jnp.bfloat16):
        for cls in (HyperboloidBusemannLinear, PoincareBusemannLinear, HyperboloidBusemannMLR, PoincareBusemannMLR, PVLinear):
            x_BI = next(x for model, x in x_by_model.items() if cls.__name__.startswith(model)).astype(param_dtype)
            for sizes, (i, o) in (("numpy-int", (n(4), n(3))), ("python-int", (4, 3))):
                layer = cls(in_dim=i, out_dim=o, rngs=r(), input_space="manifold", param_dtype=param_dtype)
                name = f"{cls.__name__}-{jnp.dtype(param_dtype).name}-{sizes}-sizes"
                for path, v in nnx.state(layer, nnx.Param).flat_state():
                    out[f"{name}/{'.'.join(map(str, path))}"] = v[...]
                out[f"{name}/forward"] = layer(x_BI, 0.9)
    # `as_pair` (shared by the other conv layers) and Flax's own stride handling (HRC).
    for cls, kw in [(PVConv2D, {"input_space": "manifold"}), (HyperboloidHRCConv2D, {})]:
        conv = cls(in_channels=n(4), out_channels=n(5), kernel_size=n(3), stride=n(2), rngs=r(), **kw)
        out[f"{cls.__name__}-numpy-int-sizes"] = params(conv)
    moe = HyperboloidMoE(dim=n(5), inter_dim=n(4), num_routed=n(2), num_shared=n(1), top_k=n(1), rngs=r())
    out["HyperboloidMoE-numpy-int-sizes"] = params(moe)
    # 1.7.0 forward paths at c = 0.9 and row_norm inits (which run a linalg.norm reduction).
    out["PoincarePPLinear-row_norm"] = PoincarePPLinear(
        in_dim=7, out_dim=5, rngs=r(), input_space="manifold", dtype=poi.dtype
    ).kernel[...]
    out["PoincarePPConv2D-row_norm"] = PoincarePPConv2D(
        in_channels=2, out_channels=3, kernel_size=3, rngs=r(), init="row_norm", input_space="tangent", dtype=poi.dtype
    ).kernel[...]
    out["HyperboloidPLFCLinear-row_norm"] = HyperboloidPLFCLinear(
        in_dim=8, out_dim=6, rngs=r(), input_space="manifold", dtype=hyp.dtype
    ).kernel[...]
    x_BHWA = on_sheet(np.linspace(-0.6, 0.8, 2 * 5 * 5 * 3).reshape(2, 5, 5, 3), 0.9)
    for pad_mode in ("edge", "origin"):
        conv = HyperboloidFHCNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=r(),
            pad_mode=pad_mode,
            input_space="manifold",
            dtype=hyp.dtype,
        )
        out[f"HypConv2DHyperboloid-{pad_mode}"] = conv(x_BHWA, 0.9)
    out["HypConv2DHyperboloidFHNN"] = HyperboloidFHNNConv2D(
        in_channels=4,
        out_channels=5,
        kernel_size=3,
        rngs=r(),
        input_space="manifold",
        pad_mode="edge",
        deterministic=True,
        dtype=hyp.dtype,
    )(x_BHWA, 0.9)
    out["FGGConv2D-forward"] = HyperboloidFGGConv2D(
        in_channels=4, out_channels=5, kernel_size=3, rngs=r(), init_gain=1.0, dtype=hyp.dtype
    )(x_BHWA, 0.9)
    out["HypConv2DHyperboloidILNN"] = HyperboloidILNNConv2D(
        in_channels=4, out_channels=5, kernel_size=3, rngs=r(), use_gyro_bias=True, input_space="manifold", dtype=hyp.dtype
    )(x_BHWA, 0.9)
    # A tight cluster at scaled radius 8 (the gemm floor binds there) and a spread group near the origin.
    dir_MD = np.array([[0.6, -0.48, 0.64]] * 3 + [[0.6, -0.47, 0.64], [0.1, 0.5, -0.3], [-0.4, 0.2, 0.1]])
    dir_MD = dir_MD / np.linalg.norm(dir_MD, axis=-1, keepdims=True)
    radius_M1 = np.array([8.0, 8.0, 8.0, 8.0, 0.5, 1.0])[:, None]
    x_1MA = on_sheet((np.sinh(radius_M1) / np.sqrt(0.9) * dir_MD)[None], 0.9)
    w_1NM = jnp.asarray(np.float32([[[1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1], [0.5, 0, 0, 0.2, 0.3, 0]]]))
    for form in ("variance", "gemm"):
        out[f"lorentz_midpoint-{form}"] = hyperboloid_midpoint(x_1MA, w_1NM, 0.9, centroid_form=form)
    x_BA = x_BHWA.reshape(-1, 4)
    W_AO = jnp.asarray(np.linspace(-0.5, 0.5, 4 * 6, dtype=np.float32).reshape(4, 6))
    out["htc-return_space"] = hyperboloid_htc(x_BA, lambda z: z @ W_AO, 0.9, c_out=0.4, return_space=True)
    pv_BD = jnp.asarray(np.linspace(-1.5, 2.0, 50 * 3, dtype=np.float32).reshape(50, 3))
    p_BD = jnp.asarray(np.linspace(-0.5, 0.55, 50 * 3, dtype=np.float32).reshape(50, 3))  # ball radius < 0.95 / sqrt(0.9)
    pv = ProperVelocity(dtype=jnp.float32)
    out["HyperboloidGyroRMSNorm"] = HyperboloidGyroRMSNorm(dim=4, use_bias=True, dtype=hyp.dtype)(x_BA, 0.9)
    out["PoincareGyroRMSNorm"] = PoincareGyroRMSNorm(dim=3, use_bias=True, dtype=poi.dtype)(p_BD, 0.9)
    out["ProperVelocityGyroRMSNorm"] = PVGyroRMSNorm(dim=3, use_bias=True, dtype=pv.dtype)(pv_BD, 0.9)
    out["HyperboloidGyroBatchNorm-train"] = HyperboloidGyroBatchNorm(dim=4, dtype=hyp.dtype)(x_BA, 0.9)
    out["ProperVelocityGyroBatchNorm-train"] = PVGyroBatchNorm(dim=3, dtype=pv.dtype)(pv_BD, 0.9)
    # focus_transform with a Python-float temperature (`|t| + eps` ran in float64 under x64).
    x_ND = jnp.asarray(np.linspace(-0.7, 0.9, 18, dtype=np.float32).reshape(3, 6))
    out["focus_transform"] = focus_transform(x_ND, temperature=0.8, power=2.0)
    # A NumPy-integer dim made `(n - 1) * log_sinh` in the quadrature float64 under x64.
    out["uniform_poincare.volume-numpy-int-dim"] = uniform_poincare.volume(
        0.9, dim=np.int64(3), radius=1.5, dtype=jnp.float32
    )
    # VQ dead-code revival: without a dtype the revival rows were drawn as int64 under x64, which picks other rows.
    vq = PoincareVQEmbedding(num_codes=6, dim=5, rngs=r(), init_scale=0.3, dead_code_revival=True, ema_decay=0.3)
    z_NC = jnp.asarray(np.linspace(-0.3, 0.35, 16 * 5, dtype=np.float32).reshape(16, 5))
    vq_out = vq(z_NC, 0.9)
    vq.ema_update(vq_out.z, vq_out.indices, 0.9, reset_key=jax.random.PRNGKey(3))
    out["PoincareVQEmbedding-revival"] = vq.codebook[...]
    # riemannian_adam: the bias correction `1 - beta**count` ran in float64 under x64.
    model = AdamModel(
        jnp.asarray(np.linspace(-0.4, 0.5, 12, dtype=np.float32).reshape(3, 4)),
        jnp.asarray(np.linspace(-0.6, 0.6, 4, dtype=np.float32)),
    )
    opt = nnx.Optimizer(model, riemannian_adam(learning_rate=0.05, beta1=0.8, beta2=0.99, eps=1e-6), wrt=nnx.Param)
    target_C = jnp.asarray(np.float32([0.1, -0.2, 0.3, 0.05]))
    for _ in range(2):
        grads = nnx.grad(lambda m: jnp.sum((m.point[...] - target_C) ** 2) + jnp.sum(m.w[...] ** 3))(model)
        opt.update(model, grads)
    out["riemannian_adam-point"] = model.point[...]
    out["riemannian_adam-w"] = model.w[...]
    return out
"""


# On a GPU the fusion autotuner picks a kernel emitter per process, so two launches of one program can round
# differently: on an A100, seeded `row_norm` inits up to 2 ulp apart in a third of the processes and forward paths up
# to 735 ulp (`lorentz_midpoint` gemm form), with x64 off in both. With the autotuner off, 104 of 104 processes
# agreed bit for bit (`logs/2026-12-11_v2.0-final-pass/STATE.md`). On CPU the flag changes nothing.
_X64_BUILD_XLA_FLAG = "--xla_gpu_experimental_enable_fusion_autotuner=false"


def _seeded_x64_build_in_fresh_process(enable_x64: bool) -> dict:
    """``build()`` of ``_SEEDED_X64_BUILD`` in a new interpreter: ``{name: [dtype, float32 hex values]}``."""
    code = _SEEDED_X64_BUILD + (
        "\nimport json\n"
        "assert jax.config.jax_enable_x64 is ENABLE_X64, jax.config.jax_enable_x64\n"
        "print(json.dumps({k: [str(v.dtype), [float(x).hex() for x in np.asarray(v).ravel()]] for k, v in build().items()}))"
    ).replace("ENABLE_X64", str(enable_x64))
    xla_flags = f"{os.environ.get('XLA_FLAGS', '')} {_X64_BUILD_XLA_FLAG}".strip()
    env = {**os.environ, "JAX_ENABLE_X64": "1" if enable_x64 else "0", "XLA_FLAGS": xla_flags}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_seeded_init_and_logcat_scale_same_with_and_without_x64():
    """Seeded inits, the LogCat scale and the 1.7.0 forward paths give the same float32 values with and without x64.

    Their scales were JAX ops on Python numbers (``jnp.sqrt(5.0 / in_features)``, ``digamma(d / 2)``):
    float32 without x64 and float64 rounded afterwards with it, so at 12-23 % of layer sizes a
    seed gave weights 1 ulp apart. They are now computed in float32 (float64 for float64
    parameters), which leaves every value without x64 as it was. The FHNN origin fallback and the
    Poincaré-ball rejection sampler took ``jnp.sqrt`` of a Python-float ``c`` the same way.

    Every entry is compared bit for bit, on the default device. Both settings are built in fresh interpreters
    with the XLA:GPU fusion autotuner off: on a GPU the autotuner picks emitters per process, so two launches
    with x64 off in both differ (seeded ``row_norm`` inits by up to 2 ulp, ``lorentz_midpoint`` gemm by up to
    735 ulp on an A100), and a tolerance that covers that would miss the 1-ulp differences this test exists for.
    Running part of the build on the CPU device instead, as 2.0 first did, raised "Unknown backend cpu" under
    ``JAX_PLATFORMS=cuda``.

    Layers built with NumPy-integer sizes (``np.int64``) are in the build too: a scale formed from them was a
    NumPy float64, which promoted the float32 draw to float64 under x64, and a bfloat16 draw to float32 with x64
    off as well. The Busemann layers and ``PVLinear`` are built at float32 and bfloat16 parameters from NumPy-integer
    and from Python-int sizes; in each process the two builds must agree bit for bit, in every parameter's dtype and
    values and in the forward output's.
    """
    reference = _seeded_x64_build_in_fresh_process(enable_x64=False)
    values = _seeded_x64_build_in_fresh_process(enable_x64=True)
    assert set(values) == set(reference)
    mismatched = []
    for name, (dtype, hex_values) in values.items():
        ref_dtype, ref_hex = reference[name]
        expected_dtype = "bfloat16" if "-bfloat16-" in name else "float32"
        assert ref_dtype == dtype == expected_dtype, (name, ref_dtype, dtype)
        if hex_values != ref_hex:
            mismatched.append(name)
    assert not mismatched, f"differ between x64 on and off: {mismatched}"
    for enable_x64, build in ((False, reference), (True, values)):
        numpy_int_names = [name for name in build if "-numpy-int-sizes/" in name]
        assert len(numpy_int_names) == 2 * (4 * 3 + 2 + 5)  # 2 dtypes x (4 Busemann x 3 params + PV's 2 + 5 forwards)
        differ = [n for n in numpy_int_names if build[n] != build[n.replace("-numpy-int-", "-python-int-")]]
        assert not differ, f"NumPy-int and Python-int sizes differ (x64={enable_x64}): {differ}"


@pytest.mark.parametrize(
    "half_dtype, d, n_points",
    [(jnp.bfloat16, 63, 25), (jnp.float16, 63, 2)],
)
def test_logcat_half_precision_scale_is_float32_scale_rounded(half_dtype, d, n_points):
    """A half-precision LogCat scales by the float32 digamma scale rounded once to its dtype.

    That is what it always did without x64 (the scale was a weakly typed float32). Computing the
    digamma scale in bfloat16 or float16 instead moves it by 1-2 ulps of that dtype at these sizes.
    """
    hyp = Hyperboloid(dtype=half_dtype)
    space_ND = np.linspace(-0.5, 0.7, n_points * d, dtype=np.float32).reshape(n_points, d)
    time_N1 = np.sqrt(np.float32(1) + np.sum(space_ND**2, axis=-1, keepdims=True, dtype=np.float32))
    points_NA = jnp.asarray(np.concatenate([time_N1, space_ND], -1), dtype=half_dtype)
    out_A = hyp.log_radius_concat(points_NA, 1.0)

    half_d, half_n = jnp.float32(d / 2), jnp.float32(n_points * d / 2)
    scale_f32 = jnp.exp(0.5 * (digamma(half_d) - digamma(half_n)))
    expected_space = (scale_f32.astype(half_dtype) * points_NA[:, 1:]).reshape(-1)
    assert out_A.dtype == half_dtype
    np.testing.assert_array_equal(np.asarray(out_A[1:], np.float32), np.asarray(expected_space, np.float32))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
