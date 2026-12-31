"""bfloat16 activations through every layer with state or a normalization.

Two configurations per layer, both with bfloat16 activations (and a bfloat16 manifold where the
layer holds one): float32 parameters (mixed precision, the usual setup) and bfloat16 parameters.
For each:

* the forward and ``nnx.value_and_grad`` are finite, the output has its documented dtype, and the
  parameter gradients keep the parameters' dtype;
* the running statistics and routing state are stored in at least float32;
* the moving averages reach what a float32 run reaches: ``N_STEPS`` train steps on a fixed batch,
  against a float32 run (float32 activations and parameters) started from the same state, agree to
  ``EMA_TOL`` bfloat16 eps. A moving average stored or updated in bfloat16 stops moving once its
  step ``(1 - momentum) * (target - stat)`` falls under half a bfloat16 ulp, and misses by many eps.

Measured on CPU (300 steps): every statistic within 0.35 eps of the float32 run. Before 1.6.0,
``PoincareVQEmbedding.ema_update`` (1.7: ``HypVQEmbeddingPoincare``) ran its blend in the bfloat16 manifold's dtype, and after
300 steps its codebook was 8.9 eps (float32 parameters) and 20.5 eps (bfloat16 parameters) from
the float32 run: 0.07 and 0.16 short on a 0.32 move.

Dimension key: B batch  S sequence  A ambient dim (spatial + 1)  D spatial dim  H W height width
  C channels  N tokens/points  K codes  E experts
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid, Poincare
from hyperbolix.nn import (
    HyperboloidFGGBatchNorm,
    HyperboloidFHCNNConv2D,
    HyperboloidGyroBatchNorm,
    HyperboloidGyroRMSNorm,
    HyperboloidHRCBatchNorm,
    HyperboloidHRCLayerNorm,
    HyperboloidHRCRMSNorm,
    HyperboloidHTCLinear,
    HyperboloidILNNConv2D,
    HyperboloidMLA,
    HyperboloidMoE,
    HyperboloidMoEGate,
    PoincareBatchNorm2D,
    PoincareGyroRMSNorm,
    PoincareVQEmbedding,
    PVGyroBatchNorm,
    PVGyroRMSNorm,
    hyperboloid_midpoint,
    spatial_to_hyperboloid,
)
from hyperbolix.nn._helpers import quotient_in_input_dtype
from hyperbolix.nn.hyperboloid_conv import _hcat_conv_operands
from hyperbolix.utils import precision as precision_mod

BF16, F32 = jnp.bfloat16, jnp.float32
EPS_BF16 = float(jnp.finfo(BF16).eps)
C = 1.0
N_STEPS = 300
EMA_TOL = 2.0  # bfloat16 eps; measured <= 0.35 (module docstring)
PARAM_DTYPES = pytest.mark.parametrize("param_dtype", [F32, BF16], ids=["f32_params", "bf16_params"])


def _hyperboloid_points(n, spatial, shift, seed):
    """Float32 hyperboloid points (n, spatial + 1) whose spatial part has mean ``shift``, at c = C."""
    s_ND = shift + 0.3 * jax.random.normal(jax.random.PRNGKey(seed), (n, spatial), dtype=F32)
    t_N1 = jnp.sqrt(1.0 / C + jnp.sum(s_ND**2, axis=-1, keepdims=True))
    return jnp.concatenate([t_N1, s_ND], axis=-1)


def _poincare_points(n, dim, seed):
    v_ND = 0.3 + 0.2 * jax.random.normal(jax.random.PRNGKey(seed), (n, dim), dtype=F32)
    return jax.vmap(Poincare(dtype=F32).expmap_0, in_axes=(0, None))(v_ND, C)


_CENTERS_KD = jax.random.normal(jax.random.PRNGKey(4), (6, 5), dtype=F32) * 0.4
# Inputs, drawn in float32 and rounded to bfloat16 once, so every run sees the same values.
X_HYP_BA = _hyperboloid_points(32, 5, 0.5, 1).astype(BF16)
X_SEQ_BSA = _hyperboloid_points(10, 8, 0.2, 7).reshape(2, 5, 9).astype(BF16)
X_GATE_NA = _hyperboloid_points(16, 8, 0.2, 6).astype(BF16)
X_POINCARE_BD = _poincare_points(32, 5, 8).astype(BF16)
X_PV_BD = (0.5 + 0.3 * jax.random.normal(jax.random.PRNGKey(3), (32, 5), dtype=F32)).astype(BF16)
V_TANGENT_BHWC = (0.3 + 0.2 * jax.random.normal(jax.random.PRNGKey(2), (4, 4, 4, 3), dtype=F32)).astype(BF16)
V_VQ_NC = (_CENTERS_KD[jnp.arange(96) % 6] + 0.05 * jax.random.normal(jax.random.PRNGKey(5), (96, 5), dtype=F32)).astype(BF16)


@dataclass(frozen=True)
class Case:
    """How to build a layer, feed it, and what its output dtype is."""

    make: Callable  # (activation dtype, param dtype) -> nnx.Module
    forward: Callable  # (module, x) -> output array (the documented output)
    x: jax.Array
    out_dtype: Callable  # (param dtype) -> documented output dtype for bfloat16 activations
    # One training step that moves the state (forward in train mode, or an explicit update).
    # None for stateless layers.
    train_step: Callable | None = None


def _bf16(param_dtype):
    return BF16


def _gate_step(gate, x_NA):
    gate(x_NA)
    # A fixed imbalanced load: expert 0 gets every token, so its bias falls and the others rise
    # by `speed` per step (DeepSeek-V3's sign rule), to +-0.3 after 300 steps.
    mask_NE = jnp.zeros((x_NA.shape[0], 4), dtype=x_NA.dtype).at[:, 0].set(1)
    gate.update_bias(mask_NE, 0.001)


def _moe_step(moe, x_BSA):
    moe(x_BSA, C)
    mask_NE = jnp.zeros((x_BSA.shape[0] * x_BSA.shape[1], 4), dtype=x_BSA.dtype).at[:, 0].set(1)
    moe.update_bias(mask_NE, 0.001)


def _vq_step(vq, v_NC):
    out = vq(v_NC, C)
    vq.ema_update(out.z, out.indices, C)


CASES: dict[str, Case] = {
    # HRC norms: the scale and bias are cast to the input's dtype, so the output follows it.
    "HRCBatchNorm": Case(
        lambda act, pd: HyperboloidHRCBatchNorm(dim=6, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda m, x: m(x, C, c_out=C),
        X_HYP_BA,
        _bf16,
        train_step=lambda m, x: m(x, C, c_out=C),
    ),
    "HRCLayerNorm": Case(
        lambda act, pd: HyperboloidHRCLayerNorm(dim=6, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda m, x: m(x, C, c_out=C),
        X_HYP_BA,
        _bf16,
    ),
    "HRCRMSNorm": Case(
        lambda act, pd: HyperboloidHRCRMSNorm(dim=6, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda m, x: m(x, C, c_out=C),
        X_HYP_BA,
        _bf16,
    ),
    "FGGMeanOnlyBatchNorm": Case(
        lambda act, pd: HyperboloidFGGBatchNorm(dim=6, param_dtype=pd),
        lambda m, x: m(x, C, c_out=C),
        X_HYP_BA,
        _bf16,
        train_step=lambda m, x: m(x, C, c_out=C),
    ),
    # Layers with a compute dtype: ``dtype`` (bfloat16 here) decides the output.
    "PoincareBatchNorm2D": Case(
        lambda act, pd: PoincareBatchNorm2D(dim=3, param_dtype=pd, dtype=act),
        lambda m, x: m(x, C),
        V_TANGENT_BHWC,
        _bf16,
        train_step=lambda m, x: m(x, C),
    ),
    "HyperboloidGyroBatchNorm": Case(
        lambda act, pd: HyperboloidGyroBatchNorm(dim=6, param_dtype=pd, dtype=act),
        lambda m, x: m(x, C),
        X_HYP_BA,
        _bf16,
        train_step=lambda m, x: m(x, C),
    ),
    "ProperVelocityGyroBatchNorm": Case(
        lambda act, pd: PVGyroBatchNorm(dim=5, param_dtype=pd, dtype=act),
        lambda m, x: m(x, C),
        X_PV_BD,
        _bf16,
        train_step=lambda m, x: m(x, C),
    ),
    "HyperboloidGyroRMSNorm": Case(
        lambda act, pd: HyperboloidGyroRMSNorm(dim=6, use_bias=True, param_dtype=pd, dtype=act),
        lambda m, x: m(x, C),
        X_HYP_BA,
        _bf16,
    ),
    "PoincareGyroRMSNorm": Case(
        lambda act, pd: PoincareGyroRMSNorm(dim=5, use_bias=True, param_dtype=pd, dtype=act),
        lambda m, x: m(x, C),
        X_POINCARE_BD,
        _bf16,
    ),
    "ProperVelocityGyroRMSNorm": Case(
        lambda act, pd: PVGyroRMSNorm(dim=5, use_bias=True, param_dtype=pd, dtype=act),
        lambda m, x: m(x, C),
        X_PV_BD,
        _bf16,
    ),
    # The default `dtype=None` computes in the input's dtype: `quantized` and `z` are bfloat16 (the
    # codebook stays float32 storage). An explicit `dtype=float32` computes and returns float32.
    "HypVQEmbeddingPoincare[quantized]": Case(
        lambda act, pd: PoincareVQEmbedding(num_codes=6, dim=5, rngs=nnx.Rngs(0), init_scale=0.3, param_dtype=pd),
        lambda m, x: m(x, C).quantized,
        V_VQ_NC,
        _bf16,
        train_step=_vq_step,
    ),
    "HypVQEmbeddingPoincare[z]": Case(
        lambda act, pd: PoincareVQEmbedding(num_codes=6, dim=5, rngs=nnx.Rngs(0), init_scale=0.3, param_dtype=pd),
        lambda m, x: m(x, C).z,
        V_VQ_NC,
        _bf16,
    ),
    "HypVQEmbeddingPoincare[dtype=float32]": Case(
        lambda act, pd: PoincareVQEmbedding(
            num_codes=6, dim=5, rngs=nnx.Rngs(0), init_scale=0.3, param_dtype=pd, dtype=jnp.float32
        ),
        lambda m, x: m(x, C).z,
        V_VQ_NC,
        lambda pd: F32,
    ),
    # HELM layers follow the input's dtype.
    "LorentzMoE": Case(
        lambda act, pd: HyperboloidMoE(
            dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0), param_dtype=pd
        ),
        lambda m, x: m(x, C)[0],
        X_SEQ_BSA,
        _bf16,
        train_step=_moe_step,
    ),
    # The routing weights are computed and returned in at least float32 (docstring).
    "LorentzMoEGate": Case(
        lambda act, pd: HyperboloidMoEGate(dim=9, num_experts=4, top_k=2, rngs=nnx.Rngs(0), param_dtype=pd),
        lambda m, x: m(x)[0],
        X_GATE_NA,
        lambda pd: F32,
        train_step=_gate_step,
    ),
    "LorentzMLA": Case(
        lambda act, pd: HyperboloidMLA(
            dim=9,
            num_heads=2,
            kv_lora_rank=4,
            qk_nope_head_dim=3,
            qk_rope_head_dim=5,
            v_head_dim=4,
            rngs=nnx.Rngs(0),
            param_dtype=pd,
        ),
        lambda m, x: m(x, C, causal=True),
        X_SEQ_BSA,
        _bf16,
    ),
    "LorentzMLA[score_dtype=float32]": Case(
        lambda act, pd: HyperboloidMLA(
            dim=9,
            num_heads=2,
            kv_lora_rank=4,
            qk_nope_head_dim=3,
            qk_rope_head_dim=5,
            v_head_dim=4,
            rngs=nnx.Rngs(0),
            param_dtype=pd,
            score_dtype=F32,
        ),
        lambda m, x: m(x, C, causal=True),
        X_SEQ_BSA,
        _bf16,
    ),
}
STATEFUL = sorted(name for name, case in CASES.items() if case.train_step is not None)


def _state_leaves(module):
    """Floating non-parameter state (running statistics, EMA buffers, routing bias) by path."""
    flat = nnx.to_flat_state(nnx.state(module, nnx.Not(nnx.Param)))
    return {"/".join(map(str, path)): var[...] for path, var in flat if jnp.issubdtype(var[...].dtype, jnp.floating)}


@PARAM_DTYPES
@pytest.mark.parametrize("name", sorted(CASES))
def test_bfloat16_forward_and_grad(name, param_dtype):
    """Finite forward with the documented output dtype; finite loss and gradients in their parameters' dtype.

    Each gradient is checked against its own parameter's dtype: ``LorentzMoE`` keeps its raw
    curvatures in float32 whatever ``param_dtype`` is (its docstring). The VQ embedding has no
    parameters (its codebook is an EMA buffer), so there the straight-through gradient to the input
    is checked instead.
    """
    case = CASES[name]
    layer = case.make(BF16, param_dtype)
    y = case.forward(layer, case.x)
    assert y.dtype == case.out_dtype(param_dtype), f"{name}: output {y.dtype}"
    assert bool(jnp.isfinite(y).all())

    params = jax.tree.leaves(nnx.state(layer, nnx.Param))
    if params:
        loss, grads = nnx.value_and_grad(lambda model: jnp.sum(case.forward(model, case.x).astype(F32) ** 2))(layer)
        leaves = jax.tree.leaves(grads)
        assert len(leaves) == len(params)
        for p, g in zip(params, leaves, strict=True):
            assert g.dtype == p.dtype, f"{name}: gradient {g.dtype} for a {p.dtype} parameter"
    else:
        loss, g_x = jax.value_and_grad(lambda x: jnp.sum(case.forward(layer, x).astype(F32) ** 2))(case.x)
        assert g_x.dtype == BF16
        leaves = [g_x]
    assert bool(jnp.isfinite(loss))
    for g in leaves:
        assert bool(jnp.isfinite(g).all()), f"{name}: non-finite gradient"
    assert any(bool(jnp.any(g != 0)) for g in leaves), f"{name}: every gradient is zero"


@PARAM_DTYPES
@pytest.mark.parametrize("name", STATEFUL)
def test_bfloat16_state_stored_in_float32(name, param_dtype):
    """Running statistics and routing state stay at least float32 with bfloat16 activations or parameters."""
    layer = CASES[name].make(BF16, param_dtype)
    state = _state_leaves(layer)
    assert state, f"{name}: no floating state"
    for path, value in state.items():
        assert value.dtype == F32, f"{name}: {path} stored as {value.dtype}"
    CASES[name].train_step(layer, CASES[name].x)
    for path, value in _state_leaves(layer).items():
        assert value.dtype == F32, f"{name}: {path} became {value.dtype} after a step"


def _run(case, act, param_dtype, n_steps, start=None):
    """``n_steps`` jitted train steps; ``start`` (another layer) supplies the initial state, cast."""
    layer = case.make(act, param_dtype)
    if start is not None:
        nnx.update(layer, jax.tree.map(lambda a, b: a.astype(b.dtype), nnx.state(start), nnx.state(layer)))
    initial = _state_leaves(layer)
    step = nnx.jit(case.train_step)
    x = case.x.astype(act)
    for _ in range(n_steps):
        step(layer, x)
    return initial, _state_leaves(layer)


@PARAM_DTYPES
@pytest.mark.parametrize("name", STATEFUL)
def test_bfloat16_moving_averages_reach_float32_run(name, param_dtype):
    """After N_STEPS steps every moving average agrees with a float32 run from the same start."""
    case = CASES[name]
    start = case.make(BF16, param_dtype)
    _, got = _run(case, BF16, param_dtype, N_STEPS, start=start)
    initial, ref = _run(case, F32, F32, N_STEPS, start=start)
    for path, ref_value in ref.items():
        r = np.asarray(ref_value, np.float64)
        travel = np.max(np.abs(r - np.asarray(initial[path], np.float64)))
        assert travel > 0.1, f"{name}: the float32 reference of {path} moved only {travel:.3g}"
        g = np.asarray(got[path].astype(F32), np.float64)
        err = np.max(np.abs(g - r) / (EPS_BF16 * np.maximum(1.0, np.abs(r))))
        assert err <= EMA_TOL, f"{name}: {path} is {err:.2f} bfloat16 eps from the float32 run (moved {travel:.3f})"


# Calls of `proj` inside the VQ's EMA update: the dtype each ran in.
_PROJ_CALLS: list[jnp.dtype] = []


def test_bfloat16_vq_ema_runs_in_float32_and_traces_once(monkeypatch):
    """A bfloat16 forward runs the EMA blend on a float32 ball, and three jitted updates trace once.

    In 1.7 the layer held a user manifold, and the test checked that the float32 copy kept a user
    subclass's attributes. The 2.0 layer takes no manifold (it builds ``Poincare`` itself), so what is
    left to check is the dtype of that ball and that building it does not retrace.
    """
    import hyperbolix.nn.poincare_vq as poincare_vq

    class _RecordingPoincare(Poincare):
        def proj(self, x, c):
            _PROJ_CALLS.append(jnp.dtype(self.dtype))
            return super().proj(x, c)

    monkeypatch.setattr(poincare_vq, "Poincare", _RecordingPoincare)
    vq = PoincareVQEmbedding(num_codes=6, dim=5, rngs=nnx.Rngs(0), init_scale=0.3)
    out = vq(V_VQ_NC, C)
    assert out.z.dtype == BF16
    ema_update = nnx.jit(lambda m, z_NC, indices_N: m.ema_update(z_NC, indices_N, C))
    _PROJ_CALLS.clear()
    ema_update(vq, out.z, out.indices)
    n_traced = len(_PROJ_CALLS)
    for _ in range(2):
        ema_update(vq, out.z, out.indices)
    assert n_traced > 0, "ema_update never called the ball's proj"
    assert len(_PROJ_CALLS) == n_traced, "ema_update retraced"
    assert set(_PROJ_CALLS) == {jnp.dtype(F32)}, f"the EMA ran with {set(_PROJ_CALLS)}"


# ---------------------------------------------------------------------------
# Sub-float32 time-coordinate rebuilds, hybrid `"gemm"` midpoint, and BF16_BF16_F32 contract
# ---------------------------------------------------------------------------


def _bf16_ulp_diff(a_bf16: jax.Array, b_bf16: jax.Array) -> np.ndarray:
    """Exact ulp distance between positive finite bfloat16 arrays via their uint16 bit pattern."""
    a_u16 = np.asarray(jax.lax.bitcast_convert_type(a_bf16, jnp.uint16), dtype=np.int32)
    b_u16 = np.asarray(jax.lax.bitcast_convert_type(b_bf16, jnp.uint16), dtype=np.int32)
    return np.abs(a_u16 - b_u16)


@pytest.mark.parametrize("dim", [64, 909, 3639])
@pytest.mark.parametrize(("c", "c_out"), [(1.0, 1.0), (0.3, 2.0)], ids=["same_c", "change_c"])
def test_spatial_to_hyperboloid_bfloat16_single_rounding(dim, c, c_out):
    """``spatial_to_hyperboloid`` in bfloat16 matches float32-promoted computation within 1 bf16 ulp."""
    s_ND = (0.3 * jax.random.normal(jax.random.PRNGKey(dim), (16, dim), dtype=F32)).astype(BF16)
    # Include a swamping row [10.0, 0.1, 0.1, ...] whose small squares would be lost under bf16 squaring.
    swamp_D = jnp.full((dim,), 0.1, dtype=BF16).at[0].set(jnp.asarray(10.0, dtype=BF16))
    s_ND = s_ND.at[0].set(swamp_D)

    got_NA = spatial_to_hyperboloid(s_ND, c, c_out=c_out)
    assert got_NA.dtype == BF16
    assert bool(jnp.all(jnp.isfinite(got_NA.astype(F32))))

    # Reference: lift the same stored bf16 scaled spatial vector in float32, then round x0 once to bf16.
    scale = jnp.sqrt(quotient_in_input_dtype(c, c_out, BF16))
    scaled_ND = scale * s_ND
    ref_x0_N = jnp.sqrt(jnp.sum(scaled_ND.astype(F32) ** 2, axis=-1) + 1.0 / jnp.asarray(c_out, dtype=F32)).astype(BF16)
    np.testing.assert_array_equal(np.asarray(got_NA[..., 1:]), np.asarray(scaled_ND))
    assert int(np.max(_bf16_ulp_diff(got_NA[..., 0], ref_x0_N))) <= 1

    g_ND = jax.grad(lambda s: jnp.sum(spatial_to_hyperboloid(s, c, c_out=c_out)[..., 0].astype(F32)))(s_ND)
    assert g_ND.dtype == BF16
    assert bool(jnp.all(jnp.isfinite(g_ND.astype(F32))))
    assert bool(jnp.any(g_ND != 0))


@pytest.mark.parametrize("c", [0.1, 1.0])
def test_hcat_and_ilnn_conv_bfloat16_time_promotion(c):
    """Window-sum conv time rebuilds (``_hcat_conv_operands``, ``HyperboloidILNNConv2D``) promote below float32."""
    m_bf16 = Hyperboloid(dtype=BF16)
    m_f32 = Hyperboloid(dtype=F32)
    s_BHWD = (0.3 * jax.random.normal(jax.random.PRNGKey(11), (1, 5, 5, 16), dtype=F32)).astype(BF16)
    # One hot pixel beside small neighbors stresses both per-pixel squaring and cross-window sums.
    s_BHWD = s_BHWD.at[0, 2, 2, 0].set(jnp.asarray(10.0, dtype=BF16))
    x_BHWA = spatial_to_hyperboloid(s_BHWD, c)

    _, time_bf16 = _hcat_conv_operands(x_BHWA, m_bf16, (3, 3), (1, 1), "SAME", "origin", c)
    _, time_f32 = _hcat_conv_operands(x_BHWA.astype(F32), m_f32, (3, 3), (1, 1), "SAME", "origin", c)
    assert time_bf16.dtype == BF16
    assert int(np.max(_bf16_ulp_diff(time_bf16, time_f32.astype(BF16)))) <= 1

    fhcnn = HyperboloidFHCNNConv2D(
        in_channels=17,
        out_channels=9,
        kernel_size=(3, 3),
        input_space="manifold",
        rngs=nnx.Rngs(0),
        dtype=BF16,
        param_dtype=F32,
    )
    loss_f, grads_f = nnx.value_and_grad(lambda mod: jnp.sum(mod(x_BHWA, c).astype(F32) ** 2))(fhcnn)
    assert bool(jnp.isfinite(loss_f))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads_f))

    # Near-origin ILNN conv at c=0.1: raw bf16 `time**2 - 1/c` went negative (-0.0625) on origin pixels.
    s_near_BHWD = (0.01 * jax.random.normal(jax.random.PRNGKey(12), (1, 5, 5, 8), dtype=F32)).astype(BF16)
    x_near_BHWA = spatial_to_hyperboloid(s_near_BHWD, c)
    ilnn = HyperboloidILNNConv2D(
        in_channels=9,
        out_channels=5,
        kernel_size=(3, 3),
        input_space="manifold",
        rngs=nnx.Rngs(1),
        dtype=BF16,
        param_dtype=F32,
    )
    y_ilnn = ilnn(x_near_BHWA, c)
    assert y_ilnn.dtype == BF16
    assert bool(jnp.all(jnp.isfinite(y_ilnn.astype(F32))))
    loss_i, grads_i = nnx.value_and_grad(lambda mod: jnp.sum(mod(x_near_BHWA, c).astype(F32) ** 2))(ilnn)
    assert bool(jnp.isfinite(loss_i))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads_i))
    assert any(bool(jnp.any(g != 0)) for g in jax.tree.leaves(grads_i))


@pytest.mark.parametrize("spatial_norm", [4.0, 30.0])
def test_hyperboloid_midpoint_gemm_bfloat16_tight_cloud_and_xla_barrier(spatial_norm):
    """Promoted sub-float32 ``"gemm"`` midpoint stays accurate on tight clouds and under jitted f32 softmax.

    Without float32 accumulation and rebuilt ``t_m``, stored bfloat16 sheet quantization drops
    ``h_0^2 - ||h_s||^2`` below its lower bound (relative error ~0.72 at ``||x_s|| = 30``). Under
    ``jit``, without ``optimization_barrier(weights)``, XLA:GPU elides ``f32 -> bf16 -> f32`` on the
    mixed-dtype time contraction ``h_0`` while keeping bf16 weights in ``h_s``, breaking ``jit`` vs
    eager by ~0.37.
    """
    c = 1.0
    m, n, d = 64, 8, 909
    k_dir, k_noise, k_logits = jax.random.split(jax.random.PRNGKey(int(spatial_norm)), 3)
    base_D = jax.random.normal(k_dir, (d,), dtype=F32)
    base_D = base_D / jnp.linalg.norm(base_D)
    # Tight cloud: 5% angular spread around one direction.
    dirs_MD = base_D[None, :] + 0.05 * jax.random.normal(k_noise, (m, d), dtype=F32)
    dirs_MD = dirs_MD / jnp.linalg.norm(dirs_MD, axis=-1, keepdims=True)
    s_MD = (spatial_norm * dirs_MD).astype(BF16)
    pts_MA = spatial_to_hyperboloid(s_MD, c)
    logits_NM = 4.0 * jax.random.normal(k_logits, (n, m), dtype=F32)

    def fwd_from_logits(logits, pts):
        w_NM = jax.nn.softmax(logits, axis=-1).astype(BF16)
        return hyperboloid_midpoint(pts, w_NM, c, centroid_form="gemm")

    eager_NA = fwd_from_logits(logits_NM, pts_MA)
    jitted_NA = jax.jit(fwd_from_logits)(logits_NM, pts_MA)
    assert eager_NA.dtype == BF16
    assert jitted_NA.dtype == BF16
    assert bool(jnp.all(jnp.isfinite(jitted_NA.astype(F32))))

    # Float64 exact oracle on the stored bf16 spatial vectors and bf16 softmax weights.
    w64_NM = np.asarray(jax.nn.softmax(logits_NM, axis=-1).astype(BF16), dtype=np.float64)
    s64_MD = np.asarray(s_MD, dtype=np.float64)
    t64_M = np.sqrt(np.sum(s64_MD**2, axis=-1) + 1.0 / c)
    h0_N = w64_NM @ t64_M
    hs_ND = w64_NM @ s64_MD
    denom_N = np.sqrt(c * (h0_N**2 - np.sum(hs_ND**2, axis=-1)))
    ref_s_ND = hs_ND / denom_N[:, None]
    ref_NA = np.concatenate([np.sqrt(np.sum(ref_s_ND**2, axis=-1, keepdims=True) + 1.0 / c), ref_s_ND], axis=-1)

    ref_norm = np.linalg.norm(ref_NA, axis=-1)
    eager_rel = float(np.max(np.linalg.norm(np.asarray(eager_NA, dtype=np.float64) - ref_NA, axis=-1) / ref_norm))
    jit_rel = float(np.max(np.linalg.norm(np.asarray(jitted_NA, dtype=np.float64) - ref_NA, axis=-1) / ref_norm))
    jit_eager_rel = float(
        np.max(
            np.linalg.norm(np.asarray(jitted_NA, dtype=np.float64) - np.asarray(eager_NA, dtype=np.float64), axis=-1)
            / ref_norm
        )
    )
    assert eager_rel < 1.5e-2, f"eager rel error {eager_rel:.4f}"
    assert jit_rel < 1.5e-2, f"jit rel error {jit_rel:.4f}"
    assert jit_eager_rel < 1e-2, f"jit vs eager diverged by {jit_eager_rel:.4f}"

    # Gradients w.r.t. logits and spatial inputs stay finite, nonzero, and in the input dtypes.
    g_logits, g_s = jax.grad(
        lambda lg, s: jnp.sum(fwd_from_logits(lg, spatial_to_hyperboloid(s, c)).astype(F32) ** 2),
        argnums=(0, 1),
    )(logits_NM, s_MD)
    assert g_logits.dtype == F32 and g_s.dtype == BF16
    assert bool(jnp.all(jnp.isfinite(g_logits))) and bool(jnp.any(g_logits != 0))
    assert bool(jnp.all(jnp.isfinite(g_s.astype(F32)))) and bool(jnp.any(g_s != 0))

    # Mixed dtype (bf16 points, f32 weights) preserves result_type (f32) and stays accurate.
    mixed_NA = hyperboloid_midpoint(pts_MA, jax.nn.softmax(logits_NM, axis=-1), c, centroid_form="gemm")
    assert mixed_NA.dtype == F32
    assert bool(jnp.all(jnp.isfinite(mixed_NA)))


def test_hyperboloid_midpoint_gemm_bfloat16_edge_cases():
    """Sub-float32 promoted ``"gemm"`` preserves non-finite, non-positive, zero-weight, and signed-weight contracts."""
    c = 1.0
    pts_MA = spatial_to_hyperboloid(jnp.array([[0.3, -0.2], [1.0, 0.5], [0.1, 0.9]], dtype=BF16), c)
    w_1M = jnp.array([[0.2, 0.3, 0.5]], dtype=BF16)
    w_one_1M = jnp.array([[1.0, 0.0, 0.0]], dtype=BF16)

    # Non-finite or non-positive stored time coordinates must stay non-finite / NaN (not silently rebuilt).
    for bad_MA, w_cur in (
        (pts_MA.at[1, 0].set(jnp.asarray(jnp.inf, dtype=BF16)), w_1M),
        (pts_MA.at[2, 0].set(jnp.asarray(jnp.nan, dtype=BF16)), w_1M),
        (pts_MA.at[0, 0].set(jnp.asarray(0.0, dtype=BF16)), w_one_1M),
        (pts_MA.at[0, 0].set(jnp.asarray(-1.0, dtype=BF16)), w_one_1M),
    ):
        out_1A = hyperboloid_midpoint(bad_MA, w_cur, c, centroid_form="gemm")
        out_jit_1A = jax.jit(lambda p, w=w_cur: hyperboloid_midpoint(p, w, c, centroid_form="gemm"))(bad_MA)
        assert not bool(jnp.all(jnp.isfinite(out_1A.astype(F32)))), f"expected non-finite, got {out_1A}"
        assert not bool(jnp.all(jnp.isfinite(out_jit_1A.astype(F32)))), f"expected non-finite under jit, got {out_jit_1A}"

    # All-zero weights return the origin; invalid signed rows return NaN; valid signed row returns a finite point.
    angle = 0.5 / float(np.sinh(2.0))
    u_MD = np.array([[1.0, 0.0, 0.0], [np.cos(angle), np.sin(angle), 0.0], [0.0, 0.6, 0.8]], dtype=np.float32)
    radii = np.array([2.0, 2.0, 1.5], dtype=np.float32)
    s_edge_MD = jnp.asarray(np.sinh(radii)[:, None] * u_MD, dtype=BF16)
    pts_edge_MA = spatial_to_hyperboloid(s_edge_MD, c)
    w_edge_NM = jnp.array(
        [[1.0, -0.5, 0.0], [1.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]], dtype=BF16
    )
    got_NA = hyperboloid_midpoint(pts_edge_MA, w_edge_NM, c, centroid_form="gemm")
    assert got_NA.dtype == BF16
    assert bool(jnp.all(jnp.isfinite(got_NA[0].astype(F32))))
    assert bool(jnp.all(jnp.isnan(got_NA[1:4].astype(F32)))), f"expected NaN for invalid rows: {got_NA[1:4]}"
    np.testing.assert_array_equal(np.asarray(got_NA[4], dtype=np.float32), [1.0, 0.0, 0.0, 0.0])


def _all_dot_precisions(fn, x):
    """Collect ``precision`` params of every ``dot_general`` inside ``jax.make_jaxpr(fn)(x)``."""

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn
            for value in eqn.params.values():
                for sub in value if isinstance(value, (list, tuple)) else [value]:
                    inner = getattr(sub, "jaxpr", sub)
                    if hasattr(inner, "eqns"):
                        yield from walk(inner)

    return [e.params["precision"] for e in walk(jax.make_jaxpr(fn)(x).jaxpr) if e.primitive.name == "dot_general"]


def test_bf16_bf16_f32_mixed_precision_contract():
    """``jax.default_matmul_precision("BF16_BF16_F32")`` hits weight GEMMs while geometry dots stay HIGHEST."""
    highest2 = (precision_mod.MATMUL_PRECISION, precision_mod.MATMUL_PRECISION)
    bf16_preset = jax.lax.DotAlgorithmPreset.BF16_BF16_F32

    x_htc_BA = _hyperboloid_points(8, 16, 0.5, 21)
    htc = HyperboloidHTCLinear(in_dim=17, out_dim=17, rngs=nnx.Rngs(0), param_dtype=F32)

    x_seq_BSA = _hyperboloid_points(10, 8, 0.5, 22).reshape(2, 5, 9)
    mla = HyperboloidMLA(
        dim=9,
        num_heads=2,
        kv_lora_rank=4,
        qk_nope_head_dim=3,
        qk_rope_head_dim=5,
        v_head_dim=4,
        rngs=nnx.Rngs(0),
        param_dtype=F32,
    )
    moe = HyperboloidMoE(dim=9, inter_dim=6, num_routed=4, num_shared=1, top_k=2, rngs=nnx.Rngs(0), param_dtype=F32)

    specs = [
        ("HTC", htc, lambda mod, x: mod(x, C), x_htc_BA, 0),
        ("MLA", mla, lambda mod, x: mod(x, C, causal=True), x_seq_BSA, 4),
        ("MoE", moe, lambda mod, x: mod(x, C)[0], x_seq_BSA, 1),
    ]
    for name, layer, call, x_in, min_pinned in specs:
        with jax.default_matmul_precision(None):
            precs_default = _all_dot_precisions(lambda x, m=layer, f=call: f(m, x), x_in)
        n_unpinned = sum(p is None for p in precs_default)
        n_pinned = sum(p == highest2 for p in precs_default)
        assert n_unpinned >= 1, f"{name}: expected unpinned weight GEMMs, got {precs_default}"
        assert n_pinned >= min_pinned, f"{name}: expected >= {min_pinned} pinned geometry dots, got {precs_default}"

        with jax.default_matmul_precision("BF16_BF16_F32"):
            precs_mp = _all_dot_precisions(lambda x, m=layer, f=call: f(m, x), x_in)
            y = call(layer, x_in)
            loss, grads = nnx.value_and_grad(lambda mod, f=call, x=x_in: jnp.sum(f(mod, x) ** 2))(layer)

        assert sum(p == bf16_preset for p in precs_mp) == n_unpinned, f"{name}: {precs_mp}"
        assert sum(p == highest2 for p in precs_mp) == n_pinned, f"{name}: {precs_mp}"
        assert y.dtype == F32
        assert bool(jnp.all(jnp.isfinite(y)))
        sheet_err = float(jnp.max(jnp.abs(-(y[..., 0] ** 2) + jnp.sum(y[..., 1:] ** 2, axis=-1) + 1.0 / C)))
        assert sheet_err < 1e-4, f"{name}: sheet constraint error {sheet_err}"
        assert bool(jnp.isfinite(loss))
        grad_leaves = jax.tree.leaves(grads)
        assert all(g.dtype == F32 and bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
        assert any(bool(jnp.any(g != 0)) for g in grad_leaves)
