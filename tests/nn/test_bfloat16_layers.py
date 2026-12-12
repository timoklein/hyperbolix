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

from hyperbolix.manifolds import Poincare
from hyperbolix.nn import (
    HyperboloidFGGBatchNorm,
    HyperboloidGyroBatchNorm,
    HyperboloidGyroRMSNorm,
    HyperboloidHRCBatchNorm,
    HyperboloidHRCLayerNorm,
    HyperboloidHRCRMSNorm,
    HyperboloidMLA,
    HyperboloidMoE,
    HyperboloidMoEGate,
    PoincareBatchNorm2D,
    PoincareGyroRMSNorm,
    PoincareVQEmbedding,
    PVGyroBatchNorm,
    PVGyroRMSNorm,
)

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
