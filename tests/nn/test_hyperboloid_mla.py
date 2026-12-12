"""Tests for HyperboloidMLA, the hyperbolic multi-head latent attention of HELM (He et al. 2025).

Dimension key:
  B batch  S query positions  T key positions  H heads  A model ambient dim
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import hyperboloid_mla as mla_module
from hyperbolix.nn.hyperboloid_core import spatial_to_hyperboloid
from hyperbolix.nn.hyperboloid_mla import HyperboloidMLA

# Small HELM-shaped config: dim ambient; qk_nope spatial; qk_rope and v ambient.
DIM, HEADS, KV_RANK, QK_NOPE, QK_ROPE, V_HEAD = 9, 2, 4, 3, 5, 4
BATCH, SEQ = 2, 6


def _make_layer(dtype=jnp.float32, seed=0, **kwargs):
    return HyperboloidMLA(
        dim=DIM,
        num_heads=HEADS,
        kv_lora_rank=KV_RANK,
        qk_nope_head_dim=QK_NOPE,
        qk_rope_head_dim=QK_ROPE,
        v_head_dim=V_HEAD,
        rngs=nnx.Rngs(seed),
        param_dtype=dtype,
        **kwargs,
    )


def _make_points(key, c, dtype=jnp.float32, batch=BATCH, seq=SEQ, scale=0.5):
    """(B, S, A) hyperboloid points at moderate radius."""
    spatial = jax.random.normal(key, (batch, seq, DIM - 1), dtype=dtype) * scale
    return spatial_to_hyperboloid(spatial, c, c_out=c)


def _randomize_params(layer, seed=1):
    """Move biases, RMSNorm scale and tau off their init so the reference match exercises them."""
    rng = np.random.default_rng(seed)
    for proj in (layer.wq, layer.wkv_a, layer.wkv_b, layer.wo):
        bias = proj.bias
        bias[...] = jnp.asarray(0.1 * rng.standard_normal(bias.shape), dtype=bias[...].dtype)
    scale = layer.kv_norm.rms.scale
    scale[...] = jnp.asarray(1.0 + 0.1 * rng.standard_normal(scale.shape), dtype=scale[...].dtype)
    layer.log_tau[...] = jnp.asarray(math.log(3.0), dtype=layer.log_tau[...].dtype)


def _lorentz_residual(y, c):
    """|<y, y>_L + 1/c| per point."""
    y = np.asarray(y, dtype=np.float64)
    return np.abs(-(y[..., 0] ** 2) + np.sum(y[..., 1:] ** 2, axis=-1) + 1.0 / c)


# ---------------------------------------------------------------------------
# Float64 NumPy transcription of HELM's forward (helm/modules/hmla.py, q_lora_rank = 0),
# written against the reference's own code, not the layer: torch-layout weights, the complex
# rotary multiply, HELM's `project`, `cinner`, clamped `lorentzian_centroid`, LorentzRMSNorm and
# LorentzLinear time rebuilds, and masked_fill(mask, -1e18). HELM's k is 1/c here.
# HELM's learnable scalar score bias (`scores / self.softmax_scale + self.bias`) is kept in the
# transcription at a nonzero value; the layer omits it, so the match also checks that it cancels.
# HELM learns tau (`softmax_scale`) raw; the layer stores log_tau, so the transcription reads
# tau = exp(log_tau).
# ---------------------------------------------------------------------------

HELM_SCORE_BIAS = 0.3


def _ref_linear(x, kernel, bias):
    weight = np.asarray(kernel, np.float64).T  # torch nn.Linear layout (out, in)
    return x @ weight.T + np.asarray(bias, np.float64)


def _ref_apply_rotary_emb(x, freqs_cis):
    """x (B, S, H, d); freqs_cis (S, d/2) complex. torch.view_as_complex over adjacent pairs."""
    x_complex = x[..., 0::2] + 1j * x[..., 1::2]
    y = x_complex * freqs_cis[None, :, None, :]
    out = np.empty_like(x)
    out[..., 0::2] = y.real
    out[..., 1::2] = y.imag
    return out


def _ref_project(x_space, k):
    return np.concatenate([np.sqrt(np.sum(x_space**2, axis=-1, keepdims=True) + k), x_space], axis=-1)


def _helm_reference_forward(layer, x, c, positions, masked_BST, rope_base=10000.0, rms_eps=1e-8):
    x = np.asarray(x, np.float64)
    k = 1.0 / c
    bsz, seqlen, _ = x.shape
    n_heads, rank = HEADS, KV_RANK
    qk_head_dim = QK_NOPE + QK_ROPE
    p = lambda v: np.asarray(v[...], np.float64)  # noqa: E731

    d = QK_ROPE - 1
    freqs = 1.0 / (rope_base ** (np.arange(0, d, 2, dtype=np.float64) / d))
    freqs_cis = np.exp(1j * np.outer(np.asarray(positions, np.float64), freqs))  # (S, d/2)

    q = _ref_linear(x, layer.wq.kernel, layer.wq.bias)  # return_space=True
    q = q.reshape(bsz, seqlen, n_heads, qk_head_dim - 1)
    q_nope, q_pe = q[..., :QK_NOPE], q[..., QK_NOPE:]
    q_pe = _ref_apply_rotary_emb(q_pe, freqs_cis)
    kv = _ref_linear(x, layer.wkv_a.kernel, layer.wkv_a.bias)
    kv, k_pe = kv[..., :rank], kv[..., rank:]
    k_pe = _ref_apply_rotary_emb(k_pe[:, :, None, :], freqs_cis)
    q = np.concatenate([q_nope, q_pe], axis=-1)

    # LorentzRMSNorm(space_only=True): F.rms_norm, then time = sqrt(clamp(|n|^2 + k, 1e-4)).
    normed = kv / np.sqrt(np.mean(kv**2, axis=-1, keepdims=True) + rms_eps) * p(layer.kv_norm.rms.scale)
    kv_point = np.concatenate([np.sqrt(np.maximum(np.sum(normed**2, -1, keepdims=True) + k, 1e-4)), normed], -1)
    kv = _ref_linear(kv_point, layer.wkv_b.kernel, layer.wkv_b.bias)
    kv = kv.reshape(bsz, seqlen, n_heads, QK_NOPE + V_HEAD - 1)
    k_nope, v = kv[..., :QK_NOPE], kv[..., QK_NOPE:]
    kk = np.concatenate([k_nope, np.broadcast_to(k_pe, (bsz, seqlen, n_heads, QK_ROPE - 1))], axis=-1)

    qs = _ref_project(q, k).transpose(0, 2, 1, 3)  # (B, H, S, L)
    ks = _ref_project(kk, k).transpose(0, 2, 1, 3)
    qs_neg = qs.copy()
    qs_neg[..., 0] *= -1  # cinner
    scores = 2 * k + 2 * (qs_neg @ np.swapaxes(ks, -1, -2))  # (B, H, S, T)
    softmax_scale = np.exp(p(layer.log_tau))  # HELM's raw tau
    scores = scores / softmax_scale + HELM_SCORE_BIAS
    if masked_BST is not None:
        scores = np.where(np.asarray(masked_BST)[:, None], -1e18, scores)  # shape_mask: [B,N,N] -> [B,1,N,N]
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    scores = scores / scores.sum(axis=-1, keepdims=True)

    vs = _ref_project(v, k).transpose(0, 2, 1, 3)  # (B, H, T, W)
    ave = scores @ vs
    l_inner = -(ave[..., :1] ** 2) + np.sum(ave[..., 1:] ** 2, axis=-1, keepdims=True)
    denom = np.sqrt(np.maximum(np.abs(-l_inner), 1e-8))
    centroid = math.sqrt(k) * ave / denom  # (B, H, S, W)
    flat = centroid.transpose(0, 2, 1, 3).reshape(bsz, seqlen, n_heads * V_HEAD)
    out_space = _ref_linear(flat, layer.wo.kernel, layer.wo.bias)
    out_time = np.sqrt(np.maximum(np.sum(out_space**2, -1, keepdims=True) + k, 1e-8))
    return np.concatenate([out_time, out_space], axis=-1)


def _masks(kind):
    """(causal, segment_ids, attention_mask, HELM masked_BST with True = masked)."""
    masked = np.zeros((BATCH, SEQ, SEQ), dtype=bool)
    causal = kind != "none"
    segment_ids = attention_mask = None
    if causal:
        masked |= np.triu(np.ones((SEQ, SEQ), dtype=bool), k=1)[None]
    if kind == "causal_segment_padding":
        segment_ids = np.array([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=np.int32)
        attention_mask = np.array([[True] * 6, [True] * 4 + [False] * 2])
        masked |= segment_ids[:, :, None] != segment_ids[:, None, :]  # train.py: block where seq_ids differ
        masked |= ~attention_mask[:, None, :]
        segment_ids, attention_mask = jnp.asarray(segment_ids), jnp.asarray(attention_mask)
    return causal, segment_ids, attention_mask, (masked if kind != "none" else None)


@pytest.mark.parametrize("centroid_form", ["gemm", "variance"])
@pytest.mark.parametrize("mask_kind", ["none", "causal", "causal_segment_padding"])
@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_matches_helm_reference_float64(c, mask_kind, centroid_form):
    """Same weights through the layer and a float64 transcription of HELM's forward agree.

    ``"gemm"`` (the default) is HELM's centroid formula; ``"variance"`` is the same value by a
    cancellation-free route. At this radius both agree with the reference to rounding: measured
    max relative difference 2.3e-13 (gemm) and 2.6e-13 (variance)
    (``logs/2026-09-30_helm-centroid/reference_match_probe.out``).
    """
    layer = _make_layer(jnp.float64, centroid_form=centroid_form)
    _randomize_params(layer)
    x = _make_points(jax.random.PRNGKey(3), c, jnp.float64)
    causal, segment_ids, attention_mask, masked = _masks(mask_kind)
    out = layer(x, c, causal=causal, segment_ids=segment_ids, attention_mask=attention_mask)
    ref = _helm_reference_forward(layer, x, c, np.arange(SEQ), masked)
    assert out.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(out), ref, atol=1e-12, rtol=1e-12)


@pytest.mark.usefixtures("full_float32_matmul")
def test_matches_helm_reference_float32():
    """Float32 layer against the float64 reference at moderate radius."""
    c = 1.0
    layer = _make_layer(jnp.float32)
    _randomize_params(layer)
    x = _make_points(jax.random.PRNGKey(4), c, jnp.float32)
    causal, segment_ids, attention_mask, masked = _masks("causal_segment_padding")
    out = layer(x, c, causal=causal, segment_ids=segment_ids, attention_mask=attention_mask)
    ref = _helm_reference_forward(layer, x, c, np.arange(SEQ), masked)
    assert out.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(out, np.float64), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_output_shape_and_on_manifold(c, dtype):
    layer = _make_layer(dtype)
    x = _make_points(jax.random.PRNGKey(0), c, dtype)
    out = layer(x, c, causal=True)
    assert out.shape == (BATCH, SEQ, DIM)
    assert out.dtype == dtype
    manifold = Hyperboloid(dtype=dtype)
    atol = 1e-4 if dtype == jnp.float32 else 1e-10
    flat = out.reshape(-1, DIM)
    assert bool(jnp.all(jax.vmap(manifold.is_in_manifold, in_axes=(0, None, None))(flat, c, atol)))
    assert np.max(_lorentz_residual(out, c)) < atol


def test_init_matches_helm_reference():
    """Xavier-uniform gain sqrt(2) per projection (ambient in, spatial out), zero biases, tau."""
    layer = _make_layer()
    shapes = {
        "wq": (DIM, HEADS * (QK_NOPE + QK_ROPE - 1)),
        "wkv_a": (DIM, KV_RANK + QK_ROPE - 1),
        "wkv_b": (KV_RANK + 1, HEADS * (QK_NOPE + V_HEAD - 1)),
        "wo": (HEADS * V_HEAD, DIM - 1),
    }
    for name, (fan_in, fan_out) in shapes.items():
        proj = getattr(layer, name)
        kernel = np.asarray(proj.kernel[...])
        bound = math.sqrt(12.0 / (fan_in + fan_out))
        assert kernel.shape == (fan_in, fan_out)
        assert np.max(np.abs(kernel)) <= bound
        assert np.max(np.abs(kernel)) > 0.5 * bound
        assert np.all(np.asarray(proj.bias[...]) == 0.0)
    assert float(jnp.exp(layer.log_tau[...])) == pytest.approx(math.sqrt(HEADS * (QK_NOPE + QK_ROPE)))
    assert float(jnp.exp(_make_layer(init_tau=2.5).log_tau[...])) == pytest.approx(2.5)
    fixed = _make_layer(init_scale=0.05)
    assert np.max(np.abs(np.asarray(fixed.wq.kernel[...]))) <= 0.05


def test_temperature_stays_positive_where_raw_tau_would_turn_negative():
    """One Adam step of size 1 from ``tau = 0.5`` takes a raw ``tau`` to about -0.5; ``log_tau`` keeps it positive.

    Adam's first step moves each parameter by about ``lr * sign(grad)``. With the loss signed so
    that it asks for a smaller ``tau``, the same step on HELM's raw ``tau`` (gradient
    ``dL/dtau = dL/dlog_tau / tau``) lands below zero, where the softmax flips; on ``log_tau``
    it lands at ``tau = 0.5 / e``.
    """
    c, init_tau, lr = 1.0, 0.5, 1.0
    layer = _make_layer(init_tau=init_tau)
    x = _make_points(jax.random.PRNGKey(0), c)

    def loss_fn(model):
        return jnp.sum(model(x, c, causal=True)[..., 1:] ** 2)

    grad_log_tau = float(nnx.grad(loss_fn)(layer).log_tau[...])
    assert grad_log_tau != 0.0
    sign = math.copysign(1.0, grad_log_tau)  # signed loss: descent lowers tau

    # HELM's raw parameterization under the same optimizer step goes negative.
    raw_tau = jnp.asarray(init_tau, dtype=jnp.float32)
    raw_opt = optax.adam(lr)
    raw_update, _ = raw_opt.update(jnp.asarray(abs(grad_log_tau) / init_tau), raw_opt.init(raw_tau))
    assert float(optax.apply_updates(raw_tau, raw_update)) < 0.0

    optimizer = nnx.Optimizer(layer, optax.adam(lr), wrt=nnx.Param)
    optimizer.update(layer, nnx.grad(lambda model: sign * loss_fn(model))(layer))
    tau = float(jnp.exp(layer.log_tau[...]))
    assert 0.0 < tau < init_tau
    assert tau == pytest.approx(init_tau / math.e, rel=1e-4)
    assert bool(jnp.all(jnp.isfinite(layer(x, c, causal=True))))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"qk_rope_head_dim": 4},  # spatial 3: odd
        {"qk_rope_head_dim": 1},  # spatial 0
        {"v_head_dim": 1},
        {"kv_lora_rank": 0},
        {"dim": 1},
        {"centroid_form": "clamp"},
        {"init_tau": 0.0},
        {"init_tau": -1.0},
    ],
)
def test_rejects_invalid_dims(kwargs):
    config = {
        "dim": DIM,
        "num_heads": HEADS,
        "kv_lora_rank": KV_RANK,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
    }
    config.update(kwargs)
    with pytest.raises(ValueError):
        HyperboloidMLA(**config, rngs=nnx.Rngs(0))


def test_rejects_bad_call_shapes():
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), 1.0)
    with pytest.raises(ValueError):
        layer(x[..., :-1], 1.0, causal=True)
    with pytest.raises(ValueError):
        layer(x, 1.0, causal=True, positions=jnp.arange(SEQ + 1))
    with pytest.raises(ValueError):
        layer(x, 1.0, causal=True, segment_ids=jnp.zeros((BATCH, SEQ + 1), dtype=jnp.int32))


def test_gemm_centroid_has_no_sequence_squared_times_width_intermediate(on_gpu):
    """The default ``"gemm"`` centroid holds no ``(B, H, S, T, v_head_dim - 1)`` array.

    Compiled temp memory of one forward+backward at ``S = 256``, ``v_head_dim = 65``: the
    variance form's intermediate alone is ``B*H*S*S*64*4`` bytes (32 MiB here). The default
    layer's temp must stay below an eighth of it, and the variance layer's temp must reach it,
    so the check can see the intermediate (CPU, jax 0.12.1: 2.71 and 35.23 MiB).

    CPU only. XLA:GPU fuses the intermediate away and adds a fixed cuBLAS workspace, so on an A100
    the two forms cannot be told apart (``v_head_dim = 65``: 6.10 MiB gemm, 6.74 MiB variance;
    ``v_head_dim = 129``: 6.60 and 7.36 MiB; ``logs/2026-12-11_v2.0-final-pass/3_tests/gpu``).
    """
    if on_gpu:
        pytest.skip(
            "CPU only: XLA:GPU fuses the variance form's (B, H, S, T, v_head_dim - 1) array away; on an A100 its "
            "temp memory is 6.74 MiB against the gemm form's 6.10 MiB, far below the array's 32 MiB, so the check is blind"
        )
    batch, heads, seq, v_head = 1, 2, 256, 65
    intermediate_bytes = batch * heads * seq * seq * (v_head - 1) * 4

    def temp_bytes(**kwargs):
        layer = HyperboloidMLA(
            dim=DIM,
            num_heads=heads,
            kv_lora_rank=KV_RANK,
            qk_nope_head_dim=QK_NOPE,
            qk_rope_head_dim=QK_ROPE,
            v_head_dim=v_head,
            rngs=nnx.Rngs(0),
            **kwargs,
        )
        graphdef, state = nnx.split(layer)
        x = _make_points(jax.random.PRNGKey(0), 1.0, batch=batch, seq=seq)

        def loss(state, x):
            return jnp.sum(nnx.merge(graphdef, state)(x, 1.0, causal=True)[..., 1:] ** 2)

        analysis = jax.jit(jax.value_and_grad(loss, argnums=(0, 1))).lower(state, x).compile().memory_analysis()
        if analysis is None:
            pytest.skip("compiled memory_analysis() is unavailable on this backend")
        return analysis.temp_size_in_bytes, layer.centroid_form

    gemm_temp, default_form = temp_bytes()
    assert default_form == "gemm"
    assert gemm_temp < intermediate_bytes / 8, (gemm_temp, intermediate_bytes)
    variance_temp, _ = temp_bytes(centroid_form="variance")
    assert variance_temp >= intermediate_bytes, (variance_temp, intermediate_bytes)


def _far_value_centroid_errors(seed, centroid_form, c=0.5, seq=16, radius=9.0):
    """Float32 per-head centroids of far values against a float64 variance-form run of the same layer.

    Only the value rows of ``wkv_b`` are changed: head ``h`` gets the bias ``beta * ray_h`` with
    ``beta = sinh(radius) / sqrt(c)`` and the rank-one kernel ``0.3 beta * outer(w, ray_h)``, so every
    value of a head lies on one geodesic ray at scaled radius ``radius`` with a radial spread set by
    ``w . z`` (``w`` reads only the latent's spatial coordinates). Queries and keys keep their
    moderate-radius init, so the scores stay float32-accurate and any centroid error is the
    aggregation's. The centroids are read off the layer's own :func:`lorentz_midpoint` call by
    wrapping it for the duration of the two eager forwards.

    Returns the max geodesic centroid error, the max softmax-weight error and the value radius range.
    """
    V = V_HEAD - 1
    rng = np.random.default_rng(seed)
    layer = _make_layer(jnp.float32, seed=seed, centroid_form=centroid_form)
    reference = _make_layer(jnp.float32, seed=seed, centroid_form="variance")
    beta = math.sinh(radius) / math.sqrt(c)
    w_Z = np.concatenate([[0.0], rng.standard_normal(KV_RANK)])
    w_Z /= np.linalg.norm(w_Z)
    kernel_ZG = np.array(layer.wkv_b.kernel[...], dtype=np.float64)  # (Z, G) = (R+1, H*(N+V))
    bias_G = np.array(layer.wkv_b.bias[...], dtype=np.float64)
    for h in range(HEADS):
        ray_V = rng.standard_normal(V)
        ray_V /= np.linalg.norm(ray_V)
        cols = slice(h * (QK_NOPE + V) + QK_NOPE, (h + 1) * (QK_NOPE + V))
        kernel_ZG[:, cols] = 0.3 * beta * np.outer(w_Z, ray_V)
        bias_G[cols] = beta * ray_V
    for model in (layer, reference):
        model.wkv_b.kernel[...] = jnp.asarray(kernel_ZG, dtype=jnp.float32)
        model.wkv_b.bias[...] = jnp.asarray(bias_G, dtype=jnp.float32)

    real_midpoint = mla_module.hyperboloid_midpoint
    recorded = []

    def recording_midpoint(points, weights, *args, **kwargs):
        centroid = real_midpoint(points, weights, *args, **kwargs)
        recorded.append((points, weights, centroid))
        return centroid

    x_BSA = _make_points(jax.random.PRNGKey(seed), c, jnp.float64, seq=seq)
    mla_module.hyperboloid_midpoint = recording_midpoint
    try:
        reference(x_BSA, c, causal=True)  # float64 forward: float32 weights, cast to the input dtype
        layer(x_BSA.astype(jnp.float32), c, causal=True)
    finally:
        mla_module.hyperboloid_midpoint = real_midpoint
    (value_ref_BHTW, weights_ref_BHST, centroid_ref_BHSW), (_, weights_BHST, centroid_BHSW) = recorded
    assert centroid_ref_BHSW.dtype == jnp.float64 and centroid_BHSW.dtype == jnp.float32

    a_BHT = jnp.arcsinh(math.sqrt(c) * jnp.linalg.norm(value_ref_BHTW[..., 1:], axis=-1))
    w_err = float(jnp.max(jnp.abs(weights_BHST.astype(jnp.float64) - weights_ref_BHST)))
    dist_fn = jax.vmap(Hyperboloid(dtype=jnp.float64).dist, in_axes=(0, 0, None))
    err = float(
        jnp.max(dist_fn(centroid_BHSW.astype(jnp.float64).reshape(-1, V_HEAD), centroid_ref_BHSW.reshape(-1, V_HEAD), c))
    )
    return {"err": err, "w_err": w_err, "a_min": float(a_BHT.min()), "a_max": float(a_BHT.max())}


@pytest.mark.usefixtures("full_float32_matmul")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_variance_centroid_aggregates_far_values_accurately(seed):
    """``centroid_form="variance"`` keeps float32 centroids of values at scaled radius ~9 accurate.

    Values on one ray per head at ``sqrt(c) d ≈ 9``, queries and keys near the origin (asserted
    through the softmax weights), float32 forward against a float64 forward of the same weights. The
    variance form stays within 3e-3 geodesic of the float64 centroid, the bound of
    ``test_full_attention_aggregates_far_values_accurately``. The default ``"gemm"`` form loses the
    centroid here although the scores are accurate: its normalizer cancels with relative error
    ``eps cosh^2(a)``, of order 1 at ``a = 9``. Measured, seeds 0-3: variance 1.1e-4 to 6.4e-4,
    gemm 11.4 to 11.5 nats, weight error at most 3.6e-7
    (``logs/2026-09-30_helm-decisions/mla_far_values_probe.out``).
    """
    variance = _far_value_centroid_errors(seed, "variance")
    assert 8.0 < variance["a_min"] and variance["a_max"] < 10.0, variance
    assert variance["w_err"] < 1e-5, f"softmax weights already differ by {variance['w_err']:.2e}; the scores dominate"
    assert variance["err"] < 3e-3, f"float32 variance centroid {variance['err']:.2e} geodesic from the float64 run"

    gemm = _far_value_centroid_errors(seed, "gemm")
    assert gemm["err"] > 100 * variance["err"], f"gemm {gemm['err']:.2e} vs variance {variance['err']:.2e}"


def _perturb(x, key, where_BS, c):
    """Replace the tokens at where_BS by different on-sheet points."""
    other = _make_points(key, c, x.dtype, scale=1.0)
    return jnp.where(where_BS[..., None], other, x)


def test_causal_no_leakage():
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c)
    t = 2
    future_BS = jnp.broadcast_to(jnp.arange(SEQ) > t, (BATCH, SEQ))
    x_pert = _perturb(x, jax.random.PRNGKey(9), future_BS, c)
    out, out_pert = layer(x, c, causal=True), layer(x_pert, c, causal=True)
    np.testing.assert_allclose(out[:, : t + 1], out_pert[:, : t + 1], atol=1e-6)
    assert float(jnp.max(jnp.abs(out[:, t + 1 :] - out_pert[:, t + 1 :]))) > 1e-3  # non-vacuous


def test_segment_no_leakage():
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c)
    segment_ids = jnp.array([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=jnp.int32)
    # Non-causal, so the later segment could see the earlier one without the segment mask.
    first_segment_BS = segment_ids == 0
    x_pert = _perturb(x, jax.random.PRNGKey(9), first_segment_BS, c)
    out = layer(x, c, causal=False, segment_ids=segment_ids)
    out_pert = layer(x_pert, c, causal=False, segment_ids=segment_ids)
    second = ~np.asarray(first_segment_BS)
    np.testing.assert_allclose(np.asarray(out)[second], np.asarray(out_pert)[second], atol=1e-6)
    unmasked_diff = layer(x, c, causal=False) - layer(x_pert, c, causal=False)
    assert float(jnp.max(jnp.abs(np.asarray(unmasked_diff)[second]))) > 1e-3  # non-vacuous


def test_padding_mask_no_influence():
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c)
    attention_mask = jnp.array([[True] * 6, [True] * 4 + [False] * 2])
    x_pert = _perturb(x, jax.random.PRNGKey(9), ~attention_mask, c)
    out = layer(x, c, causal=False, attention_mask=attention_mask)
    out_pert = layer(x_pert, c, causal=False, attention_mask=attention_mask)
    valid = np.asarray(attention_mask)
    np.testing.assert_allclose(np.asarray(out)[valid], np.asarray(out_pert)[valid], atol=1e-6)
    unmasked_diff = layer(x, c, causal=False) - layer(x_pert, c, causal=False)
    assert float(jnp.max(jnp.abs(np.asarray(unmasked_diff)[valid]))) > 1e-3  # non-vacuous


def test_fully_masked_row_is_finite():
    """A query with no valid key softmaxes to a uniform row instead of NaN."""
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c)
    attention_mask = jnp.zeros((BATCH, SEQ), dtype=jnp.bool_)
    out = layer(x, c, causal=True, attention_mask=attention_mask)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_hope_shift_invariance():
    """Shifting every position by a constant leaves the output unchanged (relative encoding)."""
    c = 1.0
    layer = _make_layer(jnp.float64)
    _randomize_params(layer)
    x = _make_points(jax.random.PRNGKey(5), c, jnp.float64)
    out = layer(x, c, causal=True, positions=jnp.arange(SEQ, dtype=jnp.int32))
    out_shift = layer(x, c, causal=True, positions=jnp.arange(SEQ, dtype=jnp.int32) + 37)
    np.testing.assert_allclose(np.asarray(out), np.asarray(out_shift), atol=1e-9)
    # Non-vacuous: permuting positions (a non-uniform change) does move the output.
    out_perm = layer(x, c, causal=True, positions=jnp.array([0, 2, 1, 3, 5, 4], dtype=jnp.int32))
    assert float(jnp.max(jnp.abs(out - out_perm))) > 1e-6


@pytest.mark.usefixtures("full_float32_matmul")
def test_batched_positions_match_per_row_calls():
    """A ``(B, S)`` position array gives each row what a call on that row alone gives.

    On CPU the two are bitwise equal. On a GPU, XLA compiles the 6-row ``wkv_b`` product into a
    fused loop and the 12-row one into a GEMM kernel, so the two differ in the last bit (2.4e-7),
    and the softmax, the ``"gemm"`` centroid and ``wo`` carry that to between 2.9e-6 and 7.6e-6 at
    the output, varying from process to process (A100, full float32 products, seven processes;
    ``logs/2026-11-16_prerelease-audit/a100-suite/``). At JAX's default precision the GEMM kernel
    runs in TF32 and the fused loop does not (difference 3.3e-3), which is why the test pins full
    precision. A wrong position row moves the output by about 1.
    """
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c)
    positions_BS = jnp.stack([jnp.arange(SEQ), jnp.array([4, 1, 7, 2, 9, 3])]).astype(jnp.int32)
    out = layer(x, c, causal=True, positions=positions_BS)
    atol = 1e-6 if jax.default_backend() == "cpu" else 5e-5
    for b in range(BATCH):
        out_row = layer(x[b : b + 1], c, causal=True, positions=positions_BS[b])
        np.testing.assert_allclose(np.asarray(out[b]), np.asarray(out_row[0]), atol=atol)
    # Non-vacuous: the shared default positions give row 1 a different output.
    assert float(jnp.max(jnp.abs(out[1] - layer(x, c, causal=True)[1]))) > 0.1


@pytest.mark.parametrize(("centroid_form", "atol"), [("variance", 1e-6), ("gemm", 2e-5)])
def test_jit_parity(centroid_form, atol):
    """Compiled and eager float32 forwards agree to rounding.

    The ``"gemm"`` centroid (the default) cancels, so it amplifies the rounding differences
    between the fused and the op-by-op graph: measured jit-vs-eager max difference 4.8e-6 here,
    7.6e-6 worst over 8 seeds, against 9.5e-7 for ``"variance"``
    (``logs/2026-09-30_helm-centroid/jit_parity_probe.out``).
    """
    c = 0.5
    layer = _make_layer(centroid_form=centroid_form)
    x = _make_points(jax.random.PRNGKey(0), c)
    segment_ids = jnp.array([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=jnp.int32)

    @nnx.jit
    def forward(model, x, segment_ids):
        return model(x, c, causal=True, segment_ids=segment_ids)

    np.testing.assert_allclose(
        np.asarray(forward(layer, x, segment_ids)), np.asarray(layer(x, c, causal=True, segment_ids=segment_ids)), atol=atol
    )


def test_gradients_finite():
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c)

    def loss_fn(model, x):
        return jnp.sum(model(x, c, causal=True)[..., 1:] ** 2)

    param_grads, x_grad = nnx.jit(nnx.grad(loss_fn, argnums=(0, 1)))(layer, x)
    leaves = jax.tree_util.tree_leaves_with_path(nnx.state(param_grads, nnx.Param))
    assert leaves
    for path, leaf in leaves:
        name = jax.tree_util.keystr(path)
        assert bool(jnp.all(jnp.isfinite(leaf))), name
        assert float(jnp.max(jnp.abs(leaf))) > 0.0, name
    assert bool(jnp.all(jnp.isfinite(x_grad)))
    assert float(jnp.max(jnp.abs(x_grad))) > 0.0


def test_bfloat16_input_runs():
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c).astype(jnp.bfloat16)
    out = layer(x, c, causal=True, segment_ids=jnp.zeros((BATCH, SEQ), dtype=jnp.int32))
    assert out.dtype == jnp.bfloat16
    assert out.shape == (BATCH, SEQ, DIM)
    assert bool(jnp.all(jnp.isfinite(out.astype(jnp.float32))))


def test_overfit_reduces_loss():
    c = 1.0
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), c)
    target = _make_points(jax.random.PRNGKey(1), c)
    optimizer = nnx.Optimizer(layer, optax.adam(1e-2), wrt=nnx.Param)

    def loss_fn(model):
        return jnp.mean((model(x, c, causal=True)[..., 1:] - target[..., 1:]) ** 2)

    @nnx.jit
    def step(model, optimizer):
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    initial = float(loss_fn(layer))
    for _ in range(60):
        step(layer, optimizer)
    final = float(loss_fn(layer))
    assert np.isfinite(final)
    assert final < 0.5 * initial


def _pinned_dot_precisions(layer, x, c):
    """`precision` params of the forward's dot_generals that carry one, in jaxpr (execution) order.

    The Q/K/V and output projections pass no `precision` (params None) and are skipped. The
    layer computes the two score einsums (step 5) before the centroid contractions (step 6), so
    the first two entries are the score einsums and the rest belong to `lorentz_midpoint`.
    """

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn
            for value in eqn.params.values():
                for sub in value if isinstance(value, (list, tuple)) else [value]:
                    inner = getattr(sub, "jaxpr", sub)
                    if hasattr(inner, "eqns"):
                        yield from walk(inner)

    jaxpr = jax.make_jaxpr(lambda points: layer(points, c, causal=True))(x).jaxpr
    return [
        e.params["precision"] for e in walk(jaxpr) if e.primitive.name == "dot_general" and e.params["precision"] is not None
    ]


_HIGHEST2 = (jax.lax.Precision.HIGHEST,) * 2
_DEFAULT2 = (jax.lax.Precision.DEFAULT,) * 2


# gemm form: two score einsums + the centroid GEMM and the sum_m w_m / t_m of its floor (1.7.0); variance
# form: two score einsums + the weighted sum and the weighted-variance sum of `lorentz_midpoint`.
@pytest.mark.parametrize(("centroid_form", "n_centroid"), [("gemm", 2), ("variance", 2)])
def test_score_precision_defaults_to_highest(centroid_form, n_centroid):
    c = 1.0
    layer = _make_layer(centroid_form=centroid_form)
    assert layer.score_precision == jax.lax.Precision.HIGHEST
    precisions = _pinned_dot_precisions(layer, _make_points(jax.random.key(0), c), c)
    assert len(precisions) == 2 + n_centroid
    assert all(p == _HIGHEST2 for p in precisions)


@pytest.mark.parametrize(("centroid_form", "n_centroid"), [("gemm", 2), ("variance", 2)])
def test_score_precision_reaches_only_the_score_einsums(centroid_form, n_centroid):
    c = 1.0
    layer = _make_layer(centroid_form=centroid_form, score_precision=jax.lax.Precision.DEFAULT)
    precisions = _pinned_dot_precisions(layer, _make_points(jax.random.key(0), c), c)
    assert len(precisions) == 2 + n_centroid
    assert precisions[:2] == [_DEFAULT2, _DEFAULT2]  # the score einsums come first in the jaxpr
    assert all(p == _HIGHEST2 for p in precisions[2:])  # the centroid contractions stay pinned


def test_score_precision_default_matches_highest_on_cpu():
    # CPU has no reduced-precision matmul path, so both settings are full float32 there.
    if jax.default_backend() != "cpu":
        pytest.skip("equality of DEFAULT and HIGHEST holds only on CPU")
    c = 1.0
    x = _make_points(jax.random.key(0), c)
    highest = _make_layer(seed=3)(x, c, causal=True)
    default = _make_layer(seed=3, score_precision=jax.lax.Precision.DEFAULT)(x, c, causal=True)
    np.testing.assert_allclose(np.asarray(default), np.asarray(highest), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# score_dtype: the two score einsums (and the time rebuild of q and k) in a wider dtype
# ---------------------------------------------------------------------------


def _qk_space(key, dtype, radius, spread=0.3, batch=BATCH, seq=SEQ):
    """Query and key spatial parts, (B, S, H, K), at scaled radius ~``radius`` (c = 1) along close directions."""
    k_dim = QK_NOPE + QK_ROPE - 1
    key_dir, key_q, key_k = jax.random.split(key, 3)
    base_K = jax.random.normal(key_dir, (k_dim,), dtype=jnp.float64)
    base_K = base_K / jnp.linalg.norm(base_K)

    def cloud(k):
        dirs = base_K + spread * jax.random.normal(k, (batch, seq, HEADS, k_dim), dtype=jnp.float64)
        dirs = dirs / jnp.linalg.norm(dirs, axis=-1, keepdims=True)
        return (math.sinh(radius) * dirs).astype(dtype)

    return cloud(key_q), cloud(key_k)


def _ref_scores(layer, query_space, key_space, c):
    """Float64 NumPy scores (2/c + 2<q, k>_L)/tau from the stored spatial parts, (B, H, S, T)."""
    q = np.asarray(query_space, dtype=np.float64)
    k = np.asarray(key_space, dtype=np.float64)
    q_time = np.sqrt(np.sum(q**2, -1) + 1.0 / c)  # (B, S, H)
    k_time = np.sqrt(np.sum(k**2, -1) + 1.0 / c)  # (B, T, H)
    inner = -np.einsum("bsh,bth->bhst", q_time, k_time) + np.einsum("bshk,bthk->bhst", q, k)
    tau = np.exp(np.float64(np.asarray(layer.log_tau[...], dtype=np.float32)))
    return (2.0 / c + 2.0 * inner) / tau


@pytest.mark.parametrize("radius", [2.0, 3.0])
def test_score_dtype_float32_removes_the_bfloat16_score_error(radius):
    """A bfloat16 forward's scores, formed in float32, match a float64 evaluation to float32 rounding.

    In bfloat16 the stored time coordinates and both einsum outputs are rounded to bfloat16 before
    ``-q_0 k_0 + <q_s, k_s>`` cancels, so the score is off by about ``2^-8 cosh(a)^2 / tau``.
    """
    c = 1.0
    query_space, key_space = _qk_space(jax.random.key(0), jnp.bfloat16, radius)
    ref = _ref_scores(_make_layer(), query_space, key_space, c)
    errors = {}
    for score_dtype in (None, jnp.float32):
        layer = _make_layer(score_dtype=score_dtype)
        scores = layer._attention_scores(query_space, key_space, c)
        assert scores.dtype == jnp.float32
        errors[score_dtype] = float(np.max(np.abs(np.asarray(scores, dtype=np.float64) - ref)))
    score_spread = float(np.max(ref) - np.min(ref))
    assert errors[jnp.float32] < 1e-5 * max(score_spread, 1.0), errors
    assert errors[None] > 100 * errors[jnp.float32], errors


def test_score_dtype_none_is_the_default_and_keeps_the_working_dtype():
    layer = _make_layer()
    assert layer.score_dtype is None
    query_space, key_space = _qk_space(jax.random.key(1), jnp.float32, 1.0)
    scores = layer._attention_scores(query_space, key_space, 1.0)
    assert scores.dtype == jnp.float32


def _score_einsum_operand_dtypes(layer, x, c):
    """Operand dtypes and precision of the two score einsums (the first two pinned dot_generals)."""

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn
            for value in eqn.params.values():
                for sub in value if isinstance(value, (list, tuple)) else [value]:
                    inner = getattr(sub, "jaxpr", sub)
                    if hasattr(inner, "eqns"):
                        yield from walk(inner)

    jaxpr = jax.make_jaxpr(lambda points: layer(points, c, causal=True))(x).jaxpr
    dots = [e for e in walk(jaxpr) if e.primitive.name == "dot_general" and e.params["precision"] is not None]
    return [(e.invars[0].aval.dtype, e.invars[1].aval.dtype, e.params["precision"]) for e in dots[:2]]


@pytest.mark.parametrize("score_precision", [jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT])
def test_score_dtype_sets_the_einsum_dtype_and_score_precision_its_precision(score_precision):
    """``score_dtype`` decides the dtype the two score einsums run in, ``score_precision`` their precision."""
    c = 1.0
    x = _make_points(jax.random.key(0), c).astype(jnp.bfloat16)
    layer = _make_layer(score_dtype=jnp.float32, score_precision=score_precision)
    expected = (jnp.float32, jnp.float32, (score_precision, score_precision))
    assert _score_einsum_operand_dtypes(layer, x, c) == [expected, expected]
    default = _make_layer(score_precision=score_precision)
    expected_bf16 = (jnp.bfloat16, jnp.bfloat16, (score_precision, score_precision))
    assert _score_einsum_operand_dtypes(default, x, c) == [expected_bf16, expected_bf16]


def test_score_dtype_float32_bfloat16_forward_stays_bfloat16_and_follows_the_float32_layer():
    """Only the scores widen: the output is bfloat16 and stays near the float32 layer on the same input."""
    c = 1.0
    x16 = _make_points(jax.random.key(2), c, scale=1.5).astype(jnp.bfloat16)
    ref = np.asarray(_make_layer()(x16.astype(jnp.float32), c, causal=True), dtype=np.float64)
    out = _make_layer(score_dtype=jnp.float32)(x16, c, causal=True)
    assert out.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(out.astype(jnp.float32))))
    # The projections still round to bfloat16, so compare per point relative to its norm.
    err_BS = np.linalg.norm(np.asarray(out, dtype=np.float64) - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    assert float(np.max(err_BS)) < 3e-2


def test_score_dtype_equal_to_the_working_dtype_changes_nothing():
    c = 0.7
    x = _make_points(jax.random.key(3), c)
    default = _make_layer(seed=4)(x, c, causal=True)
    same = _make_layer(seed=4, score_dtype=jnp.float32)(x, c, causal=True)
    assert jnp.array_equal(default, same)


def _latent_norm_dtypes(layer, x, c):
    """Dtypes the latent RMSNorm computes in during one forward (recorded at its promote_dtype hook)."""
    hook = layer.kv_norm.rms.promote_dtype
    seen = []

    def spy(args, /, **kwargs):
        out = hook(args, **kwargs)
        seen.append(jnp.dtype(out[0].dtype))
        return out

    layer.kv_norm.rms.promote_dtype = spy
    layer(x, c, causal=True)
    return seen


@pytest.mark.parametrize(
    ("param_dtype", "input_dtype"),
    [
        (jnp.bfloat16, jnp.bfloat16),
        (jnp.float32, jnp.bfloat16),
        (jnp.float64, jnp.bfloat16),
        (jnp.float64, jnp.float32),
        (jnp.float32, jnp.float32),
        (jnp.float32, jnp.float64),
    ],
)
def test_latent_rmsnorm_runs_in_the_dtype_of_earlier_releases(param_dtype, input_dtype):
    """The latent is normalized in the promotion of the input and scale dtypes, as Flax's RMSNorm did up to 1.5.2.

    Promoting to at least float32 instead changed every output and gradient of a pure bfloat16
    layer, and the kv_norm scale gradient of float64 parameters on a bfloat16 input.
    """
    c = 0.8
    layer = _make_layer(param_dtype)
    x = _make_points(jax.random.key(5), c).astype(input_dtype)
    assert _latent_norm_dtypes(layer, x, c) == [jnp.dtype(jnp.result_type(input_dtype, param_dtype))]


@pytest.mark.parametrize(
    ("score_dtype", "input_dtype"),
    [(jnp.bfloat16, jnp.float32), (jnp.float32, jnp.float64), (jnp.float16, jnp.bfloat16), (jnp.bfloat16, jnp.float64)],
)
def test_score_dtype_narrower_than_the_input_raises(score_dtype, input_dtype):
    """A score_dtype that would cast the queries and keys down (the cancelling path it exists to avoid) is rejected."""
    c = 1.0
    x = _make_points(jax.random.key(6), c).astype(input_dtype)
    layer = _make_layer(score_dtype=score_dtype)
    with pytest.raises(ValueError, match="score_dtype"):
        layer(x, c, causal=True)


# ---------------------------------------------------------------------------
# 2.0 signatures: required arguments
# ---------------------------------------------------------------------------

_MLA_REQUIRED = {
    "dim": DIM,
    "num_heads": HEADS,
    "kv_lora_rank": KV_RANK,
    "qk_nope_head_dim": QK_NOPE,
    "qk_rope_head_dim": QK_ROPE,
    "v_head_dim": V_HEAD,
}


@pytest.mark.parametrize("missing", [*_MLA_REQUIRED, "rngs"])
def test_mla_constructor_without_required_argument_raises_type_error(missing):
    kwargs = {**_MLA_REQUIRED, "rngs": nnx.Rngs(0)}
    del kwargs[missing]
    with pytest.raises(TypeError, match=missing):
        HyperboloidMLA(**kwargs)


def test_mla_call_needs_c_and_causal():
    layer = _make_layer()
    x = _make_points(jax.random.PRNGKey(0), 1.0)
    with pytest.raises(TypeError, match="'c'"):
        layer(x, causal=True)
    with pytest.raises(TypeError, match="causal"):
        layer(x, 1.0)
    with pytest.raises(TypeError):
        HyperboloidMLA(*_MLA_REQUIRED.values(), rngs=nnx.Rngs(0))  # keyword-only
