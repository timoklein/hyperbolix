"""Tests for hyperbolic attention layers and supporting utilities."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn import (
    HyperboloidFHCNNMLR,
    HyperboloidFullAttention,
    HyperboloidLinearAttention,
    HyperboloidSoftmaxAttention,
    focus_transform,
    hyperboloid_midpoint,
    hyperboloid_residual,
    spatial_to_hyperboloid,
)
from hyperbolix.nn._helpers import init_dtype

hyperboloid = Hyperboloid()
# Separate float64 instance for the naive-reference oracles: ``proj`` casts to the
# manifold's dtype, and a float32 input would make the layers run their matmuls in
# float32 while the NumPy reference runs in float64 (~1e-8 disagreement).
hyperboloid_f64 = Hyperboloid(dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Helper: create batch of hyperboloid points with shape (B, N, A)
# ---------------------------------------------------------------------------


def _make_hyp_points(key, batch, seq_len, ambient_dim, c):
    """Create (B, N, A) hyperboloid points."""
    raw = jax.random.normal(key, (batch, seq_len, ambient_dim)) * 0.3
    proj_fn = jax.vmap(jax.vmap(hyperboloid.proj, in_axes=(0, None)), in_axes=(0, None))
    return proj_fn(raw, c)


# ===================================================================
# spatial_to_hyperboloid tests
# ===================================================================


def test_spatial_to_hyperboloid_manifold_constraint():
    """Output satisfies <x,x>_L = -1/c_out."""
    c_out = 2.0
    spatial = jax.random.normal(jax.random.PRNGKey(0), (8, 5))
    out = spatial_to_hyperboloid(spatial, 1.0, c_out=c_out)
    for i in range(8):
        assert hyperboloid.is_in_manifold(out[i], c_out, atol=1e-5)


# NOTE: a former ``spatial_to_hyperboloid == hrc`` equivalence test was removed as
# vacuous -- ``hrc(x, f, c_in, c_out)`` is literally
# ``spatial_to_hyperboloid(f(x[..., 1:]), c_in, c_out)``, so it compared the function
# to itself through one extra call frame.


def test_spatial_to_hyperboloid_zero_spatial():
    """Zero spatial → origin [1/sqrt(c_out), 0, …, 0]."""
    c_out = 2.0
    spatial = jnp.zeros(5)
    out = spatial_to_hyperboloid(spatial, 1.0, c_out=c_out)
    expected = jnp.concatenate([jnp.array([1.0 / jnp.sqrt(c_out)]), jnp.zeros(5)])
    assert jnp.allclose(out, expected, atol=1e-6)


def test_spatial_to_hyperboloid_gradients_finite():
    spatial = jax.random.normal(jax.random.PRNGKey(1), (4, 5))

    def loss_fn(s):
        return jnp.sum(spatial_to_hyperboloid(s, 1.0, c_out=2.0) ** 2)

    grads = jax.grad(loss_fn)(spatial)
    assert jnp.all(jnp.isfinite(grads))


# ===================================================================
# lorentz_midpoint tests
# ===================================================================


def test_lorentz_midpoint_on_manifold():
    """Output on manifold for uniform weights."""
    c = 1.0
    key = jax.random.PRNGKey(2)
    M, A = 6, 5
    raw = jax.random.normal(key, (M, A)) * 0.3
    points = jax.vmap(hyperboloid.proj, in_axes=(0, None))(raw, c)  # (M, A)

    # uniform weights: (1, M)
    weights = jnp.ones((1, M)) / M
    mid = hyperboloid_midpoint(points, weights, c)  # (1, A)
    assert hyperboloid.is_in_manifold(mid[0], c, atol=1e-5)


def test_lorentz_midpoint_identical_points():
    """Uniform weights over identical points → same point."""
    c = 1.0
    point = hyperboloid.proj(jnp.array([1.5, 0.3, -0.1, 0.2]), c)
    points = jnp.tile(point[None, :], (5, 1))  # (5, A)
    weights = jnp.ones((1, 5)) / 5
    mid = hyperboloid_midpoint(points, weights, c)  # (1, A)
    assert jnp.allclose(mid[0], point, atol=1e-5)


def test_lorentz_midpoint_matches_lorentz_residual():
    """Matches lorentz_residual for 2-point case with w_y=1."""
    c = 1.0
    key1, key2 = jax.random.split(jax.random.PRNGKey(3))
    x = hyperboloid.proj(jax.random.normal(key1, (4,)) * 0.3, c)
    y = hyperboloid.proj(jax.random.normal(key2, (4,)) * 0.3, c)

    # lorentz_residual: ave = x + w_y * y, normalised
    ref = hyperboloid_residual(x, y, c, w_y=1.0)

    # lorentz_midpoint with weights [1, 1]
    points = jnp.stack([x, y], axis=0)  # (2, A)
    weights = jnp.array([[1.0, 1.0]])  # (1, 2)
    mid = hyperboloid_midpoint(points, weights, c)  # (1, A)

    assert jnp.allclose(mid[0], ref, atol=1e-5)


def test_lorentz_midpoint_gradients_finite():
    c = 1.0
    key = jax.random.PRNGKey(4)
    raw = jax.random.normal(key, (4, 5)) * 0.3
    points = jax.vmap(hyperboloid.proj, in_axes=(0, None))(raw, c)
    weights = jnp.ones((2, 4)) / 4

    def loss_fn(pts):
        return jnp.sum(hyperboloid_midpoint(pts, weights, c) ** 2)

    grads = jax.grad(loss_fn)(points)
    assert jnp.all(jnp.isfinite(grads))


# ===================================================================
# focus_transform tests
# ===================================================================


def test_focus_all_non_negative():
    """All outputs non-negative (ReLU ensures this)."""
    x = jax.random.normal(jax.random.PRNGKey(5), (8, 16))
    out = focus_transform(x, temperature=jnp.array(1.0), power=2.0)
    assert jnp.all(out >= 0)


def test_focus_norm_preserved():
    """||phi(x)|| ≈ ||relu(x) / |t|||, and the jitted transform matches the eager one."""
    x = jax.random.normal(jax.random.PRNGKey(6), (8, 16))
    t = jnp.array(1.0)
    eps = 1e-7
    out = focus_transform(x, temperature=t, power=2.0, eps=eps)

    e_tilde = (jax.nn.relu(x) + eps) / (jnp.abs(t) + eps)
    expected_norm = jnp.sqrt(jnp.sum(e_tilde**2, axis=-1) + eps)
    actual_norm = jnp.sqrt(jnp.sum(out**2, axis=-1) + eps)

    assert jnp.allclose(actual_norm, expected_norm, atol=1e-5)

    out_jit = jax.jit(lambda a, b: focus_transform(a, temperature=b, power=2.0, eps=eps))(x, t)
    assert jnp.allclose(out_jit, out, atol=1e-12)


def _hypformer_fp_D(x_TD: np.ndarray, power: float, eps: float) -> np.ndarray:
    """Hypformer's ``fp`` on ``s = (relu(x) + eps) / (1 + eps)``, in float64 NumPy: plain norms, no floor."""
    s_TD = (np.maximum(np.asarray(x_TD, np.float64), 0.0) + eps) / (1.0 + eps)
    sp_TD = s_TD**power
    return np.linalg.norm(s_TD, axis=-1, keepdims=True) / np.linalg.norm(sp_TD, axis=-1, keepdims=True) * sp_TD


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("eps", [1e-7, 1e-6])
@pytest.mark.parametrize("power", [1.0, 2.0, 3.0])
def test_focus_matches_hypformer_fp_from_tiny_to_huge_tokens(power, eps, dtype):
    """``focus_transform`` equals Hypformer's ``fp`` (plain norms) for tokens whose ReLU part has norm 1e-3 to 1e10,
    and for a token with no positive feature; its gradient is finite. Fails with ``sqrt(sum(.**2) + eps)`` norms at
    power 2 and 3, which shrink a token below norm 0.1 (at norm 1e-3 and power 3 by a factor of about 1e-6), and with
    an unscaled sum at norm 1e10, where the sum of sixth powers overflows float32."""
    D = 16
    g_TD = np.random.default_rng(0).standard_normal((8, D))
    norms_T1 = np.array([1e-3, 1e-2, 3e-2, 0.1, 1.0, 1e3, 1e10])[:, None]
    x_TD = np.concatenate(
        [g_TD[:7] / np.linalg.norm(np.maximum(g_TD[:7], 0.0), axis=-1, keepdims=True) * norms_T1, -np.ones((1, D))]
    )  # the last token has no positive feature
    x = jnp.asarray(x_TD, dtype)
    out_TD = np.asarray(focus_transform(x, temperature=jnp.asarray(1.0, dtype), power=power, eps=eps), np.float64)
    ref_TD = _hypformer_fp_D(np.asarray(x, np.float64), power, eps)
    rel_T = np.linalg.norm(out_TD - ref_TD, axis=-1) / np.linalg.norm(ref_TD, axis=-1)
    assert np.all(rel_T <= (1e-5 if dtype == jnp.float32 else 1e-12)), rel_T

    grad = jax.grad(lambda xx: jnp.sum(focus_transform(xx, temperature=jnp.asarray(1.0, dtype), power=power, eps=eps)))
    assert bool(jnp.all(jnp.isfinite(grad(x))))


@pytest.mark.parametrize("power", [3.0, 6.0])
def test_focus_token_without_positive_feature_is_finite(power):
    """A float32 token with no positive feature at the default ``eps = 1e-7``: ``s^6`` is ``1e-42``, below the smallest
    normal number, and an unfloored ratio of norms is ``0/0``. The value and the gradient stay finite."""
    x = -jnp.ones((2, 16), jnp.float32)
    fn = lambda xx: focus_transform(xx, temperature=jnp.asarray(1.0), power=power)  # noqa: E731
    assert bool(jnp.all(jnp.isfinite(fn(x))))
    assert bool(jnp.all(jnp.isfinite(jax.grad(lambda xx: jnp.sum(fn(xx)))(x))))


def test_focus_higher_power_concentrates():
    """Higher p concentrates mass (entropy decreases)."""
    x = jax.random.normal(jax.random.PRNGKey(7), (16,))
    t = jnp.array(1.0)
    out_low = focus_transform(x, temperature=t, power=1.5)
    out_high = focus_transform(x, temperature=t, power=4.0)

    # Normalise to distributions
    def entropy(v):
        p = v / (v.sum() + 1e-10)
        p = jnp.clip(p, 1e-10, 1.0)
        return -jnp.sum(p * jnp.log(p))

    assert entropy(out_high) < entropy(out_low)


@pytest.mark.parametrize(
    ("x_dtype", "t_dtype"),
    [(jnp.bfloat16, jnp.float32), (jnp.float16, jnp.float32), (jnp.float32, jnp.float64)],
    ids=["bf16-x-f32-t", "f16-x-f32-t", "f32-x-f64-t"],
)
def test_focus_output_has_the_input_dtype(x_dtype, t_dtype):
    """The result has ``x``'s dtype whatever the temperature array's dtype (1.7 promoted a bfloat16 ``x``
    with a float32 temperature to float32), and equals the call with the temperature already in that dtype."""
    x = jax.random.normal(jax.random.PRNGKey(9), (4, 8)).astype(x_dtype)
    out = focus_transform(x, temperature=jnp.asarray(0.8, dtype=t_dtype), power=2.0)
    assert out.dtype == x_dtype
    same = focus_transform(x, temperature=jnp.asarray(0.8, dtype=init_dtype(x_dtype)), power=2.0)
    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(same, np.float32))


def test_focus_temperature_gradient_finite():
    """The ``temperature`` argument of the public primitive receives a finite gradient."""
    x = jax.random.normal(jax.random.PRNGKey(8), (4, 8))
    t = jnp.array(1.0)

    def fn(x_in, temp):
        return jnp.sum(focus_transform(x_in, temperature=temp, power=2.0) ** 2)

    assert jnp.isfinite(fn(x, t))
    assert jnp.isfinite(jax.grad(fn, argnums=1)(x, t))


# ===================================================================
# Attention class tests — shared parametrisation
# ===================================================================

ATTN_CLASSES = [HyperboloidLinearAttention, HyperboloidSoftmaxAttention, HyperboloidFullAttention]
CURVATURE_COMBOS = [(1.0, 1.0, 1.0), (1.0, 2.0, 1.0), (0.5, 1.0, 2.0)]
# HyperboloidFullAttention once per centroid form, the other classes once (centroid_form=None).
ATTN_VARIANTS = [
    pytest.param(HyperboloidLinearAttention, None, id="HyperboloidLinearAttention"),
    pytest.param(HyperboloidSoftmaxAttention, None, id="HyperboloidSoftmaxAttention"),
    pytest.param(HyperboloidFullAttention, "gemm", id="HyperboloidFullAttention-gemm"),
    pytest.param(HyperboloidFullAttention, "variance", id="HyperboloidFullAttention-variance"),
]


def _make_attn(cls, in_features, out_features, num_heads, rngs, centroid_form=None):
    """Instantiate attention module with correct kwargs per class."""
    if cls is HyperboloidLinearAttention:
        return cls(in_dim=in_features, out_dim=out_features + 1, num_heads=num_heads, power=2.0, rngs=rngs)
    if centroid_form is not None:
        return cls(in_dim=in_features, out_dim=out_features + 1, num_heads=num_heads, centroid_form=centroid_form, rngs=rngs)
    return cls(in_dim=in_features, out_dim=out_features + 1, num_heads=num_heads, rngs=rngs)


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_attn_output_shape_and_jit(cls):
    """Output shape is (B, N, out_features + 1) and the jitted forward matches eager."""
    B, N, A_in, D_out = 2, 4, 6, 8
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=1, rngs=rngs)
    x = _make_hyp_points(jax.random.PRNGKey(10), B, N, A_in, c=1.0)

    # Full float32 for both passes: the layer weight GEMMs follow JAX's matmul precision, and
    # TF32's run-to-run rounding between the eager and jitted lowerings exceeds the 1e-5
    # tolerance below on an Ampere/Hopper card. The values are not wrong; this test is about
    # eager-vs-jit agreement of the algebra, not about TF32 reproducibility. The context manager
    # is jit-cache aware, so it covers the traced call too.
    with jax.default_matmul_precision("highest"):
        y = model(x, 1.0, causal=False, c_attn=1.0, c_out=1.0)
        assert y.shape == (B, N, D_out + 1)
        assert jnp.all(jnp.isfinite(y))

        @nnx.jit
        def forward(m, inp):
            return m(inp, 1.0, causal=False, c_attn=1.0, c_out=1.0)

        y_jit = forward(model, x)
    # XLA fusion reorders f32 arithmetic by ~1e-7 on O(1) values; 1e-12 is only valid in f64.
    tol = 1e-5 if y_jit.dtype == jnp.float32 else 1e-12
    assert jnp.allclose(y_jit, y, rtol=tol, atol=tol)


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("c_in,c_attn,c_out", CURVATURE_COMBOS)
def test_attn_manifold_constraint(cls, c_in, c_attn, c_out):
    """All outputs on hyperboloid with c_out."""
    B, N, A_in, D_out = 2, 4, 6, 5
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=1, rngs=rngs)
    x = _make_hyp_points(jax.random.PRNGKey(11), B, N, A_in, c=c_in)
    y = model(x, c_in, causal=False, c_attn=c_attn, c_out=c_out)
    for b in range(B):
        for n in range(N):
            assert hyperboloid.is_in_manifold(y[b, n], c_out, atol=1e-4)


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_attn_unset_curvatures_follow_c_in(cls):
    # Regression: c_attn and c_out defaulted to 1.0, so a caller passing only c_in=0.1 got attention
    # and output on the c = 1 sheet without an error.
    B, N, A_in, D_out, c = 2, 4, 6, 5, 0.1
    model = _make_attn(cls, A_in, D_out, num_heads=2, rngs=nnx.Rngs(0))
    x = _make_hyp_points(jax.random.PRNGKey(12), B, N, A_in, c=c)
    y_only_c_in = model(x, c, causal=False)
    y_all = model(x, c, causal=False, c_attn=c, c_out=c)
    np.testing.assert_array_equal(np.asarray(y_only_c_in), np.asarray(y_all))
    sheet = -(y_only_c_in[..., 0] ** 2) + jnp.sum(y_only_c_in[..., 1:] ** 2, axis=-1)  # <y, y>_L = -1/c
    np.testing.assert_allclose(np.asarray(sheet), -1.0 / c, rtol=1e-4)
    # An explicit c_out still places the output on its own sheet.
    y_c1 = model(x, c, causal=False, c_out=1.0)
    sheet_c1 = -(y_c1[..., 0] ** 2) + jnp.sum(y_c1[..., 1:] ** 2, axis=-1)
    np.testing.assert_allclose(np.asarray(sheet_c1), -1.0, rtol=1e-4)


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_attn_gradient_finite(cls):
    """Gradient finite for all parameters."""
    B, N, A_in, D_out = 2, 4, 6, 5
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=1, rngs=rngs)
    x = _make_hyp_points(jax.random.PRNGKey(12), B, N, A_in, c=1.0)

    def loss_fn(m):
        return jnp.sum(m(x, 1.0, causal=False, c_attn=1.0, c_out=1.0) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    assert jnp.isfinite(loss)

    leaves = jax.tree.leaves(nnx.state(grads, nnx.Param))
    for leaf in leaves:
        assert jnp.all(jnp.isfinite(leaf))


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_attn_single_token(cls):
    """Single token edge case (N=1)."""
    B, N, A_in, D_out = 2, 1, 6, 5
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=1, rngs=rngs)
    x = _make_hyp_points(jax.random.PRNGKey(14), B, N, A_in, c=1.0)
    y = model(x, 1.0, causal=False, c_attn=1.0, c_out=1.0)
    assert y.shape == (B, 1, D_out + 1)
    for b in range(B):
        assert hyperboloid.is_in_manifold(y[b, 0], 1.0, atol=1e-4)


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("num_heads", [2, 4])
def test_attn_multi_head(cls, num_heads):
    """Multi-head produces valid output."""
    B, N, A_in, D_out = 2, 4, 6, 5
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=num_heads, rngs=rngs)
    x = _make_hyp_points(jax.random.PRNGKey(15), B, N, A_in, c=1.0)
    y = model(x, 1.0, causal=False, c_attn=1.0, c_out=1.0)
    assert y.shape == (B, N, D_out + 1)
    for b in range(B):
        for n in range(N):
            assert hyperboloid.is_in_manifold(y[b, n], 1.0, atol=1e-4)


def test_attn_mechanisms_differ():
    """Linear != softmax != full outputs (different mechanisms)."""
    B, N, A_in, D_out = 2, 4, 6, 5
    rngs = nnx.Rngs(0)
    x = _make_hyp_points(jax.random.PRNGKey(16), B, N, A_in, c=1.0)

    linear = HyperboloidLinearAttention(in_dim=A_in, out_dim=D_out + 1, rngs=rngs, power=2.0, num_heads=1)
    softmax = HyperboloidSoftmaxAttention(in_dim=A_in, out_dim=D_out + 1, rngs=rngs, num_heads=1)
    full = HyperboloidFullAttention(in_dim=A_in, out_dim=D_out + 1, rngs=rngs, num_heads=1)

    y_lin = linear(x, 1.0, causal=False)
    y_sm = softmax(x, 1.0, causal=False)
    y_full = full(x, 1.0, causal=False)

    assert not jnp.allclose(y_lin, y_sm, atol=1e-4)
    assert not jnp.allclose(y_lin, y_full, atol=1e-4)
    assert not jnp.allclose(y_sm, y_full, atol=1e-4)


# ===================================================================
# Naive-reference oracles — pin the query/key/value roles
#
# Every other test in this file (shape, manifold constraint, causality,
# gradients, even the overfit runs) passes unchanged when the q/k/v roles are
# permuted inside ``_attend``: the permuted layer is still a well-formed,
# trainable attention mechanism. These reference transcriptions are built
# straight from the layer's raw parameter arrays -- they never call the layer's
# own projection or attention code -- so they fix which projection plays which
# role in the einsum.
# ===================================================================


def _ref_htc(x_NA, kernel, bias, c_in, c_out):
    """NumPy transcription of HyperboloidHTCLinear: spatial = sqrt(c_in/c_out) * (x @ K + b), time from constraint."""
    s = np.sqrt(c_in / c_out) * (x_NA @ np.asarray(kernel, np.float64) + np.asarray(bias, np.float64))
    t = np.sqrt((s**2).sum(-1, keepdims=True) + 1.0 / c_out)
    return np.concatenate([t, s], axis=-1)


def _ref_dense(x, layer):
    """NumPy transcription of an nnx.Linear."""
    return x @ np.asarray(layer.kernel[...], np.float64) + np.asarray(layer.bias[...], np.float64)


def _ref_spatial_to_hyperboloid(spatial, c_in, c_out, eps):
    s = np.sqrt(c_in / c_out) * spatial
    t = np.sqrt(np.maximum((s**2).sum(-1, keepdims=True) + 1.0 / c_out, eps))
    return np.concatenate([t, s], axis=-1)


def _ref_softmax(scores):
    e = np.exp(scores - scores.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _ref_project_qkv(model, x_BNA, c_in, c_attn):
    """Per-head q/k/v from the raw HyperboloidHTCLinear parameters (independent of ``_project_qkv``)."""
    x = np.asarray(x_BNA, np.float64)
    per_role = []
    for projections in (model.query_projections, model.key_projections, model.value_projections):
        per_role.append(
            np.stack(
                [_ref_htc(x, p.kernel[...], p.bias[...], c_in, c_attn) for p in projections],
                axis=2,  # (B, N, H, A)
            )
        )
    return per_role


def _ref_lorentz_midpoint(points_MA, weights_NM, c, eps):
    h = np.einsum("...nm,...ma->...na", weights_NM, points_MA)
    mink = -(h[..., 0:1] ** 2) + (h[..., 1:] ** 2).sum(-1, keepdims=True)
    return h / np.sqrt(np.maximum(c * np.abs(mink), eps))


def _ref_softmax_attention(model, x_BNA, c_in, c_attn, c_out):
    q, k, v = _ref_project_qkv(model, x_BNA, c_in, c_attn)
    qs, ks, vs = q[..., 1:], k[..., 1:], v[..., 1:]
    scores = np.einsum("bnhd,bmhd->bnhm", qs, ks) / np.sqrt(float(qs.shape[-1]))
    out = np.einsum("bnhm,bmhd->bnhd", _ref_softmax(scores), vs)
    out = out + _ref_dense(vs, model.residual_proj)
    return _ref_spatial_to_hyperboloid(out.mean(axis=2), c_attn, c_out, model.eps)


def _ref_full_attention(model, x_BNA, c_in, c_attn, c_out):
    q, k, v = _ref_project_qkv(model, x_BNA, c_in, c_attn)
    eps = model.eps
    inner = -np.einsum("bnh,bmh->bnhm", q[..., 0], k[..., 0]) + np.einsum("bnhd,bmhd->bnhm", q[..., 1:], k[..., 1:])
    tau = float(np.exp(np.asarray(model.log_tau[...], np.float64)))
    scores = (2.0 / c_attn + 2.0 * inner) / tau
    weights = _ref_softmax(scores)

    mid = np.transpose(
        _ref_lorentz_midpoint(np.transpose(v, (0, 2, 1, 3)), np.transpose(weights, (0, 2, 1, 3)), c_attn, eps),
        (0, 2, 1, 3),
    )  # (B, N, H, A)
    B, N, H, _A = mid.shape
    averaged = _ref_lorentz_midpoint(mid, np.ones((B, N, 1, H)) / H, c_attn, eps).squeeze(2)
    return _ref_spatial_to_hyperboloid(averaged[..., 1:], c_attn, c_out, eps)


def _ref_linear_attention(model, x_BNA, c_in, c_attn, c_out, temperature=1.0, den_eps=0.0):
    """``temperature`` is the focus temperature the layer used to learn (init 1.0); the layer now fixes it at 1.

    ``den_eps`` is the additive ``+ eps`` the layer used to put on the kernel-ratio denominator
    (``model.eps``); the layer now divides by the denominator itself.
    """
    q, k, v = _ref_project_qkv(model, x_BNA, c_in, c_attn)
    return _ref_linear_attend(model, q, k, v, c_attn, c_out, temperature=temperature, den_eps=den_eps)


def _ref_linear_attend(model, q, k, v, c_attn, c_out, temperature=1.0, den_eps=0.0):
    """Bidirectional linear attention from per-head ``(B, N, H, A)`` q/k/v (see ``_ref_linear_attention``)."""
    q, k, v = (np.asarray(a, np.float64) for a in (q, k, v))
    eps = model.eps
    temp = jnp.asarray(temperature, jnp.float64)
    # focus_transform is a separately-tested public primitive; the roles (applied to
    # query and key, never to value) are what this oracle pins.
    fq = np.asarray(focus_transform(jnp.asarray(q[..., 1:]), temperature=temp, power=model.power, eps=eps), np.float64)
    fk = np.asarray(focus_transform(jnp.asarray(k[..., 1:]), temperature=temp, power=model.power, eps=eps), np.float64)
    vs = v[..., 1:]

    kv = np.einsum("bnhd,bnhe->bhde", fk, vs)
    num = np.einsum("bnhd,bhde->bnhe", fq, kv)
    den = np.einsum("bnhd,bhd->bnh", fq, fk.sum(axis=1))[..., None]
    out = num / (den + den_eps) + _ref_dense(vs, model.residual_proj)
    return _ref_spatial_to_hyperboloid(out.mean(axis=2), c_attn, c_out, eps)


def _ref_causal_linear_attention(model, x_BNA, c_in, c_attn, c_out, temperature=1.0, den_eps=0.0):
    """Naive O(N²) masked transcription of causal linear attention.

    The layer evaluates the causal case as a prefix scan (Katharopoulos et al. 2020):
    ``S_n = Σ_{m≤n} φ(k_m)·v_mᵀ``, ``z_n = Σ_{m≤n} φ(k_m)``, ``out_n = φ(q_n)S_n / (φ(q_n)·z_n)``.
    Undoing the associativity reordering gives the quadratic form written here,
    ``out_n = Σ_{m≤n} ⟨φ(q_n), φ(k_m)⟩·v_m / Σ_{m≤n} ⟨φ(q_n), φ(k_m)⟩``, built from a
    lower-triangular mask and two plain einsums — the scan is never called. ``temperature`` is
    the focus temperature the layer used to learn (init 1.0); the layer now fixes it at 1.
    ``den_eps`` is the additive ``+ eps`` the layer used to put on the denominator (``model.eps``).
    """
    q, k, v = _ref_project_qkv(model, x_BNA, c_in, c_attn)
    return _ref_causal_linear_attend(model, q, k, v, c_attn, c_out, temperature=temperature, den_eps=den_eps)


def _ref_causal_linear_attend(model, q, k, v, c_attn, c_out, temperature=1.0, den_eps=0.0):
    """Causal linear attention from per-head ``(B, N, H, A)`` q/k/v (see ``_ref_causal_linear_attention``)."""
    q, k, v = (np.asarray(a, np.float64) for a in (q, k, v))
    eps = model.eps
    temp = jnp.asarray(temperature, jnp.float64)
    fq = np.asarray(focus_transform(jnp.asarray(q[..., 1:]), temperature=temp, power=model.power, eps=eps), np.float64)
    fk = np.asarray(focus_transform(jnp.asarray(k[..., 1:]), temperature=temp, power=model.power, eps=eps), np.float64)
    vs = v[..., 1:]

    seq_len = fq.shape[1]
    mask_NM = np.tril(np.ones((seq_len, seq_len)))
    scores_BNHM = np.einsum("bnhd,bmhd->bnhm", fq, fk) * mask_NM[None, :, None, :]
    num_BNHD = np.einsum("bnhm,bmhe->bnhe", scores_BNHM, vs)
    den_BNH1 = scores_BNHM.sum(-1)[..., None]
    out = num_BNHD / (den_BNH1 + den_eps) + _ref_dense(vs, model.residual_proj)
    return _ref_spatial_to_hyperboloid(out.mean(axis=2), c_attn, c_out, eps)


_ATTN_REFERENCES = {
    HyperboloidSoftmaxAttention: _ref_softmax_attention,
    HyperboloidFullAttention: _ref_full_attention,
    HyperboloidLinearAttention: _ref_linear_attention,
}


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("c_in,c_attn,c_out", [(1.0, 1.0, 1.0), (1.0, 2.0, 0.5)])
def test_attn_matches_naive_reference(cls, c_in, c_attn, c_out):
    """Each variant reproduces its naive float64 einsum reference on a small sequence."""
    B, N, A_in, D_out, H = 2, 3, 5, 4, 2
    kwargs = {"num_heads": H, "rngs": nnx.Rngs(0), "param_dtype": jnp.float64}
    if cls is HyperboloidLinearAttention:
        kwargs["power"] = 2.0
    model = cls(in_dim=A_in, out_dim=D_out + 1, **kwargs)

    raw = jax.random.normal(jax.random.PRNGKey(10), (B, N, A_in), dtype=jnp.float64) * 0.3
    x = jax.vmap(jax.vmap(hyperboloid_f64.proj, in_axes=(0, None)), in_axes=(0, None))(raw, c_in)

    got = model(x, c_in, causal=False, c_attn=c_attn, c_out=c_out)
    expected = _ATTN_REFERENCES[cls](model, x, c_in, c_attn, c_out)

    assert got.shape == expected.shape
    assert jnp.allclose(got, expected, atol=1e-12)


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_attn_reference_is_role_sensitive(cls):
    """The reference discriminates q/k/v: permuting the projections changes its output.

    Without this the oracle above could hold vacuously for a role-symmetric formula.
    """
    B, N, A_in, D_out, H = 2, 3, 5, 4, 2
    c = 1.0
    kwargs = {"num_heads": H, "rngs": nnx.Rngs(0), "param_dtype": jnp.float64}
    if cls is HyperboloidLinearAttention:
        kwargs["power"] = 2.0
    model = cls(in_dim=A_in, out_dim=D_out + 1, **kwargs)

    raw = jax.random.normal(jax.random.PRNGKey(11), (B, N, A_in), dtype=jnp.float64) * 0.3
    x = jax.vmap(jax.vmap(hyperboloid_f64.proj, in_axes=(0, None)), in_axes=(0, None))(raw, c)

    baseline = _ATTN_REFERENCES[cls](model, x, c, c, c)

    # Swap the query and value projection weights on the module, then re-evaluate the
    # reference: a role-blind formula would return the same numbers.
    for h in range(H):
        q_proj, v_proj = model.query_projections[h], model.value_projections[h]
        q_kernel, q_bias = q_proj.kernel[...], q_proj.bias[...]
        q_proj.kernel[...], q_proj.bias[...] = v_proj.kernel[...], v_proj.bias[...]
        v_proj.kernel[...], v_proj.bias[...] = q_kernel, q_bias

    swapped = _ATTN_REFERENCES[cls](model, x, c, c, c)
    assert not jnp.allclose(baseline, swapped, atol=1e-6)


# ===================================================================
# Overfit / memorisation tests — proves the full pipeline trains
# ===================================================================


class _AttentionClassifier(nnx.Module):
    """Tiny model: attention → pool → classify. For overfit tests only."""

    def __init__(self, attn, ambient_out, num_classes, *, rngs, causal=False):
        self.attn = attn
        self.causal = causal
        self.head = HyperboloidFHCNNMLR(
            in_dim=ambient_out, out_dim=num_classes, rngs=rngs, input_space="manifold", dtype=hyperboloid.dtype
        )

    def __call__(self, x_BNA, c=1.0):
        attended_BNA = self.attn(x_BNA, c, causal=self.causal, c_attn=c, c_out=c)  # (B, N, A)
        # Pool: mean spatial across sequence, reconstruct time
        pooled_spatial_BD = attended_BNA[..., 1:].mean(axis=1)  # (B, D)
        pooled_BA = spatial_to_hyperboloid(pooled_spatial_BD, c, c_out=c)  # (B, A)
        return self.head(pooled_BA, c)  # (B, num_classes)


def _run_overfit(attn_cls, num_steps=300, learning_rate=3e-3, causal=False, centroid_form=None):
    """Train a tiny attention classifier to memorise 16 random examples.

    Returns (initial_loss, final_loss).
    """
    # Fixed tiny dataset: 16 sequences, 4 tokens, ambient_dim=6, 3 classes
    B, N, A_in, D_out, num_classes = 16, 4, 6, 8, 3
    c = 1.0
    rngs = nnx.Rngs(42)

    x_BNA = _make_hyp_points(jax.random.PRNGKey(99), B, N, A_in, c)
    labels_B = jax.random.randint(jax.random.PRNGKey(100), (B,), 0, num_classes)

    attn = _make_attn(attn_cls, A_in, D_out, num_heads=2, rngs=rngs, centroid_form=centroid_form)
    model = _AttentionClassifier(attn, D_out + 1, num_classes, rngs=rngs, causal=causal)
    optimizer = nnx.Optimizer(model, optax.adam(learning_rate), wrt=nnx.Param)

    @nnx.jit
    def train_step(model, optimizer, x, y):
        def loss_fn(m):
            logits_BC = m(x, c)
            return optax.softmax_cross_entropy_with_integer_labels(logits_BC, y).mean()

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    initial_loss = None
    final_loss = None
    for step in range(num_steps):
        loss = train_step(model, optimizer, x_BNA, labels_B)
        if step == 0:
            initial_loss = float(loss)
        if step == num_steps - 1:
            final_loss = float(loss)

    return initial_loss, final_loss


@pytest.mark.parametrize(("cls", "centroid_form"), ATTN_VARIANTS)
def test_attn_overfit(cls, centroid_form):
    """Each attention variant can memorise a tiny dataset (loss drops >50%)."""
    initial_loss, final_loss = _run_overfit(cls, centroid_form=centroid_form)
    assert final_loss < initial_loss * 0.5, f"Loss did not drop enough: {initial_loss:.4f} → {final_loss:.4f}"


# ===================================================================
# Causal masking tests
# ===================================================================


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_causal_no_future_leakage(cls):
    """Output at position n must not change when tokens at positions m > n are modified."""
    B, N, A_in, D_out = 2, 6, 6, 5
    c = 1.0
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=2, rngs=rngs)

    key1, key2 = jax.random.split(jax.random.PRNGKey(20))
    x_orig = _make_hyp_points(key1, B, N, A_in, c)
    x_modified = _make_hyp_points(key2, B, N, A_in, c)

    # Replace tokens at positions 3..N-1 with different values
    x_future_changed = x_orig.at[:, 3:, :].set(x_modified[:, 3:, :])

    y_orig = model(x_orig, c, causal=True, c_attn=c, c_out=c)
    y_changed = model(x_future_changed, c, causal=True, c_attn=c, c_out=c)

    # Positions 0, 1, 2 should be unchanged (they can't see positions 3+)
    assert jnp.allclose(y_orig[:, :3, :], y_changed[:, :3, :], atol=1e-5), (
        "Causal output at early positions changed when only future tokens were modified"
    )
    # Position 3+ should differ (they see different inputs at their own position)
    assert not jnp.allclose(y_orig[:, 3:, :], y_changed[:, 3:, :], atol=1e-4), (
        "Causal output at modified positions did not change"
    )

    # Causal masking must survive tracing: the jitted forward reproduces the eager one.
    @nnx.jit
    def forward(m, inp):
        return m(inp, c, causal=True, c_attn=c, c_out=c)

    assert jnp.allclose(forward(model, x_orig), y_orig, atol=1e-5)


@pytest.mark.parametrize("seq_len", [4, 48], ids=["short", "long"])
def test_causal_linear_attention_matches_naive_quadratic_form(seq_len):
    """The causal ``lax.scan`` reproduces the masked O(N²) einsum it is a reordering of.

    ``test_attn_matches_naive_reference`` only exercises the bidirectional branch, so the
    entire causal scan of ``HyperboloidLinearAttention`` had no value oracle: transposing the
    outer product inside ``scan_step`` (a key/value role swap) changed nothing any test
    looked at.  The ``long`` case is the drift bound — the scan accumulates 48 successive
    rank-1 updates against the reference's single einsum, and the two must still agree to
    float64 round-off rather than merely "closely".
    """
    B, A_in, D_out, H = 2, 5, 4, 2
    c = 1.0
    model = HyperboloidLinearAttention(
        in_dim=A_in, out_dim=D_out + 1, num_heads=H, power=2.0, param_dtype=jnp.float64, rngs=nnx.Rngs(0)
    )

    raw = jax.random.normal(jax.random.PRNGKey(30), (B, seq_len, A_in), dtype=jnp.float64) * 0.3
    x = jax.vmap(jax.vmap(hyperboloid_f64.proj, in_axes=(0, None)), in_axes=(0, None))(raw, c)

    got = model(x, c, c_attn=c, c_out=c, causal=True)
    expected = _ref_causal_linear_attention(model, x, c, c, c)

    assert got.shape == expected.shape
    assert jnp.allclose(got, expected, rtol=0, atol=1e-12)
    # The causal mask is load-bearing: the bidirectional reference is a different function.
    assert not jnp.allclose(got, _ref_linear_attention(model, x, c, c, c), atol=1e-4)


def test_causal_linear_attention_bfloat16_error_does_not_grow_with_the_sequence():
    """The causal scan accumulates its running sums in at least float32 (1.7.0).

    With a bfloat16 carry the prefix sum is rounded at every step, so the bfloat16 output drifts
    from the float32 run of the same layer as the sequence grows. At S = 2048 the largest relative
    error of the spatial part was 6.93e-2 with the bfloat16 carry and is 4.45e-3 with the float32
    carry; the bound 8e-3 lies between the two (rounding of the bfloat16 input and output alone).
    """
    model = HyperboloidLinearAttention(in_dim=17, out_dim=17, num_heads=2, rngs=nnx.Rngs(0))
    raw_BND = 0.5 * jax.random.normal(jax.random.PRNGKey(10), (1, 2048, 16), dtype=jnp.float32)
    x_bf16_BNA = spatial_to_hyperboloid(raw_BND, 1.0, c_out=1.0).astype(jnp.bfloat16)
    forward = jax.jit(lambda x: model(x, 1.0, causal=True))
    y_bf16_BNA = forward(x_bf16_BNA)
    y_f32_BNA = forward(x_bf16_BNA.astype(jnp.float32))
    assert y_bf16_BNA.dtype == jnp.bfloat16
    err = jnp.max(jnp.abs(y_bf16_BNA[..., 1:].astype(jnp.float32) - y_f32_BNA[..., 1:]))
    rel = float(err / jnp.max(jnp.abs(y_f32_BNA[..., 1:])))
    assert rel < 8e-3, f"bfloat16 output is {rel:.3e} (relative) from the float32 run at S = 2048"


def test_linear_attention_has_no_temperature_parameter():
    """The focus temperature cancels in the kernel ratio, so the layer no longer carries it."""
    layer = HyperboloidLinearAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0))
    assert not hasattr(layer, "temperature")
    param_paths = [path for path, _ in nnx.to_flat_state(nnx.state(layer, nnx.Param))]
    assert param_paths, "expected the projection and residual parameters"
    assert not any("temperature" in str(key) for path in param_paths for key in path)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("old_temperature", [1.0, 0.5, 2.0])
def test_linear_attention_matches_old_temperature_transcription(causal, old_temperature):
    """The layer without a temperature reproduces the float64 transcription of the layer with one.

    ``focus_transform`` takes plain norms, so the temperature scales ``φ(Q)`` and ``φ(K)`` exactly
    and cancels in the kernel ratio: at ``t = 1``, ``0.5`` and ``2`` the gap is float64 round-off
    (measured ≤ 2.8e-16), hence ``atol=1e-12``.
    """
    atol = 1e-12
    c = 1.0
    model = HyperboloidLinearAttention(in_dim=5, out_dim=5, num_heads=2, power=2.0, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    raw = jax.random.normal(jax.random.PRNGKey(40), (2, 12, 5), dtype=jnp.float64) * 0.3
    x = jax.vmap(jax.vmap(hyperboloid_f64.proj, in_axes=(0, None)), in_axes=(0, None))(raw, c)

    reference = _ref_causal_linear_attention if causal else _ref_linear_attention
    got = model(x, c, c_attn=c, c_out=c, causal=causal)
    expected = reference(model, x, c, c, c, temperature=old_temperature)
    assert got.dtype == jnp.float64
    assert jnp.allclose(got, expected, rtol=0, atol=atol)


# Token and head of the query whose spatial part is ≤ 0 in ``_degenerate_query_qkv``.
_DEGENERATE_TOKEN, _DEGENERATE_HEAD = 2, 1


def _degenerate_query_qkv(dtype, *, small_keys: bool = False):
    """Per-head hyperboloid ``(q, k, v)`` at ``c = 1``, each ``(1, 6, 2, 6)``, for ``_attend``.

    The query at ``_DEGENERATE_TOKEN`` has a spatial part ``≤ 0`` (one entry exactly 0) on
    ``_DEGENERATE_HEAD``, so ``φ(q) = eps/(1 + eps)`` in every entry there. With ``small_keys`` the
    keys on that head are scaled to spatial norms of about 1e-3, so the kernel-ratio denominator,
    about ``eps`` times the sum of the keys' ``φ`` entries, is 1.2e-9, far below ``eps = 1e-7``.
    Everything else is random.
    """
    rng = np.random.default_rng(0)
    spatial_RBNHD = rng.normal(size=(3, 1, 6, 2, 5)) * 0.8  # (role, B, N, H, D)
    spatial_RBNHD[0, 0, _DEGENERATE_TOKEN, _DEGENERATE_HEAD] = -np.abs(
        spatial_RBNHD[0, 0, _DEGENERATE_TOKEN, _DEGENERATE_HEAD]
    )
    spatial_RBNHD[0, 0, _DEGENERATE_TOKEN, _DEGENERATE_HEAD, 0] = 0.0
    if small_keys:
        spatial_RBNHD[1, :, :, _DEGENERATE_HEAD] *= 1e-3
    time_RBNH1 = np.sqrt((spatial_RBNHD**2).sum(-1, keepdims=True) + 1.0)
    points_RBNHA = np.concatenate([time_RBNH1, spatial_RBNHD], axis=-1)
    return tuple(jnp.asarray(p_BNHA, dtype) for p_BNHA in points_RBNHA)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(("dtype", "atol"), [(jnp.float64, 1e-12), (jnp.float32, 1e-5)], ids=["float64", "float32"])
def test_linear_attention_degenerate_query_gets_attention_average(dtype, atol, causal):
    """A query with spatial part ``≤ 0`` on a head gets that head's kernel-ratio average ``num / den``.

    Regression: the layer divided by ``den + eps``. There ``den ≈ 1e-9 ≪ eps``, so the head
    returned ``≈ num / eps ≈ 0`` instead of its attention average, an O(1) error in the output
    (float32 and float64 alike). The oracle is the float64 transcription of ``num / den`` with no
    ``eps``; the float32 layer matches it to 1e-5 (measured 2.0e-7 with the small keys,
    ``logs/2026-12-18_safeguard-removal/focus_eps/``).
    """
    model = HyperboloidLinearAttention(in_dim=6, out_dim=6, num_heads=2, power=2.0, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    q, k, v = _degenerate_query_qkv(dtype, small_keys=True)
    reference = _ref_causal_linear_attend if causal else _ref_linear_attend

    got = model._attend(q, k, v, 1.0, 1.0, causal=causal)
    expected = reference(model, q, k, v, 1.0, 1.0)
    assert got.dtype == dtype
    assert jnp.allclose(got, expected, rtol=0, atol=atol)
    # The input exercises the failure: the pre-fix ``+ eps`` spelling is O(1) off at that token.
    old_spelling = reference(model, q, k, v, 1.0, 1.0, den_eps=model.eps)
    assert np.max(np.abs(old_spelling - expected)[:, _DEGENERATE_TOKEN]) > 0.1


@pytest.mark.parametrize("causal", [False, True])
def test_linear_attention_output_unchanged_where_denominator_is_large(causal):
    """Where every ``den ≫ eps``, dropping the ``+ eps`` changes the output by at most ``eps / den``.

    Per head, ``num/den - num/(den + eps) = (num/den) · eps / (den + eps)``, and ``num/den`` is a
    convex combination of the values, so the change is at most ``max|v| · eps / min(den)``; the
    head mean keeps that bound and the time lift multiplies it by at most ``sqrt(D)``. The input
    has ``min(den) ≥ 1e3 · eps`` (asserted; 7.1e-2 bidirectional, 1.0e-3 causal), where that bound
    is 4.5e-6 and 3.1e-4; the change measured 4.3e-7 and 2.4e-5
    (``logs/2026-09-30_attention-followups/measure_den_floor_gap.out``, seed 0).
    """
    c = 1.0
    model = HyperboloidLinearAttention(in_dim=5, out_dim=5, num_heads=2, power=2.0, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    raw = jax.random.normal(jax.random.PRNGKey(40), (2, 12, 5), dtype=jnp.float64) * 0.3
    x = jax.vmap(jax.vmap(hyperboloid_f64.proj, in_axes=(0, None)), in_axes=(0, None))(raw, c)

    q, k, v = _ref_project_qkv(model, x, c, c)
    one = jnp.asarray(1.0, jnp.float64)
    fq_BNHD = np.asarray(focus_transform(jnp.asarray(q[..., 1:]), temperature=one, power=model.power, eps=model.eps))
    fk_BNHD = np.asarray(focus_transform(jnp.asarray(k[..., 1:]), temperature=one, power=model.power, eps=model.eps))
    seq_len = fq_BNHD.shape[1]
    mask_NM = np.tril(np.ones((seq_len, seq_len))) if causal else np.ones((seq_len, seq_len))
    den_BNH = (np.einsum("bnhd,bmhd->bnhm", fq_BNHD, fk_BNHD) * mask_NM[None, :, None, :]).sum(-1)
    assert den_BNH.min() >= 1e3 * model.eps
    bound = np.sqrt(fq_BNHD.shape[-1]) * np.abs(v[..., 1:]).max() * model.eps / den_BNH.min()

    reference = _ref_causal_linear_attention if causal else _ref_linear_attention
    got = model(x, c, c_attn=c, c_out=c, causal=causal)
    change = np.max(np.abs(np.asarray(got) - reference(model, x, c, c, c, den_eps=model.eps)))
    # Nonzero: the ``+ eps`` is really gone (float64 round-off is ~1e-16).
    assert 1e-9 < change <= bound


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_linear_attention_degenerate_query_gradients_finite(dtype, causal):
    """Gradients w.r.t. q, k and v stay finite at the degenerate query (spatial part ``≤ 0``, ``den ≈ 1e-9``)."""
    model = HyperboloidLinearAttention(in_dim=6, out_dim=6, num_heads=2, power=2.0, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    q, k, v = _degenerate_query_qkv(dtype, small_keys=True)

    def loss(q, k, v):
        return jnp.sum(model._attend(q, k, v, 1.0, 1.0, causal=causal) ** 2)

    for grad_BNHA in jax.grad(loss, argnums=(0, 1, 2))(q, k, v):
        assert bool(jnp.all(jnp.isfinite(grad_BNHA)))


@pytest.mark.parametrize("causal", [False, True])
def test_linear_attention_degenerate_query_key_value_gradient_matches_finite_differences(causal):
    """``d out / d(k, v)`` at the degenerate query matches central finite differences (float64).

    The loss reads only the degenerate token's output, whose head carries the kernel ratio at
    ``den ≈ 1e-9`` (small keys), so the division's derivative is checked far below ``eps``. The
    keys' spatial entries are about 1e-3 and their gradients up to ~3e2, so they take the step
    ``h = 1e-8`` and the values ``h = 1e-6``: the gaps measured 2.5e-8 and 3.1e-10
    (``logs/2026-12-18_safeguard-removal/focus_eps/fd_small_keys.py``), against ``atol`` of 1e-8
    times the largest gradient entry. The nearest key entry to a ReLU kink sits at 3.9e-5 ≫ ``h``.
    The query is left out: its spatial part includes an exact 0, a ReLU kink where central
    differences and autodiff legitimately differ.
    """
    model = HyperboloidLinearAttention(in_dim=6, out_dim=6, num_heads=2, power=2.0, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    q, k, v = _degenerate_query_qkv(jnp.float64, small_keys=True)
    weights_A = jax.random.normal(jax.random.PRNGKey(50), (6,), dtype=jnp.float64)

    @jax.jit
    def loss(k, v):
        out_BNA = model._attend(q, k, v, 1.0, 1.0, causal=causal)
        return jnp.sum(out_BNA[:, _DEGENERATE_TOKEN] * weights_A)

    grad_k, grad_v = jax.grad(loss, argnums=(0, 1))(k, v)
    for arg_index, (point, grad, h) in enumerate(((k, grad_k, 1e-8), (v, grad_v, 1e-6))):
        flat = np.asarray(point).ravel()
        fd = np.zeros_like(flat)
        for i in range(flat.size):
            step = np.zeros_like(flat)
            step[i] = h
            args_plus = [k, v]
            args_minus = [k, v]
            args_plus[arg_index] = jnp.asarray((flat + step).reshape(point.shape))
            args_minus[arg_index] = jnp.asarray((flat - step).reshape(point.shape))
            fd[i] = (float(loss(*args_plus)) - float(loss(*args_minus))) / (2 * h)
        assert np.abs(fd).max() > 1e-3, "the loss must depend on the keys and values"
        np.testing.assert_allclose(np.asarray(grad).ravel(), fd, rtol=0, atol=1e-8 * np.abs(fd).max())


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_causal_matches_truncated(cls):
    """Causal output at position n matches bidirectional output on tokens [0..n].

    Previously restricted to the two quadratic variants via a ``QUADRATIC_ATTN_CLASSES``
    list; the property is a statement about the *mechanism*, not about its complexity, and
    the linear variant's prefix scan satisfies it exactly (verified to 1e-16 in float64).
    Excluding it left the scan's prefix boundaries unchecked.
    """
    B, N, A_in, D_out = 1, 5, 6, 5
    c = 1.0
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=1, rngs=rngs)

    x = _make_hyp_points(jax.random.PRNGKey(21), B, N, A_in, c)
    y_causal = model(x, c, causal=True, c_attn=c, c_out=c)

    # For each position n, run bidirectional on x[:, :n+1, :]
    for n in range(N):
        x_trunc = x[:, : n + 1, :]
        y_bidir = model(x_trunc, c, causal=False, c_attn=c, c_out=c)
        assert jnp.allclose(y_causal[:, n, :], y_bidir[:, n, :], atol=1e-4), (
            f"Causal output at position {n} doesn't match bidirectional on [0..{n}]"
        )


@pytest.mark.parametrize("cls", ATTN_CLASSES, ids=lambda c: c.__name__)
def test_causal_first_token_self_only(cls):
    """First token in causal mode sees only itself, regardless of sequence length."""
    B, A_in, D_out = 2, 6, 5
    c = 1.0
    rngs = nnx.Rngs(0)
    model = _make_attn(cls, A_in, D_out, num_heads=1, rngs=rngs)

    key = jax.random.PRNGKey(22)
    x_short = _make_hyp_points(key, B, 1, A_in, c)  # N=1
    # Longer sequence with same first token
    x_long = _make_hyp_points(jax.random.PRNGKey(23), B, 8, A_in, c)
    x_long = x_long.at[:, 0, :].set(x_short[:, 0, :])

    # Full float32 for both passes: the layer weight GEMMs follow JAX's matmul precision, and
    # TF32 rounds the N=1 and N=8 lowerings of the same first token differently by more than the
    # 1e-5 tolerance below. The values are not wrong; this test is about the causal mask, not
    # about TF32 reproducibility across shapes.
    with jax.default_matmul_precision("highest"):
        y_short = model(x_short, c, causal=True, c_attn=c, c_out=c)  # (B, 1, A)
        y_long = model(x_long, c, causal=True, c_attn=c, c_out=c)  # (B, 8, A)

    assert jnp.allclose(y_short[:, 0, :], y_long[:, 0, :], atol=1e-5), (
        "First token output differs between N=1 and N=8 in causal mode"
    )


@pytest.mark.parametrize(("cls", "centroid_form"), ATTN_VARIANTS)
def test_causal_overfit(cls, centroid_form):
    """Causal attention can still overfit a tiny dataset."""
    initial_loss, final_loss = _run_overfit(cls, causal=True, centroid_form=centroid_form)
    assert final_loss < initial_loss * 0.5, f"Causal loss did not drop: {initial_loss:.4f} → {final_loss:.4f}"


@pytest.mark.parametrize("causal", [False, True])
def test_full_attention_attend_preserves_float32(causal):
    """HyperboloidFullAttention._attend keeps float32 inputs in float32.

    Regression: the scalar score params (then ``scale``/``attn_bias``, now
    ``log_tau``; JAX default dtype — float64 under x64) and the uniform
    head-averaging weights (jnp.ones without dtype) silently promoted float32
    activations to float64. The param is now cast to the compute dtype at use;
    the buffer derives its dtype from the input.
    """
    layer = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0))
    pts_BNA = _make_hyp_points(jax.random.PRNGKey(1), 2, 5, 7, c=1.0)
    qkv_BNHA = jnp.stack([pts_BNA, pts_BNA], axis=2).astype(jnp.float32)  # (B, N, H, A)

    out_BNA = layer._attend(qkv_BNHA, qkv_BNHA, qkv_BNHA, c_attn=1.0, c_out=1.0, causal=causal)
    assert out_BNA.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(out_BNA))


@pytest.mark.parametrize("causal", [False, True])
def test_linear_attention_attend_preserves_float32(causal):
    """HyperboloidLinearAttention._attend keeps float32 inputs in float32.

    Regression: the former temperature param (JAX default dtype — float64 under x64)
    and the causal scan carries (jnp.zeros without dtype) silently promoted
    float32 activations to float64. The fixed temperature is created in the compute
    dtype; the carries derive their dtype from the focused keys.

    The residual projection is an nnx.Linear whose params follow the
    codebase-wide default-dtype convention (float64 under x64), so its params
    are cast to float32 here to isolate the layer-internal buffers under test.
    """
    layer = HyperboloidLinearAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0))
    layer.residual_proj.kernel[...] = layer.residual_proj.kernel[...].astype(jnp.float32)
    layer.residual_proj.bias[...] = layer.residual_proj.bias[...].astype(jnp.float32)

    pts_BNA = _make_hyp_points(jax.random.PRNGKey(2), 2, 5, 7, c=1.0)
    qkv_BNHA = jnp.stack([pts_BNA, pts_BNA], axis=2).astype(jnp.float32)  # (B, N, H, A)

    out_BNA = layer._attend(qkv_BNHA, qkv_BNHA, qkv_BNHA, c_attn=1.0, c_out=1.0, causal=causal)
    assert out_BNA.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(out_BNA))


def _far_cluster_qk(seed, batch, seq_len, num_heads, spatial_dim, radius, c):
    """float32 (Q, K), each ``(B, N, H, D+1)``, at geodesic radius ``radius / sqrt(c)``.

    Polar form ``x = (cosh(a), sinh(a) u) / sqrt(c)`` with ``|u| = 1``: exactly on the
    sheet, and ``sqrt(c) d(0, x) = a`` by construction. Queries and keys share one axis
    and sit within an angle ``~e^{-a}`` of it, so the pairwise ``<Q,K>_L`` stays O(1)
    while each of its two Minkowski terms is ``O(cosh(a)^2 / c)`` — the cancellation
    the score floor is about.
    """
    rng = np.random.default_rng(seed)
    axis_D = rng.normal(size=spatial_dim)
    axis_D /= np.linalg.norm(axis_D)

    u_ND = axis_D[None, :] + rng.normal(size=(2 * seq_len, spatial_dim)) * 0.3 * float(np.exp(-radius))
    u_ND /= np.linalg.norm(u_ND, axis=-1, keepdims=True)
    a_N = radius + rng.normal(size=(2 * seq_len, 1)) * 0.05  # small radial spread
    points_NA = np.concatenate([np.cosh(a_N), np.sinh(a_N) * u_ND], axis=-1) / np.sqrt(c)  # (2N, D+1)

    shape = (batch, seq_len, num_heads, spatial_dim + 1)
    return tuple(
        jnp.asarray(np.broadcast_to(p_NA[None, :, None, :], shape), dtype=jnp.float32)
        for p_NA in (points_NA[:seq_len], points_NA[seq_len:])
    )


def test_full_attention_score_dtype_float64_island():
    """``score_dtype=jnp.float64`` recovers the float32 score error at large radius.

    At ``sqrt(c) d = 9`` the two Minkowski terms behind ``<Q,K>_L`` are each about
    ``cosh(9)^2 / c ≈ 3.3e7`` while their O(1) difference is all the softmax sees, so a
    float32 score carries an absolute error of ``eps cosh(a_q) cosh(a_k) / (c tau)``
    ≈ 4 at ``tau = 1`` — far more than the spread the softmax resolves. Nothing overflows and the
    weights stay normalized; they are simply wrong. This is therefore an accuracy check
    against an all-float64 run of the same layer on the same values, not a finiteness
    check, and it also asserts that the float32 default path *fails* that accuracy bar,
    so the test cannot pass vacuously.
    """
    if jnp.zeros((), jnp.float64).dtype != jnp.float64:  # pragma: no cover - conftest enables x64
        pytest.skip("score_dtype=float64 needs jax_enable_x64")

    B, N, H, D_out, c, radius = 2, 16, 2, 8, 0.5, 9.0
    q32_BNHA, k32_BNHA = _far_cluster_qk(0, B, N, H, D_out, radius, c)
    # The float64 run of the same stored values: the float32 spatial parts, with the time coordinate
    # on the sheet in float64 (the island rebuilds it so; the stored float32 time is off the sheet by
    # its own rounding, which the cancelling score would carry).
    q64_BNHA, k64_BNHA = (spatial_to_hyperboloid(p[..., 1:].astype(jnp.float64), c, c_out=c) for p in (q32_BNHA, k32_BNHA))

    # tau = 1, the temperature the error above is quoted for.
    plain = HyperboloidFullAttention(in_dim=D_out + 1, out_dim=D_out + 1, num_heads=H, init_tau=1.0, rngs=nnx.Rngs(0))
    island = HyperboloidFullAttention(
        in_dim=D_out + 1, out_dim=D_out + 1, num_heads=H, init_tau=1.0, rngs=nnx.Rngs(0), score_dtype=jnp.float64
    )

    w_ref_BNHM = plain._attention_weights(q64_BNHA, k64_BNHA, c, causal=False)  # same values, float64 throughout
    w_f32_BNHM = plain._attention_weights(q32_BNHA, k32_BNHA, c, causal=False)
    w_island_BNHM = island._attention_weights(q32_BNHA, k32_BNHA, c, causal=False)

    assert w_island_BNHM.dtype == jnp.float32, "the island must cast the scores back before the softmax"
    assert float(w_ref_BNHM.max()) < 0.9, "reference softmax collapsed to one-hot; the comparison would be vacuous"

    err_island = float(jnp.max(jnp.abs(w_island_BNHM.astype(jnp.float64) - w_ref_BNHM)))
    err_f32 = float(jnp.max(jnp.abs(w_f32_BNHM.astype(jnp.float64) - w_ref_BNHM)))
    assert err_island <= 1e-4, f"float64 island differs from the float64 reference by {err_island:.3e}"
    assert err_f32 > 1e-4, f"float32 default path is already accurate ({err_f32:.3e}) — raise the radius"


def _far_cloud_spatial(rng, radius, n, spatial_dim, dtype=np.float32):
    """Spatial parts ``(n, D)`` at scaled radius ``radius ± 0.3`` around one axis (``c = 1``), float32 by default.

    Angular jitter ``1/sinh(radius)``, so pairwise distances stay O(1) while each Minkowski term of
    ``<Q,K>_L`` is ``O(cosh(radius)^2)``.
    """
    axis_D = rng.standard_normal(spatial_dim)
    axis_D /= np.linalg.norm(axis_D)
    offsets_ND = rng.standard_normal((n, spatial_dim)) / np.sinh(radius)
    offsets_ND -= np.outer(offsets_ND @ axis_D, axis_D)
    dirs_ND = axis_D[None] + offsets_ND
    dirs_ND /= np.linalg.norm(dirs_ND, axis=1, keepdims=True)
    radii_N1 = radius + rng.uniform(-0.3, 0.3, (n, 1))
    return (np.sinh(radii_N1) * dirs_ND).astype(dtype)  # (n, D)


@pytest.mark.usefixtures("full_float32_matmul")
def test_full_attention_score_dtype_float64_rebuilds_time_coordinate():
    """Regression: ``score_dtype=jnp.float64`` at scaled radius 8 matches a float64 layer.

    The island used to cast the stored float32 query and key points, time coordinates included.
    A float32 time coordinate is off the sheet by its own rounding, about ``eps cosh(a)``, which
    the cancelling ``<Q,K>_L`` turns into a score error of the default path's order (1.06 against
    1.10 at ``a = 8``). It now rebuilds both time coordinates from the cast spatial parts. The
    reference is the float64 layer on the same parameters and the same float32-stored spatial
    coordinates, with every time coordinate rebuilt in float64.
    """
    if jnp.zeros((), jnp.float64).dtype != jnp.float64:  # pragma: no cover - conftest enables x64
        pytest.skip("score_dtype=float64 needs jax_enable_x64")

    N, D, c, radius = 12, 16, 1.0, 8.0
    eye_AD = jnp.concatenate([jnp.zeros((1, D)), jnp.eye(D)], axis=0).astype(jnp.float32)  # (A, D)

    def make(score_dtype):
        # Values at radius 8 need the variance centroid (the gemm default cancels there); the subject is the scores.
        layer = HyperboloidFullAttention(
            in_dim=D + 1,
            out_dim=D + 1,
            init_tau=1.0,
            score_dtype=score_dtype,
            centroid_form="variance",
            rngs=nnx.Rngs(0),
            num_heads=1,
        )
        for projections in (layer.query_projections, layer.key_projections, layer.value_projections):
            for projection in projections:
                projection.kernel[...] = eye_AD  # q = k = v = x
        return layer

    island, reference = make(jnp.float64), make(None)
    rng = np.random.default_rng(0)

    # Attention weights, queries and keys drawn separately from one cloud.
    qk_s_MD = _far_cloud_spatial(rng, radius, 2 * N, D)  # (2N, D)
    q_s_ND, k_s_ND = qk_s_MD[:N], qk_s_MD[N:]

    def points(s_ND, dtype):
        return spatial_to_hyperboloid(jnp.asarray(s_ND, dtype), c, c_out=c)[None, :, None, :]  # (1, N, 1, A)

    w_island_BNHM = island._attention_weights(points(q_s_ND, jnp.float32), points(k_s_ND, jnp.float32), c, causal=False)
    w_ref_BNHM = reference._attention_weights(points(q_s_ND, jnp.float64), points(k_s_ND, jnp.float64), c, causal=False)
    assert w_island_BNHM.dtype == jnp.float32
    err_w = float(jnp.max(jnp.abs(w_island_BNHM.astype(jnp.float64) - w_ref_BNHM)))
    assert err_w <= 1e-5, f"attention weights differ from the float64 layer by {err_w:.3e}"

    # Layer output (self-attention) and its gradient with respect to the input's spatial part.
    x_s_ND = _far_cloud_spatial(rng, radius, N, D)
    r_ND = jnp.asarray(np.random.default_rng(1).standard_normal((N, D)))

    def forward(layer, s_ND):
        return layer(spatial_to_hyperboloid(s_ND, c, c_out=c)[None], c, causal=False, c_attn=c, c_out=c)[0]  # (N, A)

    def loss(layer, s_ND):
        return jnp.sum(forward(layer, s_ND)[..., 1:] * r_ND.astype(s_ND.dtype))

    out_island_NA = forward(island, jnp.asarray(x_s_ND))
    out_ref_NA = forward(reference, jnp.asarray(x_s_ND, jnp.float64))
    rebuilt_NA = spatial_to_hyperboloid(out_island_NA[..., 1:].astype(jnp.float64), c, c_out=c)
    dist_N = jax.vmap(hyperboloid_f64.dist, in_axes=(0, 0, None))(rebuilt_NA, out_ref_NA, c)
    assert float(jnp.max(dist_N)) <= 1e-3, f"output lies {float(jnp.max(dist_N)):.3e} from the float64 layer's"

    grad_island_ND = jax.grad(lambda s: loss(island, s))(jnp.asarray(x_s_ND))
    grad_ref_ND = jax.grad(lambda s: loss(reference, s))(jnp.asarray(x_s_ND, jnp.float64))
    assert bool(jnp.all(jnp.isfinite(grad_island_ND)))
    rel_grad = float(jnp.max(jnp.abs(grad_island_ND - grad_ref_ND)) / jnp.max(jnp.abs(grad_ref_ND)))
    assert rel_grad <= 1e-4, f"input gradient differs from the float64 layer's by {rel_grad:.3e} (relative)"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_attention_score_dtype_float64_tracks_the_unrounded_float64_layer(seed):
    """The island on float32-stored points against a float64 layer on the *unrounded* points.

    The test above shares its reference's rounding (both start from the float32-stored spatial
    parts), so it shows the island's arithmetic is the float64 layer's. This one measures what a
    user gets: at scaled radius 8 the island's attention weights are within 5e-4 of the float64
    layer fed the unrounded points (measured 3e-5 to 7e-5 over nine draws; the bound leaves room
    for other draws), where the float32 default is off by more than 1e-2 and the island of 1.5.0,
    which cast the stored time coordinates, by 0.07 to 0.14.
    """
    if jnp.zeros((), jnp.float64).dtype != jnp.float64:  # pragma: no cover - conftest enables x64
        pytest.skip("score_dtype=float64 needs jax_enable_x64")

    N, D, c, radius = 12, 16, 1.0, 8.0
    island = HyperboloidFullAttention(
        in_dim=D + 1, out_dim=D + 1, init_tau=1.0, score_dtype=jnp.float64, rngs=nnx.Rngs(0), num_heads=1
    )
    default = HyperboloidFullAttention(in_dim=D + 1, out_dim=D + 1, init_tau=1.0, rngs=nnx.Rngs(0), num_heads=1)
    qk_s_MD = _far_cloud_spatial(np.random.default_rng(seed), radius, 2 * N, D, dtype=np.float64)  # (2N, D), unrounded

    def points(s_ND, dtype):
        return spatial_to_hyperboloid(jnp.asarray(s_ND, dtype), c, c_out=c)[None, :, None, :]  # (1, N, 1, A)

    q32_BNHA, k32_BNHA = points(qk_s_MD[:N], jnp.float32), points(qk_s_MD[N:], jnp.float32)
    w_true_BNHM = default._attention_weights(
        points(qk_s_MD[:N], jnp.float64), points(qk_s_MD[N:], jnp.float64), c, causal=False
    )

    err_island = float(jnp.max(jnp.abs(island._attention_weights(q32_BNHA, k32_BNHA, c, causal=False) - w_true_BNHM)))
    err_default = float(jnp.max(jnp.abs(default._attention_weights(q32_BNHA, k32_BNHA, c, causal=False) - w_true_BNHM)))
    assert err_island <= 5e-4, f"island attention weights are {err_island:.3e} from the unrounded float64 layer's"
    # The default path being clearly wrong on the same points shows the comparison is not vacuous.
    assert err_default > 1e-2, f"float32 default is already accurate ({err_default:.3e}); raise the radius"


@pytest.mark.usefixtures("full_float32_matmul")
@pytest.mark.parametrize("centroid_form", ["gemm", "variance"])
def test_full_attention_score_dtype_float64_with_mixed_curvatures(centroid_form):
    """The island rebuilds the time coordinates at ``c_attn``, the curvature the scores use.

    With ``c_in != c_attn != c_out`` the float32 layer with the island must still agree with the
    float64 layer on the same parameters; a rebuild at ``c_in`` would put the queries and keys on
    the wrong sheet and move the output at the 1e-1 level.
    """
    if jnp.zeros((), jnp.float64).dtype != jnp.float64:  # pragma: no cover - conftest enables x64
        pytest.skip("score_dtype=float64 needs jax_enable_x64")

    N, D, c_in, c_attn, c_out = 6, 8, 0.7, 0.4, 1.3
    island = HyperboloidFullAttention(
        in_dim=D + 1, out_dim=D + 1, num_heads=2, score_dtype=jnp.float64, centroid_form=centroid_form, rngs=nnx.Rngs(0)
    )
    reference = HyperboloidFullAttention(
        in_dim=D + 1, out_dim=D + 1, num_heads=2, centroid_form=centroid_form, rngs=nnx.Rngs(0)
    )
    s_ND = np.random.default_rng(0).standard_normal((N, D)).astype(np.float32)

    def forward(layer, dtype, causal):
        x_BNA = spatial_to_hyperboloid(jnp.asarray(s_ND, dtype), c_in, c_out=c_in)[None]  # (1, N, A)
        return layer(x_BNA, c_in, c_attn=c_attn, c_out=c_out, causal=causal)[0]  # (N, A)

    for causal in (False, True):
        out_island_NA = forward(island, jnp.float32, causal)
        out_ref_NA = forward(reference, jnp.float64, causal)
        assert out_island_NA.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(out_island_NA), np.asarray(out_ref_NA), rtol=2e-5, atol=2e-5)
        sheet_N = -(out_island_NA[:, 0] ** 2) + jnp.sum(out_island_NA[:, 1:] ** 2, axis=-1)  # <y, y>_L = -1/c_out
        np.testing.assert_allclose(np.asarray(sheet_N), -1.0 / c_out, rtol=1e-4)


def _polar_points(a_arr, u_arr, c):
    """On-sheet points ``x = (cosh a, sinh a * u)/sqrt(c)``, ``||u|| = 1``, in float64.

    Exactly on the sheet by construction and ``sqrt(c) d(0, x) = a``, so the caller can place
    the values at a *named* scaled geodesic radius rather than at a spatial norm.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=jnp.float64))
    return jnp.concatenate([(jnp.cosh(a_arr) / sqrt_c)[..., None], (jnp.sinh(a_arr) / sqrt_c)[..., None] * u_arr], -1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_attention_aggregates_far_values_accurately(seed):
    """Values at ``sqrt(c) d = 9`` aggregate to within 3e-3 geodesic of the float64 run.

    The score path is deliberately kept out of the way — queries and keys sit at scaled radius
    ~1, where the float32 score floor documented on ``HyperboloidFullAttention`` is inactive
    (measured softmax weight error 4e-7) — so what this test measures is the *aggregation*: the
    two ``lorentz_midpoint`` calls in ``_attend``, one over the sequence and one over the heads.
    ``_attend`` is called directly, as ``test_full_attention_score_dtype_float64_island`` calls
    ``_attention_weights`` directly, so the projections do not move the values off the cloud.

    The values form one radial cloud: a single geodesic ray, shared by every batch element and
    every head, with the scaled radii spread by 0.3 along the sequence axis. Sharing the ray
    across heads is deliberate — with a different ray per head the head-averaging midpoint is a
    cancellation in its *numerator* (two ``O(6e3)`` spatial vectors summing to an ``O(1)`` one
    near the origin), an unrelated float32 limit that no normalizer can fix.

    Accuracy, not finiteness: the pre-fix midpoint returned ordinary, finite, on-manifold points
    0.63 / 1.8 / 12.0 nats away from the float64 answer on these three seeds. Measured for the
    library: 3.8e-4 ... 5.8e-4.
    """
    B, N, H, D, c = 2, 16, 2, 8, 0.5
    k_q, k_k, k_u, k_a = jax.random.split(jax.random.PRNGKey(seed), 4)

    def _near_origin(key):
        u_BNHD = jax.random.normal(key, (B, N, H, D), dtype=jnp.float64)
        u_BNHD = u_BNHD / jnp.linalg.norm(u_BNHD, axis=-1, keepdims=True)
        a_BNH = 1.0 + 0.3 * jax.random.normal(key, (B, N, H), dtype=jnp.float64)
        return _polar_points(a_BNH, u_BNHD, c)

    query_BNHA, key_BNHA = _near_origin(k_q), _near_origin(k_k)
    ray_D = jax.random.normal(k_u, (D,), dtype=jnp.float64)
    ray_D = ray_D / jnp.linalg.norm(ray_D)
    a_v_BNH = 9.0 + 0.3 * jax.random.normal(k_a, (B, N, H), dtype=jnp.float64)
    value_BNHA = _polar_points(a_v_BNH, jnp.broadcast_to(ray_D, (B, N, H, D)), c)

    # tau = 1, the temperature the measurements in the docstring were taken at.
    layer = HyperboloidFullAttention(
        in_dim=D + 1, out_dim=D + 1, num_heads=H, init_tau=1.0, centroid_form="variance", rngs=nnx.Rngs(0)
    )
    ref_BNA = layer._attend(query_BNHA, key_BNHA, value_BNHA, c_attn=c, c_out=c, causal=False)
    got_BNA = layer._attend(
        *(x.astype(jnp.float32) for x in (query_BNHA, key_BNHA, value_BNHA)), c_attn=c, c_out=c, causal=False
    )

    # Sanity: the scores themselves are float32-accurate, so any output gap is the aggregation's.
    w_err = float(
        jnp.max(
            jnp.abs(
                layer._attention_weights(query_BNHA.astype(jnp.float32), key_BNHA.astype(jnp.float32), c, causal=False).astype(
                    jnp.float64
                )
                - layer._attention_weights(query_BNHA, key_BNHA, c, causal=False)
            )
        )
    )
    assert w_err < 1e-5, f"softmax weights already differ by {w_err:.2e}; the scores, not the midpoint, dominate"

    dist_fn = jax.vmap(hyperboloid_f64.dist, in_axes=(0, 0, None))
    err = float(jnp.max(dist_fn(got_BNA.astype(jnp.float64).reshape(-1, D + 1), ref_BNA.reshape(-1, D + 1), c)))
    assert err < 3e-3, f"float32 attention output {err:.2e} geodesic from the float64 run"


def _spread_directions(key, base_D, shape, sigma_rad):
    """Unit directions at angle ``sigma_rad * N(0,1)`` from ``base_D``, on a random great circle.

    ``cos(theta) base + sin(theta) perp`` with ``perp`` a unit vector orthogonal to ``base``, so
    the angle to ``base`` is exactly ``theta`` — a spread named in radians, independent of ``D``.
    """
    d = base_D.shape[-1]
    k_perp, k_ang = jax.random.split(key)
    perp = jax.random.normal(k_perp, (*shape, d), dtype=jnp.float64)
    perp = perp - jnp.sum(perp * base_D, axis=-1, keepdims=True) * base_D
    perp = perp / jnp.linalg.norm(perp, axis=-1, keepdims=True)
    theta = sigma_rad * jax.random.normal(k_ang, shape, dtype=jnp.float64)
    return jnp.cos(theta)[..., None] * base_D + jnp.sin(theta)[..., None] * perp


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_attention_head_averages_far_values_on_different_rays_accurately(seed):
    """Head averaging over a *different* value ray per head at ``sqrt(c) d = 9``: geodesic accuracy.

    ``test_full_attention_aggregates_far_values_accurately`` shares one ray across heads, so its
    head-averaging midpoint never sees an angular gap. Here each of the ``H = 4`` heads gets its
    own ray, and the second ``lorentz_midpoint`` in ``_attend`` — the uniform average over heads —
    aggregates four far points that differ in *direction*. That is the configuration a normalizer
    built on a pivot decomposition around one reference point gets wrong: it reads the angular gap
    as a difference of two ``O(cosh(9)^2/c)`` numbers.

    The four rays are drawn 0.3 rad apart around a common base direction rather than
    independently. Independent directions in ``D = 8`` are near-orthogonal, and the head average of
    four far points pointing every which way lands near the origin — a cancellation in the
    midpoint's *numerator*, which is the unrelated float32 limit the sibling test's docstring
    names and which no normalizer can fix. At 0.3 rad the average stays out at radius ~9 and what
    is measured is the normalizer. The rest of the construction is the sibling test's: queries and
    keys near the origin so the score path stays out of the way (asserted below), values with the
    same 0.3 radial spread, ``_attend`` called directly.

    Accuracy, not finiteness. Measured (``logs/2026-09-08_hyperboloid_tangent_primitives/
    step6c_angular_midpoint_measurements.out``, seeds 0-2, pairwise ray separations 0.02-0.48 rad):
    library 5.3e-07 / 1.2e-06 / 8.6e-07, against 5.0e-01 / 1.1e-01 / 4.1e-01 for the pivot form.
    The bound is 5e-6, above 4x the worst library value and five orders below the pivot form's.
    """
    B, N, H, D, c = 2, 16, 4, 8, 0.5
    k_q, k_k, k_base, k_rays, k_rad = jax.random.split(jax.random.PRNGKey(seed), 5)

    def _near_origin(key):
        k_u, k_a = jax.random.split(key)
        u_BNHD = jax.random.normal(k_u, (B, N, H, D), dtype=jnp.float64)
        u_BNHD = u_BNHD / jnp.linalg.norm(u_BNHD, axis=-1, keepdims=True)
        a_BNH = 1.0 + 0.3 * jax.random.normal(k_a, (B, N, H), dtype=jnp.float64)
        return _polar_points(a_BNH, u_BNHD, c)

    query_BNHA, key_BNHA = _near_origin(k_q), _near_origin(k_k)
    base_D = jax.random.normal(k_base, (D,), dtype=jnp.float64)
    base_D = base_D / jnp.linalg.norm(base_D)
    rays_HD = _spread_directions(k_rays, base_D, (H,), 0.3)  # one ray per head, 0.3 rad apart
    a_v_BNH = 9.0 + 0.3 * jax.random.normal(k_rad, (B, N, H), dtype=jnp.float64)
    value_BNHA = _polar_points(a_v_BNH, jnp.broadcast_to(rays_HD, (B, N, H, D)), c)

    # tau = 1, the temperature the measurements in the docstring were taken at.
    layer = HyperboloidFullAttention(
        in_dim=D + 1, out_dim=D + 1, num_heads=H, init_tau=1.0, centroid_form="variance", rngs=nnx.Rngs(0)
    )
    ref_BNA = layer._attend(query_BNHA, key_BNHA, value_BNHA, c_attn=c, c_out=c, causal=False)
    got_BNA = layer._attend(
        *(x.astype(jnp.float32) for x in (query_BNHA, key_BNHA, value_BNHA)), c_attn=c, c_out=c, causal=False
    )

    # Sanity: the scores themselves are float32-accurate, so any output gap is the aggregation's.
    w_err = float(
        jnp.max(
            jnp.abs(
                layer._attention_weights(query_BNHA.astype(jnp.float32), key_BNHA.astype(jnp.float32), c, causal=False).astype(
                    jnp.float64
                )
                - layer._attention_weights(query_BNHA, key_BNHA, c, causal=False)
            )
        )
    )
    assert w_err < 1e-5, f"softmax weights already differ by {w_err:.2e}; the scores, not the midpoint, dominate"

    dist_fn = jax.vmap(hyperboloid_f64.dist, in_axes=(0, 0, None))
    err = float(jnp.max(dist_fn(got_BNA.astype(jnp.float64).reshape(-1, D + 1), ref_BNA.reshape(-1, D + 1), c)))
    assert err < 5e-6, f"float32 head average {err:.2e} geodesic from the float64 run"


# ===================================================================
# HyperboloidFullAttention centroid_form
# ===================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("causal", [False, True])
def test_full_attention_default_centroid_form_is_gemm_bit_for_bit(dtype, causal):
    """The default aggregation is the gemm form (since 1.7.0): the default layer equals centroid_form="gemm"."""
    c_in, c_attn, c_out = 1.0, 0.5, 2.0
    x_BNA = _make_hyp_points(jax.random.PRNGKey(5), 2, 6, 7, c=c_in).astype(dtype)
    default = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0))
    explicit = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0), centroid_form="gemm")

    assert default.centroid_form == "gemm"
    out_default = default(x_BNA, c_in, c_attn=c_attn, c_out=c_out, causal=causal)
    out_explicit = explicit(x_BNA, c_in, c_attn=c_attn, c_out=c_out, causal=causal)
    assert out_default.dtype == dtype
    assert bool(jnp.array_equal(out_default, out_explicit))


@pytest.mark.parametrize(("dtype", "bound"), [(jnp.float64, 1e-11), (jnp.float32, 2e-4)], ids=["float64", "float32"])
@pytest.mark.parametrize("causal", [False, True])
def test_full_attention_gemm_centroid_matches_variance_at_moderate_radius(dtype, bound, causal):
    """``centroid_form="gemm"`` and ``"variance"`` agree when the values sit at scaled radius ~3.

    At ``a = sqrt(c) d = 3`` the GEMM normalizer's relative error ``eps cosh^2(a)`` is about 1e-5 in
    float32 and 2e-14 in float64, so the two forms must agree to rounding: tightly in float64,
    loosely in float32. Queries and keys sit near the origin and the values on a radial cloud with
    an angular spread, as in the far-value tests above; ``_attend`` is called directly so the
    projections do not move the values. Measured max gap over four seeds: 4.0e-14 (float64) and
    1.0e-5 (float32) (``logs/2026-09-30_helm-decisions/gemm_vs_variance_moderate_probe.out``).
    """
    B, N, H, D, c = 2, 16, 2, 8, 0.5
    k_q, k_k, k_base, k_dirs, k_rad = jax.random.split(jax.random.PRNGKey(7), 5)

    def _near_origin(key):
        k_u, k_a = jax.random.split(key)
        u_BNHD = jax.random.normal(k_u, (B, N, H, D), dtype=jnp.float64)
        u_BNHD = u_BNHD / jnp.linalg.norm(u_BNHD, axis=-1, keepdims=True)
        a_BNH = 1.0 + 0.3 * jax.random.normal(k_a, (B, N, H), dtype=jnp.float64)
        return _polar_points(a_BNH, u_BNHD, c)

    base_D = jax.random.normal(k_base, (D,), dtype=jnp.float64)
    base_D = base_D / jnp.linalg.norm(base_D)
    dirs_BNHD = _spread_directions(k_dirs, base_D, (B, N, H), 0.3)
    a_v_BNH = 3.0 + 0.3 * jax.random.normal(k_rad, (B, N, H), dtype=jnp.float64)
    qkv = tuple(x.astype(dtype) for x in (_near_origin(k_q), _near_origin(k_k), _polar_points(a_v_BNH, dirs_BNHD, c)))

    # tau = 1, the temperature the measurements in the docstring were taken at.
    variance = HyperboloidFullAttention(
        in_dim=D + 1, out_dim=D + 1, num_heads=H, init_tau=1.0, rngs=nnx.Rngs(0), centroid_form="variance"
    )
    gemm = HyperboloidFullAttention(
        in_dim=D + 1, out_dim=D + 1, num_heads=H, init_tau=1.0, rngs=nnx.Rngs(0), centroid_form="gemm"
    )
    out_variance_BNA = variance._attend(*qkv, c_attn=c, c_out=c, causal=causal)
    out_gemm_BNA = gemm._attend(*qkv, c_attn=c, c_out=c, causal=causal)
    assert out_gemm_BNA.dtype == dtype

    dist_fn = jax.vmap(hyperboloid_f64.dist, in_axes=(0, 0, None))
    err = float(
        jnp.max(
            dist_fn(
                out_gemm_BNA.astype(jnp.float64).reshape(-1, D + 1), out_variance_BNA.astype(jnp.float64).reshape(-1, D + 1), c
            )
        )
    )
    assert err < bound, f"gemm and variance centroids {err:.2e} geodesic apart"


def test_full_attention_rejects_invalid_centroid_form():
    with pytest.raises(ValueError, match="centroid_form"):
        HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0), centroid_form="literal")  # type: ignore[arg-type]


# ===================================================================
# HyperboloidFullAttention temperature
# ===================================================================


def _full_attention_points(key, c, dtype=jnp.float64, shape=(2, 6, 2, 5)):
    """On-sheet ``(B, N, H, D+1)`` points at curvature ``c``, spatial spread 0.5."""
    spatial = jax.random.normal(key, shape, dtype=dtype) * 0.5
    time = jnp.sqrt(jnp.sum(spatial**2, axis=-1, keepdims=True) + 1.0 / c)
    return jnp.concatenate([time, spatial], axis=-1)


def test_full_attention_init_tau():
    """Default ``tau = sqrt(out_dim - 1)`` (Hypformer), ``init_tau`` overrides it; no score bias."""
    layer = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0))
    assert float(jnp.exp(layer.log_tau[...])) == pytest.approx(np.sqrt(6.0))
    custom = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, init_tau=2.5, rngs=nnx.Rngs(0))
    assert float(jnp.exp(custom.log_tau[...])) == pytest.approx(2.5)
    # Hypformer's score bias cancels in the softmax (zero gradient), and its raw scale is replaced.
    assert not hasattr(layer, "attn_bias")
    assert not hasattr(layer, "scale")
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="init_tau"):
            HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, init_tau=bad, rngs=nnx.Rngs(0))


@pytest.mark.parametrize("c", [0.5, 2.0])
@pytest.mark.parametrize("causal", [False, True])
def test_full_attention_scores_match_float64_transcription(c, causal):
    """Scores are ``(2/c + 2<q,k>_L) / tau``, i.e. ``-d_L^2 / tau``, at ``c != 1``.

    The constant ``2/c`` cancels in the softmax, so the end-to-end reference cannot see it; the
    scores are compared directly. ``d_L^2 = -2/c - 2<q,k>_L`` is the squared Lorentzian distance,
    ``(2/c)(cosh(sqrt(c) d) - 1)`` in terms of the geodesic distance ``d``, which is checked
    against the manifold's own ``dist``.
    """
    tau = 1.7
    layer = HyperboloidFullAttention(in_dim=6, out_dim=6, num_heads=2, init_tau=tau, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    k_q, k_k = jax.random.split(jax.random.PRNGKey(3))
    query_BNHA, key_BNHA = _full_attention_points(k_q, c), _full_attention_points(k_k, c)

    got_BNHM = layer._attention_scores(query_BNHA, key_BNHA, c, causal)

    q, k = np.asarray(query_BNHA), np.asarray(key_BNHA)
    inner = -np.einsum("bnh,bmh->bnhm", q[..., 0], k[..., 0]) + np.einsum("bnhd,bmhd->bnhm", q[..., 1:], k[..., 1:])
    expected_BNHM = (2.0 / c + 2.0 * inner) / tau
    dist_fn = jax.vmap(jax.vmap(hyperboloid_f64.dist, in_axes=(None, 0, None)), in_axes=(0, None, None))
    d_NM = dist_fn(query_BNHA[0, :, 0], key_BNHA[0, :, 0], c)  # (N, M)
    squared_lorentz_dist_NM = (2.0 / c) * (np.cosh(np.sqrt(c) * np.asarray(d_NM)) - 1.0)
    assert np.allclose(expected_BNHM[0, :, 0] * tau, -squared_lorentz_dist_NM, atol=1e-10)

    assert got_BNHM.dtype == jnp.float64
    if causal:
        N = q.shape[1]
        visible_NM = np.tril(np.ones((N, N), dtype=bool))[None, :, None, :]
        assert np.all(np.asarray(got_BNHM)[~np.broadcast_to(visible_NM, got_BNHM.shape)] == -1e18)
        expected_BNHM = np.where(visible_NM, expected_BNHM, -1e18)
    assert np.allclose(np.asarray(got_BNHM), expected_BNHM, rtol=0, atol=1e-12)


def test_full_attention_log_tau_receives_gradient():
    """``log_tau`` gets a finite, nonzero gradient through the forward pass."""
    layer = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0))
    x_BNA = _make_hyp_points(jax.random.PRNGKey(4), 2, 5, 7, c=1.0)

    grads = nnx.grad(lambda m: jnp.sum(m(x_BNA, 1.0, causal=False)[..., 1:] ** 2))(layer)
    grad_log_tau = float(grads.log_tau[...])
    assert np.isfinite(grad_log_tau)
    assert grad_log_tau != 0.0


def test_full_attention_tau_stays_positive_where_raw_scale_would_turn_negative():
    """One Adam step of size 1 from ``tau = 0.5`` takes a raw scale to about -0.5; ``log_tau`` keeps it positive.

    Adam's first step moves each parameter by about ``lr * sign(grad)``. With the loss signed so
    that descent asks for a smaller ``tau``, the same step on Hypformer's raw scale (gradient
    ``dL/dtau = dL/dlog_tau / tau``) lands below zero, where the softmax flips to the farthest
    keys; on ``log_tau`` it lands at ``tau = 0.5 / e``.
    """
    init_tau, lr = 0.5, 1.0
    layer = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, init_tau=init_tau, rngs=nnx.Rngs(0))
    x_BNA = _make_hyp_points(jax.random.PRNGKey(5), 2, 5, 7, c=1.0)

    def loss_fn(model):
        return jnp.sum(model(x_BNA, 1.0, causal=False)[..., 1:] ** 2)

    grad_log_tau = float(nnx.grad(loss_fn)(layer).log_tau[...])
    assert grad_log_tau != 0.0
    sign = float(np.sign(grad_log_tau))  # signed loss: descent lowers tau

    # Hypformer's raw parameterization under the same optimizer step goes negative.
    raw_tau = jnp.asarray(init_tau, dtype=jnp.float32)
    raw_opt = optax.adam(lr)
    raw_update, _ = raw_opt.update(jnp.asarray(abs(grad_log_tau) / init_tau), raw_opt.init(raw_tau))
    assert float(optax.apply_updates(raw_tau, raw_update)) < 0.0

    optimizer = nnx.Optimizer(layer, optax.adam(lr), wrt=nnx.Param)
    optimizer.update(layer, nnx.grad(lambda model: sign * loss_fn(model))(layer))
    tau = float(jnp.exp(layer.log_tau[...]))
    assert 0.0 < tau < init_tau
    assert tau == pytest.approx(init_tau / np.e, rel=1e-4)
    assert bool(jnp.all(jnp.isfinite(layer(x_BNA, 1.0, causal=False))))


@pytest.mark.parametrize("centroid_form", ["gemm", "variance"])
def test_full_attention_bfloat16_softmax_runs_in_float32(centroid_form):
    """A bfloat16 input gets float32 scores and a float32 softmax; the weights come back in bfloat16.

    Non-vacuity: a softmax of the same scores rounded to bfloat16 gives different weights.
    """
    layer = HyperboloidFullAttention(in_dim=7, out_dim=7, num_heads=2, centroid_form=centroid_form, rngs=nnx.Rngs(0))
    x_BNA = _make_hyp_points(jax.random.PRNGKey(6), 2, 16, 7, c=1.0).astype(jnp.bfloat16)
    query_BNHA, key_BNHA, _ = layer._project_qkv(x_BNA, 1.0, 1.0)
    assert query_BNHA.dtype == jnp.bfloat16

    scores_BNHM = layer._attention_scores(query_BNHA, key_BNHA, 1.0, causal=False)
    weights_BNHM = layer._attention_weights(query_BNHA, key_BNHA, 1.0, causal=False)
    assert scores_BNHM.dtype == jnp.float32
    assert weights_BNHM.dtype == jnp.bfloat16
    assert bool(jnp.array_equal(weights_BNHM, jax.nn.softmax(scores_BNHM, axis=-1).astype(jnp.bfloat16)))
    assert not bool(jnp.array_equal(weights_BNHM, jax.nn.softmax(scores_BNHM.astype(jnp.bfloat16), axis=-1)))

    out_BNA = layer(x_BNA, 1.0, causal=False)
    assert out_BNA.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(out_BNA.astype(jnp.float32))))


@pytest.mark.parametrize("causal", [False, True])
def test_softmax_attention_bfloat16_softmax_runs_in_float32(causal):
    """HyperboloidSoftmaxAttention: bfloat16 input, float32 scores and softmax, bfloat16 weights.

    Non-vacuity: a softmax of the same scores rounded to bfloat16 gives different weights.
    """
    layer = HyperboloidSoftmaxAttention(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0))
    x_BNA = _make_hyp_points(jax.random.PRNGKey(6), 2, 16, 7, c=1.0).astype(jnp.bfloat16)
    query_BNHA, key_BNHA, _ = layer._project_qkv(x_BNA, 1.0, 1.0)
    assert query_BNHA.dtype == jnp.bfloat16
    query_spatial_BNHD, key_spatial_BNHD = query_BNHA[..., 1:], key_BNHA[..., 1:]

    scores_BNHM = layer._attention_scores(query_spatial_BNHD, key_spatial_BNHD, causal)
    weights_BNHM = layer._attention_weights(query_spatial_BNHD, key_spatial_BNHD, causal)
    assert scores_BNHM.dtype == jnp.float32
    assert weights_BNHM.dtype == jnp.bfloat16
    if causal:
        N = scores_BNHM.shape[1]
        visible_BNHM = np.broadcast_to(np.tril(np.ones((N, N), dtype=bool))[None, :, None, :], scores_BNHM.shape)
        assert np.all(np.asarray(scores_BNHM)[~visible_BNHM] == np.float32(-1e18))
        assert np.all(np.asarray(weights_BNHM.astype(jnp.float32))[~visible_BNHM] == 0.0)
    assert bool(jnp.array_equal(weights_BNHM, jax.nn.softmax(scores_BNHM, axis=-1).astype(jnp.bfloat16)))
    assert not bool(jnp.array_equal(weights_BNHM, jax.nn.softmax(scores_BNHM.astype(jnp.bfloat16), axis=-1)))

    out_BNA = layer(x_BNA, 1.0, causal=causal)
    assert out_BNA.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(out_BNA.astype(jnp.float32))))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("low_dtype", [jnp.bfloat16, jnp.float16], ids=["bfloat16", "float16"])
@pytest.mark.parametrize(("layer_cls", "centroid_form"), ATTN_VARIANTS)
def test_attention_low_precision_output_keeps_input_dtype(layer_cls, centroid_form, low_dtype, causal):
    """The output keeps a bfloat16/float16 input's dtype under the default float32 parameters.

    Compute follows the input dtype (the class docstrings), so no parameter may promote it,
    including the ``residual_proj`` of the linear and softmax variants.
    """
    kwargs = {} if centroid_form is None else {"centroid_form": centroid_form}
    layer = layer_cls(in_dim=7, out_dim=7, num_heads=2, rngs=nnx.Rngs(0), **kwargs)
    x_BNA = _make_hyp_points(jax.random.PRNGKey(6), 2, 16, 7, c=1.0).astype(low_dtype)
    out_BNA = layer(x_BNA, 1.0, causal=causal)
    assert out_BNA.dtype == low_dtype
    assert bool(jnp.all(jnp.isfinite(out_BNA.astype(jnp.float32))))


# ---------------------------------------------------------------------------
# 2.0 signatures: required arguments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["in_dim", "out_dim", "num_heads", "rngs"])
@pytest.mark.parametrize("cls", [HyperboloidLinearAttention, HyperboloidSoftmaxAttention, HyperboloidFullAttention])
def test_attention_constructor_without_required_argument_raises_type_error(cls, missing):
    kwargs = {"in_dim": 5, "out_dim": 5, "num_heads": 1, "rngs": nnx.Rngs(0)}
    del kwargs[missing]
    with pytest.raises(TypeError, match=missing):
        cls(**kwargs)


@pytest.mark.parametrize("cls", [HyperboloidLinearAttention, HyperboloidSoftmaxAttention, HyperboloidFullAttention])
def test_attention_call_needs_c_and_causal(cls):
    layer = cls(in_dim=5, out_dim=5, num_heads=1, rngs=nnx.Rngs(0))
    x_BNA = jnp.ones((1, 3, 5))
    with pytest.raises(TypeError, match="'c'"):
        layer(x_BNA, causal=False)
    with pytest.raises(TypeError, match="causal"):
        layer(x_BNA, 1.0)
    with pytest.raises(TypeError):
        cls(5, 5, 1, rngs=nnx.Rngs(0))  # keyword-only


@pytest.mark.parametrize("cls", [HyperboloidLinearAttention, HyperboloidSoftmaxAttention, HyperboloidFullAttention])
def test_attention_private_methods_need_causal(cls):
    """The internal ``_attend``/``_attention_scores``/``_attention_weights`` have no ``causal`` default either.

    A direct caller (a test, a subclass) that forgets it must get a ``TypeError``, not
    attention that sees the future.
    """
    layer = cls(in_dim=5, out_dim=5, num_heads=1, rngs=nnx.Rngs(0))
    points_BNHA = _make_hyp_points(jax.random.PRNGKey(0), 1, 3, 5, c=1.0)[:, :, None, :]  # (1, 3, 1, 5)
    with pytest.raises(TypeError, match="causal"):
        layer._attend(points_BNHA, points_BNHA, points_BNHA, c_attn=1.0, c_out=1.0)
    if cls is HyperboloidLinearAttention:
        return
    # The softmax attention's private scores take spatial parts and no curvature.
    args = (
        (points_BNHA[..., 1:], points_BNHA[..., 1:]) if cls is HyperboloidSoftmaxAttention else (points_BNHA, points_BNHA, 1.0)
    )
    for method in (layer._attention_scores, layer._attention_weights):
        with pytest.raises(TypeError, match="causal"):
            method(*args)
