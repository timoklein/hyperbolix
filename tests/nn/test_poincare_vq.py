"""Tests for the Poincaré-ball vector quantization layers.

Implements the verification harness from the porting brief
(``vqvae_nnx/hyperbolix-port.md``):

* **batch-independence** — every per-token op must be vmapped; quantizing a
  1-row slice must match the corresponding row of the full batch (GOTCHA #1);
* **shape / dtype contract** — every output is in the layer's ``dtype`` (the compute dtype; the
  input's when it is None), indices are int (GOTCHA #2);
* **manifold membership** — lifted points and codebook rows lie on the ball;
* **gradient routing** — the load-bearing checks. For the EMA embedding layer
  the codebook is a *buffer* and receives no gradient (only the commitment loss
  reaches the encoder); for the MLR layer the STE sits on the categorical weights
  so the MLR ``kernel``/``bias`` *do* receive gradient (a regression guard against
  the silent "STE on z_q" bug);
* **train/eval determinism** — two eval forwards with different RNG agree, train
  forwards differ (GOTCHA #3);
* **EMA update** — codes move toward their assigned points, empty codes are kept,
  dead-code revival fires;
* **weighted-gyromidpoint helper** — idempotence, on-ball, empty-row safety.

Dimension key:
  N: tokens     C: code dim     K: num codes
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from hyperbolix.manifolds import Poincare
from hyperbolix.nn import PoincareVQEmbedding, PoincareVQMLR, PoincareVQOutput, poincare_weighted_midpoint

DTYPES = [jnp.float32, jnp.float64]


def _tol(dtype: jnp.dtype) -> tuple[float, float]:
    """(atol, rtol) matching the project's conftest tolerances."""
    return (4e-3, 4e-3) if dtype == jnp.float32 else (1e-7, 1e-7)


def _inputs(seed: int, n: int, dim: int, dtype: jnp.dtype, scale: float = 0.3) -> jax.Array:
    """Random encoder tangent vectors (mid-ball after expmap_0)."""
    return jax.random.normal(jax.random.key(seed), (n, dim), dtype=dtype) * scale


def _all_on_ball(manifold: Poincare, pts: jax.Array, c: float) -> jax.Array:
    return jax.vmap(lambda p: manifold.is_in_manifold(p, c))(pts).all()


def _ball_dist_matrix(x_NC: np.ndarray, y_KC: np.ndarray, c: float) -> np.ndarray:
    """Independent NumPy Poincaré geodesic distance matrix (N, K).

    ``d_c(x, y) = (1/√c)·arccosh(1 + 2c‖x-y‖² / ((1-c‖x‖²)(1-c‖y‖²)))`` — the
    arccosh form of the ball metric, transcribed from the definition rather than
    routed through ``manifold.dist``. Agrees with ``dist_0(x) = (2/√c)·artanh(√c‖x‖)``
    at y = 0, which is the normalization this library uses.
    """
    x = np.asarray(x_NC, dtype=np.float64)
    y = np.asarray(y_KC, dtype=np.float64)
    diff_sq_NK = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    denom_NK = (1.0 - c * np.sum(x**2, axis=-1))[:, None] * (1.0 - c * np.sum(y**2, axis=-1))[None, :]
    return np.arccosh(1.0 + 2.0 * c * diff_sq_NK / denom_NK) / np.sqrt(c)


# --------------------------------------------------------------------------- #
# poincare_weighted_midpoint helper
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_weighted_midpoint_idempotent(dtype, dim, c):
    """Midpoint of N copies of a point returns that point (the ½⊗ gyro identity)."""
    manifold = Poincare(dtype=dtype)
    atol, rtol = _tol(dtype)
    p = manifold.expmap_0(jax.random.normal(jax.random.key(0), (dim,), dtype=dtype) * 0.3, c)
    points_MC = jnp.broadcast_to(p, (5, dim))
    weights_NM = jnp.ones((1, 5), dtype=dtype)
    mid = poincare_weighted_midpoint(points_MC, weights_NM, c)
    assert mid.shape == (1, dim)
    assert jnp.allclose(mid[0], p, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_weighted_midpoint_on_ball(dtype, dim, c):
    """Distinct points + random non-negative weights → midpoints on the ball."""
    manifold = Poincare(dtype=dtype)
    pts = jax.vmap(manifold.expmap_0, in_axes=(0, None))(_inputs(1, 6, dim, dtype), c)
    weights = jax.random.uniform(jax.random.key(2), (4, 6), dtype=dtype)
    mids = poincare_weighted_midpoint(pts, weights, c)
    assert mids.shape == (4, dim)
    assert jnp.isfinite(mids).all()
    assert _all_on_ball(manifold, mids, c)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
def test_weighted_midpoint_empty_row_is_origin(dtype, dim):
    """An all-zero weight row maps to the origin without 0/0 NaNs.

    Curvature is fixed: the empty-row branch short-circuits before any
    curvature-dependent arithmetic, so a c axis only duplicates items.
    """
    c = 1.0
    manifold = Poincare(dtype=dtype)
    atol, _ = _tol(dtype)
    pts = jax.vmap(manifold.expmap_0, in_axes=(0, None))(_inputs(3, 6, dim, dtype), c)
    mid = poincare_weighted_midpoint(pts, jnp.zeros((1, 6), dtype=dtype), c)
    assert jnp.isfinite(mid).all()
    assert jnp.allclose(mid[0], jnp.zeros((dim,), dtype=dtype), atol=atol)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_weighted_midpoint_jit(dtype, c):
    manifold = Poincare(dtype=dtype)
    pts = jax.vmap(manifold.expmap_0, in_axes=(0, None))(_inputs(4, 6, 5, dtype), c)
    weights = jax.random.uniform(jax.random.key(5), (3, 6), dtype=dtype)
    fn = jax.jit(lambda p, w: poincare_weighted_midpoint(p, w, c))
    assert jnp.isfinite(fn(pts, weights)).all()


def _ball_point_at(a: float, direction: np.ndarray, c: float, dtype) -> jax.Array:
    """Ball point at scaled radius ``a`` (√c·d(0, x) = a) along ``direction``."""
    u = np.asarray(direction, np.float64)
    return jnp.asarray(np.tanh(a / 2) / np.sqrt(c) * u / np.linalg.norm(u), dtype=dtype)


@pytest.mark.parametrize("a", [9.0, 11.0])
def test_weighted_midpoint_far_identical_points_f32(a, on_gpu):
    """float32, c = 1: the midpoint of 4 copies of a point at scaled radius a is that point, and the
    radial derivative is 1.

    v1.5.2 formed the Klein mean and called ``proj`` on it before ``½ ⊗``; a float32 Klein point
    cannot hold more than half the ball's radius, so every midpoint past a ≈ 6.32 landed at 6.3233
    with a zero radial gradient.

    The radius bound is 2e-3 on CPU and 4e-3 on a GPU: the A100's float32 rounding near the chart's ceiling
    gives 2.513e-3 at a = 11 (1.6.0 gives the same value there).
    """
    c, dtype = 1.0, jnp.float32
    manifold = Poincare(dtype=dtype)
    u_C = np.random.default_rng(0).standard_normal(5)
    weights_1M = jnp.ones((1, 4), dtype=dtype)

    def mid_radius(t):
        x_C = manifold.expmap_0(t * jnp.asarray(u_C / np.linalg.norm(u_C), dtype), c)  # scaled radius 2t
        mid_C = poincare_weighted_midpoint(jnp.broadcast_to(x_C, (4, 5)), weights_1M, c)[0]
        return manifold.dist_0(mid_C, c)

    t = jnp.asarray(a / 2, dtype)
    assert abs(float(mid_radius(t)) - a) < (4e-3 if on_gpu else 2e-3), float(mid_radius(t))
    assert abs(float(jax.grad(mid_radius)(t)) - 2.0) < 2e-2, float(jax.grad(mid_radius)(t))


@pytest.mark.parametrize("c", [0.3, 1.0])
def test_weighted_midpoint_is_the_lorentz_centroid_f64(c, on_gpu):
    """float64: the weighted gyromidpoint equals the Lorentz centroid of the lifted points
    (``hyperboloid_to_poincare(hyperboloid_midpoint(...))``) to 1e-12, for clouds out to scaled radius 9
    with zero weights in some rows. float32 agrees with that float64 result to 5e-4 in distance:
    rounding a point at radius 9 to float32 alone moves it by up to λ·eps·‖x‖ ≈ 2.4e-4. On a GPU the
    float32 bound is 1e-3: the A100 gives 6.146e-4 at c = 0.3 (1.6.0 gives the same value there)."""
    from hyperbolix.manifolds.isometry_mappings import hyperboloid_to_poincare, poincare_to_hyperboloid
    from hyperbolix.nn import hyperboloid_midpoint

    rng = np.random.default_rng(1)
    radii_M = np.array([0.0, 0.5, 2.0, 5.0, 7.0, 8.5, 9.0])
    points64_MC = jnp.stack([_ball_point_at(a, rng.standard_normal(4), c, jnp.float64) for a in radii_M])
    w_NM = rng.uniform(0.0, 1.0, (4, radii_M.size))
    w_NM[1, :3] = 0.0
    w_NM[2] = 0.0
    w_NM[2, -1] = 1.0  # a single far point
    w_NM = w_NM / w_NM.sum(axis=1, keepdims=True)
    weights64_NM = jnp.asarray(w_NM)

    manifold64 = Poincare(dtype=jnp.float64)
    got_NC = poincare_weighted_midpoint(points64_MC, weights64_NM, c)
    lifted_MA = jax.vmap(poincare_to_hyperboloid, in_axes=(0, None))(points64_MC, c)
    ref_NC = jax.vmap(hyperboloid_to_poincare, in_axes=(0, None))(hyperboloid_midpoint(lifted_MA, weights64_NM, c), c)
    dist_N = jax.vmap(manifold64.dist, in_axes=(0, 0, None))(got_NC, ref_NC, c)
    assert float(jnp.max(dist_N)) < 1e-12, dist_N

    got32_NC = poincare_weighted_midpoint(points64_MC.astype(jnp.float32), weights64_NM.astype(jnp.float32), c)
    dist32_N = jax.vmap(manifold64.dist, in_axes=(0, 0, None))(got32_NC.astype(jnp.float64), ref_NC, c)
    assert float(jnp.max(dist32_N)) < (1e-3 if on_gpu else 5e-4), dist32_N


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_segment_midpoint_matches_the_dense_one_hot_midpoint(dtype):
    """The VQ update's segment-sum midpoint equals ``poincare_weighted_midpoint`` with the one-hot
    weights, to rounding: a far tight cluster (scaled radius 9), a spread cloud, a single point
    and an empty segment (the origin)."""
    from hyperbolix.nn.poincare_batchnorm import _poincare_segment_midpoint

    c = 1.0
    manifold = Poincare(dtype=dtype)
    rng = np.random.default_rng(3)
    direction = rng.standard_normal(4)
    far_MC = [_ball_point_at(9.0, direction + 1e-3 * rng.standard_normal(4), c, dtype) for _ in range(5)]
    spread_MC = [_ball_point_at(a, rng.standard_normal(4), c, dtype) for a in (0.0, 1.0, 3.0, 6.0)]
    single_MC = [_ball_point_at(4.0, rng.standard_normal(4), c, dtype)]
    points_MC = jnp.stack(far_MC + spread_MC + single_MC)
    ids_M = jnp.asarray([0] * 5 + [1] * 4 + [3], dtype=jnp.int32)  # segment 2 is empty
    dense_KC = poincare_weighted_midpoint(points_MC, jax.nn.one_hot(ids_M, 4, dtype=dtype).T, c)
    seg_KC = _poincare_segment_midpoint(points_MC, ids_M, 4, manifold, c)
    assert seg_KC.dtype == dtype
    assert jnp.array_equal(seg_KC[2], jnp.zeros(4, dtype))
    dist_K = jax.vmap(manifold.dist, in_axes=(0, 0, None))(seg_KC, dense_KC, c)
    assert float(jnp.max(dist_K)) < (2e-4 if dtype == jnp.float32 else 1e-12), dist_K


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("beta", [0.0, 0.5, 0.99, 1.0])
def test_pair_midpoint_matches_the_two_point_weighted_midpoint(dtype, beta):
    """The VQ EMA blend's row-wise pair midpoint equals ``poincare_weighted_midpoint`` of each pair
    ``{x_k, y_k}`` with the weights ``(β, 1-β)`` (the blend before 1.7, under ``vmap``) to rounding, and keeps
    the fixed point ``blend(x, x) = x``: pairs at the origin, far pairs (scaled radius 9, opposite and nearby
    directions), and one point at the origin with one far out."""
    from hyperbolix.nn.poincare_batchnorm import _poincare_pair_midpoint

    c = 1.0
    manifold = Poincare(dtype=dtype)
    rng = np.random.default_rng(4)
    u_C, v_C = rng.standard_normal(4), rng.standard_normal(4)
    x_KC = jnp.stack(
        [_ball_point_at(a, u_C, c, dtype) for a in (0.0, 1.0, 9.0, 9.0, 0.0, 5.0)]
        + [_ball_point_at(a, rng.standard_normal(4), c, dtype) for a in rng.uniform(0.0, 8.0, 6)]
    )
    y_KC = jnp.stack(
        [_ball_point_at(a, w, c, dtype) for a, w in ((0.0, v_C), (2.0, v_C), (9.0, -u_C), (9.0, u_C + 1e-3 * v_C))]
        + [_ball_point_at(9.0, v_C, c, dtype), _ball_point_at(5.0, u_C, c, dtype)]
        + [_ball_point_at(a, rng.standard_normal(4), c, dtype) for a in rng.uniform(0.0, 8.0, 6)]
    )
    weights_12 = jnp.asarray([[beta, 1.0 - beta]], dtype)
    reference_KC = jax.vmap(lambda x_C, y_C: poincare_weighted_midpoint(jnp.stack([x_C, y_C]), weights_12, c)[0])(x_KC, y_KC)
    got_KC = _poincare_pair_midpoint(x_KC, y_KC, jnp.asarray(beta, dtype), manifold, c)
    assert got_KC.dtype == dtype
    dist_K = jax.vmap(manifold.dist, in_axes=(0, 0, None))(got_KC, reference_KC, c)
    assert float(jnp.max(dist_K)) < (2e-4 if dtype == jnp.float32 else 1e-12), dist_K
    # x_5 = y_5 (radius 5 along u): the fixed point holds to rounding.
    assert float(manifold.dist(got_KC[5], x_KC[5], c)) < (2e-4 if dtype == jnp.float32 else 1e-12)


def test_ema_update_memory_is_linear_in_points():
    """The EMA update's compiled temporary memory stays O(N·C + N·K): no (K, N, C) deviation tensor,
    which is 128 MiB at K = 256, N = 4096, C = 32 in float32 (the dense midpoint form)."""
    K, N, C = 256, 4096, 32
    vq = PoincareVQEmbedding(num_codes=K, dim=C, rngs=nnx.Rngs(0), dtype=jnp.float32)
    graphdef, state = nnx.split(vq)
    z_NC = _inputs(0, N, C, jnp.float32)
    idx_N = jax.random.randint(jax.random.key(1), (N,), 0, K)

    def ema(state, z_NC, idx_N):
        layer = nnx.merge(graphdef, state)
        layer.ema_update(z_NC, idx_N, 1.0)
        return nnx.state(layer)

    analysis = jax.jit(ema).lower(state, z_NC, idx_N).compile().memory_analysis()
    if analysis is None:
        pytest.skip("backend reports no memory analysis")
    assert analysis.temp_size_in_bytes < 32 * 2**20, analysis.temp_size_in_bytes


def test_weighted_midpoint_memory_is_bounded_for_many_rows():
    """``poincare_weighted_midpoint`` with many weight rows (the docstring's (num_codes, M) one-hot
    use): the Klein deviations are taken in row blocks, so the compiled temporary memory stays far
    below the (N, M, C) tensor, which is 1 GiB at N = 512, M = 8192, C = 64 in float32 (v1.5.2's
    GEMM form needed 2 MiB). Forward and gradient."""
    N, M, C = 512, 8192, 64
    points_MC = jax.ShapeDtypeStruct((M, C), jnp.float32)
    weights_NM = jax.ShapeDtypeStruct((N, M), jnp.float32)

    def fwd(p, w):
        return poincare_weighted_midpoint(p, w, 1.0)

    def grad(p, w):
        return jax.grad(lambda p, w: jnp.sum(fwd(p, w)), argnums=(0, 1))(p, w)

    for fn in (fwd, grad):
        analysis = jax.jit(fn).lower(points_MC, weights_NM).compile().memory_analysis()
        if analysis is None:
            pytest.skip("backend reports no memory analysis")
        assert analysis.temp_size_in_bytes < 256 * 2**20, (fn.__name__, analysis.temp_size_in_bytes)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_weighted_midpoint_row_blocks_match_the_dense_form(dtype, monkeypatch):
    """Row blocks (forced by a tiny element budget, block size 3 with a remainder row) give the
    dense form's midpoints and gradients to rounding."""
    from hyperbolix.nn import poincare_batchnorm

    c = 1.0
    rng = np.random.default_rng(5)
    points_MC = jnp.stack([_ball_point_at(a, rng.standard_normal(4), c, dtype) for a in (0.5, 2.0, 5.0, 8.0, 9.0, 3.0)])
    weights_NM = jnp.asarray(rng.uniform(0.0, 1.0, (7, 6)), dtype).at[2].set(0.0)

    def run(p, w):
        return poincare_weighted_midpoint(p, w, c)

    def loss(p, w):
        return jnp.sum(jnp.sin(run(p, w)))

    dense_NC = run(points_MC, weights_NM)
    dense_grads = jax.grad(loss, argnums=(0, 1))(points_MC, weights_NM)
    monkeypatch.setattr(poincare_batchnorm, "_MIDPOINT_DEVIATION_BUDGET", 3 * 6 * 4)
    block_NC = run(points_MC, weights_NM)
    block_grads = jax.grad(loss, argnums=(0, 1))(points_MC, weights_NM)
    tol = 2e-6 if dtype == jnp.float32 else 1e-13
    assert jnp.allclose(block_NC, dense_NC, rtol=tol, atol=tol), jnp.max(jnp.abs(block_NC - dense_NC))
    for gb, gd in zip(block_grads, dense_grads, strict=True):
        scale = float(jnp.max(jnp.abs(gd)))
        assert jnp.allclose(gb, gd, rtol=0.0, atol=tol * max(1.0, scale)), jnp.max(jnp.abs(gb - gd))


def _assert_matches_central_differences(f, x, h=1e-6, atol=1e-7):
    """jacrev of a float64 function against central differences in every input coordinate."""
    jac = np.asarray(jax.jacrev(f)(x))
    flat = np.asarray(x).reshape(-1)
    fd = np.zeros((*jac.shape[: jac.ndim - np.ndim(x)], flat.size))
    for i in range(flat.size):
        step = np.zeros_like(flat)
        step[i] = h
        step_x = jnp.asarray(step.reshape(np.shape(x)), jnp.float64)
        fd[..., i] = (np.asarray(f(x + step_x)) - np.asarray(f(x - step_x))) / (2 * h)
    assert np.allclose(jac.reshape(fd.shape), fd, rtol=0.0, atol=atol), np.max(np.abs(jac.reshape(fd.shape) - fd))


@pytest.mark.parametrize("form", ["variance", "gemm"])
def test_weighted_midpoint_derivatives_match_central_differences(form):
    """float64 jacrev against central differences w.r.t. the points at an all-origin cloud and at a
    cloud of coincident points, w.r.t. the weights, and w.r.t. c at c = 0 (reachable with
    ``LearnableCurvature(init_c=0.0, parameterization="identity")``). On coincident points rounding
    may let ``form="gemm"`` take its floor, whose first derivative is exact there; at c = 0 it must not
    take it, because the floor lacks the spread term's c-derivative."""
    dtype = jnp.float64
    rng = np.random.default_rng(2)
    weights_NM = jnp.asarray(rng.uniform(0.2, 1.0, (2, 4)))

    def mid_of_points(c):
        return lambda p_MC: poincare_weighted_midpoint(p_MC, weights_NM, c, centroid_form=form)

    _assert_matches_central_differences(mid_of_points(1.0), jnp.zeros((4, 3), dtype))  # origin cloud
    coincident_MC = jnp.broadcast_to(_ball_point_at(2.0, rng.standard_normal(3), 1.0, dtype), (4, 3))
    _assert_matches_central_differences(mid_of_points(1.0), coincident_MC)
    cloud_MC = jnp.stack([_ball_point_at(a, rng.standard_normal(3), 0.5, dtype) for a in (0.3, 1.0, 2.0, 3.0)])
    _assert_matches_central_differences(lambda w: poincare_weighted_midpoint(cloud_MC, w, 0.5, centroid_form=form), weights_NM)
    _assert_matches_central_differences(
        lambda c: poincare_weighted_midpoint(cloud_MC, weights_NM, c, centroid_form=form), jnp.asarray(0.0, dtype)
    )


@pytest.mark.parametrize("form", ["variance", "gemm"])
def test_weighted_midpoint_computes_in_the_points_dtype(form):
    """float32 points with float64 weights and c give a float32 midpoint (the points' dtype decides),
    equal to the result from float32 inputs; float64 points give a float64 midpoint."""
    pts64 = jax.vmap(Poincare(dtype=jnp.float64).expmap_0, in_axes=(0, None))(_inputs(6, 5, 3, jnp.float64), 1.0)
    w64 = jax.random.uniform(jax.random.key(7), (2, 5), dtype=jnp.float64)
    got = poincare_weighted_midpoint(pts64.astype(jnp.float32), w64, jnp.asarray(1.0, jnp.float64), centroid_form=form)
    assert got.dtype == jnp.float32
    ref = poincare_weighted_midpoint(pts64.astype(jnp.float32), w64.astype(jnp.float32), 1.0, centroid_form=form)
    assert jnp.array_equal(got, ref)
    assert poincare_weighted_midpoint(pts64, w64, 1.0, centroid_form=form).dtype == jnp.float64


# --------------------------------------------------------------------------- #
# poincare_weighted_midpoint(centroid_form="gemm"): S² from the contractions, floored where it is rounding
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_weighted_midpoint_variance_form_is_the_default(dtype):
    """``form="variance"`` is the call without ``form``, bit for bit, in value and gradient."""
    c = 1.0
    rng = np.random.default_rng(11)
    points_MC = jnp.stack([_ball_point_at(a, rng.standard_normal(4), c, dtype) for a in (0.5, 2.0, 5.0, 8.0, 9.0)])
    weights_NM = jnp.asarray(rng.uniform(0.0, 1.0, (3, 5)), dtype).at[1].set(0.0)

    def loss(p, w, **kw):
        return jnp.sum(jnp.sin(poincare_weighted_midpoint(p, w, c, **kw)))

    base = (
        poincare_weighted_midpoint(points_MC, weights_NM, c),
        *jax.grad(loss, argnums=(0, 1))(points_MC, weights_NM),
    )
    named = (
        poincare_weighted_midpoint(points_MC, weights_NM, c, centroid_form="variance"),
        *jax.grad(lambda p, w: loss(p, w, centroid_form="variance"), argnums=(0, 1))(points_MC, weights_NM),
    )
    for got, ref in zip(named, base, strict=True):
        assert jnp.array_equal(got, ref)


def test_weighted_midpoint_rejects_an_unknown_form():
    with pytest.raises(ValueError, match="form must be"):
        poincare_weighted_midpoint(jnp.zeros((2, 3)), jnp.ones((1, 2)), 1.0, centroid_form="literal")


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_weighted_midpoint_gemm_matches_variance_near_the_origin(dtype, c):
    """Points within scaled radius 3: nothing cancels, so ``"gemm"`` is ``"variance"`` to rounding
    (rows of spread points, one-hot rows, an empty row)."""
    manifold = Poincare(dtype=dtype)
    rng = np.random.default_rng(12)
    points_MC = jnp.stack([_ball_point_at(a, rng.standard_normal(5), c, dtype) for a in rng.uniform(0.0, 3.0, 7)])
    w_NM = rng.uniform(0.0, 1.0, (5, 7))
    w_NM[1] = 0.0
    w_NM[2] = np.eye(7)[3]
    weights_NM = jnp.asarray(w_NM, dtype)
    gemm_NC = poincare_weighted_midpoint(points_MC, weights_NM, c, centroid_form="gemm")
    var_NC = poincare_weighted_midpoint(points_MC, weights_NM, c, centroid_form="variance")
    dist_N = jax.vmap(manifold.dist, in_axes=(0, 0, None))(gemm_NC, var_NC, c)
    assert float(jnp.max(dist_N)) < (1e-5 if dtype == jnp.float32 else 1e-12), dist_N


def _far_layout(kind: str, t, u_GC):
    """Ball points at scaled radius 2t (c = 1) along the rows of ``u_GC``, and the weight rows.

    ``coincident``: 4 copies of each of the G directions, each row a softmax over one group (zero elsewhere).
    ``one-hot``: one point per direction, row n one-hot on point n.
    """
    manifold = Poincare(dtype=jnp.float32)
    num_groups = u_GC.shape[0]
    x_GC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(t * u_GC, 1.0)  # scaled radius 2t
    if kind == "one-hot":
        return x_GC, jnp.eye(num_groups, dtype=jnp.float32)
    points_MC = jnp.repeat(x_GC, 4, axis=0)  # (4G, C), bit-identical copies
    logits_NM = jnp.asarray(np.random.default_rng(13).standard_normal((num_groups, 4 * num_groups)), jnp.float32)
    own_NM = jnp.repeat(jnp.eye(num_groups, dtype=bool), 4, axis=1)
    return points_MC, jax.nn.softmax(jnp.where(own_NM, logits_NM, -jnp.inf), axis=-1)


def _unfloored_gemm_and_floor_rows(points_MC, weights_NM, manifold, c):
    """The ``"gemm"`` midpoint with ``S² = |D² - c‖A‖²|`` (no floor), and the rows where the floor exceeds that value."""
    from hyperbolix.nn.poincare_batchnorm import _gemm_spread_sq_terms, _midpoint_from_spread, _weighted_moments

    moments = _weighted_moments(points_MC, weights_NM, manifold, c)
    w_NM, _, inv_gamma_M, _, numerator_NC, denom_N, c_arr, scale_N, _ = moments
    raw_N, floor_N = _gemm_spread_sq_terms(w_NM, inv_gamma_M, numerator_NC, denom_N, c_arr, scale_N)
    plain_NC = _midpoint_from_spread(numerator_NC, denom_N, jnp.sqrt(jnp.abs(raw_N)), manifold, c_arr)
    return plain_NC, raw_N < floor_N


def _outward_excess(got_NC, ref_NC, c):
    """Largest ``d(0, got) - d(0, ref)`` over rows, in float64: how far past the float64 midpoint a result lies."""
    manifold64 = Poincare(dtype=jnp.float64)
    dist0 = jax.vmap(manifold64.dist_0, in_axes=(0, None))
    return float(jnp.max(dist0(got_NC.astype(jnp.float64), c) - dist0(ref_NC, c)))


@pytest.mark.parametrize("kind", ["coincident", "one-hot"])
@pytest.mark.parametrize("a", [8.0, 10.0])
def test_weighted_midpoint_gemm_floor_is_exact_on_coincident_points_far_out_f32(kind, a, on_gpu):
    """float32, c = 1, scaled radius 8 and 10, rows whose weight sits on coincident points or on one point (8
    directions in dimension 5). There ``D² - c‖A‖²`` is rounding noise of about eps·D² (eps·cosh²(a): 0.26 at
    a = 8, 14 at a = 10) around the true ``(Σw)²``, and the floor ``D·Σ w/gamma`` equals the true value.

    - Rows where the noise falls below the floor take it: the float64 midpoint within 5e-3 and the exact radial
      derivative 2 within 2e-2 (measured 1.4e-3 and 3.2e-3 at a = 10).
    - Every other row is the unfloored GEMM value bit for bit, so no row lies past the float64 midpoint by more
      than 5e-3; the unfloored GEMM value lies up to 0.14 (a = 8) and 2.6 (a = 10) past it.
    """
    u_GC = np.random.default_rng(14).standard_normal((8, 5))
    u_GC = jnp.asarray(u_GC / np.linalg.norm(u_GC, axis=-1, keepdims=True), jnp.float32)
    manifold32, manifold64 = Poincare(dtype=jnp.float32), Poincare(dtype=jnp.float64)
    t = jnp.asarray(a / 2, jnp.float32)

    def radii_N(t):
        points_MC, weights_NM = _far_layout(kind, t, u_GC)
        mid_NC = poincare_weighted_midpoint(points_MC, weights_NM, 1.0, centroid_form="gemm")
        return jax.vmap(manifold32.dist_0, in_axes=(0, None))(mid_NC, 1.0)

    points_MC, weights_NM = _far_layout(kind, t, u_GC)
    got_NC = poincare_weighted_midpoint(points_MC, weights_NM, 1.0, centroid_form="gemm")
    ref_NC = poincare_weighted_midpoint(points_MC.astype(jnp.float64), weights_NM.astype(jnp.float64), 1.0)
    plain_NC, floored_N = _unfloored_gemm_and_floor_rows(points_MC, weights_NM, manifold32, 1.0)
    dist_N = jax.vmap(manifold64.dist, in_axes=(0, 0, None))(got_NC.astype(jnp.float64), ref_NC, 1.0)
    slope_err_N = jnp.abs(jax.jacfwd(radii_N)(t) - 2.0)

    # How many rows' GEMM noise falls below the floor is itself rounding: CPU 4 or 5 of 8 rows. On an A100 the count
    # varies between processes, 2 to 6 of 8 (2 for [8.0-coincident] and [8.0-one-hot] in some processes), while every
    # assertion on the floored rows below held; a GPU run requires one floored row, so those assertions still run.
    assert int(jnp.sum(floored_N)) >= (1 if on_gpu else 3), floored_N
    assert float(jnp.max(jnp.where(floored_N, dist_N, 0.0))) < 5e-3, dist_N
    assert float(jnp.max(jnp.where(floored_N, slope_err_N, 0.0))) < 2e-2, slope_err_N
    assert jnp.array_equal(got_NC[~floored_N], plain_NC[~floored_N])
    assert _outward_excess(got_NC, ref_NC, 1.0) < 5e-3
    assert _outward_excess(plain_NC, ref_NC, 1.0) > 0.1  # the check has teeth: measured 0.14 and 2.6


def test_weighted_midpoint_gemm_floor_bounds_the_outward_error_of_tight_groups_f32():
    """float32, c = 1: groups of 4 points within geodesic distance 0.1 of 8 centres at scaled radius 10, each
    row a softmax over one group. The floor drops only the group's own spread term, so no midpoint lies past the
    float64 one by more than 1e-2 (measured 2.9e-3); the unfloored GEMM value lies up to 2.6 past it. Rows that
    keep the GEMM value keep its inward error (up to 1.4 here)."""
    c, a, spread = 1.0, 10.0, 0.1
    manifold32, manifold64 = Poincare(dtype=jnp.float32), Poincare(dtype=jnp.float64)
    rng = np.random.default_rng(15)
    centres_GC = np.stack([_ball_point_at(a, rng.standard_normal(5), c, jnp.float64) for _ in range(8)])
    offsets_GKC = np.stack(
        [
            [_ball_point_at(spread * rng.uniform(0.5, 1.0), rng.standard_normal(5), c, jnp.float64) for _ in range(4)]
            for _ in range(8)
        ]
    )
    add = jax.vmap(jax.vmap(lambda x, y: manifold64.addition(x, y, c), in_axes=(None, 0)))
    points_MC = jnp.asarray(add(jnp.asarray(centres_GC), jnp.asarray(offsets_GKC)).reshape(32, 5), jnp.float32)
    points_MC = jax.vmap(manifold32.proj, in_axes=(0, None))(points_MC, c)
    own_NM = np.repeat(np.eye(8, dtype=bool), 4, axis=1)
    weights_NM = jax.nn.softmax(jnp.where(own_NM, jnp.asarray(rng.standard_normal((8, 32)), jnp.float32), -jnp.inf), axis=-1)

    got_NC = poincare_weighted_midpoint(points_MC, weights_NM, c, centroid_form="gemm")
    ref_NC = poincare_weighted_midpoint(points_MC.astype(jnp.float64), weights_NM.astype(jnp.float64), c)
    plain_NC, floored_N = _unfloored_gemm_and_floor_rows(points_MC, weights_NM, manifold32, c)
    assert bool(jnp.any(floored_N)), floored_N
    assert _outward_excess(got_NC, ref_NC, c) < 1e-2
    assert _outward_excess(plain_NC, ref_NC, c) > 0.5


def test_weighted_midpoint_gemm_takes_no_floor_for_negative_weights_or_nonpositive_c():
    """The floor ``D·Σ w/gamma`` bounds ``S²`` from below only for ``c > 0`` and rows without a negative weight.
    Elsewhere ``"gemm"`` returns the unfloored GEMM value bit for bit, at inputs where the floor exceeds it
    (mpmath: S² = 1.88 against the floor 3.20 for the weights (1, -0.4, 1) at c = 1; 3.26 against 9.65 on the
    ``Stereographic`` sphere c = -1), so taking it would move the midpoint. At c = 0 the two agree exactly."""
    from hyperbolix.manifolds import Stereographic

    manifold = Stereographic(dtype=jnp.float64)
    signed_points_MC = jnp.asarray([[0.3, 0.0], [-0.6, 0.2], [0.0, 0.7]])
    signed_weights_NM = jnp.asarray([[1.0, -0.4, 1.0], [1.0, 0.0, 1.0]])
    sphere_points_MC = jnp.asarray([[0.5, 0.0], [-0.5, 0.0], [0.0, 0.7]])
    for points_MC, weights_NM, c, floored_rows in (
        (signed_points_MC, signed_weights_NM, 1.0, [True, False]),
        (sphere_points_MC, jnp.ones((1, 3)), -1.0, [True]),
        (sphere_points_MC, jnp.ones((1, 3)), 0.0, [False]),
    ):
        got_NC = poincare_weighted_midpoint(points_MC, weights_NM, c, centroid_form="gemm")
        plain_NC, below_floor_N = _unfloored_gemm_and_floor_rows(points_MC, weights_NM, manifold, c)
        assert below_floor_N.tolist() == floored_rows, (c, below_floor_N)
        assert jnp.array_equal(got_NC[jnp.asarray(floored_rows)], plain_NC[jnp.asarray(floored_rows)]), c
        var_NC = poincare_weighted_midpoint(points_MC, weights_NM, c)
        assert jnp.allclose(got_NC, var_NC, rtol=0.0, atol=1e-12), (c, got_NC, var_NC)


def test_weighted_midpoint_gemm_second_derivatives_match_central_differences():
    """float64, ``form="gemm"``: the mixed second derivative in c and the points and the second derivative in c,
    at c = 0 (only the GEMM value is used there) and at c = 1e-6 (c -> 0+), on a spread cloud and on coincident
    points; the second derivative in the points at the all-origin cloud (floor and GEMM value tie, and the tie
    keeps the GEMM value) and on the spread cloud at c = 1e-6; first derivatives in c and the points at c = 1e-6.
    jacrev against central differences of jacrev.

    Not covered, because it does not hold: on coincident points away from the origin, rows where rounding takes
    the floor get the floor's second derivative in the points, which misses the spread term's (its value and
    first derivative there are 0, its second derivative is not)."""
    dtype = jnp.float64
    rng = np.random.default_rng(2)
    weights_NM = jnp.asarray(rng.uniform(0.2, 1.0, (2, 4)))
    cloud_MC = jnp.stack([_ball_point_at(a, rng.standard_normal(3), 1.0, dtype) for a in (0.3, 1.0, 2.0, 3.0)])
    coincident_MC = jnp.broadcast_to(_ball_point_at(2.0, rng.standard_normal(3), 1.0, dtype), (4, 3))

    def mid(p_MC, c):
        return poincare_weighted_midpoint(p_MC, weights_NM, c, centroid_form="gemm")

    for c0 in (0.0, 1e-6):
        c0 = jnp.asarray(c0, dtype)
        for p0 in (cloud_MC, coincident_MC):
            _assert_matches_central_differences(lambda c, p0=p0: jax.jacrev(mid, argnums=1)(p0, c), c0, atol=1e-6)
            _assert_matches_central_differences(lambda c, p0=p0: jax.jacrev(mid)(p0, c), c0, atol=1e-6)
        _assert_matches_central_differences(lambda p, c0=c0: mid(p, c0), cloud_MC)
        _assert_matches_central_differences(lambda c: mid(cloud_MC, c), c0)
    _assert_matches_central_differences(jax.jacrev(lambda p: mid(p, 1.0)), jnp.zeros((4, 3), dtype), atol=1e-6)
    _assert_matches_central_differences(jax.jacrev(lambda p: mid(p, 1e-6)), cloud_MC, atol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "c", "radius"),
    [
        (jnp.float32, 1.0, 1e-4),
        (jnp.float32, 5.6e-8, 0.4),
        (jnp.float32, 1e-7, 0.4),
        (jnp.float64, 1e-16, 0.4),
    ],
    ids=["f32-c1-r1e-4", "f32-c5.6e-8", "f32-c1e-7", "f64-c1e-16"],
)
def test_weighted_midpoint_gemm_c_derivative_where_nothing_cancels(dtype, c, radius):
    """``form="gemm"`` under ``jit``: d(midpoint)/dc of 16 random clouds (8 points in dimension 4, 8 rows of
    weights in [0, 1]) where ``D² - c‖A‖²`` does not cancel (a small c, or a cloud of Euclidean radius 1e-4 at
    c = 1). There the spread term is below the GEMM value's rounding, so rounding alone would pick the floor in
    some rows; the floor's c-derivative misses the spread term's ``D·Σ w·gamma·‖k - k̄‖²``, an O(1) share of the
    total. Oracle: float64 ``"variance"`` autodiff (it agrees with central differences in c to 1e-4 where those
    resolve). Before the floor was limited to rows that cancel, the relative error per row reached 1.0 to 2.2;
    the float32 ``"variance"`` form is at 1e-6."""
    manifold, manifold64 = Poincare(dtype=dtype), Poincare(dtype=jnp.float64)
    rng = np.random.default_rng(3)
    points_BMC = rng.uniform(-radius, radius, (16, 8, 4))
    weights_BNM = rng.uniform(0.0, 1.0, (16, 8, 8))

    def dmid_dc(manifold, form):
        def one(p_MC, w_NM, c):
            return jax.jacfwd(lambda c: poincare_weighted_midpoint(p_MC, w_NM, c, centroid_form=form))(c)

        return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))

    got_BNC = dmid_dc(manifold, "gemm")(jnp.asarray(points_BMC, dtype), jnp.asarray(weights_BNM, dtype), jnp.asarray(c, dtype))
    ref_BNC = dmid_dc(manifold64, "variance")(jnp.asarray(points_BMC), jnp.asarray(weights_BNM), jnp.asarray(c, jnp.float64))
    rel_err_BN = jnp.max(jnp.abs(got_BNC.astype(jnp.float64) - ref_BNC), axis=-1) / jnp.max(jnp.abs(ref_BNC), axis=-1)
    assert float(jnp.max(rel_err_BN)) < (1e-4 if dtype == jnp.float32 else 1e-10), float(jnp.max(rel_err_BN))


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_weighted_midpoint_gemm_empty_row_and_negative_weights(dtype):
    """An all-zero row maps to the origin with a finite gradient w.r.t. the points. Negative weights are
    unsupported: a row with no midpoint is NaN in both forms, here a single negative weight (``D_n < 0``) and
    ``(1, -1)`` on two points at the same radius (``D_n = 0`` with ``A_n != 0``). The signed row ``(1, -0.5)``
    on a point and a nearby one has a valid sum and a finite midpoint."""
    c = 1.0
    manifold = Poincare(dtype=dtype)
    pts = jax.vmap(manifold.expmap_0, in_axes=(0, None))(_inputs(3, 6, 4, dtype), c)
    weights_NM = jnp.zeros((2, 6), dtype).at[1].set(jnp.linspace(0.1, 1.0, 6, dtype=dtype))

    def run(p):
        return poincare_weighted_midpoint(p, weights_NM, c, centroid_form="gemm")

    assert jnp.array_equal(run(pts)[0], jnp.zeros(4, dtype))
    grad = jax.grad(lambda p: jnp.sum(run(p) ** 2))(pts)
    assert jnp.isfinite(grad).all()
    near_pts = pts.at[1].set(0.999 * pts[0]).at[4].set(jnp.asarray([0.1, 0.0, 0.0, 0.0], dtype))
    near_pts = near_pts.at[5].set(jnp.asarray([0.0, 0.1, 0.0, 0.0], dtype))
    signed_NM = jnp.zeros((3, 6), dtype).at[0, 0].set(1.0).at[0, 1].set(-0.5).at[1, 2].set(-1.0)
    signed_NM = signed_NM.at[2, 4].set(1.0).at[2, 5].set(-1.0)
    for form in ("variance", "gemm"):
        out_NC = poincare_weighted_midpoint(near_pts, signed_NM, c, centroid_form=form)
        assert jnp.isfinite(out_NC[0]).all(), form
        assert jnp.isnan(out_NC[1:]).all(), (form, out_NC[1:])


@pytest.mark.parametrize("centroid_form", ["variance", "gemm"])
def test_weighted_midpoint_on_the_sphere_past_the_unit_radius(centroid_form):
    """At ``c = -1`` (the sphere, as ``Stereographic`` uses these moments) points past radius ``1/sqrt|c|`` have
    ``gamma < 0``, so ``D_n`` and ``var_n`` are both negative with non-negative weights, and the midpoint is right:
    the normalized mean of the two sphere points, mapped back by stereographic projection (float64 NumPy). Fails
    if the NaN test for rows without a midpoint also acted at ``c < 0``."""
    pts_MC = jnp.asarray([[2.0, 0.0], [1.5, 0.5], [0.3, 0.1]], jnp.float64)
    w_NM = jnp.asarray([[0.5, 0.5, 0.0]], jnp.float64)
    got_C = np.asarray(poincare_weighted_midpoint(pts_MC, w_NM, -1.0, centroid_form=centroid_form))[0]
    p_MC = np.asarray(pts_MC[:2])
    sq_M1 = (p_MC**2).sum(-1, keepdims=True)
    sphere_MD = np.concatenate([2.0 * p_MC, 1.0 - sq_M1], axis=-1) / (1.0 + sq_M1)  # inverse stereographic projection
    m_D = sphere_MD.mean(0)
    m_D = m_D / np.linalg.norm(m_D)
    ref_C = m_D[:2] / (1.0 + m_D[2])
    np.testing.assert_allclose(got_C, ref_C, rtol=1e-10)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_weighted_midpoint_gemm_under_jit_and_vmap(dtype):
    """``form="gemm"`` under ``jit`` equals the eager call, and ``vmap`` over 3 heads equals a loop."""
    c = 0.5
    manifold = Poincare(dtype=dtype)
    points_HMC = jax.vmap(jax.vmap(manifold.expmap_0, in_axes=(0, None)), in_axes=(0, None))(
        jax.random.normal(jax.random.key(17), (3, 6, 4), dtype), c
    )
    weights_HNM = jax.random.uniform(jax.random.key(18), (3, 5, 6), dtype)

    def run(p, w):
        return poincare_weighted_midpoint(p, w, c, centroid_form="gemm")

    loop_HNC = jnp.stack([run(points_HMC[h], weights_HNM[h]) for h in range(3)])
    tol = 1e-6 if dtype == jnp.float32 else 1e-14
    assert jnp.allclose(jax.vmap(run)(points_HMC, weights_HNM), loop_HNC, rtol=tol, atol=tol)
    assert jnp.allclose(jax.jit(run)(points_HMC[0], weights_HNM[0]), loop_HNC[0], rtol=tol, atol=tol)


def test_weighted_midpoint_gemm_memory_has_no_pair_tensor():
    """The compiled ``"gemm"`` forward and gradient at N = 512, M = 8192, C = 64 (float32) need far less
    temporary memory than one (N, M, C) block (64 MiB): the form contracts and never broadcasts, and the
    floor's per-row sign check of the weights is a plain reduction. (XLA:CPU measured 2.1 MiB forward and
    2.3 MiB for the gradient.)"""
    points_MC = jax.ShapeDtypeStruct((8192, 64), jnp.float32)
    weights_NM = jax.ShapeDtypeStruct((512, 8192), jnp.float32)

    def fwd(p, w):
        return poincare_weighted_midpoint(p, w, 1.0, centroid_form="gemm")

    def grad(p, w):
        return jax.grad(lambda p, w: jnp.sum(fwd(p, w)), argnums=(0, 1))(p, w)

    for fn in (fwd, grad):
        analysis = jax.jit(fn).lower(points_MC, weights_NM).compile().memory_analysis()
        if analysis is None:
            pytest.skip("backend reports no memory analysis")
        assert analysis.temp_size_in_bytes < 8 * 2**20, (fn.__name__, analysis.temp_size_in_bytes)


# --------------------------------------------------------------------------- #
# PoincareVQEmbedding (HVQ-VAE, EMA codebook)
# --------------------------------------------------------------------------- #
def _embedding(dtype, dim, num_codes=16, **kw):
    manifold = Poincare(dtype=dtype)
    # param_dtype=dtype keeps codebook storage at the test's precision so the
    # f64-parametrized math tests (e.g. the 1e-7-tolerance EMA fixed point)
    # are not limited by the float32 storage default.
    layer = PoincareVQEmbedding(num_codes=num_codes, dim=dim, rngs=nnx.Rngs(0), dtype=dtype, param_dtype=dtype, **kw)
    return manifold, layer


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_forward_contract(dtype, dim, c):
    manifold, layer = _embedding(dtype, dim)
    x = _inputs(1, 32, dim, dtype)
    out = layer(x, c)
    assert isinstance(out, PoincareVQOutput)
    assert out.quantized.shape == x.shape
    assert out.quantized.dtype == dtype  # the compute dtype (1.7: cast to out_dtype, float32)
    assert out.indices.shape == (32,)
    assert jnp.issubdtype(out.indices.dtype, jnp.integer)
    assert out.z.dtype == dtype
    assert _all_on_ball(manifold, out.z, c)
    assert jnp.isfinite(out.loss) and jnp.isfinite(out.perplexity)
    assert 1.0 - 1e-4 <= out.perplexity <= layer.num_codes + 1e-4


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_squared_commitment(dtype, dim, c):
    """squared_commitment=True penalises d² instead of d (HVQ-VAE vs GGBall).

    The two layers share rngs=0, so codes and assignments are identical and
    loss_sq must equal w·mean(d²) where loss = w·mean(d) over the same dists.
    """
    manifold, layer = _embedding(dtype, dim)
    _, layer_sq = _embedding(dtype, dim, squared_commitment=True)
    x = _inputs(3, 32, dim, dtype)
    atol, rtol = _tol(dtype)

    out = layer(x, c)
    out_sq = layer_sq(x, c)

    # Recompute the per-point geodesic distances to the (identical) chosen codes.
    q_NC = layer.codebook[...][out.indices]
    d_N = jax.vmap(manifold.dist, in_axes=(0, 0, None))(out.z, q_NC, c)
    w = layer.commitment_weight
    assert jnp.allclose(out.loss, w * jnp.mean(d_N), atol=atol, rtol=rtol)
    assert jnp.allclose(out_sq.loss, w * jnp.mean(d_N**2), atol=atol, rtol=rtol)
    # Everything except the loss is unaffected by the flag.
    assert jnp.array_equal(out.indices, out_sq.indices)
    assert jnp.allclose(out.quantized, out_sq.quantized, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_embedding_squared_commitment_hessian_at_a_query_that_equals_its_code(dtype):
    """The squared commitment loss has the Hessian of a squared distance at a query that lies exactly on its code.

    There ``d(expmap_0(x), q)²`` is ``λ_q²·‖J·dx‖²`` to second order, ``J`` the Jacobian of ``expmap_0`` at ``x``, so
    the Hessian of the loss is ``2·w·λ_q²·JᵀJ``. Built from ``dist ** 2`` it is exactly 0.
    """
    c, dim = 0.7, 3
    manifold, layer = _embedding(dtype, dim, squared_commitment=True)
    x_D = jnp.asarray([0.3, -0.2, 0.4], dtype=dtype)
    q_D = manifold.expmap_0(x_D, c)
    layer.codebook[...] = layer.codebook[...].at[0].set(q_D)

    out = layer(x_D[None], c)
    assert int(out.indices[0]) == 0 and jnp.array_equal(out.z[0], layer.codebook[...][0])  # exactly coincident
    hess_DD = jax.hessian(lambda v_D: layer(v_D[None], c).loss)(x_D)
    jac_DD = jax.jacfwd(lambda v_D: manifold.expmap_0(v_D, c))(x_D)
    expected_DD = 2.0 * layer.commitment_weight * manifold.conformal_factor(q_D, c)[0] ** 2 * (jac_DD.T @ jac_DD)
    rtol = 1e-5 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(np.asarray(hess_DD), np.asarray(expected_DD), rtol=rtol, atol=rtol * float(expected_DD.max()))


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_batch_independence(dtype, dim, c):
    """quantizing x[:1] equals the first row of quantizing x (catches un-vmapped ops)."""
    _manifold, layer = _embedding(dtype, dim)
    x = _inputs(2, 16, dim, dtype)
    atol, rtol = _tol(dtype)
    assert jnp.allclose(layer(x[:1], c).quantized[0], layer(x, c).quantized[0], atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
def test_embedding_codebook_on_ball(dtype, dim):
    """The init projects at c=1.0, so only that curvature is a real check."""
    c = 1.0
    manifold, layer = _embedding(dtype, dim)
    assert _all_on_ball(manifold, layer.codebook[...], c)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_embedding_codes_on_ball_at_call_time_curvature(dtype):
    """A wide init at c > 1: the forward and ``ema_update`` use the codebook projected at the
    call-time ``c``, so every code they use, return or store lies inside that ball.

    Regression: the codebook was projected only at init, at a hard-coded c = 1. With
    ``init_scale=0.3`` and ``c = 2.5`` most codes sat off the ball (√c‖q‖ up to 1.58), the forward
    measured finite distances to them, and untouched codes stayed there through the EMA.
    """
    c = 2.5
    dim = 8
    manifold, layer = _embedding(dtype, dim, num_codes=64, init_scale=0.3)
    atol, rtol = _tol(dtype)
    stored_KC = layer.codebook[...]
    assert not _all_on_ball(manifold, stored_KC, c)  # precondition: the init leaves codes off the c = 2.5 ball

    out = layer(_inputs(11, 32, dim, dtype), c)
    codes_KC = jax.vmap(manifold.proj, in_axes=(0, None))(stored_KC, c)  # (K, C) the in-ball codes
    q_NC = codes_KC[out.indices]  # (N, C)
    assert _all_on_ball(manifold, q_NC, c)
    # The returned tangent vectors and the commitment loss are those of the in-ball codes.
    q_tangent_NC = jax.vmap(manifold.logmap_0, in_axes=(0, None))(q_NC, c)
    assert jnp.allclose(out.quantized, q_tangent_NC.astype(out.quantized.dtype), atol=atol, rtol=rtol)
    d_N = jax.vmap(manifold.dist, in_axes=(0, 0, None))(out.z, q_NC, c)
    assert jnp.allclose(out.loss, layer.commitment_weight * jnp.mean(d_N), atol=atol, rtol=rtol)
    # The nearest code is chosen among the in-ball codes.
    d_NK = jax.vmap(jax.vmap(manifold.dist, in_axes=(None, 0, None)), in_axes=(0, None, None))(out.z, codes_KC, c)
    assert jnp.array_equal(out.indices, jnp.argmin(d_NK, axis=-1))

    layer.ema_update(out.z, out.indices, c)  # revival off: untouched codes keep their (projected) place
    assert _all_on_ball(manifold, layer.codebook[...], c)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_ste_forward_identity(dtype, dim, c):
    """Forward value of the STE-bridged output equals logmap_0(selected code)."""
    manifold, layer = _embedding(dtype, dim)
    x = _inputs(3, 16, dim, dtype)
    out = layer(x, c)
    q = layer.codebook[...][out.indices]
    expected = jax.vmap(manifold.logmap_0, in_axes=(0, None))(q, c)
    atol, rtol = _tol(dtype)
    assert jnp.allclose(out.quantized, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("num_tokens", [24, 8], ids=["codes-then-gather", "gather-then-codes"])
def test_embedding_quantized_matches_logmap_of_the_gathered_codes(dtype, num_tokens):
    """The STE's forward value is ``logmap_0`` of the gathered codes (the 1.6 order), whether the layer maps
    the K = 16 codes and gathers (K <= N) or maps the N gathered codes (K > N). Codes spread out to scaled
    radius 9 (c = 1). Against the 1.6 path computed the same way, STE sum ``x + (q - x)`` included, the output
    is bit-identical eagerly, and under ``jit`` within the change jit makes to the 1.6 path itself; against
    ``logmap_0`` of the codes alone it differs by the STE sum's rounding (at most 1 ulp in float32)."""
    c, dim = 1.0, 8
    manifold, layer = _embedding(dtype, dim, num_codes=16)
    rng = np.random.default_rng(24)
    codes_KC = np.stack([_ball_point_at(a, rng.standard_normal(dim), c, jnp.float64) for a in np.linspace(0.0, 9.0, 16)])
    layer.codebook[...] = jnp.asarray(codes_KC, layer.codebook[...].dtype)
    picks_N = np.arange(num_tokens) % 16  # tokens near codes 0, 1, 2, ...: near and far codes are in use
    near_codes_NC = jax.vmap(Poincare(dtype=jnp.float64).logmap_0, in_axes=(0, None))(jnp.asarray(codes_KC[picks_N]), c)
    x_NC = jnp.asarray(np.asarray(near_codes_NC) + 0.01 * rng.standard_normal((num_tokens, dim)), dtype)
    out = layer(x_NC, c)
    codebook_KC = jax.vmap(manifold.proj, in_axes=(0, None))(layer.codebook[...], c)
    expected_NC = jax.vmap(manifold.logmap_0, in_axes=(0, None))(codebook_KC[out.indices], c)
    tol = 1e-6 if dtype == jnp.float32 else 1e-14  # measured: at most 1 ulp of the STE sum x + (q - x) in float32
    assert jnp.allclose(out.quantized, expected_NC, rtol=tol, atol=tol), jnp.max(jnp.abs(out.quantized - expected_NC))
    assert len(set(np.asarray(out.indices).tolist())) > 3  # several codes, near and far, are in use

    def quantized_1_6(x_NC, codebook_KC, indices_N):
        q_tangent_NC = jax.vmap(manifold.logmap_0, in_axes=(0, None))(codebook_KC[indices_N], c)  # (N, C)
        return x_NC + jax.lax.stop_gradient(q_tangent_NC - x_NC)

    eager_1_6_NC = quantized_1_6(x_NC, codebook_KC, out.indices)
    assert jnp.array_equal(out.quantized, eager_1_6_NC)
    # Under jit the two spellings are two graphs, and XLA may round logmap_0's reduction differently in each: at the
    # far codes (scaled radius 9, condition number ~450 in float32) one rounding step moves the output by up to 1e-5
    # (jax 0.12.1). They must agree to within what jit already changes in the 1.6 spelling alone, its eager value.
    graph, state = nnx.split(layer)
    jitted = jax.jit(lambda s, x: nnx.merge(graph, s)(x, c).quantized)(state, x_NC)
    jitted_1_6_NC = jax.jit(quantized_1_6)(x_NC, codebook_KC, out.indices)
    jit_spread = max(float(jnp.max(jnp.abs(jitted_1_6_NC - eager_1_6_NC))), tol)
    assert float(jnp.max(jnp.abs(jitted - jitted_1_6_NC))) <= jit_spread, (
        jnp.max(jnp.abs(jitted - jitted_1_6_NC)),
        jit_spread,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_ste_gradient_is_identity(dtype, dim, c):
    """``d(Σ quantized)/dx == 1`` everywhere — the copy-gradient STE itself.

    ``quantized = x + sg(logmap_0(q) - x)`` has Jacobian exactly ``I``: that is
    the whole point of the estimator (the selection is non-differentiable, so
    without the ``+ x - sg(x)`` bridge the encoder receives *zero* reconstruction
    gradient and only the commitment term trains it).

    Regression guard: deleting the STE bridge leaves the forward *value*
    unchanged, so the forward-identity, batch-independence, shape/dtype and
    commitment-loss tests all still pass — the gradient is the only witness.
    """
    _manifold, layer = _embedding(dtype, dim)
    x = _inputs(6, 16, dim, dtype)

    grad_NC = jax.grad(lambda xx: jnp.sum(layer(xx, c).quantized.astype(xx.dtype)))(x)

    assert grad_NC.shape == x.shape
    assert jnp.allclose(grad_NC, jnp.ones_like(x), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_selects_geodesic_nearest_code(dtype, dim, c):
    """``indices`` is the argmin of an independently computed distance matrix.

    Regression guard: ``argmin -> argmax`` (selecting the *farthest* code) left
    every existing test passing — indices are still valid, the STE forward value
    still equals ``logmap_0(codebook[indices])``, perplexity is still in range.
    The distance matrix here is the NumPy arccosh form, not ``manifold.dist``,
    and the codebook is spread out so the argmin is unambiguous.
    """
    manifold, layer = _embedding(dtype, dim, num_codes=8)
    spread = jax.random.normal(jax.random.key(21), (8, dim), dtype=dtype) * 0.6
    layer.codebook[...] = jax.vmap(manifold.expmap_0, in_axes=(0, None))(spread, c).astype(layer.codebook[...].dtype)

    out = layer(_inputs(22, 24, dim, dtype), c)

    d_NK = _ball_dist_matrix(np.asarray(out.z), np.asarray(layer.codebook[...]), c)
    sorted_NK = np.sort(d_NK, axis=-1)
    assert np.all(sorted_NK[:, 1] - sorted_NK[:, 0] > 1e-3)  # no ties → argmin well defined

    assert np.array_equal(np.asarray(out.indices), np.argmin(d_NK, axis=-1))
    # Discriminating: nearest and farthest disagree on this data.
    assert not np.array_equal(np.argmin(d_NK, axis=-1), np.argmax(d_NK, axis=-1))


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_embedding_search_in_row_blocks_matches_the_dense_search(dtype, monkeypatch):
    """The nearest-code search in row blocks (forced by a tiny pair budget: blocks of 3 tokens with a remainder)
    picks the index of the dense search, ``argmin`` over the full (N, K) ``manifold.dist`` matrix (the search
    before 1.7), for every token: exact ties between duplicated codes (first index wins), tokens sitting on a
    code, and a far code cluster at scaled radius 8 whose codes lie within distance 1 of each other."""
    from hyperbolix.nn import poincare_vq

    c, dim = 1.0, 8
    manifold, layer = _embedding(dtype, dim, num_codes=16)
    manifold64 = Poincare(dtype=jnp.float64)
    rng = np.random.default_rng(23)
    near_KC = np.stack([_ball_point_at(a, rng.standard_normal(dim), c, jnp.float64) for a in rng.uniform(0.0, 3.0, 8)])
    centre_C = _ball_point_at(8.0, rng.standard_normal(dim), c, jnp.float64)

    def around_centre(n, radius):  # centre ⊕ offsets: within geodesic distance `radius` of the centre
        offsets = [_ball_point_at(radius * rng.uniform(0.2, 1.0), rng.standard_normal(dim), c, jnp.float64) for _ in range(n)]
        return np.stack([np.asarray(manifold64.addition(centre_C, o, c)) for o in offsets])

    codes_KC = np.concatenate([near_KC, around_centre(4, 0.5), near_KC[:4]])  # codes 12..15 duplicate codes 0..3
    layer.codebook[...] = jnp.asarray(codes_KC, layer.codebook[...].dtype)
    tokens_on_ball = np.concatenate([codes_KC[:4], around_centre(13, 0.5)])
    x_NC = np.concatenate(
        [
            rng.standard_normal((20, dim)) * 0.6,
            np.asarray(jax.vmap(manifold64.logmap_0, in_axes=(0, None))(jnp.asarray(tokens_on_ball), c)),
        ]
    )
    x_NC = jnp.asarray(x_NC, dtype)

    def dense_indices(z_NC):
        codebook_KC = jax.vmap(manifold.proj, in_axes=(0, None))(layer.codebook[...], c)
        dist_NK = jax.vmap(jax.vmap(manifold.dist, in_axes=(None, 0, None)), in_axes=(0, None, None))(z_NC, codebook_KC, c)
        return jnp.argmin(dist_NK, axis=-1).astype(jnp.int32)

    monkeypatch.setattr(poincare_vq, "_SEARCH_PAIR_BUDGET", 3 * 16 * dim)
    for run in (layer, jax.jit(lambda x: layer(x, c))):
        out = run(x_NC, c) if run is layer else run(x_NC)
        assert jnp.array_equal(out.indices, dense_indices(out.z))
    assert set(np.asarray(out.indices[20:24]).tolist()) == {0, 1, 2, 3}  # ties resolve to the first copy
    assert np.any(np.asarray(out.indices[24:]) >= 8)  # the far tokens pick far codes


def test_embedding_search_memory_is_bounded():
    """The compiled forward and ``value_and_grad`` of ``PoincareVQEmbedding`` at N = 32768, K = 512, C = 64
    (float32) need less than half the temporary memory of one (N, K, C) block of query-code pairs (4 GiB): past
    2^28 pair elements the search goes in row blocks of at most 2^28 elements (1 GiB). (XLA:CPU measured 1058 MiB
    forward and 1066 MiB for ``value_and_grad``; one dense search, as in 1.6.0, needs 4224 MiB for both.)"""
    vq = PoincareVQEmbedding(num_codes=512, dim=64, rngs=nnx.Rngs(0), dtype=jnp.float32)
    graphdef, state = nnx.split(vq)
    x_NC = jax.ShapeDtypeStruct((32768, 64), jnp.float32)

    def fwd(state, x_NC):
        return nnx.merge(graphdef, state)(x_NC, 1.0).quantized

    def vag(state, x_NC):
        return jax.value_and_grad(lambda x: jnp.sum(nnx.merge(graphdef, state)(x, 1.0).quantized))(x_NC)

    for fn in (fwd, vag):
        analysis = jax.jit(fn).lower(state, x_NC).compile().memory_analysis()
        if analysis is None:
            pytest.skip("backend reports no memory analysis")
        assert analysis.temp_size_in_bytes < 2048 * 2**20, (fn.__name__, analysis.temp_size_in_bytes)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_gradient_routes_to_encoder_not_codebook(dtype, dim, c):
    """Commitment loss reaches the encoder input; the codebook is a non-param buffer."""
    _manifold, layer = _embedding(dtype, dim)
    x = _inputs(4, 16, dim, dtype)
    # (a) the commitment loss flows back to the encoder (its input x).
    g_x = jax.grad(lambda xx: layer(xx, c).loss)(x)
    assert jnp.isfinite(g_x).all()
    assert jnp.any(jnp.abs(g_x) > 0)
    # (b) the codebook is an nnx.Variable buffer, NOT a Param → never differentiated.
    assert isinstance(layer.codebook, nnx.Variable) and not isinstance(layer.codebook, nnx.Param)
    assert len(jax.tree_util.tree_leaves(nnx.state(layer, nnx.Param))) == 0


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_ema_update_moves_assigned_codes(dtype, dim, c):
    manifold, layer = _embedding(dtype, dim, num_codes=16)
    out = layer(_inputs(7, 64, dim, dtype), c)
    before = layer.codebook[...]
    n_dead = layer.ema_update(out.z, out.indices, c)  # revival off
    after = layer.codebook[...]
    assert int(n_dead) == 0
    assert _all_on_ball(manifold, after, c)
    counts = jnp.bincount(out.indices, length=layer.num_codes)
    moved = jnp.linalg.norm(after - before, axis=-1)
    assert jnp.all(moved[counts == 0] == 0)  # empty codes unchanged
    assert jnp.any(moved[counts > 0] > 0)  # assigned codes moved
    # the per-code usage EMA advanced away from its initial credit
    assert jnp.any(layer.cluster_size[...] != 2.0 * layer.dead_code_threshold)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
def test_embedding_ema_empty_codes_unchanged(dtype, dim):
    """Codes with no assigned points this batch are left exactly as they were.

    Curvature is fixed: the ``has_pts`` mask is combinatorial, not geometric.
    """
    c = 1.0
    manifold, layer = _embedding(dtype, dim, num_codes=8)
    z = jax.vmap(manifold.expmap_0, in_axes=(0, None))(_inputs(9, 10, dim, dtype), c)
    indices = jnp.zeros((10,), dtype=jnp.int32)  # everything assigned to code 0
    before = layer.codebook[...]
    layer.ema_update(z, indices, c)
    moved = jnp.linalg.norm(layer.codebook[...] - before, axis=-1)
    assert moved[0] > 0  # code 0 moved
    assert jnp.all(moved[1:] == 0)  # codes 1..K-1 untouched


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_embedding_counts_and_perplexity_match_the_one_hot(dtype):
    """The code usage counts (EMA ``cluster_size``) and the perplexity come from segment sums. The counts equal
    the one-hot sums of 1.6 bit for bit, unused codes and indices outside [0, K) (-1 and K, which count nowhere)
    included. The perplexity (a float32 logging metric) equals 1.6's to float32 rounding, not always bit for
    bit: ``counts / N`` and 1.6's ``jnp.mean`` of the one-hot can round a usage frequency one ulp apart, and
    the entropy sum can fuse differently under ``jit`` (measured over N = 50 to 32768, K = 16 to 512: 37 of 42
    eager and jitted cases bit-identical, the rest at most 4.9e-7 relative)."""
    from hyperbolix.nn.poincare_vq import _codebook_perplexity

    def perplexity_1_6(indices_N, K):
        p_K = jnp.mean(jax.nn.one_hot(indices_N, K, dtype=jnp.float32), axis=0)
        return jnp.exp(-jnp.sum(p_K * jnp.log(p_K + 1e-10))).astype(jnp.float32)

    K = 16
    rng = np.random.default_rng(25)
    indices_N = jnp.asarray(rng.integers(0, K - 3, 50), jnp.int32)  # codes 13..15 unused
    assert jnp.array_equal(_codebook_perplexity(indices_N, K), perplexity_1_6(indices_N, K))  # this case: bit for bit
    for num_tokens, num_codes in ((50, 16), (5000, 128), (12345, 128)):
        many_N = indices_N if num_tokens == 50 else jnp.asarray(rng.integers(0, num_codes - 3, num_tokens), jnp.int32)
        for wrap in (lambda f: f, lambda f: jax.jit(f, static_argnums=1)):
            got, ref = wrap(_codebook_perplexity)(many_N, num_codes), wrap(perplexity_1_6)(many_N, num_codes)
            assert got.dtype == jnp.float32
            assert jnp.allclose(got, ref, rtol=1e-6, atol=0.0), (num_tokens, got, ref)

    _manifold, layer = _embedding(dtype, 4, num_codes=K)
    z_NC = jax.vmap(Poincare(dtype=dtype).expmap_0, in_axes=(0, None))(_inputs(26, 52, 4, dtype), 1.0)
    ema_indices_N = jnp.concatenate([indices_N, jnp.asarray([-1, K], jnp.int32)])
    before_K = layer.cluster_size[...]
    counts_K = jnp.sum(jax.nn.one_hot(ema_indices_N, K, dtype=dtype), axis=0)
    expected_K = (layer.ema_decay * before_K + (1.0 - layer.ema_decay) * counts_K).astype(before_K.dtype)
    layer.ema_update(z_NC, ema_indices_N, 1.0)
    assert jnp.array_equal(layer.cluster_size[...], expected_K)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_ema_fixed_point(dtype, c):
    """blend(x, x) = x: encoder points sitting exactly on the codes leave the
    codebook unmoved.

    Regression guard: the old per-operand-bracket blend
    ``[c,β]_c ⊕ [μ,1-β]_c`` violated this fixed point (drift ~8.5e-2/step at
    r=0.9), iterating codes into the ball boundary. Eq. 42 is the *atomic*
    two-point weighted gyromidpoint.
    """
    _manifold, layer = _embedding(dtype, 2, num_codes=4)
    atol, rtol = _tol(dtype)
    codes_KC = jnp.array([[0.9, 0.0], [0.0, 0.85], [-0.7, 0.3], [0.2, -0.6]], dtype=dtype)
    layer.codebook[...] = codes_KC
    layer.ema_update(codes_KC, jnp.arange(4, dtype=jnp.int32), c)
    assert jnp.allclose(layer.codebook[...], codes_KC, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_embedding_ema_converges_to_cluster_mean(dtype):
    """Iterated EMA with a fixed cluster mean converges to that mean.

    Regression guard: the old blend converged to ‖code‖ → 0.99997 (the
    boundary, geodesic offset ~10) with the mean held at 0.5.
    """
    c = 1.0
    _manifold, layer = _embedding(dtype, 2, num_codes=1, ema_decay=0.9)
    layer.codebook[...] = jnp.array([[0.1, 0.0]], dtype=dtype)
    target_NC = jnp.array([[0.5, 0.0]], dtype=dtype)
    for _ in range(150):
        layer.ema_update(target_NC, jnp.zeros((1,), dtype=jnp.int32), c)
    assert jnp.allclose(layer.codebook[...][0], target_NC[0], atol=5e-3)


def test_embedding_ema_decay0_moves_codes_past_the_klein_ceiling_f32():
    """float32, c = 1, ``ema_decay=0``: a code takes the midpoint of its assigned points, here 6
    copies of a point at scaled radius 9. v1.5.2 trapped the code at 6.3233 (the float32 Klein
    ceiling of its midpoint)."""
    c, dtype = 1.0, jnp.float32
    manifold, layer = _embedding(dtype, 4, num_codes=2, ema_decay=0.0)
    far_C = _ball_point_at(9.0, np.array([1.0, -2.0, 0.5, 1.0]), c, dtype)
    layer.ema_update(jnp.broadcast_to(far_C, (6, 4)), jnp.zeros((6,), dtype=jnp.int32), c)
    assert abs(float(manifold.dist_0(layer.codebook[...][0], c)) - 9.0) < 2e-3
    assert float(manifold.dist(layer.codebook[...][0], far_C, c)) < 2e-3


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_ema_dead_code_revival(dtype, dim, c):
    manifold, layer = _embedding(dtype, dim, num_codes=8, dead_code_revival=True, dead_code_threshold=1.0)
    out = layer(_inputs(11, 32, dim, dtype), c)
    layer.cluster_size[...] = jnp.zeros((8,), dtype=dtype)  # force every code stale
    before = layer.codebook[...]
    n_dead = layer.ema_update(out.z, out.indices, c, reset_key=jax.random.key(0))
    assert int(n_dead) > 0
    assert _all_on_ball(manifold, layer.codebook[...], c)
    assert jnp.any(jnp.linalg.norm(layer.codebook[...] - before, axis=-1) > 0)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_embedding_ema_revival_requires_key(dtype):
    _manifold, layer = _embedding(dtype, 5, num_codes=8, dead_code_revival=True)
    out = layer(_inputs(12, 16, 5, dtype), 1.0)
    with pytest.raises(ValueError):
        layer.ema_update(out.z, out.indices, 1.0, reset_key=None)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_embedding_jit(dtype, c):
    _manifold, layer = _embedding(dtype, 8)
    x = _inputs(13, 16, 8, dtype)

    @nnx.jit
    def fwd(m, xx):
        return m(xx, c)

    out = fwd(layer, x)
    assert jnp.isfinite(out.quantized).all() and jnp.isfinite(out.loss)


# --------------------------------------------------------------------------- #
# PoincareVQMLR (HyperVQ, MLR codebook)
# --------------------------------------------------------------------------- #
def _mlr(dtype, dim, num_codes=16):
    manifold = Poincare(dtype=dtype)
    layer = PoincareVQMLR(num_codes=num_codes, dim=dim, rngs=nnx.Rngs(0), param_dtype=dtype, dtype=dtype)
    return manifold, layer


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_mlr_forward_contract(dtype, dim, c):
    manifold, layer = _mlr(dtype, dim)
    x = _inputs(1, 32, dim, dtype)
    out = layer(x, c, rngs=nnx.Rngs(1))
    assert out.quantized.shape == x.shape
    assert out.quantized.dtype == dtype
    assert out.indices.shape == (32,)
    assert jnp.issubdtype(out.indices.dtype, jnp.integer)
    assert out.z.dtype == dtype
    assert _all_on_ball(manifold, out.z, c)
    assert jnp.isfinite(out.quantized).all()
    assert 1.0 - 1e-4 <= out.perplexity <= layer.num_codes + 1e-4
    assert float(out.loss) == 0.0  # HyperVQ is reconstruction-only


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_mlr_batch_independence_eval(dtype, dim, c):
    """In eval (deterministic) mode the selection is a per-token op (catches un-vmapped lift)."""
    _manifold, layer = _mlr(dtype, dim)
    layer.eval()
    x = _inputs(2, 16, dim, dtype)
    atol, rtol = _tol(dtype)
    assert jnp.allclose(layer(x[:1], c).quantized[0], layer(x, c).quantized[0], atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_mlr_gradient_routes_to_mlr_params(dtype, dim, c):
    """STE on the categorical weights → MLR kernel & bias get non-zero gradient.

    Regression guard: with the STE on z_q instead, these would be exactly zero
    and the implicit codebook would never train.
    """
    _manifold, layer = _mlr(dtype, dim)
    layer.train()
    x = _inputs(4, 16, dim, dtype)
    target = _inputs(5, 16, dim, dtype).astype(jnp.float32)

    def loss_fn(m, rngs):
        out = m(x, c, rngs=rngs)
        return jnp.mean((out.quantized - target) ** 2)

    _loss, grads = nnx.value_and_grad(loss_fn)(layer, nnx.Rngs(7))
    gk = grads.mlr.kernel[...]
    gb = grads.mlr.bias[...]
    assert jnp.isfinite(gk).all() and jnp.isfinite(gb).all()
    assert jnp.any(jnp.abs(gk) > 0)
    assert jnp.any(jnp.abs(gb) > 0)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("dim", [2, 8], ids=["dim2", "dim8"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_mlr_train_eval_determinism(dtype, dim, c):
    _manifold, layer = _mlr(dtype, dim)
    x = _inputs(8, 32, dim, dtype)
    # eval: noise is unused → independent RNG streams give identical output.
    layer.eval()
    assert jnp.array_equal(layer(x, c, rngs=nnx.Rngs(1)).quantized, layer(x, c, rngs=nnx.Rngs(2)).quantized)
    # train: Gumbel noise makes independent RNG streams differ.
    layer.train()
    assert not jnp.array_equal(layer(x, c, rngs=nnx.Rngs(1)).quantized, layer(x, c, rngs=nnx.Rngs(2)).quantized)


def test_mlr_nnx_view_sets_deterministic():
    """``nnx.view(..., deterministic=True)`` reaches the layer through ``set_view``."""
    _manifold, layer = _mlr(jnp.float64, 8)
    x = _inputs(8, 32, 8, jnp.float64)
    view = nnx.view(layer, deterministic=True)
    assert view.deterministic
    assert not layer.deterministic
    assert jnp.array_equal(view(x, 1.0, rngs=nnx.Rngs(1)).quantized, view(x, 1.0, rngs=nnx.Rngs(2)).quantized)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("c", [0.1, 1.0], ids=["c0.1", "c1.0"])
def test_mlr_jit(dtype, c):
    _manifold, layer = _mlr(dtype, 8)
    x = _inputs(13, 16, 8, dtype)

    @nnx.jit
    def fwd(m, xx, rngs):
        return m(xx, c, rngs=rngs)

    out = fwd(layer, x, nnx.Rngs(3))
    assert jnp.isfinite(out.quantized).all()


def test_mlr_scores_far_tangent_inputs_without_the_ball_ceiling():
    """float64: the Gumbel-softmax output keeps a radial derivative for an input at t = √c‖x‖ = 16,
    past the float64 ball's ceiling (t ≈ 13.9 at c = 1), and it matches central differences.

    v1.5.2 lifted x with expmap_0 and scored the ball point, so the scores were constant along the
    ray past the ceiling and the derivative was exactly 0 (t ≈ 6.32 in float32).
    """
    c, dtype = 1.0, jnp.float64
    layer = PoincareVQMLR(num_codes=8, dim=4, rngs=nnx.Rngs(0), dtype=dtype, param_dtype=dtype)
    layer.mlr.bias[...] = 0.5 * jax.random.normal(jax.random.key(3), (8, 1), dtype=dtype)
    layer.train()
    u_NC = jax.random.normal(jax.random.key(4), (3, 4), dtype=dtype)
    u_NC = u_NC / jnp.linalg.norm(u_NC, axis=-1, keepdims=True)
    w_NC = jax.random.normal(jax.random.key(5), (3, 4), dtype=dtype)

    def loss(s):
        out = layer(s * u_NC, c, rngs=nnx.Rngs(9))  # same Gumbel draw for every s
        return jnp.sum(out.quantized * w_NC)

    def soft_loss(s):
        # The STE's backward path is the softmax over (scores + Gumbel noise); its value is
        # differentiable in s, unlike the hard forward.
        noise_NK = jax.random.gumbel(nnx.Rngs(9)["gumbel"](), (3, 8), dtype=dtype)
        scores_NK = Poincare(dtype=dtype)._compute_mlr_pp_tangent(s * u_NC, layer.mlr.kernel[...], layer.mlr.bias[...], c)
        soft_NK = jax.nn.softmax(scores_NK + noise_NK, axis=-1)
        return jnp.sum((soft_NK @ (layer.mlr.bias[...] * layer.mlr.kernel[...])) * w_NC)

    s = jnp.asarray(16.0, dtype)
    g = float(jax.grad(loss)(s))
    h = 1e-5
    fd = float((soft_loss(s + h) - soft_loss(s - h)) / (2 * h))
    assert g != 0.0
    assert abs(g - fd) < 1e-6 * max(1.0, abs(fd)), (g, fd)


def test_mlr_accepts_rngs_without_a_default_stream():
    """The Gumbel draw takes the ``default`` stream when there is one (v1.5.2's ``rngs()``, which
    crashed without it), else the ``gumbel`` stream, else the first stream."""
    _manifold, layer = _mlr(jnp.float32, 4)
    layer.train()
    x = _inputs(14, 8, 4, jnp.float32)
    for rngs in (nnx.Rngs(gumbel=0), nnx.Rngs(noise=0), nnx.Rngs(params=1, dropout=2)):
        assert jnp.isfinite(layer(x, 1.0, rngs=rngs).quantized).all()
    # An Rngs with a default stream draws exactly what v1.5.2 drew (`rngs()`), even with a gumbel stream.
    out_default = layer(x, 1.0, rngs=nnx.Rngs(5))
    out_both = layer(x, 1.0, rngs=nnx.Rngs(5, gumbel=6))
    assert jnp.array_equal(out_default.indices, out_both.indices)
    scores_NK = _manifold._compute_mlr_pp_tangent(x, layer.mlr.kernel[...], layer.mlr.bias[...], 1.0)
    noise_NK = jax.random.gumbel(nnx.Rngs(5)(), scores_NK.shape, dtype=scores_NK.dtype)
    assert jnp.array_equal(out_default.indices, jnp.argmax(scores_NK + noise_NK, axis=-1))


# --------------------------------------------------------------------------- #
# Integration smoke: encoder → VQ → decoder, a few steps
# --------------------------------------------------------------------------- #
def test_embedding_integration_smoke():
    """Tiny Euclidean encoder/decoder around the EMA-VQ bottleneck trains a few steps."""
    dim_in, code_dim, num_codes, c = 12, 6, 8, 0.5

    class Toy(nnx.Module):
        def __init__(self, rngs):
            self.enc = nnx.Linear(dim_in, code_dim, rngs=rngs)
            self.vq = PoincareVQEmbedding(num_codes=num_codes, dim=code_dim, rngs=rngs, dtype=jnp.float32)
            self.dec = nnx.Linear(code_dim, dim_in, rngs=rngs)

        def __call__(self, x, c):
            out = self.vq(self.enc(x), c)
            return self.dec(out.quantized), out

    model = Toy(nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param)
    x = jax.random.normal(jax.random.key(0), (32, dim_in), dtype=jnp.float32)

    def loss_fn(m):
        recon, out = m(x, c)
        return jnp.mean((recon - x) ** 2) + out.loss.astype(jnp.float32), out

    codebook_init = model.vq.codebook[...]
    losses = []
    for _ in range(5):
        (loss, out), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
        optimizer.update(model, grads)
        model.vq.ema_update(out.z, out.indices, c)  # EMA after the optimizer step
        losses.append(float(loss))

    assert all(jnp.isfinite(jnp.asarray(losses)))
    assert jnp.linalg.norm(model.vq.codebook[...] - codebook_init) > 0  # codebook moved


# --------------------------------------------------------------------------- #
# Storage and compute dtypes
# --------------------------------------------------------------------------- #
def test_embedding_bfloat16_buffers_keep_moving():
    """``param_dtype=bfloat16``: the codebook and cluster-size buffers are stored in float32 (the init
    draw is unchanged), so a decay-0.99 EMA step moves a code; in bfloat16 it rounded back."""
    layer = PoincareVQEmbedding(num_codes=2, dim=4, rngs=nnx.Rngs(0), param_dtype=jnp.bfloat16, dtype=jnp.float32)
    ref = PoincareVQEmbedding(num_codes=2, dim=4, rngs=nnx.Rngs(0), param_dtype=jnp.bfloat16, dtype=jnp.float32)
    assert layer.codebook[...].dtype == jnp.float32 and layer.cluster_size[...].dtype == jnp.float32
    # Ball points (norm 0.5 and 0.502 at c = 1); at 0.5 and 0.501 per coordinate they sat on and outside the boundary.
    layer.codebook[...] = jnp.full((2, 4), 0.25, jnp.float32)
    before = layer.codebook[...]
    target_NC = jnp.full((3, 4), 0.251, jnp.float32)
    layer.ema_update(target_NC, jnp.zeros((3,), dtype=jnp.int32), 1.0)
    assert float(jnp.max(jnp.abs(layer.codebook[...][0] - before[0]))) > 0.0
    # Same draw as a bfloat16 init: the stored values are the bfloat16 values.
    init = jax.random.normal(nnx.Rngs(0).params(), (2, 4), dtype=jnp.bfloat16) * 1e-3
    assert jnp.array_equal(ref.codebook[...], init.astype(jnp.float32))


def test_mlr_codebook_matmul_computes_in_the_manifold_dtype():
    """float64 parameters on a float32 layer: the implicit-codebook matmul runs in float32, like
    the scores, so it returns the float32 result (equal to float32 parameters holding the same
    values) instead of a float64 product."""
    layers = [
        PoincareVQMLR(num_codes=8, dim=4, rngs=nnx.Rngs(0), dtype=jnp.float32, param_dtype=dt)
        for dt in (jnp.float64, jnp.float32)
    ]
    layers[1].mlr.bias[...] = layers[1].mlr.bias[...] + 0.3
    layers[0].mlr.kernel[...] = layers[1].mlr.kernel[...].astype(jnp.float64)
    layers[0].mlr.bias[...] = layers[1].mlr.bias[...].astype(jnp.float64)
    x = _inputs(15, 16, 4, jnp.float32)
    outs = []
    for layer in layers:
        layer.train()
        outs.append(layer(x, 1.0, rngs=nnx.Rngs(4)).quantized)
    assert outs[0].dtype == outs[1].dtype == jnp.float32
    assert jnp.array_equal(outs[0], outs[1])


def test_mlr_codebook_is_the_manifold_dtype_product_of_the_parameters():
    """float32 parameters on a float64 input: the implicit codes are the float64 product
    bias·kernel (exact for float32 factors), as the comment promises, not its float32 rounding
    (the product was formed in the parameter dtype and cast afterwards)."""
    layer = PoincareVQMLR(num_codes=8, dim=4, rngs=nnx.Rngs(0), dtype=jnp.float64, param_dtype=jnp.float32)
    layer.mlr.bias[...] = layer.mlr.bias[...] + 0.3
    layer.eval()
    out = layer(_inputs(15, 16, 4, jnp.float64), 1.0)
    codes_KC = np.asarray(layer.mlr.bias[...], np.float64) * np.asarray(layer.mlr.kernel[...], np.float64)
    assert codes_KC.dtype == np.float64
    assert np.array_equal(np.asarray(out.quantized), codes_KC[np.asarray(out.indices)])


def test_mlr_gumbel_draw_leaves_the_params_stream_alone():
    """An Rngs without ``default``/``gumbel`` streams: the Gumbel draw takes a stream other than
    ``params`` when there is one, so a later init from the same Rngs draws the weights it would
    have drawn without the VQ call. A ``params``-only Rngs still works (and advances ``params``)."""
    _manifold, layer = _mlr(jnp.float32, 4)
    layer.train()
    x = _inputs(14, 8, 4, jnp.float32)
    rngs = nnx.Rngs(params=1, zeta=2)  # iteration order: params, zeta
    layer(x, 1.0, rngs=rngs)
    assert int(rngs["params"].count[...]) == 0
    assert int(rngs["zeta"].count[...]) == 1
    params_only = nnx.Rngs(params=3)
    assert jnp.isfinite(layer(x, 1.0, rngs=params_only).quantized).all()
    assert int(params_only["params"].count[...]) == 1


@pytest.mark.parametrize("layer_cls", [PoincareVQEmbedding, PoincareVQMLR], ids=["embedding", "mlr"])
def test_vq_layers_require_their_arguments(layer_cls):
    """``num_codes``, ``dim`` and ``rngs`` have no default, the constructor takes no positional
    argument and no manifold, and a call (or ``ema_update``) without ``c`` raises ``TypeError``."""
    required = {"num_codes": 4, "dim": 3, "rngs": nnx.Rngs(0)}
    for name in required:
        with pytest.raises(TypeError):
            layer_cls(**{k: v for k, v in required.items() if k != name})
    with pytest.raises(TypeError):
        layer_cls(*required.values())
    with pytest.raises(TypeError):
        layer_cls(Poincare(dtype=jnp.float32), **required)
    layer = layer_cls(**required)
    if layer_cls is PoincareVQMLR:
        layer.eval()
    x = _inputs(0, 5, 3, jnp.float32)
    with pytest.raises(TypeError):
        layer(x)
    out = layer(x, 1.0)
    if layer_cls is PoincareVQEmbedding:
        with pytest.raises(TypeError):
            layer.ema_update(out.z, out.indices)


@pytest.mark.parametrize("layer_cls", [PoincareVQEmbedding, PoincareVQMLR], ids=["embedding", "mlr"])
def test_vq_dtype_is_the_compute_and_output_dtype(layer_cls):
    """``dtype`` is the compute and output dtype, as on every layer: the default ``None`` is the input's
    dtype, so a float64 input gives float64 ``quantized``, ``z`` and ``loss`` (1.7 cast ``quantized`` to
    ``out_dtype``, float32, whatever it computed in). ``dtype=jnp.float32`` on a float64 input computes in
    float32: every output equals the layer's output on the input cast to float32, bit for bit."""
    x64 = _inputs(0, 5, 3, jnp.float64)

    def run(dtype, x):
        layer = layer_cls(num_codes=4, dim=3, rngs=nnx.Rngs(0), dtype=dtype)
        if layer_cls is PoincareVQMLR:
            layer.eval()
        return layer(x, 1.0)

    default = run(None, x64)
    for field in ("quantized", "z", "loss"):
        assert getattr(default, field).dtype == jnp.float64, field
    pinned = run(jnp.float32, x64)
    cast_first = run(None, x64.astype(jnp.float32))
    for field in ("quantized", "z", "loss", "indices"):
        got, want = getattr(pinned, field), getattr(cast_first, field)
        assert got.dtype == want.dtype, field
        assert jnp.array_equal(got, want), field
    assert pinned.quantized.dtype == jnp.float32
