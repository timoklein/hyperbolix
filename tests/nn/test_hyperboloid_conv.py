"""Tests for Hyperboloid convolutional layers and HCat operation.

The shared forward / on-manifold / JIT / gradient / tangent-input contract for
every layer in the library lives in ``test_layer_contract.py``; only
HyperboloidFHCNNConv2D and hcat-specific tests stay here.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from scipy.special import digamma as scipy_digamma

from hyperbolix.manifolds import Hyperboloid
from hyperbolix.nn.hyperboloid_conv import HyperboloidFHCNNConv2D
from hyperbolix.nn.hyperboloid_core import hcat_ambient_dim

# ============================================================================
# HCat Operation Tests
# ============================================================================


@pytest.mark.parametrize("N,n,c", [(2, 3, 1.0), (3, 4, 1.0), (4, 5, 0.5), (1, 3, 1.0)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hcat_output_on_manifold(N, n, c, dtype):
    """Test that HCat output lies on the Hyperboloid manifold."""
    key = jax.random.PRNGKey(42)
    manifold = Hyperboloid(dtype=dtype)

    # Create N points on n-dimensional hyperboloid
    points = []
    for _i in range(N):
        key, subkey = jax.random.split(key)
        tangent = jax.random.normal(subkey, (n,), dtype=dtype) * 0.1
        tangent = tangent.at[0].set(0)  # Set time coordinate to 0 (tangent at origin)
        point = manifold.expmap_0(tangent, c)
        points.append(point)

    points = jnp.stack(points)  # (N, n)

    # Apply HCat
    result = manifold.hcat(points, c)

    # Check output dimension
    # Input: N points of ambient dimension n (manifold dim d = n-1)
    # Output: ambient dimension dN + 1 = (n-1)*N + 1
    d = n - 1  # Manifold dimension
    expected_dim = d * N + 1
    assert result.shape == (expected_dim,), f"Expected shape ({expected_dim},), got {result.shape}"

    # Check output is on manifold
    # For a (dN)-dimensional manifold with curvature c:
    # Lorentz constraint: -x[0]^2 + sum(x[1:]^2) = -1/c
    lorentz_product = -(result[0] ** 2) + jnp.sum(result[1:] ** 2)
    expected = -1.0 / c
    tolerance = 1e-5 if dtype == jnp.float32 else 1e-10
    assert jnp.abs(lorentz_product - expected) < tolerance, f"HCat output not on manifold: {lorentz_product} != {expected}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hcat_single_point(dtype):
    """Test HCat with a single point (edge case N=1)."""
    key = jax.random.PRNGKey(42)
    manifold = Hyperboloid(dtype=dtype)
    n, c = 5, 1.0

    # Create single point
    tangent = jax.random.normal(key, (n,), dtype=dtype) * 0.1
    tangent = tangent.at[0].set(0)
    point = manifold.expmap_0(tangent, c)
    points = point.reshape(1, n)  # (1, n)

    # Apply HCat
    result = manifold.hcat(points, c)

    # For N=1, time coordinate should be sqrt(x[0]^2 + 0) = |x[0]|
    # and space coordinates should just be x[1:]
    assert result.shape == (n,)
    assert jnp.abs(result[0] - jnp.abs(point[0])) < 1e-6
    assert jnp.allclose(result[1:], point[1:], atol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hcat_dimensionality(dtype):
    """Test HCat correctly increases dimensionality."""
    key = jax.random.PRNGKey(42)
    manifold = Hyperboloid(dtype=dtype)
    test_cases = [(2, 3), (3, 4), (5, 6)]

    for N, n in test_cases:
        # Create N points on n-dimensional hyperboloid (n is ambient dim)
        points = []
        for _i in range(N):
            key, subkey = jax.random.split(key)
            tangent = jax.random.normal(subkey, (n,), dtype=dtype) * 0.1
            tangent = tangent.at[0].set(0)
            point = manifold.expmap_0(tangent, 1.0)
            points.append(point)

        points = jnp.stack(points)  # (N, n)

        # Apply HCat
        result = manifold.hcat(points, 1.0)

        # Check dimensionality: (n-1)*N + 1
        d = n - 1  # Manifold dimension
        expected_dim = d * N + 1
        assert result.shape == (expected_dim,), f"Expected ({expected_dim},), got {result.shape}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hcat_time_coordinate_formula(dtype):
    """Test HCat time coordinate computation formula."""
    key = jax.random.PRNGKey(42)
    manifold = Hyperboloid(dtype=dtype)
    N, n, c = 3, 4, 1.0

    # Create N points
    points = []
    for _i in range(N):
        key, subkey = jax.random.split(key)
        tangent = jax.random.normal(subkey, (n,), dtype=dtype) * 0.1
        tangent = tangent.at[0].set(0)
        point = manifold.expmap_0(tangent, c)
        points.append(point)

    points = jnp.stack(points)  # (N, n)

    # Apply HCat
    result = manifold.hcat(points, c)

    # Manually compute expected time coordinate using the CORRECT formula
    # Formula: sqrt(sum(x_i[0]^2) - (N-1)/c)  [note the MINUS]
    time_coords = points[:, 0]  # (N,)
    expected_time = jnp.sqrt(jnp.sum(time_coords**2) - (N - 1) / c)

    tolerance = 1e-5 if dtype == jnp.float32 else 1e-10
    assert jnp.abs(result[0] - expected_time) < tolerance, f"Time coordinate mismatch: {result[0]} != {expected_time}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hcat_space_concatenation(dtype):
    """Test HCat correctly concatenates space coordinates."""
    key = jax.random.PRNGKey(42)
    manifold = Hyperboloid(dtype=dtype)
    N, n, c = 3, 4, 1.0

    # Create N points
    points = []
    for _i in range(N):
        key, subkey = jax.random.split(key)
        tangent = jax.random.normal(subkey, (n,), dtype=dtype) * 0.1
        tangent = tangent.at[0].set(0)
        point = manifold.expmap_0(tangent, c)
        points.append(point)

    points = jnp.stack(points)  # (N, n)

    # Apply HCat
    result = manifold.hcat(points, c)

    # Check space coordinates are correctly concatenated
    expected_space = points[:, 1:].reshape(-1)  # (N*(n-1),)
    actual_space = result[1:]  # (N*n - 1,)

    assert jnp.allclose(actual_space, expected_space, atol=1e-6)


# ============================================================================
# Log-Radius Concatenation Tests (Shi et al. 2026, Sec. 4.3)
# ============================================================================


def _random_hyperboloid_points(key, N, n, c, dtype, scale=0.1):
    """Create N points on the (n-1)-dim hyperboloid (ambient dim n) via expmap_0."""
    manifold = Hyperboloid(dtype=dtype)
    points = []
    for _i in range(N):
        key, subkey = jax.random.split(key)
        tangent = jax.random.normal(subkey, (n,), dtype=dtype) * scale
        tangent = tangent.at[0].set(0)  # tangent at origin (time component 0)
        points.append(manifold.expmap_0(tangent, c))
    return jnp.stack(points)  # (N, n)


def _expected_log_radius(k):
    """E[log ||v||] for v ~ N(0, I_k), from the chi distribution: 0.5*(psi(k/2) + log 2).

    Independent oracle for the log_radius_concat contract — derived from the chi^2
    moment-generating identity, not transcribed from the library's digamma call.
    """
    return 0.5 * (float(scipy_digamma(k / 2.0)) + float(np.log(2.0)))


def _implied_scale(points_Nn, result_A):
    """Recover the scalar block scale the library applied, from its largest spatial entry."""
    ref_flat = np.asarray(points_Nn, dtype=np.float64)[:, 1:].reshape(-1)
    idx = int(np.argmax(np.abs(ref_flat)))
    return float(np.asarray(result_A, dtype=np.float64)[1:][idx] / ref_flat[idx])


@pytest.mark.parametrize("N,n,c", [(2, 3, 1.0), (3, 4, 1.0), (4, 5, 0.5), (1, 3, 1.0)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_radius_concat_output_on_manifold(N, n, c, dtype):
    """Log-radius concat output lies on the (dN)-dimensional Hyperboloid."""
    manifold = Hyperboloid(dtype=dtype)
    points = _random_hyperboloid_points(jax.random.PRNGKey(42), N, n, c, dtype)

    result = manifold.log_radius_concat(points, c)

    d = n - 1
    expected_dim = d * N + 1
    assert result.shape == (expected_dim,)

    lorentz_product = -(result[0] ** 2) + jnp.sum(result[1:] ** 2)
    tolerance = 1e-5 if dtype == jnp.float32 else 1e-10
    assert jnp.abs(lorentz_product - (-1.0 / c)) < tolerance


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_radius_concat_single_point_identity(dtype):
    """For N=1 there is nothing to rescale, so log_radius_concat reduces to hcat (identity)."""
    manifold = Hyperboloid(dtype=dtype)
    n, c = 5, 1.0
    points = _random_hyperboloid_points(jax.random.PRNGKey(42), 1, n, c, dtype)

    result = manifold.log_radius_concat(points, c)

    assert result.shape == (n,)
    # Scale == 1 ⇒ returns the input point and matches the unscaled hcat exactly.
    assert jnp.allclose(result, points[0], atol=1e-6)
    assert jnp.allclose(result, manifold.hcat(points, c), atol=1e-6)
    assert abs(_implied_scale(points, result) - 1.0) < 1e-6


@pytest.mark.parametrize("N,d,c", [(9, 32, 1.0), (9, 3, 1.0), (4, 16, 0.3), (2, 8, 1.0), (3, 5, 2.0)])
def test_log_radius_concat_preserves_expected_log_radius(N, d, c):
    """LogCat's declared contract: E[log‖v_spatial‖] does not move with the block count N.

    Independent oracle — for Gaussian spatial parts ``‖v‖² ~ χ²_k`` so
    ``E[log‖v‖] = ½(ψ(k/2) + log 2)`` (:func:`_expected_log_radius`), computed with
    SciPy and never read from the library. Discriminating cases, all rejected here by
    margins ≥ 0.34 against a 0.02 tolerance: scale 1 (plain ``hcat``, off by
    ``+½·log N``), scale 0 (collapse, ``-inf``), and the inverted digamma difference
    that shipped through hyperbolix 1.0.0 (off by ``+log N`` — *worse* than hcat).
    """
    n_samples = 20_000
    rng = np.random.default_rng(20260731)
    space_SNd = rng.standard_normal((n_samples, N, d))
    time_SN = np.sqrt(1.0 / c + np.sum(space_SNd**2, axis=-1))
    points_SNn = jnp.asarray(np.concatenate([time_SN[..., None], space_SNd], axis=-1), dtype=jnp.float64)

    manifold = Hyperboloid(dtype=jnp.float64)
    out_SA = jax.vmap(manifold.log_radius_concat, in_axes=(0, None))(points_SNn, c)

    measured = float(np.mean(np.log(np.linalg.norm(np.asarray(out_SA)[:, 1:], axis=-1))))
    target = _expected_log_radius(d)  # per-block radius, the quantity that must be preserved
    assert abs(measured - target) < 0.02, f"E[log r] moved: {measured:.4f} vs target {target:.4f}"

    # Not vacuous: plain concatenation (scale 1) sits at the *widened* chi radius instead,
    # which is outside the tolerance above — so scale=1 and scale=0 both fail this test.
    hcat_out_SA = jax.vmap(manifold.hcat, in_axes=(0, None))(points_SNn, c)
    hcat_measured = float(np.mean(np.log(np.linalg.norm(np.asarray(hcat_out_SA)[:, 1:], axis=-1))))
    assert abs(hcat_measured - _expected_log_radius(N * d)) < 0.02  # sampler/oracle agree
    assert abs(hcat_measured - target) > 0.02


@pytest.mark.parametrize("N,n,c", [(2, 3, 1.0), (3, 4, 0.5), (4, 5, 1.0)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_radius_concat_blocks_share_one_shrinking_scale(N, n, c, dtype):
    """Every block is scaled by the *same* scalar, blocks stay in input order, and N>1 shrinks.

    Structural companion to the statistical invariant test: pins the block layout
    (a per-block or per-coordinate scale would fail) without transcribing the digamma
    formula. Widening the spatial dimension must shrink each block, so ``scale < 1``.
    """
    manifold = Hyperboloid(dtype=dtype)
    points = _random_hyperboloid_points(jax.random.PRNGKey(7), N, n, c, dtype)

    result = manifold.log_radius_concat(points, c)

    scale = _implied_scale(points, result)
    expected_space = (scale * np.asarray(points[:, 1:], dtype=np.float64)).reshape(-1)
    tolerance = 1e-5 if dtype == jnp.float32 else 1e-10
    assert np.allclose(np.asarray(result[1:], dtype=np.float64), expected_space, atol=tolerance)
    assert scale < 1.0


@pytest.mark.parametrize("N,n,c", [(2, 3, 1.0), (3, 4, 0.5), (4, 5, 1.0)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_radius_concat_time_formula(N, n, c, dtype):
    """Time coordinate equals sqrt(1/c + s^2 * sum(t_i^2 - 1/c)) for the applied scale s."""
    manifold = Hyperboloid(dtype=dtype)
    points = _random_hyperboloid_points(jax.random.PRNGKey(11), N, n, c, dtype)

    result = manifold.log_radius_concat(points, c)

    scale = _implied_scale(points, result)
    time_coords = np.asarray(points[:, 0], dtype=np.float64)
    expected_time = np.sqrt(1.0 / c + scale**2 * np.sum(time_coords**2 - 1.0 / c))
    tolerance = 1e-5 if dtype == jnp.float32 else 1e-10
    assert abs(float(result[0]) - expected_time) < tolerance


# ============================================================================
# HyperboloidFHCNNConv2D Layer Tests
# ============================================================================


def test_hypconv_hyperboloid_kernel_init():
    """'fan_in' gives std=sqrt(1/hcat_out_ambient_dim) and is the default."""
    manifold = Hyperboloid(dtype=jnp.float32)
    in_channels, out_channels, kernel_size = 9, 17, 3

    layer_fan_in = HyperboloidFHCNNConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        rngs=nnx.Rngs(42),
        init="fan_in",
        input_space="manifold",
        pad_mode="edge",
        dtype=manifold.dtype,
    )
    layer_default = HyperboloidFHCNNConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        rngs=nnx.Rngs(42),
        input_space="manifold",
        pad_mode="edge",
        dtype=manifold.dtype,
    )

    hcat_out_ambient_dim = hcat_ambient_dim(in_channels=in_channels, kernel_size=(kernel_size, kernel_size))
    expected_fan_in_std = float(jnp.sqrt(1.0 / hcat_out_ambient_dim))
    assert abs(float(jnp.std(layer_fan_in.kernel[...])) - expected_fan_in_std) < 0.2 * expected_fan_in_std
    assert jnp.array_equal(layer_default.kernel[...], layer_fan_in.kernel[...])


@pytest.mark.parametrize("init", ["uniform", "default"])
def test_hypconv_hyperboloid_uniform_init_is_removed(init):
    """The contractive ``U(-0.02, 0.02)`` scheme and its alias ``"default"`` are gone (spec section 5, row 5)."""
    with pytest.raises(ValueError, match="init must be 'fan_in'"):
        HyperboloidFHCNNConv2D(
            in_channels=9, out_channels=17, kernel_size=3, input_space="manifold", rngs=nnx.Rngs(42), init=init
        )


def test_hypconv_hyperboloid_default_stack_preserves_spread():
    """A depth-4 stack at the default init keeps the spread of its features.

    The old default ``U(-0.02, 0.02)`` (removed; set by hand below) is width-independent and
    shrinks the spread of the output spatial coordinates about 0.13x per layer at 16 channels and a
    3x3 kernel, so four layers leave ~3e-4 of it: a silently frozen stack. The fan-in default holds
    each layer within 0.99x to 1.09x. Deterministic: float64, fixed seeds. The uniform-kernel stack
    is the witness that the band discriminates.
    """
    dtype = jnp.float64
    c = 1.0
    channels, kernel_size, depth = 16, 3, 4
    manifold = Hyperboloid(dtype=dtype)

    tangent_BHWC = jax.random.normal(jax.random.PRNGKey(0), (4, 8, 8, channels), dtype=dtype) * 0.5
    tangent_BHWC = tangent_BHWC.at[..., 0].set(0.0)  # tangent at the origin
    x0_BHWC = jax.vmap(jax.vmap(jax.vmap(lambda t: manifold.expmap_0(t, c))))(tangent_BHWC)

    def spread(x_BHWC):
        return float(jnp.mean(jnp.std(x_BHWC[..., 1:], axis=(0, 1, 2))))

    def stack_spreads(uniform_kernel=False):
        x_BHWC, spreads = x0_BHWC, [spread(x0_BHWC)]
        for i in range(depth):
            layer = HyperboloidFHCNNConv2D(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                input_space="manifold",
                rngs=nnx.Rngs(i),
                param_dtype=dtype,
                dtype=manifold.dtype,
            )
            if uniform_kernel:  # the removed U(-0.02, 0.02) init
                shape = layer.kernel[...].shape
                layer.kernel[...] = jax.random.uniform(jax.random.PRNGKey(i), shape, dtype=dtype, minval=-0.02, maxval=0.02)
            x_BHWC = layer(x_BHWC, c)
            spreads.append(spread(x_BHWC))
        return spreads

    spreads = stack_spreads()
    for i, (prev, cur) in enumerate(itertools.pairwise(spreads), start=1):
        assert 0.5 * prev < cur < 2.0 * prev, f"layer {i} spread gain {cur / prev:.3g} out of band: {spreads}"

    uniform = stack_spreads(uniform_kernel=True)
    assert uniform[-1] < 1e-2 * uniform[0], f"the 'uniform' witness no longer collapses: {uniform}"


@pytest.mark.parametrize("c", [0.5, 1.0])
def test_hypconv_hyperboloid_1x1_matches_numpy_fhcnn(c):
    """A 1x1 conv is HCat(single point) = identity followed by the FHCNN linear map.

    Value oracle (audit A6-02): the whole pipeline is transcribed in NumPy from
    Bdeir et al. 2024 --- ``z = W x + b``, spatial output ``z_s`` kept as is, time
    coordinate reconstructed as ``sqrt(||z_s||^2 + 1/c)``. A collapsed or negated
    spatial branch, or a mis-wired patch reshape, fails here.
    """
    dtype = jnp.float64
    manifold = Hyperboloid(dtype=dtype)
    batch, height, width, in_channels, out_channels = 2, 3, 3, 4, 5

    v = jax.random.normal(jax.random.PRNGKey(0), (batch, height, width, in_channels), dtype=dtype) * 0.3
    v = v.at[..., 0].set(0.0)
    x = jax.vmap(jax.vmap(jax.vmap(lambda p: manifold.expmap_0(p, c))))(v)

    layer = HyperboloidFHCNNConv2D(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=1,
        padding="VALID",
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        input_space="manifold",
        pad_mode="edge",
        dtype=manifold.dtype,
    )
    layer.kernel[...] = jax.random.normal(jax.random.PRNGKey(1), (out_channels, in_channels), dtype=dtype) * 0.4
    layer.bias[...] = jax.random.normal(jax.random.PRNGKey(2), (1, out_channels), dtype=dtype) * 0.2

    y = layer(x, c)

    x_NC = np.asarray(x, dtype=np.float64).reshape(-1, in_channels)
    z_NO = x_NC @ np.asarray(layer.kernel[...], dtype=np.float64).T + np.asarray(layer.bias[...], dtype=np.float64)
    ys_ND = z_NO[:, 1:]
    yt_N1 = np.sqrt(np.sum(ys_ND**2, axis=-1, keepdims=True) + 1.0 / c)
    expected = np.concatenate([yt_N1, ys_ND], axis=-1).reshape(batch, height, width, out_channels)

    assert np.allclose(np.asarray(y), expected, atol=1e-12)
    assert np.max(np.abs(expected[..., 1:])) > 0.05  # oracle is non-degenerate


def test_hypconv_hyperboloid_invalid_init_errors():
    with pytest.raises(ValueError, match="init"):
        HyperboloidFHCNNConv2D(
            in_channels=9,
            out_channels=17,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            init="bogus",
            input_space="manifold",
            pad_mode="edge",
            dtype=jnp.float32,
        )


# --------------------------------------------------------------------------- #
# pad_mode on HyperboloidFHCNNConv2D (default "origin"; 1.7: "edge") and extract_patches validation
# --------------------------------------------------------------------------- #
def _feature_map(c, dtype=jnp.float64, shape=(2, 5, 6, 4), seed=0):
    space = np.random.default_rng(seed).standard_normal((*shape[:-1], shape[-1] - 1)) * 0.4
    time = np.sqrt(np.sum(space**2, axis=-1, keepdims=True) + 1.0 / c)
    return jnp.asarray(np.concatenate([time, space], axis=-1), dtype=dtype)


def _pad_by_hand(x, c, pad_mode, pad=1):
    """Pad H and W by ``pad`` on each side: border replication or the origin (1/sqrt(c), 0, ...)."""
    widths = ((0, 0), (pad, pad), (pad, pad), (0, 0))
    if pad_mode == "edge":
        return jnp.pad(x, widths, mode="edge")
    origin = jnp.zeros(x.shape[-1], dtype=x.dtype).at[0].set(1.0 / np.sqrt(c))
    padded = jnp.broadcast_to(origin, (x.shape[0], x.shape[1] + 2 * pad, x.shape[2] + 2 * pad, x.shape[3]))
    return padded.at[:, pad:-pad, pad:-pad, :].set(x)


@pytest.mark.parametrize("pad_mode", ["edge", "origin"])
@pytest.mark.parametrize("c", [0.3, 1.0])
def test_hypconv_hyperboloid_pad_mode_matches_padding_by_hand(pad_mode, c):
    """SAME with ``pad_mode`` equals VALID on the input padded by hand, with the same weights."""
    manifold = Hyperboloid(dtype=jnp.float64)
    kwargs = {"param_dtype": jnp.float64}  # a fresh nnx.Rngs(0) per layer: the same weights
    conv_kw = {"in_channels": 4, "out_channels": 5, "kernel_size": 3, "input_space": "manifold", "dtype": manifold.dtype}
    same = HyperboloidFHCNNConv2D(**conv_kw, padding="SAME", pad_mode=pad_mode, rngs=nnx.Rngs(0), **kwargs)
    valid = HyperboloidFHCNNConv2D(**conv_kw, padding="VALID", rngs=nnx.Rngs(0), **kwargs)
    x = _feature_map(c)
    np.testing.assert_allclose(
        np.asarray(same(x, c)), np.asarray(valid(_pad_by_hand(x, c, pad_mode), c)), rtol=1e-13, atol=1e-13
    )


def test_hypconv_hyperboloid_pad_mode_defaults_to_origin():
    """The 2.0 default is ``"origin"`` (1.7: ``"edge"``), and ``pad_mode="edge"`` still gives the 1.7 layer."""
    x = _feature_map(1.0, dtype=jnp.float32)
    conv_kw = {"in_channels": 4, "out_channels": 5, "kernel_size": 3, "input_space": "manifold"}
    default = HyperboloidFHCNNConv2D(**conv_kw, rngs=nnx.Rngs(0))
    origin = HyperboloidFHCNNConv2D(**conv_kw, pad_mode="origin", rngs=nnx.Rngs(0))
    edge = HyperboloidFHCNNConv2D(**conv_kw, pad_mode="edge", rngs=nnx.Rngs(0))
    assert default.pad_mode == "origin"
    y_default, y_edge = default(x, 1.0), edge(x, 1.0)
    assert jnp.array_equal(y_default, origin(x, 1.0))
    # Only the border differs; the interior never reads a padded pixel.
    assert jnp.array_equal(y_default[:, 1:-1, 1:-1], y_edge[:, 1:-1, 1:-1])
    assert not jnp.allclose(y_default, y_edge)
    # The edge layer pads by replication, as in 1.7.
    valid = HyperboloidFHCNNConv2D(**conv_kw, padding="VALID", rngs=nnx.Rngs(0))
    np.testing.assert_allclose(np.asarray(y_edge), np.asarray(valid(_pad_by_hand(x, 1.0, "edge"), 1.0)), rtol=1e-6, atol=1e-6)


def test_extract_patches_pad_mode_defaults_to_origin():
    """``extract_patches`` pads with the origin by default (1.7: ``"edge"``), so SAME padding needs ``c``."""
    from hyperbolix.nn import extract_patches

    c = 0.5
    x = _feature_map(c)
    geometry = {"kernel_size": (3, 3), "stride": (1, 1), "padding": "SAME"}
    default = extract_patches(x, c, **geometry)
    assert jnp.array_equal(default, extract_patches(x, c, **geometry, pad_mode="origin"))
    # The top-left patch reads the origin (1/sqrt(c), 0, ...) above and left of the map.
    np.testing.assert_allclose(np.asarray(default[:, 0, 0, 0, 0]), np.tile([1.0 / np.sqrt(c), 0.0, 0.0, 0.0], (2, 1)))
    edge = extract_patches(x, c, **geometry, pad_mode="edge")
    assert jnp.array_equal(edge, extract_patches(_pad_by_hand(x, c, "edge"), None, **{**geometry, "padding": "VALID"}))
    assert jnp.array_equal(edge, extract_patches(x, None, **geometry, pad_mode="edge"))  # edge reads no c
    with pytest.raises(ValueError, match="curvature"):
        extract_patches(x, None, **geometry)


def test_extract_patches_convolution_is_pinned_at_highest():
    """The patch-extraction convolution reads its input at ``HIGHEST``.

    XLA extracts the patches as a convolution against a 0/1 filter. At JAX's default precision a GPU
    runs it in TF32, which rounds every input coordinate to a 10-bit mantissa; on CPU both settings
    are the same arithmetic, so the pin shows only in the traced ``precision`` parameter.
    """
    from hyperbolix.nn import extract_patches

    x = _feature_map(0.5)
    jaxpr = jax.make_jaxpr(lambda a: extract_patches(a, 0.5, kernel_size=(3, 3), stride=(1, 1), padding="SAME"))(x).jaxpr
    convs = [e for e in jaxpr.eqns if e.primitive.name == "conv_general_dilated"]
    assert len(convs) == 1
    precision = convs[0].params["precision"]
    assert precision is not None and precision[0] == jax.lax.Precision.HIGHEST  # the input operand


def test_hypconv_hyperboloid_rejects_invalid_pad_mode():
    with pytest.raises(ValueError, match="pad_mode"):
        HyperboloidFHCNNConv2D(
            in_channels=4,
            out_channels=5,
            kernel_size=3,
            rngs=nnx.Rngs(0),
            pad_mode="zeros",
            input_space="manifold",
            dtype=jnp.float32,
        )


@pytest.mark.parametrize("padding", ["same", "FULL", "valid"])
def test_extract_patches_rejects_invalid_padding(padding):
    """An unknown padding string fell through to VALID without a word."""
    from hyperbolix.nn import extract_patches

    with pytest.raises(ValueError, match="padding"):
        extract_patches(_feature_map(1.0), None, kernel_size=(3, 3), stride=(1, 1), padding=padding, pad_mode="edge")


@pytest.mark.parametrize("pad_mode", ["zeros", "Origin", "reflect"])
def test_extract_patches_rejects_invalid_pad_mode(pad_mode):
    """An unknown pad_mode fell through to edge padding without a word."""
    from hyperbolix.nn import extract_patches

    with pytest.raises(ValueError, match="pad_mode"):
        extract_patches(_feature_map(1.0), 1.0, kernel_size=(3, 3), stride=(1, 1), padding="SAME", pad_mode=pad_mode)


# --------------------------------------------------------------------------- #
# Native HCat convolution (1.7): conv of the spatial map + window-summed time, no patch tensor
# --------------------------------------------------------------------------- #
# (kernel, stride, padding, pad_mode, input height/width): odd and even kernels, non-square kernels
# and inputs, stride 1 and 2, SAME and VALID, both pad modes.
NATIVE_CONV_GEOMETRIES = [
    ((3, 3), (1, 1), "SAME", "edge", (5, 6)),
    ((3, 3), (1, 1), "SAME", "origin", (5, 6)),
    ((3, 3), (2, 2), "SAME", "edge", (7, 6)),
    ((3, 3), (2, 2), "SAME", "origin", (7, 6)),
    ((2, 2), (1, 1), "SAME", "edge", (5, 4)),
    ((2, 2), (1, 1), "SAME", "origin", (5, 4)),
    ((2, 3), (2, 1), "SAME", "origin", (6, 5)),
    ((4, 2), (1, 2), "SAME", "edge", (6, 5)),
    ((3, 3), (1, 1), "VALID", "edge", (5, 6)),
    ((2, 2), (2, 2), "VALID", "origin", (6, 7)),
    ((1, 1), (1, 1), "SAME", "origin", (3, 4)),
]


def _geometry_id(geometry):
    kernel, stride, padding, pad_mode, (height, width) = geometry
    return f"k{kernel}-s{stride}-{padding}-{pad_mode}-{height}x{width}"


def _hcat_of_patches(x, manifold, kernel_size, stride, padding, pad_mode, c):
    """The 1.6 route: explicit patches, then one `hcat` per patch. Returns (B, H', W', A)."""
    from hyperbolix.nn import extract_patches

    patches = extract_patches(x, c, kernel_size=kernel_size, stride=stride, padding=padding, pad_mode=pad_mode)
    batch, out_h, out_w, kh, kw, in_c = patches.shape
    hcat_NA = jax.vmap(manifold.hcat, in_axes=(0, None))(patches.reshape(-1, kh * kw, in_c), c)
    return hcat_NA.reshape(batch, out_h, out_w, -1)


@pytest.mark.parametrize("geometry", NATIVE_CONV_GEOMETRIES, ids=_geometry_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_native_hcat_conv_equals_linear_map_of_hcat_patches(geometry, dtype):
    """conv(spatial map, W[1:]) + t * W[0] equals hcat(patches) @ W, patch by patch.

    Pins the reshape order of the kernel (point-major (kh, kw) blocks of D spatial channels), the
    padding split and fill of both pad modes, and the strides against `extract_patches` + `hcat`.
    """
    from hyperbolix.nn.hyperboloid_conv import _hcat_conv_operands, _hcat_conv_product

    kernel_size, stride, padding, pad_mode, (height, width) = geometry
    c = 0.7
    manifold = Hyperboloid(dtype=dtype)
    x = _feature_map(c, dtype=dtype, shape=(2, height, width, 4), seed=3)
    hcat_BHWA = _hcat_of_patches(x, manifold, kernel_size, stride, padding, pad_mode, c)
    W_AO = jnp.asarray(np.random.default_rng(1).standard_normal((hcat_BHWA.shape[-1], 5)), dtype=dtype)
    expected = jnp.einsum("bhwa,ao->bhwo", hcat_BHWA, W_AO, precision=jax.lax.Precision.HIGHEST)

    xs, time = _hcat_conv_operands(x, manifold, kernel_size, stride, padding, pad_mode, c)
    got = _hcat_conv_product(xs, time, W_AO, kernel_size, stride, jax.lax.Precision.HIGHEST)

    assert got.dtype == dtype and got.shape == expected.shape
    rtol = 1e-12 if dtype == jnp.float64 else 2e-6
    np.testing.assert_allclose(np.asarray(time[..., 0]), np.asarray(hcat_BHWA[..., 0]), rtol=rtol)
    scale = float(np.max(np.abs(np.asarray(expected))))
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=0, atol=rtol * scale)


# --------------------------------------------------------------------------- #
# HyperboloidFHCNNConv2D native convolution (1.7) against the 1.6 patch path
# --------------------------------------------------------------------------- #
def _hypconv_patch_path(conv, x, c):
    """HyperboloidFHCNNConv2D as computed up to 1.6: patches, `hcat`, `_fhcnn_forward(normalize=False)`."""
    from hyperbolix.nn.hyperboloid_conv import _map_input_to_manifold
    from hyperbolix.nn.hyperboloid_linear import _fhcnn_forward, _layer_hyperboloid

    manifold = _layer_hyperboloid(conv.dtype, x)
    x = _map_input_to_manifold(x, manifold, conv.input_space, c)
    hcat_BHWA = _hcat_of_patches(x, manifold, conv.kernel_size, conv.stride, conv.padding, conv.pad_mode, c)
    batch, out_h, out_w, hcat_dim = hcat_BHWA.shape
    out_NC = _fhcnn_forward(
        hcat_BHWA.reshape(-1, hcat_dim),
        conv.kernel[...],
        conv.bias[...],
        manifold,
        c,
        "manifold",
        None,
        False,
        conv.scale,
        1e-5,
    )
    return out_NC.reshape(batch, out_h, out_w, conv.out_channels)


def _max_rel_diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _hypconv(geometry, dtype, seed=0, init="fan_in"):
    kernel, stride, padding, pad_mode, _ = geometry
    conv = HyperboloidFHCNNConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=kernel,
        input_space="manifold",
        rngs=nnx.Rngs(seed),
        stride=stride,
        padding=padding,
        pad_mode=pad_mode,
        init=init,
        dtype=dtype,
        param_dtype=dtype,
    )
    # A nonzero bias, so the bias term of the native path is exercised (the init is zero).
    conv.bias[...] = jnp.asarray(np.linspace(-0.2, 0.3, 6)[None, :], dtype=dtype)
    return conv


@pytest.mark.parametrize("geometry", NATIVE_CONV_GEOMETRIES, ids=_geometry_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_hyperboloid_native_matches_patch_path(geometry, dtype):
    """The native convolution gives the 1.6 patch-path output: float64 to 1e-12, float32 to rounding.

    Both paths run under matmul precision "highest": the patch path's weight GEMM follows the JAX default on
    purpose (TF32 on an A100, ~1e-4 relative), and this test is about the two paths computing the same
    function, not about the precision mode. A no-op on CPU.
    """
    c = 0.7
    conv = _hypconv(geometry, dtype)
    x = _feature_map(c, dtype=dtype, shape=(2, *geometry[4], 4), seed=1)
    with jax.default_matmul_precision("highest"):
        got, expected = conv(x, c), _hypconv_patch_path(conv, x, c)
    assert got.dtype == expected.dtype == dtype and got.shape == expected.shape
    assert _max_rel_diff(got, expected) <= (1e-12 if dtype == jnp.float64 else 2e-6)


def test_hypconv_hyperboloid_native_matches_patch_path_uniform_kernel_and_tangent_input():
    """The same with a ``U(-0.02, 0.02)`` kernel and tangent input (expmap_0 before the convolution)."""
    c, dtype = 0.4, jnp.float64
    geometry = NATIVE_CONV_GEOMETRIES[2]
    conv = HyperboloidFHCNNConv2D(
        in_channels=4,
        out_channels=6,
        kernel_size=3,
        input_space="tangent",
        rngs=nnx.Rngs(3),
        stride=2,
        dtype=dtype,
    )
    kernel_shape = conv.kernel[...].shape
    conv.kernel[...] = jax.random.uniform(
        jax.random.PRNGKey(3), kernel_shape, dtype=conv.kernel[...].dtype, minval=-0.02, maxval=0.02
    )
    x = jnp.asarray(np.random.default_rng(2).standard_normal((2, *geometry[4], 4)) * 0.5, dtype=dtype).at[..., 0].set(0.0)
    assert _max_rel_diff(conv(x, c), _hypconv_patch_path(conv, x, c)) <= 1e-12


@pytest.mark.parametrize("geometry", NATIVE_CONV_GEOMETRIES[:4] + NATIVE_CONV_GEOMETRIES[9:10], ids=_geometry_id)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_hypconv_hyperboloid_native_gradients_match_patch_path(geometry, dtype):
    """d/dx, d/d(kernel, bias) and d/dc of a weighted output sum equal those of the patch path.

    Both paths run under matmul precision "highest": the patch path's weight GEMM follows the JAX default on
    purpose (TF32 on an A100, ~1e-4 relative), and this test is about the two paths computing the same
    function, not about the precision mode. A no-op on CPU.
    """
    c = jnp.asarray(0.7, dtype=dtype)
    conv = _hypconv(geometry, dtype)
    x = _feature_map(0.7, dtype=dtype, shape=(2, *geometry[4], 4), seed=1)
    graphdef, params = nnx.split(conv)
    probe = jnp.asarray(np.random.default_rng(5).standard_normal(conv(x, c).shape), dtype=dtype)

    def grads(forward):
        def loss(params, x, c):
            return jnp.sum(forward(nnx.merge(graphdef, params), x, c) * probe)

        return jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(params, x, c)  # jit: the training case

    with jax.default_matmul_precision("highest"):  # set while the jitted gradients are traced
        g_new = grads(lambda m, x, c: m(x, c))
        g_old = grads(_hypconv_patch_path)
    tol = 1e-11 if dtype == jnp.float64 else 2e-5
    for new, old in zip(jax.tree.leaves(g_new), jax.tree.leaves(g_old), strict=True):
        assert np.all(np.isfinite(np.asarray(new)))
        assert _max_rel_diff(new, old) <= tol
    # The dead kernel row 0 gets an exactly zero gradient on both paths.
    kernel_grad = np.asarray(g_new[0]["kernel"][...])
    assert np.array_equal(kernel_grad[0], np.zeros_like(kernel_grad[0]))


def test_hypconv_hyperboloid_native_jit_and_vmap_over_parameters():
    """A vmap over stacked parameter sets (a grouped convolution) compiles and matches each set alone."""
    c, dtype = 0.7, jnp.float64
    geometry = NATIVE_CONV_GEOMETRIES[0]
    convs = [_hypconv(geometry, dtype, seed=s) for s in range(3)]
    graphdef = nnx.split(convs[0])[0]
    stacked = jax.tree.map(lambda *a: jnp.stack(a), *[nnx.split(m)[1] for m in convs])
    x = _feature_map(c, dtype=dtype, shape=(2, *geometry[4], 4), seed=1)

    batched = jax.jit(jax.vmap(lambda p: nnx.merge(graphdef, p)(x, c)))(stacked)
    for i, conv in enumerate(convs):
        assert _max_rel_diff(batched[i], _hypconv_patch_path(conv, x, c)) <= 1e-12
    xs = jnp.stack([_feature_map(c, dtype=dtype, shape=(2, *geometry[4], 4), seed=s) for s in range(3)])
    both = jax.jit(jax.vmap(lambda p, x: nnx.merge(graphdef, p)(x, c)))(stacked, xs)
    for i, conv in enumerate(convs):
        assert _max_rel_diff(both[i], _hypconv_patch_path(conv, xs[i], c)) <= 1e-12


@pytest.mark.parametrize("bad", [np.inf, np.nan])
@pytest.mark.parametrize("pad_mode", ["origin", "edge"])
def test_hypconv_hyperboloid_non_finite_time_coordinate_stays_non_finite(bad, pad_mode):
    """An inf or NaN time coordinate in one pixel makes every output that reads it NaN, as with `hcat`."""
    c, dtype = 1.0, jnp.float32
    conv = HyperboloidFHCNNConv2D(
        in_channels=4, out_channels=6, kernel_size=3, rngs=nnx.Rngs(0), pad_mode=pad_mode, input_space="manifold", dtype=dtype
    )
    x = _feature_map(c, dtype=dtype, shape=(1, 5, 5, 4)).at[0, 2, 2, 0].set(bad)
    got, expected = np.asarray(conv(x, c)), np.asarray(_hypconv_patch_path(conv, x, c))
    reads_bad = np.zeros((5, 5), dtype=bool)
    reads_bad[1:4, 1:4] = True  # the 3x3 windows (stride 1, SAME) that contain pixel (2, 2)
    assert np.all(np.isnan(got[0][reads_bad]))
    assert np.all(np.isfinite(got[0][~reads_bad]))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))


def test_hypconv_hyperboloid_native_rounds_like_patch_path_in_bfloat16():
    """In bfloat16 the native path rounds close to the one matmul it replaces.

    Splitting `hcat(patch) @ W` into a convolution plus a time term, and the patch's squared norm
    into a per-pixel and a per-window sum, added bfloat16 roundings of terms that cancel. The window
    sums now run in float32 and are rounded once, as `hcat`'s sum is, and the time term is added to
    the convolution in float32: one extra rounding instead of two. On this input (CPU) the share of
    outputs bitwise equal to the patch path rose from 0.65 to 0.80.
    """
    c, dtype = 0.7, jnp.bfloat16
    conv = HyperboloidFHCNNConv2D(
        in_channels=9,
        out_channels=12,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        param_dtype=dtype,
        input_space="manifold",
        pad_mode="edge",
        dtype=dtype,
    )
    conv.bias[...] = jnp.asarray(np.linspace(-0.2, 0.3, 12)[None, :], dtype=dtype)
    x = _feature_map(c, dtype=dtype, shape=(4, 8, 8, 9), seed=1)
    got, expected = conv(x, c), _hypconv_patch_path(conv, x, c)
    assert got.dtype == expected.dtype == dtype
    bit_equal = float(np.mean(np.asarray(got.view(jnp.uint16)) == np.asarray(expected.view(jnp.uint16))))
    assert bit_equal >= 0.74
    assert _max_rel_diff(got, expected) <= 2.0**-7


# --------------------------------------------------------------------------- #
# 2.0 signatures: keyword-only constructors, required arguments, curvature required at call time
# --------------------------------------------------------------------------- #
# (class, constructor keywords without rngs, input shape, required constructor arguments)
_SIGNATURE_CASES = {
    "fhcnn_conv": (
        HyperboloidFHCNNConv2D,
        {"in_channels": 4, "out_channels": 5, "kernel_size": 3, "input_space": "manifold"},
        (2, 4, 4, 4),
        ("in_channels", "out_channels", "kernel_size", "input_space", "rngs"),
    ),
}


@pytest.mark.parametrize("name", sorted(_SIGNATURE_CASES))
def test_signature_requires_arguments_and_curvature(name):
    """A constructor without one of its required arguments, a positional constructor and a call without ``c``
    raise ``TypeError`` instead of running with a silent default."""
    cls, kwargs, x_shape, required = _SIGNATURE_CASES[name]
    full = {**kwargs, "rngs": nnx.Rngs(0)}
    layer = cls(**full)
    x = jnp.zeros(x_shape, dtype=jnp.float32).at[..., 0].set(1.0)  # the origin at c = 1
    assert layer(x, 1.0).shape[:-1] == x_shape[:-1]
    with pytest.raises(TypeError, match="'c'"):
        layer(x)
    for arg in required:
        with pytest.raises(TypeError, match=f"'{arg}'"):
            cls(**{k: v for k, v in full.items() if k != arg})
    with pytest.raises(TypeError, match="positional"):
        cls(*kwargs.values(), rngs=nnx.Rngs(0))
