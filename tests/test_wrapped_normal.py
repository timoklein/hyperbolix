"""Tests for the wrapped normal distribution (hyperboloid and Poincaré ball).

Dimension key:
  N: number of points      S: sample dimensions (from sample_shape)
  B: batch dimensions (from a batched mean)
  D: spatial dim (n)       A: ambient dim (n+1, hyperboloid time coordinate first)
  Q: radial quadrature nodes                T: angular quadrature nodes
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats

from hyperbolix.distributions import wrapped_normal_hyperboloid, wrapped_normal_poincare
from hyperbolix.distributions._common import gaussian_log_prob, sigma_to_cov
from hyperbolix.distributions._wrapped_normal_base import _log_det_jacobian_from_r, _taylor_gate_threshold
from hyperbolix.manifolds import Hyperboloid, Poincare
from hyperbolix.manifolds import isometry_mappings as iso
from hyperbolix.manifolds.hyperboloid import VERSION_DEFAULT

# Most tests here pass the deprecated ``sigma`` on purpose: it keeps its meaning until 2.0, so its path stays
# under test. The tests of the deprecation itself record the warning with ``pytest.warns``.
pytestmark = pytest.mark.filterwarnings("ignore:`sigma` is deprecated:DeprecationWarning")

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _create_hyperboloid_origin(manifold: Hyperboloid, c: float, dim: int, dtype: jnp.dtype) -> jnp.ndarray:
    """Create hyperboloid origin via class-based expmap at the origin."""
    tangent_0 = jnp.zeros(dim + 1, dtype=dtype)
    return manifold.expmap_0(tangent_0, c)


def _batch_is_on_hyperboloid(manifold: Hyperboloid, points: jnp.ndarray, c: float, atol: float = 1e-5) -> bool:
    """Check if all points in batch are on hyperboloid."""
    is_in = jax.vmap(lambda p: manifold.is_in_manifold(p, c=c, atol=atol))
    return bool(jnp.all(is_in(points)))


def _batch_is_in_poincare(manifold: Poincare, points: jnp.ndarray, c: float, atol: float = 1e-5) -> bool:
    """Check if all points in batch are in Poincaré ball."""
    is_in = jax.vmap(lambda p: manifold.is_in_manifold(p, c=c, atol=atol))
    return bool(jnp.all(is_in(points)))


# ---------------------------------------------------------------------------
# Tests - Sampling
# ---------------------------------------------------------------------------


def test_sample_single_point_isotropic(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test basic sampling with a single mean point and isotropic covariance."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create mean at origin in H^2 (3D ambient space)
    c = 1.0
    hyperboloid = Hyperboloid(dtype=dtype)
    mu = _create_hyperboloid_origin(hyperboloid, c, dim=2, dtype=dtype)

    # Sample with isotropic covariance
    sigma = 0.1
    z = wrapped_normal_hyperboloid.sample(key, mu, sigma, c)

    # Check output shape
    assert z.shape == (3,), f"Expected shape (3,), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"

    # Check point is on manifold
    assert hyperboloid.is_in_manifold(z, c, atol=atol), "Sampled point not on hyperboloid"

    # JIT must reproduce the eager draw exactly (folded in from the former standalone
    # test_sample_jit_compatibility, which only re-asserted the eager properties above).
    sample_jit = jax.jit(wrapped_normal_hyperboloid.sample, static_argnames=["sample_shape"])
    assert jnp.allclose(sample_jit(key, mu, sigma, c, sample_shape=()), z, atol=atol)


def test_sample_shape_parameter(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test that sample_shape parameter works correctly."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create mean
    c = 1.0
    hyperboloid = Hyperboloid(dtype=dtype)
    mu = _create_hyperboloid_origin(hyperboloid, c, dim=2, dtype=dtype)
    sigma = 0.1

    # Sample with sample_shape
    z = wrapped_normal_hyperboloid.sample(key, mu, sigma, c, sample_shape=(5, 3))

    # Check output shape: sample_shape + mu.shape
    assert z.shape == (5, 3, 3), f"Expected shape (5, 3, 3), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"

    # Check all points are on manifold
    z_flat = z.reshape(-1, 3)
    assert _batch_is_on_hyperboloid(hyperboloid, z_flat, c, atol=atol), "Not all sampled points on hyperboloid"


def test_sample_diagonal_covariance(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test sampling with diagonal covariance."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create mean in H^2
    c = 1.0
    hyperboloid = Hyperboloid(dtype=dtype)
    mu = _create_hyperboloid_origin(hyperboloid, c, dim=2, dtype=dtype)

    # Diagonal covariance for spatial dimension (n=2)
    sigma_diag = jnp.array([0.1, 0.2], dtype=dtype)

    z = wrapped_normal_hyperboloid.sample(key, mu, sigma_diag, c)

    # Check output shape
    assert z.shape == (3,), f"Expected shape (3,), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"

    # Check point is on manifold
    assert hyperboloid.is_in_manifold(z, c, atol=atol), "Sampled point not on hyperboloid"


def test_sample_full_covariance(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test sampling with full covariance matrix."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create mean in H^2
    c = 1.0
    hyperboloid = Hyperboloid(dtype=dtype)
    mu = _create_hyperboloid_origin(hyperboloid, c, dim=2, dtype=dtype)

    # Full covariance for spatial dimension (n=2)
    sigma_full = jnp.array([[0.1, 0.01], [0.01, 0.1]], dtype=dtype)

    z = wrapped_normal_hyperboloid.sample(key, mu, sigma_full, c)

    # Check output shape
    assert z.shape == (3,), f"Expected shape (3,), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"

    # Check point is on manifold
    assert hyperboloid.is_in_manifold(z, c, atol=atol), "Sampled point not on hyperboloid"


def test_sample_dtype_propagation(tolerance: tuple[float, float]) -> None:
    """Test that dtype parameter is respected."""
    key = jax.random.PRNGKey(42)
    _atol, _rtol = tolerance

    # Create mean in H^2 with float32
    c = 1.0
    hyperboloid_f32 = Hyperboloid(dtype=jnp.float32)
    hyperboloid_f64 = Hyperboloid(dtype=jnp.float64)
    mu = _create_hyperboloid_origin(hyperboloid_f32, c, dim=2, dtype=jnp.float32)
    sigma = 0.1

    # Sample with explicit float64 dtype
    z_f64 = wrapped_normal_hyperboloid.sample(key, mu, sigma, c, dtype=jnp.float64)

    assert z_f64.dtype == jnp.float64, f"Expected dtype float64, got {z_f64.dtype}"
    assert hyperboloid_f64.is_in_manifold(z_f64, c, atol=1e-10), "Float64 sample not on hyperboloid"

    # Sample with explicit float32 dtype
    z_f32 = wrapped_normal_hyperboloid.sample(key, mu, sigma, c, dtype=jnp.float32)

    assert z_f32.dtype == jnp.float32, f"Expected dtype float32, got {z_f32.dtype}"
    assert hyperboloid_f32.is_in_manifold(z_f32, c, atol=1e-5), "Float32 sample not on hyperboloid"


def test_sample_batched_means(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test sampling with batched mean points."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create batch of means in H^2
    c = 1.0
    hyperboloid = Hyperboloid(dtype=dtype)
    mu_batch = jnp.array(
        [
            [1.0, 0.0, 0.0],  # origin
            [1.0, 0.1, 0.1],  # another point (will be projected)
        ],
        dtype=dtype,
    )
    # Project to ensure they're on manifold
    mu_batch = jax.vmap(lambda m: hyperboloid.proj(m, c))(mu_batch)

    sigma = 0.1

    z = wrapped_normal_hyperboloid.sample(key, mu_batch, sigma, c)

    # Check output shape: should match mu_batch.shape
    assert z.shape == (2, 3), f"Expected shape (2, 3), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"

    # Check all points are on manifold
    assert _batch_is_on_hyperboloid(hyperboloid, z, c, atol=atol), "Not all batched samples on hyperboloid"


def test_sample_different_curvatures(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test sampling with different curvature values."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance
    hyperboloid = Hyperboloid(dtype=dtype)

    for c in [0.5, 1.0, 2.0]:
        mu = _create_hyperboloid_origin(hyperboloid, c, dim=2, dtype=dtype)
        sigma = 0.1

        z = wrapped_normal_hyperboloid.sample(key, mu, sigma, c)

        assert z.shape == (3,), f"Expected shape (3,), got {z.shape}"
        assert hyperboloid.is_in_manifold(z, c, atol=atol), f"Sample not on hyperboloid with c={c}"


# ---------------------------------------------------------------------------
# Tests - JAX Compatibility
# ---------------------------------------------------------------------------


def test_sample_vmap_compatibility(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test that sampling works with JAX vmap."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create multiple keys
    keys = jax.random.split(key, 10)

    c = 1.0
    hyperboloid = Hyperboloid(dtype=dtype)
    mu = _create_hyperboloid_origin(hyperboloid, c, dim=2, dtype=dtype)
    sigma = 0.1

    # vmap over keys
    sample_vmap = jax.vmap(lambda k: wrapped_normal_hyperboloid.sample(k, mu, sigma, c))
    z_batch = sample_vmap(keys)

    assert z_batch.shape == (10, 3), f"Expected shape (10, 3), got {z_batch.shape}"
    assert _batch_is_on_hyperboloid(hyperboloid, z_batch, c, atol=atol), "Not all vmapped samples on hyperboloid"


def test_sample_gradient_flow(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test that sampling is differentiable w.r.t. mean."""
    key = jax.random.PRNGKey(42)
    _atol, _rtol = tolerance

    c = 1.0
    hyperboloid = Hyperboloid(dtype=dtype)
    mu = _create_hyperboloid_origin(hyperboloid, c, dim=3, dtype=dtype)
    sigma = 0.1

    # Define a simple loss that uses sampling
    def loss_fn(mu_param):
        # Sample and compute some loss (e.g., distance from origin)
        z = wrapped_normal_hyperboloid.sample(key, mu_param, sigma, c)
        origin = _create_hyperboloid_origin(hyperboloid, c, dim=3, dtype=dtype)
        dist = hyperboloid.dist(z, origin, c, version_idx=VERSION_DEFAULT)
        return dist

    # Compute gradient
    grad_mu = jax.grad(loss_fn)(mu)

    # Check that gradient is finite and has correct shape
    assert grad_mu.shape == mu.shape, f"Gradient shape mismatch: {grad_mu.shape} vs {mu.shape}"
    assert jnp.all(jnp.isfinite(grad_mu)), "Gradient contains NaN or Inf"


# ---------------------------------------------------------------------------
# Tests - Helper Functions
# ---------------------------------------------------------------------------


def test_embed_spatial_0_single(dtype: jnp.dtype) -> None:
    """Test embedding a single spatial vector at origin."""
    hyperboloid = Hyperboloid(dtype=dtype)
    v_spatial = jnp.array([0.1, 0.2], dtype=dtype)
    v_tangent = hyperboloid.embed_spatial_0(v_spatial)

    assert v_tangent.shape == (3,), f"Expected shape (3,), got {v_tangent.shape}"
    assert v_tangent[0] == 0.0, f"First component should be 0, got {v_tangent[0]}"
    assert jnp.allclose(v_tangent[1:], v_spatial), "Spatial components should match"
    assert v_tangent.dtype == dtype, f"Expected dtype {dtype}, got {v_tangent.dtype}"


def test_embed_spatial_0_batch(dtype: jnp.dtype) -> None:
    """Test embedding batched spatial vectors at origin."""
    hyperboloid = Hyperboloid(dtype=dtype)
    v_spatial = jnp.array([[0.1, 0.2], [0.3, 0.4]], dtype=dtype)
    v_tangent = hyperboloid.embed_spatial_0(v_spatial)

    assert v_tangent.shape == (2, 3), f"Expected shape (2, 3), got {v_tangent.shape}"
    assert jnp.all(v_tangent[:, 0] == 0.0), "First component should be 0"
    assert jnp.allclose(v_tangent[:, 1:], v_spatial), "Spatial components should match"
    assert v_tangent.dtype == dtype, f"Expected dtype {dtype}, got {v_tangent.dtype}"


# ---------------------------------------------------------------------------
# Tests - Poincaré Ball Sampling
# ---------------------------------------------------------------------------


def test_sample_poincare_single_point_isotropic(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test basic Poincaré sampling with a single mean point and isotropic covariance."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create mean at origin
    c = 1.0
    poincare = Poincare(dtype=dtype)
    mu = jnp.zeros(2, dtype=dtype)

    # Sample with isotropic covariance
    sigma = 0.1
    z = wrapped_normal_poincare.sample(key, mu, sigma, c)

    # Check output shape
    assert z.shape == (2,), f"Expected shape (2,), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"

    # Check point is in Poincaré ball
    assert poincare.is_in_manifold(z, c, atol=atol), "Sampled point not in Poincaré ball"

    # JIT must reproduce the eager draw exactly (folded in from the former standalone
    # test_sample_poincare_jit_compatibility, which only re-asserted the eager properties).
    sample_jit = jax.jit(wrapped_normal_poincare.sample, static_argnames=["sample_shape"])
    assert jnp.allclose(sample_jit(key, mu, sigma, c, sample_shape=()), z, atol=atol)


def test_sample_poincare_shape_parameter(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test that sample_shape parameter works for Poincaré."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    c = 1.0
    poincare = Poincare(dtype=dtype)
    mu = jnp.zeros(2, dtype=dtype)
    sigma = 0.1

    # Sample with sample_shape
    z = wrapped_normal_poincare.sample(key, mu, sigma, c, sample_shape=(5, 3))

    # Check output shape: sample_shape + mu.shape
    assert z.shape == (5, 3, 2), f"Expected shape (5, 3, 2), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"

    # Check all points are in ball
    z_flat = z.reshape(-1, 2)
    assert _batch_is_in_poincare(poincare, z_flat, c, atol=atol), "Not all sampled points in Poincaré ball"


def test_sample_poincare_diagonal_covariance(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test Poincaré sampling with diagonal covariance."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    c = 1.0
    poincare = Poincare(dtype=dtype)
    mu = jnp.zeros(2, dtype=dtype)

    # Diagonal covariance
    sigma_diag = jnp.array([0.1, 0.2], dtype=dtype)

    z = wrapped_normal_poincare.sample(key, mu, sigma_diag, c)

    assert z.shape == (2,), f"Expected shape (2,), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"
    assert poincare.is_in_manifold(z, c, atol=atol), "Sampled point not in Poincaré ball"


def test_sample_poincare_full_covariance(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test Poincaré sampling with full covariance matrix."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    c = 1.0
    poincare = Poincare(dtype=dtype)
    mu = jnp.zeros(2, dtype=dtype)

    # Full covariance
    sigma_full = jnp.array([[0.1, 0.01], [0.01, 0.1]], dtype=dtype)

    z = wrapped_normal_poincare.sample(key, mu, sigma_full, c)

    assert z.shape == (2,), f"Expected shape (2,), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"
    assert poincare.is_in_manifold(z, c, atol=atol), "Sampled point not in Poincaré ball"


def test_sample_poincare_batched_means(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test Poincaré sampling with batched mean points."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    c = 1.0
    poincare = Poincare(dtype=dtype)
    mu_batch = jnp.array(
        [
            [0.0, 0.0],  # origin
            [0.1, 0.1],  # another point
        ],
        dtype=dtype,
    )
    # Project to ensure they're in ball
    mu_batch = jax.vmap(lambda m: poincare.proj(m, c))(mu_batch)

    sigma = 0.1

    z = wrapped_normal_poincare.sample(key, mu_batch, sigma, c)

    assert z.shape == (2, 2), f"Expected shape (2, 2), got {z.shape}"
    assert z.dtype == dtype, f"Expected dtype {dtype}, got {z.dtype}"
    assert _batch_is_in_poincare(poincare, z, c, atol=atol), "Not all batched samples in Poincaré ball"


def test_sample_poincare_different_curvatures(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test Poincaré sampling with different curvature values."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance
    poincare = Poincare(dtype=dtype)

    for c in [0.5, 1.0, 2.0]:
        mu = jnp.zeros(2, dtype=dtype)
        sigma = 0.1

        z = wrapped_normal_poincare.sample(key, mu, sigma, c)

        assert z.shape == (2,), f"Expected shape (2,), got {z.shape}"
        assert poincare.is_in_manifold(z, c, atol=atol), f"Sample not in Poincaré ball with c={c}"


def test_sample_poincare_vmap_compatibility(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test that Poincaré sampling works with JAX vmap."""
    key = jax.random.PRNGKey(42)
    atol, _rtol = tolerance

    # Create multiple keys
    keys = jax.random.split(key, 10)

    c = 1.0
    poincare = Poincare(dtype=dtype)
    mu = jnp.zeros(2, dtype=dtype)
    sigma = 0.1

    # vmap over keys
    sample_vmap = jax.vmap(lambda k: wrapped_normal_poincare.sample(k, mu, sigma, c))
    z_batch = sample_vmap(keys)

    assert z_batch.shape == (10, 2), f"Expected shape (10, 2), got {z_batch.shape}"
    assert _batch_is_in_poincare(poincare, z_batch, c, atol=atol), "Not all vmapped samples in Poincaré ball"


def test_sample_poincare_gradient_flow(dtype: jnp.dtype, tolerance: tuple[float, float]) -> None:
    """Test that Poincaré sampling is differentiable w.r.t. mean."""
    key = jax.random.PRNGKey(42)
    _atol, _rtol = tolerance

    c = 1.0
    mu = jnp.zeros(3, dtype=dtype)
    sigma = 0.1

    # Define a simple loss that uses sampling
    def loss_fn(mu_param):
        # Sample and compute some loss (e.g., norm)
        z = wrapped_normal_poincare.sample(key, mu_param, sigma, c)
        return jnp.linalg.norm(z)

    # Compute gradient
    grad_mu = jax.grad(loss_fn)(mu)

    # Check that gradient is finite and has correct shape
    assert grad_mu.shape == mu.shape, f"Gradient shape mismatch: {grad_mu.shape} vs {mu.shape}"
    assert jnp.all(jnp.isfinite(grad_mu)), "Gradient contains NaN or Inf"


# ---------------------------------------------------------------------------
# Tests - Distributional semantics
#
# Everything above is satisfied by the constant map z ↦ mu: a ``sample_gaussian``
# that returns zeros (sigma ignored, variance identically 0) passes 40 of the 42
# items this file used to collect. The tests below pin what ``sigma`` actually does,
# for all three of its parameterizations and both models.
# ---------------------------------------------------------------------------

_DIST_N = 20_000
"""Sample count for the distributional checks. At sigma ≈ 0.3 the standard error of the
tangent mean is sigma/sqrt(N) ≈ 2e-3 and of a covariance entry ≈ sigma²/sqrt(N) ≈ 6e-4."""


def _sigma_for(kind: str, n: int, dtype: jnp.dtype):
    """Sigma in each of the three parameterizations ``sigma_to_cov`` accepts."""
    if kind == "scalar":
        return jnp.asarray(0.3, dtype=dtype)
    if kind == "diag":
        return jnp.asarray([0.2, 0.3, 0.4][:n], dtype=dtype)
    # Full covariance: SPD with genuine off-diagonal correlation (L @ L.T, L lower-triangular).
    chol = jnp.asarray([[0.30, 0.0, 0.0], [0.12, 0.25, 0.0], [0.05, 0.08, 0.20]], dtype=dtype)[:n, :n]
    return chol @ chol.T


def _assert_tangent_moments(v_ND: jnp.ndarray, cov_DD: jnp.ndarray) -> None:
    """The recovered origin-tangent noise must have mean 0 and covariance ``cov_DD``."""
    n_samples = v_ND.shape[0]

    # (i) Mean within 3 standard errors of zero, per coordinate.
    se_D = jnp.sqrt(jnp.diag(cov_DD) / n_samples)
    mean_D = jnp.mean(v_ND, axis=0)
    assert jnp.all(jnp.abs(mean_D) < 3.0 * se_D), f"tangent mean {mean_D} outside 3 s.e. {3.0 * se_D}"

    # (ii) Empirical covariance matches sigma_to_cov. The atol floor (5% of the largest
    # variance, ≈ 7 standard errors at N = 20k) is what makes the zero off-diagonals of the
    # scalar/diagonal parameterizations checkable at all.
    cov_emp_DD = jnp.cov(v_ND, rowvar=False, bias=True)
    atol = 0.05 * float(jnp.max(jnp.diag(cov_DD)))
    assert jnp.allclose(cov_emp_DD, cov_DD, rtol=0.1, atol=atol), f"empirical cov\n{cov_emp_DD}\nexpected\n{cov_DD}"


@pytest.mark.parametrize("sigma_kind", ["scalar", "diag", "full"])
def test_sample_hyperboloid_tangent_moments_match_sigma(sigma_kind: str) -> None:
    """Samples transported back to the origin have moments (0, sigma_to_cov(sigma)).

    ``sample`` is ``z = exp_mu(PT_{o→mu}([0, v]))`` with ``v ~ N(0, Sigma)``; both maps are
    invertible, so ``PT_{mu→o}(log_mu(z))`` recovers ``[0, v]`` exactly and its sample moments
    are a direct read-out of ``Sigma``. Fixed seed, float64, non-origin mean.
    """
    dtype, c, n = jnp.float64, 1.0, 3
    hyperboloid = Hyperboloid(dtype=dtype)
    key = jax.random.PRNGKey(0)

    origin = _create_hyperboloid_origin(hyperboloid, c, dim=n, dtype=dtype)
    mu = hyperboloid.expmap_0(hyperboloid.embed_spatial_0(jnp.asarray([0.4, -0.3, 0.2], dtype=dtype)), c)
    sigma = _sigma_for(sigma_kind, n, dtype)

    z_NA = wrapped_normal_hyperboloid.sample(key, mu, sigma, c, sample_shape=(_DIST_N,), manifold_module=hyperboloid)
    u_NA = jax.vmap(hyperboloid.logmap, in_axes=(0, None, None))(z_NA, mu, c)
    v_NA = jax.vmap(hyperboloid.ptransp, in_axes=(0, None, None, None))(u_NA, mu, origin, c)

    assert jnp.allclose(v_NA[:, 0], 0.0, atol=1e-9), "transported tangent is not purely spatial at the origin"
    _assert_tangent_moments(v_NA[:, 1:], sigma_to_cov(sigma, n, dtype))


@pytest.mark.parametrize("sigma_kind", ["scalar", "diag", "full"])
def test_sample_poincare_tangent_moments_match_sigma(sigma_kind: str) -> None:
    """Samples mapped back to the origin tangent space have moments (0, sigma_to_cov(sigma)).

    ``sample`` is ``z = mu ⊕ exp_0(v/2)`` with ``v ~ N(0, Sigma)`` (the ``/2`` is the conformal
    factor at the origin), so ``v = 2·log_0(⊖mu ⊕ z)`` inverts it.
    """
    dtype, c, n = jnp.float64, 1.0, 3
    poincare = Poincare(dtype=dtype)
    key = jax.random.PRNGKey(0)

    mu = jnp.asarray([0.2, -0.1, 0.15], dtype=dtype)
    sigma = _sigma_for(sigma_kind, n, dtype)

    z_ND = wrapped_normal_poincare.sample(key, mu, sigma, c, sample_shape=(_DIST_N,), manifold_module=poincare)
    z0_ND = jax.vmap(poincare.addition, in_axes=(None, 0, None))(-mu, z_ND, c)
    v_ND = 2.0 * jax.vmap(poincare.logmap_0, in_axes=(0, None))(z0_ND, c)

    _assert_tangent_moments(v_ND, sigma_to_cov(sigma, n, dtype))


# =============================================================================================
# log_prob value oracles (audit M2-01)
#
# Nothing in this file used to assert a log_prob *value*: the entire log-det-Jacobian term could
# be deleted and every item still passed. The four oracles below pin the value from four
# independent directions, and with it the reading of the density — it is taken w.r.t. the
# RIEMANNIAN VOLUME measure of H^n, not the Lebesgue measure of a coordinate chart.
#
# All float64 with fixed seeds: these are exact analytic identities, so a float32 axis would
# only measure rounding.
# =============================================================================================

_F64 = jnp.float64
_QUAD_R_MAX = 6.0
"""Radial cut-off of the polar quadrature. At sigma = 0.5 the tangent-space mass beyond
r = 6 (12 sigma) is ~e^-72, far below the 1e-3 tolerance."""


def _geodesic_frame_h2(c: float, d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy H² frame: a mean at geodesic distance ``d`` from the origin plus two unit tangents.

    Built without the library. With ``⟨x,x⟩_L = -1/c`` the unit-speed geodesic ``g`` leaving the
    origin ``o = (1/√c, 0, 0)`` along the spacelike unit vector ``e₁`` is
    ``g(t) = cosh(√c·t)·o + sinh(√c·t)/√c · e₁``; the mean is ``g(d)``, its velocity ``g'(d)`` is
    a unit tangent there, and ``e₂`` (untouched by the geodesic) completes the orthonormal pair.
    """
    sqrt_c = np.sqrt(c)
    o_A = np.array([1.0 / sqrt_c, 0.0, 0.0])
    e1_A = np.array([0.0, 1.0, 0.0])
    e2_A = np.array([0.0, 0.0, 1.0])
    mu_A = np.cosh(sqrt_c * d) * o_A + np.sinh(sqrt_c * d) / sqrt_c * e1_A
    tangent_A = sqrt_c * np.sinh(sqrt_c * d) * o_A + np.cosh(sqrt_c * d) * e1_A  # g'(d)
    return mu_A, tangent_A, e2_A


@pytest.mark.parametrize("c", [0.4, 1.0, 2.0])
def test_log_prob_integrates_to_one_over_h2(c: float) -> None:
    """(a) ``∫ exp(log_prob) dV = 1`` in geodesic polar coordinates, both models, non-origin mean.

    The area element ``(sinh(√c·r)/√c)^{n-1} dr dθ`` is the Riemannian volume of H², the measure
    the density is defined against — integrating against the Lebesgue element of any chart would
    not give 1. Discriminating case: every factor of the log-det Jacobian (the ``n-1`` exponent,
    the ``√c`` inside the sinh, the term itself) moves this integral off 1.
    """
    sqrt_c = np.sqrt(c)
    sigma = 0.5
    mu_A, b1_A, b2_A = _geodesic_frame_h2(c, d=0.7)

    # Gauss-Legendre in r, periodic trapezoid in theta (spectrally accurate for a smooth
    # periodic integrand). The observed quadrature error is ~1e-13, 10 orders below the tol.
    nodes_Q, weights_Q = np.polynomial.legendre.leggauss(160)
    r_Q = 0.5 * _QUAD_R_MAX * (nodes_Q + 1.0)
    w_r_Q = 0.5 * _QUAD_R_MAX * weights_Q
    n_theta = 64
    theta_T = 2.0 * np.pi * np.arange(n_theta) / n_theta

    r_QT, theta_QT = np.meshgrid(r_Q, theta_T, indexing="ij")
    dir_QTA = np.cos(theta_QT)[..., None] * b1_A + np.sin(theta_QT)[..., None] * b2_A
    z_QTA = np.cosh(sqrt_c * r_QT)[..., None] * mu_A + (np.sinh(sqrt_c * r_QT) / sqrt_c)[..., None] * dir_QTA
    area_QT = np.sinh(sqrt_c * r_QT) / sqrt_c  # (sinh(√c·r)/√c)^{n-1} with n = 2
    quad_QT = w_r_Q[:, None] * (2.0 * np.pi / n_theta) * area_QT

    hyperboloid, poincare = Hyperboloid(dtype=_F64), Poincare(dtype=_F64)
    z_NA = jnp.asarray(z_QTA.reshape(-1, 3))
    mu_jax_A = jnp.asarray(mu_A)

    lp_N = wrapped_normal_hyperboloid.log_prob(z_NA, mu_jax_A, sigma, c, manifold_module=hyperboloid)
    mass_hyp = float(np.sum(quad_QT * np.asarray(jnp.exp(lp_N)).reshape(quad_QT.shape)))
    assert mass_hyp == pytest.approx(1.0, abs=1e-3), f"hyperboloid density integrates to {mass_hyp}"

    # Same grid, same volume element: the stereographic isometry preserves dV, so the ball
    # density must integrate to 1 against the very same weights.
    z_ball_ND = jax.vmap(iso.hyperboloid_to_poincare, in_axes=(0, None))(z_NA, c)
    mu_ball_D = iso.hyperboloid_to_poincare(mu_jax_A, c)
    lp_ball_N = wrapped_normal_poincare.log_prob(z_ball_ND, mu_ball_D, sigma, c, manifold_module=poincare)
    mass_ball = float(np.sum(quad_QT * np.asarray(jnp.exp(lp_ball_N)).reshape(quad_QT.shape)))
    assert mass_ball == pytest.approx(1.0, abs=1e-3), f"ball density integrates to {mass_ball}"


@pytest.mark.parametrize("c", [0.4, 1.3])
def test_log_prob_matches_pushforward_change_of_variables(c: float) -> None:
    """(b) log_prob equals the change-of-variables density of the sampling map itself.

    ``sample`` pushes ``v ~ N(0, Σ)`` through a map ``T``; the image's Lebesgue density in a
    chart is ``N(v; 0, Σ)/|det ∂T/∂v|`` (Jacobian from ``jacfwd``, never from the library's
    closed form), and converting a volume-measure density into that chart multiplies by the
    metric volume factor: ``λ(z)^n`` on the ball, ``√det G = 1/(√c·x₀)`` in the hyperboloid's
    spatial chart (``G = I - s sᵀ/x₀²``, so ``det G = 1/(c·x₀²)``).
    """
    n = 3
    hyperboloid, poincare = Hyperboloid(dtype=_F64), Poincare(dtype=_F64)
    sigma_DD = jnp.asarray([[0.30, 0.05, 0.0], [0.05, 0.22, 0.03], [0.0, 0.03, 0.18]], dtype=_F64)
    mu_A = hyperboloid.expmap_0(hyperboloid.embed_spatial_0(jnp.asarray([0.4, -0.25, 0.1], dtype=_F64)), c)
    mu_ball_D = iso.hyperboloid_to_poincare(mu_A, c)
    gauss = scipy.stats.multivariate_normal(mean=np.zeros(n), cov=np.asarray(sigma_DD))

    def spatial_of(v_D):
        """Sampling map into the hyperboloid's spatial chart: s(v) = expmap_μ(PT_{0→μ}[0, v])_s."""
        u_A = hyperboloid.ptransp_0(hyperboloid.embed_spatial_0(v_D), mu_A, c)
        return hyperboloid.expmap(u_A, mu_A, c)[1:]

    def ball_of(v_D):
        """Sampling map into the ball: z(v) = μ ⊕ exp_0(v/2) (the /2 is λ(0) = 2)."""
        return poincare.addition(mu_ball_D, poincare.expmap_0(v_D / 2.0, c), c)

    draws_ND = np.random.default_rng(0).multivariate_normal(np.zeros(n), np.asarray(sigma_DD), size=4)
    for v_D in jnp.asarray(draws_ND, dtype=_F64):
        log_n_v = float(gauss.logpdf(np.asarray(v_D)))

        s_D = spatial_of(v_D)
        x0 = jnp.sqrt(1.0 / c + jnp.sum(s_D**2))
        z_A = jnp.concatenate([x0[None], s_D])
        lp_A = wrapped_normal_hyperboloid.log_prob(z_A, mu_A, sigma_DD, c, manifold_module=hyperboloid)
        lhs_hyp = float(lp_A - jnp.log(jnp.sqrt(c) * x0))  # log(p_vol · √det G)
        rhs_hyp = log_n_v - float(jnp.log(jnp.abs(jnp.linalg.det(jax.jacfwd(spatial_of)(v_D)))))
        assert lhs_hyp == pytest.approx(rhs_hyp, abs=1e-10)

        z_D = ball_of(v_D)
        lam = 2.0 / (1.0 - c * jnp.sum(z_D**2))
        lp_D = wrapped_normal_poincare.log_prob(z_D, mu_ball_D, sigma_DD, c, manifold_module=poincare)
        lhs_ball = float(lp_D + n * jnp.log(lam))  # log(p_vol · λ^n)
        rhs_ball = log_n_v - float(jnp.log(jnp.abs(jnp.linalg.det(jax.jacfwd(ball_of)(v_D)))))
        assert lhs_ball == pytest.approx(rhs_ball, abs=1e-10)


def test_log_prob_flat_limit_matches_scipy_gaussian() -> None:
    """(c) At c = 1e-4 both models reduce to a Euclidean Gaussian in Riemannian coordinates.

    Hyperbolic space flattens as c → 0, so ``log p(exp_0(v)) → log N(v; 0, Σ)`` with the volume
    measure tending to the Lebesgue one. The residual here is the O(c·r²) curvature correction
    (~1e-4), while a dropped 2π, a dropped ``|Σ|`` or a mishandled full covariance is an O(1)
    offset — hence the 1e-3 tolerance rather than a loose one.
    """
    c, n = 1e-4, 3
    hyperboloid, poincare = Hyperboloid(dtype=_F64), Poincare(dtype=_F64)
    sigma_DD = jnp.asarray([[0.30, 0.05, 0.0], [0.05, 0.22, 0.03], [0.0, 0.03, 0.18]], dtype=_F64)
    v_ND = jnp.asarray(np.random.default_rng(1).multivariate_normal(np.zeros(n), np.asarray(sigma_DD), size=8), dtype=_F64)
    reference_N = scipy.stats.multivariate_normal(mean=np.zeros(n), cov=np.asarray(sigma_DD)).logpdf(np.asarray(v_ND))

    mu_0_A = hyperboloid.create_origin(c, n)
    z_NA = jax.vmap(lambda v_D: hyperboloid.expmap(hyperboloid.embed_spatial_0(v_D), mu_0_A, c))(v_ND)
    lp_N = wrapped_normal_hyperboloid.log_prob(z_NA, mu_0_A, sigma_DD, c, manifold_module=hyperboloid)
    assert np.allclose(np.asarray(lp_N), reference_N, atol=1e-3)

    # Ball: exp_0 consumes v/2 because λ(0) = 2, so v is again the Riemannian displacement.
    z_ND = jax.vmap(lambda v_D: poincare.expmap_0(v_D / 2.0, c))(v_ND)
    lp_ball_N = wrapped_normal_poincare.log_prob(z_ND, jnp.zeros(n, dtype=_F64), sigma_DD, c, manifold_module=poincare)
    assert np.allclose(np.asarray(lp_ball_N), reference_N, atol=1e-3)


def test_log_prob_agrees_across_the_stereographic_isometry() -> None:
    """(d) The two models assign the same log-density to corresponding points — no correction.

    ``hyperboloid_to_poincare`` is an isometry, so it carries the Riemannian volume measure over
    unchanged and the two densities must agree pointwise with *no* Jacobian factor. A model that
    silently returned a Lebesgue-chart density on one side would need a ``λ^n`` correction here.
    """
    c = 1.3
    hyperboloid, poincare = Hyperboloid(dtype=_F64), Poincare(dtype=_F64)
    sigma_DD = jnp.asarray([[0.30, 0.05, 0.0], [0.05, 0.22, 0.03], [0.0, 0.03, 0.18]], dtype=_F64)
    mu_A = hyperboloid.expmap_0(hyperboloid.embed_spatial_0(jnp.asarray([0.4, -0.25, 0.1], dtype=_F64)), c)

    z_NA = wrapped_normal_hyperboloid.sample(
        jax.random.PRNGKey(3), mu_A, sigma_DD, c, sample_shape=(16,), manifold_module=hyperboloid
    )
    lp_hyp_N = wrapped_normal_hyperboloid.log_prob(z_NA, mu_A, sigma_DD, c, manifold_module=hyperboloid)

    z_ball_ND = jax.vmap(iso.hyperboloid_to_poincare, in_axes=(0, None))(z_NA, c)
    mu_ball_D = iso.hyperboloid_to_poincare(mu_A, c)
    lp_ball_N = wrapped_normal_poincare.log_prob(z_ball_ND, mu_ball_D, sigma_DD, c, manifold_module=poincare)

    assert jnp.allclose(lp_hyp_N, lp_ball_N, atol=1e-10)


# =============================================================================================
# Batched-mean log_prob (audit M2-03, library fix)
# =============================================================================================


def test_log_prob_accepts_batched_mu_with_sample_shape() -> None:
    """log_prob handles ``sample``'s own output when the mean is batched (used to raise).

    ``z`` is ``(*S, *B, dim)`` and ``mu`` is ``(*B, dim)``: the sample axes broadcast the mean
    while the batch axes pair with it. Step 2 (parallel transport to the origin) used to vmap
    ``u`` and ``mu`` together on axis 0, pairing the leading *sample* axis with the *batch*
    axis — a TypeError whenever S != B, and a silently mispaired answer at S == B. The
    per-entry scalar-mean calls below are the oracle for the pairing.
    """
    c = 1.0
    hyperboloid, poincare = Hyperboloid(dtype=_F64), Poincare(dtype=_F64)
    sigma = 0.3
    key = jax.random.PRNGKey(0)

    mu_hyp_BA = jax.vmap(lambda m_A: hyperboloid.proj(m_A, c))(
        jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.2, -0.1], [1.0, -0.3, 0.15]], dtype=_F64)
    )
    mu_ball_BD = jnp.asarray([[0.0, 0.0], [0.2, -0.1], [-0.3, 0.15]], dtype=_F64)

    # S != B (the TypeError case) and S == B (the silent-mispairing case).
    for n_samples in (5, 3):
        z_SBA = wrapped_normal_hyperboloid.sample(
            key, mu_hyp_BA, sigma, c, sample_shape=(n_samples,), manifold_module=hyperboloid
        )
        lp_SB = wrapped_normal_hyperboloid.log_prob(z_SBA, mu_hyp_BA, sigma, c, manifold_module=hyperboloid)
        assert lp_SB.shape == (n_samples, 3)
        for s in range(n_samples):
            for b in range(3):
                one = wrapped_normal_hyperboloid.log_prob(z_SBA[s, b], mu_hyp_BA[b], sigma, c, manifold_module=hyperboloid)
                assert float(lp_SB[s, b]) == pytest.approx(float(one), abs=1e-12)

        z_ball_SBD = wrapped_normal_poincare.sample(
            key, mu_ball_BD, sigma, c, sample_shape=(n_samples,), manifold_module=poincare
        )
        lp_ball_SB = wrapped_normal_poincare.log_prob(z_ball_SBD, mu_ball_BD, sigma, c, manifold_module=poincare)
        assert lp_ball_SB.shape == (n_samples, 3)
        for s in range(n_samples):
            for b in range(3):
                one = wrapped_normal_poincare.log_prob(z_ball_SBD[s, b], mu_ball_BD[b], sigma, c, manifold_module=poincare)
                assert float(lp_ball_SB[s, b]) == pytest.approx(float(one), abs=1e-12)

    # Multi-axis sample_shape keeps every sample axis outside the batch axis.
    z_224A = wrapped_normal_hyperboloid.sample(key, mu_hyp_BA, sigma, c, sample_shape=(2, 4), manifold_module=hyperboloid)
    lp_224 = wrapped_normal_hyperboloid.log_prob(z_224A, mu_hyp_BA, sigma, c, manifold_module=hyperboloid)
    assert lp_224.shape == (2, 4, 3)
    assert float(lp_224[1, 2, 0]) == pytest.approx(
        float(wrapped_normal_hyperboloid.log_prob(z_224A[1, 2, 0], mu_hyp_BA[0], sigma, c, manifold_module=hyperboloid)),
        abs=1e-12,
    )


@pytest.mark.parametrize("n_means", [3, 4])
@pytest.mark.parametrize("model", ["hyperboloid", "poincare"])
def test_log_prob_broadcasts_a_single_point_against_a_batch_of_means(model: str, n_means: int) -> None:
    """One ``z`` against ``n_means`` means equals a Python loop of single-point calls.

    ``z`` with fewer leading axes than ``mu`` used to be vmapped coordinate-by-coordinate against
    mu's batch axis: silently wrong when the batch size equals the dimension (3 here), a vmap size
    error otherwise. The mirrored case, a size-1 mean batch against several points, used to raise.
    """
    c, sigma = 1.0, 0.3
    if model == "hyperboloid":
        manifold, dist = Hyperboloid(dtype=_F64), wrapped_normal_hyperboloid
        spatial_BD = jnp.asarray([[0.0, 0.0], [0.2, -0.1], [-0.3, 0.15], [0.5, 0.4]], dtype=_F64)[:n_means]
        mu_BA = jax.vmap(lambda s_D: manifold.proj(jnp.concatenate([jnp.ones(1, _F64), s_D]), c))(spatial_BD)
        z_A = manifold.proj(jnp.asarray([1.0, 0.4, -0.25], dtype=_F64), c)
    else:
        manifold, dist = Poincare(dtype=_F64), wrapped_normal_poincare
        mu_BA = jnp.asarray([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3], [-0.3, 0.15, 0.1], [0.5, 0.1, -0.2]], dtype=_F64)[:n_means]
        z_A = jnp.asarray([0.4, -0.25, 0.1], dtype=_F64)

    lp_B = dist.log_prob(z_A, mu_BA, sigma, c, manifold_module=manifold)
    expected_B = np.array([float(dist.log_prob(z_A, mu_A, sigma, c, manifold_module=manifold)) for mu_A in mu_BA])
    assert lp_B.shape == (n_means,)
    np.testing.assert_allclose(np.asarray(lp_B), expected_B, rtol=0, atol=1e-12)

    # Mirrored: a size-1 mean batch broadcasts over the points' batch axis.
    lp_mirror_B = dist.log_prob(mu_BA, z_A[None], sigma, c, manifold_module=manifold)
    expected_mirror_B = np.array([float(dist.log_prob(mu_A, z_A, sigma, c, manifold_module=manifold)) for mu_A in mu_BA])
    assert lp_mirror_B.shape == (n_means,)
    np.testing.assert_allclose(np.asarray(lp_mirror_B), expected_mirror_B, rtol=0, atol=1e-12)


@pytest.mark.parametrize("c_kind", ["np.float64", "jnp.float64-0d"])
@pytest.mark.parametrize("model", ["hyperboloid", "poincare"])
def test_log_prob_and_sample_keep_float32_with_a_float64_curvature(model: str, c_kind: str) -> None:
    """A float64 ``c`` under x64 must not promote float32 ``log_prob``/``sample`` output to float64.

    ``log_prob`` used to pass the raw ``c`` to the log-det (both models) and to the hyperboloid's
    private gyro-difference, so the result came out float64. Values must equal the Python-float call.
    """
    c = 0.5
    c_64 = np.float64(c) if c_kind == "np.float64" else jnp.asarray(c, dtype=_F64)
    if model == "hyperboloid":
        manifold, dist = Hyperboloid(dtype=jnp.float32), wrapped_normal_hyperboloid
        mu = manifold.proj(jnp.asarray([1.0, 0.3, -0.2], dtype=jnp.float32), c)
    else:
        manifold, dist = Poincare(dtype=jnp.float32), wrapped_normal_poincare
        mu = jnp.asarray([0.3, -0.2], dtype=jnp.float32)
    key = jax.random.PRNGKey(0)
    z = dist.sample(key, mu, 0.4, c_64, sample_shape=(4,), manifold_module=manifold)
    assert z.dtype == jnp.float32
    lp = dist.log_prob(z, mu, 0.4, c_64, manifold_module=manifold)
    assert lp.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(lp), np.asarray(dist.log_prob(z, mu, 0.4, c, manifold_module=manifold)))


# =============================================================================================
# Gradients at the mean (audit M2-08, library fix)
# =============================================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_prob_gradient_at_the_mean_is_finite_and_zero(dtype) -> None:
    """∇_z log p(z) is finite and vanishes at z = μ, in both models and both dtypes.

    z = μ is the density's maximum, so the gradient there is exactly 0 — but the Poincaré path
    reached it through ``sqrt(Σv²)`` with v = 0, whose derivative is infinite, and returned NaN
    (in float64 as much as float32). Reaching for a KL term or a MAP objective at the mean is
    the routine way to hit this.
    """
    c = 1.0
    sigma = jnp.asarray(0.5, dtype=dtype)
    hyperboloid, poincare = Hyperboloid(dtype=dtype), Poincare(dtype=dtype)

    spatial_D = jnp.asarray([0.3, -0.2, 0.1], dtype=dtype)
    cases = [
        ("hyperboloid origin", wrapped_normal_hyperboloid, hyperboloid, hyperboloid.create_origin(c, 3)),
        (
            "hyperboloid offset",
            wrapped_normal_hyperboloid,
            hyperboloid,
            hyperboloid.expmap_0(hyperboloid.embed_spatial_0(spatial_D), c),
        ),
        ("ball origin", wrapped_normal_poincare, poincare, jnp.zeros(3, dtype=dtype)),
        ("ball offset", wrapped_normal_poincare, poincare, jnp.asarray([0.2, -0.1, 0.05], dtype=dtype)),
    ]
    for name, module, manifold, mu in cases:
        grad = jax.grad(lambda z: module.log_prob(z, mu, sigma, c, manifold_module=manifold))(mu)  # noqa: B023
        assert bool(jnp.all(jnp.isfinite(grad))), f"{name}: non-finite gradient {grad}"
        assert float(jnp.max(jnp.abs(grad))) == pytest.approx(0.0, abs=1e-6), f"{name}: gradient {grad}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("n", [2, 3, 5])
def test_log_det_jacobian_at_zero_radius(dtype, n: int) -> None:
    """``_log_det_jacobian_from_r`` is 0 with a finite 0 gradient at r = 0, and exact elsewhere.

    A single ``jnp.where`` cannot hide the singular branch: ``log(sinh 0) - log 0`` is NaN and
    reverse-mode AD multiplies the *unselected* branch by zero, giving 0·NaN = NaN. Neither
    log_prob can reach r = 0 (both floor the radius first), so only a direct call exercises it.
    """
    c = 1.7
    value = _log_det_jacobian_from_r(jnp.asarray(0.0, dtype=dtype), c, n)
    grad = jax.grad(lambda r: _log_det_jacobian_from_r(r, c, n))(jnp.asarray(0.0, dtype=dtype))
    assert float(value) == pytest.approx(0.0, abs=1e-12)
    assert bool(jnp.isfinite(grad)) and float(grad) == pytest.approx(0.0, abs=1e-12)

    # Away from the singularity the value is the plain closed form (independent NumPy).
    for r in (0.25, 2.0):
        x = np.sqrt(c) * r
        expected = (n - 1) * np.log(np.sinh(x) / x)
        got = float(_log_det_jacobian_from_r(jnp.asarray(r, dtype=_F64), c, n))
        assert got == pytest.approx(float(expected), rel=1e-12)


# Relative tolerance the Taylor gate is expected to hold, per dtype. Worst case measured over a
# 400-point sweep of x in [1e-6, 0.6] is 2.1e-5 (float32) and 3.2e-11 (float64); the old fixed
# 1e-3 gate reached 1.4 and 3.3e-8 there, so both bounds discriminate the fix (on the coarser
# grid swept below the old gate misses 34 of 61 float32 points and 6 of 61 float64 points).
_GATE_REL_TOL = {jnp.float32: 1e-4, jnp.float64: 1e-8}


def _log_ratio_oracle(x: float, n: int) -> tuple[float, float]:
    """Independent extended-precision oracle for the log-det and its d/dr, at c = 1.

    ``numpy.longdouble`` (80-bit on x86, eps ~1.1e-19) keeps the ~1e-16 cancellation in
    ``log(sinh x) - log x`` and in ``coth(x) - 1/x`` three decades below float64's own noise,
    which is what lets the float64 assertions run at 1e-8 instead of tripping over the oracle.
    """
    xl = np.longdouble(x)
    value = (n - 1) * np.log(np.sinh(xl) / xl)
    grad = (n - 1) * (1.0 / np.tanh(xl) - 1.0 / xl)
    return float(value), float(grad)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("n", [2, 5, 64])
def test_log_det_jacobian_accurate_across_the_taylor_gate(dtype, n: int) -> None:
    """``_log_det_jacobian_from_r`` tracks an extended-precision oracle through the old dead zone.

    The gate used to hand over to ``log(sinh x) - log x`` at a hard-coded x = 1e-3, where float32
    differences two ~-6.9 logs down to a ~1.7e-7 answer: the result was exactly 0.0 at x = 1e-3
    (100% relative error) and still ~3% wrong at 5e-3. The switch point is now placed per dtype at
    the crossover between the Taylor truncation error and the direct branch's cancellation error.

    Swept radii cover the old dead zone (5e-4 .. 5e-2, which straddles the float64 gate at 7.8e-3)
    and a band straddling the float32 gate at 0.222, where the *new* threshold's placement is what
    is under test. Asserted on the helper rather than on ``log_prob``: the logmap/ptransp/Gaussian
    chain ahead of it carries ~5e-6 of float32 noise of its own, which swamps a log-det miss.
    """
    c = 1.0
    rel = _GATE_REL_TOL[dtype]
    value_fn = jax.jit(lambda r: _log_det_jacobian_from_r(r, c, n))
    grad_fn = jax.jit(jax.grad(lambda r: _log_det_jacobian_from_r(r, c, n)))

    r_R = np.concatenate([np.geomspace(5e-4, 5e-2, 40), np.linspace(0.15, 0.35, 21)])
    for r in r_R:
        expected_value, expected_grad = _log_ratio_oracle(float(r), n)
        r_scalar = jnp.asarray(r, dtype=dtype)
        assert float(value_fn(r_scalar)) == pytest.approx(expected_value, rel=rel), f"value at r={r:g}"
        assert float(grad_fn(r_scalar)) == pytest.approx(expected_grad, rel=rel), f"grad at r={r:g}"


def test_taylor_gate_threshold_scales_with_dtype_precision() -> None:
    """The gate is derived from the dtype's eps, and the two branches meet across it.

    Pins the property the fix rests on: one hard-coded switch point cannot serve both dtypes.
    float32 needs a gate ~30x wider (its cancellation zone reaches ~30x further out, as
    eps^(1/6) predicts), while float64 keeps a narrow one so it does not pay Taylor truncation
    error it has the precision to avoid.
    """
    gate_32 = _taylor_gate_threshold(jnp.float32)
    gate_64 = _taylor_gate_threshold(jnp.float64)
    assert 0.1 < gate_32 < 0.5
    assert 1e-3 < gate_64 < 5e-2
    assert gate_32 / gate_64 == pytest.approx((np.finfo(np.float32).eps / np.finfo(np.float64).eps) ** (1 / 6), rel=1e-6)

    # Continuity: values a hair either side of the gate agree, i.e. neither branch is being
    # asked for an answer the other would contradict.
    n = 5
    for dtype, gate in ((jnp.float32, gate_32), (jnp.float64, gate_64)):
        below = float(_log_det_jacobian_from_r(jnp.asarray(gate * (1 - 1e-3), dtype=dtype), 1.0, n))
        above = float(_log_det_jacobian_from_r(jnp.asarray(gate * (1 + 1e-3), dtype=dtype), 1.0, n))
        assert below == pytest.approx(above, rel=1e-2)


# =============================================================================================
# Log-det past the sinh clip, at n = 1 and at c = 0 (audit B13)
# =============================================================================================


@pytest.mark.parametrize("x", [88.0, 150.0, 400.0])
def test_log_det_jacobian_float32_tracks_float64_past_the_sinh_clip(x: float) -> None:
    """Value and d/dr of the log-det in float32 match float64 (and the oracle) past √c·r = 87.8.

    The direct branch was ``log(sinh x) - log x`` with the clipped ``math_utils.sinh``. Past the
    float32 clip at x ≈ 87.8 the first term froze, so the value stopped growing and the gradient
    read ``-(n-1)/x`` (-0.0455 at x = 88, n = 5) where the true one is ``(n-1)·(coth x - 1/x)`` =
    +3.9545. float64 clips only at 702.7, so it is the reference at these radii.
    """
    n, c = 5, 1.0
    value_32 = float(_log_det_jacobian_from_r(jnp.asarray(x, dtype=jnp.float32), c, n))
    grad_32 = float(jax.grad(lambda r: _log_det_jacobian_from_r(r, c, n))(jnp.asarray(x, dtype=jnp.float32)))
    value_64 = float(_log_det_jacobian_from_r(jnp.asarray(x, dtype=_F64), c, n))
    grad_64 = float(jax.grad(lambda r: _log_det_jacobian_from_r(r, c, n))(jnp.asarray(x, dtype=_F64)))
    expected_value, expected_grad = _log_ratio_oracle(x, n)

    assert value_32 == pytest.approx(value_64, rel=1e-6)
    assert grad_32 == pytest.approx(grad_64, rel=1e-6)
    assert value_64 == pytest.approx(expected_value, rel=1e-13)
    assert grad_64 == pytest.approx(expected_grad, rel=1e-13)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("x", [705.0, 1e4])
def test_log_det_jacobian_matches_the_oracle_past_the_float64_clip(dtype, x: float) -> None:
    """Past the float64 clip (√c·r = 702.7) both dtypes still follow the extended-precision oracle.

    Before the fix both dtypes returned a frozen value and a gradient of ``-(n-1)/x`` here (float64:
    -0.0057 at x = 703 where the true gradient is +3.994).
    """
    n, c = 5, 1.0
    rel = 1e-6 if dtype == jnp.float32 else 1e-13
    expected_value, expected_grad = _log_ratio_oracle(x, n)
    value = float(_log_det_jacobian_from_r(jnp.asarray(x, dtype=dtype), c, n))
    grad = float(jax.grad(lambda r: _log_det_jacobian_from_r(r, c, n))(jnp.asarray(x, dtype=dtype)))
    assert value == pytest.approx(expected_value, rel=rel)
    assert grad == pytest.approx(expected_grad, rel=rel)


@pytest.mark.parametrize("a", [88.0, 89.0])
def test_hyperboloid_log_prob_float32_tracks_float64_past_the_sinh_clip(a: float) -> None:
    """Where the public API reaches the clipped regime: float32 ``log_prob`` for two points ``a`` apart.

    float32 stores hyperboloid points to a scaled radius of about 45, so a mean and a point on opposite
    sides of the origin can be 88-89.5 apart, past the float32 ``sinh`` clip at 87.8. There the frozen
    log-det put the float32 ``log_prob`` 0.66 (a = 88) and 4.7 (a = 89) nats above float64. The float64
    leg stays below its own clip at 702.7 (its points end at a scaled radius of about 355).
    """
    c, sigma = 1.0, 30.0
    direction = np.asarray([0.4, -0.4, 0.4, 0.4, 0.6])  # unit length, n = 5
    lp = {}
    for dtype in (jnp.float32, _F64):
        hyperboloid = Hyperboloid(dtype=dtype)
        mu_A = hyperboloid.expmap_0(hyperboloid.embed_spatial_0(jnp.asarray(0.5 * a * direction, dtype=dtype)), c)
        z_A = hyperboloid.expmap_0(hyperboloid.embed_spatial_0(jnp.asarray(-0.5 * a * direction, dtype=dtype)), c)
        assert float(hyperboloid.dist(mu_A, z_A, c)) == pytest.approx(a, rel=1e-6)
        lp[dtype] = float(wrapped_normal_hyperboloid.log_prob(z_A, mu_A, sigma, c, manifold_module=hyperboloid))
    assert lp[jnp.float32] == pytest.approx(lp[_F64], rel=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_det_jacobian_is_exactly_zero_for_n_1(dtype) -> None:
    """For n = 1 the projection is an isometry: log-det 0 with zero gradient at every radius, r = inf included.

    ``(n - 1)·log_ratio`` gave ``0·inf = NaN`` at r = inf.
    """
    for r in (0.0, 0.5, 100.0, 1e30, np.inf):
        r_arr = jnp.asarray(r, dtype=dtype)
        value = _log_det_jacobian_from_r(r_arr, 1.0, 1)
        grad = jax.grad(lambda rr: _log_det_jacobian_from_r(rr, 1.0, 1))(r_arr)
        assert float(value) == 0.0, f"value {value} at r = {r}"
        assert float(grad) == 0.0, f"gradient {grad} at r = {r}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("r_sq_given", [False, True], ids=["r-only", "with-r_sq"])
@pytest.mark.parametrize("r", [0.0, 0.3, 2.0, 90.0])
def test_log_det_jacobian_curvature_derivative_at_c_0_matches_finite_differences(dtype, r_sq_given: bool, r: float) -> None:
    """d/dc of the log-det at c = 0 matches a one-sided finite difference and the closed form (n-1)·r²/6.

    ``sqrt(c)`` has an infinite derivative at 0. The direct branch is unselected there, but its zero
    cotangent times that infinity gave NaN at every r. ``LearnableCurvature(init_c=0.0,
    parameterization="identity")`` starts a Poincaré ``log_prob`` exactly there.
    """
    n = 5
    r_arr = jnp.asarray(r, dtype=dtype)

    def log_det(c):
        return _log_det_jacobian_from_r(r_arr, c, n, r_sq=r_arr**2 if r_sq_given else None)

    grad = float(jax.grad(log_det)(jnp.asarray(0.0, dtype=dtype)))
    # Second-order one-sided difference in float64 (c < 0 is outside the domain).
    h = 1e-6 / max(r, 1.0) ** 2
    f64 = [float(_log_det_jacobian_from_r(jnp.asarray(r, dtype=_F64), ci, n)) for ci in (0.0, h, 2 * h)]
    fd = (-3.0 * f64[0] + 4.0 * f64[1] - f64[2]) / (2.0 * h)
    expected = (n - 1) * r**2 / 6.0
    rel = 1e-5 if dtype == jnp.float32 else 1e-9
    assert grad == pytest.approx(expected, rel=rel, abs=1e-12)
    assert fd == pytest.approx(expected, rel=1e-5, abs=1e-9)
    # d/dr at c = 0 is 0: the log-det is identically 0 there.
    grad_r = jax.grad(lambda rr: _log_det_jacobian_from_r(rr, 0.0, n, r_sq=rr**2 if r_sq_given else None))(r_arr)
    assert float(grad_r) == 0.0


# =============================================================================================
# _common building blocks (audit M2-09)
# =============================================================================================


@pytest.mark.parametrize("sigma_kind", ["scalar", "diag", "full"])
def test_gaussian_log_prob_matches_scipy(sigma_kind: str) -> None:
    """``gaussian_log_prob`` equals scipy's multivariate normal for all three sigma forms.

    Also pins the sigma → covariance convention: a scalar/diagonal sigma is a standard
    *deviation* (squared into the covariance), a matrix is the covariance itself. Swapping those
    readings leaves every shape and finiteness check in this file green.
    """
    n = 3
    sigma = _sigma_for(sigma_kind, n, _F64)
    cov_DD = np.asarray(sigma_to_cov(sigma, n, _F64))

    if sigma_kind == "scalar":
        assert np.allclose(cov_DD, 0.3**2 * np.eye(n))
    elif sigma_kind == "diag":
        assert np.allclose(cov_DD, np.diag(np.asarray([0.2, 0.3, 0.4]) ** 2))
    else:
        assert np.allclose(cov_DD, np.asarray(sigma))

    v_ND = np.random.default_rng(2).multivariate_normal(np.zeros(n), cov_DD, size=6)
    expected_N = scipy.stats.multivariate_normal(mean=np.zeros(n), cov=cov_DD).logpdf(v_ND)
    got_N = gaussian_log_prob(jnp.asarray(v_ND, dtype=_F64), sigma, n, _F64)
    assert np.allclose(np.asarray(got_N), expected_N, atol=1e-12)


def test_sigma_to_cov_rejects_mismatched_dimensions() -> None:
    """Both validation branches raise: a diagonal of the wrong length and a non-(n, n) matrix."""
    with pytest.raises(ValueError, match="Diagonal sigma must have length 3"):
        sigma_to_cov(jnp.asarray([0.1, 0.2], dtype=_F64), 3, _F64)
    with pytest.raises(ValueError, match=r"Covariance matrix must be \(3, 3\)"):
        sigma_to_cov(jnp.eye(2, dtype=_F64), 3, _F64)


# =============================================================================================
# float32 accuracy far from the origin
# =============================================================================================


def test_sample_hyperboloid_float32_tracks_float64_at_scaled_radius_10() -> None:
    """``sample`` in float32 stays accurate with the mean at scaled geodesic radius ``√c·d = 10``.

    Accuracy, not finiteness: ``sample`` is ``exp_mu(PT_{0→mu}([0, v]))``, and the pre-fix
    ``_ptransp_0`` divided the transport by the *measured* ``⟨mu, mu⟩_L``, which is exactly 0 in
    float32 once ``mu₀`` is this large. Every draw came back NaN, but the interesting part of the
    failure is the finite, wrong band below that radius, so this asserts a distance instead.

    Two setup points make the comparison mean what it says.

    * The mean is rounded to float32 and then widened for the float64 leg, so both legs are handed
      bit-identical numbers and the only difference between them is the arithmetic precision.
    * ``dtype=_F64`` on both calls fixes the *tangent noise*, not the arithmetic: ``jax.random``
      consumes a different number of bits per dtype, so the same key does **not** give the same
      Gaussian draw in float32 and float64 (measured max coordinate gap 1.06, i.e. two unrelated
      samples). The manifold instance is what sets the compute precision — ``Hyperboloid(float32)``
      casts every operand — so the float32 leg still runs the whole transport/expmap chain in
      float32 and returns float32, as the dtype assertion below pins.

    Measured max geodesic error between the two legs: 1.2e-3 (bound 5e-3, ≈ 4.1x). The pre-fix
    spelling returns NaN for all 64 draws.
    Evidence: ``logs/2026-09-08_hyperboloid_tangent_primitives/probe_final_configs.py``.

    There is deliberately no ``log_prob`` leg: at this radius the float32 ``log_prob`` is finite
    and the float64 one is finite for all 64 draws, but they differ by up to 1.7e-3 (``|log_prob|``
    ≈ 0.6). More than half of the earlier gap was the transport of ``u = log_μ(z)`` to the origin,
    whose generic Cartesian form cancelled two ``O(cosh a)`` terms in the radial part (4.3e-3 on
    these draws before 68419a6). What remains is the float32 representation of ``u`` itself, not an
    implementation defect: it is formed from two points stored at scaled radius ``a``, which sets the
    scale of its relative error, ``eps·cosh(a)`` = 1.3e-3. The measured parts, as transported to the
    origin, are 5.35e-4 of ``‖u‖`` perpendicular (the transport hands that part through unchanged) and
    3.21e-4 radial. Over 512 draws with random mean directions the
    gap is 2.2e-3 to 4.5e-3 (``logs/2026-09-29_cancellation-free/1c/probe_new.out``,
    ``fixup/probe_item3.out``). No configuration at ``a = 10`` reaches the 1e-3 that leg would need.
    """
    c, n, n_draw, sigma = 0.5, 3, 64, 0.3
    a = 10.0
    hyp32, hyp64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=_F64)
    key = jax.random.PRNGKey(0)

    direction_D = jnp.asarray([0.4, -0.7, 0.6], dtype=_F64)
    direction_D /= jnp.linalg.norm(direction_D)
    mu_A = hyp64.expmap_0(hyp64.embed_spatial_0(direction_D * (a / jnp.sqrt(c))), c)
    mu_A_32 = hyp32.proj(mu_A.astype(jnp.float32), c)
    mu_A_64 = mu_A_32.astype(_F64)  # same numbers, wider arithmetic
    assert float(hyp64.dist_0(mu_A_64, c)) * np.sqrt(c) == pytest.approx(a, abs=1e-4)

    z_NA_32 = wrapped_normal_hyperboloid.sample(key, mu_A_32, sigma, c, (n_draw,), dtype=_F64, manifold_module=hyp32)
    z_NA_64 = wrapped_normal_hyperboloid.sample(key, mu_A_64, sigma, c, (n_draw,), dtype=_F64, manifold_module=hyp64)
    assert z_NA_32.dtype == jnp.float32, "the float32 leg did not run in float32"
    assert bool(jnp.all(jnp.isfinite(z_NA_32)))

    # The draws must actually leave the mean, or the comparison is mu against mu.
    spread_N = jax.vmap(hyp64.dist, in_axes=(0, None, None))(z_NA_64, mu_A_64, c)
    assert float(jnp.min(spread_N)) > 0.02

    err_N = jax.vmap(hyp64.dist, in_axes=(0, 0, None))(z_NA_32.astype(_F64), z_NA_64, c)
    assert float(jnp.max(err_N)) < 5e-3, f"float32 samples are {float(jnp.max(err_N)):.3e} nats off the float64 ones"
    assert z_NA_32.shape == (n_draw, n + 1)


def _f32_points_and_f64_twins(points_NA: np.ndarray, c: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The same hyperboloid points twice: rounded to float32, and those float32 numbers widened to float64.

    Both copies get their time slot from ``proj``, i.e. from their own spatial part: the float64 twin
    does not widen the float32 time slot, which sits off the float64 sheet by ``eps·cosh(a)`` relative
    — a transport that reads the time slot inside a cancellation turns exactly that into error, and a
    reference sharing it would hide it.
    """
    hyp32, hyp64 = Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=_F64)
    points32_NA = jax.vmap(lambda p_A: hyp32.proj(p_A, c))(jnp.asarray(points_NA, dtype=jnp.float32))
    points64_NA = jax.vmap(lambda p_A: hyp64.proj(p_A, c))(points32_NA.astype(_F64))
    return points32_NA, points64_NA


@pytest.mark.parametrize("sigma_kind", ["scalar", "diag", "full"])
@pytest.mark.parametrize("a", [8.0, 10.0])
def test_log_prob_hyperboloid_float32_tracks_float64_for_radial_displacements(a: float, sigma_kind: str) -> None:
    """float32 ``log_prob`` matches float64 for ``z`` on the ray through a mean at scaled radius ``a``.

    ``log_prob`` transports ``u = log_μ(z)`` back to the origin, which divides its radial component by
    ``cosh a``. The generic ``ptransp(u, μ, origin)`` it used took the Cartesian chart there, whose
    radial component ``u_r - u_r·(1 - 1/cosh a)`` cancels two ``O(cosh a)`` terms: float32 error
    ``≈ 1.5·eps·cosh(a)·v_r²/σ²`` on the density. A purely radial displacement isolates it — the float32
    rounding of ``u`` then only perturbs the radial component (divided by ``cosh a`` like the rest of
    it) or adds a perpendicular part that enters an isotropic density quadratically. A diagonal or
    full ``Σ`` couples the two directions, so that perpendicular rounding — the ambient chart's own
    floor, ``~eps·cosh a``, which no transport reading ``u`` removes — enters linearly; hence the
    looser bound there. Measured max error over these 64 draws, old → new: ``a = 8`` 1.2e-3..1.8e-3 →
    below 5e-5 (scalar) / 2.5e-4 (diag, full); ``a = 10`` 5.5e-3..1.1e-2 → below 5e-5 / 1.4e-3
    (``logs/2026-09-29_cancellation-free/1c/tests_old.out``).
    """
    c, n, n_draw = 0.5, 3, 64
    rng = np.random.default_rng(int(a))
    dir_ND = rng.normal(size=(n_draw, n))
    dir_ND /= np.linalg.norm(dir_ND, axis=-1, keepdims=True)
    # Signed radial geodesic displacement of 0.15..0.6 nats: O(sigma) for all three parameterizations.
    step_N = rng.choice([-1.0, 1.0], n_draw) * rng.uniform(0.15, 0.6, n_draw)
    zeros_N1 = np.zeros((n_draw, 1))
    mu32_NA, mu64_NA = _f32_points_and_f64_twins(np.concatenate([zeros_N1, dir_ND * np.sinh(a) / np.sqrt(c)], -1), c)
    z_s_ND = dir_ND * (np.sinh(a + np.sqrt(c) * step_N) / np.sqrt(c))[:, None]
    z32_NA, z64_NA = _f32_points_and_f64_twins(np.concatenate([zeros_N1, z_s_ND], -1), c)
    sigma32 = _sigma_for(sigma_kind, n, jnp.float32)

    lp32_N = wrapped_normal_hyperboloid.log_prob(z32_NA, mu32_NA, sigma32, c, manifold_module=Hyperboloid(dtype=jnp.float32))
    lp64_N = wrapped_normal_hyperboloid.log_prob(
        z64_NA, mu64_NA, sigma32.astype(_F64), c, manifold_module=Hyperboloid(dtype=_F64)
    )
    assert lp32_N.dtype == jnp.float32, "the float32 leg did not run in float32"

    err = float(jnp.max(jnp.abs(lp32_N.astype(_F64) - lp64_N)))
    tol = 5e-5 if sigma_kind == "scalar" else 2.5 * float(np.finfo(np.float32).eps) * np.cosh(a)
    assert err < tol, f"float32 log_prob is {err:.3e} off the float64 one at a = {a} (bound {tol:.1e})"


@pytest.mark.parametrize("mu_scaled_radius", [0.0, 0.09, 0.11])
def test_log_prob_hyperboloid_gradients_match_finite_differences_near_the_origin(mu_scaled_radius: float) -> None:
    """∂log_prob/∂z and ∂log_prob/∂μ equal central differences in every ambient coordinate (float64).

    ``0.09``/``0.11`` straddle the ``√c·‖μ_s‖ = 0.1`` switch at which the transport back to the origin
    leaves its Cartesian chart; ``0.0`` is the mean at the origin, where the radial direction ``μ̂`` does
    not exist and the unselected arm must not leak a NaN or a zero into the derivative. Differences
    are taken in the ambient coordinates themselves (time slot included), so every input the
    implementation reads is checked, not only the on-sheet directions.
    """
    c, n, h = 0.7, 3, 1e-6
    hyp = Hyperboloid(dtype=_F64)
    sigma = _sigma_for("diag", n, _F64)
    direction_D = jnp.asarray([0.6, -0.48, 0.64], dtype=_F64)  # unit
    mu_A = hyp.proj(jnp.concatenate([jnp.zeros(1, dtype=_F64), direction_D * (mu_scaled_radius / np.sqrt(c))]), c)
    v_D = jnp.asarray([0.35, 0.2, -0.3], dtype=_F64)
    z_A = hyp.expmap(hyp.ptransp_0(hyp.embed_spatial_0(v_D), mu_A, c), mu_A, c)

    def log_p(z_A, mu_A):
        return wrapped_normal_hyperboloid.log_prob(z_A, mu_A, sigma, c, manifold_module=hyp)

    grad_z_A, grad_mu_A = jax.grad(log_p, argnums=(0, 1))(z_A, mu_A)
    step_AA = h * jnp.eye(n + 1, dtype=_F64)
    fd_z_A = jnp.stack([(log_p(z_A + e_A, mu_A) - log_p(z_A - e_A, mu_A)) / (2 * h) for e_A in step_AA])
    fd_mu_A = jnp.stack([(log_p(z_A, mu_A + e_A) - log_p(z_A, mu_A - e_A)) / (2 * h) for e_A in step_AA])

    assert float(jnp.linalg.norm(fd_mu_A)) > 1e-2, "degenerate case: log_prob does not depend on mu"
    np.testing.assert_allclose(np.asarray(grad_z_A), np.asarray(fd_z_A), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.asarray(grad_mu_A), np.asarray(fd_mu_A), rtol=1e-6, atol=1e-7)


def test_log_prob_hyperboloid_mean_gradient_is_finite_at_tiny_radius() -> None:
    """float32 ``∂log_prob/∂μ`` stays finite as the mean approaches the origin.

    There the transport's radial direction ``μ̂`` is undefined, the Cartesian arm is selected, and the
    other arm is still evaluated under the ``where`` — with ``1/‖μ_s‖``-sized partials that must stay
    finite (a zero cotangent times an infinite partial is NaN).
    """
    c = 1.0
    hyp32 = Hyperboloid(dtype=jnp.float32)
    z_A = hyp32.expmap_0(hyp32.embed_spatial_0(jnp.asarray([0.3, -0.2, 0.25], dtype=jnp.float32)), c)
    for radius in (0.0, 1e-30, 1e-20, 1e-12, 1e-6, 0.05):
        mu_A = hyp32.proj(jnp.asarray([0.0, radius, -0.5 * radius, 0.25 * radius], dtype=jnp.float32), c)
        grad_mu_A = jax.grad(lambda m_A: wrapped_normal_hyperboloid.log_prob(z_A, m_A, 0.3, c, manifold_module=hyp32))(mu_A)
        assert bool(jnp.all(jnp.isfinite(grad_mu_A))), f"radius {radius}: {grad_mu_A}"


def _far_mean_sigma_for(kind: str, n: int, dtype):
    """Scalar, diagonal and full sigma of O(1) scale, for displacements of several nats."""
    if kind == "scalar":
        return jnp.asarray(1.0, dtype=dtype)
    if kind == "diag":
        return jnp.asarray(np.linspace(0.6, 1.8, n), dtype=dtype)
    chol = np.tril(0.15 * np.ones((n, n))) + 0.85 * np.eye(n)
    return jnp.asarray(chol @ chol.T, dtype=dtype)


def _log_prob_and_mean_grad(z_s_ND: np.ndarray, mu_s_ND: np.ndarray, sigma, c: float, dtype, closed_form: bool = False):
    """``log_prob`` and its gradient w.r.t. the mean's spatial part (time slot rebuilt by ``proj``), in ``dtype``.

    ``closed_form`` evaluates the scalar-sigma density through ``dist`` instead: the same function of
    the two points, spelled without the origin-tangent vector.
    """
    hyp = Hyperboloid(dtype=dtype)
    n = mu_s_ND.shape[-1]

    def lift(s_D):
        return hyp.proj(jnp.concatenate([jnp.zeros(1, dtype=dtype), s_D]), c)

    def log_p(mu_s_D, z_s_D):
        if not closed_form:
            return wrapped_normal_hyperboloid.log_prob(lift(z_s_D), lift(mu_s_D), sigma, c, manifold_module=hyp)
        d = hyp.dist(lift(z_s_D), lift(mu_s_D), c)
        return -(d**2) / (2 * sigma**2) - _log_det_jacobian_from_r(d, c, n) - 0.5 * n * jnp.log(2 * jnp.pi * sigma**2)

    val_N, grad_ND = jax.vmap(jax.value_and_grad(log_p))(jnp.asarray(mu_s_ND, dtype), jnp.asarray(z_s_ND, dtype))
    return np.asarray(val_N, np.float64), np.asarray(grad_ND, np.float64)


def _far_mean_and_distant_point(a: float, c: float, n: int, n_draw: int) -> tuple[np.ndarray, np.ndarray]:
    """float32 spatial parts of a mean at scaled radius ``a`` and of ``z`` at scaled radius 1, independent directions."""
    rng = np.random.default_rng(int(a))
    dir_2ND = rng.normal(size=(2, n_draw, n))
    dir_2ND /= np.linalg.norm(dir_2ND, axis=-1, keepdims=True)
    return np.float32(dir_2ND[1] * np.sinh(1.0) / np.sqrt(c)), np.float32(dir_2ND[0] * np.sinh(a) / np.sqrt(c))


@pytest.mark.parametrize("sigma_kind", ["scalar", "diag", "full"])
@pytest.mark.parametrize("a", [12.0, 16.0, 20.0])
def test_log_prob_hyperboloid_float32_tracks_float64_for_a_far_mean_and_a_distant_point(a: float, sigma_kind: str) -> None:
    """Float32 ``log_prob`` and its mean-gradient match float64 for a mean at scaled radius ``a`` and ``z`` near the origin.

    The pair is well conditioned: ``z`` sits at scaled radius 1, about ``a`` away from the mean, so rounding
    the stored points costs about 1e-8. The composition ``logmap`` -> transport stored ``log_μ(z)`` in the
    ambient chart at ``μ``, whose components are ``cosh a`` times the vector's length, and lost ``eps·cosh a``
    of it: gradient error 2.7e-4 .. 1.8e-2 at ``a = 12``, 0.73 .. 2.8 at 16 and 6.7e2 .. 4.7e3 at 20 on these
    inputs, now at most 5.8e-6 (value: 9.9e-6 .. 1.5e2, now at most 4.0e-7).
    (``logs/2026-10-07_wrapped-normal-far-mean/probe_test_numbers_{main,new}.out``.)
    """
    c, n = 0.5, 5
    z_s32_ND, mu_s32_ND = _far_mean_and_distant_point(a, c, n, n_draw=16)
    val32_N, grad32_ND = _log_prob_and_mean_grad(
        z_s32_ND, mu_s32_ND, _far_mean_sigma_for(sigma_kind, n, jnp.float32), c, jnp.float32
    )
    val64_N, grad64_ND = _log_prob_and_mean_grad(z_s32_ND, mu_s32_ND, _far_mean_sigma_for(sigma_kind, n, _F64), c, _F64)

    err_val = float(np.max(np.abs(val32_N - val64_N) / np.abs(val64_N)))
    err_grad = float(np.max(np.linalg.norm(grad32_ND - grad64_ND, axis=-1) / np.linalg.norm(grad64_ND, axis=-1)))
    assert err_val < 1e-5, f"float32 log_prob is {err_val:.2e} relative off float64 at a = {a}"
    assert err_grad < 1e-4, f"float32 mean-gradient is {err_grad:.2e} relative off float64 at a = {a}"


@pytest.mark.parametrize("a", [16.0, 20.0])
def test_log_prob_hyperboloid_mean_gradient_matches_the_closed_form_for_a_far_mean(a: float) -> None:
    """The float32 mean-gradient of ``log_prob`` matches the float64 closed form in ``dist`` for a far mean.

    An independent spelling of the same scalar-sigma density, ``-d²/(2·sigma²) - (n-1)·log(sinh(√c·d)/(√c·d))`` plus
    the normalizer, with ``d = dist(z, μ)`` on the same stored points. Relative error of the float32 gradient
    against it: 2.8 at ``a = 16`` and 4.3e3 at 20 before, 3.2e-6 and 5.8e-6 now. (The float64 gradient was
    already within 3.3e-14 of it.) (``logs/2026-10-07_wrapped-normal-far-mean/probe_test_numbers_{main,new}.out``.)
    """
    c, n, bound = 0.5, 5, 1e-4
    z_s32_ND, mu_s32_ND = _far_mean_and_distant_point(a, c, n, n_draw=16)
    _, grad_ND = _log_prob_and_mean_grad(z_s32_ND, mu_s32_ND, jnp.asarray(1.0, dtype=jnp.float32), c, jnp.float32)
    _, expected_ND = _log_prob_and_mean_grad(z_s32_ND, mu_s32_ND, jnp.asarray(1.0, dtype=_F64), c, _F64, closed_form=True)

    err = float(np.max(np.linalg.norm(grad_ND - expected_ND, axis=-1) / np.linalg.norm(expected_ND, axis=-1)))
    assert err < bound, f"mean-gradient is {err:.2e} relative off the closed form at a = {a}"


@pytest.mark.parametrize("mean_norm", [1e-1, 1e-3, 1e-5])
def test_log_prob_hyperboloid_mean_gradient_float32_tracks_float64_near_the_origin(mean_norm: float) -> None:
    """The mean-gradient of float32 ``log_prob`` matches float64 for a mean of tangent norm 1e-1 .. 1e-5.

    ``z`` is three nats (scaled) away. ``logmap`` is then in its polar-frame branch, whose derivative with
    respect to the base point loses ``~5·eps/(√c·‖μ_s‖)``: 4.0e-5, 4.8e-3 and 0.51 on these inputs. ``log_prob``
    no longer differentiates it: at most 9.9e-7.
    (``logs/2026-10-07_wrapped-normal-far-mean/probe_test_numbers_{main,new}.out``.)
    """
    c, n, n_draw = 0.1, 5, 16
    rng = np.random.default_rng(3)
    dir_2ND = rng.normal(size=(2, n_draw, n))
    dir_2ND /= np.linalg.norm(dir_2ND, axis=-1, keepdims=True)
    hyp = Hyperboloid(dtype=_F64)
    mu_NA = jax.vmap(lambda u_D: hyp.expmap_0(hyp.embed_spatial_0(u_D), c))(jnp.asarray(dir_2ND[0] * mean_norm))
    w_ND = jnp.asarray(dir_2ND[1] * 3.0 / np.sqrt(c))
    z_NA = jax.vmap(lambda w_D, m_A: hyp.expmap(hyp.ptransp_0(hyp.embed_spatial_0(w_D), m_A, c), m_A, c))(w_ND, mu_NA)
    z_s32_ND, mu_s32_ND = np.float32(np.asarray(z_NA)[:, 1:]), np.float32(np.asarray(mu_NA)[:, 1:])

    _, grad32_ND = _log_prob_and_mean_grad(z_s32_ND, mu_s32_ND, jnp.asarray(1.0, dtype=jnp.float32), c, jnp.float32)
    _, grad64_ND = _log_prob_and_mean_grad(z_s32_ND, mu_s32_ND, jnp.asarray(1.0, dtype=_F64), c, _F64)
    err = float(np.max(np.linalg.norm(grad32_ND - grad64_ND, axis=-1) / np.linalg.norm(grad64_ND, axis=-1)))
    assert err < 1e-5, f"float32 mean-gradient is {err:.2e} relative off float64 at |u| = {mean_norm}"


@pytest.mark.parametrize(("dtype", "rtol"), [(jnp.float32, 1e-4), (jnp.float64, 1e-12)])
@pytest.mark.parametrize(("model", "mean_radius"), [("hyperboloid", 0.0), ("hyperboloid", 0.05), ("poincare", 0.0)])
def test_log_prob_hessian_at_the_mean_matches_the_closed_form(model: str, mean_radius: float, dtype, rtol: float) -> None:
    """``jax.hessian`` of ``log_prob`` at ``z == mu`` is ``-(1/sigma² + (n-1)·c/3)·I`` in the chart of ``sample``.

    With ``z(w)`` built from the Gaussian draw ``w`` as ``sample`` builds it, the density is
    ``log N(w; 0, sigma²·I) - (n-1)·log(sinh(x)/x)``, ``x = √c·‖w‖``, whose Hessian at ``w = 0`` is the value above.
    The log-det used to read ``‖v‖`` through ``safe_norm``, whose second derivative at zero is zero, so the
    Hessian came out as ``-I/sigma²``: 10 % short for this cell.
    (``logs/2026-10-07_wrapped-normal-far-mean/probe_hessian_at_mean_{main,new}.out``.)

    The Poincaré mean stays at the origin here: away from it the Hessian at the mode has a second defect
    in the manifold's own maps, which this test does not cover.
    """
    c, n, sigma = 0.7, 3, 0.5
    mean_tangent_D = jnp.asarray([0.6, -0.48, 0.64], dtype=dtype) * mean_radius / np.sqrt(c)
    if model == "hyperboloid":
        hyp = Hyperboloid(dtype=dtype)
        mu = hyp.expmap_0(hyp.embed_spatial_0(mean_tangent_D), c)

        def log_p(w_D):
            z_A = hyp.expmap(hyp.ptransp_0(hyp.embed_spatial_0(w_D), mu, c), mu, c)
            return wrapped_normal_hyperboloid.log_prob(z_A, mu, sigma, c, manifold_module=hyp)
    else:
        ball = Poincare(dtype=dtype)
        mu = ball.expmap_0(mean_tangent_D / 2.0, c)

        def log_p(w_D):
            z_D = ball.addition(mu, ball.expmap_0(w_D / 2.0, c), c)
            return wrapped_normal_poincare.log_prob(z_D, mu, sigma, c, manifold_module=ball)

    hess_DD = jax.hessian(log_p)(jnp.zeros(n, dtype=dtype))
    expected_DD = -(1.0 / sigma**2 + (n - 1) * c / 3.0) * np.eye(n)
    np.testing.assert_allclose(np.asarray(hess_DD), expected_DD, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("module", [wrapped_normal_hyperboloid, wrapped_normal_poincare], ids=["hyperboloid", "poincare"])
def test_stack_of_covariances_works_in_log_prob_and_is_rejected_in_sample(module):
    """``log_prob`` takes one covariance per mean; ``sample`` takes one covariance and says so.

    ``sample`` used to fail on a ``(B, n, n)`` stack inside ``jax.random.multivariate_normal``, with a
    message about mismatched shapes.
    """
    n, c = 3, 1.0
    is_hyperboloid = module is wrapped_normal_hyperboloid
    manifold = (Hyperboloid if is_hyperboloid else Poincare)(dtype=jnp.float64)
    v_BD = 0.3 * jax.random.normal(jax.random.PRNGKey(0), (2, 2, n), dtype=jnp.float64)
    if is_hyperboloid:
        v_BD = jnp.concatenate([jnp.zeros((2, 2, 1)), v_BD], axis=-1)
    mu_BD, z_BD = jax.vmap(jax.vmap(manifold.expmap_0, in_axes=(0, None)), in_axes=(0, None))(v_BD, c)
    cov_BDD = jnp.stack([jnp.eye(n), 2.0 * jnp.eye(n) + 0.1])
    assert sigma_to_cov(cov_BDD, n, jnp.float64).shape == (2, n, n)

    batched = module.log_prob(z_BD, mu_BD, cov_BDD, c, manifold_module=manifold)
    looped = jnp.stack([module.log_prob(z_BD[b], mu_BD[b], cov_BDD[b], c, manifold_module=manifold) for b in range(2)])
    np.testing.assert_allclose(np.asarray(batched), np.asarray(looped), rtol=1e-12)
    assert not np.isclose(float(batched[0]), float(batched[1]))

    with pytest.raises(ValueError, match="sampling takes one covariance"):
        module.sample(jax.random.PRNGKey(1), mu_BD[0], cov_BDD, c, manifold_module=manifold)


# =============================================================================================
# scale= and cov= keywords, sigma deprecated (audit B15); log_prob in the manifold's dtype (D3)
# =============================================================================================

_MODULES = [wrapped_normal_hyperboloid, wrapped_normal_poincare]
_MODULE_IDS = ["hyperboloid", "poincare"]
_STD_ROWS = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [0.25, 0.35, 0.45]]


def _means_and_points(module, n: int, n_rows: int, dtype=_F64):
    """(manifold, mu_BX, z_BX): ``n_rows`` means near the origin and one point per mean, in the module's model.

    ``X`` is the point dimension: ambient ``n + 1`` on the hyperboloid, ``n`` on the ball.
    """
    key_mu, key_z = jax.random.split(jax.random.PRNGKey(5))
    v_mu_BD = 0.3 * jax.random.normal(key_mu, (n_rows, n), dtype=_F64)
    v_z_BD = 0.4 * jax.random.normal(key_z, (n_rows, n), dtype=_F64)
    if module is wrapped_normal_hyperboloid:
        manifold = Hyperboloid(dtype=dtype)

        def lift(v_D):
            return manifold.expmap_0(manifold.embed_spatial_0(v_D), 1.0)
    else:
        manifold = Poincare(dtype=dtype)

        def lift(v_D):
            return manifold.expmap_0(v_D, 1.0)

    return manifold, jax.vmap(lift)(v_mu_BD.astype(dtype)), jax.vmap(lift)(v_z_BD.astype(dtype))


def _origin_tangents(module, manifold, z_NX, mu_X, c: float):
    """Invert ``sample`` for one mean: the origin-tangent noise behind each draw, shape (N, n)."""
    if module is wrapped_normal_hyperboloid:
        origin_X = manifold.create_origin(c, mu_X.shape[-1] - 1)
        u_NX = jax.vmap(manifold.logmap, in_axes=(0, None, None))(z_NX, mu_X, c)
        return jax.vmap(manifold.ptransp, in_axes=(0, None, None, None))(u_NX, mu_X, origin_X, c)[:, 1:]
    z0_NX = jax.vmap(manifold.addition, in_axes=(None, 0, None))(-mu_X, z_NX, c)
    return 2.0 * jax.vmap(manifold.logmap_0, in_axes=(0, None))(z0_NX, c)


@pytest.mark.parametrize("n_rows", [3, 4])
@pytest.mark.parametrize("module", _MODULES, ids=_MODULE_IDS)
def test_scale_takes_a_batch_of_standard_deviations_per_row(module, n_rows: int) -> None:
    """``scale=`` with a (B, n) batch gives each (mean, point) row its own diagonal standard deviations.

    ``sigma`` reads every 2-D array as a covariance: a (3, 3) batch of standard deviations against (3, 3)
    means came back NaN (the batch was taken as one non-SPD covariance), and a (4, 3) batch raised. Oracles:
    the row-by-row call with that row's standard deviations, and the deprecated 1-D ``sigma``, which means
    the same thing.
    """
    n, c = 3, 1.0
    manifold, mu_BX, z_BX = _means_and_points(module, n, n_rows)
    std_BD = jnp.asarray(_STD_ROWS[:n_rows], dtype=_F64)

    batched_B = module.log_prob(z_BX, mu_BX, c=c, scale=std_BD, manifold_module=manifold)
    assert batched_B.shape == (n_rows,)
    for b in range(n_rows):
        row = module.log_prob(z_BX[b], mu_BX[b], c=c, scale=std_BD[b], manifold_module=manifold)
        with pytest.warns(DeprecationWarning):
            via_sigma = module.log_prob(z_BX[b], mu_BX[b], std_BD[b], c, manifold_module=manifold)
        np.testing.assert_allclose(float(batched_B[b]), float(row), rtol=1e-13)
        np.testing.assert_allclose(float(batched_B[b]), float(via_sigma), rtol=1e-12)


@pytest.mark.parametrize("kind", ["scale", "cov"])
@pytest.mark.parametrize("module", _MODULES, ids=_MODULE_IDS)
def test_sample_with_a_batch_of_scales_or_covariances_spreads_each_mean_by_its_own(module, kind: str) -> None:
    """``sample`` pairs a (B, n) ``scale`` or a (B, n, n) ``cov`` with the B means, row by row.

    ``sigma`` takes one covariance only (a stack raises in ``sample``; see the test above). The recovered
    origin-tangent noise of each mean must have that row's covariance.
    """
    n, c, n_rows = 3, 1.0, 3
    manifold, mu_BX, _ = _means_and_points(module, n, n_rows)
    std_BD = jnp.asarray(_STD_ROWS[:n_rows], dtype=_F64)
    if kind == "scale":
        keyword = {"scale": std_BD}
        cov_BDD = jax.vmap(jnp.diag)(std_BD**2)
    else:
        chol_DD = jnp.asarray([[1.0, 0.0, 0.0], [0.4, 0.9, 0.0], [-0.2, 0.3, 0.8]], dtype=_F64)
        cov_BDD = std_BD[:, :, None] * (chol_DD @ chol_DD.T)[None] * std_BD[:, None, :]
        keyword = {"cov": cov_BDD}

    z_NBX = module.sample(jax.random.PRNGKey(4), mu_BX, c=c, sample_shape=(_DIST_N,), manifold_module=manifold, **keyword)
    assert z_NBX.shape == (_DIST_N, n_rows, mu_BX.shape[-1])
    for b in range(n_rows):
        _assert_tangent_moments(_origin_tangents(module, manifold, z_NBX[:, b], mu_BX[b], c), cov_BDD[b])


@pytest.mark.parametrize("module", _MODULES, ids=_MODULE_IDS)
def test_sigma_is_deprecated_and_keeps_its_meaning(module, on_gpu) -> None:
    """``sigma`` warns (naming ``scale=`` and ``cov=``) and means what it meant; the keywords give the same numbers.

    A scalar or 1-D ``sigma`` is a standard deviation (``scale=``), a matrix is a covariance (``cov=``). The
    draws are bit-identical (the diagonal path multiplies the same normal draws by the standard deviations,
    which is what the Cholesky factor of a diagonal covariance does), and ``log_prob`` agrees to rounding.

    On a GPU the ``sigma`` route and the keyword route do not round identically (a Cholesky factor of a diagonal
    covariance against the standard deviations, for one), so the draws are held to 2 eps times the largest draw
    coordinate instead: the A100 gives float64 differences of 2.2e-16 (hyperboloid) and 1.1e-16 (Poincaré),
    at most 0.68 and 1.28 eps times the largest coordinate of the case with the smallest draws.
    """
    n, c = 3, 1.0
    manifold, mu_BX, z_BX = _means_and_points(module, n, 1)
    mu_X, z_X = mu_BX[0], z_BX[0]
    key = jax.random.PRNGKey(2)
    chol_DD = jnp.asarray([[0.30, 0.0, 0.0], [0.12, 0.25, 0.0], [0.05, 0.08, 0.20]], dtype=_F64)
    cases = [
        (jnp.asarray(0.3, dtype=_F64), "scale"),
        (jnp.asarray([0.2, 0.3, 0.4], dtype=_F64), "scale"),
        (chol_DD @ chol_DD.T, "cov"),
        (jnp.asarray(_STD_ROWS[:3], dtype=_F64) ** 2 + 0.5 * jnp.eye(3), "cov"),  # a (3, 3) is a covariance
    ]
    for sigma, name in cases:
        with pytest.warns(DeprecationWarning, match=r"`sigma` is deprecated.*scale=.*cov="):
            z_old_SX = module.sample(key, mu_X, sigma, c, sample_shape=(6,), manifold_module=manifold)
        with pytest.warns(DeprecationWarning, match=r"`sigma` is deprecated.*scale=.*cov="):
            lp_old = module.log_prob(z_X, mu_X, sigma, c, manifold_module=manifold)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            z_new_SX = module.sample(key, mu_X, c=c, sample_shape=(6,), manifold_module=manifold, **{name: sigma})
            lp_new = module.log_prob(z_X, mu_X, c=c, manifold_module=manifold, **{name: sigma})
        if on_gpu:
            bound = 2 * float(jnp.finfo(_F64).eps) * float(np.max(np.abs(np.asarray(z_old_SX))))
            np.testing.assert_allclose(np.asarray(z_new_SX), np.asarray(z_old_SX), rtol=0, atol=bound)
        else:
            np.testing.assert_array_equal(np.asarray(z_new_SX), np.asarray(z_old_SX))
        np.testing.assert_allclose(float(lp_new), float(lp_old), rtol=1e-13)


@pytest.mark.parametrize("module", _MODULES, ids=_MODULE_IDS)
def test_negative_scale_means_its_absolute_value_as_sigma_does(module) -> None:
    """``scale=-s`` is the distribution N(0, diag(s²)) in ``log_prob`` as in ``sample``, and as ``sigma=-s`` was.

    ``sample`` drew ``std·noise`` (a valid draw for either sign) while ``log_prob`` took ``log(std)`` and returned
    NaN, so code moving a signed parameter from ``sigma`` (which squares it) to ``scale=`` sampled normally and got
    NaN log-probabilities. The log-determinant now sums ``log|std|``. The gradient in ``scale`` is checked against
    central finite differences at a negative value.
    """
    n, c = 3, 1.0
    manifold, mu_BX, z_BX = _means_and_points(module, n, 2)
    std_BD = jnp.asarray([[0.3, -0.4, 0.5], [-0.2, -0.3, 0.25]], dtype=_F64)

    lp_neg_B = module.log_prob(z_BX, mu_BX, c=c, scale=std_BD, manifold_module=manifold)
    lp_pos_B = module.log_prob(z_BX, mu_BX, c=c, scale=jnp.abs(std_BD), manifold_module=manifold)
    np.testing.assert_array_equal(np.asarray(lp_neg_B), np.asarray(lp_pos_B))
    for b in range(2):
        with pytest.warns(DeprecationWarning):
            via_sigma = module.log_prob(z_BX[b], mu_BX[b], std_BD[b], c, manifold_module=manifold)
        np.testing.assert_allclose(float(lp_neg_B[b]), float(via_sigma), rtol=1e-12)
    lp_scalar = module.log_prob(z_BX[0], mu_BX[0], c=c, scale=-0.3, manifold_module=manifold)
    np.testing.assert_array_equal(
        np.asarray(lp_scalar), np.asarray(module.log_prob(z_BX[0], mu_BX[0], c=c, scale=0.3, manifold_module=manifold))
    )

    def lp_of_scale(std_D):
        return module.log_prob(z_BX[1], mu_BX[1], c=c, scale=std_D, manifold_module=manifold)

    grad_D = np.asarray(jax.grad(lp_of_scale)(std_BD[1]))
    h = 1e-6
    fd_D = np.array(
        [
            (float(lp_of_scale(std_BD[1].at[i].add(h))) - float(lp_of_scale(std_BD[1].at[i].add(-h)))) / (2 * h)
            for i in range(n)
        ]
    )
    np.testing.assert_allclose(grad_D, fd_D, rtol=1e-7)


@pytest.mark.parametrize("module", _MODULES, ids=_MODULE_IDS)
def test_exactly_one_of_sigma_scale_and_cov(module) -> None:
    """None, or more than one, of ``sigma``/``scale=``/``cov=`` raises, as do a missing ``c`` and misshapen arrays."""
    n, c = 3, 1.0
    manifold, mu_BX, z_BX = _means_and_points(module, n, 1)
    mu_X, z_X = mu_BX[0], z_BX[0]
    key = jax.random.PRNGKey(0)
    eye_DD = jnp.eye(n, dtype=_F64)
    with pytest.raises(TypeError, match="exactly one of"):
        module.log_prob(z_X, mu_X, c=c, manifold_module=manifold)
    with pytest.raises(TypeError, match="exactly one of"):
        module.log_prob(z_X, mu_X, 0.3, c, scale=0.3, manifold_module=manifold)
    with pytest.raises(TypeError, match="exactly one of"):
        module.sample(key, mu_X, c=c, scale=0.3, cov=eye_DD, manifold_module=manifold)
    with pytest.raises(TypeError, match="'c'"):
        module.sample(key, mu_X, scale=0.3, manifold_module=manifold)
    with pytest.raises(TypeError, match="'c'"):
        module.log_prob(z_X, mu_X, scale=0.3, manifold_module=manifold)
    with pytest.raises(ValueError, match="scale"):
        module.log_prob(z_X, mu_X, c=c, scale=jnp.ones(n - 1, dtype=_F64), manifold_module=manifold)
    with pytest.raises(ValueError, match="cov"):
        module.sample(key, mu_X, c=c, cov=jnp.ones(n, dtype=_F64), manifold_module=manifold)
    with pytest.raises(ValueError, match="cov"):
        module.log_prob(z_X, mu_X, c=c, cov=jnp.eye(n + 1, dtype=_F64), manifold_module=manifold)


@pytest.mark.parametrize(("manifold_dtype", "input_dtype"), [(jnp.float32, _F64), (_F64, jnp.float32)])
@pytest.mark.parametrize("module", _MODULES, ids=_MODULE_IDS)
def test_log_prob_computes_in_the_manifold_dtype(module, manifold_dtype, input_dtype) -> None:
    """``log_prob`` casts ``z``, ``mu`` and the noise parameters to the manifold's dtype and returns that dtype.

    It used to compute the Gaussian term in ``z``'s dtype: with a float32 manifold, float64 inputs promoted the
    result to float64, and with a float64 manifold, float32 inputs ran the Gaussian term in float32. Oracle: the
    same call with every input cast to the manifold's dtype beforehand.
    """
    n, c = 3, 1.0
    manifold, mu_BX, z_BX = _means_and_points(module, n, 2, dtype=manifold_dtype)
    z_in, mu_in = z_BX.astype(input_dtype), mu_BX.astype(input_dtype)
    z_cast, mu_cast = z_in.astype(manifold_dtype), mu_in.astype(manifold_dtype)

    sigma_in = jnp.asarray(0.4, dtype=input_dtype)
    lp = module.log_prob(z_in, mu_in, sigma_in, c, manifold_module=manifold)
    expected = module.log_prob(z_cast, mu_cast, sigma_in.astype(manifold_dtype), c, manifold_module=manifold)
    assert lp.dtype == manifold_dtype
    np.testing.assert_array_equal(np.asarray(lp), np.asarray(expected))

    for keyword in ({"scale": jnp.asarray([0.3, 0.4, 0.5], dtype=input_dtype)}, {"cov": 0.16 * jnp.eye(n, dtype=input_dtype)}):
        lp = module.log_prob(z_in, mu_in, c=c, manifold_module=manifold, **keyword)
        cast = {name: value.astype(manifold_dtype) for name, value in keyword.items()}
        expected = module.log_prob(z_cast, mu_cast, c=c, manifold_module=manifold, **cast)
        assert lp.dtype == manifold_dtype
        np.testing.assert_array_equal(np.asarray(lp), np.asarray(expected))
