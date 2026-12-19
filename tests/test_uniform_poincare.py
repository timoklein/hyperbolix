"""Tests for Riemannian-uniform distribution on Poincaré geodesic ball.

Dimension key:
  N: number of samples          D: spatial/manifold dimension (n)
  S: sample axes (sample_shape) T: total flattened points (prod of the leading axes)
  A, B: the two leading axes of a rank-3 log_prob input
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats

from hyperbolix.distributions import uniform_poincare
from hyperbolix.distributions.uniform_poincare import _sample_radial, _sample_uniform_direction
from hyperbolix.manifolds.poincare import Poincare


# ---------------------------------------------------------------------------
# Volume tests
#
# The value-level assertions below run at ``volume``'s default dtype (float64 here, since
# conftest enables x64) and carry float64 tolerances. The dtype axis itself is exercised
# separately by ``test_volume_dtype_follows_request``.
# ---------------------------------------------------------------------------
def test_volume_n2_c1_exact():
    """n=2, c=1: exact formula Vol = 2π(cosh(R) - 1)."""
    R = 2.0
    vol = uniform_poincare.volume(1.0, dim=2, radius=R)
    expected = 2.0 * jnp.pi * (jnp.cosh(R) - 1.0)
    assert jnp.allclose(vol, expected, atol=1e-7), f"vol={vol}, expected={expected}"


@pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
def test_volume_n3_exact(c):
    """n=3: exact formula Vol = (π/c^{3/2})·(sinh(2√c·R) - 2√c·R), including c ≠ 1.

    Every other value-level volume assertion runs at c = 1, where the ``1/√c^{n-1}``
    curvature scaling and (at n = 2) the ``ω_{n-1} = 2π^{n/2}/Γ(n/2)`` sphere area are both
    exactly 1 — deleting either factor from ``volume`` passed the whole file.
    """
    R = 1.5
    sqrt_c = jnp.sqrt(jnp.float64(c))
    expected = jnp.pi / c**1.5 * (jnp.sinh(2.0 * sqrt_c * R) - 2.0 * sqrt_c * R)
    vol = uniform_poincare.volume(c, dim=3, radius=R)
    assert jnp.allclose(vol, expected, rtol=1e-9), f"vol={vol}, expected={expected}"


def test_volume_monotone_in_R():
    """Volume increases with R."""
    vols = [float(uniform_poincare.volume(1.0, dim=3, radius=r)) for r in [0.5, 1.0, 2.0, 4.0]]
    for i in range(len(vols) - 1):
        assert vols[i] < vols[i + 1], f"Volume not monotone: {vols}"


# =============================================================================================
# dtype propagation (audit E2.1 / E2.3)
#
# ``volume`` used to hardcode ``jnp.float64(c)`` and hold its Gauss-Legendre tables as
# module-level float64 arrays, and ``sample``/``log_prob`` inherited that: a float32 caller got
# a float64 array back. Both wrapped-normal siblings infer the dtype from the caller's own
# array (``mu``), which is the convention these tests pin for ``center`` / ``x``.
# =============================================================================================


def test_volume_dtype_follows_request(dtype):
    """``volume`` computes and returns at the requested dtype (default: JAX's default float)."""
    vol = uniform_poincare.volume(1.0, dim=3, radius=1.5, dtype=dtype)
    assert vol.dtype == dtype

    # Same number to float32 precision, whichever dtype the quadrature ran in.
    vol_default = uniform_poincare.volume(1.0, dim=3, radius=1.5)
    assert jnp.allclose(vol.astype(jnp.float64), vol_default.astype(jnp.float64), rtol=1e-6)


def test_log_prob_dtype_follows_input(dtype):
    """``log_prob`` returns ``x.dtype`` — no silent float64 upcast from the volume quadrature."""
    Poincare(dtype=dtype)
    x_D = jnp.zeros(3, dtype=dtype)
    assert uniform_poincare.log_prob(x_D, 1.0, radius=1.5).dtype == dtype

    # The -inf branch must not upcast either: ``jnp.where`` takes the wider of its two arms.
    outside_D = jnp.array([0.8, 0.0, 0.0], dtype=dtype)
    lp_outside = uniform_poincare.log_prob(outside_D, 1.0, radius=0.5)
    assert lp_outside.dtype == dtype
    assert lp_outside == -jnp.inf


@pytest.mark.parametrize(("x_dtype", "center_dtype"), [(jnp.float32, jnp.float64), (jnp.float64, jnp.float32)])
def test_log_prob_computes_in_x_dtype(x_dtype, center_dtype):
    """``x``'s dtype decides: a ``center`` of the other dtype is cast to it, and the log-volume is computed in it.

    The oracle is the same call with the center pre-cast to ``x``'s dtype, so a regression that computes in the
    promoted dtype and casts only the result is caught by value, not only by dtype.
    """
    x_ND = jnp.array([[0.1, -0.2, 0.05], [0.0, 0.0, 0.0], [0.9, 0.0, 0.0]], dtype=x_dtype)
    center_D = jnp.array([0.05, 0.0, 0.0], dtype=center_dtype)
    lp_N = uniform_poincare.log_prob(x_ND, 1.0, radius=1.5, center=center_D)
    expected_N = uniform_poincare.log_prob(x_ND, 1.0, radius=1.5, center=center_D.astype(x_dtype))
    assert lp_N.dtype == x_dtype
    np.testing.assert_array_equal(np.asarray(lp_N), np.asarray(expected_N))
    assert np.all(np.isfinite(np.asarray(lp_N[:2]))) and lp_N[2] == -jnp.inf


def test_sample_dtype_follows_center(dtype):
    """With no explicit ``dtype``, ``sample`` infers it from ``center`` (mirrors ``mu`` upstream)."""
    key = jax.random.PRNGKey(3)
    center_D = jnp.array([0.2, -0.1], dtype=dtype)
    samples_ND = uniform_poincare.sample(key, 1.0, dim=2, radius=1.0, sample_shape=(8,), center=center_D)
    assert samples_ND.dtype == dtype


def test_sample_dtype_defaults_to_jax_default_float():
    """With neither ``dtype`` nor ``center``, JAX's default float dtype decides (float64 here: x64 is on)."""
    key = jax.random.PRNGKey(4)
    samples_ND = uniform_poincare.sample(key, 1.0, dim=3, radius=1.0, sample_shape=(8,))
    assert samples_ND.dtype == jnp.result_type(float)


def test_sample_explicit_dtype_overrides_center(dtype):
    """An explicit ``dtype`` wins over the inferred one."""
    key = jax.random.PRNGKey(5)
    other = jnp.float64 if dtype == jnp.float32 else jnp.float32
    center_D = jnp.array([0.2, -0.1], dtype=other)
    samples_ND = uniform_poincare.sample(key, 1.0, dim=2, radius=1.0, sample_shape=(8,), center=center_D, dtype=dtype)
    assert samples_ND.dtype == dtype


# ---------------------------------------------------------------------------
# Sample shape tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3, 5])
def test_sample_shape(n, dtype):
    """Output shape matches sample_shape + (n,)."""
    key = jax.random.PRNGKey(42)
    samples = uniform_poincare.sample(key, 1.0, dim=n, radius=1.5, sample_shape=(50,), dtype=dtype)
    assert samples.shape == (50, n)
    assert samples.dtype == dtype


def test_sample_single(dtype):
    """Single sample (no sample_shape) returns shape (n,); jit reproduces the eager draw."""
    key = jax.random.PRNGKey(0)
    Poincare(dtype=dtype)
    x = uniform_poincare.sample(key, 1.0, dim=3, radius=1.0, dtype=dtype)
    assert x.shape == (3,)

    # Folded in from the former standalone test_sample_jit, which only re-asserted the shape.
    @jax.jit
    def _sample(k):
        return uniform_poincare.sample(k, 1.0, dim=3, radius=1.0, dtype=dtype)

    assert jnp.allclose(_sample(key), x, atol=1e-6)


def test_sample_batch_shape(dtype):
    """Multi-dimensional sample_shape works."""
    key = jax.random.PRNGKey(1)
    samples = uniform_poincare.sample(key, 1.0, dim=2, radius=1.0, sample_shape=(4, 5), dtype=dtype)
    assert samples.shape == (4, 5, 2)


# ---------------------------------------------------------------------------
# Manifold validity tests
# ---------------------------------------------------------------------------
def test_samples_in_poincare_ball(dtype):
    """All samples satisfy ||x|| < 1/√c."""
    key = jax.random.PRNGKey(7)
    c = 0.5
    samples = uniform_poincare.sample(key, c, dim=3, radius=2.0, sample_shape=(500,), dtype=dtype)
    norms = jnp.sqrt(jnp.sum(samples**2, axis=-1))
    ball_radius = 1.0 / jnp.sqrt(c)
    assert jnp.all(norms < ball_radius), f"Max norm {jnp.max(norms)} >= ball radius {ball_radius}"


@pytest.mark.parametrize("c", [0.1, 0.5, 1.0, 2.0])
def test_samples_within_geodesic_ball(c, dtype):
    """All samples have geodesic distance ≤ R from center, across curvatures.

    Absorbs the former ``test_sample_multiple_curvatures``, which asserted the same
    containment plus a shape already pinned by ``test_sample_shape``.
    """
    key = jax.random.PRNGKey(8)
    manifold = Poincare(dtype=dtype)
    R = 1.5
    samples = uniform_poincare.sample(key, c, dim=3, radius=R, sample_shape=(500,), dtype=dtype)
    assert samples.shape == (500, 3)
    dists = jax.vmap(lambda x: manifold.dist_0(x, c))(samples)
    # Allow small numerical tolerance
    assert jnp.all(dists <= R + 1e-5), f"Max dist {jnp.max(dists)} > R={R}"


def test_samples_within_geodesic_ball_nonorigin_center(dtype):
    """Samples around non-origin center stay within geodesic ball."""
    key = jax.random.PRNGKey(9)
    manifold = Poincare(dtype=dtype)
    c, R = 1.0, 1.0
    center = jnp.array([0.3, 0.1], dtype=dtype)
    samples = uniform_poincare.sample(key, c, dim=2, radius=R, sample_shape=(500,), center=center, dtype=dtype)
    dists = jax.vmap(lambda x: manifold.dist(x, center, c))(samples)
    assert jnp.all(dists <= R + 1e-5), f"Max dist {jnp.max(dists)} > R={R}"


# ---------------------------------------------------------------------------
# Empirical uniformity (n=2): radial CDF check
# ---------------------------------------------------------------------------
def test_radial_cdf_n2(dtype, tolerance):
    """Radial CDF matches theoretical F(r) = (cosh(√c·r)-1)/(cosh(√c·R)-1)."""
    key = jax.random.PRNGKey(42)
    manifold = Poincare(dtype=dtype)
    c, R = 1.0, 2.0
    n_samples = 5000

    samples = uniform_poincare.sample(key, c, dim=2, radius=R, sample_shape=(n_samples,), dtype=dtype)
    dists = jax.vmap(lambda x: manifold.dist_0(x, c))(samples)

    # Theoretical CDF: F(r) = (cosh(√c·r) - 1) / (cosh(√c·R) - 1)
    sqrt_c = jnp.sqrt(c)
    normalizer = jnp.cosh(sqrt_c * R) - 1.0

    # Check at several quantile points
    for q in [0.25, 0.5, 0.75]:
        # Theoretical quantile: r_q where F(r_q) = q
        # cosh(√c·r_q) = 1 + q·(cosh(√c·R) - 1)
        r_q = jnp.acosh(1.0 + q * normalizer) / sqrt_c
        empirical_cdf = jnp.mean(dists <= r_q)
        # KS-style tolerance: allow some slack for finite samples
        assert abs(float(empirical_cdf) - q) < 0.05, f"CDF mismatch at q={q}: empirical={float(empirical_cdf):.3f}"


# ---------------------------------------------------------------------------
# log_prob tests
# ---------------------------------------------------------------------------
def test_log_prob_constant_inside(dtype, tolerance):
    """log_prob is constant for all points inside the ball."""
    key = jax.random.PRNGKey(99)
    Poincare(dtype=dtype)
    c, R = 1.0, 1.5
    samples = uniform_poincare.sample(key, c, dim=3, radius=R, sample_shape=(100,), dtype=dtype)
    lps = uniform_poincare.log_prob(samples, c, radius=R)
    # All values should be identical
    atol, _ = tolerance
    assert jnp.allclose(lps, lps[0], atol=atol), f"log_prob not constant: std={jnp.std(lps)}"


def test_log_prob_equals_neg_log_volume(dtype, tolerance):
    """log_prob inside ball equals -log(volume)."""
    atol, _ = tolerance
    Poincare(dtype=dtype)
    c, R, n = 1.0, 1.5, 3
    x = jnp.zeros(n, dtype=dtype)  # Origin is inside the ball
    lp = uniform_poincare.log_prob(x, c, radius=R)
    vol = uniform_poincare.volume(c, dim=n, radius=R)
    expected = -jnp.log(vol)
    assert jnp.allclose(lp, expected, atol=atol), f"lp={lp}, expected={expected}"

    # Folded in from the former standalone test_log_prob_jit, which only asserted isfinite.
    lp_jit = jax.jit(lambda xi: uniform_poincare.log_prob(xi, c, radius=R))(x)
    assert jnp.allclose(lp_jit, lp, atol=atol)


@pytest.mark.parametrize(
    "n, c, R",
    [(11, 1.0, 10.0), (10, 1.0, 30.0), (3, 1.0, 45.0), (2, 1.0, 1.0), (5, 1.0, 1.5), (3, 1.0, 1e-3)],
    ids=["overflow-n11-R10", "overflow-n10-R30", "overflow-n3-R45", "n2-R1", "n5-R1.5", "n3-R1e-3"],
)
def test_log_prob_float32_tracks_float64_where_the_volume_overflows(n: int, c: float, R: float):
    """float32 log_prob inside the ball matches float64, also where the volume overflows float32.

    ``log_prob`` used to take ``log(volume(...))``: in float32 the volume passes the float32
    maximum at n = 11, R = 10 and the log-probability inside the ball came out ``-inf``
    (expected -93.80). Rows without overflow pin that the log-space form keeps their values.
    """
    lp32 = uniform_poincare.log_prob(jnp.zeros(n, dtype=jnp.float32), c, radius=R)
    lp64 = uniform_poincare.log_prob(jnp.zeros(n, dtype=jnp.float64), c, radius=R)
    assert lp32.dtype == jnp.float32
    np.testing.assert_allclose(float(lp32), float(lp64), rtol=1e-6)
    # float64 agrees with -log of the float64 volume (finite there for every row).
    np.testing.assert_allclose(
        float(lp64), -float(jnp.log(uniform_poincare.volume(c, dim=n, radius=R, dtype=jnp.float64))), rtol=1e-13
    )


@pytest.mark.parametrize("n", [1, 2, 5])
def test_log_volume_of_a_radius_zero_ball_is_neg_inf(n: int, dtype):
    """A ball of radius zero has log-volume ``-inf`` in every dimension, as ``log(volume)`` gave.

    For n = 1 the integrand has no ``sinh`` factor; multiplying its ``-inf`` log by ``n - 1 = 0``
    would give NaN.
    """
    log_vol = uniform_poincare._log_volume(1.0, n, 0.0, dtype)
    assert log_vol == -jnp.inf, f"expected -inf, got {log_vol}"
    # R > 0: the log-space form agrees with the log of the volume (for n = 1 that is log(2R)).
    expected = (
        np.log(2 * 0.7) if n == 1 else float(jnp.log(uniform_poincare.volume(4.0, dim=n, radius=0.7, dtype=jnp.float64)))
    )
    # float32: a 64-term logsumexp of float32 logs; 2.4e-6 off on an A100, below 1e-6 on CPU.
    rtol = 1e-5 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(float(uniform_poincare._log_volume(4.0, n, 0.7, dtype)), expected, rtol=rtol)


def test_log_prob_neg_inf_outside(dtype):
    """log_prob is -inf for points outside the geodesic ball."""
    Poincare(dtype=dtype)
    c, R = 1.0, 0.5
    # A point far from origin (but still in Poincaré ball)
    x = jnp.array([0.8, 0.0], dtype=dtype)
    lp = uniform_poincare.log_prob(x, c, radius=R)
    assert lp == -jnp.inf, f"Expected -inf, got {lp}"


def test_log_prob_nonorigin_center(dtype, tolerance):
    """log_prob works with non-origin center."""
    atol, _ = tolerance
    Poincare(dtype=dtype)
    c, R = 1.0, 1.0
    center = jnp.array([0.3, 0.0], dtype=dtype)

    # Center itself should be inside
    lp_center = uniform_poincare.log_prob(center, c, radius=R, center=center)
    vol = uniform_poincare.volume(c, dim=2, radius=R)
    assert jnp.allclose(lp_center, -jnp.log(vol), atol=atol)

    # A point far from center should be outside
    far_point = jnp.array([-0.8, 0.0], dtype=dtype)
    lp_far = uniform_poincare.log_prob(far_point, c, radius=R, center=center)
    assert lp_far == -jnp.inf


def test_log_prob_batch(dtype, tolerance):
    """log_prob handles batched inputs."""
    atol, _ = tolerance
    Poincare(dtype=dtype)
    c, R = 1.0, 1.5
    key = jax.random.PRNGKey(55)
    samples = uniform_poincare.sample(key, c, dim=2, radius=R, sample_shape=(20,), dtype=dtype)
    lps = uniform_poincare.log_prob(samples, c, radius=R)
    assert lps.shape == (20,)
    vol = uniform_poincare.volume(c, dim=2, radius=R, dtype=dtype)
    expected = -jnp.log(vol)
    assert jnp.allclose(lps, expected, atol=atol)


@pytest.mark.parametrize("sample_shape", [(), (5,), (2, 3), (2, 3, 4)])
def test_log_prob_arbitrary_leading_axes(sample_shape, dtype, tolerance):
    """``log_prob`` honours its documented ``(..., n) -> (...)`` contract at every rank (audit E2.4).

    ``manifold.dist``/``dist_0`` are single-point ops, so the old single ``jax.vmap`` covered
    exactly one leading axis: ndim > 2 raised ``TypeError: dot_general requires contracting
    dimensions to have the same shape``. The rank-0 and rank-1 cases are the ones the old code
    did handle, kept here so the flatten/reshape can't regress them.
    """
    atol, _ = tolerance
    Poincare(dtype=dtype)
    c, R, n = 1.0, 1.5, 2
    key = jax.random.PRNGKey(56)
    samples_SD = uniform_poincare.sample(key, c, dim=n, radius=R, sample_shape=sample_shape, dtype=dtype)

    lps_S = uniform_poincare.log_prob(samples_SD, c, radius=R)
    assert lps_S.shape == sample_shape
    assert lps_S.dtype == dtype

    # Same values as the flattened call, so the reshape is not scrambling the layout.
    lps_flat_T = uniform_poincare.log_prob(samples_SD.reshape(-1, n), c, radius=R)
    assert jnp.allclose(lps_S.reshape(-1), lps_flat_T, atol=atol)


def test_log_prob_leading_axes_mixed_inside_outside(dtype):
    """A rank-3 input keeps the inside/-inf verdict aligned with each point's position."""
    Poincare(dtype=dtype)
    c, R = 1.0, 0.5
    # (2, 2, 2): row 0 inside the ball around the origin, row 1 outside it.
    x_ABD = jnp.array(
        [[[0.0, 0.0], [0.05, 0.05]], [[0.8, 0.0], [0.0, -0.85]]],
        dtype=dtype,
    )
    lps_AB = uniform_poincare.log_prob(x_ABD, c, radius=R)
    assert lps_AB.shape == (2, 2)
    assert bool(jnp.all(jnp.isfinite(lps_AB[0])))
    assert bool(jnp.all(lps_AB[1] == -jnp.inf))


# =============================================================================================
# Radial and angular laws (audit M2-04, M2-11, M2-14)
#
# ``test_radial_cdf_n2`` above only touches the n = 2 closed-form branch, at three quantiles.
# The rejection branch (n >= 3), the non-origin-center path and the direction sampler had no
# distributional check at all: a sampler that returned the *proposal* instead of the accepted
# value, ignored ``center``, or drew directions from a lattice would pass every containment,
# shape and dtype assertion in this file.
#
# Fixed seeds and float64 throughout: the assertions are one-sided KS bounds, not p-value
# lotteries.
# =============================================================================================

_F64 = jnp.float64
_KS_N = 8000
_KS_MAX_D = 0.04
"""One-sided KS acceptance bound. At N = 8000 the observed null statistics are 0.008-0.016 and
0.04 is the p ~ 1e-11 point, while the nearest *wrong* law in each family (the n+1 radial
density, the Beta with a+1) gives 0.05-0.14 — a comfortable margin on both sides."""


def _radial_cdf_reference(r_N: np.ndarray, c: float, R: float, n: int) -> np.ndarray:
    """CDF of the geodesic radius under the Riemannian-uniform law: ∫ sinh^{n-1}(√c t) dt, normalized.

    Independent dense-trapezoid transcription of the radial density (the library computes its
    volume by 64-point Gauss-Legendre and never forms this CDF).
    """
    grid_Q = np.linspace(0.0, R, 40001)
    density_Q = np.sinh(np.sqrt(c) * grid_Q) ** (n - 1)
    cumulative_Q = np.concatenate([[0.0], np.cumsum(0.5 * (density_Q[1:] + density_Q[:-1]) * np.diff(grid_Q))])
    return np.interp(np.clip(r_N, 0.0, R), grid_Q, cumulative_Q / cumulative_Q[-1])


@pytest.mark.parametrize(("n", "c", "R"), [(3, 1.0, 2.0), (5, 0.4, 2.5), (8, 2.0, 1.5)])
def test_radial_law_matches_reference_cdf_rejection_branch(n: int, c: float, R: float) -> None:
    """n >= 3 (rejection sampler): the geodesic radii follow p(r) ∝ sinh^{n-1}(√c·r) on [0, R].

    Discriminating case: the acceptance exponent ``(n-2)/2``. Dropping it turns the radial law
    into the n = 2 one, which this KS bound rejects by an order of magnitude, while every other
    test in the file (containment, shape, dtype, log_prob) stays green.
    """
    manifold = Poincare(dtype=_F64)
    samples_ND = uniform_poincare.sample(jax.random.PRNGKey(20), c, dim=n, radius=R, sample_shape=(_KS_N,), dtype=_F64)
    radii_N = np.asarray(jax.vmap(lambda x_D: manifold.dist_0(x_D, c))(samples_ND))
    statistic = scipy.stats.kstest(radii_N, lambda r: _radial_cdf_reference(r, c, R, n)).statistic
    assert statistic < _KS_MAX_D, f"KS statistic {statistic:.4f} against p(r) ∝ sinh^{n - 1}(√c·r)"


@pytest.mark.parametrize(("n", "c", "R"), [(2, 1.0, 1.0), (3, 0.5, 2.0)])
def test_radial_law_around_nonorigin_center(n: int, c: float, R: float) -> None:
    """With a non-origin center the radii *measured from that center* follow the same law.

    The Möbius translation ``center ⊕ ·`` is an isometry, so it must move the ball without
    reshaping the radial profile. The origin-referenced control below is what makes this a real
    check of ``center``: a sampler that ignored the argument would still pass the recentered
    bound if the center were near the origin, but its origin-referenced statistic would stay
    small instead of blowing up.
    """
    manifold = Poincare(dtype=_F64)
    center_D = jnp.asarray([0.3, -0.15] + [0.1] * (n - 2), dtype=_F64) / np.sqrt(c)
    samples_ND = uniform_poincare.sample(
        jax.random.PRNGKey(21), c, dim=n, radius=R, sample_shape=(_KS_N,), center=center_D, dtype=_F64
    )

    radii_N = np.asarray(jax.vmap(lambda x_D: manifold.dist(x_D, center_D, c))(samples_ND))
    statistic = scipy.stats.kstest(radii_N, lambda r: _radial_cdf_reference(r, c, R, n)).statistic
    assert statistic < _KS_MAX_D, f"KS statistic {statistic:.4f} for radii around the center"

    radii_from_origin_N = np.asarray(jax.vmap(lambda x_D: manifold.dist_0(x_D, c))(samples_ND))
    origin_statistic = scipy.stats.kstest(radii_from_origin_N, lambda r: _radial_cdf_reference(r, c, R, n)).statistic
    assert origin_statistic > 0.1, f"origin-referenced radii also match ({origin_statistic:.4f}): center had no effect"


@pytest.mark.parametrize("n", [3, 5, 10])
def test_direction_marginal_matches_beta(n: int) -> None:
    """Directions are uniform on S^{n-1}: (u₁+1)/2 follows Beta((n-1)/2, (n-1)/2).

    A moment oracle is provably vacuous here — E[u] = 0 and E[u uᵀ] = I/n hold for *any*
    sign-symmetric direction law, including one that only ever returns coordinate axes — so the
    exact first-coordinate marginal is what pins the distribution. Density of u₁ on [-1, 1] is
    ∝ (1 - u₁²)^{(n-3)/2}; substituting t = (u₁+1)/2 gives the symmetric Beta above.
    """
    directions_ND = np.asarray(_sample_uniform_direction(jax.random.PRNGKey(22), n, (_KS_N,), _F64))
    assert np.max(np.abs(np.linalg.norm(directions_ND, axis=-1) - 1.0)) < 1e-12

    shape_param = (n - 1) / 2.0
    first_coordinate_N = (directions_ND[:, 0] + 1.0) / 2.0
    statistic = scipy.stats.kstest(first_coordinate_N, "beta", args=(shape_param, shape_param)).statistic
    assert statistic < _KS_MAX_D, f"KS statistic {statistic:.4f} against Beta({shape_param}, {shape_param})"


# =============================================================================================
# Rejection-sampler termination (audit M2-15)
# =============================================================================================


@pytest.mark.parametrize(("n", "R"), [(3, 8.0), (20, 4.0), (50, 8.0), (50, 1.0)])
def test_rejection_sampler_terminates_in_high_dimension(n: int, R: float) -> None:
    """``_sample_radial_rejection`` finishes and returns valid radii up to n = 50, R = 8.

    The loop has no iteration cap: it runs until *every* position is filled, with per-proposal
    acceptance ``(u(u+2)/(u_max(u_max+2)))^{(n-2)/2}`` (~1/(n-1)). A tightened acceptance rule,
    or a reference bound the numerator can never reach, would hang the caller rather than
    raising — so termination itself is the assertion. The loose KS bound rules out the
    degenerate escapes (returning the proposal, or a single accepted value broadcast).
    """
    c = 1.0
    n_samples = 256
    manifold = Poincare(dtype=_F64)
    samples_ND = uniform_poincare.sample(jax.random.PRNGKey(23), c, dim=n, radius=R, sample_shape=(n_samples,), dtype=_F64)
    assert samples_ND.shape == (n_samples, n)
    assert bool(jnp.isfinite(samples_ND).all())

    radii_N = np.asarray(jax.vmap(lambda x_D: manifold.dist_0(x_D, c))(samples_ND))
    assert np.all(radii_N <= R + 1e-9), f"max radius {radii_N.max()} exceeds R={R}"
    assert np.all(radii_N > 0.0)
    # Loose distributional sanity: at 256 samples the null KS statistic is ~0.05 and 0.20 is
    # roughly the p = 1e-3 point. (The sharp version of this check is the 8000-sample test above;
    # here the point is termination, so the bound only has to exclude a degenerate output.)
    statistic = scipy.stats.kstest(radii_N, lambda r: _radial_cdf_reference(r, c, R, n)).statistic
    assert statistic < 0.2, f"KS statistic {statistic:.4f}: radii do not follow the target law"


# =============================================================================================
# Small radius in float32
# =============================================================================================


@pytest.mark.parametrize("n", [2, 3])
def test_small_radius_float32_samples_stay_inside_and_follow_the_law(n: int) -> None:
    """√c·R = 1e-3 in float32: every sample lies in B(0, R) and the radii follow p(r) ∝ sinh^{n-1}(√c·r).

    ``u = cosh(√c·r) - 1`` is evaluated as ``2·sinh²(√c·r/2)`` and inverted as ``2·asinh(√(u/2))``. The literal
    ``cosh(√c·R) - 1`` and ``acosh(1 + u)`` round ``1 + u`` in float32, and ``acosh``'s domain clamp at
    ``1 + 10·eps`` returned ``√(20·eps)/√c ≈ 1.5e-3/√c`` for every draw below it: at √c·R = 1e-3 all samples
    landed at 1.54·R (KS statistic 1.0); with the half-angle forms the statistic is 0.011 (n = 2) and 0.012
    (n = 3). Radii are measured in float64 from the float32 samples.
    """
    c = 0.5
    R = float(1e-3 / np.sqrt(c))
    manifold = Poincare(dtype=_F64)
    samples_ND = uniform_poincare.sample(jax.random.PRNGKey(24), c, dim=n, radius=R, sample_shape=(_KS_N,), dtype=jnp.float32)
    radii_N = np.asarray(jax.vmap(lambda x_D: manifold.dist_0(x_D, c))(samples_ND.astype(_F64)))
    assert np.all(radii_N <= R * (1 + 4 * np.finfo(np.float32).eps)), f"max radius {radii_N.max() / R:.4f}·R"
    statistic = scipy.stats.kstest(radii_N, lambda r: _radial_cdf_reference(r, c, R, n)).statistic
    assert statistic < _KS_MAX_D, f"KS statistic {statistic:.4f} against p(r) ∝ sinh^{n - 1}(√c·r)"


# =============================================================================================
# Rejection sampler outside its float range (n >= 3)
# =============================================================================================


@pytest.mark.parametrize("scaled_R", [0.0, 1e-30])
def test_rejection_sampler_terminates_below_its_float32_range(scaled_R: float) -> None:
    """√c·R = 0 and 1e-30 in float32 (n = 3): ``sample`` terminates with finite points in B(0, R).

    The rejection loop has no iteration cap and accepts nothing where ``u_max = 2·sinh²(√c·R/2)`` flushes to 0
    (√c·R < 2.2e-19 on XLA:CPU); the flat limit takes over there. As in
    ``test_rejection_sampler_terminates_in_high_dimension``, termination is the assertion.
    """
    c = 0.5
    R = float(scaled_R / np.sqrt(c))
    samples_ND = uniform_poincare.sample(jax.random.PRNGKey(25), c, dim=3, radius=R, sample_shape=(64,), dtype=jnp.float32)
    assert samples_ND.shape == (64, 3)
    assert bool(jnp.isfinite(samples_ND).all())

    manifold = Poincare(dtype=_F64)
    radii_N = np.asarray(jax.vmap(lambda x_D: manifold.dist_0(x_D, c))(samples_ND.astype(_F64)))
    assert np.all(radii_N <= R * (1 + 4 * np.finfo(np.float32).eps)), f"max radius {radii_N.max()} exceeds R = {R}"
    if R > 0.0:
        assert np.all(radii_N > 0.0), "a sample collapsed onto the center"


@pytest.mark.parametrize("scaled_R", [0.0, 1e-30])
def test_rejection_sampler_radii_below_its_float32_range(scaled_R: float) -> None:
    """The radii behind those points lie in [0, R] and follow p(r) ∝ sinh²(√c·r) (float32, n = 3).

    Below the loop's range ``_sample_radial`` inverts the flat limit ``R·V^{1/n}`` from ``V ~ U(0, 1]``. The KS
    statistic is 0.0082 in each case with R > 0; a flat law with exponent n in place of n - 1 would give 0.15.
    """
    c, n = 0.5, 3
    R = float(np.float32(scaled_R / np.sqrt(c)))  # the float32 radius the sampler works with
    radii_N = np.asarray(_sample_radial(jax.random.PRNGKey(26), c, n, R, (_KS_N,), jnp.float32), np.float64)
    assert np.all(np.isfinite(radii_N))
    assert np.all((radii_N >= 0.0) & (radii_N <= R)), f"radii in [{radii_N.min()}, {radii_N.max()}], R = {R}"
    if R > 0.0:
        statistic = scipy.stats.kstest(radii_N, lambda r: _radial_cdf_reference(r, c, R, n)).statistic
        assert statistic < _KS_MAX_D, f"KS statistic {statistic:.4f} against p(r) ∝ sinh²(√c·r)"


@pytest.mark.parametrize(
    ("n", "dtype", "below", "above"),
    [
        (3, jnp.float32, 44.0, 46.0),
        (7, jnp.float32, 44.0, 46.0),
        (3, jnp.float64, 350.0, 360.0),
        (2, jnp.float32, 89.0, 90.0),
        (2, jnp.float64, 705.0, 712.0),
    ],
)
def test_sampler_is_nan_where_its_arithmetic_overflows(n: int, dtype, below: float, above: float) -> None:
    """Past √c·R = 45.05 (float32) / 355.6 (float64) for n ≥ 3, and past 89.42 / 710.5 for n = 2, every point
    is NaN; below it none is.

    For n ≥ 3 ``u_max·(u_max + 2)`` overflows there and the rejection sampler can no longer run. Before, it
    sampled radii from an exponential tail instead, and ``expmap_0`` capped every point at the chart edge without
    a signal. For n = 2 ``u_max`` itself overflows. A NaN ``c`` gives NaN points as well.
    """
    key = jax.random.PRNGKey(41)
    ok_ND = uniform_poincare.sample(key, 1.0, dim=n, radius=below, sample_shape=(64,), dtype=dtype)
    assert not bool(jnp.isnan(ok_ND).any()), f"NaN below the range at n = {n}"
    bad_ND = uniform_poincare.sample(key, 1.0, dim=n, radius=above, sample_shape=(64,), dtype=dtype)
    assert bool(jnp.isnan(bad_ND).all()), f"finite points past the range at n = {n}"
    nan_c_ND = uniform_poincare.sample(key, jnp.nan, dim=n, radius=1.0, sample_shape=(4,), dtype=dtype)
    assert bool(jnp.isnan(nan_c_ND).all())


# =============================================================================================
# n = 1, large n, large (n-1)·√c·R and negative R (audit B14)
# =============================================================================================


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("R", [3.0, 50.0])
def test_n1_radius_is_uniform_on_0_R(R: float, dtype) -> None:
    """For n = 1 the radial law p(r) ∝ sinh⁰(√c·r) = 1 is uniform on [0, R].

    n = 1 used to fall into the rejection sampler, whose acceptance exponent (n-2)/2 = -1/2 accepts every
    proposal: u = cosh(√c·r) - 1 came out uniform instead of r (mean radius 2.23 at R = 3 against 1.5).
    """
    c = 1.0
    radii_N = np.asarray(_sample_radial(jax.random.PRNGKey(30), c, 1, R, (_KS_N,), dtype), np.float64)
    assert np.all((radii_N >= 0.0) & (radii_N <= R)), f"radii in [{radii_N.min()}, {radii_N.max()}]"
    statistic = scipy.stats.kstest(radii_N, scipy.stats.uniform(loc=0.0, scale=R).cdf).statistic
    assert statistic < _KS_MAX_D, f"KS statistic {statistic:.4f} against U(0, R)"


def test_n1_sample_is_uniform_in_geodesic_distance() -> None:
    """``sample`` for n = 1: the geodesic distance to the center is U(0, R), with both signs equally likely."""
    c, R = 0.5, 3.0
    manifold = Poincare(dtype=_F64)
    samples_N1 = uniform_poincare.sample(jax.random.PRNGKey(31), c, dim=1, radius=R, sample_shape=(_KS_N,), dtype=_F64)
    radii_N = np.asarray(jax.vmap(lambda x_D: manifold.dist_0(x_D, c))(samples_N1))
    statistic = scipy.stats.kstest(radii_N, scipy.stats.uniform(loc=0.0, scale=R).cdf).statistic
    assert statistic < _KS_MAX_D, f"KS statistic {statistic:.4f} against U(0, R)"
    assert abs(float(np.mean(np.sign(np.asarray(samples_N1[:, 0]))))) < 0.05


@pytest.mark.parametrize(("n", "R"), [(72, 1.0), (90, 1.0), (72, 2.0)])
def test_volume_float32_tracks_float64_where_the_sphere_area_factor_overflows(n: int, R: float) -> None:
    """``volume`` in float32 matches float64 for n ≥ 71, where Γ(n/2) passes the float32 maximum.

    The sphere area ``2π^{n/2}/exp(lgamma(n/2))`` divided by an overflowed Γ(n/2) and returned 0 from n = 71
    on (n = 72: Γ(36) ≈ 1.0e40), although the volume itself is a normal float32 number. ``volume`` is now
    ``exp(_log_volume)``, whose float32 error grows like ``eps·|log volume|``.
    """
    v32 = float(uniform_poincare.volume(1.0, dim=n, radius=R, dtype=jnp.float32))
    v64 = float(uniform_poincare.volume(1.0, dim=n, radius=R, dtype=_F64))
    assert np.finfo(np.float32).tiny < v64 < np.finfo(np.float32).max, "case is outside float32's normal range"
    np.testing.assert_allclose(v32, v64, rtol=2e-5)


# log ∫_0^X sinh^{n-1}(x) dx at X = √c·R, from mpmath (exact binomial series at 3000 digits where it converges,
# else the exponential-shift integral; the two agree to 2.3e-12 where both exist). This scipy snippet reproduces
# every value to within 4e-12 (adaptive QUADPACK on the shift x = X - u/k, k = n - 1, normalized by its peak):
#
#     k = n - 1
#     log_g0 = k * np.log(-np.expm1(-2.0 * X))
#     g = lambda u: np.exp(-u + k * np.log(-np.expm1(-2.0 * (X - u / k))) - log_g0)
#     integral = scipy.integrate.quad(g, 0.0, k * X, limit=1000, epsabs=0.0, epsrel=1e-13)[0]
#     value = k * (X - np.log(2.0)) - np.log(k) + log_g0 + np.log(integral)
_LOG_RADIAL_INTEGRAL = {
    (256, 10.0): 2367.706204882306451035072,
    (64, 30.0): 1842.188592898331912818819,
    (1024, 0.01): -4722.608725549334129287514,
    (4096, 0.001): -28302.48270671066842474365,
    (5, 3.0): 7.82153900152623405745362,
}


@pytest.mark.parametrize(("n", "scaled_R"), list(_LOG_RADIAL_INTEGRAL))
def test_log_volume_matches_the_mpmath_reference_where_the_integrand_concentrates(n: int, scaled_R: float) -> None:
    """``_log_volume`` matches an mpmath reference where sinh^{n-1}(√c·r) is a spike at the boundary.

    64-point Gauss-Legendre on [0, R] cannot resolve an integrand that falls by e^{-40} within a fraction of
    the interval: the float64 log-volume was 1.29e-2 low at n = 256, √c·R = 10, 1.55e-3 at n = 64, √c·R = 30,
    and in high dimension also at small radius, where sinh^{n-1} is a polynomial of degree n - 1 past the rule's
    exact degree 127 (1.2e-6 at n = 1024, √c·R = 0.01; 0.12 at n = 4096, √c·R = 0.001). The quadrature now runs
    on the exponential shift r = R - u/((n-1)·√c) over the part of u ∈ [0, (n-1)·√c·R] where the integrand is
    above e^{-40} of its peak. The n = 5 row stays on the old rule and pins it. float32 is held to float64.
    """
    c = 0.5
    R = scaled_R / np.sqrt(c)
    log_omega = np.log(2.0) + 0.5 * n * np.log(np.pi) - math.lgamma(0.5 * n)
    # Vol = ω_{n-1}/c^{(n-1)/2} · ∫_0^R sinh^{n-1}(√c·r) dr = ω_{n-1} · c^{-n/2} · ∫_0^{√c·R} sinh^{n-1}(x) dx
    expected = log_omega - 0.5 * n * np.log(c) + _LOG_RADIAL_INTEGRAL[(n, scaled_R)]
    got64 = float(uniform_poincare._log_volume(c, n, R, _F64))
    got32 = float(uniform_poincare._log_volume(c, n, R, jnp.float32))
    assert got64 == pytest.approx(expected, rel=1e-13, abs=1e-9)
    assert got32 == pytest.approx(got64, rel=2e-6)


def test_negative_radius_is_rejected() -> None:
    """A geodesic ball has R ≥ 0; ``volume``, ``sample`` and ``log_prob`` used to accept R < 0 (volume -5.1 at R = -1)."""
    x_D = jnp.zeros(3, dtype=_F64)
    with pytest.raises(ValueError, match="R must be"):
        uniform_poincare.volume(1.0, dim=3, radius=-1.0)
    with pytest.raises(ValueError, match="R must be"):
        uniform_poincare.sample(jax.random.PRNGKey(0), 1.0, dim=3, radius=-1.0)
    with pytest.raises(ValueError, match="R must be"):
        uniform_poincare.log_prob(x_D, 1.0, radius=jnp.asarray(-0.5, dtype=_F64))
    # R = 0 stays valid (the radius-zero ball), and a traced R is not inspected.
    assert float(uniform_poincare.volume(1.0, dim=3, radius=0.0)) == 0.0
    assert jax.jit(lambda R: uniform_poincare.log_prob(x_D, 1.0, radius=R))(jnp.asarray(1.0, dtype=_F64)).shape == ()


@pytest.mark.parametrize("dim", [0, -1, 2.0, 2.5, True])
def test_dim_must_be_a_positive_integer(dim) -> None:
    """``sample`` and ``volume`` raise ``ValueError`` for a ``dim`` that is not a positive int.

    They used to fail deep inside JAX with a shape, reduction or MLIR error, and ``dim=True``
    sampled a 1-dimensional ball. ``log_prob`` on width-0 points raised ``ZeroDivisionError``.
    """
    with pytest.raises(ValueError, match="dim must be a positive integer"):
        uniform_poincare.sample(jax.random.PRNGKey(0), 1.0, dim=dim, radius=1.0)
    with pytest.raises(ValueError, match="dim must be a positive integer"):
        uniform_poincare.volume(1.0, dim=dim, radius=1.0)


def test_log_prob_rejects_zero_width_points() -> None:
    with pytest.raises(ValueError, match="dim must be a positive integer"):
        uniform_poincare.log_prob(jnp.zeros((3, 0)), 1.0, radius=1.0)
    # A NumPy integer and a 0-d integer array are valid dims.
    for dim in (np.int64(2), np.array(2), jnp.array(2)):
        assert uniform_poincare.sample(jax.random.PRNGKey(0), 1.0, dim=dim, radius=1.0).shape == (2,)


def test_c_dim_and_radius_are_required():
    """2.0 signature: ``sample(key, c, *, dim, radius, ...)``, ``log_prob(x, c, *, radius, ...)``,
    ``volume(c, *, dim, radius, ...)``; the 1.x names ``n`` and ``R`` are gone."""
    key = jax.random.PRNGKey(0)
    x_D = jnp.zeros(3)
    with pytest.raises(TypeError):
        uniform_poincare.sample(key, dim=3, radius=1.0)
    with pytest.raises(TypeError):
        uniform_poincare.sample(key, 1.0, radius=1.0)
    with pytest.raises(TypeError):
        uniform_poincare.sample(key, 1.0, dim=3)
    with pytest.raises(TypeError):
        uniform_poincare.sample(key, 3, 1.0, 1.0)
    with pytest.raises(TypeError):
        uniform_poincare.log_prob(x_D, 1.0)
    with pytest.raises(TypeError):
        uniform_poincare.log_prob(x_D, radius=1.0)
    with pytest.raises(TypeError):
        uniform_poincare.volume(1.0, dim=3)
    with pytest.raises(TypeError):
        uniform_poincare.volume(1.0, n=3, R=1.0)
