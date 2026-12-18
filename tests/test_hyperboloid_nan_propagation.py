"""NaN in gives NaN out on the hyperboloid's polar frame and ``logmap_0`` (B8).

``_polar_frame`` and ``_logmap_0`` keep their out-of-range guards (one overflowed time coordinate
gives an infinite distance; an infinite spatial entry gives an infinite tangent entry), but those
guards used to test ``~isfinite``, which also caught NaN and turned it into a plausible value:
``dist([nan, 0, 0], o) = inf`` and ``logmap_0(y, c = nan) = [0, y_s]``. They now test ``isinf``.

Dimension key: A ambient dimension (D + 1)
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Hyperboloid, ProperVelocity

_DTYPES = [jnp.float32, jnp.float64]
_IDS = ["f32", "f64"]


@pytest.mark.parametrize("dtype", _DTYPES, ids=_IDS)
def test_dist_of_a_nan_point_is_nan(dtype) -> None:
    manifold = Hyperboloid(dtype=dtype)
    origin_A = jnp.asarray([1.0, 0.0, 0.0], dtype=dtype)
    y_A = manifold.expmap_0(jnp.asarray([0.0, 0.3, -0.4], dtype=dtype), 1.0)
    for bad_A in (jnp.asarray([jnp.nan, 0.0, 0.0], dtype=dtype), jnp.asarray([1.0, jnp.nan, 0.0], dtype=dtype)):
        for x_A, z_A in ((bad_A, origin_A), (origin_A, bad_A), (bad_A, y_A)):
            assert np.isnan(float(manifold.dist(x_A, z_A, 1.0))), f"dist({x_A}, {z_A}) is not NaN"
    assert np.isnan(float(manifold.dist(y_A, y_A, jnp.nan)))


@pytest.mark.parametrize("dtype", _DTYPES, ids=_IDS)
def test_dist_keeps_inf_for_one_overflowed_point_and_is_nan_for_two(dtype) -> None:
    """One infinite time coordinate is an infinitely far point (inf); two leave the gap unknown (NaN, was inf)."""
    manifold = Hyperboloid(dtype=dtype)
    y_A = manifold.expmap_0(jnp.asarray([0.0, 0.3, -0.4], dtype=dtype), 1.0)
    far_A = jnp.asarray([jnp.inf, 2.0, 1.0], dtype=dtype)
    assert float(manifold.dist(far_A, y_A, 1.0)) == np.inf
    assert float(manifold.dist(y_A, far_A, 1.0)) == np.inf
    assert np.isnan(float(manifold.dist(far_A, far_A, 1.0)))


@pytest.mark.parametrize("dtype", _DTYPES, ids=_IDS)
def test_logmap_0_with_a_nan_curvature_or_entry_is_nan(dtype) -> None:
    manifold = Hyperboloid(dtype=dtype)
    y_A = manifold.expmap_0(jnp.asarray([0.0, 0.3, -0.4], dtype=dtype), 1.0)
    v_A = manifold.logmap_0(y_A, jnp.nan)
    assert np.all(np.isnan(np.asarray(v_A[1:]))), f"logmap_0(y, c=nan) = {v_A}"
    v_A = manifold.logmap_0(y_A.at[1].set(jnp.nan), 1.0)
    assert np.all(np.isnan(np.asarray(v_A[1:])))
    # The infinite-point convention is unchanged: inf entries stay ±inf, finite ones finite.
    v_A = manifold.logmap_0(jnp.asarray([jnp.inf, jnp.inf, 0.3], dtype=dtype), 1.0)
    assert v_A[1] == jnp.inf and np.isfinite(float(v_A[2])) and v_A[0] == 0.0


@pytest.mark.parametrize("dtype", _DTYPES, ids=_IDS)
def test_proper_velocity_logmap_0_and_dist_propagate_nan(dtype) -> None:
    """A regression guard, not a B8 test: PV has its own ``_dist`` and ``_logmap_0``, which never had the
    ``~isfinite`` guards, and propagated NaN already before the fix."""
    manifold = ProperVelocity(dtype=dtype)
    y_D = jnp.asarray([0.3, -0.4], dtype=dtype)
    assert np.isnan(float(manifold.dist(jnp.asarray([jnp.nan, 0.0], dtype=dtype), y_D, 1.0)))
    assert np.all(np.isnan(np.asarray(manifold.logmap_0(y_D, jnp.nan))))


@pytest.mark.parametrize("dtype", _DTYPES, ids=_IDS)
def test_gyro_difference_with_overflowed_time_is_nonfinite(dtype) -> None:
    """An overflowed time coordinate (x_0 = +inf) must stay non-finite in ``gyro_difference``,
    including when either point's spatial part lies inside ``_NEAR_ORIGIN``."""
    manifold = Hyperboloid(dtype=dtype)
    origin_A = manifold.origin(1.0, dim=3)
    near_A = manifold.expmap_0(jnp.asarray([0.0, 0.03, -0.04], dtype=dtype), 1.0)
    far_A = manifold.expmap_0(jnp.asarray([0.0, 1.5, -1.2], dtype=dtype), 1.0)

    for xs in ([0.0, 0.0], [0.03, -0.04], [1.5, -1.2]):
        inf_A = jnp.asarray([jnp.inf, *xs], dtype=dtype)
        for other_A in (origin_A, near_A, far_A):
            res_xy = manifold.gyro_difference(inf_A, other_A, 1.0)
            res_yx = manifold.gyro_difference(other_A, inf_A, 1.0)
            assert not bool(jnp.all(jnp.isfinite(res_xy))), f"gyro_difference({inf_A}, {other_A}) = {res_xy}"
            assert not bool(jnp.all(jnp.isfinite(res_yx))), f"gyro_difference({other_A}, {inf_A}) = {res_yx}"


@pytest.mark.parametrize("length", [2e19, 1e30])
def test_expmap_0_past_the_float32_norm_ceiling_has_an_infinite_time_coordinate(length: float) -> None:
    """``expmap_0`` of a tangent vector whose float32 sum of squares overflows (``‖v_s‖ > 1.84e19``).

    8398d6b took the closed form's root from ``√⟨v, v⟩_L = inf``, so ``sinh(clipped)/inf = 0`` and the result was the
    origin, finite and wrong. The root now comes from the two-pass norm, as in ``logmap_0``: the spatial part is the
    clipped ``sinh`` along ``v̂`` and the time coordinate is ``inf``."""
    manifold = Hyperboloid(dtype=jnp.float32)
    y_A = np.asarray(manifold.expmap_0(jnp.zeros(4, dtype=jnp.float32).at[1].set(length), 1.0))
    assert y_A[0] == np.inf, y_A
    assert y_A[1] > 0.0 and np.all(y_A[2:] == 0.0), y_A


@pytest.mark.parametrize("dtype", _DTYPES, ids=_IDS)
def test_a_lower_sheet_point_away_from_the_origin_gives_nan_in_the_polar_frame(dtype) -> None:
    """A lower-sheet point (``x₀ < 0``) at scaled radius 3 through ``logmap``, ``ptransp`` and ``gyro_difference``.

    The polar frame takes the root of ``u = x₀ + r``, which is negative there, so every output is NaN. 8398d6b floored
    ``u`` at ``MIN_NORM`` and returned a finite, wrong ``logmap`` and ``ptransp``."""
    manifold = Hyperboloid(dtype=dtype)
    x_A = manifold.proj(jnp.asarray([0.0, 3.0, 0.0, 0.0], dtype=dtype), 1.0)
    x_low_A = x_A.at[0].set(-x_A[0])
    y_A = manifold.proj(jnp.asarray([0.0, 0.8, 1.2, -0.4], dtype=dtype), 1.0)
    v_A = jnp.asarray([0.0, 0.1, 0.2, 0.3], dtype=dtype)
    for name, out in (
        ("logmap", manifold.logmap(y_A, x_low_A, 1.0)),
        ("ptransp", manifold.ptransp(v_A, x_low_A, y_A, 1.0)),
        ("gyro_difference", manifold.gyro_difference(x_low_A, y_A, 1.0)),
    ):
        assert np.all(np.isnan(np.asarray(out))), (name, out)
