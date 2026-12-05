"""Regression tests for the time coordinate of ``Hyperboloid.hcat`` and ``Hyperboloid.log_radius_concat``.

Audit B11: both formed the new time coordinate from the blocks' stored time coordinates,
``sqrt(Σ tᵢ² - (N - 1)/c)`` and ``sqrt(1/c + s²·Σ(tᵢ² - 1/c))``. Near the origin each ``tᵢ²`` is
``1/c`` plus a spatial term below float32 resolution, so the subtraction returns the rounding of the
``tᵢ`` instead of the spatial terms: 64 blocks of four spatial coordinates 1e-4 gave a stored time of
exactly 1.0 for a true ``1 + 1.28e-6`` (about 11 eps). ``hcat`` now rebuilds the time from the
concatenated spatial part, ``sqrt(1/c + ‖x_s‖²)``, as ``proj`` builds it; ``log_radius_concat``'s
``s² ≈ 1/N`` keeps its cancellation error within 2.2 eps (up to 64 blocks), and it keeps the reference spelling.

Dimension key:
    N: number of concatenated blocks
    D: spatial dimension of one block
    A: ambient dimension of one block (D + 1)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Hyperboloid

_OPS = ("hcat", "log_radius_concat")


def _blocks(dtype, spatial_ND: np.ndarray, c: float) -> jnp.ndarray:
    """On-sheet blocks of the given dtype: time from ``proj``, i.e. ``sqrt(1/c + ‖x_s‖²)``."""
    manifold = Hyperboloid(dtype=dtype)
    ambient_NA = np.concatenate([np.zeros((spatial_ND.shape[0], 1)), spatial_ND], axis=1)
    return jax.vmap(manifold.proj, in_axes=(0, None))(jnp.asarray(ambient_NA, dtype=dtype), c)


@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("c", [1.0, 0.1])
@pytest.mark.parametrize("spatial_scale", [1e-4, 1e-3])
def test_concat_time_near_origin_matches_float64(op: str, c: float, spatial_scale: float, on_gpu: bool) -> None:
    """Float32 time coordinate against float64 of the same spatial inputs, 64 near-origin blocks.

    The spatial coordinates are float32 values, so both dtypes start from the same point; the
    reference is the float64 op on float64 blocks. Before the fix the ``hcat`` time was 1/√c exactly
    for scale 1e-4 (error 1.28e-6 relative at c = 1, about 11 eps) and off by up to 70 eps at 1e-3
    (``logs/2026-12-03_gemini-audit/1d-gyro-core/probe_b11_old.out``). ``log_radius_concat``'s old
    spelling cancels too, but its ``s² ≈ 1/N`` factor keeps the error within 2.2 eps, so it keeps
    that spelling (rebuilding from the space part cost 1.3x the patch-based ILNN conv forward of
    1.6.0; ``HypConv2DHyperboloidILNN`` now forms the same time formula as a window sum over
    ``t_i^2 - 1/c``); its rows guard it.

    On a GPU the space part of ``log_radius_concat`` is held to 6 eps instead of 2: the A100 gives 3.5e-7 to
    4.1e-7 relative (3.0 to 3.5 eps) in all four cases, the same values as 1.6.0.
    """
    rng = np.random.default_rng(11)
    spatial_ND = (spatial_scale / np.sqrt(c) * rng.choice([-1.0, 1.0], size=(64, 4))).astype(np.float32)
    out32_A = getattr(Hyperboloid(dtype=jnp.float32), op)(_blocks(jnp.float32, spatial_ND.astype(np.float64), c), c)
    out64_A = getattr(Hyperboloid(dtype=jnp.float64), op)(_blocks(jnp.float64, spatial_ND.astype(np.float64), c), c)

    eps = float(np.finfo(np.float32).eps)
    time_rel = abs(float(out32_A[0]) - float(out64_A[0])) / float(out64_A[0])
    assert time_rel <= 2 * eps, f"{op}, c={c}: time relative error {time_rel / eps:.1f} eps"
    space_rtol = 6 * eps if on_gpu and op == "log_radius_concat" else 2 * eps
    np.testing.assert_allclose(np.asarray(out32_A[1:], np.float64), np.asarray(out64_A[1:]), rtol=space_rtol, atol=0)


@pytest.mark.parametrize("op", _OPS)
def test_concat_output_is_on_the_sheet(dtype, op: str) -> None:
    """The output satisfies ``-t² + ‖x_s‖² = -1/c`` to rounding, near the origin and at scaled radius 3."""
    c = 0.5
    manifold = Hyperboloid(dtype=dtype)
    rng = np.random.default_rng(5)
    for scale in (1e-4, 3.0):
        spatial_ND = rng.normal(size=(9, 3)) * scale / np.sqrt(3 * c)
        out_A = np.asarray(getattr(manifold, op)(_blocks(dtype, spatial_ND, c), c), np.float64)
        residual = -(out_A[0] ** 2) + out_A[1:] @ out_A[1:] + 1.0 / c
        eps = float(jnp.finfo(dtype).eps)
        assert abs(residual) <= 8 * eps * out_A[0] ** 2, f"scale {scale}: residual {residual:.3e}"


@pytest.mark.parametrize("op", _OPS)
def test_concat_gradient_matches_central_differences(op: str) -> None:
    """``jax.grad`` of the output's time coordinate in the blocks' spatial parts, against float64 differences.

    The blocks are built from their spatial parts through ``proj`` inside the differentiated
    function, as the conv layers receive them. Checked at the origin (all spatial parts zero), where
    the time coordinate is stationary, and at a generic point.
    """
    c = 1.0
    manifold = Hyperboloid(dtype=jnp.float64)

    def time_of(spatial_flat):
        spatial_ND = spatial_flat.reshape(4, 2)
        ambient_NA = jnp.concatenate([jnp.zeros((4, 1), spatial_flat.dtype), spatial_ND], axis=1)
        blocks_NA = jax.vmap(manifold.proj, in_axes=(0, None))(ambient_NA, c)
        return getattr(manifold, op)(blocks_NA, c)[0]

    rng = np.random.default_rng(2)
    for z in (np.zeros(8), rng.normal(size=8) * 0.5):
        grad = np.asarray(jax.grad(time_of)(jnp.asarray(z)))
        h = 1e-6
        fd = np.array(
            [(float(time_of(jnp.asarray(z + h * e))) - float(time_of(jnp.asarray(z - h * e)))) / (2 * h) for e in np.eye(8)]
        )
        np.testing.assert_allclose(grad, fd, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
def test_concat_keeps_a_non_finite_time_coordinate_loud(dtype, op: str, bad: float) -> None:
    """A block whose time coordinate is ``inf`` or NaN makes the output non-finite.

    The time coordinate is rebuilt from the space part, which would turn a diverged block (its time
    overflowed, its space part finite) into a finite, plausible point. CLAUDE.md asks for the
    opposite: an already non-finite input stays loud (``nn_layers/test_hyperboloid_conv_ilnn.py``
    pins the same through the ILNN conv). Finite inputs stay finite.
    """
    c = 0.7
    manifold = Hyperboloid(dtype=dtype)
    blocks_NA = _blocks(dtype, np.random.default_rng(4).normal(size=(9, 3)) * 0.3, c)
    assert bool(jnp.all(jnp.isfinite(getattr(manifold, op)(blocks_NA, c))))
    out_A = getattr(manifold, op)(blocks_NA.at[4, 0].set(bad), c)
    assert not bool(jnp.isfinite(out_A[0])), f"{op}: time coordinate {out_A[0]} for a non-finite input time"


def test_hcat_curvature_gradient() -> None:
    """``d/dc`` of ``hcat``'s time coordinate, float64: with fixed inputs and with inputs built at the same ``c``.

    With the input points held fixed the partial is ``-1/(2c²·t)`` (``t = sqrt(1/c + ‖y_s‖²)``), where
    the papers' spelling ``sqrt(Σ tᵢ² - (N - 1)/c)`` gave ``(N - 1)/(2c²·t)``. With the blocks built by
    ``proj`` at the same ``c`` inside the differentiated function, the total derivative is checked
    against central differences, at the origin and at a generic point (the two spellings agree there).
    """
    c = 0.6
    manifold = Hyperboloid(dtype=jnp.float64)
    rng = np.random.default_rng(5)
    for spatial_ND in (np.zeros((9, 3)), rng.normal(size=(9, 3)) * 0.4):
        blocks_NA = _blocks(jnp.float64, spatial_ND, c)
        t = float(manifold.hcat(blocks_NA, c)[0])
        partial = float(jax.grad(lambda c_, blocks_NA=blocks_NA: manifold.hcat(blocks_NA, c_)[0])(c))
        np.testing.assert_allclose(partial, -1.0 / (2 * c**2 * t), rtol=1e-12)

        def time_of(c_, spatial_ND=spatial_ND):
            ambient_NA = jnp.concatenate([jnp.zeros((9, 1)), jnp.asarray(spatial_ND)], axis=1)
            return manifold.hcat(jax.vmap(manifold.proj, in_axes=(0, None))(ambient_NA, c_), c_)[0]

        h = 1e-6
        fd = (float(time_of(c + h)) - float(time_of(c - h))) / (2 * h)
        np.testing.assert_allclose(float(jax.grad(time_of)(c)), fd, rtol=1e-7, atol=1e-9)
