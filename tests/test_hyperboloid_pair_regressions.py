"""Regressions of the hyperboloid pair distance: a coincident pair under ``jit(vmap(value_and_grad))`` on a GPU.

Dimension key: N pairs, D spatial dim, A ambient dim (D + 1)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Hyperboloid, ProperVelocity
from hyperbolix.manifolds import hyperboloid as hyp_impl
from hyperbolix.nn import hyperboloid_core

D = 16


def _coincident_points_NA(dtype, c: float) -> jnp.ndarray:
    """(N, A) on-sheet points: scaled radii 0 to 14 in random directions, coordinate axes, the origin. N = 65,536: XLA:GPU
    fused the failing program differently below about 55,000 pairs (2,000 to 50,000 clean, 60,000 and 65,536 not)."""
    gen = np.random.default_rng(17)
    n = 65536
    u_ND = gen.normal(size=(n, D))
    u_ND /= np.linalg.norm(u_ND, axis=1, keepdims=True)
    u_ND[: n // 8] = np.eye(D)[gen.integers(0, D, n // 8)]
    s_ND = (np.sinh(gen.uniform(0.0, 14.0, (n, 1))) / np.sqrt(c)) * u_ND
    s_ND[n // 4 : n // 2] *= 0.2 / np.sinh(14.0)  # near the origin
    s_ND[:4] = 0.0
    man = Hyperboloid(dtype=dtype)
    lift = jax.jit(jax.vmap(lambda s: man.proj(jnp.concatenate([jnp.zeros(1, dtype), s]), c)))
    return lift(jnp.asarray(s_ND, dtype))


def _pv_dist(x_A, y_A, c):
    return ProperVelocity(dtype=x_A.dtype).dist(x_A[1:], y_A[1:], c)


_COINCIDENT_FNS = {
    "dist": hyp_impl._dist_stable,
    "dist (smoothened)": hyp_impl._dist_stable_smoothened,
    "sqdist": hyp_impl._dist_squared,
    "lorentzian_sqdist": hyp_impl._sqdist,
    "PV dist": _pv_dist,
    "lorentz_sqdist_polar": lambda x, y, c: hyperboloid_core._lorentz_sqdist_polar(x, y, c),
}


@pytest.mark.parametrize("name", list(_COINCIDENT_FNS))
@pytest.mark.parametrize("c", [1.0, 0.1])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_coincident_pairs_are_exact_under_jit_vmap_value_and_grad(name: str, c: float, dtype, on_gpu: bool) -> None:
    """``f(x, x)`` with ``x`` passed as two separate arrays, under ``jit(vmap(value_and_grad))`` in both argument
    orders: the value is exactly 0 (the smoothed distance: one value for every pair, its floor ``2·asinh(10·eps)/√c``
    to 2 ulp) and the gradient in both points exactly 0.

    On an A100, 2733a1c returned ``dist(x, x)`` up to 8.8e-7 with a gradient up to 0.5 in 28 % to 56 % of float32
    pairs. XLA fused the backward program so that one operand's ``1/sqrt`` was computed in the pair kernel (lowered to
    ``rsqrt``) and the other's from a root stored by another kernel (an approximate division of an approximate
    ``sqrt``); the two time-coordinate terms of the radial gap then differed by an ulp. XLA:CPU computes both as IEEE
    ``sqrt`` and division, so on CPU this test cannot fail; it shows the defect only on a GPU (``on_gpu``), in every
    process (it does not depend on the fusion autotuner)."""
    f = _COINCIDENT_FNS[name]
    x_NA = _coincident_points_NA(dtype, c)
    y_NA = jnp.asarray(np.asarray(x_NA).copy())  # a separate buffer holding the same bits
    cc = jnp.asarray(c, dtype)
    if name == "lorentz_sqdist_polar":
        prog = jax.jit(jax.value_and_grad(lambda x, y, c: jnp.sum(f(x, y, c)), argnums=(0, 1)))
    else:
        prog = jax.jit(jax.vmap(jax.value_and_grad(f, argnums=(0, 1)), in_axes=(0, 0, None)))
    for a_NA, b_NA in ((x_NA, y_NA), (y_NA, x_NA)):
        value, (g_a, g_b) = prog(a_NA, b_NA, cc)
        value = np.asarray(value)
        bad_N = np.any(np.asarray(g_a) != 0, axis=-1) | np.any(np.asarray(g_b) != 0, axis=-1)
        if name == "dist (smoothened)":
            floor = 2.0 * np.arcsinh(10.0 * float(jnp.finfo(dtype).eps)) / np.sqrt(np.float64(np.asarray(cc)))
            assert np.all(value == value[0]), (on_gpu, np.unique(value))
            assert abs(float(value[0]) - floor) <= 2 * float(np.spacing(np.asarray(floor, dtype))), (on_gpu, value[0], floor)
        else:
            bad_N |= np.atleast_1d(value) != 0
        assert not bad_N.any(), (on_gpu, int(bad_N.sum()), np.flatnonzero(bad_N)[:8])
