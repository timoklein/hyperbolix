"""Ball points past the projection cap: read at their own radius, not floored.

A point that was never projected (a stored point while a learnable ``c`` rises, or a point mapped into Klein)
can lie past ``proj``'s cap but inside the ball. The ball models and the isometry maps used to floor the
boundary gap ``1 - c‖x‖²`` at half its value on the cap, which read such a point at a fixed radius with a
zeroed radial gradient. Without the floor the point is read at its own radius, up to the rounding of its
gap, and a point on the boundary gives an infinite distance.

Oracle: the closed form evaluated with ``decimal`` at 50 digits from the stored coordinates, so the only
error left is the library's rounding of the gap.
"""

from decimal import Decimal, getcontext

import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import Klein, Poincare, Stereographic
from hyperbolix.manifolds import isometry_mappings as iso

getcontext().prec = 50

CURVATURES = [0.3, 1.0, 4.0]
# Scaled radius of the test point and the tolerance on a distance there. Each radius lies past the cap
# (Poincaré 12.65 / 27.73, Klein 6.32 / 13.86) and below the radius at which the stored point rounds onto the
# boundary; the half floor read the Poincaré points at 13.35 / 28.4 and the Klein points at 6.67 / 14.2.
POINCARE_CASES = [(jnp.float32, 14.5, 0.25), (jnp.float64, 30.0, 1e-2)]
KLEIN_CASES = [(jnp.float32, 7.0, 0.1), (jnp.float64, 15.0, 1e-2)]


def _point(dtype, c: float, unit_radius: float) -> jnp.ndarray:
    """A stored point at ``√c‖x‖ = unit_radius`` in a fixed direction."""
    return jnp.asarray(np.array([0.6, -0.8, 0.0]) * unit_radius / np.sqrt(c), dtype)


def _z(x: jnp.ndarray, c: float) -> Decimal:
    """``√c‖x‖`` of the stored coordinates, in decimal."""
    return (Decimal(c) * sum(Decimal(float(v)) ** 2 for v in np.asarray(x))).sqrt()


def _artanh_over_sqrt_c(z: Decimal, c: float) -> float:
    return float(((1 + z) / (1 - z)).ln() / 2 / Decimal(c).sqrt())


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize(("dtype", "a", "tol"), POINCARE_CASES)
def test_poincare_distance_of_a_point_past_the_cap(dtype, a, tol, c):
    """``Poincare.dist``/``sqdist`` to the origin and ``Stereographic.dist`` at ``c > 0``: ``2·artanh(√c‖x‖)/√c``."""
    x = _point(dtype, c, np.tanh(a / 2))
    expected = 2.0 * _artanh_over_sqrt_c(_z(x, c), c)
    origin = jnp.zeros(3, dtype)
    for manifold in (Poincare(dtype=dtype), Stereographic(dtype=dtype)):
        assert float(manifold.dist(x, origin, c)) == pytest.approx(expected, abs=tol / np.sqrt(c))
        assert float(manifold.sqdist(origin, x, c)) == pytest.approx(expected**2, abs=2 * expected * tol / np.sqrt(c))


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize(("dtype", "a", "tol"), POINCARE_CASES)
def test_poincare_busemann_and_maps_of_a_point_past_the_cap(dtype, a, tol, c):
    """``busemann``, ``poincare_to_hyperboloid``, ``poincare_to_pv``: the closed forms at the stored point."""
    x = _point(dtype, c, np.tanh(a / 2))
    x_dec = [Decimal(float(v)) for v in np.asarray(x)]
    sq = sum(v * v for v in x_dec)
    gap = 1 - Decimal(c) * sq
    rel = tol / 2  # a distance error δ is a relative error of about 2δ·√c in the gap; checked loosely
    omega = np.array([0.0, 0.0, 1.0])
    num = sum((Decimal(o) - Decimal(c).sqrt() * v) ** 2 for o, v in zip(omega, x_dec, strict=True))
    busemann = float((num / gap).ln() / Decimal(c).sqrt())
    got = float(Poincare(dtype=dtype).busemann(x, jnp.asarray(omega, dtype), c))
    assert got == pytest.approx(busemann, abs=tol / np.sqrt(c))
    time = float((1 + Decimal(c) * sq) / (gap * Decimal(c).sqrt()))
    assert float(iso.poincare_to_hyperboloid(x, c)[0]) == pytest.approx(time, rel=rel * 8)
    pv_norm = float(2 * sq.sqrt() / gap)
    assert float(jnp.linalg.norm(iso.poincare_to_pv(x, c).astype(jnp.float64))) == pytest.approx(pv_norm, rel=rel * 8)


@pytest.mark.parametrize("c", CURVATURES)
@pytest.mark.parametrize(("dtype", "a", "tol"), KLEIN_CASES)
def test_klein_distance_and_maps_of_a_point_past_the_cap(dtype, a, tol, c):
    """A Klein point past the cap (as the maps into Klein produce): ``dist``, ``logmap_0`` and ``klein_to_pv``."""
    k = _point(dtype, c, np.tanh(a))
    expected = _artanh_over_sqrt_c(_z(k, c), c)
    m = Klein(dtype=dtype)
    origin = jnp.zeros(3, dtype)
    assert float(m.dist(k, origin, c)) == pytest.approx(expected, abs=tol / np.sqrt(c))
    assert float(m.dist_0(k, c)) == pytest.approx(expected, abs=tol / np.sqrt(c))
    # The Klein metric at the origin is I, so ‖log_0(k)‖ is the distance.
    assert float(jnp.linalg.norm(m.logmap_0(k, c).astype(jnp.float64))) == pytest.approx(expected, abs=tol / np.sqrt(c))
    # ‖klein_to_pv(k)‖ = sinh(√c·d)/√c
    pv_norm = float(np.sinh(np.sqrt(c) * expected) / np.sqrt(c))
    got = float(jnp.linalg.norm(iso.klein_to_pv(k, c).astype(jnp.float64)))
    assert got == pytest.approx(pv_norm, rel=4 * tol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_point_on_the_boundary_is_infinitely_far(dtype):
    """A point whose gap is exactly 0 gives an infinite distance in both balls, not a finite one at a fixed radius."""
    on = jnp.array([0.0, 1.0], dtype)  # c‖x‖² = 1 exactly at c = 1
    y = jnp.array([0.1, 0.2], dtype)
    assert bool(jnp.isinf(Poincare(dtype=dtype).dist(on, y, 1.0)))
    assert bool(jnp.isinf(Klein(dtype=dtype).dist(on, y, 1.0)))
    assert bool(jnp.isinf(Stereographic(dtype=dtype).dist(on, y, 1.0)))
