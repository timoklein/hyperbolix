"""Tests for ProductManifold.

Covers construction, decomposition correctness, distance properties,
exp/log round-trips, origin, JIT/vmap, gradient flow, and edge cases
(single-factor, all-Euclidean).

API note: ProductManifold methods take a positional ``c`` argument that
must be a sequence of per-factor curvatures (length ``n_factors``). A
manifold stores no curvature, so the ``cs`` fixture holds the curvatures of
the parametrized ``product``, and the fixed products carry theirs beside
them.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from hyperbolix import LearnableCurvature
from hyperbolix.manifolds import (
    Euclidean,
    HalfSpace,
    Hyperboloid,
    Klein,
    Manifold,
    Poincare,
    ProductManifold,
    ProperVelocity,
)

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_product_point(product: ProductManifold, rng: np.random.Generator, cs) -> jnp.ndarray:
    """Generate a valid point on the product manifold with per-factor curvatures ``cs``."""
    parts = []
    for m, dim, c in zip(product.factors, product.dims, cs, strict=True):
        if isinstance(m, Euclidean):
            p = rng.normal(0, 1.0, size=(dim,)).astype(np.float64)
        elif isinstance(m, Poincare):
            p = rng.normal(0, 0.3, size=(dim,)).astype(np.float64)
            p = np.array(m.proj(jnp.asarray(p, dtype=m.dtype), c))
        elif isinstance(m, Hyperboloid):
            spatial_dim = dim - 1
            spatial = rng.normal(0, 0.3, size=(spatial_dim,)).astype(np.float64)
            ambient = np.concatenate([[1.5], spatial])
            p = np.array(m.proj(jnp.asarray(ambient, dtype=m.dtype), c))
        elif isinstance(m, ProperVelocity):
            p = rng.normal(0, 1.0, size=(dim,)).astype(np.float64)
        else:
            raise ValueError(f"Unknown manifold type: {type(m)}")
        parts.append(jnp.asarray(p, dtype=product.dtype))
    return jnp.concatenate(parts)


def _make_small_tangent(
    product: ProductManifold,
    x: jnp.ndarray,
    rng: np.random.Generator,
    cs,
    scale: float = 0.1,
) -> jnp.ndarray:
    """Generate a small tangent vector at x on the product manifold."""
    raw = jnp.asarray(rng.normal(0, scale, size=(product.total_dim,)), dtype=product.dtype)
    return product.tangent_proj(raw, x, cs)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

PRODUCT_CONFIGS = [
    pytest.param(
        [(Poincare, 3, 1.0), (Hyperboloid, 3, 1.0)],
        id="P3xH2",
    ),
    pytest.param(
        [(Poincare, 2, 0.5), (Euclidean, 3, 0.0), (Hyperboloid, 4, 1.5)],
        id="P2xE3xH3",
    ),
    pytest.param(
        [(ProperVelocity, 3, 0.8), (Poincare, 2, 0.3)],
        id="PV3xP2",
    ),
    pytest.param(
        [(Hyperboloid, 5, 1.0)],
        id="H4_single",
    ),
    pytest.param(
        [(Poincare, 2, 0.5), (Poincare, 3, 1.0)],
        id="P2xP3",
    ),
]


@pytest.fixture(params=[jnp.float32, jnp.float64], ids=["f32", "f64"])
def dtype(request):
    return jnp.dtype(request.param)


@pytest.fixture
def tolerance(dtype):
    if dtype == jnp.float32:
        return 5e-3, 5e-3
    return 1e-6, 1e-6


@pytest.fixture(params=PRODUCT_CONFIGS)
def product(request, dtype):
    """Create a ProductManifold from the config."""
    config = request.param
    factors = []
    for entry in config:
        manifold_cls, dim, _ = entry
        factors.append((manifold_cls(dtype=dtype), dim))
    return ProductManifold(*factors, dtype=dtype)


@pytest.fixture
def cs(request):
    """Per-factor curvatures of the ``product`` fixture's config — the static ``cs`` arg."""
    return tuple(c for _, _, c in request.node.callspec.params["product"])


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def two_points(product, rng, cs):
    """Two valid points on the product manifold."""
    x = _make_product_point(product, rng, cs)
    y = _make_product_point(product, rng, cs)
    return x, y


# ===========================================================================
# 1. Construction tests
# ===========================================================================


class TestConstruction:
    def test_basic_creation(self):
        p = ProductManifold((Hyperboloid(), 5), (Poincare(), 3))
        assert p.total_dim == 8
        assert p.n_factors == 2
        assert p.dims == (5, 3)

    def test_single_factor(self):
        p = ProductManifold((Euclidean(), 4))
        assert p.total_dim == 4
        assert p.n_factors == 1

    def test_many_factors(self):
        factors = [(Hyperboloid(), 3) for i in range(16)]
        p = ProductManifold(*factors)
        assert p.total_dim == 48
        assert p.n_factors == 16

    def test_no_factors_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            ProductManifold()

    def test_invalid_dim_raises(self):
        with pytest.raises(ValueError, match="dim must be >= 1"):
            ProductManifold((Poincare(), 0))

    def test_invalid_manifold_type_raises(self):
        with pytest.raises(TypeError, match="ManifoldBase"):
            ProductManifold(("not_a_manifold", 3))

    @pytest.mark.parametrize(
        ("factor_dtype", "product_dtype"),
        [(jnp.float64, jnp.float32), (jnp.float32, jnp.float64)],
        ids=["f64_in_f32", "f32_in_f64"],
    )
    def test_factor_dtype_mismatch_raises(self, factor_dtype, product_dtype):
        """A factor computes in its own dtype, so a product of another dtype could not return its own.

        Before the check, ``ProductManifold(dtype=float32)`` over float64 factors returned float64
        from every array-valued method under x64.
        """
        with pytest.raises(ValueError, match=r"Factor 1 \(Hyperboloid\) has dtype"):
            ProductManifold((Poincare(dtype=product_dtype), 2), (Hyperboloid(dtype=factor_dtype), 3), dtype=product_dtype)

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, np.float64, "float64"], ids=["jnp32", "jnp64", "np64", "str"])
    def test_matching_factor_dtype_in_any_spelling_is_accepted(self, dtype):
        product = ProductManifold((Poincare(dtype=jnp.dtype(dtype)), 2), (Hyperboloid(dtype=dtype), 3), dtype=dtype)
        out = product.dist(
            product.origin((1.0, 1.0), dim=product.total_dim), product.origin((1.0, 1.0), dim=product.total_dim), (1.0, 1.0)
        )
        assert out.dtype == jnp.dtype(dtype)

    def test_from_signature_builds_factors_at_the_product_dtype(self):
        product = ProductManifold.from_signature((Hyperboloid, 3, 2), (Poincare, 2, 1), dtype=jnp.float64)
        assert all(jnp.dtype(factor.dtype) == jnp.float64 for factor in product.factors)

    def test_no_c_attribute(self):
        """Neither the product nor its factors store a curvature (no ``c``, no ``curvatures``)."""
        p = ProductManifold((Poincare(), 3), (Hyperboloid(), 5))
        assert not hasattr(p, "c")
        assert not hasattr(p, "curvatures")
        assert not any(hasattr(f, "c") for f in p.factors)

    def test_factors_property(self):
        h = Hyperboloid()
        p = Poincare()
        product = ProductManifold((h, 5), (p, 3))
        assert product.factors[0] is h
        assert product.factors[1] is p

    def test_from_signature(self):
        pm = ProductManifold.from_signature(
            (Hyperboloid, 3, 4),
            (Poincare, 2, 3),
            (Euclidean, 5, 1),
        )
        assert pm.n_factors == 8
        assert pm.total_dim == 4 * 3 + 3 * 2 + 5
        assert all(isinstance(f, Hyperboloid) for f in pm.factors[:4])
        assert all(isinstance(f, Poincare) for f in pm.factors[4:7])
        assert isinstance(pm.factors[7], Euclidean)

    def test_from_signature_invalid_tuple_length_raises(self):
        with pytest.raises(ValueError, match="3-tuple"):
            ProductManifold.from_signature((Hyperboloid, 3, 2, 1.0, "extra"))
        # A 1.x signature with a stored curvature is refused, not silently dropped.
        with pytest.raises(ValueError, match="3-tuple"):
            ProductManifold.from_signature((Hyperboloid, 3, 2, 1.0))

    def test_not_nnx_module(self):
        pm = ProductManifold((Hyperboloid(), 5), (Poincare(), 3))
        assert not isinstance(pm, nnx.Module)

    def test_repr(self):
        p = ProductManifold((Hyperboloid(), 5), (Poincare(), 3))
        r = repr(p)
        assert "Hyperboloid" in r
        assert "Poincare" in r
        assert "total_dim=8" in r


# ===========================================================================
# 2. cs validation
# ===========================================================================


FIXED_CS = (0.5, 1.5)  # curvatures of the fixed_product below


class TestCurvatureSequenceValidation:
    """ProductManifold methods require an explicit per-factor curvature sequence.

    Pinned to a single (config, dtype): these are argument-validation and structural-protocol
    checks in ``ProductManifold`` itself. No factor manifold, factor dimension or floating-point
    precision participates in the code path, so the 5x2 fixture grid re-ran identical work.
    """

    @pytest.fixture
    def fixed_product(self) -> ProductManifold:
        return ProductManifold(
            (Poincare(dtype=jnp.float64), 2),
            (Hyperboloid(dtype=jnp.float64), 4),
            dtype=jnp.float64,
        )

    @pytest.mark.parametrize("method", ["dist", "sqdist"])
    def test_scalar_c_raises(self, fixed_product, rng, method):
        x = _make_product_point(fixed_product, rng, FIXED_CS)
        y = _make_product_point(fixed_product, rng, FIXED_CS)
        with pytest.raises(TypeError, match="sequence"):
            getattr(fixed_product, method)(x, y, 0.0)

    @pytest.mark.parametrize("method", ["dist", "sqdist"])
    def test_wrong_length_raises(self, fixed_product, rng, method):
        x = _make_product_point(fixed_product, rng, FIXED_CS)
        y = _make_product_point(fixed_product, rng, FIXED_CS)
        too_short = (1.0,) * (fixed_product.n_factors + 1)
        with pytest.raises(ValueError, match="curvatures"):
            getattr(fixed_product, method)(x, y, too_short)

    def test_satisfies_manifold_protocol(self, fixed_product):
        """ProductManifold satisfies the structural ``Manifold`` protocol.

        The protocol-level ``Curvature`` type was widened to include
        sequences, so the product's per-factor sequence shape unifies with
        the scalar shape used by ``Poincare``/``Hyperboloid``/etc. under a
        single protocol.
        """
        assert isinstance(fixed_product, Manifold)


# ===========================================================================
# 3. Split / Combine
# ===========================================================================


class TestSplitCombine:
    @pytest.fixture
    def dtype(self):
        """f64 only: slicing, concatenation and the arity check are exact structural operations,
        so the float32 rerun exercised byte-for-byte the same branch."""
        return jnp.dtype(jnp.float64)

    def test_split_shapes(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        parts = product.split(x)
        assert len(parts) == product.n_factors
        for part, dim in zip(parts, product.dims, strict=True):
            assert part.shape == (dim,)

    def test_roundtrip(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        parts = product.split(x)
        reconstructed = product.combine(*parts)
        assert jnp.allclose(x, reconstructed)

    def test_combine_wrong_count_raises(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        parts = product.split(x)
        with pytest.raises(ValueError, match="Expected"):
            product.combine(*parts, jnp.zeros(3))


# ===========================================================================
# 4. Per-factor routing
# ===========================================================================


class TestPerFactorRouting:
    """Each product op dispatches the right slice, the right extra arguments and the right
    curvature to the right factor.

    Scope, stated honestly: both sides of every ``allclose`` below call ``product.split`` and the
    same factor methods, so none of these can catch an error *inside* a factor's math or in the
    slice boundaries — the round-trip and closed-form tests elsewhere in this file do that. What
    they do pin, because the test writes it out independently of the implementation, is the
    routing: argument order per factor and the ``cs``→factor zip.
    """

    def test_curvature_routes_to_the_matching_factor(self):
        """Reversing ``cs`` must change the result.

        The per-op tests above zip ``cs`` to factors independently of the implementation, but they
        run on configs whose factors differ in dimension (so a mis-zip would crash rather than
        return a wrong number) or share a curvature (so a mis-zip is invisible). Two equal-dim
        Poincaré factors at clearly separated curvatures make the routing observable on its own.
        """
        pm = ProductManifold(
            (Poincare(dtype=jnp.float64), 3),
            (Poincare(dtype=jnp.float64), 3),
            dtype=jnp.float64,
        )
        cs = (0.2, 5.0)
        cs_rev = tuple(reversed(cs))

        # proj: ‖·‖ = 0.6 is interior to the c=0.2 ball (radius 2.24) but outside the c=5.0 ball
        # (radius 0.447), so only the correctly-routed curvature leaves the first block untouched.
        x = jnp.array([0.6, 0.0, 0.0, 0.1, 0.0, 0.0], dtype=jnp.float64)
        assert not jnp.allclose(pm.proj(x, cs), pm.proj(x, cs_rev))

        v = jnp.array([0.3, -0.1, 0.2, 0.05, 0.4, -0.3], dtype=jnp.float64)
        assert not jnp.allclose(pm.expmap_0(v, cs), pm.expmap_0(v, cs_rev))

        y = pm.expmap_0(v, cs)
        assert not jnp.allclose(pm.dist_0(y, cs), pm.dist_0(y, cs_rev))

    def test_proj_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        result = product.proj(x, cs)

        parts = product.split(x)
        expected = jnp.concatenate([m.proj(p, c) for m, p, c in zip(product.factors, parts, cs, strict=True)])
        assert jnp.allclose(result, expected, atol=atol)

    def test_expmap_0_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        v = jnp.asarray(rng.normal(0, 0.1, (product.total_dim,)), dtype=product.dtype)
        result = product.expmap_0(v, cs)

        parts = product.split(v)
        expected = jnp.concatenate([m.expmap_0(p, c) for m, p, c in zip(product.factors, parts, cs, strict=True)])
        assert jnp.allclose(result, expected, atol=atol)

    def test_logmap_0_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        result = product.logmap_0(x, cs)

        parts = product.split(x)
        expected = jnp.concatenate([m.logmap_0(p, c) for m, p, c in zip(product.factors, parts, cs, strict=True)])
        assert jnp.allclose(result, expected, atol=atol)

    def test_expmap_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        v = _make_small_tangent(product, x, rng, cs, scale=0.05)
        result = product.expmap(v, x, cs)

        v_parts, x_parts = product.split(v), product.split(x)
        expected = jnp.concatenate(
            [m.expmap(vp, xp, c) for m, vp, xp, c in zip(product.factors, v_parts, x_parts, cs, strict=True)]
        )
        assert jnp.allclose(result, expected, atol=atol)

    def test_logmap_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        result = product.logmap(y, x, cs)

        x_parts, y_parts = product.split(x), product.split(y)
        expected = jnp.concatenate(
            [m.logmap(yp, xp, c) for m, yp, xp, c in zip(product.factors, y_parts, x_parts, cs, strict=True)]
        )
        assert jnp.allclose(result, expected, atol=atol)

    def test_ptransp_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        v = _make_small_tangent(product, x, rng, cs)
        result = product.ptransp(v, x, y, cs)

        v_parts, x_parts, y_parts = product.split(v), product.split(x), product.split(y)
        expected = jnp.concatenate(
            [m.ptransp(vp, xp, yp, c) for m, vp, xp, yp, c in zip(product.factors, v_parts, x_parts, y_parts, cs, strict=True)]
        )
        assert jnp.allclose(result, expected, atol=atol)

    def test_egrad2rgrad_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        grad = jnp.asarray(rng.normal(0, 0.1, (product.total_dim,)), dtype=product.dtype)
        result = product.egrad2rgrad(grad, x, cs)

        g_parts, x_parts = product.split(grad), product.split(x)
        expected = jnp.concatenate(
            [m.egrad2rgrad(gp, xp, c) for m, gp, xp, c in zip(product.factors, g_parts, x_parts, cs, strict=True)]
        )
        assert jnp.allclose(result, expected, atol=atol)

    def test_addition_decomposes(self, product, rng, cs, tolerance):
        # ProductManifold.addition delegates the gyrovector addition to each factor. Every
        # factor — Hyperboloid included (Lorentz gyroaddition, Shi et al. 2026) — now supports
        # it, so this exercises the per-factor decomposition across all configs.
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        result = product.addition(x, y, cs)

        x_parts, y_parts = product.split(x), product.split(y)
        expected = jnp.concatenate(
            [m.addition(xp, yp, c) for m, xp, yp, c in zip(product.factors, x_parts, y_parts, cs, strict=True)]
        )
        assert jnp.allclose(result, expected, atol=atol)

    def test_tangent_inner_decomposes(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        u = _make_small_tangent(product, x, rng, cs)
        v = _make_small_tangent(product, x, rng, cs)
        result = product.tangent_inner(u, v, x, cs)

        u_parts, v_parts, x_parts = product.split(u), product.split(v), product.split(x)
        expected = sum(
            m.tangent_inner(up, vp, xp, c)
            for m, up, vp, xp, c in zip(product.factors, u_parts, v_parts, x_parts, cs, strict=True)
        )
        assert jnp.allclose(result, expected, atol=atol)


# ===========================================================================
# 5. Distance properties
# ===========================================================================


class TestDistance:
    def test_self_distance_zero(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        assert jnp.allclose(product.dist(x, x, cs), 0.0, atol=atol)

    def test_positive_definite(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        d = product.dist(x, y, cs)
        assert d > 0 or jnp.allclose(x, y)

    def test_symmetric(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        assert jnp.allclose(product.dist(x, y, cs), product.dist(y, x, cs), atol=atol)

    def test_triangle_inequality(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        z = _make_product_point(product, rng, cs)
        dxy = product.dist(x, y, cs)
        dyz = product.dist(y, z, cs)
        dxz = product.dist(x, z, cs)
        assert dxz <= dxy + dyz + 1e-5

    def test_dist_0(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        o = product.origin(cs, dim=product.total_dim)
        d_from_origin = product.dist_0(x, cs)
        d_to_origin = product.dist(x, o, cs)
        assert jnp.allclose(d_from_origin, d_to_origin, atol=atol)

    def test_dist_l1_aggregator_wiring(self, product, rng, cs, tolerance):
        """``dist_l1`` sums the component distances — i.e. the public name is wired to the L1
        aggregator, not to L2 or min. Deliberately narrow: the aggregator is a one-liner over
        ``component_dist``, so this cannot say anything about the component distances themselves
        (``test_dist_0`` and the ``TestEdgeCases`` cross-checks anchor those)."""
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        d_l1 = product.dist_l1(x, y, cs)
        d_components = product.component_dist(x, y, cs)
        assert jnp.allclose(d_l1, jnp.sum(d_components), atol=atol)

    def test_dist_min_aggregator_wiring(self, product, rng, cs, tolerance):
        """``dist_min`` takes the minimum component distance. Same narrow scope as
        ``test_dist_l1_aggregator_wiring``: it pins the wiring, not the components."""
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        d_min = product.dist_min(x, y, cs)
        d_components = product.component_dist(x, y, cs)
        assert jnp.allclose(d_min, jnp.min(d_components), atol=atol)


# ===========================================================================
# 5b. dist_min is deliberately NOT a metric (audit M1-05)
#
# ``dist_min``'s docstring warns that positive-definiteness fails. Nothing pinned that warning, so
# the "closest-factor" semantics could have drifted to an ordinary distance (or been "fixed" into
# one) without any test noticing — and callers who read the aggregator name as a distance would
# have got silent nonsense. These two tests are the executable form of the warning: they must keep
# FAILING to hold for a real metric.
#
# Built on a fixed two-Poincaré-factor product rather than the parametrized ``product`` fixture,
# because the counterexamples need explicit control over which factor the two points share.
# ===========================================================================


TWO_FACTOR_CS = (1.0, 0.5)  # curvatures of the two_factor product below


class TestDistMinIsNotAMetric:
    @pytest.fixture
    def two_factor(self):
        """P2 x P2 with distinct curvatures — split at index 2, both factors easy to construct on."""
        return ProductManifold((Poincare(dtype=jnp.float64), 2), (Poincare(dtype=jnp.float64), 2), dtype=jnp.float64)

    @staticmethod
    def _point(first, second):
        return jnp.asarray(first + second, dtype=jnp.float64)

    def test_dist_min_is_zero_for_distinct_points_sharing_one_factor(self, two_factor):
        """Positive-definiteness fails: ``d_min(x, y) == 0`` while ``x != y``.

        ``x`` and ``y`` agree on factor 1 and differ on factor 2, so the minimum over components is
        the identically-zero first component. The L2 product distance on the same pair is strictly
        positive, which is what makes this a statement about ``dist_min`` and not about the points.
        """
        cs = TWO_FACTOR_CS
        shared = [0.1, 0.2]
        x = self._point(shared, [0.3, -0.1])
        y = self._point(shared, [-0.2, 0.25])

        d_min = two_factor.dist_min(x, y, cs)

        assert not jnp.allclose(x, y), "the counterexample needs genuinely distinct points"
        assert float(d_min) == pytest.approx(0.0, abs=1e-12)
        assert float(two_factor.dist(x, y, cs)) > 0.1, "the honest L2 distance separates them"

    def test_dist_min_violates_the_triangle_inequality(self, two_factor):
        """``d_min(x, z) > d_min(x, y) + d_min(y, z)`` — a strict, reproducible violation.

        Pick ``x = (p, q)``, ``y = (p, q')``, ``z = (p', q')``: consecutive pairs share one factor
        each, so both legs collapse to 0, while ``x`` and ``z`` share neither and the minimum over
        their two positive component distances is positive. The failure is therefore ``0 + 0 < d``,
        as large as the smaller component distance — not a tolerance artefact.
        """
        cs = TWO_FACTOR_CS
        p, p2 = [0.1, 0.2], [-0.3, 0.05]
        q, q2 = [0.3, -0.1], [-0.2, 0.25]
        x = self._point(p, q)
        y = self._point(p, q2)
        z = self._point(p2, q2)

        d_xy = float(two_factor.dist_min(x, y, cs))
        d_yz = float(two_factor.dist_min(y, z, cs))
        d_xz = float(two_factor.dist_min(x, z, cs))

        assert d_xy == pytest.approx(0.0, abs=1e-12)
        assert d_yz == pytest.approx(0.0, abs=1e-12)
        assert d_xz > 0.1
        assert d_xz > d_xy + d_yz, "dist_min unexpectedly satisfies the triangle inequality here"
        # The L2 aggregator on the same triple does satisfy it — the defect is the aggregator's.
        assert float(two_factor.dist(x, z, cs)) <= float(two_factor.dist(x, y, cs)) + float(two_factor.dist(y, z, cs)) + 1e-9


# ===========================================================================
# 5c. sqdist: the sum of the factors' sqdist, the square of dist
#
# The second-derivative checks use a product of chart models, Poincare(2) x Klein(2) x HalfSpace(2) x Euclidean(2),
# whose metrics have closed forms in the stored coordinates, as a function of z = (x, y, c) with one curvature per
# factor. Cases: coincident pairs, pairs 1e-12 to 1e-3 apart, and far pairs. Oracles: the block-diagonal metric,
# fourth-order central differences of the float64 value (no autodiff), float64 at the same stored inputs.
# ===========================================================================

_SQ_DIMS = (2, 2, 2, 2)
_SQ_TOTAL = sum(_SQ_DIMS)
_SQ_CS = ((1.0, 0.5, 2.0, 0.0), (0.1, 2.0, 0.3, 0.0))


def _sq_chart_product(dtype) -> ProductManifold:
    return ProductManifold(
        (Poincare(dtype=dtype), 2),
        (Klein(dtype=dtype), 2),
        (HalfSpace(dtype=dtype), 2),
        (Euclidean(dtype=dtype), 2),
        dtype=dtype,
    )


def _sq_chart_point(gen: np.random.Generator, cs) -> np.ndarray:
    """A point of the chart product: ball points at scaled radius below 1, a half-space height in [0.5, 2]."""
    ball = [gen.normal(size=2) for _ in range(2)]
    ball = [0.4 * b / np.linalg.norm(b) * gen.uniform(0.2, 1.0) / np.sqrt(c) for b, c in zip(ball, cs[:2], strict=True)]
    half = np.array([gen.normal(), gen.uniform(0.5, 2.0)])
    return np.concatenate([*ball, half, gen.normal(size=2)])


def _sq_chart_cases() -> tuple[np.ndarray, list[str]]:
    """(N, 2·T + 4) float64 rows ``z = (x, y, c_1..c_4)`` and the kind of each row: coincident, near or far."""
    gen = np.random.default_rng(41)
    rows, kinds = [], []
    for cs in _SQ_CS:
        for _ in range(2):
            x_T = _sq_chart_point(gen, cs)
            u_T = gen.normal(size=_SQ_TOTAL)
            u_T /= np.linalg.norm(u_T)
            for off in (0.0, 1e-12, 1e-9, 1e-6, 1e-3):
                rows.append(np.concatenate([x_T, x_T + off * u_T, cs]))
                kinds.append("coincident" if off == 0.0 else "near")
            rows.append(np.concatenate([x_T, _sq_chart_point(gen, cs), cs]))
            kinds.append("far")
    return np.stack(rows), kinds


def _sq_chart_fn(dtype):
    product = _sq_chart_product(dtype)
    return lambda z: product.sqdist(z[:_SQ_TOTAL], z[_SQ_TOTAL : 2 * _SQ_TOTAL], tuple(z[2 * _SQ_TOTAL + i] for i in range(4)))


def _sq_chart_eval(z_NZ: np.ndarray, order: int) -> np.ndarray:
    fn = _sq_chart_fn(jnp.dtype(z_NZ.dtype))
    fn = (fn, jax.grad(fn), jax.hessian(fn))[order]
    return np.asarray(jax.jit(jax.vmap(fn))(jnp.asarray(z_NZ)), np.float64)


def _sq_chart_metric(x_T: np.ndarray, cs) -> np.ndarray:
    """The block-diagonal product metric at ``x`` in the stored coordinates."""
    g = np.zeros((_SQ_TOTAL, _SQ_TOTAL))
    p, k, h, _ = (x_T[2 * i : 2 * i + 2] for i in range(4))
    g[0:2, 0:2] = (2.0 / (1.0 - cs[0] * p @ p)) ** 2 * np.eye(2)
    gap = 1.0 - cs[1] * k @ k
    g[2:4, 2:4] = np.eye(2) / gap + cs[1] * np.outer(k, k) / gap**2
    g[4:6, 4:6] = np.eye(2) / (cs[2] * h[-1] ** 2)
    g[6:8, 6:8] = np.eye(2)
    return g


def _sq_fd_hessian_of_values(fn, z_NZ: np.ndarray, step_NZ: np.ndarray) -> np.ndarray:
    """Fourth-order central differences of the float64 value ``fn`` (rows in, values out), no autodiff: the five-point
    stencil on the diagonal, Richardson's ``(4·D(h) - D(2h))/3`` of the four-point mixed stencil ``D`` off it."""
    n, nz = z_NZ.shape
    probes: list[np.ndarray] = []

    def probe(*moves: tuple[int, int]) -> int:
        zp = z_NZ.copy()
        for i, k in moves:
            zp[:, i] += k * step_NZ[:, i]
        probes.append(zp)
        return len(probes) - 1

    center = probe()
    plan = {}
    for i in range(nz):
        plan[i, i] = [probe((i, k)) for k in (-2, -1, 1, 2)]
        for j in range(i + 1, nz):
            plan[i, j] = [probe((i, si * k), (j, sj * k)) for k in (1, 2) for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    f = np.asarray(fn(np.concatenate(probes)), np.float64).reshape(len(probes), n)
    hess_NZZ = np.zeros((n, nz, nz))
    for (i, j), idx in plan.items():
        if i == j:
            fm2, fm1, fp1, fp2 = (f[k] for k in idx)
            hess_NZZ[:, i, i] = (-fm2 + 16.0 * fm1 - 30.0 * f[center] + 16.0 * fp1 - fp2) / (12.0 * step_NZ[:, i] ** 2)
        else:
            d_h, d_2h = (
                (f[idx[4 * m]] - f[idx[4 * m + 1]] - f[idx[4 * m + 2]] + f[idx[4 * m + 3]])
                / (4.0 * (m + 1) ** 2 * step_NZ[:, i] * step_NZ[:, j])
                for m in (0, 1)
            )
            hess_NZZ[:, i, j] = hess_NZZ[:, j, i] = (4.0 * d_h - d_2h) / 3.0
    return hess_NZZ


def _sq_rel(got, want) -> float:
    """``max|got - want| / max|want|``; 0 when both are exactly 0, inf when ``got`` is not finite."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    if not np.all(np.isfinite(got)):
        return np.inf
    scale, err = float(np.max(np.abs(want))), float(np.max(np.abs(got - want)))
    return err / scale if scale > 0 else (0.0 if err == 0 else np.inf)


# Measured on CPU / an A100: sqdist against dist ** 2 at most 1.9 / 2.3 ulp over the fixture's products; the Hessian
# at a coincident pair against twice the metric 1.8e-16 / 1.8e-16 (float64) and 7.8e-8 / 1.3e-7 (float32); the float64
# Hessian against finite differences 7.1e-8 / 7.5e-8 (far pairs, the differences' rounding; 6.3e-13 near a coincident
# pair); float32 against float64 at most 1.3e-7 / 1.3e-7 (value), 4.3e-7 / 9.6e-7 (gradient) and 2.5e-6 / 3.8e-6
# (Hessian, far pairs).
_SQ_PRODUCT_ULPS = 16
_SQ_PRODUCT_COINCIDENT_HESS = {"float64": 2e-15, "float32": 1e-6}
_SQ_PRODUCT_FD_HESS = 5e-7
_SQ_PRODUCT_F32 = (1e-6, 4e-6, 1.5e-5)  # value, gradient, Hessian


class TestSqdist:
    def test_sqdist_is_the_sum_of_the_factors_and_the_square_of_dist(self, product, rng, cs):
        """``sqdist`` is the sum of the factors' ``sqdist`` (bit for bit) and equals ``dist ** 2`` to a few ulp; at
        ``x == y`` its value and gradient are exactly 0."""
        eps = float(jnp.finfo(product.dtype).eps)
        for _ in range(8):
            x = _make_product_point(product, rng, cs)
            y = _make_product_point(product, rng, cs)
            sq = product.sqdist(x, y, cs)
            pairs = zip(product.factors, product.split(x), product.split(y), cs, strict=True)
            parts = [m.sqdist(a, b, c) for m, a, b, c in pairs]
            assert sq == jnp.sum(jnp.stack(parts))
            d = float(product.dist(x, y, cs))
            assert abs(float(sq) - d**2) <= _SQ_PRODUCT_ULPS * eps * d**2, (float(sq), d**2)
        value, grad = jax.value_and_grad(product.sqdist, argnums=(0, 1))(x, x, cs)
        assert value == 0.0 and all(np.all(np.asarray(g) == 0.0) for g in grad)

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
    def test_sqdist_hessian_at_a_coincident_pair_is_twice_the_product_metric(self, dtype):
        """At ``y = x`` the Hessian in ``(x, y, c)`` is ``2·[[G, -G], [-G, G]]`` with ``G`` the block-diagonal metric
        of Poincare x Klein x HalfSpace x Euclidean, and 0 in every curvature entry; ``dist ** 2`` has Hessian 0."""
        z_NZ, kinds = _sq_chart_cases()
        z_NZ = z_NZ[np.asarray(kinds) == "coincident"].astype(np.dtype(jnp.dtype(dtype).name))
        got_NZZ = _sq_chart_eval(z_NZ, 2)
        for z_Z, got_ZZ in zip(z_NZ.astype(np.float64), got_NZZ, strict=True):
            g = _sq_chart_metric(z_Z[:_SQ_TOTAL], z_Z[2 * _SQ_TOTAL :])
            want = np.zeros_like(got_ZZ)
            want[: 2 * _SQ_TOTAL, : 2 * _SQ_TOTAL] = 2.0 * np.block([[g, -g], [-g, g]])
            assert _sq_rel(got_ZZ, want) <= _SQ_PRODUCT_COINCIDENT_HESS[jnp.dtype(dtype).name], (z_Z, _sq_rel(got_ZZ, want))
        product = _sq_chart_product(jnp.float64)
        z = jnp.asarray(z_NZ[0], jnp.float64)
        cs = tuple(z[2 * _SQ_TOTAL + i] for i in range(4))
        dist_sq = jax.hessian(lambda p: product.dist(p[:_SQ_TOTAL], p[_SQ_TOTAL:], cs) ** 2)
        assert np.all(np.asarray(dist_sq(z[: 2 * _SQ_TOTAL])) == 0.0)

    def test_sqdist_hessian_matches_finite_differences(self):
        """Float64 Hessian in ``(x, y, c)`` at the coincident, near and far cases against fourth-order central
        differences of the float64 value."""
        z_NZ, kinds = _sq_chart_cases()
        step_NZ = np.full_like(z_NZ, 5e-4)  # the ball points are at scaled radius below 1, the heights at least 0.5
        c_NF = z_NZ[:, 2 * _SQ_TOTAL :]
        step_NZ[:, 2 * _SQ_TOTAL :] = np.where(c_NF > 0, 1e-3 * c_NF, 1e-3)  # Euclidean's c = 0 is ignored
        got_NZZ = _sq_chart_eval(z_NZ, 2)
        want_NZZ = _sq_fd_hessian_of_values(lambda z: _sq_chart_eval(z, 0), z_NZ, step_NZ)
        errs = [_sq_rel(a, b) for a, b in zip(got_NZZ, want_NZZ, strict=True)]
        bad = [(kinds[i], i, e) for i, e in enumerate(errs) if not e <= _SQ_PRODUCT_FD_HESS]
        assert not bad, bad

    def test_sqdist_float32_matches_float64(self):
        """Float32 value, gradient and Hessian in ``(x, y, c)`` against float64 at the same stored inputs."""
        z32_NZ, kinds = _sq_chart_cases()
        z32_NZ = z32_NZ.astype(np.float32)
        bad = []
        for order, bound in enumerate(_SQ_PRODUCT_F32):
            got, want = _sq_chart_eval(z32_NZ, order), _sq_chart_eval(z32_NZ.astype(np.float64), order)
            errs = [_sq_rel(a, b) for a, b in zip(got, want, strict=True)]
            bad += [(order, kinds[i], i, e) for i, e in enumerate(errs) if not e <= bound]
        assert not bad, bad


# ===========================================================================
# 6. Exp/log round-trips
# ===========================================================================


class TestRoundTrips:
    def test_expmap0_logmap0_roundtrip(self, product, rng, cs, tolerance):
        """logmap_0(expmap_0(v)) ≈ v for small v in tangent space at origin."""
        atol, _ = tolerance
        raw = jnp.asarray(rng.normal(0, 0.05, (product.total_dim,)), dtype=product.dtype)
        o = product.origin(cs, dim=product.total_dim)
        v = product.tangent_proj(raw, o, cs)
        x = product.expmap_0(v, cs)
        v_recovered = product.logmap_0(x, cs)
        assert jnp.allclose(v, v_recovered, atol=atol)

    def test_logmap0_expmap0_roundtrip(self, product, rng, cs, tolerance):
        """expmap_0(logmap_0(x)) ≈ x."""
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        v = product.logmap_0(x, cs)
        x_recovered = product.expmap_0(v, cs)
        assert jnp.allclose(x, x_recovered, atol=atol)

    def test_expmap_logmap_roundtrip(self, product, rng, cs, tolerance):
        """logmap(expmap(v, x), x) ≈ v for small v."""
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        v = _make_small_tangent(product, x, rng, cs, scale=0.05)
        y = product.expmap(v, x, cs)
        v_recovered = product.logmap(y, x, cs)
        assert jnp.allclose(v, v_recovered, atol=atol)


# ===========================================================================
# 7. Origin
# ===========================================================================


class TestOrigin:
    @pytest.fixture
    def dtype(self):
        """f64 only: the origin is a per-factor constant and these are exactness claims about it,
        not precision claims — the f32 rerun added no distinct code path."""
        return jnp.dtype(jnp.float64)

    def test_origin_on_manifold(self, product, cs):
        o = product.origin(cs, dim=product.total_dim)
        assert o.shape == (product.total_dim,)
        assert bool(product.is_in_manifold(o, cs))

    def test_origin_dist_0_is_zero(self, product, cs, tolerance):
        atol, _ = tolerance
        o = product.origin(cs, dim=product.total_dim)
        assert jnp.allclose(product.dist_0(o, cs), 0.0, atol=atol)

    def test_origin_matches_expmap0_zeros(self, product, cs, tolerance):
        atol, _ = tolerance
        o = product.origin(cs, dim=product.total_dim)
        z = jnp.zeros(product.total_dim, dtype=product.dtype)
        o2 = product.expmap_0(z, cs)
        assert jnp.allclose(o, o2, atol=atol)


# ===========================================================================
# 8. Tangent space
# ===========================================================================


class TestTangentSpace:
    @pytest.fixture
    def dtype(self):
        """f64 only: these are structural identities (norm↔inner, idempotence, membership) that
        route through the same per-factor dispatch in both precisions."""
        return jnp.dtype(jnp.float64)

    def test_tangent_norm_consistent_with_inner(self, product, rng, cs, tolerance):
        """tangent_norm(v, x) == sqrt(tangent_inner(v, v, x))"""
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        v = _make_small_tangent(product, x, rng, cs)
        norm = product.tangent_norm(v, x, cs)
        inner = product.tangent_inner(v, v, x, cs)
        assert jnp.allclose(norm, jnp.sqrt(jnp.maximum(inner, 0.0)), atol=atol)

    def test_projection_idempotent(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        x_proj = product.proj(x, cs)
        x_proj2 = product.proj(x_proj, cs)
        assert jnp.allclose(x_proj, x_proj2, atol=atol)

    def test_is_in_manifold(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        x = product.proj(x, cs)
        assert bool(product.is_in_manifold(x, cs))


# ===========================================================================
# 9. JIT / vmap
# ===========================================================================


class TestJITVmap:
    @pytest.fixture
    def dtype(self):
        """f64 only: ``jax.jit``/``jax.vmap`` are semantics-preserving transforms, so what is being
        pinned is tracer compatibility of the per-factor Python loop — dtype-independent."""
        return jnp.dtype(jnp.float64)

    def test_dist_jit(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        dist_jit = jax.jit(product.dist)
        result = dist_jit(x, y, cs)
        expected = product.dist(x, y, cs)
        assert jnp.allclose(result, expected)

    def test_expmap_0_jit(self, product, rng, cs):
        v = jnp.asarray(rng.normal(0, 0.1, (product.total_dim,)), dtype=product.dtype)
        expmap_jit = jax.jit(product.expmap_0)
        result = expmap_jit(v, cs)
        expected = product.expmap_0(v, cs)
        assert jnp.allclose(result, expected)

    def test_proj_jit(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        proj_jit = jax.jit(product.proj)
        result = proj_jit(x, cs)
        expected = product.proj(x, cs)
        assert jnp.allclose(result, expected)

    def test_dist_vmap(self, product, rng, cs):
        """vmap over a batch of point pairs; broadcast cs with None."""
        batch_size = 8
        xs = jnp.stack([_make_product_point(product, rng, cs) for _ in range(batch_size)])
        ys = jnp.stack([_make_product_point(product, rng, cs) for _ in range(batch_size)])
        dist_batch = jax.vmap(product.dist, in_axes=(0, 0, None))
        results = dist_batch(xs, ys, cs)
        assert results.shape == (batch_size,)
        for i in range(batch_size):
            expected = product.dist(xs[i], ys[i], cs)
            assert jnp.allclose(results[i], expected, atol=1e-5)

    def test_expmap_0_vmap(self, product, rng, cs):
        batch_size = 8
        vs = jnp.asarray(rng.normal(0, 0.1, (batch_size, product.total_dim)), dtype=product.dtype)
        expmap_batch = jax.vmap(product.expmap_0, in_axes=(0, None))
        results = expmap_batch(vs, cs)
        assert results.shape == (batch_size, product.total_dim)
        # Compare each row to the eager call: a shape-only assertion passes for an identity map.
        for i in range(batch_size):
            assert jnp.allclose(results[i], product.expmap_0(vs[i], cs), atol=1e-5)


# ===========================================================================
# 10. Gradient flow
# ===========================================================================


class TestGradients:
    def test_dist_grad_finite(self, product, rng, cs):
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        grad_fn = jax.grad(lambda x_: product.dist(x_, y, cs))
        g = grad_fn(x)
        assert jnp.all(jnp.isfinite(g))
        # An all-zero gradient is finite too: a stray stop_gradient in the per-factor path would
        # otherwise pass silently.
        assert jnp.any(jnp.abs(g) > 1e-8), "gradient is identically zero — a stop_gradient leaked in"

    def test_expmap_0_grad_finite(self, product, rng, cs):
        raw = jnp.asarray(rng.normal(0, 0.1, (product.total_dim,)), dtype=product.dtype)
        o = product.origin(cs, dim=product.total_dim)
        v = product.tangent_proj(raw, o, cs)
        y = _make_product_point(product, rng, cs)
        grad_fn = jax.grad(lambda v_: product.dist(product.expmap_0(v_, cs), y, cs))
        g = grad_fn(v)
        assert jnp.all(jnp.isfinite(g))
        assert jnp.any(jnp.abs(g) > 1e-8), "gradient is identically zero — a stop_gradient leaked in"

    def test_learnable_curvature_gradient(self):
        """Gradients flow to per-factor LearnableCurvature instances via the
        ProductManifold's ``cs`` argument (no factor-wise workaround).

        Verifies:
          1) Grad leaves are finite and non-trivial.
          2) An SGD step actually moves the curvatures.
        """
        pm = ProductManifold(
            (Hyperboloid(dtype=jnp.float64), 3),
            (Poincare(dtype=jnp.float64), 2),
            dtype=jnp.float64,
        )
        cs = (1.0, 0.5)
        rng_np = np.random.default_rng(123)
        x = _make_product_point(pm, rng_np, cs)
        y = _make_product_point(pm, rng_np, cs)

        class CurvModel(nnx.Module):
            def __init__(self):
                self.pm = pm
                self.curv_h = LearnableCurvature(init_c=1.0)
                self.curv_p = LearnableCurvature(init_c=0.5)

            def __call__(self, x_, y_):
                cs = (self.curv_h(), self.curv_p())
                return self.pm.dist(x_, y_, cs)

        model = CurvModel()
        c_before = jnp.array([float(model.curv_h()), float(model.curv_p())])

        def loss_fn(m):
            return m(x, y)

        _, grads = nnx.value_and_grad(loss_fn)(model)
        grad_state = nnx.state(grads, nnx.Param)
        grad_leaves = jax.tree.leaves(grad_state)
        assert len(grad_leaves) == 2, f"expected 2 param gradients, got {len(grad_leaves)}"
        assert all(jnp.all(jnp.isfinite(g)) for g in grad_leaves)
        assert any(jnp.any(jnp.abs(g) > 1e-10) for g in grad_leaves)

        optimizer = nnx.Optimizer(model, optax.sgd(learning_rate=1.0), wrt=nnx.Param)
        optimizer.update(model, grads)
        c_after = jnp.array([float(model.curv_h()), float(model.curv_p())])
        assert jnp.all(jnp.isfinite(c_after))
        assert jnp.any(jnp.abs(c_after - c_before) > 1e-6)


# ===========================================================================
# 11. Edge cases / Equivalence
# ===========================================================================


class TestEdgeCases:
    def test_single_factor_matches_base(self):
        """Single-factor product should behave like the factor alone."""
        h = Hyperboloid(dtype=jnp.float64)
        pm = ProductManifold((h, 5), dtype=jnp.float64)
        cs = (1.0,)
        rng = np.random.default_rng(99)

        spatial = rng.normal(0, 0.3, (4,)).astype(np.float64)
        ambient = np.concatenate([[1.5], spatial])
        x = jnp.asarray(h.proj(jnp.array(ambient), 1.0))
        spatial2 = rng.normal(0, 0.3, (4,)).astype(np.float64)
        ambient2 = np.concatenate([[1.5], spatial2])
        y = jnp.asarray(h.proj(jnp.array(ambient2), 1.0))

        d_base = h.dist(x, y, 1.0)
        d_product = pm.dist(x, y, cs)
        assert jnp.allclose(d_base, d_product, atol=1e-7)

        v = jnp.asarray(rng.normal(0, 0.05, (5,)), dtype=jnp.float64)
        v = h.tangent_proj(v, x, 1.0)
        exp_base = h.expmap(v, x, 1.0)
        exp_product = pm.expmap(v, x, cs)
        assert jnp.allclose(exp_base, exp_product, atol=1e-7)

    def test_all_euclidean_matches_flat(self):
        """Product of Euclidean factors acts like higher-dim Euclidean."""
        e1 = Euclidean(dtype=jnp.float64)
        e2 = Euclidean(dtype=jnp.float64)
        pm = ProductManifold((e1, 3), (e2, 4), dtype=jnp.float64)
        cs = (0.0, 0.0)
        e_flat = Euclidean(dtype=jnp.float64)

        rng = np.random.default_rng(42)
        x = jnp.asarray(rng.normal(0, 1, (7,)), dtype=jnp.float64)
        y = jnp.asarray(rng.normal(0, 1, (7,)), dtype=jnp.float64)

        d_product = pm.dist(x, y, cs)
        d_flat = e_flat.dist(x, y, 0.0)
        assert jnp.allclose(d_product, d_flat, atol=1e-10)

    def test_parallel_transport_preserves_norm(self, product, rng, cs, tolerance):
        atol, _ = tolerance
        x = _make_product_point(product, rng, cs)
        y = _make_product_point(product, rng, cs)
        v = _make_small_tangent(product, x, rng, cs, scale=0.05)

        norm_before = product.tangent_norm(v, x, cs)
        v_transported = product.ptransp(v, x, y, cs)
        norm_after = product.tangent_norm(v_transported, y, cs)
        assert jnp.allclose(norm_before, norm_after, atol=atol)


# ---------------------------------------------------------------------------
# combine: the product's dtype decides (audit D3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("product_dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_combine_returns_the_product_dtype(product_dtype):
    """``combine`` casts each part to the product's dtype, as every other method casts its inputs.

    It concatenated the parts as given, so float64 parts under x64 made a float32 product return a
    float64 point (and float32 parts a float32 point from a float64 product), unlike ``split`` and
    every operation, which compute in the product's dtype. Python lists are accepted as parts too.
    """
    product = ProductManifold((Poincare(dtype=product_dtype), 2), (Hyperboloid(dtype=product_dtype), 3), dtype=product_dtype)
    other = jnp.float64 if product_dtype == jnp.float32 else jnp.float32
    part_p = jnp.asarray([0.1, -0.2], dtype=other)
    part_h = np.asarray([1.0246950766, 0.2, 0.1], dtype=np.float64)
    for parts in ((part_p, jnp.asarray(part_h, dtype=other)), (part_p, part_h), ([0.1, -0.2], list(part_h))):
        out = product.combine(*parts)
        assert out.dtype == jnp.dtype(product_dtype), f"{[type(p).__name__ for p in parts]} -> {out.dtype}"
        np.testing.assert_allclose(np.asarray(out, np.float64), [0.1, -0.2, *part_h], rtol=1e-6)
    # Round trip with split stays in the product's dtype.
    assert all(part.dtype == jnp.dtype(product_dtype) for part in product.split(out))


@pytest.mark.parametrize("product_dtype", [jnp.float32, jnp.float64, jnp.bfloat16], ids=["f32", "f64", "bf16"])
def test_combine_casts_integer_parts_to_the_product_dtype(product_dtype):
    """Integer parts (a hand-written origin such as ``[0, 0]``) give a point of the product's dtype.

    ``combine`` sent each part through ``_cast``, which passes integer arrays through unchanged, so
    all-integer parts returned an integer point (int64 under x64) for every product dtype.
    """
    product = ProductManifold((Poincare(dtype=product_dtype), 2), (Hyperboloid(dtype=product_dtype), 3), dtype=product_dtype)
    for parts in (([0, 0], [1, 0, 0]), (np.zeros(2, np.int32), jnp.asarray([1, 0, 0])), ([0, 0], [1.0, 0.0, 0.0])):
        out = product.combine(*parts)
        assert out.dtype == jnp.dtype(product_dtype), f"{[type(p).__name__ for p in parts]} -> {out.dtype}"
        np.testing.assert_array_equal(np.asarray(out, np.float64), [0.0, 0.0, 1.0, 0.0, 0.0])
