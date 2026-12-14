"""Module-constant surface, singular-point gradient guards, and MLR closed forms.

Historical note (audit A3-03/04/05): this file used to open with ~20 "auto-casting" tests whose
inputs were annotated ``# float32`` but were in fact float64 — ``tests/conftest.py`` enables x64
globally, so ``jnp.array([0.1, 0.2])`` is f64 and ``ManifoldBase._cast`` was never exercised
(a ``_cast → return x`` mutation left all 42 items passing). Their replacement, with explicit
``.astype`` inputs in both directions, is
``tests/test_class_based_manifolds.py::test_dtype_policy_casts_inputs_to_manifold_dtype``.
Also removed: two ``test_dist_values_match`` tests that compared ``_dist(x.astype(f64), …)`` to
itself, and ``TestVmapJitCompat``, a byte-identical clone (same literal points) of
``tests/test_class_based_manifolds.py``'s vmap/jit block, which asserts strictly more.

Dimension key:
  B: batch size    D: point dimension    P: hyperplanes
  Ai: in_ambient (in_dim)    H, W: feature-map height/width    C: ambient channels
"""

import re

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from hyperbolix.manifolds import hyperboloid as hyperboloid_module
from hyperbolix.manifolds import poincare as poincare_module
from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.manifolds.proper_velocity import ProperVelocity
from hyperbolix.nn.hyperboloid_conv import HyperboloidFGGConv2D
from hyperbolix.nn.hyperboloid_linear import HyperboloidFGGLinear, HyperboloidHTCLinear
from hyperbolix.utils.precision import MATMUL_PRECISION


class TestPoincareClassConstants:
    """Test that module constants are still accessible."""

    def test_module_constants(self):
        """Verify constants are available from module."""
        assert hasattr(poincare_module, "MIN_NORM")

    def test_hyperboloid_module_constants(self):
        """Verify hyperboloid constants are available from module."""
        assert hasattr(hyperboloid_module, "MIN_NORM")


class TestSingularPointGradients:
    """Gradients at geometric singular points must be finite.

    Regression guards for the NaN-gradient family: acosh'(1) = inf reached
    through hard clips at exactly 1.0, and linalg.norm / sqrt VJPs at zero
    vectors (0/0 = NaN) that post-hoc ``jnp.where`` masking cannot remove.
    """

    def test_poincare_dist_grad_at_coincident_points(self):
        for dtype in [jnp.float32, jnp.float64]:
            manifold = Poincare(dtype=dtype)
            x = jnp.array([0.3, -0.4], dtype=dtype)
            g = jax.grad(lambda a, m=manifold, y=x: m.dist(a, y, 1.0))(x)
            assert jnp.all(jnp.isfinite(g)), f"NaN grad: dist {dtype}"
            g0 = jax.grad(lambda a, m=manifold: m.dist_0(a, 1.0))(jnp.zeros(2, dtype=dtype))
            assert jnp.all(jnp.isfinite(g0))

    def test_poincare_expmap_grad_at_zero_tangent(self):
        for dtype in [jnp.float32, jnp.float64]:
            manifold = Poincare(dtype=dtype)
            x = jnp.array([0.3, -0.4], dtype=dtype)
            g = jax.grad(lambda v, m=manifold, p=x: jnp.sum(m.expmap(v, p, 1.0)))(jnp.zeros(2, dtype=dtype))
            assert jnp.all(jnp.isfinite(g))

    def test_poincare_scalar_mul_grad_at_origin(self):
        for dtype in [jnp.float32, jnp.float64]:
            manifold = Poincare(dtype=dtype)
            g = jax.grad(lambda a, m=manifold: jnp.sum(m.scalar_mul(0.7, a, 1.0)))(jnp.zeros(2, dtype=dtype))
            assert jnp.all(jnp.isfinite(g))

    def test_hyperboloid_dist_grad_at_coincident_points(self):
        for dtype in [jnp.float32, jnp.float64]:
            manifold = Hyperboloid(dtype=dtype)
            x = manifold.proj(jnp.array([1.5, 0.3, -0.4], dtype=dtype), 1.0)
            origin = jnp.array([1.0, 0.0, 0.0], dtype=dtype)
            for smoothed in (False, True):
                g = jax.grad(lambda a, m=manifold, y=x, s=smoothed: m.dist(a, y, 1.0, smoothed=s))(x)
                assert jnp.all(jnp.isfinite(g)), f"NaN grad: dist smoothed={smoothed} {dtype}"
            g0 = jax.grad(lambda a, m=manifold: m.dist_0(a, 1.0))(origin)
            assert jnp.all(jnp.isfinite(g0))

    def test_hyperboloid_expmap_grad_at_zero_tangent(self):
        for dtype in [jnp.float32, jnp.float64]:
            manifold = Hyperboloid(dtype=dtype)
            x = manifold.proj(jnp.array([1.5, 0.3, -0.4], dtype=dtype), 1.0)
            v0 = jnp.zeros(3, dtype=dtype)
            g = jax.grad(lambda v, m=manifold, p=x: jnp.sum(m.expmap(v, p, 1.0)))(v0)
            assert jnp.all(jnp.isfinite(g))
            g0 = jax.grad(lambda v, m=manifold: jnp.sum(m.expmap_0(v, 1.0)))(v0)
            assert jnp.all(jnp.isfinite(g0))


class TestMLRFunctions:
    """Test that MLR functions work correctly via class methods."""

    def test_poincare_conformal_factor(self):
        manifold = Poincare(dtype=jnp.float64)
        x = jnp.array([[0.1, 0.2], [0.3, 0.4]])
        cf = manifold.conformal_factor(x, c=1.0)
        assert cf.shape == (2, 1)
        assert jnp.all(cf > 0)
        assert cf.dtype == jnp.float64

    def test_poincare_compute_mlr_pp(self):
        manifold = Poincare(dtype=jnp.float64)
        key = jax.random.PRNGKey(0)
        k1, k2, k3 = jax.random.split(key, 3)
        x = jax.random.normal(k1, (4, 3)) * 0.3  # batch=4, in_dim=3
        x = jax.vmap(manifold.proj, in_axes=(0, None))(x, 1.0)
        z = jax.random.normal(k2, (5, 3)) * 0.1  # out_dim=5
        r = jax.random.normal(k3, (5, 1)) * 0.01

        result = manifold.compute_mlr_pp(x, z, r, c=1.0)
        assert result.shape == (4, 5)
        assert jnp.all(jnp.isfinite(result))
        assert result.dtype == jnp.float64

    def test_poincare_compute_mlr_pp_matches_geodesic_distance(self):
        """|logit| / (2‖z‖) equals the geodesic distance to the HNN++ hyperplane.

        Ground truth 0.915745 was obtained by brute-force minimisation of
        d(x, exp_q(s·w)) over the hyperplane through q = exp_0(r·ẑ) with normal
        a = PT_{0→q}(z), w ⊥ a (matches hypll / official HNN++; van Spengler's
        poincare-resnet has a λ-transcription bug giving 0.064 here).
        """
        manifold = Poincare(dtype=jnp.float64)
        x = jnp.array([[0.35, 0.42]])
        z = jnp.array([[0.7, -0.3]])
        r = jnp.array([[0.4]])

        logits = manifold.compute_mlr_pp(x, z, r, c=1.0)
        dist = jnp.abs(logits[0, 0]) / (2.0 * jnp.linalg.norm(z))
        assert jnp.allclose(dist, 0.915745, atol=1e-4)

    def test_poincare_compute_mlr_pp_zero_on_hyperplane(self):
        """The hyperplane base point q = exp_0(r·ẑ) lies on the decision
        boundary, so its logit must vanish. This discriminates the conformal
        factor from the buggy 2(1 - c‖x‖²) form at any curvature — the two only
        agree at the origin."""
        for c in (0.5, 1.0):
            manifold = Poincare(dtype=jnp.float64)
            z = jnp.array([[0.7, -0.3]])
            r = jnp.array([[0.4]])
            z_hat = z[0] / jnp.linalg.norm(z[0])
            q = manifold.expmap_0(r[0, 0] * z_hat, c)

            logit = manifold.compute_mlr_pp(q[None], z, r, c=c)
            assert jnp.allclose(logit[0, 0], 0.0, atol=1e-10)

    def test_hyperboloid_compute_mlr(self):
        manifold = Hyperboloid(dtype=jnp.float64)
        key = jax.random.PRNGKey(0)
        k1, k2, k3 = jax.random.split(key, 3)
        x = jax.random.normal(k1, (4, 4))  # batch=4, in_dim=4 (ambient)
        x = jax.vmap(manifold.proj, in_axes=(0, None))(x, 1.0)
        z = jax.random.normal(k2, (5, 3)) * 0.1  # out_dim=5, in_dim-1=3
        r = jax.random.normal(k3, (5, 1)) * 0.01

        result = manifold.compute_mlr(x, z, r, c=1.0)
        assert result.shape == (4, 5)
        assert jnp.all(jnp.isfinite(result))
        assert result.dtype == jnp.float64

    def test_proper_velocity_compute_mlr(self):
        manifold = ProperVelocity(dtype=jnp.float64)
        key = jax.random.PRNGKey(0)
        k1, k2, k3 = jax.random.split(key, 3)
        x = jax.random.normal(k1, (4, 3)) * 0.3  # batch=4, in_dim=3
        z = jax.random.normal(k2, (5, 3)) * 0.1  # out_dim=5, in_dim=3 (PV has no time coord)
        r = jax.random.normal(k3, (5, 1)) * 0.01

        result = manifold.compute_mlr(x, z, r, c=1.0)
        assert result.shape == (4, 5)
        assert jnp.all(jnp.isfinite(result))
        assert result.dtype == jnp.float64

    # -----------------------------------------------------------------------------------
    # The asinh argument is not clamped (see manifolds/hyperboloid._compute_mlr)
    #
    # The retired `smooth_clamp` bounded it at the running dtype's own `log(2/eps)`, ±16.6355
    # in float32 against ±36.7368 in float64, so the two dtypes returned different logits by
    # design and an overflowed point came back as a finite, plausible score.
    # -----------------------------------------------------------------------------------
    @pytest.mark.parametrize("c", [0.5, 1.0, 2.5])
    @pytest.mark.parametrize("model", ["hyperboloid", "poincare_pp", "pv"])
    def test_mlr_matches_the_closed_form_at_a_large_asinh_argument(self, model, c):
        """An asinh argument of 30 — past the retired float32 bound — is reported identically
        by a float32 and a float64 head, and equals the closed form.

        One hyperplane through the origin (``r = 0``, unit normal along ``e_0``) makes the
        argument exactly ``30`` by construction in all three models, so the expected logit has
        no free constants. Under the old bound the float32 arm returned ``asinh(16.6355)``.
        """
        arg = 30.0
        z_PD = jnp.array([[1.0, 0.0, 0.0]], dtype=jnp.float64)
        r_P1 = jnp.zeros((1, 1), dtype=jnp.float64)
        sqrt_c = float(jnp.sqrt(jnp.asarray(c, dtype=jnp.float64)))

        if model == "hyperboloid":
            x_s_D = jnp.array([arg / sqrt_c, 0.0, 0.0], dtype=jnp.float64)
            x_t = jnp.sqrt(1.0 / c + jnp.dot(x_s_D, x_s_D))
            x_BD = jnp.concatenate([x_t[None], x_s_D])[None]
            expected = float(jnp.arcsinh(arg) / sqrt_c)  # ‖z‖ = 1
            manifolds = (Hyperboloid(dtype=jnp.float32), Hyperboloid(dtype=jnp.float64))
            call = lambda m, x: m.compute_mlr(x, z_PD, r_P1, c)  # noqa: E731
        elif model == "poincare_pp":
            # asinh_arg = √c·λ(x)·x₀ with λ = 2/(1 - c‖x‖²); solve for x₀ on the ẑ axis.
            x0 = float((-1.0 + (1.0 + arg**2) ** 0.5) / (arg * sqrt_c))
            x_BD = jnp.array([[x0, 0.0, 0.0]], dtype=jnp.float64)
            expected = float(2.0 * jnp.arcsinh(arg) / sqrt_c)  # 2‖z‖·asinh(arg)/√c
            manifolds = (Poincare(dtype=jnp.float32), Poincare(dtype=jnp.float64))
            call = lambda m, x: m.compute_mlr_pp(x, z_PD, r_P1, c)  # noqa: E731
        else:
            x_BD = jnp.array([[arg / sqrt_c, 0.0, 0.0]], dtype=jnp.float64)
            expected = float(jnp.arcsinh(arg) / sqrt_c)  # (‖z‖/√c)·asinh(arg)
            manifolds = (ProperVelocity(dtype=jnp.float32), ProperVelocity(dtype=jnp.float64))
            call = lambda m, x: m.compute_mlr(x, z_PD, r_P1, c)  # noqa: E731

        assert float(call(manifolds[1], x_BD)[0, 0]) == pytest.approx(expected, rel=1e-12)
        assert float(call(manifolds[0], x_BD.astype(jnp.float32))[0, 0]) == pytest.approx(expected, rel=1e-5)

    @pytest.mark.parametrize("model", ["hyperboloid", "pv"])
    def test_mlr_logit_is_infinite_when_the_asinh_argument_overflows(self, model):
        """A point far enough that the float32 asinh argument overflows gives ``inf``, not a
        saturated finite score. That is the loud failure: the loss goes NaN instead of the head
        reporting a plausible margin for a point that has left the representable manifold.

        ``⟨x_s, z⟩ = 1e38 · 10`` overflows float32 while every other factor stays finite
        (``r = 0``, so the ``x_t·sinh(√c·r)`` term is exactly zero). The Poincaré HNN++ argument
        has no such case: it is bounded by the conformal factor of a ball point.
        """
        c = 1.0
        z_PD = jnp.array([[10.0, 0.0, 0.0]], dtype=jnp.float32)
        r_P1 = jnp.zeros((1, 1), dtype=jnp.float32)
        big = jnp.float32(1e38)

        if model == "hyperboloid":
            x_BD = jnp.array([[big, big, 0.0, 0.0]], dtype=jnp.float32)
            logits = Hyperboloid(dtype=jnp.float32).compute_mlr(x_BD, z_PD, r_P1, c)
        else:
            x_BD = jnp.array([[big, 0.0, 0.0]], dtype=jnp.float32)
            logits = ProperVelocity(dtype=jnp.float32).compute_mlr(x_BD, z_PD, r_P1, c)

        assert bool(jnp.isinf(logits[0, 0])), f"expected an infinite logit, got {logits}"
        assert not bool(jnp.isnan(logits[0, 0]))


# ---------------------------------------------------------------------------------------
# The precision split (hyperbolix.utils.precision)
#
# The geometry dots are pinned at HIGHEST, and so is the FGG layers' Minkowski product
# `x @ V`; the other layer weight GEMMs (`HyperboloidHTCLinear` below) pass no `precision` kwarg and follow
# JAX's own `jax_default_matmul_precision`. On CPU, DEFAULT and HIGHEST are the same arithmetic
# (there is no TF32 path), so the only way to observe the setting here is the lowered StableHLO
# — which is what the lowering tests below read.
# ---------------------------------------------------------------------------------------


def test_matmul_precision_stays_pinned_at_highest():
    """The geometry dots are not user-configurable."""
    assert MATMUL_PRECISION is jax.lax.Precision.HIGHEST


def _lower_htc_linear_forward():
    """Lower a jitted float32 HyperboloidHTCLinear forward and return the StableHLO text.

    The layer is constructed inside this helper on purpose: every site captures the precision
    when it is traced (and `nnx.Linear` already at construction), so the surrounding
    `jax.default_matmul_precision` context has to be entered before the model is built.
    """
    layer = HyperboloidHTCLinear(in_dim=9, out_dim=6, rngs=nnx.Rngs(0), param_dtype=jnp.float32)
    x_BAi = jnp.zeros((4, 9), dtype=jnp.float32).at[:, 0].set(1.0)  # origin, curvature 1
    return jax.jit(lambda a: layer(a, 1.0, c_out=1.0)).lower(x_BAi).as_text()


def test_default_lowering_leaves_the_layer_gemm_at_the_jax_default_precision():
    """`HyperboloidHTCLinear`'s weight GEMM carries no `precision` kwarg, so it lowers at DEFAULT."""
    text = _lower_htc_linear_forward()
    assert "precision = [DEFAULT, DEFAULT]" in text
    assert "HIGHEST" not in text


def test_jax_default_matmul_precision_context_reaches_the_layer_gemm():
    """`jax.default_matmul_precision("highest")` is the supported way to force full float32."""
    with jax.default_matmul_precision("highest"):
        text = _lower_htc_linear_forward()
    assert "precision = [HIGHEST, HIGHEST]" in text


def _lower_fgg_forward(layer_name):
    """Lower a jitted float32 `HyperboloidFGGLinear` or `HyperboloidFGGConv2D` forward and return the StableHLO text.

    As in `_lower_htc_linear_forward`, the layer is built here so that the caller's
    `jax.default_matmul_precision` context is the one the trace sees.
    """
    if layer_name == "HyperboloidFGGLinear":
        linear = HyperboloidFGGLinear(in_dim=9, out_dim=5, rngs=nnx.Rngs(0), param_dtype=jnp.float32, init_gain=1.0)
        x_BAi = jnp.zeros((4, 9), dtype=jnp.float32).at[:, 0].set(1.0)  # origin, curvature 1
        return jax.jit(lambda a: linear(a, 1.0)).lower(x_BAi).as_text()
    conv = HyperboloidFGGConv2D(
        in_channels=5,
        out_channels=7,
        kernel_size=3,
        rngs=nnx.Rngs(0),
        param_dtype=jnp.float32,
        init_gain=1.0,
        dtype=jnp.float32,
    )
    x_BHWC = jnp.zeros((2, 6, 6, 5), dtype=jnp.float32).at[..., 0].set(1.0)  # origin map, curvature 1
    return jax.jit(lambda a: conv(a, 1.0)).lower(x_BHWC).as_text()


@pytest.mark.parametrize("layer_name", ["HyperboloidFGGLinear", "HyperboloidFGGConv2D"])
def test_fgg_minkowski_product_lowers_at_highest_with_the_jax_default_unset(layer_name):
    """`HyperboloidFGGLinear` and `HyperboloidFGGConv2D` pin their `x @ V` at HIGHEST instead of following the JAX default.

    The Minkowski metric is absorbed into `V`, so the Lorentz cancellation happens inside this one
    product; the float64 replay of a trained network that led to the pin is described in
    `hyperbolix.utils.precision`. TF32 does not exist on CPU, so no numeric test can tell the two
    precisions apart here, and the check is on the graph. `HyperboloidFGGLinear`'s product is its only
    `dot_general`. `HyperboloidFGGConv2D` computes the product of the HCat-ed patches with `V` as one
    convolution of the spatial map (since 1.7; the patch tensor is gone): that convolution is the
    layer's only product, and it is pinned, so no product on points runs at the default precision.
    """
    with jax.default_matmul_precision(None):  # unset, whatever JAX_DEFAULT_MATMUL_PRECISION says
        text = _lower_fgg_forward(layer_name)
    dot_precisions = re.findall(r"stablehlo\.dot_general\b[^\n]*\bprecision = \[([A-Z, ]+)\]", text)
    conv_precisions = re.findall(
        r"stablehlo\.convolution\b[^\n]*\bprecision_config = \[#stablehlo<precision (\w+)>, #stablehlo<precision (\w+)>\]",
        text,
    )
    assert len(dot_precisions) == text.count("stablehlo.dot_general")  # no dot_general went unread
    assert len(conv_precisions) == text.count("stablehlo.convolution")  # no convolution went unread
    if layer_name == "HyperboloidFGGLinear":
        assert dot_precisions == ["HIGHEST, HIGHEST"]
        assert conv_precisions == []
    else:
        assert dot_precisions == []
        assert conv_precisions == [("HIGHEST", "HIGHEST")]


@pytest.mark.parametrize("transform", ["value_and_grad", "vmap_over_parameters"])
def test_fgg_conv2d_backward_and_grouped_convolutions_lower_at_highest(transform):
    """The pin reaches the convolutions that autodiff and a vmap over parameter sets derive.

    `HyperboloidFGGConv2D`'s product is one pinned convolution; its transposes (the gradients in the input and
    in `V`) and the grouped convolution of a vmap over stacked parameters are new convolutions that
    must inherit the pin, or the backward pass or a population of agents would run `x @ V` at the
    JAX default (TF32 on Ampere/Hopper). Every convolution in the lowered graph is HIGHEST and no
    product on points is a `dot_general`.
    """
    manifold = Hyperboloid(dtype=jnp.float32)
    x_BHWC = jnp.zeros((2, 6, 6, 5), dtype=jnp.float32).at[..., 0].set(1.0)  # origin map, curvature 1
    with jax.default_matmul_precision(None):  # unset, whatever JAX_DEFAULT_MATMUL_PRECISION says
        if transform == "value_and_grad":
            conv = HyperboloidFGGConv2D(
                in_channels=5,
                out_channels=7,
                kernel_size=3,
                rngs=nnx.Rngs(0),
                param_dtype=jnp.float32,
                init_gain=1.0,
                dtype=manifold.dtype,
            )
            graphdef, params = nnx.split(conv)

            def loss(params, x):
                return jnp.sum(nnx.merge(graphdef, params)(x, 1.0)[..., 1:] ** 2)

            text = jax.jit(jax.value_and_grad(loss, argnums=(0, 1))).lower(params, x_BHWC).as_text()
            expected_count = 3  # forward, gradient in the input, gradient in V
        else:
            convs = [
                HyperboloidFGGConv2D(
                    in_channels=5,
                    out_channels=7,
                    kernel_size=3,
                    rngs=nnx.Rngs(s),
                    param_dtype=jnp.float32,
                    init_gain=1.0,
                    dtype=manifold.dtype,
                )
                for s in range(3)
            ]
            graphdef = nnx.split(convs[0])[0]
            stacked = jax.tree.map(lambda *a: jnp.stack(a), *[nnx.split(m)[1] for m in convs])
            apply = jax.vmap(lambda p, x: nnx.merge(graphdef, p)(x, 1.0), in_axes=(0, None))
            text = jax.jit(apply).lower(stacked, x_BHWC).as_text()
            expected_count = 1  # one grouped convolution
    conv_precisions = re.findall(
        r"stablehlo\.convolution\b[^\n]*\bprecision_config = \[#stablehlo<precision (\w+)>, #stablehlo<precision (\w+)>\]",
        text,
    )
    assert len(conv_precisions) == text.count("stablehlo.convolution") == expected_count
    assert all(p == ("HIGHEST", "HIGHEST") for p in conv_precisions)
    assert "stablehlo.dot_general" not in text
