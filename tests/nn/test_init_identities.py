"""Identities of the radius-at-initialization theory on the library's linear layers.

Source: hyperbolix-icml, ``paper/sections/3b_initialization.tex`` (Proposition ``prop:init``) and
``paper/appendix/G_initialization.tex`` (``prop:init-linear``, ``prop:init-hyperplane``,
``lem:init-ball``), register rows IN1 and IN2. Notation as in the paper: a point ``x`` of the
hyperboloid with curvature ``-c`` has space part ``x_s``, time coordinate ``x_t`` and radius ``r_x``,
and ``s(x) = sinh²(√c·r_x) = c‖x_s‖²``. A layer with weight rows ``w_k`` and zero bias maps ``x`` to
``y`` and sets ``y_t = √(1/c + ‖y_s‖²)``.

- Space-linear layer ``y_s = φ(W x_s)``: ``FGGLinear``, ``W = kernelᵀ``.
- Ambient-linear layer ``y_s = φ(W x)``: ``HTCLinear`` (``c_out = c_in``), ``W = kernelᵀ``, and
  ``HypLinearHyperboloidFHCNN(normalize=False)``, ``W = kernel[1:]``. Only ``φ`` = identity:
  ``HTCLinear`` has no activation, and FHCNN applies its ``activation`` to the input, before the
  matrix, which is not the paper's layer.
- Hyperplane layer ``√c·y_{s,k} = sinh(‖w_k‖·asinh(t_k))``, ``t_k = √c⟨x_s, ŵ_k⟩``:
  ``HypLinearHyperboloidPLFC``, ``w_k = kernel[k]``, while its clip is inactive,
  ``‖w_k‖·|asinh(t_k)| ≤ v_max``.
- The fully connected layer of Shimizu et al. on the Poincaré ball, ``HypLinearPoincarePP`` with
  kernel rows ``z_k``, is the hyperplane layer with rows ``w_k = 2 z_k`` (``lem:init-ball``).

Up to the section "Default inits", the theory's weights are written into each layer's ``kernel`` and
``bias`` after construction, and no default is used. The last section checks the default inits as the
constructors draw them: the stored row norms, the gains, and the identities above on the drawn kernels.
Everything runs in float64 unless a test names another parameter dtype.

Dimension key: N weight draws  B input points  D input space dim  O output space dim
               A ambient dim (D + 1)  V length of the vector W multiplies (D or A)  P pairs of points
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from hyperbolix.manifolds import Hyperboloid, Poincare
from hyperbolix.nn import (
    HyperboloidFGGConv2D,
    HyperboloidFGGLinear,
    HyperboloidFHCNNLinear,
    HyperboloidHTCLinear,
    HyperboloidPLFCLinear,
    PoincarePPConv2D,
    PoincarePPLinear,
)

F64 = jnp.float64
EPS64 = float(np.finfo(np.float64).eps)
HYPERBOLOID = Hyperboloid(dtype=F64)
POINCARE = Poincare(dtype=F64)

# Monte Carlo comparisons: the mean over N_DRAWS independent weight draws must lie within Z_MAX
# standard errors (sample standard deviation / √N_DRAWS) of the stated expectation. A correct
# identity fails one two-sided comparison with probability 2·Φ(-4.5) = 6.8e-6, and one of the file's
# 360 comparisons with probability about 0.2 %; the seeds are fixed, so every run gives the same outcome.
N_DRAWS = 20_000
Z_MAX = 4.5
V_MAX = 10.0  # HypLinearHyperboloidPLFC's default clip on √c·score
CURVATURES = (1.0, 0.3, 2.5)
GAIN_CURVATURES = (1.0, 0.3)
GAIN_RADII = (0.5, 2.0, 5.0)
GAIN_WIDTHS = ((5, 7), (9, 3))  # (d_in, d_out) space dims; d_in ≠ d_out, so a gain written with d_in fails
HYPERPLANE_WIDTHS = ((5, 7), (12, 4))
SIGMA_FREE = 0.37  # a standard deviation tied to no width


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _hyperboloid_points(rng: np.random.Generator, dim: int, radii, c: float) -> np.ndarray:
    """Points at the given radii with uniformly distributed directions, shape (B, A) = (len(radii), dim + 1)."""
    u_BD = rng.standard_normal((len(radii), dim))
    u_BD /= np.linalg.norm(u_BD, axis=1, keepdims=True)
    a_B1 = math.sqrt(c) * np.asarray(radii, dtype=np.float64)[:, None]
    return np.concatenate([np.cosh(a_B1), np.sinh(a_B1) * u_BD], axis=1) / math.sqrt(c)


def _to_ball(x_BA: np.ndarray, c: float) -> np.ndarray:
    """The isometry of ``lem:init-ball``, ``p = x_s / (1 + √c·x_t)``: (B, A) -> (B, D)."""
    return x_BA[:, 1:] / (1.0 + math.sqrt(c) * x_BA[:, :1])


def _ball_space_part(p_BD: np.ndarray, c: float) -> np.ndarray:
    """Space part of the hyperboloid image of a ball point, ``λ_p·p = 2p / (1 - c‖p‖²)`` (proof of ``lem:init-ball``)."""
    return 2.0 * p_BD / (1.0 - c * np.sum(p_BD**2, axis=1, keepdims=True))


def _s(y: np.ndarray, c: float) -> np.ndarray:
    """``s(y) = c‖y_s‖²`` of hyperboloid points (..., A) -> (...)."""
    return c * np.sum(np.asarray(y)[..., 1:] ** 2, axis=-1)


def _draw(rng: np.random.Generator, shape: tuple[int, ...], sigma: float, kind: str) -> np.ndarray:
    """Independent entries, symmetric about zero with variance sigma²: normal, or uniform on [-sigma√3, sigma√3]."""
    if kind == "gauss":
        return sigma * rng.standard_normal(shape)
    bound = sigma * math.sqrt(3.0)
    return rng.uniform(-bound, bound, shape)


def _unit_rows(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Rows whose directions are uniformly distributed on the unit sphere, shape (..., O, D)."""
    g = rng.standard_normal(shape)
    return g / np.linalg.norm(g, axis=-1, keepdims=True)


@functools.partial(jax.jit, static_argnums=0)
def _apply_jit(graphdef: nnx.GraphDef, state: nnx.State, kernel_N: jax.Array, x: jax.Array, c: jax.Array) -> jax.Array:
    def one(kernel: jax.Array, state: nnx.State) -> jax.Array:
        # `state` enters the vmap as an argument, so `merge` builds Variables this trace may update.
        model = nnx.merge(graphdef, state)
        model.kernel[...] = kernel  # type: ignore[attr-defined]
        return model(x, c)  # type: ignore[operator]

    return jax.vmap(one, in_axes=(0, None))(kernel_N, state)


def _apply(layer: nnx.Module, kernel_N: np.ndarray, x: np.ndarray, c: float) -> np.ndarray:
    """The layer with zero bias and each of the N kernels written into it, applied to ``x``: (N, B, ...).

    One compilation per layer configuration and shape; ``c`` is traced, so a new curvature does not
    recompile.
    """
    layer.bias[...] = jnp.zeros_like(layer.bias[...])  # type: ignore[attr-defined]
    graphdef, state = nnx.split(layer)
    out = _apply_jit(graphdef, state, jnp.asarray(kernel_N, dtype=F64), jnp.asarray(x, dtype=F64), jnp.asarray(c, dtype=F64))
    return np.asarray(out)


@jax.jit
def _pairwise_hyperboloid_dist(x_PA: jax.Array, y_PA: jax.Array, c: jax.Array) -> jax.Array:
    return jax.vmap(HYPERBOLOID.dist, in_axes=(0, 0, None))(x_PA, y_PA, c)


@jax.jit
def _pairwise_poincare_dist(x_PD: jax.Array, y_PD: jax.Array, c: jax.Array) -> jax.Array:
    return jax.vmap(POINCARE.dist, in_axes=(0, 0, None))(x_PD, y_PD, c)


def _pairwise(dist_fn, pts_BX: np.ndarray, c: float) -> np.ndarray:
    """Library distances of all pairs i < j of the B points, shape (P,) = (B·(B-1)/2,)."""
    i, j = np.triu_indices(pts_BX.shape[0], k=1)
    return np.asarray(dist_fn(jnp.asarray(pts_BX[i]), jnp.asarray(pts_BX[j]), jnp.asarray(c, dtype=F64)))


def _assert_mean(samples_N: np.ndarray, stated: float, label: str, *, one_sided: bool = False) -> None:
    """Sample mean within Z_MAX standard errors of ``stated`` (one-sided: not more than Z_MAX above it)."""
    n = samples_N.shape[0]
    mean = float(np.mean(samples_N))
    se = float(np.std(samples_N, ddof=1)) / math.sqrt(n)
    z = (mean - stated) / se
    ok = z <= Z_MAX if one_sided else abs(z) <= Z_MAX
    assert ok, f"{label}: mean {mean:.6g}, stated {stated:.6g}, z = {z:.2f} (SE {se:.3g}, N = {n})"


def _plfc(d_in: int, d_out: int) -> HyperboloidPLFCLinear:
    """PLFC from ``d_in`` to ``d_out`` space dims, default ``v_max`` (10), float64 parameters."""
    return HyperboloidPLFCLinear(
        in_dim=d_in + 1,
        out_dim=d_out + 1,
        rngs=nnx.Rngs(0),
        param_dtype=F64,
        input_space="manifold",
        init="reference",
        init_scale=0.02,
        dtype=HYPERBOLOID.dtype,
    )


def _poincare_pp(d_in: int, d_out: int) -> PoincarePPLinear:
    """``HypLinearPoincarePP`` from ``d_in`` to ``d_out`` dims, float64 parameters."""
    return PoincarePPLinear(
        in_dim=d_in,
        out_dim=d_out,
        rngs=nnx.Rngs(0),
        param_dtype=F64,
        input_space="manifold",
        init="fan_in",
        dtype=POINCARE.dtype,
    )


def _hyperplane_scores(x_BA: np.ndarray, w_OD: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """``t_k = √c⟨x_s, ŵ_k⟩`` (B, O) and the row norms ``‖w_k‖`` (O,)."""
    a_O = np.linalg.norm(w_OD, axis=1)
    return math.sqrt(c) * x_BA[:, 1:] @ (w_OD / a_O[:, None]).T, a_O


def _assert_clip_inactive(t_BO: np.ndarray, a_O: np.ndarray) -> None:
    """Precondition of every PLFC identity here: ``‖w_k‖·|asinh(t_k)| ≤ v_max`` for every row and point."""
    worst = float(np.max(a_O * np.abs(np.arcsinh(t_BO))))
    assert worst <= V_MAX, f"test input outside the regime of the theory: max ‖w_k‖·|asinh t_k| = {worst:.3f} > {V_MAX}"


# --------------------------------------------------------------------------------------------------
# Space-linear and ambient-linear layers (prop:init-linear; main text prop:init (i))
# --------------------------------------------------------------------------------------------------

_LINEAR_LAYERS = ("FGGLinear", "FGGLinear-ReLU", "HTCLinear", "FHCNN")


def _linear_layer(name: str, d_in: int, d_out: int):
    """The layer, its kernel shape, ``W`` as a function of the kernel, and the vector ``v`` that ``W`` multiplies."""
    rngs = nnx.Rngs(0)
    if name.startswith("FGGLinear"):
        activation = jax.nn.relu if name.endswith("ReLU") else None
        layer = HyperboloidFGGLinear(
            in_dim=d_in + 1, out_dim=d_out + 1, rngs=rngs, activation=activation, param_dtype=F64, init_gain=1.0
        )
        return layer, (d_in, d_out), (lambda k: k.T), (lambda x: x[..., 1:])
    if name == "HTCLinear":
        layer = HyperboloidHTCLinear(in_dim=d_in + 1, out_dim=d_out + 1, rngs=rngs, param_dtype=F64)
        return layer, (d_in + 1, d_out), (lambda k: k.T), (lambda x: x)
    layer = HyperboloidFHCNNLinear(
        in_dim=d_in + 1,
        out_dim=d_out + 1,
        rngs=rngs,
        normalize=False,
        param_dtype=F64,
        input_space="manifold",
        init="reference",
        dtype=HYPERBOLOID.dtype,
    )
    return layer, (d_out + 1, d_in + 1), (lambda k: k[1:]), (lambda x: x)


@pytest.mark.parametrize("name", _LINEAR_LAYERS)
def test_linear_layers_compute_the_papers_layers(name):
    """With zero bias the layer is the paper's space-linear or ambient-linear layer.

    ``y_s = φ(W v)`` with ``v = x_s`` (``FGGLinear``, identity and ReLU) or ``v = x`` (``HTCLinear``,
    FHCNN with ``normalize=False``), and ``y_t = √(1/c + ‖y_s‖²)``; random kernels, c ∈ {1, 0.3, 2.5},
    radii 1e-3 to 6. Deterministic. Tolerance: float64 rounding of the product, 64·eps·(|W|·|v|) per
    space coordinate, and 16·eps relative on the time coordinate.
    """
    rng = np.random.default_rng([101, _LINEAR_LAYERS.index(name)])
    relu = name.endswith("ReLU")
    for d_in, d_out in ((5, 7), (12, 4)):
        layer, kernel_shape, w_of, v_of = _linear_layer(name, d_in, d_out)
        for c in CURVATURES:
            x_BA = _hyperboloid_points(rng, d_in, (1e-3, 0.5, 2.0, 6.0), c)
            kernel = rng.standard_normal(kernel_shape) * rng.uniform(0.2, 1.5) / math.sqrt(kernel_shape[0])
            y_BA = _apply(layer, kernel[None], x_BA, c)[0]
            W_OV, v_BV = w_of(kernel), v_of(x_BA)
            pre_BO = v_BV @ W_OV.T
            ref_BO = np.maximum(pre_BO, 0.0) if relu else pre_BO
            tol_BO = 64 * EPS64 * (np.abs(v_BV) @ np.abs(W_OV).T)
            err_BO = np.abs(y_BA[:, 1:] - ref_BO)
            assert np.all(err_BO <= tol_BO), f"{name}, c={c}: max space error / tolerance {np.max(err_BO / tol_BO):.2f}"
            time_ref_B = np.sqrt(1.0 / c + np.sum(y_BA[:, 1:] ** 2, axis=1))
            np.testing.assert_allclose(y_BA[:, 0], time_ref_B, rtol=16 * EPS64, err_msg=f"{name}, c={c}: time coordinate")


@pytest.mark.parametrize("kind", ["gauss", "uniform"])
@pytest.mark.parametrize("name", ["FGGLinear", "FGGLinear-ReLU"])
def test_space_linear_gain(name, kind):
    """``E[s(y)] = g·s(x)``, ``g = alpha·d_out·sigma²``, for ``FGGLinear`` with zero bias (``prop:init-linear``).

    ``alpha = 1`` (identity) or ``1/2`` (ReLU). Kernel entries independent, normal or uniform, with
    sigma² ∈ {1/(alpha·d_out) (g = 1; sigma² = 1/d_out is the variance of the default ``"fan_out"`` draw),
    2/d_in (He et al.), 0.37²}; c ∈ {1, 0.3}; (d_in, d_out) ∈ {(5, 7), (9, 3)}; s(x) of three points at
    radii 0.5, 2 and 5.

    Tolerance: per point, the mean of s(y) over N = 20,000 kernels lies within 4.5 standard errors
    (sample standard deviation / √N) of g·s(x). For normal weights this is a relative tolerance of
    4.5·√(2/d_out)/√N with the identity (1.7 % at d_out = 7, 2.6 % at d_out = 3) and 4.5·√(5/d_out)/√N
    with the ReLU (up to 4.1 %); uniform weights give a smaller spread. A gain written with alpha = 1 for the
    ReLU is off by 100 %, one written with d_in in place of d_out by 29 % or more.
    """
    rng = np.random.default_rng([202, 2 * name.endswith("ReLU") + (kind == "uniform")])
    alpha = 0.5 if name.endswith("ReLU") else 1.0
    for d_in, d_out in GAIN_WIDTHS:
        layer, kernel_shape, _, _ = _linear_layer(name, d_in, d_out)
        for c in GAIN_CURVATURES:
            x_BA = _hyperboloid_points(rng, d_in, GAIN_RADII, c)
            for sigma2 in (1.0 / (alpha * d_out), 2.0 / d_in, SIGMA_FREE**2):
                kernel_N = _draw(rng, (N_DRAWS, *kernel_shape), math.sqrt(sigma2), kind)
                s_y_NB = _s(_apply(layer, kernel_N, x_BA, c), c)
                g = alpha * d_out * sigma2
                for b, s_x in enumerate(_s(x_BA, c)):
                    label = f"{name}, {kind}, c={c}, d=({d_in},{d_out}), sigma²={sigma2:.4g}, s(x)={s_x:.4g}"
                    _assert_mean(s_y_NB[:, b], g * s_x, label)


@pytest.mark.parametrize("kind", ["gauss", "uniform"])
@pytest.mark.parametrize("name", ["HTCLinear", "FHCNN"])
def test_ambient_linear_gain(name, kind):
    """``E[s(y)] = g·(1 + 2 s(x))``, ``g = d_out·sigma²``, for the ambient-linear layers with zero bias.

    ``HTCLinear`` (``c_out = c_in``) and ``HypLinearHyperboloidFHCNN(normalize=False)``, identity
    (``prop:init-linear``, ambient-linear). Kernel entries independent, normal or uniform, with
    sigma² ∈ {the variance of the layer's default draw (``HTCLinear``: U(±√(3/(d_in+1))), sigma² = 1/(d_in+1);
    FHCNN: U(±0.02), sigma² = 0.02²/3, the row of Chen et al. in ``tab:init``), 2/(d_in+1) (He et al.),
    0.37²}; c ∈ {1, 0.3}; (d_in, d_out) ∈ {(5, 7), (9, 3)}; three points at radii 0.5, 2 and 5. FHCNN
    ignores the time row of its kernel when ``normalize=False``; it is drawn like the others.

    Tolerance: per point, the mean of s(y) over N = 20,000 kernels lies within 4.5 standard errors
    (sample standard deviation / √N) of g·(1 + 2 s(x)), a relative tolerance of 4.5·√(2/d_out)/√N for
    normal weights (1.7 % at d_out = 7, 2.6 % at d_out = 3). The space-linear value g·s(x) is smaller by
    the factor s/(1 + 2s) < 1/2 at every radius.
    """
    rng = np.random.default_rng([303, 2 * (name == "FHCNN") + (kind == "uniform")])
    for d_in, d_out in GAIN_WIDTHS:
        layer, kernel_shape, _, _ = _linear_layer(name, d_in, d_out)
        default_sigma2 = 1.0 / (d_in + 1) if name == "HTCLinear" else 0.02**2 / 3.0
        for c in GAIN_CURVATURES:
            x_BA = _hyperboloid_points(rng, d_in, GAIN_RADII, c)
            for sigma2 in (default_sigma2, 2.0 / (d_in + 1), SIGMA_FREE**2):
                kernel_N = _draw(rng, (N_DRAWS, *kernel_shape), math.sqrt(sigma2), kind)
                s_y_NB = _s(_apply(layer, kernel_N, x_BA, c), c)
                g = d_out * sigma2
                for b, s_x in enumerate(_s(x_BA, c)):
                    label = f"{name}, {kind}, c={c}, d=({d_in},{d_out}), sigma²={sigma2:.4g}, s(x)={s_x:.4g}"
                    _assert_mean(s_y_NB[:, b], g * (1.0 + 2.0 * s_x), label)


# --------------------------------------------------------------------------------------------------
# Hyperplane layers (prop:init-hyperplane, lem:init-ball; main text prop:init (ii))
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("widths", HYPERPLANE_WIDTHS)
def test_plfc_is_the_hyperplane_layer(widths):
    """``HypLinearHyperboloidPLFC`` with zero bias computes ``√c·y_{s,k} = sinh(‖w_k‖·asinh(t_k))``.

    The defining formula ``eq:init-hyperplane``, for rows of random norms 0.2 to 2.5, c ∈ {1, 0.3, 2.5}
    and radii 1e-3 to 4/√c, where the clip is inactive (asserted). Deterministic. Tolerance: 1e-12 times
    the largest output coordinate of each point, plus 1e-15 (float64 rounding of the dot product, the
    ``asinh`` and the ``sinh``).
    """
    d_in, d_out = widths
    rng = np.random.default_rng([404, d_in, d_out])
    layer = _plfc(d_in, d_out)
    for c in CURVATURES:
        x_BA = _hyperboloid_points(rng, d_in, np.array([1e-3, 0.5, 2.0, 4.0]) / math.sqrt(c), c)
        w_OD = _unit_rows(rng, (d_out, d_in)) * rng.uniform(0.2, 2.5, (d_out, 1))
        t_BO, a_O = _hyperplane_scores(x_BA, w_OD, c)
        _assert_clip_inactive(t_BO, a_O)
        y_BA = _apply(layer, w_OD[None], x_BA, c)[0]
        ref_BO = np.sinh(a_O * np.arcsinh(t_BO)) / math.sqrt(c)
        err_BO = np.abs(y_BA[:, 1:] - ref_BO)
        atol_B1 = 1e-12 * np.max(np.abs(ref_BO), axis=1, keepdims=True) + 1e-15
        assert np.all(err_BO <= atol_B1), f"c={c}: max error / tolerance {np.max(err_BO / atol_B1):.3f}"


@pytest.mark.parametrize("widths", HYPERPLANE_WIDTHS)
def test_unit_rows_act_linearly(widths):
    """Rows of norm one: ``y_s = W x_s`` (``prop:init-hyperplane`` (i)), for PLFC and the Poincaré PP layer.

    PLFC with rows ``w_k`` of norm one, c ∈ {1, 0.3, 2.5}, inputs at radii 1e-3 to 9.5/√c: the clip is
    inactive for √c·r_x ≤ v_max = 10, since ``|t_k| ≤ sinh(√c·r_x)`` (asserted). ``HypLinearPoincarePP``
    with ``z_k = w_k/2`` on the ball image ``p`` of ``x``: the space part ``2q/(1 - c‖q‖²)`` of its
    output's hyperboloid image equals ``W x_s`` (``lem:init-ball``). Deterministic. Tolerance:
    1e-12·(|W|·|x_s|) per coordinate for PLFC; 1e-10·(|W|·|x_s|) for the PP layer, whose ball chart
    costs a relative eps·λ_q ≈ eps·e^(√c·r) at the output.
    """
    d_in, d_out = widths
    rng = np.random.default_rng([505, d_in, d_out])
    plfc, pp = _plfc(d_in, d_out), _poincare_pp(d_in, d_out)
    for c in CURVATURES:
        x_BA = _hyperboloid_points(rng, d_in, np.array([1e-3, 0.5, 3.0, 6.0, 9.5]) / math.sqrt(c), c)
        w_OD = _unit_rows(rng, (d_out, d_in))
        t_BO, a_O = _hyperplane_scores(x_BA, w_OD, c)
        _assert_clip_inactive(t_BO, a_O)
        ref_BO = x_BA[:, 1:] @ w_OD.T
        scale_BO = np.abs(x_BA[:, 1:]) @ np.abs(w_OD).T

        y_BA = _apply(plfc, w_OD[None], x_BA, c)[0]
        err = np.max(np.abs(y_BA[:, 1:] - ref_BO) / scale_BO)
        assert err <= 1e-12, f"PLFC, c={c}: max error / (|W|·|x_s|) {err:.3e}"

        q_BO = _apply(pp, w_OD[None] / 2.0, _to_ball(x_BA, c), c)[0]
        err = np.max(np.abs(_ball_space_part(q_BO, c) - ref_BO) / scale_BO)
        assert err <= 1e-10, f"HypLinearPoincarePP, c={c}: max error / (|W|·|x_s|) {err:.3e}"


@pytest.mark.parametrize("widths", [(2, 1), (6, 6), (16, 4), (4, 16)])
def test_rows_of_norm_a_multiply_the_radius(widths):
    """Rows of norm ``a``: ``a√c·r_x - a·log(1/κ) ≤ √c·r_y ≤ a√c·r_x + log(1 + √d_out)`` (``prop:init-hyperplane`` (iii)).

    ``κ = max_k |⟨x̂_s, ŵ_k⟩|``. PLFC with zero bias; a ∈ {0.25, 0.5, 1, √2, 2}, c ∈ {1, 0.3, 2.5}, 200
    kernels with uniformly distributed row directions each, applied to four points at radii up to
    √c·r_x = min(8, 9.9/a), so that the clip is inactive (asserted). Deterministic inequalities, checked
    on r_y = asinh(√c‖y_s‖)/√c of the layer's output. Tolerance: 1e-12·max(1, |bound|) (float64 rounding).
    """
    d_in, d_out = widths
    rng = np.random.default_rng([606, d_in, d_out])
    layer = _plfc(d_in, d_out)
    for a in (0.25, 0.5, 1.0, math.sqrt(2.0), 2.0):
        for c in CURVATURES:
            x_BA = _hyperboloid_points(rng, d_in, rng.uniform(0.05, min(8.0, 9.9 / a), 4) / math.sqrt(c), c)
            dirs_NOD = _unit_rows(rng, (200, d_out, d_in))
            t_NBO = math.sqrt(c) * np.einsum("bd,nod->nbo", x_BA[:, 1:], dirs_NOD)
            _assert_clip_inactive(t_NBO, np.full(d_out, a))
            y_NBA = _apply(layer, a * dirs_NOD, x_BA, c)
            sqrt_c_norm_B = math.sqrt(c) * np.linalg.norm(x_BA[:, 1:], axis=1)
            a_in_B = np.arcsinh(sqrt_c_norm_B)  # √c·r_x
            a_out_NB = np.arcsinh(math.sqrt(c) * np.linalg.norm(y_NBA[..., 1:], axis=-1))  # √c·r_y
            kappa_NB = np.max(np.abs(t_NBO), axis=-1) / sqrt_c_norm_B
            lower_NB = a * a_in_B - a * np.log(1.0 / kappa_NB)
            upper_NB = a * a_in_B + np.log(1.0 + math.sqrt(d_out))
            slack_lo = a_out_NB - lower_NB + 1e-12 * np.maximum(1.0, np.abs(lower_NB))
            slack_up = upper_NB - a_out_NB + 1e-12 * np.maximum(1.0, np.abs(upper_NB))
            label = f"a={a:.4g}, c={c}"
            assert np.all(slack_lo >= 0.0), f"{label}: lower bound violated by {-np.min(slack_lo):.3e}"
            assert np.all(slack_up >= 0.0), f"{label}: upper bound violated by {-np.min(slack_up):.3e}"


@pytest.mark.parametrize("widths", GAIN_WIDTHS)
def test_rows_of_norm_a_contract_in_expectation(widths):
    """Rows of norm ``a ≤ 1`` with uniform directions: ``E[s(y)] ≤ a²·(d_out/d_in)·s(x)``, equality at ``a = 1``.

    ``prop:init-hyperplane`` (ii), PLFC with zero bias, a ∈ {0.3, 0.7, 1}, c ∈ {1, 0.3}, points at radii
    0.5 and 3 (clip inactive, asserted). Two checks. Per draw, the deterministic step of the proof,
    ``s(y) ≤ a²·Σ_k t_k²``, to a relative 1e-12. In expectation, the mean of s(y) over N = 20,000
    kernels lies within 4.5 standard errors (sample standard deviation / √N) of a²·(d_out/d_in)·s(x)
    for a = 1 (two-sided) and is not more than 4.5 standard errors above it for a < 1 (one-sided).
    """
    d_in, d_out = widths
    rng = np.random.default_rng([707, d_in, d_out])
    layer = _plfc(d_in, d_out)
    for c in GAIN_CURVATURES:
        x_BA = _hyperboloid_points(rng, d_in, (0.5, 3.0), c)
        s_x_B = _s(x_BA, c)
        for a in (0.3, 0.7, 1.0):
            dirs_NOD = _unit_rows(rng, (N_DRAWS, d_out, d_in))
            t_NBO = math.sqrt(c) * np.einsum("bd,nod->nbo", x_BA[:, 1:], dirs_NOD)
            _assert_clip_inactive(t_NBO, np.full(d_out, a))
            s_y_NB = _s(_apply(layer, a * dirs_NOD, x_BA, c), c)
            label = f"a={a}, c={c}"
            assert np.all(s_y_NB <= a**2 * np.sum(t_NBO**2, axis=-1) * (1.0 + 1e-12)), f"{label}: s(y) above a²·Σ t_k²"
            for b, s_x in enumerate(s_x_B):
                _assert_mean(s_y_NB[:, b], a**2 * d_out / d_in * s_x, f"{label}, s(x)={s_x:.4g}", one_sided=a < 1.0)


@pytest.mark.parametrize("widths", HYPERPLANE_WIDTHS)
def test_poincare_pp_is_the_hyperplane_layer_with_rows_2z(widths):
    """``HypLinearPoincarePP`` with rows ``z_k`` is the hyperplane layer with rows ``w_k = 2 z_k`` (``lem:init-ball``).

    For an input ``x`` with ball image ``p = x_s/(1 + √c·x_t)``, the PP output ``q`` equals the ball
    image of the output of ``HypLinearHyperboloidPLFC`` with kernel ``2Z``. Random rows of norm 0.05 to
    1.25 (``init="fan_in"`` has ``E‖z_k‖² = 1``, the default ``‖z_k‖ = 1/2``), c ∈ {1, 0.3, 2.5},
    radii 1e-3 to 4/√c, clip inactive (asserted). Deterministic. Tolerance: 1e-11 relative to ``1/√c``, the ball's radius.
    """
    d_in, d_out = widths
    rng = np.random.default_rng([808, d_in, d_out])
    plfc, pp = _plfc(d_in, d_out), _poincare_pp(d_in, d_out)
    for c in CURVATURES:
        x_BA = _hyperboloid_points(rng, d_in, np.array([1e-3, 0.5, 2.0, 4.0]) / math.sqrt(c), c)
        z_OD = _unit_rows(rng, (d_out, d_in)) * rng.uniform(0.05, 1.25, (d_out, 1))
        t_BO, a_O = _hyperplane_scores(x_BA, 2.0 * z_OD, c)
        _assert_clip_inactive(t_BO, a_O)
        y_BA = _apply(plfc, 2.0 * z_OD[None], x_BA, c)[0]
        q_BO = _apply(pp, z_OD[None], _to_ball(x_BA, c), c)[0]
        np.testing.assert_allclose(q_BO, _to_ball(y_BA, c), rtol=0.0, atol=1e-11 / math.sqrt(c), err_msg=f"c={c}")


def _points_with_close_pair(rng: np.random.Generator, dim: int, a_max: float, c: float) -> np.ndarray:
    """Six points at scaled radii √c·r up to ``a_max``, plus a seventh at distance about 1e-3 from the first."""
    x_BA = _hyperboloid_points(rng, dim, rng.uniform(0.0, a_max, 6) / math.sqrt(c), c)
    a0 = math.asinh(math.sqrt(c) * float(np.linalg.norm(x_BA[0, 1:])))
    u_D = x_BA[0, 1:] / np.linalg.norm(x_BA[0, 1:])
    u_D = u_D + 1e-3 / max(1.0, math.sinh(a0)) * rng.standard_normal(dim) / math.sqrt(dim)
    a1 = a0 + 5e-4
    close_A = np.concatenate([[math.cosh(a1)], math.sinh(a1) * u_D / np.linalg.norm(u_D)]) / math.sqrt(c)
    return np.concatenate([x_BA, close_A[None]], axis=0)


@pytest.mark.parametrize("d", [6, 16])
def test_orthogonal_rows_are_an_isometry(d):
    """An orthogonal ``W`` makes the hyperplane layer an isometry that fixes the origin (``prop:init-hyperplane`` (i)).

    PLFC with kernel ``Q`` (orthogonal; c ∈ {1, 0.3, 2.5}; radii up to 9.5/√c, clip inactive since
    ``|t_k| ≤ sinh(√c·r_x)``): ``y = (x_t, Q x_s)``, and the distance of every pair of outputs equals
    that of its inputs, among them a pair at distance about 1e-3. ``HypLinearPoincarePP`` with
    ``Z = Q/2`` on the ball images of such points (radii up to 6/√c) preserves every Poincaré distance,
    and ``Z = I/2`` (the initialization of van Spengler et al.) is the identity map. Deterministic.
    Tolerance on a distance: 1e3·eps·(1 + sinh(√c·r_i) + sinh(√c·r_j))/√c, the float64 storage floor of
    the two points; on coordinates, 1e-12 relative (PLFC) and 1e-10 relative to the ball radius 1/√c (PP).
    """
    rng = np.random.default_rng([909, d])
    plfc, pp = _plfc(d, d), _poincare_pp(d, d)
    for c in CURVATURES:
        q_DD, _ = np.linalg.qr(rng.standard_normal((d, d)))
        for layer_name, a_max in (("PLFC", 9.5), ("PP", 6.0)):
            x_BA = _points_with_close_pair(rng, d, a_max, c)
            a_B = np.arcsinh(math.sqrt(c) * np.linalg.norm(x_BA[:, 1:], axis=1))
            i, j = np.triu_indices(x_BA.shape[0], k=1)
            tol_P = 1e3 * EPS64 * (1.0 + np.sinh(a_B[i]) + np.sinh(a_B[j])) / math.sqrt(c)
            label = f"{layer_name}, c={c}"
            if layer_name == "PLFC":
                y_BA = _apply(plfc, q_DD[None], x_BA, c)[0]
                np.testing.assert_allclose(y_BA[:, 0], x_BA[:, 0], rtol=1e-12, err_msg=f"{label}: time coordinate")
                space_atol = 1e-12 * np.max(np.abs(x_BA[:, 1:]))
                np.testing.assert_allclose(y_BA[:, 1:], x_BA[:, 1:] @ q_DD.T, rtol=0, atol=space_atol, err_msg=label)
                d_in_P = _pairwise(_pairwise_hyperboloid_dist, x_BA, c)
                d_out_P = _pairwise(_pairwise_hyperboloid_dist, y_BA, c)
            else:
                p_BD = _to_ball(x_BA, c)
                q_BD = _apply(pp, q_DD[None] / 2.0, p_BD, c)[0]
                d_in_P = _pairwise(_pairwise_poincare_dist, p_BD, c)
                d_out_P = _pairwise(_pairwise_poincare_dist, q_BD, c)
                same_BD = _apply(pp, np.eye(d)[None] / 2.0, p_BD, c)[0]
                np.testing.assert_allclose(same_BD, p_BD, rtol=0, atol=1e-10 / math.sqrt(c), err_msg=f"{label}: Z = I/2")
            err_P = np.abs(d_out_P - d_in_P)
            assert np.all(err_P <= tol_P), f"{label}: max distance error / tolerance {np.max(err_P / tol_P):.3f}"


# --------------------------------------------------------------------------------------------------
# Default inits, as the constructors draw them (no kernel written)
# --------------------------------------------------------------------------------------------------

# Relative tolerance on a stored row norm: float32 rounding of the rescaled row (a few eps), and one
# rounding to the storage dtype for half-precision parameters.
_ROW_NORM_RTOL = {jnp.float64: 1e-14, jnp.float32: 1e-6, jnp.bfloat16: 2.0**-7}


def _row_norms(kernel) -> np.ndarray:
    return np.linalg.norm(np.asarray(kernel, dtype=np.float64), axis=-1)


@pytest.mark.parametrize("param_dtype", [jnp.float64, jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("widths", [(6, 4), (64, 64), (1, 3)])
def test_poincare_pp_default_rows_have_norm_half(widths, param_dtype):
    """``PoincarePPLinear``'s default init (``"row_norm"``) stores rows ``z_k`` of norm 1/2.

    Every row of the kernel the constructor draws, for float64, float32 and bfloat16 parameters; an
    ``init_scale`` sets the norm. Tolerance: ``_ROW_NORM_RTOL`` relative (rounding of the stored row).
    """
    d_in, d_out = widths
    for seed in range(3):
        layer = PoincarePPLinear(
            in_dim=d_in, out_dim=d_out, rngs=nnx.Rngs(seed), input_space="manifold", param_dtype=param_dtype
        )
        assert layer.kernel[...].dtype == param_dtype
        assert layer.kernel[...].shape == (d_out, d_in)
        np.testing.assert_allclose(_row_norms(layer.kernel[...]), 0.5, rtol=_ROW_NORM_RTOL[param_dtype], atol=0)
    scaled = PoincarePPLinear(
        in_dim=d_in, out_dim=d_out, rngs=nnx.Rngs(0), input_space="manifold", init_scale=0.3, param_dtype=param_dtype
    )
    np.testing.assert_allclose(_row_norms(scaled.kernel[...]), 0.3, rtol=_ROW_NORM_RTOL[param_dtype], atol=0)


def test_poincare_pp_fan_in_is_the_previous_draw():
    """``init="fan_in"`` draws ``N(0, 1/in_dim)`` from the layer's key, as the previous default did; others raise."""
    layer = PoincarePPLinear(in_dim=6, out_dim=4, rngs=nnx.Rngs(3), input_space="manifold", init="fan_in")
    key = nnx.Rngs(3).params()
    expected = jax.random.normal(key, (4, 6), dtype=jnp.float32) * (1.0 / jnp.sqrt(jnp.float32(6)))
    np.testing.assert_array_equal(np.asarray(layer.kernel[...]), np.asarray(expected))
    with pytest.raises(ValueError, match="init"):
        PoincarePPLinear(in_dim=6, out_dim=4, rngs=nnx.Rngs(0), input_space="manifold", init="xavier")


@pytest.mark.parametrize("param_dtype", [jnp.float64, jnp.float32, jnp.bfloat16])
def test_poincare_pp_conv_row_norm_rows_have_norm_half(param_dtype):
    """``PoincarePPConv2D(init="row_norm")`` stores kernel rows of norm 1/2, as ``PoincarePPLinear``'s default.

    Kernel ``(C_out, K²·C_in)``; ``init_scale`` sets the norm; the default stays ``"identity"``.
    Tolerance: ``_ROW_NORM_RTOL`` relative.
    """
    kw = dict(in_channels=3, out_channels=5, kernel_size=3, input_space="tangent", param_dtype=param_dtype)
    conv = PoincarePPConv2D(rngs=nnx.Rngs(0), init="row_norm", **kw)
    assert conv.kernel[...].shape == (5, 27)
    np.testing.assert_allclose(_row_norms(conv.kernel[...]), 0.5, rtol=_ROW_NORM_RTOL[param_dtype], atol=0)
    scaled = PoincarePPConv2D(rngs=nnx.Rngs(0), init="row_norm", init_scale=0.25, **kw)
    np.testing.assert_allclose(_row_norms(scaled.kernel[...]), 0.25, rtol=_ROW_NORM_RTOL[param_dtype], atol=0)
    identity = PoincarePPConv2D(rngs=nnx.Rngs(0), **kw)
    np.testing.assert_array_equal(np.asarray(identity.kernel[...], np.float64), 0.5 * np.eye(5, 27))


def _fgg(kind: str, activation=None, **kw):
    """``HyperboloidFGGLinear`` (6 -> 8 ambient) or ``HyperboloidFGGConv2D`` (4 -> 6 channels, 3x3) from seed 0."""
    if kind == "linear":
        return HyperboloidFGGLinear(in_dim=6, out_dim=8, rngs=nnx.Rngs(0), activation=activation, **kw)
    return HyperboloidFGGConv2D(in_channels=4, out_channels=6, kernel_size=3, rngs=nnx.Rngs(0), activation=activation, **kw)


@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_fgg_automatic_gain(kind):
    """``init_gain=None`` (the default) under ``"fan_out"`` is 1 without an activation and √2 with ``jax.nn.relu``,
    divided by √(kh·kw) in the convolution (3x3 here: 1/3 and √(2/9)).

    Compared bit for bit with the explicit gains; ``init_gain=1.0`` with a ReLU keeps the draw without a
    gain. Every other scheme (``"eye"``, the reference's ``"lorentz_kaiming"``, ``"kaiming"``, which
    already holds the ReLU factor, ``"xavier"``, ``"mlr"``) and weight normalization keep their own
    draw: there the automatic value is 1 for every activation.
    """
    area = 1 if kind == "linear" else 9
    k = lambda layer: np.asarray(layer.kernel[...])  # noqa: E731
    np.testing.assert_array_equal(k(_fgg(kind)), k(_fgg(kind, init_gain=(1.0 / area) ** 0.5)))
    np.testing.assert_allclose(k(_fgg(kind)), math.sqrt(1.0 / area) * k(_fgg(kind, init_gain=1.0)), rtol=1e-6)
    relu_auto, relu_one = k(_fgg(kind, jax.nn.relu)), k(_fgg(kind, jax.nn.relu, init_gain=1.0))
    np.testing.assert_array_equal(relu_auto, k(_fgg(kind, jax.nn.relu, init_gain=(2.0 / area) ** 0.5)))
    np.testing.assert_allclose(relu_auto, math.sqrt(2.0 / area) * relu_one, rtol=1e-6)
    assert not np.array_equal(relu_auto, relu_one)
    for act in (jax.nn.relu, jax.nn.gelu):
        for init in ("eye", "lorentz_kaiming", "kaiming", "xavier", "mlr"):
            np.testing.assert_array_equal(k(_fgg(kind, act, init=init)), k(_fgg(kind, init=init, init_gain=1.0)))
        wn_auto = _fgg(kind, act, use_weight_norm=True)
        wn_one = _fgg(kind, act, use_weight_norm=True, init_gain=1.0)
        np.testing.assert_array_equal(np.asarray(wn_auto.kernel_dir[...]), np.asarray(wn_one.kernel_dir[...]))


@pytest.mark.parametrize("kind", ["linear", "conv"])
@pytest.mark.parametrize("activation", [jax.nn.gelu, jnp.tanh, jax.nn.leaky_relu])
def test_fgg_automatic_gain_refuses_other_activations(kind, activation):
    """Any activation other than ``jax.nn.relu`` needs an explicit ``init_gain``; with one the layer builds."""
    with pytest.raises(ValueError, match="init_gain"):
        _fgg(kind, activation)
    assert _fgg(kind, activation, init_gain=1.0).kernel[...].shape == _fgg(kind, init_gain=1.0).kernel[...].shape


def _default_draws(build):
    """``f(seed, x, c)``: the outputs ``(N, B, ...)`` of N layers that ``build(rngs)`` draws from independent keys.

    Each layer keeps the kernel and bias its constructor drew (nothing is written into it); one
    compilation per layer configuration, ``c`` traced.
    """

    @jax.jit
    def run(keys_N, x, c):
        return jax.vmap(lambda key: build(nnx.Rngs(params=key))(x, c))(keys_N)

    def f(seed: int, x: np.ndarray, c: float) -> np.ndarray:
        keys_N = jax.random.split(jax.random.key(seed), N_DRAWS)
        return np.asarray(run(keys_N, jnp.asarray(x, dtype=F64), jnp.asarray(c, dtype=F64)))

    return f


@pytest.mark.parametrize("name", ["FGGLinear", "FGGLinear-ReLU"])
def test_fgg_default_init_preserves_the_radius_in_expectation(name):
    """``HyperboloidFGGLinear``'s default init keeps ``E[s(y)] = s(x)``, with and without a ReLU (``prop:init-linear``).

    Default ``init="fan_out"`` (variance ``init_gain²/d_out``), ``init_bias=0`` and ``init_gain=None``:
    1 without an activation, √2 with ``jax.nn.relu``, so ``g = alpha·d_out·sigma² = 1`` in both. N = 20,000
    layers from independent keys, c ∈ {1, 0.3}, (d_in, d_out) ∈ {(5, 7), (9, 3)}, radii 0.5, 2 and 5.
    Tolerance: per point, the mean of s(y) within 4.5 standard errors of s(x) (up to 4.1 % relative
    with the ReLU). The previous draw (gain 1 with the ReLU) halves the radius term: off by 50 %.
    """
    activation = jax.nn.relu if name.endswith("ReLU") else None
    rng = np.random.default_rng([1001, activation is not None])
    for d_in, d_out in GAIN_WIDTHS:
        draws = _default_draws(
            lambda rngs, d_in=d_in, d_out=d_out: HyperboloidFGGLinear(
                in_dim=d_in + 1, out_dim=d_out + 1, rngs=rngs, activation=activation, param_dtype=F64
            )
        )
        for c in GAIN_CURVATURES:
            x_BA = _hyperboloid_points(rng, d_in, GAIN_RADII, c)
            s_y_NB = _s(draws(int(rng.integers(2**31)), x_BA, c), c)
            for b, s_x in enumerate(_s(x_BA, c)):
                _assert_mean(s_y_NB[:, b], s_x, f"{name}, c={c}, d=({d_in},{d_out}), s(x)={s_x:.4g}")


@pytest.mark.parametrize("name", ["FGGConv2D", "FGGConv2D-ReLU"])
def test_fgg_conv_default_init_preserves_the_radius_in_expectation(name):
    """``HyperboloidFGGConv2D``'s default init keeps ``E[s(y)] = s(x)`` per pixel, with and without a ReLU.

    The convolution applies the space-linear layer to the HCat of its kh x kw window, whose ``s`` is the
    sum of the window's per-pixel ``s``. The automatic gain, 1/√(kh·kw) without an activation and
    √(2/(kh·kw)) with ``jax.nn.relu``, makes an output pixel's ``E[s(y)]`` the window's mean of
    ``s(x)``. Every pixel of an input map lies at one radius (directions drawn independently), so each
    output pixel's expectation is that pixel's ``s(x)``. ``padding="VALID"`` keeps every window inside
    the map, away from the origin padding at the border (the gain does not depend on the padding).
    N = 20,000 layers from independent keys, kernels 3x3 and 2x3, c ∈ {1, 0.3}, (d_in, d_out) ∈
    {(5, 7), (9, 3)}, radii 0.5, 2 and 5, 3x3 output pixels. Tolerance: per map, the mean over draws of
    the mean over output pixels within 4.5 standard errors of s(x). The linear layer's gain (1 and √2)
    multiplies the mean by the kernel area, 9 or 6.
    """
    activation = jax.nn.relu if name.endswith("ReLU") else None
    rng = np.random.default_rng([1003, activation is not None])
    for kh, kw in ((3, 3), (2, 3)):
        height, width = kh + 2, kw + 2  # 3x3 output pixels under VALID
        for d_in, d_out in GAIN_WIDTHS:
            draws = _default_draws(
                lambda rngs, d_in=d_in, d_out=d_out, kh=kh, kw=kw: HyperboloidFGGConv2D(
                    in_channels=d_in + 1,
                    out_channels=d_out + 1,
                    kernel_size=(kh, kw),
                    rngs=rngs,
                    padding="VALID",
                    activation=activation,
                    param_dtype=F64,
                )
            )
            for c in GAIN_CURVATURES:
                radii = np.repeat(GAIN_RADII, height * width)
                x_BHWA = _hyperboloid_points(rng, d_in, radii, c).reshape(len(GAIN_RADII), height, width, d_in + 1)
                s_y_NBHW = _s(draws(int(rng.integers(2**31)), x_BHWA, c), c)
                s_y_NB = s_y_NBHW.mean(axis=(2, 3))  # per draw: the mean over the output pixels
                for b, s_x in enumerate(_s(x_BHWA[:, 0, 0], c)):
                    _assert_mean(s_y_NB[:, b], s_x, f"{name}, {kh}x{kw}, c={c}, d=({d_in},{d_out}), s(x)={s_x:.4g}")


@pytest.mark.parametrize("widths", GAIN_WIDTHS)
def test_poincare_pp_default_init_is_the_unit_row_hyperplane_layer(widths):
    """``PoincarePPLinear``'s default rows of norm 1/2 give ``E[s(y)] = (d_out/d_in)·s(x)`` (``lem:init-ball``).

    Rows ``z_k`` of norm 1/2 are hyperplane rows ``w_k = 2 z_k`` of norm one, so
    ``prop:init-hyperplane`` (ii) holds with equality on the hyperboloid images: for the ball image
    ``p`` of ``x`` and the output ``q``, ``s(y) = c‖2q/(1 - c‖q‖²)‖²``. The radius is kept in
    expectation when ``d_in = d_out``. N = 20,000 layers from independent keys, c ∈ {1, 0.3}, radii 0.5
    and 3. Tolerance: per point, within 4.5 standard errors. The previous default, ``N(0, 1/d_in)``,
    has ``E‖2 z_k‖² = 4``: its mean is several times too large (4.8 times at s(x) = 0.27).
    """
    d_in, d_out = widths
    rng = np.random.default_rng([1002, d_in, d_out])
    draws = _default_draws(
        lambda rngs: PoincarePPLinear(in_dim=d_in, out_dim=d_out, rngs=rngs, input_space="manifold", param_dtype=F64)
    )
    for c in GAIN_CURVATURES:
        x_BA = _hyperboloid_points(rng, d_in, (0.5, 3.0), c)
        q_NBO = draws(int(rng.integers(2**31)), _to_ball(x_BA, c), c)
        s_y_NB = c * np.sum((2.0 * q_NBO / (1.0 - c * np.sum(q_NBO**2, axis=-1, keepdims=True))) ** 2, axis=-1)
        for b, s_x in enumerate(_s(x_BA, c)):
            _assert_mean(s_y_NB[:, b], d_out / d_in * s_x, f"c={c}, d=({d_in},{d_out}), s(x)={s_x:.4g}")


@pytest.mark.parametrize("param_dtype", [jnp.float64, jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("widths", [(5, 7), (64, 64), (1, 3)])
def test_plfc_default_rows_have_norm_one(widths, param_dtype):
    """``HyperboloidPLFCLinear``'s default init (``"row_norm"``) stores rows ``w_k`` of norm 1.

    Kernel ``(d_out, d_in)`` spatial, for float64, float32 and bfloat16 parameters; ``init_scale`` sets
    the norm. ``init="reference"`` is ``N(0, 0.02²)`` from the layer's key (the previous default).
    Tolerance: ``_ROW_NORM_RTOL`` relative.
    """
    d_in, d_out = widths
    kw = dict(in_dim=d_in + 1, out_dim=d_out + 1, input_space="manifold", param_dtype=param_dtype)
    for seed in range(3):
        kernel = HyperboloidPLFCLinear(rngs=nnx.Rngs(seed), **kw).kernel[...]
        assert kernel.dtype == param_dtype and kernel.shape == (d_out, d_in)
        np.testing.assert_allclose(_row_norms(kernel), 1.0, rtol=_ROW_NORM_RTOL[param_dtype], atol=0)
    scaled = HyperboloidPLFCLinear(rngs=nnx.Rngs(0), init_scale=0.5, **kw).kernel[...]
    np.testing.assert_allclose(_row_norms(scaled), 0.5, rtol=_ROW_NORM_RTOL[param_dtype], atol=0)
    reference = HyperboloidPLFCLinear(rngs=nnx.Rngs(4), init="reference", **kw).kernel[...]
    expected = 0.02 * jax.random.normal(nnx.Rngs(4).params(), (d_out, d_in), dtype=param_dtype)
    np.testing.assert_array_equal(np.asarray(reference, np.float64), np.asarray(expected, np.float64))
    with pytest.raises(ValueError, match="init"):
        HyperboloidPLFCLinear(rngs=nnx.Rngs(0), init="fan_in", **kw)


@pytest.mark.parametrize("widths", (*GAIN_WIDTHS, (6, 6)))
def test_plfc_default_init_is_the_unit_row_hyperplane_layer(widths):
    """``HyperboloidPLFCLinear``'s default rows of norm 1 give ``E[s(y)] = (d_out/d_in)·s(x)`` (``prop:init-hyperplane`` (ii)).

    On the kernels the constructor draws, with zero bias: N = 20,000 layers from independent keys,
    c ∈ {1, 0.3}, radii 0.5 and 3 (clip inactive: ``|asinh t_k| ≤ √c·r_x ≤ 3 < v_max``). Equal widths keep
    the radius in expectation. Tolerance: per point, within 4.5 standard errors. The previous default
    (``N(0, 0.02²)``, ``E‖w_k‖² = 0.0004·d_in``) shrinks s(y) by orders of magnitude.
    """
    d_in, d_out = widths
    rng = np.random.default_rng([1003, d_in, d_out])
    draws = _default_draws(
        lambda rngs: HyperboloidPLFCLinear(
            in_dim=d_in + 1, out_dim=d_out + 1, rngs=rngs, input_space="manifold", param_dtype=F64
        )
    )
    for c in GAIN_CURVATURES:
        x_BA = _hyperboloid_points(rng, d_in, (0.5, 3.0), c)
        s_y_NB = _s(draws(int(rng.integers(2**31)), x_BA, c), c)
        for b, s_x in enumerate(_s(x_BA, c)):
            _assert_mean(s_y_NB[:, b], d_out / d_in * s_x, f"c={c}, d=({d_in},{d_out}), s(x)={s_x:.4g}")


def _fhcnn(d_in: int, d_out: int, seed: int = 0, **kw) -> HyperboloidFHCNNLinear:
    """``HyperboloidFHCNNLinear`` from ``d_in`` to ``d_out`` space dims (kernel ``(d_out + 1, d_in + 1)``)."""
    return HyperboloidFHCNNLinear(in_dim=d_in + 1, out_dim=d_out + 1, rngs=nnx.Rngs(seed), input_space="manifold", **kw)


@pytest.mark.parametrize("param_dtype", [jnp.float64, jnp.float32, jnp.bfloat16])
def test_fhcnn_default_init_is_uniform_with_variance_one_over_spatial_out_dim(param_dtype):
    """``HyperboloidFHCNNLinear(normalize=False)`` draws its kernel from ``U(±√(3/(out_dim - 1)))`` by default.

    ``out_dim`` is the ambient output size, the kernel's row count; ``out_dim - 1`` is the number of spatial
    outputs (the time row is discarded). Checked on a 257 x 129 kernel: every entry inside the bound, the
    largest within 1 % of it, the variance ``1/(out_dim - 1)`` within 4.5 standard errors (sample standard
    deviation of the squared entries / √n), the mean within 4.5 standard errors of 0. At this size the bound
    and the variance cannot tell ``out_dim - 1`` from ``out_dim`` (0.4 %); ``test_fhcnn_default_init_ambient_gain``
    and ``test_new_default_draws_are_frozen`` do. ``normalize=True`` keeps ``U(-0.02, 0.02)``, as does
    ``init="reference"`` with ``normalize=False``: both equal the draw of the previous default bit for bit;
    the learnable ``scale`` still starts at ``init_sigmoid_scale``.
    """
    d_in, d_out = 128, 256
    out_dim = d_out + 1
    kernel = np.asarray(_fhcnn(d_in, d_out, param_dtype=param_dtype).kernel[...], dtype=np.float64)
    assert kernel.shape == (out_dim, d_in + 1)
    bound = math.sqrt(3.0 / d_out)
    assert np.max(np.abs(kernel)) <= bound * (1 + 2.0**-7) and np.max(np.abs(kernel)) >= 0.99 * bound
    n = kernel.size
    sq = kernel.ravel() ** 2
    assert abs(sq.mean() - 1.0 / d_out) <= Z_MAX * sq.std(ddof=1) / math.sqrt(n), sq.mean() * d_out
    assert abs(kernel.mean()) <= Z_MAX * kernel.std(ddof=1) / math.sqrt(n)

    previous = jax.random.uniform(nnx.Rngs(0).params(), (out_dim, d_in + 1), dtype=param_dtype, minval=-0.02, maxval=0.02)
    for layer in (
        _fhcnn(d_in, d_out, param_dtype=param_dtype, normalize=True, learnable_scale=True, init_sigmoid_scale=1.7),
        _fhcnn(d_in, d_out, param_dtype=param_dtype, init="reference"),
    ):
        np.testing.assert_array_equal(np.asarray(layer.kernel[...], np.float64), np.asarray(previous, np.float64))
    assert float(_fhcnn(2, 3, normalize=True, learnable_scale=True, init_sigmoid_scale=1.7).scale[...]) == pytest.approx(1.7)
    with pytest.raises(ValueError, match="init"):
        _fhcnn(2, 3, init="uniform")


@pytest.mark.parametrize("widths", GAIN_WIDTHS)
def test_fhcnn_default_init_ambient_gain(widths):
    """``E[s(y)] = g·(1 + 2 s(x))``, ``g = d_out·sigma² = 1``, on the default draws of FHCNN.

    ``HyperboloidFHCNNLinear(normalize=False)`` with its default kernel (variance ``1/d_out``, one over the
    spatial output count, ``out_dim = d_out + 1``) and zero bias, the ambient-linear layer of ``prop:init-linear``: N = 20,000
    layers from independent keys, c ∈ {1, 0.3}, radii 0.5, 2 and 5. Tolerance: per point, within 4.5
    standard errors. The previous default ``U(±0.02)`` has ``g = 0.02²·d_out/3``.
    """
    d_in, d_out = widths
    rng = np.random.default_rng([1004, d_in, d_out])
    draws = _default_draws(
        lambda rngs: HyperboloidFHCNNLinear(
            in_dim=d_in + 1, out_dim=d_out + 1, rngs=rngs, input_space="manifold", param_dtype=F64
        )
    )
    g = 1.0
    for c in GAIN_CURVATURES:
        x_BA = _hyperboloid_points(rng, d_in, GAIN_RADII, c)
        s_y_NB = _s(draws(int(rng.integers(2**31)), x_BA, c), c)
        for b, s_x in enumerate(_s(x_BA, c)):
            _assert_mean(s_y_NB[:, b], g * (1.0 + 2.0 * s_x), f"c={c}, d=({d_in},{d_out}), s(x)={s_x:.4g}")


def _rows_of_norm_recipe(seed: int, shape: tuple[int, int], norm: float, param_dtype) -> np.ndarray:
    """The ``"row_norm"`` draw spelled out: a float32 normal from the layer's key, rows divided by their norm, times norm."""
    g = jax.random.normal(nnx.Rngs(seed).params(), shape, dtype=jnp.float32)
    return np.asarray((norm * (g / jnp.linalg.norm(g, axis=-1, keepdims=True))).astype(param_dtype), np.float64)


@pytest.mark.parametrize("param_dtype", [jnp.float32, jnp.bfloat16])
def test_new_default_draws_are_frozen(param_dtype):
    """The 2.0 default draws equal their recipe bit for bit, so a change of key use, draw dtype or order fails.

    The golden 1.7 comparison pins only the previous schemes (``"fan_in"``, ``"identity"``, ``"reference"``);
    this test pins the new ones from the layer's own key, without stored PRNG bits: ``PoincarePPLinear``
    (rows of norm 1/2), ``PoincarePPConv2D(init="row_norm")``, ``HyperboloidPLFCLinear`` (rows of norm 1),
    and ``HyperboloidFHCNNLinear`` (``U(±√(3/(out_dim - 1)))`` drawn in float32, bound a Python float).
    """
    as64 = lambda a: np.asarray(a, np.float64)  # noqa: E731
    pp = PoincarePPLinear(in_dim=7, out_dim=5, rngs=nnx.Rngs(11), input_space="manifold", param_dtype=param_dtype)
    np.testing.assert_array_equal(as64(pp.kernel[...]), _rows_of_norm_recipe(11, (5, 7), 0.5, param_dtype))
    conv = PoincarePPConv2D(
        in_channels=3,
        out_channels=4,
        kernel_size=3,
        rngs=nnx.Rngs(12),
        input_space="tangent",
        init="row_norm",
        param_dtype=param_dtype,
    )
    np.testing.assert_array_equal(as64(conv.kernel[...]), _rows_of_norm_recipe(12, (4, 27), 0.5, param_dtype))
    plfc = HyperboloidPLFCLinear(in_dim=8, out_dim=6, rngs=nnx.Rngs(13), input_space="manifold", param_dtype=param_dtype)
    np.testing.assert_array_equal(as64(plfc.kernel[...]), _rows_of_norm_recipe(13, (5, 7), 1.0, param_dtype))
    fhcnn = _fhcnn(6, 8, seed=14, param_dtype=param_dtype)
    bound = (3.0 / 8) ** 0.5
    expected = jax.random.uniform(nnx.Rngs(14).params(), (9, 7), dtype=jnp.float32, minval=-bound, maxval=bound)
    np.testing.assert_array_equal(as64(fhcnn.kernel[...]), as64(expected.astype(param_dtype)))
