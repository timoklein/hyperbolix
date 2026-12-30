"""Poincaré ball linear layers: HNN (Ganea et al. 2018) and HNN++ (Shimizu et al. 2021).

Dimension key:
  B: batch size       I: input dimension
  O: output dimension
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds._mlr_common import _check_mlr_score_form
from hyperbolix.manifolds.hyperboloid import _asinhc
from hyperbolix.manifolds.poincare import Poincare

from ..optim import ManifoldParam
from ..utils.curvature import LearnableCurvature
from ..utils.math_utils import _pow2_divisor, floor_at, safe_sqrt
from ._helpers import init_dtype, normal_rows_of_norm, orthogonal_hyperplane_rows


class PoincareGaneaLinear(nnx.Module):
    """HNN fully connected layer on the Poincaré ball (Ganea et al. 2018).

    Kept to reproduce Ganea et al.; ``PoincarePPLinear`` supersedes it. The layer multiplies in the
    tangent space at the origin, maps the result to the ball and adds a manifold bias by Möbius
    addition. Its route through ``logmap_0``/``expmap_0`` is slower and less stable near the
    boundary than the HNN++ layer.

    Parameters
    ----------
    in_dim : int
        Input dimension.
    out_dim : int
        Output dimension.
    input_space : str
        ``"tangent"`` or ``"manifold"`` (ball points, mapped by ``logmap_0`` first). Static.
    c : float or LearnableCurvature
        Curvature tag of the manifold-valued ``bias``, which the Riemannian optimizer uses for its
        update. It must match the ``c`` passed at call time, or the optimizer silently applies the
        wrong correction. For a learnable curvature pass the ``LearnableCurvature`` module itself
        (``c=self.curvature``); any other callable raises ``TypeError``.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32). The bias's ``ManifoldParam`` tag
        computes in this dtype promoted to at least float32, so a Riemannian optimizer updates a
        half-precision bias in float32.

    References
    ----------
    Octavian-Eugen Ganea, Gary Bécigneul, and Thomas Hofmann. "Hyperbolic neural networks."
        Advances in neural information processing systems 31 (2018).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        c: float | jax.Array | LearnableCurvature,
        rngs: nnx.Rngs,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype

        # std = 1/sqrt(fan_in) keeps the outputs off the ball boundary.
        std = (1.0 / jnp.sqrt(jnp.asarray(in_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std)
        # Small random manifold bias, away from the origin.
        self.bias = ManifoldParam(
            jax.random.normal(rngs.params(), (out_dim,), dtype=param_dtype) * 0.01,
            manifold=Poincare(dtype=jnp.promote_types(param_dtype, jnp.float32)),
            c=c,
        )

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Apply the layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input, tangent vectors or ball points as set by ``input_space``.
        c : float
            Curvature.

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Points on the Poincaré ball.
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))

        bias_O = manifold.proj(self.bias[...], c)

        if self.input_space == "manifold":
            x_BI = jax.vmap(manifold.logmap_0, in_axes=(0, None), out_axes=0)(x, c)
        else:
            x_BI = manifold._cast(x)  # the compute dtype decides, as logmap_0's output does

        # In the compute dtype: float64 weights must not promote a float32 layer, and a float64 layer
        # must not round its kernel to float32.
        kernel_OI = manifold._cast(self.kernel[...])
        # Layer weight GEMM at JAX's default precision (TF32 on Ampere/Hopper).
        x_BO = jnp.einsum("bi,oi->bo", x_BI, kernel_OI)  # (B, I) @ (I, O) -> (B, O)

        x_BO = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BO, c)

        res_BO = jax.vmap(manifold.addition, in_axes=(0, None, None), out_axes=0)(x_BO, bias_O, c)
        return res_BO


def _poincare_sinh_lift(s_BO: Float[Array, "... out_dim"], c: float) -> Float[Array, "... out_dim"]:
    """Lift sinh values ``s`` to the ball: ``y = w / (1 + sqrt(1 + c‖w‖²))`` with ``w = s/√c``.

    Used by the Poincaré Busemann output map ``busemann_fc_poincare_output``, whose ``s`` is a clipped ``sinh``;
    the HNN++ layers lift from the score itself (``_poincare_sinh_lift_from_u``). Nothing large is squared, so the
    output stays finite and off the origin for every finite ``s``. Any leading shape ``(..., O)``.
    """
    # Written in s = √c·w with each row divided by D, the power of two at or below max(max|s|, 1):
    #     t = s·(1/D),   y = t / (√c·(1/D + sqrt(‖t‖² + 1/D²))).
    # Squaring w directly overflowed float32 once the sinh argument passed ~44 and returned exactly
    # the origin with a zero gradient. Here |t| < 2, so the plain sum of squares cannot overflow, the
    # radicand is at least (1/D)² > 0, and the denominator stays small (JAX's div JVP squares it).
    # Multiply by 1/D rather than divide by D: XLA folds (s/D)/X into s/(D·X), which overflows again.
    # D carries no gradient; at s = 0 the Jacobian dy/ds is exactly I/(2√c). Near the sinh clip the
    # backward's cotangent·(1/D) can be subnormal, and XLA:CPU flushes it to zero.
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=s_BO.dtype))
    one = jnp.asarray(1.0, dtype=s_BO.dtype)
    scale_B1 = jax.lax.stop_gradient(floor_at(jnp.max(jnp.abs(s_BO), axis=-1, keepdims=True), one))  # (..., 1)
    inv_divisor_B1 = one / _pow2_divisor(scale_B1)  # (..., 1), exact power of two in (0, 1]
    t_BO = s_BO * inv_divisor_B1  # exact unless subnormal (see above); max|t| in [1, 2) when D > 1
    # `sum(t²) + (1/D)²`, in the order `safe_hypot_norm` sums; its own rescale would be by 1 here.
    hyp_B1 = jnp.sqrt(jnp.sum(t_BO**2, axis=-1, keepdims=True) + inv_divisor_B1**2)  # (..., 1)
    denom_B1 = inv_divisor_B1 + hyp_B1  # (..., 1)
    return t_BO / (sqrt_c * denom_B1)  # (..., 1) broadcasts over (..., O)


def _rescaled_sinh(u_BO: Float[Array, "... out_dim"]) -> tuple[Array, Array, Array]:
    """``(s̃, alpha, M)`` with ``s̃ = 2e^{-M}·sinh(u) = e^{u-M} - e^{-u-M}``, ``alpha = 2e^{-M}``, ``M = max|u|`` per row.

    ``s̃/alpha = sinh(u)`` exactly, but ``|s̃| <= 1`` and ``alpha <= 2`` for every finite ``u``: the lift
    and its ``logmap_0`` are homogeneous in ``(s, 1)``, so they can be evaluated on ``(s̃, alpha)``
    without ever forming ``sinh(u)``, which overflows float32 past ``|u| ≈ 89`` and which
    ``math_utils.sinh`` clips at ±88.72 (bending the output direction toward the diagonal and
    zeroing the gradient there). ``M`` carries no gradient; the identity holds for any ``M``.

    Each entry is ``sign(u)·e^{|u|-M}·(1 - e^{-2|u|})``: one ``exp`` and one ``expm1``, both of
    non-positive arguments, and no cancellation near ``u = 0``. The sign and ``|u|`` are ``where``
    selections, so the derivative at ``u = 0`` is the true ``2e^{-M}`` (``jnp.abs`` would give 0).
    A non-finite entry makes ``M`` non-finite and the whole row NaN.
    """
    m_B1 = jax.lax.stop_gradient(jnp.max(jnp.abs(u_BO), axis=-1, keepdims=True))  # (..., 1)
    pos_BO = u_BO >= 0
    sign_BO = jnp.where(pos_BO, 1.0, -1.0).astype(u_BO.dtype)
    abs_u_BO = sign_BO * u_BO  # |u|, with derivative sign(u)·1 even at u = 0
    s_tilde_BO = sign_BO * jnp.exp(abs_u_BO - m_B1) * -jnp.expm1(-2.0 * abs_u_BO)  # (..., O), |s̃| <= 1
    alpha_B1 = 2.0 * jnp.exp(-m_B1)  # (..., 1), in (0, 2]; underflows to 0 for M past ~104 (float32)
    return s_tilde_BO, alpha_B1, m_B1


def _poincare_sinh_lift_from_u(u_BO: Float[Array, "... out_dim"], c: float) -> Float[Array, "... out_dim"]:
    """``_poincare_sinh_lift`` of ``s = sinh(u)``, evaluated on ``u`` without forming ``sinh(u)``.

    ``√c·y = s/(1 + sqrt(1 + ‖s‖²)) = s̃/(alpha + sqrt(alpha² + ‖s̃‖²))`` with ``(s̃, alpha)`` from
    ``_rescaled_sinh``, so the direction of ``y`` is exact for every finite score row, however large
    (``alpha`` underflows to 0 and ``y`` lands on the direction ``s̃/‖s̃‖``). The Jacobian ``dy/du`` at ``u = 0``
    is exactly ``I/(2√c)``. ``|s̃| <= 1``, so the plain sum of squares cannot overflow, and the radicand is at
    least ``alpha² + (1 - e^{-2M})²`` > 0, so the ``sqrt`` needs no guard. A non-finite score gives a NaN row.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=u_BO.dtype))
    s_tilde_BO, alpha_B1, _ = _rescaled_sinh(u_BO)
    hyp_B1 = jnp.sqrt(jnp.sum(s_tilde_BO**2, axis=-1, keepdims=True) + alpha_B1**2)  # (..., 1)
    return s_tilde_BO / (sqrt_c * (alpha_B1 + hyp_B1))  # (..., 1) broadcasts over (..., O)


def _poincare_sinh_logmap_0_from_u(u_BO: Float[Array, "... out_dim"], c: float) -> Float[Array, "... out_dim"]:
    """``logmap_0(_poincare_sinh_lift(sinh(u)))`` without the ball point: ``asinh(‖s‖)/(2√c‖s‖)·s``.

    With ``‖s‖ = sinh(rho)`` the lift lands at ``√c‖y‖ = tanh(rho/2)`` along ``ŝ``, and ``logmap_0`` reads that
    radius back as ``rho/(2√c)``. Through the stored ball point, float32's ``proj`` margin would cap the result at
    ``√c‖out‖ ≈ 6.32`` (c = 1) with a zero radial gradient; through ``sinh(u)``, its ±88.72 clip would cap it at
    ≈ 44.4 and bend the direction. Used by ``PoincarePPConv2D``; the Jacobian at ``u = 0`` is exactly ``I/(2√c)``.

    On ``(s̃, alpha)`` from ``_rescaled_sinh``, ``‖s‖ = ‖s̃‖/alpha`` and
    ``asinh(‖s‖) = (M - log 2) + log(‖s̃‖ + sqrt(‖s̃‖² + alpha²))``. Two exact branches on the gradient-free ``M``:
    for ``M > 1`` the log form (there ``‖s̃‖ >= 1 - e^{-2} ≈ 0.86``, so its division by ``‖s̃‖`` is safe); for
    ``M <= 1`` ``asinhc(‖s̃‖/alpha)/alpha``, analytic at 0. Each branch sees a sanitized argument where it is not
    taken (double ``where``).
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=u_BO.dtype))
    one = jnp.asarray(1.0, dtype=u_BO.dtype)
    s_tilde_BO, alpha_B1, m_B1 = _rescaled_sinh(u_BO)
    sq_B1 = jnp.sum(s_tilde_BO**2, axis=-1, keepdims=True)  # (..., 1), <= O
    norm_B1 = safe_sqrt(sq_B1)  # exact 0 with a zero VJP at u = 0
    big_B1 = m_B1 > one
    # M > 1: asinh(‖s‖)/‖s̃‖. ‖s̃‖ is replaced by 1 where the branch is not taken (it can be 0 there).
    norm_big_B1 = jnp.where(big_B1, norm_B1, one)
    asinh_big_B1 = (m_B1 - jnp.log(2.0).astype(u_BO.dtype)) + jnp.log(norm_big_B1 + jnp.sqrt(sq_B1 + alpha_B1**2))
    ratio_big_B1 = asinh_big_B1 / norm_big_B1
    # M <= 1: asinh(‖s‖)/‖s̃‖ = asinhc(‖s‖)/alpha with ‖s‖ = ‖s̃‖/alpha. alpha >= 2/e there; replaced by 1 where the
    # branch is not taken (it underflows to 0 for large M).
    alpha_small_B1 = jnp.where(big_B1, one, alpha_B1)
    ratio_small_B1 = _asinhc(norm_B1 / alpha_small_B1) / alpha_small_B1
    ratio_B1 = jnp.where(big_B1, ratio_big_B1, ratio_small_B1)  # asinh(‖s‖)/‖s̃‖
    return s_tilde_BO * (ratio_B1 / (2 * sqrt_c))  # (..., 1) broadcasts over (..., O)


def _poincare_pp_forward(
    x_BI: Float[Array, "batch in_dim"],
    kernel_OI: Array,
    bias_O1: Array,
    manifold: Poincare,
    c: float,
    input_space: str,
    score_form: str = "direct",
) -> Float[Array, "batch out_dim"]:
    """HNN++ forward pass of ``PoincarePPLinear``.

    A tangent input is scored as ``expmap_0`` would place it, without forming the ball point
    (``Poincare._compute_mlr_pp_tangent``). The lift ``y = w / (1 + sqrt(1 + c‖w‖²))``, ``w = sinh(√c·v)/√c``,
    is evaluated on ``u = √c·v`` without forming ``sinh(u)`` (``_poincare_sinh_lift_from_u``), so the output
    direction is exact for every finite score ``v`` and a non-finite score gives a NaN row.
    """
    if input_space == "tangent":
        v_BO = manifold._compute_mlr_pp_tangent(x_BI, kernel_OI, bias_O1, c, score_form=score_form)
    else:
        v_BO = manifold.compute_mlr_pp(x_BI, kernel_OI, bias_O1, c, score_form=score_form)

    u_BO = jnp.sqrt(jnp.asarray(c, dtype=v_BO.dtype)) * v_BO  # (B, O)
    res_BO = _poincare_sinh_lift_from_u(u_BO, c)

    res_BO = jax.vmap(manifold.proj, in_axes=(0, None), out_axes=0)(res_BO, c)

    return res_BO


class PoincarePPLinear(nnx.Module):
    """HNN++ fully connected layer on the Poincaré ball (Shimizu et al. 2021).

    For each output ``k`` the layer computes the multinomial linear regression score ``v_k`` of the
    input against hyperplane ``k`` (``kernel`` row ``z_k``, scalar ``bias``) and returns the ball
    point ``y = w / (1 + sqrt(1 + c‖w‖²))`` with ``w = sinh(√c·v)/√c``. A tangent input is scored as
    the point ``expmap_0`` would place, computed from the tangent vector directly. A ball input past
    the float32 ceiling (scaled radius 12.65) is stored at the ceiling, so its scores stop growing.

    Parameters
    ----------
    in_dim : int
        Input dimension.
    out_dim : int
        Output dimension.
    input_space : str
        ``"tangent"`` or ``"manifold"`` (ball points). Static.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    init : str
        Kernel init (default: ``"row_norm"``). ``"row_norm"`` draws rows of norm exactly 1/2 with
        uniform directions: a ball row of norm 1/2 is a hyperboloid hyperplane row of norm 1, and
        with ``in_dim == out_dim`` it keeps ``E[sinh²(√c·r)]`` of the input radius ``r``.
        ``"fan_in"`` draws normal weights of standard deviation ``1/sqrt(in_dim)``.
        ``"orthogonal"`` (``in_dim == out_dim`` only) draws orthogonal rows of norm 1/2; while the
        bias is zero and neither the row-norm floor nor the output projection is active, the layer
        keeps every pairwise distance of manifold inputs in exact arithmetic. It takes no
        ``init_scale``.
    score_form : str
        How the score's ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``, as
        in ``Poincare.compute_mlr_pp``. ``"combined"`` regroups the argument so that a large offset
        does not multiply the float32 error of a far input near its hyperplane. It evaluates one
        (batch, out_dim, in_dim) array of differences, where the direct form is one matrix product.
        Static. Any other value raises ``ValueError``.
    init_scale : float or None
        Overrides the scheme's scale: the row norm of ``"row_norm"``, the standard deviation of
        ``"fan_in"`` (default: None, the scheme's own).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32).

    References
    ----------
    Ryohei Shimizu, Yusuke Mukuta, and Tatsuya Harada. "Hyperbolic neural networks++."
        ICLR 2021, arXiv:2006.08210.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        init: str = "row_norm",
        score_form: str = "direct",
        init_scale: float | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        _check_mlr_score_form(score_form)
        self.score_form = score_form
        if init not in ("row_norm", "fan_in", "orthogonal"):
            raise ValueError(f"init must be 'row_norm', 'fan_in' or 'orthogonal', got {init!r}")
        if init == "orthogonal" and init_scale is not None:
            raise ValueError("orthogonal init has a fixed row norm, leave init_scale=None")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype

        # Kernel rows z_k, (O, I).
        if init == "orthogonal":
            kernel_OI = orthogonal_hyperplane_rows(rngs.params(), (out_dim, in_dim), 0.5, param_dtype)
        elif init == "row_norm":
            # Rows of norm 1/2: the hyperplane rows of norm 1 of the hyperboloid layer, in ball coordinates
            norm = 0.5 if init_scale is None else float(init_scale)  # a Python float: never promotes the kernel
            kernel_OI = normal_rows_of_norm(rngs.params(), (out_dim, in_dim), norm, param_dtype)
        else:
            # "fan_in": std = 1/sqrt(in_dim)
            if init_scale is None:
                std = (1.0 / jnp.sqrt(jnp.asarray(in_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
            else:
                std = float(init_scale)  # a Python float: weakly typed, never promotes the kernel
            kernel_OI = jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std
        self.kernel = nnx.Param(kernel_OI)
        self.bias = nnx.Param(jnp.zeros((out_dim, 1), dtype=param_dtype))

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Apply the layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input, tangent vectors or ball points as set by ``input_space``.
        c : float
            Curvature.

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Points on the Poincaré ball.
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        return _poincare_pp_forward(
            x,
            self.kernel[...],
            self.bias[...],
            manifold,
            c,
            self.input_space,
            score_form=self.score_form,
        )
