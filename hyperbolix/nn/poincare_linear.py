"""Poincaré ball linear layers for JAX/Flax NNX.

Dimension key:
  B: batch size       I: input dimension
  O: output dimension
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.hyperboloid import _asinhc
from hyperbolix.manifolds.poincare import Poincare

from ..optim import ManifoldParam
from ..utils.curvature import LearnableCurvature
from ..utils.math_utils import _pow2_divisor, floor_at, safe_hypot_norm, safe_sqrt
from ._helpers import init_dtype, normal_rows_of_norm


class PoincareGaneaLinear(nnx.Module):
    """
    Hyperbolic Neural Networks fully connected layer (Poincaré ball model).

    Superseded by :class:`PoincarePPLinear` (Shimizu et al. 2020); kept for
    reproduction of Ganea et al. 2018. The Möbius matrix-vector product used here
    routes through ``logmap_0``/``expmap_0``, which is both slower and less stable
    near the ball boundary than the HNN++ formulation.

    Computation steps:
        0) Project the input tensor to the tangent space (optional)
        1) Perform matrix vector multiplication in the tangent space at the origin.
        2) Map the result to the manifold.
        3) Add the manifold bias to the result.

    Parameters
    ----------
    in_dim : int
        Dimension of the input space
    out_dim : int
        Dimension of the output space
    input_space : str
        Type of the input tensor, either ``"tangent"`` or ``"manifold"``. Static: changing it after
        initialization requires recompilation.
    c : float or LearnableCurvature
        Curvature tag for the manifold-valued ``bias`` parameter.
        The Riemannian optimizer uses this value for the bias update
        (egrad2rgrad, expmap, parallel transport), so it MUST match the ``c``
        passed at ``__call__`` time — a mismatch silently applies the wrong
        Riemannian correction. For learnable curvature, pass the
        ``LearnableCurvature`` module itself (``c=self.curvature``); the
        same Riemannian optimizer must update its raw parameter. Any other
        callable raises ``TypeError``.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The bias's
        ``ManifoldParam`` tag is a Poincaré ball of this dtype, and of float32 when it is
        narrower (bfloat16, float16), so that a Riemannian optimizer computes the bias update
        in at least float32 and casts it back to the storage dtype.

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (input_space)
        are treated as static and will be baked into the compiled function. Changing these values after
        JIT compilation will trigger automatic recompilation.

    References
    ----------
    Ganea Octavian, Gary Bécigneul, and Thomas Hofmann. "Hyperbolic neural networks."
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

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype

        # Trainable parameters
        # Tangent space weight (Euclidean) - initialized with std = 1/sqrt(fan_in)
        # to prevent outputs from saturating at the Poincaré ball boundary
        std = (1.0 / jnp.sqrt(jnp.asarray(in_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std)
        # Manifold bias (initialized to small random values to avoid gradient issues at origin)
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
        """
        Forward pass through the hyperbolic linear layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor where the hyperbolic_axis is last
        c : float
            Manifold curvature

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Output on the Poincaré ball manifold
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))

        # Project bias to manifold
        bias_O = manifold.proj(self.bias[...], c)

        # Map to tangent space if needed (static branch - JIT friendly)
        if self.input_space == "manifold":
            x_BI = jax.vmap(manifold.logmap_0, in_axes=(0, None), out_axes=0)(x, c)
        else:
            x_BI = manifold._cast(x)  # the compute dtype decides, as logmap_0's output does

        # Matrix-vector multiplication in tangent space at origin, in the compute dtype: float64
        # weights (global jax_enable_x64) must not promote a float32 layer, and a float32 kernel is
        # not rounded down to a float32 input's precision in a float64 layer.
        kernel_OI = manifold._cast(self.kernel[...])
        # Layer weight GEMM: no `precision` kwarg, so it follows JAX's own
        # `jax_default_matmul_precision` (TF32 on Ampere/Hopper). See hyperbolix.utils.precision.
        x_BO = jnp.einsum("bi,oi->bo", x_BI, kernel_OI)  # (B, I) @ (I, O) -> (B, O)

        # Map back to manifold
        x_BO = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BO, c)

        # Manifold bias addition (Möbius addition for Poincaré)
        res_BO = jax.vmap(manifold.addition, in_axes=(0, None, None), out_axes=0)(x_BO, bias_O, c)
        return res_BO


def _poincare_sinh_lift(s_BO: Float[Array, "... out_dim"], c: float) -> Float[Array, "... out_dim"]:
    """Lift sinh values ``s`` to the ball: ``y = w / (1 + sqrt(1 + c‖w‖²))`` with ``w = s/√c``.

    Used by the Poincaré Busemann output map
    :func:`~hyperbolix.nn.busemann_core.busemann_fc_poincare_output`, whose ``s`` is a
    clipped ``sinh``; the HNN++ layers lift from the score itself
    (:func:`_poincare_sinh_lift_from_u`). Nothing large is squared, so the output stays finite and
    off the origin for every finite ``s``. Any leading shape ``(..., O)``.
    """
    # Written in s = √c·w with each row divided by D, the power of two at or below max(max|s|, 1):
    #     t = s·(1/D),   y = t / (√c·(1/D + sqrt(‖t‖² + 1/D²))).
    # Squaring w directly overflowed float32 once the sinh argument passed ~44 and returned exactly
    # the origin with a zero gradient. Here |t| < 2, so nothing overflows and the denominator stays
    # small (JAX's div JVP squares it). Multiply by 1/D rather than divide by D: XLA folds (s/D)/X into
    # s/(D·X), which overflows again. D carries no gradient; at s = 0 the Jacobian dy/ds is exactly
    # I/(2√c). Near the sinh clip the backward's cotangent·(1/D) can be subnormal, and XLA:CPU flushes
    # it to zero.
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=s_BO.dtype))
    one = jnp.asarray(1.0, dtype=s_BO.dtype)
    scale_B1 = jax.lax.stop_gradient(floor_at(jnp.max(jnp.abs(s_BO), axis=-1, keepdims=True), one))  # (..., 1)
    inv_divisor_B1 = one / _pow2_divisor(scale_B1)  # (..., 1), exact power of two in (0, 1]
    t_BO = s_BO * inv_divisor_B1  # exact unless subnormal (see above); max|t| in [1, 2) when D > 1
    denom_B1 = inv_divisor_B1 + safe_hypot_norm(t_BO, inv_divisor_B1[..., 0])[..., None]  # (..., 1)
    return t_BO / (sqrt_c * denom_B1)  # (..., 1) broadcasts over (..., O)


def _rescaled_sinh(u_BO: Float[Array, "... out_dim"]) -> tuple[Array, Array, Array]:
    """``(s̃, alpha, M)`` with ``s̃ = 2e^{-M}·sinh(u) = e^{u-M} - e^{-u-M}``, ``alpha = 2e^{-M}``, ``M = max|u|`` per row.

    ``s̃/alpha = sinh(u)`` exactly, but ``|s̃| <= 1`` and ``alpha <= 2`` for every finite ``u``: the lift
    and its ``logmap_0`` are homogeneous in ``(s, 1)``, so they can be evaluated on ``(s̃, alpha)``
    without ever forming ``sinh(u)``, which overflows float32 past ``|u| ≈ 89`` and which
    ``math_utils.sinh`` clips at ±87.8 (bending the output direction toward the diagonal and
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
    """:func:`_poincare_sinh_lift` of ``s = sinh(u)``, evaluated on ``u`` without forming ``sinh(u)``.

    ``√c·y = s/(1 + sqrt(1 + ‖s‖²)) = s̃/(alpha + sqrt(alpha² + ‖s̃‖²))`` with ``(s̃, alpha)`` from
    :func:`_rescaled_sinh`, so the direction of ``y`` is exact for every finite score row, however
    large (``alpha`` underflows to 0 and ``y`` lands on the unit sphere's direction ``s̃/‖s̃‖``). The
    Jacobian ``dy/du`` at ``u = 0`` is exactly ``I/(2√c)``. ``|s̃| <= 1``, so the plain sum of
    squares cannot overflow, and the radicand is at least ``alpha² + (1 - e^{-2M})²`` > 0, so the
    ``sqrt`` needs no guard. A non-finite score gives a NaN row.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=u_BO.dtype))
    s_tilde_BO, alpha_B1, _ = _rescaled_sinh(u_BO)
    hyp_B1 = jnp.sqrt(jnp.sum(s_tilde_BO**2, axis=-1, keepdims=True) + alpha_B1**2)  # (..., 1)
    return s_tilde_BO / (sqrt_c * (alpha_B1 + hyp_B1))  # (..., 1) broadcasts over (..., O)


def _poincare_sinh_logmap_0_from_u(u_BO: Float[Array, "... out_dim"], c: float) -> Float[Array, "... out_dim"]:
    """``logmap_0(_poincare_sinh_lift(sinh(u)))`` without the ball point: ``asinh(‖s‖)/(2√c‖s‖)·s``.

    With ``‖s‖ = sinh(rho)`` the lift lands at ``√c‖y‖ = tanh(rho/2)`` along ``ŝ``, and ``logmap_0``
    reads that radius back as ``rho/(2√c)``. Going through the ball, float32's ``proj`` margin capped
    the result at ``√c‖out‖ ≈ 6.32`` (c = 1) with a zero radial gradient; going through ``sinh(u)``,
    its ±87.8 clip capped ``√c‖out‖`` at ≈ 43.9 and bent the direction. Used by
    :class:`~hyperbolix.nn.poincare_conv.PoincarePPConv2D`; the Jacobian at ``u = 0`` is
    exactly ``I/(2√c)``.

    On ``(s̃, alpha)`` from :func:`_rescaled_sinh`, ``‖s‖ = ‖s̃‖/alpha`` and
    ``asinh(‖s‖) = (M - log 2) + log(‖s̃‖ + sqrt(‖s̃‖² + alpha²))``. Two exact branches on the
    gradient-free ``M``: for ``M > 1`` the log form (there ``‖s̃‖ >= 1 - e^{-2} ≈ 0.86``, so its
    division by ``‖s̃‖`` is safe); for ``M <= 1`` ``asinhc(‖s̃‖/alpha)/alpha``, analytic at 0. Each branch
    sees a sanitized argument where it is not taken (double ``where``).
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
    *,
    tangent_output: bool = False,
) -> Float[Array, "batch out_dim"]:
    """Pure-function HNN++ forward pass.

    Used by both PoincarePPLinear and PoincarePPConv2D. A tangent input is scored as
    ``expmap_0`` would place it, without forming the ball point
    (:meth:`~hyperbolix.manifolds.poincare.Poincare._compute_mlr_pp_tangent`). The final lift
    ``y = w / (1 + sqrt(1 + c‖w‖²))`` with ``w = sinh(√c·v)/√c`` is evaluated on ``u = √c·v`` in a
    per-row log-rescaled form that never forms ``sinh(u)`` (:func:`_poincare_sinh_lift_from_u`), so
    the output direction is exact for every finite score ``v`` and a non-finite score gives a NaN
    row. ``tangent_output=True`` returns ``logmap_0`` of that lift instead, again without the ball
    point (:func:`_poincare_sinh_logmap_0_from_u`).
    """
    # Static branch - JIT friendly
    if input_space == "tangent":
        v_BO = manifold._compute_mlr_pp_tangent(x_BI, kernel_OI, bias_O1, c)
    else:
        v_BO = manifold.compute_mlr_pp(x_BI, kernel_OI, bias_O1, c)

    # Generalized linear transformation y = w / (1 + sqrt(1 + c‖w‖²)), w = sinh(√c·v)/√c, evaluated
    # on u = √c·v without forming sinh(u) (see `_rescaled_sinh`).
    u_BO = jnp.sqrt(jnp.asarray(c, dtype=v_BO.dtype)) * v_BO  # (B, O)
    if tangent_output:
        return _poincare_sinh_logmap_0_from_u(u_BO, c)
    res_BO = _poincare_sinh_lift_from_u(u_BO, c)

    # Project results to the manifold
    res_BO = jax.vmap(manifold.proj, in_axes=(0, None), out_axes=0)(res_BO, c)

    return res_BO


class PoincarePPLinear(nnx.Module):
    """
    Hyperbolic Neural Networks ++ fully connected layer (Poincaré ball model).

    Computation steps:
        1) Compute the multinomial linear regression score(s) — for a tangent input, of the point
           ``expmap_0`` would place on the ball, evaluated from the tangent vector directly
        2) Calculate the generalized linear transformation from the regression score(s)

    Parameters
    ----------
    in_dim : int
        Dimension of the input space
    out_dim : int
        Dimension of the output space
    input_space : str
        Type of the input tensor, either ``"tangent"`` or ``"manifold"``. Static: changing it after
        initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    init : str
        Kernel init scheme (default: ``"row_norm"``). ``"row_norm"``: rows ``z_k`` of norm exactly
        1/2 with uniformly distributed directions (normal rows rescaled). A row of norm 1/2 on the
        ball is a hyperplane row of norm 1 on the hyperboloid (the ball's conformal factor is 2 at
        the origin). With ``in_dim == out_dim`` it keeps ``E[sinh²(√c·r)]`` of the input radius ``r``
        (the expected radius itself sits slightly below the input's, as ``sinh²`` is convex).
        ``"fan_in"``: normal with standard deviation ``1/sqrt(in_dim)``.
    init_scale : float or None
        Overrides the scheme's scale: the row norm of ``"row_norm"``, the standard deviation of
        ``"fan_in"`` (default: None, the scheme's own).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. The configuration parameter ``input_space``
        is treated as static and will be baked into the compiled function.

    References
    ----------
    Shimizu Ryohei, Yusuke Mukuta, and Tatsuya Harada. "Hyperbolic neural networks++."
        arXiv preprint arXiv:2006.08210 (2020).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        init: str = "row_norm",
        init_scale: float | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        if init not in ("row_norm", "fan_in"):
            raise ValueError(f"init must be 'row_norm' or 'fan_in', got {init!r}")

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype

        # Trainable parameters: kernel rows z_k (O, I)
        if init == "row_norm":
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
        # Scalar bias
        self.bias = nnx.Param(jnp.zeros((out_dim, 1), dtype=param_dtype))

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Forward pass through the HNN++ hyperbolic linear layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor where the hyperbolic_axis is last
        c : float
            Manifold curvature

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Output on the Poincaré ball manifold
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        return _poincare_pp_forward(
            x,
            self.kernel[...],
            self.bias[...],
            manifold,
            c,
            self.input_space,
        )
