"""Shared core of the four Busemann layers (Chen et al. 2026): parameters, logits and the Poincaré output map.

The Busemann logit (Eq. 8) is ``u_k(x) = -alpha_k·B^{v_k}(x) + b_k`` with
``alpha_k = exp(log_scale_k) > 0`` and the unit ideal direction ``v_k = kernel_k/‖kernel_k‖``, the
weight-normalization split of the reference's ``weight_v``/``weight_g``.

Dimension key:
  B: batch size      I: in_spatial (direction dim)
  K: n_out (out_dim for BMLR, out_spatial for BFC)
  Ai: in_ambient (Hyperboloid in_dim = in_spatial + 1)
"""

from typing import cast

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds import Manifold
from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.utils.math_utils import MIN_NORM, clamp_to, safe_norm, safe_normalize
from hyperbolix.utils.math_utils import sinh as safe_sinh

from .poincare_linear import _poincare_sinh_lift


def _init_weight_norm_params(
    rngs: nnx.Rngs,
    n_out: int,
    in_spatial: int,
    std: float,
    param_dtype: DTypeLike = jnp.float32,
) -> tuple[nnx.Param, nnx.Param, nnx.Param]:
    """Initialize the (direction, log-scale, bias) weight-normalization parameters.

    ``log_scale = log(‖kernel_row‖)``, so ``alpha`` starts at the row norm, as the reference's
    ``weight_g`` does.

    Parameters
    ----------
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    n_out : int
        Number of output units (``out_dim`` for BMLR, ``out_spatial`` for BFC).
    in_spatial : int
        Direction dimension (Hyperboloid: ``in_dim - 1``; Poincaré: ``in_dim``).
    std : float
        Standard deviation of the normal kernel init.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Returns
    -------
    tuple[nnx.Param, nnx.Param, nnx.Param]
        ``(kernel, log_scale, bias)`` with shapes ``(n_out, in_spatial)``, ``(n_out,)``,
        ``(n_out,)``.
    """
    kernel_KI = std * jax.random.normal(rngs.params(), (n_out, in_spatial), dtype=param_dtype)
    # The floor: `log` needs a positive argument, and an all-zero row is a legitimate draw.
    log_scale_K = jnp.log(jnp.maximum(safe_norm(kernel_KI), MIN_NORM))
    bias_K = jnp.zeros((n_out,), dtype=param_dtype)
    return nnx.Param(kernel_KI), nnx.Param(log_scale_K), nnx.Param(bias_K)


def _busemann_score(
    manifold: Manifold,
    x_BI: Float[Array, "batch in_features"],
    kernel_KI: Float[Array, "n_out in_spatial"],
    log_scale_K: Float[Array, "n_out"],
    bias_K: Float[Array, "n_out"],
    c: float,
    input_space: str,
) -> Float[Array, "batch n_out"]:
    """Per-output Busemann logit ``u_k(x) = -alpha_k·B^{v_k}(x) + b_k`` (Chen et al. 2026, Eq. 8).

    The BMLR heads return it; the BFC layers activate it and map it back to the manifold. The
    kernel rows are normalized here (a zero row stays the zero direction), so callers store them
    unconstrained.

    Parameters
    ----------
    manifold : Manifold
        Class-based Hyperboloid or Poincaré instance exposing ``busemann(x, v, c)``.
    x_BI : Array, shape (B, in_dim)
        Input points (Hyperboloid: ambient ``d+1``; Poincaré: spatial ``d``). Cast to
        ``manifold.dtype``, and the params with it, so the logits are in the manifold's dtype.
    kernel_KI : Array, shape (K, I)
        Unnormalized direction weights.
    log_scale_K : Array, shape (K,)
        Log-magnitudes; ``alpha = exp(log_scale) > 0``.
    bias_K : Array, shape (K,)
        Per-output bias.
    c : float
        Curvature (positive).
    input_space : str
        ``"manifold"``, or ``"tangent"``: the input is scored where ``expmap_0`` places it, from the
        tangent vector itself (``Poincare._busemann_tangent``, ``Hyperboloid._busemann_tangent``).

    Returns
    -------
    Array, shape (B, K)
        The Busemann logits.
    """
    # `busemann` is not part of the `Manifold` protocol.
    horo_manifold = cast("Hyperboloid | Poincare", manifold)
    # The manifold's dtype decides: a float64 input must not promote the parameters below.
    x_BI = x_BI.astype(horo_manifold.dtype)
    busemann = horo_manifold.busemann
    if input_space == "tangent":
        # Scored without forming the point `expmap_0` would give, whose float32 lift stops at the
        # ball's ceiling and overflows on the hyperboloid.
        busemann = horo_manifold._busemann_tangent

    work_dtype = x_BI.dtype
    kernel_KI = kernel_KI.astype(work_dtype)
    # `safe_normalize`: an exact zero row, with a zero VJP, for a dead output channel.
    v_unit_KI = safe_normalize(kernel_KI)
    # Plain `jnp.exp`: a runaway log_scale past ~88.7 (float32) overflows alpha to inf, and the loss
    # goes non-finite at that step, the intended signal.
    alpha_K = jnp.exp(log_scale_K.astype(work_dtype))
    bias_K = bias_K.astype(work_dtype)

    # B^{v_k}(x_b): single-point `busemann` vmapped over classes (inner) and batch (outer).
    busemann_BK = jax.vmap(
        jax.vmap(busemann, in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(x_BI, v_unit_KI, c)  # (B, K)

    return -alpha_K[None, :] * busemann_BK + bias_K[None, :]


def busemann_fc_poincare_output(
    u: Float[Array, "*batch out_spatial"],
    c: float,
    *,
    v_max: float,
) -> Float[Array, "*batch out_spatial"]:
    """Poincaré BFC output map (Chen et al. 2026, Thm. 4.1) from activated Busemann logits to ball points.

    ::

        ω   = sinh(clip(√c · u, ±v_max)) / √c
        y   = ω / (1 + √(1 + c·‖ω‖²))

    The clip is the output-side overflow guard of ``sinh_lift_to_hyperboloid``; callers must call
    ``_assert_v_max_safe(v_max)``. The second line never forms ``‖ω‖²``, so it cannot overflow
    float32 for any ``v_max``, width or ``c``. A saturated float32 row can round onto or past the
    boundary, so the caller applies ``proj``. The clip bounds finite logits only: an ``inf`` or NaN
    ``√c·u`` gives a NaN row, so a runaway ``log_scale`` shows up as a NaN loss.

    Parameters
    ----------
    u : Array, shape (..., O)
        Activated Busemann logits, with any leading shape (``(B, O)`` in the layers).
        ``O = out_spatial = out_dim`` (Poincaré has no time coord).
    c : float
        Curvature (positive).
    v_max : float
        Hard clip bound on ``√c · u`` (output-side overflow guard).

    Returns
    -------
    Array, shape (..., O)
        Points in the Poincaré ball with curvature ``c``, before the caller's ``proj``; one per
        row of ``u``, with its leading shape.
    """
    u_BO = u
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=u_BO.dtype))
    arg_BO = sqrt_c * u_BO  # (B, O)
    # `+ 0·arg` makes the clip loud: 0·(±inf) is NaN, so an overflowed logit gives a NaN output, not a
    # finite point at ±v_max with a zero gradient. For finite arg it changes neither value nor gradient.
    clipped_BO = clamp_to(arg_BO, -v_max, v_max) + 0.0 * arg_BO  # (B, O)
    # The math_utils `sinh`: more accurate than XLA's CPU jnp.sinh for large |x|.
    s_BO = safe_sinh(clipped_BO)  # (B, O), s = √c·ω
    return _poincare_sinh_lift(s_BO, c)
