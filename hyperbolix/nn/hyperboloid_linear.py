"""Hyperboloid linear layers for JAX/Flax NNX.

This module contains linear transformation layers for the hyperboloid manifold,
including the Hyperbolic Transformation Component (HTC) module from the Hypformer paper
and the FGG linear layer from Klis et al. 2026.

For the core HTC/HRC functions, see hyperboloid_core module.

Dimension key:
  B: batch size
  I: in_spatial (in_dim - 1)    O: out_spatial (out_dim - 1)
  Ai: in_ambient (in_dim)       Ao: out_ambient (out_dim)
"""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds import Manifold

# MIN_NORM is the library-wide gradient-safety floor for norms; `safe_sqrt` is the double-`where`
# sqrt the per-sample one-reduction norms are built on, and `safe_norm`/`safe_hypot` remain for the
# once-per-forward weight norms and the scalar compositions. Imported (not redefined) so there is
# one value.
from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.utils.curvature import _inv_softplus
from hyperbolix.utils.math_utils import MIN_NORM, floor_at, safe_hypot, safe_norm, safe_sqrt
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import init_dtype, normal_rows_of_norm, quotient_in_input_dtype
from .hyperboloid_core import build_spacelike_V, hyperboloid_htc, sinh_lift_to_hyperboloid

_INPUT_SPACES = ("tangent", "manifold")


def _check_input_space(input_space: str) -> None:
    """Reject an ``input_space`` other than ``"tangent"`` or ``"manifold"``."""
    if input_space not in _INPUT_SPACES:
        raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")


def _compute_dtype(dtype: DTypeLike | None, x: Array) -> jnp.dtype:
    """A layer's compute dtype: ``dtype``, or the input's floating dtype when ``dtype`` is None.

    An input that is not floating (an integer array) computes in float32.
    """
    if dtype is not None:
        return jnp.dtype(dtype)
    x_dtype = jnp.result_type(x)
    return x_dtype if jnp.issubdtype(x_dtype, jnp.inexact) else jnp.dtype(jnp.float32)


def _layer_hyperboloid(dtype: DTypeLike | None, x: Array) -> Hyperboloid:
    """The ``Hyperboloid`` a layer computes on: in ``dtype``, or in the input's dtype when None.

    Manifolds hold no state, so building one per call adds no parameters and no traced operations.
    """
    return Hyperboloid(dtype=_compute_dtype(dtype, x))


def _cast_to_compute_dtype(dtype: DTypeLike | None, x: Array) -> Array:
    """The input in a layer's compute dtype: cast to ``dtype``, or unchanged when ``dtype`` is None."""
    return x if dtype is None else jnp.asarray(x, dtype=dtype)


def _fhcnn_forward(
    x_BI: Float[Array, "batch in_dim"],
    kernel_OI: Array,
    bias_1O: Array,
    manifold: Manifold,
    c: float,
    input_space: str,
    activation: Callable[[Array], Array] | None,
    normalize: bool,
    scale_val: float | Array,
    eps: float,
) -> Float[Array, "batch out_dim"]:
    """Pure-function FHCNN forward pass of ``HyperboloidFHCNNLinear``."""
    # The manifold's dtype decides: a manifold-space input is cast to it, as `expmap_0` casts a
    # tangent one (a no-op for an input already in that dtype).
    x_BI = manifold._cast(x_BI)
    # Map to manifold if needed (static branch - JIT friendly)
    if input_space == "tangent":
        x_BI = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BI, c)

    # Apply activation if provided (static branch - JIT friendly)
    if activation is not None:
        x_BI = activation(x_BI)

    # Linear transformation: (B, in_dim) -> (B, out_dim). Cast params to the
    # input dtype so float64 weights (created when jax_enable_x64 is enabled
    # globally) don't silently promote a float32 manifold computation. The
    # scale needs the same guard: a learnable scale param is weak-typed at
    # init (adopts float32) but becomes strong float64 after the first
    # optimizer step. asarray also covers the static Python-float scale.
    kernel_OI = kernel_OI.astype(x_BI.dtype)
    bias_1O = bias_1O.astype(x_BI.dtype)
    scale_val = jnp.asarray(scale_val, dtype=x_BI.dtype)
    # Layer weight GEMM: no `precision` kwarg, so it follows JAX's own
    # `jax_default_matmul_precision` (TF32 on Ampere/Hopper). See hyperbolix.utils.precision.
    x_BO = jnp.einsum("bi,oi->bo", x_BI, kernel_OI) + bias_1O

    # Split into time and space: x0 is first coord, x_rem is spatial
    x0_B1 = x_BO[:, 0:1]  # (B, 1) -- time coordinate
    x_rem_BD = x_BO[:, 1:]  # (B, D) where D = out_dim - 1

    # Static branch - JIT friendly
    if normalize:
        # One reduction: `safe_sqrt(sum(x_rem**2))` inside the `floor_at`. `safe_sqrt`, not a plain
        # `sqrt`: the spatial part is exactly zero at the origin, where `sqrt'(0) = inf` would meet
        # a zero cotangent as NaN. The floor is deliberate and stays *around* the sqrt
        # (`x_rem_norm_B1` is a divisor two lines down); the origin mask below still fires (its
        # threshold is at least the 1e-15 floor). `sum(x_rem**2)` overflows float32 past spatial coordinate
        # 1.8e19 -- geodesic radius ~45 at c = 1, ~139 at c = 0.1. Not loud here: the inf norm only
        # divides, so `res_rem` becomes 0 while the time slot `hypot(scale, 1/√c)` stays finite -- a
        # finite point off the hyperboloid; its spatial part has zero gradient (the time slot's
        # sigmoid gate still gets one).
        x_rem_norm_B1 = floor_at(safe_sqrt(jnp.sum(x_rem_BD**2, axis=-1, keepdims=True)), MIN_NORM)  # (B, 1)

        # Learnable sigmoid scaling. Plain `jnp.exp`: scale_val is unconstrained, and a runaway
        # param past ~88.7 (float32) overflows to inf, so the output and the loss go non-finite at
        # that step -- the intended signal, rather than a finite saturation with zero gradient.
        scale_B1 = jnp.exp(scale_val) * jax.nn.sigmoid(x0_B1)  # (B, 1)

        # `1/c` in x's dtype, so a float64 `c` cannot promote the output under x64, divided in the
        # wider of the two so a float32 `c` does not cost a float64 input its digits.
        inv_c = quotient_in_input_dtype(1.0, c, x_BO.dtype)

        # sqrt(scale^2 + 1/c) as a two-leg hypot: nothing squared, so a finite scale past
        # sqrt(FLT_MAX) cannot overflow the time slot. The spatial part has norm `scale`, so the
        # point is on the hyperboloid to rounding. (The HyperbolicCV reference adds 1e-5 under this
        # square root, and so did this layer up to 1.5.2: that moved every output off the sheet by
        # `eps`, 65x the float64 membership tolerance.)
        res0_B1 = safe_hypot(scale_B1, jnp.sqrt(inv_c))  # (B, 1)
        res_rem_BD = scale_B1 * x_rem_BD / x_rem_norm_B1  # (B, D)

        res_BA = jnp.concatenate([res0_B1, res_rem_BD], axis=-1)  # (B, A)

        # Cast near-zero-norm vectors to origin.
        origin_time_B1 = jnp.sqrt(inv_c) * jnp.ones_like(res0_B1)
        origin_BA = jnp.concatenate([origin_time_B1, jnp.zeros_like(res_rem_BD)], axis=-1)

        # The threshold is at least the norm floor: the floored norm of an exactly zero spatial part
        # is MIN_NORM, which a smaller eps (eps = 0) would not catch.
        mask_B1 = x_rem_norm_B1 <= max(eps, MIN_NORM)
        res_BA = jnp.where(mask_B1, origin_BA, res_BA)
    else:
        # `normalize` is a static bool, so only one of the two branches is ever traced.
        res_BA = _fhcnn_point_from_space(x_rem_BD, c)  # (B, A)

    return res_BA


def _fhcnn_point_from_space(x_rem_BD: Float[Array, "batch out_spatial"], c: float | Array) -> Float[Array, "batch out_dim"]:
    """The unnormalized FHCNN output point: the spatial part as given, time from the constraint.

    Shared by ``_fhcnn_forward(normalize=False)`` and the native convolution of
    ``HyperboloidFHCNNConv2D``, which forms ``x_rem`` without the discarded time logit.
    """
    # Reconstruct time from space in ONE reduction: x0 = sqrt(sum(x_rem**2) + 1/c). Same
    # spelling as Hyperboloid._proj, and for the same reason: keeping the sum of squares intact
    # under the sqrt is what makes the Minkowski constraint check cancel its own rounding.
    # Plain `jnp.sqrt` -- the argument is >= 1/c > 0, so there is no infinite derivative to
    # guard. `sum(x_rem**2)` overflows float32 past spatial coordinate 1.8e19 -- geodesic radius
    # ~45 at c = 1, ~139 at c = 0.1 -- where the network producing it is already diverging, and
    # returns an infinite time slot there, the intended signal, rather than a saturated one.
    inv_c = jnp.asarray(1.0, dtype=x_rem_BD.dtype) / jnp.asarray(c, dtype=x_rem_BD.dtype)
    res0_B1 = jnp.sqrt(jnp.sum(x_rem_BD**2, axis=-1, keepdims=True) + inv_c)  # (B, 1)
    return jnp.concatenate([res0_B1, x_rem_BD], axis=-1)  # (B, A)


def _fhnn_forward(
    x_BI: Float[Array, "batch in_dim"],
    kernel_OI: Array,
    bias_1O: Array,
    manifold: Manifold,
    c: float,
    input_space: str,
    activation: Callable[[Array], Array] | None,
    dropout_fn: Callable[[Array], Array] | None,
    scale_val: Array,
    eps: float,
) -> Float[Array, "batch out_dim"]:
    """Pure-function FHNN forward pass (Chen et al. 2021).

    Time-primary parameterization: the time coordinate is computed via scaled
    sigmoid with an additive floor at 1/sqrt(c), and spatial coordinates are
    rescaled so the output lies on the hyperboloid.
    """
    # The manifold's dtype decides (see `_fhcnn_forward`).
    x_BI = manifold._cast(x_BI)
    # Map to manifold if needed (static branch - JIT friendly)
    if input_space == "tangent":
        x_BI = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BI, c)

    # Apply activation if provided (static branch - JIT friendly)
    if activation is not None:
        x_BI = activation(x_BI)

    # Apply dropout if provided (static branch - JIT friendly)
    if dropout_fn is not None:
        x_BI = dropout_fn(x_BI)

    # Linear transformation: (B, in_dim) -> (B, out_dim). Cast params to the
    # input dtype so float64 weights (created when jax_enable_x64 is enabled
    # globally) don't silently promote a float32 manifold computation. The
    # scale param needs the same guard: it is weak-typed at init (adopts
    # float32) but becomes strong float64 after the first optimizer step.
    kernel_OI = kernel_OI.astype(x_BI.dtype)
    bias_1O = bias_1O.astype(x_BI.dtype)
    scale_val = jnp.asarray(scale_val, dtype=x_BI.dtype)
    # Layer weight GEMM: no `precision` kwarg, so it follows JAX's own
    # `jax_default_matmul_precision` (TF32 on Ampere/Hopper). See hyperbolix.utils.precision.
    z_BO = jnp.einsum("bi,oi->bo", x_BI, kernel_OI) + bias_1O  # (B, O)

    return _fhnn_point_from_logits(z_BO, c, scale_val, eps)


def _fhnn_point_from_logits(
    z_BO: Float[Array, "batch out_dim"],
    c: float | Array,
    scale_val: Array,
    eps: float,
) -> Float[Array, "batch out_dim"]:
    """FHNN output point from the linear map's output ``z`` (time logit first, then spatial).

    Shared by ``_fhnn_forward`` and the native convolution of ``HyperboloidFHNNConv2D``.
    ``scale_val`` must already be in ``z``'s dtype.
    """
    # Split into time logit and spatial components
    z0_B1 = z_BO[:, 0:1]  # (B, 1)
    z_rem_BD = z_BO[:, 1:]  # (B, D) where D = out_dim - 1

    # Time coordinate via scaled sigmoid with floor at 1/sqrt(c): y0 = m + 1/sqrt(c), where the height
    # m = exp(s)*sigmoid(z0) + eps > 0 by construction (additive floor, not max).
    # Plain `jnp.exp`: a runaway scale_val overflows to inf and the output goes non-finite -- see
    # _fhcnn_forward above.
    inv_sqrt_c = jnp.asarray(1.0, dtype=z_BO.dtype) / jnp.sqrt(jnp.asarray(c, dtype=z_BO.dtype))
    height_B1 = jnp.exp(scale_val) * jax.nn.sigmoid(z0_B1) + eps  # (B, 1)
    y0_B1 = height_B1 + inv_sqrt_c  # (B, 1)

    # Target spatial norm from the hyperboloid constraint: ||y_s||^2 = y0^2 - 1/c
    # = (y0 - 1/sqrt(c))(y0 + 1/sqrt(c)) = m*(m + 2/sqrt(c)), read off the height m directly rather than
    # off y0. Adding 1/sqrt(c) to m and taking it away again rounded m to the ulp of 1/sqrt(c): at the
    # eps floor (sigmoid(z0) -> 0, m ~ 1e-5) that left 6.8e-4 relative error on ||y_s|| in float32, and
    # 2.4e-3 at m = 1.3e-5 (z0 = -15) at c = 0.5 and 1 (8.8e-5 at c = 2), where this form is at float32
    # rounding (<= 1.5e-7). Nothing is squared either, so a finite y0 past sqrt(FLT_MAX) ~ 1.8e19
    # (exp(scale_val) reaches it from scale_val ~ 44) gives a finite norm; only an overflowed
    # exp(scale_val) = inf makes it inf. Both factors are positive because m >= eps > 0.
    # `Hyperboloid.proj` reconstructs the same constraint from the spatial side instead, where a single
    # `sqrt(1/c + sum(x_s**2))` has neither failure mode.
    target_norm_B1 = jnp.sqrt(height_B1) * jnp.sqrt(height_B1 + 2.0 * inv_sqrt_c)  # (B, 1)

    # Rescale spatial to satisfy hyperboloid constraint.
    # `safe_norm`: exact 0 with an exactly-zero VJP at zero spatial input (linalg.norm's VJP at 0
    # is NaN and survives both the floor and the jnp.where below), and no sum of squares to
    # overflow. No floor here -- `floor_at(., eps)` on the next line is the divisor guard. Kept on
    # the two-pass form: nothing in the FHNN forward measured slower in 1.2.0. `_fhcnn_forward`
    # and `_fgg_linear_forward` did regress and are converted.
    z_rem_norm_B1 = safe_norm(z_rem_BD)[..., None]  # (B, 1)
    z_rem_norm_safe_B1 = floor_at(z_rem_norm_B1, eps)  # avoid division by zero
    y_rem_BD = target_norm_B1 / z_rem_norm_safe_B1 * z_rem_BD  # (B, D)

    # Concatenate time and spatial
    res_BA = jnp.concatenate([y0_B1, y_rem_BD], axis=-1)  # (B, out_dim)

    # Origin fallback: near-zero spatial norm -> hyperboloid origin
    # `c` cast before the square root (in float32, float64 for float64 input): `jnp.sqrt` of a Python
    # float ran in float64 under x64 and rounded differently from float32 at some `c` (0.9, 1.8, ...).
    origin_time_B1 = jnp.full_like(y0_B1, 1.0 / jnp.sqrt(jnp.asarray(c, dtype=init_dtype(z_BO.dtype))))
    origin_BA = jnp.concatenate([origin_time_B1, jnp.zeros_like(y_rem_BD)], axis=-1)
    mask_B1 = z_rem_norm_B1 <= eps
    res_BA = jnp.where(mask_B1, origin_BA, res_BA)

    return res_BA


def _hyperboloid_plfc_forward(
    x_BAi: Float[Array, "batch in_dim"],
    kernel_OI: Array,
    bias_O1: Array,
    gyro_bias_O: Array | None,
    manifold: Hyperboloid,
    c: float,
    input_space: str,
    v_max: float,
) -> Float[Array, "batch out_dim"]:
    """Pure-function PLFC forward pass for the hyperboloid model.

    Used by HyperboloidPLFCLinear and HyperboloidILNNConv2D. Computes MLR
    scores, guards them, maps back to the hyperboloid via element-wise sinh
    diffeomorphism, and optionally applies an intrinsic gyro-bias.
    """
    # Map to manifold if needed (static branch - JIT friendly)
    if input_space == "tangent":
        x_BAi = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BAi, c)

    # Compute multinomial logistic regression scores: (B, O) where O = out_dim-1
    v_BO = manifold.compute_mlr(x_BAi, kernel_OI, bias_O1, c)
    return _hyperboloid_plfc_lift(v_BO, gyro_bias_O, manifold, c, v_max)


def _hyperboloid_plfc_lift(
    v_BO: Float[Array, "batch out_spatial"],
    gyro_bias_O: Array | None,
    manifold: Hyperboloid,
    c: float,
    v_max: float,
) -> Float[Array, "batch out_dim"]:
    """The PLFC output stage: MLR scores -> sinh lift onto the hyperboloid -> optional gyro-bias.

    The tail of :func:`_hyperboloid_plfc_forward`, split out so that ``HyperboloidILNNConv2D``,
    which forms the MLR scores natively from a convolution, applies the same output stage.
    """
    # Output-side guard + sinh diffeomorphism + time reconstruction (shared with the Busemann FC
    # layer). The score v ∝ ‖kernel_row‖ is unbounded (compute_mlr bounds nothing -- its
    # smooth_clamp was removed in this release) and the element-wise sinh exponentiates it, so
    # sinh_lift_to_hyperboloid hard-clips sqrt(c)*v to ±v_max before the sinh (NOT expmap_0, which
    # applies sinh to the norm). The constructor's
    # _assert_v_max_safe keeps the bare jnp.sinh inside the helper safe from float32 overflow.
    res_BAo = sinh_lift_to_hyperboloid(v_BO, c, v_max=v_max)  # (B, Ao)

    # Intrinsic gyro-bias: y ← y ⊕ exp_0([0, b]) (Shi et al. 2026, Sec. 4.1)
    if gyro_bias_O is not None:
        bias_tangent_Ao = manifold.embed_spatial_0(gyro_bias_O)
        bias_point_Ao = manifold.expmap_0(bias_tangent_Ao, c)
        res_BAo = jax.vmap(manifold.addition, in_axes=(0, None, None))(res_BAo, bias_point_Ao, c)

    return res_BAo


_F32_SAFE_SINH = float(np.finfo(np.float32).max) ** 0.5  # ~1.84e19
_V_MAX_LIMIT = math.asinh(_F32_SAFE_SINH)  # ~45.0546


def _assert_v_max_safe(v_max: float) -> None:
    """Reject a ``v_max`` whose single clipped sinh entry cannot be squared in float32.

    The check bounds one entry: ``sinh(v_max) < sqrt(finfo(float32).max)`` (≈1.84e19, ``v_max`` ≲ 45.05).
    It cannot see the sum over the ``O`` outputs or the ``1/sqrt(c)`` factor (``c`` is only known at
    call time), so the hyperboloid time slot, reconstructed from ``sum(y_s**2)``, still overflows to
    ``inf`` (loudly) once ``O·sinh²(v_max)/c > finfo(float32).max``. The Poincaré Busemann output map
    does not square ``ω`` and cannot overflow for any ``O`` or ``c``. Stay near the default
    ``v_max=10`` (Shi et al. 2026).

    The check compares ``v_max`` with ``asinh`` of the bound in plain Python, with no JAX op, so the
    layers can be built inside ``jax.jit`` (a ``jnp`` op there returns a tracer, which ``float()``
    rejects). ``math.sinh(v_max)`` would raise ``OverflowError`` above ~710 instead.

    A ``v_max <= 0`` is rejected too: the clip to ``[-v_max, v_max]`` then maps every score to one
    constant (``-5.0`` gave ``-5`` everywhere), so the layer would send every input to one point.
    """
    if not v_max > 0.0:  # `not >` also rejects NaN
        raise ValueError(
            f"v_max={v_max} must be positive: the clip to [-v_max, v_max] would map every score to one "
            f"constant. Stay near the default v_max=10."
        )
    if not v_max < _V_MAX_LIMIT:
        raise ValueError(
            f"v_max={v_max} is too large: sinh(v_max) alone overflows float32 when squared. Even below "
            f"this bound the hyperboloid time slot overflows to inf once O·sinh²(v_max)/c exceeds the "
            f"float32 max (O spatial outputs), so stay near the default v_max=10."
        )


def _fgg_auto_gain(
    activation: Callable[[Array], Array] | None, init: str, use_weight_norm: bool, kernel_area: int = 1
) -> float:
    """The gain ``init_gain=None`` stands for on the FGG layers: under ``"fan_out"``, 1 without and √2 with a ReLU,
    divided by ``√kernel_area`` for a convolution.

    With variance ``gain²/d_out`` per entry (``"fan_out"``), the space-linear layer keeps
    ``E[c‖y_s‖²] = alpha·gain²·c‖x_s‖²``, ``alpha = 1`` without and ``1/2`` with a ReLU, so these gains
    keep ``E[sinh²(√c·r)]`` of the input radius ``r``. A convolution applies the same map to the HCat
    of its ``kh x kw`` window, whose squared spatial norm is the sum of the window's per-pixel
    ``‖x_s‖²``. Dividing the gain by ``√(kh·kw)`` (``kernel_area``) makes the output's
    ``E[c‖y_s‖²]`` the window's mean of the per-pixel ``c‖x_s‖²``, so a stack keeps the radius in the
    interior of the feature map. Windows at the border contain origin padding, whose spatial part is
    zero, so on small maps the radius still shrinks slowly. ``kernel_area = 1`` (the linear layer and a
    1x1 convolution) gives 1 and √2 exactly.

    For ``"fan_out"`` with any other activation the factor is unknown, and the caller must pass
    ``init_gain``. Every other scheme is fixed by its own definition (``"kaiming"`` already holds the
    ReLU factor, ``"lorentz_kaiming"`` and ``"eye"`` are the reference's draws), and under weight
    normalization the gain is normalized away; there the automatic gain is 1 for every activation and
    every kernel area, which keeps the scheme's draw bit for bit.
    """
    if init != "fan_out" or use_weight_norm:
        return 1.0
    # Python floats from Python ints: the same weights with and without jax_enable_x64.
    if activation is None:
        return (1.0 / kernel_area) ** 0.5
    if activation is jax.nn.relu:
        return (2.0 / kernel_area) ** 0.5
    raise ValueError(
        f"init_gain=None (automatic) has a gain for no activation (1) and for jax.nn.relu (2 ** 0.5) only, "
        f"each divided by the square root of the kernel area in a convolution; "
        f"pass init_gain explicitly for activation={activation!r} (1.0 draws without a gain)."
    )


def _fgg_weight_init(
    key: Array,
    in_spatial: int,
    out_spatial: int,
    in_ambient: int,
    out_ambient: int,
    init: str,
    param_dtype: DTypeLike,
    init_gain: float | None = 1.0,
    activation: Callable[[Array], Array] | None = None,
    use_weight_norm: bool = False,
    kernel_area: int = 1,
) -> Float[Array, "in_spatial out_spatial"]:
    """Euclidean weight ``U`` of shape ``(I, O)`` for FGG layers (Klis et al. 2026).

    Shared by ``HyperboloidFGGLinear`` and ``HyperboloidFGGConv2D``. The fan-in std variants compute their
    std from the *ambient* dimensions (``in_ambient``/``out_ambient`` = spatial + 1);
    ``"fan_out"`` uses the *output spatial* dim. The random draws are made in float32
    (float64 for a float64 ``param_dtype``), so a seed gives the same weights with and
    without ``jax_enable_x64``, and the result is pinned to ``param_dtype`` so a global
    ``jax_enable_x64`` does not promote the bare ``jnp.eye`` to float64.

    Parameters
    ----------
    key : Array
        PRNG key for the random init branches.
    in_spatial, out_spatial : int
        Spatial weight dims ``I = in_ambient - 1``, ``O = out_ambient - 1``.
    in_ambient, out_ambient : int
        Ambient dims (including the time coordinate) used for the fan-in std formulas.
    init : str
        One of ``"eye"``, ``"xavier"``, ``"kaiming"``, ``"lorentz_kaiming"``,
        ``"fan_out"``, ``"mlr"``. ``"fan_out"`` draws a Gaussian with
        std ``sqrt(1 / out_spatial)`` (fan-out), which combined with ``init_gain`` gives an
        effective column std of ``init_gain / sqrt(out_spatial)`` — norm-preserving output
        (``||z|| ~= init_gain * ||x_spatial||``) suitable for unnormalized FGG stacks.
    param_dtype : DTypeLike
        Storage dtype the returned weight is pinned to.
    init_gain : float or None, optional
        Multiplier applied to the random (non-``"eye"``) branches (default: 1.0). For
        ``"fan_out"`` this scales the norm-preservation factor. No-op for ``"eye"``
        (its ``0.5 * eye`` identity scale must not be rescaled). None picks it from
        ``activation`` and ``kernel_area`` (:func:`_fgg_auto_gain`).
    activation : callable or None, optional
        The layer's activation; read only when ``init_gain`` is None.
    use_weight_norm : bool, optional
        Whether the layer stores the draw as a weight-normalized direction; read only when
        ``init_gain`` is None.
    kernel_area : int, optional
        Number of pixels ``kh·kw`` in a convolution's window, a Python int (default: 1, the
        linear layer). Read only when ``init_gain`` is None: under ``"fan_out"`` without weight
        normalization the automatic gain is divided by its square root, which keeps the radius
        in the interior of a convolution's feature map.

    Returns
    -------
    Array, shape (I, O)
        Euclidean weight matrix in ``param_dtype``.
    """
    # Every draw names its dtype: a draw without `dtype` is float64 under x64, a different random
    # stream from the float32 one, so the same seed gave different weights with x64 on. The draw is
    # float32 for every `param_dtype` up to 32 bits (cast below), so bfloat16/float16 parameters keep
    # the weights a float32 draw rounds to, and float64 only for a float64 `param_dtype`.
    # The scale is computed in the same dtype (`init_dtype`): a bare `jnp.sqrt(1.0 / n)` is float64
    # under x64 and rounds differently from the float32 one at some sizes.
    if init_gain is None:
        init_gain = _fgg_auto_gain(activation, init, use_weight_norm, kernel_area)
    draw_dtype = init_dtype(param_dtype)
    shape = (in_spatial, out_spatial)

    def std(ratio: float) -> Array:
        return jnp.sqrt(jnp.asarray(ratio, dtype=draw_dtype))

    if init == "eye":
        U_IO = 0.5 * jnp.eye(in_spatial, out_spatial)
    elif init == "xavier":
        U_IO = jax.random.normal(key, shape, dtype=draw_dtype) * std(1.0 / (in_ambient + out_ambient))
    elif init == "kaiming":
        U_IO = jax.random.normal(key, shape, dtype=draw_dtype) * std(2.0 / in_ambient)
    elif init == "lorentz_kaiming":
        U_IO = jax.random.normal(key, shape, dtype=draw_dtype) * std(1.0 / in_ambient)
    elif init == "fan_out":
        # Fan-out std sqrt(1/out_spatial): output spatial norm tracks the input
        # (norm-preserving) instead of growing as sqrt(out_channels) like fan-in.
        # max(.,1) guards the degenerate out_spatial == 0 case (out_features == 1).
        U_IO = jax.random.normal(key, shape, dtype=draw_dtype) * std(1.0 / max(out_spatial, 1))
    elif init == "mlr":
        U_IO = jax.random.normal(key, shape, dtype=draw_dtype) * std(5.0 / in_ambient)
    else:
        raise ValueError(f"init must be 'eye', 'xavier', 'kaiming', 'lorentz_kaiming', 'fan_out', or 'mlr', got '{init}'")

    # Apply init_gain to the random branches only -- the 0.5*eye identity init is not rescaled.
    if init != "eye":
        U_IO = U_IO * init_gain

    # Pin storage dtype (under global x64 the bare jnp.eye / jax.random.normal would be float64).
    return U_IO.astype(param_dtype)


def _get_effective_kernel(
    kernel: Array | None,
    kernel_dir: Array | None,
    kernel_scale: Array | None,
    use_weight_norm: bool,
    eps: float,
    dtype: DTypeLike | None = None,
) -> Array:
    """Compute effective weight matrix, handling weight normalization.

    ``dtype``, when given, is the dtype the parameters are cast to before anything is computed
    from them (the FGG layers pass the wider of the parameter and input dtypes); None computes in
    the parameters' own dtype.
    """
    if dtype is not None:
        kernel, kernel_dir, kernel_scale = (None if p is None else p.astype(dtype) for p in (kernel, kernel_dir, kernel_scale))
    if use_weight_norm:
        assert kernel_scale is not None and kernel_dir is not None
        g_pos_O = jax.nn.softplus(kernel_scale)  # (O,) force positive magnitudes
        # Column norms (axis 0) via `safe_norm` on the transpose, floored at sqrt(eps) so the
        # division below stays finite: `sqrt(sum(v**2) + eps) == floor_at(||v||, sqrt(eps))` to
        # rounding, with nothing squared.
        v_norm_O = floor_at(safe_norm(kernel_dir.T), jnp.sqrt(jnp.asarray(eps, dtype=kernel_dir.dtype)))  # (O,)
        return g_pos_O[None, :] * kernel_dir / v_norm_O[None, :]  # (I, O)
    assert kernel is not None
    return kernel


def _fgg_linear_forward(
    x_BAi: Float[Array, "batch in_features"],
    U_IO: Array,
    bias_O: Array,
    c: float,
    activation: Callable[[jax.Array], jax.Array] | None,
    eps: float,
) -> Float[Array, "batch out_features"]:
    """Pure-function FGG forward: build_spacelike_V -> matmul -> activation -> time reconstruct."""
    V_AiO = _fgg_spacelike_V(U_IO, bias_O, c, eps, x_BAi.dtype)  # (Ai, O)

    # Minkowski inner products via matmul (metric in V), pinned HIGHEST. The Minkowski metric is
    # absorbed into V, so the -x0*V0 + <x_s, V_s> cancellation happens *inside* this single
    # accumulation, and TF32 would leave ~1e-3 of the pre-cancellation magnitude in the result.
    # That error reaches the outputs of a trained network: replayed against float64, a Procgen
    # PPO agent with an encoder of 15 HyperboloidFGGConv2D and one HyperboloidFGGLinear (c = 0.1, trained on an A100
    # under the JAX default) had 120 changed greedy actions over 72 checkpoints and, without a
    # radius cap, actor logits up to 0.14 off; with these 16 products at HIGHEST no action
    # changes and the logits are within 1.03e-4. The measurement, and what it does not cover:
    # hyperbolix.utils.precision.
    z_BO = jnp.matmul(x_BAi, V_AiO, precision=MATMUL_PRECISION)  # (B, O)

    return _fgg_point_from_product(z_BO, c, activation)


def _fgg_spacelike_V(
    U_IO: Array,
    bias_O: Array,
    c: float | Array,
    eps: float,
    x_dtype: DTypeLike,
) -> Float[Array, "in_features out_spatial"]:
    """FGG's ``V`` (Minkowski metric absorbed into the time row) in the input dtype ``x_dtype``.

    Shared by ``_fgg_linear_forward`` and the native convolution of ``HyperboloidFGGConv2D``.
    """
    # Build V_mink from (kernel, bias) -- Minkowski metric absorbed -- in the wider of the parameter
    # and input dtypes, then round it to the input dtype once. In the parameters' own dtype, float32
    # parameters cost a float64 input ~9 digits of V (relative error ~5e-8) and bfloat16 parameters
    # rounded a float32 forward's V to bfloat16; formed in the input dtype, a bfloat16 forward with
    # float32 parameters (the usual mixed precision) would run the sinh/cosh in bfloat16. For equal
    # dtypes the casts are no-ops and V is the same bit for bit.
    v_dtype = jnp.promote_types(U_IO.dtype, x_dtype)
    V_AiO = build_spacelike_V(U_IO.astype(v_dtype), bias_O.astype(v_dtype), c, eps=eps)  # (Ai, O)
    return V_AiO.astype(x_dtype)


def _fgg_point_from_product(
    z_BO: Float[Array, "batch out_spatial"],
    c: float | Array,
    activation: Callable[[jax.Array], jax.Array] | None,
) -> Float[Array, "batch out_features"]:
    """FGG output point from the product ``z = x @ V``: activation, then time from the constraint.

    Shared by ``_fgg_linear_forward`` and the native convolution of ``HyperboloidFGGConv2D``.
    """
    # Apply Euclidean activation (Lorentzian wrapping implicit via cancellation)
    if activation is not None:
        z_BO = activation(z_BO)

    # Reconstruct hyperboloid point: spatial = z, time from the constraint, in ONE reduction over
    # z. Same spelling (and the same cancellation argument) as Hyperboloid._proj: the sum of
    # squares is kept intact under the sqrt. Plain `jnp.sqrt` -- the argument is >= 1/c > 0.
    # `sum(z**2)` overflows float32 past coordinate 1.8e19 -- geodesic radius ~45 at c = 1, ~139 at
    # c = 0.1 -- where the network producing it is already diverging; past it the output is
    # non-finite, the intended signal -- NaN or `inf`, depending on the input, since the overflow
    # enters through the preceding matmul rather than through `z` alone.
    inv_c = jnp.asarray(1.0, dtype=z_BO.dtype) / jnp.asarray(c, dtype=z_BO.dtype)
    y_0_B1 = jnp.sqrt(jnp.sum(z_BO**2, axis=-1, keepdims=True) + inv_c)  # (B, 1)

    return jnp.concatenate([y_0_B1, z_BO], axis=-1)  # (B, Ao)


class HyperboloidFHCNNLinear(nnx.Module):
    """
    Fully Hyperbolic Convolutional Neural Networks fully connected layer (Hyperboloid model).

    Computation steps:
        0) Project the input tensor to the manifold (optional)
        1) Apply activation (optional)
        2) a) If normalize is True, compute the time and space coordinates of the output by applying a scaled sigmoid
              of the weight and biases transformed coordinates of the input or the result of the previous step.
           b) If normalize is False, compute the weight and biases transformed space coordinates of the input or the
              result of the previous step and set the time coordinate such that the result lies on the manifold.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (spatial + 1, the time coordinate included).
    out_dim : int
        Ambient output dimension (spatial + 1, the time coordinate included).
    input_space : str
        Type of the input tensor: ``"tangent"`` (a tangent vector at the origin, mapped onto the
        hyperboloid with ``expmap_0``) or ``"manifold"`` (a hyperboloid point).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    init : str or None
        Kernel initialization scheme. ``"fan_out"``: uniform with variance ``1/(out_dim - 1)``, one over
        the number of spatial outputs, i.e. ``U(-sqrt(3/(out_dim - 1)), sqrt(3/(out_dim - 1)))`` (the
        kernel's time row, discarded by ``normalize=False``, is no output). With ``normalize=False`` and
        zero bias it keeps ``E[c‖y_s‖²] = 1 + 2c‖x_s‖²``. A deep stack then does not collapse toward
        the origin as with ``"reference"``, but in a plain stack the distance from the origin still
        grows by about 0.4 per layer.
        ``"reference"``: the init of Bdeir et al. 2023, ``U(-0.02, 0.02)``, whose gain
        ``0.02²·(out_dim - 1)/3`` maps a deep ``normalize=False`` stack toward the origin.
        None (default) picks ``"fan_out"`` with ``normalize=False`` and ``"reference"`` with
        ``normalize=True``. The bias starts at zero.
    init_sigmoid_scale : float
        Initial value of the sigmoid scale parameter ``scale`` (used when ``normalize=True``,
        default: 2.3).
    learnable_scale : bool
        Whether the scale parameter should be learnable (default: False)
    eps : float
        Origin threshold of the ``normalize=True`` branch: a row whose linear output has a spatial
        part of norm at most ``max(eps, 1e-15)`` (the norm floor) maps to the hyperboloid origin
        (default: 1e-5). Unused when ``normalize=False``.
    activation : callable or None
        Activation function to apply before the linear transformation (default: None).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    normalize : bool
        Whether to normalize the space coordinates before rescaling (default: False).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (input_space, activation,
        normalize) are treated as static and will be baked into the compiled function.

    Relationship to HTC/HRC:
        When ``normalize=False`` (one curvature ``c`` in and out), this layer uses the same time reconstruction
        pattern as ``hyperboloid_htc``: ``time = sqrt(||space||^2 + 1/c)``. The key difference is
        that FHCNN applies a linear transform to the full input and discards the computed time,
        while ``hyperboloid_htc`` uses the linear output directly as spatial components. When
        ``normalize=True``, FHCNN uses a learned sigmoid scaling which differs from both.

    See Also
    --------
    hyperboloid_htc : Hyperbolic Transformation Component with curvature change support.
        Similar time reconstruction pattern when normalize=False.
    HyperboloidHTCLinear : Module wrapper for hyperboloid_htc with learnable linear transformation.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic convolutional neural networks for computer vision."
        arXiv preprint arXiv:2303.15919 (2023).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        init: str | None = None,
        init_sigmoid_scale: float = 2.3,
        learnable_scale: bool = False,
        eps: float = 1e-5,
        activation: Callable[[Array], Array] | None = None,
        normalize: bool = False,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        _check_input_space(input_space)
        # One ambient output is a time slot with no spatial part: normalize=False maps every input to the
        # origin, normalize=True to a time coordinate off the sheet, and the fan_out bound divides by zero.
        if out_dim < 2:
            raise ValueError(
                f"out_dim must be at least 2 (ambient: the time coordinate plus one spatial output), got {out_dim}"
            )
        if init is None:
            init = "reference" if normalize else "fan_out"
        if init not in ("fan_out", "reference"):
            raise ValueError(f"init must be 'fan_out', 'reference' or None, got '{init}'")

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.eps = eps
        self.activation = activation
        self.normalize = normalize
        self.dtype = dtype

        # Trainable parameters: kernel (out_dim, in_dim)
        if init == "fan_out":
            # Variance 1/(out_dim - 1), one over the spatial output count; the bound is a Python float and the
            # draw runs in init_dtype(param_dtype), so a seed gives the same weights with and without jax_enable_x64.
            bound = (3.0 / (out_dim - 1)) ** 0.5
            weight_init = jax.random.uniform(
                rngs.params(), (out_dim, in_dim), dtype=init_dtype(param_dtype), minval=-bound, maxval=bound
            ).astype(param_dtype)
        else:
            # "reference": U(-0.02, 0.02) (Bdeir et al. 2023)
            bound = 0.02
            weight_init = jax.random.uniform(rngs.params(), (out_dim, in_dim), dtype=param_dtype, minval=-bound, maxval=bound)
        self.kernel = nnx.Param(weight_init)
        self.bias = nnx.Param(jnp.zeros((1, out_dim), dtype=param_dtype))

        # Scale parameter for sigmoid
        if learnable_scale:
            self.scale = nnx.Param(jnp.array(init_sigmoid_scale, dtype=param_dtype))
        else:
            # For non-learnable scale, store as regular Python float (static)
            self.scale = init_sigmoid_scale

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Forward pass through the FHCNN hyperbolic linear layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor where the hyperbolic_axis is last. x.shape[-1] must equal self.in_dim.
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Output on the Hyperboloid manifold
        """
        scale_val = self.scale[...] if isinstance(self.scale, nnx.Param) else self.scale
        return _fhcnn_forward(
            x,
            self.kernel[...],
            self.bias[...],
            _layer_hyperboloid(self.dtype, x),
            c,
            self.input_space,
            self.activation,
            self.normalize,
            scale_val,
            self.eps,
        )


class HyperboloidFHNNLinear(nnx.Module):
    """Fully Hyperbolic Neural Networks linear layer (Chen et al. 2021).

    Time-primary parameterization: the time coordinate is computed via scaled
    sigmoid with an additive floor at 1/sqrt(c), and spatial coordinates are
    rescaled so the output lies on the hyperboloid.

    Computation steps:
        0) Project the input tensor to the manifold (optional)
        1) Apply activation (optional)
        2) Apply dropout (optional)
        3) Linear transform: z = W @ x + b
        4) Time: y0 = exp(scale) * sigmoid(z0) + 1/sqrt(c) + eps
        5) Spatial: y_rem = sqrt(y0^2 - 1/c) / ||z_rem|| * z_rem
        6) Output: [y0, y_rem] on the hyperboloid

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (d+1, including time)
    out_dim : int
        Ambient output dimension (d+1, including time)
    input_space : str
        Type of the input tensor: ``"tangent"`` (a tangent vector at the origin, mapped onto the
        hyperboloid with ``expmap_0``) or ``"manifold"`` (a hyperboloid point).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    init_sigmoid_scale : float
        Initial value of the learnable sigmoid scale parameter ``scale`` (default: 2.3).
    eps : float
        Numerical stability epsilon (default: 1e-5)
    activation : callable or None
        Activation function to apply before the linear transformation (default: None).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    dropout_rate : float or None
        Dropout rate applied before the linear transformation (default: None).
    deterministic : bool, optional
        If True, dropout is disabled (default: False, training mode, as ``nnx.Dropout``:
        a layer built with a ``dropout_rate`` drops until ``model.eval()`` or an explicit
        ``deterministic=True``). Overridable at call time.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (input_space,
        activation) are treated as static and will be baked into the compiled function.

    Weight Initialization:
        Weights are initialized as tangent vectors at the hyperboloid origin: U(-0.02, 0.02)
        with the time column (column 0) zeroed. This is the init of ``LorentzLinear`` in the
        machine-translation code of Chen et al. 2021 (``mt/onmt/modules/hyper_nets.py``); the
        ``LorentzLinear`` of their graph code uses ``U(-1/sqrt(out), 1/sqrt(out))`` instead,
        also with the time column zeroed.

    Relationship to FHCNN:
        Both FHNN and FHCNN ensure outputs lie on the hyperboloid, but differ in which
        coordinate is primary. FHNN controls the time coordinate via sigmoid with an additive
        floor at 1/sqrt(c), then derives the spatial norm from the hyperboloid constraint.
        FHCNN (normalize=True) controls the spatial norm via sigmoid, then derives time.

    See Also
    --------
    HyperboloidFHCNNLinear : FHCNN layer with spatial-primary parameterization.
    HyperboloidPLFCLinear : PLFC layer using MLR + sinh diffeomorphism.

    References
    ----------
    Weize Chen, et al. "Fully hyperbolic neural networks."
        arXiv preprint arXiv:2105.14686 (2021).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        init_sigmoid_scale: float = 2.3,
        eps: float = 1e-5,
        activation: Callable[[Array], Array] | None = None,
        dropout_rate: float | None = None,
        deterministic: bool = False,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        _check_input_space(input_space)

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.eps = eps
        self.activation = activation
        self.dtype = dtype

        # FHNN weight init: U(-0.02, 0.02) with time column zeroed (tangent vectors at origin)
        bound = 0.02
        weight_init = jax.random.uniform(rngs.params(), (out_dim, in_dim), dtype=param_dtype, minval=-bound, maxval=bound)
        weight_init = weight_init.at[:, 0].set(0.0)
        self.kernel = nnx.Param(weight_init)
        self.bias = nnx.Param(jnp.zeros((1, out_dim), dtype=param_dtype))

        # Learnable scale for the sigmoid (always learnable in FHNN)
        self.scale = nnx.Param(jnp.array(init_sigmoid_scale, dtype=param_dtype))

        # Optional dropout
        if dropout_rate is not None and dropout_rate > 0:
            self.dropout = nnx.Dropout(dropout_rate, deterministic=deterministic, rngs=rngs)
        else:
            self.dropout = None

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
        *,
        deterministic: bool | None = None,
    ) -> Float[Array, "batch out_dim"]:
        """Forward pass through the FHNN hyperbolic linear layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor. x.shape[-1] must equal self.in_dim.
        c : float
            Curvature of the input and output hyperboloid (positive).
        deterministic : bool or None
            If True, dropout is disabled. None uses the inner ``nnx.Dropout``'s
            setting, which the constructor sets and ``model.eval()`` /
            ``model.train()`` / ``nnx.view`` change (default: None).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Output on the Hyperboloid manifold
        """
        # Build dropout closure for the pure function
        dropout_module = self.dropout
        if dropout_module is not None:
            dropout_fn = lambda z: dropout_module(z, deterministic=deterministic)  # noqa: E731
        else:
            dropout_fn = None

        return _fhnn_forward(
            x,
            self.kernel[...],
            self.bias[...],
            _layer_hyperboloid(self.dtype, x),
            c,
            self.input_space,
            self.activation,
            dropout_fn,
            self.scale[...],
            self.eps,
        )


class HyperboloidPLFCLinear(nnx.Module):
    """
    Point-to-hyperplane Lorentz fully connected (PLFC) layer (Hyperboloid model).

    Each output coordinate is the signed Lorentz distance from the input point to a
    learned Lorentz hyperplane (the Lorentz MLR score). The output point is recovered
    in closed form via the element-wise sinh diffeomorphism and the hyperboloid time
    constraint, so the signed distance from the output to the k-th coordinate
    hyperplane equals the k-th score (margin preservation, Shi et al. 2026, Thm. 1-2).
    This is the Lorentz analog of the HNN++ point-to-hyperplane FC formulation
    (Shimizu et al. 2020).

    Computation steps:
        0) Project the input tensor onto the manifold (optional)
        1) Compute the multinomial linear regression score(s) via ``compute_mlr``
        2) Hard-clamp the scaled scores ``sqrt(c)*v`` to ``±v_max`` (output-side guard)
        3) Apply element-wise sinh diffeomorphism to obtain spatial coordinates
        4) Reconstruct time coordinate from the hyperboloid constraint
        5) Optionally add an intrinsic gyro-bias ``y ← y ⊕ exp_0([0, b])``

    Parameters
    ----------
    in_dim : int
        Full input dimension (ambient, d+1)
    out_dim : int
        Full output dimension (ambient, d+1)
    input_space : str
        Type of the input tensor: ``"tangent"`` (a tangent vector at the origin, mapped onto the
        hyperboloid with ``expmap_0``) or ``"manifold"`` (a hyperboloid point).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    v_max : float
        Output-side guard: the sinh argument ``sqrt(c)*v`` is hard-clipped to
        ``±v_max``, bounding the output spatial norm by ``sinh(v_max)/sqrt(c)``
        (default: 10.0, matching the Shi et al. 2026 reference implementation).
    use_gyro_bias : bool
        If True, add a learnable intrinsic bias via Lorentz gyroaddition,
        ``y ← y ⊕ exp_0([0, b])`` with ``b`` initialized to zero — the gyrogroup
        identity, so the bias is a no-op at initialization (default: False).
    init : str
        Kernel initialization scheme (default: ``"row_norm"``). ``"row_norm"``: rows ``w_k`` of
        norm exactly 1 with uniformly distributed directions (normal rows rescaled); a layer with
        such rows keeps ``E[c‖y_s‖²] = (d_out/d_in)·c‖x_s‖²`` while the ``v_max`` clip is inactive,
        so with equal widths it keeps ``E[sinh²(√c·r)]`` of the input radius ``r`` (the expected radius
        itself sits slightly below the input's, as ``sinh²`` is convex). It is
        :class:`PoincarePPLinear`'s default, rows of norm 1/2 on the ball, in hyperboloid
        coordinates. ``"reference"``: the Shi et al. 2026 PLFC
        init, a normal draw with standard deviation 0.02, which shrinks the radius at every layer.
        The bias starts at zero.
    init_scale : float or None
        Overrides the scheme's scale: the row norm of ``"row_norm"`` (1.0), the standard deviation
        of ``"reference"`` (0.02). None (default) uses the scheme's. Large kernels push the
        pre-guard scores toward the ``v_max`` saturation regime.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (input_space,
        v_max) are treated as static and will be baked into the compiled function.

    References
    ----------
    Xianglong Shi, Ziheng Chen, Yunhan Jiang, and Nicu Sebe. "Intrinsic Lorentz Neural Network."
        ICLR 2026, Sec. 4.1 (PLFC layer, Theorem 1).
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
        v_max: float = 10.0,
        use_gyro_bias: bool = False,
        init: str = "row_norm",
        init_scale: float | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        _check_input_space(input_space)
        if init not in ("row_norm", "reference"):
            raise ValueError(f"init must be 'row_norm' or 'reference', got '{init}'")

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        _assert_v_max_safe(v_max)
        self.v_max = v_max
        self.dtype = dtype

        # Trainable parameters: kernel rows w_k (O, I) spatial
        in_spatial = in_dim - 1
        out_spatial = out_dim - 1
        if init == "row_norm":
            norm = 1.0 if init_scale is None else float(init_scale)  # a Python float: never promotes the kernel
            kernel_init = normal_rows_of_norm(rngs.params(), (out_spatial, in_spatial), norm, param_dtype)
        else:
            # "reference": small normal init (Shi et al. 2026 PLFC)
            kernel_std = 0.02 if init_scale is None else float(init_scale)
            kernel_init = kernel_std * jax.random.normal(rngs.params(), (out_spatial, in_spatial), dtype=param_dtype)
        self.kernel = nnx.Param(kernel_init)
        self.bias = nnx.Param(jnp.zeros((out_spatial, 1), dtype=param_dtype))

        # Gyro-bias: spatial tangent vector at the origin, zero-initialized
        if use_gyro_bias:
            self.gyro_bias = nnx.Param(jnp.zeros((out_spatial,), dtype=param_dtype))
        else:
            self.gyro_bias = None

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Forward pass through the PLFC hyperboloid linear layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor. x.shape[-1] must equal self.in_dim.
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Output on the Hyperboloid manifold
        """
        return _hyperboloid_plfc_forward(
            x,
            self.kernel[...],
            self.bias[...],
            self.gyro_bias[...] if self.gyro_bias is not None else None,
            _layer_hyperboloid(self.dtype, x),
            c,
            self.input_space,
            self.v_max,
        )


class HyperboloidHTCLinear(nnx.Module):
    """Hyperbolic Transformation Component with learnable linear transformation.

    This module wraps a Euclidean linear layer with the HTC operation, enabling
    learnable transformations between hyperboloid manifolds with different curvatures.

    Parameters
    ----------
    in_dim : int
        Input ambient dimension (time coordinate included).
    out_dim : int
        Output ambient dimension (time coordinate included). The linear map produces the
        ``out_dim - 1`` spatial coordinates; the time coordinate is reconstructed.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    use_bias : bool, optional
        Whether to include a bias term (default: True).
    init_scale : float or None, optional
        Bound of the uniform weight initialization: weights are drawn from
        Uniform(-init_scale, init_scale). The default ``None`` resolves to the
        fan-in-aware, norm-preserving bound ``sqrt(3 / in_dim)`` (per-layer
        input-Jacobian gain ~= 1; see Notes) (default: None).
    eps : float, optional
        Small value for numerical stability (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype. The input
        is cast to it and the parameters are cast to the compute dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Attributes
    ----------
    kernel : nnx.Param
        Weight matrix of shape (in_dim, out_dim - 1).
    bias : nnx.Param or None
        Bias vector of shape (out_dim - 1,) if use_bias=True, else None.
    eps : float
        Numerical stability parameter.

    Notes
    -----
    Weight Initialization:
        The default bound ``sqrt(3 / in_dim)`` gives unit input gain: ``U(-a, a)``
        has entry std ``a / sqrt(3)``, and ``hyperboloid_htc`` applies no nonlinearity to the
        matmul output, so the per-layer input-Jacobian RMS gain is
        ``(a / sqrt(3)) * sqrt(in_dim) ~= 1``. It keeps the spread of the spatial
        coordinates; without an activation the distance from the origin still grows by
        about 0.4 per layer. A fixed bound such as ``U(-0.02, 0.02)`` (the init of the
        FHNN/FHCNN layers, not of the Hypformer reference) is contractive at usual widths:
        its gain ``0.02 / sqrt(3) * sqrt(in_dim)`` is ~0.09 at
        ``in_dim=65``, so stacks of two or more layers collapse
        input-dependent variation below the float32 noise floor. The stack then
        becomes a constant map with near-zero gradients, and training does not move
        from its first step.

        The official Hypformer reference initializes with Xavier-uniform and gain
        ``sqrt(2)``, i.e. ``bound = 2 * sqrt(3 / (in_dim + out_dim - 1))``
        (per-layer gain ~= sqrt(2) at equal widths), intended for its
        ReLU + LayerNorm regime where normalization absorbs the growth. Recover it
        by passing that bound as ``init_scale``; for bare ReLU stacks without
        normalization, the He-style ``init_scale = sqrt(6 / in_dim)`` compensates
        the ReLU variance halving.

        Caution: the default has been tested in shallow stacks (depth <= 2) behind a
        Euclidean trunk at moderate curvature (c=0.5). In deep fully hyperbolic stacks
        or at large ``c``, any gain above 1 compounds as ``gain**depth``; monitor the
        output norms.

    See Also
    --------
    hyperbolix.nn.hyperboloid_core.hyperboloid_htc : Core HTC function for functional transformations.
    HyperboloidFHCNNLinear : Alternative hyperbolic linear layer with sigmoid scaling.

    References
    ----------
    Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
    Hyperbolic Space", 2025.

    Examples
    --------
    >>> from flax import nnx
    >>> from hyperbolix.nn import HyperboloidHTCLinear
    >>> from hyperbolix.manifolds import Hyperboloid
    >>>
    >>> # Create layer
    >>> layer = HyperboloidHTCLinear(in_dim=5, out_dim=9, rngs=nnx.Rngs(0))
    >>>
    >>> # Forward pass
    >>> import jax
    >>> import jax.numpy as jnp
    >>> manifold = Hyperboloid()
    >>> x = jnp.ones((32, 5))  # batch of 32 points
    >>> x = jax.vmap(manifold.proj, in_axes=(0, None))(x, 1.0)
    >>> y = layer(x, 1.0, c_out=2.0)
    >>> y.shape
    (32, 9)
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        rngs: nnx.Rngs,
        use_bias: bool = True,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Norm-preserving fan-in bound: U(-a, a) has entry std a/sqrt(3), and hyperboloid_htc applies
        # no nonlinearity to the matmul output, so the per-layer input-Jacobian RMS gain
        # is (a/sqrt(3)) * sqrt(in_dim) ~= 1 for a = sqrt(3/in_dim). Any fixed
        # width-independent bound cannot hold gain ~= 1: a 0.02 bound gives gain
        # ~0.09 at in_dim=65, so depth>=2 stacks contract input variation below
        # the float32 noise floor (constant map, zero gradients, frozen training).
        # in_dim counts the near-constant time column -- slightly conservative.
        if init_scale is None:
            # float(): see the note in HyperboloidILNNConv2D -- `float.__pow__` returns Any,
            # so without it the narrowing from `float | None` to `float` does not happen.
            init_scale = float((3.0 / in_dim) ** 0.5)
        out_spatial = out_dim - 1  # the linear map produces the spatial coordinates
        self.kernel = nnx.Param(
            jax.random.uniform(rngs.params(), (in_dim, out_spatial), dtype=param_dtype, minval=-init_scale, maxval=init_scale)
        )
        if use_bias:
            self.bias = nnx.Param(jnp.zeros((out_spatial,), dtype=param_dtype))
        else:
            self.bias = None
        self.eps = eps
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
        *,
        c_out: float | None = None,
        return_space: bool = False,
    ) -> Float[Array, "batch out_dim"] | Float[Array, "batch out_dim_minus_1"]:
        """Apply HTC linear transformation.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input points on hyperboloid with curvature c.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature. None (the default) means the same as ``c``, so the
            output stays on the input's sheet.
        return_space : bool, optional
            If True, return only the spatial components ``(batch, out_dim - 1)``
            of the output point, already scaled by ``sqrt(c / c_out)``, i.e.
            exactly ``y[..., 1:]`` of the full output (HELM ``LorentzLinear``'s
            ``return_space``). The time coordinate is not computed (default: False).

        Returns
        -------
        y : Array of shape (batch, out_dim), or (batch, out_dim - 1) if return_space
            Output points on hyperboloid with curvature c_out, or their spatial part.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def linear_fn(z):
            # Cast params to the working dtype so float64 weights (from global
            # jax_enable_x64) don't promote a float32 computation to float64.
            # Layer weight GEMM: no `precision` kwarg, so it follows JAX's own
            # `jax_default_matmul_precision` (TF32 on Ampere/Hopper). See hyperbolix.utils.precision.
            out = jnp.matmul(z, self.kernel[...].astype(z.dtype))
            if self.bias is not None:
                out = out + self.bias[...].astype(z.dtype)
            return out

        # return_space: the scaled spatial part without the time coordinate, bit for bit y[..., 1:] of the full
        # output. Under jit the forward already dropped the dead time reduction; the backward did not.
        return hyperboloid_htc(
            x, linear_fn, c, c_out=c_out, eps=self.eps, return_space=return_space
        )  # (..., out_dim) or (..., out_dim - 1)


class HyperboloidFGGLinear(nnx.Module):
    """Fast and Geometrically Grounded Lorentz linear layer.

    Implements the FGG linear layer from Klis et al. 2026. The key insight is that
    the sinh/arcsinh cancellation in the Lorentzian activation chain simplifies the
    forward pass to: matmul with spacelike V matrix -> Euclidean activation ->
    time reconstruction, avoiding per-layer ``expmap``/``logmap`` calls and
    achieving linear growth of hyperbolic distance (vs logarithmic for Chen et al. 2022).

    Forward pass:
        1. Build spacelike V matrix from (U, b) with Minkowski metric absorbed
        2. z = x @ V   (Minkowski inner products via a single matmul)
        3. z = h(z)     (Euclidean activation, e.g. ReLU)
        4. y_0 = sqrt(||z||^2 + 1/c)   (time reconstruction)
        5. y = [y_0, z]   (on hyperboloid)

    Parameters
    ----------
    in_dim : int
        Input ambient dimension (D_in + 1), including time component.
    out_dim : int
        Output ambient dimension (D_out + 1), including time component.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    activation : Callable or None, optional
        Euclidean activation function applied after matmul (default: None).
    init : str, optional
        Weight initialization scheme: ``"eye"``, ``"xavier"``, ``"kaiming"``,
        ``"lorentz_kaiming"``, ``"fan_out"``, or ``"mlr"`` (default: ``"fan_out"``).
        The ``"fan_out"`` default (std ``init_gain·sqrt(1/out_spatial)``) is norm-preserving,
        a deliberate deviation from the Klis et al. 2026 classification reference: it suits
        unnormalized stacks (e.g. an RL backbone feeding a bounded Poincare-ball projection), where the reference's BatchNorm
        regime does not apply. Pass ``init="eye", init_bias=0.5`` to recover the
        reference-style init.
    use_weight_norm : bool, optional
        If True, reparameterize U as ``softplus(kernel_scale) * v / ||v||`` per output
        column (default: False). Note that ``init_gain`` and the ``"fan_out"`` scale are
        renormalized away in this mode; each column's norm is ``softplus(kernel_scale)``.
    init_kernel_scale : float or None, optional
        Column norm of U at init under ``use_weight_norm=True`` (default: None).
        None keeps the reference init ``kernel_scale = sqrt(1/(in_dim + out_dim))``,
        a column norm of ``softplus(sqrt(1/(in_dim + out_dim)))`` (about 0.7).
        A float ``s > 0`` stores ``kernel_scale = softplus^-1(s)``.
    init_bias : float, optional
        Initial value for bias entries (default: 0.0). A zero bias removes the
        ``~sqrt(out) * init_bias`` quadrature term that ``build_spacelike_V`` injects
        into the time row (``-||w|| * sinh(-sqrt(c) * b / ||w||)``); pair with
        ``"fan_out"`` for norm preservation.
    init_gain : float or None, optional
        Multiplier on the random init. With ``init="fan_out"`` it sets the effective column std
        to ``init_gain / sqrt(out_spatial)``. No-op for ``"eye"``; renormalized away under
        ``use_weight_norm=True``. None (default) picks it from ``activation`` under ``"fan_out"``
        without weight normalization: 1 without an activation, ``√2`` with ``jax.nn.relu`` (both
        keep ``E[sinh²(√c·r)]`` of the input radius ``r``), and a ``ValueError`` for any other
        activation, which needs an explicit value. For every other scheme and under
        ``use_weight_norm=True``, None is 1 for every activation, so ``init="lorentz_kaiming"`` or
        ``"eye"`` draw the reference's weights. ``init_gain=1.0`` draws without a gain for every
        activation.
    eps : float, optional
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The parameters
        are cast to the compute dtype.

    References
    ----------
    Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.nn import HyperboloidFGGLinear
    >>>
    >>> layer = HyperboloidFGGLinear(in_dim=33, out_dim=65, rngs=nnx.Rngs(0), activation=jax.nn.relu)
    >>> x = jnp.ones((8, 33))
    >>> # project to hyperboloid
    >>> x = x.at[:, 0].set(jnp.sqrt(jnp.sum(x[:, 1:]**2, axis=-1) + 1.0))
    >>> y = layer(x, 1.0)
    >>> y.shape
    (8, 65)
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        rngs: nnx.Rngs,
        activation: Callable[[jax.Array], jax.Array] | None = None,
        init: str = "fan_out",
        use_weight_norm: bool = False,
        init_kernel_scale: float | None = None,
        init_bias: float = 0.0,
        init_gain: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if init_kernel_scale is not None and not use_weight_norm:
            raise ValueError("init_kernel_scale requires use_weight_norm=True")
        in_spatial = in_dim - 1  # I
        out_spatial = out_dim - 1  # O

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.activation = activation
        self.use_weight_norm = use_weight_norm
        self.eps = eps
        self.dtype = dtype

        # Euclidean weight U (I, O). Default "fan_out" std sqrt(1/out_spatial) is
        # norm-preserving; init_gain scales the random init (no-op for "eye").
        U_init = _fgg_weight_init(
            rngs.params(),
            in_spatial,
            out_spatial,
            in_dim,
            out_dim,
            init,
            param_dtype,
            init_gain=init_gain,
            activation=activation,
            use_weight_norm=use_weight_norm,
        )

        # Weight normalization: decompose kernel = softplus(kernel_scale) * kernel_dir / ||kernel_dir||
        if use_weight_norm:
            # Reference: kernel_dir from the init scheme (normalized in forward), kernel_scale fixed magnitude
            self.kernel_dir = nnx.Param(U_init)  # (I, O) direction
            if init_kernel_scale is None:
                g_init_val = jnp.sqrt(jnp.asarray(1.0 / (in_dim + out_dim), dtype=init_dtype(param_dtype)))
            else:
                g_init_val = _inv_softplus(init_kernel_scale)
            self.kernel_scale = nnx.Param(jnp.full((out_spatial,), g_init_val, dtype=param_dtype))  # (O,)
        else:
            self.kernel = nnx.Param(U_init)  # (I, O)

        # Bias: init to init_bias
        self.bias = nnx.Param(jnp.full((out_spatial,), init_bias, dtype=param_dtype))  # (O,)

    def _get_kernel(self, dtype: DTypeLike | None = None) -> jax.Array:
        """Return the effective weight matrix, handling weight normalization.

        ``dtype``: compute (and return) it in this dtype instead of the parameters' own.
        """
        return _get_effective_kernel(
            self.kernel[...] if not self.use_weight_norm else None,
            self.kernel_dir[...] if self.use_weight_norm else None,
            self.kernel_scale[...] if self.use_weight_norm else None,
            self.use_weight_norm,
            self.eps,
            dtype=dtype,
        )

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Forward pass through the FGG linear layer.

        Parameters
        ----------
        x : Array, shape (B, Ai)
            Input points on the hyperboloid with curvature ``c``.
            Ai = in_dim (ambient dimension).
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        y_BAo : Array, shape (B, Ao)
            Output points on the hyperboloid with curvature ``c``.
            Ao = out_dim (ambient dimension).
        """
        x_BAi = _cast_to_compute_dtype(self.dtype, x)  # (B, Ai)
        # The weight-norm kernel (softplus, column norms) in the wider of the parameter and input
        # dtypes, like V in `_fgg_linear_forward`; a no-op for equal dtypes.
        U_IO = self._get_kernel(dtype=jnp.promote_types(self.bias[...].dtype, x_BAi.dtype))  # (I, O)
        return _fgg_linear_forward(x_BAi, U_IO, self.bias[...], c, self.activation, self.eps)
