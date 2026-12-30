"""Linear layers on the hyperboloid: HTC (Hypformer), FHCNN, FHNN, PLFC and FGG.

The functional HTC/HRC components are in ``hyperboloid_core``.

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

# MIN_NORM is the library-wide norm floor, imported so there is one value. `safe_sqrt` builds the
# per-sample one-reduction norms; `safe_norm`/`safe_hypot` serve the once-per-forward weight norms.
from hyperbolix.manifolds._mlr_common import _check_mlr_score_form
from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.utils.curvature import _inv_softplus
from hyperbolix.utils.math_utils import MIN_NORM, floor_at, safe_hypot, safe_norm, safe_sqrt
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import init_dtype, normal_rows_of_norm, orthogonal_hyperplane_rows, quotient_in_input_dtype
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
    # The manifold's dtype decides: a manifold-space input is cast to it, as `expmap_0` casts a tangent one.
    x_BI = manifold._cast(x_BI)
    if input_space == "tangent":
        x_BI = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BI, c)

    if activation is not None:
        x_BI = activation(x_BI)

    # Parameters and scale in the input's dtype, so float64 parameters (under x64) do not promote a float32
    # forward. A learnable scale is weakly typed at init but strongly float64 after the first optimizer step.
    kernel_OI = kernel_OI.astype(x_BI.dtype)
    bias_1O = bias_1O.astype(x_BI.dtype)
    scale_val = jnp.asarray(scale_val, dtype=x_BI.dtype)
    # Layer weight GEMM: follows `jax_default_matmul_precision` (TF32 on Ampere/Hopper by default).
    x_BO = jnp.einsum("bi,oi->bo", x_BI, kernel_OI) + bias_1O

    x0_B1 = x_BO[:, 0:1]  # (B, 1) -- time logit
    x_rem_BD = x_BO[:, 1:]  # (B, D) where D = out_dim - 1

    if normalize:
        # `safe_sqrt`, not `sqrt`: the spatial part is exactly zero at the origin, where sqrt'(0) = inf would
        # meet a zero cotangent as NaN. The floor stays around the sqrt (the norm is a divisor below).
        # Past spatial coordinate 1.8e19 the inf norm only divides: the output is a finite point off the
        # hyperboloid with a zero spatial gradient (a documented silent-overflow site).
        x_rem_norm_B1 = floor_at(safe_sqrt(jnp.sum(x_rem_BD**2, axis=-1, keepdims=True)), MIN_NORM)  # (B, 1)

        # Plain `jnp.exp`: a runaway scale past ~88.7 (float32) overflows and the loss goes non-finite, the
        # intended signal.
        scale_B1 = jnp.exp(scale_val) * jax.nn.sigmoid(x0_B1)  # (B, 1)

        # `1/c` in x's dtype, divided in the wider of the two dtypes.
        inv_c = quotient_in_input_dtype(1.0, c, x_BO.dtype)

        # sqrt(scale^2 + 1/c) as a hypot, so a finite scale past sqrt(FLT_MAX) cannot overflow. Do not add the
        # HyperbolicCV reference's 1e-5 under this root: it moves every output off the sheet.
        res0_B1 = safe_hypot(scale_B1, jnp.sqrt(inv_c))  # (B, 1)
        res_rem_BD = scale_B1 * x_rem_BD / x_rem_norm_B1  # (B, D)

        res_BA = jnp.concatenate([res0_B1, res_rem_BD], axis=-1)  # (B, A)

        # Near-zero spatial norm -> origin.
        origin_time_B1 = jnp.sqrt(inv_c) * jnp.ones_like(res0_B1)
        origin_BA = jnp.concatenate([origin_time_B1, jnp.zeros_like(res_rem_BD)], axis=-1)

        # The threshold is at least the norm floor, so an exactly zero spatial part maps to the origin even at eps = 0.
        mask_B1 = x_rem_norm_B1 <= max(eps, MIN_NORM)
        res_BA = jnp.where(mask_B1, origin_BA, res_BA)
    else:
        res_BA = _fhcnn_point_from_space(x_rem_BD, c)  # (B, A)

    return res_BA


def _fhcnn_point_from_space(x_rem_BD: Float[Array, "batch out_spatial"], c: float | Array) -> Float[Array, "batch out_dim"]:
    """The unnormalized FHCNN output point: the spatial part as given, time from the constraint.

    Shared by ``_fhcnn_forward(normalize=False)`` and the native convolution of
    ``HyperboloidFHCNNConv2D``, which forms ``x_rem`` without the discarded time logit.
    """
    # x0 = sqrt(sum(x_rem**2) + 1/c) in one reduction, as in Hyperboloid._proj: the intact sum of squares lets
    # the constraint check cancel its own rounding. The argument is >= 1/c > 0. Past coordinate 1.8e19 the
    # time slot is inf, the intended signal.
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
    """Pure-function FHNN forward pass of ``HyperboloidFHNNLinear`` (Chen et al. 2022)."""
    # The manifold's dtype decides (see `_fhcnn_forward`).
    x_BI = manifold._cast(x_BI)
    if input_space == "tangent":
        x_BI = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BI, c)

    if activation is not None:
        x_BI = activation(x_BI)

    if dropout_fn is not None:
        x_BI = dropout_fn(x_BI)

    # Parameters and scale in the input's dtype (see `_fhcnn_forward`).
    kernel_OI = kernel_OI.astype(x_BI.dtype)
    bias_1O = bias_1O.astype(x_BI.dtype)
    scale_val = jnp.asarray(scale_val, dtype=x_BI.dtype)
    # Layer weight GEMM: follows `jax_default_matmul_precision` (TF32 on Ampere/Hopper by default).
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
    z0_B1 = z_BO[:, 0:1]  # (B, 1)
    z_rem_BD = z_BO[:, 1:]  # (B, D) where D = out_dim - 1

    # y0 = m + 1/sqrt(c) with height m = exp(s)*sigmoid(z0) + eps > 0 (additive floor). Plain `jnp.exp`, as in
    # _fhcnn_forward.
    inv_sqrt_c = jnp.asarray(1.0, dtype=z_BO.dtype) / jnp.sqrt(jnp.asarray(c, dtype=z_BO.dtype))
    height_B1 = jnp.exp(scale_val) * jax.nn.sigmoid(z0_B1) + eps  # (B, 1)
    y0_B1 = height_B1 + inv_sqrt_c  # (B, 1)

    # ||y_s||^2 = y0^2 - 1/c = m*(m + 2/sqrt(c)), read off m, not off y0: adding 1/sqrt(c) to m and taking it
    # away again rounds m to the ulp of 1/sqrt(c), a large relative error at the eps floor in float32. Nothing
    # is squared, so only an overflowed exp(scale_val) = inf makes the norm inf.
    target_norm_B1 = jnp.sqrt(height_B1) * jnp.sqrt(height_B1 + 2.0 * inv_sqrt_c)  # (B, 1)

    # `safe_norm`: exactly 0 with a zero VJP at a zero spatial part (linalg.norm's VJP is NaN there and
    # survives the floor and the `where` below), and no sum of squares to overflow.
    z_rem_norm_B1 = safe_norm(z_rem_BD)[..., None]  # (B, 1)
    z_rem_norm_safe_B1 = floor_at(z_rem_norm_B1, eps)  # avoid division by zero
    y_rem_BD = target_norm_B1 / z_rem_norm_safe_B1 * z_rem_BD  # (B, D)

    res_BA = jnp.concatenate([y0_B1, y_rem_BD], axis=-1)  # (B, out_dim)

    # Near-zero spatial norm -> origin. `c` is cast before the sqrt: a Python-float sqrt would run in float64
    # under x64 and round differently from float32 at some `c`.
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
    score_form: str = "direct",
) -> Float[Array, "batch out_dim"]:
    """Pure-function PLFC forward pass of ``HyperboloidPLFCLinear``: MLR scores, then ``_hyperboloid_plfc_lift``."""
    if input_space == "tangent":
        x_BAi = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BAi, c)

    # MLR scores: (B, O) where O = out_dim - 1
    v_BO = manifold.compute_mlr(x_BAi, kernel_OI, bias_O1, c, score_form=score_form)
    return _hyperboloid_plfc_lift(v_BO, gyro_bias_O, manifold, c, v_max)


def _hyperboloid_plfc_lift(
    v_BO: Float[Array, "batch out_spatial"],
    gyro_bias_O: Array | None,
    manifold: Hyperboloid,
    c: float,
    v_max: float,
) -> Float[Array, "batch out_dim"]:
    """The PLFC output stage: MLR scores -> sinh lift onto the hyperboloid -> optional gyro-bias.

    Split out of ``_hyperboloid_plfc_forward`` so that ``HyperboloidILNNConv2D``, which forms the
    MLR scores with a native convolution, applies the same output stage.
    """
    # The score grows with ||kernel_row|| and compute_mlr bounds nothing, so the lift clips sqrt(c)*v to
    # ±v_max before the element-wise sinh (not expmap_0, which applies sinh to the norm).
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
    """Reject a ``v_max`` that is not positive, or whose clipped sinh entry cannot be squared in float32.

    The upper check bounds one entry, ``sinh(v_max) < sqrt(finfo(float32).max)`` (``v_max`` ≲ 45.05).
    It cannot see the sum over the ``O`` outputs or ``c``, so the rebuilt time coordinate still
    overflows to ``inf`` once ``O·sinh²(v_max)/c`` exceeds the float32 maximum. A ``v_max <= 0`` would
    map every score to one constant. The comparison runs in plain Python, so layers can be built
    inside ``jax.jit``; ``math.sinh(v_max)`` would raise ``OverflowError`` past ~710. The Poincaré
    Busemann output map does not square ``ω`` and cannot overflow for any ``O`` or ``c``.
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

    With entry variance ``gain²/d_out``, the layer keeps ``E[c‖y_s‖²] = alpha·gain²·c‖x_s‖²``, with
    ``alpha = 1`` without and ``1/2`` with a ReLU, so these gains keep ``E[sinh²(√c·r)]`` of the input
    radius ``r``. A convolution maps the HCat of its ``kh x kw`` window, whose squared spatial norm is
    the window's sum of per-pixel ``‖x_s‖²``; dividing by ``√(kh·kw)`` turns that sum into a mean, which
    keeps the radius in the interior of the feature map (border windows hold origin padding, so small
    maps still shrink slowly).

    Any other activation under ``"fan_out"`` raises: its factor is unknown. Every other scheme fixes
    its own scale, and weight normalization removes the gain, so both get 1, which keeps their draws
    bit for bit.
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
    """Euclidean weight ``U`` of shape ``(I, O)`` for ``HyperboloidFGGLinear`` and ``HyperboloidFGGConv2D``.

    The fan-in schemes take their std from the ambient dimensions, ``"fan_out"`` from the output
    spatial dimension. Draws are made in ``init_dtype(param_dtype)`` (float32, or float64 for a
    float64 ``param_dtype``), so a seed gives the same weights with and without ``jax_enable_x64``,
    and the result is cast to ``param_dtype``.

    Parameters
    ----------
    key : Array
        PRNG key for the random schemes.
    in_spatial, out_spatial : int
        Spatial dimensions ``I = in_ambient - 1``, ``O = out_ambient - 1``.
    in_ambient, out_ambient : int
        Ambient dimensions, used by the fan-in schemes.
    init : str
        ``"eye"``, ``"xavier"``, ``"kaiming"``, ``"lorentz_kaiming"``, ``"fan_out"`` or ``"mlr"``.
        ``"fan_out"`` draws a normal with std ``init_gain / sqrt(out_spatial)``, which keeps the
        output spatial norm near ``init_gain·||x_s||`` in an unnormalized stack.
    param_dtype : DTypeLike
        Storage dtype of the result.
    init_gain : float or None, optional
        Multiplier on the random schemes (default: 1.0); ``"eye"`` (``0.5·eye``) is not rescaled.
        None picks it with ``_fgg_auto_gain``.
    activation : callable or None, optional
        The layer's activation; read only when ``init_gain`` is None.
    use_weight_norm : bool, optional
        Whether the layer stores the draw as a weight-normalized direction; read only when
        ``init_gain`` is None.
    kernel_area : int, optional
        Pixels ``kh·kw`` in a convolution window (default: 1, the linear layer); read only when
        ``init_gain`` is None.

    Returns
    -------
    Array, shape (I, O)
        Euclidean weight matrix in ``param_dtype``.
    """
    # Every draw names its dtype: without it the draw is float64 under x64, a different random stream. The
    # scale is computed in the same dtype, since a bare `jnp.sqrt(1.0 / n)` is float64 under x64.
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
        # max(., 1) guards out_spatial == 0 (out_features == 1).
        U_IO = jax.random.normal(key, shape, dtype=draw_dtype) * std(1.0 / max(out_spatial, 1))
    elif init == "mlr":
        U_IO = jax.random.normal(key, shape, dtype=draw_dtype) * std(5.0 / in_ambient)
    else:
        raise ValueError(f"init must be 'eye', 'xavier', 'kaiming', 'lorentz_kaiming', 'fan_out', or 'mlr', got '{init}'")

    if init != "eye":
        U_IO = U_IO * init_gain

    # Pin the storage dtype (under x64 the bare jnp.eye is float64).
    return U_IO.astype(param_dtype)


def _get_effective_kernel(
    kernel: Array | None,
    kernel_dir: Array | None,
    kernel_scale: Array | None,
    use_weight_norm: bool,
    eps: float,
    dtype: DTypeLike | None = None,
) -> Array:
    """The effective weight matrix: ``kernel``, or ``softplus(kernel_scale)·kernel_dir/‖kernel_dir‖`` per column.

    ``dtype``, when given, is the dtype the parameters are cast to before anything is computed
    from them (the FGG layers pass the wider of the parameter and input dtypes); None computes in
    the parameters' own dtype.
    """
    if dtype is not None:
        kernel, kernel_dir, kernel_scale = (None if p is None else p.astype(dtype) for p in (kernel, kernel_dir, kernel_scale))
    if use_weight_norm:
        assert kernel_scale is not None and kernel_dir is not None
        g_pos_O = jax.nn.softplus(kernel_scale)  # (O,) force positive magnitudes
        # Column norms floored at sqrt(eps): equal to sqrt(sum(v**2) + eps) to rounding, with nothing squared.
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

    # Pinned HIGHEST: the metric sits in V, so -x0*V0 + <x_s, V_s> cancels inside this accumulation, and TF32
    # would leave ~1e-3 of the pre-cancellation magnitude; in a trained RL agent that changed greedy actions
    # (changelog, FGG matmul precision).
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
    # V is built in the wider of the parameter and input dtypes and rounded to the input dtype once: float32
    # parameters then cost a float64 input no digits, and a bfloat16 forward with float32 parameters does not
    # run the sinh/cosh in bfloat16. For equal dtypes the casts are no-ops.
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
    if activation is not None:
        z_BO = activation(z_BO)

    # Time from the constraint in one reduction over z, as in Hyperboloid._proj. Past coordinate 1.8e19 the
    # output is NaN or inf, depending on the input, since the overflow enters through the matmul.
    inv_c = jnp.asarray(1.0, dtype=z_BO.dtype) / jnp.asarray(c, dtype=z_BO.dtype)
    y_0_B1 = jnp.sqrt(jnp.sum(z_BO**2, axis=-1, keepdims=True) + inv_c)  # (B, 1)

    return jnp.concatenate([y_0_B1, z_BO], axis=-1)  # (B, Ao)


class HyperboloidFHCNNLinear(nnx.Module):
    """Fully connected layer of the fully hyperbolic CNN (Bdeir et al. 2024) on the hyperboloid.

    The input, optionally mapped from the tangent space at the origin and passed through
    ``activation``, goes through a Euclidean linear map, ``x' = W x + b``. With ``normalize=False``
    the output keeps the spatial part ``x'_s`` and rebuilds the time coordinate,
    ``(sqrt(||x'_s||^2 + 1/c), x'_s)``; this is the ``hyperboloid_htc`` pattern, except that the map
    acts on the whole input and its time output is discarded. With ``normalize=True`` the time logit
    sets the spatial norm, ``s = exp(scale)·sigmoid(x'_0)``, and the output is
    ``(sqrt(s^2 + 1/c), s·x'_s/||x'_s||)``.

    ``init=None`` picks ``"fan_out"`` under ``normalize=False``, a deliberate deviation from the
    paper's init that keeps unnormalized stacks from collapsing toward the origin; ``init="reference"``
    restores Bdeir et al.'s ``U(-0.02, 0.02)``, the default under ``normalize=True``.
    ``input_space``, ``activation`` and ``normalize`` are static under ``jax.jit``.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (spatial + 1, the time coordinate included).
    out_dim : int
        Ambient output dimension (spatial + 1, the time coordinate included), at least 2.
    input_space : str
        ``"tangent"`` (a tangent vector at the origin, mapped with ``expmap_0``) or ``"manifold"``
        (a hyperboloid point).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    init : str or None
        Kernel init. ``"fan_out"``: ``U(-sqrt(3/(out_dim - 1)), sqrt(3/(out_dim - 1)))``, variance one
        over the number of spatial outputs; with ``normalize=False`` and zero bias it keeps
        ``E[c‖y_s‖²] = 1 + 2c‖x_s‖²``, so a plain stack still moves about 0.4 further from the origin
        per layer. ``"reference"``: ``U(-0.02, 0.02)``, which maps a deep ``normalize=False`` stack
        toward the origin. None (default) picks ``"fan_out"`` with ``normalize=False`` and
        ``"reference"`` with ``normalize=True``. ``"spatial_fan_out"`` (``normalize=False`` only):
        the ``"fan_out"`` draw with the time column set to zero, which stays trainable; at zero bias
        and without activation it keeps the expected squared spatial norm of manifold inputs, also
        at unequal widths. The bias starts at zero.
    init_sigmoid_scale : float
        Initial value of the sigmoid scale parameter ``scale`` (used when ``normalize=True``,
        default: 2.3).
    learnable_scale : bool
        Whether ``scale`` is learnable (default: False).
    eps : float
        Origin threshold of the ``normalize=True`` branch: a row whose spatial part ``x'_s`` has norm
        at most ``max(eps, 1e-15)`` maps to the origin (default: 1e-5). Unused when
        ``normalize=False``.
    activation : callable or None
        Activation applied before the linear map (default: None).
    normalize : bool
        Whether the time logit sets the spatial norm (default: False).
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    See Also
    --------
    hyperboloid_htc : The same time rebuild, with a curvature change.
    HyperboloidHTCLinear : ``hyperboloid_htc`` with a learnable linear map.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic convolutional neural networks for computer vision."
        ICLR 2024, arXiv:2303.15919.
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
        if init not in ("fan_out", "reference", "spatial_fan_out"):
            raise ValueError(f"init must be 'fan_out', 'reference', 'spatial_fan_out' or None, got '{init}'")
        if init == "spatial_fan_out" and normalize:
            raise ValueError("spatial_fan_out init requires normalize=False")

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.eps = eps
        self.activation = activation
        self.normalize = normalize
        self.dtype = dtype

        # Trainable parameters: kernel (out_dim, in_dim)
        if init in ("fan_out", "spatial_fan_out"):
            # Python-float bound, draw in init_dtype(param_dtype): the same weights with and without x64.
            bound = (3.0 / (out_dim - 1)) ** 0.5
            weight_init = jax.random.uniform(
                rngs.params(), (out_dim, in_dim), dtype=init_dtype(param_dtype), minval=-bound, maxval=bound
            ).astype(param_dtype)
        else:
            # "reference": U(-0.02, 0.02) (Bdeir et al. 2024)
            bound = 0.02
            weight_init = jax.random.uniform(rngs.params(), (out_dim, in_dim), dtype=param_dtype, minval=-bound, maxval=bound)
        if init == "spatial_fan_out":
            weight_init = weight_init.at[:, 0].set(0)
        self.kernel = nnx.Param(weight_init)
        self.bias = nnx.Param(jnp.zeros((1, out_dim), dtype=param_dtype))

        if learnable_scale:
            self.scale = nnx.Param(jnp.array(init_sigmoid_scale, dtype=param_dtype))
        else:
            # A fixed scale stays a static Python float.
            self.scale = init_sigmoid_scale

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Apply the layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tangent vectors or hyperboloid points, as set by ``input_space``.
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Points on the hyperboloid with curvature ``c``.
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
    """Linear layer of the fully hyperbolic neural network (Chen et al. 2022) on the hyperboloid.

    The input, optionally mapped from the tangent space at the origin and passed through
    ``activation`` and dropout, goes through a linear map, ``z = W x + b``. The time logit sets the
    time coordinate, and the spatial part is rescaled onto the sheet:

        y_0 = exp(scale)·sigmoid(z_0) + eps + 1/sqrt(c),   y_s = sqrt(y_0^2 - 1/c)·z_s/||z_s||.

    A row with ``||z_s|| <= eps`` maps to the origin. The kernel starts as ``U(-0.02, 0.02)`` with
    the time column zero, the init of ``LorentzLinear`` in Chen et al.'s machine-translation code;
    because the sigmoid sets the output radius, the kernel's scale does not. ``input_space`` and
    ``activation`` are static under ``jax.jit``.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (d+1, including time).
    out_dim : int
        Ambient output dimension (d+1, including time).
    input_space : str
        ``"tangent"`` (a tangent vector at the origin, mapped with ``expmap_0``) or ``"manifold"``
        (a hyperboloid point).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    init_sigmoid_scale : float
        Initial value of the learnable sigmoid scale parameter ``scale`` (default: 2.3).
    eps : float
        Additive floor of ``y_0`` above ``1/sqrt(c)``, and the spatial norm at or below which a row
        maps to the origin (default: 1e-5).
    activation : callable or None
        Activation applied before the linear map (default: None).
    dropout_rate : float or None
        Dropout rate applied before the linear map (default: None).
    deterministic : bool, optional
        If True, dropout is disabled (default: False, training mode, as ``nnx.Dropout``:
        a layer built with a ``dropout_rate`` drops until ``model.eval()`` or an explicit
        ``deterministic=True``). Overridable at call time.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    See Also
    --------
    HyperboloidFHCNNLinear : The spatial part's norm comes from the sigmoid instead of the time coordinate.
    HyperboloidPLFCLinear : Point-to-hyperplane scores lifted with sinh.

    References
    ----------
    Weize Chen, et al. "Fully hyperbolic neural networks."
        ACL 2022, arXiv:2105.14686.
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

        # U(-0.02, 0.02) with the time column zeroed (tangent vectors at the origin)
        bound = 0.02
        weight_init = jax.random.uniform(rngs.params(), (out_dim, in_dim), dtype=param_dtype, minval=-bound, maxval=bound)
        weight_init = weight_init.at[:, 0].set(0.0)
        self.kernel = nnx.Param(weight_init)
        self.bias = nnx.Param(jnp.zeros((1, out_dim), dtype=param_dtype))

        # Always learnable in FHNN
        self.scale = nnx.Param(jnp.array(init_sigmoid_scale, dtype=param_dtype))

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
        """Apply the layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tangent vectors or hyperboloid points, as set by ``input_space``.
        c : float
            Curvature of the input and output hyperboloid (positive).
        deterministic : bool or None
            If True, dropout is disabled. None uses the inner ``nnx.Dropout``'s
            setting, which the constructor sets and ``model.eval()`` /
            ``model.train()`` / ``nnx.view`` change (default: None).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Points on the hyperboloid with curvature ``c``.
        """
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
    """Point-to-hyperplane Lorentz fully connected (PLFC) layer (Shi et al. 2026).

    Output ``k`` scores the input against a learned Lorentz hyperplane with the Lorentz MLR score
    (``Hyperboloid.compute_mlr``), and the scores are lifted to the hyperboloid in closed form by
    ``sinh_lift_to_hyperboloid``, ``y_s = sinh(clip(sqrt(c)·v, ±v_max))/sqrt(c)``, so that the
    output's signed distance to the ``k``-th coordinate hyperplane equals the clipped score
    ``clip(sqrt(c)·v_k, ±v_max)/sqrt(c)`` before translation
    (Shi et al. 2026, Thm. 1-2). An optional gyro-bias adds ``y ⊕ exp_0([0, b])``. It is the Lorentz
    analogue of the HNN++ layer (Shimizu et al. 2021).

    The default ``init="row_norm"`` deliberately deviates from the paper's init: rows of norm 1 keep
    the radius in an unnormalized stack, where the reference's std 0.02 shrinks it at every layer;
    ``init="reference"`` restores the reference, and ``init="orthogonal"`` keeps the radius of every
    input in a layer of equal widths. ``input_space``, ``v_max`` and ``score_form`` are static under
    ``jax.jit``.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (d+1).
    out_dim : int
        Ambient output dimension (d+1).
    input_space : str
        ``"tangent"`` (a tangent vector at the origin, mapped with ``expmap_0``) or ``"manifold"``
        (a hyperboloid point).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    v_max : float
        Clip bound on ``sqrt(c)·v``, which bounds the output spatial coordinates by
        ``sinh(v_max)/sqrt(c)`` (default: 10.0, the Shi et al. 2026 reference). Stay near the
        default: in float32 the time coordinate overflows to ``inf`` once
        ``(out_dim - 1)·sinh²(v_max)/c`` exceeds the float32 maximum.
    use_gyro_bias : bool
        If True, add a learnable intrinsic bias ``y ⊕ exp_0([0, b])`` with ``b`` starting at zero, the
        identity (default: False).
    init : str
        Kernel init (default: ``"row_norm"``). ``"row_norm"``: rows of norm exactly 1 with uniform
        directions; while the clip is inactive the layer keeps ``E[c‖y_s‖²] = (d_out/d_in)·c‖x_s‖²``,
        so equal widths keep ``E[sinh²(√c·r)]`` of the input radius ``r``. It equals
        ``PoincarePPLinear``'s default (rows of norm 1/2 on the ball) in hyperboloid coordinates. ``"reference"``: normal with
        std 0.02 (Shi et al. 2026). ``"orthogonal"`` (``in_dim == out_dim`` only): orthogonal rows of
        norm 1; while the bias is zero and the clip is inactive, the layer keeps every pairwise
        distance of manifold inputs in exact arithmetic. It takes no ``init_scale``. The bias starts
        at zero.
    score_form : str
        How the score's ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``, as
        in ``Hyperboloid.compute_mlr``. ``"combined"`` regroups the argument so that a large offset
        ``|√c·bias|`` does not multiply the float32 error of a far input near its hyperplane. It
        evaluates one (batch, out_dim - 1, in_dim - 1) array of differences, where the direct form
        is one matrix product. Static. Any other value raises ``ValueError``.
    init_scale : float or None
        Overrides the scheme's scale: the row norm of ``"row_norm"`` (1.0) or the std of
        ``"reference"`` (0.02); None (default) keeps it. Larger kernels push the scores toward the
        ``v_max`` clip.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    References
    ----------
    Xianglong Shi, Ziheng Chen, Yunhan Jiang, and Nicu Sebe. "Intrinsic Lorentz Neural Network."
        ICLR 2026, Sec. 4.1 (PLFC layer, Theorem 1).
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
        v_max: float = 10.0,
        use_gyro_bias: bool = False,
        init: str = "row_norm",
        score_form: str = "direct",
        init_scale: float | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        _check_input_space(input_space)
        _check_mlr_score_form(score_form)
        self.score_form = score_form
        if init not in ("row_norm", "reference", "orthogonal"):
            raise ValueError(f"init must be 'row_norm', 'reference' or 'orthogonal', got {init!r}")
        if init == "orthogonal" and init_scale is not None:
            raise ValueError("orthogonal init has a fixed row norm, leave init_scale=None")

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
        if init == "orthogonal":
            kernel_init = orthogonal_hyperplane_rows(rngs.params(), (out_spatial, in_spatial), 1.0, param_dtype)
        elif init == "row_norm":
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
        """Apply the layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tangent vectors or hyperboloid points, as set by ``input_space``.
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Points on the hyperboloid with curvature ``c``.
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
            score_form=self.score_form,
        )


class HyperboloidHTCLinear(nnx.Module):
    """Hyperbolic Transformation Component with a learnable linear map (Hypformer, Yang et al. 2024).

    ``hyperboloid_htc`` with ``f(x) = x W + b``: the output's spatial part is
    ``sqrt(c/c_out)·(x W + b)`` and its time coordinate is rebuilt for curvature ``c_out``, so the
    layer can change the curvature.

    The default init deliberately deviates from the reference: ``U(-a, a)`` with ``a = sqrt(3/in_dim)``
    gives a per-layer input gain of about 1, which keeps the spread of the spatial coordinates
    (without an activation the distance from the origin still grows by about 0.4 per layer).
    ``init_scale=2*math.sqrt(3/(in_dim + out_dim - 1))`` restores Hypformer's Xavier-uniform init with
    gain ``sqrt(2)``, made for its ReLU + LayerNorm regime; for bare ReLU stacks,
    ``init_scale=sqrt(6/in_dim)`` offsets the ReLU's variance halving. A fixed bound such as
    ``init_scale=0.02`` (the FHNN/FHCNN init) has a gain of about 0.09 at ``in_dim=65`` and freezes
    stacks of depth 2 or more without a NaN. The default has been tested in shallow stacks (depth 2 or
    less) behind a Euclidean trunk at ``c = 0.5``; in deep stacks without normalization, or at large
    ``c``, any gain above 1 compounds with depth, so monitor the radius.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (time coordinate included).
    out_dim : int
        Ambient output dimension (time coordinate included). The linear map produces the
        ``out_dim - 1`` spatial coordinates.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    use_bias : bool, optional
        Whether to include a bias (default: True).
    init_scale : float or None, optional
        Bound of the uniform kernel init ``U(-init_scale, init_scale)``; None (default) is
        ``sqrt(3/in_dim)`` under ``init="fan_in"`` and ``sqrt(3/(out_dim - 1))`` under
        ``init="spatial_fan_out"``. The bias starts at zero.
    init : str, optional
        Kernel init (default: ``"fan_in"``). ``"fan_in"``: the uniform draw over all inputs, time
        column included. ``"spatial_fan_out"``: the same draw with the fan-out bound and the time
        weights set to zero, which stay trainable; with its own bound, zero bias and
        ``c_out == c`` it keeps the expected squared spatial norm of the input, also at unequal
        widths.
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
        Bias of shape (out_dim - 1,), or None without ``use_bias``.

    See Also
    --------
    hyperbolix.nn.hyperboloid_core.hyperboloid_htc : The functional component.
    HyperboloidFHCNNLinear : Linear layer with an optional sigmoid-set norm.

    References
    ----------
    Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
    Hyperbolic Space", KDD 2024 (arXiv:2407.01290).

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
        init: str = "fan_in",
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if init not in ("fan_in", "spatial_fan_out"):
            raise ValueError(f"init must be 'fan_in' or 'spatial_fan_out', got {init!r}")
        out_spatial = out_dim - 1  # the linear map produces the spatial coordinates
        if init == "spatial_fan_out" and out_spatial < 1:
            raise ValueError("spatial_fan_out init requires at least one spatial output")
        if init_scale is None:
            # Unit-gain bound (class docstring). Under "fan_in", in_dim counts the near-constant time
            # column, which makes it slightly conservative.
            fan = out_spatial if init == "spatial_fan_out" else in_dim
            # float(): `float.__pow__` returns Any, so without it the narrowing from `float | None` fails.
            init_scale = float((3.0 / fan) ** 0.5)
        kernel = jax.random.uniform(
            rngs.params(), (in_dim, out_spatial), dtype=param_dtype, minval=-init_scale, maxval=init_scale
        )
        if init == "spatial_fan_out":
            # The kernel is (in_dim, out_spatial), so the time weights are its first row. They are set
            # to zero once here and not masked, so they still receive a gradient.
            kernel = kernel.at[0, :].set(0)
        self.kernel = nnx.Param(kernel)
        if use_bias:
            self.bias = nnx.Param(jnp.zeros((out_spatial,), dtype=param_dtype))
        else:
            self.bias = None
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
        *,
        c_out: float | None = None,
        return_space: bool = False,
    ) -> Float[Array, "batch out_dim"] | Float[Array, "batch out_dim_minus_1"]:
        """Apply the layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Points on the hyperboloid with curvature ``c``.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature; None (the default) keeps ``c``.
        return_space : bool, optional
            If True, return only the spatial part ``(batch, out_dim - 1)``, bit for bit ``y[..., 1:]``
            of the full output, without computing the time coordinate (HELM ``LorentzLinear``'s
            ``return_space``; default: False).

        Returns
        -------
        y : Array of shape (batch, out_dim), or (batch, out_dim - 1) if return_space
            Points on the hyperboloid with curvature ``c_out``, or their spatial part.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def linear_fn(z):
            # Parameters in the working dtype, so float64 parameters (under x64) do not promote the forward.
            # Layer weight GEMM: follows `jax_default_matmul_precision` (TF32 on Ampere/Hopper by default).
            out = jnp.matmul(z, self.kernel[...].astype(z.dtype))
            if self.bias is not None:
                out = out + self.bias[...].astype(z.dtype)
            return out

        return hyperboloid_htc(x, linear_fn, c, c_out=c_out, return_space=return_space)  # (..., out_dim) or (..., out_dim - 1)


class HyperboloidFGGLinear(nnx.Module):
    """Fast and geometrically grounded (FGG) Lorentz linear layer (Klis et al. 2026).

    The Lorentzian activation chain collapses to one product with a spacelike matrix ``V``
    (``build_spacelike_V``, the Minkowski metric absorbed), a Euclidean activation ``h`` and a time
    rebuild, with no exponential or logarithmic map:

        z = h(x @ V),   y = (sqrt(||z||^2 + 1/c), z).

    The defaults ``init="fan_out"`` and ``init_bias=0.0`` deliberately deviate from the paper's init:
    they keep the radius in unnormalized stacks (e.g. an RL backbone), where the reference's BatchNorm
    regime does not apply. ``init="eye", init_bias=0.5`` restores the reference.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (D_in + 1).
    out_dim : int
        Ambient output dimension (D_out + 1).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    activation : Callable or None, optional
        Euclidean activation applied after the product (default: None).
    init : str, optional
        Kernel init: ``"eye"``, ``"xavier"``, ``"kaiming"``, ``"lorentz_kaiming"``, ``"fan_out"`` or
        ``"mlr"`` (default: ``"fan_out"``, normal with std ``init_gain/sqrt(out_dim - 1)``).
    use_weight_norm : bool, optional
        If True, store each column of ``U`` as ``softplus(kernel_scale)·v/||v||`` (default: False);
        ``init_gain`` and the ``"fan_out"`` scale are then normalized away.
    init_kernel_scale : float or None, optional
        Initial column norm under ``use_weight_norm=True`` (default: None). None keeps the
        reference ``kernel_scale = sqrt(1/(in_dim + out_dim))``, a column norm of about 0.7; a float
        ``s > 0`` stores ``kernel_scale = softplus^-1(s)``.
    init_bias : float, optional
        Initial bias entries (default: 0.0). A zero bias removes the term
        ``-||w|| sinh(-sqrt(c)·b/||w||)`` that ``build_spacelike_V`` adds to each column's time entry,
        about ``sqrt(out)·init_bias`` in quadrature; pair it with ``"fan_out"`` for norm preservation.
    init_gain : float or None, optional
        Multiplier on the random init; no effect on ``"eye"`` or under ``use_weight_norm=True``.
        None (default) under ``"fan_out"`` without weight normalization is 1 without an activation
        and ``√2`` with ``jax.nn.relu``, both keeping ``E[sinh²(√c·r)]`` of the input radius ``r``;
        any other activation raises ``ValueError`` and needs an explicit value. For every other
        scheme, and under weight normalization, None is 1, so ``"eye"`` and ``"lorentz_kaiming"``
        draw the reference's weights.
    eps : float, optional
        Added to the squared column norms of ``U``, in the norm and in the zero-column gate (default: 1e-7).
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

        # Weight normalization: kernel = softplus(kernel_scale) * kernel_dir / ||kernel_dir||
        if use_weight_norm:
            self.kernel_dir = nnx.Param(U_init)  # (I, O) direction
            if init_kernel_scale is None:
                g_init_val = jnp.sqrt(jnp.asarray(1.0 / (in_dim + out_dim), dtype=init_dtype(param_dtype)))
            else:
                g_init_val = _inv_softplus(init_kernel_scale)
            self.kernel_scale = nnx.Param(jnp.full((out_spatial,), g_init_val, dtype=param_dtype))  # (O,)
        else:
            self.kernel = nnx.Param(U_init)  # (I, O)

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
        """Apply the layer.

        Parameters
        ----------
        x : Array, shape (B, Ai)
            Points on the hyperboloid with curvature ``c``, ``Ai = in_dim``.
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        y_BAo : Array, shape (B, Ao)
            Points on the hyperboloid with curvature ``c``, ``Ao = out_dim``.
        """
        x_BAi = _cast_to_compute_dtype(self.dtype, x)  # (B, Ai)
        # The weight-norm kernel in the wider of the parameter and input dtypes, like V in `_fgg_spacelike_V`.
        U_IO = self._get_kernel(dtype=jnp.promote_types(self.bias[...].dtype, x_BAi.dtype))  # (I, O)
        return _fgg_linear_forward(x_BAi, U_IO, self.bias[...], c, self.activation, self.eps)
