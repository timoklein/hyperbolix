"""Shared hyperboloid operations: HTC/HRC, time-coordinate rebuild, midpoints, residuals, pooling.

HTC and HRC (Yang et al. 2024) apply a Euclidean function to a hyperboloid point or to its spatial
part and rebuild the time coordinate from the constraint ``-x_0^2 + ||x_s||^2 = -1/c``, optionally
moving the result to another curvature. ``build_spacelike_V`` is the weight construction of the FGG
layers (Klis et al. 2026).

Dimension key
-------------
B : batch size
I : input spatial dimension          O : output spatial dimension
Ai : input ambient dimension (I + 1)
A : ambient dimension (D + 1)        D : spatial dimension
M : points to average                N : weight rows (midpoints)
H : feature-map height               W : feature-map width

References
----------
Yang et al., "Hypformer: Exploring Efficient Transformer Fully in Hyperbolic Space", KDD 2024.
Klis et al., "Fast and Geometrically Grounded Lorentz Neural Networks", 2026.
"""

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from hyperbolix.manifolds.hyperboloid import Hyperboloid, _sqdist
from hyperbolix.manifolds.protocol import ScalarCurvature
from hyperbolix.nn._helpers import quotient_in_input_dtype
from hyperbolix.utils import precision
from hyperbolix.utils.math_utils import (
    clamp_to,
    floor_at,
)
from hyperbolix.utils.math_utils import cosh as safe_cosh
from hyperbolix.utils.math_utils import sinh as safe_sinh

# Geometry products here are pinned to MATMUL_PRECISION (HIGHEST); hyperbolix/utils/precision.py lists the
# pinned sites and why. Layer weight GEMMs pass no `precision` and follow `jax_default_matmul_precision`.


def build_spacelike_V(
    U: Float[Array, "I O"],
    b: Float[Array, "O"],
    c: ScalarCurvature,
    *,
    eps: float = 1e-7,
) -> Float[Array, "Ai O"]:
    """FGG weight matrix ``V`` with the Minkowski metric absorbed, so a layer is one product ``x @ V``.

    Column ``k`` is the spacelike vector ``(||w_k|| sinh(beta_k), w_k cosh(beta_k))`` with
    ``beta_k = -sqrt(c) b_k / ||w_k||`` (Klis et al. 2026, Eq. 12), with its time entry negated, so
    that ``(x @ V)_k = <x, v_k>_L``. A zero column gets ``beta_k = 0``.

    Parameters
    ----------
    U : Array, shape (I, O)
        Euclidean weights, one column ``w_k`` per output.
    b : Array, shape (O,)
        Bias per output.
    c : float
        Curvature (positive).
    eps : float, optional
        Added to the squared column norms, in the norm and in the zero-column gate (default: 1e-7).

    Returns
    -------
    V_AiO : Array, shape (I+1, O)
        ``V`` with the time row negated, in ``U``'s dtype.

    References
    ----------
    Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026), Eq. 12.
    """
    U_IO, b_O = U, b
    _, norm_O, arg_O = _spacelike_offsets(U_IO, b_O, c, eps)

    # Time row, negated to absorb the metric: -||w|| * sinh(arg)
    v_time_mink_O = -norm_O * safe_sinh(arg_O)  # (O,)

    # Spatial rows: w^(i) * cosh(arg)
    v_space_IO = U_IO * safe_cosh(arg_O)[None, :]  # (I, O)

    V_AiO = jnp.concatenate([v_time_mink_O[None, :], v_space_IO], axis=0)  # (Ai, O)

    return V_AiO


def _spacelike_offsets(
    U_IO: Float[Array, "I O"], b_O: Float[Array, "O"], c: ScalarCurvature, eps: float
) -> tuple[Float[Array, "O"], Float[Array, "O"], Float[Array, "O"]]:
    """The column quantities of ``build_spacelike_V``: ``(‖w‖², n, beta)``, in ``U_IO``'s dtype.

    Column ``i`` of ``V`` is ``(-n·sinh beta, w·cosh beta)`` with ``n = √(‖w‖² + eps)`` and the offset
    ``beta = -√c·b·g/n``, ``g = ‖w‖²/(‖w‖² + eps)``. Shared with the combined form of
    ``HyperboloidFGGMLR``, which needs ``n`` and ``beta`` themselves rather than ``V``.
    """
    # The weight's dtype decides: a float64 `c` must not promote a float32 V under x64.
    c = jnp.asarray(c, dtype=U_IO.dtype)

    # One sum of squares serves the norm and the gate. No overflow-free norm: where `‖w‖²` overflows the gate
    # is inf/inf = NaN, which no rescaled norm could rescue. The `eps` floor stays: `norm_O` is a divisor.
    norm_sq_O = jnp.sum(U_IO**2, axis=0)  # (O,)
    norm_O = jnp.sqrt(norm_sq_O + eps)  # (O,)

    # Smooth gate: 0 for a zero column (no weight, no bias transport), ~1 otherwise.
    gate_O = norm_sq_O / (norm_sq_O + eps)  # (O,)

    # No clip on beta: math_utils sinh and cosh clip their argument at log(finfo.max) (88.72 in float32, 709.78 in
    # float64), and a clip at ±100 only froze the float64 bias gradient between 100 and that bound.
    arg_O = -jnp.sqrt(c) * b_O * gate_O / norm_O  # (O,)
    return norm_sq_O, norm_O, arg_O


def extract_patches(
    x: Float[Array, "batch height width in_channels"],
    c: float | None,
    *,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: str,
    pad_mode: str = "origin",
) -> Float[Array, "batch out_height out_width kernel_h kernel_w in_channels"]:
    """Extract receptive-field patches of a hyperboloid feature map, padding with points on the sheet.

    The patches come in point-major ``(kh, kw, C)`` order, so a per-point operation such as
    ``hcat`` reads them as ``(K, C)`` after flattening. ``"SAME"`` padding is done by hand because
    zero is not a point on the hyperboloid: ``pad_mode="origin"`` fills with the origin
    ``(sqrt(1/c), 0, ..., 0)``, the padding of Shi et al. 2026 and Klis et al. 2026, and
    ``pad_mode="edge"`` replicates the border. Only ``HyperboloidFHNNConv2D`` with active dropout
    calls this function; the other hyperboloid convolutions use a native convolution and pad the
    same way.

    Parameters
    ----------
    x : Array, shape (B, H, W, in_channels)
        Feature map of hyperboloid points (ambient channels, time first).
    c : float or None
        Curvature of the points. Read only for ``pad_mode="origin"`` with ``"SAME"`` padding,
        where ``None`` raises.
    kernel_size : tuple[int, int]
        ``(kernel_h, kernel_w)``.
    stride : tuple[int, int]
        ``(stride_h, stride_w)``.
    padding : str
        ``"SAME"`` or ``"VALID"``.
    pad_mode : str, optional
        ``"origin"`` or ``"edge"`` (default: ``"origin"``).

    Returns
    -------
    Array, shape (B, out_height, out_width, kernel_h, kernel_w, in_channels)
        Receptive-field patches in point-major order.

    Raises
    ------
    ValueError
        If ``padding`` or ``pad_mode`` is not one of the values above, or if ``pad_mode="origin"``
        is used with ``"SAME"`` padding and ``c=None``.
    """
    if padding not in ("SAME", "VALID"):
        raise ValueError(f"padding must be 'SAME' or 'VALID', got {padding!r}")
    if pad_mode not in ("edge", "origin"):
        raise ValueError(f"pad_mode must be 'edge' or 'origin', got {pad_mode!r}")
    batch, height, width, in_channels = x.shape
    kernel_h, kernel_w = kernel_size
    stride_h, stride_w = stride

    # 1. Manual padding (the conv primitive's zero-pad is off-manifold)
    if padding == "SAME":
        out_height = (height + stride_h - 1) // stride_h
        out_width = (width + stride_w - 1) // stride_w
        pad_h = max((out_height - 1) * stride_h + kernel_h - height, 0)
        pad_w = max((out_width - 1) * stride_w + kernel_w - width, 0)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        if pad_mode == "origin":
            if c is None:
                raise ValueError('extract_patches: pad_mode="origin" needs an explicit curvature `c`.')
            # Buffer and fill value in x's dtype, so a float64 `c` does not promote; `1/c` in the wider of
            # c's and x's dtypes, so a float32 `c` does not cost a float64 input its digits.
            inv_c = quotient_in_input_dtype(1.0, c, x.dtype)
            padded_h = height + pad_h
            padded_w = width + pad_w
            padded = jnp.zeros((batch, padded_h, padded_w, in_channels), dtype=x.dtype)
            padded = padded.at[..., 0].set(jnp.sqrt(inv_c))
            x = padded.at[:, pad_top : pad_top + height, pad_left : pad_left + width, :].set(x)
        else:  # edge
            x = jnp.pad(
                x,
                ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="edge",
            )

    # 2. Extract patches — output: (B, H, W, C*kh*kw), channel-major (C, kh, kw)
    patches_flat_BHW_CKhKw = jax.lax.conv_general_dilated_patches(
        lhs=x,
        filter_shape=(kernel_h, kernel_w),
        window_strides=(stride_h, stride_w),
        padding="VALID",
        dimension_numbers=("NHWC", "OIHW", "NHWC"),
        # Pinned HIGHEST: XLA extracts patches as a convolution against a 0/1 filter, a pure copy
        # that TF32 would round to a 10-bit mantissa for no throughput gain.
        precision=precision.MATMUL_PRECISION,
    )

    # 3. The primitive emits channel-major (C, kh, kw) whatever the rhs spec says: transpose to point-major.
    out_h, out_w = patches_flat_BHW_CKhKw.shape[1], patches_flat_BHW_CKhKw.shape[2]
    patches_BHWCkhkw = patches_flat_BHW_CKhKw.reshape(batch, out_h, out_w, in_channels, kernel_h, kernel_w)
    patches_BHWkhkwC = patches_BHWCkhkw.transpose(0, 1, 2, 4, 5, 3)  # move C last

    return patches_BHWkhkwC


def hcat_ambient_dim(*, in_channels: int, kernel_size: tuple[int, int]) -> int:
    """Ambient width of the HCat/LogCat of a ``kh x kw`` window: ``(in_channels - 1)·kh·kw + 1``.

    The ``kh·kw`` points contribute their spatial coordinates, and one time coordinate is rebuilt.
    """
    kh, kw = kernel_size
    return (in_channels - 1) * kh * kw + 1


def spatial_to_hyperboloid(
    spatial: Float[Array, "... D"],
    c: ScalarCurvature,
    *,
    c_out: ScalarCurvature | None = None,
) -> Float[Array, "... D_plus_1"]:
    """Rescale a spatial part to curvature ``c_out`` and rebuild its time coordinate.

    Returns ``(sqrt(||y_s||^2 + 1/c_out), y_s)`` with ``y_s = sqrt(c/c_out)·spatial``; this is the
    common tail of ``hyperboloid_hrc`` and ``hyperboloid_htc``.

    Parameters
    ----------
    spatial : Array, shape (..., D)
        Spatial coordinates (no time coordinate).
    c : float
        Source curvature (positive).
    c_out : float or None, optional
        Target curvature (positive); ``None`` (default) keeps ``c`` and leaves the spatial part unscaled.

    Returns
    -------
    Array, shape (..., D+1)
        Points on the hyperboloid with curvature ``c_out``.
    """
    if c_out is None:
        c_out = c
    # The input's dtype decides, not a float64 curvature; the ratio runs in the wider of the curvatures'
    # and the input's dtypes and is cast once, so a float32 curvature costs a float64 input no digits.
    scale = jnp.sqrt(quotient_in_input_dtype(c, c_out, spatial.dtype))
    scaled_D = scale * spatial  # (..., D)

    # x0 = sqrt(sum(s**2) + 1/c_out) in one reduction. Keep the sum of squares intact under the sqrt: the
    # constraint check -x0**2 + sum(s**2) then cancels the sum's rounding against itself, which a re-squared
    # norm does not. The argument is >= 1/c_out > 0, so plain `jnp.sqrt` has a finite derivative and the
    # argument needs no floor. `sum(s**2)` overflows float32 past coordinate 1.8e19 (radius ~45 at c = 1),
    # giving an infinite time slot: the intended signal of a diverged network.
    acc_dtype = jnp.promote_types(scaled_D.dtype, jnp.float32)
    if acc_dtype == scaled_D.dtype:
        inv_c_out = jnp.asarray(1.0, dtype=scaled_D.dtype) / jnp.asarray(c_out, dtype=scaled_D.dtype)
        x0 = jnp.sqrt(jnp.sum(scaled_D**2, axis=-1) + inv_c_out)
    else:
        # Below float32 (bfloat16, float16), square, sum, add 1/c_out, and take sqrt in float32,
        # rounding x0 to the input dtype once instead of three times.
        inv_c_out = jnp.asarray(1.0, dtype=acc_dtype) / jnp.asarray(c_out, dtype=acc_dtype)
        scaled_acc_D = scaled_D.astype(acc_dtype)
        x0 = jnp.sqrt(jnp.sum(scaled_acc_D**2, axis=-1) + inv_c_out).astype(scaled_D.dtype)

    return jnp.concatenate([x0[..., None], scaled_D], axis=-1)  # (..., D+1)


def sinh_lift_to_hyperboloid(
    spatial: Float[Array, "... O"],
    c: ScalarCurvature,
    *,
    v_max: float,
) -> Float[Array, "... O_plus_1"]:
    """Lift per-output scores to the hyperboloid with the element-wise sinh map.

    The output map of ``HyperboloidPLFCLinear`` (Shi et al. 2026) and ``HyperboloidBusemannLinear``
    (Chen et al. 2026)::

        y_s = sinh(clip(sqrt(c)·score, ±v_max)) / sqrt(c)
        y_0 = sqrt(||y_s||^2 + 1/c)

    The scores grow with the kernel rows' norms and the ``sinh`` exponentiates them, so the clip
    guards against overflow. It is a hard clip, as in the Shi et al. 2026 reference: exact below
    ``v_max``, zero gradient above. Callers must check ``v_max`` with ``_assert_v_max_safe``. A
    non-finite score is not clipped but passed through, so the output point and the loss turn
    non-finite at the minibatch where the network diverged.

    Parameters
    ----------
    spatial : Array, shape (..., O)
        Per-output scores, before scaling by ``sqrt(c)``. ``O = out_dim - 1``.
    c : float
        Curvature (positive).
    v_max : float
        Clip bound on ``sqrt(c)·spatial``.

    Returns
    -------
    Array, shape (..., O+1)
        Points on the hyperboloid with curvature ``c`` (time coordinate first).
    """
    spatial_BO = spatial
    c = jnp.asarray(c, dtype=spatial_BO.dtype)  # the input's dtype decides, not a float64 `c`
    sqrt_c = jnp.sqrt(c)
    arg_BO = sqrt_c * spatial_BO
    # The `where` routes a non-finite score around the clip, so the point comes out non-finite instead of
    # saturated at ±sinh(v_max)/√c. A diverged row's derivatives are non-finite upstream of the score already, so
    # sanitizing its argument to the sinh would not keep it out of the kernel gradient.
    # safe_sinh for its expm1 form, more accurate than XLA's CPU jnp.sinh for |x| >= 16; its overflow
    # clamp is redundant here, since the argument is already within ±v_max.
    res_rem_BO = jnp.where(jnp.isfinite(arg_BO), safe_sinh(clamp_to(arg_BO, -v_max, v_max)) / sqrt_c, arg_BO)
    return spatial_to_hyperboloid(res_rem_BO, c)


def _lorentz_sqdist_polar(x_A: Float[Array, "... A"], p_A: Float[Array, "... A"], c: ScalarCurvature) -> Float[Array, "..."]:
    """``<x - p, x - p>_L = (4/c)·sinh²(θ/2)`` for on-sheet points, without cancellation.

    ``hyperboloid._sqdist`` (``θ = √c·d(x, p)``, built from non-negative terms by ``_half_angle``)
    vectorized over broadcasting leading axes, so ``hyperboloid_residual`` gets a whole batch from one
    call, and an ``(M, M)`` pair table comes from ``x_A`` shaped ``(..., M, 1, A)`` against ``p_A``
    shaped ``(..., 1, M, A)``. It is bitwise ``_sqdist``: exactly 0 with a zero gradient on the
    diagonal, where its Hessian is twice the Minkowski metric of ``dx - dp``. One overflowed time
    coordinate gives ``inf``, two give NaN. Do not restore the literal ``-δ₀² + ||δ_s||²``: it
    subtracts two ``O(e^{2a})`` numbers and is noise for a radial pair past ``a ≈ 8`` in float32.

    Args:
        x_A: Hyperboloid point(s), shape (..., A), time coordinate first.
        p_A: Second hyperboloid point(s), broadcast against ``x_A``.
        c: Curvature (positive).

    Returns:
        ``<x - p, x - p>_L``, shape ``broadcast(x_A, p_A)[:-1]``, non-negative on-sheet.
    """
    c = jnp.asarray(c, dtype=x_A.dtype)  # the input's dtype decides, not a float64 `c`
    return jnp.vectorize(lambda x, p: _sqdist(x, p, c), signature="(a),(a)->()")(x_A, p_A)


def hyperboloid_midpoint(
    points: Float[Array, "... M A"],
    weights: Float[Array, "... N M"],
    c: ScalarCurvature,
    *,
    eps: float = 1e-7,
    centroid_form: Literal["variance", "gemm"] = "variance",
) -> Float[Array, "... N A"]:
    """Weighted Lorentzian midpoint of ``M`` points (HELM, He et al. 2025).

    With ``h = weights @ points``, the midpoint is ``h / (sqrt(c)·||h||_L)``, ``||h||_L = sqrt(-<h, h>_L)``.
    The literal ``<h, h>_L`` subtracts two large terms for a tight cloud far from the origin. The
    default ``centroid_form="variance"`` evaluates it without cancellation: with ``t_m = x_{m,0}``,
    ``z_m = x_{m,s}/t_m``, ``T = h_0`` and ``z_bar = h_s/T``,

        -c<h, h>_L = T · sum_m w_m (1/t_m + c·t_m·||z_m - z_bar||^2),

    a sum of non-negative terms for non-negative weights. It builds an ``(..., N, M, D)``
    intermediate. ``"gemm"`` evaluates ``c·(h_0^2 - ||h_s||^2)`` from ``h`` alone, one matrix product
    with no such intermediate, but with relative error ``eps·cosh^2(a)`` at scaled radius
    ``a = sqrt(c)·d``; for ``c > 0`` and non-negative weights it is floored, value only, at its exact
    lower bound ``T·sum_m w_m/t_m``. Both forms take ``sqrt(max(·, eps))`` of the normalizer, and all
    contractions run at HIGHEST precision. A row whose sum ``h`` has no midpoint (spacelike,
    past-pointing, or zero in time but not in space), which only negative weights make, returns NaN. Use
    ``"gemm"`` for long sequences whose points stay inside ``a ≈ 6`` in float32, or in float64;
    otherwise, and for second derivatives through far points, use ``"variance"``.

    Weights must be non-negative. An all-zero weight row returns the origin, with no defined weight
    derivative. The output's time coordinate is rebuilt from its spatial part, so it stays on the
    sheet at large radius and its gradient flows through the spatial coordinates.

    Below float32 (e.g. bfloat16, float16), ``centroid_form="gemm"`` keeps the spatial contraction
    ``weights @ points[..., 1:]`` in the input dtype with float32 accumulation
    (``preferred_element_type``), rebuilds each positive finite time coordinate from its spatial part
    in float32, and evaluates the normalizer, lower-bound floor, division, and output time rebuild in
    float32 before rounding once to the output dtype. Rebuilding positive finite time coordinates
    gives ``∂midpoint/∂points[..., 0] = 0`` there (matching ``"variance"`` for on-sheet inputs),
    while non-finite or non-positive time coordinates are passed through unchanged.

    Parameters
    ----------
    points : Array, shape (..., M, A)
        Points on the hyperboloid with curvature ``c``, ``A = d + 1``.
    weights : Array, shape (..., N, M)
        Non-negative weights, e.g. attention weights or ``1/M``. Keep each row's sum near 1: the
        midpoint does not depend on the weights' common scale, but the ``eps`` floor does, and once a
        row sums to less than ``sqrt(eps)`` (about 3e-4) it can pull the midpoint toward the origin.
    c : float
        Curvature (positive).
    eps : float, optional
        Floor under ``-c<h, h>_L`` (default: 1e-7).
    centroid_form : {"variance", "gemm"}, optional
        How ``-c<h, h>_L`` is evaluated, a static choice (default: ``"variance"``).

    Returns
    -------
    Array, shape (..., N, A)
        Midpoints on the hyperboloid with curvature ``c``.

    Raises
    ------
    ValueError
        If ``centroid_form`` is not ``"variance"`` or ``"gemm"``.
    """
    if centroid_form not in ("variance", "gemm"):
        raise ValueError(f"centroid_form must be 'variance' or 'gemm', got {centroid_form!r}")
    work_dtype = jnp.result_type(points.dtype, weights.dtype)
    acc_dtype = jnp.promote_types(work_dtype, jnp.float32)
    if centroid_form == "gemm" and jnp.promote_types(points.dtype, jnp.float32) != points.dtype:
        return _hyperboloid_midpoint_gemm_promoted(points, weights, c, eps, work_dtype, acc_dtype)
    c = jnp.asarray(c, dtype=points.dtype)  # the input's dtype decides, not a float64 `c`
    # h = sum_m w_{n,m} * points_m  →  (..., N, A)
    # Pinned HIGHEST: the identity below is O(eps)-accurate only on float32-accurate inputs.
    h_NA = jnp.einsum("...nm,...ma->...na", weights, points, precision=precision.MATMUL_PRECISION)
    if centroid_form == "gemm":
        # Literal -c<h,h>_L from h alone; cancels as eps*cosh²(a) at large radius. Elementwise, so no TF32.
        neg_mink_N1 = h_NA[..., :1] ** 2 - jnp.sum(h_NA[..., 1:] ** 2, axis=-1, keepdims=True)  # (..., N, 1)
        neg_c_mink_N1 = c * _floor_gemm_normalizer(neg_mink_N1, h_NA[..., :1], points, weights, c)  # (..., N, 1)
    else:
        # Klein coordinates z_m = s_m/t_m, not a radius/unit-direction split: z_m is smooth at the origin,
        # so an origin point in a mixed cloud keeps its gradient.
        time_M = points[..., 0]  # (..., M), positive on the upper sheet
        velocity_MD = points[..., 1:] / time_M[..., None]  # (..., M, D)
        time_N = h_NA[..., 0]  # (..., N)
        safe_time_N = jnp.where(time_N != 0, time_N, 1.0)
        mean_ND = h_NA[..., 1:] / safe_time_N[..., None]  # (..., N, D)
        # Direct variance: expanding these squares reintroduces large-radius cancellation.
        dev_sq_NM = jnp.sum((velocity_MD[..., None, :, :] - mean_ND[..., :, None, :]) ** 2, axis=-1)
        terms_NM = 1.0 / time_M[..., None, :] + c * time_M[..., None, :] * dev_sq_NM
        weighted_N = jnp.einsum("...nm,...nm->...n", weights, terms_NM, precision=precision.MATMUL_PRECISION)
        neg_c_mink_N1 = (time_N * weighted_N)[..., None]  # (..., N, 1), = -c*<h,h>_L
    # Only negative weights make h spacelike (-c<h,h>_L < 0), past-pointing (h_0 < 0) or zero in time but not in
    # space; no midpoint exists there, and NaN says so instead of a plausible point (as hyperboloid_residual).
    # The last case needs its own test: the variance form's -c<h,h>_L carries the factor h_0 and is then 0. Every
    # other row, the all-zero row included, keeps the eps floor bit for bit.
    h_is_zero_N1 = jnp.all(h_NA == 0, axis=-1, keepdims=True)  # (..., N, 1)
    valid_N1 = (neg_c_mink_N1 >= 0) & ((h_NA[..., :1] > 0) | h_is_zero_N1)  # (..., N, 1)
    denom_N1 = jnp.sqrt(jnp.where(valid_N1, floor_at(neg_c_mink_N1, eps), jnp.nan))  # (..., N, 1)
    z_NA = h_NA / denom_N1  # (..., N, A)
    spatial_ND = z_NA[..., 1:]  # (..., N, D)
    if centroid_form == "gemm":
        # An inf time coordinate makes h_0 and the denominator inf, so h_s/denom is exactly 0, the origin:
        # finite and plausible. z_0 = inf/inf is NaN there and 0*z_0 = 0 otherwise, so adding it makes the
        # output NaN and changes no finite value. (The variance form gives NaN by itself.)
        spatial_ND = spatial_ND + 0.0 * z_NA[..., :1]  # (..., N, D)
    # The identity assumes exactly on-sheet points, which storage loses at large radius (eps*x_0^2 > 1/c past
    # ||s|| ~ 3e3 in float32, ~1e8 in float64), so z_NA's time slot is off the sheet there: rebuild it.
    return spatial_to_hyperboloid(spatial_ND, c)  # (..., N, A)


def _floor_gemm_normalizer(
    neg_mink_N1: Float[Array, "... N 1"],
    time_N1: Float[Array, "... N 1"],
    points_MA: Float[Array, "... M A"],
    weights_NM: Float[Array, "... N M"],
    c: Array,
) -> Float[Array, "... N 1"]:
    """Raise the GEMM value of ``-<h,h>_L`` to its exact lower bound ``T * sum_m w_m / t_m / c`` (value only).

    For points on the ``c``-sheet, ``-c<h,h>_L = T * sum_m w_m (1/t_m + c t_m |z_m - zbar|²)`` exactly
    (``T = h_0``, Klein ``z_m = s_m/t_m``, ``zbar = h_s/T``), so with non-negative weights it is at least
    ``T * sum_m w_m / t_m``, with equality for coincident points. The bound has no cancellation, so
    where rounding takes the GEMM value below it, the bound is closer. Rows with a negative weight, and
    ``c <= 0``, keep the GEMM value. The caller multiplies the result by ``c``.

    Invariants: the correction sits under ``stop_gradient``, because differentiating the bound drops the
    spread term's derivatives where the floor binds. The floor sits on the ``c``-free factor
    ``-<h,h>_L``, not on ``-c<h,h>_L``, so the explicit ``c``-derivative is the corrected factor. Where
    the floor does not bind, values and gradients equal the unfloored form's bit for bit.
    """
    # sum_m w_nm / t_m, pinned like the GEMM above: the bound must be float32-exact.
    inv_time_sum_N1 = jnp.einsum(
        "...nm,...m->...n", weights_NM, 1.0 / points_MA[..., 0], precision=precision.MATMUL_PRECISION
    )[..., None]  # (..., N, 1)
    bound_N1 = time_N1 * inv_time_sum_N1  # (..., N, 1)
    # min >= 0, not all(w >= 0): on XLA:CPU the latter changed the compiled second derivatives of the GEMM path
    # even where the floor does not bind. A NaN weight gives min = NaN, so the row keeps its (NaN) GEMM value.
    nonneg_N1 = jnp.min(weights_NM, axis=-1, keepdims=True) >= 0  # (..., N, 1)
    binds_N1 = (c > 0) & nonneg_N1 & (c * neg_mink_N1 < bound_N1)  # (..., N, 1)
    # bound / c is evaluated (and discarded) where c <= 0; the stop_gradient keeps that branch out of every derivative.
    return neg_mink_N1 + jax.lax.stop_gradient(jnp.where(binds_N1, bound_N1 / c - neg_mink_N1, 0.0))


def _hyperboloid_midpoint_gemm_promoted(
    points: Float[Array, "... M A"],
    weights: Float[Array, "... N M"],
    c: ScalarCurvature,
    eps: float,
    work_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
) -> Float[Array, "... N A"]:
    """Sub-float32 ``centroid_form="gemm"`` midpoint with float32 accumulation and rebuilt ``t_m``.

    Stored bfloat16/float16 points violate ``-t_m^2 + ||s_m||^2 = -1/c`` by ``O(eps * cosh^2(a) / c)``,
    causing ``h_0^2 - ||h_s||^2`` to drop below its exact lower bound even at moderate radii.
    Keeping the heavy spatial contraction ``weights @ s`` on sub-float32 operands with
    ``preferred_element_type=acc_dtype`` retains Tensor Core throughput, while rebuilding positive
    finite ``t_m`` and computing ``h_0``, the lower-bound floor, the normalizer, and the output time
    rebuild in ``acc_dtype`` removes sheet-quantization cancellation.
    """
    c_acc = jnp.asarray(c, dtype=acc_dtype)
    inv_c_acc = jnp.asarray(1.0, dtype=acc_dtype) / c_acc
    s_MD = points[..., 1:]  # (..., M, D), sub-float32
    t_orig_M = points[..., 0].astype(acc_dtype)  # (..., M)
    t_rebuilt_M = jnp.sqrt(jnp.sum(s_MD.astype(acc_dtype) ** 2, axis=-1) + inv_c_acc)  # (..., M)
    # Preserve non-finite or non-positive stored time coordinates (inf/NaN/lower-sheet).
    t_acc_M = jnp.where(jnp.isfinite(t_orig_M) & (t_orig_M > 0), t_rebuilt_M, t_orig_M)  # (..., M)

    # Barrier on `weights`: prevents XLA:GPU from eliding `convert(f32 -> bf16 -> f32)` on the mixed
    # `bf16 x f32` time contraction `h_0` while keeping bf16-rounded weights in the spatial GEMM `h_s`,
    # which would break the same-weights invariant of `h_0^2 - ||h_s||^2` under jit.
    weights_b = jax.lax.optimization_barrier(weights)

    # Heavy spatial GEMM keeps sub-float32 operands on Tensor Cores with float32 accumulation.
    h_s_ND = jnp.einsum(
        "...nm,...md->...nd", weights_b, s_MD, precision=precision.MATMUL_PRECISION, preferred_element_type=acc_dtype
    )  # (..., N, D)
    h_0_N1 = jnp.einsum(
        "...nm,...m->...n", weights_b, t_acc_M, precision=precision.MATMUL_PRECISION, preferred_element_type=acc_dtype
    )[..., None]  # (..., N, 1)
    neg_mink_N1 = h_0_N1**2 - jnp.sum(h_s_ND**2, axis=-1, keepdims=True)  # (..., N, 1)

    # Exact lower bound uses the rebuilt float32 time coordinate and the same `weights_b`.
    inv_time_sum_N1 = jnp.einsum(
        "...nm,...m->...n", weights_b, 1.0 / t_acc_M, precision=precision.MATMUL_PRECISION, preferred_element_type=acc_dtype
    )[..., None]  # (..., N, 1)
    bound_N1 = h_0_N1 * inv_time_sum_N1  # (..., N, 1)
    nonneg_N1 = jnp.min(weights_b, axis=-1, keepdims=True) >= 0  # (..., N, 1)
    binds_N1 = (c_acc > 0) & nonneg_N1 & (c_acc * neg_mink_N1 < bound_N1)  # (..., N, 1)
    neg_mink_floored_N1 = neg_mink_N1 + jax.lax.stop_gradient(
        jnp.where(binds_N1, bound_N1 / c_acc - neg_mink_N1, 0.0)
    )  # (..., N, 1)
    neg_c_mink_N1 = c_acc * neg_mink_floored_N1  # (..., N, 1)

    h_is_zero_N1 = (h_0_N1 == 0) & jnp.all(h_s_ND == 0, axis=-1, keepdims=True)  # (..., N, 1)
    valid_N1 = (neg_c_mink_N1 >= 0) & ((h_0_N1 > 0) | h_is_zero_N1)  # (..., N, 1)
    denom_N1 = jnp.sqrt(jnp.where(valid_N1, floor_at(neg_c_mink_N1, eps), jnp.nan))  # (..., N, 1)
    z_0_N1 = h_0_N1 / denom_N1  # (..., N, 1)
    z_s_ND = h_s_ND / denom_N1 + 0.0 * z_0_N1  # (..., N, D)
    return spatial_to_hyperboloid(z_s_ND, c_acc).astype(work_dtype)  # (..., N, A)


def hyperboloid_residual(
    x: Float[Array, "... dim_plus_1"],
    y: Float[Array, "... dim_plus_1"],
    c: ScalarCurvature,
    *,
    w_y: float | Float[Array, "..."],
) -> Float[Array, "... dim_plus_1"]:
    """Lorentzian residual connection (LResNet, He et al. 2025): the weighted midpoint of ``x`` and ``y``.

    Returns ``ave / sqrt(-c<ave, ave>_L)`` with ``ave = x + w_y·y``, with the time coordinate rebuilt
    from the spatial part. The normalizer comes from the identity, exact for on-sheet points,

        <x + w y, x + w y>_L = -(1 + w)^2 / c - w <x - y, x - y>_L,

    with ``<x - y, x - y>_L`` from the cancellation-free half-angle form. For ``w_y >= 0`` both terms
    are non-positive and ``-c<ave, ave>_L >= 1``, so nothing cancels and no floor is needed.

    ``w_y`` must be non-negative, and it is not checked. A negative weight that makes ``ave``
    spacelike gives NaN, where the HELM reference returns a finite point that is not a midpoint; for
    ``w_y < -1``, ``ave`` can also point to the past and give a finite upper-sheet point with no
    error. Do not expose ``w_y`` as an unconstrained learnable parameter (``HyperboloidResidual``
    passes it through a softplus).

    Parameters
    ----------
    x : Array, shape (..., d+1)
        Points on the hyperboloid with curvature ``c``.
    y : Array, shape (..., d+1)
        Points on the hyperboloid with curvature ``c``, added with weight ``w_y``.
    c : float
        Curvature (positive).
    w_y : float or Array, shape () or (...) or (..., 1)
        Non-negative weight of ``y``: a scalar, or one weight per point with shape ``x.shape[:-1]``
        or ``x.shape[:-1] + (1,)`` (e.g. per-token gates in a mixture of experts). Any other
        non-scalar shape raises ``ValueError``.

    Returns
    -------
    Array, shape (..., d+1)
        Points on the hyperboloid with curvature ``c``.

    References
    ----------
    He, Neil, Menglin Yang, and Rex Ying. "Lorentzian residual neural networks."
    Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1. 2025.
    """
    # The input's dtype decides: a strongly typed weight (a float64 parameter, a NumPy scalar) is cast to it,
    # or `x + w_y * y` would promote the output. A weakly typed one never promotes and is left alone.
    if type(w_y) not in (int, float) and not getattr(w_y, "weak_type", False):
        w_y = jnp.asarray(w_y, dtype=x.dtype)
    # Per-point weights: (...,) -> (..., 1) so they broadcast over the ambient axis.
    if jnp.ndim(w_y) > 0:
        w_shape = tuple(jnp.shape(w_y))
        if w_shape == tuple(x.shape[:-1]):
            w_y = jnp.expand_dims(jnp.asarray(w_y), -1)  # (..., 1)
        elif w_shape != (*x.shape[:-1], 1):
            raise ValueError(
                f"hyperboloid_residual: w_y must be a scalar or have shape x.shape[:-1] or x.shape[:-1] + (1,); "
                f"got w_y.shape={w_shape} for x.shape={tuple(x.shape)}"
            )
    # Average only the spatial coordinates: the time coordinate is rebuilt from them below so far points
    # stay on the sheet (eps*x_0^2 > 1/c past ||s|| ~ 3e3 in float32, ~1e8 in float64).
    ave_s_D = x[..., 1:] + w_y * y[..., 1:]  # (..., D)
    # Do not restore the literal -ave_0^2 + ||ave_s||^2: it subtracts two O(||s||^2) squares (float32 sign flip
    # past ||s|| ~ 1e4). The identity's accuracy is that of <x-y, x-y>_L, so that term must stay the half-angle
    # form, not the literal -d_0^2 + ||d_s||^2 (no float32 bits left for a radial pair past a ~ 8).
    # `-(1 + w)^2/c` is divided in the wider of c's and x's dtypes and cast as a whole; after it, `c` is in x's dtype.
    sheet_1 = quotient_in_input_dtype(-((1.0 + w_y) ** 2), c, x.dtype)  # () or (..., 1)
    c = jnp.asarray(c, dtype=x.dtype)
    dd_1 = _lorentz_sqdist_polar(x, y, c)[..., None]  # (..., 1), >= 0 on-sheet
    mink_1 = sheet_1 - w_y * dd_1  # (..., 1)
    # No abs() and no floor: for w >= 0, -c*mink >= (1 + w)^2 >= 1. Where a w < 0 makes ave spacelike,
    # -c*mink < 0 and the sqrt returns NaN, the intended signal.
    denom_1 = jnp.sqrt(-c * mink_1)  # (..., 1)
    z_s_D = ave_s_D / denom_1  # (..., D)
    return spatial_to_hyperboloid(z_s_D, c)  # (..., A)


def hyperboloid_scale(
    m: Float[Array, "... dim_plus_1"],
    c: float,
    *,
    gamma: float | Float[Array, ""],
) -> Float[Array, "... dim_plus_1"]:
    """Slide hyperboloid points along their ray from the origin (LResNet output scaling, Eq. 10).

    Returns ``(sqrt(||gamma·m_s||^2 + 1/c), gamma·m_s)``. Klein geodesics through the origin are
    straight lines, so this moves ``m`` along its geodesic ray: toward the origin for
    ``gamma < 1``, away for ``gamma > 1``, and ``gamma = 1`` is the identity. It lets a residual
    block reach beyond both inputs, which ``hyperboloid_residual`` alone cannot. Every real
    ``gamma`` gives a valid point, so it is safe to learn. The LResNet reference uses ``gamma = 2``
    for CIFAR.

    Parameters
    ----------
    m : Array, shape (..., d+1)
        Points on the hyperboloid with curvature ``c``.
    c : float
        Curvature (positive).
    gamma : float or scalar Array
        Scale of the spatial part.

    Returns
    -------
    Array, shape (..., d+1)
        Rescaled points on the hyperboloid with curvature ``c``.

    References
    ----------
    He, Neil, Menglin Yang, and Rex Ying. "Lorentzian residual neural networks."
    Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1. 2025.
    Eq. (10).
    """
    spatial = m[..., 1:]  # (..., d)
    # The input's dtype decides, not a float64 `gamma` (`c` is cast by spatial_to_hyperboloid).
    gamma = jnp.asarray(gamma, dtype=m.dtype)
    return spatial_to_hyperboloid(gamma * spatial, c)


def hyperboloid_avg_pool2d(
    x: Float[Array, "... H W dim_plus_1"],
    c: float,
) -> Float[Array, "... dim_plus_1"]:
    """Global average pooling of a hyperboloid feature map over height and width.

    Averages the spatial parts over ``H`` and ``W`` and rebuilds the time coordinate, the HRC
    pattern: ``s = mean_{H,W}(x[..., 1:])``, output ``(sqrt(||s||^2 + 1/c), s)``. The layout is
    NHWC, ``(..., H, W, ambient)``. To pool Poincaré features, map them with
    ``poincare_to_hyperboloid``, pool and map back.

    Parameters
    ----------
    x : Array, shape (..., H, W, dim+1)
        Feature map on the hyperboloid with curvature ``c``, ambient last axis (time first).
    c : float
        Curvature (positive).

    Returns
    -------
    Array, shape (..., dim+1)
        Pooled points on the hyperboloid with curvature ``c``.

    See Also
    --------
    hyperboloid_flatten2d : Keeps every pixel, at the cost of width.
    hyperboloid_midpoint : Weighted Lorentzian midpoint.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn.hyperboloid_core import hyperboloid_avg_pool2d
    >>>
    >>> hyperboloid = Hyperboloid(dtype=jnp.float32)
    >>> key = jax.random.PRNGKey(0)
    >>> v = jax.random.normal(key, (4, 7, 7, 64), dtype=jnp.float32) * 0.1
    >>> v = v.at[..., 0].set(0.0)  # tangent vectors at the origin
    >>> x = jax.vmap(jax.vmap(jax.vmap(
    ...     hyperboloid.expmap_0, in_axes=(0, None)
    ... ), in_axes=(0, None)), in_axes=(0, None))(v, 1.0)
    >>> x.shape
    (4, 7, 7, 64)
    >>> y = hyperboloid_avg_pool2d(x, 1.0)
    >>> y.shape
    (4, 64)
    """
    x_space_HWD = x[..., 1:]  # (..., H, W, D) — drop time coordinate
    x_pooled_D = jnp.mean(x_space_HWD, axis=(-3, -2))  # (..., D)
    return spatial_to_hyperboloid(x_pooled_D, c)  # (..., D+1)


def hyperboloid_flatten2d(
    x: Float[Array, "... H W dim_plus_1"],
    c: float,
) -> Float[Array, "... flat_dim_plus_1"]:
    """Flatten a hyperboloid feature map into one point per sample with LogCat (conv to FC boundary).

    Concatenates the ``N = H·W`` per-pixel points with ``Hyperboloid.log_radius_concat`` (LogCat,
    Shi et al. 2026, Sec. 4.3). A plain ``reshape`` or ``hcat`` would inflate the spatial radius by
    about ``sqrt(N)``; LogCat scales each block by ``exp((psi(D/2) - psi(N·D/2))/2) ≈ 1/sqrt(N)``
    (``psi`` the digamma function) so that the expected log spatial radius matches one pixel's. The
    width grows from ``A`` per pixel to ``H·W·(A - 1) + 1``; for a fixed-width summary use
    ``hyperboloid_avg_pool2d``.

    Parameters
    ----------
    x : Array, shape (..., H, W, A)
        Feature map on the hyperboloid with curvature ``c``, NHWC, ambient last axis
        ``A = D + 1`` (time first). Leading axes are batch. Computes in ``x``'s dtype.
    c : float
        Curvature (positive).

    Returns
    -------
    Array, shape (..., H*W*(A-1)+1)
        One point per sample on the hyperboloid with curvature ``c``.

    Raises
    ------
    ValueError
        If ``x`` has fewer than 3 axes.

    See Also
    --------
    hyperbolix.manifolds.hyperboloid.Hyperboloid.log_radius_concat : The LogCat operation.
    hyperbolix.manifolds.hyperboloid.Hyperboloid.hcat : Unscaled concatenation (inflates the radius).
    hyperboloid_avg_pool2d : Width-preserving global pool.

    References
    ----------
    Shi et al. "Intrinsic Lorentz Neural Network." ICLR 2026, Sec. 4.3 (LogCat).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn.hyperboloid_core import hyperboloid_flatten2d
    >>>
    >>> hyperboloid = Hyperboloid(dtype=jnp.float32)
    >>> key = jax.random.PRNGKey(0)
    >>> v = jax.random.normal(key, (4, 4, 4, 17), dtype=jnp.float32) * 0.1
    >>> v = v.at[..., 0].set(0.0)  # tangent vectors at the origin
    >>> x = jax.vmap(jax.vmap(jax.vmap(
    ...     hyperboloid.expmap_0, in_axes=(0, None)
    ... ), in_axes=(0, None)), in_axes=(0, None))(v, 1.0)
    >>> x.shape
    (4, 4, 4, 17)
    >>> y = hyperboloid_flatten2d(x, 1.0)
    >>> y.shape  # 4*4 blocks of 16 spatial dims + 1 time coordinate
    (4, 257)
    """
    # Local key: N = H*W blocks, Af = H*W*D + 1 (flattened ambient width)

    if x.ndim < 3:
        raise ValueError(
            f"hyperboloid_flatten2d expects an NHWC-style array with at least 3 axes (H, W, ambient), got shape {x.shape}."
        )

    *lead_shape, height, width, ambient = x.shape

    # Collapse leading (batch) axes and the H/W grid: one (N, A) point sequence per sample.
    points_BNA = x.reshape(-1, height * width, ambient)  # (B, N, A)

    # LogCat per sample, (N, A) -> (N*D+1,), in the input's dtype.
    log_radius_concat = Hyperboloid(dtype=x.dtype).log_radius_concat
    flat_BAf = jax.vmap(log_radius_concat, in_axes=(0, None))(points_BNA, c)  # (B, Af)

    return flat_BAf.reshape(*lead_shape, flat_BAf.shape[-1])  # (..., Af)


def hyperboloid_hrc(
    x: Float[Array, "... dim_plus_1"],
    f: Callable[[Float[Array, "..."]], Float[Array, "..."]],
    c: float,
    *,
    c_out: float | None = None,
) -> Float[Array, "... out_dim_plus_1"]:
    """Hyperbolic Regularization Component: apply ``f`` to the spatial part, then rebuild the point.

    ``space = sqrt(c/c_out)·f(x[..., 1:])``, ``time = sqrt(||space||^2 + 1/c_out)``. With
    ``c_out = c`` this is ``(sqrt(||f(x_s)||^2 + 1/c), f(x_s))``, the pattern of the hyperboloid
    activations and HRC norms. No exponential or logarithmic map is involved.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Points on the hyperboloid with curvature ``c``, time coordinate first.
    f : Callable
        Euclidean function of the spatial part (activation, normalization, dropout, ...); it may
        change the dimension.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.

    Returns
    -------
    y : Array of shape (..., out_dim+1)
        Points on the hyperboloid with curvature ``c_out``.

    See Also
    --------
    hyperboloid_htc : The component that applies ``f`` to the full point.

    References
    ----------
    Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
    Hyperbolic Space", KDD 2024.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn.hyperboloid_core import hyperboloid_hrc
    >>> from hyperbolix.manifolds import Hyperboloid
    >>>
    >>> # Create a point on the hyperboloid
    >>> manifold = Hyperboloid()
    >>> x = jnp.array([1.05, 0.1, -0.2, 0.15])
    >>> x = manifold.proj(x, c=1.0)
    >>>
    >>> # Apply HRC with ReLU (curvature-preserving)
    >>> y = hyperboloid_hrc(x, jax.nn.relu, 1.0)
    >>>
    >>> # Apply HRC with curvature change
    >>> y = hyperboloid_hrc(x, jax.nn.relu, 1.0, c_out=2.0)
    >>>
    >>> # Custom activation
    >>> def custom_act(z):
    ...     return jax.nn.gelu(z) * 0.5
    >>> y = hyperboloid_hrc(x, custom_act, 1.0, c_out=0.5)
    """
    if c_out is None:
        c_out = c
    x_space_D = x[..., 1:]  # (..., D) spatial components

    out_space_D = f(x_space_D)  # (..., D') — may change dim

    return spatial_to_hyperboloid(out_space_D, c, c_out=c_out)  # (..., D'+1)


def hyperboloid_htc(
    x: Float[Array, "... in_dim_plus_1"],
    f: Callable[[Float[Array, "..."]], Float[Array, "..."]],
    c: float,
    *,
    c_out: float | None = None,
    return_space: bool = False,
) -> Float[Array, "... out_dim_plus_1"] | Float[Array, "... out_dim"]:
    """Hyperbolic Transformation Component: apply ``f`` to the full point, then rebuild the time coordinate.

    ``space = sqrt(c/c_out)·f(x)``, ``time = sqrt(||space||^2 + 1/c_out)``. Unlike HRC, ``f`` sees the
    time coordinate too, and its output width sets the output's spatial dimension; it is usually a
    learnable linear map (``HyperboloidHTCLinear``).

    Parameters
    ----------
    x : Array of shape (..., in_dim+1)
        Points on the hyperboloid with curvature ``c``.
    f : Callable
        Euclidean map from ``(..., in_dim+1)`` to the ``(..., out_dim)`` spatial part of the output.
    c : float
        Curvature of the input (positive).
    c_out : float or None, optional
        Curvature of the output (positive); ``None`` (default) keeps ``c``.
    return_space : bool, optional
        If True, return only the spatial part ``sqrt(c/c_out)·f(x)``, shape ``(..., out_dim)``, bit for
        bit ``hyperboloid_htc(...)[..., 1:]``, without computing the time coordinate (default: False).

    Returns
    -------
    y : Array of shape (..., out_dim+1), or (..., out_dim) if return_space
        Points on the hyperboloid with curvature ``c_out``, or their spatial part.

    See Also
    --------
    hyperboloid_hrc : The component that applies ``f`` to the spatial part only.
    HyperboloidHTCLinear : ``hyperboloid_htc`` with a learnable linear map.

    References
    ----------
    Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
    Hyperbolic Space", KDD 2024.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn.hyperboloid_core import hyperboloid_htc
    >>> from hyperbolix.manifolds import Hyperboloid
    >>>
    >>> # Create a point on the hyperboloid
    >>> manifold = Hyperboloid()
    >>> x = jnp.array([1.05, 0.1, -0.2, 0.15])
    >>> x = manifold.proj(x, c=1.0)
    >>>
    >>> # Define a linear transformation
    >>> W = jax.random.normal(jax.random.PRNGKey(0), (3, 4))
    >>> def linear(z):
    ...     return z @ W.T
    >>>
    >>> # Apply HTC
    >>> y = hyperboloid_htc(x, linear, 1.0, c_out=2.0)
    >>> y.shape
    (4,)
    """
    if c_out is None:
        c_out = c
    # f: (..., A_in) → (..., D_out) where A_in = in_dim+1
    out_D = f(x)

    if return_space:
        # Scale the spatial part directly: slicing the full output leaves the time coordinate's cotangent chain
        # (zeros times its derivative) in the backward, which XLA does not remove since 0 * inf is not 0.
        return jnp.sqrt(quotient_in_input_dtype(c, c_out, out_D.dtype)) * out_D  # (..., D_out)
    return spatial_to_hyperboloid(out_D, c, c_out=c_out)  # (..., D_out+1)
