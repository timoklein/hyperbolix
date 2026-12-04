"""Core Hypformer operations for hyperboloid manifolds.

This module contains the foundational HRC (Hyperbolic Regularization Component) and
HTC (Hyperbolic Transformation Component) operations from the Hypformer paper, as well
as the spacelike V-matrix construction from FGG-LNN (Klis et al. 2026). These
are the building blocks used throughout the library for creating hyperbolic neural
network layers with curvature-change support.

Key Components
--------------
- **hrc**: Wraps Euclidean operations on spatial components only
- **htc**: Wraps Euclidean operations on full hyperboloid points
- **build_spacelike_V**: Constructs spacelike weight vectors for FGG layers

Both HRC/HTC functions enable curvature transformations (c_in → c_out) and avoid
expensive exp/log maps by using constraint-based time reconstruction.

References
----------
Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
Hyperbolic Space", 2025.
Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026)
"""

import math
from collections.abc import Callable
from typing import Literal, cast

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from hyperbolix.manifolds import Manifold
from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.protocol import ScalarCurvature
from hyperbolix.nn_layers._helpers import quotient_in_input_dtype, validate_hyperboloid_manifold
from hyperbolix.utils.math_utils import (
    MIN_NORM,
    clamp_to,
    floor_at,
    safe_hypot,
    safe_hypot_norm,
    safe_norm,
)
from hyperbolix.utils.math_utils import cosh as safe_cosh
from hyperbolix.utils.math_utils import sinh as safe_sinh
from hyperbolix.utils.precision import MATMUL_PRECISION as MATMUL_PRECISION  # re-export

# MATMUL_PRECISION used to be defined here; its home is now hyperbolix.utils.precision, a
# neutral module both manifolds/ and nn_layers/ import from (manifolds/ must not depend on
# nn_layers/). The import above keeps `hyperboloid_core.MATMUL_PRECISION` working for existing
# importers; see hyperbolix/utils/precision.py for which sites are pinned, the TF32 rationale
# and the measurements. The layer weight GEMMs that are not on that list (the FGG product
# `x @ V` is on it) pass no `precision` kwarg and follow JAX's own `jax_default_matmul_precision`.

# Largest (..., N, M, D) deviation intermediate lorentz_midpoint(form="variance") builds at once (elements, per call,
# i.e. per vmapped example); larger inputs are reduced in blocks of rows. A block keeps every leading index, so it is
# at most max(budget, prod(leading dims)*M*D) elements (the last block can be smaller). The same pattern and value as
# poincare_batchnorm's _MIDPOINT_DEVIATION_BUDGET.
_MIDPOINT_VARIANCE_BUDGET = 1 << 24


def build_spacelike_V(
    U_IO: Float[Array, "I O"],
    b_O: Float[Array, "O"],
    c: ScalarCurvature,
    eps: float = 1e-7,
) -> Float[Array, "Ai O"]:
    """Build spacelike V matrix with Minkowski metric absorbed.

    Constructs the spacelike weight vectors from Euclidean weights U and bias b
    via parallel transport (Eq. 12, Klis et al. 2026). The Minkowski metric
    signature diag(-1, +1, ..., +1) is absorbed into the time row so that the
    forward pass reduces to a single ``x @ V`` matmul.

    Parameters
    ----------
    U_IO : Array, shape (I, O)
        Euclidean weight matrix. I = in_spatial, O = out_spatial.
    b_O : Array, shape (O,)
        Bias per output neuron.
    c : float
        Curvature parameter (positive).
    eps : float, optional
        Numerical stability floor for column norms (default: 1e-7).

    Returns
    -------
    V_AiO : Array, shape (I+1, O)
        Spacelike V matrix with negated time row (Minkowski metric absorbed).
        Columns are v^(i) with ``v_time_mink = -||w|| * sinh(arg)``.

    References
    ----------
    Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026), Eq. 12.
    """
    # Dimension key: I=in_spatial, O=out_spatial, Ai=in_ambient (I+1)

    # The weight's dtype decides: a float64 `c` must not promote a float32 V under x64.
    c = jnp.asarray(c, dtype=U_IO.dtype)

    # Column norms of U: ||w^(i)||_E. `safe_hypot_norm(w, sqrt(eps))` **is** the old
    # `sqrt(sum(w**2) + eps)`, bit for bit, but never materialises the square, so a large-magnitude
    # column cannot overflow the reduction. The `eps` floor stays: `norm_O` is a divisor below and
    # the smooth gate on the next line is tied to the same `eps`.
    norm_sq_O = jnp.sum(U_IO**2, axis=0)  # (O,) -- gate only, never square-rooted
    norm_O = safe_hypot_norm(U_IO.T, jnp.sqrt(jnp.asarray(eps, dtype=U_IO.dtype)))  # (O,)

    # Smooth gate: 0 for zero-norm columns, ~1 for normal columns.
    # Ensures arg→0 smoothly when U column→0 (no weight → no bias transport).
    gate_O = norm_sq_O / (norm_sq_O + eps)  # (O,)

    # Argument for sinh/cosh: -sqrt(c) * b / ||w||, gated for zero columns
    arg_O = clamp_to(-jnp.sqrt(c) * b_O * gate_O / norm_O, -100.0, 100.0)  # (O,)

    # Time row: negate to absorb Minkowski metric I_{1,D}
    # v_time = ||w|| * sinh(arg), v_time_mink = -v_time
    v_time_mink_O = -norm_O * safe_sinh(arg_O)  # (O,)

    # Spatial rows: w^(i) * cosh(arg)
    v_space_IO = U_IO * safe_cosh(arg_O)[None, :]  # (I, O)

    # Stack: [v_time_mink; v_space] -> (I+1, O) = (Ai, O)
    V_AiO = jnp.concatenate([v_time_mink_O[None, :], v_space_IO], axis=0)  # (Ai, O)

    return V_AiO


def extract_patches(
    x: Float[Array, "batch height width in_channels"],
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: str,
    pad_mode: str = "edge",
    c: float | None = None,
) -> Float[Array, "batch out_height out_width kernel_h kernel_w in_channels"]:
    """Extract receptive-field patches for hyperboloid convolutions.

    The one layer that calls it is ``HypConv2DHyperboloidFHNN``, on its patch path (with an
    activation or an active dropout). ``HypConv2DHyperboloid``, ``FGGConv2D``,
    ``HypConv2DHyperboloidILNN`` and the FHNN conv's other path form their products with a
    native convolution and a window sum instead, and pad as this function does. The
    patches are returned in **point-major** ``(kh, kw, C)`` order so that the
    downstream per-point op (``hcat``) can consume them as
    ``(K, C)`` after flattening; this is why the channel-major output of
    ``jax.lax.conv_general_dilated_patches`` is transposed.

    Padding is applied **manually** because the conv primitive zero-pads, and zero is
    not a point on the hyperboloid:

    - ``pad_mode="edge"``   — replicate the border (default).
    - ``pad_mode="origin"`` — fill with the manifold origin ``(sqrt(1/c), 0, ..., 0)``;
      ``c`` is required in this mode (matching the Shi et al. 2026 / Klis et al. 2026
      reference padding).

    Parameters
    ----------
    x : Array, shape (B, H, W, in_channels)
        Input feature map of hyperboloid points (ambient channels, time first).
    kernel_size : tuple[int, int]
        ``(kernel_h, kernel_w)``.
    stride : tuple[int, int]
        ``(stride_h, stride_w)``.
    padding : str
        ``"SAME"`` or ``"VALID"``. Only ``"SAME"`` triggers manual padding.
    pad_mode : str, optional
        ``"edge"`` or ``"origin"`` (default: ``"edge"``).
    c : float or None, optional
        Curvature, required only for ``pad_mode="origin"`` (default: None).

    Returns
    -------
    Array, shape (B, out_height, out_width, kernel_h, kernel_w, in_channels)
        Receptive-field patches in point-major order.

    Raises
    ------
    ValueError
        If ``padding`` is not ``"SAME"`` or ``"VALID"``, if ``pad_mode`` is not ``"edge"`` or
        ``"origin"``, or if ``pad_mode="origin"`` is used with ``"SAME"`` padding but without an
        explicit curvature ``c``.
    """
    # Unknown strings used to fall through silently: any padding but "SAME" ran as "VALID", any
    # pad_mode but "origin" as "edge".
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
                raise ValueError('hyp_pad2d: pad_mode="origin" needs an explicit curvature `c`.')
            # Pad with manifold origin: (√(1/c), 0, ..., 0).
            # Buffer and fill value follow x's dtype: a float64 `c` would otherwise promote under
            # x64 (and the scatter below warns about the float64 -> float32 cast). `1/c` runs in the
            # wider of c's and x's dtypes, so a float32 `c` (a LearnableCurvature) does not cost a
            # float64 input its digits, and a Python-float `c` gives the same fill value as before.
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
        # Pinned HIGHEST: XLA implements the patch extraction as a convolution against a 0/1
        # filter, so this is a pure data copy — under TF32 it would round every input value to
        # a 10-bit mantissa before the layer's own GEMM ever sees it, for no throughput gain.
        precision=MATMUL_PRECISION,
    )

    # 3. Reshape to separate channels and kernel dims, then transpose to point-major.
    # conv_general_dilated_patches always emits channel-major (C, kh, kw) regardless of
    # the rhs spec letters, so the transpose to (kh, kw, C) is required (and is cheap).
    out_h, out_w = patches_flat_BHW_CKhKw.shape[1], patches_flat_BHW_CKhKw.shape[2]
    patches_BHWCkhkw = patches_flat_BHW_CKhKw.reshape(batch, out_h, out_w, in_channels, kernel_h, kernel_w)
    patches_BHWkhkwC = patches_BHWCkhkw.transpose(0, 1, 2, 4, 5, 3)  # move C last

    return patches_BHWkhkwC


def hcat_ambient_dim(in_channels: int, kernel_size: tuple[int, int]) -> int:
    """Output ambient dimension of HCat/LogCat over a ``kh*kw`` receptive field.

    Concatenating ``N = kh*kw`` hyperboloid points (each with ``in_channels - 1``
    spatial dims) yields one point of spatial dim ``(in_channels - 1) * N`` plus a
    single reconstructed time coordinate.
    """
    kh, kw = kernel_size
    return (in_channels - 1) * kh * kw + 1


def spatial_to_hyperboloid(
    spatial: Float[Array, "... D"],
    c_in: ScalarCurvature,
    c_out: ScalarCurvature,
    eps: float = 1e-7,
) -> Float[Array, "... D_plus_1"]:
    """Scale spatial components and reconstruct time to produce a hyperboloid point.

    Extracts the common tail of ``hrc``/``htc``: curvature scaling + time
    reconstruction via the hyperboloid constraint.

    Parameters
    ----------
    spatial : Array, shape (..., D)
        Spatial components (no time coordinate).
    c_in : float
        Source curvature (positive).
    c_out : float
        Target curvature (positive).
    eps : float, optional
        Numerical stability floor (default: 1e-7).

    Returns
    -------
    Array, shape (..., D+1)
        Points on the hyperboloid with curvature ``c_out``.
    """
    # The input's dtype decides: a float64 curvature must not promote a float32 point under x64.
    # The ratio runs in the wider of the curvatures' and the input's dtypes and is cast once, so a
    # float32 curvature does not cost a float64 input its digits and Python-float curvatures give
    # the same scale as before, bit for bit (`c_out` is cast below).
    scale = jnp.sqrt(quotient_in_input_dtype(c_in, c_out, spatial.dtype))
    scaled_D = scale * spatial  # (..., D)

    # x0 = sqrt(sum(s**2) + 1/c_out) in ONE reduction over the spatial part. This is the hot path:
    # `spatial_to_hyperboloid` sits behind every `HTCLinear` forward, so it reads `s` once.
    # The sum of squares is kept intact under the sqrt rather than being rounded to ||s|| and
    # squared again -- the caller's constraint check `-x0**2 + sum(s**2) = -1/c_out` cancels the
    # rounding of the sum against itself, and it does not cancel a re-squared norm (at c_out = 0.1
    # the residual grew from 6.1e-5 to 2.4e-4 against a 1e-4 tolerance).
    # Plain `jnp.sqrt`: the argument is >= 1/c_out > 0, so it is never zero and the derivative is
    # never infinite. The floor sits on the ARGUMENT, as it did before PR #75:
    # `sqrt(floor_at(a, eps)) == floor_at(sqrt(a), sqrt(eps))` for a >= 0, so this is the same
    # value; it only bites when 1/c_out is itself below eps.
    # `sum(s**2)` overflows float32 past coordinate 1.8e19 -- geodesic radius ~45 at c = 1, ~139 at
    # c = 0.1 -- where the network producing it is already diverging, and gives an infinite time
    # slot there, the intended signal, rather than a quietly saturated one.
    inv_c_out = jnp.asarray(1.0, dtype=scaled_D.dtype) / jnp.asarray(c_out, dtype=scaled_D.dtype)
    x0 = jnp.sqrt(floor_at(jnp.sum(scaled_D**2, axis=-1) + inv_c_out, jnp.asarray(eps, dtype=scaled_D.dtype)))

    return jnp.concatenate([x0[..., None], scaled_D], axis=-1)  # (..., D+1)


def sinh_lift_to_hyperboloid(
    spatial_BO: Float[Array, "... O"],
    c: ScalarCurvature,
    v_max: float,
    eps: float = 1e-7,
) -> Float[Array, "... O_plus_1"]:
    """Lift spatial pre-activations to the hyperboloid via the element-wise sinh diffeomorphism.

    Shared output map of ``HypLinearHyperboloidPLFC`` (Shi et al. 2026, point-to-hyperplane)
    and ``HypLinearHyperboloidBusemann`` (Chen et al. 2026, Thm. 4.2, point-to-horosphere):
    both compute a per-output score, then recover a hyperboloid point by ::

        y_s = sinh(clip(√c · score, ±v_max)) / √c
        y_t = √(‖y_s‖² + 1/c)

    The ``clip`` is an output-side overflow guard: the score ∝ ``‖kernel_row‖`` is unbounded
    (neither ``compute_mlr`` nor the Busemann logit bounds anything — ``compute_mlr``'s
    ``smooth_clamp`` was removed in this release), and the ``sinh`` exponentiates it. Hard
    ``jnp.clip`` (not ``smooth_clamp``) matches the Shi
    et al. 2026 reference and is value-identical for ``|√c·score| ≤ v_max`` — it only zeroes
    the gradient in the already-saturated tail. Callers must ``_assert_v_max_safe(v_max)`` so
    the bare ``jnp.sinh`` below cannot overflow float32.

    The clip guards *finite* scores only: a non-finite ``√c · score`` (the input point's time
    coordinate already overflowed float32 upstream) is passed through unchanged instead of being
    clipped to ``±v_max``, so the spatial slot stays ``inf``/NaN, the reconstructed time slot goes
    non-finite with it, and the loss goes NaN at the onset minibatch rather than a plausible
    saturated point hiding the divergence behind a finite loss and a NaN parameter gradient.
    Finite rows take the same expression as before op-for-op — value and ``jax.grad`` are
    unchanged — and the inner ``where`` keeps the non-finite row's NaN out of the ``sinh`` VJP,
    so it cannot contaminate the finite rows' cotangents.

    Parameters
    ----------
    spatial_BO : Array, shape (..., O)
        Per-output scores (the sinh argument, pre-scaling). ``O = out_dim - 1``.
    c : float
        Curvature parameter (positive).
    v_max : float
        Hard clip bound on ``√c · spatial`` (output-side overflow guard).
    eps : float, optional
        Numerical stability floor passed to :func:`spatial_to_hyperboloid` (default: 1e-7).

    Returns
    -------
    Array, shape (..., O+1)
        Points on the hyperboloid with curvature ``c`` (time coordinate first).
    """
    c = jnp.asarray(c, dtype=spatial_BO.dtype)  # the input's dtype decides, not a float64 `c`
    sqrt_c = jnp.sqrt(c)
    arg_BO = sqrt_c * spatial_BO
    # Double `where`, both branching on a constant `isfinite` predicate (no measured quantity is
    # clipped or maximised here). The inner one keeps a NaN out of the sinh VJP, so a diverged row
    # cannot poison the finite rows' cotangents; the outer one routes the non-finite score around
    # both the clip and the sinh, so it reaches `spatial_to_hyperboloid` intact and the point comes
    # out loudly non-finite instead of saturated at ±sinh(v_max)/√c.
    finite_BO = jnp.isfinite(arg_BO)
    safe_arg_BO = jnp.where(finite_BO, arg_BO, jnp.zeros_like(arg_BO))
    # safe_sinh: the argument is already bounded to ±v_max ≪ the math_utils.sinh overflow clamp
    # (callers assert v_max safety), so the clamp itself is redundant here — but the wrapper's
    # expm1-form is an accuracy fix (XLA's CPU jnp.sinh is up to ~17-496 ulps off for |x| >= 16),
    # not just a clamp, so it is still worth routing through.
    res_rem_BO = jnp.where(finite_BO, safe_sinh(clamp_to(safe_arg_BO, -v_max, v_max)) / sqrt_c, arg_BO)
    # Time reconstruction via the hyperboloid constraint (scale = 1 since c_in == c_out).
    return spatial_to_hyperboloid(res_rem_BO, c_in=c, c_out=c, eps=eps)


def _lorentz_sqdist_polar(x_A: Float[Array, "... A"], p_A: Float[Array, "... A"], c: ScalarCurvature) -> Float[Array, "..."]:
    """``<x - p, x - p>_L = (4/c)·sinh²(θ/2)`` for on-sheet points, without cancellation.

    Dimension key: D = spatial dim, A = ambient dim (D + 1, time slot first).

    The batched, allocation-lean spelling of the hyperbolic haversine decomposition that
    ``manifolds.hyperboloid._polar_frame`` builds for a single pair — same algebra, same
    operation orderings, but only the two quantities this module needs (no ``csum``, no
    ``cosh(θ/2)``, no ``_PolarFrame``), and it broadcasts over leading axes, so
    :func:`lorentz_residual` gets the whole batch of ``<x - y, x - y>_L`` it needs from one call —
    and an ``(M, M)`` pair table, ``x_A`` shaped ``(..., M, 1, A)`` against ``p_A`` shaped
    ``(..., 1, M, A)``, would come from one call too — without a ``vmap``. With ``r = ||x_s||``,
    ``x̂ = x_s/r``, ``u = x₀ + r`` and ``θ = √c·d(x, p)``::

        u_gap = (r_x - r_p)·(1 + (r_x + r_p)/(x₀ + p₀))
        P     = ½·u_gap/(√u_x·√u_p)                    = sinh((a - b)/2)
        q     = ½·√c·||x̂ - p̂||·√r_x·√r_p               (angular leg)
        <δ, δ>_L = 4·(P² + q²)/c                       = (4/c)·sinh²(θ/2)

    The literal ``-δ₀² + ||δ_s||²`` it replaces is a difference of two ``O(e^{2a})`` numbers whose
    value is ``O(e^{2θ})``, so it keeps only the bits past the Gromov product and returns noise for
    a radial pair once ``a`` exceeds ~8 in float32. Every term above is non-negative and reads the
    radial gap off the **spatial** radii, which is the coordinate that still resolves it.

    The orderings are load-bearing for exactly the reasons ``_polar_frame`` documents: ``√u_x`` and
    ``√u_p`` separately (their product overflows float32 at ``a + b > 88``), ``√r_x·√r_p`` never
    ``√(r_x·r_p)`` (which squares a spatial radius), the gap between the radii rather than between
    the ``u``'s (Sterbenz-exact when the radii are close), and every norm through ``safe_norm``.
    The ``MIN_NORM`` floors are the same guards: on the radii they keep ``x̂`` finite at the origin,
    on ``u`` and ``x₀ + p₀`` they only stop a fully degenerate all-zero "point" from producing
    ``0/0``. The radius floor also enters ``q``: at an exact origin ``r_x = 0`` it gives ``x̂ = 0``,
    so the chord is 1 and ``q = ½·√c·√MIN_NORM·√r_p`` rather than 0, and the result carries an
    extra ``4q²/c = MIN_NORM·r_p`` (5e-16 at ``r_p = 0.5``), far below the rounding of ``P²``
    unless both radii are tiny.

    On the diagonal (``x_A`` and ``p_A`` the same point — :func:`lorentz_residual` with ``x == y``,
    and every ``m`` of such a pair table) the result is exactly ``0`` with an exactly zero
    gradient: the two radii and unit directions come
    out of identical inputs, so ``u_gap`` and ``chord`` are exact zeros, and
    ``safe_norm``/``safe_hypot``'s double-``where`` returns ``0`` without ever creating
    ``sqrt'(0) = inf`` inside the VJP.

    Reproduces :func:`~hyperbolix.manifolds.hyperboloid._sqdist` **bitwise** for finite inputs
    (measured: max relative difference exactly 0 over the attention-shaped clouds of
    ``logs/2026-09-08_hyperboloid_tangent_primitives/step2_equivalence.py``, float64). The one
    deliberate omission is ``_polar_frame``'s ``isfinite`` branch, which turns the ``inf/inf`` of an
    already-overflowed time coordinate into ``±inf``; here such an input stays NaN, i.e. loud.

    Args:
        x_A: Hyperboloid point(s), shape (..., A), time coordinate first.
        p_A: Second hyperboloid point(s), broadcast against ``x_A``.
        c: Curvature (positive).

    Returns:
        ``<x - p, x - p>_L``, shape ``broadcast(x_A, p_A)[:-1]``, non-negative on-sheet.
    """
    c = jnp.asarray(c, dtype=x_A.dtype)  # the input's dtype decides, not a float64 `c`
    sqrt_c = jnp.sqrt(c)
    x_time, p_time = x_A[..., 0], p_A[..., 0]
    x_s_D, p_s_D = x_A[..., 1:], p_A[..., 1:]

    r_x = safe_norm(x_s_D)
    r_p = safe_norm(p_s_D)
    r_x_pos = floor_at(r_x, MIN_NORM)
    r_p_pos = floor_at(r_p, MIN_NORM)
    x_hat_D = x_s_D / r_x_pos[..., None]
    p_hat_D = p_s_D / r_p_pos[..., None]

    # e^a = √c·u, so P = sinh((a-b)/2) = (u_x - u_p)/(2·√u_x·√u_p) — the √c cancels. The numerator
    # comes from the radii alone via the on-sheet identity x₀ - p₀ = (r_x² - r_p²)/(x₀ + p₀).
    u_x = floor_at(x_time + r_x, MIN_NORM)
    u_p = floor_at(p_time + r_p, MIN_NORM)
    time_sum = floor_at(x_time + p_time, MIN_NORM)
    u_gap = (r_x - r_p) * (1.0 + (r_x + r_p) / time_sum)
    sinh_half_gap = 0.5 * u_gap / (jnp.sqrt(u_x) * jnp.sqrt(u_p))

    chord = safe_norm(x_hat_D - p_hat_D)  # 2·sin(ψ/2)
    q_angular = (0.5 * sqrt_c * chord) * (jnp.sqrt(r_x_pos) * jnp.sqrt(r_p_pos))
    # safe_hypot, not P**2 + q**2: the two legs straddle the exponent range at large radius.
    return 4.0 * safe_hypot(sinh_half_gap, q_angular) ** 2 / c


def lorentz_midpoint(
    points: Float[Array, "... M A"],
    weights: Float[Array, "... N M"],
    c: ScalarCurvature,
    eps: float = 1e-7,
    form: Literal["variance", "gemm"] = "variance",
) -> Float[Array, "... N A"]:
    """Weighted Lorentzian midpoint over M points.

    Generalises :func:`lorentz_residual` (which handles two points) to an
    arbitrary weighted combination used by full attention aggregation and
    multi-head averaging.

    Formula (HELM, He et al. 2025):
        ``h = weights @ points``  (weighted sum)
        ``mu = h / (sqrt(c) * ||h||_L)``

    where ``||h||_L = sqrt(-<h,h>_L)``. The literal Lorentz square subtracts
    two large terms for a tight cloud far from the origin. Instead, set
    ``t_m = x_{m,0}``, ``z_m = x_{m,s}/t_m``, ``T = h_0`` and ``z_bar = h_s/T``::

        D² = T * sum_m w_m * (1/t_m + c*t_m*||z_m - z_bar||²)
        mu_s = h_s / sqrt(max(abs(D²), eps))

    On-sheet, ``1 - ||z_m||² = 1/(c*t_m²)``. Expanding the weighted variance
    therefore gives ``D² = c*(T² - ||h_s||²)`` exactly. The variance is evaluated
    directly as squared coordinate differences, without expanding the cancelling
    squares. For non-negative weights every summand is non-negative. Unlike a
    radius/unit-direction factorization, ``z_m`` is smooth at the origin, so
    gradients through an origin point in a mixed cloud retain its contribution.

    ``weights`` must be non-negative; negative weights are unsupported. An
    all-zero weight row returns the origin, preserving the existing convention.
    Its division by ``T`` is guarded. That value convention does not prescribe a
    weight derivative: the normalized mean has no continuous extension at zero
    weights. The existing ``abs`` and ``eps`` normalization remains in effect.

    Cost is ``O(N*M*D)``: the direct variance uses one ``(..., N, M, D)``
    broadcast and reduction. For batch means and head averages, ``N = 1`` and
    this is linear in the number of points. Since 1.7.0, an intermediate of more than
    ``2**24`` elements (per call, so per example under ``vmap``) is reduced in blocks of rows
    (``lax.map`` over a checkpointed row function), which cuts the compiled memory: float32,
    attention at 8 x 8 heads of width 64 and S = 512, forward and backward 4.7 GiB dense, 0.56 GiB
    blocked (``logs/2026-12-04_v1.7/L-mid/a2_memory.out``). A block holds at least one row for every
    leading index, so it is at most ``max(2**24, prod(leading dims) * M * D)`` elements (the last
    block can be smaller): once batch x heads x M x D alone passes ``2**24`` (batch 64, 16 heads,
    M = 512, D = 128, for example), each step holds that many (as many as the points' spatial parts
    broadcast to the leading dims) and the ``N`` rows take ``N`` sequential steps. Smaller inputs,
    and every ``N = 1`` call, keep the dense path bit for bit; blocked results equal it to rounding. All contractions
    use HIGHEST precision. Output time is reconstructed from the normalized spatial part.

    ``form="gemm"`` instead evaluates ``-c<h,h>_L = c*(h_0² - ||h_s||²)`` on ``h`` itself,
    the literal HELM centroid ``h / sqrt(c*|<h,h>_L|)`` (floored at ``eps``), with the same
    time rebuild. Its cost is one GEMM plus ``O(N*A)`` work, against the variance form's
    elementwise ``(..., N, M, D)`` intermediate, which in attention (``N = S`` queries,
    ``M = T`` keys) is ``S*T*D`` per head: ``O(S*T*D)`` work outside the GEMM, and as much
    memory where XLA materializes it (measured: XLA:CPU does in the backward, XLA:GPU fused
    it away; ``logs/2026-09-30_helm-centroid/``). The price is cancellation: the two
    squares are ``O(cosh²(a))`` at scaled radius ``a = sqrt(c)*d``, so when ``-c<h,h>_L ≈ 1`` (a tight
    cloud, or a peaked softmax row) it loses relative accuracy of about ``eps*cosh²(a)``
    (float32: 9e-5 at ``a = 4``, 0.27 at ``a = 8``), and the midpoint's geodesic error is of
    the same order (measured, float32, M = 16: 1.2e-4 at ``a = 4``, 0.35 at ``a = 8``;
    ``logs/2026-09-30_helm-centroid/accuracy_probe.out``). Spread clouds lose less, as
    ``-c<h,h>_L`` grows with the spread. The default, ``"variance"``, is unchanged bit for
    bit.

    Since 1.7.0 the gemm value is floored at its exact lower bound: by the identity above,
    ``-c<h,h>_L >= T * sum_m w_m / t_m`` for non-negative weights, with equality for coincident
    points, and the bound has no cancellation (one more contraction, ``weights @ (1/t)``). Where
    rounding takes the GEMM value below the bound, the bound replaces it; that removes the
    catastrophic rows (a value rounded to or below zero, normalized by ``sqrt(eps)``), and the bound
    is nearly exact for coincident points and for spread along one ray (it misses only the angular
    part of the spread). Float32, 64 clusters of 16 points, largest geodesic error over the rows: at
    ``a = 8`` 8.1 before and 0.28 after for coincident points, at ``a = 10`` 8.1 before and 1.7 to
    2.1 after; median of radial clusters at ``a = 10``: 1.5 before, 8.9e-4 after (``"variance"``:
    6.8e-4; ``logs/2026-12-04_v1.7/L-mid/values_probe.out``). Rows whose GEMM value rounds *above*
    the bound keep the ``eps*cosh²(a)`` error, so the advice below stands. Where the floor does not
    bind, values and gradients are the unfloored form's bit for bit. Rows with a negative weight, and
    ``c <= 0``, are never floored (the bound does not hold there). The floor corrects the value only:
    derivatives are the GEMM form's, evaluated at the corrected value. Differentiating the bound
    instead would drop the spread term's derivatives wherever the floor binds, which loses the whole
    second derivative in the points even at coincident points in float64.

    In float32 rows where the floor binds, the GEMM form's derivatives still carry the stored points'
    rounding off the sheet, which the corrected value no longer matches. The first derivatives (points,
    weights, ``c``) and the mixed weights-points second derivative come out better than v1.6.0's; the
    second derivative in the weights comes out worse. Coincident clusters (M = 4, D = 8, ``c = 1``),
    largest error against the float64 variance form, in units of the natural scale, 1.7.0 against
    v1.6.0: at ``a = 8`` weights 0.33 against 0.87, ``c`` 4e-23 against 0.2, weights-weights 2.3
    against 0.58; at ``a = 10`` points 8.0 against 3.2e3, weights 25 against 3.3e3, ``c`` 3e-8 against
    0.31, weights-weights 1.8e3 against 1.1 (``logs/2026-12-04_v1.7/L-mid/review_floor2_deriv_w.out``).
    For second-order methods on far points, use ``"variance"`` (errors below 1e-5 there).

    The error depends on the radius of the ``points`` alone, not on how the weights
    were formed: in attention, float32 ``"gemm"`` loses the centroid of values at ``a = 9``
    (5.7 to 11 nats from the float64 run, against 5e-7 to 4.5e-4 for ``"variance"``) even
    when queries and keys sit near the origin and the scores are accurate
    (``logs/2026-09-30_helm-decisions/far_values_gemm_probe.out``). So ``"gemm"`` does not
    break only where GEMM-formed attention scores already have
    (``docs/user-guide/numerical-stability.md#attention-score-floor``). Pick it where the
    cost matters (long sequences) and the points stay well inside ``a ≈ 6`` in float32, or
    run in float64; otherwise use ``"variance"``.

    Historical measurements of the preceding radius/direction variance form
    (probe C.i in ``logs/2026-09-08_hyperboloid_tangent_primitives``, M = 16,
    D = 16, c = 0.5, uniform weights, four seeds) reported median geodesic
    errors against a longdouble reference::

                       a = 6      a = 8      a = 9      a = 12
        radial         1.5e-5     1.0e-4     3.2e-4     5.0e-3
        angular        3.6e-7     4.6e-7     3.6e-7     3.5e-7
        mixed          3.2e-7     3.6e-7     3.6e-7     3.7e-7

    Here ``a = sqrt(c)*d``; radial clouds have spread 0.3 in ``a``, angular
    clouds have spread 0.3 radians at one radius, and mixed clouds have both.
    These are historical value measurements, not derivative or timing guarantees
    for this implementation. Rounding a direction by ``delta`` can cause a
    geodesic error of order ``sinh(a)*delta``. A comparison with unrounded inputs
    includes that storage error as well as arithmetic error; it cannot identify
    either component by itself.

    Parameters
    ----------
    points : Array, shape (..., M, A)
        Points on the hyperboloid with curvature ``c``.  ``A = d + 1``.
    weights : Array, shape (..., N, M)
        Combination weights (e.g. attention weights, uniform ``1/M``). Keep each row's sum near 1:
        the centroid itself does not depend on the weights' common scale, but the ``eps`` floor
        does. Once a row sums to less than ``sqrt(eps)`` (about 3e-4) the floor can bind, and then
        the midpoint moves toward the origin (for a tight cloud at scaled radius 1: off by about
        0.03 at a sum of 3e-4 and by 0.6 at 1e-4, in both dtypes). An all-zero row returns the
        origin.
    c : float
        Curvature parameter (positive).
    eps : float, optional
        Numerical stability floor (default: 1e-7).
    form : {"variance", "gemm"}, optional
        How ``-c<h,h>_L`` is evaluated; a static Python choice (default: ``"variance"``, the
        cancellation-free direct variance; ``"gemm"`` is the single-GEMM literal form, see
        above).

    Returns
    -------
    Array, shape (..., N, A)
        Midpoints on the hyperboloid with curvature ``c``.

    Raises
    ------
    ValueError
        If ``form`` is not ``"variance"`` or ``"gemm"``.

    Notes
    -----
    The identity assumes the ``points`` are *exactly* on-sheet — an assumption float storage cannot
    honour at large radius, since ``x_0`` is only accurate to ``eps * x_0`` and the sheet constraint
    needs ``eps * x_0^2 << 1/c`` (violated beyond ``||s|| ~ 3e3`` in float32, ``~1e8`` in float64,
    e.g. a Poincare point lifted from the ball boundary). The old naive ``h / sqrt(-c <h,h>_L)`` was
    self-normalizing — it put *whatever* timelike vector it got exactly onto the sheet — while the
    identity form would return an off-sheet midpoint (which then diverges any downstream Karcher
    iteration). To keep that invariant, only the *spatial* part of ``h / denom`` is taken and the
    time coordinate is rebuilt as ``sqrt(||s||^2 + 1/c)`` (:func:`spatial_to_hyperboloid`, the same
    convention as ``hrc``/``htc``). That reconstruction is itself cancellation-free — it adds, never
    subtracts — so the identity's large-radius accuracy gain in the spatial scale is preserved.
    Consequence: the output's time coordinate is a function of its spatial part, so its gradient
    flows through the spatial components (as in every HRC/HTC layer) rather than through the input
    time coordinates directly.
    """
    if form not in ("variance", "gemm"):
        raise ValueError(f"form must be 'variance' or 'gemm', got {form!r}")
    c = jnp.asarray(c, dtype=points.dtype)  # the input's dtype decides, not a float64 `c`
    # h = sum_m w_{n,m} * points_m  →  (..., N, A)
    # Pinned HIGHEST: the cancellation-free identity below only holds to O(eps) if its inputs
    # are float32-accurate; at the TF32 default the f32-vs-f64 relative error of this function
    # is 4.6e-5 … 2.6e-4 instead of 2.6e-8 … 1.6e-7 (see hyperbolix.utils.precision).
    h_NA = jnp.einsum("...nm,...ma->...na", weights, points, precision=MATMUL_PRECISION)
    if form == "gemm":
        # Literal -c<h,h>_L from h alone: O(N*A) elementwise work, no (..., N, M, D) intermediate.
        # Cancels as eps*cosh²(a) at large radius (docstring); elementwise, so no TF32 either.
        neg_mink_N1 = h_NA[..., :1] ** 2 - jnp.sum(h_NA[..., 1:] ** 2, axis=-1, keepdims=True)  # (..., N, 1)
        neg_c_mink_N1 = c * _floor_gemm_normalizer(neg_mink_N1, h_NA[..., :1], points, weights, c)  # (..., N, 1)
    else:
        time_M = points[..., 0]  # (..., M), positive on the upper sheet
        velocity_MD = points[..., 1:] / time_M[..., None]  # (..., M, D)
        time_N = h_NA[..., 0]  # (..., N)
        safe_time_N = jnp.where(time_N != 0, time_N, 1.0)
        mean_ND = h_NA[..., 1:] / safe_time_N[..., None]  # (..., N, D)
        # The direct variance broadcasts a (..., N, M, D) intermediate; above _MIDPOINT_VARIANCE_BUDGET
        # elements it is taken in blocks of rows (N = 1 callers, batch means and head averages, never block). A block
        # is at least one row of every leading index, so past prod(lead)*M*D > budget a step exceeds the budget.
        lead = mean_ND.shape[:-2]  # broadcast leading dims of points and weights
        num_rows, num_points, dim = mean_ND.shape[-2], time_M.shape[-1], velocity_MD.shape[-1]
        rows_per_block = max(1, _MIDPOINT_VARIANCE_BUDGET // max(1, math.prod(lead) * num_points * dim))
        if num_rows <= rows_per_block:
            # Direct variance: expanding these squares reintroduces large-radius cancellation.
            dev_sq_NM = jnp.sum((velocity_MD[..., None, :, :] - mean_ND[..., :, None, :]) ** 2, axis=-1)
            terms_NM = 1.0 / time_M[..., None, :] + c * time_M[..., None, :] * dev_sq_NM
            weighted_N = jnp.einsum("...nm,...nm->...n", weights, terms_NM, precision=MATMUL_PRECISION)
        else:
            # The same sum, one row of every leading index at a time, `batch_size` rows per step; `checkpoint`
            # keeps the backward from storing every block's deviations (as in poincare_batchnorm).
            def row_variance(mean_and_weights: tuple[Array, Array]) -> Array:
                mean_LD, w_LM = mean_and_weights
                dev_sq_LM = jnp.sum((velocity_MD - mean_LD[..., None, :]) ** 2, axis=-1)  # (..., M)
                terms_LM = 1.0 / time_M + c * time_M * dev_sq_LM  # (..., M)
                return jnp.einsum("...m,...m->...", w_LM, terms_LM, precision=MATMUL_PRECISION)  # (...)

            weights_NLM = jnp.moveaxis(jnp.broadcast_to(weights, (*lead, num_rows, num_points)), -2, 0)  # (N, ..., M)
            weighted_NL = jax.lax.map(
                jax.checkpoint(row_variance), (jnp.moveaxis(mean_ND, -2, 0), weights_NLM), batch_size=rows_per_block
            )  # (N, ...)
            weighted_N = jnp.moveaxis(weighted_NL, 0, -1)  # (..., N)
        neg_c_mink_N1 = (time_N * weighted_N)[..., None]  # (..., N, 1), = -c*<h,h>_L
    denom_N1 = jnp.sqrt(floor_at(jnp.abs(neg_c_mink_N1), eps))  # (..., N, 1)
    z_NA = h_NA / denom_N1  # (..., N, A)
    spatial_ND = z_NA[..., 1:]  # (..., N, D)
    if form == "gemm":
        # An inf time coordinate with a finite spatial part makes h_0 and the denominator inf, so h_s/denom is
        # exactly 0: the origin, a finite, plausible point. z_0 = inf/inf is NaN there and 0*z_0 = 0 otherwise, so
        # adding it carries the NaN into the output and changes no finite value. (The variance form gives NaN.)
        spatial_ND = spatial_ND + 0.0 * z_NA[..., :1]  # (..., N, D)
    # The identity above assumes *exactly* on-sheet points, which float storage cannot guarantee at
    # large radius (eps*x_0^2 > 1/c beyond ||s|| ~ 3e3 in float32 / ~1e8 in float64): for such inputs
    # the identity's scale is right but z_NA itself lands off the sheet, whereas the old naive
    # h/sqrt(-c<h,h>_L) was self-normalizing. Reconstructing the time coordinate from the (correctly
    # scaled) spatial part restores that invariant — cancellation-free, and the same convention as
    # hrc/htc.
    return spatial_to_hyperboloid(spatial_ND, c_in=c, c_out=c, eps=eps)  # (..., N, A)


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
    ``T * sum_m w_m / t_m``, with equality for coincident points. That bound has no cancellation, while
    the literal square loses ``eps*cosh²(a)`` relative: where rounding takes the GEMM value below the
    bound, the bound is the closer of the two. Rows with a negative weight, and ``c <= 0``, keep the
    GEMM value (the bound does not hold there). The caller multiplies the result by ``c``.

    Value only: the derivative stays the GEMM form's (``stop_gradient`` on the correction). Differentiating
    the bound instead drops the spread term's derivatives where the floor binds: the pure second
    derivative in the points loses that term entirely, even at coincident points in float64, and the
    first derivative at a tight cluster (measured, ``logs/2026-12-04_v1.7/L-mid/``). The floor sits on the
    ``c``-free factor ``-<h,h>_L``, so the explicit ``c``-derivative of ``-c<h,h>_L`` is the corrected
    factor, not the rounded GEMM one (flooring ``-c<h,h>_L`` itself left ``d/dc`` off by about
    ``(bound - gemm)/c``: 4.5 at scaled radius 10 against v1.6.0's 0.3, in units of ``|G| |s| / c``;
    ``review_floor1_cderiv*.out``). Where the floor does not bind the correction is exactly zero, so
    values and gradients equal the unfloored form's bit for bit. Where it binds in float32, the
    second derivative in the weights is worse than the unfloored form's (``lorentz_midpoint``'s
    docstring has the numbers): the GEMM derivatives carry the stored points' sheet residual, which
    the corrected value no longer matches.
    """
    # sum_m w_nm / t_m: one more weights contraction, pinned like the GEMM above (the bound must be float32-exact).
    inv_time_sum_N1 = jnp.einsum("...nm,...m->...n", weights_NM, 1.0 / points_MA[..., 0], precision=MATMUL_PRECISION)[
        ..., None
    ]  # (..., N, 1)
    bound_N1 = time_N1 * inv_time_sum_N1  # (..., N, 1)
    # min >= 0, not all(w >= 0): on XLA:CPU the latter changed the compiled second derivatives of the GEMM
    # path at small widths (A = 4) even where the floor does not bind; the former leaves them bit for bit.
    # A NaN weight gives min = NaN, so the row keeps its (NaN) GEMM value.
    nonneg_N1 = jnp.min(weights_NM, axis=-1, keepdims=True) >= 0  # (..., N, 1)
    binds_N1 = (c > 0) & nonneg_N1 & (c * neg_mink_N1 < bound_N1)  # (..., N, 1)
    # bound / c is evaluated (and discarded) where c <= 0; the stop_gradient keeps that branch out of every derivative.
    return neg_mink_N1 + jax.lax.stop_gradient(jnp.where(binds_N1, bound_N1 / c - neg_mink_N1, 0.0))


def lorentz_residual(
    x: Float[Array, "... dim_plus_1"],
    y: Float[Array, "... dim_plus_1"],
    w_y: float | Float[Array, "..."],
    c: ScalarCurvature,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Lorentzian residual connection (LResNet, He et al. 2025).

    Computes the weighted Lorentzian midpoint of x and y, projecting back
    to the hyperboloid:

        ave = x + w_y * y
        result = ave / sqrt(-c * <ave, ave>_L)   (time coordinate then reconstructed, see Notes)

    where <a, a>_L = -a_0^2 + ||a_s||^2 is the Minkowski inner product. ``<ave, ave>_L`` is
    **not** evaluated by that literal formula: for on-sheet ``x``, ``y``
    (``<x,x>_L = <y,y>_L = -1/c``) it is obtained from the exact, cancellation-free identity ::

        <x + w y, x + w y>_L = -(1 + w)^2 / c - w * <x - y, x - y>_L

    (see Notes).

    .. warning::
        ``w_y`` must be **non-negative**. For x, y on the upper sheet, any conic
        combination ``x + w_y * y`` with ``w_y >= 0`` stays future-directed
        timelike, so the normalization returns a valid hyperboloid point. For
        ``w_y < 0`` the combination can turn spacelike (``<ave, ave>_L > 0``,
        which by the identity above happens exactly when
        ``w_y * <x - y, x - y>_L < -(1 + w_y)^2 / c``; roughly ``w_y < -1`` for
        nearby points), and then the output is NaN. For ``w_y < -1`` it can
        also stay timelike but point to the past (``ave_0 < 0``), and then the
        output is a finite upper-sheet point with no error. This is why callers
        must not expose ``w_y`` as an unconstrained learnable parameter unless
        they accept that behaviour (see Notes, "Negative weights").

    Parameters
    ----------
    x : Array, shape (..., d+1)
        Points on hyperboloid with curvature c.
    y : Array, shape (..., d+1)
        Points on hyperboloid with curvature c (to be added with weight w_y).
    w_y : float or Array, shape () or (...) or (..., 1)
        Weight for the y contribution. Must be >= 0 (see warning above). A scalar applies one
        weight to every point; an array of shape ``x.shape[:-1]`` or ``x.shape[:-1] + (1,)``
        gives one weight per point (e.g. per-token gate weights in a mixture of experts). A
        weight array of shape ``x.shape[:-1]`` gets a trailing axis added internally; any
        other non-scalar shape raises ``ValueError``.
    c : float
        Curvature parameter (positive, c > 0).
    eps : float, optional
        Floor under the squared time coordinate when it is rebuilt from the spatial part
        (:func:`spatial_to_hyperboloid`; default: 1e-7). The normalizer itself has no floor.

    Returns
    -------
    Array, shape (..., d+1)
        Points on hyperboloid with curvature c.

    Notes
    -----
    The naive ``-ave_0^2 + ||ave_s||^2`` subtracts two ``O(||s||^2)`` squares to reach an
    ``O(1/c)`` result, so its float32 relative error grows like ``eps * c * ||s||^2`` and the
    computed value flips sign above ``||s|| ~ 1e4``. Both terms of the identity in the formula block are
    non-positive for ``w_y >= 0``, so combining them adds magnitudes rather than cancelling, and the
    accuracy of the normalizer is the accuracy of the single term ``<x - y, x - y>_L``. That term is
    evaluated by :func:`_lorentz_sqdist_polar` as ``4(P^2 + q^2)/c`` — the hyperbolic haversine form,
    a sum of non-negatives read off the spatial radii — and **not** as the literal
    ``-d_0^2 + ||d_s||^2``, which is itself a difference of two ``O(e^{2a})`` squares (``a`` the
    scaled geodesic radius) and returns noise for a radial pair once ``a`` exceeds ~8 in float32.
    The one float32 limit that remains is the *direction* the two points share: past ``||s|| ~ 1e4``
    the chord ``||x_hat - y_hat||`` is dominated by rounding before either form sees it, and float64
    is required (the naive form is no better there).

    For ``w_y >= 0`` the normalizer needs no ``abs()`` and no floor: the difference of two
    on-sheet points is spacelike (``<x - y, x - y>_L >= 0``, and the polar form is a sum of
    non-negatives, so it is ``>= 0`` in floating point too), so
    ``-c * <ave, ave>_L = (1 + w_y)^2 + c * w_y * <x - y, x - y>_L >= (1 + w_y)^2 >= 1``. The
    output is bit-identical to the earlier ``sqrt(max(c |<ave, ave>_L|, eps))`` (so are eager
    gradients; under ``jit`` XLA may compile the backward differently, a rounding-level change).
    The bound holds
    per point, so it covers per-point weight arrays as well.

    Negative weights. The weight is not checked: an unconstrained ``w_y`` (HELM's raw
    ``nn.Parameter``, a call-time ``LorentzResidual`` ``weight=`` override, or a direct call
    of this function) can go negative, and ``w_y < 0`` is evaluated, not rejected. Such a weight leaves the domain of the
    paper's guarantee: LResNet's Lemma 4.1 bounds the normalizer only for
    ``(w_x, w_y) in R+ x R+ \\ {(0, 0)}``, where ``ave`` is future timelike, so the absolute value
    in its Lorentzian norm is notation there, not a mechanism. Where ``ave`` turns spacelike (always
    at ``w_y = -1``, where ``-c <ave, ave>_L = -c <x - y, x - y>_L <= 0``; for
    ``-1 < w_y < 0`` once ``x`` and ``y`` are far enough apart), ``-c <ave, ave>_L < 0`` and the
    output is NaN: the intended signal that the combination has left the hyperboloid. This
    deliberately differs from the HELM / LResNet reference, whose ``.abs()`` (with a ``1e-4``
    clamp) turns a spacelike ``ave`` into a valid-looking hyperboloid point that is not a
    midpoint of ``x`` and ``y`` in any sense. One case stays silent: for ``w_y < -1``, ``ave``
    can be timelike but past-directed (``ave_0 < 0``); the normalizer is then finite and the
    time-coordinate rebuild below returns the upper-sheet point with spatial part
    ``ave_s / sqrt(-c <ave, ave>_L)``, with no error. A learnable
    ``LorentzResidual`` weight is softplus-constrained and stays in the domain.

    The identity assumes ``x``, ``y`` are *exactly* on-sheet — an assumption float storage cannot
    honour at large radius, since ``x_0`` is only accurate to ``eps * x_0`` and the sheet constraint
    needs ``eps * x_0^2 << 1/c`` (violated beyond ``||s|| ~ 3e3`` in float32, ``~1e8`` in float64,
    e.g. a Poincare point lifted from the ball boundary). The old naive ``ave / sqrt(-c <ave,ave>_L)``
    was self-normalizing — it put *whatever* timelike vector it got exactly onto the sheet — while
    the identity form would return an off-sheet point. To keep that invariant, only the *spatial*
    part of ``ave / denom`` is taken and the time coordinate is rebuilt as
    ``sqrt(||s||^2 + 1/c)`` (:func:`spatial_to_hyperboloid`, the same convention as ``hrc``/``htc``).
    That reconstruction is itself cancellation-free — it adds, never subtracts — so the identity's
    large-radius accuracy gain in the spatial scale is preserved. Consequence: the output's time
    coordinate is a function of its spatial part, so its gradient flows through the spatial
    components (as in every HRC/HTC layer) rather than through the input time coordinates directly.

    References
    ----------
    He, Neil, Menglin Yang, and Rex Ying. "Lorentzian residual neural networks."
    Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1. 2025.
    (Also adopted as the residual connection in HELM, He et al. 2025.)
    """
    spatial_D, c = _lorentz_residual_spatial(x, y, w_y, c)  # (..., d)
    # The identity above assumes *exactly* on-sheet inputs, which float storage cannot guarantee at
    # large radius (eps*x_0^2 > 1/c beyond ||s|| ~ 3e3 in float32 / ~1e8 in float64): for such inputs
    # the identity's scale is right but z_A itself lands off the sheet, whereas the old naive
    # h/sqrt(-c<h,h>_L) was self-normalizing. Reconstructing the time coordinate from the (correctly
    # scaled) spatial part restores that invariant — cancellation-free, and the same convention as
    # hrc/htc.
    return spatial_to_hyperboloid(spatial_D, c_in=c, c_out=c, eps=eps)  # (..., A)


def _lorentz_residual_spatial(
    x: Float[Array, "... dim_plus_1"],
    y: Float[Array, "... dim_plus_1"],
    w_y: float | Float[Array, "..."],
    c: ScalarCurvature,
) -> tuple[Float[Array, "... dim"], Array]:
    """Spatial part of :func:`lorentz_residual`'s output, before its time coordinate is rebuilt.

    Returns it with ``c`` cast to ``x``'s dtype. :func:`lorentz_residual` rebuilds the time coordinate from it;
    ``LorentzResidual`` with ``scale=True`` scales it first, so the time coordinate is rebuilt once.
    """
    # The input's dtype decides: a strongly typed weight (a float64 parameter in a float32 network,
    # a NumPy scalar) is cast to it, or `x + w_y * y` would promote the output. A weakly typed one
    # (a Python number, also once traced as a jit argument) never promotes and is left alone, which
    # keeps that path bit-for-bit unchanged.
    if type(w_y) not in (int, float) and not getattr(w_y, "weak_type", False):
        w_y = jnp.asarray(w_y, dtype=x.dtype)
    # Per-point weights: (...,) -> (..., 1) so they broadcast over the ambient axis.
    if jnp.ndim(w_y) > 0:
        w_shape = tuple(jnp.shape(w_y))
        if w_shape == tuple(x.shape[:-1]):
            w_y = jnp.expand_dims(jnp.asarray(w_y), -1)  # (..., 1)
        elif w_shape != (*x.shape[:-1], 1):
            raise ValueError(
                f"lorentz_residual: w_y must be a scalar or have shape x.shape[:-1] or x.shape[:-1] + (1,); "
                f"got w_y.shape={w_shape} for x.shape={tuple(x.shape)}"
            )
    ave_A = x + w_y * y  # (..., A) where A = d+1
    # Exact for on-sheet x, y:  <x + w y, x + w y>_L = -(1+w)^2/c - w <x-y, x-y>_L.
    # The naive -ave_0^2 + ||ave_s||^2 subtracts two O(||s||^2) squares to reach an O(1/c) result
    # (float32 rel. error ~ eps*c*||s||^2, sign flip above ||s|| ~ 1e4); both terms below are
    # non-positive for w >= 0, so the combination itself adds magnitudes instead of cancelling.
    # <x-y, x-y>_L is the polar form 4(P^2 + q^2)/c, not the literal -d_0^2 + ||d_s||^2, which is
    # itself a difference of two O(e^{2a}) squares and keeps no float32 bits for a radial pair
    # past a ~ 8 — the accuracy of the whole normalizer is the accuracy of this one term.
    # The input's dtype decides, not a float64 `c`. The term `-(1 + w)^2/c` is divided in the wider
    # of c's and x's dtypes and cast as a whole, so a float32 `c` does not cost a float64 input its
    # digits and a Python-float `c` and `w_y` give the same value as before, bit for bit; everything
    # after it uses `c` cast to x's dtype.
    sheet_1 = quotient_in_input_dtype(-((1.0 + w_y) ** 2), c, x.dtype)  # () or (..., 1)
    c = jnp.asarray(c, dtype=x.dtype)
    dd_1 = _lorentz_sqdist_polar(x, y, c)[..., None]  # (..., 1), >= 0 on-sheet
    mink_1 = sheet_1 - w_y * dd_1  # (..., 1)
    # No abs() and no floor: for w >= 0, -c*mink >= (1 + w)^2 >= 1 (see Notes), so both were
    # inactive and this is the same value bit for bit. Where a w < 0 makes ave spacelike,
    # -c*mink < 0 and the sqrt returns NaN, the intended signal.
    denom_1 = jnp.sqrt(-c * mink_1)  # (..., 1)
    z_A = ave_A / denom_1  # (..., A)
    return z_A[..., 1:], c  # (..., d), and c in x's dtype


def lorentz_scale(
    m: Float[Array, "... dim_plus_1"],
    gamma: float | Float[Array, ""],
    c: float,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Klein-geodesic output rescaling of a hyperboloid point (LResNet, Eq. 10).

    Scales the spatial part by ``gamma`` and recomputes the time component so the
    result stays on the hyperboloid::

        m_s' = gamma * m_s
        m_t' = sqrt(||m_s'||^2 + 1/c)

    The isometry to the Klein model is ``phi_K(x) = x_s / x_t`` and Klein geodesics
    are Euclidean lines through the origin, so this simply slides ``m`` along the
    geodesic ray from the origin -- changing the Euclidean / geodesic norm of the
    output while keeping it on the manifold. It restores expressiveness the bare
    Lorentzian residual lacks: :func:`lorentz_residual`'s output is bounded by the
    larger of its two inputs, whereas ``gamma > 1`` can push the norm beyond both.

    Unlike ``lorentz_residual``'s ``w_y``, *any* real ``gamma`` yields a valid
    hyperboloid point (``m_t' > 0`` always), so a learnable ``gamma`` is safe.
    ``gamma = 1`` is the identity (for an on-manifold ``m``, recomputing the time
    coordinate returns it unchanged); the LResNet reference uses a fixed
    ``gamma = 2`` for its CIFAR configurations.

    Parameters
    ----------
    m : Array, shape (..., d+1)
        Points on the hyperboloid with curvature ``c``.
    gamma : float or scalar Array
        Scaling constant. Positive values slide toward (``< 1``) or away from
        (``> 1``) the origin along the geodesic ray.
    c : float
        Curvature parameter (positive, c > 0).
    eps : float, optional
        Numerical stability floor (default: 1e-7).

    Returns
    -------
    Array, shape (..., d+1)
        Rescaled points on the hyperboloid with curvature ``c``.

    References
    ----------
    He, Neil, Menglin Yang, and Rex Ying. "Lorentzian residual neural networks."
    Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1. 2025.
    Eq. (10) (optional output scaling). See :func:`lorentz_residual` for the residual
    this complements.
    """
    spatial = m[..., 1:]  # (..., d)
    # The input's dtype decides: a float64 `gamma` must not promote a float32 point under x64
    # (`c` is cast by spatial_to_hyperboloid).
    gamma = jnp.asarray(gamma, dtype=m.dtype)
    # Reuse the scale + time-reconstruction tail; c_in == c_out makes the curvature
    # factor sqrt(c/c) = 1, leaving a pure spatial gamma-scale.
    return spatial_to_hyperboloid(gamma * spatial, c_in=c, c_out=c, eps=eps)


def hyp_avg_pool2d(
    x: Float[Array, "... H W dim_plus_1"],
    c: float,
    eps: float = 1e-7,
) -> Float[Array, "... dim_plus_1"]:
    """Global average pooling over 2D spatial dimensions on the hyperboloid.

    Averages the spatial components over the height and width dimensions,
    then reconstructs the time component via the hyperboloid constraint.
    This is the HRC pattern with ``f_r = mean_over_spatial``:

    .. math::

        \\text{space} = \\text{mean}_{H,W}(x[..., 1:])

        x_0 = \\sqrt{\\|\\text{space}\\|^2 + 1/c}

        \\text{output} = [x_0, \\text{space}]

    The function expects the **NHWC** layout used throughout hyperbolix:
    ``(..., H, W, ambient_dim)`` where ``ambient_dim = spatial_dim + 1``.

    This operation is **hyperboloid-only** because it relies on the time/spatial
    decomposition ``x[..., 0]`` (time) and ``x[..., 1:]`` (spatial). Poincaré
    ball points do not have a time component. To pool Poincaré features, first
    convert to hyperboloid via
    :func:`~hyperbolix.manifolds.isometry_mappings.poincare_to_hyperboloid`,
    pool, then convert back.

    Parameters
    ----------
    x : Array, shape (..., H, W, dim+1)
        Hyperboloid feature map with curvature ``c``.  The last axis is
        the ambient dimension (time + spatial).  The two axes before it
        are the spatial height ``H`` and width ``W``.
    c : float
        Curvature parameter (positive, c > 0).
    eps : float, optional
        Numerical stability floor for the time reconstruction
        (default: 1e-7).

    Returns
    -------
    Array, shape (..., dim+1)
        Pooled hyperboloid points with curvature ``c``.

    See Also
    --------
    spatial_to_hyperboloid : Low-level curvature scaling + time reconstruction.
    hrc : General HRC wrapper for arbitrary Euclidean functions.
    lorentz_midpoint : Weighted Lorentzian midpoint (geometrically exact aggregation).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn_layers.hyperboloid_core import hyp_avg_pool2d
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
    >>> y = hyp_avg_pool2d(x, c=1.0)
    >>> y.shape
    (4, 64)
    """
    # Dimension key: H=height, W=width, D=spatial_dim, A=ambient_dim (D+1)

    x_space_HWD = x[..., 1:]  # (..., H, W, D) — drop time coordinate
    x_pooled_D = jnp.mean(x_space_HWD, axis=(-3, -2))  # (..., D)
    return spatial_to_hyperboloid(x_pooled_D, c_in=c, c_out=c, eps=eps)  # (..., D+1)


def hyp_flatten2d(
    x: Float[Array, "... H W dim_plus_1"],
    manifold_module: Manifold,
    c: float,
) -> Float[Array, "... flat_dim_plus_1"]:
    """LogCat-flatten a hyperboloid feature map into one point per sample (conv → FC boundary).

    Concatenates the ``H·W`` per-pixel hyperboloid points of a feature map into a single
    hyperboloid point, using the log-radius-preserving concatenation
    :meth:`~hyperbolix.manifolds.hyperboloid.Hyperboloid.log_radius_concat` (LogCat, Shi
    et al. 2026, Sec. 4.3) rather than a plain ``reshape``/``hcat``. This is the flatten
    step between a hyperboloid convolutional trunk and an FC / MLR head.

    **Why not a plain reshape.** Stacking the ``N = H·W`` spatial blocks without a
    correction widens the spatial dimension from ``D`` to ``N·D`` while leaving each
    block's entries untouched. For Gaussian-ish spatial parts ``‖v‖² ~ χ²_k``, so
    ``E[log‖v‖] = ½·(ψ(k/2) + log 2)`` grows with the dimension ``k``: the flattened
    point's spatial radius (and hence its geodesic radius from the origin) inflates by
    ``≈ √(H·W)``. At a conv → FC boundary ``N`` is the whole feature map — tens to low
    hundreds — so the inflation is far larger than the ``√9`` of a single 3x3 receptive
    field. Before the MLR ``asinh`` clamp was removed, an MLR head fed such a point sat
    pinned at that clamp at init, with near-zero gradients.
    LogCat rescales every block by the digamma ratio
    ``s = exp(½·(ψ(D/2) - ψ(N·D/2))) ≈ 1/√N`` before concatenating and then recomputes
    the time coordinate, so the expected log spatial radius of the flattened point
    matches that of one pixel.

    Dimension bookkeeping (all hyperboloid channel counts are **ambient**, time first):
    ``H·W`` blocks of ``D = A - 1`` spatial dims each become one point with ``H·W·D``
    spatial dims plus a single time coordinate, i.e. ``A' = H·W·(A - 1) + 1``. Note this
    grows the width — pair it with a dimensionality-reducing head, or pool with
    :func:`hyp_avg_pool2d` instead when a fixed-width global summary is what you want.

    Parameters
    ----------
    x : Array, shape (..., H, W, A)
        Hyperboloid feature map with curvature ``c`` in **NHWC** layout. The last axis is
        the ambient per-pixel dimension ``A = D + 1`` (time + spatial); the two axes
        before it are height ``H`` and width ``W``. Leading axes are treated as batch.
    manifold_module : Manifold
        Hyperboloid manifold instance (e.g. ``hyperbolix.manifolds.Hyperboloid()``);
        must provide ``log_radius_concat``.
    c : float
        Curvature parameter (positive, c > 0).

    Returns
    -------
    Array, shape (..., H*W*(A-1)+1)
        One hyperboloid point per sample, on the widened hyperboloid with curvature ``c``.

    Raises
    ------
    ValueError
        If ``x`` has fewer than 3 axes (no ``(H, W, A)`` tail to flatten).
    TypeError
        If ``manifold_module`` is not a Hyperboloid-like manifold.

    See Also
    --------
    hyperbolix.manifolds.hyperboloid.Hyperboloid.log_radius_concat : The LogCat operation.
    hyperbolix.manifolds.hyperboloid.Hyperboloid.hcat : Unscaled concatenation (inflates the radius).
    hyp_avg_pool2d : Dimension-preserving global pool — the alternative conv → FC bridge.

    References
    ----------
    Shi et al. "Intrinsic Lorentz Neural Network." ICLR 2026, Sec. 4.3 (LogCat).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn_layers.hyperboloid_core import hyp_flatten2d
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
    >>> y = hyp_flatten2d(x, hyperboloid, c=1.0)
    >>> y.shape  # 4*4 blocks of 16 spatial dims + 1 time coordinate
    (4, 257)
    """
    # Dimension key: H=height, W=width, N=H*W (blocks), D=per-pixel spatial dim,
    #                A=per-pixel ambient dim (D+1), B=flattened batch, Af=H*W*D+1

    validate_hyperboloid_manifold(manifold_module, ("log_radius_concat",))
    if x.ndim < 3:
        raise ValueError(
            f"hyp_flatten2d expects an NHWC-style array with at least 3 axes (H, W, ambient), got shape {x.shape}."
        )

    *lead_shape, height, width, ambient = x.shape

    # Collapse leading (batch) axes and the H/W grid: one (N, A) point sequence per sample.
    points_BNA = x.reshape(-1, height * width, ambient)  # (B, N, A)

    # LogCat per sample: (N, A) -> (N*D+1,). vmap because manifold ops are single-point.
    # `log_radius_concat` is Hyperboloid-only and therefore not on the `Manifold` protocol;
    # the `validate_hyperboloid_manifold` call above is what guarantees it is present.
    log_radius_concat = cast(Hyperboloid, manifold_module).log_radius_concat
    flat_BAf = jax.vmap(log_radius_concat, in_axes=(0, None))(points_BNA, c)  # (B, Af)

    return flat_BAf.reshape(*lead_shape, flat_BAf.shape[-1])  # (..., Af)


def hrc(
    x: Float[Array, "... dim_plus_1"],
    f_r: Callable[[Float[Array, "..."]], Float[Array, "..."]],
    c_in: float,
    c_out: float,
    eps: float = 1e-7,
) -> Float[Array, "... out_dim_plus_1"]:
    """Hyperbolic Regularization Component.

    Applies a Euclidean regularization/activation function f_r to the spatial
    components of hyperboloid points, then maps the result to the hyperboloid
    with curvature c_out.

    Mathematical formula:
        space = sqrt(c_in/c_out) * f_r(x[..., 1:])
        time  = sqrt(||space||^2 + 1/c_out)
        output = [time, space]

    When c_in = c_out = c, this reduces to:
        output = [sqrt(||f_r(x_s)||^2 + 1/c), f_r(x_s)]
    which is the pattern used by curvature-preserving hyperboloid activations.

    Parameters
    ----------
    x : Array of shape (..., dim+1)
        Input point(s) on the hyperboloid manifold with curvature c_in.
        The first element is the time-like component, remaining are spatial.
    f_r : Callable
        Euclidean function to apply to spatial components. Can be any activation,
        normalization, dropout, etc. Takes spatial components and returns
        transformed spatial components (may change dimension).
    c_in : float
        Input curvature parameter (must be positive, c > 0).
    c_out : float
        Output curvature parameter (must be positive, c > 0).
    eps : float, optional
        Small value for numerical stability (default: 1e-7).

    Returns
    -------
    y : Array of shape (..., out_dim+1)
        Output point(s) on the hyperboloid manifold with curvature c_out.

    Notes
    -----
    - f_r operates only on spatial components x[..., 1:], not the time component
    - The time component is reconstructed using the hyperboloid constraint:
      -x₀² + ||x_rest||² = -1/c_out
    - This avoids expensive exp/log maps while maintaining mathematical correctness
    - The spatial scaling factor sqrt(c_in/c_out) ensures proper curvature transformation

    See Also
    --------
    htc : Hyperbolic Transformation Component for full-point operations.

    References
    ----------
    Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
    Hyperbolic Space", 2025.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn_layers.hyperboloid_core import hrc
    >>> from hyperbolix.manifolds import Hyperboloid
    >>>
    >>> # Create a point on the hyperboloid
    >>> manifold = Hyperboloid()
    >>> x = jnp.array([1.05, 0.1, -0.2, 0.15])
    >>> x = manifold.proj(x, c=1.0)
    >>>
    >>> # Apply HRC with ReLU (curvature-preserving)
    >>> y = hrc(x, jax.nn.relu, c_in=1.0, c_out=1.0)
    >>>
    >>> # Apply HRC with curvature change
    >>> y = hrc(x, jax.nn.relu, c_in=1.0, c_out=2.0)
    >>>
    >>> # Custom activation
    >>> def custom_act(z):
    ...     return jax.nn.gelu(z) * 0.5
    >>> y = hrc(x, custom_act, c_in=1.0, c_out=0.5)
    """
    x_space_D = x[..., 1:]  # (..., D) spatial components

    out_space_D = f_r(x_space_D)  # (..., D') — may change dim

    # Curvature scaling sqrt(c_in/c_out) + time reconstruction (shared hrc/htc tail).
    return spatial_to_hyperboloid(out_space_D, c_in, c_out, eps)  # (..., D'+1)


def htc(
    x: Float[Array, "... in_dim_plus_1"],
    f_t: Callable[[Float[Array, "..."]], Float[Array, "..."]],
    c_in: float,
    c_out: float,
    eps: float = 1e-7,
    *,
    return_space: bool = False,
) -> Float[Array, "... out_dim_plus_1"] | Float[Array, "... out_dim"]:
    """Hyperbolic Transformation Component.

    Applies a Euclidean linear transformation f_t to the full hyperboloid point
    (including time component), then maps the result to the hyperboloid with
    curvature c_out.

    Mathematical formula:
        space = sqrt(c_in/c_out) * f_t(x)
        time  = sqrt(||space||^2 + 1/c_out)
        output = [time, space]

    where f_t takes the full (dim+1)-dimensional input and produces the output
    spatial components.

    Parameters
    ----------
    x : Array of shape (..., in_dim+1)
        Input point(s) on the hyperboloid manifold with curvature c_in.
        All components (time and spatial) are passed to f_t.
    f_t : Callable
        Euclidean linear transformation applied to the full input. Takes
        (in_dim+1)-dimensional input and produces out_dim-dimensional output
        (which becomes the spatial components of the output).
    c_in : float
        Input curvature parameter (must be positive, c > 0).
    c_out : float
        Output curvature parameter (must be positive, c > 0).
    eps : float, optional
        Small value for numerical stability (default: 1e-7).
    return_space : bool, optional
        If True, return only the spatial part ``sqrt(c_in/c_out) * f_t(x)``, shape ``(..., out_dim)``,
        without computing the time coordinate: the same values as ``htc(...)[..., 1:]``, bit for bit
        (default: False).

    Returns
    -------
    y : Array of shape (..., out_dim+1), or (..., out_dim) if return_space
        Output point(s) on the hyperboloid manifold with curvature c_out, or their spatial part.

    Notes
    -----
    - Unlike HRC, f_t operates on the full point including the time component
    - f_t's output dimension determines the output spatial dimension
    - This is typically used for learnable linear transformations
    - The spatial scaling factor sqrt(c_in/c_out) ensures proper curvature transformation

    See Also
    --------
    hrc : Hyperbolic Regularization Component for spatial-only operations.
    HTCLinear : Module wrapper for htc with learnable linear transformation.

    References
    ----------
    Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
    Hyperbolic Space", 2025.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.nn_layers.hyperboloid_core import htc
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
    >>> y = htc(x, linear, c_in=1.0, c_out=2.0)
    >>> y.shape
    (4,)  # (3 spatial + 1 time)
    """
    # f_t: (..., A_in) → (..., D_out) where A_in = in_dim+1
    out_D = f_t(x)

    if return_space:
        # The scaled spatial part alone, as spatial_to_hyperboloid scales it. Slicing the full output instead
        # leaves the time coordinate's cotangent chain (zeros times its derivative) in the backward, which XLA
        # does not remove: a float `0 * x` is not 0 for a non-finite x.
        return jnp.sqrt(quotient_in_input_dtype(c_in, c_out, out_D.dtype)) * out_D  # (..., D_out)
    # Curvature scaling sqrt(c_in/c_out) + time reconstruction (shared hrc/htc tail).
    return spatial_to_hyperboloid(out_D, c_in, c_out, eps)  # (..., D_out+1)
