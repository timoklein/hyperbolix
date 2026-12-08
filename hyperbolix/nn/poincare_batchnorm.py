"""Poincaré batch normalization for JAX/Flax NNX.

Implements PoincareBatchNorm2D following the Poincaré ResNet
(van Spengler et al. 2023). The layer operates in tangent space
(matching conv layer I/O), mapping to the manifold internally
for geometric operations.

Algorithm:
    1. expmap_0(x) — tangent input → manifold
    2. expmap_0(self.mean) — learned mean → manifold
    3. Compute Einstein midpoint and Fréchet variance on manifold
    4. logmap(x, batch_midpoint) — log-map all points at midpoint
    5. ptransp(v, batch_midpoint, learned_mean) — parallel transport
    6. Rescale by sqrt(learned_var / (batch_var + norm_eps))
    7. expmap(v, learned_mean) — map back to manifold at learned mean
    8. logmap_0(output) — manifold → tangent output

Dimension key:
  B: batch size
  H: height          W: width
  C: channels        N: flattened batch+spatial (B*H*W)
  M: points of a weighted midpoint (N midpoints of M points)
  K: segments (codes) of a one-hot midpoint
"""

from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.manifolds.protocol import Manifold
from hyperbolix.utils.math_utils import safe_sqrt
from hyperbolix.utils.precision import MATMUL_PRECISION

# Largest (rows, M, C) Klein-deviation block `poincare_weighted_midpoint` forms at once, in elements
# (64 MiB in float32). Below it the deviations are one dense tensor; above it they go in row blocks.
_MIDPOINT_DEVIATION_BUDGET = 1 << 24


def poincare_midpoint(
    x: Float[Array, "N C"],
    c: float,
    *,
    eps: float = 0.0,
) -> Float[Array, "C"]:
    """Compute the (Einstein) gyromidpoint of Poincaré ball points.

    Delegates to :func:`poincare_weighted_midpoint` (GGBall Eq. 41) with uniform
    weights::

        mu = (1/2) ⊗_c [ Σ λ(x_n)·x_n / Σ (λ(x_n) - 1) ]

    NOTE: an earlier version computed ``Σ(λ²·x) / Σ(λ²)``, which is *not* a
    midpoint (it is not equidistant for two points and is biased toward points
    near the ball boundary, where λ explodes).

    Parameters
    ----------
    x : Array, shape (N, C)
        Points on the Poincaré ball. The midpoint is computed in their dtype.
    c : float
        Curvature (positive).
    eps : float
        Rows whose denominator ``Σ (λ(x_n) - 1)`` is at most ``eps`` count as empty (default: 0.0). With
        uniform weights the denominator is at least N, so it never binds.

    Returns
    -------
    Array, shape (C,)
        Gyromidpoint on the Poincaré ball.
    """
    weights_1N = jnp.ones((1, x.shape[0]), dtype=x.dtype)  # (1, N) uniform
    return poincare_weighted_midpoint(x, weights_1N, c, eps=eps, centroid_form="variance")[0]


def poincare_weighted_midpoint(
    points: Float[Array, "M C"],
    weights: Float[Array, "N M"],
    c: float,
    *,
    eps: float = 0.0,
    centroid_form: Literal["variance", "gemm"] = "variance",
) -> Float[Array, "N C"]:
    """Weighted Poincaré gyromidpoint over M points (GGBall Eq. 41).

    Generalises :func:`poincare_midpoint` (the unweighted Einstein midpoint of N
    points) to N *weighted* midpoints, mirroring the hyperboloid
    :func:`hyperbolix.nn.hyperboloid_midpoint`. For weight-vector ``w_n`` over
    the M points::

        mu_n = (1/2) ⊗_c [ Σ_m w_nm · λ(x_m) · x_m  /  Σ_m w_nm · (λ(x_m) - 1) ]

    where ``λ(x) = 2 / (1 - c‖x‖²)`` is the conformal factor and ``⊗_c`` is
    Möbius scalar multiplication. For N copies of a single point it returns that point.

    **Evaluation.** The bracket is the Einstein midpoint ``k̄`` in Beltrami-Klein
    coordinates, and ``½ ⊗_c`` maps it back to the ball. In float32 that Klein point
    cannot hold more than half the ball's radius (``√c·d ≈ 6.32``), and the ``proj``
    the old evaluation needed there clamped every midpoint past it with a zero radial
    gradient. Here the same midpoint is formed on the hyperboloid, as
    ``hyperboloid_to_poincare(hyperboloid_midpoint(...))`` of the lifted points would, in
    closed form on the ball: with ``gamma_m = λ_m - 1`` (the lifted time coordinate times
    ``√c``), ``k_m = λ_m·x_m/gamma_m`` (Klein), ``A_n = Σ_m w_nm λ_m x_m``,
    ``D_n = Σ_m w_nm gamma_m`` and ``k̄_n = A_n/D_n``::

        mu_n = A_n / (D_n + S_n),   S_n² = D_n² - c‖A_n‖²
                                         = D_n · Σ_m w_nm (1/gamma_m + c·gamma_m·‖k_m - k̄_n‖²).

    The second form of ``S_n²`` (the Klein variance identity of
    :func:`~hyperbolix.nn.hyperboloid_midpoint`) has only non-negative terms for
    non-negative weights, so nothing cancels; ``D_n + S_n`` adds two positive numbers.
    Its cost is one ``(N, M, C)`` elementwise reduction on top of the two contractions,
    as in ``hyperboloid_midpoint``'s default form. Past ``2^24`` elements (64 MiB in float32) it
    is taken in blocks of rows, so many weight rows keep the forward's temporary memory of one
    call near that cap plus ``O(N·C + M·C)`` (68 MiB at N = 512, M = 8192, C = 64 in float32,
    where 1.5.2's Klein average needed 2.1 MiB; ``value_and_grad`` needs 2 to 2.7 times the cap).
    The block size is set per call, so under ``vmap`` the memory grows with the mapped size:
    8 heads of N = M = 1024, C = 64 need 566 MiB in the forward on XLA:CPU (1.5.2: 2.1 MiB).

    **``centroid_form="gemm"``** (opt-in) takes ``S_n²`` from the contractions instead: the GEMM value
    ``D_n² - c‖A_n‖²`` and one more matrix-vector contraction ``Σ_m w_nm/gamma_m``, with no
    ``(N, M, C)`` intermediate. On XLA:CPU in float32, at N = 512, M = 8192, C = 64 the forward needs
    2.1 MiB of temporary memory and 10 ms (``"variance"``: 68 MiB, 340 ms) and ``value_and_grad``
    2.3 MiB and 30 ms (151 MiB, 960 ms); under ``vmap`` over 8 heads of N = M = 1024 the forward
    needs 2.2 MiB and 15 ms (566 MiB, 860 ms). The GEMM value cancels: its rounding is about ``eps·D_n²``,
    so for weight on a tight group at scaled radius ``a`` (``D_n ≈ cosh(a)·Σ_m w_nm``,
    ``S_n² ≈ (Σ_m w_nm)²``) its relative error in ``S_n²`` is about ``eps·e^(2a)/4`` (float32: 0.26 at
    ``a = 8``, 14 at ``a = 10``). Rounded down, it puts the midpoint too far out.

    The form therefore takes ``max(D_n² - c‖A_n‖², D_n·Σ_m w_nm/gamma_m)``. The second term is the
    identity's first term alone: for ``c > 0`` and a row without negative weights every dropped term
    ``c·D_n·w_nm·gamma_m·‖k_m - k̄_n‖²`` is non-negative, so it is a lower bound on ``S_n²``, exact
    when the row's weight sits on coincident points (one point, in particular). The floor is taken only
    in rows whose GEMM value cancels at least half of ``D_n²`` (``c‖A_n‖² ≥ D_n²/2``; a tight group
    passes it from scaled radius ``a = atanh(1/√2) ≈ 0.88``): elsewhere the GEMM value is accurate,
    and a spread term below its rounding (a small ``c``, a small cloud near the origin) would let
    rounding pick the floor, whose derivative in ``c`` misses the spread term's, an O(1) share of
    ``d mu/dc`` there (float32, ``c`` from 1e-8 to 2e-7 or a cloud of radius 1e-4 at ``c = 1``:
    relative error up to 2.9 before this condition, 2e-6 with it). Rows with a negative weight, and
    ``c ≤ 0`` (e.g. a ``Stereographic`` sphere), keep the GEMM value too.
    In float32 (c = 1, C = 64, M = N = 64, against the float64 ``"variance"`` result of the same
    inputs):

    - no midpoint lies farther out than the exact one by more than the dropped spread term allows:
      at most 1.6e-2 past it for coincident points, single points and groups of spread 0.1 at ``a``
      up to 12 (about the float32 ``"variance"`` form's own error there), 0.31 for groups of spread
      1, where the plain GEMM value lies up to 2.6 past it;
    - rows whose GEMM value rounds below the floor (about half of the rows on coincident points past
      ``a ≈ 4``) are exact, with the exact first derivative; the other rows keep the GEMM value and
      its inward error. The floor thus fixes the median and the outward side, not the tail: for one
      cluster of coincident points the error is 2.4e-4 / 0.15 / 0.26 (median / 90th percentile / max)
      at ``a = 8`` and 1.5e-3 / 1.3 / 1.8 at ``a = 10`` (plain GEMM value: 5.8e-2 / 0.23 / 1.6 and
      1.0 / 1.6 / 2.0; ``"variance"``: at most 2.9e-4 and 2.3e-3);
    - for points spread around the origin out to ``a = 12`` nothing cancels and the form matches
      ``"variance"``.

    Rows that take the floor take its derivatives. On coincident points their first derivatives in
    the points, the weights and ``c`` and their second derivatives in ``c`` are exact, but the second
    derivative in the points misses the spread term's, whose value and first derivative vanish there:
    an error the size of that second derivative, in float64 too. On tight clusters that are not
    coincident the floor also drops the spread term's first derivatives, which no longer vanish. In
    float64 (c = 1, spread 1e-4, rows where rounding takes the floor at ``a = 10`` and 12) the first
    derivative in the points is about 7e-5 relative off (5.6e-5 against 0.77; plain GEMM value:
    2.9e-8), the mixed second derivative in ``c`` and the points is off by O(1) (0.31 against 0.52 at
    ``a = 10``, 1.1 against 3.3 at ``a = 12``) and the second derivative in the points by up to 85 %.
    A value-only floor (``gemm + stop_gradient(floored - gemm)``) would keep these at 1e-4 to 1e-8 in
    float64 but makes the float32 first derivatives worse than the plain maximum (on coincident points
    2.4e-3 against 7.4e-6 at ``a = 6`` and 1.4 against 2.6e-2 at ``a = 10``), so the plain maximum is
    used; second-order uses (a learnable ``c`` under a meta-gradient) want ``"variance"`` far out. A tie
    keeps the GEMM value, so the all-origin cloud and ``c = 0`` use the GEMM value's derivatives.

    This is the codebook-centroid operator of the hyperbolic-EMA VQ update
    (GGBall, Bu et al. 2026): pass the assigned encoder points as ``points`` and
    the transposed one-hot assignment matrix ``(num_codes, N)`` as ``weights`` to
    get one midpoint per code.

    Parameters
    ----------
    points : Array, shape (M, C)
        Points on the Poincaré ball with curvature ``c``. The midpoints are computed in their
        dtype: weights and ``c`` are cast to it, and so is the result.
    weights : Array, shape (N, M)
        Combination weights, one row per output midpoint. Typically non-negative
        (assignment / attention weights). The midpoint does not depend on a row's
        common weight scale, and because ``λ(x) ≥ 2`` the denominator
        ``D_n = Σ_m w_nm (λ-1)`` is at least the row's total weight, so a row with any
        positive mass gets its midpoint, however small that mass; an all-zero row maps
        to the origin.
    c : float
        Curvature (positive).
    eps : float
        Rows with ``|D_n| <= eps`` count as empty and map to the origin instead of 0/0 (default: 0.0, only
        an all-zero row). A positive ``eps`` also sends every row of total weight below about ``eps``
        near the origin.
    centroid_form : {"variance", "gemm"}
        How ``S_n²`` is evaluated; a static Python choice (default: ``"variance"``, exact; ``"gemm"``
        is the cheaper form from the contractions, see above). The weight sums of a row whose ``D_n`` is
        below ``tiny**(1/4)`` of the dtype (float32: 3.3e-10) are multiplied by an exact power of 4, so in
        float32 both forms give the value and the first derivatives to float32 accuracy for rows of total
        weight down to 1e-30 (1e-4 at 1e-35, where the products ``w_nm·λ_m·x_m`` reach the subnormal
        range; weights that underflow to subnormals may be flushed to zero, which drops them from the row).

    Returns
    -------
    Array, shape (N, C)
        Weighted gyromidpoints on the Poincaré ball.

    Raises
    ------
    ValueError
        If ``centroid_form`` is not ``"variance"`` or ``"gemm"``.
    """
    if centroid_form not in ("variance", "gemm"):
        raise ValueError(f"centroid_form must be 'variance' or 'gemm', got {centroid_form!r}")
    points_MC = jnp.asarray(points)
    manifold = Poincare(dtype=points_MC.dtype)  # the points' dtype decides
    weights_NM, gamma_M, inv_gamma_M, klein_MC, numerator_NC, denom_safe_N, c_arr, scale_N = _weighted_moments(
        points_MC, weights, manifold, c, eps
    )
    if centroid_form == "gemm":
        raw_N, floor_N = _gemm_spread_sq_terms(weights_NM, inv_gamma_M, numerator_NC, denom_safe_N, c_arr, scale_N)
        spread_sq_N = _floored_spread_sq(raw_N, floor_N, weights_NM, numerator_NC, denom_safe_N, c_arr)  # (N,), S_n²
        # abs: negative weights are unsupported, but keep the square root real for them.
        return _midpoint_from_spread(numerator_NC, denom_safe_N, safe_sqrt(jnp.abs(spread_sq_N)), manifold, c_arr)
    klein_mean_NC = numerator_NC / denom_safe_N[:, None]  # (N, C), Einstein midpoint k̄_n in Klein

    # Σ_m w_nm (1/gamma_m + c·gamma_m·‖k_m - k̄_n‖²), the differences taken directly (no expanded squares).
    num_rows, num_points, dim = weights_NM.shape[0], points_MC.shape[0], points_MC.shape[1]
    rows_per_block = max(1, _MIDPOINT_DEVIATION_BUDGET // max(1, num_points * dim))
    if num_rows <= rows_per_block:
        sq_dev_NM = jnp.sum((klein_MC[None, :, :] - klein_mean_NC[:, None, :]) ** 2, axis=-1)  # (N, M)
        var_N = jnp.sum(weights_NM * (inv_gamma_M[None, :] + c_arr * gamma_M[None, :] * sq_dev_NM), axis=-1)  # (N,)
    else:
        # Many rows (e.g. (num_codes, M) one-hot weights): the (N, M, C) deviations would not fit, so take
        # them in blocks of rows. `checkpoint` keeps the backward from storing every block's deviations.
        def row_variance(mean_and_weights: tuple[Array, Array]) -> Array:
            mean_C, w_M = mean_and_weights
            sq_dev_M = jnp.sum((klein_MC - mean_C[None, :]) ** 2, axis=-1)  # (M,)
            return jnp.sum(w_M * (inv_gamma_M + c_arr * gamma_M * sq_dev_M))  # scalar

        var_N = jax.lax.map(jax.checkpoint(row_variance), (klein_mean_NC, weights_NM), batch_size=rows_per_block)  # (N,)
    return _midpoint_from_moments(numerator_NC, denom_safe_N, scale_N * var_N, manifold, c_arr)


def _weighted_moments(
    points_MC: Array, weights_NM: Array, manifold: Poincare, c: float, eps: float
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Cast the inputs and form ``A_n``, ``D_n`` (empty rows set to 1) and the per-point lift.

    Returns ``(weights_NM, gamma_M, 1/gamma_M, klein_MC, A_NC, D_safe_N, c, scale_N)``, all in the manifold's
    dtype. ``A_n`` and ``D_n`` are multiplied by the row's ``scale_N`` (:func:`_tiny_row_scale`); every other
    weight sum of the row must be multiplied by it too.
    """
    points_MC = manifold._cast(jnp.asarray(points_MC))
    weights_NM = manifold._cast(jnp.asarray(weights_NM))
    c_arr = manifold._cast_c(c)  # scalar in the manifold's dtype
    lambda_M, gamma_M, inv_gamma_M, klein_MC = _klein_lift(points_MC, manifold, c_arr)

    # A_n = Σ_m w_nm λ_m x_m and D_n = Σ_m w_nm gamma_m. Both contractions are pinned HIGHEST: this is the
    # Poincaré counterpart of `hyperboloid_midpoint`, and λ grows without bound near the boundary, so a
    # TF32 ~1e-3 relative error on either sum lands directly on the midpoint (see hyperbolix.utils.precision).
    numerator_NC = jnp.einsum("nm,mc->nc", weights_NM, lambda_M[:, None] * points_MC, precision=MATMUL_PRECISION)  # (N, C)
    denom_N = jnp.einsum("nm,m->n", weights_NM, gamma_M, precision=MATMUL_PRECISION)  # (N,)
    # Rows of tiny weight are brought to D_n in [1/4, 1) by an exact power of 4, applied to the contractions'
    # results (the same bits as scaling the weights, without an (N, M) copy).
    scale_N = _tiny_row_scale(denom_N)  # (N,), 1 except in rows of tiny weight
    numerator_NC = scale_N[:, None] * numerator_NC  # (N, C)
    denom_N = scale_N * denom_N  # (N,)
    # The empty-row test and its replacement on the caller's weight scale: D_n/scale_n <= eps becomes
    # D_n <= eps·scale_n (exact for eps = 0), and 1 becomes scale_n, so a row a positive eps sends near the
    # origin keeps the result A_n/(1 + S_n) it has without the rescale.
    denom_safe_N = _empty_rows_to_one(denom_N, eps * scale_N, one_N=scale_N)  # (N,)
    return weights_NM, gamma_M, inv_gamma_M, klein_MC, numerator_NC, denom_safe_N, c_arr, scale_N


def _tiny_row_scale(denom_N: Array) -> Array:
    """The exact power of 4 by which a row's weight sums are multiplied: 1, or more where the row's weight is tiny.

    A row whose ``|D_n|`` is positive but below ``tiny**(1/4)`` of the dtype (float32: 3.3e-10) gets the factor
    that brings it into ``[1/4, 1)``; ``D_n`` is at least the row's total weight for non-negative weights.

    The midpoint does not depend on a row's common weight scale, but the arithmetic does: in float32 a row
    of total weight below about 1e-18 underflows ``D_n²`` (the ``"gemm"`` form), and below about 5e-20 the
    backward of ``A_n/(D_n + S_n)`` and ``sqrt(D_n)`` overflows (``1/y²``, ``1/sqrt(D_n)``), which turns the
    gradient of every point NaN. The factor is a power of 4, so every weight sum of the row (``A_n``, ``D_n``,
    ``var_n``, and with them ``sqrt(D_n)``) is scaled exactly and the midpoint's value is unchanged; it is a
    constant to the derivative, which is right because the midpoint does not change along the scale. Every
    other row is multiplied by exactly 1, so its value and derivatives keep their bits. ``tiny**(1/4)``
    keeps ``D_n²``, ``1/D_n²`` and ``1/sqrt(D_n)`` of an unscaled row a quarter of the exponent range from
    either end. Taken from ``D_n`` rather than from the weights, it adds no reduction over the ``(N, M)``
    weights (on XLA:CPU a row maximum of them cost 1.4 to 1.5 times the whole midpoint at N = 64, M = 256).
    """
    finfo = jnp.finfo(denom_N.dtype)
    size_N = jax.lax.stop_gradient(jnp.abs(denom_N))  # (N,), the factor is a constant to the derivative
    tiny_N = (size_N > 0) & (size_N < float(finfo.tiny) ** 0.25)  # (N,)
    size_safe_N = jnp.where(tiny_N, size_N, jnp.ones_like(size_N))  # (N,), 1 outside the rescaled rows
    mantissa_N, exponent_N = jnp.frexp(size_safe_N)  # |D| = m·2^e, m in [1/2, 1)
    # 2^e exactly (the true quotient is representable), or 2^(e+1) for odd e, so the factor is a power of 4;
    # the floor at the smallest normal keeps 1/power finite for a subnormal D_n.
    power_N = (size_safe_N / mantissa_N) * jnp.where(exponent_N % 2 == 0, 1.0, 2.0).astype(size_N.dtype)  # (N,)
    power_N = jnp.maximum(power_N, jnp.asarray(finfo.tiny, size_N.dtype))  # (N,)
    return jnp.where(tiny_N, 1.0 / power_N, jnp.ones_like(power_N))  # (N,), 4^k, or 1


def _empty_rows_to_one(denom_N: Array, eps: float | Array, one_N: Array | None = None) -> Array:
    """``D_n`` with the rows ``|D_n| <= eps`` set to 1, so that an empty row maps to the origin instead of 0/0.

    An empty row has ``A_n = 0`` and spread 0, so it gives ``0/(1 + 0)``. Any row with positive mass has
    ``D_n >= Σ_m w_nm > 0`` (``gamma >= 1``) and a midpoint that does not depend on the row's common weight
    scale, so the default ``eps = 0`` leaves every such row alone, down to the smallest positive total weight.
    ``one_N`` replaces the 1 for rows whose weight sums were rescaled (``_tiny_row_scale``).
    """
    one_N = jnp.ones_like(denom_N) if one_N is None else one_N
    return jnp.where(jnp.abs(denom_N) <= eps, one_N, denom_N)  # (N,)


def _gemm_spread_sq_terms(
    weights_NM: Array, inv_gamma_M: Array, numerator_NC: Array, denom_N: Array, c_arr: Array, scale_N: Array
) -> tuple[Array, Array]:
    """``(D_n² - c‖A_n‖², D_n·Σ_m w_nm/gamma_m)``: ``S_n²`` from the contractions, and its floor.

    The floor is the variance identity's first term alone. For non-negative weights every dropped
    term is non-negative, so it is a lower bound on ``S_n²``, and it is exact when a row's weight
    sits on coincident points (one point, in particular).
    """
    raw_N = denom_N * denom_N - c_arr * jnp.sum(numerator_NC * numerator_NC, axis=-1)  # (N,), cancels far out
    inv_sum_N = scale_N * jnp.einsum("nm,m->n", weights_NM, inv_gamma_M, precision=MATMUL_PRECISION)  # (N,)
    return raw_N, denom_N * inv_sum_N


def _floored_spread_sq(
    raw_N: Array, floor_N: Array, weights_NM: Array, numerator_NC: Array, denom_N: Array, c_arr: Array
) -> Array:
    """``max(D_n² - c‖A_n‖², D_n·Σ_m w_nm/gamma_m)`` in rows whose GEMM value cancels, else the GEMM value.

    The floor bounds ``S_n²`` from below only for ``c > 0`` and a row without negative weights. At ``c = 0``
    the two agree for every cloud (each dropped term carries a factor ``c``) and only the GEMM value has
    the right derivative in ``c``; for ``c < 0`` (a ``Stereographic`` sphere) the dropped terms are not
    signed. A row takes the floor only where the GEMM value cancels at least half of ``D_n²``
    (``c‖A_n‖² ≥ D_n²/2``, a fixed ratio that implies ``c > 0``): elsewhere it is accurate to a few
    rounding errors, but a spread term below that rounding (a small ``c``, or a small cloud near the
    origin) would let rounding pick the floor, whose derivative in ``c`` misses the spread term's, an
    O(1) share of the total there. A tie keeps the GEMM value and its derivative (``where``, not
    ``maximum``, whose derivative splits a tie between the two).
    """
    # (N,) selectors only: no derivative flows through them.
    cancels_N = 2.0 * c_arr * jnp.sum(numerator_NC * numerator_NC, axis=-1) >= denom_N * denom_N  # c‖A‖² ≥ D²/2
    floor_valid_N = cancels_N & (jnp.min(weights_NM, axis=-1) >= 0)  # the row's smallest weight
    return jnp.where(floor_valid_N & (raw_N < floor_N), floor_N, raw_N)  # (N,)


def _klein_lift(points_MC: Array, manifold: Poincare, c_arr: Array) -> tuple[Array, Array, Array, Array]:
    """``(λ_m, gamma_m, 1/gamma_m, k_m)`` of ball points, with ``gamma = λ - 1`` and ``k = λ·x/gamma`` (Klein)."""
    # λ per point (conformal_factor is batched and returns (M, 1)), then gamma = λ - 1 = (1 + c‖x‖²)·λ/2
    # and 1/gamma = 2/((1 + c‖x‖²)·λ), both without a subtraction.
    lambda_M = manifold.conformal_factor(points_MC, c_arr)[:, 0]  # (M,)
    one_plus_M = 1.0 + c_arr * jnp.sum(points_MC**2, axis=-1)  # (M,)
    gamma_M = 0.5 * one_plus_M * lambda_M  # (M,), >= 1
    inv_gamma_M = 2.0 / (one_plus_M * lambda_M)  # (M,), in (0, 1]
    klein_MC = (2.0 / one_plus_M)[:, None] * points_MC  # (M, C), k_m = λ_m·x_m/gamma_m
    return lambda_M, gamma_M, inv_gamma_M, klein_MC


def _midpoint_from_moments(numerator_NC: Array, denom_N: Array, var_N: Array, manifold: Poincare, c_arr: Array) -> Array:
    """``mu_n = A_n/(D_n + S_n)`` with ``S_n = sqrt(D_n·var_n)``, projected onto the ball."""
    # S_n² = D_n·var_n. abs: negative weights are unsupported, but keep the square roots real for them.
    spread_N = safe_sqrt(jnp.abs(denom_N)) * safe_sqrt(jnp.abs(var_N))  # (N,), S_n
    return _midpoint_from_spread(numerator_NC, denom_N, spread_N, manifold, c_arr)


def _midpoint_from_spread(numerator_NC: Array, denom_N: Array, spread_N: Array, manifold: Poincare, c_arr: Array) -> Array:
    """``mu_n = A_n/(D_n + S_n)``, projected onto the ball."""
    mu_NC = numerator_NC / (denom_N + spread_N)[:, None]  # (N, C)
    return jax.vmap(manifold.proj, in_axes=(0, None))(mu_NC, c_arr)


def _poincare_segment_midpoint(
    points_MC: Float[Array, "M C"],
    segment_ids_M: Array,
    num_segments: int,
    manifold: Poincare,
    c: float,
) -> Float[Array, "K C"]:
    """:func:`poincare_weighted_midpoint` with one-hot weights ``w_km = [segment_ids_m == k]``.

    The same midpoint per segment, from segment sums instead of the dense ``(K, M)`` weights, so
    the direct Klein deviations take ``O(M·C)`` memory instead of the dense form's ``(K, M, C)``
    (1 GiB at K = 512, M = 8192, C = 64 in float32). Used by the VQ codebook EMA update.
    An empty segment maps to the origin.
    """
    points_MC = manifold._cast(jnp.asarray(points_MC))
    c_arr = manifold._cast_c(c)  # scalar in the manifold's dtype
    lambda_M, gamma_M, inv_gamma_M, klein_MC = _klein_lift(points_MC, manifold, c_arr)

    numerator_KC = jax.ops.segment_sum(lambda_M[:, None] * points_MC, segment_ids_M, num_segments)  # (K, C)
    denom_K = jax.ops.segment_sum(gamma_M, segment_ids_M, num_segments)  # (K,)
    denom_safe_K = _empty_rows_to_one(denom_K, 0.0)  # (K,), an empty segment -> origin
    klein_mean_KC = numerator_KC / denom_safe_K[:, None]  # (K, C)

    # Each point's deviation from its own segment's Klein mean, taken directly.
    sq_dev_M = jnp.sum((klein_MC - klein_mean_KC[segment_ids_M]) ** 2, axis=-1)  # (M,)
    var_K = jax.ops.segment_sum(inv_gamma_M + c_arr * gamma_M * sq_dev_M, segment_ids_M, num_segments)  # (K,)
    return _midpoint_from_moments(numerator_KC, denom_safe_K, var_K, manifold, c_arr)


def _poincare_pair_midpoint(
    x_KC: Float[Array, "K C"],
    y_KC: Float[Array, "K C"],
    weight_x: float | Array,
    manifold: Poincare,
    c: float,
) -> Float[Array, "K C"]:
    """Row-wise two-point :func:`poincare_weighted_midpoint` of ``{x_k, y_k}`` with weights ``(weight_x, 1 - weight_x)``.

    The same moments, sums of two terms taken elementwise over all K rows at once instead of K two-point
    contractions under ``vmap``. Used by the VQ codebook EMA blend.
    """
    x_KC = manifold._cast(jnp.asarray(x_KC))
    y_KC = manifold._cast(jnp.asarray(y_KC))
    c_arr = manifold._cast_c(c)  # scalar in the manifold's dtype
    w_x = manifold._cast(jnp.asarray(weight_x))  # scalar in the manifold's dtype
    w_y = 1.0 - w_x  # scalar
    lambda_x_K, gamma_x_K, inv_gamma_x_K, klein_x_KC = _klein_lift(x_KC, manifold, c_arr)
    lambda_y_K, gamma_y_K, inv_gamma_y_K, klein_y_KC = _klein_lift(y_KC, manifold, c_arr)

    numerator_KC = w_x * lambda_x_K[:, None] * x_KC + w_y * lambda_y_K[:, None] * y_KC  # (K, C)
    denom_K = w_x * gamma_x_K + w_y * gamma_y_K  # (K,)
    denom_safe_K = _empty_rows_to_one(denom_K, 0.0)  # (K,)
    klein_mean_KC = numerator_KC / denom_safe_K[:, None]  # (K, C)

    sq_dev_x_K = jnp.sum((klein_x_KC - klein_mean_KC) ** 2, axis=-1)  # (K,)
    sq_dev_y_K = jnp.sum((klein_y_KC - klein_mean_KC) ** 2, axis=-1)  # (K,)
    var_K = w_x * (inv_gamma_x_K + c_arr * gamma_x_K * sq_dev_x_K) + w_y * (inv_gamma_y_K + c_arr * gamma_y_K * sq_dev_y_K)
    return _midpoint_from_moments(numerator_KC, denom_safe_K, var_K, manifold, c_arr)


def frechet_variance(
    x_NC: Float[Array, "N C"],
    mean_C: Float[Array, "C"],
    manifold: Manifold,
    c: float,
) -> Float[Array, ""]:
    """Compute Fréchet variance: mean squared geodesic distance to mean.

    Manifold-generic: only ``dist`` is used, so any ``Manifold`` works — the gyro
    normalization layers call this with Hyperboloid and ProperVelocity instances too.

    Parameters
    ----------
    x_NC : Array, shape (N, C)
        Points on the manifold.
    mean_C : Array, shape (C,)
        Mean point on the manifold.
    manifold : Manifold
        Manifold instance (anything satisfying the ``Manifold`` protocol).
    c : float
        Curvature (positive).

    Returns
    -------
    Array, scalar
        Mean of squared geodesic distances.
    """
    # dist per point: (N,)
    dists_N = jax.vmap(manifold.dist, in_axes=(0, None, None))(x_NC, mean_C, c)
    return jnp.mean(dists_N**2)


class PoincareBatchNorm2D(nnx.Module):
    """Poincaré batch normalization for 2D feature maps.

    Operates in tangent space (matching conv layer I/O). Internally maps
    to the manifold for geometric operations (midpoint, parallel transport,
    variance rescaling), then maps back to tangent space.

    Follows ``nnx.BatchNorm`` interface: ``use_running_average`` is a
    constructor parameter overridable at call time.

    Parameters
    ----------
    dim : int
        Number of channels (Poincaré ball dimension per pixel).
    use_running_average : bool
        If True, use running statistics instead of batch statistics
        (default: False). Overridable at call time.
    momentum : float
        EMA momentum for running statistics (default: 0.9).
    norm_eps : float
        The epsilon of ``sqrt(var / (batch_var + norm_eps))``, also the floor of the batch
        midpoint's denominator (default: 1e-6).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the learnable parameters (default: jnp.float32); the
        running statistics use it too, but never below float32.

    Notes
    -----
    The learned variance ``self.var`` is an unconstrained scalar used as
    ``sqrt(var / (batch_var + norm_eps))`` — if gradient descent drives it
    negative, the sqrt produces NaN (at exactly 0 its gradient is 0). This matches the reference (van
    Spengler's PoincareBatchNorm uses an unconstrained ``nn.Parameter``
    under the same sqrt), so we keep the parameterization; in practice the
    init at 1.0 and typical learning rates keep it positive. If you observe
    NaNs originating here, reparameterize via softplus in your model or
    clamp ``self.var`` after optimizer steps.

    References
    ----------
    van Spengler et al. "Poincaré ResNet." ICML 2023.
    """

    def __init__(
        self,
        *,
        dim: int,
        use_running_average: bool = False,
        momentum: float = 0.9,
        norm_eps: float = 1e-6,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.dim = dim
        self.use_running_average = use_running_average
        self.momentum = momentum
        self.norm_eps = norm_eps
        self.dtype = dtype

        # Learnable parameters (tangent space), stored in param_dtype; manifold operations
        # cast them to the compute dtype at their boundaries.
        self.mean = nnx.Param(jnp.zeros((dim,), dtype=param_dtype))  # learned mean
        self.var = nnx.Param(jnp.ones((), dtype=param_dtype))  # learned variance (scalar)

        # Running statistics (tangent space), in param_dtype but never below float32: a bfloat16
        # moving average with momentum 0.9 stops moving once the update falls under its resolution
        # (as HyperboloidHRCBatchNorm). Float32 and float64 parameters are unchanged. The EMA updates in
        # __call__ cast back to this dtype at store time.
        stats_dtype = jnp.promote_types(param_dtype, jnp.float32)
        self.running_mean = nnx.BatchStat(jnp.zeros((dim,), dtype=stats_dtype))
        self.running_var = nnx.BatchStat(jnp.ones((), dtype=stats_dtype))

    def __call__(
        self,
        x: Float[Array, "B H W C"],
        c: float,
        *,
        use_running_average: bool | None = None,
        update_running_stats: bool = True,
    ) -> Float[Array, "B H W C"]:
        """Apply Poincaré batch normalization.

        Parameters
        ----------
        x : Array, shape (B, H, W, C)
            Tangent-space input features.
        c : float
            Curvature (positive).
        use_running_average : bool or None
            Override constructor setting. None uses constructor value.
        update_running_stats : bool
            If False, a training-mode call normalizes with the batch statistics but leaves the
            running statistics untouched; ignored when the running statistics are used
            (default: True). Use it to freeze the statistics while training, or where the module
            is called inside a JAX transform that does not carry it as state (e.g. closed over in
            ``nnx.fori_loop``), where the in-place write raises flax's ``TraceContextError``.

        Returns
        -------
        Array, shape (B, H, W, C)
            Normalized tangent-space output.
        """
        # Resolve use_running_average: call-time > constructor
        if use_running_average is None:
            use_running_average = self.use_running_average

        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        B, H, W, C = x.shape

        # Flatten (B, H, W, C) → (N, C)
        x_NC = x.reshape(-1, C)  # (N, C)

        # --- Map to manifold ---
        # x_NC are tangent vectors; map to Poincaré ball
        x_manifold_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_NC, c)  # (N, C)

        if use_running_average:
            # Use running stats (eval mode)
            batch_mean_tangent_C = self.running_mean[...]  # (C,)
            batch_var = self.running_var[...]  # scalar
        else:
            # Compute batch stats on manifold
            batch_midpoint_C = poincare_midpoint(x_manifold_NC, c, eps=self.norm_eps)  # (C,)
            batch_var = frechet_variance(x_manifold_NC, batch_midpoint_C, manifold, c)  # scalar

            # Map midpoint back to tangent space for running stat storage
            batch_mean_tangent_C = manifold.logmap_0(batch_midpoint_C, c)  # (C,)

            if update_running_stats:
                # Update running statistics (EMA, no gradient flow). The batch
                # stats come from manifold ops (the compute dtype), so cast back to
                # the stat storage dtype at store time.
                new_running_mean_C = self.momentum * self.running_mean[...] + (1.0 - self.momentum) * batch_mean_tangent_C
                self.running_mean[...] = jax.lax.stop_gradient(new_running_mean_C).astype(self.running_mean[...].dtype)
                new_running_var = self.momentum * self.running_var[...] + (1.0 - self.momentum) * batch_var
                self.running_var[...] = jax.lax.stop_gradient(new_running_var).astype(self.running_var[...].dtype)

        # Get the manifold-space mean to use for geometric operations
        # (either from batch or from running stats)
        if use_running_average:
            input_mean_C = manifold.expmap_0(batch_mean_tangent_C, c)  # (C,)
            current_var = batch_var
        else:
            input_mean_C = batch_midpoint_C  # already computed above  # (C,)
            current_var = batch_var

        # Learned mean on manifold
        learned_mean_C = manifold.expmap_0(self.mean[...], c)  # (C,)

        # --- Step 4: logmap all points at input mean ---
        v_NC = jax.vmap(manifold.logmap, in_axes=(0, None, None))(x_manifold_NC, input_mean_C, c)  # (N, C)

        # --- Step 5: parallel transport from input mean to learned mean ---
        v_NC = jax.vmap(manifold.ptransp, in_axes=(0, None, None, None))(v_NC, input_mean_C, learned_mean_C, c)  # (N, C)

        # --- Step 6: rescale by sqrt(learned_var / (batch_var + norm_eps)) ---
        # In the compute dtype (the running variance is stored in at least float32, the learned
        # one in param_dtype). `safe_sqrt`: at var == 0 the plain sqrt's infinite derivative gave a
        # NaN gradient; a negative var still gives NaN.
        manifold_cast = manifold._cast
        scale = safe_sqrt(manifold_cast(self.var[...]) / (manifold_cast(current_var) + self.norm_eps))  # scalar
        v_NC = v_NC * scale  # (N, C)

        # --- Step 7: expmap at learned mean ---
        out_NC = jax.vmap(manifold.expmap, in_axes=(0, None, None))(v_NC, learned_mean_C, c)  # (N, C)

        # --- Step 8: logmap_0 back to tangent space ---
        out_NC = jax.vmap(manifold.logmap_0, in_axes=(0, None))(out_NC, c)  # (N, C)

        # Reshape back to (B, H, W, C)
        return out_NC.reshape(B, H, W, C)

    def set_view(self, use_running_average: bool | None = None):
        """Set the eval/train mode for ``nnx.view``, as ``nnx.BatchNorm.set_view``.

        Parameters
        ----------
        use_running_average : bool or None, optional
            If True, use the running statistics. None leaves it unchanged.
        """
        if use_running_average is not None:
            self.use_running_average = use_running_average
