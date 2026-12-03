"""Riemannian-uniform distribution on a geodesic ball in the Poincaré model.

Samples points uniformly (w.r.t. the Riemannian volume element) within a
geodesic ball B(center, R) of finite radius R. Uses geodesic polar
coordinates: sample a direction on S^{n-1}, sample a radius from the
hyperbolic radial density, form a tangent vector, and map to the ball.

The radial density is p(r) ∝ sinh^{n-1}(√c·r) on [0, R].  A substitution
u = cosh(√c·r) - 1 = 2·sinh²(√c·r/2) (evaluated in the half-angle form, and inverted as
r = 2·asinh(√(u/2))/√c, so small radii do not round away) simplifies sampling:
  - n = 1: no sinh factor, r is uniform on [0, R]
  - n = 2: u is uniform on [0, cosh(√c·R) - 1]  (closed-form)
  - n ≥ 3: rejection sampling with acceptance ∝ (u·(u+2))^{(n-2)/2}. Where the loop cannot accept
    a draw (u_max is not a normal float, or u_max·(u_max+2) overflows), the radius is drawn in
    closed form instead, from V ~ U(0, 1]: the flat limit r = R·V^{1/n}, or the exponential tail.

Dimension key:
  S: sample dimensions (from sample_shape)
  D: spatial/manifold dimension (n)
  Q: quadrature points (64 for GL)
  T: total flattened points (rejection sampling, and log_prob's flattened leading axes)
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from hyperbolix.manifolds import Manifold
from hyperbolix.utils.math_utils import asinh as safe_asinh
from hyperbolix.utils.math_utils import safe_normalize, safe_sqrt
from hyperbolix.utils.math_utils import sinh as safe_sinh

# ---------------------------------------------------------------------------
# 64-point Gauss-Legendre quadrature nodes/weights on [-1, 1].
# Precomputed with numpy.polynomial.legendre.leggauss(64).
#
# Stored as plain Python tuples, not ``jnp.array(..., dtype=float64)``: a module-level
# float64 array warns (and silently truncates to float32) on every import when
# ``jax_enable_x64`` is off, and it pins the quadrature — and therefore ``volume``'s
# return dtype — to one precision regardless of what the caller asked for. ``volume``
# materializes them at its own working dtype instead.
# fmt: off
# ---------------------------------------------------------------------------
_GL_NODES = (
    -9.993050417357721704e-01, -9.963401167719552198e-01, -9.910133714767442870e-01, -9.833362538846259771e-01,
    -9.733268277899109755e-01, -9.610087996520537690e-01, -9.464113748584027652e-01, -9.295691721319395695e-01,
    -9.105221370785028245e-01, -8.893154459951141400e-01, -8.659993981540927699e-01, -8.406292962525803159e-01,
    -8.132653151227975385e-01, -7.839723589433413853e-01, -7.528199072605319397e-01, -7.198818501716108820e-01,
    -6.852363130542332703e-01, -6.489654712546573112e-01, -6.111553551723932776e-01, -5.718956462026340004e-01,
    -5.312794640198945650e-01, -4.894031457070529556e-01, -4.463660172534640869e-01, -4.022701579639916258e-01,
    -3.572201583376681255e-01, -3.113228719902109698e-01, -2.646871622087674236e-01, -2.174236437400070832e-01,
    -1.696444204239928311e-01, -1.214628192961205444e-01, -7.299312178779904237e-02, -2.435029266342442905e-02,
    2.435029266342442905e-02, 7.299312178779904237e-02, 1.214628192961205444e-01, 1.696444204239928311e-01,
    2.174236437400070832e-01, 2.646871622087674236e-01, 3.113228719902109698e-01, 3.572201583376681255e-01,
    4.022701579639916258e-01, 4.463660172534640869e-01, 4.894031457070529556e-01, 5.312794640198945650e-01,
    5.718956462026340004e-01, 6.111553551723932776e-01, 6.489654712546573112e-01, 6.852363130542332703e-01,
    7.198818501716108820e-01, 7.528199072605319397e-01, 7.839723589433413853e-01, 8.132653151227975385e-01,
    8.406292962525803159e-01, 8.659993981540927699e-01, 8.893154459951141400e-01, 9.105221370785028245e-01,
    9.295691721319395695e-01, 9.464113748584027652e-01, 9.610087996520537690e-01, 9.733268277899109755e-01,
    9.833362538846259771e-01, 9.910133714767442870e-01, 9.963401167719552198e-01, 9.993050417357721704e-01,
)

_GL_WEIGHTS = (
    1.783280721694139931e-03, 4.147033260564499287e-03, 6.504457968978502418e-03, 8.846759826363397028e-03,
    1.116813946013102757e-02, 1.346304789671786024e-02, 1.572603047602503037e-02, 1.795171577569728422e-02,
    2.013482315353008756e-02, 2.227017380838296895e-02, 2.435270256871120004e-02, 2.637746971505491173e-02,
    2.833967261425953538e-02, 3.023465707240255429e-02, 3.205792835485149483e-02, 3.380516183714179362e-02,
    3.547221325688230259e-02, 3.705512854024008845e-02, 3.855015317861563984e-02, 3.995374113272054384e-02,
    4.126256324262357611e-02, 4.247351512365361154e-02, 4.358372452932354757e-02, 4.459055816375656622e-02,
    4.549162792741818367e-02, 4.628479658131447183e-02, 4.696818281621007590e-02, 4.754016571483041936e-02,
    4.799938859645842132e-02, 4.834476223480299595e-02, 4.857546744150351148e-02, 4.869095700913981389e-02,
    4.869095700913981389e-02, 4.857546744150351148e-02, 4.834476223480299595e-02, 4.799938859645842132e-02,
    4.754016571483041936e-02, 4.696818281621007590e-02, 4.628479658131447183e-02, 4.549162792741818367e-02,
    4.459055816375656622e-02, 4.358372452932354757e-02, 4.247351512365361154e-02, 4.126256324262357611e-02,
    3.995374113272054384e-02, 3.855015317861563984e-02, 3.705512854024008845e-02, 3.547221325688230259e-02,
    3.380516183714179362e-02, 3.205792835485149483e-02, 3.023465707240255429e-02, 2.833967261425953538e-02,
    2.637746971505491173e-02, 2.435270256871120004e-02, 2.227017380838296895e-02, 2.013482315353008756e-02,
    1.795171577569728422e-02, 1.572603047602503037e-02, 1.346304789671786024e-02, 1.116813946013102757e-02,
    8.846759826363397028e-03, 6.504457968978502418e-03, 4.147033260564499287e-03, 1.783280721694139931e-03,
)
# fmt: on


def _default_float_dtype() -> jnp.dtype:
    """JAX's current default float dtype — float64 when ``jax_enable_x64`` is set, else float32.

    Used as the last fallback when neither an explicit ``dtype``, a ``center`` nor a
    ``manifold_module`` says what precision the caller wants.
    """
    return jnp.dtype(jnp.result_type(float))


def _check_radius(R) -> None:
    """Raise ``ValueError`` for a concrete radius that is negative or NaN.

    A traced ``R`` (inside ``jit``, ``vmap`` or ``grad``) has no value to inspect and passes unchecked.
    """
    try:
        R_np = np.asarray(R)
    except jax.errors.TracerArrayConversionError:
        return
    if not np.all(R_np >= 0):  # `not >=` also rejects NaN
        raise ValueError(f"R must be a non-negative geodesic radius, got {R!r}")


# Below e^{-_SHIFT_DECAY} of its peak, the shifted radial integrand (see `_log_volume`) is dropped:
# e^{-40} = 4.2e-18, under float64's relative precision.
_SHIFT_DECAY = 40.0


# ---------------------------------------------------------------------------
# Volume of geodesic ball
# ---------------------------------------------------------------------------
def volume(c: float, n: int, R: float, dtype=None) -> Float[Array, ""]:
    """Riemannian volume of a geodesic ball B^n_c(R) in n-dim hyperbolic space.

    Vol = ω_{n-1} / c^{(n-1)/2} · ∫₀ᴿ sinh^{n-1}(√c·r) dr

    where ω_{n-1} is the surface area of the unit (n-1)-sphere.

    Computed as ``exp(_log_volume(...))``, the 64-point Gauss-Legendre quadrature in log space. The
    direct product overflowed in its factors although the volume itself is representable: in float32
    ``Γ(n/2)`` passes the float32 maximum at n = 71 and the volume came out 0 (or NaN) from there on.
    The cost is a relative error of ``eps·|log Vol|`` (in float32 about 6e-8 per unit of log-volume).

    Args:
        c: Positive curvature parameter.
        n: Ambient dimension of the Poincaré ball.
        R: Geodesic radius of the ball (non-negative; a concrete negative ``R`` raises ``ValueError``).
        dtype: Working/output dtype. Default: JAX's default float dtype.

    Returns:
        Scalar volume, of dtype ``dtype``.
    """
    _check_radius(R)
    working_dtype = jnp.dtype(dtype) if dtype is not None else _default_float_dtype()
    return jnp.exp(_log_volume(c, n, R, working_dtype))


def _log_volume(c: float, n: int, R: float, dtype) -> Float[Array, ""]:
    """``log(volume(c, n, R))`` computed in log space, so it stays finite where the volume overflows.

    64-point Gauss-Legendre quadrature of the radial integral, summed with ``logsumexp`` over
    ``log(w_q) + log f(node_q)``. In float32 the volume itself passes the float32 maximum at n = 11,
    R = 10 (log-volume 93.8), and ``log(volume)`` was ``inf`` there. ``log(sinh(x))`` is formed as
    ``x + log(-expm1(-2x)) - log 2``, which neither overflows for large ``x`` nor cancels for small ``x``.

    The rule runs on one of two variables:

    * ``r ∈ [0, R]``, the plain rule, where the integrand ``sinh^{n-1}(√c·r)`` is smooth on that scale.
    * The exponential shift ``r = R - u/k``, ``k = (n-1)·√c``, where it is a spike at ``r = R``. With
      ``x = √c·r``, ``sinh^{n-1}(x) = e^{kR - u}·(1 - e^{-2x})^{n-1}/2^{n-1}``, so

          ∫₀ᴿ sinh^{n-1}(√c·r) dr = e^{kR}/(2^{n-1}·k) · ∫₀^{kR} e^{-u}·(1 - e^{-2x(u)})^{n-1} du.

      The log-slope of the new integrand is ``-coth(x(u)) ≤ -coth(√c·R)``, so it has fallen below
      e^{-40} of its value at u = 0 by ``u_cap = 40·tanh(√c·R)``; the rule runs on ``[0, u_cap]``. The
      shift is taken where it truncates, ``kR > u_cap``. On the plain rule the spike was missed: the
      float64 log-volume was 1.29e-2 low at n = 256, √c·R = 10, and in high dimension also at small
      radius, where ``sinh^{n-1}`` is a polynomial of degree n - 1 past the rule's exact degree 127
      (0.12 at n = 4096, √c·R = 0.001). Where ``kR ≤ u_cap`` the plain rule is unchanged.

    Args:
        c: Positive curvature parameter.
        n: Ambient dimension of the Poincaré ball.
        R: Geodesic radius of the ball.
        dtype: Working/output dtype.

    Returns:
        Scalar log-volume, of dtype ``dtype``.
    """
    working_dtype = jnp.dtype(dtype)
    log_2 = jnp.log(jnp.asarray(2.0, dtype=working_dtype))

    # log ω_{n-1} = log 2 + (n/2)·log π - log Γ(n/2)
    half_n = jnp.asarray(n / 2.0, dtype=working_dtype)
    log_omega = log_2 + half_n * jnp.log(jnp.asarray(jnp.pi, dtype=working_dtype)) - jax.lax.lgamma(half_n)

    c_arr = jnp.asarray(c, dtype=working_dtype)
    sqrt_c = jnp.sqrt(c_arr)
    R_arr = jnp.asarray(R, dtype=working_dtype)

    # Map GL nodes from [-1, 1] to [0, R]: r = R/2 · (t + 1). Every node is strictly inside (0, R).
    nodes_Q = jnp.asarray(_GL_NODES, dtype=working_dtype)
    weights_Q = jnp.asarray(_GL_WEIGHTS, dtype=working_dtype)
    x_Q = sqrt_c * (R_arr / 2.0) * (nodes_Q + 1.0)
    log_sinh_Q = x_Q + jnp.log(-jnp.expm1(-2.0 * x_Q)) - log_2
    # n == 1 has no sinh factor. Skipping it (instead of multiplying by zero) keeps a radius-zero
    # ball at log-volume -inf: there log_sinh_Q is -inf, and 0 * -inf would be NaN.
    log_integrand_Q = jnp.log(weights_Q) + (n - 1) * log_sinh_Q if n > 1 else jnp.log(weights_Q)
    log_integral = jnp.log(R_arr / 2.0) + jax.nn.logsumexp(log_integrand_Q)

    if n > 1:
        # Exponential shift (docstring). k·R = (n-1)·√c·R.
        x_R = sqrt_c * R_arr
        u_cap = _SHIFT_DECAY * jnp.tanh(x_R)
        shifted = (n - 1) * x_R > u_cap
        # Double-where: the unselected side gets x_R = 2 and u ∈ [0, 1], where x(u) ≥ 1 and every term is finite,
        # so its zero cotangent cannot meet an inf or NaN (R = 0 would give log(0) here).
        x_R_shift = jnp.where(shifted, x_R, 2.0)
        u_max = jnp.where(shifted, u_cap, 1.0)
        u_Q = 0.5 * u_max * (nodes_Q + 1.0)
        x_u_Q = x_R_shift - u_Q / (n - 1)
        log_f_Q = -u_Q + (n - 1) * jnp.log(-jnp.expm1(-2.0 * x_u_Q))
        log_integral_shift = (
            (n - 1) * (x_R_shift - log_2)
            - jnp.log((n - 1) * sqrt_c)
            + jnp.log(0.5 * u_max)
            + jax.nn.logsumexp(jnp.log(weights_Q) + log_f_Q)
        )
        log_integral = jnp.where(shifted, log_integral_shift, log_integral)

    return log_omega - (n - 1) / 2.0 * jnp.log(c_arr) + log_integral


# ---------------------------------------------------------------------------
# Direction sampling (Muller method)
# ---------------------------------------------------------------------------
def _sample_uniform_direction(
    key: PRNGKeyArray,
    n: int,
    shape: tuple[int, ...],
    dtype,
) -> Float[Array, "... n"]:
    """Sample directions uniformly on S^{n-1} via the Muller method."""
    z_SD = jax.random.normal(key, shape=(*shape, n), dtype=dtype)
    # `safe_normalize` is exactly this three-line idiom, max-scaled: unit rows for every non-zero
    # z (including magnitudes whose square would overflow) and the exact zero vector at z = 0,
    # which is what `z / MIN_NORM` produced anyway.
    return safe_normalize(z_SD)


# ---------------------------------------------------------------------------
# Radial sampling
# ---------------------------------------------------------------------------
def _sample_radial_n2(
    key: PRNGKeyArray,
    c: float,
    R: float,
    shape: tuple[int, ...],
    dtype,
) -> Float[Array, "..."]:
    """Closed-form radial sampling for n = 2.

    u = cosh(√c·r) - 1 is uniform on [0, u_max] when n = 2.

    In float32, u_max overflows past √c·R ≈ 89.42, so every radius is inf and every point NaN: the
    intended loud failure (the old cosh form returned finite, saturated radii). Below √c·R ≈ 2.2e-19
    (float64: 3.0e-154) u_max flushes to 0 on XLA:CPU and every radius is exactly 0. Near that limit
    part of the draws flush too and give r = 0 exactly: 5 % of the samples at √c·R = 1e-18 and 53 %
    at 3e-19 (float32).
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=dtype))
    # u_max = cosh(√c·R) - 1 in the half-angle form 2·sinh²(√c·R/2), which does not cancel: the
    # literal difference rounds to 0 in float32 below √c·R ≈ 3.5e-4. safe_sinh: expm1-form accuracy
    # fix over XLA's CPU jnp.sinh (up to ~17-496 ulps off for |x| >= 16).
    u_max = 2.0 * safe_sinh(0.5 * sqrt_c * R) ** 2
    u_S = jax.random.uniform(key, shape=shape, dtype=dtype, minval=0.0, maxval=u_max)
    # r = acosh(1 + u)/√c as 2·asinh(√(u/2))/√c: 1 + u rounds in float32, and acosh's domain clamp at
    # 1 + 10·eps turned every radius below ≈1.5e-3/√c into exactly that — at √c·R = 1e-3 all samples
    # landed at 1.54·R. safe_sqrt gives a u_S == 0 draw r = 0 with a zero (not infinite) derivative.
    r_S = 2.0 * safe_asinh(safe_sqrt(0.5 * u_S)) / sqrt_c
    return r_S


def _sample_radial_rejection(
    key: PRNGKeyArray,
    c: float,
    n: int,
    R: float,
    shape: tuple[int, ...],
    dtype,
) -> Float[Array, "..."]:
    """Rejection sampling for radial component when n ≥ 3.

    Proposal: u ~ Uniform[0, u_max] where u = cosh(√c·r) - 1.
    Acceptance: (u·(u+2) / (u_max·(u_max+2)))^{(n-2)/2}.

    Uses jax.lax.while_loop for JIT compatibility. Where u_max is not a normal float or u_max·(u_max+2)
    overflows, the loop could never accept a draw; there the radius comes from the flat limit or the
    exponential tail of p(r), both exact at the working precision. The loop itself is exact only above
    the range where its draws flush to 0: at √c·R = 1e-18 (float32, n = 3) every radius below 0.153·R
    comes out as exactly 0, 2564 of 400000 draws where the law puts 1442.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=dtype))  # cast first, as in `_sample_radial_n2`
    # Half-angle form, as in `_sample_radial_n2`. The literal cosh(√c·R) - 1 rounded to 0 in float32
    # below √c·R ≈ 3.5e-4, where the acceptance ratio below became 0/0 = NaN and this loop never ended.
    u_max = 2.0 * safe_sinh(0.5 * sqrt_c * R) ** 2
    # Maximum of u*(u+2) over [0, u_max] is at u = u_max
    ref_val = u_max * (u_max + 2.0)
    exponent = (n - 2) / 2.0
    # The loop accepts nothing outside this range, and it has no other exit. Below √c·R = 2.2e-19 (float32;
    # 3.0e-154 in float64) u_max flushes to 0 on XLA:CPU and every acceptance ratio is 0/0; from √c·R = 45.05
    # (355.6) ref_val overflows, and from 89.42 (710.5) u_max itself, so every ratio is 0 or NaN. `timeout 60`
    # killed all three (logs/2026-09-29_cancellation-free/samplerhang/). A NaN c or R lands outside too and
    # comes out as NaN radii.
    finfo = jnp.finfo(dtype)
    flat = u_max < finfo.tiny
    loop_range = (u_max >= finfo.tiny) & (ref_val <= finfo.max)

    # Flatten shape for the while_loop, then reshape at the end
    total = 1
    for s in shape:
        total *= s

    def body_fn(state):
        accepted_T, samples_T, loop_key = state
        k1, k2, loop_key = jax.random.split(loop_key, 3)
        u_T = jax.random.uniform(k1, shape=(total,), dtype=dtype, minval=0.0, maxval=u_max)
        alpha_T = jax.random.uniform(k2, shape=(total,), dtype=dtype)
        accept_prob_T = ((u_T * (u_T + 2.0)) / ref_val) ** exponent
        accept_mask_T = alpha_T < accept_prob_T
        # Fill in not-yet-accepted positions
        new_mask_T = accept_mask_T & ~accepted_T
        samples_T = jnp.where(new_mask_T, u_T, samples_T)
        accepted_T = accepted_T | accept_mask_T
        return accepted_T, samples_T, loop_key

    def cond_fn(state):
        accepted_T, _, _ = state
        return ~jnp.all(accepted_T)

    init_state = (
        # Outside the loop's range every position starts accepted, so the body never runs (per lane under vmap).
        jnp.full(total, ~loop_range),
        jnp.zeros(total, dtype=dtype),
        key,
    )
    _, u_accepted_T, _ = jax.lax.while_loop(cond_fn, body_fn, init_state)
    u_accepted_T = jnp.asarray(u_accepted_T, dtype=dtype)  # narrow type for pyright

    # acosh(1 + u) = 2·asinh(√(u/2)), exact where 1 + u rounds (see `_sample_radial_n2`).
    r_loop_T = 2.0 * safe_asinh(safe_sqrt(0.5 * u_accepted_T)) / sqrt_c

    # Outside the loop's range p(r) has a closed form, inverted from y = -log V, V ~ U(0, 1]. The loop and
    # these forms never both feed one output, so they can share `key`.
    #   flat limit, u_max < tiny: sinh(√c·r) = √c·r·(1 + (√c·r)²/6 + ...) with (√c·R)²/6 < 8e-39 (float32),
    #     so p(r) ∝ r^{n-1} and r = R·V^{1/n}.
    #   exponential tail, ref_val overflows: sinh^{n-1}(√c·r) = (e^{√c·r}/2)^{n-1}·(1 - e^{-2√c·r})^{n-1}, and
    #     dropping the last factor moves the law by a total variation of at most (1 + (n-1)²·√c·R)·e^{-2√c·R}
    #     (1.3e-37 for n = 3 at √c·R = 45.05), so r = R - y/((n-1)·√c).
    y_T = jax.random.exponential(key, shape=(total,), dtype=dtype)
    R_arr = jnp.asarray(R, dtype=dtype)
    r_flat_T = R_arr * jnp.exp(-y_T / n)
    r_tail_T = R_arr - y_T / ((n - 1) * sqrt_c)
    r_T = jnp.where(loop_range, r_loop_T, jnp.where(flat, r_flat_T, r_tail_T))
    return r_T.reshape(shape)


def _sample_radial(
    key: PRNGKeyArray,
    c: float,
    n: int,
    R: float,
    shape: tuple[int, ...],
    dtype,
) -> Float[Array, "..."]:
    """Sample geodesic radii from p(r) ∝ sinh^{n-1}(√c·r) on [0, R]."""
    if n == 1:
        # sinh⁰ = 1: the radius is uniform on [0, R]. The rejection sampler's exponent (n-2)/2 = -1/2
        # accepted every proposal and made u = cosh(√c·r) - 1 uniform instead (mean radius 2.23 at
        # R = 3, not 1.5), and its exponential tail divided by n - 1 = 0 (radii -inf in float32 at R = 50).
        return jnp.asarray(R, dtype=dtype) * jax.random.uniform(key, shape=shape, dtype=dtype)
    if n == 2:
        return _sample_radial_n2(key, c, R, shape, dtype)
    else:
        return _sample_radial_rejection(key, c, n, R, shape, dtype)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def sample(
    key: PRNGKeyArray,
    n: int,
    c: float,
    R: float,
    sample_shape: tuple[int, ...] = (),
    center: Float[Array, "n"] | None = None,
    dtype=None,
    manifold_module: Manifold | None = None,
) -> Float[Array, "... n"]:
    """Sample uniformly from a geodesic ball in the Poincaré model.

    Draws points that are Riemannian-uniform within B(center, R).

    Algorithm:
        1. Sample direction u ~ Uniform(S^{n-1})
        2. Sample geodesic radius r ~ p(r) ∝ sinh^{n-1}(√c·r) on [0, R]
        3. Form tangent vector t = (r/2)·u  (the /2 accounts for λ(0)=2)
        4. Map to ball: x₀ = expmap_0(t, c)
        5. Move to center: x = center ⊕ x₀  (Möbius addition)

    Args:
        key: JAX PRNG key.
        n: Dimension of the Poincaré ball.
        c: Positive curvature parameter.
        R: Geodesic radius of the ball (non-negative; a concrete negative ``R`` raises ``ValueError``).
        sample_shape: Batch shape of samples. Default: () → single sample.
        center: Center of the geodesic ball, shape (n,). Default: origin.
        dtype: Output dtype. Default: inferred, in order of preference, from ``center``,
            then ``manifold_module``, then JAX's default float dtype.
        manifold_module: Optional Manifold instance. Default: Poincare(dtype).

    Returns:
        Samples on the Poincaré ball, shape ``sample_shape + (n,)``.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from hyperbolix.distributions import uniform_poincare
        >>>
        >>> key = jax.random.PRNGKey(0)
        >>> x = uniform_poincare.sample(key, n=2, c=1.0, R=1.0, sample_shape=(100,))
        >>> x.shape
        (100, 2)
    """
    # Resolve the working dtype the same way the wrapped-normal siblings do: an explicit
    # ``dtype`` wins, otherwise it is inferred from the caller's own array (``center`` here,
    # ``mu`` there). Only when the caller supplies neither does a default apply — the manifold's
    # dtype if one was passed, else JAX's default float dtype. Hardcoding float64 here silently
    # upcast float32 pipelines and warned whenever ``jax_enable_x64`` was off.
    _check_radius(R)
    if dtype is not None:
        dtype = jnp.dtype(dtype)
    elif center is not None:
        dtype = jnp.dtype(center.dtype)
    elif manifold_module is not None:
        dtype = jnp.dtype(manifold_module.dtype)
    else:
        dtype = _default_float_dtype()

    if manifold_module is not None:
        manifold = manifold_module
    else:
        from ..manifolds.poincare import Poincare

        manifold = Poincare(dtype=dtype)

    k1, k2 = jax.random.split(key)

    # 1. Direction on S^{n-1}
    directions_SD = _sample_uniform_direction(k1, n, sample_shape, dtype)

    # 2. Geodesic radii
    radii_S = _sample_radial(k2, c, n, R, sample_shape, dtype)

    # 3. Tangent vectors: t = (r/2) · u
    # The /2 compensates for expmap_0 mapping ||v|| → geodesic distance 2·||v||
    tangents_SD = (radii_S[..., None] / 2.0) * directions_SD  # (*S, 1) * (*S, D)

    # 4-5. Map to ball and translate to center
    def _map_single(t_D):
        x0_D = manifold.expmap_0(t_D, c)
        if center is not None:
            return manifold.addition(center, x0_D, c)
        return x0_D

    # vmap over all sample dimensions. With an empty ``sample_shape`` the loop leaves
    # ``mapped_fn is _map_single``, so the single-sample case needs no branch of its own.
    mapped_fn = _map_single
    for _ in sample_shape:
        mapped_fn = jax.vmap(mapped_fn)

    return mapped_fn(tangents_SD)


def log_prob(
    x: Float[Array, "... n"],
    c: float,
    R: float,
    center: Float[Array, "n"] | None = None,
    manifold_module: Manifold | None = None,
) -> Float[Array, "..."]:
    """Log-probability of the Riemannian-uniform distribution on B(center, R).

    Returns -log Vol(B^n_c(R)) for points inside the geodesic ball, -∞ outside.

    Args:
        x: Point(s) on the Poincaré ball, shape (..., n).
        c: Positive curvature parameter.
        R: Geodesic radius of the ball (non-negative; a concrete negative ``R`` raises ``ValueError``).
        center: Center of the geodesic ball, shape (n,). Default: origin.
        manifold_module: Optional Manifold instance. Default: Poincare(x.dtype).

    Returns:
        Log-probability, shape (...), in the manifold's dtype (``x``'s dtype without ``manifold_module``).
    """
    _check_radius(R)
    if manifold_module is not None:
        manifold = manifold_module
    else:
        from ..manifolds.poincare import Poincare

        manifold = Poincare(dtype=x.dtype)
    # The manifold's dtype decides (x's dtype by default): cast the points and the center at the boundary.
    dtype = manifold.dtype
    x = manifold._cast(x)
    if center is not None:
        center = manifold._cast(center)

    n = x.shape[-1]
    leading_shape = x.shape[:-1]

    def _dist_single(x_D):
        if center is not None:
            return manifold.dist(x_D, center, c)
        return manifold.dist_0(x_D, c)

    # ``manifold.dist``/``dist_0`` are single-point ops, so one vmap covers exactly one leading
    # axis. Flattening every leading axis into a single one (and restoring the shape afterwards)
    # is what makes the documented ``(..., n) -> (...)`` contract hold for ndim > 2 as well; the
    # old two-branch form raised a dot_general shape error there.
    x_flat_TD = x.reshape(-1, n)
    d_flat_T = jax.vmap(_dist_single)(x_flat_TD)
    d_S = d_flat_T.reshape(leading_shape)

    # Quadrature at the manifold's precision: a float64 log-volume would upcast the whole result and
    # hand a float32 caller a float64 array. In log space, because the volume itself overflows
    # float32 (n = 11, R = 10) long before its log does.
    log_vol = _log_volume(c, n, R, dtype=dtype)

    # -log(vol) inside ball, -inf outside
    inside_S = d_S <= R
    return jnp.where(inside_S, -log_vol, jnp.asarray(-jnp.inf, dtype=dtype))
