"""Riemannian-uniform distribution on a geodesic ball ``B(center, R)`` of the Poincaré ball.

Dimension key: S sample axes, D dimension ``n``, Q quadrature points (64), T flattened points.
"""

import operator

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from hyperbolix.utils.math_utils import asinh as safe_asinh
from hyperbolix.utils.math_utils import safe_sqrt
from hyperbolix.utils.math_utils import sinh as safe_sinh

# ---------------------------------------------------------------------------
# 64-point Gauss-Legendre nodes and weights on [-1, 1], from numpy.polynomial.legendre.leggauss(64).
# Python tuples, not a float64 jnp.array, which would warn on import without x64 and pin `volume`'s
# dtype; `volume` materializes them in its own working dtype.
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
    """JAX's default float dtype: float64 under ``jax_enable_x64``, else float32.

    The fallback when neither ``dtype`` nor ``center`` gives the caller's precision.
    """
    return jnp.dtype(jnp.result_type(float))


def _check_dim(n) -> None:
    """Raise ``ValueError`` unless ``n`` is a positive integer (a ``bool`` is not one).

    Anything ``operator.index`` takes is an integer, 0-d integer arrays included.
    """
    try:
        value = operator.index(n)
    except TypeError:
        value = None
    if isinstance(n, bool) or value is None or value < 1:
        raise ValueError(f"dim must be a positive integer, got {n!r}")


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
def volume(c: float, *, dim: int, radius: float, dtype=None) -> Float[Array, ""]:
    """Riemannian volume of a geodesic ball of radius ``R`` in ``n``-dimensional hyperbolic space.

    ``Vol = ω_{n-1}/c^{(n-1)/2} · ∫₀ᴿ sinh^{n-1}(√c·r) dr``, with ``ω_{n-1}`` the surface area of
    the unit ``(n-1)``-sphere, computed as the exponential of a 64-point Gauss-Legendre quadrature in
    log space. The log space keeps factors such as ``Γ(n/2)`` from overflowing where the volume
    itself is representable; it costs a relative error of ``eps·|log Vol|``, about 6e-8 per unit of
    log-volume in float32.

    Parameters
    ----------
    c : float
        Curvature, positive.
    dim : int
        Dimension ``n`` of the Poincaré ball, a positive integer; anything else raises ``ValueError``.
    radius : float
        Geodesic radius ``R``, non-negative; a concrete negative value raises ``ValueError``.
    dtype : dtype or None, optional
        Working and output dtype (default: JAX's default float dtype).

    Returns
    -------
    Array
        The volume, a scalar of dtype ``dtype``.
    """
    _check_dim(dim)
    # A Python int: a NumPy-integer dim made `(n - 1) * log_sinh` float64 under x64.
    n, R = operator.index(dim), radius
    _check_radius(R)
    working_dtype = jnp.dtype(dtype) if dtype is not None else _default_float_dtype()
    return jnp.exp(_log_volume(c, n, R, working_dtype))


def _log_volume(c: float, n: int, R: float, dtype) -> Float[Array, ""]:
    """``log(volume(c, n, R))`` in log space, finite where the volume overflows.

    A 64-point Gauss-Legendre rule, summed with ``logsumexp`` over ``log(w_q) + log f(node_q)``.
    ``log(sinh(x))`` is formed as ``x + log(-expm1(-2x)) - log 2``, which neither overflows for large
    ``x`` nor cancels for small ``x``.

    Where the integrand ``sinh^{n-1}(√c·r)`` is a spike at ``r = R`` (large ``k·R`` with
    ``k = (n-1)·√c``), the plain rule on ``[0, R]`` misses it, also at small radius in high dimension,
    where ``sinh^{n-1}`` is a polynomial of degree ``n - 1`` past the rule's exact degree 127. There the
    rule runs on the shifted variable ``r = R - u/k``::

        ∫₀ᴿ sinh^{n-1}(√c·r) dr = e^{kR}/(2^{n-1}·k) · ∫₀^{kR} e^{-u}·(1 - e^{-2x(u)})^{n-1} du,

    with ``x = √c·r``. The new integrand's log-slope is at most ``-coth(√c·R)``, so it has fallen below
    ``e^{-40}`` by ``u_cap = 40·tanh(√c·R)``, and the rule runs on ``[0, u_cap]``; the shift is taken
    where ``kR > u_cap``.

    Args:
        c: Curvature, positive.
        n: Dimension of the Poincaré ball.
        R: Geodesic radius.
        dtype: Working and output dtype.

    Returns:
        The log-volume, a scalar of dtype ``dtype``.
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
    # jax.random.normal never returns an exact zero row, so the plain norm needs no zero branch.
    return z_SD / jnp.sqrt(jnp.sum(z_SD * z_SD, axis=-1, keepdims=True))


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
    """Closed-form radii for ``n = 2``, where ``u = cosh(√c·r) - 1`` is uniform on ``[0, u_max]``.

    Past ``√c·R ≈ 45.05`` (float32; 355.6 in float64) every radius is NaN, as for every ``n``
    (``_past_exact_range``). Below ``√c·R ≈ 2.2e-19`` (float64: ``3.0e-154``) ``u_max`` flushes
    to 0 on XLA:CPU and every radius is exactly 0; near that limit part of the draws flush too.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=dtype))
    # u_max = cosh(√c·R) - 1 in the half-angle form 2·sinh²(√c·R/2): the literal difference rounds to 0 in
    # float32 below √c·R ≈ 3.5e-4.
    u_max = 2.0 * safe_sinh(0.5 * sqrt_c * R) ** 2
    u_S = jax.random.uniform(key, shape=shape, dtype=dtype, minval=0.0, maxval=u_max)
    # r = acosh(1 + u)/√c as 2·asinh(√(u/2))/√c: 1 + u rounds in float32, and acosh's clamp at 1 + 10·eps
    # would lift every radius below ≈1.5e-3/√c to that value. safe_sqrt gives u = 0 a zero derivative.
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
    """Rejection sampling of the radius for ``n ≥ 3``.

    Proposal ``u ~ U[0, u_max]`` with ``u = cosh(√c·r) - 1``; acceptance
    ``(u·(u+2) / (u_max·(u_max+2)))^{(n-2)/2}``, in a ``jax.lax.while_loop`` so that it compiles.
    Where ``u_max`` is not a normal float or ``u_max·(u_max+2)`` overflows, the loop could never
    accept a draw. Below the range the radius comes from the flat limit of ``p(r)``, exact at the
    working precision; past it (and for a NaN ``c`` or ``R``) it is NaN. The loop itself is exact only
    above the range where its draws flush to 0: at ``√c·R = 1e-18`` (float32, ``n = 3``) every radius
    below ``0.153·R`` comes out as exactly 0.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=dtype))  # cast first, as in `_sample_radial_n2`
    # Half-angle form, as in `_sample_radial_n2`: the literal cosh(√c·R) - 1 rounds to 0 in float32 below
    # √c·R ≈ 3.5e-4, where the acceptance ratio is 0/0 = NaN and the loop never ends.
    u_max = 2.0 * safe_sinh(0.5 * sqrt_c * R) ** 2
    # Maximum of u*(u+2) over [0, u_max] is at u = u_max
    ref_val = u_max * (u_max + 2.0)
    exponent = (n - 2) / 2.0
    # The loop accepts nothing outside this range and has no other exit, so it would hang. Below
    # √c·R = 2.2e-19 (float32; 3.0e-154 in float64) u_max flushes to 0 on XLA:CPU and every ratio is 0/0;
    # from √c·R = 45.05 (355.6) ref_val overflows. A NaN c or R lands outside too and gives NaN radii.
    finfo = jnp.finfo(dtype)
    flat = u_max < finfo.tiny
    loop_range = (u_max >= finfo.tiny) & (ref_val <= finfo.max)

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

    # Below the loop's range p(r) has a closed form, inverted from y = -log V, V ~ U(0, 1]. The loop and
    # this form never both feed one output, so they can share `key`.
    #   flat limit, u_max < tiny: sinh(√c·r) = √c·r·(1 + (√c·r)²/6 + ...) with (√c·R)²/6 < 8e-39 (float32),
    #     so p(r) ∝ r^{n-1} and r = R·V^{1/n}.
    # Past the range (√c·R ≥ 45.05 in float32) the radius is NaN, the same loud result as for n = 1 and 2.
    y_T = jax.random.exponential(key, shape=(total,), dtype=dtype)
    r_flat_T = jnp.asarray(R, dtype=dtype) * jnp.exp(-y_T / n)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    r_T = jnp.where(loop_range, r_loop_T, jnp.where(flat, r_flat_T, nan))
    return r_T.reshape(shape)


def _past_exact_range(c: float, R: float, dtype) -> Array:
    """Whether ``u_max·(u_max + 2)`` overflows, with ``u_max = cosh(√c·R) - 1``: ``√c·R ≥ 45.05`` in float32.

    The rejection sampler stops working there, and the Poincaré chart cannot hold the points anyway
    (``expmap_0`` would cap every one of them), so every ``n`` returns NaN radii instead.
    """
    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=dtype))
    u_max = 2.0 * safe_sinh(0.5 * sqrt_c * R) ** 2
    return u_max * (u_max + 2.0) > jnp.finfo(dtype).max


def _sample_radial(
    key: PRNGKeyArray,
    c: float,
    n: int,
    R: float,
    shape: tuple[int, ...],
    dtype,
) -> Float[Array, "..."]:
    """Sample geodesic radii from p(r) ∝ sinh^{n-1}(√c·r) on [0, R]; NaN past ``√c·R ≈ 45`` for every ``n``."""
    if n >= 3:
        return _sample_radial_rejection(key, c, n, R, shape, dtype)
    if n == 1:
        # sinh⁰ = 1: the radius is uniform on [0, R]. The rejection sampler would be wrong here (its
        # exponent (n-2)/2 is negative).
        r_S = jnp.asarray(R, dtype=dtype) * jax.random.uniform(key, shape=shape, dtype=dtype)
    else:
        r_S = _sample_radial_n2(key, c, R, shape, dtype)
    return jnp.where(_past_exact_range(c, R, dtype), jnp.asarray(jnp.nan, dtype=dtype), r_S)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def sample(
    key: PRNGKeyArray,
    c: float,
    *,
    dim: int,
    radius: float,
    sample_shape: tuple[int, ...] = (),
    center: Float[Array, "n"] | None = None,
    dtype=None,
) -> Float[Array, "... n"]:
    """Sample uniformly, with respect to the Riemannian volume, from a geodesic ball of the Poincaré ball.

    Draws a direction ``u`` uniform on ``S^{n-1}`` and a radius ``r ~ p(r) ∝ sinh^{n-1}(√c·r)`` on
    ``[0, R]``, maps the tangent vector ``(r/2)·u`` to the ball with ``expmap_0`` (the ``/2``
    accounts for ``λ(0) = 2``), and moves it to ``center`` by Möbius addition. Every point is NaN, for
    every ``n``, once ``√c·R`` reaches 45.05 (float32) or 355.6 (float64).

    Parameters
    ----------
    key : PRNGKeyArray
        Random key.
    c : float
        Curvature, positive.
    dim : int
        Dimension ``n`` of the Poincaré ball, a positive integer; anything else raises ``ValueError``.
    radius : float
        Geodesic radius ``R``, non-negative; a concrete negative value raises ``ValueError``.
    sample_shape : tuple of int, optional
        Shape of the samples (default: ``()``, a single sample).
    center : Array or None, optional
        Center of the ball, shape ``(n,)`` (default: the origin).
    dtype : dtype or None, optional
        Output dtype (default: the dtype of ``center``, else JAX's default float dtype).

    Returns
    -------
    Array
        Samples on the Poincaré ball, shape ``sample_shape + (n,)``.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from hyperbolix.distributions import uniform_poincare
    >>>
    >>> key = jax.random.PRNGKey(0)
    >>> x = uniform_poincare.sample(key, 1.0, dim=2, radius=1.0, sample_shape=(100,))
    >>> x.shape
    (100, 2)
    """
    # An explicit dtype wins, then the dtype of center, then JAX's default float dtype.
    n, R = dim, radius
    _check_dim(n)
    _check_radius(R)
    if dtype is not None:
        dtype = jnp.dtype(dtype)
    elif center is not None:
        dtype = jnp.dtype(center.dtype)
    else:
        dtype = _default_float_dtype()

    from ..manifolds.poincare import Poincare

    manifold = Poincare(dtype=dtype)

    k1, k2 = jax.random.split(key)

    directions_SD = _sample_uniform_direction(k1, n, sample_shape, dtype)

    radii_S = _sample_radial(k2, c, n, R, sample_shape, dtype)

    # t = (r/2)·u: expmap_0 maps ||v|| to geodesic distance 2·||v||.
    tangents_SD = (radii_S[..., None] / 2.0) * directions_SD  # (*S, 1) * (*S, D)

    def _map_single(t_D):
        x0_D = manifold.expmap_0(t_D, c)
        if center is not None:
            return manifold.addition(center, x0_D, c)
        return x0_D

    # One vmap per sample axis; an empty sample_shape leaves _map_single as is.
    mapped_fn = _map_single
    for _ in sample_shape:
        mapped_fn = jax.vmap(mapped_fn)

    return mapped_fn(tangents_SD)


def log_prob(
    x: Float[Array, "... n"],
    c: float,
    *,
    radius: float,
    center: Float[Array, "n"] | None = None,
) -> Float[Array, "..."]:
    """Log-density of the Riemannian-uniform distribution on ``B(center, R)``.

    ``-log Vol(B)`` for points inside the geodesic ball, ``-inf`` outside.

    Parameters
    ----------
    x : Array
        Points on the Poincaré ball, shape ``(..., n)`` with ``n >= 1``; a width of 0 raises ``ValueError``.
    c : float
        Curvature, positive.
    radius : float
        Geodesic radius ``R``, non-negative; a concrete negative value raises ``ValueError``.
    center : Array or None, optional
        Center of the ball, shape ``(n,)`` (default: the origin).

    Returns
    -------
    Array
        Log-density, shape ``(...)``, in the dtype of ``x``.
    """
    R = radius
    _check_radius(R)
    from ..manifolds.poincare import Poincare

    manifold = Poincare(dtype=x.dtype)
    # x's dtype decides: cast the center at the boundary.
    dtype = manifold.dtype
    x = manifold._cast(x)
    if center is not None:
        center = manifold._cast(center)

    n = x.shape[-1]
    _check_dim(n)
    leading_shape = x.shape[:-1]

    def _dist_single(x_D):
        if center is not None:
            return manifold.dist(x_D, center, c)
        return manifold.dist_0(x_D, c)

    # dist/dist_0 take single points: flatten every leading axis into one, vmap, and restore the shape.
    x_flat_TD = x.reshape(-1, n)
    d_flat_T = jax.vmap(_dist_single)(x_flat_TD)
    d_S = d_flat_T.reshape(leading_shape)

    # In the manifold's dtype, so a float32 caller gets float32; in log space, because the volume itself
    # overflows float32 (n = 11, R = 10) long before its log does.
    log_vol = _log_volume(c, n, R, dtype=dtype)

    inside_S = d_S <= R
    return jnp.where(inside_S, -log_vol, jnp.asarray(-jnp.inf, dtype=dtype))
