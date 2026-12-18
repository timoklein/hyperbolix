"""Fréchet (Karcher) mean on Riemannian manifolds by fixed-point iteration.

Dimension key: N number of points; R representation dim (ambient d+1 for Hyperboloid, spatial d
for the other models).
"""

from typing import cast

import jax
import jax.lax as lax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..manifolds import Hyperboloid, Manifold, Poincare, ProductManifold
from ..manifolds.protocol import ScalarCurvature
from ..nn.hyperboloid_core import hyperboloid_midpoint
from ..utils.math_utils import tanh

# Below this scaled distance a·coth(a) is evaluated as 1 + a²/3 (dropped term a⁴/45 ≈ 2e-14).
_ACOTH_SERIES_SEAM = 1e-3


def frechet_mean(
    x_NR: Float[Array, "N R"],
    manifold: Manifold,
    c: ScalarCurvature,
    *,
    step_size: float = 1.0,
    tol: float | None = None,
    max_iters: int = 100,
    init_D: Float[Array, "R"] | None = None,
) -> Float[Array, "R"]:
    """Uniformly weighted Fréchet mean of ``x_NR`` by Karcher iteration.

    Minimizes ``Σ_i d(μ, x_i)²``. Each iteration averages the log-map tangents at the current
    estimate and steps along the exponential map::

        a_i = √c · ‖logmap(x_i, μ)‖_μ                 # scaled distance to each point
        η   = step_size / mean_i(a_i · coth(a_i))     # curvature-aware step (a·coth(a) = 1 at a = 0)
        v   = η · mean_i logmap(x_i, μ)               # tangent at μ
        μ   ← expmap(v, μ)
        δ   = ‖v‖_μ

    until ``δ ≤ tol`` or ``max_iters``. The Hessian of ``½d(·, x_i)²`` has eigenvalues between 1 and
    ``a_i·coth(a_i)``, so the plain Karcher step ``η = 1`` overshoots once the batch spreads past
    ``√c·d ≈ 2``; dividing by the mean ``a_i·coth(a_i)`` prevents that and reduces to
    ``η = step_size`` for a tight batch or ``c = 0``. A negative ``c`` counts as 0 in ``a_i``. On a
    ``ProductManifold`` each factor runs its own iteration (initial estimate, ``c``, step and stopping
    test), since ``½d²`` is a sum over factors. The loop is a ``while_loop`` and cannot be
    differentiated in reverse mode.

    The initial estimate is the uniform Lorentz centroid (``hyperboloid_midpoint``) on the
    hyperboloid, the Euclidean mean on the Poincaré ball, and the first point on every other
    manifold. The function is not jitted because ``manifold`` is unhashable; compile a closure,
    ``jax.jit(functools.partial(frechet_mean, manifold=H, c=1.0))``. The update norm stops shrinking at a level
    set by the dtype, the radius of the mean and the spread of the points; a ``tol`` below it runs the loop to
    ``max_iters`` with the estimate already converged.

    Parameters
    ----------
    x_NR : Array
        Points on the manifold, shape ``(N, R)``.
    manifold : Manifold
        Any manifold satisfying the ``Manifold`` protocol.
    c : ScalarCurvature
        Curvature: a positive scalar, or the per-factor sequence for a ``ProductManifold``.
    step_size : float, optional
        Multiplier on the curvature-aware step ``η`` (default: 1.0).
    tol : float or None, optional
        Tolerance on the Riemannian norm of the update. ``None`` (default) is ``1e-8`` in float64; in any other
        dtype it stops once the scaled update ``√c·δ`` is at most ``16·eps`` (``δ`` itself for ``c ≤ 0``). In float32
        that takes a median of 5 iterations, and the result is within a few eps of the converged one; for a wide
        spread far from the origin the update never gets there and the loop runs to ``max_iters``.
    max_iters : int, optional
        Maximum number of iterations (default: 100).
    init_D : Array or None, optional
        Initial estimate, shape ``(R,)``; on a ``ProductManifold`` it is split per factor.

    Returns
    -------
    Array
        The Fréchet mean, shape ``(R,)``.

    References
    ----------
    Karcher, H. "Riemannian center of mass and mollifier smoothing." Comm. Pure Appl. Math. 1977.
    """
    x_NR = manifold._cast(x_NR)
    dtype = manifold.dtype
    num_points = x_NR.shape[0]

    if isinstance(manifold, ProductManifold):
        # The mean of a product is the tuple of the factor means: one iteration per factor, each with its own c.
        cs = manifold._validate_c(c)
        x_parts = jax.vmap(manifold.split)(x_NR)  # one (N, R_f) block per factor
        init_parts = (None,) * manifold.n_factors if init_D is None else manifold.split(manifold._cast(init_D))
        factor_means = [
            # A factor is a ManifoldBase, which pyright does not match to the Manifold protocol structurally.
            frechet_mean(x_f, cast(Manifold, factor), c_f, step_size=step_size, tol=tol, max_iters=max_iters, init_D=init_f)
            for factor, x_f, c_f, init_f in zip(manifold.factors, x_parts, cs, init_parts, strict=True)
        ]
        return manifold.combine(*factor_means)

    # Initial estimate, dispatched on the manifold type.
    if init_D is not None:
        mean_R = jnp.asarray(init_D, dtype=dtype)
    elif isinstance(manifold, Hyperboloid):
        weights_1N = jnp.full((1, num_points), 1.0 / num_points, dtype=dtype)
        mean_R = hyperboloid_midpoint(x_NR, weights_1N, c)[0]
    elif isinstance(manifold, Poincare):
        # The ball is convex, so the Euclidean mean of points inside it stays inside it.
        mean_R = jnp.mean(x_NR, axis=0)
    else:
        mean_R = x_NR[0]

    logmap_batched = jax.vmap(manifold.logmap, in_axes=(0, None, None))  # log_μ(x_i) for all i
    norm_batched = jax.vmap(manifold.tangent_norm, in_axes=(0, None, None))  # d(x_i, μ) for all i
    # A negative (spherical) c counts as 0, which gives the plain step η = step_size.
    c_max = jnp.max(jnp.maximum(jnp.asarray(c, dtype=dtype), 0.0))
    sqrt_c = jnp.sqrt(c_max)
    # A product passed `tol` on unresolved, so each factor resolves it for its own dtype. Below float64 the default
    # compares the scaled update √c·δ, whose float32 floor does not depend on c, with a few eps.
    if tol is None and jnp.dtype(dtype) != jnp.float64:
        stop_tol = 16 * float(jnp.finfo(dtype).eps)
        delta_scale = jnp.where(c_max > 0, sqrt_c, jnp.ones_like(sqrt_c))
    else:
        stop_tol = 1e-8 if tol is None else tol
        delta_scale = jnp.ones_like(sqrt_c)

    def cond_fn(carry: tuple[Array, Array, Array]) -> Array:
        _, delta, it = carry
        return (delta * delta_scale > stop_tol) & (it < max_iters)

    def body_fn(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        mean, _, it = carry
        logs_NR = logmap_batched(x_NR, mean, c)  # (N, R) tangents at mean
        a_N = sqrt_c * norm_batched(logs_NR, mean, c)  # (N,) scaled distances √c·d(x_i, μ)
        # a·coth(a), with its series 1 + a²/3 below the seam (exactly 1 at a = 0, no 0/0).
        small_N = a_N < _ACOTH_SERIES_SEAM
        a_safe_N = jnp.where(small_N, 1.0, a_N)
        acoth_N = jnp.where(small_N, 1.0 + a_N**2 / 3.0, a_safe_N / tanh(a_safe_N))
        eta = step_size / jnp.mean(acoth_N)  # ≤ step_size: a·coth(a) ≥ 1
        v_R = eta * jnp.mean(logs_NR, axis=0)  # (R,) averaged tangent
        new_mean = manifold.expmap(v_R, mean, c)  # every manifold's expmap already lands on the manifold
        new_delta = manifold.tangent_norm(v_R, mean, c)
        return new_mean, new_delta, it + 1

    delta0 = jnp.asarray(jnp.inf, dtype=dtype)  # force at least one iteration
    it0 = jnp.asarray(0, dtype=jnp.int32)
    mean_R, _, _ = lax.while_loop(cond_fn, body_fn, (mean_R, delta0, it0))
    return mean_R
