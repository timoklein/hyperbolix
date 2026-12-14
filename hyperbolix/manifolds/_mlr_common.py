"""The chart-independent core of the hyperplane heads' ``score_form="combined"``.

Every hyperplane head (hyperboloid FHCNN, Proper Velocity, FGG, Poincaré++) scores a point against a
hyperplane with unit normal ``ẑ`` and scaled offset ``rho`` through ``asinh(A)``, with

    A ∝ cosh(rho)·q - sinh(rho)·S₀,

where ``q`` is the point's radial size along ``ẑ`` and ``S₀`` its radial size (on the hyperboloid
``q = ⟨x_s, ẑ⟩``, ``S₀ = x₀``). Near the hyperplane ``A`` is O(1) while both products are about
``e^{a+|rho|}/4`` (``a`` the point's scaled radius), so this direct form loses ``eps·e^{a+|rho|}/4``.
With ``cosh(rho) = e^{-|rho|} + sinh|rho|`` and ``s = sign(rho)`` (``+1`` at 0) the same number is

    A ∝ e^{-|rho|}·q - sinh(rho)·w,        w = S₀ - s·q.

``w`` is the Busemann argument of the point towards the ideal point ``s·ẑ``. Its chord form
``w = gap + (radial/2)·‖x̂ - s·ẑ‖²`` is a sum of two non-negative terms and does not cancel; here
``x̂`` is the point's direction, ``radial`` its radial size along ``x̂``, and ``gap = S₀ - radial``,
which each chart forms without a subtraction. Each head is an adapter that supplies these
quantities in its own units (they enter linearly) and applies its own scale to the result; the
functions here carry no chart and no curvature.

Dimension key:
    B: batch    P: hyperplanes (out_dim)    D: dim of the direction vectors
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

_MLR_SCORE_FORMS = ("direct", "combined")


def _check_mlr_score_form(score_form: str) -> None:
    """Reject an unknown ``score_form``. See :meth:`~hyperbolix.manifolds.Hyperboloid.compute_mlr`."""
    if score_form not in _MLR_SCORE_FORMS:
        raise ValueError(f"score_form must be one of {_MLR_SCORE_FORMS}, got {score_form!r}")


def _offset_sign(rho: Float[Array, "..."]) -> Float[Array, "..."]:
    """``s = sign(rho)`` with ``s = +1`` at ``rho = 0``; constant, so it carries no derivative.

    ``|rho|`` is then formed as ``s·rho``, never with ``abs``: ``abs`` has derivative 0 at 0, which
    would drop the ``-s·q`` that cancels the ``s·q`` inside ``w`` in ``∂A/∂rho``.
    """
    return jnp.where(rho < 0, -jnp.ones_like(rho), jnp.ones_like(rho))


def _mlr_busemann_w_chord(
    near_B1: Array,
    sum_B1: Float[Array, "batch 1"],
    gap_B1: Float[Array, "batch 1"],
    radial_B1: Float[Array, "batch 1"],
    q_BP: Float[Array, "batch out_dim"],
    sign_1P: Float[Array, "1 out_dim"],
    x_hat_BD: Float[Array, "batch dim"],
    zh_1PD: Float[Array, "1 out_dim dim"],
    deficit_1P: Float[Array, "1 out_dim"],
) -> Float[Array, "batch out_dim"]:
    """``w = S₀ - s·q`` for every point-hyperplane pair, without the subtraction on far rows.

    Far rows (``near_B1`` False) take ``gap + (radial/2)·(‖x̂ - s·ẑ‖² + deficit)``, with the chord
    ``‖x̂ - s·ẑ‖²`` summed from the per-pair difference, a (B, P, D) array. Do not expand it to
    ``2 - 2s⟨x̂, ẑ⟩``, which cancels. Near rows take ``sum - s·q`` as written, which loses nothing
    near the origin. The two agree when ``sum = gap + radial``, ``q = radial·⟨x̂, ẑ⟩`` and
    ``‖ẑ‖² + deficit = 1``.

    ``deficit`` is ``1 - ‖ẑ‖²`` only for a normal the adapter leaves shorter than 1 on purpose (a
    row below the floor on ``‖z‖``, or FGG's gated normal). For a normal meant to be unit it must be
    0: the chord then absorbs the rounding of ``‖ẑ‖`` together with ``q``, and to first order the
    two cancel near the hyperplane, which a ``deficit`` formed from the rounded ``ẑ`` would undo.

    The adapter feeds the unselected branch of each row safe values: finite ``x̂``, ``radial`` and
    ``gap`` at every order of differentiation on near rows, and the same for the near branch on
    far rows; a non-finite value in the unselected branch would still reach the gradient through
    ``jnp.where``. Called alone, this is the Busemann argument towards ``s·ẑ`` in chord form.

    Args:
        near_B1: Rows that take ``sum - s·q``, shape (batch, 1), boolean.
        sum_B1: ``S₀``, the point's radial size, shape (batch, 1).
        gap_B1: ``S₀ - radial`` formed without the subtraction, shape (batch, 1).
        radial_B1: The point's radial size along ``x̂``, shape (batch, 1).
        q_BP: ``radial·⟨x̂, ẑ⟩`` for every pair, shape (batch, out_dim).
        sign_1P: ``s``, ±1 per hyperplane, shape (1, out_dim).
        x_hat_BD: Unit directions of the points (0 on near rows), shape (batch, dim).
        zh_1PD: Unit normals, shape (1, out_dim, dim).
        deficit_1P: ``1 - ‖ẑ‖²`` where ``ẑ`` is short on purpose, else 0, shape (1, out_dim).

    Returns:
        ``w``, shape (batch, out_dim).
    """
    diff_BPD = x_hat_BD[:, None, :] - sign_1P[..., None] * zh_1PD  # x̂ - s·ẑ, (B, P, D)
    chord_sq_BP = jnp.sum(diff_BPD**2, axis=-1) + deficit_1P  # (B, P)
    polar_BP = gap_B1 + 0.5 * radial_B1 * chord_sq_BP
    return jnp.where(near_B1, sum_B1 - sign_1P * q_BP, polar_BP)


def _mlr_combined_arg(
    q_BP: Float[Array, "batch out_dim"],
    w_BP: Float[Array, "batch out_dim"],
    exp_neg_abs_rho_1P: Float[Array, "1 out_dim"],
    sinh_rho_1P: Float[Array, "1 out_dim"],
) -> Float[Array, "batch out_dim"]:
    """``e^{-|rho|}·q - sinh(rho)·w``: the ``asinh`` argument in the adapter's units.

    The offset factors are arguments, formed by the adapter (``e^{-s·rho}`` with ``s`` from
    :func:`_offset_sign`, and ``math_utils.sinh``), so that an adapter can pass them rescaled.
    Near the hyperplane both products are about ``e^{a-|rho|}·tanh|rho|/2`` (``a`` the scaled radius),
    not ``e^{a+|rho|}/4`` as in the direct form.
    """
    return exp_neg_abs_rho_1P * q_BP - sinh_rho_1P * w_BP
