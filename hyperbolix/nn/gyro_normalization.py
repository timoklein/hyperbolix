"""Gyrogroup normalization layers for the Hyperboloid, Proper Velocity, and Poincaré manifolds.

This module implements two *intrinsic* normalization families that operate directly
on manifold points via gyrovector operations (``addition``, ``scalar_mul``) — no
tangent-space round trips for the affine part. The Batch-Norm family covers the
Lorentz/Hyperboloid and Proper Velocity (PV) models (the Poincaré ball already has the
tangent-space :class:`PoincareBatchNorm2D`); the per-sample radial RMSNorm family covers
all three, since it relies only on gyro ``scalar_mul`` (which scales geodesic radius
``dist_0(x) -> |r|·dist_0(x)`` identically on every gyrovector space).

1. **Gyrogroup Batch Normalization** (``HyperboloidGyroBatchNorm``,
   ``ProperVelocityGyroBatchNorm``). Port of GyroBN (Chen et al., "Gyrogroup Batch
   Normalization", ICLR 2024; "Riemannian Batch Normalization: A Gyro Approach",
   2025). For a batch of points it computes a mean point ``mu`` and a scalar Fréchet
   variance, then::

       y = w ⊕ ( (gamma / sqrt(var + eps)) ⊗ ( (⊖mu) ⊕ x ) )

   i.e. *center* by gyro-translating with the inverse batch mean, *scale* by a
   gyro-scalar-multiplication with the inverse Fréchet standard deviation, and *bias*
   by gyro-translating with a learned manifold point ``w = expmap_0(weight)``. Running
   statistics are kept for evaluation, mirroring :class:`PoincareBatchNorm2D`.

2. **Gyro radial RMSNorm** (``HyperboloidGyroRMSNorm``, ``ProperVelocityGyroRMSNorm``).
   A *per-sample*, batch-independent normalizer (no running statistics, identical in
   train and eval, valid at batch size 1 — the properties RL workloads want). Each
   point's geodesic radius is rescaled to a learned target ``gamma`` via a single
   gyro-scalar-multiplication::

       y = (gamma / (dist_0(x) + eps)) ⊗ x      (optionally then  w ⊕ y)

   Because ``scalar_mul`` maps the geodesic radius ``dist_0(x) -> |r| * dist_0(x)``,
   choosing ``r = gamma / (dist_0(x) + eps)`` sends every sample to radius ≈ ``gamma``.
   This is the manifold analog of (Euclidean) RMSNorm: it normalizes magnitude (the
   hierarchy *depth*) while preserving direction; the optional gyro-bias reintroduces
   a learned offset.

Design notes
------------
- A feature-axis LayerNorm/RMSNorm does **not** reuse the GyroBN machinery: GyroBN
  reduces over a *batch of manifold points* to obtain a single mean *point*, whereas
  RMS/LN reduces *per-sample*. The two families therefore share only small helpers
  (manifold storage, the spatial⇄ambient adapter, output projection), not a base.
- The single per-manifold asymmetry is the time coordinate: a Hyperboloid point is
  ambient ``(D+1,)`` while a PV point is spatial ``(D,)``. This collapses to one
  integer ``_time_dims`` (1 for Hyperboloid, 0 for PV) plus the manifold's own
  ``embed_spatial_0`` lift, so the concrete subclasses are tiny.
- ``num_features`` is the **spatial** dimension ``D`` (matching ``FGGMeanOnlyBatchNorm``
  and the HRC ``*Norm`` family). Inputs are on-manifold points whose last axis is
  ambient ``D+1`` (Hyperboloid) or ``D`` (PV).

Dimension key
-------------
  B: batch size (and any extra leading dims; flattened together)
  N: flattened number of points (product of all leading dims)
  F: feature dim of an input point  (ambient: D+1 for Hyperboloid, D for PV)
  D: spatial feature dim (== ``num_features``)
  A: ambient dim D+1 of a hyperboloid point (or of a PV point lifted to the hyperboloid)

References
----------
Chen et al. "Gyrogroup Batch Normalization." ICLR 2024.
Chen et al. "Riemannian Batch Normalization: A Gyro Approach." 2025.
Shi et al. "Intrinsic Lorentz Neural Network." 2026 (Lorentz gyro addition / scaling).
"""

from typing import cast

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds import Manifold
from hyperbolix.manifolds._gyrovector_core import _clamp_norm
from hyperbolix.manifolds.hyperboloid import (
    Hyperboloid,
    _addition_spatial,
    _gyro_difference_spatial,
    _time_slot,
)
from hyperbolix.manifolds.isometry_mappings import hyperboloid_to_pv, pv_to_hyperboloid
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.manifolds.proper_velocity import ProperVelocity
from hyperbolix.utils.math_utils import (
    _arsinhc,
    _artanhc,
    _origin_far_c,
    _origin_series_mask,
    _safe_sq_norm_and_norm,
    _scalar_mul_ratio,
    _sinhc,
    _tanhc,
    asinh,
    atanh,
    floor_at,
    safe_sqrt,
    sinh,
    tanh,
)

from ._helpers import validate_hyperboloid_manifold, validate_poincare_manifold, validate_pv_manifold
from .hyperboloid_core import hyperboloid_midpoint

# Manifold methods every gyro-normalization layer relies on.
_GYRO_BN_METHODS = ("addition", "scalar_mul", "expmap_0", "logmap_0", "dist", "proj", "embed_spatial_0")
_GYRO_RMS_METHODS = ("addition", "scalar_mul", "expmap_0", "dist_0", "proj", "embed_spatial_0")


# ======================================================================================
# Family 1 — Gyrogroup Batch Normalization
# ======================================================================================


def _with_time_slot(s_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N A"]:
    """Hyperboloid points from spatial parts: the time slot ``sqrt(1/c + ‖s‖²)`` as ``Hyperboloid.proj`` forms it."""
    inv_c = jnp.asarray(1.0, dtype=s_ND.dtype) / c
    return jnp.concatenate([_time_slot(s_ND, inv_c)[:, None], s_ND], axis=-1)


def _sinh_ray(
    x_s_ND: Float[Array, "N D"], c: Float[Array, ""]
) -> tuple[Float[Array, "N 1"], Float[Array, "N 1"], Float[Array, "N 1"]]:
    """Scaled radius ``a = √c·d₀ = asinh(√c·‖x_s‖)``, ``z² = c·‖x_s‖²`` and ``z`` of hyperboloid/PV spatial parts.

    One reduction pair over ``x_s`` (``_safe_sq_norm_and_norm``, max-scaled, so ``‖x_s‖`` is finite up to the float32
    coordinate ceiling). ``z`` is formed for :func:`~hyperbolix.utils.math_utils._scalar_mul_ratio` (its root is
    differentiated with a zero cotangent below the series seam, also at ``c = 0``).
    """
    sq_N, rho_N = _safe_sq_norm_and_norm(x_s_ND)
    sq_N1, rho_N1 = sq_N[:, None], rho_N[:, None]
    a_N1 = asinh(jnp.sqrt(c) * rho_N1)  # √c·d₀(x)
    z_sq_N1 = c * sq_N1
    z_N1 = jnp.sqrt(_origin_far_c(z_sq_N1, c)) * rho_N1
    return a_N1, z_sq_N1, z_N1


def _sinh_scale(
    f_N1: Float[Array, "N 1"] | Float[Array, ""],
    a_N1: Float[Array, "N 1"],
    z_sq_N1: Float[Array, "N 1"],
    z_N1: Float[Array, "N 1"],
    x_s_ND: Float[Array, "N D"],
) -> Float[Array, "N D"]:
    """Spatial part of ``f ⊗ x`` on the hyperboloid and in proper velocity, given :func:`_sinh_ray` of ``x_s``.

    The gyro scaling keeps the direction and maps ``a`` to ``f·a``: ``sinh(f·a)/(√c·‖x_s‖)·x_s``. That ratio is the
    PV ``scalar_mul`` factor (:func:`~hyperbolix.utils.math_utils._scalar_mul_ratio` with ``sinh``/``asinh``): below
    the series seam the smooth composite of ``f`` and ``z²``, so every derivative is finite and right at ``x_s = 0``;
    above it the closed form takes the same ``a`` the radius was read from.
    """

    # Evaluated only past the seam, where z = √c·‖x_s‖ and a = asinh(z); `_scalar_mul_ratio` hands it z = 1 below
    # the seam, where sinh(f·a) is finite and its derivatives too.
    def closed_form(f_, z_):
        return sinh(f_ * a_N1) / z_

    scale_N1 = _scalar_mul_ratio(f_N1, z_sq_N1, z_N1, ratio=_sinhc, inverse_ratio=_arsinhc, closed_form=closed_form)
    return scale_N1 * x_s_ND


class _GyroBatchNormBase(nnx.Module):
    """Shared GyroBN logic. Not instantiated directly — use the manifold subclasses.

    Subclasses set ``_time_dims`` (1 for Hyperboloid, 0 for PV) and override
    :meth:`_batch_mean` with the manifold's batch-mean estimator, :meth:`_lift_points` with the map
    of their points to the hyperboloid (on which the centring is computed) and :meth:`_add_bias`.

    Parameters
    ----------
    manifold_module : Manifold
        Hyperboloid or ProperVelocity instance (supplies the gyro operations).
    num_features : int
        Spatial feature dimension ``D``.
    use_running_average : bool
        If True, use running statistics instead of batch statistics (default: False).
        Overridable at call time.
    momentum : float
        EMA retention factor for running statistics (``new = momentum * old +
        (1 - momentum) * batch``; default: 0.9, matching :class:`PoincareBatchNorm2D`).
        Note this differs from ``HRCBatchNorm`` and ``FGGMeanOnlyBatchNorm`` (both in
        ``hyperboloid_regularization.py``), which default to ``momentum=0.99`` — GyroBN
        intentionally matches ``PoincareBatchNorm2D``'s faster-adapting 0.9, not the
        HRC/FGG family's 0.99.
    eps : float
        Numerical stability floor on the variance denominator (default: 1e-6).
    min_var : float
        Hard floor on the Fréchet variance itself (default: 1e-2) — distinct from
        ``eps``. A batch of (near-)identical points drives the raw Fréchet variance
        to 0, which (a) saturates the scale factor at ``gamma / sqrt(eps)``
        (unboundedly large as ``eps`` shrinks) and (b) feeds that collapsed value
        into the running-variance EMA, poisoning eval-mode normalization for every
        future call. ``min_var`` bounds the scale factor by ``gamma / sqrt(min_var)``
        and keeps a collapsed batch from ever polluting ``running_var``. This is a
        floor, not a smoothing epsilon: it clips the statistic, not the arithmetic
        near it.
    param_dtype : DTypeLike
        Storage dtype of learnable parameters and running statistics, the latter never below
        float32 (default: ``jnp.float32``). Compute precision is set by ``manifold.dtype``.
    """

    # Number of leading (time) coordinates that are NOT spatial features.
    _time_dims: int = 0

    def __init__(
        self,
        manifold_module: Manifold,
        num_features: int,
        *,
        use_running_average: bool = False,
        momentum: float = 0.9,
        eps: float = 1e-6,
        min_var: float = 1e-2,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.manifold = manifold_module
        self.num_features = num_features
        self.use_running_average = use_running_average
        self.momentum = momentum
        self.eps = eps
        self.min_var = min_var

        # Learnable affine parameters (spatial tangent / scalar). The bias is a
        # spatial tangent-at-origin vector; lifting it keeps its time coordinate
        # pinned to 0 (so expmap_0 is a clean origin-rooted translation).
        self.bias = nnx.Param(jnp.zeros((num_features,), dtype=param_dtype))  # GyroBN "shift" (target mean)
        self.gamma = nnx.Param(jnp.ones((), dtype=param_dtype))  # GyroBN "weight" (scale gain)

        # Running statistics (spatial tangent-at-origin mean + scalar variance), in param_dtype but
        # never below float32: a bfloat16 moving average stops moving once the update falls under
        # its resolution (as HRCBatchNorm). Float32 and float64 parameters are unchanged.
        stats_dtype = jnp.promote_types(param_dtype, jnp.float32)
        self.running_mean = nnx.BatchStat(jnp.zeros((num_features,), dtype=stats_dtype))
        self.running_var = nnx.BatchStat(jnp.ones((), dtype=stats_dtype))

    # -- per-manifold hooks --------------------------------------------------------

    def _batch_mean(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "F"]:
        """Estimate the batch mean point. Overridden per manifold."""
        raise NotImplementedError

    def _lift(self, v_D: Float[Array, "D"]) -> Float[Array, "F"]:
        """Spatial vector -> ambient tangent-at-origin (prepends time 0 on Hyperboloid)."""
        # `embed_spatial_0` exists on the three manifolds these layers validate against but
        # not on the `Manifold` protocol (Euclidean and Stereographic do not define it).
        return cast("Hyperboloid | ProperVelocity | Poincare", self.manifold).embed_spatial_0(v_D)

    def _lower(self, v_F: Float[Array, "F"]) -> Float[Array, "D"]:
        """Ambient tangent-at-origin -> spatial vector (drops the time coordinate)."""
        return v_F[..., self._time_dims :]

    def _lift_points(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        """Points -> hyperboloid points (the identity on the Hyperboloid, the exact lift for PV)."""
        raise NotImplementedError

    def _add_bias(self, bias_F: Float[Array, "F"], s_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N F"]:
        """``w ⊕ y`` for the bias point ``w`` and points ``y`` given by their spatial parts ``s``."""
        raise NotImplementedError

    # -- forward -------------------------------------------------------------------

    def __call__(
        self,
        x: Float[Array, "... F"],
        c: float = 1.0,
        use_running_average: bool | None = None,
    ) -> Float[Array, "... F"]:
        """Apply gyrogroup batch normalization to on-manifold points.

        One polar frame per point centres it, ``(⊖mu) ⊕ x`` (on the hyperboloid, or on PV's exact lift), and
        one norm of the centred spatial part gives both its distance from ``mu`` (the gyro-translation is an
        isometry), from which the Fréchet variance is formed, and the radius the scaling acts on. The scaling
        ``(gamma / sqrt(var + eps)) ⊗ ·`` (:func:`_sinh_scale`) acts on spatial parts and the bias ``w ⊕ ·``
        (:meth:`_add_bias`, the boost) on them, and the result is on the manifold by construction (no trailing
        ``proj``). Equal to the composition ``frechet_variance``, ``gyro_difference``, ``scalar_mul``,
        ``addition``, ``proj`` to rounding, first derivatives included; the variance's second derivative in an
        input at the exact origin is finite and right, where ``dist``'s was not.

        The variance reads only the spatial part of each centred point, as ``dist_0`` reads a radius, so it is the
        same number the scaling divides by. For points off the sheet of the ``c`` they are called with (a time
        coordinate built at another curvature, not float32 rounding) it therefore differs from 1.6's
        ``frechet_variance``, which read the stored time coordinates through ``dist``: points on the ``c = 1``
        sheet called at ``c = 0.8`` give a batch variance of 2.029 against 2.071 (dimension 8, batch 64). On the
        sheet the two agree to rounding.

        Parameters
        ----------
        x : Array, shape (..., F)
            On-manifold points. Last axis is ambient: ``D+1`` (Hyperboloid) or ``D`` (PV).
        c : float
            Curvature (positive, default: 1.0).
        use_running_average : bool or None
            Override the constructor setting. None uses the constructor value.
        """
        if use_running_average is None:
            use_running_average = self.use_running_average

        orig_shape = x.shape
        x_NF = self.manifold._cast(x.reshape(-1, orig_shape[-1]))  # flatten all leading dims
        manifold = cast("Hyperboloid | ProperVelocity", self.manifold)
        c_arr = manifold._cast_c(c)

        if use_running_average:
            mu_F = self.manifold.expmap_0(self._lift(self.running_mean[...]), c_arr)
        else:
            mu_F = self._batch_mean(x_NF, c_arr)

        # Center: (⊖mu) ⊕ x on the hyperboloid (PV points lifted exactly), spatial part only.
        mu_A = self._lift_points(mu_F[None], c_arr)[0]
        x_NA = self._lift_points(x_NF, c_arr)
        cent_s_ND = jax.vmap(_gyro_difference_spatial, in_axes=(None, 0, None))(mu_A, x_NA, c_arr)
        # The gyro-translation is an isometry: d(mu, x) = d₀((⊖mu) ⊕ x), read with the radius the scaling acts on.
        a_N1, z_sq_N1, z_N1 = _sinh_ray(cent_s_ND, c_arr)

        if use_running_average:
            var = floor_at(self.running_var[...], self.min_var)
        else:
            dist_N1 = a_N1 / jnp.sqrt(c_arr)  # d(mu, x)
            var = floor_at(jnp.mean(dist_N1**2), self.min_var)

            # EMA update (no gradient flow; cast back to the stat storage dtype).
            rm_D = self._lower(self.manifold.logmap_0(mu_F, c_arr))
            new_mean_D = self.momentum * self.running_mean[...] + (1.0 - self.momentum) * rm_D
            self.running_mean[...] = jax.lax.stop_gradient(new_mean_D).astype(self.running_mean[...].dtype)
            new_var = self.momentum * self.running_var[...] + (1.0 - self.momentum) * var
            self.running_var[...] = jax.lax.stop_gradient(new_var).astype(self.running_var[...].dtype)

        # Scale: (gamma / sqrt(var + eps)) ⊗ x_centered, in the manifold's dtype (gamma is stored in
        # param_dtype, the running variance in at least float32).
        manifold_cast = self.manifold._cast
        factor = manifold_cast(self.gamma[...]) / jnp.sqrt(manifold_cast(var) + self.eps)
        scaled_s_ND = _sinh_scale(factor, a_N1, z_sq_N1, z_N1, cent_s_ND)

        # Bias: w ⊕ x_scaled  with  w = expmap_0(lift(bias)).
        bias_F = self.manifold.expmap_0(self._lift(self.bias[...]), c_arr)
        return self._add_bias(bias_F, scaled_s_ND, c_arr).reshape(orig_shape)

    def set_view(self, use_running_average: bool | None = None):
        """Set the eval/train mode for ``nnx.view``, as ``nnx.BatchNorm.set_view``.

        Parameters
        ----------
        use_running_average : bool or None, optional
            If True, use the running statistics. None leaves it unchanged.
        """
        if use_running_average is not None:
            self.use_running_average = use_running_average


class HyperboloidGyroBatchNorm(_GyroBatchNormBase):
    """GyroBN for the Hyperboloid (Lorentz) model.

    Inputs are ambient ``(..., D+1)`` hyperboloid points; ``num_features`` is the
    spatial dimension ``D``. The batch mean is the closed-form Lorentz centroid
    (HELM, He et al. 2025) via :func:`hyperboloid_midpoint` — exact and JIT-friendly,
    matching the estimator the ILNN GyroBN reference uses in practice.

    Centering uses :meth:`Hyperboloid.gyro_difference`. The general spelling
    ``addition(scalar_mul(-1, mu), x)`` is an ambient Lorentz boost whose large
    terms cancel when a far-away mean lies close to its batch points. The dedicated
    difference uses a Cartesian inverse boost when either endpoint's scaled spatial
    radius is at most 1e-1 and the stable polar frame otherwise. The Cartesian branch
    preserves the derivative with respect to an origin mean; the earlier value-only
    origin fallback did not.

    One norm of each centred point gives its distance from the mean (the Fréchet variance) and
    the radius the gyro scaling acts on. The bias ``w ⊕ x`` keeps the general boost (the spatial
    part of :meth:`Hyperboloid.addition`): its base point is the learned bias and its result is
    generally far from the origin, where the boost is well conditioned. The time slot is formed
    once, from the output's spatial part.
    """

    _time_dims = 1

    def __init__(self, manifold_module: Hyperboloid, num_features: int, **kwargs):
        validate_hyperboloid_manifold(manifold_module, required_methods=(*_GYRO_BN_METHODS, "gyro_difference"))
        super().__init__(manifold_module, num_features, **kwargs)

    def _batch_mean(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "F"]:
        x_NF = self.manifold._cast(x_NF)  # the manifold's dtype decides
        c_arr = cast("Hyperboloid", self.manifold)._cast_c(c)
        n = x_NF.shape[0]
        weights_1N = jnp.full((1, n), 1.0 / n, dtype=x_NF.dtype)  # uniform centroid
        return hyperboloid_midpoint(x_NF, weights_1N, c_arr)[0]

    def _lift_points(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        return x_NF

    def _add_bias(self, bias_F: Float[Array, "F"], s_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N F"]:
        # The boost's spatial part on the scaled points, then the time slot once (no trailing proj).
        out_s_ND = jax.vmap(_addition_spatial, in_axes=(None, 0, None))(bias_F, _with_time_slot(s_ND, c), c)
        return _with_time_slot(out_s_ND, c)


class ProperVelocityGyroBatchNorm(_GyroBatchNormBase):
    """GyroBN for the Proper Velocity (PV) model.

    Inputs are ``(..., D)`` PV points; ``num_features = D``. PV coordinates are the
    spatial part of a hyperboloid point, so the batch mean is the closed-form Lorentz
    centroid :class:`HyperboloidGyroBatchNorm` uses, taken on the exact lift
    :func:`~hyperbolix.manifolds.isometry_mappings.pv_to_hyperboloid` and mapped back.
    The centroid commutes with the gyro-translation used for centering, so the output's
    Fréchet mean lies close to the bias point with spread close to ``gamma``. The earlier
    log-Euclidean mean ``expmap_0(mean_i logmap_0(x_i))`` does not commute with it: for
    a batch of spread 2 centered at distance 2 to 5 from the origin (``c = 1``,
    ``gamma = 1``), the output's Fréchet mean was 0.73-0.77 from the bias point and its
    spread 0.59-0.63; the centroid gives 8.2e-3 and 1.000.

    Centering uses :meth:`ProperVelocity.gyro_difference`. PV gyroaddition is the
    spatial part of a Lorentz boost, so the general inverse-addition spelling can
    lose the small difference between a far-away mean and a nearby batch point.
    The dedicated PV operation lifts both points exactly to the hyperboloid. It
    inherits the Cartesian inverse-boost branch when either endpoint's scaled
    spatial radius is at most 1e-1 and the stable polar frame otherwise, including
    the repaired derivative with respect to an origin mean.

    One norm of each centred point gives its distance from the mean (the Fréchet variance) and
    the radius the gyro scaling acts on. The bias ``w ⊕ x`` keeps the general boost
    (:meth:`ProperVelocity.addition`): its result is as far from the origin as its base point,
    which is the regime the boost is good at.
    """

    _time_dims = 0

    def __init__(self, manifold_module: ProperVelocity, num_features: int, **kwargs):
        validate_pv_manifold(manifold_module, required_methods=(*_GYRO_BN_METHODS, "gyro_difference"))
        super().__init__(manifold_module, num_features, **kwargs)

    def _batch_mean(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "F"]:
        x_NF = self.manifold._cast(x_NF)  # the manifold's dtype decides
        c_arr = cast("ProperVelocity", self.manifold)._cast_c(c)
        z_NA = jax.vmap(pv_to_hyperboloid, in_axes=(0, None))(x_NF, c_arr)  # exact lift, A = D + 1
        n = x_NF.shape[0]
        weights_1N = jnp.full((1, n), 1.0 / n, dtype=x_NF.dtype)  # uniform centroid
        return hyperboloid_to_pv(hyperboloid_midpoint(z_NA, weights_1N, c_arr)[0], c_arr)

    def _lift_points(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        return jax.vmap(pv_to_hyperboloid, in_axes=(0, None))(x_NF, c)

    def _add_bias(self, bias_F: Float[Array, "F"], s_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N F"]:
        # PV's own addition (its proj, the identity, is dropped).
        return jax.vmap(self.manifold.addition, in_axes=(None, 0, None))(bias_F, s_ND, c)


# ======================================================================================
# Family 2 — Gyro radial RMSNorm
# ======================================================================================


def _rms_factor(gamma: Float[Array, ""], r_N1: Float[Array, "N 1"], eps: float, dtype: DTypeLike) -> Float[Array, "N 1"]:
    """``gamma / (r + eps)``, formed in the promoted dtype of ``gamma`` and ``r`` and then cast to ``dtype``.

    This is what ``scalar_mul(gamma / (dist_0(x) + eps), x)`` did before 1.7: the quotient promoted against the
    ``param_dtype`` gain, the manifold's ``scalar_mul`` cast the factor to the point's dtype.
    """
    return jnp.asarray(gamma / (r_N1 + eps), dtype=dtype)


def _sinh_ray_rescale(
    x_s_ND: Float[Array, "N D"], gamma: Float[Array, ""], eps: float, c: Float[Array, ""]
) -> Float[Array, "N D"]:
    """Spatial part of ``(gamma / (d₀(x) + eps)) ⊗ x`` on the hyperboloid and in proper velocity, in one pass.

    Both models share the spatial coordinates ``x_s`` (PV coordinates are the hyperboloid's spatial part) and the
    radius ``a = √c·d₀(x) = asinh(√c·‖x_s‖)``. The gyro scaling by ``f`` keeps the direction and maps ``a`` to
    ``f·a``, so the result is ``sinh(f·a)/(√c·‖x_s‖)·x_s``. That ratio is the PV ``scalar_mul`` factor
    (:func:`~hyperbolix.utils.math_utils._scalar_mul_ratio` with ``sinh``/``asinh``): below the series seam it is
    the smooth composite of ``f`` and ``c·‖x_s‖²``, so every derivative is finite and right at the origin; above it
    the closed form takes the same ``a`` the radius was read from (:func:`_sinh_ray`, :func:`_sinh_scale`). One
    reduction pair over ``x_s`` (``_safe_sq_norm_and_norm``, max-scaled, so ``‖x_s‖`` is finite up to the float32
    coordinate ceiling) and one ``asinh``, where the composition ``dist_0``, ``logmap_0``, ``expmap_0``, ``proj``
    reduced ``x_s`` or its image four to five times and took two ``asinh``. The hyperboloid passes its ambient points
    with the time coordinate set to 0, which the rescale keeps at exactly 0.
    """
    a_N1, z_sq_N1, z_N1 = _sinh_ray(x_s_ND, c)
    f_N1 = _rms_factor(gamma, a_N1 / jnp.sqrt(c), eps, x_s_ND.dtype)
    return _sinh_scale(f_N1, a_N1, z_sq_N1, z_N1, x_s_ND)


def _tanh_ray_rescale(
    x_ND: Float[Array, "N D"], gamma: Float[Array, ""], eps: float, c: Float[Array, ""]
) -> Float[Array, "N D"]:
    """``(gamma / (d₀(x) + eps)) ⊗ x`` on the Poincaré ball in one pass, clamped to the ball as ``proj`` does.

    ``a = √c·d₀(x)/2 = atanh(√c·‖x‖)`` and the Möbius scaling maps ``a`` to ``f·a``, so the result is
    ``tanh(f·a)/(√c·‖x‖)·x``, the Poincaré ``scalar_mul`` factor (``_scalar_mul_ratio`` with ``tanh``/``atanh``)
    with the closed form on the shared ``a``. One plain sum of squares (``x`` is a ball point, as in ``dist_0`` and
    ``scalar_mul``). The boundary clamp is ``proj``'s (``_clamp_norm``), given the result's squared norm
    ``scale²·‖x‖²`` as a scalar instead of a second reduction over the result; ``scalar_mul`` and the trailing
    ``proj`` of the composition each reduced the result once.
    """
    sq_N1 = jnp.sum(x_ND**2, axis=-1, keepdims=True)
    sqrt_c = jnp.sqrt(c)
    a_N1 = atanh(sqrt_c * safe_sqrt(sq_N1))  # √c·d₀(x)/2
    f_N1 = _rms_factor(gamma, 2 * a_N1 / sqrt_c, eps, x_ND.dtype)
    z_sq_N1 = c * sq_N1
    z_N1 = jnp.sqrt(_origin_far_c(z_sq_N1, c)) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq_N1), jnp.ones_like(sq_N1), sq_N1))

    def closed_form(f_, z_):
        return tanh(f_ * a_N1) / z_

    scale_N1 = _scalar_mul_ratio(f_N1, z_sq_N1, z_N1, ratio=_tanhc, inverse_ratio=_artanhc, closed_form=closed_form)
    return _clamp_norm(scale_N1 * x_ND, (scale_N1 * scale_N1) * sq_N1, c)


class _GyroRMSNormBase(nnx.Module):
    """Shared gyro radial RMSNorm logic. Not instantiated directly.

    Per-sample, batch-independent: no running statistics, no train/eval distinction.

    Parameters
    ----------
    manifold_module : Manifold
        Hyperboloid or ProperVelocity instance.
    num_features : int
        Spatial feature dimension ``D``. The input's last axis must be ``D + 1`` (Hyperboloid)
        or ``D`` (PV, Poincaré); a different width raises ``ValueError``.
    use_bias : bool
        If True, apply a learned gyro-bias after the radial rescale (default: False,
        matching Euclidean RMSNorm which has a gain but no bias).
    eps : float
        Numerical stability floor on the radius denominator (default: 1e-6).
    param_dtype : DTypeLike
        Storage dtype of learnable parameters (default: ``jnp.float32``).
    """

    _time_dims: int = 0
    # Whether the gyro-bias result is projected again (the Poincaré ball only: its addition clamps from the
    # input reductions, the trailing ``proj`` re-clamps on the result as before 1.7). The hyperboloid's addition
    # rebuilds the time slot itself and PV's ``proj`` is the identity.
    _proj_after_bias: bool = False

    def __init__(
        self,
        manifold_module: Manifold,
        num_features: int,
        *,
        use_bias: bool = False,
        eps: float = 1e-6,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.manifold = manifold_module
        self.num_features = num_features
        self.use_bias = use_bias
        self.eps = eps

        # Learned target geodesic radius (gain). Bias created only when requested.
        self.gamma = nnx.Param(jnp.ones((), dtype=param_dtype))
        if use_bias:
            self.bias = nnx.Param(jnp.zeros((num_features,), dtype=param_dtype))

    def _lift(self, v_D: Float[Array, "D"]) -> Float[Array, "F"]:
        """Spatial vector -> ambient tangent-at-origin (prepends time 0 on Hyperboloid)."""
        # `embed_spatial_0` exists on the three manifolds these layers validate against but
        # not on the `Manifold` protocol (Euclidean and Stereographic do not define it).
        return cast("Hyperboloid | ProperVelocity | Poincare", self.manifold).embed_spatial_0(v_D)

    def _rescale(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N F"]:
        """``(gamma / (dist_0(x) + eps)) ⊗ x`` per row, on the manifold. Overridden per manifold."""
        raise NotImplementedError

    def __call__(self, x: Float[Array, "... F"], c: float = 1.0) -> Float[Array, "... F"]:
        """Apply gyro radial RMS normalization to on-manifold points.

        Each row is ``(gamma / (dist_0(x) + eps)) ⊗ x``, evaluated in one pass along the ray of ``x``
        (one reduction over the input, one ``asinh``/``atanh``; see :func:`_sinh_ray_rescale` and
        :func:`_tanh_ray_rescale`), equal to the composition ``dist_0``, ``scalar_mul``, ``proj`` to
        rounding, with the same derivatives at and near the origin. With ``use_bias`` the result is
        then gyro-translated by ``expmap_0(bias)`` (and projected again on the Poincaré ball).

        Parameters
        ----------
        x : Array, shape (..., F)
            On-manifold points. Last axis is ambient: ``D+1`` (Hyperboloid) or ``D`` (PV).
        c : float
            Curvature (positive, default: 1.0).
        """
        orig_shape = x.shape
        # Without a bias nothing else reads `num_features`, so a wrong width (e.g. a spatial
        # tensor where an ambient point with a time slot is expected) would pass silently.
        n_ambient = self.num_features + self._time_dims
        if orig_shape[-1] != n_ambient:
            raise ValueError(f"x must have {n_ambient} ambient coordinates on its last axis, got shape {orig_shape}")
        # The manifold's dtype decides: points and curvature are cast as its own methods cast them.
        x_NF = self.manifold._cast(x.reshape(-1, orig_shape[-1]))
        c_arr = cast("Hyperboloid | ProperVelocity | Poincare", self.manifold)._cast_c(c)

        # Per-sample radius normalization: dist_0 -> ~gamma via a single gyro scaling.
        out_NF = self._rescale(x_NF, c_arr)

        if self.use_bias:
            bias_pt_F = self.manifold.expmap_0(self._lift(self.bias[...]), c_arr)
            out_NF = jax.vmap(self.manifold.addition, in_axes=(None, 0, None))(bias_pt_F, out_NF, c_arr)
            if self._proj_after_bias:
                out_NF = jax.vmap(self.manifold.proj, in_axes=(0, None))(out_NF, c_arr)
        return out_NF.reshape(orig_shape)


class HyperboloidGyroRMSNorm(_GyroRMSNormBase):
    """Gyro radial RMSNorm for the Hyperboloid (Lorentz) model.

    Inputs are ambient ``(..., D+1)`` hyperboloid points; ``num_features = D``.
    """

    _time_dims = 1

    def __init__(self, manifold_module: Hyperboloid, num_features: int, **kwargs):
        validate_hyperboloid_manifold(manifold_module, required_methods=_GYRO_RMS_METHODS)
        super().__init__(manifold_module, num_features, **kwargs)

    def _rescale(self, x_NA: Float[Array, "N A"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        """Spatial part by :func:`_sinh_ray_rescale`, time slot rebuilt on the sheet from it (as ``expmap_0`` does).

        The time coordinate is zeroed in place rather than sliced off: the rescale of a zero coordinate is exactly
        zero, the norms and the time slot's sum of squares are unchanged by it, and the input is read only through
        its spatial part, as ``dist_0`` and ``logmap_0`` read it. Slicing ``x[:, 1:]`` gave the same values but made
        the backward pass 4-5x slower on CPU (the transposed slice, a pad into the ambient width, did not fuse;
        ``logs/2026-12-04_v1.7/C-norms/n1_hyp_variants.out``).
        """
        spatial_A = jnp.arange(x_NA.shape[-1]) >= 1
        out_NA = _sinh_ray_rescale(jnp.where(spatial_A, x_NA, 0.0), self.gamma[...], self.eps, c)
        inv_c = jnp.asarray(1.0, dtype=x_NA.dtype) / c
        return jnp.where(spatial_A, out_NA, _time_slot(out_NA, inv_c)[:, None])


class ProperVelocityGyroRMSNorm(_GyroRMSNormBase):
    """Gyro radial RMSNorm for the Proper Velocity (PV) model.

    Inputs are ``(..., D)`` PV points; ``num_features = D``.
    """

    def __init__(self, manifold_module: ProperVelocity, num_features: int, **kwargs):
        validate_pv_manifold(manifold_module, required_methods=_GYRO_RMS_METHODS)
        super().__init__(manifold_module, num_features, **kwargs)

    def _rescale(self, x_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N D"]:
        """:func:`_sinh_ray_rescale`; PV is all of R^D, so nothing is projected."""
        return _sinh_ray_rescale(x_ND, self.gamma[...], self.eps, c)


class PoincareGyroRMSNorm(_GyroRMSNormBase):
    """Gyro radial RMSNorm for the Poincaré ball model.

    Inputs are on-ball points ``(..., D)`` (no time coordinate); ``num_features = D``.
    The Poincaré ball has no time dimension, so ``embed_spatial_0`` is the identity and
    the ambient/spatial distinction collapses. The radial rescale uses Möbius
    ``scalar_mul`` exactly as the Hyperboloid/PV variants use Lorentz/PV ``scalar_mul``;
    all three scale the geodesic radius ``dist_0(x) -> |r|·dist_0(x)`` linearly, so a
    single ``r = gamma / (dist_0(x) + eps)`` sends every sample to radius ≈ ``gamma``.

    This is the per-sample, batch-independent counterpart to the (tangent-space,
    batch-statistics) :class:`PoincareBatchNorm2D` — valid at batch size 1 and identical
    in train and eval.
    """

    _proj_after_bias = True

    def __init__(self, manifold_module: Poincare, num_features: int, **kwargs):
        validate_poincare_manifold(manifold_module, required_methods=_GYRO_RMS_METHODS)
        super().__init__(manifold_module, num_features, **kwargs)

    def _rescale(self, x_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N D"]:
        """:func:`_tanh_ray_rescale`, clamped to the ball on the scalar norm."""
        return _tanh_ray_rescale(x_ND, self.gamma[...], self.eps, c)
