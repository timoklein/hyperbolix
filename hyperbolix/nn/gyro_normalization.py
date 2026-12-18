"""Gyrogroup normalization on the hyperboloid, in proper velocity and on the Poincaré ball.

Both families normalize manifold points with gyrovector operations, without a tangent-space round
trip for the affine part. GyroBN (``HyperboloidGyroBatchNorm``, ``PVGyroBatchNorm``) centers a
batch at its mean point ``mu``, scales by its Fréchet variance and adds a learned bias point
``w = expmap_0(bias)``,

    y = w ⊕ ((gamma / sqrt(var + norm_eps)) ⊗ ((⊖mu) ⊕ x)).

The gyro radial RMSNorm (``HyperboloidGyroRMSNorm``, ``PVGyroRMSNorm``, ``PoincareGyroRMSNorm``)
is per-sample: it rescales each point's geodesic radius to a learned ``gamma``,

    y = (gamma / (dist_0(x) + norm_eps)) ⊗ x      (optionally then w ⊕ y),

because ``r ⊗ x`` has radius ``|r|·dist_0(x)`` in every gyrovector space. It keeps no running
statistics, behaves the same in training and evaluation, and works at batch size 1.

Dimension key
-------------
  N: flattened number of points (product of all leading dims)
  F: last axis of an input point (``dim``: D+1 on the hyperboloid, D in PV and on the ball)
  D: spatial dimension
  A: ambient dim D+1 of a hyperboloid point (or of a PV point lifted to the hyperboloid)

References
----------
Chen, Song, Wu & Sebe. "Gyrogroup Batch Normalization." ICLR 2025.
Chen, Wu, Schölkopf & Sebe. "Riemannian Batch Normalization: A Gyro Approach." arXiv:2509.07115 (2025).
Shi et al. "Intrinsic Lorentz Neural Network." 2026 (Lorentz gyro addition / scaling).
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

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
    _arsinhc_series,
    _artanhc_series,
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

from .hyperboloid_core import hyperboloid_midpoint

# Gyrogroup batch normalization


def _with_time_slot(s_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N A"]:
    """Hyperboloid points from spatial parts: the time slot ``sqrt(1/c + ‖s‖²)`` as ``Hyperboloid.proj`` forms it."""
    inv_c = jnp.asarray(1.0, dtype=s_ND.dtype) / c
    return jnp.concatenate([_time_slot(s_ND, inv_c)[:, None], s_ND], axis=-1)


def _sinh_ray(
    x_s_ND: Float[Array, "N D"], c: Float[Array, ""]
) -> tuple[Float[Array, "N 1"], Float[Array, "N 1"], Float[Array, "N 1"], Float[Array, "N 1"]]:
    """Scaled radius ``a = √c·d₀ = asinh(√c·‖x_s‖)``, ``z² = c·‖x_s‖²``, ``z`` and ``‖x_s‖²`` of hyperboloid/PV spatial parts.

    One reduction pair over ``x_s`` (``_safe_sq_norm_and_norm``, max-scaled, so ``‖x_s‖`` is finite up to the float32
    coordinate ceiling, and ``‖x_s‖²`` is the polynomial in value and derivatives). ``z`` is formed for
    ``_scalar_mul_ratio``, whose root is differentiated with a zero cotangent below the series seam, also at ``c = 0``.
    """
    sq_N, rho_N = _safe_sq_norm_and_norm(x_s_ND)
    sq_N1, rho_N1 = sq_N[:, None], rho_N[:, None]
    a_N1 = asinh(jnp.sqrt(c) * rho_N1)  # √c·d₀(x)
    z_sq_N1 = c * sq_N1
    z_N1 = jnp.sqrt(_origin_far_c(z_sq_N1, c)) * rho_N1
    return a_N1, z_sq_N1, z_N1, sq_N1


def _sq_radius(
    a_N1: Float[Array, "N 1"], z_sq_N1: Float[Array, "N 1"], sq_N1: Float[Array, "N 1"], c: Float[Array, ""]
) -> Float[Array, "N 1"]:
    """``d₀² = (a/√c)²`` from ``_sinh_ray``'s outputs, twice differentiable at ``x_s = 0`` and in ``c``.

    ``asinh(z)² = z²·arsinhc(z²)²`` with ``z² = c·‖x_s‖²``, so ``d₀² = ‖x_s‖²·arsinhc(c·‖x_s‖²)²``. Below the series
    seam that is the polynomial ``‖x_s‖²`` times the Maclaurin series: its Hessian at ``x_s = 0`` is ``2I``, where
    ``(a/√c)²`` read through the norm has Hessian 0, and its derivative in ``c`` does not cancel. Do not write it as
    ``z²·arsinhc(z²)²/c``: autodiff of ``(c·‖x_s‖²)/c`` cancels in ``c``. Above the seam it is ``(a/√c)²``. A double
    ``where`` hands both arms safe values: the series gets ``z² = 0`` and the closed form divides by ``√1`` where
    the series is selected. The derivative in ``c`` is still NaN at ``c = 0``, through ``a``'s own ``√c``; the layers
    need ``c > 0`` anyway, since the lift divides by ``c``.
    """
    series_N1 = _origin_series_mask(z_sq_N1)  # False on NaN: a NaN row takes the closed form and stays NaN
    zero_N1 = jnp.zeros_like(z_sq_N1)
    ratio_N1 = _arsinhc_series(jnp.where(series_N1, z_sq_N1, zero_N1))  # its argument is below the seam
    near_N1 = (jnp.where(series_N1, sq_N1, zero_N1) * ratio_N1) * ratio_N1
    far_N1 = a_N1 / jnp.sqrt(_origin_far_c(z_sq_N1, c))
    return jnp.where(series_N1, near_N1, far_N1 * far_N1)


def _sinh_scale(
    f_N1: Float[Array, "N 1"] | Float[Array, ""],
    a_N1: Float[Array, "N 1"],
    z_sq_N1: Float[Array, "N 1"],
    z_N1: Float[Array, "N 1"],
    x_s_ND: Float[Array, "N D"],
) -> Float[Array, "N D"]:
    """Spatial part of ``f ⊗ x`` on the hyperboloid and in proper velocity, given ``_sinh_ray`` of ``x_s``.

    The gyro scaling keeps the direction and maps ``a`` to ``f·a``: ``sinh(f·a)/(√c·‖x_s‖)·x_s``. That ratio is the
    PV ``scalar_mul`` factor (``_scalar_mul_ratio`` with ``sinh``/``asinh``): below the series seam the smooth
    composite of ``f`` and ``z²``, so every derivative is finite and right at ``x_s = 0``; above it the closed form
    takes the same ``a`` the radius was read from.
    """

    # Evaluated only past the seam, where z = √c·‖x_s‖ and a = asinh(z); `_scalar_mul_ratio` hands it z = 1 below
    # the seam, where sinh(f·a) is finite and its derivatives too.
    def closed_form(f_, z_):
        return sinh(f_ * a_N1) / z_

    scale_N1 = _scalar_mul_ratio(f_N1, z_sq_N1, z_N1, ratio=_sinhc, inverse_series=_arsinhc_series, closed_form=closed_form)
    return scale_N1 * x_s_ND


class _GyroBatchNormBase(nnx.Module):
    """Shared GyroBN logic; use the manifold subclasses.

    Subclasses set ``_manifold_cls`` and ``_time_dims`` (1 for the hyperboloid, 0 for PV) and override
    ``_batch_mean``, ``_lift_points`` (the map to the hyperboloid, where the centering is computed) and
    ``_add_bias``. The batch variance is floored at ``min_var``, so a batch of near-identical points cannot
    blow up the scale factor or pull the running variance toward 0.

    Parameters
    ----------
    dim : int
        Last axis of an input point: ambient ``D + 1`` on the hyperboloid, ``D`` in PV.
    use_running_average : bool
        If True, use the running statistics instead of the batch statistics (default: False).
        Overridable at call time.
    momentum : float
        Retention factor of the running statistics, ``new = momentum * old + (1 - momentum) * batch``
        (default: 0.9, as ``PoincareBatchNorm2D``; the HRC and FGG batch norms use 0.99).
    norm_eps : float
        The epsilon of ``gamma / sqrt(var + norm_eps)`` (default: 1e-6).
    min_var : float
        Floor on the Fréchet variance (default: 1e-2), which bounds the scale factor by
        ``gamma / sqrt(min_var)`` and also applies to the value entering the running variance.
        ``0.0`` disables it.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters and the running statistics, the latter never below float32
        (default: ``jnp.float32``).
    """

    # The model of the points, and the number of leading (time) coordinates that are NOT spatial features.
    _manifold_cls: type[Hyperboloid] | type[ProperVelocity]
    _time_dims: int = 0

    def __init__(
        self,
        *,
        dim: int,
        use_running_average: bool = False,
        momentum: float = 0.9,
        norm_eps: float = 1e-6,
        min_var: float = 1e-2,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.dim = dim
        self.use_running_average = use_running_average
        self.momentum = momentum
        self.norm_eps = norm_eps
        self.min_var = min_var
        self.dtype = dtype
        spatial_dim = dim - self._time_dims

        # The bias is a spatial tangent vector at the origin; its lift has time coordinate 0.
        self.bias = nnx.Param(jnp.zeros((spatial_dim,), dtype=param_dtype))  # GyroBN "shift" (target mean)
        self.gamma = nnx.Param(jnp.ones((), dtype=param_dtype))  # GyroBN "weight" (scale gain)

        # Running statistics (spatial tangent mean at the origin, scalar variance), never below float32:
        # a bfloat16 moving average stops moving once the update falls under its resolution.
        stats_dtype = jnp.promote_types(param_dtype, jnp.float32)
        self.running_mean = nnx.BatchStat(jnp.zeros((spatial_dim,), dtype=stats_dtype))
        self.running_var = nnx.BatchStat(jnp.ones((), dtype=stats_dtype))

    # -- per-manifold hooks --------------------------------------------------------

    def _batch_mean(
        self, manifold: "Hyperboloid | ProperVelocity", x_NF: Float[Array, "N F"], c: Float[Array, ""]
    ) -> Float[Array, "F"]:
        """Estimate the batch mean point. Overridden per manifold."""
        raise NotImplementedError

    def _lower(self, v_F: Float[Array, "F"]) -> Float[Array, "D"]:
        """Ambient tangent-at-origin -> spatial vector (drops the time coordinate)."""
        return v_F[..., self._time_dims :]

    def _lift_points(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        """Points -> hyperboloid points (the identity on the hyperboloid, the exact lift for PV)."""
        raise NotImplementedError

    def _add_bias(
        self,
        manifold: "Hyperboloid | ProperVelocity",
        bias_F: Float[Array, "F"],
        s_ND: Float[Array, "N D"],
        c: Float[Array, ""],
    ) -> Float[Array, "N F"]:
        """``w ⊕ y`` for the bias point ``w`` and points ``y`` given by their spatial parts ``s``."""
        raise NotImplementedError

    # -- forward -------------------------------------------------------------------

    def __call__(
        self,
        x: Float[Array, "... F"],
        c: float,
        *,
        use_running_average: bool | None = None,
        update_running_stats: bool = True,
    ) -> Float[Array, "... F"]:
        """Apply gyrogroup batch normalization to points on the manifold.

        Centers each point with ``(⊖mu) ⊕ x`` (on the hyperboloid, or on PV's exact lift), takes the
        Fréchet variance from the centered radii, scales by ``(gamma / sqrt(var + norm_eps)) ⊗`` and adds
        the bias ``w ⊕``. The variance reads only the spatial part of each centered point, so it equals
        ``frechet_variance`` on the sheet and stays twice differentiable at the origin.

        Parameters
        ----------
        x : Array, shape (..., F)
            Points on the manifold; the last axis is ``dim``.
        c : float
            Curvature (positive).
        use_running_average : bool or None
            Overrides the constructor's setting; None uses it.
        update_running_stats : bool
            If False, a training-mode call leaves the running statistics untouched (default: True). Use
            it to freeze them, or inside a JAX transform that does not carry the module as state (e.g.
            closed over in ``nnx.fori_loop``), where the in-place write raises ``TraceContextError``.
        """
        if use_running_average is None:
            use_running_average = self.use_running_average

        orig_shape = x.shape
        # A wrong width (e.g. a spatial `dim` on the hyperboloid) would otherwise fail deep inside the
        # computation, with a shape error that does not name the cause.
        if orig_shape[-1] != self.dim:
            ambient = " (dim is ambient: spatial + 1 on the hyperboloid)" if self._time_dims else ""
            raise ValueError(f"x must have dim={self.dim} coordinates on its last axis{ambient}, got shape {orig_shape}")
        manifold = self._manifold_cls(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        x_NF = manifold._cast(x.reshape(-1, orig_shape[-1]))  # flatten all leading dims
        c_arr = manifold._cast_c(c)

        if use_running_average:
            mu_F = manifold.expmap_0(manifold.embed_spatial_0(self.running_mean[...]), c_arr)
        else:
            mu_F = self._batch_mean(manifold, x_NF, c_arr)

        # Center: (⊖mu) ⊕ x on the hyperboloid (PV points lifted exactly), spatial part only.
        mu_A = self._lift_points(mu_F[None], c_arr)[0]
        x_NA = self._lift_points(x_NF, c_arr)
        cent_s_ND = jax.vmap(_gyro_difference_spatial, in_axes=(None, 0, None))(mu_A, x_NA, c_arr)
        # The gyro-translation is an isometry: d(mu, x) = d₀((⊖mu) ⊕ x), read with the radius the scaling acts on.
        a_N1, z_sq_N1, z_N1, sq_N1 = _sinh_ray(cent_s_ND, c_arr)

        if use_running_average:
            var = floor_at(self.running_var[...], self.min_var)
        else:
            # d(mu, x)²; not (a/√c)², whose Hessian at a row on the batch mean is 0, not 2I (see _sq_radius)
            var = floor_at(jnp.mean(_sq_radius(a_N1, z_sq_N1, sq_N1, c_arr)), self.min_var)

            if update_running_stats:
                # EMA update (no gradient flow; cast back to the stat storage dtype).
                rm_D = self._lower(manifold.logmap_0(mu_F, c_arr))
                new_mean_D = self.momentum * self.running_mean[...] + (1.0 - self.momentum) * rm_D
                self.running_mean[...] = jax.lax.stop_gradient(new_mean_D).astype(self.running_mean[...].dtype)
                new_var = self.momentum * self.running_var[...] + (1.0 - self.momentum) * var
                self.running_var[...] = jax.lax.stop_gradient(new_var).astype(self.running_var[...].dtype)

        # Scale: (gamma / sqrt(var + norm_eps)) ⊗ x_centered, in the compute dtype (gamma is stored in
        # param_dtype, the running variance in at least float32).
        manifold_cast = manifold._cast
        factor = manifold_cast(self.gamma[...]) / jnp.sqrt(manifold_cast(var) + self.norm_eps)
        scaled_s_ND = _sinh_scale(factor, a_N1, z_sq_N1, z_N1, cent_s_ND)

        # Bias: w ⊕ x_scaled  with  w = expmap_0(lift(bias)).
        bias_F = manifold.expmap_0(manifold.embed_spatial_0(self.bias[...]), c_arr)
        return self._add_bias(manifold, bias_F, scaled_s_ND, c_arr).reshape(orig_shape)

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
    """GyroBN on the hyperboloid.

    Inputs are ambient points ``(..., D+1)``, ``dim = D + 1``. The batch mean is the closed-form
    Lorentz centroid (``hyperboloid_midpoint``), the estimator the ILNN GyroBN reference uses.
    Centering uses ``gyro_difference``, which avoids the large-radius cancellation of an ambient
    inverse Lorentz boost; the bias uses the spatial part of ``Hyperboloid.addition`` and rebuilds
    the time coordinate once.
    """

    _manifold_cls = Hyperboloid
    _time_dims = 1

    def _batch_mean(
        self, manifold: "Hyperboloid | ProperVelocity", x_NF: Float[Array, "N F"], c: Float[Array, ""]
    ) -> Float[Array, "F"]:
        n = x_NF.shape[0]
        weights_1N = jnp.full((1, n), 1.0 / n, dtype=x_NF.dtype)  # uniform centroid
        return hyperboloid_midpoint(x_NF, weights_1N, c)[0]

    def _lift_points(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        return x_NF

    def _add_bias(
        self,
        manifold: "Hyperboloid | ProperVelocity",
        bias_F: Float[Array, "F"],
        s_ND: Float[Array, "N D"],
        c: Float[Array, ""],
    ) -> Float[Array, "N F"]:
        # The boost's spatial part on the scaled points, then the time slot once (no trailing proj).
        out_s_ND = jax.vmap(_addition_spatial, in_axes=(None, 0, None))(bias_F, _with_time_slot(s_ND, c), c)
        return _with_time_slot(out_s_ND, c)


class PVGyroBatchNorm(_GyroBatchNormBase):
    """GyroBN in the proper velocity model.

    Inputs are PV points ``(..., D)``, ``dim = D``. PV coordinates are the spatial part of a
    hyperboloid point, so the batch mean is the Lorentz centroid of ``HyperboloidGyroBatchNorm``,
    taken on the exact lift ``pv_to_hyperboloid`` and mapped back. Centering uses
    ``ProperVelocity.gyro_difference``; the bias uses ``ProperVelocity.addition``.
    """

    _manifold_cls = ProperVelocity
    _time_dims = 0

    def _batch_mean(
        self, manifold: "Hyperboloid | ProperVelocity", x_NF: Float[Array, "N F"], c: Float[Array, ""]
    ) -> Float[Array, "F"]:
        z_NA = jax.vmap(pv_to_hyperboloid, in_axes=(0, None))(x_NF, c)  # exact lift, A = D + 1
        n = x_NF.shape[0]
        weights_1N = jnp.full((1, n), 1.0 / n, dtype=x_NF.dtype)  # uniform centroid
        return hyperboloid_to_pv(hyperboloid_midpoint(z_NA, weights_1N, c)[0], c)

    def _lift_points(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        return jax.vmap(pv_to_hyperboloid, in_axes=(0, None))(x_NF, c)

    def _add_bias(
        self,
        manifold: "Hyperboloid | ProperVelocity",
        bias_F: Float[Array, "F"],
        s_ND: Float[Array, "N D"],
        c: Float[Array, ""],
    ) -> Float[Array, "N F"]:
        # PV's own addition (its proj, the identity, is dropped).
        return jax.vmap(manifold.addition, in_axes=(None, 0, None))(bias_F, s_ND, c)


# Gyro radial RMSNorm


def _rms_factor(
    gamma: Float[Array, ""] | Float[Array, "N 1"], r_N1: Float[Array, "N 1"], eps: float, dtype: DTypeLike
) -> Float[Array, "N 1"]:
    """``gamma / (r + eps)``, formed in the promoted dtype of ``gamma`` and ``r`` and then cast to ``dtype``.

    ``eps`` is the layer's ``norm_eps``. The quotient is promoted against the ``param_dtype`` gain and the factor
    cast to the point's dtype, as ``scalar_mul(gamma / (dist_0(x) + eps), x)`` would do.
    """
    return jnp.asarray(gamma / (r_N1 + eps), dtype=dtype)


def _sinh_ray_rescale(
    x_s_ND: Float[Array, "N D"], gamma: Float[Array, ""] | Float[Array, "N 1"], eps: float, c: Float[Array, ""]
) -> Float[Array, "N D"]:
    """Spatial part of ``(gamma / (d₀(x) + eps)) ⊗ x`` on the hyperboloid and in proper velocity, in one pass.

    Both models share the spatial coordinates ``x_s`` and the radius ``a = √c·d₀(x) = asinh(√c·‖x_s‖)``; the gyro
    scaling by ``f`` maps ``a`` to ``f·a`` (``_sinh_ray``, ``_sinh_scale``). One reduction pair over ``x_s`` and one
    ``asinh`` replace the composition ``dist_0``, ``logmap_0``, ``expmap_0``, ``proj``, which reduced ``x_s`` four to
    five times. The hyperboloid passes its ambient points with the time coordinate set to 0, which the rescale keeps
    at exactly 0.
    """
    a_N1, z_sq_N1, z_N1, _ = _sinh_ray(x_s_ND, c)
    f_N1 = _rms_factor(gamma, a_N1 / jnp.sqrt(c), eps, x_s_ND.dtype)
    return _sinh_scale(f_N1, a_N1, z_sq_N1, z_N1, x_s_ND)


def _tanh_ray_rescale(
    x_ND: Float[Array, "N D"], gamma: Float[Array, ""], eps: float, c: Float[Array, ""]
) -> Float[Array, "N D"]:
    """``(gamma / (d₀(x) + eps)) ⊗ x`` on the Poincaré ball in one pass, clamped to the ball as ``proj`` does.

    ``a = √c·d₀(x)/2 = atanh(√c·‖x‖)`` and the Möbius scaling maps ``a`` to ``f·a``, so the result is
    ``tanh(f·a)/(√c·‖x‖)·x``, the Poincaré ``scalar_mul`` factor (``_scalar_mul_ratio`` with ``tanh``/``atanh``) with
    the closed form on the shared ``a``. One plain sum of squares (``x`` is a ball point, as in ``dist_0`` and
    ``scalar_mul``). The boundary clamp is ``proj``'s (``_clamp_norm``), given the result's squared norm
    ``scale²·‖x‖²`` as a scalar instead of a second reduction over the result.
    """
    sq_N1 = jnp.sum(x_ND**2, axis=-1, keepdims=True)
    sqrt_c = jnp.sqrt(c)
    a_N1 = atanh(sqrt_c * safe_sqrt(sq_N1))  # √c·d₀(x)/2
    f_N1 = _rms_factor(gamma, 2 * a_N1 / sqrt_c, eps, x_ND.dtype)
    z_sq_N1 = c * sq_N1
    z_N1 = jnp.sqrt(_origin_far_c(z_sq_N1, c)) * jnp.sqrt(jnp.where(_origin_series_mask(z_sq_N1), jnp.ones_like(sq_N1), sq_N1))

    def closed_form(f_, z_):
        return tanh(f_ * a_N1) / z_

    scale_N1 = _scalar_mul_ratio(f_N1, z_sq_N1, z_N1, ratio=_tanhc, inverse_series=_artanhc_series, closed_form=closed_form)
    return _clamp_norm(scale_N1 * x_ND, (scale_N1 * scale_N1) * sq_N1, c)


class _GyroRMSNormBase(nnx.Module):
    """Shared gyro radial RMSNorm logic; use the manifold subclasses.

    Parameters
    ----------
    dim : int
        Last axis of an input point: ambient ``D + 1`` on the hyperboloid, ``D`` in PV and on the
        Poincaré ball. An input of another width raises ``ValueError``.
    use_bias : bool
        If True, add a learned gyro bias after the radial rescale (default: False, as Euclidean
        RMSNorm has a gain but no bias).
    norm_eps : float
        The epsilon of ``gamma / (dist_0(x) + norm_eps)`` (default: 1e-6).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: ``jnp.float32``).
    """

    # The model of the points, and the number of leading (time) coordinates that are NOT spatial features.
    _manifold_cls: type[Hyperboloid] | type[ProperVelocity] | type[Poincare]
    _time_dims: int = 0
    # Whether the gyro-bias result is projected again (the Poincaré ball only: its addition clamps from the
    # input reductions, the trailing ``proj`` re-clamps on the result). The hyperboloid's addition rebuilds the
    # time slot itself and PV's ``proj`` is the identity.
    _proj_after_bias: bool = False

    def __init__(
        self,
        *,
        dim: int,
        use_bias: bool = False,
        norm_eps: float = 1e-6,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.dim = dim
        self.use_bias = use_bias
        self.norm_eps = norm_eps
        self.dtype = dtype

        # Learned target geodesic radius (gain).
        self.gamma = nnx.Param(jnp.ones((), dtype=param_dtype))
        if use_bias:
            self.bias = nnx.Param(jnp.zeros((dim - self._time_dims,), dtype=param_dtype))

    def _rescale(self, x_NF: Float[Array, "N F"], c: Float[Array, ""]) -> Float[Array, "N F"]:
        """``(gamma / (dist_0(x) + norm_eps)) ⊗ x`` per row, on the manifold. Overridden per manifold."""
        raise NotImplementedError

    def __call__(self, x: Float[Array, "... F"], c: float) -> Float[Array, "... F"]:
        """Apply gyro radial RMS normalization to points on the manifold.

        Each row is ``(gamma / (dist_0(x) + norm_eps)) ⊗ x``, computed in one pass along the ray of ``x``;
        it equals the composition ``dist_0``, ``scalar_mul``, ``proj`` to rounding, with the same
        derivatives at and near the origin. With ``use_bias`` the result is then gyro-translated by
        ``expmap_0(bias)`` (and projected again on the Poincaré ball).

        Parameters
        ----------
        x : Array, shape (..., F)
            Points on the manifold; the last axis is ``dim``.
        c : float
            Curvature (positive).
        """
        orig_shape = x.shape
        # Without a bias nothing else reads `dim`, so a wrong width (e.g. a spatial
        # tensor where an ambient point with a time slot is expected) would pass silently.
        if orig_shape[-1] != self.dim:
            raise ValueError(f"x must have {self.dim} ambient coordinates on its last axis, got shape {orig_shape}")
        # The compute dtype decides: points and curvature are cast as the manifold's own methods cast them.
        manifold = self._manifold_cls(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        x_NF = manifold._cast(x.reshape(-1, orig_shape[-1]))
        c_arr = manifold._cast_c(c)

        # Per-sample radius normalization: dist_0 -> ~gamma via a single gyro scaling.
        out_NF = self._rescale(x_NF, c_arr)

        if self.use_bias:
            bias_pt_F = manifold.expmap_0(manifold.embed_spatial_0(self.bias[...]), c_arr)
            out_NF = jax.vmap(manifold.addition, in_axes=(None, 0, None))(bias_pt_F, out_NF, c_arr)
            if self._proj_after_bias:
                out_NF = jax.vmap(manifold.proj, in_axes=(0, None))(out_NF, c_arr)
        return out_NF.reshape(orig_shape)


class HyperboloidGyroRMSNorm(_GyroRMSNormBase):
    """Gyro radial RMSNorm on the hyperboloid.

    Inputs are ambient points ``(..., D+1)``, ``dim = D + 1``. A row with a non-finite time coordinate
    comes out NaN in every coordinate.
    """

    _manifold_cls = Hyperboloid
    _time_dims = 1

    def _rescale(self, x_NA: Float[Array, "N A"], c: Float[Array, ""]) -> Float[Array, "N A"]:
        """Spatial part by ``_sinh_ray_rescale``, time slot rebuilt from it on the sheet (as ``expmap_0`` does).

        The time coordinate is zeroed in place, not sliced off: the rescale keeps a zero coordinate at exactly zero and
        the input is read only through its spatial part, as ``dist_0`` and ``logmap_0`` read it. Slicing ``x[:, 1:]``
        gives the same values but a slower backward pass on CPU, because the transposed slice does not fuse.

        A non-finite time coordinate still reaches the output: the gain is ``gamma + 0·x_0`` per row, which is ``gamma``
        exactly for a finite ``x_0`` and NaN for an ``inf`` or NaN one, so such a row comes out NaN instead of as a
        finite point.
        """
        spatial_A = jnp.arange(x_NA.shape[-1]) >= 1
        # Through the gain, not as a `0·x` time slot in the `where` below: that spelling measured slower on CPU.
        gamma_N1 = self.gamma[...] + 0.0 * x_NA[:, :1]  # (N, 1); gamma, or NaN where x_0 is not finite
        out_NA = _sinh_ray_rescale(jnp.where(spatial_A, x_NA, 0.0), gamma_N1, self.norm_eps, c)
        inv_c = jnp.asarray(1.0, dtype=x_NA.dtype) / c
        return jnp.where(spatial_A, out_NA, _time_slot(out_NA, inv_c)[:, None])


class PVGyroRMSNorm(_GyroRMSNormBase):
    """Gyro radial RMSNorm in the proper velocity model.

    Inputs are PV points ``(..., D)``, ``dim = D``.
    """

    _manifold_cls = ProperVelocity

    def _rescale(self, x_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N D"]:
        """``_sinh_ray_rescale``; PV is all of R^D, so nothing is projected."""
        return _sinh_ray_rescale(x_ND, self.gamma[...], self.norm_eps, c)


class PoincareGyroRMSNorm(_GyroRMSNormBase):
    """Gyro radial RMSNorm on the Poincaré ball.

    Inputs are ball points ``(..., D)``, ``dim = D``. It is the per-sample counterpart of the
    tangent-space batch norm ``PoincareBatchNorm2D``.
    """

    _manifold_cls = Poincare
    _proj_after_bias = True

    def _rescale(self, x_ND: Float[Array, "N D"], c: Float[Array, ""]) -> Float[Array, "N D"]:
        """``_tanh_ray_rescale``, clamped to the ball on the scalar norm."""
        return _tanh_ray_rescale(x_ND, self.gamma[...], self.norm_eps, c)
