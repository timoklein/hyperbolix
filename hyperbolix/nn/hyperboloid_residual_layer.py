"""Lorentzian residual connection (LResNet) as a module with a constrained trainable weight.

References
----------
He, Neil, Menglin Yang, and Rex Ying. "Lorentzian residual neural networks."
Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1. 2025.
"""

import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.utils.curvature import _inv_softplus

from .hyperboloid_core import hyperboloid_residual, hyperboloid_scale


class HyperboloidResidual(nnx.Module):
    """LResNet residual connection with a weight that cannot leave the upper sheet.

    Computes the weighted Lorentzian midpoint of the skip branch ``x`` and the residual branch ``y``,
    optionally followed by LResNet's Eq. 10 rescaling along the geodesic ray from the origin::

        out = hyperboloid_residual(x, y, c, w_y=w_y)
        if scale:
            out = hyperboloid_scale(out, c, gamma=gamma)

    A negative ``w_y`` can make the combination spacelike (NaN) or, below -1, past-directed (a wrong
    point without error), so a trainable ``w_y`` is ``softplus(raw) > 0``; ``gamma`` is constrained
    likewise. The call-time ``weight=`` override is not constrained.

    The forward matches HELM's LResNet for ``w_y >= 0`` (HELM's curvature ``k`` is ``1/c``); its
    ambient input gradients differ only along the hyperboloid normal. HELM's decoder block uses
    ``HyperboloidResidual(scale=True, init_gamma=math.sqrt(dim))`` after each attention and
    feed-forward block.

    Parameters
    ----------
    init_w_y : float, optional
        Initial weight ``w_y`` of the residual branch (default: 1.0); ``>= 0``, and ``> 0`` when
        ``learnable_weight=True``.
    learnable_weight : bool, optional
        If ``True`` (default), ``w_y = softplus(raw)`` is learnable; if ``False`` it is fixed.
    scale : bool, optional
        Apply the Eq. 10 rescaling after the residual (default: ``False``; the paper makes it
        optional, for low-curvature manifolds).
    init_gamma : float, optional
        Initial scaling constant ``gamma > 0`` (default: 2.0, LResNet's CIFAR value). Ignored when
        ``scale=False``.
    learnable_scale : bool, optional
        If ``True``, ``gamma`` is learnable; if ``False`` (default) it is fixed. Ignored when
        ``scale=False``.
    eps : float, optional
        Floor passed to ``hyperboloid_residual`` and ``hyperboloid_scale`` (default: 1e-7).
    scale_parameterization : {"softplus", "exp"}, optional
        A learnable ``gamma`` is ``softplus(raw)`` (default) or ``exp(raw)`` with ``raw`` initialized
        at ``log(init_gamma)`` (HELM's ``learn_scale=True``).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``x`` and ``y`` are cast to it. ``None`` (the default) casts
        neither, and the layer computes in their promoted dtype.
    param_dtype : DTypeLike, optional
        Storage dtype of the learnable raw parameters (default: ``jnp.float32``, also under
        ``jax_enable_x64``).

    Attributes
    ----------
    w_y_raw : nnx.Param or None
        Raw weight when ``learnable_weight=True``, else ``None``.
    gamma_raw : nnx.Param or None
        Raw scaling constant when ``scale and learnable_scale``, else ``None``.
    use_scale : bool
        Whether the Eq. 10 rescaling is applied.

    References
    ----------
    He, Neil, Menglin Yang, and Rex Ying. "Lorentzian residual neural networks."
    Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1. 2025.
    """

    def __init__(
        self,
        *,
        init_w_y: float = 1.0,
        learnable_weight: bool = True,
        scale: bool = False,
        init_gamma: float = 2.0,
        learnable_scale: bool = False,
        eps: float = 1e-7,
        scale_parameterization: Literal["softplus", "exp"] = "softplus",
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if scale_parameterization not in ("softplus", "exp"):
            raise ValueError(
                f"HyperboloidResidual: scale_parameterization must be 'softplus' or 'exp', got {scale_parameterization!r}"
            )
        if init_w_y < 0:
            raise ValueError(f"HyperboloidResidual requires init_w_y >= 0, got {init_w_y}")
        if learnable_weight and init_w_y == 0:
            raise ValueError(
                "HyperboloidResidual with learnable_weight=True requires init_w_y > 0 (softplus cannot represent exactly 0)."
            )
        if init_gamma <= 0:
            raise ValueError(f"HyperboloidResidual requires init_gamma > 0, got {init_gamma}")

        self.use_scale = scale
        self.eps = eps
        self.dtype = dtype
        self.scale_parameterization = scale_parameterization

        # y-weight: learnable nnx.Param (softplus-constrained) when learnable, plain float otherwise.
        if learnable_weight:
            self.w_y_raw = nnx.Param(jnp.array(_inv_softplus(init_w_y), dtype=param_dtype))
            self._w_y = None
        else:
            self.w_y_raw = None
            self._w_y = init_w_y

        # Eq. 10 scaling constant gamma (only consulted when use_scale is True).
        if scale and learnable_scale:
            raw_gamma = _inv_softplus(init_gamma) if scale_parameterization == "softplus" else math.log(init_gamma)
            self.gamma_raw = nnx.Param(jnp.array(raw_gamma, dtype=param_dtype))
            self._gamma = None
        else:
            self.gamma_raw = None
            self._gamma = init_gamma

    def __call__(
        self,
        x: Float[Array, "... dim_plus_1"],
        y: Float[Array, "... dim_plus_1"],
        c: float,
        *,
        weight: float | Float[Array, "..."] | None = None,
    ) -> Float[Array, "... dim_plus_1"]:
        """Apply the residual connection.

        Parameters
        ----------
        x : Array, shape (..., d+1)
            Skip branch on the hyperboloid with curvature ``c``.
        y : Array, shape (..., d+1)
            Residual branch on the hyperboloid with curvature ``c``, weighted by ``w_y``.
        c : float
            Curvature.
        weight : float or Array, optional
            Replaces ``w_y`` for this call, as HELM's ``LResNet.forward(x, y, weight=...)``: a scalar,
            or one weight per point of shape ``x.shape[:-1]`` or ``x.shape[:-1] + (1,)`` (e.g.
            per-token gates). Not constrained.

        Returns
        -------
        Array, shape (..., d+1)
            Points on the hyperboloid with curvature ``c``.
        """
        if self.dtype is not None:
            x, y = x.astype(self.dtype), y.astype(self.dtype)

        # The softplus/exp of a raw parameter runs in the wider of the parameter and input dtypes and is
        # rounded to the input dtype once, so a float32 parameter does not cost a float64 forward digits.
        def widened(raw: jax.Array) -> jax.Array:
            return raw.astype(jnp.promote_types(raw.dtype, x.dtype))

        if weight is not None:
            w_y = weight
        elif self.w_y_raw is None:
            w_y = self._w_y
        else:
            w_y = jax.nn.softplus(widened(self.w_y_raw[...]))
        out = hyperboloid_residual(x, y, c, w_y=jnp.asarray(w_y, dtype=x.dtype), eps=self.eps)

        if self.use_scale:
            if self.gamma_raw is None:
                gamma = self._gamma
            elif self.scale_parameterization == "softplus":
                gamma = jax.nn.softplus(widened(self.gamma_raw[...]))
            else:
                gamma = jnp.exp(widened(self.gamma_raw[...]))
            out = hyperboloid_scale(out, c, gamma=jnp.asarray(gamma, dtype=x.dtype), eps=self.eps)

        return out
