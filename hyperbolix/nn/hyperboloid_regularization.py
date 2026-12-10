"""Hyperbolic regularization modules using HRC from Hypformer.

This module contains NNX regularization layers (Dropout, LayerNorm, BatchNorm) that
use the Hyperbolic Regularization Component (HRC) pattern with curvature-change support.

For the core HRC function, see hyperboloid_core module.
For activation functions using HRC, see hyperboloid_activations module.
For the Hyperbolic Transformation Component (HTC), see hyperboloid_linear module.

Key components:
- HyperboloidHRCDropout: Hyperbolic dropout with curvature change
- HyperboloidHRCLayerNorm: Hyperbolic layer normalization with curvature change
- HyperboloidHRCRMSNorm: Hyperbolic RMS normalization with curvature change
- HyperboloidHRCBatchNorm: Hyperbolic batch normalization with curvature change
- HyperboloidFGGBatchNorm: Mean-only batch normalization for FGG-LNN (no variance division)

References
----------
Yang et al., "Hypformer: Exploring Efficient Transformer Fully in
Hyperbolic Space", 2025.
Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026), Section 4.4.
Salimans & Kingma "Weight Normalization" (2016).
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from ._helpers import _cast_batchnorm_args_to_input_dtype, _cast_params_to_input_dtype
from .hyperboloid_core import hyperboloid_hrc, spatial_to_hyperboloid

# Flax NNX Modules


class HyperboloidHRCDropout(nnx.Module):
    """Hyperbolic Regularization Component with dropout.

    Applies dropout to spatial components of hyperboloid points, then reconstructs
    the time component for the output curvature.

    Parameters
    ----------
    rate : float
        Dropout probability (fraction of units to drop).
    rngs : nnx.Rngs
        Random number generators for dropout.
    deterministic : bool, optional
        If True, no dropout is applied (default: False). Overridable at call time.
    eps : float, optional
        Small value for numerical stability (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.

    Attributes
    ----------
    dropout : nnx.Dropout
        Flax dropout layer.
    eps : float
        Numerical stability parameter.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn import HyperboloidHRCDropout
    >>>
    >>> x = jax.vmap(Hyperboloid().proj, in_axes=(0, None))(jnp.ones((4, 65)), 1.0)
    >>> dropout = HyperboloidHRCDropout(rate=0.1, rngs=nnx.Rngs(dropout=42))
    >>> y = dropout(x, 1.0, c_out=1.0, deterministic=False)
    """

    def __init__(
        self,
        *,
        rate: float,
        rngs: nnx.Rngs,
        deterministic: bool = False,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
    ):
        self.dropout = nnx.Dropout(rate, deterministic=deterministic, rngs=rngs)
        self.eps = eps
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "batch dim"],
        c: float,
        *,
        c_out: float | None = None,
        deterministic: bool | None = None,
    ) -> Float[Array, "batch dim"]:
        """Apply HRC dropout.

        Parameters
        ----------
        x : Array of shape (batch, dim)
            Input points on hyperboloid with curvature c.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature. None (the default) means the same as ``c``, so the output
            stays on the input's sheet.
        deterministic : bool or None, optional
            If True, no dropout is applied (for evaluation mode). None uses the
            inner ``nnx.Dropout``'s setting, which the constructor sets and
            ``model.eval()`` / ``model.train()`` / ``nnx.view`` change (default: None).

        Returns
        -------
        y : Array of shape (batch, dim)
            Output points on hyperboloid with curvature c_out.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def drop_fn(z):
            return self.dropout(z, deterministic=deterministic)

        return hyperboloid_hrc(x, drop_fn, c, c_out=c_out, eps=self.eps)


class HyperboloidHRCLayerNorm(nnx.Module):
    """Hyperbolic Regularization Component with layer normalization.

    Applies layer normalization to spatial components of hyperboloid points,
    then reconstructs the time component for the output curvature.

    Parameters
    ----------
    dim : int
        Ambient dimension of the points (time coordinate included); the ``dim - 1``
        spatial coordinates are normalized.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    norm_eps : float, optional
        Epsilon inside the layer norm's ``sqrt(var + norm_eps)`` (default: 1e-5).
    eps : float, optional
        Small value for numerical stability in HRC (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The parameters are
        cast to the compute dtype; the statistics run in at least float32.

    Attributes
    ----------
    ln : nnx.LayerNorm
        Flax layer normalization.
    eps : float
        Numerical stability parameter for HRC.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn import HyperboloidHRCLayerNorm
    >>>
    >>> x = jax.vmap(Hyperboloid().proj, in_axes=(0, None))(jnp.ones((4, 65)), 1.0)
    >>> ln = HyperboloidHRCLayerNorm(dim=65, rngs=nnx.Rngs(0))
    >>> y = ln(x, 1.0, c_out=2.0)
    """

    def __init__(
        self,
        *,
        dim: int,
        rngs: nnx.Rngs,
        norm_eps: float = 1e-5,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # The scale and bias are cast to the input's dtype, so float32 parameters keep a bfloat16
        # forward in bfloat16 and float64 ones a float32 forward in float32 (Flax's default promoted
        # both). The statistics are computed in at least float32 either way.
        self.ln = nnx.LayerNorm(
            dim - 1, epsilon=norm_eps, param_dtype=param_dtype, promote_dtype=_cast_params_to_input_dtype, rngs=rngs
        )
        self.eps = eps
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "batch dim"],
        c: float,
        *,
        c_out: float | None = None,
    ) -> Float[Array, "batch dim"]:
        """Apply HRC layer normalization.

        Parameters
        ----------
        x : Array of shape (batch, dim)
            Input points on hyperboloid with curvature c.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature. None (the default) means the same as ``c``, so the output
            stays on the input's sheet.

        Returns
        -------
        y : Array of shape (batch, dim)
            Output points on hyperboloid with curvature c_out.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c
        return hyperboloid_hrc(x, self.ln, c, c_out=c_out, eps=self.eps)


class HyperboloidHRCRMSNorm(nnx.Module):
    """Hyperbolic Regularization Component with RMS normalization.

    Applies RMS normalization to spatial components of hyperboloid points,
    then reconstructs the time component for the output curvature. RMSNorm
    is a simpler and faster variant of LayerNorm that only normalizes by
    the root mean square without centering.

    Parameters
    ----------
    dim : int
        Ambient dimension of the points (time coordinate included); the ``dim - 1``
        spatial coordinates are normalized.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    norm_eps : float, optional
        Epsilon inside the RMS norm's ``sqrt(mean(x^2) + norm_eps)`` (default: 1e-6).
    eps : float, optional
        Small value for numerical stability in HRC (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The scale is cast to
        the compute dtype; the statistic runs in at least float32.

    Attributes
    ----------
    rms : nnx.RMSNorm
        Flax RMS normalization.
    eps : float
        Numerical stability parameter for HRC.

    Notes
    -----
    RMSNorm Formula:
        y = x / RMS(x) * scale, where RMS(x) = sqrt(mean(x^2) + norm_eps)

    RMSNorm is more efficient than LayerNorm as it skips mean subtraction
    and is commonly used in modern transformers (e.g., LLaMA, GPT-NeoX).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn import HyperboloidHRCRMSNorm
    >>>
    >>> x = jax.vmap(Hyperboloid().proj, in_axes=(0, None))(jnp.ones((4, 65)), 1.0)
    >>> rms = HyperboloidHRCRMSNorm(dim=65, rngs=nnx.Rngs(0))
    >>> y = rms(x, 1.0, c_out=2.0)
    """

    def __init__(
        self,
        *,
        dim: int,
        rngs: nnx.Rngs,
        norm_eps: float = 1e-6,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # The scale is cast to the input's dtype (see HyperboloidHRCLayerNorm).
        self.rms = nnx.RMSNorm(
            dim - 1, epsilon=norm_eps, param_dtype=param_dtype, promote_dtype=_cast_params_to_input_dtype, rngs=rngs
        )
        self.eps = eps
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "batch dim"] | Float[Array, "batch dim_minus_1"],
        c: float,
        *,
        c_out: float | None = None,
        space_only: bool = False,
    ) -> Float[Array, "batch dim"]:
        """Apply HRC RMS normalization.

        Parameters
        ----------
        x : Array of shape (batch, dim), or (batch, dim - 1) if space_only
            Input points on hyperboloid with curvature c, or only their
            spatial components when ``space_only=True``.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature. None (the default) means the same as ``c``, so the output
            stays on the input's sheet.
        space_only : bool, optional
            If True, ``x`` is the spatial part ``(..., dim - 1)`` of a point
            (no time coordinate); it is normalized, scaled by ``sqrt(c / c_out)``
            and given a time coordinate for ``c_out``, the same result as the
            full-input path on ``concat([x_0, x])`` for any ``x_0`` (HELM
            ``LorentzRMSNorm(space_only=True)``) (default: False).

        Returns
        -------
        y : Array of shape (batch, dim)
            Output points on hyperboloid with curvature c_out.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c
        if space_only:
            # hyperboloid_hrc's tail on an input that is already spatial: the time coordinate is never read.
            return spatial_to_hyperboloid(self.rms(x), c, c_out=c_out, eps=self.eps)  # (..., D+1)
        return hyperboloid_hrc(x, self.rms, c, c_out=c_out, eps=self.eps)


class HyperboloidHRCBatchNorm(nnx.Module):
    """Hyperbolic Regularization Component with batch normalization.

    Applies batch normalization to spatial components of hyperboloid points,
    then reconstructs the time component for the output curvature.

    Parameters
    ----------
    dim : int
        Ambient dimension of the points (time coordinate included); the ``dim - 1``
        spatial coordinates are normalized.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    use_running_average : bool, optional
        If True, normalize with the running statistics instead of the batch statistics
        (default: False, training mode). Overridable at call time; ``model.eval()`` /
        ``model.train()`` and ``nnx.view`` set it, as for ``nnx.BatchNorm``.
    momentum : float, optional
        Momentum for running statistics (default: 0.99).
    norm_eps : float, optional
        Epsilon inside the batch norm's ``sqrt(var + norm_eps)`` (default: 1e-5).
    eps : float, optional
        Small value for numerical stability in HRC (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The running mean and
        variance are stored in the same dtype, and in float32 for half-precision parameters.
        Scale and bias are cast to the compute dtype; the batch and running statistics enter in
        at least float32.

    Attributes
    ----------
    bn : nnx.BatchNorm
        Flax batch normalization.
    eps : float
        Numerical stability parameter for HRC.

    Notes
    -----
    Training vs Evaluation Mode:
        During training (use_running_average=False), batch norm computes statistics
        from the current batch and updates running averages. During evaluation
        (use_running_average=True), it uses the accumulated running statistics.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn import HyperboloidHRCBatchNorm
    >>>
    >>> x = jax.vmap(Hyperboloid().proj, in_axes=(0, None))(jnp.ones((4, 65)), 1.0)
    >>>
    >>> # Create batch norm layer
    >>> bn = HyperboloidHRCBatchNorm(dim=65, rngs=nnx.Rngs(0))
    >>>
    >>> # Training mode
    >>> y_train = bn(x, 1.0, c_out=2.0, use_running_average=False)
    >>>
    >>> # Evaluation mode
    >>> y_eval = bn(x, 1.0, c_out=2.0, use_running_average=True)
    """

    def __init__(
        self,
        *,
        dim: int,
        rngs: nnx.Rngs,
        use_running_average: bool = False,
        momentum: float = 0.99,
        norm_eps: float = 1e-5,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        num_features = dim - 1  # the spatial coordinates are normalized
        self.bn = nnx.BatchNorm(
            num_features,
            use_running_average=use_running_average,
            momentum=momentum,
            epsilon=norm_eps,
            param_dtype=param_dtype,
            # Scale and bias in the input's dtype (see HyperboloidHRCLayerNorm), the running
            # statistics in at least float32, so an eval step normalizes with the float32 statistics.
            promote_dtype=_cast_batchnorm_args_to_input_dtype,
            rngs=rngs,
        )
        # nnx.BatchNorm creates its running statistics in float32 whatever `param_dtype` says, and
        # NNX casts every assignment back to a Variable's init dtype. A float64 layer would then
        # store, and in eval mode normalize with, float32-rounded statistics. Recreate them in
        # `param_dtype`, but never below float32: Flax computes the batch statistics in at least
        # float32, and a bfloat16 moving average with momentum 0.99 would stop moving. The values
        # are the same; for float32 and half-precision parameters nothing changes.
        stats_dtype = jnp.promote_types(param_dtype, jnp.float32)
        self.bn.mean = nnx.BatchStat(jnp.zeros((num_features,), dtype=stats_dtype))
        self.bn.var = nnx.BatchStat(jnp.ones((num_features,), dtype=stats_dtype))
        self.eps = eps
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "batch dim"],
        c: float,
        *,
        c_out: float | None = None,
        use_running_average: bool | None = None,
        update_running_stats: bool = True,
    ) -> Float[Array, "batch dim"]:
        """Apply HRC batch normalization.

        Parameters
        ----------
        x : Array of shape (batch, dim)
            Input points on hyperboloid with curvature c.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature. None (the default) means the same as ``c``, so the output
            stays on the input's sheet.
        use_running_average : bool or None, optional
            If True, use running statistics (eval mode).
            If False, use batch statistics (train mode).
            If None, use the constructor's setting (default: None).
        update_running_stats : bool, optional
            If False, a training-mode call normalizes with the batch statistics but leaves the
            running statistics untouched; ignored when the running statistics are used
            (default: True). Use it to freeze the statistics while training, or where the module
            is called inside a JAX transform that does not carry it as state (e.g. closed over
            in ``nnx.fori_loop``), where the in-place write raises flax's ``TraceContextError``.

        Returns
        -------
        y : Array of shape (batch, dim)
            Output points on hyperboloid with curvature c_out.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def bn_fn(z):
            use_avg = self.bn.use_running_average if use_running_average is None else use_running_average
            if use_avg:
                return self.bn(z, use_running_average=True)
            # Training mode: match nnx.BatchNorm's statistics and normalization, and cast the
            # running-stat EMA updates explicitly back to each BatchStat's storage dtype.
            # Calling nnx.BatchNorm.__call__ directly with float64 input and default float32
            # param_dtype triggers JAX's unsafe-scatter FutureWarning on the BatchStat write-back.
            scale = self.bn.scale[...] if self.bn.scale is not None else None
            bias = self.bn.bias[...] if self.bn.bias is not None else None
            z_c, _, _, scale_c, bias_c = _cast_batchnorm_args_to_input_dtype(
                (z, self.bn.mean[...], self.bn.var[...], scale, bias)
            )
            reduction_axes = tuple(range(z_c.ndim - 1))
            stat_dtype = jnp.promote_types(z_c.dtype, jnp.float32)
            z_stat = jnp.asarray(z_c, stat_dtype)
            batch_mean = jnp.mean(z_stat, axis=reduction_axes)
            if self.bn.use_fast_variance:
                batch_var = jnp.maximum(0.0, jnp.mean(jnp.square(z_stat), axis=reduction_axes) - jnp.square(batch_mean))
            else:
                batch_var = jnp.mean(
                    jnp.square(z_stat - jnp.expand_dims(batch_mean, reduction_axes)),
                    axis=reduction_axes,
                )
            if update_running_stats:
                mean_old = self.bn.mean[...]
                var_old = self.bn.var[...]
                new_mean = self.bn.momentum * mean_old + (1.0 - self.bn.momentum) * batch_mean
                new_var = self.bn.momentum * var_old + (1.0 - self.bn.momentum) * batch_var
                self.bn.mean[...] = jax.lax.stop_gradient(new_mean.astype(mean_old.dtype))
                self.bn.var[...] = jax.lax.stop_gradient(new_var.astype(var_old.dtype))
            stats_shape = (1,) * (z_c.ndim - 1) + (z_c.shape[-1],)
            y = z_c - batch_mean.reshape(stats_shape)
            mul = jax.lax.rsqrt(batch_var.reshape(stats_shape) + self.bn.epsilon)
            if scale_c is not None:
                mul = mul * scale_c.reshape(stats_shape)
            y = y * mul
            if bias_c is not None:
                y = y + bias_c.reshape(stats_shape)
            return jnp.asarray(y, z_c.dtype)

        return hyperboloid_hrc(x, bn_fn, c, c_out=c_out, eps=self.eps)


class HyperboloidFGGBatchNorm(nnx.Module):
    """Mean-only batch normalization for FGG-LNN layers.

    Subtracts the batch mean from spatial components without dividing by variance,
    then adds a learnable bias. This avoids the instability that standard BatchNorm
    causes in hyperbolic space (exponentially large/small variance denominators)
    while still centering activations for stable training.

    Designed to pair with weight normalization (``HyperboloidFGGLinear(use_weight_norm=True)``),
    which handles magnitude control. Together they replace standard BatchNorm in
    fully hyperbolic FGG-LNN networks.

    Formula (applied to spatial components via HRC):
        ``y = x - E[x] + bias``

    Parameters
    ----------
    dim : int
        Ambient dimension of the points (time coordinate included); the ``dim - 1``
        spatial coordinates are centered.
    use_running_average : bool, optional
        If True, center with the running mean instead of the batch mean
        (default: False). Overridable at call time; ``model.eval()`` /
        ``model.train()`` and ``nnx.view`` set it, as for ``nnx.BatchNorm``.
    momentum : float, optional
        Exponential moving average momentum for running mean (default: 0.99).
        Update: ``running_mean = momentum * running_mean + (1 - momentum) * batch_mean``.
    eps : float, optional
        Numerical stability floor for HRC time reconstruction (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the learnable bias and the running mean (default: jnp.float32). The
        running mean is stored in float32 for half-precision parameters: its EMA steps
        ``(1 - momentum) * (batch_mean - running_mean)`` round away in bfloat16 (at the default
        momentum, a bfloat16 running mean stops at about 0.72 to 0.84 of a constant batch
        statistic, depending on the statistic's magnitude).

    References
    ----------
    Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026), §4.4.
    Salimans & Kingma "Weight Normalization" (2016).
    """

    def __init__(
        self,
        *,
        dim: int,
        use_running_average: bool = False,
        momentum: float = 0.99,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        self.dim = dim
        self.use_running_average = use_running_average
        self.momentum = momentum
        self.eps = eps
        self.dtype = dtype
        num_features = dim - 1  # the spatial coordinates are centered

        # Pin the bias/running-mean storage dtype. NNX casts assignments back
        # to a Variable's init dtype, so a float64 init (which a bare
        # jnp.zeros becomes under global jax_enable_x64) would persist float64
        # state regardless of the working precision. Defaulting to float32
        # matches the library-wide param_dtype convention; pass
        # param_dtype=jnp.float64 for a fully float64 network.
        # Learnable bias (shift after centering)
        self.bias = nnx.Param(jnp.zeros((num_features,), dtype=param_dtype))
        # Running mean for eval mode, never below float32 (as HyperboloidHRCBatchNorm's statistics):
        # float32 and float64 parameters keep their dtype.
        self.running_mean = nnx.BatchStat(jnp.zeros((num_features,), dtype=jnp.promote_types(param_dtype, jnp.float32)))

    def __call__(
        self,
        x: Float[Array, "batch dim"],
        c: float,
        *,
        c_out: float | None = None,
        use_running_average: bool | None = None,
        update_running_stats: bool = True,
    ) -> Float[Array, "batch dim"]:
        """Apply mean-only batch normalization via HRC.

        Parameters
        ----------
        x : Array, shape (B, dim) or (B, ..., dim)
            Input points on hyperboloid with curvature ``c``.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature. None (the default) means the same as ``c``, so the output
            stays on the input's sheet.
        use_running_average : bool or None, optional
            If True, use running mean (eval mode). If False, compute from
            batch and update running mean (train mode). None uses the
            constructor value (default: None).
        update_running_stats : bool, optional
            If False, a training-mode call centers with the batch mean but leaves the running
            mean untouched; ignored when the running mean is used (default: True). Use it to
            freeze the statistics while training, or where the module is called inside a JAX
            transform that does not carry it as state (e.g. closed over in ``nnx.fori_loop``),
            where the in-place write raises flax's ``TraceContextError``.

        Returns
        -------
        Array, same shape as input
            Points on hyperboloid with curvature ``c_out``.
        """
        # Resolve use_running_average: call-time > constructor
        if use_running_average is None:
            use_running_average = self.use_running_average
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def mean_only_bn(z):
            # z: spatial components, shape (..., D). Cast state to the working
            # dtype so float64 bias/running-mean (from global jax_enable_x64)
            # don't promote the float32 computation or persist as float64 state.
            bias = self.bias[...].astype(z.dtype)
            if use_running_average:
                mean = self.running_mean[...].astype(z.dtype)
            else:
                # Compute mean over all dims except the last (feature) dim
                # Flatten leading dims for mean computation
                z_flat = z.reshape(-1, z.shape[-1])  # (N, D)
                # The batch mean and the EMA run in the working dtype promoted to at least float32:
                # float32 and float64 inputs keep their own dtype, as before; in bfloat16 the
                # EMA's small steps would round away. The centering uses the mean in z's dtype.
                stat_dtype = jnp.promote_types(z.dtype, jnp.float32)
                batch_mean = jnp.mean(z_flat, axis=0, dtype=stat_dtype)  # (D,)
                mean = batch_mean.astype(z.dtype)

                if update_running_stats:
                    # Update running mean (EMA), then cast explicitly to the stat's own dtype: NNX
                    # casts assignments back to the Variable's init dtype anyway, and doing it
                    # explicitly avoids an unsafe-scatter FutureWarning when a float64 network
                    # feeds the default float32 stat. The running mean is state, not a function of
                    # this step's input: without the stop_gradient, d(running_mean)/dx =
                    # (1 - momentum)/N reached the gradient of any loss that also read it.
                    rm = self.running_mean[...]
                    new_rm = self.momentum * rm.astype(stat_dtype) + (1.0 - self.momentum) * batch_mean
                    self.running_mean[...] = jax.lax.stop_gradient(new_rm.astype(rm.dtype))

            return z - mean + bias

        return hyperboloid_hrc(x, mean_only_bn, c, c_out=c_out, eps=self.eps)

    def set_view(self, use_running_average: bool | None = None):
        """Set the eval/train mode for ``nnx.view``, as ``nnx.BatchNorm.set_view``.

        Parameters
        ----------
        use_running_average : bool or None, optional
            If True, center with the running mean. None leaves it unchanged.
        """
        if use_running_average is not None:
            self.use_running_average = use_running_average
