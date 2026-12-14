"""Dropout and normalization on the hyperboloid by the HRC pattern of Hypformer.

Each module applies its Euclidean counterpart to the spatial components and rebuilds the time
coordinate for the output curvature ``c_out`` (``hyperboloid_hrc``).
``HyperboloidFGGBatchNorm`` is the mean-only batch norm of FGG-LNN.

Dimension key
-------------
D : spatial dimension (``dim - 1``)
N : points, flattened over the leading axes

References
----------
Yang et al., "Hypformer: Exploring Efficient Transformer Fully in Hyperbolic Space", KDD 2024 (arXiv:2407.01290).
Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026), Section 4.4.
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from ._helpers import _cast_batchnorm_args_to_input_dtype, _cast_params_to_input_dtype
from .hyperboloid_core import hyperboloid_hrc, spatial_to_hyperboloid


class HyperboloidHRCDropout(nnx.Module):
    """Dropout on the spatial components of hyperboloid points (HRC).

    Parameters
    ----------
    rate : float
        Dropout probability.
    rngs : nnx.Rngs
        Random number generators for dropout.
    deterministic : bool, optional
        If True, no dropout is applied (default: False). Overridable at call time.
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.

    Attributes
    ----------
    dropout : nnx.Dropout
        Flax dropout layer.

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
            Points on the hyperboloid with curvature ``c``.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature; None (the default) keeps ``c``.
        deterministic : bool or None, optional
            If True, no dropout is applied. None (the default) uses the inner ``nnx.Dropout``'s
            setting, which the constructor, ``model.eval()``/``model.train()`` and ``nnx.view`` set.

        Returns
        -------
        y : Array of shape (batch, dim)
            Points on the hyperboloid with curvature ``c_out``.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def drop_fn(z):
            return self.dropout(z, deterministic=deterministic)

        return hyperboloid_hrc(x, drop_fn, c, c_out=c_out, eps=self.eps)


class HyperboloidHRCLayerNorm(nnx.Module):
    """Layer normalization of the spatial components of hyperboloid points (HRC).

    Parameters
    ----------
    dim : int
        Ambient dimension of the points; the ``dim - 1`` spatial coordinates are normalized.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    norm_eps : float, optional
        Epsilon inside the layer norm's ``sqrt(var + norm_eps)`` (default: 1e-5).
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32), cast to the compute dtype; the
        statistics run in at least float32.

    Attributes
    ----------
    ln : nnx.LayerNorm
        Flax layer normalization.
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
        # Scale and bias are cast to the input's dtype, so float32 parameters keep a bfloat16 forward in
        # bfloat16 (Flax's default would promote it). The statistics run in at least float32.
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
            Points on the hyperboloid with curvature ``c``.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature; None (the default) keeps ``c``.

        Returns
        -------
        y : Array of shape (batch, dim)
            Points on the hyperboloid with curvature ``c_out``.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c
        return hyperboloid_hrc(x, self.ln, c, c_out=c_out, eps=self.eps)


class HyperboloidHRCRMSNorm(nnx.Module):
    """RMS normalization of the spatial components of hyperboloid points (HRC).

    The spatial part is mapped to ``x / sqrt(mean(x^2) + norm_eps) * scale``.

    Parameters
    ----------
    dim : int
        Ambient dimension of the points; the ``dim - 1`` spatial coordinates are normalized.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    norm_eps : float, optional
        Epsilon inside ``sqrt(mean(x^2) + norm_eps)`` (default: 1e-6).
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the scale (default: jnp.float32), cast to the compute dtype; the statistic
        runs in at least float32.

    Attributes
    ----------
    rms : nnx.RMSNorm
        Flax RMS normalization.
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
            Points on the hyperboloid with curvature ``c``, or only their spatial components.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature; None (the default) keeps ``c``.
        space_only : bool, optional
            If True, ``x`` is the spatial part of a point; the result equals the full-input path on
            ``concat([x_0, x])`` for any ``x_0`` (HELM's ``LorentzRMSNorm(space_only=True)``)
            (default: False).

        Returns
        -------
        y : Array of shape (batch, dim)
            Points on the hyperboloid with curvature ``c_out``.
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
    """Batch normalization of the spatial components of hyperboloid points (HRC).

    Parameters
    ----------
    dim : int
        Ambient dimension of the points; the ``dim - 1`` spatial coordinates are normalized.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    use_running_average : bool, optional
        If True, normalize with the running statistics instead of the batch statistics
        (default: False). Overridable at call time; ``model.eval()``/``model.train()`` and
        ``nnx.view`` set it, as for ``nnx.BatchNorm``.
    momentum : float, optional
        Momentum of the running statistics (default: 0.99).
    norm_eps : float, optional
        Epsilon inside ``sqrt(var + norm_eps)`` (default: 1e-5).
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32), cast to the compute dtype. The
        running statistics are stored in this dtype promoted to at least float32.

    Attributes
    ----------
    bn : nnx.BatchNorm
        Flax batch normalization.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.nn import HyperboloidHRCBatchNorm
    >>>
    >>> x = jax.vmap(Hyperboloid().proj, in_axes=(0, None))(jnp.ones((4, 65)), 1.0)
    >>> bn = HyperboloidHRCBatchNorm(dim=65, rngs=nnx.Rngs(0))
    >>> y_train = bn(x, 1.0, c_out=2.0, use_running_average=False)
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
        # nnx.BatchNorm creates its running statistics in float32 whatever `param_dtype` says, and NNX
        # casts every assignment back to a Variable's init dtype, so a float64 layer would normalize
        # with float32-rounded statistics. Recreate them in `param_dtype`, but never below float32: a
        # bfloat16 moving average with momentum 0.99 stops moving.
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
            Points on the hyperboloid with curvature ``c``.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature; None (the default) keeps ``c``.
        use_running_average : bool or None, optional
            True normalizes with the running statistics, False with the batch statistics; None (the
            default) uses the constructor's setting.
        update_running_stats : bool, optional
            If False, a training-mode call leaves the running statistics untouched (default: True). Use
            it to freeze them, or inside a JAX transform that does not carry the module as state (e.g.
            closed over in ``nnx.fori_loop``), where the in-place write raises ``TraceContextError``.

        Returns
        -------
        y : Array of shape (batch, dim)
            Points on the hyperboloid with curvature ``c_out``.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def bn_fn(z):
            mode = self.bn.use_running_average if use_running_average is None else use_running_average
            if mode is None or mode:
                # Running statistics, or no mode from the call or the constructor: flax resolves the
                # mode and raises its own error for the latter.
                return self.bn(z, use_running_average=use_running_average)
            # Training mode runs flax's forward on a copy, which takes flax's update of the running
            # statistics. Flax writes them in the storage dtype promoted with the batch statistics' dtype
            # (at least float32); a float64 input would write float64 into float32 Variables, an
            # unsafe-scatter FutureWarning, so the copy holds its statistics in the written dtype.
            bn = nnx.clone(self.bn)
            scale = bn.scale[...] if bn.scale is not None else None
            bias = bn.bias[...] if bn.bias is not None else None
            z_promoted = bn.promote_dtype((z, bn.mean[...], bn.var[...], scale, bias), dtype=bn.dtype)[0]
            batch_stat_dtype = jnp.promote_types(z_promoted.dtype if bn.dtype is None else bn.dtype, jnp.float32)
            for stat in (bn.mean, bn.var):
                write_dtype = jnp.promote_types(stat[...].dtype, batch_stat_dtype)
                if stat[...].dtype != write_dtype:
                    stat.set_value(stat[...].astype(write_dtype))
            y = bn(z, use_running_average=False)
            if update_running_stats:
                for stat, updated in ((self.bn.mean, bn.mean), (self.bn.var, bn.var)):
                    stat[...] = jax.lax.stop_gradient(updated[...].astype(stat[...].dtype))
            return y

        return hyperboloid_hrc(x, bn_fn, c, c_out=c_out, eps=self.eps)


class HyperboloidFGGBatchNorm(nnx.Module):
    """Mean-only batch normalization of FGG-LNN, ``y_s = x_s - E[x_s] + bias`` (HRC).

    It centers without dividing by the variance, whose denominators become exponentially large or
    small in hyperbolic space. Pair it with ``HyperboloidFGGLinear(use_weight_norm=True)``, which
    controls the magnitude; together they replace batch normalization in FGG-LNN networks.

    Parameters
    ----------
    dim : int
        Ambient dimension of the points; the ``dim - 1`` spatial coordinates are centered.
    use_running_average : bool, optional
        If True, center with the running mean instead of the batch mean (default: False).
        Overridable at call time; ``model.eval()``/``model.train()`` and ``nnx.view`` set it.
    momentum : float, optional
        Momentum of the running mean, ``m <- momentum * m + (1 - momentum) * batch_mean``
        (default: 0.99).
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the bias (default: jnp.float32). The running mean is stored in this dtype
        promoted to at least float32, because a bfloat16 running mean stops at about 0.72 to 0.84 of
        a constant batch statistic at the default momentum.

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

        # Explicit storage dtypes: NNX casts assignments back to a Variable's init dtype, and a bare
        # jnp.zeros is float64 under jax_enable_x64.
        self.bias = nnx.Param(jnp.zeros((num_features,), dtype=param_dtype))
        # Never below float32, as HyperboloidHRCBatchNorm's statistics.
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
        """Apply mean-only batch normalization.

        Parameters
        ----------
        x : Array, shape (B, dim) or (B, ..., dim)
            Points on the hyperboloid with curvature ``c``.
        c : float
            Input curvature.
        c_out : float or None, optional
            Output curvature; None (the default) keeps ``c``.
        use_running_average : bool or None, optional
            True centers with the running mean, False with the batch mean, updating the running mean;
            None (the default) uses the constructor's setting.
        update_running_stats : bool, optional
            If False, a training-mode call leaves the running mean untouched (default: True). Use it to
            freeze it, or inside a JAX transform that does not carry the module as state (e.g. closed
            over in ``nnx.fori_loop``), where the in-place write raises ``TraceContextError``.

        Returns
        -------
        Array, same shape as input
            Points on the hyperboloid with curvature ``c_out``.
        """
        if use_running_average is None:
            use_running_average = self.use_running_average
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if c_out is None:  # plain Python branch, static under jit: stay on the input's sheet
            c_out = c

        def mean_only_bn(z):
            # z: spatial components (..., D). The state is cast to the working dtype so a float64 state
            # does not promote a float32 forward.
            bias = self.bias[...].astype(z.dtype)
            if use_running_average:
                mean = self.running_mean[...].astype(z.dtype)
            else:
                z_flat = z.reshape(-1, z.shape[-1])  # (N, D)
                # The batch mean and the EMA run in at least float32, where the EMA's small steps do not
                # round away; the centering uses the mean in z's dtype.
                stat_dtype = jnp.promote_types(z.dtype, jnp.float32)
                batch_mean = jnp.mean(z_flat, axis=0, dtype=stat_dtype)  # (D,)
                mean = batch_mean.astype(z.dtype)

                if update_running_stats:
                    # The explicit cast to the stat's dtype avoids an unsafe-scatter FutureWarning for a
                    # float64 network with a float32 stat. The stop_gradient keeps d(running_mean)/dx =
                    # (1 - momentum)/N out of any loss that also reads the running mean.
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
