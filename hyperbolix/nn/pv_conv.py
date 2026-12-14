"""Proper velocity convolution (Chen et al. 2026, Sec. 5.3).

PV is all of ``ℝⁿ``, so concatenating patches is Euclidean concatenation: no beta scaling is
needed, and the outputs stay in the PV model without a tangent-space round trip::

    PV input (optional expmap_0) → zero-padded patches → PVLinear forward → PV output

Dimension key:
  B: batch size
  H: output height        W: output width
  C: channels (in/out)    K: kernel elements (kh*kw)
  N: flattened batch+spatial (B*H*W)
"""

import operator
from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.proper_velocity import ProperVelocity
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import as_pair
from .pv_linear import _pv_fc_forward


class PVConv2D(nnx.Module):
    """Proper velocity 2D convolution: zero-padded patches through the PV fully connected layer.

    Extracts each ``K²·C_in`` patch and maps it to ``C_out`` channels with the ``PVLinear`` forward.
    Unlike ``PoincarePPConv2D``, which returns tangent vectors, the output is in the PV model;
    activations apply directly to it between layers (paper Sec. 5.3).

    Parameters
    ----------
    in_channels : int
        Number of input channels (PV dimension per pixel).
    out_channels : int
        Number of output channels (PV dimension per pixel).
    kernel_size : int or tuple[int, int]
        Size of the convolution kernel.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1).
    padding : str
        ``'SAME'`` or ``'VALID'`` (default: ``'SAME'``).
    input_space : str
        ``'tangent'`` (lifted by ``expmap_0`` first) or ``'manifold'`` (PV points). Static.
    activation : Callable[[Array], Array] | None
        Optional activation inside the outer sinh (paper Eq. 23); default None.
    init_scale : float | None
        Standard deviation of the normal kernel init. ``None`` (the default) is He scaling
        ``sqrt(2 / (kernel_h * kernel_w * in_channels))``, which preserves the variance of stacked
        blocks under ReLU, since for small scores the layer is a Euclidean linear map per patch. The
        bias starts uniform in ``[-1e-3, 1e-3]``, as in the paper's code.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32).

    References
    ----------
    Chen et al. "Proper Velocity Neural Networks." ICLR 2026.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        input_space: str,
        rngs: nnx.Rngs,
        stride: int | tuple[int, int] = 1,
        padding: str = "SAME",
        activation: Callable[[Array], Array] | None = None,
        init_scale: float | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_channels, out_channels = operator.index(in_channels), operator.index(out_channels)
        if padding not in ["SAME", "VALID"]:
            raise ValueError(f"padding must be either 'SAME' or 'VALID', got '{padding}'")
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_space = input_space
        self.padding = padding
        self.activation = activation
        self.dtype = dtype

        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        kernel_h, kernel_w = self.kernel_size
        concat_dim = kernel_h * kernel_w * in_channels

        # A Python float either way: weakly typed, never promotes the kernel.
        std = (2.0 / concat_dim) ** 0.5 if init_scale is None else float(init_scale)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_channels, concat_dim), dtype=param_dtype) * std)
        self.bias = nnx.Param(
            jax.random.uniform(rngs.params(), (out_channels, 1), dtype=param_dtype, minval=-1e-3, maxval=1e-3)
        )

    def __call__(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """Apply the convolution.

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map, PV points or tangent vectors at the origin as set by ``input_space``.
        c : float
            Curvature.

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Feature map in the PV model.
        """
        manifold = ProperVelocity(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        # The compute dtype decides: the patches run in it.
        x = manifold._cast(x)

        if self.input_space == "tangent":
            orig_shape = x.shape
            x_flat_NC = x.reshape(-1, x.shape[-1])  # (B*H*W, C_in)
            x_flat_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_flat_NC, c)
            x = x_flat_NC.reshape(orig_shape)

        # Zero-padded patches, plain concatenation (no beta scaling).
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride

        patches_BHWKC = jax.lax.conv_general_dilated_patches(
            lhs=x,
            filter_shape=(kernel_h, kernel_w),
            window_strides=(stride_h, stride_w),
            padding=self.padding,
            dimension_numbers=("NHWC", "OIHW", "NHWC"),
            # Pinned HIGHEST: the patch extraction is a convolution against a 0/1 filter, a pure copy
            # that TF32 would round to a 10-bit mantissa.
            precision=MATMUL_PRECISION,
        )  # (B, H, W, K²·C_in)

        batch, out_h, out_w, concat_dim = patches_BHWKC.shape

        patches_flat_NKC = patches_BHWKC.reshape(-1, concat_dim)  # (N, K²·C_in)

        # The patches are PV points already: no lift.
        fc_out_NC = _pv_fc_forward(
            patches_flat_NKC,
            self.kernel[...],
            self.bias[...],
            manifold,
            c,
            "manifold",
            self.activation,
        )  # (N, C_out) on PV manifold

        return fc_out_NC.reshape(batch, out_h, out_w, self.out_channels)
