"""Proper Velocity convolutional layers for JAX/Flax NNX.

Implements the PV convolution from Chen et al. 2026, Sec 5.3. PV's unconstrained
``ℝⁿ`` nature makes this simpler than the Poincaré analogue: patch concatenation
coincides with Euclidean concatenation, so no beta-scaling step is required, and
outputs can stay on the PV manifold without a tangent-space round-trip.

Computation flow:

    pv_input (optional expmap_0) → conv_general_dilated_patches (zero-padded)
                                 → raw concat → PVLinear FC → pv_output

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
    """
    Hyperbolic 2D Convolutional Layer for the Proper Velocity model.

    Implements Chen et al. 2026, Sec 5.3. Because PV's geometry is unconstrained
    (``ℝⁿ``), patch concatenation coincides with Euclidean concatenation — no
    beta-scaling step is required (unlike ``PoincarePPConv2D``). The layer
    returns points on the PV manifold; between conv layers, activations can be
    applied directly in PV space (paper Sec 5.3 "Activation").

    Computation steps:
        1) Optionally lift tangent-space input to the PV manifold via ``expmap_0``.
        2) Extract patches with zero-padding via ``jax.lax.conv_general_dilated_patches``.
        3) Flatten batch x spatial dimensions.
        4) Apply the PV FC forward (``_pv_fc_forward``, shared with ``PVLinear``).
        5) Reshape back to spatial output.

    Parameters
    ----------
    in_channels : int
        Number of input channels (PV dimension per pixel).
    out_channels : int
        Number of output channels (PV dimension per pixel).
    kernel_size : int or tuple[int, int]
        Size of the convolutional kernel.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1).
    padding : str
        Padding mode, either 'SAME' or 'VALID' (default: 'SAME').
    input_space : str
        Type of the input tensor, either 'tangent' or 'manifold'.
        Note: This is a static configuration — changing it after initialization
        requires recompilation.
    activation : Callable[[Array], Array] | None
        Optional activation applied inside the outer sinh (paper Eq. 23). Default None.
    init_scale : float | None
        Standard deviation for the Gaussian kernel init. If ``None`` (default),
        uses He scaling ``sqrt(2 / (kernel_h * kernel_w * in_channels))`` so
        stacked conv blocks preserve variance under ReLU (for small MLR
        arguments the PV output reduces to an Euclidean linear map per patch,
        so standard He analysis applies).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    Output Space:
        Unlike ``PoincarePPConv2D`` (which returns tangent space), this layer
        returns points on the PV manifold. Between conv layers, apply activations
        directly on the PV features — no expmap_0/logmap_0 round-trips needed.

    JIT Compatibility:
        Configuration parameters (padding, input_space, activation) are
        treated as static and are baked into the compiled function.

    Dimension math:
        - patch extraction: (H, W, C_in) → (oh, ow, K²·C_in)
        - PV FC: in_dim = K²·C_in, out_dim = C_out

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

        # Kernel init: He(fan_in) by default so deep conv stacks preserve
        # variance under ReLU. Bias init is uniform U(-1e-3, 1e-3), matching
        # the paper reference.
        # A Python float either way: weakly typed, never promotes the kernel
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
        """
        Forward pass through the PV convolutional layer.

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map. PV manifold points or tangent-space vectors at the
            origin, depending on ``input_space``.
        c : float
            Manifold curvature.

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Output feature map on the PV manifold.
        """
        manifold = ProperVelocity(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        # The compute dtype decides: the patches run in it.
        x = manifold._cast(x)

        # Step 1: Optionally lift tangent-space input to the PV manifold.
        if self.input_space == "tangent":
            orig_shape = x.shape
            x_flat_NC = x.reshape(-1, x.shape[-1])  # (B*H*W, C_in)
            x_flat_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_flat_NC, c)
            x = x_flat_NC.reshape(orig_shape)

        # Step 2: Extract patches with zero-padding (raw concat — no beta scaling).
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride

        patches_BHWKC = jax.lax.conv_general_dilated_patches(
            lhs=x,
            filter_shape=(kernel_h, kernel_w),
            window_strides=(stride_h, stride_w),
            padding=self.padding,
            dimension_numbers=("NHWC", "OIHW", "NHWC"),
            # Pinned HIGHEST: XLA implements the patch extraction as a convolution against a
            # 0/1 filter, so this is a pure data copy — under TF32 it would round every input
            # value to a 10-bit mantissa before the layer's own GEMM ever sees it, for nothing.
            precision=MATMUL_PRECISION,
        )  # (B, H, W, K²·C_in)

        batch, out_h, out_w, concat_dim = patches_BHWKC.shape

        # Step 3: Flatten batch x spatial dims for the FC.
        patches_flat_NKC = patches_BHWKC.reshape(-1, concat_dim)  # (N, K²·C_in)

        # Step 4: PV FC — input is already on the PV manifold (no extra lift).
        fc_out_NC = _pv_fc_forward(
            patches_flat_NKC,
            self.kernel[...],
            self.bias[...],
            manifold,
            c,
            "manifold",
            self.activation,
        )  # (N, C_out) on PV manifold

        # Step 5: Reshape to spatial output.
        return fc_out_NC.reshape(batch, out_h, out_w, self.out_channels)
