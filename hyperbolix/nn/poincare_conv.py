"""Poincaré ball convolutional layers for JAX/Flax NNX.

Implements Poincaré convolution following the Poincaré ResNet architecture
(van Spengler et al. 2023). By design, the layer operates in tangent space
between layers for numerical stability:

    tangent input → beta-scale → unfold patches → expmap_0 → HNN++ FC → logmap_0 → tangent output

The expmap_0 and logmap_0 steps are evaluated in closed form on the tangent vectors, so the
ball point is never formed: in float32 that round trip capped both the patch vector and the
output at the ball's ceiling (``√c‖·‖ ≈ 6.32`` at c = 1) with a zero radial gradient.

This avoids the numerically unstable logmap_0 round-trips in beta_concat
that cause NaN when points approach the Poincaré ball boundary.

Dimension key:
  B: batch size
  H: output height        W: output width
  C: channels (in/out)    K: kernel elements (kh*kw)
  N: flattened batch+spatial (B*H*W)
"""

import operator

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.poincare import Poincare, beta_concat_scale
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import as_pair, init_dtype, normal_rows_of_norm
from .poincare_linear import _poincare_pp_forward


class PoincarePPConv2D(nnx.Module):
    """
    Hyperbolic 2D Convolutional Layer for Poincaré ball model.

    This layer implements hyperbolic convolution following the Poincaré ResNet
    (van Spengler et al. 2023) approach: beta-scaling in tangent space,
    patch extraction, expmap to manifold, HNN++ fully-connected, logmap back
    to tangent space.

    The layer operates in tangent space internally and returns tangent-space
    output by design for numerical stability. This avoids the numerically
    unstable logmap_0 round-trips that cause NaN gradients when points
    approach the Poincaré ball boundary.

    Computation steps:
        1) Map to tangent space if input is on manifold
        2) Scale tangent vectors by beta function ratio (beta-concatenation scaling)
        3) Extract patches via im2col (zero-padding in tangent space)
        4) Apply the HNN++ fully-connected layer to the patch vectors mapped to the manifold via
           expmap_0, and map its output back to tangent space via logmap_0 — both maps evaluated
           in closed form on the tangent vectors, without forming the ball points

    Parameters
    ----------
    in_channels : int
        Number of input channels (Poincaré ball dimension per pixel)
    out_channels : int
        Number of output channels (Poincaré ball dimension per pixel)
    kernel_size : int or tuple[int, int]
        Size of the convolutional kernel
    input_space : str
        Type of the input tensor, either ``"tangent"`` or ``"manifold"``. Static: changing it after
        initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1)
    padding : str
        Padding mode, either 'SAME' or 'VALID' (default: 'SAME')
    init : str
        Kernel init scheme (default: ``"identity"``).
        ``"identity"`` initializes the linear sublayer weights as ``1/2 · eye(C_out, K²·C_in)``,
        as the reference implementation does (``0.5 * torch.eye`` over the ``nn.Unfold`` patch
        vector in HELM's ``hypercore/nn/conv/poincare_convolution.py``). This is not an identity
        map on the channels. The patch vector is channel-major: entry ``c·K² + k`` is input
        channel ``c`` at kernel offset ``k`` (offsets row-major), so output channel ``j`` reads
        input channel ``j // K²`` at offset ``j mod K²``. With ``C_out ≤ K²`` every output channel
        reads input channel 0, each at a different offset, and input channels 1 and up start with
        zero weight; output channels ``j ≥ K²·C_in`` start with all-zero weights. The 1/2 factor
        compensates for the factor of 2 inside the HNN++ distance formula. ``"row_norm"``: rows of
        norm exactly 1/2 with uniformly distributed directions, the default of
        :class:`PoincarePPLinear`. ``"fan_in"``: normal weights with standard deviation
        ``1/sqrt(K²·C_in)``.
    init_scale : float or None
        Overrides the scheme's scale: the diagonal value of ``"identity"``, the row norm of
        ``"row_norm"``, the standard deviation of ``"fan_in"`` (default: None, the scheme's own).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    Output Space:
        This layer always returns tangent-space output by design for stability.
        Between conv layers, use standard activations (e.g., jax.nn.relu) directly
        on the tangent-space features. Use expmap_0 to map back to the manifold
        only when needed (e.g., before the classification head).

    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (padding, input_space)
        are treated as static and will be baked into the compiled function.

    Dimension math:
        - beta-scaling + patch extraction: (H, W, C_in) → (oh, ow, K^2 * C_in)
        - HNN++ linear: in_dim = K^2 * C_in, out_dim = C_out

    References
    ----------
    Shimizu et al. "Hyperbolic neural networks++." ICLR 2021, arXiv:2006.08210.
    van Spengler et al. "Poincaré ResNet." ICCV 2023.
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
        init: str = "identity",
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
        if init not in ("identity", "row_norm", "fan_in"):
            raise ValueError(f"init must be 'identity', 'row_norm' or 'fan_in', got {init!r}")

        # Static configuration
        self.dtype = dtype
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_space = input_space
        self.padding = padding

        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        # Precompute beta function ratio for tangent-space scaling
        # B(n/2, 1/2) / B(n_i/2, 1/2) where n = K^2 * C_in, n_i = C_in
        kernel_h, kernel_w = self.kernel_size
        K2 = kernel_h * kernel_w
        concat_dim = K2 * in_channels
        # A Python float from static shapes: no JAX op, so the layer can be built inside a jit trace
        # and the value does not depend on `jax_enable_x64`.
        self.beta_scale = beta_concat_scale(concat_dim, in_channels)

        # Trainable parameters — owned directly for flat parameter paths
        # Weight initialization: the reference's 1/2 * eye (HELM's PoincareConvolution2d)
        # or rows of norm 1/2 (PoincarePPLinear's default) or scaled normal std = 1/sqrt(fan_in)
        if init == "identity":
            # W = 1/2 * eye(C_out, K^2*C_in), the reference layout. Not a channel identity: the
            # patch vector is channel-major, so output j reads input channel j // K^2 at kernel
            # offset j % K^2 (for C_out <= K^2, input channel 0 only).
            # The 1/2 factor compensates for the factor of 2 in the HNN++ distance formula.
            # A Python float either way: weakly typed, never promotes the kernel
            diagonal = 0.5 if init_scale is None else float(init_scale)
            kernel_init = diagonal * jnp.eye(out_channels, concat_dim, dtype=param_dtype)
        elif init == "row_norm":
            norm = 0.5 if init_scale is None else float(init_scale)  # a Python float: never promotes the kernel
            kernel_init = normal_rows_of_norm(rngs.params(), (out_channels, concat_dim), norm, param_dtype)
        else:
            if init_scale is None:
                std = (1.0 / jnp.sqrt(jnp.asarray(concat_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
            else:
                std = float(init_scale)  # a Python float: weakly typed, never promotes the kernel
            kernel_init = jax.random.normal(rngs.params(), (out_channels, concat_dim), dtype=param_dtype) * std
        self.kernel = nnx.Param(kernel_init)
        self.bias = nnx.Param(jnp.zeros((out_channels, 1), dtype=param_dtype))

    def __call__(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """
        Forward pass through the Poincaré convolutional layer.

        Follows the tangent-space computation flow: beta-scaling, patch
        extraction, expmap_0, HNN++ FC, and logmap_0 — with expmap_0 and logmap_0
        evaluated on the tangent vectors, never forming the ball points.

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map. Can be tangent-space or manifold points
            depending on input_space setting.
        c : float
            Manifold curvature

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Output feature map in tangent space at the origin.
            Use standard activations (e.g., jax.nn.relu) between layers.
        """
        # The compute dtype decides: the beta scaling and the patches run in it.
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        x = manifold._cast(x)

        # Step 1: Map to tangent space if input is on manifold
        if self.input_space == "manifold":
            orig_shape = x.shape
            x_flat_NC = x.reshape(-1, x.shape[-1])  # (B*H*W, C_in)
            x_flat_NC = jax.vmap(manifold.logmap_0, in_axes=(0, None))(x_flat_NC, c)
            x = x_flat_NC.reshape(orig_shape)

        # Now x is in tangent space: (B, H, W, C_in)

        # Step 2: Scale tangent vectors by beta ratio (matching reference)
        x = x * self.beta_scale

        # Step 3: Extract patches in tangent space using zero-padding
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

        # Step 4: expmap_0 → HNN++ FC → logmap_0, tangent (N, K²·C_in) → tangent (N, C_out). The FC
        # scores the patch vectors directly and returns logmap_0 of its lift in closed form; the
        # ball round trip capped both ends at √c‖·‖ ≈ 6.32 in float32 at c = 1.
        patches_flat_NKC = patches_BHWKC.reshape(-1, concat_dim)  # (N, K²·C_in) where N=B*H*W
        tangent_out_NC = _poincare_pp_forward(
            patches_flat_NKC,
            self.kernel[...],
            self.bias[...],
            manifold,
            c,
            "tangent",
            tangent_output=True,
        )  # (N, C_out)

        # Reshape to spatial output
        output_BHWC = tangent_out_NC.reshape(batch, out_h, out_w, self.out_channels)

        return output_BHWC
