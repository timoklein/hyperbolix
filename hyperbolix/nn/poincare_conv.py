"""Poincaré ball convolution of the Poincaré ResNet (van Spengler et al. 2023).

The layer takes and returns tangent vectors at the origin::

    tangent input → beta-scale → patches → expmap_0 → HNN++ FC → logmap_0 → tangent output

The patch vectors are never built (``_patch_reductions``). ``expmap_0`` and ``logmap_0`` are
evaluated in closed form on the tangent vectors, so the ball point is never formed; a stored float32
ball point would cap the patch vector and the output at ``√c‖·‖ ≈ 6.32`` (``c = 1``) with a zero
radial gradient.

Dimension key:
  B: batch size
  H: output height        W: output width
  C: channels (in/out)    K: kernel elements (kh*kw)
  N: flattened batch+spatial (B*H*W)
  O: output channels      P: patch vector length (C_in*K)
"""

import operator

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.poincare import Poincare, _mlr_pp_tangent_from_products, beta_concat_scale
from hyperbolix.utils.math_utils import floor_at, safe_norm
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import as_pair, init_dtype, normal_rows_of_norm
from .poincare_linear import _poincare_sinh_logmap_0_from_u


def _patch_reductions(
    x_BHWC: Float[Array, "batch height width in_channels"],
    z_hat_OP: Float[Array, "out_channels patch_dim"],
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: str,
) -> tuple[Float[Array, "N out_channels"], Float[Array, "N 1"], tuple[int, int, int, int]]:
    """``(⟨v, ẑ⟩, ‖v‖², (B, H_out, W_out, O))`` for every patch vector ``v``, without building the patches.

    The products are a convolution with the rows of ``z_hat_OP``, whose entry ``c·K² + k`` belongs to channel ``c``
    at offset ``k`` (the channel-major order of the unfolded patch), and ``‖v‖²`` is a window sum of the pixels'
    squared norms.
    """
    kernel_h, kernel_w = kernel_size
    in_channels = x_BHWC.shape[-1]
    product_BHWO = jax.lax.conv_general_dilated(
        x_BHWC,
        z_hat_OP.reshape(z_hat_OP.shape[0], in_channels, kernel_h, kernel_w),
        window_strides=stride,
        padding=padding,
        dimension_numbers=("NHWC", "OIHW", "NHWC"),
        precision=MATMUL_PRECISION,  # a geometry dot, pinned as in `_compute_mlr_pp_tangent`
    )
    # Below float32 both stages of the sum run in float32 and are rounded once.
    sum_dtype = jnp.promote_types(x_BHWC.dtype, jnp.float32)
    sq_BHW1 = jax.lax.reduce_window(
        jnp.sum(x_BHWC.astype(sum_dtype) ** 2, axis=-1, keepdims=True),
        # A concrete NumPy zero: under jit a `jnp.zeros` is a tracer, and the generic reduce_window that JAX then
        # emits has no transpose rule.
        np.zeros((), dtype=sum_dtype),
        jax.lax.add,
        window_dimensions=(1, kernel_h, kernel_w, 1),
        window_strides=(1, *stride, 1),
        padding=padding,
    ).astype(x_BHWC.dtype)
    batch, out_h, out_w, out_channels = product_BHWO.shape
    return product_BHWO.reshape(-1, out_channels), sq_BHW1.reshape(-1, 1), (batch, out_h, out_w, out_channels)


class PoincarePPConv2D(nnx.Module):
    """Poincaré 2D convolution: beta-concatenated patches through an HNN++ fully connected layer.

    Each receptive field is scaled by the beta-concatenation ratio in tangent space, zero-padded, and
    mapped by the ``PoincarePPLinear`` forward from ``K²·C_in`` to ``C_out`` channels. The layer never
    builds the patches: the score needs only their products with the kernel rows, a convolution, and
    their squared norms, a window sum. Input and output are tangent vectors at the origin, so Euclidean activations such as
    ``jax.nn.relu`` work between layers; apply ``expmap_0`` only where a ball point is needed (e.g.
    before a classification head).

    Parameters
    ----------
    in_channels : int
        Number of input channels (ball dimension per pixel).
    out_channels : int
        Number of output channels (ball dimension per pixel).
    kernel_size : int or tuple[int, int]
        Size of the convolution kernel.
    input_space : str
        ``"tangent"`` or ``"manifold"`` (ball points, mapped by ``logmap_0`` first). Static.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1).
    padding : str
        ``'SAME'`` or ``'VALID'`` (default: ``'SAME'``).
    init : str
        Kernel init (default: ``"identity"``). ``"identity"`` is the reference's
        ``1/2 · eye(C_out, K²·C_in)``, where the 1/2 offsets the factor 2 in the HNN++ distance. It is
        not a channel identity: the patch vector is channel-major (entry ``c·K² + k`` is channel ``c``
        at offset ``k``), so output channel ``j`` reads input channel ``j // K²``, and for
        ``C_out ≤ K²`` every output reads input channel 0, so input channels 1 and up start with zero
        weight; output channels ``j ≥ K²·C_in`` start all zero. ``"row_norm"`` draws rows of norm 1/2 with
        uniform directions (``PoincarePPLinear``'s default); ``"fan_in"`` draws normal weights of
        standard deviation ``1/sqrt(K²·C_in)``.
    init_scale : float or None
        Overrides the scheme's scale: the diagonal of ``"identity"``, the row norm of ``"row_norm"``,
        the standard deviation of ``"fan_in"`` (default: None, the scheme's own).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32).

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

        self.dtype = dtype
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_space = input_space
        self.padding = padding

        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        # Beta-concatenation ratio B(n/2, 1/2) / B(n_i/2, 1/2), n = K^2 * C_in, n_i = C_in.
        kernel_h, kernel_w = self.kernel_size
        K2 = kernel_h * kernel_w
        concat_dim = K2 * in_channels
        # A Python float from static shapes: no JAX op, so the layer can be built inside a jit trace
        # and the value does not depend on `jax_enable_x64`.
        self.beta_scale = beta_concat_scale(concat_dim, in_channels)

        if init == "identity":
            # A Python float either way: weakly typed, never promotes the kernel.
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
        """Apply the convolution.

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map, tangent vectors or ball points as set by ``input_space``.
        c : float
            Curvature.

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Tangent vectors at the origin.
        """
        # The compute dtype decides: the beta scaling and the patches run in it.
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        x = manifold._cast(x)

        if self.input_space == "manifold":
            orig_shape = x.shape
            x_flat_NC = x.reshape(-1, x.shape[-1])  # (B*H*W, C_in)
            x_flat_NC = jax.vmap(manifold.logmap_0, in_axes=(0, None))(x_flat_NC, c)
            x = x_flat_NC.reshape(orig_shape)

        x = x * self.beta_scale  # (B, H, W, C_in), tangent
        c_arr = manifold._cast_c(c)
        kernel_OP = manifold._cast(self.kernel[...])  # (O, P), P = C_in*K² in the channel-major patch order
        bias_O1 = manifold._cast(self.bias[...])
        # The hyperplane norms, floored as in `_compute_mlr_pp_tangent`.
        z_norm_O1 = floor_at(safe_norm(kernel_OP)[:, None], 1e-15)

        # expmap_0 → HNN++ FC → logmap_0 in closed form on the tangent patch vectors, from the two reductions the
        # score needs: no patch tensor.
        product_NO, q_N1, out_shape = _patch_reductions(x, kernel_OP / z_norm_O1, self.kernel_size, self.stride, self.padding)
        # D = 1: no rescale by a power of two, as in the linear layer. The sum of squares overflows past a patch norm
        # of 1.8e19 (256 in float16), and the output is then NaN.
        v_NO = _mlr_pp_tangent_from_products(product_NO, q_N1, jnp.ones_like(q_N1), z_norm_O1, bias_O1, c_arr)
        tangent_out_NO = _poincare_sinh_logmap_0_from_u(jnp.sqrt(c_arr) * v_NO, c)  # (N, O)
        return tangent_out_NO.reshape(out_shape)
