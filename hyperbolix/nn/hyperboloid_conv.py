"""Hyperboloid convolutional layers for JAX/Flax NNX.

Dimension key:
  B: batch size
  H: output height        W: output width
  C: channels (in/out)    K: kernel elements (kh*kw)
  A: ambient dimension (in_channels or hcat output dim)
"""

import operator
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.scipy.special import digamma
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.hyperboloid import Hyperboloid, _compute_mlr_from_products
from hyperbolix.utils.curvature import _inv_softplus
from hyperbolix.utils.math_utils import MIN_NORM, floor_at
from hyperbolix.utils.precision import MATMUL_PRECISION

from ._helpers import _cast_params_to_input_dtype, as_pair, init_dtype
from .hyperboloid_core import extract_patches, hcat_ambient_dim, hyperboloid_hrc
from .hyperboloid_linear import (
    _assert_v_max_safe,
    _cast_to_compute_dtype,
    _check_input_space,
    _fgg_point_from_product,
    _fgg_spacelike_V,
    _fgg_weight_init,
    _fhcnn_point_from_space,
    _fhnn_forward,
    _fhnn_point_from_logits,
    _get_effective_kernel,
    _hyperboloid_plfc_lift,
    _layer_hyperboloid,
)


def _map_input_to_manifold(
    x: Float[Array, "batch height width in_channels"],
    manifold: Hyperboloid,
    input_space: str,
    c: float,
) -> Float[Array, "batch height width in_channels"]:
    """expmap_0 a (B, H, W, C) feature map onto the manifold if ``input_space == 'tangent'``.

    Shared by the conv ``__call__``s; ``input_space`` is a static Python attribute so
    the branch stays JIT-friendly (baked in at trace time).
    """
    if input_space == "tangent":
        x_flat_NC = x.reshape(-1, x.shape[-1])  # (B*H*W, C)
        x_flat_NC = jax.vmap(manifold.expmap_0, in_axes=(0, None))(x_flat_NC, c)
        x = x_flat_NC.reshape(x.shape)  # (B, H, W, C)
    return x


class HyperboloidHRCConv2D(nnx.Module):
    """
    Lorentz 2D Convolutional Layer using the Hyperbolic Layer (HL) approach.

    This layer applies convolution to the space-like components of Lorentzian
    vectors and reconstructs the time-like component to maintain the manifold
    constraint. This is equivalent to an HRC (Hyperbolic Regularization Component)
    wrapper around a standard Conv2D.

    Computation steps:
        1) Extract space-like components x_s from input x = [x_t, x_s]^T
        2) Apply Euclidean convolution: y_s = Conv2D(x_s)
        3) Reconstruct time component: y_t = sqrt(||y_s||^2 + 1/c)
        4) Return y = [y_t, y_s]^T

    Parameters
    ----------
    in_channels : int
        Number of input channels (ambient dimension, including time component)
    out_channels : int
        Number of output channels (ambient dimension, including time component)
    kernel_size : int or tuple[int, int]
        Size of the convolutional kernel
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1)
    padding : str or int or tuple
        Padding mode: 'SAME', 'VALID', or explicit padding (default: 'SAME')
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The parameters
        are cast to the compute dtype.

    Notes
    -----
    Superseded by :class:`HyperboloidFGGConv2D` and :class:`HyperboloidILNNConv2D`; kept for
    reproduction of the LResNet results (He et al. 2025). It is not a hyperbolic
    convolution: it applies a Euclidean convolution to the space-like components and
    reconstructs the time component from the constraint, so the receptive field is
    combined in the ambient tangent directions rather than intrinsically. That makes it
    cheaper than the HCat-based layers (:class:`HyperboloidFHCNNConv2D`) but geometrically
    weaker — prefer the superseding layers for new work.

    See Also
    --------
    hyperbolix.nn.hyperboloid_core.hyperboloid_hrc : Core HRC function this layer is based on
    HyperboloidFHCNNConv2D : Full hyperbolic convolution using HCat concatenation

    References
    ----------
    He, Neil, Menglin Yang, and Rex Ying. "Lorentzian residual neural networks."
    Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1. 2025.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        rngs: nnx.Rngs,
        stride: int | tuple[int, int] = 1,
        padding: str = "SAME",
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_channels, out_channels = operator.index(in_channels), operator.index(out_channels)
        stride = stride if isinstance(stride, tuple | list) else operator.index(stride)  # Flax stretches only a Python int
        # Static configuration
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dtype = dtype

        # Create Euclidean conv layer for space components only
        # in_channels - 1: skip time component at index 0
        # out_channels - 1: time will be reconstructed from constraint
        # `as_pair`: Flax reads an int kernel_size as a 1-tuple, which would build a 1-D convolution
        # over the width axis. Flax stretches an int stride to the kernel's rank itself.
        self.conv = nnx.Conv(
            in_features=in_channels - 1,
            out_features=out_channels - 1,
            kernel_size=as_pair(kernel_size),
            strides=stride,
            padding=padding,
            param_dtype=param_dtype,
            # Kernel and bias cast to the input's dtype: Flax's default promoted a bfloat16 input to
            # float32 parameters and a float32 input to float64 ones.
            promote_dtype=_cast_params_to_input_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """
        Forward pass through the Lorentz convolutional layer.

        This layer is a specific instance of the Hyperbolic Regularization Component (HRC)
        where the regularization function f_r is a 2D convolution. The HRC pattern:
        1. Extracts space components
        2. Applies Euclidean convolution
        3. Reconstructs time component using Lorentz constraint

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map where x[..., 0] is time component and
            x[..., 1:] are space components on the Lorentz manifold
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Output feature map on the Lorentz manifold

        Notes
        -----
        This implementation uses the ``hyperboloid_hrc`` function from
        :mod:`hyperbolix.nn.hyperboloid_core`, demonstrating that this layer
        (from LResNet) and HRC (from Hypformer) are mathematically equivalent approaches
        to adapting Euclidean operations for hyperbolic geometry.
        """
        x = _cast_to_compute_dtype(self.dtype, x)

        # Define convolution as the HRC regularization function f_r
        def conv_fn(x_space):
            return self.conv(x_space)

        # Apply HRC with curvature-preserving transformation (c_in = c_out = c)
        return hyperboloid_hrc(x, conv_fn, c, c_out=c, eps=1e-8)


# --------------------------------------------------------------------------- #
# Native HCat convolution: an HCat of each k x k patch followed by a linear map, without the patch
# tensor. HCat's point is [t, x_1[1:], ..., x_K[1:]] with t = sqrt(1/c + sum ||x_k[1:]||^2) (plus
# 0 * sum of the input times, see `_hcat_conv_operands`), and the K = kh*kw blocks in the
# point-major (kh, kw) order of `extract_patches`. A linear map W applied to it is therefore
#   conv(spatial map, W's spatial rows reshaped to (kh, kw, D, O)) + t * W's time row,
# and t is a window sum (`lax.reduce_window`) of the per-pixel spatial squared norms.
# --------------------------------------------------------------------------- #
def _hcat_conv_operands(
    x_BHWC: Float[Array, "batch height width in_channels"],
    manifold: Hyperboloid,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: str,
    pad_mode: str,
    c: float | Array,
) -> tuple[Float[Array, "batch padded_h padded_w spatial"], Float[Array, "batch out_height out_width 1"]]:
    """Padded spatial map and per-patch HCat time coordinate of a hyperboloid feature map.

    Pads as :func:`~hyperbolix.nn.hyperboloid_core.extract_patches` does (``"SAME"`` with
    the same split of the padding, ``pad_mode="edge"`` replicates the border points,
    ``pad_mode="origin"`` fills with the origin, whose spatial part is zero), so a ``"VALID"``
    convolution of the returned spatial map with stride ``stride`` reads exactly the patches
    ``extract_patches`` would build.

    Returns
    -------
    xs_BPQD : Array, shape (B, H_pad, W_pad, D)
        Spatial coordinates (``D = in_channels - 1``) of the padded map, in the manifold's dtype.
    time_BHW1 : Array, shape (B, H_out, W_out, 1)
        The time coordinate ``Hyperboloid.hcat`` gives each patch: ``sqrt(1/c + sum of the
        patch's spatial squares) + 0 * sum of the patch's input time coordinates``. The second
        term is zero for finite inputs and carries an ``inf`` or NaN input time coordinate into
        the output, as ``hcat`` does (loud divergence).
    """
    # Dimension key: B batch, H/W input height/width, P/Q padded height/width, D input spatial dim
    if padding not in ("SAME", "VALID"):
        raise ValueError(f"padding must be 'SAME' or 'VALID', got {padding!r}")
    if pad_mode not in ("edge", "origin"):
        raise ValueError(f"pad_mode must be 'edge' or 'origin', got {pad_mode!r}")
    # The manifold's dtype decides, as `hcat` casts its points and `c`.
    x_BHWC = manifold._cast(x_BHWC)
    c_arr = manifold._cast_c(c)
    kernel_h, kernel_w = kernel_size
    stride_h, stride_w = stride

    if padding == "SAME":
        # The split of extract_patches (and of XLA's SAME): the smaller half before.
        height, width = x_BHWC.shape[1], x_BHWC.shape[2]
        pad_h = max((-(-height // stride_h) - 1) * stride_h + kernel_h - height, 0)
        pad_w = max((-(-width // stride_w) - 1) * stride_w + kernel_w - width, 0)
        widths = ((0, 0), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2), (0, 0))
        if pad_mode == "edge":
            x_BHWC = jnp.pad(x_BHWC, widths, mode="edge")
            time_BPQ1, xs_BPQD = x_BHWC[..., :1], x_BHWC[..., 1:]
        else:
            # The origin's spatial part is zero, so zero padding of the spatial map is exact. Its
            # time coordinate only enters through `0 * sum(time)`, where any finite fill gives 0.
            time_BPQ1 = jnp.pad(x_BHWC[..., :1], widths)
            xs_BPQD = jnp.pad(x_BHWC[..., 1:], widths)
    else:
        time_BPQ1, xs_BPQD = x_BHWC[..., :1], x_BHWC[..., 1:]

    # Window sums of the per-pixel spatial squared norm and of the input time coordinate, in one
    # reduce_window (plain adds, no matmul unit, so no TF32 rounding of the squares). Below float32
    # the two-stage sum (per pixel, then per window) runs in float32 and is rounded once, as
    # `hcat`'s single sum over the patch is.
    sum_dtype = jnp.promote_types(xs_BPQD.dtype, jnp.float32)
    sq_BPQ1 = jnp.sum((xs_BPQD**2).astype(sum_dtype), axis=-1, keepdims=True)  # (B, P, Q, 1)
    sums_BHW2 = jax.lax.reduce_window(
        jnp.concatenate([sq_BPQ1, time_BPQ1.astype(sum_dtype)], axis=-1),  # (B, P, Q, 2)
        # A concrete NumPy zero, not `jnp.zeros`: under jit the latter is a tracer, and JAX then
        # does not recognize the add-monoid and emits the generic reduce_window, which has no
        # transpose rule (reverse-mode autodiff fails under jit).
        np.zeros((), dtype=sum_dtype),
        jax.lax.add,
        window_dimensions=(1, kernel_h, kernel_w, 1),
        window_strides=(1, stride_h, stride_w, 1),
        padding="VALID",
    ).astype(xs_BPQD.dtype)  # (B, H_out, W_out, 2)
    inv_c = jnp.asarray(1.0, dtype=xs_BPQD.dtype) / c_arr
    # sqrt needs no floor: the argument is at least 1/c (the same spelling as `_hcat`).
    time_BHW1 = jnp.sqrt(inv_c + sums_BHW2[..., :1]) + 0.0 * sums_BHW2[..., 1:]  # (B, H_out, W_out, 1)
    return xs_BPQD, time_BHW1


def _hcat_conv_product(
    xs_BPQD: Float[Array, "batch padded_h padded_w spatial"],
    time_BHW1: Float[Array, "batch out_height out_width 1"],
    kernel_AO: Float[Array, "hcat_ambient out"],
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    precision: jax.lax.Precision | None,
) -> Float[Array, "batch out_height out_width out"]:
    """The product ``hcat(patch) @ kernel_AO`` of every patch, without the patch tensor.

    ``kernel_AO`` holds the weights of the HCat point's coordinates: row 0 for the time
    coordinate, row ``1 + k * D + d`` for block ``k = i * kw + j`` (the patch position) and spatial
    channel ``d``, the order of ``extract_patches`` followed by ``hcat``. The spatial rows become a
    ``VALID`` convolution of the padded spatial map, and the time row multiplies ``time_BHW1``
    (from :func:`_hcat_conv_operands`). ``precision`` is the precision of the product the
    convolution replaces.

    Below float32 (bfloat16, float16) the convolution keeps the input dtype (its accumulation is
    the backend's, as for the matmul it replaces) and the time term is added to it in float32, so
    the sum is rounded once more than the one matmul, not twice. A float32 accumulation of the
    convolution itself (``preferred_element_type``) has no transpose rule for mixed dtypes in JAX
    0.9, and upcasting its operands would move a half-precision layer off the GPU's half-precision
    units. float32 and float64 compute in their own dtype.
    """
    # Dimension key: A hcat ambient (1 + K*D), K kernel positions (kh*kw), D input spatial dim,
    # O output columns, B batch, P/Q padded height/width
    kernel_h, kernel_w = kernel_size
    dtype = xs_BPQD.dtype
    acc_dtype = jnp.promote_types(dtype, jnp.float32)
    dim_d = xs_BPQD.shape[-1]
    kernel_HWDO = kernel_AO[1:].reshape(kernel_h, kernel_w, dim_d, kernel_AO.shape[-1])  # (kh, kw, D, O)
    spatial_BHWO = jax.lax.conv_general_dilated(
        xs_BPQD,
        kernel_HWDO,
        window_strides=stride,
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        precision=precision,
    )  # (B, H_out, W_out, O)
    if acc_dtype == dtype:
        return spatial_BHWO + time_BHW1 * kernel_AO[0]
    # The time term is added in float32 and the sum rounded once.
    return (spatial_BHWO.astype(acc_dtype) + time_BHW1.astype(acc_dtype) * kernel_AO[0].astype(acc_dtype)).astype(dtype)


class HyperboloidFHCNNConv2D(nnx.Module):
    """
    Hyperbolic 2D Convolutional Layer for Hyperboloid model.

    This layer implements fully hyperbolic convolution as described in
    "Fully Hyperbolic Convolutional Neural Networks for Computer Vision".

    Computation steps (the math):
        1) Extract receptive field (kernel_size x kernel_size) of hyperbolic points
        2) Apply HCat (Lorentz direct concatenation) to combine receptive field points
        3) Pass through hyperbolic linear layer (LFC)

    The layer computes this without building the patches: the linear map of the HCat point is a
    convolution of the spatial coordinates with the kernel's spatial columns plus the patch's HCat
    time coordinate, a window sum, times the kernel's time column. The value is that of steps 1-3
    up to rounding (kernel row 0, whose time logit the layer discards, is kept and not read).

    Parameters
    ----------
    in_channels : int
        Number of input channels (ambient dimension, including time component)
    out_channels : int
        Number of output channels (ambient dimension, including time component)
    kernel_size : int or tuple[int, int]
        Size of the convolutional kernel
    input_space : str
        Type of the input tensor: ``"tangent"`` (tangent vectors at the origin, mapped onto the
        hyperboloid with ``expmap_0``) or ``"manifold"`` (hyperboloid points).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1)
    padding : str
        Padding mode, either 'SAME' or 'VALID' (default: 'SAME')
    init : str
        Kernel initialization scheme; the bias starts at zero (default and only scheme:
        ``"fan_in"``). ``"fan_in"`` draws a normal kernel with
        ``std = sqrt(1 / hcat_out_ambient_dim)``, where
        ``hcat_out_ambient_dim = (in_channels - 1) * kh * kw + 1`` is the width of the
        HCat-ed receptive field. This fan-in init keeps the spatial coordinate spread
        roughly constant per layer so deep stacks neither collapse nor blow up. It
        differs from Bdeir et al. 2023 (``LorentzConv2d.reset_parameters``), which draws
        kernel and bias from ``U(-s, s)`` with ``s = sqrt(2 / ((in_channels - 1) * kh * kw))``
        and gradually shrinks the spatial spread across layers.
    pad_mode : str
        How ``"SAME"`` padding fills the border pixels: ``"origin"`` fills them with the
        manifold origin ``(1/sqrt(c), 0, ..., 0)`` (default, as in every hyperboloid
        convolution), ``"edge"`` replicates the border points.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (padding, input_space)
        are treated as static and will be baked into the compiled function.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic convolutional neural networks for computer vision."
        arXiv preprint arXiv:2303.15919 (2023).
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
        init: str = "fan_in",
        pad_mode: str = "origin",
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_channels, out_channels = operator.index(in_channels), operator.index(out_channels)
        if padding not in ["SAME", "VALID"]:
            raise ValueError(f"padding must be either 'SAME' or 'VALID', got '{padding}'")
        if pad_mode not in ("edge", "origin"):
            raise ValueError(f"pad_mode must be 'edge' or 'origin', got '{pad_mode}'")
        _check_input_space(input_space)
        if init != "fan_in":
            raise ValueError(f"init must be 'fan_in', got '{init}'")

        # Static configuration
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_space = input_space
        self.padding = padding
        self.pad_mode = pad_mode
        self.dtype = dtype

        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        # HCat output ambient dim for the linear layer
        hcat_out_ambient_dim = hcat_ambient_dim(in_channels=in_channels, kernel_size=self.kernel_size)

        # Trainable parameters — owned directly for flat parameter paths; the "fan_in" kernel
        std = jnp.sqrt(jnp.asarray(1.0 / hcat_out_ambient_dim, dtype=init_dtype(param_dtype))).astype(param_dtype)
        kernel_init = jax.random.normal(rngs.params(), (out_channels, hcat_out_ambient_dim), dtype=param_dtype) * std
        self.kernel = nnx.Param(kernel_init)
        self.bias = nnx.Param(jnp.zeros((1, out_channels), dtype=param_dtype))
        self.scale = 2.3  # not learnable (matches FHCNN default)

    def __call__(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """
        Forward pass through the hyperbolic convolutional layer.

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map where each pixel is a point on the Hyperboloid manifold
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Output feature map on the Hyperboloid manifold
        """
        manifold = _layer_hyperboloid(self.dtype, x)
        # Map to manifold if needed (static branch - JIT friendly)
        x = _map_input_to_manifold(x, manifold, self.input_space, c)

        # Native HCat convolution: HCat of each patch followed by the FHCNN linear map (no
        # normalization) is conv(spatial map, kernel's spatial columns) + (patch time) * (kernel's
        # time column) + bias, without building the (B, H', W', kh*kw, C) patch tensor. Same value
        # as `extract_patches` + `hcat` + `_fhcnn_forward(normalize=False)` up to rounding.
        xs_BPQD, time_BHW1 = _hcat_conv_operands(x, manifold, self.kernel_size, self.stride, self.padding, self.pad_mode, c)
        # Kernel row 0 gives the time logit, which `normalize=False` discards: the views skip it.
        # Parameters in the compute dtype, as in `_fhcnn_forward`.
        kernel_OA = self.kernel[...].astype(xs_BPQD.dtype)  # (O, A), A = hcat ambient
        bias_O = self.bias[...].astype(xs_BPQD.dtype)[0]  # (O,)
        # Layer weight GEMM, now a convolution: no `precision` kwarg, as on the einsum it replaces.
        x_rem_BHWD = (
            _hcat_conv_product(xs_BPQD, time_BHW1, kernel_OA[1:].T, self.kernel_size, self.stride, None) + bias_O[1:]
        )  # (B, H', W', O-1)
        batch, out_h, out_w, out_spatial = x_rem_BHWD.shape

        # Time from the constraint, as `_fhcnn_forward(normalize=False)` rebuilds it.
        linear_out_NC = _fhcnn_point_from_space(x_rem_BHWD.reshape(-1, out_spatial), c)  # (B*H'*W', O)

        # Reshape back to spatial
        return linear_out_NC.reshape(batch, out_h, out_w, self.out_channels)


# Raised when a function that closes over a traced value is evaluated eagerly (`_check_elementwise_activation`).
_TRACING_ERRORS = (
    jax.errors.ConcretizationTypeError,
    jax.errors.NonConcreteBooleanIndexError,
    jax.errors.TracerArrayConversionError,
    jax.errors.TracerBoolConversionError,
    jax.errors.TracerIntegerConversionError,
    jax.errors.UnexpectedTracerError,
)


def _check_elementwise_activation(activation: Callable[[Array], Array], layer_name: str) -> None:
    """Raise ``ValueError`` unless ``activation`` acts on each coordinate alone.

    Applies it to a fixed ``(2, 3)`` float32 array and to each of its entries as a ``(1, 1)`` array and
    compares (relative 1e-5: an elementwise function may round differently on another shape). The array is
    monotone along neither axis, so a sort, a cumulative maximum or a comparison with the first entry fails
    too, as does a function of a whole point (a hyperboloid activation, a softmax, a normalization). Runs
    eagerly under ``jax.ensure_compile_time_eval``, so a layer built under ``jit`` or ``nnx.eval_shape`` is
    checked too.

    An activation that cannot be evaluated eagerly because it closes over a traced value (for example a
    leaky ReLU whose slope is traced, in a layer built inside ``jit``) is not checked: the check is skipped and
    the caller is held to the contract that the activation acts on each coordinate alone. Any other exception
    raises ``ValueError`` with the original exception chained.
    """
    message = (
        f"{layer_name} applies `activation` elementwise, to the padded spatial map and to the time "
        "coordinate separately, so it must act on each coordinate alone (jax.nn.relu, jnp.tanh, ...); "
        "{reason}. A hyperboloid activation such as hyperboloid_relu acts on whole points and is not valid here."
    )
    with jax.ensure_compile_time_eval():
        # Monotone along neither axis: a sort, a cumulative maximum or a comparison with one entry changes it.
        probe_23 = jnp.asarray([[0.5, -1.5, 2.0], [-0.25, 1.0, 0.0]], dtype=jnp.float32)  # (2, 3)
        try:
            whole_23 = np.asarray(activation(probe_23), dtype=np.float64)
            alone_23 = np.asarray(
                [[np.asarray(activation(probe_23[i : i + 1, j : j + 1])).item() for j in range(3)] for i in range(2)],
                dtype=np.float64,
            )  # (2, 3), one entry at a time
        except _TRACING_ERRORS:  # closes over a traced value: cannot be checked eagerly, the contract stands
            return
        except Exception as error:  # a function that cannot take a (2, 3) or (1, 1) array is not elementwise
            raise ValueError(message.format(reason=f"applying it to a small array failed ({error!r})")) from error
    if whole_23.shape != (2, 3) or not np.allclose(whole_23, alone_23, rtol=1e-5, atol=1e-6, equal_nan=True):
        raise ValueError(message.format(reason="the given function mixes coordinates or changes the shape"))


class HyperboloidFHNNConv2D(nnx.Module):
    """Fully Hyperbolic Neural Networks 2D convolutional layer (Chen et al. 2021).

    Uses HCat (Lorentz direct concatenation) to combine receptive field points,
    then applies the FHNN linear transform (time-primary sigmoid parameterization)
    for channel mixing.

    Computation steps:
        1) Map input to manifold via expmap_0 if input_space="tangent"
        2) Extract receptive field (kernel_size x kernel_size) of hyperbolic points
        3) Apply HCat (Lorentz direct concatenation) to combine receptive field points
        4) Pass through FHNN linear (sigmoid time + spatial rescaling)

    While dropout is inactive (no ``dropout_rate``, or deterministic), the layer computes steps
    2-4 without building the patches: the linear map of the HCat point is a convolution of the
    spatial coordinates with the kernel's spatial columns plus the patch's HCat time coordinate, a
    window sum, times the kernel's time column. The ``activation`` acts elementwise on the HCat
    point, so it is applied to the padded spatial map and to that time coordinate. The value is
    that of steps 2-4 up to rounding. Active dropout draws its own mask for every HCat-ed patch,
    so it keeps the explicit patches.

    Parameters
    ----------
    in_channels : int
        Number of input channels (ambient dimension, including time component)
    out_channels : int
        Number of output channels (ambient dimension, including time component)
    kernel_size : int or tuple[int, int]
        Size of the convolutional kernel
    input_space : str
        Type of the input tensor: ``"tangent"`` (tangent vectors at the origin, mapped onto the
        hyperboloid with ``expmap_0``) or ``"manifold"`` (hyperboloid points).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1)
    padding : str
        Padding mode, either 'SAME' or 'VALID' (default: 'SAME')
    init_sigmoid_scale : float
        Initial value of the learnable sigmoid scale parameter ``scale`` (default: 2.3).
    eps : float
        Numerical stability epsilon (default: 1e-5)
    activation : callable or None
        Elementwise activation (``jax.nn.relu``, ``jnp.tanh``, ...) applied to every coordinate of the
        HCat point, time coordinate included, before the linear transformation, as in Chen et al.
        (default: None). It must act on each coordinate alone; the constructor checks this on a small
        array and raises ``ValueError`` for a function of the whole point (a hyperboloid activation such
        as ``hyperboloid_relu``, a softmax, a normalization). An activation that closes over a traced
        value (a layer built inside ``jit`` with a traced slope, say) cannot be evaluated then and is not
        checked.
    dropout_rate : float or None
        Dropout rate applied before the linear transformation (default: None).
    deterministic : bool, optional
        If True, dropout is disabled (default: False, training mode, as ``nnx.Dropout``:
        a layer built with a ``dropout_rate`` drops until ``model.eval()`` or an explicit
        ``deterministic=True``). Overridable at call time.
    pad_mode : str
        How ``"SAME"`` padding fills the border pixels: ``"origin"`` fills them with the
        manifold origin ``(1/sqrt(c), 0, ..., 0)`` (default, as in every hyperboloid
        convolution), ``"edge"`` replicates the border points.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (padding, input_space,
        activation) are treated as static and baked into the compiled function.

    See Also
    --------
    HyperboloidFHCNNConv2D : Equivalent convolution using FHCNN linear instead of FHNN.
    HyperboloidFHNNLinear : The underlying FHNN linear layer.

    References
    ----------
    Weize Chen, et al. "Fully hyperbolic neural networks."
        arXiv preprint arXiv:2105.14686 (2021).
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
        init_sigmoid_scale: float = 2.3,
        eps: float = 1e-5,
        activation: Callable[[Array], Array] | None = None,
        dropout_rate: float | None = None,
        deterministic: bool = False,
        pad_mode: str = "origin",
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_channels, out_channels = operator.index(in_channels), operator.index(out_channels)
        if padding not in ["SAME", "VALID"]:
            raise ValueError(f"padding must be either 'SAME' or 'VALID', got '{padding}'")
        if pad_mode not in ("edge", "origin"):
            raise ValueError(f"pad_mode must be 'edge' or 'origin', got '{pad_mode}'")
        _check_input_space(input_space)
        if activation is not None:
            _check_elementwise_activation(activation, type(self).__name__)

        # Static configuration
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_space = input_space
        self.padding = padding
        self.pad_mode = pad_mode
        self.eps = eps
        self.activation = activation
        self.dtype = dtype

        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        # HCat output ambient dim
        hcat_out_ambient_dim = hcat_ambient_dim(in_channels=in_channels, kernel_size=self.kernel_size)

        # FHNN weight init: U(-0.02, 0.02) with time column zeroed (tangent vectors at origin)
        bound = 0.02
        weight_init = jax.random.uniform(
            rngs.params(), (out_channels, hcat_out_ambient_dim), dtype=param_dtype, minval=-bound, maxval=bound
        )
        weight_init = weight_init.at[:, 0].set(0.0)
        self.kernel = nnx.Param(weight_init)
        self.bias = nnx.Param(jnp.zeros((1, out_channels), dtype=param_dtype))

        # Learnable scale for the sigmoid (always learnable in FHNN)
        self.scale = nnx.Param(jnp.array(init_sigmoid_scale, dtype=param_dtype))

        # Optional dropout
        if dropout_rate is not None and dropout_rate > 0:
            self.dropout = nnx.Dropout(dropout_rate, deterministic=deterministic, rngs=rngs)
        else:
            self.dropout = None

    def __call__(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
        *,
        deterministic: bool | None = None,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """Forward pass through the FHNN hyperbolic convolutional layer.

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map where each pixel is a point on the Hyperboloid manifold
        c : float
            Curvature of the input and output hyperboloid (positive).
        deterministic : bool or None
            If True, dropout is disabled. None uses the inner ``nnx.Dropout``'s
            setting, which the constructor sets and ``model.eval()`` /
            ``model.train()`` / ``nnx.view`` change (default: None).

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Output feature map on the Hyperboloid manifold
        """
        manifold = _layer_hyperboloid(self.dtype, x)
        # Map to manifold if needed (static branch - JIT friendly)
        x = _map_input_to_manifold(x, manifold, self.input_space, c)

        # Static choice of the path (Python bools, baked in at trace time). Active dropout draws an
        # independent mask for every coordinate of every HCat-ed patch, so overlapping patches see
        # different masks of the same pixel: it keeps the patch path. `nnx.Dropout` returns its input
        # unchanged when deterministic, so a deterministic dropout takes the native path, with the same
        # value. The activation is elementwise (the constructor checks it), so the native path applies it to
        # the padded spatial map and to the HCat time coordinate, and both paths compute the same function.
        dropout_active = False
        if self.dropout is not None:
            dropout_deterministic = deterministic if deterministic is not None else self.dropout.deterministic
            dropout_active = self.dropout.rate > 0.0 and not dropout_deterministic
        if not dropout_active:
            return self._native_forward(x, c)
        return self._patch_forward(x, c, deterministic)

    def _native_forward(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """HCat + activation + FHNN linear without the patch tensor (dropout inactive).

        The linear map of the HCat point is conv(spatial map, kernel's spatial columns) + (patch
        time) * (kernel's time column) + bias. Every spatial coordinate of an HCat point is a
        coordinate of a pixel of the padded map, so an elementwise activation of the HCat point is
        the activation of the padded spatial map and of the patch time. The same value as
        :meth:`_patch_forward` up to rounding.
        """
        manifold = _layer_hyperboloid(self.dtype, x)
        xs_BPQD, time_BHW1 = _hcat_conv_operands(x, manifold, self.kernel_size, self.stride, self.padding, self.pad_mode, c)
        if self.activation is not None:
            # After the padding: the origin fill's zeros go through the activation as in the patch path.
            xs_BPQD = self.activation(xs_BPQD)  # (B, H_pad, W_pad, D)
            time_BHW1 = self.activation(time_BHW1)  # (B, H', W', 1)
        # Parameters in the compute dtype, as in `_fhnn_forward`.
        kernel_OA = self.kernel[...].astype(xs_BPQD.dtype)  # (O, A), A = hcat ambient
        bias_O = self.bias[...].astype(xs_BPQD.dtype)[0]  # (O,)
        scale_val = jnp.asarray(self.scale[...], dtype=xs_BPQD.dtype)
        # Layer weight GEMM, now a convolution: no `precision` kwarg, as on the einsum it replaces.
        z_BHWO = (
            _hcat_conv_product(xs_BPQD, time_BHW1, kernel_OA.T, self.kernel_size, self.stride, None) + bias_O
        )  # (B, H', W', O)
        batch, out_h, out_w, _ = z_BHWO.shape
        linear_out_NC = _fhnn_point_from_logits(z_BHWO.reshape(-1, self.out_channels), c, scale_val, self.eps)
        return linear_out_NC.reshape(batch, out_h, out_w, self.out_channels)

    def _patch_forward(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
        deterministic: bool | None,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """Explicit patches, one ``hcat`` per patch, then activation, dropout and the FHNN linear map."""
        manifold = _layer_hyperboloid(self.dtype, x)
        # Extract patches: (B, H, W, kh, kw, C)
        patches_BHWkhkwC = extract_patches(
            x, c, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, pad_mode=self.pad_mode
        )
        batch, out_h, out_w, kh, kw, in_c = patches_BHWkhkwC.shape

        # Flatten batch+spatial for parallel processing: (B*H*W, K, C)
        patches_flat_NKC = patches_BHWkhkwC.reshape(-1, kh * kw, in_c)

        # HCat: (K, C) -> (hcat_dim,) per patch
        hcat_out_NA = jax.vmap(manifold.hcat, in_axes=(0, None))(patches_flat_NKC, c)  # (B*H*W, hcat_dim)

        # Build dropout closure for the pure function
        dropout_module = self.dropout
        if dropout_module is not None:
            dropout_fn = lambda z: dropout_module(z, deterministic=deterministic)  # noqa: E731
        else:
            dropout_fn = None

        # FHNN linear: (hcat_dim,) -> (out_channels,)
        linear_out_NC = _fhnn_forward(
            hcat_out_NA,
            self.kernel[...],
            self.bias[...],
            manifold,
            c,
            "manifold",  # HCat output is already on manifold
            self.activation,
            dropout_fn,
            self.scale[...],
            self.eps,
        )  # (B*H*W, out_channels)

        # Reshape back to spatial
        return linear_out_NC.reshape(batch, out_h, out_w, self.out_channels)


class HyperboloidFGGConv2D(nnx.Module):
    """Fast and Geometrically Grounded Lorentz 2D convolutional layer.

    Uses HCat (Lorentz direct concatenation) to combine receptive field points,
    then applies the FGG linear map for the channel mixing. This matches the reference
    implementation pattern from Klis et al. 2026.

    Computation steps (the math):
        1) Extract receptive field patches, pad with manifold origin if needed
        2) Apply HCat (Lorentz direct concatenation) to combine patch points
        3) Pass through the FGG linear map (:class:`HyperboloidFGGLinear`) for channel transformation

    The layer computes this without building the patches: the product of the HCat point with
    FGG's ``V`` is a convolution of the spatial coordinates with ``V``'s spatial rows (pinned
    ``HIGHEST``, as the matmul it replaces) plus the patch's HCat time coordinate, a window sum,
    times ``V``'s time row. The value is that of steps 1-3 up to rounding.

    Parameters
    ----------
    in_channels : int
        Input ambient channels (D_in + 1), including time component.
    out_channels : int
        Output ambient channels (D_out + 1), including time component.
    kernel_size : int or tuple[int, int]
        Size of the convolutional kernel.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    stride : int or tuple[int, int], optional
        Stride of the convolution (default: 1).
    padding : str, optional
        Padding mode: ``"SAME"`` or ``"VALID"`` (default: ``"SAME"``).
    pad_mode : str, optional
        How to fill padding pixels: ``"origin"`` fills with the manifold
        origin ``(sqrt(1/c), 0, ..., 0)`` (matching reference), ``"edge"``
        replicates border values (default: ``"origin"``).
    activation : Callable or None, optional
        Euclidean activation of the FGG linear map (default: None).
    init : str, optional
        Weight init of the FGG linear map: ``"eye"``, ``"xavier"``, ``"kaiming"``,
        ``"lorentz_kaiming"``, ``"fan_out"``, or ``"mlr"`` (default: ``"fan_out"``).
        The ``"fan_out"`` default (std ``init_gain / sqrt(out_spatial)``) is norm-preserving with
        the automatic ``init_gain``, a deliberate deviation from the Klis et al. 2026
        classification reference for unnormalized stacks (e.g. an RL backbone feeding a bounded
        projection). It keeps the radius in the interior of the feature map. Windows at the
        border contain origin padding, so on small maps the radius shrinks slowly from layer to
        layer. Pass ``init="lorentz_kaiming", init_bias=0.5`` to recover the reference init.
    use_weight_norm : bool, optional
        Weight normalization of the FGG linear map (default: False). Note ``init_gain`` and
        the ``"fan_out"`` scale are renormalized away in this mode; each column's norm is
        ``softplus(kernel_scale)``.
    init_kernel_scale : float or None, optional
        Column norm of U at init under ``use_weight_norm=True`` (default: None).
        None keeps the reference init ``kernel_scale = sqrt(1/(hcat_in + out_channels))``,
        where ``hcat_in`` is the HCat ambient dimension, a column norm of about 0.7.
        A float ``s > 0`` stores ``kernel_scale = softplus^-1(s)``.
    init_bias : float, optional
        Initial bias of the FGG linear map (default: 0.0). A zero bias removes the
        ``~sqrt(out) * init_bias`` time-row term; pair with ``"fan_out"`` for norm
        preservation.
    init_gain : float or None, optional
        Multiplier on the random init. With ``"fan_out"`` it sets the effective column std to
        ``init_gain / sqrt(out_spatial)``. No-op for ``"eye"``; renormalized away under
        ``use_weight_norm=True``. None (default) picks it from ``activation`` and the kernel size
        under ``"fan_out"`` without weight normalization: ``1/sqrt(kh*kw)`` without an activation,
        ``sqrt(2/(kh*kw))`` with ``jax.nn.relu``, and a ``ValueError`` for any other activation,
        which needs an explicit value. These are the gains of :class:`HyperboloidFGGLinear` divided
        by the square root of the kernel area: the HCat of a window sums the squared spatial norms
        of its ``kh*kw`` pixels, and the division makes each output pixel's expected ``c‖y_s‖²``
        the window's mean of the per-pixel ``c‖x_s‖²``. For every other scheme and under
        ``use_weight_norm=True``, None is 1 for every activation, so ``init="lorentz_kaiming"``
        draws the reference's weights with any activation. ``init_gain=1.0`` draws without a gain
        for every activation and kernel size.
    eps : float, optional
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    References
    ----------
    Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026).
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        rngs: nnx.Rngs,
        stride: int | tuple[int, int] = 1,
        padding: str = "SAME",
        pad_mode: str = "origin",
        activation: Callable | None = None,
        init: str = "fan_out",
        use_weight_norm: bool = False,
        init_kernel_scale: float | None = None,
        init_bias: float = 0.0,
        init_gain: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_channels, out_channels = operator.index(in_channels), operator.index(out_channels)
        if init_kernel_scale is not None and not use_weight_norm:
            raise ValueError("init_kernel_scale requires use_weight_norm=True")
        if padding not in ("SAME", "VALID"):
            raise ValueError(f"padding must be either 'SAME' or 'VALID', got '{padding}'")
        if pad_mode not in ("origin", "edge"):
            raise ValueError(f"pad_mode must be 'origin' or 'edge', got '{pad_mode}'")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.padding = padding
        self.pad_mode = pad_mode
        self.eps = eps
        self.dtype = dtype

        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        # HCat output ambient dim
        hcat_out_ambient = hcat_ambient_dim(in_channels=in_channels, kernel_size=self.kernel_size)

        # Trainable parameters — owned directly for flat parameter paths
        in_spatial = hcat_out_ambient - 1  # I
        out_spatial = out_channels - 1  # O

        self.activation = activation
        self.use_weight_norm = use_weight_norm

        # Euclidean weight U (I, O). Default "fan_out" std sqrt(1/out_spatial); init_gain scales the
        # random init (no-op for "eye"). The automatic gain is divided by sqrt(kh·kw), because the HCat
        # of the window sums the per-pixel squared spatial norms. Python ints, so the gain is a Python
        # float even for NumPy-integer kernel sizes (the same weights with and without x64).
        kh, kw = self.kernel_size
        U_init = _fgg_weight_init(
            rngs.params(),
            in_spatial,
            out_spatial,
            hcat_out_ambient,
            out_channels,
            init,
            param_dtype,
            init_gain=init_gain,
            activation=activation,
            use_weight_norm=use_weight_norm,
            kernel_area=int(kh) * int(kw),
        )

        # Weight normalization: decompose kernel = softplus(kernel_scale) * kernel_dir / ||kernel_dir||
        if use_weight_norm:
            self.kernel_dir = nnx.Param(U_init)  # (I, O) direction
            if init_kernel_scale is None:
                g_init_val = jnp.sqrt(jnp.asarray(1.0 / (hcat_out_ambient + out_channels), dtype=init_dtype(param_dtype)))
            else:
                g_init_val = _inv_softplus(init_kernel_scale)
            self.kernel_scale = nnx.Param(jnp.full((out_spatial,), g_init_val, dtype=param_dtype))  # (O,)
        else:
            self.kernel = nnx.Param(U_init)  # (I, O)

        self.bias = nnx.Param(jnp.full((out_spatial,), init_bias, dtype=param_dtype))  # (O,)

    def __call__(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """Forward pass through the FGG convolutional layer.

        Parameters
        ----------
        x : Array, shape (B, H, W, in_channels)
            Input feature map on the hyperboloid.
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        out : Array, shape (B, H', W', out_channels)
            Output feature map on the hyperboloid.
        """
        # Native HCat convolution: the HCat of each patch followed by `x @ V` is computed as
        # conv(spatial map, V's spatial rows) + (patch time) * (V's time row), without building the
        # (B, H', W', kh*kw, C) patch tensor. Same value as `extract_patches` + `hcat` +
        # `_fgg_linear_forward` up to rounding (see `_hcat_conv_operands`).
        manifold = _layer_hyperboloid(self.dtype, x)
        xs_BPQD, time_BHW1 = _hcat_conv_operands(x, manifold, self.kernel_size, self.stride, self.padding, self.pad_mode, c)

        # Unwrap the nnx.Param to a raw array before the helper (matching HyperboloidFGGLinear):
        # _get_effective_kernel is annotated Array | None and only worked here because
        # nnx.Param proxies array ops.
        # Computed in the wider of the parameter and input dtypes, as V in `_fgg_linear_forward`.
        U_IO = _get_effective_kernel(
            self.kernel[...] if not self.use_weight_norm else None,
            self.kernel_dir[...] if self.use_weight_norm else None,
            self.kernel_scale[...] if self.use_weight_norm else None,
            self.use_weight_norm,
            self.eps,
            dtype=jnp.promote_types(self.bias[...].dtype, xs_BPQD.dtype),
        )
        V_AiO = _fgg_spacelike_V(U_IO, self.bias[...], c, self.eps, xs_BPQD.dtype)  # (Ai, O), Ai = hcat ambient

        # The Minkowski product x @ V: a geometry dot whose terms cancel, so the convolution carries
        # the pin of the matmul it replaces (MATMUL_PRECISION, HIGHEST; see `_fgg_linear_forward`).
        # The time term is an elementwise product, which no matmul precision setting touches.
        z_BHWO = _hcat_conv_product(
            xs_BPQD, time_BHW1, V_AiO, self.kernel_size, self.stride, MATMUL_PRECISION
        )  # (B, H', W', O)
        batch, out_h, out_w, out_spatial = z_BHWO.shape

        # Activation and time reconstruction, as in `_fgg_linear_forward`.
        linear_out_NC = _fgg_point_from_product(z_BHWO.reshape(-1, out_spatial), c, self.activation)

        # Reshape back to spatial
        return linear_out_NC.reshape(batch, out_h, out_w, self.out_channels)


def _ilnn_logcat_scale(spatial_dim: int, num_points: int, dtype: DTypeLike) -> tuple[Array, Array]:
    """LogCat's digamma scale ``s`` and ``s²`` for ``num_points`` blocks of ``spatial_dim`` coordinates.

    The same ops as :func:`hyperbolix.manifolds.hyperboloid._log_radius_concat`: computed in float32
    (float64 for float64 points), then rounded to ``dtype``, so both give the same bits.
    """
    scale_dtype = jnp.float64 if dtype == jnp.float64 else jnp.float32
    half_d = jnp.asarray(spatial_dim / 2.0, dtype=scale_dtype)
    half_n = jnp.asarray(num_points * spatial_dim / 2.0, dtype=scale_dtype)
    scale_wide = jnp.exp(0.5 * (digamma(half_d) - digamma(half_n)))
    return scale_wide.astype(dtype), (scale_wide**2).astype(dtype)


def _ilnn_same_pads(size: int, kernel: int, stride: int) -> tuple[int, int]:
    """``SAME`` padding ``(before, after)`` along one axis, split as :func:`extract_patches` splits it."""
    out_size = (size + stride - 1) // stride
    pad = max((out_size - 1) * stride + kernel - size, 0)
    return pad // 2, pad - pad // 2


def _ilnn_conv_forward(
    x_BHWA: Float[Array, "batch height width in_channels"],
    kernel_OI: Array,
    bias_O1: Array,
    gyro_bias_O: Array | None,
    manifold: Hyperboloid,
    c: float,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: str,
    pad_mode: str,
    v_max: float,
) -> Float[Array, "batch out_height out_width out_channels"]:
    """LogCat + PLFC over every receptive field, without building the patches or the LogCat points.

    Per output pixel, LogCat of the ``K = kh·kw`` patch points ``x_k = (t_k, u_k)`` is the point
    ``(t', s·u_1, ..., s·u_K)`` with the digamma scale ``s`` and
    ``t' = sqrt(1/c + s²·Σ_k (t_k² - 1/c))``. The PLFC needs that point only through ``t'`` and the
    product of its spatial part with each kernel row ``z_o``, ``s·Σ_k ⟨u_k, z_o,k⟩``, which is a
    convolution of the spatial coordinates with the kernel reshaped to ``(kh, kw, D, O)`` (``z_o,k``
    is block ``k`` of row ``o``, in the row-major (h, w) order of LogCat). So:

    - ``Σ_k (t_k² - 1/c)`` is a window sum of the per-pixel map ``t² - 1/c``. It reads the time
      coordinates, as LogCat does: an ``inf`` time coordinate stays ``inf``. The origin gives
      ``t² - 1/c = 0`` and zero spatial coordinates, so ``pad_mode="origin"`` is the zero padding
      of both primitives; ``pad_mode="edge"`` pads the input by replication and runs ``VALID``.
    - the product is ``lax.conv_general_dilated`` at ``MATMUL_PRECISION``, the precision of the
      product it replaces in :func:`~hyperbolix.manifolds.hyperboloid._compute_mlr`.
    - the logits come from :func:`~hyperbolix.manifolds.hyperboloid._compute_mlr_from_products`,
      then the PLFC output stage (sinh lift, gyro-bias) runs as in the linear layer.

    Everything is computed in the manifold's dtype. Against the patch path (``extract_patches``,
    ``log_radius_concat``, ``_hyperboloid_plfc_forward``) the result differs by rounding only: the
    two sums run in a different order, ``s`` multiplies the product instead of each coordinate, and
    an origin padding pixel contributes an exact 0 instead of the rounding residue of
    ``sqrt(1/c)² - 1/c``.

    Dimension key (beyond the file's): D input spatial dim (A - 1), O output spatial dim
    (out_channels - 1), N = B·H'·W' output pixels.
    """
    x_BHWA = manifold._cast(x_BHWA)
    c_m = manifold._cast_c(c)
    kernel_OI = manifold._cast(kernel_OI)
    bias_O1 = manifold._cast(bias_O1)
    dtype = x_BHWA.dtype
    kernel_h, kernel_w = kernel_size
    _, height, width, ambient = x_BHWA.shape
    spatial_dim = ambient - 1  # D
    out_spatial = kernel_OI.shape[0]  # O

    pads_hw = ((0, 0), (0, 0))
    if padding == "SAME":
        pads_hw = (_ilnn_same_pads(height, kernel_h, stride[0]), _ilnn_same_pads(width, kernel_w, stride[1]))
        if pad_mode == "edge":
            x_BHWA = jnp.pad(x_BHWA, ((0, 0), *pads_hw, (0, 0)), mode="edge")
            pads_hw = ((0, 0), (0, 0))

    scale, scale_sq = _ilnn_logcat_scale(spatial_dim, kernel_h * kernel_w, dtype)

    # LogCat time coordinate of every patch, from the input time coordinates.
    time_term_BHW = x_BHWA[..., 0] ** 2 - 1.0 / c_m  # zero at the origin
    window_sum_BHW = jax.lax.reduce_window(
        time_term_BHW,
        np.zeros((), dtype=dtype),  # a concrete 0, so JAX recognizes the window sum (differentiable)
        jax.lax.add,
        window_dimensions=(1, kernel_h, kernel_w),
        window_strides=(1, *stride),
        padding=((0, 0), *pads_hw),
    )  # (B, H', W')
    time_sq_BHW = 1.0 / c_m + scale_sq * window_sum_BHW
    time_BHW = jnp.sqrt(floor_at(time_sq_BHW, MIN_NORM))

    # ⟨LogCat spatial part, z_o⟩ for every patch: a convolution with the kernel in LogCat's block order.
    kernel_HWDO = kernel_OI.reshape(out_spatial, kernel_h, kernel_w, spatial_dim).transpose(1, 2, 3, 0)
    conv_BHWO = jax.lax.conv_general_dilated(
        x_BHWA[..., 1:],
        kernel_HWDO,
        window_strides=stride,
        padding=pads_hw,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        precision=MATMUL_PRECISION,
    )  # (B, H', W', O)
    # The barrier keeps the constant factor out of the convolution. Under vmap XLA:GPU otherwise folds it into cuDNN's
    # fused convolution (conv_result_scale), which applies it in float32: float64 outputs were off by up to 6.6e-7
    # relative on an A100. Folding the scale into the kernel also avoids it but costs 1.7-1.9x forward under vmap there.
    zx_rem_BHWO = scale * jax.lax.optimization_barrier(conv_BHWO)

    batch, out_h, out_w, _ = conv_BHWO.shape
    v_NO = _compute_mlr_from_products(
        time_BHW.reshape(-1, 1), zx_rem_BHWO.reshape(-1, out_spatial), kernel_OI, bias_O1, c_m
    )  # (N, O), N = B*H'*W'
    out_NA = _hyperboloid_plfc_lift(v_NO, gyro_bias_O, manifold, c, v_max)  # (N, O+1)
    return out_NA.reshape(batch, out_h, out_w, out_spatial + 1)


class HyperboloidILNNConv2D(nnx.Module):
    """
    Intrinsic Lorentz Neural Network (ILNN) 2D convolutional layer (Hyperboloid model).

    Implements the Lorentz convolution of Shi et al. 2026, Eq. (11):
    ``y = PLFC(LogCat({x_patch}))``. Receptive-field points are combined with the
    log-radius-preserving concatenation (LogCat) and mixed across channels by the
    PLFC linear transform (MLR scores -> sinh diffeomorphism -> time
    reconstruction). This extends the HNN++ linearized-kernel convolution
    (Shimizu et al. 2020) by replacing the Euclidean FC and naive concatenation
    with their intrinsic Lorentz counterparts.

    Computation steps (per receptive field, mathematically):
        1) Take the receptive field (kernel_size x kernel_size) of hyperbolic points,
           padding with the manifold origin (or by edge replication) if needed
        2) Apply LogCat (log-radius-preserving concatenation) to combine receptive field points
        3) Pass through PLFC linear (MLR scores -> guard -> sinh -> time reconstruction)
        4) Optionally add an intrinsic gyro-bias ``y <- y (+) exp_0([0, b])``

    Steps 1-3 never build the patches or the LogCat points: the PLFC reads the LogCat point only
    through its time coordinate, a window sum of ``t² - 1/c`` over the receptive field, and the
    product of its spatial part with the kernel, a convolution of the spatial coordinates (see
    ``_ilnn_conv_forward``). The result equals the patch-by-patch computation up to rounding.

    Parameters
    ----------
    in_channels : int
        Number of input channels (ambient dimension, including time component)
    out_channels : int
        Number of output channels (ambient dimension, including time component)
    kernel_size : int or tuple[int, int]
        Size of the convolutional kernel
    input_space : str
        Type of the input tensor: ``"tangent"`` (tangent vectors at the origin, mapped onto the
        hyperboloid with ``expmap_0``) or ``"manifold"`` (hyperboloid points).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    stride : int or tuple[int, int]
        Stride of the convolution (default: 1)
    padding : str
        Padding mode, either 'SAME' or 'VALID' (default: 'SAME')
    pad_mode : str
        How to fill padding pixels for 'SAME' padding: ``"origin"`` fills with the
        manifold origin ``(sqrt(1/c), 0, ..., 0)`` (matching the Shi et al. 2026
        reference, which clamps zero-padded times up to ``sqrt(1/c)``), ``"edge"``
        replicates border values (default: ``"origin"``).
    v_max : float
        Output-side guard: the sinh argument ``sqrt(c)*v`` is hard-clipped to
        ``±v_max``, bounding the output spatial norm by ``sinh(v_max)/sqrt(c)``
        (default: 10.0, matching the Shi et al. 2026 reference implementation).
        The clip is a plain ``jnp.clip``, not a smooth clamp, so it zeroes the
        gradient in the saturated tail (matching the sibling PLFC layer).
    use_gyro_bias : bool
        If True, add a learnable intrinsic bias via Lorentz gyroaddition,
        ``y <- y (+) exp_0([0, b])`` with ``b`` initialized to zero — the gyrogroup
        identity, so the bias is a no-op at initialization (default: False).
    init_scale : float or None
        Standard deviation of the normal kernel init. The default ``None`` resolves
        to the fan-out, norm-preserving value ``sqrt(1 / out_spatial)`` with
        ``out_spatial = out_channels - 1`` (per-layer spatial-norm gain ~= 1; see
        Notes). Pass ``init_scale=0.02`` to restore the Shi et al. 2026 PLFC
        reference value bit-for-bit, or ``1.0`` for the old HNN++-style init
        (Shimizu et al. 2020) — note that large values push the pre-guard scores
        into the ``v_max`` saturation regime (default: None).
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    Weight Initialization:
        The default ``std = sqrt(1 / out_spatial)`` is norm-preserving: near the origin,
        the PLFC chain linearizes to ``y_s ~= W u_s``, where the LogCat input ``u_s``
        already preserves the per-pixel spatial radius, so entry std ``1 / sqrt(out_spatial)``
        gives unit RMS gain across widths.

        The reference value ``0.02`` was tuned against a LogCat implementation with a
        reversed digamma sign that amplified the spatial radius by ``~sqrt(N)`` per block.
        Under the corrected LogCat, ``0.02`` is strongly contractive and collapses deep
        stacks toward the origin; use ``init_scale=0.02`` only to reproduce the reference
        regime.

    JIT Compatibility:
        This layer is designed to work with nnx.jit. Configuration parameters (padding, pad_mode,
        input_space, v_max) are treated as static and baked into the compiled function.

    Manifold methods:
        The forward pass forms LogCat and the MLR scores with the ``Hyperboloid`` formulas directly
        (a window sum, a convolution and ``_compute_mlr_from_products``), not through
        ``Hyperboloid.log_radius_concat`` or ``Hyperboloid.compute_mlr``.

    See Also
    --------
    HyperboloidPLFCLinear : The underlying PLFC linear layer.
    hyperbolix.manifolds.hyperboloid.Hyperboloid.log_radius_concat : The LogCat operation.

    References
    ----------
    Xianglong Shi, Ziheng Chen, Yunhan Jiang, and Nicu Sebe. "Intrinsic Lorentz Neural Network."
        ICLR 2026, arXiv:2602.23981 (Sec. 4.3: Lorentz convolution, log-radius concatenation).
    Shimizu Ryohei, Yusuke Mukuta, and Tatsuya Harada. "Hyperbolic neural networks++."
        arXiv preprint arXiv:2006.08210 (2020).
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
        pad_mode: str = "origin",
        v_max: float = 10.0,
        use_gyro_bias: bool = False,
        init_scale: float | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_channels, out_channels = operator.index(in_channels), operator.index(out_channels)
        if padding not in ["SAME", "VALID"]:
            raise ValueError(f"padding must be either 'SAME' or 'VALID', got '{padding}'")
        if pad_mode not in ("origin", "edge"):
            raise ValueError(f"pad_mode must be 'origin' or 'edge', got '{pad_mode}'")
        if in_channels < 2:
            raise ValueError(
                f"in_channels must be at least 2 (ambient: the time coordinate plus one spatial channel), got {in_channels}"
            )
        if out_channels < 2:
            raise ValueError(
                f"out_channels must be at least 2 (ambient: the time coordinate plus one spatial channel), got {out_channels}"
            )
        _check_input_space(input_space)

        # Static configuration
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_space = input_space
        self.padding = padding
        self.pad_mode = pad_mode
        _assert_v_max_safe(v_max)
        self.v_max = v_max
        self.dtype = dtype

        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        # LogCat output ambient dim (same as HCat)
        logcat_out_ambient_dim = hcat_ambient_dim(in_channels=in_channels, kernel_size=self.kernel_size)

        # Trainable parameters — fan-out normal init: the PLFC chain linearizes to
        # y_spatial ~= W @ u_spatial near the origin and the fixed LogCat hands over the
        # per-pixel spatial radius, so std = 1/sqrt(out_spatial) makes the layer norm-preserving.
        out_spatial = out_channels - 1
        logcat_spatial = logcat_out_ambient_dim - 1
        if init_scale is None:
            # float(): `float.__pow__` is typed as returning Any, which would leave
            # `init_scale` at its declared `float | None` for the type checker.
            init_scale = float((1.0 / out_spatial) ** 0.5)
        kernel_init = init_scale * jax.random.normal(rngs.params(), (out_spatial, logcat_spatial), dtype=param_dtype)
        self.kernel = nnx.Param(kernel_init)
        self.bias = nnx.Param(jnp.zeros((out_spatial, 1), dtype=param_dtype))

        # Gyro-bias: spatial tangent vector at the origin, zero-initialized
        if use_gyro_bias:
            self.gyro_bias = nnx.Param(jnp.zeros((out_spatial,), dtype=param_dtype))
        else:
            self.gyro_bias = None

    def __call__(
        self,
        x: Float[Array, "batch height width in_channels"],
        c: float,
    ) -> Float[Array, "batch out_height out_width out_channels"]:
        """
        Forward pass through the ILNN hyperboloid convolutional layer (LogCat + PLFC).

        Parameters
        ----------
        x : Array of shape (batch, height, width, in_channels)
            Input feature map where each pixel is a point on the Hyperboloid manifold
        c : float
            Curvature of the input and output hyperboloid (positive).

        Returns
        -------
        out : Array of shape (batch, out_height, out_width, out_channels)
            Output feature map on the Hyperboloid manifold
        """
        manifold = _layer_hyperboloid(self.dtype, x)
        # Map to manifold if needed (static branch - JIT friendly)
        x = _map_input_to_manifold(x, manifold, self.input_space, c)

        # LogCat + PLFC per receptive field (Shi et al. 2026, Eq. 11), formed with a window sum and a
        # convolution instead of explicit patches; see `_ilnn_conv_forward`.
        return _ilnn_conv_forward(
            x,
            self.kernel[...],
            self.bias[...],
            self.gyro_bias[...] if self.gyro_bias is not None else None,
            manifold,
            c,
            self.kernel_size,
            self.stride,
            self.padding,
            self.pad_mode,
            self.v_max,
        )
