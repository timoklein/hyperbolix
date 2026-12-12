"""Hyperboloid regression layers for JAX/Flax NNX.

Dimension key:
  B: batch size
  I: in_spatial (in_dim - 1)    K: out_dim
  Ai: in_ambient (in_dim)
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.hyperboloid import _check_mlr_score_form
from hyperbolix.manifolds.protocol import ScalarCurvature
from hyperbolix.utils.math_utils import asinh

from ..utils.precision import MATMUL_PRECISION
from ._helpers import init_dtype
from .hyperboloid_core import build_spacelike_V
from .hyperboloid_linear import _cast_to_compute_dtype, _check_input_space, _layer_hyperboloid


class HyperboloidFHCNNMLR(nnx.Module):
    """
    Fully Hyperbolic Convolutional Neural Networks multinomial linear regression layer (Hyperboloid model).

    Computation steps:
        0) Project the input tensor onto the manifold (optional)
        1) Compute the multinomial linear regression score(s)

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (spatial + 1, the time coordinate included).
    out_dim : int
        Number of outputs (one score per hyperplane).
    input_space : str
        Type of the input tensor: ``"tangent"`` (a tangent vector at the origin, mapped onto the
        hyperboloid with ``expmap_0``) or ``"manifold"`` (a hyperboloid point).
        Note: This is a static configuration - changing it after initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    score_form : str
        How the score's ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``, as
        in :meth:`~hyperbolix.manifolds.hyperboloid.Hyperboloid.compute_mlr`. ``"combined"`` regroups
        the argument so that a large offset ``|√c·bias|`` no longer multiplies the float32 error of a
        far input near its hyperplane; it holds a (batch, out_dim, in_dim - 1) array of differences.
        Static, like ``input_space``.
    score_top_k : int or None
        Only with ``score_form="combined"``: evaluate every score in the direct form and only the
        ``score_top_k`` pairs of each input with the largest estimated float32 error of the direct
        form's score in the combined form, which shrinks the array to (batch, score_top_k,
        in_dim - 1). ``None`` (default): every pair. Static.

    Notes
    -----
    Score forms:
        The combined form, with or without ``score_top_k``, gives the direct form's value for an
        input on the sheet of the curvature ``c`` passed at call time, and its derivatives for an
        input built with that ``c`` (``input_space="tangent"``, or a ``"manifold"`` input from a
        layer that takes ``c``). At a fixed stored input the derivative in ``c`` differs from the
        direct form's, and the gradient in the input differs from it by a multiple of the sheet's
        normal (in every coordinate, not only the time coordinate); with ``score_top_k`` both change
        with the pairs selected.

    JIT Compatibility:
        This layer is designed to work with nnx.jit. The configuration parameters ``input_space``,
        ``score_form`` and ``score_top_k`` are treated as static and will be baked into the
        compiled function.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic convolutional neural networks for computer vision."
        arXiv preprint arXiv:2303.15919 (2023).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        score_form: str = "direct",
        score_top_k: int | None = None,
    ):
        _check_input_space(input_space)
        score_top_k = _check_mlr_score_form(score_form, score_top_k)

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype
        self.score_form = score_form
        self.score_top_k = score_top_k

        # Trainable parameters
        # kernel lies in the tangent space of the Hyperboloid origin, so the time coordinate along axis is zero
        # and the true fan-in is the spatial dimension (in_dim - 1), not in_dim. Uses the same
        # std = (2 * in_spatial * out_dim)^{-0.5} scaling as the library's Poincaré MLR heads; unscaled
        # normal(0, 1) gives row norms ≈ sqrt(in_dim - 1), which overwhelms the MLR output scaling.
        in_spatial = in_dim - 1
        std = (1.0 / jnp.sqrt(jnp.asarray(2.0 * in_spatial * out_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_spatial), dtype=param_dtype) * std)
        # Scalar bias (initialized to small random values)
        self.bias = nnx.Param(jax.random.normal(rngs.params(), (out_dim, 1), dtype=param_dtype) * 0.01)

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Forward pass through the hyperbolic regression layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor where the hyperbolic_axis is last
        c : float
            Curvature of the input hyperboloid (positive).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Multinomial linear regression scores
        """
        manifold = _layer_hyperboloid(self.dtype, x)
        # Map to manifold if needed (static branch - JIT friendly)
        if self.input_space == "tangent":
            x = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x, c)

        # Compute multinomial linear regression
        res = manifold.compute_mlr(
            x,
            self.kernel[...],
            self.bias[...],
            c,
            score_form=self.score_form,
            score_top_k=self.score_top_k,
        )

        return res


class HyperboloidFGGMLR(nnx.Module):
    """Fast and Geometrically Grounded Lorentz multinomial logistic regression.

    Outputs Euclidean logits (signed scaled distances to hyperplanes) using the
    FGG spacelike V construction. Unlike :class:`HyperboloidFHCNNMLR`, this layer
    uses the distance-to-hyperplane formulation matching the reference fc_mlr
    (``signed_dist2hyperplanes_scaled_angle``).

    Forward pass (matching reference fc_mlr):
        1. Build V_mink from (z, a)
        2. mink = x @ V_mink   (Minkowski inner products)
        3. logits = asinh(sqrt(c) * mink) / sqrt(c)   (signed scaled distances)

    Parameters
    ----------
    in_dim : int
        Input ambient dimension (D_in + 1), including time component.
    out_dim : int
        Number of outputs (one logit per hyperplane).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    init : str, optional
        Weight initialization scheme for hyperplane normals: ``"mlr"``
        (normal, std=sqrt(5/in_dim)) or ``"default"`` (uniform) (default: ``"mlr"``).
    init_bias : float, optional
        Initial value for bias entries (default: 0.5).
    eps : float, optional
        Numerical stability floor (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The parameters
        are cast to the compute dtype.

    References
    ----------
    Klis et al. "Fast and Geometrically Grounded Lorentz Neural Networks" (2026), Eq. 23.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        rngs: nnx.Rngs,
        init: str = "mlr",
        init_bias: float = 0.5,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if init not in ("default", "mlr"):
            raise ValueError(f"init must be 'default' or 'mlr', got '{init}'")

        in_spatial = in_dim - 1  # I
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.eps = eps
        self.dtype = dtype

        # Hyperplane normals (spatial) and bias offsets
        # Reference computes std from ambient dimension (in_dim)
        key = rngs.params()
        if init == "mlr":
            std = jnp.sqrt(jnp.asarray(5.0 / in_dim, dtype=init_dtype(param_dtype))).astype(param_dtype)
            self.kernel = nnx.Param(jax.random.normal(key, (in_spatial, out_dim), dtype=param_dtype) * std)
        else:  # default
            # The bound in float32, or float64 for float64 parameters (`init_dtype`), not always
            # float32: the same weights as before for every other `param_dtype`.
            stdv = 1.0 / jnp.sqrt(jnp.asarray(in_dim, dtype=init_dtype(param_dtype)))
            self.kernel = nnx.Param(
                jax.random.uniform(key, (in_spatial, out_dim), dtype=param_dtype, minval=-stdv, maxval=stdv)
            )
        self.bias = nnx.Param(jnp.full((out_dim,), init_bias, dtype=param_dtype))

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: ScalarCurvature,
    ) -> Float[Array, "batch out_dim"]:
        """Forward pass returning Euclidean logits.

        Parameters
        ----------
        x : Array, shape (B, Ai)
            Input points on the hyperboloid with curvature ``c``.
        c : float
            Curvature of the input hyperboloid (positive).

        Returns
        -------
        logits_BK : Array, shape (B, K)
            Euclidean logits (signed scaled distances to hyperplanes), K = out_dim.
        """
        x_BAi = _cast_to_compute_dtype(self.dtype, x)  # (B, Ai)
        c = jnp.asarray(c, dtype=x_BAi.dtype)  # the compute dtype decides, not a float64 `c`
        # 1. Build V_mink from (z, a) in the wider of the parameter and input dtypes, then round it
        # to the input dtype once (see `_fgg_linear_forward`); a no-op for equal dtypes.
        v_dtype = jnp.promote_types(self.kernel[...].dtype, x_BAi.dtype)
        V_AiK = build_spacelike_V(self.kernel[...].astype(v_dtype), self.bias[...].astype(v_dtype), c, eps=self.eps)  # (Ai, K)
        V_AiK = V_AiK.astype(x_BAi.dtype)

        # 2. Minkowski inner products, pinned HIGHEST: the metric is absorbed into V, so the
        # Lorentz cancellation happens inside one accumulation, and this is a decision quantity
        # (the MLR logits) — TF32 would leave ~1e-3 of the pre-cancellation magnitude in the
        # logit. The hidden FGG product (`_fgg_linear_forward`) is pinned for the same
        # cancellation. Measured on the sibling HyperboloidFHCNNMLR head (the same pinned
        # x @ V shape): its forward alone at B=1e7, 10 classes on an H100 is 2.6x (D=128) / 2.0x
        # (D=32) of a TF32 head, and 1.05x on a whole training step. This layer's own share was
        # not measured.
        mink_BK = jnp.matmul(x_BAi, V_AiK, precision=MATMUL_PRECISION)  # (B, K)

        # 3. Signed scaled distances (matching reference fc_mlr: no norm scaling)
        sqrt_c = jnp.sqrt(c)
        logits_BK = asinh(sqrt_c * mink_BK) / sqrt_c  # (B, K)

        return logits_BK
