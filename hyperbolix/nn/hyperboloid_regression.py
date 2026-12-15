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

from hyperbolix.manifolds._mlr_common import _mlr_combined_arg, _offset_sign
from hyperbolix.manifolds.hyperboloid import _check_mlr_score_form, _mlr_combined_hyperboloid_w
from hyperbolix.manifolds.protocol import ScalarCurvature
from hyperbolix.utils.math_utils import asinh, sinh

from ..utils.precision import MATMUL_PRECISION
from ._helpers import init_dtype
from .hyperboloid_core import _spacelike_offsets, build_spacelike_V
from .hyperboloid_linear import _cast_to_compute_dtype, _check_input_space, _layer_hyperboloid


class HyperboloidFHCNNMLR(nnx.Module):
    """Multinomial linear regression head of HCNN (Bdeir et al. 2024) on the hyperboloid.

    The score of ``x`` for hyperplane ``k`` is ``‖z_k‖·asinh(A)/√c`` with
    ``A = √c·(cosh(rho)·⟨x_s, ẑ⟩ - sinh(rho)·x₀)``, the unit normal ``ẑ = z_k/‖z_k‖`` from the ``kernel``
    row and the scaled offset ``rho = √c·bias_k`` (``Hyperboloid.compute_mlr``). A tangent input is
    first mapped onto the hyperboloid with ``expmap_0``.

    Parameters
    ----------
    in_dim : int
        Ambient input dimension (spatial + 1, the time coordinate included).
    out_dim : int
        Number of outputs (one score per hyperplane).
    input_space : str
        ``"tangent"`` (a tangent vector at the origin) or ``"manifold"`` (a hyperboloid point).
        Static.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    score_form : str
        How the score's ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``, as
        in ``Hyperboloid.compute_mlr``. ``"combined"`` regroups the argument so that a large offset
        ``|√c·bias|`` does not multiply the float32 error of a far input near its hyperplane, as it
        does in the direct form. It evaluates one
        (batch, out_dim, in_dim - 1) array of differences, where the direct form is one matrix
        product. Its gradient can hold that array in memory: in float32 it is 0.52 GB at batch 256,
        1,000 classes and 512 spatial dimensions. ``"direct"`` is therefore the choice for many
        classes or a large batch, and ``"combined"`` for inputs far from the origin near a hyperplane
        with a large offset. Static, like ``input_space``.

    Notes
    -----
    The combined form gives the direct form's value for an input on the sheet of the ``c`` passed
    at call time, and its derivatives for an input built with that ``c`` (``input_space="tangent"``,
    or a ``"manifold"`` input from a layer that takes ``c``). At a fixed stored input the derivative
    in ``c`` differs from the direct form's, and the gradient in the input differs from it by a
    multiple of the sheet's normal, in every coordinate, not only the time coordinate. Accuracy of
    both forms:
    ``docs/user-guide/numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers``.

    References
    ----------
    Ahmad Bdeir, Kristian Schwethelm, and Niels Landwehr. "Fully hyperbolic convolutional neural networks for computer vision."
        ICLR 2024 (arXiv:2303.15919).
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
    ):
        _check_input_space(input_space)
        _check_mlr_score_form(score_form)

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype
        self.score_form = score_form

        # The kernel is spatial (its time coordinate at the origin is 0), so the fan-in is in_dim - 1.
        # std = (2 * in_spatial * out_dim)^{-0.5}, as in the Poincaré MLR heads.
        in_spatial = in_dim - 1
        std = (1.0 / jnp.sqrt(jnp.asarray(2.0 * in_spatial * out_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_spatial), dtype=param_dtype) * std)
        self.bias = nnx.Param(jax.random.normal(rngs.params(), (out_dim, 1), dtype=param_dtype) * 0.01)

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Multinomial linear regression scores.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Hyperboloid points (``input_space="manifold"``) or tangent vectors at the origin
            (``input_space="tangent"``), ambient coordinates on the last axis, time first.
        c : float
            Curvature of the input hyperboloid (positive).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Multinomial linear regression scores.
        """
        manifold = _layer_hyperboloid(self.dtype, x)
        if self.input_space == "tangent":
            x = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x, c)

        res = manifold.compute_mlr(
            x,
            self.kernel[...],
            self.bias[...],
            c,
            score_form=self.score_form,
        )

        return res


class HyperboloidFGGMLR(nnx.Module):
    """FGG Lorentz multinomial logistic regression head (Klis et al. 2026, Eq. 23).

    The logits are signed scaled distances to hyperplanes, ``asinh(√c·(x @ V))/√c``, with the
    metric absorbed into the spacelike matrix ``V`` built from the kernel and bias, as in the
    reference ``fc_mlr``. Column ``k`` of ``V`` is ``(-n·sinh(beta), w·cosh(beta))`` with ``w`` the
    kernel column, ``n = √(‖w‖² + eps)``, ``beta = -√c·b·g/n`` (clamped to ±100) and
    ``g = ‖w‖²/(‖w‖² + eps)``. The logit is therefore ``asinh(n·A)/√c`` with the hyperboloid MLR
    argument ``A = √c·(cosh(beta)·q - sinh(beta)·x₀)``, ``q = ⟨x_s, w/n⟩``.

    Parameters
    ----------
    in_dim : int
        Input ambient dimension (D_in + 1), including time component.
    out_dim : int
        Number of outputs (one logit per hyperplane).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    init : str, optional
        Init of the hyperplane normals: ``"mlr"``, normal with ``std = sqrt(5/in_dim)``, or
        ``"default"``, uniform (default: ``"mlr"``).
    init_bias : float, optional
        Initial value for bias entries (default: 0.5).
    eps : float, optional
        Regularizer in ``n = √(‖w‖² + eps)`` (default: 1e-7).
    dtype : DTypeLike or None
        Compute and output dtype; None (default) uses the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The parameters
        are cast to the compute dtype.
    score_form : str
        How the logit's ``asinh`` argument is evaluated: ``"direct"`` (default), the product
        ``x @ V`` above, or ``"combined"`` (see Notes). The combined form evaluates one
        (batch, out_dim, in_dim - 1) array of differences, and its gradient can hold that array in
        memory: in float32 it is 0.52 GB at batch 256, 1,000 classes and 512 spatial dimensions.
        ``"direct"`` is therefore the choice for many classes or a large batch, and ``"combined"`` for
        inputs far from the origin near a hyperplane with a large offset. Static. Any other value
        raises ``ValueError``.

    Notes
    -----
    Near its hyperplane a float32 logit of the direct form loses about ``eps·n·e^{a+|beta|}/4``
    (``a`` the scaled radius of ``x``; about 0.3 at ``a = 10``, ``beta = 4`` on an A100). The
    combined form evaluates ``A`` as ``√c·(e^{-|beta|}·q - sinh(beta)·w)`` with
    ``w = x₀ - sign(beta)·q`` in chord form, as ``Hyperboloid.compute_mlr`` does; the normal
    ``w/n`` has norm ``√g < 1``, so the chord carries the deficit ``1 - g = eps/(‖w‖² + eps)`` in
    closed form. ``n``, ``beta``, ``ẑ``, the deficit and the offset factors are formed in the wider
    of the parameter and input dtypes and rounded once, as ``V`` is for the direct form, and the
    product ``x_s @ ẑ`` stays at ``MATMUL_PRECISION``. It has the direct form's value for an input
    on the sheet of the ``c`` passed at call time, and its derivatives for an input built with that
    ``c``; at a fixed stored input the derivative in ``c`` and the input gradient differ by a
    multiple of the sheet's normal, as for ``HyperboloidFHCNNMLR``. An infinite or NaN time
    coordinate gives NaN logits for its row. Past ``|beta| = 87.8`` (float32) both forms compute
    with the clipped ``sinh`` of ``math_utils``.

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
        score_form: str = "direct",
    ):
        if init not in ("default", "mlr"):
            raise ValueError(f"init must be 'default' or 'mlr', got '{init}'")
        _check_mlr_score_form(score_form)

        in_spatial = in_dim - 1  # I
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.eps = eps
        self.dtype = dtype
        self.score_form = score_form

        # The reference computes std from the ambient dimension.
        key = rngs.params()
        if init == "mlr":
            std = jnp.sqrt(jnp.asarray(5.0 / in_dim, dtype=init_dtype(param_dtype))).astype(param_dtype)
            self.kernel = nnx.Param(jax.random.normal(key, (in_spatial, out_dim), dtype=param_dtype) * std)
        else:  # default
            # The bound in `init_dtype(param_dtype)`, so a seed gives the same weights with and without x64.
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
        # V in the wider of the parameter and input dtypes, rounded once to the input dtype.
        v_dtype = jnp.promote_types(self.kernel[...].dtype, x_BAi.dtype)
        # Checked at every call: an attribute set to an unknown value must not select "direct" silently.
        _check_mlr_score_form(self.score_form)
        if self.score_form == "combined":
            return self._combined_logits(x_BAi, c, v_dtype)
        V_AiK = build_spacelike_V(self.kernel[...].astype(v_dtype), self.bias[...].astype(v_dtype), c, eps=self.eps)  # (Ai, K)
        V_AiK = V_AiK.astype(x_BAi.dtype)

        # Pinned HIGHEST: the metric is absorbed into V, so the Lorentz cancellation happens inside
        # one accumulation, and TF32 would leave ~1e-3 of the pre-cancellation magnitude in the logit.
        mink_BK = jnp.matmul(x_BAi, V_AiK, precision=MATMUL_PRECISION)  # (B, K)

        # Signed scaled distances, without norm scaling, as in the reference fc_mlr.
        sqrt_c = jnp.sqrt(c)
        logits_BK = asinh(sqrt_c * mink_BK) / sqrt_c  # (B, K)

        return logits_BK

    def _combined_logits(
        self, x_BAi: Float[Array, "batch in_dim"], c: Array, v_dtype: jnp.dtype
    ) -> Float[Array, "batch out_dim"]:
        """``score_form="combined"``: ``asinh(n·A)/√c`` with ``A`` in the hyperboloid's combined form."""
        dtype = x_BAi.dtype
        # Per-class quantities in the wider of the parameter and input dtypes, rounded once.
        kernel_IK, bias_K = self.kernel[...].astype(v_dtype), self.bias[...].astype(v_dtype)
        norm_sq_K, norm_K, beta_K = _spacelike_offsets(kernel_IK, bias_K, c, self.eps)  # (K,) each
        zh_KI = (kernel_IK / norm_K[None, :]).T  # w/n, norm √g < 1
        deficit_K = self.eps / (norm_sq_K + self.eps)  # 1 - g = 1 - ‖w/n‖², in closed form
        sign_K = _offset_sign(beta_K)
        exp_neg_abs_beta_K = jnp.exp(-(sign_K * beta_K))
        sinh_beta_K = sinh(beta_K)
        zh_KI = zh_KI.astype(dtype)
        norm_1K, deficit_1K, sign_1K, exp_neg_abs_beta_1K, sinh_beta_1K = (
            t.astype(dtype)[None, :] for t in (norm_K, deficit_K, sign_K, exp_neg_abs_beta_K, sinh_beta_K)
        )

        x0_B1, x_s_BI = x_BAi[:, 0:1], x_BAi[:, 1:]
        # Pinned HIGHEST, as the direct form's x @ V: q enters the argument as a difference.
        q_BK = jnp.einsum("bi,ki->bk", x_s_BI, zh_KI, precision=MATMUL_PRECISION)  # ⟨x_s, w/n⟩
        sqrt_c = jnp.sqrt(c)
        w_BK = _mlr_combined_hyperboloid_w(x0_B1, x_s_BI, q_BK, zh_KI, deficit_1K, sign_1K, sqrt_c, c)
        arg_BK = _mlr_combined_arg(q_BK, w_BK, exp_neg_abs_beta_1K, sinh_beta_1K)  # A/√c
        return asinh(sqrt_c * norm_1K * arg_BK) / sqrt_c  # (B, K)
