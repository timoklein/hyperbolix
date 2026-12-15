"""Busemann fully connected (BFC) layers for JAX/Flax NNX.

Dimension key:
  B: batch size
  I: in_spatial (direction dim)        O: out_spatial
  Ai: in_ambient (Hyperboloid in_dim = I + 1)
  Ao: out_ambient (Hyperboloid out_dim = O + 1)

Each output coordinate is an activated Busemann logit ``φ(u_k(x))``,
``u_k(x) = -alpha_k·B^{v_k}(x) + b_k``, mapped back to the manifold in closed form (Chen et al.
2026, Thms. 4.1/4.2). An optional gyro-bias ``y ← y ⊕ exp_0(b)`` follows the paper's Sec. 4.2.
"""

import operator
from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare

from .busemann_core import _busemann_score, _init_weight_norm_params, busemann_fc_poincare_output
from .hyperboloid_core import sinh_lift_to_hyperboloid
from .hyperboloid_linear import _assert_v_max_safe


class HyperboloidBusemannLinear(nnx.Module):
    """Busemann fully connected (BFC) layer on the hyperboloid (Chen et al. 2026, Thm. 4.2).

    Each output spatial coordinate is the activated Busemann logit
    ``y_s,k = sinh(√c·φ(u_k))/√c`` with ``u_k = -alpha_k·B^{v_k}(x) + b_k``, and the time coordinate is
    ``√(1/c + ‖y_s‖²)``: the output map of ``HyperboloidPLFCLinear`` with a point-to-horosphere
    score in place of the point-to-hyperplane one.

    Parameters
    ----------
    in_dim : int
        Input ambient dimension (``d + 1``, time included).
    out_dim : int
        Output ambient dimension (``d_out + 1``, time included).
    input_space : str
        ``"manifold"`` or ``"tangent"``: a tangent vector at the origin, ``(0, v_s)`` (the time
        slot is not read), scored where ``expmap_0`` would place it without forming the point,
        whose float32 time coordinate overflows at ``√c‖v_s‖ ≈ 45`` (``c = 1``). Static.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    activation : Callable or None
        Euclidean activation ``φ`` on the Busemann logits (default: None, the identity). With
        ``tanh`` or None, a stack of these layers with nothing normalizing between them contracts
        to the origin at init. The default init gives kernel rows of norm
        ``(2·out_spatial)^-0.5``, and in float32 a square layer shrinks the scaled radius by about
        that factor (30 times at 512 dimensions, 12 times at 64), so the first layer's gradient
        vanishes. No init scale alone keeps the inputs of a stack apart, because every logit
        carries the direction-independent term ``alpha·log(cosh a)/√c``: below a critical scale the
        stack contracts, above it every input is driven to one common radius, and near the
        critical scale the outcome depends on the input's radius and on the depth. Put
        ``HyperboloidGyroBatchNorm`` followed by ``hyperboloid_tanh`` between the layers (it keeps
        the radius between 0.34 and 0.98, although the distance between two inputs still shrinks
        13 to 23 times over eight layers), or use an activation gain that offsets the init scale:
        ``tanh(4u)`` keeps the radius between 0.3 and 1.7, in a narrow window, while ``tanh(3u)``
        still contracts to the origin and ``tanh(8u)`` maps the batch onto one far point. Avoid
        ``relu``: at init the Busemann score is positive for all but a
        narrow cone of directions, so ``relu`` can zero every output and collapse the layer to the
        origin, a fixed point for the layers after it. See
        ``docs/user-guide/nn-layers.md#initialization-scales``.
    v_max : float
        Output-side guard: ``√c·φ(u)`` is clipped to ``±v_max`` before the ``sinh`` (default:
        10.0, the Shi et al. 2026 reference value).
    use_gyro_bias : bool
        If True, add a learnable bias ``y ← y ⊕ exp_0([0, b])`` by Lorentz gyroaddition, with ``b``
        initialized to 0, the identity (default: False).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    References
    ----------
    Chen, Schölkopf, and Sebe. "Hyperbolic Busemann Neural Networks." 2026, Thm. 4.2.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        activation: Callable[[Array], Array] | None = None,
        v_max: float = 10.0,
        use_gyro_bias: bool = False,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_dim, out_dim = operator.index(in_dim), operator.index(out_dim)
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        if in_dim < 2:
            raise ValueError(f"in_dim must be at least 2 (ambient: the time coordinate plus one spatial input), got {in_dim}")
        if out_dim < 2:
            raise ValueError(
                f"out_dim must be at least 2 (ambient: the time coordinate plus one spatial output), got {out_dim}"
            )

        _assert_v_max_safe(v_max)

        self.dtype = dtype
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.activation = activation
        self.v_max = v_max

        in_spatial = in_dim - 1
        out_spatial = out_dim - 1
        # The reference BFC init, from the spatial dims.
        self.kernel, self.log_scale, self.bias = _init_weight_norm_params(
            rngs, out_spatial, in_spatial, std=(2 * in_spatial * out_spatial) ** -0.5, param_dtype=param_dtype
        )

        if use_gyro_bias:
            self.gyro_bias = nnx.Param(jnp.zeros((out_spatial,), dtype=param_dtype))
        else:
            self.gyro_bias = None

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Forward pass returning a hyperboloid point, shape (batch, out_dim)."""
        manifold = Hyperboloid(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        u_BO = _busemann_score(manifold, x, self.kernel[...], self.log_scale[...], self.bias[...], c, self.input_space)
        if self.activation is not None:
            u_BO = self.activation(u_BO)
        y_BAo = sinh_lift_to_hyperboloid(u_BO, c, v_max=self.v_max)

        if self.gyro_bias is not None:
            # The paper's F(x) ⊕ b (Sec. 4.2); the reference code applies b ⊕ F(x), equal at init.
            bias_tangent_Ao = manifold.embed_spatial_0(self.gyro_bias[...].astype(y_BAo.dtype))
            bias_point_Ao = manifold.expmap_0(bias_tangent_Ao, c)
            y_BAo = jax.vmap(manifold.addition, in_axes=(0, None, None))(y_BAo, bias_point_Ao, c)

        return y_BAo


class PoincareBusemannLinear(nnx.Module):
    """Busemann fully connected (BFC) layer on the Poincaré ball (Chen et al. 2026, Thm. 4.1).

    With the activated Busemann logits ``φ(u_k)``, ``u_k = -alpha_k·B^{v_k}(x) + b_k``, the output
    is ``ω = sinh(√c·φ(u))/√c``, ``y = ω/(1 + √(1 + c‖ω‖²))``, then projected
    (``busemann_fc_poincare_output``).

    Parameters
    ----------
    in_dim : int
        Input spatial dimension (the ball has no time component).
    out_dim : int
        Output spatial dimension.
    input_space : str
        ``"manifold"`` or ``"tangent"``: a tangent vector at the origin, scored where ``expmap_0``
        would place it without forming the ball point, whose float32 lift stops at the ceiling
        ``√c‖v‖ ≈ 6.32`` (``c = 1``). Static.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    activation : Callable or None
        Euclidean activation ``φ`` on the Busemann logits (default: None, the identity). With
        ``tanh``, a stack of these layers with nothing normalizing between them contracts to the
        origin at init, as one of ``HyperboloidBusemannLinear`` does (see its ``activation``;
        measured for eight layers of 64 and 512 dimensions), and no init scale alone repairs it for
        every input radius and depth. Avoid ``relu``, for the reason given there.
    v_max : float
        Output-side guard: ``√c·φ(u)`` is clipped to ``±v_max`` before the ``sinh`` (default: 10.0).
    use_gyro_bias : bool
        If True, add a learnable bias ``y ← y ⊕ exp_0(b)`` by Möbius addition, with ``b``
        initialized to 0, the identity (default: False).
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    References
    ----------
    Chen, Schölkopf, and Sebe. "Hyperbolic Busemann Neural Networks." 2026, Thm. 4.1.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        activation: Callable[[Array], Array] | None = None,
        v_max: float = 10.0,
        use_gyro_bias: bool = False,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_dim, out_dim = operator.index(in_dim), operator.index(out_dim)
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}")

        _assert_v_max_safe(v_max)

        self.dtype = dtype
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.activation = activation
        self.v_max = v_max

        # No time component: spatial dim equals the model dim.
        in_spatial = in_dim
        out_spatial = out_dim
        self.kernel, self.log_scale, self.bias = _init_weight_norm_params(
            rngs, out_spatial, in_spatial, std=(2 * in_spatial * out_spatial) ** -0.5, param_dtype=param_dtype
        )

        if use_gyro_bias:
            self.gyro_bias = nnx.Param(jnp.zeros((out_spatial,), dtype=param_dtype))
        else:
            self.gyro_bias = None

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Forward pass returning a Poincaré ball point, shape (batch, out_dim)."""
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        u_BO = _busemann_score(manifold, x, self.kernel[...], self.log_scale[...], self.bias[...], c, self.input_space)
        if self.activation is not None:
            u_BO = self.activation(u_BO)
        y_BO = busemann_fc_poincare_output(u_BO, c, v_max=self.v_max)
        # A saturated float32 row can round onto or past the boundary.
        y_BO = jax.vmap(manifold.proj, in_axes=(0, None))(y_BO, c)

        if self.gyro_bias is not None:
            # The paper's F(x) ⊕ b (Sec. 4.2).
            bias_point_O = manifold.expmap_0(self.gyro_bias[...].astype(y_BO.dtype), c)
            y_BO = jax.vmap(manifold.addition, in_axes=(0, None, None))(y_BO, bias_point_O, c)

        return y_BO
