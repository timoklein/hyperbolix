"""Busemann fully connected (BFC) layers for JAX/Flax NNX.

Dimension key:
  B: batch size
  I: in_spatial (direction dim)        O: out_spatial
  Ai: in_ambient (Hyperboloid in_dim = I + 1)
  Ao: out_ambient (Hyperboloid out_dim = O + 1)

Each output coordinate is a Busemann logit ``u_k(x) = -alpha_k·B^{v_k}(x) + b_k`` (optionally
passed through an activation ``φ``), then mapped back to the manifold in closed form
(Chen et al. 2026, Thms. 4.1/4.2):

  - Lorentz (Thm. 4.2):  ``y_s = sinh(√c·φ(u))/√c``, ``y_t = √(1/c + ‖y_s‖²)`` — the same
    ``sinh_lift_to_hyperboloid`` output map as the PLFC layer.
  - Poincaré (Thm. 4.1): ``ω = sinh(√c·φ(u))/√c``, ``y = ω / (1 + √(1 + c‖ω‖²))``.

An optional intrinsic gyro-bias ``y ← y ⊕ exp_0(b)`` is available (default off), matching the
paper's Sec. 4.2 generalization and ``HyperboloidPLFCLinear``'s gyro-bias convention.

``centered_score=True`` (default off, not part of the paper) drops the direction-independent part
``log(cosh a)/√c`` of ``B^{v_k}`` (``a = √c·d(0, x)``) and draws the kernel at fan-out scale; see the
classes' docstrings.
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
    """Busemann fully connected (BFC) layer (Hyperboloid / Lorentz model).

    Maps a hyperboloid point to a hyperboloid point (Chen et al. 2026, Thm. 4.2). Each output
    spatial coordinate is the activated Busemann logit ``φ(-alpha_k·B^{v_k}(x) + b_k)``; the point
    is recovered via the shared ``sinh_lift_to_hyperboloid`` output map (the same closed form
    as ``HyperboloidPLFCLinear``, but with a point-to-horosphere score instead of
    point-to-hyperplane).

    Parameters
    ----------
    in_dim : int
        Input ambient dimension (``d + 1``, time included).
    out_dim : int
        Output ambient dimension (``d_out + 1``, time included).
    input_space : str
        ``"manifold"`` or ``"tangent"``: a tangent vector at the origin, ``(0, v_s)`` (the
        time slot is not read), scored where ``expmap_0`` would place it without forming the
        hyperboloid point, whose float32 lift overflows at ``√c‖v_s‖ ≈ 45`` (c = 1); on CPU
        with jax 0.9.1 the input gradient through it degrades from ``≈ 43``
        (``Hyperboloid._busemann_tangent``). Static for JIT.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    activation : Callable or None
        Optional Euclidean activation ``φ`` applied to the Busemann logits (default: None, identity).
        With the default init, a stack of these layers contracts to the manifold origin at init
        when the activation is ``tanh`` or None and nothing normalizes between the layers. The init
        gives kernel rows of norm ``(2·out_spatial)^{-0.5}``, and a square layer shrinks the scaled
        radius by about that factor (30 times at 512 dimensions, 12 times at 64): eight layers of
        512 dimensions have scaled radius 0.87, 0.24, 0.022 and 6.9e-4 at the first four layer
        inputs and 0 at the last in float32, and the first layer's gradient vanishes (about 1e-13
        for a linear readout). No init scale alone gives a stack that keeps its inputs apart:
        every logit carries the same direction-independent term ``alpha·log(cosh a)/√c``, which
        grows quadratically with the input's scaled radius ``a`` near the origin. Below a critical
        scale a stack contracts to the origin; above it every input is driven to one common radius
        and the distances between inputs collapse; near the critical scale the outcome depends on
        the input's radius and on the depth. ``centered_score=True`` removes that term (see
        there). Two other remedies were measured with the default score. A normalization layer
        between the layers: ``HyperboloidGyroBatchNorm`` followed by ``hyperboloid_tanh`` keeps the radius
        between 0.34 and 0.98 and the first layer's kernel gradient at 0.1 to 0.2, although the
        distance between two inputs still shrinks 13 to 23 times over the eight layers. Or an
        activation gain that offsets the init scale: ``tanh(4u)`` keeps the radius between 0.3 and
        1.7, in a narrow window (``tanh(3u)`` still contracts to the origin, ``tanh(8u)`` maps the
        batch onto one far point). Avoid ``relu`` on the logits: at a random
        weight-normalized direction init, the Busemann score is positive for all but a narrow cone
        of directions, so ``relu`` can zero every output unit at once and collapse the whole layer
        to the manifold origin — a fixed point that self-reinforces through later layers.
    v_max : float
        Output-side guard: ``√c·φ(u)`` is hard-clipped to ``±v_max`` before the sinh
        diffeomorphism (default: 10.0, the Shi et al. 2026 reference value).
    use_gyro_bias : bool
        If True, add a learnable intrinsic bias ``y ← y ⊕ exp_0([0, b])`` via Lorentz
        gyroaddition, ``b`` zero-initialized (gyrogroup identity ⇒ no-op at init) (default: False).
    centered_score : bool
        If True, each logit is the Busemann logit without its direction-independent part::

            u_k(x) = -(alpha_k/√c)·log(1 - tanh(a)·⟨v_k, x̂⟩) + b_k = -alpha_k·(B^{v_k}(x) - log(cosh a)/√c) + b_k

        with ``a = √c·d(0, x)`` the input's scaled radius and ``x̂ = x_s/‖x_s‖`` its direction
        (``Hyperboloid._centered_busemann``, and ``_centered_busemann_tangent`` for tangent input;
        both cancellation-free). The option also selects the kernel init: ``N(0, 1/out_spatial)``
        (fan-out) instead of ``N(0, 1/(2·in_spatial·out_spatial))``, with ``alpha = ‖kernel_row‖``
        and a zero bias as before, so ``alpha ≈ √(in_spatial/out_spatial)``. The activation, the
        output map, ``v_max``, the gyro bias and ``input_space`` are unchanged. This is not the
        layer of Chen et al. 2026. It exists because no init scale makes an unnormalized stack of
        the default layer keep its inputs apart (see ``activation``): the removed term is the same
        for every output, so it carries nothing about the input's direction, and near the origin it
        adds about ``alpha·√K·a²/2`` to the norm of the K logits, so that the radius of a stack
        follows ``a → κ·a²`` there. The remaining term is at most ``-log(1 - tanh a)/√c`` in size,
        which grows linearly in ``a``. At the fan-out init the radius of such a stack then decays
        only slowly with depth. Static for JIT (default: False).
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
        centered_score: bool = False,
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
        self.centered_score = bool(centered_score)

        in_spatial = in_dim - 1
        out_spatial = out_dim - 1
        # van Spengler / reference BFC init, computed from the spatial dims; fan-out with the centered score.
        std = out_spatial**-0.5 if self.centered_score else (2 * in_spatial * out_spatial) ** -0.5
        self.kernel, self.log_scale, self.bias = _init_weight_norm_params(
            rngs, out_spatial, in_spatial, std=std, param_dtype=param_dtype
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
        u_BO = _busemann_score(
            manifold, x, self.kernel[...], self.log_scale[...], self.bias[...], c, self.input_space, self.centered_score
        )
        if self.activation is not None:
            u_BO = self.activation(u_BO)
        y_BAo = sinh_lift_to_hyperboloid(u_BO, c, v_max=self.v_max)

        if self.gyro_bias is not None:
            # Paper notation F(x) ⊕ b (Sec. 4.2), matching HyperboloidPLFCLinear's gyro-bias.
            # (The reference code applies b ⊕ F(x); the two coincide at the zero-init identity.)
            bias_tangent_Ao = manifold.embed_spatial_0(self.gyro_bias[...].astype(y_BAo.dtype))
            bias_point_Ao = manifold.expmap_0(bias_tangent_Ao, c)
            y_BAo = jax.vmap(manifold.addition, in_axes=(0, None, None))(y_BAo, bias_point_Ao, c)

        return y_BAo


class PoincareBusemannLinear(nnx.Module):
    """Busemann fully connected (BFC) layer (Poincaré ball model).

    Maps a Poincaré ball point to a Poincaré ball point (Chen et al. 2026, Thm. 4.1). Each
    output coordinate is the activated Busemann logit ``φ(-alpha_k·B^{v_k}(x) + b_k)``; the point is
    recovered via ``ω = sinh(√c·φ(u))/√c``, ``y = ω / (1 + √(1 + c‖ω‖²))``, then projected.

    Parameters
    ----------
    in_dim : int
        Input spatial dimension (the ball has no time component).
    out_dim : int
        Output spatial dimension.
    input_space : str
        ``"manifold"`` or ``"tangent"``: a tangent vector at the origin, scored where
        ``expmap_0`` would place it without forming the ball point, whose float32 lift stops at the
        ceiling ``√c‖v‖ ≈ 6.32`` at c = 1 (``Poincare._busemann_tangent``). Static for JIT.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    activation : Callable or None
        Optional Euclidean activation ``φ`` applied to the Busemann logits (default: None, identity).
        A stack of these layers without a normalization layer between them contracts to the origin
        at init in the same way as one of :class:`HyperboloidBusemannLinear` (see its ``activation``
        doc; measured for eight layers of 64 and 512 dimensions with ``tanh``), and no init scale
        alone repairs it for every input radius and depth; ``centered_score=True`` removes the
        cause (see there).
        Avoid ``relu`` on the logits, for the reason given there.
    v_max : float
        Output-side guard: ``√c·φ(u)`` is hard-clipped to ``±v_max`` before the sinh map
        (default: 10.0).
    use_gyro_bias : bool
        If True, add a learnable intrinsic bias ``y ← y ⊕ exp_0(b)`` via Möbius addition,
        ``b`` zero-initialized (gyrogroup identity ⇒ no-op at init) (default: False).
    centered_score : bool
        If True, each logit is the Busemann logit without its direction-independent part::

            u_k(x) = -(alpha_k/√c)·log(1 - tanh(a)·⟨v_k, x̂⟩) + b_k
                   = -(alpha_k/√c)·log(‖v_k - √c·x‖² / (1 + c‖x‖²)) + b_k

        with ``a = √c·d(0, x)`` and ``x̂ = x/‖x‖`` (``Poincare._centered_busemann``, and
        ``_centered_busemann_tangent`` for tangent input, where ``a = 2√c‖v‖``; both
        cancellation-free), i.e. ``B^{v_k}(x) - log(cosh a)/√c`` in place of ``B^{v_k}(x)``. The
        option also selects the kernel init: ``N(0, 1/out_spatial)`` (fan-out) instead of
        ``N(0, 1/(2·in_spatial·out_spatial))``, so ``alpha ≈ √(in_spatial/out_spatial)``. The
        activation, the output map, ``v_max``, the gyro bias and ``input_space`` are unchanged. This
        is not the layer of Chen et al. 2026; it exists because no init scale makes an unnormalized
        stack of the default layer keep its inputs apart (see ``activation`` and
        :class:`HyperboloidBusemannLinear`).
        Static for JIT (default: False).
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
        centered_score: bool = False,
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
        self.centered_score = bool(centered_score)

        # No time component: spatial dim equals the model dim.
        in_spatial = in_dim
        out_spatial = out_dim
        # Fan-out with the centered score (see HyperboloidBusemannLinear).
        std = out_spatial**-0.5 if self.centered_score else (2 * in_spatial * out_spatial) ** -0.5
        self.kernel, self.log_scale, self.bias = _init_weight_norm_params(
            rngs, out_spatial, in_spatial, std=std, param_dtype=param_dtype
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
        u_BO = _busemann_score(
            manifold, x, self.kernel[...], self.log_scale[...], self.bias[...], c, self.input_space, self.centered_score
        )
        if self.activation is not None:
            u_BO = self.activation(u_BO)
        y_BO = busemann_fc_poincare_output(u_BO, c, v_max=self.v_max)
        # The closed form lands strictly inside the ball in exact arithmetic, but a saturated float32
        # row can round onto or just past the boundary (√c·‖y‖ ≥ 1); proj pulls it back inside.
        y_BO = jax.vmap(manifold.proj, in_axes=(0, None))(y_BO, c)

        if self.gyro_bias is not None:
            # Paper notation F(x) ⊕ b (Sec. 4.2): Möbius addition with the bias point on the right.
            bias_point_O = manifold.expmap_0(self.gyro_bias[...].astype(y_BO.dtype), c)
            y_BO = jax.vmap(manifold.addition, in_axes=(0, None, None))(y_BO, bias_point_O, c)

        return y_BO
