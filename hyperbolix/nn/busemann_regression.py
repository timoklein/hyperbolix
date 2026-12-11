"""Busemann multinomial logistic regression (BMLR) heads for JAX/Flax NNX.

Dimension key:
  B: batch size
  I: in_spatial (direction dim)        K: out_dim
  Ai: in_ambient (Hyperboloid in_dim = I + 1)

Both heads return Euclidean logits via the Busemann point-to-horosphere distance
(Chen et al. 2026, Eq. 8): ``u_k(x) = -alpha_k·B^{v_k}(x) + b_k``. This is the
point-to-*horosphere* lineage (Chen/Atigh/Fan), distinct from the point-to-*hyperplane*
MLRs ``HyperboloidFHCNNMLR`` (Bdeir et al. 2024) and ``PoincarePPMLR``
(Shimizu et al. 2021). The Lorentz BMLR is the fastest hyperbolic MLR in the paper.
"""

import operator

import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.poincare import Poincare

from .busemann_core import _busemann_score, _init_weight_norm_params


class HyperboloidBusemannMLR(nnx.Module):
    """Busemann MLR classification head (Hyperboloid / Lorentz model).

    Computes per-class logits ``u_k(x) = -alpha_k·B^{v_k}(x) + b_k`` from the Lorentz Busemann
    function (point-to-horosphere distance), returning Euclidean logits — not manifold points.

    Parameters
    ----------
    in_dim : int
        Input ambient dimension (``d + 1``, time included).
    out_dim : int
        Number of classes.
    input_space : str
        ``"manifold"`` or ``"tangent"``: a tangent vector at the origin, ``(0, v_s)`` (the
        time slot is not read), scored where ``expmap_0`` would place it without forming the
        hyperboloid point, through whose float32 lift the gradients underflow from
        ``√c‖v_s‖ ≈ 29.4`` at c = 0.3 (``29.8`` at c = 1) and the point overflows at ``≈ 45``
        (``Hyperboloid._busemann_tangent``). Static for JIT.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    Notes
    -----
    Parameters use the weight-normalization split (``kernel`` directions, ``log_scale``
    log-magnitudes ``alpha = exp(log_scale)``, ``bias``); see :func:`busemann_core._busemann_score`.

    References
    ----------
    Chen, Schölkopf, and Sebe. "Hyperbolic Busemann Neural Networks." 2026, Sec. 3.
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
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_dim, out_dim = operator.index(in_dim), operator.index(out_dim)
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        if in_dim < 2:
            raise ValueError(f"in_dim must be at least 2 (ambient: the time coordinate plus one spatial input), got {in_dim}")
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}")

        self.dtype = dtype
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space

        # Direction dim is spatial (ambient - 1) for the Lorentz model.
        in_spatial = in_dim - 1
        self.kernel, self.log_scale, self.bias = _init_weight_norm_params(
            rngs, out_dim, in_spatial, std=in_spatial**-0.5, param_dtype=param_dtype
        )

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Forward pass returning Euclidean Busemann logits, shape (batch, out_dim)."""
        manifold = Hyperboloid(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        return _busemann_score(manifold, x, self.kernel[...], self.log_scale[...], self.bias[...], c, self.input_space)


class PoincareBusemannMLR(nnx.Module):
    """Busemann MLR classification head (Poincaré ball model).

    Computes per-class logits ``u_k(x) = -alpha_k·B^{v_k}(x) + b_k`` from the Poincaré Busemann
    function (point-to-horosphere distance), returning Euclidean logits — not manifold points.

    Parameters
    ----------
    in_dim : int
        Input spatial dimension (the ball has no time component).
    out_dim : int
        Number of classes.
    input_space : str
        ``"manifold"`` or ``"tangent"``: a tangent vector at the origin, scored where
        ``expmap_0`` would place it without forming the ball point, whose float32 lift stops at the
        ceiling ``√c‖v‖ ≈ 6.32`` at c = 1 (``Poincare._busemann_tangent``). Static for JIT.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).

    References
    ----------
    Chen, Schölkopf, and Sebe. "Hyperbolic Busemann Neural Networks." 2026, Sec. 3.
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
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_dim, out_dim = operator.index(in_dim), operator.index(out_dim)
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}")

        self.dtype = dtype
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space

        # Direction dim equals the spatial dim (no time component on the ball).
        in_spatial = in_dim
        self.kernel, self.log_scale, self.bias = _init_weight_norm_params(
            rngs, out_dim, in_spatial, std=in_spatial**-0.5, param_dtype=param_dtype
        )

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Forward pass returning Euclidean Busemann logits, shape (batch, out_dim)."""
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        return _busemann_score(manifold, x, self.kernel[...], self.log_scale[...], self.bias[...], c, self.input_space)
