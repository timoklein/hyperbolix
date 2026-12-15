"""Proper Velocity regression layers for JAX/Flax NNX.

Implements the PV multinomial-logistic-regression layer from Chen et al. 2026
(Thm 5.2 / Eq. 19). Delegates to ``ProperVelocity.compute_mlr`` which returns
Euclidean logits suitable as input to a softmax-cross-entropy loss.

Dimension key:
  B: batch size       I: input dimension       P: number of classes (out_dim)
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds._mlr_common import _check_mlr_score_form
from hyperbolix.manifolds.proper_velocity import ProperVelocity


class PVMLR(nnx.Module):
    """
    Hyperbolic multinomial logistic regression layer (Proper Velocity model).

    Implements Chen et al. 2026, Thm 5.2 / Eq. 19, delegating to
    ``ProperVelocity.compute_mlr``. The output is the Euclidean signed margin
    to each PV hyperplane and is intended to be consumed by a standard
    softmax-cross-entropy classification loss.

    Computation steps:
        0) Optionally lift tangent-space input via ``expmap_0``.
        1) Compute the PV MLR scores via ``manifold.compute_mlr``.

    Parameters
    ----------
    in_dim : int
        Dimension of the input space.
    out_dim : int
        Dimension of the output space (number of classes).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    input_space : str
        Type of the input tensor, either 'tangent' or 'manifold'.
        Note: This is a static configuration — changing it after initialization
        requires recompilation.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    score_form : str
        How the score's ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``, as
        in :meth:`~hyperbolix.manifolds.proper_velocity.ProperVelocity.compute_mlr`. ``"combined"``
        regroups the argument so that a large offset ``|√c·bias|`` does not multiply the float32
        error of a far input near its hyperplane, as it does in the direct form. It evaluates one
        (batch, out_dim, in_dim) array of differences, where the direct form is one matrix product,
        and its gradient can hold that array in memory: in float32 it is 0.52 GB at batch 256, 1,000
        classes and dimension 512. ``"direct"`` is therefore the choice for many classes or a large
        batch, and ``"combined"`` for inputs far from the origin near a hyperplane with a large
        offset. With ``input_space="tangent"`` it scores the point ``expmap_0`` returns, as the direct form
        does. Static, like ``input_space``.

    Notes
    -----
    JIT Compatibility:
        The configuration parameters ``input_space`` and ``score_form`` are treated as static and
        will be baked into the compiled function.

    References
    ----------
    Chen et al. "Proper Velocity Neural Networks." ICLR 2026.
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
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        _check_mlr_score_form(score_form)

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype
        self.score_form = score_form

        # Kernel init: small normal with std = 1e-2 (matches paper reference
        # PVManifoldMLR.reset_parameters in the Chen et al. repo).
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * 1e-2)
        # Bias init: uniform U(-1e-3, 1e-3) (matches paper reference).
        self.bias = nnx.Param(jax.random.uniform(rngs.params(), (out_dim, 1), dtype=param_dtype, minval=-1e-3, maxval=1e-3))

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Forward pass through the PV regression layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor — PV manifold points or tangent-space vectors.
        c : float
            Manifold curvature.

        Returns
        -------
        res : Array of shape (batch, out_dim)
            MLR logits (Euclidean, suitable for cross-entropy).
        """
        manifold = ProperVelocity(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        if self.input_space == "tangent":
            x = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x, c)

        return manifold.compute_mlr(
            x,
            self.kernel[...],
            self.bias[...],
            c,
            score_form=self.score_form,
        )
