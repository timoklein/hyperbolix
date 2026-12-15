"""Proper Velocity multinomial logistic regression head (Chen et al. 2026, Thm. 5.2 / Eq. 19).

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
    """Multinomial logistic regression head on the proper-velocity model (Chen et al. 2026, Thm. 5.2).

    Returns the Euclidean signed margin to each PV hyperplane, ``(‖z‖/√c)·asinh(A)`` with
    ``A = cosh(rho)·√c·⟨x, ẑ⟩ - sinh(rho)·√(1 + c‖x‖²)``, ``ẑ = z/‖z‖`` from the ``kernel`` row and
    ``rho = √c·bias`` (``ProperVelocity.compute_mlr``), for a softmax cross-entropy loss. A tangent
    input is first mapped with ``expmap_0``. The kernel init, normal with ``std = 1e-2``, and the
    bias init ``U(-1e-3, 1e-3)`` are the reference's.

    Parameters
    ----------
    in_dim : int
        Dimension of the input space.
    out_dim : int
        Dimension of the output space (number of classes).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    input_space : str
        ``"tangent"`` (a tangent vector at the origin) or ``"manifold"`` (a PV point). Static.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    score_form : str
        How the score's ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``, as
        in ``ProperVelocity.compute_mlr``. ``"combined"`` regroups the argument so that a large
        offset ``|√c·bias|`` does not multiply the float32 error of a far input near its
        hyperplane, as it does in the direct form. It evaluates one
        (batch, out_dim, in_dim) array of differences, where the direct form is one matrix product,
        and its gradient can hold that array in memory: in float32 it is 0.52 GB at batch 256, 1,000
        classes and dimension 512. ``"direct"`` is therefore the choice for many classes or a large
        batch, and ``"combined"`` for inputs far from the origin near a hyperplane with a large
        offset. With ``input_space="tangent"`` it scores the point ``expmap_0`` returns, as the
        direct form does. Static, like ``input_space``.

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

        # The reference's init (PVManifoldMLR.reset_parameters).
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * 1e-2)
        self.bias = nnx.Param(jax.random.uniform(rngs.params(), (out_dim, 1), dtype=param_dtype, minval=-1e-3, maxval=1e-3))

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """MLR logits.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            PV points or tangent vectors at the origin, per ``input_space``.
        c : float
            Curvature (positive).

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
