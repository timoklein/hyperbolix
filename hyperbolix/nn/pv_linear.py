"""Proper velocity fully connected layer (Chen et al. 2026, Thm. 5.3 / Eq. 22).

Dimension key:
  B: batch size       I: input dimension       O: output dimension
"""

import operator
from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds.proper_velocity import ProperVelocity

from ..utils.math_utils import _exp_overflow_bound, sinh


def _pv_fc_forward(
    x_BI: Float[Array, "batch in_dim"],
    kernel_OI: Array,
    bias_O1: Array,
    manifold: ProperVelocity,
    c: float,
    input_space: str,
    activation: Callable[[Array], Array] | None = None,
) -> Float[Array, "batch out_dim"]:
    """PV fully connected forward shared by ``PVLinear`` and ``PVConv2D``.

    Lifts a tangent input by ``expmap_0``, computes the MLR scores ``v`` (``manifold.compute_mlr``),
    applies the optional ``activation`` and returns ``sinh(√c·v)/√c``. No clip: a score past ``sinh``'s
    overflow gives ``±inf``, and a non-finite ``v`` passes through.
    """
    if input_space == "tangent":
        x_BI = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x_BI, c)

    v_BO = manifold.compute_mlr(x_BI, kernel_OI, bias_O1, c)

    if activation is not None:
        v_BO = activation(v_BO)

    sqrt_c = jnp.sqrt(jnp.asarray(c, dtype=v_BO.dtype))
    arg_BO = sqrt_c * v_BO
    # Past `math_utils.sinh`'s argument clip the unclipped `jnp.sinh` takes over: it is right up to its overflow
    # and then ±inf, and it passes ±inf and NaN through, so a diverging row stays loud instead of saturating at the
    # clip's finite value. Below the clip the expm1-form `sinh` is the more accurate one.
    # The clip sits at log(finfo.max) (88.72 in float32), below sinh's own overflow at log(2·finfo.max) (89.42).
    clip = _exp_overflow_bound(arg_BO.dtype)
    return jnp.where(jnp.abs(arg_BO) <= clip, sinh(arg_BO), jnp.sinh(arg_BO)) / sqrt_c


class PVLinear(nnx.Module):
    """Proper velocity fully connected layer (Chen et al. 2026, Thm. 5.3 / Eq. 22).

        y_k = (1/√c) · sinh(√c · v_k(x)),

    with ``v_k(x)`` the PV multinomial-logistic-regression signed margin of Eq. 19
    (``ProperVelocity.compute_mlr``). The optional ``activation`` on ``v`` is the paper's Eq. 23
    ablation.

    Parameters
    ----------
    in_dim : int
        Input dimension.
    out_dim : int
        Output dimension.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    input_space : str
        ``'tangent'`` (lifted by ``expmap_0`` first) or ``'manifold'`` (PV points). Static.
    activation : Callable[[Array], Array] | None
        Optional activation on ``v`` before the outer sinh (paper Eq. 23); default None.
    init_scale : float | None
        Standard deviation of the normal kernel init. ``None`` (the default) is He scaling
        ``sqrt(2 / in_dim)``, which preserves variance through ReLU stacks, since for small scores
        the layer is a Euclidean linear map. For a final layer directly before a softmax or MSE loss,
        pass e.g. ``1e-2``, the paper's ``PVManifoldMLR`` init for ``O(1)``-variance features. The
        bias starts uniform in ``[-1e-3, 1e-3]``, as in the paper's code.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the parameters (default: jnp.float32).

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
        activation: Callable[[Array], Array] | None = None,
        init_scale: float | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        in_dim, out_dim = operator.index(in_dim), operator.index(out_dim)
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.activation = activation
        self.dtype = dtype

        # A Python float either way: weakly typed, never promotes the kernel.
        std = (2.0 / in_dim) ** 0.5 if init_scale is None else float(init_scale)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std)
        self.bias = nnx.Param(jax.random.uniform(rngs.params(), (out_dim, 1), dtype=param_dtype, minval=-1e-3, maxval=1e-3))

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Apply the layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input, PV points or tangent vectors at the origin as set by ``input_space``.
        c : float
            Curvature.

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Points in the PV model.
        """
        return _pv_fc_forward(
            x,
            self.kernel[...],
            self.bias[...],
            ProperVelocity(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype)),
            c,
            self.input_space,
            self.activation,
        )
