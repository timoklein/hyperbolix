"""Riemannian Adam (Bécigneul and Ganea, ICLR 2019, arXiv:1810.00760; Kingma and Ba, ICLR 2015).

Dimension key: P the parameter's shape, which varies per leaf; scalars carry no suffix.
"""

from typing import Any, NamedTuple

import jax.numpy as jnp
import optax

from ._riemannian_base import make_riemannian_optimizer


def _bias_corrected(moment: jnp.ndarray, beta: float, count: jnp.ndarray) -> jnp.ndarray:
    """``moment / (1 - beta**count)`` in float32 (float64 for a float64 moment), with and without x64.

    The correction is formed in that working dtype: as a JAX op on a Python float it would run in
    float64 under ``jax_enable_x64``, and a float32 leaf's step would depend on the flag. The quotient
    stays in the working dtype, so a bfloat16 or float16 leaf computes its step direction in float32
    and is cast to its own dtype only with the finished update.
    """
    work_dtype = jnp.float64 if moment.dtype == jnp.float64 else jnp.float32
    correction = 1 - jnp.asarray(beta, dtype=work_dtype) ** count
    return moment.astype(work_dtype) / correction


class RAdamState(NamedTuple):
    """State of ``riemannian_adam``.

    Attributes
    ----------
    m1 : Any
        Pytree of first-moment estimates, the moving average of the gradients.
    m2 : Any
        Pytree of second-moment estimates. A Euclidean leaf holds the elementwise moving average of
        squared gradients, with the parameter's shape; a ``ManifoldParam`` leaf of shape ``(..., D)``
        holds one scalar per point, the moving average of ``<g, g>_x``, with shape ``(..., 1)``.
    count : Array
        Step count, for the bias correction.
    """

    m1: Any
    m2: Any
    count: jnp.ndarray


def riemannian_adam(
    learning_rate: float | optax.Schedule,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    use_expmap: bool = True,
) -> optax.GradientTransformation:
    """Riemannian Adam, as an optax ``GradientTransformation``.

    For a ``ManifoldParam`` ``x`` with Riemannian gradient ``g = egrad2rgrad(grad, x, c)``, one step is

        m1 ← beta1·m1 + (1 - beta1)·g,    m2 ← beta2·m2 + (1 - beta2)·<g, g>_x,
        x' = expmap(-lr·m̂1/(sqrt(m̂2) + eps), x, c),    m1 ← ptransp(m1, x, x', c),

    with the bias-corrected moments ``m̂1``, ``m̂2`` and ``retraction`` in place of ``expmap`` when
    ``use_expmap=False``. As in geoopt, ``m2`` is one scalar per point, accumulated from the tangent
    inner product and not transported. Every other parameter gets plain Adam. Each step ends on the
    manifold (``expmap`` and ``retraction`` end with ``proj``, ``ptransp`` returns a tangent vector),
    so there is no geoopt-style ``stabilize`` option; re-projecting the moment with ``tangent_proj``
    would lose float32 accuracy far from the origin. A ``ManifoldParam`` whose curvature is a
    ``LearnableCurvature`` steps at the curvature before this update and is then carried onto the
    manifold of the updated curvature, whose raw parameter must be updated by this same optimizer.

    Parameters
    ----------
    learning_rate : float or optax.Schedule
        Learning rate, static or scheduled.
    beta1 : float, default=0.9
        Decay rate of the first-moment estimate.
    beta2 : float, default=0.999
        Decay rate of the second-moment estimate.
    eps : float, default=1e-8
        Constant added to ``sqrt(m̂2)`` in the denominator.
    use_expmap : bool, default=True
        Move by the exponential map (True) or by the first-order retraction (False), which is cheaper.

    Returns
    -------
    optax.GradientTransformation
        The optimizer, for use with ``nnx.Optimizer``.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.optim import riemannian_adam
    >>> from hyperbolix.nn import PoincareGaneaLinear
    >>>
    >>> layer = PoincareGaneaLinear(in_dim=10, out_dim=5, input_space="manifold", c=1.0, rngs=nnx.Rngs(0))
    >>> tx = riemannian_adam(learning_rate=0.001, use_expmap=True)
    >>> optimizer = nnx.Optimizer(layer, tx, wrt=nnx.Param)
    >>>
    >>> def loss_fn(model, x):
    ...     y = model(x, 1.0)
    ...     return jnp.sum(y ** 2)
    >>>
    >>> x = 0.1 * jax.random.normal(jax.random.key(1), (32, 10))  # points inside the unit ball
    >>> grads = nnx.grad(loss_fn)(layer, x)
    >>> _ = optimizer.update(layer, grads)
    """

    def manifold_leaf_fn(rgrad, moments, param_value, manifold_module, c, lr, count):
        m1_value, m2_value = moments

        new_m1 = beta1 * m1_value + (1 - beta1) * rgrad

        # Second moment: one scalar <g, g>_x per point. The buffer is (1,) on the nnx.Optimizer path (a (D,)
        # buffer from a raw-array init holds the same scalar); the division below broadcasts it.
        rgrad_sq = manifold_module.tangent_inner(rgrad, rgrad, param_value, c)
        rgrad_sq = jnp.asarray(rgrad_sq, dtype=rgrad.dtype)
        rgrad_sq = jnp.broadcast_to(rgrad_sq, m2_value.shape)
        new_m2 = beta2 * m2_value + (1 - beta2) * rgrad_sq

        m1_hat = _bias_corrected(new_m1, beta1, count)
        m2_hat = _bias_corrected(new_m2, beta2, count)

        lr_cast = lr.astype(m1_hat.dtype)
        direction = -lr_cast * m1_hat / (jnp.sqrt(m2_hat) + eps)

        # Transport m1 only; m2 is a scalar per point.
        return direction, (new_m1, new_m2), (0,)

    def euclidean_leaf_fn(grad_value, moments, lr, count):
        m1_value, m2_value = moments

        new_m1 = beta1 * m1_value + (1 - beta1) * grad_value
        new_m2 = beta2 * m2_value + (1 - beta2) * (grad_value**2)

        m1_hat = _bias_corrected(new_m1, beta1, count)
        m2_hat = _bias_corrected(new_m2, beta2, count)

        lr_cast = lr.astype(m1_hat.dtype)
        param_update = -lr_cast * m1_hat / (jnp.sqrt(m2_hat) + eps)

        return param_update, (new_m1, new_m2)

    return make_riemannian_optimizer(
        n_moments=2,
        state_cls=RAdamState,
        manifold_leaf_fn=manifold_leaf_fn,
        euclidean_leaf_fn=euclidean_leaf_fn,
        learning_rate=learning_rate,
        use_expmap=use_expmap,
        tangent_moments=(0,),
        point_scalar_moments=(1,),
    )
