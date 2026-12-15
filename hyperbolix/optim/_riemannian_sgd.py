"""Riemannian SGD with momentum (Bécigneul and Ganea, ICLR 2019, arXiv:1810.00760).

Dimension key: P the parameter's shape, which varies per leaf; scalars carry no suffix.
"""

from typing import Any, NamedTuple

import jax.numpy as jnp
import optax

from ._riemannian_base import make_riemannian_optimizer


class RSGDState(NamedTuple):
    """State of ``riemannian_sgd``.

    Attributes
    ----------
    momentum : Any
        Pytree of momentum terms, with the structure of the parameters.
    count : Array
        Step count, for the learning-rate schedule.
    """

    momentum: Any
    count: jnp.ndarray


def riemannian_sgd(
    learning_rate: float | optax.Schedule,
    *,
    momentum: float = 0.0,
    use_expmap: bool = True,
) -> optax.GradientTransformation:
    """Riemannian SGD with momentum, as an optax ``GradientTransformation``.

    For a ``ManifoldParam`` ``x`` with Euclidean gradient ``g``, one step is

        m ← momentum·m + egrad2rgrad(g, x, c),    x' = expmap(-lr·m, x, c),    m ← ptransp(m, x, x', c),

    with ``retraction`` in place of ``expmap`` when ``use_expmap=False``; every other parameter gets
    plain SGD with momentum. Each step ends on the manifold. A ``ManifoldParam`` whose curvature is a
    ``LearnableCurvature`` steps at the curvature before this update and is then carried onto the
    manifold of the updated curvature, whose raw parameter must be updated by this same optimizer.
    Works with ``nnx.Optimizer``, schedules and ``optax.chain``.

    Parameters
    ----------
    learning_rate : float or optax.Schedule
        Learning rate, static or scheduled.
    momentum : float, default=0.0
        Momentum coefficient; 0 disables momentum, 0.9 is typical.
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
    >>> from hyperbolix.optim import riemannian_sgd
    >>> from hyperbolix.nn import PoincareGaneaLinear
    >>>
    >>> layer = PoincareGaneaLinear(in_dim=10, out_dim=5, input_space="manifold", c=1.0, rngs=nnx.Rngs(0))
    >>> tx = riemannian_sgd(learning_rate=0.01, momentum=0.9, use_expmap=True)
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
        (mom_value,) = moments
        new_mom = momentum * mom_value + rgrad
        lr_cast = lr.astype(new_mom.dtype)
        direction = -lr_cast * new_mom
        ptransp_indices = (0,) if momentum > 0.0 else ()
        return direction, (new_mom,), ptransp_indices

    def euclidean_leaf_fn(grad_value, moments, lr, count):
        (mom_value,) = moments
        new_mom = momentum * mom_value + grad_value
        lr_cast = lr.astype(new_mom.dtype)
        param_update = -lr_cast * new_mom
        return param_update, (new_mom,)

    return make_riemannian_optimizer(
        n_moments=1,
        state_cls=RSGDState,
        manifold_leaf_fn=manifold_leaf_fn,
        euclidean_leaf_fn=euclidean_leaf_fn,
        learning_rate=learning_rate,
        use_expmap=use_expmap,
        tangent_moments=(0,) if momentum > 0.0 else (),
    )
