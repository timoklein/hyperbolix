"""Riemannian Adam optimizer for JAX/Flax NNX.

This module implements Riemannian Adam as a standard Optax GradientTransformation.
It automatically detects manifold parameters via metadata and applies appropriate
Riemannian operations (adaptive learning rates on manifolds), while treating
Euclidean parameters with standard Adam.

The optimizer supports:
- Adaptive learning rates with first and second moment estimation
- Parallel transport of first moments (second moments follow PyTorch scalar update)
- Both exponential map (exact) and retraction (first-order approximation)
- Mixed Euclidean/Riemannian parameter optimization

Algorithm (for manifold parameters):
    1. Convert Euclidean gradient to Riemannian gradient: grad = manifold.egrad2rgrad(grad, param, c)
    2. Update first moment: m1 = beta1 * m1 + (1 - beta1) * grad
    3. Update second moment: m2 = beta2 * m2 + (1 - beta2) * <grad, grad>_param
       (one scalar per manifold point, stored with shape (..., 1))
    4. Bias correction: m1_hat = m1 / (1 - beta1^t), m2_hat = m2 / (1 - beta2^t)
    5. Compute direction: direction = m1_hat / (sqrt(m2_hat) + eps)
    6. Move on manifold: new_param = manifold.expmap(-lr * direction, param, c)
    7. Transport moments: m1 = manifold.ptransp(m1, param, new_param, c)
                          # m2 accumulated via tangent inner product, no transport

For Euclidean parameters, standard Adam is applied.

Note: Tensor variables in the update loop match the parameter shape (P),
which varies per leaf. Scalars (lr, count, bias_correction) have no suffix.

References
----------
Bécigneul, Gary, and Octavian-Eugen Ganea. "Riemannian adaptive optimization methods."
    arXiv preprint arXiv:1810.00760 (2018).
Kingma, Diederik P., and Jimmy Ba. "Adam: A method for stochastic optimization."
    arXiv preprint arXiv:1412.6980 (2014).
"""

from typing import Any, NamedTuple

import jax.numpy as jnp
import optax

from ._riemannian_base import make_riemannian_optimizer


def _bias_correction(beta: float, count: jnp.ndarray, dtype: Any) -> jnp.ndarray:
    """``1 - beta**count`` in the moment's dtype, the same value with and without ``jax_enable_x64``.

    As a JAX op on a Python float it ran in float64 under x64 and promoted a float32 leaf's update to
    float64 before the cast back, so float32 steps depended on the flag. It is formed in float32 (float64
    for a float64 leaf), the value a float32 process always used, and cast to ``dtype``.
    """
    work_dtype = jnp.float64 if jnp.dtype(dtype) == jnp.float64 else jnp.float32
    return (1 - jnp.asarray(beta, dtype=work_dtype) ** count).astype(dtype)


class RAdamState(NamedTuple):
    """State for Riemannian Adam optimizer.

    Attributes
    ----------
    m1 : Any
        Pytree of first moment estimates (exponential moving average of gradients)
    m2 : Any
        Pytree of second moment estimates. For a Euclidean leaf the elementwise EMA of squared
        gradients, with the parameter's shape; for a ``ManifoldParam`` leaf of shape ``(..., D)``
        one scalar per manifold point, the EMA of ``<g, g>_x``, with shape ``(..., 1)``.
    count : Array
        Step count for bias correction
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
    """Create a Riemannian Adam optimizer as an Optax GradientTransformation.

    This optimizer automatically detects manifold parameters via metadata and
    applies Riemannian operations with adaptive learning rates, while treating
    Euclidean parameters with standard Adam.

    Parameters
    ----------
    learning_rate : float or optax.Schedule
        Learning rate (static or scheduled)
    beta1 : float, default=0.9
        Exponential decay rate for first moment estimates
    beta2 : float, default=0.999
        Exponential decay rate for second moment estimates
    eps : float, default=1e-8
        Small constant for numerical stability
    use_expmap : bool, default=True
        If True, use exponential map (exact geodesic).
        If False, use retraction (first-order approximation, faster).

    Returns
    -------
    optimizer : optax.GradientTransformation
        An Optax GradientTransformation that can be used with nnx.Optimizer

    Example
    -------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.optim import riemannian_adam
    >>> from hyperbolix.nn import PoincareGaneaLinear
    >>>
    >>> # Create model with manifold parameters
    >>> layer = PoincareGaneaLinear(in_dim=10, out_dim=5, input_space="manifold", c=1.0, rngs=nnx.Rngs(0))
    >>>
    >>> # Create Riemannian Adam optimizer
    >>> tx = riemannian_adam(learning_rate=0.001, use_expmap=True)
    >>> optimizer = nnx.Optimizer(layer, tx, wrt=nnx.Param)
    >>>
    >>> # Training step
    >>> def loss_fn(model, x):
    ...     y = model(x, 1.0)
    ...     return jnp.sum(y ** 2)
    >>>
    >>> x = 0.1 * jax.random.normal(jax.random.key(1), (32, 10))  # points inside the unit ball
    >>> grads = nnx.grad(loss_fn)(layer, x)
    >>> optimizer.update(layer, grads)  # Automatically handles manifold parameters

    Notes
    -----
    - Compatible with Optax combinators (optax.chain, schedules, etc.)
    - First moments are parallel transported for manifold parameters (matching PyTorch behaviour)
    - Second moments follow Geoopt/PyTorch: accumulated as tangent inner products without transport,
      one scalar per manifold point (stored with shape ``(..., 1)``; through 1.5 it was broadcast
      over the point's ``D`` coordinates)
    - A ``ManifoldParam`` whose curvature is a ``LearnableCurvature`` takes its step at the curvature
      before this update and is then carried onto the manifold of the updated curvature (see
      :class:`~hyperbolix.optim.ManifoldParam`); the curvature's raw parameter must be updated by
      this same optimizer
    - Works seamlessly with nnx.Optimizer wrapper
    - Parameters stay on manifold after updates (via expmap/retraction + projection)
    - There is no geoopt-style ``stabilize`` option because every step already ends on the manifold:
      ``expmap``/``retraction`` end with ``proj`` (the ball clip on Poincaré), and the first moment is
      moved with ``ptransp``, which returns a tangent vector by construction (on the Hyperboloid it
      rebuilds the time slot from tangency; on Poincaré every vector is tangent). geoopt's ``stabilize=1``,
      as HELM uses it, is therefore what this optimizer does at every step. Passing the already-tangent
      moment back through ``tangent_proj`` would only lose float32 accuracy far from the origin: 30 steps
      on the Hyperboloid at c = 0.5 from scaled radius 8 end 1.6e-4 from the float64 run without it and
      7.1e-2 with it, and NaN from radius 10 (``logs/2026-09-30_optim-stabilize/probe_large_radius.py``).
    """

    def manifold_leaf_fn(rgrad, moments, param_value, manifold_module, c, lr, count):
        m1_value, m2_value = moments

        # First moment: EMA of Riemannian gradients
        new_m1 = beta1 * m1_value + (1 - beta1) * rgrad

        # Second moment: EMA of the tangent inner product <g, g>_x, one scalar per point. The buffer
        # is (1,) on the nnx.Optimizer path (a (D,) buffer from a raw-array init broadcasts the same
        # scalar); the division below broadcasts it over the point's coordinates.
        rgrad_sq = manifold_module.tangent_inner(rgrad, rgrad, param_value, c)
        rgrad_sq = jnp.asarray(rgrad_sq, dtype=rgrad.dtype)
        rgrad_sq = jnp.broadcast_to(rgrad_sq, m2_value.shape)
        new_m2 = beta2 * m2_value + (1 - beta2) * rgrad_sq

        # Bias correction
        m1_hat = new_m1 / _bias_correction(beta1, count, new_m1.dtype)
        m2_hat = new_m2 / _bias_correction(beta2, count, new_m2.dtype)

        # Direction (expmap/retraction applied by base)
        lr_cast = lr.astype(m1_hat.dtype)
        direction = -lr_cast * m1_hat / (jnp.sqrt(m2_hat) + eps)

        # Parallel transport m1 only (index 0); m2 stays (no transport)
        return direction, (new_m1, new_m2), (0,)

    def euclidean_leaf_fn(grad_value, moments, lr, count):
        m1_value, m2_value = moments

        new_m1 = beta1 * m1_value + (1 - beta1) * grad_value
        new_m2 = beta2 * m2_value + (1 - beta2) * (grad_value**2)

        m1_hat = new_m1 / _bias_correction(beta1, count, new_m1.dtype)
        m2_hat = new_m2 / _bias_correction(beta2, count, new_m2.dtype)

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
