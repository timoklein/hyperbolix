"""Manifold metadata utilities for Riemannian optimization.

This module provides ``ManifoldParam``, an ``nnx.Param`` subclass that marks
parameters as living on a Riemannian manifold.  Riemannian optimizers detect
these parameters via ``isinstance(param, ManifoldParam)`` and apply the
appropriate exponential-map / retraction updates automatically.

Design rationale:
- ``ManifoldParam`` is a thin ``nnx.Param`` subclass — all NNX machinery
  (state extraction, serialization, JIT) works unchanged
- Manifold and curvature are stored as standard Variable metadata kwargs,
  accessible via attribute access (``param.manifold``, ``param.curvature``)
- The manifold instance carries dtype control via ``_cast()``, so Riemannian
  optimizer operations automatically respect the layer's precision setting
- Supports a static curvature and a learnable one (a ``LearnableCurvature``
  instance, which the Riemannian optimizers evaluate from the parameter tree
  they update)

Example:
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>> from hyperbolix.optim import ManifoldParam, get_manifold_info
    >>>
    >>> # Create a parameter on the Poincaré manifold
    >>> manifold = Poincare(dtype=jnp.float64)
    >>> bias = ManifoldParam(
    ...     jnp.zeros((10,)),
    ...     manifold=manifold,
    ...     curvature=1.0,
    ... )
    >>>
    >>> # In optimizer: extract manifold info
    >>> manifold_info = get_manifold_info(bias)
    >>> if manifold_info is not None:
    ...     manifold_instance, c = manifold_info
    ...     # Apply Riemannian operations via public methods...
"""

from collections.abc import Sequence
from typing import Any

import jax
from flax import nnx

from hyperbolix.manifolds import Manifold
from hyperbolix.utils.curvature import LearnableCurvature


def _is_variable_leaf(x: Any) -> bool:
    """Treat ``nnx.Variable`` instances as pytree leaves.

    ``nnx.Variable`` is itself a registered pytree node whose single child is
    the raw array, so an unguarded ``tree_leaves`` unwraps a ``ManifoldParam``
    into an ``ArrayImpl`` and any ``isinstance`` check against the Variable
    type silently fails.  Every traversal that inspects Variable *types* (as
    opposed to values) must stop the descent here.
    """
    return isinstance(x, nnx.Variable)


def _check_curvature(curvature: Any) -> None:
    """Raise ``TypeError`` unless ``curvature`` is a static value or a ``LearnableCurvature``.

    Any other callable (a ``lambda``, a bound method, an ``nnx.Variable``) would be evaluated
    through a Python closure. Under ``nnx.jit`` that closure reads the concrete value from trace
    time, so the optimizer would keep stepping at a stale ``c`` without any error.
    """
    if isinstance(curvature, LearnableCurvature):
        return
    entries = curvature if isinstance(curvature, (tuple, list)) else (curvature,)
    if any(callable(entry) for entry in entries):
        raise TypeError(
            "ManifoldParam curvature must be a float (or a scalar array) or a LearnableCurvature instance, "
            f"got {type(curvature).__name__}. A callable such as `lambda: self.curvature()` is read through "
            "a closure that nnx.jit traces as a constant, so the optimizer would keep the c from trace time. "
            "For a learnable curvature pass the LearnableCurvature module itself "
            "(`ManifoldParam(value, manifold=..., curvature=self.curvature)`) and let the same optimizer "
            "update it (e.g. `wrt=nnx.Param`); the optimizer then reads c from its raw parameter."
        )


class ManifoldParam(nnx.Param):
    """``nnx.Param`` subclass for parameters living on a Riemannian manifold.

    Stores the manifold instance and curvature as Variable metadata kwargs,
    providing type-safe detection via ``isinstance(param, ManifoldParam)``.

    Parameters
    ----------
    value : array-like
        The parameter value (a JAX array).
    manifold : Manifold
        A manifold class instance (e.g., ``Poincare(dtype=jnp.float64)``).
    curvature : float or LearnableCurvature
        Either a static curvature value or the
        :class:`~hyperbolix.LearnableCurvature` module that the forward pass
        calls for this parameter's ``c``. A learnable curvature must be
        updated by the same Riemannian optimizer (its ``raw`` parameter in the
        optimizer's parameter tree): the optimizer evaluates ``c`` from that
        tree before and after the step, takes the step at the old ``c`` and
        moves the result onto the manifold of the new one. Any other callable
        raises ``TypeError``. Only a parameter in the optimizer's tree is moved
        (a frozen one with a ``None`` gradient too, which takes no step but is
        carried onto the new ``c``): one left out of the tree (by ``wrt``, a
        mask or a separate optimizer) stays
        where it is while ``c`` changes, without any error (off the sheet of
        the new ``c`` on the hyperboloid, outside the ball once a growing
        ``c`` shrinks it past the point); project it after each step
        (``manifold.proj_batch(param[...], c)``) or keep it in the same
        optimizer.

    Example
    -------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>> from hyperbolix.optim import ManifoldParam
    >>>
    >>> manifold = Poincare(dtype=jnp.float64)
    >>>
    >>> # Static curvature
    >>> bias = ManifoldParam(
    ...     jax.random.normal(jax.random.key(0), (10,)) * 0.01,
    ...     manifold=manifold,
    ...     curvature=1.0,
    ... )
    >>>
    >>> # Learnable curvature: pass the LearnableCurvature module itself
    >>> from hyperbolix import LearnableCurvature
    >>> class MyLayer(nnx.Module):
    ...     def __init__(self, rngs):
    ...         self.curvature = LearnableCurvature(init_c=1.0)
    ...         self.bias = ManifoldParam(
    ...             jax.random.normal(rngs.params(), (10,)) * 0.01,
    ...             manifold=manifold,
    ...             curvature=self.curvature,
    ...         )
    """

    def __init__(
        self,
        value: Any,
        *,
        manifold: Manifold,
        curvature: float | jax.Array | Sequence[float] | LearnableCurvature,
        **metadata: Any,
    ) -> None:
        _check_curvature(curvature)
        super().__init__(value, manifold=manifold, curvature=curvature, **metadata)


def mark_manifold_param(
    param: nnx.Param,
    manifold: Manifold,
    curvature: float | jax.Array | Sequence[float] | LearnableCurvature,
) -> ManifoldParam:
    """Create a ``ManifoldParam`` from an existing ``nnx.Param``.

    This is a convenience wrapper around ``ManifoldParam``.  Prefer using
    ``ManifoldParam`` directly in new code.

    Parameters
    ----------
    param : nnx.Param
        The parameter whose value will be copied into a new ``ManifoldParam``.
    manifold : Manifold
        A manifold class instance.
    curvature : float or LearnableCurvature
        Static curvature value or the ``LearnableCurvature`` module the
        forward pass uses (see :class:`ManifoldParam`).

    Returns
    -------
    ManifoldParam
        A new ``ManifoldParam`` wrapping the same array value.
    """
    return ManifoldParam(param[...], manifold=manifold, curvature=curvature)


def get_manifold_info(param: nnx.Variable) -> tuple[Manifold, Any] | None:
    """Extract manifold information from a parameter.

    Parameters
    ----------
    param : nnx.Variable
        The parameter to extract manifold info from.

    Returns
    -------
    manifold_info : tuple of (Manifold, curvature) or None
        If the parameter is a ``ManifoldParam``:
            - manifold: The manifold class instance
            - curvature: The current curvature value (a ``LearnableCurvature``
              is evaluated now, eagerly; the optimizers do not use this helper)
        Otherwise ``None``.

    Example
    -------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>> from hyperbolix.optim import ManifoldParam, get_manifold_info
    >>>
    >>> param = ManifoldParam(jnp.zeros((3,)), manifold=Poincare(), curvature=1.0)
    >>> grad = jnp.ones((3,))
    >>> manifold_info = get_manifold_info(param)
    >>> if manifold_info is not None:
    ...     manifold, c = manifold_info
    ...     rgrad = manifold.egrad2rgrad(grad, param[...], c)
    """
    if not isinstance(param, ManifoldParam):
        return None

    manifold = param.manifold
    curvature_value = param.curvature
    if callable(curvature_value):
        curvature_value = curvature_value()

    return (manifold, curvature_value)


def has_manifold_params(params_pytree: Any) -> bool:
    """Check if a parameter pytree contains any manifold parameters.

    Parameters
    ----------
    params_pytree : Any
        A pytree of parameters (typically from ``nnx.state(model, nnx.Param)``).
        A bare ``ManifoldParam`` or an ``nnx.Module`` also works.

    Returns
    -------
    has_manifold : bool
        True if any parameter in the pytree is a ``ManifoldParam``.

    Example
    -------
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>> from hyperbolix.optim import ManifoldParam, has_manifold_params
    >>>
    >>> class Model(nnx.Module):
    ...     def __init__(self):
    ...         self.bias = ManifoldParam(jnp.zeros((3,)), manifold=Poincare(), curvature=1.0)
    ...         self.scale = nnx.Param(jnp.ones((3,)))
    >>>
    >>> has_manifold_params(nnx.state(Model(), nnx.Param))
    True
    >>> has_manifold_params(nnx.state(nnx.Linear(2, 2, rngs=nnx.Rngs(0)), nnx.Param))
    False
    """
    from jax import tree_util

    # is_leaf is required, not an optimization: without it the traversal
    # descends through each Variable to its raw array and the isinstance
    # check below can never fire.  See _is_variable_leaf.
    leaves = tree_util.tree_flatten(params_pytree, is_leaf=_is_variable_leaf)[0]
    return any(isinstance(leaf, ManifoldParam) for leaf in leaves)
