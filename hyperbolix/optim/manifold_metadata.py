"""``ManifoldParam``, the tag that marks a parameter as a point on a manifold.

``ManifoldParam`` is a thin ``nnx.Param`` subclass, so state extraction, serialization and JIT
work unchanged. It stores the manifold instance and the curvature as Variable metadata
(``param.manifold``, ``param.c``). The Riemannian optimizers detect it with ``isinstance`` and
run their Riemannian math in the manifold's dtype.
"""

from collections.abc import Sequence
from typing import Any

import jax
from flax import nnx

from hyperbolix.manifolds import Manifold
from hyperbolix.utils.curvature import LearnableCurvature


def _is_variable_leaf(x: Any) -> bool:
    """Treat ``nnx.Variable`` instances as pytree leaves.

    ``nnx.Variable`` is a pytree node whose child is the raw array, so an unguarded
    ``tree_leaves`` unwraps a ``ManifoldParam`` into an array and every ``isinstance`` check against
    the Variable type fails silently. Every traversal that inspects Variable types must stop here.
    """
    return isinstance(x, nnx.Variable)


def _check_curvature(curvature: Any) -> None:
    """Raise ``TypeError`` unless ``curvature`` (a ``ManifoldParam``'s ``c``) is a static value or a ``LearnableCurvature``.

    Any other callable (a ``lambda``, a bound method, an ``nnx.Variable``) would be evaluated
    through a Python closure. Under ``nnx.jit`` that closure reads the concrete value from trace
    time, so the optimizer would keep stepping at a stale ``c`` without any error.
    """
    if isinstance(curvature, LearnableCurvature):
        return
    entries = curvature if isinstance(curvature, (tuple, list)) else (curvature,)
    if any(callable(entry) for entry in entries):
        raise TypeError(
            "ManifoldParam c must be a float (or a scalar array) or a LearnableCurvature instance, "
            f"got {type(curvature).__name__}. A callable such as `lambda: self.curvature()` is read through "
            "a closure that nnx.jit traces as a constant, so the optimizer would keep the c from trace time. "
            "For a learnable curvature pass the LearnableCurvature module itself "
            "(`ManifoldParam(value, manifold=..., c=self.curvature)`) and let the same optimizer "
            "update it (e.g. `wrt=nnx.Param`); the optimizer then reads c from its raw parameter."
        )


class ManifoldParam(nnx.Param):
    """``nnx.Param`` subclass for a parameter that lives on a Riemannian manifold.

    The Riemannian optimizers detect it with ``isinstance(param, ManifoldParam)`` and update it
    along the manifold; every other parameter gets a Euclidean update.

    Parameters
    ----------
    value : array-like
        The parameter value.
    manifold : Manifold
        A manifold instance, e.g. ``Poincare(dtype=jnp.float64)``.
    c : float or LearnableCurvature
        A static curvature, or the ``LearnableCurvature`` module the forward pass calls for this
        parameter's ``c``; any other callable raises ``TypeError``. A learnable curvature must be
        trained by the same Riemannian optimizer, which takes the step at the old ``c`` and moves
        the result onto the manifold of the new one. A parameter left out of that optimizer's tree
        stays where it is while ``c`` changes, without an error; project it after each step with
        ``manifold.proj_batch(param[...], c)``.

    Examples
    --------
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
    ...     c=1.0,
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
    ...             c=self.curvature,
    ...         )
    """

    def __init__(
        self,
        value: Any,
        *,
        manifold: Manifold,
        c: float | jax.Array | Sequence[float] | LearnableCurvature,
        **metadata: Any,
    ) -> None:
        _check_curvature(c)
        super().__init__(value, manifold=manifold, c=c, **metadata)


def mark_manifold_param(
    param: nnx.Param,
    manifold: Manifold,
    c: float | jax.Array | Sequence[float] | LearnableCurvature,
) -> ManifoldParam:
    """Create a ``ManifoldParam`` holding the value of an existing ``nnx.Param``.

    Parameters
    ----------
    param : nnx.Param
        The parameter whose value the new ``ManifoldParam`` wraps.
    manifold : Manifold
        A manifold instance.
    c : float or LearnableCurvature
        Static curvature or the ``LearnableCurvature`` module the forward pass uses (see
        ``ManifoldParam``).

    Returns
    -------
    ManifoldParam
        A new ``ManifoldParam`` wrapping the same array.
    """
    return ManifoldParam(param[...], manifold=manifold, c=c)


def get_manifold_info(param: nnx.Variable) -> tuple[Manifold, Any] | None:
    """The manifold and the current curvature of a ``ManifoldParam``, or ``None`` for any other parameter.

    A ``LearnableCurvature`` is evaluated eagerly; the optimizers do not use this helper.

    Parameters
    ----------
    param : nnx.Variable
        The parameter to inspect.

    Returns
    -------
    tuple of (Manifold, curvature) or None
        ``(manifold, c)`` for a ``ManifoldParam``, otherwise ``None``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>> from hyperbolix.optim import ManifoldParam, get_manifold_info
    >>>
    >>> param = ManifoldParam(jnp.zeros((3,)), manifold=Poincare(), c=1.0)
    >>> grad = jnp.ones((3,))
    >>> manifold_info = get_manifold_info(param)
    >>> if manifold_info is not None:
    ...     manifold, c = manifold_info
    ...     rgrad = manifold.egrad2rgrad(grad, param[...], c)
    """
    if not isinstance(param, ManifoldParam):
        return None

    manifold = param.manifold
    curvature_value = param.c
    if callable(curvature_value):
        curvature_value = curvature_value()

    return (manifold, curvature_value)


def has_manifold_params(params_pytree: Any) -> bool:
    """Whether a parameter pytree contains a ``ManifoldParam``.

    Parameters
    ----------
    params_pytree : Any
        A pytree of parameters, typically ``nnx.state(model, nnx.Param)``; a bare ``ManifoldParam``
        or an ``nnx.Module`` also works.

    Returns
    -------
    bool
        True if any leaf is a ``ManifoldParam``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from flax import nnx
    >>> from hyperbolix.manifolds.poincare import Poincare
    >>> from hyperbolix.optim import ManifoldParam, has_manifold_params
    >>>
    >>> class Model(nnx.Module):
    ...     def __init__(self):
    ...         self.bias = ManifoldParam(jnp.zeros((3,)), manifold=Poincare(), c=1.0)
    ...         self.scale = nnx.Param(jnp.ones((3,)))
    >>>
    >>> has_manifold_params(nnx.state(Model(), nnx.Param))
    True
    >>> has_manifold_params(nnx.state(nnx.Linear(2, 2, rngs=nnx.Rngs(0)), nnx.Param))
    False
    """
    from jax import tree_util

    # is_leaf is required: without it the traversal reaches the raw arrays and isinstance never fires.
    leaves = tree_util.tree_flatten(params_pytree, is_leaf=_is_variable_leaf)[0]
    return any(isinstance(leaf, ManifoldParam) for leaf in leaves)
