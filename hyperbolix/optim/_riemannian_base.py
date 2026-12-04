"""Shared scaffolding for Riemannian optimizers.

Provides the common init/update loop for Riemannian optimization:
- Learning rate resolution (static or schedule)
- Pytree traversal with manifold detection
- Euclidean gradient → Riemannian gradient conversion
- Exponential map / retraction for manifold moves
- Parallel transport of first moments
- vmap over leading axes so (N, dim) embedding tables work with the
  single-point manifold API

Each optimizer (SGD, Adam) supplies algorithm-specific callbacks
for moment updates and direction computation.

Manifold detection
------------------
``ManifoldParam`` metadata is captured by ``init_fn``, NOT detected inside
``update_fn``. Flax's ``nnx.Optimizer`` (>= 0.12.5) strips Variables to raw
arrays before calling the optax update, so ``isinstance(leaf, ManifoldParam)``
inside ``update_fn`` can never fire on that path — it would silently apply
Euclidean updates to every parameter. ``init_fn`` still receives the intact
Variables, so the (manifold, curvature) info is recorded there, positionally
aligned with the flattened parameter tree, and resolved at update time.
Live Variables in ``update_fn`` (direct ``tx.update(grad, state, param)``
usage) take precedence over the captured metadata.

Learnable curvature
-------------------
A ``ManifoldParam`` whose ``curvature`` is a ``LearnableCurvature`` is linked to
that module's ``raw`` parameter, which must be among the leaves the optimizer
updates: ``init_fn`` finds the Variable by identity (``nnx.Optimizer``,
``optax.chain`` and ``optax.MultiSteps`` pass the model's own Variables; for
``optax.masked``, which rebuilds them, by the identity of the array they hold)
and records its flat index with the module's pure ``eval_from_raw``. Each update
then evaluates ``c`` from the parameter tree it is given, which under ``jit`` is
the live traced value: ``c_old`` from ``raw`` and ``c_new`` from ``raw`` plus the
update this optimizer computes for it. The manifold leaf takes its Riemannian
step at ``c_old`` (the curvature its gradient was computed with), and the result
is carried onto the manifold of ``c_new``: the point by ``proj(·, c_new)``, the
transported moments by the derivative of that same map. A curvature the
optimizer cannot see raises ``ValueError`` at init, because reading it any other
way (a closure over the module) yields the value from trace time under ``jit``.
"""

from collections.abc import Callable
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import tree_util

from hyperbolix.utils.curvature import LearnableCurvature

from .manifold_metadata import ManifoldParam, _check_curvature, _is_variable_leaf

# Dimension key:
#   D: manifold point dim (last axis)    N: number of points in a leaf
#   K: last-axis size of a moment buffer (D, or 1 for a per-point scalar such as RAdam's second moment)


class _LeafInfo(NamedTuple):
    """How a ``ManifoldParam`` leaf is updated: its manifold and where its curvature comes from."""

    manifold: Any
    curvature: Any  # the static c; None when the curvature is linked
    curvature_index: int | None  # flat index of the linked LearnableCurvature's raw leaf
    evaluate: Callable[[Any], Any] | None  # raw value -> c (LearnableCurvature.eval_from_raw)


def _is_leaf(x: Any) -> bool:
    """Variables and ``None`` are leaves; a Variable that wraps an ``optax.MaskedNode`` is not.

    ``None`` must be a leaf, not an empty subtree: a frozen parameter has a ``None`` update, and
    flattening it away shifts every later gradient against its parameter, moments and manifold.

    A masked-out position must flatten to nothing at init exactly as at update. ``nnx.Optimizer``
    initializes with the model's Variables, so ``optax.masked`` (and ``optax.multi_transform``,
    built on it) hands ``init`` a Variable wrapping a ``MaskedNode`` there, while the pure-array
    trees seen at update hold a bare ``MaskedNode``, an empty subtree. Descending into the Variable
    makes both empty; the moment trees then keep the ``MaskedNode`` in place, as optax's own
    transforms do.
    """
    if x is None:
        return True
    return _is_variable_leaf(x) and not isinstance(x.get_raw_value(), optax.MaskedNode)


def _resolve_lr(learning_rate: float | optax.Schedule, count: jnp.ndarray) -> jnp.ndarray:
    """Resolve learning rate from static value or schedule."""
    if callable(learning_rate):
        return jnp.asarray(learning_rate(count))
    return jnp.asarray(cast(float, learning_rate))


def _unwrap(x: Any) -> Any:
    """Unwrap an nnx.Variable to its raw array value (identity for arrays)."""
    return x[...] if isinstance(x, nnx.Variable) else x


def _find_raw_leaf(curvature: LearnableCurvature, leaves: list) -> int | None:
    """Flat index of ``curvature.raw`` among ``leaves``, or None.

    First by identity of the Variable. ``optax.masked`` (and ``optax.multi_transform``, built on
    it) hands its inner transform rebuilt Variables that hold the original arrays, so the
    fallback matches the stored array object, accepted only when exactly one leaf holds it.
    """
    raw = curvature.raw
    for i, leaf in enumerate(leaves):
        if leaf is raw:
            return i
    stored = raw.get_raw_value()
    matches = [i for i, leaf in enumerate(leaves) if _is_variable_leaf(leaf) and leaf.get_raw_value() is stored]
    return matches[0] if len(matches) == 1 else None


def _leaf_infos(path_leaves: list) -> tuple[_LeafInfo | None, ...]:
    """Per-leaf update info for a flattened tree of Variables (None for a Euclidean leaf).

    Raises ``TypeError`` for an unsupported curvature and ``ValueError`` for a
    ``LearnableCurvature`` whose raw parameter is not among the leaves.
    """
    leaves = [leaf for _, leaf in path_leaves]
    infos: list[_LeafInfo | None] = []
    for path, leaf in path_leaves:
        if not isinstance(leaf, ManifoldParam):
            infos.append(None)
            continue
        curvature = leaf.curvature
        _check_curvature(curvature)
        if not isinstance(curvature, LearnableCurvature):
            infos.append(_LeafInfo(leaf.manifold, curvature, None, None))
            continue
        index = _find_raw_leaf(curvature, leaves)
        if index is None:
            raise ValueError(
                f"ManifoldParam {tree_util.keystr(path)} is tied to a LearnableCurvature whose raw parameter "
                "is not among the parameters this optimizer updates (excluded by `wrt`, by an optax.masked "
                "mask, or by another branch of optax.multi_transform; or the model was built inside nnx.jit, "
                "which leaves the tag pointing at the traced copy of the module). The optimizer evaluates c "
                "from that parameter, before and after its own update of it, and cannot read it any other "
                "way under jit: let the same optimizer update it (e.g. `nnx.Optimizer(model, tx, "
                "wrt=nnx.Param)`), or give the ManifoldParam a fixed float curvature."
            )
        infos.append(_LeafInfo(leaf.manifold, None, index, curvature.eval_from_raw))
    return tuple(infos)


def _apply_manifold_move(direction, param_value, manifold_module, c, use_expmap):
    """Move parameter on manifold via expmap or retraction."""
    if use_expmap:
        return manifold_module.expmap(direction, param_value, c)
    return manifold_module.retraction(direction, param_value, c)


def _carry_to_curvature(point_D, moments_D: list, indices, manifold_module, c_new) -> tuple[Any, list]:
    """Carry a point onto the manifold of ``c_new`` and the tangent moments at ``indices`` with it.

    The point goes by ``proj(·, c_new)`` and each tangent moment by the derivative of that same map,
    which is tangent at the new point by construction. On the ball models (inside the new ball)
    both are the identity. On the hyperboloid ``proj`` keeps the spatial part and recomputes the
    time slot, and its derivative keeps the moment's spatial part and rebuilds its time slot,
    ``m₀ = ⟨x_s, m_s⟩/x₀`` (``_time_slot``'s JVP), with no cancellation. The Minkowski projection
    ``tangent_proj(m, x, c_new)`` would subtract two O(x₀²) terms instead: its float32 error
    against float64 is 5e-4 at scaled radius 5 and 2e-1 at 8, against 7e-7 and 3e-7 here
    (``logs/2026-12-03_gemini-audit/1a-optim/probe_moment_remap.out``).
    """
    if not indices:
        return manifold_module.proj(point_D, c_new), moments_D
    new_point_D, push_forward = jax.linearize(lambda x_D: manifold_module.proj(x_D, c_new), point_D)
    carried = list(moments_D)
    for idx in indices:
        carried[idx] = push_forward(moments_D[idx])
    return new_point_D, carried


def _resolve_leaf_infos(param_path_leaves: list, captured_infos: tuple | None) -> tuple[_LeafInfo | None, ...]:
    """Per-leaf info: live Variables first, else init-captured metadata.

    Live Variables appear in direct ``tx.update(grad, state, param)`` usage; the
    nnx.Optimizer path delivers raw arrays and relies on the metadata captured
    by ``init_fn`` (positionally aligned with the flattened parameter tree).
    """
    if any(_is_variable_leaf(leaf) for _, leaf in param_path_leaves):
        return _leaf_infos(param_path_leaves)
    if captured_infos is None:
        raise ValueError(
            "Riemannian optimizer received raw array parameters and no Variable "
            "metadata was captured at init. ManifoldParam detection relies on "
            "init_fn seeing the model's nnx.Variables (Flax's nnx.Optimizer strips "
            "them before the optax update). This usually means tx.init() was called "
            "with raw arrays. If this model has no manifold parameters, use a "
            "standard optax optimizer (e.g. optax.adam) instead."
        )
    if len(captured_infos) != len(param_path_leaves):
        raise ValueError(
            f"Parameter tree has {len(param_path_leaves)} leaves but manifold metadata was "
            f"captured for {len(captured_infos)} leaves at init. Did you reuse this "
            "optimizer instance with a different model?"
        )
    return captured_infos


class _Rule(NamedTuple):
    """An optimizer's per-leaf callbacks and moment layout (see ``make_riemannian_optimizer``)."""

    n_moments: int
    manifold_leaf_fn: Any
    euclidean_leaf_fn: Any
    use_expmap: bool
    tangent_moments: tuple[int, ...]
    point_scalar_moments: tuple[int, ...]


def _init_moments(rule: _Rule, params: Any) -> tuple[tuple | None, tuple]:
    """(per-leaf infos or None, zero moment trees) for ``init_fn``.

    Moments are stored as raw arrays (not Variables) so the optimizer state stays a plain
    JIT-friendly pytree. A per-point scalar moment of a manifold leaf has shape ``(..., 1)``.
    """
    path_leaves, treedef = tree_util.tree_flatten_with_path(params, is_leaf=_is_leaf)
    leaves = [leaf for _, leaf in path_leaves]
    # Raw arrays at init: metadata never existed. update_fn raises if it also sees raw arrays
    # (it cannot tell manifold from Euclidean).
    infos = _leaf_infos(path_leaves) if any(_is_variable_leaf(leaf) for leaf in leaves) else None

    def zero_moment(k: int, i: int, leaf: Any) -> Any:
        if leaf is None:
            return None
        value = _unwrap(leaf)
        if k in rule.point_scalar_moments and infos is not None and infos[i] is not None:
            return jnp.zeros((*value.shape[:-1], 1), dtype=value.dtype)
        return jnp.zeros_like(value)

    moment_trees = tuple(
        treedef.unflatten([zero_moment(k, i, leaf) for i, leaf in enumerate(leaves)]) for k in range(rule.n_moments)
    )
    return infos, moment_trees


def _finish_point(new_param_D, final_moments_K, param_D, moments_K):
    """(update, moments) cast back to the storage dtypes.

    Manifold methods compute in manifold.dtype (egrad2rgrad/expmap/ptransp _cast their inputs),
    but the returned update must match the param dtype (optax convention; a float32 param next to
    a float64 manifold must not promote) and moment buffers must keep their init dtype — without
    the casts, optimizer state silently turns float64 after one step.
    """
    update_D = (new_param_D - param_D).astype(param_D.dtype)
    moments_out_K = tuple(m.astype(m_in.dtype) for m, m_in in zip(final_moments_K, moments_K, strict=True))
    return update_D, moments_out_K


def _manifold_update(rule: _Rule, grad_value, moments, param_value, manifold_module, c, c_new, lr, count_inc):
    """Riemannian update for one leaf; vmaps single-point ops over leading axes.

    The step is taken at curvature ``c``. With ``c_new`` (a linked learnable curvature) its result
    is then carried onto the manifold of ``c_new``. A ``None`` gradient (frozen leaf) takes no
    step; only the carry runs.
    """

    def point_step(grad_D, param_D, moments_K):
        rgrad_D = manifold_module.egrad2rgrad(grad_D, param_D, c)
        direction_D, new_moments_K, ptransp_indices = rule.manifold_leaf_fn(
            rgrad_D, moments_K, param_D, manifold_module, c, lr, count_inc
        )
        new_param_D = _apply_manifold_move(direction_D, param_D, manifold_module, c, rule.use_expmap)
        final_moments_K = list(new_moments_K)
        for idx in ptransp_indices:
            final_moments_K[idx] = manifold_module.ptransp(new_moments_K[idx], param_D, new_param_D, c)
        if c_new is not None:
            new_param_D, final_moments_K = _carry_to_curvature(
                new_param_D, final_moments_K, ptransp_indices, manifold_module, c_new
            )
        return _finish_point(new_param_D, final_moments_K, param_D, moments_K)

    def point_carry(param_D, moments_K):
        new_param_D, final_moments_K = _carry_to_curvature(
            param_D, list(moments_K), rule.tangent_moments, manifold_module, c_new
        )
        return _finish_point(new_param_D, final_moments_K, param_D, moments_K)

    if param_value.ndim == 0:
        raise ValueError("Manifold parameters must have at least one dimension (a point), got a scalar.")
    frozen = grad_value is None
    if param_value.ndim == 1:
        return point_carry(param_value, moments) if frozen else point_step(grad_value, param_value, moments)

    # (..., D) tables: flatten leading axes to N points and vmap. Each moment keeps its own last
    # axis (D, or 1 for a per-point scalar).
    dim = param_value.shape[-1]
    param_ND = param_value.reshape(-1, dim)
    moments_NK = tuple(m.reshape(-1, m.shape[-1]) for m in moments)
    if frozen:
        update_ND, new_moments_NK = jax.vmap(point_carry)(param_ND, moments_NK)
    else:
        update_ND, new_moments_NK = jax.vmap(point_step)(grad_value.reshape(-1, dim), param_ND, moments_NK)
    return (
        update_ND.reshape(param_value.shape),
        tuple(m.reshape(m_in.shape) for m, m_in in zip(new_moments_NK, moments, strict=True)),
    )


def _euclidean_pass(rule: _Rule, infos, grad_leaves, param_values, update_leaves, moment_leaves, lr, count_inc):
    """Update the Euclidean leaves, writing into the lists ``update_leaves`` and ``moment_leaves``."""
    for i, info in enumerate(infos):
        grad_value = _unwrap(grad_leaves[i])
        if info is not None or grad_value is None or param_values[i] is None:
            continue
        moments = tuple(_unwrap(moment_leaves[k][i]) for k in range(rule.n_moments))
        param_update, new_moments = rule.euclidean_leaf_fn(grad_value, moments, lr, count_inc)
        # Cast back to the storage dtypes, as the manifold branch does: under x64 the traced bias
        # correction `1 - beta**count` is a float64 array and would promote a float32 leaf's update.
        update_leaves[i] = param_update.astype(param_values[i].dtype)
        for k in range(rule.n_moments):
            moment_leaves[k][i] = new_moments[k].astype(moments[k].dtype)


def _manifold_pass(rule: _Rule, infos, grad_leaves, param_values, update_leaves, moment_leaves, lr, count_inc):
    """Update the manifold leaves; runs after ``_euclidean_pass``, whose update of a linked c it reads."""
    for i, info in enumerate(infos):
        if info is None:
            continue
        grad_value = _unwrap(grad_leaves[i])
        if info.curvature_index is None:
            c, c_new = info.curvature, None
        else:
            raw = param_values[info.curvature_index]
            raw_update = update_leaves[info.curvature_index]
            c = info.evaluate(raw)
            # optax.apply_updates computes `raw + raw_update` in raw's dtype, as here.
            c_new = None if raw_update is None else info.evaluate(raw + raw_update)
        if grad_value is None and c_new is None:
            continue  # frozen point at a fixed curvature: no update, moments carried as they are
        moments = tuple(_unwrap(moment_leaves[k][i]) for k in range(rule.n_moments))
        param_update, new_moments = _manifold_update(
            rule, grad_value, moments, param_values[i], info.manifold, c, c_new, lr, count_inc
        )
        update_leaves[i] = param_update
        for k in range(rule.n_moments):
            moment_leaves[k][i] = new_moments[k]


def make_riemannian_optimizer(
    n_moments: int,
    state_cls: Any,
    manifold_leaf_fn: Any,
    euclidean_leaf_fn: Any,
    learning_rate: float | optax.Schedule,
    use_expmap: bool,
    *,
    tangent_moments: tuple[int, ...] = (),
    point_scalar_moments: tuple[int, ...] = (),
) -> optax.GradientTransformation:
    """Build a Riemannian optimizer GradientTransformation.

    Parameters
    ----------
    n_moments : int
        Number of moment terms per parameter (1 for SGD, 2 for Adam).
    state_cls : NamedTuple subclass
        State class constructor. Called as ``state_cls(*moment_trees, count)``.
    manifold_leaf_fn : callable
        ``(rgrad, moments, param_value, manifold_module, c, lr, count)``
        ``-> (direction, new_moments, ptransp_indices)``
        Operates on a SINGLE manifold point of shape (D,); the base vmaps it
        over any leading axes. Returns step direction, updated moments, and
        indices to parallel-transport. ``count`` here is the POST-increment
        step count (1-indexed), for Adam-style bias correction — distinct
        from (and one step ahead of) the count the schedule in ``lr`` was
        resolved against.
    euclidean_leaf_fn : callable
        ``(grad, moments, lr, count) -> (param_update, new_moments)``
        Returns the parameter update and updated moments for Euclidean params.
        ``count`` is the same post-increment step count described above. The
        base casts the update to the parameter's dtype and each moment to its
        buffer's dtype.
    learning_rate : float or optax.Schedule
        Learning rate, resolved at the PRE-increment count (matching optax's
        ``scale_by_schedule``): the first ``update()`` call reads ``schedule(0)``.
    use_expmap : bool
        Use exponential map (True) or retraction (False).
    tangent_moments : tuple of int
        Moments that are tangent vectors at the point (the ones ``manifold_leaf_fn`` transports).
        When a linked learnable curvature changes while a manifold leaf has no gradient, the point
        is still carried onto the new manifold, and these moments with it.
    point_scalar_moments : tuple of int
        Moments that hold one scalar per manifold point. On manifold leaves they are stored with
        shape ``(..., 1)`` instead of the parameter's ``(..., D)``; Euclidean leaves keep the
        parameter's shape.

    Returns
    -------
    optax.GradientTransformation

    Notes
    -----
    Do not reuse one GradientTransformation instance across different models:
    ``init_fn`` captures per-leaf manifold metadata for the parameter tree it
    is initialized with, and a second ``init`` overwrites it.

    The manifold updates are exact moves on the manifold, and with a linked learnable curvature
    the move is computed against this optimizer's own update of that curvature: put the
    Riemannian optimizer last in an ``optax.chain``, after any transform that rescales or clips.
    """
    rule = _Rule(n_moments, manifold_leaf_fn, euclidean_leaf_fn, use_expmap, tangent_moments, point_scalar_moments)
    # Manifold metadata captured at init time (see module docstring). A plain
    # closure cell: nnx.Optimizer calls tx.init eagerly at construction, while
    # the model's Variables are still intact.
    captured: dict[str, tuple | None] = {"infos": None}

    def init_fn(params: Any) -> Any:
        captured["infos"], moment_trees = _init_moments(rule, params)
        count = jnp.zeros([], jnp.int32)
        return state_cls(*moment_trees, count)

    def update_fn(
        updates: Any,
        state: Any,
        params: Any | None = None,
    ) -> tuple[Any, Any]:
        if params is None:
            raise ValueError("Riemannian optimizer requires params to be provided in update step")

        # Extract moments and count from state (moments are first n_moments fields, count is last)
        moment_states = tuple(state[i] for i in range(n_moments))
        count_inc = state[-1] + 1

        # Schedules are read at the PRE-increment count, matching optax's
        # scale_by_schedule.update_fn (`step_size_fn(state.count)`, then increment).
        # The post-increment `count_inc` is still used below for Adam-style bias
        # correction (`1 - beta**count`), which optax's scale_by_adam evaluates
        # against the incremented count — schedule timing and bias-correction
        # timing are deliberately different counters in optax and here.
        lr = _resolve_lr(learning_rate, state[-1])

        # Flatten all pytrees in lock-step, None leaves included (see _is_leaf).
        grad_leaves, update_treedef = tree_util.tree_flatten(updates, is_leaf=_is_leaf)
        moment_flat = [tree_util.tree_flatten(m, is_leaf=_is_leaf) for m in moment_states]
        param_path_leaves = tree_util.tree_flatten_with_path(params, is_leaf=_is_leaf)[0]

        infos = _resolve_leaf_infos(param_path_leaves, captured["infos"])

        n_leaves = len(param_path_leaves)
        moment_counts = [len(leaves) for leaves, _ in moment_flat]
        if len(grad_leaves) != n_leaves or any(count != n_leaves for count in moment_counts):
            raise ValueError(
                f"updates ({len(grad_leaves)} leaves), params ({n_leaves}) and the optimizer state "
                f"({moment_counts}) do not have the same tree structure."
            )

        param_values = [_unwrap(leaf) for _, leaf in param_path_leaves]
        update_leaves: list[Any] = [None] * n_leaves
        moment_leaves = [list(leaves) for leaves, _ in moment_flat]
        _euclidean_pass(rule, infos, grad_leaves, param_values, update_leaves, moment_leaves, lr, count_inc)
        _manifold_pass(rule, infos, grad_leaves, param_values, update_leaves, moment_leaves, lr, count_inc)

        param_updates = tree_util.tree_unflatten(update_treedef, update_leaves)
        new_moment_trees = tuple(
            tree_util.tree_unflatten(treedef, moment_leaves[k]) for k, (_, treedef) in enumerate(moment_flat)
        )
        return param_updates, state_cls(*new_moment_trees, count_inc)

    return optax.GradientTransformation(init_fn, cast(Any, update_fn))
