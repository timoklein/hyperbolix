"""Shared init/update loop of the Riemannian optimizers.

``make_riemannian_optimizer`` resolves the learning rate, walks the parameter tree, converts the
Euclidean gradient of each manifold leaf to a Riemannian one, moves the leaf by ``expmap`` or
retraction, transports its moments, and vmaps the single-point manifold API over leading axes,
so that ``(N, D)`` tables work. SGD and Adam supply the per-leaf moment and direction rules.

Manifold detection
------------------
``ManifoldParam`` metadata is captured by ``init_fn``, not detected in ``update_fn``:
``nnx.Optimizer`` strips the Variables to raw arrays before the optax update, where an
``isinstance`` check never fires and every parameter would silently get a Euclidean update. The
metadata is stored positionally against the flattened parameter tree. Live Variables passed to
``update_fn`` (a direct ``tx.update(grad, state, param)``) take precedence.

Learnable curvature
-------------------
A ``ManifoldParam`` whose ``c`` is a ``LearnableCurvature`` is linked at init to that module's
``raw`` parameter, which must be among the leaves this optimizer updates. It is found by Variable
identity, or, for ``optax.masked``, which rebuilds the Variables, by the identity of the array they
hold. Each update evaluates ``c_old`` from ``raw`` and ``c_new`` from ``raw`` plus this optimizer's
update of it, both live under ``jit``. The manifold leaf steps at ``c_old``, the curvature its
gradient was computed with, and the result is carried onto the manifold of ``c_new``: the point by
``proj(·, c_new)``, the transported moments by the derivative of that map. A curvature the
optimizer cannot see raises ``ValueError`` at init, because any other way of reading it returns its
trace-time value under ``jit``.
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

    ``None`` must be a leaf: a frozen parameter has a ``None`` update, and flattening it away shifts
    every later gradient against its parameter, moments and manifold.

    A masked-out position must flatten to nothing at init as at update. ``optax.masked`` (and
    ``optax.multi_transform``, built on it) hands ``init`` a Variable wrapping a ``MaskedNode``, while
    the pure-array trees seen at update hold a bare ``MaskedNode``, an empty subtree. Descending into
    the Variable makes both empty, and the moment trees keep the ``MaskedNode`` in place, as optax's
    own transforms do.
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
        curvature = leaf.c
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
                "wrt=nnx.Param)`), or give the ManifoldParam a fixed float c."
            )
        infos.append(_LeafInfo(leaf.manifold, None, index, curvature.eval_from_raw))
    return tuple(infos)


def _apply_manifold_move(direction, param_value, manifold_module, c, use_expmap):
    """Move parameter on manifold via expmap or retraction."""
    if use_expmap:
        return manifold_module.expmap(direction, param_value, c)
    return manifold_module.retraction(direction, param_value, c)


def _carry_to_curvature(point_D, moments_D: list, indices, manifold_module, c_new) -> tuple[Any, list]:
    """Carry a point onto the manifold of ``c_new``, and the tangent moments at ``indices`` with it.

    The point goes by ``proj(·, c_new)`` and each tangent moment by the derivative of that map, which
    is tangent at the new point by construction. On the ball models (inside the new ball) both are the
    identity. On the hyperboloid ``proj`` keeps the spatial part and rebuilds the time coordinate, and
    its derivative rebuilds the moment's time coordinate as ``m₀ = ⟨x_s, m_s⟩/x₀``, without
    cancellation. Do not use ``tangent_proj(m, x, c_new)``: it subtracts two ``O(x₀²)`` terms and loses
    float32 accuracy at moderate radius.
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

    Manifold methods compute in ``manifold.dtype``, but the update must match the parameter's dtype
    (the optax convention; a float32 parameter next to a float64 manifold must not promote) and each
    moment buffer must keep its init dtype. Without the casts the optimizer state silently turns
    float64 after one step.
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
        # Cast back to the storage dtypes, as the manifold branch does: a gradient in another dtype than
        # the parameter (a float64 gradient of a float32 leaf, say) would otherwise promote the update.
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
    """Build a Riemannian optimizer as an optax ``GradientTransformation``.

    Do not reuse one instance across models: ``init_fn`` captures the manifold metadata of the tree it
    is initialized with, and a second ``init`` overwrites it. With a linked learnable curvature, the
    move is computed against this optimizer's own update of that curvature, so put the Riemannian
    optimizer last in an ``optax.chain``, after any transform that rescales or clips.

    Args:
        n_moments: Number of moment terms per parameter (1 for SGD, 2 for Adam).
        state_cls: State class, called as ``state_cls(*moment_trees, count)``.
        manifold_leaf_fn: ``(rgrad, moments, param_value, manifold_module, c, lr, count) -> (direction, new_moments,
            ptransp_indices)`` on a single manifold point of shape ``(D,)``; the base vmaps it over leading axes.
            ``count`` is the post-increment (1-indexed) step count, for bias correction, one ahead of the count the
            learning-rate schedule was read at.
        euclidean_leaf_fn: ``(grad, moments, lr, count) -> (param_update, new_moments)`` for Euclidean parameters,
            with the same ``count``. The base casts the update and the moments back to their dtypes.
        learning_rate: Learning rate, read at the pre-increment count as in optax's ``scale_by_schedule``: the first
            ``update()`` reads ``schedule(0)``.
        use_expmap: Move by the exponential map (True) or by the retraction (False).
        tangent_moments: Moments that are tangent vectors at the point. When a linked learnable curvature changes
            while a manifold leaf has no gradient, the point is still carried onto the new manifold, and these
            moments with it.
        point_scalar_moments: Moments with one scalar per manifold point, stored with shape ``(..., 1)`` on manifold
            leaves; Euclidean leaves keep the parameter's shape.

    Returns:
        The optimizer.
    """
    rule = _Rule(n_moments, manifold_leaf_fn, euclidean_leaf_fn, use_expmap, tangent_moments, point_scalar_moments)
    # Manifold metadata captured at init (module docstring). nnx.Optimizer calls tx.init eagerly at
    # construction, while the model's Variables are still intact.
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

        # The moments are the first n_moments fields of the state, the count is the last.
        moment_states = tuple(state[i] for i in range(n_moments))
        count_inc = state[-1] + 1

        # The schedule reads the pre-increment count (optax's scale_by_schedule); bias correction uses
        # count_inc, as optax's scale_by_adam does. The two counters differ on purpose.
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
