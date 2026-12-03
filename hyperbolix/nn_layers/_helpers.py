"""Shared helpers for hyperbolic nn layer modules.

Note on layer-side manifold storage: every layer in ``hyperbolix.nn_layers``
stores its manifold via ``self.manifold = manifold_module``. This is safe
even when the same manifold instance is shared across multiple layers (or
reused inside ``nnx.scan`` / ``nnx.fori_loop``) because manifolds are plain
Python classes — not ``nnx.Module`` — so the assignment registers as static
graphdef metadata and contributes nothing to the NNX state pytree. Do not
wrap the assignment in ``nnx.data(...)`` or ``object.__setattr__``; both
would be no-ops here and only obscure intent.
"""

from typing import Any, cast

import jax
import jax.numpy as jnp
from flax.typing import TupleArg
from jax.typing import DTypeLike

from hyperbolix.manifolds import Hyperboloid, Manifold, Poincare, ProperVelocity, Stereographic


def _cast_params_to_input_dtype(args: TupleArg, /, *, dtype: Any = None, inexact: bool = True) -> TupleArg:
    """``promote_dtype`` hook for a wrapped Flax module: cast its parameters to the input's dtype.

    Flax's default promotes the input and the parameters to a common dtype, so float32
    parameters would lift a bfloat16/float16 input to float32, and float64 parameters a float32
    input to float64. Casting the parameters to the input's dtype at use, as :class:`HTCLinear`
    does, keeps compute in the input dtype. For a float32 or float64 input with float32
    parameters it is the cast Flax does.
    """
    del inexact
    inputs, *params = args
    target_dtype = inputs.dtype if dtype is None else dtype
    cast_args = (jnp.asarray(inputs, target_dtype), *(p if p is None else jnp.asarray(p, target_dtype) for p in params))
    return cast(TupleArg, cast_args)


def _cast_batchnorm_args_to_input_dtype(args: TupleArg, /, *, dtype: Any = None, inexact: bool = True) -> TupleArg:
    """``promote_dtype`` hook for a wrapped ``nnx.BatchNorm``: the input's dtype, statistics at least float32.

    ``nnx.BatchNorm`` passes ``(x, running_mean, running_var, scale, bias)``. The input, scale and
    bias go to the input's dtype as in :func:`_cast_params_to_input_dtype`. The running statistics
    go to the input's dtype promoted to at least float32: the batch statistics of a training step
    are computed in at least float32 anyway, and an eval step then normalizes with the same
    float32 statistics instead of bfloat16-rounded ones. The output is still the input's dtype.
    For float32 and float64 inputs every argument gets the input's dtype.
    """
    del inexact
    inputs, mean, var, scale, bias = args
    target_dtype = inputs.dtype if dtype is None else dtype
    stats_dtype = jnp.promote_types(target_dtype, jnp.float32)

    def to(p, d):
        return p if p is None else jnp.asarray(p, d)

    cast_args = (
        to(inputs, target_dtype),
        to(mean, stats_dtype),
        to(var, stats_dtype),
        to(scale, target_dtype),
        to(bias, target_dtype),
    )
    return cast(TupleArg, cast_args)


def quotient_in_input_dtype(numerator: Any, denominator: Any, dtype: DTypeLike) -> jax.Array:
    """``numerator / denominator`` (curvature arithmetic such as ``1/c``) returned in ``dtype``.

    The division runs in the wider of ``dtype`` and the dtype JAX gives the plain quotient, and is
    rounded to ``dtype`` once. Dividing first and casting after ran ``1/c`` in a float32
    curvature's dtype for a float64 input (off by ~1e-8); casting ``c`` first would round a float64
    ``c`` twice for a float32 input. Two Python numbers divide in Python (double precision), as
    ``jnp.asarray(1.0 / c, dtype)`` did, so every case whose quotient dtype was not narrower than
    ``dtype`` gives the value it gave before, bit for bit.
    """
    if not hasattr(numerator, "dtype") and not hasattr(denominator, "dtype"):
        return jnp.asarray(numerator / denominator, dtype=dtype)
    wide_dtype = jnp.promote_types(jnp.result_type(numerator, denominator), dtype)
    return (jnp.asarray(numerator, dtype=wide_dtype) / jnp.asarray(denominator, dtype=wide_dtype)).astype(dtype)


def init_dtype(param_dtype: DTypeLike) -> jnp.dtype:
    """Dtype an init computes its scale in: float64 for float64 parameters, float32 otherwise.

    An init scale spelled as a JAX op on Python numbers (``jnp.sqrt(5.0 / fan_in)``) runs in
    float64 under ``jax_enable_x64`` and in float32 without it, and the two round differently at
    12-23 % of layer sizes, so the same seed gave weights 1 ulp apart. Computing the scale on an
    array of this dtype gives the values a float32 process always gave, with x64 on or off. A
    scale that is a Python float (``(2.0 / fan_in) ** 0.5``) does not depend on x64 either.
    """
    return jnp.dtype(jnp.float64) if jnp.dtype(param_dtype) == jnp.float64 else jnp.dtype(jnp.float32)


def as_pair(x: int | tuple[int, int]) -> tuple[int, int]:
    """Normalize an int-or-pair (e.g. kernel_size, stride) to a ``(h, w)`` tuple."""
    return (x, x) if isinstance(x, int) else x


def _validate_manifold_methods(
    manifold_module: Manifold,
    required_methods: tuple[str, ...],
    *,
    manifold_cls: type | tuple[type, ...],
    manifold_name: str,
    example_instance: str,
) -> None:
    # The class is checked, not only the method names: the three models share most method names
    # (`expmap_0`, `logmap_0`, `dist`, ...), so a layer built on another model's instance would
    # run and compute with the wrong geometry.
    if not isinstance(manifold_module, manifold_cls) or not all(
        hasattr(manifold_module, method) for method in required_methods
    ):
        raise TypeError(
            f"manifold_module must be a class-based {manifold_name} manifold instance (e.g., {example_instance}), "
            f"got {type(manifold_module).__name__}."
        )


def validate_hyperboloid_manifold(manifold_module: Manifold, required_methods: tuple[str, ...]) -> None:
    _validate_manifold_methods(
        manifold_module,
        required_methods,
        manifold_cls=Hyperboloid,
        manifold_name="Hyperboloid",
        example_instance="hyperbolix.manifolds.Hyperboloid()",
    )


def validate_poincare_manifold(manifold_module: Manifold, required_methods: tuple[str, ...]) -> None:
    _validate_manifold_methods(
        manifold_module,
        required_methods,
        # `Stereographic` is the same gyrovector space as the ball for c > 0 and has the ball's method
        # names with the ball's meaning, so it stays accepted where it has the required methods.
        manifold_cls=(Poincare, Stereographic),
        manifold_name="Poincare",
        example_instance="hyperbolix.manifolds.Poincare()",
    )


def validate_pv_manifold(manifold_module: Manifold, required_methods: tuple[str, ...]) -> None:
    _validate_manifold_methods(
        manifold_module,
        required_methods,
        manifold_cls=ProperVelocity,
        manifold_name="ProperVelocity",
        example_instance="hyperbolix.manifolds.ProperVelocity()",
    )
