"""Shared helpers for hyperbolic nn layer modules.

Note on manifolds in layers: no layer in ``hyperbolix.nn`` takes or stores a
manifold. A layer builds the manifold object it needs at call time, in its
``dtype`` (the input's dtype when ``dtype`` is ``None``). Manifolds are plain
Python classes without state — not ``nnx.Module`` — so this adds no
parameters and nothing to the NNX state pytree.
"""

import operator
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax.nnx.nn.dtypes import promote_dtype
from flax.typing import TupleArg
from jax.typing import DTypeLike


def _cast_params_to_input_dtype(args: TupleArg, /, *, dtype: Any = None, inexact: bool = True) -> TupleArg:
    """``promote_dtype`` hook for a wrapped Flax module: cast its parameters to the input's dtype.

    Flax's default promotes the input and the parameters to a common dtype, so float32
    parameters would lift a bfloat16/float16 input to float32, and float64 parameters a float32
    input to float64. Casting the parameters to the input's dtype at use, as :class:`HyperboloidHTCLinear`
    does, keeps compute in the input dtype. For a float32 or float64 input with float32
    parameters it is the cast Flax does. An integer input follows Flax's own rule (promoted to the
    parameters' dtype, at least float32).
    """
    inputs, *params = args
    target_dtype = inputs.dtype if dtype is None else dtype
    if not jnp.issubdtype(target_dtype, jnp.inexact):
        # An integer input: Flax's rule (promote to the parameters, at least float32), not
        # floating parameters truncated to the integer dtype.
        return promote_dtype(args, dtype=dtype, inexact=inexact)
    cast_args = (jnp.asarray(inputs, target_dtype), *(p if p is None else jnp.asarray(p, target_dtype) for p in params))
    return cast(TupleArg, cast_args)


def _cast_batchnorm_args_to_input_dtype(args: TupleArg, /, *, dtype: Any = None, inexact: bool = True) -> TupleArg:
    """``promote_dtype`` hook for a wrapped ``nnx.BatchNorm``: the input's dtype, statistics at least float32.

    ``nnx.BatchNorm`` passes ``(x, running_mean, running_var, scale, bias)``. The input, scale and
    bias go to the input's dtype as in :func:`_cast_params_to_input_dtype`. The running statistics
    go to the input's dtype promoted to at least float32: the batch statistics of a training step
    are computed in at least float32 anyway, and an eval step then normalizes with the same
    float32 statistics instead of bfloat16-rounded ones. The output is still the input's dtype.
    For float32 and float64 inputs every argument gets the input's dtype; an integer input follows
    Flax's own rule.
    """
    inputs, mean, var, scale, bias = args
    target_dtype = inputs.dtype if dtype is None else dtype
    if not jnp.issubdtype(target_dtype, jnp.inexact):
        return promote_dtype(args, dtype=dtype, inexact=inexact)  # an integer input: as above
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


def _is_host_number(value: Any) -> bool:
    """A Python number, NumPy scalar or NumPy array: a value that is not yet a JAX array."""
    return isinstance(value, (int, float, np.generic, np.ndarray))


def quotient_in_input_dtype(numerator: Any, denominator: Any, dtype: DTypeLike) -> jax.Array:
    """``numerator / denominator`` (curvature arithmetic such as ``1/c``) returned in ``dtype``.

    The division runs in the wider of ``dtype`` and the dtype of the plain quotient, and is
    rounded to ``dtype`` once. Dividing first and casting after ran ``1/c`` in a float32
    curvature's dtype for a float64 input (off by ~1e-8); casting ``c`` first would round a float64
    ``c`` twice for a float32 input. Host values (Python numbers, NumPy scalars and arrays) divide
    on the host, in double precision for Python and NumPy float64 numbers, as
    ``jnp.asarray(1.0 / c, dtype)`` did; JAX would canonicalize a NumPy float64 to float32 first
    when x64 is off. So every case whose quotient dtype was not narrower than ``dtype`` gives the
    value it gave before, bit for bit.
    """
    if _is_host_number(numerator) and _is_host_number(denominator):
        quotient = np.true_divide(numerator, denominator)
        wide_dtype = jnp.promote_types(quotient.dtype, dtype)
        if wide_dtype != quotient.dtype:
            # Narrower than `dtype` (NumPy float32 values for a float64 input): divide in the wider.
            quotient = np.true_divide(np.asarray(numerator, dtype=wide_dtype), np.asarray(denominator, dtype=wide_dtype))
        return jnp.asarray(quotient, dtype=dtype)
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


def normal_rows_of_norm(key: jax.Array, shape: tuple[int, int], norm: float, param_dtype: DTypeLike) -> jax.Array:
    """Kernel of shape ``(O, I)`` whose rows have Euclidean norm ``norm`` and uniformly distributed directions.

    The init scheme ``"row_norm"``: a normal draw, each row divided by its own norm and multiplied by
    ``norm`` (a Python float). The draw and the rescaling run in ``init_dtype(param_dtype)``, so a seed
    gives the same weights with and without ``jax_enable_x64``, and half-precision parameters store the
    float32 rows rounded once.
    """
    g_OI = jax.random.normal(key, shape, dtype=init_dtype(param_dtype))
    unit_OI = g_OI / jnp.linalg.norm(g_OI, axis=-1, keepdims=True)  # (O, I) rows of norm 1
    return (norm * unit_OI).astype(param_dtype)


def as_pair(x: int | tuple[int, int]) -> tuple[int, int]:
    """Normalize an int-or-pair (e.g. kernel_size, stride) to a ``(h, w)`` tuple of Python ints.

    NumPy integers are accepted and converted (``operator.index``, which rejects floats).
    """
    if isinstance(x, tuple | list):
        h, w = x
        return operator.index(h), operator.index(w)
    size = operator.index(x)
    return size, size
