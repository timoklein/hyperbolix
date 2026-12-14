"""Learnable curvature for hyperbolic models.

``LearnableCurvature`` holds one Euclidean raw parameter, which any ``nnx.Optimizer`` updates,
and returns the clamped curvature when called. Give each distinct curvature its own instance.
"""

import functools
import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike

from .math_utils import cap_at, clamp_to

Parameterization = Literal["softplus", "log", "identity"]


def _inv_softplus(x: float) -> float:
    """Compute inv_softplus(x) = log(exp(x) - 1) in Python floats."""
    if x <= 0:
        raise ValueError(f"inv_softplus requires x > 0, got {x}")
    if x > 20.0:
        return x + math.log1p(-math.exp(-x))
    return math.log(math.expm1(x))


class Auto:
    """Type of ``AUTO``, the default ``c_min``/``c_max`` of ``LearnableCurvature``.

    ``AUTO`` resolves a clamp bound from the parameterization; ``None`` disables it. Layers that
    build ``LearnableCurvature`` instances, such as ``HyperboloidMoE``, also default to ``AUTO`` and
    forward it. Test for it with ``isinstance(bound, Auto)``.
    """

    def __repr__(self) -> str:
        return "AUTO"


AUTO = Auto()
"""Default ``c_min``/``c_max`` of ``LearnableCurvature``: resolve the bound from the parameterization."""

# Default clamp bounds: a decade either side of init_c for softplus/log (PhyCLIP's range), and the symmetric
# cap [-10, 10] for the signed identity, which includes 0 so that flat and spherical curvature stay reachable.
_SPAN = 10.0
_C_ABS_MAX = 10.0


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _clamp_keep_inward(c: jax.Array, c_min: float, c_max: float) -> jax.Array:
    """``c`` clipped to ``[c_min, c_max]``, with a backward that zeroes only a cotangent pointing out of the interval.

    The cotangent ``g`` passes unchanged where ``c`` is strictly inside the interval. On a bound or past it, ``g``
    passes only if a descent step moves ``c`` into the interval: at or below ``c_min`` a negative ``g``, at or
    above ``c_max`` a positive one. The other sign becomes exactly 0, which for a ``c`` exactly on a bound is
    the projected-gradient step. A NaN ``c`` or ``g`` passes through.
    """
    return clamp_to(c, c_min, c_max)


def _clamp_keep_inward_fwd(c: jax.Array, c_min: float, c_max: float) -> tuple[jax.Array, jax.Array]:
    return clamp_to(c, c_min, c_max), c


def _clamp_keep_inward_bwd(c_min: float, c_max: float, c: jax.Array, g: jax.Array) -> tuple[jax.Array]:
    outward = ((c <= c_min) & (g > 0)) | ((c >= c_max) & (g < 0))
    return (jnp.where(outward, 0.0, g),)


_clamp_keep_inward.defvjp(_clamp_keep_inward_fwd, _clamp_keep_inward_bwd)


class LearnableCurvature(nnx.Module):
    """Learnable curvature ``c``, stored as one Euclidean raw parameter and clamped to ``[c_min, c_max]``.

    Each call maps the raw parameter ``raw`` to ``c`` by the chosen parameterization and clips it
    to the clamp interval. Strictly inside the interval the gradient is the full chain rule. On a
    bound or past it, a gradient passes only if a descent step moves ``c`` back inside; an outward
    one becomes exactly 0. This is projected gradient descent folded into the forward pass: ``c``
    rests on a bound while the loss pushes outward and leaves it once the loss pulls back, and
    ``raw`` overshoots the bound by at most the step that crossed it plus the optimizer's decaying
    momentum. A ``c`` that stays on a bound for many steps is held there by the loss; widen the
    bound if that is unwanted.

    Call the instance once per forward pass and reuse ``c``: the clamp judges each call's gradient
    separately, so opposing gradients from two calls can nudge ``c`` off a bound. Give each
    distinct curvature its own instance; one instance assigned to several fields is a shared
    reference, which breaks ``nnx.scan`` and ``nnx.fori_loop``. With a clamp, ``jax.jvp`` and
    ``jax.jacfwd`` raise ``TypeError`` because the clamp has a custom VJP; ``jax.hessian`` works.

    Parameters
    ----------
    init_c : float
        Initial curvature: positive for ``"log"`` and ``"softplus"``, any sign for ``"identity"``,
        and inside ``[c_min, c_max]``. A bound itself is allowed; after rounding to ``param_dtype``,
        ``c`` then starts on the bound or one float inside it.
    parameterization : {"log", "softplus", "identity"}, optional
        Map from ``raw`` to ``c`` (default: ``"log"``). ``"log"``, ``c = exp(raw)``, has the
        scale-invariant gradient ``dc/draw = c``, suited to a ``c`` that may span orders of
        magnitude; its exponent is capped so that ``exp`` cannot overflow. ``"softplus"``, geoopt's
        convention, has a gradient bounded by ``sigmoid(raw)``. ``"identity"``, ``c = raw``, is
        signed and can cross 0, spanning hyperbolic, flat and spherical curvature for
        ``Stereographic``.
    c_min : float, AUTO or None, optional
        Lower clamp bound. ``AUTO`` (the default) is ``init_c / 10`` for ``"log"`` and
        ``"softplus"`` and ``-10.0`` for ``"identity"``; ``None`` disables the bound.
    c_max : float, AUTO or None, optional
        Upper clamp bound. ``AUTO`` (the default) is ``init_c * 10`` for ``"log"`` and
        ``"softplus"`` and ``10.0`` for ``"identity"``; ``None`` disables the bound.
    param_dtype : DTypeLike, optional
        Storage dtype of ``raw`` (default: ``jnp.float32``), set explicitly so that ``raw`` does not
        become float64 under a global ``jax_enable_x64``.
    """

    def __init__(
        self,
        init_c: float,
        *,
        parameterization: Parameterization = "log",
        c_min: float | Auto | None = AUTO,
        c_max: float | Auto | None = AUTO,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if parameterization not in ("softplus", "log", "identity"):
            raise ValueError(f"parameterization must be 'softplus', 'log', or 'identity', got {parameterization!r}")
        signed = parameterization == "identity"

        # NaN passes every range check below (comparisons with NaN are False), so reject it here.
        if not math.isfinite(init_c):
            raise ValueError(f"init_c must be finite, got {init_c}")
        # softplus/exp map onto (0, inf) and cannot represent c <= 0, so a non-positive init is a usage error
        # there. identity is signed and accepts any init_c (including 0.0 and negatives).
        if not signed and init_c <= 0:
            raise ValueError(f"LearnableCurvature requires init_c > 0 for parameterization {parameterization!r}, got {init_c}")

        # Resolve AUTO bounds; an explicit None disables a bound, an explicit number is used as given.
        if isinstance(c_min, Auto):
            c_min = -_C_ABS_MAX if signed else init_c / _SPAN
        if isinstance(c_max, Auto):
            c_max = _C_ABS_MAX if signed else init_c * _SPAN

        if c_min is not None and c_max is not None and c_min > c_max:
            raise ValueError(f"c_min ({c_min}) must be <= c_max ({c_max})")
        if c_min is not None and init_c < c_min:
            raise ValueError(f"init_c ({init_c}) must be >= c_min ({c_min})")
        if c_max is not None and init_c > c_max:
            raise ValueError(f"init_c ({init_c}) must be <= c_max ({c_max})")

        self._parameterization = parameterization
        self._c_min = c_min
        self._c_max = c_max

        self.raw = nnx.Param(jnp.array(self._inverse(init_c), dtype=param_dtype))

    def _inverse(self, c: float) -> float:
        """The raw value the parameterization maps to ``c``, in Python floats."""
        if self._parameterization == "softplus":
            return _inv_softplus(c)
        if self._parameterization == "log":
            return math.log(c)
        return c  # "identity"

    def _unclamped(self, raw: jax.Array) -> jax.Array:
        """The recovered curvature before the clamp."""
        if self._parameterization == "softplus":
            return jax.nn.softplus(raw)
        if self._parameterization == "log":
            # Cap the exponent so exp() cannot overflow: an inf would make the clamp's zero cotangent times
            # dc/draw a 0*inf = NaN. Below the cap this is the identity in value and gradient.
            max_exp = 0.99 * math.log(float(jnp.finfo(raw.dtype).max))
            return jnp.exp(cap_at(raw, max_exp))
        return raw  # "identity"

    def eval_from_raw(self, raw: jax.Array) -> jax.Array:
        """The curvature this instance maps a given ``raw`` value to.

        ``__call__`` is ``eval_from_raw(self.raw[...])``. It reads only the parameterization and the
        clamp bounds, never ``self.raw``, so it is a pure function of ``raw`` and safe on a traced
        array. The Riemannian optimizers use it to evaluate the ``c`` of a ``ManifoldParam`` from the
        parameter tree they update, since under ``nnx.jit`` the module holds its trace-time value.
        """
        c = self._unclamped(raw)
        if self._c_min is None and self._c_max is None:
            return c
        c_min = -math.inf if self._c_min is None else self._c_min
        c_max = math.inf if self._c_max is None else self._c_max
        return _clamp_keep_inward(c, c_min, c_max)

    def __call__(self) -> jax.Array:
        return self.eval_from_raw(self.raw[...])
