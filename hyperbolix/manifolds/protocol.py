"""The ``Manifold`` protocol, the interface every manifold class satisfies, and the curvature types.

``Manifold`` is a ``typing.Protocol``: a class satisfies it by having the methods, without
inheriting from it. Use it as the type of a parameter that accepts any manifold instance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from jaxtyping import Array, Float

# One curvature value: a Python float (fixed) or a scalar jax.Array (traced, such as the output of a
# `LearnableCurvature`). Every single manifold takes this.
ScalarCurvature = float | Float[Array, ""]

# A scalar, or the per-factor sequence of length `n_factors` that only `ProductManifold` takes. Exported
# because it is the type of `ProductManifold`'s `c`.
Curvature = ScalarCurvature | Sequence[ScalarCurvature]


@runtime_checkable
class Manifold(Protocol):
    """Structural protocol satisfied by every manifold class, ``ProductManifold`` included.

    ``c`` is typed ``ScalarCurvature``, the curvature every single manifold takes.
    ``ProductManifold`` declares the wider ``Curvature`` and still satisfies the protocol; code that
    passes a per-factor sequence should annotate the manifold as ``ProductManifold``. The signatures
    are the common minimum, so model-specific options such as ``Hyperboloid.dist``'s ``smoothed`` do
    not break it. ``sqdist`` is the squared distance, with the Hessian of a squared distance (twice the
    metric) at a coincident pair, where ``dist ** 2`` has Hessian 0. ``is_in_manifold`` and
    ``is_in_tangent_space`` take a trailing ``atol: float | None = None``, resolved through
    ``default_atol`` when ``None``; no implementation floors, clamps or drops an explicit value, and
    the unconstrained models (``Euclidean``, ``ProperVelocity``) ignore it.
    """

    dtype: Any

    def _cast(self, x: Array) -> Array: ...

    # -- Geometry --------------------------------------------------------
    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, ...]: ...

    def proj(self, x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def dist(self, x: Float[Array, ...], y: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ""]: ...

    def sqdist(self, x: Float[Array, ...], y: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ""]: ...

    def dist_0(self, x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ""]: ...

    def addition(self, x: Float[Array, ...], y: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def gyro_difference(self, x: Float[Array, ...], y: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def scalar_mul(self, r: float | Float[Array, ""], x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    # -- Exponential / logarithmic maps ----------------------------------
    def expmap(self, v: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def expmap_0(self, v: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def logmap(self, y: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def logmap_0(self, y: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def retraction(self, v: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    # -- Transport / tangent space ---------------------------------------
    def ptransp(
        self, v: Float[Array, ...], x: Float[Array, ...], y: Float[Array, ...], c: ScalarCurvature
    ) -> Float[Array, ...]: ...

    def ptransp_0(self, v: Float[Array, ...], y: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def tangent_inner(
        self, u: Float[Array, ...], v: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature
    ) -> Float[Array, ""]: ...

    def tangent_norm(self, v: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ""]: ...

    def egrad2rgrad(self, grad: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    def tangent_proj(self, v: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature) -> Float[Array, ...]: ...

    # -- Validation ------------------------------------------------------
    def is_in_manifold(self, x: Float[Array, ...], c: ScalarCurvature, atol: float | None = ...) -> Array: ...

    def is_in_tangent_space(
        self, v: Float[Array, ...], x: Float[Array, ...], c: ScalarCurvature, atol: float | None = ...
    ) -> Array: ...
