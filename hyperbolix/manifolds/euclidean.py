"""Euclidean manifold: flat space with the same interface as the curved models.

Every function takes a single point of shape ``(dim,)``; batch with ``jax.vmap``. The curvature
``c`` is accepted for a uniform signature and ignored.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.math_utils import safe_norm
from ..utils.precision import MATMUL_PRECISION
from ._base import ManifoldBase, _point_dim
from .protocol import ScalarCurvature


def _proj(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity: every point of R^n is on the manifold.

    Args:
        x: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return x


def _addition(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """``x + y``.

    Args:
        x: Point, shape (dim,).
        y: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return x + y


def _scalar_mul(r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """``r * x``.

    Args:
        r: Scalar factor.
        x: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return r * x


def _dist(
    x: Float[Array, "dim"],
    y: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, ""]:
    """``‖x - y‖``. ``safe_norm``, because ``jnp.linalg.norm`` has a NaN gradient at ``x == y``.

    Args:
        x: Point, shape (dim,).
        y: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return safe_norm(x - y)


def _sqdist(x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``‖x - y‖²`` as a plain sum of squares, so its Hessian is ``2I`` in each point, also at ``x == y``.

    Not ``_dist(x, y, c)**2``: ``safe_norm`` has a zero gradient at ``x == y``, which makes that Hessian 0 there.

    Args:
        x: Point, shape (dim,).
        y: Point, shape (dim,).
        c: Curvature (ignored).
    """
    w_D = y - x
    return jnp.sum(w_D * w_D)


def _dist_0(x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``‖x‖``. ``safe_norm``, because ``jnp.linalg.norm`` has a NaN gradient at the origin.

    Args:
        x: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return safe_norm(x)


def _expmap(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """``x + v``.

    Args:
        v: Tangent vector at x, shape (dim,).
        x: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return x + v


def _expmap_0(v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity.

    Args:
        v: Tangent vector at the origin, shape (dim,).
        c: Curvature (ignored).
    """
    return v


def _retraction(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """``x + v``, the same as the exponential map.

    Args:
        v: Tangent vector at x, shape (dim,).
        x: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return x + v


def _logmap(y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """``y - x``.

    Args:
        y: Point, shape (dim,).
        x: Base point, shape (dim,).
        c: Curvature (ignored).
    """
    return y - x


def _logmap_0(y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity.

    Args:
        y: Point, shape (dim,).
        c: Curvature (ignored).
    """
    return y


def _ptransp(
    v: Float[Array, "dim"],
    x: Float[Array, "dim"],
    y: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, "dim"]:
    """Identity: all tangent spaces are the same.

    Args:
        v: Tangent vector at x, shape (dim,).
        x: Source point (ignored), shape (dim,).
        y: Target point (ignored), shape (dim,).
        c: Curvature (ignored).
    """
    return v


def _ptransp_0(v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity: all tangent spaces are the same.

    Args:
        v: Tangent vector at the origin, shape (dim,).
        y: Target point (ignored), shape (dim,).
        c: Curvature (ignored).
    """
    return v


def _tangent_inner(
    u: Float[Array, "dim"],
    v: Float[Array, "dim"],
    x: Float[Array, "dim"],
    c: ScalarCurvature,
) -> Float[Array, ""]:
    """The dot product ``⟨u, v⟩``.

    Args:
        u: Tangent vector, shape (dim,).
        v: Tangent vector, shape (dim,).
        x: Point (ignored), shape (dim,).
        c: Curvature (ignored).
    """
    return jnp.dot(u, v, precision=MATMUL_PRECISION)


def _tangent_norm(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
    """``‖v‖``. ``safe_norm``, because ``jnp.linalg.norm`` has a NaN gradient at ``v = 0``.

    Args:
        v: Tangent vector, shape (dim,).
        x: Point (ignored), shape (dim,).
        c: Curvature (ignored).
    """
    return safe_norm(v)


def _egrad2rgrad(grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity: the Riemannian gradient is the Euclidean one.

    Args:
        grad: Euclidean gradient, shape (dim,).
        x: Point (ignored), shape (dim,).
        c: Curvature (ignored).
    """
    return grad


def _tangent_proj(v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
    """Identity: the tangent space is all of R^n.

    Args:
        v: Vector, shape (dim,).
        x: Point (ignored), shape (dim,).
        c: Curvature (ignored).
    """
    return v


def _is_in_manifold(x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
    """True iff every entry of ``x`` is finite.

    Args:
        x: Point, shape (dim,).
        c: Curvature (ignored).
        atol: Accepted for a uniform signature and ignored.
    """
    del c, atol
    return jnp.all(jnp.isfinite(x))


def _is_in_tangent_space(
    v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
) -> Array:
    """True iff every entry of ``v`` is finite.

    Args:
        v: Vector, shape (dim,).
        x: Point (ignored), shape (dim,).
        c: Curvature (ignored).
        atol: Accepted for a uniform signature and ignored.
    """
    del x, c, atol
    return jnp.all(jnp.isfinite(v))


# ---------------------------------------------------------------------------
# Class-based manifold API
# ---------------------------------------------------------------------------


class Euclidean(ManifoldBase):
    """Flat space R^n with the interface of the curved manifolds.

    Every operation is the Euclidean one, and ``c`` is accepted and ignored. Unlike
    ``Stereographic`` at ``c = 0``, the metric is ``I``, so ``dist`` carries no factor of 2.

    Parameters
    ----------
    dtype : jnp.dtype, optional
        Dtype of every computation (default: ``jnp.float32``).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.manifolds.euclidean import Euclidean
    >>>
    >>> manifold = Euclidean(dtype=jnp.float64)
    >>> x = jnp.array([1.0, 2.0])
    >>> y = jnp.array([3.0, 4.0])
    >>> d = manifold.dist(x, y, 0.0)
    """

    def origin(self, c: ScalarCurvature, *, dim: int) -> Float[Array, "dim"]:
        """The origin, the zero vector of length ``dim``, in the manifold's dtype.

        ``c`` does not move it; it is taken so that every model's ``origin`` has the same signature.
        """
        del c
        return jnp.zeros(_point_dim(dim), dtype=self.dtype)

    def proj(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project point onto Euclidean space (identity)."""
        return _proj(self._cast(x), self._cast_c(c))

    def addition(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Add Euclidean points."""
        return _addition(self._cast(x), self._cast(y), self._cast_c(c))

    def gyro_difference(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """The difference ``y - x``, the flat ``(⊖x) ⊕ y``."""
        return _addition(-self._cast(x), self._cast(y), self._cast_c(c))

    def scalar_mul(self, r: float | Float[Array, ""], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Scalar multiplication."""
        x = self._cast(x)
        r_cast = jnp.asarray(r, dtype=x.dtype)
        return _scalar_mul(r_cast, x, self._cast_c(c))  # type: ignore[arg-type]

    def dist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Compute distance."""
        return _dist(self._cast(x), self._cast(y), self._cast_c(c))

    def sqdist(self, x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Squared distance ``‖x - y‖²``, the square of ``dist``.

        Use it for squared distances in losses and second-order methods. Its Hessian in each point is ``2I``,
        twice the metric, everywhere; ``dist(x, y, c) ** 2`` has Hessian 0 at ``x == y``, because ``dist`` has
        a kink there. ``c`` is accepted and ignored, as in ``dist``.

        Parameters
        ----------
        x : Array, shape (dim,)
            Point.
        y : Array, shape (dim,)
            Point.
        c : float or Array
            Curvature (ignored).

        Returns
        -------
        Array, scalar
            ``‖x - y‖²``.
        """
        return _sqdist(self._cast(x), self._cast(y), self._cast_c(c))

    def dist_0(self, x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Distance from origin."""
        return _dist_0(self._cast(x), self._cast_c(c))

    def expmap(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map."""
        return _expmap(self._cast(v), self._cast(x), self._cast_c(c))

    def expmap_0(self, v: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Exponential map from origin."""
        return _expmap_0(self._cast(v), self._cast_c(c))

    def retraction(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Retraction."""
        return _retraction(self._cast(v), self._cast(x), self._cast_c(c))

    def logmap(self, y: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map."""
        return _logmap(self._cast(y), self._cast(x), self._cast_c(c))

    def logmap_0(self, y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Logarithmic map from origin."""
        return _logmap_0(self._cast(y), self._cast_c(c))

    def ptransp(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, "dim"]:
        """Parallel transport."""
        return _ptransp(self._cast(v), self._cast(x), self._cast(y), self._cast_c(c))

    def ptransp_0(self, v: Float[Array, "dim"], y: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Parallel transport from origin."""
        return _ptransp_0(self._cast(v), self._cast(y), self._cast_c(c))

    def tangent_inner(
        self, u: Float[Array, "dim"], v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature
    ) -> Float[Array, ""]:
        """Tangent inner product."""
        return _tangent_inner(self._cast(u), self._cast(v), self._cast(x), self._cast_c(c))

    def tangent_norm(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, ""]:
        """Tangent norm."""
        return _tangent_norm(self._cast(v), self._cast(x), self._cast_c(c))

    def egrad2rgrad(self, grad: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Euclidean to Riemannian gradient."""
        return _egrad2rgrad(self._cast(grad), self._cast(x), self._cast_c(c))

    def tangent_proj(self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature) -> Float[Array, "dim"]:
        """Project onto tangent space."""
        return _tangent_proj(self._cast(v), self._cast(x), self._cast_c(c))

    def is_in_manifold(self, x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None) -> Array:
        """Check that all entries are finite (Euclidean space has no other constraint)."""
        return _is_in_manifold(self._cast(x), self._cast_c(c), atol)

    def is_in_tangent_space(
        self, v: Float[Array, "dim"], x: Float[Array, "dim"], c: ScalarCurvature, atol: float | None = None
    ) -> Array:
        """Check that all entries are finite (T_x R^n = R^n has no other constraint)."""
        return _is_in_tangent_space(self._cast(v), self._cast(x), self._cast_c(c), atol)
