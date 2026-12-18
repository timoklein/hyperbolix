"""Product manifold ``M1 x M2 x ... x Mn`` of single manifolds, each with its own curvature.

A point is the flat concatenation of its factor points, shape ``(total_dim,)``; batch with
``jax.vmap``. Every geometry method takes ``c`` as a sequence of ``n_factors`` curvatures, with no
default and no scalar broadcast. The loops over factors unroll at trace time, since the product
structure is static.

References:
    Gu et al. "Learning Mixed-Curvature Representations in Product Spaces."
    ICLR 2019.
"""

from collections.abc import Sequence

import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from ..utils.math_utils import safe_norm, safe_sqrt
from ._base import ManifoldBase, _point_dim
from .protocol import Curvature, ScalarCurvature


class ProductManifold:
    """Product manifold ``P = M1 x M2 x ... x Mn``.

    Each factor is a ``(manifold_instance, dim)`` pair, ``dim`` the width of its slice of the point:
    ambient for ``Hyperboloid`` (``d + 1``, at least 2), spatial for the other models (``d``, at least
    1). The curvature is passed at call time as one scalar per factor,
    ``product.dist(x, y, (c0, c1, ...))``; nothing is stored, and the product has no ``c`` attribute.
    It satisfies the ``Manifold`` protocol with ``c`` typed as ``Curvature``.

    Parameters
    ----------
    *factors : tuple of (ManifoldBase, int)
        The ``(manifold_instance, dim)`` pairs; at least one.
    dtype : jnp.dtype, optional
        Dtype of every computation (default: ``jnp.float32``). Every factor must have been built with
        this dtype; a mismatch raises ``ValueError``.

    Examples
    --------
    >>> from hyperbolix.manifolds import Hyperboloid, Poincare, ProductManifold
    >>> product = ProductManifold((Hyperboloid(), 5), (Poincare(), 3))
    >>> c = (1.0, 0.1)
    >>> x = product.origin(c, dim=product.total_dim)
    >>> y = product.origin(c, dim=product.total_dim)
    >>> parts = product.split(x)
    >>> d = product.dist(x, y, c)

    From a signature (repeated factors):

    >>> product = ProductManifold.from_signature(
    ...     (Hyperboloid, 3, 8),  # 8 copies of 3D-ambient Hyperboloid
    ...     (Poincare, 2, 4),     # 4 copies of 2D Poincaré
    ... )
    """

    def __init__(
        self,
        *factors: tuple[ManifoldBase, int],
        dtype: DTypeLike = jnp.float32,
    ) -> None:
        if len(factors) < 1:
            raise ValueError("ProductManifold requires at least one factor")

        self.dtype = dtype

        manifolds = []
        dims = []
        slices = []
        pos = 0
        for i, (manifold, dim) in enumerate(factors):
            if not isinstance(manifold, ManifoldBase):
                raise TypeError(f"Factor {i}: expected ManifoldBase instance, got {type(manifold).__name__}")
            if dim < manifold._MIN_POINT_DIM:
                raise ValueError(
                    f"Factor {i} ({type(manifold).__name__}): dim must be >= {manifold._MIN_POINT_DIM}, got {dim}"
                )
            # Each factor computes in its own dtype, so a factor of another dtype would make every
            # method return that dtype instead of the product's.
            if jnp.dtype(manifold.dtype) != jnp.dtype(dtype):
                raise ValueError(
                    f"Factor {i} ({type(manifold).__name__}) has dtype {jnp.dtype(manifold.dtype).name}, but the product "
                    f"has dtype {jnp.dtype(dtype).name}. Build every factor with the product's dtype, e.g. "
                    f"{type(manifold).__name__}(dtype=jnp.{jnp.dtype(dtype).name}), or pass "
                    f"dtype=jnp.{jnp.dtype(manifold.dtype).name} to ProductManifold."
                )
            manifolds.append(manifold)
            dims.append(dim)
            slices.append(slice(pos, pos + dim))
            pos += dim

        self._factors = tuple(manifolds)
        self._dims = tuple(dims)
        self._slices = tuple(slices)
        self._total_dim = pos

    # The same cast as every factor manifold: floating JAX and NumPy arrays go to ``self.dtype``.
    _cast = ManifoldBase._cast

    def _validate_c(self, c: Curvature) -> Sequence[ScalarCurvature]:
        """Return ``c`` unchanged if it is a sequence of ``n_factors`` curvatures.

        Raises ``TypeError`` if ``c`` has no length (a scalar passed by mistake) and ``ValueError``
        if its length is not ``n_factors``.
        """
        try:
            n = len(c)  # type: ignore[arg-type]
        except TypeError as e:
            raise TypeError(
                f"ProductManifold expects a sequence of {len(self._factors)} per-factor curvatures; "
                f"got {type(c).__name__}. Pass a tuple (c0, c1, ...)."
            ) from e
        if n != len(self._factors):
            raise ValueError(f"Expected {len(self._factors)} curvatures (one per factor), got {n}.")
        return c  # type: ignore[return-value]

    # -- Properties --------------------------------------------------------

    @property
    def total_dim(self) -> int:
        return self._total_dim

    @property
    def n_factors(self) -> int:
        return len(self._factors)

    @property
    def dims(self) -> tuple[int, ...]:
        return self._dims

    @property
    def factors(self) -> tuple[ManifoldBase, ...]:
        return self._factors

    # -- Split / Combine ---------------------------------------------------

    def split(self, x: Float[Array, "total_dim"]) -> tuple[Array, ...]:
        """Split a product point into per-factor components."""
        return tuple(x[s] for s in self._slices)

    def combine(self, *parts: Array) -> Float[Array, "total_dim"]:
        """Combine per-factor components into a product point, in the product's dtype.

        Each part, a list or array of any dtype (such as a hand-written ``[0, 0]``), is cast to the
        product's dtype.
        """
        if len(parts) != len(self._factors):
            raise ValueError(f"Expected {len(self._factors)} parts, got {len(parts)}")
        return jnp.concatenate([jnp.asarray(part).astype(self.dtype) for part in parts])

    # -- Origin ------------------------------------------------------------

    def origin(self, c: Curvature, *, dim: int) -> Float[Array, "total_dim"]:
        """Construct the product origin point under per-factor curvatures.

        ``dim`` must equal ``total_dim``; it is taken so that every model's ``origin`` has the same
        signature. Each factor's origin is its ``expmap_0`` of the zero vector.
        """
        if _point_dim(dim) != self._total_dim:
            raise ValueError(f"dim must equal the product's total_dim {self._total_dim}, got {dim}")
        cs = self._validate_c(c)
        parts = []
        for m, dim, c_i in zip(self._factors, self._dims, cs, strict=True):
            zero_tangent = jnp.zeros(dim, dtype=self.dtype)
            parts.append(m.expmap_0(zero_tangent, c_i))
        return jnp.concatenate(parts)

    # -- Geometry (per-factor decomposable) --------------------------------

    def proj(
        self,
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Project point onto product manifold (per-factor projection)."""
        cs = self._validate_c(c)
        x = self._cast(x)
        parts = self.split(x)
        return jnp.concatenate([m.proj(p, c_i) for m, p, c_i in zip(self._factors, parts, cs, strict=True)])

    def addition(
        self,
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Manifold addition (per-factor)."""
        cs = self._validate_c(c)
        x, y = self._cast(x), self._cast(y)
        x_parts, y_parts = self.split(x), self.split(y)
        return jnp.concatenate(
            [m.addition(xp, yp, c_i) for m, xp, yp, c_i in zip(self._factors, x_parts, y_parts, cs, strict=True)]
        )

    def gyro_difference(
        self,
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Gyro-difference ``(⊖x) ⊕ y`` (per-factor, each factor's own cancellation-free form)."""
        cs = self._validate_c(c)
        x, y = self._cast(x), self._cast(y)
        x_parts, y_parts = self.split(x), self.split(y)
        return jnp.concatenate(
            [m.gyro_difference(xp, yp, c_i) for m, xp, yp, c_i in zip(self._factors, x_parts, y_parts, cs, strict=True)]
        )

    def scalar_mul(
        self,
        r: float | Float[Array, ""],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Scalar multiplication (same scalar r applied to all factors)."""
        cs = self._validate_c(c)
        x = self._cast(x)
        parts = self.split(x)
        return jnp.concatenate([m.scalar_mul(r, p, c_i) for m, p, c_i in zip(self._factors, parts, cs, strict=True)])

    # -- Exponential / logarithmic maps ------------------------------------

    def expmap(
        self,
        v: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Exponential map (per-factor)."""
        cs = self._validate_c(c)
        v, x = self._cast(v), self._cast(x)
        v_parts, x_parts = self.split(v), self.split(x)
        return jnp.concatenate(
            [m.expmap(vp, xp, c_i) for m, vp, xp, c_i in zip(self._factors, v_parts, x_parts, cs, strict=True)]
        )

    def expmap_0(
        self,
        v: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Exponential map from origin (per-factor)."""
        cs = self._validate_c(c)
        v = self._cast(v)
        parts = self.split(v)
        return jnp.concatenate([m.expmap_0(p, c_i) for m, p, c_i in zip(self._factors, parts, cs, strict=True)])

    def logmap(
        self,
        y: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Logarithmic map (per-factor)."""
        cs = self._validate_c(c)
        y, x = self._cast(y), self._cast(x)
        y_parts, x_parts = self.split(y), self.split(x)
        return jnp.concatenate(
            [m.logmap(yp, xp, c_i) for m, yp, xp, c_i in zip(self._factors, y_parts, x_parts, cs, strict=True)]
        )

    def logmap_0(
        self,
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Logarithmic map to origin (per-factor)."""
        cs = self._validate_c(c)
        y = self._cast(y)
        parts = self.split(y)
        return jnp.concatenate([m.logmap_0(p, c_i) for m, p, c_i in zip(self._factors, parts, cs, strict=True)])

    def retraction(
        self,
        v: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Retraction (per-factor)."""
        cs = self._validate_c(c)
        v, x = self._cast(v), self._cast(x)
        v_parts, x_parts = self.split(v), self.split(x)
        return jnp.concatenate(
            [m.retraction(vp, xp, c_i) for m, vp, xp, c_i in zip(self._factors, v_parts, x_parts, cs, strict=True)]
        )

    # -- Transport / tangent space -----------------------------------------

    def ptransp(
        self,
        v: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Parallel transport of v from x to y (per-factor)."""
        cs = self._validate_c(c)
        v, x, y = self._cast(v), self._cast(x), self._cast(y)
        v_parts, x_parts, y_parts = self.split(v), self.split(x), self.split(y)
        return jnp.concatenate(
            [
                m.ptransp(vp, xp, yp, c_i)
                for m, vp, xp, yp, c_i in zip(self._factors, v_parts, x_parts, y_parts, cs, strict=True)
            ]
        )

    def ptransp_0(
        self,
        v: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Parallel transport from origin to y (per-factor)."""
        cs = self._validate_c(c)
        v, y = self._cast(v), self._cast(y)
        v_parts, y_parts = self.split(v), self.split(y)
        return jnp.concatenate(
            [m.ptransp_0(vp, yp, c_i) for m, vp, yp, c_i in zip(self._factors, v_parts, y_parts, cs, strict=True)]
        )

    def tangent_inner(
        self,
        u: Float[Array, "total_dim"],
        v: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, ""]:
        """Riemannian inner product (sum of per-factor inner products)."""
        cs = self._validate_c(c)
        u, v, x = self._cast(u), self._cast(v), self._cast(x)
        u_parts, v_parts, x_parts = self.split(u), self.split(v), self.split(x)
        inners = jnp.stack(
            [
                m.tangent_inner(up, vp, xp, c_i)
                for m, up, vp, xp, c_i in zip(self._factors, u_parts, v_parts, x_parts, cs, strict=True)
            ]
        )
        return jnp.sum(inners)

    def tangent_norm(
        self,
        v: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, ""]:
        """Riemannian norm (sqrt of tangent inner product with itself).

        ``safe_sqrt``: at ``v = 0`` a bare ``sqrt`` has an infinite derivative and the gradient is NaN. Every
        factor's ``tangent_inner(v, v)`` is a sum of non-negative terms, so no floor is needed.
        """
        return safe_sqrt(self.tangent_inner(v, v, x, c))

    def egrad2rgrad(
        self,
        grad: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Convert Euclidean gradient to Riemannian gradient (per-factor)."""
        cs = self._validate_c(c)
        grad, x = self._cast(grad), self._cast(x)
        g_parts, x_parts = self.split(grad), self.split(x)
        return jnp.concatenate(
            [m.egrad2rgrad(gp, xp, c_i) for m, gp, xp, c_i in zip(self._factors, g_parts, x_parts, cs, strict=True)]
        )

    def tangent_proj(
        self,
        v: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "total_dim"]:
        """Project vector onto tangent space (per-factor)."""
        cs = self._validate_c(c)
        v, x = self._cast(v), self._cast(x)
        v_parts, x_parts = self.split(v), self.split(x)
        return jnp.concatenate(
            [m.tangent_proj(vp, xp, c_i) for m, vp, xp, c_i in zip(self._factors, v_parts, x_parts, cs, strict=True)]
        )

    # -- Distance ----------------------------------------------------------

    def component_dist(
        self,
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, "n_factors"]:
        """Per-factor geodesic distances as a vector."""
        cs = self._validate_c(c)
        x, y = self._cast(x), self._cast(y)
        x_parts, y_parts = self.split(x), self.split(y)
        return jnp.stack([m.dist(xp, yp, c_i) for m, xp, yp, c_i in zip(self._factors, x_parts, y_parts, cs, strict=True)])

    def dist(
        self,
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, ""]:
        """Product distance (L2/Riemannian): d = sqrt(sum d_i^2), each factor with its default distance.

        Call ``component_dist`` for the per-factor distances.
        """
        d_per_factor = self.component_dist(x, y, c)
        # `safe_norm`: exact 0 with a zero gradient at x == y, where `sqrt(sum(d**2))` has an infinite one.
        return safe_norm(d_per_factor)

    def sqdist(
        self,
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, ""]:
        """Squared product distance ``Σ d_i²``, the sum of the factors' ``sqdist``: the square of ``dist``.

        Use it for squared distances in losses and second-order methods. Each factor's ``sqdist`` has the
        Hessian of a squared distance at a coincident pair, twice that factor's metric, so the product's
        Hessian there is twice the block-diagonal product metric; ``dist(x, y, c) ** 2`` has Hessian 0 there.

        Parameters
        ----------
        x : Array, shape (total_dim,)
            Product point.
        y : Array, shape (total_dim,)
            Product point.
        c : sequence of float or Array
            One curvature per factor, as in ``dist``.

        Returns
        -------
        Array, scalar
            ``d(x, y)²``.
        """
        cs = self._validate_c(c)
        x, y = self._cast(x), self._cast(y)
        x_parts, y_parts = self.split(x), self.split(y)
        sq_per_factor = jnp.stack(
            [m.sqdist(xp, yp, c_i) for m, xp, yp, c_i in zip(self._factors, x_parts, y_parts, cs, strict=True)]
        )
        return jnp.sum(sq_per_factor)

    def dist_0(
        self,
        x: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, ""]:
        """Distance from origin (L2/Riemannian)."""
        cs = self._validate_c(c)
        x = self._cast(x)
        parts = self.split(x)
        # `safe_norm` of the distances, not a root of their squares: no overflow, and a zero gradient at the origin.
        d_per_factor = jnp.stack([m.dist_0(p, c_i) for m, p, c_i in zip(self._factors, parts, cs, strict=True)])
        return safe_norm(d_per_factor)

    def dist_l1(
        self,
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, ""]:
        """L1 product distance: d = sum d_i."""
        return jnp.sum(self.component_dist(x, y, c))

    def dist_min(
        self,
        x: Float[Array, "total_dim"],
        y: Float[Array, "total_dim"],
        c: Curvature,
    ) -> Float[Array, ""]:
        """Min product distance: d = min d_i.

        Not a metric: two distinct points that agree on one factor have ``d = 0``. For a distance use
        ``dist`` (L2) or ``dist_l1``.
        """
        return jnp.min(self.component_dist(x, y, c))

    # -- Validation --------------------------------------------------------

    def is_in_manifold(
        self,
        x: Float[Array, "total_dim"],
        c: Curvature,
        atol: float | None = None,
    ) -> Array:
        """Check if point is on product manifold (all factors valid).

        ``atol`` is forwarded to every factor; ``None`` gives each factor its own default.
        """
        cs = self._validate_c(c)
        x = self._cast(x)
        parts = self.split(x)
        checks = [m.is_in_manifold(p, c_i, atol) for m, p, c_i in zip(self._factors, parts, cs, strict=True)]
        return jnp.all(jnp.stack(checks))

    def is_in_tangent_space(
        self,
        v: Float[Array, "total_dim"],
        x: Float[Array, "total_dim"],
        c: Curvature,
        atol: float | None = None,
    ) -> Array:
        """Check if vector is in tangent space at x (all factors valid); ``atol`` forwarded per factor."""
        cs = self._validate_c(c)
        v, x = self._cast(v), self._cast(x)
        v_parts, x_parts = self.split(v), self.split(x)
        checks = [
            m.is_in_tangent_space(vp, xp, c_i, atol)
            for m, vp, xp, c_i in zip(self._factors, v_parts, x_parts, cs, strict=True)
        ]
        return jnp.all(jnp.stack(checks))

    # -- Factory methods ---------------------------------------------------

    @classmethod
    def from_signature(
        cls,
        *specs: tuple,
        dtype: DTypeLike = jnp.float32,
    ) -> "ProductManifold":
        """Create product manifold from a signature specification.

        The curvatures are passed at call time, one per factor.

        Parameters
        ----------
        *specs : tuple of (type, int, int)
            ``(ManifoldClass, dim, count)``: ``count`` factors of ``ManifoldClass`` with point
            dimension ``dim``.
        dtype : jnp.dtype, optional
            Dtype of the product and of every factor (default: ``jnp.float32``).

        Returns
        -------
        ProductManifold

        Raises
        ------
        ValueError
            If a spec is not a 3-tuple ``(ManifoldClass, dim, count)``.

        Examples
        --------
        >>> from hyperbolix.manifolds import Euclidean, Hyperboloid, Poincare, ProductManifold
        >>> pm = ProductManifold.from_signature(
        ...     (Hyperboloid, 3, 8),
        ...     (Poincare, 2, 4),
        ...     (Euclidean, 8, 1),
        ... )
        """
        factors: list[tuple[ManifoldBase, int]] = []
        for spec in specs:
            if len(spec) != 3:
                raise ValueError(
                    f"Expected a 3-tuple (ManifoldClass, dim, count), got a {len(spec)}-tuple. A manifold stores no "
                    "curvature: pass the per-factor curvatures to each call instead."
                )
            manifold_cls, dim, count = spec
            for _ in range(count):
                factors.append((manifold_cls(dtype=dtype), dim))

        return cls(*factors, dtype=dtype)

    # -- Repr --------------------------------------------------------------

    def __repr__(self) -> str:
        parts = []
        for m, d in zip(self._factors, self._dims, strict=True):
            name = type(m).__name__
            parts.append(f"{name}(dim={d})")
        signature = " x ".join(parts)
        return f"ProductManifold({signature}, total_dim={self._total_dim})"
