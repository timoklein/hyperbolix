"""Hyperboloid token embedding, the ``LorentzEmbeddings`` table of HELM (He et al. 2025).

HELM's ``Lorentz(k)`` stores points with ``<x, x>_L = -k``; hyperbolix stores them with
``<x, x>_L = -1/c``, so ``c = 1/k``.

Dimension key:
  V: vocabulary size (num_embeddings)
  A: ambient dim (dim = S + 1, time coordinate first)
  S: spatial dim
  ...: the id batch shape, e.g. (B, L)

References
----------
He, Neil, et al. "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts."
arXiv:2505.24722 (2025).
"""

import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Int

from hyperbolix.manifolds.hyperboloid import Hyperboloid

from ..optim import ManifoldParam
from .hyperboloid_core import spatial_to_hyperboloid


def hyperboloid_embedding_init(
    key: jax.Array,
    c: float,
    *,
    num_embeddings: int,
    dim: int,
    radius: float = 1.0,
    dtype: DTypeLike = jnp.float32,
) -> Float[Array, "V A"]:
    """Hyperboloid table with isotropic directions at a fixed geodesic radius.

    Each row is ``Hyperboloid.expmap_0((0, radius·u))`` at curvature ``c``, with ``u`` uniform on the
    spatial unit sphere, so every row sits at geodesic distance ``radius`` from the origin. HELM
    normalizes its draw over all ``A`` coordinates, time slot included, which gives a non-tangent
    vector and a radius of ``1 - O(u_0²)``.

    Args:
        key: PRNG key for the direction draw.
        c: Curvature the table is stored on (positive).
        num_embeddings: Vocabulary size ``V``.
        dim: Ambient dimension ``A`` (``>= 2``).
        radius: Geodesic distance of every row from the origin (default 1.0, HELM's scale).
        dtype: Storage dtype of the table.

    Returns:
        Table of shape ``(V, A)`` on the hyperboloid of curvature ``c``.
    """
    manifold = Hyperboloid(dtype=jnp.dtype(dtype))
    direction_VS = jax.random.normal(key, (num_embeddings, dim - 1), dtype=dtype)
    direction_VS = direction_VS / jnp.linalg.norm(direction_VS, axis=-1, keepdims=True)
    tangent_VA = jnp.concatenate(
        [jnp.zeros((num_embeddings, 1), dtype=dtype), jnp.asarray(radius, dtype=dtype) * direction_VS], axis=-1
    )
    return jax.vmap(manifold.expmap_0, in_axes=(0, None))(tangent_VA, c)


class HyperboloidEmbedding(nnx.Module):
    """Token embedding on the hyperboloid (HELM's ``LorentzEmbeddings`` without positional encoding).

    Looks up rows of a ``(V, A)`` table stored at the constructor's curvature ``c`` and maps them onto
    the sheet of the call's curvature by scaling the ambient vector by ``sqrt(c_table / c)`` (HELM:
    ``emb * sqrt(k_out / k_in)``). The map keeps each row's scaled radius and is the identity, bit for
    bit, at the table's own curvature. The table's curvature is fixed at construction, because a
    ``ManifoldParam`` lives on one sheet.

    The two parameterizations match HELM's two configurations. ``"manifold"`` (HELM's 120M model) is a
    ``ManifoldParam`` table of ambient points, initialized by ``hyperboloid_embedding_init``; train it
    with ``riemannian_adam``, which ``nnx.Optimizer(model, riemannian_adam(lr), wrt=nnx.Param)``
    applies to this leaf while every other parameter takes a plain Adam step (HELM: model learning
    rate, weight decay 0). ``"spatial"`` (HELM's 1B model) is a Euclidean ``(V, A - 1)`` table of
    spatial coordinates with ``N(0, 1)`` entries, the time slot rebuilt in the forward; train it with
    a Euclidean optimizer. Its rows start at geodesic radius ``≈ asinh(sqrt(c·(A - 1)))/sqrt(c)``
    (4.0 at ``A = 768``, ``c = 1``). HELM's spatial path applies no output-curvature map; here the
    call's ``c`` acts as in the manifold path.

    Args:
        num_embeddings: Vocabulary size ``V``.
        dim: Ambient dimension ``A`` of the output points (``>= 2``).
        c: Curvature the table is stored on (positive).
        rngs: NNX RNG streams; the init draws from ``rngs.params()``.
        parameterization: ``"manifold"`` (default) for a Riemannian optimizer (``riemannian_sgd``,
            ``riemannian_adam``), ``"spatial"`` for a Euclidean one such as ``optax.adam``.
        init_radius: Geodesic radius of every row at init for ``"manifold"`` (default 1.0, HELM's
            scale); ignored for ``"spatial"``.
        dtype: Compute and output dtype; None (default) uses the table's dtype (``param_dtype``).
        param_dtype: Storage dtype of the table (default ``jnp.float32``, also under
            ``jax_enable_x64``). For ``"manifold"`` the ``ManifoldParam``'s manifold computes in this
            dtype promoted to at least float32, so a Riemannian optimizer updates a half-precision
            table in float32 and casts back.

    Attributes:
        embedding: The table, a ``ManifoldParam`` ``(V, A)`` or an ``nnx.Param`` ``(V, A - 1)``.
    """

    def __init__(
        self,
        *,
        num_embeddings: int,
        dim: int,
        c: float,
        rngs: nnx.Rngs,
        parameterization: Literal["manifold", "spatial"] = "manifold",
        init_radius: float = 1.0,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if parameterization not in ("manifold", "spatial"):
            raise ValueError(
                f"HyperboloidEmbedding: parameterization must be 'manifold' or 'spatial', got {parameterization!r}"
            )
        if dim < 2:
            raise ValueError(f"HyperboloidEmbedding: dim is the ambient dim (spatial + 1) and must be >= 2, got {dim}")
        if num_embeddings < 1:
            raise ValueError(f"HyperboloidEmbedding: num_embeddings must be >= 1, got {num_embeddings}")
        if not (math.isfinite(c) and c > 0):
            raise ValueError(f"HyperboloidEmbedding: c must be positive and finite, got {c}")
        if not (math.isfinite(init_radius) and init_radius >= 0):
            raise ValueError(f"HyperboloidEmbedding: init_radius must be >= 0 and finite, got {init_radius}")

        self.num_embeddings = num_embeddings
        self.dim = dim
        self.c = c
        self.parameterization = parameterization
        self.dtype = dtype

        key = rngs.params()
        if parameterization == "manifold":
            table_VA = hyperboloid_embedding_init(
                key, c, num_embeddings=num_embeddings, dim=dim, radius=init_radius, dtype=param_dtype
            )
            self.embedding = ManifoldParam(
                table_VA,
                manifold=Hyperboloid(dtype=jnp.promote_types(param_dtype, jnp.float32)),
                c=c,
            )
        else:
            self.embedding = nnx.Param(jax.random.normal(key, (num_embeddings, dim - 1), dtype=param_dtype))

    def __call__(
        self,
        ids: Int[Array, "..."],
        c: float | Float[Array, ""],
    ) -> Float[Array, "... A"]:
        """Look up token ids.

        Args:
            ids: Integer token ids of any shape ``(...)``. Ids ``>= V`` or ``< -V`` give NaN rows
                (``jnp.take``'s fill mode). Ids from ``-V`` to ``-1`` count from the end, like Python
                indices, so a ``-1`` padding id silently gets the last token's row.
            c: Curvature of the output sheet (positive). A traced ``c`` (e.g. from
                ``LearnableCurvature``) receives a gradient from the embedding even where it equals the
                table's curvature (``d out/dc = -out/(2c)`` for ``"manifold"``); pass the Python float
                ``emb.c`` for rows with no curvature dependence.

        Returns:
            Points of shape ``(..., A)`` on the hyperboloid of curvature ``c``.
        """
        if not jnp.issubdtype(jnp.asarray(ids).dtype, jnp.integer):
            raise ValueError(f"HyperboloidEmbedding: ids must be integers, got dtype {jnp.asarray(ids).dtype}")
        table = self.embedding[...]  # (V, A) or (V, S)
        dtype = table.dtype if self.dtype is None else jnp.dtype(self.dtype)
        table = table.astype(dtype)
        if self.parameterization == "spatial":
            spatial_S = jnp.take(table, ids, axis=0)  # (..., S)
            return spatial_to_hyperboloid(spatial_S, jnp.asarray(self.c, dtype=dtype), c_out=jnp.asarray(c, dtype=dtype))

        rows_A = jnp.take(table, ids, axis=0)  # (..., A)
        # <s·x, s·x>_L = -s²/c_table = -1/c for s = sqrt(c_table/c): the whole ambient vector scales.
        # At c = c_table the scale is exactly 1.0 (x/x and sqrt(1) are exact), so the rows come back
        # bit for bit.
        sheet_scale = jnp.sqrt(jnp.asarray(self.c, dtype=dtype) / jnp.asarray(c, dtype=dtype))  # scalar
        return sheet_scale * rows_A
