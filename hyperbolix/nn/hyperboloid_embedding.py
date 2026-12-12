"""Hyperboloid token embedding (the ``LorentzEmbeddings`` table of HELM, He et al. 2025).

Dimension key:
  V: vocabulary size (num_embeddings)
  A: ambient dim (dim = S + 1, time coordinate first)
  S: spatial dim
  ...: the id batch shape, e.g. (B, L)

Curvature convention: HELM's ``Lorentz(k)`` stores points with ``<x, x>_L = -k``; hyperbolix's
``Hyperboloid`` at curvature ``c`` stores them with ``<x, x>_L = -1/c``, so ``c = 1/k``. Geodesic
distances agree between the two (``d(o, x) = asinh(sqrt(c)·‖x_s‖)/sqrt(c)`` in both).

References
----------
He, Neil, et al. "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts."
arXiv:2505.24722 (2025). Reference code: ``helm/hypercore/nn/attention/lorentz_word_emb.py``
(``LorentzEmbeddings``) and ``helm/modules/helm_mice.py`` (``project_emb``).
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

    Each row is ``Hyperboloid.expmap_0((0, radius·u))`` at curvature ``c``, with ``u`` drawn
    uniformly from the spatial unit sphere (a normalized standard-normal draw over the ``S = A - 1``
    spatial coordinates). Every row therefore sits at geodesic distance ``radius`` from the origin,
    i.e. scaled radius ``sqrt(c)·radius``.

    Unlike HELM's reference init (which normalizes over all ``A`` coordinates including the
    time slot before calling ``expmap_0``, yielding a non-tangent vector with radius
    ``1 - O(u_0²)``), drawing the direction over the ``A - 1`` spatial coordinates alone
    places every row at exact geodesic distance ``radius`` regardless of curvature.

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

    Looks up rows of a ``(V, A)`` table of hyperboloid points stored at curvature ``c`` (the
    constructor's) and maps them onto the sheet of the call's curvature ``c`` by scaling the whole
    ambient vector by ``sqrt(c_table/c)`` (HELM: ``emb * sqrt(k_out/k_in)``). That map keeps the
    scaled radius ``sqrt(c)·d`` of every row; at the table's own curvature it is the identity, bit
    for bit.

    Two parameterizations, matching HELM's two configurations:

    - ``"manifold"`` (HELM ``project_emb=0``, the 120M model): the table is a
      :class:`~hyperbolix.optim.ManifoldParam` of shape ``(V, A)`` on ``Hyperboloid`` at ``c``,
      initialized by :func:`hyperboloid_embedding_init` (isotropic directions at geodesic radius
      ``init_radius``, the clean form of HELM's ``random_normal`` init). Train it with
      :func:`~hyperbolix.optim.riemannian_adam`, which ``nnx.Optimizer(model, riemannian_adam(lr),
      wrt=nnx.Param)`` applies to this leaf while every other ``nnx.Param`` takes a plain Adam
      step. HELM uses the model learning rate and weight decay 0 for the table (and geoopt's
      ``stabilize=1``, which ``riemannian_adam`` already does at every step; see its docstring),
      and AdamW for the Euclidean parameters.
    - ``"spatial"`` (HELM ``project_emb=1``, the 1B model): a Euclidean ``nnx.Param`` of shape
      ``(V, A - 1)`` with ``N(0, 1)`` entries (``torch.nn.Embedding``'s init) holding the spatial
      coordinates at the table's ``c``; the forward pass rebuilds the time slot with
      :func:`~hyperbolix.nn.hyperboloid_core.spatial_to_hyperboloid`. Train it with a
      Euclidean optimizer. Its rows start at spatial norm ``≈ sqrt(A - 1)``, i.e. geodesic radius
      ``≈ asinh(sqrt(c·(A - 1)))/sqrt(c)`` (4.0 at ``A = 768``, ``c = 1``). HELM's projection
      rebuilds time at ``k_in`` and applies no output-curvature map; here the call's ``c`` acts as
      in the manifold path.

    The table's curvature ``c`` is fixed at construction: a ``ManifoldParam`` lives on one sheet,
    and the optimizer reads its curvature from the parameter's metadata.

    Args:
        num_embeddings: Vocabulary size ``V``.
        dim: Ambient dimension ``A`` of the output points (spatial dim + 1, ``>= 2``).
        c: Curvature the table is stored on (positive).
        rngs: NNX RNG streams; the init draws from ``rngs.params()``.
        parameterization: ``"manifold"`` (default) or ``"spatial"``, see above. A table stored as
            ambient points (``"manifold"``) is trained with ``riemannian_sgd`` or ``riemannian_adam``;
            with a Euclidean optimizer such as ``optax.adam``, use ``"spatial"``.
        init_radius: Geodesic radius of every row at init for ``"manifold"`` (default 1.0, HELM's
            scale); ignored for ``"spatial"``.
        dtype: Compute and output dtype; None (default) uses the table's dtype (``param_dtype``).
        param_dtype: Storage dtype of the table (default ``jnp.float32``, pinned so it does not
            become float64 under ``jax_enable_x64``). Under ``parameterization="manifold"``, the
            table's ``ManifoldParam`` tag uses ``Hyperboloid`` in ``param_dtype``, promoted to
            ``jnp.float32`` for half-precision parameters (``float16``, ``bfloat16``), so a
            Riemannian optimizer computes updates in at least float32 and casts back to
            ``param_dtype``.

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
            ids: Integer token ids of any shape ``(...)``, with ``V = num_embeddings``. Ids
                ``>= V`` or ``< -V`` give NaN rows (``jnp.take``'s fill mode) rather than a
                silently clamped valid row. Ids from ``-V`` to ``-1`` count from the end, like
                Python indices, and return valid rows: a ``-1`` padding id gets the last token's
                row without an error.
            c: Curvature of the output sheet (positive). Passing the table's own curvature returns
                the stored rows unchanged. May be a traced value (e.g. from ``LearnableCurvature``):
                the output then depends on ``c`` even where ``c`` equals the table's curvature
                (``d out/dc = -out/(2c)`` for ``"manifold"``), so a learnable curvature passed here
                receives a gradient from the embedding. To look up the stored rows with no
                dependence on any curvature, pass the table's own ``emb.c`` (a Python float).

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
