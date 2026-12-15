"""Positional encodings for hyperbolic Transformers on the hyperboloid.

``HyperboloidPositionalEncoding`` is Hypformer's learnable relative encoding. ``hope`` and
``HyperboloidRoPE`` are HELM's rotary encoding (HOPE); ``hope_rotate_space`` applies the same
rotation to spatial coordinates only.

Dimension key
-------------
S : sequence positions
D : spatial dimension (even)
F : rotated coordinate pairs (``D // 2``)
A : ambient dimension (``D + 1``)

References
----------
He et al., "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts", 2025 (arXiv:2505.24722).
Yang et al., "Hypformer: Exploring Efficient Transformer Fully in Hyperbolic Space", KDD 2024 (arXiv:2407.01290).
"""

import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Real

from .hyperboloid_core import hyperboloid_residual, spatial_to_hyperboloid
from .hyperboloid_linear import HyperboloidHTCLinear


class HyperboloidPositionalEncoding(nnx.Module):
    """Hypformer's relative positional encoding: an HTC linear map added by a Lorentzian residual.

        p = HyperboloidHTCLinear(x),    out = hyperboloid_residual(x, p, c, w_y=position_weight).

    ``position_weight`` is a fixed scalar, as in Hypformer. It is not trainable because gradient
    descent could drive it below -1, where ``x + position_weight * p`` leaves the upper sheet: a
    spacelike sum gives NaN, a past-directed one a wrong point without error.

    Parameters
    ----------
    dim : int
        Ambient dimension ``d + 1`` of the input and output points.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    position_weight : float, optional
        Fixed weight of the position term, ``>= 0`` (default: 1.0, Hypformer's).
    init_scale : float or None, optional
        Uniform init bound of the HTC map; ``None`` (the default) is its fan-in bound
        ``sqrt(3 / dim)``.
    eps : float, optional
        Floor in ``hyperboloid_residual`` (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike
        Storage dtype of the HTC map's parameters (default: jnp.float32), cast to the compute dtype.

    Attributes
    ----------
    htc_linear : HyperboloidHTCLinear
        The map producing the position vector.
    position_weight : float
        Fixed weight of the position term.
    eps : float
        Floor in ``hyperboloid_residual``.

    References
    ----------
    Yang et al., "Hypformer: Exploring Efficient Transformer Fully in Hyperbolic Space", KDD 2024 (arXiv:2407.01290).
    """

    def __init__(
        self,
        *,
        dim: int,
        rngs: nnx.Rngs,
        position_weight: float = 1.0,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if position_weight < 0:
            raise ValueError(
                f"position_weight must be >= 0 (got {position_weight}): a negative weight can push the "
                "Lorentzian residual off the upper hyperboloid sheet."
            )
        self.htc_linear = HyperboloidHTCLinear(
            in_dim=dim, out_dim=dim, rngs=rngs, init_scale=init_scale, param_dtype=param_dtype
        )
        self.position_weight = position_weight
        self.eps = eps
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "... dim_plus_1"],
        c: float,
    ) -> Float[Array, "... dim_plus_1"]:
        """Add the positional encoding.

        Parameters
        ----------
        x : Array, shape (..., d+1)
            Points on the hyperboloid with curvature ``c``.
        c : float
            Curvature.

        Returns
        -------
        Array, shape (..., d+1)
            Encoded points on the hyperboloid with curvature ``c``.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        p = self.htc_linear(x, c, c_out=c)  # (..., d+1)
        return hyperboloid_residual(x, p, c, w_y=self.position_weight, eps=self.eps)


def _apply_rotary_interleaved(
    x: Float[Array, "... d"],
    cos_vals: Float[Array, "... half_d"],
    sin_vals: Float[Array, "... half_d"],
) -> Float[Array, "... d"]:
    """Rotate the pairs ``(x_0, x_1), (x_2, x_3), ...`` of the last axis by the given angles.

    Parameters
    ----------
    x : Array, shape (..., d)
        Spatial components, ``d`` even.
    cos_vals : Array, shape (..., d//2)
        Cosines of the angles, one per pair.
    sin_vals : Array, shape (..., d//2)
        Sines of the angles, one per pair.

    Returns
    -------
    Array, shape (..., d)
        Rotated spatial components.
    """
    x_pairs_F2 = x.reshape(*x.shape[:-1], -1, 2)  # (..., F, 2) where F = d//2
    x1_F = x_pairs_F2[..., 0]  # (..., F)
    x2_F = x_pairs_F2[..., 1]  # (..., F)
    y1_F = x1_F * cos_vals - x2_F * sin_vals  # 2D rotation per pair
    y2_F = x1_F * sin_vals + x2_F * cos_vals
    return jnp.stack([y1_F, y2_F], axis=-1).reshape(x.shape)  # (..., d)


def hope_rotate_space(
    x_space: Float[Array, "... seq d"],
    positions: Real[Array, "..."],
    *,
    base: float = 10000.0,
) -> Float[Array, "... seq d"]:
    """Rotate spatial coordinates by HOPE's interleaved-pair rotation, without a time coordinate.

    Rotates the pairs ``(x_0, x_1), (x_2, x_3), ...`` of the last axis by ``positions * theta_i``,
    ``theta_i = 1 / base^(2i/d)``. This is HELM's ``apply_rotary_emb``, which multi-head latent
    attention applies to a slice of the queries' and keys' spatial parts before it rebuilds the
    points. The rotation runs in the input dtype promoted to at least float32, as in HELM, and is
    cast back.

    Parameters
    ----------
    x_space : Array, shape (..., seq_len, d)
        Spatial components; ``d`` must be even, else ``ValueError``.
    positions : Array
        Integer positions, broadcast against ``x_space.shape[:-1]`` from the right: ``(seq_len,)``
        for all rows, ``(batch, seq_len)`` per row. Other layouts need singleton axes:
        ``(batch, 1, seq_len)`` for ``(batch, heads, seq_len, d)``, and ``positions[:, None]`` for
        HELM's ``(batch, seq_len, heads, d)``.
    base : float, optional
        Frequency base (default: 10000.0).

    Returns
    -------
    Array, same shape and dtype as ``x_space``
        Rotated spatial components; every pair keeps its norm.

    References
    ----------
    He et al., "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts", 2025 (arXiv:2505.24722).
    """
    d = x_space.shape[-1]
    if d % 2 != 0:
        raise ValueError(
            f"The rotation acts on pairs of spatial coordinates, so the spatial dimension must be even, got {d} "
            f"(x_space has shape {x_space.shape}; for hope() this is the ambient dimension minus the time coordinate)."
        )
    in_dtype = x_space.dtype
    dtype = jnp.promote_types(in_dtype, jnp.float32)  # f32 for bf16/f16, unchanged for f32/f64
    x_SD = x_space.astype(dtype)  # (..., S, D); no-op for f32/f64

    # theta_i = 1 / base^(2i/d). The index grid is built in the compute dtype: a bare jnp.arange is
    # int64 under jax_enable_x64 and would promote the encoding to float64.
    freqs_F = 1.0 / (base ** (jnp.arange(0, d, 2, dtype=dtype) / d))  # (F,) where F = d//2
    angles_SF = positions[..., None].astype(dtype) * freqs_F  # (..., S, F), positions' shape + (F,)
    cos_SF = jnp.cos(angles_SF)
    sin_SF = jnp.sin(angles_SF)

    rotated_SD = _apply_rotary_interleaved(x_SD, cos_SF, sin_SF)  # (..., S, D)
    return rotated_SD.astype(in_dtype)


def hope(
    z: Float[Array, "... seq d_plus_1"],
    positions: Real[Array, "..."],
    c: float,
    *,
    base: float = 10000.0,
    eps: float = 1e-7,
) -> Float[Array, "... seq d_plus_1"]:
    """Hyperbolic rotary positional encoding (HOPE).

    Rotates the spatial part of each point as RoPE does (``hope_rotate_space``) and rebuilds the time
    coordinate, which equals ``hyperboloid_hrc(z, R, c)`` for the block-diagonal rotation ``R``.
    Rotations keep norms, so the Minkowski inner product of two encoded points depends only on their
    relative position.

    Parameters
    ----------
    z : Array, shape (..., seq_len, d+1)
        Points on the hyperboloid; the spatial dimension ``d`` must be even, else ``ValueError``.
    positions : Array
        Integer positions, broadcast against ``z.shape[:-1]`` from the right (see
        ``hope_rotate_space``).
    c : float
        Curvature (positive).
    base : float, optional
        Frequency base (default: 10000.0).
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).

    Returns
    -------
    Array, shape (..., seq_len, d+1)
        Rotated points on the hyperboloid with curvature ``c``.

    References
    ----------
    He et al., "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts", 2025 (arXiv:2505.24722).
    """
    spatial_SD = z[..., 1:]  # (..., S, D) where S=seq, D=spatial dim

    rotated_SD = hope_rotate_space(spatial_SD, positions, base=base)  # (..., S, D)

    # Rebuild the time coordinate (the hyperboloid_hrc tail at c_in == c_out).
    return spatial_to_hyperboloid(rotated_SD, c, eps=eps)  # (..., S, A)


class HyperboloidRoPE(nnx.Module):
    """Parameter-free module wrapper of ``hope``.

    Parameters
    ----------
    dim : int
        Ambient dimension ``d + 1``; ``d`` must be even and at least 2, else ``ValueError``.
    base : float, optional
        Frequency base (default: 10000.0).
    eps : float, optional
        Floor of the time rebuild (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.

    References
    ----------
    He et al., "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts", 2025 (arXiv:2505.24722).
    """

    def __init__(
        self,
        *,
        dim: int,
        base: float = 10000.0,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
    ):
        if dim < 3 or (dim - 1) % 2 != 0:
            raise ValueError(
                f"HyperboloidRoPE: dim is the ambient dimension; the spatial dimension dim - 1 must be even "
                f"and >= 2 (the rotation acts on adjacent pairs), got dim = {dim}"
            )
        self.dim = dim
        self.base = base
        self.eps = eps
        self.dtype = dtype

    def __call__(
        self,
        x: Float[Array, "... seq d_plus_1"],
        positions: Real[Array, "..."],
        c: float,
    ) -> Float[Array, "... seq d_plus_1"]:
        """Apply HOPE.

        Parameters
        ----------
        x : Array, shape (..., seq_len, d+1)
            Points on the hyperboloid with curvature ``c``; the last axis must be ``dim``, else
            ``ValueError``.
        positions : Array
            Integer positions, broadcast against ``x.shape[:-1]`` (see ``hope_rotate_space``).
        c : float
            Curvature.

        Returns
        -------
        Array, shape (..., seq_len, d+1)
            Rotated points on the hyperboloid.
        """
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"HyperboloidRoPE: x must have dim = {self.dim} ambient coordinates (spatial dim "
                f"{self.dim - 1}) on its last axis, got shape {x.shape}"
            )
        if self.dtype is not None:
            x = x.astype(self.dtype)
        return hope(x, positions, c, base=self.base, eps=self.eps)
