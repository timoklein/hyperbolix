"""Pairwise distances and delta-hyperbolicity of point sets on a manifold."""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Key

from ..manifolds.protocol import Manifold, ScalarCurvature


def compute_pairwise_distances(
    points: Float[Array, "n_points dim"],
    manifold: Manifold,
    c: ScalarCurvature,
) -> Float[Array, "n_points n_points"]:
    """Pairwise geodesic distance matrix of a point set.

    Computed with two nested ``vmap`` calls in one pass, without chunking, so the full
    ``(n_points, n_points)`` matrix is held in memory; for more than 5,000 to 10,000 points,
    depending on available memory, subsample first.

    Parameters
    ----------
    points : Array
        Points on the manifold, shape ``(n_points, dim)``: ambient coordinates on the hyperboloid,
        ball coordinates on the Poincaré ball.
    manifold : Manifold
        Any manifold satisfying the ``Manifold`` protocol.
    c : ScalarCurvature
        Curvature, a positive scalar; a per-factor sequence for ``ProductManifold``.

    Returns
    -------
    Array
        Symmetric distance matrix of shape ``(n_points, n_points)``, zero on the diagonal.

    Examples
    --------
    >>> import jax
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.utils.helpers import compute_pairwise_distances
    >>>
    >>> manifold = Hyperboloid()
    >>> key = jax.random.PRNGKey(0)
    >>> points = jax.random.normal(key, (100, 11))
    >>> points = jax.vmap(manifold.proj, in_axes=(0, None))(points, 1.0)
    >>> distmat = compute_pairwise_distances(points, manifold, 1.0)
    >>> distmat.shape
    (100, 100)
    """

    def dist_fn(x, y):
        return manifold.dist(x, y, c)

    dist_col = jax.vmap(dist_fn, in_axes=(None, 0))  # Broadcasts x over all y
    dist_matrix_fn = jax.vmap(dist_col, in_axes=(0, None))  # Broadcasts over all x

    distmat = dist_matrix_fn(points, points)

    return distmat


_DELTA_VERSIONS = ("average", "max")


def _check_delta_version(version: str) -> None:
    """Raise ``ValueError`` unless ``version`` is ``"average"`` or ``"max"``."""
    if version not in _DELTA_VERSIONS:
        raise ValueError(f"version must be one of {_DELTA_VERSIONS}, got {version!r}.")


def compute_hyperbolic_delta(distmat: Float[Array, "n_points n_points"], *, version: str = "average") -> Float[Array, ""]:
    """Gromov delta-hyperbolicity of a finite metric space, from its distance matrix.

    For four points ``w, x, y, z`` form the sums ``d(w,x) + d(y,z)``, ``d(w,y) + d(x,z)`` and
    ``d(w,z) + d(x,y)``; the space is δ-hyperbolic when the two largest always differ by at most
    ``2δ``, and a smaller δ means a more tree-like space. The computation fixes the first point
    ``w`` as reference and uses the Gromov products ``(x|y)_w = (d(w,x) + d(w,y) - d(x,y))/2``: δ at
    a pair is ``max_k min((x|k)_w, (k|y)_w) - (x|y)_w``. The result is twice the requested
    statistic over all pairs, which accounts for the fixed reference point.

    Parameters
    ----------
    distmat : Array
        Symmetric distance matrix, shape ``(n_points, n_points)``.
    version : {"average", "max"}, optional
        ``"average"`` (the default) returns twice the mean δ over pairs, ``"max"`` twice the
        largest, an upper bound on the Gromov δ of the point set (the smallest δ for which the
        four-point condition holds). Any other value raises ``ValueError``.

    Returns
    -------
    Array
        The delta-hyperbolicity, a scalar.

    References
    ----------
    Gromov, M. (1987). "Hyperbolic groups." Essays in group theory.
    Chami, I., et al. (2021). "HoroPCA: Hyperbolic dimensionality reduction via horospherical
    projections." ICML 2021.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from hyperbolix.utils.helpers import compute_hyperbolic_delta
    >>>
    >>> distmat = jnp.array([
    ...     [0.0, 1.0, 2.0, 3.0],
    ...     [1.0, 0.0, 1.5, 2.5],
    ...     [2.0, 1.5, 0.0, 1.0],
    ...     [3.0, 2.5, 1.0, 0.0]
    ... ])
    >>> delta_avg = compute_hyperbolic_delta(distmat, version="average")
    >>> delta_max = compute_hyperbolic_delta(distmat, version="max")
    """
    _check_delta_version(version)
    # Gromov products with point 0 as reference: (i|j)_0 = [d(0,i) + d(0,j) - d(i,j)] / 2
    # distmat_i0[i, j] = d(i, 0) for all j (broadcast column 0 across columns)
    distmat_i0 = jnp.tile(distmat[:, 0:1], (1, distmat.shape[0]))  # shape: (n, n)
    # distmat_0j[i, j] = d(0, j) for all i (broadcast row 0 across rows)
    distmat_0j = jnp.tile(distmat[0:1, :], (distmat.shape[0], 1))  # shape: (n, n)

    gromov_prod_mat = (distmat_i0 + distmat_0j - distmat) / 2.0  # shape: (n, n)

    # (max, min)-matrix product (G ⊠ G)[i, j] = max_k min((i|k)_0, (k|j)_0). The second operand is indexed
    # on k, not i: max_k min(G[i,k], G[i,j]) is G[i,j], which makes delta identically 0.
    # A scan over k with a running maximum, not one broadcast jnp.minimum, which materializes an (n, n, n)
    # buffer (27 GB in float64 at sample_size=1500); the scan needs O(n^2) memory.
    def _step(running_max_NN, gromov_k):
        col_N, row_N = gromov_k  # G[:, k] = (i|k)_0 and G[k, :] = (k|j)_0
        cand_NN = jnp.minimum(col_N[:, None], row_N[None, :])  # (i, j) -> min((i|k)_0, (k|j)_0)
        return jnp.maximum(running_max_NN, cand_NN), None

    init_NN = jnp.full_like(gromov_prod_mat, -jnp.inf)
    # xs leading axis is k: (gromov_prod_mat.T)[k] = G[:, k], (gromov_prod_mat)[k] = G[k, :]
    max_min_prod, _ = jax.lax.scan(_step, init_NN, (gromov_prod_mat.T, gromov_prod_mat))

    delta_matrix = max_min_prod - gromov_prod_mat  # shape: (n, n)

    if version == "average":
        delta = jnp.mean(delta_matrix)
    else:  # "max", checked above
        delta = jnp.max(delta_matrix)

    # The factor 2 accounts for the fixed reference point.
    res = 2.0 * delta

    return res


def get_delta(
    points: Float[Array, "n_points dim"],
    manifold: Manifold,
    c: ScalarCurvature,
    *,
    sample_size: int = 1500,
    version: str = "average",
    key: Key[Array, ""] | None = None,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """Delta-hyperbolicity, diameter and relative delta of a point set.

    Subsamples at most ``sample_size`` points without replacement, computes their distance matrix,
    and returns δ (``compute_hyperbolic_delta``), the diameter (the largest pairwise distance) and
    the scale-invariant ratio δ / diameter.

    Parameters
    ----------
    points : Array
        Points on the manifold, shape ``(n_points, dim)``.
    manifold : Manifold
        Any manifold satisfying the ``Manifold`` protocol.
    c : ScalarCurvature
        Curvature, a positive scalar; a per-factor sequence for ``ProductManifold``.
    sample_size : int, optional
        Largest number of points used (default: 1500); larger sets are subsampled at random.
    version : {"average", "max"}, optional
        The δ statistic, as in ``compute_hyperbolic_delta`` (default: ``"average"``). Any other
        value raises ``ValueError``.
    key : PRNGKey or None, optional
        Random key for the subsampling, required when ``n_points > sample_size``.

    Returns
    -------
    tuple of Array
        ``(delta, diameter, relative_delta)``.

    Examples
    --------
    >>> import jax
    >>> from hyperbolix.manifolds import Hyperboloid
    >>> from hyperbolix.utils.helpers import get_delta
    >>>
    >>> manifold = Hyperboloid()
    >>> key = jax.random.PRNGKey(42)
    >>> points = jax.random.normal(key, (400, 11))
    >>> points = jax.vmap(manifold.proj, in_axes=(0, None))(points, 1.0)
    >>> key, subkey = jax.random.split(key)
    >>> delta, diam, rel_delta = get_delta(
    ...     points, manifold, c=1.0, sample_size=200, key=subkey
    ... )
    >>> bool(delta > 0.0) and bool(0.0 < rel_delta < 1.0)
    True
    """
    _check_delta_version(version)  # before the O(n²) distance matrix
    n_points = points.shape[0]

    if n_points > sample_size:
        if key is None:
            raise ValueError(f"Random key required for subsampling (n_points={n_points} > sample_size={sample_size})")
        indices = jax.random.permutation(key, n_points)[:sample_size]
        sub_points = points[indices]
    else:
        sub_points = points

    distmat = compute_pairwise_distances(sub_points, manifold, c)

    delta = compute_hyperbolic_delta(distmat, version=version)

    diam = jnp.max(distmat)

    rel_delta = delta / diam

    return delta, diam, rel_delta
