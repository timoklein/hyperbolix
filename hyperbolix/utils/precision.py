"""Matmul precision for float32 dot products that compute manifold geometry.

``MATMUL_PRECISION`` (``jax.lax.Precision.HIGHEST``) is pinned only on the dot products whose
results cancel: the vector reductions of the manifolds and of HoroPCA, the Lorentz and Poincaré
midpoints, the patch extraction of the Poincaré and proper-velocity convolutions (a 0/1
convolution that TF32 would round), the attention score and aggregation einsums, the
point-to-hyperplane products of the MLR heads and of the layers built on them, and the FGG
product ``x @ V``, where ``V`` absorbs the Minkowski metric. TF32 keeps a 10-bit mantissa, about
1e-3 relative error, and these cancellations amplify it. The pin is not user-configurable,
except through ``HyperboloidMLA(score_precision=...)`` for its two score einsums.

The other weight GEMMs pass no ``precision`` and follow ``jax_default_matmul_precision``, which
defaults to TF32 on float32 GPU tensor cores. For deep or gradient-sensitive stacks set it to
``"highest"``, for the whole program with
``jax.config.update("jax_default_matmul_precision", "highest")`` or for one block with
``with jax.default_matmul_precision("highest"):``. ``HIGHEST`` changes nothing on CPU or in
float64. The full list of sites is in ``docs/user-guide/numerical-stability/precision-on-gpus.md``.
"""

import jax

MATMUL_PRECISION = jax.lax.Precision.HIGHEST
"""Precision for dot products that compute manifold geometry rather than plain layer weights.

Fixed at ``HIGHEST`` and not user-configurable, except for the two score einsums of
``HyperboloidMLA(score_precision=...)`` (which default to this value). Plain layer weight
GEMMs pass no ``precision`` keyword and follow ``jax_default_matmul_precision``, except
for point-to-hyperplane layers and FGG layers (see the module docstring).
"""
