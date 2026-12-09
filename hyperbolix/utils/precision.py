r"""Matmul precision for float32 dot products that compute manifold geometry.

:data:`MATMUL_PRECISION` (``jax.lax.Precision.HIGHEST``) is pinned on sites where
hyperbolic geometry is computed and nowhere else. It is not user-configurable, with one
named exception: ``HyperboloidMLA(score_precision=...)`` controls the precision of its
two attention-score einsums and defaults to ``MATMUL_PRECISION``.

Remaining layer weight GEMMs pass no ``precision`` keyword and follow JAX's
``jax_default_matmul_precision`` (which defaults to TF32 on float32 GPU tensor cores),
with two exceptions: point-to-hyperplane layers (whose kernel dot *is* a pinned geometry
einsum) and FGG layers (whose ``x @ V`` is a Minkowski inner product).

Pinned to ``HIGHEST``
---------------------
- Vector-vector reductions inside ``manifolds/`` (behind ``dist``, ``addition``,
  ``gyration``, ``expmap``, ``logmap``, ``ptransp``, ``tangent_inner``, ``egrad2rgrad``,
  the Lorentz inner product, Busemann coordinates, and boundary factors) and
  ``decomposition/`` (HoroPCA) contractions.
- ``hyperboloid_midpoint`` and ``poincare_weighted_midpoint``, whose cancellation-free
  normalizers require float32-accurate inputs.
- Patch extraction via ``conv_general_dilated_patches`` in ``PoincarePPConv2D``,
  ``PVConv2D``, and the active-dropout patch path of ``HyperboloidFHNNConv2D``, where
  XLA lowers patch extraction as a 0/1 convolution (a data copy that TF32 would round).
- Attention score and aggregation einsums in ``hyperboloid_attention.py`` and
  ``hyperboloid_mla.py`` (subject to ``score_precision`` in ``HyperboloidMLA``), plus
  the spatial residual projection added to the aggregate.
- Point-to-hyperplane einsums — ``Hyperboloid._compute_mlr``, ``Poincare._compute_mlr_pp``,
  ``ProperVelocity._compute_mlr``, ``HyperboloidFHCNNMLR``, and ``HyperboloidFGGMLR`` —
  and the hidden layers built on them: ``HyperboloidPLFCLinear``, ``PoincarePPLinear``,
  ``PVLinear``, ``HyperboloidILNNConv2D``, ``PoincarePPConv2D``, and ``PVConv2D``.
- The FGG product ``x @ V`` in ``HyperboloidFGGLinear`` and ``HyperboloidFGGConv2D``,
  where ``V`` absorbs the Minkowski metric so ``-x_0 * V_0 + <x_s, V_s>`` cancels inside
  a single accumulation.

Following JAX's default
-----------------------
The remaining layer weight GEMMs — ``HyperboloidHTCLinear`` (including attention Q/K/V
projections), ``HyperboloidFHCNNLinear``, ``HyperboloidFHNNLinear``,
``HyperboloidFHCNNConv2D``, ``HyperboloidFHNNConv2D``'s native convolution,
``PoincareGaneaLinear``, ``HyperboloidHRCConv2D``, ``PoincareVQMLR``'s codebook matmul,
and ``HyperPPFeatureScaling``'s ``nnx.Linear`` — pass no ``precision`` keyword and
follow ``jax_default_matmul_precision``.

To run all float32 matmuls in full float32 (recommended for deep or gradient-sensitive
hyperbolic stacks), set JAX's global configuration (which is jit-cache aware)::

    jax.config.update("jax_default_matmul_precision", "highest")

or scope it to a block::

    with jax.default_matmul_precision("highest"):
        logits = model(x)

Why geometry sites are pinned
-----------------------------
On float32 GPU tensor cores, TF32 truncates inputs to a 10-bit mantissa (~1e-3 relative
error instead of float32's ~1e-7). Hyperbolic geometry operations rely on float32
accuracy across cancellations — Lorentz inner products ``-x_0 y_0 + <x_s, y_s>``,
midpoint normalizers, Poincaré/stereographic boundary factors ``1 - c*||x||^2``, and
MLR ``asinh`` arguments — where TF32 rounding degrades accuracy substantially.

``HIGHEST`` is a no-op on CPU and for float64 on every backend.
"""

import jax

MATMUL_PRECISION = jax.lax.Precision.HIGHEST
"""Precision for dot products that compute manifold geometry rather than plain layer weights.

Fixed at ``HIGHEST`` and not user-configurable, except for the two score einsums of
``HyperboloidMLA(score_precision=...)`` (which default to this value). Plain layer weight
GEMMs pass no ``precision`` keyword and follow ``jax_default_matmul_precision``, except
for point-to-hyperplane layers and FGG layers (see the module docstring).
"""
