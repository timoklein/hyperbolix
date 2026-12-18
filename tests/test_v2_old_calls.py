"""A 1.7 call fails loudly on 2.0, or it runs unchanged.

Every public name of hyperbolix 1.7.0 is checked against this tree:

- an export is gone from its 2.0 package (``nn_layers`` names are looked up in ``hyperbolix.nn``),
- or its 1.7-style call raises ``TypeError``,
- or its signature is the 1.7 one (parameter names, kinds, defaults), so the call runs as in 1.7,
- or it is listed in ``STILL_RUNS`` with the reason the call keeps its 1.7 meaning.

The 1.7-style call of a callable passes its 1.7 required arguments the 1.7 way (positional
where 1.7 allowed it, keyword-only arguments by name). For the members of a surviving name
(methods, ``__call__``, the functions of a module) three properties are checked: a call that
still binds puts every argument into the parameter of the same name, a 1.7 argument that 2.0
dropped or renamed raises ``TypeError`` when passed by name, and a 1.7 property is gone or
still a property.

The table below is generated from the frozen 1.7.0 signatures; do not edit it by hand.
"""

import ast
import importlib
import inspect

import pytest

# ``nn_layers`` became ``hyperbolix.nn``; every other package kept its path.
NEW_PACKAGE = {
    "hyperbolix": "hyperbolix",
    "decomposition": "hyperbolix.decomposition",
    "distributions": "hyperbolix.distributions",
    "manifolds": "hyperbolix.manifolds",
    "nn_layers": "hyperbolix.nn",
    "optim": "hyperbolix.optim",
    "utils": "hyperbolix.utils",
}

# Exports whose signature changed but whose 1.7-style call (the required arguments, passed the
# 1.7 way) still runs on 2.0, each with the reason it keeps its 1.7 meaning. Every 1.7 argument
# that 2.0 removed or renamed raises when passed by name (checked below). The golden comparison
# of 1.7.0 against 2.0 (bit for bit; case ids in brackets) covers each callable listed here.
STILL_RUNS: dict[str, str] = {
    # The stored curvature `c=1.0` of the constructor is gone (spec decision 8); no operation
    # read it, so `Poincare()` builds the same manifold. [mf.<Model>.* cases]
    "manifolds.HalfSpace": "only the unread stored c is gone",
    "manifolds.Hyperboloid": "only the unread stored c is gone",
    "manifolds.Klein": "only the unread stored c is gone",
    "manifolds.Poincare": "only the unread stored c is gone",
    "manifolds.ProperVelocity": "only the unread stored c is gone",
    "manifolds.Stereographic": "only the unread stored c is gone",
    # Options became keyword-only; the required arguments are unchanged.
    "decomposition.CoSNE": "n_components keyword-only [decomp.CoSNE[*]]",
    "nn_layers.hope_rotate_space": "base keyword-only [fn.hope_rotate_space]",
    "optim.riemannian_adam": "options keyword-only [optim.riemannian_adam[*]]",
    "optim.riemannian_sgd": "options keyword-only [optim.riemannian_sgd[*]]",
    "utils.compute_hyperbolic_delta": "version keyword-only [utils.delta]",
    # A removed option whose default was the only remaining formula: `version_idx=0` is the
    # default distance (2.0 `smoothed=False`), `manifold_module=None` built the manifold that
    # the 2.0 function builds itself.
    "decomposition.horo_projection": "version_idx=0 is smoothed=False [decomp.horopca_functions]",
    "nn_layers.poincare_relu": "manifold_module=None gone [fn.poincare_relu[*]]",
    "nn_layers.poincare_leaky_relu": "manifold_module=None gone, negative_slope keyword-only [fn.poincare_leaky_relu]",
    "nn_layers.poincare_tanh": "manifold_module=None gone [fn.poincare_tanh]",
    # Positional parameters renamed in place (RENAMED_IN_PLACE), options keyword-only.
    "nn_layers.build_spacelike_V": "U_IO, b_O renamed U, b; eps keyword-only [fn.build_spacelike_V]",
    "optim.mark_manifold_param": "curvature renamed c [optim.metadata]",
    "utils.compute_pairwise_distances": "manifold_module renamed manifold; version_idx=0 gone [utils.delta]",
    "utils.get_delta": "manifold_module renamed manifold; version_idx=0 gone; options keyword-only [utils.delta]",
    # A default that became dtype-dependent: float64 keeps 1e-8, a coarser dtype stops at 100·eps (2.1).
    "decomposition.frechet_mean": "tol=None is 1e-8 in float64, 16·eps on √c·δ otherwise",
    # Not a call: type aliases, a sentinel and its class, and an nnx.Variable tag whose
    # constructor is Flax's.
    "manifolds.Curvature": "type alias",
    "manifolds.ScalarCurvature": "type alias",
    "utils.AUTO": "sentinel value",
    "utils.Auto": "the sentinel's class",
    "nn_layers.RoutingBias": "nnx.Variable subclass",
}

# Positional parameters that 2.0 renamed without changing their place or meaning:
# callable -> {1.7 name: 2.0 name}. A 1.7 call that passes them positionally still binds.
RENAMED_IN_PLACE: dict[str, dict[str, str]] = {
    "nn_layers.HyperPPFeatureScaling.__call__": {"x_BD": "x"},
    "nn_layers.build_spacelike_V": {"U_IO": "U", "b_O": "b"},
    "optim.mark_manifold_param": {"curvature": "c"},
    "utils.compute_pairwise_distances": {"manifold_module": "manifold"},
    "utils.get_delta": {"manifold_module": "manifold"},
}
# --- generated table begin (logs/2026-12-07_v2.0/merge-4b/gen_old_calls_table.py)
# Every public name of 1.7.0 by package, with its kind.
OLD_EXPORTS: dict[str, str] = {
    "decomposition.CoSNE": "class",
    "decomposition.HoroPCA": "class",
    "decomposition.conditional_probabilities": "function",
    "decomposition.fit_cosne": "function",
    "decomposition.fit_horopca": "function",
    "decomposition.frechet_mean": "function",
    "decomposition.horo_projection": "function",
    "decomposition.horopca_loss": "function",
    "decomposition.joint_probabilities": "function",
    "decomposition.kl_divergence_loss": "function",
    "decomposition.lift_ideals": "function",
    "decomposition.low_dim_probabilities": "function",
    "decomposition.magnitude_loss": "function",
    "decomposition.orthonormalize_rows": "function",
    "decomposition.transform_horopca": "function",
    "distributions.uniform_poincare": "module",
    "distributions.wrapped_normal_hyperboloid": "module",
    "distributions.wrapped_normal_poincare": "module",
    "hyperbolix.LearnableCurvature": "class",
    "hyperbolix.decomposition": "module",
    "hyperbolix.distributions": "module",
    "hyperbolix.manifolds": "module",
    "hyperbolix.nn_layers": "module",
    "hyperbolix.optim": "module",
    "hyperbolix.utils": "module",
    "manifolds.Curvature": "value",
    "manifolds.Euclidean": "class",
    "manifolds.HalfSpace": "class",
    "manifolds.Hyperboloid": "class",
    "manifolds.Klein": "class",
    "manifolds.Manifold": "class",
    "manifolds.Poincare": "class",
    "manifolds.ProductManifold": "class",
    "manifolds.ProperVelocity": "class",
    "manifolds.ScalarCurvature": "value",
    "manifolds.Stereographic": "class",
    "manifolds.isometry_mappings": "module",
    "nn_layers.FGGConv2D": "class",
    "nn_layers.FGGLinear": "class",
    "nn_layers.FGGLorentzMLR": "class",
    "nn_layers.FGGMeanOnlyBatchNorm": "class",
    "nn_layers.HRCBatchNorm": "class",
    "nn_layers.HRCDropout": "class",
    "nn_layers.HRCLayerNorm": "class",
    "nn_layers.HRCRMSNorm": "class",
    "nn_layers.HTCLinear": "class",
    "nn_layers.HypConv2DHyperboloid": "class",
    "nn_layers.HypConv2DHyperboloidFHNN": "class",
    "nn_layers.HypConv2DHyperboloidILNN": "class",
    "nn_layers.HypConv2DPV": "class",
    "nn_layers.HypConv2DPoincare": "class",
    "nn_layers.HypLinearHyperboloidBusemann": "class",
    "nn_layers.HypLinearHyperboloidFHCNN": "class",
    "nn_layers.HypLinearHyperboloidFHNN": "class",
    "nn_layers.HypLinearHyperboloidPLFC": "class",
    "nn_layers.HypLinearPV": "class",
    "nn_layers.HypLinearPoincare": "class",
    "nn_layers.HypLinearPoincareBusemann": "class",
    "nn_layers.HypLinearPoincarePP": "class",
    "nn_layers.HypRegressionHyperboloid": "class",
    "nn_layers.HypRegressionHyperboloidBusemann": "class",
    "nn_layers.HypRegressionPV": "class",
    "nn_layers.HypRegressionPoincare": "class",
    "nn_layers.HypRegressionPoincareBusemann": "class",
    "nn_layers.HypRegressionPoincarePP": "class",
    "nn_layers.HypVQEmbeddingPoincare": "class",
    "nn_layers.HypVQMLRPoincare": "class",
    "nn_layers.HyperPPFeatureScaling": "class",
    "nn_layers.HyperbolicFullAttention": "class",
    "nn_layers.HyperbolicLinearAttention": "class",
    "nn_layers.HyperbolicRoPE": "class",
    "nn_layers.HyperbolicSoftmaxAttention": "class",
    "nn_layers.HyperboloidGyroBatchNorm": "class",
    "nn_layers.HyperboloidGyroRMSNorm": "class",
    "nn_layers.HypformerPositionalEncoding": "class",
    "nn_layers.LorentzConv2D": "class",
    "nn_layers.LorentzEmbedding": "class",
    "nn_layers.LorentzMLA": "class",
    "nn_layers.LorentzMoE": "class",
    "nn_layers.LorentzMoEGate": "class",
    "nn_layers.LorentzResidual": "class",
    "nn_layers.LorentzSwiGLU": "class",
    "nn_layers.MoERoutingStats": "class",
    "nn_layers.PoincareBatchNorm2D": "class",
    "nn_layers.PoincareGyroRMSNorm": "class",
    "nn_layers.PoincareVQOutput": "class",
    "nn_layers.ProperVelocityGyroBatchNorm": "class",
    "nn_layers.ProperVelocityGyroRMSNorm": "class",
    "nn_layers.RoutingBias": "class",
    "nn_layers.build_spacelike_V": "function",
    "nn_layers.busemann_fc_poincare_output": "function",
    "nn_layers.extract_patches": "function",
    "nn_layers.focus_transform": "function",
    "nn_layers.frechet_variance": "function",
    "nn_layers.hcat_ambient_dim": "function",
    "nn_layers.hope": "function",
    "nn_layers.hope_rotate_space": "function",
    "nn_layers.hrc": "function",
    "nn_layers.hrc_gelu": "function",
    "nn_layers.hrc_leaky_relu": "function",
    "nn_layers.hrc_relu": "function",
    "nn_layers.hrc_swish": "function",
    "nn_layers.hrc_tanh": "function",
    "nn_layers.htc": "function",
    "nn_layers.hyp_avg_pool2d": "function",
    "nn_layers.hyp_flatten2d": "function",
    "nn_layers.hyp_gelu": "function",
    "nn_layers.hyp_leaky_relu": "function",
    "nn_layers.hyp_relu": "function",
    "nn_layers.hyp_swish": "function",
    "nn_layers.hyp_tanh": "function",
    "nn_layers.lorentz_embedding_init": "function",
    "nn_layers.lorentz_midpoint": "function",
    "nn_layers.lorentz_residual": "function",
    "nn_layers.lorentz_scale": "function",
    "nn_layers.moe_sequence_balance_loss": "function",
    "nn_layers.poincare_leaky_relu": "function",
    "nn_layers.poincare_midpoint": "function",
    "nn_layers.poincare_relu": "function",
    "nn_layers.poincare_tanh": "function",
    "nn_layers.poincare_weighted_midpoint": "function",
    "nn_layers.sinh_lift_to_hyperboloid": "function",
    "nn_layers.spatial_to_hyperboloid": "function",
    "optim.ManifoldParam": "class",
    "optim.RAdamState": "class",
    "optim.RSGDState": "class",
    "optim.get_manifold_info": "function",
    "optim.has_manifold_params": "function",
    "optim.mark_manifold_param": "function",
    "optim.riemannian_adam": "function",
    "optim.riemannian_sgd": "function",
    "utils.AUTO": "value",
    "utils.Auto": "class",
    "utils.LearnableCurvature": "class",
    "utils.acosh": "function",
    "utils.asinh": "function",
    "utils.atanh": "function",
    "utils.capped_exp": "function",
    "utils.compute_hyperbolic_delta": "function",
    "utils.compute_pairwise_distances": "function",
    "utils.cosh": "function",
    "utils.get_delta": "function",
    "utils.safe_hypot": "function",
    "utils.safe_hypot_norm": "function",
    "utils.safe_norm": "function",
    "utils.safe_normalize": "function",
    "utils.safe_sqrt": "function",
    "utils.sinh": "function",
    "utils.smooth_clamp": "function",
    "utils.smooth_clamp_max": "function",
    "utils.smooth_clamp_min": "function",
    "utils.tanh": "function",
}

# The 1.7.0 parameters of every public callable (self/cls dropped); None marks a property.
OLD_CALLABLES: dict[str, tuple[str, ...] | None] = {
    "decomposition.CoSNE.__init__": (
        "manifold",
        "n_components=2",
        "*perplexity=30.0",
        "*gamma=0.1",
        "*learning_rate=0.5",
        "*learning_rate_h=0.01",
        "*early_exaggeration=12.0",
        "*n_iter=1000",
        "*exploration_n_iter=500",
        "*exact_cauchy=False",
    ),
    "decomposition.CoSNE.fit": ("x_ND", "c", "key"),
    "decomposition.CoSNE.fit_transform": ("x_ND", "c", "key"),
    "decomposition.HoroPCA.__init__": (
        "manifold",
        "n_components",
        "*lr=0.001",
        "*max_steps=100",
        "*center_data=True",
        "*frechet_step_size=1.0",
        "*frechet_tol=1e-08",
        "*frechet_max_iters=100",
    ),
    "decomposition.HoroPCA.fit": ("x_ND", "c", "key"),
    "decomposition.HoroPCA.fit_transform": ("x_ND", "c", "key"),
    "decomposition.HoroPCA.transform": ("x_ND",),
    "decomposition.conditional_probabilities": ("dist_NN", "perplexity", "*n_steps=100"),
    "decomposition.fit_cosne": (
        "dist_NN",
        "x_sqnorms_N",
        "c",
        "key",
        "*n_components",
        "*perplexity",
        "*gamma",
        "*learning_rate",
        "*learning_rate_h",
        "*early_exaggeration",
        "*n_iter",
        "*exploration_n_iter",
        "*exact_cauchy=False",
    ),
    "decomposition.fit_horopca": ("x_NA", "c", "key", "*n_components", "*lr=0.001", "*max_steps=100"),
    "decomposition.frechet_mean": ("x_NR", "manifold", "c", "*step_size=1.0", "*tol=1e-08", "*max_iters=100", "*init_D=None"),
    "decomposition.horo_projection": ("x_A", "q_ortho_KD", "c", "version_idx=0"),
    "decomposition.horopca_loss": ("q_KD", "x_NA", "c"),
    "decomposition.joint_probabilities": ("dist_NN", "perplexity"),
    "decomposition.kl_divergence_loss": ("y_NK", "p_NN", "gamma", "c", "*exact_cauchy=False"),
    "decomposition.lift_ideals": ("q_KD",),
    "decomposition.low_dim_probabilities": ("y_NK", "gamma", "c", "*exact_cauchy=False"),
    "decomposition.magnitude_loss": ("y_NK", "x_sqnorms_N"),
    "decomposition.orthonormalize_rows": ("q_KD",),
    "decomposition.transform_horopca": ("x_NA", "q_ortho_KD", "c"),
    "distributions.uniform_poincare.log_prob": ("x", "c", "R", "center=None", "manifold_module=None"),
    "distributions.uniform_poincare.sample": (
        "key",
        "n",
        "c",
        "R",
        "sample_shape=()",
        "center=None",
        "dtype=None",
        "manifold_module=None",
    ),
    "distributions.uniform_poincare.volume": ("c", "n", "R", "dtype=None"),
    "distributions.wrapped_normal_hyperboloid.log_prob": (
        "z",
        "mu",
        "sigma=None",
        "c=None",
        "manifold_module=None",
        "*scale=None",
        "*cov=None",
    ),
    "distributions.wrapped_normal_hyperboloid.sample": (
        "key",
        "mu",
        "sigma=None",
        "c=None",
        "sample_shape=()",
        "dtype=None",
        "manifold_module=None",
        "*scale=None",
        "*cov=None",
    ),
    "distributions.wrapped_normal_poincare.log_prob": (
        "z",
        "mu",
        "sigma=None",
        "c=None",
        "manifold_module=None",
        "*scale=None",
        "*cov=None",
    ),
    "distributions.wrapped_normal_poincare.sample": (
        "key",
        "mu",
        "sigma=None",
        "c=None",
        "sample_shape=()",
        "dtype=None",
        "manifold_module=None",
        "*scale=None",
        "*cov=None",
    ),
    "hyperbolix.LearnableCurvature.__init__": (
        "init_c=1.0",
        "*parameterization='log'",
        "*c_min=AUTO",
        "*c_max=AUTO",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "hyperbolix.LearnableCurvature.__call__": (),
    "hyperbolix.LearnableCurvature.eval_from_raw": ("raw",),
    "manifolds.Euclidean.__init__": ("dtype=<class 'jax.numpy.float32'>",),
    "manifolds.Euclidean.addition": ("x", "y", "c=0.0"),
    "manifolds.Euclidean.c": None,
    "manifolds.Euclidean.dist": ("x", "y", "c=0.0", "version_idx=0"),
    "manifolds.Euclidean.dist_0": ("x", "c=0.0", "version_idx=0"),
    "manifolds.Euclidean.egrad2rgrad": ("grad", "x", "c=0.0"),
    "manifolds.Euclidean.expmap": ("v", "x", "c=0.0"),
    "manifolds.Euclidean.expmap_0": ("v", "c=0.0"),
    "manifolds.Euclidean.is_in_manifold": ("x", "c=0.0", "atol=None"),
    "manifolds.Euclidean.is_in_tangent_space": ("v", "x", "c=0.0", "atol=None"),
    "manifolds.Euclidean.logmap": ("y", "x", "c=0.0"),
    "manifolds.Euclidean.logmap_0": ("y", "c=0.0"),
    "manifolds.Euclidean.proj": ("x", "c=0.0"),
    "manifolds.Euclidean.ptransp": ("v", "x", "y", "c=0.0"),
    "manifolds.Euclidean.ptransp_0": ("v", "y", "c=0.0"),
    "manifolds.Euclidean.retraction": ("v", "x", "c=0.0"),
    "manifolds.Euclidean.scalar_mul": ("r", "x", "c=0.0"),
    "manifolds.Euclidean.tangent_inner": ("u", "v", "x", "c=0.0"),
    "manifolds.Euclidean.tangent_norm": ("v", "x", "c=0.0"),
    "manifolds.Euclidean.tangent_proj": ("v", "x", "c=0.0"),
    "manifolds.HalfSpace.__init__": ("dtype=<class 'jax.numpy.float32'>", "*c=1.0"),
    "manifolds.HalfSpace.addition": ("x", "y", "c"),
    "manifolds.HalfSpace.c": None,
    "manifolds.HalfSpace.dist": ("x", "y", "c", "version_idx=0"),
    "manifolds.HalfSpace.dist_0": ("x", "c", "version_idx=0"),
    "manifolds.HalfSpace.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.HalfSpace.expmap": ("v", "x", "c"),
    "manifolds.HalfSpace.expmap_0": ("v", "c"),
    "manifolds.HalfSpace.gyro_difference": ("x", "y", "c"),
    "manifolds.HalfSpace.is_in_manifold": ("x", "c", "atol=None"),
    "manifolds.HalfSpace.is_in_tangent_space": ("v", "x", "c", "atol=None"),
    "manifolds.HalfSpace.logmap": ("y", "x", "c"),
    "manifolds.HalfSpace.logmap_0": ("y", "c"),
    "manifolds.HalfSpace.proj": ("x", "c"),
    "manifolds.HalfSpace.proj_batch": ("x", "c"),
    "manifolds.HalfSpace.ptransp": ("v", "x", "y", "c"),
    "manifolds.HalfSpace.ptransp_0": ("v", "y", "c"),
    "manifolds.HalfSpace.retraction": ("v", "x", "c"),
    "manifolds.HalfSpace.scalar_mul": ("r", "x", "c"),
    "manifolds.HalfSpace.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.HalfSpace.tangent_norm": ("v", "x", "c"),
    "manifolds.HalfSpace.tangent_proj": ("v", "x", "c"),
    "manifolds.Hyperboloid.__init__": ("dtype=<class 'jax.numpy.float32'>", "*c=1.0"),
    "manifolds.Hyperboloid.addition": ("x", "y", "c"),
    "manifolds.Hyperboloid.busemann": ("x", "v", "c"),
    "manifolds.Hyperboloid.c": None,
    "manifolds.Hyperboloid.compute_mlr": ("x", "z", "r", "c", "min_enorm=1e-15"),
    "manifolds.Hyperboloid.create_origin": ("c", "dim"),
    "manifolds.Hyperboloid.dist": ("x", "y", "c", "version_idx=0"),
    "manifolds.Hyperboloid.dist_0": ("x", "c", "version_idx=0"),
    "manifolds.Hyperboloid.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.Hyperboloid.embed_spatial_0": ("v_spatial",),
    "manifolds.Hyperboloid.expmap": ("v", "x", "c"),
    "manifolds.Hyperboloid.expmap_0": ("v", "c"),
    "manifolds.Hyperboloid.gyro_difference": ("x", "y", "c"),
    "manifolds.Hyperboloid.hcat": ("points", "c=1.0"),
    "manifolds.Hyperboloid.is_in_manifold": ("x", "c", "atol=None"),
    "manifolds.Hyperboloid.is_in_tangent_space": ("v", "x", "c", "atol=None"),
    "manifolds.Hyperboloid.log_radius_concat": ("points", "c=1.0"),
    "manifolds.Hyperboloid.logmap": ("y", "x", "c"),
    "manifolds.Hyperboloid.logmap_0": ("y", "c"),
    "manifolds.Hyperboloid.lorentz_boost": ("mu", "c"),
    "manifolds.Hyperboloid.minkowski_inner": ("x", "y"),
    "manifolds.Hyperboloid.proj": ("x", "c"),
    "manifolds.Hyperboloid.proj_batch": ("x", "c"),
    "manifolds.Hyperboloid.ptransp": ("v", "x", "y", "c"),
    "manifolds.Hyperboloid.ptransp_0": ("v", "y", "c"),
    "manifolds.Hyperboloid.retraction": ("v", "x", "c"),
    "manifolds.Hyperboloid.scalar_mul": ("r", "x", "c"),
    "manifolds.Hyperboloid.sqdist": ("x", "y", "c"),
    "manifolds.Hyperboloid.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.Hyperboloid.tangent_norm": ("v", "x", "c"),
    "manifolds.Hyperboloid.tangent_proj": ("v", "x", "c"),
    "manifolds.Klein.__init__": ("dtype=<class 'jax.numpy.float32'>", "*c=1.0"),
    "manifolds.Klein.addition": ("x", "y", "c"),
    "manifolds.Klein.c": None,
    "manifolds.Klein.dist": ("x", "y", "c", "version_idx=0"),
    "manifolds.Klein.dist_0": ("x", "c", "version_idx=0"),
    "manifolds.Klein.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.Klein.einstein_midpoint": ("x_ND", "weights_N", "c"),
    "manifolds.Klein.expmap": ("v", "x", "c"),
    "manifolds.Klein.expmap_0": ("v", "c"),
    "manifolds.Klein.gyro_difference": ("x", "y", "c"),
    "manifolds.Klein.is_in_manifold": ("x", "c", "atol=None"),
    "manifolds.Klein.is_in_tangent_space": ("v", "x", "c", "atol=None"),
    "manifolds.Klein.logmap": ("y", "x", "c"),
    "manifolds.Klein.logmap_0": ("y", "c"),
    "manifolds.Klein.lorentz_factor": ("x", "c"),
    "manifolds.Klein.proj": ("x", "c"),
    "manifolds.Klein.proj_batch": ("x", "c"),
    "manifolds.Klein.ptransp": ("v", "x", "y", "c"),
    "manifolds.Klein.ptransp_0": ("v", "y", "c"),
    "manifolds.Klein.retraction": ("v", "x", "c"),
    "manifolds.Klein.scalar_mul": ("r", "x", "c"),
    "manifolds.Klein.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.Klein.tangent_norm": ("v", "x", "c"),
    "manifolds.Klein.tangent_proj": ("v", "x", "c"),
    "manifolds.Manifold.__init__": ("*args...", "**kwargs"),
    "manifolds.Manifold.addition": ("x", "y", "c"),
    "manifolds.Manifold.dist": ("x", "y", "c", "version_idx=Ellipsis"),
    "manifolds.Manifold.dist_0": ("x", "c", "version_idx=Ellipsis"),
    "manifolds.Manifold.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.Manifold.expmap": ("v", "x", "c"),
    "manifolds.Manifold.expmap_0": ("v", "c"),
    "manifolds.Manifold.is_in_manifold": ("x", "c", "atol=Ellipsis"),
    "manifolds.Manifold.is_in_tangent_space": ("v", "x", "c", "atol=Ellipsis"),
    "manifolds.Manifold.logmap": ("y", "x", "c"),
    "manifolds.Manifold.logmap_0": ("y", "c"),
    "manifolds.Manifold.proj": ("x", "c"),
    "manifolds.Manifold.ptransp": ("v", "x", "y", "c"),
    "manifolds.Manifold.ptransp_0": ("v", "y", "c"),
    "manifolds.Manifold.retraction": ("v", "x", "c"),
    "manifolds.Manifold.scalar_mul": ("r", "x", "c"),
    "manifolds.Manifold.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.Manifold.tangent_norm": ("v", "x", "c"),
    "manifolds.Manifold.tangent_proj": ("v", "x", "c"),
    "manifolds.Poincare.__init__": ("dtype=<class 'jax.numpy.float32'>", "*c=1.0"),
    "manifolds.Poincare.addition": ("x", "y", "c"),
    "manifolds.Poincare.apollonian_dist": ("x", "y", "c"),
    "manifolds.Poincare.beta_concat": ("points", "c"),
    "manifolds.Poincare.busemann": ("x", "v", "c"),
    "manifolds.Poincare.c": None,
    "manifolds.Poincare.compute_mlr_pp": ("x", "z", "r", "c", "min_enorm=1e-15"),
    "manifolds.Poincare.conformal_factor": ("x", "c"),
    "manifolds.Poincare.dist": ("x", "y", "c", "version_idx=0"),
    "manifolds.Poincare.dist_0": ("x", "c", "version_idx=0"),
    "manifolds.Poincare.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.Poincare.embed_spatial_0": ("v_spatial",),
    "manifolds.Poincare.expmap": ("v", "x", "c"),
    "manifolds.Poincare.expmap_0": ("v", "c"),
    "manifolds.Poincare.gyration": ("x", "y", "z", "c"),
    "manifolds.Poincare.is_in_manifold": ("x", "c", "atol=None"),
    "manifolds.Poincare.is_in_tangent_space": ("v", "x", "c", "atol=None"),
    "manifolds.Poincare.logmap": ("y", "x", "c"),
    "manifolds.Poincare.logmap_0": ("y", "c"),
    "manifolds.Poincare.proj": ("x", "c"),
    "manifolds.Poincare.proj_batch": ("x", "c"),
    "manifolds.Poincare.ptransp": ("v", "x", "y", "c"),
    "manifolds.Poincare.ptransp_0": ("v", "y", "c"),
    "manifolds.Poincare.retraction": ("v", "x", "c"),
    "manifolds.Poincare.scalar_mul": ("r", "x", "c"),
    "manifolds.Poincare.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.Poincare.tangent_norm": ("v", "x", "c"),
    "manifolds.Poincare.tangent_proj": ("v", "x", "c"),
    "manifolds.ProductManifold.__init__": ("*factors...", "*dtype=<class 'jax.numpy.float32'>"),
    "manifolds.ProductManifold.addition": ("x", "y", "c"),
    "manifolds.ProductManifold.combine": ("*parts...",),
    "manifolds.ProductManifold.component_dist": ("x", "y", "c"),
    "manifolds.ProductManifold.curvatures": None,
    "manifolds.ProductManifold.dims": None,
    "manifolds.ProductManifold.dist": ("x", "y", "c", "version_idx=0"),
    "manifolds.ProductManifold.dist_0": ("x", "c", "version_idx=0"),
    "manifolds.ProductManifold.dist_l1": ("x", "y", "c"),
    "manifolds.ProductManifold.dist_min": ("x", "y", "c"),
    "manifolds.ProductManifold.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.ProductManifold.expmap": ("v", "x", "c"),
    "manifolds.ProductManifold.expmap_0": ("v", "c"),
    "manifolds.ProductManifold.factors": None,
    "manifolds.ProductManifold.from_signature": ("*specs...", "*dtype=<class 'jax.numpy.float32'>"),
    "manifolds.ProductManifold.is_in_manifold": ("x", "c", "atol=None"),
    "manifolds.ProductManifold.is_in_tangent_space": ("v", "x", "c", "atol=None"),
    "manifolds.ProductManifold.logmap": ("y", "x", "c"),
    "manifolds.ProductManifold.logmap_0": ("y", "c"),
    "manifolds.ProductManifold.n_factors": None,
    "manifolds.ProductManifold.origin": ("c",),
    "manifolds.ProductManifold.proj": ("x", "c"),
    "manifolds.ProductManifold.ptransp": ("v", "x", "y", "c"),
    "manifolds.ProductManifold.ptransp_0": ("v", "y", "c"),
    "manifolds.ProductManifold.retraction": ("v", "x", "c"),
    "manifolds.ProductManifold.scalar_mul": ("r", "x", "c"),
    "manifolds.ProductManifold.split": ("x",),
    "manifolds.ProductManifold.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.ProductManifold.tangent_norm": ("v", "x", "c"),
    "manifolds.ProductManifold.tangent_proj": ("v", "x", "c"),
    "manifolds.ProductManifold.total_dim": None,
    "manifolds.ProperVelocity.__init__": ("dtype=<class 'jax.numpy.float32'>", "*c=1.0"),
    "manifolds.ProperVelocity.addition": ("x", "y", "c"),
    "manifolds.ProperVelocity.beta": ("x", "c"),
    "manifolds.ProperVelocity.c": None,
    "manifolds.ProperVelocity.compute_mlr": ("x", "z", "r", "c", "min_enorm=1e-15"),
    "manifolds.ProperVelocity.create_origin": ("c", "dim"),
    "manifolds.ProperVelocity.dist": ("x", "y", "c", "version_idx=0"),
    "manifolds.ProperVelocity.dist_0": ("x", "c", "version_idx=0"),
    "manifolds.ProperVelocity.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.ProperVelocity.embed_spatial_0": ("v_spatial",),
    "manifolds.ProperVelocity.expmap": ("v", "x", "c"),
    "manifolds.ProperVelocity.expmap_0": ("v", "c"),
    "manifolds.ProperVelocity.gyro_difference": ("x", "y", "c"),
    "manifolds.ProperVelocity.is_in_manifold": ("x", "c", "atol=None"),
    "manifolds.ProperVelocity.is_in_tangent_space": ("v", "x", "c", "atol=None"),
    "manifolds.ProperVelocity.logmap": ("y", "x", "c"),
    "manifolds.ProperVelocity.logmap_0": ("y", "c"),
    "manifolds.ProperVelocity.proj": ("x", "c"),
    "manifolds.ProperVelocity.ptransp": ("v", "x", "y", "c"),
    "manifolds.ProperVelocity.ptransp_0": ("v", "y", "c"),
    "manifolds.ProperVelocity.retraction": ("v", "x", "c"),
    "manifolds.ProperVelocity.scalar_mul": ("r", "x", "c"),
    "manifolds.ProperVelocity.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.ProperVelocity.tangent_norm": ("v", "x", "c"),
    "manifolds.ProperVelocity.tangent_proj": ("v", "x", "c"),
    "manifolds.Stereographic.__init__": ("dtype=<class 'jax.numpy.float32'>", "*c=1.0"),
    "manifolds.Stereographic.addition": ("x", "y", "c"),
    "manifolds.Stereographic.antipode": ("x", "c"),
    "manifolds.Stereographic.c": None,
    "manifolds.Stereographic.conformal_factor": ("x", "c"),
    "manifolds.Stereographic.dist": ("x", "y", "c", "version_idx=0"),
    "manifolds.Stereographic.dist_0": ("x", "c", "version_idx=0"),
    "manifolds.Stereographic.egrad2rgrad": ("grad", "x", "c"),
    "manifolds.Stereographic.expmap": ("v", "x", "c"),
    "manifolds.Stereographic.expmap_0": ("v", "c"),
    "manifolds.Stereographic.geodesic": ("t", "x", "y", "c"),
    "manifolds.Stereographic.geodesic_unit": ("t", "x", "u", "c"),
    "manifolds.Stereographic.gyration": ("x", "y", "z", "c"),
    "manifolds.Stereographic.is_in_manifold": ("x", "c", "atol=None"),
    "manifolds.Stereographic.is_in_tangent_space": ("v", "x", "c", "atol=None"),
    "manifolds.Stereographic.logmap": ("y", "x", "c"),
    "manifolds.Stereographic.logmap_0": ("y", "c"),
    "manifolds.Stereographic.proj": ("x", "c"),
    "manifolds.Stereographic.ptransp": ("v", "x", "y", "c"),
    "manifolds.Stereographic.ptransp_0": ("v", "y", "c"),
    "manifolds.Stereographic.retraction": ("v", "x", "c"),
    "manifolds.Stereographic.scalar_mul": ("r", "x", "c"),
    "manifolds.Stereographic.tangent_inner": ("u", "v", "x", "c"),
    "manifolds.Stereographic.tangent_norm": ("v", "x", "c"),
    "manifolds.Stereographic.tangent_proj": ("v", "x", "c"),
    "manifolds.isometry_mappings.halfspace_to_hyperboloid": ("x", "c"),
    "manifolds.isometry_mappings.halfspace_to_klein": ("x", "c"),
    "manifolds.isometry_mappings.halfspace_to_poincare": ("x", "c"),
    "manifolds.isometry_mappings.halfspace_to_pv": ("x", "c"),
    "manifolds.isometry_mappings.hyperboloid_to_halfspace": ("x", "c"),
    "manifolds.isometry_mappings.hyperboloid_to_klein": ("x", "c"),
    "manifolds.isometry_mappings.hyperboloid_to_poincare": ("x", "c"),
    "manifolds.isometry_mappings.hyperboloid_to_pv": ("x", "c"),
    "manifolds.isometry_mappings.klein_to_halfspace": ("k", "c"),
    "manifolds.isometry_mappings.klein_to_hyperboloid": ("k", "c"),
    "manifolds.isometry_mappings.klein_to_poincare": ("k", "c"),
    "manifolds.isometry_mappings.klein_to_pv": ("k", "c"),
    "manifolds.isometry_mappings.poincare_to_halfspace": ("p", "c"),
    "manifolds.isometry_mappings.poincare_to_hyperboloid": ("y", "c"),
    "manifolds.isometry_mappings.poincare_to_klein": ("p", "c"),
    "manifolds.isometry_mappings.poincare_to_pv": ("y", "c"),
    "manifolds.isometry_mappings.pv_to_halfspace": ("u", "c"),
    "manifolds.isometry_mappings.pv_to_hyperboloid": ("x", "c"),
    "manifolds.isometry_mappings.pv_to_klein": ("x", "c"),
    "manifolds.isometry_mappings.pv_to_poincare": ("x", "c"),
    "nn_layers.FGGConv2D.__init__": (
        "manifold_module",
        "in_channels",
        "out_channels",
        "kernel_size",
        "*rngs",
        "*stride=1",
        "*padding='SAME'",
        "*pad_mode='origin'",
        "*activation=None",
        "*reset_params='fan_out'",
        "*use_weight_norm=False",
        "*init_kernel_scale=None",
        "*init_bias=0.0",
        "*gain=1.0",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.FGGConv2D.__call__": ("x", "c=1.0"),
    "nn_layers.FGGLinear.__init__": (
        "in_features",
        "out_features",
        "*rngs",
        "*activation=None",
        "*reset_params='fan_out'",
        "*use_weight_norm=False",
        "*init_kernel_scale=None",
        "*init_bias=0.0",
        "*gain=1.0",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.FGGLinear.__call__": ("x_BAi", "c=1.0"),
    "nn_layers.FGGLorentzMLR.__init__": (
        "in_features",
        "num_classes",
        "*rngs",
        "*reset_params='mlr'",
        "*init_bias=0.5",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.FGGLorentzMLR.__call__": ("x_BAi", "c=1.0"),
    "nn_layers.FGGMeanOnlyBatchNorm.__init__": (
        "num_features",
        "*use_running_average=False",
        "*momentum=0.99",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.FGGMeanOnlyBatchNorm.__call__": (
        "x",
        "c_in=1.0",
        "c_out=None",
        "use_running_average=None",
        "update_running_mean=True",
    ),
    "nn_layers.FGGMeanOnlyBatchNorm.set_view": ("use_running_average=None",),
    "nn_layers.HRCBatchNorm.__init__": (
        "num_features",
        "*rngs",
        "*momentum=0.99",
        "*epsilon=1e-05",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HRCBatchNorm.__call__": ("x", "c_in=1.0", "c_out=None", "use_running_average=None"),
    "nn_layers.HRCDropout.__init__": ("rate", "*rngs", "*deterministic=False", "*eps=1e-07"),
    "nn_layers.HRCDropout.__call__": ("x", "c_in=1.0", "c_out=None", "deterministic=None"),
    "nn_layers.HRCLayerNorm.__init__": (
        "num_features",
        "*rngs",
        "*epsilon=1e-05",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HRCLayerNorm.__call__": ("x", "c_in=1.0", "c_out=None"),
    "nn_layers.HRCRMSNorm.__init__": (
        "num_features",
        "*rngs",
        "*epsilon=1e-06",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HRCRMSNorm.__call__": ("x", "c_in=1.0", "c_out=None", "space_only=False"),
    "nn_layers.HTCLinear.__init__": (
        "in_features",
        "out_features",
        "*rngs",
        "*use_bias=True",
        "*init_bound=None",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HTCLinear.__call__": ("x", "c_in=1.0", "c_out=None", "return_space=False"),
    "nn_layers.HypConv2DHyperboloid.__init__": (
        "manifold_module",
        "in_channels",
        "out_channels",
        "kernel_size",
        "*rngs",
        "*stride=1",
        "*padding='SAME'",
        "*input_space='manifold'",
        "*reset_params='fan_in'",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*pad_mode='edge'",
    ),
    "nn_layers.HypConv2DHyperboloid.__call__": ("x", "c=1.0"),
    "nn_layers.HypConv2DHyperboloidFHNN.__init__": (
        "manifold_module",
        "in_channels",
        "out_channels",
        "kernel_size",
        "*rngs",
        "*stride=1",
        "*padding='SAME'",
        "*input_space='manifold'",
        "*init_scale=2.3",
        "*eps=1e-05",
        "*activation=None",
        "*dropout_rate=None",
        "*deterministic=True",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*pad_mode='edge'",
    ),
    "nn_layers.HypConv2DHyperboloidFHNN.__call__": ("x", "c=1.0", "deterministic=None"),
    "nn_layers.HypConv2DHyperboloidILNN.__init__": (
        "manifold_module",
        "in_channels",
        "out_channels",
        "kernel_size",
        "*rngs",
        "*stride=1",
        "*padding='SAME'",
        "*pad_mode='origin'",
        "*input_space='manifold'",
        "*v_max=10.0",
        "*use_gyro_bias=False",
        "*kernel_init_std=None",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypConv2DHyperboloidILNN.__call__": ("x", "c=1.0"),
    "nn_layers.HypConv2DPV.__init__": (
        "manifold_module",
        "in_channels",
        "out_channels",
        "kernel_size",
        "*rngs",
        "*stride=1",
        "*padding='SAME'",
        "*input_space='manifold'",
        "*inner_activation=None",
        "*kernel_init_std=None",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypConv2DPV.__call__": ("x", "c=1.0"),
    "nn_layers.HypConv2DPoincare.__init__": (
        "manifold_module",
        "in_channels",
        "out_channels",
        "kernel_size",
        "*rngs",
        "*stride=1",
        "*padding='SAME'",
        "*input_space='tangent'",
        "*id_init=True",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypConv2DPoincare.__call__": ("x", "c=1.0"),
    "nn_layers.HypLinearHyperboloidBusemann.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*activation=None",
        "*v_max=10.0",
        "*use_gyro_bias=False",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearHyperboloidBusemann.__call__": ("x", "c=1.0"),
    "nn_layers.HypLinearHyperboloidFHCNN.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*init_scale=2.3",
        "*learnable_scale=False",
        "*eps=1e-05",
        "*activation=None",
        "*normalize=False",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearHyperboloidFHCNN.__call__": ("x", "c=1.0"),
    "nn_layers.HypLinearHyperboloidFHNN.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*init_scale=2.3",
        "*eps=1e-05",
        "*activation=None",
        "*dropout_rate=None",
        "*deterministic=True",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearHyperboloidFHNN.__call__": ("x", "c=1.0", "deterministic=None"),
    "nn_layers.HypLinearHyperboloidPLFC.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*v_max=10.0",
        "*use_gyro_bias=False",
        "*kernel_init_std=0.02",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearHyperboloidPLFC.__call__": ("x", "c=1.0"),
    "nn_layers.HypLinearPV.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*inner_activation=None",
        "*kernel_init_std=None",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearPV.__call__": ("x", "c=1.0"),
    "nn_layers.HypLinearPoincare.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*curvature=1.0",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearPoincare.__call__": ("x", "c=1.0"),
    "nn_layers.HypLinearPoincareBusemann.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*activation=None",
        "*v_max=10.0",
        "*use_gyro_bias=False",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearPoincareBusemann.__call__": ("x", "c=1.0"),
    "nn_layers.HypLinearPoincarePP.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypLinearPoincarePP.__call__": ("x", "c=1.0"),
    "nn_layers.HypRegressionHyperboloid.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypRegressionHyperboloid.__call__": ("x", "c=1.0"),
    "nn_layers.HypRegressionHyperboloidBusemann.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypRegressionHyperboloidBusemann.__call__": ("x", "c=1.0"),
    "nn_layers.HypRegressionPV.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypRegressionPV.__call__": ("x", "c=1.0"),
    "nn_layers.HypRegressionPoincare.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*curvature=1.0",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypRegressionPoincare.__call__": ("x", "c=1.0"),
    "nn_layers.HypRegressionPoincareBusemann.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypRegressionPoincareBusemann.__call__": ("x", "c=1.0"),
    "nn_layers.HypRegressionPoincarePP.__init__": (
        "manifold_module",
        "in_dim",
        "out_dim",
        "*rngs",
        "*input_space='manifold'",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypRegressionPoincarePP.__call__": ("x", "c=1.0"),
    "nn_layers.HypVQEmbeddingPoincare.__init__": (
        "manifold_module",
        "num_codes",
        "code_dim",
        "*rngs",
        "*init_scale=0.001",
        "*commitment_weight=0.5",
        "*squared_commitment=False",
        "*ema_decay=0.99",
        "*dead_code_threshold=1.0",
        "*dead_code_revival=False",
        "*out_dtype=<class 'jax.numpy.float32'>",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypVQEmbeddingPoincare.__call__": ("x_NC", "c=1.0"),
    "nn_layers.HypVQEmbeddingPoincare.ema_update": ("z_NC", "indices_N", "c=1.0", "*reset_key=None"),
    "nn_layers.HypVQMLRPoincare.__init__": (
        "manifold_module",
        "num_codes",
        "code_dim",
        "*rngs",
        "*out_dtype=<class 'jax.numpy.float32'>",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypVQMLRPoincare.__call__": ("x_NC", "c=1.0", "*rngs=None"),
    "nn_layers.HypVQMLRPoincare.set_view": ("deterministic=None",),
    "nn_layers.HyperPPFeatureScaling.__init__": (
        "dim",
        "*alpha=None",
        "*activation=<PjitFunction of <function tanh>>",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*rngs",
    ),
    "nn_layers.HyperPPFeatureScaling.__call__": ("x_BD", "c=1.0"),
    "nn_layers.HyperbolicFullAttention.__init__": (
        "in_features",
        "out_features",
        "*num_heads=1",
        "*init_bound=None",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*score_dtype=None",
        "*centroid_form='gemm'",
        "*init_tau=None",
        "*rngs",
    ),
    "nn_layers.HyperbolicFullAttention.__call__": ("x", "c_in=1.0", "c_attn=None", "c_out=None", "causal=False"),
    "nn_layers.HyperbolicLinearAttention.__init__": (
        "in_features",
        "out_features",
        "*num_heads=1",
        "*power=2.0",
        "*init_bound=None",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*rngs",
    ),
    "nn_layers.HyperbolicLinearAttention.__call__": ("x", "c_in=1.0", "c_attn=None", "c_out=None", "causal=False"),
    "nn_layers.HyperbolicRoPE.__init__": ("dim", "max_seq_len=2048", "base=10000.0", "eps=1e-07"),
    "nn_layers.HyperbolicRoPE.__call__": ("z", "positions", "c=1.0"),
    "nn_layers.HyperbolicSoftmaxAttention.__init__": (
        "in_features",
        "out_features",
        "*num_heads=1",
        "*init_bound=None",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*rngs",
    ),
    "nn_layers.HyperbolicSoftmaxAttention.__call__": ("x", "c_in=1.0", "c_attn=None", "c_out=None", "causal=False"),
    "nn_layers.HyperboloidGyroBatchNorm.__init__": (
        "manifold_module",
        "num_features",
        "*use_running_average=False",
        "*momentum=0.9",
        "*eps=1e-06",
        "*min_var=0.01",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HyperboloidGyroBatchNorm.__call__": ("x", "c=1.0", "use_running_average=None"),
    "nn_layers.HyperboloidGyroBatchNorm.set_view": ("use_running_average=None",),
    "nn_layers.HyperboloidGyroRMSNorm.__init__": (
        "manifold_module",
        "num_features",
        "*use_bias=False",
        "*eps=1e-06",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HyperboloidGyroRMSNorm.__call__": ("x", "c=1.0"),
    "nn_layers.HypformerPositionalEncoding.__init__": (
        "in_features",
        "out_features",
        "*rngs",
        "*epsilon=1.0",
        "*init_bound=None",
        "*eps=1e-07",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.HypformerPositionalEncoding.__call__": ("x", "c=1.0"),
    "nn_layers.LorentzConv2D.__init__": (
        "manifold_module",
        "in_channels",
        "out_channels",
        "kernel_size",
        "*rngs",
        "*stride=1",
        "*padding='SAME'",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.LorentzConv2D.__call__": ("x", "c=1.0"),
    "nn_layers.LorentzEmbedding.__init__": (
        "num_embeddings",
        "features",
        "*rngs",
        "*c=1.0",
        "*parameterization='manifold'",
        "*init_radius=1.0",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.LorentzEmbedding.__call__": ("ids", "c_out=None"),
    "nn_layers.LorentzMLA.__init__": (
        "dim",
        "num_heads",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "*rngs",
        "*rope_base=10000.0",
        "*rms_epsilon=1e-08",
        "*init_tau=None",
        "*init_bound=None",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*eps=1e-07",
        "*centroid_form='gemm'",
        "*score_precision=Precision.HIGHEST",
        "*score_dtype=None",
    ),
    "nn_layers.LorentzMLA.__call__": (
        "x_BSA",
        "c=1.0",
        "*positions=None",
        "*causal=True",
        "*segment_ids=None",
        "*attention_mask=None",
    ),
    "nn_layers.LorentzMoE.__init__": (
        "dim",
        "inter_dim",
        "num_routed",
        "num_shared",
        "top_k",
        "*rngs",
        "*route_scale=1.0",
        "*score_func='softmax'",
        "*expert_curvatures=None",
        "*learnable_curvature=True",
        "*curvature_parameterization='log'",
        "*c_min=AUTO",
        "*c_max=AUTO",
        "*init_bound=None",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*eps=1e-07",
    ),
    "nn_layers.LorentzMoE.__call__": ("x", "c=1.0"),
    "nn_layers.LorentzMoE.routed_curvatures": ("dtype=None",),
    "nn_layers.LorentzMoE.update_bias": ("mask", "speed"),
    "nn_layers.LorentzMoEGate.__init__": (
        "dim",
        "num_experts",
        "top_k",
        "*rngs",
        "*score_func='softmax'",
        "*route_scale=1.0",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.LorentzMoEGate.__call__": ("x_NA",),
    "nn_layers.LorentzMoEGate.update_bias": ("mask", "speed"),
    "nn_layers.LorentzResidual.__init__": (
        "*init_w_y=1.0",
        "*learnable_weight=True",
        "*scale=False",
        "*init_gamma=2.0",
        "*learnable_scale=False",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*eps=1e-07",
        "*scale_parameterization='softplus'",
    ),
    "nn_layers.LorentzResidual.__call__": ("x", "y", "c=1.0", "weight=None"),
    "nn_layers.LorentzSwiGLU.__init__": (
        "dim",
        "inter_dim",
        "*rngs",
        "*init_bound=None",
        "*param_dtype=<class 'jax.numpy.float32'>",
        "*eps=1e-07",
    ),
    "nn_layers.LorentzSwiGLU.__call__": ("x_NA", "c_expert", "c=1.0"),
    "nn_layers.MoERoutingStats.__init__": ("affinity", "mask"),
    "nn_layers.PoincareBatchNorm2D.__init__": (
        "manifold_module",
        "num_features",
        "*use_running_average=False",
        "*momentum=0.9",
        "*eps=1e-06",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.PoincareBatchNorm2D.__call__": ("x_BHWC", "c=1.0", "use_running_average=None"),
    "nn_layers.PoincareBatchNorm2D.set_view": ("use_running_average=None",),
    "nn_layers.PoincareGyroRMSNorm.__init__": (
        "manifold_module",
        "num_features",
        "*use_bias=False",
        "*eps=1e-06",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.PoincareGyroRMSNorm.__call__": ("x", "c=1.0"),
    "nn_layers.PoincareVQOutput.__init__": ("quantized", "indices", "loss", "perplexity", "z"),
    "nn_layers.ProperVelocityGyroBatchNorm.__init__": (
        "manifold_module",
        "num_features",
        "*use_running_average=False",
        "*momentum=0.9",
        "*eps=1e-06",
        "*min_var=0.01",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.ProperVelocityGyroBatchNorm.__call__": ("x", "c=1.0", "use_running_average=None"),
    "nn_layers.ProperVelocityGyroBatchNorm.set_view": ("use_running_average=None",),
    "nn_layers.ProperVelocityGyroRMSNorm.__init__": (
        "manifold_module",
        "num_features",
        "*use_bias=False",
        "*eps=1e-06",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.ProperVelocityGyroRMSNorm.__call__": ("x", "c=1.0"),
    "nn_layers.build_spacelike_V": ("U_IO", "b_O", "c", "eps=1e-07"),
    "nn_layers.busemann_fc_poincare_output": ("u_BO", "c", "v_max"),
    "nn_layers.extract_patches": ("x", "kernel_size", "stride", "padding", "pad_mode='edge'", "c=None"),
    "nn_layers.focus_transform": ("x_D", "temperature", "power", "eps=1e-07"),
    "nn_layers.frechet_variance": ("x_NC", "mean_C", "manifold", "c"),
    "nn_layers.hcat_ambient_dim": ("in_channels", "kernel_size"),
    "nn_layers.hope": ("z", "positions", "c=1.0", "base=10000.0", "eps=1e-07"),
    "nn_layers.hope_rotate_space": ("x_space", "positions", "base=10000.0"),
    "nn_layers.hrc": ("x", "f_r", "c_in", "c_out", "eps=1e-07"),
    "nn_layers.hrc_gelu": ("x", "c_in", "c_out", "eps=1e-07"),
    "nn_layers.hrc_leaky_relu": ("x", "c_in", "c_out", "negative_slope=0.01", "eps=1e-07"),
    "nn_layers.hrc_relu": ("x", "c_in", "c_out", "eps=1e-07"),
    "nn_layers.hrc_swish": ("x", "c_in", "c_out", "eps=1e-07"),
    "nn_layers.hrc_tanh": ("x", "c_in", "c_out", "eps=1e-07"),
    "nn_layers.htc": ("x", "f_t", "c_in", "c_out", "eps=1e-07", "*return_space=False"),
    "nn_layers.hyp_avg_pool2d": ("x", "c", "eps=1e-07"),
    "nn_layers.hyp_flatten2d": ("x", "manifold_module", "c"),
    "nn_layers.hyp_gelu": ("x", "c"),
    "nn_layers.hyp_leaky_relu": ("x", "c", "negative_slope=0.01"),
    "nn_layers.hyp_relu": ("x", "c"),
    "nn_layers.hyp_swish": ("x", "c"),
    "nn_layers.hyp_tanh": ("x", "c"),
    "nn_layers.lorentz_embedding_init": (
        "key",
        "num_embeddings",
        "features",
        "c",
        "*radius=1.0",
        "*dtype=<class 'jax.numpy.float32'>",
    ),
    "nn_layers.lorentz_midpoint": ("points", "weights", "c", "eps=1e-07", "form='variance'"),
    "nn_layers.lorentz_residual": ("x", "y", "w_y", "c", "eps=1e-07"),
    "nn_layers.lorentz_scale": ("m", "gamma", "c", "eps=1e-07"),
    "nn_layers.moe_sequence_balance_loss": ("stats", "alpha"),
    "nn_layers.poincare_leaky_relu": ("x", "c", "negative_slope=0.01", "manifold_module=None"),
    "nn_layers.poincare_midpoint": ("x_NC", "manifold", "c", "eps=1e-06"),
    "nn_layers.poincare_relu": ("x", "c", "manifold_module=None"),
    "nn_layers.poincare_tanh": ("x", "c", "manifold_module=None"),
    "nn_layers.poincare_weighted_midpoint": ("points_MC", "weights_NM", "manifold", "c", "eps=1e-06", "form='variance'"),
    "nn_layers.sinh_lift_to_hyperboloid": ("spatial_BO", "c", "v_max", "eps=1e-07"),
    "nn_layers.spatial_to_hyperboloid": ("spatial", "c_in", "c_out", "eps=1e-07"),
    "optim.ManifoldParam.__init__": ("value", "*manifold", "*curvature", "**metadata"),
    "optim.RAdamState.__init__": ("m1", "m2", "count"),
    "optim.RSGDState.__init__": ("momentum", "count"),
    "optim.get_manifold_info": ("param",),
    "optim.has_manifold_params": ("params_pytree",),
    "optim.mark_manifold_param": ("param", "manifold", "curvature"),
    "optim.riemannian_adam": ("learning_rate", "beta1=0.9", "beta2=0.999", "eps=1e-08", "use_expmap=True"),
    "optim.riemannian_sgd": ("learning_rate", "momentum=0.0", "use_expmap=True"),
    "utils.LearnableCurvature.__init__": (
        "init_c=1.0",
        "*parameterization='log'",
        "*c_min=AUTO",
        "*c_max=AUTO",
        "*param_dtype=<class 'jax.numpy.float32'>",
    ),
    "utils.LearnableCurvature.__call__": (),
    "utils.LearnableCurvature.eval_from_raw": ("raw",),
    "utils.acosh": ("x",),
    "utils.asinh": ("x",),
    "utils.atanh": ("x",),
    "utils.capped_exp": ("x",),
    "utils.compute_hyperbolic_delta": ("distmat", "version='average'"),
    "utils.compute_pairwise_distances": ("points", "manifold_module", "c", "version_idx=0"),
    "utils.cosh": ("x",),
    "utils.get_delta": (
        "points",
        "manifold_module",
        "c",
        "version_idx=0",
        "sample_size=1500",
        "version='average'",
        "key=None",
    ),
    "utils.safe_hypot": ("p", "q"),
    "utils.safe_hypot_norm": ("v", "q"),
    "utils.safe_norm": ("v",),
    "utils.safe_normalize": ("v",),
    "utils.safe_sqrt": ("x",),
    "utils.sinh": ("x",),
    "utils.smooth_clamp": ("x", "min_value", "max_value", "smoothing_factor=50.0"),
    "utils.smooth_clamp_max": ("x", "max_value", "smoothing_factor=50.0"),
    "utils.smooth_clamp_min": ("x", "min_value", "smoothing_factor=50.0"),
    "utils.tanh": ("x",),
}

# 1.7.0 static methods (called without an instance).
OLD_STATICMETHODS = frozenset([])
# --- generated table end
_GONE = object()
_NO_DEFAULT = object()


class _Arg:
    """A stand-in argument that remembers the 1.7 parameter it was passed for."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"<1.7 {self.name}>"


def _parse(p: str) -> tuple[str, str, object]:
    """One table entry -> (kind, name, default repr or _NO_DEFAULT)."""
    if p.startswith("**"):
        return "VAR_KEYWORD", p[2:], _NO_DEFAULT
    if p.endswith("..."):
        return "VAR_POSITIONAL", p[1:-3], _NO_DEFAULT
    kind = "KEYWORD_ONLY" if p.startswith("*") else "POSITIONAL_OR_KEYWORD"
    name, sep, default = p.lstrip("*").partition("=")
    return kind, name, default if sep else _NO_DEFAULT


def _resolve_export(key: str):
    package, name = key.split(".", 1)
    return getattr(importlib.import_module(NEW_PACKAGE[package]), name, _GONE)


def _split_member(key: str) -> tuple[str, str]:
    """``'manifolds.Poincare.dist'`` -> (``'manifolds.Poincare'``, ``'dist'``)."""
    package, rest = key.split(".", 1)
    export, member = rest.rsplit(".", 1)
    return f"{package}.{export}", member


def _new_signature(owner, member: str):
    """The 2.0 signature to bind a 1.7 call against, and whether it takes a leading instance.

    Returns ``(_GONE, False)`` if the member is gone, ``("property", False)`` for a property.
    """
    if inspect.ismodule(owner):
        fn = getattr(owner, member, _GONE)
        return (_GONE, False) if fn is _GONE else (inspect.signature(fn), False)
    if member == "__init__":
        if hasattr(owner, "_fields"):  # NamedTuple: the constructor is __new__
            return inspect.signature(owner), False
        return inspect.signature(owner.__init__), True
    try:
        raw = inspect.getattr_static(owner, member)
    except AttributeError:
        return _GONE, False
    if isinstance(raw, property):
        return "property", False
    if isinstance(raw, staticmethod):
        return inspect.signature(raw.__func__), False
    if isinstance(raw, classmethod):
        return inspect.signature(getattr(owner, member)), False
    return inspect.signature(raw), True


def _old_call(params: tuple[str, ...], *, all_positional: bool = False):
    """The 1.7 call: required arguments (or every positional-or-keyword one) and required keywords."""
    args, kwargs = [], {}
    for kind, name, default in map(_parse, params):
        if kind == "KEYWORD_ONLY" and default is _NO_DEFAULT:
            kwargs[name] = _Arg(name)
        elif kind == "POSITIONAL_OR_KEYWORD" and (all_positional or default is _NO_DEFAULT):
            args.append(_Arg(name))
    return args, kwargs


def _bind(sig, takes_self: bool, args, kwargs):
    """Bind like a call; return the BoundArguments or the TypeError."""
    lead = [_Arg("self")] if takes_self else []
    try:
        return sig.bind(*lead, *args, **kwargs)
    except TypeError as exc:
        return exc


def _misplaced(key: str, bound) -> list[str]:
    """1.7 arguments that a 2.0 call puts into a parameter of another name (renames in place allowed)."""
    renamed = RENAMED_IN_PLACE.get(key, {})
    out = []
    for name, value in bound.arguments.items():
        if isinstance(value, dict):
            values = tuple(value.values())
        elif isinstance(value, tuple):
            values = value
        else:
            values = (value,)
        for v in values:
            if isinstance(v, _Arg) and v.name not in ("self", name) and renamed.get(v.name) != name:
                out.append(f"1.7 {v.name} -> 2.0 {name}")
    return out


def _check_old_calls(key: str, sig, takes_self: bool, params: tuple[str, ...]) -> None:
    """A 1.7 call that binds keeps every argument in its parameter; a dropped 1.7 keyword raises."""
    for all_positional in (False, True):
        args, kwargs = _old_call(params, all_positional=all_positional)
        bound = _bind(sig, takes_self, args, kwargs)
        if not isinstance(bound, TypeError):
            assert not _misplaced(key, bound), f"{key}: {_misplaced(key, bound)}"
    for kind, name, _ in map(_parse, params):
        if kind.startswith("VAR_") or name in sig.parameters:
            continue
        args, kwargs = _old_call(params)
        bound = _bind(sig, takes_self, args, {**kwargs, name: _Arg(name)})
        assert isinstance(bound, TypeError), f"{key}: the dropped 1.7 argument {name!r} passes silently"


def _unchanged(params: tuple[str, ...], sig, takes_self: bool) -> bool:
    """Same parameters as in 1.7: names, kinds, which have a default, and every literal default."""
    new = list(sig.parameters.values())[1 if takes_self else 0 :]
    old = [_parse(p) for p in params]
    if [(p.kind.name, p.name) for p in new] != [(k, n) for k, n, _ in old]:
        return False
    for p, (_, _, default) in zip(new, old, strict=True):
        if (p.default is p.empty) != (default is _NO_DEFAULT):
            return False
        if default is not _NO_DEFAULT:
            try:
                ast.literal_eval(default)
            except (ValueError, SyntaxError):
                continue  # a class or function default: its repr is not stable across versions
            if repr(p.default) != default:
                return False
    return True


def _call_key(export_key: str) -> str | None:
    kind = OLD_EXPORTS[export_key]
    if kind == "function":
        return export_key
    if kind == "class" and f"{export_key}.__init__" in OLD_CALLABLES:
        return f"{export_key}.__init__"
    return None


def _classify_export(key: str):
    """``(status, call)`` for one 1.7 export; status is gone, not_a_call, raises, unchanged or binds.

    ``call`` is ``(object, signature, takes_self, 1.7 parameters, args, kwargs)`` for a callable.
    """
    obj = _resolve_export(key)
    if obj is _GONE:
        return "gone", None
    call_key = _call_key(key)
    if call_key is None:  # a module, a type alias, a sentinel value, a class without a 1.7 constructor record
        return "not_a_call", None
    params = OLD_CALLABLES[call_key]
    if call_key.endswith(".__init__"):
        sig, takes_self = _new_signature(obj, "__init__")
    else:
        sig, takes_self = inspect.signature(obj), False
    args, kwargs = _old_call(params)
    call = (obj, sig, takes_self, params, args, kwargs)
    if isinstance(_bind(sig, takes_self, args, kwargs), TypeError):
        return "raises", call
    if _unchanged(params, sig, takes_self):
        return "unchanged", call
    return "binds", call


def test_old_package_path_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("hyperbolix.nn_layers")


@pytest.mark.parametrize("module", ["hyperbolix.optim.riemannian_adam", "hyperbolix.optim.riemannian_sgd"])
def test_old_optimizer_module_path_is_gone(module):
    """The submodules are private now (``_riemannian_adam``): their old paths shared a name with the exported functions."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


@pytest.mark.parametrize("key", sorted(OLD_EXPORTS))
def test_old_export_is_gone_or_raises_or_keeps_its_meaning(key):
    status, call = _classify_export(key)
    if key in STILL_RUNS:
        assert status in ("binds", "not_a_call"), f"{key} is listed in STILL_RUNS but is {status}: remove it"
    if status == "not_a_call":
        assert OLD_EXPORTS[key] == "module" or key in STILL_RUNS, f"{key} still exists and is not a call: list it"
    if call is None:
        return
    obj, sig, takes_self, params, args, kwargs = call
    if status == "raises":
        with pytest.raises(TypeError):
            obj(*args, **kwargs)
    if status == "binds":
        assert key in STILL_RUNS, f"{key}: the signature changed, but the 1.7 call {args}, {kwargs} still binds"
    _check_old_calls(key, sig, takes_self, params)


@pytest.mark.parametrize("key", sorted(k for k in OLD_CALLABLES if k not in {_call_key(e) for e in OLD_EXPORTS}))
def test_old_member_call_keeps_its_meaning_or_raises(key):
    export_key, member = _split_member(key)
    owner = _resolve_export(export_key)
    if owner is _GONE:
        return  # the export test covers it
    sig, takes_self = _new_signature(owner, member)
    params = OLD_CALLABLES[key]
    if params is None:  # a 1.7 property
        assert sig in (_GONE, "property"), f"{key} was a property and is now a {sig}"
        return
    if sig is _GONE:
        return
    assert sig != "property", f"{key} was a method and is now a property"
    _check_old_calls(key, sig, takes_self, params)


def test_tables_name_only_old_callables():
    assert set(STILL_RUNS) <= set(OLD_EXPORTS)
    assert set(RENAMED_IN_PLACE) <= set(OLD_CALLABLES)
