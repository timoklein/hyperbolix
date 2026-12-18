"""Mixture of curvature experts (MiCE), the feed-forward block of HELM (He et al. 2025).

Each routed expert of this DeepSeek-style mixture works on its own hyperboloid sheet with its own
curvature. HELM's curvature ``K < 0`` is ``-c`` here, and the HELM code's manifold parameter
``k`` (``<x, x>_L = -k``) is ``1/c``.

Dimension key
-------------
B : batch size (sequences)
S : sequence length (tokens per sequence)
N : tokens, flattened over all leading axes
A : model ambient dimension (``dim``)
O : model spatial dimension (``dim - 1``)
I : expert hidden spatial dimension (``inter_dim``)
H : expert hidden ambient dimension (``inter_dim + 1``)
E : routed experts
R : shared experts
M : merged expert outputs per token (``E + R``)
K : experts selected per token (``top_k``)
L : leading axes of the input, ``x.shape[:-1]`` (any number, flattened into ``N``)

References
----------
He et al., "HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts", 2025
(arXiv:2505.24722).
DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024 (arXiv:2412.19437), Sec. 2.1.2.
Wang et al., "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts", 2024
(arXiv:2408.15664).
"""

import math
import operator
from collections.abc import Sequence
from typing import Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Int

from hyperbolix.manifolds.protocol import ScalarCurvature
from hyperbolix.utils.curvature import AUTO, Auto, LearnableCurvature, Parameterization

from ._helpers import init_dtype
from .hyperboloid_core import hyperboloid_midpoint, spatial_to_hyperboloid
from .hyperboloid_linear import HyperboloidHTCLinear

ScoreFunc = Literal["softmax", "sigmoid"]


def _helm_xavier_bound(in_features: int, out_features: int) -> float:
    """HELM ``LorentzLinear`` init bound: Xavier-uniform with gain ``sqrt(2)``.

    ``gain * sqrt(6 / (fan_in + fan_out)) = sqrt(12 / (in_features + out_features))``, with
    ``in_features`` the ambient input width and ``out_features`` the spatial output width, the
    fan-in/fan-out of HELM's ``nn.Linear(in_features, out_features)``.
    """
    return math.sqrt(12.0 / (in_features + out_features))


class RoutingBias(nnx.Variable):
    """Per-expert routing bias of ``HyperboloidMoEGate``: state, not a parameter.

    It only shifts the top-k selection, which has no gradient, and moves only through
    ``HyperboloidMoEGate.update_bias``. As an ``nnx.Variable``, not an ``nnx.Param``, it is skipped
    by ``nnx.grad`` and ``nnx.Optimizer(..., wrt=nnx.Param)``.
    """


class MoERoutingStats(NamedTuple):
    """Per-token routing statistics, the inputs of the load-balancing updates.

    Attributes
    ----------
    affinity : Array, shape (..., E)
        Gate scores normalized to sum to 1 per token (DeepSeek-V3's ``s'_{i,t}``), in at least
        float32; differentiable in the gate kernel.
    mask : Array, shape (..., E)
        1.0 for the token's ``top_k`` experts, selected on the biased scores, else 0.0. Same dtype
        as ``affinity``; no gradient.
    """

    affinity: Float[Array, "... E"]
    mask: Float[Array, "... E"]


class HyperboloidMoEGate(nnx.Module):
    """Top-k router of HELM-MiCE, with DeepSeek-V3's load-balancing bias.

    For a token with spatial part ``x_s``, the scores are ``s_j = act(<x_s, y_j>)``, with ``y_j``
    column ``j`` of ``kernel`` and ``act`` a softmax over the experts or an elementwise sigmoid, in
    at least float32. The ``top_k`` experts by ``s_j + b_j`` are selected, ``b`` the routing bias,
    and weighted by their unbiased scores, ``g_i = route_scale * s_i / sum_{j in TopK} s_j``. The
    weights are renormalized for both score functions, as in the HELM paper; HELM's code does so
    only for sigmoid. The bias changes which experts are chosen, never their weights, and has no
    gradient: call ``update_bias`` once per training step.

    Parameters
    ----------
    dim : int
        Model ambient dimension ``A``; the gate reads the ``A - 1`` spatial coordinates.
    num_experts : int
        Number of routed experts ``E``.
    top_k : int
        Experts selected per token, ``1 <= top_k <= num_experts``.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    score_func : {"softmax", "sigmoid"}, optional
        Score activation (default: "softmax", HELM's config).
    route_scale : float, optional
        Positive factor on the routing weights (default: 1.0, HELM's config).
    dtype : DTypeLike or None, optional
        Dtype the input is cast to and the routing weights are returned in. Scores are computed in
        this dtype (the input's when None, the default) promoted to at least float32; the routing
        statistics stay in that score dtype.
    param_dtype : DTypeLike, optional
        Storage dtype of the kernel (default: jnp.float32). The routing bias is stored in this
        dtype promoted to at least float32, because a bfloat16 bias stops moving at 0.5 under
        steps of 0.001.

    Attributes
    ----------
    kernel : nnx.Param
        Gate vectors, shape ``(A - 1, E)``, Xavier-uniform with gain 1 as in HELM.
    bias : RoutingBias
        Routing bias, shape ``(E,)``, initialized at 0.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_experts: int,
        top_k: int,
        rngs: nnx.Rngs,
        score_func: ScoreFunc = "softmax",
        route_scale: float = 1.0,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if dim < 2:
            raise ValueError(f"dim is the ambient model width and must be >= 2, got {dim}")
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k must be in [1, num_experts={num_experts}], got {top_k}")
        if score_func not in ("softmax", "sigmoid"):
            raise ValueError(f"score_func must be 'softmax' or 'sigmoid', got {score_func!r}")
        if not route_scale > 0:
            raise ValueError(f"route_scale must be positive (the centroid needs non-negative weights), got {route_scale}")
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.route_scale = route_scale
        self.dtype = dtype
        # Xavier-uniform, gain 1: fan_in = A - 1, fan_out = E, as torch's xavier_uniform_ on HELM's (E, A - 1) weight.
        self.kernel = nnx.Param(nnx.initializers.xavier_uniform()(rngs.params(), (dim - 1, num_experts), param_dtype))
        # Routing state in at least float32 (as HyperboloidHRCBatchNorm's running statistics): a bfloat16 bias
        # cannot take a +-speed step once half its spacing, about |b| * 2^-8, exceeds speed.
        self.bias = RoutingBias(jnp.zeros((num_experts,), dtype=jnp.promote_types(param_dtype, jnp.float32)))

    def __call__(self, x: Float[Array, "N A"]) -> tuple[Float[Array, "N K"], Int[Array, "N K"], MoERoutingStats]:
        """Route a batch of tokens.

        Parameters
        ----------
        x : Array, shape (N, A)
            Tokens on the hyperboloid of any curvature; the gate reads only the spatial part.

        Returns
        -------
        weights_NK : Array, shape (N, K)
            Routing weights of the selected experts, in ``dtype`` or, when it is None, in the
            score dtype.
        indices_NK : int Array, shape (N, K)
            Selected experts, in descending order of biased score.
        stats : MoERoutingStats
            ``affinity`` and ``mask``, each ``(N, E)``.
        """
        x_NA = x if self.dtype is None else x.astype(self.dtype)
        score_dtype = jnp.promote_types(x_NA.dtype, jnp.float32)
        space_NO = x_NA[..., 1:].astype(score_dtype)  # (N, O)
        # Gate GEMM: a layer weight GEMM, following JAX's default matmul precision.
        logits_NE = jnp.matmul(space_NO, self.kernel[...].astype(score_dtype))  # (N, E)
        if self.score_func == "softmax":
            scores_NE = jax.nn.softmax(logits_NE, axis=-1)
            log_scores_NE = logits_NE  # log s_j up to a per-token constant
        else:
            scores_NE = jax.nn.sigmoid(logits_NE)
            log_scores_NE = jax.nn.log_sigmoid(logits_NE)
        biased_NE = scores_NE + self.bias[...].astype(score_dtype)  # (N, E)
        _, indices_NK = jax.lax.top_k(biased_NE, self.top_k)  # (N, K)
        # Renormalise over the selection (HELM paper, both score functions): s_i / sum_{j in TopK} s_j is a
        # softmax of the selected log-scores. Do not divide the selected scores by their sum: when the bias
        # selects experts whose scores have all underflowed to 0 (a token far from them), that is 0/0, while
        # the log-scores stay finite and give the right weights.
        selected_log_NK = jnp.take_along_axis(log_scores_NE, indices_NK, axis=-1)  # (N, K), unbiased
        weights_NK = self.route_scale * jax.nn.softmax(selected_log_NK, axis=-1)
        mask_NE = jnp.sum(jax.nn.one_hot(indices_NK, self.num_experts, dtype=score_dtype), axis=-2)  # (N, E)
        # DeepSeek-V3's s'_{i,t}: affinities normalised per token. A softmax sums to 1 up to rounding, so the
        # division needs no floor; sigmoid scores can all underflow (a token far from every expert), so those are
        # normalised from the log-scores, as the weights are.
        if self.score_func == "softmax":
            affinity_NE = scores_NE / jnp.sum(scores_NE, axis=-1, keepdims=True)
        else:
            affinity_NE = jax.nn.softmax(log_scores_NE, axis=-1)
        if self.dtype is not None:  # the output dtype; the statistics feed the balancing in the score dtype
            weights_NK = weights_NK.astype(self.dtype)
        return weights_NK, indices_NK, MoERoutingStats(affinity=affinity_NE, mask=mask_NE)

    def update_bias(self, mask: Float[Array, "... E"], speed: float) -> None:
        """Auxiliary-loss-free bias update from the step's routing mask.

        Applies the sign rule of Wang et al. (2024, Alg. 1), ``b_i += speed * sign(mean(load) -
        load_i)``, with ``load_i`` the number of tokens routed to expert ``i``. DeepSeek-V3 applies
        it at the end of each training step over all tokens of the step, so gather ``mask`` across
        data shards first.

        Parameters
        ----------
        mask : Array, shape (..., E)
            The step's routing mask (``MoERoutingStats.mask``), any leading shape.
        speed : float
            Bias update speed ``gamma``: 0.001 in DeepSeek-V3 (its first 14.3T tokens), 0.005 in
            HELM's code.
        """
        if mask.shape[-1] != self.num_experts:
            raise ValueError(f"mask must have {self.num_experts} experts on its last axis, got shape {mask.shape}")
        bias_E = self.bias[...]  # (E,)
        load_E = jnp.sum(mask.reshape(-1, self.num_experts).astype(bias_E.dtype), axis=0)  # (E,)
        self.bias[...] = bias_E + speed * jnp.sign(jnp.mean(load_E) - load_E)


class HyperboloidSwiGLU(nnx.Module):
    """HELM's Lorentzian SwiGLU feed-forward (HFFN), run on an expert's own hyperboloid sheet.

    For ``x`` on the model sheet of curvature ``c`` and an expert curvature ``c_e``, the layer maps
    ``x`` onto the expert sheet, ``x_e = sqrt(c / c_e) x``, forms the hidden point with spatial
    part ``h_s = silu(w1(x_e)_s) * w3(x_e)_s`` at ``c_e``, and maps it back with ``w2``, whose
    output is scaled by ``sqrt(c_e / c)`` onto the ``c`` sheet. With ``c_e = c`` this is the
    forward map of HELM's ``LorentzFeedForward``. The input's time coordinate is rebuilt from its
    spatial part, so the ambient input gradient differs from HELM's along the hyperboloid normal
    only; the Riemannian gradient agrees up to rounding.

    Parameters
    ----------
    dim : int
        Model ambient dimension ``A`` (input and output).
    inter_dim : int
        Spatial width ``I`` of the hidden point (HELM's ``inter_dim`` is ambient, ``I + 1``).
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    init_scale : float or None, optional
        Uniform init bound shared by the three maps. ``None`` (the default) gives each HELM's
        Xavier-uniform init with gain ``sqrt(2)``, the bound ``sqrt(12 / (in + out))`` for ambient
        input width ``in`` and spatial output width ``out``. Biases start at 0.
    eps : float, optional
        Numerical floor of the time rebuilds (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike, optional
        Storage dtype of the parameters (default: jnp.float32). The parameters are cast to the
        compute dtype.

    Attributes
    ----------
    w1, w3 : HyperboloidHTCLinear
        ``A -> I`` spatial gate and up projections.
    w2 : HyperboloidHTCLinear
        ``I + 1 -> A`` down projection (``A - 1`` spatial outputs).
    """

    def __init__(
        self,
        *,
        dim: int,
        inter_dim: int,
        rngs: nnx.Rngs,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if dim < 2:
            raise ValueError(f"dim is the ambient model width and must be >= 2, got {dim}")
        if inter_dim < 1:
            raise ValueError(f"inter_dim (spatial) must be >= 1, got {inter_dim}")
        self.dim = dim
        self.inter_dim = inter_dim
        self.eps = eps
        self.dtype = dtype

        def projection(in_features: int, out_features: int) -> HyperboloidHTCLinear:
            # `out_features` is the spatial output width (HELM's); the layer takes it ambient.
            bound = init_scale if init_scale is not None else _helm_xavier_bound(in_features, out_features)
            return HyperboloidHTCLinear(
                in_dim=in_features,
                out_dim=out_features + 1,
                rngs=rngs,
                use_bias=True,
                init_scale=bound,
                eps=eps,
                param_dtype=param_dtype,
            )

        self.w1 = projection(dim, inter_dim)
        self.w2 = projection(inter_dim + 1, dim - 1)
        self.w3 = projection(dim, inter_dim)

    def __call__(
        self,
        x: Float[Array, "N A"],
        c: ScalarCurvature,
        *,
        c_expert: ScalarCurvature,
    ) -> Float[Array, "N A"]:
        """Apply the expert.

        Parameters
        ----------
        x : Array, shape (..., A)
            Points on the model hyperboloid with curvature ``c``.
        c : float or scalar Array
            Model curvature.
        c_expert : float or scalar Array
            The expert's curvature ``c_e``.

        Returns
        -------
        Array, shape (..., A)
            Points on the model hyperboloid with curvature ``c``.
        """
        x_NA = x if self.dtype is None else x.astype(self.dtype)
        # HyperboloidHTCLinear annotates its curvatures as float; it takes traced scalars (learnable curvature) at runtime.
        c_e, c_m = cast(float, c_expert), cast(float, c)
        x_expert_NA = spatial_to_hyperboloid(x_NA[..., 1:], c_m, c_out=c_e, eps=self.eps)  # (N, A) on the c_e sheet
        gate_NI = self.w1(x_expert_NA, c_e, c_out=c_e, return_space=True)  # (N, I)
        up_NI = self.w3(x_expert_NA, c_e, c_out=c_e, return_space=True)  # (N, I)
        hidden_NH = spatial_to_hyperboloid(jax.nn.silu(gate_NI) * up_NI, c_e, eps=self.eps)  # (N, H)
        return self.w2(hidden_NH, c_e, c_out=c_m)  # (N, A), mapped back onto the c sheet


def _stacked_experts(
    num: int,
    dim: int,
    inter_dim: int,
    *,
    rngs: nnx.Rngs,
    init_scale: float | None,
    param_dtype: DTypeLike,
    eps: float,
) -> HyperboloidSwiGLU:
    """``num`` independent ``HyperboloidSwiGLU`` experts stacked on a leading parameter axis."""

    @nnx.split_rngs(splits=num)
    @nnx.vmap(in_axes=(0,), out_axes=0)
    def create(expert_rngs: nnx.Rngs) -> HyperboloidSwiGLU:
        return HyperboloidSwiGLU(
            dim=dim, inter_dim=inter_dim, rngs=expert_rngs, init_scale=init_scale, param_dtype=param_dtype, eps=eps
        )

    return create(rngs)


def _run_stacked_experts(
    experts: HyperboloidSwiGLU,
    c_expert_E: Float[Array, "E"],
    x_NA: Float[Array, "N A"],
    c: ScalarCurvature,
) -> Float[Array, "E N A"]:
    """Run each stacked expert, at its own curvature, on every token: ``(E,) x (N, A) -> (E, N, A)``.

    Uses a plain ``jax.vmap`` over the split state, not ``nnx.vmap``: an NNX transform raises
    "Cannot extract graph node from different trace level" when the enclosing module is closed over
    inside a plain ``jax.jit``/``jax.vmap``/``lax.scan``. The experts never write state, so nothing
    is merged back.
    """
    graphdef, state = nnx.split(experts)

    def run_one(expert_state, c_e):
        return nnx.merge(graphdef, expert_state)(x_NA, c, c_expert=c_e)  # (N, A)

    return jax.vmap(run_one, in_axes=(0, 0), out_axes=0)(state, c_expert_E)  # (E, N, A)


class HyperboloidMoE(nnx.Module):
    """HELM's mixture of curvature experts (MiCE), in the paper's form.

    For a token ``x`` on the hyperboloid of curvature ``c``, the gate (``HyperboloidMoEGate``)
    selects ``top_k`` of the ``E`` routed experts with weights ``g_i`` (0 for the others). Routed
    expert ``i`` runs on its own sheet, ``y_i = sqrt(c_i / c) HFFN_i(sqrt(c / c_i) x)``, and each
    of the ``R`` shared experts runs at ``c``, ``z_j = HFFN_j(x)`` (``HyperboloidSwiGLU``). The
    output is their weighted Lorentzian centroid (``hyperboloid_midpoint``),

        MiCE(x) = (sum_i g_i y_i + sum_j z_j) / (sqrt(c) ||sum_i g_i y_i + sum_j z_j||_L).

    The residual ``x ⊕_L MiCE(x)`` is left to the caller, as in HELM's decoder block; HELM's
    configuration is ``HyperboloidResidual(scale=True, init_gamma=math.sqrt(dim))``. For load
    balancing, add ``moe_sequence_balance_loss(stats, alpha)`` to the loss (HELM: ``alpha =
    1e-4``) and call ``update_bias(stats.mask, speed)`` after each optimizer step.

    The routed curvatures start at ``linspace(0.1, 2.0, E)`` or at ``expert_curvatures``. When
    learnable, each is a ``LearnableCurvature`` clamped by default to ``[c_i / 10, c_i * 10]``; the
    clamp passes only gradients that point back inside. The clamp is a custom VJP, so forward-mode
    autodiff (``jax.jvp``, ``jax.jacfwd``) through it raises; ``c_min=None, c_max=None`` gives plain
    autodiff. Weight decay on ``curvatures[i].raw`` is up to the caller's optimizer (under ``log``
    it pulls ``c_i`` toward 1).

    Every routed expert runs on every token, stacked on a leading parameter axis, and unselected
    experts enter the centroid with weight 0. This costs ``E / top_k`` times a sparse dispatch,
    fine for small ``E``. A non-finite output of an unselected expert still turns the token's
    output NaN (``0 * inf``).

    Where HELM's code differs from the paper, the paper is followed. The routing weights are
    renormalized for both score functions. One order-free centroid replaces the code's two
    pairwise ``LResNet`` merges and their extra scales. The ``R`` shared experts are separate
    experts at ``c`` (the code has one of width ``R * inter_dim``; they agree for ``R = 1``). The
    routing bias is updated by the sign rule, which the code never calls, and the balance loss is
    DeepSeek-V3's per-sequence form, where the code's has a shape error. The code builds every
    expert at ``c = 1``, and the released HELM 120M checkpoint kept them there; to match it, pass
    ``expert_curvatures=[1.0] * num_routed, learnable_curvature=False``. Expert groups are not
    implemented (HELM's config uses one group, a no-op).

    Parameters
    ----------
    dim : int
        Model ambient dimension ``A``.
    inter_dim : int
        Spatial hidden width ``I`` of every expert (HELM's ``mice_inter_dim`` is ambient: its 1820
        is ``inter_dim = 1819``).
    num_routed : int
        Number of routed experts ``E``.
    num_shared : int
        Number of shared experts ``R`` (may be 0).
    top_k : int
        Routed experts selected per token.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    route_scale : float, optional
        Positive factor on the routing weights: the routed experts' total weight against each
        shared expert's 1 (default: 1.0).
    score_func : {"softmax", "sigmoid"}, optional
        Gate score activation (default: "softmax").
    expert_curvatures : sequence of float or None, optional
        Initial curvatures of the ``E`` routed experts; ``None`` (the default) is the paper's
        ``linspace(0.1, 2.0, E)``.
    learnable_curvature : bool, optional
        Train the routed experts' curvatures (default: True). If False they stay fixed.
    curvature_parameterization : {"log", "softplus", "identity"}, optional
        Passed to each ``LearnableCurvature`` (default: "log").
    c_min, c_max : float, None or AUTO, optional
        Clamp of each learnable expert curvature, passed to ``LearnableCurvature``. The default,
        ``AUTO``, is ``[c_i / 10, c_i * 10]`` for ``log``/``softplus`` and ``[-10, 10]`` for
        ``identity``, where the expert maps need a positive ``c_min``. A float applies to every
        expert; ``None`` disables that side.
    init_scale : float or None, optional
        Uniform init bound of every expert projection; ``None`` (the default) is HELM's
        ``sqrt(12 / (in + out))`` per projection (see ``HyperboloidSwiGLU``).
    eps : float, optional
        Numerical floor of the time rebuilds and the centroid (default: 1e-7).
    dtype : DTypeLike or None, optional
        Compute and output dtype; ``None`` (the default) is the input's dtype.
    param_dtype : DTypeLike, optional
        Storage dtype of the layer weights (default: jnp.float32). The raw curvatures stay
        float32 (LearnableCurvature's default). The weights are cast to the compute dtype.

    Attributes
    ----------
    gate : HyperboloidMoEGate
    experts : HyperboloidSwiGLU
        The ``E`` routed experts, parameters stacked on a leading axis of size ``E``.
    shared_experts : HyperboloidSwiGLU or None
        The ``R`` shared experts, stacked likewise; None if ``num_shared = 0``.
    curvatures : nnx.List of LearnableCurvature, or None
        One per routed expert if ``learnable_curvature``.
    """

    def __init__(
        self,
        *,
        dim: int,
        inter_dim: int,
        num_routed: int,
        num_shared: int,
        top_k: int,
        rngs: nnx.Rngs,
        route_scale: float = 1.0,
        score_func: ScoreFunc = "softmax",
        expert_curvatures: Sequence[float] | None = None,
        learnable_curvature: bool = True,
        curvature_parameterization: Parameterization = "log",
        c_min: float | Auto | None = AUTO,
        c_max: float | Auto | None = AUTO,
        init_scale: float | None = None,
        eps: float = 1e-7,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        # Python ints: a NumPy-integer size would reach init scales and shapes as a strongly typed NumPy scalar.
        dim, inter_dim, num_routed, num_shared, top_k = map(operator.index, (dim, inter_dim, num_routed, num_shared, top_k))
        if num_shared < 0:
            raise ValueError(f"num_shared must be >= 0, got {num_shared}")
        if expert_curvatures is None:
            init_curvatures = tuple(float(ci) for ci in np.linspace(0.1, 2.0, num_routed))
        else:
            init_curvatures = tuple(float(ci) for ci in expert_curvatures)
            if len(init_curvatures) != num_routed:
                raise ValueError(f"expert_curvatures needs num_routed={num_routed} values, got {len(init_curvatures)}")
        if not all(math.isfinite(ci) and ci > 0 for ci in init_curvatures):
            raise ValueError(f"expert curvatures must be finite and positive, got {init_curvatures}")

        self.dim = dim
        self.inter_dim = inter_dim
        self.num_routed = num_routed
        self.num_shared = num_shared
        self.top_k = top_k
        self.eps = eps
        self.param_dtype = param_dtype
        self.dtype = dtype
        self.gate = HyperboloidMoEGate(
            dim=dim,
            num_experts=num_routed,
            top_k=top_k,
            rngs=rngs,
            score_func=score_func,
            route_scale=route_scale,
            param_dtype=param_dtype,
        )
        expert_kwargs = {"rngs": rngs, "init_scale": init_scale, "param_dtype": param_dtype, "eps": eps}
        self.experts = _stacked_experts(num_routed, dim, inter_dim, **expert_kwargs)
        self.shared_experts = _stacked_experts(num_shared, dim, inter_dim, **expert_kwargs) if num_shared > 0 else None
        self.init_curvatures = init_curvatures  # static Python floats; the fixed values if not learnable
        if learnable_curvature:
            self.curvatures = nnx.List(
                [
                    LearnableCurvature(
                        ci,
                        parameterization=curvature_parameterization,
                        c_min=c_min,
                        c_max=c_max,
                    )
                    for ci in init_curvatures
                ]
            )
        else:
            self.curvatures = None

    def routed_curvatures(self, dtype: DTypeLike | None = None) -> Float[Array, "E"]:
        """Current curvatures ``c_i`` of the routed experts, shape ``(E,)``.

        Call this once per forward and reuse the result: the clamp masks each call's gradient
        separately.

        Parameters
        ----------
        dtype : DTypeLike or None, optional
            Dtype of the result. Fixed curvatures are rounded from their Python values to float32,
            or to float64 for a float64 ``dtype``, so a float64 forward gets them unrounded. None
            (the default) keeps learnable curvatures in their own dtype and returns fixed ones in
            float32, or float64 for a float64 ``param_dtype``.
        """
        if self.curvatures is None:
            target_dtype = dtype if dtype is not None else init_dtype(self.param_dtype)
            return jnp.asarray(self.init_curvatures, dtype=init_dtype(target_dtype)).astype(target_dtype)
        c_E = jnp.stack([curvature() for curvature in self.curvatures])
        return c_E if dtype is None else c_E.astype(dtype)

    def update_bias(self, mask: Float[Array, "... E"], speed: float) -> None:
        """Auxiliary-loss-free bias update of the gate; see ``HyperboloidMoEGate.update_bias``."""
        self.gate.update_bias(mask, speed)

    def __call__(
        self,
        x: Float[Array, "... A"],
        c: ScalarCurvature,
    ) -> tuple[Float[Array, "... A"], MoERoutingStats]:
        """Apply the mixture of curvature experts.

        Parameters
        ----------
        x : Array, shape (..., A)
            Tokens on the hyperboloid with curvature ``c``, e.g. ``(N, A)`` or ``(B, S, A)``.
        c : float or scalar Array
            Model curvature.

        Returns
        -------
        out : Array, shape (..., A)
            Weighted Lorentzian centroid of the expert outputs, on the hyperboloid with
            curvature ``c``, without the residual.
        stats : MoERoutingStats
            ``affinity`` and ``mask``, each of shape ``(..., E)``, for
            ``moe_sequence_balance_loss`` and ``update_bias``.
        """
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if x.shape[-1] != self.dim:
            raise ValueError(f"x must have {self.dim} ambient coordinates on its last axis, got shape {x.shape}")
        lead_shape = x.shape[:-1]
        work_dtype = x.dtype
        x_NA = x.reshape(-1, self.dim)  # (N, A)
        # Curvatures in the working dtype, so a float32 curvature does not promote a bfloat16 forward.
        c_work = jnp.asarray(c, dtype=work_dtype)
        # Fixed curvatures reach a float64 forward unrounded, not through float32.
        c_expert_E = self.routed_curvatures(dtype=work_dtype)  # (E,)

        weights_NK, indices_NK, gate_stats = self.gate(x_NA)
        # Dense (N, E) gate weights: g_i for the selected experts, 0 for the rest.
        gate_NE = jnp.sum(jax.nn.one_hot(indices_NK, self.num_routed, dtype=weights_NK.dtype) * weights_NK[..., None], axis=-2)

        outputs_ENA = _run_stacked_experts(self.experts, c_expert_E, x_NA, c_work)  # (E, N, A)
        weights_NM = gate_NE.astype(work_dtype)  # (N, E)
        if self.shared_experts is not None:
            c_shared_R = jnp.broadcast_to(c_work, (self.num_shared,))  # shared experts sit at the model c
            shared_RNA = _run_stacked_experts(self.shared_experts, c_shared_R, x_NA, c_work)  # (R, N, A)
            outputs_ENA = jnp.concatenate([outputs_ENA, shared_RNA], axis=0)  # (M, N, A)
            weights_NM = jnp.concatenate([weights_NM, jnp.ones((x_NA.shape[0], self.num_shared), dtype=work_dtype)], axis=-1)

        points_NMA = jnp.transpose(outputs_ENA, (1, 0, 2))  # (N, M, A)
        centroid_N1A = hyperboloid_midpoint(points_NMA, weights_NM[:, None, :], c_work, eps=self.eps)  # (N, 1, A)
        out_LA = centroid_N1A[:, 0, :].reshape(*lead_shape, self.dim)  # (L..., A)
        routing_stats = MoERoutingStats(
            affinity=gate_stats.affinity.reshape(*lead_shape, self.num_routed),  # (L..., E)
            mask=gate_stats.mask.reshape(*lead_shape, self.num_routed),  # (L..., E)
        )
        return out_LA, routing_stats


def moe_sequence_balance_loss(stats: MoERoutingStats, alpha: float) -> Float[Array, ""]:
    """DeepSeek-V3's complementary sequence-wise balance loss, averaged over sequences.

    For one sequence of ``T`` tokens, ``E`` routed experts and ``k`` experts per token
    (DeepSeek-V3, Eqs. 17-20)::

        L_bal = alpha * sum_i f_i P_i
        f_i   = E / (k T) * sum_t 1[expert i in the top-k of token t]
        P_i   = 1 / T * sum_t s'_{i,t},   s'_{i,t} = s_{i,t} / sum_j s_{j,t}

    ``f_i`` is the expert's load relative to a uniform share (no gradient), ``P_i`` its mean
    normalized affinity (differentiable in the gate kernel), and ``k T`` the sum of the mask.
    Balanced routing gives ``L_bal = alpha`` for any affinities, but ``alpha`` is not a lower
    bound. DeepSeek-V3 selects the indicator on the unbiased scores; here the mask is the routing
    actually used, selected on the biased scores, so ``f_i`` is the load the bias balances. The two
    agree while the bias is zero.

    Parameters
    ----------
    stats : MoERoutingStats
        Routing statistics with shape ``(..., S, E)``: the second-to-last axis is the sequence,
        every leading axis indexes sequences (``(B, S, E)`` from a ``(B, S, A)`` input, or
        ``(S, E)`` for one sequence).
    alpha : float
        Balance factor (HELM's config: 1e-4).

    Returns
    -------
    Array, shape ()
        The loss, averaged over sequences.
    """
    affinity, mask = stats.affinity, stats.mask
    if affinity.ndim < 2 or affinity.shape != mask.shape:
        raise ValueError(
            f"stats must hold (..., S, E) arrays of equal shape, got affinity {affinity.shape} and mask {mask.shape}"
        )
    num_experts = affinity.shape[-1]
    mask = jax.lax.stop_gradient(mask.astype(affinity.dtype))
    load_BE = jnp.sum(mask, axis=-2)  # (..., E), tokens routed to each expert
    # f_i = E * load_i / (k T), with k T = sum_i load_i (every token selects exactly k experts).
    frequency_BE = num_experts * load_BE / jnp.sum(load_BE, axis=-1, keepdims=True)  # (..., E)
    probability_BE = jnp.mean(affinity, axis=-2)  # (..., E), P_i
    return alpha * jnp.mean(jnp.sum(frequency_BE * probability_BE, axis=-1))
