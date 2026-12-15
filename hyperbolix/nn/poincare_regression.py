"""Poincaré ball regression layers for JAX/Flax NNX.

Dimension key:
  B: batch size
  D: spatial/manifold dimension (in_dim)
  P: number of hyperplanes / output classes (out_dim)
"""

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from hyperbolix.manifolds._mlr_common import _check_mlr_score_form
from hyperbolix.manifolds.poincare import Poincare

from ..optim import ManifoldParam
from ..utils.curvature import LearnableCurvature
from ..utils.math_utils import asinh, safe_norm
from ..utils.precision import MATMUL_PRECISION
from ._helpers import init_dtype


class PoincareGaneaMLR(nnx.Module):
    """
    Hyperbolic Neural Networks multinomial linear regression layer (Poincaré ball model).

    Superseded by :class:`PoincarePPMLR` (Shimizu et al. 2021); kept for
    reproduction of Ganea et al. 2018. This head stores each hyperplane as an explicit
    manifold base point (a ``ManifoldParam`` bias requiring a Riemannian optimizer) plus a
    parallel-transported tangent normal, where the HNN++ head needs only Euclidean
    parameters.

    Computation steps:
        0) Project the input tensor onto the manifold (optional)
        1) Compute the multinomial linear regression score(s)

    Parameters
    ----------
    in_dim : int
        Dimension of the input space
    out_dim : int
        Dimension of the output space
    input_space : str
        Type of the input tensor, either ``"tangent"`` or ``"manifold"``. Static: changing it after
        initialization requires recompilation.
    c : float or LearnableCurvature
        Curvature tag for the manifold-valued ``bias`` parameter.
        The Riemannian optimizer uses this value for the bias update
        (egrad2rgrad, expmap, parallel transport), so it MUST match the ``c``
        passed at ``__call__`` time — a mismatch silently applies the wrong
        Riemannian correction. For learnable curvature, pass the
        ``LearnableCurvature`` module itself (``c=self.curvature``); the
        same Riemannian optimizer must update its raw parameter. Any other
        callable raises ``TypeError``.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The bias's
        ``ManifoldParam`` tag is a Poincaré ball of this dtype, and of float32 when it is
        narrower (bfloat16, float16), so that a Riemannian optimizer computes the bias update
        in at least float32 and casts it back to the storage dtype.

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. The configuration parameter ``input_space``
        is treated as static and will be baked into the compiled function.

    References
    ----------
    Octavian-Eugen Ganea, Gary Bécigneul, and Thomas Hofmann. "Hyperbolic neural networks."
        Advances in neural information processing systems 31 (2018).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        c: float | jax.Array | LearnableCurvature,
        rngs: nnx.Rngs,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
    ):
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype

        # Trainable parameters
        # Tangent space weight (Euclidean): std = (2 * in_dim * out_dim)^{-0.5}; unscaled normal(0, 1) gives
        # row norms ≈ sqrt(in_dim), which overwhelms the MLR output scaling. The ‖a‖ factors
        # cancel inside asinh but reappear as the outer ‖a‖ multiplier in _compute_mlr, so
        # the logits scale linearly with the row norm.
        std = (1.0 / jnp.sqrt(jnp.asarray(2.0 * in_dim * out_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std)
        # Manifold bias (initialized to small random values)
        self.bias = ManifoldParam(
            jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * 0.01,
            manifold=Poincare(dtype=jnp.promote_types(param_dtype, jnp.float32)),
            c=c,
        )

    def _compute_mlr(
        self,
        x: Float[Array, "batch in_dim"],
        a: Float[Array, "out_dim in_dim"],
        p: Float[Array, "out_dim in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Internal method for computing the multinomial linear regression score(s).

        Parameters
        ----------
        x : Array (batch, in_dim)
            PoincareBall point(s)
        a : Array (out_dim, in_dim)
            Hyperplane tangent normal(s) in the tangent space at p, normalized at any scale; an
            all-zero row gives a zero score
        p : Array (out_dim, in_dim)
            Hyperplane PoincareBall translation(s)
        c : float
            Manifold curvature

        Returns
        -------
        res : Array (batch, out_dim)
            The multinomial linear regression score(s) of x with respect to the linear model(s) defined by a and p.

        References
        ----------
        Octavian-Eugen Ganea, Gary Bécigneul, and Thomas Hofmann. "Hyperbolic neural networks."
            Advances in neural information processing systems 31 (2018).
        """
        # The compute dtype decides: points, normals and c are cast at the boundary.
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        x, a, p = manifold._cast(x), manifold._cast(a), manifold._cast(p)
        c_arr = jnp.asarray(c, dtype=manifold.dtype)
        sqrt_c = jnp.sqrt(c_arr)

        # Ganea Eq. 25: λ_p‖a‖/√c · asinh(2√c·⟨w, â⟩ / (1 - c‖w‖²)) with w = (-p) ⊕ x. Expanding the
        # Möbius addition, both the numerator and 1 - c‖w‖² = B_p·B_x/den carry the same denominator
        # den = 1 - 2c⟨p,x⟩ + c²‖p‖²‖x‖², which cancels identically (B_y = 1 - c‖y‖² = 2/λ_y):
        #
        #     2√c·⟨w, â⟩/(1 - c‖w‖²) = √c·λ_x·(⟨x, â⟩ - (λ_p/2)·(1 + c‖x‖² - 2c⟨x, p⟩)·⟨p, â⟩)
        #
        # so the score needs two GEMMs, x·âᵀ and x·pᵀ, and no (B, P, D) tensor. The old route formed
        # w = (-p) ⊕ x per pair, whose float32 result cannot pass the ball's ceiling: for two points at
        # scaled radius 7.5 on opposite sides (√c·d(x, p) = 15) it saturated and its input gradient
        # came back with the wrong sign.
        #
        # â = a/‖a‖ with `safe_norm` (no overflow or underflow at any scale): the old floor of ‖a‖ at
        # `min_enorm` entered the outer factor too, so a normal below 1e-15 came back inflated (by λ_p
        # after `ptransp_0`). An exactly-zero row (zero-initialised or pruned) keeps `a` itself in place
        # of â, and its score is the linearization λ_p·arg(a)/√c below (value 0, as before): the score is
        # 1-homogeneous in `a` and has no gradient at 0, and this gives that row v1.5.2's gradient
        # λ_p·λ_w·w (w = (-p) ⊕ x) under a loss linear in the scores, so the row can still train.
        a_norm_P = safe_norm(a)  # (P,)
        a_zero_P1 = (a_norm_P == 0.0)[:, None]  # (P, 1)
        a_hat_PD = jnp.where(a_zero_P1, a, a / jnp.where(a_zero_P1, 1.0, a_norm_P[:, None]))  # (P, D)

        lambda_x_B1 = manifold.conformal_factor(x, c)  # (B, 1)
        lambda_p_P1 = manifold.conformal_factor(p, c)  # (P, 1)
        x2_B1 = jnp.sum(x**2, axis=-1, keepdims=True)  # (B, 1)
        # Pinned HIGHEST: geometry dots on points, entering the asinh argument as a difference.
        xa_BP = jnp.einsum("bd,pd->bp", x, a_hat_PD, precision=MATMUL_PRECISION)  # (B, P)
        xp_BP = jnp.einsum("bd,pd->bp", x, p, precision=MATMUL_PRECISION)  # (B, P)
        pa_1P = jnp.sum(p * a_hat_PD, axis=-1)[None, :]  # (1, P)

        asinh_arg_BP = (
            sqrt_c * lambda_x_B1 * (xa_BP - 0.5 * lambda_p_P1.T * (1.0 + c_arr * x2_B1 - 2.0 * c_arr * xp_BP) * pa_1P)
        )  # (B, P)

        # Signed distance to hyperplane. No clamp on the asinh argument — same reason as in
        # `manifolds/hyperboloid._compute_mlr`; see there.
        signed_dist2hyp_BP = asinh(asinh_arg_BP) / sqrt_c  # (B, P)

        # Final result: .T broadcasts (1, P) over (B, P). Zero rows take the linearization (see above).
        res_BP = jnp.where(
            a_zero_P1.T,
            lambda_p_P1.T * asinh_arg_BP / sqrt_c,
            lambda_p_P1.T * a_norm_P[None, :] * signed_dist2hyp_BP,
        )  # (B, P)
        return res_BP

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Forward pass through the hyperbolic regression layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor where the hyperbolic_axis is last
        c : float
            Manifold curvature

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Multinomial linear regression scores
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))

        # Map to manifold if needed (static branch - JIT friendly)
        if self.input_space == "tangent":
            x = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x, c)

        # Project bias to manifold (vmap over out_dim dimension)
        bias_PD = jax.vmap(manifold.proj, in_axes=(0, None), out_axes=0)(self.bias[...], c)  # type: ignore[arg-type]

        # Parallel transport weight from tangent space at origin to tangent space at bias
        pt_weight_PD = jax.vmap(manifold.ptransp_0, in_axes=(0, 0, None), out_axes=0)(self.kernel[...], bias_PD, c)

        # Compute the multinomial linear regression score(s)
        res_BP = self._compute_mlr(x, pt_weight_PD, bias_PD, c)
        return res_BP


class PoincarePPMLR(nnx.Module):
    """
    Hyperbolic Neural Networks ++ multinomial linear regression layer (Poincaré ball model).

    Computation steps:
        1) Compute the multinomial linear regression score(s) — for a tangent input, of the point
           ``expmap_0`` would place on the ball, evaluated from the tangent vector directly

    Parameters
    ----------
    in_dim : int
        Dimension of the input space
    out_dim : int
        Dimension of the output space
    input_space : str
        Type of the input tensor, either ``"tangent"`` or ``"manifold"``. Static: changing it after
        initialization requires recompilation.
    rngs : nnx.Rngs
        Random number generators for parameter initialization
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32).
    score_form : str
        How the score's ``asinh`` argument is evaluated: ``"direct"`` (default) or ``"combined"``.
        ``"combined"`` regroups the argument so that a large offset ``|2√c·bias|`` does not multiply
        the float32 error of a far input near its hyperplane. It evaluates one
        (batch, out_dim, in_dim) array of differences, where the direct form is one matrix product,
        and its gradient can hold that array in memory: in float32 it is 0.52 GB at batch 256, 1,000
        classes and dimension 512. ``"direct"`` is therefore the choice for many classes or a large
        batch, and ``"combined"`` for inputs far from the origin near a hyperplane with a large
        offset.
        Largest float32 logit error near a hyperplane on an A100 (``c = 1``, width 512), direct →
        combined, at scaled radius 10 and scaled offset ``2√c·bias = 4``:

        - ``input_space="manifold"`` (:meth:`~hyperbolix.manifolds.poincare.Poincare.compute_mlr_pp`):
          0.13 → 6.3e-4. The float32 evaluation of the conformal factor ``λ`` still limits it: at
          scaled radius 12 it is 5.5e-3.
        - ``input_space="tangent"`` (``Poincare._compute_mlr_pp_tangent``): 0.14 → 7.6e-5, below the
          logit change that a half-ulp move of every stored value produces (2.2e-4); at scaled radius
          12, 6.6e-4 (against 1.6e-3). In bfloat16 at scaled radius 3, offset 2: 0.44 → 2.0e-2 (against
          3.8e-2).

        An unknown value raises ``ValueError`` at construction. Static, like ``input_space``.

    Notes
    -----
    JIT Compatibility:
        This layer is designed to work with nnx.jit. The configuration parameters ``input_space``
        and ``score_form`` are treated as static and will be baked into the compiled function.

    References
    ----------
    Ryohei Shimizu, Yusuke Mukuta, and Tatsuya Harada. "Hyperbolic neural networks++."
        ICLR 2021, arXiv:2006.08210.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        input_space: str,
        rngs: nnx.Rngs,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        score_form: str = "direct",
    ):
        if input_space not in ["tangent", "manifold"]:
            raise ValueError(f"input_space must be either 'tangent' or 'manifold', got '{input_space}'")
        _check_mlr_score_form(score_form)

        # Static configuration (treated as compile-time constants for JIT)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype
        self.score_form = score_form

        # Trainable parameters
        # Tangent space weight: std = (2 * in_dim * out_dim)^{-0.5}; unscaled normal(0, 1) gives
        # row norms ≈ sqrt(in_dim), which overwhelms the MLR output scaling.
        std = (1.0 / jnp.sqrt(jnp.asarray(2.0 * in_dim * out_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std)
        # Scalar bias (initialized to small random values)
        self.bias = nnx.Param(jax.random.normal(rngs.params(), (out_dim, 1), dtype=param_dtype) * 0.01)

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """
        Forward pass through the HNN++ hyperbolic regression layer.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Input tensor where the hyperbolic_axis is last
        c : float
            Manifold curvature

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Multinomial linear regression scores
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        # Static branch - JIT friendly. A tangent input is scored as expmap_0 would place it, without
        # forming the ball point: in float32 that lift stopped at the ball's ceiling, √c‖v‖ ≈ 6.32
        # at c = 1.
        if self.input_space == "tangent":
            return manifold._compute_mlr_pp_tangent(x, self.kernel[...], self.bias[...], c, score_form=self.score_form)
        return manifold.compute_mlr_pp(x, self.kernel[...], self.bias[...], c, score_form=self.score_form)
