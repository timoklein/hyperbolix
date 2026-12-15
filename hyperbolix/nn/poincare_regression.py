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
    """Multinomial linear regression head of HNN (Ganea et al. 2018) on the Poincaré ball.

    Kept to reproduce Ganea et al.; ``PoincarePPMLR`` supersedes it. Each hyperplane has a base
    point ``p`` on the ball, the ``bias``, a ``ManifoldParam`` that needs a Riemannian optimizer,
    and a normal ``a``, the ``kernel`` transported from the origin to ``p``. The score is
    ``λ_p‖a‖/√c · asinh(2√c·⟨w, â⟩/(1 - c‖w‖²))`` with ``w = (-p) ⊕ x`` (Eq. 25). A tangent input
    is first mapped with ``expmap_0``. An exactly zero kernel row scores 0 and keeps a gradient,
    so a zero-initialized or pruned row can still train.

    Parameters
    ----------
    in_dim : int
        Dimension of the input space.
    out_dim : int
        Number of classes.
    input_space : str
        ``"tangent"`` (a tangent vector at the origin) or ``"manifold"`` (a ball point). Static.
    c : float or LearnableCurvature
        Curvature tag of the manifold-valued ``bias``, which the Riemannian optimizer uses for its
        update. It must match the ``c`` passed at call time; a mismatch silently applies the wrong
        correction. For learnable curvature pass the ``LearnableCurvature`` module itself
        (``c=self.curvature``), whose raw parameter the same Riemannian optimizer must update. Any
        other callable raises ``TypeError``.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
    dtype : DTypeLike or None
        Compute and output dtype (default: None, the input's dtype).
    param_dtype : DTypeLike
        Storage dtype of the trainable parameters (default: jnp.float32). The bias's manifold tag
        is a ball of this dtype, but at least float32, so a Riemannian optimizer computes the bias
        update in at least float32.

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

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype

        # std = (2 * in_dim * out_dim)^{-0.5}: the logits scale linearly with the row norm (the outer
        # ‖a‖), and normal(0, 1) rows of norm ≈ sqrt(in_dim) would overwhelm them.
        std = (1.0 / jnp.sqrt(jnp.asarray(2.0 * in_dim * out_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std)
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
        """Ganea MLR scores of ball points ``x`` for hyperplanes ``(a, p)``.

        Parameters
        ----------
        x : Array (batch, in_dim)
            Ball points.
        a : Array (out_dim, in_dim)
            Hyperplane normals in the tangent space at ``p``, at any scale; an all-zero row gives a
            zero score.
        p : Array (out_dim, in_dim)
            Hyperplane base points on the ball.
        c : float
            Curvature (positive).

        Returns
        -------
        res : Array (batch, out_dim)
            The scores.
        """
        # The compute dtype decides: points, normals and c are cast at the boundary.
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        x, a, p = manifold._cast(x), manifold._cast(a), manifold._cast(p)
        c_arr = jnp.asarray(c, dtype=manifold.dtype)
        sqrt_c = jnp.sqrt(c_arr)

        # Ganea Eq. 25 with w = (-p) ⊕ x expanded: the Möbius denominator cancels identically, and
        #
        #     2√c·⟨w, â⟩/(1 - c‖w‖²) = √c·λ_x·(⟨x, â⟩ - (λ_p/2)·(1 + c‖x‖² - 2c⟨x, p⟩)·⟨p, â⟩)
        #
        # needs two GEMMs and no (B, P, D) tensor. Do not form w per pair: its float32 value cannot pass
        # the ball's ceiling, and far pairs then get an input gradient of the wrong sign.
        #
        # â = a/‖a‖ without a floor, which would also inflate the outer ‖a‖. An exactly zero row keeps
        # `a` in place of â and scores the linearization λ_p·arg(a)/√c (value 0): the score is
        # 1-homogeneous in `a` with no gradient at 0, and the linearization gives the row a gradient.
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

        # No clamp on the asinh argument, as in `Poincare.compute_mlr_pp`.
        signed_dist2hyp_BP = asinh(asinh_arg_BP) / sqrt_c  # (B, P)

        # Zero rows take the linearization (see above).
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
        """Multinomial linear regression scores.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Ball points or tangent vectors at the origin, per ``input_space``.
        c : float
            Curvature (positive); must match the ``c`` tag of ``bias``.

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Multinomial linear regression scores.
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))

        if self.input_space == "tangent":
            x = jax.vmap(manifold.expmap_0, in_axes=(0, None), out_axes=0)(x, c)

        bias_PD = jax.vmap(manifold.proj, in_axes=(0, None), out_axes=0)(self.bias[...], c)  # type: ignore[arg-type]

        pt_weight_PD = jax.vmap(manifold.ptransp_0, in_axes=(0, 0, None), out_axes=0)(self.kernel[...], bias_PD, c)

        res_BP = self._compute_mlr(x, pt_weight_PD, bias_PD, c)
        return res_BP


class PoincarePPMLR(nnx.Module):
    """Multinomial linear regression head of HNN++ (Shimizu et al. 2021) on the Poincaré ball.

    The score of ``x`` for class ``k`` is ``2‖z_k‖·asinh(A)/√c`` with
    ``A = √c·λ·⟨x, ẑ⟩·cosh(d) - (λ - 1)·sinh(d)``, ``ẑ = z_k/‖z_k‖`` from the ``kernel`` row,
    ``λ = 2/(1 - c‖x‖²)`` and ``d = 2√c·bias_k`` (``Poincare.compute_mlr_pp``). A tangent input is
    scored at the point ``expmap_0`` would place it, from the tangent vector itself, so the ball's
    float32 ceiling (``√c‖v‖ ≈ 6.32`` at ``c = 1``) does not bind; pass tangent input for features
    that may reach it.

    Parameters
    ----------
    in_dim : int
        Dimension of the input space.
    out_dim : int
        Number of classes.
    input_space : str
        ``"tangent"`` (a tangent vector at the origin) or ``"manifold"`` (a ball point). Static.
    rngs : nnx.Rngs
        Random number generators for parameter initialization.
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
        offset. Largest float32 logit error near a hyperplane on an A100 (``c = 1``, width 512),
        direct → combined, at scaled radius 10 and scaled offset 4:

        - ball input: 0.13 → 6.3e-4. The float32 conformal factor still limits the gain: 5.5e-3
          at scaled radius 12.
        - tangent input: 0.14 → 7.6e-5, below the 2.2e-4 that a half-ulp move of every stored
          value produces; 6.6e-4 against 1.6e-3 at scaled radius 12. In bfloat16 at scaled radius 3
          and offset 2: 0.44 → 2.0e-2, against 3.8e-2.

        An unknown value raises ``ValueError`` at construction. Static, like ``input_space``.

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

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.input_space = input_space
        self.dtype = dtype
        self.score_form = score_form

        # std = (2 * in_dim * out_dim)^{-0.5}: normal(0, 1) rows would overwhelm the logit scale.
        std = (1.0 / jnp.sqrt(jnp.asarray(2.0 * in_dim * out_dim, dtype=init_dtype(param_dtype)))).astype(param_dtype)
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (out_dim, in_dim), dtype=param_dtype) * std)
        self.bias = nnx.Param(jax.random.normal(rngs.params(), (out_dim, 1), dtype=param_dtype) * 0.01)

    def __call__(
        self,
        x: Float[Array, "batch in_dim"],
        c: float,
    ) -> Float[Array, "batch out_dim"]:
        """Multinomial linear regression scores.

        Parameters
        ----------
        x : Array of shape (batch, in_dim)
            Ball points or tangent vectors at the origin, per ``input_space``.
        c : float
            Curvature (positive).

        Returns
        -------
        res : Array of shape (batch, out_dim)
            Multinomial linear regression scores.
        """
        manifold = Poincare(dtype=jnp.result_type(x) if self.dtype is None else jnp.dtype(self.dtype))
        if self.input_space == "tangent":
            return manifold._compute_mlr_pp_tangent(x, self.kernel[...], self.bias[...], c, score_form=self.score_form)
        return manifold.compute_mlr_pp(x, self.kernel[...], self.bias[...], c, score_form=self.score_form)
