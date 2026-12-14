# Regression & MLR

Single-layer hyperbolic classifiers: multinomial logistic regression heads. For which head to
pair with which backbone, see the
[NN Layers guide](../../user-guide/nn-layers.md#regression-classification-head).

The heads use one of two decision geometries. Point-to-hyperplane heads score the signed
distance of a point to a hyperplane. Busemann heads (Chen et al. 2026) score point-to-horosphere
distances; their logits are $u_k(x) = -\alpha_k B^{v_k}(x) + b_k$, from the
closed-form Busemann function (`Hyperboloid.busemann`, `Poincare.busemann`).

| Class | Decision geometry | Method |
|---|---|---|
| `PoincareGaneaMLR` | point-to-hyperplane | Ganea et al. (2018) |
| `PoincarePPMLR` | point-to-hyperplane | Shimizu et al. (2021), HNN++ |
| `PoincareBusemannMLR` | point-to-horosphere | Chen et al. (2026) |
| `HyperboloidFHCNNMLR` | point-to-hyperplane | Bdeir et al. (2024) |
| `HyperboloidFGGMLR` | point-to-hyperplane | Klis et al. (2026) |
| `HyperboloidBusemannMLR` | point-to-horosphere | Chen et al. (2026) |
| `PVMLR` | point-to-hyperplane | Chen et al. (2026), Proper Velocity |

## Score form

`HyperboloidFHCNNMLR`, `HyperboloidFGGMLR`, `PVMLR`, `PoincarePPMLR` and `PoincareVQMLR` take
`score_form`, a static choice of how the score is computed. The default, `"direct"`, is
unchanged. Near a hyperplane its logit loses accuracy as `e^(a + |ρ|)` grows, with `a` the
input's scaled radius and `ρ` the hyperplane's scaled offset: `√c · bias` for
`HyperboloidFHCNNMLR` and `PVMLR`, `2√c · bias` for `PoincarePPMLR` and `PoincareVQMLR`, and
`−√c · bias / ‖w‖` for `HyperboloidFGGMLR`, with `w` the kernel column. `"combined"` regroups
the score so that the offset no longer multiplies this error. The gain grows with the offset: for
`HyperboloidFHCNNMLR` in float32 the largest logit error of an input near its hyperplane shrinks
by a factor of 2 to 3 at `|ρ| = 1` and about a thousandfold at `|ρ| = 4`. Choose it for a float32
head whose inputs reach a large `a + |ρ|`, and for a bfloat16 `HyperboloidFHCNNMLR`. As the head
of a ResNet-18, `HyperboloidFHCNNMLR` with `"combined"` adds 1 to 3 % to a training step, and the
other heads add TODO-AUDIT(cost as a share of a ResNet-18 training step on an A100, per head: HyperboloidFGGMLR, PVMLR, PoincarePPMLR).

A `"manifold"` input of `HyperboloidFHCNNMLR` and `HyperboloidFGGMLR` must lie on the hyperboloid
of the `c` passed at call time; a PV point is unconstrained. A ball input to `PoincarePPMLR`
still limits the gain, because the conformal factor is evaluated in float32 from the stored point: the error
keeps growing with the input's radius as `e^a`, as the direct form's does at offset 0. A tangent
input to `PoincarePPMLR` avoids this, since no ball point is formed, and so does
`PoincareVQMLR`, which scores tangent input. `PoincareGaneaMLR` has no `score_form`, although
its score cancels near a far hyperplane in the same way. The Busemann heads have none, because
their score has no hyperplane offset to split off. See
[Hyperplane heads and layers](../../user-guide/numerical-stability/limits-by-layer.md#hyperplane-heads-and-layers).

## Poincaré

`PoincareGaneaMLR` evaluates the Möbius sum in an expanded form that builds no `(B, P, D)`
tensor and never forms the sum as a ball point, so it does not saturate at the ball's ceiling. `PoincarePPMLR` scores `input_space="tangent"` input in closed form.
`PoincareBusemannMLR` initializes `kernel` from a normal with std `in_dim^-0.5`, sets
`log_scale = log‖row‖`, and starts the bias at zero.

!!! note "Differs from the reference"
    `PoincareGaneaMLR` scores with Ganea Eq. 25, which HDRL's `"rs"` mode computes and its default `"standard"` mode does not.
    `PoincareGaneaMLR` and `PoincarePPMLR` draw one plain kernel with std `(2·in_dim·out_dim)^-0.5` and the bias from `N(0, 0.01²)`, where HDRL's Ganea head uses a unit-normal weight and HyperbolicCV's HNN++ head a curvature-dependent weight-norm init (`feat_dim^-0.5/sqrt(c)`), both with a zero bias.
    The library fixes the conformal factor of HELM's copy, `2·(1 - c‖x‖²)`, to `λ_x = 2/(1 - c‖x‖²)`.

::: hyperbolix.nn.PoincareGaneaMLR
    options:
      heading_level: 3

::: hyperbolix.nn.PoincarePPMLR
    options:
      heading_level: 3

::: hyperbolix.nn.PoincareBusemannMLR
    options:
      heading_level: 3

## Hyperboloid

`HyperboloidFGGMLR` is the head of the FGG family (Klis et al. 2026, Eq. 23). It defaults to
`init="mlr"`, a normal with std `sqrt(5/in_dim)`, and `init_bias=0.5`; pair it with a stack of
FGG linear layers. `HyperboloidBusemannMLR` initializes `kernel` from a normal with std
`(in_dim - 1)^-0.5`, sets `log_scale = log‖row‖`, and starts the bias at zero.

!!! note "Differs from the reference"
    `HyperboloidFHCNNMLR` draws its kernel from `N(0, (2·(in_dim - 1)·out_dim)^-1)` and its bias from `N(0, 0.01²)`, where Bdeir et al. draw both from `U(-1/sqrt(in_dim - 1), 1/sqrt(in_dim - 1))`.
    It uses `‖z‖` directly in place of Bdeir et al.'s `sqrt(‖w_s‖² - w_t²)`, which is equal and avoids a cancellation.

::: hyperbolix.nn.HyperboloidFHCNNMLR
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidBusemannMLR
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidFGGMLR
    options:
      heading_level: 3

## Proper Velocity

`PVMLR` (Chen et al. 2026, Thm. 5.2 / Eq. 19) returns the Euclidean signed margin to each PV
hyperplane; feed it to a standard softmax cross-entropy loss. Its kernel is drawn from
`N(0, 1e-2²)` and its bias from `U(-1e-3, 1e-3)`.

::: hyperbolix.nn.PVMLR
    options:
      heading_level: 3

## Example

```python
import jax
from flax import nnx
from hyperbolix.nn import PoincareGaneaMLR
from hyperbolix.manifolds import Poincare

poincare = Poincare()
head = PoincareGaneaMLR(
    in_dim=32, out_dim=10, rngs=nnx.Rngs(0), input_space="manifold", c=1.0
)

x = jax.random.normal(jax.random.PRNGKey(1), (64, 32)) * 0.3
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x, 1.0)
logits = head(x_proj, 1.0)  # (64, 10)
probs = jax.nn.softmax(logits, axis=-1)
```
