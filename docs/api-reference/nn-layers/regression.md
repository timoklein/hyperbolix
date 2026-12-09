# Regression & MLR

Single-layer hyperbolic classifiers (multinomial logistic regression heads). For
**which** head to pair with which backbone, see the
[NN Layers guide](../../user-guide/nn-layers.md#regression-classification-head).

Two decision geometries are available: **point-to-hyperplane** heads
(Ganea, Shimizu, Bdeir, Klis, and PV lineages — `PoincareGaneaMLR`, `PoincarePPMLR`,
`HyperboloidFHCNNMLR`, `HyperboloidFGGMLR`, and `PVMLR`) and
**point-to-horosphere** Busemann heads (Chen et al. 2026), whose logits are
$u_k(x) = -\alpha_k B^{v_k}(x) + b_k$ from the closed-form Busemann function
(`Hyperboloid.busemann` / `Poincare.busemann`).

## Poincaré

!!! note "Differs from the reference"
    `PoincareGaneaMLR` scores with Ganea Eq. 25 (parallel-transported kernel and `λ_p`, matching HDRL's `"rs"` mode rather than its `"standard"` default), evaluates the Möbius sum in cancellation-free expanded form without a `(B, P, D)` tensor, and initializes kernel std `(2·in_dim·out_dim)^-0.5` with bias `N(0, 0.01²)` instead of HDRL's unit-normal weight and zero bias. `PoincarePPMLR` uses one plain kernel with std `(2·in_dim·out_dim)^-0.5` and bias `N(0, 0.01²)` (curvature-independent, unlike HyperbolicCV's weight-norm `feat_dim^-0.5/sqrt(c)` init), uses `λ_x = 2/(1 - c‖x‖²)` (fixing the `2·(1 - c‖x‖²)` typo in HELM's copy), and scores `input_space="tangent"` in closed form.

`PoincareBusemannMLR` (Chen et al. 2026) initializes `weight_v` normally with std `in_dim^-0.5`, `log_scale = log‖row‖`, and zero bias.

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

`HyperboloidFGGMLR` is the FGG-family head (Klis et al. 2026, Eq. 23), defaulting to
`init="mlr"` (normal std `sqrt(5/in_dim)`) and `init_bias=0.5`; pair it with an FGG
linear stack. `HyperboloidBusemannMLR` (Chen et al. 2026) initializes `weight_v`
normally with std `(in_dim - 1)^-0.5`, `log_scale = log‖row‖`, and zero bias.

!!! note "Differs from the reference"
    `HyperboloidFHCNNMLR` initializes its kernel from `N(0, (2·(in_dim - 1)·out_dim)^-1)` and bias from `N(0, 0.01²)` instead of Bdeir et al.'s `U(-1/sqrt(in_dim - 1), 1/sqrt(in_dim - 1))`, and uses `‖z‖` directly in place of `sqrt(‖w_s‖² - w_t²)` to avoid cancellation.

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

`PVMLR` (Chen et al. 2026, Thm. 5.2 / Eq. 19) returns the Euclidean signed margin to
each PV hyperplane — feed to a standard softmax cross-entropy loss. Hyperbolix
initializes its kernel from `N(0, 1e-2²)` and its bias from `U(-1e-3, 1e-3)`.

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
