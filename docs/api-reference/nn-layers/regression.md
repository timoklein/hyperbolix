# Regression & MLR

Single-layer hyperbolic classifiers (multinomial logistic regression heads). For
**which** head to pair with which backbone, see the
[NN Layers guide](../../user-guide/nn-layers.md#regression-classification-head).

Two decision geometries are available: **point-to-hyperplane** heads
(Ganea/Shimizu/Bdeir lineage — the `HypRegression*` and `FGGLorentzMLR` layers) and
**point-to-horosphere** Busemann heads (Chen et al. 2026), whose logits are
$u_k(x) = -\alpha_k B^{v_k}(x) + b_k$ from the closed-form Busemann function
(`Hyperboloid.busemann` / `Poincare.busemann`).

## Poincaré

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

`FGGLorentzMLR` is the FGG-family head (Klis et al. 2026); pair it with an FGG linear
stack.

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

`HypRegressionPV` (Chen et al. 2026, Thm 5.2 / Eq. 19) returns the Euclidean signed
margin to each PV hyperplane — feed to a standard softmax cross-entropy loss.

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
    in_dim=32, out_dim=10, rngs=nnx.Rngs(0), input_space="manifold", c=1.0, dtype=poincare.dtype
)

x = jax.random.normal(jax.random.PRNGKey(1), (64, 32)) * 0.3
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x, 1.0)
logits = head(x_proj, 1.0)  # (64, 10)
probs = jax.nn.softmax(logits, axis=-1)
```
