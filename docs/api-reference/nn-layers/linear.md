# Linear Layers

Fully-connected hyperbolic layers across the Poincaré, Hyperboloid, and Proper
Velocity models. For **which** linear layer to pick (defaults, speed/expressiveness
trade-offs) see the [NN Layers guide](../../user-guide/nn-layers.md#linear-fully-connected).

!!! note "Dimension convention and `init_scale`"
    Every dimension argument matches the array's last axis: all Hyperboloid linear layers
    take **ambient** `in_dim = d + 1` and `out_dim = d_out + 1`, while Poincaré and PV
    layers take `in_dim = d` and `out_dim = d_out`. `HyperboloidFHCNNLinear` requires
    `out_dim >= 2` and raises `ValueError` otherwise.

    Across linear layers, `init_scale` controls the kernel initialization scale depending on
    the layer and scheme:

    - the uniform bound or normal standard deviation (`HyperboloidHTCLinear`,
      `HyperboloidPLFCLinear(init="reference")`, `PoincarePPLinear(init="fan_in")`,
      `PVLinear`);
    - the target row norm under `init="row_norm"` (`PoincarePPLinear` default `0.5`,
      `HyperboloidPLFCLinear` default `1.0`).

    On `HyperboloidFHCNNLinear` and `HyperboloidFHNNLinear`, the initial sigmoid `scale`
    parameter is named `init_sigmoid_scale` (default `2.3`) to distinguish it from kernel
    initialization scales.

## Poincaré

`PoincarePPLinear` defaults to `init="row_norm"` (rows of norm `0.5` with uniform
directions), keeping `E[sinh²(√c·r)]` preserved when `in_dim == out_dim`.

!!! note "Differs from the reference"
    `PoincareGaneaLinear` draws its kernel from `N(0, 1/in_dim)` rather than HGCN's Xavier-uniform gain `sqrt(2)`, stores its bias as a `ManifoldParam` initialized `N(0, 0.01²)` (requiring a Riemannian optimizer) rather than a zero tangent vector mapped with `expmap_0`, and omits weight dropout. `PoincarePPLinear` defaults to `init="row_norm"` instead of HELM's `0.5·I` identity init (pass `init="fan_in", init_scale=(2*in_dim*out_dim)**-0.5` to match HELM's random branch) and evaluates the `sinh` lift in log-rescaled form followed by `proj` to prevent float32 overflow. For `PoincareBusemannLinear` (Chen et al. 2026), Hyperbolix applies gyro-bias on the right (`F(x) ⊕ b`), clips `sqrt(c)·u` to `±v_max` (`10.0`) while leaving non-finite logits as NaN, uses an overflow-free `sinh` lift followed by `proj`, and scores `input_space="tangent"` directly from the tangent vector.

::: hyperbolix.nn.PoincareGaneaLinear
    options:
      heading_level: 3

::: hyperbolix.nn.PoincarePPLinear
    options:
      heading_level: 3

::: hyperbolix.nn.PoincareBusemannLinear
    options:
      heading_level: 3

## Hyperboloid

`HyperboloidPLFCLinear` is the point-to-hyperplane Lorentz FC (Shi et al. 2026),
the Lorentz analog of the HNN++ formulation; `HyperboloidBusemannLinear` decides with
point-to-*horosphere* distances. `HyperboloidHTCLinear` is documented here; the
foundational `hyperboloid_htc()` function lives in [Primitives](primitives.md).

- **`HyperboloidFHCNNLinear`**: `init=None` (default) selects `"fan_out"` with
  uniform bound `sqrt(3/(out_dim - 1))` when `normalize=False`, and `"reference"`
  (`U(-0.02, 0.02)`) when `normalize=True`; `out_dim < 2` raises `ValueError`.
- **`HyperboloidFHNNLinear`**: `dropout_rate=None` and `deterministic=False` by
  default (training mode, matching `nnx.Dropout`; call `model.eval()` or pass
  `deterministic=True` at inference).
- **`HyperboloidPLFCLinear`**: defaults to `init="row_norm"` (rows of norm `1.0`).
  This norm-preserving initialization lowers the largest stable learning rate compared
  with `init="reference"` (std `0.02`); if an unnormalized stack diverges at `1e-3`,
  use a smaller learning rate.

!!! note "Differs from the reference"
    `HyperboloidHTCLinear` defaults to uniform bound `sqrt(3/in_dim)` instead of Hypformer's Xavier-uniform `2*sqrt(3/(in_dim + out_dim - 1))` (restore with `init_scale=2*math.sqrt(3/(in_dim + out_dim - 1))`). `HyperboloidFHCNNLinear` defaults to `init="fan_out"` when `normalize=False` instead of Bdeir et al.'s `U(-0.02, 0.02)` (restore with `init="reference"`), always includes a zero-initialized bias, and omits Bdeir et al.'s `+1e-5` inside the `normalize=True` time root so outputs stay on-sheet. `HyperboloidFHNNLinear` uses Chen et al.'s translation-code `U(-0.02, 0.02)` init (time column zeroed), ties the time floor to `1/sqrt(c) + eps` instead of `1.1`, adds an origin fallback for zero spatial norm, and defaults to `dropout_rate=None` (pass `dropout_rate=0.1` to match Chen et al.).

For `HyperboloidPLFCLinear` (Shi et al. 2026), Hyperbolix defaults to `init="row_norm"` (pass `init="reference"` for normal std `0.02`) and clips `sqrt(c)·v` to `±v_max` (`10.0`) while leaving non-finite scores as NaN. For `HyperboloidBusemannLinear` (Chen et al. 2026), gyro-bias is applied on the right (`F(x) ⊕ b`), non-finite logits pass through unclipped, and `input_space="tangent"` scores directly from the tangent vector.

::: hyperbolix.nn.HyperboloidHTCLinear
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidFHCNNLinear
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidFHNNLinear
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidPLFCLinear
    options:
      heading_level: 3

::: hyperbolix.nn.HyperboloidBusemannLinear
    options:
      heading_level: 3

### FGG Linear (Klis et al. 2026)

`HyperboloidFGGLinear` achieves linear (not logarithmic) growth of hyperbolic distance
via the sinh/arcsinh cancellation in the Lorentzian activation chain. It defaults to
`init="fan_out"`, `init_bias=0.0`, and `init_gain=None` — when `use_weight_norm=False`
under `init="fan_out"`, `init_gain=None` resolves to `1` without an activation and
`sqrt(2)` for `jax.nn.relu` (other activations require an explicit `init_gain` and
raise `ValueError` otherwise). Pass `init="eye", init_bias=0.5` for the identity
initialization (and `init_gain=1.0` to override automatic gain). The `x @ V` product
runs at `MATMUL_PRECISION` (`HIGHEST`); see the
[init-scales note](../../user-guide/nn-layers.md#initialization-scales).

::: hyperbolix.nn.HyperboloidFGGLinear
    options:
      heading_level: 3

## Proper Velocity

`PVLinear` implements the PV fully-connected layer from Chen et al. 2026
(Thm. 5.3 / Eq. 22): $y_k = (1/\sqrt{c}) \cdot \sinh(\sqrt{c} \cdot v_k(x))$ where
$v_k(x)$ is the PV multinomial-logistic-regression signed margin. PV is an
unconstrained $\mathbb{R}^n$ model, so inputs and outputs are Euclidean with no
projection step. Hyperbolix initializes the kernel with He scaling `sqrt(2/in_dim)`
(override with `init_scale=1e-2`), initializes the bias from `U(-1e-3, 1e-3)`, and
passes non-finite pre-`sinh` scores through as NaN.

::: hyperbolix.nn.PVLinear
    options:
      heading_level: 3

## Example

```python
import jax
from flax import nnx
from hyperbolix.nn import PoincareGaneaLinear
from hyperbolix.manifolds import Poincare

poincare = Poincare()
layer = PoincareGaneaLinear(
    in_dim=32, out_dim=16, rngs=nnx.Rngs(0), input_space="manifold", c=1.0
)

x = jax.random.normal(jax.random.PRNGKey(1), (10, 32)) * 0.3
x_proj = jax.vmap(poincare.proj, in_axes=(0, None))(x, 1.0)
output = layer(x_proj, 1.0)
print(output.shape)  # (10, 16)
```

See the [NN Layers guide](../../user-guide/nn-layers.md#composition-patterns) for
multi-layer composition patterns (HTC classifier, hybrid CNN + Poincaré head).
