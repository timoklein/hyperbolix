# Linear Layers

Fully connected hyperbolic layers for the Poincaré, Hyperboloid and Proper Velocity models. For
which linear layer to pick, with its defaults and its trade-offs between speed and
expressiveness, see the [NN Layers guide](../../user-guide/nn-layers.md#linear-fully-connected).

!!! note "Dimension convention and `init_scale`"
    Every dimension argument equals the array's last axis. The Hyperboloid linear layers take
    the ambient widths `in_dim = d + 1` and `out_dim = d_out + 1`; the Poincaré and PV layers
    take `in_dim = d` and `out_dim = d_out`. `HyperboloidFHCNNLinear` requires `out_dim >= 2` and
    raises `ValueError` otherwise.

    What `init_scale` sets depends on the layer and its init scheme:

    | Layer | Init scheme | `init_scale` sets | Default |
    |---|---|---|---|
    | `HyperboloidHTCLinear` | uniform | the bound | `sqrt(3/in_dim)` |
    | `HyperboloidPLFCLinear` | `init="row_norm"` (default) | the row norm | `1.0` |
    | `HyperboloidPLFCLinear` | `init="reference"` | the normal std | `0.02` |
    | `PoincarePPLinear` | `init="row_norm"` (default) | the row norm | `0.5` |
    | `PoincarePPLinear` | `init="fan_in"` | the normal std | fan-in scale |
    | `PVLinear` | normal | the std | `sqrt(2/in_dim)` |

    On `HyperboloidFHCNNLinear` and `HyperboloidFHNNLinear`, the initial sigmoid `scale`
    parameter is named `init_sigmoid_scale` (default `2.3`), to keep it apart from the kernel's
    init scale.

## Poincaré

`PoincarePPLinear` defaults to `init="row_norm"`: rows of norm `0.5` with uniform directions. When
`in_dim == out_dim`, this init preserves `E[sinh²(√c·r)]` of the input radius `r`.
`PoincareBusemannLinear` (Chen et al. 2026) puts its optional gyro bias on the right,
`F(x) ⊕ b` (`use_gyro_bias=True`), and lets a non-finite logit through as NaN. Chen et al.'s
code was not available to compare it against.

!!! note "Differs from the reference: `PoincareGaneaLinear`"
    Its kernel is drawn from `N(0, 1/in_dim)` instead of HGCN's Xavier-uniform with gain `sqrt(2)`.
    Its bias is a ball point (`ManifoldParam`) initialized from `N(0, 0.01²)` and meant for a Riemannian optimizer, where HGCN maps a zero tangent vector with `expmap_0`.
    It has no weight dropout, and no setting restores HGCN's layer.

!!! note "Differs from the reference: `PoincarePPLinear`"
    It defaults to `init="row_norm"` where HELM uses `0.5·I`, which no setting restores; `init="fan_in", init_scale=(2*in_dim*out_dim)**-0.5` gives HELM's random branch.
    HELM's `PoincareMLR` writes the conformal factor as `2(1 - c‖x‖²)` instead of `2/(1 - c‖x‖²)`; the library fixes it, so its outputs differ from HELM's.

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

`HyperboloidPLFCLinear` is the point-to-hyperplane Lorentz fully connected layer of Shi et al.
(2026), the Lorentz analogue of the HNN++ layer. `HyperboloidBusemannLinear` decides with
point-to-horosphere distances instead. `HyperboloidHTCLinear` is documented here; the
underlying function `hyperboloid_htc()` is in [Primitives](primitives.md).

| Layer | Defaults and behavior |
|---|---|
| `HyperboloidHTCLinear` | uniform init with bound `sqrt(3/in_dim)` |
| `HyperboloidFHCNNLinear` | `init=None` selects `"fan_out"` (uniform, bound `sqrt(3/(out_dim - 1))`) under `normalize=False` and `"reference"` (`U(-0.02, 0.02)`) under `normalize=True`; `out_dim < 2` raises `ValueError` |
| `HyperboloidFHNNLinear` | init `U(-0.02, 0.02)` with the time column zero; `dropout_rate=None`; `deterministic=False` is training mode, as in `nnx.Dropout`, so call `model.eval()` or pass `deterministic=True` at inference |
| `HyperboloidPLFCLinear` | `init="row_norm"`, rows of norm `1.0`, or `init="reference"`, a normal with std `0.02`; clips `sqrt(c)·v` to `±v_max` (`10.0`) and lets a non-finite score through as NaN |
| `HyperboloidBusemannLinear` | puts its optional gyro bias on the right (`F(x) ⊕ b`), lets a non-finite logit through as NaN, and scores `input_space="tangent"` directly from the tangent vector |

The norm-preserving `init="row_norm"` of `HyperboloidPLFCLinear` lowers the largest stable
learning rate compared with `init="reference"`. If an unnormalized stack diverges at a learning
rate of `1e-3`, use a smaller one.

!!! note "Differs from the reference: `HyperboloidHTCLinear`"
    Its uniform bound `sqrt(3/in_dim)` replaces Hypformer's Xavier-uniform bound `2*sqrt(3/(in_dim + out_dim - 1))`, which `init_scale=2*math.sqrt(3/(in_dim + out_dim - 1))` restores.

!!! note "Differs from the reference: `HyperboloidFHCNNLinear`"
    Under `normalize=False` it defaults to `init="fan_out"` instead of Bdeir et al.'s `U(-0.02, 0.02)`, which `init="reference"` restores.
    Its bias is always present and starts at zero, where Bdeir et al.'s bias is optional.
    The library fixes the `+1e-5` that Bdeir et al. add inside the `normalize=True` time root, which moves every output off the sheet.

!!! note "Differs from the reference: `HyperboloidFHNNLinear`"
    Chen et al.'s fixed time floor of `1.1` ignores the curvature and gives NaN near the floor for `c` below about `0.83`; the library fixes it with the curvature-tied floor `1/sqrt(c) + eps`.
    It defaults to `dropout_rate=None`, where `dropout_rate=0.1` matches Chen et al.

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

`HyperboloidFGGLinear` makes the hyperbolic distance grow linearly, not logarithmically, through
the cancellation of `sinh` and `arcsinh` in its Lorentzian activation chain. It defaults to
`init="fan_out"`, `init_bias=0.0` and `init_gain=None`. With `use_weight_norm=False` under
`init="fan_out"`, `init_gain=None` resolves to `1` without an activation and to `sqrt(2)` for
`jax.nn.relu`; any other activation needs an explicit `init_gain` and raises `ValueError`
otherwise. Pass `init="eye", init_bias=0.5` for the identity init, and `init_gain=1.0` to
override the automatic gain. The `x @ V` product runs at `MATMUL_PRECISION` (`HIGHEST`). See the
[init-scales note](../../user-guide/nn-layers.md#initialization-scales).

::: hyperbolix.nn.HyperboloidFGGLinear
    options:
      heading_level: 3

## Proper Velocity

`PVLinear` is the PV fully connected layer of Chen et al. 2026 (Thm. 5.3 / Eq. 22):
$y_k = (1/\sqrt{c}) \cdot \sinh(\sqrt{c} \cdot v_k(x))$, where $v_k(x)$ is the signed margin
of the PV multinomial logistic regression. PV is an unconstrained $\mathbb{R}^n$ model, so inputs
and outputs are Euclidean, with no projection step. The kernel is initialized with He scaling
`sqrt(2/in_dim)` (`init_scale=1e-2` overrides it), and the bias is drawn from
`U(-1e-3, 1e-3)`. Non-finite scores before the `sinh` pass through as NaN.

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
