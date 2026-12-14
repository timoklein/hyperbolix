# Training workflows

A hyperbolic training loop is a standard Flax NNX and Optax loop. It differs from Euclidean
training in three ways: the curvature is passed at call time, hand-built inputs may need a
projection onto the manifold, and some hyperparameters need values suited to the manifold.

## Minimal training loop

The following classifier trains on synthetic data for 200 steps. Copy it, run it and adapt it to
your task.

```python
import jax
import jax.numpy as jnp
import optax
from flax import nnx
from hyperbolix.nn import (
    HyperboloidFHCNNMLR,
    HyperboloidHRCLayerNorm,
    HyperboloidHTCLinear,
    spatial_to_hyperboloid,
)


class HTCClassifier(nnx.Module):
    def __init__(self, ambient: int, num_classes: int, *, rngs: nnx.Rngs):
        self.fc1 = HyperboloidHTCLinear(in_dim=ambient, out_dim=ambient, rngs=rngs)
        self.norm = HyperboloidHRCLayerNorm(dim=ambient, rngs=rngs)
        self.fc2 = HyperboloidHTCLinear(in_dim=ambient, out_dim=ambient, rngs=rngs)
        self.head = HyperboloidFHCNNMLR(
            in_dim=ambient,
            out_dim=num_classes,
            input_space="manifold",
            rngs=rngs,
        )

    def __call__(self, x, c=1.0):
        h = self.fc1(x, c)
        h = self.norm(h, c)
        h = self.fc2(h, c)
        return self.head(h, c)


def make_synthetic(key, n, spatial, num_classes, c=1.0):
    k1, k2 = jax.random.split(key)
    feats = jax.random.normal(k1, (n, spatial)) * 0.3
    x = spatial_to_hyperboloid(feats, c)  # constraint lift -> ambient (n, spatial + 1)
    w = jax.random.normal(k2, (spatial, num_classes))
    y = jnp.argmax(feats @ w, axis=-1)
    return x, y


# Setup
spatial, ambient, num_classes = 32, 33, 10
rngs = nnx.Rngs(0)
x, y = make_synthetic(
    jax.random.PRNGKey(42), n=256, spatial=spatial, num_classes=num_classes
)

model = HTCClassifier(ambient=ambient, num_classes=num_classes, rngs=rngs)
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)


def loss_fn(model, x, y):
    return optax.softmax_cross_entropy_with_integer_labels(model(x), y).mean()


@nnx.jit
def train_step(model, optimizer, x, y):
    loss, grads = nnx.value_and_grad(loss_fn)(model, x, y)
    optimizer.update(model, grads)
    return loss


for step in range(200):
    loss = train_step(model, optimizer, x, y)
    if step % 40 == 0:
        print(f"step {step:3d}: loss = {loss:.4f}")
```

The curvature is passed at call time and is never stored on a manifold or a layer. Calls take
`c`, and some also take an optional `c_out`, which defaults to `c`. The inputs are built as
ambient points with `spatial_to_hyperboloid`, pattern B in
[Going Euclidean → manifold](manifolds.md#going-euclidean-manifold). To lift Euclidean
embeddings of small norm, use `expmap_0` instead.

## Hyperparameters that matter

Most defaults from Euclidean training carry over. These need attention:

| Hyperparameter | Recommendation |
|---|---|
| Learning rate | Start with Adam at `1e-3`, and lower the learning rate if the loss diverges. For deep Poincaré networks and wide, deep `HyperboloidPLFCLinear` stacks, start lower. |
| Gradient clipping | Start with gradient-norm clipping at `1.0`. |
| Curvature | Start with a curvature between 0.1 and 1.0. The best value depends on the problem, so treat `c` as a hyperparameter or learn it with `LearnableCurvature`. By default `LearnableCurvature` clamps `c` to `[init_c / 10, init_c * 10]`, and a value on a bound moves back inside once the loss pulls it inward. |
| Float precision | Float32 works for `Hyperboloid` and `ProperVelocity` at modest depths. For high curvature, deep `Poincare` networks or points near the ball's boundary, enable `jax_enable_x64` and pass `dtype=jnp.float64` to manifolds and layers; the parameters stay float32 under the default `param_dtype`. See [Precision on GPUs](numerical-stability/precision-on-gpus.md#float64-and-the-x64-mode). |
| Layer init | Keep each layer's default: fan-in uniform for `HyperboloidHTCLinear`, row norm for `PoincarePPLinear` and `HyperboloidPLFCLinear`, fan-out with an automatic gain for `HyperboloidFGGLinear`. Standard He or Xavier init is too large for most hyperbolic layers, and a fixed small bound can freeze a deep stack without any NaN. See [Initialization scales](nn-layers.md#initialization-scales). |

## Common training failures

| Symptom | Likely cause | Fix |
|---|---|---|
| NaN loss in the first step | an init that is too large, such as a He or Xavier override, or a learning rate too high for a wide, deep stack | keep each layer's default init and lower the learning rate |
| accuracy stuck at chance (`Poincare`) | a curvature so high that features hit the float32 ball ceiling, where the gradients vanish | try a smaller curvature in the range 0.1 to 1.0 or learn `c` per layer with `LearnableCurvature`, enable float64, or switch to `Hyperboloid` |
| the loss explodes after warmup (`Hyperboloid`, float32) | drift off the hyperboloid, or radii past float32 precision | call `jax.vmap(manifold.proj, in_axes=(0, None))(x, c)` on hand-built points, bound the radii with `HyperboloidGyroRMSNorm`, or switch to float64 |
| the training loss decreases but evaluation is erratic | a precision or mode mismatch between training and evaluation | use the same input and layer `dtype` in both, and call `model.eval()` for batch-norm and dropout layers |
| `riemannian_adam` trains layers with Euclidean weights only | the wrong optimizer for `HyperboloidHTCLinear`, `HyperboloidFGGLinear`, `PoincarePPLinear` or `PVLinear`; it adds overhead with no benefit | switch to `optax.adam` (see [Riemannian optimizers](optimizers.md)) |

## See also

- [Neural network layers](nn-layers.md): choosing layers, composition patterns and channel conventions.
- [Riemannian optimizers](optimizers.md): the few cases that need a Riemannian optimizer.
- [Numerical stability](numerical-stability/index.md): float32 or float64, and where each model stops.
- [Manifolds](manifolds.md): manifold operations, curvature, and common pitfalls.
