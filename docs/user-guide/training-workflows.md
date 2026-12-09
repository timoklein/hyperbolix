# Training Workflows

A hyperbolic training loop is a standard Flax NNX and Optax loop. The main
differences from Euclidean training are passing curvature at call time,
projecting hand-built inputs when needed, and choosing appropriate
hyperparameters for the manifold.

## Minimal Training Loop

The following classifier trains on synthetic data for 200 steps. Copy, run,
and adapt it to your task.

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

Two details to keep in mind:

- **Curvature is passed at call time**, never stored on a manifold or layer.
  Calls take `c` (and optional `c_out`, which defaults to `c`).
- **Inputs are built as ambient points** with `spatial_to_hyperboloid`
  (Pattern B in
  [Going Euclidean → Manifold](manifolds.md#going-euclidean-manifold)). Use
  `expmap_0` instead when lifting small-norm Euclidean embeddings.

## Hyperparameters That Matter

Most defaults from Euclidean training transfer. Pay attention to these:

| Hyperparameter | Recommendation |
|---|---|
| **Learning rate** | Adam `1e-3` is a reasonable starting point for HTC, HCat, PP, and PV stacks. Use a smaller learning rate for deep Poincaré networks or wide, deep `HyperboloidPLFCLinear` stacks. |
| **Gradient clipping** | Norm-clipping at `1.0` is a safe default when training is noisy, though not always required. |
| **Curvature** | Start with a curvature between 0.1 and 1.0; the best value is problem-dependent, so treat `c` as a hyperparameter or learn it with `LearnableCurvature`. By default `LearnableCurvature` clamps `c` to `[init_c / 10, init_c * 10]`, and a value resting on a bound moves back inside once the loss pulls it inward. |
| **Float precision** | Float32 works for `Hyperboloid` and `ProperVelocity` at modest depths. For high curvature, deep `Poincare` networks, or points near the ball boundary, enable `jax_enable_x64` and pass `dtype=jnp.float64` to manifolds and layers (parameters remain float32 under the default `param_dtype`). See [Precision on GPUs](numerical-stability/precision-on-gpus.md#float64-and-the-x64-mode). |
| **Layer init** | Keep each layer's default (`HyperboloidHTCLinear` uses fan-in uniform, `PoincarePPLinear` and `HyperboloidPLFCLinear` use row-norm init, `HyperboloidFGGLinear` uses fan-out with automatic gain). Standard He/Xavier is too large for most hyperbolic layers, and a fixed small bound can silently freeze deep stacks — see [Initialization Scales](nn-layers.md#initialization-scales). |

## Common Training Failures

| Symptom | Likely cause | Fix |
|---|---|---|
| NaN loss in the first step | Init too large (such as a He/Xavier override) or learning rate too high for a wide/deep stack | Keep each layer's default init and lower the learning rate |
| Stuck at random-chance accuracy (`Poincare`) | Curvature too high — features hit the float32 ball ceiling where gradients vanish | Try a smaller curvature in the 0.1–1.0 range (or learn `c` with per-layer `LearnableCurvature`), enable float64, or switch to `Hyperboloid` |
| Loss explodes after warmup (`Hyperboloid` float32) | Ambient drift or large radii past float32 precision | Call `jax.vmap(manifold.proj, in_axes=(0, None))(x, c)` on hand-built points, bound radii with `HyperboloidGyroRMSNorm`, or switch to float64 |
| Training loss decreases but eval is erratic | Precision or mode mismatch between train and eval | Use the same input and layer `dtype` in both paths and call `model.eval()` for batch-norm / dropout layers |
| Using `riemannian_adam` for Euclidean-weighted layers | Wrong optimizer for `HyperboloidHTCLinear`, `HyperboloidFGGLinear`, `PoincarePPLinear`, or `PVLinear` | Switch to `optax.adam` — see [Optimizers Guide](optimizers.md) |

## See Also

- **[NN Layers Guide](nn-layers.md)** — choosing layers, composition patterns, and channel conventions.
- **[Optimizers Guide](optimizers.md)** — when (rarely) you need Riemannian optimization.
- **[Numerical Stability Guide](numerical-stability/index.md)** — float32 vs. float64 and per-model limits.
- **[Manifolds Guide](manifolds.md)** — manifold operations, curvature workflows, and common pitfalls.
