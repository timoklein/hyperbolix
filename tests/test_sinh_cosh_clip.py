"""Tail-saturation properties of the shipped ``sinh``/``cosh`` overflow guard and ``v_max`` bounds.

``hyperbolix.utils.math_utils.sinh``/``cosh`` guard against overflow with a hard clip
(``clamp_to``) at ``log(finfo.max)`` rounded down — 88.72 (f32), 709.78 (f64):

  * forward stays finite over the whole real line, saturating past the clamp;
  * ``grad(sinh o clip)`` is finite EVERYWHERE and exactly 0 in the saturated tail — the gradient
    the layers actually propagate is always safe;
  * even under a squaring downstream (where the forward value itself overflows to ``inf``), the
    gradient is exactly 0, because the ``where``-based clamp's VJP is a ``select`` and never
    multiplies the overflowed cotangent by a zero factor;
  * the layers that feed the guard never reach that tail: PLFC/ILNN/Busemann bound their ``sinh``
    input to +-``v_max`` (default 10, hard-capped at construction) << the clamp, so their forward
    and gradient stay finite under extreme inputs.

Run: ``uv run pytest tests/test_sinh_cosh_clip.py -v`` (conftest enables float64).
"""

import math

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.nn import HyperboloidBusemannLinear, HyperboloidILNNConv2D, HyperboloidPLFCLinear, PoincareBusemannLinear
from hyperbolix.utils.math_utils import cosh as hard_cosh
from hyperbolix.utils.math_utils import sinh as hard_sinh

DTYPES = [jnp.float32, jnp.float64]


def _clamp(dtype) -> float:
    """The hyperbolix sinh/cosh overflow bound, ``log(finfo.max)``: 88.72 (f32), 709.78 (f64), up to rounding."""
    return math.log(float(jnp.finfo(dtype).max))


def _grid(dtype, lo, hi, n=4001):
    return jnp.linspace(lo, hi, n, dtype=dtype)


# ==================================================================================================
# 1. The shipped hard-clip guard: finite forward and gradient over the whole real line
# ==================================================================================================
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fn", [hard_sinh, hard_cosh], ids=["sinh", "cosh"])
def test_hard_clip_forward_and_gradient_are_finite_everywhere(dtype, fn):
    """Forward and gradient are finite across the clamp, and the tail gradient is exactly 0."""
    clamp = _clamp(dtype)
    x_full = _grid(dtype, -1.5 * clamp, 1.5 * clamp)

    assert jnp.isfinite(fn(x_full)).all(), "hard-clip forward overflowed"

    g_full = jax.vmap(jax.grad(fn))(x_full)
    assert jnp.isfinite(g_full).all(), "hard-clip sinh/cosh produced a non-finite gradient"
    tail = jnp.abs(x_full) > clamp + 1.0
    assert jnp.all(g_full[tail] == 0.0), "clip must kill the gradient in the saturated tail"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fn", [hard_sinh, hard_cosh], ids=["sinh", "cosh"])
def test_saturated_tail_gradient_is_zero_for_hard_clip(dtype, fn):
    """The saturated tail (|x| >= clamp), including under a squaring downstream op.

    Squaring the saturated value overflows to ``inf`` (f32: 1.7e38**2; f64: 9e307**2), which is what
    the hyperboloid time reconstruction ``sum(w**2)`` would do. The gradient survives anyway: the
    ``where``-based clamp's VJP is a ``select``, so the overflowed ``2*sinh`` cotangent is discarded
    rather than multiplied by a ``0`` factor (which would give ``0 * inf = NaN``).

    This regime is unreachable by the in-scope layers — PLFC/ILNN bound their sinh input to
    +-v_max << clamp — so this pins the guard's worst case, not an operating point.
    """
    clamp = _clamp(dtype)
    x_tail = jnp.array([clamp + 5.0, clamp + 50.0], dtype=dtype)

    assert jnp.isfinite(fn(x_tail)).all()
    assert jnp.all(jnp.isinf(fn(x_tail) ** 2)), "the square is expected to overflow at the clamp"

    g_alone = jax.vmap(jax.grad(fn))(x_tail)
    assert jnp.isfinite(g_alone).all()
    assert jnp.all(g_alone == 0.0)

    g_sq = jax.vmap(jax.grad(lambda a: fn(a) ** 2))(x_tail)
    assert jnp.isfinite(g_sq).all()
    assert jnp.all(g_sq == 0.0)


# ==================================================================================================
# 2. Extreme inputs: the layers that feed the guard stay finite
# ==================================================================================================
@pytest.mark.parametrize("dtype", DTYPES)
def test_plfc_extreme_input_finite_gradient_hard_clip(dtype):
    """PLFC with large inputs + large kernel stays finite (fwd+grad) — the +-v_max guard bounds the
    sinh input so the saturated tail is never reached."""
    c = 1.0
    manifold = Hyperboloid(dtype=dtype)
    in_dim, out_dim, batch = 17, 21, 16
    # Input far from origin (spatial norm 20) + large kernel (pre-PLFC init std=1.0): the worst case.
    xs = jax.random.normal(jax.random.PRNGKey(3), (batch, in_dim - 1), dtype=dtype)
    xs = 20.0 * xs / jnp.linalg.norm(xs, axis=-1, keepdims=True)
    x0 = jnp.sqrt(jnp.sum(xs**2, axis=-1, keepdims=True) + 1.0 / c)
    x = jnp.concatenate([x0, xs], axis=-1)
    layer = HyperboloidPLFCLinear(
        in_dim=in_dim,
        out_dim=out_dim,
        rngs=nnx.Rngs(0),
        init_scale=1.0,
        input_space="manifold",
        init="reference",
        dtype=manifold.dtype,
    )

    def loss_fn(m):
        return jnp.sum(m(x, c=c) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(layer)

    assert jnp.isfinite(loss)
    assert jnp.isfinite(grads.kernel[...]).all()
    assert jnp.isfinite(grads.bias[...]).all()


# ==================================================================================================
# 3. v_max overflow assertion (PLFC/ILNN/Busemann construction guard)
# ==================================================================================================
_V_MAX_LAYERS = {
    "plfc": lambda v_max: HyperboloidPLFCLinear(
        in_dim=8,
        out_dim=8,
        rngs=nnx.Rngs(0),
        v_max=v_max,
        input_space="manifold",
        init="reference",
        init_scale=0.02,
        dtype=jnp.float32,
    ),
    "ilnn": lambda v_max: HyperboloidILNNConv2D(
        in_channels=5, out_channels=7, kernel_size=3, rngs=nnx.Rngs(0), v_max=v_max, input_space="manifold", dtype=jnp.float32
    ),
    "busemann_hyperboloid": lambda v_max: HyperboloidBusemannLinear(
        in_dim=5, out_dim=4, rngs=nnx.Rngs(0), v_max=v_max, input_space="manifold", dtype=jnp.float32
    ),
    "busemann_poincare": lambda v_max: PoincareBusemannLinear(
        in_dim=4, out_dim=4, rngs=nnx.Rngs(0), v_max=v_max, input_space="manifold", dtype=jnp.float32
    ),
}


@pytest.mark.parametrize("make_layer", _V_MAX_LAYERS.values(), ids=_V_MAX_LAYERS.keys())
def test_v_max_overflow_assertion(make_layer):
    """Constructing a layer with a v_max whose single sinh entry overflows float32 when squared raises.

    The check bounds one entry, sinh(v_max) < sqrt(finfo(float32).max) (~1.84e19, v_max ≲ 45.05). It
    does not bound the time reconstruction, which still overflows to inf once
    O·sinh²(v_max)/c > finfo(float32).max (O spatial outputs). The check is plain Python, so it
    gives the same verdict inside ``jax.jit``, where it used to raise ``ConcretizationTypeError``.
    """
    # Safe values construct fine, eagerly and inside jit.
    make_layer(10.0)  # the default
    make_layer(45.0)
    jax.jit(lambda: nnx.state(make_layer(10.0), nnx.Param))()

    # Too-large or NaN v_max is rejected loudly (sinh(50) ≈ 2.6e21 > 1.84e19).
    for v_max in (50.0, 88.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="v_max"):
            make_layer(v_max)
    with pytest.raises(ValueError, match="v_max"):
        jax.jit(lambda: nnx.state(make_layer(50.0), nnx.Param))()
