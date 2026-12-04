"""bfloat16 is a supported dtype: ``math_utils`` and every manifold keep it and stay accurate.

Every check runs the bfloat16 code and the float64 code on the same bfloat16-rounded input, so the
difference is the error of the bfloat16 arithmetic alone. It is bounded by a multiple of the
bfloat16 machine epsilon (``2**-7``), relative to ``max(1, |float64 result|)``, with vector norms
over a point's coordinates. The manifold inputs sit at a moderate scaled radius
``a = sqrt|c| * d <= 1.5`` from the origin. There bfloat16 is accurate on every model; further
out, as in float32, the two-point error grows with the radius (``eps * sinh(a)`` on the
hyperboloid), and the bfloat16 ``tanh`` clip below caps the ball models.

Measured on CPU (256 draws per op, ``a`` uniform in ``[0.1, 1.5]``): the worst op is the
spherical Stereographic ``ptransp`` at 5.1 eps, then Hyperboloid ``logmap`` at 4.8 eps,
ProperVelocity ``logmap`` at 4.2 eps and Klein ``expmap`` at 3.8 eps; every other op stays under
3.3 eps. ``math_utils`` stays under 0.9 eps on the domains below.

The bfloat16 ``tanh`` clip. ``math_utils.tanh`` clips its output to ``1 - 10 * eps``, which is
``0.921875`` in bfloat16 (``atanh`` clips its input to the same bound). The ball models' origin
maps run through it, so a bfloat16 ``Poincare.expmap_0`` cannot place a point past
``sqrt(c) * ||x|| = 0.921875``, scaled radius ``2 * atanh(0.921875) = 3.20``, and a bfloat16
``Klein.expmap_0`` stops at ``atanh(0.921875) = 1.60``. Past the clip the radial derivative is 0.
``test_ball_expmap_0_bfloat16_clip`` and ``test_bfloat16_domain_clips`` pin this behaviour. float16 is not supported and is not
tested here.

Dimension key: N points  D point dim (ambient for the hyperboloid)
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds import (
    Euclidean,
    HalfSpace,
    Hyperboloid,
    Klein,
    Poincare,
    ProductManifold,
    ProperVelocity,
    Stereographic,
)
from hyperbolix.utils import math_utils as mu

BF16 = jnp.bfloat16
F64 = jnp.float64
EPS_BF16 = float(jnp.finfo(BF16).eps)  # 2**-7
TANH_CLIP_BF16 = 1.0 - 10.0 * EPS_BF16  # 0.921875, exactly representable in bfloat16

# Error bounds in units of EPS_BF16, above the worst errors measured (module docstring): 0.9 and 5.1.
MATH_UTILS_TOL = 2.0
MANIFOLD_TOL = 8.0
A_MIN, A_MAX = 0.1, 1.5
N, D = 256, 4


def _err_in_eps(out16, out64) -> np.ndarray:
    """Per-point error ``|out16 - out64| / (eps_bf16 * max(1, |out64|))``; norms over the last axis of a vector output."""
    o16 = np.asarray(out16.astype(F64))
    o64 = np.asarray(out64)
    if o64.ndim <= 1:
        o16, o64 = o16[..., None], o64[..., None]
    err = np.linalg.norm(o16 - o64, axis=-1)
    return err / (EPS_BF16 * np.maximum(1.0, np.linalg.norm(o64, axis=-1)))


# --------------------------------------------------------------------------- #
# math_utils
# --------------------------------------------------------------------------- #
def _grid(lo, hi, n=257):
    return jnp.asarray(np.linspace(lo, hi, n), dtype=BF16)


def _vectors(seed, scale=1.0):
    return (jax.random.normal(jax.random.PRNGKey(seed), (N, D), dtype=F64) * scale).astype(BF16)


# name -> (fn of the bfloat16-or-float64 inputs, bfloat16 inputs). Domains stay inside the bfloat16
# clips (test_bfloat16_domain_clips): tanh below atanh(0.921875) = 1.60, atanh below 0.921875, acosh
# from its floor 1 + 10 eps = 1.078125 up.
MATH_UTILS_CASES: dict[str, tuple[Callable, tuple]] = {
    "sinh": (mu.sinh, (_grid(-5.0, 5.0),)),
    "cosh": (mu.cosh, (_grid(-5.0, 5.0),)),
    "tanh": (mu.tanh, (_grid(-1.5, 1.5),)),
    "asinh": (mu.asinh, (_grid(-20.0, 20.0),)),
    "acosh": (mu.acosh, (_grid(1.0 + 10.0 * EPS_BF16, 20.0),)),
    "atanh": (mu.atanh, (_grid(-0.9, 0.9),)),
    "capped_exp": (mu.capped_exp, (_grid(-10.0, 5.0),)),
    # Includes the exact zero, where safe_sqrt's derivative guard acts.
    "safe_sqrt": (mu.safe_sqrt, (_grid(0.0, 10.0),)),
    "floor_at": (lambda x: mu.floor_at(x, 0.1), (_grid(-1.0, 1.0),)),
    "cap_at": (lambda x: mu.cap_at(x, 0.5), (_grid(-1.0, 1.0),)),
    "clamp_to": (lambda x: mu.clamp_to(x, -0.5, 0.5), (_grid(-1.0, 1.0),)),
    "smooth_clamp": (lambda x: mu.smooth_clamp(x, -0.5, 0.5), (_grid(-1.0, 1.0),)),
    "safe_norm": (mu.safe_norm, (_vectors(0),)),
    "safe_normalize": (mu.safe_normalize, (_vectors(1),)),
    "safe_hypot": (mu.safe_hypot, (_grid(-3.0, 3.0), _grid(3.0, -2.0))),
    "safe_hypot_norm": (mu.safe_hypot_norm, (_vectors(2), _vectors(3)[:, 0])),
}


@pytest.mark.parametrize("name", sorted(MATH_UTILS_CASES))
def test_math_utils_keeps_bfloat16(name):
    """Output and gradient stay bfloat16, finite, and within MATH_UTILS_TOL eps of float64."""
    fn, args16 = MATH_UTILS_CASES[name]
    out16 = fn(*args16)
    out64 = fn(*(a.astype(F64) for a in args16))
    assert out16.dtype == BF16, f"{name}: bfloat16 input gave {out16.dtype}"
    assert bool(jnp.isfinite(out16).all())
    err = _err_in_eps(out16, out64)
    assert err.max() <= MATH_UTILS_TOL, f"{name}: error {err.max():.2f} eps"

    grads = jax.grad(lambda *a: jnp.sum(fn(*a).astype(jnp.float32)), argnums=tuple(range(len(args16))))(*args16)
    for g in grads:
        assert g.dtype == BF16
        assert bool(jnp.isfinite(g).all()), f"{name}: non-finite bfloat16 gradient"


def test_bfloat16_domain_clips():
    """The ``10 * eps`` domain margins, measured in bfloat16's eps (known behaviour, kept on purpose).

    ``tanh`` saturates at exactly ``1 - 10 eps = 0.921875`` (``tanh(1.60)``) and ``atanh`` clips its
    input there, which keeps a downstream ``atanh`` off its pole. ``acosh`` floors its input at
    ``1 + 10 eps = 1.078125``, so every input in ``[1, 1.078]`` reads as ``acosh(1.078125) = 0.395``
    (float32: ``1.5e-3``). No library distance goes through ``acosh`` any more; the floor matters only
    to a caller of ``math_utils.acosh`` itself.
    """
    x = jnp.asarray([1.61, 2.0, 8.0, 100.0], dtype=BF16)
    assert TANH_CLIP_BF16 == 0.921875
    np.testing.assert_array_equal(np.asarray(mu.tanh(x), np.float64), TANH_CLIP_BF16)
    np.testing.assert_array_equal(np.asarray(mu.tanh(-x), np.float64), -TANH_CLIP_BF16)
    # atanh(0.99) reads as atanh(0.921875) = 1.6014, rounded to bfloat16.
    clipped = mu.atanh(jnp.asarray([0.95, 0.99], dtype=BF16))
    assert clipped.dtype == BF16
    np.testing.assert_allclose(np.asarray(clipped, np.float64), np.arctanh(TANH_CLIP_BF16), rtol=EPS_BF16)
    floored = mu.acosh(jnp.asarray([1.0, 1.0078125, 1.046875], dtype=BF16))
    assert floored.dtype == BF16
    np.testing.assert_allclose(np.asarray(floored, np.float64), np.arccosh(1.0 + 10.0 * EPS_BF16), rtol=EPS_BF16)


# --------------------------------------------------------------------------- #
# Manifolds
# --------------------------------------------------------------------------- #
# name -> (class, c, ambient). Stereographic covers both signs of the curvature (c = -kappa).
MANIFOLDS = {
    "Euclidean": (Euclidean, 0.0, False),
    "Poincare": (Poincare, 0.7, False),
    "Klein": (Klein, 0.7, False),
    "Hyperboloid": (Hyperboloid, 0.7, True),
    "ProperVelocity": (ProperVelocity, 0.7, False),
    "Stereographic[hyperbolic]": (Stereographic, 0.7, False),
    "Stereographic[spherical]": (Stereographic, -0.7, False),
    "HalfSpace": (HalfSpace, 0.7, False),
}
PRODUCT_FACTORS = ("Hyperboloid", "Poincare")


def _draw(name: str, seed: int):
    """Float64 origin tangents ``v`` and points ``x = expmap_0(v)`` at scaled radius in [A_MIN, A_MAX]."""
    cls, c, ambient = MANIFOLDS[name]
    m64 = cls(dtype=F64)
    k_dir, k_rad = jax.random.split(jax.random.PRNGKey(seed))
    u_ND = jax.random.normal(k_dir, (N, D + 1 if ambient else D), dtype=F64)
    if ambient:
        u_ND = u_ND.at[:, 0].set(0.0)
    u_ND = u_ND / jnp.linalg.norm(u_ND, axis=-1, keepdims=True)
    a_N = jax.random.uniform(k_rad, (N,), dtype=F64, minval=A_MIN, maxval=A_MAX)
    sqrt_c = np.sqrt(abs(c)) if c != 0 else 1.0
    # dist_0 is linear in ||v|| along a ray, whatever the origin metric: rescale to the target radius.
    v_ND = u_ND * (a_N / sqrt_c)[:, None]
    d0_N = jax.vmap(m64.dist_0, in_axes=(0, None))(jax.vmap(m64.expmap_0, in_axes=(0, None))(v_ND, c), c) * sqrt_c
    v_ND = v_ND * (a_N / d0_N)[:, None]
    return v_ND, jax.vmap(m64.expmap_0, in_axes=(0, None))(v_ND, c)


def _setup(name: str):
    """(bfloat16 manifold, float64 manifold, c, draws (v, x, w, y) in float64)."""
    if name == "Product":
        factors = [MANIFOLDS[f] for f in PRODUCT_FACTORS]
        dims = [D + 1 if amb else D for _, _, amb in factors]
        m16 = ProductManifold(*((cls(dtype=BF16), d) for (cls, _, _), d in zip(factors, dims, strict=True)), dtype=BF16)
        m64 = ProductManifold(*((cls(dtype=F64), d) for (cls, _, _), d in zip(factors, dims, strict=True)), dtype=F64)
        c = tuple(fc for _, fc, _ in factors)
        draws = [jnp.concatenate(parts, axis=-1) for parts in zip(*(_draw_pair(f) for f in PRODUCT_FACTORS), strict=True)]
        return m16, m64, c, draws
    cls, c, _ = MANIFOLDS[name]
    return cls(dtype=BF16), cls(dtype=F64), c, _draw_pair(name)


def _draw_pair(name: str):
    v, x = _draw(name, 0)
    w, y = _draw(name, 1)
    return v, x, w, y


OPS = ("proj", "expmap_0", "logmap_0", "dist_0", "expmap", "logmap", "dist", "addition", "ptransp")


def _op_args(op, m64, c, v, x, w, y):
    """Float64 arguments of ``op`` (before rounding to bfloat16)."""
    # A tangent vector at x: the projection of a second draw, halved.
    u_x = jax.vmap(m64.tangent_proj, in_axes=(0, 0, None))(w, x, c) * 0.5
    return {
        "proj": (x,),
        "expmap_0": (v,),
        "logmap_0": (x,),
        "dist_0": (x,),
        "expmap": (u_x, x),
        "logmap": (y, x),
        "dist": (x, y),
        "addition": (x, y),
        "ptransp": (u_x, x, y),
    }[op]


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("name", [*MANIFOLDS, "Product"])
def test_manifold_op_keeps_bfloat16(name, op):
    """A bfloat16 manifold's op returns bfloat16, finite, within MANIFOLD_TOL eps of float64, with finite gradients."""
    m16, m64, c, (v, x, w, y) = _setup(name)
    args64 = _op_args(op, m64, c, v, x, w, y)
    args16 = tuple(a.astype(BF16) for a in args64)
    in_axes = (0,) * len(args16) + (None,)
    out16 = jax.vmap(getattr(m16, op), in_axes=in_axes)(*args16, c)
    out64 = jax.vmap(getattr(m64, op), in_axes=in_axes)(*(a.astype(F64) for a in args16), c)
    assert out16.dtype == BF16, f"{name}.{op}: bfloat16 manifold returned {out16.dtype}"
    assert bool(jnp.isfinite(out16).all())
    err = _err_in_eps(out16, out64)
    assert err.max() <= MANIFOLD_TOL, f"{name}.{op}: error {err.max():.2f} eps (p99 {np.percentile(err, 99):.2f})"

    def loss(*a):
        return jnp.sum(jax.vmap(getattr(m16, op), in_axes=in_axes)(*a, c).astype(jnp.float32))

    grads = jax.grad(loss, argnums=tuple(range(len(args16))))(*args16)
    for g in grads:
        assert g.dtype == BF16
        assert bool(jnp.isfinite(g).all()), f"{name}.{op}: non-finite bfloat16 gradient"


@pytest.mark.parametrize(
    "name, c, scaled_radius_cap",
    [
        ("Poincare", 1.0, 2.0 * np.arctanh(TANH_CLIP_BF16)),
        ("Poincare", 0.5, 2.0 * np.arctanh(TANH_CLIP_BF16)),
        ("Stereographic[hyperbolic]", 1.0, 2.0 * np.arctanh(TANH_CLIP_BF16)),
        ("Klein", 1.0, np.arctanh(TANH_CLIP_BF16)),
    ],
)
def test_ball_expmap_0_bfloat16_clip(name, c, scaled_radius_cap):
    """The bfloat16 ``tanh`` clip caps the ball models' ``expmap_0`` (known behaviour, module docstring).

    A tangent vector aimed past the cap lands at ``sqrt(c) * ||x|| = 0.921875`` (to bfloat16
    rounding of ``1/sqrt(c)``): scaled radius 3.20 on the Poincaré ball and the hyperbolic
    Stereographic model, 1.60 in Klein. The point is finite, ``logmap_0`` maps it back to the cap,
    and the radial derivative there is 0 (to rounding), not NaN.
    """
    cls = MANIFOLDS[name][0]
    m16, m64 = cls(dtype=BF16), cls(dtype=F64)
    sqrt_c = np.sqrt(c)
    u_D = jnp.ones((D,), dtype=F64) / np.sqrt(D)
    a_unit = float(m64.dist_0(m64.expmap_0(u_D, c), c)) * sqrt_c  # scaled radius of the unit tangent
    for target in (4.0, 6.0, 10.0):
        v16 = (u_D * (target / a_unit)).astype(BF16)
        x16 = m16.expmap_0(v16, c)
        assert x16.dtype == BF16
        assert bool(jnp.isfinite(x16).all())
        x64 = x16.astype(F64)
        np.testing.assert_allclose(float(jnp.linalg.norm(x64)) * sqrt_c, TANH_CLIP_BF16, rtol=2 * EPS_BF16)
        a = float(m64.dist_0(x64, c)) * sqrt_c
        assert a == pytest.approx(scaled_radius_cap, rel=0.02), f"{name}: target {target} landed at a = {a:.3f}"
        back = m16.logmap_0(x16, c)
        assert bool(jnp.isfinite(back).all())
        a_back = float(m64.dist_0(m64.expmap_0(back.astype(F64), c), c)) * sqrt_c
        assert a_back == pytest.approx(scaled_radius_cap, rel=0.02)

        def radial(s, v16=v16):
            return jnp.linalg.norm(m16.expmap_0(v16 * s, c).astype(jnp.float32))

        g = jax.grad(radial)(jnp.asarray(1.0, dtype=BF16))
        assert bool(jnp.isfinite(g))
        assert abs(float(g)) * sqrt_c < 0.02, f"{name}: radial derivative {float(g):.4f} past the clip"
