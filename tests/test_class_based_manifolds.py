"""Contract tests for the class-based manifold API: jit, vmap, grad and dtype.

One parametrized matrix (6 manifolds x 4 contracts = 24 items) replaces the 44 near-duplicate
per-manifold tests this file used to hold. The rewrite is driven by the audit finding that the
old file passed unchanged with a 2x-wrong Poincare distance: every assertion in it was a
``dtype ==``, ``shape ==``, ``isfinite`` or ``> 0`` check, so nothing pinned a value.

What each contract now checks:

* jit   — the jitted call equals the eager call (``dist`` to within JIT_DIST_ULPS, the exp and log
          maps to within ULP_TOL — XLA fusion inside jit can differ from eager op-by-op by an ulp or
          two), the distance equals an independent closed form, and a second call with the same
          signature does not retrace (the trace counter of
          ``_counted``); the old tests only called a jitted function twice with different values
          and asserted the two results differed.
* vmap  — the batched call equals a Python loop over the eager call, element for element.
* grad  — gradients are finite, non-zero, and identical to ``value_and_grad``'s.
* dtype — explicitly-``float32`` inputs are cast up by a float64 manifold and explicitly-
          ``float64`` inputs are cast down by a float32 manifold (``tests/conftest.py`` enables
          x64 globally, so without the explicit ``.astype`` the cast path is never exercised),
          and both dtypes agree numerically.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hyperbolix.manifolds._base import ManifoldBase
from hyperbolix.manifolds.euclidean import Euclidean
from hyperbolix.manifolds.halfspace import HalfSpace
from hyperbolix.manifolds.hyperboloid import Hyperboloid
from hyperbolix.manifolds.klein import Klein
from hyperbolix.manifolds.poincare import Poincare
from hyperbolix.manifolds.product import ProductManifold
from hyperbolix.manifolds.proper_velocity import ProperVelocity
from hyperbolix.manifolds.protocol import Manifold
from hyperbolix.manifolds.stereographic import Stereographic
from hyperbolix.nn import frechet_variance

# ---------------------------------------------------------------------------
# Independent distance oracles (NumPy transcriptions of the textbook closed forms).
# They must not call back into hyperbolix: their job is to pin the metric normalization that
# the library's own cross-checks cannot (a factor error shared by dist/logmap is invisible to
# every consistency test in the suite).


def _oracle_euclidean(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """d(x, y) = ‖x - y‖."""
    return float(np.linalg.norm(x - y))


def _oracle_poincare(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """d(x, y) = (1/√c)·arcosh(1 + 2c‖x-y‖² / ((1-c‖x‖²)(1-c‖y‖²)))."""
    num = 2.0 * c * np.sum((x - y) ** 2)
    den = (1.0 - c * np.sum(x**2)) * (1.0 - c * np.sum(y**2))
    return float(np.arccosh(1.0 + num / den) / np.sqrt(c))


def _oracle_hyperboloid(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """d(x, y) = (1/√c)·arcosh(-c·⟨x, y⟩_L), with ⟨x, y⟩_L = -x₀y₀ + x_s·y_s."""
    lorentz = -x[0] * y[0] + float(np.dot(x[1:], y[1:]))
    return float(np.arccosh(-c * lorentz) / np.sqrt(c))


def _oracle_klein(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """d(x, y) = (1/√c)·arcosh((1 - c x·y) / √((1-c‖x‖²)(1-c‖y‖²))) — the Beltrami-Klein ball."""
    num = 1.0 - c * float(np.dot(x, y))
    den = np.sqrt((1.0 - c * np.sum(x**2)) * (1.0 - c * np.sum(y**2)))
    return float(np.arccosh(num / den) / np.sqrt(c))


def _oracle_halfspace(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """d(x, y) = (1/√c)·arcosh(1 + ‖x - y‖²/(2·x_n·y_n)) — the upper half-space, height last."""
    return float(np.arccosh(1.0 + np.sum((x - y) ** 2) / (2.0 * x[-1] * y[-1])) / np.sqrt(c))


def _oracle_pv(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """PV points are the spatial parts of hyperboloid points: lift and use the Lorentz form.

    x ↦ (√(1/c + ‖x‖²), x) satisfies ⟨X, X⟩_L = -1/c, so d_PV(x, y) = d_hyperboloid(X, Y).
    """
    x0 = np.sqrt(1.0 / c + np.sum(x**2))
    y0 = np.sqrt(1.0 / c + np.sum(y**2))
    lorentz = -x0 * y0 + float(np.dot(x, y))
    return float(np.arccosh(-c * lorentz) / np.sqrt(c))


# ---------------------------------------------------------------------------
# Case table


class ManifoldCase(NamedTuple):
    """One manifold under test, with raw (pre-projection) points and a distance oracle."""

    name: str
    make: Callable[[jnp.dtype], object]
    c: float
    x_raw: list[float]
    y_raw: list[float]
    x2_raw: list[float]
    y2_raw: list[float]
    v_raw: list[float]
    oracle: Callable[[np.ndarray, np.ndarray, float], float]


CASES = [
    ManifoldCase(
        name="Euclidean",
        make=lambda dtype: Euclidean(dtype=dtype),
        c=0.0,
        # d = √2 — the old Euclidean "no recompilation" test compared this to the equally
        # translation-invariant d([1,1],[2,2]) and so would have passed for any constant.
        x_raw=[0.0, 0.0],
        y_raw=[1.0, 1.0],
        x2_raw=[1.0, 2.0],
        y2_raw=[3.0, 4.0],
        v_raw=[0.5, 0.5],
        oracle=_oracle_euclidean,
    ),
    ManifoldCase(
        name="PoincareBall",
        make=lambda dtype: Poincare(dtype=dtype),
        c=1.0,
        x_raw=[0.1, 0.2],
        y_raw=[0.3, 0.4],
        x2_raw=[0.15, 0.25],
        y2_raw=[0.35, 0.45],
        v_raw=[0.05, 0.05],
        oracle=_oracle_poincare,
    ),
    ManifoldCase(
        name="Hyperboloid",
        make=lambda dtype: Hyperboloid(dtype=dtype),
        c=1.0,
        x_raw=[1.0, 0.1, 0.2],
        y_raw=[1.0, 0.3, 0.4],
        x2_raw=[1.0, 0.15, 0.25],
        y2_raw=[1.0, 0.35, 0.45],
        v_raw=[0.0, 0.05, 0.05],
        oracle=_oracle_hyperboloid,
    ),
    ManifoldCase(
        name="ProperVelocity",
        make=lambda dtype: ProperVelocity(dtype=dtype),
        c=1.0,
        x_raw=[0.1, 0.2],
        y_raw=[0.3, 0.4],
        x2_raw=[0.15, 0.25],
        y2_raw=[0.35, 0.45],
        v_raw=[0.05, 0.05],
        oracle=_oracle_pv,
    ),
    ManifoldCase(
        name="Klein",
        make=lambda dtype: Klein(dtype=dtype),
        c=1.0,
        x_raw=[0.1, 0.2],
        y_raw=[0.3, 0.4],
        x2_raw=[0.15, 0.25],
        y2_raw=[0.35, 0.45],
        v_raw=[0.05, 0.05],
        oracle=_oracle_klein,
    ),
    ManifoldCase(
        name="HalfSpace",
        make=lambda dtype: HalfSpace(dtype=dtype),
        c=1.0,
        # Last coordinate is the height (> 0); o = (0, 1) at c = 1.
        x_raw=[0.1, 0.5],
        y_raw=[0.3, 0.9],
        x2_raw=[0.15, 0.6],
        y2_raw=[0.35, 1.2],
        v_raw=[0.05, 0.05],
        oracle=_oracle_halfspace,
    ),
]

CASE_IDS = [case.name for case in CASES]

# XLA is free to fuse and reorder float operations inside a jitted trace, which can cost 1 ULP
# against eager op-by-op execution, so the jitted exp and log maps are compared with ULP_TOL (the
# jitted ``dist`` with the tighter JIT_DIST_ULPS below). Both bounds are many orders of magnitude
# tighter than any semantic difference (a dropped factor, a wrong branch) could hide in.
ULP_TOL = {"rtol": 1e-13, "atol": 1e-15}

# Tolerance for "the float64 kernel on float32-rounded inputs matches it on exact inputs" in
# ``test_dtype_policy_casts_inputs_to_manifold_dtype``. The 1e-5 bound this replaces was set by the
# legacy hyperboloid acosh arm (now removed) on an A100; every remaining case measures <= 4.6e-8,
# so 1e-6 is 20x over the largest remaining measured gap.
DTYPE_ROUNDING_RTOL = 1e-6


def _prepare(case: ManifoldCase, dtype: jnp.dtype):
    """Instantiate the manifold and project the raw points/vectors onto it."""
    manifold = case.make(dtype)
    proj = functools.partial(manifold.proj, c=case.c)
    x, y, x2, y2 = (proj(jnp.asarray(raw, dtype=dtype)) for raw in (case.x_raw, case.y_raw, case.x2_raw, case.y2_raw))
    v = manifold.tangent_proj(jnp.asarray(case.v_raw, dtype=dtype), x, case.c)
    return manifold, x, y, x2, y2, v


def _dist_fn(case: ManifoldCase, manifold):
    """The case's ``dist``, taking ``(x, y, c)``."""
    del case
    return manifold.dist


def _counted(fn: Callable) -> tuple[Callable, list[int]]:
    """Return ``(wrapper, traces)``; ``traces`` grows by one entry each time the body is traced.

    This is how "the second call did not recompile" is asserted. ``jitted._cache_size()`` cannot
    express it: jax keeps a single process-global ``PjitFunctionCache(capacity=8192)`` shared by
    every jitted callable, including the ones it builds internally for eager dispatch. Earlier
    tests in the same process can fill it, the freshly inserted entry is then evicted between two
    calls of this function, and ``_cache_size()`` reads 0 for a function that never recompiled —
    so that assertion measured cache residency and test order, not retracing. Counting how often
    the wrapped body runs under tracing is order-independent, and it still fails (counter 2) when
    a genuine retrace happens.
    """
    traces: list[int] = []

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        traces.append(1)
        return fn(*args, **kwargs)

    return wrapper, traces


# ---------------------------------------------------------------------------
# Contracts

# ``dist`` under jit (and jit(vmap)) against eager (and vmap alone), in ulps of the eager value. ULP_TOL's
# rtol=1e-13 is about 640 ulps of the Poincare distance here, so a jit-only change of up to ~640 ulps would pass
# it. Measured largest distance over the six cases, jax 0.12.1: CPU 1 ulp, A100 2 ulps, both for the Poincare ball
# only (its eager distance runs op by op since 2.0 dropped the constant-index ``lax.switch``); 0 for the other five
# on both backends.
JIT_DIST_ULPS = {False: 1, True: 2}


def _assert_within_ulps(got, want, max_ulps: int) -> None:
    """``|got - want| <= max_ulps`` ulps of ``want``, elementwise."""
    got, want = np.asarray(got), np.asarray(want)
    assert np.all(np.abs(got - want) <= max_ulps * np.spacing(np.abs(want))), (got, want, max_ulps)


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_jit_matches_eager_and_reuses_cache(case: ManifoldCase, on_gpu: bool) -> None:
    """Jitted calls must equal eager calls, and must not recompile on the second call."""
    manifold, x, y, x2, y2, v = _prepare(case, jnp.float64)
    dist = _dist_fn(case, manifold)

    # Absolute anchor: the library distance equals an independently transcribed closed form.
    assert float(dist(x, y, case.c)) == pytest.approx(case.oracle(np.asarray(x), np.asarray(y), case.c or 1.0), rel=1e-9)

    counted_dist, dist_traces = _counted(dist)
    dist_jit = jax.jit(counted_dist)
    _assert_within_ulps(dist_jit(x, y, case.c), dist(x, y, case.c), JIT_DIST_ULPS[on_gpu])
    assert len(dist_traces) == 1

    # Second call, same shapes/dtypes/static arguments: must reuse the existing trace.
    _assert_within_ulps(dist_jit(x2, y2, case.c), dist(x2, y2, case.c), JIT_DIST_ULPS[on_gpu])
    assert len(dist_traces) == 1

    expmap_jit = jax.jit(manifold.expmap)
    assert jnp.allclose(expmap_jit(v, x, case.c), manifold.expmap(v, x, case.c), **ULP_TOL)

    logmap_jit = jax.jit(manifold.logmap)
    assert jnp.allclose(logmap_jit(y, x, case.c), manifold.logmap(y, x, case.c), **ULP_TOL)


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_vmap_matches_per_point_loop(case: ManifoldCase, on_gpu: bool) -> None:
    """Batched calls must equal a Python loop over the single-point calls, element for element."""
    manifold, x, y, x2, y2, v = _prepare(case, jnp.float64)
    dist = _dist_fn(case, manifold)

    x_batch = jnp.stack([x, x2])
    y_batch = jnp.stack([y, y2])
    v_batch = jnp.stack([v, v])

    dist_batched = jax.vmap(dist, in_axes=(0, 0, None))(x_batch, y_batch, case.c)
    assert dist_batched.shape == (2,)
    assert jnp.allclose(dist_batched, jnp.stack([dist(x, y, case.c), dist(x2, y2, case.c)]), rtol=0, atol=0)

    expmap_batched = jax.vmap(manifold.expmap, in_axes=(0, 0, None))(v_batch, x_batch, case.c)
    expected = jnp.stack([manifold.expmap(v, x, case.c), manifold.expmap(v, x2, case.c)])
    assert jnp.allclose(expmap_batched, expected, rtol=0, atol=0)

    proj_batched = jax.vmap(manifold.proj, in_axes=(0, None))(x_batch, case.c)
    assert jnp.allclose(proj_batched, jnp.stack([manifold.proj(x, case.c), manifold.proj(x2, case.c)]), rtol=0, atol=0)

    # vmap and jit compose without changing the result beyond XLA fusion rounding (JIT_DIST_ULPS).
    composed = jax.jit(lambda a, b: jax.vmap(dist, in_axes=(0, 0, None))(a, b, case.c))(x_batch, y_batch)
    _assert_within_ulps(composed, dist_batched, JIT_DIST_ULPS[on_gpu])


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_grad_is_finite_nonzero_and_matches_value_and_grad(case: ManifoldCase) -> None:
    """Gradients must flow through the class methods and agree with ``value_and_grad``."""
    manifold, x, y, _, _, v = _prepare(case, jnp.float64)
    dist = _dist_fn(case, manifold)

    def dist_loss(x_raw):
        return dist(manifold.proj(x_raw, case.c), y, case.c)

    grad = jax.grad(dist_loss)(x)
    assert grad.shape == x.shape
    assert grad.dtype == jnp.float64
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.linalg.norm(grad) > 0

    value, grad_pair = jax.value_and_grad(dist_loss)(x)
    assert value.dtype == jnp.float64
    assert jnp.allclose(value, dist_loss(x), rtol=0, atol=0)
    assert jnp.allclose(grad_pair, grad, rtol=0, atol=0)

    def expmap_loss(v_in):
        return jnp.sum(manifold.expmap(v_in, x, case.c) ** 2)

    expmap_grad = jax.grad(expmap_loss)(v)
    assert jnp.all(jnp.isfinite(expmap_grad))
    assert jnp.linalg.norm(expmap_grad) > 0


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_dtype_policy_casts_inputs_to_manifold_dtype(case: ManifoldCase) -> None:
    """The manifold's own dtype wins over the input dtype, in both directions.

    Inputs are built with an explicit ``.astype`` because ``tests/conftest.py`` enables x64
    globally: an unannotated ``jnp.array([0.1, 0.2])`` is float64 here, so a test written that
    way never exercises ``ManifoldBase._cast`` at all (audit A3-03).
    """
    manifold_f64, x64, y64, _, _, _ = _prepare(case, jnp.float64)
    manifold_f32, x32, y32, _, _, _ = _prepare(case, jnp.float32)
    dist_f64 = _dist_fn(case, manifold_f64)
    dist_f32 = _dist_fn(case, manifold_f32)

    assert x32.dtype == jnp.float32 and x64.dtype == jnp.float64

    # float32 inputs into a float64 manifold are promoted.
    d_up = dist_f64(x32, y32, case.c)
    assert d_up.dtype == jnp.float64

    # float64 inputs into a float32 manifold are demoted.
    d_down = dist_f32(x64, y64, case.c)
    assert d_down.dtype == jnp.float32

    # Bound methods keep their own instance's dtype, and the two agree numerically.
    assert jnp.allclose(d_up, d_down, rtol=1e-5)
    # ``d_up`` runs the float64 kernel on float32-rounded inputs, so the gap is input-rounding
    # amplified by the distance formula. The old 1e-5 bound was set by the legacy hyperboloid
    # acosh arm (d = acosh(-c⟨x,y⟩_L)/√c), whose 1/√(u²-1) amplification measured 2.11e-6 on an
    # A100; that arm is gone. Every remaining case in CASES measures ≤ 4.6e-8, so
    # DTYPE_ROUNDING_RTOL = 1e-6 leaves 20x margin. Not re-measured on an A100 in this change --
    # only the largest previously recorded per-case gaps were used.
    # (Derivation and a 20-pair margin check: logs/2026-09-03_test_infra/probe_dtype_policy_bound.py)
    assert jnp.allclose(d_up, dist_f64(x64, y64, case.c), rtol=DTYPE_ROUNDING_RTOL)

    # The same holds under jit, with one compilation per dtype.
    counted_f64, traces_f64 = _counted(dist_f64)
    counted_f32, traces_f32 = _counted(dist_f32)
    dist_f64_jit = jax.jit(counted_f64)
    dist_f32_jit = jax.jit(counted_f32)
    assert dist_f64_jit(x64, y64, case.c).dtype == jnp.float64
    assert dist_f32_jit(x32, y32, case.c).dtype == jnp.float32
    assert len(traces_f64) == 1
    assert len(traces_f32) == 1

    # Re-calling each with its own dtype reuses that trace: still one compilation per dtype.
    assert dist_f64_jit(x64, y64, case.c).dtype == jnp.float64
    assert dist_f32_jit(x32, y32, case.c).dtype == jnp.float32
    assert len(traces_f64) == 1
    assert len(traces_f32) == 1


# ---------------------------------------------------------------------------
# Implicit batching
#
# The documented contract is single-point + explicit ``jax.vmap``, but a number of call sites hand
# these ops a ``(B, dim)`` array directly and rely on the last-axis reductions broadcasting --
# ``tests/nn/test_regression_layers.py::test_linear_then_regression_poincare`` is one, via
# ``Poincare.proj``. Nothing pinned that, so the ``safe_norm`` sweep could turn a whole-array
# reduction (a scalar, which broadcasts against anything) into a last-axis one (shape ``(B,)``,
# which does not) and the breakage surfaced only in an unrelated layer test.
#
# Every op listed here takes exactly one ``(..., dim)`` argument and returns one, so a row of the
# batched call is well defined. The assertion is exact equality with the per-row call, at zero
# tolerance: the batched and single-point traces run the same reductions on the same values.
#
# ``Hyperboloid`` is deliberately absent from ``_BATCHED_OPS``. Its ``proj``/``expmap_0``/
# ``logmap_0`` index the time slot as ``x[1:]``, which on a ``(B, dim+1)`` input slices *rows*;
# they have never accepted an implicitly batched input (on this branch or before it) and the
# batched entry point is the separate ``proj_batch``, which is checked below.

_BATCHED_OPS: dict[str, list[str]] = {
    "Euclidean": ["proj", "expmap_0", "logmap_0", "scalar_mul"],
    "PoincareBall": ["proj", "expmap_0", "logmap_0", "scalar_mul"],
    "ProperVelocity": ["proj", "expmap_0", "logmap_0", "scalar_mul"],
    "Klein": ["proj", "expmap_0", "logmap_0", "scalar_mul"],
    "HalfSpace": ["proj", "expmap_0", "logmap_0", "scalar_mul"],
}


def _apply(manifold, op: str, batch, c: float):
    """Call ``op`` on ``batch`` (a point for proj/logmap_0/scalar_mul, a tangent for expmap_0)."""
    if op == "scalar_mul":
        return manifold.scalar_mul(2.0, batch, c)
    return getattr(manifold, op)(batch, c)


_BATCHED_CASES = [case for case in CASES if case.name in _BATCHED_OPS]


@pytest.mark.parametrize("case", _BATCHED_CASES, ids=[case.name for case in _BATCHED_CASES])
def test_implicitly_batched_call_equals_the_per_row_call(case: ManifoldCase) -> None:
    """A ``(B, dim)`` input to a single-point op must give exactly the per-row single-point result."""
    manifold, x, y, x2, y2, v = _prepare(case, jnp.float64)
    rows = {
        "proj": [x, y, x2, y2],
        "logmap_0": [x, y, x2, y2],
        "scalar_mul": [x, y, x2, y2],
        "expmap_0": [v, v * 2.0, v * 0.5, -v],
    }

    for op in _BATCHED_OPS[case.name]:
        batch = jnp.stack(rows[op])
        got = _apply(manifold, op, batch, case.c)
        expected = jnp.stack([_apply(manifold, op, row, case.c) for row in rows[op]])
        assert got.shape == expected.shape, f"{case.name}.{op}: {got.shape} != {expected.shape}"
        assert jnp.array_equal(got, expected), f"{case.name}.{op} is not row-wise"


def test_hyperboloid_proj_batch_equals_the_per_row_proj() -> None:
    """``Hyperboloid``'s batched projection entry point must equal ``proj`` row by row."""
    case = next(c for c in CASES if c.name == "Hyperboloid")
    manifold, x, y, x2, y2, _ = _prepare(case, jnp.float64)
    batch = jnp.stack([x, y, x2, y2])
    got = manifold.proj_batch(batch, case.c)
    expected = jnp.stack([manifold.proj(row, case.c) for row in batch])
    assert got.shape == expected.shape
    assert jnp.array_equal(got, expected)


# ---------------------------------------------------------------------------
# Output dtype follows the manifold's dtype, whatever the dtype of the points and of ``c``.
#
# With x64 enabled (tests/conftest.py), a float64 0-d ``c`` next to float32 points used to promote
# the result of several ops to float64, because only the points were cast. Every public method
# that takes ``c`` is called here and every inexact output is checked. The methods are found by
# introspection; an argument name the builder below does not know raises, so a new method cannot
# slip through uncovered.
#
# Not covered: methods without a ``c`` argument (``minkowski_inner``, ``embed_spatial_0``), and
# outputs that are not inexact (``is_in_manifold``, ``is_in_tangent_space`` return ``bool``; they
# are still called). ``ProductManifold`` takes a per-factor ``cs`` and is checked by its own tests.

_DTYPE_MANIFOLDS: dict[str, Callable[[jnp.dtype], object]] = {
    "Hyperboloid": lambda dtype: Hyperboloid(dtype=dtype),
    "Poincare": lambda dtype: Poincare(dtype=dtype),
    "ProperVelocity": lambda dtype: ProperVelocity(dtype=dtype),
    "Klein": lambda dtype: Klein(dtype=dtype),
    "HalfSpace": lambda dtype: HalfSpace(dtype=dtype),
    "Stereographic": lambda dtype: Stereographic(dtype=dtype),
    "Euclidean": lambda dtype: Euclidean(dtype=dtype),
}

# Underscore methods that the layers call and that forward ``c``.
_PRIVATE_C_METHODS = ("_compute_mlr_pp_tangent", "_busemann_tangent")

_C_KINDS = {
    "python-float": lambda: 1.0,
    "float32-0d": lambda: jnp.asarray(1.0, dtype=jnp.float32),
    "float64-0d": lambda: jnp.asarray(1.0, dtype=jnp.float64),
}


def _methods_taking_c(manifold: object) -> list[str]:
    names = []
    for name, _ in inspect.getmembers(type(manifold), inspect.isfunction):
        if name.startswith("_") and name not in _PRIVATE_C_METHODS:
            continue
        if "c" in inspect.signature(getattr(manifold, name)).parameters:
            names.append(name)
    return names


def _dtype_test_arguments(manifold, name: str, point_dtype: jnp.dtype) -> dict[str, object]:
    """Build valid-ish arguments (in ``point_dtype``) for every parameter of method ``name``."""
    dim = 4
    rng = np.random.default_rng(0)
    # Tangent vector at the origin; the hyperboloid's time component is zero.
    raw = 0.3 * rng.standard_normal((4, dim))
    if isinstance(manifold, Hyperboloid):
        raw = np.concatenate([np.zeros((4, 1)), raw], axis=1)
    raw = jnp.asarray(raw, dtype=manifold.dtype)
    points = jnp.stack([manifold.expmap_0(row, 1.0) for row in raw[:3]])
    x, y, z = points[0], points[1], points[2]
    tangent = manifold.tangent_proj(raw[3], x, 1.0)
    spatial = jnp.asarray(rng.standard_normal(dim), dtype=manifold.dtype)
    direction = spatial / jnp.linalg.norm(spatial)

    mlr = name in ("compute_mlr", "compute_mlr_pp", "_compute_mlr_pp_tangent")
    busemann = name in ("busemann", "_busemann_tangent")
    in_dim = points.shape[-1]
    z_dim = dim if isinstance(manifold, Hyperboloid) else in_dim  # hyperboloid hyperplanes are spatial
    known: dict[str, object] = {
        "x": x,
        "y": y,
        "z": z,
        "u": tangent,
        "v": tangent,
        "grad": tangent,
        "mu": x,
        "omega": direction,
        "points": points,
        "x_ND": points,
        "weights_N": None,
        "r": 0.7,
        "t": 0.3,
        "dim": dim,
    }
    if mlr:
        known["x"] = points[:2]
        if name == "_compute_mlr_pp_tangent":
            known["v"] = raw[:2]
        known["z"] = jnp.asarray(rng.standard_normal((3, z_dim)), dtype=manifold.dtype)
        known["r"] = jnp.asarray(0.1 * rng.standard_normal((3, 1)), dtype=manifold.dtype)
    if busemann and name == "busemann":
        known["v"] = direction
    if busemann and name == "_busemann_tangent":
        known["v"] = raw[3]  # tangent at the origin
    args = {}
    for param in inspect.signature(getattr(manifold, name)).parameters:
        if param in ("c", "eps", "atol", "smoothed", "score_form"):
            continue  # defaults (``c`` is set by the caller)
        value = known[param]  # KeyError: a new argument name needs a rule above
        if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jnp.inexact):
            value = value.astype(point_dtype)
        args[param] = value
    return args


@pytest.mark.parametrize("c_kind", list(_C_KINDS))
@pytest.mark.parametrize("point_dtype", [jnp.float32, jnp.float64], ids=["points-f32", "points-f64"])
@pytest.mark.parametrize("manifold_dtype", [jnp.float32, jnp.float64], ids=["manifold-f32", "manifold-f64"])
@pytest.mark.parametrize("name", list(_DTYPE_MANIFOLDS))
def test_every_method_returns_the_manifold_dtype(name: str, manifold_dtype, point_dtype, c_kind: str) -> None:
    """Output dtype == ``manifold.dtype`` for every method taking ``c``, for any point and ``c`` dtype."""
    manifold = _DTYPE_MANIFOLDS[name](manifold_dtype)
    c = _C_KINDS[c_kind]()
    methods = _methods_taking_c(manifold)
    assert len(methods) >= 15, methods  # introspection found the API

    wrong = []
    for method in methods:
        args = _dtype_test_arguments(manifold, method, point_dtype)
        out = getattr(manifold, method)(**args, c=c)
        for leaf in jax.tree_util.tree_leaves(out):
            if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.inexact) and jnp.asarray(leaf).dtype != manifold_dtype:
                wrong.append(f"{method}: {jnp.asarray(leaf).dtype}")
    assert not wrong, f"{name}({jnp.dtype(manifold_dtype).name}), points {jnp.dtype(point_dtype).name}, c {c_kind}: {wrong}"


@pytest.mark.parametrize("name", list(_DTYPE_MANIFOLDS))
def test_every_method_casts_numpy_points_to_the_manifold_dtype(name: str) -> None:
    """NumPy float64 points and an ``np.float64`` ``c`` give float32 output on a float32 manifold.

    ``_cast`` used to convert only ``jax.Array``: under x64 a NumPy point stayed float64 and promoted
    the result, and ``Hyperboloid.egrad2rgrad`` / ``HalfSpace.proj`` raised ``AttributeError`` on
    ``.at``. Values must equal the call with the same points as float32 ``jax.Array``.
    """
    manifold = _DTYPE_MANIFOLDS[name](jnp.float32)
    methods = _methods_taking_c(manifold)
    wrong = []
    for method in methods:
        args_jax = _dtype_test_arguments(manifold, method, jnp.float64)
        args_np = {
            k: np.asarray(v, dtype=np.float64) if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact) else v
            for k, v in args_jax.items()
        }
        try:
            out = getattr(manifold, method)(**args_np, c=np.float64(1.0))
        except AttributeError as e:
            wrong.append(f"{method}: raised {e}")
            continue
        expected = getattr(manifold, method)(**args_jax, c=1.0)
        for leaf, ref in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(expected), strict=True):
            leaf = jnp.asarray(leaf)
            if jnp.issubdtype(leaf.dtype, jnp.inexact) and leaf.dtype != jnp.float32:
                wrong.append(f"{method}: {leaf.dtype}")
            elif not np.array_equal(np.asarray(leaf), np.asarray(ref), equal_nan=True):
                wrong.append(f"{method}: values differ from the jax.Array call")
    assert not wrong, f"{name}(float32), NumPy float64 points: {wrong}"


# A user's manifold written for 2.0: every method of the ball except ``sqdist``, which 2.1 added to the protocol.
_BallWithoutSqdist = type("_BallWithoutSqdist", (ManifoldBase,), {k: v for k, v in vars(Poincare).items() if k != "sqdist"})


class _BallWithMigratedSqdist(_BallWithoutSqdist):  # type: ignore[misc, valid-type]
    """The same manifold with the ``sqdist`` of docs/migration-2.0.md."""

    def sqdist(self, x, y, c):
        u = self.logmap(y, x, c)
        return self.tangent_inner(u, u, x, c)


def test_custom_manifold_without_sqdist_fails_only_where_the_migration_guide_says() -> None:
    """It is no ``Manifold``, and ``frechet_variance`` and ``ProductManifold.sqdist`` raise; building the product and its
    other methods work."""
    old = _BallWithoutSqdist(dtype=jnp.float64)
    assert not isinstance(old, Manifold)
    x_D, y_D = jnp.asarray([0.3, -0.2, 0.1]), jnp.asarray([-0.1, 0.4, 0.2])
    with pytest.raises(AttributeError, match="sqdist"):
        frechet_variance(jnp.stack([x_D, y_D]), x_D, old, 1.0)

    product = ProductManifold((old, 3), dtype=jnp.float64)
    expected = float(Poincare(dtype=jnp.float64).dist(x_D, y_D, 1.0))
    np.testing.assert_allclose(float(product.dist(x_D, y_D, [1.0])), expected, rtol=1e-14)
    with pytest.raises(AttributeError, match="sqdist"):
        product.sqdist(x_D, y_D, [1.0])


@pytest.mark.parametrize("pair", ["coincident", "close", "far"])
def test_custom_manifold_with_the_migration_guides_sqdist(pair: str) -> None:
    """The squared length of ``logmap`` has ``Poincare.sqdist``'s value, gradient and Hessian in both points, at a
    coincident pair too, where ``dist ** 2`` has Hessian 0."""
    ball, migrated, c = Poincare(dtype=jnp.float64), _BallWithMigratedSqdist(dtype=jnp.float64), 0.7
    assert isinstance(migrated, Manifold)
    x_D = jnp.asarray([0.3, -0.2, 0.1])
    y_D = {"coincident": x_D, "close": x_D + 1e-4, "far": jnp.asarray([-0.9, 0.5, 0.3])}[pair]

    for order in (lambda f: f, lambda f: jax.grad(f, argnums=(0, 1)), lambda f: jax.hessian(f, argnums=(0, 1))):
        got = jax.tree.leaves(order(migrated.sqdist)(x_D, y_D, c))
        want = jax.tree.leaves(order(ball.sqdist)(x_D, y_D, c))
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(
                np.asarray(g), np.asarray(w), rtol=1e-8, atol=1e-8 * max(1.0, float(jnp.max(jnp.abs(w))))
            )

    if pair == "coincident":
        hess_DD = jax.hessian(migrated.sqdist, argnums=1)(x_D, y_D, c)
        np.testing.assert_allclose(
            np.asarray(hess_DD), 2.0 * float(ball.conformal_factor(x_D, c)[0]) ** 2 * np.eye(3), atol=1e-12
        )
