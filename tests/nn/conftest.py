"""Shared input factories and helpers for the ``tests/nn`` suite.

The two Poincaré input builders that were duplicated verbatim across
``test_poincare_batchnorm.py`` and ``test_poincare_conv.py``, and the fresh-process
build of the x64 tests (``x64_build_in_fresh_process``), live here. They are
exposed as fixtures returning the callable (rather than module-level functions)
so nothing about collection or parametrization of the other files changes.

Dimension key:
  N: flattened batch     C: channels (ball dim)
"""

import json
import os
import subprocess
import sys

import jax
import pytest

from hyperbolix.manifolds import Poincare


def _make_poincare_points(key, shape, c, dtype):
    """Random points on the Poincaré ball via expmap_0 of small tangent vectors."""
    manifold = Poincare(dtype=dtype)
    tangent = jax.random.normal(key, shape, dtype=dtype) * 0.1
    if tangent.ndim == 1:
        return manifold.expmap_0(tangent, c)
    flat = tangent.reshape(-1, shape[-1])
    pts = jax.vmap(manifold.expmap_0, in_axes=(0, None))(flat, c)
    return pts.reshape(shape)


def _make_tangent_input(key, shape, dtype):
    """Random tangent-space input (small vectors near the origin)."""
    return jax.random.normal(key, shape, dtype=dtype) * 0.1


@pytest.fixture
def full_float32_matmul():
    """Run the test with ``jax.default_matmul_precision("highest")``.

    On Ampere/Hopper GPUs JAX's default runs float32 matrix products in TF32, about 1e-3 relative.
    The layers' weight GEMMs follow that default by design, so a test that compares a float32
    layer against float64, or one traced form against another, to 1e-5 or tighter measures TF32
    there instead of what it is about. On CPU the setting changes nothing.
    """
    with jax.default_matmul_precision("highest"):
        yield


@pytest.fixture
def make_poincare_points():
    """Factory: ``(key, shape, c, dtype) -> on-ball points of that shape``."""
    return _make_poincare_points


@pytest.fixture
def make_tangent_input():
    """Factory: ``(key, shape, dtype) -> small tangent vectors of that shape``."""
    return _make_tangent_input


# On a GPU the fusion autotuner picks a kernel emitter per process, so two launches of one program can round
# differently: on an A100, seeded `row_norm` inits up to 2 ulp apart in a third of the processes and forward paths up
# to 735 ulp (`lorentz_midpoint` gemm form), with x64 off in both. With the autotuner off, 104 of 104 processes
# agreed bit for bit (`logs/2026-12-11_v2.0-final-pass/STATE.md`). On CPU the flag changes nothing.
_X64_BUILD_XLA_FLAG = "--xla_gpu_experimental_enable_fusion_autotuner=false"


def _x64_build_in_fresh_process(build_source: str, enable_x64: bool) -> dict:
    """``build()`` of ``build_source`` in a new interpreter: ``{name: [dtype, hex values]}``.

    The interpreter runs on the default device (no device is pinned: under ``JAX_PLATFORMS=cuda`` there is no
    CPU backend) with ``JAX_ENABLE_X64`` set as asked and the XLA:GPU fusion autotuner off
    (``_X64_BUILD_XLA_FLAG``). Every value is widened exactly to float64 before ``float.hex``, so equal strings
    mean equal bits in the value's own dtype (bfloat16, float32 or float64; ``-0.0`` and ``0.0`` differ).
    """
    code = build_source + (
        "\nimport json\n"
        "import numpy as np\n"
        "assert jax.config.jax_enable_x64 is ENABLE_X64, jax.config.jax_enable_x64\n"
        "print(json.dumps({k: [str(v.dtype), [float(t).hex() for t in np.asarray(v).astype(np.float64).ravel()]]"
        " for k, v in build().items()}))"
    ).replace("ENABLE_X64", str(enable_x64))
    xla_flags = f"{os.environ.get('XLA_FLAGS', '')} {_X64_BUILD_XLA_FLAG}".strip()
    env = {**os.environ, "JAX_ENABLE_X64": "1" if enable_x64 else "0", "XLA_FLAGS": xla_flags}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.fixture
def x64_build_in_fresh_process():
    """Factory: ``(build_source, enable_x64) -> {name: [dtype, hex values]}``, built in a fresh interpreter.

    For the tests that compare a build with and without x64 bit for bit: both builds run in fresh interpreters
    on the default device with the XLA:GPU fusion autotuner off, so that two launches of one program agree
    bit for bit on a GPU too. ``build_source`` defines ``build() -> {name: array}`` and imports ``jax``.
    """
    return _x64_build_in_fresh_process
