"""Guard-rail tests for the ``hyperbolix`` root package surface (audit A11, E2.2).

Two properties the rest of the suite cannot see, because ``tests/conftest.py`` imports
``hyperbolix`` and enables ``jax_enable_x64`` before any test module is collected:

1. A *fresh* interpreter that does nothing but ``import hyperbolix`` must expose all six
   subpackages as attributes. Before A11 only three were imported at the root; the other
   three appeared as an attribute only after some *other* module happened to import them,
   so ``hyperbolix.distributions`` raised ``AttributeError`` from a clean start while the
   docs examples (which import the submodule first) worked.
2. Importing must not emit ``UserWarning``. ``uniform_poincare`` used to hold its
   Gauss-Legendre tables as module-level ``jnp.array(..., dtype=float64)``, which warns
   three times (and silently truncates to float32) whenever ``jax_enable_x64`` is off —
   i.e. on every plain ``import hyperbolix`` a user makes.

Both run in a subprocess: an in-process check would see the interpreter state that pytest's
own conftest has already established.
"""

from __future__ import annotations

import subprocess
import sys

import hyperbolix

# Every subpackage under ``hyperbolix/`` that ships an ``__init__.py``.
SUBPACKAGES = ("decomposition", "distributions", "manifolds", "nn", "optim", "utils")

# The one non-subpackage name the root deliberately re-exports.
ROOT_SYMBOLS = ("LearnableCurvature",)


def _run_in_fresh_interpreter(code: str, *extra_args: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a clean interpreter (no pytest conftest, x64 off by default)."""
    return subprocess.run(
        [sys.executable, *extra_args, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


def test_root_all_lists_exactly_the_six_subpackages_and_no_layers() -> None:
    """``__all__`` is the six subpackages plus ``LearnableCurvature`` — no stray layer re-exports.

    ``PoincareBatchNorm2D`` used to be re-exported here, alone among ~40 layers and with no
    rule explaining why. Re-adding any single layer at the root fails this test.
    """
    assert set(hyperbolix.__all__) == set(SUBPACKAGES) | set(ROOT_SYMBOLS)
    assert len(hyperbolix.__all__) == len(set(hyperbolix.__all__)), "duplicate entry in __all__"

    # Everything advertised is actually there.
    for name in hyperbolix.__all__:
        assert hasattr(hyperbolix, name), name

    # No layer leaked in via a bare ``from .nn import X``.
    layer_names = set(hyperbolix.nn.__all__)
    assert not (set(hyperbolix.__all__) & layer_names)
    assert not hasattr(hyperbolix, "PoincareBatchNorm2D")


def test_optim_exports_the_optimizer_state_types() -> None:
    """The optimizer state types documented on the Optimizers API page are exported from ``optim``."""
    from hyperbolix.optim import RAdamState, RSGDState

    assert {"RAdamState", "RSGDState"} <= set(hyperbolix.optim.__all__)
    assert hyperbolix.optim.RAdamState is RAdamState
    assert hyperbolix.optim.RSGDState is RSGDState
    # The submodules do not share their names with the optimizer functions the package exports.
    assert callable(hyperbolix.optim.riemannian_adam) and callable(hyperbolix.optim.riemannian_sgd)


def test_nn_all_lists_every_public_layer_and_function_once() -> None:
    """``hyperbolix.nn.__all__`` is complete: every public class and function defined in a public module of
    ``hyperbolix/nn/`` is listed, each entry resolves to the object of that name, and none is listed twice."""
    import importlib
    import inspect
    import pkgutil

    import hyperbolix.nn

    exported = hyperbolix.nn.__all__
    assert len(exported) == len(set(exported)), "duplicate entry in hyperbolix.nn.__all__"
    for name in exported:
        assert hasattr(hyperbolix.nn, name), name
    missing = []
    for info in pkgutil.iter_modules(hyperbolix.nn.__path__, "hyperbolix.nn."):
        if info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            defined_here = getattr(obj, "__module__", None) == info.name
            if not name.startswith("_") and defined_here and (inspect.isclass(obj) or inspect.isfunction(obj)):
                if name not in exported or getattr(hyperbolix.nn, name) is not obj:
                    missing.append(f"{info.name}.{name}")
    assert not missing, missing


def test_version_matches_installed_metadata() -> None:
    """``hyperbolix.__version__`` is the installed distribution's version."""
    from importlib.metadata import version

    assert hyperbolix.__version__ == version("hyperbolix")


def test_fresh_import_exposes_every_subpackage_as_attribute() -> None:
    """``import hyperbolix`` alone makes all six subpackages reachable by attribute."""
    probe = "; ".join(
        [
            "import hyperbolix",
            f"missing = [s for s in {SUBPACKAGES!r} if not hasattr(hyperbolix, s)]",
            "assert not missing, missing",
            "print('ok')",
        ]
    )
    result = _run_in_fresh_interpreter(probe)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "ok" in result.stdout


def test_fresh_import_emits_no_user_warning() -> None:
    """``import hyperbolix`` (and every subpackage it pulls in) is ``UserWarning``-free with x64 off."""
    result = _run_in_fresh_interpreter("import hyperbolix; print('ok')", "-W", "error::UserWarning")
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "ok" in result.stdout


def test_fresh_import_of_distributions_emits_no_user_warning() -> None:
    """The direct ``import hyperbolix.distributions`` path is warning-free too (audit E2.2)."""
    result = _run_in_fresh_interpreter("import hyperbolix.distributions; print('ok')", "-W", "error::UserWarning")
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "ok" in result.stdout
