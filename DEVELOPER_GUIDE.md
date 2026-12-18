# Developer Guide

This guide sets up a development checkout and gives the checks, conventions and steps for
adding a manifold, a layer or documentation.

## Setup

```bash
git clone https://github.com/timoklein/hyperbolix.git
cd hyperbolix
uv sync --locked --dev
uv run pre-commit install
```

The source is in `hyperbolix/` (`manifolds/`, `nn/`, `optim/`, `decomposition/`,
`distributions/`, `utils/`), the tests in `tests/`, the docs in `docs/`. Update dependencies with
`uv lock --upgrade` (or `--upgrade-package jax`), then `uv sync --locked --dev`.

`main` is the released code, and release tags follow `vMAJOR.MINOR.PATCH`. Name branches
`feat/<short-name>` (e.g. `feat/klein-manifold`) or `fix/<short-name>` (e.g.
`fix/float32-stability`). Contributions are welcome as pull requests with tests.

## Checks and tests

The pre-commit hooks (`.pre-commit-config.yaml`) run Ruff lint with `--fix` (import sorting
included), Ruff format, Pyright on `hyperbolix/` and the standard file checks on staged files.
If a hook fixes files, stage them again and commit. Do not use `--no-verify`; fix the
underlying problem.

```bash
uv run pre-commit run --all-files   # all hooks on all files (--verbose to debug)
uv run ruff check hyperbolix tests
uv run ruff format hyperbolix tests
uv run pyright hyperbolix           # or one file; --watch to re-check

# All tests, on all cores (~9 min on 48 workers; hours single-process)
uv run pytest -n auto

# A directory, a file, one test
uv run pytest tests/nn/
uv run pytest tests/nn/test_hyperboloid_fgg.py
uv run pytest tests/test_manifolds.py::test_dist_properties -v

# Fast slice: dimension 2, float32 only (ids read manifold-curvature-dtype-seed-dimension,
# e.g. [PoincareBall-c1-float32-10-2])
uv run pytest tests/test_manifolds.py -k "float32-10-2"
```

When the tests run out of memory, use fewer xdist workers (`-n 4`) or the fast slice. When they
pass locally but fail in CI, check `uv lock --check` and `.python-version`, the Python version
CI uses.

### Running the test suite on a GPU

The float32 bounds in the tests are measured on the CPU, which CI uses, and the suite passes on
an A100 too. The few tests that cannot hold their CPU bound on a GPU take a GPU bound or
reference from the session fixture `on_gpu` (`tests/conftest.py`, true when JAX's default
backend is a GPU); `grep -rn on_gpu tests/` lists them. A GPU bound covers the value measured on
an A100 by a factor of about 1.5 to 2, and the test states both. Two GPU processes can compile
the same program differently under load, so a test that compares two compiled programs bit for
bit can fail on a busy GPU. Rerun it with `XLA_FLAGS=--xla_gpu_experimental_enable_fusion_autotuner=false`,
which makes the program independent of the load
([Precision on GPUs](https://timoklein.github.io/hyperbolix/latest/user-guide/numerical-stability/precision-on-gpus/#differences-between-backends-and-processes));
if it then passes, give it an `on_gpu` bound.

### The barriers in the Möbius `expmap`

The Poincaré and stereographic `expmap` (`hyperbolix/manifolds/_gyrovector_core.py`)
materialize both Gram-Schmidt passes with `jax.lax.optimization_barrier`, so that every
consumer reads one copy. Without them an A100 recomputed a pass in each fusion, and tiny
antiparallel steps from a base point at the cap left the ball by up to 16 %. Keep the barriers
when editing `expmap`. Inside a larger jitted program they change fusion, so results move at
rounding level.

## CI

CI (`.github/workflows/ci.yaml`) runs on pushes to `main` and on pull requests: Lint (Ruff lint
and format check), Type Check (Pyright) and Test (pytest, parallelized across test suites). All
must pass before merging. A branch without a pull request is not tested; open one (a draft is
enough) to run CI on it. The docs build (`.github/workflows/docs.yml`) runs on pushes to `main`
and on pull requests to `main`, and deploys the site from `main`.

## Conventions

Tensor and array local variables carry shape suffixes, one capital letter per dimension. Each
file that uses them starts with a `Dimension key:` docstring that lists its letters. The
library's letters:

| Letter | Dimension |
|--------|-----------|
| `B` | batch size |
| `D` | spatial / manifold dimension (`dim`) |
| `A` | ambient dimension (`dim+1`, hyperboloid time+space) |
| `H` | output height |
| `W` | output width |
| `C` | channels |
| `K` | kernel elements (`kh×kw`) |
| `N` | number of points |
| `P` | number of hyperplanes / output classes (MLR `out_dim`) |
| `S` | sequence length |
| `F` | frequency dim (`d//2` in RoPE) |

```python
# poincare_regression.py — MLR forward pass
sub_PBD = addition_fn(p_neg_PD, x, c)            # (P, B, D) from broadcasting
sub_BPD = jnp.transpose(sub_PBD, (1, 0, 2))      # reorder to (B, P, D)

# poincare.py — MLR logits
res_BP = 2 * z_norm_P1.T * signed_dist2hyp_BP  # z_norm.T broadcasts (1, P) over (B, P)
```

A flattened dimension gets a compound suffix (`x_flat_NC`) and a comment that explains the
merge; a `keepdims=True` result ends in `_B1`, a transposed broadcast in `_P1.T` or `_1P`. The
numerics and weight-initialization rules are in `CLAUDE.md` at the repository root.

## Extending Hyperbolix

### Adding a new manifold

1. **Implement the `Manifold` protocol** (`hyperbolix/manifolds/protocol.py`) on a new class.
   The required methods are all single-point, `(dim,) → scalar` or `(dim,) → (dim,)`:
    - `origin`, `proj`, `dist`, `dist_0`, `sqdist` (not `dist ** 2`, whose Hessian is 0 at two
      equal points; without a closed form, the squared length of `logmap`, as in the
      [migration guide](https://timoklein.github.io/hyperbolix/latest/migration-2.0/#from-20-to-21-a-custom-manifold-needs-sqdist))
    - `expmap`, `expmap_0`, `logmap`, `logmap_0`
    - `addition`, `gyro_difference`, `scalar_mul`, `retraction`
    - `ptransp`, `ptransp_0`
    - `tangent_inner`, `tangent_norm`, `tangent_proj`
    - `egrad2rgrad`, `is_in_manifold`, `is_in_tangent_space`
    - a `dtype` attribute, `_cast` and `_cast_c` (inherit from `ManifoldBase` to get these and
      the dtype casting)
2. **Export it** from `hyperbolix/manifolds/__init__.py`.
3. **Add it to the shared tests**: extend `manifold_and_c` in `tests/conftest.py`, which
   parametrizes the shared suite over seeds, dtypes, dimensions and random curvatures.
4. **Test what the shared suite does not cover** in a file of its own, e.g.
   `tests/test_my_manifold.py`.
5. **Document it**: a `:::` block in `docs/api-reference/manifolds.md`, and a row in the
   "Choosing a manifold" table of `docs/user-guide/manifolds.md` (update its "Dimension and
   curvature conventions" section if needed).

A manifold stays a plain, immutable Python class that stores no curvature: do not add a `c`
attribute, a `learnable=True` constructor flag or a `_c_raw` parameter. Every method takes `c`
at call time, `Euclidean` included. A learnable curvature needs no change to the manifold: the
caller's model holds a `LearnableCurvature` (an `nnx.Module`) and passes its output as `c`.

### Adding a new layer

1. **Follow the dimension convention**: every dimension argument equals the last axis of the
   tensor passed or returned. That is the ambient `d + 1` (time coordinate at index 0) for every
   `Hyperboloid` layer, normalization, pooling and positional encoding, and the spatial `d` for
   all other models. See
   [Dimension and curvature conventions](https://timoklein.github.io/hyperbolix/latest/user-guide/manifolds/#dimension-and-curvature-conventions)
   (`docs/user-guide/manifolds.md#dimension-and-curvature-conventions`).
2. **Use the init scale of the closest layer family.** Standard He or Xavier init is too large
   for most hyperbolic layers. The families use fan-in uniform (`HyperboloidHTCLinear`),
   norm-preserving fan-out normal with `init="fan_out"` and the automatic `init_gain=None` (FGG,
   where `init="eye"` or `"lorentz_kaiming"` restores the older BatchNorm-regime reference), and
   `init="row_norm"` (`PoincarePPLinear`, `HyperboloidPLFCLinear`). See
   `docs/user-guide/nn-layers.md#initialization-scales`.
3. **Follow the constructor and call conventions**:
    - all constructor arguments keyword-only (`def __init__(self, *, ...)`); the layer builds
      the manifold helpers it needs instead of accepting a manifold object;
    - `dtype: DTypeLike | None = None` (compute and output dtype; `None` follows the input),
      `param_dtype: DTypeLike = jnp.float32` and `rngs: nnx.Rngs`;
    - trainable parameters named `kernel` and `bias`, and the shared init arguments `init`,
      `init_scale`, `init_gain`, `init_bias` and `norm_eps`;
    - `c` at call time, never in `__init__` (except the `c` tag forwarded to `ManifoldParam`),
      with the call signature `(x, c, ...)` and every argument after `c` (such as an optional
      `c_out`) keyword-only.
4. **Add tests** in `tests/nn/test_<your_layer>.py`, parametrized over the standard fixtures
   (`seed_jax`, `dtype`, `manifold_and_c`): at least the forward shape, JIT compatibility,
   finite gradients and a check of the init distribution.
5. **Export it** from `hyperbolix/nn/__init__.py` and add it to `__all__`.
6. **Document it**: a `:::` block on the page of its family under `docs/api-reference/nn-layers/`
   (`linear.md`, `convolutional.md`, `regression.md`, ...), and a row in the decision table of
   `docs/user-guide/nn-layers.md`.

## Docs workflow

The docs site is built with MkDocs, Material and mkdocstrings.

```bash
# Once per checkout: vendor MathJax (gitignored)
uv run python scripts/vendor_mathjax.py

# Live-reload local preview
uv run mkdocs serve

# Strict build (as in CI; fails on broken cross-links and warnings)
uv run mkdocs build --strict
```

The user guide (`docs/user-guide/`) holds decision tables, conventions, composition patterns
and pitfalls; the API reference (`docs/api-reference/`) holds the `:::` blocks and a
one-paragraph introduction per module. `docs/getting-started.md` and `docs/index.md` list only
user-facing features. Every feature, breaking change or notable bug fix gets an `[Unreleased]`
entry in `docs/changelog.md` under `### Added`, `### Changed` or `### Fixed`.
