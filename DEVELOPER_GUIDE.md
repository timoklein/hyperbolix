# Developer Guide

## Setup

```bash
git clone https://github.com/timoklein/hyperbolix.git
cd hyperbolix
uv sync --locked --dev
uv run pre-commit install
```

Source is in `hyperbolix/` (`manifolds/`, `nn/`, `optim/`,
`decomposition/`, `distributions/`, `utils/`), tests in `tests/`, docs in `docs/`.
Update dependencies with `uv lock --upgrade` (or `--upgrade-package jax`), then
`uv sync --locked --dev`.

`main` is the released code; release tags follow `vMAJOR.MINOR.PATCH`. Branch
as `feat/<short-name>` (e.g. `feat/klein-manifold`) or `fix/<short-name>` (e.g.
`fix/float32-stability`). Contributions are welcome as pull requests with tests.

## Checks & tests

Pre-commit hooks (`.pre-commit-config.yaml`) run on staged files:

- Ruff lint (`--fix`, import sorting included: rule `I` in `pyproject.toml`) and Ruff format
- Pyright on `hyperbolix/`
- trailing whitespace, end-of-file, YAML/TOML syntax, merge-conflict markers, large files (>500 KB), file names that differ only in case, debug statements

If a hook fixes files, re-stage and commit again. Don't use `--no-verify`; fix
the underlying problem.

```bash
uv run pre-commit run --all-files   # all hooks on all files (--verbose to debug)
uv run ruff check hyperbolix tests
uv run ruff format hyperbolix tests
uv run pyright hyperbolix           # or one file, e.g. hyperbolix/manifolds/poincare.py; --watch to re-check
```

Pyright is configured in `pyproject.toml` (`[tool.pyright]`, `typeCheckingMode = "basic"`).

```bash
# All tests, on all cores (~9 min on 48 workers; hours single-process)
uv run pytest -n auto

# A directory, a file, one test
uv run pytest tests/nn/
uv run pytest tests/nn/test_hyperboloid_fgg.py
uv run pytest tests/test_manifolds.py::test_dist_properties -v

# Fast slice: dimension 2, float32 only (ids read manifold-curvature-dtype-seed-dimension,
# e.g. [PoincareBall-c1-float32-10-2]; 131 of 729 tests in test_manifolds.py)
uv run pytest tests/test_manifolds.py -k "float32-10-2"
```

Out of memory: use fewer xdist workers (`-n 4`) or the `-k "float32-10-2"` slice.
Passes locally but fails in CI: check `uv lock --check` and `.python-version`
(the Python version CI uses).

### Running the test suite on a GPU

The float32 bounds in the tests are measured on CPU, which CI uses. The suite passes on an A100
too. A few tests cannot hold their CPU bound on a GPU: they take a GPU bound or reference from
the session fixture `on_gpu` (`tests/conftest.py`, true when JAX's default backend is a GPU),
and on CPU every test checks what it checked before. Each GPU bound covers the value measured
on an A100 by a factor of about 1.5 to 2, and the test states both. `grep -rn on_gpu tests/`
lists these tests. Two GPU processes can compile the same program differently under load; the
user guide's page "Precision on GPUs" gives the XLA flag that makes the program independent of
the load. A test that compares two compiled programs bit for bit can therefore fail on a busy GPU
(two did, by 4 ulp and by 9.5e-7): rerun it with that flag, and if it then passes, give it an
`on_gpu` bound.

### The barriers in the Möbius `expmap`

The Poincaré and stereographic `expmap` (`hyperbolix/manifolds/_gyrovector_core.py`) materialize
both Gram-Schmidt passes with `jax.lax.optimization_barrier`, so that every consumer reads one
copy. Without them an A100 recomputed a pass in each fusion, and tiny antiparallel steps from a
base point at the cap left the ball by up to 16 %. Inside a larger jitted program the barriers
change fusion, so results move at rounding level. Keep the barriers when editing `expmap`.

## CI

CI (`.github/workflows/ci.yaml`) runs on pushes to `main` and on pull requests:
Lint (Ruff lint and format check), Type Check (Pyright) and Test (pytest,
parallelized across test suites). All must pass before merging. A branch without
a pull request is not tested; open one (a draft is enough) to run CI on it. The docs build
(`.github/workflows/docs.yml`) runs on pushes to `main` and on pull requests to
`main`, and deploys the site from `main`.

Caching is off: `uv sync --locked --dev` takes about 7 s with or without a cache
(see the comment in `ci.yaml`).

## Conventions

Tensor/array local variables carry **shape suffixes**, one capital letter per
dimension. The dimension key:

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

- Flattened dims get compound suffixes (`x_flat_NC`) and a comment explaining the merge
- `_B1` for `keepdims=True` results; `_P1.T` or `_1P` for transposed broadcasts
- Each file that uses shape suffixes starts with a `Dimension key:` docstring listing its letters

The numerics and weight-initialization rules are in `CLAUDE.md` at the
repository root.

## Extending Hyperbolix

This section covers the three most common contributor tasks: adding a manifold,
adding a neural network layer, and contributing documentation.

### Adding a New Manifold

1. **Implement the `Manifold` protocol** (`hyperbolix/manifolds/protocol.py`)
   on a new class. Required methods, all single-point `(dim,) → scalar` or
   `(dim,) → (dim,)`:
    - `origin`, `proj`, `dist`, `dist_0`
    - `expmap`, `expmap_0`, `logmap`, `logmap_0`
    - `addition`, `gyro_difference`, `scalar_mul`, `retraction`
    - `ptransp`, `ptransp_0`
    - `tangent_inner`, `tangent_norm`, `tangent_proj`
    - `egrad2rgrad`, `is_in_manifold`, `is_in_tangent_space`
    - a `dtype` attribute, `_cast`, and `_cast_c` (inherit from `ManifoldBase` to get
      these and the dtype casting)
2. **Add to exports**: `hyperbolix/manifolds/__init__.py`.
3. **Wire into tests**: extend `manifold_and_c` in `tests/conftest.py` so
   your manifold gets exercised by the shared test suite (parametrized over
   seeds, dtypes, dims, and random curvatures).
4. **Add the manifold-specific test file** under `tests/` covering operations
   not covered by the shared suite (e.g. `tests/test_my_manifold.py`).
5. **Document it**:
    - API reference: add a `:::` autoreference block in
      `docs/api-reference/manifolds.md`.
    - User guide: add a row to the "Choosing a Manifold" decision table in
      `docs/user-guide/manifolds.md` and update its
      `Dimension and Curvature Conventions` section if needed.

Manifolds themselves stay plain, immutable Python classes that store no
curvature — don't add a `c` attribute, a `learnable=True` constructor flag, or
a `_c_raw` parameter to a manifold. Every manifold method takes `c` at call
time (including `Euclidean`). Learnable curvature is a separate concern: attach
a `hyperbolix.utils.curvature.LearnableCurvature` instance (an `nnx.Module`) on
the *caller's* model and pass its output as `c` at call time; no changes to the
manifold class are needed to support it.

### Adding a New NN Layer

1. **Follow the 2.0 dimension convention**: every dimension argument equals the
   last axis of the tensor passed or returned — ambient `d + 1` (time
   coordinate at index 0) for every `Hyperboloid` layer, normalization,
   pooling, and positional encoding, and spatial `d` for all other models
   (`Poincare`, `ProperVelocity`, `Klein`, `HalfSpace`, `Stereographic`,
   `Euclidean`). See [Manifolds Guide § Dimension and Curvature
   Conventions](https://timoklein.github.io/hyperbolix/latest/user-guide/manifolds/#dimension-and-curvature-conventions)
   (`docs/user-guide/manifolds.md#dimension-and-curvature-conventions`).
2. **Use the family's init scale.** Standard He/Xavier is too large for most
   hyperbolic layers; reuse the convention of the closest family (fan-in
   uniform for `HyperboloidHTCLinear`, norm-preserving fan-out normal with
   `init="fan_out"` and automatic `init_gain=None` for FGG —
   `init="eye"`/`"lorentz_kaiming"` restores the older BatchNorm-regime
   reference — `init="row_norm"` for `PoincarePPLinear` and
   `HyperboloidPLFCLinear`, etc.). See
   `docs/user-guide/nn-layers.md#initialization-scales`.
3. **Layer constructor and call conventions**:
    - Make all constructor arguments keyword-only (`def __init__(self, *, ...)`)
      and instantiate or call manifold helpers internally rather than accepting
      a manifold object
    - Accept `dtype: DTypeLike | None = None` (compute and output dtype; `None`
      follows the input dtype), `param_dtype: DTypeLike = jnp.float32`, and
      `rngs: nnx.Rngs`
    - Name trainable params `kernel` and `bias`, and use the unified init
      arguments (`init`, `init_scale`, `init_gain`, `init_bias`, `norm_eps`)
    - Accept `c` at **call time**, never in `__init__` (except the `c` tag
      forwarded to `ManifoldParam`), with call signature `(x, c, ...)` and all
      post-`c` arguments (such as optional `c_out`) keyword-only
4. **Add tests** under `tests/nn/test_<your_layer>.py`, parametrized
   over the standard fixtures (`seed_jax`, `dtype`, `manifold_and_c`).
   Include at minimum: forward shape, JIT compatibility, gradient finite-ness,
   and an init-distribution sanity check.
5. **Export** from `hyperbolix/nn/__init__.py` and add to its `__all__`.
6. **Document it**:
    - API reference: add a `:::` autoreference to the relevant page under
      `docs/api-reference/nn-layers/` (e.g. `linear.md`, `convolutional.md`,
      `regression.md`) — that's a directory of per-family pages, not a
      single file.
    - User guide: add a row to the relevant decision table in
      `docs/user-guide/nn-layers.md`.

## Docs workflow

The docs site is built with MkDocs + Material + mkdocstrings.

```bash
# Once per checkout: vendor MathJax (gitignored)
uv run python scripts/vendor_mathjax.py

# Live-reload local preview
uv run mkdocs serve

# Strict build (matches CI; fails on broken cross-links and warnings)
uv run mkdocs build --strict
```

Where content goes:

- **`docs/user-guide/`**: decision tables, conventions, composition patterns,
  pitfalls; not per-symbol reference.
- **`docs/api-reference/`**: `:::` autoreference blocks, plus a one-paragraph
  intro per new module.
- **`docs/getting-started.md` / `docs/index.md`**: only user-facing features
  (a new manifold counts; an internal refactor doesn't).
- **`docs/changelog.md`**: every feature, breaking change or notable bug fix
  gets an `[Unreleased]` entry under `### Added` / `### Changed` / `### Fixed`.

Run the strict build before pushing docs changes: CI uses the same flag.
