# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync --locked --dev

# Full suite on all cores: ~9 min on 48 CPU workers, hours single-process (the suite is JAX-compile-heavy)
uv run pytest -n auto

# One file, and its dim-2 float32 slice while iterating
# (ids read manifold-curvature-dtype-seed-dimension, e.g. [PoincareBall-c1-float32-10-2])
uv run pytest tests/test_manifolds.py -x -v
uv run pytest tests/test_manifolds.py -k "float32-10-2"

uv run ruff check hyperbolix tests
uv run ruff format hyperbolix tests
uv run pyright hyperbolix
uv run pre-commit run --all-files
uv run mkdocs build --strict
```

## Verification

- Run the test files that cover the change (manifolds → `test_manifolds.py`, optimizers → `test_optimizers.py`, FGG layers → `nn/test_hyperboloid_fgg.py`). More than one or two files get `-n auto`; never run the full suite single-process.
- When someone else's job holds the GPU, set `JAX_PLATFORMS=cpu`. Nothing else is needed on a GPU box: `tests/conftest.py` already stops the xdist workers from preallocating.
- The suite is expected to pass on an A100 too. The few tests that need a GPU bound or reference take it from the `on_gpu` fixture (`tests/conftest.py`); which ones: `grep -rn on_gpu tests/`; why: `DEVELOPER_GUIDE.md#running-the-test-suite-on-a-gpu`.

## Architecture

Pure JAX on Flax NNX.

- **Manifold ops take single points**, `(dim,) -> scalar` or `(dim,) -> (dim,)`; batch with an explicit `jax.vmap`. NN layers batch internally in `__call__`.
- **Manifolds are plain Python classes** (not `nnx.Module`), instantiated with a dtype (`Poincare(dtype=jnp.float64)`). No manifold stores curvature: `c` is required at call time on every manifold, including `Euclidean`. All single-space manifolds satisfy the `Manifold` protocol in `manifolds/protocol.py`, which types `c` as a scalar. `ProductManifold`'s methods take `c` as a per-factor sequence (`Curvature`) at call time.
- **A manifold's dtype decides.** Every manifold operation computes in, and returns, the dtype the manifold was instantiated with, whatever JAX's type promotion would do with the arguments (a float64 `c` with float32 points, for example). Cast every floating argument at the method boundary (`_cast` for points, `_cast_c` for `c`); an operation whose dtype depends on an argument's dtype is a bug.
- **A seed gives the same weights with and without `jax_enable_x64`.** An init draws with an explicit `dtype`, and its scale is a Python float (`(2.0 / fan_in) ** 0.5`) or is computed on an array of `init_dtype(param_dtype)` (`nn/_helpers.py`), never a JAX op on Python numbers (`jnp.sqrt(2.0 / fan_in)` is float64 under x64 and rounds differently). The same holds for constants in forward code: compute them on an array of `init_dtype(x.dtype)`, then cast the result to the input's dtype; computing a transcendental constant directly in bfloat16/float16 changes half-precision values. `tests/nn/test_dtype_respected_x64.py` checks new sites against a process without x64.
- **Curvature `c` is passed at call time**, never stored on a manifold or a layer. Trainable curvature is `LearnableCurvature` (`utils/curvature.py`): it lives on the user's `nnx.Module` and returns the (optionally clamped) `c`. (The one exception is the `c=` tag on a `ManifoldParam`, which the Riemannian optimizers read; it must match the call-time `c`.)
- **`smoothed: bool = False`** on `Hyperboloid.dist` and `Hyperboloid.dist_0` selects the smoothed distance variant (replaces `version_idx`). Keep it a static Python `bool`; non-bools and tracers raise `TypeError`.
- **Layers live in `hyperbolix.nn`** and take no `manifold_module`. Constructors are keyword-only and accept `dtype: DTypeLike | None = None` (compute/output dtype; `None` follows input dtype); layers with parameters also take `param_dtype: DTypeLike = jnp.float32` and name them `kernel`/`bias`. Every `Hyperboloid` layer uses uniform ambient dimensions (`d + 1`); all other models use spatial `d`. Forward calls take `layer(x, c, ...)` with all post-`c` arguments keyword-only; the exceptions are `HyperboloidResidual(x, y, c)`, `HyperboloidEmbedding(ids, c)`, `HyperboloidRoPE(x, positions, c)` and `HyperboloidMoEGate(x)`, which takes no `c`.
- **`ManifoldParam`** (an `nnx.Param` subclass, tagged via `ManifoldParam(value, manifold=..., c=...)`) marks manifold-valued parameters. The Riemannian optimizers in `optim/` detect it and give every other parameter a Euclidean update.
- New hyperboloid layers reuse the shared ops in `nn/hyperboloid_core.py` (`hyperboloid_hrc`, `hyperboloid_htc`, `hyperboloid_midpoint`, …).
- **Docs references:** 2.0 API migration table in `docs/migration-2.0.md`; 6-page numerical stability guide in `docs/user-guide/numerical-stability/`.

### Weight initialization

Standard inits (He, Xavier) are too large for most hyperbolic layers, and a too-small init freezes a stack without any NaN (the per-layer gain compounds below float32 resolution). Several defaults therefore deviate from their paper's init on purpose, to keep the spread of the features from layer to layer (the radius can still grow slowly: about 0.4 per layer in `HyperboloidHTCLinear` and `HyperboloidFHCNNLinear` stacks without an activation), and each except `HyperboloidFHCNNConv2D` keeps a switch (`init=`, `init_scale=`, `init_gain=`) that restores the reference. Don't revert them to the reference:

- `HyperboloidFGGLinear`/`HyperboloidFGGConv2D`: `init="fan_out"`, `init_bias=0.0`, `init_gain=None`; the automatic gain is `1` without an activation and `√2` with `jax.nn.relu`, divided by the square root of the kernel area in the convolution (under `init="fan_out"` without weight norm, other activations require an explicit `init_gain`). Restore Klis et al. 2026 (BatchNorm regime) with `init="eye"` (linear) / `init="lorentz_kaiming"` (conv) and `init_bias=0.5`.
- `HyperboloidHTCLinear`: fan-in uniform `U(-√(3/in_dim), √(3/in_dim))` (`init_scale=None`). `init_scale=0.02` restores the old fixed bound, which froze depth-≥2 stacks; `init_scale=2 * math.sqrt(3 / (in_dim + out_dim - 1))` restores Hypformer Xavier-uniform. `init="spatial_fan_out"` draws `U(-√(3/(out_dim − 1)), √(3/(out_dim − 1)))` with zero time weights.
- `HyperboloidILNNConv2D`: fan-out normal (`init_scale=None`, `std = √(1/out_spatial)`). `init_scale=0.02` restores Shi et al. 2026, which was tuned against the LogCat digamma sign bug and collapses to the origin now that the sign is fixed.
- `HyperboloidFHCNNConv2D`: fan-in normal `std = √(1/((C−1)·k_h·k_w + 1))`, zero bias. `init="fan_in"` is the only scheme (any other value raises `ValueError`), so neither Bdeir et al. 2024's `U(-s, s)` with `s = √(2/((C−1)·k²))` nor the 1.x default `U(-0.02, 0.02)`, which shrank the spatial spread by a factor of 0.13 to 0.14 per layer, can be selected.
- `HyperboloidPLFCLinear` and `PoincarePPLinear`: `init="row_norm"` (uniformly directed rows of norm `1` on Hyperboloid, `1/2` on Poincaré) to preserve `E[sinh²(√c·r)]`. `HyperboloidPLFCLinear(init="reference")` restores Shi et al. 2026 `std=0.02`; `PoincarePPLinear(init="fan_in", init_scale=(2 * in_dim * out_dim)**-0.5)` restores the van Spengler et al. 2023 random branch. With equal widths, `init="orthogonal"` draws orthogonal rows of the same norm.
- `HyperboloidFHCNNLinear`: `init=None` selects `"fan_out"` (`U(-√(3/(out_dim − 1)), √(3/(out_dim − 1)))`) when `normalize=False` and `"reference"` (`U(-0.02, 0.02)`) when `normalize=True` (`out_dim < 2` raises `ValueError`). `init="spatial_fan_out"` (`normalize=False` only) zeroes the time column of the `"fan_out"` draw.

Full table: `docs/user-guide/nn-layers.md#initialization-scales`.

## Numerics

### Rules

- **Pairwise ops are cancellation-free**, down to the stored point's own rounding or the chart's ceiling. Build new ones from the existing forms, not the textbook ones:
  - the Poincaré `asinh` distance `2·asinh(√c‖x−y‖/√(B_x·B_y))/√c`, `B_x = 1 − c‖x‖²`;
  - the gyration regrouped in `s = x + y`;
  - the hyperboloid primitives (`dist`, `logmap`, `gyro_difference`, `busemann`), never the literal `minkowski_inner`; `ptransp` reads its scale off the same polar frame but, by the maintainer's choice, keeps the 1.5.2 sum, which loses about `eps·cosh(a)` wherever the geodesic passes closer to the origin than `x` (long inward transports, far pairs at a wide angle);
  - `floor_at` on divisors, `safe_sqrt` at zero.

  A layer with tangent input and output computes in closed form from the tangent vector, not through a round trip via a stored ball point.
- **Loud divergence over silent saturation, without extra checks.** Don't map an already non-finite input (an `inf` time coordinate, a point past the float32 manifold) onto a finite, plausible output: a NaN loss is the intended signal. Remove guards whose only job is finiteness on already non-finite input; the MLR `asinh` clamp went for this reason. Loud means *don't hide*, not *detect everything*:
  - add no `isfinite`/`where` conditions just to make failures loud, except in critical training code (the PV layers, the hyperboloid);
  - never add them in the transcendentals: the `math_utils.sinh`/`cosh` clips have too many downstream uses;
  - arithmetic that overflows on its own stays, and is documented.

  Guards that fix real float32 rounding on finite inputs (`floor_at`, `safe_sqrt`) stay.
- **No custom JVPs unless really necessary, and then only on critical training paths** (the hyperboloid, PV). The same holds for benchmark campaigns and ulp-level audits. A model included for completeness (e.g. HalfSpace) gets the cancellation-free formulas that come cheap, plain autodiff, the usual tests and a short docs note.
- **Derivative tests need independent oracles.** A spelling that normalizes a direction or switches branches (`safe_normalize`, `where(r > 0, …)`) can be value-correct yet have a zero or wrong-sign derivative at the origin, at coincident points or at `c = 0`. Float32-vs-float64 tests don't catch it. Test such a site against central finite differences at those inputs. They are reachable: zero-init residual branches, padding, `LearnableCurvature(init_c=0.0, parameterization="identity")`.
- **Geometry dots stay `precision=MATMUL_PRECISION`** (`HIGHEST`): MLR logits, Lorentz midpoints, attention scores, point-to-hyperplane kernels, the FGG product `x @ V`. Their results cancel, and TF32 on Ampere/Hopper costs ~2000× accuracy there. Weight GEMMs on tangent vectors follow the JAX default. The one user-lowerable exception is `HyperboloidMLA(score_precision=...)`, which covers the two score einsums only (the centroid GEMM stays pinned), default `HIGHEST`; don't add more without the maintainer's call.

### Speed against accuracy

- Trade-offs between speed and precision or stability are the maintainer's call, made on measured timings; kernel counts are only a proxy. Put both costs in one table, with a recommendation.
- An accuracy fix that reaches the training regime may cost up to 20 % on relevant workloads: batches up to 2,048 or layers up to 2,048 wide. Sizes far beyond that (10M elements) are not relevant and decide nothing. A fix at ~2× is not worth it in code that gets stacked, where depth multiplies the cost. It can be worth it at an endpoint that runs once per step (the wrapped normal's `log_prob`, for example). A fix for a regime training never reaches becomes a docs paragraph instead.
- Per-PR timing gates (new/old ≤ 1.06 on CPU, ≤ 1.10 on an A100) are soft. A row a few percent over the gate with an accuracy gain is kept and reported, not reworked to pass the number.
- A100 A/A runs have reached 1.11 at B = 4096. Interleave old and new in alternating processes, and read the ratio against an A/A run.
- Keep code that measured no slower, and don't convert a site to a "faster" spelling without a measurement. Never unpin a geometry dot to pass a gate.

### Where each model stops

Pairwise ops hold to the scaled radius `a = √c·d` below (float32 / float64, `c = 1`). Past it the chart cannot represent the point, which is not a bug. Mechanisms and numbers: `docs/user-guide/numerical-stability/limits-by-manifold.md`.

| Model | Good to `a` | Limit |
|---|---|---|
| Hyperboloid | no fixed radius: float32 error grows as `eps·sinh(a)` (median `dist` error over pairs at distance 1 whose points lie at the same radius: 4e-4 at 12, 3e-2 to 6e-2 at 16.6; pairs on one ray can do better on CPU, but not reliably on a GPU: on an A100 a coordinate-axis pair 3.2e-4 apart at `a = 12`, `c = 0.1` returns 0.015, which is inside the storage floor of 0.03 there) / much further | the storage floor `eps·sinh(a)/√c`, which reaches 1 at 16.6; computing the float32 time coordinate overflows past `a ≈ 45` |
| Poincaré | 12.65 / 27.73, the same at every `c` (`proj`'s margin is relative) | the ball chart's ceiling; beyond it points cannot be distinguished from the boundary |
| Klein | 6.32 / 13.86, at every `c` | half the Poincaré radius, and the floor `eps·cosh²(a)`. The maps into Klein don't project, so call `Klein.proj` after mapping far points in |
| HalfSpace | `inf`/NaN past 88.7 / 709.8 | the floor `≈ 0.4·(eps/2)·cosh(√c·δ)/√c`, where `δ` is the distance to the vertical axis through `e_n/√c` |

A few hyperboloid sites still lose float32 accuracy at large radius, chiefly the GEMM-formed attention scores (`HyperboloidFullAttention`, `HyperboloidMLA`), the default `"gemm"` centroid of `HyperboloidMLA` and `HyperboloidFullAttention`, and the MLR and FGG products at a large hyperplane offset (`HyperboloidFHCNNMLR` and `Hyperboloid.compute_mlr` take the opt-in `score_form="combined"`, with which the offset no longer multiplies the error; the stacked hyperplane layers stay on the direct form by default, and `HyperboloidPLFCLinear` and `PoincarePPLinear` take the same opt-in). The full list is in `docs/user-guide/numerical-stability/limits-by-layer.md`.

## Tests

- `tests/conftest.py` enables float64 at import and provides the fixtures `seed_jax` (the seed), `rng`, `dtype`, `tolerance`, `manifold_and_c`, `uniform_points`. Tests cover both dtypes, with `atol=4e-3` (f32) and `1e-7` (f64).
- A numerics regression test compares float32 with float64 at the input that failed, and fails on the code before the fix.
- CI runs only the test files listed in the `test-suite` matrix of `.github/workflows/ci.yaml`: add each new test file to an entry.
- A push to `main` and every pull request test the locked dependency versions (a branch without a pull request gets no CI run). The same matrix runs weekly (and on demand from the Actions tab) twice: against the newest versions `pyproject.toml` allows (`uv sync --upgrade --dev`) and against the oldest (`UV_RESOLUTION=lowest-direct uv sync --upgrade --dev`), so that the floors stay true. To reproduce such a failure locally, run that command in a scratch copy of the tree, because it rewrites `uv.lock`.

## Conventions

- Shape suffixes on tensor names, one capital letter per dimension (`logits_BLV`, `hidden_BD`), with a dimension key at the top of each file.
- Flax NNX (v0.12+): `nnx.Optimizer(..., wrt=nnx.Param)`; `optimizer.update(model, grads)`; lists of modules are `nnx.List([...])`.
- Pre-commit runs ruff. It reformats on commit (`x ** 2` → `x**2`), so match the reformatted text in later edits, and it strips unused imports, so add an import together with its first use.
- Public docstrings (numpy style): a summary line; what the object computes, with its defining formula; the behaviour a user must know, including how it differs from the paper's reference and why; every parameter in 1 to 3 lines; at most one short numerics note with the regime limit, one number and a link to the docs page that has the rest. Write plain code spans, not Sphinx roles (`:func:` renders literally).
- Private helpers: a summary line, the identity the code relies on, and the invariants a maintainer could break unnoticed (why a sum is formed from a difference, why the unselected `jnp.where` branch gets safe values, "do not restore the textbook form"). Comments say why, once; shape comments, dimension keys and one-line regression warnings stay.
- Source files carry no measurement history: no benchmark numbers or timing ratios, machine or cluster names, `logs/` paths, pytest ids or release history ("changed in 2.0", "was X before"). These go to the changelog or the PR.
- Docs pages open with what the reader can do with the page and explain in paragraphs; tables are for lookups, with cells of about 15 words. A number lives on its most specific page and other pages link to it; a timing is one headline sentence where its option is documented, and comparisons with earlier releases appear only in the changelog.
- A number, limit or contract is kept exactly, with its qualifiers (dtype, device, `c`, regime), or dropped: never rounded, generalized or merged into a different claim.

## Pull requests

- Keep PR bodies short (under ~7k characters): one line per change with its main number. The details go to `docs/changelog.md` and the stability guide `docs/user-guide/numerical-stability/`.
