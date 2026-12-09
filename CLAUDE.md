# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync --locked --dev

# Full suite on all cores: ~9 min on 48 CPU workers, hours single-process (the suite is JAX-compile-heavy)
uv run pytest -n auto

# One file, and its dim-2 float32 slice while iterating
# (the ids spell the dimension as a bare number, e.g. [PoincareBall-c1-2-float32-10])
uv run pytest tests/test_manifolds.py -x -v
uv run pytest tests/test_manifolds.py -k "2-float32"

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
- **Manifolds are plain Python classes** (not `nnx.Module`), instantiated with a dtype (`Poincare(dtype=jnp.float64)`). All manifolds satisfy the `Manifold` protocol in `manifolds/protocol.py`, which types `c` as a scalar. `ProductManifold` takes a per-factor `cs` sequence instead and has no `c` attribute.
- **A manifold's dtype decides.** Every manifold operation computes in, and returns, the dtype the manifold was instantiated with, whatever JAX's type promotion would do with the arguments (a float64 `c` with float32 points, for example). Cast every floating argument at the method boundary (`_cast` for points, `_cast_c` for `c`); an operation whose dtype depends on an argument's dtype is a bug.
- **A seed gives the same weights with and without `jax_enable_x64`.** An init draws with an explicit `dtype`, and its scale is a Python float (`(2.0 / fan_in) ** 0.5`) or is computed on an array of `init_dtype(param_dtype)` (`nn/_helpers.py`), never a JAX op on Python numbers (`jnp.sqrt(2.0 / fan_in)` is float64 under x64 and rounds differently). The same holds for constants in forward code: compute them on an array of `init_dtype(x.dtype)`, then cast the result to the input's dtype; computing a transcendental constant directly in bfloat16/float16 changes half-precision values. `tests/nn/test_dtype_respected_x64.py` checks new sites against a process without x64.
- **Curvature `c` is passed at call time**, never stored on a layer. Trainable curvature is `LearnableCurvature` (`utils/curvature.py`): it lives on the user's `nnx.Module` and returns the (optionally clamped) `c`. (The one exception is the `curvature=` tag on a `ManifoldParam`, which the Riemannian optimizers read; it must match the call-time `c`.)
- **`version_idx`** selects an op variant. Keep it static under JIT (`functools.partial` or `static_argnums`): a traced index compiles every variant into one `lax.switch`.
- **Layers take `manifold_module`** (a manifold instance), never raw functions, and name their parameters `kernel`/`bias`.
- **`ManifoldParam`** (an `nnx.Param` subclass) tags manifold-valued parameters. The Riemannian optimizers in `optim/` detect it and give every other parameter a Euclidean update.
- New hyperboloid layers reuse the shared ops in `nn/hyperboloid_core.py` (`hrc`, `htc`, `lorentz_midpoint`, …).

### Weight initialization

Standard inits (He, Xavier) are too large for hyperbolic layers, and a too-small init freezes a stack without any NaN (the per-layer gain compounds below float32 resolution). Several defaults therefore deviate from their paper's init on purpose, to stay norm-preserving, and each keeps a switch that restores the reference bit-for-bit. Don't revert them to the reference:

- `FGGLinear`/`FGGConv2D`: `reset_params="fan_out"`, `init_bias=0.0`. The Klis et al. 2026 reference (BatchNorm regime) is `reset_params="eye"` (linear) / `"lorentz_kaiming"` (conv) with `init_bias=0.5`.
- `HTCLinear`: fan-in uniform `U(-√(3/in), √(3/in))`. `init_bound=0.02` restores the old init, which froze depth-≥2 stacks.
- `HypConv2DHyperboloidILNN`: fan-out normal (`kernel_init_std=None`). `kernel_init_std=0.02` restores Shi et al. 2026, which was tuned against the LogCat digamma sign bug and collapses to the origin now that the sign is fixed.
- `HypConv2DHyperboloid`: fan-in normal (`reset_params="fan_in"`). `reset_params="uniform"` restores the old default `U(-0.02, 0.02)`, which shrank the feature spread about 0.13× per layer. That old default was not the Bdeir et al. 2023 conv init (`U(-s, s)` with `s = √(2/((C−1)·k²))` for kernel and bias), which has no switch.
- `HypLinearHyperboloidPLFC` keeps the reference `std=0.02`: it has no LogCat.

Full table: `docs/user-guide/nn-layers.md#initialization-scales`.

## Numerics

### Rules

- **Pairwise ops are cancellation-free**, down to the stored point's own rounding or the chart's ceiling. Build new ones from the existing forms, not the textbook ones:
  - the Poincaré `asinh` distance `2·asinh(√c‖x−y‖/√(B_x·B_y))/√c`, `B_x = 1 − c‖x‖²`;
  - the gyration regrouped in `s = x + y`;
  - the hyperboloid primitives (`dist`, `logmap`, `ptransp`, `gyro_difference`, `busemann`), never the literal `minkowski_inner`;
  - `floor_at` on divisors, `safe_sqrt` at zero.

  A layer with tangent input and output computes in closed form from the tangent vector, not through a round trip via a stored ball point.
- **Loud divergence over silent saturation, without extra checks.** Don't map an already non-finite input (an `inf` time coordinate, a point past the float32 manifold) onto a finite, plausible output: a NaN loss is the intended signal. Remove guards whose only job is finiteness on already non-finite input; the MLR `asinh` clamp went for this reason. Loud means *don't hide*, not *detect everything*:
  - add no `isfinite`/`where` conditions just to make failures loud, except in critical training code (the PV layers, the hyperboloid);
  - never add them in the transcendentals: the `math_utils.sinh`/`cosh` clips have too many downstream uses;
  - arithmetic that overflows on its own stays, and is documented.

  Guards that fix real float32 rounding on finite inputs (`floor_at`, `safe_sqrt`) stay.
- **No custom JVPs unless really necessary, and then only on critical training paths** (the hyperboloid, PV). The same holds for benchmark campaigns and ulp-level audits. A model included for completeness (e.g. HalfSpace) gets the cancellation-free formulas that come cheap, plain autodiff, the usual tests and a short docs note.
- **Derivative tests need independent oracles.** A spelling that normalizes a direction or switches branches (`safe_normalize`, `where(r > 0, …)`) can be value-correct yet have a zero or wrong-sign derivative at the origin, at coincident points or at `c = 0`. Float32-vs-float64 tests don't catch it. Test such a site against central finite differences at those inputs. They are reachable: zero-init residual branches, padding, `LearnableCurvature(init_c=0.0, parameterization="identity")`.
- **Geometry dots stay `precision=MATMUL_PRECISION`** (`HIGHEST`): MLR logits, Lorentz midpoints, attention scores, point-to-hyperplane kernels, the FGG product `x @ V`. Their results cancel, and TF32 on Ampere/Hopper costs ~2000× accuracy there. Weight GEMMs on tangent vectors follow the JAX default. The one user-lowerable exception is `LorentzMLA(score_precision=...)`, which covers the two score einsums only (the centroid GEMM stays pinned), default `HIGHEST`; don't add more without the maintainer's call.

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
| Hyperboloid | no fixed radius: float32 error grows as `eps·sinh(a)` (median `dist` error over pairs at distance 1 whose points lie at the same radius: 5e-4 at 12, 6e-2 at 16.6; pairs on one ray do better up to `a ≈ 14`) / much further | the storage floor `eps·sinh(a)/√c`, which reaches 1 at 16.6; computing the float32 time coordinate overflows past `a ≈ 45` |
| Poincaré | 12.65 / 27.73, the same at every `c` (`proj`'s margin is relative) | the ball chart's ceiling. `dist` slot 1 (`VERSION_MOBIUS`) saturates there: 12.637 for a true 14.4, gradient relative error 1.0 |
| Klein | 6.32 / 13.86, at every `c` | half the Poincaré radius, and the floor `eps·cosh²(a)`. The maps into Klein don't project, so call `Klein.proj` after mapping far points in |
| HalfSpace | `inf`/NaN past 88.7 / 709.8 | the floor `≈ 0.4·(eps/2)·cosh(√c·δ)/√c`, where `δ` is the distance to the vertical axis through `e_n/√c` |

A few hyperboloid sites still lose float32 accuracy at large radius, chiefly the GEMM-formed attention scores (`HyperbolicFullAttention`, `LorentzMLA`), the default `"gemm"` centroid of `LorentzMLA` and (since 1.7.0) of `HyperbolicFullAttention`, and the MLR and FGG products at a large hyperplane offset. The full list is in `docs/user-guide/numerical-stability/limits-by-layer.md`.

## Tests

- Fixtures (`tests/conftest.py`): `seed_jax` (enables float64), `rng`, `dtype`, `tolerance`, `manifold_and_c`, `uniform_points`. Tests cover both dtypes, with `atol=4e-3` (f32) and `1e-7` (f64).
- A numerics regression test compares float32 with float64 at the input that failed, and fails on the code before the fix.
- CI runs only the test files listed in the `test-suite` matrix of `.github/workflows/ci.yaml`: add each new test file to an entry.
- A push to `main` and every pull request test the locked dependency versions (a branch without a pull request gets no CI run). The same matrix runs weekly (and on demand from the Actions tab) against the newest versions `pyproject.toml` allows (`uv sync --upgrade --dev`). To reproduce such a failure locally, run that command in a scratch copy of the tree, because it rewrites `uv.lock`.

## Conventions

- Shape suffixes on tensor names, one capital letter per dimension (`logits_BLV`, `hidden_BD`), with a dimension key at the top of each file.
- Flax NNX (v0.12+): `nnx.Optimizer(..., wrt=nnx.Param)`; `optimizer.update(model, grads)`; lists of modules are `nnx.List([...])`.
- Pre-commit runs ruff. It reformats on commit (`x ** 2` → `x**2`), so match the reformatted text in later edits, and it strips unused imports, so add an import together with its first use.

## Pull requests

- Keep PR bodies short (under ~7k characters): one line per change with its main number. The details go to `docs/changelog.md` and the stability guide `docs/user-guide/numerical-stability/`.
