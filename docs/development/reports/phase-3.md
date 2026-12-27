# Phase 3 completion report: interim solvers, `m.solve()` in Rust

**Date:** 2026-11-22 · **Status:** IMODE 1 and 3 solve end to end through GEKKO; interim track
(ADR-0007) complete. Open: P2-R verification baseline, Ctrl-C during a solve.

## Headline: drop-in rate

> **Correction (P2-R, 2026-11-22):** the harness below counted models by `id()`, which CPython
> reuses, so models built in a loop were lost. With a serial number instead, the same Phase 3
> solver verifies **175 of 210** in-scope models (83%). The table is kept as first reported.
> Current figures: [Phase 4 report](phase-4.md).

Measured on the upstream GEKKO 1.3.3 examples, run in the P1-4a sandbox (fully in-process),
through the Rust solver. A model counts only if the solve converged **and** an independent check
passed (feasibility from the model, stationarity from finite differences with multipliers
re-fitted by sign-constrained least squares; not the solver's own numbers).

| Measure | Models | Share |
|---|---|---|
| In scope (IMODE 1 or 3) | 107 | |
| **Verified drop-in** (`remote=False` / no APOPT option strings assumed) | **78** | **73%** |
| Verified drop-in, strict (no setup change at all) | 71 | 66% |
| Blocked by an unsupported feature (raised before solving) | 15 | 14% |
| Not converged (failure status, never reported as success) | 14 | 13% |

- 65 of the 107 models are **one** nonconvex problem in `Global_Optimization.ipynb`, solved from
  a 4×4×4 grid of starting points (64 threaded solves plus one): 51 verified, and **all 14
  failures** (`line_search_failed` from poor starting points, many on the bound x = 0; needs the
  Phase 4 restoration phase).
- The other 42 models: 15 blocked (connections 9, integer 5, `m.sum`/other objects, compounds,
  one derivative), and **all 27 that compile are verified**.
- Per-model table: [drop-in.md](../../compatibility/drop-in.md). Reproducible: three consecutive
  runs produced byte-identical files after fixing three sources of run-to-run variation in the
  harness (unseeded RNGs; a solve cap checked without a lock while 64 threads raced past it; and
  results written before an example's last worker threads had finished). Output is also sorted.

## Implemented

- **`gekko-rs-linalg`**: dense LU (partial pivoting) and Bunch–Kaufman LDLᵀ with inertia
  (`MAX_DENSE_N = 2000`, `ProblemTooLarge` error, no silent slow path).
- **`gekko-rs-solvers`**: primal-dual interior-point method per Wächter & Biegler 2006 with ℓ₁ merit
  and Armijo backtracking instead of the filter, inertia correction, second-order correction,
  least-squares multipliers, and seven explicit termination statuses (only `converged` is a
  success). `solve` and `solve_from` (warm start). Spec with every constant and deviation:
  [interior-point.md](../../numerical/interior-point.md). IMODE 1 runs through the same method,
  which is damped Newton on square systems (A-10).
- **Lowering:** `FV.STATUS = 1` is a decision variable in IMODE 3 (A-11).
- **Python** (`gekko_rust.solve`, `install_extension`, `uninstall_extension`, `solver_options`,
  `SolveError`, `RustSolveResult`):
  - results are written back per contracts §9: `VALUE` lists with `change = False` for
    parameters, variables and intermediates; `OBJFCNVAL`, `ITERATIONS`, `SOLVETIME`,
    `APPSTATUS`/`SOLVESTATUS` (1/0), `CYCLECOUNT + 1`; `m._rust_result` with multipliers,
    infeasibilities and the per-iteration log;
  - on failure, statuses are set to 0, values are left untouched, and `SolveError` is raised when
    `debug >= 1`, the same way GEKKO raises on `@error`;
  - options: `tol = min(RTOL, OTOL)`, `MAX_ITER`, `MAX_TIME`; `SOLVER` is ignored (A-12);
  - IPOPT-style iteration table when `disp=True`; the solve releases the GIL.
- **Dispatch (ADR-0005, Accepted):**
  - `python/gekko/gekko.py` dispatches `solve()` directly to `gekko_rust.solve` with no external
    fallback;
  - `install_extension()` provides an optional runtime hook for external GEKKO instances.
- **Pure-Rust milestone (ADR-0014):** `examples/rust/solve_nlp.rs` solves HS071 and a scalable
  constrained problem with no Python.
- **Corpus tooling:**
  - the harness solves every IMODE 1/3 model;
  - `tools/corpus/kkt_check.py` is the independent check;
  - `tests/corpus/gekko-upstream-solve.json` and `tests/python/test_corpus_drop_in.py` form a
    regression gate: every reported success must pass the KKT check, and the verified count must
    not drop.
- **Fix found by this phase:** the harness assumed GEKKO defaults to `remote=True`. GEKKO 1.3.3
  defaults to `remote=False`, so the P1-4a report's "80 models blocked by `remote`" was an
  artifact. The corrected figure is 6. The harness now reads the default from GEKKO's own
  signature.
- **Docs:**
  - manifest: `imode.1`, `imode.3`, `opt.imode`, `entity.bounds`, `fv.status`,
    `opt.max_iter`/`max_time`/`rtol`/`otol`, `opt.solver_extension`, and the `result.*` entries;
    37 Phase 1 limitation strings updated;
  - contracts §13: A-10 to A-12 added, OQ-2 resolved;
  - ADR-0005 and ADR-0007 implementation notes; roadmap.

## Tests executed (real output, Linux x86-64)

```
$ cargo fmt --all -- --check && cargo clippy --workspace --all-targets -q -- -D warnings \
    && cargo clippy -p gekko-rs-gekko --features python --all-targets -q -- -D warnings
fmt+clippy clean
$ cargo test --workspace
unittests (autodiff)          2 passed
tests/derivatives.rs          8 passed
unittests (core)             13 passed
unittests (gekko)            14 passed
tests/parser_properties.rs    2 passed
unittests (linalg)            6 passed
tests/known_optima.rs        11 passed   (HS 6, 21, 35, 71, Rosenbrock, square system as Newton,
                                          singular Jacobian at start, maximize + fixed variable,
                                          infeasible never converged, iteration limit,
                                          transcendental with parameter)
$ .venv/bin/python -m pytest tests/python -q
362 passed, 3 warnings in 3.03s
$ .venv/bin/python -m pytest tests/python/test_solve.py tests/python/test_corpus_drop_in.py -q
113 passed, 1 warning in 1.14s
$ ruff check python tests tools && ruff format --check python tests tools
All checks passed! / 17 files already formatted
```

`test_solve.py` (20 tests, all strictly in-process with `assert_clean`) covers:
- HS071 through `m.solve()` against the published optimum;
- intermediates and parameters written back;
- IMODE 1;
- FV STATUS in IMODE 1 and 3;
- repeated solves and `CYCLECOUNT`;
- option mapping;
- infeasible and iteration-limit failures (statuses 0, values untouched, `debug=0`);
- five unsupported features raising before solving;
- direct dispatch and missing-extension `ImportError` (no fallback).

## Benchmark

`cargo run --release -p gekko-rs-solvers --example solve_nlp`, chained Rosenbrock with
Σxᵢ² = n from xᵢ = 0.5, x ≥ 0 (solution xᵢ = 1):

| n | iterations | solve time |
|---|---|---|
| 100 | 10 | 0.002 s |
| 250 | 11 | 0.010 s |
| 500 | 12 | 0.051 s |
| 1000 | 13 | 0.247 s |
| 1500 | 13 | 0.590 s |

The iteration count stays flat. The time grows with the dense O(n³) factorization, as ADR-0007
expects. HS071 converges in 7 iterations. A comparison with Ipopt/CasADi on a public problem set
is still open (roadmap §8).

## Numerical and compatibility limitations

- **No restoration phase:** all 14 corpus failures come from this.
- Dense linear algebra, n + m ≤ 2000.
- Local optima only.
- Long curved valleys need many iterations, as with any Newton method. From the classical start
  (−1.2, 1, …) the constrained chained Rosenbrock takes 222 iterations at n = 10 and more than
  1000 at n = 200. SciPy's exact-Hessian `trust-exact` needs 399 at n = 200 even without the
  constraint, so this is mostly the problem's difficulty.
- A full multiplier step (`alpha_for_y = full`) was tried. It sped up that benchmark but lost two
  corpus models, so it was reverted (interior-point.md §4).
- RTOL/OTOL semantics are assumed (A-12).
- No `SCALING`.
- Ctrl-C is not honoured during a solve.

## Recommended next task

1. **P2-R:** expand independent KKT and analytical verification across the full 212-model corpus.
2. **Phase 4:** filter line search plus feasibility restoration. The 14 multi-start failures are
   the acceptance set. After that, sparse LDLᵀ.
3. Quick wins for the drop-in rate:
   - `conn.alias`: 9 blocked in-scope models;
   - `m.sum` objects: 3.
