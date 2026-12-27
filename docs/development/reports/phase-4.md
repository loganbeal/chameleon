# Phase 4 report: robust interior-point method (filter line search, restoration)

**Date:** 2026-11-22 · **Status:** the filter line-search IPM with feasibility restoration is the
default solver for `m.solve()`; the Phase 3 method is an oracle only. Sparse LDLᵀ moved to the
start of Phase 5 by measurement (ADR-0007). Open: P4-C (CUTEst subset with license check),
Ctrl-C during a solve.

## Headline

| Measure | Phase 3 solver | Phase 4 solver |
|---|---|---|
| Corpus drop-in, KKT-verified (roadmap §6, 210 in scope) | 175 (83%) | **177 (84%)** |
| Drop-in, strict (no setup change) | 122 | 124 |
| Not converged | 14 (`line_search_failed` 13, `max_iterations` 1) | 12 (`locally_infeasible`, all at one provably infeasible vertex) |

- The Phase 3 numbers in the first row are the recount after fixing the corpus harness: it
  counted solves by `id(model)`, which CPython reuses, and lost models built in a loop (found by
  P2-R). With a serial number the harness finds 210 in-scope models instead of 107. Three runs
  in a row produced byte-identical files.
- All changes are in `Global_Optimization.ipynb`, one nonconvex problem solved from 64 starts.
  Every other model gives the same status and objective (to 1e-5) under both methods.
- Two starts that failed in Phase 3 now converge to feasible local optima via feasibility
  restoration.
- The 12 remaining failures all end at x = (0, 4, 0). There the equality holds, but
  ‖x‖² = 16 < 25, and ‖x‖² decreases along both edges of the feasible triangle that leave this
  vertex. So it is a strict local minimizer of the constraint violation, and
  `locally_infeasible` is the correct report.
- What the notebook keeps is the lowest objective over its 64 starts: f = 936 at (0, 0, 8), which
  a grid search over the feasible region confirms is the global minimum.
- One of the 12 is the notebook's first cell, a single solve from (0, 0, 0). IPOPT reaches 951 at
  (7, 0, 0) from that start, whereas Phase 4's restoration stops at (0, 4, 0) (follow-up P4-R
  below).

## Implemented

- **`gekko-rs-solvers/src/nlp.rs`**: the `Nlp` trait (standard form with coordinate-list
  Jacobian and Hessian), `ModelNlp` (compiled model with slacks), `RestorationNlp` (W&B §3.3).
- **`gekko-rs-solvers/src/filter.rs`**: Algorithm A of Wächter & Biegler 2006:
  - filter with switching condition, Armijo test and α_min;
  - second-order correction;
  - inertia correction;
  - feasibility restoration as a nested run of the same method, returning when the inner point
    reduces θ by 10% and is acceptable to the original filter;
  - new statuses `locally_infeasible` and `restoration_failed`;
  - restoration iterations marked in the log.
  - Spec with every constant: [filter-line-search.md](../../numerical/filter-line-search.md).
- **Three deviations, each found on a failing model and covered by a test:**
  1. δc ≥ 1e-10 δw. The relative zero-pivot test otherwise sends δw to 1e40, which caused 11 of
     the first run's 12 failures.
  2. Ruiz equilibration of the KKT matrix, applied only when zero pivots appear. It preserves the
     inertia. Always scaling cost 25× on banded problems.
  3. A watchdog (IPOPT defaults 10/3) whose failure resets λ to the least-squares estimate. It
     fixed a 990-iteration stall on chained Rosenbrock n = 50.
- **Selection:**
  - `SolveOptions::algorithm` takes `Algorithm::Filter` (default) or `Algorithm::Interim`;
  - Python: `CompiledModel.solve(algorithm=...)` and `gekko_rust.solve(m, algorithm=...)`;
  - `m.solve()` always uses the filter method; there is no automatic switch between methods;
  - log rows gain a `restoration` column; the `disp=True` table marks those rows with `r`.
- **Docs:**
  - manifest wording for IMODE 1/3;
  - `imode.3` lists the restoration tests;
  - ADR-0007 Phase 4 notes and the sparse decision;
  - interior-point.md now marked as the oracle;
  - roadmap and CLAUDE.md;
  - correction note in the Phase 3 report.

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
tests/known_optima.rs        22 passed   (the 11 known-optimum problems × {filter, interim})
tests/restoration.rs          3 passed
$ .venv/bin/pytest tests/python -q
1080 passed, 3 warnings in 3.54s
$ ruff check python tests tools && ruff format --check python tests tools
All checks passed! / 22 files already formatted
$ python -I tools/corpus/run_examples.py <gekko v1.3.3 clone>     (twice; identical files)
drop-in: 177/210 verified (124 strict)
```

New tests:

- `known_optima.rs` now includes a shared suite (`tests/suite/known_optima.rs`) once per method.
  For the filter method, x² + 1 = 0 must end `locally_infeasible` at x = 0.
- `restoration.rs` uses the corpus problem with hand-derived optima:
  - start (3,3,0) reaches (7,0,0), f = 951, where the interim method fails;
  - start (3,9,6) reaches (0,0,8), f = 936, where the interim method hit the iteration limit;
  - start (0,3,0) is reported `locally_infeasible` at (0,4,0) with violation 9.
- `test_solve.py` (3 new tests, strictly in-process):
  - restoration through `m.solve()`;
  - `locally_infeasible` raising `SolveError` with statuses 0 and values untouched;
  - an unknown `algorithm` is rejected.

## Benchmark

`cargo run --release -p gekko-rs-solvers --example solve_nlp`, chained Rosenbrock with
Σxᵢ² = n. Release build, same machine, both methods in one run.

| Problem | Filter: iterations / time | Interim: iterations / time |
|---|---|---|
| n = 100, start 0.5, x ≥ 0 | 17 / 0.003 s | 10 / 0.002 s |
| n = 500 | 19 / 0.07 s | 12 / 0.04–0.08 s |
| n = 1000 | 20 / 0.32–0.37 s | 13 / 0.21–0.33 s |
| n = 1500 | 20 / 0.64–0.93 s | 13 / 0.58–0.81 s |
| n = 10, classical start (−1.2, 1, …) | 26 / 0.000 s | 222 / 0.006 s |
| n = 50, classical start | 121 / 0.02 s | 165 / 0.02 s |
| n = 200, classical start | not converged in 1000 | not converged in 1000 |

- The filter method takes a few more iterations on the easy start. Its first iterations hold μ
  where the ℓ₁ merit pushes harder.
- It takes far fewer iterations on the hard starts.
- Time per iteration is the same: the dense factorization dominates in both.
- Ranges are from repeated runs on a shared machine.
- n = 200 from the classical start fails with both methods (Phase 3 limitation, unchanged). A
  comparison with Ipopt on a public problem set is still open (P4-C, roadmap §8).

## Sparse factorization: deferred to Phase 5

- The largest steady-state corpus model has n + m = 22, and all 189 compiled models solve in
  0.06 s together.
- A sparse backend would change no result here. KKT size grows only with the time grid in the
  dynamic modes.
- The backend is therefore chosen at the start of Phase 5 on transcribed models (ADR-0007).
- Until then n + m > 2000 stays an explicit `linear_solver_failed`.

## Numerical and compatibility limitations

- Dense KKT, n + m ≤ 2000.
- Local method: nonconvex problems end at a local optimum or at a local minimizer of the
  infeasibility.
- No model scaling (`SCALING`, W&B §3.8).
- RTOL/OTOL semantics are still assumption A-12.
- Ctrl-C is not honoured during a solve.

## Recommended next task

1. **Phase 5:** sparse LDLᵀ backend choice on transcribed models, then collocation (`NODES`, A-7)
   for IMODE 4.
2. Quick win for the drop-in rate: `conn.alias`, 9 blocked models.
3. P4-C: CUTEst or Hock–Schittkowski subset comparison with Ipopt, after a license check.
4. P4-R: find why restoration from (0, 0, 0) on `Global_Optimization.ipynb` converges to the
   infeasible vertex (0, 4, 0) while IPOPT reaches (7, 0, 0).

## Follow-up: m.sum and Connection

**Date:** 2026-11-22, after the Phase 4 measurements above (which are unchanged).

- `m.sum` on a list builds a `sum(n)` object wired by `v = sum_k.x[i]` and `y = sum_k.y`. It is
  now lowered to the equation `y = x[1] + … + x[n]`; each port must be bound exactly once.
- `Connection(a, b)` between two `m.Var` merges them: `b` becomes an alias of `a`, which keeps its
  own bounds and value (GEKKO docstring); `m._rust_result.aliases` lists the pairs and `b` gets
  `a`'s value on write-back. Connections that involve parameters, FV/MV/SV/CV, values, or
  positions stay unsupported and raise before solving. Assumption A-14 in the contracts doc.
- Attribute connections of objects that are still unsupported (`test_mixer.py`, `test_pwl.py`)
  no longer add an extra "unrecognized connection" error; the object's own diagnostic covers
  them.
- Manifest: `obj.sum` and `conn.alias` are `supported-limited`.
- The earlier estimate of 9 models unblocked by `conn.alias` was wrong: those connections came
  from other objects. Three models are unblocked: `test_function.py`, `test_matrix.py`,
  `test_summations.py`, all KKT-verified. A 5000-term `m.sum` from `test_summations.py` (KKT
  size 10004) now compiles and stops with `linear_solver_failed` at the dense limit, waiting for
  the Phase 5 sparse backend.
- Multi-start selection on `Global_Optimization.ipynb` selects the global minimum f = 936 at
  (0, 0, 8).

| Measure | Phase 4 | Now |
|---|---|---|
| Drop-in, KKT-verified (210 in scope) | 177 | **179** |
| Drop-in, strict | 124 | 126 |
| Blocked | 21 | 19 |

```
$ cargo fmt --all -- --check && cargo clippy --workspace --all-targets -q -- -D warnings \
    && cargo clippy -p gekko-rs-gekko --features python --all-targets -q -- -D warnings
CLEAN
$ cargo test --workspace -q          73 passed, 0 failed
$ .venv/bin/pytest tests/python -q
1090 passed, 3 warnings in 5.17s
$ python -I tools/corpus/run_examples.py <gekko v1.3.3 clone>
drop-in: 179/210 verified (126 strict)
```

New tests: `lower.rs` (`sum_object_and_alias`, `alias_chains_resolve_to_first`,
`bad_connections_are_reported`, and unsupported-object connections in `collects_all_problems`);
`test_solve.py` (`test_m_sum_object_through_m_solve` against a hand-derived optimum,
`test_connection_merges_two_vars`, `test_unsupported_connections_raise_before_solving`);
`test_phase1_models.py` (the two former rejection tests now check the lowered rows).
