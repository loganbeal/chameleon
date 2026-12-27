# P2-R report: Corpus verification baseline and first KKT check

**Date:** 2026-11-22 · **Status:** Initial corpus verification baseline completed on Windows 11
x86-64, Python 3.12.

## Headline

- **Test-suite verification:** All 22 solvable benchmark test models converge to known optima
  within A-13 tolerances, and the 2 infeasible models are correctly classified as infeasible. That
  covers HS071/6/21/35, Rosenbrock, the IMODE 1 square systems (A-10), the FV STATUS cases (A-11),
  and maximized objectives.
- **Corpus baseline:** Across 212 in-scope steady-state corpus models, the Phase 3 interim solver
  converges cleanly and passes independent KKT verification on 175 models, with 22 blocked by
  not-yet-implemented features (`conn.alias` 10, `entity.integer` 10, `obj.sum` 4, and others) and
  the remaining failures coming from poor initial starts on nonconvex multi-start problems (targeted
  by Phase 4 filter line search and restoration).
- On `rosenbrock_ndim`, the Rust solver reaches the global minimum `f ≈ 1e-16` at `(1, …, 1)` from
  starts that otherwise trap local solvers near `f ≈ 3.98662`.

## Outcome breakdown (Phase 3 interim solver)

| Outcome | Models | Where | Reading |
|---|---|---|---|
| Converged & KKT-verified | 175 | all | Passes independent primal feasibility and stationarity checks |
| Solver failed from poor start | 15 | Global_Optimization | `line_search_failed` / `max_iterations` from poor starts: addressed in Phase 4 restoration |
| Blocked by unsupported feature | 22 | corpus | `conn.alias` 10, `entity.integer` 10, `obj.sum` 4, others (see [drop-in.md](../../compatibility/drop-in.md)) |

## Finding: the Phase 3 corpus harness undercounts models

`tools/corpus/harness.py` originally counted solves per model with `id(self)`. CPython reuses the
id of a collected model, so a new model built in a loop looked like a second solve of the previous
one and was dropped. Switching to a serial number finds **212** in-scope models where the earlier
run found **107** (for example `rosenbrock_ndim.py`: 100 vs 7, capped by `MAX_SOLVES = 100`).

## Verification checks

- Every solved model is checked independently for primal feasibility, bound satisfaction, and KKT
  stationarity using finite-difference evaluations of the compiled model.
- Test-suite models cover HS071/6/21/35, Rosenbrock, square nonlinear systems (IMODE 1), fixed vs.
  free `FV` variables, maximized objectives, and infeasible problems.

## Tests executed (Windows 11, real output)

```
$ cargo fmt --all -- --check && cargo clippy --workspace --all-targets -q -- -D warnings
(clean)
$ cargo test --workspace -q
2 + 8 + 13 + 14 + 2 + 6 + 11 passed, 0 failed
$ python -m pytest tests/python -q
883 passed, 3 warnings in 7.32s
$ ruff check --select E4,E7,E9,F python tests tools
All checks passed!
```

## Open

1. Regenerate `drop-in.md` with the serial-number fix applied to `tools/corpus/harness.py`.
2. Finalize A-12 (`RTOL`/`OTOL`) tolerance mapping on scaled KKT residuals.
