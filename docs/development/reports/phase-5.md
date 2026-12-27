# Phase 5 report: dynamic simulation (IMODE 4) and the sparse backend

**Date:** 2026-11-24 · **Status:** IMODE 4 models solve in Rust through `m.solve()`, by
simultaneous Gauss–Lobatto collocation ([collocation.md](../../numerical/collocation.md)). The
sparse KKT backend is an in-house `LDLᵀ` chosen by measurement (ADR-0007). Open: P5-M (`MEAS`).

## Headline

| Measure | After Phase 4 | Phase 5 |
|---|---|---|
| IMODE 4 upstream models passing (22 in scope) | blocked (imode.4) | **18** (4 blocked: 3 `mv.meas`, 1 `obj.arx`) |
| Steady-state drop-in, KKT-verified (210 in scope) | 179 (85%) | **179 (85%)**, strict 127 (was 126) |
| Largest KKT solved in a test | n + m = 1501 (dense) | **64 002** (sparse, 0.26 s full solve) |

IMODE 4 verdicts: 18 passing (including `pend0`, `pend1`, `hw_reservoirs`, `hw_reservoirs_test`),
4 blocked before solving (3 `mv.meas`, 1 `obj.arx`).

## Implemented

- **Transcription** (`gekko_rs_core::transcribe`): Lobatto points, `NC = X D⁻¹`, one static
  model per dynamic model with copies `x[k]`, `x[k.j]`, `$x[k.j]`; values at `t_0` fixed;
  parameters held over each interval; `trajectories()` maps a solution back to the grid.
- **Lowering** (`gekko_rs_gekko::lower`): IMODE 4 accepted; `$x` becomes a time derivative;
  array values become trajectories (length checked against `m.time`); MV/SV/CV accepted in
  IMODE 4; `NODES` read (default 2); symbolic constants folded (A-17); `MEAS` rejected in every
  mode, with the class-specific feature id.
- **Sparse LDLᵀ** (`gekko_rs_linalg::SparseLdlt`): minimum degree, elimination tree, up-looking
  numeric factorization without pivoting, inertia from D, iterative refinement. Both backends sit
  behind the private `Kkt` type; `SolveOptions.linear_solver` = `Auto` | `Dense` | `Sparse`.
- **Filter method, deviation 4 (roundoff stall):** at a feasible point, a step rejected only
  because θ and φ show rounding noise (relative primal step ≤ 1e-12) is taken. Found on
  `test_cstr_sim.py`, which stopped with `line_search_failed` at complementarity 1.5e-4; it now
  converges cleanly to 4.6e-9 residual. Regression test `stiff_cstr_simulation` (fails without
  the rule). The same change made the steady-state `test_summations.py` model converge.
- **Python:** `RustSolveResult.time` and `.trajectories`; dynamic write-back sets `VALUE` to one
  value per time point for variables, parameters and intermediates; the adapter reads a
  constant's lowercase `value` (A-17).

## Validation (independent of the implementation)

- Discretization: `NC` against the Gauss–Lobatto collocation table; exactness on polynomials;
  measured global order 0.99, 1.97, 2.98, 3.98, 5.00 for NODES 2…6; closed-form implicit Euler on
  a nonuniform grid and on `hw_collocation.py` ((−5 + √41)/2); harmonic oscillator and its energy
  to 1e-6 on both backends; an index-1 algebraic constraint with a held input against the
  quadrature formula.
- `pend1.py`: our trajectory converges to an independent SciPy DOP853 integration (rtol 1e-12) as
  NODES grows: max |x − x_ref| = 2.6e-1, 1.1e-2, 2.5e-4, 2.2e-6, 1.1e-7 for NODES 2…6, confirming
  the discrete collocation solution.
- Sparse backend: same inertia and solution as the dense code on constructed matrices; all 33
  known-optima cases with `Sparse` forced.

## Tests executed (this container, 2026-11-24)

```text
cargo fmt --check                                        -> ok
cargo clippy --workspace --all-targets -- -D warnings    -> ok (also gekko-rs-gekko --features python)
cargo test --workspace --release                         -> all test binaries ok (collocation: 6 passed, 2 ignored measurements)
maturin develop --release && pytest -q tests/python      -> 1101 passed
ruff check . && ruff format --check .                    -> ok
python -I tools/corpus/run_examples.py <clone>           -> drop-in: 179/210 verified (127 strict)
```

## Files changed

New: `crates/gekko-rs-core/src/transcribe.rs`, `crates/gekko-rs-linalg/src/sparse.rs`,
`crates/gekko-rs-solvers/src/kkt.rs`, `crates/gekko-rs-solvers/tests/collocation.rs`,
`tests/python/test_dynamic.py`, `docs/numerical/collocation.md`, this report.
Changed: core `builder.rs`, `lib.rs`; linalg `lib.rs`; solvers `filter.rs`, `ipm.rs`, `lib.rs`,
`tests/known_optima.rs`; gekko `lower.rs`, `raw.rs`, `python.rs`; `python/gekko_rust/{solve,
model_adapter}.py`; `tests/python/test_corpus_upstream.py` (independent evaluator limited to
steady-state models); manifest, contracts (A-4, A-7 validated; A-15, A-16, A-17; OQ-3),
model-schema, filter-line-search (deviation 4), ADR-0007, roadmap, CLAUDE.md, and corpus reports.

## Limitations

- IMODE 4 only; IMODE 2 and 5–9 are rejected. Objects with time behaviour (`arx`, `delay`, …)
  are rejected.
- `MEAS` is rejected pending specification (P5-M, with OQ-3).
- A tolerance below the residual noise of a badly scaled model cannot be met (e.g. the CSTR at
  tol 1e-10: residuals stay near 2e-9); GEKKO's default 1e-6 works.
- The sparse factorization does not pivot; it relies on inertia correction making the matrix
  quasi-definite (ADR-0007). `faer` is the first alternative to measure if that ever fails.

## Follow-ups

- **P5-F (done 2026-11-24):** `hw_reservoirs.py` and `e2e/hw_reservoirs_test.py` verified with
  the A-17 adapter fix (constants 0.03, i0/2, 2·i0, 0). The model has `v12² = c₃² h` with
  `c₃ = 0`, whose only solution is `v12 = 0`; the Rust solver converges with `|v12| ≤ 5.5e-4` and
  equation residuals ≤ 3e-7.
- **P5-M:** specify `MEAS` / `FSTATUS` for MVs in simulation (resolved in Phase 7).

## Recommended next task

Phase 6 starts with P2-S (MPC option math and closed-form verification tests), then IMODE 6 on
the same transcription.
