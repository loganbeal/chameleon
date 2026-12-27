# Phase 2 completion report: automatic differentiation

**Date:** 2026-11-22 · **Status:** derivatives complete; P2-R and P2-S open (see below).
Also covered here: the P0-16 corpus scan and the build-size work requested by the owner.

## Implemented

- **`gekko-rs-autodiff`** (new code, ~700 lines): `DiffModel` over the core evaluation tape.
  - Objective gradient: reverse mode.
  - Sparse CSR Jacobian: reverse mode per row over that row's sub-graph.
  - JVP: forward mode.
  - VJP: reverse mode.
  - Lagrangian HVP: forward-over-reverse.
  - Lagrangian Hessian (lower CSR): distance-2 coloring with direct recovery.
  - Sparsity patterns are structural, computed once, and give a stable nnz order. The spec is in
    [automatic-differentiation.md](../../numerical/automatic-differentiation.md).
- **Core:** the tape is exposed read-only (`TapeOp`, slot accessors, `domain_error`).
  - Fixed a quadratic cost in `CompiledModel::new`: owner assignment was O(roots × nodes). On
    the 20 000-equation benchmark, compile time went from 3.05 s to 12 ms.
- **Python:** `CompiledModel.evaluate_gradient`, `jacobian_structure`, `evaluate_jacobian`, `jvp`,
  `vjp`, `hessian_structure`, `evaluate_hessian`, `hvp`, plus nnz/color getters.
- **Assumption A-9:** `abs'(0) = 0`. Recorded in contracts §13.
- **Manifest:** added `ad.first_order` and `ad.hessian` (`supported-limited`). The loader test now
  also verifies Rust test names.
- **P0-16:** static corpus scan of 86 upstream example files.
  - Report: [corpus-report.md](../../compatibility/corpus-report.md).
  - Upstream source: https://github.com/BYU-PRISM/gekko, MIT licence, commit `b18dcb72`.
- **Build size:** dev profile now uses `debug = "line-tables-only"`, no debug info for
  dependencies, and no incremental cache. A debug build plus clippy went from 760 MB to 189 MB of
  `target/`. `CONTRIBUTING.md` explains how to keep `target/` outside the folder.

## Tests executed (real output, Linux x86-64)

```
$ cargo fmt --check && cargo clippy --workspace --all-targets -q -- -D warnings \
    && cargo clippy -p gekko-rs-gekko --features python --all-targets -q -- -D warnings
(no output)
$ cargo test -q --workspace
test result: ok. 2 passed    (autodiff unit: elementary 1st/2nd derivatives vs FD)
test result: ok. 8 passed    (autodiff integration: 40 random models, Rosenbrock, sparsity,
                              shared sub-expressions, 50 000-deep chain, scaling, domain, dims)
test result: ok. 13 passed   (core)
test result: ok. 14 passed   (gekko unit)
test result: ok. 2 passed    (parser proptests)
$ .venv/bin/python -m pytest tests/python -q
136 passed, 2 warnings
```

Mutation check: breaking any one of four second-order rules (Mul, Div, and two Pow terms) made
the random-model test fail.

## Benchmark (`cargo run --release -p gekko-rs-autodiff --example derivatives_bench [n]`)

The test model is banded, with 3 Jacobian entries per row. Release build on the session's Linux
container:

| n | tape | compile | derivative analysis | Jacobian | gradient | Hessian (5 colors) |
|---|---|---|---|---|---|---|
| 20 000 | 220 002 | 12 ms | 32 ms | 3.7 ms | 2.5 ms | 24 ms |
| 200 000 | 2 200 002 | 111 ms | 282 ms | 38 ms | 24 ms | 247 ms |

Every step scales linearly with n.

Before the fixes, n = 20 000 took 3.05 s to compile. The first draft of the derivative analysis
took 3.8 s, because per-slot dependency sets grow quadratically on long sums. The analysis now
memoizes only the needed sets.

## Corpus findings (static, lower bounds)

The scan found 139 models that call `solve()`.
- **IMODE mix** (corrected after this report: GEKKO 1.3.3's default IMODE is 3, not 1):
  - IMODE 3: 66
  - IMODE 6: 34
  - IMODE 4: 19
  - IMODE 2: 11
  - IMODE 5: 9
- **Most common blockers:**
  - `remote=True` (GEKKO's default): 94
  - bounds: 69
  - derivatives: 68
  - MV: 41
  - CV: 34
- **Evaluation-ready today, with `remote=False`:** 33/139 (24%). The same 33 models are the
  first targets for Phase 3, which solves IMODE 1/3 and enforces bounds.

## Not done / unresolved

- **P1-4a** was completed after this report on the owner's approval: see
  [corpus-execution.md](../../compatibility/corpus-execution.md) and
  `tests/python/test_corpus_upstream.py` (674/674 strings parse; 87 models match an independent
  evaluator).
- **P2-R, independent corpus verification baseline:** KKT and analytical verification harness.
  Not started.
- **P2-S:** MPC option semantics, part 2. Not started.
- No parameter sensitivities yet. Complex-step validation was not used (spec §6.3 allows FD).
- CI has still not run on GitHub; Windows and macOS are unverified.

## Recommended next task

Phase 3 interim track: dense LDLᵀ, damped Newton for IMODE 1, and a basic IPM for IMODE 3,
using these derivatives. Then the dispatch patch, so `m.solve()` works on the 33 corpus models.
