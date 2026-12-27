# Test coverage

Line coverage of the Rust crates and the Python adapter, measured with the whole test suite
(`cargo test --workspace` plus `pytest` against an instrumented build of `_native`).

## How to measure

Tools: `cargo-llvm-cov` (`cargo install cargo-llvm-cov`), the `llvm-tools-preview` component of the
pinned toolchain, and `pytest-cov` in the Python venv (with scipy, pandas and matplotlib installed,
or four test modules skip themselves). Keep the build directory outside the repository
(CONTRIBUTING.md, "Keeping the project folder small"). In Git Bash:

```bash
export CARGO_TARGET_DIR="$LOCALAPPDATA/cargo-target/viper-cov"
eval "$(cargo llvm-cov show-env --sh)"        # instruments every build below
rm -f "$CARGO_TARGET_DIR"/*.profraw
cargo test --workspace
maturin develop                               # in the venv: the instrumented _native
python -m pytest -q --cov=gekko_rust --cov-report=term-missing
cargo llvm-cov report --summary-only --show-missing-lines
```

`cargo llvm-cov report` must run with the `show-env` variables still exported; without them it
does not find the `_native` object and reports `python.rs` at 0 %.

## Results (2026-12-13)

| | Before (main 02931a5) | After (branch test-coverage) |
|---|---|---|
| Rust, all tests | 91.99 % of lines (1493 missed) | 98.03 % (452 missed, about 22 of them in test helpers) |
| Rust, Rust tests only | 80.5 % | not re-measured |
| Python package | 90 % (57 of 548 statements missed) | 99 % (4 of 551) |

The new tests assert behaviour (error kind, entity and message; values against hand
calculations or independent evaluations), not just execution. Defects found on the way and fixed:

* `SENSITIVITY = 1` in IMODE 1 with a CV whose STATUS is 1 raised `RuntimeError` after a
  successful solve (the sensitivity model added the IMODE 3 set-point slacks).
* IMODE 7 reported an objective of 0 when the objective could not be evaluated on the simulated
  trajectory; it is now NaN (the intermediates warning names the failing term).
* Text values of numeric options (`m.options.IMODE = "6"`, `x.STATUS = "on"`) were read as "not
  set" and replaced by defaults; `COLDSTART = "yes"` failed with a `TypeError` after the solve.
  They are now rejected before solving (`InvalidModel`, naming the option).
* Array or symbolic `LOWER`/`UPPER` reached the solver as NaN bounds and were silently ignored;
  they are now rejected before solving (`entity.bound_not_scalar`).
* Three error messages were garbled (a run of spaces from a missing line continuation; "nodes
  1..=0" for NODES = 2; a stale "sparse solver arrives in Phase 4").

## What stays uncovered, and why

* **Unreachable by construction** (each argued from the guarding code in the classification
  pass): parser `missing operand`/`malformed expression` (fuzzed with 571k inputs); lowering's
  `expand_sums` fallbacks (a name clash is already a duplicate-name error), a spline port
  `unreachable!`, a symbolic CV value already rejected earlier; builder constant folding of
  non-finite results; the sparse 2x2 partner rule and a discarded
  `NonFinite`; dense LDLᵀ near-tolerance arms; several shooting `None`/empty-interval arms whose
  preconditions only a model without variables could meet; Powell-damping else arms.
* **Dead code**: none left. `EntityClass::from_gekko`, `lower_dynamic`, `Dae::intermediates_at`
  and `RestorationNlp::split` had no caller and were removed with this pass.
* **Numerical branches no small problem reaches**: filter watchdog success, line-search failure
  at a feasible point, KKT iterative refinement, second-order correction whose trial cannot be
  differentiated, interim method safeguards, the shooting BVP damping close.
* **Debug switches**: `GKDBG` and `GK_NOSCALE` output (environment variables).
* **Python**: `solve.py` 441 (a COLDSTART = 2 recompile with other variables) and two guards
  that option validation now makes unreachable.
