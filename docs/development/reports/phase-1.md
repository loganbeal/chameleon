# Phase 1 completion report — expression compiler vertical slice

**Date:** 2026-11-22 · **Status:** vertical slice complete; open items listed below.

## Implemented functionality

A GEKKO 1.3.3 steady-state model built in Python is compiled and evaluated entirely in Rust,
in-process with no external files and no network:

```python
m = GEKKO(remote=False); x = m.Var(2); y = m.Var(3); m.Equation(x**2 + y == 7)
c = gekko_rust.compile_model(m)
c.evaluate_constraints()   # [0.0]
```

- **Core (`gekko-rs-core`)**: typed IDs and `IdVec`; hash-consed `ExprArena`; `ModelBuilder`
  with domain-preserving folding (`x+0`, `x*1`, `--x`; never `x*0` or `x/x`); topologically
  ordered evaluation tape with a reusable workspace; residual `lhs − rhs`, objective
  Σmin − Σmax; domain errors (`log(0)`, `sqrt(-1)`, `x/0`, non-finite) reported with the owning
  equation, never zero-replaced. All passes are iterative (50 000-deep nesting test).
- **Frontend (`gekko-rs-gekko`)**: lexer and shunting-yard parser for the grammar in
  `docs/architecture/expression-grammar.md`; lowering `raw-gekko/0 → ir/0` that collects every
  diagnostic before failing; rejections with manifest feature IDs (remote, raw text blocks,
  compounds, IMODE ≠ 1/3, connections, objects, integer, FV STATUS≠0, MV/SV/CV, derivatives,
  unknown functions/names, duplicates).
- **Python**: `gekko_rust.inspect / check / compile_model`; `CompiledModel` with
  `evaluate_constraints/objective/intermediates`, names, bounds, labels; typed exceptions
  carrying `.diagnostics`; panics caught at the FFI boundary.
- **Pure Rust (ADR-0014)**: `examples/rust/acceptance.rs` builds the same model with no Python.

## Tests executed (real output)

```
$ cargo test --workspace -q
test result: ok. 13 passed   (gekko-rs-core unit)
test result: ok. 14 passed   (gekko-rs-gekko unit)
test result: ok. 2 passed    (parser proptests, 4000 cases each)
$ cargo run -q --example acceptance -p gekko-rs-core
residuals at (2, 3): [0.0]
objective at (2, 3): 2
$ .venv/bin/python -m pytest tests/python -q
130 passed, 2 warnings in 1.41s
```

Python tests: mandatory acceptance test; 13 model families in `test_phase1_models.py` (20 smooth
functions, sign torture, reflected operators, chained intermediates, inequalities, objectives,
Param/FV, 2000-term sum, domain errors, one test per rejection feature, `check()`, no-mutation,
duplicates, `m.sigmoid`/`m.Equations`/`m.Array`); hypothesis test building random trees through
real GEKKO operators vs a float/`math` reference (300 examples, tol 1e-9); manifest loader.
Every Rust-path test runs strictly in-process with subprocesses and sockets blocked.

## Independent validation

Evaluation is checked against Python `math` on expressions built through GEKKO's own operator
overloads (so GEKKO's string emission is part of what is tested), not against self-authored
expected strings.

## Numerical / compatibility limitations

- Evaluation only: no derivatives, no solver (Phase 2/3). Manifest says `supported-limited`.
- Steady state only; `$x` and IMODE ≥ 4 rejected.
- Strict `<`/`>` treated as non-strict (A-1); `sigmd` assumed logistic (A-8).
- GEKKO swaps sides for `expr == Var` (reflected `__eq__`), so the residual sign follows GEKKO's
  stored equation, not the Python source order.
- `m.sum(list)` creates objects and internal connections and is rejected (`obj.sum`, `conn.alias`).

## Unresolved

- P1-4a corpus round trip (needs P0-16); P1-4d 1 h fuzz run not done (scaffold only).
- P1-10 acceptance asks for 1e3 random points per model at 1e-14; current tests use fixed points
  and the hypothesis test at 1e-9.
- P1-16 `docs/compatibility/limitations.md` not written yet (limitations are in the manifest).
- P1-19 upstream GEKKO issue: drafted in ADR-0012, **not opened** (awaiting owner's go-ahead).
- CI not yet run on GitHub; Windows/macOS unverified.

## Recommended next task

P0-16 corpus scan → P1-4a, then Phase 2 (forward/reverse AD on the same tape, validated by
finite differences).
