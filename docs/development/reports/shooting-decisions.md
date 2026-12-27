# Report: free variables under shooting (IMODE 7–9)

Date 2026-12-12. Branch `shooting-decisions` from `main` at `603543d` (after the fast-forward
merge of `shooting-pins`), worktree `.worktrees/shooting-decisions`. Not merged. Contract
**A-47**, specification [shooting.md §8](../../numerical/shooting.md).

## What changed

- `dae.rs`: with fewer equalities than variables, `free_variables` finds a maximum matching of
  equalities to derivatives and algebraic variables (augmenting paths, derivatives first, then
  algebraic variables in declaration order). Unmatched algebraic variables are *free*: they move
  to the end of the residual's input block `P`. Unmatched equalities or derivatives reject the
  model as structurally singular. Square models are unchanged (no matching is run).
- `shooting_ocp.rs` `OcpLayout::new` takes the residual: grid rows follow its `S` columns; the
  free variables' grid copies are decision inputs held over the interval they end (as an MV).
- `python.rs`: IMODE 7 rejects free variables before solving (`shooting.free_variable`, naming
  them); IMODE 8/9 add a note naming them (`m._rust_result.notes`); costate names go through
  `var_of`.
- Why the hold is "over the interval it ends" and not A-35's start hold: see shooting.md §8 (it
  is what the copies mean in `T` at NODES = 2: `v_0` enters nothing, `v_k` the step ending at
  `t_k`). This deviates from the brief's suggestion for freed Params, which lowering has
  already turned into variables like any other.

## Tests

New: `dae.rs` (3 matching tests), `shooting_ocp.rs` `free_variables_are_held_decisions`,
`test_sequential.py` (17 free-variable tests: lobatto = IMODE 6 to 1e-7 for an
inequality-bounded Var, a bounded Var and a freed Param, single and multiple shooting; Radau =
the exact zero-order-hold trajectory to 1e-8 and the same objective as the equivalent MV with
DCOST = 0 to 1e-7; IMODE 8 freed rate k = 1.3 on every interval from exact data, lobatto =
IMODE 5; IMODE 7 rejection).

Commands run in the worktree:

```text
cargo fmt --check                                        → clean
cargo clippy --workspace --all-targets -- -D warnings    → clippy exit 0
cargo test --workspace                                   → 181 passed, 0 failed, 2 ignored
maturin develop && pytest -q tests/python                 → 1560 passed in 476.80s
```

Before: 178 Rust tests and 1543 Python tests on merged `main`. One Rust test was replaced:
`a_non_square_model_is_rejected` became `a_variable_no_equation_determines_is_a_free_input`.

## Corpus models as IMODE 9 (NODES = 2, all runs at NODES = 2 including the IMODE 6 baseline)

Each run in its own process, 300 s limit, debug build of the extension.

| Model | IMODE 6 | lobatto multiple | lobatto single | Radau multiple | Radau single |
|---|---|---|---|---|---|
| Energy_Dispatch #1 (storage, FV production, free slack `s_out`) | 1022.61232796 (0.12 s) | 1022.61231980 (11.4 s) | 1022.61231981 (8.9 s) | 1022.61231980 (14.9 s) | 1022.61231981 (12.0 s) |
| Energy_Dispatch #2 (storage with ramp MV, APOPT) | 210817.752794 (0.9 s) | timeout | max_iter 250 (127 s) | timeout | max_iter 250 (139 s) |
| Energy_Dispatch #3 (two storages, MV inputs, IPOPT) | 1003.474217 (8.5 s) | timeout | line search failed it. 127 (206 s) | timeout | timeout |
| test_fix_free.py (freed Param) | 5.31600080 | 5.31600080 | 5.31600080 | 5.31600080 | 5.31600080 |
| benchmark_jennings (501 points) | 50.00020007 (1.3 s) | timeout | 50.00021371 (112 s) | timeout | 50.00021371 (112 s) |
| fishing_optimization | −10680.96811113 (0.13 s) | max_iter 250 (87 s) | −10680.96811031 (3.3 s) | step-size underflow at t = 8.33 | same |

Notes. Energy #1: `s' = store − recover/0.7` depends only on held inputs (g, d and the free
slack), so both methods integrate it exactly; Radau holds the fixed demand d from the step's
start (A-35) and lobatto at its end, but d is periodic on the grid, so the shifted sequence has
the same values and the objective agrees to 1e-11. test_fix_free: x' = p with p held is exact too. Jennings: Radau and lobatto give
the same objective (both 9 iterations; the integrator label confirms Radau IIA was used); both
are 1.4e-5 (3e-7 relative) above IMODE 6, within the solver's stop tolerance. At each script's
native `NODES` setting, the IMODE 6 collocation objectives are: Energy #1 (NODES = 3) 2045.22,
Energy #2 210817.75279, Energy #3 1003.47422, test_fix_free 5.3160, and jennings 50.0002.
`benchmark_jennings` and `fishing_optimization` were run through the corpus's `e2e/test_runner.py`
on `sys.path`, with `GEKKO(remote=...)` forced to `remote=False`; their `test.like` assertions
compare IMODE 6 trajectories and were not used.

## Open items

1. **Speed of large shooting problems.** Energy #2/#3 (101 points, several states, many free
   slacks and inequalities) and jennings with multiple shooting do not finish in 300 s, or stop at
   250 iterations. The cost is the dense BFGS on the nonlinear columns plus one integration per
   evaluation in a debug build; a block-sparse Hessian (shooting-pins.md §6) is the remedy.
2. **fishing_optimization with Radau** fails with step-size underflow at t = 8.33 at an
   intermediate iterate (single and multiple shooting): the exact dynamics blow up there where
   the collocated ones do not. lobatto single equals IMODE 6; lobatto multiple stops at 250
   iterations.
3. The choice of free variables follows declaration order; with an adaptive integrator a
   different order can give a different (equally valid) held-input problem (shooting.md §8).
