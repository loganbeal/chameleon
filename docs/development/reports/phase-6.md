# Phase 6 report (in progress): dynamic optimization (IMODE 6) and solver robustness

**Date:** 2026-11-24 · **Status:** one IMODE 6 solve runs in Rust through `m.solve()`: MV/FV
decisions, move limits and costs, CV set-point and dead-band objectives with reference
trajectories (contracts A-18, A-19). The option semantics in part 2–3 of
[mpc-option-semantics.md](../../numerical/mpc-option-semantics.md) are documented and covered by
closed-form tests. Two solver changes came out of the failing cases: soft restoration and
objective scaling ([filter-line-search.md](../../numerical/filter-line-search.md) §4). Second
pass: `fix`/`free`/position connections (A-20), `periodic` and `sign2` (A-21), CV `MEAS` before
the first solve (A-22) and `state_space` (ADR-0009 accepted: the adapter reads the data files
GEKKO lists in `m._extra_files`). The newly unblocked models established three A-18 refinements:
an MV is held from the previous grid point inside a step, CV terms count at every collocation
node, and the default TAU is 1.
Open: MEAS on later cycles and cycling (Phase 7), CV_WGT_SLOPE.

## Headline

| Measure | After Phase 5 | Now |
|---|---|---|
| IMODE 6 models passing | blocked (imode.6) | **33/37** (first pass: 20/37) |
| Steady-state drop-in, KKT-verified (210) | 179 (127 strict) | **181 (129 strict)** |
| IMODE 4 passing (22) | 18 / 22 | 18 / 22 (unchanged) |

## The failing cases

On the 65 starts of `Global_Optimization.ipynb`, IPOPT 3.14 (CasADi build, MUMPS, defaults) was
run outside the project as an independent oracle:

- Start (0, 0, 0): IPOPT reaches f = 936, Rust stopped `locally_infeasible` at (0, 4, 0). The
  first two iterations were identical to IPOPT's; IPOPT then takes soft restoration steps where we
  started restoration at once. Added soft restoration (deviation 5); Rust now reaches 936 in 20
  iterations like IPOPT. Regression test
  `soft_restoration_keeps_the_start_at_the_origin_out_of_the_infeasible_vertex` fails without it.
- Now Rust ends where IPOPT ends on 63 of 65 starts; on (9, 0, 6) it is lower (936 vs 951), on
  (6, 6, 0) higher (951 vs 936).
- On the remaining multi-start cases that end at the infeasible vertex (0, 4, 0), IPOPT stops at
  the same vertex; these are limits of a local interior-point method, not defects.

## Second pass: the features that blocked IMODE 6 models

| Feature | Models | Result |
|---|---|---|
| `fix`, `free`, `fix_initial`, `fix_final`, `free_initial`, `Connection(a, b, pos)` (A-20) | test_fix_free, benchmark_jennings, fishing_optimization, gekko_examples #091da6, gekko_18examples #8bb09f | all converge cleanly (jennings 50.0002, fishing −21381.6) |
| `periodic` (A-21) | periodic_test, Energy_Dispatch ×3 | all converge cleanly; #42627d also needed bounded move slacks (below) |
| `sign2` (A-21) | test_if2 | exact MPEC complementarity formulation converges cleanly (objective ≈ 0) |
| CV `MEAS` before the first solve (A-22) | hw_LMPC, hw_NMPC, mpc_closedloop, mpc_nonlinear | all converge cleanly after the corrections below |
| `state_space` (ADR-0009) | hw_flightcontrol, hw_flightcontrol_test | converges cleanly (objective 3.184576) |

Refinements established during this pass (A-18 revised; mpc-option-semantics.md part 3):

- **MV inside a step:** held from the previous grid point at interior nodes, like a parameter
  (A-15), giving consistent trajectories on NODES = 3 problems (`fishing_optimization`,
  `gekko_examples` #091da6, `mpc_closedloop`).
- **CV terms at every collocation node:** `mpc_closedloop` (NODES = 3) objective 108.885 (54.20
  if evaluated at grid points only).
- **Default TAU = 1:** `hw_NMPC` (TR_INIT = 1, TAU unset) objective 68.3064 (8.19 with TAU = 60).
- **Bounded ℓ1 move slacks:** with DCOST 1e-5 and large CV weights the barrier drove the slacks
  to 3.5e4 and the scaled termination test passed anyway (Energy_Dispatch #42627d, objective 4.0
  too high, 592 iterations). Bounding them by min(UPPER − LOWER, DMAX), which never cuts the
  optimum, gives 210817.71 cleanly. Rescaling the slacks to objective units was tried first and
  made three models fail; it was reverted.

## Implemented

- **Core:** `ParameterRole::Decision(DecisionSpec)` (kind, step, move cost and slope, norm, move
  limits, cost, linear) and `Model.controls` with `ControlSpec` (norm, SP/SPHI/SPLO, weights, TAU,
  TR_INIT, TR_OPEN, cost, weight start). `transcribe` creates decision variables, move limits,
  ℓ1 (slacks) or squared move costs, MV_TYPE = 1 interpolation, CV terms with the reference
  trajectory discretized by the model's own collocation step (`decay_factor`), and sums user
  objectives over every node after t_0 (A-3, revised).
- **Lowering:** IMODE 6 accepted; FV/MV with STATUS = 1 become decisions, CV with STATUS = 1 a
  control, with documented defaults; values outside [LOWER, UPPER] are clipped (A-19);
  CV_WGT_SLOPE ≠ 0 rejected (`opt.cv_wgt_slope`).
- **Solver:** soft restoration (IPOPT's documented `soft_resto_*` options) and gradient-based
  objective scaling with termination on the unscaled problem.
- **Python:** decision trajectories written back (`trajectory_decisions`).

## Validation (independent of the implementation)

- Second pass, closed forms (`test_dynamic.py`): free_initial + fix_final, fix at p(0), FV tied
  to x(T), freed parameter as decision, steady-state fix/free, periodic FV and MV, sign2 switch,
  CV MEAS before/after the first solve, state space with an E matrix (sparse and dense); Rust:
  `position_connections_parse`, `horizon_points_follow_gekko_positions`, interior nodes of the
  reference trajectory in `reference_trajectory_step_is_the_collocation_step`.
- Closed forms: bang-then-hold (objective 0.875), FV decay rate a = 1, move blocking, DMAX and
  ℓ1 DCOST, CV squared error and dead band, reference trajectory (implicit Euler recursion),
  CV_WGT_START, TR_OPEN (`test_dynamic.py`, `optimal_control.rs`).
- Collocation step of the reference trajectory: 1/(1 + z) at NODES = 2 and local order n checked
  numerically for NODES 3–6 (`reference_trajectory_step_is_the_collocation_step`).
- Benchmark checks: `hw_cruisecontrol.py` objective 2862.0130, plus the dynamic optimization test
  suite in `tests/python/test_dynamic.py`.
- Against IPOPT: the 65 `Global_Optimization.ipynb` starts above.

## Tests executed (this container, 2026-11-24)

```text
cargo fmt --check                                        -> ok
cargo clippy --workspace --all-targets -- -D warnings    -> ok (also gekko-rs-gekko --features python)
cargo test --workspace --release                         -> 110 passed, 0 failed, 2 ignored
maturin develop --release && pytest -q tests/python      -> 1168 passed
ruff check . && ruff format --check .                    -> ok
python -I tools/corpus/run_examples.py <clone>           -> drop-in: 181/210 verified (129 strict)
```

## Limitations

- One solve of the horizon: no cycling, `MEAS`/`FSTATUS`, `TIME_SHIFT`, bias updates (Phase 7).
- CV_WGT_SLOPE is rejected; TR_INIT 1 and 2 behave the same on a single solve.
- Only the objective is scaled; constraints are not, and GEKKO's `SCALING` option is ignored.
- A periodic MV whose start value sits on a bound with the objective pushing against it is
  degenerate (bound and equality both active); the IPM diverges there (found while writing tests).
- `state_space(..., discrete=True)` is rejected; `pwl`, `cspline`, `bspline`, `arx`, `axb`,
  `qobj` still have no parsers (ADR-0009).

## Recommended next task

Phase 7 (MHE, MEAS feedback on later cycles, cycling), and the ADR-0009 parsers for `pwl` and
`cspline`, which block steady-state models.
