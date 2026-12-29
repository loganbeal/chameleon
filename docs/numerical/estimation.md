# Estimation (IMODE 2 and 5) and cold start: math spec

**Status:** Phase 7 (2026-11-25). Written from GEKKO's docs (gekko 1.3.3 `docs/imode.rst`
"Estimation", `CV_options.rst`, `MV_options.rst`, `tuning_params.rst`, `global.rst`) and validated
across single- and multi-solve estimation cases. Where the docs are silent or contradict each
other, the choice is recorded as an assumption (A-23 to A-28 in the contracts table), each with a
test. Cycling (MEAS, TIME_SHIFT, BIAS and the measurement window over repeated solves) is in the
last part, assumptions A-26 to A-28.

## Documented facts

- **IMODE 2 (MPU)**: "the same model instance is used for all data point sets that are rows in the
  data file" (imode.rst). FVs are "the same across all instances"; FV `STATUS=1` adds one degree of
  freedom. MVs "can change with each data row", and `STATUS=1` adds one degree of freedom per row.
  `STATUS` on a CV is ignored.
- **IMODE 5 (MHE)**: the horizon is `m.time`. An FV with `STATUS=1` is one value over the horizon;
  an MV with `STATUS=1` has one value per time point. `STATUS` on a CV is ignored.
- **CV measurement objective** (both modes): with `FSTATUS=1`, "an objective function is added to
  minimize the model prediction to the measurements", "squared or absolute depending on
  `EV_TYPE` 2 or 1". With `EV_TYPE=1`, `MEAS_GAP` is "a dead-band of size v around the
  measurement". `WMEAS` weights the measurement error (default 20), `WMODEL` the deviation from
  the *prior* model prediction (default 2).
- **Data**: a CV's `VALUE` array supplies the measurement column;
  in IMODE 2 all arrays have one length (the number of rows) and scalars apply to every row.
- **Defaults**: CV `FSTATUS = 0` per CV_options.rst but 1.0 per tuning_params.rst (the native
  backend uses 1.0, A-24), FV/MV `FSTATUS = 1` (MV_options.rst),
  `EV_TYPE = 1` (global.rst), `ICD_CALC = 0`: values at `t_0` stay fixed in MHE (global.rst).
- **COLDSTART** (global.rst): `1` turns every FV, MV and CV `STATUS` off for the solve ("a
  feasible, yet suboptimal solution"); `2` also solves the problem as a sequence of blocks. After a
  successful cold start, COLDSTART is reset to 0.

## The problem we build

Notation: measured CV `y`, measurement `ŷ`, weight `w = WMEAS`, gap `g = MEAS_GAP`.

Per measurement point the objective gets

- `EV_TYPE = 2`: `w (y − ŷ)² + w_m (y − y_p)²`,
- `EV_TYPE = 1`: `w (e⁺ + e⁻) + w_m |y − y_p|` with `e⁺ ≥ y − ŷ − g/2`, `e⁻ ≥ ŷ − g/2 − y`,
  `e⁺, e⁻ ≥ 0`,

where `w_m = WMODEL` and the prior `y_p` is the CV's value array (on a first solve the same numbers
as the measurements; on later cycles the shifted previous solution). A point without a measurement
(NaN, see Cycling) adds no term. In IMODE 5 an MV's move penalty uses EV_TYPE for its norm, and an MV
with `STATUS=0` adds its DCOST move cost `DCOST Σ (1 + slope (k−1)) |Δu_k|^norm` as a constant.

**IMODE 2** (`transcribe::replicate`): the steady-state model is copied once per row. Variables,
intermediates, equations and `m.Obj` terms exist in every row; a parameter takes its row's value.
An FV with `STATUS=1` is one variable shared by all rows (DMAX limits its change from the given
value); an MV with `STATUS=1` is one free variable per row; `COST` adds `cost · u` per distinct
value. Measurement terms are added in every row. Results go back as one value per row.

**IMODE 5**: the IMODE 6 transcription (collocation, decisions as in mpc-option-semantics.md part
3, including DCOST and DMAX) with measurement terms at the collocation nodes after `t_0` instead of
set-point terms (the grid points `t_1 … t_N` on a first solve; interior nodes join on later cycles,
A-27).

## Assumptions

| ID | Choice | Why | Test |
|---|---|---|---|
| A-23 | IMODE 2: rows are independent copies; MV moves between rows cost nothing (no DCOST); a CV is fitted with `FSTATUS=1` (default 1, A-24); fix/free/position connections are rejected | imode.rst describes rows as separate data sets | `test_imode2_regression_matches_least_squares`, `test_imode2_mv_per_row` |
| A-24 | Measurement terms as above, CV `FSTATUS` default 1; `MEAS_GAP` default `1e-3` (CV_options.rst; tuning_params.rst says 1.0); IMODE 5 penalizes `t_1 … t_N` (`t_0` is fixed, its term would be a constant) | Standard GEKKO estimation option semantics (see validation notes below) | `test_imode5_decay_rate_l2`, `test_imode5_l1_dead_band` |
| A-26 | Cycling as in the last part | Multi-cycle MHE/MPC state propagation | `tests/python/test_cycling.py` |
| A-27 | Estimation window at every collocation node, as in "Interior collocation nodes" | Consistent collocation-node window across cycles (`mhe_example.py`) | `test_mhe_window_at_interior_nodes` |
| A-28 | TR_INIT = 1 continues the reference trajectories after the second solve (Cycling item 9) | Multi-cycle NMPC reference trajectory continuity (`hw_NMPC.py`, `mpc_nonlinear.py`) | `test_reference_trajectory_continues_with_tr_init_1` |
| A-25 | `COLDSTART ≥ 1` turns FV/MV decisions, CV set points and measurement terms off for that solve (`hw_HIV.py`: objective 0) and is reset to 0 after success; `COLDSTART = 2` also starts the full solve from an interval-by-interval solve (`gekko_rs_solvers::sequential`), which changes only the starting point | global.rst | `test_coldstart_turns_decisions_off`, `test_coldstart_drops_measurement_terms`, `sequential_start_is_the_implicit_euler_solution` |

## Validation notes

- **WMODEL and the prior**: `hw_HIV_test.py`'s second solve (EV_TYPE 2) has objective
  333.27286 = 22 · SSE at its solution, confirming both WMEAS = 20 and WMODEL = 2 weigh the same
  values when the prior equals the measurements.
- **CV FSTATUS default 1**: `exam_2015_2.py` fits a CV with FSTATUS unset in IMODE 5; with the
  default 1 the objective is 39721.738391, of which 402.37 is the fixed MV's DCOST move cost.
- **Band half-width MEAS_GAP/2**: `hw_MHEandMPC.py` (IMODE 5, EV_TYPE 1, MEAS_GAP 0.25) gives
  objectives 9.6476, 21.7385, 40.0930, 57.5581 across calls 1–4.
- `test_3rd_order_ODE.py` (IMODE 5, NODES 3): objective 3.0904889.
- On `hw_HIV.py`, the optimum is identical with or without WMODEL because the initial prior equals
  the measurements.

## Cycling (A-26)

Between successive solves, GEKKO tracks user-modified arrays via `value.change` while retaining
previous solutions in each entity's `VALUE` arrays. The native Rust adapter carries state across
cycles from GEKKO's `VALUE` arrays plus its own per-model cycle state (IMODE 5 measurement windows
in `m._gekko_rust_meas`, and IMODE 6 `TR_INIT = 1` trajectory starts in `m._gekko_rust_tr`). On a
solve with `CYCLECOUNT ≥ 1` in a dynamic mode:

1. **TIME_SHIFT** (default 1): an entity whose values were not set is its previous solution moved
   `s` steps toward `t_0`, the last value repeated. FV/MV values are clipped to their bounds
   (`mpc_closedloop.py`: `u[0] = 10` = UPPER after `u[1] = 10.000000098`). Carried values keep
   full double precision.
2. **MEAS applies only when the change flag is False.** When the user explicitly sets `VALUE` on
   the same cycle as `MEAS`, the explicit `VALUE` takes precedence (`mhe_example.py` call 1:
   `tc.VALUE = 300` wins over `tc.MEAS = 280`), and the adapter clears `MEAS` after consuming it.
3. **FV/MV MEAS**: whole horizon in IMODE 4 and for STATUS=0 in IMODE 6 (`hw_MHEandMPC.py`,
   `mhe_example.py`); only `t_N`, the newest point, for a STATUS=0 MV in IMODE 5 (`mhe_example.py`:
   `tc = [300, 300, 300, 300, 300, 280]`); `t_0` for an IMODE 6 MV decision.
4. **CV in IMODE 6**: `BIAS = MEAS − y(t_0)` after the shift; the set-point terms see `y + BIAS`
   (including the TR_INIT start); reported values are the unbiased model and GEKKO's `BIAS` is
   updated. Without a measurement the given BIAS is kept (`mpc_closedloop.py` call 2: BIAS
   −0.017841564, objective 34.920160; `hw_MHEandMPC.py` call 2: BIAS −2.9, objective 22.339843).
5. **CV in IMODE 5**: the window is the previous window shifted, with MEAS at `t_{N−FDELAY}`; the
   prior is the shifted solution. On a first solve, or when the user set the values, the window is
   the values. When CV `VALUE` and `MEAS` are set together on the first solve, the slot at
   `t_{N−FDELAY}` has neither a measurement nor a prior: `mhe_example.py` call 1 evaluates the
   WMODEL terms at `t_1 … t_4` alone (objective 0.157532), and call 2 carries that empty slot
   forward to `t_4` (objective 331.606691).
6. A CV MEAS in IMODE 4 is ignored.
7. **IMODE 6, CV without set-point terms** (STATUS = 0): its MEAS becomes its value at `t_0`, with
   BIAS 0 (`hw_NMPC.py`: `Ca(t_0)` equals each cycle's MEAS, while the controlled `T` keeps its
   shifted value and gets a BIAS).
8. **IMODE 6, MV decision with FSTATUS = 1** (the default): `u(t_0)` is not shifted; it keeps the
   last measured value, which is its value at the first solve until a MEAS arrives (`hw_NMPC.py`:
   `Tc(t_0) = 300 = LSTVAL` on every cycle). With FSTATUS = 0, `t_0` shifts like the other points
   (`mpc_closedloop.py`, `hw_LMPC.py`, `mpc_nonlinear.py` set FSTATUS = 0).
9. **IMODE 6, TR_INIT = 1** (A-28): the reference trajectories of SP, SPHI and SPLO start at
   `y(t_0) + BIAS` on the first two solves and after a cold start (COLDSTART ≥ 1), as TR_INIT = 2
   does on every solve. On later solves they continue from where the previous solve's
   trajectories were at the new `t_0` (their values at `t_s`, TIME_SHIFT `s`, in the same
   collocation discretization; the adapter keeps them in `m._gekko_rust_tr`).

**TR_INIT = 1 behavior (A-28).** Starting from call 3, each solve continues the reference
trajectory from the previous solve's collocated trajectory at `t_s` rather than re-centering at
`y(t_0) + BIAS`. For example, on `hw_NMPC.py` (NODES = 3, `h/τ = 0.1`), consecutive starts satisfy
`r_{k+1}(t_0) − 310 = 0.9048724 (r_k(t_0) − 310)`, matching the NODES = 3 collocation step of
`τ r' + r = target` (A-18) rather than the exact exponential (0.9048374). On `mpc_nonlinear.py`
(NODES = 2), implicit Euler collocation is likewise used for the carried trajectory start.

### Interior collocation nodes (A-27)

With NODES ≥ 3 the window lives at every collocation node, not only at the grid points, and the
measurement and prior terms are summed over every node after `t_0` (like the IMODE 6 set-point
terms, mpc-option-semantics.md part 3). Each node has a measurement slot and a prior slot (either
may be empty):

1. A first solve, or one after the user set the CV's values, has data at the grid points only: the
   values as measurements and priors (item 5 above for the combined VALUE/MEAS slot). Interior
   nodes are empty, so single-solve problems (`test_3rd_order_ODE.py`, NODES = 3) evaluate grid
   terms alone.
2. After a solve, every slot that had a measurement or a prior takes the solution at that node as
   its prior. The adapter keeps measurements, priors and the solution at every node
   (`m._gekko_rust_meas`).
3. The next solve moves all slots TIME_SHIFT intervals toward `t_0`. In each new interval the grid
   point repeats the last measurement and takes the previous solution at `t_N` as its prior; an
   interior node copies the measurement and prior of the grid point before it (data are held over
   an interval like a parameter, A-15). A MEAS that applies then replaces the measurement at
   `t_{N−FDELAY}`.

This behavior is validated by `mhe_example.py` (NODES = 3, EV_TYPE = 1, 50 cycles) and
`test_mhe_window_at_interior_nodes`: interior nodes hold the measurement and prior from `t_{k−1}`
(A-15), and an empty first-solve slot carries no prior into the interval after it as it shifts
toward `t_0`. On cycles without a new MEAS, the last measurement is repeated.

## IMODE 2 with a new number of rows (A-34)

`gekko.brain` learns with IMODE 2 on the training rows, then `think` solves again on new inputs with
every weight's STATUS set to 0. Only the new input arrays have `value.change` set, so the weights
and the output keep the training length. The Rust path takes the row count from the changed arrays;
an unchanged array of another length gives an FV its one value on every row and a variable its first
value as a guess, and a CV gets no measurements. On `test_regression.py` call 2, the 100
predictions match the network evaluated directly in NumPy, with objective 0 (no measurement terms).

## Fractional `FSTATUS`, warm-starting, and cross-process persistence

- **Fractional `FSTATUS` (`0 <= FSTATUS <= 1`):**
  - Controlled `CV` (IMODE 6, `STATUS=1`): `BIAS = FSTATUS * (MEAS - y(t_0)) + (1 - FSTATUS) * prev_BIAS`.
  - Uncontrolled `CV` (IMODE 6, `STATUS=0`) and `MV`/`FV` with `MEAS`: `FSTATUS * MEAS + (1 - FSTATUS) * prior`.
  - `CV` in estimation modes (IMODE 2, 5): scales `WMEAS` by `FSTATUS` (while keeping `WMODEL` active).
  - Values outside `[0, 1]` or non-finite values are rejected before solving.
- **Collocation-node and primal-dual warm-starting:** on `CYCLECOUNT >= 1` (`COLDSTART == 0`),
  interior collocation nodes, derivatives, `x`, `lambda`, `z_lower`, `z_upper`, and `mu` are
  horizon-shifted by `TIME_SHIFT` intervals and passed to `gekko_rs_solvers::WarmStart` with an
  adaptive primal-feasibility gate and automatic cold-start fallback.
- **Cross-process persistence:** `gekko_rs_core::state::CycleState` persists grid values,
  `BIAS`, `TR_INIT=1` starts, MHE measurement windows (with `NaN` preserved), collocation nodes,
  and primal-dual warm starts in either binary `.gkstate` (default, `GKST` magic + 64-bit FNV-1a
  checksum) or JSON `.json` format via `m.solve(state_file=...)` or `save_state()`/`load_state()`
  ([guide](../guide/mpc-state-persistence.md)).

## Not supported yet (rejected before solving)

`EV_TYPE = 3`, `PSTATUS ≠ 1`, MEAS in steady-state modes, on an SV, on an FV
decision or on an IMODE 5 MV decision, and IMODE 7–9 by shooting ([shooting.md](shooting.md)).
