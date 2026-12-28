# Simulation and optimization modes

GEKKO selects what it does with `m.options.IMODE`, a number from 1 to 9. The Rust backend supports all nine. This page says what each mode means in GEKKO, how Rust solves it, which options matter, and where the known limits are. The feature-by-feature status is on [supported features](supported-features.md); the full options reference is on [options](options.md).

All modes run through `m.solve()` with `m.options.SOLVER_EXTENSION = 'RUST'`. A solve that does not converge raises `SolveError` (with the default `debug=1`).

## Summary

| IMODE | Name | Rust method | Status |
|---|---|---|---|
| 1 | Steady-state simulation | Steady-state NLP; a square system without bounds is solved by damped Newton steps of the same interior-point method | Supported with limits |
| 2 | Steady-state estimation (model parameter update) | One copy of the model per data row, solved as one NLP | Supported with limits |
| 3 | Steady-state optimization | Steady-state NLP, filter interior-point method with restoration | Supported with limits |
| 4 | Dynamic simulation | Gauss–Lobatto collocation on the whole horizon, solved as one NLP | Supported with limits |
| 5 | Dynamic estimation (moving horizon, MHE) | Collocation with measurement terms in the objective | Supported with limits |
| 6 | Dynamic control (MPC) | Collocation with set-point and move-cost terms | Supported with limits |
| 7 | Sequential dynamic simulation | Integration (single shooting by default, or multiple shooting) | Supported with limits |
| 8 | Sequential dynamic estimation | The IMODE 5 problem by multiple (default) or single shooting | Supported with limits |
| 9 | Sequential dynamic control | The IMODE 6 problem by multiple (default) or single shooting | Supported with limits |

Every NLP is solved by the same built-in method: an interior-point solver with a filter line search and feasibility restoration ([filter line search](../numerical/filter-line-search.md), [interior point](../numerical/interior-point.md)). The `SOLVER` option is ignored. Results are local optima.

## IMODE 1: steady-state simulation

GEKKO solves the model equations at steady state with no degrees of freedom. In Rust this is a steady-state NLP. Time derivatives `x.dt()` are zero in IMODE 1 to 3.

- A square system (as many equations as unknowns) without bounds is solved by damped Newton steps of the same method.
- `MV` behaves as an FV and `SV` as a plain variable.
- `SENSITIVITY=1` writes the sensitivity files (`sensitivity.txt`, `sens_fv.txt`, `sens_mv.txt`, `sens_obj.txt`) to `m.path`. This works in IMODE 1 and 3 only.
- Limits: local solution only. `m.vsum`, integer variables and the other objects work here (see [supported features](supported-features.md)).

## IMODE 2: steady-state estimation

GEKKO's "model parameter update": the same model instance is used for every row of the data, FVs are shared across rows, and `STATUS=1` adds decisions. Detail: [estimation](../numerical/estimation.md).

- The Rust path copies the model once per data row (the length of the arrays you set) and solves one NLP. An FV with `STATUS=1` is one variable shared by all rows. An MV with `STATUS=1` is one free value per row. A parameter takes its row's value.
- A CV is fitted to its values when `FSTATUS=1` (the default for CVs on this path). Measurement terms use `EV_TYPE`: 1 is absolute error with a `MEAS_GAP` dead band, 2 is squared error. `WMEAS` weights the measurement (default 20) and `WMODEL` the deviation from the prior prediction (default 2).
- A later solve with a different number of rows takes the rows from the arrays that changed.
- Limits: rows are independent copies, with no move cost between rows. Fix, free and position connections, `vsum` and other cross-row or time-dependent objects are rejected. `EV_TYPE=3` and fractional `FSTATUS` are rejected. `SENSITIVITY=1` is rejected.

## IMODE 3: steady-state optimization

GEKKO optimizes at steady state: FV and MV with `STATUS=1` are decisions, CVs with `STATUS=1` add set-point terms, and `m.Minimize`/`m.Maximize` terms are summed. The Rust path solves the steady-state NLP.

- `DMAX` on an MV is a move limit measured from the MV's current value. `DCOST`/`COST` have no effect here.
- A CV with `STATUS=1` uses `SP`, `SPHI`/`SPLO` and the weights `WSP`, `WSPHI`, `WSPLO`. An unset `SP` defaults to the CV's declared value. `SPLO`/`SPHI` act as a band only when both are set.
- Integer variables are solved by branch and bound ([minlp](../numerical/minlp.md)), a local answer when the relaxation is nonconvex.
- Limits: local optimum only. From a poor starting point the solver can end at a local minimizer of the infeasibility and report `locally_infeasible`.

## IMODE 4: dynamic simulation

GEKKO integrates the differential-algebraic model over `m.time`, simultaneously for all time points. Rust does the same by orthogonal-collocation-style transcription, specified in [collocation](../numerical/collocation.md).

- **Method.** Each interval of `m.time` holds `NODES` Gauss–Lobatto points (`NODES` from 2 to 6, default 2). The unknowns at each point are the variables and the derivatives of differential variables. The equations are imposed at every point after `t_0`, together with the collocation relations. `NODES=2` is implicit Euler. The global order of accuracy is `NODES - 1`.
- **Initial values.** Every variable keeps its given value at `t_0`; equations are not imposed there. Differential states therefore have a fixed initial condition.
- **Inputs.** A parameter, FV or MV is held over each interval (zero-order hold): interior nodes use the value at the start of the interval and the end node uses the value at the end.
- **Output.** A value for every variable at every grid point, written back as `VALUE` lists of length `len(m.time)`.
- **Options that matter.** `m.time`, `NODES`, `RTOL`/`OTOL` (the solver stops when the scaled KKT error is below `min(RTOL, OTOL)`), `MAX_ITER`.
- Supported objects: `arx`/`delay` (with `NODES=2`), `state_space` (continuous), connections by position, `periodic`, integer variables.
- Limits: `MEAS` on an SV is rejected (on an FV or MV it applies to the whole horizon; see [cycling](#cycling-and-repeated-solves)). Fewer than two time points, a non-increasing grid, `NODES` outside 2 to 6, or an array whose length is not `len(m.time)` raise `InvalidModel` before solving.

## IMODE 5: dynamic estimation (MHE)

GEKKO estimates states and parameters over a window of measurements. Detail: [estimation](../numerical/estimation.md).

- **Method.** The IMODE 6 collocation problem (decisions, `DCOST`, `DMAX` as in IMODE 6) with measurement terms at the collocation nodes after `t_0` instead of set-point terms. `t_0` is fixed.
- **Objective.** For each measured CV (`FSTATUS=1`): `EV_TYPE=2` gives `WMEAS*(y - meas)^2 + WMODEL*(y - prior)^2`. `EV_TYPE=1` gives an absolute error with a dead band of half-width `MEAS_GAP/2` and `WMODEL*|y - prior|`.
- **Decisions.** An FV with `STATUS=1` is one value over the horizon. An MV with `STATUS=1` is one value per time point.
- **Options that matter.** `EV_TYPE`, `MEAS_GAP`, `WMEAS`, `WMODEL`, `EV_WGT_SLOPE`, `FDELAY`, `TIME_SHIFT`, `COLDSTART`, `NODES`.
- Limits: `EV_TYPE=3`, fractional `FSTATUS`, `PSTATUS` other than 1, and `MEAS` on an SV or on an MV decision are rejected. Local solutions only (see the hw_HIV note under [Known limits](#known-limits-across-modes)).

## IMODE 6: dynamic control (MPC)

GEKKO optimizes MV moves over the control horizon. Detail: [MPC option semantics](../numerical/mpc-option-semantics.md).

- **Method.** The IMODE 4 collocation transcription plus an objective. MV and FV with `STATUS=1` are decisions. Objective terms are summed over every node after `t_0`, interior nodes included.
- **CVs.** With `STATUS=1`, set-point (`SP`) or dead-band (`SPHI`/`SPLO`) terms with weights `WSP`, `WSPHI`, `WSPLO`, with `CV_TYPE` choosing the norm and `CV_WGT_SLOPE` an optional growth along the horizon. `TAU` gives a first-order reference trajectory; `TR_INIT` and `TR_OPEN` control where it starts and how it opens. Setting `cv.TIER >= 1` lifts `LOWER`/`UPPER` and `[SPLO, SPHI]` into prioritized soft constraints, and `0 < cv.FSTATUS <= 1` applies exponentially filtered output bias updates ([Reliability and model manipulations](reliability-and-reductions.md)).
- **MVs.** `LOWER`, `UPPER`, `DMAX`, `DMAXHI`, `DMAXLO`, move cost `DCOST` (with `MV_DCOST_SLOPE`), cost `COST`, and `MV_STEP_HOR`. `MV_TYPE=0` is piecewise constant, `MV_TYPE=1` moves linearly (any MV, also with `STATUS=0`). Use `control_horizon M`, `move_blocking b1,b2,...` and `warm_start_mu <val>` in `m.solver_options` for DMC-style horizon reduction and warm cycling.
- Limits: `MEAS` on an MV decision at `t_0` only follows the rules in the cycling section below. Fractional `FSTATUS` is supported on CVs in IMODE 6 (and rejected on MVs/FVs or in IMODE 2/5).

## IMODE 7: sequential dynamic simulation

GEKKO's sequential mode integrates the model forward through time instead of solving the whole horizon at once. Specification: [shooting](../numerical/shooting.md).

- **Method.** Time integration of the differential-algebraic system, by single shooting (default) or multiple shooting. Integrators (all with exact Jacobians):
  - `radau` (default): 3-stage Radau IIA, order 5, L-stable, adaptive. For stiff ODEs and index-1 DAEs.
  - `rk45`: Dormand–Prince 5(4), explicit, adaptive. For non-stiff models.
  - `lobatto`: fixed-step Gauss–Lobatto collocation, stepped one interval at a time with `NODES` points (matches simultaneous collocation on the same grid).
- **Multiple shooting** makes the states at every grid point unknowns and solves the continuity conditions by Newton. It gives the same answer to tolerance and is more robust on unstable dynamics.
- **Inputs.** A parameter is held from the start of each interval; an MV is constant over the interval with its value at the end (GEKKO's meaning). Algebraic values at `t_0` are made consistent first.
- **Tolerances.** Adaptive integrators use `rtol=1e-8` and `atol=1e-10` by default.
- **Boundary-value problems.** Freed values (`free_initial`) with the same number of values fixed after `t_0`, ties and periodic rows are solved by Newton on the shooting unknowns ([shooting pins](../numerical/shooting-pins.md)).
- **Integer variables.** There is no search; the integrated integer values must be whole numbers (within tolerance), otherwise the solve fails with "not a whole number".
- Limits: variable bounds and inequality equations are checked at the grid points, not imposed. With `radau` or `rk45` the result is the accurate ODE solution, whereas `integrator lobatto` matches fixed-grid collocation values. Rejected before solving: pins at interior collocation nodes (`shooting.interior_pin`), unequal freed and fixed counts (`shooting.pins_dof`), a variable no equation determines (`shooting.free_variable`), `max2`/`min2`/`abs2` and `pwl` of a free input (`shooting.complementarity`), `arx`/`delay`. A singular iteration matrix is reported as `integrator_failed` with the time it happened.

## IMODE 8: sequential dynamic estimation

The IMODE 5 problem, solved by shooting. Specification: [shooting](../numerical/shooting.md) section 5.

- **Method.** The IMODE 5 problem is built with `NODES=2` (one copy of each variable per grid point), and its collocation rows are replaced by integration. Model inequalities, move limits, reference trajectories and dead-band rows stay as constraints of the NLP.
  - **Multiple shooting** (default): the differential states at each grid point stay NLP variables, with continuity rows between intervals.
  - **Single shooting**: only decisions and free initial values are NLP variables; everything else comes from one integration.
- **Inputs.** A decision held over an interval is the value at the interval's end (`u_k` acts on `(t_{k-1}, t_k]`). `MV_TYPE=1` decisions move linearly.
- **Integrators.** As in IMODE 7. With `integrator lobatto` the problem is exactly the IMODE 5 NLP with `NODES` equal to your value inside each step, which gives IMODE 5's estimate.
- **Derivatives.** Forward sensitivities of the integrator. See the Hessian options below.
- **Pins and ties.** Values fixed at grid points, connections, `periodic` and `free_initial` are kept as rows or fixed columns. Multipliers and costates (`m._rust_result.costates`) are recovered after the solve.
- Limits: the objective is summed at the grid points only (`NODES=2`), not at interior nodes as IMODE 5 does with `NODES` of 3 or more. Integer variables, pins at interior nodes, `max2`/`min2`/`abs2` and `pwl` of a free input are rejected. Product inequalities `a*b <= 0` are solved in an elastic form with a penalty loop ([complementarity](../numerical/complementarity.md)). Variables that no equation determines (a freed parameter, or a variable only inequalities bound) are treated as decisions held over the interval they end.

## IMODE 9: sequential dynamic control

The IMODE 6 problem, solved by shooting, with the same structure, inputs, integrators and rejections as IMODE 8.

- **Objective.** MV move costs, set points and dead bands are written on the grid-point values.
- **Result.** With `integrator lobatto` the solution matches IMODE 6's collocation optimum on the same grid. With Radau the trajectory equals the closed-form solution to 1e-8 on the checked case.
- Limits: as IMODE 8. The Hessian of the shooting NLP is approximated (see below), so iteration counts are close to IMODE 6's but each iteration costs more.

## Choosing the integrator and shooting method

The shooting keys go in `m.solver_options`, a list of strings of the form `"<key> <value>"`. They are read only in IMODE 7 to 9. In IMODE 7 to 9 any string that is not one of these is rejected before solving, and in IMODE 1 to 6 these keys are rejected instead (IMODE 1 to 6 read only the NLP, reliability/reduction, and `minlp_*` keys documented in [options](options.md)).

| Option string | Meaning | Default |
|---|---|---|
| `shooting single` / `shooting multiple` | Single or multiple shooting | single in IMODE 7; multiple in IMODE 8 and 9 |
| `integrator radau` / `integrator rk45` / `integrator lobatto` | Integration method | `radau` |
| `integrator_rtol <x>` | Relative tolerance of the adaptive integrators (positive number) | `1e-8` |
| `integrator_atol <x>` | Absolute tolerance (positive number) | `1e-10` |
| `hessian bfgs` | IMODE 8/9: structured Hessian (exact model curvature plus a partitioned BFGS of the integration curvature) in multiple shooting; dense BFGS on the nonlinear columns in single shooting | default |
| `hessian bfgs-dense` | IMODE 8/9: the dense BFGS in both methods | |
| `hessian fd` | IMODE 8/9: finite differences of the exact Lagrangian gradient, element by element in multiple shooting | |

A bad value or an unknown key raises an error of this form, with a hint listing the accepted keys:

```text
UnsupportedFeature: m.solver_options entry "integrator_rtol 0": the tolerance must be a positive number [m.solver_options]
```

Example (the option names and values are the accepted ones; the model is only a sketch):

```python
# UNVERIFIED: a full model is not shown; only the option usage is the point.
m = GEKKO(remote=False)
m.options.SOLVER_EXTENSION = 'RUST'
m.options.IMODE = 9
m.options.NODES = 3          # used by 'integrator lobatto'
m.solver_options = [
    'shooting multiple',
    'integrator radau',
    'integrator_rtol 1e-8',
    'integrator_atol 1e-10',
]
```

Guidance from the specification and the reports:

- Use the default `radau` for stiff or algebraic models and as the general choice. Use `rk45` for non-stiff models only; in IMODE 8 it rejects many steps at the start of each interval (correct results, wasted work).
- Use `integrator lobatto` when you want sequential shooting to match fixed-grid simultaneous collocation (`NODES` points per step): in IMODE 7 it matches IMODE 4, and in IMODE 8 and 9 it gives the IMODE 5 and 6 solutions.
- Multiple shooting is the more robust choice for unstable dynamics and long horizons; its KKT matrix stays banded as the horizon grows. Single shooting is smaller but every state depends on every earlier decision.
- With no `hessian` option, multiple shooting solves with the structured BFGS Hessian first and, if that solve does not succeed, solves again from the initial guesses with `hessian fd`. `m._rust_result.integrator` reports which one produced the answer (`hessian`, `switched`). `hessian bfgs` never retries; `hessian fd` always differences.

After a sequential solve, `m._rust_result` holds the method, the integrator, step counts and rejected steps, and `m._rust_result.integrator` reports where the time went (`integrate_secs`, `hessian_secs`, `total_secs`) and the NLP size (`n_cols`, `n_nonlinear`, `hess_nnz`, `jac_nnz`).

## Cycling and repeated solves

GEKKO's online use calls `m.solve()` repeatedly, changing `MEAS` and values between calls. The Rust path preserves cycle state across calls using GEKKO's `VALUE` arrays plus a small amount of state kept on the model object (the IMODE 5 measurement window and the IMODE 6 reference-trajectory starts). This applies to IMODE 4, 5 and 6 on a solve with `CYCLECOUNT >= 1`. Detail: [estimation](../numerical/estimation.md) (section "Cycling").

- **`TIME_SHIFT`** (default 1). A value you did not set is the previous solution moved `TIME_SHIFT` steps toward `t_0`, with the last value repeated. FV and MV values are clipped to their bounds and kept at full double precision.
- **`MEAS` applies only when the values were not set** since the last solve. If you set `VALUE` and `MEAS` together, `MEAS` is dropped, as in GEKKO.
- **FV and MV `MEAS`.** The whole horizon in IMODE 4, and for `STATUS=0` in IMODE 6. Only the newest point `t_N` for a `STATUS=0` MV in IMODE 5. `t_0` for an IMODE 6 MV decision.
- **CV `MEAS`.** IMODE 6: no effect on a first solve; later it sets `BIAS = MEAS - y(t_0)` (`STATUS=1`) or the value at `t_0` (`STATUS=0`). IMODE 5: the newest point of the estimation window, at `t_{N-FDELAY}`. IMODE 4: ignored. Rejected in steady-state modes.
- **MV `FSTATUS=1`** (the default) in IMODE 6: `u(t_0)` keeps the last measured value rather than shifting. With `FSTATUS=0` it shifts like the other points.
- **`TR_INIT=1`** in IMODE 6: the reference trajectories restart at `y(t_0) + BIAS` on the first two solves and after a cold start, then continue from where the previous solve's trajectory was at the new `t_0`.
- **Interior nodes.** With `NODES >= 3` the measurement window lives at every collocation node, not only at grid points.

### COLDSTART

`m.options.COLDSTART` helps a hard first solve.

- `COLDSTART=1`: FV, MV and CV `STATUS` are turned off for this solve, and IMODE 2 and 5 measurement terms are dropped. The result is a feasible, suboptimal point. The option resets to 0 after a successful solve.
- `COLDSTART=2`: as 1, and the solve also starts from an interval-by-interval solution. That extra step changes only the starting point, not the problem.

A solve after a cold start restarts the `TR_INIT=1` reference trajectory at `y(t_0) + BIAS`.

## Known limits across modes

- **Local solutions.** Everything is a local method. Nonconvex models can converge to different local optima depending on the initial guess; use `nlp_starts N` in `m.solver_options` to try multiple starts.
- **hw_HIV, second call.** A badly scaled start (Jacobian rows spanning 1e-7 to 1e8) stalls the line search on the second cycle of this model. `SCALING` is ignored; the solver scales only the objective.
- **Speed of shooting.** Shooting is slower than the simultaneous IMODE 5 and 6 solve on small problems (a 41-point example took 0.03 s in IMODE 6, 0.30 s with single shooting and 0.63 s with multiple shooting). The Hessian approximation and the integrations dominate the cost, not the solver iterations.
- **Hard shooting cases.** A singular arc (Hamiltonian linear in the decision) makes the partitioned BFGS poor, which is why the default retries with finite differences. A guess that drives a state to a singularity (a fished-out stock in the fishing example) can make a single-shooting start fail; multiple shooting started from the guesses avoids it ([shooting-failures](../development/reports/shooting-failures.md)).
- **Adaptive integrators vs collocation.** Adaptive integrators compute the accurate ODE solution rather than fixed-grid collocation; use `integrator lobatto` when you want exact agreement with collocation.
- **Index.** Index-2 or higher systems are reported as `integrator_failed` in shooting.
