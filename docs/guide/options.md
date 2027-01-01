# Options reference

How every GEKKO 1.3.3 option behaves when a model is solved by the Rust backend
(`m.options.SOLVER_EXTENSION = "RUST"`, or a direct call to `gekko_rust.solve(m)`).

The Rust path reads your options directly from the GEKKO model object in memory. It never writes
model files or contacts a server, so options that only control files or web interfaces have
nothing to act on.

Every option falls into one of three classes:

| Class | Meaning |
|---|---|
| **Honoured** | The option changes the problem or the solver, as in GEKKO. Where the Rust behaviour is narrower than GEKKO's, the table says so. |
| **Ignored** | The option is accepted and has no effect. It never raises. |
| **Rejected** | The value (or the feature the option switches on) is not supported. The solve stops **before** any numerical work with a `ModelError` or one of its subclasses, and the model is left untouched (see [Errors raised before solving](#errors-raised-before-solving)). |

Contents: [1. Global options](#1-global-options-moptions) -
[2. Output options](#2-output-options-written-after-a-solve) -
[3. Per-variable options](#3-per-variable-options) -
[4. `m.solver_options`](#4-msolver_options) -
[5. `gekko_rust.solve`](#5-gekko_rustsolve)

Where a row cites an assumption such as A-12, the reasoning and the tests are in the
[integration contracts](../compatibility/gekko-1.3.3-integration-contracts.md); the feature-by-feature
status is in the [compatibility manifest](../compatibility/manifest.toml).

## Errors raised before solving

Unsupported or invalid input raises a subclass of `gekko_rust.GekkoRustError` before the solver
starts:

* `gekko_rust.UnsupportedFeatureError`: a valid GEKKO feature the Rust path does not implement.
* `gekko_rust.ModelError`: the model or an option value is invalid (the base class of the above
  and of the other model errors). It has a `.diagnostics` list; each entry has a `feature` id
  such as `"imode.10"` or `"model.solver_options"`.

Each diagnostic prints as `Kind: message [entity]`, optionally followed by `hint: ...`. For
example, an unsupported `m.solver_options` entry prints:

```text
UnsupportedFeature: m.solver_options entry "max_iter 10": not an option the Rust solver reads [m.solver_options]
  hint: the Rust solver reads only minlp_maximum_iterations, minlp_max_iter_with_int_sol, ...
```

`gekko_rust.check(m, "solve")` returns the same diagnostics as a list without solving.

---

## 1. Global options (`m.options.*`)

GEKKO 1.3.3 defines 48 input options, 7 input/output options and 8 output options (`gekko/gk_global_options.py`).
The Rust path copies all of them from the model but reads only the ones marked *Honoured* below.
The GEKKO default is shown where the Rust path relies on it.

A text value (for example `m.options.IMODE = "6"`) for any option the Rust path reads as a number
is rejected: `InvalidModel: must be a number, got "6" [m.options.IMODE]`. Options in the
*Ignored* rows are never type-checked.

### Problem and solver selection

| Option (GEKKO default) | Class | Behaviour on the Rust path |
|---|---|---|
| `IMODE` (3) | Honoured | Selects the problem. Supported: 1 steady-state simulation, 2 steady-state estimation, 3 steady-state optimization, 4 dynamic simulation, 5 dynamic estimation (MHE), 6 dynamic control (MPC), 7 / 8 / 9 sequential (shooting) versions of 4 / 5 / 6. Any other value, such as 0 or 10, is rejected: `UnsupportedFeature: IMODE=10 is not supported yet (supported: 1 to 9) [m.options.IMODE]`. IMODEs 4 to 9 need `m.time` with at least two points: `InvalidModel: IMODE=4 needs m.time with at least 2 points, got 0 [m.time]` (IMODE 7 to 9 report the number of the matching mode 4 to 6). |
| `SOLVER` (3) | Ignored | The Rust backend has one built-in interior-point NLP solver (ADR-0005), so numeric solver selection does nothing and does not raise. Integer variables are always solved by branch and bound, whatever `SOLVER` says (A-39). |
| `SOLVER_EXTENSION` (0) | Honoured | `"RUST"` (case-insensitive, surrounding blanks allowed) routes `m.solve()` to the Rust backend when using `gekko_rust.install_extension()`. The bundled `gekko` package routes `m.solve()` directly to `gekko_rust.solve()`. |
| `RTOL` (1e-6), `OTOL` (1e-6) | Honoured | One convergence tolerance on the scaled KKT error: `tol = min(RTOL, OTOL)` (A-12). A value that is not a number, or gives a `tol` that is not positive and finite, is rejected: `ModelError: RTOL and OTOL must be positive, got RTOL=..., OTOL=...`. |
| `MAX_ITER` (250) | Honoured | Iteration limit of the interior-point method. Reaching it is a failure (`status` `"max_iterations"`, see [section 2](#2-output-options-written-after-a-solve)). Must be a non-negative whole number: `ModelError: MAX_ITER must be a non-negative integer, got 2.5`. |
| `MAX_TIME` (1e20) | Honoured | Wall-clock limit in seconds, checked once per iteration. Reaching it is a failure (`status` `"time_limit"`). Must be positive: `ModelError: MAX_TIME must be positive, got 0.0`. With `COLDSTART = 2` the limit covers the whole interval-by-interval start. |
| `SCALING` (1) | Ignored | The solver scales the objective internally; variables and constraints are not scaled, so scale badly conditioned models yourself. |
| `REDUCE` (0) | Honoured | Sets the maximum number of structural explicit-equation-to-intermediate elimination passes (`0` = off; `k >= 1` eliminates unbounded explicit algebraic equalities `s_k v_k + R(x) = c` into explicit intermediates solved forward outside the Newton step, with exact full-space primal and dual recovery; overridden by `intermediate_elimination` in `m.solver_options`). Separate mathematical tape reductions (identities, strength reductions, CSE, DCE) run automatically during compilation and are controlled by `"model_reduce on|off"`. See [Explicit intermediates](../numerical/intermediates.md). |
| `SEQUENTIAL` (0) | Ignored | IMODE 1 to 6 are always solved simultaneously. The sequential methods are the separate IMODE 7 to 9. |
| `DIAGLEVEL` (0) | Ignored | External diagnostic files are not written. Use `disp=True` and `m._rust_result` instead. |

### Discretization and horizon

| Option (GEKKO default) | Class | Behaviour on the Rust path |
|---|---|---|
| `NODES` (2) | Honoured | Collocation points per time step, including the step's start (IMODE 4 to 6). A value that is not whole is rejected: `InvalidModel: NODES=2.5 is not a whole number [m.options.NODES]`. Outside 2 to 6: `UnsupportedFeature: NODES=7 is outside the supported range 2..=6`. In IMODE 8 and 9 the problem is built on the grid points (`NODES` is not used for the collocation), and `NODES` only sets the points of `integrator lobatto` (see [section 4](#4-msolver_options)). Models with an `arx` object need `NODES = 2`. |
| `CTRL_HOR`, `CTRL_TIME`, `PRED_HOR`, `PRED_TIME` (1, 60, 1.0, 60.0) | Ignored | `m.time` defines the horizon, so these have no effect. Set `m.time`. |
| `TIME_SHIFT` (1) | Honoured | Dynamic modes, on a **repeated** solve of the same model: values you did not set move `TIME_SHIFT` steps toward `t_0` (last value repeated; FV/MV clipped to their bounds) at full double precision. See [estimation.md](../numerical/estimation.md). |
| `COLDSTART` (0) | Honoured | 0: warm start from the previous solve. 1 or more: for this solve FV/MV/CV `STATUS` are treated as 0 and IMODE 2/5 measurement terms are dropped, so the model is initialized as a pure simulation. 2 also starts the solve from an interval-by-interval solution. After a successful solve `COLDSTART` is reset to 0 (A-25). |
| `SENSITIVITY` (0) | Honoured (IMODE 1 and 3) | After a successful steady-state solve, writes `sensitivity.txt`, `sens_fv.txt`, `sens_mv.txt` and `sens_obj.txt` to `m.path` (A-44). In any other IMODE it is rejected: `UnsupportedFeature: SENSITIVITY=1 is supported only in IMODE 1 and 3, not IMODE 6 [m.options.SENSITIVITY]`. This is the only case where the Rust path writes files. |

### MPC and estimation tuning

| Option (GEKKO default) | Class | Behaviour on the Rust path |
|---|---|---|
| `CV_TYPE` (1) | Honoured (IMODE 3, 6, 9) | 1: l1 dead-band objective on `SPHI`/`SPLO`, and absolute MV moves. 2: squared error to `SP`, and squared moves. Any value other than 2 is treated as 1. |
| `EV_TYPE` (1) | Honoured (IMODE 2, 5, 8) | 1: absolute error with a `MEAS_GAP` dead band. 2: squared error. In IMODE 5 it also sets the norm of the MV move penalty. Other values are rejected: `UnsupportedFeature: EV_TYPE=3 is not supported (1: absolute error, 2: squared error) [m.options.EV_TYPE]`. |
| `CV_WGT_START` (0) | Honoured (IMODE 6, 9) | First time step that carries CV set-point terms. |
| `CV_WGT_SLOPE` (0.0) | Honoured (IMODE 6, 9) | Adds `slope * min(k, N-2)` to `WSP`/`WSPHI`/`WSPLO` at grid step `k` (`k-1` at the interior nodes of step `k`) (A-42). |
| `EV_WGT_SLOPE` (0.0) | Honoured (IMODE 5, 8) | Scales `WMEAS` and `WMODEL` at grid step `k` by `1 + slope * min(k, N-2)` (A-42). IMODE 2 rows are unweighted. |
| `MV_DCOST_SLOPE` (0.1) | Honoured (IMODE 6, 9) | Move `k` costs `DCOST * (1 + slope * (k-1))` (A-18). |
| `MV_STEP_HOR` (1) | Honoured (IMODE 6, 9) | MV is held for this many steps. A per-MV value of 1 or more overrides the global one. |
| `MV_TYPE` (0) | Honoured (IMODE 4–9) | 0: zero-order hold. 1: linear interpolation between MV end points (matters for `NODES` of 3 or more), for every MV, also one with `STATUS=0`. Inside a step the collocation nodes use the Gauss–Lobatto points rounded to three decimals (A-49). A per-MV `MV_TYPE` overrides it. |

Details of what each term does mathematically: [MV / CV / FV option semantics](../numerical/mpc-option-semantics.md).

### Files, web and platform (not applicable)

These legacy options control file I/O, web interfaces or platform executables. They are accepted
and ignored (the manifest status is "not applicable"): `WEB`, `WEB_MENU`, `WEB_REFRESH`,
`WEB_PLOT_FREQ`, `CSV_READ`, `CSV_WRITE`, `DBS_READ`, `DBS_WRITE`, `DBS_LEVEL`, `WSL_EXE`, `SPECS`,
`STREAM_LEVEL`.

### Other GEKKO options not read

GEKKO 1.3.3 also defines `AUTO_COLD`, `BNDS_CHK`, `CTRL_UNITS`, `FILTER`, `FRZE_CHK`, `HIST_HOR`,
`HIST_UNITS`, `ICD_CALC`, `LINEAR`, `MAX_MEMORY`, `MEAS_CHK`, `REPLAY`, `REQCTRLMODE`, `SPC_CHART`
and the input/output `BAD_CYCLES`. The Rust code does not read any of them; they have no effect
and never raise.

### Related model-level rejections

* `GEKKO(remote=True)` is rejected (`model.remote_true`): create the model with `remote=False`.
* Chemical compounds (`model.compounds`) are rejected.

---

## 2. Output options written after a solve

The Rust path writes solve results directly into `m.options.__dict__` and each variable's `VALUE`,
so the usual write protection of output options does not get in the way.

| Option | After a successful solve | After a failed solve |
|---|---|---|
| `APPSTATUS` | 1 | 0 |
| `SOLVESTATUS` | 1 | 0 |
| `OBJFCNVAL` | Objective value: minimize terms minus maximize terms | Not changed |
| `ITERATIONS` | Interior-point iterations (a retry, if any, is included) | Iterations used |
| `SOLVETIME` | Seconds spent in the Rust solver, excluding extraction and compilation | Seconds spent |
| `CYCLECOUNT` | Previous value + 1 | Not changed |
| `COLDSTART` | Reset to 0 if it was 1 or more | Not changed |
| `APPINFO`, `APPINFOCHG`, `CTRLMODE`, `BAD_CYCLES`, `CTRL_HOR`, `CTRL_TIME`, `PRED_HOR`, `PRED_TIME` | Never written (keep their GEKKO defaults or your values) | Never written |

GEKKO's own defaults (`APPSTATUS = 1`, `SOLVESTATUS = 1`) read as success, so the Rust path
overwrites them with 0 on failure instead of leaving them in place.

On a **successful** solve the Rust path also:

* writes `VALUE` of every parameter, variable and intermediate as a list (length 1 in the
  steady-state modes 1 to 3; one value per `m.time` point in the dynamic modes 4 to 9) and sets
  `value.change = False`;
* refreshes `BIAS` of each CV (see [section 3](#3-per-variable-options));
* keeps the state needed for the next call (measurement windows for IMODE 5, reference
  trajectories for `TR_INIT = 1`, the default set points of CVs) on the model object;
* warns (`RuntimeWarning`) and writes NaN for an intermediate that cannot be evaluated at the
  solution; the solve itself still counts as successful.

On a **failed** solve (`m._rust_result.success` is false):

* `APPSTATUS` and `SOLVESTATUS` are set to 0, `ITERATIONS` and `SOLVETIME` are written;
* variable, parameter and intermediate values are **not** changed, and `CYCLECOUNT` and
  `OBJFCNVAL` are not touched;
* with `debug >= 1` (the default) `gekko_rust.SolveError` is raised with the message
  `@error: Solution Not Found (gekko_rust status '<status>': <message>)`, the same text pattern
  GEKKO uses. With `debug = 0` nothing is raised: check `m.options.APPSTATUS` or
  `m._rust_result.success`.

`m._rust_result` is always set after a solve that reaches the solver. It is a
`gekko_rust.RustSolveResult` with the status, objective, iterations, residuals, multipliers, the
iteration log and the options that were used. The status is one of `converged`, `max_iterations`,
`time_limit`, `line_search_failed`, `regularization_failed`, `diverged`, `linear_solver_failed`,
`locally_infeasible`, `restoration_failed` and `complementarity_failed`. An error raised before
solving ([see above](#errors-raised-before-solving)) leaves `m._rust_result` unset and writes no
option at all.

An IMODE 4 simulation that ends `locally_infeasible` with the `"filter"` algorithm is retried
once from the interval-by-interval start of `COLDSTART = 2`; the retry shares the `MAX_ITER` and
`MAX_TIME` budget, and `m._rust_result.retry` describes it (A-31).

---

## 3. Per-variable options

Entities are written as in GEKKO (`m.FV`, `m.MV`, `m.SV`, `m.CV`, `m.Param`, `m.Var`). Every
per-variable option the Rust path reads must be a number: `InvalidModel: option STATUS must be a
number, got "on" [parameter x]`. `LOWER` and `UPPER` must be numbers with `LOWER <= UPPER`; array
or symbolic bounds are rejected (`entity.bound_not_scalar`).

Defaults shown are those the Rust path uses when the option is `None`. "IMODE" means where the
option has an effect; in other modes it is accepted and ignored.

### Options on every entity type

| Option | Class | Meaning |
|---|---|---|
| `LOWER`, `UPPER` | Honoured | Bounds. A value outside them is moved to the nearer limit before solving (A-19). |
| `VALUE` | Honoured | Initial value (and fixed value for a parameter). Dynamic modes accept one value per `m.time` point. |

### FV (fixed variable) and MV (manipulated variable)

| Option | Class | Meaning |
|---|---|---|
| `STATUS` | Honoured | 0 (default): fixed at its value. 1: decision variable. Decision in IMODE 3 (one value; A-11) and IMODE 6 and 9 (FV: one value over the horizon; MV: one value per step); in IMODE 2, 5 and 8 FV/MV with `STATUS = 1` are the estimated values. No effect in the simulation modes 1, 4 and 7. `COLDSTART >= 1` forces it to 0 for the solve. |
| `FSTATUS` | Honoured (0 or 1) | Feedback status, default 1: whether `MEAS` is used. A fractional value (a partial update) is rejected: `UnsupportedFeature: FSTATUS=0.5 (a partial measurement update) is not supported [parameter p]`. |
| `MEAS` | Honoured, limited | New measured value. Used only if you did **not** set the entity's values since the last solve (A-26): whole horizon in IMODE 4, and with `STATUS = 0` in IMODE 5 and 6; `t_0` of an IMODE 6 decision. Rejected in steady-state modes and on an IMODE 5 decision: `MEAS (measurement feedback) on this entity is not supported in IMODE 3 [parameter p]` with hint `set p.VALUE instead of MEAS`. |
| `DMAX` | Honoured | Hard limit on the change per time step (default: none; 1e20 counts as none). In IMODE 3 it limits the move from the MV's given value (A-43). For an FV it also limits the change from the previous cycle. |
| `DMAXHI`, `DMAXLO` | Honoured (MV, IMODE 6) | One-sided move limits up and down. Combined with `DMAX` by taking the tighter. |
| `DCOST` | Honoured (MV, IMODE 6 and 9) | Move-suppression weight, default 1e-5. Weighted by `1 + MV_DCOST_SLOPE * (k - 1)`, norm set by `CV_TYPE`. In IMODE 5 the cost of an MV with `STATUS = 0` is added as a constant. |
| `COST` | Honoured (MV and CV, IMODE 6) | Linear objective weight, default 0: positive minimizes, negative maximizes. |
| `MV_STEP_HOR` | Honoured (MV, IMODE 6) | Per-MV move-blocking horizon, overrides the global value when 1 or more. |
| `MV_TYPE` | Honoured (MV, IMODE 6) | See the global option; per-MV value overrides the global one. |
| `PSTATUS` | Honoured (value 1 only) | In IMODE 2 and 5, any `PSTATUS` other than 1 (a flagged-bad instrument) is rejected: `PSTATUS other than 1 (a bad instrument) is not supported`. |
| `NEWVAL`, `NXTVAL`, `PRED`, `DPRED`, `LSTVAL`, `AWS` | Not computed | GEKKO output options. The Rust path does not write them, so they keep their GEKKO values (typically `None`). Read the trajectory from `m._rust_result` or `.value` instead. |
| `CRITICAL`, `TIER`, `REQONCTRL`, `VDVL`, `VLACTION`, `VLHI`, `VLLO` | Ignored | Legacy validity and tiering options; not read. |

### SV (state variable)

| Option | Class | Meaning |
|---|---|---|
| `FSTATUS`, `MEAS` | Ignored | In steady state an SV is a plain variable. In dynamic modes it is a state variable. `SV.MEAS` after a first solve is rejected where a measurement would have to be applied (`sv.meas`). |
| `MODEL`, `PRED` | Not computed | Output options, not written. |

### CV (controlled variable)

CV tuning options apply in IMODE 3, 6, and 9 when `STATUS = 1`; in IMODE 2 and 5 a CV is fitted
to its measurements; in IMODE 4 they have no effect.

> **1-norm (`CV_TYPE = 1`, default) vs. 2-norm (`CV_TYPE = 2`):**
> `CV_TYPE = 1` uses `SPHI`, `SPLO`, `WSPHI`, `WSPLO`, and `TR_OPEN` (and populates `y.TR_HI` /
> `y.TR_LO`); `CV_TYPE = 2` uses `SP` and `WSP` (and populates `y.TR_SP`). Setting inactive options
> for the chosen `CV_TYPE` emits a `UserWarning`. See
> [Closed-loop MPC/MHE & state persistence](mpc-state-persistence.md#1-norm-cv_type1-vs-2-norm-cv_type2-cv-objectives--reference-trajectories).

| Option | Class | Meaning |
|---|---|---|
| `STATUS` | Honoured | 1 adds the set-point or dead-band objective (A-18, A-45). `COLDSTART >= 1` turns it off for the solve. |
| `SP` | Honoured (`CV_TYPE = 2` only) | Target when `CV_TYPE = 2` (ignored with a `UserWarning` when `CV_TYPE = 1`). Unset, it defaults to the CV's declared value (its scalar `VALUE`, else 1), frozen on the first solve (A-45). |
| `SPHI`, `SPLO` | Honoured (`CV_TYPE = 1` only) | Dead band when `CV_TYPE = 1` (ignored with a `UserWarning` when `CV_TYPE = 2`). On cycle 0, both `SPHI` and `SPLO` must be set to activate the band (setting only one warns and collapses to the declared value; use `±1e20` for one-sided control) (A-45). |
| `WSP`, `WSPHI`, `WSPLO` | Honoured | Weights on squared error (`WSP`, `CV_TYPE = 2`) and excursions above `SPHI` / below `SPLO` (`WSPHI`/`WSPLO`, `CV_TYPE = 1`). Default 20. |
| `TAU` | Honoured | Time constant of the reference trajectory, default 1 (A-18). |
| `TR_INIT` | Honoured | 0: trajectory starts at the set point. 1 or 2: starts at `y(t_0) + BIAS`; on repeated solves 1 continues the previous trajectory from the third solve on and 2 restarts every solve (A-28). |
| `TR_OPEN` | Honoured (`CV_TYPE = 1` only) | Opening of the dead-band trajectory funnel (with `TR_INIT >= 1`), default 1 (ignored with a `UserWarning` under `CV_TYPE = 2`). |
| `BIAS` | Honoured | Additive offset seen by set-point terms in IMODE 6/9: updated from `MEAS` after the first solve and written back to `CV.BIAS`. Note: `CV.value` remains the **unbiased** model trajectory (satisfying equations), while `CV.PRED` (`= value + BIAS`) tracks `SP`/`SPHI`/`SPLO` and aligns with `TR_SP`/`TR_HI`/`TR_LO`. Not used in IMODE 4 or 5. |
| `FSTATUS` | Honoured | Any fraction in `[0, 1]`. In IMODE 2 and 5: scales `WMEAS` by `FSTATUS` (default `1`). In IMODE 6: blends `BIAS = FSTATUS * (MEAS - y(t_0)) + (1 - FSTATUS) * prev_BIAS` (`STATUS = 1`) or `y(t_0)` (`STATUS = 0`). Values outside `[0, 1]` are rejected. |
| `MEAS` | Honoured, limited | IMODE 6: no effect on a first solve (A-22), later updates `BIAS`. IMODE 5: newest point of the estimation window. IMODE 4: ignored. Rejected in steady-state modes (`cv.meas`). A `MEAS` set together with new values is dropped, as GEKKO does. |
| `WMEAS`, `WMODEL` | Honoured (IMODE 2, 5, 8) | Weights on the measurement mismatch (default 20) and on the model change (default 2). |
| `MEAS_GAP` | Honoured (`EV_TYPE = 1`) | Dead band of half-width `MEAS_GAP / 2` around each measurement, default 1e-3. |
| `FDELAY` | Honoured (IMODE 5, 8) | Measurement delay in steps (the measurement sits at `t_(N-FDELAY)`), default 0. |
| `COST` | Honoured | See MV. |
| `TIER` | Honoured (IMODE 3, 6) | DMC priority tier (`>= 1`, smaller = higher priority; `0` or `None` = hard). Lifts `LOWER`/`UPPER` and `[SPLO, SPHI]` into soft prioritized constraints across the control window (`k >= CV_WGT_START`) so infeasible upsets give up lower-priority CVs first instead of failing. See [Reliability and model manipulations](reliability-and-reductions.md#2-tiered-constraint-and-equation-give-up). |
| `PRED`, `MODEL`, `LSTVAL` | Output (written) | `PRED`: biased trajectory `y + BIAS` in control modes (matches `SP`/`SPHI`/`SPLO`); `MODEL`: unbiased model scalar (`y[0]` in MPC, `y[-1]` in MHE); `LSTVAL`: `y[0]`. |
| `TR_SP`, `TR_HI`, `TR_LO` | Output (written) | Reference trajectories on `m.time` in biased units (matching `PRED`): `TR_SP` is populated for `CV_TYPE = 2` (`TR_HI`/`TR_LO` are `None`), and `TR_HI`/`TR_LO` are populated for `CV_TYPE = 1` (`TR_SP` is `None`). |
| `CRITICAL`, `VDVL`, `VLACTION`, `VLHI`, `VLLO` | Ignored | Not read. |

Every row is backed by tests listed in the [manifest](../compatibility/manifest.toml); the maths is
in [mpc-option-semantics.md](../numerical/mpc-option-semantics.md),
[estimation.md](../numerical/estimation.md) and
[dmc-mpc-reliability.md](../numerical/dmc-mpc-reliability.md).

---

## 4. `m.solver_options`

GEKKO's `m.solver_options` is a list of strings such as `"minlp_gap_tol 0.01"` (a dict is turned
into `"key value"` strings). The Rust path reads a small fixed vocabulary, and the vocabulary
depends on the IMODE:

* IMODE 1 to 6: the NLP, reliability/reduction, and branch-and-bound keys (first two tables).
* IMODE 7, 8 and 9: the shooting keys (third table).

**Any other entry is rejected before solving**, in either group, including entries that are valid
in the other group and unrecognized external solver options such as `max_iter 10` or `linear_solver ma57`:

```text
UnsupportedFeature: m.solver_options entry "max_iter 10": not an option the Rust solver reads [m.solver_options]
```

(in IMODE 7 to 9 the message ends `not an option of the Rust shooting methods`). Keys and values
are separated by white space and are case-sensitive. Entries are only checked when you solve, not
by `gekko_rust.check(m)` with its default purpose.

### IMODE 1 to 6: NLP, reliability, and model-manipulation options

| Entry | Accepted values | Default | Meaning |
|---|---|---|---|
| `hessian_approximation <mode>` | `exact`, `limited-memory`, `bfgs` | `exact` | Lagrangian Hessian used by the filter interior-point solver. `exact` uses exact second derivatives; `limited-memory` uses compact L-BFGS solved via Sherman–Morrison–Woodbury (scales to large sparse models without evaluating second derivatives); `bfgs` uses full dense damped BFGS. See [filter-line-search.md](../numerical/filter-line-search.md#31-optional-quasi-newton-hessian-approximations-bfgsrs). |
| `limited_memory_max_history N` | whole number >= 1 | 6 | Number of recent curvature pairs stored when `hessian_approximation limited-memory` is active. |
| `domain_guard <mode>` | `on`, `off`, `1`, `0`, `true`, `false` | `on` | Automatically protects `log`, `log10`, `sqrt`, `asin`, `acos`, fractional/variable `pow`, and `exp`/`sinh`/`cosh` overflow by tightening free variable bounds or inserting deduplicated bounded auxiliary guard variables. Pass `domain_guard off` to disable. See [Reliability and model manipulations](reliability-and-reductions.md#3-numerical-domain-protection). |
| `sqrt_reformulation <mode>` | `guard`, `smooth` | `guard` | `guard`: keeps `sqrt(g)` with `g >= 0`. `smooth`: replaces `sqrt(expr)` with `s >= 0` and smooth polynomial equality `s^2 - expr = 0` to eliminate the `sqrt'(0) = +inf` derivative singularity. |
| `model_reduce <mode>` | `on`, `off`, `1`, `0`, `true`, `false` | `on` | Enables or disables provably equivalent mathematical tape reductions (zero/one/sign identities, linear merging, constant reassociation, power/division strength reductions, function identities, commutative CSE and dead-slot compaction). Pass `model_reduce off` to emit the raw unreduced tape. See [Reliability and model manipulations](reliability-and-reductions.md#4-mathematical-tape-reductions). |
| `intermediate_elimination <mode>` | `off`, `0`, `false`, `on`, `true`, or whole number `>= 1` | `off` (unless `m.options.REDUCE >= 1`) | Automatically eliminates unbounded explicit algebraic equalities `s_k v_k + R(x) = c` into explicit intermediates solved forward outside the Newton step, with exact total AD chain rule and exact full-space multiplier recovery (`on` runs up to 3 passes; an integer sets the pass count, capped at 20). Overrides `m.options.REDUCE`. See [Explicit intermediates](../numerical/intermediates.md). |
| `intermediate_max_vars N` | whole number `>= 1` | `16` | Fill-in guard for `intermediate_elimination` / `REDUCE`: skip eliminating an explicit equation whose RHS depends on more than `N` distinct variables. |
| `tier_strategy <mode>` | `auto`, `iterative-release`, `lexicographic`, `exact-penalty` | `auto` | Strategy used when the model has prioritized constraints (`m.Equation(..., tier=k)` or `cv.TIER = k`). `auto` / `iterative-release` tries the hard solve first and releases tiers top-down only on failure; `lexicographic` cascades bottom-up from Tier 1; `exact-penalty` uses one augmented NLP with geometrically separated weights. |
| `equation_give_up <policy>` | `off`, `0`, `false`, `inequalities`, `equations`, `on`, `1`, `true`, `all` | `off` | Automatic conflict-directed fallback when un-tiered constraints are infeasible. `inequalities` releases violated user/control inequalities; `equations` / `on` also allows user algebraic equalities (keeping ODE dynamics hard); `all` also allows ODE dynamics as a last resort. Domain guards, collocation equations, and `DMAX` move limits are never released. |
| `control_horizon M` | whole number >= 1 | none (full horizon) | DMC control horizon applied to piecewise MVs in IMODE 6: MVs move for the first `M` steps and are held constant thereafter by sharing variables. |
| `move_blocking b1,b2,...` | comma-separated positive integers | none | Non-uniform DMC move-blocking schedule in IMODE 6 (for example `move_blocking 1,1,2,4`). |
| `warm_start_mu x` | positive finite number | none (cold start `0.1`) | Initial barrier parameter `μ₀` (and small initial bound push `1e-9`) for fast receding-horizon warm-started MPC cycles. |
| `step_method <mode>` | `halley-shamanskii`, `halley`, `chebyshev`, `full-halley`, `newton` | `halley-shamanskii` | Rust only. Step rule of the `filter`, `active-set`, and `semi-active` solvers: 4th-order Halley–Shamanskii (`halley-shamanskii`, default — Rational Halley plus a basin-gated Shamanskii refinement backsolve reusing the Newton/reduced/condensed KKT factorization), Rational / Subspace Halley (`halley`), 3rd-order Chebyshev corrector (`chebyshev`), Full Matrix / Midpoint Halley (`full-halley`, dedicated midpoint KKT factorization in `filter`), or classic 2nd-order Newton (`newton`). Automatically bypasses higher-order work on pure LPs/QPs under non-`always` gates; every candidate step is checked against the filter with automatic fallback. See [halley.md](../numerical/halley.md). |
| `third_order <source>` | `exact`, `schnabel-frank`, `hosu`, `fd` | `exact` | Rust only. How third-order curvature is obtained for `halley-shamanskii` / `halley` / `chebyshev`: exact directional third-order AD (`exact`, default — automatically switches to first-order-only `schnabel-frank` when `hessian_approximation` is `bfgs` or `limited-memory`), Schnabel–Frank (1984) low-rank tensor model (`schnabel-frank`, zero extra AD sweeps), Welzel (2024) limited-memory PSB Higher-Order Secant Update (`hosu`, requires exact Hessians), or central finite differences (`fd`). `full-halley` requires `exact` Hessians and `exact` midpoint second derivatives. |
| `third_order_history N` | whole number >= 1 | 5 | Rust only. Rolling history length for `third_order hosu` and `third_order schnabel-frank`. |
| `higher_order_gate <mode>` | `adaptive`, `always`, `residual`, `ratio` | `adaptive` | Rust only. Heuristic controlling when a higher-order step is attempted: `adaptive` (default — auto-bypasses LPs/QPs, skips heavy regularization `δ_w > 10²`, caps applied relative correction `<= 2.0`, basin-gates Shamanskii refinement to `δ_w = 0, α_H >= 0.9, r <= 0.5`, gentle rejection backoff), `always` (every eligible iteration once ready, including LPs/QPs), `residual` (non-quadratic, unregularized, `E_0 <= higher_order_tol`), or `ratio` (non-quadratic, unregularized after `higher_order_warmup` iterations with applied ratio `<= higher_order_ratio`). |
| `higher_order_tol x` | positive number | 1.0 | Rust only. Scaled KKT error threshold for `higher_order_gate residual`. |
| `higher_order_ratio x` | positive number | 0.5 | Rust only. Applied perturbation ratio bound for `higher_order_gate ratio`. |
| `higher_order_warmup N` | whole number >= 0 | 1 | Rust only. Minimum local iterations before higher-order steps activate under `higher_order_gate ratio`. |
| `algorithm <mode>` | `filter`, `interim`, `active-set`, `semi-active` | `filter` | Rust only. Selects the NLP solver algorithm: `filter` (filter interior-point method, default), `interim` (legacy plain IPM), `active-set` (reduced-space filter-SQP active-set solver; see [active-set.md](../numerical/active-set.md)), or `semi-active` (hybrid active/semi-active/inactive primal-dual filter solver with condensed inequality slacks; see [semi-active.md](../numerical/semi-active.md)). |
| `active_set_strategy <mode>` | `hybrid`, `classic`, `pdas` | `hybrid` | Rust only. Working-set update heuristic for `algorithm active-set`: `hybrid` (batch violated/tied activations + single-pivot refinement with sticky Bland anti-cycling), `classic` (single-pivot primal active-set), or `pdas` (primal-dual active-set with $\Psi$-hysteresis). |
| `active_set_max_minor N` | whole number >= 1 | 80 | Rust only. Maximum minor QP active-set iterations per major SQP iteration on nonlinear problems. |
| `active_set_tol x` | positive number | 1e-8 | Rust only. Primal feasibility tolerance for treating a bound or inequality as active. |
| `active_set_drop_tol x` | positive number | 0.1 | Rust only. Multiplier hysteresis scale used with the $\Psi$ identification measure in `active_set_strategy pdas`. |
| `active_set_soc <mode>` | `on`, `off`, `1`, `0`, `true`, `false` | `on` | Rust only. Enables second-order correction (SOC) reusing the factored reduced active-set KKT matrix. |
| `semi_active_active_tol x` | positive number | 1e-3 | Rust only. Primal gap and primal-dual ratio threshold for promoting a semi-active constraint to the exact active set ($\mathcal{S} \to \mathcal{A}$) in `algorithm semi-active`. |
| `semi_active_inactive_tol x` | positive number | 1e-1 | Rust only. Primal gap threshold for demoting a clearly interior semi-active constraint to the inactive set ($\mathcal{S} \to \mathcal{I}$) in `algorithm semi-active`. |
| `semi_active_enter_tol x` | positive number | 1e-2 | Rust only. Proximity threshold for pulling an inactive constraint into the semi-active set ($\mathcal{I} \to \mathcal{S}$) and classifying initial inequalities in `algorithm semi-active`. |
| `semi_active_max_switches N` | whole number >= 1 | 3 | Rust only. Maximum partition switches allowed per individual constraint before locking it in $\mathcal{S}$ to guarantee convergence. |
| `semi_active_init_inactive <mode>` | `on`, `off`, `1`, `0`, `true`, `false` | `off` | Rust only. Whether far-interior inequality constraints start in $\mathcal{I}$ (omitted from the initial KKT system) in `algorithm semi-active`. When `off` (default), inequalities start in $\mathcal{S}$ with condensed slacks and demote to $\mathcal{I}$ once confirmed interior. |
| `nlp_starts N` | whole number >= 1 | 1 | Rust only. Solve the model from your start and from N − 1 more points (the middle of each variable's bounds, then fixed-seed points in them; a side without a bound uses your value ± 10·max(1, \|value\|)), and return your start's answer unless another start converges to an objective lower by more than 1e-6·max(1, \|f\|). The answer is still a local optimum. Costs up to N solves; `m.options.ITERATIONS` is the total, `m._rust_result.multistart` lists each start's objective. A model with integer variables refuses N > 1: use `minlp_root_starts`. See [multistart.md](../numerical/multistart.md). |

### IMODE 1 to 6: integer variables (branch and bound)

These tune the search only when the model has integer variables (see
[minlp.md](../numerical/minlp.md)); they are still validated otherwise.

| Entry | Accepted values | Default | Meaning |
|---|---|---|---|
| `minlp_maximum_iterations N` | whole number >= 1 | 10000 | Maximum number of branch-and-bound nodes. |
| `minlp_max_iter_with_int_sol N` | whole number >= 1 | unlimited | Nodes allowed after the first integer solution is found. |
| `nlp_maximum_iterations N` | whole number >= 1 | the solver's `MAX_ITER` | Iteration limit of each node's NLP solve. |
| `minlp_as_nlp 0\|1` | `0` or `1` | 0 | 1: solve the continuous relaxation only and report it. |
| `minlp_branch_method N` | 1 depth first, 2 breadth first, 3 lowest leaf, 4 highest leaf | 1 | Node selection rule. |
| `minlp_integer_tol x` | number in (0, 0.5) | 1e-3 | A value within this distance of a whole number counts as integer. |
| `minlp_gap_tol x` | positive number | 1e-6 | Stop when the relative gap to the best bound (relative to `max(1, \|incumbent\|)`) is below this. |
| `minlp_print_level N` | integer | 0 | Accepted, display only. |
| `minlp_root_starts N` | whole number >= 1 | 4 | Rust only. Starting points of the root relaxation: your start, the middle of the bounds, then seeded points in them. The search runs from your start and then from every other root that reached a different local optimum. 1 turns this off. |
| `minlp_node_starts N` | whole number >= 1 | 2 | Rust only. Once the model shows itself nonconvex (two root optima, or a node relaxation below its parent's), every later node and integer-fixed solve also starts from the middle of the node's bounds (and seeded points for N > 2) and keeps the best. 1 turns this off; a convex model never uses it. |

Error texts (all `UnsupportedFeature`, feature `model.solver_options`):

| Bad entry | Message |
|---|---|
| `minlp_maximum_iterations 0` (or 1.5, `nlp_maximum_iterations 0`, `limited_memory_max_history 0`, `third_order_history 0`, `control_horizon 0`, `minlp_root_starts 0`, `minlp_node_starts 0`, `nlp_starts 0`, ...) | `m.solver_options entry "minlp_maximum_iterations 0": expected a whole number ≥ 1` |
| `higher_order_warmup -1` (or `1.5`) | `... expected a whole number ≥ 0` |
| `hessian_approximation sr1` | `... expected 'exact', 'limited-memory' or 'bfgs'` |
| `step_method cubic` | `... expected 'newton', 'chebyshev', 'halley', 'halley-shamanskii' or 'full-halley'` |
| `third_order spsa` | `... expected 'exact', 'hosu', 'schnabel-frank' or 'fd'` |
| `higher_order_gate never` | `... expected 'always', 'residual', 'ratio' or 'adaptive'` |
| `algorithm simplex` | `... expected 'filter', 'interim', 'active-set' or 'semi-active'` |
| `active_set_strategy greedy` | `... expected 'hybrid', 'classic' or 'pdas'` |
| `active_set_max_minor 0` / `semi_active_max_switches 0` | `... expected a whole number ≥ 1` |
| `active_set_tol 0` / `semi_active_active_tol 0` / `semi_active_inactive_tol 0` / `semi_active_enter_tol 0` | `... expected a positive number` |
| `active_set_drop_tol -1` | `... expected a non-negative number` |
| `active_set_soc maybe` / `semi_active_init_inactive maybe` / `domain_guard maybe` / `model_reduce maybe` | `... expected 'on' or 'off'` |
| `sqrt_reformulation cubic` | `... expected 'guard' or 'smooth'` |
| `tier_strategy greedy` | `... expected 'auto', 'iterative-release', 'lexicographic' or 'exact-penalty'` |
| `equation_give_up random` | `... expected 'off', 'inequalities', 'equations', 'on' or 'all'` |
| `move_blocking 1,0,2` | `... expected comma-separated positive integers, e.g. 1,1,2,4` |
| `warm_start_mu -1` | `... expected a positive number` |
| `minlp_branch_method 9` | `... expected 1 (depth first), 2 (breadth first), 3 (lowest leaf) or 4 (highest leaf)` |
| `minlp_integer_tol 0.7` | `... expected a number in (0, 0.5)` |
| `minlp_gap_tol -1` (or `higher_order_tol 0`, `higher_order_ratio -1`) | `... expected a positive number` |
| `nlp_starts 3` on a model with integer variables | `... a model with integer variables is searched by branch and bound; use minlp_root_starts and minlp_node_starts` |
| anything else (also a wrong word count, `minlp_as_nlp 2`) | `... not an option the Rust solver reads` |

The hint printed with them lists all accepted keys.

### IMODE 7, 8 and 9: shooting

IMODE 7 integrates the model; IMODE 8 and 9 solve the estimation and control problems by
shooting instead of collocation (see [shooting.md](../numerical/shooting.md)).

| Entry | Accepted values | Default | Meaning |
|---|---|---|---|
| `shooting single` / `shooting multiple` | `single`, `multiple` | `single` in IMODE 7, `multiple` in IMODE 8 and 9 | Single shooting integrates the whole horizon from the initial state; multiple shooting adds the state at each grid point as an unknown with continuity conditions. |
| `integrator radau` / `rk45` / `lobatto` | `radau`, `rk45`, `lobatto` | `radau` | Adaptive Radau IIA, adaptive Dormand-Prince RK45, or fixed-step Lobatto collocation applied once per interval with `NODES` points (matches simultaneous collocation on the same grid). |
| `integrator_rtol x` | positive finite number | 1e-8 | Relative tolerance of the adaptive integrators (`radau`, `rk45`). |
| `integrator_atol x` | positive finite number | 1e-10 | Absolute tolerance of the adaptive integrators. |
| `hessian bfgs` / `bfgs-dense` / `fd` | `bfgs`, `bfgs-dense`, `fd` | none given: structured Hessian with partitioned BFGS in multiple shooting, dense BFGS in single shooting | Lagrangian Hessian of the shooting problem. Only relevant to IMODE 8 and 9 (accepted, no effect in IMODE 7). `fd` uses finite differences of the exact gradient and is the remedy for singular arcs; `bfgs-dense` forces the dense BFGS in both methods. |

Error texts (`UnsupportedFeature`, feature `model.solver_options`):

| Bad entry | Message |
|---|---|
| `integrator_rtol -1`, `integrator_rtol 0`, `integrator_atol abc` | `m.solver_options entry "integrator_rtol -1": the tolerance must be a positive number` |
| anything else, e.g. `integrator euler`, `minlp_gap_tol 0.1` | `m.solver_options entry "...": not an option of the Rust shooting methods` |

with the hint `use 'shooting single|multiple', 'integrator radau|rk45|lobatto', 'hessian bfgs|bfgs-dense|fd', 'integrator_rtol <x>' or 'integrator_atol <x>'`.

Example:

```python
from gekko import GEKKO
import gekko_rust

m = GEKKO(remote=False)
m.options.IMODE = 9                       # MPC by shooting
m.options.SOLVER_EXTENSION = "RUST"
m.solver_options = [
    "shooting multiple",
    "integrator radau",
    "integrator_rtol 1e-9",
    "hessian fd",
]
# ... build time, variables, equations, objective ...
gekko_rust.install_extension()            # once per process
# m.solve(disp=False)
```

---

## 5. `gekko_rust.solve`

### `gekko_rust.solve`

```python
gekko_rust.solve(
    m,
    disp=True,
    debug=1,
    algorithm=None,
    linear_solver="auto",
    mu_strategy="adaptive",
    hessian_approximation=None,
    limited_memory_max_history=None,
    step_method=None,
    third_order=None,
    third_order_history=None,
    higher_order_gate=None,
    higher_order_tol=None,
    higher_order_ratio=None,
    higher_order_warmup=None,
    active_set_strategy=None,
    active_set_max_minor=None,
    active_set_tol=None,
    active_set_drop_tol=None,
    active_set_soc=None,
    semi_active_active_tol=None,
    semi_active_inactive_tol=None,
    semi_active_enter_tol=None,
    semi_active_max_switches=None,
    semi_active_init_inactive=None,
)
```

Solves the GEKKO model `m` in Rust and writes the results back. Equivalent to `m.solve(disp, debug)`
with `m.options.SOLVER_EXTENSION = "RUST"` once the extension is installed. It handles IMODE 1 to 9. Returns a `RustSolveResult`, which is also
stored as `m._rust_result`.

| Argument | Values | Meaning |
|---|---|---|
| `m` | a `GEKKO` model | The model. Its GEKKO version must be 1.3.3, else `UnsupportedGekkoVersion` (set `GEKKO_RUST_ALLOW_UNTESTED_GEKKO=1` to try another version, unsupported). |
| `disp` | `True` (default), `False` | Print the iteration log and a summary. The final line is ` Successful solution (gekko_rust)` on success. |
| `debug` | 1 (default), 0 | With 1 or more, a failed solve raises `SolveError`. With 0 it does not; check `m.options.APPSTATUS` or `m._rust_result.success`. Errors before solving (`ModelError`) are raised regardless. |
| `algorithm` | `None` (default), `"filter"`, `"interim"`, `"active-set"`, `"semi-active"` | Overrides `m.solver_options` (`None` honours `m.solver_options`, default `"filter"`). `"filter"`: the robust interior-point method with filter line search, feasibility restoration and inertia correction; `"active-set"`: reduced-space filter-SQP active-set solver (see [active-set.md](../numerical/active-set.md)); `"semi-active"`: hybrid active/semi-active/inactive primal-dual filter solver with condensed slacks (see [semi-active.md](../numerical/semi-active.md)); `"interim"`: the earlier plain IPM kept as an independent check. Anything else raises `ValueError`. |
| `linear_solver` | `"auto"` (default), `"dense"`, `"sparse"`, `"sparse-static"` | Linear algebra of the Newton steps. `"auto"`: dense when `n + m <= 50`, sparse above. `"dense"`: dense factorization. `"sparse"`: sparse LDL^T with a threshold-pivoting fallback for zero and small pivots (ADR-0016). `"sparse-static"`: the sparse factorization without pivoting. Anything else: `ValueError: linear_solver must be 'auto', 'dense', 'sparse' or 'sparse-static', got 'ma57'`. |
| `mu_strategy` | `"adaptive"` (default), `"adaptive-quality-function"`, `"monotone"` | Barrier parameter update strategy of the filter and semi-active methods (see [filter-line-search.md](../numerical/filter-line-search.md#21-barrier-parameter-update)). Anything else raises `ValueError`. |
| `hessian_approximation` | `None` (default), `"exact"`, `"limited-memory"`, `"bfgs"` | Overrides `m.solver_options` for the Lagrangian Hessian approximation of the filter, active-set, and semi-active methods (`None` honours `m.solver_options`, default `"exact"`). Anything else raises `ValueError`. |
| `limited_memory_max_history` | `None` (default), whole number >= 1 | Overrides the L-BFGS curvature history length (default 6). Values `< 1` raise `ValueError`. |
| `step_method` | `None` (default), `"halley-shamanskii"`, `"halley"`, `"chebyshev"`, `"full-halley"`, `"newton"` | Overrides `m.solver_options` for the filter method's step rule (`None` honours `m.solver_options`, default `"halley-shamanskii"`). Incompatible combinations (such as explicitly passing `algorithm="interim"` with a higher-order step, or `step_method="full-halley"` with non-exact Hessians or non-`"exact"` `third_order`) raise `UnsupportedFeatureError` before solving. |
| `third_order` | `None` (default), `"exact"`, `"schnabel-frank"`, `"hosu"`, `"fd"` | Overrides `m.solver_options` for the third-order derivative source (default `"exact"`; automatically resolves to `"schnabel-frank"` when `third_order=None` and `hessian_approximation` is `"bfgs"` or `"limited-memory"`). |
| `third_order_history` | `None` (default), whole number >= 1 | Overrides the rolling history length for `"hosu"` and `"schnabel-frank"` (default 5). Values `< 1` raise `ValueError`. |
| `higher_order_gate` | `None` (default), `"adaptive"`, `"always"`, `"residual"`, `"ratio"` | Overrides `m.solver_options` for the higher-order gating heuristic (default `"adaptive"`). |
| `higher_order_tol` | `None` (default), positive float | Overrides the scaled KKT residual threshold for `"residual"` gating (default `1.0`). |
| `higher_order_ratio` | `None` (default), positive float | Overrides the applied correction-ratio cap for `"ratio"` gating (default `0.5`). |
| `higher_order_warmup` | `None` (default), whole number >= 0 | Overrides the local warmup iteration count for `"ratio"` gating (default `1`). |
| `active_set_strategy` | `None` (default), `"hybrid"`, `"classic"`, `"pdas"` | Overrides `m.solver_options` for the active-set working-set update strategy (default `"hybrid"`). |
| `active_set_max_minor` | `None` (default), whole number >= 1 | Overrides the per-major-iteration minor QP iteration budget (default `80`). |
| `active_set_tol` | `None` (default), positive float | Overrides the primal active-set tolerance (default `1e-8`). |
| `active_set_drop_tol` | `None` (default), positive float | Overrides the $\Psi$ dual drop hysteresis factor (default `0.1`). |
| `active_set_soc` | `None` (default), `bool` | Overrides whether second-order correction is enabled for `algorithm="active-set"` (default `True`). |
| `semi_active_active_tol` | `None` (default), positive float | Overrides the $\mathcal{S} \to \mathcal{A}$ promotion tolerance for `algorithm="semi-active"` (default `1e-3`). |
| `semi_active_inactive_tol` | `None` (default), positive float | Overrides the $\mathcal{S} \to \mathcal{I}$ demotion gap tolerance for `algorithm="semi-active"` (default `1e-1`). |
| `semi_active_enter_tol` | `None` (default), positive float | Overrides the $\mathcal{I} \to \mathcal{S}$ entry threshold for `algorithm="semi-active"` (default `1e-2`). |
| `semi_active_max_switches` | `None` (default), whole number >= 1 | Overrides the per-constraint partition switch cap before locking in $\mathcal{S}$ (default `3`). |
| `semi_active_init_inactive` | `None` (default), `bool` | Overrides whether far-interior inequalities start in $\mathcal{I}$ (default `False`). |

`m.solve()` always uses the defaults (`filter`, `auto`, `adaptive` barrier update, `halley-shamanskii` + `exact` + `adaptive` gate, and whatever `m.solver_options` sets for `algorithm`, active-set, semi-active, Hessian, and higher-order step options). Higher-order acceptance statistics are exposed on `m._rust_result.halley_attempted` and `m._rust_result.halley_accepted`; active-set and semi-active statistics are exposed on `m._rust_result.active_set_stats`. Tolerance, iteration and time limits are
taken from `m.options` as in [section 1](#1-global-options-moptions). `gekko_rust.solver_options(m)`
returns the settings that will be used, as `{"tol": ..., "max_iter": ..., "max_time": ...}`.
In IMODE 7 (integration, no NLP) `algorithm` and `linear_solver` have no effect.

### Related functions

* `gekko_rust.install_extension()` / `uninstall_extension()`: make `m.solve()` honour
  `SOLVER_EXTENSION = "RUST"` at run time (idempotent).
* `gekko_rust.check(m, purpose="evaluate")`: diagnostics without solving. Use `purpose="solve"` for
  the stricter checks (such as the `m.solver_options` vocabulary).
* `gekko_rust.inspect(m)` and `gekko_rust.compile_model(m)`: the extracted model and the compiled
  model, for debugging.
