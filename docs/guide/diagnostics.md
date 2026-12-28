# Diagnostics and troubleshooting

This page covers what `gekko_rust` tells you when something goes wrong: the exceptions you can
catch, the diagnostics returned by `gekko_rust.check`, what a failed solve leaves behind, the
`m._rust_result` object, how to read the iteration log, and what to try when a model does not
solve.

## Exceptions

All exceptions raised by `gekko_rust` derive from `GekkoRustError`, except
`UnsupportedGekkoVersion`, which derives from `RuntimeError`. All of them are importable from the
top-level package (`from gekko_rust import ModelError, SolveError, ...`).

```text
Exception
├── GekkoRustError
│   ├── ModelError                  model cannot be compiled (invalid or unsupported)
│   │   ├── ParseError              a GEKKO expression or AST is malformed
│   │   └── UnsupportedFeatureError the model uses a feature outside the supported scope
│   ├── DomainEvaluationError       a function was evaluated outside its domain
│   ├── InternalError               a defect in gekko_rust itself
│   └── SolveError                  the solver did not converge (raised by solve())
└── RuntimeError
    └── UnsupportedGekkoVersion     installed GEKKO is not a tested version
```

| Exception | Raised | Typical cause |
|---|---|---|
| `GekkoRustError` | base class | catch this to handle everything below except `UnsupportedGekkoVersion` |
| `ModelError` | before solving | unknown or duplicate name, invalid model structure, a bad option value (for example `RTOL <= 0`, `MAX_ITER` not a whole number) |
| `ParseError` | before solving | an expression or AST of the model is malformed (for example, an equation without a relational operator or a malformed raw string) |
| `UnsupportedFeatureError` | before solving | the model uses something the Rust path rejects, such as `GEKKO(remote=True)`, `m.Raw`, chemical compounds, or an unsupported option string |
| `DomainEvaluationError` | before or during solving | `log(0)`, `sqrt(-1)`, division by zero or a non-finite value at the starting point or at the data you supplied. Values are never silently replaced by zero |
| `InternalError` | any time | a bug in `gekko_rust` (including a caught Rust panic). Please report it with the model |
| `SolveError` | **after** solving | the solver ended without converging and `debug >= 1` (the default). The full diagnostics are in `.result` |
| `UnsupportedGekkoVersion` | before solving, when the model is read | the installed GEKKO is not 1.3.3. Set the environment variable `GEKKO_RUST_ALLOW_UNTESTED_GEKKO=1` to proceed with a warning, unsupported |

Two details worth knowing:

- Everything that goes wrong in reading, checking or compiling the model is raised before the
  solver starts, and lists every problem found, not only the first. The exception text is the
  formatted diagnostics (see below). The same diagnostics are available as a list of dicts on
  the exception's `.diagnostics` attribute.
- Some diagnostic kinds have no class of their own: `UnknownName`, `DuplicateName` and
  `InvalidModel` are raised as plain `ModelError`, and `DimensionMismatch` is raised as a built-in
  `ValueError`.

```python
import gekko_rust
from gekko_rust import GekkoRustError, ModelError, SolveError

gekko_rust.install_extension()      # makes m.solve() honour SOLVER_EXTENSION = "RUST"
m.options.SOLVER_EXTENSION = "RUST"

try:
    m.solve(disp=False)
except SolveError as e:
    print("did not converge:", e.result.status, e.result.message)
except ModelError as e:
    for d in e.diagnostics:             # list of dicts, same keys as check()
        print(d["text"])
except GekkoRustError as e:
    print("other gekko_rust error:", e)
```

## `gekko_rust.check`

`gekko_rust.check(m, purpose="evaluate")` reads the model without solving it and returns a list of
diagnostics. An empty list means no problem was found. `purpose` is `"evaluate"` or `"solve"`;
use `"solve"` to see everything that would stop `m.solve()`, since solving is stricter (anything
else raises `ValueError`).

Each item is a dict:

| Key | Type | Meaning |
|---|---|---|
| `kind` | Category, one of the kinds in the next table |
| `message` | Human-readable explanation |
| `entity` | The model entity concerned, for example `"equation 3"` or an option name such as `"m.options.IMODE"` |
| `source` | The source text concerned, usually the GEKKO equation string |
| `span` | Byte range inside `source` |
| `feature` | Feature id from the [compatibility manifest](../compatibility/manifest.toml) for unsupported features, for example `model.remote_true` |
| `remediation` | A suggested fix, present only when it is reliable |
| `text` | The whole diagnostic formatted for reading |

Diagnostic kinds (`ErrorKind` in `crates/gekko-rs-core/src/diag.rs`):

| `kind` | Meaning | Raised as |
|---|---|---|
| `ParseError` | Malformed expression or AST (missing/nested relation, or bad raw string) | `ParseError` |
| `UnknownName` | A name that does not refer to any model entity | `ModelError` |
| `DuplicateName` | The same name is used by two entities | `ModelError` |
| `UnsupportedFeature` | A feature outside the supported scope | `UnsupportedFeatureError` |
| `InvalidModel` | Structurally invalid model, for example a wrong array length or a non-numeric option | `ModelError` |
| `DimensionMismatch` | An input vector of the wrong size | `ValueError` |
| `DomainEvaluationError` | A function evaluated outside its domain or a non-finite value | `DomainEvaluationError` |
| `InternalError` | A defect in GEKKO-RS itself | `InternalError` |

### The `text` format

`text` is built as follows: the kind and message first, then the entity in square brackets, then
the source on its own line prefixed `in:`, then a caret line under the span, then a hint. Lines
are only present when the corresponding field is set.

An unsupported-feature diagnostic, here for a model that uses GEKKO's chemical library:

```text
UnsupportedFeature: chemical compounds are not supported
```

Its dict has `kind == "UnsupportedFeature"` and `feature == "model.compounds"`; `entity`,
`source`, `span` and `remediation` are `None`. A domain error names the equation and shows its
text:

```text
DomainEvaluationError: log of non-positive value (-1) [equation 1]
  in: log(v1)=1
```

A parse error with an entity, source, caret and hint looks like this (taken from the unit test
of the formatter in `diag.rs`; the caret sits under the characters of `span`):

```text
ParseError: unexpected '*' [equation 1]
  in: 1+*2
        ^
  hint: check operators
```

Diagnostics for a model with several problems are all reported, in the order found, and the first is the primary one and decides the exception class.

## What a failed solve does

When the solver ends without converging (every status other than `converged`):

- `m.options.APPSTATUS` and `m.options.SOLVESTATUS` are set to `0`. GEKKO's defaults read as
  success, so they are never left in place.
- Variable, parameter and intermediate values in the model are **not touched**: `m.x.VALUE` still
  holds what it held before the solve. `OBJFCNVAL` and `CYCLECOUNT` are not updated.
- `ITERATIONS` and `SOLVETIME` are still written.
- `m._rust_result` is set to a `RustSolveResult` with the full diagnostics.
- If `debug >= 1` (the default of `m.solve`), a `SolveError` is raised, with a message like
  `@error: Solution Not Found (gekko_rust status 'max_iterations': maximum iterations (250) reached)`.
  GEKKO itself raises on `@error` in the same way. With `m.solve(debug=0)` no exception is raised
  and you must check `m.options.APPSTATUS` or `m._rust_result.success` yourself.

On success, values are written back as GEKKO's own `load_results` would (`VALUE` as a list, one
value per time point in dynamic modes), `APPSTATUS = SOLVESTATUS = 1`, `OBJFCNVAL`, `ITERATIONS`,
`SOLVETIME` are set and `CYCLECOUNT` is incremented. If an intermediate cannot be evaluated at the
solution, it is written back as NaN and a `RuntimeWarning` is issued (`intermediates_error` holds
the reason).

## `m._rust_result`

After every solve (successful or not) `m._rust_result` is a `RustSolveResult`. `SolveError`
carries the same object as `.result`. Dynamic models (IMODE 4 to 9) have per-node data, described
below.

| Attribute | Meaning |
|---|---|
| `status` | Termination status string; see [status strings](#status-strings) |
| `success` | `True` when `status` is `"converged"` or `"acceptable"` |
| `message` | Explanation of the status |
| `objective` | Final objective value (`NaN` in IMODE 7 if it cannot be evaluated) |
| `iterations` | Interior-point iterations. For an IMODE 4 retry it counts every solve (see `retry`) |
| `solve_time` | Wall-clock seconds in the solver |
| `primal_infeasibility` | Largest constraint violation at the final point |
| `dual_infeasibility` | Largest component of the Lagrangian gradient (unscaled) |
| `complementarity` | Final complementarity error |
| `scaled_error` | The scaled optimality error that is compared with the tolerance |
| `domain_guards` | Number of automatic numerical domain guards applied before solving (`0` when disabled or none needed) |
| `released_equations` | List of dicts for constraints/equations relaxed by tiered give-up or `equation_give_up` (`constraint_index`, `label`, `tier`, `release_step`, `violation`) |
| `reduction_stats` | Dict of mathematical tape reduction statistics (`enabled`, `ops_before`, `ops_after`, `ops_removed`, …) |
| `x`, `variable_names` | Final value and name of every variable the solver sees, in the same order. In dynamic models there is one entry per collocation node, named like `name[k]` or `name[k.j]` |
| `aliases` | Pairs `(alias, target)` for variables merged by `Connection(a, b)` |
| `parameters`, `parameter_names` | Parameter values used and their names |
| `intermediates`, `intermediate_names` | Intermediate values at the solution (`NaN` where one cannot be evaluated) |
| `intermediates_error` | Text naming the first intermediate that failed, else `None` |
| `constraints`, `constraint_labels` | Value (lhs minus rhs) and label of every constraint row at the solution |
| `lambda_` | Constraint multipliers, one per constraint row |
| `z_lower`, `z_upper` | Bound multipliers, one per variable |
| `log` | Iteration log: a list of dicts with the keys of `gekko_rust.solve.LOG_COLUMNS` (see [reading the log](#reading-the-iteration-log)) |
| `options` | The solver settings used: `tol`, `max_iter`, `max_time`, `algorithm` |
| `time` | The time grid (dynamic models), else `None` |
| `trajectories` | Dict: GEKKO entity name to its values on `time` (dynamic models) |
| `cold_start` | With `COLDSTART = 2`: `(intervals solved one at a time, index of the interval that failed or None)`; else `None` |
| `notes` | Remarks about the transcription that do not change the problem, for example a tie between two copies that are one variable, dropped |
| `integrator` | IMODE 7 to 9: dict with the method and step counts (see below); else `None` |
| `costates` | IMODE 8 and 9: GEKKO name of each differential variable to its costate values on `t_0 ... t_N`; else `None` |
| `minlp` | Models with integer variables: branch-and-bound summary; else `None` |
| `retry` | IMODE 4 only: details of the retry from the sequential start, or `None` when there was none |

Notes on the dictionary-valued attributes:

- `minlp` has the keys `integers`, `nodes`, `nlp_solves`, `incumbent` (`None` if no integer
  solution was found), `best_bound`, `unresolved` (nodes that could not be resolved, so the search
  was not exhaustive) and `stop` (why the search ended). See [minlp.md](../numerical/minlp.md).
- `integrator` (IMODE 7) has `method`, `steps`, `rejected` and `newton_iterations`; in IMODE 8 and
  9 it has `imode`, `method`, `integrations`, `steps` and `rejected`. Other keys may be present
  (for example the Hessian type and a profile in IMODE 8/9); see [shooting.md](../numerical/shooting.md).
- `retry` has `first_status`, `first_iterations`, `sequential`, `sequential_status`,
  `extra_iterations` and `extra_solve_time`.
- `lambda_`, `z_lower` and `z_upper` are zeros in IMODE 7 (a simulation by integration has no
  multipliers). In IMODE 8 and 9 they are the multipliers of the equivalent IMODE 5/6 problem
  ([shooting-pins.md](../numerical/shooting-pins.md) section 5).

### Status strings

`status` is one of the following. `converged` and `acceptable` are successes.

| `status` | Meaning |
|---|---|
| `converged` | The scaled optimality error is within the tolerance. In the integer case: an integer solution was found |
| `acceptable` | Solved to an acceptable tolerance level (filter method, matching IPOPT's "Solved To Acceptable Level") |
| `max_iterations` | `MAX_ITER` was reached (also reported when a branch-and-bound node limit stops a search without a solution) |
| `time_limit` | `MAX_TIME` was reached |
| `line_search_failed` | The line search could not make progress (often a sign of local infeasibility) |
| `regularization_failed` | The Hessian correction could not produce a usable KKT matrix |
| `diverged` | The iterates grew without bound |
| `linear_solver_failed` | The linear algebra failed; `message` carries the reason |
| `locally_infeasible` | Feasibility restoration converged to a point that minimizes the constraint violation locally but is not feasible. The model may be infeasible, or the start is in the wrong basin. Also returned when branch and bound finds no integer solution |
| `restoration_failed` | Feasibility restoration could not make progress |
| `complementarity_failed` | Converged, but a complementarity condition (from `abs2`, `max2`, `min2`, `pwl` and similar) is still above tolerance |
| `integration_failed` | IMODE 7 only: the integrator failed; the message says at which time |
| `bound_violated` | IMODE 7 only: after integration a variable is outside its bounds on the grid (or an integer variable is not a whole number, which is reported as `locally_infeasible`) |

`max_iterations`, `time_limit`, `line_search_failed`, `regularization_failed`, `diverged`,
`linear_solver_failed`, `locally_infeasible`, `restoration_failed` and `complementarity_failed`
are the values the NLP solver reports (`SolveStatus` in `crates/gekko-rs-solvers/src/ipm.rs`).
`integration_failed` and `bound_violated` are reported only by the IMODE 7 integration path.

## Reading the iteration log

`m.solve(disp=True)` (the default) prints a block like this one, for a two-variable model
(`x + y = 3`, minimize `(x - 2)² + y²`):

```text
--------------------------------------------------------------------------
 gekko_rust: Rust interior-point solver (filter method, ADR-0007)
 Variables: 2   Constraints: 1
 Options: tol=1e-06 max_iter=250
--------------------------------------------------------------------------
 iter    objective      inf_pr    inf_du   lg(mu)  lg(rg)  alpha_du  alpha_pr  ls
    0   5.0000000e+00  0.00e+00  3.50e+00    -1.0       -  0.00e+00  0.00e+00   0
    1   6.5680000e-01  0.00e+00  1.13e+00    -1.0       -  4.67e-01  1.00e+00   0
    2   5.0023909e-01  0.00e+00  2.15e-16    -1.0       -  1.00e+00  1.00e+00   0
    3   5.0000021e-01  0.00e+00  5.13e-16    -2.5       -  1.00e+00  1.00e+00   0
    4   5.0000000e-01  0.00e+00  4.94e-17    -3.8       -  1.00e+00  1.00e+00   0
    5   5.0000000e-01  0.00e+00  2.96e-17    -5.7       -  1.00e+00  1.00e+00   0
    6   5.0000000e-01  4.44e-16  3.32e-16    -7.0       -  1.00e+00  1.00e+00   0
--------------------------------------------------------------------------
 Status:        converged (converged in 6 iterations (0 restoration phases))
 Iterations:    6
 Objective:     5.0000000000e-01
 Primal infeas: 4.441e-16
 Dual infeas:   3.315e-16
 Solve time:    0.0003 s
--------------------------------------------------------------------------
 Successful solution (gekko_rust)
```

### Columns

Each row of `m._rust_result.log` is a dict with these keys (`LOG_COLUMNS`), printed as follows:

| Printed column | Key | Meaning |
|---|---|---|
| `iter` | Iteration number, 0 is the starting point. An `r` right after the number marks an iteration of the feasibility restoration phase (`restoration` is `True`) |
| `objective` | Objective value |
| `inf_pr` | Primal infeasibility, the largest constraint violation |
| `inf_du` | Dual infeasibility, the largest component of the Lagrangian gradient |
| `lg(mu)` | `mu` | log10 of the barrier parameter (printed `-inf` when it is 0). The log stores `mu` itself |
| `lg(rg)` | `delta_w` | log10 of the Hessian regularization `delta_w`, or `-` when none was needed. A value that stays large means the solver keeps having to correct the Hessian |
| `alpha_du` | Dual step length |
| `alpha_pr` | Primal step length. Tiny values (for example 1e-7) repeated over many iterations mean the line search is making no progress |
| `ls` | Number of line-search backtracks in this iteration |

A healthy run shows `inf_pr` falling to the tolerance, `inf_du` and `lg(mu)` decreasing together,
and `alpha_pr` near 1 at the end. Many `r` rows mean the solver is fighting infeasibility.

### Header lines

Besides the first three lines (solver, variable and constraint counts, tolerance and iteration
limit), these lines can appear before the table when they apply:

| Header line | Meaning |
|---|---|
| ` COLDSTART=2: sequential start over N interval(s), all converged` or `stopped at interval K` | `COLDSTART = 2`: the model was first solved interval by interval, and that solution starts the full solve. `stopped at interval K` means the interval-by-interval pass failed there (see `cold_start`) |
| ` Note: ...` | A remark from the transcription that does not change the problem (see `notes`) |
| ` IMODE 7: integrated by <method> (N steps, R rejected, K Newton iterations on continuity)` | IMODE 7: how the simulation was integrated (single or multiple shooting, Radau, RK45 or Lobatto). `rejected` counts steps the error control rejected |
| ` IMODE 8: solved by <method> (I horizon integrations, N steps, R rejected)` (or IMODE 9) | Same for the shooting estimation or control problem |
| ` Integer variables: n, branch and bound <stop> after N node(s), M NLP solve(s); incumbent ..., best bound ...` | Integer variables were present. A following line ` U node(s) unresolved: the search is not exhaustive` means some nodes could not be settled |
| ` IMODE 4: first solve ended <status> after N iteration(s); retried once from the sequential start (A-31), start solved` | IMODE 4 only: the simultaneous solve ended `locally_infeasible`, so it was repeated once from the COLDSTART = 2 style start ([assumption A-31](../compatibility/gekko-1.3.3-integration-contracts.md#13-assumptions-and-open-questions)). The start is `solved` if the sequential pass converged, otherwise its status is shown. The retry shares the `MAX_ITER` and `MAX_TIME` budget; reported iterations and times add up all solves |

Below the table, the summary shows the status and message, the iteration count, the objective, the
primal and dual infeasibilities and the solve time. `Successful solution (gekko_rust)` is printed
only on success.

## Troubleshooting

Start with `gekko_rust.check(m, "solve")`. If it is empty, look at `m._rust_result.status` and
at the end of the log. Then use the table.

| Symptom | Likely cause | What to try |
|---|---|---|
| `UnsupportedFeatureError` before solving | A feature the Rust path does not implement | Read the diagnostic's `feature` and `remediation`. The [manifest](../compatibility/manifest.toml) lists every feature and its status |
| `DomainEvaluationError` naming an equation or intermediate | A `log`, `sqrt` or division evaluated at a bad point, usually the initial guess | Give variables initial values (`m.Var(value=...)`) and bounds that keep the argument in its domain (`lb=1e-6` for a `log` argument) |
| `max_iterations` | Slow progress or a hard problem | Raise `m.options.MAX_ITER`. The default is 250. First look at the log: if `inf_pr` or `alpha_pr` stalls, more iterations will not help and the guess or scaling is the issue |
| `locally_infeasible` | Restoration found a local minimum of the violation. The problem may be truly infeasible, or the start is in a bad region | Check the constraints for contradictions and loosen bounds to see if it solves. Try different initial guesses. With integer variables it means no integer solution was found |
| `restoration_failed` or `line_search_failed` | The solver cannot find a descent step, often from a very poor start or badly scaled rows | Better initial values and finite bounds. Rescale variables so they are of order 1. Avoid unbounded variables |
| `diverged` | An unbounded direction, for example a missing bound | Add bounds to variables that can run away |
| `regularization_failed` or `linear_solver_failed` | A singular or very ill-conditioned KKT matrix | Look for redundant equations or variables that appear nowhere in the equations. `gekko_rust.solve(m, linear_solver=...)` lets you try the other factorization (`"dense"` or `"sparse"`) |
| `complementarity_failed` | An `abs2`/`max2`/`min2`/`pwl` condition is still above tolerance | Start from a point closer to the solution |
| `time_limit` | `MAX_TIME` was reached | Raise `m.options.MAX_TIME` |
| IMODE 4 ends `locally_infeasible` after a retry | The simultaneous solve and the interval-by-interval start both failed | Check `m._rust_result.retry` and `cold_start`. Try `m.options.COLDSTART = 2` to start from the interval-by-interval solution directly |
| A dynamic problem fails from the default start | The collocated problem is large and the guess is far away | Set `m.options.COLDSTART = 2` (interval-by-interval start) for the first solve, or `COLDSTART = 1`, which turns decisions, set points and measurement terms off for that solve and is reset to 0 on success. Give state variables sensible initial values |
| Different local optimum | The problem is nonconvex and has more than one local optimum, or the optimum is not unique | Try different initial guesses or enable `nlp_starts N` in `m.solver_options`. Check candidate points with the constraint residuals in `m._rust_result.constraints` |
| IMODE 7 to 9 numbers differ from IMODE 4 to 6 | Adaptive integrators give the accurate ODE solution, whereas collocation includes discretization error on coarse grids | `m.solver_options = ['integrator lobatto']` uses fixed-step Lobatto collocation matching IMODE 4–6 on the same grid |
| IMODE 7 `integration_failed` | The ODE has a singularity or goes out of range on the path | Check the model for a finite-time blow-up. Try `integrator rk45` for a non-stiff model or `integrator_rtol`/`integrator_atol` |
| IMODE 8 or 9 stops at `max_iterations` or `line_search_failed` | Hard shooting problem (a singular arc, for example) | Try `integrator lobatto`, a different `hessian` (`bfgs`, `bfgs-dense`, `fd`), or `shooting single`. See the known issues in [shooting-failures](../development/reports/shooting-failures.md) |
| A tolerance below 1e-6 is not reached | A badly scaled model has residual noise above it (a CSTR simulation at tol 1e-10 stayed near 2e-9) | The default `RTOL = OTOL = 1e-6` works for the models tested. The tolerance used is `min(RTOL, OTOL)` |
| A badly scaled estimation or control problem stalls (rows spanning many orders of magnitude) | Scaling | GEKKO's `SCALING` option is ignored. Rescale the variables yourself so the equations are of comparable size. This is a known gap (the `hw_HIV` example) |
| Integer problem returns `max_iterations` or `time_limit` with no solution | The branch-and-bound node limit or time limit was hit | Raise `minlp_maximum_iterations` (default 10 000 nodes) in `m.solver_options`, or `MAX_TIME`. Check `m._rust_result.minlp` for `unresolved` and `stop` |
| `UnsupportedGekkoVersion` | GEKKO is not 1.3.3 | Install GEKKO 1.3.3, or set `GEKKO_RUST_ALLOW_UNTESTED_GEKKO=1` at your own risk |

The tolerance and limits come from `m.options`: `tol = min(RTOL, OTOL)`, `max_iter = MAX_ITER`
(default 250) and `max_time = MAX_TIME` (seconds). `SOLVER` is ignored. A zero or negative
tolerance, a non-integer `MAX_ITER` or a non-positive `MAX_TIME` raises `ModelError`.

For deeper background see [filter-line-search.md](../numerical/filter-line-search.md) (the
algorithm, restoration and the statuses), [shooting.md](../numerical/shooting.md) and the
[drop-in report](../compatibility/drop-in.md) for models that are known not to converge.
