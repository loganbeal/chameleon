# Python API

Everything below is importable from the top-level package:

```python
import gekko_rust
```

| Name | Kind | Purpose |
|---|---|---|
| [`install_extension()`](#install_extension) | function | Route `m.solve()` to Rust for models with `SOLVER_EXTENSION = "RUST"` |
| [`uninstall_extension()`](#install_extension) | function | Undo `install_extension()` |
| [`solve(m, ...)`](#solve) | function | Solve a GEKKO model in Rust and write the results back |
| [`check(m, purpose)`](#check) | function | List everything the Rust path would reject, without solving |
| [`inspect(m)`](#inspect) | function | The model as GEKKO-RS reads it, as a plain dictionary |
| [`compile_model(m)`](#compile_model) | function | Compile to a [`CompiledModel`](#compiledmodel) for evaluation and derivatives |
| [`solver_options(m)`](#solver_options) | function | The solver settings derived from `m.options` |
| [`RustSolveResult`](#rustsolveresult) | class | Diagnostics of one solve, stored as `m._rust_result` |
| [`CompiledModel`](#compiledmodel) | class | A compiled model: evaluation, exact derivatives |
| [Exceptions](#exceptions) | classes | `GekkoRustError` and its subclasses, `SolveError`, `UnsupportedGekkoVersion` |
| `__version__` | str | Package version |

None of these functions launches external processes, contacts a server, or writes model files. The only files
GEKKO-RS ever writes are the sensitivity files that `m.options.SENSITIVITY = 1` asks for
(IMODE 1 and 3), in `m.path`.

## `install_extension`

```python
gekko_rust.install_extension() -> None
gekko_rust.uninstall_extension() -> None
```

`install_extension()` wraps `GEKKO.solve` and `GEKKO.solver_extension` so that a model with
`m.options.SOLVER_EXTENSION = "RUST"` (any case) is solved by [`solve`](#solve), with GEKKO's
`disp` and `debug` arguments passed through. Calling it twice has no further effect. `uninstall_extension()`
restores the original methods. ([Installation](installation.md#turn-on-the-rust-path)).

## `solve`

```python
gekko_rust.solve(
    m,
    disp: bool = True,
    debug: int = 1,
    algorithm: str = "filter",
    linear_solver: str = "auto",
    hessian_approximation: str | None = None,
    limited_memory_max_history: int | None = None,
) -> RustSolveResult
```

Solves the GEKKO model `m` in Rust and writes the results back into it, like `m.solve(disp,
debug)` with `SOLVER_EXTENSION = "RUST"`. Every IMODE from 1 to 9 is accepted
([Modes](modes.md)).

| Argument | Meaning |
|---|---|
| `disp` | Print the solver header, iteration log and summary ([reading the log](diagnostics.md#reading-the-iteration-log)). |
| `debug` | As in GEKKO: with `debug >= 1` a failed solve raises [`SolveError`](#exceptions); with `debug=0` it only sets the failure statuses. |
| `algorithm` | `"filter"` (default): interior point with a filter line search and feasibility restoration. `"interim"`: an earlier, simpler interior-point method kept as a reference for testing. |
| `linear_solver` | How the KKT systems are factored. `"auto"` (default): dense when the number of variables plus constraints is at most 50, sparse above. `"dense"`, `"sparse"` (sparse LDLᵀ with threshold pivoting for small pivots), or `"sparse-static"` (sparse without pivoting). |
| `hessian_approximation` | `"exact"`, `"limited-memory"` (compact L-BFGS) or `"bfgs"`; `None` honours `m.solver_options` (default `"exact"`). |
| `limited_memory_max_history` | Number of curvature pairs stored for `"limited-memory"` (default 6). |

What it does, in order:

1. Reads the model from GEKKO's in-memory objects (see [`inspect`](#inspect)).
2. Compiles it (applying provably equivalent tape reductions unless `model_reduce off`), raising
   [`ModelError`](#exceptions) or a subclass before any solving if anything is unsupported or
   invalid. All problems found are reported together.
3. Solves with the tolerances and limits from `m.options` ([`solver_options`](#solver_options)),
   applying automatic numerical domain protection (unless `domain_guard off`) and tiered
   constraint / equation give-up when configured
   ([Reliability and model manipulations](reliability-and-reductions.md)).
4. On success, writes back:
   - `VALUE` of every parameter, variable and intermediate (one value in the steady-state modes,
     one per `m.time` point in the dynamic modes);
   - `m.options.APPSTATUS = 1`, `SOLVESTATUS = 1`, `OBJFCNVAL`, `ITERATIONS`, `SOLVETIME`, and
     increments `CYCLECOUNT`;
   - the state that repeated solves need (CV `BIAS`, estimation windows, reference trajectories).
5. On failure, sets `APPSTATUS = 0` and `SOLVESTATUS = 0`, leaves all values untouched, and raises
   `SolveError` if `debug >= 1`.
6. Stores the diagnostics as `m._rust_result` (a [`RustSolveResult`](#rustsolveresult)) in both
   cases, and returns it.

GEKKO's `m.options.SOLVER` is ignored: GEKKO-RS has one NLP solver. See
[Options](options.md) for every option.

## `check`

```python
gekko_rust.check(m, purpose: str = "evaluate") -> list[dict]
```

Returns every diagnostic for `m` without solving. An empty list means nothing unsupported or
invalid was found. `purpose="solve"` applies the stricter checks of a solve (options, modes,
estimation settings); `"evaluate"` checks only what compilation and evaluation need.

Each diagnostic is a dict:

| Key | Meaning |
|---|---|
| `kind` | `"ParseError"`, `"UnsupportedFeature"`, `"InvalidModel"`, … ([Diagnostics](diagnostics.md)) |
| `message` | What is wrong |
| `entity` | The GEKKO name involved (a variable, equation, object), or `None` |
| `source` | The offending GEKKO text, when there is one |
| `span` | Position in `source`, when known |
| `feature` | The feature ID in the [support manifest](supported-features.md), such as `model.compounds` |
| `remediation` | A suggested fix, or `None` |
| `text` | Everything above formatted as one message |

```python
>>> gekko_rust.check(m, "solve")
[{'kind': 'UnsupportedFeature', 'message': 'chemical compounds are not supported',
  'feature': 'model.compounds', 'text': 'UnsupportedFeature: chemical compounds are not supported', ...}]
```

## `inspect`

```python
gekko_rust.inspect(m) -> dict
```

Returns the model exactly as GEKKO-RS reads it from GEKKO's objects: entities with their options
and values, equations, intermediates and objectives as flat AST operation lists (`{"ops": [...], ...}`,
see [ADR-0018](../decisions/0018-direct-ast-from-gekko.md)), objects, connections, global options
and object data. It does not change `m`. Useful for bug reports and to see what GEKKO generated
for a model. The format is versioned (`raw-gekko/0`, described in
[model-schema.md](../architecture/model-schema.md)).

## `compile_model`

```python
gekko_rust.compile_model(m, reduce: bool | None = None) -> CompiledModel
```

Compiles the model for evaluation (the checks of `purpose="evaluate"`), raising
[`ModelError`](#exceptions) or a subclass with every problem found. Pass `reduce=False` to
disable provably equivalent mathematical tape reductions regardless of `m.solver_options`
(`None` honours `m.solver_options`, default enabled). Use it to evaluate a GEKKO model's
equations and exact derivatives from Python, for example to check a model or feed another
optimizer.

```python
>>> c = gekko_rust.compile_model(m)
>>> c
<gekko_rust.CompiledModel: 2 variables, 0 parameters, 1 constraints, 1 objective terms, tape 10>
>>> c.variable_names, c.constraint_texts()
(['x', 'y'], ['((x+y)-3.0)'])
>>> c.evaluate_constraints(), c.evaluate_objective(), c.evaluate_gradient()
([0.0], 5.0, [-2.0, 4.0])
```

## `CompiledModel`

All evaluation methods take optional `x` (variable values) and `p` (parameter values) lists in
the order of `variable_names` and `parameter_names`; when omitted, the model's current values
are used.

| Method | Returns |
|---|---|
| `evaluate_constraints(x=None, p=None)` | Constraint residuals `lhs − rhs`, in GEKKO equation order |
| `evaluate_objective(x=None, p=None)` | Total objective (minimized terms minus maximized terms) |
| `evaluate_intermediates(x=None, p=None)` | Intermediate values, in declaration order |
| `evaluate_gradient(x=None, p=None)` | Objective gradient with respect to the variables |
| `jacobian_structure()` | `(rows, cols)` of the constraint Jacobian's nonzeros |
| `evaluate_jacobian(x=None, p=None)` | Jacobian values, in the order of `jacobian_structure()` |
| `intermediate_jacobian_structure()` | `(rows, cols)` of the intermediate Jacobian `dw/dx` nonzeros |
| `evaluate_intermediate_jacobian(x=None, p=None)` | Exact total sensitivities `dw/dx` of all named intermediates in `intermediate_jacobian_structure()` order |
| `jvp(d, x=None, p=None)` | Jacobian-vector product `J·d` |
| `vjp(w, x=None, p=None)` | Vector-Jacobian product `wᵀ·J` |
| `hessian_structure()` | `(rows, cols)` of the lower triangle of the Lagrangian Hessian |
| `evaluate_hessian(lagrange_multipliers=None, obj_factor=1.0, x=None, p=None)` | Hessian values of `obj_factor·f + Σ λᵢ cᵢ`, in the order of `hessian_structure()` |
| `hvp(d, lagrange_multipliers=None, obj_factor=1.0, x=None, p=None)` | Lagrangian Hessian-vector product |
| `constraint_texts()` | Each constraint formatted as text from the compiled IR |
| `solve(...)` | Low-level solve returning a dict; prefer [`gekko_rust.solve`](#solve), which also writes results back |

| Property | Meaning |
|---|---|
| `variable_names`, `parameter_names`, `intermediate_names` | Names, in evaluation order |
| `variable_bounds`, `constraint_bounds` | `(lower, upper)` pairs; infinite where unbounded |
| `initial_point`, `parameter_values` | The model's current values |
| `integer_variables` | Indices of integer variables |
| `constraint_labels` | GEKKO label of each constraint, such as `"equation 1"` |
| `num_constraints`, `jacobian_nnz`, `jacobian_colors`, `jacobian_uses_forward_coloring`, `hessian_nnz`, `hessian_colors`, `tape_len` | Sizes and AD coloring metadata |
| `reduction_stats` | Dict with tape reduction counts (`enabled`, `ops_before`, `ops_after`, `ops_removed`, `algebraic_rewrites`, `constant_folds`, `strength_reductions`, `function_rewrites`, `cse_hits`, `dead_slots_removed`) |
| `aliases` | Variables merged by `m.Connection(a, b)`, as `(alias, target)` pairs |
| `time` | The time grid of a dynamic model, else `None` |

All derivatives are exact (automatic differentiation), not finite differences.

## `solver_options`

```python
gekko_rust.solver_options(m) -> dict
```

The solver settings that a solve of `m` would use, derived from `m.options`:

| Key | From | Default |
|---|---|---|
| `tol` | `min(RTOL, OTOL)`: the scaled KKT error must be below both | `1e-6` |
| `max_iter` | `MAX_ITER` | `250` |
| `max_time` | `MAX_TIME` (seconds) | `1e20` |

Invalid values raise `ModelError` (for example `RTOL and OTOL must be positive`).

## `RustSolveResult`

Every solve stores one in `m._rust_result` (and [`solve`](#solve) returns it).

| Attribute | Meaning |
|---|---|
| `status` | Solver status string: `"converged"`, `"acceptable"`, `"max_iterations"`, `"time_limit"`, `"locally_infeasible"`, … ([full list](diagnostics.md)) |
| `success` | `True` when the solve succeeded (`"converged"` or `"acceptable"`) |
| `message` | Human-readable outcome |
| `objective` | Final objective value |
| `iterations`, `solve_time` | Iteration count and solver time in seconds |
| `primal_infeasibility`, `dual_infeasibility`, `complementarity`, `scaled_error` | Final optimality measures |
| `domain_guards` | Number of automatic numerical domain guards applied before solving (`0` if none or `domain_guard off`) |
| `eliminated_intermediates` | Number of explicit algebraic `(variable, equality)` pairs eliminated into explicit intermediates before solving (`m.options.REDUCE` / `intermediate_elimination`) |
| `released_equations` | List of dicts describing constraints/equations relaxed by tiered give-up or `equation_give_up` (`constraint_index`, `label`, `tier`, `release_step`, `violation`); empty when all constraints were satisfied hard |
| `reduction_stats` | Dict of mathematical tape reduction statistics from compilation (`enabled`, `ops_before`, `ops_after`, `ops_removed`, …) |
| `x`, `variable_names` | Solution of the solved problem and its variable names |
| `parameters`, `parameter_names` | Parameter values used |
| `intermediates`, `intermediate_names` | Intermediate values at the solution (NaN where one cannot be evaluated; `intermediates_error` then says why) |
| `constraints`, `constraint_labels` | Constraint residuals at the solution |
| `lambda_`, `z_lower`, `z_upper` | Constraint multipliers and lower/upper bound multipliers |
| `aliases` | Variables merged by connections |
| `log` | One dict per iteration: `iter`, `objective`, `inf_pr`, `inf_du`, `mu`, `delta_w`, `alpha_pr`, `alpha_du`, `ls_trials`, `restoration` |
| `options` | The solver settings used |
| `time`, `trajectories` | Dynamic modes: the time grid, and each GEKKO name's values on it |
| `cold_start` | `COLDSTART = 2`: intervals solved one at a time and the interval that failed, else `None` |
| `notes` | Remarks about the transcription that do not change the problem |
| `integrator` | IMODE 7–9: method, steps, rejected steps and related counters, else `None` |
| `costates` | IMODE 8–9: costates of the differential variables on the grid, else `None` |
| `minlp` | Models with integer variables: nodes, NLP solves, incumbent, best bound, why the search stopped |
| `retry` | IMODE 4: the first attempt's status when the solve was retried from a sequential start, else `None` |

In the dynamic modes, `x`, `parameters` and `intermediates` belong to the transcribed problem,
with one entry per collocation point (names such as `y[3]` and `y[3.1]`); use `trajectories` for
per-time-point values by GEKKO name. Details for each field: [Diagnostics](diagnostics.md).

## Exceptions

```text
Exception
├── gekko_rust.GekkoRustError            base class of everything GEKKO-RS raises itself
│   ├── gekko_rust.ModelError            the model cannot be compiled (invalid or unsupported)
│   │   ├── gekko_rust.ParseError        a GEKKO expression or AST is malformed
│   │   └── gekko_rust.UnsupportedFeatureError
│   ├── gekko_rust.DomainEvaluationError a function evaluated outside its domain (log of a negative, …)
│   ├── gekko_rust.InternalError         a defect in GEKKO-RS itself; please report it
│   └── gekko_rust.SolveError            the solver did not succeed (debug >= 1)
└── RuntimeError
    └── gekko_rust.UnsupportedGekkoVersion   the installed GEKKO is not 1.3.3
```

- Errors raised while compiling carry a `diagnostics` attribute: the same list of dicts as
  [`check`](#check).
- `SolveError` carries `result`, the [`RustSolveResult`](#rustsolveresult). Its message starts
  with GEKKO's own `@error: Solution Not Found`, followed by the Rust status.
- A Rust panic never crosses into Python: it is converted to `InternalError`.

```python
try:
    m.solve(disp=False)
except gekko_rust.UnsupportedFeatureError as e:
    for d in e.diagnostics:
        print(d["feature"], d["message"])
except gekko_rust.SolveError as e:
    print(e.result.status, e.result.primal_infeasibility)
```
