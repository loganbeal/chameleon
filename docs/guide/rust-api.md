# Using GEKKO-RS from Rust

GEKKO-RS is a Rust library first. The numerical core (model representation, expression
compiler, automatic differentiation, linear algebra, interior-point solver, collocation,
integrators) does not depend on Python or on GEKKO, so you can build and solve optimization
problems from a plain Rust program. This page is a tour of that API. It is the same engine the
`gekko_rust` Python package drives.

> **The API is unstable.** The builder API in `gekko-rs-core` is explicitly unstable until 1.0
> ([ADR-0014](../decisions/0014-standalone-rust-api-milestone.md)). Expect changes between
> commits.

## The five crates

| Crate | What it is for | Depends on |
|---|---|---|
| `gekko-rs-core` | Model IR, `ModelBuilder`, the compiler (`CompiledModel`), error types, collocation (`transcribe`), DAE residual | nothing in the workspace |
| `gekko-rs-autodiff` | `DiffModel`: gradients, Jacobian, Hessian of a compiled model, with sparsity patterns | core |
| `gekko-rs-linalg` | Dense LU, dense and sparse `LDLᵀ` with inertia, used by the solvers | nothing in the workspace |
| `gekko-rs-solvers` | Interior-point NLP solver (`solve`), integrators, shooting, branch and bound for integer variables | core, autodiff, linalg |
| `gekko-rs-gekko` | GEKKO compatibility layer: lowers a captured GEKKO model (flat AST operation lists + GEKKO semantics) into the core IR. Also builds the Python extension (feature `python`) | core, autodiff, solvers |

Dependencies only point down this list; core, autodiff, linalg and solvers never depend on
GEKKO or Python. See the [architecture overview](../architecture/overview.md) and
[ADR-0010](../decisions/0010-five-crate-layout.md) for the reasoning.

For a model you build in Rust you normally need `gekko-rs-core`, `gekko-rs-autodiff` and
`gekko-rs-solvers`.

## Adding the crates to your project

The crates are not published to crates.io (`publish = false` in the workspace
`Cargo.toml`). Depend on them from git, or from a local checkout by path.

```toml
# How to depend from git
[dependencies]
gekko-rs-core      = { git = "https://github.com/abe-mart/gekko-rs" }
gekko-rs-autodiff  = { git = "https://github.com/abe-mart/gekko-rs" }
gekko-rs-solvers   = { git = "https://github.com/abe-mart/gekko-rs" }
# Optional: pin a revision for reproducible builds
# gekko-rs-core = { git = "https://github.com/abe-mart/gekko-rs", rev = "<commit>" }

# Or from a local checkout
# gekko-rs-core = { path = "../gekko-rs/crates/gekko-rs-core" }
```

The minimum supported Rust version is 1.80. `gekko-rs-core` has an optional `serde` feature
that derives `Serialize`/`Deserialize` on the IR.

## Building a model

Models are built with `gekko_rs_core::builder::ModelBuilder`. Entities (variables, parameters)
are created first and get typed ids (`VariableId`, `ParameterId`). Expressions are nodes in a
shared arena and are referred to by `ExprId`. Every constraint and objective carries an
`Origin` (a label plus optional source text) that appears in error messages; build one with
`gekko_rs_core::builder::origin(label, source)`.

### Variables and parameters

| Method | Meaning |
|---|---|
| `variable(name, initial, lower, upper) -> VariableId` | Decision variable. `lower` and `upper` are `Option<f64>`; `None` means unbounded. Setting `lower == upper` fixes the variable. |
| `parameter(name, value, lower, upper) -> ParameterId` | Fixed parameter, passed to evaluation and solve calls as the `p` vector. |
| `constant(name, value) -> (ConstantId, ExprId)` | Named constant, returned together with its expression node. |
| `intermediate(name, expr) -> IntermediateId` | Named explicit intermediate expression (solved forward outside the Newton step, exact AD chain rule; see [intermediates.md](../numerical/intermediates.md)). |
| `inter(id) -> ExprId` | Reference a previously declared intermediate's shared expression node. |
| `set_variable_bounds(v, lower, upper)` | Change bounds later. |
| `set_variable_values(v, Values)` / `set_parameter_values(p, Values)` | Set `Values::Scalar(x)` or `Values::Trajectory(vec)` (one value per time point, for dynamic models). |

### Expressions

All expression methods take `&mut self` and return an `ExprId`. Identical sub-expressions are
shared, and safe constant folding is applied.

| Method | Builds |
|---|---|
| `num(f64)` | A numeric constant |
| `var(VariableId)` / `param(ParameterId)` | A leaf for a variable or parameter |
| `deriv(VariableId)` | The time derivative of a variable (marks it differential; used in dynamic models) |
| `neg(a)` | `-a` |
| `add(a, b)`, `sub(a, b)`, `mul(a, b)`, `div(a, b)`, `pow(a, b)` | `a+b`, `a-b`, `a*b`, `a/b`, `a^b` |
| `binary(BinaryOp, a, b)` | The same operations through `BinaryOp::{Add, Sub, Mul, Div, Pow}` |
| `call(Func, a)` | A function call. `Func` is one of `Abs, Exp, Log, Log10, Sqrt, Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Tanh, Erf, Erfc, Sigmoid` (`Sigmoid` is GEKKO's `sigmd`) |
| `add_table(Table) -> TableId`, `table1(id, a)`, `table2(id, a, b)` | Data-defined functions (splines) of one or two arguments |

Functions evaluated outside their domain (for example `Log` of a non-positive number) give a
`DomainEvaluationError`; nothing is clamped.

### Constraints and objectives

| Method | Constraint |
|---|---|
| `equal(lhs, rhs, origin) -> EquationId` | `lhs = rhs` |
| `less_equal(lhs, rhs, origin)` | `lhs <= rhs` |
| `greater_equal(lhs, rhs, origin)` | `lhs >= rhs` |
| `constrain(expr, lower, upper, origin) -> Result<EquationId, ModelError>` | `lower <= expr <= upper`; returns an `InvalidModel` error if a bound is NaN or `lower > upper` |
| `constrain_tiered(expr, lower, upper, tier, weight, origin)` | Prioritized soft constraint at DMC tier `tier >= 1` (`0` = hard) with within-tier weight `weight > 0` |
| `equal_tiered` / `less_equal_tiered` / `greater_equal_tiered` / `tiered_bound` | Convenience constructors for prioritized soft equations and soft variable bounds |
| `set_constraint_priority(eq, tier, weight)` / `set_constraint_role(eq, role)` | Set or update priority tier and structural [`ConstraintRole`](../../crates/gekko-rs-core/src/model.rs) |
| `objective(expr, Sense, origin) -> ObjectiveId` | Objective term. `Sense` is `gekko_rs_core::model::Sense::{Minimize, Maximize}`. Several terms are summed (maximize terms are negated). |

The builder also has methods for complementarity conditions, integer variables
(`integer`), set-point objectives for dynamic control (`set_control`) and other features that
the GEKKO frontend uses; see the API reference.

`b.finish()` consumes the builder and returns the `Model`. `b.model()` borrows it.

### Compiling and evaluating

`CompiledModel::new(model)` validates the model, applies provably equivalent mathematical tape
reductions (`ReductionOptions::default()`), and builds a reusable evaluation tape. Use
`CompiledModel::new_unreduced(model)` to disable reductions, or
`CompiledModel::new_with_options(model, opts)` to toggle individual reduction families
([Reliability and model manipulations](reliability-and-reductions.md#4-mathematical-tape-reductions)).
All evaluation functions take the variable vector `x` (in declaration order) and the parameter
vector `p`.

| Method | Result |
|---|---|
| `evaluate_constraints(&x, &p) -> Result<Vec<f64>, ModelError>` | Constraint residuals in declaration order. An equation `lhs = rhs` is stored as `lhs - rhs`, so a satisfied equality is `0`. |
| `evaluate_objective(&x, &p) -> Result<f64, ModelError>` | Total objective (maximize terms negated) |
| `evaluate_intermediates(&x, &p)` | Values of the named intermediates |
| `evaluate_constraints_into(&x, &p, &mut ws, &mut out)` | The same without allocating; `ws` comes from `workspace()` |
| `reduction_options()` / `reduction_stats()` | The `ReductionOptions` and `ReductionStats` (`ops_before`, `ops_after`, `ops_removed()`, …) used to condense the tape |
| `model()` | Borrow the underlying `Model` |
| `model().initial_point()` / `.parameter_point()` | The stored initial values as dense vectors (`None` if any is a trajectory) |

```rust
use gekko_rs_core::builder::origin;
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, ModelBuilder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 2.0, None, None);
    let y = b.variable("y", 3.0, None, None);

    // x^2 + y = 7
    let (xe, ye) = (b.var(x), b.var(y));
    let two = b.num(2.0);
    let x2 = b.pow(xe, two);
    let lhs = b.add(x2, ye);
    let seven = b.num(7.0);
    b.equal(lhs, seven, origin("x^2 + y = 7", None));

    // minimize (x - 3)^2 + (y - 2)^2
    let three = b.num(3.0);
    let dx = b.sub(xe, three);
    let dx2 = b.pow(dx, two);
    let dy = b.sub(ye, two);
    let dy2 = b.pow(dy, two);
    let f = b.add(dx2, dy2);
    b.objective(f, Sense::Minimize, origin("objective", None));

    let compiled = CompiledModel::new(b.finish())?;
    let x0 = compiled.model().initial_point().expect("scalar model");
    println!("{:?}", compiled.evaluate_constraints(&x0, &[])?); // [0.0]
    println!("{}", compiled.evaluate_objective(&x0, &[])?);     // 2
    Ok(())
}
```

This is `examples/rust/acceptance.rs`.

## Derivatives

`gekko_rs_autodiff::DiffModel::new(compiled)` analyzes the model once: it computes the
Jacobian and Hessian sparsity patterns and a coloring for compressed Hessian evaluation. Every
later call reuses that structure. Derivatives are exact (automatic differentiation over the
evaluation tape), not finite differences.

Derivative calls take an `AdWorkspace` from `d.workspace()`. Gradient, Jacobian and Hessian
evaluated at the same point share one forward sweep through the workspace, so reuse one
workspace across calls.

| Method | Computes |
|---|---|
| `jacobian_pattern() -> &CsrPattern` | Sparsity of the constraint Jacobian (rows = constraints, columns = variables) |
| `intermediate_jacobian_pattern() -> &CsrPattern` | Sparsity of the intermediate Jacobian `dw/dx` (rows = intermediates, columns = variables) |
| `jacobian_uses_forward_coloring() -> bool` / `jacobian_colors() -> usize` | Whether `jacobian_values` automatically uses CPR column-colored forward mode (shared intermediates) and its color count |
| `hessian_pattern() -> &CsrPattern` | Lower triangle of the Lagrangian Hessian |
| `hessian_colors() -> usize` | Number of Hessian-vector products one `hessian_values` call uses |
| `objective_value(x, p, ws) -> Result<f64, _>` | Objective at `(x, p)` |
| `constraint_values(x, p, ws, c)` | Constraint residuals into `c` |
| `evaluate_intermediates(x, p, ws, out)` | Intermediate values into `out`, sharing the cached sweep |
| `objective_gradient(x, p, ws, out) -> Result<f64, _>` | Objective value, and its gradient into `out` (length = number of variables) |
| `jacobian_values(x, p, ws, c, jac)` | Residuals into `c` and Jacobian values into `jac`, in `jacobian_pattern()` order |
| `intermediate_jacobian_values(x, p, ws, w, jac)` | Intermediate values into `w` and exact total `dw/dx` sensitivities into `jac` |
| `jvp(x, p, d, ws, out)` / `intermediate_jvp(x, p, d, ws, out)` | Forward directional derivative `J d` / `(dw/dx) d` |
| `vjp(x, p, w, ws, out)` | Transposed Jacobian times vector, `Jᵀ w` (length = number of variables) |
| `hvp(x, p, sigma, lambda, d, ws, out)` | Hessian of the Lagrangian `σ f + Σ λᵢ cᵢ` times `d` |
| `hessian_values(x, p, sigma, lambda, ws, out)` | Lower-triangle Lagrangian Hessian values in `hessian_pattern()` order |
| `is_qp() -> bool` | True iff all constraints are linear and the objective is at most quadratic (enables exact constant-`J`/`H` caching in `ModelNlp`) |
| `compiled() -> &CompiledModel` | The wrapped model |

All of them return `Result<_, ModelError>`. `x` is the variable vector, `p` the parameter
vector. `CsrPattern` has public fields `nrows`, `ncols`, `row_ptr`, `col_idx`, plus `nnz()`,
`row(i)`, `coordinates()` and `find(i, j)`. Value arrays follow the pattern's entry order.

```rust
use gekko_rs_autodiff::DiffModel;

fn derivatives(compiled: gekko_rs_core::CompiledModel) -> Result<(), gekko_rs_core::ModelError> {
let d = DiffModel::new(compiled);
let model = d.compiled().model();
let x = model.initial_point().unwrap();
let p = model.parameter_point().unwrap();

let (nvar, ncon) = (model.variables.len(), model.constraints.len());
let mut ws = d.workspace();
let mut g = vec![0.0; nvar];
let mut c = vec![0.0; ncon];
let mut jac = vec![0.0; d.jacobian_pattern().nnz()];
let mut hess = vec![0.0; d.hessian_pattern().nnz()];
let lambda = vec![1.0; ncon];

let f = d.objective_gradient(&x, &p, &mut ws, &mut g)?;
d.jacobian_values(&x, &p, &mut ws, &mut c, &mut jac)?;
d.hessian_values(&x, &p, 1.0, &lambda, &mut ws, &mut hess)?;
Ok(())
}
```

A non-finite derivative on a path that depends on the variables is a
`DomainEvaluationError`. The one convention is `abs'(0) = 0`. See
[automatic differentiation](../numerical/automatic-differentiation.md). The bundled
`derivatives_bench` example times these calls on a banded model.

## Solving

`gekko_rs_solvers::solve(&diff_model, &p, &options)` solves

```text
min f(x)   s.t.   cL <= c(x) <= cU,   xL <= x <= xU
```

from the variables' initial values with a primal-dual interior-point method.
`solve_from(&d, &x0, &p, &options)` starts from the vector `x0` (all variables, in model
order) instead. For explicit per-tier reports, call `gekko_rs_solvers::tiered::solve_tiered`
or `solve_tiered_from`.

Both return `Result<SolveReport, ModelError>`. The `Err` case is a model problem (for example
a domain error at the starting point). A solver that fails to converge is **not** an `Err`: it
is a non-success `SolveStatus` inside the report, so always check `status`.

### `SolveOptions`

`SolveOptions::default()` gives the values below; override fields with struct update syntax
(`..Default::default()`).

| Field | Type | Default | Meaning |
|---|---|---|---|
| `tol` | `f64` | `1e-6` | Convergence tolerance on the scaled optimality error |
| `max_iter` | `usize` | `250` | Maximum iterations |
| `max_time` | `f64` | `1e20` | Wall-clock limit in seconds |
| `log` | `bool` | `true` | Keep a per-iteration log in the report |
| `algorithm` | `Algorithm` | `Filter` | `Filter`: filter line search with feasibility restoration (the robust default). `Interim`: the simpler merit-function method, kept as a reference. |
| `linear_solver` | `LinearSolver` | `Auto` | KKT factorization of the filter method: `Auto` (dense up to n + m = 50, sparse above), `Dense`, `Sparse` (with a pivoting fallback), `SparseStatic` (no pivoting) |
| `hessian_approximation` | `HessianApproximation` | `Exact` | `Exact`, `LimitedMemory { history }`, or `Bfgs` |
| `domain_guard` | `bool` | `true` | Automatically guard `log`, `log10`, `sqrt`, `asin`, `acos`, fractional/variable `pow`, and `exp`/`sinh`/`cosh` overflow via variable bounds |
| `domain_guard_options` | `DomainGuardOptions` | `default()` | Controls `guard_overflow`, `overflow_limit`, and `sqrt_reformulation` (`BoundGuard` or `SmoothAux`) |
| `reduction_options` | `ReductionOptions` | `default()` | Mathematical tape reduction options used when compiling transformed subproblems (set to `ReductionOptions::disabled()` to turn off) |
| `elimination_options` | `EliminationOptions` | `disabled()` | Opt-in structural elimination of explicit algebraic equalities `s_k v_k + R(x) = c` into explicit intermediates (`EliminationOptions::enabled()` or `EliminationOptions::with_passes(k)`), with exact full-space primal and dual recovery ([intermediates.md](../numerical/intermediates.md)) |
| `warm_start_mu` | `Option<f64>` | `None` | Optional warm-start initial barrier parameter `μ₀` for receding-horizon MPC |
| `warm_start` | `Option<WarmStart>` | `None` | Optional primal-dual warm start (`lambda`, `z_lower`, `z_upper`, `mu`) with adaptive primal-feasibility gating and automatic cold-start fallback |
| `tier_options` | `TierOptions` | `default()` | Tiered constraint give-up strategy (`TierStrategy`) and automatic fallback policy (`EquationGiveUpPolicy`, default `Off`) |

### `SolveReport`

| Field | Meaning |
|---|---|
| `status: SolveStatus` | How the solve ended (see below); `status.is_success()` is true for `Converged` and `Acceptable` |
| `x: Vec<f64>` | Variable values at the last accepted iterate (all variables, fixed ones included) |
| `objective: f64` | Total objective (maximize terms negated) |
| `constraints: Vec<f64>` | Constraint values `c(x)` |
| `intermediates: Vec<f64>` | Named intermediate values `w(x, p)` in declaration order |
| `lambda: Vec<f64>` | Constraint multipliers |
| `z_lower`, `z_upper` | Bound multipliers (0 where unbounded or fixed) |
| `iterations: usize` | Iterations performed |
| `primal_infeasibility`, `dual_infeasibility`, `complementarity`, `scaled_error`, `mu` | Final termination measures |
| `solve_time: f64` | Wall-clock seconds |
| `domain_guards: usize` | Number of automatic domain guards inserted for this solve |
| `eliminated_intermediates: usize` | Number of explicit algebraic `(variable, equality)` pairs eliminated into explicit intermediates before solving |
| `released_equations: Vec<ReleasedEquation>` | Constraints/equations relaxed via tiered give-up or `equation_give_up`, with their final violations |
| `log: Vec<IterationRecord>` | Per-iteration records (if `log` was on) |
| `message: String` | Human-readable note on the termination |

### `SolveStatus`

| Status | Meaning |
|---|---|
| `Converged` | Scaled optimality error is within `tol` (the only success) |
| `MaxIterations` | `max_iter` reached |
| `TimeLimit` | `max_time` reached |
| `LineSearchFailed` | The line search made no progress |
| `RegularizationFailed` | The KKT matrix could not be corrected to the right inertia |
| `Diverged` | Iterates grew without bound |
| `LinearSolverFailed(String)` | The linear algebra failed (for example a dense system over the size limit) |
| `LocallyInfeasible` | Feasibility restoration ended at a point that is not feasible (filter method only) |
| `RestorationFailed` | Feasibility restoration could not make progress (filter method only) |
| `ComplementarityFailed` | Converged, but a complementarity condition is still violated (filter method only) |

### Worked example: Hock–Schittkowski 71

HS071 has four variables in `[1, 5]`, one inequality and one equality constraint. The known
optimum is `f* = 17.0140173` at `x* = (1, 4.743, 3.8211, 1.3794)`. This is the start of
`examples/rust/solve_nlp.rs`.

```rust
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::{solve, SolveOptions};

fn main() {
    let mut b = ModelBuilder::new();
    let start = [1.0, 5.0, 5.0, 1.0];
    let x: Vec<_> = start
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let id = b.variable(format!("x{}", i + 1), v, Some(1.0), Some(5.0));
            b.var(id)
        })
        .collect();

    // x1 x2 x3 x4 >= 25
    let p01 = b.mul(x[0], x[1]);
    let p012 = b.mul(p01, x[2]);
    let prod = b.mul(p012, x[3]);
    let k25 = b.num(25.0);
    b.greater_equal(prod, k25, origin("equation 1", None));

    // x1^2 + x2^2 + x3^2 + x4^2 = 40
    let two = b.num(2.0);
    let mut ss = b.pow(x[0], two);
    for &xi in &x[1..] {
        let t = b.pow(xi, two);
        ss = b.add(ss, t);
    }
    let k40 = b.num(40.0);
    b.equal(ss, k40, origin("equation 2", None));

    // minimize x1 x4 (x1 + x2 + x3) + x3
    let s01 = b.add(x[0], x[1]);
    let s012 = b.add(s01, x[2]);
    let a = b.mul(x[0], x[3]);
    let a = b.mul(a, s012);
    let f = b.add(a, x[2]);
    b.objective(f, Sense::Minimize, origin("objective", None));

    let d = DiffModel::new(CompiledModel::new(b.finish()).expect("valid model"));
    let p = d.compiled().model().parameter_point().expect("scalar parameters");
    let r = solve(&d, &p, &SolveOptions::default()).expect("model evaluates");
    println!("status {:?} after {} iterations", r.status, r.iterations);
    println!("x = {:?}", r.x);
    println!("f = {:.10}", r.objective);
}
```

## Dynamic models, integers and shooting

The dynamic and mixed-integer machinery is public Rust API too, though lower level than
`solve`. Their numerical methods are documented under [`docs/numerical/`](../numerical/); the
Python frontend is the best-tested way to use them, because it assembles all the settings.

**Collocation.** Build a model with `deriv(v)` nodes in its equations, then call
`gekko_rs_core::transcribe::transcribe(&model, &time, nodes) -> Result<Transcription, ModelError>`
with a time grid and `nodes` in 2 to 6 (`NODES_RANGE`). The result's `model` is a static
model: compile it, differentiate it and `solve` it as above. Afterwards
`transcribe::trajectories(&transcription, &report.x)` returns one trajectory per original
variable. Further helpers: `lobatto_points`, `collocation_matrix`, `collocation_time`, `replicate`,
`shift_horizon_vector`, `shift_collocation_nodes`, `shift_collocation_derivatives`.

**Cycle state persistence (`gekko_rs_core::state`).** `CycleState` captures closed-loop MPC/MHE
state (metadata, per-entity grid trajectories, `BIAS`, `TR_INIT=1` starts, MHE measurement windows,
collocation nodes/derivatives, and `SolverWarmStart`) and serializes to/from `StateFormat::Binary`
(`.gkstate` with `GKST` magic header and 64-bit FNV-1a checksum, zero extra dependencies) or
`StateFormat::Json` (human-readable, `NaN`-preserving, requires the `serde` feature) via
`CycleState::save_to_file` (atomic temp-file + `fsync` + rename), `CycleState::load_from_file`
(auto-detecting format), `to_bytes`, and `from_bytes`.

```rust
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::transcribe::{trajectories, transcribe};
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::{solve, SolveOptions};

// x' = -0.5 x, x(0) = 2, on a 0..2 grid of 11 points with 3 collocation nodes.
let mut b = ModelBuilder::new();
let x = b.variable("x", 2.0, None, None);
let dx = b.deriv(x);
let k = b.num(-0.5);
let xv = b.var(x);
let rhs = b.mul(k, xv);
b.equal(dx, rhs, origin("equation 1", None));
let model = b.finish();

let time: Vec<f64> = (0..11).map(|i| 0.2 * i as f64).collect();
let t = transcribe(&model, &time, 3).unwrap();
let d = DiffModel::new(CompiledModel::new(t.model.clone()).unwrap());
let p = t.model.parameter_point().unwrap();
let r = solve(&d, &p, &SolveOptions::default()).unwrap();
let traj = trajectories(&t, &r.x); // traj[0][k] is x at time[k]
```

(Adapted from `crates/gekko-rs-solvers/tests/collocation.rs`; the snippets on this page without a `main` go inside one.)

**Integrators and shooting** (`gekko_rs_solvers`):

| Item | Purpose |
|---|---|
| `integrate::Dae::new(&model)` | Compile the DAE of a dynamic model with its Jacobian |
| `integrate::simulate(&dae, &time, &s0, &inputs, &linear, &IntegratorOptions)` | Integrate over a grid. `IntegratorOptions { method, rtol, atol, max_steps }`; `Method::{Radau, Rk45, Collocation(nodes)}`; returns a `Simulation` with `values`, `rates`, `steps`, `rejected` |
| `shooting::simulate_shooting(...)` with `Shooting::{Single, Multiple}` | Single or multiple shooting simulation |
| `shooting::solve_bvp(...)` | Square boundary-value problems |
| `shooting_ocp::solve_shooting(...)` | Dynamic optimization and estimation by shooting |
| `sequential::sequential_start(...)` | Sequential initialization of a dynamic model |
| `minlp::solve_minlp(&d, &x0, &p, &SolveOptions, &MinlpOptions)` | Branch and bound over the model's integer variables; returns `(SolveReport, MinlpStats)` |

See [shooting](../numerical/shooting.md) and [integer variables](../numerical/minlp.md) for
the methods and their settings. Integer variables are marked on the builder with `integer`.

## Lowering GEKKO AST models without Python

`gekko-rs-gekko` is pure Rust unless you enable its `python` feature (off by default), so you
can use the GEKKO frontend directly.

- `gekko_rs_gekko::raw` defines `RawModel` and the flat AST types (`RawOp`, `RawExpr`,
  `RawEquation`, `RawObjective`, `Rel`, `ObjSense`) produced by AST-enabled `python/gekko`
  ([ADR-0018](../decisions/0018-direct-ast-from-gekko.md), [model schema](../architecture/model-schema.md)).
- `gekko_rs_gekko::lower(&RawModel, LowerPurpose::{Evaluate, Solve}) -> Result<Model, ModelError>`
  turns a `RawModel` (variables, parameters, AST equations and objectives, time grid, options)
  into the core IR with no string parsing. `RawModel` is `Serialize`/`Deserialize`, so you can
  also load one from JSON with `serde_json`. `LowerPurpose::Solve` is stricter than `Evaluate`
  (for example, unknown solver options are rejected).

```rust
use std::collections::BTreeMap;
use gekko_rs_core::expr::BinaryOp;
use gekko_rs_core::CompiledModel;
use gekko_rs_gekko::lower::{lower, LowerPurpose};
use gekko_rs_gekko::raw::{
    EntityClass, RawChange, RawEntity, RawEquation, RawModel, RawOp, RawValue, Rel,
    RAW_SCHEMA_VERSION,
};

fn var(name: &str, v: f64) -> RawEntity {
    RawEntity {
        name: name.into(),
        class: EntityClass::Var,
        integer: false,
        value: RawValue::Scalar(v),
        change: RawChange::All,
        lower: None,
        upper: None,
        options: BTreeMap::new(),
    }
}

let mut raw = RawModel { schema_version: RAW_SCHEMA_VERSION.into(), ..Default::default() };
raw.variables = vec![var("v1", 2.0), var("v2", 3.0)];
// v1^2 + v2 = 7 as a flat topological operation list
raw.equations = vec![RawEquation {
    ops: vec![
        RawOp::Name("v1".into()),
        RawOp::Num(2.0),
        RawOp::Binary(BinaryOp::Pow, 0, 1),
        RawOp::Name("v2".into()),
        RawOp::Binary(BinaryOp::Add, 2, 3),
        RawOp::Num(7.0),
    ],
    lhs: 4,
    rel: Some(Rel::Eq),
    rhs: 5,
}];
let model = lower(&raw, LowerPurpose::Evaluate).unwrap();
let compiled = CompiledModel::new(model).unwrap();
```

(Adapted from the `acceptance_model` unit test in `crates/gekko-rs-gekko/src/lower.rs`.)

`RawModel` mirrors GEKKO 1.3.3's in-memory state, so it is easiest to produce from Python;
building it by hand is mostly useful for tests. For new Rust-only models, prefer
`ModelBuilder`.

## Error handling

Invalid input comes back as `Err(ModelError)` (`gekko_rs_core::diag`); solver outcomes are
statuses in the report, not errors.

- `ModelError` has a public `diagnostics: Vec<Diagnostic>` (the first is the primary one),
  `kind()` for the primary kind, and implements `Display` and `std::error::Error`, so it
  works with `?` into `Box<dyn Error>`.
- `Diagnostic` has `kind: ErrorKind`, `message`, and optional `entity` (for example
  `"equation 3"`), `source` text with a byte `span`, `remediation` (a hint, only when
  reliable) and `feature` (a compatibility-manifest id for unsupported features). Its
  `Display` prints the source line with a caret under the span.
- `ErrorKind` variants:

| Kind | Meaning |
|---|---|
| `ParseError` | Malformed expression or AST (missing/nested relation, or bad raw string) |
| `UnknownName` | A name that matches no model entity |
| `DuplicateName` | Two entities share a name |
| `UnsupportedFeature` | Outside the supported scope (see the compatibility manifest) |
| `InvalidModel` | Structurally invalid model (for example `lower > upper`) |
| `DimensionMismatch` | An input vector has the wrong length |
| `DomainEvaluationError` | A function was evaluated outside its domain, or gave a non-finite value |
| `InternalError` | A defect in GEKKO-RS itself |

`ErrorKind::as_str()` gives the stable name. `gekko-rs-linalg` has its own small
`LinalgError` (`ProblemTooLarge`, `Singular`, `NonFinite`, `Dimension`); the solvers turn
those into a `LinearSolverFailed` status.

```rust
match CompiledModel::new(model) {
    Ok(c) => { /* ... */ }
    Err(e) => {
        eprintln!("{e}");                       // all diagnostics, with hints
        if e.kind() == gekko_rs_core::ErrorKind::UnknownName { /* ... */ }
    }
}
```

## Running the bundled examples

The programs in `examples/rust/` are registered as `[[example]]` entries of three crates. Run
them from a checkout of the repository:

| Example | Package | Command |
|---|---|---|
| `acceptance` | `gekko-rs-core` | `cargo run --release -p gekko-rs-core --example acceptance` |
| `solve_nlp` | `gekko-rs-solvers` | `cargo run --release -p gekko-rs-solvers --example solve_nlp` |
| `derivatives_bench` | `gekko-rs-autodiff` | `cargo run --release -p gekko-rs-autodiff --example derivatives_bench [n]` |

- `acceptance` builds `x² + y = 7` with an objective and evaluates it.
- `solve_nlp` solves HS071, then times the solver on chained Rosenbrock problems of growing
  size with both algorithms. Set the environment variable `GKLOG` to print iteration logs for
  failures.
- `derivatives_bench` times gradient, Jacobian and Hessian evaluation on a banded model of
  `n` variables (default 20000).

## API reference

Build the rustdoc for all five crates locally:

```bash
cargo doc --workspace --no-deps --open
```

## See also

- [Architecture overview](../architecture/overview.md)
- [ADR-0014: standalone Rust API milestone](../decisions/0014-standalone-rust-api-milestone.md)
- [Automatic differentiation](../numerical/automatic-differentiation.md)
- [Collocation](../numerical/collocation.md)
