# GEKKO-RS: Complete Implementation Plan

> **Source of truth.** This is the engineering specification as provided by the project owner on
> 2026-11-22, preserved verbatim. Other documents in `docs/` elaborate, sequence, or record
> decisions about it. When they disagree, this file wins unless an accepted ADR in
> `docs/decisions/` explicitly amends it.

## Project: A Modern Rust Backend for Python GEKKO

**Status:** Initial engineering specification  
**Target GEKKO version:** 1.3.3, with future version compatibility  
**Implementation languages:** Rust for numerical computation, Python for GEKKO integration  
**Python integration:** PyO3 and maturin  
**Target license:** MIT OR Apache-2.0, subject to dependency audit  
**Primary development agent:** Claude Opus 5.5  
**Primary deployment platforms:** Linux, Windows, macOS  
**Architecture:** Standalone numerical engine with a GEKKO compatibility frontend

---

# 1. Mission

Build a modern, fully open-source, Rust-native computational backend for the Python GEKKO optimization package.

The new backend must execute all model compilation and numerical solving natively in-process in Rust, without invoking external solver binaries or communicating with a remote server.

Existing GEKKO Python models should run through the new backend with minimal changes to user code.

The initial release must prioritize continuous mathematical models, including:

- Steady-state nonlinear equation systems.
- Steady-state nonlinear programming.
- Steady-state parameter estimation.
- Differential-algebraic equation simulation.
- Dynamic nonlinear optimization.
- Nonlinear model predictive control.
- Moving horizon estimation.

The backend must ultimately support the corresponding simultaneous and sequential GEKKO operating modes.

Mixed-integer nonlinear programming, discrete decision variables, and specialized GEKKO objects that do not directly support continuous simulation and control are outside the initial release scope.

The resulting Rust libraries must be architecturally independent of GEKKO so they can eventually support standalone optimization, simulation, and optimal-control applications.

## 1.1 Primary product goal

A user should be able to write an ordinary GEKKO model and explicitly select the Rust backend.

Illustrative target API:

```python
from gekko import GEKKO

m = GEKKO(remote=False)

x = m.Var(value=1.0)
y = m.Var(value=2.0)

m.Equation(x + y == 5)
m.Minimize((x-3)**2 + (y-2)**2)

m.options.SOLVER_EXTENSION = "RUST"
m.solve()

print(x.value)
print(y.value)
```

`RUST` is a proposed new extension identifier and must not be presented as a feature already present in upstream GEKKO.

The current GEKKO behavior must remain unchanged unless the Rust backend is explicitly selected.

## 1.2 Non-negotiable requirements

1. No external solver executable may be invoked by the Rust execution path.
2. No communication with a remote solver server.
3. No use of proprietary or external solver binaries as a runtime numerical dependency.
4. No proprietary HSL dependency.
5. Numerical algorithms and model compilation must run natively in Rust.
6. The core Rust libraries must not depend on Python.
7. The public Python integration must preserve existing GEKKO variable, equation, and result semantics within the declared compatibility scope.
8. All unsupported features must produce explicit errors before solving.
9. No silent fallback to an external solver.
10. Every numerical algorithm must have independent correctness and regression tests.
11. Model compilation and allocated numerical workspaces must be reusable across repeated solves.
12. Performance claims must be supported by reproducible benchmarks.

Development-time comparison against Ipopt, SciPy, and other reference solvers is permitted. Those reference systems must not be required by production installations.

## 1.3 Definition of success

The initial production milestone is achieved when the Rust backend can independently compile and solve a representative collection of continuous GEKKO models across simulation, optimization, estimation, and MPC; return compatible Python results; and pass numerical correctness, reliability, and packaging tests.

Matching undocumented internal behaviors of external solvers is not required.

Numerical agreement and externally observable user behavior matter more than internal implementation equivalence.

---

# 2. Development Principles

## 2.1 Build the engine independently of GEKKO

GEKKO is the first supported modeling frontend, not the foundational internal architecture.

The Rust core should consume a general intermediate representation rather than Python objects or legacy text formats.

Maintain a strict separation between:

1. GEKKO model extraction.
2. Frontend compatibility and semantic interpretation.
3. Mathematical model representation.
4. Expression compilation and automatic differentiation.
5. DAE discretization and optimal-control transcription.
6. Nonlinear algorithms.
7. Linear algebra and numerical kernels.
8. Results and Python interoperability.

Do not mix these layers merely to simplify early implementation.

## 2.2 Deliver working vertical slices

Avoid implementing every subsystem in isolation before producing a working solve.

The first milestone should demonstrate:

GEKKO Python model → Rust model compiler → Rust nonlinear solver → Python result.

After that, extend the same pipeline to differential equations, estimation, and MPC.

## 2.3 Correctness precedes optimization

Use straightforward, thoroughly tested numerical methods before aggressive optimization.

Optimized implementations must produce equivalent results against known-correct reference implementations.

Do not sacrifice numerical robustness for attractive performance benchmarks.

## 2.4 Explicit feature support

Maintain a machine-readable compatibility manifest.

Every GEKKO feature should have one of these classifications:

- Supported and validated.
- Supported with documented limitations.
- Experimental.
- Unsupported.
- Not applicable.

Unsupported functionality must not be silently ignored or approximated.

## 2.5 Reproducible engineering

Every milestone must have:

- A mathematical or behavioral specification.
- An implementation.
- Unit tests.
- Integration tests.
- Numerical regression tests.
- Performance measurements where relevant.
- Written acceptance criteria.

Use small, reviewable implementation changes.

---

# 3. Repository Structure

Create a Rust Cargo workspace with a separate Python package.

```text
gekko-rs/
│
├── Cargo.toml
├── Cargo.lock
├── pyproject.toml
├── README.md
├── LICENSE-MIT
├── LICENSE-APACHE
├── CONTRIBUTING.md
│
├── crates/
│   ├── gekko-frontend/
│   ├── model-ir/
│   ├── expression/
│   ├── autodiff/
│   ├── compiler/
│   ├── sparse/
│   ├── dense/
│   ├── linear-solver/
│   ├── nonlinear/
│   ├── transcription/
│   ├── integrators/
│   ├── estimation/
│   ├── optimal-control/
│   ├── runtime/
│   ├── compatibility/
│   └── python-bindings/
│
├── python/
│   └── gekko_rust/
│       ├── __init__.py
│       ├── backend.py
│       ├── converter.py
│       ├── model_adapter.py
│       └── result_adapter.py
│
├── examples/
│   ├── steady_state/
│   ├── dae/
│   ├── estimation/
│   └── mpc/
│
├── tests/
│   ├── fixtures/
│   ├── compiler/
│   ├── autodiff/
│   ├── nonlinear/
│   ├── dynamics/
│   ├── compatibility/
│   ├── integration/
│   └── regression/
│
├── benchmarks/
│   ├── nlp/
│   ├── dae/
│   ├── mpc/
│   └── reference/
│
├── docs/
│   ├── architecture/
│   ├── compatibility/
│   ├── numerical/
│   ├── development/
│   └── decisions/
│
└── .github/
    └── workflows/
```

Crates can be combined initially where justified. Avoid artificial abstraction or unnecessary micro-crates.

Keep the numerical model and optimization crates independent of the GEKKO compatibility layer.

---

# 4. GEKKO Integration

## 4.1 Inspect the existing GEKKO implementation

Before modifying code, examine the exact pinned GEKKO release.

Review:

```text
gekko/gekko.py
gekko/gk_operators.py
gekko/gk_variable.py
gekko/gk_parameter.py
gekko/gk_global_options.py
gekko/gk_solver_extension.py
gekko/gk_solver_extension_amplpy.py
gekko/gk_solver_extension_pyomo.py
```

Inspect the actual versioned source rather than assuming these files expose stable internal contracts.

Determine:

- Where GEKKO builds expression strings.
- How equations and objectives are stored.
- How variables and parameters are assigned names.
- How GEKKO handles intermediates.
- How differential notation is represented.
- How connections are represented.
- How GEKKO's built-in objects are stored.
- How options are validated.
- How solver extensions are dispatched.
- How results and solver status are written back.
- How time grids and measurement arrays are represented.

Create a versioned document containing the observed integration contracts.

## 4.2 Integration strategy

Use a thin Python adapter that extracts the existing GEKKO in-memory model and constructs a structured Rust model.

Do not generate temporary model text or database files on disk for execution.

Do not invoke any external solver binary or remote execution path.

Initially implement an independently callable integration:

```python
from gekko_rust import solve

result = solve(m)
```

This must work before modifying GEKKO's extension dispatch.

Next, integrate with the existing `SOLVER_EXTENSION` mechanism in a small, maintainable GEKKO integration layer.

Desired behavior:

```python
m.options.SOLVER_EXTENSION = "RUST"
m.solve()
```

Provide a proof that this path runs completely in-process without model file generation, external binary invocation, or network communication.

The implementation must not assume that registering a new string value is sufficient. Inspect and modify the actual option validation and dispatch mechanisms as needed.

## 4.3 Python-to-Rust model transfer

Define an explicit, versioned model schema.

The model representation should include:

```text
Model
├── Variables
├── Parameters
├── Constants
├── Intermediates
├── Equations
├── Objectives
├── Connections
├── Objects
├── Time grid
├── Operating mode
├── Global options
├── Variable-specific options
└── Initial state / warm-start data
```

Use native PyO3 extraction for the public integration.

Define a serializable, versioned representation for testing, diagnostics, and potential future interoperability. Do not require JSON serialization in the hot path.

Each model entity must have a stable identifier independent of its Python object identity or display name.

The schema must distinguish scalar values, time-varying values, fixed parameters, decision variables, and initial conditions.

## 4.4 Python result compatibility

The backend must populate appropriate GEKKO result fields, including:

- Variable `.value`.
- Parameter and trajectory values where applicable.
- `APPSTATUS`.
- `SOLVESTATUS`.
- `OBJFCNVAL`.
- Solution time where meaningful.
- MV and FV result fields as supported.
- CV prediction and estimation fields as supported.

Confirm the exact semantics and mutability of each GEKKO result option from the pinned release.

Do not invent success statuses for failed or partially converged solves.

Preserve detailed backend diagnostics through an additional Rust-specific result object.

---

# 5. Mathematical Intermediate Representation

## 5.1 Core requirements

Implement a typed mathematical expression graph.

Initial node types:

```rust
enum Expr {
    Constant(f64),
    Variable(VariableId),
    Parameter(ParameterId),

    Add(ExprId, ExprId),
    Sub(ExprId, ExprId),
    Mul(ExprId, ExprId),
    Div(ExprId, ExprId),
    Pow(ExprId, ExprId),
    Neg(ExprId),

    Sin(ExprId),
    Cos(ExprId),
    Tan(ExprId),
    Exp(ExprId),
    Log(ExprId),
    Sqrt(ExprId),

    Derivative(ExprId),
}
```

This is an illustrative starting point, not the final ownership or memory layout.

A production implementation should use arena-based graph storage and integer node identifiers to avoid deeply nested allocations.

Support additional GEKKO operators and functions after auditing actual usage.

## 5.2 Equation representation

Represent equalities and inequalities explicitly.

Internally normalize constraints using documented conventions, such as:

\[
c_E(x,p)=0
\]

\[
c_L(x,p)\geq0
\]

or a bound-based formulation:

\[
l_c\leq c(x,p)\leq u_c
\]

The latter is preferable for the general NLP interface.

Do not infer constraint direction from raw text after initial parsing.

## 5.3 Compiler passes

Implement:

1. Parsing and name resolution.
2. Type and semantic validation.
3. Constant folding.
4. Algebraic simplification.
5. Common-subexpression elimination.
6. Structural sparsity detection.
7. Topological graph ordering.
8. Expression evaluation planning.
9. Derivative graph generation.
10. Parameter-binding and reusable execution plans.

More advanced transformations, such as nonlinear presolve and graph rewriting, can be deferred.

## 5.4 Mathematical domain handling

Handle undefined or invalid function evaluations explicitly.

Examples:

- Division by zero.
- Logarithm of a nonpositive value.
- Square root of a negative value.
- Invalid fractional powers.
- NaN or infinite intermediate values.
- Nondifferentiable expressions.

Return meaningful evaluation errors and allow the nonlinear solver to attempt appropriate recovery where mathematically justified.

Never silently replace invalid values with zero.

## 5.5 Parser security

If parsing GEKKO expression strings, use a proper parser.

Do not use Python `eval`, Rust shell execution, arbitrary code evaluation, or unrestricted dynamic function lookup.

Only explicitly supported mathematical syntax is permitted.

Malformed expressions must produce structured errors indicating the relevant GEKKO expression or entity.

---

# 6. Automatic Differentiation

Implement a Rust-native derivative system over the mathematical IR.

## 6.1 Required derivatives

Support:

- Objective gradients.
- Constraint Jacobians.
- Sparse Jacobian structures.
- Jacobian-vector products.
- Vector-Jacobian products.
- Lagrangian Hessians.
- Hessian-vector products.

Implement forward and reverse automatic differentiation, selecting the appropriate mode for each computation.

Initial milestones may use a simpler derivative implementation before adding advanced sparse Hessian techniques.

## 6.2 Sparsity

Determine structural sparsity during compilation where possible.

Store Jacobians in compressed sparse column or compressed sparse row form as appropriate.

Avoid reconstructing sparsity patterns during repeated function evaluations.

Provide a stable mapping between graph derivatives and solver matrix entries.

## 6.3 Testing

Compare analytical derivatives against high-accuracy finite differences on well-conditioned test cases.

Use complex-step differentiation only for supported analytic functions and implementations.

Test:

- Polynomial expressions.
- Transcendental functions.
- Deep expression graphs.
- Shared subexpressions.
- Sparse and dense Jacobians.
- Hessian symmetry.
- Mixed scaling.
- Expressions containing parameters.

Use directional derivative tests for high-dimensional problems.

Derivative acceptance thresholds must account for finite-difference truncation and roundoff errors.

---

# 7. Numerical Linear Algebra

## 7.1 Design interfaces first

Create a linear-solver abstraction that supports:

```rust
trait LinearSolver {
    fn analyze(&mut self, pattern: &SparsePattern)
        -> Result<(), LinearError>;

    fn factorize(&mut self, values: &[f64])
        -> Result<(), LinearError>;

    fn solve(&mut self, rhs: &[f64], out: &mut [f64])
        -> Result<(), LinearError>;
}
```

This is conceptual. Production interfaces may separate symbolic and numerical factorization types and use immutable analysis objects.

Support additional capabilities for symmetric indefinite matrices, inertia, regularization, multiple right-hand sides, and numerical diagnostics.

## 7.2 Initial backend

Use a permissively licensed Rust-native numerical implementation as the initial backend where suitable.

Evaluate the actual capabilities and licenses of:

- faer.
- Clarabel's internal linear algebra components, where independently reusable.
- Other maintained Rust sparse factorization implementations.

Do not assume that a particular existing library provides robust general symmetric indefinite factorization without verifying that capability.

A temporary simple, correct implementation is acceptable for small problems.

Clearly mark its matrix-size and numerical limitations.

## 7.3 Long-term sparse solver

Implement a new sparse symmetric indefinite LDLᵀ solver.

Target:

\[
PAP^\top=LDL^\top
\]

Required capabilities:

- Symbolic factorization.
- Fill-reducing ordering.
- Elimination trees.
- Supernodal or multifrontal factorization.
- Numerical pivoting.
- 1×1 and 2×2 pivots.
- Delayed pivots.
- Accurate inertia where supported.
- Repeated numerical factorization.
- Factor and workspace reuse.
- Iterative refinement.
- Numerical diagnostics.

The initial GEKKO implementation must not be blocked on completion of this long-term solver.

## 7.4 Performance

Benchmark:

- Analysis time.
- Factorization time.
- Triangular solve time.
- Total linear-solver time.
- Peak memory.
- Repeated factorization.
- Thread scaling.

Compare only under equivalent numerical accuracy requirements.

---

# 8. Nonlinear Programming Engine

## 8.1 Problem formulation

Support general continuous NLPs:

\[
\min_x f(x,p)
\]

subject to:

\[
l_g\leq g(x,p)\leq u_g
\]

\[
l_x\leq x\leq u_x
\]

where \(p\) represents fixed or updated model parameters.

## 8.2 Initial algorithm

Implement a primal-dual interior-point method, with documented handling of inequality constraints, bounds, slacks, dual variables, and barrier parameters.

Required functionality:

- Objective and constraint scaling.
- Primal-dual residual evaluation.
- Sparse KKT assembly.
- Newton step computation.
- Barrier parameter strategy.
- Fraction-to-boundary rules.
- Line search.
- Globalization.
- Regularization.
- Termination checks.
- Failure diagnostics.

A conventional backtracking line search may be used for an early constrained solver if supported by a mathematically coherent merit function.

A mature production implementation should include stronger globalization, such as filter line search and a feasibility restoration strategy.

Do not report robust general NLP support before these mechanisms are tested.

## 8.3 Alternative methods

Plan a future SQP solver using the same model and derivative interfaces.

Do not implement IPM and SQP in parallel until one end-to-end solver is operational.

## 8.4 Convergence checks

Track at least:

- Primal feasibility.
- Dual feasibility.
- Stationarity.
- Complementarity.
- Barrier parameter.
- Relative step size.
- Objective progress.
- Iteration count.

Separate successful optimal termination from acceptable termination, iteration limits, numerical failure, infeasibility indications, and user interruption.

Do not claim proven infeasibility solely because the optimizer failed to converge.

## 8.5 Presolve and scaling

Implement conservative preprocessing:

- Fixed-variable elimination.
- Simple bound propagation.
- Detection of obvious inconsistent bounds.
- Removal of trivial identities.
- Basic equation and variable scaling.

Aggressive nonlinear reformulations must preserve model semantics and be independently validated.

---

# 9. Differential-Algebraic Equations

## 9.1 Target model

Support systems of the form:

\[
F(t,x,\dot{x},z,u,p)=0
\]

where:

- \(x\) are differential states.
- \(z\) are algebraic variables.
- \(u\) are inputs.
- \(p\) are parameters.

Support explicit ODEs as a special case.

Initial compatibility should target sufficiently regular index-1 DAEs.

Higher-index systems must either undergo a validated index-reduction process or be rejected with a clear diagnostic.

## 9.2 Simultaneous transcription

Implement orthogonal collocation on finite elements.

Support GEKKO's time grids and the documented meaning of `NODES`.

Required capabilities:

- Nonuniform time intervals.
- Collocation nodes.
- Differentiation matrices.
- Defect constraints.
- Algebraic constraints.
- Initial-condition handling.
- Time-varying inputs.
- State bounds.
- Path constraints.
- Endpoint conditions.

Verify each collocation coefficient against independently computed reference values.

## 9.3 Sequential integration

Implement a separate integration interface.

Initial methods:

- Explicit Runge–Kutta for nonstiff ODEs.
- Implicit integration for stiff ODEs and appropriate DAEs.
- Adaptive error control where the method supports it.

A sequential simulator should not simply call the simultaneous NLP engine and relabel the result.

The two approaches should share the compiled equation and derivative infrastructure.

## 9.4 Validation

Test against analytical solutions and trusted reference integrators.

Include:

- Exponential decay.
- Harmonic oscillator.
- Nonlinear pendulum.
- Stiff reaction kinetics.
- Index-1 algebraic constraints.
- Nonuniform time grids.
- Time-varying inputs.
- Conservation laws.

Compare both state accuracy and constraint consistency.

---

# 10. GEKKO Operating Modes

Implement the supported modes incrementally.

## 10.1 IMODE 1: Steady-state simulation

Solve nonlinear algebraic equation systems.

Support consistent initialization, equation residuals, variable bounds, and useful diagnostics for underdetermined, overdetermined, and singular systems.

Acceptance: representative nonlinear equation systems solve with accurate residuals.

## 10.2 IMODE 3: Steady-state optimization

Support continuous constrained nonlinear optimization with explicit objectives.

Acceptance: benchmark NLPs converge with validated objective and KKT accuracy.

## 10.3 IMODE 2: Steady-state estimation

Support parameter estimation over multiple measurements or operating points.

Implement FV/MV estimation semantics and measurement objectives appropriate to the selected mode.

Acceptance: recover known parameters from synthetic noisy and noise-free data.

## 10.4 IMODE 4: Simultaneous dynamic simulation

Use DAE collocation.

Acceptance: dynamic solutions agree with analytical and trusted numerical references.

## 10.5 IMODE 6: Simultaneous dynamic optimization / MPC

Implement dynamic NLP transcription with manipulated variables, controlled variables, bounds, movement constraints, and objectives.

Acceptance: solve nonlinear control problems with validated control trajectories.

## 10.6 IMODE 5: Moving horizon estimation

Support dynamic parameter and state estimation with measurement data.

Include the required measurement weighting and estimator initialization semantics.

Acceptance: recover states and parameters in controlled synthetic experiments.

## 10.7 IMODE 7: Sequential simulation

Use the sequential integration engine.

Acceptance: obtain accurate dynamic trajectories without simultaneous horizon-wide NLP transcription.

## 10.8 IMODE 8: Sequential estimation

Implement a sequential estimation workflow consistent with documented GEKKO semantics.

Acceptance: representative dynamic estimation cases pass numerical and compatibility tests.

## 10.9 IMODE 9: Sequential dynamic control

Implement a sequential dynamic optimization workflow.

Acceptance: representative closed-loop control cases pass trajectory, feasibility, and warm-start tests.

Do not claim support for a mode merely because a related solver algorithm exists. Each mode requires its own compatibility tests.

---

# 11. Model Predictive Control

## 11.1 Initial goal

Provide correct GEKKO-compatible nonlinear MPC in IMODE 6.

The first version may solve the resulting sparse NLP using the general nonlinear solver.

A specialized real-time optimal-control solver can be introduced afterward.

## 11.2 GEKKO control semantics

Implement and validate the relevant behavior of:

### Manipulated variables

- `STATUS`
- `FSTATUS`
- `MEAS`
- `LOWER`
- `UPPER`
- `DMAX`
- `DMAXHI`
- `DMAXLO`
- `DCOST`
- `MV_STEP_HOR`
- `NEWVAL`
- `NXTVAL`
- `PRED`

### Controlled variables

- `STATUS`
- `FSTATUS`
- `MEAS`
- `SP`
- `SPHI`
- `SPLO`
- `TAU`
- `TR_INIT`
- `TR_OPEN`
- `MEAS_GAP`
- `PRED`
- `MODEL`

### Global behavior

- `IMODE`
- `NODES`
- `CV_TYPE`
- `EV_TYPE`
- `TIME_SHIFT`
- `CTRL_HOR`
- `CTRL_TIME`
- `PRED_HOR`
- `PRED_TIME`
- Relevant initialization and tolerance options.

Do not assume that every GEKKO tuning option can simply be forwarded to the NLP solver.

Many options change the mathematical optimization problem.

Create an explicit mapping from each supported option to its generated objectives, constraints, and state updates.

## 11.3 Repeated-solve architecture

Compile a control model once.

Permit updates to:

- Measurements.
- Setpoints.
- Initial states.
- Time-varying parameters.
- Disturbances.
- Control bounds.

Reuse compiled expressions, derivative sparsity, symbolic matrix analysis, and allocated numerical buffers.

Implement warm-starting of primal trajectories, bound multipliers, constraint multipliers, and solver state where appropriate.

Use time-horizon shifting that respects actual GEKKO time semantics.

## 11.4 Structured optimal-control solver

After the general MPC implementation is stable, introduce a stage-structured optimization backend.

Target:

- Block-structured KKT systems.
- Riccati recursions.
- SQP or Gauss–Newton SQP.
- Real-time iteration.
- Horizon shifting.
- Preallocated workspaces.
- Deterministic numerical execution where practical.

Preserve the ability to use the general sparse solver when the structured assumptions are not satisfied.

## 11.5 MPC benchmark applications

Build examples including:

1. First-order process control.
2. Second-order process with input constraints.
3. Nonlinear tank level control.
4. Cart-pole stabilization.
5. Nonlinear vehicle trajectory tracking.
6. Multi-input, multi-output process control.

For each benchmark, report:

- Closed-loop tracking error.
- Constraint violations.
- Control movement.
- Objective values.
- Solver failures.
- Mean, median, P95 and P99 solve time.
- Compilation time.
- Warm-start performance.
- Number of allocations during repeated solves.

Test complete closed-loop simulations, not only isolated optimization calls.

---

# 12. Moving Horizon Estimation

Implement MHE as a first-class capability rather than an afterthought.

## 12.1 Required features

- State estimation.
- Parameter estimation.
- Measurement residual objectives.
- Time-varying measurements.
- Missing or inactive measurements where GEKKO supports them.
- Measurement weighting.
- Initial-state estimation.
- State and parameter bounds.
- Sliding estimation windows.
- Warm starts.
- Arrival-cost treatment where defined by the supported GEKKO semantics.

## 12.2 Validation

Create synthetic systems with known ground-truth states and parameters.

Test:

- Noise-free measurements.
- Gaussian measurement noise.
- Missing samples.
- Poor initial estimates.
- Model mismatch.
- Slowly varying parameters.
- Changing input signals.

Report estimation error, solver robustness, runtime, and sensitivity to initialization.

---

# 13. GEKKO Feature Compatibility

## 13.1 Required in the first release

Prioritize:

- `Const`
- `Param`
- `Var`
- `FV`
- `MV`
- `SV`
- `CV`
- `Intermediate`
- `Equation`
- `Equations`
- `Obj`
- `Minimize`
- `Maximize`
- `.dt()`
- Time arrays.
- Numeric constants.
- Standard arithmetic operators.
- Standard smooth nonlinear functions.
- Bounds.
- Common objective and measurement options.

## 13.2 Connections

Implement ordinary variable connections and fixed-value connections needed by the supported models.

Later extend to all relevant time-indexed and collocation-node connections.

Connections must be handled semantically, not merely converted into extra equality constraints without considering initialization and variable elimination.

## 13.3 GEKKO objects

Prioritize continuous objects that are common in simulation and control.

Candidate examples:

- Smooth absolute value.
- Smooth minimum and maximum.
- Summation objects.
- Linear algebra objects.
- State-space models.
- ARX models.
- Piecewise-linear approximations.
- Interpolation and spline objects.

Determine the actual source-level and documented semantics before deciding the precise release order.

Unsupported object types must produce errors that identify the object and suggest an alternative where appropriate.

## 13.4 Deferred features

Explicitly defer:

- ~~Binary variables, general integer variables, MINLP, discrete switching logic that requires
  integer decisions~~ — brought into scope by ADR-0017 (owner, 2026-12-11): integer variables
  are supported in IMODE 1–7 by nonlinear branch and bound, never relaxed.
- Mixed-integer complementarity formulations.
- Specialized flowsheet objects not covered by the continuous-control scope.
- External solver-specific features that cannot be reproduced without undocumented behavior.

Do not silently replace a mixed-integer model with its continuous relaxation.

---

# 14. Persistent Compiled Models

A significant design goal is to avoid recompilation during repeated MPC and MHE solves.

## 14.1 Runtime objects

Design a runtime resembling:

```rust
let model = Compiler::compile(problem)?;

let mut session = SolverSession::new(model, options)?;

session.set_parameter("setpoint", 10.0)?;

let result = session.solve()?;
```

This is illustrative.

The production API should prefer stable identifiers and typed parameter handles rather than string lookup during the numerical hot path.

## 14.2 Model lifecycle

Separate:

1. Structural model compilation.
2. Numerical initialization.
3. Parameter updates.
4. Solve execution.
5. Result extraction.
6. Warm-start updates.
7. Optional structural recompilation.

Structural changes must invalidate the relevant caches.

Numerical value changes should reuse compiled and symbolic data wherever safe.

## 14.3 Allocation policy

Document allocation behavior for each API.

Initial releases may allocate during nonlinear optimization.

Later MPC-specific APIs should permit preallocation and report when allocations occur.

Avoid claiming hard real-time behavior until worst-case execution and allocation guarantees have been demonstrated.

---

# 15. Testing Strategy

## 15.1 Test categories

Implement the following test suites:

### A. Parser and compiler tests

Verify that expressions and model semantics are translated correctly.

### B. Automatic differentiation tests

Check derivatives against independent numerical references.

### C. Linear algebra tests

Check factorization residuals, solve residuals, rank behavior, and inertia where applicable.

### D. NLP tests

Verify convergence, feasibility, complementarity, and stationarity.

### E. DAE tests

Verify trajectories, discretization consistency, and algebraic constraints.

### F. GEKKO compatibility tests

Run equivalent GEKKO model definitions with the standard and Rust backends.

### G. MPC and MHE tests

Verify repeated solve behavior and closed-loop or estimation performance.

### H. Performance regression tests

Track execution time, memory, allocation count, and solver iteration counts.

## 15.2 Differential testing

Use independent open-source reference solvers (such as Ipopt and SciPy) and analytical solutions as behavioral references during development.

The reference system is used only in separately labeled development and benchmark environments.

For each test, record:

```text
Model name
GEKKO version
Operating mode
Initial values
Parameters and measurements
Solver options
Reference solver version
Variable solution
Objective
Constraint residual
KKT residual, if available
Solver status
Elapsed time
```

Do not require bitwise equality.

Compare normalized numerical errors and documented observable behavior.

Where multiple optima exist, verify feasibility and optimality conditions rather than only solution-vector equality.

## 15.3 Benchmark repositories

Use appropriate problems from:

- CUTEst for general NLP.
- The SuiteSparse Matrix Collection for sparse numerical kernels.
- GEKKO's own documented examples.
- Public dynamic optimization examples.
- Independently developed control benchmark systems.

Check licensing and permitted redistribution for all benchmark problems.

## 15.4 Failure testing

Include:

- Infeasible optimization problems.
- Singular Jacobians.
- Inconsistent algebraic constraints.
- Nearly singular KKT matrices.
- Badly scaled variables.
- Incorrect initial conditions.
- Nonfinite model values.
- Invalid equation syntax.
- Duplicate variable names.
- Unsupported objects.
- Incorrect time-array lengths.
- Repeated solves after failure.

No failure case may result in a false success status.

---

# 16. Numerical Acceptance Criteria

Define separate validation thresholds for different model classes.

Initial proposed targets:

| Metric | Initial target |
|---|---|
| Smooth expression derivative tests | Relative directional error approximately 1e-6 or better, with scale-aware absolute criteria |
| Well-conditioned linear-system residual | Approximately 1e-10 or better when appropriately scaled |
| Standard NLP primal feasibility | 1e-6 scaled or better |
| Standard NLP KKT residual | 1e-5 scaled or better initially |
| Simple ODE convergence | Verified empirical order of accuracy |
| DAE algebraic consistency | Within defined scale-aware tolerances |
| MPC reference tracking | Comparable to GEKKO under matched problem formulations |
| Repeated-solve model compilation | No structural recompilation when only supported numerical parameters change |

These are proposed engineering targets, not universal guarantees.

Tests must specify exact error definitions and scaling.

Hard, ill-conditioned, or near-singular problems may require different tolerances and diagnostic classifications.

Never judge a numerical algorithm solely by its reported solver status.

---

# 17. Performance Requirements

Performance development follows numerical correctness.

## 17.1 Benchmark decomposition

Measure separately:

- Python extraction.
- Python-to-Rust data transfer.
- Parsing.
- Expression compilation.
- Symbolic differentiation.
- DAE transcription.
- NLP iterations.
- Sparse factorization.
- Linear solves.
- Result transfer.
- Total wall-clock execution.

## 17.2 Important comparisons

Compare:

1. Cold solve: Rust solver from initial guesses.
2. Warm solve: Rust solver reusing compiled models and previous iterates.
3. Repeated MPC solve with parameter updates.
4. Larger sparse NLP models.
5. Stiff DAE simulation.
6. Moving horizon estimation.
7. Memory consumption.

Ensure equivalent model semantics, accuracy requirements, thread counts, hardware, and stopping criteria.

## 17.3 Initial performance goal

The first version needs to be reliable and reasonably efficient, not necessarily faster than every existing solver.

The architectural performance priority is eliminating avoidable repeated compilation and allocation.

Do not claim a specific speedup until it has been independently measured.

---

# 18. Error Handling and Diagnostics

Define a typed error hierarchy.

Examples:

```text
FrontendError
ParseError
UnsupportedFeature
InvalidModel
DimensionMismatch
InvalidInitialCondition
InvalidTimeGrid
DomainEvaluationError
DerivativeError
LinearSolverError
NumericalBreakdown
InfeasibleProblem
IterationLimit
TimeLimit
Interrupted
InternalError
```

Some of these should be solver termination states rather than exceptions; distinguish recoverable solver outcomes from invalid inputs and internal faults.

Each error should provide:

- Category.
- Human-readable explanation.
- Associated model entity when available.
- Numerical diagnostic details where appropriate.
- Suggested remediation when reliable.

Avoid panicking across the Python FFI boundary.

Catch internal Rust panics at suitable boundaries where feasible and translate them into controlled Python exceptions, without hiding programmer defects during testing.

---

# 19. Security, Licensing, and Dependency Policy

## 19.1 License

Use MIT OR Apache-2.0 for newly authored Rust code, subject to legal review of incorporated components.

Do not incorporate HSL or proprietary external numerical code.

Mathematical algorithms may be independently implemented from public literature.

Maintain documentation of implementation provenance and third-party licenses.

## 19.2 Dependencies

Prefer:

- Widely used, maintained Rust crates.
- Clear licensing.
- Auditable code.
- Reproducible builds.
- Small dependency surface in core numerical paths.

Pin dependency versions for reproducible releases.

Audit packages for security advisories and license compatibility.

## 19.3 Unsafe Rust

Allow `unsafe` only where justified by measured performance or FFI requirements.

Each unsafe block must document its invariants.

Run appropriate memory-safety and undefined-behavior checks in development.

## 19.4 External code

Do not copy substantial implementation code from incompatible licenses.

Do not use reverse-engineered proprietary source as a foundation.

Behavioral tests against documented public interfaces are acceptable within applicable legal constraints.

---

# 20. Packaging and Installation

## 20.1 Installation goal

Provide an installable Python package:

```bash
pip install gekko-rust
```

This is a future target, not an existing package command.

It should install the compiled Rust extension without requiring users to install Rust manually.

## 20.2 Supported platforms

Initial CI targets:

- Ubuntu Linux x86-64.
- Windows x86-64.
- macOS Apple Silicon.
- macOS x86-64 where build infrastructure permits.

Expand architectures later.

Use maturin for wheel generation and automated publishing.

## 20.3 Integration strategy

Initially publish the Rust backend independently.

Maintain a small, documented GEKKO integration patch.

If possible, contribute the solver-extension registration upstream once the backend is demonstrably useful.

Do not make the project dependent on upstream GEKKO accepting the patch.

---

# 21. Continuous Integration

Configure automated CI for:

- Rust formatting.
- Rust linting.
- Python linting.
- Unit tests.
- Integration tests.
- Documentation tests.
- Feature compatibility tests.
- Cross-platform wheel builds.
- Dependency and license auditing.
- Numerical regression smoke tests.

Run expensive benchmarks separately from ordinary pull-request tests.

Store benchmark hardware details and solver configurations with results.

Require deterministic random seeds in generated regression tests.

Where floating-point or parallel execution produces nondeterminism, use scientifically appropriate tolerance-based validation.

---

# 22. Implementation Phases

The phases below are sequential at the milestone level. Small tasks within a phase may be parallelized after their interfaces are established.

## Phase 0 — Repository and architecture

**Objective:** Establish the project foundation.

Tasks:

1. Pin the reference GEKKO release.
2. Inspect the GEKKO source.
3. Document the solver-extension mechanism.
4. Define supported initial features.
5. Define Rust crate boundaries.
6. Define the model interchange schema.
7. Configure Cargo and Python packaging.
8. Configure CI.
9. Create the compatibility manifest.
10. Add architecture decision records.

**Exit criteria:**

- Workspace builds.
- Python extension imports.
- A GEKKO model can be inspected in-process without external solver execution.
- Unsupported features can be detected.
- Architecture and schema are documented.

## Phase 1 — Expression compiler

**Objective:** Convert GEKKO mathematical expressions into executable Rust IR.

Tasks:

1. Build tokenizer and parser.
2. Build expression DAG.
3. Implement variable and parameter binding.
4. Implement equation normalization.
5. Add model validation.
6. Add graph simplification.
7. Implement objective and residual evaluation.
8. Add parser and evaluation tests.

**Exit criteria:**

- A static GEKKO model compiles.
- Expressions evaluate correctly.
- Malformed expressions produce useful errors.
- No external solver binary dependency is present.

## Phase 2 — Automatic differentiation

**Objective:** Generate correct derivatives natively.

Tasks:

1. Implement forward differentiation.
2. Implement reverse differentiation.
3. Implement gradient evaluation.
4. Implement Jacobian assembly.
5. Add structural sparsity.
6. Implement basic Hessian calculations.
7. Add derivative tests.

**Exit criteria:**

- Reference derivative tests pass.
- Sparse patterns are reusable.
- Parameters can change without rebuilding the expression graph.

## Phase 3 — Static nonlinear solving

**Objective:** Deliver a working continuous optimization backend.

Tasks:

1. Implement nonlinear equation solving.
2. Integrate linear algebra.
3. Implement a basic constrained NLP algorithm.
4. Add bounds and inequalities.
5. Add convergence diagnostics.
6. Add numerical scaling.
7. Implement solution transfer.
8. Connect to GEKKO's solver extension.

**Exit criteria:**

- IMODE 1 and 3 benchmarks pass within the declared feature scope.
- Python results are populated.
- All solves run in-process without spawning external solver processes.
- Reference numerical comparison tests pass.

**This is the first major public prototype milestone.**

## Phase 4 — Robust nonlinear optimization

**Objective:** Improve numerical reliability.

Tasks:

1. Implement robust primal-dual KKT handling.
2. Add globalization.
3. Add regularization.
4. Add infeasibility diagnostics and restoration.
5. Improve sparse matrix infrastructure.
6. Add warm starts.
7. Test difficult optimization problems.

**Exit criteria:**

- A published NLP benchmark suite reaches predefined reliability targets.
- Failure states are accurately classified.
- Solver behavior is reproducible and documented.

## Phase 5 — DAE transcription

**Objective:** Support dynamic models.

Tasks:

1. Add derivative nodes.
2. Add time grids.
3. Implement collocation coefficients.
4. Implement finite-element transcription.
5. Add initial-condition and boundary semantics.
6. Support differential and algebraic variables.
7. Validate stiff and nonstiff examples.

**Exit criteria:**

- IMODE 4 representative cases pass.
- Dynamic solutions agree with independent references.
- Invalid DAE formulations produce useful diagnostics.

## Phase 6 — Dynamic optimization and MPC

**Objective:** Support GEKKO nonlinear MPC.

Tasks:

1. Implement dynamic objective transcription.
2. Implement MV and CV semantics.
3. Add control bounds and movement limits.
4. Add setpoint objectives.
5. Add persistent compiled models.
6. Add parameter updates.
7. Add warm starts.
8. Add horizon shifting.
9. Build closed-loop benchmark examples.

**Exit criteria:**

- Supported IMODE 6 models execute natively in Rust.
- Reference MPC trajectories are reproduced within declared tolerances.
- Repeated solves reuse compiled structures.
- Closed-loop performance and feasibility are validated.

**This is the primary initial product milestone.**

## Phase 7 — Estimation

**Objective:** Implement parameter estimation and MHE.

Tasks:

1. Add steady-state estimation.
2. Add measurement objectives.
3. Add FV estimation.
4. Add dynamic state estimation.
5. Add MHE windows.
6. Add measurement and warm-start semantics.
7. Add synthetic estimation benchmarks.

**Exit criteria:**

- Supported IMODE 2 and 5 cases pass.
- Parameter and state estimation accuracy is verified.
- Repeated estimation runs behave correctly.

## Phase 8 — Sequential modes

**Objective:** Complete the continuous-mode family.

Tasks:

1. Implement sequential integration.
2. Add implicit DAE integration.
3. Implement sequential simulation.
4. Implement sequential estimation.
5. Implement sequential control.
6. Compare against simultaneous methods.

**Exit criteria:**

- Supported IMODE 7, 8 and 9 tests pass.
- Numerical accuracy and expected mode semantics are documented.

## Phase 9 — Feature compatibility and hardening

**Objective:** Prepare a broadly useful release.

Tasks:

1. Complete prioritized continuous GEKKO objects.
2. Complete relevant connections and options.
3. Harden error handling.
4. Test cross-platform packaging.
5. Improve compiler diagnostics.
6. Increase benchmark coverage.
7. Eliminate identified performance regressions.
8. Audit licenses and security.
9. Write user and developer documentation.

**Exit criteria:**

- Compatibility manifest is published.
- All declared supported features pass.
- No known silent semantic incompatibilities remain.
- Wheels install successfully on supported platforms.
- Release benchmark reports are reproducible.

---

# 23. Release Milestones

| Release | Required functionality |
|---|---|
| 0.1 | GEKKO extraction, expression compiler, evaluation |
| 0.2 | Sparse AD, static nonlinear equations, basic NLP |
| 0.3 | GEKKO extension integration, IMODE 1 and 3 |
| 0.4 | Robustness improvements, static estimation |
| 0.5 | DAE collocation and IMODE 4 |
| 0.6 | Dynamic optimization and IMODE 6 |
| 0.7 | Repeated solve, MPC warm starts, core CV/MV compatibility |
| 0.8 | Dynamic estimation and IMODE 5 |
| 0.9 | Sequential modes and broader continuous-feature compatibility |
| 1.0 | Validated continuous GEKKO backend with documented limits |

Release numbers describe feature goals, not a commitment to schedule.

Do not release a version simply because the preceding version was completed.

---

# 24. Claude Development Workflow

Follow this workflow for every implementation task.

## Step 1 — Inspect

Read the relevant source files, project specifications, and tests.

Identify existing interfaces that the proposed code must satisfy.

Do not modify code before understanding the contract.

## Step 2 — Specify

Write down:

- Mathematical or behavioral requirements.
- Input/output contracts.
- Error cases.
- Numerical tolerances.
- Relevant invariants.
- Acceptance tests.

## Step 3 — Implement

Write a minimal implementation that satisfies the specification.

Prefer straightforward code over premature optimization.

Do not introduce unnecessary dependencies or abstractions.

## Step 4 — Test

Run:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets
cargo test --workspace
```

Run applicable Python integration tests as well.

Add regression tests for every discovered defect.

## Step 5 — Validate independently

For numerical changes, validate results against:

- Analytical solutions.
- Independent derivative calculations.
- Trusted numerical references.
- GEKKO reference behavior where applicable.

Do not treat passing a self-authored unit test as sufficient evidence of numerical correctness.

## Step 6 — Benchmark

For performance-sensitive code, collect baseline and modified measurements.

Do not claim an improvement without benchmark evidence.

## Step 7 — Document

Update:

- Compatibility manifest.
- Architecture decision records when applicable.
- Relevant API documentation.
- Test coverage.
- Known limitations.

## Step 8 — Report

After each task, provide:

1. Implemented functionality.
2. Files changed.
3. Tests executed.
4. Test results.
5. Unresolved issues.
6. Numerical or compatibility limitations.
7. Recommended next task.

Never claim to have run tests, inspected files, or measured performance unless those actions actually occurred.

---

# 25. Mandatory Agent Rules

Claude must follow these rules throughout development.

### Rule 1: No fake implementations

Do not return hardcoded values, placeholder optimization solutions, or fabricated success states as if they were working numerical algorithms.

Stubs are permitted only when explicitly labeled, isolated, and excluded from supported functionality.

### Rule 2: No silent fallbacks

Never call an external solver without an explicit selection and clear disclosure.

The production Rust backend must not depend on any external solver binary.

### Rule 3: No unsupported success claims

Do not mark an operating mode or feature as supported until its acceptance tests pass.

### Rule 4: Validate mathematics

Check derivative formulas, discretization equations, pivoting algorithms, KKT systems, and convergence criteria against independent references.

### Rule 5: Preserve existing behavior

Do not break GEKKO's default execution path.

Keep compatibility changes small and well isolated.

### Rule 6: Avoid needless rewrites

Improve existing modules when appropriate instead of rewriting working implementations without a justified reason.

### Rule 7: Maintain numerical diagnostics

Every solver must expose enough information to determine whether its answer is credible.

### Rule 8: Use explicit assumptions

When external documentation is incomplete, record the assumption and create a validation test.

### Rule 9: Keep the core independent

Python-specific types and GEKKO internal data structures must not leak into the numerical core.

### Rule 10: Complete tasks before expanding scope

Do not jump ahead to GPU acceleration, MINLP, symbolic code generation, or advanced parallel algorithms while foundational correctness is unresolved.

---

# 26. First Task for Claude

Begin with Phase 0, followed by the smallest useful vertical slice of Phase 1.

The immediate objective is **not** to implement an NLP solver.

The immediate objective is to build a system that accepts an existing GEKKO Python model, extracts its contents in-process, constructs a validated Rust model representation, and evaluates simple mathematical expressions.

Proceed in this exact order:

1. Inspect the pinned GEKKO source and document its model representation and extension dispatch.
2. Create the Cargo workspace and Python extension package.
3. Define stable Rust model, variable, parameter, equation, and expression identifiers.
4. Implement a minimal GEKKO Python adapter.
5. Implement a safe expression parser for arithmetic, powers, parentheses, and basic smooth functions.
6. Implement expression evaluation in Rust.
7. Implement basic equation residual evaluation.
8. Return diagnostics and evaluated residuals to Python.
9. Create tests for at least ten small GEKKO models.
10. Prove the entire evaluation path runs in-process without spawning external solver binaries or opening network connections.
11. Document limitations.
12. Produce a written Phase 1 completion report.

**First mandatory end-to-end acceptance test:**

```python
from gekko import GEKKO
from gekko_rust import compile_model

m = GEKKO(remote=False)

x = m.Var(value=2.0)
y = m.Var(value=3.0)

m.Equation(x**2 + y == 7)

compiled = compile_model(m)

residuals = compiled.evaluate_constraints()

assert abs(residuals[0]) < 1e-10
```

This is a proposed API and must be implemented as part of the project.

The test must compile and evaluate the actual GEKKO model through Rust, not reproduce the expression manually.

Once this test passes, expand the compiler's mathematical and semantic coverage before beginning the nonlinear solver.

---

# 27. Final Engineering Objective

The end state is an independent Rust numerical computing platform with GEKKO as its first frontend.

Its architecture should ultimately permit:

- A GEKKO-compatible Python backend.
- A standalone Rust nonlinear optimizer.
- A Rust DAE simulation library.
- A Rust parameter-estimation engine.
- A modern nonlinear MPC solver.
- Future Python and Rust optimal-control APIs.
- Future code generation and embedded deployment.

The immediate product objective, however, is narrower:

**Produce a correct, robust, open-source Rust backend for GEKKO's continuous optimization, simulation, estimation, and MPC workflows, running natively in-process in Rust.**

Prioritize compatibility, numerical correctness, testability, and reusable compiled models. Optimize performance once a validated implementation exists.

**Begin by auditing the reference GEKKO source and completing Phase 0. Do not begin implementing the full solver stack until the integration contracts and initial test harness are established.**
