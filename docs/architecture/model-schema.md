# Model Interchange Schema — v0 draft

**Status:** Draft (Phase 0 task 6) · **Spec refs:** §4.3, §5 · **Decision:** ADR-0006

There are two related representations:

1. **`RawModel` (frontend input)** — a faithful, GEKKO-shaped capture of what the Python adapter
   read: names, flat AST operation lists, values, options (ADR-0006, ADR-0018). Versioned as
   `raw-gekko/0`. Serializable (serde) for fixtures and bug reports; transferred natively via
   PyO3 in production (no JSON in the hot path, no string parsing in Rust).
2. **`ir::Model` (mathematical IR)** — GEKKO-independent. Versioned as `ir/0`. Serializable for
   golden tests and diagnostics.

Both carry `schema_version` and are rejected on mismatch with a clear error.

---

## 1. `RawModel` (`raw-gekko/0`)

```text
RawModel
├── schema_version: "raw-gekko/0"
├── source: { gekko_version: "1.3.3", adapter_version, model_name }
├── constants:     [ RawConst { name, value: f64, expr?: RawExpr } ]   # expr: symbolic value (A-17), value = NaN
├── parameters:    [ RawEntity ]          # Param / FV / MV, declaration order
├── variables:     [ RawEntity ]          # Var / SV / CV, declaration order
├── intermediates: [ RawIntermediate { name, expr: RawExpr } ]
├── equations:     [ RawEquation ]        # { ops, lhs, rel, rhs } (direct AST, ADR-0018)
├── objectives:    [ RawObjective ]       # { sense, ops, root } (direct AST, ADR-0018)
├── connections:   [ String ]             # verbatim
├── objects:       [ String ]             # verbatim "name = type(args)"
├── time:          Option<Vec<f64>>
├── raw_apm:       [ String ]             # m._raw — always rejected by the frontend
├── compounds:     [ String ]             # always rejected
├── global_options:{ NAME: OptionValue }  # inputs + inouts only
└── solver_options:[ String ]

RawOp (topologically ordered; child indices < current index)
├── Num(f64)                              # Python wire tuple: ("num", float)
├── Name(String)                          # ("name", str)
├── Deriv(String)                         # ("deriv", str)
├── Neg(usize)                            # ("neg", int)
├── Binary(BinaryOp, usize, usize)        # ("+" | "-" | "*" | "/" | "^", int, int)
├── Call(String, usize)                   # ("call", str, int)
└── Rel(Rel, usize, usize)                # ("rel", "="|"<"|"<="|">"|">=", int, int) — rejected in expressions

RawExpr      = { ops: [RawOp], root: usize }
RawEquation  = { ops: [RawOp], lhs: usize, rel: Option<Rel>, rhs: usize }
RawObjective = { sense: Minimize | Maximize, ops: [RawOp], root: usize }

RawEntity
├── name: String
├── class: Param | FV | MV | Var | SV | CV
├── integer: bool                         # from .integer; cross-checked with "int_" prefix
├── value: RawValue                       # Scalar(f64) | Array(Vec<f64>) | Symbolic(RawExpr)
├── change: Unchanged | All | Indices(Vec<usize>)   # GK_Value.change
├── lower: Option<f64>, upper: Option<f64>
└── options: { NAME: OptionValue }        # type's input/inout options that are not None

OptionValue = Int(i64) | Float(f64) | Str(String) | Bool(bool) | Array(Vec<f64>)
```

The adapter does **no interpretation** beyond type conversion; all semantics live in Rust so
they are testable without Python.

## 2. `ir::Model` (`ir/0`)

```text
Model
├── schema_version: "ir/0"
├── mode: Mode { kind: SteadySim|SteadyEst|SteadyOpt|DynSim|Mhe|Mpc|SeqSim|SeqEst|SeqCtl,
│                imode: u8 }                  # keep the GEKKO number for provenance
├── time_grid: Option<TimeGrid { points: Vec<f64>, nodes: u8 }>
├── variables:  IdVec<VariableId, Variable>
├── parameters: IdVec<ParameterId, Parameter>
├── constants:  IdVec<ConstantId, f64>
├── intermediates: IdVec<IntermediateId, Intermediate { expr: ExprId }>
├── exprs: ExprArena
├── constraints: IdVec<EquationId, Constraint { expr, lower, upper, origin }>
├── objectives:  IdVec<ObjectiveId, Objective { expr, sense, origin }>
├── initial_conditions: [ InitialCondition { var, kind: Fixed(f64)|Free } ]
├── fixings:     [ Fixing { target: EntityRef, position: Position, value: Option<f64> } ]
├── aliases:     [ (VariableId, VariableId) ]     # from var=var connections, resolved
├── options:     SolveOptions                      # typed: max_iter, rtol, otol, max_time, …
└── metadata:    { names: IdVec<…, String>, origins: … }

Variable
├── kind: Algebraic | Differential            # Differential iff $name appears
├── role: Free | Controlled(CvSpec) | State   # CV/SV details are Phase 6/7
├── bounds: (f64, f64)                        # ±inf when absent
├── initial: Values                           # Scalar | Trajectory(Vec<f64>)
└── integer: bool                             # must be false in supported scope

Parameter
├── role: Fixed | Decision(FvSpec|MvSpec)     # FV/MV with STATUS=1 become decisions
├── bounds: (f64, f64)
└── values: Values

Position = Index(usize) | End,  Node = Index(u8) | End
Origin   = { kind: Equation|Intermediate|Objective|Connection|Object, index: u32 }
```

**As implemented (Phase 5):** the dynamic model keeps no `time_grid`. Lowering builds the
GEKKO-independent model once (derivatives as `$x` expressions, trajectories as
`Values::Trajectory`), and `gekko_rs_core::transcribe::transcribe(model, time, nodes)` turns it
into a static `Model` with one copy of each variable, parameter and intermediate per collocation
node (names `x[k]`, `x[k.j]`, derivative copies `$x[k.j]`). The returned `Transcription` maps each
original entity to its copies at the grid points (docs/numerical/collocation.md).

### 2.1 Required distinctions (spec §4.3)

| Distinction | Represented by |
|---|---|
| Scalar vs time-varying values | `Values::Scalar` vs `Values::Trajectory` |
| Fixed parameter vs decision variable | `Parameter.role` (`Fixed` vs `Decision`) |
| Decision variable | `Variable` (always decided by the solver unless fixed) |
| Initial condition | `initial_conditions` entries, separate from `initial` guesses |
| Initial guess / warm start | `Variable.initial` (and runtime session state later) |

### 2.2 Stable identifiers

IDs are dense indices assigned in GEKKO declaration order at lowering time. Within one
`ir::Model` they are stable and independent of Python object identity and of display names. A
structural change produces a new model; the runtime maps old→new IDs by GEKKO name to carry warm
starts across recompilation.

### 2.3 Constraint normalization (ADR-0008)

| GEKKO text | IR |
|---|---|
| `a = b` | `expr = a - b`, `lower = upper = 0` |
| `a <= b`, `a < b` | `expr = a - b`, `lower = -inf`, `upper = 0` |
| `a >= b`, `a > b` | `expr = a - b`, `lower = 0`, `upper = +inf` |

Residual for the Phase 1 API: `evaluate_constraints()` returns `a - b` for every constraint in
declaration order (equations only; intermediates are inlined, not constraints). This matches the
acceptance test: `(((v1)^(2))+v2)=7` at `v1=2, v2=3` gives `4 + 3 - 7 = 0`.

## 3. Versioning

- Additive, backward-compatible changes bump nothing but must keep old fixtures loading.
- Breaking changes bump the major (`ir/1`) and update all golden fixtures in one change.
- `tests/fixtures/raw/*.json` are captured `RawModel`s from the Phase 1 test models, so the
  frontend and compiler can be tested from Rust with no Python installed.
