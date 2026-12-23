# Architecture Overview

**Status:** Draft for Phase 0 · **Spec refs:** §2, §3, §4, §5, §14 of [SPEC.md](../SPEC.md)
**Grounded in:** [GEKKO 1.3.3 integration contracts](../compatibility/gekko-1.3.3-integration-contracts.md)

---

## 1. One-paragraph summary

AST-enabled GEKKO (`python/gekko`) builds expression trees directly during Python operator
overloading rather than concatenating strings (ADR-0018). A thin Python adapter extracts the
`GEKKO` instance's in-memory state (entities, flat AST operation lists, values, options,
connections, objects) and hands it to Rust natively through PyO3. The GEKKO frontend crate
lowers those AST operation lists and GEKKO semantics (variable classes, connections, options,
IMODE) into a GEKKO-independent mathematical IR. The compiler turns the IR into a reusable
evaluation and derivative plan. The numerical layers (linear algebra, NLP, transcription,
integrators, control/estimation) only ever see the IR and compiled plans. Results flow back into
GEKKO's public result fields. APMonitor is never involved.

## 2. Layers and dependency direction

Arrows point from a crate to what it depends on. Nothing below the dashed line knows that
GEKKO or Python exist (spec Rule 9).

```text
 Python user code ──► gekko (patched dispatch / backend hook, ADR-0005, ADR-0012) ──► gekko_rust (Python pkg)
                                                               │  model_adapter.py  (reads GEKKO 1.3.3 internals)
                                                               │  result_adapter.py (writes GEKKO result fields)
                                                               ▼
                                         gekko-rs-gekko  [feature "python": PyO3 cdylib gekko_rust._native]
                                           frontend: direct AST lowering + GEKKO semantics (pure Rust)
 ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─│─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        examples/rust (ADR-0014) ──────────────────────────────┤
                                                               ▼
                         gekko-rs-solvers (Newton, IPM; later transcription, integrators, MPC/MHE, runtime)
                              │                    │                     │
                              ▼                    ▼                     ▼
                     gekko-rs-autodiff ──► gekko-rs-core        gekko-rs-linalg
                                    (ids, arena IR, schema, compiler passes, evaluation tape)
```

| Spec layer (§2.1) | Lives in |
|---|---|
| 1. GEKKO model extraction | `python/gekko_rust/model_adapter.py` (+ PyO3 conversion in `gekko-rs-gekko`) |
| 2. Frontend compatibility and semantic interpretation | `gekko-rs-gekko` |
| 3. Mathematical model representation | `gekko-rs-core` |
| 4. Expression compilation and automatic differentiation | `gekko-rs-core` (compiler), `gekko-rs-autodiff` |
| 5. DAE discretization and optimal-control transcription | `gekko-rs-solvers` (modules, Phase 5) |
| 6. Nonlinear algorithms | `gekko-rs-solvers` (Phase 3) |
| 7. Linear algebra and numerical kernels | `gekko-rs-linalg` (Phase 3) |
| 8. Results and Python interoperability | `gekko-rs-gekko` + `python/gekko_rust/result_adapter.py` |

## 3. Crate plan (ADR-0010, supersedes ADR-0004)

Five crates exist from Phase 0, so dependency rules are compiler-enforced from day one. Crates
for later phases may be empty-but-real until their phase.

| Crate | Spec crates absorbed | Depends on | GEKKO/Python aware? |
|---|---|---|---|
| `gekko-rs-core` | `model-ir`, `expression`, `compiler` | — | no |
| `gekko-rs-autodiff` | `autodiff` | core | no |
| `gekko-rs-linalg` | `sparse`, `dense`, `linear-solver` | — | no |
| `gekko-rs-solvers` | `nonlinear`; later `transcription`, `integrators`, `optimal-control`, `estimation`, `runtime` as modules | core, autodiff, linalg | no |
| `gekko-rs-gekko` | `gekko-frontend`, `compatibility`, `python-bindings` | core, autodiff, solvers | yes (`pyo3` behind the `python` feature) |

Rules: nothing depends on `gekko-rs-gekko`; the four numerical crates never mention GEKKO,
APMonitor or Python; `pyo3` appears only in `gekko-rs-gekko` (CI: `cargo tree -i pyo3`,
`cargo deny` bans). Likely first splits: `dynamics` and `runtime` out of `solvers` in
Phases 5 to 6.

## 4. Data flow

```text
GEKKO instance (python/gekko builds AST nodes directly; no eager string formatting)
  │  model_adapter.extract(m) → RawModel dict (entities, flat AST op lists, values, options)
  │     - reads _constants, _parameters, _variables, _intermediates/_inter_equations,
  │       _equations, _objectives, _connections, _objects, time, options, entity options
  │     - calls .to_ops() / .to_equation_ops() directly (legacy string fallback in _expr_compat.py)
  │     - never calls _build_model/_write_csv/solve
  ▼
PyO3 extraction → raw::RawModel (Rust structs with Vec<RawOp> arenas; no JSON, no string parsing)
  ▼
lower::lower(raw) → ir::Model
  │  1. validate AST topology and resolve RawOp slices directly into ModelBuilder
  │  2. resolve names → VariableId / ParameterId / ConstantId / IntermediateId
  │  3. classify entities (Var/SV/CV/Param/FV/MV/Const) and value shapes
  │  4. normalize relations to l ≤ c(x,p) ≤ u (ADR-0008)
  │  5. reject anything unsupported with a structured error (manifest-driven)
  ▼
CompiledModel::new(model) → topologically ordered tape, constant-folded, CSE'd
  ▼
DiffModel / Solvers → results written back to GEKKO
```

## 5. Direct AST interchange (ADR-0018, supersedes ADR-0003 / ADR-0013)

`python/gekko` constructs lightweight AST nodes in `GK_Operators`, `GK_Derivative`,
`EquationObj`, `ObjectiveObj`, `Intermediate`, and `GEKKO`'s math methods. On extraction,
expressions are flattened iteratively into a topologically ordered `ops` list (children strictly
precede parents, shared Python subexpression objects deduplicated once):

```text
RawOp := ("num", f64)
       | ("name", str)
       | ("deriv", str)
       | ("neg", usize)
       | ("+" | "-" | "*" | "/" | "^", usize, usize)
       | ("call", func, usize)
       | ("rel", rel, usize, usize)      # invalid inside an expression; rejected in lowering

RawExpr      := { ops: [RawOp], root: usize }
RawEquation  := { ops: [RawOp], lhs: usize, rel: "=" | "<" | "<=" | ">" | ">=" | None, rhs: usize }
RawObjective := { sense: "minimize" | "maximize", ops: [RawOp], root: usize }
```

The Rust frontend has no string lexer or parser: `lower.rs` checks bounds and topological order
iteratively and resolves `RawOp` slices straight into `gekko_rs_core::ModelBuilder`. Unknown
functions return `UnsupportedFeature` (`fn.unknown`), missing or nested relations return
`ParseError`, and malformed index graphs return `InvalidModel`. When a user passes a raw string
expression (or runs against unpatched upstream GEKKO 1.3.3 or frozen JSON fixtures),
`python/gekko_rust/_expr_compat.py` converts that string to the same AST dict on the Python side.

## 6. IR shape (summary — full draft in [model-schema.md](model-schema.md))

- Dense, typed IDs (`VariableId(u32)`, `ParameterId(u32)`, `ConstantId`, `IntermediateId`,
  `EquationId`, `ObjectiveId`, `ExprId`) assigned at lowering; GEKKO names are kept as metadata.
- `ExprArena`: `Vec<Node>` with `ExprId` indices, hash-consed for structural sharing (CSE at
  construction). Nodes: `Const`, `Var`, `Param`, `Unary(op, a)`, `Binary(op, a, b)`,
  `Call(func, a)`, `Deriv(VariableId)`. Intermediates are arena sub-graphs referenced by ID.
- `Constraint { expr: ExprId, lower: f64, upper: f64, origin: Origin }`.
- `Objective { expr: ExprId, sense: Min|Max, origin }` — summed; `Max` negated at compile time.

## 7. Runtime lifecycle (target, Phase 6; spec §14)

```text
compile (structural) → Session::new (numerical init, workspace alloc)
  → set_* (typed handles, no string lookup) → solve → results → warm-start update
  → (structural change? → recompile)
```

A `gekko_rust` session is attached to the GEKKO instance (contracts §10: entities are unhashable,
so the Python side stores a handle attribute on the model, e.g. `m._rust_session`). GEKKO's
`value.change` flags decide which values override session state on repeated solves.

## 8. Errors (spec §18)

`gekko-rs-core` defines a shared `Diagnostic { category, message, entity: Option<EntityRef>,
span: Option<Span>, details, remediation }`. Invalid inputs are `Err(ModelError)`; solver outcomes
are a `Termination` enum inside a successful `SolveReport` (Optimal, Acceptable, IterationLimit,
TimeLimit, NumericalFailure, LocallyInfeasible, Interrupted). The Python layer maps:
`ModelError → gekko_rust.ModelError` (subclasses `ParseError`, `UnsupportedFeatureError`, …),
`InternalError`/caught panic → `gekko_rust.InternalError`, and a non-success `Termination` →
GEKKO status fields set to failure **and** an exception, matching GEKKO's raise-on-error behavior.

## 9. What is deliberately not decided yet

- Robust-track linear solver backend (ADR-0007: interim dense solvers in Phase 3, robust backend
  chosen with evidence in Phase 4).
- Object data acquisition for `pwl`/`cspline`/etc. (ADR-0009, to be settled in Phase 0).
- Collocation scheme details and the exact meaning of `NODES` (Phase 5 spec).
- MV/CV option → objective/constraint mapping (drafted early in
  `docs/numerical/mpc-option-semantics.md`, roadmap P1-18/P2-S; validated in Phase 6).
