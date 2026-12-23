# Architecture Decision Records

Format: lightweight [MADR](https://adr.github.io/madr/)-style. One decision per file, numbered,
never renumbered. Superseded ADRs stay and link to their replacement.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-pin-gekko-1.3.3.md) | Pin GEKKO 1.3.3 as the reference frontend | Accepted |
| [0003](0003-parse-gekko-expression-strings.md) | Extract the in-memory model and parse GEKKO expression strings in Rust | Superseded by 0018 |
| [0004](0004-initial-crate-consolidation.md) | Start with four crates | Superseded by 0010 |
| [0005](0005-solver-extension-dispatch-patch.md) | Integrate via a small `SOLVER_EXTENSION` dispatch patch | Proposed (item 4 amended by 0012) |
| [0006](0006-versioned-two-level-schema.md) | Two-level versioned schema (`raw-gekko`, `ir`) with native PyO3 transfer | Accepted |
| [0007](0007-initial-linear-solver-backend.md) | Interim solvers first, robust solvers second | Accepted (strategy); sparse backend chosen in Phase 5 |
| [0008](0008-bound-form-constraint-normalization.md) | Normalize constraints to `l ≤ c(x,p) ≤ u` | Accepted |
| [0009](0009-gekko-object-data-acquisition.md) | How to obtain data for data-driven GEKKO objects | Accepted (option A: read the files GEKKO lists in `m._extra_files`) |
| [0010](0010-five-crate-layout.md) | Five-crate layout from Phase 0 | Accepted |
| [0011](0011-frozen-reference-fixtures.md) | Freeze APMonitor reference results as fixtures | Accepted |
| [0012](0012-upstream-backend-hook.md) | Seek a generic external-backend hook upstream | Accepted (strategy) |
| [0013](0013-expression-grammar-is-foundational.md) | Expression grammar as a foundational, tested artifact | Superseded by 0018 |
| [0014](0014-standalone-rust-api-milestone.md) | Pure-Rust standalone modeling milestone | Accepted |
| [0015](0015-data-defined-functions.md) | Data-defined functions (spline tables) in the expression IR | Accepted |
| [0016](0016-sparse-threshold-pivoting.md) | Threshold-pivoting fallback for the sparse `LDLᵀ` | Accepted (default since 2026-12-08) |
| [0017](0017-integer-variables-by-branch-and-bound.md) | Integer variables by nonlinear branch and bound | Accepted (2026-12-11) |
| [0018](0018-direct-ast-from-gekko.md) | Direct AST operation list from GEKKO instead of string parsing in Rust | Accepted (2026-12-22) |

Template: copy `0000-template.md`.
