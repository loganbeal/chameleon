# ADR-0018: Direct AST operation list from GEKKO instead of string parsing in Rust

- **Status:** Accepted
- **Date:** 2026-12-22
- **Supersedes:** [ADR-0003](0003-parse-gekko-expression-strings.md), [ADR-0013](0013-expression-grammar-is-foundational.md)
- **Spec refs:** §4.2, §4.3, §5.1, §5.5

## Context
Original GEKKO built expression strings (`GK_Operators.__add__` etc. concatenating `'(' + str(self) + '+' + str(other) + ')'`) solely because APMonitor consumes `.apm` text files. Under ADR-0003 and ADR-0013, `gekko-rs-gekko` maintained a Rust lexer, shunting-yard parser, property tests, and cargo-fuzz target just to re-parse those generated strings back into an AST.

This added unnecessary work on both sides:
- Python eagerly allocated and concatenated O(n²) expression strings (and blew up exponentially on shared subexpressions).
- Rust carried ~800 lines of lexing, parsing, and fuzzing infrastructure (`lexer.rs`, `parser.rs`, `parser_properties.rs`, `fuzz/`) only to recover the tree Python already had during operator overloading.

## Decision
1. **Build AST nodes directly in `python/gekko`.**
   - `GK_Operators` operator overloads, `GK_Derivative` (`x.dt()`), `GEKKO` math methods (`sin`, `exp`, `acosh`, `sigmoid`, …), `EquationObj`, `ObjectiveObj`, and `Intermediate` store lightweight AST nodes instead of eagerly building strings.
   - `GK_Operators.to_ops()` and `to_equation_ops()` iteratively flatten any expression or equation into a topologically ordered list of operations (children strictly precede parents), deduplicating shared Python subexpression objects (DAG sharing) without recursion.
   - String formatting (`_render_str()`) and length estimation (`_ast_str_len()`) are lazy and iterative, so `str(expr)` and `_build_model()` for APMonitor remain compatible without ever running on the Rust path.
2. **Transfer flat AST operation lists over PyO3 into Rust.**
   - `RawModel` (`raw-gekko/0`) represents expressions as `RawExpr { ops: Vec<RawOp>, root: usize }`, equations as `RawEquation { ops, lhs, rel, rhs }`, and objectives as `RawObjective { sense, ops, root }`.
   - `RawOp` is a closed enum: `Num(f64)`, `Name(String)`, `Deriv(String)`, `Neg(usize)`, `Binary(BinaryOp, usize, usize)`, `Call(String, usize)`, and `Rel(Rel, usize, usize)`.
   - `gekko-rs-gekko::lower` validates topological order and bounds iteratively and resolves `RawOp` slices directly into `gekko_rs_core::ModelBuilder` (`resolve_ops`).
3. **Drop the Rust lexer, parser, and fuzzer.**
   - `crates/gekko-rs-gekko/src/lexer.rs`, `crates/gekko-rs-gekko/src/parser.rs`, `crates/gekko-rs-gekko/tests/parser_properties.rs`, `fuzz/`, and `_native.canonical_expression` are removed.
4. **Keep a Python-only compatibility shim for legacy strings and frozen fixtures.**
   - `python/gekko_rust/_expr_compat.py` is lazily imported only when a caller passes a raw string equation/objective, uses unpatched upstream `gekko==1.3.3`, or loads frozen legacy JSON fixtures (`tests/corpus/`, `tests/fixtures/reference/`). It converts legacy strings to the same AST dict format so Rust remains 100% AST-only.

## Consequences
- **Simpler Rust frontend:** `gekko-rs-gekko` consists only of `raw`, `lower`, and `python` (no lexer, no parser, no `proptest` dev-dependency, no `fuzz/` workspace exclusion).
- **Zero string formatting or parsing on the normal path:** building and solving models through `python/gekko` never calls `_render_str()` or `_expr_compat`.
- **DAG sharing and deep expressions:** shared subexpressions in Python are serialized once; iterative flattening and lowering handle 50,000-node chains without stack overflow or recursion limits.
- **Frozen fixtures remain intact:** `tests/fixtures/reference/` SHA-256 hashes are unchanged because legacy string fixtures are normalized on the Python side before calling `_native.compile_raw`.
