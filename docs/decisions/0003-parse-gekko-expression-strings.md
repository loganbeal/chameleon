# ADR-0003: Extract the in-memory model and parse GEKKO expression strings in Rust

- **Status:** Superseded by [ADR-0018](0018-direct-ast-from-gekko.md)
- **Date:** 2026-11-22
- **Spec refs:** §4.2, §4.3, §5.1, §5.5

## Context
GEKKO 1.3.3's operator overloading produces **strings**; no expression tree exists in memory
(contracts §2). The spec forbids generating external model/database text files for execution and
forbids `eval`.

## Decision
1. The Python adapter reads GEKKO's in-memory lists directly (never calls `_build_model`,
   `_write_csv`, or `solve`) and passes the expression strings to Rust unchanged.
2. `gekko-rs-frontend` parses them with a hand-written lexer + Pratt parser over a closed
   grammar (architecture overview §5). Unknown identifiers or functions are structured errors.
3. Unary signs are handled grammatically; GEKKO's textual `++/--/+-/-+` rewrite is **not** used.
4. Intermediates are lowered to shared sub-expressions (inlined DAG nodes), not to extra decision
   variables with equality constraints. Their values are computed post-solve for write-back.

## Consequences
- The parser is the single point that must track GEKKO's text format; it is covered by contract
  tests C-01/C-02 and by fuzzing (`cargo fuzz` target on the lexer/parser) in Phase 1.
- Intermediate inlining keeps the NLP smaller but makes very deep intermediate chains large in
  the DAG; hash-consing mitigates duplication.

## Alternatives considered
- **Monkey-patch `GK_Operators` to build a Python-side tree.** Avoids parsing, but alters GEKKO
  behavior for all users of the process, must patch every builder, and still cannot see strings
  created before patching. Rejected for now; may be revisited as an optional fast path.
- **Parse a generated external text model file.** Violates spec §4.2. Rejected.
- **Pyomo/AMPL converter approach (character scanner).** Not a real parser; known edge cases
  (number `e` handling, sign runs). Rejected.

## Validation
Phase 1 tests 3–5 (functions, sign torture, reflected operators); C-01/C-02; parser fuzz target
must not panic.
