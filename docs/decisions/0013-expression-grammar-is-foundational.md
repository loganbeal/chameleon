# ADR-0013: Treat the GEKKO expression grammar as a foundational, tested artifact

- **Status:** Superseded by [ADR-0018](0018-direct-ast-from-gekko.md)
- **Date:** 2026-11-22
- **Extends:** ADR-0003
- **Spec refs:** §5.5, §15.1 A

## Context
Every model passes through the parser. A gap in the grammar shows up as rejected or, worse,
misread models across the whole product.

## Decision
- Write `docs/architecture/expression-grammar.md` in Phase 0: an EBNF covering **everything GEKKO
  1.3.3 can emit** (all operators and reflected forms, all `GEKKO` math methods, sign runs, number
  formats from Python and NumPy scalars including `nan`/`inf`, `$name`, objective prefixes,
  connection and object strings), each production linked to the code in GEKKO that emits it.
- Tests, all in Phase 1:
  1. **Corpus round-trip:** every expression string from the corpus scan (P0-16) parses; the
     parsed tree, evaluated at random points, matches an independent NumPy evaluation of the same
     GEKKO model.
  2. **Pretty-print round-trip:** `parse(print(parse(s))) == parse(s)` structurally.
  3. **Generator-based property tests:** random Python expressions over GEKKO variables are built
     through real GEKKO operators, then parsed and evaluated against Python's own evaluation of the
     same expression on floats (seeded, `proptest`/`hypothesis`).
  4. **Fuzzing:** `cargo fuzz` on lexer and parser; must never panic, only return errors.
- Grammar changes require updating the EBNF document and contract tests C-01/C-02 together.
