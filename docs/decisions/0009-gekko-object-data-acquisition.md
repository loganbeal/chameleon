# ADR-0009: How to obtain data for data-driven GEKKO objects

- **Status:** Accepted: option A (owner's decision, 2026-11-24); option B stays open for later
- **Date:** 2026-11-22 (proposed), 2026-11-24 (accepted)
- **Spec refs:** §4.2, §13.3

## Context
`pwl`, `cspline`, `bspline`, `arx`/`delay`, `axb`, `qobj`, `state_space` write their numeric data
to files in `m._path` at model-definition time; the in-memory model only holds `"name = type"`
and port connections (contracts §8). These are GEKKO-written object data files, not external
solver model files.

## Options
A. **Read the data files** GEKKO already wrote (`*.txt`, `*.csv`) with strict, versioned parsers.
   Simple, no GEKKO patching; couples us to file formats (covered by contract tests).
B. **Wrap the object builders** to capture arrays in memory before GEKKO writes files. No file
   I/O; only works for models built after the hook.
C. **Both:** prefer captured arrays, fall back to strict file parsing.

## Leaning and Phase 0 plan
C. Phase 0 task P0-15 settles it: write strict parsers for the file formats of `pwl`, `cspline`,
`state_space` and `arx` (the objects most used in the corpus scan, P0-16), prototype the builder
hook, and accept or revise this ADR. Doing this in Phase 0 keeps object data out of the critical
path later and validates that `RawModel` can carry object data. Until accepted, all data-driven objects are `unsupported` in the manifest and
raise `UnsupportedFeatureError` naming the object.

## Note on spec compliance
Reading these data files does not invoke an external solver and does not generate external model
files for execution, and the exact file list read by the Rust path is recorded explicitly for
auditing.

## Decision (2026-11-24)
Option A, chosen by the project owner during Phase 6. The adapter
(`python/gekko_rust/model_adapter.py`, `_object_files`) reads, as UTF-8 text, exactly the files
that GEKKO's own object methods listed in `m._extra_files`, by plain file name directly in
`m._path` (no path separators, no symlinks out of `m._path`, 64 MB in total), into the optional
raw field `object_files` (file name → text). The field is additive: `raw-gekko/0` captures without
it still load, and a lowering that needs a missing file names it. The adapter never writes to
`m._path`, never reads any other file there, and never generates external solver model files.

Parsers live in Rust and are strict (`lower.rs`, `StateSpace::read` for `state_space`: header
`<name>.txt` with `sparse|dense, continuous|discrete` and the numbers of inputs, states and
outputs; `<name>.a/.b/.c[/.d/.e].txt` as dense rows or 1-based `row col value` triples). Format
tests: `tests/python/test_dynamic.py::test_state_space_with_e_matrix` (sparse and dense) and the
`hw_flightcontrol.py` test. `pwl`, `cspline`, `bspline`, `arx`, `axb` and `qobj` stay
unsupported until each has a parser and tests.

Files read on the Rust path: `m._path/<name>` for each `<name>` in `m._extra_files`, nothing else.
