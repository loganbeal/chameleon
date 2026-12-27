# ADR-0005: Direct `gekko_rust.solve` dispatch in `python/gekko/gekko.py`

- **Status:** Accepted
- **Date:** 2026-11-22 (updated for standalone Rust-native backend)
- **Spec refs:** §1.1, §4.2, §20.3, Rule 2, Rule 5
- **Related:** ADR-0012 (generic upstream external-backend hook)

## Context
The standalone Rust-native GEKKO package ships its own `python/gekko/` frontend directly alongside
`gekko_rust`, so `GEKKO.solve()` can invoke the Rust solver directly without applying an external
patch file, spawning an external solver binary, or contacting any remote server.

## Decision
1. Ship `gekko_rust.solve(m)` and `gekko_rust.compile_model(m)` as the native Rust entry points.
2. Dispatch directly in `python/gekko/gekko.py`:
   - `GEKKO.solve(disp=True, debug=1, ...)` routes directly to `gekko_rust.solve(self, disp=disp, debug=debug)`
     with no external patch and no fallback to any external solver executable or remote server.
   - If `gekko_rust` is unavailable, raise `ImportError` with installation instructions rather than
     falling back.
3. Do not use `solve_with_converter`/`GKConverter.store`, which assume scalar results.
4. Keep `gekko_rust.install_extension()` / `uninstall_extension()` only as optional compatibility
   helpers if needed for external GEKKO instances; the bundled `python/gekko/gekko.py` requires no
   monkey-patching or external patch file.
5. Reject `remote=True` models rather than attempting network communication; all solving is
   performed in-process in Rust.

## Consequences
- Every `m.solve()` call executes in-process through `gekko_rust.solve`, with zero subprocesses,
  zero network sockets, and zero temporary model files written for solver invocation.
- No separate `.patch` distribution or manual patching step is required.

## Validation
- Direct dispatch tests in `tests/python/test_solve.py`: `m.solve()` invokes `gekko_rust.solve`,
  honours `disp` and `debug`, spawns no subprocesses, opens no network sockets, and writes no
  external solver input files.
- Missing `gekko_rust` raises `ImportError` with no fallback.

## Implementation notes
- `python/gekko/gekko.py` dispatches `solve()` directly to `gekko_rust.solve`, forwarding `disp`
  and `debug`.
- A numeric `m.options.SOLVER` is handled by the Rust backend's solver options (manifest
  `opt.solver`).
- Tests: `tests/python/test_solve.py` covers direct dispatch, `disp`/`debug` handling, and error
  reporting.
