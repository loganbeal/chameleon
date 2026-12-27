# Phase 0 completion report — repository and architecture

**Date:** 2026-11-22 · **Status:** substantially complete; P0-15 and P0-16 open (see below).

## Implemented

| Task | Result |
|---|---|
| P0-1 | `gekko==1.3.3` pinned in `pyproject.toml` |
| P0-2, P0-3 | GEKKO 1.3.3 audit → contracts doc; probe in `tools/audit/` |
| P0-4 | Manifest statuses set; Phase 1 scope `supported-limited` with test IDs |
| P0-5 | Cargo workspace, 5 crates (ADR-0010); `pyo3` only in `gekko-rs-gekko` behind `python` |
| P0-6 | `raw-gekko/0` (`gekko-rs-gekko/src/raw.rs`) and `ir/0` (`gekko-rs-core/src/model.rs`) with serde |
| P0-7 | `pyproject.toml` (maturin, abi3-py39, module `gekko_rust._native`), `rust-toolchain.toml` (1.97.0) |
| P0-8 | `.github/workflows/ci.yml` (fmt, clippy, test, ruff, pytest on 3 OSes × py3.9/3.13, cargo-deny), `deny.toml` |
| P0-9 | `tests/python/test_manifest.py`: schema check + every claimed feature names an existing test |
| P0-10 | ADR-0000…0014 |
| P0-11 | `tests/python/test_gekko_1_3_3_contracts.py` (C-01…C-14) |
| P0-12 | In-process isolation fixture in `tests/python/conftest.py` (blocks subprocesses and sockets) |
| P0-13, P0-14 | `gekko_rust.inspect(m)` and `gekko_rust.check(m)` with a test per rejection category |
| P0-17 | `docs/architecture/expression-grammar.md` |

## Tests executed (real output, Linux x86-64, 2026-11-22)

```
$ cargo fmt --check && echo FMT_OK
FMT_OK
$ cargo clippy --workspace --all-targets -q -- -D warnings      (no output)
$ cargo tree -i pyo3 -p gekko-rs-core
error: package ID specification `pyo3` did not match any packages
$ cargo tree -i pyo3 -p gekko-rs-gekko --features python
pyo3 v0.23.5
└── gekko-rs-gekko v0.0.1
$ .venv/bin/python -m pytest tests/python -q
130 passed, 2 warnings in 1.41s
```

The two warnings were numpy `DeprecationWarning`s raised inside legacy GEKKO serialization
from early contract tests.

## Not done / unresolved

- **P0-15** object-data acquisition (ADR-0009 still Proposed).
- **P0-16** corpus scan; so the drop-in baseline and P0-17's "every corpus token shape" check are pending.
- **CI has never run on GitHub**; `cargo deny` not run locally; Windows and macOS builds unverified.
- `deny.toml` license allow-list may need adjusting on first real run.

## Recommended next task

P0-16 (corpus scan), which also unblocks P1-4a and re-prioritizes the manifest; then P0-15.
