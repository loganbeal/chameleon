# ADR-0010: Five-crate layout from Phase 0

- **Status:** Accepted
- **Date:** 2026-11-22
- **Supersedes:** ADR-0004
- **Spec refs:** §3, §2.1, Rule 9

## Context
ADR-0004 started with four crates and added numerical crates later. The project owner prefers
the main numerical boundaries to exist from day one, so that dependency rules are enforced by
the compiler before code accumulates in the wrong place, while still avoiding the spec's 16
micro-crates.

## Decision
Create these five crates in Phase 0 (empty-but-real crates are fine until their phase):

| Crate | Contains (spec crate names) | Depends on | GEKKO/Python aware? |
|---|---|---|---|
| `gekko-rs-core` | `model-ir`, `expression`, `compiler` (IDs, arena, IR, passes, evaluation tape) | — | no |
| `gekko-rs-autodiff` | `autodiff` (forward/reverse, sparsity, Hessians) | core | no |
| `gekko-rs-linalg` | `sparse`, `dense`, `linear-solver` | — | no |
| `gekko-rs-solvers` | `nonlinear`, later `transcription`, `integrators`, `optimal-control`, `estimation`, `runtime` as modules | core, autodiff, linalg | no |
| `gekko-rs-gekko` | `gekko-frontend`, `compatibility`, `python-bindings` | core, autodiff, solvers | yes |

`gekko-rs-gekko` holds the GEKKO text parser and semantic lowering as pure Rust, with PyO3 behind
a `python` cargo feature. Its frontend tests run with the feature off, so GEKKO semantics are
testable without Python. maturin builds it with `--features python` as `gekko_rust._native`.

Split rule (unchanged from ADR-0004): split a module out when it gains a second consumer, needs
different dependencies, or measurably slows incremental builds. Likely first splits:
`gekko-rs-dynamics` and `gekko-rs-runtime` out of `solvers` in Phases 5 to 6.

Hard rules: `pyo3` only in `gekko-rs-gekko` (behind `python`); nothing depends on
`gekko-rs-gekko`; the four numerical crates never mention GEKKO or Python.

## Validation
CI job: `cargo tree -i pyo3` lists only `gekko-rs-gekko`; `cargo deny` bans `pyo3` elsewhere;
`cargo test -p gekko-rs-gekko --no-default-features` passes.
