# CLAUDE.md — GEKKO-RS agent guide

This file is loaded automatically by Claude Code. It condenses the binding rules from
[docs/SPEC.md](docs/SPEC.md) §24–§26. If anything here conflicts with SPEC.md or an Accepted ADR,
SPEC.md/ADR wins and this file must be fixed.

## What this project is

A Rust-native numerical backend for Python GEKKO (pinned reference: **gekko 1.3.3**) that never
runs APMonitor or talks to an APMonitor server. AST-enabled `python/gekko` + Python adapter →
Rust frontend (direct AST lowering + GEKKO semantics, ADR-0018) → GEKKO-independent IR →
compiler → numerical crates → results back to GEKKO.

**Current phase:** Phase 9 next. Done: steady-state models (IMODE 1/3), dynamic simulation
(IMODE 4, Gauss–Lobatto collocation, [collocation.md](docs/numerical/collocation.md)), IMODE 6
dynamic optimization ([mpc-option-semantics.md](docs/numerical/mpc-option-semantics.md) part 3),
estimation and cycling (IMODE 2, IMODE 5/MHE, COLDSTART, repeated solves; contracts A-23 to A-28,
A-34, [estimation.md](docs/numerical/estimation.md)) and the sequential modes by shooting
(IMODE 7 integrated, IMODE 8/9 single or multiple shooting with Radau IIA, RK45 or GEKKO's
collocation steps; A-35, A-36, [shooting.md](docs/numerical/shooting.md)) through `m.solve()` with
`SOLVER_EXTENSION="RUST"`, using the filter line-search IPM with feasibility restoration, soft
restoration and objective scaling ([filter-line-search.md](docs/numerical/filter-line-search.md))
and a dense or in-house sparse LDLᵀ (ADR-0007); the Phase 3 interim IPM is an oracle only
(`algorithm="interim"`). Drop-in rate 197/210 KKT-verified, 270/291 over every IMODE
([drop-in.md](docs/compatibility/drop-in.md)). Against frozen APMonitor references
([reference-agreement.md](docs/compatibility/reference-agreement.md)): 199/212 steady-state,
22/22 IMODE 4 and 35/37 IMODE 6 models are as good or better (owner's rule: a better answer than
APMonitor's is fine, only a worse one is a failure); recorded cycles agree call by call on most
calls ([phase-7 report](docs/development/reports/phase-7.md)).
Phase 9 under way: vsum, max2/min2/abs2 (A-37), arx/delay (A-38), integer variables by branch
and bound in IMODE 1–7 (ADR-0017, A-39), bspline data=True (A-40), axb/qobj (A-41),
EV_WGT_SLOPE/CV_WGT_SLOPE (A-42), MV and SV in IMODE 1/3 (A-43) and SENSITIVITY in IMODE 1/3
(A-44), CVs in IMODE 1/3 and APMonitor's default set points (A-45) done; open: chemical
library, hw_HIV call 2 (solver scaling), P4-C, P5-M. See roadmap §0.
Keep build output small (CONTRIBUTING.md "Keeping the project folder small").

## Read before working

| When | Read |
|---|---|
| Always | [docs/development/roadmap.md](docs/development/roadmap.md) — current phase and task IDs |
| Touching the Python adapter, results, or dispatch | [docs/compatibility/gekko-1.3.3-integration-contracts.md](docs/compatibility/gekko-1.3.3-integration-contracts.md) |
| Touching crate layout, IR, parser, errors | [docs/architecture/overview.md](docs/architecture/overview.md), [model-schema.md](docs/architecture/model-schema.md) |
| Any architectural choice | [docs/decisions/README.md](docs/decisions/README.md) (ADR index) |
| Claiming or changing feature support | [docs/compatibility/manifest.toml](docs/compatibility/manifest.toml) |

## Workflow for every task (SPEC §24)

1. **Inspect** — read the relevant source, specs, tests. Understand the contract before editing.
2. **Specify** — write requirements, I/O contract, error cases, tolerances, invariants, acceptance
   tests (in the PR description or `docs/numerical/<topic>.md` for numerical work).
3. **Implement** — minimal, straightforward; no new dependencies or abstractions without need.
4. **Test** —
   ```bash
   cargo fmt --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   maturin develop && pytest -q          # Python integration tests
   ```
   Add a regression test for every defect found.
5. **Validate independently** — analytical solutions, finite differences, trusted references,
   GEKKO reference behavior. A self-authored unit test alone is not evidence of correctness.
6. **Benchmark** — performance-sensitive changes need before/after numbers.
7. **Document** — manifest, ADRs, API docs, known limitations.
8. **Report** — implemented functionality · files changed · tests executed · results · unresolved
   issues · numerical/compatibility limitations · recommended next task.

**Never claim to have run tests, inspected files, or measured performance unless you actually did.**
Paste real command output into reports.

## Mandatory rules (SPEC §25) — non-negotiable

1. **No fake implementations.** No hardcoded results, placeholder solutions, or fabricated success
   statuses. Stubs only if labeled, isolated, and excluded from supported functionality.
2. **No silent fallbacks.** Never call APMonitor or another solver without explicit selection and
   disclosure. The Rust path must not depend on APMonitor.
3. **No unsupported success claims.** A feature/mode is `supported` in the manifest only after its
   acceptance tests pass.
4. **Validate mathematics** (derivatives, discretizations, pivoting, KKT, convergence) against
   independent references.
5. **Preserve GEKKO's default path.** Patches are small and isolated; default behavior unchanged.
6. **No needless rewrites** of working modules.
7. **Expose numerical diagnostics** so every answer's credibility can be judged.
8. **Explicit assumptions.** When docs are incomplete, record the assumption (contracts doc §13
   table, ID `A-n`) **and** create a validation test.
9. **Keep the core independent.** No Python types or GEKKO structures in numerical crates; `pyo3`
   only in `gekko-rs-gekko` (behind its `python` feature).
10. **Finish before expanding scope.** No GPU, MINLP, codegen, or advanced parallelism while
    foundations are unresolved.

## Hard technical constraints

- Never generate `.apm`, `.csv` (model data), `.info`, `measurements.dbs`, or `*.opt` files on the
  Rust path; never call `GEKKO._build_model`, `_write_csv`, `_generate_dbs_file`,
  `_write_solver_options`, `_write_info`, `load_results`, `load_JSON`, or `solve()` internals.
- No `eval`/`exec`, no shell execution, no dynamic function lookup in parsing.
- No HSL, no APMonitor code, no copying from incompatibly licensed sources. Record provenance for
  algorithms (paper/book citation in module docs).
- Unsupported features raise **before** solving with an error naming the entity/object.
- Never relax integer variables; never leave GEKKO's default success statuses in place on failure.
- No panics across FFI: catch at the PyO3 boundary and convert to `gekko_rust.InternalError`.
- `unsafe` only with a measured justification and a `// SAFETY:` comment stating invariants.
- Every Rust-path Python test uses the `no_apmonitor` fixture (contracts §11.6).
- Deterministic seeds for any randomized test; tolerance-based float comparisons with stated
  error definitions and scaling.

## Repository conventions

- Layout follows SPEC §3 with crates consolidated per ADR-0010:
  `crates/gekko-rs-{core,autodiff,linalg,solvers,gekko}`, Python package in `python/gekko_rust/`.
- Keep `examples/rust/` (ADR-0014) building with no Python: if a feature is reachable only through
  the GEKKO frontend, fix the core.
- AST schema changes: update `docs/architecture/model-schema.md`, `python/gekko/gk_operators.py`,
  and `crates/gekko-rs-gekko/src/{raw,lower,python}.rs` together (ADR-0018).
- CI never runs APMonitor; compare against frozen fixtures in `tests/fixtures/reference/` (ADR-0011).
  Regenerating fixtures is a deliberate, reviewed change.
- Report the drop-in rate (roadmap §6) in every phase report once Phase 3 lands.
- Rust: stable toolchain pinned in `rust-toolchain.toml`; edition 2021; `#![deny(missing_docs)]`
  on library crates once APIs stabilize.
- Python: ≥3.9, `ruff` for lint/format, `pytest`.
- Licenses: new code is `MIT OR Apache-2.0`.
- Commits: small, reviewable, one logical change. Do not commit or push unless asked.
- New GEKKO version support: follow ADR-0002 (probe, contracts delta, contract tests).

## Reference / development-only tooling

- `tools/audit/gekko_1_3_3_probe.py` — prints GEKKO's in-memory model for small examples without
  solving; intercepts any subprocess launch. Run with `python -I` in an isolated venv.
- Differential testing against GEKKO/APMonitor runs only in a separately labeled reference
  environment and is never a production dependency (SPEC §1.2, §15.2).
