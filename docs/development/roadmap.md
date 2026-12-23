# Roadmap

**Spec refs:** §22 (phases), §23 (releases), §26 (first task)
Release numbers are feature goals, not schedule commitments (spec §23).

## 0. Where we are

| Item | State |
|---|---|
| Spec captured | ✅ [SPEC.md](../SPEC.md) |
| GEKKO 1.3.3 source audit (Phase 0 tasks 1–3) | ✅ first pass — [integration contracts](../compatibility/gekko-1.3.3-integration-contracts.md) |
| Architecture, crate boundaries, schema (tasks 4–6) | ✅ implemented — [overview](../architecture/overview.md), [schema](../architecture/model-schema.md), 5-crate workspace |
| Compatibility manifest (tasks 4, 9) | ✅ Phase 1–5 scope `supported-limited` with tests (steady-state solve from Phase 3, IMODE 4 from Phase 5); loader test passes |
| ADRs (task 10) | ✅ 0000–0018 — [decisions/](../decisions/) (0018 supersedes 0003 & 0013 with direct AST interchange) |
| Cargo/Python packaging, CI (tasks 7–8) | ✅ local; CI workflow written but **not yet run on GitHub**; Windows/macOS unverified |
| Phase 0 open items | 🟡 P0-15 (object data): ADR-0009 accepted (option A, read the files GEKKO lists in `m._extra_files`); `state_space`, `cspline`, `bspline` (knots form) and `pwl` (exact interpolant, no APMonitor objective terms) supported (A-29, A-30, A-32, ADR-0015, [object-data.md](../numerical/object-data.md)); `bspline` data=True (A-40) and `arx` (A-38) done in Phase 9. P0-16 done as a **static** scan — [corpus report](../compatibility/corpus-report.md) |
| Phase 1 (expression compiler) | ✅ vertical slice done — [phase-1 report](reports/phase-1.md); P1-4a done ([corpus run](../compatibility/corpus-execution.md)); open: P1-16 limitations page, P1-19 upstream issue (needs owner go-ahead) |
| Phase 2 (automatic differentiation) | ✅ gradient, sparse Jacobian, JVP/VJP, Lagrangian Hessian + HVP — [phase-2 report](reports/phase-2.md), [spec](../numerical/automatic-differentiation.md); P2-R fixtures frozen, local and remote ([P2-R report](reports/p2-r.md)); open: P2-S |
| Phase 3 (interim solvers, IMODE 1/3) | ✅ `m.solve()` with `SOLVER_EXTENSION="RUST"` — [phase-3 report](reports/phase-3.md), [IPM spec](../numerical/interior-point.md). Drop-in rate at Phase 3 exit, recounted after the harness `id()` fix found by P2-R: 175/210 (83%) KKT-verified |
| Phase 4 (robust NLP) | ✅ filter line search, feasibility restoration, inertia correction, watchdog — [phase-4 report](reports/phase-4.md), [spec](../numerical/filter-line-search.md). **Drop-in rate 177/210 (84%)** KKT-verified — [drop-in](../compatibility/drop-in.md); against frozen APMonitor references **156/212 (74%) local, 158/212 (75%) remote match** — [agreement](../compatibility/reference-agreement.md). Sparse LDLᵀ moved to the start of Phase 5 by measurement (ADR-0007). Open: P4-C (CUTEst subset with license check), P4-R (restoration stops at an infeasible vertex where IPOPT does not, one corpus start), Ctrl-C during a solve |
| After Phase 4 | `m.sum` objects and `Connection(a, b)` between two `m.Var` (contracts A-14): 3 corpus models unblocked; **drop-in 179/210 (85%)**, agreement **158/212 local, 160/212 remote** — [phase-4 report](reports/phase-4.md#follow-up-msum-and-connection) |
| Phase 5 (DAE transcription, IMODE 4) | ✅ dynamic simulation by Gauss–Lobatto collocation through `m.solve()` — [phase-5 report](reports/phase-5.md), [spec](../numerical/collocation.md); in-house sparse LDLᵀ chosen by measurement (ADR-0007). IMODE 4 upstream models: **15/22 agree with local (14/22 remote) APMonitor references, 18/22 as good or better on both**; steady state: **drop-in 179/210**, agreement **159/212 local, 161/212 remote**, **as good or better 180/212 on both**. Open: P5-M (`MEAS` semantics, with OQ-3); P5-F done (`hw_reservoirs` re-frozen; differs only in a degenerate `v12 = 0` equation) |
| Phase 6 (MPC, IMODE 6) | 🟡 one IMODE 6 solve through `m.solve()`: MV/FV decisions, move limits and costs, CV set-point and dead-band objectives with reference trajectories — [phase-6 report](reports/phase-6.md), [spec](../numerical/mpc-option-semantics.md) part 2–3 (P2-S done). IMODE 6 upstream models: **33/37 as good as or better than local (32/34 remote) APMonitor references** after adding fix/free/position connections, `periodic`, `sign2`, `state_space` and CV MEAS before the first solve (A-20 to A-22) and three A-18 corrections; 2 blocked only because their frozen capture predates object files. Solver: soft restoration and objective scaling (filter-line-search.md §4); P4-R resolved (the start now ends where IPOPT ends). Steady state: **drop-in 181/210**, **as good or better 182/212 on both**. Open: MEAS on later cycles/cycling (P5-M, OQ-3, Phase 7), CV_WGT_SLOPE, `sign2`'s APMonitor objective term |
| Phase 7 (estimation, cycling) | ✅ IMODE 2, IMODE 5 (MHE), COLDSTART 1/2 and repeated solves of IMODE 4/5/6 through `m.solve()` — [phase-7 report](reports/phase-7.md), [spec](../numerical/estimation.md); contracts A-23 to A-28, OQ-3 resolved. Recorded cycles, call by call against local APMonitor: hw_NMPC 10/10, hw_LMPC 60/60, hw_MHEandMPC 50/50 (IMODE 6) and 48/50 (IMODE 5), mpc_nonlinear 59/60, mhe_example 46/50, mpc_closedloop 19/50 (worst 4.3e-5 relative). Open: hw_HIV call 2 stalls on a badly scaled start (variable + row scaling prototyped), remote multi-call capture unusable, steady-state drop-in not re-run (Linux-only runner) |
| Phase 7 close-out (2026-12-09) | Square-system rule (filter deviation 6): mhe_example IMODE 4 50/50; IMODE 2 rows on a later solve (A-34): test_regression solves both calls — [phase-7 report](reports/phase-7.md#close-out-2026-12-09) |
| Phase 8 (sequential modes) | ✅ IMODE 7 by integration and IMODE 8/9 by single or multiple shooting through `m.solve()` — [phase-8 report](reports/phase-8.md), [spec](../numerical/shooting.md); contracts A-35, A-36. Radau IIA (default), RK45 or GEKKO's collocation steps (`integrator lobatto`, APMonitor's numbers). Open: multipliers not reported; shooting is 10–20× slower than collocation on small problems |
| Phase 9 (in progress, branch `phase-9`) | 🟡 `vsum` (IMODE 1–3; rejected on a time horizon, where APMonitor stops too) and `max2`/`min2`/`abs2` (exact complementarity) — contracts A-37, [complementarity.md](../numerical/complementarity.md). Integer variables by branch and bound in IMODE 1–6, checked whole after integration in IMODE 7 ([ADR-0017](../decisions/0017-integer-variables-by-branch-and-bound.md) Accepted, A-39, [minlp.md](../numerical/minlp.md)): all 10 corpus integer models agree with APOPT; abs3/if3/max3/min3/sos1 work through them. `arx`/`delay` in IMODE 4–6 (A-38); `bspline` data=True by Dierckx's grid smoothing (A-40); `axb`/`qobj` (A-41); EV_WGT_SLOPE/CV_WGT_SLOPE measured from APMonitor (A-42); MV and SV in IMODE 1/3 (A-43); SENSITIVITY=1 files in IMODE 1/3 (A-44); CVs in IMODE 1/3 and APMonitor's default set points, the declared value rather than 0/±1e20 (A-45). Corpus re-run on Windows over every IMODE: 197/210 steady-state and 270/291 overall KKT-verified; reference agreement 199/212 steady-state (test_cspline now matches, APMonitor-compatible cspline; distillation.py matches with derivatives zero in steady state, A-48), 22/22 IMODE 4, 35/37 IMODE 6 as good or better |
| Next | hw_HIV call 2 robustness; chemical library; packaging and CI |

### 0.1 Plan amendments (2026-11-22, approved by the project owner)

SPEC.md stays verbatim; deviations and additions are recorded as ADRs and folded in below.

| # | Amendment | Where |
|---|---|---|
| 1 | Direct AST operation lists from `python/gekko` replace the Rust string lexer/parser/fuzzer; legacy string fallback lives in `python/gekko_rust/_expr_compat.py` | ADR-0018 (supersedes ADR-0003, ADR-0013) |
| 2 | Resolve object-data acquisition (ADR-0009) in Phase 0 | P0-15 |
| 3 | Interim dense solvers behind the final traits to reach IMODE 1/3 sooner; robust IPM afterwards | ADR-0007; Phase 3 / 4 |
| 4 | Freeze APMonitor reference results as fixtures before Phase 3; CI never runs APMonitor | ADR-0011; P2-R |
| 5 | Write MV/CV/MPC option semantics as a math spec early, to stress the schema | P1-18, P2-S; [mpc-option-semantics.md](../numerical/mpc-option-semantics.md) |
| 6 | Upstream path is a generic backend hook proposal, not a fork | ADR-0012; P1-19 |
| 7 | Five crates from Phase 0 (core, autodiff, linalg, solvers, gekko) | ADR-0010 (supersedes ADR-0004) |
| 8 | Corpus scan of public GEKKO examples to measure coverage and prioritize the manifest | P0-16; §6 |
| 9 | User-facing "drop-in rate" metric tracked per release | §6 |
| 10 | Pure-Rust standalone modeling milestones | ADR-0014; P1-20 and phase exits |

## 1. Phase map

| Phase | Goal | Release | Key exit evidence |
|---|---|---|---|
| 0 | Foundation | — | Workspace builds, extension imports, GEKKO model inspected without APM, unsupported detection |
| 1 | Expression compiler | 0.1 | Acceptance test (spec §26) passes; ≥10 model tests; no-APM proof |
| 2 | Automatic differentiation | 0.2 (part) | FD/directional derivative suites pass; reusable sparsity |
| 3 | Static nonlinear solving | 0.2–0.3 | IMODE 1 & 3 pass; `SOLVER_EXTENSION="RUST"` works — **first public prototype** |
| 4 | Robust NLP | 0.4 | Benchmark reliability targets; accurate failure classification |
| 5 | DAE transcription | 0.5 | IMODE 4 vs analytical/reference |
| 6 | Dynamic optimization & MPC | 0.6–0.7 | IMODE 6 closed-loop; no recompilation on parameter updates — **primary product milestone** |
| 7 | Estimation | 0.4 (IMODE 2), 0.8 (IMODE 5) | Known-parameter recovery; MHE cycling |
| 8 | Sequential modes | 0.9 | IMODE 7/8/9 |
| 9 | Compatibility & hardening | 1.0 | Published manifest, wheels on all platforms, reproducible benchmarks |

Phases are sequential at milestone level; tasks inside a phase may run in parallel once their
interfaces exist (spec §22). Note the spec's release table places static estimation (IMODE 2)
at 0.4 while Phase 7 owns estimation; we schedule IMODE 2 work as the first Phase 7 slice,
pulled forward after Phase 4.

---

## 2. Phase 0 — Repository and architecture (detailed)

Each task lists **deliverable → acceptance**. Tasks P0-1…P0-3 are done; the rest are ordered.

| ID | Task | Deliverable | Acceptance |
|---|---|---|---|
| P0-1 | Pin reference GEKKO | `gekko==1.3.3` pinned in dev deps with wheel SHA-256 (`70552837…183e`) | Hash checked in CI reference env |
| P0-2 | Inspect source | Contracts doc | ✅ Done (first pass) |
| P0-3 | Document extension mechanism | Contracts §11 | ✅ Done; patch design in ADR-0005 |
| P0-4 | Define initial supported features | `manifest.toml` statuses for Phase 1 scope | Every Phase 1 feature has a status and a test ID |
| P0-5 | Crate boundaries | ADR-0010; `Cargo.toml` workspace with 5 crates (`gekko-rs-{core,autodiff,linalg,solvers,gekko}`) | `cargo build --workspace` passes; `pyo3` only in `gekko-rs-gekko` behind `python` feature (`cargo tree -i pyo3`) |
| P0-6 | Model schema | `raw-gekko/0` + `ir/0` Rust types with serde | Round-trip serde test for each type |
| P0-7 | Cargo + Python packaging | `pyproject.toml` (maturin, `python-source = "python"`, module `gekko_rust._native`), `rust-toolchain.toml` pinning stable | `maturin develop` then `python -c "import gekko_rust; print(gekko_rust.__version__)"` |
| P0-8 | CI | `.github/workflows/ci.yml`: fmt, clippy `-D warnings`, `cargo test`, ruff, pytest, maturin build on ubuntu/windows/macos-arm64, `cargo deny` (licenses, advisories, bans) | Green on an empty-but-real workspace |
| P0-9 | Compatibility manifest | `docs/compatibility/manifest.toml` + loader test that validates schema and that every `supported*` entry names an existing test | Loader test passes |
| P0-10 | ADRs | ADR-0001…0009 | Status set (Accepted/Proposed) and linked from overview |
| P0-11 | Contract tests | `tests/python/test_gekko_1_3_3_contracts.py` implementing C-01…C-14 (contracts §12) | Pass against pinned 1.3.3 |
| P0-12 | No-APM guard fixture | `tests/python/conftest.py` fixture `no_apmonitor` (contracts §11.6) | Fixture itself tested: it trips on GEKKO's normal `m.solve()` |
| P0-13 | Model inspection without APM | `gekko_rust.inspect(m) -> RawModel` (Python adapter + PyO3 conversion) | Works on all probe models under `no_apmonitor` |
| P0-14 | Unsupported detection | `gekko_rust.check(m)` returns structured list of unsupported features (raw APM, compounds, integers, unknown objects, remote=True, unsupported IMODE) | Tests for each rejection category |
| P0-15 | Resolve object data (ADR-0009) | Strict parsers for `pwl`, `cspline`, `state_space`, `arx` data files + prototype builder hook; `RawModel` gains `objects[].data` | ADR-0009 Accepted (or revised); parsers round-trip the probe's files exactly |
| P0-16 | Corpus scan (done 2026-11-22 as a static `ast` scan of the upstream repo: `tools/corpus/scan_static.py`; executing scripts is deferred to P1-4a) | `tools/corpus/` collects public GEKKO example scripts (license recorded per source) into `tests/corpus/`; `tools/corpus/scan.py` runs each with `solve()` replaced by `gekko_rust.inspect` + `check` under `no_apmonitor` | Report `docs/compatibility/corpus-report.md`: per-feature usage counts, per-model blockers, IMODE mix; manifest `target_phase` re-prioritized by usage |
| P0-17 | Grammar spec | `docs/architecture/expression-grammar.md` (ADR-0013): EBNF for every string form GEKKO 1.3.3 emits, each production linked to the emitting source | Every distinct token shape found by P0-16 is covered by a production |

**Phase 0 exit:** P0-5, P0-7, P0-8 green; P0-13 and P0-14 pass under the no-APM fixture; P0-15
decided; corpus baseline published (drop-in rate is 0% by definition at this point); docs
updated. Then write a short Phase 0 completion report in `docs/development/reports/phase-0.md`
(spec §24 step 8 format).

## 3. Phase 1 — Expression compiler (detailed vertical slice)

Ordering follows spec §26 exactly. "Model" below means a GEKKO model built in Python.

| ID | Task (spec §26 #) | Crate / file | Acceptance |
|---|---|---|---|
| P1-1 | Stable IDs (#3) | `gekko-rs-core`: `ids.rs`, `IdVec<I,T>` | Unit tests: IDs dense, typed (no cross-type mixing compiles) |
| P1-2 | Expression arena | `gekko-rs-core`: `expr.rs` (hash-consed `ExprArena`) | Identical sub-expressions share one `ExprId`; arena stress test (1e5 nodes) without recursion overflow |
| P1-3 | Lexer (#5) | `gekko-rs-gekko`: `lexer.rs` | Tokenizes every string in the probe output; numbers incl. `1e-06`, `1e+20`, `nan`, `inf`; `$name` |
| P1-4 | Pratt parser (#5) | `gekko-rs-gekko`: `frontend/parser.rs` | Grammar of P0-17; unary chains (`x--2`, `-(-x)`); right-assoc `^`; relational top level only; spans in errors |
| P1-4a | Corpus round-trip (done 2026-11-22: 674/674 strings parse, 87 models match an independent evaluator) | test over all P0-16 expression strings | 100% of corpus expressions in supported scope parse; evaluation matches NumPy |
| P1-4b | Pretty-print round-trip | `frontend/print.rs` | `parse(print(parse(s))) == parse(s)` on corpus |
| P1-4c | Property tests | `hypothesis` (Python, real GEKKO operators) + `proptest` (Rust) | Seeded; 10k cases per run in CI |
| P1-4d | Fuzzing | `fuzz/` cargo-fuzz targets for lexer/parser | No panics in a 1 h local run; short CI smoke run |
| P1-5 | Name resolution & lowering (#4) | `gekko-rs-gekko`: `lower.rs` | Every identifier resolves or yields `ParseError::UnknownName{entity, span}`; duplicate names rejected |
| P1-6 | Minimal Python adapter (#4) | `python/gekko_rust/model_adapter.py` | Produces `RawModel` for all probe models without mutating `m` (assert `value.change` unchanged) |
| P1-7 | Equation normalization | `gekko-rs-gekko` → `ir::Constraint` | Table in schema §2.3 covered |
| P1-8 | Model validation | `gekko-rs-gekko`: `validate.rs` | Rejects: `$` in steady-state, raw APM, integer, unknown function, time-array length mismatch |
| P1-9 | Simplification | `gekko-rs-core`: `fold.rs` | Constant folding + identities (`x*1`, `x+0`, `--x`) with **no** domain-changing rewrites (`x/x` is not folded) |
| P1-10 | Evaluation (#6) | `gekko-rs-core`: `tape.rs`, `eval.rs` | Topologically ordered tape; matches an independent Python/NumPy evaluator on 1e3 random points per test model to 1e-14 relative |
| P1-11 | Residuals & objectives (#7) | `CompiledModel::{evaluate_constraints, evaluate_objective}` | Residual = lhs − rhs; objective = Σ (min) − Σ (max) |
| P1-12 | Domain errors | `eval.rs` | `log(0)`, `sqrt(-1)`, `x/0`, NaN propagate as `DomainEvaluationError{node, entity}` — never zero-replaced |
| P1-13 | Python API (#8) | `gekko-rs-gekko`, `gekko_rust/__init__.py` | `compile_model(m)` → `CompiledModel` with `.evaluate_constraints()`, `.evaluate_objective()`, `.diagnostics`, `.variable_names` |
| P1-14 | Ten-plus model tests (#9) | `tests/python/test_phase1_models.py` | ≥10 models (list below) |
| P1-15 | No-APM proof (#10) | every Phase 1 test uses `no_apmonitor` | Plus a test that GEKKO's own `solve()` trips the guard (guard is real) |
| P1-16 | Limitations (#11) | manifest + `docs/compatibility/limitations.md` | Every rejected feature listed |
| P1-17 | Completion report (#12) | `docs/development/reports/phase-1.md` | Spec §24 step 8 format, with real command output |
| P1-18 | MPC option math spec, part 1 | [docs/numerical/mpc-option-semantics.md](../numerical/mpc-option-semantics.md): formulas for MV/CV/FV options and global horizon options, each marked documented / assumed / unknown | Every option in spec §11.2 has a row; `ir/0` schema reviewed against it and gaps fixed now, not in Phase 6 |
| P1-19 | Upstream conversation (ADR-0012) | GitHub issue to GEKKO maintainers proposing a generic backend hook, with a demo of `gekko_rust.compile_model` | Issue opened (only with the owner's go-ahead); outcome recorded in ADR-0012 |
| P1-20 | Pure-Rust example (ADR-0014) | `examples/rust/acceptance.rs` builds `x² + y = 7` via the core builder API and evaluates it | Runs in CI with no Python and no `gekko-rs-gekko` dependency |

Note on spec §26 ordering: P1-18…P1-20 are documentation, outreach and an example that do not
change the order of the twelve implementation steps; they can run alongside them.

**Mandatory acceptance test** (spec §26) lives verbatim in
`tests/python/test_acceptance.py`.

### 3.1 Phase 1 test models (minimum set)

1. Spec acceptance model: `x**2 + y == 7`.
2. Linear system, 3 equations / 3 unknowns, with a named `Const`.
3. All smooth functions of contracts §2.1 in one equation each (incl. expanded `acosh/asinh/atanh`).
4. Unary sign torture: `x - -2`, `-(-x)`, `2 - -x`, `-x**2` vs `(-x)**2`.
5. Reflected operators: `2/x`, `2**x`, `3-x`, `3*x` (unparenthesized reflected forms).
6. Intermediates chained three deep, including reuse of one intermediate in two equations.
7. Inequalities: `<`, `<=`, `>`, `>=` with bounds `lb/ub`.
8. Objectives: one `Minimize`, one `Maximize`, one `Obj` — check summation and sign.
9. `Param` and `FV` (STATUS=0) values used in equations.
10. Large flat sum: 2000-term `m.sum` of a NumPy array (exercise inlined vs object path — object
    path must be rejected cleanly in Phase 1 unless `sum` is implemented).
11. Domain error model: `log(x)` at `x = 0` → structured error.
12. Rejection models: raw APM, integer var, `abs3`, `remote=True`, `$x` with IMODE 3.

## 4. Phases 2–9 (summary; detailed plans are written when each phase starts)

Detailed task tables for later phases are deliberately **not** written yet: each phase begins
with spec §24 step 2 ("Specify") producing `docs/numerical/<topic>.md` before code. Known inputs:

- **Phase 2:** forward-mode for JVP / Jacobian columns, reverse tape for gradients/VJP;
  sparsity from the tape; Hessian via forward-over-reverse first. Tests per spec §6.3.
  - **P2-R (gate for Phase 3):** freeze APMonitor reference fixtures for all IMODE 1/3 test and
    corpus models (ADR-0011).
  - **P2-S:** MPC option math spec, part 2: resolve "assumed/unknown" rows using public docs and
    reference runs; write the differential tests that Phase 6 must pass.
- **Phase 3 (interim track, ADR-0007):** dense LU / Bunch–Kaufman LDLᵀ with an explicit size
  limit; damped Newton for IMODE 1; basic primal-dual IPM for IMODE 3 marked
  `supported-limited`; ADR-0005 dispatch patch + `install_extension()`; result adapter
  (contracts §9). Pure-Rust NLP example (ADR-0014). First drop-in rate measurement.
- **Phase 4 (robust track):** filter line search, restoration, inertia correction, sparse
  factorization (backend chosen with evidence); CUTEst subset with license check. Interim solvers
  remain as oracles, selectable only explicitly. *Done 2026-11-22 except the sparse backend
  (moved to the start of Phase 5 by measurement, ADR-0007) and P4-C, the CUTEst subset.*
- **Phase 5:** collocation spec incl. `NODES` (A-7), fixed-initial-condition defaults (A-4).
  *Done 2026-11-24: [collocation.md](../numerical/collocation.md), A-15–A-17, sparse backend
  (ADR-0007). Open: P5-M (`MEAS`); P5-F done.*
- **Phase 6:** option→math mapping for every MV/CV option in spec §11.2, each with a
  differential test against the reference backend; runtime sessions; warm start; shifting.
- **Phase 7:** IMODE 2 first, then MHE (`MEAS`, `FSTATUS`, `WMEAS`, `MEAS_GAP`, OQ-3).
- **Phase 8:** explicit RK + implicit (BDF or Radau IIA) integrators, shared compiled residuals.
  *Done 2026-12-10: Radau IIA, RK45, single and multiple shooting for IMODE 7–9 (shooting.md).*
- **Phase 9:** objects per ADR-0009, packaging, docs, license/security audit.

## 5. Pure-Rust milestones (ADR-0014)

| Phase exit | `examples/rust/` must show |
|---|---|
| 1 | Build and evaluate `x² + y = 7` |
| 3 | Solve a constrained NLP |
| 5 | Simulate a DAE |
| 6 | Closed-loop MPC |

## 6. Coverage and the drop-in metric

**Corpus:** public GEKKO examples (GEKKO docs and repository examples, APMonitor course material,
other permissively licensed sources), stored in `tests/corpus/` with source URL, license and
retrieval date per file. Files with unclear licenses are referenced by URL and fetched by script,
not committed.

**Drop-in rate** (headline user metric, reported in every release note and phase report):

> share of corpus models in a mode the release claims to support that, with only
> `m.options.SOLVER_EXTENSION = "RUST"` added, (a) run without error and (b) match the frozen
> reference fixture within spec §16 tolerances (or satisfy feasibility/KKT checks where optima
> are not unique).

Reported as three numbers: overall, per IMODE, and "blocked by unsupported feature" broken down
by feature, which directly feeds manifest prioritization. A model that runs but gives a worse
answer than the reference counts as a failure, never a success. **Owner's rule (2026-11-24):** a
better answer than APMonitor's is fine; only a worse one is a problem. So the agreement report
gives two counts: *agree* (within tolerance) and *as good or better* (agreement, or a Rust answer
that passes the independent KKT check and is at least as good: a lower local optimum, a lower
objective where the reference point fails the KKT check, a feasible solve where the reference
failed, or, for IMODE 4, a trajectory that violates the model equations less). Targets are set after the P0-16 baseline.

| Release | Drop-in measurement |
|---|---|
| 0.1 | Extraction coverage only: % of corpus models that `inspect` + `check` accept |
| 0.3 | First real drop-in rate (IMODE 1/3) |
| 0.6 to 0.9 | Per-mode rates as modes land |
| 1.0 | Published rate with the full corpus report |

## 7. Top risks

| Risk | Impact | Mitigation |
|---|---|---|
| APMonitor defaults for `None` options are undocumented | Silent semantic mismatch in MPC/MHE | Manifest records each default + source + differential test (A-2) |
| GEKKO internals change after 1.3.3 | Adapter breaks or misreads | Contract tests C-01…C-14; adapter checks `gekko.__version__` and refuses unknown versions unless overridden |
| Sparse symmetric-indefinite factorization in pure Rust | Blocks robust IPM | Dense LDLᵀ for small problems first (clearly limited); ADR-0007 evaluation |
| Object semantics live only in APMonitor | Can't reproduce some objects | Only implement objects with public math definitions; others stay `unsupported` |
| Differential testing needs APMonitor in CI | License/availability | Reference env is separate, optional, and labeled; results cached as fixtures |

## 8. Professional-grade practices (folded in 2026-11-22)

Cross-cutting items, scheduled where they first matter. Each becomes a task ID in the phase plan
when that phase is detailed.

| Practice | First lands | Notes |
|---|---|---|
| Open benchmarks vs Ipopt, CasADi, acados | Phase 3 (NLP), extended in Phase 6 (MPC) | Public scripts + frozen problem sets (CUTEst subset, GEKKO corpus); report wall time, iterations, accuracy; never tuned per problem |
| Fuzzing / property tests / Miri | Phase 1 (done: proptest, hypothesis, cargo-fuzz scaffold); Miri from the first `unsafe` | Nightly 1 h fuzz run; Miri job in CI on core crates |
| Semver + schema versioning | Now (`raw-gekko/0`, `ir/0`); semver from first PyPI release | Breaking schema change bumps the version string and adds a migration note; public Rust API gated by `cargo-semver-checks` after 0.1 |
| Structured solver logs and diagnostics | Phase 3 (done: per-iteration records in `m._rust_result.log`; JSON export open) | Per-iteration records (objective, infeasibility, step, regularization) as data, not text; exposed to Python and written to JSON on request |
| Signed wheels, SBOM, cargo-deny | cargo-deny now (CI); SBOM + Sigstore/trusted publishing at first release | CycloneDX SBOM per wheel; PyPI trusted publishing; reproducible build notes |
| Docs site | After Phase 3 | mdBook or Sphinx from `docs/`; API docs from rustdoc + Python docstrings; manifest rendered as a table |
| Interrupts, time limits, GIL release | Phase 3 (partly done) | Solves run with the GIL released (`py.allow_threads`) and `MAX_TIME` is checked each iteration (done in Phase 3); Ctrl-C during a solve is **not yet** honoured (open); clean termination status, never a panic |
| Governance | Before first public release | `GOVERNANCE.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, release checklist; CONTRIBUTING.md exists |
