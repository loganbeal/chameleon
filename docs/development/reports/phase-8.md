# Phase 8 report: sequential modes by shooting (IMODE 7, 8, 9)

**Date:** 2026-12-10 · **Status:** IMODE 7, 8 and 9 run in Rust through `m.solve()` by
integration rather than collocation.

- IMODE 7 is integrated by single or multiple shooting.
- IMODE 8 and 9 solve the IMODE 5 and 6 problems by single or multiple shooting.

The project owner asked for real single and multiple shooting (2026-12-09). Spec:
[shooting.md](../../numerical/shooting.md). Contracts: A-35 (IMODE 7) and A-36 (IMODE 8 and 9).

## What was added

| Area | Where | Evidence |
|---|---|---|
| DAE point residual `F(ẋ, x, z, p)` with columns for parameters | `gekko_rs_core::dae` | layout and value tests |
| Integrators: adaptive Radau IIA (default), Dormand–Prince 5(4), Gauss–Lobatto collocation stepped per interval (`lobatto`), with interval sensitivities from internal numerical differentiation | `gekko_rs_solvers::integrate` | orders, stiff and index-1 DAE closed forms, sensitivities against finite differences |
| IMODE 7: single shooting (default) or multiple shooting (Newton on the continuity conditions); bounds and inequalities checked at the grid points | `gekko_rs_solvers::shooting`, A-35 | `lobatto` = IMODE 4 collocation values; Radau/RK45 = closed forms to 1e-7 |
| IMODE 8/9: the IMODE 5/6 problem with NODES = 2, its discretization rows replaced by integration; multiple (default) or single shooting; damped BFGS Hessian; generic `filter::solve_nlp` | `gekko_rs_solvers::shooting_ocp`, A-36 | see below |
| Selection through `m.solver_options`: `shooting single/multiple`, `integrator radau/rk45/lobatto`, `integrator_rtol`, `integrator_atol`; anything else is rejected before solving | `lower.rs` | `test_unknown_solver_option_is_rejected` |
| Disclosure: `m._rust_result.integrator` (method, steps, rejected steps, integrations) and a line in the solve log | `solve.py` | — |

The IMODE 8/9 layer reuses the cloud prototype's design (2026-12-10): `solve_nlp`, slack rows
for the bounds of eliminated values, continuity rows, and the BFGS update. It was rebuilt on this
repository's integrators and transcription and was not copied.

## Validation

| Check | Result |
|---|---|
| IMODE 7 `lobatto`, NODES 2–4, slow and stiff decay | Matches IMODE 4 collocation to 1e-8 (NODES 2, 3), 6e-7 (NODES 4) |
| IMODE 7 Radau/RK45, single and multiple | `exp(−kt)` to 1e-7; held inputs on a non-uniform grid; oscillator to 1e-6 |
| IMODE 8 on data `exp(−1.3 t)` | k = 1.3 to 1e-6 (whereas NODES = 2 implicit Euler has discretization bias k = 1.4847) |
| IMODE 8 `lobatto` | Matches IMODE 5 collocation to 1e-9 |
| IMODE 9 `lobatto` | Matches IMODE 6 collocation solution to 1e-6 (objective 31.6392) |
| IMODE 9 Radau | trajectory = closed form to 1e-8; FD gradient of the objective through the exact solution ≤ 1e-5 at interior moves and against the bound at the others |
| Single vs multiple shooting | same solution (1e-5) |
| Dead band (CV_TYPE 1), DMAX, TAU, nonlinear two-state model (41 points) | `lobatto` = IMODE 6 objective 5506.89327; Radau 5511.43 |

## Tests

- `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo test --workspace`: 152 passed.
- `pytest tests/python`: 1280 passed (5 min 50 s); `test_sequential.py` has 30 tests.

## Known limitations

1. **Speed.** Shooting is slower than the simultaneous IMODE 5/6 solve. On the 41-point
   example, IMODE 6 takes 0.03 s. IMODE 9 now takes 0.30 s with single shooting and 0.63 s with
   multiple shooting (before the follow-up below: 1.0 s and 4.5 s).

### Follow-up: faster shooting (2026-12-11)

Profiling showed that integration and sensitivities took 0.25 s of the 4 s. The rest was the KKT
factorization, because the BFGS matrix was dense over all 280 free columns, ℓ₁ slacks included.

- **Fix:** BFGS is now dense only on the columns where the Lagrangian can be nonlinear, taken from
  the structural pattern. With that change the multiple-shooting Hessian has 7140 entries instead
  of 39340, and the single-shooting one has 820 instead of 20100.
- **Results:** multiple shooting went from 4.0 s to 0.63 s, single shooting from 1.0 s to 0.30 s,
  and `lobatto` from 4.2 s to 0.44 s. Every answer is unchanged (same objective to 1e-5).
- **Alternative kept as an option:** a finite-difference Hessian on the sparse pattern
  (`hessian fd`). It did not reduce the iteration count, which stays near 100 as in IMODE 6, so
  BFGS remains the default.
- **Ideas not pursued:** parallel intervals and reusing the integrator's Jacobians. Both target
  the 0.25 s spent in integration and are not worth their complexity yet (CLAUDE.md rule 10).

Table: [shooting.md](../../numerical/shooting.md) §5.
2. **RK45 rejects many steps** at the start of each interval in IMODE 8 sensitivities (1431 of
   1560 on the probe). The results are correct; only the work is wasted.
3. **Multipliers are not reported** for IMODE 8/9 (zeros). The NLP's own multipliers refer to
   the reduced problem.
4. **Rejected before solving:** pins (`m.fix` at a point, connections between points, periodic)
   and complementarity in IMODE 7–9.
5. **Difference from collocation.** With the adaptive integrators (`radau`/`rk45`), results match
   the continuous ODE solution and differ from NODES = 2 collocation by the collocation
   discretization error. Use `integrator lobatto` to match the collocation discretization exactly.
6. **IMODE 8/9 objective on the grid points only.** The objective is summed at the grid points
   (NODES = 2), not at interior collocation nodes as in IMODE 5/6 with NODES ≥ 3 (A-3).

## Recommended next task

Phase 9 drop-in gaps: `vsum`, `min2`/`max2`, integer variables, `bspline` data=True, `arx`.
