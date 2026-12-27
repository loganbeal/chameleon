# ADR-0016: Threshold-pivoting fallback for the sparse `LDLᵀ`

- **Status:** Accepted (default since 2026-12-08, owner's request)
- **Date:** 2026-12-07
- **Spec refs:** §7.3 (linear algebra), Rule 4, Rule 7; ADR-0007; review 2026-12 R-18

## Context
The sparse `LDLᵀ` (ADR-0007, Phase 5) factors in a static minimum-degree order with a diagonal
`D`. That is exact for quasi-definite matrices, which the inertia correction produces once
`δc > 0`, but the filter method starts with `δc = 0` and the constraint block of the KKT matrix
is then zero. A zero or tiny pivot met in the static order gives either a "singular" verdict
(more inertia-correction factorizations, a larger `δw`, shorter steps) or large multipliers and
an inaccurate step. The dense Bunch–Kaufman code pivots and does not have the problem: on
`bench_models.oc_luus` with 51 and 101 points the dense KKT converges in 4 iterations and the
sparse one in 25 and 28; at 401 points (too large for the dense code) the sparse one needs 182
(R-18 in [the 2026-12 review](../development/reviews/2026-12-review.md)).

## Decision
- `SparseLdlt` gets a pivot tolerance `u` (`set_pivot_tolerance`). With `u = 0`, the default,
  nothing changes: every pivot is taken in the static order.
- With `u > 0`, a static factorization that reports a zero pivot or a multiplier `|l| > 1/u` is
  redone by a right-looking elimination that takes candidates in the static order and
  - accepts a 1×1 pivot if `|d| ≥ u · max|column|` (and is not negligible),
  - otherwise a 2×2 pivot with a neighbour that passes the Duff–Reid test and whose row adds no
    structure outside the candidate's row,
  - otherwise delays the candidate until a neighbour has been eliminated
  (Duff and Reid, *ACM TOMS* 9 (1983) 302–325; Duff, Erisman and Reid, *Direct Methods for
  Sparse Matrices*, 2nd ed., §11).
- The fallback gives up, and the static result is used as before, when every remaining candidate
  is delayed (no forced pivots) or when the factor exceeds 4× the static fill or the elimination
  exceeds 8× the static work, or when the elimination overflows. The fallback therefore never
  makes a factorization fail that the static code completed.
- The filter method uses it for every sparse KKT factorization (`LinearSolver::Auto` above the
  dense cut-off and `LinearSolver::Sparse`) at `u = 1e-5` (`PIVOT_TOLERANCE`).
  `LinearSolver::SparseStatic` (Python `linear_solver="sparse-static"`) keeps the static code.
  (First committed as opt-in at `u = 1e-4`; made the default once the Energy_Dispatch
  regression below was resolved by the choice of `u`.)
- **Trigger (2026-12-09, owner's decision).** The filter method uses
  `PivotPolicy::ZeroPivotsWithBackoff`: the fallback runs only when the static factorization
  meets a zero pivot (a large multiplier alone keeps the static factor; the backward-error check
  of review R-02 still rejects an inaccurate solve), and after an attempt gives up the next 1,
  then 3, attempts are skipped until one succeeds. `PivotPolicy::Always`, the library default,
  keeps the trigger described above.

## Evidence (frozen reference corpus, 802 local and 324 remote solves)
Measured with the fallback enabled for every sparse factorization, against the committed solver:

| `u` | Result |
|---|---|
| 1e-8 (IPOPT's starting `ma27_pivtol`) | Bryson–Denham reaches its iteration limit |
| 1e-6 | pend0 reaches its iteration limit |
| **1e-5 (chosen)** | No converged solve lost, local or remote. 3 failing calls converge locally (hw_MHEandMPC call 27, hw_NMPC call 2, test_pwl_fit call 1), test_pwl_fit also remotely; iterations over solves converged both ways 6239 → 6146 local, 1693 → 1779 remote. Energy_Dispatch #2858d03774f2 converges in 381 iterations (static: 308; IPOPT: 282) |
| 3e-5 | Energy_Dispatch #2858d03774f2 converges in 554 iterations (corpus not run) |
| 1e-4 | 3 failing calls converge (hw_MHEandMPC call 27, hw_NMPC call 2, test_pwl_fit call 1); iterations over solves converged both ways 5931 → 5787 (63 fewer, 41 more). One regression: Energy_Dispatch #2858d03774f2 converged in 308 iterations before and does not converge within its MAX_ITER of 1000 |
| 3e-4 | Bryson–Denham, test_pwl_fit and Energy_Dispatch fail |
| 1e-3 | Bryson–Denham locally infeasible |
| 1e-2, 1e-1 | oc_luus 401 slows to 139–155 iterations; hw_NMPC fails |

At `u = 1e-5` mhe_example calls 43–50 change objective by up to 0.5%, and mpc_nonlinear call 60
moves from 8.5e-6 to 1.05e-5 (an absolute change of 2e-6). oc_luus with 51 to 401 points
converges in 4 iterations (401 points: 0.03 s instead of 182 iterations in 0.74 s). Across the
benchmark corpus, no previously passing steady-state, IMODE 4, or IMODE 6 solve regresses:
182/212 steady-state, 21/22 IMODE 4, and 33/37 IMODE 6 models pass.

Energy_Dispatch #2858d03774f2 is path-sensitive. With pivoting the inertia is exact (checked
against the dense Bunch–Kaufman code on the same matrices): the first 17 iterations are pure
Newton steps (the static code saw hundreds of spurious zero pivots and used `δc > 0` from the
first iteration), the iterates then reach a region where the reduced Hessian is indefinite, and
the solve needs `δw ≈ 1` for hundreds of iterations. Whether it then converges depends on small
differences in the steps: 1000+ iterations at `u = 1e-4`, 381 at 1e-5, 389 at 1e-6, 335 at
1e-8, and 380 or a line-search failure with larger fill budgets. Pivoting only when `δc = 0`
fixed it but made Bryson–Denham fail; raising `δc` together with `δw` gave 651 iterations and
broke the static path. The choice of `u = 1e-5` is therefore empirical, and the narrow window
(1e-6 loses pend0) is recorded as a risk.

Design alternatives that were measured and dropped: choosing the 2×2 partner by largest entry or
by minimum degree (2.6M nonzeros in `L` on oc_luus), pairing with the elimination-tree parent,
pivoting only on large multipliers (oc_luus 399 iterations), forced pivots when every candidate
is delayed (pend0 and pend1 diverge), and a fill budget without a work budget (single attempts
of 0.1–1.5 s on docs/gekko_examples and benchmark_jennings).

## Consequences
- Tests: `pivoting_matches_dense_inertia_with_tiny_constraint_block` (inertia against the dense
  Bunch–Kaufman code, 78 random KKT matrices), `two_by_two_pivot_and_zero_pivots`,
  `tiny_static_pivot_is_repaired` (gekko-rs-linalg); the Python `linear_solver` test.
- `sparse-static` is bit-identical to the solver before this change on all 1126 corpus solves.
- Cost (2026-12-08): on transcribed simulations the static order flags a multiplier above
  `1/u` on almost every factorization, so the fallback runs each time (vdp_sim 501: 154 ms
  against 114 ms static, same 24 iterations, after the work arrays were made reusable).
  Skipping attempts after a give-up saved under 10 ms and changes iterates; not done.
- pend0 needs 178 iterations instead of 25: with the inertia now exact, `δc` stays at
  `δ̄c μ^κc ≈ 3.8e-9` (IPOPT's value) on this degenerate index-3 DAE Jacobian, while the static
  code counted those pivots as zero and raised `δc` 100×. A larger `δ̄c` fixes pend0 but loses
  other corpus models, so it is left as is.
- Trigger policy (2026-12-09). Timers over the 896 local corpus solves showed the fallback
  taking 3.9 s of 8.8 s (static factorizations 1.2 s): it ran on 16327 of 16999 factorizations,
  and 2.7 s went to attempts that gave up (work budget 2.3 s, all candidates delayed 0.4 s);
  give-ups are persistent (after a give-up the next attempt also gives up 85% of the time).
  Measured policies, against the committed solver:

  | Policy | Corpus time | Status changes (local and remote) |
  |---|---|---|
  | pivot on zero pivots or large multipliers (before) | 8.8 s | — |
  | zero pivots only | 7.9 s | test_pwl_fit call 1 → max_iterations |
  | backoff 1 / 1,3 / 1,3,7 / 1,3,7,15 | 9.0 / 6.1 / 6.1 / 5.3 s | 3 / 1 / 3 / 2 losses among Bryson–Denham, Energy_Dispatch #2858d0, pend0, test_pwl_fit call 1 |
  | zero pivots only + backoff 1 | 7.1 s | test_pwl_fit call 1 → max_iterations |
  | **zero pivots only + backoff 1,3 (chosen)** | **5.2 s** | test_pwl_fit call 1 → max_iterations |

  The chosen policy also lowers iterations over the changed solves (1850 → 1632 local) and keeps
  oc_luus 401 at 4 iterations; vdp_sim 501 takes 133 ms (static 112, previous policy 151).
  test_pwl_fit call 1 converged in 232 of its 250 iterations only because of 5 attempts
  triggered by large multipliers alone; it failed before this ADR and does not converge within
  600 iterations under the chosen policy. The owner accepted that loss for the speed.
- The choice of `u` rests on the corpus; a model outside it may prefer another value, and
  `sparse-static` remains available. A pivoting factorization chosen from the start (rather
  than as a fallback) would need its own ordering and is not attempted.
