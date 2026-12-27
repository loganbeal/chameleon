# Report: Energy_Dispatch #3 under IMODE 9 with lobatto

Branch `energy-dispatch-lobatto`, from main at fccdf6c. Not merged. Specification:
[complementarity.md](../../numerical/complementarity.md), "Product inequalities (elastic form)".

## Problem

Energy_Dispatch #2858d03774f2 (two storages, `store * recover <= 0` on each) under IMODE 9,
multiple shooting, `integrator lobatto`, default Hessian: converged after 483 iterations at
1003.48738714. Direct collocation (IMODE 6) gives 1003.47421718, so the shooting answer was
1.3e-5 relative worse (over the 1e-5 objective tolerance) although the NLP is the same
(shooting-failures.md, Unresolved).

## Cause

- The iteration log shows the objective still falling (1003.53 → 1003.487 over the last 60
  iterations) when the solve stopped.
- The stop came from the scaled test: the dual infeasibility was 5.4e-5, divided by
  `s_d` ≈ 40 (mean multiplier ~4e3, largest 4.75e4). IMODE 6 ends with a dual infeasibility of
  5e-9 and multipliers up to 6e3.
- The multipliers grow because `store * recover` has a zero gradient where both rates vanish
  (idle storage): no constraint qualification, no bounded multiplier.
- Capping `s_d` instead (experiment, removed) made the same solve fail its line search, so a
  stricter test is not the fix; the row's formulation is.

## Fix

Product inequalities with movable factors are solved in elastic form in IMODE 5, 6, 8 and 9:
`a · b ≤ w`, `w ≥ 0`, penalty `ρ w` with the existing exact-penalty loop (now
`filter::penalty_rounds`, also run by `solve_shooting`). Elastic slots are free variables in
shooting (A-47) and their penalty enters the shooting objective. Integer factors (if3, max3, min3)
and steady-state modes are untouched.

## Results

| Mode | Before | After |
|---|---|---|
| IMODE 6 | 1003.47421718, 308 it. | 1003.47422408, 91 it. (0.2 s) |
| IMODE 9 lobatto, default (BFGS) | 1003.48738714, 483 it. (4.5 s) | 1003.47422409, 65 it. (0.8 s) |
| IMODE 9 lobatto, `hessian fd` | 1003.47545749, 564 it. (20 s) | 1003.47422447, 63 it. (4.1 s) |
| IMODE 9 Radau, default | retry, 1003.86231844, 454 it. (122 s) | 1003.86231861, 91 it. (3.0 s) |

All shooting variants now match the IMODE 6 optimum (1003.4742). The other IMODE 6 models with
product rows keep their verdicts (#42627d00b1ad and #a4847b70160f match; gekko_examples
#ec4ab8b59e11 and gekko_18examples #ea89e61e8762 reach the same objective). Cost: penalty rounds
add iterations where the first weight is too small, e.g. #42627d00b1ad 103 → 130 in IMODE 6, the
IMODE 9 storage test 121 → 155 (its bound raised from 150 to 200).

## Tests

- Rust (`tests/complementarity.rs`): `elastic_product_reaches_the_better_quadrant` (≤ and ≥
  forms), `elastic_product_at_a_biactive_point_has_bounded_multipliers`,
  `transcription_keeps_elastic_slots_elastic`.
- Python: `test_product_inequalities_are_elastic_in_shooting` (IMODE 9 lobatto, BFGS and fd:
  IMODE 6's objective to 1e-7, < 150 iterations, slots in [0, 1e-8]).
- `cargo test --workspace --release`: 194 passed, 0 failed, 2 ignored. fmt and clippy
  (`--workspace --all-targets`, and `-p gekko-rs-gekko --features python`) clean.
- Full pytest: 1579 passed, 1 failed (the storage test's 150-iteration bound, 155; raised to
  200, then rerun alone: passes).

## Unresolved

- Steady-state modes keep the plain row (the steady-state comparison matches every variable by
  name, and a slot has no reference value).
- Single shooting with lobatto on this model is slow (stopped after several minutes); not
  measured against main.
