# Report: pins, connections and periodic objects under shooting (IMODE 7–9)

Date 2026-12-12. Branch `shooting-pins` from `main` at `ef806b4`, worktree
`.worktrees/shooting-pins`. Design: [shooting-pins.md](../../numerical/shooting-pins.md) (§11 lists
where the implementation differs). Contract **A-46** (A-37 was already taken).

## Commits

| Commit | Content |
|---|---|
| `454bfab` | design note and initial shooting pin verification probes |
| `fe8fec7` | step 1: `shooting.pins` rejection removed from `dae.rs`; `shooting.interior_pin` in lowering; a tie of one copy to itself is dropped with a note (`m._rust_result.notes`) |
| `b7efc03` | steps 2–3: pinned eliminated values become equality rows without slack; zero sensitivity directions are not integrated; multipliers of `T` recovered after the shooting solve, `dual_infeasibility` set, costates; fixed-variable multipliers ζ in the simultaneous path too |
| `4669220` | step 4: IMODE 7 boundary-value problems (square `ShootingOcp`, damped Newton, `shooting.pins_dof`); Python pin tests |
| (this commit) | step 5 docs: manifest `imode.7/8/9`, contract A-46 and A-36 update, `shooting.md` cross-references, design §11, this report |

## What was implemented

1. **Lowering** (`lower.rs` `shooting_pin_check`): a connection at an interior collocation node in
   IMODE 7–9 raises `shooting.interior_pin` before solving. `transcribe.rs` drops a tie whose two
   sides are the same value and records a note.
2. **IMODE 8/9 rows** (`shooting_ocp.rs`): a value fixed at a grid point on an eliminated state is an
   equality row `x_e − v` with no slack; ties, connections and `periodic` stay rows of the NLP;
   `free_initial` makes `x_0` a column. Interval sensitivities skip any direction whose `dθ/dw`
   column is zero (`integrate_interval_along`).
3. **Multipliers** (`ShootingOcp::recover`): kept rows and `w` bounds directly, slack bounds for
   eliminated variables, ζ = ∂L/∂x for fixed copies, and the DAE rows by backward block
   substitution over the intervals. `lambda_`, `z_lower`, `z_upper` now belong to `T` in IMODE 8/9;
   `m._rust_result.costates` gives λᶜ on t_0 … t_N. The simultaneous path reports ζ for fixed
   variables as well (`filter.rs` `fixed_variable_multipliers`).
4. **IMODE 7 BVP** (`shooting.rs` `solve_bvp`, `python.rs` `bvp_plan`): with freed values and pins,
   the NODES = 2 transcription gives a square system (pin, tie/periodic and equality rows plus
   continuity) solved by damped Newton; unequal counts raise `shooting.pins_dof` naming both counts;
   a singular Jacobian (condition estimate > 1e12) fails the solve.
5. **Python and docs**: `RustSolveResult.costates` and `.notes`; manifest, A-46, A-36, `shooting.md`.

## Tests

Commands run in the worktree (Windows, `CARGO_TARGET_DIR` outside the repo, own venv):

```text
cargo fmt --check                                        → clean
cargo clippy --workspace --all-targets -- -D warnings    → clippy exit 0
cargo clippy -p gekko-rs-gekko --features python          → clean (run after steps 3 and 4)
cargo test --workspace                                   → 178 passed, 0 failed, 2 ignored (19 test binaries)
maturin develop && pytest -q tests/python                 → 1543 passed in 419.40s
```

Before the change the Python suite had 1514 passing tests (run after steps 1–3: 1514 passed, 0
failed); the 29 new ones are the pin tests in `tests/python/test_sequential.py`.

New Rust tests: `shooting_ocp.rs` `pinned_terminal_state_lq`, `pinned_rows_and_columns`,
`tie_rows_are_linear_in_multiple_shooting`, `nlp_derivatives_match_central_differences`
(Collocation(3), pins, ties, periodic, freed `x_0`), `multipliers_equal_simultaneous_with_lobatto`,
`periodic_lq_closed_form`, `costates_consistent_with_mu_radau`; `shooting.rs`
`bvp_free_initial_fix_algebraic`, `bvp_dof_mismatch_is_not_square`, `bvp_singular_is_reported`,
`bvp_periodic_with_free_start`; `lower.rs` `shooting_rejects_interior_node_pins`; `transcribe.rs`
`a_tie_of_one_copy_to_itself_is_dropped_with_a_note`.

## Verification

| Check | Result |
|---|---|
| `term_ctl` Radau, closed form 1/‖g‖² = 11.603701 | 11.603701 to 1e-5 with DCOST = 0 (GEKKO's default DCOST 1e-5 gives 11.603726); u to 1e-5, single and multiple |
| Pin multiplier ∂J*/∂v = 23.207403 | `z_lower` of `x_N` to 1e-2 via `m.solve()`, also checked in `pinned_terminal_state_lq` |
| IMODE 7 BVP `mid_alg`, x_0 = 0.5e^{0.4} = 0.745912 | 0.74591235, trajectory to 1e-8, single and multiple |
| IMODE 7 `lobatto` BVP = IMODE 4 collocation | to 1e-8 (0.72, 0.60, 0.50, …) |
| IMODE 8 free `x_0`, data 3e^{−1.3t} | Radau k = 1.3, x_0 = 3 to 1e-6; `lobatto` = IMODE 5 collocation to 1e-8 (k = 1.48465043) |
| IMODE 9 `lobatto` = IMODE 6 collocation (8 probe models) | objective to 1e-6, x to 5e-5, u to 5e-4 (flat objectives): `fv_tie` 0.0818339, `periodic_ctl` 1.424132, `periodic_free0` 1.131750, `mv_fix` 0.372268, `term_mv` 0.336544, `plain` 0.333943, `term_ctl` 13.118777, `state_tie` 0.333944 |
| Multipliers `plain`, IMODE 9 `lobatto` vs IMODE 6 | λ, z_L, z_U match to 1e-6 |
| single = multiple shooting, every probe model | objective to 1e-5 relative, u 1e-4, x 1e-5 |

## Timings (best of 3, NODES = 2, `maturin develop` debug build; release times are lower)

| Model | IMODE 6 | IMODE 9 `lobatto` | IMODE 9 Radau multiple | Radau single |
|---|---|---|---|---|
| term_ctl | 3 ms | 10 ms | 20 ms | 18 ms |
| periodic_ctl | 6 ms | 27 ms | 71 ms | 52 ms |
| periodic_free0 | 6 ms | 26 ms | 69 ms | 59 ms |
| state_tie | 4 ms | 18 ms | 38 ms | 26 ms |
| fv_tie | 3 ms | 19 ms | 39 ms | 39 ms |
| mv_fix | 3 ms | 16 ms | 32 ms | 23 ms |

No before/after benchmark of the seed skipping on the 41-point Phase 8 model: its script is not in
the repository. Skipping only removes integrations.

## Deviations and open items

1. Contract id A-46 instead of A-37 (taken by Phase 9).
2. ζ sign: the code reports ζ = ∂L/∂x (= ∂J*/∂v), the sign that satisfies ∇f + Jᵀλ − z_L + z_U = 0;
   the design's "−∂L/∂x" was a slip (design §11.2).
3. IMODE 7 BVP is a square `ShootingOcp` with its own Newton, not an extension of
   `simulate_shooting`'s continuity Newton (§11.4).
4. **Freed parameters (`m.free(p)`) are not supported in IMODE 7–9.** The design (§3, §4) made them
   decisions/unknowns, but the DAE check counts the freed parameter as a variable without an
   equation and rejects the model before solving ("needs as many equations as variables"). This
   blocks `test_fix_free.py` as IMODE 9. Open; the message should also name the entity.
5. **§9.3 Energy_Dispatch could not be run as IMODE 9**: all its periodic models contain variables
   that only inequalities determine (slacks, ramp variables), so the DAE is not square and
   shooting rejects them (the same pre-existing A-36 limit as above, not a pin issue). The KKT
   border cost of a periodic row is therefore only measured on the probe models (table above).
   `benchmark_jennings_test.py` and `fishing_optimization_test.py` import the corpus's
   `test_runner` and were not run.
6. GEKKO's `periodic()` refuses an FV, so the "FV periodic" test writes the tie by hand.
7. The mutation check by hand (§9.3) was not done.
8. The design files were copied from the untracked files of the main checkout; before merging,
   those untracked originals (`docs/numerical/shooting-pins.md`, the probe JSON and scripts) must be
   removed there or the merge will stop on them.

## Recommended next task

Freed parameters and free algebraic variables under shooting (items 4–5): treat a variable with
no defining equation as a decision held over the interval, which would open Energy_Dispatch and
`test_fix_free.py` to IMODE 9.
