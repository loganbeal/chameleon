# Pins, connections between time points and periodic objects under shooting (IMODE 7–9)

Design note, 2026-12-12. Status: implemented (contract A-46; implementation notes in §11, report
in [docs/development/reports/shooting-pins.md](../development/reports/shooting-pins.md)). Built on
`docs/numerical/shooting.md`, contracts A-20, A-21, A-35, A-36, and `shooting_ocp.rs`.

## 0. Summary

- **Almost all of it falls out of the existing design.** IMODE 8/9 already build the IMODE 5/6
  transcription `T` (NODES = 2), and `transcribe` already applies every pin to `T`. A `Pin::Fix`
  sets equal bounds on a copy. A `Pin::Free` releases a copy's bounds. A `Pin::Equal` (a
  connection between points, or `periodic`) adds an equality row. `ShootingOcp` then:
  - turns a bound on an eliminated variable into a row `x_e(w) − s = 0`;
  - keeps every non-DAE row of `T`, evaluated at the integrated values;
  - takes columns with `lower == upper` out of `w`.

  So a pin becomes one of three things: a terminal or interior equality constraint (a pinned
  state or algebraic value), a removed column (a pinned decision, or a pinned state node in
  multiple shooting), or a linear coupling row. The only blocker was the blanket `shooting.pins`
  rejection in `dae::dae_residual`. The pins never touch the point residual `F`, so that rejection
  belongs in lowering, narrowed to the cases in §7.
- **Three real changes are needed:**
  1. A bound row whose bounds are equal becomes an equality row with no slack (instead of adding a
     fixed slack column).
  2. Multipliers are recovered in terms of `T` (§5), also resolving the zero-multiplier gap for
     models without pins.
  3. IMODE 7 needs a rule for pins that turn the initial value problem into a boundary value
     problem (§4).
- **Reference behavior is simultaneous IMODE 4/5/6 plus closed forms.** Following A-36 ("IMODE 8/9
  solve the IMODE 5/6 problem by shooting"), `integrator lobatto` at NODES = 2 gives the exact same
  NLP as simultaneous IMODE 4/5/6, while adaptive integrators (`radau`, `rk45`) are validated
  against analytical closed forms.
- **The Hessian keeps its structure.** In multiple shooting, every pin either removes a column,
  adds a row that is linear in the node values, or adds a row local to one interval. The
  Lagrangian stays separable per interval, so a block-diagonal (partitioned) BFGS stays valid.
  In single shooting, a pin adds a dense row but no new Hessian pairs, because every eliminated
  value is already treated as nonlinear in its dependencies.

## 1. What the constructs are (GEKKO 1.3.3 → lowered model)

From contracts §7 and A-20/A-21. All of them are `Model::pins`, applied in order by
`transcribe::apply_pin`.

| GEKKO call | String | Lowered | Effect on `T` (NODES = 2) |
|---|---|---|---|
| `m.fix(x, val, pos=k)` | `p(k).n(end).x = val`, `= fixed` | `Pin::Fix{x, Grid(k), Some(val)}` | copy `x_k` gets `lo = hi = val` |
| `m.fix_initial(x, v)` | `p(1).n(1).x = v` | `Pin::Fix{x, Grid(0), v}` | `x_0 = v` (data) |
| `m.fix_final(x, v)` | `p(end).n(end).x = v`, `= fixed` | `Pin::Fix{x, Grid(N), v}` | `x_N` fixed |
| `m.free_initial(x)` | `p(1).n(1).x = calculated` | `Pin::Free{x, Grid(0)}` | `x_0` becomes a decision |
| `m.free(x, pos=k)` / `free_final` | `… = calculated` | `Pin::Free` | releases a fixed copy (a no-op unless it was fixed) |
| `m.free(p)` (Param, no position) | `p = calculated` | parameter becomes a variable at every node | new decisions |
| `Connection(a, b, pos1=i, pos2=j)` | `p(i).n(end).a = p(j).n(end).b` | `Pin::Equal{(a,i),(b,j)}` | row `a_i − b_j = 0` |
| `Connection(f, x, pos2='end')`, `f` an FV | `f = p(end).n(end).x` | `Pin::Equal{(f,All),(x,N)}` | row `f − x_N = 0` |
| `m.periodic(x)` | object `periodic_obj_k`, `x = periodic_obj_k.x` | `Pin::Equal{(x,N),(x,0)}` | row `x_N − x_0 = 0`, with `x_0` still fixed (A-21) |
| `Connection(…, node1=j)` with `1 < j < NODES` | `p(i).n(j).…` | `HorizonPoint::Interior` | an interior collocation node |

IMODE 8/9 build `T` with NODES = 2, so `Interior` points do not exist there (§7).

## 2. Consistency requirements (IMODE 7–9 vs simultaneous IMODE 4–6)

Every pin construct supported in simultaneous collocation (IMODE 4–6) obeys three rules under
shooting (IMODE 7–9):

1. **Same mathematical problem.** IMODE 8/9 solve the IMODE 5/6 NLP by shooting; with
   `integrator lobatto` at NODES = 2, the primal optimum, objective, and multipliers equal
   simultaneous IMODE 5/6 to solver tolerance across MV pins, state pins, algebraic pins,
   cross-time ties, FV-state ties, `free_initial`, and `periodic`.
2. **Never silently ignore pins.** In IMODE 7, data pins update inputs or initial states,
   square structural pins (`n_η == n_r`) are solved as a BVP (§4), and mismatched DOF counts or
   unsupported interior-node pins are rejected before solving (§7).
3. **Consistent multiplier layout.** Multipliers are reported **per row of `T`**, matching the
   simultaneous path's layout rather than the reduced NLP's rows. A fixed MV or state value is a
   removed variable with no row entry, and its sensitivity `∂J*/∂v` is reported in
   `z_lower`/`z_upper` in both paths (§5 step 4).

## 3. IMODE 8/9: formulation per construct

Notation as in `shooting_ocp.rs`. `w` holds the free columns of `T` (decisions, freed `x_0`,
objective slacks; in multiple shooting also the differential states `s_k` at `t_1..t_N`). `θ_k`
is the dependency set of interval `k`. `Φ_k(θ_k)` is the integrated end state.
`D_k = ∂(x_k, z_k, ẋ_k)/∂w` is the eliminated value's sensitivity. In single shooting it is
chained through all earlier intervals. In multiple shooting it is local to `θ_k`.

### 3.1 Fixed values (`Pin::Fix`)

| Target | Single shooting | Multiple shooting |
|---|---|---|
| Decision copy (MV/FV at `t_k`, any `k`) | column removed (`lo == hi` → `x_template`). Inputs read it through `InputSource::Variable` with `col_of = None`. Already works structurally | same |
| Fixed parameter at `t_k` | data: changes `p`. Held from the interval's start as in A-35 | same |
| Differential state at `t_0` (`fix_initial`, `fix(pos=0)`) | data: start value | same |
| Differential state at `t_k`, k ≥ 1 | `x_k` is eliminated → **equality row** `x_k(w) = v` (see 3.4), dense over `θ_1 ∪ … ∪ θ_k` | `s_k` is fixed → not a column. Continuity row k becomes `v − Φ_k(θ_k) = 0`, interval k+1 starts from `v`. No new row |
| Algebraic `z_k`, k ≥ 1 | eliminated → equality row `z_k(w) = v` | eliminated, from interval k → row local to `θ_k` |
| Algebraic `z_0` | `T`'s copy is fixed and enters no row (`dae_rows` start after `t_0`). The value is reported, nothing else. Same as IMODE 5/6 | same |

The multiple-shooting case is the textbook advantage: the pinned node is simply not an unknown.
The start point already reads it from `x_template`, because `initial()` overwrites only state
columns that are in `w`.

### 3.2 Freed values (`Pin::Free`)

- `free_initial` on a differential state: `x_0` becomes a column. `x_dep` already picks it up
  (`col_of[var_grid[i][0]]`), so sensitivities get the identity seed `S(t_0) = [I | 0]` for
  those components. This already works for IMODE 8 estimation of `x_0`.
- `free_initial` on an algebraic variable: the column enters no row of `T` (as in IMODE 5/6),
  and only an objective term can touch it. Mirror `T`. If nothing touches it, take it out of
  `w` at its start value, as `nlp.rs` does for a column with no rows. A free column with no
  gradient and no rows makes the KKT matrix singular without regularization.
- `m.free(p)` on a Param over the whole horizon: it becomes a decision at every grid point.
  **Check:** `OcpLayout::hold_end` must stay `false` for it. It is a parameter, so A-35's
  start-of-interval hold applies, not the MV's end hold. `hold_end` is set from
  `DecisionKind::Piecewise && !linear`, so confirm which `DecisionKind` lowering gives a freed
  Param.
- `free` at `t_k ≥ 1` on a state: a no-op unless an earlier pin fixed it. Pins are applied in
  order, so this is already correct.

### 3.3 Connections between points and `periodic` (`Pin::Equal`)

A kept equality row `a(t_i) − b(t_j) = 0`, evaluated at the integrated `T` point.

| Sides | Single shooting | Multiple shooting |
|---|---|---|
| decision ↔ decision (MV at two points, FV ↔ MV) | linear in `w` | linear in `w` |
| FV ↔ state `x_N` (`Connection(f, x, pos2='end')`) | `x_N(w) − f`: dense, nonlinear | `s_N − f`: **linear**, 2 nonzeros |
| state `x_i` ↔ state `x_j` (`Connection(x, x, pos1=i, pos2=j)`) | `x_i(w) − x_j(w)`: dense over `θ_1..θ_max(i,j)` | `s_i − s_j`: linear, off-band entry |
| `periodic(x)`, x differential, `x_0` fixed | terminal constraint `x_N(w) = x_0` | `s_N = x_0`: a fixed right-hand side, i.e. a bound on `s_N` written as a row |
| `periodic(x)`, `x_0` freed | `x_N(w) − x_0 = 0`, `x_0` a column inside `θ_1` | `s_N − x_0 = 0`: linear, couples the first and last blocks |
| `periodic(z)`, z algebraic | `z_N(w) − z_0`, with `z_0` the fixed copy | `z_N(θ_N) − z_0`: local to interval N |
| `periodic(u)`, MV | `u_N − u_0` linear. Note: with A-36's end hold, `u_0` acts on no interval; it only enters `t_0` objective terms and `DCOST` of `u_1 − u_0` | same |
| `periodic(f)`, FV (one value for the horizon) | the row is `f − f ≡ 0` | same |

**Guard:** when both sides resolve to the same copy (an FV `periodic`, `Connection(x, x)` at one
point), drop the row at lowering and note it in the log. An identically zero equality row is
rank-deficient. The simultaneous path survives it through δ_c regularization, but in shooting
it also feeds a zero row into BFGS's `y` vector. Do this in both paths so they stay identical.

### 3.4 One code change in `ShootingOcp::new`: equal bounds on an eliminated variable

Today every eliminated variable with a finite bound gets `brows.push((e, slack))` with slack
bounds `[l, h]`. For a pinned copy `l == h`, which creates a **fixed slack column**. Change: when
`l == h`, emit an equality row with `c_lo = c_hi = v` and no slack. Record it as
`PinRow { elim: e, value: v }` so §5 can map its multiplier back. `jac_struct` row cols are
`elim_dep[e]`, the same as a bound row. Values come from `D_k`, already computed for bound rows.

### 3.5 Sensitivities

No new sensitivity machinery is needed:

- **Pinned eliminated value** (state or algebraic at `t_k`): the row gradient is the row of
  `∂x_e/∂w` that bound rows already use. In single shooting it is chained
  (`D_k = A_k D_{k−1} + B_k + C_k`). In multiple shooting it is local to `θ_k`.
  Algebraic/derivative values at `t_k` come from interval k's end-point sensitivities (index 1:
  `∂z/∂θ = −F_z⁻¹(F_x ∂x/∂θ + F_θ)`, already done by `integrate_interval`).
- **Tie rows:** the difference of two such rows, or a `w` unit vector.
- **Freed `x_0`:** seed columns of `S(t_0)`; already present.
- **Pinned `s_k` in multiple shooting:** one column fewer. `θ_{k+1}` no longer contains `s_k`,
  so `∂Φ_{k+1}/∂s_k` is computed but unused. Skip those seed directions to save work: `nd`
  fewer sensitivity directions on interval k+1.
- **Consistent `z_0`:** a pin on `z_0` does not enter the integration (A-35's consistent
  initialization ignores `T`'s `z_0` copy). The behavior stays as it is and is documented: the
  reported `z_0` is the pinned or given value, matching simultaneous IMODE 4–6.

The finite-difference check (`nlp_derivatives_match_central_differences`) extends to the new
rows unchanged.

## 4. IMODE 7: pins turn the IVP into a boundary value problem

IMODE 7 has no objective and no degrees of freedom. A pin either changes **data** (handled
directly) or adds an **equation together with an unknown** (a BVP).

**Data pins, always supported:** `Fix` on a parameter or decision copy, on a differential state
at `t_0`, or on an algebraic value at `t_0` (reported only); `Free` at a point that was not
fixed. These just change the inputs or the start state of the existing integration.

**Structural pins** (Fix at `t_k ≥ 1` on a variable, Free at `t_0`, any `Equal` touching a
variable, periodic on a variable) need a square system:

```text
unknowns  η = [freed x_0 components, freed Param copies]        (n_η)
equations r(η) = [pinned x_k / z_k minus value, tie rows]        (n_r)
```

- If `n_η == n_r`: solve `r(η) = 0` by Newton, with the Jacobian from the chained sensitivities
  (single shooting: the classic shooting method). With `shooting multiple`, extend the existing
  continuity Newton in `shooting.rs` with the unknowns `η` and rows `r`. Bounds stay
  checked-not-imposed (A-35). The start is the plain simulation with the given values.
- If `n_η ≠ n_r`: reject before solving with `shooting.pins_dof` and give the counts ("IMODE 7
  needs as many freed values as fixed values and connections: 1 freed, 2 fixed"). This enforces an
  honest zero-DOF check for sequential simulation and never silently ignores pins.
- A singular Newton matrix (for example a pin on a state that the freed values cannot reach) is
  reported as `integration_failed` with the condition estimate. It is not regularized.

**Reference.** Simultaneous IMODE 4 solves the same square `T`. So `integrator lobatto` with
NODES = 2 must equal simultaneous IMODE 4 to 1e-8, and Radau must equal the closed form.

Decided (§10): solve. Rejecting all structural pins would have been less work. Solving the BVP
is about 150 lines in `shooting.rs` and is the natural meaning of shooting.

## 5. Multipliers

The simultaneous path reports `lambda` per row of `T` plus `z_lower` and `z_upper` per variable of
`T`. Shooting therefore reports **`T`'s multipliers**, not the reduced NLP's. Steps after
`solve_nlp`, at the reconstructed point `x = t_point(z*)`:

1. **Kept rows** (inequalities, move limits, reference rows, ℓ₁ rows, tie and periodic rows):
   `λ_T[q] = λ_NLP[i]`, with the same sign convention as `ModelNlp`, since they are the same
   functions of the same values.
2. **Bounds of `w` columns:** `z_L` and `z_U` from the NLP directly.
3. **Bounds of eliminated variables** (bound rows `x_e − s = 0`): `T`'s `z_L`/`z_U` of `x_e` are
   the NLP's bound multipliers of the slack `s`. Stationarity in `s` gives `λ_b = z_U(s) − z_L(s)`.
4. **Pin rows** (§3.4) and **fixed columns** (pinned decisions, pinned `s_k`): `T` has no row for
   them, because `nlp.rs` removes fixed variables. Report `ζ = ∂L_T/∂x` at that copy, split by
   sign into `z_lower`/`z_upper` (see §11 item 2 for the sign convention). Decided (§10): report
   them in both paths. Reporting `ζ` gives the sensitivity of the objective to the pinned value
   (`∂J*/∂v`), and computing the same post-hoc gradient in the simultaneous path keeps the two
   paths consistent.
5. **DAE rows** (`dae_rows`, replaced by integration): solve `T`'s stationarity on the columns
   `V` that the integration determines (every variable copy and derivative at `t_1..t_N`):

   ```text
   J_{D,V}ᵀ μ = −( ∇_V f + J_{K,V}ᵀ λ_K − z_V )
   ```

   `|D| = (nv + nd)·N = |V|`: collocation rows `nd·N` plus equation copies `nv·N`, against
   variables `nv·N` plus derivatives `nd·N`. `J_{D,V}` is block lower-bidiagonal in time: the
   rows of interval k touch `V_k` and `x_{k−1} ∈ V_{k−1}`. So `J_{D,V}ᵀ` is solved by **backward
   block substitution**, k = N … 1, one `(nv+nd)²` LU per interval of `∂(colloc_k, F_k)/∂(x_k,
   z_k, ẋ_k)`. That block is nonsingular for index-1 models with h > 0. This is the discrete
   adjoint sweep. It costs one Jacobian of `T` and N small factorizations, which is negligible
   beside the integration.
   - With `integrator lobatto` and NODES = 2, the shooting NLP is `T` with `V` eliminated. The
     recovered `(λ_K, μ, z)` then satisfy `T`'s KKT conditions exactly and equal the
     simultaneous IMODE 5/6 multipliers.
   - With Radau/RK45, the point satisfies the exact dynamics, not `T`'s NODES = 2 rows, so the
     `T` KKT system has an O(h) residual on the `w` columns. Report it as `dual_infeasibility`.
     `μ` is then the consistent costate estimate in `T`'s row layout. As a
     cross-check, also return the integrator-consistent costates: the continuity multipliers
     `λ^c_k` (multiple shooting), or the discrete adjoint
     `λ^c_k = A_{k+1}ᵀ λ^c_{k+1} + ∂(σf + λ_Kᵀc_K)/∂x_k` (single shooting, reusing the stored
     `A_k`). Put them in `m._rust_result.costates`; they are the exact multipliers of the problem
     actually solved.

`solve_shooting` populates multipliers via steps 1–5 and sets `dual_infeasibility` from step 5's
residual.

## 6. Hessian structure

Current scheme (`8deb07b`): a damped BFGS that is dense on `nl_cols`, the columns where the
Lagrangian can be nonlinear. `nl_cols` comes from `T`'s Hessian pattern mapped through
`elim_dep`, plus `elim_dep × elim_dep` for every eliminated value.

| Construct | Single shooting | Multiple shooting |
|---|---|---|
| Fix on a decision / `s_k` | removes a column from `nl_cols` | removes a column. The interval block shrinks |
| Fix on eliminated `x_k`/`z_k` | equality row; `λ∇²x_k(w)` is already covered by `elim_dep × elim_dep`. **No new pairs** | algebraic: local to `θ_k`, already in the block. Differential: no row at all |
| Free `x_0` | adds a column coupled to everything (it is in every `θ`) | adds a column in block 1 only |
| Tie / periodic between states | dense row, no new pairs (as above) | **linear row: no Hessian contribution**. Jacobian gets an off-band entry (periodic: the `(s_N, x_0)` corner) |
| Tie touching algebraic values | dense row, no new pairs | `λ(∇²z_i − ∇²z_j)`: each term stays inside its own interval block. No cross-block pairs |
| Tie with an FV | FV is in every `θ` anyway | linear in `f` and `s_k` |

Consequences:

- **Separability survives.** In multiple shooting the Lagrangian Hessian is block-diagonal by
  interval, plus columns that span all intervals (FVs and `x_0`), with every pin kind. The
  partitioned/high-rank block BFGS of Bock & Plitt (1984) is still valid. A pin never forces a
  dense update across intervals. This is the precondition for the block-sparse Hessian listed
  as future work.
- **Curvature.** A terminal equality in single shooting adds `λ∇²x_N(w)`, which is indefinite in
  general. The damped update (Procedure 18.2) keeps B positive definite, so no change is needed.
  The FD Hessian (`hessian fd`) uses the same pattern, so its colouring is unchanged.
- **KKT sparsity.** A periodic or tie row in multiple shooting turns the block-banded KKT matrix
  into banded plus a border. The sparse LDLᵀ (ADR-0016) handles this with one dense row/column
  of fill. Measure it on the Energy_Dispatch models (§7).
- **BFGS start.** Pins make the single-shooting start infeasible (a terminal pin far from the
  simulated end). The filter handles that. For multiple shooting, the pinned node is exact from
  iteration 0.

## 7. Rejections after the change

| Case | Feature id | Why |
|---|---|---|
| `HorizonPoint::Interior` (explicit `node1/node2` with `1 < j < NODES`) in IMODE 7–9 | `shooting.interior_pin` | `T` has NODES = 2; an adaptive integrator has no fixed interior nodes. Possible later with `lobatto`, whose stages are those nodes |
| IMODE 7 structural pins with `n_η ≠ n_r` | `shooting.pins_dof` | §4 |
| Complementarity (pwl of a free input) | `shooting.complementarity` | unchanged |
| MV_TYPE = 1 interior | `conn.position` | already rejected in `transcribe` |

`dae_residual` stops checking `src.pins`. The check moves to lowering, which has the IMODE and
the positions, so `gekko_rust.check(m)` lists these cases before solving.

## 8. Implementation steps (in order)

1. `dae.rs`: drop the `shooting.pins` rejection. In `lower.rs`, add `shooting.interior_pin` for
   IMODE 7–9 and the identical-copy tie guard (§3.3) for every IMODE.
2. `shooting_ocp.rs` `new`: equal-bound eliminated variables become equality rows (§3.4). Skip
   unused seed directions for pinned `s_k` (§3.5).
3. `shooting_ocp.rs` `solve_shooting`: multiplier recovery (§5 steps 1–5) and `dual_infeasibility`.
4. `shooting.rs` (IMODE 7): data pins applied; BVP Newton with square check (§4).
5. Python: `m._rust_result.costates`. Manifest entries `imode.7/8/9` lose "pins rejected" and
   gain the new feature ids. Contracts: A-46 (pins under shooting) and an update to A-36
   (multipliers).

## 9. Test plan

### 9.1 Rust unit tests (`shooting_ocp.rs`, `shooting.rs`)

| Test | Reference |
|---|---|
| `pinned_terminal_state_lq` — `x' = −x + u`, `x_0 = 0`, `fix_final(x, 1)`, `min Σu_k²`, N = 5, h = 0.2, Radau, single and multiple | closed form: `g_k = e^{−(1−t_k)}(1 − e^{−h})`, `u* = g/‖g‖²` = (0.94512, 1.15437, 1.40995, 1.72211, 2.10339), `u_0 = 0`, objective `1/‖g‖² = 11.603701`, pin multiplier `∂J*/∂v = 2/‖g‖² = 23.207403` (checks §5 step 4) |
| `pinned_state_node_multiple_shooting_is_not_a_column` | `w` size drops by `nd`; same solution as single to 1e-6 |
| `pinned_bound_row_has_no_slack` | no fixed slack column in `lo/hi`; row count +1 |
| `tie_and_periodic_linear_in_multiple_shooting` | the Jacobian entries of the tie row are exactly ±1; `nl_cols` unchanged by adding the row |
| `periodic_lq_closed_form` — `x' = −x + u + sin(πt)`, `x(0)` fixed, `periodic(x)`, quadratic objective | exact ZOH matrices (`expm`) → equality-constrained QP solved by its KKT system: objective, u and λ to 1e-8 |
| `periodic_free_initial` | same QP with `x_0` free: `x_0 = x_N`, both closed form |
| `nlp_derivatives_match_central_differences` (extended) | add a pinned state, a state tie, periodic and a freed `x_0`, single and multiple |
| `multipliers_equal_simultaneous_with_lobatto` — every pin model, `lobatto` NODES 2 | `λ_T`, `z_L`, `z_U` = simultaneous IMODE 5/6 multipliers to 1e-6; KKT residual of `T` ≤ 1e-8 |
| `costates_consistent_with_mu_radau` | `λ^c_k` vs the collocation-row `μ` differ by O(h): the ratio for h and h/2 ≈ 2 |
| IMODE 7 `bvp_free_initial_fix_algebraic` — `x' = −x`, `y = x²`, `free_initial(x)`, `fix(y, pos=2, 0.25)` | Radau: `x_0 = 0.5e^{0.4} = 0.745912`, to 1e-8. `lobatto` NODES 2 = simultaneous IMODE 4 (0.72, 0.60, 0.50, …) |
| IMODE 7 `bvp_dof_mismatch_rejected` | `fix_final` without `free_initial` → `shooting.pins_dof` with counts 0/1 |
| IMODE 7 `bvp_singular_reported` | a pin on a state that the freed values cannot reach → `integration_failed` |

### 9.2 Python (`tests/python/test_sequential.py`)

| Test | Reference |
|---|---|
| `test_imode9_pins_lobatto_equal_imode6` (`mv_fix`, `term_mv`, `term_ctl`, `state_tie`, `fv_tie`, `periodic_ctl`, `periodic_free0`) | `lobatto` matches simultaneous IMODE 6 objective and trajectory to 1e-7 |
| `test_imode9_terminal_pin_radau_closed_form` | the closed forms of 9.1 through `m.solve()`, including pin multiplier `z` of `x_N` = 23.207403 (Radau) |
| `test_imode8_free_initial_state` / `test_imode8_free_initial_lobatto_is_imode5` — data `3e^{−1.3t}`, `x_0` guess 1 | Radau: k = 1.3, `x_0` = 3 to 1e-6; `lobatto` matches simultaneous IMODE 5 |
| `test_imode9_multipliers_equal_imode6` | IMODE 9 `lobatto` λ equals simultaneous IMODE 6 λ to 1e-6 |
| `test_single_equals_multiple_with_pins` | every model above, 1e-5 |
| `test_interior_pin_rejected` | `Connection(x, y, pos1=2, node1=2)` in IMODE 9 with NODES 3 → `shooting.interior_pin` |
| `test_fv_periodic_row_dropped` | `periodic(f)` on an FV: same result as without it, in IMODE 6 and 9; log mentions the dropped row |

### 9.3 Corpus and performance

- `examples/Energy_Dispatch.ipynb` (4 IMODE 6 models with `periodic`): switch to IMODE 9.
  `lobatto` must equal the simultaneous IMODE 6 solutions. Record Radau versus `lobatto` objectives
  and times for single and multiple shooting, with and without the periodic row, to measure
  §6's KKT border cost.
- `test_fix_free.py`, `benchmark_jennings`, `fishing_optimization` (A-20 models): run as IMODE
  9 with `lobatto`; they must equal their simultaneous IMODE 6 solutions.
- Mutation check by hand (as in Phase 7): flip the sign of the tie-row Jacobian, and drop the
  `x_0` seed; the closed-form and FD tests must fail.

## 10. Decisions (owner, 2026-12-12)

1. IMODE 7 structural pins: **solve the BVP** (§4). Square check, otherwise `shooting.pins_dof`.
2. Pin multipliers (`∂J*/∂v` for fixed values): **report them in both paths** (§5 step 4). The
   simultaneous IMODE 4–6 path gets the same post-hoc gradient so the two paths agree.
3. Interior-node pins: **reject for now** (`shooting.interior_pin`, §7). Support with
   `integrator lobatto` can come later.

## 11. Implementation notes (2026-12-12)

Where the implementation differs from the text above, this section wins.

1. **Contract id.** §8 step 5 originally listed A-37, which Phase 9 already uses (vsum,
   max2/min2/abs2). Pins under shooting are **A-46**; A-36 gained a sentence on multipliers.
2. **Sign of ζ** (§5 step 4). The code reports `ζ = ∇f + Jᵀλ = ∂L_T/∂x` at a fixed copy, split
   as `z_lower = max(ζ, 0)`, `z_upper = max(−ζ, 0)`. That is the sign that makes
   `∇f + Jᵀλ − z_L + z_U = 0` hold, the convention of every other bound multiplier, and it equals
   `∂J*/∂v` (positive 23.207403 for `term_ctl`). The simultaneous IMODE 4–6 path reports the same
   quantity (`filter.rs` `fixed_variable_multipliers`).
3. **Seed skipping** (§3.5) is general: an interval sensitivity direction `θ_k` whose column of
   `dθ/dw` is zero (a pinned `s_k`, a fixed decision, a held input) is not integrated, and its
   sensitivity columns are zero (`integrate_interval_along`).
4. **IMODE 7 BVP** (§4). Instead of extending the multiple-shooting continuity Newton of
   `simulate_shooting`, IMODE 7 with pins builds the NODES = 2 transcription and a *square*
   `ShootingOcp` (`ShootingOcp::new_square`): unknowns are the freed values (and the node states
   in multiple shooting), rows are pin, tie/periodic and other equality rows plus continuity.
   Algebraic values at t_0 are held at their template values during the Newton iteration and made
   consistent afterwards, as in A-35. `solve_bvp` is damped Newton with a dense LU and a 1-norm
   condition estimate; above 1e12 it fails the solve as singular. This reuses the IMODE 8/9 row
   and sensitivity code, so the BVP and the optimization see the same rows. A model with no pins
   keeps the IVP path unchanged.
5. **Freed parameters in IMODE 7** (`m.free(p)`) are not supported: the freed parameter becomes a
   variable of the DAE, which is then not square; the existing DAE check rejects it.
6. **Step-end pins (A-20).** A fix or tie at a grid position applies solely to that grid point's
   variable copy in `T`. Simultaneous IMODE 6 and IMODE 9 `lobatto` agree with each other
   (objective 13.118777 on `term_ctl`, 0.333944 on `state_tie`), and the Radau `term_ctl`
   solution is validated against the analytical closed form.
7. **FV periodic test** (§9.2). GEKKO 1.3.3's `periodic()` raises `TypeError` for an FV, so the
   test writes the same tie by hand, `Connection(f, f, pos1=1, pos2='end')`.
8. **Closed form and DCOST.** GEKKO's default `DCOST = 1e-5` on an MV adds 2.5e-5 to the
   `term_ctl` objective; the closed-form test sets `DCOST = 0`.
9. **Costates** are `λ^c_k` on t_0 … t_N per differential variable, in the sign of the
   collocation-row multipliers of `T` (`costates_consistent_with_mu_radau`: they differ from μ by
   O(h), ratio about 2 between h and h/2).
