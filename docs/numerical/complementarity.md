# Complementarity conditions and the segment form of pwl

**Status:** implemented 2026-12-08 for GEKKO `pwl` objects whose input the solver can move
(contracts A-32). Code: `Model::complementarity` and `ModelBuilder::complementarity`
(gekko-rs-core), the penalty loop in `gekko_rs_solvers::filter::solve`, `pwl_segments` in
gekko-rs-gekko's `lower.rs`. Tests: `crates/gekko-rs-solvers/tests/complementarity.rs`,
`tests/python/test_splines.py`.

## Why

The exact interpolant y = L(x) has a kink at every break point. When an optimum sits on a kink
(minimizing a convex piece, an LP-like cost curve) there is no KKT point and a smooth
interior-point method never converges: before this change such solves ended at the iteration
limit. Optima at break points are common in pwl models, so this was not useful behaviour.

## Segment form

Data x_0 < … < x_{n−1}, K = n − 1 segments of length L_k and slope m_k:

```text
x = x_0 + Σ L_k u_k,        y = y_0 + Σ m_k L_k u_k
u_0 ≤ 1,   0 ≤ u_k ≤ 1  (0 < k < K−1),   u_{K−1} ≥ 0
(1 − u_k) · u_{k+1} = 0     (k = 0 … K−2)
```

The conditions fill the segments in order (u_{k+1} > 0 only once u_k = 1), so (x, y) is a point
of the interpolant; u_0 < 0 and u_{K−1} > 1 continue the end segments outside the data, which
is GEKKO's extrapolation (A-32). A break point is now a bound of a u variable, so a kink
optimum is an ordinary active bound. With two data points the function is linear and needs no
condition. A pwl whose input is a constant or a fixed parameter keeps the exact table
(`Table::PiecewiseLinear`): there is nothing to optimize and the table is cheaper.

Without the conditions the form is the convex relaxation of L; it is exact by itself only when
the optimization pushes y along a convex L (minimized) or a concave L (maximized), which the
lowering cannot know in general, so the conditions are always added.

## max2, min2 and abs2

GEKKO's `max`, `min` and `abs` objects (contracts A-37) use the same conditions on two slacks
s1, s2 ≥ 0 with s1 · s2 = 0:

```text
max:  y − x1 = s1,  y − x2 = s2          min:  x1 − y = s1,  x2 − y = s2
abs:  x = s1 − s2,  y = s1 + s2
```

One slack is zero, so y is the larger input, the smaller one or |x|, and the kink is a bound of
a slack. Where both slacks vanish (equal inputs, abs of 0) the point is biactive: the barrier
keeps s1 · s2 near μ / ρ, so each slack, and the error in y, is of order √(μ / ρ) (measured
6e-4 and 8e-5 before the closed form below). When every input is a constant or a fixed
parameter there is nothing to optimize and the lowering writes the closed form instead,
max = (a + b + |a − b|) / 2, min = (a + b − |a − b|) / 2, |a|, exact at every point. Code:
`expand_ported` in gekko-rs-gekko's `lower.rs`.

## Exact penalty

Each condition a · b = 0 (a, b ≥ 0 by bounds) gets a slot variable w and the constraint
w = a · b (`ModelBuilder::complementarity`). The filter method adds ρ Σ w to the scaled
objective, a linear term with no Hessian contribution, and solves:

1. ρ starts at 10 × the inf-norm of the scaled objective gradient at the start, clamped to
   [10, 1000] (the objective scaling bounds that gradient by 100).
2. After a converged solve, if every |w| ≤ 5e-9 (half the 1e-8 slot tolerance) the answer is
   returned (the message names the final ρ). Otherwise ρ grows tenfold and the next solve starts
   from this answer. The margin matters at a biactive point, where w sits near μ / ρ: at ρ = 10
   and the final μ = 1e-7 of tol = 1e-6 that is exactly 1e-8, and a test at 1e-8 itself was
   decided by the last bit (min2 at p = 15 stopped 2.6e-4 from 15 or went on to 8e-5).
   The margin also makes an ordinary (one-sided) slot, which settles at the barrier floor of
   about μ / ρ ≈ 5e-9, run a second round. That round is warm-started (review O-04, O-05): it
   starts from the previous answer with its multipliers, μ₀ = 1e-5 and a bound push of 1e-9
   instead of μ₀ = 0.1 and 1e-2, and takes about 2 iterations instead of 6 (the x ⊥ y disjunction
   of `tests/review_o.rs`: 19 iterations in all before, 15 now). A warm-started round that fails is
   repeated once from the same point with a cold start.
3. A failed solve (a weight that is too small can leave the penalized problem unbounded) is
   restarted from the original point with ρ tenfold.
4. After 6 weights, or when the iteration or time budget (shared by all rounds) runs out, a
   converged answer whose slots are still above the 1e-8 tolerance is reported as
   `complementarity_failed`, never as a success.

The reported objective and multipliers are those of the model; the penalty is left out. At an
answer the penalty is at most ρ · 1e-8 per slot.

The slot variable has no bounds. With w ≥ 0 as a bound, the barrier keeps w near μ / z_w while
the constraint makes it the product of two factors that are each near μ, so at a point where
both factors vanish (u_k = 1 and u_{k+1} = 0, exactly a break point) the barrier problem has no
consistent solution and the method stalled with a constant dual infeasibility (measured: 250
iterations at μ = 2.5e-9 for `Minimize(1e4·y)`). Unbounded, w is nonnegative through the
factors' bounds and the same solve converges in 34 iterations.

References: M. Anitescu, "On using the elastic mode in nonlinear programming approaches to
mathematical programs with complementarity constraints", SIAM J. Optim. 15 (2005); S. Leyffer,
G. López-Calva, J. Nocedal, "Interior methods for mathematical programs with complementarity
constraints", SIAM J. Optim. 17 (2006) (the penalty form and its update).

## Product inequalities (elastic form)

**Status:** implemented 2026-12-13 for IMODE 5, 6, 8 and 9. Code: `product_row` and
`ELASTIC_IMODES` in gekko-rs-gekko's `lower.rs`, `ModelBuilder::elastic_product`,
`Complementarity::elastic`, `filter::penalty_rounds` (shared by `filter::solve` and
`shooting_ocp::solve_shooting`) and the penalty columns of `ShootingOcp`.

A model can state a complementarity itself, as GEKKO's Energy_Dispatch example does with
`store * recover <= 0`. Where both factors vanish (the storage idle) the row's gradient is zero,
so no constraint qualification holds and the row has no bounded multiplier. An interior-point
method then drives the multipliers up (to 5e4 on Energy_Dispatch #2858d03774f2), and the
termination test, whose dual infeasibility is divided by the mean multiplier (W&B `s_d`), passes
while the objective is still falling. Before this change the IMODE 9 `lobatto` BFGS solve stopped
that way after 483 iterations at 1003.48739, 1.3e-5 relative above IMODE 6 (1003.47422),
although with `lobatto` its NLP is IMODE 6's.

**Which rows.** In IMODE 5, 6, 8 and 9 an inequality whose one side is the literal 0 and whose
other side is a product `a · b` (or its negation), where both factors depend on something the
solver moves (a variable, a derivative or a decision parameter such as an MV) and neither
depends on an integer variable or parameter. GEKKO's `if3`/`max3`/`min3` rows multiply an
integer by an expression; branch and bound owns them, so they are left alone. Steady-state modes
are not changed (see Limits).

**Form.** `a · b ≤ 0` becomes `a · b − w ≤ 0`, `a · b ≥ 0` becomes `a · b + w ≥ 0`, with a slot
`w ≥ 0` (named `equation k.elastic`, starting at 0) and the exact penalty `ρ Σ w` of the
previous section (Anitescu's elastic mode). The row's multiplier is now bounded by ρ (the slot's
stationarity gives `λ + z_w = ρ`), and the penalty loop (start, growth, the 1e-8 slot tolerance,
`complementarity_failed`) is the same. Unlike the `w = a · b` slots, an elastic slot has the
bound `w ≥ 0`: the row is an inequality, so the barrier keeps `w` at about `μ / (ρ − λ)` and the
stall described above for a bounded equality slot does not arise.

**Shooting.** No equality determines an elastic slot, so it is a free variable (A-47, shooting.md
§8): a decision held over the step it ends, with its bound. The shooting NLP adds `ρ Σ w` over
the slot columns to its scaled objective (linear, so the Hessians and the BFGS differences do not
change), the recovered multipliers include it, and `solve_shooting` runs the penalty loop around
each solve (around both solves of the adaptive default). The `w = a · b` slots (pwl, max2, …)
are still rejected in IMODE 7–9.

**Results** (Energy_Dispatch #2858d03774f2, NODES = 2, release build):

| Mode | Before | After |
|---|---|---|
| IMODE 6 | 1003.47421718, 308 it. | 1003.47422408, 91 it. (0.2 s) |
| IMODE 9 lobatto, default (BFGS) | 1003.48738714, 483 it. (4.5 s) | 1003.47422409, 65 it. (0.8 s) |
| IMODE 9 lobatto, `hessian fd` | 1003.47545749, 564 it. (20 s) | 1003.47422447, 63 it. (4.1 s) |
| IMODE 9 Radau, default | BFGS failed, retry 1003.86231844, 454 it. (122 s) | 1003.86231861, 91 it. (3.0 s), no retry |

The other IMODE 6 models with product rows keep their converged objectives
(Energy_Dispatch #42627d00b1ad and #a4847b70160f; gekko_examples #ec4ab8b59e11 and
gekko_18examples #ea89e61e8762, `v * MV <= 0`, objective 2158.12825).
The penalty rounds can add iterations: Energy_Dispatch #42627d00b1ad goes from 103 to 130 in
IMODE 6 (weights 1e2 to 1e4), and the IMODE 9 storage test from 121 to 155.

## Limits

- Product inequalities are put in elastic form only in IMODE 5, 6, 8 and 9. In IMODE 1–3
  the same degeneracy exists, so extending it to steady-state modes is a separate change.
- The penalized problem is nonconvex wherever L is: the answer is a local optimum. Tests
  record where a start leads (for example maximizing on [0, 6] from x = 1.5 stops at the local
  maximum x = 0).
- The interim method refuses models with complementarity conditions
  (`solver.interim_complementarity`).
- Accuracy follows the solver tolerance: the segment-form tests check y against L(x) to 1e-6.

## Validation

| Case | Expected (independent) | Test |
|---|---|---|
| min y, probe data, x ∈ [0, 6], starts 0.5 / 2.5 / 4.5, objective weight 1 and 1e4 | break point (2, 0), closed form | `test_pwl_optimum_at_a_break_point` |
| max y on [0, 6] and on [0, 2.5] | bounds 6 (L = 3.2) and 0 (L = 2) | `test_pwl_optimum_at_a_bound` |
| min (x − 3.2)² + L(x) | x = 2.2, f = 1.4 (stationary point on [2, 3]; kinks give 1.44, 2.04) | `test_pwl_smooth_term_and_kinks` |
| min L for 21 samples of 3 sin x on [0, 10] | the smallest sample, x = 4.5 | `test_pwl_nonconvex_minimum_is_a_data_point` |
| IMODE 6, MV through pwl, min y | u = 2 on every interval | `test_pwl_decision_in_imode6` |
| min −x − 2y, x ⊥ y on [0, 1]², weights 1 and 1e4 | (0, 1), objective −2 | `disjunction_reaches_the_better_edge` |
| x = y = 1 forced | `complementarity_failed` | `a_condition_that_cannot_hold_is_reported` |
| min max(x − 1, 3 − x), starts 0.5 / 2 / 4.5 | x = 2, y = 1 | `test_max2_minimum_on_the_kink` |
| min \|x − 1.5\| + 0.1 x and + 2 x on [−5, 5] | x = 1.5 (kink), x = −5 (bound) | `test_abs2_minimum_on_the_kink`, `test_abs2_slope_past_one_leaves_the_kink` |
| IMODE 6, min Σ \|u − 0.3\|, no move cost | u = 0.3 on every interval | `test_abs2_in_dynamic_optimization` |
| min −x − 2y, x · y ≤ 0 (unsigned) in elastic form, ≤ and ≥ forms | (0, 1), −2 | `elastic_product_reaches_the_better_quadrant` |
| min x + y, x, y ≥ 0, x · y ≤ 0 (biactive optimum) | (0, 0), multipliers ≤ 1e3 | `elastic_product_at_a_biactive_point_has_bounded_multipliers` |
| Energy_Dispatch #2858d03774f2, IMODE 9 lobatto (BFGS and fd) | IMODE 6's objective to 1e-7, < 150 it. | `test_product_inequalities_are_elastic_in_shooting` |
| paths that cross several kinks (review R-22) | closed-form optima inside a segment, ≤ 20 iterations | `test_pwl_path_across_break_points_converges` |
