# Robust interior-point method: filter line search and feasibility restoration

**Status:** implemented (Phase 4, ADR-0007 robust track) · **Code:**
`crates/gekko-rs-solvers/src/{filter.rs,nlp.rs}` · **Default** for `m.solve()` and
`gekko_rs_solvers::solve` (`Algorithm::Filter`). The Phase 3 method
([interior-point.md](interior-point.md)) stays selectable as an oracle (`Algorithm::Interim`,
`gekko_rust.solve(m, algorithm="interim")`); it is never used as a fallback.

**Source:** A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter
line-search algorithm for large-scale nonlinear programming", *Math. Program.* 106 (2006) 25–57
(below "W&B"). Watchdog: R. M. Chamberlain, M. J. D. Powell, C. Lemaréchal, H. C. Pedersen,
"The watchdog technique for forcing convergence in algorithms for constrained optimization",
*Math. Prog. Study* 16 (1982) 1–17. No code was copied from IPOPT or any other solver.

## 1. Problem and interface

Standard form (W&B eq. 1): `min f(z)  s.t.  g(z) = 0,  z_L ≤ z ≤ z_U`. The method runs over the
`Nlp` trait (dimensions, bounds, objective, gradient, residuals, Jacobian and lower-triangle
Lagrangian Hessian as fixed coordinate lists), so it does not depend on where the problem came
from. Two implementations:

- **`ModelNlp`**: a compiled model. Fixed variables (`lower == upper`) are removed; an equality
  row `c(x) = l` becomes `c(x) − l = 0`; an inequality row `l ≤ c(x) ≤ u` gets a slack `s` with
  `c(x) − s = 0`, `l ≤ s ≤ u`, starting at `s = c(x₀)`.
- **`RestorationNlp`**: the restoration problem of §5 built on any other `Nlp`.

## 2. Iteration (W&B Algorithm A)

Unchanged from the interim method ([interior-point.md](interior-point.md) §2–3): starting point
pushed inside the bounds (κ₁ = κ₂ = 1e-2), bound multipliers 1, least-squares λ₀ (discarded if
‖λ₀‖∞ > 1e3), μ₀ = 0.1, the primal-dual system with Σ = V/S, fraction to the boundary for the
primal and bound-multiplier steps, λ ← λ + α dλ, κ_Σ = 1e10 safeguard, and the same scaled
optimality error E₀ ≤ tol (s_max = 100) as the only success test. The barrier update is §2.1.

### 2.1 Barrier parameter update

The default is IPOPT's adaptive strategy (`mu_strategy adaptive`, `fixed_mu_oracle
average_compl`, `adaptive_mu_globalization obj-constr-filter`; Nocedal, Wächter & Waltz, SIAM J.
Optim. 19 (2009) 1674–1693) with Mehrotra's probing oracle (`mu_oracle probing`). APMonitor runs
IPOPT adaptively (its logs show μ jumping from 0.3 to 1.6e-7 in one iteration). With the monotone
rule alone, Bryson–Denham (IMODE 6) needed 180 iterations and two restorations, and stopped at
MAX_ITER once κ_d was added; adaptive takes 29, APMonitor 21 (review N-14).

- **Free mode.** After the KKT matrix is factored, extra solves give the affine step (μ = 0) and
  the centering step (μ = average complementarity ξ̄); the step for μ = σ ξ̄ is their
  combination, and the step actually taken is solved again for the chosen μ.
  - *Probing (default):* σ = min(100, (μ_aff / ξ̄)³), μ_aff the average complementarity after
    the largest affine step that keeps the bounds (fraction to the boundary with τ = 1).
  - *Quality function* (`MuStrategy::AdaptiveQualityFunction`, IPOPT's default oracle): σ
    minimises q(σ) = (1 − α_d)² ‖∇L‖²/n + (1 − α_p)² ‖g‖²/m + ‖(s + α_p Δs)(v + α_d Δv)‖²/n_b,
    with α_p, α_d the fraction-to-boundary steps; σ = 1 is compared with σ = 0.99 to choose the
    side, then a golden-section search (at most 8 sections, relative tolerance 1e-2) on
    [max(1e-6, μ_min/ξ̄), 0.99] or [1, min(100, μ_max/ξ̄)].
  - μ is clipped to [μ_min, μ_max], μ_min = min(1e-11, 0.5 min(tol, 1e-4 s_f)),
    μ_max = 1e3 ξ̄ at the first iterate. τ = max(0.99, 1 − E), E the scaled error. The
    line-search filter is emptied every iteration (IPOPT resets the line search after each
    oracle call); a running watchdog is kept.
- **Progress test.** An iterate makes progress if (f + m, θ + m) is acceptable to the free mode's
  own filter of (f, θ) pairs, m = 1e-5 min(1, E). A progressing iterate is added to it and the
  free mode continues. Otherwise (or after a tiny step) the monotone mode starts with
  μ = 0.8 ξ̄, clipped to [μ_min, μ_max].
- **Monotone mode.** Each iteration first repeats the progress test and returns to the free mode
  if it passes. Otherwise μ is decreased once (κ_μ = 0.2, θ_μ = 1.5, μ ≥ tol/10) when the barrier
  error is ≤ κ_ε μ (κ_ε = 10) or after a tiny step, with τ = max(0.99, 1 − μ). The filter is
  emptied whenever μ changes.
- **Deviations.** The restoration phase always uses the monotone rule (IPOPT would use the
  adaptive one there too when it is set globally). A problem without bounds skips the update.
  If an oracle solve fails, the monotone mode starts. `MuStrategy::Monotone` (Python
  `compiled.solve(mu_strategy="monotone")`) keeps the previous behaviour: the monotone rule
  throughout, with as many decreases per iteration as the error allows.
- **Why probing.** Which oracle APMonitor's IPOPT uses cannot be read from its output. On the
  review's suites (2026-12-15) the two were even on random NLPs (quality function 0 Rust-only
  failures and 4 worse of 200, probing 1 and 5) and on nonconvex MINLPs (7 and 6 worse of 150),
  but probing solved every IMODE 6 reference model and matched APMonitor on every MPC fuzz case,
  while the quality function stopped at MAX_ITER on the Jennings minimum-time benchmark
  (17450 after 250 iterations; probing 50.0000, APMonitor 50.0023) and was 1.2e-4 worse on one
  MPC case.
- **Accuracy at the stop.** The success test is unchanged, but the adaptive path often stops as
  soon as E₀ ≤ tol, so a bound-active variable can sit O(tol) inside its bound where the
  monotone rule (which drove μ to tol/10 first) left it about ten times closer. Tests that
  compared two solves at a tenth of tol were relaxed to tol (review N-14).

The sparse least-squares system [I, Jᵀ; J, −1e-10] for λ₀ (and for the later λ resets) is analyzed
once per run, first with the KKT matrix's elimination order (its pattern is a subset of the KKT
pattern). Ordering its own pattern with minimum degree took 22 s of a 37 s solve on a transcribed
chain model with n + m = 128 400; with the KKT order the solve takes 11–15 s to the same objective
(review O-10). The matrix is quasi-definite, but in floating point the KKT order can eliminate a
constraint row before the variables it couples and meet a pivot of about −1e-10: on
benchmark_jennings_test (IMODE 6) the estimate was then rejected, λ₀ fell back to 0 and the solve
took 91 iterations instead of 23. So an estimate that fails or exceeds 1e3 with the KKT order is
recomputed with the pattern's own minimum-degree order, which is kept for the rest of the run.

## 3. Inertia correction (W&B §3.1) and KKT scaling

Required inertia `(n, m, 0)`. If the matrix is singular, δc = 1e-8 μ^¼ is tried first with δw
unchanged (W&B). Otherwise δw starts at 1e-4 (first time) or max(1e-20, δw_last/3), and grows
×100 (no previous δw) or ×8, up to 1e40 (then `regularization_failed`).

**Deviation 1 (δc keeps pace with δw).** The dense Bunch–Kaufman factorization counts a pivot as
zero when it is below 1e-14 · max|K|. Once δw is large, max|K| ≥ δw, and a δc of 1e-8 μ^¼ (or
even 1) looks like zero, so the matrix "stays singular" and δw grows to 1e40. When zero pivots
persist, δc ← max(min(100 δc, 1), 1e-10 δw).

**Deviation 2 (equilibration on zero pivots).** Barrier terms Σ = v/s reach 1e10 and more near a
bound, which makes valid pivots elsewhere look singular for the same reason. When the unscaled
factorization reports zero pivots, the matrix is refactored after six passes of symmetric Ruiz
equilibration `D K D`. A positive diagonal congruence leaves the inertia unchanged (Sylvester's
law), and solves are mapped back exactly. Scaling is not applied by default because it changes
Bunch–Kaufman's pivot order and destroyed the band structure the dense code exploits: measured
25× slower on chained Rosenbrock n = 1000 (7.2 s vs 0.29 s of factorization).

Both deviations come from `Global_Optimization.ipynb`, where all failures but one ended in
`regularization_failed` before them.

**Solve accuracy (review R-02, S-01; IPOPT `PDFullSpaceSolver`).** Every solve with a factorization
of the right inertia is checked by IPOPT's residual ratio
`‖b − K x‖∞ / (min(‖x‖∞, 1e6 ‖b‖∞) + ‖b‖∞)` against the unscaled `K`, after at least one step of
iterative refinement (`min_refinement_steps` = 1, at most 10, stopping when the ratio no longer
drops). The ratio has no `‖K‖` factor: the earlier normwise backward error divided by `‖K‖∞`, which
the barrier terms (1e8–1e12 near convergence) made so large that a residual the size of `b` passed.
A ratio ≤ 1e-10 (`residual_ratio_max`) is accurate; up to 1e-5 (`residual_ratio_singular`) the step
is accepted as it is; above that the matrix is treated as singular once per iteration (δc, then δw
as above), and if that does not help the step is taken as it is, unless its ratio is still above
1e-2: such a solve is never used, and δw keeps growing. A second-order correction whose solve has
a ratio above 1e-5 is not tried (S-04).

**Stronger pivoting first (review O-03; IPOPT's `IncreaseQuality`).** Before a ratio above 1e-10 is
accepted or perturbed, a sparse factor that is static and kept a multiplier above 1/u (the
zero-pivot policy of ADR-0016 pivots only on zero pivots) is refactored once per iteration with
threshold pivoting on every unstable pivot (`Kkt::increase_quality`), and the solve is repeated.
If the pivoted factor shows a different inertia, the inertia correction goes on from it.

### 3.1 Optional quasi-Newton Hessian approximations (`bfgs.rs`)

By default (`HessianApproximation::Exact`) the KKT matrix uses exact second derivatives from
`Nlp::hessian`. Two derivative-free second-order options avoid evaluating `Nlp::hessian` altogether
(both in the main loop and inside feasibility restoration), using the primal step
`s_k = z_{k+1} − z_k` and Lagrangian gradient difference
`y_k = (∇f(z_{k+1}) + J(z_{k+1})ᵀ λ_{k+1}) − (∇f(z_k) + J(z_k)ᵀ λ_{k+1})` on the leading
`nb = nlp.bfgs_dim()` variables (leaving trailing linear inequality and elastic slacks at exact
zero curvature):

- **Limited-memory BFGS** (`HessianApproximation::LimitedMemory { history }`, default `history = 6`;
  IPOPT `hessian_approximation limited-memory`, `limited_memory_max_history N`): compact
  representation `B_k = σ_k I − W_k M_k⁻¹ W_kᵀ` of R. H. Byrd, J. Nocedal, and R. B. Schnabel,
  *Math. Program.* 63 (1994) 129–156, Theorem 2.2. Each stored pair is normalized by
  `1 / √(s_jᵀ r_j)` so `M_k` stays `O(1)`. Steps with clear positive curvature
  (`sᵀy > 1e-8 ‖s‖ ‖y‖`) enter undamped with Shanno–Phua scaling `σ = clamp(yᵀy / sᵀy, 1e-8, 1e8)`;
  non-positive or near-zero curvature steps use Powell damping against `B_k s` so `B_k ≻ 0` is
  preserved. The KKT system is factored on the diagonal-Hessian base matrix `K_0` (no Hessian
  fill-in) and solved via Sherman–Morrison–Woodbury with the `(2 l) × (2 l)` capacitance matrix
  `C = M_k − W̃ᵀ K_0⁻¹ W̃`; exact inertia is tracked by Haynsworth's formula
  `In(K) = In(K_0) + In(C) − In(M_k)`. Iterative refinement checks the exact residual against
  `K = K_0 − W̃ M_k⁻¹ W̃ᵀ`.
- **Full damped BFGS** (`HessianApproximation::Bfgs`; `hessian_approximation bfgs`): dense
  `nb × nb` damped BFGS (Powell 1978; Nocedal & Wright, Procedure 18.2, with Shanno–Phua initial
  scaling).

Both approximations reset on feasibility-restoration return and watchdog rollback.

### 3.2 Higher-order Halley-family steps (`halley.rs`)

By default (`StepMethod::HalleyShamanskii` + `ThirdOrderSource::Exact` + `HigherOrderGate::Adaptive`,
automatically falling back to first-order-only `ThirdOrderSource::SchnabelFrank` under BFGS/L-BFGS),
the filter solver augments each primal-dual Newton step with a Rational Halley corrector and one
Shamanskii refinement backsolve reusing the already-factored Newton KKT matrix, with automatic
filter-safeguarded fallback to Halley and Newton. Optional configurations include standard Newton
(`StepMethod::Newton`), Chebyshev corrector (`StepMethod::Chebyshev`), Rational Halley
(`StepMethod::Halley`), and Full Matrix / Midpoint Halley (`StepMethod::FullHalley`), paired with
exact directional third-order AD, Schnabel–Frank (1984), limited-memory PSB-HOSU (Welzel 2024), or
finite differences; see [halley.md](halley.md).

## 4. Filter line search (W&B §2.3–2.4)

θ(z) = ‖g(z)‖₁, φ_μ(z) = f(z) − μ Σ ln(bound distances) + κ_d μ Σ (distance to the one finite
bound of a one-sided variable), κ_d = 1e-5 (W&B §3.7, IPOPT `kappa_d`; its gradient also enters
the step and the barrier error, but not the termination test). Without the damping term a
variable that the model leaves flat (an unused variable with `lb` only) doubled every iteration
until the run ended `diverged` (review N-01, 2026-12-15). θ_max = 1e4 max(1, θ₀),
θ_min = 1e-4 max(1, θ₀). The filter holds pairs (θⱼ, φⱼ); a point is acceptable if θ < θ_max
and, for every pair, θ < θⱼ or φ < φⱼ. The filter is emptied whenever μ changes.

Backtracking from α = α_max by halving. A trial point whose barrier objective rises above the
reference by more than 10^(obj_max_inc + max(1, log10|φ|)) with obj_max_inc = 5 is rejected
first (IPOPT `obj_max_inc`; review N-02: without it h-type steps took the objective from 274 to
2.8e34 while θ fell, and the run diverged). A trial point that is acceptable to the filter is
accepted

- as an **f-type** step if θ ≤ θ_min and the switching condition α(−∇φᵀd)^{s_φ} > δ θ^{s_θ}
  holds, by the Armijo test φ_t ≤ φ + η_φ α ∇φᵀd (no filter entry);
- otherwise as an **h-type** step if θ_t ≤ (1 − γ_θ) θ or φ_t ≤ φ − γ_φ θ; then
  ((1 − γ_θ) θ, φ − γ_φ θ) is added to the filter.

Constants: γ_θ = 1e-5, γ_φ = 1e-8, δ = 1, s_θ = 1.1, s_φ = 2.3, η_φ = 1e-4, γ_α = 0.05. When α
falls below α_min of W&B eq. 23 the restoration phase starts (§5). A trial point that cannot be
evaluated (domain error) is treated as rejected.

**Null steps (deviation, found in review O-02 testing).** At a feasible point (θ = 0) α_min of
eq. 23 is 0, and halving went on until the trial point equalled the current one in floating
point, which the Armijo test then accepted because φ + η_φ α ∇φᵀd rounds to φ. On an objective
with noise (an integrated objective, for example) the method then repeated null steps until
MAX_ITER. A trial step with α · max |dzᵢ| / (1 + |zᵢ|) ≤ 10 ε now ends the line search as failed,
like α < α_min.

**Second-order correction (W&B §2.4):** when the first trial is rejected and θ_t ≥ θ, up to four
corrections reuse the factorization, each tested with the same rules and the original α; the
loop stops when θ does not drop by κ_soc = 0.99. After an accepted correction every component
moves along the correction's solution, as in IPOPT's `TrySecondOrderCorrection` (review R-06): λ by
its λ part with the primal step length, and the bound multipliers by the step their
complementarity gives for the corrected primal step, with their own fraction-to-boundary length.

**Tiny steps:** if |dzᵢ| ≤ 10 ε (1 + |zᵢ|) for all i and the primal infeasibility is at most 1e-4,
the step is taken without a line search, and μ is decreased once at the next iteration even if the
barrier problem is not solved to κ_ε μ (IPOPT's `DetectTinyStep` and the `tiny_step_flag` of its
monotone μ update; review S-03). At a larger infeasibility the point may be a local minimizer of the
infeasibility, so the line search and the restoration phase decide. A tiny step taken with μ
already at its floor ends the run (IPOPT's `STOP_AT_TINY_STEP`; review O-01): as `acceptable`,
with the message "search direction became too small", when the primal infeasibility is within
tol, and otherwise as `line_search_failed` (after the acceptable fallback below). Before, such
runs took tiny steps until MAX_ITER (a badly scaled quadratic: 3000 iterations at a correct x).

**Roundoff stall (deviation 4).** When the line search fails (α < α_min) at a point with
primal infeasibility ≤ tol and the step satisfies max |dzᵢ| / (1 + |zᵢ|) ≤ 1e-12, the full step is
taken anyway (outside the restoration phase). At such a point θ and φ change only by rounding, so
no trial can pass the filter, but the multipliers and μ still have to converge. Found on GEKKO's
`test_cstr_sim.py` (IMODE 4, a stiff Arrhenius CSTR): at iteration 6 the primal step was 1.9e-14
relative (8× IPOPT's tiny-step tolerance), θ moved between 5.19e-8 and 5.34e-8 with α, φ did not
change, and the method stopped with `line_search_failed` at complementarity 1.5e-4. With the
fallback it converges in 15 iterations and matches the frozen IPOPT reference to 4.6e-9.

**Soft restoration (deviation 5, not in W&B 2006; IPOPT's documented options
`soft_resto_pderror_reduction_factor` = 0.9999 and `max_soft_resto_iters` = 10).** When the line
search fails outside the restoration phase, before restoration starts, the step with
α = min(α_max, α_dual_max) (damped only by the fraction-to-boundary rule) is tried for primal and
dual variables together. It is taken if it reduces the barrier problem's primal-dual error
(1-norms of ∇L, g and z·v − μ) by the factor 0.9999; at most 10 such steps in a row, and the count
restarts after any step the filter accepts. No filter entry is added. Found on
`Global_Optimization.ipynb` from the start (0, 0, 0), where the inequality's gradient vanishes
and the first steps are cut to ~1e-5: restoration then started at once, moved mostly along x₂
(the largest coefficient of the equality) and ended `locally_infeasible` at the vertex (0, 4, 0).
With the soft steps x₂ shrinks first, restoration starts from there, and the method reaches
(0, 0, 8), f = 936, in 20 iterations, as IPOPT 3.14 does (iteration 2 has the same step length,
7.54e-6, as IPOPT's). Regression test
`soft_restoration_keeps_the_start_at_the_origin_out_of_the_infeasible_vertex`.

On all 65 starts of that notebook the method now ends at the same point as IPOPT 3.14 (MUMPS,
default options, run outside the project as an independent oracle) on 63; on (9, 0, 6) it reaches
f = 936 where IPOPT reaches 951, and on (6, 6, 0) 951 where IPOPT reaches 936. The 10 starts that
end `locally_infeasible` at (0, 4, 0) end there in IPOPT too.

Rechecked 2026-12-12 against APMonitor 1.0.3 itself on the 64 grid starts (local reference
environment, `SOLVER = 1` as the notebook sets it, and `SOLVER = 3`): APOPT fails on 8 starts
and APMonitor's IPOPT 3.14 (MA27) on 8, all of them among Rust's 10 failures; the two others are
(0, 6, 3), which only APMonitor's IPOPT solves, and (6, 9, 3), which only APOPT solves. The
vertex (0, 4, 0) is a strict local minimizer of the violation of x₁² + x₂² + x₃² ≥ 25 on the
simplex 8x₁ + 14x₂ + 7x₃ = 56, x ≥ 0 (‖x‖² = 16 there and decreases along both edges, by
−32/7 and −4 per unit), so a local method started near it can only report local infeasibility.
Which of the starts near it escape depends on the path: APMonitor's IPOPT solves (0, 6, 3) with
MA27 but the MUMPS build above does not, and its log at that start differs from ours from the
second iteration (inertia corrections and step lengths), not by a missing feature (with
`mu_strategy monotone`, `mu_init 0.1` it still solves, in 17 iterations through two
restoration steps). These 10 starts are left as genuine nonconvex failures; a multistart, as
the notebook itself runs, is the remedy.

**Watchdog (deviation 3, not in W&B 2006).** After 10 consecutive shortened steps (α < α_max), the
iterate is saved and up to 3 full steps are taken without checks. As soon as an iterate is
acceptable for the saved one (same filter rules, its α_max, its filter), the method continues
from there; otherwise it goes back to the saved iterate, replaces λ by its least-squares
estimate, and does an ordinary line search. The trigger and length are IPOPT's documented
defaults. The λ reset is ours: on chained Rosenbrock n = 50 from (−1.2, 1, …) the method was
stuck for 990 iterations at steps of 6e-5 with ‖∇L‖∞ ≈ 4900 because λ only moves by α dλ; with the
reset it converges in 121 iterations (the interim method needs 165).

**Objective scaling (W&B §3.8, objective part; IPOPT `nlp_scaling_max_gradient` = 100).** At the
starting point, if ‖∇f‖∞ > 100 the objective is multiplied by s_f = 100/‖∇f‖∞ for the whole solve
(constraints are not scaled). Termination is judged on the unscaled problem: the dual
infeasibility and complementarity enter E₀ divided by s_f, and μ may fall to tol·s_f/10 so that
this is reachable; reported multipliers are unscaled. Found on GEKKO's minimum-time boat example
(`gekko_18examples.ipynb`, IMODE 6, 501 points): Σ p over 500 nodes gives ∂f/∂p = 500 and the
unscaled method ended `locally_infeasible` at the lower bound of p from every start tried; scaled,
it reaches APMonitor's 2158.128 in 39 iterations. Without the unscaled termination, models with
large penalty weights (Bryson–Denham, 1e5 terminal penalties, s_f = 2.5e-4) stopped early at
4.021 instead of 4.00796. Steady-state and IMODE 4 agreement are unchanged. Regression test:
`test_imode6_reaches_the_reference_objective` on that model.

## 5. Feasibility restoration (W&B §3.3)

Started when the line search fails (and the iterate is not already feasible: if ‖g‖∞ ≤ tol the
status is `line_search_failed`, since restoration cannot help). The current (θ, φ) margin pair
is first added to the filter. At the reference point z_R the restoration problem is

```text
min  ρ Σ (pᵣ + nᵣ) + ζ/2 Σ (Dᵢ (zᵢ − z_Rᵢ))²
s.t. g(z) − p + n = 0,  z_L ≤ z ≤ z_U,  p, n ≥ 0
```

with ρ = 1000, ζ = √μ, Dᵢ = min(1, 1/|z_Rᵢ|) (W&B eq. 30), solved by the same method (§2–4)
started at z_R with p, n from W&B eq. 33 (so g − p + n = 0 and pᵣnᵣ-complementarity μ_R),
μ_R = max(μ, ‖g(z_R)‖∞), λ = 0, bound multipliers min(ρ, v) for z and μ_R/p, μ_R/n for p, n.
Restoration does not start a nested restoration: its own line-search failure ends it.

It returns to the original problem at the first restoration iterate whose inner point satisfies
θ(z) ≤ 0.9 θ(z_R) and is acceptable to the original filter (with the original μ). Then λ is the
least-squares estimate (0 if ‖λ‖∞ > 1e3), and the bound multipliers come from the restoration
problem, reset to 1 if their max exceeds 1e3 (IPOPT's `bound_mult_reset_threshold`).

If the restoration problem converges without that happening:

- inner ‖g‖∞ ≤ tol: accept the point, empty the filter and continue;
- otherwise **`locally_infeasible`**: the point minimizes the constraint violation locally. The
  report carries that point and its violation.

Restoration line-search, regularization or divergence failures give **`restoration_failed`**.
Restoration iterations count toward `MAX_ITER` and are marked in the log (`r` after the iteration
number in the `disp=True` table, `restoration` in `m._rust_result.log`).

## 6. Termination statuses

**Square systems (deviation 6).** When the problem has no degree of freedom (as many free
variables and inequality slacks as constraint rows, n = m, as IPOPT's `IsSquareProblem`), its
point is fixed by the equations alone and the objective and multipliers do not change it, so a
line search that fails at a point with primal infeasibility ≤ tol ends `converged` instead of
`line_search_failed` (the usual test E₀ ≤ tol still applies first). Found on `mhe_example.py`'s IMODE 4
call 5: the point was feasible to 2e-10 after two iterations, but a dual infeasibility of 0.16
(barrier terms of variables near their bounds) stayed while the line search rejected primal
steps at rounding level, and the solve ended `line_search_failed`. Regression test:
`test_cycling.py::test_square_simulation_stops_when_feasible` (the frozen call).

**Acceptable level (review R-07; IPOPT's "Solved To Acceptable Level").** An iterate is
acceptable when E₀ ≤ max(1e-6, tol) (IPOPT's absolute default `acceptable_tol` = 1e-6; a multiple
of tol, such as 100 tol, stopped `test_bspline.py` early while it was slowly leaving a saddle
point at RTOL = 1e-6), the
unscaled primal infeasibility ≤ 1e-2 (`acceptable_constr_viol_tol`) and the unscaled
complementarity ≤ 1e-2 (`acceptable_compl_inf_tol`). The method stops with `acceptable` after 15
acceptable iterations in a row (`acceptable_iter`). At GEKKO's default RTOL = 1e-6 that level
equals tol, so the early stop never applies there (intended: see `test_bspline.py` above).

The **fallback point** uses a looser level of its own (review O-02): the last iterate with
E₀ ≤ max(100 tol, 1e-6) and the same infeasibility and complementarity limits (IPOPT's defaults
put `acceptable_tol` 100× above `tol`). A run that later ends in `line_search_failed`,
`restoration_failed`, `regularization_failed`, `diverged`, `linear_solver_failed` or an infeasible
tiny step returns that iterate instead, as `acceptable` (IPOPT's `RestoreAcceptablePoint`). The
level only matters once a run has failed, so it cannot stop a healthy run early. Before this, the
fallback shared the early-stop level and at the default RTOL could never hold. Iterations inside
the restoration phase are never acceptable.

| Status | Meaning | Success |
|---|---|---|
| `converged` | E₀ ≤ tol, or a square system whose line search fails once it is feasible | yes |
| `acceptable` | the acceptable test above held for 15 iterations, the fallback point after a failure, or a tiny step at the μ floor at a feasible point | yes |
| `max_iterations`, `time_limit` | limits | no |
| `locally_infeasible` | restoration converged to an infeasible point (§5) | no |
| `restoration_failed` | restoration could not make progress | no |
| `line_search_failed` | line search failed at a point that is already feasible | no |
| `regularization_failed` | δw > 1e40 | no |
| `diverged` | ‖z‖∞ > 1e20 | no |
| `linear_solver_failed` | KKT too large for the dense solver (n + m > 2000) or solve failed | no |

As before, a failure sets `APPSTATUS = SOLVESTATUS = 0`, leaves GEKKO's values untouched and
raises `SolveError` when `debug ≥ 1`.

## 7. Validation

- `crates/gekko-rs-solvers/tests/known_optima.rs`: the 11 Phase 3 problems with known optima
  (HS 6, 21, 35, 71, Rosenbrock, square systems incl. a singular Jacobian at the start, maximize
  with a fixed variable, transcendental with a parameter, iteration limit, infeasible) run
  against **both** methods; for the filter method the infeasible problem x² + 1 = 0 must end
  `locally_infeasible` at x = 0, the minimizer of |x² + 1|.
- `tests/restoration.rs`: the `Global_Optimization.ipynb` problem, whose local minima and
  locally infeasible vertex are derived by hand in the file: two starts where the interim
  method fails now reach (7, 0, 0), f = 951, and (0, 0, 8), f = 936; a third start reaches the
  vertex (0, 4, 0) and is reported `locally_infeasible` with violation 9.
- Corpus drop-in rate with the independent KKT check, and agreement with the frozen APMonitor
  references: see the [Phase 4 report](../development/reports/phase-4.md).

## 8. Known limitations

- KKT factorization: dense Bunch–Kaufman for n + m ≤ 50, sparse `LDLᵀ` without pivoting above
  (ADR-0007 and its 2026-12-06 amendment).
- Local method: nonconvex problems end at a local optimum, or at a local minimizer of the
  infeasibility (`locally_infeasible`) that a different start may avoid.
- Only the objective is scaled (below); constraints are not, and GEKKO's `SCALING` option is ignored.
- RTOL/OTOL semantics are still assumption A-12.
