# Sequential modes by shooting (IMODE 7, 8, 9) — specification

Status: **Phase 8** (2026-12-10). Done: integrators (§3), IMODE 7 (§4, contracts A-35), IMODE 8
and 9 (§5, A-36). Owner's decision (2026-12-09): IMODE 7–9 are shooting
methods, not collocation; support both single and multiple shooting.

## 1. What GEKKO documents

`imode.rst` lists IMODE 7, 8 and 9 as the sequential counterparts of simulation (4), estimation (5)
and control (6): the model is integrated through time instead of solved on the whole horizon at
once. It names no integrator.

- With `integrator lobatto`, stepping interval by interval with the same Gauss–Lobatto collocation
  (a fixed-step Lobatto IIIA implicit Runge–Kutta method) matches simultaneous IMODE 4/5/6
  collocation values to solver tolerance.
- With adaptive integrators (`radau`, `rk45`), the model is integrated to the specified `rtol`/`atol`
  tolerances directly, eliminating low-order discretization bias.

## 2. The problem

The lowered model (before transcription) is a DAE

```text
F(ẋ, x, z, p(t), u(t)) = 0,   x(t_0) = x_0
```

with differential variables x (those under `dt()`), algebraic variables z, fixed parameters p and
decisions u (FV/MV with STATUS = 1 in IMODE 8/9). Requirements: F is square in (ẋ, z) and
∂F/∂(ẋ, z) is nonsingular along the solution (index 1). A singular iteration matrix is reported
as `integrator_failed` with the time it happened, not worked around.

Inputs are piecewise as in the simultaneous path (A-15): on [t_{k−1}, t_k] a parameter holds its
value from t_{k−1} inside the interval and an MV is constant over the interval with its value at
t_k (GEKKO's zero-order hold, A-18). Initial algebraic values come from a consistent-initialization
solve of F at t_0 with x fixed.

## 3. Integrators (`gekko_rs_solvers::integrate`)

One residual F compiled once (the model with `Deriv(v)` replaced by a variable `v'`), with exact
Jacobians ∂F/∂ẋ, ∂F/∂x, ∂F/∂z from the existing tape (no finite differences).

| Name | Method | Steps | Use |
|---|---|---|---|
| `radau` (default) | Radau IIA, 3 stages, order 5, stiffly accurate, L-stable | adaptive (embedded error estimate) | stiff ODEs and index-1 DAEs |
| `rk45` | Dormand–Prince 5(4), explicit; each stage solves F for (ẋ, z) by Newton | adaptive | non-stiff models |
| `lobatto` | Lobatto IIIA with NODES stages, one step per grid interval | fixed (the grid) | matches simultaneous IMODE 4/5/6 collocation values exactly |

Error control: weighted RMS norm, `rtol = 1e-8`, `atol = 1e-10` by default (an option). Steps land
on every grid point t_k (output points and input switch points). Newton on the stage equations
uses the exact Jacobian, refactored when convergence is slow (Hairer & Wanner, *Solving ODEs II*,
§IV.8). Variable bounds and inequality equations are not enforced inside the integrator: they are
checked at the grid points, and a violation beyond tolerance is reported (IMODE 7) or becomes an
NLP constraint (IMODE 8/9, §5).

References: E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II*, Springer 1996
(Radau IIA, §IV.5–IV.8; DAEs §VI); J. R. Dormand, P. J. Prince, J. Comput. Appl. Math. 6 (1980)
19–26; Lobatto IIIA tableau: Hairer & Wanner II, §IV.5.

## 4. IMODE 7 (simulation)

- **Single shooting** (default): integrate from t_0 to t_N; the values at the grid points are the
  answer.
- **Multiple shooting**: the states at every grid point are unknowns s_k; each interval is
  integrated from s_{k−1} independently and the continuity conditions s_k − Φ_k(s_{k−1}) = 0 are
  solved by Newton with the interval sensitivities. Same answer to tolerance; more robust for
  unstable dynamics.

## 5. IMODE 8 and 9 (estimation and control)

Implemented in `gekko_rs_solvers::shooting_ocp` (contracts A-36). IMODE 8 and 9 build the IMODE 5
and 6 problem `T` with NODES = 2: one copy of every variable per grid point, so the objective,
set-point, move-cost, measurement and bound terms of IMODE 5/6 (estimation.md,
mpc-option-semantics.md) are written on the grid-point values. The rows of `T` that discretize
the model (`Transcription::dae_rows`: collocation rows and the copies of the model's equality
equations) are replaced by integration; every other row of `T` (model inequalities, move limits,
reference trajectories, ℓ₁ dead-band rows) stays a row of the shooting NLP, evaluated at the
integrated values.

- **Single shooting** (`shooting single`): NLP variables are the free variables of `T` other than
  the copies of the original variables at `t_1 … t_N` and of their derivatives (so the decisions,
  free values at `t_0` and the objective's own slacks). The eliminated values come from one
  integration; a finite bound on one becomes a row `y − s = 0` with a bounded slack.
- **Multiple shooting** (default for IMODE 8/9): the differential states at `t_1 … t_N` stay NLP
  variables (with their bounds) and every interval starts from its own start state, with
  continuity rows `x_k − Φ_k(x_{k−1}, u_{k−1}, u_k) = 0`. Algebraic values and derivatives at
  `t_k` come from interval `k`. The start point takes the states from one single-shooting sweep.
- **Inputs.** A piecewise decision (an MV with STATUS = 1, MV_TYPE = 0) is held over the interval
  it ends: `u_k` acts on `(t_{k−1}, t_k]`, matching GEKKO's MV semantics and NODES = 2 collocation.
  Fixed parameters are held from the interval's start as in IMODE 7 (A-35); MV_TYPE
  = 1 decisions move linearly. `integrator lobatto` keeps A-15 instead, so it solves exactly the
  IMODE 5/6 NLP with NODES = the user's value inside each step.

Derivatives: forward sensitivities of the discretized integrator (internal numerical
differentiation; Bock 1981), the exact derivatives of the computed map, chained across intervals
for single shooting. Hessian, single shooting (`hessian bfgs`, default; in multiple shooting the
default is the structured Hessian of §5.3, and this one is `hessian bfgs-dense`): damped BFGS of the Lagrangian (Nocedal &
Wright Procedure 18.2, Shanno–Phua initial scaling), restarted on entering or leaving
restoration, dense only on the columns where the Lagrangian can be nonlinear. Those come from the
structural pattern: T's Hessian pattern, with each eliminated variable standing for the columns
it depends on, plus each eliminated variable's own dependencies. ℓ₁ slacks, reference-trajectory
and other columns that enter only linearly get no Hessian entries, so the KKT matrix stays
sparse. `hessian fd`: forward differences of the exact Lagrangian gradient along column groups of
that pattern (Curtis, Powell & Reid 1974), step √rtol relative. The filter method is unchanged
(`filter::solve_nlp`, a generic entry). The multipliers of T and the costates are recovered
after the solve ([shooting-pins.md](shooting-pins.md) §5, A-46).

Speed (41-point IMODE 9 example with dead band, DMAX and TAU, two states; `test_sequential.py`
models are too small to time). Profiling showed that integration and sensitivities took 0.25 s of
the 4 s; the rest was the KKT factorization with a dense Hessian over all 280 free columns.

| Method | dense BFGS (all columns) | BFGS on nonlinear columns | `hessian fd` |
|---|---|---|---|
| multiple shooting, Radau | 4.0 s (102 it.) | 0.63 s (104 it.) | 1.3 s (101 it.) |
| single shooting, Radau | 1.0 s (114 it.) | 0.30 s (108 it.) | 5.9 s (103 it.) |
| multiple shooting, `lobatto` | 4.2 s | 0.44 s | — |

The same objective (5511.43315; `lobatto` 5506.89327 = IMODE 6) is reached in every column. The
iteration count is set by the barrier method rather than by the Hessian (IMODE 6 also needs 106),
so an exact Hessian does not pay for its extra integrations. IMODE 6 takes 0.03 s.

### 5.3 Structured Hessian in multiple shooting

The table above is for 41 points. At 501 points (`benchmark_jennings`, 4001 columns, 1999 of them
nonlinear), the dense BFGS block has 1,999,000 entries. A profile in a release build put 359.7 s
of a 359.8 s multiple-shooting solve in the interior-point method, which means KKT assembly and
factorization. Integration with sensitivities took 0.47 s and the BFGS update 0.2 s. So in
multiple shooting `hessian bfgs` (the default) now builds a Hessian with the problem's own
sparsity. The dense BFGS stays available as `hessian bfgs-dense`. Single shooting keeps the dense
BFGS: there every eliminated variable depends on all earlier decisions, so no interval structure
exists to exploit.

**Splitting the Hessian.** Write `x(w)` for the variables of `T` as functions of the NLP columns.
A column stands for itself; an eliminated variable is integrated from its interval's columns
`θ_k`. Let `Φ(x) = σ f(x) + Σ_q λ_q c_q(x)` over the rows of `T` that the NLP keeps, with each
bound row `x_e − s` adding `λ x_e`, and let `μ = ∇_x Φ`. The continuity rows are `s_k − Φ_k(θ_k)`.
Then exactly

    ∇²_w L = Jᵀ ∇²Φ J  +  Σ_e μ_e ∇²x_e(θ_k(e))  +  Σ_j λ_j ∇²Φ_j(θ_k(j)),   J = ∂x/∂w.

- **Model curvature `Jᵀ ∇²Φ J`** is computed exactly. `∇²Φ` is the automatic-differentiation
  Hessian of `T` at `x(w)`, with objective factor `σ` times the objective scale and multiplier `λ`
  on each kept row. The integrator's forward sensitivities give `J`. An entry `(v, v')` of
  `∇²Φ` adds `h J_v J_v'ᵀ` (symmetrized). In multiple shooting `J_v` has at most `|θ_k|` entries,
  so the cost is the number of nonzeros of `∇²Φ` times `|θ_k|²`.
- **Integration curvature** is the sum of element functions
  `E_k(θ_k) = Σ_{e ∈ k} μ_e x_e + Σ_{j ∈ k} λ_j Φ_j`, one per interval, with `μ` and `λ` frozen at
  the current values. Each element is a function of `θ_k` alone, so a partitioned quasi-Newton
  update applies (Griewank & Toint, *Numer. Math.* 39, 1982). Each element keeps a dense matrix
  `B_k` on `θ_k`. It is updated by damped BFGS (Nocedal & Wright Procedure 18.2, Shanno–Phua
  scaling on its first usable step) along `s_k = s|θ_k` with
  `y_k = ∇E_k(new sensitivities) − ∇E_k(old sensitivities)`, both at the current `μ, λ`.
  `B = Σ_k B_k` is assembled by summation, and every `B_k` restarts at `I` when `σ` changes, as the
  dense BFGS does. An element that has seen no curvature yet (`‖y_k‖ ≤ 10⁻¹² ‖s_k‖`, for example
  linear dynamics) contributes nothing until it does.

**Global columns.** An FV, a free `x_0` or an input held across an interval boundary belongs to
the `θ_k` of every interval it acts on. No separate shared block is needed. Overlapping elements
are summed, and each element's BFGS learns only how its own interval's integration curves along
the shared column. The model's coupling through such a column (an objective term in an FV, a row
`x_k u_k`) sits in `Jᵀ ∇²Φ J` and is exact.

**Pattern.** The pattern is the structural pattern of §5 (`∇²Φ`'s pattern mapped through the
columns each variable depends on) plus `θ_k × θ_k` per interval. Each entry couples two columns
of one interval, that is its `θ_k` and the node it ends at. The KKT matrix therefore stays banded,
and its size grows linearly with the horizon.

**Validation** (`shooting_ocp.rs` tests `structured_*`, `partitioned_bfgs_*`):

| Check | Result |
|---|---|
| Linear dynamics, GEKKO's collocation step (no integration curvature), nonlinear objective and kept row `x u ≤ 0.8`, arbitrary `σ` and `λ` | structured Hessian = finite differences of the exact Lagrangian gradient to 1e-5 relative |
| Nonlinear dynamics `x' = −x³ + u`, Radau, four points | every `B_k` symmetric and positive definite (Cholesky) |
| Pattern at 8 and 16 intervals | structured grows ≤ 2.2×, dense ≥ 3.5×; no entry couples two intervals |
| `x' = −x³ + u`, 12 intervals | same optimum as the dense BFGS (objective 1e-7, x 1e-5), fewer iterations |
| Every shooting test (pins, free variables, multipliers, `lobatto` = IMODE 6), now on the default | unchanged results |

The speed numbers are in [reports/shooting-block-hessian.md](../development/reports/shooting-block-hessian.md).

### 5.4 Differenced integration curvature (default in multiple shooting)

The partitioned BFGS of §5.3 assumes that each element can be approximated by a positive definite
matrix. That fails on a singular arc. In the fishing example the Hamiltonian is linear in u, so
each interval's integration curvature is dominated by an x–u cross term (`c U / x²`) and has
almost no u–u curvature. Partitioned BFGS (the lobatto run fails), partitioned SR1 (176
iterations) and the dense BFGS (77 iterations) all trail finite differences of the exact gradient,
which need 18, the same as IMODE 6.

`hessian fd` in multiple shooting therefore keeps the exact model curvature of §5.3 and
differences the integration curvature, element by element:
- With `μ` and `λ` frozen, column `a` of element `k` is
  `(∇E_k(sensitivities at w + h e_c) − ∇E_k(sensitivities at w)) / h`, with `c` the `a`-th column
  of `θ_k`.
- Columns are grouped so that no element holds two columns of one group, and each group costs one
  integration with sensitivities. Elements depend only on their own `θ_k`, so a column shared by
  many intervals (an FV, `k` in an estimation) is perturbed in all of them at once.
- That needs at most `max |θ_k|` groups. The global differences of `hessian fd` in single shooting
  need one group per column once a column spans the horizon, which made jennings take more than
  600 s with them.
- The step is `√rtol` relative, backward at an upper bound or when the forward point cannot be
  integrated.
- The two halves are symmetrized.

Each Hessian costs about `max |θ_k|` integrations with sensitivities. On jennings that is 2.3 s
against 0.6 s for the BFGS, so this method is the retry of §5.6, not the first choice.

Validation (`shooting_ocp.rs`): `structured_differences_match_global_differences` checks that
this method equals the global finite-difference Hessian to 1e-4 relative (cubic dynamics, and a
rate `k` spanning the horizon), with at most `max |θ_k|` groups against at least twice as many
for the global ones. The corpus timings are in
[reports/shooting-failures.md](../development/reports/shooting-failures.md).

### 5.5 Start point

Two starts are used for the node states:
- **Sweep** (with the BFGS Hessians): one single-shooting sweep of the guesses gives the node
  states, so the continuity rows start satisfied. The BFGS needs it. From the guesses it took
  43 iterations on jennings against 13, and it failed on fishing and Energy_Dispatch #3.
- **Guesses** (with `hessian fd`): every column starts at its guess, which is where the
  simultaneous method starts. The continuity rows start violated and the method resolves them,
  as IMODE 6 resolves its collocation rows.

The sweep follows the guess wherever it leads. In fishing, the guess u = 1 runs the stock to
x = 0 at t = 8.33, where `c/x` is singular: Radau aborts there, and the collocation step starts
next to it. The start from the guesses never visits that point. Single shooting has no node
states and always integrates from the guesses.

### 5.6 The default: BFGS, retried with differences

With no `hessian` option, multiple shooting:
1. Solves with §5.3 from the sweep.
2. If that solve does not end in success, solves again with §5.4 from the guesses, from scratch,
   with the full iteration limit. A failure is any status that is not a success, or an error
   such as a sweep that cannot be integrated.

The answer is the second solve's. The message says that the BFGS solve was retried and why. The
integrator dict reports:
- `hessian`: `bfgs` or `fd`, the Hessian that produced the answer;
- `switched`;
- `first_iterations` and `first_secs` of the failed solve. Its time is included in `total_secs`.

Design choices:
- **A retry from scratch, not a switch in place.** A switch would keep the iterate and the
  multipliers, but the failed runs end where the iterate is the problem: fishing ends next to its
  singular start, and Energy_Dispatch #3 ends with μ at 1e-6 and a dual infeasibility of 3e3. A
  retry also needs the other start (§5.5), which a switch cannot change. It reuses two complete
  solves and adds no state to the filter method.
- **The trigger is the solve's own failure, not a stall heuristic.** On the corpus, every healthy
  run converges with the BFGS (jennings, Energy_Dispatch #1, the 41-point control,
  test_fix_free, Energy_Dispatch #2, Energy_Dispatch #3 with lobatto), and every failure ends in
  a failure status. There is nothing to tune, so the trigger cannot fire on a healthy run.

The cost is the wasted first solve on failures:
- fishing with lobatto: 1.1 s of 250 BFGS iterations before the 0.15 s retry;
- Energy_Dispatch #3 with Radau: 15 s before about 100 s.

Since the elastic form of product inequalities ([complementarity.md](complementarity.md),
"Product inequalities"), Energy_Dispatch #3 converges with the BFGS under both integrators
(lobatto: IMODE 6's objective in 65 iterations; Radau: 91 iterations, no retry), so the retry no
longer fires there.

`hessian bfgs` never retries; `hessian fd` always differences. Neither changes the answer of a
run that converges.

Validation (`tests/python/test_sequential.py`, `shooting_ocp.rs` tests):

| Check | Result |
|---|---|
| IMODE 8, data `exp(−1.3 t)`, Radau or RK45, single or multiple | k = 1.3 to 1e-6 (eliminating implicit Euler bias of 1.4847 at NODES = 2) |
| IMODE 8 `lobatto` | matches simultaneous IMODE 5 `k` to 1e-9 |
| IMODE 9 `lobatto` | matches simultaneous IMODE 6 solution to 1e-6 (objective 31.6392) |
| IMODE 9 Radau | trajectory = closed form to 1e-8; finite-difference gradient of the `T` objective through the exact solution ≤ 1e-5 at interior moves, pushing against the bound at the others |
| single vs multiple | same solution to 1e-5 |

## 6. Selection and disclosure

`m.solver_options` accepts these Rust-path options (any other string stays rejected):

- `shooting single` or `shooting multiple`;
- `integrator radau|rk45|lobatto`;
- `integrator_rtol <x>` and `integrator_atol <x>`;
- the Hessian (IMODE 8/9):
  - with no option, §5.6 in multiple shooting and the dense BFGS in single shooting;
  - `hessian fd`: §5.4 in multiple shooting, global differences in single;
  - `hessian bfgs`: §5.3 in multiple shooting, the dense BFGS in single;
  - `hessian bfgs-dense`: the dense BFGS in both.

The method, the integrator, its step count and rejected steps are written to the solve log and to
`m._rust_result`. `m._rust_result.integrator` also says where the time went (`integrate_secs`,
`hessian_secs`, `total_secs`) and how big the NLP was (`n_cols`, `n_nonlinear`, `hess_nnz`,
`jac_nnz`).

## 7. Acceptance tests

1. Integrators: closed forms (linear decay, harmonic oscillator, a time-varying input), observed
   order of convergence (5 for Radau IIA, 5 for DP45), a stiff problem (Robertson) against
   published values, and an index-1 DAE with a known solution.
2. `lobatto` reproduces simultaneous IMODE 4 collocation values to 1e-8.
3. IMODE 7 `radau` agrees with the closed form to rtol; single and multiple shooting agree.
4. Sensitivities against central finite differences.
5. IMODE 8/9: on the benchmark and corpus IMODE 5/6 models, `lobatto` matches simultaneous
   IMODE 5/6 to solver tolerance and adaptive integrators match within the discretization
   difference; single and multiple shooting agree.
6. Pins, periodic objects and connections between time points: see
   [shooting-pins.md](shooting-pins.md) (A-46); pins at interior collocation nodes and IMODE 7
   problems whose freed and fixed counts differ are rejected before solving. Index-2 or higher
   systems report `integrator_failed`.

## 8. Free variables (A-47)

A variable that no equality determines makes the DAE `F(ẋ, x, z, p) = 0` non-square: a Param
freed with `m.free(p)` (lowering makes it a variable at every node, A-20), or a `Var` that only
bounds or inequalities limit (Energy_Dispatch's slacks `s_in`, `s_out`, and the elastic slots of
product inequalities, complementarity.md). The simultaneous modes
treat such a variable as a free column at every node; shooting needs to know which values the
integration computes and which it is given.

**Which variables are free.** `dae::free_variables` builds the bipartite graph of the equalities
against the unknowns of a point (the derivative of every differential variable, every algebraic
variable; an equality depends on what its expression reaches, intermediates included) and finds
a maximum matching by augmenting paths (Duff 1981), trying derivatives first and then algebraic
variables in declaration order. Every equality and every derivative must be matched, otherwise
the model is structurally singular and is rejected (`InvalidModel`, naming the derivative);
the algebraic variables left unmatched are free. With as many equalities as variables nothing
changes (no matching is run). When several choices are possible (`store = g − d + s_in`,
`recover = d − g + s_out`, `g − d = s_out − s_in`), the matching keeps the earlier-declared
variables determined. With `lobatto` every choice gives the same problem (`T`); with an adaptive
integrator the choice decides which value is held constant over a step and which follows the
state inside it, so the answer can depend on the declaration order. The chosen variables are
deterministic and listed in the error of IMODE 7.

**How they enter the integration.** The free variables move from block `S` to the end of block
`P` of the point residual (after the parameters), so the integrator treats them as inputs. In
IMODE 8/9 their copies at the grid points are columns of `w`, with their bounds, and each is
**held over the interval it ends**, `v_k` on `(t_{k−1}, t_k]`, as an MV (A-36). This is the
choice consistent with `T` at NODES = 2: there the equations at `t_k` use `v_k` and nothing at
`t_0` uses `v_0`, and the inequalities and objective terms at `t_k` then constrain the value that
acted over the step ending at `t_k`. Holding from the interval start (A-35's rule for fixed
parameters) would make `v_0` act on the first step and `v_N` on nothing, a different problem
from `T`. A freed Param is held the same way, for the same reason: lowering has already made it
a variable. `integrator lobatto` keeps A-15 and so solves `T` itself (= IMODE 5/6).

**IMODE 7** has no degrees of freedom: a free variable has no value to integrate with, so it
is rejected before solving (`shooting.free_variable`, naming the variables), matching GEKKO's
zero-DOF rule for sequential simulation. (Our IMODE 4 solves the underdetermined collocation system
for some point; IMODE 7 does not imitate that.)

**Tests.** `dae.rs`: matching on the Energy_Dispatch storage structure (frees `s_out`), a free
input in block `P`, structurally singular and over-determined models rejected.
`shooting_ocp.rs` `free_variables_are_held_decisions`: `lobatto` = the simultaneous solution and
multipliers; Radau trajectory = the exact zero-order-hold solution with `v_k` on
`(t_{k−1}, t_k]`. `test_sequential.py`: inequality-bounded, bounded and freed-Param inputs,
`lobatto` = IMODE 6 to 1e-7 and the same answer as the equivalent MV with DCOST = 0 for Radau,
single and multiple shooting; IMODE 8 with a freed rate parameter recovers k = 1.3 on every
interval from exact data and `lobatto` = IMODE 5; IMODE 7 rejection.

**Start of free variables.** Which variable is free is a structural choice made in declaration
order, so the guess of the freed variable decides where the others start. In Energy_Dispatch
(second model) the matching frees the CV `err`. Holding `err` at its guess 0 forces
`s_out = −(d − g − r)/(1 − η)`, so store and recover start near 70 and `store·recover ≤ 0` is
violated by 5e3. That run needed more than 250 iterations.

The free columns therefore start by Gauss–Newton on the guesses. The objective is
`Σ ((x_a(w) − x̂_a)/max(1, |x̂_a|))²` over the eliminated algebraic variables `x_a` with guesses
`x̂_a`, using at most three steps, each clamped to the bounds and solved by dense LDLᵀ with a
1e-10 relative shift. The start is skipped when the guesses cannot be integrated or the system
exceeds the dense size. For linear algebraic relations one step finds the point that meets the
guesses best, whichever variable was freed. Energy_Dispatch #2 then converges in 121 iterations
with the BFGS and 91 with differences, at IMODE 6's objective (`test_imode9_free_variable_start_meets_the_guesses`).
