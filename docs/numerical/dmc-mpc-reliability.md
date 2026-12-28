# Industrial DMC/MPC Reliability, Tiered Give-Up Order, Domain Protection, and Tape Reductions

**Status:** Merged onto `main` (from `dmc-mpc-reliability`) · **Code:**
`crates/gekko-rs-core/src/{domain_guard.rs,reduce.rs,dmc.rs,model.rs,builder.rs,compile.rs,transcribe.rs}`,
`crates/gekko-rs-autodiff/src/lib.rs`,
`crates/gekko-rs-solvers/src/{tiered.rs,nlp.rs,ipm.rs,filter.rs}`,
`crates/gekko-rs-gekko/src/{raw.rs,lower.rs,python.rs}`,
`python/gekko/gekko.py`, `python/gekko_rust/{__init__.py,model_adapter.py,solve.py}`.

**Provenance (public-domain / textbook algorithms only — no proprietary IP):**

- C. R. Cutler and B. L. Ramaker, "Dynamic Matrix Control — A Computer Control Algorithm",
  *AIChE National Meeting*, Houston, TX (1979).
- C. E. Garcia and A. M. Morshedi, "Quadratic Programming Solution of Dynamic Matrix Control
  (QDMC)", *Chem. Eng. Commun.* 46 (1986) 73–87.
- S. J. Qin and T. A. Badgwell, "A survey of industrial model predictive control technology",
  *Control Engineering Practice* 11 (2003) 733–764.
- P. O. M. Scokaert and J. B. Rawlings, "Feasibility issues in linear model predictive control",
  *AIChE J.* 45 (1999) 1649–1659.
- E. C. Kerrigan and J. M. Maciejowski, "Soft constraints and exact penalty functions in model
  predictive control", *UKACC Control 2000* (2000).
- A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter line-search
  algorithm for large-scale nonlinear programming", *Math. Program.* 106 (2006) 25–57.

---

## 1. Standard Numerical Domain Protection (`domain_guard.rs`)

Interior-point solvers enforce primal variable bounds strictly (`z_L < z < z_U`) at every iterate
via initial bound pushing and the fraction-to-the-boundary rule. Operations whose argument is an
unbounded variable or a compound expression (`log(a - b)`, `sqrt(h1 - h2)`, `asin(u * v)`,
`(x + y)^0.5`, `exp(z)`) lack variable bounds on their argument and can fault with
`DomainEvaluationError` on aggressive Newton steps or bad initial guesses.

### 1.1 Structural Variable-Bound Guards (Default in All Models)

`protect_domains` is enabled by default in `SolveOptions` (`domain_guard: true`, disable with
`domain_guard off` in `m.solver_options`) and runs with zero overhead (`needs_domain_guard` scan)
on polynomial/linear/quadratic models:

| Operation | Domain Requirement | Variable-Bound Guard |
|---|---|---|
| `log(a)`, `log10(a)` | `a > 0` | `a >= 0` (IPM keeps `a > 0` strictly) |
| `sqrt(a)` | `a >= 0` (`a > 0` for finite `sqrt'`) | `a >= 0` |
| `asin(a)`, `acos(a)` | `-1 <= a <= 1` | `-1 <= a <= 1` |
| `a ^ b` (non-integer or variable `b`) | `a >= 0` | `a >= 0` |
| `exp(a)` (overflow/underflow guard) | finite `exp(a)` & balanced barrier | `-300.0 <= a <= 300.0` |
| `sinh(a)`, `cosh(a)` (overflow guard) | finite values & squared products | `-300.0 <= a <= 300.0` |

- **Direct variable operand** (`log(x)`, `sqrt(x)`): tightens `x`'s variable bounds in-place when
  `x` is free and the intersection stays non-empty (`new_lo < new_hi`). Zero extra variables or
  constraints are added.
- **Compound expression operand** (`log(a - b)`, `sqrt(h1 - h2)`): introduces one deduplicated
  auxiliary variable `__dg_k` carrying the merged domain bounds, adds the defining equality
  `__dg_k - expr = 0`, and rewrites the guarded operation to consume `__dg_k`. Nested guarded
  expressions (e.g., `log(sqrt(x - 1) - 0.5)`) are guarded bottom-up in topological arena order.
- **Transparent projection:** Original variable indices (`0..original_vars`) and constraint indices
  (`0..original_constraints`) are preserved verbatim; solver reports truncate guard variables/rows
  before returning and expose `report.domain_guards`.

### 1.2 Variable-Bound Guards vs. Automated Algebraic Manipulation

We also evaluated automated algebraic reformulation:

- **Optional `SqrtReformulation::SmoothAux` (`sqrt_reformulation smooth`):** Replaces `sqrt(expr)`
  with an auxiliary variable `s >= 0` and smooth polynomial equality `s^2 - expr = 0`, eliminating
  the infinite derivative `sqrt'(0) = +inf`. On `min (y - 0.5)^2 + sqrt(y^2)` started right at the
  singular point `y = 0`:
  - Unprotected: immediate `DomainEvaluationError`.
  - Standard `BoundGuard` (default): `Converged` in 70 iterations (`y = 9.81e-5`, `f = 0.25000001`).
  - `SmoothAux`: `Converged` in 25 iterations (`y = 6.85e-6`, `f = 0.25000000`).
- **Why `log` is NOT automatically exponentiated:** Users frequently introduce `log` deliberately
  to linearize multiplicative or Arrhenius relationships (e.g., `log(k) = log(A) - E / (R T)` or
  geometric programs `log(x) + 2 log(y) = c`). Replacing `log` with `exp` destroys that linearity
  and introduces strongly nonconvex exponentials or high-degree monomials. Variable-bound domain
  guards (`g = arg, g >= 0`, keeping `log(g)`) prevent every domain fault while preserving the
  exact algebraic structure the user designed.

---

## 2. Tiered Constraint & Equation Give-Up Order (`tiered.rs`)

Industrial MPC controllers must always return a valid, safe control move even under severe upsets,
model mismatch, or actuator saturation — infeasible solves must never break the MPC loop.

Every constraint in `gekko-rs-core::model::Constraint` carries:

- `priority: Option<u32>` (`None` or `Some(0)` = hard tier 0; `Some(k)` with `k >= 1` = soft
  priority tier `k`, smaller = higher priority, larger = released first).
- `priority_weight: f64` (relative violation weight within the same priority tier).
- `role: ConstraintRole` classifying structural provenance so solver recovery never breaks physics
  or numerical safety:
  - **Immutable (never released):** `DomainGuard` (automatic `log`/`sqrt`/`exp` guards),
    `Collocation` (orthogonal collocation discretization), `MoveLimit` (`DMAX` actuator rate limits).
  - **Releasable (in escalation order):** `User` / `ControlLimit` inequalities → `User` algebraic
    equalities → `Dynamics` (ODEs, last resort under `AllExceptImmutable` only).

### 2.1 Declaring Give-Up Priority on Equations and CVs

- **Python / GEKKO equations:** `m.Equation(eq, tier=2, weight=1.0)` or
  `m.Equations([...], tier=[1, 2, 3])` (applies to both steady-state and dynamic collocated modes,
  replicating the tier across horizon nodes).
- **Python / GEKKO CVs:** `cv.TIER = k` (`k >= 1`) lifts `cv.LOWER` / `cv.UPPER` and dead-band
  limits `[SPLO, SPHI]` into tier-`k` soft constraints across the control window (`k >= CV_WGT_START`)
  rather than hard variable bounds.
- **Rust `ModelBuilder`:** `equal_tiered`, `less_equal_tiered`, `greater_equal_tiered`,
  `constrain_tiered`, and `set_constraint_priority`.

### 2.2 Execution Strategies (`TierStrategy` / `tier_strategy`)

1. **`Auto` (default) & `IterativeRelease` (`tier_strategy auto|iterative-release`):**
   - First attempts the nominal hard solve (1 NLP solve, zero overhead when feasible).
   - If the hard solve fails and explicit equation/CV tiers exist, **iteratively releases tiers
     from lowest priority upward** (`T_L`, then `T_{L-1}`, …, `T_1`) into exact `ℓ₁` (+ small `ℓ₂`
     tie-breaker) violation minimization until all higher tiers `T_1 .. T_{k-1}` are proven
     strictly hard-feasible! This keeps every feasible higher tier strictly hard without wasting
     stages solving them, then cascades in priority order through the released lower tiers and
     finally optimizes the original objective subject to locked minimum violations.
2. **`Lexicographic` (`tier_strategy lexicographic`):** Always cascades bottom-up from `T_1` to
   `T_L`, minimizing weighted exact `ℓ₁` (+ small `ℓ₂`) violation per tier and locking each tier's
   minimum achievable violation (`Hard` if satisfied within `satisfaction_tol`, else aggregate or
   per-constraint cap) before solving the original objective.
3. **`ExactPenalty` (`tier_strategy exact-penalty`):** Single augmented NLP solve with
   geometrically separated exact `ℓ₁` + small `ℓ₂` slack weights across tiers
   (`penalty_base * penalty_ratio^(L - 1 - idx)`) for minimum single-solve latency.

### 2.3 Automatic Conflict-Directed Equation Release (`EquationGiveUpPolicy` / `equation_give_up`)

Even when a model has **un-tiered** equations (or when releasing all explicit tiers still leaves an
infeasible un-tiered equation), enabling `equation_give_up` protects MPC against unrecoverable
infeasibility:

| `m.solver_options` | `EquationGiveUpPolicy` | What may be iteratively released on failure |
|---|---|---|
| `equation_give_up off` (default) | `Off` | Never releases un-tiered equations (standard `LocallyInfeasible` preserved) |
| `equation_give_up inequalities` | `Inequalities` | Un-tiered `User` and `ControlLimit` inequality equations |
| `equation_give_up on` / `equations` | `UserEquations` | Inequalities first, then `User` algebraic equalities (ODE `Dynamics` stay hard) |
| `equation_give_up all` | `AllExceptImmutable` | Inequalities → algebraic equalities → `Dynamics` (last resort) |

On failure, `pick_next_auto_release_batch` inspects the restoration/failed iterate to surgically
release only violated equations in the current escalation bucket (falling back to reverse
declaration order if no residual is available), solves the violation-minimization stage, and
**re-hardens** any candidate equation that turns out satisfied at the recovered point before
optimizing the original objective. Every equation that remains relaxed is disclosed explicitly in:

- Rust: `SolveReport::released_equations` and `TieredSolveReport::released_equations`
  (`Vec<ReleasedEquation { constraint_index, label, tier, release_step, violation }>`).
- Python: `res.released_equations` (list of dicts) and a summary line in the solve log.

---

## 3. Public-Domain DMC Speed & Industrial Control Features

- **Control horizon `M <= P` and non-uniform move blocking** (`DecisionSpec::control_horizon`,
  `Parameter::move_blocks`, `DmcSpec::move_blocks`, `m.solver_options` `control_horizon M` and
  `move_blocking b1,b2,...`): collapses held MV steps onto shared `VariableId`s (no extra
  variables or equality constraints).
- **Coincidence points & dead-time constraint windowing** (`DmcSpec::coincidence_points`,
  `DmcCv::start_step`, `CV_WGT_START`): evaluates CV constraints only after process dead time and
  at selected horizon points.
- **Direct variable bounds on `Δu`** in `DmcSpec::build`: hard actuator rate limits become primal
  variable bounds on `Δu`, eliminating rate-limit inequality rows and slacks.
- **Ideal Resting Value (IRV)** (`DecisionSpec::target` / `target_weight`, `DmcMv::target` /
  `target_weight`): quadratic MV resting-value regularization for excess MV degrees of freedom.
- **Automatic QP detection & constant-Jacobian / constant-Hessian caching**
  (`DiffModel::has_linear_constraints`, `has_quadratic_objective`, `is_qp`, cached in `ModelNlp`):
  eliminates Jacobian and Hessian AD sweeps after iteration 0 on linear/quadratic MPC and DMC
  models with bit-exact identical mathematics.
- **Warm-start barrier parameter (`SolveOptions::warm_start_mu` / `warm_start_mu <val>`)** and
  **IMC/DMC exponentially filtered output bias** (`DmcState::step` and IMODE 6 `0 < FSTATUS <= 1`).

---

## 4. Provably Equivalent Mathematical Tape Reductions (`reduce.rs`)

Before automatic differentiation and solving, `CompiledModel::new` runs a linear-time,
bottom-up tape condensation pass (`crates/gekko-rs-core/src/reduce.rs`, default enabled; disable
with `model_reduce off` in `m.solver_options`, `gekko_rust.compile_model(m, reduce=False)`, or
`CompiledModel::new_unreduced` / `ReductionOptions::disabled()` in Rust):

- **Domain-totality tracking (`is_total`, `is_strictly_pos`, `is_nonneg`):** Proves which tape
  slots cannot raise a `DomainEvaluationError` on finite real inputs so zero annihilators and
  self-cancellations (`0 * a → 0`, `a - a → 0`, `a ^ 0 → 1`, `1 ^ b → 1`, `(a + b) - b → a`,
  `log(exp(a)) → a`) never silently erase domain checks (`0 * log(x)`, `0 * sqrt(x)`, `x / x`,
  `sqrt(x)^2`, and `exp(log(x))` are intentionally preserved).
- **Algebraic identities, linear merging & associative constant folding:** Sign normalization
  (`--a → a`, `-(a - b) → b - a`, `(-a)*(-b) → a*b`, `a * (1/b) → a / b`), linear term merging
  (`c1*a ± c2*a → (c1 ± c2)*a`, `a + a → 2*a`), normal reciprocal conversion
  (`a / c → (1/c) * a`), and associative constant collapsing across `+`/`-`/`*`/`/` chains.
- **Power strength reduction:** Replaces transcendental `powf` instructions for small integer
  and half-integer exponents (`2, 3, 4, 5, 6, -1, -2, 0.5, -0.5`) with exact hardware `Mul`,
  `Div`, and `Sqrt` sequences, plus `(-a)^(2k) → a^(2k)` and `(a^n)^m → a^(n*m)`.
- **Elementary function symmetries:** Even-function sign absorption (`abs`, `cos`, `cosh`),
  redundant `abs` elimination on provably nonnegative slots (`a*a`, `exp`, `cosh`, `sigmd`,
  `sqrt`, `abs`), odd-function sign hoisting (`sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`,
  `erf`), and `log(exp(a)) → a` / `log10(exp(a)) → log10(e) * a`.
- **Commutative canonicalization, global tape CSE & dead-slot compaction (DCE):** Orders `Add`
  and `Mul` operands (`Const` first, then slot id), hash-conses duplicate tape slots, and
  compacts unreachable slots while preserving first-owner diagnostic attribution. Beyond direct
  evaluation/AD speedups, canceling redundant nonlinearities shrinks Jacobian/Hessian sparsity
  and allows `DiffModel::is_qp()` to unlock exact constant-matrix caching.

See the user-facing syntax and opt-out table in
[MPC reliability, tiered give-up, and automatic model manipulations](../guide/reliability-and-reductions.md).

---

## 5. Measured Release Benchmarks (`examples/rust/dmc_tiered_mpc.rs`)

Measured on `cargo run --release -p gekko-rs-solvers --example dmc_tiered_mpc` (12 CVs × 6 MVs ×
60-step horizon, 3 priority tiers with an infeasible Tier 3 economic upset):

| Formulation | Variables | Constraints | Stages | Iterations | Wall Time | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Full horizon (`P=60, M=60`, Lexicographic) | 1,440 | 1,740 | 5 | 328 | 170.43 s | 1.0× |
| DMC move-blocked (`7 blocks`) + coincidence (`8 pts`, Lexicographic) | 180 | 234 | 5 | 155 | 0.1655 s | **1,030×** |
| DMC move-blocked + coincidence (`ExactPenalty`, 1 stage) | 180 | 234 | 1 | 24 | 0.0234 s | **7,283×** |
| Shifted feasible receding-horizon cycle (warm `mu0 = 1e-4`) | 180 | 234 | 1 | 4 | 0.0049 s | — |

---

## 6. Known Limitations & Future Exploration

- In `ExactPenalty` mode, very large tier counts (> 4 tiers) can produce large weight ratios
  (`penalty_ratio^(L-1)`); prefer `Auto` or `Lexicographic` when strict separation across many
  tiers is required.
- `ModelNlp` QP caching still runs a lightweight forward constraint sweep for residuals `c(x)`; a
  sparse `c_0 + J x` matvec could shave a further fraction of a millisecond on huge QPs.
- For dense-to-sparse DMC step-response matrices with very long horizons and many MVs, an explicit
  condensed-QP / Schur-complement solver specialized for dense active-set or Riccati-structured
  linear MPC is a natural next performance step.
