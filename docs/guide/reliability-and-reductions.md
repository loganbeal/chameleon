# MPC reliability, tiered give-up, and automatic model manipulations

This guide covers the industrial MPC reliability features and automatic model transformations
built into the Rust engine—what each transformation does, how to configure it from Python or
Rust, how to inspect its diagnostics, and how to disable any transformation when you want raw,
unmodified model evaluation.

Contents:
[1. Quick reference: automatic manipulations and how to disable them](#1-quick-reference-automatic-manipulations-and-how-to-disable-them) ·
[2. Tiered constraint and equation give-up](#2-tiered-constraint-and-equation-give-up) ·
[3. Numerical domain protection](#3-numerical-domain-protection) ·
[4. Mathematical tape reductions](#4-mathematical-tape-reductions) ·
[5. DMC horizon, move blocking, and warm-start options](#5-dmc-horizon-move-blocking-and-warm-start-options)

For the underlying mathematics and benchmarks, see
[DMC/MPC reliability and domain protection](../numerical/dmc-mpc-reliability.md).

---

## 1. Quick reference: automatic manipulations and how to disable them

| Manipulation | Default | What it changes | Inspect | Disable in Python | Disable in Rust |
|---|---|---|---|---|---|
| **Numerical domain guards** | **On** | Tightens free variable bounds or inserts deduplicated bounded guard variables `__dg_k = arg` for `log`, `log10`, `sqrt`, `asin`, `acos`, fractional/variable `pow`, and `exp`/`sinh`/`cosh` overflow | `m._rust_result.domain_guards` | `m.solver_options = ["domain_guard off"]` | `SolveOptions { domain_guard: false, .. }` |
| **Smooth `sqrt` reformulation** | **Off** (`guard`) | Replaces `sqrt(expr)` with `s >= 0, s^2 - expr = 0` to eliminate `sqrt'(0) = +inf` | `m._rust_result.domain_guards` | `m.solver_options = ["sqrt_reformulation guard"]` (default) | `SqrtReformulation::BoundGuard` (default) |
| **Mathematical tape reduction** | **On** | Applies provably equivalent algebraic rewrites, strength reductions (`a^2 → a*a`, `a^0.5 → sqrt(a)`), commutative CSE, and dead-slot compaction on the compiled evaluation tape (preserving all domain errors) | `c.reduction_stats`, `m._rust_result.reduction_stats` | `m.solver_options = ["model_reduce off"]` or `gekko_rust.compile_model(m, reduce=False)` | `CompiledModel::new_unreduced(model)` and `SolveOptions { reduction_options: ReductionOptions::disabled(), .. }` |
| **Explicit intermediate elimination** | **Off** (`REDUCE = 0`) | Eliminates unbounded explicit algebraic equalities `s_k v_k + R(x) = c` into explicit intermediates solved forward outside the Newton step with exact total AD and exact dual multiplier recovery ([intermediates.md](../numerical/intermediates.md)) | `m._rust_result.eliminated_intermediates` | `m.options.REDUCE = 3` or `m.solver_options = ["intermediate_elimination on"]` (disable with `"intermediate_elimination off"`) | `SolveOptions { elimination_options: EliminationOptions::enabled(), .. }` |
| **Explicit tiered constraints** | **Off** unless declared | Softens constraints with `tier >= 1` (`m.Equation(..., tier=k)` or `cv.TIER = k`) in DMC priority order if the hard solve is infeasible | `m._rust_result.released_equations` | Omit `tier` (or set `tier=0` / `cv.TIER = 0`) | Keep `Constraint::priority = None` |
| **Automatic equation give-up** | **Off** | On solver failure, iteratively relaxes violated un-tiered equations to minimum `ℓ₁` violation (never touching domain guards, collocation, or `DMAX` move limits) | `m._rust_result.released_equations` | `m.solver_options = ["equation_give_up off"]` (default) | `TierOptions { auto_release: EquationGiveUpPolicy::Off, .. }` |
| **QP Jacobian/Hessian caching** | **On** (exact) | Caches constant `J` and `∇²f` after iteration 0 when `DiffModel::is_qp()` is true (bit-exact mathematics, zero model modification) | Always transparent | Always exact (no change to math) | Always exact (no change to math) |

To run with **every automatic transformation disabled** (raw unreduced tape, no domain guards,
no automatic equation release):

```python
m.solver_options = [
    "domain_guard off",
    "model_reduce off",
    "equation_give_up off",
]
```

And in Rust:

```rust
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::{CompiledModel, ReductionOptions};
use gekko_rs_solvers::{solve, SolveOptions};

let compiled = CompiledModel::new_unreduced(model)?;
let diff = DiffModel::new(compiled);
let opts = SolveOptions {
    domain_guard: false,
    reduction_options: ReductionOptions::disabled(),
    ..SolveOptions::default()
};
let report = solve(&diff, &p, &opts)?;
```

---

## 2. Tiered constraint and equation give-up

Industrial model predictive controllers must always return a safe, actionable control move—even
during severe disturbances, actuator saturation, or conflicting economic targets. In a plain
NLP, a single infeasible constraint stops the solve (`locally_infeasible`) and breaks the
control loop.

Tiered constraint give-up solves this in two complementary ways:

1. **Explicit priority tiers (`tier = 1, 2, …`)** on equations and controlled variables (CVs):
   smaller tier numbers have **higher priority**; larger tier numbers are **given up first**.
   Tier `0` (or `None`) is a hard constraint.
2. **Automatic conflict-directed equation give-up (`equation_give_up`)**: an optional safety net
   that iteratively releases violated un-tiered equations on failure, minimizing their `ℓ₁`
   violation and re-hardening any constraint that turns out feasible.

When the nominal hard problem is feasible, the default strategy (`auto`) runs **one** ordinary
NLP solve with zero extra stages.

### 2.1 Python syntax

#### Prioritized equations (`m.Equation` / `m.Equations`)

Pass `tier` (integer `>= 1`, smaller = higher priority; `0` or `None` = hard) and optional
within-tier `weight > 0` (default `1.0`). When using upstream PyPI `gekko==1.3.3`, call
`gekko_rust.install_extension()` once per process to enable `tier=`/`weight=` on `m.Equation`
and `m.Equations` (or assign `eq.tier = 1; eq.weight = 1.0` directly on the returned equation
object):

```python
from gekko import GEKKO
import gekko_rust

gekko_rust.install_extension()  # enables SOLVER_EXTENSION="RUST" and Equation(..., tier=, weight=)

m = GEKKO(remote=False)
x = m.Var(value=1.0, lb=0.0, ub=10.0)

# Hard constraint (tier=None or tier=0): never relaxed unless equation_give_up is enabled
m.Equation(x >= 0.5)

# Tier 1 (safety / equipment protection): kept feasible if possible
m.Equation(x >= 5.0, tier=1, weight=1.0)

# Tier 2 (quality / economic target): given up first when it conflicts with Tier 1
m.Equation(x <= 3.0, tier=2, weight=1.0)

m.Minimize(x**2)
res = gekko_rust.solve(m, disp=False)

print("x =", x.value[0])                        # 5.0 (Tier 1 satisfied, Tier 2 violated by 2.0)
print("released =", res.released_equations)     # [{'constraint_index': 2, 'label': 'equation 3', 'tier': 2, ...}]
```

`m.Equations` accepts either a single scalar `tier`/`weight` applied to every equation in the
list, or per-equation lists of matching length:

```python
m.Equations([x >= 5.0, x <= 3.0], tier=[1, 2], weight=[10.0, 1.0])
```

In dynamic modes (IMODE 4–6), an equation's `tier` and `weight` propagate automatically across
all transcribed collocation nodes.

#### Prioritized CV limits (`cv.TIER`)

Setting `cv.TIER = k` (`k >= 1`) on a controlled variable lifts its `LOWER` / `UPPER` limits
(and dead-band `[SPLO, SPHI]`) out of hard variable bounds and into tier-`k` soft constraints
across the control window (`k >= CV_WGT_START`):

```python
import numpy as np
from gekko import GEKKO
import gekko_rust

m = GEKKO(remote=False)
m.time = np.linspace(0, 10, 11)

u = m.MV(value=0.0, lb=0.0, ub=1.0)
u.STATUS = 1
u.DCOST = 0.01

y = m.CV(value=0.0)
y.STATUS = 1
y.SP = 5.0
y.LOWER = 2.0          # Unreachable when u <= 1, so hard bounds would fail
y.TIER = 1             # Softened at priority Tier 1; solver minimizes violation cleanly

m.Equation(2.0 * y.dt() == -y + u)
m.options.IMODE = 6
m.options.CV_TYPE = 2
res = gekko_rust.solve(m, disp=False)
```

#### Choosing the give-up strategy (`tier_strategy`)

Set `tier_strategy` in `m.solver_options`:

| Value | Behaviour | When to use |
|---|---|---|
| `tier_strategy auto` *(default)* | Tries the hard solve first (1 solve if feasible). On failure, iteratively releases explicit tiers from lowest priority upward (`T_L → T_1`) until higher tiers are strictly feasible, cascades through released tiers in priority order, then solves the original objective with minimum violations locked. | Best general default: zero overhead on feasible cycles, strict priority separation on upsets. |
| `tier_strategy iterative-release` | Same top-down iterative release behavior as `auto`. | Explicit alias for iterative release. |
| `tier_strategy lexicographic` | Always cascades bottom-up from `T_1` to `T_L`, solving one violation-minimization stage per tier and locking each tier's minimum violation before solving the original objective. | When you always want explicit per-tier feasibility diagnostics even if lower tiers are tight. |
| `tier_strategy exact-penalty` | Single augmented NLP with geometrically separated `ℓ₁` (+ small `ℓ₂`) slack weights across tiers (`10^3` base, `10^2` ratio per tier). | Ultra-low single-solve latency for real-time MPC with 2–4 priority tiers. |

#### Automatic fallback equation release (`equation_give_up`)

If a model has **un-tiered** equations that become infeasible (or remains infeasible even after
releasing all explicit tiers), `equation_give_up` iteratively relaxes violated equations into
violation minimization instead of failing with `locally_infeasible`:

| `m.solver_options` | What may be released on infeasibility |
|---|---|
| `equation_give_up off` *(default)* | Nothing — standard `locally_infeasible` failure behavior is preserved. |
| `equation_give_up inequalities` | Un-tiered user and control-limit inequality constraints only. |
| `equation_give_up on` *(or `equations`)* | Inequalities first, then un-tiered user algebraic equalities. Differential ODE dynamics remain hard. |
| `equation_give_up all` | Inequalities → algebraic equalities → ODE dynamics (last resort). |

**Structural protection (what is NEVER released):**
Even under `equation_give_up all`, the solver classifies every constraint by structural
`ConstraintRole` and **never** releases:
- `DomainGuard` equalities (automatic `log`/`sqrt`/`exp` safety bounds),
- `Collocation` equations (orthogonal collocation discretization), or
- `MoveLimit` constraints (`DMAX` / `DMAXHI` / `DMAXLO` actuator rate limits).

When `equation_give_up` fires:
1. It inspects the residuals of the failed/restoration iterate and releases only violated
   equations in the current escalation bucket (conflict-directed, not blind relaxation).
2. It solves the exact `ℓ₁` (+ small `ℓ₂`) violation-minimization subproblem.
3. Any candidate equation that turns out satisfied at the recovered solution is **re-hardened**
   before solving the final objective stage.
4. Every equation that remains relaxed is reported in `m._rust_result.released_equations` (each
   entry has `constraint_index`, `label`, `tier`, `release_step`, and `violation`).

### 2.2 Rust syntax

```rust
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_solvers::tiered::{
    solve_tiered, EquationGiveUpPolicy, TierOptions, TierStrategy,
};
use gekko_rs_solvers::SolveOptions;

let mut b = ModelBuilder::new();
let x = b.variable("x", 1.0, Some(0.0), Some(10.0));
let xe = b.var(x);
let five = b.num(5.0);
let three = b.num(3.0);

b.greater_equal_tiered(xe, five, 1, 1.0, origin("safety_lo", None));
b.less_equal_tiered(xe, three, 2, 1.0, origin("econ_hi", None));
let two = b.num(2.0);
let obj = b.pow(xe, two);
b.objective(obj, Sense::Minimize, origin("obj", None));

let model = b.finish();
let opts = SolveOptions::default();
let tier_opts = TierOptions {
    strategy: TierStrategy::Auto,
    auto_release: EquationGiveUpPolicy::UserEquations,
    ..TierOptions::default()
};
let res = solve_tiered(&model, &[], &opts, &tier_opts)?;
println!("status={:?}, x={:?}, released={:?}", res.report.status, res.report.x, res.released_equations);
```

When using `gekko_rs_solvers::solve` / `solve_from` directly, tiered constraints and
`opts.tier_options.auto_release` are dispatched automatically as well.

---

## 3. Numerical domain protection

Interior-point solvers keep every primal variable strictly inside its finite bounds
(`z_L < z < z_U`) on every iteration via initial bound pushing and the fraction-to-the-boundary
rule. However, when a domain-restricted function wraps an unbounded variable or a compound
expression—such as `log(x - 1)`, `sqrt(h1 - h2)`, `asin(a * b)`, or `(x + y)^0.5`—a Newton step
can jump outside the real domain and fail with `DomainEvaluationError`.

By default (`domain_guard on` / `SolveOptions::domain_guard = true`), `protect_domains` guards
these operations structurally before solving:

| Operation | Guarded domain | Transformation |
|---|---|---|
| `log(a)`, `log10(a)` | `a > 0` | Variable bound `a >= 0` (IPM barrier keeps `a > 0` strictly) |
| `sqrt(a)` | `a >= 0` | Variable bound `a >= 0` (or `s >= 0, s^2 - a = 0` under `sqrt_reformulation smooth`) |
| `asin(a)`, `acos(a)` | `-1 <= a <= 1` | Variable bounds `-1 <= a <= 1` |
| `a ^ b` (non-integer or variable `b`) | `a >= 0` | Variable bound `a >= 0` |
| `exp(a)` | overflow/underflow protection | Variable bounds `-300.0 <= a <= 300.0` |
| `sinh(a)`, `cosh(a)` | overflow protection | Variable bounds `-300.0 <= a <= 300.0` |

- **Direct free variable (`log(x)`):** tightens `x`'s bounds in-place (zero new variables or
  constraints).
- **Compound expression (`log(a - b)`):** introduces one deduplicated auxiliary variable
  `__dg_k` with the domain bounds, adds `__dg_k - (a - b) = 0`, and rewrites `log` to consume
  `__dg_k`. Original variable and constraint indices stay unchanged and auxiliary entries are
  projected away before results are returned.
- **Preserving user algebraic structure:** `log` is intentionally **never** eliminated by
  exponentiating equations, because users often write `log` deliberately to linearize kinetic or
  geometric-programming models.
- **Optional smooth `sqrt` (`sqrt_reformulation smooth`):** if an optimal solution sits near
  `arg == 0` where `sqrt'(0) = +inf` slows Newton convergence, set:
  ```python
  m.solver_options = ["sqrt_reformulation smooth"]
  ```
  to replace `sqrt(expr)` with `s >= 0` and `s^2 - expr = 0`.
- **Disabling domain guards:** set `m.solver_options = ["domain_guard off"]` (Python) or
  `SolveOptions { domain_guard: false, .. }` (Rust).

---

## 4. Mathematical tape reductions

When a model is compiled to its evaluation tape (`CompiledModel`), an automatic, provably
equivalent reduction pass (`gekko_rs_core::reduce`) condenses redundant operations before
automatic differentiation and solving.

### 4.1 What is condensed

1. **Algebraic identities and annihilators** (strictly domain-preserving):
   - `a + 0 → a`, `a - 0 → a`, `0 - a → -a`, `a * 1 → a`, `a * (-1) → -a`, `a / 1 → a`, `a / (-1) → -a`
   - `-(-a) → a`, `-(a - b) → b - a`, `-(c * a) → (-c) * a`, `-(c / a) → (-c) / a`
   - `a + (-b) → a - b`, `a - (-b) → a + b`, `(-a) + (-b) → -(a + b)`, `(-a) * (-b) → a * b`, `(-a) / (-b) → a / b`
   - `a * (1 / b) → a / b`, `a - (-c) → c + a`
   - For provably domain-total operands `a, b`: `0 * a → 0`, `a - a → 0`, `a + (-a) → 0`,
     `(a + b) - b → a`, `(a - b) + b → a`, `(a - b) - a → -b`, `a - (a - b) → b`, `a - (a + b) → -b`,
     `a ^ 0 → 1`, `1 ^ b → 1`, `0 ^ c → 0` (`c > 0`), and for provably nonzero total `b`:
     `0 / b → 0`, `b / b → 1`, `(a * b) / b → a`, `(a / b) * b → a`.
2. **Linear combination merging and associative constant folding**:
   - `c1 * a + c2 * a → (c1 + c2) * a`, `c1 * a - c2 * a → (c1 - c2) * a`, `a + a → 2 * a`
   - `a / c → (1 / c) * a` (when `1 / c` is a normal IEEE 754 `f64`, unlocking constant folding)
   - `c1 * (c2 * a) → (c1 * c2) * a`, `c1 + (c2 + a) → (c1 + c2) + a`, and signed `Sub`/`Div` variants.
3. **Power strength reduction** (replaces expensive transcendental `powf` calls with exact
   hardware multiplication, division, or square root in both evaluation and AD):
   - `a ^ 2 → a * a`, `a ^ 3 → (a * a) * a`, `a ^ 4 → (a * a) * (a * a)`, `a ^ 5`, `a ^ 6`
   - `a ^ (-1) → 1 / a`, `a ^ (-2) → 1 / (a * a)`
   - `a ^ 0.5 → sqrt(a)`, `a ^ (-0.5) → 1 / sqrt(a)`
   - `(-a) ^ (2k) → a ^ (2k)` (even integer), `(a ^ n) ^ m → a ^ (n * m)` (non-negative integers).
4. **Elementary function identities**:
   - Even functions absorb negation: `abs(-a) → abs(a)`, `cos(-a) → cos(a)`, `cosh(-a) → cosh(a)`.
   - Redundant `abs` eliminated on provably nonnegative values: `abs(abs(a))`, `abs(a * a)`,
     `abs(exp(a))`, `abs(cosh(a))`, `abs(sigmd(a))`, `abs(sqrt(a))`, and `abs(a) * abs(a) → a * a`.
   - Odd functions hoist negation outward (`sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `erf`)
     so `sin(x) + sin(-x) → 0` and CSE shares `sin(x)`.
   - Exact inverse cancellations on domain-total inputs: `log(exp(a)) → a`,
     `log10(exp(a)) → log10(e) * a`.
5. **Commutative canonicalization, global tape CSE, and dead-slot compaction (DCE)**:
   - `Add` and `Mul` operands are canonically ordered (`Const` first, then slot index), so
     `x + y` and `y + x` share one tape slot.
   - Unreachable slots left behind by rewrites are compacted out, shrinking evaluation sweeps,
     AD sweeps, and phantom Jacobian/Hessian sparsity—and allowing `DiffModel::is_qp()` to detect
     QPs even when canceling nonlinearities were present in the source expression.

### 4.2 Domain-safety guarantee (what is NOT simplified)

Reductions never silently discard an expression that can raise `DomainEvaluationError` on
finite inputs. In particular:
- `0 * log(x)`, `0 * sqrt(x)`, and `0 * asin(x)` are **not** collapsed to `0`.
- `x / x` is **not** collapsed to `1` (preserves `0 / 0`).
- `sqrt(x) ^ 2` and `exp(log(x))` are **not** collapsed to `x` (preserves `x >= 0` / `x > 0`).
- `log(0)`, `1 / 0`, and `exp(1000)` are **not** constant-folded.

### 4.3 Inspecting and disabling tape reductions

```python
c = gekko_rust.compile_model(m)
print(c.reduction_stats)
# {'enabled': True, 'ops_before': 38, 'ops_after': 14, 'ops_removed': 24, ...}

# Disable for compilation/inspection only:
c_raw = gekko_rust.compile_model(m, reduce=False)

# Disable for m.solve() / gekko_rust.solve():
m.solver_options = ["model_reduce off"]
res = gekko_rust.solve(m, disp=False)
print(res.reduction_stats)  # {'enabled': False, 'ops_removed': 0, ...}
```

In Rust, you can disable all reductions (`ReductionOptions::disabled()` /
`CompiledModel::new_unreduced`) or toggle individual rule families via `ReductionOptions`:

```rust
use gekko_rs_core::{CompiledModel, ReductionOptions};

let opts = ReductionOptions {
    strength_reduction: false, // disable only power strength reductions
    ..ReductionOptions::default()
};
let compiled = CompiledModel::new_with_options(model, opts)?;
println!("removed {} ops", compiled.reduction_stats().ops_removed());
```

---

## 5. DMC horizon, move blocking, and warm-start options

These opt-in `m.solver_options` entries bring classic public-domain Dynamic Matrix Control
(DMC) speedups to GEKKO IMODE 6 MPC models:

| `m.solver_options` entry | Effect |
|---|---|
| `control_horizon M` | Limits piecewise MVs to move over the first `M` grid steps (`1 <= M <= N`), holding the final move constant thereafter by sharing `VariableId`s (no extra equality constraints). |
| `move_blocking b1,b2,...` | Non-uniform move-blocking schedule (e.g. `move_blocking 1,1,2,4` gives fine 1-step resolution initially and coarser blocks later). |
| `warm_start_mu <val>` | Sets a smaller initial interior-point barrier parameter `μ₀` (e.g. `warm_start_mu 1e-4`) and tight initial bound push for fast receding-horizon warm cycles. |

Additionally, in IMODE 6, setting a fractional feedback status `0 < cv.FSTATUS <= 1` applies an
IMC/DMC exponentially filtered output bias update (`bias_new = (1 - FSTATUS) * bias_old + FSTATUS * (MEAS - y_model)`).
