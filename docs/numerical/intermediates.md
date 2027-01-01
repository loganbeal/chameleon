# Explicit intermediates and automatic intermediate elimination

**Status:** implemented across `gekko-rs-core` (`builder`, `compile`, `eliminate`, `domain_guard`),
`gekko-rs-autodiff`, `gekko-rs-solvers`, and `gekko-rs-gekko` · **Tests:**
`crates/gekko-rs-core/src/eliminate.rs`, `crates/gekko-rs-core/src/domain_guard.rs`,
`crates/gekko-rs-autodiff/tests/derivatives.rs`, `crates/gekko-rs-solvers/tests/intermediates.rs`,
`tests/python/test_intermediates.py`

## 1. Problem formulation: full-space vs. explicit intermediates

Consider a nonlinear program (or DAE / dynamic optimization problem) over independent decision
variables $x \in \mathbb{R}^n$, fixed parameters $p \in \mathbb{R}^{n_p}$, and an ordered
acyclic system of **explicit intermediate equations** $w = (w_1, \dots, w_q) \in \mathbb{R}^q$:

$$
w_k = \phi_k(x, w_{1:k-1}, p), \qquad k = 1, \dots, q,
$$

feeding downstream constraints and objective(s):

$$
\min_{x} \; f(x, w(x, p), p)
\quad \text{s.t.} \quad
c_L \le c(x, w(x, p), p) \le c_U, \quad x_L \le x \le x_U.
$$

There are two fundamentally different ways to present $w$ to an interior-point NLP solver:

1. **Implicit (full-space) formulation:** add $w$ as $q$ extra primal variables and add $q$
   equality constraints $h(x, w) \equiv w - \phi(x, w, p) = 0$ with Lagrange multipliers
   $\nu \in \mathbb{R}^q$.
   - The KKT linear system grows from $(n + m) \times (n + m)$ to $(n + m + 2q) \times (n + m + 2q)$.
   - Because each Newton step only *linearizes* $w - \phi(x, w) = 0$, every nonlinear intermediate
     (such as Arrhenius kinetics $k = k_0 e^{-E_a/(RT)}$ or rational reaction rates) is violated at
     intermediate iterates; poor initial guesses on $w$ force extra damped Newton steps or
     feasibility restoration phases just to pull $(x, w)$ onto the manifold $w = \phi(x, w)$.
2. **Explicit (reduced-space / GEKKO `Intermediate`) formulation:** because the intermediate
   system is strictly lower-triangular (each $w_k$ depends only on $x$, $p$, and earlier
   $w_1, \dots, w_{k-1}$), at every trial point $x$ the engine solves $w(x, p)$ **explicitly in
   one $O(|E|)$ forward sweep** of the compiled evaluation tape:
   - The residual $w_k - \phi_k(x, w_{1:k-1}, p)$ is **identically zero** (to machine precision)
     at every iterate and every line-search trial point.
   - Neither $w$ nor $w - \phi = 0$ enters the Newton KKT system (size stays $n + m$).
   - Every intermediate is stored as a shared DAG node in `ExprArena` / `CompiledModel::tape`,
     evaluated once per sweep regardless of how many downstream equations reference it.

## 2. Derivative theory and fundamental implications for optimization

Eliminating $w$ explicitly changes how derivatives are computed—and **must** preserve the exact
total derivatives of every downstream objective and constraint.

### 2.1 First-order sensitivities (total gradient and Jacobian)

Define $\Phi(x, w) \equiv w - \phi(x, w, p) = 0$. Its Jacobian with respect to $w$ is

$$
\frac{\partial \Phi}{\partial w} = I - L, \qquad L_{kj} = \frac{\partial \phi_k}{\partial w_j} \;\; (j < k),
$$

which is unit lower-triangular with $\det(I - L) = 1$, hence **always invertible** everywhere
$\phi$ is smooth. By the Implicit Function Theorem:

$$
\frac{dw}{dx} = (I - L)^{-1} \frac{\partial \phi}{\partial x}.
$$

For any downstream quantity $g(x, w(x))$ (the objective $f$ or a constraint $c_i$), the exact
total derivative is

$$
\nabla_x^{\text{tot}} g
= \frac{\partial g}{\partial x} + \left(\frac{dw}{dx}\right)^T \frac{\partial g}{\partial w}
= \frac{\partial g}{\partial x} + \left(\frac{\partial \phi}{\partial x}\right)^T
  \underbrace{(I - L)^{-T} \frac{\partial g}{\partial w}}_{\bar{w}}.
$$

Notice that $(I - L)^{-T} \frac{\partial g}{\partial w}$ is **exactly one reverse-mode AD
backward sweep** through the explicit intermediate DAG:

- **Why naive freezing fails:** if $w$ were simply evaluated numerically and treated as a constant
  during differentiation ($\frac{dw}{dx}$ dropped), both $\nabla f$ and $J_c$ would be wrong,
  breaking KKT stationarity, filter line-search descent, and Newton convergence.
- **Total sensitivities `dw/dx`:** `DiffModel::intermediate_jacobian_values` and
  `DiffModel::intermediate_jvp` expose the exact sparse $\frac{dw}{dx}$ and directional
  $\frac{dw}{dx} d$ directly over the shared evaluation tape (in both Rust and Python).

### 2.2 Second-order curvature (reduced Hessian = full-space Schur complement)

Let the reduced Lagrangian be $\mathcal{L}_{\text{red}}(x, \lambda) = \sigma f(x, w(x)) + \lambda^T c(x, w(x))$,
and let $\bar{w} = (I - L)^{-T}\left(\sigma \frac{\partial f}{\partial w} + \left(\frac{\partial c}{\partial w}\right)^T \lambda\right)$
be the exact reverse-mode adjoint of the intermediates. Differentiating once more gives:

$$
\nabla^2_{xx} \mathcal{L}_{\text{red}}
= \frac{\partial^2 \mathcal{L}}{\partial x^2}
+ \frac{\partial^2 \mathcal{L}}{\partial x \partial w} W
+ W^T \frac{\partial^2 \mathcal{L}}{\partial w \partial x}
+ W^T \frac{\partial^2 \mathcal{L}}{\partial w^2} W
+ \sum_{k=1}^q \bar{w}_k \, \nabla^2_{xx}^{\text{tot}} \phi_k,
\qquad W = \frac{dw}{dx}.
$$

Compare this with the full-space Lagrangian
$\mathcal{L}_{\text{full}}(x, w, \lambda, \nu) = \sigma f(x, w) + \lambda^T c(x, w) + \nu^T (w - \phi(x, w))$.
At any point satisfying dual stationarity in $w$ ($\nabla_w \mathcal{L}_{\text{full}} = 0$):

$$
(I - L)^T \nu = -\left(\sigma \frac{\partial f}{\partial w} + \left(\frac{\partial c}{\partial w}\right)^T \lambda\right)
\implies \nu = -\bar{w}.
$$

Substituting $\nu = -\bar{w}$ and $\Delta w = W \Delta x$ into the full-space Newton system
recovers **identically** $\nabla^2_{xx} \mathcal{L}_{\text{red}}$ (the exact Schur complement
after pivoting out the non-singular $(I - L)$ blocks). In `gekko-rs-autodiff`, forward-over-reverse
AD (`hvp` and star/distance-2 colored `hessian_values`) computes this exact reduced Hessian
directly over the tape with zero approximation.

### 2.3 Exact third-order derivatives and quasi-Newton methods

- **Halley-family steps (`Chebyshev`, `Halley`, `HalleyShamanskii`, `FullHalley`):**
  `DiffModel::third_order_directional` propagates second-order forward Taylor jets `(tan, tan2)`
  and third-order reverse adjoints `(adj, adj_t, adj_t2)` through every intermediate node in one
  $O(\text{tape})$ pass, preserving exact cubic/quartic local convergence.
- **Quasi-Newton & secant curvature (`BFGS`, `L-BFGS`, `HOSU`, `SchnabelFrank`):**
  All operate strictly in the reduced $x$-space of dimension $n$ (not $n + q$), so curvature
  updates see exact reduced gradients and smaller dense/limited-memory update dimensions.

### 2.4 Fundamental trade-offs and solver design implications

1. **Hessian sparsity & fill-in cliques:**
   If an intermediate $w_k$ depends on $d$ variables and enters a nonlinear operation (e.g., $w_k^2$,
   $\exp(w_k)$, $w_k \cdot y$), eliminating $w_k$ couples all $d$ variables pairwise in
   $\nabla^2_{xx} \mathcal{L}_{\text{red}}$, creating a $d \times d$ dense Hessian clique.
   - For local/moderate-fanin physical laws ($d$ small, such as $k(T)$, $r(k, C)$, thermodynamic
     properties per node), explicit intermediates are a major win: smaller KKT systems, exact
     manifold feasibility, and fewer iterations.
   - For global reductions (e.g. $w = \sum_{i=1}^n x_i$ used nonlinearly), keeping $w$ as an
     explicit variable can preserve block sparsity. Automatic elimination therefore enforces a
     configurable fanin cap (`max_rhs_vars`, default `16`).
2. **Shared-intermediate cost in Jacobian assembly (CPR forward coloring):**
   In per-row reverse mode, if $m$ constraints share an intermediate subgraph of size $|G|$, the
   shared subgraph is traversed $m$ separate times ($O(m |G|)$). `DiffModel::new` computes a
   greedy Curtis–Powell–Reid (CPR) column coloring of the Jacobian (`coloring::jacobian_column_seeds`)
   and compares `forward_work = colors × |live_con_nodes|` against `reverse_work = Σ_r |row_nodes[r]|`.
   Whenever shared intermediates make compressed forward mode cheaper, `DiffModel::jacobian_values`
   automatically switches to CPR forward coloring—visiting every shared intermediate once per
   column color rather than once per row.
3. **Domain protection interaction (`domain_guard`):**
   Naive overflow/domain guards (e.g., guarding `exp(arg)` with `|arg| <= 300`) would inject an
   implicit auxiliary variable `__dg_k` and equality `__dg_k - arg = 0` back into the Newton
   system inside an explicit intermediate. `gekko_rs_core::domain_guard` now runs a sound
   conservative interval-bound pass from variable bounds and fixed parameters: when variable
   bounds strictly guarantee the operand stays inside the smooth domain (e.g., Arrhenius
   $-E_a / (R T)$ with $T \in [280, 450]$), no redundant implicit guard variable is inserted.
   Unbounded or potentially unsafe operands remain fully protected.
4. **Dynamic modes (collocation IMODE 4–6 and shooting IMODE 7–9):**
   - `transcribe` maps every intermediate pointwise to each collocation grid point (`name[k]`),
     evaluating them explicitly at every iterate and writing full trajectories back.
   - Intermediates may reference time derivatives (`x.dt()`); `transcribe` and `dae_residual`
     detect differential variables through intermediates too.

## 3. Automatic explicit-equation elimination (`REDUCE` / `EliminationOptions`)

In addition to user-declared intermediates (`m.Intermediate(expr)` in Python,
`b.intermediate(name, expr)` + `b.inter(id)` in Rust), `gekko_rs_core::eliminate` provides an
opt-in structural pass (`eliminate_explicit_intermediates`) mirroring APMonitor/GEKKO's
`m.options.REDUCE`:

- Recognizes hard user equalities of the explicit linear-pivot form
  $$s_k v_k + R(x) = c_{\text{rhs}} \iff v_k = \frac{c_{\text{rhs}} - R(x)}{s_k}, \qquad |s_k| \ge 10^{-12},$$
  where $v_k$ does not appear in $R(x)$.
- **Safety invariants:** never eliminates bounded variables, fixed variables, integer variables,
  differential variables, variables referenced by controls/estimates/pins/complementarity/ARX/vsum,
  soft (tiered) constraints, or structural constraints (`DomainGuard`, `Collocation`, `MoveLimit`).
  Detects cycles across passes (`x = f(y), y = g(x)`) and enforces `max_rhs_vars` / `max_rhs_ops`.
- **Exact full-space primal and dual recovery:**
  - Primal values $v_k^*$ are evaluated from the reduced model's intermediates.
  - Eliminated equations are ordered topologically on the original defining-equation DAG. Walking
    in **reverse topological order** on the original `DiffModel` recovers every eliminated
    equality multiplier exactly via
    $$\lambda_{r_k}^* = -\frac{g_{\text{rem}}[v_k]}{s_k}, \qquad g_{\text{rem}} \leftarrow g_{\text{rem}} + \lambda_{r_k}^* \nabla c_{r_k}(x_{\text{full}}^*),$$
    so the reconstructed full-space solution $(x_{\text{full}}^*, \lambda_{\text{full}}^*, z_L^*, z_U^*)$
    satisfies all original KKT conditions (primal, dual, complementarity) to the solver tolerance.

### Usage

**Python (GEKKO):**

```python
from gekko import GEKKO
import gekko_rust

m = GEKKO(remote=False)
T = m.Var(value=340.0, lb=280.0, ub=450.0)
Ca = m.Var(value=0.5, lb=0.01, ub=2.0)

# 1. Direct explicit intermediates (recommended)
k = m.Intermediate(2e5 * m.exp(-4200.0 / T), name="k_rate")
r = m.Intermediate(k * Ca**2 / (1.0 + 1.5 * Ca), name="rxn_rate")

# 2. Or enable automatic explicit-equation elimination on implicit equations:
# m.options.REDUCE = 3
# or: m.solver_options = ["intermediate_elimination on", "intermediate_max_vars 16"]
```

**Rust (`gekko-rs-core` / `gekko-rs-solvers`):**

```rust
use gekko_rs_core::{EliminationOptions, Func, ModelBuilder};
use gekko_rs_solvers::{solve, SolveOptions};

let mut b = ModelBuilder::new();
let t = b.variable("T", 340.0, Some(280.0), Some(450.0));
let te = b.var(t);
let neg_er = b.num(-4200.0);
let arg = b.div(neg_er, te);
let ex = b.call(Func::Exp, arg);
let k0 = b.num(2e5);
let k_expr = b.mul(k0, ex);
let k_id = b.intermediate("k", k_expr);
let k_ref = b.inter(k_id); // reuse in equations/objectives without adding a variable
```

To enable automatic elimination in Rust, set
`SolveOptions { elimination_options: EliminationOptions::enabled(), ..Default::default() }`.
The report returns `report.intermediates` and `report.eliminated_intermediates`.

## 4. Validation and measured benchmarks

All tests in `crates/gekko-rs-solvers/tests/intermediates.rs` and
`crates/gekko-rs-autodiff/tests/derivatives.rs` validate independently against 4th-order finite
differences and full-space KKT conditions on the unreduced model:

| Test / Benchmark | Problem | Result |
|---|---|---|
| Chained `dw/dx` & `intermediate_jvp` | 3-deep transcendental chain (`exp`, `sin`, `log`) | Exact match vs. 4th-order central FD (`rel ≤ 1e-8`) |
| Shared-intermediate CPR Jacobian | 12-stage intermediate chain shared across 20 rows, 4 vars | Auto-selects CPR forward mode (4 colors vs. 20 row sweeps), FD match `rel ≤ 1e-8` |
| 5-deep scrambled chain auto-elimination | 5 implicit nonlinear equalities in scrambled order + inequality | All 5 eliminated; all 6 full-space multipliers match full-space solve; KKT `< 1e-5` |
| Step methods & Hessian approximations | Arrhenius CSTR with explicit intermediates | Converges across Newton, Chebyshev, Halley, Halley–Shamanskii, HOSU, Full-Halley, BFGS, L-BFGS + Schnabel–Frank |
| Dynamic collocation MPC | Nonlinear `k(u)` + derivative intermediate `rate = x.dt()`, `NODES = 3` | Converges; exact trajectory write-back for all 22 intermediate grid points |
| **100-stage Arrhenius cascade (`--release`)** | **200 nonlinear intermediates ($k_s, r_s$), poor off-manifold start** | **Implicit (`KKT=700`): 12 iters, 5.42 ms · Explicit (`KKT=300`): 4 iters, 1.27 ms (4.3× faster) · Auto-`REDUCE` (`elim=200`): 4 iters, 1.32 ms (4.1× faster, full KKT verified)** |
