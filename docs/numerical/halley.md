# Higher-order Halley-family steps and third-order tensor approximations

**Status:** implemented (opt-in on branch `Haley`; default remains `StepMethod::Newton`) · **Code:**
`crates/gekko-rs-core/src/table.rs`, `crates/gekko-rs-autodiff/src/{local.rs,lib.rs}`,
`crates/gekko-rs-solvers/src/{halley.rs,filter.rs,nlp.rs,ipm.rs}`,
`crates/gekko-rs-gekko/src/{lower.rs,python.rs}`, `python/gekko_rust/solve.py`

**Sources and provenance:**
- **Limited-Memory PSB Higher-Order Secant Update (HOSU):** F. Welzel, "Quasi-Newton methods for
  higher-order derivatives", *SIAM J. Optim.* 34(2) (2024), eq. (4.16),
  `10.1137/23M1549687`.
- **Schnabel–Frank Low-Rank Tensor Model:** R. B. Schnabel and P. D. Frank, "Tensor methods for
  nonlinear equations", *SIAM J. Numer. Anal.* 21(5) (1984) 815–843; A. Bouaricha and R. B.
  Schnabel, "Algorithm 768: TENSOLVE", *ACM Trans. Math. Softw.* 23(2) (1997) 174–195.
- **Chebyshev / Halley methods in Banach spaces and interior-point systems:** classical third-order
  corrector and rational/midpoint Halley steps applied to the full four-block primal-dual barrier
  KKT equations `F_μ(z, λ, v_L, v_U) = 0` of Wächter & Biegler (2006)
  ([filter-line-search.md](filter-line-search.md)). No code was copied from any external solver.

---

## 1. Motivation and overview

The filter interior-point method solves the barrier KKT system

$$
F_\mu(w) =
\begin{pmatrix}
\nabla f(z) + J(z)^\top \lambda - v_L + v_U + d_\mu \\
g(z) \\
(z - z_L) \odot v_L - \mu e \\
(z_U - z) \odot v_U - \mu e
\end{pmatrix} = 0,
\qquad w = (z, \lambda, v_L, v_U).
$$

Standard Newton solves the first-order linearization $F'_\mu(w)\,\Delta w_N = -F_\mu(w)$ and has
local quadratic convergence (order 2). Expanding $F_\mu(w + \Delta w) = 0$ to second order in
$\Delta w$ gives

$$
F'_\mu(w)\,\Delta w + \tfrac{1}{2} F''_\mu(w)[\Delta w, \Delta w] = -F_\mu(w).
$$

Because the Lagrangian Hessian, Jacobian, and KKT factorization $K(\delta_w, \delta_c)$ are
already computed for the Newton step $\Delta w_N$, a third-order correction can be obtained with
**one extra backsolve** (for Chebyshev and Rational Halley) or **one midpoint KKT factorization**
(for Full Matrix Halley), giving local **cubic convergence (order 3)** when the third-order
curvature is exact, and superlinear/accelerated convergence with derivative-free tensor models.

Every higher-order candidate step is tested by the exact same Wächter–Biegler filter acceptance
criterion (anchored to the Newton descent reference) and falls back cleanly to the standard Newton
step whenever rejected. Global convergence guarantees and the default `StepMethod::Newton` path
are unchanged.

---

## 2. Third-order curvature sources (`ThirdOrderSource`)

To form the second directional derivative $F''_\mu(w)[\Delta w_N, \Delta w_N]$ of the four-block
barrier KKT system, four quantities are required:

1. **Primal third-order directional derivative** $\nabla^3 L(z, \lambda)[\Delta z_N, \Delta z_N] \in \mathbb{R}^n$,
2. **Multiplier–constraint cross curvature** $2 \nabla^2(\Delta \lambda_N^\top g(z))\,\Delta z_N \in \mathbb{R}^n$,
3. **Constraint curvature** $c''_r = \Delta z_N^\top \nabla^2 g_r(z)\,\Delta z_N$ for $r = 1, \dots, m$,
4. **Exact complementarity curvature** $2\,\Delta z_N \odot \Delta v_{L,N}$ and $-2\,\Delta z_N \odot \Delta v_{U,N}$ (closed form, zero extra cost).

The solver provides four interchangeable sources (`SolveOptions::third_order`):

| Source | `m.solver_options` / Python | Cost per step | Hessian compatibility | Notes |
|---|---|---|---|---|
| `ThirdOrderSource::Exact` | `"exact"` (default) | 1 $O(\text{tape})$ forward+reverse sweep | Exact | Exact directional 3rd-order AD (`DiffModel::third_order_directional`) for all 17 scalar `Func`s plus cubic/bicubic spline tables (`Table::eval1_d3`, `eval2_d3`). |
| `ThirdOrderSource::Hosu { history }` | `"hosu"` (default `history = 5`) | $O(L \cdot \text{nnz}_H + L^2 n)$, **0 extra AD/Hessian evaluations** (fallback AD only if secant Gram is singular) | Exact | Welzel (2024) limited-memory symmetric PSB Higher-Order Secant Update from the last $L$ sparse Hessian differences, paired with secant constraint curvature & cross-term. |
| `ThirdOrderSource::SchnabelFrank { history }` | `"schnabel-frank"` (default `history = 5`) | $O(p^3 + p \cdot \text{nnz}_J + p \cdot \text{nnz}_H)$, **0 extra AD evaluations** | Exact, BFGS, L-BFGS | Schnabel–Frank (1984) low-rank tensor model fitted to the last $p \le L$ iterates $(z, \nabla f, g, J)$. |
| `ThirdOrderSource::FiniteDifference` | `"fd"` | 2 HVPs + 2 JVPs | Exact | Central directional finite difference of exact second-order HVP and JVP along $\Delta w_N$ (reference oracle). |

### 2.1 Exact directional third-order AD (`gekko-rs-autodiff`)

Along direction $d = \Delta z_N$, a forward pass propagates truncated Taylor jets
$(u, \dot{u}, \ddot{u})$ through every operation on the expression tape, where
$\ddot{u} = d^\top \nabla^2 u\, d$. Reading $\ddot{u}$ at the constraint roots immediately yields
$c''_r = \Delta z_N^\top \nabla^2 g_r(z)\,\Delta z_N$ with no extra work. A single reverse pass
simultaneously propagates first-, second-, and third-order adjoints $(\bar{u}, \dot{\bar{u}}, \ddot{\bar{u}})$
seeded at the objective and constraint multipliers $(\lambda, \Delta \lambda_N)$, returning the exact
sum $\nabla^3 L(z, \lambda)[d, d] + 2 \nabla^2(\Delta \lambda_N^\top g(z))\, d$ in $O(\text{tape})$
time and memory.

### 2.2 Limited-Memory PSB-HOSU (Welzel 2024)

The direct higher-order analogue of PSB/BFGS updates a symmetric 3-tensor $T \in \mathbb{R}^{n \times n \times n}$
to satisfy the Hessian secant equation $T[s_k] = Y_k$, where $s_k = z_k - z_{k-1}$ and
$Y_k = H(z_k, \lambda_k) - H(z_{k-1}, \lambda_{k-1})$ is formed directly from consecutive already-evaluated
Lagrangian Hessians (zero extra Hessian assemblies). On constrained problems ($m > 0$), constraint
curvature $c''$ and the multiplier–constraint cross term $2\nabla^2(\Delta\lambda^\top g)\Delta z$
are evaluated from stored past $(z, g, J)$ via `SchnabelFrank::evaluate_constraints_and_cross`
(zero extra AD sweeps, falling back to exact `constraint_curvature + hvp` only if the secant Gram
matrix is ill-conditioned).

Welzel (2024, eq. 4.16) gives the minimum-Frobenius-norm symmetric 3-tensor update $U$ satisfying
$U[u] = R$ for unit vector $u = s / \|s\|_2$ and symmetric residual matrix $R$:

$$
U_{abc} = A_{ab} u_c + A_{ac} u_b + A_{bc} u_a,
\qquad
A = R - \tfrac{1}{2}\bigl(u (R u)^\top + (R u) u^\top\bigr) + \tfrac{1}{3}(u^\top R u)\, u u^\top.
$$

Materializing $T$ would require $O(n^3)$ memory, and even storing dense $A_j$ would require $O(L n^2)$.
Instead, `LimitedHosu` (`crates/gekko-rs-solvers/src/halley.rs`) stores only the rolling window of
$L$ unit directions $u_q$, sparse normalized Hessian differences $\tilde{Y}_q = Y_q / \|s_q\|_2$,
and small $O(L^2)$ scalar/vector recursion coefficients so that each $A_j$ is represented **exactly**
as a linear combination of the sparse matrices $\tilde{Y}_q$ plus symmetric rank-2 terms
$u_q w_{j,q}^\top + w_{j,q} u_q^\top$. Rows are appended incrementally while the window fills,
sliding-window rebuilds are deferred lazily until contraction, and scratch/partner buffers are
reused in place. Storage is $O(L \cdot \text{nnz}_H + L^2 n)$, contraction $T[d, d]$ is exact to
machine precision against the dense $n^3$ Welzel oracle, and repeated collinear directions are
handled without singularity.

Because HOSU requires at least one past Hessian difference $(s_k, Y_k)$ to become ready, iteration 0
starts with a standard Newton step; HOSU activates from iteration 1 onward (and resets on watchdog
rollback or feasibility restoration).

### 2.3 Schnabel–Frank low-rank tensor model (1984)

For problems where exact Hessians are unavailable (`hessian_approximation limited-memory` or `bfgs`)
or where zero extra AD sweeps are desired, `SchnabelFrank` maintains the last $L$ iterates
$(z_j, \nabla f_j, g_j, J_j)$. At the current iterate $z$, it selects up to $p \le L$ linearly
independent past step directions $\hat{s}_i = (z_i - z) / \|z_i - z\|_2$ via Modified Gram–Schmidt
with angular independence threshold `SF_INDEP_TOL = 0.1` ($\approx 6^\circ$), builds the
$p \times p$ SPD quadratic Gram matrix $M_{ij} = (\hat{s}_i^\top \hat{s}_j)^2$, and fits the
minimum-Frobenius-norm rank-$p$ tensor interpolating the past gradient and constraint residuals:

$$
r^{(L)}_i = \frac{2}{\|s_i\|_2^2}\bigl(\nabla_z L(z_i, \lambda) - \nabla_z L(z, \lambda) - H_k s_i\bigr),
\qquad
r^{(g)}_i = \frac{2}{\|s_i\|_2^2}\bigl(g(z_i) - g(z) - J(z) s_i\bigr).
$$

Solving one tiny $p \times p$ SPD system $M \alpha = b$ with $b_i = (\hat{s}_i^\top \Delta z_N)^2$
gives both $\nabla^3 L[\Delta z_N, \Delta z_N] \approx \sum_i \alpha_i r^{(L)}_i$ and
$c'' \approx \sum_i \alpha_i r^{(g)}_i$ simultaneously. A second $p \times p$ SPD solve with the
linear Gram matrix $G_{ij} = \hat{s}_i^\top \hat{s}_j$ fits the multiplier–constraint cross term
$2 \nabla^2(\Delta \lambda_N^\top g)\,\Delta z_N$ from the stored Jacobians $J_i^\top \Delta \lambda_N$.
Total cost is $O(p^3 + p \cdot \text{nnz}_J + p \cdot \text{nnz}_H)$ with **zero** extra derivative
evaluations. Like HOSU, it starts with Newton on iteration 0 and activates once at least one past
iterate is stored.

---

## 3. Step rules (`StepMethod`)

Given the Newton step $\Delta w_N = (\Delta z_N, \Delta \lambda_N, \Delta v_{L,N}, \Delta v_{U,N})$
from the factored KKT matrix $K(\delta_w, \delta_c)$:

### 3.1 Chebyshev corrector (`StepMethod::Chebyshev`)

Solves $F'_\mu(w)\,\Delta w_C = -\tfrac{1}{2} F''_\mu(w)[\Delta w_N, \Delta w_N]$ by eliminating the
complementarity curvature into the primal block:

$$
\text{rhs}_z = -\tfrac{1}{2}\Bigl(\nabla^3 L[\Delta z_N, \Delta z_N] + 2 \nabla^2(\Delta \lambda_N^\top g)\,\Delta z_N\Bigr)
- \frac{\Delta z_N \odot \Delta v_{L,N}}{z - z_L}
- \frac{\Delta z_N \odot \Delta v_{U,N}}{z_U - z},
\qquad
\text{rhs}_\lambda = -\tfrac{1}{2} c'',
$$

with a **single extra backsolve** of the already-factored KKT matrix $K$, recovering
$\Delta v_{L,C}$ and $\Delta v_{U,C}$ explicitly in $O(n)$, and sets $\Delta w = \Delta w_N + \Delta w_C$.

### 3.2 Rational / Subspace Halley (`StepMethod::Halley`)

Forms the same Chebyshev corrector $\Delta w_C$ (same 1 extra backsolve), computes the
scale-weighted directional projection

$$
\rho = \operatorname{clamp}\!\left(\frac{\langle \Delta z_N, \Delta z_C \rangle_W}{\|\Delta z_N\|_W^2},\; -10,\; 0.5\right),
\qquad W = \operatorname{diag}\!\bigl((1 + |z_k|)^{-2}\bigr),
$$

and takes the Padé $[1/1]$ rational step

$$
\Delta w_H = \Delta w_N + \beta\,\Delta w_C, \qquad \beta = \frac{1}{1 - \rho} \in \bigl[\tfrac{1}{11},\, 2\bigr].
$$

In 1D this is **exact** Halley's method (and solves 1D bound complementarity $(z_U - z) v_U = \mu$
in a single step where Newton overshoots and Chebyshev stalls). In $\mathbb{R}^n$ it retains local
cubic convergence while naturally self-damping ($\beta < 1$) whenever $\Delta z_C$ opposes an
overshooting Newton step ($\rho < 0$).

### 3.3 Full Matrix / Midpoint Halley (`StepMethod::FullHalley`)

Evaluates the exact Jacobian and Lagrangian Hessian at the strictly interior midpoint
$w_{\text{mid}} = w + \tfrac{1}{2} \Delta w_N$ (falling back to Newton if any midpoint bound slack
or multiplier leaves the positive orthant), factors the midpoint KKT matrix
$F'_\mu(w_{\text{mid}}) = F'_\mu(w) + \tfrac{1}{2} F''_\mu(w)[\Delta w_N, \cdot] + O(\|\Delta w_N\|^2)$
with the **exact same sparsity pattern** as Newton on a dedicated `Kkt` workspace, checks exact
inertia $(n, m, 0)$, and solves

$$
F'_\mu(w_{\text{mid}})\,\Delta w_H = -F_\mu(w).
$$

This captures the full coupled matrix inverse $(I + \tfrac{1}{2} F'^{-1} F''[\Delta w_N])^{-1}$
in every direction simultaneously (not just along $\Delta z_N$), at the cost of one extra `(J, H)`
evaluation and one extra KKT factorization per accepted/attempted iteration.

---

## 4. Gating heuristics and filter safeguards (`HigherOrderGate`)

All candidate higher-order steps measure the **applied** scale-weighted perturbation ratio

$$
r = \frac{\|\Delta z_{\text{cand}} - \Delta z_N\|_W}{\|\Delta z_N\|_W}
  = \begin{cases}
    \beta\,\|\Delta z_C\|_W / \|\Delta z_N\|_W & \text{(Chebyshev / Rational Halley)}, \\
    \|\Delta z_H - \Delta z_N\|_W / \|\Delta z_N\|_W & \text{(Full Matrix Halley)},
    \end{cases}
$$

and are rejected back to Newton if:
- any component is non-finite, or $r > r_{\max}(\text{gate})$,
- bounds clip the candidate far more aggressively than Newton ($\alpha_{\max,H} < 0.5\,\alpha_{\max,N}$),
- the trial point fails evaluation or fails the Wächter–Biegler filter test `Ref::accept`.

Four gating heuristics (`SolveOptions::higher_order_gate`) control when a candidate is attempted:

| Gate | Condition to attempt | $r_{\max}$ | Backoff on rejection | Character |
|---|---|---|---|---|
| `HigherOrderGate::Adaptive` (default) | $\delta_w \le 10^2$ and backoff counter $= 0$ | `2.0` | 1st reject: 0 skips; 2nd: 1; 3rd: 2; 4th+: 4 (resets on accept or monotone $\mu$ step) | Skips heavily regularized iterates where $\delta_w I$ dominates $H$, allows mild regularization, respects Rational Halley self-damping, and backs off gently in ill-conditioned regions. |
| `HigherOrderGate::Always` | Every eligible iteration once source is ready | `10.0` | None | Maximum aggressiveness; relies purely on filter and ratio guard. |
| `HigherOrderGate::ResidualThreshold(tol)` | $\delta_w = 0$ and scaled KKT error $E_0 \le \text{tol}$ | `2.0` | None | Conservative local endgame acceleration (Newton globally, cubic locally). |
| `HigherOrderGate::CurvatureRatio { max_ratio, warmup }` | $\delta_w = 0$ and `local_iter >= warmup` | `max_ratio` | None | Warmup + strict curvature-ratio cap. |

---

## 5. Validation and GEKKO-bench benchmarks

### 5.1 Independent mathematical validation

- **Unit & FD checks (`gekko-rs-core` + `gekko-rs-autodiff`, 107 tests):** exact directional 3rd-order
  AD (`constraint_curvature` and `third_order_directional`) verified against 4th-order central
  finite differences across 40 randomized expression models (covering all 17 `Func`s) and cubic /
  bicubic spline tables.
- **Tensor oracle checks (`crates/gekko-rs-solvers/src/halley.rs`, 6 unit tests):**
  `LimitedHosu` matches a brute-force dense $O(n^3)$ Welzel eq. (4.16) oracle to `< 1e-12`,
  satisfies exact secant & symmetry, and handles collinear steps without singularity;
  `SchnabelFrank` interpolates cubic objectives and quadratic constraints to `< 1e-11`; Rational
  Halley solves 1D bound complementarity in 1 step (with applied `corr_ratio = 0.5`) where Chebyshev
  stalls; Full Matrix Halley achieves exact $\tfrac{1}{2}\epsilon\delta^2$ cubic error scaling.
- **Integration & convergence-order tests (`crates/gekko-rs-solvers/tests/halley.rs`, 8 tests):**
  verifies empirical convergence order $\ge 2.6$ (cubic vs Newton's $\approx 2.0$) on both
  unconstrained and constrained NLPs, Hock–Schittkowski optima across dense/sparse backends and all
  step methods/sources/gates/$\mu$-strategies, zero `Nlp::hessian` calls for BFGS/L-BFGS +
  Schnabel–Frank, safe fallback through feasibility restoration and domain boundaries, 60D sparse
  chained Rosenbrock, and pre-solve `UnsupportedFeature` validation.

### 5.2 GEKKO-bench results

Measured on release builds (`cargo build --release -p gekko-rs-gekko --features python`) against
[`BYU-PRISM/GEKKO-bench`](https://github.com/BYU-PRISM/GEKKO-bench) using GEKKO's default
tolerances (`RTOL = OTOL = 1e-6`, `MAX_ITER = 250`, `MAX_TIME = 5 s`) on:
- **Combined NLP corpus (198 problems):** `N1` (122 Hock–Schittkowski NLPs) + `ILS1` (22
  line-search stress tests) + `IE1` (54 NIST nonlinear regression problems),
- **`smoke` suite (50 problems):** mixed LP / QP / NLP / MILP / MIQP / MINLP.

Columns report: **OK/Tot** (matched/better objective or expected infeasible/unbounded), **Wrs**
(converged to a worse local optimum), **Fail** (failed to converge), **Com** (common solved
subset vs baseline), **Iters / ΔIt%** (total iterations on common subset), **SGM / ΔSGM%**
(shifted geometric mean of iterations with shift 10), **W/T/L** (wins / ties / losses on
iterations), **Time / ×Base** (solver time on common subset), and **Acc/Att (Acc%)** (higher-order
steps accepted / attempted).

#### Combined NLP corpus (`N1` + `ILS1` + `IE1` = 198 problems, `mu_strategy="adaptive"`)

| Config | OK/198 | Wrs | Fail | Com | Iters (Δ%) | SGM (Δ%) | W/T/L | Time (ms / ×Base) | Acc/Att (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `newton` (baseline) | 173/198 | 13 | 12 | 173 | 3528 (+0.0%) | 14.79 (+0.0%) | 0/173/0 | 371.0 (1.00x) | — |
| `cheb-exact (adaptive)` | **182/198** | 9 | 7 | 170 | 2943 (-14.4%) | 12.15 (-16.7%) | 126/26/18 | 363.8 (0.98x) | 2646/3756 (70.4%) |
| `halley-exact (adaptive)` | **180/198** | 11 | 7 | 170 | **2825 (-18.7%)** | **11.70 (-20.7%)** | **137/20/13** | **300.8 (0.86x)** | 1783/2697 (66.1%) |
| `full-halley (adaptive)` | 177/198 | 11 | 10 | 169 | **2716 (-20.9%)** | 11.88 (-18.9%) | 133/18/18 | 459.2 (1.27x) | 2695/3357 (80.3%) |
| `cheb-hosu (adaptive)` | 179/198 | 10 | 9 | 170 | 3023 (-7.8%) | 12.53 (-12.7%) | 117/38/15 | 434.9 (1.19x) | 1589/2767 (57.4%) |
| `halley-hosu (adaptive)` | **181/198** | 10 | 7 | 171 | 3018 (-9.0%) | 12.51 (-13.4%) | 106/39/26 | 408.4 (1.11x) | 1361/2390 (56.9%) |
| `cheb-sf (adaptive)` | 177/198 | 14 | 7 | 169 | 3309 (-4.4%) | 13.37 (-9.4%) | 90/52/27 | 363.8 (1.07x) | 1915/3098 (61.8%) |
| `halley-sf (adaptive)` | **180/198** | 12 | 6 | 169 | 2757 (-15.6%) | 12.43 (-13.4%) | 104/37/28 | **303.3 (0.91x)** | 2140/3175 (67.4%) |
| `halley-fd (adaptive)` | 180/198 | 11 | 7 | 171 | 2807 (-19.8%) | 11.58 (-21.8%) | 139/19/13 | 398.8 (1.10x) | 1776/2739 (64.8%) |
| `cheb-exact (always)` | 181/198 | 12 | 5 | 171 | 2813 (-18.7%) | 12.24 (-16.3%) | 126/20/25 | 349.6 (0.94x) | 2867/4114 (69.7%) |
| `halley-exact (always)` | 179/198 | 12 | 7 | 170 | 2713 (-21.9%) | 11.58 (-21.6%) | 138/17/15 | 319.4 (0.91x) | 2430/3926 (61.9%) |
| `halley-exact (res<=1.0)` | 173/198 | 13 | 12 | 173 | 3225 (-8.6%) | 13.55 (-8.4%) | 85/84/4 | 363.5 (0.98x) | 650/1393 (46.7%) |
| `halley-exact (ratio<=1.0,w0)` | 173/198 | 14 | 11 | 169 | 3313 (-4.1%) | 12.82 (-13.0%) | 137/20/12 | 342.5 (0.99x) | 1042/3569 (29.2%) |
| `full-halley (always)` | 174/198 | 13 | 11 | 167 | **2476 (-26.8%)** | **11.22 (-22.8%)** | 135/15/17 | 458.3 (1.28x) | 3158/4214 (74.9%) |
| `halley-hosu (always)` | 178/198 | 13 | 7 | 167 | 2743 (-18.4%) | 12.05 (-16.5%) | 114/28/25 | 404.8 (1.11x) | 1946/4092 (47.6%) |
| `halley-sf (always)` | **183/198** | 10 | 5 | 170 | 3228 (-6.5%) | 13.20 (-9.8%) | 100/32/38 | 358.2 (0.98x) | 2576/4069 (63.3%) |

History-length sensitivity under `adaptive` gating confirmed `DEFAULT_THIRD_ORDER_HISTORY = 5`:
- HOSU: `h=3` (`182/198`, `+2.5%` iters, `-10.1%` SGM, `1.18x`), **`h=5`** (`181/198`, `-9.0%` iters, `-13.4%` SGM, `1.11x`), `h=8` (`180/198`, `-3.3%` iters, `-11.4%` SGM, `1.31x`).
- Schnabel–Frank: `h=3` (`178/198`, `-4.8%` iters, `-10.4%` SGM, `0.99x`), **`h=5`** (`180/198`, `-15.6%` iters, `-13.4%` SGM, `0.91x`), `h=8` (`180/198`, `-11.4%` iters, `-11.9%` SGM, `0.90x`).

#### Per-set highlights (`adaptive` gate vs `newton`)

| Set | `newton` | `halley-exact (adaptive)` | `cheb-exact (adaptive)` | `full-halley (adaptive)` | `halley-hosu (adaptive)` | `halley-sf (adaptive)` |
|---|---|---|---|---|---|---|
| **`N1`** (122 HS) | 113/122 (1641 it, 120 ms) | 113/122 (**-24.1% it**, **0.85x**, 89/19/5) | **115/122** (-21.1% it, 0.88x) | 114/122 (-11.4% it, 1.31x) | 114/122 (-16.8% it, 1.43x) | **115/122** (-17.2% it, 0.93x) |
| **`ILS1`** (22 stress) | 19/22 (503 it, 47 ms) | **21/22** (-5.9% it, 0.97x; `always`: **22/22**) | 20/22 (-7.6% it, 0.99x) | 19/22 (**-29.4% it**, 15/3/0, 1.18x) | **21/22** (-15.0% it, -21.3% SGM) | **21/22** (+0.4% it, -11.0% SGM, 0.96x) |
| **`IE1`** (54 NIST) | 41/54 (1384 it, 204 ms) | **46/54** (-16.7% it, -25.2% SGM, **0.83x**) | **47/54** (-8.7% it, -16.4% SGM, 1.04x) | 44/54 (**-29.1% it**, 89.8% acc, 1.27x) | **46/54** (+4.1% it, -3.6% SGM, 0.92x) | 44/54 (-19.9% it, 0.88x) |
| **`smoke`** (50 mixed) | 47/50 (14717 it, 5190 ms) | 46/50 (-22.6% it, -16.6% SGM, **0.92x**) | 46/50 (**-27.0% it**, **0.90x**) | **48/50** (-21.8% it, 1.16x) | 45/50 (-17.2% it, 1.41x) | 44/50 (-19.1% it, **0.92x**) |

#### Monotone barrier strategy (`mu_strategy="monotone"`, 198 NLPs) and quasi-Newton + Schnabel–Frank

| Config | OK/198 | Com | Iters (Δ%) | SGM (Δ%) | W/T/L | Time (ms / ×Base) | Acc/Att (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `newton (monotone-mu)` | 168/198 | 168 | 3362 (+0.0%) | 14.77 (+0.0%) | 0/168/0 | 376.0 (1.00x) | — |
| `cheb-exact (mono, adapt)` | **179/198** | 168 | 2899 (-13.8%) | 12.29 (-16.8%) | 125/31/12 | 348.4 (0.93x) | 2726/3760 (72.5%) |
| `halley-exact (mono, adapt)` | 174/198 | 166 | 2800 (-16.0%) | 12.05 (-18.6%) | 134/19/13 | **296.9 (0.83x)** | 1862/2751 (67.7%) |
| `full-halley (mono, adapt)` | 171/198 | 166 | **2524 (-24.2%)** | **11.74 (-20.6%)** | 135/19/12 | 426.1 (1.17x) | 2772/3310 (83.7%) |
| `halley-hosu (mono, adapt)` | 177/198 | 167 | 3101 (-2.3%) | 13.26 (-8.3%) | 101/42/24 | 426.4 (1.15x) | 1519/2565 (59.2%) |
| `halley-sf (mono, adapt)` | 175/198 | 165 | 3023 (-3.2%) | 13.48 (-6.2%) | 83/49/33 | 314.6 (0.93x) | 2246/3332 (67.4%) |
| `bfgs-newton` | 153/198 | 153 | 5593 (+0.0%) | 25.37 (+0.0%) | 0/153/0 | 492.9 (1.00x) | — |
| `bfgs-halley-sf (adapt)` | **158/198** | 150 | 5229 (-0.7%) | 24.82 (+0.5%) | 64/38/48 | 606.0 (1.38x) | 6232/7713 (80.8%) |
| `lbfgs-newton` | 148/198 | 148 | 4640 (+0.0%) | 21.95 (+0.0%) | 0/148/0 | 361.1 (1.00x) | — |
| `lbfgs-halley-sf (adapt)` | 143/198 | 142 | 4080 (-0.3%) | 20.41 (-1.3%) | 61/35/46 | 415.1 (1.24x) | 7326/9160 (80.0%) |

#### Pure continuous NLPs vs GEKKO+IPOPT (`N1 + ILS1 + IE1 + IN1` = 228 NLPs, zero MILP/MINLP)

Comparing GEKKO 1.3.3 local IPOPT (`SOLVER=3`) against Rust Newton and Halley variants (including
the optimized zero-extra-Hessian / zero-AD-secant HOSU; `common = 187` for the IPOPT table,
`common = 199–203` for the HOSU ablation):

| Solver | OK/228 | Com Iters (vs IPOPT / vs Rust-N) | SGM | Solve (ms) | ×IPOPT | ×Rust-N |
|---|---:|---:|---:|---:|---:|---:|
| `gekko-ipopt (SOLVER=3)` | 205/228 | 4195 (+0.0% / +14.4%) | 17.18 | 16,916.9 | 1.00x | 9.44x |
| `rust-newton` | 203/228 | 3667 (-12.6% / +0.0%) | 14.98 | 1,791.9 | 0.11x | 1.00x |
| `rust-halley-exact (adapt)` | **210/228** | **2912 (-30.6% / -20.6%)** | **11.86** | **1,540.2** | **0.09x** | **0.86x** |
| `rust-cheb-exact (adapt)` | **212/228** | 3107 (-25.9% / -15.3%) | 12.49 | 1,603.8 | 0.09x | 0.90x |
| `rust-full-halley (adapt)` | 207/228 | 2943 (-29.8% / -19.7%) | 12.25 | 2,009.3 | 0.12x | 1.12x |
| `rust-halley-sf (adapt)` | **210/228** | 3108 (-25.9% / -15.2%) | 13.00 | 1,618.4 | 0.10x | 0.90x |
| `rust-halley-hosu` *(orig)* | **211/228** | 3555 (-10.3% vs Rust-N, com=201) | 13.14 | 2,461.2 | — | 1.21x |
| `rust-halley-hosu` *(optimized)* | 209/228 | 3580 (-8.1% vs Rust-N, com=199) | 13.40 | **1,846.7** | — | **0.92x** |

#### Nonlinear MPC (`IMODE=6`, `NODES=3`, 6 benchmarks) and Dynamic ODE Estimation (`IE2 + IE3` = 68 NLPs, 243–1446 vars)

| Solver | MPC OK/6 | MPC Iters | MPC Solve (ms / ×Rust-N) | ODE `IE2+IE3` OK/68 | ODE ΔIt% (vs Rust-N) | ODE Solve (ms / ×Rust-N) |
|---|---:|---:|---:|---:|---:|---:|
| `gekko-ipopt` | 6/6 | 182 | 1,758.3 (3.42x) | 56/68 | +4.0% | 11,641.7 (2.82x) |
| `rust-newton` | 6/6 | 202 | 513.4 (1.00x) | 58/68 | +0.0% | 5,369.6 (1.00x) |
| `rust-cheb-exact` | 6/6 | 163 | 441.7 (0.86x) | 56/68 | -1.8% | 5,368.9 (1.14x) |
| `rust-halley-exact` | 6/6 | 140 | 388.5 (0.76x) | 53/68 | -20.6% | 4,029.2 (0.95x) |
| `rust-full-halley` | 6/6 | 183 | 542.8 (1.06x) | **59/68** | **-29.1%** | **5,033.3 (0.94x)** |
| `rust-halley-hosu` *(opt)* | 6/6 | **133** | **381.7 (0.74x)** | **59/68** | -6.6% | 5,903.3 (1.13x) |
| `rust-halley-sf` | 6/6 | 150 | 386.5 (0.75x) | 56/68 | -10.6% | 5,594.4 (1.28x) |

#### Large-scale scaling up to 100,000 variables (release build)

| Family & Size | `newton` | `halley-exact` | `halley-sf` | `halley-hosu` *(opt)* | `full-halley` |
|---|---|---|---|---|---|
| **Chained Rosenbrock** $n=100\text{k}$ | 11 it / 2,500 ms (241 MB) | **9 it / 2,116 ms (0.85x, 255 MB)** | 11 it / 2,964 ms (1.19x) | 10 it / 2,537 ms (1.01x) | 10 it / 2,975 ms (1.19x, 276 MB) |
| **Exp-Cubic Chain** $n=100\text{k}$, $m=50\text{k}$ *(warm med-3)* | 6 it / 1,260 ms | 4 it / 1,264 ms (1.00x) | **5 it / 1,236 ms (0.98x)** | 6 it / 1,492 ms (1.18x) | 4 it / 1,474 ms (1.17x) |
| **Arrhenius CSTR MPC** $n=100\text{k}$, $m=66.7\text{k}$ | 8 it / 3,892 ms (467 MB) | **4 it / 2,567 ms (0.66x, 482 MB)** | 8 it / 3,946 ms (1.01x, 502 MB) | 8 it / 4,081 ms (1.05x, 534 MB) | 4 it / 4,016 ms (1.03x, 596 MB) |
| **2D Bratu PDE OCP** $n=24.2\text{k}$, $m=12.1\text{k}$ ($O(n^{1.5})$ fill-in) | 7 it / 11,947 ms (98.5% KKT) | 6 it / 11,437 ms (0.96x) | 6 it / 11,221 ms (0.94x) | **6 it / 11,107 ms (0.93x)** | 6 it / 24,915 ms (**2.09x**) |

### 5.3 Practical guidance

- **Best all-around:** `step_method="halley"`, `third_order="exact"`, `higher_order_gate="adaptive"` —
  gains +7 solved problems on the 228 continuous NLPs, cuts shifted-geomean iterations by **20.2%**,
  runs **14% faster** (`0.86x`) than Rust Newton (**11× faster** than GEKKO+IPOPT), beats Newton at
  **`0.66x`** on 100,002-variable CSTR MPC, and adds only `+15 MB` RSS at $n = 100\text{k}$.
- **Zero extra AD sweeps (or quasi-Newton Hessians):** `step_method="halley"`,
  `third_order="schnabel-frank"` (`0.90x` on 228 NLPs, `0.75x` on MPC, `0.63x` on $n=5000$ Powell
  Singular) and optimized `third_order="hosu"` (`0.92x` on 228 NLPs, `0.74x` on MPC, `0.93x` on
  24.2k-var 2D Bratu PDE). Under dense BFGS, Schnabel–Frank improves solve rate by +5 (`153 -> 158/198`),
  while iteration savings are modest because an undamped BFGS update already absorbs the latest
  secant step's residual ($r^{(L)}_1 = 0$).
- **Where Newton overtakes higher-order methods:**
  - `full-halley` on problems with heavy sparse KKT fill-in (e.g., 2D PDEs where KKT factorization
    is `98.5%` of runtime → `full-halley` drops to **`2.09x`**, whereas 1-factorization Halley
    methods all win at `0.93x–0.96x` because 3rd-order AD is only `0.7%` of runtime!).
  - 1D banded problems at $n \ge 100\text{k}$ where iteration reduction is modest ($\le 33\%$) and
    3rd-order tape / history arrays spill L3 cache into DRAM (e.g., `Exp-Cubic 100k` where
    `halley-exact` ties Newton at `1.00x` and `hosu`/`full-halley` reach `1.17x–1.18x`).
- **Zero-regression conservative mode:** `higher_order_gate="residual"` with
  `higher_order_tol=1.0` matches Newton's solve rate identically with 87 wins vs 4 losses, `-7.3%`
  iterations, and `0.97x` time.

---

## 6. Known limitations

- Higher-order steps are implemented only in the robust filter interior-point method
  (`Algorithm::Filter`); selecting a non-Newton `StepMethod` with `Algorithm::Interim` returns
  `UnsupportedFeature` before solving.
- `StepMethod::FullHalley` requires `HessianApproximation::Exact` and `ThirdOrderSource::Exact`;
  `ThirdOrderSource::Exact`, `Hosu`, and `FiniteDifference` require `HessianApproximation::Exact`.
  Incompatible combinations are rejected before solving.
- Higher-order steps are disabled inside the feasibility restoration subproblem and reset history
  on watchdog rollback and restoration return.
- Non-smooth functions (`abs` at 0, piecewise spline knot discontinuities in APMonitor's
  unequally-spaced `cspline`) have zero or discontinuous third derivatives; the filter safeguard
  and `Adaptive` gate fall back cleanly to Newton at such points.

