# Higher-order Halley-family steps and third-order tensor approximations

**Status:** implemented and **enabled by default** (`StepMethod::HalleyShamanskii` +
`ThirdOrderSource::Exact` + `HigherOrderGate::Adaptive`, automatically using
`ThirdOrderSource::SchnabelFrank` when `hessian_approximation` is `bfgs` or `limited-memory`) ·
**Code:** `crates/gekko-rs-core/src/table.rs`, `crates/gekko-rs-autodiff/src/{local.rs,lib.rs}`,
`crates/gekko-rs-solvers/src/{halley.rs,filter.rs,nlp.rs,ipm.rs}`,
`crates/gekko-rs-gekko/src/{lower.rs,python.rs}`, `python/gekko_rust/solve.py`

**Sources and provenance:**
- **Limited-Memory PSB Higher-Order Secant Update (HOSU):** F. Welzel, "Quasi-Newton methods for
  higher-order derivatives", *SIAM J. Optim.* 34(2) (2024), eq. (4.16),
  `10.1137/23M1549687`.
- **Schnabel–Frank Low-Rank Tensor Model:** R. B. Schnabel and P. D. Frank, "Tensor methods for
  nonlinear equations", *SIAM J. Numer. Anal.* 21(5) (1984) 815–843; A. Bouaricha and R. B.
  Schnabel, "Algorithm 768: TENSOLVE", *ACM Trans. Math. Softw.* 23(2) (1997) 174–195.
- **Halley–Shamanskii refinement:** B. Kchouk and J.-P. Dussault, "The Chebyshev–Shamanskii method
  for solving systems of nonlinear equations", *J. Optim. Theory Appl.* 157 (2013) 148–167; "A new
  family of high-order directions for unconstrained optimization inspired by Chebyshev and
  Shamanskii methods", *Optim. Methods Softw.* 29(1) (2014) 68–87.
- **Chebyshev / Halley methods in Banach spaces and interior-point systems:** classical third- and
  fourth-order corrector and rational/midpoint Halley steps applied to the full four-block
  primal-dual barrier KKT equations `F_μ(z, λ, v_L, v_U) = 0` of Wächter & Biegler (2006)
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
**one extra backsolve** (Chebyshev and Rational Halley), a **fourth-order refinement** with one
additional backsolve at the Halley trial point (Halley–Shamanskii), or a coupled full-matrix
Halley step with **one midpoint KKT factorization** (Full Matrix Halley).

Every higher-order candidate step is tested by the exact same Wächter–Biegler filter acceptance
criterion (anchored to the Newton descent reference) and falls back cleanly to Halley / standard
Newton whenever rejected, preserving global convergence guarantees.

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
| `ThirdOrderSource::Exact` | `"exact"` (**default**) | 1 $O(\text{tape})$ forward+reverse sweep | Exact *(auto-falls back to Schnabel–Frank under BFGS/L-BFGS)* | Exact directional 3rd-order AD (`DiffModel::third_order_directional`) for all 17 scalar `Func`s plus cubic/bicubic spline tables (`Table::eval1_d3`, `eval2_d3`). Active from iteration 1 with no secant warm-up lag. |
| `ThirdOrderSource::SchnabelFrank { history }` | `"schnabel-frank"` (default `history = 5`) | $O(p^3 + p \cdot \text{nnz}_J + p \cdot \text{nnz}_H)$, **0 extra AD evaluations** | Exact, BFGS, L-BFGS | Schnabel–Frank (1984) low-rank tensor model fitted to the last $p \le L$ iterates $(z, \nabla f, g, J)$. Avoids extra AD sweeps on memory-bandwidth-bound 100k-var problems. |
| `ThirdOrderSource::Hosu { history }` | `"hosu"` (default `history = 5`) | $O(L \cdot \text{nnz}_H + L^2 n)$, **0 extra AD/Hessian evaluations** (fallback AD only if secant Gram is singular) | Exact | Welzel (2024) limited-memory symmetric PSB Higher-Order Secant Update from the last $L$ sparse Hessian differences, paired with secant constraint curvature & cross-term. |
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

### 3.3 Halley–Shamanskii (`StepMethod::HalleyShamanskii`, default)

Follows Kchouk & Dussault (2013/2014): first computes the Rational Halley trial point
$w_H = w + \alpha_H \Delta w_H$ using one extra backsolve, checks filter acceptance, and evaluates
the barrier KKT residual $F_\mu(w_H)$ (which is already needed if the Halley step is taken). When
the iterate is in the unregularized local basin ($\delta_w = 0$, $\alpha_H \ge 0.9$, and moderate
third-order correction $r \le 0.5$, or whenever `HigherOrderGate::Always` is forced) and $w_H$
does not already satisfy the KKT tolerance, it solves one additional Shamanskii refinement
backsolve reusing the **exact same factored Newton KKT matrix** $F'_\mu(w)$:

$$
F'_\mu(w)\,\Delta w_S = -F_\mu(w_H).
$$

With exact third derivatives (`ThirdOrderSource::Exact`, the default), this raises the local
convergence order from **3 (cubic) to 4 (quartic)** without an additional KKT factorization or
Hessian evaluation, while cleanly falling back to the already-accepted Halley step $w_H$ (reusing
the already-evaluated $F_\mu(w_H)$ with zero wasted derivative calls) when regularized, heavily
bound-clipped, or outside the local basin. The Shamanskii candidate $w_S = w_H + \alpha_S \Delta w_S$
is accepted only when $\|\Delta z_S\|_W \le \|\alpha_H \Delta z_H\|_W$, $\alpha_S \ge 0.5$,
feasibility does not regress ($\theta_S \le \max(\theta_H, \text{tol})$ with strict improvement
$\theta_S < \theta_H$ or $\varphi_S < \varphi_H$), and the filter accepts
$(\alpha_S, \theta_S, \varphi_S)$.

### 3.4 Full Matrix / Midpoint Halley (`StepMethod::FullHalley`)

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

## 4. Gating heuristics, LP/QP bypass, and filter safeguards (`HigherOrderGate`)

**Automatic LP / QP / MILP / MIQP bypass:** on problems whose compiled expression tape has
at-most-quadratic objective and linear constraints (`Nlp::is_quadratic()` / `DiffModel::is_qp()`),
all third derivatives of the objective and second/third derivatives of the constraints vanish
identically ($f''' \equiv 0$, $g'' \equiv 0$). `ModelNlp::constraint_curvature` and
`ModelNlp::third_order_directional` short-circuit immediately with zero AD sweeps, and under any
gate other than `HigherOrderGate::Always`, `HigherOrderState` disables higher-order trials
altogether so LPs, QPs, MILPs, and MIQPs execute the exact Newton path with zero overhead.
Per-iteration work buffers (`c_dd`, `tvvp`, trial vectors, Shamanskii dual vectors) are also
pre-allocated once per solve in `HigherOrderScratch`.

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
| `HigherOrderGate::Adaptive` (default) | Non-quadratic model, $\delta_w \le 10^2$, and backoff counter $= 0$ | `2.0` | 1st reject: 0 skips; 2nd: 1; 3rd: 2; 4th+: 4 (resets on accept or monotone $\mu$ step) | Zero overhead on LPs/QPs/MILPs/MIQPs; skips heavily regularized iterates where $\delta_w I$ dominates $H$; gates Shamanskii refinement to the unregularized local basin ($\delta_w = 0, \alpha_H \ge 0.9, r \le 0.5$); backs off gently in ill-conditioned regions. |
| `HigherOrderGate::Always` | Every eligible iteration once source is ready (including LP/QP) | `10.0` | None | Maximum aggressiveness; relies purely on filter and ratio guard. |
| `HigherOrderGate::ResidualThreshold(tol)` | Non-quadratic model, $\delta_w = 0$, and scaled KKT error $E_0 \le \text{tol}$ | `2.0` | None | Conservative local endgame acceleration (Newton globally, cubic locally). |
| `HigherOrderGate::CurvatureRatio { max_ratio, warmup }` | Non-quadratic model, $\delta_w = 0$, and `local_iter >= warmup` | `max_ratio` | None | Warmup + strict curvature-ratio cap. |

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

#### Complete 302-NLP Continuous Suite (`N1 + ILS1 + IE1 + IN1` + 6 Nonlinear MPC + `IE2 + IE3` ODEs)

Head-to-head comparison of all Rust step rules and third-order sources (all with `Adaptive` gate;
release build) across all 302 continuous NLPs:

| Method (`step_method` / `third_order`) | 228 NLPs OK / ×Newt | 6 MPC OK / ×Newt | 68 ODEs OK / ×Newt | **All 302 OK (Fail)** | **All 302 ΔIt% (SGM)** | **All 302 Solve (ms / ×Newt)** |
|---|---:|---:|---:|---:|---:|---:|
| `newton` *(baseline)* | 203/228 / 1.00x | 6/6 / 1.00x | 58/68 / 1.00x | 267/302 (13 fail) | +0.0% (16.62) | 8,218.2 (1.00x) |
| **`halley-shamanskii` / `exact`** *(default)* | **213/228 (4 fail) / 0.89x** | **6/6 / 0.74x** | 55/68 (0 fail) / **0.98x** | **274/302 (4 fail)** | **-23.3% (12.52)** | **7,407.0 (0.94x)** |
| `halley` / `exact` | 210/228 / 0.90x | **6/6 / 0.72x** | 53/68 (0 fail) / **0.96x** | 269/302 (7 fail) | -19.5% (13.17) | **6,475.2 (0.92x)** |
| `halley-shamanskii` / `schnabel-frank` | 210/228 / **0.87x** | 6/6 / 0.76x | 54/68 / 1.08x | 270/302 (7 fail) | -21.6% (12.81) | 7,241.8 (0.99x) |
| `halley` / `schnabel-frank` | 210/228 / 0.91x | 6/6 / 0.75x | 56/68 / 1.05x | 272/302 (7 fail) | -14.7% (14.15) | 7,072.3 (0.99x) |
| `chebyshev` / `exact` | 212/228 / 0.89x | 6/6 / 0.82x | 56/68 (0 fail) / 1.14x | **274/302** (7 fail) | -12.0% (14.23) | 7,968.2 (1.05x) |
| `halley` / `hosu` *(optimized)* | 209/228 / 0.98x | 6/6 / 0.75x | **59/68 (0 fail)** / 1.15x | **274/302** (7 fail) | -8.7% (14.92) | 8,683.5 (1.08x) |
| `halley-shamanskii` / `hosu` | 208/228 / 0.93x | 6/6 / 0.75x | 58/68 / 1.12x | 272/302 (11 fail) | -17.7% (13.87) | 8,328.2 (1.05x) |
| `full-halley` / `exact` | 207/228 / 1.14x | 6/6 / 1.01x | **59/68** / **0.96x** | 272/302 (11 fail) | -21.6% (13.46) | 8,262.0 (1.01x) |

#### Full 6-class `GEKKO-bench` `core` suite (454 problems: 83 LP, 75 QP, 143 NLP, 64 MILP, 34 MIQP, 55 MINLP)

Evaluated with rotated per-problem interleaved execution (`MAX_TIME = 3 s`, `MAX_ITER = 250`) using
the paired **robustness + speed** protocol: per-class `# solved` with full accounting reconciliation
(all 454 rows accounted for; 31–32 empty `solver_time` rows are 26 missing-`matplotlib` + 4
missing-`scipy` native scripts, 1 unsupported feature, and 0–1 hard subprocess timeouts),
**common-solved geometric mean and median** (`0.1 ms` floor, `N_common = 286` across all 5 solvers),
and **Dolan–Moré performance profiles** ($\tau = \log_2(t_{p,s}/\min_k t_{p,k})$, `0.1 ms` floor):

| Solver (`Adaptive` gate) | LP / QP / NLP / MILP / MIQP / MINLP | **OK / 454** | Com GMean (`×N`) | Com Median (`×N`) | NLP GMean (`×N`) | MINLP GMean (`×N`) | 5-Way DM `τ=0.25 / 0.5 / ∞` | **5-Way DM AUC[0,2]** | **2-Way DM AUC vs N (ALL / NLP)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `newton` *(baseline)* | 62 / 66 / 92 / 28 / 19 / 28 | 295 | 6.71 ms (1.00x) | 6.88 ms (1.00x) | 3.90 ms (1.00x) | 21.41 ms (1.00x) | 71.8% / 84.4% / 95.8% | 0.8694 | — |
| **`hs-exact`** *(default)* | 61 / 66 / **96** / 27 / 19 / 28 | **297** | **6.57 ms (0.98x)** | **6.58 ms (0.96x)** | **3.69 ms (0.95x)** | **21.08 ms (0.98x)** | **77.9% / 88.0% / 96.4%** | **0.8871** | **+0.0203 / +0.0703** |
| `halley-exact` | 61 / 66 / **96** / 27 / 19 / 28 | **297** | 6.72 ms (1.00x) | 6.65 ms (0.97x) | **3.67 ms (0.94x)** | 21.83 ms (1.02x) | 73.7% / 86.4% / 96.4% | 0.8729 | +0.0059 / +0.0776 |
| `cheb-exact` | 61 / 66 / 95 / 28 / 19 / 27 | 296 | 6.73 ms (1.00x) | 7.01 ms (1.02x) | 3.74 ms (0.96x) | 23.69 ms (1.11x) | 72.7% / 85.1% / 96.1% | 0.8694 | +0.0009 / +0.0546 |
| `hs-sf` | 61 / 66 / 93 / 28 / 19 / 28 | 295 | 6.88 ms (1.03x) | 7.32 ms (1.06x) | 4.11 ms (1.06x) | 23.61 ms (1.10x) | 72.7% / 83.4% / 95.8% | 0.8596 | −0.0146 / −0.0164 |

The two 1-problem differences on LP (`L2/cplex1`) and MILP (`IM6/dcap342_500`) both ran with
`halley_attempted = 0` (identical Newton path) right at the `3.000 s` timeout boundary; LP (`0.99x`),
QP (`1.00x`), MILP (`0.98x`), and MIQP (`1.00x`) confirm zero overhead from the quadratic auto-bypass.

#### Complete 8-variant NLP (143 problems) & 6-variant MINLP (55 problems) interleaved comparison

Because all 256 LP / QP / MILP / MIQP problems bypass higher-order work identically under
`Adaptive` gating, all remaining methods (`halley-hosu`, `hs-hosu`, `halley-sf`, `full-halley`,
and conservative residual-gated `hs-res1`) were benchmarked head-to-head via rotated interleaved
execution on all 143 `core` NLPs (`N_common = 86`) and 55 `core` MINLPs (`N_common = 27`):

| Solver | NLP OK/143 | NLP GMean (`×N`) | `<1 ms` / `1–10` / `10–100` / `>100 ms` | **NLP 8-Way DM AUC** (`2-Way Δ`) | MINLP OK/55 | MINLP GMean / Med (`×N`) | **MINLP 6-Way DM AUC** |
|---|---:|---:|---|---:|---:|---:|---:|
| `newton` *(baseline)* | 92 | 4.39 ms (1.00x) | `1.00x / 1.00x / 1.00x / 1.00x` | 0.6794 (—) | **28** | 1.00x / 1.00x | 0.8567 |
| **`hs-exact`** *(default)* | **96** | 4.06 ms (0.93x) | `1.03x / 0.90x / 0.90x / 0.76x` | 0.7521 (+0.0854) | **28** | **1.00x / 0.88x** | **0.8656** |
| **`halley-exact`** | **96** | **3.90 ms (0.89x)** | **`1.02x / 0.91x / 0.81x / 0.71x`** | **0.7852 (+0.1080)** | **28** | 1.09x / 0.97x | 0.7973 |
| `hs-res1` *(residual ≤ 1)* | 92 | 4.09 ms (0.93x) | `1.04x / 0.91x / 0.91x / 0.73x` | 0.7208 (+0.0496) | — | — | — |
| `halley-sf` | **96** | 4.72 ms (1.08x) | `1.17x / 1.10x / 1.01x / 0.94x` | 0.6915 (+0.0036) | **28** | 1.21x / 0.95x | 0.7313 |
| `full-halley` | **96** | 5.09 ms (1.16x) | `1.16x / 1.29x / 1.16x / 0.96x` | 0.6187 (−0.0464) | 27 | 1.03x / 1.16x | 0.8027 |
| `hs-hosu` | 94 | 5.18 ms (1.18x) | `1.50x / 1.14x / 1.04x / 0.84x` | 0.6121 (−0.0758) | — | — | — |
| `halley-hosu` | 94 | 5.44 ms (1.24x) | `1.82x / 1.19x / 0.95x / 0.82x` | 0.5943 (−0.0899) | 27 | 1.21x / 1.12x | 0.6942 |

Key takeaways exposed by the paired geometric-mean & Dolan–Moré protocol:
- **`hs-exact` vs `halley-exact`:** `halley-exact` is strictly fastest on pure NLPs (`0.89x` GMean,
  `0.71x` on `>100 ms` NLPs, `#1` Dolan–Moré `0.7852`) because it avoids the extra Shamanskii
  `eval(f, g, grad, jac)` on medium NLPs where outer barrier-$\mu$ updates govern the iteration
  count. Conversely, **`hs-exact` is the only higher-order method beating Newton on MINLP**
  (`0.88x` median, `AUC = 0.8656` vs Newton `0.8567` and `halley-exact` `0.7973`, `-15.2%` iters)
  and is **#1 overall across all 6 classes (454 problems)** (`0.98x` GMean, `0.96x` median,
  `AUC = 0.8871`).
- **HOSU (`halley-hosu`, `hs-hosu`) & Schnabel–Frank (`halley-sf`, `hs-sf`):** both exhibit a sharp
  scale split hidden by earlier arithmetic sums. Dense secant-Gram / tensor algebra slows `<10 ms`
  NLPs (`1.50x–1.82x` for HOSU, `1.17x` for `halley-sf`), dragging geometric mean above `1.0x`,
  even though on `>100 ms` NLPs `halley-hosu` reaches **`0.82x`** and `halley-sf` reaches
  **`0.94x`** (with `96/143` solves and a slight `+0.0036` 2-way Dolan–Moré win over Newton).
  When exact Hessians are available, exact directional 3rd-order AD strictly dominates both.

#### Large-scale scaling up to 100,000 variables (release build)

| Family & Size | `newton` | **`hs-exact`** *(default)* | `halley-exact` | `halley-sf` | `halley-hosu` *(opt)* | `full-halley` |
|---|---|---|---|---|---|---|
| **Chained Rosenbrock** $n=100\text{k}$ | 11 it / 2,427 ms | **8 it / 2,269 ms (0.93x)** | 9 it / 2,416 ms (1.00x) | 11 it / 2,678 ms (1.10x) | 10 it / 3,264 ms (1.34x) | 10 it / 4,254 ms (1.75x) |
| **Exp-Cubic Chain** $n=100\text{k}$, $m=50\text{k}$ | 6 it / 2,105 ms | 4 it / 2,403 ms (1.14x) | **4 it / 1,543 ms (0.73x)** | **5 it / 1,423 ms (0.68x)** | 6 it / 1,873 ms (0.89x) | 4 it / 1,899 ms (0.90x) |
| **Arrhenius CSTR MPC** $n=100\text{k}$, $m=66.7\text{k}$ | 8 it / 4,726 ms | **4 it / 2,989 ms (0.63x)** | **4 it / 2,744 ms (0.58x)** | 8 it / 3,970 ms (0.84x) | 8 it / 4,174 ms (0.88x) | 4 it / 4,408 ms (0.93x) |
| **2D Bratu PDE OCP** $n=24.2\text{k}$, $m=12.1\text{k}$ ($O(n^{1.5})$ fill-in) | 7 it / 15,277 ms (98.6% KKT) | **4 it / 12,877 ms (0.84x)** | 6 it / 13,375 ms (0.88x) | 6 it / 13,897 ms (0.91x) | 6 it / 13,045 ms (0.85x) | 6 it / 25,557 ms (**1.67x**) |

### 5.3 Practical guidance & optional presets

- **Default (#1 overall 6-class Dolan–Moré AUC, #1 common-solved GMean & median, #1 MINLP, tied #1 solves):**
  `step_method="halley-shamanskii"`, `third_order="exact"`, `higher_order_gate="adaptive"`.
  Auto-bypasses LPs/QPs/MILPs/MIQPs with zero overhead, achieves **297/454** (`96/143` NLPs vs
  Newton's `92/143`) on `core`, is the only configuration beating Newton across the combined 6-class
  geometric mean (`0.98x`), median (`0.96x`), MINLP Dolan–Moré (`0.8656` vs `0.8567`, `0.88x`
  median), and every overall Dolan–Moré threshold (`τ ∈ [0, ∞]`, 2-way `ΔAUC = +0.0203`), and leads
  on factorization-dominated large problems (**`0.93x`** on 100k Rosenbrock, **`0.63x`** on 100k
  Arrhenius CSTR MPC, **`0.84x`** on 24.2k 2D Bratu PDE). When `hessian_approximation` is `bfgs` or
  `limited-memory`, an unset `third_order` automatically resolves to first-order-only
  `schnabel-frank` so exact Hessians and 3rd-order AD are never called.
- **Fastest on pure smooth NLPs & 100k-var 1D collocation MPC:**
  `step_method="halley"`, `third_order="exact"` (**#1 on pure NLPs**: **`0.89x`** NLP GMean,
  **`0.81x`** on `10–100 ms` NLPs, **`0.71x`** on `>100 ms` NLPs, **`0.7852`** 8-way NLP Dolan–Moré
  AUC / `2-way ΔAUC = +0.1080`, **`0.58x`** on 100,002-var Arrhenius CSTR MPC, **`0.73x`** on 100k
  Exp-Cubic, tied #1 **297/454** solves, only `+15 MB` RSS over Newton). Choose this preset when
  solving pure continuous NLPs where function/Jacobian evaluation is significant relative to KKT
  factorization.
- **Zero-AD higher-order presets (BFGS/L-BFGS, bandwidth-bound 100k-var 1D chains, or multi-modal ODEs):**
  - `step_method="halley"`, `third_order="schnabel-frank"`: recommended when exact Hessians are
    unavailable (`bfgs`/`limited-memory`) or on thin 100k-var 1D chains (`0.68x` on 100k Exp-Cubic);
    reaches `96/143` solves and `0.94x` on `>100 ms` NLPs, but lags exact AD on `<10 ms` NLPs
    (`1.10x–1.17x`) and MINLP (`1.21x`).
  - `step_method="halley"`, `third_order="hosu"` (or `halley-shamanskii` + `hosu`): speeds up large
    `>100 ms` NLPs (`0.82x`–`0.84x`) and ties #1 on multi-modal ODEs (`59/68` on `IE2+IE3`), but
    dense tensor algebra penalizes `<10 ms` NLPs (`1.50x–1.82x`) and MINLP (`1.21x`).
- **Alternative 3rd-order exact corrector:**
  `step_method="chebyshev"`, `third_order="exact"` (`0.96x` NLP GMean, `0.88x` on `1–10 ms` NLPs,
  `296/454` on `core`).
- **Chaotic / multi-modal dynamic ODE parameter estimation (`IE2+IE3`):**
  `step_method="full-halley"` (**59/68** on `IE2+IE3`, `96/143` on `core` NLPs, `-18.6%` MINLP
  iters, `0.96x` on `>100 ms` NLPs). Avoid `full-halley` on small `<100 ms` NLPs (`1.16x–1.29x`) or
  2D/3D PDEs with heavy sparse fill-in (`1.67x–1.91x` from doubling $O(n^{1.5})$ factorizations).
- **Classic 2nd-order baseline or conservative local-endgame mode:**
  `step_method="newton"` (lowest memory footprint, simple baseline) or
  `higher_order_gate="residual"` with `higher_order_tol=1.0` (`0.93x` NLP GMean, `0.73x` on `>100 ms`
  NLPs, `ΔAUC = +0.0496` with exact Newton global trajectory parity).

---

## 6. Known limitations

- Higher-order steps are implemented in the robust filter interior-point method
  (`Algorithm::Filter`). `Algorithm::Interim` is kept as an independent monotone-$\mu$ Newton
  oracle (and explicitly passing a higher-order `step_method` with `algorithm="interim"` in Python
  raises `UnsupportedFeatureError`). `ShootingOcp` (IMODE 8–9) also retains Newton steps internally
  since its evaluations perform full ODE horizon integrations with BFGS/FD Hessians.
- `StepMethod::FullHalley` requires `HessianApproximation::Exact` and `ThirdOrderSource::Exact`;
  `ThirdOrderSource::Hosu` and `FiniteDifference` require `HessianApproximation::Exact`.
  Incompatible combinations are rejected before solving. (Under `bfgs` or `limited-memory`
  Hessians, the default `ThirdOrderSource::Exact` automatically resolves to first-order-only
  `ThirdOrderSource::SchnabelFrank`.)
- Higher-order steps are disabled inside the feasibility restoration subproblem and reset history
  on watchdog rollback and restoration return.
- Non-smooth functions (`abs` at 0, piecewise spline knot discontinuities in APMonitor's
  unequally-spaced `cspline`) have zero or discontinuous third derivatives; the filter safeguard
  and `Adaptive` gate fall back cleanly to Newton at such points.

