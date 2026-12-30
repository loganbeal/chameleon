# Hybrid Interior-Point / Active-Set Solver via Semi-Active Set (`Algorithm::SemiActive`)

**Status:** implemented (`Algorithm::SemiActive`, opt-in via `algorithm="semi-active"` or
`m.solver_options = ["algorithm semi-active"]`) ·
**Code:** `crates/gekko-rs-solvers/src/{semi_active.rs,kkt.rs,nlp.rs,ipm.rs}`,
`crates/gekko-rs-gekko/src/{lower.rs,python.rs}`, `python/gekko_rust/solve.py`

**Sources and provenance:**
- **Three-way Active / Semi-Active / Inactive partitioning:** motivated by the semi-active-set
  concept combining barrier regularization with reduced-space active-set elimination (NSF CDSE
  draft, 2017) and hybrid IP/AS NLP solvers (R. H. Byrd, J. Nocedal, and R. A. Waltz,
  *KNITRO: An Integrated Package for Nonlinear Optimization*, Springer, 2006; R. H. Byrd,
  N. I. M. Gould, J. Nocedal, and R. A. Waltz, "An algorithm for nonlinear optimization using
  linear programming and equality constrained subproblems", *Math. Program.* 100 (2004) 27–48).
- **Active-set identification theory (Tapia ratio, primal-dual ratio, $\Psi$-measure):**
  A. S. El-Bakry, R. A. Tapia, and Y. Zhang, "A study of indicators for identifying zero variables
  in interior-point methods", *SIAM J. Optim.* 4(3) (1994) 557–579; F. Facchinei, A. Fischer,
  and C. Kanzow, "On the accurate identification of active constraints", *SIAM J. Optim.* 9(1)
  (1998) 14–32; C. Oberlin and S. J. Wright, "Active set identification in nonlinear programming",
  *SIAM J. Optim.* 17(2) (2006) 577–605.
- **Filter line search, adaptive barrier probing, inertia correction, and feasibility
  restoration:** aligned with [`filter-line-search.md`](filter-line-search.md) (A. Wächter and
  L. T. Biegler, *Math. Program.* 106 (2006) 25–57; J. Nocedal, A. Wächter, and R. A. Waltz,
  *SIAM J. Optim.* 19(4) (2009) 1674–1693).
- **Shamanskii cubic refinement:** V. E. Shamanskii (1967); B. Kchouk and J.-P. Dussault,
  *Optim. Methods Softw.* (2013/2014). No code was copied from any external solver.

---

## 1. Three-Way Partition and Analytically Condensed KKT System

Given the bound-constrained equality form (`Nlp`) with primal variables $x \in \mathbb{R}^{n_p}$
and inequality constraints $c_L \le c(x) \le c_U$ represented by slack columns
$c_r(x) - s_r = 0$, `Algorithm::SemiActive` partitions every bounded primal variable $x_j$ and
every inequality row $r$ into three disjoint sets:

1. **Active ($\mathcal{A}$):** tight on a bound with a confirmed positive multiplier. Handled as
   an exact active-set constraint with **no barrier term**:
   - Active variables ($j \in \mathcal{A}_x$) are pinned to their bound and **eliminated** from the
     KKT matrix (dimension $-1$); their multipliers are recovered in $O(\mathrm{nnz}(H) + \mathrm{nnz}(J))$
     from stationarity.
   - Active inequalities ($r \in \mathcal{A}_c$) drop their slack column and enter directly as
     exact equalities $c_r(x) = b_r$ with zero constraint diagonal (dimension $-1$ vs. full IPM).
   - Eliminating confirmed active constraints removes the $\Sigma_i = v_i / s_i \to +\infty$
     ill-conditioning that pure interior-point methods suffer as $\mu \to 0$.
2. **Semi-Active ($\mathcal{S}$):** near a bound, initially uncertain, violated, or previously
   oscillating. Handled by a primal-dual log-barrier with barrier parameter $\mu > 0$:
   - Semi-active variables ($j \in \mathcal{S}_x$) add the diagonal barrier Hessian
     $\Sigma_{x,j} = v_{L,j}/(x_j - x_{L,j}) + v_{U,j}/(x_{U,j} - x_j)$ to the free-variable block.
   - Semi-active inequalities ($r \in \mathcal{S}_c$) have their slack steps **analytically
     condensed** before forming the KKT matrix:
     $$
     \Sigma_{s,r} \Delta s_r - \Delta \lambda_r = \lambda_r - g_{\phi,s_r}
     \implies
     \Delta s_r = \Sigma_{s,r}^{-1}\bigl(\Delta\lambda_r + \lambda_r - g_{\phi,s_r}\bigr),
     $$
     eliminating **every** slack column from the KKT matrix and contributing a strictly negative
     diagonal entry $-\Sigma_{s,r}^{-1}$ to the bottom-right constraint block.
3. **Inactive ($\mathcal{I}$):** strictly interior with negligible multiplier. Omitted from the
   log-barrier entirely; inactive inequalities ($r \in \mathcal{I}_c$) are **dropped completely**
   from the KKT matrix (dimension $-2$ vs. full slack IPM).

Let $\mathcal{F} = \{1, \dots, n_p\} \setminus \mathcal{A}_x$ be the free primal variables and
$\mathcal{R} = \mathcal{E} \cup \mathcal{A}_c \cup \mathcal{S}_c$ be the included constraint
rows. Each primal-dual step factors the condensed symmetric indefinite saddle-point system:

$$
\begin{bmatrix}
H_{\mathcal{F}\mathcal{F}} + \Sigma_{\mathcal{S}_x} + \delta_w I & J_{\mathcal{R},\mathcal{F}}^\top \\
J_{\mathcal{R},\mathcal{F}} & -D_{\mathcal{S}_c} - \delta_c I
\end{bmatrix}
\begin{bmatrix}
\Delta x_{\mathcal{F}} \\ \Delta \lambda_{\mathcal{R}}
\end{bmatrix}
=
-\begin{bmatrix}
g_{\phi,\mathcal{F}} + (J^\top \lambda)_{\mathcal{F}} \\
r_{\mathcal{R}}
\end{bmatrix},
$$

where $(D_{\mathcal{S}_c})_{rr} = \Sigma_{s,r}^{-1} > 0$ for $r \in \mathcal{S}_c$ and $0$ for
$r \in \mathcal{E} \cup \mathcal{A}_c$, and
$r_r = c_r(x) - s_r - \Sigma_{s,r}^{-1}(\lambda_r - g_{\phi,s_r})$ for $r \in \mathcal{S}_c$.

Because $D_{\mathcal{S}_c} \succeq 0$ preserves the exact saddle-point inertia
$(|\mathcal{F}|, |\mathcal{R}|, 0)$, the system works directly with the existing dense and sparse
$\mathrm{LDL}^\top$ factorizations (`Kkt::factor_with_c_diag` and `Kkt::factor_lbfgs_with_c_diag`)
and inertia correction without ever forming explicit slack columns.

### Symbolic Factorization Reuse and Induced Ordering

`SemiLayout` computes one sparse minimum-degree permutation `base_perm` on the full
primal-constraint graph $(n_p + m)$. Whenever the active or inactive set changes,
`SemiKktCache::prepare` induces an $O(n_p + m)$ elimination ordering for $\mathcal{F} \cup \mathcal{R}$
by filtering `base_perm` (`Kkt::new_ordered`), avoiding repeated fill-reducing analyses. When the
partition stabilizes, the symbolic factorization is reused across iterations.

---

## 2. Partition Update Rules and Anti-Cycling

Every transition is designed with hysteresis and finite-switch guarantees so the solver inherits
both the global convergence of barrier methods and the reduced-dimension local speed of active-set
SQP:

| Transition | Trigger | Purpose |
|---|---|---|
| $\mathcal{I} \to \mathcal{S}$ | Constraint gap $\le \tau_{\text{enter}} \max(1, |b|)$ or trial step crosses an omitted inactive inequality by $> 10^{-2}(1 + \theta)$ | Pulls approached or crossed inequalities smoothly into the barrier before line search accepts a corrupted step. Always active (never frozen). |
| $\mathcal{A} \to \mathcal{S}$ | Dual sign violation on an active variable or inequality ($< -\tau_{\text{rel}}$) | Immediately releases wrongly pinned constraints into the barrier rather than stalling. Always active (never frozen). |
| $\mathcal{S} \to \mathcal{A}$ | $\mu \le 10^{-2}$, $\text{inf\_pr} \le 10^{-1}$, primal gap $\le \tau_{\text{act}} \max(1, |b|)$, strong multiplier ($v > 10^{-4}$), primal-dual ratio $g/v \le \tau_{\text{act}}$, Tapia contraction ($g_k < 0.5 g_{k-1}$ or $g_k \le 10^{-5}$), strict DOF guard ($|\mathcal{F}| > |\mathcal{E} \cup \mathcal{A}_c| + 1$), and `switches < max_switches` | Eliminates confirmed active constraints, shrinking KKT size and removing $\Sigma \to \infty$ ill-conditioning. |
| $\mathcal{S} \to \mathcal{I}$ | All finite sides satisfy gap $\ge \tau_{\text{inact}} \max(1, |b|)$, multiplier $v \le \min(10^{-3} g, 10^{-3})$, $\mu / g \le 10^{-3}$, held for 2 consecutive iterations, and `switches < max_switches` | Drops clearly interior constraints from the barrier and (for inequalities) from the KKT matrix. |

**Finite-switch guarantee:** once any individual constraint switches state
`semi_active_max_switches` times (default `3`), it is **locked in $\mathcal{S}$** for the
remainder of the solve. Furthermore, if line search stalls while any constraint is in $\mathcal{A}$,
all active constraints are released to $\mathcal{S}$ and the partition freezes before invoking full
Wächter–Biegler §3.3 feasibility restoration on `RestorationNlp`. In the worst case, the solver
degrades smoothly to a pure condensed-slack filter interior-point method with full global
convergence guarantees.

---

## 3. Adaptive Barrier Probing and Condensed-Slack Halley–Shamanskii

- **Adaptive probing $\mu$:** reuses the already-factored condensed KKT matrix to solve the
  affine-scaling direction ($\mu = 0$) and compute the Mehrotra-style probing update
  $\sigma = (\mu_{\text{aff}} / \bar{\mu})^3$, falling back to monotone $\mu$-reduction if
  $(\theta, f)$ stops making filter progress.
- **Condensed-slack Rational Halley & Halley–Shamanskii (`step_method`):** honours `step_method`
  (`halley-shamanskii` default, `halley`, `chebyshev`, `newton`) and `higher_order_gate`. Using
  `third_order_directional`, the solver analytically condenses the slack complementarity second
  derivative $\gamma_r = \frac{\Delta s_r \Delta v_{sL,r}}{s_r - c_{L,r}} + \frac{\Delta s_r \Delta v_{sU,r}}{c_{U,r} - s_r}$
  into the row RHS $-\frac{1}{2} c_{dd,r} - \Sigma_{s,r}^{-1}\gamma_r$, solving one extra backsolve
  on the already-factored condensed KKT matrix for the third-order Rational Halley step. Under
  `halley-shamanskii`, an accepted Halley step is followed by one exact Kchouk–Dussault
  condensed-slack Shamanskii refinement backsolve using pre-step gaps consistent with `cache.kkt`,
  achieving fourth-order local convergence with zero extra factorizations.
- **Hessians and MINLP:** supports exact Hessians, dense BFGS, and compact L-BFGS
  (`Kkt::factor_lbfgs_with_c_diag`), and works seamlessly inside branch-and-bound (`minlp.rs`) for
  MILP/MIQP/MINLP problems.

---

## 4. Exposed Options

| `m.solver_options` key | Python `gekko_rust.solve` kwarg | Rust field (`SemiActiveOptions`) | Default | Meaning |
|---|---|---|---|---|
| `algorithm semi-active` | `algorithm="semi-active"` | `Algorithm::SemiActive` | `filter` | Selects the hybrid semi-active-set solver. |
| `semi_active_active_tol x` | `semi_active_active_tol` | `active_tol` | `1e-3` | Primal gap and primal-dual ratio threshold for $\mathcal{S} \to \mathcal{A}$ promotion. |
| `semi_active_inactive_tol x` | `semi_active_inactive_tol` | `inactive_tol` | `1e-1` | Primal gap threshold for $\mathcal{S} \to \mathcal{I}$ demotion. |
| `semi_active_enter_tol x` | `semi_active_enter_tol` | `enter_tol` | `1e-2` | Proximity threshold for $\mathcal{I} \to \mathcal{S}$ entry (kept $< \tau_{\text{inact}}$ for hysteresis). |
| `semi_active_max_switches N` | `semi_active_max_switches` | `max_switches` | `3` | Maximum partition switches per constraint before locking in $\mathcal{S}$. |
| `semi_active_init_inactive on\|off` | `semi_active_init_inactive` | `init_inactive` | `off` | Whether far-interior inequalities start in $\mathcal{I}$ at iteration 0 (default `off`: start in $\mathcal{S}$ with condensed slacks and demote once confirmed interior). |

Diagnostics are returned on `SolveReport.active_set_stats` (`m._rust_result.active_set_stats` in
Python) and `SolveReport.halley_stats` (`halley_attempted`, `halley_accepted`).

---

## 5. Benchmark Summary (GEKKO-bench, 10 s timeout, 4 cores)

| Suite | `filter` IPM (Halley–Shamanskii) | `active-set` (Halley–SQP) | `semi-active` (Newton) | `semi-active` (Halley–Shamanskii, default) |
|---|---|---|---|---|
| `smoke` (50 mixed) | 46/50 OK · 12.15 s | 43/50 OK · 23.56 s | 47/50 OK · 12.54 s | **46/50 OK · 3.32 s (1.8 s wall)** |
| `N1+ILS1+IE1+IN1` (228 NLPs) | 205/228 OK · 11.11 s (Newton IPM: 198/228 · 5.66 s) | 193/228 OK · 42.39 s (v8 multi-block: 190/228 · 17.67 s) | 202/228 OK · 8.05 s | **205/228 OK · 4.22 s (3.7 s wall)** |
| `core` (454 mixed LP/QP/NLP/MILP/MIQP/MINLP) | 295/454 OK · 665.48 s (218.0 s wall) | 273/454 OK · 703.91 s (326.5 s wall) | 291/454 OK · 641.68 s (208.3 s wall) | **297/454 OK · 685.56 s (213.7 s wall)** |

