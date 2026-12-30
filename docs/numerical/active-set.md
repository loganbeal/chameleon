# Reduced-Space Filter-SQP Active-Set Solver

**Status:** implemented (`Algorithm::ActiveSet`, opt-in via `algorithm="active-set"` or
`m.solver_options = ["algorithm active-set"]`) ·
**Code:** `crates/gekko-rs-solvers/src/{active_set.rs,kkt.rs,nlp.rs,ipm.rs}`,
`crates/gekko-rs-gekko/src/{lower.rs,python.rs}`, `python/gekko_rust/solve.py`

**Sources and provenance:**
- **Filter-SQP with active-set QP subproblems and second-order correction:** R. Fletcher and
  S. Leyffer, "Nonlinear programming without a penalty function", *Math. Program.* 91 (2002)
  239–269; J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed. (2006), Ch. 16 & 18.
- **Primal-dual active-set identification ($\Psi$-threshold / semismooth Newton):** F. Facchinei,
  A. Fischer, and C. Kanzow, "On the accurate identification of active constraints", *SIAM J. Optim.*
  9(1) (1998) 14–32; M. Hintermüller, K. Ito, and K. Kunisch, "The primal-dual active set strategy
  as a semismooth Newton method", *SIAM J. Optim.* 13(3) (2002) 865–888; C. Oberlin and S. J.
  Wright, "Active set identification in nonlinear programming", *SIAM J. Optim.* 17(2) (2006)
  577–605.
- **Filter line search, inertia correction, and feasibility restoration:** aligned with
  [`filter-line-search.md`](filter-line-search.md) (Wächter & Biegler 2006). No code was copied
  from any external solver.

---

## 1. Formulation and Reduced-Space KKT System

`gekko_rust` compiles smooth NLPs into bound-constrained equality form (`Nlp`):

$$
\min_{z \in \mathbb{R}^n} f(z)
\quad \text{s.t.} \quad g(z) = 0, \quad z_L \le z \le z_U,
$$

where inequality constraints $c_L \le c(x) \le c_U$ are lowered using slack columns
$g_r(x, s) = c_r(x) - s_r = 0$, $c_{L,r} \le s_r \le c_{U,r}$.

Rather than factoring the full slack-augmented system on every step, `Algorithm::ActiveSet`
queries `Nlp::inequality_slack()` to separate primal variables $x \in \mathbb{R}^{n_p}$ from
inequality slacks and maintains a working set $(\mathcal{W}_x, \mathcal{W}_c)$ of active variable
bounds and active inequality rows. Let $\mathcal{F} = \{1, \dots, n_p\} \setminus \mathcal{W}_x$
be the free primal variables and $\mathcal{A} = \mathcal{E} \cup \mathcal{W}_c$ be the active
constraint rows (all equalities $\mathcal{E}$ plus active inequalities $\mathcal{W}_c$, omitting
rows whose variables are all pinned in $\mathcal{W}_x$). Each equality-constrained QP (EQP) minor
iteration solves only the reduced saddle-point system:

$$
\begin{bmatrix}
H_{\mathcal{F}\mathcal{F}} + \delta_w I & J_{\mathcal{A},\mathcal{F}}^\top \\
J_{\mathcal{A},\mathcal{F}} & -\delta_c I
\end{bmatrix}
\begin{bmatrix}
\Delta p_{\mathcal{F}} \\ \lambda_{\mathcal{A}}
\end{bmatrix}
=
-\begin{bmatrix}
g_{\mathrm{qp},\mathcal{F}} \\
c_{\mathrm{lin},\mathcal{A}} - b_{\mathcal{A}}
\end{bmatrix},
$$

giving three immediate structural reductions relative to the full IPM KKT matrix:

1. **Active variable bounds** are eliminated directly from the Hessian/KKT block (dimension $-1$).
2. **Inactive inequalities and their slacks** are omitted entirely (dimension $-2$).
3. **Active inequalities** drop their slack column and enter directly as equalities (dimension $-1$).

Active bound multipliers are recovered in $O(\mathrm{nnz}(H) + \mathrm{nnz}(J))$ from the
eliminated stationarity rows:

$$
v_{L,j} = \nabla f_j + (H p + J^\top \lambda)_j \quad (j \in \mathcal{W}_x^L),
\qquad
v_{U,j} = -\bigl(\nabla f_j + (H p + J^\top \lambda)_j\bigr) \quad (j \in \mathcal{W}_x^U).
$$

### Symbolic Factorization Reuse and Induced Ordering

`ProblemLayout` computes a single sparse minimum-degree ordering `base_perm` once on the full
primal-constraint graph $(n_p + m)$. Whenever the working set changes, `ReducedKktCache::prepare`
induces an $O(n_p + m)$ elimination ordering for the active submatrix by filtering `base_perm` to
$\mathcal{F} \cup \mathcal{A}$ (`Kkt::new_ordered`), avoiding repeated minimum-degree calls.
Whenever the working set stays fixed across major iterations (the local superlinear phase), the
exact symbolic factorization is reused with zero structural overhead.

---

## 2. Working-Set Selection Strategies (`ActiveSetStrategy`)

Each major SQP iteration solves the linearized QP subproblem by iterating over working-set updates
with primal blocking ratio tests, exact dual multiplier recovery, and sticky single-pivot
anti-cycling (Bland's rule):

| Strategy | `m.solver_options` / Python | Behaviour |
|---|---|---|
| `ActiveSetStrategy::Hybrid` | `"hybrid"` (**default**) | Runs Moré–Toraldo projected-gradient pre-identification on bound-constrained QPs (`m == 0`), batch-activates strongly violated inequalities up to available degrees of freedom at the start of the major step, batch-adds exact-tie orthogonal blocking variable bounds (up to 64 per pivot) and performs proportional batch-dropping (up to 64 negative multipliers) when full-rank, and switches permanently to single-pivot Bland's rule upon detecting any repeated working-set hash. |
| `ActiveSetStrategy::Classic` | `"classic"` | Classic primal active-set QP (Nocedal & Wright Ch. 16/18): adds one blocking constraint or drops one most-negative multiplier per minor iteration, with Bland's rule on cycling. |
| `ActiveSetStrategy::Pdas` | `"pdas"` | Primal-dual active-set (Facchinei–Fischer–Kanzow $\Psi$-threshold / Hintermüller–Ito–Kunisch): applies $\Psi$-hysteresis (`active_set_drop_tol`) to dual drop thresholds with proportional batch-dropping and exact-tie bound activation, falling back to single-pivot Bland's rule on cycling. |

---

## 3. Globalization, Higher-Order Halley–SQP, Hessians, and MINLP Compatibility

- **Higher-order Halley–SQP (`step_method`):** On nonlinear problems, once the reduced active-set
  QP converges, `Algorithm::ActiveSet` honours `step_method` (`halley-shamanskii` default,
  `halley`, `chebyshev`, `newton`) and `higher_order_gate`. It evaluates exact directional
  third-order curvature (`third_order_directional`) and solves one extra backsolve on the already-
  factored reduced active-set KKT matrix (`cache.kkt`) for the third-order Rational Halley step
  (plus an optional Shamanskii refinement backsolve under `halley-shamanskii`), updating dual
  multipliers to $O(\|\Delta w\|^3)$ accuracy and immediately adding any newly hit free variable
  bound to the working set.
- **Filter line search & SOC:** Major steps are globalized with a Fletcher–Leyffer / Wächter–Biegler
  filter on $(\theta(x), f(x))$, watchdog steps, and optional second-order correction
  (`active_set_soc`, default `on`) reusing the final reduced KKT factorization with zero extra
  factorizations.
- **Inertia regularization:** Exact `(n_f, m_a, 0)` inertia is enforced via primal regularization
  $\delta_w$ (starting directly at `1e-6` on pure LPs with $H \equiv 0$, decaying down to `1e-20`
  on NLPs) while keeping $\delta_c = 0$ unless the active Jacobian is genuinely rank-deficient
  (`inr.negative < m_a`).
- **Feasibility restoration:** When the linearized QP is infeasible or line search stalls, the
  solver runs pure active-set feasibility restoration on `RestorationNlp` (clamped `z_ref`,
  full-rank `(p, n)` initial basis) and estimates least-squares equality multipliers on return.
- **Hessian approximations & MINLP:** Supports `exact`, `bfgs`, and `limited-memory` (compact
  L-BFGS via Sherman–Morrison–Woodbury restricted to $\mathcal{F}$), complementarity/PWL penalty
  rounds, and branch-and-bound MINLP (`minlp.rs`).

---

## 4. Exposed Options and Diagnostics

Options can be set either through `m.solver_options` or as keyword arguments to `gekko_rust.solve`:

| Option | Values | Default | Meaning |
|---|---|---|---|
| `algorithm` | `"filter"`, `"interim"`, `"active-set"`, `"semi-active"` | `"filter"` | Selects the NLP algorithm. |
| `active_set_strategy` | `"hybrid"`, `"classic"`, `"pdas"` | `"hybrid"` | Working-set update strategy. |
| `active_set_max_minor` | whole number `>= 1` | `80` | Max minor QP iterations per major NLP iteration (linear/quadratic problems allow up to `min(500, max(max_minor, 2*(n+m)))`). |
| `active_set_tol` | positive float | `1e-8` | Primal threshold for treating a bound or inequality as active. |
| `active_set_drop_tol` | positive float | `0.1` | Hysteresis scale for the $\Psi$-based dual drop threshold in `pdas`. |
| `active_set_soc` | `on` / `off` (`bool` in Python) | `on` | Enable second-order correction reusing the active reduced KKT factorization. |

After solving, `m._rust_result.active_set_stats` reports a dictionary with
`minor_iterations`, `working_set_changes`, `active_constraints`, `semi_active_constraints`,
`symbolic_rebuilds`, and `factorizations`, and `m._rust_result.halley_attempted` /
`halley_accepted` report higher-order Halley–SQP step acceptance.
