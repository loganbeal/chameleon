//! Basic primal-dual interior-point method (interim track).
//!
//! Formulation and algorithm follow A. Wächter and L. T. Biegler, "On the implementation of an
//! interior-point filter line-search algorithm for large-scale nonlinear programming",
//! Math. Program. 106 (2006) 25–57 (IPOPT), §2 (barrier problem, primal-dual system, inertia
//! correction §3.1, second-order correction §2.4, initialization and least-squares multipliers
//! §3.6), but with an ℓ₁ merit function and Armijo backtracking instead of the filter, and
//! without feasibility restoration. See
//! `docs/numerical/interior-point.md` for the exact algorithm, constants and termination rules.

#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use gekko_rs_autodiff::{AdWorkspace, DiffModel};
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_core::domain_guard::{needs_domain_guard, protect_domains, DomainGuardOptions};
use gekko_rs_core::eliminate::{eliminate_explicit_intermediates, EliminationOptions};
use gekko_rs_core::{CompiledModel, ReductionOptions};
use gekko_rs_linalg::{DenseMatrix, Ldlt, LinalgError};

use crate::active_set::{ActiveSetOptions, ActiveSetStats};
use crate::bfgs::HessianApproximation;
use crate::halley::{HigherOrderGate, HigherOrderStats, StepMethod, ThirdOrderSource};

/// Primal-dual warm-start data (multipliers and optional barrier parameter) carried from a
/// previous solve, shifted across the horizon when cycling.
#[derive(Clone, Debug, PartialEq)]
pub struct WarmStart {
    /// Initial constraint multipliers `λ` (length `<= m`).
    pub lambda: Vec<f64>,
    /// Initial variable lower-bound multipliers `z_L` (length `<= n`).
    pub z_lower: Vec<f64>,
    /// Initial variable upper-bound multipliers `z_U` (length `<= n`).
    pub z_upper: Vec<f64>,
    /// Optional initial barrier parameter `μ₀` (defaults to `1e-4` when `None`).
    pub mu: Option<f64>,
}

/// Solver options (GEKKO option names in parentheses).
#[derive(Clone, Debug)]
pub struct SolveOptions {
    /// Convergence tolerance on the scaled optimality error (`RTOL`/`OTOL`; default 1e-6).
    pub tol: f64,
    /// Maximum iterations (`MAX_ITER`; default 250).
    pub max_iter: usize,
    /// Wall-clock limit in seconds (`MAX_TIME`; default 1e20).
    pub max_time: f64,
    /// Keep a per-iteration log in the report.
    pub log: bool,
    /// Which method to run (default: the robust filter method).
    pub algorithm: Algorithm,
    /// KKT factorization of the filter method (default: dense up to n + m = 50, else sparse).
    pub linear_solver: LinearSolver,
    /// Barrier parameter update of the filter method (default: adaptive).
    pub mu_strategy: MuStrategy,
    /// Lagrangian Hessian approximation of the filter method (default: exact second derivatives).
    pub hessian_approximation: HessianApproximation,
    /// Automatically enforce numerical domain bounds for `log`, `log10`, `sqrt`, `asin`, `acos`,
    /// fractional/variable `pow`, and `exp`/`sinh`/`cosh` overflow by tightening variable bounds
    /// or adding bounded auxiliary guard variables (default: `true`).
    pub domain_guard: bool,
    /// Detailed configuration for automatic domain protection.
    pub domain_guard_options: DomainGuardOptions,
    /// Provably equivalent mathematical tape reduction options used when compiling transformed
    /// subproblems (domain guards, tiered stages, branch-and-bound nodes). Default: enabled.
    pub reduction_options: ReductionOptions,
    /// Optional automatic elimination of explicit algebraic equations `s_k v_k + R(x) = c` into
    /// explicit intermediates solved forward outside the Newton step (`m.options.REDUCE` /
    /// `intermediate_elimination`; default disabled, `passes = 0`).
    pub elimination_options: EliminationOptions,
    /// Optional warm-start initial barrier parameter `μ₀` (and small bound push `1e-9`) for
    /// receding-horizon MPC cycling and multi-stage solves. `None` uses the standard cold-start
    /// `μ₀ = 0.1`.
    pub warm_start_mu: Option<f64>,
    /// Optional primal-dual multiplier warm start (shifted from a previous MPC/MHE cycle). If a
    /// warm-started solve fails, the filter solver automatically retries cold from the same `x0`.
    pub warm_start: Option<WarmStart>,
    /// Options for DMC tiered constraint priorities ("give-up order") when the model contains
    /// soft constraints (`Constraint::priority >= Some(1)`).
    pub tier_options: crate::tiered::TierOptions,
    /// Step method of the filter solver (default: 4th-order Halley–Shamanskii).
    pub step_method: StepMethod,
    /// Third-order derivative source for Chebyshev / Halley / Halley–Shamanskii steps (default: exact AD).
    pub third_order: ThirdOrderSource,
    /// Heuristic gate controlling when higher-order steps are attempted (default: adaptive).
    pub higher_order_gate: HigherOrderGate,
    /// Configuration options for the active-set NLP solver (`Algorithm::ActiveSet`).
    pub active_set: ActiveSetOptions,
    /// Configuration options for the hybrid semi-active-set NLP solver (`Algorithm::SemiActive`).
    pub semi_active: crate::semi_active::SemiActiveOptions,
}

/// Barrier parameter update of the filter method (IPOPT option `mu_strategy`;
/// `docs/numerical/filter-line-search.md` §2.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MuStrategy {
    /// IPOPT's adaptive strategy (Nocedal, Wächter & Waltz 2009) with Mehrotra's probing oracle:
    /// μ from the affine step each iteration, with the objective/constraint filter switching to
    /// the monotone rule when progress stalls (review N-14).
    #[default]
    Adaptive,
    /// The same strategy with IPOPT's default oracle, the quality function.
    AdaptiveQualityFunction,
    /// Fiacco–McCormick monotone decrease (W&B 2006 eq. 7).
    Monotone,
}

/// KKT factorization backend of the filter method (ADR-0007).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinearSolver {
    /// Dense Bunch–Kaufman up to `n + m = 50`, sparse above (ADR-0007 amendment).
    #[default]
    Auto,
    /// Always dense (fails with `linear_solver_failed` above the dense limit).
    Dense,
    /// Always the sparse `LDLᵀ`, with the threshold-pivoting fallback (ADR-0016): when the
    /// static order meets a zero or small pivot, refactor with 1×1/2×2 pivots and delayed pivots.
    Sparse,
    /// The sparse `LDLᵀ` in the static order only (no pivoting; the behaviour before ADR-0016).
    SparseStatic,
}

/// NLP solver algorithm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Algorithm {
    /// Robust interior-point method: filter line search and feasibility restoration (Phase 4, `filter.rs`).
    #[default]
    Filter,
    /// Phase 3 interim interior-point method: ℓ₁ merit, no restoration (kept as an oracle, ADR-0007).
    Interim,
    /// Reduced-space filter-SQP active-set method (`active_set.rs`).
    ActiveSet,
    /// Hybrid interior-point / active-set method via a three-way semi-active partition (`semi_active.rs`).
    SemiActive,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            tol: 1e-6,
            max_iter: 250,
            max_time: 1e20,
            log: true,
            algorithm: Algorithm::Filter,
            linear_solver: LinearSolver::Auto,
            mu_strategy: MuStrategy::Adaptive,
            hessian_approximation: HessianApproximation::Exact,
            domain_guard: true,
            domain_guard_options: DomainGuardOptions::default(),
            reduction_options: ReductionOptions::default(),
            elimination_options: EliminationOptions::default(),
            warm_start_mu: None,
            warm_start: None,
            tier_options: crate::tiered::TierOptions::default(),
            step_method: StepMethod::default(),
            third_order: ThirdOrderSource::default(),
            higher_order_gate: HigherOrderGate::default(),
            active_set: ActiveSetOptions::default(),
            semi_active: crate::semi_active::SemiActiveOptions::default(),
        }
    }
}

/// How the solve ended. [`SolveStatus::Converged`] and [`SolveStatus::Acceptable`] are
/// successes.
#[derive(Clone, Debug, PartialEq)]
pub enum SolveStatus {
    /// Scaled optimality error ≤ tol.
    Converged,
    /// Solved to an acceptable level (filter method; IPOPT's "Solved To Acceptable Level",
    /// review R-07, O-01, O-02): scaled error ≤ max(1e-6, tol), primal infeasibility and
    /// complementarity ≤ 1e-2, for 15 iterations in a row; or the last iterate with scaled error
    /// ≤ max(100 tol, 1e-6) before a later failure; or a tiny step at the barrier floor at a
    /// feasible point ("search direction became too small").
    Acceptable,
    /// `max_iter` reached.
    MaxIterations,
    /// `max_time` reached.
    TimeLimit,
    /// Line search could not make progress (often a sign of local infeasibility; this basic
    /// method has no restoration phase).
    LineSearchFailed,
    /// Inertia correction could not produce a usable KKT matrix.
    RegularizationFailed,
    /// Iterates grew without bound.
    Diverged,
    /// The linear algebra failed (e.g. problem too large for the dense interim solver).
    LinearSolverFailed(String),
    /// Feasibility restoration converged to a point that minimizes the constraint violation
    /// locally but is not feasible (filter method only).
    LocallyInfeasible,
    /// Feasibility restoration could not make progress (filter method only).
    RestorationFailed,
    /// Converged, but a complementarity condition (`Model::complementarity`) still holds a
    /// slot above tolerance at the largest penalty weight (filter method only).
    ComplementarityFailed,
}

impl SolveStatus {
    /// True for [`SolveStatus::Converged`] and [`SolveStatus::Acceptable`].
    pub fn is_success(&self) -> bool {
        matches!(self, SolveStatus::Converged | SolveStatus::Acceptable)
    }
}

/// One iteration of the log.
#[derive(Clone, Debug, PartialEq)]
pub struct IterationRecord {
    /// Iteration number (0 = initial point).
    pub iter: usize,
    /// Objective.
    pub objective: f64,
    /// Primal infeasibility ‖g‖∞.
    pub inf_pr: f64,
    /// Dual infeasibility (unscaled ∞-norm of the Lagrangian gradient).
    pub inf_du: f64,
    /// Barrier parameter.
    pub mu: f64,
    /// Hessian regularization used.
    pub delta_w: f64,
    /// Primal step length.
    pub alpha_pr: f64,
    /// Dual step length.
    pub alpha_du: f64,
    /// Line-search backtracks.
    pub ls_trials: usize,
    /// True for an iteration of the feasibility restoration phase.
    pub restoration: bool,
    /// True when the preceding step was an accepted higher-order (Chebyshev / Halley) step.
    pub higher_order: bool,
}

/// Result of a solve. Values are always those of the last accepted iterate.
#[derive(Clone, Debug)]
pub struct SolveReport {
    /// Termination status.
    pub status: SolveStatus,
    /// Variables (all, including fixed ones).
    pub x: Vec<f64>,
    /// Total objective (minimize terms minus maximize terms).
    pub objective: f64,
    /// Constraint values `c(x)`.
    pub constraints: Vec<f64>,
    /// Named intermediate values `w(x, p)` in declaration order (NaN if an intermediate cannot
    /// be evaluated at the final iterate).
    pub intermediates: Vec<f64>,
    /// Constraint multipliers (Lagrangian `f + λᵀ c`; sign per row convention of the spec).
    pub lambda: Vec<f64>,
    /// Lower-bound multipliers for the variables (0 where unbounded or fixed).
    pub z_lower: Vec<f64>,
    /// Upper-bound multipliers for the variables.
    pub z_upper: Vec<f64>,
    /// Iterations performed.
    pub iterations: usize,
    /// Final unscaled primal infeasibility (max constraint/bound violation).
    pub primal_infeasibility: f64,
    /// Final unscaled dual infeasibility.
    pub dual_infeasibility: f64,
    /// Final complementarity (μ = 0).
    pub complementarity: f64,
    /// Final scaled optimality error used for the convergence test.
    pub scaled_error: f64,
    /// Final barrier parameter.
    pub mu: f64,
    /// Wall-clock seconds.
    pub solve_time: f64,
    /// Per-iteration log (if requested).
    pub log: Vec<IterationRecord>,
    /// Higher-order step counters (attempted / accepted).
    pub halley_stats: HigherOrderStats,
    /// Active-set / semi-active-set diagnostic counters (minor iterations, working-set changes,
    /// active/semi-active constraint counts, symbolic rebuilds, factorizations).
    pub active_set_stats: ActiveSetStats,
    /// Human-readable note on the termination.
    pub message: String,
    /// Number of automatic numerical domain guards (bound tightenings or auxiliary guard
    /// variables) applied before solving.
    pub domain_guards: usize,
    /// Number of explicit algebraic `(variable, equality)` pairs automatically eliminated into
    /// explicit intermediates before solving (`SolveOptions::elimination_options` / `REDUCE`).
    pub eliminated_intermediates: usize,
    /// Equations released from hard constraints to violation minimization during iterative
    /// give-up recovery (empty when all equations remained strictly hard).
    pub released_equations: Vec<crate::tiered::ReleasedEquation>,
}

// Constants (Wächter & Biegler 2006, Table/§3 defaults where applicable).
const MU0: f64 = 0.1;
const KAPPA_EPS: f64 = 10.0;
const KAPPA_MU: f64 = 0.2;
const THETA_MU: f64 = 1.5;
const TAU_MIN: f64 = 0.99;
const KAPPA_1: f64 = 1e-2; // bound push
const KAPPA_2: f64 = 1e-2; // bound fraction
const KAPPA_SIGMA: f64 = 1e10;
const S_MAX: f64 = 100.0;
const ETA_ARMIJO: f64 = 1e-4;
const ALPHA_MIN: f64 = 1e-12;
const DELTA_W_INIT: f64 = 1e-4;
const DELTA_W_MAX: f64 = 1e40;
const DELTA_W_MIN: f64 = 1e-20;
const KAPPA_W_PLUS: f64 = 8.0;
const KAPPA_W_PLUS_BAR: f64 = 100.0;
const KAPPA_W_MINUS: f64 = 1.0 / 3.0;
const DIVERGE: f64 = 1e20;
const DELTA_C_BAR: f64 = 1e-8;
const KAPPA_C: f64 = 0.25;
const DELTA_C_MAX: f64 = 1.0;
const LAMBDA_MAX: f64 = 1e3; // W&B §3.6 λ_max
const LAMBDA_RESET: f64 = 1e6;
const LS_REG: f64 = 1e-10;
const SOC_MAX: usize = 4; // W&B p_max
const KAPPA_SOC: f64 = 0.99;

/// Problem in the internal variables `z = (free x, slacks)`.
struct Problem<'a> {
    d: &'a DiffModel,
    p: Vec<f64>,
    nx: usize,
    /// Free variable indices (into x).
    free: Vec<usize>,
    /// Template x with fixed variables at their values.
    x_fixed: Vec<f64>,
    /// Constraint rows: lower/upper and slack index (into z) if inequality.
    c_lo: Vec<f64>,
    c_hi: Vec<f64>,
    slack_of: Vec<Option<usize>>,
    /// Bounds on z.
    lo: Vec<f64>,
    hi: Vec<f64>,
    nz: usize,
    m: usize,
    ws: AdWorkspace,
}

struct Eval {
    f: f64,
    grad: Vec<f64>, // over z
    c: Vec<f64>,    // c(x)
    g: Vec<f64>,    // equality residuals over rows
    jac: Vec<f64>,  // values in DiffModel pattern order (x part)
}

impl<'a> Problem<'a> {
    fn new(d: &'a DiffModel, p: Vec<f64>) -> Self {
        let model = d.compiled().model();
        let nx = model.variables.len();
        let mut free = Vec::new();
        let mut x_fixed = vec![0.0; nx];
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for (i, v) in model.variables.values().enumerate() {
            let x0 = v.initial.scalar().unwrap_or(0.0);
            if v.lower == v.upper {
                x_fixed[i] = v.lower;
            } else {
                x_fixed[i] = x0;
                free.push(i);
                lo.push(v.lower);
                hi.push(v.upper);
            }
        }
        let mut c_lo = Vec::new();
        let mut c_hi = Vec::new();
        let mut slack_of = Vec::new();
        for c in model.constraints.values() {
            c_lo.push(c.lower);
            c_hi.push(c.upper);
            if c.is_equality() {
                slack_of.push(None);
            } else {
                slack_of.push(Some(lo.len()));
                lo.push(c.lower);
                hi.push(c.upper);
            }
        }
        let nz = lo.len();
        let m = c_lo.len();
        Self {
            d,
            p,
            nx,
            free,
            x_fixed,
            c_lo,
            c_hi,
            slack_of,
            lo,
            hi,
            nz,
            m,
            ws: d.workspace(),
        }
    }

    fn x_of(&self, z: &[f64]) -> Vec<f64> {
        let mut x = self.x_fixed.clone();
        for (k, &i) in self.free.iter().enumerate() {
            x[i] = z[k];
        }
        x
    }

    fn eval(&mut self, z: &[f64]) -> Result<Eval, ModelError> {
        let x = self.x_of(z);
        let mut gx = vec![0.0; self.nx];
        let f = self
            .d
            .objective_gradient(&x, &self.p, &mut self.ws, &mut gx)?;
        let mut c = vec![0.0; self.m];
        let mut jac = vec![0.0; self.d.jacobian_pattern().nnz()];
        self.d
            .jacobian_values(&x, &self.p, &mut self.ws, &mut c, &mut jac)?;
        let mut grad = vec![0.0; self.nz];
        for (k, &i) in self.free.iter().enumerate() {
            grad[k] = gx[i];
        }
        let g = (0..self.m)
            .map(|r| match self.slack_of[r] {
                None => c[r] - self.c_lo[r],
                Some(s) => c[r] - z[s],
            })
            .collect();
        Ok(Eval { f, grad, c, g, jac })
    }

    fn objective_and_g(&mut self, z: &[f64]) -> Result<(f64, Vec<f64>), ModelError> {
        let x = self.x_of(z);
        let comp = self.d.compiled();
        let f = comp.evaluate_objective(&x, &self.p)?;
        let c = comp.evaluate_constraints(&x, &self.p)?;
        let g = (0..self.m)
            .map(|r| match self.slack_of[r] {
                None => c[r] - self.c_lo[r],
                Some(s) => c[r] - z[s],
            })
            .collect();
        Ok((f, g))
    }

    /// `Jᵀ y` over z.
    fn jt_mul(&self, e: &Eval, y: &[f64], col_of_x: &[Option<usize>]) -> Vec<f64> {
        let pat = self.d.jacobian_pattern();
        let mut out = vec![0.0; self.nz];
        for r in 0..self.m {
            for k in pat.row_ptr[r]..pat.row_ptr[r + 1] {
                if let Some(col) = col_of_x[pat.col_idx[k] as usize] {
                    out[col] += e.jac[k] * y[r];
                }
            }
            if let Some(s) = self.slack_of[r] {
                out[s] -= y[r];
            }
        }
        out
    }
}

impl Problem<'_> {
    /// Least-squares constraint multipliers (W&B 2006 §3.6, eq. 36): minimize
    /// ‖∇f + Jᵀλ − v_L + v_U‖₂ by solving `[[I, Jᵀ], [J, −δI]] [w; λ] = [−(∇f − v_L + v_U); 0]`
    /// with a tiny δ so that a rank-deficient `J` still factors. `None` if the solve fails.
    fn ls_multipliers(
        &self,
        e: &Eval,
        vl: &[f64],
        vu: &[f64],
        col_of_x: &[Option<usize>],
    ) -> Option<Vec<f64>> {
        let (nz, m) = (self.nz, self.m);
        let mut a = DenseMatrix::zeros(nz + m);
        for k in 0..nz {
            a.add(k, k, 1.0);
        }
        let jp = self.d.jacobian_pattern();
        for r in 0..m {
            for k in jp.row_ptr[r]..jp.row_ptr[r + 1] {
                if let Some(col) = col_of_x[jp.col_idx[k] as usize] {
                    a.add(nz + r, col, e.jac[k]);
                }
            }
            if let Some(s) = self.slack_of[r] {
                a.add(nz + r, s, -1.0);
            }
            a.add(nz + r, nz + r, -LS_REG);
        }
        let f = Ldlt::factor(&a).ok()?;
        let mut rhs: Vec<f64> = (0..nz)
            .map(|k| -(e.grad[k] - vl[k] + vu[k]))
            .chain(std::iter::repeat(0.0).take(m))
            .collect();
        f.solve(&mut rhs).ok()?;
        let lam = rhs.split_off(nz);
        lam.iter().all(|v| v.is_finite()).then_some(lam)
    }
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn solve_with_optional_guard(
    d: &DiffModel,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
) -> Result<SolveReport, ModelError> {
    let model = d.compiled().model();
    let dims_ok = p.len() == model.parameters.len()
        && x0.map_or(true, |xs| xs.len() == model.variables.len());
    if model.has_tiered_constraints() && dims_ok {
        return crate::tiered::solve_tiered_from(model, x0, p, opts, &opts.tier_options)
            .map(|res| res.report);
    }
    if opts.elimination_options.is_enabled() && dims_ok {
        let em = eliminate_explicit_intermediates(model, x0, &opts.elimination_options);
        if em.was_modified() {
            let n_elim = em.num_eliminated();
            let compiled = CompiledModel::new_with_options(em.model, opts.reduction_options)?;
            let red_diff = DiffModel::new(compiled);
            let inner_opts = SolveOptions {
                elimination_options: EliminationOptions::disabled(),
                ..opts.clone()
            };
            let mut red =
                solve_with_optional_guard(&red_diff, Some(&em.initial_x), p, &inner_opts)?;

            // 1. Reconstruct full primal vector x_full from kept variables and explicit
            //    intermediates evaluated at the reduced solution.
            let mut x_full = vec![0.0; em.original_vars];
            let mut z_lower_full = vec![0.0; em.original_vars];
            let mut z_upper_full = vec![0.0; em.original_vars];
            for (k, &orig_v) in em.kept_vars.iter().enumerate() {
                x_full[orig_v.index()] = red.x[k];
                z_lower_full[orig_v.index()] = red.z_lower[k];
                z_upper_full[orig_v.index()] = red.z_upper[k];
            }
            for ev in &em.eliminated {
                let val = red
                    .intermediates
                    .get(ev.intermediate.index())
                    .copied()
                    .unwrap_or(f64::NAN);
                x_full[ev.orig_var.index()] = val;
            }

            // 2. Reconstruct original intermediates prefix and full constraint residuals.
            let orig_inter = red
                .intermediates
                .get(..em.original_intermediates)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| {
                    d.compiled()
                        .evaluate_intermediates_lenient(&x_full, p)
                        .map(|(v, _)| v)
                        .unwrap_or_default()
                });
            let mut c_full = vec![f64::NAN; em.original_constraints];
            if let Ok(cv) = d.compiled().evaluate_constraints(&x_full, p) {
                c_full = cv;
            }

            // 3. Exact dual multiplier recovery via backward substitution in reverse topological
            //    order: λ_{r_k} = −g_rem[v_k] / s_k on the original model.
            let mut lambda_full = vec![0.0; em.original_constraints];
            for (k, &orig_c) in em.kept_constraints.iter().enumerate() {
                lambda_full[orig_c.index()] = red.lambda[k];
            }
            if x_full.iter().all(|v| v.is_finite()) {
                let mut ws = d.workspace();
                let mut g_rem = vec![0.0; em.original_vars];
                let mut c_eval = vec![0.0; em.original_constraints];
                let mut jac_vals = vec![0.0; d.jacobian_pattern().nnz()];
                if d.objective_gradient(&x_full, p, &mut ws, &mut g_rem)
                    .is_ok()
                    && d.jacobian_values(&x_full, p, &mut ws, &mut c_eval, &mut jac_vals)
                        .is_ok()
                {
                    c_full = c_eval;
                    let pat = d.jacobian_pattern();
                    for &orig_c in &em.kept_constraints {
                        let r = orig_c.index();
                        let lam = lambda_full[r];
                        if lam != 0.0 {
                            for k in pat.row_ptr[r]..pat.row_ptr[r + 1] {
                                g_rem[pat.col_idx[k] as usize] += lam * jac_vals[k];
                            }
                        }
                    }
                    for ev in em.eliminated.iter().rev() {
                        let vi = ev.orig_var.index();
                        let ri = ev.orig_constraint.index();
                        let lam = -g_rem[vi] / ev.coeff;
                        lambda_full[ri] = lam;
                        if lam != 0.0 {
                            for k in pat.row_ptr[ri]..pat.row_ptr[ri + 1] {
                                g_rem[pat.col_idx[k] as usize] += lam * jac_vals[k];
                            }
                        }
                    }
                }
            }

            red.x = x_full;
            red.z_lower = z_lower_full;
            red.z_upper = z_upper_full;
            red.constraints = c_full;
            red.lambda = lambda_full;
            red.intermediates = orig_inter;
            red.eliminated_intermediates = n_elim;
            return Ok(red);
        }
    }
    let report = if opts.domain_guard
        && dims_ok
        && needs_domain_guard(model, Some(p), &opts.domain_guard_options)
    {
        let pm = protect_domains(
            d.compiled().model(),
            x0,
            Some(p),
            &opts.domain_guard_options,
        );
        if pm.was_modified() {
            let n_guards = pm.guards.len();
            let orig_vars = pm.original_vars;
            let orig_cons = pm.original_constraints;
            let init_x = pm.initial_x;
            let compiled = CompiledModel::new_with_options(pm.model, opts.reduction_options)?;
            let diff = DiffModel::new(compiled);
            let inner_opts = SolveOptions {
                domain_guard: false,
                elimination_options: EliminationOptions::disabled(),
                tier_options: crate::tiered::TierOptions {
                    auto_release: crate::tiered::EquationGiveUpPolicy::Off,
                    ..opts.tier_options.clone()
                },
                ..opts.clone()
            };
            let mut report = match inner_opts.algorithm {
                Algorithm::Interim => solve_impl(&diff, Some(&init_x), p, &inner_opts)?,
                Algorithm::Filter => crate::filter::solve(&diff, Some(&init_x), p, &inner_opts)?,
                Algorithm::ActiveSet => {
                    crate::active_set::solve(&diff, Some(&init_x), p, &inner_opts)?
                }
                Algorithm::SemiActive => {
                    crate::semi_active::solve(&diff, Some(&init_x), p, &inner_opts)?
                }
            };
            report.x.truncate(orig_vars);
            report.z_lower.truncate(orig_vars);
            report.z_upper.truncate(orig_vars);
            report.constraints.truncate(orig_cons);
            report.lambda.truncate(orig_cons);
            report.domain_guards = n_guards;
            report
        } else {
            match opts.algorithm {
                Algorithm::Interim => solve_impl(d, x0, p, opts)?,
                Algorithm::Filter => crate::filter::solve(d, x0, p, opts)?,
                Algorithm::ActiveSet => crate::active_set::solve(d, x0, p, opts)?,
                Algorithm::SemiActive => crate::semi_active::solve(d, x0, p, opts)?,
            }
        }
    } else {
        match opts.algorithm {
            Algorithm::Interim => solve_impl(d, x0, p, opts)?,
            Algorithm::Filter => crate::filter::solve(d, x0, p, opts)?,
            Algorithm::ActiveSet => crate::active_set::solve(d, x0, p, opts)?,
            Algorithm::SemiActive => crate::semi_active::solve(d, x0, p, opts)?,
        }
    };
    if !report.status.is_success()
        && dims_ok
        && opts.tier_options.auto_release != crate::tiered::EquationGiveUpPolicy::Off
        && matches!(
            report.status,
            SolveStatus::LocallyInfeasible
                | SolveStatus::RestorationFailed
                | SolveStatus::LineSearchFailed
                | SolveStatus::RegularizationFailed
        )
    {
        return crate::tiered::solve_tiered_from(model, x0, p, opts, &opts.tier_options)
            .map(|res| res.report);
    }
    Ok(report)
}

/// Solve the NLP defined by `d` with parameter values `p` using `opts.algorithm`, starting from the variables' initial
/// values. Model errors (e.g. a domain error at the initial point) are returned as `Err`;
/// solver failures are a non-success [`SolveStatus`] in the report.
pub fn solve(d: &DiffModel, p: &[f64], opts: &SolveOptions) -> Result<SolveReport, ModelError> {
    solve_with_optional_guard(d, None, p, opts)
}

/// Like [`solve`], but starting from `x0` (all variables, in model order) instead of the
/// model's stored initial values. Fixed variables (`lower == upper`) keep their bound value.
pub fn solve_from(
    d: &DiffModel,
    x0: &[f64],
    p: &[f64],
    opts: &SolveOptions,
) -> Result<SolveReport, ModelError> {
    solve_with_optional_guard(d, Some(x0), p, opts)
}

fn solve_impl(
    d: &DiffModel,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
) -> Result<SolveReport, ModelError> {
    if !d.compiled().model().complementarity.is_empty() {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            "complementarity conditions (GEKKO pwl objects) need the filter method; the interim method is an oracle for smooth models only",
        )
        .feature("solver.interim_complementarity")
        .into());
    }
    if opts.hessian_approximation != HessianApproximation::Exact {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            "BFGS / limited-memory Hessian approximations need the filter method; the interim method is an oracle with exact Hessians only",
        )
        .feature("solver.interim_hessian_approximation")
        .into());
    }
    // Note: Algorithm::Interim is an independent monotone-μ Newton oracle (just as it ignores
    // opts.mu_strategy, it always takes standard Newton steps regardless of opts.step_method).
    let start = Instant::now();
    let mut pb = Problem::new(d, p.to_vec());
    if let Some(x0) = x0 {
        d.compiled().check_dims(x0, p)?;
        for &i in &pb.free {
            pb.x_fixed[i] = x0[i];
        }
    }
    let (nz, m) = (pb.nz, pb.m);
    let mut col_of_x: Vec<Option<usize>> = vec![None; pb.nx];
    for (k, &i) in pb.free.iter().enumerate() {
        col_of_x[i] = Some(k);
    }
    let has_lo: Vec<bool> = pb.lo.iter().map(|v| v.is_finite()).collect();
    let has_hi: Vec<bool> = pb.hi.iter().map(|v| v.is_finite()).collect();

    // ---- initial point (W&B §3.6): push x and slacks strictly inside their bounds.
    let mut z = vec![0.0; nz];
    for (k, &i) in pb.free.iter().enumerate() {
        z[k] = pb.x_fixed[i];
    }
    {
        let x0 = pb.x_of(&z);
        let c0 = d.compiled().evaluate_constraints(&x0, p)?;
        for r in 0..m {
            if let Some(s) = pb.slack_of[r] {
                z[s] = c0[r];
            }
        }
    }
    for k in 0..nz {
        let (l, u) = (pb.lo[k], pb.hi[k]);
        let pl = if l.is_finite() && u.is_finite() {
            (KAPPA_1 * l.abs().max(1.0)).min(KAPPA_2 * (u - l))
        } else {
            KAPPA_1 * l.abs().max(1.0)
        };
        let pu = if l.is_finite() && u.is_finite() {
            (KAPPA_1 * u.abs().max(1.0)).min(KAPPA_2 * (u - l))
        } else {
            KAPPA_1 * u.abs().max(1.0)
        };
        if l.is_finite() {
            z[k] = z[k].max(l + pl);
        }
        if u.is_finite() {
            z[k] = z[k].min(u - pu);
        }
    }
    let mut lambda = vec![0.0; m];
    let mut vl: Vec<f64> = has_lo.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let mut vu: Vec<f64> = has_hi.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let mut mu = MU0;
    let mut nu: f64 = 1.0; // merit penalty
    let mut delta_w_last = 0.0;
    let mut log = Vec::new();
    let nnz_h = d.hessian_pattern().nnz();
    let mut hv = vec![0.0; nnz_h];
    let mut kkt = DenseMatrix::zeros(nz + m);
    let tau_of = |mu: f64| TAU_MIN.max(1.0 - mu);

    let mut e = pb.eval(&z)?;
    if m > 0 {
        // W&B §3.6: least-squares λ₀, discarded if it is large.
        if let Some(l0) = pb.ls_multipliers(&e, &vl, &vu, &col_of_x) {
            if inf_norm(&l0) <= LAMBDA_MAX {
                lambda = l0;
            }
        }
    }
    let mut iter = 0;
    let status;
    let mut last_alpha = (0.0, 0.0, 0usize, 0.0);
    loop {
        // ---- optimality measures (W&B eq. 5) ----
        let jt_l = pb.jt_mul(&e, &lambda, &col_of_x);
        let dual: Vec<f64> = (0..nz)
            .map(|k| e.grad[k] + jt_l[k] - vl[k] + vu[k])
            .collect();
        let inf_du = inf_norm(&dual);
        let inf_pr = inf_norm(&e.g);
        let compl = |mu: f64| {
            (0..nz).fold(0.0f64, |acc, k| {
                let mut a = acc;
                if has_lo[k] {
                    a = a.max(((z[k] - pb.lo[k]) * vl[k] - mu).abs());
                }
                if has_hi[k] {
                    a = a.max(((pb.hi[k] - z[k]) * vu[k] - mu).abs());
                }
                a
            })
        };
        let nb = has_lo.iter().filter(|b| **b).count() + has_hi.iter().filter(|b| **b).count();
        let vsum: f64 = vl.iter().chain(&vu).map(|v| v.abs()).sum();
        let lsum: f64 = lambda.iter().map(|v| v.abs()).sum();
        let s_d = (S_MAX.max((lsum + vsum) / ((m + nb).max(1) as f64))) / S_MAX;
        let s_c = (S_MAX.max(vsum / (nb.max(1) as f64))) / S_MAX;
        let err = |mu: f64| (inf_du / s_d).max(inf_pr).max(compl(mu) / s_c);
        if opts.log {
            log.push(IterationRecord {
                iter,
                objective: e.f,
                inf_pr,
                inf_du,
                mu,
                delta_w: last_alpha.3,
                alpha_pr: last_alpha.0,
                alpha_du: last_alpha.1,
                ls_trials: last_alpha.2,
                restoration: false,
                higher_order: false,
            });
        }
        let e0 = err(0.0);
        if e0 <= opts.tol {
            status = SolveStatus::Converged;
            break;
        }
        if iter >= opts.max_iter {
            status = SolveStatus::MaxIterations;
            break;
        }
        if start.elapsed().as_secs_f64() > opts.max_time {
            status = SolveStatus::TimeLimit;
            break;
        }
        if inf_norm(&z) > DIVERGE {
            status = SolveStatus::Diverged;
            break;
        }
        // ---- barrier update (monotone, W&B eq. 7) ----
        while err(mu) <= KAPPA_EPS * mu && mu > opts.tol / 10.0 {
            mu = (opts.tol / 10.0).max((KAPPA_MU * mu).min(mu.powf(THETA_MU)));
        }

        // ---- assemble KKT ----
        let x = pb.x_of(&z);
        d.hessian_values(&x, p, 1.0, &lambda, &mut pb.ws, &mut hv)?;
        let sigma: Vec<f64> = (0..nz)
            .map(|k| {
                let mut s = 0.0;
                if has_lo[k] {
                    s += vl[k] / (z[k] - pb.lo[k]);
                }
                if has_hi[k] {
                    s += vu[k] / (pb.hi[k] - z[k]);
                }
                s
            })
            .collect();
        let grad_phi: Vec<f64> = (0..nz)
            .map(|k| {
                let mut gk = e.grad[k];
                if has_lo[k] {
                    gk -= mu / (z[k] - pb.lo[k]);
                }
                if has_hi[k] {
                    gk += mu / (pb.hi[k] - z[k]);
                }
                gk
            })
            .collect();
        let rhs_z: Vec<f64> = (0..nz).map(|k| -(grad_phi[k] + jt_l[k])).collect();
        let rhs_l: Vec<f64> = e.g.iter().map(|v| -v).collect();

        let fill = |kkt: &mut DenseMatrix, dw: f64, dc: f64| {
            kkt.fill_zero();
            let hp = d.hessian_pattern();
            for i in 0..hp.nrows {
                for k in hp.row_ptr[i]..hp.row_ptr[i + 1] {
                    let j = hp.col_idx[k] as usize;
                    if let (Some(a), Some(b)) = (col_of_x[i], col_of_x[j]) {
                        kkt.add(a.max(b), a.min(b), hv[k]);
                    }
                }
            }
            for k in 0..nz {
                kkt.add(k, k, sigma[k] + dw);
            }
            let jp = d.jacobian_pattern();
            for r in 0..m {
                for k in jp.row_ptr[r]..jp.row_ptr[r + 1] {
                    if let Some(col) = col_of_x[jp.col_idx[k] as usize] {
                        kkt.add(nz + r, col, e.jac[k]);
                    }
                }
                if let Some(s) = pb.slack_of[r] {
                    kkt.add(nz + r, s, -1.0);
                }
                kkt.add(nz + r, nz + r, -dc);
            }
        };

        // ---- inertia correction (W&B §3.1) ----
        let mut dw = 0.0;
        let mut dc = 0.0;
        let mut attempt = 0;
        let factor = loop {
            fill(&mut kkt, dw, dc);
            let f = match Ldlt::factor(&kkt) {
                Ok(f) => f,
                Err(LinalgError::ProblemTooLarge { n, limit }) => {
                    return Ok(finish(
                        &pb,
                        &z,
                        &lambda,
                        &vl,
                        &vu,
                        &e,
                        iter,
                        mu,
                        e0,
                        inf_du,
                        compl(0.0),
                        start,
                        log,
                        SolveStatus::LinearSolverFailed(format!(
                            "KKT system of size {n} exceeds the dense interim limit {limit}"
                        )),
                    ));
                }
                Err(err) => {
                    return Ok(finish(
                        &pb,
                        &z,
                        &lambda,
                        &vl,
                        &vu,
                        &e,
                        iter,
                        mu,
                        e0,
                        inf_du,
                        compl(0.0),
                        start,
                        log,
                        SolveStatus::LinearSolverFailed(err.to_string()),
                    ))
                }
            };
            let inr = f.inertia();
            if inr.positive == nz && inr.negative == m && inr.zero == 0 {
                break Some(f);
            }
            if inr.zero > 0 && m > 0 {
                // W&B §3.1 sets δc = 1e-8 μ^¼ once. That δc can fall below the relative pivot
                // tolerance when δw (and so max|K|) is large, leaving zero pivots forever;
                // deviation (docs/numerical/interior-point.md): grow δc while zeros persist.
                dc = if dc == 0.0 {
                    DELTA_C_BAR * mu.powf(KAPPA_C)
                } else {
                    (dc * KAPPA_W_PLUS_BAR).min(DELTA_C_MAX)
                };
            }
            dw = if attempt == 0 {
                if delta_w_last == 0.0 {
                    DELTA_W_INIT
                } else {
                    DELTA_W_MIN.max(KAPPA_W_MINUS * delta_w_last)
                }
            } else if delta_w_last == 0.0 {
                KAPPA_W_PLUS_BAR * dw
            } else {
                KAPPA_W_PLUS * dw
            };
            attempt += 1;
            if dw > DELTA_W_MAX {
                break None;
            }
        };
        let Some(factor) = factor else {
            status = SolveStatus::RegularizationFailed;
            break;
        };
        if dw > 0.0 {
            delta_w_last = dw;
        }
        let mut sol: Vec<f64> = rhs_z.iter().chain(&rhs_l).copied().collect();
        if factor.solve(&mut sol).is_err() {
            status = SolveStatus::LinearSolverFailed("KKT solve failed".into());
            break;
        }
        let (dz, dl) = sol.split_at(nz);
        let dvl: Vec<f64> = (0..nz)
            .map(|k| {
                if has_lo[k] {
                    let s = z[k] - pb.lo[k];
                    mu / s - vl[k] - vl[k] / s * dz[k]
                } else {
                    0.0
                }
            })
            .collect();
        let dvu: Vec<f64> = (0..nz)
            .map(|k| {
                if has_hi[k] {
                    let s = pb.hi[k] - z[k];
                    mu / s - vu[k] + vu[k] / s * dz[k]
                } else {
                    0.0
                }
            })
            .collect();

        // ---- fraction to boundary ----
        let tau = tau_of(mu);
        let (flo, fhi) = (pb.lo.clone(), pb.hi.clone());
        let ftb = |d: &[f64]| {
            let mut a: f64 = 1.0;
            for k in 0..nz {
                if has_lo[k] && d[k] < 0.0 {
                    a = a.min(-tau * (z[k] - flo[k]) / d[k]);
                }
                if has_hi[k] && d[k] > 0.0 {
                    a = a.min(tau * (fhi[k] - z[k]) / d[k]);
                }
            }
            a
        };
        let a_pr = ftb(dz);
        let mut a_du: f64 = 1.0;
        for k in 0..nz {
            if dvl[k] < 0.0 && has_lo[k] {
                a_du = a_du.min(-tau * vl[k] / dvl[k]);
            }
            if dvu[k] < 0.0 && has_hi[k] {
                a_du = a_du.min(-tau * vu[k] / dvu[k]);
            }
        }

        // ---- ℓ1 merit backtracking ----
        let (blo, bhi) = (pb.lo.clone(), pb.hi.clone());
        let barrier = |z: &[f64], f: f64| {
            let mut v = f;
            for k in 0..nz {
                if has_lo[k] {
                    v -= mu * (z[k] - blo[k]).ln();
                }
                if has_hi[k] {
                    v -= mu * (bhi[k] - z[k]).ln();
                }
            }
            v
        };
        let g1: f64 = e.g.iter().map(|v| v.abs()).sum();
        let dphi: f64 = grad_phi.iter().zip(dz).map(|(a, b)| a * b).sum();
        let l_new = inf_norm(
            &lambda
                .iter()
                .zip(dl)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>(),
        );
        nu = nu.max(l_new + 1.0);
        if g1 > 0.0 && dphi - nu * g1 > -1e-12 * (1.0 + dphi.abs()) {
            nu = nu.max(dphi / g1 + 1.0);
        }
        let merit0 = barrier(&z, e.f) + nu * g1;
        let ddir = dphi - nu * g1;
        let mut alpha = a_pr;
        let mut trials = 0;
        let accepted = 'ls: loop {
            let zt: Vec<f64> = z.iter().zip(dz).map(|(a, b)| a + alpha * b).collect();
            if let Ok((ft, gt)) = pb.objective_and_g(&zt) {
                let theta_t: f64 = gt.iter().map(|v| v.abs()).sum();
                let mt = barrier(&zt, ft) + nu * theta_t;
                if mt.is_finite() && mt <= merit0 + ETA_ARMIJO * alpha * ddir.min(0.0) {
                    break Some(zt);
                }
                // Accept tiny steps that reduce infeasibility without hurting the barrier
                // objective much (avoids stalling at roundoff level near a solution).
                if ddir.abs() < 1e-14 * (1.0 + merit0.abs()) && mt <= merit0 + 1e-12 * merit0.abs()
                {
                    break Some(zt);
                }
                // ---- second-order correction (W&B 2006 §2.4, eqs. 26–28) ----
                // Only for the first trial step when it increased the infeasibility (Maratos
                // effect on curved constraints). Reuses the factorization; the corrected point
                // must pass the same Armijo test.
                if trials == 0 && theta_t >= g1 && m > 0 {
                    let mut c_soc: Vec<f64> =
                        e.g.iter().zip(&gt).map(|(a, b)| alpha * a + b).collect();
                    let mut theta_old = theta_t;
                    for _ in 0..SOC_MAX {
                        let mut s2: Vec<f64> = rhs_z
                            .iter()
                            .copied()
                            .chain(c_soc.iter().map(|v| -v))
                            .collect();
                        if factor.solve(&mut s2).is_err() {
                            break;
                        }
                        let dsoc = &s2[..nz];
                        let a_soc = ftb(dsoc);
                        let zs: Vec<f64> = z.iter().zip(dsoc).map(|(a, b)| a + a_soc * b).collect();
                        let Ok((fs, gs)) = pb.objective_and_g(&zs) else {
                            break;
                        };
                        let theta_s: f64 = gs.iter().map(|v| v.abs()).sum();
                        let ms = barrier(&zs, fs) + nu * theta_s;
                        if ms.is_finite() && ms <= merit0 + ETA_ARMIJO * alpha * ddir.min(0.0) {
                            alpha = a_soc;
                            break 'ls Some(zs);
                        }
                        if theta_s > KAPPA_SOC * theta_old {
                            break;
                        }
                        theta_old = theta_s;
                        c_soc = c_soc.iter().zip(&gs).map(|(a, b)| a_soc * a + b).collect();
                    }
                }
            }
            trials += 1;
            alpha *= 0.5;
            if alpha < ALPHA_MIN {
                break None;
            }
        };
        let Some(zt) = accepted else {
            status = SolveStatus::LineSearchFailed;
            break;
        };
        // ---- update ----
        z = zt;
        // W&B eq. 14c (IPOPT `alpha_for_y = primal`). A full step (`alpha_for_y = full`) was
        // measured: fewer iterations on chained Rosenbrock, but 73 vs 75 verified corpus models
        // (docs/numerical/interior-point.md §4), so the standard rule stays.
        for r in 0..m {
            lambda[r] += alpha * dl[r];
        }
        for k in 0..nz {
            if has_lo[k] {
                vl[k] += a_du * dvl[k];
                let s = z[k] - pb.lo[k];
                vl[k] = vl[k].clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
            }
            if has_hi[k] {
                vu[k] += a_du * dvu[k];
                let s = pb.hi[k] - z[k];
                vu[k] = vu[k].clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
            }
        }
        last_alpha = (alpha, a_du, trials, dw);
        iter += 1;
        e = pb.eval(&z)?;
        // Multiplier reset (deviation, docs/numerical/interior-point.md §5): a step through a
        // (near-)singular Jacobian regularized by a tiny δc produces λ of order ‖c‖/δc, which
        // poisons the Lagrangian Hessian. Replace such λ by the least-squares estimate, which
        // coincides with the true multipliers at a regular KKT point.
        if m > 0 && inf_norm(&lambda) > LAMBDA_RESET {
            if let Some(l) = pb.ls_multipliers(&e, &vl, &vu, &col_of_x) {
                if inf_norm(&l) < inf_norm(&lambda) {
                    lambda = l;
                }
            }
        }
    }
    let jt_l = pb.jt_mul(&e, &lambda, &col_of_x);
    let dual: Vec<f64> = (0..nz)
        .map(|k| e.grad[k] + jt_l[k] - vl[k] + vu[k])
        .collect();
    let mut cmax = 0.0f64;
    for k in 0..nz {
        if has_lo[k] {
            cmax = cmax.max(((z[k] - pb.lo[k]) * vl[k]).abs());
        }
        if has_hi[k] {
            cmax = cmax.max(((pb.hi[k] - z[k]) * vu[k]).abs());
        }
    }
    let e0 = {
        let nb = has_lo.iter().filter(|b| **b).count() + has_hi.iter().filter(|b| **b).count();
        let vsum: f64 = vl.iter().chain(&vu).map(|v| v.abs()).sum();
        let lsum: f64 = lambda.iter().map(|v| v.abs()).sum();
        let s_d = (S_MAX.max((lsum + vsum) / ((m + nb).max(1) as f64))) / S_MAX;
        let s_c = (S_MAX.max(vsum / (nb.max(1) as f64))) / S_MAX;
        (inf_norm(&dual) / s_d).max(inf_norm(&e.g)).max(cmax / s_c)
    };
    Ok(finish(
        &pb,
        &z,
        &lambda,
        &vl,
        &vu,
        &e,
        iter,
        mu,
        e0,
        inf_norm(&dual),
        cmax,
        start,
        log,
        status,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish(
    pb: &Problem<'_>,
    z: &[f64],
    lambda: &[f64],
    vl: &[f64],
    vu: &[f64],
    e: &Eval,
    iter: usize,
    mu: f64,
    scaled_error: f64,
    inf_du: f64,
    compl: f64,
    start: Instant,
    log: Vec<IterationRecord>,
    status: SolveStatus,
) -> SolveReport {
    let x = pb.x_of(z);
    let mut z_lower = vec![0.0; pb.nx];
    let mut z_upper = vec![0.0; pb.nx];
    for (k, &i) in pb.free.iter().enumerate() {
        z_lower[i] = vl[k];
        z_upper[i] = vu[k];
    }
    // Primal infeasibility in the original constraints cL ≤ c ≤ cU (slacks may lag by μ).
    let mut inf_pr = 0.0f64;
    for r in 0..pb.m {
        let c = e.c[r];
        inf_pr = inf_pr.max(pb.c_lo[r] - c).max(c - pb.c_hi[r]);
    }
    let message = match &status {
        SolveStatus::Converged => format!("converged in {iter} iterations"),
        SolveStatus::Acceptable => format!("solved to an acceptable level in {iter} iterations"),
        SolveStatus::MaxIterations => format!("maximum iterations ({iter}) reached"),
        SolveStatus::TimeLimit => "time limit reached".into(),
        SolveStatus::LineSearchFailed => format!(
            "line search failed at iteration {iter} (primal infeasibility {inf_pr:.3e}); the problem may be locally infeasible"
        ),
        SolveStatus::RegularizationFailed => "KKT regularization failed".into(),
        SolveStatus::ComplementarityFailed => "a complementarity condition is not met".into(),
        SolveStatus::Diverged => "iterates diverged".into(),
        SolveStatus::LinearSolverFailed(s) => s.clone(),
        SolveStatus::LocallyInfeasible | SolveStatus::RestorationFailed => {
            unreachable!("the interim method has no restoration phase")
        }
    };
    let intermediates =
        pb.d.compiled()
            .evaluate_intermediates_lenient(&x, &pb.p)
            .map(|(v, _)| v)
            .unwrap_or_default();
    SolveReport {
        status,
        x,
        objective: e.f,
        constraints: e.c.clone(),
        intermediates,
        lambda: lambda.to_vec(),
        z_lower,
        z_upper,
        iterations: iter,
        primal_infeasibility: inf_pr.max(0.0),
        dual_infeasibility: inf_du,
        complementarity: compl,
        scaled_error,
        mu,
        solve_time: start.elapsed().as_secs_f64(),
        log,
        halley_stats: HigherOrderStats::default(),
        active_set_stats: ActiveSetStats::default(),
        message,
        domain_guards: 0,
        eliminated_intermediates: 0,
        released_equations: Vec::new(),
    }
}
