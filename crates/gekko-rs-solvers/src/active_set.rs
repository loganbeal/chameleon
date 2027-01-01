//! Reduced-space filter-SQP active-set NLP solver (`Algorithm::ActiveSet`).
//!
//! Solves smooth NLPs in standard bound-constrained equality form (`Nlp`):
//! ```text
//! minimize_z   f(z)
//! subject to   g(z) = 0,   z_L ≤ z ≤ z_U
//! ```
//! exploiting `Nlp::inequality_slack()` when available (all compiled [`ModelNlp`] instances)
//! so that:
//! - active variable bounds are eliminated directly from the Hessian/KKT block (dimension −1),
//! - inactive inequality constraints and their slacks are omitted from the KKT matrix (dimension −2),
//! - active inequality constraints drop their slack column and enter as equalities (dimension −1).
//!
//! Sparse KKT factorizations reuse a single minimum-degree ordering computed once on the full
//! primal-constraint graph, inducing an O(n + m) subgraph ordering whenever the working set
//! changes and reusing the exact symbolic factorization whenever the working set stays fixed.
//!
//! **Algorithm provenance:**
//! - Active-set SQP with filter line search and second-order correction: R. Fletcher and
//!   S. Leyffer, *Math. Program.* 91 (2002) 239–269; J. Nocedal and S. J. Wright,
//!   *Numerical Optimization*, 2nd ed., Ch. 16 & 18.
//! - Primal-dual active-set identification (Ψ-threshold / semismooth Newton): F. Facchinei,
//!   A. Fischer, and C. Kanzow, *SIAM J. Optim.* 9 (1998) 14–32; M. Hintermüller, K. Ito,
//!   and K. Kunisch, *SIAM J. Optim.* 13 (2002) 865–888; C. Oberlin and S. J. Wright,
//!   *SIAM J. Optim.* 17 (2006) 577–605.
//! - Filter line search, inertia correction, and feasibility restoration structure aligned with
//!   [`crate::filter`] (Wächter & Biegler 2006). No code was copied from any external solver.

#![allow(clippy::needless_range_loop)]

use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::diag::ModelError;
use gekko_rs_linalg::sparse::minimum_degree;
use gekko_rs_linalg::{Inertia, LinalgError};

use crate::bfgs::{CompactLbfgs, DenseBfgs, HessianApproximation, LowRankHessian};
use crate::filter::{fixed_variable_multipliers, penalty_rounds};
use crate::halley::{GateState, HigherOrderStats, StepMethod};
use crate::ipm::{IterationRecord, LinearSolver, SolveOptions, SolveReport, SolveStatus};
use crate::kkt::{use_sparse, Kkt, RESIDUAL_RATIO_MAX, RESIDUAL_RATIO_SINGULAR};
use crate::nlp::{ModelNlp, Nlp, RestorationNlp, RESTORATION_RHO};

/// Working-set selection and update strategy for [`Algorithm::ActiveSet`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveSetStrategy {
    /// Hybrid batch + single-pivot active set (default): activates violated inequalities in
    /// batches when degrees of freedom allow, then refines the QP working set with exact
    /// blocking/dropping and anti-cycling.
    #[default]
    Hybrid,
    /// Classic primal active-set SQP: adds one blocking constraint or drops one negative
    /// multiplier per minor QP iteration (Nocedal & Wright Ch. 16/18).
    Classic,
    /// Primal-dual active-set (PDAS / Facchinei–Fischer–Kanzow Ψ-threshold): performs batch
    /// multiplier-and-violation working-set updates with single-pivot fallback on cycling.
    Pdas,
}

/// Configuration options for the active-set NLP solver (`Algorithm::ActiveSet`).
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveSetOptions {
    /// Working-set update strategy (default: `Hybrid`).
    pub strategy: ActiveSetStrategy,
    /// Maximum minor QP iterations per major SQP iteration on nonlinear problems (default: 80).
    /// Linear/quadratic problems automatically allow up to `max(max_minor_iter, 4 * (n + m))`
    /// minor steps since a single major step solves the problem exactly.
    pub max_minor_iter: usize,
    /// Primal tolerance for treating a bound or inequality as active (default: 1e-8).
    pub active_tol: f64,
    /// Drop-multiplier hysteresis factor used with the Ψ identification measure (default: 0.1).
    pub drop_tol: f64,
    /// Enable second-order correction (SOC) reusing the active reduced KKT factorization
    /// (default: true).
    pub soc: bool,
}

impl Default for ActiveSetOptions {
    fn default() -> Self {
        Self {
            strategy: ActiveSetStrategy::Hybrid,
            max_minor_iter: 80,
            active_tol: 1e-8,
            drop_tol: 0.1,
            soc: true,
        }
    }
}

/// Diagnostic counters reported by the active-set (and semi-active-set) solvers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActiveSetStats {
    /// Total minor QP active-set iterations executed across all major iterations.
    pub minor_iterations: usize,
    /// Total working-set changes (additions + removals).
    pub working_set_changes: usize,
    /// Number of active variable bounds + active inequality constraints at termination.
    pub active_constraints: usize,
    /// Number of semi-active constraints at termination (always 0 for pure active-set).
    pub semi_active_constraints: usize,
    /// Number of reduced KKT symbolic refactorizations due to working-set changes.
    pub symbolic_rebuilds: usize,
    /// Number of numeric KKT factorizations performed.
    pub factorizations: usize,
}

/// Working-set status of a bounded variable or inequality constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BoundStatus {
    Free,
    Lower,
    Upper,
}

// Constants aligned with filter.rs for consistent globalization & scaling.
const S_MAX: f64 = 100.0;
const DIVERGE: f64 = 1e20;
const OBJ_SCALE_MAX_GRADIENT: f64 = 100.0;
const GAMMA_THETA: f64 = 1e-5;
const GAMMA_PHI: f64 = 1e-8;
const DELTA: f64 = 1.0;
const S_THETA: f64 = 1.1;
const S_PHI: f64 = 2.3;
const ETA_PHI: f64 = 1e-4;
const OBJ_MAX_INC: f64 = 5.0;
const SOC_MAX: usize = 4;
const KAPPA_SOC: f64 = 0.99;
const KAPPA_RESTO: f64 = 0.9;
const ALPHA_MIN: f64 = 1e-12;
const STALL_STEP: f64 = 1e-12;
const ACCEPTABLE_TOL: f64 = 1e-6;
const ACCEPTABLE_ITER: usize = 15;
const ACCEPTABLE_FALLBACK_FACTOR: f64 = 100.0;
const ACCEPTABLE_CONSTR_VIOL: f64 = 1e-2;
const ACCEPTABLE_COMPL: f64 = 1e-2;
const DELTA_W_INIT: f64 = 1e-4;
const DELTA_W_MAX: f64 = 1e20;
const DELTA_W_MIN: f64 = 1e-20;
const KAPPA_W_PLUS: f64 = 8.0;
const KAPPA_W_PLUS_BAR: f64 = 100.0;
const KAPPA_W_MINUS: f64 = 1.0 / 3.0;
const DELTA_C_BAR: f64 = 1e-11;
const DELTA_C_MAX: f64 = 1e-2;
const DELTA_C_REL: f64 = 1e-12;
const RESIDUAL_RATIO_UNUSABLE: f64 = 1e-2;
const WATCHDOG_TRIGGER: usize = 10;
const WATCHDOG_TRIALS: usize = 3;

#[derive(Clone, Debug)]
struct Filter {
    entries: Vec<(f64, f64)>,
    theta_max: f64,
}

impl Filter {
    fn acceptable(&self, theta: f64, phi: f64) -> bool {
        theta < self.theta_max && self.entries.iter().all(|&(t, p)| theta < t || phi < p)
    }
    fn add(&mut self, theta: f64, phi: f64) {
        self.entries.retain(|&(t, p)| !(t >= theta && p >= phi));
        self.entries.push((theta, phi));
    }
}

#[derive(Clone, Copy, Debug)]
struct Ref {
    theta: f64,
    phi: f64,
    dphi: f64,
    theta_min: f64,
}

impl Ref {
    fn switching(&self, alpha: f64) -> bool {
        self.dphi < 0.0 && alpha * (-self.dphi).powf(S_PHI) > DELTA * self.theta.powf(S_THETA)
    }
    fn accept(&self, alpha: f64, th: f64, ph: f64, filter: &Filter) -> Option<bool> {
        if !ph.is_finite() || !th.is_finite() || !filter.acceptable(th, ph) {
            return None;
        }
        if objective_blows_up(self.phi, ph) {
            return None;
        }
        if self.theta <= self.theta_min && self.switching(alpha) {
            (ph <= self.phi + ETA_PHI * alpha * self.dphi).then_some(true)
        } else {
            (th <= (1.0 - GAMMA_THETA) * self.theta || ph <= self.phi - GAMMA_PHI * self.theta)
                .then_some(false)
        }
    }
}

fn objective_blows_up(phi: f64, ph: f64) -> bool {
    if ph <= phi {
        return false;
    }
    let basval = if phi.abs() > 10.0 {
        phi.abs().log10()
    } else {
        1.0
    };
    (ph - phi).log10() > OBJ_MAX_INC + basval
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

/// Structural view of an [`Nlp`] separating primal variables from inequality slack columns.
struct ProblemLayout {
    /// Total NLP variables (`n`).
    n_total: usize,
    /// Total constraint rows (`m`).
    m_total: usize,
    /// Indices into `z` of non-slack primal variables (length `n_p`).
    primal_vars: Vec<usize>,
    /// Bounds of primal variables (length `n_p`).
    x_lo: Vec<f64>,
    x_hi: Vec<f64>,
    /// For each constraint row `r`: `Some(slack_z_col)` if inequality, `None` if equality.
    slack_of_row: Vec<Option<usize>>,
    /// Constraint bounds for each row `r` (`c_lo[r] == c_hi[r] == 0.0` for equalities in `g(z)`
    /// form, or the slack bounds `[lo[s], hi[s]]` for inequalities).
    c_lo: Vec<f64>,
    c_hi: Vec<f64>,
    /// List of inequality row indices.
    ineq_rows: Vec<usize>,
    /// Filtered Jacobian entries `(row, primal_idx, src_jac_idx)` excluding slack `-1` entries.
    jac_entries: Vec<(usize, usize, usize)>,
    /// CSR row pointers into `jac_entries` sorted by row (length `m_total + 1`).
    jac_row_ptr: Vec<usize>,
    /// Filtered Hessian entries `(p_row >= p_col, src_hess_idx)` over primal variables.
    hess_entries: Vec<(usize, usize, usize)>,
    /// Base minimum-degree ordering of the full `(n_p + m_total)` graph for fast O(n+m)
    /// induced orderings of reduced active-set KKT submatrices.
    base_perm: Option<Vec<usize>>,
}

impl ProblemLayout {
    fn new(nlp: &dyn Nlp, hess_struct: &[(usize, usize)], linear_solver: LinearSolver) -> Self {
        let n_total = nlp.n();
        let m_total = nlp.m();
        let lo = nlp.lower();
        let hi = nlp.upper();
        let raw_slacks = nlp.inequality_slack();
        let mut is_slack = vec![false; n_total];
        let mut slack_of_row = vec![None; m_total];
        for r in 0..m_total {
            if let Some(Some(s)) = raw_slacks.get(r) {
                if *s < n_total {
                    is_slack[*s] = true;
                    slack_of_row[r] = Some(*s);
                }
            }
        }
        let mut primal_vars = Vec::with_capacity(n_total);
        let mut primal_of_z = vec![None; n_total];
        let mut x_lo = Vec::with_capacity(n_total);
        let mut x_hi = Vec::with_capacity(n_total);
        for k in 0..n_total {
            if !is_slack[k] {
                primal_of_z[k] = Some(primal_vars.len());
                primal_vars.push(k);
                x_lo.push(lo[k]);
                x_hi.push(hi[k]);
            }
        }
        let n_p = primal_vars.len();
        let mut c_lo = vec![0.0; m_total];
        let mut c_hi = vec![0.0; m_total];
        let mut ineq_rows = Vec::new();
        for r in 0..m_total {
            if let Some(s) = slack_of_row[r] {
                c_lo[r] = lo[s];
                c_hi[r] = hi[s];
                ineq_rows.push(r);
            }
        }
        // Group Jacobian entries by row over primal variables (excluding slack `-1` entries).
        let mut row_buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m_total];
        for (src, &(r, c)) in nlp.jacobian_structure().iter().enumerate() {
            if let Some(pc) = primal_of_z[c] {
                row_buckets[r].push((pc, src));
            }
        }
        let mut jac_row_ptr = Vec::with_capacity(m_total + 1);
        let mut jac_entries = Vec::new();
        jac_row_ptr.push(0);
        for r in 0..m_total {
            for &(pc, src) in &row_buckets[r] {
                jac_entries.push((r, pc, src));
            }
            jac_row_ptr.push(jac_entries.len());
        }
        let mut hess_entries = Vec::with_capacity(hess_struct.len());
        for (src, &(i, j)) in hess_struct.iter().enumerate() {
            if let (Some(a), Some(b)) = (primal_of_z[i], primal_of_z[j]) {
                hess_entries.push((a.max(b), a.min(b), src));
            }
        }
        let full_dim = n_p + m_total;
        let base_perm = if full_dim > 0 && use_sparse(linear_solver, full_dim) {
            let mut full_coords: Vec<(usize, usize)> = hess_entries
                .iter()
                .map(|&(a, b, _)| (a, b))
                .chain(jac_entries.iter().map(|&(r, pc, _)| (n_p + r, pc)))
                .collect();
            for i in 0..full_dim {
                full_coords.push((i, i));
            }
            Some(minimum_degree(full_dim, &full_coords))
        } else {
            None
        };
        Self {
            n_total,
            m_total,
            primal_vars,
            x_lo,
            x_hi,
            slack_of_row,
            c_lo,
            c_hi,
            ineq_rows,
            jac_entries,
            jac_row_ptr,
            hess_entries,
            base_perm,
        }
    }

    fn n_p(&self) -> usize {
        self.primal_vars.len()
    }

    /// Build full `z` vector from primal values `x` and raw constraint values `c_raw`
    /// (putting slacks at `c_raw[r]` so `g[r] = c_raw[r] - s_r = 0`).
    fn build_z(&self, x: &[f64], c_raw: Option<&[f64]>) -> Vec<f64> {
        let mut z = vec![0.0; self.n_total];
        for (p_idx, &z_col) in self.primal_vars.iter().enumerate() {
            z[z_col] = x[p_idx];
        }
        if let Some(c) = c_raw {
            for r in 0..self.m_total {
                if let Some(s) = self.slack_of_row[r] {
                    z[s] = c[r];
                }
            }
        }
        z
    }

    /// Compute `J * p` for all rows `0..m_total`.
    fn j_mul(&self, jv: &[f64], p: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.m_total];
        for r in 0..self.m_total {
            let mut sum = 0.0;
            for k in self.jac_row_ptr[r]..self.jac_row_ptr[r + 1] {
                let (_, pc, src) = self.jac_entries[k];
                sum += jv[src] * p[pc];
            }
            out[r] = sum;
        }
        out
    }

    /// Compute `J^T * y` over primal variables `0..n_p`.
    fn jt_mul(&self, jv: &[f64], y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_p()];
        for &(r, pc, src) in &self.jac_entries {
            let yr = y[r];
            if yr != 0.0 {
                out[pc] += jv[src] * yr;
            }
        }
        out
    }

    /// Compute symmetric Hessian-vector product `H * p` over primal variables `0..n_p`.
    fn h_mul(&self, hv: &[f64], p: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_p()];
        for &(a, b, src) in &self.hess_entries {
            let v = hv[src];
            out[a] += v * p[b];
            if a != b {
                out[b] += v * p[a];
            }
        }
        out
    }
}

/// Evaluated quantities at a primal iterate `x`.
struct EvalAS {
    f: f64,
    grad: Vec<f64>,  // length n_p
    c_val: Vec<f64>, // length m_total: equality residual g[r] for eq, c_r(x) for ineq
    jv: Vec<f64>,    // full Nlp jacobian values
}

fn eval_as(nlp: &mut dyn Nlp, lay: &ProblemLayout, x: &[f64]) -> Result<EvalAS, ModelError> {
    let z = lay.build_z(x, None);
    let mut grad_z = vec![0.0; lay.n_total];
    let f = nlp.gradient(&z, &mut grad_z)?;
    let mut g = vec![0.0; lay.m_total];
    let mut jv = vec![0.0; nlp.jacobian_structure().len()];
    nlp.jacobian(&z, &mut g, &mut jv)?;
    // Since z[slack] == 0.0 in build_z(x, None), for inequality rows g[r] = c_r(x) - 0 = c_r(x)!
    // For equality rows g[r] is the equality residual directly.
    let grad: Vec<f64> = lay.primal_vars.iter().map(|&k| grad_z[k]).collect();
    Ok(EvalAS {
        f,
        grad,
        c_val: g,
        jv,
    })
}

fn trial_as(nlp: &mut dyn Nlp, lay: &ProblemLayout, x: &[f64]) -> Option<(f64, Vec<f64>)> {
    let z = lay.build_z(x, None);
    let f = nlp.objective(&z).ok()?;
    let mut g = vec![0.0; lay.m_total];
    nlp.constraints(&z, &mut g).ok()?;
    (f.is_finite() && g.iter().all(|v| v.is_finite())).then_some((f, g))
}

/// Total 1-norm constraint + bound violation θ(x).
fn violation_l1(lay: &ProblemLayout, x: &[f64], c_val: &[f64]) -> f64 {
    let mut th = 0.0;
    for r in 0..lay.m_total {
        if lay.slack_of_row[r].is_some() {
            if lay.c_lo[r].is_finite() && c_val[r] < lay.c_lo[r] {
                th += lay.c_lo[r] - c_val[r];
            }
            if lay.c_hi[r].is_finite() && c_val[r] > lay.c_hi[r] {
                th += c_val[r] - lay.c_hi[r];
            }
        } else {
            th += c_val[r].abs();
        }
    }
    for j in 0..lay.n_p() {
        if lay.x_lo[j].is_finite() && x[j] < lay.x_lo[j] {
            th += lay.x_lo[j] - x[j];
        }
        if lay.x_hi[j].is_finite() && x[j] > lay.x_hi[j] {
            th += x[j] - lay.x_hi[j];
        }
    }
    th
}

/// Max-norm constraint + bound violation `inf_pr`.
fn violation_inf(lay: &ProblemLayout, x: &[f64], c_val: &[f64]) -> f64 {
    let mut mx = 0.0f64;
    for r in 0..lay.m_total {
        if lay.slack_of_row[r].is_some() {
            if lay.c_lo[r].is_finite() {
                mx = mx.max(lay.c_lo[r] - c_val[r]);
            }
            if lay.c_hi[r].is_finite() {
                mx = mx.max(c_val[r] - lay.c_hi[r]);
            }
        } else {
            mx = mx.max(c_val[r].abs());
        }
    }
    for j in 0..lay.n_p() {
        if lay.x_lo[j].is_finite() {
            mx = mx.max(lay.x_lo[j] - x[j]);
        }
        if lay.x_hi[j].is_finite() {
            mx = mx.max(x[j] - lay.x_hi[j]);
        }
    }
    mx
}

fn clamp_to_bounds(x: &mut [f64], lo: &[f64], hi: &[f64]) {
    for j in 0..x.len() {
        if lo[j].is_finite() && x[j] < lo[j] {
            x[j] = lo[j];
        }
        if hi[j].is_finite() && x[j] > hi[j] {
            x[j] = hi[j];
        }
    }
}

fn ws_hash(var_ws: &[BoundStatus], ineq_ws: &[BoundStatus]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    var_ws.hash(&mut h);
    ineq_ws.hash(&mut h);
    h.finish()
}

/// Cached reduced KKT matrix for a given working set `(var_ws, ineq_ws)`.
///
/// Reuses the exact symbolic factorization whenever `(var_ws, ineq_ws)` is unchanged, and
/// induces an O(n + m) elimination order from `ProblemLayout::base_perm` whenever it changes.
struct ReducedKktCache {
    var_ws: Vec<BoundStatus>,
    ineq_ws: Vec<BoundStatus>,
    free_vars: Vec<usize>,
    free_of_p: Vec<Option<usize>>,
    act_rows: Vec<usize>,
    act_of_r: Vec<Option<usize>>,
    /// Source index in `hv` for each entry in the reduced Hessian.
    hess_src: Vec<usize>,
    /// Source index in `jv` for each entry in the reduced Jacobian.
    jac_src: Vec<usize>,
    kkt: Option<Kkt>,
    /// Reusable value buffers to avoid per-factor heap churn.
    hv_red: Vec<f64>,
    jv_red: Vec<f64>,
    zeros_n: Vec<f64>,
    linear_solver: LinearSolver,
    is_lbfgs: bool,
    symbolic_rebuilds: usize,
}

impl ReducedKktCache {
    fn new(linear_solver: LinearSolver, is_lbfgs: bool) -> Self {
        Self {
            var_ws: Vec::new(),
            ineq_ws: Vec::new(),
            free_vars: Vec::new(),
            free_of_p: Vec::new(),
            act_rows: Vec::new(),
            act_of_r: Vec::new(),
            hess_src: Vec::new(),
            jac_src: Vec::new(),
            kkt: None,
            hv_red: Vec::new(),
            jv_red: Vec::new(),
            zeros_n: Vec::new(),
            linear_solver,
            is_lbfgs,
            symbolic_rebuilds: 0,
        }
    }

    /// Ensure the cached KKT structure matches `(var_ws, ineq_ws)`.
    fn prepare(
        &mut self,
        lay: &ProblemLayout,
        var_ws: &[BoundStatus],
        ineq_ws: &[BoundStatus],
    ) -> Result<(), LinalgError> {
        if self.var_ws == var_ws && self.ineq_ws == ineq_ws && self.free_of_p.len() == lay.n_p() {
            return Ok(());
        }
        let n_p = lay.n_p();
        self.var_ws.clear();
        self.var_ws.extend_from_slice(var_ws);
        self.ineq_ws.clear();
        self.ineq_ws.extend_from_slice(ineq_ws);

        self.free_vars.clear();
        self.free_of_p.assign_len(n_p, None);
        for j in 0..n_p {
            if var_ws[j] == BoundStatus::Free {
                self.free_of_p[j] = Some(self.free_vars.len());
                self.free_vars.push(j);
            }
        }
        self.act_rows.clear();
        self.act_of_r.assign_len(lay.m_total, None);
        for r in 0..lay.m_total {
            let active = if lay.slack_of_row[r].is_some() {
                ineq_ws[r] != BoundStatus::Free
            } else {
                true
            };
            if active {
                // Skip rows whose primal variables are all fixed in `var_ws`: an empty row in the
                // reduced Jacobian guarantees a singular KKT matrix and forces unnecessary `dc`.
                let has_free = (lay.jac_row_ptr[r]..lay.jac_row_ptr[r + 1])
                    .any(|k| self.free_of_p[lay.jac_entries[k].1].is_some());
                if has_free {
                    self.act_of_r[r] = Some(self.act_rows.len());
                    self.act_rows.push(r);
                }
            }
        }

        let n_f = self.free_vars.len();
        let m_a = self.act_rows.len();
        let dim = n_f + m_a;

        self.hess_src.clear();
        let mut h_coords = Vec::new();
        if !self.is_lbfgs {
            for &(a, b, src) in &lay.hess_entries {
                if let (Some(fa), Some(fb)) = (self.free_of_p[a], self.free_of_p[b]) {
                    h_coords.push((fa.max(fb), fa.min(fb)));
                    self.hess_src.push(src);
                }
            }
        }
        self.jac_src.clear();
        let mut j_coords = Vec::new();
        for &(r, pc, src) in &lay.jac_entries {
            if let (Some(ar), Some(fc)) = (self.act_of_r[r], self.free_of_p[pc]) {
                j_coords.push((ar, fc));
                self.jac_src.push(src);
            }
        }

        self.hv_red.resize(self.hess_src.len(), 0.0);
        self.jv_red.resize(self.jac_src.len(), 0.0);
        self.zeros_n.resize(n_f, 0.0);

        if dim == 0 {
            self.kkt = None;
            return Ok(());
        }

        // Induce elimination ordering from `base_perm` in O(n_p + m_total).
        let ordering = lay.base_perm.as_ref().and_then(|bp| {
            if !use_sparse(self.linear_solver, dim) {
                return None;
            }
            let mut perm = Vec::with_capacity(dim);
            for &old in bp {
                if old < n_p {
                    if let Some(f_idx) = self.free_of_p[old] {
                        perm.push(f_idx);
                    }
                } else {
                    let r = old - n_p;
                    if let Some(a_idx) = self.act_of_r[r] {
                        perm.push(n_f + a_idx);
                    }
                }
            }
            (perm.len() == dim).then_some(perm)
        });

        self.kkt = Some(Kkt::new_ordered(
            n_f,
            m_a,
            &h_coords,
            &j_coords,
            self.linear_solver,
            ordering,
        )?);
        self.symbolic_rebuilds += 1;
        Ok(())
    }

    fn factor_exact(
        &mut self,
        hv: &[f64],
        jv: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        for (dst, &src) in self.hv_red.iter_mut().zip(&self.hess_src) {
            *dst = hv[src];
        }
        for (dst, &src) in self.jv_red.iter_mut().zip(&self.jac_src) {
            *dst = jv[src];
        }
        let kkt = self.kkt.as_mut().expect("dim > 0");
        kkt.factor(&self.hv_red, &self.zeros_n, &self.jv_red, dw, dc)
    }

    fn factor_lbfgs(
        &mut self,
        sigma_diag: f64,
        lr_full: Option<&LowRankHessian>,
        jv: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        for (dst, &src) in self.jv_red.iter_mut().zip(&self.jac_src) {
            *dst = jv[src];
        }
        // Restrict low-rank columns `W` to free variables in `0..n_f`.
        let n_f = self.free_vars.len();
        let lr_red = lr_full.and_then(|lr| {
            if lr.rank() == 0 || n_f == 0 {
                return None;
            }
            let w_cols: Vec<Vec<f64>> = lr
                .w_cols
                .iter()
                .map(|col| {
                    self.free_vars
                        .iter()
                        .map(|&p| if p < lr.nb { col[p] } else { 0.0 })
                        .collect()
                })
                .collect();
            Some(LowRankHessian {
                sigma: lr.sigma,
                nb: n_f,
                w_cols,
                m_mat: lr.m_mat.clone(),
                m_factor: lr.m_factor.clone(),
            })
        });
        let kkt = self.kkt.as_mut().expect("dim > 0");
        kkt.factor_lbfgs(
            sigma_diag,
            n_f,
            lr_red.as_ref(),
            &self.zeros_n,
            &self.jv_red,
            dw,
            dc,
        )
    }
}

trait AssignLen<T> {
    fn assign_len(&mut self, len: usize, val: T);
}
impl<T: Clone> AssignLen<T> for Vec<T> {
    fn assign_len(&mut self, len: usize, val: T) {
        self.clear();
        self.resize(len, val);
    }
}

/// Per-run Hessian state for active-set SQP.
enum HessianStateAS {
    Exact { hv: Vec<f64>, hv_next: Vec<f64> },
    DenseBfgs { bfgs: DenseBfgs, hv: Vec<f64> },
    Lbfgs { lbfgs: CompactLbfgs },
}

impl HessianStateAS {
    fn reset(&mut self) {
        match self {
            HessianStateAS::Exact { .. } => {}
            HessianStateAS::DenseBfgs { bfgs, .. } => bfgs.reset(),
            HessianStateAS::Lbfgs { lbfgs } => lbfgs.reset(),
        }
    }

    fn h_mul(&self, lay: &ProblemLayout, lr: Option<&LowRankHessian>, v: &[f64]) -> Vec<f64> {
        let n_p = lay.n_p();
        match self {
            HessianStateAS::Exact { hv, .. } | HessianStateAS::DenseBfgs { hv, .. } => {
                lay.h_mul(hv, v)
            }
            HessianStateAS::Lbfgs { lbfgs } => {
                if let Some(lr) = lr {
                    lr.mul_vec(v)
                } else {
                    let s = lbfgs.sigma();
                    (0..n_p).map(|j| s * v[j]).collect()
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        lay: &ProblemLayout,
        x_old: &[f64],
        e_old: &EvalAS,
        x_new: &[f64],
        e_new: &EvalAS,
        lambda_new: &[f64],
    ) {
        if matches!(self, HessianStateAS::Exact { .. }) || lay.n_p() == 0 {
            return;
        }
        let jt_old = lay.jt_mul(&e_old.jv, lambda_new);
        let jt_new = lay.jt_mul(&e_new.jv, lambda_new);
        let s: Vec<f64> = x_new.iter().zip(x_old).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = (0..lay.n_p())
            .map(|j| (e_new.grad[j] + jt_new[j]) - (e_old.grad[j] + jt_old[j]))
            .collect();
        let scale = inf_norm(x_new);
        match self {
            HessianStateAS::DenseBfgs { bfgs, .. } => bfgs.update(&s, &y, scale),
            HessianStateAS::Lbfgs { lbfgs } => lbfgs.update(&s, &y, scale),
            HessianStateAS::Exact { .. } => {}
        }
    }
}

/// Factor the reduced KKT matrix with inertia correction `(n_f, m_a, 0)` and solve for `rhs`.
/// Returns `(sol, dw_used, dc_used, needed_dc)`.
#[allow(clippy::too_many_arguments)]
fn factor_and_solve_reduced(
    cache: &mut ReducedKktCache,
    hess_state: &HessianStateAS,
    lbfgs_lr: Option<&LowRankHessian>,
    jv: &[f64],
    rhs: &[f64],
    dw_floor: f64,
    delta_w_last: f64,
    pure_lp: bool,
    stats: &mut ActiveSetStats,
) -> Result<Option<(Vec<f64>, f64, f64)>, LinalgError> {
    let n_f = cache.free_vars.len();
    let m_a = cache.act_rows.len();
    let dim = n_f + m_a;
    if dim == 0 {
        return Ok(Some((Vec::new(), dw_floor, 0.0)));
    }
    let mut dw = dw_floor;
    let mut dc = if m_a > n_f { DELTA_C_BAR } else { 0.0 };
    let mut attempt = 0usize;
    let mut pretended = false;
    let mut quality_tried = false;

    loop {
        stats.factorizations += 1;
        let inr = match hess_state {
            HessianStateAS::Exact { hv, .. } | HessianStateAS::DenseBfgs { hv, .. } => {
                cache.factor_exact(hv, jv, dw, dc)?
            }
            HessianStateAS::Lbfgs { lbfgs } => {
                cache.factor_lbfgs(lbfgs.sigma(), lbfgs_lr, jv, dw, dc)?
            }
        };
        let mut singular = inr.zero > 0;
        let mut inr = inr;
        let correct = |i: &Inertia| i.positive == n_f && i.negative == m_a && i.zero == 0;
        if correct(&inr) {
            let mut sol = rhs.to_vec();
            let kkt = cache.kkt.as_mut().unwrap();
            let mut res = kkt.solve(&mut sol);
            if !quality_tried && matches!(res, Ok(r) if r > RESIDUAL_RATIO_MAX) {
                quality_tried = true;
                if let Some(i2) = kkt.increase_quality()? {
                    stats.factorizations += 1;
                    inr = i2;
                    if correct(&inr) {
                        sol = rhs.to_vec();
                        res = kkt.solve(&mut sol);
                    }
                }
            }
            if correct(&inr) {
                match res {
                    Ok(ratio)
                        if ratio <= RESIDUAL_RATIO_MAX
                            || ratio < RESIDUAL_RATIO_SINGULAR
                            || (pretended && ratio < RESIDUAL_RATIO_UNUSABLE) =>
                    {
                        return Ok(Some((sol, dw, dc)));
                    }
                    other => {
                        if other.is_ok() {
                            pretended = true;
                        }
                        singular = true;
                    }
                }
            } else {
                singular = inr.zero > 0;
            }
        }
        // Genuine active-Jacobian rank deficiency (`inr.negative < m_a`): escalate `dc` up to 1e-6
        // before touching `dw`, since raising `dw` cannot repair rank-deficient constraint rows.
        if singular && m_a > 0 && inr.negative < m_a && dc < 1e-6 {
            dc = (dc * KAPPA_W_PLUS_BAR).max(DELTA_C_BAR);
            continue;
        }
        // Pure LP (`H == 0` identically): try a well-conditioned 1e-6 proximal weight first so
        // steps traverse the polytope cleanly without ill-conditioning sparse LDLt.
        if pure_lp && attempt == 0 && dw == 0.0 && inr.negative == m_a && inr.zero > 0 {
            dw = 1e-6;
            attempt += 1;
            continue;
        }
        // If `dw > 0` already failed with a singular solve (e.g. near-dependent active rows that
        // passed the inertia check only via tiny pivots), add tiny `dc`.
        if singular && m_a > 0 && dc == 0.0 && dw > 0.0 {
            dc = DELTA_C_BAR;
            continue;
        }
        dw = if attempt == 0 || (pure_lp && attempt == 1 && dw <= 1e-5) {
            let base = if delta_w_last == 0.0 {
                DELTA_W_INIT
            } else {
                DELTA_W_MIN.max(KAPPA_W_MINUS * delta_w_last)
            };
            base.max(if dw > 0.0 { KAPPA_W_PLUS * dw } else { 0.0 })
        } else if delta_w_last == 0.0 {
            (KAPPA_W_PLUS_BAR * dw).max(DELTA_W_INIT)
        } else {
            (KAPPA_W_PLUS * dw).max(DELTA_W_INIT)
        };
        if singular && m_a > 0 && (dc > 0.0 || inr.negative < m_a) {
            dc = (dc * KAPPA_W_PLUS_BAR)
                .clamp(DELTA_C_BAR, DELTA_C_MAX)
                .max(DELTA_C_REL * dw);
        }
        attempt += 1;
        if dw > DELTA_W_MAX {
            return Ok(None);
        }
    }
}

/// Output of the inner active-set QP solver for one major SQP iteration.
struct QpResult {
    p: Vec<f64>,
    lambda_qp: Vec<f64>,
    vl_qp: Vec<f64>,
    vu_qp: Vec<f64>,
    dw: f64,
    qp_converged: bool,
    infeasible_qp: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstraintRef {
    Var(usize, BoundStatus),
    Ineq(usize, BoundStatus),
}

/// Solve the linearized QP subproblem at `(x, e, H)` using reduced-space active-set minor
/// iterations, updating `(var_ws, ineq_ws)` in place.
#[allow(clippy::too_many_arguments)]
fn solve_qp_subproblem(
    lay: &ProblemLayout,
    x: &[f64],
    e: &EvalAS,
    hess_state: &HessianStateAS,
    lbfgs_lr: Option<&LowRankHessian>,
    cache: &mut ReducedKktCache,
    var_ws: &mut [BoundStatus],
    ineq_ws: &mut [BoundStatus],
    delta_w_last: f64,
    psi: f64,
    tol: f64,
    as_opts: &ActiveSetOptions,
    linear_constraints: bool,
    start: Instant,
    max_time: f64,
    minor_cap: Option<usize>,
    stats: &mut ActiveSetStats,
) -> Result<Option<QpResult>, LinalgError> {
    let n_p = lay.n_p();
    let m = lay.m_total;
    let act_tol = as_opts.active_tol.max(1e-12);
    let m_eq = m - lay.ineq_rows.len();

    // Clean stale variable working set entries that moved well off their bound.
    for j in 0..n_p {
        match var_ws[j] {
            BoundStatus::Lower if !lay.x_lo[j].is_finite() || x[j] - lay.x_lo[j] > 1e-2 => {
                var_ws[j] = BoundStatus::Free;
            }
            BoundStatus::Upper if !lay.x_hi[j].is_finite() || lay.x_hi[j] - x[j] > 1e-2 => {
                var_ws[j] = BoundStatus::Free;
            }
            _ => {}
        }
    }

    // Ensure `n_free >= m_eq` before starting by freeing active variable bounds if needed.
    {
        let mut n_free_now = var_ws.iter().filter(|&&s| s == BoundStatus::Free).count();
        if n_free_now < m_eq {
            let mut active_vars: Vec<(f64, usize)> = (0..n_p)
                .filter_map(|j| match var_ws[j] {
                    BoundStatus::Lower => Some((e.grad[j], j)),
                    BoundStatus::Upper => Some((-e.grad[j], j)),
                    BoundStatus::Free => None,
                })
                .collect();
            active_vars.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, j) in active_vars {
                if n_free_now >= m_eq {
                    break;
                }
                var_ws[j] = BoundStatus::Free;
                n_free_now += 1;
                stats.working_set_changes += 1;
            }
        }
    }

    // Batch-activate strongly violated inequalities at the start of the major step (Hybrid / Pdas)
    // up to available degrees of freedom so the first EQP solve moves directly toward feasibility.
    if as_opts.strategy != ActiveSetStrategy::Classic && !lay.ineq_rows.is_empty() {
        let n_free_now = var_ws.iter().filter(|&&s| s == BoundStatus::Free).count();
        let mut m_act_now = m_eq
            + lay
                .ineq_rows
                .iter()
                .filter(|&&r| ineq_ws[r] != BoundStatus::Free)
                .count();
        let mut violated: Vec<(f64, usize, BoundStatus)> = Vec::new();
        for &r in &lay.ineq_rows {
            if ineq_ws[r] != BoundStatus::Free {
                continue;
            }
            if lay.c_lo[r].is_finite() && e.c_val[r] < lay.c_lo[r] - act_tol {
                violated.push((lay.c_lo[r] - e.c_val[r], r, BoundStatus::Lower));
            } else if lay.c_hi[r].is_finite() && e.c_val[r] > lay.c_hi[r] + act_tol {
                violated.push((e.c_val[r] - lay.c_hi[r], r, BoundStatus::Upper));
            }
        }
        violated.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, r, st) in violated {
            if m_act_now < n_free_now {
                ineq_ws[r] = st;
                m_act_now += 1;
                stats.working_set_changes += 1;
            } else {
                break;
            }
        }
    }

    let pure_lp = linear_constraints && lay.hess_entries.is_empty();
    let max_minor = if let Some(cap) = minor_cap {
        cap.max(1)
    } else if linear_constraints {
        as_opts.max_minor_iter.max(2 * (n_p + m).max(20)).min(500)
    } else {
        as_opts.max_minor_iter.max(1)
    };

    let mut p = vec![0.0; n_p];
    // Keep track of linearized constraint values `c_lin = c(x) + J p`.
    let mut c_lin = e.c_val.clone();
    // Shared Hessian regularization across minor iterations of this major QP.
    // On pure LPs (H == 0 identically) with free degrees of freedom, start directly at 1e-6
    // rather than wasting a full sparse LDLt factorization on dw = 0 every major iteration.
    let n_free_init = var_ws.iter().filter(|&&s| s == BoundStatus::Free).count();
    let mut dw_qp = if pure_lp && n_free_init > m_eq {
        1e-6
    } else {
        0.0
    };

    // Moré–Toraldo (1991) projected-gradient (Cauchy / Barzilai–Borwein) active-set
    // pre-identification for bound-constrained QPs (`m == 0`): identifies hundreds of active
    // box bounds in O(nnz(H)) per step with ZERO matrix factorizations before the EQP phase.
    if m == 0 && n_p > 10 && as_opts.strategy != ActiveSetStrategy::Classic {
        let mut pg_p = vec![0.0; n_p];
        let mut pg_g = e.grad.clone();
        let mut prev_face: Vec<BoundStatus> = vec![BoundStatus::Free; n_p];
        let mut stable = 0usize;
        for pg_it in 0..12 {
            // Projected negative gradient direction.
            let mut d = vec![0.0; n_p];
            let mut d_norm2 = 0.0f64;
            let mut d_inf = 0.0f64;
            for j in 0..n_p {
                let lo_gap = if lay.x_lo[j].is_finite() {
                    (x[j] + pg_p[j]) - lay.x_lo[j]
                } else {
                    f64::INFINITY
                };
                let hi_gap = if lay.x_hi[j].is_finite() {
                    lay.x_hi[j] - (x[j] + pg_p[j])
                } else {
                    f64::INFINITY
                };
                let gj = pg_g[j];
                if (lo_gap <= act_tol && gj > 0.0) || (hi_gap <= act_tol && gj < 0.0) {
                    d[j] = 0.0;
                } else {
                    d[j] = -gj;
                    d_norm2 += gj * gj;
                    d_inf = d_inf.max(gj.abs());
                }
            }
            if d_inf <= tol * 1e-2 || d_norm2 == 0.0 {
                break;
            }
            let hd = hess_state.h_mul(lay, lbfgs_lr, &d);
            let d_hd: f64 = d.iter().zip(&hd).map(|(a, b)| a * b).sum();
            let mut step_len = if d_hd > 1e-14 * d_norm2 {
                d_norm2 / d_hd
            } else {
                // Non-positive curvature or LP: jump across a representative bound distance.
                let mut med = 0.0f64;
                for j in 0..n_p {
                    if d[j] < -1e-15 && lay.x_lo[j].is_finite() {
                        med = med.max(((x[j] + pg_p[j]) - lay.x_lo[j]).max(0.0) / (-d[j]));
                    } else if d[j] > 1e-15 && lay.x_hi[j].is_finite() {
                        med = med.max((lay.x_hi[j] - (x[j] + pg_p[j])).max(0.0) / d[j]);
                    }
                }
                if med > 0.0 && med.is_finite() {
                    med.min(1.0 / d_inf.max(1e-6))
                } else {
                    1.0 / d_inf.max(1.0)
                }
            };
            let q_cur: f64 = e
                .grad
                .iter()
                .zip(&pg_p)
                .zip(&pg_g)
                .map(|((&g0, &pj), &gj)| 0.5 * (g0 + gj) * pj)
                .sum();
            let mut accepted_pg = false;
            for _ in 0..4 {
                let mut p_try = vec![0.0; n_p];
                for j in 0..n_p {
                    let mut v = x[j] + pg_p[j] + step_len * d[j];
                    if lay.x_lo[j].is_finite() && v < lay.x_lo[j] {
                        v = lay.x_lo[j];
                    }
                    if lay.x_hi[j].is_finite() && v > lay.x_hi[j] {
                        v = lay.x_hi[j];
                    }
                    p_try[j] = v - x[j];
                }
                let hp_try = hess_state.h_mul(lay, lbfgs_lr, &p_try);
                let g_try: Vec<f64> = e.grad.iter().zip(&hp_try).map(|(&g0, &h)| g0 + h).collect();
                let q_try: f64 = e
                    .grad
                    .iter()
                    .zip(&p_try)
                    .zip(&g_try)
                    .map(|((&g0, &pj), &gj)| 0.5 * (g0 + gj) * pj)
                    .sum();
                if q_try.is_finite() && q_try < q_cur {
                    pg_p = p_try;
                    pg_g = g_try;
                    accepted_pg = true;
                    break;
                }
                step_len *= 0.25;
            }
            if !accepted_pg {
                break;
            }
            let mut cur_face = vec![BoundStatus::Free; n_p];
            for j in 0..n_p {
                if lay.x_lo[j].is_finite()
                    && (x[j] + pg_p[j]) - lay.x_lo[j] <= act_tol
                    && pg_g[j] > 0.0
                {
                    cur_face[j] = BoundStatus::Lower;
                } else if lay.x_hi[j].is_finite()
                    && lay.x_hi[j] - (x[j] + pg_p[j]) <= act_tol
                    && pg_g[j] < 0.0
                {
                    cur_face[j] = BoundStatus::Upper;
                }
            }
            if pg_it > 0 && cur_face == prev_face {
                stable += 1;
                if stable >= 2 {
                    break;
                }
            } else {
                stable = 0;
                prev_face = cur_face;
            }
        }
        p = pg_p;
        for j in 0..n_p {
            let new_st = if lay.x_lo[j].is_finite()
                && (x[j] + p[j]) - lay.x_lo[j] <= act_tol
                && pg_g[j] > 0.0
            {
                BoundStatus::Lower
            } else if lay.x_hi[j].is_finite()
                && lay.x_hi[j] - (x[j] + p[j]) <= act_tol
                && pg_g[j] < 0.0
            {
                BoundStatus::Upper
            } else {
                BoundStatus::Free
            };
            if var_ws[j] != new_st {
                var_ws[j] = new_st;
                stats.working_set_changes += 1;
            }
        }
    }
    let mut lambda_qp = vec![0.0; m];
    let mut vl_qp = vec![0.0; n_p];
    let mut vu_qp = vec![0.0; n_p];
    let mut visited: HashSet<u64> = HashSet::new();
    let mut cycle_count = 0usize;
    let mut single_pivot_mode = false;
    let mut last_added: Option<ConstraintRef> = None;
    let mut qp_converged = false;
    let mut infeasible_qp = false;
    let grad_scale = inf_norm(&e.grad).max(1.0);

    for minor in 0..max_minor {
        if minor > 0 && minor % 16 == 0 && start.elapsed().as_secs_f64() > max_time {
            break;
        }
        stats.minor_iterations += 1;
        let h_cur = ws_hash(var_ws, ineq_ws);
        let cycling = !visited.insert(h_cur);
        if cycling {
            single_pivot_mode = true;
            cycle_count += 1;
            if cycle_count >= 6 {
                // Anti-cycling bailout: keep the best step `p` found so far.
                break;
            }
        }

        cache.prepare(lay, var_ws, ineq_ws)?;
        let n_f = cache.free_vars.len();
        let m_a = cache.act_rows.len();

        // Fixed variable adjustments `dp_fixed[j] = b_j - (x_j + p_j)` for active variables.
        let mut dp_fixed = vec![0.0; n_p];
        let mut has_fixed_move = false;
        for j in 0..n_p {
            match var_ws[j] {
                BoundStatus::Lower => {
                    let d = (lay.x_lo[j] - x[j]) - p[j];
                    if d != 0.0 {
                        dp_fixed[j] = d;
                        has_fixed_move = true;
                    }
                }
                BoundStatus::Upper => {
                    let d = (lay.x_hi[j] - x[j]) - p[j];
                    if d != 0.0 {
                        dp_fixed[j] = d;
                        has_fixed_move = true;
                    }
                }
                BoundStatus::Free => {}
            }
        }

        // Compute `g_qp = grad + (H + dw_qp I) p` and `H dp_fixed`, `J dp_fixed`.
        let hp = hess_state.h_mul(lay, lbfgs_lr, &p);
        let h_df = if has_fixed_move {
            hess_state.h_mul(lay, lbfgs_lr, &dp_fixed)
        } else {
            vec![0.0; n_p]
        };
        let j_df = if has_fixed_move {
            lay.j_mul(&e.jv, &dp_fixed)
        } else {
            vec![0.0; m]
        };

        let mut rhs = vec![0.0; n_f + m_a];
        for (fi, &j) in cache.free_vars.iter().enumerate() {
            let g_j = e.grad[j] + hp[j] + dw_qp * p[j] + h_df[j] + dw_qp * dp_fixed[j];
            rhs[fi] = -g_j;
        }
        for (ai, &r) in cache.act_rows.iter().enumerate() {
            let target = if lay.slack_of_row[r].is_some() {
                match ineq_ws[r] {
                    BoundStatus::Lower => lay.c_lo[r],
                    BoundStatus::Upper => lay.c_hi[r],
                    BoundStatus::Free => unreachable!(),
                }
            } else {
                0.0
            };
            rhs[n_f + ai] = -(c_lin[r] - target + j_df[r]);
        }

        let Some((sol, dw_used, dc_used)) = factor_and_solve_reduced(
            cache,
            hess_state,
            lbfgs_lr,
            &e.jv,
            &rhs,
            dw_qp,
            delta_w_last,
            pure_lp,
            stats,
        )?
        else {
            return Ok(None);
        };

        // If inertia correction had to raise dw above dw_qp while p != 0, re-solve once with
        // consistent `g_qp = grad + (H + dw_used I) p` so the QP model stays exact!
        let sol = if dw_used > dw_qp && p.iter().any(|&v| v != 0.0) {
            dw_qp = dw_used;
            for (fi, &j) in cache.free_vars.iter().enumerate() {
                let g_j = e.grad[j] + hp[j] + dw_qp * p[j] + h_df[j] + dw_qp * dp_fixed[j];
                rhs[fi] = -g_j;
            }
            let mut s2 = rhs.clone();
            if let Some(kkt) = cache.kkt.as_ref() {
                if kkt.solve(&mut s2).is_ok() {
                    s2
                } else {
                    sol
                }
            } else {
                sol
            }
        } else {
            dw_qp = dw_used;
            sol
        };
        let dc_last = dc_used;

        // Assemble full step `dp` and active constraint multipliers `lambda_cand`.
        let mut dp = dp_fixed;
        for (fi, &j) in cache.free_vars.iter().enumerate() {
            dp[j] = sol[fi];
        }
        lambda_qp.fill(0.0);
        for (ai, &r) in cache.act_rows.iter().enumerate() {
            lambda_qp[r] = sol[n_f + ai];
        }

        // If the working set is overdetermined or singular (`dc_used > 0`), check if any active
        // inequality OR active variable bound has a negative (or redundant) multiplier and drop it!
        if dc_used > 0.0 && !cycling {
            let mut drop_cand: Option<(f64, ConstraintRef)> = None;
            if m_a > m_eq {
                for &r in &lay.ineq_rows {
                    let mult = match ineq_ws[r] {
                        BoundStatus::Lower => -lambda_qp[r],
                        BoundStatus::Upper => lambda_qp[r],
                        BoundStatus::Free => continue,
                    };
                    if (mult < -1e-10 || (m_a > n_f && mult <= 1e-10))
                        && drop_cand.map_or(true, |(best, _)| mult < best)
                    {
                        drop_cand = Some((mult, ConstraintRef::Ineq(r, ineq_ws[r])));
                    }
                }
            }
            if drop_cand.is_none() && n_f < n_p {
                let jt_l_tmp = lay.jt_mul(&e.jv, &lambda_qp);
                for j in 0..n_p {
                    let mult = match var_ws[j] {
                        BoundStatus::Lower => e.grad[j] + hp[j] + dw_qp * p[j] + jt_l_tmp[j],
                        BoundStatus::Upper => -(e.grad[j] + hp[j] + dw_qp * p[j] + jt_l_tmp[j]),
                        BoundStatus::Free => continue,
                    };
                    if (mult < -1e-10 || (m_a > n_f && mult <= 1e-8))
                        && drop_cand.map_or(true, |(best, _)| mult < best)
                    {
                        drop_cand = Some((mult, ConstraintRef::Var(j, var_ws[j])));
                    }
                }
            }
            if let Some((_, cref)) = drop_cand {
                match cref {
                    ConstraintRef::Var(j, _) => var_ws[j] = BoundStatus::Free,
                    ConstraintRef::Ineq(r, _) => ineq_ws[r] = BoundStatus::Free,
                }
                stats.working_set_changes += 1;
                last_added = None;
                continue;
            }
        }

        // ---- Primal ratio test (blocking constraints) ----
        let j_dp = lay.j_mul(&e.jv, &dp);
        let mut alpha_qp = 1.0f64;
        let mut blocker: Option<ConstraintRef> = None;

        // 1. Free variable bounds
        for &j in &cache.free_vars {
            let d = dp[j];
            if d < -1e-15 && lay.x_lo[j].is_finite() {
                let s = (x[j] + p[j]) - lay.x_lo[j];
                if s >= -1e-12 {
                    let a = (s.max(0.0)) / (-d);
                    if a < alpha_qp - 1e-15
                        || (a < 1.0 && (a - alpha_qp).abs() <= 1e-15 && blocker.is_none())
                    {
                        alpha_qp = a;
                        blocker = Some(ConstraintRef::Var(j, BoundStatus::Lower));
                    }
                } else {
                    alpha_qp = 0.0;
                    blocker = Some(ConstraintRef::Var(j, BoundStatus::Lower));
                }
            } else if d > 1e-15 && lay.x_hi[j].is_finite() {
                let s = lay.x_hi[j] - (x[j] + p[j]);
                if s >= -1e-12 {
                    let a = (s.max(0.0)) / d;
                    if a < alpha_qp - 1e-15
                        || (a < 1.0 && (a - alpha_qp).abs() <= 1e-15 && blocker.is_none())
                    {
                        alpha_qp = a;
                        blocker = Some(ConstraintRef::Var(j, BoundStatus::Upper));
                    }
                } else {
                    alpha_qp = 0.0;
                    blocker = Some(ConstraintRef::Var(j, BoundStatus::Upper));
                }
            }
        }

        // 2. Inactive inequality constraints
        for &r in &lay.ineq_rows {
            if ineq_ws[r] != BoundStatus::Free {
                continue;
            }
            let d = j_dp[r];
            if d < -1e-15 && lay.c_lo[r].is_finite() {
                let s = c_lin[r] - lay.c_lo[r];
                if s >= -1e-12 {
                    let a = (s.max(0.0)) / (-d);
                    if a < alpha_qp - 1e-15 {
                        alpha_qp = a;
                        blocker = Some(ConstraintRef::Ineq(r, BoundStatus::Lower));
                    }
                } else if m_a < n_f {
                    alpha_qp = 0.0;
                    blocker = Some(ConstraintRef::Ineq(r, BoundStatus::Lower));
                }
            } else if d > 1e-15 && lay.c_hi[r].is_finite() {
                let s = lay.c_hi[r] - c_lin[r];
                if s >= -1e-12 {
                    let a = (s.max(0.0)) / d;
                    if a < alpha_qp - 1e-15 {
                        alpha_qp = a;
                        blocker = Some(ConstraintRef::Ineq(r, BoundStatus::Upper));
                    }
                } else if m_a < n_f {
                    alpha_qp = 0.0;
                    blocker = Some(ConstraintRef::Ineq(r, BoundStatus::Upper));
                }
            }
        }

        // Advance `p` and `c_lin`.
        for j in 0..n_p {
            p[j] += alpha_qp * dp[j];
        }
        // Snap active variables cleanly to their exact bounds to prevent drift.
        for j in 0..n_p {
            match var_ws[j] {
                BoundStatus::Lower => p[j] = lay.x_lo[j] - x[j],
                BoundStatus::Upper => p[j] = lay.x_hi[j] - x[j],
                BoundStatus::Free => {}
            }
        }
        for r in 0..m {
            c_lin[r] += alpha_qp * j_dp[r];
        }

        // If blocked, add blocking constraint(s) to working set and continue minor loop.
        if let Some(blk) = blocker {
            if alpha_qp < 1.0 {
                match blk {
                    ConstraintRef::Var(j, st) => {
                        var_ws[j] = st;
                        p[j] = match st {
                            BoundStatus::Lower => lay.x_lo[j] - x[j],
                            BoundStatus::Upper => lay.x_hi[j] - x[j],
                            BoundStatus::Free => p[j],
                        };
                        stats.working_set_changes += 1;
                        // Batch-add tied blocking variable bounds (orthogonal coordinates) when
                        // not in single-pivot anti-cycling mode and the active Jacobian is full-rank.
                        // Speculative non-tied bound jumping is avoided here because jumping onto
                        // non-blocking bounds in equality-constrained LPs can over-constrain rows.
                        if !single_pivot_mode
                            && dc_last == 0.0
                            && as_opts.strategy != ActiveSetStrategy::Classic
                        {
                            let mut budget = (n_f.saturating_sub(m_a + 1) / 2).min(64);
                            let tie_tol = 1e-12 * alpha_qp.max(1.0);
                            if budget > 0 {
                                let mut tied: Vec<(f64, usize, BoundStatus)> = Vec::new();
                                for &j2 in &cache.free_vars {
                                    if j2 == j {
                                        continue;
                                    }
                                    let d = dp[j2];
                                    if d < -1e-15 && lay.x_lo[j2].is_finite() {
                                        let s = (x[j2] + p[j2]) - lay.x_lo[j2];
                                        if s <= tie_tol {
                                            tied.push((d.abs(), j2, BoundStatus::Lower));
                                        }
                                    } else if d > 1e-15 && lay.x_hi[j2].is_finite() {
                                        let s = lay.x_hi[j2] - (x[j2] + p[j2]);
                                        if s <= tie_tol {
                                            tied.push((d.abs(), j2, BoundStatus::Upper));
                                        }
                                    }
                                }
                                tied.sort_by(|a, b| b.0.total_cmp(&a.0));
                                for (_, j2, st2) in tied {
                                    if budget == 0 {
                                        break;
                                    }
                                    var_ws[j2] = st2;
                                    p[j2] = match st2 {
                                        BoundStatus::Lower => lay.x_lo[j2] - x[j2],
                                        BoundStatus::Upper => lay.x_hi[j2] - x[j2],
                                        BoundStatus::Free => p[j2],
                                    };
                                    stats.working_set_changes += 1;
                                    budget -= 1;
                                }
                            }
                        }
                    }
                    ConstraintRef::Ineq(r, st) => {
                        ineq_ws[r] = st;
                        stats.working_set_changes += 1;
                    }
                }
                last_added = Some(blk);
                continue;
            }
        }

        // Full EQP step taken (alpha_qp == 1): check if any inactive inequality is still violated
        // at the new `p` (possible if it was already violated at p=0 and moving toward feasibility
        // wasn't enough to clear it).
        let mut worst_viol: Option<(f64, usize, BoundStatus)> = None;
        for &r in &lay.ineq_rows {
            if ineq_ws[r] != BoundStatus::Free {
                continue;
            }
            if lay.c_lo[r].is_finite() && c_lin[r] < lay.c_lo[r] - act_tol {
                let v = lay.c_lo[r] - c_lin[r];
                if worst_viol.map_or(true, |(bv, _, _)| v > bv) {
                    worst_viol = Some((v, r, BoundStatus::Lower));
                }
            } else if lay.c_hi[r].is_finite() && c_lin[r] > lay.c_hi[r] + act_tol {
                let v = c_lin[r] - lay.c_hi[r];
                if worst_viol.map_or(true, |(bv, _, _)| v > bv) {
                    worst_viol = Some((v, r, BoundStatus::Upper));
                }
            }
        }
        if let Some((v, r, st)) = worst_viol {
            if !cycling {
                if m_a < n_f {
                    ineq_ws[r] = st;
                    stats.working_set_changes += 1;
                    last_added = Some(ConstraintRef::Ineq(r, st));
                    continue;
                } else if n_f < n_p {
                    // No free DOF left for a violated inequality: free the active variable bound
                    // with the smallest/most negative multiplier so we can satisfy the inequality!
                    let hp_tmp = hess_state.h_mul(lay, lbfgs_lr, &p);
                    let jt_tmp = lay.jt_mul(&e.jv, &lambda_qp);
                    let mut best_var: Option<(f64, usize)> = None;
                    for j in 0..n_p {
                        let mult = match var_ws[j] {
                            BoundStatus::Lower => e.grad[j] + hp_tmp[j] + dw_qp * p[j] + jt_tmp[j],
                            BoundStatus::Upper => {
                                -(e.grad[j] + hp_tmp[j] + dw_qp * p[j] + jt_tmp[j])
                            }
                            BoundStatus::Free => continue,
                        };
                        if best_var.map_or(true, |(bm, _)| mult < bm) {
                            best_var = Some((mult, j));
                        }
                    }
                    if let Some((_, j_free)) = best_var {
                        var_ws[j_free] = BoundStatus::Free;
                        ineq_ws[r] = st;
                        stats.working_set_changes += 2;
                        last_added = Some(ConstraintRef::Ineq(r, st));
                        continue;
                    }
                }
            }
            if v > 1e-4 {
                infeasible_qp = true;
            }
        }

        // ---- Dual feasibility check: recover exact active bound multipliers ----
        let hp_new = hess_state.h_mul(lay, lbfgs_lr, &p);
        let jt_l = lay.jt_mul(&e.jv, &lambda_qp);
        vl_qp.fill(0.0);
        vu_qp.fill(0.0);
        for j in 0..n_p {
            let g_tot = e.grad[j] + hp_new[j] + dw_qp * p[j] + jt_l[j];
            match var_ws[j] {
                BoundStatus::Lower => vl_qp[j] = g_tot,
                BoundStatus::Upper => vu_qp[j] = -g_tot,
                BoundStatus::Free => {}
            }
        }

        let drop_thr = match as_opts.strategy {
            ActiveSetStrategy::Pdas => {
                let psi_hyst = (as_opts.drop_tol * psi).min(1e-2);
                -((tol * 0.1).max(psi_hyst * 0.1) * grad_scale).max(1e-10)
            }
            ActiveSetStrategy::Classic | ActiveSetStrategy::Hybrid => {
                -(tol * 0.05).min(1e-8) * grad_scale
            }
        };

        let mut neg_mults: Vec<(f64, ConstraintRef)> = Vec::new();
        for j in 0..n_p {
            match var_ws[j] {
                BoundStatus::Lower if vl_qp[j] < drop_thr => {
                    neg_mults.push((vl_qp[j], ConstraintRef::Var(j, BoundStatus::Lower)));
                }
                BoundStatus::Upper if vu_qp[j] < drop_thr => {
                    neg_mults.push((vu_qp[j], ConstraintRef::Var(j, BoundStatus::Upper)));
                }
                _ => {}
            }
        }
        for &r in &lay.ineq_rows {
            match ineq_ws[r] {
                BoundStatus::Lower if -lambda_qp[r] < drop_thr => {
                    neg_mults.push((-lambda_qp[r], ConstraintRef::Ineq(r, BoundStatus::Lower)));
                }
                BoundStatus::Upper if lambda_qp[r] < drop_thr => {
                    neg_mults.push((lambda_qp[r], ConstraintRef::Ineq(r, BoundStatus::Upper)));
                }
                _ => {}
            }
        }

        if neg_mults.is_empty() {
            let mut lin_viol = 0.0f64;
            for r in 0..m {
                if lay.slack_of_row[r].is_some() {
                    if lay.c_lo[r].is_finite() {
                        lin_viol = lin_viol.max(lay.c_lo[r] - c_lin[r]);
                    }
                    if lay.c_hi[r].is_finite() {
                        lin_viol = lin_viol.max(c_lin[r] - lay.c_hi[r]);
                    }
                } else {
                    lin_viol = lin_viol.max(c_lin[r].abs());
                }
            }
            if dc_last > 0.0 && lin_viol > 1e-4 {
                infeasible_qp = true;
            }
            qp_converged = true;
            break;
        }

        // Choose which negative-multiplier constraint(s) to drop.
        if single_pivot_mode {
            // Bland's rule: drop the lowest-index negative multiplier to break cycles.
            let pick = neg_mults[0].1;
            match pick {
                ConstraintRef::Var(j, _) => var_ws[j] = BoundStatus::Free,
                ConstraintRef::Ineq(r, _) => ineq_ws[r] = BoundStatus::Free,
            }
            stats.working_set_changes += 1;
            last_added = None;
        } else if (as_opts.strategy == ActiveSetStrategy::Pdas
            || (as_opts.strategy == ActiveSetStrategy::Hybrid
                && n_p + m > 50
                && neg_mults.len() > 4))
            && minor < 30
        {
            neg_mults.sort_by(|a, b| a.0.total_cmp(&b.0));
            let batch = neg_mults
                .len()
                .div_ceil(2)
                .clamp(1, 64)
                .min(neg_mults.len());
            for &(_, cref) in &neg_mults[..batch] {
                if Some(cref) == last_added && batch > 1 {
                    continue;
                }
                match cref {
                    ConstraintRef::Var(j, _) => var_ws[j] = BoundStatus::Free,
                    ConstraintRef::Ineq(r, _) => ineq_ws[r] = BoundStatus::Free,
                }
                stats.working_set_changes += 1;
            }
            last_added = None;
        } else {
            neg_mults.sort_by(|a, b| a.0.total_cmp(&b.0));
            let pick = neg_mults
                .iter()
                .find(|&&(_, c)| Some(c) != last_added)
                .map(|&(_, c)| c)
                .unwrap_or(neg_mults[0].1);
            match pick {
                ConstraintRef::Var(j, _) => var_ws[j] = BoundStatus::Free,
                ConstraintRef::Ineq(r, _) => ineq_ws[r] = BoundStatus::Free,
            }
            stats.working_set_changes += 1;
            last_added = None;
        }
    }

    for j in 0..n_p {
        vl_qp[j] = vl_qp[j].max(0.0);
        vu_qp[j] = vu_qp[j].max(0.0);
    }
    for &r in &lay.ineq_rows {
        match ineq_ws[r] {
            BoundStatus::Lower => lambda_qp[r] = lambda_qp[r].min(0.0),
            BoundStatus::Upper => lambda_qp[r] = lambda_qp[r].max(0.0),
            BoundStatus::Free => lambda_qp[r] = 0.0,
        }
    }

    Ok(Some(QpResult {
        p,
        lambda_qp,
        vl_qp,
        vu_qp,
        dw: dw_qp,
        qp_converged,
        infeasible_qp,
    }))
}

#[derive(Clone, Debug, PartialEq)]
enum ExitAS {
    Converged,
    Acceptable,
    MaxIterations,
    TimeLimit,
    LineSearchFailed,
    RegularizationFailed,
    Diverged,
    LinearSolverFailed(String),
    Returned,
    LocallyInfeasible,
    RestorationFailed,
}

struct HookAS<'f> {
    theta_r: f64,
    filter: &'f Filter,
}

struct CtxAS {
    start: Instant,
    iter: usize,
    log: Vec<IterationRecord>,
    restorations: usize,
    stats: ActiveSetStats,
    halley_stats: HigherOrderStats,
}

struct AcceptedHoAS {
    xt: Vec<f64>,
    ftype: bool,
    et: EvalAS,
    alpha: f64,
    lambda_new: Vec<f64>,
    vl_new: Vec<f64>,
    vu_new: Vec<f64>,
    hit_bound: Option<(usize, BoundStatus)>,
}

/// Reduced-space third-order Chebyshev / Rational Halley / fourth-order Halley–Shamanskii SQP
/// step on the active manifold `(\mathcal{F}, \mathcal{A})`, reusing the already-factored
/// reduced active-set KKT matrix `cache.kkt` (zero extra factorizations).
#[allow(clippy::too_many_arguments)]
fn try_higher_order_sqp(
    nlp: &mut dyn Nlp,
    lay: &ProblemLayout,
    cache: &ReducedKktCache,
    x: &[f64],
    e: &EvalAS,
    lambda: &[f64],
    qp: &QpResult,
    var_ws: &[BoundStatus],
    ineq_ws: &[BoundStatus],
    rf: Ref,
    filter: &Filter,
    opts: &SolveOptions,
    ho_gate: &mut GateState,
    ctx: &mut CtxAS,
) -> Option<AcceptedHoAS> {
    let kkt = cache.kkt.as_ref()?;
    let n_p = lay.n_p();
    let m = lay.m_total;
    let n_f = cache.free_vars.len();
    let m_a = cache.act_rows.len();
    let dim = n_f + m_a;
    if dim == 0 || n_f == 0 {
        return None;
    }

    ctx.halley_stats.attempted += 1;

    // Build full z-space step `(p, J p)` and multiplier step `Δλ = λ_qp − λ`.
    let z_cur = lay.build_z(x, Some(&e.c_val));
    let j_p = lay.j_mul(&e.jv, &qp.p);
    let dz_n = lay.build_z(&qp.p, Some(&j_p));
    let dl_n: Vec<f64> = qp
        .lambda_qp
        .iter()
        .zip(lambda)
        .map(|(a, b)| a - b)
        .collect();

    let mut c_dd = vec![0.0; m];
    let mut tvvp = vec![0.0; lay.n_total];
    let ok = matches!(
        nlp.third_order_directional(&z_cur, 1.0, lambda, &dz_n, &dl_n, &mut c_dd, &mut tvvp),
        Some(Ok(()))
    );
    if !ok || c_dd.iter().any(|v| !v.is_finite()) || tvvp.iter().any(|v| !v.is_finite()) {
        ho_gate.record_rejected();
        return None;
    }

    // Reduced Chebyshev corrector RHS on `(free_vars, act_rows)`.
    let mut corr = vec![0.0; dim];
    for (fi, &j) in cache.free_vars.iter().enumerate() {
        corr[fi] = -0.5 * tvvp[lay.primal_vars[j]];
    }
    for (ai, &r) in cache.act_rows.iter().enumerate() {
        corr[n_f + ai] = -0.5 * c_dd[r];
    }
    if corr.iter().any(|v| !v.is_finite()) {
        ho_gate.record_rejected();
        return None;
    }
    match kkt.solve(&mut corr) {
        Ok(ratio) if ratio < RESIDUAL_RATIO_SINGULAR => {}
        _ => {
            ho_gate.record_rejected();
            return None;
        }
    }
    if corr.iter().any(|v| !v.is_finite()) {
        ho_gate.record_rejected();
        return None;
    }

    // Rational Halley scalar damping β = 1 / (1 − ρ) on free variables (β = 1 for Chebyshev).
    let mut p_dot_c = 0.0f64;
    let mut p_dot_p = 0.0f64;
    let mut c_dot_c = 0.0f64;
    for (fi, &j) in cache.free_vars.iter().enumerate() {
        let sc = 1.0 + x[j].abs();
        let w = 1.0 / (sc * sc);
        p_dot_c += w * qp.p[j] * corr[fi];
        p_dot_p += w * qp.p[j] * qp.p[j];
        c_dot_c += w * corr[fi] * corr[fi];
    }
    if p_dot_p <= 1e-30 {
        ho_gate.record_rejected();
        return None;
    }
    let beta = match opts.step_method {
        StepMethod::Chebyshev => 1.0,
        StepMethod::Halley | StepMethod::HalleyShamanskii | StepMethod::FullHalley => {
            let rho = (p_dot_c / p_dot_p).clamp(-10.0, 0.5);
            1.0 / (1.0 - rho)
        }
        StepMethod::Newton => return None,
    };
    let corr_ratio = beta.abs() * (c_dot_c / p_dot_p).sqrt();
    if !corr_ratio.is_finite() || corr_ratio > GateState::max_ratio(opts.higher_order_gate) {
        ho_gate.record_rejected();
        return None;
    }

    let mut p_h = qp.p.clone();
    for (fi, &j) in cache.free_vars.iter().enumerate() {
        p_h[j] += beta * corr[fi];
    }
    let mut lam_h = qp.lambda_qp.clone();
    for (ai, &r) in cache.act_rows.iter().enumerate() {
        lam_h[r] += beta * corr[n_f + ai];
    }
    for &r in &lay.ineq_rows {
        match ineq_ws[r] {
            BoundStatus::Lower => lam_h[r] = lam_h[r].min(0.0),
            BoundStatus::Upper => lam_h[r] = lam_h[r].max(0.0),
            BoundStatus::Free => lam_h[r] = 0.0,
        }
    }

    // Clip to free variable bounds (exact hit allowed; record blocking bound for active-set hint).
    let mut a_h = 1.0f64;
    let mut hit_bound: Option<(usize, BoundStatus)> = None;
    for &j in &cache.free_vars {
        let d = p_h[j];
        if d < -1e-15 && lay.x_lo[j].is_finite() {
            let a = ((x[j] - lay.x_lo[j]).max(0.0)) / (-d);
            if a < a_h {
                a_h = a;
                hit_bound = Some((j, BoundStatus::Lower));
            }
        } else if d > 1e-15 && lay.x_hi[j].is_finite() {
            let a = ((lay.x_hi[j] - x[j]).max(0.0)) / d;
            if a < a_h {
                a_h = a;
                hit_bound = Some((j, BoundStatus::Upper));
            }
        }
    }
    if !a_h.is_finite() || a_h < 0.5 {
        ho_gate.record_rejected();
        return None;
    }

    let mut x_h: Vec<f64> = x.iter().zip(&p_h).map(|(a, b)| a + a_h * b).collect();
    for j in 0..n_p {
        match var_ws[j] {
            BoundStatus::Lower => x_h[j] = lay.x_lo[j],
            BoundStatus::Upper => x_h[j] = lay.x_hi[j],
            BoundStatus::Free => {}
        }
    }
    clamp_to_bounds(&mut x_h, &lay.x_lo, &lay.x_hi);
    let Some((f_h, c_h)) = trial_as(nlp, lay, &x_h) else {
        ho_gate.record_rejected();
        return None;
    };
    let th_h = violation_l1(lay, &x_h, &c_h);
    let Some(ftype_h) = rf.accept(a_h, th_h, f_h, filter) else {
        ho_gate.record_rejected();
        return None;
    };
    let Ok(ev_h) = eval_as(nlp, lay, &x_h) else {
        ho_gate.record_rejected();
        return None;
    };

    // Optional 1-backsolve Shamanskii refinement reusing `cache.kkt` (fourth-order locally).
    let (mut xt_best, mut ftype_best, mut et_best, mut lam_best, mut alpha_best) =
        (x_h, ftype_h, ev_h, lam_h, a_h);
    if opts.step_method == StepMethod::HalleyShamanskii && a_h >= 0.5 && hit_bound.is_none() {
        let jt_lh = lay.jt_mul(&et_best.jv, &lam_best);
        let mut rhs_s = vec![0.0; dim];
        for (fi, &j) in cache.free_vars.iter().enumerate() {
            rhs_s[fi] = -(et_best.grad[j] + jt_lh[j]);
        }
        for (ai, &r) in cache.act_rows.iter().enumerate() {
            let target = if lay.slack_of_row[r].is_some() {
                match ineq_ws[r] {
                    BoundStatus::Lower => lay.c_lo[r],
                    BoundStatus::Upper => lay.c_hi[r],
                    BoundStatus::Free => 0.0,
                }
            } else {
                0.0
            };
            rhs_s[n_f + ai] = -(et_best.c_val[r] - target);
        }
        if rhs_s.iter().all(|v| v.is_finite())
            && matches!(kkt.solve(&mut rhs_s), Ok(r) if r < RESIDUAL_RATIO_SINGULAR)
            && rhs_s.iter().all(|v| v.is_finite())
        {
            let mut s_norm2 = 0.0f64;
            let mut h_norm2 = 0.0f64;
            for (fi, &j) in cache.free_vars.iter().enumerate() {
                let sc = 1.0 + xt_best[j].abs();
                let w = 1.0 / (sc * sc);
                s_norm2 += w * rhs_s[fi] * rhs_s[fi];
                let hd = a_h * p_h[j];
                h_norm2 += w * hd * hd;
            }
            if s_norm2 <= h_norm2.max(1e-30) {
                let mut a_s = 1.0f64;
                for (fi, &j) in cache.free_vars.iter().enumerate() {
                    let d = rhs_s[fi];
                    if d < -1e-15 && lay.x_lo[j].is_finite() {
                        a_s = a_s.min(((xt_best[j] - lay.x_lo[j]).max(0.0)) / (-d));
                    } else if d > 1e-15 && lay.x_hi[j].is_finite() {
                        a_s = a_s.min(((lay.x_hi[j] - xt_best[j]).max(0.0)) / d);
                    }
                }
                if a_s.is_finite() && a_s >= 0.5 {
                    let mut x_s = xt_best.clone();
                    for (fi, &j) in cache.free_vars.iter().enumerate() {
                        x_s[j] += a_s * rhs_s[fi];
                    }
                    clamp_to_bounds(&mut x_s, &lay.x_lo, &lay.x_hi);
                    if let Some((f_s, c_s)) = trial_as(nlp, lay, &x_s) {
                        let th_s = violation_l1(lay, &x_s, &c_s);
                        if th_s <= th_h.max(opts.tol) && (th_s < th_h || f_s < f_h) {
                            if let Some(ftype_s) = rf.accept(1.0, th_s, f_s, filter) {
                                if let Ok(ev_s) = eval_as(nlp, lay, &x_s) {
                                    for (ai, &r) in cache.act_rows.iter().enumerate() {
                                        lam_best[r] += a_s * rhs_s[n_f + ai];
                                    }
                                    for &r in &lay.ineq_rows {
                                        match ineq_ws[r] {
                                            BoundStatus::Lower => {
                                                lam_best[r] = lam_best[r].min(0.0)
                                            }
                                            BoundStatus::Upper => {
                                                lam_best[r] = lam_best[r].max(0.0)
                                            }
                                            BoundStatus::Free => lam_best[r] = 0.0,
                                        }
                                    }
                                    xt_best = x_s;
                                    ftype_best = ftype_s;
                                    et_best = ev_s;
                                    alpha_best = 1.0;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Recover exact active variable bound multipliers at the accepted point from stationarity.
    let jt_new = lay.jt_mul(&et_best.jv, &lam_best);
    let mut vl_new = vec![0.0; n_p];
    let mut vu_new = vec![0.0; n_p];
    for j in 0..n_p {
        let g_tot = et_best.grad[j] + jt_new[j];
        match var_ws[j] {
            BoundStatus::Lower => vl_new[j] = g_tot.max(0.0),
            BoundStatus::Upper => vu_new[j] = (-g_tot).max(0.0),
            BoundStatus::Free => {}
        }
    }

    ctx.halley_stats.accepted += 1;
    ho_gate.record_accepted();
    Some(AcceptedHoAS {
        xt: xt_best,
        ftype: ftype_best,
        et: et_best,
        alpha: alpha_best,
        lambda_new: lam_best,
        vl_new,
        vu_new,
        hit_bound,
    })
}

#[derive(Clone)]
struct OutAS {
    x: Vec<f64>,
    c_val: Vec<f64>,
    lambda: Vec<f64>,
    vl: Vec<f64>,
    vu: Vec<f64>,
    exit: ExitAS,
    scaled_error: f64,
    inf_du: f64,
    compl: f64,
    active_count: usize,
    acceptable: Option<Box<OutAS>>,
}

impl OutAS {
    fn or_acceptable(mut self) -> OutAS {
        let failed = matches!(
            self.exit,
            ExitAS::LineSearchFailed
                | ExitAS::RegularizationFailed
                | ExitAS::Diverged
                | ExitAS::LinearSolverFailed(_)
                | ExitAS::RestorationFailed
        );
        match self.acceptable.take() {
            Some(mut a) if failed => {
                a.exit = ExitAS::Acceptable;
                *a
            }
            _ => self,
        }
    }
}

struct WatchdogAS {
    x: Vec<f64>,
    lambda: Vec<f64>,
    vl: Vec<f64>,
    vu: Vec<f64>,
    var_ws: Vec<BoundStatus>,
    ineq_ws: Vec<BoundStatus>,
    filter: Filter,
    r: Ref,
    alpha: f64,
    left: usize,
}

/// Short-budget configuration for Phase-0 active-set identification inside `Algorithm::SemiActive`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveSetProbe {
    pub max_major: usize,
    pub max_minor_per_major: usize,
    pub max_minor_total: usize,
    pub max_time: f64,
}

/// Converged result returned by [`try_active_set_probe`].
pub(crate) struct ProbeHit {
    pub x: Vec<f64>,
    pub c_val: Vec<f64>,
    pub lambda: Vec<f64>,
    pub vl: Vec<f64>,
    pub vu: Vec<f64>,
    pub scaled_error: f64,
    pub inf_du: f64,
    pub compl: f64,
    pub active_count: usize,
}

/// Result of [`try_active_set_probe`]: either immediate full convergence, or handoff counters.
pub(crate) struct ProbeOutcome {
    pub hit: Option<ProbeHit>,
    pub iterations: usize,
    pub stats: ActiveSetStats,
    pub halley_stats: HigherOrderStats,
    pub log: Vec<IterationRecord>,
}

/// Run a short-budget reduced-space active-set opening probe (no restoration, strict minor/major
/// and time caps) for `Algorithm::SemiActive` to capture active-set speed on well-posed LPs, QPs,
/// B&B nodes, and smooth NLPs whose active set settles immediately.
pub(crate) fn try_active_set_probe(
    nlp: &mut dyn Nlp,
    x0: Vec<f64>,
    opts: &SolveOptions,
    probe: ActiveSetProbe,
    start: Instant,
) -> Result<ProbeOutcome, ModelError> {
    let mut ctx = CtxAS {
        start,
        iter: 0,
        log: Vec::new(),
        restorations: 0,
        stats: ActiveSetStats::default(),
        halley_stats: HigherOrderStats::default(),
    };
    let o = run_active_set(nlp, x0, opts, &mut ctx, None, Some(probe))?;
    let hit = if o.exit == ExitAS::Converged {
        ctx.stats.active_constraints = o.active_count;
        Some(ProbeHit {
            x: o.x,
            c_val: o.c_val,
            lambda: o.lambda,
            vl: o.vl,
            vu: o.vu,
            scaled_error: o.scaled_error,
            inf_du: o.inf_du,
            compl: o.compl,
            active_count: o.active_count,
        })
    } else {
        None
    };
    Ok(ProbeOutcome {
        hit,
        iterations: ctx.iter,
        stats: ctx.stats,
        halley_stats: ctx.halley_stats,
        log: ctx.log,
    })
}

/// Core filter-SQP active-set loop on any [`Nlp`].
fn run_active_set(
    nlp: &mut dyn Nlp,
    mut x: Vec<f64>,
    opts: &SolveOptions,
    ctx: &mut CtxAS,
    hook: Option<&HookAS<'_>>,
    probe: Option<ActiveSetProbe>,
) -> Result<OutAS, ModelError> {
    let resto = hook.is_some();
    let linear_constraints = nlp.has_linear_constraints();
    let nb_bfgs = nlp.bfgs_dim();
    let (hess_struct, mut hess_state) = match opts.hessian_approximation {
        HessianApproximation::Exact => {
            let hs = nlp.hessian_structure().to_vec();
            let hv = vec![0.0; hs.len()];
            let hv_next = hv.clone();
            (hs, HessianStateAS::Exact { hv, hv_next })
        }
        HessianApproximation::Bfgs => {
            let hs = DenseBfgs::lower_triangle_structure(nb_bfgs);
            let hv = vec![0.0; hs.len()];
            (
                hs,
                HessianStateAS::DenseBfgs {
                    bfgs: DenseBfgs::new(nb_bfgs),
                    hv,
                },
            )
        }
        HessianApproximation::LimitedMemory { history } => (
            Vec::new(),
            HessianStateAS::Lbfgs {
                lbfgs: CompactLbfgs::new(nb_bfgs, history),
            },
        ),
    };

    let lay = ProblemLayout::new(nlp, &hess_struct, opts.linear_solver);
    let n_p = lay.n_p();
    let m = lay.m_total;
    clamp_to_bounds(&mut x, &lay.x_lo, &lay.x_hi);

    // If evaluation fails right on a bound (e.g., log(0) without guard), nudge slightly inside.
    let mut e = match eval_as(nlp, &lay, &x) {
        Ok(ev) => ev,
        Err(first_err) => {
            let mut nudged = false;
            for j in 0..n_p {
                let (l, u) = (lay.x_lo[j], lay.x_hi[j]);
                if (l.is_finite() && x[j] <= l) || (u.is_finite() && x[j] >= u) {
                    x[j] = match (l.is_finite(), u.is_finite()) {
                        (true, true) => 0.5 * (l + u),
                        (true, false) => l + 1e-2 * l.abs().max(1.0),
                        (false, true) => u - 1e-2 * u.abs().max(1.0),
                        (false, false) => x[j],
                    };
                    nudged = true;
                }
            }
            if nudged {
                eval_as(nlp, &lay, &x)?
            } else {
                return Err(first_err);
            }
        }
    };

    let theta0 = violation_l1(&lay, &x, &e.c_val);
    let theta_min = 1e-4 * theta0.max(1.0);
    let mut filter = Filter {
        entries: Vec::new(),
        theta_max: 1e4 * theta0.max(1.0),
    };

    let mut var_ws = vec![BoundStatus::Free; n_p];
    let mut ineq_ws = vec![BoundStatus::Free; m];
    let act_tol = opts.active_set.active_tol.max(1e-12);
    if resto {
        // Inside RestorationNlp (`w = (z, p, n)` with `n_p = n_inner + 2*m`):
        // pin the zero member of each `(p_r, n_r)` pair to Lower so the remaining free member
        // provides a full-rank unit column for every equality row `g_r - p_r + n_r = 0`.
        if n_p >= 2 * m {
            let n_in = n_p - 2 * m;
            for r in 0..m {
                let pr = x[n_in + r];
                let nr = x[n_in + m + r];
                if pr <= nr {
                    var_ws[n_in + r] = BoundStatus::Lower;
                } else {
                    var_ws[n_in + m + r] = BoundStatus::Lower;
                }
            }
        }
    } else if m == 0 || theta0 <= opts.tol {
        // Only pre-activate variable bounds when unconstrained or already constraint-feasible,
        // so all degrees of freedom stay available to achieve constraint feasibility first.
        for j in 0..n_p {
            if lay.x_lo[j].is_finite() && (x[j] - lay.x_lo[j]).abs() <= act_tol && e.grad[j] > 0.0 {
                var_ws[j] = BoundStatus::Lower;
            } else if lay.x_hi[j].is_finite()
                && (lay.x_hi[j] - x[j]).abs() <= act_tol
                && e.grad[j] < 0.0
            {
                var_ws[j] = BoundStatus::Upper;
            }
        }
    }

    let mut lambda = vec![0.0; m];
    let mut vl = vec![0.0; n_p];
    let mut vu = vec![0.0; n_p];
    let mut cache = ReducedKktCache::new(
        opts.linear_solver,
        matches!(hess_state, HessianStateAS::Lbfgs { .. }),
    );
    let mut delta_w_last = 0.0f64;
    let mut last = (0.0, 0.0, 0usize, 0.0);
    let mut last_ho = false;
    let mut ho_gate = GateState::default();
    let mut local_iter = 0usize;
    let mut acc_count = 0usize;
    let mut acc_point: Option<Box<OutAS>> = None;
    let mut shortened = 0usize;
    let mut watchdog: Option<WatchdogAS> = None;
    let mut force_ls = false;

    let nb_bounds = lay.x_lo.iter().filter(|v| v.is_finite()).count()
        + lay.x_hi.iter().filter(|v| v.is_finite()).count()
        + lay
            .ineq_rows
            .iter()
            .map(|&r| usize::from(lay.c_lo[r].is_finite()) + usize::from(lay.c_hi[r].is_finite()))
            .sum::<usize>();

    loop {
        // ---- KKT optimality error ----
        let jt_l = lay.jt_mul(&e.jv, &lambda);
        let mut inf_du = 0.0f64;
        for j in 0..n_p {
            inf_du = inf_du.max((e.grad[j] + jt_l[j] - vl[j] + vu[j]).abs());
        }
        let inf_pr = violation_inf(&lay, &x, &e.c_val);
        let mut c0 = 0.0f64;
        let mut vsum = 0.0f64;
        for j in 0..n_p {
            if lay.x_lo[j].is_finite() {
                c0 = c0.max(((x[j] - lay.x_lo[j]).max(0.0) * vl[j]).abs());
                vsum += vl[j].abs();
            }
            if lay.x_hi[j].is_finite() {
                c0 = c0.max(((lay.x_hi[j] - x[j]).max(0.0) * vu[j]).abs());
                vsum += vu[j].abs();
            }
        }
        for &r in &lay.ineq_rows {
            let lam = lambda[r];
            if lay.c_lo[r].is_finite() && lam < 0.0 {
                c0 = c0.max(((e.c_val[r] - lay.c_lo[r]).max(0.0) * (-lam)).abs());
                vsum += -lam;
            }
            if lay.c_hi[r].is_finite() && lam > 0.0 {
                c0 = c0.max(((lay.c_hi[r] - e.c_val[r]).max(0.0) * lam).abs());
                vsum += lam;
            }
        }
        let lsum: f64 = lambda.iter().map(|v| v.abs()).sum();
        let s_d = S_MAX.max((lsum + vsum) / ((m + nb_bounds).max(1) as f64)) / S_MAX;
        let s_c = S_MAX.max(vsum / (nb_bounds.max(1) as f64)) / S_MAX;
        let os = nlp.objective_scale();
        let e0 = (inf_du / os / s_d).max(inf_pr).max(c0 / os / s_c);

        if opts.log {
            ctx.log.push(IterationRecord {
                iter: ctx.iter,
                objective: e.f,
                inf_pr,
                inf_du,
                mu: 0.0,
                delta_w: last.3,
                alpha_pr: last.0,
                alpha_du: last.1,
                ls_trials: last.2,
                restoration: resto,
                higher_order: last_ho,
            });
        }

        let active_count = var_ws.iter().filter(|&&s| s != BoundStatus::Free).count()
            + lay
                .ineq_rows
                .iter()
                .filter(|&&r| ineq_ws[r] != BoundStatus::Free)
                .count();

        macro_rules! out {
            ($exit:expr) => {{
                ctx.stats.symbolic_rebuilds += cache.symbolic_rebuilds;
                OutAS {
                    x: x.clone(),
                    c_val: e.c_val.clone(),
                    lambda: lambda.clone(),
                    vl: vl.clone(),
                    vu: vu.clone(),
                    exit: $exit,
                    scaled_error: e0,
                    inf_du,
                    compl: c0,
                    active_count,
                    acceptable: acc_point.clone(),
                }
            }};
        }

        // ---- restoration exit check ----
        if let Some(h) = hook {
            if local_iter > 0 {
                let z_cur = lay.build_z(&x, Some(&e.c_val));
                if let Some(Ok((fi, gi))) = nlp.inner_point(&z_cur) {
                    let th: f64 = gi.iter().map(|v| v.abs()).sum();
                    if th <= KAPPA_RESTO * h.theta_r && h.filter.acceptable(th, fi) {
                        return Ok(out!(ExitAS::Returned));
                    }
                }
            }
        }

        if e0 <= opts.tol {
            return Ok(out!(ExitAS::Converged));
        }

        if !resto {
            let near = inf_pr <= ACCEPTABLE_CONSTR_VIOL && c0 / os <= ACCEPTABLE_COMPL;
            if near && e0 <= ACCEPTABLE_TOL.max(opts.tol) {
                acc_count += 1;
                if acc_count >= ACCEPTABLE_ITER {
                    acc_point = None;
                    return Ok(out!(ExitAS::Acceptable));
                }
            } else {
                acc_count = 0;
            }
            if near && e0 <= (ACCEPTABLE_FALLBACK_FACTOR * opts.tol).max(ACCEPTABLE_TOL) {
                acc_point = None;
                acc_point = Some(Box::new(out!(ExitAS::Acceptable)));
            }
        }

        if ctx.iter >= opts.max_iter {
            return Ok(out!(ExitAS::MaxIterations));
        }
        if let Some(pb) = probe {
            if local_iter >= pb.max_major
                || ctx.stats.minor_iterations >= pb.max_minor_total
                || ctx.start.elapsed().as_secs_f64() > pb.max_time
            {
                return Ok(out!(ExitAS::MaxIterations));
            }
        }
        if ctx.start.elapsed().as_secs_f64() > opts.max_time {
            return Ok(out!(ExitAS::TimeLimit));
        }
        if inf_norm(&x) > DIVERGE {
            return Ok(out!(ExitAS::Diverged));
        }

        // ---- watchdog check ----
        if let Some(wd) = watchdog.take() {
            let th = violation_l1(&lay, &x, &e.c_val);
            if let Some(ftype) = wd.r.accept(wd.alpha, th, e.f, &wd.filter) {
                filter = wd.filter;
                if !ftype {
                    filter.add(
                        (1.0 - GAMMA_THETA) * wd.r.theta,
                        wd.r.phi - GAMMA_PHI * wd.r.theta,
                    );
                }
                shortened = 0;
            } else if wd.left == 0 {
                x = wd.x;
                lambda = wd.lambda;
                vl = wd.vl;
                vu = wd.vu;
                var_ws = wd.var_ws;
                ineq_ws = wd.ineq_ws;
                filter = wd.filter;
                e = eval_as(nlp, &lay, &x)?;
                shortened = 0;
                force_ls = true;
                hess_state.reset();
                last = (0.0, 0.0, 0, 0.0);
                continue;
            } else {
                watchdog = Some(wd);
            }
        }

        // ---- evaluate Hessian ----
        let mut lbfgs_lr: Option<LowRankHessian> = None;
        match &mut hess_state {
            HessianStateAS::Exact { hv, hv_next } => {
                let z_cur = lay.build_z(&x, Some(&e.c_val));
                if nlp.hessian(&z_cur, 1.0, &lambda, hv_next).is_ok() {
                    std::mem::swap(hv, hv_next);
                }
            }
            HessianStateAS::DenseBfgs { bfgs, hv } => {
                bfgs.write_lower_triangle(hv);
            }
            HessianStateAS::Lbfgs { lbfgs } => {
                lbfgs_lr = lbfgs.low_rank();
            }
        }

        // ---- inner active-set QP subproblem ----
        let qp_opt = match solve_qp_subproblem(
            &lay,
            &x,
            &e,
            &hess_state,
            lbfgs_lr.as_ref(),
            &mut cache,
            &mut var_ws,
            &mut ineq_ws,
            delta_w_last,
            e0.min(1.0),
            opts.tol,
            &opts.active_set,
            linear_constraints,
            ctx.start,
            probe.map_or(opts.max_time, |pb| pb.max_time),
            probe.map(|pb| pb.max_minor_per_major),
            &mut ctx.stats,
        ) {
            Ok(res) => res,
            Err(err) => return Ok(out!(ExitAS::LinearSolverFailed(err.to_string()))),
        };

        let Some(qp) = qp_opt else {
            return Ok(out!(ExitAS::RegularizationFailed));
        };
        if probe.is_some() && (!qp.qp_converged || qp.infeasible_qp) {
            return Ok(out!(ExitAS::MaxIterations));
        }
        if qp.dw > 0.0 {
            let pure_lp_outer = linear_constraints && lay.hess_entries.is_empty();
            delta_w_last = if pure_lp_outer {
                qp.dw.min(1e-2)
            } else {
                qp.dw
            };
        }

        let p = &qp.p;
        let p_norm = inf_norm(p);
        let x_scale = 1.0 + inf_norm(&x);

        // If step is essentially zero at a feasible point with converged QP, update multipliers
        // immediately so the next KKT check sees exact optimality!
        if p_norm <= STALL_STEP * x_scale && qp.qp_converged && !qp.infeasible_qp {
            let mult_diff = lambda
                .iter()
                .zip(&qp.lambda_qp)
                .map(|(a, b)| (a - b).abs())
                .chain(vl.iter().zip(&qp.vl_qp).map(|(a, b)| (a - b).abs()))
                .chain(vu.iter().zip(&qp.vu_qp).map(|(a, b)| (a - b).abs()))
                .fold(0.0f64, f64::max);
            lambda.clone_from(&qp.lambda_qp);
            vl.clone_from(&qp.vl_qp);
            vu.clone_from(&qp.vu_qp);
            if mult_diff > opts.tol * 1e-3 && local_iter < 2 {
                // Multipliers just snapped to exact QP multipliers; re-check KKT immediately.
                local_iter += 1;
                continue;
            }
            if inf_pr <= opts.tol {
                // Check whether updated multipliers now satisfy KKT.
                let jt_l2 = lay.jt_mul(&e.jv, &lambda);
                let mut du2 = 0.0f64;
                for j in 0..n_p {
                    du2 = du2.max((e.grad[j] + jt_l2[j] - vl[j] + vu[j]).abs());
                }
                if du2 / os / s_d <= opts.tol {
                    return Ok(out!(ExitAS::Converged));
                }
                if du2 / os / s_d <= (ACCEPTABLE_FALLBACK_FACTOR * opts.tol).max(ACCEPTABLE_TOL) {
                    return Ok(out!(ExitAS::Acceptable));
                }
            }
        }

        // ---- Filter line search with SOC ----
        let theta = violation_l1(&lay, &x, &e.c_val);
        let dphi: f64 = e.grad.iter().zip(p).map(|(g, d)| g * d).sum();
        let rf = Ref {
            theta,
            phi: e.f,
            dphi,
            theta_min,
        };

        let mut alpha = 1.0f64;
        let mut trials = 0usize;
        let mut watchdog_step = false;
        let mut soc_lam: Option<Vec<f64>> = None;
        let mut ho_override = None;
        let mut ho_accepted = false;

        // If the QP subproblem itself was infeasible (inconsistent linearized constraints) and
        // didn't reduce infeasibility, skip straight to restoration when not already in resto.
        let try_ls = !qp.infeasible_qp || p_norm > STALL_STEP * x_scale;

        let ho_try = if try_ls
            && !resto
            && !linear_constraints
            && opts.step_method != StepMethod::Newton
            && qp.qp_converged
            && !qp.infeasible_qp
            && p_norm > STALL_STEP * x_scale
            && watchdog.is_none()
            && ho_gate.should_attempt(opts.higher_order_gate, local_iter, e0, qp.dw, 0.0)
        {
            try_higher_order_sqp(
                nlp,
                &lay,
                &cache,
                &x,
                &e,
                &lambda,
                &qp,
                &var_ws,
                &ineq_ws,
                rf,
                &filter,
                opts,
                &mut ho_gate,
                ctx,
            )
        } else {
            None
        };

        let accepted: Option<(Vec<f64>, bool, EvalAS)> = if let Some(ho) = ho_try {
            alpha = ho.alpha;
            ho_override = Some((ho.lambda_new, ho.vl_new, ho.vu_new, ho.hit_bound));
            ho_accepted = true;
            Some((ho.xt, ho.ftype, ho.et))
        } else if try_ls {
            'ls: loop {
                let mut xt: Vec<f64> = x.iter().zip(p).map(|(a, b)| a + alpha * b).collect();
                clamp_to_bounds(&mut xt, &lay.x_lo, &lay.x_hi);
                if let Some((ft, ct)) = trial_as(nlp, &lay, &xt) {
                    let th = violation_l1(&lay, &xt, &ct);
                    if let Some(ftype) = rf.accept(alpha, th, ft, &filter) {
                        if let Ok(et) = eval_as(nlp, &lay, &xt) {
                            break 'ls Some((xt, ftype, et));
                        }
                    } else if watchdog.is_some() {
                        // Watchdog trial step accepted unconditionally.
                        if let Ok(et) = eval_as(nlp, &lay, &xt) {
                            if let Some(wd) = watchdog.as_mut() {
                                wd.left -= 1;
                            }
                            watchdog_step = true;
                            break 'ls Some((xt, false, et));
                        }
                    } else if !force_ls && shortened >= WATCHDOG_TRIGGER && trials == 0 {
                        if let Ok(et) = eval_as(nlp, &lay, &xt) {
                            watchdog = Some(WatchdogAS {
                                x: x.clone(),
                                lambda: lambda.clone(),
                                vl: vl.clone(),
                                vu: vu.clone(),
                                var_ws: var_ws.clone(),
                                ineq_ws: ineq_ws.clone(),
                                filter: filter.clone(),
                                r: rf,
                                alpha,
                                left: WATCHDOG_TRIALS,
                            });
                            watchdog_step = true;
                            break 'ls Some((xt, false, et));
                        }
                    }

                    // ---- Second-order correction (SOC) on the active working set ----
                    // Reuses the already-factored final reduced KKT matrix (zero extra factorizations).
                    if opts.active_set.soc
                        && trials == 0
                        && th >= theta
                        && !cache.act_rows.is_empty()
                    {
                        if let Some(kkt) = cache.kkt.as_ref() {
                            let n_f = cache.free_vars.len();
                            let m_a = cache.act_rows.len();
                            let mut c_soc: Vec<f64> = cache
                                .act_rows
                                .iter()
                                .map(|&r| {
                                    let target = if lay.slack_of_row[r].is_some() {
                                        match ineq_ws[r] {
                                            BoundStatus::Lower => lay.c_lo[r],
                                            BoundStatus::Upper => lay.c_hi[r],
                                            BoundStatus::Free => 0.0,
                                        }
                                    } else {
                                        0.0
                                    };
                                    alpha * (e.c_val[r] - target) + (ct[r] - target)
                                })
                                .collect();
                            let mut theta_old = th;
                            let mut rhs_base = vec![0.0; n_f + m_a];
                            for (fi, &j) in cache.free_vars.iter().enumerate() {
                                rhs_base[fi] = -e.grad[j];
                            }
                            for _ in 0..SOC_MAX {
                                for ai in 0..m_a {
                                    rhs_base[n_f + ai] = -c_soc[ai];
                                }
                                let mut s2 = rhs_base.clone();
                                if !matches!(kkt.solve(&mut s2), Ok(r) if r < RESIDUAL_RATIO_SINGULAR)
                                {
                                    break;
                                }
                                let mut xs = x.clone();
                                for (fi, &j) in cache.free_vars.iter().enumerate() {
                                    xs[j] += s2[fi];
                                }
                                for j in 0..n_p {
                                    match var_ws[j] {
                                        BoundStatus::Lower => xs[j] = lay.x_lo[j],
                                        BoundStatus::Upper => xs[j] = lay.x_hi[j],
                                        BoundStatus::Free => {}
                                    }
                                }
                                clamp_to_bounds(&mut xs, &lay.x_lo, &lay.x_hi);
                                let Some((fs, cs)) = trial_as(nlp, &lay, &xs) else {
                                    break;
                                };
                                let th_s = violation_l1(&lay, &xs, &cs);
                                if let Some(ftype) = rf.accept(1.0, th_s, fs, &filter) {
                                    if let Ok(es) = eval_as(nlp, &lay, &xs) {
                                        let mut lam_s = vec![0.0; m];
                                        for (ai, &r) in cache.act_rows.iter().enumerate() {
                                            lam_s[r] = s2[n_f + ai];
                                        }
                                        soc_lam = Some(lam_s);
                                        alpha = 1.0;
                                        break 'ls Some((xs, ftype, es));
                                    }
                                }
                                if th_s > KAPPA_SOC * theta_old {
                                    break;
                                }
                                theta_old = th_s;
                                for (ai, &r) in cache.act_rows.iter().enumerate() {
                                    let target = if lay.slack_of_row[r].is_some() {
                                        match ineq_ws[r] {
                                            BoundStatus::Lower => lay.c_lo[r],
                                            BoundStatus::Upper => lay.c_hi[r],
                                            BoundStatus::Free => 0.0,
                                        }
                                    } else {
                                        0.0
                                    };
                                    c_soc[ai] += cs[r] - target;
                                }
                            }
                        }
                    }

                    // Accept a tiny step on a feasible linear/quadratic problem if rounding blocked it.
                    if alpha * p_norm <= STALL_STEP * x_scale && inf_pr <= opts.tol {
                        if let Ok(et) = eval_as(nlp, &lay, &xt) {
                            break 'ls Some((xt, false, et));
                        }
                    }
                }
                trials += 1;
                alpha *= 0.5;
                if alpha < ALPHA_MIN {
                    break 'ls None;
                }
            }
        } else {
            None
        };

        let Some((xt, ftype, et)) = accepted else {
            // ---- Feasibility restoration (pure active-set on RestorationNlp) ----
            if resto || m == 0 || probe.is_some() {
                return Ok(out!(ExitAS::LineSearchFailed));
            }
            if inf_pr <= opts.tol && p_norm <= 1e-10 * x_scale {
                // Already feasible and stuck at rounding level.
                return Ok(out!(ExitAS::LineSearchFailed));
            }
            filter.add((1.0 - GAMMA_THETA) * theta, e.f - GAMMA_PHI * theta);
            ctx.restorations += 1;
            let mu_r = (inf_pr).clamp(1e-6, 1.0);
            let hk = HookAS {
                theta_r: theta,
                filter: &filter,
            };
            let mut z_ref = lay.build_z(&x, Some(&e.c_val));
            clamp_to_bounds(&mut z_ref, nlp.lower(), nlp.upper());
            let (r_out, back) = {
                let mut g_ref = vec![0.0; m];
                nlp.constraints(&z_ref, &mut g_ref)?;
                let mut w0 = z_ref.clone();
                let n_in = z_ref.len();
                w0.resize(n_in + 2 * m, 0.0);
                for r in 0..m {
                    if g_ref[r] >= 0.0 {
                        w0[n_in + r] = g_ref[r];
                        w0[n_in + m + r] = 0.0;
                    } else {
                        w0[n_in + r] = 0.0;
                        w0[n_in + m + r] = -g_ref[r];
                    }
                }
                let mut rn = RestorationNlp::with_hessian(
                    &mut *nlp,
                    &z_ref,
                    mu_r,
                    opts.hessian_approximation == HessianApproximation::Exact,
                );
                let r = run_active_set(&mut rn, w0, opts, ctx, Some(&hk), None)?;
                let back = match &r.exit {
                    ExitAS::Returned => Ok(false),
                    ExitAS::Converged | ExitAS::Acceptable => match rn.inner_values(&r.x) {
                        Ok((_, gi)) if inf_norm(&gi) <= opts.tol => Ok(true),
                        _ => Err(ExitAS::LocallyInfeasible),
                    },
                    ExitAS::LineSearchFailed | ExitAS::RegularizationFailed | ExitAS::Diverged => {
                        Err(ExitAS::RestorationFailed)
                    }
                    other => Err(other.clone()),
                };
                (r, back)
            };
            let reset_filter = match back {
                Ok(reset) => reset,
                Err(exit) => {
                    let mut o = out!(exit);
                    if o.exit == ExitAS::LocallyInfeasible {
                        let mut x_best = vec![0.0; n_p];
                        for (p_idx, &z_col) in lay.primal_vars.iter().enumerate() {
                            if z_col < r_out.x.len() {
                                x_best[p_idx] = r_out.x[z_col];
                            }
                        }
                        clamp_to_bounds(&mut x_best, &lay.x_lo, &lay.x_hi);
                        o.x = x_best;
                    }
                    return Ok(o);
                }
            };
            for (p_idx, &z_col) in lay.primal_vars.iter().enumerate() {
                x[p_idx] = r_out.x[z_col];
            }
            clamp_to_bounds(&mut x, &lay.x_lo, &lay.x_hi);
            if reset_filter {
                filter.entries.clear();
            }
            e = eval_as(nlp, &lay, &x)?;
            var_ws.fill(BoundStatus::Free);
            ineq_ws.fill(BoundStatus::Free);
            lambda.fill(0.0);
            vl.fill(0.0);
            vu.fill(0.0);
            // Estimate least-squares multipliers for equality rows (`H = I`) so the next
            // Lagrangian Hessian carries constraint curvature (helps e.g. hs027).
            if m > lay.ineq_rows.len() && cache.prepare(&lay, &var_ws, &ineq_ws).is_ok() {
                let n_f = cache.free_vars.len();
                let m_a = cache.act_rows.len();
                if n_f > 0 && m_a > 0 {
                    let fac_res = if cache.is_lbfgs {
                        cache.factor_lbfgs(1.0, None, &e.jv, 0.0, 1e-10)
                    } else {
                        let hv_zero = vec![0.0; hess_struct.len()];
                        cache.factor_exact(&hv_zero, &e.jv, 1.0, 1e-10)
                    };
                    if let Ok(inr) = fac_res {
                        if inr.positive == n_f && inr.negative == m_a && inr.zero == 0 {
                            let mut rhs = vec![0.0; n_f + m_a];
                            for (fi, &j) in cache.free_vars.iter().enumerate() {
                                rhs[fi] = -e.grad[j];
                            }
                            if let Some(kkt) = cache.kkt.as_ref() {
                                if kkt.solve(&mut rhs).is_ok()
                                    && rhs[n_f..].iter().all(|v| v.is_finite() && v.abs() <= 1e3)
                                {
                                    for (ai, &r) in cache.act_rows.iter().enumerate() {
                                        lambda[r] = rhs[n_f + ai];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            delta_w_last = 0.0;
            hess_state.reset();
            ho_gate.reset();
            last = (0.0, 0.0, 0, 0.0);
            last_ho = false;
            local_iter += 1;
            continue;
        };

        if !ftype {
            filter.add((1.0 - GAMMA_THETA) * theta, e.f - GAMMA_PHI * theta);
        }
        if !watchdog_step {
            shortened = if trials > 0 { shortened + 1 } else { 0 };
            force_ls = false;
        }

        // ---- Primal & dual update ----
        if let Some((lam_h, vl_h, vu_h, hit_b)) = ho_override {
            lambda = lam_h;
            vl = vl_h;
            vu = vu_h;
            if let Some((j_hit, st_hit)) = hit_b {
                if var_ws[j_hit] == BoundStatus::Free {
                    var_ws[j_hit] = st_hit;
                    ctx.stats.working_set_changes += 1;
                }
            }
        } else {
            let lam_target = soc_lam.as_deref().unwrap_or(&qp.lambda_qp);
            for r in 0..m {
                lambda[r] += alpha * (lam_target[r] - lambda[r]);
            }
            for j in 0..n_p {
                vl[j] = (vl[j] + alpha * (qp.vl_qp[j] - vl[j])).max(0.0);
                vu[j] = (vu[j] + alpha * (qp.vu_qp[j] - vu[j])).max(0.0);
            }
            // Keep inactive multipliers strictly zero when a full step was taken.
            if alpha >= 1.0 - 1e-12 {
                for j in 0..n_p {
                    match var_ws[j] {
                        BoundStatus::Free => {
                            vl[j] = 0.0;
                            vu[j] = 0.0;
                        }
                        BoundStatus::Lower => vu[j] = 0.0,
                        BoundStatus::Upper => vl[j] = 0.0,
                    }
                }
                for &r in &lay.ineq_rows {
                    match ineq_ws[r] {
                        BoundStatus::Free => lambda[r] = 0.0,
                        BoundStatus::Lower => lambda[r] = lambda[r].min(0.0),
                        BoundStatus::Upper => lambda[r] = lambda[r].max(0.0),
                    }
                }
            }
        }

        let x_old = std::mem::replace(&mut x, xt);
        let e_old = std::mem::replace(&mut e, et);
        hess_state.update(&lay, &x_old, &e_old, &x, &e, &lambda);

        last = (alpha, alpha, trials, qp.dw);
        last_ho = ho_accepted;
        ctx.iter += 1;
        local_iter += 1;
    }
}

/// Solve the NLP defined by `d` with the reduced-space filter-SQP active-set method.
pub fn solve(
    d: &DiffModel,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
) -> Result<SolveReport, ModelError> {
    penalty_rounds(
        d,
        x0,
        p,
        opts,
        |r| r,
        |x, _warm, o, rho| solve_once(d, x, p, o, rho),
    )
}

fn solve_once(
    d: &DiffModel,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
    penalty_weight: f64,
) -> Result<SolveReport, ModelError> {
    let start = Instant::now();
    let mut nlp = ModelNlp::new(d, p, x0)?;
    let n_free = nlp.free.len();
    let z0 = nlp.initial();
    let mut x_init = z0[..n_free].to_vec();
    clamp_to_bounds(&mut x_init, &nlp.lower()[..n_free], &nlp.upper()[..n_free]);

    // Gradient-based objective scaling (same rule as filter.rs).
    if std::env::var("GK_NOSCALE").is_err() {
        let mut z_sc = z0.clone();
        z_sc[..n_free].copy_from_slice(&x_init);
        let mut g0 = vec![0.0; z_sc.len()];
        if nlp.gradient(&z_sc, &mut g0).is_ok() {
            let gmax = inf_norm(&g0);
            if gmax.is_finite() && gmax > OBJ_SCALE_MAX_GRADIENT {
                nlp.obj_scale = OBJ_SCALE_MAX_GRADIENT / gmax;
            }
        }
    }
    nlp.penalty_weight = penalty_weight;

    let mut ctx = CtxAS {
        start,
        iter: 0,
        log: Vec::new(),
        restorations: 0,
        stats: ActiveSetStats::default(),
        halley_stats: HigherOrderStats::default(),
    };

    let o = run_active_set(&mut nlp, x_init, opts, &mut ctx, None, None)?.or_acceptable();
    ctx.stats.active_constraints = o.active_count;
    let iter = ctx.iter;
    let status = match o.exit {
        ExitAS::Converged => SolveStatus::Converged,
        ExitAS::Acceptable => SolveStatus::Acceptable,
        ExitAS::MaxIterations => SolveStatus::MaxIterations,
        ExitAS::TimeLimit => SolveStatus::TimeLimit,
        ExitAS::LineSearchFailed => SolveStatus::LineSearchFailed,
        ExitAS::RegularizationFailed => SolveStatus::RegularizationFailed,
        ExitAS::Diverged => SolveStatus::Diverged,
        ExitAS::LinearSolverFailed(s) => SolveStatus::LinearSolverFailed(s),
        ExitAS::LocallyInfeasible => SolveStatus::LocallyInfeasible,
        ExitAS::RestorationFailed | ExitAS::Returned => SolveStatus::RestorationFailed,
    };

    // Reconstruct full `z` vector for `ModelNlp::x_of` and `model_values`.
    let mut z_final = vec![0.0; nlp.n()];
    z_final[..n_free].copy_from_slice(&o.x);
    for (r, slack) in nlp.slack_of.iter().enumerate() {
        if let Some(s) = *slack {
            z_final[s] = o.c_val[r];
        }
    }
    let x = nlp.x_of(&z_final);
    let (f, c) = nlp.model_values(&z_final)?;
    let mut z_lower = vec![0.0; nlp.nx];
    let mut z_upper = vec![0.0; nlp.nx];
    for (k, &i) in nlp.free.iter().enumerate() {
        z_lower[i] = o.vl[k];
        z_upper[i] = o.vu[k];
    }
    let lam_unscaled: Vec<f64> = o.lambda.iter().map(|v| v / nlp.obj_scale).collect();
    if let Some(zeta) = fixed_variable_multipliers(d, &x, p, &lam_unscaled) {
        for (i, v) in zeta {
            z_lower[i] = v.max(0.0) * nlp.obj_scale;
            z_upper[i] = (-v).max(0.0) * nlp.obj_scale;
        }
    }
    let mut inf_pr = 0.0f64;
    for r in 0..c.len() {
        inf_pr = inf_pr.max(nlp.c_lo[r] - c[r]).max(c[r] - nlp.c_hi[r]);
    }
    for (k, &i) in nlp.free.iter().enumerate() {
        let lo = nlp.lower()[k];
        let hi = nlp.upper()[k];
        if lo.is_finite() {
            inf_pr = inf_pr.max(lo - x[i]);
        }
        if hi.is_finite() {
            inf_pr = inf_pr.max(x[i] - hi);
        }
    }
    let resto = ctx.restorations;
    let minor = ctx.stats.minor_iterations;
    let message = match &status {
        SolveStatus::Converged => format!(
            "converged in {iter} major / {minor} minor active-set iterations ({resto} restoration phases)"
        ),
        SolveStatus::Acceptable => format!(
            "solved to an acceptable level in {iter} major / {minor} minor active-set iterations (scaled error {:.3e})",
            o.scaled_error
        ),
        SolveStatus::MaxIterations => format!("maximum iterations ({iter}) reached"),
        SolveStatus::TimeLimit => "time limit reached".into(),
        SolveStatus::LineSearchFailed => format!(
            "line search failed at iteration {iter} (primal infeasibility {inf_pr:.3e})"
        ),
        SolveStatus::RegularizationFailed => "KKT regularization failed".into(),
        SolveStatus::ComplementarityFailed => "a complementarity condition is not met".into(),
        SolveStatus::Diverged => "iterates diverged".into(),
        SolveStatus::LinearSolverFailed(s) => s.clone(),
        SolveStatus::LocallyInfeasible => format!(
            "converged to a point of locally minimal infeasibility ({inf_pr:.3e}); the problem may be infeasible"
        ),
        SolveStatus::RestorationFailed => format!(
            "feasibility restoration failed at iteration {iter} (primal infeasibility {inf_pr:.3e})"
        ),
    };
    let intermediates = d
        .compiled()
        .evaluate_intermediates_lenient(&x, p)
        .map(|(v, _)| v)
        .unwrap_or_default();
    Ok(SolveReport {
        status,
        x,
        objective: f,
        constraints: c,
        intermediates,
        lambda: lam_unscaled,
        z_lower: z_lower.iter().map(|v| v / nlp.obj_scale).collect(),
        z_upper: z_upper.iter().map(|v| v / nlp.obj_scale).collect(),
        iterations: iter,
        primal_infeasibility: inf_pr.max(0.0),
        dual_infeasibility: o.inf_du / nlp.obj_scale,
        complementarity: o.compl,
        scaled_error: o.scaled_error,
        mu: 0.0,
        solve_time: start.elapsed().as_secs_f64(),
        log: ctx.log,
        halley_stats: ctx.halley_stats,
        active_set_stats: ctx.stats,
        message,
        domain_guards: 0,
        eliminated_intermediates: 0,
        released_equations: Vec::new(),
    })
}

/// Suppress unused import warnings for helpers shared with the solver crate.
#[allow(dead_code)]
fn _keep_imports() {
    let _ = RESTORATION_RHO;
}
