//! Hybrid interior-point / active-set NLP solver via a three-way semi-active partition
//! (`Algorithm::SemiActive`).
//!
//! Partitions every bounded primal variable and every inequality constraint into three sets:
//!
//! - **Active ($\mathcal{A}$):** tight with confirmed positive multiplier; handled as an exact
//!   active-set equality / fixed variable with **no barrier term** (variable bounds eliminated
//!   from the Hessian block, active inequalities kept as equality rows with $0$ constraint
//!   diagonal). Eliminates the $\Sigma_i = v_i / s_i \to +\infty$ ill-conditioning of pure IPM.
//! - **Semi-Active ($\mathcal{S}$):** near the boundary, violated, or dual-uncertain; handled by
//!   a primal-dual log-barrier with adaptive/monotone $\mu$. Semi-active inequality slacks are
//!   **analytically condensed** into the constraint diagonal $-\Sigma_{s,r}^{-1}$, removing all
//!   slack columns from the KKT matrix while preserving exact saddle-point inertia
//!   $(|\mathcal{F}|, |\mathcal{R}|, 0)$.
//! - **Inactive ($\mathcal{I}$):** strictly interior with negligible multiplier; **omitted** from
//!   the barrier and (for inequalities) dropped completely from the KKT matrix (dimension $-2$
//!   vs. full slack IPM). Guarded by step-entry checks that pull any approached or violated
//!   constraint smoothly into $\mathcal{S}$ rather than triggering combinatorial minor pivots.
//!
//! **Algorithm provenance:**
//! - Three-way active / semi-active / inactive partitioning combining interior-point barrier
//!   regularization with reduced-space active-set KKT elimination: motivated by the semi-active
//!   set formulation (NSF CDSE draft, 2017) and hybrid IP/AS NLP frameworks (R. H. Byrd,
//!   J. Nocedal, and R. A. Waltz, *KNITRO*, 2006).
//! - Active-set identification indicators ($\Psi$-measure, primal-dual ratio, Tapia ratio):
//!   F. Facchinei, A. Fischer, and C. Kanzow, *SIAM J. Optim.* 9 (1998) 14–32; A. S. El-Bakry,
//!   R. A. Tapia, and Y. Zhang, *SIAM J. Optim.* 4 (1994) 557–579; C. Oberlin and S. J. Wright,
//!   *SIAM J. Optim.* 17 (2006) 577–605.
//! - Adaptive barrier probing, filter line search, inertia correction, and feasibility
//!   restoration aligned with [`crate::filter`] (Wächter & Biegler, *Math. Program.* 106 (2006)
//!   25–57; Nocedal, Wächter & Waltz, *SIAM J. Optim.* 19 (2009) 1674–1693). No code was copied
//!   from any external solver.

#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::diag::ModelError;
use gekko_rs_linalg::sparse::minimum_degree;
use gekko_rs_linalg::{Inertia, LinalgError};

use crate::active_set::{try_active_set_probe, ActiveSetProbe, ActiveSetStats};
use crate::bfgs::{CompactLbfgs, DenseBfgs, HessianApproximation, LowRankHessian};
use crate::filter::{fixed_variable_multipliers, penalty_rounds};
use crate::halley::{GateState, HigherOrderStats, StepMethod};
use crate::ipm::{
    IterationRecord, LinearSolver, MuStrategy, SolveOptions, SolveReport, SolveStatus,
};
use crate::kkt::{use_sparse, Kkt, RESIDUAL_RATIO_MAX, RESIDUAL_RATIO_SINGULAR};
use crate::nlp::{ModelNlp, Nlp, RestorationNlp};

/// Configuration options for the hybrid semi-active-set NLP solver (`Algorithm::SemiActive`).
#[derive(Clone, Debug, PartialEq)]
pub struct SemiActiveOptions {
    /// Primal gap and primal-dual ratio threshold for promoting a semi-active constraint to the
    /// exact active set $\mathcal{S} \to \mathcal{A}$ (default: `1e-3`).
    pub active_tol: f64,
    /// Primal gap threshold for demoting a clearly interior semi-active constraint to the
    /// inactive set $\mathcal{S} \to \mathcal{I}$ (default: `1e-1`).
    pub inactive_tol: f64,
    /// Proximity threshold for pulling an inactive constraint into the semi-active set
    /// $\mathcal{I} \to \mathcal{S}$ and for initial $\mathcal{S}_0$ classification (default:
    /// `1e-2`). Kept strictly below `inactive_tol` for hysteresis.
    pub enter_tol: f64,
    /// Maximum partition switches allowed per individual constraint before locking it in
    /// $\mathcal{S}$ for global convergence guarantees (default: `3`).
    pub max_switches: usize,
    /// Whether far-interior inequality constraints start in $\mathcal{I}$ at iteration 0
    /// (default: `false`). When `false`, inequalities begin in $\mathcal{S}$ (with condensed
    /// slacks and zero slack KKT columns) and demote to $\mathcal{I}$ once confirmed interior,
    /// avoiding early-step overshoot across nonlinear constraints while still shrinking KKT size.
    pub init_inactive: bool,
}

impl Default for SemiActiveOptions {
    fn default() -> Self {
        Self {
            active_tol: 1e-3,
            inactive_tol: 1e-1,
            enter_tol: 1e-2,
            max_switches: 3,
            init_inactive: false,
        }
    }
}

/// Three-way partition state of a bounded primal variable or inequality constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstraintState {
    /// Active at its lower bound (no barrier; eliminated for variables, exact equality for rows).
    ActiveLower,
    /// Active at its upper bound (no barrier; eliminated for variables, exact equality for rows).
    ActiveUpper,
    /// Semi-active (handled by log-barrier with parameter $\mu$; condensed slack for rows).
    SemiActive,
    /// Inactive (no barrier; free for variables, omitted completely for inequality rows).
    Inactive,
}

// Barrier, filter, and inertia constants aligned with filter.rs.
const MU0: f64 = 0.1;
const KAPPA_EPS: f64 = 10.0;
const KAPPA_MU: f64 = 0.2;
const THETA_MU: f64 = 1.5;
const TAU_MIN: f64 = 0.99;
const KAPPA_1: f64 = 1e-2;
const KAPPA_2: f64 = 1e-2;
const KAPPA_SIGMA: f64 = 1e10;
const KAPPA_D: f64 = 1e-5;
const S_MAX: f64 = 100.0;
const DIVERGE: f64 = 1e20;
const OBJ_SCALE_MAX_GRADIENT: f64 = 100.0;
const MU_MAX_FACT: f64 = 1e3;
const MU_MIN_FREE: f64 = 1e-11;
const COMPL_INF_TOL: f64 = 1e-4;
const SIGMA_MIN: f64 = 1e-6;
const SIGMA_MAX: f64 = 100.0;
const MU_FILTER_MARGIN_FACT: f64 = 1e-5;
const MU_FILTER_MAX_MARGIN: f64 = 1.0;
const MU_MONOTONE_INIT: f64 = 0.8;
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
const GAMMA_ALPHA: f64 = 0.05;
const STALL_STEP: f64 = 1e-12;
const ACCEPTABLE_TOL: f64 = 1e-6;
const ACCEPTABLE_ITER: usize = 15;
const ACCEPTABLE_FALLBACK_FACTOR: f64 = 100.0;
const ACCEPTABLE_CONSTR_VIOL: f64 = 1e-2;
const ACCEPTABLE_COMPL: f64 = 1e-2;
const TINY_STEP_MAX_VIOLATION: f64 = 1e-4;
const WATCHDOG_TRIGGER: usize = 10;
const WATCHDOG_TRIALS: usize = 3;
const DELTA_W_INIT: f64 = 1e-4;
const DELTA_W_MAX: f64 = 1e40;
const DELTA_W_MIN: f64 = 1e-20;
const KAPPA_W_PLUS: f64 = 8.0;
const KAPPA_W_PLUS_BAR: f64 = 100.0;
const KAPPA_W_MINUS: f64 = 1.0 / 3.0;
const DELTA_C_BAR: f64 = 1e-8;
const KAPPA_C: f64 = 0.25;
const DELTA_C_MAX: f64 = 1.0;
const DELTA_C_REL: f64 = 1e-10;
const RESIDUAL_RATIO_UNUSABLE: f64 = 1e-2;
const LAMBDA_MAX: f64 = 1e3;
const BOUND_MULT_RESET: f64 = 1e3;
/// Minimum/maximum condensed constraint diagonal `1 / Sigma_s` to keep LDLt well-conditioned.
const C_DIAG_MIN: f64 = 1e-16;
const C_DIAG_MAX: f64 = 1e12;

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

fn damping(l: f64, u: f64, mu: f64) -> f64 {
    match (l.is_finite(), u.is_finite()) {
        (true, false) => KAPPA_D * mu,
        (false, true) => -KAPPA_D * mu,
        _ => 0.0,
    }
}

/// Push a scalar strictly inside `[lo, hi]` using Wächter–Biegler §3.6 push rules.
fn push_strictly_inside(val: f64, lo: f64, hi: f64, k1: f64, k2: f64) -> f64 {
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => {
            let p_l = (k1 * lo.abs().max(1.0)).min(k2 * (hi - lo));
            let p_u = (k1 * hi.abs().max(1.0)).min(k2 * (hi - lo));
            let a = lo + p_l;
            let b = hi - p_u;
            if a <= b {
                val.clamp(a, b)
            } else {
                0.5 * (lo + hi)
            }
        }
        (true, false) => val.max(lo + k1 * lo.abs().max(1.0)),
        (false, true) => val.min(hi - k1 * hi.abs().max(1.0)),
        (false, false) => val,
    }
}

/// Structural view of an [`Nlp`] separating primal variables from inequality slack columns.
struct SemiLayout {
    n_total: usize,
    m_total: usize,
    primal_vars: Vec<usize>,
    x_lo: Vec<f64>,
    x_hi: Vec<f64>,
    has_x_lo: Vec<bool>,
    has_x_hi: Vec<bool>,
    slack_of_row: Vec<Option<usize>>,
    c_lo: Vec<f64>,
    c_hi: Vec<f64>,
    has_c_lo: Vec<bool>,
    has_c_hi: Vec<bool>,
    ineq_rows: Vec<usize>,
    jac_entries: Vec<(usize, usize, usize)>,
    jac_row_ptr: Vec<usize>,
    hess_entries: Vec<(usize, usize, usize)>,
    base_perm: Option<Vec<usize>>,
}

impl SemiLayout {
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
        let has_x_lo: Vec<bool> = x_lo.iter().map(|v| v.is_finite()).collect();
        let has_x_hi: Vec<bool> = x_hi.iter().map(|v| v.is_finite()).collect();

        let mut c_lo = vec![0.0; m_total];
        let mut c_hi = vec![0.0; m_total];
        let mut has_c_lo = vec![false; m_total];
        let mut has_c_hi = vec![false; m_total];
        let mut ineq_rows = Vec::new();
        for r in 0..m_total {
            if let Some(s) = slack_of_row[r] {
                c_lo[r] = lo[s];
                c_hi[r] = hi[s];
                has_c_lo[r] = lo[s].is_finite();
                has_c_hi[r] = hi[s].is_finite();
                ineq_rows.push(r);
            }
        }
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
            has_x_lo,
            has_x_hi,
            slack_of_row,
            c_lo,
            c_hi,
            has_c_lo,
            has_c_hi,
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

    fn build_z(&self, x: &[f64], s_opt: Option<&[f64]>) -> Vec<f64> {
        let mut z = vec![0.0; self.n_total];
        for (p_idx, &z_col) in self.primal_vars.iter().enumerate() {
            z[z_col] = x[p_idx];
        }
        if let Some(s) = s_opt {
            for r in 0..self.m_total {
                if let Some(scol) = self.slack_of_row[r] {
                    z[scol] = s[r];
                }
            }
        }
        z
    }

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
}

struct EvalSA {
    f: f64,
    grad: Vec<f64>,
    c_val: Vec<f64>,
    jv: Vec<f64>,
}

fn eval_sa(nlp: &mut dyn Nlp, lay: &SemiLayout, x: &[f64]) -> Result<EvalSA, ModelError> {
    let z = lay.build_z(x, None);
    let mut grad_z = vec![0.0; lay.n_total];
    let f = nlp.gradient(&z, &mut grad_z)?;
    let mut g = vec![0.0; lay.m_total];
    let mut jv = vec![0.0; nlp.jacobian_structure().len()];
    nlp.jacobian(&z, &mut g, &mut jv)?;
    let grad: Vec<f64> = lay.primal_vars.iter().map(|&k| grad_z[k]).collect();
    Ok(EvalSA {
        f,
        grad,
        c_val: g,
        jv,
    })
}

fn trial_sa(nlp: &mut dyn Nlp, lay: &SemiLayout, x: &[f64]) -> Option<(f64, Vec<f64>)> {
    let z = lay.build_z(x, None);
    let f = nlp.objective(&z).ok()?;
    let mut g = vec![0.0; lay.m_total];
    nlp.constraints(&z, &mut g).ok()?;
    (f.is_finite() && g.iter().all(|v| v.is_finite())).then_some((f, g))
}

/// Cached condensed reduced KKT matrix for a given structural inclusion pattern
/// `(is_free_var[j], is_included_row[r])`.
///
/// Notice that switching a variable between `SemiActive` and `Inactive` does NOT even change
/// the KKT sparsity pattern (both are in `free_vars`, only `sigma[fi]` changes between `> 0` and
/// `0`!), and switching an inequality between `ActiveLower`/`ActiveUpper` and `SemiActive` does
/// NOT change the KKT sparsity pattern either (both are in `inc_rows`, only `c_diag[ri]` changes
/// between `0` and `1/Sigma_s`!). Thus symbolic rebuilds happen ONLY when a variable enters or
/// leaves `Active*`, or an inequality enters or leaves `Inactive`!
struct SemiKktCache {
    is_free_var: Vec<bool>,
    is_inc_row: Vec<bool>,
    free_vars: Vec<usize>,
    free_of_p: Vec<Option<usize>>,
    inc_rows: Vec<usize>,
    inc_of_r: Vec<Option<usize>>,
    hess_src: Vec<usize>,
    jac_src: Vec<usize>,
    kkt: Option<Kkt>,
    hv_red: Vec<f64>,
    jv_red: Vec<f64>,
    linear_solver: LinearSolver,
    is_lbfgs: bool,
    symbolic_rebuilds: usize,
}

impl SemiKktCache {
    fn new(linear_solver: LinearSolver, is_lbfgs: bool) -> Self {
        Self {
            is_free_var: Vec::new(),
            is_inc_row: Vec::new(),
            free_vars: Vec::new(),
            free_of_p: Vec::new(),
            inc_rows: Vec::new(),
            inc_of_r: Vec::new(),
            hess_src: Vec::new(),
            jac_src: Vec::new(),
            kkt: None,
            hv_red: Vec::new(),
            jv_red: Vec::new(),
            linear_solver,
            is_lbfgs,
            symbolic_rebuilds: 0,
        }
    }

    fn prepare(
        &mut self,
        lay: &SemiLayout,
        var_st: &[ConstraintState],
        ineq_st: &[ConstraintState],
    ) -> Result<(), LinalgError> {
        let n_p = lay.n_p();
        let m = lay.m_total;

        let new_free: Vec<bool> = (0..n_p)
            .map(|j| {
                matches!(
                    var_st[j],
                    ConstraintState::SemiActive | ConstraintState::Inactive
                )
            })
            .collect();
        let new_inc: Vec<bool> = (0..m)
            .map(|r| {
                let included = if lay.slack_of_row[r].is_some() {
                    ineq_st[r] != ConstraintState::Inactive
                } else {
                    true
                };
                if !included {
                    return false;
                }
                // For equalities and active inequalities (c_diag = 0), skip rows with zero free
                // variables to avoid an all-zero KKT row. Semi-active rows always have `-1/Sigma_s`
                // on the diagonal so they remain nonsingular even if all primal vars are fixed.
                let is_semi =
                    lay.slack_of_row[r].is_some() && ineq_st[r] == ConstraintState::SemiActive;
                if is_semi {
                    true
                } else {
                    (lay.jac_row_ptr[r]..lay.jac_row_ptr[r + 1])
                        .any(|k| new_free[lay.jac_entries[k].1])
                }
            })
            .collect();

        if self.is_free_var == new_free && self.is_inc_row == new_inc && self.free_of_p.len() == n_p
        {
            return Ok(());
        }

        self.is_free_var = new_free;
        self.is_inc_row = new_inc;
        self.free_vars.clear();
        self.free_of_p.clear();
        self.free_of_p.resize(n_p, None);
        for j in 0..n_p {
            if self.is_free_var[j] {
                self.free_of_p[j] = Some(self.free_vars.len());
                self.free_vars.push(j);
            }
        }
        self.inc_rows.clear();
        self.inc_of_r.clear();
        self.inc_of_r.resize(m, None);
        for r in 0..m {
            if self.is_inc_row[r] {
                self.inc_of_r[r] = Some(self.inc_rows.len());
                self.inc_rows.push(r);
            }
        }

        let n_f = self.free_vars.len();
        let m_r = self.inc_rows.len();
        let dim = n_f + m_r;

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
            if let (Some(ri), Some(fc)) = (self.inc_of_r[r], self.free_of_p[pc]) {
                j_coords.push((ri, fc));
                self.jac_src.push(src);
            }
        }

        self.hv_red.resize(self.hess_src.len(), 0.0);
        self.jv_red.resize(self.jac_src.len(), 0.0);

        if dim == 0 {
            self.kkt = None;
            return Ok(());
        }

        let ordering = lay.base_perm.as_ref().and_then(|bp| {
            if !use_sparse(self.linear_solver, dim) {
                return None;
            }
            let mut perm = Vec::with_capacity(dim);
            for &old in bp {
                if old < n_p {
                    if let Some(fi) = self.free_of_p[old] {
                        perm.push(fi);
                    }
                } else {
                    let r = old - n_p;
                    if let Some(ri) = self.inc_of_r[r] {
                        perm.push(n_f + ri);
                    }
                }
            }
            (perm.len() == dim).then_some(perm)
        });

        self.kkt = Some(Kkt::new_ordered(
            n_f,
            m_r,
            &h_coords,
            &j_coords,
            self.linear_solver,
            ordering,
        )?);
        self.symbolic_rebuilds += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn factor(
        &mut self,
        hess_state: &HessianStateSA,
        lbfgs_lr: Option<&LowRankHessian>,
        sigma: &[f64],
        jv: &[f64],
        c_diag: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        for (dst, &src) in self.jv_red.iter_mut().zip(&self.jac_src) {
            *dst = jv[src];
        }
        let n_f = self.free_vars.len();
        match hess_state {
            HessianStateSA::Exact { hv, .. } | HessianStateSA::DenseBfgs { hv, .. } => {
                for (dst, &src) in self.hv_red.iter_mut().zip(&self.hess_src) {
                    *dst = hv[src];
                }
                let kkt = self.kkt.as_mut().expect("dim > 0");
                kkt.factor_with_c_diag(&self.hv_red, sigma, &self.jv_red, c_diag, dw, dc)
            }
            HessianStateSA::Lbfgs { lbfgs } => {
                let lr_red = lbfgs_lr.and_then(|lr| {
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
                kkt.factor_lbfgs_with_c_diag(
                    lbfgs.sigma(),
                    n_f,
                    lr_red.as_ref(),
                    sigma,
                    &self.jv_red,
                    c_diag,
                    dw,
                    dc,
                )
            }
        }
    }
}

enum HessianStateSA {
    Exact { hv: Vec<f64>, hv_next: Vec<f64> },
    DenseBfgs { bfgs: DenseBfgs, hv: Vec<f64> },
    Lbfgs { lbfgs: CompactLbfgs },
}

impl HessianStateSA {
    fn reset(&mut self) {
        match self {
            HessianStateSA::Exact { .. } => {}
            HessianStateSA::DenseBfgs { bfgs, .. } => bfgs.reset(),
            HessianStateSA::Lbfgs { lbfgs } => lbfgs.reset(),
        }
    }

    fn update(
        &mut self,
        lay: &SemiLayout,
        x_old: &[f64],
        e_old: &EvalSA,
        x_new: &[f64],
        e_new: &EvalSA,
        lambda_new: &[f64],
    ) {
        if matches!(self, HessianStateSA::Exact { .. }) || lay.n_p() == 0 {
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
            HessianStateSA::DenseBfgs { bfgs, .. } => bfgs.update(&s, &y, scale),
            HessianStateSA::Lbfgs { lbfgs } => lbfgs.update(&s, &y, scale),
            HessianStateSA::Exact { .. } => {}
        }
    }
}

/// Barrier objective $\varphi_{\mu,\mathcal{S}}(x, s_{\mathcal{S}})$ over semi-active constraints.
#[allow(clippy::too_many_arguments)]
fn barrier_sa(
    lay: &SemiLayout,
    x: &[f64],
    s: &[f64],
    f: f64,
    var_st: &[ConstraintState],
    ineq_st: &[ConstraintState],
    mu: f64,
) -> f64 {
    let mut ph = f;
    if mu <= 0.0 {
        return ph;
    }
    for j in 0..lay.n_p() {
        if var_st[j] != ConstraintState::SemiActive {
            continue;
        }
        if lay.has_x_lo[j] {
            let gap = x[j] - lay.x_lo[j];
            if gap <= 0.0 {
                return f64::INFINITY;
            }
            ph -= mu * gap.ln();
        }
        if lay.has_x_hi[j] {
            let gap = lay.x_hi[j] - x[j];
            if gap <= 0.0 {
                return f64::INFINITY;
            }
            ph -= mu * gap.ln();
        }
        ph += damping(lay.x_lo[j], lay.x_hi[j], mu) * x[j];
    }
    for &r in &lay.ineq_rows {
        if ineq_st[r] != ConstraintState::SemiActive {
            continue;
        }
        if lay.has_c_lo[r] {
            let gap = s[r] - lay.c_lo[r];
            if gap <= 0.0 {
                return f64::INFINITY;
            }
            ph -= mu * gap.ln();
        }
        if lay.has_c_hi[r] {
            let gap = lay.c_hi[r] - s[r];
            if gap <= 0.0 {
                return f64::INFINITY;
            }
            ph -= mu * gap.ln();
        }
        ph += damping(lay.c_lo[r], lay.c_hi[r], mu) * s[r];
    }
    ph
}

/// $\ell_1$ constraint violation $\theta(x, s_{\mathcal{S}})$ including equalities, active
/// inequalities, semi-active slack residuals $|c_r(x) - s_r|$, and any violated inactive
/// inequalities.
fn theta_l1_sa(lay: &SemiLayout, c_val: &[f64], s: &[f64], ineq_st: &[ConstraintState]) -> f64 {
    let mut th = 0.0;
    for r in 0..lay.m_total {
        if lay.slack_of_row[r].is_some() {
            match ineq_st[r] {
                ConstraintState::ActiveLower => th += (c_val[r] - lay.c_lo[r]).abs(),
                ConstraintState::ActiveUpper => th += (c_val[r] - lay.c_hi[r]).abs(),
                ConstraintState::SemiActive => th += (c_val[r] - s[r]).abs(),
                ConstraintState::Inactive => {
                    if lay.has_c_lo[r] && c_val[r] < lay.c_lo[r] {
                        th += lay.c_lo[r] - c_val[r];
                    }
                    if lay.has_c_hi[r] && c_val[r] > lay.c_hi[r] {
                        th += c_val[r] - lay.c_hi[r];
                    }
                }
            }
        } else {
            th += c_val[r].abs();
        }
    }
    th
}

/// True $\infty$-norm primal infeasibility of `(x, c_val)` (independent of partition).
fn primal_inf_true(lay: &SemiLayout, x: &[f64], c_val: &[f64]) -> f64 {
    let mut mx = 0.0f64;
    for r in 0..lay.m_total {
        if lay.slack_of_row[r].is_some() {
            if lay.has_c_lo[r] {
                mx = mx.max(lay.c_lo[r] - c_val[r]);
            }
            if lay.has_c_hi[r] {
                mx = mx.max(c_val[r] - lay.c_hi[r]);
            }
        } else {
            mx = mx.max(c_val[r].abs());
        }
    }
    for j in 0..lay.n_p() {
        if lay.has_x_lo[j] {
            mx = mx.max(lay.x_lo[j] - x[j]);
        }
        if lay.has_x_hi[j] {
            mx = mx.max(x[j] - lay.x_hi[j]);
        }
    }
    mx
}

/// Full slack-level $\infty$-norm constraint residual (including `|c_r(x) - s_r|` for semi-active).
fn inf_pr_sa(
    lay: &SemiLayout,
    x: &[f64],
    c_val: &[f64],
    s: &[f64],
    ineq_st: &[ConstraintState],
) -> f64 {
    let mut mx = primal_inf_true(lay, x, c_val);
    for &r in &lay.ineq_rows {
        if ineq_st[r] == ConstraintState::SemiActive {
            mx = mx.max((c_val[r] - s[r]).abs());
        }
    }
    mx
}

fn barrier_grad_x_elem(lay: &SemiLayout, x: &[f64], j: usize, st: ConstraintState, mu: f64) -> f64 {
    if st != ConstraintState::SemiActive || mu <= 0.0 {
        return 0.0;
    }
    let mut g = damping(lay.x_lo[j], lay.x_hi[j], mu);
    if lay.has_x_lo[j] {
        g -= mu / (x[j] - lay.x_lo[j]);
    }
    if lay.has_x_hi[j] {
        g += mu / (lay.x_hi[j] - x[j]);
    }
    g
}

fn barrier_grad_s_elem(lay: &SemiLayout, s: &[f64], r: usize, st: ConstraintState, mu: f64) -> f64 {
    if st != ConstraintState::SemiActive || mu <= 0.0 {
        return 0.0;
    }
    let mut g = damping(lay.c_lo[r], lay.c_hi[r], mu);
    if lay.has_c_lo[r] {
        g -= mu / (s[r] - lay.c_lo[r]);
    }
    if lay.has_c_hi[r] {
        g += mu / (lay.c_hi[r] - s[r]);
    }
    g
}

/// Decoded full-space step from a condensed reduced KKT solve.
struct StepSA {
    dx: Vec<f64>,
    ds: Vec<f64>,
    dl: Vec<f64>,
    dvl: Vec<f64>,
    dvu: Vec<f64>,
    dvsl: Vec<f64>,
    dvsu: Vec<f64>,
}

/// Assemble RHS for a given `mu_rhs`, backsolve the already-factored condensed reduced KKT,
/// and analytically recover `(dx, ds, dl, dvl, dvu, dvsl, dvsu)`.
#[allow(clippy::too_many_arguments)]
fn solve_condensed_step(
    lay: &SemiLayout,
    cache: &SemiKktCache,
    e: &EvalSA,
    x: &[f64],
    s: &[f64],
    lambda: &[f64],
    vl: &[f64],
    vu: &[f64],
    vsl: &[f64],
    vsu: &[f64],
    var_st: &[ConstraintState],
    ineq_st: &[ConstraintState],
    jt_l: &[f64],
    c_diag_full: &[f64],
    mu_rhs: f64,
) -> Option<(StepSA, f64)> {
    let n_p = lay.n_p();
    let m = lay.m_total;
    let n_f = cache.free_vars.len();
    let m_r = cache.inc_rows.len();
    let dim = n_f + m_r;
    if dim == 0 {
        return Some((
            StepSA {
                dx: vec![0.0; n_p],
                ds: vec![0.0; m],
                dl: vec![0.0; m],
                dvl: vec![0.0; n_p],
                dvu: vec![0.0; n_p],
                dvsl: vec![0.0; m],
                dvsu: vec![0.0; m],
            },
            0.0,
        ));
    }

    let mut rhs = vec![0.0; dim];
    for (fi, &j) in cache.free_vars.iter().enumerate() {
        let g_phi = e.grad[j] + barrier_grad_x_elem(lay, x, j, var_st[j], mu_rhs);
        rhs[fi] = -(g_phi + jt_l[j]);
    }
    for (ri, &r) in cache.inc_rows.iter().enumerate() {
        if lay.slack_of_row[r].is_some() {
            match ineq_st[r] {
                ConstraintState::ActiveLower => rhs[n_f + ri] = -(e.c_val[r] - lay.c_lo[r]),
                ConstraintState::ActiveUpper => rhs[n_f + ri] = -(e.c_val[r] - lay.c_hi[r]),
                ConstraintState::SemiActive => {
                    let g_s = barrier_grad_s_elem(lay, s, r, ConstraintState::SemiActive, mu_rhs);
                    rhs[n_f + ri] = -(e.c_val[r] - s[r]) + c_diag_full[r] * (lambda[r] - g_s);
                }
                ConstraintState::Inactive => unreachable!(),
            }
        } else {
            rhs[n_f + ri] = -e.c_val[r];
        }
    }

    let kkt = cache.kkt.as_ref()?;
    let ratio = kkt.solve(&mut rhs).ok()?;
    if !rhs.iter().all(|v| v.is_finite()) {
        return None;
    }

    let mut dx = vec![0.0; n_p];
    for (fi, &j) in cache.free_vars.iter().enumerate() {
        dx[j] = rhs[fi];
    }
    let mut dl = vec![0.0; m];
    for (ri, &r) in cache.inc_rows.iter().enumerate() {
        dl[r] = rhs[n_f + ri];
    }

    let mut dvl = vec![0.0; n_p];
    let mut dvu = vec![0.0; n_p];
    for &j in &cache.free_vars {
        if var_st[j] != ConstraintState::SemiActive {
            continue;
        }
        if lay.has_x_lo[j] {
            let gap = x[j] - lay.x_lo[j];
            dvl[j] = (mu_rhs - gap * vl[j] - vl[j] * dx[j]) / gap;
        }
        if lay.has_x_hi[j] {
            let gap = lay.x_hi[j] - x[j];
            dvu[j] = (mu_rhs - gap * vu[j] + vu[j] * dx[j]) / gap;
        }
    }

    let mut ds = vec![0.0; m];
    let mut dvsl = vec![0.0; m];
    let mut dvsu = vec![0.0; m];
    for &r in &cache.inc_rows {
        if lay.slack_of_row[r].is_some() && ineq_st[r] == ConstraintState::SemiActive {
            let g_s = barrier_grad_s_elem(lay, s, r, ConstraintState::SemiActive, mu_rhs);
            let dsr = c_diag_full[r] * (dl[r] + lambda[r] - g_s);
            ds[r] = dsr;
            if lay.has_c_lo[r] {
                let gap = s[r] - lay.c_lo[r];
                dvsl[r] = (mu_rhs - gap * vsl[r] - vsl[r] * dsr) / gap;
            }
            if lay.has_c_hi[r] {
                let gap = lay.c_hi[r] - s[r];
                dvsu[r] = (mu_rhs - gap * vsu[r] + vsu[r] * dsr) / gap;
            }
        }
    }

    Some((
        StepSA {
            dx,
            ds,
            dl,
            dvl,
            dvu,
            dvsl,
            dvsu,
        },
        ratio,
    ))
}

/// Fraction-to-boundary step lengths `(alpha_pr_max, alpha_du_max)` across both semi-active
/// barriers and inactive variable bounds.
#[allow(clippy::too_many_arguments)]
fn fraction_to_boundary_sa(
    lay: &SemiLayout,
    x: &[f64],
    s: &[f64],
    vl: &[f64],
    vu: &[f64],
    vsl: &[f64],
    vsu: &[f64],
    var_st: &[ConstraintState],
    ineq_st: &[ConstraintState],
    step: &StepSA,
    tau: f64,
) -> (f64, f64) {
    let mut a_pr = 1.0f64;
    let mut a_du = 1.0f64;
    for j in 0..lay.n_p() {
        match var_st[j] {
            ConstraintState::SemiActive => {
                if lay.has_x_lo[j] {
                    if step.dx[j] < 0.0 {
                        a_pr = a_pr.min(-tau * (x[j] - lay.x_lo[j]) / step.dx[j]);
                    }
                    if step.dvl[j] < 0.0 {
                        a_du = a_du.min(-tau * vl[j] / step.dvl[j]);
                    }
                }
                if lay.has_x_hi[j] {
                    if step.dx[j] > 0.0 {
                        a_pr = a_pr.min(tau * (lay.x_hi[j] - x[j]) / step.dx[j]);
                    }
                    if step.dvu[j] < 0.0 {
                        a_du = a_du.min(-tau * vu[j] / step.dvu[j]);
                    }
                }
            }
            ConstraintState::Inactive => {
                // Keep inactive variables strictly inside their bounds so entering S is smooth.
                if lay.has_x_lo[j] && step.dx[j] < 0.0 {
                    let gap = (x[j] - lay.x_lo[j]).max(0.0);
                    a_pr = a_pr.min(-tau * gap / step.dx[j]);
                }
                if lay.has_x_hi[j] && step.dx[j] > 0.0 {
                    let gap = (lay.x_hi[j] - x[j]).max(0.0);
                    a_pr = a_pr.min(tau * gap / step.dx[j]);
                }
            }
            ConstraintState::ActiveLower | ConstraintState::ActiveUpper => {}
        }
    }
    for &r in &lay.ineq_rows {
        if ineq_st[r] == ConstraintState::SemiActive {
            if lay.has_c_lo[r] {
                if step.ds[r] < 0.0 {
                    a_pr = a_pr.min(-tau * (s[r] - lay.c_lo[r]) / step.ds[r]);
                }
                if step.dvsl[r] < 0.0 {
                    a_du = a_du.min(-tau * vsl[r] / step.dvsl[r]);
                }
            }
            if lay.has_c_hi[r] {
                if step.ds[r] > 0.0 {
                    a_pr = a_pr.min(tau * (lay.c_hi[r] - s[r]) / step.ds[r]);
                }
                if step.dvsu[r] < 0.0 {
                    a_du = a_du.min(-tau * vsu[r] / step.dvsu[r]);
                }
            }
        }
    }
    (a_pr.clamp(0.0, 1.0), a_du.clamp(0.0, 1.0))
}

#[derive(Clone, Debug, PartialEq)]
enum ExitSA {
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
    TinyStep { feasible: bool },
}

struct HookSA<'f> {
    theta_r: f64,
    filter: &'f Filter,
    mu: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
    vl_init: Vec<f64>,
    vu_init: Vec<f64>,
}

struct CtxSA {
    start: Instant,
    iter: usize,
    log: Vec<IterationRecord>,
    restorations: usize,
    stats: ActiveSetStats,
    halley_stats: HigherOrderStats,
}

struct AcceptedHoSA {
    xt: Vec<f64>,
    st: Vec<f64>,
    ftype: bool,
    et: EvalSA,
    alpha: f64,
    a_du: f64,
    step_h: StepSA,
}

/// Analytically condensed third-order Chebyshev / Rational Halley step on the reduced
/// semi-active KKT system `(\mathcal{F}, \mathcal{R})`, reusing the already-factored condensed
/// KKT matrix `cache.kkt` (one extra backsolve, zero extra factorizations).
#[allow(clippy::too_many_arguments)]
fn try_higher_order_sa(
    nlp: &mut dyn Nlp,
    lay: &SemiLayout,
    cache: &SemiKktCache,
    x: &[f64],
    s: &[f64],
    lambda: &[f64],
    vl: &[f64],
    vu: &[f64],
    vsl: &[f64],
    vsu: &[f64],
    var_st: &[ConstraintState],
    ineq_st: &[ConstraintState],
    c_diag_full: &[f64],
    step: &StepSA,
    a_max: f64,
    mu: f64,
    tau: f64,
    rf: Ref,
    filter: &Filter,
    opts: &SolveOptions,
    is_qp: bool,
    ho_gate: &mut GateState,
    ctx: &mut CtxSA,
) -> Option<AcceptedHoSA> {
    let kkt = cache.kkt.as_ref()?;
    let n_p = lay.n_p();
    let m = lay.m_total;
    let n_f = cache.free_vars.len();
    let m_r = cache.inc_rows.len();
    let dim = n_f + m_r;
    if dim == 0 || n_f == 0 {
        return None;
    }

    ctx.halley_stats.attempted += 1;

    let mut c_dd = vec![0.0; m];
    let mut tvvp = vec![0.0; lay.n_total];
    // For LPs and QPs, objective and constraint third/second-constraint derivatives are
    // identically zero: skip the third-order AD sweep and apply only the exact barrier
    // complementarity corrector (Mehrotra's second-order corrector) at zero AD cost.
    if !is_qp {
        let z_cur = lay.build_z(x, Some(s));
        let dz_n = lay.build_z(&step.dx, Some(&step.ds));
        let ok = matches!(
            nlp.third_order_directional(&z_cur, 1.0, lambda, &dz_n, &step.dl, &mut c_dd, &mut tvvp),
            Some(Ok(()))
        );
        if !ok || c_dd.iter().any(|v| !v.is_finite()) || tvvp.iter().any(|v| !v.is_finite()) {
            ho_gate.record_rejected();
            return None;
        }
    }

    // Analytically condensed Chebyshev RHS on `(free_vars, inc_rows)`:
    // - Primal block `j ∈ F`: `-½ tvvp_j − 1_{j∈S_x} (Δx_j Δv_L / (x_j − l_j) + Δx_j Δv_U / (u_j − x_j))`
    // - Row block `r ∈ R`: `-½ c_dd_r − 1_{r∈S_c} Σ_{s,r}^{-1} (Δs_r Δv_{s,L} / (s_r − c_L) + Δs_r Δv_{s,U} / (c_U − s_r))`
    let mut corr = vec![0.0; dim];
    for (fi, &j) in cache.free_vars.iter().enumerate() {
        let mut r = -0.5 * tvvp[lay.primal_vars[j]];
        if var_st[j] == ConstraintState::SemiActive {
            if lay.has_x_lo[j] {
                r -= (step.dx[j] * step.dvl[j]) / (x[j] - lay.x_lo[j]);
            }
            if lay.has_x_hi[j] {
                r -= (step.dx[j] * step.dvu[j]) / (lay.x_hi[j] - x[j]);
            }
        }
        corr[fi] = r;
    }
    let mut gamma_s = vec![0.0; m];
    for (ri, &r) in cache.inc_rows.iter().enumerate() {
        let mut rc = -0.5 * c_dd[r];
        if lay.slack_of_row[r].is_some() && ineq_st[r] == ConstraintState::SemiActive {
            let mut g = 0.0;
            if lay.has_c_lo[r] {
                g += (step.ds[r] * step.dvsl[r]) / (s[r] - lay.c_lo[r]);
            }
            if lay.has_c_hi[r] {
                g += (step.ds[r] * step.dvsu[r]) / (lay.c_hi[r] - s[r]);
            }
            gamma_s[r] = g;
            rc -= c_diag_full[r] * g;
        }
        corr[n_f + ri] = rc;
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

    // Recover condensed slack and bound-multiplier Chebyshev corrections.
    let mut dx_c = vec![0.0; n_p];
    for (fi, &j) in cache.free_vars.iter().enumerate() {
        dx_c[j] = corr[fi];
    }
    let mut dl_c = vec![0.0; m];
    for (ri, &r) in cache.inc_rows.iter().enumerate() {
        dl_c[r] = corr[n_f + ri];
    }
    let mut dvl_c = vec![0.0; n_p];
    let mut dvu_c = vec![0.0; n_p];
    for &j in &cache.free_vars {
        if var_st[j] != ConstraintState::SemiActive {
            continue;
        }
        if lay.has_x_lo[j] {
            let gap = x[j] - lay.x_lo[j];
            dvl_c[j] = -(vl[j] * dx_c[j] + step.dx[j] * step.dvl[j]) / gap;
        }
        if lay.has_x_hi[j] {
            let gap = lay.x_hi[j] - x[j];
            dvu_c[j] = (vu[j] * dx_c[j] + step.dx[j] * step.dvu[j]) / gap;
        }
    }
    let mut ds_c = vec![0.0; m];
    let mut dvsl_c = vec![0.0; m];
    let mut dvsu_c = vec![0.0; m];
    for &r in &cache.inc_rows {
        if lay.slack_of_row[r].is_some() && ineq_st[r] == ConstraintState::SemiActive {
            let dsr = c_diag_full[r] * (dl_c[r] - gamma_s[r]);
            ds_c[r] = dsr;
            if lay.has_c_lo[r] {
                let gap = s[r] - lay.c_lo[r];
                dvsl_c[r] = -(vsl[r] * dsr + step.ds[r] * step.dvsl[r]) / gap;
            }
            if lay.has_c_hi[r] {
                let gap = lay.c_hi[r] - s[r];
                dvsu_c[r] = (vsu[r] * dsr + step.ds[r] * step.dvsu[r]) / gap;
            }
        }
    }

    // Rational Halley scalar damping β = 1 / (1 − ρ) on `(dx, ds)` (β = 1 for Chebyshev).
    let mut n_dot_c = 0.0f64;
    let mut n_dot_n = 0.0f64;
    let mut c_dot_c = 0.0f64;
    for &j in &cache.free_vars {
        let sc = 1.0 + x[j].abs();
        let w = 1.0 / (sc * sc);
        n_dot_c += w * step.dx[j] * dx_c[j];
        n_dot_n += w * step.dx[j] * step.dx[j];
        c_dot_c += w * dx_c[j] * dx_c[j];
    }
    for &r in &cache.inc_rows {
        if lay.slack_of_row[r].is_some() && ineq_st[r] == ConstraintState::SemiActive {
            let sc = 1.0 + s[r].abs();
            let w = 1.0 / (sc * sc);
            n_dot_c += w * step.ds[r] * ds_c[r];
            n_dot_n += w * step.ds[r] * step.ds[r];
            c_dot_c += w * ds_c[r] * ds_c[r];
        }
    }
    if n_dot_n <= 1e-30 {
        ho_gate.record_rejected();
        return None;
    }
    let beta = match opts.step_method {
        StepMethod::Chebyshev => 1.0,
        StepMethod::Halley | StepMethod::HalleyShamanskii | StepMethod::FullHalley => {
            let rho = (n_dot_c / n_dot_n).clamp(-10.0, 0.5);
            1.0 / (1.0 - rho)
        }
        StepMethod::Newton => return None,
    };
    let corr_ratio = beta.abs() * (c_dot_c / n_dot_n).sqrt();
    if !corr_ratio.is_finite() || corr_ratio > GateState::max_ratio(opts.higher_order_gate) {
        ho_gate.record_rejected();
        return None;
    }

    let step_h = StepSA {
        dx: step
            .dx
            .iter()
            .zip(&dx_c)
            .map(|(a, b)| a + beta * b)
            .collect(),
        ds: step
            .ds
            .iter()
            .zip(&ds_c)
            .map(|(a, b)| a + beta * b)
            .collect(),
        dl: step
            .dl
            .iter()
            .zip(&dl_c)
            .map(|(a, b)| a + beta * b)
            .collect(),
        dvl: step
            .dvl
            .iter()
            .zip(&dvl_c)
            .map(|(a, b)| a + beta * b)
            .collect(),
        dvu: step
            .dvu
            .iter()
            .zip(&dvu_c)
            .map(|(a, b)| a + beta * b)
            .collect(),
        dvsl: step
            .dvsl
            .iter()
            .zip(&dvsl_c)
            .map(|(a, b)| a + beta * b)
            .collect(),
        dvsu: step
            .dvsu
            .iter()
            .zip(&dvsu_c)
            .map(|(a, b)| a + beta * b)
            .collect(),
    };
    if !step_h.dx.iter().all(|v| v.is_finite())
        || !step_h.ds.iter().all(|v| v.is_finite())
        || !step_h.dl.iter().all(|v| v.is_finite())
        || !step_h.dvl.iter().all(|v| v.is_finite())
        || !step_h.dvu.iter().all(|v| v.is_finite())
        || !step_h.dvsl.iter().all(|v| v.is_finite())
        || !step_h.dvsu.iter().all(|v| v.is_finite())
    {
        ho_gate.record_rejected();
        return None;
    }

    let (a_h, a_du_h) =
        fraction_to_boundary_sa(lay, x, s, vl, vu, vsl, vsu, var_st, ineq_st, &step_h, tau);
    if !a_h.is_finite() || a_h < 0.5 * a_max || !a_du_h.is_finite() {
        ho_gate.record_rejected();
        return None;
    }

    let xt: Vec<f64> = x.iter().zip(&step_h.dx).map(|(a, b)| a + a_h * b).collect();
    let mut st: Vec<f64> = s.iter().zip(&step_h.ds).map(|(a, b)| a + a_h * b).collect();
    let Some((ft, ct)) = trial_sa(nlp, lay, &xt) else {
        ho_gate.record_rejected();
        return None;
    };

    // Guard omitted inactive inequalities from being crossed by the higher-order step.
    for &r in &lay.ineq_rows {
        if ineq_st[r] == ConstraintState::Inactive {
            let v_lo = if lay.has_c_lo[r] {
                (lay.c_lo[r] - ct[r]).max(0.0)
            } else {
                0.0
            };
            let v_hi = if lay.has_c_hi[r] {
                (ct[r] - lay.c_hi[r]).max(0.0)
            } else {
                0.0
            };
            if v_lo.max(v_hi) > 1e-2 * (1.0 + rf.theta) {
                ho_gate.record_rejected();
                return None;
            }
        }
    }

    let th = theta_l1_sa(lay, &ct, &st, ineq_st);
    let ph = barrier_sa(lay, &xt, &st, ft, var_st, ineq_st, mu);
    let Some(ftype) = rf.accept(a_h, th, ph, filter) else {
        ho_gate.record_rejected();
        return None;
    };
    let Ok(et) = eval_sa(nlp, lay, &xt) else {
        ho_gate.record_rejected();
        return None;
    };
    for &r in &lay.ineq_rows {
        if ineq_st[r] == ConstraintState::Inactive {
            st[r] = et.c_val[r];
        }
    }

    ctx.halley_stats.accepted += 1;
    ho_gate.record_accepted();
    Some(AcceptedHoSA {
        xt,
        st,
        ftype,
        et,
        alpha: a_h,
        a_du: a_du_h,
        step_h,
    })
}

#[derive(Clone)]
struct OutSA {
    x: Vec<f64>,
    c_val: Vec<f64>,
    lambda: Vec<f64>,
    vl: Vec<f64>,
    vu: Vec<f64>,
    exit: ExitSA,
    scaled_error: f64,
    inf_du: f64,
    compl: f64,
    active_count: usize,
    semi_active_count: usize,
    acceptable: Option<Box<OutSA>>,
}

impl OutSA {
    fn or_acceptable(mut self) -> OutSA {
        let failed = matches!(
            self.exit,
            ExitSA::LineSearchFailed
                | ExitSA::RegularizationFailed
                | ExitSA::Diverged
                | ExitSA::LinearSolverFailed(_)
                | ExitSA::RestorationFailed
                | ExitSA::TinyStep { feasible: false }
        );
        match self.acceptable.take() {
            Some(mut a) if failed => {
                a.exit = ExitSA::Acceptable;
                *a
            }
            _ => self,
        }
    }
}

struct WatchdogSA {
    x: Vec<f64>,
    s: Vec<f64>,
    lambda: Vec<f64>,
    vl: Vec<f64>,
    vu: Vec<f64>,
    vsl: Vec<f64>,
    vsu: Vec<f64>,
    var_st: Vec<ConstraintState>,
    ineq_st: Vec<ConstraintState>,
    filter: Filter,
    r: Ref,
    alpha: f64,
    left: usize,
}

/// Core hybrid semi-active-set primal-dual filter loop.
fn run_semi_active(
    nlp: &mut dyn Nlp,
    mut x: Vec<f64>,
    opts: &SolveOptions,
    ctx: &mut CtxSA,
    hook: Option<&HookSA<'_>>,
) -> Result<OutSA, ModelError> {
    let resto = hook.is_some();
    let sa_opts = &opts.semi_active;
    let is_qp = !resto && nlp.is_qp();
    let nb_bfgs = nlp.bfgs_dim();

    let (hess_struct, mut hess_state) = match opts.hessian_approximation {
        HessianApproximation::Exact => {
            let hs = nlp.hessian_structure().to_vec();
            let hv = vec![0.0; hs.len()];
            let hv_next = hv.clone();
            (hs, HessianStateSA::Exact { hv, hv_next })
        }
        HessianApproximation::Bfgs => {
            let hs = DenseBfgs::lower_triangle_structure(nb_bfgs);
            let hv = vec![0.0; hs.len()];
            (
                hs,
                HessianStateSA::DenseBfgs {
                    bfgs: DenseBfgs::new(nb_bfgs),
                    hv,
                },
            )
        }
        HessianApproximation::LimitedMemory { history } => (
            Vec::new(),
            HessianStateSA::Lbfgs {
                lbfgs: CompactLbfgs::new(nb_bfgs, history),
            },
        ),
    };

    let lay = SemiLayout::new(nlp, &hess_struct, opts.linear_solver);
    let n_p = lay.n_p();
    let m = lay.m_total;
    let m_eq = m - lay.ineq_rows.len();

    let nb_total = lay.has_x_lo.iter().filter(|&&b| b).count()
        + lay.has_x_hi.iter().filter(|&&b| b).count()
        + lay
            .ineq_rows
            .iter()
            .map(|&r| usize::from(lay.has_c_lo[r]) + usize::from(lay.has_c_hi[r]))
            .sum::<usize>();

    // ---- Iteration-0 evaluation & active-set pre-identification ----
    // Evaluate at the untouched (bound-clamped) start first so already-active bounds (e.g. B&B
    // child nodes, box QPs, warm starts) can be identified at iteration 0 instead of being
    // pushed away into the barrier. Fall back to W&B §3.6 interior push if a bound causes a
    // domain error (e.g. `log(0)`).
    let (k1_base, k2_base) = if opts.warm_start_mu.is_some() && !resto {
        (1e-9, 1e-9)
    } else {
        (KAPPA_1, KAPPA_2)
    };
    let mut var_st = vec![ConstraintState::Inactive; n_p];
    let mut ineq_st = vec![ConstraintState::Inactive; m];
    let mut s = vec![0.0; m];
    let mut vl = vec![0.0; n_p];
    let mut vu = vec![0.0; n_p];
    let mut vsl = vec![0.0; m];
    let mut vsu = vec![0.0; m];
    let mut lambda = vec![0.0; m];
    let mut cache = SemiKktCache::new(
        opts.linear_solver,
        matches!(hess_state, HessianStateSA::Lbfgs { .. }),
    );
    let mut mu = opts.warm_start_mu.unwrap_or(MU0);

    // Push initial primal variables strictly inside their bounds (exact W&B §3.6 push).
    // Fast LP/QP/box-QP starts were already attempted by Phase 0 above, so any problem reaching
    // the condensed-slack barrier loop benefits from full interior-point globalization.
    if !resto {
        for j in 0..n_p {
            x[j] = push_strictly_inside(x[j], lay.x_lo[j], lay.x_hi[j], k1_base, k2_base);
        }
    }
    let mut e = eval_sa(nlp, &lay, &x)?;

    for &r in &lay.ineq_rows {
        s[r] = push_strictly_inside(e.c_val[r], lay.c_lo[r], lay.c_hi[r], k1_base, k2_base);
    }

    let init_band = (sa_opts.enter_tol * 100.0).max(1.0);
    for j in 0..n_p {
        if lay.has_x_lo[j] || lay.has_x_hi[j] {
            var_st[j] = ConstraintState::SemiActive;
        }
    }
    for &r in &lay.ineq_rows {
        if !lay.has_c_lo[r] && !lay.has_c_hi[r] {
            ineq_st[r] = ConstraintState::Inactive;
        } else if resto || !sa_opts.init_inactive {
            ineq_st[r] = ConstraintState::SemiActive;
        } else {
            let near_lo = lay.has_c_lo[r]
                && (e.c_val[r] - lay.c_lo[r]) <= init_band * lay.c_lo[r].abs().max(1.0);
            let near_hi = lay.has_c_hi[r]
                && (lay.c_hi[r] - e.c_val[r]) <= init_band * lay.c_hi[r].abs().max(1.0);
            ineq_st[r] = if near_lo || near_hi {
                ConstraintState::SemiActive
            } else {
                ConstraintState::Inactive
            };
        }
    }

    // Initialize multipliers on SemiActive sides (W&B §3.6), or `mu / x` on restoration
    // slacks `(p, n)` matching W&B §3.3.
    let n_in_resto = if resto && n_p >= 2 * m {
        n_p - 2 * m
    } else {
        n_p
    };
    for j in 0..n_p {
        if var_st[j] == ConstraintState::SemiActive {
            if let Some(h) = hook {
                if j < h.vl_init.len() {
                    if lay.has_x_lo[j] {
                        vl[j] = h.vl_init[j];
                    }
                    if lay.has_x_hi[j] {
                        vu[j] = h.vu_init[j];
                    }
                    continue;
                }
            }
            if lay.has_x_lo[j] {
                vl[j] = if resto && j >= n_in_resto {
                    mu / (x[j] - lay.x_lo[j])
                } else {
                    1.0
                };
            }
            if lay.has_x_hi[j] {
                vu[j] = 1.0;
            }
        }
    }
    for &r in &lay.ineq_rows {
        if ineq_st[r] == ConstraintState::SemiActive {
            if lay.has_c_lo[r] {
                vsl[r] = 1.0;
            }
            if lay.has_c_hi[r] {
                vsu[r] = 1.0;
            }
            lambda[r] = vsu[r] - vsl[r];
        }
    }

    // Least-squares initial multiplier estimate for equality rows only (preserving exact
    // slack dual stationarity `-lambda[r] - vsl[r] + vsu[r] = 0` on semi-active inequalities,
    // and skipping the factorization completely when `m_eq == 0`).
    if !resto && m_eq > 0 && cache.prepare(&lay, &var_st, &ineq_st).is_ok() {
        let n_f = cache.free_vars.len();
        let m_r = cache.inc_rows.len();
        if n_f > 0 && m_r > 0 {
            let sig_one = vec![1.0; n_f];
            let cd_zero = vec![0.0; m_r];
            let hv_zero = vec![0.0; hess_struct.len()];
            let fac_ok = if cache.is_lbfgs {
                cache.factor(
                    &HessianStateSA::Lbfgs {
                        lbfgs: CompactLbfgs::new(0, 1),
                    },
                    None,
                    &sig_one,
                    &e.jv,
                    &cd_zero,
                    0.0,
                    1e-10,
                )
            } else {
                cache.factor(
                    &HessianStateSA::Exact {
                        hv: hv_zero,
                        hv_next: Vec::new(),
                    },
                    None,
                    &sig_one,
                    &e.jv,
                    &cd_zero,
                    0.0,
                    1e-10,
                )
            };
            if let Ok(inr) = fac_ok {
                if inr.positive == n_f && inr.negative == m_r && inr.zero == 0 {
                    let mut rhs = vec![0.0; n_f + m_r];
                    for (fi, &j) in cache.free_vars.iter().enumerate() {
                        rhs[fi] = -(e.grad[j] - vl[j] + vu[j]);
                    }
                    if let Some(kkt) = cache.kkt.as_ref() {
                        if kkt.solve(&mut rhs).is_ok()
                            && rhs[n_f..]
                                .iter()
                                .all(|v| v.is_finite() && v.abs() <= LAMBDA_MAX)
                        {
                            for (ri, &r) in cache.inc_rows.iter().enumerate() {
                                if lay.slack_of_row[r].is_none() {
                                    lambda[r] = rhs[n_f + ri];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut var_switches = vec![0usize; n_p];
    let mut ineq_switches = vec![0usize; m];
    let mut var_inact_streak = vec![0usize; n_p];
    let mut ineq_inact_streak = vec![0usize; m];
    let mut prev_x_gap_lo = vec![f64::INFINITY; n_p];
    let mut prev_x_gap_hi = vec![f64::INFINITY; n_p];
    let mut prev_c_gap_lo = vec![f64::INFINITY; m];
    let mut prev_c_gap_hi = vec![f64::INFINITY; m];

    let theta0 = theta_l1_sa(&lay, &e.c_val, &s, &ineq_st);
    let theta_min = 1e-4 * theta0.max(1.0);
    let mut filter = Filter {
        entries: Vec::new(),
        theta_max: 1e4 * theta0.max(1.0),
    };

    let adaptive = !resto && nb_total > 0 && opts.mu_strategy != MuStrategy::Monotone;
    let mut free_mu = adaptive;
    let mut mu_max = f64::INFINITY;
    let mut mu_filter: Vec<(f64, f64)> = Vec::new();
    let mut partition_frozen = false;
    let mut stagnation_count = 0usize;

    let mut delta_w_last = 0.0f64;
    let mut last = (0.0, 0.0, 0usize, 0.0);
    let mut last_ho = false;
    let mut ho_gate = GateState::default();
    let mut local_iter = 0usize;
    let mut shortened = 0usize;
    let mut watchdog: Option<WatchdogSA> = None;
    let mut force_ls = false;
    let mut tiny_last = false;
    let mut acc_count = 0usize;
    let mut acc_point: Option<Box<OutSA>> = None;

    loop {
        // ---- Full unscaled KKT optimality error across ALL variables and constraints ----
        let jt_l = lay.jt_mul(&e.jv, &lambda);
        let mut inf_du = 0.0f64;
        for j in 0..n_p {
            let g_tot = e.grad[j] + jt_l[j];
            let du = match var_st[j] {
                ConstraintState::ActiveLower => {
                    // Exact stationarity holds iff `g_tot >= 0` (so `vl = g_tot >= 0`).
                    if g_tot >= 0.0 {
                        0.0
                    } else {
                        -g_tot
                    }
                }
                ConstraintState::ActiveUpper => {
                    if g_tot <= 0.0 {
                        0.0
                    } else {
                        g_tot
                    }
                }
                ConstraintState::SemiActive => (g_tot - vl[j] + vu[j]).abs(),
                ConstraintState::Inactive => g_tot.abs(),
            };
            inf_du = inf_du.max(du);
        }
        // Check dual sign feasibility on active inequalities and slack stationarity on semi-active.
        for &r in &lay.ineq_rows {
            match ineq_st[r] {
                ConstraintState::ActiveLower => {
                    if lambda[r] > 0.0 {
                        inf_du = inf_du.max(lambda[r]);
                    }
                }
                ConstraintState::ActiveUpper => {
                    if lambda[r] < 0.0 {
                        inf_du = inf_du.max(-lambda[r]);
                    }
                }
                ConstraintState::SemiActive => {
                    inf_du = inf_du.max((-lambda[r] - vsl[r] + vsu[r]).abs());
                }
                ConstraintState::Inactive => {}
            }
        }

        let inf_pr = inf_pr_sa(&lay, &x, &e.c_val, &s, &ineq_st);

        let mut c0 = 0.0f64;
        let mut c_mu = 0.0f64;
        let mut vsum = 0.0f64;
        let mut nb_semi = 0usize;
        for j in 0..n_p {
            match var_st[j] {
                ConstraintState::SemiActive => {
                    if lay.has_x_lo[j] {
                        let p = (x[j] - lay.x_lo[j]) * vl[j];
                        c0 = c0.max(p.abs());
                        c_mu = c_mu.max((p - mu).abs());
                        vsum += vl[j].abs();
                        nb_semi += 1;
                    }
                    if lay.has_x_hi[j] {
                        let p = (lay.x_hi[j] - x[j]) * vu[j];
                        c0 = c0.max(p.abs());
                        c_mu = c_mu.max((p - mu).abs());
                        vsum += vu[j].abs();
                        nb_semi += 1;
                    }
                }
                ConstraintState::ActiveLower => {
                    let v = (e.grad[j] + jt_l[j]).max(0.0);
                    vl[j] = v;
                    vu[j] = 0.0;
                    c0 = c0.max(((x[j] - lay.x_lo[j]).abs() * v).abs());
                    vsum += v;
                }
                ConstraintState::ActiveUpper => {
                    let v = (-(e.grad[j] + jt_l[j])).max(0.0);
                    vu[j] = v;
                    vl[j] = 0.0;
                    c0 = c0.max(((lay.x_hi[j] - x[j]).abs() * v).abs());
                    vsum += v;
                }
                ConstraintState::Inactive => {}
            }
        }
        for &r in &lay.ineq_rows {
            match ineq_st[r] {
                ConstraintState::SemiActive => {
                    if lay.has_c_lo[r] {
                        let p = (s[r] - lay.c_lo[r]) * vsl[r];
                        c0 = c0.max(p.abs());
                        c_mu = c_mu.max((p - mu).abs());
                        vsum += vsl[r].abs();
                        nb_semi += 1;
                    }
                    if lay.has_c_hi[r] {
                        let p = (lay.c_hi[r] - s[r]) * vsu[r];
                        c0 = c0.max(p.abs());
                        c_mu = c_mu.max((p - mu).abs());
                        vsum += vsu[r].abs();
                        nb_semi += 1;
                    }
                }
                ConstraintState::ActiveLower => {
                    let v = (-lambda[r]).max(0.0);
                    c0 = c0.max(((e.c_val[r] - lay.c_lo[r]).abs() * v).abs());
                    vsum += v;
                }
                ConstraintState::ActiveUpper => {
                    let v = lambda[r].max(0.0);
                    c0 = c0.max(((lay.c_hi[r] - e.c_val[r]).abs() * v).abs());
                    vsum += v;
                }
                ConstraintState::Inactive => {}
            }
        }

        let lsum: f64 = lambda.iter().map(|v| v.abs()).sum();
        let s_d = S_MAX.max((lsum + vsum) / ((m + nb_total).max(1) as f64)) / S_MAX;
        let s_c = S_MAX.max(vsum / (nb_total.max(1) as f64)) / S_MAX;
        let os = nlp.objective_scale();
        let e0 = (inf_du / os / s_d).max(inf_pr).max(c0 / os / s_c);
        let nlp_err = (inf_du / s_d).max(inf_pr).max(c0 / s_c);

        // Barrier-problem error `e_mu` over semi-active + active/equality residuals.
        let mut inf_du_mu = inf_du;
        if nb_semi > 0 && mu > 0.0 {
            for j in 0..n_p {
                if var_st[j] == ConstraintState::SemiActive {
                    let g_tot =
                        e.grad[j] + jt_l[j] - vl[j] + vu[j] + damping(lay.x_lo[j], lay.x_hi[j], mu);
                    inf_du_mu = inf_du_mu.max(g_tot.abs());
                }
            }
            for &r in &lay.ineq_rows {
                if ineq_st[r] == ConstraintState::SemiActive {
                    let g_s = -lambda[r] - vsl[r] + vsu[r] + damping(lay.c_lo[r], lay.c_hi[r], mu);
                    inf_du_mu = inf_du_mu.max(g_s.abs());
                }
            }
        }
        let e_mu = (inf_du_mu / s_d).max(inf_pr).max(c_mu / s_c);

        let active_count = var_st
            .iter()
            .filter(|&&st| {
                matches!(
                    st,
                    ConstraintState::ActiveLower | ConstraintState::ActiveUpper
                )
            })
            .count()
            + lay
                .ineq_rows
                .iter()
                .filter(|&&r| {
                    matches!(
                        ineq_st[r],
                        ConstraintState::ActiveLower | ConstraintState::ActiveUpper
                    )
                })
                .count();
        let semi_active_count = var_st
            .iter()
            .filter(|&&st| st == ConstraintState::SemiActive)
            .count()
            + lay
                .ineq_rows
                .iter()
                .filter(|&&r| ineq_st[r] == ConstraintState::SemiActive)
                .count();

        if opts.log {
            ctx.log.push(IterationRecord {
                iter: ctx.iter,
                objective: e.f,
                inf_pr,
                inf_du,
                mu: if nb_semi > 0 { mu } else { 0.0 },
                delta_w: last.3,
                alpha_pr: last.0,
                alpha_du: last.1,
                ls_trials: last.2,
                restoration: resto,
                higher_order: last_ho,
            });
        }

        macro_rules! out {
            ($exit:expr) => {{
                ctx.stats.symbolic_rebuilds += cache.symbolic_rebuilds;
                OutSA {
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
                    semi_active_count,
                    acceptable: acc_point.clone(),
                }
            }};
        }

        // ---- restoration exit check ----
        if let Some(h) = hook {
            if local_iter > 0 {
                let z_cur = lay.build_z(&x, Some(&s));
                if let Some(Ok((fi, gi))) = nlp.inner_point(&z_cur) {
                    let th: f64 = gi.iter().map(|v| v.abs()).sum();
                    let mut ph = fi;
                    for (k, &zk) in z_cur.iter().enumerate() {
                        if k < h.lo.len() && h.lo[k].is_finite() {
                            let gap = zk - h.lo[k];
                            if gap <= 0.0 {
                                ph = f64::INFINITY;
                                break;
                            }
                            ph -= h.mu * gap.ln();
                        }
                        if k < h.hi.len() && h.hi[k].is_finite() {
                            let gap = h.hi[k] - zk;
                            if gap <= 0.0 {
                                ph = f64::INFINITY;
                                break;
                            }
                            ph -= h.mu * gap.ln();
                        }
                    }
                    if th <= KAPPA_RESTO * h.theta_r && h.filter.acceptable(th, ph) {
                        return Ok(out!(ExitSA::Returned));
                    }
                }
            }
        }

        if e0 <= opts.tol {
            return Ok(out!(ExitSA::Converged));
        }

        if !resto {
            let near = inf_pr <= ACCEPTABLE_CONSTR_VIOL && c0 / os <= ACCEPTABLE_COMPL;
            if near && e0 <= ACCEPTABLE_TOL.max(opts.tol) {
                acc_count += 1;
                if acc_count >= ACCEPTABLE_ITER {
                    acc_point = None;
                    return Ok(out!(ExitSA::Acceptable));
                }
            } else {
                acc_count = 0;
            }
            if near && e0 <= (ACCEPTABLE_FALLBACK_FACTOR * opts.tol).max(ACCEPTABLE_TOL) {
                acc_point = None;
                acc_point = Some(Box::new(out!(ExitSA::Acceptable)));
            }
        }

        if ctx.iter >= opts.max_iter {
            return Ok(out!(ExitSA::MaxIterations));
        }
        if ctx.start.elapsed().as_secs_f64() > opts.max_time {
            return Ok(out!(ExitSA::TimeLimit));
        }
        if inf_norm(&x) > DIVERGE {
            return Ok(out!(ExitSA::Diverged));
        }

        // ---- Partition update (after iter 0, not inside restoration) ----
        // Transitions:
        //   1. I -> S (or I -> A in pure active-set mode): if inactive constraint is violated or
        //      within `enter_tol`.
        //   2. A -> I (pure active-set drop when `nb_semi == 0`, low switches, and feasible) or
        //      A -> S (barrier release on cycling / general NLP): if active multiplier violates
        //      dual sign (`< -rel_tol`).
        //   3. S -> A: starting at iter 1 using primal-dual ratio + Tapia shrinking OR affine
        //      predictor binding, allowing exact vertices (`n_free >= m_hard`).
        //   4. S -> I: box-aware interior margin + tiny dual, batched on large sparse problems to
        //      avoid one-by-one symbolic refactorizations.
        let mut part_changed = false;
        let mut x_changed = false;
        if !resto && local_iter > 0 {
            let release_tol = (opts.tol * 1e-1).max(1e-8) * (1.0 + inf_norm(&e.grad));
            let mut n_free_cur = var_st
                .iter()
                .filter(|&&st| {
                    matches!(st, ConstraintState::SemiActive | ConstraintState::Inactive)
                })
                .count();
            let mut m_hard_cur = m_eq
                + lay
                    .ineq_rows
                    .iter()
                    .filter(|&&r| {
                        matches!(
                            ineq_st[r],
                            ConstraintState::ActiveLower | ConstraintState::ActiveUpper
                        )
                    })
                    .count();
            let nb_semi_pre = var_st
                .iter()
                .filter(|&&st| st == ConstraintState::SemiActive)
                .count()
                + lay
                    .ineq_rows
                    .iter()
                    .filter(|&&r| ineq_st[r] == ConstraintState::SemiActive)
                    .count();
            let pure_as_mode = nb_semi_pre == 0;

            // 1. I -> S (or direct I -> A in pure active-set mode when a step landed right on a
            //    bound with outward gradient). Always active even if `partition_frozen`.
            for j in 0..n_p {
                if var_st[j] != ConstraintState::Inactive || (!lay.has_x_lo[j] && !lay.has_x_hi[j])
                {
                    continue;
                }
                let lo_scale = lay.x_lo[j].abs().max(1.0);
                let hi_scale = lay.x_hi[j].abs().max(1.0);
                let g_tot = e.grad[j] + jt_l[j];
                if pure_as_mode {
                    // In pure active-set mode (`mu == 0`), snap directly to Active when sitting
                    // right on the bound with outward reduced gradient; only pull into SemiActive
                    // if cycling or over-constrained.
                    let hit_lo = lay.has_x_lo[j] && (x[j] - lay.x_lo[j]) <= 1e-10 * lo_scale;
                    let hit_hi = lay.has_x_hi[j] && (lay.x_hi[j] - x[j]) <= 1e-10 * hi_scale;
                    if hit_lo
                        && g_tot >= -release_tol
                        && n_free_cur > m_hard_cur
                        && var_switches[j] < sa_opts.max_switches
                    {
                        if x[j] != lay.x_lo[j] {
                            x[j] = lay.x_lo[j];
                            x_changed = true;
                        }
                        var_st[j] = ConstraintState::ActiveLower;
                        vl[j] = g_tot.max(0.0);
                        vu[j] = 0.0;
                        var_switches[j] += 1;
                        n_free_cur -= 1;
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                        continue;
                    }
                    if hit_hi
                        && -g_tot >= -release_tol
                        && n_free_cur > m_hard_cur
                        && var_switches[j] < sa_opts.max_switches
                    {
                        if x[j] != lay.x_hi[j] {
                            x[j] = lay.x_hi[j];
                            x_changed = true;
                        }
                        var_st[j] = ConstraintState::ActiveUpper;
                        vu[j] = (-g_tot).max(0.0);
                        vl[j] = 0.0;
                        var_switches[j] += 1;
                        n_free_cur -= 1;
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                        continue;
                    }
                    if !hit_lo && !hit_hi {
                        continue;
                    }
                }
                let near_lo =
                    lay.has_x_lo[j] && (x[j] - lay.x_lo[j]) <= sa_opts.enter_tol * lo_scale;
                let near_hi =
                    lay.has_x_hi[j] && (lay.x_hi[j] - x[j]) <= sa_opts.enter_tol * hi_scale;
                if near_lo || near_hi {
                    let x_new = push_strictly_inside(x[j], lay.x_lo[j], lay.x_hi[j], 1e-6, 1e-6);
                    if x_new != x[j] {
                        x[j] = x_new;
                        x_changed = true;
                    }
                    var_st[j] = ConstraintState::SemiActive;
                    let mu_init = mu.max(1e-4);
                    if lay.has_x_lo[j] {
                        vl[j] = (mu_init / (x[j] - lay.x_lo[j])).clamp(1e-4, BOUND_MULT_RESET);
                    }
                    if lay.has_x_hi[j] {
                        vu[j] = (mu_init / (lay.x_hi[j] - x[j])).clamp(1e-4, BOUND_MULT_RESET);
                    }
                    if mu <= 0.0 {
                        mu = mu_init;
                        free_mu = adaptive;
                    }
                    var_switches[j] += 1;
                    var_inact_streak[j] = 0;
                    ctx.stats.working_set_changes += 1;
                    part_changed = true;
                }
            }
            for &r in &lay.ineq_rows {
                if ineq_st[r] != ConstraintState::Inactive || (!lay.has_c_lo[r] && !lay.has_c_hi[r])
                {
                    continue;
                }
                let lo_scale = lay.c_lo[r].abs().max(1.0);
                let hi_scale = lay.c_hi[r].abs().max(1.0);
                let near_lo =
                    lay.has_c_lo[r] && (e.c_val[r] - lay.c_lo[r]) <= sa_opts.enter_tol * lo_scale;
                let near_hi =
                    lay.has_c_hi[r] && (lay.c_hi[r] - e.c_val[r]) <= sa_opts.enter_tol * hi_scale;
                if near_lo || near_hi {
                    if pure_as_mode
                        && is_qp
                        && m_hard_cur < n_free_cur
                        && ineq_switches[r] < sa_opts.max_switches
                    {
                        if lay.has_c_lo[r] && (e.c_val[r] - lay.c_lo[r]) <= 1e-8 * lo_scale {
                            s[r] = lay.c_lo[r];
                            ineq_st[r] = ConstraintState::ActiveLower;
                            ineq_switches[r] += 1;
                            m_hard_cur += 1;
                            ctx.stats.working_set_changes += 1;
                            part_changed = true;
                            continue;
                        }
                        if lay.has_c_hi[r] && (lay.c_hi[r] - e.c_val[r]) <= 1e-8 * hi_scale {
                            s[r] = lay.c_hi[r];
                            ineq_st[r] = ConstraintState::ActiveUpper;
                            ineq_switches[r] += 1;
                            m_hard_cur += 1;
                            ctx.stats.working_set_changes += 1;
                            part_changed = true;
                            continue;
                        }
                    }
                    s[r] = push_strictly_inside(e.c_val[r], lay.c_lo[r], lay.c_hi[r], 1e-6, 1e-6);
                    ineq_st[r] = ConstraintState::SemiActive;
                    let mu_init = mu.max(1e-4);
                    if lay.has_c_lo[r] {
                        vsl[r] = (mu_init / (s[r] - lay.c_lo[r])).clamp(1e-4, BOUND_MULT_RESET);
                    }
                    if lay.has_c_hi[r] {
                        vsu[r] = (mu_init / (lay.c_hi[r] - s[r])).clamp(1e-4, BOUND_MULT_RESET);
                    }
                    lambda[r] = vsu[r] - vsl[r];
                    if mu <= 0.0 {
                        mu = mu_init;
                        free_mu = adaptive;
                    }
                    ineq_switches[r] += 1;
                    ineq_inact_streak[r] = 0;
                    ctx.stats.working_set_changes += 1;
                    part_changed = true;
                }
            }

            // 2. A -> I (direct active-set drop when in pure active-set mode with low switch count)
            //    or A -> S (barrier release — always active so wrong actives recover cleanly).
            for j in 0..n_p {
                let g_tot = e.grad[j] + jt_l[j];
                let bad_active = match var_st[j] {
                    ConstraintState::ActiveLower => g_tot < -release_tol,
                    ConstraintState::ActiveUpper => -g_tot < -release_tol,
                    _ => false,
                };
                if bad_active {
                    if pure_as_mode && (is_qp || m == 0) && inf_pr <= 1e-4 && var_switches[j] < 2 {
                        var_st[j] = ConstraintState::Inactive;
                        vl[j] = 0.0;
                        vu[j] = 0.0;
                        var_switches[j] += 1;
                        n_free_cur += 1;
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                    } else {
                        let mu_init = mu.max(1e-4);
                        let push = mu_init.sqrt().clamp(1e-6, 1e-2);
                        let x_new =
                            push_strictly_inside(x[j], lay.x_lo[j], lay.x_hi[j], push, 1e-2);
                        if x_new != x[j] {
                            x[j] = x_new;
                            x_changed = true;
                        }
                        var_st[j] = ConstraintState::SemiActive;
                        if lay.has_x_lo[j] {
                            vl[j] = (mu_init / (x[j] - lay.x_lo[j])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        if lay.has_x_hi[j] {
                            vu[j] = (mu_init / (lay.x_hi[j] - x[j])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        if mu <= 0.0 {
                            mu = mu_init;
                            free_mu = adaptive;
                        }
                        var_switches[j] += 1;
                        n_free_cur += 1;
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                    }
                }
            }
            for &r in &lay.ineq_rows {
                let bad_active = match ineq_st[r] {
                    ConstraintState::ActiveLower => -lambda[r] < -release_tol,
                    ConstraintState::ActiveUpper => lambda[r] < -release_tol,
                    _ => false,
                };
                if bad_active {
                    if pure_as_mode && is_qp && inf_pr <= 1e-4 && ineq_switches[r] < 2 {
                        ineq_st[r] = ConstraintState::Inactive;
                        lambda[r] = 0.0;
                        vsl[r] = 0.0;
                        vsu[r] = 0.0;
                        s[r] = e.c_val[r];
                        ineq_switches[r] += 1;
                        m_hard_cur = m_hard_cur.saturating_sub(1);
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                    } else {
                        let mu_init = mu.max(1e-4);
                        let push = mu_init.sqrt().clamp(1e-6, 1e-2);
                        s[r] =
                            push_strictly_inside(e.c_val[r], lay.c_lo[r], lay.c_hi[r], push, 1e-2);
                        ineq_st[r] = ConstraintState::SemiActive;
                        if lay.has_c_lo[r] {
                            vsl[r] = (mu_init / (s[r] - lay.c_lo[r])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        if lay.has_c_hi[r] {
                            vsu[r] = (mu_init / (lay.c_hi[r] - s[r])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        lambda[r] = vsu[r] - vsl[r];
                        if mu <= 0.0 {
                            mu = mu_init;
                            free_mu = adaptive;
                        }
                        ineq_switches[r] += 1;
                        m_hard_cur = m_hard_cur.saturating_sub(1);
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                    }
                }
            }

            // 3. S -> A and S -> I (when primal infeasibility is moderate and partition is not
            //    frozen). Keep conservative v5 criteria inside the barrier fallback (fast LPs/QPs
            //    are already handled by Phase 0) while batching pattern-changing switches on large
            //    sparse problems to avoid one-by-one symbolic refactorizations.
            if !partition_frozen && inf_pr <= 1.0 && local_iter >= 2 && nb_semi_pre > 0 {
                let act_tol = sa_opts.active_tol;
                let inact_tol = sa_opts.inactive_tol.max(sa_opts.enter_tol * 2.0);
                let can_promote = mu <= 1e-2 && inf_pr <= 1e-1;

                let mut cand_var_act: Vec<(usize, ConstraintState)> = Vec::new();
                let mut cand_var_inact: Vec<usize> = Vec::new();
                let mut cand_ineq_act: Vec<(usize, ConstraintState)> = Vec::new();
                let mut cand_ineq_inact: Vec<usize> = Vec::new();
                let mut n_free_sim = n_free_cur;
                let mut m_hard_sim = m_hard_cur;

                for j in 0..n_p {
                    if var_st[j] != ConstraintState::SemiActive
                        || var_switches[j] >= sa_opts.max_switches
                    {
                        continue;
                    }
                    let lo_gap = if lay.has_x_lo[j] {
                        x[j] - lay.x_lo[j]
                    } else {
                        f64::INFINITY
                    };
                    let hi_gap = if lay.has_x_hi[j] {
                        lay.x_hi[j] - x[j]
                    } else {
                        f64::INFINITY
                    };
                    let lo_scale = lay.x_lo[j].abs().max(1.0);
                    let hi_scale = lay.x_hi[j].abs().max(1.0);

                    // Check S -> A (primal tight + strong dual + Tapia shrinking + DOF guard).
                    if can_promote && n_free_sim > m_hard_sim + 1 {
                        let tapia_lo = lo_gap <= 1e-5 * lo_scale || lo_gap < 0.5 * prev_x_gap_lo[j];
                        let tapia_hi = hi_gap <= 1e-5 * hi_scale || hi_gap < 0.5 * prev_x_gap_hi[j];
                        if lay.has_x_lo[j]
                            && lo_gap <= act_tol * lo_scale
                            && vl[j] > 1e-4
                            && lo_gap / vl[j] <= act_tol
                            && tapia_lo
                        {
                            cand_var_act.push((j, ConstraintState::ActiveLower));
                            n_free_sim -= 1;
                            continue;
                        }
                        if lay.has_x_hi[j]
                            && hi_gap <= act_tol * hi_scale
                            && vu[j] > 1e-4
                            && hi_gap / vu[j] <= act_tol
                            && tapia_hi
                        {
                            cand_var_act.push((j, ConstraintState::ActiveUpper));
                            n_free_sim -= 1;
                            continue;
                        }
                    }

                    // Check S -> I (strictly interior on all finite sides + tiny dual + streak >= 2).
                    let lo_far = !lay.has_x_lo[j]
                        || (lo_gap >= inact_tol * lo_scale
                            && vl[j] <= (1e-3 * lo_gap).min(1e-3)
                            && mu / lo_gap <= 1e-3);
                    let hi_far = !lay.has_x_hi[j]
                        || (hi_gap >= inact_tol * hi_scale
                            && vu[j] <= (1e-3 * hi_gap).min(1e-3)
                            && mu / hi_gap <= 1e-3);
                    if lo_far && hi_far {
                        var_inact_streak[j] += 1;
                        if var_inact_streak[j] >= 2 {
                            cand_var_inact.push(j);
                        }
                    } else {
                        var_inact_streak[j] = 0;
                    }
                }

                for &r in &lay.ineq_rows {
                    if ineq_st[r] != ConstraintState::SemiActive
                        || ineq_switches[r] >= sa_opts.max_switches
                    {
                        continue;
                    }
                    let lo_gap = if lay.has_c_lo[r] {
                        s[r] - lay.c_lo[r]
                    } else {
                        f64::INFINITY
                    };
                    let hi_gap = if lay.has_c_hi[r] {
                        lay.c_hi[r] - s[r]
                    } else {
                        f64::INFINITY
                    };
                    let lo_scale = lay.c_lo[r].abs().max(1.0);
                    let hi_scale = lay.c_hi[r].abs().max(1.0);

                    if can_promote && m_hard_sim + 1 < n_free_sim {
                        let tapia_lo = lo_gap <= 1e-5 * lo_scale || lo_gap < 0.5 * prev_c_gap_lo[r];
                        let tapia_hi = hi_gap <= 1e-5 * hi_scale || hi_gap < 0.5 * prev_c_gap_hi[r];
                        if lay.has_c_lo[r]
                            && lo_gap <= act_tol * lo_scale
                            && vsl[r] > 1e-4
                            && lo_gap / vsl[r] <= act_tol
                            && (e.c_val[r] - lay.c_lo[r]).abs() <= act_tol * lo_scale
                            && tapia_lo
                        {
                            cand_ineq_act.push((r, ConstraintState::ActiveLower));
                            m_hard_sim += 1;
                            continue;
                        }
                        if lay.has_c_hi[r]
                            && hi_gap <= act_tol * hi_scale
                            && vsu[r] > 1e-4
                            && hi_gap / vsu[r] <= act_tol
                            && (lay.c_hi[r] - e.c_val[r]).abs() <= act_tol * hi_scale
                            && tapia_hi
                        {
                            cand_ineq_act.push((r, ConstraintState::ActiveUpper));
                            m_hard_sim += 1;
                            continue;
                        }
                    }

                    let lo_far = !lay.has_c_lo[r]
                        || (lo_gap >= inact_tol * lo_scale
                            && e.c_val[r] - lay.c_lo[r] >= inact_tol * lo_scale
                            && vsl[r] <= (1e-3 * lo_gap).min(1e-3)
                            && mu / lo_gap <= 1e-3);
                    let hi_far = !lay.has_c_hi[r]
                        || (hi_gap >= inact_tol * hi_scale
                            && lay.c_hi[r] - e.c_val[r] >= inact_tol * hi_scale
                            && vsu[r] <= (1e-3 * hi_gap).min(1e-3)
                            && mu / hi_gap <= 1e-3);
                    if lo_far && hi_far {
                        ineq_inact_streak[r] += 1;
                        if ineq_inact_streak[r] >= 2 {
                            cand_ineq_inact.push(r);
                        }
                    } else {
                        ineq_inact_streak[r] = 0;
                    }
                }

                // Always apply non-pattern-changing switches (`var: S -> I` and `ineq: S -> A`),
                // since they incur ZERO symbolic refactorization cost.
                let non_pat_changes = cand_var_inact.len() + cand_ineq_act.len();
                for j in cand_var_inact {
                    var_st[j] = ConstraintState::Inactive;
                    vl[j] = 0.0;
                    vu[j] = 0.0;
                    var_switches[j] += 1;
                    var_inact_streak[j] = 0;
                    ctx.stats.working_set_changes += 1;
                    part_changed = true;
                }
                for (r, st_new) in cand_ineq_act {
                    if st_new == ConstraintState::ActiveLower {
                        s[r] = lay.c_lo[r];
                        lambda[r] = -vsl[r];
                    } else {
                        s[r] = lay.c_hi[r];
                        lambda[r] = vsu[r];
                    }
                    vsl[r] = 0.0;
                    vsu[r] = 0.0;
                    ineq_st[r] = st_new;
                    ineq_switches[r] += 1;
                    ineq_inact_streak[r] = 0;
                    ctx.stats.working_set_changes += 1;
                    part_changed = true;
                }

                // Pattern-changing switches (`var: S -> A` and `ineq: S -> I`): commit immediately
                // on small/medium problems, or on large sparse problems once a meaningful batch
                // accumulates (or when committing clears all remaining semi-active constraints).
                let pat_changes = cand_var_act.len() + cand_ineq_inact.len();
                let remaining_semi = nb_semi_pre.saturating_sub(non_pat_changes + pat_changes);
                let commit_pat = pat_changes > 0
                    && (n_p + m <= 200
                        || pat_changes >= (nb_semi_pre / 10).max(4)
                        || remaining_semi == 0);
                if commit_pat {
                    for (j, st_new) in cand_var_act {
                        if st_new == ConstraintState::ActiveLower {
                            if x[j] != lay.x_lo[j] {
                                x[j] = lay.x_lo[j];
                                x_changed = true;
                            }
                            vu[j] = 0.0;
                        } else {
                            if x[j] != lay.x_hi[j] {
                                x[j] = lay.x_hi[j];
                                x_changed = true;
                            }
                            vl[j] = 0.0;
                        }
                        var_st[j] = st_new;
                        var_switches[j] += 1;
                        var_inact_streak[j] = 0;
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                    }
                    for r in cand_ineq_inact {
                        ineq_st[r] = ConstraintState::Inactive;
                        lambda[r] = 0.0;
                        vsl[r] = 0.0;
                        vsu[r] = 0.0;
                        s[r] = e.c_val[r];
                        ineq_switches[r] += 1;
                        ineq_inact_streak[r] = 0;
                        ctx.stats.working_set_changes += 1;
                        part_changed = true;
                    }
                }
            }

            // Record primal gaps for Tapia shrinking test on the next iteration.
            for j in 0..n_p {
                if lay.has_x_lo[j] {
                    prev_x_gap_lo[j] = (x[j] - lay.x_lo[j]).max(0.0);
                }
                if lay.has_x_hi[j] {
                    prev_x_gap_hi[j] = (lay.x_hi[j] - x[j]).max(0.0);
                }
            }
            for &r in &lay.ineq_rows {
                if lay.has_c_lo[r] {
                    prev_c_gap_lo[r] = (s[r] - lay.c_lo[r]).max(0.0);
                }
                if lay.has_c_hi[r] {
                    prev_c_gap_hi[r] = (lay.c_hi[r] - s[r]).max(0.0);
                }
            }

            if x_changed {
                // Only re-evaluate AD derivatives when primal `x` was actually snapped or pushed!
                e = eval_sa(nlp, &lay, &x)?;
            }
            if part_changed {
                filter.entries.clear();
                watchdog = None;
            }
        }

        // Recompute `nb_semi` and `avg_compl` after partition updates.
        let mut nb_semi_now = 0usize;
        let mut avg_compl_now = 0.0f64;
        for j in 0..n_p {
            if var_st[j] == ConstraintState::SemiActive {
                if lay.has_x_lo[j] {
                    avg_compl_now += ((x[j] - lay.x_lo[j]) * vl[j]).max(0.0);
                    nb_semi_now += 1;
                }
                if lay.has_x_hi[j] {
                    avg_compl_now += ((lay.x_hi[j] - x[j]) * vu[j]).max(0.0);
                    nb_semi_now += 1;
                }
            }
        }
        for &r in &lay.ineq_rows {
            if ineq_st[r] == ConstraintState::SemiActive {
                if lay.has_c_lo[r] {
                    avg_compl_now += ((s[r] - lay.c_lo[r]) * vsl[r]).max(0.0);
                    nb_semi_now += 1;
                }
                if lay.has_c_hi[r] {
                    avg_compl_now += ((lay.c_hi[r] - s[r]) * vsu[r]).max(0.0);
                    nb_semi_now += 1;
                }
            }
        }
        let avg_compl = if nb_semi_now > 0 {
            avg_compl_now / (nb_semi_now as f64)
        } else {
            0.0
        };

        // ---- Barrier parameter update (adaptive probing + monotone fallback over S) ----
        let mu_old = mu;
        let mu_min = opts.tol * os.min(1.0) / 10.0;
        let mu_min_free = MU_MIN_FREE.min(0.5 * opts.tol.min(COMPL_INF_TOL * os));
        if tiny_last && (!free_mu || nb_semi_now == 0) && (nb_semi_now == 0 || mu <= mu_min) {
            return Ok(out!(ExitSA::TinyStep {
                feasible: inf_pr <= opts.tol,
            }));
        }
        let tiny_flag = tiny_last;
        tiny_last = false;

        if nb_semi_now == 0 {
            free_mu = false;
            mu = 0.0;
        } else if adaptive {
            if mu_max.is_infinite() {
                mu_max = (MU_MAX_FACT * avg_compl.max(1e-2)).clamp(1.0, 1e5);
            }
            let theta_now = theta_l1_sa(&lay, &e.c_val, &s, &ineq_st);
            let margin = MU_FILTER_MARGIN_FACT * MU_FILTER_MAX_MARGIN.min(nlp_err);
            let progress = !tiny_flag
                && mu_filter
                    .iter()
                    .all(|&(f, t)| e.f + margin < f || theta_now + margin < t);
            if progress {
                free_mu = true;
                mu_filter.push((e.f, theta_now));
                stagnation_count = 0;
            } else if free_mu {
                free_mu = false;
                mu = (MU_MONOTONE_INIT * avg_compl).clamp(mu_min_free, mu_max);
                stagnation_count += 1;
            } else if e_mu <= KAPPA_EPS * mu || tiny_flag {
                mu = mu_min.max((KAPPA_MU * mu).min(mu.powf(THETA_MU)));
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }
            if stagnation_count >= 12 {
                partition_frozen = true;
            }
        } else {
            let mut tiny = tiny_flag;
            while (e_mu <= KAPPA_EPS * mu || tiny) && mu > mu_min {
                mu = mu_min.max((KAPPA_MU * mu).min(mu.powf(THETA_MU)));
                tiny = false;
            }
        }
        if free_mu {
            filter.entries.clear();
        } else if mu != mu_old {
            filter.entries.clear();
            watchdog = None;
        }

        // ---- Watchdog check ----
        if let Some(wd) = watchdog.take() {
            let th = theta_l1_sa(&lay, &e.c_val, &s, &ineq_st);
            let ph = barrier_sa(&lay, &x, &s, e.f, &var_st, &ineq_st, mu);
            if let Some(ftype) = wd.r.accept(wd.alpha, th, ph, &wd.filter) {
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
                s = wd.s;
                lambda = wd.lambda;
                vl = wd.vl;
                vu = wd.vu;
                vsl = wd.vsl;
                vsu = wd.vsu;
                var_st = wd.var_st;
                ineq_st = wd.ineq_st;
                filter = wd.filter;
                e = eval_sa(nlp, &lay, &x)?;
                shortened = 0;
                force_ls = true;
                hess_state.reset();
                last = (0.0, 0.0, 0, 0.0);
                continue;
            } else {
                watchdog = Some(wd);
            }
        }

        // ---- Prepare condensed reduced KKT and evaluate Hessian ----
        if let Err(err) = cache.prepare(&lay, &var_st, &ineq_st) {
            return Ok(out!(ExitSA::LinearSolverFailed(err.to_string())));
        }
        let n_f = cache.free_vars.len();
        let m_r = cache.inc_rows.len();

        let mut lbfgs_lr: Option<LowRankHessian> = None;
        match &mut hess_state {
            HessianStateSA::Exact { hv, hv_next } => {
                let z_cur = lay.build_z(&x, Some(&s));
                if nlp.hessian(&z_cur, 1.0, &lambda, hv_next).is_ok() {
                    std::mem::swap(hv, hv_next);
                }
            }
            HessianStateSA::DenseBfgs { bfgs, hv } => {
                bfgs.write_lower_triangle(hv);
            }
            HessianStateSA::Lbfgs { lbfgs } => {
                lbfgs_lr = lbfgs.low_rank();
            }
        }

        // Diagonal barrier Hessian `Sigma_Sx` on free variables and condensed `c_diag = 1/Sigma_Sc`
        // on semi-active inequality rows (0 on equalities and active inequalities).
        let mut sigma_red = vec![0.0; n_f];
        for (fi, &j) in cache.free_vars.iter().enumerate() {
            if var_st[j] == ConstraintState::SemiActive {
                let mut sg = 0.0;
                if lay.has_x_lo[j] {
                    sg += vl[j] / (x[j] - lay.x_lo[j]);
                }
                if lay.has_x_hi[j] {
                    sg += vu[j] / (lay.x_hi[j] - x[j]);
                }
                sigma_red[fi] = sg;
            }
        }
        let mut c_diag_full = vec![0.0; m];
        let mut c_diag_red = vec![0.0; m_r];
        for (ri, &r) in cache.inc_rows.iter().enumerate() {
            if lay.slack_of_row[r].is_some() && ineq_st[r] == ConstraintState::SemiActive {
                let mut sg = 0.0;
                if lay.has_c_lo[r] {
                    sg += vsl[r] / (s[r] - lay.c_lo[r]);
                }
                if lay.has_c_hi[r] {
                    sg += vsu[r] / (lay.c_hi[r] - s[r]);
                }
                let cd = (1.0 / sg.max(1.0 / C_DIAG_MAX)).clamp(C_DIAG_MIN, C_DIAG_MAX);
                c_diag_full[r] = cd;
                c_diag_red[ri] = cd;
            }
        }

        // Refresh `jt_l` in case partition update changed `e` or `lambda`.
        let jt_l_now = lay.jt_mul(&e.jv, &lambda);

        // ---- Factor condensed reduced KKT with inertia correction (n_f, m_r, 0) ----
        let mut dw = 0.0f64;
        let mut dc = 0.0f64;
        let mut attempt = 0usize;
        let mut pretended = false;
        let mut quality_tried = false;
        let mut step_opt: Option<StepSA> = None;

        let dim = n_f + m_r;
        let factored = if dim == 0 {
            step_opt = Some(StepSA {
                dx: vec![0.0; n_p],
                ds: vec![0.0; m],
                dl: vec![0.0; m],
                dvl: vec![0.0; n_p],
                dvu: vec![0.0; n_p],
                dvsl: vec![0.0; m],
                dvsu: vec![0.0; m],
            });
            true
        } else {
            loop {
                ctx.stats.factorizations += 1;
                let inr = match cache.factor(
                    &hess_state,
                    lbfgs_lr.as_ref(),
                    &sigma_red,
                    &e.jv,
                    &c_diag_red,
                    dw,
                    dc,
                ) {
                    Ok(i) => i,
                    Err(err) => return Ok(out!(ExitSA::LinearSolverFailed(err.to_string()))),
                };
                let mut singular = inr.zero > 0;
                let mut inr = inr;
                let correct = |i: &Inertia| i.positive == n_f && i.negative == m_r && i.zero == 0;
                if correct(&inr) {
                    // When in adaptive mode (`free_mu && nb_semi_now > 0`), solve directly for the
                    // affine-scaling step (`mu_rhs = 0.0`) inside the inertia loop so we reuse it
                    // for the Mehrotra/adaptive `mu` oracle without a wasted extra backsolve!
                    let probe_mu = if nb_semi_now == 0 || free_mu { 0.0 } else { mu };
                    let mut solved = solve_condensed_step(
                        &lay,
                        &cache,
                        &e,
                        &x,
                        &s,
                        &lambda,
                        &vl,
                        &vu,
                        &vsl,
                        &vsu,
                        &var_st,
                        &ineq_st,
                        &jt_l_now,
                        &c_diag_full,
                        probe_mu,
                    );
                    if !quality_tried && matches!(solved, Some((_, r)) if r > RESIDUAL_RATIO_MAX) {
                        quality_tried = true;
                        if let Some(kkt) = cache.kkt.as_mut() {
                            match kkt.increase_quality() {
                                Ok(Some(i2)) => {
                                    ctx.stats.factorizations += 1;
                                    inr = i2;
                                    if correct(&inr) {
                                        solved = solve_condensed_step(
                                            &lay,
                                            &cache,
                                            &e,
                                            &x,
                                            &s,
                                            &lambda,
                                            &vl,
                                            &vu,
                                            &vsl,
                                            &vsu,
                                            &var_st,
                                            &ineq_st,
                                            &jt_l_now,
                                            &c_diag_full,
                                            probe_mu,
                                        );
                                    }
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    return Ok(out!(ExitSA::LinearSolverFailed(err.to_string())));
                                }
                            }
                        }
                    }
                    if correct(&inr) {
                        match solved {
                            Some((st, ratio))
                                if ratio <= RESIDUAL_RATIO_MAX
                                    || ratio < RESIDUAL_RATIO_SINGULAR
                                    || (pretended && ratio < RESIDUAL_RATIO_UNUSABLE) =>
                            {
                                step_opt = Some(st);
                                break true;
                            }
                            other => {
                                if other.is_some() {
                                    pretended = true;
                                }
                                singular = true;
                            }
                        }
                    } else {
                        singular = inr.zero > 0;
                    }
                }

                // Genuine Jacobian rank deficiency (`inr.negative < m_r`): add `dc` before `dw`.
                if singular && m_r > 0 && inr.negative < m_r && dc == 0.0 {
                    dc = DELTA_C_BAR * mu.max(1e-12).powf(KAPPA_C);
                    continue;
                }
                if singular && m_r > 0 && dc == 0.0 && dw > 0.0 {
                    dc = DELTA_C_BAR * mu.max(1e-12).powf(KAPPA_C);
                    continue;
                }
                dw = if attempt == 0 {
                    if delta_w_last == 0.0 {
                        DELTA_W_INIT
                    } else {
                        DELTA_W_MIN.max(KAPPA_W_MINUS * delta_w_last)
                    }
                } else if delta_w_last == 0.0 {
                    (KAPPA_W_PLUS_BAR * dw).max(DELTA_W_INIT)
                } else {
                    (KAPPA_W_PLUS * dw).max(DELTA_W_INIT)
                };
                if singular && m_r > 0 && (dc > 0.0 || inr.negative < m_r) {
                    dc = (dc * KAPPA_W_PLUS_BAR)
                        .clamp(DELTA_C_BAR * mu.max(1e-12).powf(KAPPA_C), DELTA_C_MAX)
                        .max(DELTA_C_REL * dw);
                }
                attempt += 1;
                if dw > DELTA_W_MAX {
                    break false;
                }
            }
        };

        if !factored {
            return Ok(out!(ExitSA::RegularizationFailed));
        }
        if dw > 0.0 {
            delta_w_last = dw;
        }

        // ---- Adaptive probing mu oracle (reuses affine step already solved in inertia loop!) ----
        let mut step = step_opt.expect("factored");
        if free_mu && nb_semi_now > 0 && dim > 0 {
            let (a_pr_aff, a_du_aff) = fraction_to_boundary_sa(
                &lay, &x, &s, &vl, &vu, &vsl, &vsu, &var_st, &ineq_st, &step, 1.0,
            );
            let mut mu_aff = 0.0;
            for j in 0..n_p {
                if var_st[j] == ConstraintState::SemiActive {
                    if lay.has_x_lo[j] {
                        mu_aff += ((x[j] + a_pr_aff * step.dx[j] - lay.x_lo[j]).max(0.0))
                            * ((vl[j] + a_du_aff * step.dvl[j]).max(0.0));
                    }
                    if lay.has_x_hi[j] {
                        mu_aff += ((lay.x_hi[j] - (x[j] + a_pr_aff * step.dx[j])).max(0.0))
                            * ((vu[j] + a_du_aff * step.dvu[j]).max(0.0));
                    }
                }
            }
            for &r in &lay.ineq_rows {
                if ineq_st[r] == ConstraintState::SemiActive {
                    if lay.has_c_lo[r] {
                        mu_aff += ((s[r] + a_pr_aff * step.ds[r] - lay.c_lo[r]).max(0.0))
                            * ((vsl[r] + a_du_aff * step.dvsl[r]).max(0.0));
                    }
                    if lay.has_c_hi[r] {
                        mu_aff += ((lay.c_hi[r] - (s[r] + a_pr_aff * step.ds[r])).max(0.0))
                            * ((vsu[r] + a_du_aff * step.dvsu[r]).max(0.0));
                    }
                }
            }
            mu_aff /= nb_semi_now as f64;
            let aff_ratio = if avg_compl > 0.0 {
                (mu_aff / avg_compl).clamp(0.0, 100.0)
            } else {
                0.0
            };
            let sigma_c = if avg_compl > 0.0 {
                aff_ratio.powi(3).clamp(SIGMA_MIN, SIGMA_MAX)
            } else {
                SIGMA_MIN
            };
            let mu_cand = (sigma_c * avg_compl).clamp(mu_min_free, mu_max);
            let mut got_centered = false;
            if let Some((st_c, ratio_c)) = solve_condensed_step(
                &lay,
                &cache,
                &e,
                &x,
                &s,
                &lambda,
                &vl,
                &vu,
                &vsl,
                &vsu,
                &var_st,
                &ineq_st,
                &jt_l_now,
                &c_diag_full,
                mu_cand,
            ) {
                if ratio_c < RESIDUAL_RATIO_SINGULAR {
                    mu = mu_cand;
                    step = st_c;
                    got_centered = true;
                }
            }
            if !got_centered {
                if let Some((st_m, _)) = solve_condensed_step(
                    &lay,
                    &cache,
                    &e,
                    &x,
                    &s,
                    &lambda,
                    &vl,
                    &vu,
                    &vsl,
                    &vsu,
                    &var_st,
                    &ineq_st,
                    &jt_l_now,
                    &c_diag_full,
                    mu,
                ) {
                    step = st_m;
                }
            }
        }

        let tau = if nb_semi_now == 0 {
            1.0
        } else if free_mu {
            TAU_MIN.max(1.0 - nlp_err)
        } else {
            TAU_MIN.max(1.0 - mu)
        };
        let (mut a_max, a_du) = fraction_to_boundary_sa(
            &lay, &x, &s, &vl, &vu, &vsl, &vsu, &var_st, &ineq_st, &step, tau,
        );
        // In pure active-set mode on linear constraints (`is_qp && nb_semi_now == 0`), respect
        // inactive linear inequalities directly via exact linear step-to-bound so the step lands
        // cleanly on the first blocking inequality rather than overshooting and triggering a retry.
        if nb_semi_now == 0 && is_qp && !lay.ineq_rows.is_empty() {
            for &r in &lay.ineq_rows {
                if ineq_st[r] != ConstraintState::Inactive {
                    continue;
                }
                let mut d_r = 0.0;
                for k in lay.jac_row_ptr[r]..lay.jac_row_ptr[r + 1] {
                    let (_, pc, src) = lay.jac_entries[k];
                    d_r += e.jv[src] * step.dx[pc];
                }
                if d_r < -1e-15 && lay.has_c_lo[r] {
                    let gap = (e.c_val[r] - lay.c_lo[r]).max(0.0);
                    a_max = a_max.min(gap / (-d_r));
                } else if d_r > 1e-15 && lay.has_c_hi[r] {
                    let gap = (lay.c_hi[r] - e.c_val[r]).max(0.0);
                    a_max = a_max.min(gap / d_r);
                }
            }
            a_max = a_max.clamp(0.0, 1.0);
        }

        // ---- Filter line search with SOC and inactive-violation recovery ----
        let theta = theta_l1_sa(&lay, &e.c_val, &s, &ineq_st);
        let phi = barrier_sa(&lay, &x, &s, e.f, &var_st, &ineq_st, mu);
        let mut dphi = 0.0;
        for &j in &cache.free_vars {
            let gj = e.grad[j] + barrier_grad_x_elem(&lay, &x, j, var_st[j], mu);
            dphi += gj * step.dx[j];
        }
        for &r in &lay.ineq_rows {
            if ineq_st[r] == ConstraintState::SemiActive {
                let gs = barrier_grad_s_elem(&lay, &s, r, ConstraintState::SemiActive, mu);
                dphi += gs * step.ds[r];
            }
        }
        let rf = Ref {
            theta,
            phi,
            dphi,
            theta_min,
        };
        let alpha_min = GAMMA_ALPHA
            * if dphi < 0.0 {
                let a = GAMMA_THETA.min(GAMMA_PHI * theta / -dphi);
                if theta <= theta_min {
                    a.min(DELTA * theta.powf(S_THETA) / (-dphi).powf(S_PHI))
                } else {
                    a
                }
            } else {
                GAMMA_THETA
            };

        let mut alpha = a_max;
        let mut a_du_eff = a_du;
        let mut trials = 0usize;
        let mut watchdog_step = false;
        let mut tiny_step = false;
        let mut ho_accepted = false;
        let mut soc_step: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;
        let step_norm = inf_norm(&step.dx);
        let x_scale = 1.0 + inf_norm(&x);

        // Track any inactive inequality violated by the full step (for immediate I -> S recovery
        // if line search fails only because an omitted inactive constraint became active).
        let mut violated_inactive: Vec<usize> = Vec::new();
        let mut pull_inactive_retry = false;

        // On linear/quadratic problems with zero semi-active barriers (`is_qp && nb_semi_now == 0`),
        // the reduced KKT system is exact linear, so Newton already gives the exact step!
        let ho_try = if !resto
            && opts.step_method != StepMethod::Newton
            && !(is_qp && nb_semi_now == 0)
            && watchdog.is_none()
            && step_norm > STALL_STEP * x_scale
            && ho_gate.should_attempt(opts.higher_order_gate, local_iter, e0, dw, dc)
        {
            try_higher_order_sa(
                nlp,
                &lay,
                &cache,
                &x,
                &s,
                &lambda,
                &vl,
                &vu,
                &vsl,
                &vsu,
                &var_st,
                &ineq_st,
                &c_diag_full,
                &step,
                a_max,
                mu,
                tau,
                rf,
                &filter,
                opts,
                is_qp,
                &mut ho_gate,
                ctx,
            )
        } else {
            None
        };

        let accepted: Option<(Vec<f64>, Vec<f64>, bool, EvalSA)> = if let Some(ho) = ho_try {
            alpha = ho.alpha;
            a_du_eff = ho.a_du;
            step = ho.step_h;
            ho_accepted = true;
            Some((ho.xt, ho.st, ho.ftype, ho.et))
        } else {
            'ls: loop {
                let xt: Vec<f64> = x.iter().zip(&step.dx).map(|(a, b)| a + alpha * b).collect();
                let mut st: Vec<f64> = s.iter().zip(&step.ds).map(|(a, b)| a + alpha * b).collect();
                if let Some((ft, ct)) = trial_sa(nlp, &lay, &xt) {
                    if trials == 0 {
                        let mut max_new_inact_viol = 0.0f64;
                        for &r in &lay.ineq_rows {
                            if ineq_st[r] == ConstraintState::Inactive {
                                let v_lo = if lay.has_c_lo[r] {
                                    (lay.c_lo[r] - ct[r]).max(0.0)
                                } else {
                                    0.0
                                };
                                let v_hi = if lay.has_c_hi[r] {
                                    (ct[r] - lay.c_hi[r]).max(0.0)
                                } else {
                                    0.0
                                };
                                let v = v_lo.max(v_hi);
                                if v > 1e-8 {
                                    violated_inactive.push(r);
                                    max_new_inact_viol = max_new_inact_viol.max(v);
                                }
                            }
                        }
                        // If the full step leaps across an omitted inactive inequality by a large
                        // amount, do not accept the corrupted point: pull those constraints into S
                        // immediately so the next step curves smoothly around their barrier.
                        if !resto && max_new_inact_viol > 1e-2 * (1.0 + theta) {
                            pull_inactive_retry = true;
                            break 'ls None;
                        }
                    }
                    let th = theta_l1_sa(&lay, &ct, &st, &ineq_st);
                    let ph = barrier_sa(&lay, &xt, &st, ft, &var_st, &ineq_st, mu);
                    if let Some(ftype) = rf.accept(alpha, th, ph, &filter) {
                        if let Ok(et) = eval_sa(nlp, &lay, &xt) {
                            for &r in &lay.ineq_rows {
                                if ineq_st[r] == ConstraintState::Inactive {
                                    st[r] = et.c_val[r];
                                }
                            }
                            break 'ls Some((xt, st, ftype, et));
                        }
                    } else if watchdog.is_some() && ph.is_finite() {
                        if let Ok(et) = eval_sa(nlp, &lay, &xt) {
                            if let Some(wd) = watchdog.as_mut() {
                                wd.left -= 1;
                            }
                            watchdog_step = true;
                            break 'ls Some((xt, st, false, et));
                        }
                    } else if !force_ls
                        && shortened >= WATCHDOG_TRIGGER
                        && trials == 0
                        && ph.is_finite()
                    {
                        if let Ok(et) = eval_sa(nlp, &lay, &xt) {
                            watchdog = Some(WatchdogSA {
                                x: x.clone(),
                                s: s.clone(),
                                lambda: lambda.clone(),
                                vl: vl.clone(),
                                vu: vu.clone(),
                                vsl: vsl.clone(),
                                vsu: vsu.clone(),
                                var_st: var_st.clone(),
                                ineq_st: ineq_st.clone(),
                                filter: filter.clone(),
                                r: rf,
                                alpha,
                                left: WATCHDOG_TRIALS,
                            });
                            watchdog_step = true;
                            break 'ls Some((xt, st, false, et));
                        }
                    }

                    // ---- Second-order correction (SOC) reusing condensed KKT factorization ----
                    if trials == 0 && th >= theta && m_r > 0 && violated_inactive.is_empty() {
                        if let Some(kkt) = cache.kkt.as_ref() {
                            let mut c_soc = vec![0.0; m_r];
                            for (ri, &r) in cache.inc_rows.iter().enumerate() {
                                let (r_old, r_new) = if lay.slack_of_row[r].is_some() {
                                    match ineq_st[r] {
                                        ConstraintState::ActiveLower => {
                                            (e.c_val[r] - lay.c_lo[r], ct[r] - lay.c_lo[r])
                                        }
                                        ConstraintState::ActiveUpper => {
                                            (e.c_val[r] - lay.c_hi[r], ct[r] - lay.c_hi[r])
                                        }
                                        ConstraintState::SemiActive => {
                                            (e.c_val[r] - s[r], ct[r] - st[r])
                                        }
                                        ConstraintState::Inactive => (0.0, 0.0),
                                    }
                                } else {
                                    (e.c_val[r], ct[r])
                                };
                                c_soc[ri] = alpha * r_old + r_new;
                            }
                            let mut theta_old = th;
                            let mut rhs_base = vec![0.0; dim];
                            for (fi, &j) in cache.free_vars.iter().enumerate() {
                                let gj =
                                    e.grad[j] + barrier_grad_x_elem(&lay, &x, j, var_st[j], mu);
                                rhs_base[fi] = -(gj + jt_l_now[j]);
                            }
                            for _ in 0..SOC_MAX {
                                for (ri, &r) in cache.inc_rows.iter().enumerate() {
                                    if lay.slack_of_row[r].is_some()
                                        && ineq_st[r] == ConstraintState::SemiActive
                                    {
                                        let g_s = barrier_grad_s_elem(
                                            &lay,
                                            &s,
                                            r,
                                            ConstraintState::SemiActive,
                                            mu,
                                        );
                                        rhs_base[n_f + ri] =
                                            -c_soc[ri] + c_diag_full[r] * (lambda[r] - g_s);
                                    } else {
                                        rhs_base[n_f + ri] = -c_soc[ri];
                                    }
                                }
                                let mut s2 = rhs_base.clone();
                                if !matches!(kkt.solve(&mut s2), Ok(r) if r < RESIDUAL_RATIO_SINGULAR)
                                {
                                    break;
                                }
                                let mut dx_s = vec![0.0; n_p];
                                for (fi, &j) in cache.free_vars.iter().enumerate() {
                                    dx_s[j] = s2[fi];
                                }
                                let mut dl_s = vec![0.0; m];
                                let mut ds_s = vec![0.0; m];
                                for (ri, &r) in cache.inc_rows.iter().enumerate() {
                                    dl_s[r] = s2[n_f + ri];
                                    if lay.slack_of_row[r].is_some()
                                        && ineq_st[r] == ConstraintState::SemiActive
                                    {
                                        let g_s = barrier_grad_s_elem(
                                            &lay,
                                            &s,
                                            r,
                                            ConstraintState::SemiActive,
                                            mu,
                                        );
                                        ds_s[r] = c_diag_full[r] * (dl_s[r] + lambda[r] - g_s);
                                    }
                                }
                                let tmp_step = StepSA {
                                    dx: dx_s.clone(),
                                    ds: ds_s.clone(),
                                    dl: dl_s.clone(),
                                    dvl: vec![0.0; n_p],
                                    dvu: vec![0.0; n_p],
                                    dvsl: vec![0.0; m],
                                    dvsu: vec![0.0; m],
                                };
                                let (a_soc, _) = fraction_to_boundary_sa(
                                    &lay, &x, &s, &vl, &vu, &vsl, &vsu, &var_st, &ineq_st,
                                    &tmp_step, tau,
                                );
                                let xs: Vec<f64> =
                                    x.iter().zip(&dx_s).map(|(a, b)| a + a_soc * b).collect();
                                let ss: Vec<f64> =
                                    s.iter().zip(&ds_s).map(|(a, b)| a + a_soc * b).collect();
                                let Some((fs, cs)) = trial_sa(nlp, &lay, &xs) else {
                                    break;
                                };
                                let th_s = theta_l1_sa(&lay, &cs, &ss, &ineq_st);
                                let ph_s = barrier_sa(&lay, &xs, &ss, fs, &var_st, &ineq_st, mu);
                                if let Some(ftype) = rf.accept(a_soc, th_s, ph_s, &filter) {
                                    if let Ok(es) = eval_sa(nlp, &lay, &xs) {
                                        soc_step = Some((dx_s, ds_s, dl_s));
                                        alpha = a_soc;
                                        break 'ls Some((xs, ss, ftype, es));
                                    }
                                }
                                if th_s > KAPPA_SOC * theta_old {
                                    break;
                                }
                                theta_old = th_s;
                                for (ri, &r) in cache.inc_rows.iter().enumerate() {
                                    let r_s = if lay.slack_of_row[r].is_some() {
                                        match ineq_st[r] {
                                            ConstraintState::ActiveLower => cs[r] - lay.c_lo[r],
                                            ConstraintState::ActiveUpper => cs[r] - lay.c_hi[r],
                                            ConstraintState::SemiActive => cs[r] - ss[r],
                                            ConstraintState::Inactive => 0.0,
                                        }
                                    } else {
                                        cs[r]
                                    };
                                    c_soc[ri] += r_s;
                                }
                            }
                        }
                    }

                    // Accept tiny step at a nearly feasible point (IPOPT DetectTinyStep).
                    if alpha * step_norm <= STALL_STEP * x_scale
                        && inf_pr <= TINY_STEP_MAX_VIOLATION
                        && ph.is_finite()
                    {
                        if let Ok(et) = eval_sa(nlp, &lay, &xt) {
                            tiny_step = true;
                            break 'ls Some((xt, st, false, et));
                        }
                    }
                }
                trials += 1;
                alpha *= 0.5;
                if alpha < alpha_min || alpha * step_norm <= 10.0 * f64::EPSILON * x_scale {
                    break 'ls None;
                }
            }
        };

        let Some((xt, st, ftype, et)) = accepted else {
            // If line search failed while an omitted inactive inequality was violated by the step,
            // pull those inequalities into S immediately and retry before invoking restoration!
            if !violated_inactive.is_empty() && !resto {
                for r in violated_inactive {
                    if ineq_st[r] == ConstraintState::Inactive {
                        s[r] =
                            push_strictly_inside(e.c_val[r], lay.c_lo[r], lay.c_hi[r], 1e-6, 1e-6);
                        ineq_st[r] = ConstraintState::SemiActive;
                        if lay.has_c_lo[r] {
                            vsl[r] = (mu / (s[r] - lay.c_lo[r])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        if lay.has_c_hi[r] {
                            vsu[r] = (mu / (lay.c_hi[r] - s[r])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        lambda[r] = vsu[r] - vsl[r];
                        ineq_switches[r] += 1;
                        ctx.stats.working_set_changes += 1;
                    }
                }
                filter.entries.clear();
                local_iter += 1;
                continue;
            }

            // If any active constraints are currently pinned (or we are in pure active-set mode on a
            // bounded problem), release active/inactive bounded constraints into S before
            // escalating to full feasibility restoration!
            if !resto
                && (active_count > 0 || (nb_semi_now == 0 && nb_total > 0 && !partition_frozen))
            {
                let mu_fb = mu.max(1e-4);
                let push = mu_fb.sqrt().clamp(1e-6, 1e-2);
                for j in 0..n_p {
                    if matches!(
                        var_st[j],
                        ConstraintState::ActiveLower | ConstraintState::ActiveUpper
                    ) || (nb_semi_now == 0
                        && var_st[j] == ConstraintState::Inactive
                        && (lay.has_x_lo[j] || lay.has_x_hi[j]))
                    {
                        x[j] = push_strictly_inside(x[j], lay.x_lo[j], lay.x_hi[j], push, 1e-2);
                        var_st[j] = ConstraintState::SemiActive;
                        if lay.has_x_lo[j] {
                            vl[j] = (mu_fb / (x[j] - lay.x_lo[j])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        if lay.has_x_hi[j] {
                            vu[j] = (mu_fb / (lay.x_hi[j] - x[j])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        var_switches[j] = sa_opts.max_switches;
                        ctx.stats.working_set_changes += 1;
                    }
                }
                for &r in &lay.ineq_rows {
                    if matches!(
                        ineq_st[r],
                        ConstraintState::ActiveLower | ConstraintState::ActiveUpper
                    ) || (nb_semi_now == 0
                        && ineq_st[r] == ConstraintState::Inactive
                        && (lay.has_c_lo[r] || lay.has_c_hi[r]))
                    {
                        s[r] =
                            push_strictly_inside(e.c_val[r], lay.c_lo[r], lay.c_hi[r], push, 1e-2);
                        ineq_st[r] = ConstraintState::SemiActive;
                        if lay.has_c_lo[r] {
                            vsl[r] = (mu_fb / (s[r] - lay.c_lo[r])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        if lay.has_c_hi[r] {
                            vsu[r] = (mu_fb / (lay.c_hi[r] - s[r])).clamp(1e-4, BOUND_MULT_RESET);
                        }
                        lambda[r] = vsu[r] - vsl[r];
                        ineq_switches[r] = sa_opts.max_switches;
                        ctx.stats.working_set_changes += 1;
                    }
                }
                e = eval_sa(nlp, &lay, &x)?;
                filter.entries.clear();
                partition_frozen = true;
                if mu <= 0.0 {
                    mu = mu_fb;
                    free_mu = adaptive;
                }
                local_iter += 1;
                continue;
            }

            // ---- Feasibility restoration on RestorationNlp ----
            if resto || m == 0 {
                return Ok(out!(ExitSA::LineSearchFailed));
            }
            filter.add((1.0 - GAMMA_THETA) * theta, phi - GAMMA_PHI * theta);
            ctx.restorations += 1;
            let mu_r = mu.max(inf_pr);
            let z_ref = lay.build_z(&x, Some(&s));
            let mut vl_init = vec![0.0; lay.n_total];
            let mut vu_init = vec![0.0; lay.n_total];
            for (p_idx, &z_col) in lay.primal_vars.iter().enumerate() {
                if lay.has_x_lo[p_idx] {
                    vl_init[z_col] = vl[p_idx].clamp(1e-6, BOUND_MULT_RESET);
                }
                if lay.has_x_hi[p_idx] {
                    vu_init[z_col] = vu[p_idx].clamp(1e-6, BOUND_MULT_RESET);
                }
            }
            for &r in &lay.ineq_rows {
                if let Some(scol) = lay.slack_of_row[r] {
                    if lay.has_c_lo[r] {
                        vl_init[scol] = vsl[r].clamp(1e-6, BOUND_MULT_RESET);
                    }
                    if lay.has_c_hi[r] {
                        vu_init[scol] = vsu[r].clamp(1e-6, BOUND_MULT_RESET);
                    }
                }
            }
            let hk = HookSA {
                theta_r: theta,
                filter: &filter,
                mu: mu.max(1e-8),
                lo: nlp.lower().to_vec(),
                hi: nlp.upper().to_vec(),
                vl_init,
                vu_init,
            };
            let (r_out, back) = {
                let mut rn = RestorationNlp::with_hessian(
                    &mut *nlp,
                    &z_ref,
                    mu_r,
                    opts.hessian_approximation == HessianApproximation::Exact,
                );
                let w0 = rn.initial(mu_r)?;
                let mut r_opts = opts.clone();
                r_opts.warm_start_mu = Some(mu_r);
                let r = run_semi_active(&mut rn, w0, &r_opts, ctx, Some(&hk))?;
                let back = match &r.exit {
                    ExitSA::Returned => Ok(false),
                    ExitSA::Converged | ExitSA::Acceptable => match rn.inner_values(&r.x) {
                        Ok((_, gi)) if inf_norm(&gi) <= opts.tol => Ok(true),
                        _ => Err(ExitSA::LocallyInfeasible),
                    },
                    ExitSA::LineSearchFailed
                    | ExitSA::RegularizationFailed
                    | ExitSA::Diverged
                    | ExitSA::TinyStep { .. } => Err(ExitSA::RestorationFailed),
                    other => Err(other.clone()),
                };
                (r, back)
            };
            let reset_filter = match back {
                Ok(reset) => reset,
                Err(exit) => {
                    let mut o = out!(exit);
                    if o.exit == ExitSA::LocallyInfeasible {
                        let mut x_best = vec![0.0; n_p];
                        for (p_idx, &z_col) in lay.primal_vars.iter().enumerate() {
                            if z_col < r_out.x.len() {
                                x_best[p_idx] = r_out.x[z_col];
                            }
                        }
                        o.x = x_best;
                    }
                    return Ok(o);
                }
            };
            for (p_idx, &z_col) in lay.primal_vars.iter().enumerate() {
                x[p_idx] = r_out.x[z_col];
                vl[p_idx] = if lay.has_x_lo[p_idx] {
                    r_out.vl[z_col]
                } else {
                    0.0
                };
                vu[p_idx] = if lay.has_x_hi[p_idx] {
                    r_out.vu[z_col]
                } else {
                    0.0
                };
            }
            for &r in &lay.ineq_rows {
                if let Some(scol) = lay.slack_of_row[r] {
                    s[r] = r_out.x[scol];
                    vsl[r] = if lay.has_c_lo[r] { r_out.vl[scol] } else { 0.0 };
                    vsu[r] = if lay.has_c_hi[r] { r_out.vu[scol] } else { 0.0 };
                }
            }
            let max_v = inf_norm(&vl)
                .max(inf_norm(&vu))
                .max(inf_norm(&vsl))
                .max(inf_norm(&vsu));
            if max_v > BOUND_MULT_RESET {
                for j in 0..n_p {
                    vl[j] = if lay.has_x_lo[j] { 1.0 } else { 0.0 };
                    vu[j] = if lay.has_x_hi[j] { 1.0 } else { 0.0 };
                }
                for &r in &lay.ineq_rows {
                    vsl[r] = if lay.has_c_lo[r] { 1.0 } else { 0.0 };
                    vsu[r] = if lay.has_c_hi[r] { 1.0 } else { 0.0 };
                }
            }
            if reset_filter {
                filter.entries.clear();
            }
            e = eval_sa(nlp, &lay, &x)?;
            // Place all bounded variables/inequalities safely in S after restoration.
            for j in 0..n_p {
                if lay.has_x_lo[j] || lay.has_x_hi[j] {
                    var_st[j] = ConstraintState::SemiActive;
                }
            }
            for &r in &lay.ineq_rows {
                if lay.has_c_lo[r] || lay.has_c_hi[r] {
                    ineq_st[r] = ConstraintState::SemiActive;
                    lambda[r] = vsu[r] - vsl[r];
                }
            }
            for r in 0..m {
                if lay.slack_of_row[r].is_none() {
                    lambda[r] = 0.0;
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
            filter.add((1.0 - GAMMA_THETA) * theta, phi - GAMMA_PHI * theta);
        }
        if !watchdog_step {
            shortened = if trials > 0 { shortened + 1 } else { 0 };
            force_ls = false;
        }
        tiny_last = tiny_step;

        // Safe W&B §3.5 bound-multiplier safeguard that never panics if `mu == 0` or `gap <= 0`.
        let clamp_mult = |val: f64, gap: f64| -> f64 {
            let g = gap.max(1e-30);
            let m_eff = mu.max(0.0);
            let lo = (m_eff / (KAPPA_SIGMA * g)).min(1e30);
            let hi = (KAPPA_SIGMA * m_eff / g).clamp(lo, 1e30);
            if val.is_finite() {
                val.clamp(lo, hi)
            } else {
                lo.max(1.0).min(hi)
            }
        };

        // Snapshot pre-step multipliers/slacks for exact Shamanskii refinement matching `cache.kkt`.
        let vl_old = vl.clone();
        let vu_old = vu.clone();
        let vsl_old = vsl.clone();
        let vsu_old = vsu.clone();
        let s_old = s.clone();

        // ---- Primal & dual updates with W&B §3.5 multiplier clamping on S ----
        let used_soc = soc_step.is_some();
        if let Some((dx_s, ds_s, dl_s)) = soc_step {
            for r in 0..m {
                lambda[r] += alpha * dl_s[r];
            }
            for j in 0..n_p {
                if var_st[j] == ConstraintState::SemiActive {
                    if lay.has_x_lo[j] {
                        let gap = xt[j] - lay.x_lo[j];
                        let dvl_s = (mu - (x[j] - lay.x_lo[j]) * vl[j] - vl[j] * dx_s[j])
                            / (x[j] - lay.x_lo[j]);
                        vl[j] = clamp_mult(vl[j] + alpha * dvl_s, gap);
                    }
                    if lay.has_x_hi[j] {
                        let gap = lay.x_hi[j] - xt[j];
                        let dvu_s = (mu - (lay.x_hi[j] - x[j]) * vu[j] + vu[j] * dx_s[j])
                            / (lay.x_hi[j] - x[j]);
                        vu[j] = clamp_mult(vu[j] + alpha * dvu_s, gap);
                    }
                }
            }
            for &r in &lay.ineq_rows {
                if ineq_st[r] == ConstraintState::SemiActive {
                    if lay.has_c_lo[r] {
                        let gap = st[r] - lay.c_lo[r];
                        let d = (mu - (s[r] - lay.c_lo[r]) * vsl[r] - vsl[r] * ds_s[r])
                            / (s[r] - lay.c_lo[r]);
                        vsl[r] = clamp_mult(vsl[r] + alpha * d, gap);
                    }
                    if lay.has_c_hi[r] {
                        let gap = lay.c_hi[r] - st[r];
                        let d = (mu - (lay.c_hi[r] - s[r]) * vsu[r] + vsu[r] * ds_s[r])
                            / (lay.c_hi[r] - s[r]);
                        vsu[r] = clamp_mult(vsu[r] + alpha * d, gap);
                    }
                }
            }
        } else {
            for r in 0..m {
                lambda[r] += alpha * step.dl[r];
            }
            for j in 0..n_p {
                if var_st[j] == ConstraintState::SemiActive {
                    if lay.has_x_lo[j] {
                        let gap = xt[j] - lay.x_lo[j];
                        vl[j] = clamp_mult(vl[j] + a_du_eff * step.dvl[j], gap);
                    }
                    if lay.has_x_hi[j] {
                        let gap = lay.x_hi[j] - xt[j];
                        vu[j] = clamp_mult(vu[j] + a_du_eff * step.dvu[j], gap);
                    }
                }
            }
            for &r in &lay.ineq_rows {
                if ineq_st[r] == ConstraintState::SemiActive {
                    if lay.has_c_lo[r] {
                        let gap = st[r] - lay.c_lo[r];
                        vsl[r] = clamp_mult(vsl[r] + a_du_eff * step.dvsl[r], gap);
                    }
                    if lay.has_c_hi[r] {
                        let gap = lay.c_hi[r] - st[r];
                        vsu[r] = clamp_mult(vsu[r] + a_du_eff * step.dvsu[r], gap);
                    }
                }
            }
        }

        let x_old = std::mem::replace(&mut x, xt);
        let e_old = std::mem::replace(&mut e, et);
        s = st;

        // ---- Exact condensed-slack Shamanskii refinement reusing `cache.kkt` at `w_k` ----
        // Matches `halley.rs::shamanskii_rhs` (Kchouk & Dussault 2013/2014): evaluates
        // `F_μ(w_H)` at the accepted Halley point and solves `F'_μ(w_k) Δw_S = −F_μ(w_H)`
        // using the pre-step gaps `(x_old − l, u − x_old)` consistent with `cache.kkt`, boosting
        // local convergence order to 4 with zero extra factorizations.
        if opts.step_method == StepMethod::HalleyShamanskii
            && ho_accepted
            && !resto
            && !pull_inactive_retry
            && !watchdog_step
            && !used_soc
            && alpha >= 0.5
            && dim > 0
            && violated_inactive.is_empty()
        {
            if let Some(kkt) = cache.kkt.as_ref() {
                let th_cur = theta_l1_sa(&lay, &e.c_val, &s, &ineq_st);
                let ph_cur = barrier_sa(&lay, &x, &s, e.f, &var_st, &ineq_st, mu);
                let jt_l_sh = lay.jt_mul(&e.jv, &lambda);
                // Skip Shamanskii if the Halley point already satisfies KKT tolerance (matching filter.rs).
                let mut du_post = 0.0f64;
                let mut c0_post = 0.0f64;
                for &j in &cache.free_vars {
                    let mut g = e.grad[j] + jt_l_sh[j];
                    if var_st[j] == ConstraintState::SemiActive {
                        g += -vl[j] + vu[j];
                        if lay.has_x_lo[j] {
                            c0_post = c0_post.max(((x[j] - lay.x_lo[j]) * vl[j]).abs());
                        }
                        if lay.has_x_hi[j] {
                            c0_post = c0_post.max(((lay.x_hi[j] - x[j]) * vu[j]).abs());
                        }
                    }
                    du_post = du_post.max(g.abs());
                }
                let already_conv =
                    th_cur <= opts.tol && du_post <= opts.tol * os && c0_post <= opts.tol * os;
                let mut rhs_s = if already_conv {
                    Vec::new()
                } else {
                    vec![0.0; dim]
                };
                if !already_conv {
                    for (fi, &j) in cache.free_vars.iter().enumerate() {
                        let mut f_x = e.grad[j] + jt_l_sh[j];
                        if var_st[j] == ConstraintState::SemiActive {
                            f_x += -vl[j] + vu[j] + damping(lay.x_lo[j], lay.x_hi[j], mu);
                        }
                        let mut r = -f_x;
                        if var_st[j] == ConstraintState::SemiActive {
                            if lay.has_x_lo[j] {
                                let r_lo = (x[j] - lay.x_lo[j]) * vl[j] - mu;
                                r -= r_lo / (x_old[j] - lay.x_lo[j]);
                            }
                            if lay.has_x_hi[j] {
                                let r_hi = (lay.x_hi[j] - x[j]) * vu[j] - mu;
                                r += r_hi / (lay.x_hi[j] - x_old[j]);
                            }
                        }
                        rhs_s[fi] = r;
                    }
                    let mut eta_s = vec![0.0; m];
                    for (ri, &r) in cache.inc_rows.iter().enumerate() {
                        if lay.slack_of_row[r].is_some() {
                            match ineq_st[r] {
                                ConstraintState::ActiveLower => {
                                    rhs_s[n_f + ri] = -(e.c_val[r] - lay.c_lo[r]);
                                }
                                ConstraintState::ActiveUpper => {
                                    rhs_s[n_f + ri] = -(e.c_val[r] - lay.c_hi[r]);
                                }
                                ConstraintState::SemiActive => {
                                    let f_s = -lambda[r] - vsl[r]
                                        + vsu[r]
                                        + damping(lay.c_lo[r], lay.c_hi[r], mu);
                                    let mut eta = -f_s;
                                    if lay.has_c_lo[r] {
                                        let r_lo = (s[r] - lay.c_lo[r]) * vsl[r] - mu;
                                        eta -= r_lo / (s_old[r] - lay.c_lo[r]);
                                    }
                                    if lay.has_c_hi[r] {
                                        let r_hi = (lay.c_hi[r] - s[r]) * vsu[r] - mu;
                                        eta += r_hi / (lay.c_hi[r] - s_old[r]);
                                    }
                                    eta_s[r] = eta;
                                    rhs_s[n_f + ri] = -(e.c_val[r] - s[r]) + c_diag_full[r] * eta;
                                }
                                ConstraintState::Inactive => unreachable!(),
                            }
                        } else {
                            rhs_s[n_f + ri] = -e.c_val[r];
                        }
                    }
                    if rhs_s.iter().all(|v| v.is_finite())
                        && matches!(kkt.solve(&mut rhs_s), Ok(r) if r < RESIDUAL_RATIO_SINGULAR)
                        && rhs_s.iter().all(|v| v.is_finite())
                    {
                        let mut dx_s = vec![0.0; n_p];
                        for (fi, &j) in cache.free_vars.iter().enumerate() {
                            dx_s[j] = rhs_s[fi];
                        }
                        let mut dl_s = vec![0.0; m];
                        for (ri, &r) in cache.inc_rows.iter().enumerate() {
                            dl_s[r] = rhs_s[n_f + ri];
                        }
                        let mut dvl_s = vec![0.0; n_p];
                        let mut dvu_s = vec![0.0; n_p];
                        for &j in &cache.free_vars {
                            if var_st[j] != ConstraintState::SemiActive {
                                continue;
                            }
                            if lay.has_x_lo[j] {
                                let r_lo = (x[j] - lay.x_lo[j]) * vl[j] - mu;
                                dvl_s[j] = -(r_lo + vl_old[j] * dx_s[j]) / (x_old[j] - lay.x_lo[j]);
                            }
                            if lay.has_x_hi[j] {
                                let r_hi = (lay.x_hi[j] - x[j]) * vu[j] - mu;
                                dvu_s[j] = -(r_hi - vu_old[j] * dx_s[j]) / (lay.x_hi[j] - x_old[j]);
                            }
                        }
                        let mut ds_s = vec![0.0; m];
                        let mut dvsl_s = vec![0.0; m];
                        let mut dvsu_s = vec![0.0; m];
                        for &r in &cache.inc_rows {
                            if lay.slack_of_row[r].is_some()
                                && ineq_st[r] == ConstraintState::SemiActive
                            {
                                let dsr = c_diag_full[r] * (dl_s[r] + eta_s[r]);
                                ds_s[r] = dsr;
                                if lay.has_c_lo[r] {
                                    let r_lo = (s[r] - lay.c_lo[r]) * vsl[r] - mu;
                                    dvsl_s[r] =
                                        -(r_lo + vsl_old[r] * dsr) / (s_old[r] - lay.c_lo[r]);
                                }
                                if lay.has_c_hi[r] {
                                    let r_hi = (lay.c_hi[r] - s[r]) * vsu[r] - mu;
                                    dvsu_s[r] =
                                        -(r_hi - vsu_old[r] * dsr) / (lay.c_hi[r] - s_old[r]);
                                }
                            }
                        }
                        let sh = StepSA {
                            dx: dx_s,
                            ds: ds_s,
                            dl: dl_s,
                            dvl: dvl_s,
                            dvu: dvu_s,
                            dvsl: dvsl_s,
                            dvsu: dvsu_s,
                        };
                        let finite_sh = sh.dx.iter().all(|v| v.is_finite())
                            && sh.ds.iter().all(|v| v.is_finite())
                            && sh.dl.iter().all(|v| v.is_finite())
                            && sh.dvl.iter().all(|v| v.is_finite())
                            && sh.dvu.iter().all(|v| v.is_finite())
                            && sh.dvsl.iter().all(|v| v.is_finite())
                            && sh.dvsu.iter().all(|v| v.is_finite());
                        let sh_norm = inf_norm(&sh.dx);
                        if finite_sh && sh_norm <= (alpha * step_norm).max(1e-12) {
                            let (a_sh, a_du_sh) = fraction_to_boundary_sa(
                                &lay, &x, &s, &vl, &vu, &vsl, &vsu, &var_st, &ineq_st, &sh, tau,
                            );
                            if a_sh.is_finite() && a_du_sh.is_finite() && a_sh >= 0.5 {
                                let x_sh: Vec<f64> =
                                    x.iter().zip(&sh.dx).map(|(a, b)| a + a_sh * b).collect();
                                let mut s_sh: Vec<f64> =
                                    s.iter().zip(&sh.ds).map(|(a, b)| a + a_sh * b).collect();
                                if let Some((f_sh, c_sh)) = trial_sa(nlp, &lay, &x_sh) {
                                    let th_sh = theta_l1_sa(&lay, &c_sh, &s_sh, &ineq_st);
                                    let ph_sh =
                                        barrier_sa(&lay, &x_sh, &s_sh, f_sh, &var_st, &ineq_st, mu);
                                    if th_sh <= th_cur.max(opts.tol)
                                        && (th_sh < th_cur || ph_sh < ph_cur)
                                        && rf.accept(a_sh, th_sh, ph_sh, &filter).is_some()
                                    {
                                        if let Ok(e_sh) = eval_sa(nlp, &lay, &x_sh) {
                                            for &r in &lay.ineq_rows {
                                                if ineq_st[r] == ConstraintState::Inactive {
                                                    s_sh[r] = e_sh.c_val[r];
                                                }
                                            }
                                            for r in 0..m {
                                                lambda[r] += a_sh * sh.dl[r];
                                            }
                                            for j in 0..n_p {
                                                if var_st[j] == ConstraintState::SemiActive {
                                                    if lay.has_x_lo[j] {
                                                        vl[j] = clamp_mult(
                                                            vl[j] + a_du_sh * sh.dvl[j],
                                                            x_sh[j] - lay.x_lo[j],
                                                        );
                                                    }
                                                    if lay.has_x_hi[j] {
                                                        vu[j] = clamp_mult(
                                                            vu[j] + a_du_sh * sh.dvu[j],
                                                            lay.x_hi[j] - x_sh[j],
                                                        );
                                                    }
                                                }
                                            }
                                            for &r in &lay.ineq_rows {
                                                if ineq_st[r] == ConstraintState::SemiActive {
                                                    if lay.has_c_lo[r] {
                                                        vsl[r] = clamp_mult(
                                                            vsl[r] + a_du_sh * sh.dvsl[r],
                                                            s_sh[r] - lay.c_lo[r],
                                                        );
                                                    }
                                                    if lay.has_c_hi[r] {
                                                        vsu[r] = clamp_mult(
                                                            vsu[r] + a_du_sh * sh.dvsu[r],
                                                            lay.c_hi[r] - s_sh[r],
                                                        );
                                                    }
                                                }
                                            }
                                            x = x_sh;
                                            s = s_sh;
                                            e = e_sh;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        hess_state.update(&lay, &x_old, &e_old, &x, &e, &lambda);

        last = (alpha, a_du_eff, trials, dw);
        last_ho = ho_accepted;
        ctx.iter += 1;
        local_iter += 1;
    }
}

/// Solve the NLP defined by `d` with the hybrid semi-active-set method.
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
    for j in 0..n_free {
        let lo = nlp.lower()[j];
        let hi = nlp.upper()[j];
        if lo.is_finite() && x_init[j] < lo {
            x_init[j] = lo;
        }
        if hi.is_finite() && x_init[j] > hi {
            x_init[j] = hi;
        }
    }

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

    let mut ctx = CtxSA {
        start,
        iter: 0,
        log: Vec::new(),
        restorations: 0,
        stats: ActiveSetStats::default(),
        halley_stats: HigherOrderStats::default(),
    };

    // ---- Phase 0: short-budget reduced-space active-set opening for LPs / QPs ----
    // On linear and quadratic problems (LP, QP, MILP/MIQP B&B relaxations), a single reduced-space
    // active-set QP solve identifies the exact optimal vertex/face in 1–2 major iterations with
    // zero barrier overhead. If the probe exceeds its tiny pivot/time budget (e.g. degenerate LPs
    // or infeasible/hard subproblems), we hand off immediately to the condensed-slack semi-active
    // barrier loop. Nonlinear problems go straight to the semi-active barrier solver to avoid
    // nonconvex local-optimum traps and wasted probe iterations.
    let dim0 = n_free + nlp.m();
    let probe_cfg = if nlp.is_qp() {
        let m_per = if dim0 <= 200 {
            24
        } else if dim0 <= 2000 {
            12
        } else {
            6
        };
        Some(ActiveSetProbe {
            max_major: 2,
            max_minor_per_major: m_per,
            max_minor_total: m_per + 4,
            max_time: opts.max_time.min(0.25),
        })
    } else {
        None
    };

    let o = if let Some(pb) = probe_cfg {
        let po = try_active_set_probe(&mut nlp, x_init.clone(), opts, pb, start)?;
        ctx.stats.minor_iterations += po.stats.minor_iterations;
        ctx.stats.working_set_changes += po.stats.working_set_changes;
        ctx.stats.symbolic_rebuilds += po.stats.symbolic_rebuilds;
        ctx.stats.factorizations += po.stats.factorizations;
        ctx.halley_stats.attempted += po.halley_stats.attempted;
        ctx.halley_stats.accepted += po.halley_stats.accepted;
        if let Some(hit) = po.hit {
            ctx.iter = po.iterations;
            ctx.log = po.log;
            OutSA {
                x: hit.x,
                c_val: hit.c_val,
                lambda: hit.lambda,
                vl: hit.vl,
                vu: hit.vu,
                exit: ExitSA::Converged,
                scaled_error: hit.scaled_error,
                inf_du: hit.inf_du,
                compl: hit.compl,
                active_count: hit.active_count,
                semi_active_count: 0,
                acceptable: None,
            }
        } else {
            run_semi_active(&mut nlp, x_init, opts, &mut ctx, None)?.or_acceptable()
        }
    } else {
        run_semi_active(&mut nlp, x_init, opts, &mut ctx, None)?.or_acceptable()
    };
    ctx.stats.active_constraints = o.active_count;
    ctx.stats.semi_active_constraints = o.semi_active_count;
    let iter = ctx.iter;
    let status = match o.exit {
        ExitSA::Converged => SolveStatus::Converged,
        ExitSA::Acceptable => SolveStatus::Acceptable,
        ExitSA::MaxIterations => SolveStatus::MaxIterations,
        ExitSA::TimeLimit => SolveStatus::TimeLimit,
        ExitSA::LineSearchFailed => SolveStatus::LineSearchFailed,
        ExitSA::RegularizationFailed => SolveStatus::RegularizationFailed,
        ExitSA::Diverged => SolveStatus::Diverged,
        ExitSA::LinearSolverFailed(s) => SolveStatus::LinearSolverFailed(s),
        ExitSA::LocallyInfeasible => SolveStatus::LocallyInfeasible,
        ExitSA::RestorationFailed | ExitSA::Returned => SolveStatus::RestorationFailed,
        ExitSA::TinyStep { feasible: true } => SolveStatus::Acceptable,
        ExitSA::TinyStep { feasible: false } => SolveStatus::LineSearchFailed,
    };

    let mut z_final = vec![0.0; nlp.n()];
    z_final[..n_free].copy_from_slice(&o.x);
    for (r, slack) in nlp.slack_of.iter().enumerate() {
        if let Some(scol) = *slack {
            z_final[scol] = o.c_val[r];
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
    let act = o.active_count;
    let semi = o.semi_active_count;
    let message = match &status {
        SolveStatus::Converged => format!(
            "converged in {iter} semi-active iterations (active={act}, semi-active={semi}, scaled KKT error {:.2e})",
            o.scaled_error
        ),
        SolveStatus::Acceptable => format!(
            "solved to an acceptable level in {iter} semi-active iterations (active={act}, semi-active={semi}, scaled KKT error {:.2e})",
            o.scaled_error
        ),
        SolveStatus::MaxIterations => format!("maximum iterations ({}) reached", opts.max_iter),
        SolveStatus::TimeLimit => "time limit reached".to_string(),
        SolveStatus::LineSearchFailed => {
            format!("line search failed at iteration {iter} (primal infeasibility {inf_pr:.3e})")
        }
        SolveStatus::RegularizationFailed => "KKT regularization failed".to_string(),
        SolveStatus::Diverged => format!("iterates diverged at iteration {iter}"),
        SolveStatus::LinearSolverFailed(s) => format!("linear solver failed: {s}"),
        SolveStatus::LocallyInfeasible => format!(
            "converged to a point of locally minimal infeasibility ({inf_pr:.3e}); the problem may be infeasible"
        ),
        SolveStatus::RestorationFailed => format!(
            "feasibility restoration failed at iteration {iter} (primal infeasibility {inf_pr:.3e}, {resto} restoration(s))"
        ),
        SolveStatus::ComplementarityFailed => unreachable!(),
    };

    let intermediates = d
        .compiled()
        .evaluate_intermediates_lenient(&x, p)
        .map(|(v, _)| v)
        .unwrap_or_default();
    let final_mu = ctx.log.last().map_or(0.0, |r| r.mu);
    Ok(SolveReport {
        status,
        x,
        objective: f,
        constraints: c,
        intermediates,
        lambda: lam_unscaled,
        z_lower: z_lower.into_iter().map(|v| v / nlp.obj_scale).collect(),
        z_upper: z_upper.into_iter().map(|v| v / nlp.obj_scale).collect(),
        iterations: iter,
        primal_infeasibility: inf_pr.max(0.0),
        dual_infeasibility: o.inf_du / nlp.obj_scale,
        complementarity: o.compl / nlp.obj_scale,
        scaled_error: o.scaled_error,
        mu: final_mu,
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
