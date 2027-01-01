//! Robust primal-dual interior-point method: filter line search and feasibility restoration
//! (Phase 4, ADR-0007 robust track).
//!
//! Algorithm A of A. Wächter and L. T. Biegler, "On the implementation of an interior-point
//! filter line-search algorithm for large-scale nonlinear programming", Math. Program. 106
//! (2006) 25–57: barrier problem and primal-dual step (§2.1–2.3), filter line search with the
//! switching condition and Armijo test (§2.3, eqs. 18–23), second-order correction (§2.4),
//! inertia correction (§3.1), feasibility restoration as its own NLP (§3.3), initialization
//! (§3.6). The method runs over any [`Nlp`]; the restoration phase is the same method applied to
//! [`RestorationNlp`]. Deviations and constants: `docs/numerical/filter-line-search.md`.
//!
//! The KKT system is factored densely up to n + m = 50 (`kkt::AUTO_DENSE_MAX`) and by the sparse `LDLᵀ` above
//! (`crate::kkt`, `SolveOptions::linear_solver`).

#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_linalg::{DenseMatrix, Ldlt, LinalgError, SparseLdlt};

use crate::bfgs::{CompactLbfgs, DenseBfgs, HessianApproximation, LowRankHessian};
use crate::halley::{
    chebyshev_rhs, combine_corrector, full_halley_rhs, midpoint_state, recover_chebyshev_bounds,
    recover_full_halley_bounds, recover_shamanskii_bounds, shamanskii_rhs, sym_spmv, GateState,
    HigherOrderGate, HigherOrderStats, HigherOrderStep, LimitedHosu, SchnabelFrank, StepMethod,
    ThirdOrderSource,
};
use crate::kkt::{Kkt, RESIDUAL_RATIO_MAX, RESIDUAL_RATIO_SINGULAR};

/// A solve whose residual ratio stays above this after refinement, stronger pivoting and one
/// "treat as singular" perturbation is never used as a step: the inertia correction goes on
/// raising δw instead (review O-03). Below it the step is taken as before.
const RESIDUAL_RATIO_UNUSABLE: f64 = 1e-2;

use crate::ipm::{
    IterationRecord, LinearSolver, MuStrategy, SolveOptions, SolveReport, SolveStatus,
};
use crate::nlp::{ModelNlp, Nlp, RestorationNlp, RESTORATION_RHO};

// Barrier and step (W&B 2006 §3, same values as the interim method).
const MU0: f64 = 0.1;
const KAPPA_EPS: f64 = 10.0;
const KAPPA_MU: f64 = 0.2;
const THETA_MU: f64 = 1.5;
const TAU_MIN: f64 = 0.99;
const KAPPA_1: f64 = 1e-2;
const KAPPA_2: f64 = 1e-2;
const KAPPA_SIGMA: f64 = 1e10;
const S_MAX: f64 = 100.0;
const DIVERGE: f64 = 1e20;
/// Weight of the linear damping term for variables with only one finite bound (IPOPT
/// `kappa_d`, W&B 2006 §3.7). Without it the barrier pushes a variable that the objective and
/// constraints leave flat (an unused variable with `lb` only, say) toward infinity until the
/// iterates diverge (review N-01, 2026-12-15).
const KAPPA_D: f64 = 1e-5;
/// A trial point whose barrier objective rises by more than this many orders of magnitude above
/// the reference value is rejected (IPOPT `obj_max_inc`, `FilterLSAcceptor`): the filter would
/// otherwise accept h-type steps that blow the objective up while θ falls (review N-02).
const OBJ_MAX_INC: f64 = 5.0;
// Adaptive barrier update (IPOPT `mu_strategy adaptive` with `mu_oracle probing` or
// `quality-function`, `fixed_mu_oracle average_compl`, `adaptive_mu_globalization
// obj-constr-filter`; Nocedal, Wächter & Waltz, SIAM J. Optim. 19 (2009) 1674–1693; review N-14).
/// μ never exceeds this multiple of the average complementarity at the first iterate (`mu_max_fact`).
const MU_MAX_FACT: f64 = 1e3;
/// Floor of μ in the free mode (`mu_min`), lowered further for a tight tolerance.
const MU_MIN_FREE: f64 = 1e-11;
/// Complementarity tolerance of IPOPT (`compl_inf_tol`), which also bounds `mu_min`.
const COMPL_INF_TOL: f64 = 1e-4;
/// Range of the centering parameter σ = μ / (average complementarity) (`sigma_min`, `sigma_max`).
const SIGMA_MIN: f64 = 1e-6;
const SIGMA_MAX: f64 = 100.0;
/// Golden-section search for σ (`quality_function_max_section_steps`,
/// `quality_function_section_sigma_tol`).
const QF_SECTION_STEPS: usize = 8;
const QF_SIGMA_TOL: f64 = 1e-2;
/// Margin of the objective/constraint filter that decides whether the free mode makes progress
/// (`filter_margin_fact`, `filter_max_margin`).
const MU_FILTER_MARGIN_FACT: f64 = 1e-5;
const MU_FILTER_MAX_MARGIN: f64 = 1.0;
/// μ on entering the monotone mode, relative to the average complementarity
/// (`adaptive_mu_monotone_init_factor`).
const MU_MONOTONE_INIT: f64 = 0.8;
// Filter line search (W&B §2.3 and Table 1 of §4).
const GAMMA_THETA: f64 = 1e-5;
const GAMMA_PHI: f64 = 1e-8;
const DELTA: f64 = 1.0;
const S_THETA: f64 = 1.1;
const S_PHI: f64 = 2.3;
const ETA_PHI: f64 = 1e-4;
const GAMMA_ALPHA: f64 = 0.05;
const SOC_MAX: usize = 4;
const KAPPA_SOC: f64 = 0.99;
const KAPPA_RESTO: f64 = 0.9;
/// Relative primal step below which a rejected step at a feasible point is taken anyway.
const STALL_STEP: f64 = 1e-12;
// Acceptable level (IPOPT `acceptable_tol`, `acceptable_iter`, `acceptable_constr_viol_tol`,
// `acceptable_compl_inf_tol` at their defaults; review R-07). `acceptable_tol` is an absolute
// 1e-6, not a multiple of `tol`: with GEKKO's RTOL = 1e-6 a multiple stopped slow escapes from
// saddle points (test_bspline) early. It is never below `tol`.
const ACCEPTABLE_TOL: f64 = 1e-6;
const ACCEPTABLE_ITER: usize = 15;
/// Level of the iterate kept for a failing run (IPOPT's `RestoreAcceptablePoint`; review O-02):
/// `max(ACCEPTABLE_FALLBACK_FACTOR · tol, ACCEPTABLE_TOL)`. It is separate from the early-stop level above, which
/// equals `tol` at GEKKO's default RTOL = 1e-6 and so never held: a run that failed after
/// passing close to the solution had no point to fall back to. The fallback level only applies
/// once a run has failed, so it cannot stop a healthy run early. IPOPT's defaults put
/// `acceptable_tol` 100× above `tol`.
const ACCEPTABLE_FALLBACK_FACTOR: f64 = 100.0;
const ACCEPTABLE_CONSTR_VIOL: f64 = 1e-2;
const ACCEPTABLE_COMPL: f64 = 1e-2;
/// Largest constraint violation at which a tiny step is taken without a line search (IPOPT
/// `DetectTinyStep`).
const TINY_STEP_MAX_VIOLATION: f64 = 1e-4;
// Soft restoration (IPOPT options `soft_resto_pderror_reduction_factor`, `max_soft_resto_iters`,
// documented defaults): before the restoration phase, try the fraction-to-boundary step if it
// reduces the primal-dual error of the barrier problem.
const SOFT_RESTO_FACTOR: f64 = 0.9999;
const SOFT_RESTO_MAX: usize = 10;
// Watchdog (IPOPT `watchdog_shortened_iter_trigger`, `watchdog_trial_iter_max`; Chamberlain,
// Powell, Lemarechal & Pedersen, Math. Prog. Study 16 (1982) 1–17).
const WATCHDOG_TRIGGER: usize = 10;
const WATCHDOG_TRIALS: usize = 3;
// Inertia correction (W&B §3.1; δc growth as in the interim method).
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
/// Consecutive iterations needing δc after which the Jacobian is treated as degenerate (R-01).
const DEGENERATE_ITERS: usize = 3;
/// While degenerate, δc = 0 is tried again on every iteration divisible by this.
const DEGENERATE_RETRY: usize = 10;
// Multipliers (W&B §3.6).
const LAMBDA_MAX: f64 = 1e3;
const LAMBDA_RESET: f64 = 1e6;
const LS_REG: f64 = 1e-10;
const BOUND_MULT_RESET: f64 = 1e3;
/// Largest objective gradient at the start before the objective is scaled down (W&B §3.8).
const OBJ_SCALE_MAX_GRADIENT: f64 = 100.0;
/// First weight of the complementarity penalty, relative to the scaled objective (whose
/// gradient is at most [`OBJ_SCALE_MAX_GRADIENT`]); docs/numerical/complementarity.md.
const PENALTY_WEIGHT0: f64 = 10.0;
/// Factor the penalty weight grows by while a slot stays above [`PENALTY_SLOT_TOL`].
const PENALTY_GROWTH: f64 = 10.0;
/// Number of penalty weights tried.
const PENALTY_ROUNDS: usize = 6;
/// A complementarity slot (`w = a · b`, or an elastic slot) counts as zero at or below this value.
pub const PENALTY_SLOT_TOL: f64 = 1e-8;
/// A round stops the loop early only when every slot is at or below this fraction of
/// [`PENALTY_SLOT_TOL`]. At a biactive point the barrier keeps a slot near μ / ρ, which is
/// exactly 1e-8 at ρ = 10 and the final μ = 1e-7 of the default tol = 1e-6, so a test at the
/// tolerance itself was decided by rounding (min2 at p = 15 stopped at 2.6e-4 from 15 or went
/// on to 8e-5, depending on the last bit).
const PENALTY_SLOT_STOP: f64 = 0.5;
/// Barrier parameter that a penalty round after the first starts from, warm-started from the
/// previous converged round's primal and dual point (review O-05; IPOPT's warm-start practice
/// of a small `mu_init`). A cold start at [`MU0`] re-centred the converged point and spent about
/// six iterations returning to it.
const WARM_MU0: f64 = 1e-5;
/// Bound push of a warm start (IPOPT `warm_start_bound_push` is 1e-3 by default and is
/// usually lowered for warm starts; κ₁ = 1e-2 of a cold start would undo the converged point).
const WARM_BOUND_PUSH: f64 = 1e-9;

/// The filter: forbidden regions `{θ ≥ θⱼ and φ ≥ φⱼ}` plus `θ ≥ θ_max` (W&B eq. 18–21).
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

/// The acceptance test of W&B eqs. 19–21 against a reference iterate.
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
    /// `Some(true)`: f-type (Armijo) step; `Some(false)`: h-type step; `None`: rejected.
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

/// IPOPT's `obj_max_inc` test (review N-02): `ph` exceeds `phi` by more than
/// `OBJ_MAX_INC + max(1, log10|phi|)` orders of magnitude.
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

/// Saved iterate while the watchdog takes unchecked full steps.
struct Watchdog {
    z: Vec<f64>,
    lambda: Vec<f64>,
    vl: Vec<f64>,
    vu: Vec<f64>,
    filter: Filter,
    r: Ref,
    alpha: f64,
    left: usize,
}

/// How one run of the method ended.
#[derive(Clone, Debug, PartialEq)]
enum Exit {
    Converged,
    MaxIterations,
    TimeLimit,
    LineSearchFailed,
    RegularizationFailed,
    Diverged,
    LinearSolverFailed(String),
    /// Restoration mode only: the inner point is acceptable to the original filter.
    Returned,
    LocallyInfeasible,
    RestorationFailed,
    /// Stopped at an acceptable point (R-07): the acceptable test held for `ACCEPTABLE_ITER`
    /// iterations in a row, or a later failure went back to the last acceptable iterate.
    Acceptable,
    /// A tiny step (at the rounding level) was taken with μ already at its floor (IPOPT's
    /// `STOP_AT_TINY_STEP`; review O-01): no later iterate can be better. `feasible` when the
    /// primal infeasibility is within `tol`.
    TinyStep {
        feasible: bool,
    },
}

/// Restoration mode: when to hand the point back to the original problem (W&B §3.3).
struct Hook<'f> {
    theta_r: f64,
    filter: &'f Filter,
    mu: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

struct Start {
    z: Vec<f64>,
    lambda: Option<Vec<f64>>,
    vl: Vec<f64>,
    vu: Vec<f64>,
    mu: f64,
}

struct Ctx {
    start: Instant,
    iter: usize,
    log: Vec<IterationRecord>,
    restorations: usize,
    halley_stats: HigherOrderStats,
}

#[derive(Clone)]
struct Out {
    z: Vec<f64>,
    lambda: Vec<f64>,
    vl: Vec<f64>,
    vu: Vec<f64>,
    mu: f64,
    exit: Exit,
    scaled_error: f64,
    inf_du: f64,
    compl: f64,
    /// The last iterate that passed the acceptable test (top-level runs only).
    acceptable: Option<Box<Out>>,
}

impl Out {
    /// IPOPT's `RestoreAcceptablePoint` (review R-07): a run that fails after passing an
    /// acceptable point ends there, as "solved to an acceptable level".
    fn or_acceptable(mut self) -> Out {
        let failed = matches!(
            self.exit,
            Exit::LineSearchFailed
                | Exit::RegularizationFailed
                | Exit::Diverged
                | Exit::LinearSolverFailed(_)
                | Exit::RestorationFailed
                | Exit::TinyStep { feasible: false }
        );
        match self.acceptable.take() {
            Some(mut a) if failed => {
                a.exit = Exit::Acceptable;
                *a
            }
            _ => self,
        }
    }
}

struct Ev {
    f: f64,
    grad: Vec<f64>,
    g: Vec<f64>,
    jac: Vec<f64>,
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn one_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}

fn eval(nlp: &mut dyn Nlp, z: &[f64]) -> Result<Ev, ModelError> {
    let (n, m) = (nlp.n(), nlp.m());
    let mut grad = vec![0.0; n];
    let f = nlp.gradient(z, &mut grad)?;
    let mut g = vec![0.0; m];
    let mut jac = vec![0.0; nlp.jacobian_structure().len()];
    nlp.jacobian(z, &mut g, &mut jac)?;
    Ok(Ev { f, grad, g, jac })
}

fn trial(nlp: &mut dyn Nlp, z: &[f64]) -> Option<(f64, Vec<f64>)> {
    let f = nlp.objective(z).ok()?;
    let mut g = vec![0.0; nlp.m()];
    nlp.constraints(z, &mut g).ok()?;
    (f.is_finite() && g.iter().all(|v| v.is_finite())).then_some((f, g))
}

/// Primal-dual error of the barrier problem, 1-norms of the Lagrangian gradient, the residuals
/// and the perturbed complementarity (for the soft restoration test).
#[allow(clippy::too_many_arguments)]
fn pd_error(
    nlp: &dyn Nlp,
    e: &Ev,
    z: &[f64],
    lambda: &[f64],
    vl: &[f64],
    vu: &[f64],
    lo: &[f64],
    hi: &[f64],
    mu: f64,
) -> f64 {
    let jt_l = jt_mul(nlp, &e.jac, lambda);
    let mut err = one_norm(&e.g);
    for k in 0..z.len() {
        err += (e.grad[k] + damping(lo[k], hi[k], mu) + jt_l[k] - vl[k] + vu[k]).abs();
        if lo[k].is_finite() {
            err += ((z[k] - lo[k]) * vl[k] - mu).abs();
        }
        if hi[k].is_finite() {
            err += ((hi[k] - z[k]) * vu[k] - mu).abs();
        }
    }
    err
}

fn jt_mul(nlp: &dyn Nlp, jac: &[f64], y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nlp.n()];
    for (&(r, c), v) in nlp.jacobian_structure().iter().zip(jac) {
        out[c] += v * y[r];
    }
    out
}

/// Gradient of the linear damping term `κ_d μ (z − lo)` (lower bound only) or
/// `κ_d μ (hi − z)` (upper bound only) for one variable (IPOPT; review N-01).
fn damping(lo: f64, hi: f64, mu: f64) -> f64 {
    match (lo.is_finite(), hi.is_finite()) {
        (true, false) => KAPPA_D * mu,
        (false, true) => -KAPPA_D * mu,
        _ => 0.0,
    }
}

fn barrier(z: &[f64], f: f64, lo: &[f64], hi: &[f64], mu: f64) -> f64 {
    let mut v = f;
    for k in 0..lo.len() {
        if lo[k].is_finite() {
            v -= mu * (z[k] - lo[k]).ln();
        }
        if hi[k].is_finite() {
            v -= mu * (hi[k] - z[k]).ln();
        }
        match (lo[k].is_finite(), hi[k].is_finite()) {
            (true, false) => v += KAPPA_D * mu * (z[k] - lo[k]),
            (false, true) => v += KAPPA_D * mu * (hi[k] - z[k]),
            _ => {}
        }
    }
    if v.is_nan() {
        f64::INFINITY
    } else {
        v
    }
}

/// The sparse factorization of the least-squares multiplier system, analyzed on first use.
///
/// It is first analyzed with the KKT matrix's elimination order (`shared`). The matrix is
/// quasi-definite, so that order is stable in exact arithmetic, but with the −LS_REG = −1e-10
/// constraint diagonal a constraint row eliminated before the variables it couples meets a pivot
/// of about −1e-10: measured on benchmark_jennings_test (IMODE 6) the estimate was rejected,
/// λ₀ fell back to 0 and the solve took 91 iterations instead of 23. So an estimate that fails
/// with the shared order is recomputed with the pattern's own minimum-degree order, which is then
/// kept for the run (the same factorization as before review O-10).
struct LsFactor {
    /// Elimination order to analyze with (the KKT's), or `None` to order the pattern itself.
    order: Option<Vec<usize>>,
    f: Option<SparseLdlt>,
    /// `f` was analyzed with the KKT's order.
    shared: bool,
}

impl LsFactor {
    fn new(order: Option<&[usize]>) -> Self {
        Self {
            order: order.map(<[usize]>::to_vec),
            f: None,
            shared: false,
        }
    }

    /// The analysis of `coords` (the same pattern on every call of one run).
    fn analyzed(&mut self, dim: usize, coords: &[(usize, usize)]) -> Option<&mut SparseLdlt> {
        if self.f.is_none() {
            let f = match self.order.take() {
                Some(p) if p.len() == dim => {
                    self.shared = true;
                    SparseLdlt::analyze_ordered(dim, coords, p)
                }
                _ => {
                    self.shared = false;
                    SparseLdlt::analyze(dim, coords)
                }
            };
            self.f = Some(f.ok()?);
        }
        self.f.as_mut()
    }

    /// Drop a shared-order analysis (or a failed attempt at one) so that the next call orders
    /// the pattern itself. Returns whether there was one.
    fn unshare(&mut self) -> bool {
        if self.shared {
            self.f = None;
            self.shared = false;
            true
        } else {
            false
        }
    }
}

/// Solve the least-squares system with `f`: `None` if the factor has zero pivots (review O-07:
/// such a factor is only good for its inertia, and its solve gave wrong but bounded multipliers
/// that passed the LAMBDA_MAX filter) or the residual is not small.
fn ls_solve(f: &mut SparseLdlt, vals: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    if f.factor(vals).ok()?.zero > 0 {
        return None;
    }
    let mut x = b.to_vec();
    f.solve(&mut x, 3).ok()?;
    let inf = |v: &[f64]| v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let r: Vec<f64> = b.iter().zip(f.mul(&x)).map(|(a, c)| a - c).collect();
    (inf(&r) <= 1e-8 * (inf(b) + inf(&x))).then_some(x)
}

/// Least-squares constraint multipliers (W&B §3.6, eq. 36).
///
/// Uses the same dense/sparse choice as the KKT factorization (`kkt::use_sparse`), so
/// `LinearSolver::Sparse` never builds a dense `n + m` matrix here.
fn ls_multipliers(
    nlp: &dyn Nlp,
    e: &Ev,
    vl: &[f64],
    vu: &[f64],
    choice: LinearSolver,
    ls: &mut LsFactor,
) -> Option<Vec<f64>> {
    let (n, m) = (nlp.n(), nlp.m());
    let mut rhs: Vec<f64> = (0..n)
        .map(|k| -(e.grad[k] - vl[k] + vu[k]))
        .chain(std::iter::repeat(0.0).take(m))
        .collect();
    if !crate::kkt::use_sparse(choice, n + m) {
        let mut a = DenseMatrix::zeros(n + m);
        for k in 0..n {
            a.add(k, k, 1.0);
        }
        for (&(r, c), v) in nlp.jacobian_structure().iter().zip(&e.jac) {
            a.add(n + r, c, *v);
        }
        for r in 0..m {
            a.add(n + r, n + r, -LS_REG);
        }
        Ldlt::factor(&a).ok()?.solve(&mut rhs).ok()?;
    } else {
        let coords: Vec<(usize, usize)> = (0..n)
            .map(|k| (k, k))
            .chain(nlp.jacobian_structure().iter().map(|&(r, c)| (n + r, c)))
            .chain((0..m).map(|r| (n + r, n + r)))
            .collect();
        let vals: Vec<f64> = std::iter::repeat(1.0)
            .take(n)
            .chain(e.jac.iter().copied())
            .chain(std::iter::repeat(-LS_REG).take(m))
            .collect();
        loop {
            let x = match ls.analyzed(n + m, &coords) {
                Some(f) => ls_solve(f, &vals, &rhs),
                None => None,
            };
            // With the shared order, an estimate that would be discarded (failed, or above
            // LAMBDA_MAX) is retried with the pattern's own order (see `LsFactor`).
            let usable = x
                .as_ref()
                .is_some_and(|x| x[n..].iter().all(|v| v.abs() <= LAMBDA_MAX));
            if !usable && ls.unshare() {
                continue;
            }
            rhs = x?;
            break;
        }
    }
    let lam = rhs.split_off(n);
    lam.iter().all(|v| v.is_finite()).then_some(lam)
}

/// Push a point strictly inside its bounds (W&B §3.6, eq. 34–35).
fn push_inside(z: &mut [f64], lo: &[f64], hi: &[f64]) {
    push_inside_by(z, lo, hi, KAPPA_1, KAPPA_2);
}

/// [`push_inside`] with the push constants `k1` (absolute) and `k2` (fraction of the range).
fn push_inside_by(z: &mut [f64], lo: &[f64], hi: &[f64], k1: f64, k2: f64) {
    for k in 0..z.len() {
        let (l, u) = (lo[k], hi[k]);
        let both = l.is_finite() && u.is_finite();
        let pl = if both {
            (k1 * l.abs().max(1.0)).min(k2 * (u - l))
        } else {
            k1 * l.abs().max(1.0)
        };
        let pu = if both {
            (k1 * u.abs().max(1.0)).min(k2 * (u - l))
        } else {
            k1 * u.abs().max(1.0)
        };
        if l.is_finite() {
            z[k] = z[k].max(l + pl);
        }
        if u.is_finite() {
            z[k] = z[k].min(u - pu);
        }
    }
}

/// The affine-scaling and centering directions at one iterate, from which IPOPT's probing
/// (`ProbingMuOracle`) or quality-function oracle (`QualityFunctionMuOracle`) picks the
/// centering parameter σ. The
/// direction for μ = σ · (average complementarity) is `aff + σ · cen`, in every component.
struct QualityFunction<'a> {
    z: &'a [f64],
    lo: &'a [f64],
    hi: &'a [f64],
    vl: &'a [f64],
    vu: &'a [f64],
    tau: f64,
    /// ‖∇L‖² / n and ‖c‖² / m at the iterate (2-norm squared, per element).
    dual2: f64,
    primal2: f64,
    nb: usize,
    dz: [Vec<f64>; 2],
    dvl: [Vec<f64>; 2],
    dvu: [Vec<f64>; 2],
}

impl QualityFunction<'_> {
    /// The quality function at σ: the linearised dual and primal infeasibility left after the
    /// fraction-to-boundary step, plus the complementarity actually reached (all 2-norm squared,
    /// per element), as in IPOPT's `CalculateQualityFunction` without centrality or balancing term.
    fn eval(&self, sigma: f64) -> f64 {
        let n = self.z.len();
        let (mut ap, mut ad) = (1.0f64, 1.0f64);
        let comb = |d: &[Vec<f64>; 2], k: usize| d[0][k] + sigma * d[1][k];
        for k in 0..n {
            let dz = comb(&self.dz, k);
            if self.lo[k].is_finite() {
                if dz < 0.0 {
                    ap = ap.min(-self.tau * (self.z[k] - self.lo[k]) / dz);
                }
                let dv = comb(&self.dvl, k);
                if dv < 0.0 {
                    ad = ad.min(-self.tau * self.vl[k] / dv);
                }
            }
            if self.hi[k].is_finite() {
                if dz > 0.0 {
                    ap = ap.min(self.tau * (self.hi[k] - self.z[k]) / dz);
                }
                let dv = comb(&self.dvu, k);
                if dv < 0.0 {
                    ad = ad.min(-self.tau * self.vu[k] / dv);
                }
            }
        }
        let mut compl = 0.0;
        for k in 0..n {
            let dz = comb(&self.dz, k);
            if self.lo[k].is_finite() {
                let c = (self.z[k] - self.lo[k] + ap * dz) * (self.vl[k] + ad * comb(&self.dvl, k));
                compl += c * c;
            }
            if self.hi[k].is_finite() {
                let c = (self.hi[k] - self.z[k] - ap * dz) * (self.vu[k] + ad * comb(&self.dvu, k));
                compl += c * c;
            }
        }
        (1.0 - ad).powi(2) * self.dual2
            + (1.0 - ap).powi(2) * self.primal2
            + compl / self.nb.max(1) as f64
    }

    /// Mehrotra's probing rule (IPOPT `ProbingMuOracle`): σ = (μ_aff / ξ̄)³, μ_aff the average
    /// complementarity after the largest affine step that keeps the bounds (τ = 1).
    fn probing_sigma(&self, avg: f64) -> f64 {
        let n = self.z.len();
        let (mut ap, mut ad) = (1.0f64, 1.0f64);
        for k in 0..n {
            let dz = self.dz[0][k];
            if self.lo[k].is_finite() {
                if dz < 0.0 {
                    ap = ap.min(-(self.z[k] - self.lo[k]) / dz);
                }
                if self.dvl[0][k] < 0.0 {
                    ad = ad.min(-self.vl[k] / self.dvl[0][k]);
                }
            }
            if self.hi[k].is_finite() {
                if dz > 0.0 {
                    ap = ap.min((self.hi[k] - self.z[k]) / dz);
                }
                if self.dvu[0][k] < 0.0 {
                    ad = ad.min(-self.vu[k] / self.dvu[0][k]);
                }
            }
        }
        let mut sum = 0.0;
        for k in 0..n {
            let dz = self.dz[0][k];
            if self.lo[k].is_finite() {
                sum += (self.z[k] - self.lo[k] + ap * dz) * (self.vl[k] + ad * self.dvl[0][k]);
            }
            if self.hi[k].is_finite() {
                sum += (self.hi[k] - self.z[k] - ap * dz) * (self.vu[k] + ad * self.dvu[0][k]);
            }
        }
        let mu_aff = sum / self.nb.max(1) as f64;
        (mu_aff / avg).powi(3).min(SIGMA_MAX)
    }

    /// σ minimising the quality function, by IPOPT's rule: compare σ = 1 with σ just below 1 to
    /// pick the side, then a golden-section search on `[sigma_lo, sigma_up]` of that side.
    fn sigma(&self, avg: f64, mu_min: f64, mu_max: f64) -> f64 {
        let q1 = self.eval(1.0);
        let s1m = 1.0 - QF_SIGMA_TOL.max(1e-4);
        let q1m = self.eval(s1m);
        if q1m > q1 {
            let up = SIGMA_MAX.min(mu_max / avg);
            if 1.0 >= up {
                up
            } else {
                self.golden(up, None, 1.0, Some(q1))
            }
        } else {
            let lo = SIGMA_MIN.max(mu_min / avg);
            let up = lo.max(s1m).min(mu_max / avg);
            if lo >= up {
                lo
            } else {
                self.golden(up, Some(q1m), lo, None)
            }
        }
    }

    /// IPOPT's `PerformGoldenSection` (linear σ scale, `quality_function_section_qf_tol` = 0).
    /// An end point whose value is not known yet is passed as `None`.
    fn golden(&self, up_in: f64, q_up: Option<f64>, lo_in: f64, q_lo: Option<f64>) -> f64 {
        let g = (3.0 - 5.0f64.sqrt()) / 2.0;
        let (mut lo, mut up) = (lo_in, up_in);
        let mut m1 = lo + g * (up - lo);
        let mut m2 = lo + (1.0 - g) * (up - lo);
        let mut q1 = self.eval(m1);
        let mut q2 = self.eval(m2);
        let mut steps = 0;
        while up - lo >= QF_SIGMA_TOL * up && steps < QF_SECTION_STEPS {
            steps += 1;
            if q1 > q2 {
                lo = m1;
                m1 = m2;
                q1 = q2;
                m2 = lo + (1.0 - g) * (up - lo);
                q2 = self.eval(m2);
            } else {
                up = m2;
                m2 = m1;
                q2 = q1;
                m1 = lo + g * (up - lo);
                q1 = self.eval(m1);
            }
        }
        let (mut sigma, q) = if q1 < q2 { (m1, q1) } else { (m2, q2) };
        // An end of the original interval that was never moved may be better than the middle.
        if up == up_in {
            if q_up.unwrap_or_else(|| self.eval(up)) < q {
                sigma = up;
            }
        } else if lo == lo_in && q_lo.unwrap_or_else(|| self.eval(lo)) < q {
            sigma = lo;
        }
        sigma
    }
}

/// Affine-scaling and centering directions for the μ oracles, from the factored
/// KKT matrix of the current iterate (two extra solves). `None` if a solve fails.
#[allow(clippy::too_many_arguments)]
fn quality_function_mu<'a>(
    kkt: &Kkt,
    e: &Ev,
    dual: &[f64],
    z: &'a [f64],
    lo: &'a [f64],
    hi: &'a [f64],
    vl: &'a [f64],
    vu: &'a [f64],
    jt_l: &[f64],
    tau: f64,
    nb: usize,
    avg: f64,
) -> Option<QualityFunction<'a>> {
    let n = z.len();
    let m = e.g.len();
    // Affine step: the Newton step for μ = 0.
    let mut aff: Vec<f64> = (0..n)
        .map(|k| -(e.grad[k] + jt_l[k]))
        .chain(e.g.iter().map(|v| -v))
        .collect();
    kkt.solve(&mut aff).ok()?;
    // Centering step: the part of the right-hand side proportional to μ, at μ = avg.
    let mut cen: Vec<f64> = (0..n)
        .map(|k| {
            let mut c = -damping(lo[k], hi[k], avg);
            if lo[k].is_finite() {
                c += avg / (z[k] - lo[k]);
            }
            if hi[k].is_finite() {
                c -= avg / (hi[k] - z[k]);
            }
            c
        })
        .chain(std::iter::repeat(0.0).take(m))
        .collect();
    kkt.solve(&mut cen).ok()?;
    aff.truncate(n);
    cen.truncate(n);
    let mut dvl = [vec![0.0; n], vec![0.0; n]];
    let mut dvu = [vec![0.0; n], vec![0.0; n]];
    for k in 0..n {
        if lo[k].is_finite() {
            let s = z[k] - lo[k];
            dvl[0][k] = -vl[k] - vl[k] / s * aff[k];
            dvl[1][k] = avg / s - vl[k] / s * cen[k];
        }
        if hi[k].is_finite() {
            let s = hi[k] - z[k];
            dvu[0][k] = -vu[k] + vu[k] / s * aff[k];
            dvu[1][k] = avg / s + vu[k] / s * cen[k];
        }
    }
    let sq = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
    Some(QualityFunction {
        z,
        lo,
        hi,
        vl,
        vu,
        tau,
        dual2: sq(dual) / n.max(1) as f64,
        primal2: if m > 0 { sq(&e.g) / m as f64 } else { 0.0 },
        nb,
        dz: [aff, cen],
        dvl,
        dvu,
    })
}

/// Per-run Hessian state for [`run`]: exact second derivatives, dense damped BFGS, or compact
/// limited-memory BFGS.
enum HessianState {
    Exact { hv: Vec<f64>, hv_next: Vec<f64> },
    DenseBfgs { bfgs: DenseBfgs, hv: Vec<f64> },
    Lbfgs { lbfgs: CompactLbfgs },
}

impl HessianState {
    fn reset(&mut self) {
        match self {
            HessianState::Exact { .. } => {}
            HessianState::DenseBfgs { bfgs, .. } => bfgs.reset(),
            HessianState::Lbfgs { lbfgs } => lbfgs.reset(),
        }
    }

    /// Update the quasi-Newton Hessian approximation after moving from `(z_old, e_old)` to
    /// `(z_new, e_new)` with updated constraint multipliers `lambda_new`.
    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        nlp: &dyn Nlp,
        nb_bfgs: usize,
        z_old: &[f64],
        e_old: &Ev,
        z_new: &[f64],
        e_new: &Ev,
        lambda_new: &[f64],
    ) {
        if matches!(self, HessianState::Exact { .. }) || nb_bfgs == 0 {
            return;
        }
        let jt_old = jt_mul(nlp, &e_old.jac, lambda_new);
        let jt_new = jt_mul(nlp, &e_new.jac, lambda_new);
        let s: Vec<f64> = (0..nb_bfgs).map(|k| z_new[k] - z_old[k]).collect();
        let y: Vec<f64> = (0..nb_bfgs)
            .map(|k| (e_new.grad[k] + jt_new[k]) - (e_old.grad[k] + jt_old[k]))
            .collect();
        let z_scale = inf_norm(&z_new[..nb_bfgs]);
        match self {
            HessianState::DenseBfgs { bfgs, .. } => bfgs.update(&s, &y, z_scale),
            HessianState::Lbfgs { lbfgs } => lbfgs.update(&s, &y, z_scale),
            HessianState::Exact { .. } => {}
        }
    }
}

/// Validate that the requested higher-order step and third-order source are compatible with the
/// selected Hessian approximation.
fn validate_higher_order(opts: &SolveOptions) -> Result<(), ModelError> {
    if opts.step_method == StepMethod::Newton {
        return Ok(());
    }
    if opts.step_method == StepMethod::FullHalley {
        if opts.hessian_approximation != HessianApproximation::Exact {
            return Err(Diagnostic::new(
                ErrorKind::UnsupportedFeature,
                "full-matrix Halley requires exact Hessians; use step_method = chebyshev, halley, or halley-shamanskii with third_order = schnabel-frank for BFGS / L-BFGS",
            )
            .feature("solver.full_halley_hessian")
            .into());
        }
        if opts.third_order != ThirdOrderSource::Exact {
            return Err(Diagnostic::new(
                ErrorKind::UnsupportedFeature,
                "full-matrix Halley uses exact midpoint second derivatives (third_order = exact); use step_method = chebyshev, halley, or halley-shamanskii with hosu, schnabel-frank, or fd",
            )
            .feature("solver.full_halley_third_order")
            .into());
        }
    }
    if matches!(opts.third_order, ThirdOrderSource::Hosu { .. })
        && opts.hessian_approximation != HessianApproximation::Exact
    {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            "HOSU third-order approximation updates from exact Hessian differences and requires exact Hessians; use third_order = schnabel-frank with BFGS / L-BFGS",
        )
        .feature("solver.hosu_hessian")
        .into());
    }
    if opts.third_order == ThirdOrderSource::FiniteDifference
        && opts.hessian_approximation != HessianApproximation::Exact
    {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            "finite-difference third-order derivatives require exact Hessians; use third_order = schnabel-frank with BFGS / L-BFGS",
        )
        .feature("solver.fd_third_order_hessian")
        .into());
    }
    Ok(())
}

/// Effective third-order source for a solve: when BFGS / L-BFGS is selected without an explicit
/// third-order source (default `Exact`), fall back to first-order-only Schnabel–Frank so the
/// solver never invokes exact Hessian or third-order AD oracles.
fn effective_third_order(opts: &SolveOptions) -> ThirdOrderSource {
    if opts.hessian_approximation != HessianApproximation::Exact
        && opts.third_order == ThirdOrderSource::Exact
    {
        ThirdOrderSource::schnabel_frank()
    } else {
        opts.third_order
    }
}

/// Reusable scratch buffers for [`try_higher_order_step`] to avoid per-iteration heap traffic on
/// small NLPs and branch-and-bound nodes.
struct HigherOrderScratch {
    c_dd: Vec<f64>,
    tvvp: Vec<f64>,
    zt: Vec<f64>,
    lambda_h: Vec<f64>,
    vl_h: Vec<f64>,
    vu_h: Vec<f64>,
    dual_h: Vec<f64>,
    dual_damped_h: Vec<f64>,
    zt_s: Vec<f64>,
}

impl HigherOrderScratch {
    fn new(n: usize, m: usize) -> Self {
        Self {
            c_dd: vec![0.0; m],
            tvvp: vec![0.0; n],
            zt: vec![0.0; n],
            lambda_h: vec![0.0; m],
            vl_h: vec![0.0; n],
            vu_h: vec![0.0; n],
            dual_h: vec![0.0; n],
            dual_damped_h: vec![0.0; n],
            zt_s: vec![0.0; n],
        }
    }

    fn empty() -> Self {
        Self {
            c_dd: Vec::new(),
            tvvp: Vec::new(),
            zt: Vec::new(),
            lambda_h: Vec::new(),
            vl_h: Vec::new(),
            vu_h: Vec::new(),
            dual_h: Vec::new(),
            dual_damped_h: Vec::new(),
            zt_s: Vec::new(),
        }
    }
}

/// Per-run higher-order step state (HOSU tensor, Schnabel–Frank point history, midpoint KKT
/// factorization for Full Matrix Halley, reusable scratch buffers, and adaptive gating backoff).
struct HigherOrderState {
    enabled: bool,
    gate: GateState,
    hosu: Option<LimitedHosu>,
    /// Previous `(z, hv)` used to build `Y_k = H(z_k, λ_k) − H(z_{k−1}, λ_{k−1})`.
    hosu_prev: Option<(Vec<f64>, Vec<f64>)>,
    sf: Option<SchnabelFrank>,
    kkt_mid: Option<Kkt>,
    scratch: HigherOrderScratch,
}

impl HigherOrderState {
    fn new(
        resto: bool,
        is_quadratic: bool,
        opts: &SolveOptions,
        n: usize,
        m: usize,
        hess_struct: &[(usize, usize)],
        jac_struct: &[(usize, usize)],
    ) -> Result<Self, LinalgError> {
        // On LP/QP/MILP/MIQP models (`is_quadratic == true`), primal third-order derivatives and
        // constraint second derivatives vanish identically; adaptive-μ Newton is already exact for
        // the linear primal-dual block, so higher-order steps are automatically bypassed unless
        // the user explicitly forces `HigherOrderGate::Always`.
        let enabled = !resto
            && opts.step_method != StepMethod::Newton
            && (!is_quadratic || opts.higher_order_gate == HigherOrderGate::Always);
        if !enabled {
            return Ok(Self {
                enabled: false,
                gate: GateState::default(),
                hosu: None,
                hosu_prev: None,
                sf: None,
                kkt_mid: None,
                scratch: HigherOrderScratch::empty(),
            });
        }
        let third_order = effective_third_order(opts);
        let hosu = match third_order {
            ThirdOrderSource::Hosu { history }
                if matches!(
                    opts.step_method,
                    StepMethod::Chebyshev | StepMethod::Halley | StepMethod::HalleyShamanskii
                ) =>
            {
                Some(LimitedHosu::new(n, history, hess_struct.to_vec()))
            }
            _ => None,
        };
        let sf = match third_order {
            ThirdOrderSource::SchnabelFrank { history }
                if matches!(
                    opts.step_method,
                    StepMethod::Chebyshev | StepMethod::Halley | StepMethod::HalleyShamanskii
                ) =>
            {
                Some(SchnabelFrank::new(n, m, history, jac_struct.to_vec()))
            }
            ThirdOrderSource::Hosu { history }
                if m > 0
                    && matches!(
                        opts.step_method,
                        StepMethod::Chebyshev | StepMethod::Halley | StepMethod::HalleyShamanskii
                    ) =>
            {
                Some(SchnabelFrank::new(n, m, history, jac_struct.to_vec()))
            }
            _ => None,
        };
        let kkt_mid = if opts.step_method == StepMethod::FullHalley {
            Some(Kkt::new(n, m, hess_struct, jac_struct, opts.linear_solver)?)
        } else {
            None
        };
        Ok(Self {
            enabled: true,
            gate: GateState::default(),
            hosu,
            hosu_prev: None,
            sf,
            kkt_mid,
            scratch: HigherOrderScratch::new(n, m),
        })
    }

    fn reset(&mut self) {
        self.gate.reset();
        if let Some(h) = &mut self.hosu {
            h.reset();
        }
        self.hosu_prev = None;
        if let Some(sf) = &mut self.sf {
            sf.reset();
        }
    }

    fn is_ready(&self, opts: &SolveOptions) -> bool {
        if !self.enabled {
            return false;
        }
        match opts.step_method {
            StepMethod::Newton => false,
            StepMethod::FullHalley => self.kkt_mid.is_some(),
            StepMethod::Chebyshev | StepMethod::Halley | StepMethod::HalleyShamanskii => {
                match effective_third_order(opts) {
                    ThirdOrderSource::Exact | ThirdOrderSource::FiniteDifference => true,
                    ThirdOrderSource::Hosu { .. } => {
                        self.hosu.as_ref().is_some_and(LimitedHosu::is_ready)
                    }
                    ThirdOrderSource::SchnabelFrank { .. } => {
                        self.sf.as_ref().is_some_and(SchnabelFrank::is_ready)
                    }
                }
            }
        }
    }

    /// Update HOSU at the top of an iteration right after `hv_now = H(z, lambda)` has been freshly
    /// evaluated, using `Y_k = H(z_k, λ_k) − H(z_{k−1}, λ_{k−1})` directly so HOSU requires zero
    /// extra Hessian evaluations on constrained problems.
    fn update_hosu(&mut self, z: &[f64], hv_now: &[f64], hv_fresh: bool) {
        let Some(hosu) = &mut self.hosu else {
            return;
        };
        let Some((z_prev, hv_prev)) = self.hosu_prev.take() else {
            return;
        };
        if !hv_fresh {
            return;
        }
        let s: Vec<f64> = z.iter().zip(&z_prev).map(|(a, b)| a - b).collect();
        let y_hess: Vec<f64> = hv_now.iter().zip(&hv_prev).map(|(a, b)| a - b).collect();
        hosu.update(&s, &y_hess, inf_norm(z));
    }

    fn save_hosu_prev(&mut self, z: &[f64], hv: &[f64], hv_fresh: bool) {
        if self.hosu.is_some() {
            self.hosu_prev = if hv_fresh {
                Some((z.to_vec(), hv.to_vec()))
            } else {
                None
            };
        }
    }
}

/// Evaluate `J(z) d` via [`Nlp::jvp`] when available, otherwise via [`Nlp::jacobian`].
fn eval_jvp(nlp: &mut dyn Nlp, z: &[f64], d: &[f64], out: &mut [f64]) -> bool {
    if let Some(res) = nlp.jvp(z, d, out) {
        return res.is_ok();
    }
    let m = nlp.m();
    let mut g = vec![0.0; m];
    let mut jv = vec![0.0; nlp.jacobian_structure().len()];
    if nlp.jacobian(z, &mut g, &mut jv).is_err() {
        return false;
    }
    out.fill(0.0);
    for (&(r, c), &v) in nlp.jacobian_structure().iter().zip(&jv) {
        out[r] += v * d[c];
    }
    true
}

/// Evaluate `H(z, sigma, lambda) d` via [`Nlp::hvp`] when available, otherwise via
/// [`Nlp::hessian`].
fn eval_hvp(
    nlp: &mut dyn Nlp,
    z: &[f64],
    sigma: f64,
    lambda: &[f64],
    d: &[f64],
    out: &mut [f64],
) -> bool {
    if let Some(res) = nlp.hvp(z, sigma, lambda, d, out) {
        return res.is_ok();
    }
    let mut hv = vec![0.0; nlp.hessian_structure().len()];
    if nlp.hessian(z, sigma, lambda, &mut hv).is_err() {
        return false;
    }
    let res = sym_spmv(nlp.hessian_structure(), &hv, d, nlp.n());
    out.copy_from_slice(&res);
    true
}

/// Central directional finite-difference oracle for `c_dd[r] = dzᵀ ∇²gᵣ(z) dz` and
/// `tvvp = ∇³L(z, λ)[dz, dz] + 2 ∇²(dlambdaᵀ g) dz`.
#[allow(clippy::too_many_arguments)]
fn fd_third_order(
    nlp: &mut dyn Nlp,
    z: &[f64],
    lambda: &[f64],
    dz: &[f64],
    dlambda: &[f64],
    c_dd: &mut [f64],
    tvvp: &mut [f64],
) -> bool {
    let (n, m) = (z.len(), lambda.len());
    let d_norm = dz.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !d_norm.is_finite() {
        return false;
    }
    if d_norm <= 1e-30 {
        c_dd.fill(0.0);
        tvvp.fill(0.0);
        return true;
    }
    let h = 1e-5 * inf_norm(z).max(1.0);
    let t = h / d_norm;
    let z_p: Vec<f64> = z.iter().zip(dz).map(|(a, b)| a + t * b).collect();
    let z_m: Vec<f64> = z.iter().zip(dz).map(|(a, b)| a - t * b).collect();
    let lam_p: Vec<f64> = lambda
        .iter()
        .zip(dlambda)
        .map(|(a, b)| a + 2.0 * t * b)
        .collect();
    let lam_m: Vec<f64> = lambda
        .iter()
        .zip(dlambda)
        .map(|(a, b)| a - 2.0 * t * b)
        .collect();
    let inv = 0.5 / t;
    if m > 0 {
        let mut jp = vec![0.0; m];
        let mut jm = vec![0.0; m];
        if !eval_jvp(nlp, &z_p, dz, &mut jp) || !eval_jvp(nlp, &z_m, dz, &mut jm) {
            return false;
        }
        for r in 0..m {
            c_dd[r] = (jp[r] - jm[r]) * inv;
        }
    }
    let mut hp = vec![0.0; n];
    let mut hm = vec![0.0; n];
    if !eval_hvp(nlp, &z_p, 1.0, &lam_p, dz, &mut hp)
        || !eval_hvp(nlp, &z_m, 1.0, &lam_m, dz, &mut hm)
    {
        return false;
    }
    for i in 0..n {
        tvvp[i] = (hp[i] - hm[i]) * inv;
    }
    c_dd.iter().all(|v| v.is_finite()) && tvvp.iter().all(|v| v.is_finite())
}

/// Central directional finite-difference oracle for constraint curvature `c_dd[r] = dzᵀ ∇²gᵣ(z) dz`
/// alone (used if a custom [`Nlp`] without `constraint_curvature` uses HOSU).
fn fd_constraint_curvature(nlp: &mut dyn Nlp, z: &[f64], dz: &[f64], c_dd: &mut [f64]) -> bool {
    let m = c_dd.len();
    if m == 0 {
        return true;
    }
    let d_norm = dz.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !d_norm.is_finite() {
        return false;
    }
    if d_norm <= 1e-30 {
        c_dd.fill(0.0);
        return true;
    }
    let t = 1e-5 * inf_norm(z).max(1.0) / d_norm;
    let z_p: Vec<f64> = z.iter().zip(dz).map(|(a, b)| a + t * b).collect();
    let z_m: Vec<f64> = z.iter().zip(dz).map(|(a, b)| a - t * b).collect();
    let mut jp = vec![0.0; m];
    let mut jm = vec![0.0; m];
    if !eval_jvp(nlp, &z_p, dz, &mut jp) || !eval_jvp(nlp, &z_m, dz, &mut jm) {
        return false;
    }
    let inv = 0.5 / t;
    for r in 0..m {
        c_dd[r] = (jp[r] - jm[r]) * inv;
    }
    c_dd.iter().all(|v| v.is_finite())
}

/// Accepted higher-order step payload returned by [`try_higher_order_step`].
struct AcceptedHigherOrder {
    zt: Vec<f64>,
    ftype: bool,
    ev: Ev,
    alpha: f64,
    dl: Vec<f64>,
    dvl: Vec<f64>,
    dvu: Vec<f64>,
    a_du: f64,
}

/// Attempt one higher-order (Chebyshev, Rational Halley, or Full Matrix Halley) candidate step
/// against the filter. Returns `Some` if accepted (with fresh derivatives `ev`) or `None` to fall
/// back cleanly to the standard Newton step.
#[allow(clippy::too_many_arguments)]
fn try_higher_order_step(
    nlp: &mut dyn Nlp,
    opts: &SolveOptions,
    ho: &mut HigherOrderState,
    hess_state: &HessianState,
    hess_struct: &[(usize, usize)],
    lbfgs_lr: Option<&LowRankHessian>,
    kkt: &Kkt,
    e: &Ev,
    dual: &[f64],
    z: &[f64],
    lo: &[f64],
    hi: &[f64],
    has_lo: &[bool],
    has_hi: &[bool],
    lambda: &[f64],
    vl: &[f64],
    vu: &[f64],
    mu: f64,
    tau: f64,
    dw: f64,
    dc: f64,
    dz: &[f64],
    dl: &[f64],
    dvl: &[f64],
    dvu: &[f64],
    a_max: f64,
    rf: Ref,
    filter: &Filter,
    ctx: &mut Ctx,
) -> Option<AcceptedHigherOrder> {
    let (n, m) = (z.len(), lambda.len());
    ctx.halley_stats.attempted += 1;

    let step: HigherOrderStep = match opts.step_method {
        StepMethod::Newton => return None,
        StepMethod::Chebyshev | StepMethod::Halley | StepMethod::HalleyShamanskii => {
            ho.scratch.c_dd.fill(0.0);
            ho.scratch.tvvp.fill(0.0);
            let ok = match effective_third_order(opts) {
                ThirdOrderSource::Exact => match nlp.third_order_directional(
                    z,
                    1.0,
                    lambda,
                    dz,
                    dl,
                    &mut ho.scratch.c_dd,
                    &mut ho.scratch.tvvp,
                ) {
                    Some(Ok(())) => true,
                    Some(Err(_)) => false,
                    None => fd_third_order(
                        nlp,
                        z,
                        lambda,
                        dz,
                        dl,
                        &mut ho.scratch.c_dd,
                        &mut ho.scratch.tvvp,
                    ),
                },
                ThirdOrderSource::Hosu { .. } => {
                    let hosu = ho.hosu.as_mut()?;
                    let contracted = hosu.contract_dd(dz);
                    ho.scratch.tvvp.copy_from_slice(&contracted);
                    let mut ok = ho.scratch.tvvp.iter().all(|v| v.is_finite());
                    if ok && m > 0 {
                        let secant_ok = ho.sf.as_ref().is_some_and(|sf| {
                            sf.evaluate_constraints_and_cross(
                                z,
                                &e.g,
                                &e.jac,
                                dz,
                                dl,
                                &mut ho.scratch.c_dd,
                                &mut ho.scratch.tvvp,
                            )
                        });
                        if !secant_ok {
                            ok = match nlp.constraint_curvature(z, dz, &mut ho.scratch.c_dd) {
                                Some(Ok(())) => true,
                                Some(Err(_)) => false,
                                None => fd_constraint_curvature(nlp, z, dz, &mut ho.scratch.c_dd),
                            };
                            if ok && dl.iter().any(|&v| v != 0.0) {
                                let mut cross = vec![0.0; n];
                                ok = eval_hvp(nlp, z, 0.0, dl, dz, &mut cross);
                                if ok {
                                    for i in 0..n {
                                        ho.scratch.tvvp[i] += 2.0 * cross[i];
                                    }
                                }
                            }
                        }
                    }
                    ok
                }
                ThirdOrderSource::SchnabelFrank { .. } => {
                    let sf = ho.sf.as_ref()?;
                    let hess_mul = |v: &[f64]| -> Vec<f64> {
                        match hess_state {
                            HessianState::Exact { hv, .. } | HessianState::DenseBfgs { hv, .. } => {
                                sym_spmv(hess_struct, hv, v, n)
                            }
                            HessianState::Lbfgs { lbfgs } => {
                                let nb_b = lbfgs.nb();
                                let mut out = vec![0.0; n];
                                if nb_b > 0 {
                                    if let Some(lr) = lbfgs_lr {
                                        let prod = lr.mul_vec(&v[..nb_b]);
                                        out[..nb_b].copy_from_slice(&prod);
                                    } else {
                                        let sig = lbfgs.sigma();
                                        for i in 0..nb_b {
                                            out[i] = sig * v[i];
                                        }
                                    }
                                }
                                out
                            }
                        }
                    };
                    sf.evaluate(
                        z,
                        &e.grad,
                        &e.g,
                        &e.jac,
                        lambda,
                        dz,
                        dl,
                        hess_mul,
                        &mut ho.scratch.c_dd,
                        &mut ho.scratch.tvvp,
                    )
                }
                ThirdOrderSource::FiniteDifference => fd_third_order(
                    nlp,
                    z,
                    lambda,
                    dz,
                    dl,
                    &mut ho.scratch.c_dd,
                    &mut ho.scratch.tvvp,
                ),
            };
            if !ok
                || ho.scratch.c_dd.iter().any(|v| !v.is_finite())
                || ho.scratch.tvvp.iter().any(|v| !v.is_finite())
            {
                ho.gate.record_rejected();
                return None;
            }
            let mut corr =
                chebyshev_rhs(z, lo, hi, dz, dvl, dvu, &ho.scratch.tvvp, &ho.scratch.c_dd);
            if corr.iter().any(|v| !v.is_finite()) {
                ho.gate.record_rejected();
                return None;
            }
            match kkt.solve(&mut corr) {
                Ok(ratio) if ratio < RESIDUAL_RATIO_SINGULAR => {}
                _ => {
                    ho.gate.record_rejected();
                    return None;
                }
            }
            let (dz_c, dl_c) = corr.split_at(n);
            let (dvl_c, dvu_c) = recover_chebyshev_bounds(z, lo, hi, vl, vu, dz, dvl, dvu, dz_c);
            combine_corrector(
                opts.step_method,
                z,
                dz,
                dl,
                dvl,
                dvu,
                dz_c,
                dl_c,
                &dvl_c,
                &dvu_c,
            )
        }
        StepMethod::FullHalley => {
            let Some(kkt_mid) = ho.kkt_mid.as_mut() else {
                ho.gate.record_rejected();
                return None;
            };
            let Some(mid) = midpoint_state(z, lo, hi, lambda, vl, vu, dz, dl, dvl, dvu) else {
                ho.gate.record_rejected();
                return None;
            };
            let mut g_mid = vec![0.0; m];
            let mut jv_mid = vec![0.0; e.jac.len()];
            let mut hv_mid = vec![0.0; hess_struct.len()];
            if nlp.jacobian(&mid.z_mid, &mut g_mid, &mut jv_mid).is_err()
                || nlp
                    .hessian(&mid.z_mid, 1.0, &mid.lambda_mid, &mut hv_mid)
                    .is_err()
            {
                ho.gate.record_rejected();
                return None;
            }
            if jv_mid.iter().any(|v| !v.is_finite()) || hv_mid.iter().any(|v| !v.is_finite()) {
                ho.gate.record_rejected();
                return None;
            }
            let Ok(inr) = kkt_mid.factor(&hv_mid, &mid.sigma_mid, &jv_mid, dw, dc) else {
                ho.gate.record_rejected();
                return None;
            };
            if inr.positive != n || inr.negative != m || inr.zero != 0 {
                ho.gate.record_rejected();
                return None;
            }
            let dual_damped: Vec<f64> = (0..n)
                .map(|k| dual[k] + damping(lo[k], hi[k], mu))
                .collect();
            let mut sol_h = full_halley_rhs(z, lo, hi, vl, vu, &dual_damped, &e.g, mu, &mid);
            if sol_h.iter().any(|v| !v.is_finite()) {
                ho.gate.record_rejected();
                return None;
            }
            match kkt_mid.solve(&mut sol_h) {
                Ok(ratio) if ratio < RESIDUAL_RATIO_SINGULAR => {}
                _ => {
                    ho.gate.record_rejected();
                    return None;
                }
            }
            let (dz_h, dl_h) = sol_h.split_at(n);
            let (dvl_h, dvu_h) = recover_full_halley_bounds(z, lo, hi, vl, vu, mu, &mid, dz_h);
            let mut diff2 = 0.0;
            let mut base2 = 0.0;
            for k in 0..n {
                let s = 1.0 + z[k].abs();
                let w = 1.0 / (s * s);
                let df = dz_h[k] - dz[k];
                diff2 += w * df * df;
                base2 += w * dz[k] * dz[k];
            }
            let corr_ratio = if base2 > 0.0 {
                (diff2 / base2).sqrt()
            } else {
                0.0
            };
            HigherOrderStep {
                dz: dz_h.to_vec(),
                dl: dl_h.to_vec(),
                dvl: dvl_h,
                dvu: dvu_h,
                corr_ratio,
            }
        }
    };

    if !step.corr_ratio.is_finite()
        || step.corr_ratio > GateState::max_ratio(opts.higher_order_gate)
        || step.dz.iter().any(|v| !v.is_finite())
        || step.dl.iter().any(|v| !v.is_finite())
        || step.dvl.iter().any(|v| !v.is_finite())
        || step.dvu.iter().any(|v| !v.is_finite())
    {
        ho.gate.record_rejected();
        return None;
    }

    // Fraction-to-boundary for the candidate higher-order step.
    let mut a_max_h: f64 = 1.0;
    let mut a_du_h: f64 = 1.0;
    for k in 0..n {
        if has_lo[k] {
            if step.dz[k] < 0.0 {
                a_max_h = a_max_h.min(-tau * (z[k] - lo[k]) / step.dz[k]);
            }
            if step.dvl[k] < 0.0 {
                a_du_h = a_du_h.min(-tau * vl[k] / step.dvl[k]);
            }
        }
        if has_hi[k] {
            if step.dz[k] > 0.0 {
                a_max_h = a_max_h.min(tau * (hi[k] - z[k]) / step.dz[k]);
            }
            if step.dvu[k] < 0.0 {
                a_du_h = a_du_h.min(-tau * vu[k] / step.dvu[k]);
            }
        }
    }
    // Reject if bounds clip the higher-order step far more aggressively than Newton.
    if !a_max_h.is_finite() || a_max_h < 0.5 * a_max || !a_du_h.is_finite() {
        ho.gate.record_rejected();
        return None;
    }

    for k in 0..n {
        ho.scratch.zt[k] = z[k] + a_max_h * step.dz[k];
    }
    let Some((ft, gt)) = trial(nlp, &ho.scratch.zt) else {
        ho.gate.record_rejected();
        return None;
    };
    let th = one_norm(&gt);
    let ph = barrier(&ho.scratch.zt, ft, lo, hi, mu);
    let Some(ftype) = rf.accept(a_max_h, th, ph, filter) else {
        ho.gate.record_rejected();
        return None;
    };
    let Ok(ev) = eval(nlp, &ho.scratch.zt) else {
        ho.gate.record_rejected();
        return None;
    };

    // Halley–Shamanskii refinement (Kchouk & Dussault 2013/2014): reuse the already-factored
    // Newton KKT matrix F'_μ(w_k) for one additional backsolve F'_μ(w_k) Δw_S = −F_μ(w_H).
    // Only fires in the unregularized local basin (`dw == 0.0`, `a_max_h >= 0.9`, and moderate
    // third-order correction `corr_ratio <= 0.5` unless `Always` gate is forced), where F'_μ(w_k)
    // is genuinely close to F'_μ(w_H) and quartic order-4 acceleration pays off. Falls back
    // seamlessly to the already-accepted Halley step whenever skipped or rejected.
    if opts.step_method == StepMethod::HalleyShamanskii
        && dw == 0.0
        && a_max_h >= 0.9
        && (opts.higher_order_gate == HigherOrderGate::Always || step.corr_ratio <= 0.5)
    {
        for j in 0..m {
            ho.scratch.lambda_h[j] = lambda[j] + a_max_h * step.dl[j];
        }
        ho.scratch.vl_h.fill(0.0);
        ho.scratch.vu_h.fill(0.0);
        let mut comp_h0 = 0.0f64;
        for k in 0..n {
            if has_lo[k] {
                let s = ho.scratch.zt[k] - lo[k];
                let v = (vl[k] + a_du_h * step.dvl[k])
                    .clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
                ho.scratch.vl_h[k] = v;
                comp_h0 = comp_h0.max((s * v).abs());
            }
            if has_hi[k] {
                let s = hi[k] - ho.scratch.zt[k];
                let v = (vu[k] + a_du_h * step.dvu[k])
                    .clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
                ho.scratch.vu_h[k] = v;
                comp_h0 = comp_h0.max((s * v).abs());
            }
        }
        let jt_lh = jt_mul(nlp, &ev.jac, &ho.scratch.lambda_h);
        for k in 0..n {
            let dh = ev.grad[k] + jt_lh[k] - ho.scratch.vl_h[k] + ho.scratch.vu_h[k];
            ho.scratch.dual_h[k] = dh;
            ho.scratch.dual_damped_h[k] = dh + damping(lo[k], hi[k], mu);
        }
        let already_converged = inf_norm(&ho.scratch.dual_h) <= opts.tol
            && inf_norm(&ev.g) <= opts.tol
            && comp_h0 <= opts.tol;
        if !already_converged {
            let mut sol_s = shamanskii_rhs(
                z,
                lo,
                hi,
                &ho.scratch.zt,
                &ho.scratch.vl_h,
                &ho.scratch.vu_h,
                &ho.scratch.dual_damped_h,
                &ev.g,
                mu,
            );
            if sol_s.iter().all(|v| v.is_finite())
                && matches!(kkt.solve(&mut sol_s), Ok(r) if r < RESIDUAL_RATIO_SINGULAR)
            {
                let (dz_s, dl_s) = sol_s.split_at(n);
                let (dvl_s, dvu_s) = recover_shamanskii_bounds(
                    z,
                    lo,
                    hi,
                    vl,
                    vu,
                    &ho.scratch.zt,
                    &ho.scratch.vl_h,
                    &ho.scratch.vu_h,
                    mu,
                    dz_s,
                );
                let mut s_norm2 = 0.0;
                let mut h_norm2 = 0.0;
                for k in 0..n {
                    let sc = 1.0 + ho.scratch.zt[k].abs();
                    let w = 1.0 / (sc * sc);
                    s_norm2 += w * dz_s[k] * dz_s[k];
                    let hd = a_max_h * step.dz[k];
                    h_norm2 += w * hd * hd;
                }
                let finite_s = dz_s.iter().all(|v| v.is_finite())
                    && dl_s.iter().all(|v| v.is_finite())
                    && dvl_s.iter().all(|v| v.is_finite())
                    && dvu_s.iter().all(|v| v.is_finite());
                if finite_s && s_norm2 <= h_norm2.max(1e-30) {
                    let mut a_s: f64 = 1.0;
                    let mut a_du_s: f64 = 1.0;
                    for k in 0..n {
                        if has_lo[k] {
                            if dz_s[k] < 0.0 {
                                a_s = a_s.min(-tau * (ho.scratch.zt[k] - lo[k]) / dz_s[k]);
                            }
                            if dvl_s[k] < 0.0 {
                                a_du_s = a_du_s.min(-tau * ho.scratch.vl_h[k] / dvl_s[k]);
                            }
                        }
                        if has_hi[k] {
                            if dz_s[k] > 0.0 {
                                a_s = a_s.min(tau * (hi[k] - ho.scratch.zt[k]) / dz_s[k]);
                            }
                            if dvu_s[k] < 0.0 {
                                a_du_s = a_du_s.min(-tau * ho.scratch.vu_h[k] / dvu_s[k]);
                            }
                        }
                    }
                    if a_s.is_finite() && a_du_s.is_finite() && a_s >= 0.5 {
                        for k in 0..n {
                            ho.scratch.zt_s[k] = ho.scratch.zt[k] + a_s * dz_s[k];
                        }
                        if let Some((ft_s, gt_s)) = trial(nlp, &ho.scratch.zt_s) {
                            let th_s = one_norm(&gt_s);
                            let ph_s = barrier(&ho.scratch.zt_s, ft_s, lo, hi, mu);
                            if th_s <= th.max(opts.tol) && (th_s < th || ph_s < ph) {
                                if let Some(ftype_s) = rf.accept(a_s, th_s, ph_s, filter) {
                                    if let Ok(ev_s) = eval(nlp, &ho.scratch.zt_s) {
                                        let dl_tot: Vec<f64> = ho
                                            .scratch
                                            .lambda_h
                                            .iter()
                                            .zip(dl_s)
                                            .zip(lambda)
                                            .map(|((lh, ds), l0)| (lh + a_s * ds) - l0)
                                            .collect();
                                        let dvl_tot: Vec<f64> = ho
                                            .scratch
                                            .vl_h
                                            .iter()
                                            .zip(&dvl_s)
                                            .zip(vl)
                                            .map(|((vh, ds), v0)| (vh + a_du_s * ds) - v0)
                                            .collect();
                                        let dvu_tot: Vec<f64> = ho
                                            .scratch
                                            .vu_h
                                            .iter()
                                            .zip(&dvu_s)
                                            .zip(vu)
                                            .map(|((vh, ds), v0)| (vh + a_du_s * ds) - v0)
                                            .collect();
                                        ctx.halley_stats.accepted += 1;
                                        ho.gate.record_accepted();
                                        return Some(AcceptedHigherOrder {
                                            zt: ho.scratch.zt_s.clone(),
                                            ftype: ftype_s,
                                            ev: ev_s,
                                            alpha: 1.0,
                                            dl: dl_tot,
                                            dvl: dvl_tot,
                                            dvu: dvu_tot,
                                            a_du: 1.0,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    ctx.halley_stats.accepted += 1;
    ho.gate.record_accepted();
    Some(AcceptedHigherOrder {
        zt: ho.scratch.zt.clone(),
        ftype,
        ev,
        alpha: a_max_h,
        dl: step.dl,
        dvl: step.dvl,
        dvu: step.dvu,
        a_du: a_du_h,
    })
}

/// One run of Algorithm A on `nlp`. With a `hook` the run is a restoration phase: it returns
/// [`Exit::Returned`] as soon as the inner point is acceptable, and a failed line search ends it
/// instead of starting another restoration.
fn run(
    nlp: &mut dyn Nlp,
    st: Start,
    opts: &SolveOptions,
    ctx: &mut Ctx,
    hook: Option<&Hook<'_>>,
) -> Result<Out, ModelError> {
    let (n, m) = (nlp.n(), nlp.m());
    let lo = nlp.lower().to_vec();
    let hi = nlp.upper().to_vec();
    let has_lo: Vec<bool> = lo.iter().map(|v| v.is_finite()).collect();
    let has_hi: Vec<bool> = hi.iter().map(|v| v.is_finite()).collect();
    let nb = has_lo.iter().chain(&has_hi).filter(|b| **b).count();
    let resto = hook.is_some();

    let Start {
        mut z,
        lambda: lambda0,
        mut vl,
        mut vu,
        mut mu,
    } = st;
    let mut e = eval(nlp, &z)?;
    let theta0 = one_norm(&e.g);
    let theta_min = 1e-4 * theta0.max(1.0);
    let mut filter = Filter {
        entries: Vec::new(),
        theta_max: 1e4 * theta0.max(1.0),
    };
    let mut delta_w_last = 0.0;
    let nb_bfgs = nlp.bfgs_dim().min(n);
    let (hess_struct, mut hess_state) = match opts.hessian_approximation {
        HessianApproximation::Exact => {
            let hs = nlp.hessian_structure().to_vec();
            let hv = vec![0.0; hs.len()];
            let hv_next = hv.clone();
            (hs, HessianState::Exact { hv, hv_next })
        }
        HessianApproximation::Bfgs => {
            let hs = DenseBfgs::lower_triangle_structure(nb_bfgs);
            let hv = vec![0.0; hs.len()];
            (
                hs,
                HessianState::DenseBfgs {
                    bfgs: DenseBfgs::new(nb_bfgs),
                    hv,
                },
            )
        }
        HessianApproximation::LimitedMemory { history } => (
            Vec::new(),
            HessianState::Lbfgs {
                lbfgs: CompactLbfgs::new(nb_bfgs, history),
            },
        ),
    };
    let mut kkt = match Kkt::new(
        n,
        m,
        &hess_struct,
        nlp.jacobian_structure(),
        opts.linear_solver,
    ) {
        Ok(k) => k,
        Err(err) => {
            let msg = match err {
                LinalgError::ProblemTooLarge { n, limit } => {
                    format!("KKT system of size {n} exceeds the dense limit {limit}")
                }
                other => other.to_string(),
            };
            return Ok(Out {
                z,
                lambda: lambda0.unwrap_or_else(|| vec![0.0; m]),
                vl,
                vu,
                mu,
                exit: Exit::LinearSolverFailed(msg),
                scaled_error: f64::INFINITY,
                inf_du: f64::INFINITY,
                compl: f64::INFINITY,
                acceptable: None,
            });
        }
    };
    let mut ho_state = match HigherOrderState::new(
        resto,
        nlp.is_quadratic(),
        opts,
        n,
        m,
        &hess_struct,
        nlp.jacobian_structure(),
    ) {
        Ok(h) => h,
        Err(err) => {
            let msg = match err {
                LinalgError::ProblemTooLarge { n, limit } => {
                    format!("KKT system of size {n} exceeds the dense limit {limit}")
                }
                other => other.to_string(),
            };
            return Ok(Out {
                z,
                lambda: lambda0.unwrap_or_else(|| vec![0.0; m]),
                vl,
                vu,
                mu,
                exit: Exit::LinearSolverFailed(msg),
                scaled_error: f64::INFINITY,
                inf_du: f64::INFINITY,
                compl: f64::INFINITY,
                acceptable: None,
            });
        }
    };
    // The least-squares multiplier system has a subset of the KKT pattern, so it reuses the KKT
    // elimination order and is analyzed once per run: ordering its own pattern took 22 s of a
    // 37 s solve at n + m = 128 400 (review O-10).
    let mut ls = LsFactor::new(kkt.ordering());
    let mut lambda = match lambda0 {
        Some(l) => l,
        None => ls_multipliers(nlp, &e, &vl, &vu, opts.linear_solver, &mut ls)
            .filter(|l| inf_norm(l) <= LAMBDA_MAX)
            .unwrap_or_else(|| vec![0.0; m]),
    };
    let mut last = (0.0, 0.0, 0usize, 0.0);
    let mut last_ho = false;
    let mut local_iter = 0usize;
    let mut shortened = 0usize;
    let mut watchdog: Option<Watchdog> = None;
    let mut force_ls = false;
    let mut soft = 0usize;
    let mut dc_streak = 0usize;
    let mut tiny_last = false;
    let mut acc_count = 0usize;
    let mut acc_point: Option<Box<Out>> = None;
    let dbg = std::env::var_os("GKDBG").is_some();
    // Adaptive barrier update (IPOPT `AdaptiveMuUpdate`; review N-14). The restoration phase keeps
    // the monotone rule (deviation, filter-line-search.md §2.1), and so does a problem without
    // bounds, where μ plays no part.
    let adaptive = !resto && nb > 0 && opts.mu_strategy != MuStrategy::Monotone;
    let mut free = adaptive;
    let mut mu_max = f64::INFINITY;
    // Objective/constraint filter of the free mode: (f, θ) of the iterates that made progress.
    let mut mu_filter: Vec<(f64, f64)> = Vec::new();

    loop {
        // ---- optimality measures (W&B eq. 5) ----
        let jt_l = jt_mul(nlp, &e.jac, &lambda);
        let dual: Vec<f64> = (0..n)
            .map(|k| e.grad[k] + jt_l[k] - vl[k] + vu[k])
            .collect();
        let inf_du = inf_norm(&dual);
        let inf_pr = inf_norm(&e.g);
        let compl = |mu: f64| {
            let mut a = 0.0f64;
            for k in 0..n {
                if has_lo[k] {
                    a = a.max(((z[k] - lo[k]) * vl[k] - mu).abs());
                }
                if has_hi[k] {
                    a = a.max(((hi[k] - z[k]) * vu[k] - mu).abs());
                }
            }
            a
        };
        let vsum: f64 = vl.iter().chain(&vu).map(|v| v.abs()).sum();
        let lsum: f64 = lambda.iter().map(|v| v.abs()).sum();
        let s_d = S_MAX.max((lsum + vsum) / ((m + nb).max(1) as f64)) / S_MAX;
        let s_c = S_MAX.max(vsum / (nb.max(1) as f64)) / S_MAX;
        // The barrier problem's error includes the damping term's gradient (IPOPT's
        // `curr_grad_lag_with_damping_x`); termination below uses the undamped `inf_du`.
        let inf_du_mu = |mu: f64| {
            (0..n)
                .map(|k| (dual[k] + damping(lo[k], hi[k], mu)).abs())
                .fold(0.0f64, f64::max)
        };
        let err = |mu: f64| (inf_du_mu(mu) / s_d).max(inf_pr).max(compl(mu) / s_c);
        // Termination is judged on the unscaled problem (objective scaling only shapes the path):
        // the dual quantities scale with the objective.
        let os = nlp.objective_scale();
        let e0 = (inf_du / os / s_d).max(inf_pr).max(compl(0.0) / os / s_c);
        if opts.log {
            ctx.log.push(IterationRecord {
                iter: ctx.iter,
                objective: e.f,
                inf_pr,
                inf_du,
                mu,
                delta_w: last.3,
                alpha_pr: last.0,
                alpha_du: last.1,
                ls_trials: last.2,
                restoration: resto,
                higher_order: last_ho,
            });
        }
        let c0 = compl(0.0);
        macro_rules! out {
            ($exit:expr) => {
                Out {
                    z: z.clone(),
                    lambda: lambda.clone(),
                    vl: vl.clone(),
                    vu: vu.clone(),
                    mu,
                    exit: $exit,
                    scaled_error: e0,
                    inf_du,
                    compl: c0,
                    acceptable: acc_point.clone(),
                }
            };
        }
        // ---- restoration: back to the original problem? (W&B §3.3) ----
        if let Some(h) = hook {
            if local_iter > 0 {
                if let Some(Ok((fi, gi))) = nlp.inner_point(&z) {
                    let th = one_norm(&gi);
                    let ph = barrier(&z, fi, &h.lo, &h.hi, h.mu);
                    if th <= KAPPA_RESTO * h.theta_r && h.filter.acceptable(th, ph) {
                        return Ok(out!(Exit::Returned));
                    }
                }
            }
        }
        if e0 <= opts.tol {
            return Ok(out!(Exit::Converged));
        }
        // ---- acceptable level (IPOPT; review R-07), not inside restoration ----
        if !resto {
            let near = inf_pr <= ACCEPTABLE_CONSTR_VIOL && c0 / os <= ACCEPTABLE_COMPL;
            // Early stop: the acceptable level held ACCEPTABLE_ITER iterations in a row.
            if near && e0 <= ACCEPTABLE_TOL.max(opts.tol) {
                acc_count += 1;
                if acc_count >= ACCEPTABLE_ITER {
                    acc_point = None;
                    return Ok(out!(Exit::Acceptable));
                }
            } else {
                acc_count = 0;
            }
            // Fallback point for a later failure (review O-02): the last iterate at the looser
            // fallback level.
            if near && e0 <= (ACCEPTABLE_FALLBACK_FACTOR * opts.tol).max(ACCEPTABLE_TOL) {
                acc_point = None;
                acc_point = Some(Box::new(out!(Exit::Acceptable)));
            }
        }
        if ctx.iter >= opts.max_iter {
            return Ok(out!(Exit::MaxIterations));
        }
        if ctx.start.elapsed().as_secs_f64() > opts.max_time {
            return Ok(out!(Exit::TimeLimit));
        }
        if inf_norm(&z) > DIVERGE {
            return Ok(out!(Exit::Diverged));
        }
        // ---- barrier update; the filter is reset when μ changes ----
        let mu_old = mu;
        // The barrier parameter may go as low as the tolerance in scaled units, so that the
        // unscaled complementarity can reach `tol`.
        let mu_min = opts.tol * os.min(1.0) / 10.0;
        // A tiny step with μ already at its floor cannot be followed by a better iterate: stop
        // (IPOPT throws TINY_STEP_DETECTED here; review O-01). Before this, such runs took
        // tiny steps until MAX_ITER. In the adaptive free mode a tiny step switches to the
        // monotone mode instead, which may raise μ again, so the stop applies only outside it.
        if tiny_last && !free && mu <= mu_min {
            return Ok(out!(Exit::TinyStep {
                feasible: inf_pr <= opts.tol
            }));
        }
        // Overall error of the scaled problem (IPOPT's `curr_nlp_error`).
        let nlp_err = (inf_du / s_d).max(inf_pr).max(c0 / s_c);
        let tiny_flag = tiny_last;
        tiny_last = false;
        let mu_min_free = MU_MIN_FREE.min(0.5 * opts.tol.min(COMPL_INF_TOL * os));
        let mut avg_compl = 0.0;
        if adaptive {
            for k in 0..n {
                if has_lo[k] {
                    avg_compl += (z[k] - lo[k]) * vl[k];
                }
                if has_hi[k] {
                    avg_compl += (hi[k] - z[k]) * vu[k];
                }
            }
            avg_compl /= nb as f64;
            if mu_max.is_infinite() {
                mu_max = MU_MAX_FACT * avg_compl;
            }
            // Sufficient progress: (f, θ) is acceptable to the free mode's filter, with a margin.
            let theta_now = one_norm(&e.g);
            let margin = MU_FILTER_MARGIN_FACT * MU_FILTER_MAX_MARGIN.min(nlp_err);
            let progress = !tiny_flag
                && mu_filter
                    .iter()
                    .all(|&(f, t)| e.f + margin < f || theta_now + margin < t);
            if progress {
                // Free mode (again): μ comes from the oracle once the KKT matrix is factored.
                free = true;
                mu_filter.push((e.f, theta_now));
            } else if free {
                // No progress: monotone mode from μ = 0.8 × average complementarity.
                free = false;
                mu = (MU_MONOTONE_INIT * avg_compl).max(mu_min_free).min(mu_max);
            } else if err(mu) <= KAPPA_EPS * mu || tiny_flag {
                // Monotone mode: one decrease per iteration once the barrier problem is solved.
                mu = mu_min.max((KAPPA_MU * mu).min(mu.powf(THETA_MU)));
            }
        } else {
            // After a tiny step μ goes down once even if the barrier problem is not solved yet
            // (IPOPT's `tiny_step_flag` in its monotone update; review S-03): the step is at the
            // rounding level, so the barrier problem cannot be solved any better.
            let mut tiny = tiny_flag;
            while (err(mu) <= KAPPA_EPS * mu || tiny) && mu > mu_min {
                mu = mu_min.max((KAPPA_MU * mu).min(mu.powf(THETA_MU)));
                tiny = false;
            }
        }
        if free {
            // The free mode resets the line search every iteration (IPOPT calls
            // `linesearch_->Reset()` after each oracle update) but keeps a running watchdog.
            filter.entries.clear();
        } else if mu != mu_old {
            filter.entries.clear();
            watchdog = None;
            ho_state.gate.reset();
        }
        // ---- watchdog check: is the current point acceptable for the saved iterate? ----
        if let Some(wd) = watchdog.take() {
            let th = one_norm(&e.g);
            let ph = barrier(&z, e.f, &lo, &hi, mu);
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
                // Failed: back to the saved iterate and an ordinary line search from it, with
                // least-squares multipliers (deviation, filter-line-search.md §5: the λ that
                // went with the stalled iterate was the reason the steps stayed short).
                z = wd.z;
                lambda = wd.lambda;
                vl = wd.vl;
                vu = wd.vu;
                filter = wd.filter;
                e = eval(nlp, &z)?;
                if let Some(l) = ls_multipliers(nlp, &e, &vl, &vu, opts.linear_solver, &mut ls) {
                    lambda = l;
                }
                shortened = 0;
                force_ls = true;
                hess_state.reset();
                ho_state.reset();
                last = (0.0, 0.0, 0, 0.0);
                last_ho = false;
                continue;
            } else {
                watchdog = Some(wd);
            }
        }
        let tau = if free {
            TAU_MIN.max(1.0 - nlp_err)
        } else {
            TAU_MIN.max(1.0 - mu)
        };

        // ---- primal-dual system ----
        let mut lbfgs_lr: Option<LowRankHessian> = None;
        let mut hv_fresh = false;
        match &mut hess_state {
            HessianState::Exact { hv, hv_next } => {
                // A Hessian that cannot be evaluated here (finite first but infinite second
                // derivatives, e.g. y^1.5 at 0) keeps the previous one; the inertia correction
                // still applies (R-05).
                if nlp.hessian(&z, 1.0, &lambda, hv_next).is_ok() {
                    std::mem::swap(hv, hv_next);
                    hv_fresh = true;
                }
                ho_state.update_hosu(&z, hv, hv_fresh);
            }
            HessianState::DenseBfgs { bfgs, hv } => {
                bfgs.write_lower_triangle(hv);
            }
            HessianState::Lbfgs { lbfgs } => {
                lbfgs_lr = lbfgs.low_rank();
            }
        }
        let sigma: Vec<f64> = (0..n)
            .map(|k| {
                let mut s = 0.0;
                if has_lo[k] {
                    s += vl[k] / (z[k] - lo[k]);
                }
                if has_hi[k] {
                    s += vu[k] / (hi[k] - z[k]);
                }
                s
            })
            .collect();
        let grad_phi_at = |mu: f64| -> Vec<f64> {
            (0..n)
                .map(|k| {
                    let mut gk = e.grad[k] + damping(lo[k], hi[k], mu);
                    if has_lo[k] {
                        gk -= mu / (z[k] - lo[k]);
                    }
                    if has_hi[k] {
                        gk += mu / (hi[k] - z[k]);
                    }
                    gk
                })
                .collect()
        };
        let mut grad_phi = grad_phi_at(mu);
        let mut rhs_z: Vec<f64> = (0..n).map(|k| -(grad_phi[k] + jt_l[k])).collect();
        // ---- inertia correction (W&B §3.1) ----
        // A Jacobian that needed δc on DEGENERATE_ITERS iterations in a row is treated as
        // degenerate: later iterations start with δc > 0 instead of spending a factorization on
        // δc = 0 (IPOPT's `jac_degenerate` heuristic; review R-01), and δc = 0 is tried again
        // every DEGENERATE_RETRY iterations.
        let mut dw = 0.0;
        let skip_dc0 = m > 0 && dc_streak >= DEGENERATE_ITERS && local_iter % DEGENERATE_RETRY != 0;
        let mut dc = if skip_dc0 {
            DELTA_C_BAR * mu.powf(KAPPA_C)
        } else {
            0.0
        };
        let mut attempt = 0;
        let mut pretended = false;
        let mut quality_tried = false;
        let mut sol: Vec<f64> = Vec::new();
        let factored = loop {
            let t0 = std::time::Instant::now();
            let fr = match &hess_state {
                HessianState::Exact { hv, .. } | HessianState::DenseBfgs { hv, .. } => {
                    kkt.factor(hv, &sigma, &e.jac, dw, dc)
                }
                HessianState::Lbfgs { lbfgs } => kkt.factor_lbfgs(
                    lbfgs.sigma(),
                    lbfgs.nb(),
                    lbfgs_lr.as_ref(),
                    &sigma,
                    &e.jac,
                    dw,
                    dc,
                ),
            };
            if dbg {
                eprintln!(
                    "factor {:.4}s dw {dw:.2e} dc {dc:.2e} inertia {fr:?} ({}, {} factorizations, pivoting {:?})",
                    t0.elapsed().as_secs_f64(),
                    kkt.backend_name(),
                    kkt.factorizations,
                    kkt.pivot_stats()
                );
            }
            let inr = match fr {
                Ok(i) => i,
                Err(err) => return Ok(out!(Exit::LinearSolverFailed(err.to_string()))),
            };
            // A factorization with the right inertia must also solve accurately: without
            // pivoting the sparse LDLᵀ can meet tiny pivots and return a poor step silently.
            // As in IPOPT (`PDFullSpaceSolver`; review R-02, S-01): a residual ratio above
            // RESIDUAL_RATIO_MAX after refinement is accepted if below RESIDUAL_RATIO_SINGULAR,
            // and otherwise the matrix is treated as singular, once per iteration; if that did
            // not help, the step is taken as it is.
            let mut singular = inr.zero > 0;
            let mut inr = inr;
            let correct =
                |i: &gekko_rs_linalg::Inertia| i.positive == n && i.negative == m && i.zero == 0;
            if correct(&inr) {
                let rhs: Vec<f64> = rhs_z
                    .iter()
                    .copied()
                    .chain(e.g.iter().map(|v| -v))
                    .collect();
                sol = rhs.clone();
                let mut res = kkt.solve(&mut sol);
                // Review O-03 (IPOPT's `IncreaseQuality`): an inaccurate solve from a static
                // factor that kept large multipliers is first redone with threshold pivoting,
                // once per iteration, before it is accepted or the matrix is perturbed.
                if !quality_tried && matches!(res, Ok(r) if r > RESIDUAL_RATIO_MAX) {
                    quality_tried = true;
                    match kkt.increase_quality() {
                        Ok(Some(i2)) => {
                            if dbg {
                                eprintln!(
                                    "solve ratio {res:?}: refactored with pivoting, inertia {i2:?}"
                                );
                            }
                            inr = i2;
                            if correct(&inr) {
                                sol = rhs;
                                res = kkt.solve(&mut sol);
                            }
                        }
                        Ok(None) => {}
                        Err(err) => return Ok(out!(Exit::LinearSolverFailed(err.to_string()))),
                    }
                }
                if correct(&inr) {
                    match res {
                        Ok(ratio)
                            if ratio <= RESIDUAL_RATIO_MAX
                                || ratio < RESIDUAL_RATIO_SINGULAR
                                || (pretended && ratio < RESIDUAL_RATIO_UNUSABLE) =>
                        {
                            if dbg {
                                eprintln!("solve residual ratio {ratio:.2e}");
                            }
                            break true;
                        }
                        other => {
                            if dbg {
                                eprintln!("solve rejected: {other:?}");
                            }
                            if other.is_ok() {
                                pretended = true;
                            }
                            singular = true;
                        }
                    }
                } else {
                    // The pivoted factor shows the static inertia was wrong: correct it.
                    singular = inr.zero > 0;
                }
            }
            if singular && m > 0 && dc == 0.0 {
                // W&B §3.1: a singular KKT matrix first gets δc alone (δw unchanged).
                dc = DELTA_C_BAR * mu.powf(KAPPA_C);
                continue;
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
            if singular && m > 0 {
                // Deviation (filter-line-search.md §3): zero pivots are judged relative to
                // max|K| ≥ δw, so δc must keep pace with δw or a large δw makes the constraint
                // block look singular forever.
                dc = (dc * KAPPA_W_PLUS_BAR)
                    .min(DELTA_C_MAX)
                    .max(DELTA_C_REL * dw);
            }
            attempt += 1;
            if dw > DELTA_W_MAX {
                break false;
            }
        };
        if !factored {
            return Ok(out!(Exit::RegularizationFailed));
        }
        if dw > 0.0 {
            delta_w_last = dw;
        }
        dc_streak = if dc > 0.0 { dc_streak + 1 } else { 0 };
        // ---- free mode: μ from the oracle (IPOPT `ProbingMuOracle` / `QualityFunctionMuOracle`) ----
        if free {
            match quality_function_mu(
                &kkt, &e, &dual, &z, &lo, &hi, &vl, &vu, &jt_l, tau, nb, avg_compl,
            ) {
                Some(q) => {
                    let sigma = if opts.mu_strategy == MuStrategy::AdaptiveQualityFunction {
                        q.sigma(avg_compl, mu_min_free, mu_max)
                    } else {
                        q.probing_sigma(avg_compl)
                    };
                    mu = (sigma * avg_compl).max(mu_min_free).min(mu_max);
                    if dbg {
                        eprintln!(
                            "mu oracle: avg compl {avg_compl:.3e} sigma {sigma:.3e} tau {tau}"
                        );
                    }
                }
                None => {
                    // The oracle's solves failed: continue in the monotone mode.
                    free = false;
                    mu = (MU_MONOTONE_INIT * avg_compl).max(mu_min_free).min(mu_max);
                    watchdog = None;
                }
            }
            grad_phi = grad_phi_at(mu);
            rhs_z = (0..n).map(|k| -(grad_phi[k] + jt_l[k])).collect();
            sol = rhs_z
                .iter()
                .copied()
                .chain(e.g.iter().map(|v| -v))
                .collect();
            if let Err(err) = kkt.solve(&mut sol) {
                return Ok(out!(Exit::LinearSolverFailed(err.to_string())));
            }
        }
        let (dz, dl) = sol.split_at(n);
        let dvl: Vec<f64> = (0..n)
            .map(|k| {
                if has_lo[k] {
                    let s = z[k] - lo[k];
                    mu / s - vl[k] - vl[k] / s * dz[k]
                } else {
                    0.0
                }
            })
            .collect();
        let dvu: Vec<f64> = (0..n)
            .map(|k| {
                if has_hi[k] {
                    let s = hi[k] - z[k];
                    mu / s - vu[k] + vu[k] / s * dz[k]
                } else {
                    0.0
                }
            })
            .collect();

        // ---- fraction to boundary (W&B eq. 15) ----
        let ftb = |d: &[f64]| {
            let mut a: f64 = 1.0;
            for k in 0..n {
                if has_lo[k] && d[k] < 0.0 {
                    a = a.min(-tau * (z[k] - lo[k]) / d[k]);
                }
                if has_hi[k] && d[k] > 0.0 {
                    a = a.min(tau * (hi[k] - z[k]) / d[k]);
                }
            }
            a
        };
        let a_max = ftb(dz);
        let mut a_du: f64 = 1.0;
        for k in 0..n {
            if has_lo[k] && dvl[k] < 0.0 {
                a_du = a_du.min(-tau * vl[k] / dvl[k]);
            }
            if has_hi[k] && dvu[k] < 0.0 {
                a_du = a_du.min(-tau * vu[k] / dvu[k]);
            }
        }

        // ---- filter line search (W&B §2.3) ----
        let theta = one_norm(&e.g);
        let phi = barrier(&z, e.f, &lo, &hi, mu);
        let dphi: f64 = grad_phi.iter().zip(dz).map(|(a, b)| a * b).sum();
        let rf = Ref {
            theta,
            phi,
            dphi,
            theta_min,
        };
        let accept =
            |alpha: f64, th: f64, ph: f64, filter: &Filter| rf.accept(alpha, th, ph, filter);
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
        // Tiny step (IPOPT's `tiny_step_tol`): take it without a line search.
        let theta_inf_ok = inf_pr <= TINY_STEP_MAX_VIOLATION;
        let rel_step = (0..n)
            .map(|k| dz[k].abs() / (1.0 + z[k].abs()))
            .fold(0.0, f64::max);
        // IPOPT's `DetectTinyStep` also requires a small constraint violation: a tiny step
        // at an infeasible point may sit at a local minimizer of the infeasibility, where the
        // line search and restoration must decide (review S-03).
        let tiny = rel_step <= 10.0 * f64::EPSILON && theta_inf_ok;
        let mut alpha = a_max;
        let mut trials = 0;
        let full: Vec<f64> = z.iter().zip(dz).map(|(a, b)| a + alpha * b).collect();
        // Every accepted point must also have finite derivatives: a point where they cannot be
        // evaluated (e.g. sqrt at 0) is treated like a rejected trial point and the step is
        // shortened, as IPOPT does for evaluation errors (review R-05). The full step skips the
        // line search (tiny step, watchdog) only if its derivatives evaluate.
        let watchdog_wanted =
            !tiny && (watchdog.is_some() || (shortened >= WATCHDOG_TRIGGER && !force_ls));
        // A watchdog step skips the filter but not the `obj_max_inc` test: NLP fuzz seed 17 took
        // an unchecked full step from φ = 1.2e3 to 1.1e10 and then diverged (review N-02).
        let watchdog_ok = |nlp: &mut dyn Nlp| {
            trial(nlp, &full).is_some_and(|(ft, _)| {
                !objective_blows_up(
                    barrier(&z, e.f, &lo, &hi, mu),
                    barrier(&full, ft, &lo, &hi, mu),
                )
            })
        };
        let mut full_ev = if tiny || (watchdog_wanted && watchdog_ok(nlp)) {
            eval(nlp, &full).ok()
        } else {
            None
        };
        let tiny = tiny && full_ev.is_some();
        let watchdog_step = watchdog_wanted && full_ev.is_some();
        let mut soc_step: Option<Vec<f64>> = None;
        let mut ho_dual = None;
        let mut ho_accepted = false;
        let accepted: Option<(Vec<f64>, bool, Ev)> = if tiny {
            full_ev.take().map(|ev| (full.clone(), true, ev))
        } else if watchdog_step {
            // Watchdog: take the full step unchecked (no filter entry); it must pay off within
            // WATCHDOG_TRIALS iterations or the iterate is restored.
            let wd = watchdog.get_or_insert_with(|| Watchdog {
                z: z.clone(),
                lambda: lambda.clone(),
                vl: vl.clone(),
                vu: vu.clone(),
                filter: filter.clone(),
                r: rf,
                alpha: a_max,
                left: WATCHDOG_TRIALS,
            });
            wd.left -= 1;
            full_ev.take().map(|ev| (full.clone(), true, ev))
        } else {
            let ho_try = if ho_state.is_ready(opts)
                && ho_state
                    .gate
                    .should_attempt(opts.higher_order_gate, local_iter, e0, dw, dc)
            {
                try_higher_order_step(
                    nlp,
                    opts,
                    &mut ho_state,
                    &hess_state,
                    &hess_struct,
                    lbfgs_lr.as_ref(),
                    &kkt,
                    &e,
                    &dual,
                    &z,
                    &lo,
                    &hi,
                    &has_lo,
                    &has_hi,
                    &lambda,
                    &vl,
                    &vu,
                    mu,
                    tau,
                    dw,
                    dc,
                    dz,
                    dl,
                    &dvl,
                    &dvu,
                    a_max,
                    rf,
                    &filter,
                    ctx,
                )
            } else {
                None
            };
            if let Some(ho) = ho_try {
                alpha = ho.alpha;
                ho_dual = Some((ho.dl, ho.dvl, ho.dvu, ho.a_du));
                ho_accepted = true;
                Some((ho.zt, ho.ftype, ho.ev))
            } else {
                'ls: loop {
                    let zt: Vec<f64> = z.iter().zip(dz).map(|(a, b)| a + alpha * b).collect();
                    if let Some((ft, gt)) = trial(nlp, &zt) {
                        let th = one_norm(&gt);
                        let ph = barrier(&zt, ft, &lo, &hi, mu);
                        if let Some(ftype) = accept(alpha, th, ph, &filter) {
                            if let Ok(ev) = eval(nlp, &zt) {
                                break 'ls Some((zt, ftype, ev));
                            }
                        }
                        // ---- second-order correction (W&B §2.4) ----
                        if trials == 0 && th >= theta && m > 0 {
                            let mut c_soc: Vec<f64> =
                                e.g.iter().zip(&gt).map(|(a, b)| alpha * a + b).collect();
                            let mut theta_old = th;
                            for _ in 0..SOC_MAX {
                                let mut s2: Vec<f64> = rhs_z
                                    .iter()
                                    .copied()
                                    .chain(c_soc.iter().map(|v| -v))
                                    .collect();
                                // An inaccurate correction is not tried (review S-04).
                                match kkt.solve(&mut s2) {
                                    Ok(ratio) if ratio < RESIDUAL_RATIO_SINGULAR => {}
                                    _ => break,
                                }
                                let dsoc = &s2[..n];
                                let a_soc = ftb(dsoc);
                                let zs: Vec<f64> =
                                    z.iter().zip(dsoc).map(|(a, b)| a + a_soc * b).collect();
                                let Some((fs, gs)) = trial(nlp, &zs) else {
                                    break;
                                };
                                let ths = one_norm(&gs);
                                let phs = barrier(&zs, fs, &lo, &hi, mu);
                                if let Some(ftype) = accept(alpha, ths, phs, &filter) {
                                    if let Ok(ev) = eval(nlp, &zs) {
                                        alpha = a_soc;
                                        soc_step = Some(s2);
                                        break 'ls Some((zs, ftype, ev));
                                    }
                                    break;
                                }
                                if ths > KAPPA_SOC * theta_old {
                                    break;
                                }
                                theta_old = ths;
                                c_soc = c_soc.iter().zip(&gs).map(|(a, b)| a_soc * a + b).collect();
                            }
                        }
                    }
                    trials += 1;
                    alpha *= 0.5;
                    // With θ = 0, α_min of W&B eq. 23 is 0, and the halving went on until the trial
                    // point equalled the current one in floating point, which the Armijo test then
                    // accepted (φ ≤ φ + ηα∇φᵀd rounds to φ ≤ φ): a null step, repeated until
                    // MAX_ITER on a noisy objective. A step below the rounding level of z is a failed
                    // line search (found with the O-02 tests).
                    if alpha < alpha_min || alpha * rel_step <= 10.0 * f64::EPSILON {
                        // Roundoff stall (deviation 4): x is feasible and the primal step is at the
                        // level of the linear solve's rounding, so θ and φ only show noise; take the
                        // step for the sake of its multiplier and barrier progress.
                        if !resto && inf_pr <= opts.tol && rel_step <= STALL_STEP {
                            break 'ls eval(nlp, &full).ok().map(|ev| (full.clone(), true, ev));
                        }
                        break 'ls None;
                    }
                }
            }
        };

        let Some((zt, ftype, et)) = accepted else {
            // ---- feasibility restoration (W&B §3.3) ----
            if resto {
                return Ok(out!(Exit::LineSearchFailed));
            }
            if inf_pr <= opts.tol {
                // A square system (as many free variables and slacks as constraint rows, no
                // degree of freedom; IPOPT's `IsSquareProblem`) is solved once it is feasible:
                // its point is fixed by the equations, and the multipliers only balance barrier
                // terms (deviation 6).
                if n == m {
                    return Ok(out!(Exit::Converged));
                }
                // Feasible already: restoration cannot help (roundoff stall).
                return Ok(out!(Exit::LineSearchFailed));
            }
            // ---- soft restoration (deviation 5, filter-line-search.md §4) ----
            if soft < SOFT_RESTO_MAX {
                let a = a_max.min(a_du);
                let zt: Vec<f64> = z.iter().zip(dz).map(|(p, d)| p + a * d).collect();
                let lt: Vec<f64> = lambda.iter().zip(dl).map(|(p, d)| p + a * d).collect();
                let mut vlt = vl.clone();
                let mut vut = vu.clone();
                for k in 0..n {
                    if has_lo[k] {
                        let s = zt[k] - lo[k];
                        vlt[k] = (vl[k] + a * dvl[k])
                            .clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
                    }
                    if has_hi[k] {
                        let s = hi[k] - zt[k];
                        vut[k] = (vu[k] + a * dvu[k])
                            .clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
                    }
                }
                if let Ok(et) = eval(nlp, &zt) {
                    // The free mode measures the error with μ = 0 (IPOPT `TrySoftRestoStep`).
                    let mu_pd = if free { 0.0 } else { mu };
                    let now = pd_error(nlp, &e, &z, &lambda, &vl, &vu, &lo, &hi, mu_pd);
                    let then = pd_error(nlp, &et, &zt, &lt, &vlt, &vut, &lo, &hi, mu_pd);
                    if then.is_finite() && then <= SOFT_RESTO_FACTOR * now {
                        if let HessianState::Exact { hv, .. } = &hess_state {
                            ho_state.save_hosu_prev(&z, hv, hv_fresh);
                        }
                        hess_state.update(nlp, nb_bfgs, &z, &e, &zt, &et, &lt);
                        let z_old = std::mem::replace(&mut z, zt);
                        let e_old = std::mem::replace(&mut e, et);
                        if let Some(sf) = &mut ho_state.sf {
                            sf.push(z_old, e_old.grad, e_old.g, e_old.jac);
                        }
                        lambda = lt;
                        vl = vlt;
                        vu = vut;
                        soft += 1;
                        last = (a, a, trials, dw);
                        last_ho = false;
                        ctx.iter += 1;
                        local_iter += 1;
                        continue;
                    }
                }
            }
            soft = 0;
            filter.add((1.0 - GAMMA_THETA) * theta, phi - GAMMA_PHI * theta);
            ctx.restorations += 1;
            let mu_r = mu.max(inf_pr);
            let hk = Hook {
                theta_r: theta,
                filter: &filter,
                mu,
                lo: lo.clone(),
                hi: hi.clone(),
            };
            let (r, back) = {
                let mut rn = RestorationNlp::with_hessian(
                    &mut *nlp,
                    &z,
                    mu_r,
                    opts.hessian_approximation == HessianApproximation::Exact,
                );
                let w0 = rn.initial(mu_r)?;
                let nr = w0.len();
                let mut rvl = vec![0.0; nr];
                let mut rvu = vec![0.0; nr];
                for k in 0..n {
                    if has_lo[k] {
                        rvl[k] = vl[k].min(RESTORATION_RHO);
                    }
                    if has_hi[k] {
                        rvu[k] = vu[k].min(RESTORATION_RHO);
                    }
                }
                for k in n..nr {
                    rvl[k] = mu_r / w0[k];
                }
                let st = Start {
                    z: w0,
                    lambda: Some(vec![0.0; m]),
                    vl: rvl,
                    vu: rvu,
                    mu: mu_r,
                };
                let r = run(&mut rn, st, opts, ctx, Some(&hk))?;
                let back = match &r.exit {
                    Exit::Returned => Ok(false),
                    Exit::Converged => match rn.inner_values(&r.z) {
                        Ok((_, gi)) if inf_norm(&gi) <= opts.tol => Ok(true),
                        _ => Err(Exit::LocallyInfeasible),
                    },
                    Exit::LineSearchFailed
                    | Exit::RegularizationFailed
                    | Exit::Diverged
                    | Exit::TinyStep { .. } => Err(Exit::RestorationFailed),
                    other => Err(other.clone()),
                };
                (r, back)
            };
            let reset_filter = match back {
                Ok(reset) => reset,
                Err(exit) => {
                    let mut o = out!(exit);
                    if o.exit == Exit::LocallyInfeasible {
                        // Report the least-infeasible point the restoration found.
                        o.z = r.z[..n].to_vec();
                    }
                    return Ok(o);
                }
            };
            z = r.z[..n].to_vec();
            vl = r.vl[..n].to_vec();
            vu = r.vu[..n].to_vec();
            // IPOPT's `bound_mult_reset_threshold` (Wächter's thesis; IPOPT docs): bound
            // multipliers from the restoration problem that are large carry its penalty scale,
            // not the original problem's, so reset them to the initial value 1.
            if inf_norm(&vl).max(inf_norm(&vu)) > BOUND_MULT_RESET {
                for k in 0..n {
                    vl[k] = if has_lo[k] { 1.0 } else { 0.0 };
                    vu[k] = if has_hi[k] { 1.0 } else { 0.0 };
                }
            }
            if reset_filter {
                filter.entries.clear();
            }
            e = eval(nlp, &z)?;
            lambda = ls_multipliers(nlp, &e, &vl, &vu, opts.linear_solver, &mut ls)
                .filter(|l| inf_norm(l) <= LAMBDA_MAX)
                .unwrap_or_else(|| vec![0.0; m]);
            hess_state.reset();
            ho_state.reset();
            last = (0.0, 0.0, 0, 0.0);
            last_ho = false;
            local_iter += 1;
            continue;
        };
        soft = 0;
        if !ftype {
            filter.add((1.0 - GAMMA_THETA) * theta, phi - GAMMA_PHI * theta);
        }
        if !watchdog_step {
            shortened = if trials > 0 { shortened + 1 } else { 0 };
            force_ls = false;
        }

        // ---- update (W&B eq. 14) ----
        // After an accepted higher-order or second-order-correction step every component moves
        // along that step's primal-dual direction (review R-06 for SOC).
        let (dl, dvl, dvu, a_du) = if let Some(ho) = ho_dual {
            ho
        } else {
            match &soc_step {
                None => (dl.to_vec(), dvl, dvu, a_du),
                Some(s2) => {
                    let (ds, dls) = s2.split_at(n);
                    let mut dvl_s = vec![0.0; n];
                    let mut dvu_s = vec![0.0; n];
                    let mut a: f64 = 1.0;
                    for k in 0..n {
                        if has_lo[k] {
                            let s = z[k] - lo[k];
                            dvl_s[k] = mu / s - vl[k] - vl[k] / s * ds[k];
                            if dvl_s[k] < 0.0 {
                                a = a.min(-tau * vl[k] / dvl_s[k]);
                            }
                        }
                        if has_hi[k] {
                            let s = hi[k] - z[k];
                            dvu_s[k] = mu / s - vu[k] + vu[k] / s * ds[k];
                            if dvu_s[k] < 0.0 {
                                a = a.min(-tau * vu[k] / dvu_s[k]);
                            }
                        }
                    }
                    (dls.to_vec(), dvl_s, dvu_s, a)
                }
            }
        };
        if let HessianState::Exact { hv, .. } = &hess_state {
            ho_state.save_hosu_prev(&z, hv, hv_fresh);
        }
        let z_old = std::mem::replace(&mut z, zt);
        for r in 0..m {
            lambda[r] += alpha * dl[r];
        }
        for k in 0..n {
            if has_lo[k] {
                vl[k] += a_du * dvl[k];
                let s = z[k] - lo[k];
                vl[k] = vl[k].clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
            }
            if has_hi[k] {
                vu[k] += a_du * dvu[k];
                let s = hi[k] - z[k];
                vu[k] = vu[k].clamp(mu / (KAPPA_SIGMA * s), KAPPA_SIGMA * mu / s);
            }
        }
        last = (alpha, a_du, trials, dw);
        last_ho = ho_accepted;
        tiny_last = tiny;
        ctx.iter += 1;
        local_iter += 1;
        let e_old = std::mem::replace(&mut e, et);
        // Multiplier reset as in the interim method (interior-point.md §5).
        if m > 0 && inf_norm(&lambda) > LAMBDA_RESET {
            if let Some(l) = ls_multipliers(nlp, &e, &vl, &vu, opts.linear_solver, &mut ls) {
                if inf_norm(&l) < inf_norm(&lambda) {
                    lambda = l;
                }
            }
        }
        hess_state.update(nlp, nb_bfgs, &z_old, &e_old, &z, &e, &lambda);
        if let Some(sf) = &mut ho_state.sf {
            sf.push(z_old, e_old.grad, e_old.g, e_old.jac);
        }
    }
}

/// Solve the NLP defined by `d` with the robust filter method, from `x0` (all variables, model
/// order) or the model's stored initial values.
///
/// A model with complementarity slots (`Model::complementarity`) is solved with the exact
/// penalty `ρ Σ w` added to the scaled objective, ρ starting at 10 × the scaled objective
/// gradient and growing tenfold, each converged solve starting the next, a failed one
/// restarting from `x0`, until every slot is at most [`PENALTY_SLOT_TOL`] (docs/numerical/
/// complementarity.md; Anitescu 2005, Leyffer, López-Calva & Nocedal 2006). If the last weight
/// still leaves a slot above it, the status is [`SolveStatus::ComplementarityFailed`].
pub fn solve(
    d: &DiffModel,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
) -> Result<SolveReport, ModelError> {
    let mut r = penalty_rounds(
        d,
        x0,
        p,
        opts,
        |r| r,
        |x, warm, o, rho| solve_once(d, x, p, o, rho, warm),
    )?;
    // If a caller-supplied dual warm start failed (not TimeLimit), retry once cold from the same
    // primal x0 so cross-cycle warm-starting can only help and never break convergence.
    if opts.warm_start.is_some()
        && !r.status.is_success()
        && !matches!(r.status, SolveStatus::TimeLimit)
        && r.iterations < opts.max_iter
        && r.solve_time < opts.max_time
    {
        let mut cold_opts = opts.clone();
        cold_opts.warm_start = None;
        cold_opts.warm_start_mu = None;
        cold_opts.max_iter = opts.max_iter.saturating_sub(r.iterations);
        cold_opts.max_time = (opts.max_time - r.solve_time).max(1e-9);
        let mut r2 = penalty_rounds(
            d,
            x0,
            p,
            &cold_opts,
            |r| r,
            |x, warm, o, rho| solve_once(d, x, p, o, rho, warm),
        )?;
        let prev_iters = r.iterations;
        let mut combined_log = std::mem::take(&mut r.log);
        for mut rec in std::mem::take(&mut r2.log) {
            rec.iter += prev_iters;
            combined_log.push(rec);
        }
        r2.log = combined_log;
        r2.iterations += prev_iters;
        r2.solve_time += r.solve_time;
        r2.halley_stats.attempted += r.halley_stats.attempted;
        r2.halley_stats.accepted += r.halley_stats.accepted;
        r = r2;
    }
    Ok(r)
}

/// The penalty loop of [`solve`] around `round(x, opts, ρ)`, which solves the model (or an NLP
/// equivalent to it, such as the shooting NLP) from the `T` point `x` with penalty weight ρ and
/// the remaining budget `opts`. Without complementarity slots it is one round with ρ = 0. The
/// slots are judged on `report(r).x`; iterations, time and the log add up over the rounds.
pub(crate) fn penalty_rounds<R>(
    d: &DiffModel,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
    report: impl Fn(&mut R) -> &mut SolveReport,
    mut round: impl FnMut(
        Option<&[f64]>,
        Option<&SolveReport>,
        &SolveOptions,
        f64,
    ) -> Result<R, ModelError>,
) -> Result<R, ModelError> {
    let slots: Vec<usize> = d
        .compiled()
        .model()
        .complementarity
        .iter()
        .map(|c| c.slot.index())
        .collect();
    if slots.is_empty() {
        return round(x0, None, opts, 0.0);
    }
    let start = Instant::now();
    // ρ starts at 10 × the scaled objective gradient at the start (at least 10, at most 1000).
    let g0 = {
        let mut nlp = ModelNlp::new(d, p, x0)?;
        let z = nlp.initial();
        let mut g = vec![0.0; z.len()];
        match nlp.gradient(&z, &mut g) {
            Ok(_) => inf_norm(&g),
            Err(_) => 0.0,
        }
    };
    let g0 = if g0.is_finite() {
        g0.clamp(1.0, OBJ_SCALE_MAX_GRADIENT)
    } else {
        1.0
    };
    let mut rho = PENALTY_WEIGHT0 * g0;
    let mut x: Option<Vec<f64>> = x0.map(<[f64]>::to_vec);
    let (mut iterations, mut log) = (0, Vec::new());
    let mut halley_stats = HigherOrderStats::default();
    // The report of the last converged round: the next round starts from its primal and dual
    // point (review O-05).
    let mut warm: Option<SolveReport> = None;
    for round_no in 0..PENALTY_ROUNDS {
        let left = SolveOptions {
            max_iter: opts.max_iter.saturating_sub(iterations),
            max_time: opts.max_time - start.elapsed().as_secs_f64(),
            ..opts.clone()
        };
        let mut out = round(x.as_deref(), warm.as_ref(), &left, rho)?;
        if warm.is_some() {
            // A warm-started round that fails is tried once more from the same point with a
            // cold start (review O-05), so the warm start can only save iterations.
            let r = report(&mut out);
            let failed = !r.status.is_success() && !matches!(r.status, SolveStatus::TimeLimit);
            if failed && r.iterations < left.max_iter {
                for mut rec in std::mem::take(&mut r.log) {
                    rec.iter += iterations;
                    log.push(rec);
                }
                iterations += r.iterations;
                halley_stats.attempted += r.halley_stats.attempted;
                halley_stats.accepted += r.halley_stats.accepted;
                let cold = SolveOptions {
                    max_iter: opts.max_iter.saturating_sub(iterations),
                    max_time: opts.max_time - start.elapsed().as_secs_f64(),
                    ..opts.clone()
                };
                out = round(x.as_deref(), None, &cold, rho)?;
            }
        }
        let r = report(&mut out);
        for mut rec in std::mem::take(&mut r.log) {
            rec.iter += iterations;
            log.push(rec);
        }
        iterations += r.iterations;
        halley_stats.attempted += r.halley_stats.attempted;
        halley_stats.accepted += r.halley_stats.accepted;
        r.iterations = iterations;
        r.halley_stats = halley_stats;
        r.solve_time = start.elapsed().as_secs_f64();
        let worst = slots.iter().map(|&i| r.x[i].abs()).fold(0.0, f64::max);
        let last = round_no + 1 == PENALTY_ROUNDS
            || iterations >= opts.max_iter
            || matches!(r.status, SolveStatus::TimeLimit);
        let met = r.status.is_success() && worst <= PENALTY_SLOT_STOP * PENALTY_SLOT_TOL;
        let met_at_last = last && r.status.is_success() && worst <= PENALTY_SLOT_TOL;
        if met || last {
            r.log = log;
            if met || met_at_last {
                r.message = format!("{} (penalty weight {rho:.0e})", r.message);
            } else if r.status.is_success() {
                r.status = SolveStatus::ComplementarityFailed;
                r.message = format!(
                    "a complementarity condition is not met ({worst:.3e} > {PENALTY_SLOT_TOL:.0e}) with penalty weight {rho:.0e}"
                );
            }
            return Ok(out);
        }
        // A converged round continues from its answer; a failed one (a weight too small can
        // leave the penalized problem unbounded) starts again from the original point.
        if r.status.is_success() {
            x = Some(r.x.clone());
            let mut w = r.clone();
            w.log = Vec::new();
            warm = Some(w);
        } else {
            x = x0.map(<[f64]>::to_vec);
            warm = None;
        }
        rho *= PENALTY_GROWTH;
    }
    unreachable!("the last round returns")
}

/// Result of [`solve_nlp`].
#[derive(Clone, Debug)]
pub struct NlpReport {
    /// Termination status (as in [`SolveReport`]).
    pub status: SolveStatus,
    /// Last accepted iterate.
    pub z: Vec<f64>,
    /// Objective at `z`, without the NLP's own scaling.
    pub objective: f64,
    /// Equality-constraint multipliers of the unscaled problem.
    pub lambda: Vec<f64>,
    /// Lower- and upper-bound multipliers of the unscaled problem (zero for an infinite bound).
    pub z_lower: Vec<f64>,
    /// See `z_lower`.
    pub z_upper: Vec<f64>,
    /// Iterations, including those of restoration phases.
    pub iterations: usize,
    /// Number of restoration phases.
    pub restorations: usize,
    /// `‖g(z)‖∞`.
    pub primal_infeasibility: f64,
    /// Per-iteration log (when `opts.log`).
    pub log: Vec<IterationRecord>,
    /// Higher-order step counters (attempted / accepted).
    pub halley_stats: HigherOrderStats,
}

/// Solve a general [`Nlp`] (not a compiled model) with the filter method from `z0`, moved
/// strictly inside the bounds first. Used by the shooting NLPs of [`crate::shooting`]; the
/// objective is scaled only by the NLP's own [`Nlp::objective_scale`].
pub fn solve_nlp(
    nlp: &mut dyn Nlp,
    z0: &[f64],
    opts: &SolveOptions,
) -> Result<NlpReport, ModelError> {
    validate_higher_order(opts)?;
    let mut z = z0.to_vec();
    push_inside(&mut z, nlp.lower(), nlp.upper());
    let mult = |b: &[f64]| -> Vec<f64> {
        b.iter()
            .map(|v| if v.is_finite() { 1.0 } else { 0.0 })
            .collect()
    };
    let (vl, vu) = (mult(nlp.lower()), mult(nlp.upper()));
    let mut ctx = Ctx {
        start: Instant::now(),
        iter: 0,
        log: Vec::new(),
        restorations: 0,
        halley_stats: HigherOrderStats::default(),
    };
    let st = Start {
        z,
        lambda: None,
        vl,
        vu,
        mu: MU0,
    };
    let o = run(nlp, st, opts, &mut ctx, None)?.or_acceptable();
    let status = match o.exit {
        Exit::Converged => SolveStatus::Converged,
        Exit::Acceptable => SolveStatus::Acceptable,
        Exit::MaxIterations => SolveStatus::MaxIterations,
        Exit::TimeLimit => SolveStatus::TimeLimit,
        Exit::LineSearchFailed => SolveStatus::LineSearchFailed,
        Exit::RegularizationFailed => SolveStatus::RegularizationFailed,
        Exit::Diverged => SolveStatus::Diverged,
        Exit::LinearSolverFailed(s) => SolveStatus::LinearSolverFailed(s),
        Exit::LocallyInfeasible => SolveStatus::LocallyInfeasible,
        Exit::RestorationFailed | Exit::Returned => SolveStatus::RestorationFailed,
        Exit::TinyStep { feasible: true } => SolveStatus::Acceptable,
        Exit::TinyStep { feasible: false } => SolveStatus::LineSearchFailed,
    };
    let scale = nlp.objective_scale();
    let objective = nlp.objective(&o.z)? / scale;
    let mut g = vec![0.0; nlp.m()];
    nlp.constraints(&o.z, &mut g)?;
    Ok(NlpReport {
        status,
        objective,
        lambda: o.lambda.iter().map(|v| v / scale).collect(),
        z_lower: o.vl.iter().map(|v| v / scale).collect(),
        z_upper: o.vu.iter().map(|v| v / scale).collect(),
        z: o.z,
        iterations: ctx.iter,
        restorations: ctx.restorations,
        primal_infeasibility: inf_norm(&g),
        log: ctx.log,
        halley_stats: ctx.halley_stats,
    })
}

/// `(i, ∇f + Jᵀλ at x_i)` for every fixed variable `i` of `d` (`lower == upper`), with `λ` the
/// multipliers of the NLP rows in model order (equal to the model rows: slacks enter no model
/// row). `None` when the derivatives cannot be evaluated at `x`.
pub(crate) fn fixed_variable_multipliers(
    d: &DiffModel,
    x: &[f64],
    p: &[f64],
    lambda: &[f64],
) -> Option<Vec<(usize, f64)>> {
    let model = d.compiled().model();
    let fixed: Vec<usize> = model
        .variables
        .values()
        .enumerate()
        .filter(|(_, v)| v.lower == v.upper)
        .map(|(i, _)| i)
        .collect();
    if fixed.is_empty() {
        return Some(Vec::new());
    }
    let mut ws = d.workspace();
    let mut g = vec![0.0; x.len()];
    d.objective_gradient(x, p, &mut ws, &mut g).ok()?;
    let pat = d.jacobian_pattern();
    let mut c = vec![0.0; model.constraints.len()];
    let mut jv = vec![0.0; pat.col_idx.len()];
    d.jacobian_values(x, p, &mut ws, &mut c, &mut jv).ok()?;
    for r in 0..pat.nrows {
        for q in pat.row_ptr[r]..pat.row_ptr[r + 1] {
            g[pat.col_idx[q] as usize] += lambda[r] * jv[q];
        }
    }
    Some(fixed.into_iter().map(|i| (i, g[i])).collect())
}

fn solve_once(
    d: &DiffModel,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
    penalty_weight: f64,
    warm: Option<&SolveReport>,
) -> Result<SolveReport, ModelError> {
    validate_higher_order(opts)?;
    let start = Instant::now();
    let mut nlp = ModelNlp::new(d, p, x0)?;
    let mut z = nlp.initial();
    // For a caller-supplied cross-cycle WarmStart (opts.warm_start), inspect initial primal
    // infeasibility before committing to small μ₀ and tight bound pushes: if a large disturbance
    // or setpoint jump shifted the active set (init_pr > 1e-2), keep the warm primal x0 but start
    // duals cold so the barrier solver does not get trapped against stale active bounds.
    let mut ws_init_pr = f64::INFINITY;
    let ws_struct_ok = warm.is_none()
        && opts.warm_start.as_ref().is_some_and(|ws| {
            ws.z_lower.len() <= nlp.nx
                && ws.z_upper.len() <= nlp.nx
                && ws.lambda.len() <= nlp.m()
                && ws.z_lower.iter().all(|v| v.is_finite())
                && ws.z_upper.iter().all(|v| v.is_finite())
                && ws.lambda.iter().all(|v| v.is_finite())
        });
    if ws_struct_ok {
        let mut g0_init = vec![0.0; nlp.m()];
        if nlp.constraints(&z, &mut g0_init).is_ok() {
            ws_init_pr = inf_norm(&g0_init);
        }
    }
    let ws_valid = ws_struct_ok && ws_init_pr <= 1e-2;
    if warm.is_some() || opts.warm_start_mu.is_some() {
        push_inside_by(
            &mut z,
            nlp.lower(),
            nlp.upper(),
            WARM_BOUND_PUSH,
            WARM_BOUND_PUSH,
        );
    } else if ws_valid {
        // IPOPT warm_start_bound_push = 1e-3 (relaxed vs 1e-9 used for exact penalty rounds).
        push_inside_by(&mut z, nlp.lower(), nlp.upper(), 1e-3, 1e-3);
    } else {
        push_inside(&mut z, nlp.lower(), nlp.upper());
    }
    // Gradient-based objective scaling (W&B §3.8; IPOPT `nlp_scaling_max_gradient` = 100).
    if std::env::var("GK_NOSCALE").is_err() {
        let mut g0 = vec![0.0; z.len()];
        if nlp.gradient(&z, &mut g0).is_ok() {
            let gmax = inf_norm(&g0);
            if gmax.is_finite() && gmax > OBJ_SCALE_MAX_GRADIENT {
                nlp.obj_scale = OBJ_SCALE_MAX_GRADIENT / gmax;
            }
        }
    }
    nlp.penalty_weight = penalty_weight;
    let mut vl: Vec<f64> = nlp
        .lower()
        .iter()
        .map(|v| if v.is_finite() { 1.0 } else { 0.0 })
        .collect();
    let mut vu: Vec<f64> = nlp
        .upper()
        .iter()
        .map(|v| if v.is_finite() { 1.0 } else { 0.0 })
        .collect();
    // Warm start (review O-05 & cross-cycle MPC/MHE): multipliers of the previous round/cycle,
    // in this round's objective scale, kept at least μ₀/gap so that the start is well centred.
    struct DualSeed<'a> {
        lam: &'a [f64],
        zl: &'a [f64],
        zu: &'a [f64],
        mu: f64,
    }
    let mut lambda0 = None;
    let mut mu0 = opts.warm_start_mu.unwrap_or(MU0);
    let dual_seed = if let Some(w) = warm {
        Some(DualSeed {
            lam: &w.lambda,
            zl: &w.z_lower,
            zu: &w.z_upper,
            mu: WARM_MU0,
        })
    } else if ws_valid {
        opts.warm_start.as_ref().map(|ws| DualSeed {
            lam: ws.lambda.as_slice(),
            zl: ws.z_lower.as_slice(),
            zu: ws.z_upper.as_slice(),
            mu: opts
                .warm_start_mu
                .or(ws.mu)
                .unwrap_or(1e-4)
                .max(ws_init_pr * 0.1)
                .clamp(1e-6, 1e-2),
        })
    } else {
        None
    };
    if let Some(DualSeed {
        lam: w_lam,
        zl: w_zl,
        zu: w_zu,
        mu: w_mu,
    }) = dual_seed
    {
        let os = nlp.obj_scale;
        let (lo, hi) = (nlp.lower().to_vec(), nlp.upper().to_vec());
        mu0 = w_mu;
        let floor = |gap: f64| mu0 / gap.max(f64::MIN_POSITIVE);
        let mult_cap = 1e6;
        for (k, &i) in nlp.free.iter().enumerate() {
            if i < w_zl.len() && lo[k].is_finite() {
                vl[k] = (w_zl[i] * os).clamp(0.0, mult_cap).max(floor(z[k] - lo[k]));
            }
            if i < w_zu.len() && hi[k].is_finite() {
                vu[k] = (w_zu[i] * os).clamp(0.0, mult_cap).max(floor(hi[k] - z[k]));
            }
        }
        // A slack s_r of row r (residual c_r − s_r) has stationarity −λ_r − v_L + v_U = 0.
        for (r, slack) in nlp.slack_of.iter().enumerate() {
            if let Some(k) = *slack {
                let l = (w_lam.get(r).copied().unwrap_or(0.0) * os).clamp(-mult_cap, mult_cap);
                if lo[k].is_finite() {
                    vl[k] = (-l).max(0.0).max(floor(z[k] - lo[k]));
                }
                if hi[k].is_finite() {
                    vu[k] = l.max(0.0).max(floor(hi[k] - z[k]));
                }
            }
        }
        if !w_lam.is_empty() && w_lam.len() <= nlp.m() {
            let mut l0 = vec![0.0; nlp.m()];
            for (dst, &src) in l0.iter_mut().zip(w_lam.iter()) {
                *dst = (src * os).clamp(-mult_cap, mult_cap);
            }
            lambda0 = Some(l0);
        }
    }
    let mut ctx = Ctx {
        start,
        iter: 0,
        log: Vec::new(),
        restorations: 0,
        halley_stats: HigherOrderStats::default(),
    };
    let st = Start {
        z,
        lambda: lambda0,
        vl,
        vu,
        mu: mu0,
    };
    let o = run(&mut nlp, st, opts, &mut ctx, None)?.or_acceptable();
    let tiny = matches!(o.exit, Exit::TinyStep { .. });
    let iter = ctx.iter;
    let status = match o.exit {
        Exit::Converged => SolveStatus::Converged,
        Exit::Acceptable => SolveStatus::Acceptable,
        Exit::MaxIterations => SolveStatus::MaxIterations,
        Exit::TimeLimit => SolveStatus::TimeLimit,
        Exit::LineSearchFailed => SolveStatus::LineSearchFailed,
        Exit::RegularizationFailed => SolveStatus::RegularizationFailed,
        Exit::Diverged => SolveStatus::Diverged,
        Exit::LinearSolverFailed(s) => SolveStatus::LinearSolverFailed(s),
        Exit::LocallyInfeasible => SolveStatus::LocallyInfeasible,
        Exit::RestorationFailed | Exit::Returned => SolveStatus::RestorationFailed,
        Exit::TinyStep { feasible: true } => SolveStatus::Acceptable,
        Exit::TinyStep { feasible: false } => SolveStatus::LineSearchFailed,
    };
    let x = nlp.x_of(&o.z);
    let (f, c) = nlp.model_values(&o.z)?;
    let mut z_lower = vec![0.0; nlp.nx];
    let mut z_upper = vec![0.0; nlp.nx];
    for (k, &i) in nlp.free.iter().enumerate() {
        z_lower[i] = o.vl[k];
        z_upper[i] = o.vu[k];
    }
    // A fixed variable (lower == upper, removed from the NLP) reports ζ = ∂L/∂x = ∇f + Jᵀλ, the
    // sensitivity ∂f*/∂v of the optimum to its value, split by sign so that the model's
    // stationarity ∇f + Jᵀλ − z_L + z_U = 0 also holds there (shooting-pins.md §5 step 4).
    // Reported multipliers are those of the unscaled problem (divided by the objective scale
    // below), so ζ is computed unscaled and scaled here to match.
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
    let resto = ctx.restorations;
    let message = match &status {
        SolveStatus::Acceptable | SolveStatus::LineSearchFailed if tiny => format!(
            "search direction became too small at iteration {iter} (steps at the rounding level with the barrier parameter at its floor; scaled error {:.3e}, primal infeasibility {inf_pr:.3e})",
            o.scaled_error
        ),
        SolveStatus::Converged => {
            format!("converged in {iter} iterations ({resto} restoration phases)")
        }
        SolveStatus::Acceptable => format!(
            "solved to an acceptable level in {iter} iterations ({resto} restoration phases; scaled error {:.3e})",
            o.scaled_error
        ),
        SolveStatus::MaxIterations => format!("maximum iterations ({iter}) reached"),
        SolveStatus::TimeLimit => "time limit reached".into(),
        SolveStatus::LineSearchFailed => format!(
            "line search failed at iteration {iter} at a feasible point (primal infeasibility {inf_pr:.3e})"
        ),
        SolveStatus::RegularizationFailed => "KKT regularization failed".into(),
        SolveStatus::ComplementarityFailed => "a complementarity condition is not met".into(),
        SolveStatus::Diverged => "iterates diverged".into(),
        SolveStatus::LinearSolverFailed(s) => s.clone(),
        SolveStatus::LocallyInfeasible => format!(
            "converged to a point of locally minimal infeasibility ({inf_pr:.3e}); the problem may be infeasible"
        ),
        SolveStatus::RestorationFailed => {
            format!("feasibility restoration failed at iteration {iter} (primal infeasibility {inf_pr:.3e})")
        }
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
        lambda: o.lambda.iter().map(|v| v / nlp.obj_scale).collect(),
        z_lower: z_lower.iter().map(|v| v / nlp.obj_scale).collect(),
        z_upper: z_upper.iter().map(|v| v / nlp.obj_scale).collect(),
        iterations: iter,
        primal_infeasibility: inf_pr.max(0.0),
        dual_infeasibility: o.inf_du / nlp.obj_scale,
        complementarity: o.compl,
        scaled_error: o.scaled_error,
        mu: o.mu,
        solve_time: start.elapsed().as_secs_f64(),
        log: ctx.log,
        halley_stats: ctx.halley_stats,
        active_set_stats: crate::active_set::ActiveSetStats::default(),
        message,
        domain_guards: 0,
        eliminated_intermediates: 0,
        released_equations: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_objective_increase_is_rejected() {
        // Review N-02 (NLP fuzz seed 17): from φ = 274 the filter took h-type steps to 9.9e5,
        // 5.7e18 and 2.8e34 while θ fell. IPOPT's obj_max_inc = 5 rejects a rise of more than
        // 5 + log10|φ_ref| orders of magnitude (5 + 1 when |φ_ref| ≤ 10).
        let filter = Filter {
            entries: Vec::new(),
            theta_max: 1e10,
        };
        let r = |phi: f64| Ref {
            theta: 0.6,
            phi,
            dphi: -1.0,
            theta_min: 1e-4,
        };
        // log10(9.9e5 − 274) = 6.0 < 5 + log10(274) = 7.4: θ falls enough, h-type step.
        assert_eq!(r(274.0).accept(1.0, 0.28, 9.9e5, &filter), Some(false));
        // log10(5.7e18 − 9.9e5) = 18.8 > 5 + 6.0: rejected however much θ falls.
        assert_eq!(r(9.9e5).accept(1.0, 0.14, 5.7e18, &filter), None);
        // |φ_ref| ≤ 10 uses basval 1: a rise of 2e6 (log10 6.3 > 6) is rejected, 1e5 is not.
        assert_eq!(r(1.0).accept(1.0, 0.1, 1.0 + 2e6, &filter), None);
        assert_eq!(r(1.0).accept(1.0, 0.1, 1.0 + 1e5, &filter), Some(false));
    }

    #[test]
    fn quality_function_sigma_is_near_the_grid_minimum() {
        // Two bounded variables, one moving toward its bound in the affine step: the oracle's
        // σ must reach (to the section tolerance) the minimum of q over a fine grid.
        let z = [1.0, 2.0];
        let lo = [0.0, f64::NEG_INFINITY];
        let hi = [f64::INFINITY, 3.0];
        let (vl, vu) = ([0.5, 0.0], [0.0, 2.0]);
        let q = QualityFunction {
            z: &z,
            lo: &lo,
            hi: &hi,
            vl: &vl,
            vu: &vu,
            tau: 0.99,
            dual2: 0.3,
            primal2: 0.2,
            nb: 2,
            dz: [vec![-0.9, 0.8], vec![0.4, -0.3]],
            dvl: [vec![-0.4, 0.0], vec![0.2, 0.0]],
            dvu: [vec![0.0, -1.5], vec![0.0, 0.9]],
        };
        let avg = 0.5 * (1.0 * 0.5 + 1.0 * 2.0);
        let sigma = q.sigma(avg, 1e-11, 1e3 * avg);
        let best = (1..=10_000)
            .map(|i| q.eval(i as f64 * 1e-4))
            .fold(f64::INFINITY, f64::min);
        assert!(q.eval(sigma) <= best * 1.02 + 1e-12, "σ = {sigma}");
    }

    #[test]
    fn probing_sigma_vanishes_when_the_affine_step_closes_the_gap() {
        // The affine step reaches the bound and drives the multiplier to zero: μ_aff = 0, σ = 0.
        let (z, lo, hi, vl, vu) = ([1.0], [0.0], [f64::INFINITY], [2.0], [0.0]);
        let mut q = QualityFunction {
            z: &z,
            lo: &lo,
            hi: &hi,
            vl: &vl,
            vu: &vu,
            tau: 0.99,
            dual2: 0.0,
            primal2: 0.0,
            nb: 1,
            dz: [vec![-1.0], vec![0.0]],
            dvl: [vec![-2.0], vec![0.0]],
            dvu: [vec![0.0], vec![0.0]],
        };
        assert_eq!(q.probing_sigma(2.0), 0.0);
        // Half the gap left in both factors: μ_aff = ξ̄ / 4, σ = 1/64.
        q.dz[0][0] = -0.5;
        q.dvl[0][0] = -1.0;
        assert!((q.probing_sigma(2.0) - 1.0 / 64.0).abs() < 1e-15);
    }

    #[test]
    fn damping_enters_barrier_and_its_gradient() {
        // κ_d μ (z − lo) for lower-only, κ_d μ (hi − z) for upper-only, nothing for two-sided.
        let mu = 0.1;
        let lo = [0.0, f64::NEG_INFINITY, 0.0];
        let hi = [f64::INFINITY, 0.0, 1.0];
        let z = [2.0, -3.0, 0.5];
        let expect = -mu * (2.0f64.ln() + 3.0f64.ln() + 0.5f64.ln() + 0.5f64.ln())
            + KAPPA_D * mu * (2.0 + 3.0);
        assert!((barrier(&z, 0.0, &lo, &hi, mu) - expect).abs() < 1e-15);
        assert_eq!(damping(lo[0], hi[0], mu), KAPPA_D * mu);
        assert_eq!(damping(lo[1], hi[1], mu), -KAPPA_D * mu);
        assert_eq!(damping(lo[2], hi[2], mu), 0.0);
    }
}
