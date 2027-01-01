//! Dynamic optimization and estimation by shooting (IMODE 8 and 9, docs/numerical/shooting.md §5).
//!
//! The problem is the transcribed IMODE 5/6 model `T` (built with NODES = 2, so every variable
//! has one copy per grid point) with its discretization rows ([`OcpLayout::dae_rows`]: the
//! collocation rows and the copies of the model's equality equations) replaced by integration:
//!
//! - **Single shooting.** The copies of every original variable at `t_1 … t_N` and of every
//!   derivative are functions of the remaining free variables of `T` (the decisions, the values
//!   at `t_0` when free, and the extra variables of the objective such as ℓ₁ slacks), computed
//!   by integrating the DAE interval by interval with the inputs held as in
//!   [`crate::integrate`]. Their derivatives are chained through the interval sensitivities,
//!   `dx_k = ∂Φ_k/∂θ_k · dθ_k`, `θ_k = [x_{k−1}, u_{k−1}, u_k]`.
//! - **Multiple shooting.** The differential states at `t_1 … t_N` stay free variables of the
//!   NLP and every interval starts from the state at its own start; the continuity rows
//!   `x_k − Φ_k(x_{k−1}, u_{k−1}, u_k) = 0` join them (Bock & Plitt 1984). Algebraic values and
//!   derivatives at `t_k` still come from interval `k`.
//!
//! Every other row of `T` stays a row of the NLP, evaluated at the integrated values (so path
//! inequalities, move limits, the reference trajectories and the ℓ₁ objective rows keep their
//! meaning), and an eliminated variable with a finite bound becomes a row `x_e − s = 0` with a
//! bounded slack. Inequality rows get slacks as in [`crate::nlp::ModelNlp`].
//!
//! In multiple shooting the default Lagrangian Hessian is [`HessianMode::Structured`]: the
//! model's curvature exactly plus a partitioned BFGS of the integration curvature (Griewank &
//! Toint 1982; docs/numerical/shooting.md §5.3); [`HessianMode::StructuredFd`] differences the
//! latter per interval instead (§5.4). Otherwise it is a damped BFGS approximation (Nocedal & Wright, *Numerical
//! Optimization*, 2nd ed., Procedure 18.2, with the Shanno–Phua initial scaling, eq. 6.20),
//! restarted when the objective factor σ changes (entering or leaving feasibility restoration).
//! It is dense only on the columns where the Lagrangian can be nonlinear: from the structural
//! pattern (T's Hessian pattern mapped through the dependencies of the eliminated variables),
//! ℓ₁ slacks and other columns that enter only linearly get none, which keeps the KKT matrix
//! sparse. [`HessianMode::FiniteDifference`] instead differences the exact Lagrangian gradient
//! along column groups of that pattern (Curtis, Powell & Reid 1974). The BFGS update follows the cloud prototype of this module
//! (2026-12-10).

#![allow(clippy::needless_range_loop)]

use gekko_rs_autodiff::{AdWorkspace, DiffModel};
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_core::model::{DecisionKind, DecisionSpec, ParameterRole};
use gekko_rs_core::transcribe::Transcription;
use std::time::Instant;

use crate::filter::{solve_nlp, NlpReport};
use crate::integrate::{integrate_interval_along, start_rates, Dae, IntegratorOptions};
use crate::ipm::{SolveOptions, SolveReport, SolveStatus};
use crate::nlp::Nlp;
use crate::shooting::Shooting;

/// Where a DAE input (an original parameter) comes from at one grid point of `T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputSource {
    /// A fixed parameter of `T` (index).
    Parameter(usize),
    /// A variable of `T` (a decision; index).
    Variable(usize),
}

/// How the transcribed model `T` lays out the original DAE.
#[derive(Clone, Debug)]
pub struct OcpLayout {
    /// The grid `t_0 … t_N`.
    pub time: Vec<f64>,
    /// `T` variable of every original variable at every grid point.
    pub var_grid: Vec<Vec<usize>>,
    /// `T` variable of the derivative of every original variable at `t_1 … t_N` (empty for
    /// algebraic variables).
    pub deriv_grid: Vec<Vec<usize>>,
    /// Every original parameter at every grid point.
    pub inputs: Vec<Vec<InputSource>>,
    /// Decisions that move linearly inside an interval (MV_TYPE = 1), per original parameter.
    pub linear: Vec<bool>,
    /// Inputs held over each interval at their value from the interval's end, `u_k` on
    /// `(t_{k−1}, t_k]` (GEKKO's MV: a move at `t_k` acts over the step it ends; A-36). The
    /// others are held at the value from the start, as in IMODE 7 (A-35). Ignored by GEKKO's
    /// collocation steps (`Method::Collocation`), which keep A-15.
    pub hold_end: Vec<bool>,
    /// Rows of `T` replaced by integration.
    pub dae_rows: Vec<usize>,
}

impl OcpLayout {
    /// The layout of `t`, the transcription of `src` on `time` with NODES = 2, for the point
    /// residual `r` of `src`. Grid rows follow `r`'s `S` columns; the inputs are `src`'s
    /// parameters followed by `r.free`, the free variables, whose grid copies are decisions held
    /// over the interval they end, as an MV (shooting.md §8, A-47).
    pub fn new(
        src: &gekko_rs_core::Model,
        t: &Transcription,
        time: &[f64],
        r: &gekko_rs_core::dae::DaeResidual,
    ) -> Self {
        let idx = |v: &[gekko_rs_core::ids::VariableId]| -> Vec<usize> {
            v.iter().map(|i| i.index()).collect()
        };
        let mut inputs: Vec<Vec<InputSource>> = (0..src.parameters.len())
            .map(|q| {
                (0..time.len())
                    .map(|k| match &t.decisions[q] {
                        Some(ids) => InputSource::Variable(ids[k].index()),
                        None => InputSource::Parameter(t.parameters[q][k].index()),
                    })
                    .collect()
            })
            .collect();
        for &i in &r.free {
            inputs.push(
                t.variables[i]
                    .iter()
                    .map(|v| InputSource::Variable(v.index()))
                    .collect(),
            );
        }
        let decision = |f: fn(&DecisionSpec) -> bool, free: bool| -> Vec<bool> {
            src.parameters
                .values()
                .map(|q| matches!(&q.role, ParameterRole::Decision(d) if f(d)))
                .chain(r.free.iter().map(|_| free))
                .collect()
        };
        Self {
            time: time.to_vec(),
            var_grid: r.var_of.iter().map(|&i| idx(&t.variables[i])).collect(),
            deriv_grid: r.var_of.iter().map(|&i| idx(&t.derivatives[i])).collect(),
            inputs,
            // MV_TYPE = 1 holds for a fixed MV trajectory as well (A-49).
            linear: src
                .parameters
                .values()
                .map(|q| q.moves_linearly())
                .chain(r.free.iter().map(|_| false))
                .collect(),
            hold_end: decision(|d| !d.linear && d.kind == DecisionKind::Piecewise, true),
            dae_rows: t.dae_rows.iter().map(|r| r.index()).collect(),
        }
    }
}

/// Multipliers of `T` recovered from a shooting solve ([`ShootingOcp::recover`]).
struct Multipliers {
    lambda: Vec<f64>,
    z_lower: Vec<f64>,
    z_upper: Vec<f64>,
    dual_infeasibility: f64,
    costates: Vec<Vec<f64>>,
}

/// Integrator work and size of a shooting solve, with where its time went.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShootingStats {
    /// Accepted integrator steps, all evaluations.
    pub steps: usize,
    /// Rejected integrator steps, all evaluations.
    pub rejected: usize,
    /// Horizon integrations (each with or without sensitivities).
    pub integrations: usize,
    /// Seconds in integration and sensitivities (with the rows of `T` they feed).
    pub integrate_secs: f64,
    /// Seconds in the Hessian approximation (updates and assembly).
    pub hessian_secs: f64,
    /// Seconds of the whole solve; the rest is the interior-point method (KKT assembly and
    /// factorization, line search).
    pub total_secs: f64,
    /// Columns of the NLP (`w` and slacks).
    pub n_cols: usize,
    /// Columns where the Lagrangian can be nonlinear.
    pub n_nonlinear: usize,
    /// Entries of the Hessian structure (lower triangle).
    pub hess_nnz: usize,
    /// Entries of the constraint Jacobian.
    pub jac_nnz: usize,
    /// [`HessianMode::Adaptive`]: the BFGS solve did not converge and the differenced one was
    /// run from the guesses.
    pub switched: bool,
    /// Iterations of the BFGS solve when it was retried.
    pub first_iterations: usize,
    /// Seconds of the BFGS solve when it was retried.
    pub first_secs: f64,
}

fn domain(msg: String) -> ModelError {
    Diagnostic::new(ErrorKind::DomainEvaluationError, msg).into()
}

struct Eval {
    key: Vec<u64>,
    /// `T` variables at this point.
    xt: Vec<f64>,
    /// Continuity defects `s_k − Φ_k` (multiple shooting), `nd` per interval.
    cont: Vec<f64>,
    /// `∂(eliminated)/∂w` (`n_elim × nw`) and `∂Φ_k/∂w` (`nd N × nw`), when computed.
    sens: Option<(Vec<f64>, Vec<f64>)>,
    /// Interval sensitivities `(∂x_k/∂θ_k, ∂w_k/∂θ_k)` along every direction of `θ_k`, when
    /// asked for (multiplier recovery).
    blocks: Vec<(Vec<f64>, Vec<f64>)>,
}

/// Where multiple shooting starts its node states (shooting.md §5.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// At their guesses, as the simultaneous method starts.
    Guess,
    /// At one single-shooting sweep of the guesses: continuous from the start, but it follows
    /// the guess wherever it leads (a singularity included).
    Sweep,
}

/// Approximation of the Lagrangian Hessian of the shooting NLP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HessianMode {
    /// Damped BFGS, dense on the columns where the Lagrangian can be nonlinear.
    Bfgs,
    /// Multiple shooting (shooting.md §5.3): the model's curvature `Jᵀ ∇²Φ J` exactly (the
    /// automatic-differentiation Hessian of `T` through the sensitivities) plus a partitioned
    /// damped BFGS of the integrated states' curvature, one element per interval on its
    /// columns `θ_k` (Griewank & Toint 1982). Sparse: interval blocks joined only through the
    /// columns they share. Single shooting falls back to [`HessianMode::Bfgs`].
    Structured,
    /// As [`HessianMode::Structured`], with the integration curvature of each interval by
    /// forward differences of its element gradient instead of BFGS (shooting.md §5.4): columns
    /// grouped so that no interval holds two of a group, about `max |θ_k|` integrations per
    /// Hessian. Single shooting falls back to [`HessianMode::FiniteDifference`].
    StructuredFd,
    /// The default in multiple shooting (shooting.md §5.6): [`HessianMode::Structured`] from
    /// the sweep start; when that solve does not converge, a retry from the guesses with
    /// [`HessianMode::StructuredFd`]. Single shooting: [`HessianMode::Bfgs`].
    Adaptive,
    /// Forward differences of the exact Lagrangian gradient along grouped columns, on the
    /// structural pattern of the Hessian.
    FiniteDifference,
}

/// One element of the structured Hessian: the curvature of interval `k`'s integration,
/// `Σ_e μ_e ∇²x_e + Σ_j λ_j ∇²Φ_j` over the eliminated variables `e` and continuity rows `j` of
/// the interval, a function of the columns `θ_k` alone.
struct Element {
    cols: Vec<usize>,
    elims: Vec<usize>,
    conts: Vec<usize>,
}

/// Partitioned BFGS state: one dense matrix per element on its columns.
struct PartBfgs {
    sigma: f64,
    b: Vec<Vec<f64>>,
    initialized: Vec<bool>,
    /// Previous point (`w` part) and each element's sensitivities there
    /// ([`ShootingOcp::element_sens`]).
    prev: Option<(Vec<f64>, Vec<Vec<f64>>)>,
}

/// One damped BFGS update (Nocedal & Wright, Procedure 18.2) of the `n × n` matrix `b` along
/// `s` with gradient change `y`, scaled on its first usable step by `yᵀy / sᵀy` (Shanno–Phua,
/// eq. 6.20).
fn damped_bfgs(b: &mut [f64], n: usize, s: &[f64], y: &[f64], initialized: &mut bool) {
    let sy: f64 = s.iter().zip(y).map(|(a, b)| a * b).sum();
    let yy: f64 = y.iter().map(|v| v * v).sum();
    if !*initialized && sy > 0.0 {
        let gam = yy / sy;
        b.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..n {
            b[i * n + i] = gam;
        }
        *initialized = true;
    }
    let bs: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| b[i * n + j] * s[j]).sum())
        .collect();
    let sbs: f64 = s.iter().zip(&bs).map(|(a, b)| a * b).sum();
    if sbs > 0.0 {
        let theta = if sy >= 0.2 * sbs {
            1.0
        } else {
            0.8 * sbs / (sbs - sy)
        };
        let rr: Vec<f64> = y
            .iter()
            .zip(&bs)
            .map(|(yv, bv)| theta * yv + (1.0 - theta) * bv)
            .collect();
        let sr: f64 = s.iter().zip(&rr).map(|(a, b)| a * b).sum();
        if sr > 0.0 {
            for i in 0..n {
                for j in 0..n {
                    b[i * n + j] += -bs[i] * bs[j] / sbs + rr[i] * rr[j] / sr;
                }
            }
        }
    }
}

struct Bfgs {
    sigma: f64,
    b: Vec<f64>,
    initialized: bool,
    /// Previous point (`w` part), objective gradient and Jacobian values (structure order).
    prev: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
}

/// The shooting NLP (module docs). Variables `z = [w, slacks]`, `w` the free variables of `T`.
pub struct ShootingOcp<'a> {
    d: &'a DiffModel,
    p: Vec<f64>,
    dae: &'a Dae,
    lay: &'a OcpLayout,
    iopts: IntegratorOptions,
    multiple: bool,
    nd: usize,
    na: usize,
    /// `T` variable of every column of `w`.
    w_vars: Vec<usize>,
    col_of: Vec<Option<usize>>,
    /// Eliminated `T` variables and their index.
    elim_vars: Vec<usize>,
    elim_of: Vec<Option<usize>>,
    x_template: Vec<f64>,
    /// Rows of `T` kept, with their slack column.
    kept: Vec<(usize, Option<usize>)>,
    /// Bound rows of eliminated variables: (elim index, slack column), `x_e − s = 0`; or, for a
    /// pinned copy (equal bounds), (elim index, `None`) and the row `x_e − v = 0` with `v` in
    /// `pin_value` (shooting-pins.md §3.4).
    brows: Vec<(usize, Option<usize>)>,
    /// Value of each bound row's pin (`NaN` for a slack row).
    pin_value: Vec<f64>,
    c_lo: Vec<f64>,
    c_hi: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    jac_struct: Vec<(usize, usize)>,
    hess_struct: Vec<(usize, usize)>,
    /// How the Lagrangian Hessian is approximated.
    hess_mode: HessianMode,
    /// Size of the BFGS matrix (`nl_cols.len()`).
    nb: usize,
    /// Columns where the Lagrangian can be nonlinear (the BFGS matrix lives on them).
    nl_cols: Vec<usize>,
    /// Column groups of the finite-difference Hessian: no row of the pattern has two columns
    /// of one group (Curtis, Powell & Reid 1974).
    colors: Vec<Vec<usize>>,
    /// Columns of `w` each eliminated variable depends on.
    elim_dep: Vec<Vec<usize>>,
    /// Columns of `w` each continuity row depends on.
    cont_dep: Vec<Vec<usize>>,
    /// Columns of `w` that `θ_k` of interval `k` (index `k − 1`) depends on.
    theta_cols: Vec<Vec<usize>>,
    /// Columns of each kept row (structure order) and of each bound row.
    row_cols: Vec<Vec<usize>>,
    t_jac_rows: Vec<Vec<(usize, usize)>>,
    ws: AdWorkspace,
    buf_c: Vec<f64>,
    buf_jac: Vec<f64>,
    buf_g: Vec<f64>,
    cache: Option<Eval>,
    bfgs: Bfgs,
    /// Elements of the structured Hessian, one per interval (multiple shooting only).
    elements: Vec<Element>,
    /// Where the node states start.
    pub start: Start,
    /// Column groups of the structured finite differences ([`HessianMode::StructuredFd`]).
    elem_colors: Vec<Vec<usize>>,
    /// Position in `hess_struct` of each lower-triangle pair (structured Hessian only).
    hess_pos: std::collections::HashMap<(usize, usize), usize>,
    pbfgs: PartBfgs,
    obj_scale: f64,
    /// Columns of the complementarity slots (`Model::complementarity`, elastic only) and their
    /// `T` variables: the penalty `ρ Σ w` is added to the scaled objective
    /// (docs/numerical/complementarity.md).
    penalty_cols: Vec<(usize, usize)>,
    /// Weight ρ of the penalty; 0 leaves the objective alone.
    penalty_weight: f64,
    /// Integrator work so far.
    pub stats: ShootingStats,
}

impl<'a> ShootingOcp<'a> {
    /// The NLP for `T = d` with parameters `p`, starting from the `T` point `x0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &'a DiffModel,
        p: &[f64],
        x0: &[f64],
        dae: &'a Dae,
        lay: &'a OcpLayout,
        iopts: IntegratorOptions,
        shooting: Shooting,
        hess_mode: HessianMode,
    ) -> Result<Self, ModelError> {
        Self::build(d, p, x0, dae, lay, iopts, shooting, hess_mode, false)
    }

    /// The square system of an IMODE 7 boundary value problem (shooting-pins.md §4): the free
    /// values at `t_0` of differential variables (`free_initial`) are the unknowns, with the
    /// multiple-shooting states; the rows are the pinned copies, the equality rows of `T` that
    /// are not replaced by integration (ties, periodic objects) and the continuity rows.
    /// Inequalities and bounds are left out: IMODE 7 checks them, it does not impose them
    /// (A-35). A free algebraic value at `t_0` is not an unknown: the integration starts from
    /// consistent values. Square when `n() == m()`.
    pub fn new_square(
        d: &'a DiffModel,
        p: &[f64],
        x0: &[f64],
        dae: &'a Dae,
        lay: &'a OcpLayout,
        iopts: IntegratorOptions,
        shooting: Shooting,
    ) -> Result<Self, ModelError> {
        Self::build(d, p, x0, dae, lay, iopts, shooting, HessianMode::Bfgs, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        d: &'a DiffModel,
        p: &[f64],
        x0: &[f64],
        dae: &'a Dae,
        lay: &'a OcpLayout,
        iopts: IntegratorOptions,
        shooting: Shooting,
        hess_mode: HessianMode,
        square: bool,
    ) -> Result<Self, ModelError> {
        let model = d.compiled().model();
        let nt = model.variables.len();
        let r = &dae.residual;
        let (nd, na) = (r.differential.len(), r.algebraic.len());
        let n_grid = lay.time.len();
        let multiple = shooting == Shooting::Multiple && n_grid > 2;
        // The structured Hessian needs the interval separation of multiple shooting.
        let hess_mode = match hess_mode {
            HessianMode::Adaptive if multiple => HessianMode::Structured,
            HessianMode::Structured | HessianMode::Adaptive if !multiple => HessianMode::Bfgs,
            HessianMode::StructuredFd if !multiple => HessianMode::FiniteDifference,
            h => h,
        };
        let structured = matches!(
            hess_mode,
            HessianMode::Structured | HessianMode::StructuredFd
        );
        let mut elim_of = vec![None; nt];
        let mut elim_vars = Vec::new();
        let mut mark = |v: usize, elim_of: &mut Vec<Option<usize>>| {
            if elim_of[v].is_none() {
                elim_of[v] = Some(elim_vars.len());
                elim_vars.push(v);
            }
        };
        let is_diff: Vec<bool> = {
            let mut f = vec![false; r.n_vars];
            for &i in &r.differential {
                f[i] = true;
            }
            f
        };
        for k in 1..n_grid {
            for i in 0..r.n_vars {
                if !(multiple && is_diff[i]) {
                    mark(lay.var_grid[i][k], &mut elim_of);
                }
            }
            for &i in &r.differential {
                mark(lay.deriv_grid[i][k - 1], &mut elim_of);
            }
        }
        let vars: Vec<_> = model.variables.values().collect();
        let mut x_template: Vec<f64> = x0.to_vec();
        let mut held = vec![false; nt];
        if square {
            for &i in &r.algebraic {
                held[lay.var_grid[i][0]] = true;
            }
        }
        let mut col_of = vec![None; nt];
        let mut w_vars = Vec::new();
        let (mut lo, mut hi) = (Vec::new(), Vec::new());
        for v in 0..nt {
            if elim_of[v].is_some() {
                continue;
            }
            if vars[v].lower == vars[v].upper {
                x_template[v] = vars[v].lower;
            } else if held[v] {
                // Square system: a free algebraic value at t_0 keeps its given value.
            } else {
                col_of[v] = Some(w_vars.len());
                w_vars.push(v);
                lo.push(vars[v].lower);
                hi.push(vars[v].upper);
            }
        }
        let nw = w_vars.len();
        // Structural dependencies of the eliminated variables and continuity rows.
        // Only inputs that a DAE equality reads can move the integrated values. In single
        // shooting every later interval depends on the earlier inputs, so an unused one (such as
        // an elastic slot) would make a dense column of the Jacobian and the Hessian for nothing.
        let used = dae.inputs_used();
        let input_cols = |k: usize| -> Vec<usize> {
            let mut c: Vec<usize> = lay
                .inputs
                .iter()
                .zip(&used)
                .filter(|&(_, &u)| u)
                .filter_map(|(q, _)| match q[k] {
                    InputSource::Variable(v) => col_of[v],
                    InputSource::Parameter(_) => None,
                })
                .collect();
            c.sort_unstable();
            c.dedup();
            c
        };
        let union = |a: &[usize], b: &[usize]| -> Vec<usize> {
            let mut c: Vec<usize> = a.iter().chain(b).copied().collect();
            c.sort_unstable();
            c.dedup();
            c
        };
        let mut elim_dep = vec![Vec::new(); elim_vars.len()];
        let mut cont_dep = Vec::new();
        let mut theta_cols = Vec::new();
        let mut elements: Vec<Element> = Vec::new();
        let mut x_dep: Vec<usize> = r
            .differential
            .iter()
            .filter_map(|&i| col_of[lay.var_grid[i][0]])
            .collect();
        x_dep.sort_unstable();
        for k in 1..n_grid {
            let start = if multiple && k > 1 {
                let mut c: Vec<usize> = r
                    .differential
                    .iter()
                    .filter_map(|&i| col_of[lay.var_grid[i][k - 1]])
                    .collect();
                c.sort_unstable();
                c
            } else {
                x_dep.clone()
            };
            // The start slot of a held-from-the-end input reads t_k, already in input_cols(k).
            let theta = union(&union(&start, &input_cols(k - 1)), &input_cols(k));
            let mut elims = Vec::new();
            for i in 0..r.n_vars {
                if let Some(e) = elim_of[lay.var_grid[i][k]] {
                    elim_dep[e] = theta.clone();
                    elims.push(e);
                }
            }
            for &i in &r.differential {
                if let Some(e) = elim_of[lay.deriv_grid[i][k - 1]] {
                    elim_dep[e] = theta.clone();
                    elims.push(e);
                }
            }
            let mut conts = Vec::new();
            if multiple {
                for &i in &r.differential {
                    let own = col_of[lay.var_grid[i][k]].into_iter().collect::<Vec<_>>();
                    conts.push(cont_dep.len());
                    cont_dep.push(union(&theta, &own));
                }
                elements.push(Element {
                    cols: theta.clone(),
                    elims,
                    conts,
                });
            }
            theta_cols.push(theta.clone());
            x_dep = theta;
        }
        // Rows: kept rows of T, bound rows, continuity rows.
        let is_dae = {
            let mut f = vec![false; model.constraints.len()];
            for &q in &lay.dae_rows {
                f[q] = true;
            }
            f
        };
        let pat = d.jacobian_pattern();
        let mut t_jac_rows: Vec<Vec<(usize, usize)>> = Vec::new();
        for rr in 0..pat.nrows {
            t_jac_rows.push(
                (pat.row_ptr[rr]..pat.row_ptr[rr + 1])
                    .map(|q| (pat.col_idx[q] as usize, q))
                    .collect(),
            );
        }
        let mut kept = Vec::new();
        let (mut c_lo, mut c_hi) = (Vec::new(), Vec::new());
        let mut slack_lo = Vec::new();
        let mut slack_hi = Vec::new();
        let mut row_cols: Vec<Vec<usize>> = Vec::new();
        for (q, c) in model.constraints.values().enumerate() {
            if is_dae[q] || (square && !c.is_equality()) {
                continue;
            }
            let mut cols: Vec<usize> = Vec::new();
            for &(v, _) in &t_jac_rows[q] {
                if let Some(c) = col_of[v] {
                    cols.push(c);
                } else if let Some(e) = elim_of[v] {
                    cols.extend_from_slice(&elim_dep[e]);
                }
            }
            cols.sort_unstable();
            cols.dedup();
            row_cols.push(cols);
            c_lo.push(c.lower);
            c_hi.push(c.upper);
            if c.is_equality() {
                kept.push((q, None));
            } else {
                kept.push((q, Some(nw + slack_lo.len())));
                slack_lo.push(c.lower);
                slack_hi.push(c.upper);
            }
        }
        let mut brows = Vec::new();
        let mut pin_value = Vec::new();
        for (e, &v) in elim_vars.iter().enumerate() {
            let (l, h) = (vars[v].lower, vars[v].upper);
            if l == h {
                // A pinned copy: an equality row, not a fixed slack column.
                brows.push((e, None));
                pin_value.push(l);
                row_cols.push(elim_dep[e].clone());
            } else if !square && (l.is_finite() || h.is_finite()) {
                brows.push((e, Some(nw + slack_lo.len())));
                pin_value.push(f64::NAN);
                slack_lo.push(l);
                slack_hi.push(h);
                row_cols.push(elim_dep[e].clone());
            }
        }
        lo.extend_from_slice(&slack_lo);
        hi.extend_from_slice(&slack_hi);
        let mut jac_struct = Vec::new();
        for (i, cols) in row_cols.iter().enumerate() {
            for &c in cols {
                jac_struct.push((i, c));
            }
            let slack = if i < kept.len() {
                kept[i].1
            } else {
                brows[i - kept.len()].1
            };
            if let Some(s) = slack {
                jac_struct.push((i, s));
            }
        }
        let m0 = row_cols.len();
        for (j, cols) in cont_dep.iter().enumerate() {
            for &c in cols {
                jac_struct.push((m0 + j, c));
            }
        }
        // Structural pattern of the reduced Lagrangian Hessian: a pair of T variables coupled
        // in T's Hessian couples their columns (an eliminated variable stands for the columns
        // it depends on), and an eliminated variable is a nonlinear function of its columns.
        let cols_of = |v: usize| -> Vec<usize> {
            if let Some(c) = col_of[v] {
                vec![c]
            } else if let Some(e) = elim_of[v] {
                elim_dep[e].clone()
            } else {
                Vec::new()
            }
        };
        // The dense BFGS needs only the nonlinear columns, not the pairs: in single shooting the
        // late intervals depend on every earlier decision, so the pair set is quadratic in the
        // columns for each eliminated variable and building it dominated the setup.
        let need_pairs = hess_mode != HessianMode::Bfgs;
        let mut pairs = std::collections::BTreeSet::new();
        let mut nonlinear = vec![false; nw];
        let mut add = |a: &[usize], b: &[usize]| {
            if a.is_empty() || b.is_empty() {
                return;
            }
            for &c in a.iter().chain(b) {
                nonlinear[c] = true;
            }
            if need_pairs {
                for &i in a {
                    for &j in b {
                        pairs.insert((i.max(j), i.min(j)));
                    }
                }
            }
        };
        let hp = d.hessian_pattern();
        for r in 0..hp.nrows {
            let a = cols_of(r);
            for q in hp.row_ptr[r]..hp.row_ptr[r + 1] {
                add(&a, &cols_of(hp.col_idx[q] as usize));
            }
        }
        // The eliminated variables of one interval share their dependencies: add each set once.
        let mut last: Option<&Vec<usize>> = None;
        for dep in &elim_dep {
            if last != Some(dep) {
                add(dep, dep);
                last = Some(dep);
            }
        }
        if structured {
            // An interval's integration curvature lives on θ_k × θ_k.
            for el in &elements {
                if !el.elims.is_empty() || !el.conts.is_empty() {
                    add(&el.cols, &el.cols);
                }
            }
        }
        let nl_cols: Vec<usize> = (0..nw).filter(|&c| nonlinear[c]).collect();
        let hess_struct: Vec<(usize, usize)> = match hess_mode {
            HessianMode::FiniteDifference
            | HessianMode::Structured
            | HessianMode::StructuredFd
            | HessianMode::Adaptive => pairs.iter().copied().collect(),
            HessianMode::Bfgs => {
                let mut h = Vec::new();
                for (a, &i) in nl_cols.iter().enumerate() {
                    for &j in &nl_cols[..=a] {
                        h.push((i, j));
                    }
                }
                h
            }
        };
        // Greedy grouping of the columns of the symmetric pattern.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nw];
        for &(i, j) in &hess_struct {
            adj[i].push(j);
            if i != j {
                adj[j].push(i);
            }
        }
        let mut color_of = vec![usize::MAX; nw];
        let mut colors: Vec<Vec<usize>> = Vec::new();
        // Only the global finite-difference Hessian uses these groups.
        let grouped: &[usize] = if hess_mode == HessianMode::FiniteDifference {
            &nl_cols
        } else {
            &[]
        };
        for &c in grouped {
            // Columns sharing a row with c (distance-2 neighbours) cannot share its group.
            let mut used = std::collections::BTreeSet::new();
            for &r in &adj[c] {
                for &o in &adj[r] {
                    if color_of[o] != usize::MAX {
                        used.insert(color_of[o]);
                    }
                }
            }
            let k = (0..).find(|k| !used.contains(k)).expect("unbounded");
            color_of[c] = k;
            if k == colors.len() {
                colors.push(Vec::new());
            }
            colors[k].push(c);
        }
        // Groups of element columns for the structured finite differences: no element holds
        // two columns of one group.
        let mut elem_colors: Vec<Vec<usize>> = Vec::new();
        if hess_mode == HessianMode::StructuredFd {
            let mut elems_of: Vec<Vec<usize>> = vec![Vec::new(); nw];
            for (k, el) in elements.iter().enumerate() {
                for &c in &el.cols {
                    elems_of[c].push(k);
                }
            }
            let mut color_of = vec![usize::MAX; nw];
            for c in 0..nw {
                if elems_of[c].is_empty() {
                    continue;
                }
                let mut used = std::collections::BTreeSet::new();
                for &k in &elems_of[c] {
                    for &o in &elements[k].cols {
                        if color_of[o] != usize::MAX {
                            used.insert(color_of[o]);
                        }
                    }
                }
                let g = (0..).find(|g| !used.contains(g)).expect("unbounded");
                color_of[c] = g;
                if g == elem_colors.len() {
                    elem_colors.push(Vec::new());
                }
                elem_colors[g].push(c);
            }
        }
        let hess_pos = if structured {
            hess_struct
                .iter()
                .enumerate()
                .map(|(k, &ij)| (ij, k))
                .collect()
        } else {
            Default::default()
        };
        let penalty_cols: Vec<(usize, usize)> = model
            .complementarity
            .iter()
            .filter_map(|c| col_of[c.slot.index()].map(|col| (col, c.slot.index())))
            .collect();
        Ok(Self {
            penalty_cols,
            penalty_weight: 0.0,
            d,
            p: p.to_vec(),
            dae,
            lay,
            iopts,
            multiple,
            nd,
            na,
            w_vars,
            col_of,
            elim_vars,
            elim_of,
            x_template,
            kept,
            brows,
            pin_value,
            c_lo,
            c_hi,
            lo,
            hi,
            jac_struct,
            hess_struct,
            hess_mode,
            nb: nl_cols.len(),
            nl_cols,
            colors,
            elim_dep,
            cont_dep,
            theta_cols,
            row_cols,
            t_jac_rows,
            ws: d.workspace(),
            buf_c: vec![0.0; model.constraints.len()],
            buf_jac: vec![0.0; pat.col_idx.len()],
            buf_g: vec![0.0; nt],
            cache: None,
            hess_pos,
            pbfgs: PartBfgs {
                sigma: f64::NAN,
                b: Vec::new(),
                initialized: Vec::new(),
                prev: None,
            },
            elements,
            // The BFGS forms start from the sweep, the differenced ones at the guesses
            // (shooting.md §5.5).
            start: match hess_mode {
                HessianMode::Bfgs | HessianMode::Structured => Start::Sweep,
                _ => Start::Guess,
            },
            elem_colors,
            bfgs: Bfgs {
                sigma: f64::NAN,
                b: Vec::new(),
                initialized: false,
                prev: None,
            },
            obj_scale: 1.0,
            stats: ShootingStats::default(),
        })
    }

    fn nw(&self) -> usize {
        self.w_vars.len()
    }

    /// The complementarity penalty `ρ Σ w` at `z` (linear: nothing in the Hessian).
    fn penalty(&self, z: &[f64]) -> f64 {
        if self.penalty_weight == 0.0 {
            return 0.0;
        }
        self.penalty_weight * self.penalty_cols.iter().map(|&(c, _)| z[c]).sum::<f64>()
    }

    /// Set the weight ρ of the complementarity penalty.
    pub fn set_penalty_weight(&mut self, rho: f64) {
        self.penalty_weight = rho;
    }

    fn n_cont(&self) -> usize {
        if self.multiple {
            self.nd * (self.lay.time.len() - 1)
        } else {
            0
        }
    }

    /// The starting point: the free variables of `x0`; for multiple shooting the states at the
    /// grid points from a single-shooting sweep with the starting inputs; slacks at their rows.
    pub fn initial(&mut self) -> Result<Vec<f64>, ModelError> {
        let nw = self.nw();
        // Every column at its guess: in multiple shooting the states at the nodes too, as the
        // simultaneous method starts (shooting.md §5.5). Free variables (A-47) are then started
        // where the variables they stand for meet their guesses.
        let mut z: Vec<f64> = self.w_vars.iter().map(|&v| self.x_template[v]).collect();
        self.start_free(&mut z)?;
        if self.multiple && self.start == Start::Sweep {
            // Integrate once as single shooting and take the node states from it.
            let xt = self.sweep(&z)?;
            for (c, &v) in self.w_vars.iter().enumerate() {
                if self.is_state(v) {
                    z[c] = xt[v];
                }
            }
        }
        let xt = self.point(&z, false)?.xt.clone();
        z.resize(self.n(), 0.0);
        let c = self.t_constraints(&xt)?;
        for (i, &(q, s)) in self.kept.iter().enumerate() {
            if let Some(s) = s {
                z[s] = c[q].clamp(self.c_lo[i], self.c_hi[i]);
            }
        }
        for &(e, s) in &self.brows {
            if let Some(s) = s {
                z[s] = xt[self.elim_vars[e]].clamp(self.lo[s], self.hi[s]);
            }
        }
        debug_assert!(z.len() == nw + (self.n() - nw));
        Ok(z)
    }

    fn is_state(&self, v: usize) -> bool {
        let r = &self.dae.residual;
        r.differential
            .iter()
            .any(|&i| self.lay.var_grid[i][1..].contains(&v))
    }

    /// `T` point at `w` by one single-shooting sweep (values only), ignoring the node states.
    fn sweep(&mut self, w: &[f64]) -> Result<Vec<f64>, ModelError> {
        let was = self.multiple;
        self.multiple = false;
        let out = self.integrate(w, false).map(|e| e.xt);
        self.multiple = was;
        out
    }

    /// Start the columns of free variables (A-47) by Gauss–Newton on the guesses: minimize
    /// `Σ ((x_a(w) − x̂_a) / max(1, |x̂_a|))²` over those columns, `x_a` the eliminated algebraic
    /// variables and `x̂_a` their guesses, at most three steps, each clamped to the bounds
    /// (shooting.md §8). Which variable is free is a structural choice (declaration order);
    /// this start does not depend on it.
    fn start_free(&mut self, z: &mut [f64]) -> Result<(), ModelError> {
        let nw = self.nw();
        let r = &self.dae.residual;
        let nf = r.free.len();
        if nf == 0 {
            return Ok(());
        }
        let q0 = self.lay.inputs.len() - nf;
        let mut fc: Vec<usize> = self.lay.inputs[q0..]
            .iter()
            .flat_map(|q| {
                q.iter().filter_map(|s| match s {
                    InputSource::Variable(v) => self.col_of[*v],
                    InputSource::Parameter(_) => None,
                })
            })
            .collect();
        fc.sort_unstable();
        fc.dedup();
        let mut rows: Vec<(usize, usize)> = Vec::new();
        for &i in &r.algebraic {
            for &v in &self.lay.var_grid[i] {
                if let Some(e) = self.elim_of[v] {
                    rows.push((e, v));
                }
            }
        }
        let nc = fc.len();
        if nc == 0 || rows.is_empty() || nc > gekko_rs_linalg::MAX_DENSE_N {
            return Ok(());
        }
        let wt: Vec<f64> = rows
            .iter()
            .map(|&(_, v)| 1.0 / self.x_template[v].abs().max(1.0))
            .collect();
        for _ in 0..3 {
            let e = match self.integrate(&z[..nw], true) {
                Ok(e) => e,
                // The guesses cannot be integrated: leave the start to the solver.
                Err(_) => return Ok(()),
            };
            let (jd, _) = e.sens.as_ref().expect("with sensitivities");
            let mut a = gekko_rs_linalg::DenseMatrix::zeros(nc);
            let mut b = vec![0.0; nc];
            for (&(ei, v), &w) in rows.iter().zip(&wt) {
                let res = w * (e.xt[v] - self.x_template[v]);
                let jr: Vec<(usize, f64)> = fc
                    .iter()
                    .enumerate()
                    .map(|(a, &c)| (a, w * jd[ei * nw + c]))
                    .filter(|(_, j)| *j != 0.0)
                    .collect();
                for &(p, jp) in &jr {
                    b[p] -= jp * res;
                    for &(q, jq) in &jr {
                        if q <= p {
                            a.add(p, q, jp * jq);
                        }
                    }
                }
            }
            for p in 0..nc {
                a.add(p, p, 1e-10 * (1.0 + a.get(p, p)));
            }
            let f = match gekko_rs_linalg::Ldlt::factor(&a) {
                Ok(f) => f,
                Err(_) => return Ok(()),
            };
            if f.solve(&mut b).is_err() || b.iter().any(|v| !v.is_finite()) {
                return Ok(());
            }
            let mut step = 0.0f64;
            for (&c, d) in fc.iter().zip(&b) {
                let nv = (z[c] + d).clamp(self.lo[c], self.hi[c]);
                step = step.max((nv - z[c]).abs() / z[c].abs().max(1.0));
                z[c] = nv;
            }
            if step < 1e-10 {
                break;
            }
        }
        Ok(())
    }

    fn t_constraints(&mut self, xt: &[f64]) -> Result<Vec<f64>, ModelError> {
        let mut c = vec![0.0; self.buf_c.len()];
        self.d
            .constraint_values(xt, &self.p, &mut self.ws, &mut c)?;
        Ok(c)
    }

    fn point(&mut self, z: &[f64], sens: bool) -> Result<&Eval, ModelError> {
        let key: Vec<u64> = z[..self.nw()].iter().map(|v| v.to_bits()).collect();
        let hit = matches!(&self.cache, Some(e) if e.key == key && (e.sens.is_some() || !sens));
        if !hit {
            let e = self.integrate(&z[..self.nw()], sens)?;
            self.cache = Some(e);
        }
        Ok(self.cache.as_ref().expect("just set"))
    }

    /// Integrate the horizon at `w`; with `sens`, also the derivatives of every eliminated
    /// variable and continuity defect with respect to `w`.
    fn integrate(&mut self, w: &[f64], sens: bool) -> Result<Eval, ModelError> {
        let t0 = Instant::now();
        let e = self.integrate_with(w, sens, false);
        self.stats.integrate_secs += t0.elapsed().as_secs_f64();
        e
    }

    /// [`Self::integrate`]; with `all_directions` (and `sens`), the sensitivities of every
    /// interval along every direction of `θ_k` are kept in [`Eval::blocks`].
    fn integrate_with(
        &mut self,
        w: &[f64],
        sens: bool,
        all_directions: bool,
    ) -> Result<Eval, ModelError> {
        let lay = self.lay;
        let r = &self.dae.residual;
        let (nd, na) = (self.nd, self.na);
        let np = r.n_params;
        let nw = w.len();
        let n_grid = lay.time.len();
        let mut xt = self.x_template.clone();
        for (c, &v) in self.w_vars.iter().enumerate() {
            xt[v] = w[c];
        }
        let collocation = matches!(self.iopts.method, crate::integrate::Method::Collocation(_));
        // The source of input q in the slot of grid point k; `start` is the interval-start slot,
        // which a held-from-the-end input takes from t_{k+1}.
        let source = |q: usize, k: usize, start: bool| -> InputSource {
            if start && !collocation && lay.hold_end[q] && k + 1 < n_grid {
                lay.inputs[q][k + 1]
            } else {
                lay.inputs[q][k]
            }
        };
        let input = |xt: &[f64], p: &[f64], k: usize, start: bool| -> Vec<f64> {
            (0..np)
                .map(|q| match source(q, k, start) {
                    InputSource::Parameter(i) => p[i],
                    InputSource::Variable(v) => xt[v],
                })
                .collect()
        };
        let input_rows = |k: usize, start: bool, out: &mut [f64], col_of: &[Option<usize>]| {
            // ∂u_k/∂w (np × nw), unit rows for decision columns.
            out.iter_mut().for_each(|v| *v = 0.0);
            for q in 0..np {
                if let InputSource::Variable(v) = source(q, k, start) {
                    if let Some(c) = col_of[v] {
                        out[q * nw + c] = 1.0;
                    }
                }
            }
        };
        let s0: Vec<f64> = (0..r.n_vars).map(|i| xt[lay.var_grid[i][0]]).collect();
        let p0 = input(&xt, &self.p, 0, false);
        let fail = |e: crate::integrate::IntegrationError| {
            domain(format!("integration failed at t = {}: {}", e.t, e.message))
        };
        let mut wk = start_rates(self.dae, lay.time[0], &s0, &p0, &self.iopts).map_err(fail)?;
        let mut x: Vec<f64> = r.differential.iter().map(|&i| s0[i]).collect();
        let n_elim = self.elim_vars.len();
        let mut jd = if sens {
            vec![0.0; n_elim * nw]
        } else {
            Vec::new()
        };
        let ncont = self.n_cont();
        let mut cj = if sens {
            vec![0.0; ncont * nw]
        } else {
            Vec::new()
        };
        let mut cont = vec![0.0; ncont];
        // ∂x_{k−1}/∂w (nd × nw).
        let mut dxprev = vec![0.0; nd * nw];
        if sens {
            for (a, &i) in r.differential.iter().enumerate() {
                if let Some(c) = self.col_of[lay.var_grid[i][0]] {
                    dxprev[a * nw + c] = 1.0;
                }
            }
        }
        let nt = nd + 2 * np;
        let mut dtheta = vec![0.0; nt * nw];
        let mut urow = vec![0.0; np * nw];
        let mut h = lay.time[1] - lay.time[0];
        let mut blocks = Vec::new();
        for k in 1..n_grid {
            let pk0 = input(&xt, &self.p, k - 1, true);
            let pk1 = input(&xt, &self.p, k, false);
            // Only the directions of θ_k that w moves need sensitivities: a fixed start state
            // (x_0, a pinned s_k) or a fixed input has a zero row of dθ (shooting-pins.md §3.5).
            // `all_directions` keeps every one (the multiplier recovery needs ∂Φ/∂x_{k−1}).
            let mut active = Vec::new();
            if sens {
                dtheta[..nd * nw].copy_from_slice(&dxprev);
                input_rows(k - 1, true, &mut urow, &self.col_of);
                dtheta[nd * nw..(nd + np) * nw].copy_from_slice(&urow);
                input_rows(k, false, &mut urow, &self.col_of);
                dtheta[(nd + np) * nw..].copy_from_slice(&urow);
                let cols = &self.theta_cols[k - 1];
                active = (0..nt)
                    .filter(|&t| all_directions || cols.iter().any(|&c| dtheta[t * nw + c] != 0.0))
                    .collect();
            }
            let iv = integrate_interval_along(
                self.dae,
                lay.time[k - 1],
                lay.time[k],
                &x,
                &wk,
                h,
                &pk0,
                &pk1,
                &lay.linear,
                &self.iopts,
                if sens { Some(&active[..]) } else { None },
            )
            .map_err(fail)?;
            self.stats.steps += iv.steps;
            self.stats.rejected += iv.rejected;
            h = iv.next_h;
            // Values.
            for (a, &i) in r.differential.iter().enumerate() {
                let v = lay.var_grid[i][k];
                if self.multiple {
                    cont[(k - 1) * nd + a] = xt[v] - iv.x[a];
                } else {
                    xt[v] = iv.x[a];
                }
                xt[lay.deriv_grid[i][k - 1]] = iv.w[a];
            }
            for (b, &i) in r.algebraic.iter().enumerate() {
                xt[lay.var_grid[i][k]] = iv.w[nd + b];
            }
            if let Some((dx, dw)) = &iv.sens {
                if all_directions {
                    blocks.push((dx.clone(), dw.clone()));
                }
                // dθ = [dx_{k−1}; du_{k−1}; du_k] (set above). Only the columns θ_k depends on
                // are nonzero.
                let cols = &self.theta_cols[k - 1];
                let mul = |m: &[f64], rows: usize, out: &mut [f64]| {
                    for a in 0..rows {
                        let o = &mut out[a * nw..(a + 1) * nw];
                        for t in 0..nt {
                            let f = m[a * nt + t];
                            if f != 0.0 {
                                let src = &dtheta[t * nw..(t + 1) * nw];
                                for &c in cols {
                                    o[c] += f * src[c];
                                }
                            }
                        }
                    }
                };
                let mut dxk = vec![0.0; nd * nw];
                mul(dx, nd, &mut dxk);
                let mut dwk = vec![0.0; (nd + na) * nw];
                mul(dw, nd + na, &mut dwk);
                let mut put = |v: usize, row: &[f64]| {
                    if let Some(e) = self.elim_of[v] {
                        jd[e * nw..(e + 1) * nw].copy_from_slice(row);
                    }
                };
                for (a, &i) in r.differential.iter().enumerate() {
                    put(lay.var_grid[i][k], &dxk[a * nw..(a + 1) * nw]);
                    put(lay.deriv_grid[i][k - 1], &dwk[a * nw..(a + 1) * nw]);
                }
                for (b, &i) in r.algebraic.iter().enumerate() {
                    put(lay.var_grid[i][k], &dwk[(nd + b) * nw..(nd + b + 1) * nw]);
                }
                if self.multiple {
                    for (a, &i) in r.differential.iter().enumerate() {
                        let row = &mut cj[((k - 1) * nd + a) * nw..((k - 1) * nd + a + 1) * nw];
                        for c in 0..nw {
                            row[c] = -dxk[a * nw + c];
                        }
                        if let Some(c) = self.col_of[lay.var_grid[i][k]] {
                            row[c] += 1.0;
                        }
                    }
                    // The next interval starts from the state columns.
                    dxprev.iter_mut().for_each(|v| *v = 0.0);
                    for (a, &i) in r.differential.iter().enumerate() {
                        if let Some(c) = self.col_of[lay.var_grid[i][k]] {
                            dxprev[a * nw + c] = 1.0;
                        }
                    }
                } else {
                    dxprev = dxk;
                }
            }
            x = if self.multiple {
                r.differential
                    .iter()
                    .map(|&i| xt[lay.var_grid[i][k]])
                    .collect()
            } else {
                iv.x
            };
            wk = iv.w;
        }
        self.stats.integrations += 1;
        Ok(Eval {
            key: w.iter().map(|v| v.to_bits()).collect(),
            xt,
            cont,
            sens: sens.then_some((jd, cj)),
            blocks,
        })
    }

    /// `T` point of `z` (after a solve).
    pub fn t_point(&mut self, z: &[f64]) -> Result<Vec<f64>, ModelError> {
        Ok(self.point(z, false)?.xt.clone())
    }

    fn residuals(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
        let (xt, cont) = {
            let e = self.point(z, false)?;
            (e.xt.clone(), e.cont.clone())
        };
        let c = self.t_constraints(&xt)?;
        let mut i = 0;
        for (j, &(q, s)) in self.kept.iter().enumerate() {
            g[i] = match s {
                None => c[q] - self.c_lo[j],
                Some(s) => c[q] - z[s],
            };
            i += 1;
        }
        for (j, &(e, s)) in self.brows.iter().enumerate() {
            g[i] = xt[self.elim_vars[e]] - s.map_or(self.pin_value[j], |s| z[s]);
            i += 1;
        }
        g[i..].copy_from_slice(&cont);
        Ok(())
    }

    /// Objective gradient (scaled, length `n`) and Jacobian values at `z`.
    fn derivatives(
        &mut self,
        z: &[f64],
        grad: &mut [f64],
        g: &mut [f64],
        vals: &mut [f64],
    ) -> Result<f64, ModelError> {
        let nw = self.nw();
        self.point(z, true)?;
        let e = self.cache.take().expect("just computed");
        let result = (|| {
            let (jd, cj) = e.sens.as_ref().expect("with sensitivities");
            let mut gt = std::mem::take(&mut self.buf_g);
            let f = self
                .d
                .objective_gradient(&e.xt, &self.p, &mut self.ws, &mut gt);
            let f = match f {
                Ok(f) => f,
                Err(err) => {
                    self.buf_g = gt;
                    return Err(err);
                }
            };
            grad.iter_mut().for_each(|v| *v = 0.0);
            for (c, &v) in self.w_vars.iter().enumerate() {
                grad[c] = gt[v];
            }
            for (ei, &v) in self.elim_vars.iter().enumerate() {
                let gv = gt[v];
                if gv != 0.0 {
                    for &c in &self.elim_dep[ei] {
                        grad[c] += gv * jd[ei * nw + c];
                    }
                }
            }
            for v in grad.iter_mut() {
                *v *= self.obj_scale;
            }
            for &(c, _) in &self.penalty_cols {
                grad[c] += self.penalty_weight;
            }
            self.buf_g = gt;
            // Jacobian.
            let mut cbuf = std::mem::take(&mut self.buf_c);
            let mut jbuf = std::mem::take(&mut self.buf_jac);
            let r = self
                .d
                .jacobian_values(&e.xt, &self.p, &mut self.ws, &mut cbuf, &mut jbuf);
            if let Err(err) = r {
                self.buf_c = cbuf;
                self.buf_jac = jbuf;
                return Err(err);
            }
            let mut row = vec![0.0; nw];
            let mut pos = 0;
            for (i, &(q, s)) in self.kept.iter().enumerate() {
                for &c in &self.row_cols[i] {
                    row[c] = 0.0;
                }
                for &(v, idx) in &self.t_jac_rows[q] {
                    let val = jbuf[idx];
                    if let Some(c) = self.col_of[v] {
                        row[c] += val;
                    } else if let Some(ei) = self.elim_of[v] {
                        for &c in &self.elim_dep[ei] {
                            row[c] += val * jd[ei * nw + c];
                        }
                    }
                }
                for &c in &self.row_cols[i] {
                    vals[pos] = row[c];
                    pos += 1;
                }
                g[i] = match s {
                    None => cbuf[q] - self.c_lo[i],
                    Some(s) => {
                        vals[pos] = -1.0;
                        pos += 1;
                        cbuf[q] - z[s]
                    }
                };
            }
            let nk = self.kept.len();
            for (j, &(ei, s)) in self.brows.iter().enumerate() {
                for &c in &self.row_cols[nk + j] {
                    vals[pos] = jd[ei * nw + c];
                    pos += 1;
                }
                let rhs = match s {
                    Some(s) => {
                        vals[pos] = -1.0;
                        pos += 1;
                        z[s]
                    }
                    None => self.pin_value[j],
                };
                g[nk + j] = e.xt[self.elim_vars[ei]] - rhs;
            }
            let m0 = nk + self.brows.len();
            for (j, cols) in self.cont_dep.iter().enumerate() {
                for &c in cols {
                    vals[pos] = cj[j * nw + c];
                    pos += 1;
                }
                g[m0 + j] = e.cont[j];
            }
            debug_assert_eq!(pos, vals.len());
            self.buf_c = cbuf;
            self.buf_jac = jbuf;
            Ok(self.obj_scale * f + self.penalty(z))
        })();
        self.cache = Some(e);
        result
    }

    /// `∇_w L` at `z` with multipliers `lambda` and objective factor `sigma`.
    fn grad_lagrangian(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
    ) -> Result<Vec<f64>, ModelError> {
        let nw = self.nw();
        let mut grad = vec![0.0; self.n()];
        let mut g = vec![0.0; self.m()];
        let mut vals = vec![0.0; self.jac_struct.len()];
        self.derivatives(z, &mut grad, &mut g, &mut vals)?;
        let mut gl: Vec<f64> = grad[..nw].iter().map(|v| sigma * v).collect();
        for (&(r, c), v) in self.jac_struct.iter().zip(&vals) {
            if c < nw {
                gl[c] += lambda[r] * v;
            }
        }
        Ok(gl)
    }

    /// Finite-difference Hessian on the pattern, one gradient per column group. The step is
    /// `√rtol` relative: the integrator's own error (≈ rtol) then perturbs the result by about
    /// `√rtol`, as much as the truncation error.
    fn fd_hessian(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        let nw = self.nw();
        let g0 = self.grad_lagrangian(z, sigma, lambda)?;
        let rel = self.iopts.rtol.sqrt().max(1e-7);
        let mut h = vec![0.0; nw];
        // H[i][c] from the group holding c: (∇L(z + Σ h_c e_c) − ∇L(z))_i / h_c.
        let mut col_est: std::collections::HashMap<(usize, usize), f64> = Default::default();
        let colors = self.colors.clone();
        let mut in_group = vec![false; nw];
        for group in &colors {
            for &c in group {
                in_group[c] = true;
            }
            let mut zp = z.to_vec();
            for &c in group {
                let step = rel * z[c].abs().max(1.0);
                // Stay inside the bounds: step backward at an upper bound.
                h[c] = if z[c] + step > self.hi[c] {
                    -step
                } else {
                    step
                };
                zp[c] += h[c];
            }
            let g1 = self.grad_lagrangian(&zp, sigma, lambda)?;
            for &(i, j) in &self.hess_struct {
                // Entry (i, j) is seen in column j's group (row i) and column i's (row j).
                if in_group[j] {
                    col_est.insert((i, j), (g1[i] - g0[i]) / h[j]);
                }
                if i != j && in_group[i] {
                    col_est.insert((j, i), (g1[j] - g0[j]) / h[i]);
                }
            }
            for &c in group {
                in_group[c] = false;
            }
        }
        for (v, &(i, j)) in vals.iter_mut().zip(&self.hess_struct) {
            let a = col_est.get(&(i, j)).copied().unwrap_or(0.0);
            let b = col_est.get(&(j, i)).copied().unwrap_or(a);
            *v = 0.5 * (a + b);
        }
        // The cache now holds the last perturbed point; the next call recomputes z.
        Ok(())
    }

    /// Each element's sensitivities on its columns at the evaluated point `e`: the rows of
    /// `∂x_e/∂w` of its eliminated variables, then of `∂Φ_j/∂w` of its continuity rows.
    fn element_sens(&self, e: &Eval) -> Vec<Vec<f64>> {
        let nw = self.nw();
        let (jd, cj) = e.sens.as_ref().expect("with sensitivities");
        self.elements
            .iter()
            .map(|el| {
                let mut v = Vec::with_capacity((el.elims.len() + el.conts.len()) * el.cols.len());
                for &ei in &el.elims {
                    v.extend(el.cols.iter().map(|&c| jd[ei * nw + c]));
                }
                for &j in &el.conts {
                    v.extend(el.cols.iter().map(|&c| cj[j * nw + c]));
                }
                v
            })
            .collect()
    }

    /// The structured Hessian at the evaluated point `e` (shooting.md §5.3). With `T`'s variables
    /// `x(w)` and `Φ(x) = σ f(x) + Σ λ_q c_q(x)` over the rows of `T` the NLP keeps (bound rows
    /// add `λ x_e`), `∇²_w L = Jᵀ ∇²Φ J + Σ_e μ_e ∇²x_e + Σ_j λ_j ∇²Φ_j`, `J = ∂x/∂w` and
    /// `μ = ∇_x Φ`. The first term is exact; the other two are the elements' partitioned BFGS.
    fn structured_hessian(
        &mut self,
        e: &Eval,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        let nw = self.nw();
        let nt = e.xt.len();
        let ncon = self.buf_c.len();
        let (jd, _) = e.sens.as_ref().expect("with sensitivities");
        let mut gt = vec![0.0; nt];
        self.d
            .objective_gradient(&e.xt, &self.p, &mut self.ws, &mut gt)?;
        let mut cbuf = vec![0.0; ncon];
        let mut jbuf = vec![0.0; self.buf_jac.len()];
        self.d
            .jacobian_values(&e.xt, &self.p, &mut self.ws, &mut cbuf, &mut jbuf)?;
        let so = sigma * self.obj_scale;
        let mut mu: Vec<f64> = gt.iter().map(|g| so * g).collect();
        let mut lam_t = vec![0.0; ncon];
        for (i, &(q, _)) in self.kept.iter().enumerate() {
            lam_t[q] = lambda[i];
            for &(v, idx) in &self.t_jac_rows[q] {
                mu[v] += lambda[i] * jbuf[idx];
            }
        }
        let nk = self.kept.len();
        for (j, &(ei, _)) in self.brows.iter().enumerate() {
            mu[self.elim_vars[ei]] += lambda[nk + j];
        }
        let m0 = nk + self.brows.len();
        vals.iter_mut().for_each(|v| *v = 0.0);
        // Model curvature Jᵀ ∇²Φ J over the lower-triangle pattern of ∇²Φ.
        let hp = self.d.hessian_pattern();
        let mut hv = vec![0.0; hp.col_idx.len()];
        self.d
            .hessian_values(&e.xt, &self.p, so, &lam_t, &mut self.ws, &mut hv)?;
        let sens_of = |v: usize| -> Vec<(usize, f64)> {
            if let Some(c) = self.col_of[v] {
                vec![(c, 1.0)]
            } else if let Some(ei) = self.elim_of[v] {
                self.elim_dep[ei]
                    .iter()
                    .map(|&c| (c, jd[ei * nw + c]))
                    .collect()
            } else {
                Vec::new()
            }
        };
        let pos = |a: usize, b: usize| self.hess_pos[&(a.max(b), a.min(b))];
        for r in 0..hp.nrows {
            let jr = sens_of(r);
            if jr.is_empty() {
                continue;
            }
            for q in hp.row_ptr[r]..hp.row_ptr[r + 1] {
                let h = hv[q];
                let c = hp.col_idx[q] as usize;
                if h == 0.0 {
                    continue;
                }
                if c == r {
                    for &(a, ja) in &jr {
                        for &(b, jb) in &jr {
                            if a >= b {
                                vals[pos(a, b)] += h * ja * jb;
                            }
                        }
                    }
                } else {
                    // h (J_r J_cᵀ + J_c J_rᵀ): a diagonal entry gets both halves.
                    for &(a, ja) in &jr {
                        for &(b, jb) in &sens_of(c) {
                            let f = if a == b { 2.0 } else { 1.0 };
                            vals[pos(a, b)] += f * h * ja * jb;
                        }
                    }
                }
            }
        }
        // Integration curvature: partitioned BFGS, element gradients with the current μ, λ
        // at the old and new sensitivities.
        let cur = self.element_sens(e);
        if self.hess_mode == HessianMode::StructuredFd {
            return self.element_fd(z, &mu, lambda, m0, &cur, vals);
        }
        let ne = self.elements.len();
        if sigma != self.pbfgs.sigma || self.pbfgs.b.len() != ne {
            self.pbfgs.sigma = sigma;
            self.pbfgs.b = self
                .elements
                .iter()
                .map(|el| {
                    let n = el.cols.len();
                    let mut b = vec![0.0; n * n];
                    for i in 0..n {
                        b[i * n + i] = 1.0;
                    }
                    b
                })
                .collect();
            self.pbfgs.initialized = vec![false; ne];
            self.pbfgs.prev = Some((z[..nw].to_vec(), cur));
        } else if let Some((zp, old)) = self.pbfgs.prev.take() {
            for (k, el) in self.elements.iter().enumerate() {
                if el.elims.is_empty() && el.conts.is_empty() {
                    continue;
                }
                let n = el.cols.len();
                let s: Vec<f64> = el.cols.iter().map(|&c| z[c] - zp[c]).collect();
                let snorm = s.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                let wnorm = el.cols.iter().fold(1.0f64, |a, &c| a.max(z[c].abs()));
                if snorm <= 1e-14 * wnorm {
                    continue;
                }
                let grad = |sv: &[f64]| -> Vec<f64> {
                    let mut g = vec![0.0; n];
                    let weights = el
                        .elims
                        .iter()
                        .map(|&ei| mu[self.elim_vars[ei]])
                        .chain(el.conts.iter().map(|&j| lambda[m0 + j]));
                    for (row, wt) in sv.chunks(n.max(1)).zip(weights) {
                        if wt != 0.0 {
                            for (gi, ri) in g.iter_mut().zip(row) {
                                *gi += wt * ri;
                            }
                        }
                    }
                    g
                };
                let (g1, g0) = (grad(&cur[k]), grad(&old[k]));
                let y: Vec<f64> = g1.iter().zip(&g0).map(|(a, b)| a - b).collect();
                let yy: f64 = y.iter().map(|v| v * v).sum();
                let ss: f64 = s.iter().map(|v| v * v).sum();
                let b = &mut self.pbfgs.b[k];
                if !self.pbfgs.initialized[k] && yy <= 1e-24 * ss {
                    // No curvature seen yet (linear dynamics along s): contribute none until
                    // a step shows some.
                    b.iter_mut().for_each(|v| *v = 0.0);
                    continue;
                }
                damped_bfgs(b, n, &s, &y, &mut self.pbfgs.initialized[k]);
            }
            self.pbfgs.prev = Some((z[..nw].to_vec(), cur));
        }
        for (el, b) in self.elements.iter().zip(&self.pbfgs.b) {
            if el.elims.is_empty() && el.conts.is_empty() {
                continue;
            }
            let n = el.cols.len();
            for a in 0..n {
                for c in 0..=a {
                    vals[pos(el.cols[a], el.cols[c])] += 0.5 * (b[a * n + c] + b[c * n + a]);
                }
            }
        }
        Ok(())
    }

    /// Integration curvature by forward differences of the element gradients (shooting.md
    /// §5.4), `μ` and `λ` frozen; one integration with sensitivities per column group, the
    /// step `√rtol` relative and backward at an upper bound, or when the forward point cannot
    /// be integrated. Added to `vals` symmetrized.
    fn element_fd(
        &mut self,
        z: &[f64],
        mu: &[f64],
        lambda: &[f64],
        m0: usize,
        cur: &[Vec<f64>],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        let nw = self.nw();
        let weights: Vec<Vec<f64>> = self
            .elements
            .iter()
            .map(|el| {
                el.elims
                    .iter()
                    .map(|&ei| mu[self.elim_vars[ei]])
                    .chain(el.conts.iter().map(|&j| lambda[m0 + j]))
                    .collect()
            })
            .collect();
        let grad = |sv: &[f64], w: &[f64], n: usize| -> Vec<f64> {
            let mut g = vec![0.0; n];
            for (row, &wt) in sv.chunks(n.max(1)).zip(w) {
                if wt != 0.0 {
                    for (gi, ri) in g.iter_mut().zip(row) {
                        *gi += wt * ri;
                    }
                }
            }
            g
        };
        let g0: Vec<Vec<f64>> = self
            .elements
            .iter()
            .enumerate()
            .map(|(k, el)| grad(&cur[k], &weights[k], el.cols.len()))
            .collect();
        let mut hk: Vec<Vec<f64>> = self
            .elements
            .iter()
            .map(|el| vec![0.0; el.cols.len() * el.cols.len()])
            .collect();
        let rel = self.iopts.rtol.sqrt().max(1e-7);
        let colors = std::mem::take(&mut self.elem_colors);
        let mut h = vec![0.0; nw];
        let mut in_group = vec![false; nw];
        let mut out = Ok(());
        for group in &colors {
            let mut try_step = |sign: f64, this: &mut Self| {
                let mut zp = z[..nw].to_vec();
                for &c in group {
                    let step = rel * z[c].abs().max(1.0);
                    h[c] = if sign > 0.0 && z[c] + step > this.hi[c] {
                        -step
                    } else {
                        sign * step
                    };
                    zp[c] += h[c];
                }
                this.integrate(&zp, true)
            };
            let ep = match try_step(1.0, self) {
                Ok(e) => e,
                Err(_) => match try_step(-1.0, self) {
                    Ok(e) => e,
                    Err(err) => {
                        out = Err(err);
                        break;
                    }
                },
            };
            let sp = self.element_sens(&ep);
            for &c in group {
                in_group[c] = true;
            }
            for (k, el) in self.elements.iter().enumerate() {
                let n = el.cols.len();
                if el.elims.is_empty() && el.conts.is_empty() {
                    continue;
                }
                for (a, &c) in el.cols.iter().enumerate() {
                    if in_group[c] {
                        let g1 = grad(&sp[k], &weights[k], n);
                        for i in 0..n {
                            hk[k][i * n + a] = (g1[i] - g0[k][i]) / h[c];
                        }
                    }
                }
            }
            for &c in group {
                in_group[c] = false;
            }
        }
        self.elem_colors = colors;
        out?;
        for (el, b) in self.elements.iter().zip(&hk) {
            if el.elims.is_empty() && el.conts.is_empty() {
                continue;
            }
            let n = el.cols.len();
            for a in 0..n {
                for c in 0..=a {
                    let p =
                        self.hess_pos[&(el.cols[a].max(el.cols[c]), el.cols[a].min(el.cols[c]))];
                    vals[p] += 0.5 * (b[a * n + c] + b[c * n + a]);
                }
            }
        }
        Ok(())
    }

    fn bfgs_update(&mut self, z: &[f64], sigma: f64, lambda: &[f64]) -> Result<(), ModelError> {
        let nb = self.nb;
        let nl = self.nl_cols.clone();
        let mut grad = vec![0.0; self.n()];
        let mut g = vec![0.0; self.m()];
        let mut vals = vec![0.0; self.jac_struct.len()];
        self.derivatives(z, &mut grad, &mut g, &mut vals)?;
        let w: Vec<f64> = nl.iter().map(|&c| z[c]).collect();
        // ∇L on the BFGS columns at this point with the current multipliers, and at the
        // previous one.
        let mut pos = vec![usize::MAX; self.nw()];
        for (a, &c) in nl.iter().enumerate() {
            pos[c] = a;
        }
        let grad_l = |grad: &[f64], vals: &[f64], js: &[(usize, usize)]| -> Vec<f64> {
            let mut gl: Vec<f64> = nl.iter().map(|&c| sigma * grad[c]).collect();
            for (&(r, c), v) in js.iter().zip(vals) {
                if c < pos.len() && pos[c] != usize::MAX {
                    gl[pos[c]] += lambda[r] * v;
                }
            }
            gl
        };
        if sigma != self.bfgs.sigma || self.bfgs.b.len() != nb * nb {
            self.bfgs.sigma = sigma;
            self.bfgs.b = vec![0.0; nb * nb];
            for i in 0..nb {
                self.bfgs.b[i * nb + i] = 1.0;
            }
            self.bfgs.initialized = false;
            self.bfgs.prev = Some((w, grad, vals));
            return Ok(());
        }
        if let Some((wp, gp, vp)) = self.bfgs.prev.take() {
            let s: Vec<f64> = w.iter().zip(&wp).map(|(a, b)| a - b).collect();
            let snorm = s.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let wnorm = w.iter().fold(1.0f64, |a, v| a.max(v.abs()));
            if snorm > 1e-14 * wnorm {
                let g1 = grad_l(&grad, &vals, &self.jac_struct);
                let g0 = grad_l(&gp, &vp, &self.jac_struct);
                let y: Vec<f64> = g1.iter().zip(&g0).map(|(a, b)| a - b).collect();
                // One implementation of the damped update for the dense and the partitioned
                // BFGS (review S-14).
                damped_bfgs(&mut self.bfgs.b, nb, &s, &y, &mut self.bfgs.initialized);
            }
        }
        self.bfgs.prev = Some((w, grad, vals));
        Ok(())
    }

    /// The multipliers of `T` at the solution `z` of the shooting NLP with multipliers `lam`
    /// (rows of the NLP) and bound multipliers `zl`, `zu` (columns), all unscaled
    /// (shooting-pins.md §5):
    ///
    /// 1. kept rows take the NLP's multiplier;
    /// 2. `w` columns take its bound multipliers, an eliminated variable with a bound row those
    ///    of the slack;
    /// 3. the rows replaced by integration (`dae_rows`) get `μ` from `T`'s stationarity on the
    ///    columns the integration determines, by backward block substitution (the discrete
    ///    adjoint sweep): interval `k` solves `J_{D_k,V_k}ᵀ μ_k = −(G_{V_k} + J_{D_{k+1},V_k}ᵀ
    ///    μ_{k+1})`, `G` the gradient of the objective, the kept rows and the bound and pin rows.
    ///    In multiple shooting the end state of interval `k` is the integrated value `ξ_k`,
    ///    joined to the column `s_k` by the continuity row, so its equation reads
    ///    `(J_{D_k,x_k}ᵀ μ_k) = λ^c_k` and the intervals decouple;
    /// 4. a fixed variable of `T` (a pinned copy, a fixed decision, `x_0`) reports
    ///    `ζ = ∂L_T/∂x`, split by sign into `z_lower`/`z_upper`;
    /// 5. what is left of `T`'s stationarity on its free variables is the dual infeasibility:
    ///    zero (to the NLP's tolerance) when the integrator is GEKKO's collocation step, so that
    ///    the NLP is `T` with the DAE solved, O(h) for Radau and RK45.
    ///
    /// Also returns the costates of the problem actually solved: `λ^c_k` of the continuity rows
    /// `s_k − Φ_k = 0` (multiple shooting) or the same quantity from the discrete adjoint
    /// `λ^c_k = −a_k`, `a_k = G_{x_k} + Φ'_{k+1}ᵀ a_{k+1} + W'_{k+1}ᵀ G_{W_{k+1}}` (single
    /// shooting), at `t_0 … t_N` (`t_0` by the adjoint in both).
    fn recover(
        &mut self,
        z: &[f64],
        lam: &[f64],
        zl: &[f64],
        zu: &[f64],
    ) -> Result<Multipliers, String> {
        let lay = self.lay;
        let r = &self.dae.residual;
        let (nd, na) = (self.nd, self.na);
        let nw = self.nw();
        let n_grid = lay.time.len();
        let nint = n_grid - 1;
        let err = |e: ModelError| e.to_string();
        let e = self.integrate_with(&z[..nw], true, true).map_err(err)?;
        let xt = e.xt;
        let model = self.d.compiled().model();
        let (nt, ncon) = (model.variables.len(), model.constraints.len());
        let mut gt = vec![0.0; nt];
        self.d
            .objective_gradient(&xt, &self.p, &mut self.ws, &mut gt)
            .map_err(err)?;
        // The penalty is part of the objective solved, in unscaled units.
        for &(_, v) in &self.penalty_cols {
            gt[v] += self.penalty_weight / self.obj_scale;
        }
        let mut cbuf = vec![0.0; ncon];
        let mut jv = vec![0.0; self.buf_jac.len()];
        self.d
            .jacobian_values(&xt, &self.p, &mut self.ws, &mut cbuf, &mut jv)
            .map_err(err)?;
        let jrow = &self.t_jac_rows;
        // 1. Kept rows; S = ∇f + Σ_T λ J (T's stationarity) and G = S without the D rows but with
        //    the bound and pin rows.
        let mut lambda_t = vec![0.0; ncon];
        let mut s_t = gt.clone();
        for (i, &(q, _)) in self.kept.iter().enumerate() {
            lambda_t[q] = lam[i];
            for &(v, idx) in &jrow[q] {
                s_t[v] += lam[i] * jv[idx];
            }
        }
        let mut g = s_t.clone();
        let nk = self.kept.len();
        for (j, &(ei, _)) in self.brows.iter().enumerate() {
            g[self.elim_vars[ei]] += lam[nk + j];
        }
        let m0 = nk + self.brows.len();
        // 3. Blocks: V_k (copies and derivatives at t_k) and the D rows of interval k.
        let mut interval_of = vec![0usize; nt];
        let mut v_cols: Vec<Vec<usize>> = vec![Vec::new(); nint];
        for k in 1..n_grid {
            for i in 0..r.n_vars {
                interval_of[lay.var_grid[i][k]] = k;
                v_cols[k - 1].push(lay.var_grid[i][k]);
            }
            for &i in &r.differential {
                interval_of[lay.deriv_grid[i][k - 1]] = k;
                v_cols[k - 1].push(lay.deriv_grid[i][k - 1]);
            }
        }
        let mut d_rows: Vec<Vec<usize>> = vec![Vec::new(); nint];
        for &q in &lay.dae_rows {
            let k = jrow[q]
                .iter()
                .map(|&(v, _)| interval_of[v])
                .max()
                .unwrap_or(0);
            if k == 0 {
                return Err(format!(
                    "row {} replaced by integration touches no value after t_0",
                    model.constraints.as_slice()[q].origin.label
                ));
            }
            d_rows[k - 1].push(q);
        }
        let diff_slot: Vec<Option<usize>> = {
            let mut f = vec![None; nt];
            for k in 1..n_grid {
                for (a, &i) in r.differential.iter().enumerate() {
                    f[lay.var_grid[i][k]] = Some(a);
                }
            }
            f
        };
        let mut jdmu = vec![0.0; nt];
        for k in (1..n_grid).rev() {
            let (cols, rows) = (&v_cols[k - 1], &d_rows[k - 1]);
            if cols.len() != rows.len() {
                return Err(format!(
                    "interval {k}: {} rows replaced by integration for {} values",
                    rows.len(),
                    cols.len()
                ));
            }
            let nb = cols.len();
            let mut pos = vec![usize::MAX; nt];
            for (a, &c) in cols.iter().enumerate() {
                pos[c] = a;
            }
            // M = J_{D_k,V_k}ᵀ: M[a][b] = ∂(row b)/∂(column a).
            let mut mat = gekko_rs_linalg::DenseMatrix::zeros(nb);
            for (b, &q) in rows.iter().enumerate() {
                for &(v, idx) in &jrow[q] {
                    if pos[v] != usize::MAX {
                        mat.add(pos[v], b, jv[idx]);
                    }
                }
            }
            let mut rhs: Vec<f64> = cols
                .iter()
                .map(|&c| match diff_slot[c] {
                    Some(a) if self.multiple => lam[m0 + (k - 1) * nd + a],
                    _ => -(g[c] + jdmu[c]),
                })
                .collect();
            let lu = gekko_rs_linalg::DenseLu::factor(&mat).map_err(|e| {
                format!("interval {k}: the Jacobian of the rows replaced by integration is singular ({e:?})")
            })?;
            lu.solve(&mut rhs).map_err(|e| format!("{e:?}"))?;
            for (b, &q) in rows.iter().enumerate() {
                lambda_t[q] = rhs[b];
                for &(v, idx) in &jrow[q] {
                    jdmu[v] += rhs[b] * jv[idx];
                    s_t[v] += rhs[b] * jv[idx];
                }
            }
        }
        // 2., 4., 5. Bound multipliers, ζ of fixed variables and the dual residual.
        let vars = model.variables.as_slice();
        let mut z_lower = vec![0.0; nt];
        let mut z_upper = vec![0.0; nt];
        let mut slack_of = vec![None; nt];
        for &(ei, s) in &self.brows {
            if let Some(s) = s {
                slack_of[self.elim_vars[ei]] = Some(s);
            }
        }
        let mut dual = 0.0f64;
        for v in 0..nt {
            let src = self.col_of[v].or(slack_of[v]);
            if let Some(c) = src {
                z_lower[v] = zl[c];
                z_upper[v] = zu[c];
            } else if vars[v].lower == vars[v].upper {
                z_lower[v] = s_t[v].max(0.0);
                z_upper[v] = (-s_t[v]).max(0.0);
                continue;
            }
            dual = dual.max((s_t[v] - z_lower[v] + z_upper[v]).abs());
        }
        // Costates: a_k = G_{x_k} + Φ'_{k+1}ᵀ a_{k+1} + W'_{k+1}ᵀ G_{W_{k+1}}, λ^c_k = −a_k.
        let ntheta = nd + 2 * r.n_params;
        let mut costates = vec![vec![0.0; nd]; n_grid];
        let mut a_next = vec![0.0; nd];
        for k in (0..n_grid).rev() {
            let mut a: Vec<f64> = r
                .differential
                .iter()
                .map(|&i| g[lay.var_grid[i][k]])
                .collect();
            if k + 1 < n_grid {
                let (dx, dw) = &e.blocks[k];
                // G at W_{k+1} = [ẋ_{k+1}, z_{k+1}].
                let gw: Vec<f64> = r
                    .differential
                    .iter()
                    .map(|&i| g[lay.deriv_grid[i][k]])
                    .chain(r.algebraic.iter().map(|&i| g[lay.var_grid[i][k + 1]]))
                    .collect();
                for b in 0..nd {
                    for l in 0..nd {
                        a[b] += dx[l * ntheta + b] * a_next[l];
                    }
                    for l in 0..nd + na {
                        a[b] += dw[l * ntheta + b] * gw[l];
                    }
                }
            }
            if self.multiple && k >= 1 {
                // The continuity multipliers are the costates of the problem solved; the
                // recursion continues from them.
                for b in 0..nd {
                    a[b] = -lam[m0 + (k - 1) * nd + b];
                }
            }
            costates[k] = a.iter().map(|v| -v).collect();
            a_next = a;
        }
        Ok(Multipliers {
            lambda: lambda_t,
            z_lower,
            z_upper,
            dual_infeasibility: dual,
            costates,
        })
    }

    /// Residuals and the dense Jacobian (`m × n`, row-major) at `z` (the square IMODE 7 system).
    pub(crate) fn residual_jacobian(
        &mut self,
        z: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), ModelError> {
        let (n, m) = (self.n(), self.m());
        let mut grad = vec![0.0; n];
        let mut g = vec![0.0; m];
        let mut vals = vec![0.0; self.jac_struct.len()];
        self.derivatives(z, &mut grad, &mut g, &mut vals)?;
        let mut jac = vec![0.0; m * n];
        for (&(r, c), v) in self.jac_struct.iter().zip(&vals) {
            jac[r * n + c] += v;
        }
        Ok((g, jac))
    }

    /// Residuals at `z`.
    pub(crate) fn residual(&mut self, z: &[f64]) -> Result<Vec<f64>, ModelError> {
        let mut g = vec![0.0; self.m()];
        self.residuals(z, &mut g)?;
        Ok(g)
    }

    /// Integrator work so far and the grid of the layout.
    pub(crate) fn start_time(&self) -> f64 {
        self.lay.time[0]
    }

    /// Gradient-based objective scaling at `z` (W&B §3.8, as the model solves).
    pub fn scale_objective(&mut self, z: &[f64]) {
        let mut grad = vec![0.0; self.n()];
        let mut g = vec![0.0; self.m()];
        let mut vals = vec![0.0; self.jac_struct.len()];
        self.obj_scale = 1.0;
        if self.derivatives(z, &mut grad, &mut g, &mut vals).is_ok() {
            let gmax = grad.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            if gmax.is_finite() && gmax > 100.0 {
                self.obj_scale = 100.0 / gmax;
            }
        }
    }
}

impl Nlp for ShootingOcp<'_> {
    fn n(&self) -> usize {
        self.lo.len()
    }
    fn m(&self) -> usize {
        self.row_cols.len() + self.n_cont()
    }
    fn lower(&self) -> &[f64] {
        &self.lo
    }
    fn upper(&self) -> &[f64] {
        &self.hi
    }
    fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError> {
        let xt = self.point(z, false)?.xt.clone();
        let f = self.d.objective_value(&xt, &self.p, &mut self.ws)?;
        Ok(self.obj_scale * f + self.penalty(z))
    }
    fn gradient(&mut self, z: &[f64], grad: &mut [f64]) -> Result<f64, ModelError> {
        let mut g = vec![0.0; self.m()];
        let mut vals = vec![0.0; self.jac_struct.len()];
        self.derivatives(z, grad, &mut g, &mut vals)
    }
    fn constraints(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
        self.residuals(z, g)
    }
    fn jacobian_structure(&self) -> &[(usize, usize)] {
        &self.jac_struct
    }
    fn jacobian(&mut self, z: &[f64], g: &mut [f64], vals: &mut [f64]) -> Result<(), ModelError> {
        let mut grad = vec![0.0; self.n()];
        self.derivatives(z, &mut grad, g, vals).map(|_| ())
    }
    fn hessian_structure(&self) -> &[(usize, usize)] {
        &self.hess_struct
    }
    fn hessian(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        let (t0, i0) = (Instant::now(), self.stats.integrate_secs);
        let out = self.hessian_values(z, sigma, lambda, vals);
        // Integrations the update triggers are counted there, not here.
        self.stats.hessian_secs += t0.elapsed().as_secs_f64() - (self.stats.integrate_secs - i0);
        out
    }
    fn objective_scale(&self) -> f64 {
        self.obj_scale
    }
}

impl ShootingOcp<'_> {
    fn hessian_values(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        match self.hess_mode {
            HessianMode::FiniteDifference => self.fd_hessian(z, sigma, lambda, vals),
            HessianMode::Structured | HessianMode::StructuredFd | HessianMode::Adaptive => {
                self.point(z, true)?;
                let e = self.cache.take().expect("just computed");
                let out = self.structured_hessian(&e, z, sigma, lambda, vals);
                self.cache = Some(e);
                out
            }
            HessianMode::Bfgs => {
                self.bfgs_update(z, sigma, lambda)?;
                let nb = self.nb;
                let mut pos = vec![usize::MAX; self.nw()];
                for (a, &c) in self.nl_cols.iter().enumerate() {
                    pos[c] = a;
                }
                for (v, &(i, j)) in vals.iter_mut().zip(&self.hess_struct) {
                    let (a, b) = (pos[i], pos[j]);
                    *v = 0.5 * (self.bfgs.b[a * nb + b] + self.bfgs.b[b * nb + a]);
                }
                Ok(())
            }
        }
    }
}

/// Outcome of [`solve_shooting`].
#[derive(Clone, Debug)]
pub struct ShootingSolve {
    /// The report in terms of `T` (variables, objective, rows and their multipliers).
    pub report: SolveReport,
    /// Integrator work.
    pub stats: ShootingStats,
    /// Costates of the problem solved, `costates[k][a]` for the `a`-th differential variable
    /// at `t_k` ([`ShootingOcp::recover`]); empty when the multipliers could not be recovered.
    pub costates: Vec<Vec<f64>>,
}

/// Solve `T = d` (parameters `p`, start `x0`) by shooting. The report is in terms of `T`: its
/// variables at the solution (integrated values for the eliminated ones), objective, rows and
/// multipliers (recovered per row of `T`, shooting-pins.md §5; NaN with a note in the message
/// when that fails).
#[allow(clippy::too_many_arguments)]
pub fn solve_shooting(
    d: &DiffModel,
    p: &[f64],
    x0: &[f64],
    dae: &Dae,
    lay: &OcpLayout,
    iopts: IntegratorOptions,
    shooting: Shooting,
    hess_mode: HessianMode,
    opts: &SolveOptions,
) -> Result<ShootingSolve, ModelError> {
    // The complementarity penalty loop (elastic slots, docs/numerical/complementarity.md)
    // runs around each solve; integrator work adds up over its rounds.
    let once = |h| {
        let mut acc = ShootingStats::default();
        let mut out = crate::filter::penalty_rounds(
            d,
            Some(x0),
            p,
            opts,
            |s: &mut ShootingSolve| &mut s.report,
            |x, _warm, o, rho| {
                let s = solve_once(d, p, x.unwrap_or(x0), dae, lay, iopts, shooting, h, o, rho)?;
                acc.steps += s.stats.steps;
                acc.rejected += s.stats.rejected;
                acc.integrations += s.stats.integrations;
                acc.integrate_secs += s.stats.integrate_secs;
                acc.hessian_secs += s.stats.hessian_secs;
                acc.total_secs += s.stats.total_secs;
                Ok(s)
            },
        )?;
        out.stats.steps = acc.steps;
        out.stats.rejected = acc.rejected;
        out.stats.integrations = acc.integrations;
        out.stats.integrate_secs = acc.integrate_secs;
        out.stats.hessian_secs = acc.hessian_secs;
        out.stats.total_secs = acc.total_secs;
        Ok::<ShootingSolve, ModelError>(out)
    };
    if hess_mode != HessianMode::Adaptive || shooting != Shooting::Multiple || lay.time.len() <= 2 {
        return once(hess_mode);
    }
    // shooting.md §5.6: the partitioned BFGS first; if it does not converge (any status but
    // success, or an error such as a start that cannot be integrated), the differenced
    // Hessian from the guesses, from scratch.
    let started = Instant::now();
    let first = once(HessianMode::Structured);
    let why = match &first {
        Ok(s) if s.report.status.is_success() => return first,
        Ok(s) => s.report.message.clone(),
        Err(e) => e.to_string(),
    };
    let first_secs = started.elapsed().as_secs_f64();
    let first_iterations = first.as_ref().map(|s| s.report.iterations).unwrap_or(0);
    let mut second = once(HessianMode::StructuredFd)?;
    second.stats.switched = true;
    second.stats.first_iterations = first_iterations;
    second.stats.first_secs = first_secs;
    second.stats.total_secs += first_secs;
    second.report.solve_time += first_secs;
    second.report.message = format!(
        "{}; after the BFGS solve ({why}) was retried with differenced integration curvature",
        second.report.message
    );
    Ok(second)
}

#[allow(clippy::too_many_arguments)]
fn solve_once(
    d: &DiffModel,
    p: &[f64],
    x0: &[f64],
    dae: &Dae,
    lay: &OcpLayout,
    iopts: IntegratorOptions,
    shooting: Shooting,
    hess_mode: HessianMode,
    opts: &SolveOptions,
    penalty_weight: f64,
) -> Result<ShootingSolve, ModelError> {
    let started = Instant::now();
    let mut nlp = ShootingOcp::new(d, p, x0, dae, lay, iopts, shooting, hess_mode)?;
    let z0 = nlp.initial()?;
    nlp.scale_objective(&z0);
    nlp.set_penalty_weight(penalty_weight);
    // ShootingOcp supplies its own partitioned/dense BFGS or FD Hessian over adaptive ODE
    // integrations, where extra higher-order trial evaluations are costly and BFGS Hessian error
    // dominates third-order curvature; keep Newton steps here.
    let mut shoot_opts = opts.clone();
    shoot_opts.step_method = crate::halley::StepMethod::Newton;
    let rep: NlpReport = solve_nlp(&mut nlp, &z0, &shoot_opts)?;
    nlp.stats.total_secs = started.elapsed().as_secs_f64();
    nlp.stats.n_cols = nlp.n();
    nlp.stats.n_nonlinear = nlp.nb;
    nlp.stats.hess_nnz = nlp.hess_struct.len();
    nlp.stats.jac_nnz = nlp.jac_struct.len();
    let x = nlp.t_point(&rep.z)?;
    let comp = d.compiled();
    let ncon = comp.model().constraints.len();
    let nvar = x.len();
    let objective = comp.evaluate_objective(&x, p)?;
    let constraints = comp.evaluate_constraints(&x, p)?;
    let iter = rep.iterations;
    let rec = nlp.recover(&rep.z, &rep.lambda, &rep.z_lower, &rep.z_upper);
    let mut message = match &rep.status {
        SolveStatus::Converged => format!(
            "converged in {iter} iterations ({} restoration phases)",
            rep.restorations
        ),
        SolveStatus::MaxIterations => format!("maximum iterations ({iter}) reached"),
        s => format!(
            "{s:?} at iteration {iter} (primal infeasibility {:.3e})",
            rep.primal_infeasibility
        ),
    };
    let mult = match rec {
        Ok(m) => m,
        Err(e) => {
            message.push_str(&format!("; multipliers not recovered: {e}"));
            Multipliers {
                lambda: vec![f64::NAN; ncon],
                z_lower: vec![f64::NAN; nvar],
                z_upper: vec![f64::NAN; nvar],
                dual_infeasibility: f64::NAN,
                costates: Vec::new(),
            }
        }
    };
    let intermediates = comp
        .evaluate_intermediates_lenient(&x, p)
        .map(|(v, _)| v)
        .unwrap_or_default();
    let report = SolveReport {
        status: rep.status,
        x,
        objective,
        constraints,
        intermediates,
        lambda: mult.lambda,
        z_lower: mult.z_lower,
        z_upper: mult.z_upper,
        iterations: iter,
        primal_infeasibility: rep.primal_infeasibility,
        dual_infeasibility: mult.dual_infeasibility,
        complementarity: f64::NAN,
        scaled_error: rep.primal_infeasibility,
        mu: f64::NAN,
        solve_time: started.elapsed().as_secs_f64(),
        log: rep.log,
        halley_stats: rep.halley_stats,
        active_set_stats: crate::active_set::ActiveSetStats::default(),
        message,
        domain_guards: 0,
        eliminated_intermediates: 0,
        released_equations: Vec::new(),
    };
    Ok(ShootingSolve {
        report,
        stats: nlp.stats,
        costates: mult.costates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrate::Method;
    use gekko_rs_autodiff::DiffModel;
    use gekko_rs_core::builder::origin;
    use gekko_rs_core::compile::CompiledModel;
    use gekko_rs_core::model::{Model, Sense, Values};
    use gekko_rs_core::transcribe::transcribe;
    use gekko_rs_core::ModelBuilder;

    fn spec(kind: DecisionKind) -> DecisionSpec {
        DecisionSpec {
            kind,
            step: 1,
            move_cost: 0.0,
            move_cost_slope: 0.0,
            move_norm: 2,
            max_up: f64::INFINITY,
            max_down: f64::INFINITY,
            cost: 0.0,
            linear: false,
            control_horizon: None,
            target: None,
            target_weight: 0.0,
        }
    }

    /// Solve with the default Hessian (structured in multiple shooting, dense BFGS in single).
    fn solve_t(src: &Model, time: &[f64], method: Method, shooting: Shooting) -> Vec<f64> {
        solve_h(src, time, method, shooting, HessianMode::Structured)
    }

    fn solve_h(
        src: &Model,
        time: &[f64],
        method: Method,
        shooting: Shooting,
        hess: HessianMode,
    ) -> Vec<f64> {
        let t = transcribe(src, time, 2).unwrap();
        let dae = Dae::new(src).unwrap();
        let lay = OcpLayout::new(src, &t, time, &dae.residual);
        let x0 = t.model.initial_point().unwrap();
        let p = t.model.parameter_point().unwrap();
        let d = DiffModel::new(CompiledModel::new(t.model).unwrap());
        let iopts = IntegratorOptions {
            method,
            ..IntegratorOptions::default()
        };
        let r = solve_shooting(
            &d,
            &p,
            &x0,
            &dae,
            &lay,
            iopts,
            shooting,
            hess,
            &SolveOptions::default(),
        )
        .unwrap()
        .report;
        assert!(r.status.is_success(), "{:?}", r.status);
        r.x
    }

    #[test]
    fn estimation_recovers_the_rate_of_exact_data() {
        // x' = −k x, x(0) = 1, data exp(−1.3 t); minimize Σ (x − data)² over k.
        let time: Vec<f64> = (0..=10).map(|i| 0.2 * i as f64).collect();
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let k = b.parameter("k", 0.5, Some(0.1), Some(5.0));
        b.set_parameter_role(k, ParameterRole::Decision(spec(DecisionKind::Constant)));
        let data = b.parameter("data", 0.0, None, None);
        b.set_parameter_values(
            data,
            Values::Trajectory(time.iter().map(|t| (-1.3 * t).exp()).collect()),
        );
        let (dx, ex, ek, ed) = (b.deriv(x), b.var(x), b.param(k), b.param(data));
        let kx = b.mul(ek, ex);
        let rhs = b.neg(kx);
        b.equal(dx, rhs, origin("x", None));
        let e = b.sub(ex, ed);
        let e2 = b.mul(e, e);
        b.objective(e2, Sense::Minimize, origin("fit", None));
        let src = b.finish();
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let t = transcribe(&src, &time, 2).unwrap();
            let kv = t.decisions[0].as_ref().unwrap()[0].index();
            let xs: Vec<usize> = t.variables[0].iter().map(|v| v.index()).collect();
            let sol = solve_t(&src, &time, Method::Radau, shooting);
            assert!((sol[kv] - 1.3).abs() < 1e-6, "{shooting:?} k = {}", sol[kv]);
            for (j, tk) in time.iter().enumerate() {
                assert!((sol[xs[j]] - (-1.3 * tk).exp()).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn collocation_steps_give_the_simultaneous_solution() {
        // x' = −x + u, u ∈ [−2, 2] per step; minimize Σ (x − 1)² + 0.1 Σ u². With GEKKO's
        // collocation as the integrator, shooting solves the same NLP as the simultaneous solve.
        let time: Vec<f64> = (0..=8).map(|i| 0.25 * i as f64).collect();
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let u = b.parameter("u", 0.0, Some(-2.0), Some(2.0));
        b.set_parameter_role(u, ParameterRole::Decision(spec(DecisionKind::Piecewise)));
        let (dx, ex, eu) = (b.deriv(x), b.var(x), b.param(u));
        let nx = b.neg(ex);
        let rhs = b.add(nx, eu);
        b.equal(dx, rhs, origin("x", None));
        let one = b.num(1.0);
        let e = b.sub(ex, one);
        let e2 = b.mul(e, e);
        let w = b.num(0.1);
        let u2 = b.mul(eu, eu);
        let wu = b.mul(w, u2);
        let o = b.add(e2, wu);
        b.objective(o, Sense::Minimize, origin("track", None));
        let src = b.finish();
        let t = transcribe(&src, &time, 2).unwrap();
        let x0 = t.model.initial_point().unwrap();
        let p = t.model.parameter_point().unwrap();
        let d = DiffModel::new(CompiledModel::new(t.model.clone()).unwrap());
        let reference = crate::filter::solve(&d, Some(&x0), &p, &SolveOptions::default()).unwrap();
        assert!(reference.status.is_success());
        for shooting in [Shooting::Single, Shooting::Multiple] {
            for hess in [
                HessianMode::Bfgs,
                HessianMode::Structured,
                HessianMode::StructuredFd,
                HessianMode::FiniteDifference,
            ] {
                let sol = solve_h(&src, &time, Method::Collocation(2), shooting, hess);
                // Both solves stop at tol = 1e-6, where a bound-active control may sit O(tol)
                // inside its bound (adaptive barrier update, review N-14).
                for (a, b) in sol.iter().zip(&reference.x) {
                    assert!((a - b).abs() < 1e-5, "{shooting:?} {hess:?}: {a} vs {b}");
                }
            }
        }
        // Radau: single and multiple shooting agree, and u_k acts over (t_{k−1}, t_k].
        let s = solve_t(&src, &time, Method::Radau, Shooting::Single);
        let m = solve_t(&src, &time, Method::Radau, Shooting::Multiple);
        let us: Vec<usize> = t.decisions[0]
            .as_ref()
            .unwrap()
            .iter()
            .map(|v| v.index())
            .collect();
        let xs: Vec<usize> = t.variables[0].iter().map(|v| v.index()).collect();
        let mut xe = 0.0;
        for k in 1..time.len() {
            assert!((s[us[k]] - m[us[k]]).abs() < 1e-5);
            let uk = s[us[k]];
            xe = uk + (xe - uk) * (-(time[k] - time[k - 1])).exp();
            assert!((s[xs[k]] - xe).abs() < 1e-7, "x at {k}");
        }
    }

    // ---- structured Hessian (shooting.md §5.3) ---------------------------------------------

    /// `x' = −x³ + u` (or `−x + u` when `linear`), `u` a step decision in [−3, 3], row
    /// `x u ≤ 0.8` kept by the NLP, objective `Σ (x − 1)² + 0.1 u⁴`.
    fn cubic(linear: bool) -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.2, None, None);
        let u = b.parameter("u", 0.0, Some(-3.0), Some(3.0));
        b.set_parameter_role(u, ParameterRole::Decision(spec(DecisionKind::Piecewise)));
        let (dx, ex, eu) = (b.deriv(x), b.var(x), b.param(u));
        let decay = if linear {
            ex
        } else {
            let x2 = b.mul(ex, ex);
            b.mul(x2, ex)
        };
        let nd = b.neg(decay);
        let rhs = b.add(nd, eu);
        b.equal(dx, rhs, origin("x", None));
        let xu = b.mul(ex, eu);
        let cap = b.num(0.8);
        b.less_equal(xu, cap, origin("cap", None));
        let one = b.num(1.0);
        let e = b.sub(ex, one);
        let e2 = b.mul(e, e);
        let u2 = b.mul(eu, eu);
        let u4 = b.mul(u2, u2);
        let w = b.num(0.1);
        let wu = b.mul(w, u4);
        let o = b.add(e2, wu);
        b.objective(o, Sense::Minimize, origin("track", None));
        b.finish()
    }

    fn dense_of(nlp: &ShootingOcp<'_>, vals: &[f64]) -> Vec<f64> {
        let n = nlp.n();
        let mut h = vec![0.0; n * n];
        for (&(i, j), v) in nlp.hess_struct.iter().zip(vals) {
            h[i * n + j] = *v;
            h[j * n + i] = *v;
        }
        h
    }

    #[test]
    fn structured_hessian_is_exact_without_integration_curvature() {
        // Linear dynamics with GEKKO's collocation step: x(w) is linear, so after one step the
        // BFGS elements see no curvature and the structured Hessian is the exact Jᵀ ∇²Φ J.
        // Checked against finite differences of the exact Lagrangian gradient.
        let time = grid(6, 0.25);
        let src = cubic(true);
        let fx = fixture(&src, &time);
        let mk = |h| {
            ShootingOcp::new(
                &fx.d,
                &fx.p,
                &fx.x0,
                &fx.dae,
                &fx.lay,
                iopts(Method::Collocation(2)),
                Shooting::Multiple,
                h,
            )
            .unwrap()
        };
        let mut st = mk(HessianMode::Structured);
        let mut fd = mk(HessianMode::FiniteDifference);
        let (n, m) = (st.n(), st.m());
        let mut z = st.initial().unwrap();
        for (i, v) in z.iter_mut().enumerate() {
            *v += 0.3 * ((i as f64 * 1.3).sin());
        }
        let lam: Vec<f64> = (0..m).map(|r| 0.5 + (r as f64 * 0.7).cos()).collect();
        let sigma = 0.7;
        let z1: Vec<f64> = z.iter().map(|v| v + 0.01).collect();
        let mut vs = vec![0.0; st.hess_struct.len()];
        st.hessian(&z1, sigma, &lam, &mut vs).unwrap();
        st.hessian(&z, sigma, &lam, &mut vs).unwrap();
        let mut vf = vec![0.0; fd.hess_struct.len()];
        fd.hessian(&z, sigma, &lam, &mut vf).unwrap();
        let (hs, hf) = (dense_of(&st, &vs), dense_of(&fd, &vf));
        let scale = hf.iter().fold(1.0f64, |a, v| a.max(v.abs()));
        for i in 0..n {
            for j in 0..n {
                let (a, b) = (hs[i * n + j], hf[i * n + j]);
                assert!((a - b).abs() < 1e-5 * scale, "H[{i},{j}]: {a} vs fd {b}");
            }
        }
        assert!(hf.iter().any(|v| v.abs() > 0.1), "the test has curvature");
    }

    /// `x' = −k x + u`: `k` one value over the horizon (a column in every interval), `u` a
    /// step decision; objective `Σ (x − 1)² + 0.1 u² + (k − 0.5)²`.
    fn global_rate() -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.3, None, None);
        let k = b.parameter("k", 0.8, Some(0.1), Some(5.0));
        b.set_parameter_role(k, ParameterRole::Decision(spec(DecisionKind::Constant)));
        let u = b.parameter("u", 0.2, Some(-3.0), Some(3.0));
        b.set_parameter_role(u, ParameterRole::Decision(spec(DecisionKind::Piecewise)));
        let (dx, ex, ek, eu) = (b.deriv(x), b.var(x), b.param(k), b.param(u));
        let kx = b.mul(ek, ex);
        let nkx = b.neg(kx);
        let rhs = b.add(nkx, eu);
        b.equal(dx, rhs, origin("x", None));
        let one = b.num(1.0);
        let e = b.sub(ex, one);
        let e2 = b.mul(e, e);
        let w = b.num(0.1);
        let u2 = b.mul(eu, eu);
        let wu = b.mul(w, u2);
        let half = b.num(0.5);
        let dk = b.sub(ek, half);
        let dk2 = b.mul(dk, dk);
        let o1 = b.add(e2, wu);
        let o = b.add(o1, dk2);
        b.objective(o, Sense::Minimize, origin("fit", None));
        b.finish()
    }

    #[test]
    fn structured_differences_match_global_differences() {
        // shooting.md §5.4: the exact model curvature plus per-interval differences equals the
        // global finite-difference Hessian (both difference the same gradient), with far fewer
        // integrations when a column spans the horizon.
        let time = grid(10, 0.25);
        for (name, src) in [("cubic", cubic(false)), ("global rate", global_rate())] {
            let fx = fixture(&src, &time);
            let mk = |h| {
                ShootingOcp::new(
                    &fx.d,
                    &fx.p,
                    &fx.x0,
                    &fx.dae,
                    &fx.lay,
                    iopts(Method::Radau),
                    Shooting::Multiple,
                    h,
                )
                .unwrap()
            };
            let mut st = mk(HessianMode::StructuredFd);
            let mut fd = mk(HessianMode::FiniteDifference);
            let (n, m) = (st.n(), st.m());
            let mut z = st.initial().unwrap();
            for (i, v) in z.iter_mut().enumerate() {
                *v += 0.1 * ((i as f64 * 1.3).sin());
            }
            let lam: Vec<f64> = (0..m).map(|r| 0.5 + (r as f64 * 0.7).cos()).collect();
            let mut vs = vec![0.0; st.hess_struct.len()];
            st.hessian(&z, 0.8, &lam, &mut vs).unwrap();
            let mut vf = vec![0.0; fd.hess_struct.len()];
            fd.hessian(&z, 0.8, &lam, &mut vf).unwrap();
            let (hs, hf) = (dense_of(&st, &vs), dense_of(&fd, &vf));
            let scale = hf.iter().fold(1.0f64, |a, v| a.max(v.abs()));
            for i in 0..n {
                for j in 0..n {
                    let (a, b) = (hs[i * n + j], hf[i * n + j]);
                    assert!(
                        (a - b).abs() < 1e-4 * scale,
                        "{name} H[{i},{j}]: {a} vs {b}"
                    );
                }
            }
            let widest = st.elements.iter().map(|e| e.cols.len()).max().unwrap();
            assert!(st.elem_colors.len() <= widest, "{name}");
            if name == "global rate" {
                // k couples every column: the global grouping needs one group per column.
                assert!(fd.colors.len() >= 2 * st.elem_colors.len(), "{name}");
            }
        }
    }

    #[test]
    fn adaptive_hessian_retries_only_when_bfgs_fails() {
        // shooting.md §5.6: a BFGS solve that converges is the answer; one that does not is
        // retried with differences from the guesses, and the retry is reported.
        let time = grid(10, 0.25);
        let src = cubic(false);
        let fx = fixture(&src, &time);
        let run = |max_iter| {
            let opts = SolveOptions {
                max_iter,
                ..SolveOptions::default()
            };
            solve_shooting(
                &fx.d,
                &fx.p,
                &fx.x0,
                &fx.dae,
                &fx.lay,
                iopts(Method::Radau),
                Shooting::Multiple,
                HessianMode::Adaptive,
                &opts,
            )
            .unwrap()
        };
        let ok = run(3000);
        assert!(ok.report.status.is_success() && !ok.stats.switched);
        let bfgs = run(3000).report.iterations;
        // Too few iterations for the BFGS: the retry runs and says so, whatever its outcome.
        let cut = run(1);
        assert!(cut.stats.switched, "{}", cut.report.message);
        assert_eq!(cut.stats.first_iterations, 1);
        assert!(
            cut.report.message.contains("retried"),
            "{}",
            cut.report.message
        );
        assert!(bfgs > 1);
    }

    #[test]
    fn multiple_shooting_starts_at_the_guesses() {
        // The nodes start at the guesses, not at a sweep of them (shooting.md §5.5).
        let time = grid(6, 0.25);
        let src = cubic(false);
        let fx = fixture(&src, &time);
        let mut nlp = ShootingOcp::new(
            &fx.d,
            &fx.p,
            &fx.x0,
            &fx.dae,
            &fx.lay,
            iopts(Method::Radau),
            Shooting::Multiple,
            HessianMode::StructuredFd,
        )
        .unwrap();
        let z = nlp.initial().unwrap();
        for (c, &v) in nlp.w_vars.iter().enumerate() {
            assert_eq!(z[c], fx.x0[v], "column {c}");
        }
    }

    #[test]
    fn partitioned_bfgs_elements_are_positive_definite() {
        // Nonlinear dynamics: after a few points the element matrices are symmetric positive
        // semidefinite (damped BFGS), so their sum, the integration curvature, is too.
        let time = grid(6, 0.25);
        let src = cubic(false);
        let fx = fixture(&src, &time);
        let mut st = ShootingOcp::new(
            &fx.d,
            &fx.p,
            &fx.x0,
            &fx.dae,
            &fx.lay,
            iopts(Method::Radau),
            Shooting::Multiple,
            HessianMode::Structured,
        )
        .unwrap();
        let m = st.m();
        let z0 = st.initial().unwrap();
        let lam: Vec<f64> = (0..m).map(|r| (r as f64 * 0.9).sin()).collect();
        let mut vs = vec![0.0; st.hess_struct.len()];
        for it in 0..4 {
            let z: Vec<f64> = z0
                .iter()
                .enumerate()
                .map(|(i, v)| v + 0.05 * it as f64 * ((i + it) as f64).cos())
                .collect();
            st.hessian(&z, 1.0, &lam, &mut vs).unwrap();
        }
        let mut seen = 0;
        for (el, b) in st.elements.iter().zip(&st.pbfgs.b) {
            let n = el.cols.len();
            // Cholesky of B + 1e-10 ‖B‖ I.
            let nrm = b.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let mut a: Vec<f64> = b.clone();
            for i in 0..n {
                for j in 0..n {
                    assert!((b[i * n + j] - b[j * n + i]).abs() <= 1e-9 * (1.0 + nrm));
                }
                a[i * n + i] += 1e-10 * nrm.max(1e-300);
            }
            for j in 0..n {
                let mut d = a[j * n + j];
                for k in 0..j {
                    d -= a[j * n + k] * a[j * n + k];
                }
                assert!(d > 0.0, "element not positive definite");
                let d = d.sqrt();
                a[j * n + j] = d;
                for i in j + 1..n {
                    let mut v = a[i * n + j];
                    for k in 0..j {
                        v -= a[i * n + k] * a[j * n + k];
                    }
                    a[i * n + j] = v / d;
                }
            }
            if st.pbfgs.initialized.iter().any(|&f| f) {
                seen += 1;
            }
        }
        assert!(seen > 0, "some element was updated");
    }

    #[test]
    fn structured_pattern_grows_linearly_with_the_horizon() {
        // The dense BFGS couples every nonlinear column (quadratic growth); the structured
        // pattern is the interval blocks (linear growth).
        let src = cubic(false);
        let nnz = |n: usize, h: HessianMode| {
            let time = grid(n, 0.25);
            let fx = fixture(&src, &time);
            let nlp = ShootingOcp::new(
                &fx.d,
                &fx.p,
                &fx.x0,
                &fx.dae,
                &fx.lay,
                iopts(Method::Radau),
                Shooting::Multiple,
                h,
            )
            .unwrap();
            // Every entry couples two columns of one interval: its θ_k and the node it ends at.
            if h == HessianMode::Structured {
                for &(i, j) in &nlp.hess_struct {
                    assert!(
                        nlp.cont_dep
                            .iter()
                            .any(|c| c.contains(&i) && c.contains(&j))
                            || i == j,
                        "({i}, {j}) couples two intervals"
                    );
                }
            }
            nlp.hess_struct.len() as f64
        };
        let (s8, s16) = (
            nnz(8, HessianMode::Structured),
            nnz(16, HessianMode::Structured),
        );
        let (d8, d16) = (nnz(8, HessianMode::Bfgs), nnz(16, HessianMode::Bfgs));
        assert!(s16 <= 2.2 * s8, "structured {s8} → {s16}");
        assert!(d16 >= 3.5 * d8, "dense {d8} → {d16}");
    }

    #[test]
    fn structured_hessian_solves_in_fewer_iterations() {
        // Same optimum as the dense BFGS, in fewer iterations: the model's curvature is exact
        // and each interval's BFGS only learns its own small block.
        let time = grid(12, 0.25);
        let src = cubic(false);
        let fx = fixture(&src, &time);
        let run = |h| {
            solve_shooting(
                &fx.d,
                &fx.p,
                &fx.x0,
                &fx.dae,
                &fx.lay,
                iopts(Method::Radau),
                Shooting::Multiple,
                h,
                &SolveOptions {
                    tol: 1e-9,
                    ..SolveOptions::default()
                },
            )
            .unwrap()
            .report
        };
        let (st, de) = (run(HessianMode::Structured), run(HessianMode::Bfgs));
        assert!(st.status.is_success() && de.status.is_success());
        assert!(
            (st.objective - de.objective).abs() < 1e-7 * (1.0 + de.objective.abs()),
            "{} vs {}",
            st.objective,
            de.objective
        );
        for (a, b) in st.x.iter().zip(&de.x) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!(
            st.iterations < de.iterations,
            "structured {} vs dense {}",
            st.iterations,
            de.iterations
        );
    }

    // ---- pins and multipliers (docs/numerical/shooting-pins.md §9.1) ---------------------------

    use gekko_rs_core::ids::{ParameterId, VariableId};
    use gekko_rs_core::model::{HorizonPoint, Pin, PinTarget};
    use gekko_rs_core::transcribe::Transcription;

    /// Everything a shooting NLP borrows.
    struct Fx {
        t: Transcription,
        lay: OcpLayout,
        dae: Dae,
        d: DiffModel,
        p: Vec<f64>,
        x0: Vec<f64>,
    }

    fn fixture(src: &Model, time: &[f64]) -> Fx {
        let t = transcribe(src, time, 2).unwrap();
        let dae = Dae::new(src).unwrap();
        let lay = OcpLayout::new(src, &t, time, &dae.residual);
        let x0 = t.model.initial_point().unwrap();
        let p = t.model.parameter_point().unwrap();
        let d = DiffModel::new(CompiledModel::new(t.model.clone()).unwrap());
        Fx {
            t,
            lay,
            dae,
            d,
            p,
            x0,
        }
    }

    fn ocp_of(fx: &Fx, method: Method, shooting: Shooting) -> ShootingOcp<'_> {
        ShootingOcp::new(
            &fx.d,
            &fx.p,
            &fx.x0,
            &fx.dae,
            &fx.lay,
            iopts(method),
            shooting,
            HessianMode::Bfgs,
        )
        .unwrap()
    }

    fn iopts(method: Method) -> IntegratorOptions {
        IntegratorOptions {
            method,
            rtol: 1e-11,
            atol: 1e-13,
            ..IntegratorOptions::default()
        }
    }

    fn shoot(fx: &Fx, method: Method, shooting: Shooting) -> ShootingSolve {
        let opts = SolveOptions {
            tol: 1e-10,
            ..SolveOptions::default()
        };
        let r = solve_shooting(
            &fx.d,
            &fx.p,
            &fx.x0,
            &fx.dae,
            &fx.lay,
            iopts(method),
            shooting,
            HessianMode::Structured,
            &opts,
        )
        .unwrap();
        assert!(
            r.report.status.is_success(),
            "{method:?} {shooting:?}: {}",
            r.report.message
        );
        r
    }

    fn simultaneous(fx: &Fx) -> SolveReport {
        let opts = SolveOptions {
            tol: 1e-10,
            ..SolveOptions::default()
        };
        let r = crate::filter::solve(&fx.d, Some(&fx.x0), &fx.p, &opts).unwrap();
        assert!(r.status.is_success(), "{}", r.message);
        r
    }

    /// `x' = −x + u + d`, `y = x²` (algebraic), `d` a fixed input trajectory, `u` an MV (one
    /// value per step, unbounded), objective `Σ_k w_u u_k² + w_x (x_k − 0.5)²` (nodes after `t_0`).
    struct Lq {
        src: Model,
        x: VariableId,
        y: VariableId,
        u: ParameterId,
        f: Option<ParameterId>,
    }

    fn lq(time: &[f64], x0: f64, d: &[f64], w_u: f64, w_x: f64, fv: bool) -> Lq {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", x0, None, None);
        let y = b.variable("y", x0 * x0, None, None);
        let u = b.parameter("u", 0.0, None, None);
        b.set_parameter_role(u, ParameterRole::Decision(spec(DecisionKind::Piecewise)));
        let dd = b.parameter("d", 0.0, None, None);
        b.set_parameter_values(dd, Values::Trajectory(d.to_vec()));
        let f = fv.then(|| {
            let f = b.parameter("f", 0.0, Some(-10.0), Some(10.0));
            b.set_parameter_role(f, ParameterRole::Decision(spec(DecisionKind::Constant)));
            f
        });
        let (dx, ex, ey, eu, ed) = (b.deriv(x), b.var(x), b.var(y), b.param(u), b.param(dd));
        let nx = b.neg(ex);
        let r0 = b.add(nx, eu);
        let rhs = b.add(r0, ed);
        b.equal(dx, rhs, origin("x", None));
        let x2 = b.mul(ex, ex);
        b.equal(ey, x2, origin("y", None));
        let wu = b.num(w_u);
        let u2 = b.mul(eu, eu);
        let mut o = b.mul(wu, u2);
        if w_x != 0.0 {
            let half = b.num(0.5);
            let e = b.sub(ex, half);
            let e2 = b.mul(e, e);
            let wx = b.num(w_x);
            let t = b.mul(wx, e2);
            o = b.add(o, t);
        }
        if let Some(f) = f {
            // A small pull on the FV so that it is determined: 0.1 (f − 0.3)².
            let ef = b.param(f);
            let c = b.num(0.3);
            let e = b.sub(ef, c);
            let e2 = b.mul(e, e);
            let w = b.num(0.1);
            let t = b.mul(w, e2);
            o = b.add(o, t);
        }
        b.objective(o, Sense::Minimize, origin("cost", None));
        let _ = time;
        Lq {
            src: b.finish(),
            x,
            y,
            u,
            f,
        }
    }

    fn grid(n: usize, h: f64) -> Vec<f64> {
        (0..=n).map(|k| h * k as f64).collect()
    }

    fn fix(t: PinTarget, k: usize, v: f64) -> Pin {
        Pin::Fix {
            target: t,
            at: HorizonPoint::Grid(k),
            value: Some(v),
        }
    }

    fn tie(a: PinTarget, i: HorizonPoint, b: PinTarget, j: HorizonPoint) -> Pin {
        Pin::Equal {
            a: (a, i),
            b: (b, j),
            origin: origin("tie", None),
        }
    }

    /// The probe's model cases (shooting-pins.md §2) on `x' = −x + u + sin(πt)`.
    fn cases(time: &[f64]) -> Vec<(&'static str, Lq)> {
        let n = time.len() - 1;
        let d: Vec<f64> = time
            .iter()
            .map(|t| (std::f64::consts::PI * t).sin())
            .collect();
        let mut out = Vec::new();
        let base = |fv: bool| lq(time, 0.2, &d, 1.0, 1.0, fv);
        out.push(("plain", base(false)));
        let mut m = base(false);
        m.src.pins = vec![fix(PinTarget::Variable(m.x), n, 1.0)];
        out.push(("term_ctl", m));
        let mut m = base(false);
        m.src.pins = vec![tie(
            PinTarget::Variable(m.x),
            HorizonPoint::Grid(n),
            PinTarget::Variable(m.x),
            HorizonPoint::Grid(2),
        )];
        out.push(("state_tie", m));
        let mut m = base(false);
        m.src.pins = vec![tie(
            PinTarget::Variable(m.x),
            HorizonPoint::Grid(n),
            PinTarget::Variable(m.x),
            HorizonPoint::Grid(0),
        )];
        out.push(("periodic_ctl", m));
        let mut m = base(false);
        m.src.pins = vec![
            Pin::Free {
                target: PinTarget::Variable(m.x),
                at: HorizonPoint::Grid(0),
            },
            tie(
                PinTarget::Variable(m.x),
                HorizonPoint::Grid(n),
                PinTarget::Variable(m.x),
                HorizonPoint::Grid(0),
            ),
        ];
        out.push(("periodic_free0", m));
        let mut m = base(true);
        let f = m.f.unwrap();
        m.src.pins = vec![tie(
            PinTarget::Parameter(f),
            HorizonPoint::All,
            PinTarget::Variable(m.x),
            HorizonPoint::Grid(n),
        )];
        out.push(("fv_tie", m));
        let mut m = base(false);
        m.src.pins = vec![fix(PinTarget::Parameter(m.u), 3, 0.0)];
        out.push(("mv_fix", m));
        let mut m = base(false);
        m.src.pins = vec![fix(PinTarget::Variable(m.y), 2, 0.25)];
        out.push(("alg_pin", m));
        out
    }

    #[test]
    fn pinned_terminal_state_lq() {
        // x' = −x + u, x_0 = 0, x(1) = 1, min Σ u_k², h = 0.2, u_k on (t_{k−1}, t_k]:
        // x_N = Σ g_k u_k with g_k = e^{−(1−t_k)}(1 − e^{−h}), so u* = g/‖g‖², J* = 1/‖g‖² and
        // ∂J*/∂v = 2v/‖g‖² for x(1) = v (the pin's multiplier, shooting-pins.md §5 step 4).
        let time = grid(5, 0.2);
        let mut m = lq(&time, 0.0, &[0.0; 6], 1.0, 0.0, false);
        m.src.pins = vec![fix(PinTarget::Variable(m.x), 5, 1.0)];
        let fx = fixture(&m.src, &time);
        let g: Vec<f64> = time[1..]
            .iter()
            .map(|t| (-(1.0 - t)).exp() * (1.0 - (-0.2f64).exp()))
            .collect();
        let g2: f64 = g.iter().map(|v| v * v).sum();
        assert!((1.0 / g2 - 11.603701).abs() < 1e-6 && (2.0 / g2 - 23.207403).abs() < 1e-6);
        let us: Vec<usize> = fx.t.decisions[0]
            .as_ref()
            .unwrap()
            .iter()
            .map(|v| v.index())
            .collect();
        let xn = fx.t.variables[0][5].index();
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let r = shoot(&fx, Method::Radau, shooting).report;
            for k in 1..=5 {
                assert!(
                    (r.x[us[k]] - g[k - 1] / g2).abs() < 1e-6,
                    "{shooting:?} u_{k}"
                );
            }
            assert!(r.x[us[0]].abs() < 1e-8);
            assert!((r.objective - 1.0 / g2).abs() < 1e-6, "{shooting:?} J");
            assert!((r.x[xn] - 1.0).abs() < 1e-9);
            let zeta = r.z_lower[xn] - r.z_upper[xn];
            assert!((zeta - 2.0 / g2).abs() < 1e-5, "{shooting:?} ζ = {zeta}");
            assert!(r.dual_infeasibility.is_finite());
        }
    }

    #[test]
    fn pinned_rows_and_columns() {
        // Single shooting: a pinned eliminated copy is an equality row with no slack.
        // Multiple shooting: a pinned state node is not a column (w shrinks by nd) and the two
        // agree.
        let time = grid(5, 0.2);
        let plain = lq(&time, 0.0, &[0.0; 6], 1.0, 0.0, false);
        let mut m = lq(&time, 0.0, &[0.0; 6], 1.0, 0.0, false);
        m.src.pins = vec![fix(PinTarget::Variable(m.x), 3, 0.7)];
        let (fp, fm) = (fixture(&plain.src, &time), fixture(&m.src, &time));
        let (a, b) = (
            ocp_of(&fp, Method::Radau, Shooting::Single),
            ocp_of(&fm, Method::Radau, Shooting::Single),
        );
        assert_eq!(b.n(), a.n(), "no slack column for the pin");
        assert_eq!(b.m(), a.m() + 1, "one pin row");
        assert!(
            b.lo.iter().zip(&b.hi).all(|(l, h)| l < h),
            "no fixed column"
        );
        let (a, b) = (
            ocp_of(&fp, Method::Radau, Shooting::Multiple),
            ocp_of(&fm, Method::Radau, Shooting::Multiple),
        );
        assert_eq!(b.nw(), a.nw() - 1, "the pinned node s_3 is not a column");
        assert_eq!(b.m(), a.m());
        let s = shoot(&fm, Method::Radau, Shooting::Single).report;
        let mu = shoot(&fm, Method::Radau, Shooting::Multiple).report;
        for (a, b) in s.x.iter().zip(&mu.x) {
            assert!((a - b).abs() < 1e-6);
        }
        let x3 = fm.t.variables[0][3].index();
        assert!((s.x[x3] - 0.7).abs() < 1e-9 && (mu.x[x3] - 0.7).abs() < 1e-12);
        let (zs, zm) = (
            s.z_lower[x3] - s.z_upper[x3],
            mu.z_lower[x3] - mu.z_upper[x3],
        );
        assert!((zs - zm).abs() < 1e-5 * (1.0 + zs.abs()), "ζ {zs} vs {zm}");
    }

    #[test]
    fn tie_rows_are_linear_in_multiple_shooting() {
        // Connection(x, x, pos1=5, pos2=2) and periodic in multiple shooting: rows in the node
        // columns only, entries exactly ±1, and no new BFGS columns.
        let time = grid(5, 0.2);
        for case in ["state_tie", "periodic_free0"] {
            let (_, m) = cases(&time).into_iter().find(|c| c.0 == case).unwrap();
            let base = lq(&time, 0.2, &[0.0; 6], 1.0, 1.0, false);
            let (fx, fb) = (fixture(&m.src, &time), fixture(&base.src, &time));
            let (mut a, b) = (
                ocp_of(&fx, Method::Radau, Shooting::Multiple),
                ocp_of(&fb, Method::Radau, Shooting::Multiple),
            );
            if case == "state_tie" {
                assert_eq!(a.nl_cols, b.nl_cols);
            }
            let z = a.initial().unwrap();
            let mut grad = vec![0.0; a.n()];
            let mut g = vec![0.0; a.m()];
            let mut vals = vec![0.0; a.jac_struct.len()];
            a.derivatives(&z, &mut grad, &mut g, &mut vals).unwrap();
            // The tie row is the kept row that is not in the base model: the last kept one.
            let row = a.kept.len() - 1;
            let entries: Vec<f64> = a
                .jac_struct
                .iter()
                .zip(&vals)
                .filter(|((r, _), _)| *r == row)
                .map(|(_, v)| *v)
                .collect();
            assert_eq!(entries.len(), 2, "{case}");
            assert!(
                entries.contains(&1.0) && entries.contains(&-1.0),
                "{case}: {entries:?}"
            );
        }
    }

    #[test]
    fn nlp_derivatives_match_central_differences() {
        // Gradient and Jacobian of the shooting NLP against central differences, with pins of
        // every kind; GEKKO's collocation step (a fixed step sequence) makes the map smooth.
        let time = grid(4, 0.25);
        for (name, m) in cases(&time) {
            let fx = fixture(&m.src, &time);
            for shooting in [Shooting::Single, Shooting::Multiple] {
                let mut nlp = ShootingOcp::new(
                    &fx.d,
                    &fx.p,
                    &fx.x0,
                    &fx.dae,
                    &fx.lay,
                    iopts(Method::Collocation(3)),
                    shooting,
                    HessianMode::Bfgs,
                )
                .unwrap();
                let (n, mm) = (nlp.n(), nlp.m());
                let mut z = nlp.initial().unwrap();
                for (i, v) in z.iter_mut().enumerate() {
                    *v += 0.05 * ((i as f64 * 1.7).sin());
                }
                let mut grad = vec![0.0; n];
                let mut g = vec![0.0; mm];
                let mut vals = vec![0.0; nlp.jac_struct.len()];
                nlp.derivatives(&z, &mut grad, &mut g, &mut vals).unwrap();
                let mut jac = vec![0.0; mm * n];
                for (&(r, c), v) in nlp.jac_struct.iter().zip(&vals) {
                    jac[r * n + c] += v;
                }
                let h = 1e-6;
                for c in 0..n {
                    let (mut zp, mut zm) = (z.clone(), z.clone());
                    zp[c] += h;
                    zm[c] -= h;
                    let fd =
                        (nlp.objective(&zp).unwrap() - nlp.objective(&zm).unwrap()) / (2.0 * h);
                    assert!(
                        (fd - grad[c]).abs() < 1e-6 * (1.0 + fd.abs()),
                        "{name} {shooting:?} grad {c}: {fd} vs {}",
                        grad[c]
                    );
                    let (mut gp, mut gm) = (vec![0.0; mm], vec![0.0; mm]);
                    nlp.constraints(&zp, &mut gp).unwrap();
                    nlp.constraints(&zm, &mut gm).unwrap();
                    for r in 0..mm {
                        let fd = (gp[r] - gm[r]) / (2.0 * h);
                        assert!(
                            (fd - jac[r * n + c]).abs() < 1e-6 * (1.0 + fd.abs()),
                            "{name} {shooting:?} J[{r},{c}]: {fd} vs {}",
                            jac[r * n + c]
                        );
                    }
                }
            }
        }
    }

    /// `x' = −x + v`, `y = x²`, with `v` a variable that no equation determines (bounded by
    /// `v ≤ 1.5` as an inequality and `v ≥ −2` as a bound), objective
    /// `Σ_k 0.01 v_k² + (x_k − 1)²`.
    fn free_input() -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let v = b.variable("v", 0.0, Some(-2.0), None);
        let (dx, ex, ey, ev) = (b.deriv(x), b.var(x), b.var(y), b.var(v));
        let nx = b.neg(ex);
        let rhs = b.add(nx, ev);
        b.equal(dx, rhs, origin("x", None));
        let x2 = b.mul(ex, ex);
        b.equal(ey, x2, origin("y", None));
        let cap = b.num(1.5);
        b.less_equal(ev, cap, origin("cap", None));
        let w = b.num(0.01);
        let v2 = b.mul(ev, ev);
        let a = b.mul(w, v2);
        let one = b.num(1.0);
        let e = b.sub(ex, one);
        let e2 = b.mul(e, e);
        let o = b.add(a, e2);
        b.objective(o, Sense::Minimize, origin("cost", None));
        b.finish()
    }

    #[test]
    fn inputs_no_equality_reads_are_not_integration_inputs() {
        // free_input with a second free variable s that only an inequality reads (s ≥ x, as an
        // elastic slot is read only by its product row): v drives x' = −x + v, s moves nothing.
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let v = b.variable("v", 0.0, Some(-2.0), None);
        let s_var = b.variable("s", 0.0, None, None);
        let (dx, ex, ev, es) = (b.deriv(x), b.var(x), b.var(v), b.var(s_var));
        let nx = b.neg(ex);
        let rhs = b.add(nx, ev);
        b.equal(dx, rhs, origin("x", None));
        b.greater_equal(es, ex, origin("s ≥ x", None));
        let e2 = b.mul(ex, ex);
        b.objective(e2, Sense::Minimize, origin("cost", None));
        let src = b.finish();
        let dae = Dae::new(&src).unwrap();
        assert_eq!(dae.residual.free, vec![1, 2]);
        assert_eq!(dae.inputs_used(), vec![true, false]);
    }

    #[test]
    fn free_variables_are_held_decisions() {
        let time = grid(5, 0.2);
        let src = free_input();
        let fx = fixture(&src, &time);
        assert_eq!(fx.dae.residual.free, vec![2]);
        assert!(fx.lay.hold_end[0]);
        // Lobatto: T solved with the DAE eliminated, so the simultaneous solution and its
        // multipliers.
        let reference = simultaneous(&fx);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-5 * (1.0 + b.abs());
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let r = shoot(&fx, Method::Collocation(2), shooting);
            let rep = &r.report;
            assert!(close(rep.objective, reference.objective), "{shooting:?}");
            for (q, (a, b)) in rep.lambda.iter().zip(&reference.lambda).enumerate() {
                let label = &fx.t.model.constraints.as_slice()[q].origin.label;
                assert!(close(*a, *b), "{shooting:?} λ[{label}] {a} vs {b}");
            }
            assert!(rep.dual_infeasibility < 1e-6, "{shooting:?}");
        }
        // Radau: v_k acts over (t_{k−1}, t_k], so x_k = v_k + (x_{k−1} − v_k) e^{−h}.
        let xs: Vec<usize> = fx.t.variables[0].iter().map(|v| v.index()).collect();
        let vs: Vec<usize> = fx.t.variables[2].iter().map(|v| v.index()).collect();
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let r = shoot(&fx, Method::Radau, shooting);
            let x = &r.report.x;
            assert!(x[vs[1]] > 1.5 - 1e-6, "the cap is active first");
            for k in 1..time.len() {
                let e = x[vs[k]] + (x[xs[k - 1]] - x[vs[k]]) * (-0.2f64).exp();
                assert!((x[xs[k]] - e).abs() < 1e-8, "{shooting:?} k={k}");
            }
        }
    }

    #[test]
    fn multipliers_equal_simultaneous_with_lobatto() {
        // With GEKKO's own collocation step (NODES = 2) the shooting NLP is T with the DAE
        // solved, so the recovered multipliers are T's: equal to the simultaneous solve's.
        let time = grid(5, 0.2);
        for (name, m) in cases(&time) {
            let fx = fixture(&m.src, &time);
            let reference = simultaneous(&fx);
            for shooting in [Shooting::Single, Shooting::Multiple] {
                let r = shoot(&fx, Method::Collocation(2), shooting);
                let rep = &r.report;
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-5 * (1.0 + b.abs());
                assert!(
                    close(rep.objective, reference.objective),
                    "{name} {shooting:?}"
                );
                for (i, (a, b)) in rep.x.iter().zip(&reference.x).enumerate() {
                    assert!(close(*a, *b), "{name} {shooting:?} x[{i}] {a} vs {b}");
                }
                for (q, (a, b)) in rep.lambda.iter().zip(&reference.lambda).enumerate() {
                    let label = &fx.t.model.constraints.as_slice()[q].origin.label;
                    assert!(close(*a, *b), "{name} {shooting:?} λ[{label}] {a} vs {b}");
                }
                for v in 0..rep.x.len() {
                    let (za, zb) = (
                        rep.z_lower[v] - rep.z_upper[v],
                        reference.z_lower[v] - reference.z_upper[v],
                    );
                    let label = &fx.t.model.variables.as_slice()[v].name;
                    assert!(close(za, zb), "{name} {shooting:?} z[{label}] {za} vs {zb}");
                }
                assert!(
                    rep.dual_infeasibility < 1e-6,
                    "{name} {shooting:?} {}",
                    rep.dual_infeasibility
                );
                // Single and multiple shooting give the same costates.
                assert_eq!(r.costates.len(), time.len());
            }
            let cs = shoot(&fx, Method::Collocation(2), Shooting::Single).costates;
            let cm = shoot(&fx, Method::Collocation(2), Shooting::Multiple).costates;
            for (a, b) in cs.iter().flatten().zip(cm.iter().flatten()) {
                assert!(
                    (a - b).abs() < 1e-5 * (1.0 + b.abs()),
                    "{name} costates {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn periodic_lq_closed_form() {
        // x' = −x + u + d, d = sin(πt) held from the interval start (A-35), u_k on
        // (t_{k−1}, t_k] (A-36): x_k = a x_{k−1} + b (u_k + d_{k−1}), a = e^{−h}, b = 1 − a.
        // min Σ_k u_k² + (x_k − 0.5)², periodic x_N = x_0 with x_0 = 0.2 fixed or free: an
        // equality-constrained QP, solved here through its KKT system.
        let n = 5;
        let h = 0.2;
        let time = grid(n, h);
        let d: Vec<f64> = time
            .iter()
            .map(|t| (std::f64::consts::PI * t).sin())
            .collect();
        let (a, b) = ((-h).exp(), 1.0 - (-h).exp());
        for free0 in [false, true] {
            // Unknowns: u_1..u_n, x_1..x_n, [x_0]; rows: n dynamics, periodic.
            let nv = 2 * n + usize::from(free0);
            let nr = n + 1;
            let dim = nv + nr;
            let mut k = gekko_rs_linalg::DenseMatrix::zeros(dim);
            let mut rhs = vec![0.0; dim];
            let (u, x) = (|k: usize| k - 1, |k: usize| n + k - 1);
            for i in 0..2 * n {
                k.set(i, i, 2.0);
            }
            for kk in 1..=n {
                rhs[x(kk)] = 1.0; // ∂/∂x_k (x_k − 0.5)² = 2 x_k − 1
            }
            let x0col = 2 * n;
            let put = |r: usize, c: usize, v: f64, k: &mut gekko_rs_linalg::DenseMatrix| {
                k.set(nv + r, c, v);
                k.set(c, nv + r, v);
            };
            for kk in 1..=n {
                let r = kk - 1;
                put(r, x(kk), 1.0, &mut k);
                put(r, u(kk), -b, &mut k);
                rhs[nv + r] = b * d[kk - 1];
                if kk > 1 {
                    put(r, x(kk - 1), -a, &mut k);
                } else if free0 {
                    put(r, x0col, -a, &mut k);
                } else {
                    rhs[nv + r] += a * 0.2;
                }
            }
            put(n, x(n), 1.0, &mut k);
            if free0 {
                put(n, x0col, -1.0, &mut k);
            } else {
                rhs[nv + n] = 0.2;
            }
            let lu = gekko_rs_linalg::DenseLu::factor(&k).unwrap();
            lu.solve(&mut rhs).unwrap();
            let jstar: f64 = (1..=n)
                .map(|kk| rhs[u(kk)].powi(2) + (rhs[x(kk)] - 0.5).powi(2))
                .sum();
            // [H Aᵀ; A 0][z; ν] = [c; r] with H = 2I, c = ∇f(0) negated: ∇f + Aᵀν = 0, so ν is
            // the multiplier of L = f + νᵀ(Az − r), T's convention; the periodic row is the last.
            let lam_periodic = rhs[nv + n];
            let (_, m) = cases(&time)
                .into_iter()
                .find(|c| {
                    c.0 == if free0 {
                        "periodic_free0"
                    } else {
                        "periodic_ctl"
                    }
                })
                .unwrap();
            let fx = fixture(&m.src, &time);
            let row =
                fx.t.model
                    .constraints
                    .values()
                    .position(|c| c.origin.label == "tie")
                    .unwrap();
            for shooting in [Shooting::Single, Shooting::Multiple] {
                let r = shoot(&fx, Method::Radau, shooting).report;
                assert!(
                    (r.objective - jstar).abs() < 1e-7,
                    "{free0} {shooting:?} J {} vs {jstar}",
                    r.objective
                );
                let us = fx.t.decisions[0].as_ref().unwrap();
                for kk in 1..=n {
                    assert!((r.x[us[kk].index()] - rhs[u(kk)]).abs() < 1e-7);
                }
                let xs = &fx.t.variables[0];
                assert!((r.x[xs[n].index()] - r.x[xs[0].index()]).abs() < 1e-9);
                if free0 {
                    assert!((r.x[xs[0].index()] - rhs[x0col]).abs() < 1e-7);
                }
                assert!(
                    (r.lambda[row] - lam_periodic).abs() < 1e-6 * (1.0 + lam_periodic.abs()),
                    "{free0} {shooting:?} λ {} vs {lam_periodic}",
                    r.lambda[row]
                );
            }
        }
    }

    #[test]
    fn costates_consistent_with_mu_radau() {
        // The costates of the problem solved (continuity multipliers) and the multipliers μ of
        // T's collocation rows differ by O(h) relative to their size (the objective is a sum over
        // the grid points, so both grow like 1/h): halving h halves the relative difference.
        let diff = |n: usize| -> f64 {
            let h = 1.0 / n as f64;
            let time = grid(n, h);
            let d: Vec<f64> = time
                .iter()
                .map(|t| (std::f64::consts::PI * t).sin())
                .collect();
            let m = lq(&time, 0.2, &d, 1.0, 1.0, false);
            let fx = fixture(&m.src, &time);
            let r = shoot(&fx, Method::Radau, Shooting::Multiple);
            let single = shoot(&fx, Method::Radau, Shooting::Single);
            let mut worst = 0.0f64;
            let mut size = 0.0f64;
            for k in 1..=n {
                let label = format!("collocation x[{k}.1]");
                let q =
                    fx.t.model
                        .constraints
                        .values()
                        .position(|c| c.origin.label == label)
                        .unwrap();
                worst = worst.max((r.costates[k][0] - r.report.lambda[q]).abs());
                size = size.max(r.report.lambda[q].abs());
                assert!(
                    (r.costates[k][0] - single.costates[k][0]).abs() < 1e-6,
                    "single vs multiple costate at {k}"
                );
            }
            worst / size
        };
        let (d1, d2) = (diff(10), diff(20));
        let ratio = d1 / d2;
        assert!((1.6..2.5).contains(&ratio), "{d1} {d2} ratio {ratio}");
    }

    /// `x' = −x + u` (u a step decision), algebraic `y = x − x` (exactly 0), plus a term
    /// `(y·y)^0.5` in the objective, or `(u·u)^0.5 ≤ 1` as a row (u = 0 at the start): the value
    /// is 0 and the derivative infinite.
    fn non_smooth(in_row: bool) -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.2, None, None);
        let y = b.variable("y", 0.0, None, None);
        let u = b.parameter("u", 0.0, Some(-3.0), Some(3.0));
        b.set_parameter_role(u, ParameterRole::Decision(spec(DecisionKind::Piecewise)));
        let (dx, ex, ey, eu) = (b.deriv(x), b.var(x), b.var(y), b.param(u));
        let nx = b.neg(ex);
        let rhs = b.add(nx, eu);
        b.equal(dx, rhs, origin("x", None));
        let zero_x = b.sub(ex, ex);
        b.equal(ey, zero_x, origin("y", None));
        // The row sees the decision u (not part of the DAE residual); the objective term sees y.
        let base = if in_row { eu } else { ey };
        let yy = b.mul(base, base);
        let half = b.num(0.5);
        let root = b.pow(yy, half);
        let one = b.num(1.0);
        let e = b.sub(ex, one);
        let e2 = b.mul(e, e);
        if in_row {
            b.less_equal(root, one, origin("row", None));
            b.objective(e2, Sense::Minimize, origin("track", None));
        } else {
            let o = b.add(e2, root);
            b.objective(o, Sense::Minimize, origin("track", None));
        }
        b.finish()
    }

    #[test]
    fn infinite_objective_derivative_is_an_evaluation_error() {
        let time = grid(3, 0.5);
        let fx = fixture(&non_smooth(false), &time);
        let e = solve_shooting(
            &fx.d,
            &fx.p,
            &fx.x0,
            &fx.dae,
            &fx.lay,
            iopts(Method::Radau),
            Shooting::Multiple,
            HessianMode::Structured,
            &SolveOptions::default(),
        )
        .map(|_| ())
        .expect_err("the derivative of (y y)^0.5 is infinite at y = 0");
        assert!(e.to_string().contains("non-finite derivative"), "{e}");
    }

    #[test]
    fn infinite_row_derivative_is_an_evaluation_error() {
        let time = grid(3, 0.5);
        let fx = fixture(&non_smooth(true), &time);
        let e = solve_shooting(
            &fx.d,
            &fx.p,
            &fx.x0,
            &fx.dae,
            &fx.lay,
            iopts(Method::Radau),
            Shooting::Multiple,
            HessianMode::Structured,
            &SolveOptions::default(),
        )
        .map(|_| ())
        .expect_err("the derivative of the row is infinite at u = 0");
        assert!(
            e.to_string().contains("non-finite derivative") && e.to_string().contains("[row"),
            "{e}"
        );
    }

    #[test]
    fn adaptive_hessian_in_a_direct_multiple_shooting_nlp_is_the_structured_one() {
        // `solve_shooting` handles Adaptive itself; handed straight to the NLP with multiple
        // shooting it is the partitioned BFGS (Structured), which starts from the sweep.
        let time = grid(6, 0.25);
        let fx = fixture(&cubic(true), &time);
        let mk = |h| {
            ShootingOcp::new(
                &fx.d,
                &fx.p,
                &fx.x0,
                &fx.dae,
                &fx.lay,
                iopts(Method::Radau),
                Shooting::Multiple,
                h,
            )
            .unwrap()
        };
        let adaptive = mk(HessianMode::Adaptive);
        let structured = mk(HessianMode::Structured);
        assert_eq!(adaptive.start, Start::Sweep);
        assert_eq!(adaptive.hess_struct, structured.hess_struct);
        assert_eq!(adaptive.hess_mode, HessianMode::Structured);
    }

    #[test]
    fn time_limit_status_is_named_in_the_report_message() {
        let time = grid(6, 0.25);
        let fx = fixture(&cubic(true), &time);
        let opts = SolveOptions {
            max_time: -1.0,
            ..SolveOptions::default()
        };
        let r = solve_shooting(
            &fx.d,
            &fx.p,
            &fx.x0,
            &fx.dae,
            &fx.lay,
            iopts(Method::Radau),
            Shooting::Multiple,
            HessianMode::Structured,
            &opts,
        )
        .unwrap()
        .report;
        assert_eq!(r.status, SolveStatus::TimeLimit);
        assert!(
            r.message
                .starts_with("TimeLimit at iteration 0 (primal infeasibility"),
            "{}",
            r.message
        );
    }
}
