//! Tiered constraint priorities, iterative equation release, and DMC "give-up order" solver.
//!
//! Industrial Dynamic Matrix Control (DMC) and Model Predictive Control (MPC) controllers must
//! always produce a safe, actionable control move even when unmeasured disturbances, setpoint
//! changes, model mismatch, or actuator saturation make operating constraints or user equations
//! simultaneously infeasible (Cutler & Ramaker 1979; Qin & Badgwell 2003, *Control Eng. Pract.*
//! 11:733–764; Kerrigan & Maciejowski 2000; Scokaert & Rawlings 1999, *IEEE TAC* 44(3):648–654).
//!
//! Constraints and equations in [`Model::constraints`] carry:
//!
//! * `priority: Option<u32>`: `None` or `Some(0)` is a hard constraint; `Some(k)` with `k >= 1`
//!   is an explicit give-up priority tier (`1` = highest priority / give up last, larger `k` =
//!   lower priority / give up first).
//! * `role: ConstraintRole`: structural role (`User`, `ControlLimit`, `Dynamics`, `MoveLimit`,
//!   `Collocation`, `DomainGuard`) used by automatic conflict-directed equation release so
//!   numerical domain guards, collocation rows, and physical actuator rate limits (`DMAX`) are
//!   never relaxed.
//!
//! Four strategies are supported via [`TierStrategy`]:
//!
//! 1. [`TierStrategy::Auto`] / [`TierStrategy::IterativeRelease`] (default): attempts the nominal
//!    problem with all equations hard first (1 NLP solve, zero overhead when feasible). On
//!    failure, **iteratively releases equations from lowest priority upward** from hard
//!    constraints to ℓ₁ (+ small ℓ₂) violation minimization in the objective until feasibility is
//!    restored, keeping every unreleased higher-priority tier strictly hard (0 violation).
//! 2. [`TierStrategy::Lexicographic`]: always runs the bottom-up sequential cascade (tier 1 → … →
//!    tier L → original objective).
//! 3. [`TierStrategy::ExactPenalty`]: single augmented NLP solve with geometrically separated
//!    exact ℓ₁ (+ small ℓ₂) penalties across tiers.
//!
//! In addition, when [`TierOptions::auto_release`] is enabled ([`EquationGiveUpPolicy`]), any
//! remaining infeasible un-tiered equations are iteratively released in conflict-directed order
//! (violated user/control inequalities first, then violated user algebraic equalities, and
//! optionally dynamics as a last resort — never releasing domain guards, collocation, or `DMAX`)
//! so MPC recovers instead of tripping offline.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::diag::ModelError;
use gekko_rs_core::domain_guard::{needs_domain_guard, protect_domains};
use gekko_rs_core::expr::{Node, UnaryOp};
use gekko_rs_core::ids::{EquationId, ExprId, VariableId};
use gekko_rs_core::model::{Constraint, ConstraintRole, Model, Sense, Values};
use gekko_rs_core::CompiledModel;

use crate::ipm::{solve_from, SolveOptions, SolveReport, SolveStatus};

/// How tiered constraints and infeasible equations are handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TierStrategy {
    /// Try solving with all equations hard first (1 solve when feasible); on failure, iteratively
    /// release equations from lowest priority upward to violation minimization in the objective
    /// (preserving strict priority ordering).
    #[default]
    Auto,
    /// Explicit iterative give-up release (lowest priority tier released first until higher tiers
    /// are feasible hard, followed by conflict-directed un-tiered release if enabled).
    IterativeRelease,
    /// Always run the bottom-up sequential lexicographic cascade (tier 1 → … → tier L → original
    /// objective).
    Lexicographic,
    /// Single-solve hierarchical exact ℓ₁ (+ small ℓ₂) soft-constraint penalties with geometric
    /// weight separation across tiers.
    ExactPenalty,
}

/// Policy for automatic conflict-directed release of **un-tiered** equations when an NLP/MPC
/// solve is infeasible (even after all explicit tiers have been released).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum EquationGiveUpPolicy {
    /// Never release un-tiered equations; only equations with explicit `priority >= Some(1)` may
    /// be relaxed (default for plain NLP solves so infeasible NLPs still report
    /// [`SolveStatus::LocallyInfeasible`]).
    #[default]
    Off,
    /// On infeasibility, iteratively release conflicting un-tiered user/control **inequality**
    /// equations (`!is_equality()`) to violation minimization in the objective.
    Inequalities,
    /// On infeasibility, iteratively release conflicting un-tiered user/control inequalities
    /// first, and then un-tiered user **algebraic equalities** if still infeasible. Never
    /// releases ODE `Dynamics`, `Collocation`, `MoveLimit` (`DMAX`), or `DomainGuard` rows.
    UserEquations,
    /// Like [`Self::UserEquations`], plus last-resort release of `Dynamics` rows if even
    /// releasing all user equations cannot restore feasibility. Still NEVER releases
    /// `DomainGuard`, `Collocation`, or `MoveLimit` (`DMAX`).
    AllExceptImmutable,
}

/// Diagnostic record for one equation released from a hard constraint to violation minimization.
#[derive(Clone, Debug, PartialEq)]
pub struct ReleasedEquation {
    /// Constraint index in the original model (`0..model.constraints.len()`).
    pub constraint_index: usize,
    /// Human-readable equation label.
    pub label: String,
    /// Explicit priority tier (`Some(k)`), or `None` if auto-released from un-tiered equations.
    pub tier: Option<u32>,
    /// 1-based release iteration at which this equation was moved to violation minimization.
    pub release_step: usize,
    /// Final unweighted constraint violation at the returned solution.
    pub violation: f64,
}

/// Configuration for [`solve_tiered`] and [`solve_tiered_from`].
#[derive(Clone, Debug, PartialEq)]
pub struct TierOptions {
    /// Execution strategy (default: [`TierStrategy::Auto`]).
    pub strategy: TierStrategy,
    /// Policy for automatically releasing un-tiered equations if the solve is infeasible
    /// (default: [`EquationGiveUpPolicy::Off`]). Set to [`EquationGiveUpPolicy::UserEquations`]
    /// for "never-fail" industrial MPC recovery.
    pub auto_release: EquationGiveUpPolicy,
    /// Maximum iterative conflict-directed auto-release rounds for un-tiered equations
    /// (default: `16`).
    pub max_auto_release_steps: usize,
    /// Small quadratic slack weight `ρ₂` in `w (s + 0.5 ρ₂ s²)` during give-up stages for strict
    /// convexity and smooth violation distribution across horizon steps (default: `1e-2`). Set to
    /// `0.0` for pure ℓ₁.
    pub quadratic_tiebreak: f64,
    /// Tiny proximal regularization `ε_prox ||x − x_prev||²` during pure violation-minimization
    /// stages so free variables that do not enter the current tier stay bounded and well
    /// conditioned (default: `1e-9`).
    pub proximal_reg: f64,
    /// Absolute tolerance margin added when locking an infeasible higher tier's achieved
    /// violation so subsequent stages have a strictly non-empty interior (default: `1e-6`).
    pub lock_abs_tol: f64,
    /// Relative tolerance margin added when locking an infeasible higher tier's violation
    /// (default: `1e-5`).
    pub lock_rel_tol: f64,
    /// Maximum unweighted violation at or below which a tier/equation is treated as satisfied
    /// (default: `1e-5`).
    pub satisfaction_tol: f64,
    /// When `false` (default), an infeasible tier/batch is locked by its aggregate weighted ℓ₁
    /// violation `Σ w_i (s_i⁺ + s_i⁻) ≤ V* + δ`. When `true`, every individual slack is locked
    /// `s_i ≤ s_i* + δ`.
    pub lock_per_constraint: bool,
    /// Lowest-tier penalty weight for [`TierStrategy::ExactPenalty`] (default: `1e2`).
    pub penalty_base: f64,
    /// Geometric multiplier per priority tier for [`TierStrategy::ExactPenalty`] (default: `1e2`).
    pub penalty_ratio: f64,
    /// Warm-start subsequent give-up stages from the previous stage's primal solution with a
    /// reduced initial barrier parameter (default: `true`).
    pub warm_start_stages: bool,
}

impl Default for TierOptions {
    fn default() -> Self {
        Self {
            strategy: TierStrategy::Auto,
            auto_release: EquationGiveUpPolicy::Off,
            max_auto_release_steps: 16,
            quadratic_tiebreak: 1e-2,
            proximal_reg: 1e-9,
            lock_abs_tol: 1e-6,
            lock_rel_tol: 1e-5,
            satisfaction_tol: 1e-5,
            lock_per_constraint: false,
            penalty_base: 1e2,
            penalty_ratio: 1e2,
            warm_start_stages: true,
        }
    }
}

/// Per-tier diagnostic summary in [`TieredSolveReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct TierStatus {
    /// Priority tier number (`1` = highest soft priority).
    pub tier: u32,
    /// Number of constraints belonging to this tier.
    pub constraints: usize,
    /// True if every constraint in this tier is satisfied within `satisfaction_tol`.
    pub satisfied: bool,
    /// Weighted ℓ₁ violation `Σ w_i · viol_i` at the final solution.
    pub l1_violation: f64,
    /// Maximum unweighted violation `max_i viol_i` at the final solution.
    pub max_violation: f64,
    /// Label of the constraint with the largest violation in this tier (if `max_violation > 0`).
    pub worst_constraint: Option<String>,
    /// IPM iterations spent solving this tier's dedicated give-up stage (`0` if kept hard).
    pub stage_iterations: usize,
    /// Wall-clock seconds spent in this tier's give-up stage.
    pub stage_time: f64,
}

/// Complete result and industrial diagnostics of a tiered / give-up solve.
#[derive(Clone, Debug)]
pub struct TieredSolveReport {
    /// Solution report projected back to the original model's variables and constraints.
    pub report: SolveReport,
    /// True if the optimistic hard solve succeeded in a single stage with zero released equations.
    pub fast_path: bool,
    /// Per-tier satisfaction and violation diagnostics in ascending priority order (tier 1 first).
    pub tiers: Vec<TierStatus>,
    /// Equations released from hard constraints to violation minimization during recovery.
    pub released_equations: Vec<ReleasedEquation>,
    /// Total number of NLP stages solved.
    pub total_stages: usize,
    /// Total IPM iterations summed across all stages.
    pub total_iterations: usize,
    /// Total wall-clock time across all stages (seconds).
    pub total_time: f64,
    /// Number of automatic numerical domain guards applied.
    pub total_domain_guards: usize,
}

/// Unweighted violation of constraint `c` at value `val`.
fn constraint_violation(c: &Constraint, val: f64) -> f64 {
    if !val.is_finite() {
        return f64::INFINITY;
    }
    let lo_viol = if c.lower.is_finite() {
        (c.lower - val).max(0.0)
    } else {
        0.0
    };
    let hi_viol = if c.upper.is_finite() {
        (val - c.upper).max(0.0)
    } else {
        0.0
    };
    lo_viol.max(hi_viol)
}

/// Evaluate per-tier violation diagnostics on `model` at evaluated constraints `constraints_vals`.
fn evaluate_tiers(
    model: &Model,
    constraints_vals: &[f64],
    tier_rows: &BTreeMap<u32, Vec<usize>>,
    sat_tol: f64,
    stage_stats: &HashMap<u32, (usize, f64)>,
) -> Vec<TierStatus> {
    let mut out = Vec::with_capacity(tier_rows.len());
    for (&tier, rows) in tier_rows {
        let mut l1 = 0.0;
        let mut max_v = 0.0;
        let mut worst: Option<String> = None;
        for &r in rows {
            let c = &model.constraints[EquationId(r as u32)];
            let v = constraint_violation(c, constraints_vals[r]);
            l1 += c.priority_weight * v;
            if v > max_v {
                max_v = v;
                worst = Some(c.origin.label.clone());
            }
        }
        let (stage_iterations, stage_time) = stage_stats.get(&tier).copied().unwrap_or((0, 0.0));
        out.push(TierStatus {
            tier,
            constraints: rows.len(),
            satisfied: max_v <= sat_tol,
            l1_violation: l1,
            max_violation: max_v,
            worst_constraint: if max_v > 0.0 { worst } else { None },
            stage_iterations,
            stage_time,
        });
    }
    out
}

/// Locked state of a previously solved tier or released equation group.
#[derive(Clone, Debug)]
enum GroupLock {
    /// Group was satisfied within tolerance: enforce hard (no slacks).
    Hard,
    /// Group was infeasible: keep elastic slacks and cap total weighted ℓ₁ violation.
    Aggregate { cap: f64 },
    /// Group was infeasible: cap every individual constraint's slacks (`(pos_cap, neg_cap)`).
    PerConstraint { caps: HashMap<usize, (f64, f64)> },
}

/// Per-row treatment when building a stage NLP.
#[derive(Clone, Copy, Debug)]
enum RowAction {
    /// Enforce verbatim as a hard constraint.
    Hard,
    /// Omit from this stage (free to violate while higher-priority groups are solved).
    Omit,
    /// Minimize elastic violation `scale * w_i * (s + 0.5 * quad * s^2)`.
    Minimize { scale: f64, quad: f64 },
    /// Elastic slack participating in aggregate lock group `group_id`.
    LockedAggregate { group_id: usize },
    /// Elastic slack with individual upper bounds `(pos_cap, neg_cap)`.
    LockedIndividual { pos_cap: f64, neg_cap: f64 },
}

/// Copy `src` into a fresh `ModelBuilder` preserving variables `0..nx`, parameters, constants,
/// tables, complementarity, and integers, and mapping all reachable expression nodes.
fn clone_model_skeleton(src: &Model, x_init: &[f64]) -> (ModelBuilder, Vec<Option<ExprId>>) {
    let mut b = ModelBuilder::new();
    for t in &src.tables {
        b.add_table(t.clone());
    }
    for c in src.constants.values() {
        b.constant(c.name.clone(), c.value);
    }
    for param in src.parameters.values() {
        let lo = param.lower.is_finite().then_some(param.lower);
        let hi = param.upper.is_finite().then_some(param.upper);
        let v0 = param.values.scalar().unwrap_or(0.0);
        let pid = b.parameter(param.name.clone(), v0, lo, hi);
        b.set_parameter_values(pid, param.values.clone());
        b.set_parameter_role(pid, param.role);
        b.set_parameter_linear(pid, param.linear);
        if !param.move_blocks.is_empty() {
            b.set_parameter_move_blocks(pid, param.move_blocks.clone());
        }
    }
    for (vid, var) in src.variables.iter() {
        let v0 = x_init
            .get(vid.index())
            .copied()
            .unwrap_or_else(|| var.initial.scalar().unwrap_or(0.0));
        let lo = var.lower.is_finite().then_some(var.lower);
        let hi = var.upper.is_finite().then_some(var.upper);
        let new_id = b.variable(var.name.clone(), v0, lo, hi);
        if !matches!(var.initial, Values::Scalar(_)) {
            b.set_variable_values(new_id, var.initial.clone());
        }
        debug_assert_eq!(new_id, vid);
    }

    let roots: Vec<ExprId> = src
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(src.objectives.values().map(|o| o.expr))
        .collect();
    let reach = src.exprs.reachable(&roots);
    let nodes = src.exprs.nodes();
    let mut mapped: Vec<Option<ExprId>> = vec![None; nodes.len()];
    for (i, &node) in nodes.iter().enumerate() {
        if !reach[i] {
            continue;
        }
        let m = |e: ExprId, mapped: &[Option<ExprId>]| mapped[e.index()].expect("child mapped");
        let e = match node {
            Node::Const(c) => b.num(c),
            Node::Var(v) => b.var(v),
            Node::Param(pid) => b.param(pid),
            Node::Deriv(v) => b.deriv(v),
            Node::Unary(UnaryOp::Neg, a) => {
                let ma = m(a, &mapped);
                b.neg(ma)
            }
            Node::Binary(op, a, c) => {
                let ma = m(a, &mapped);
                let mc = m(c, &mapped);
                b.binary(op, ma, mc)
            }
            Node::Call(f, a) => {
                let ma = m(a, &mapped);
                b.call(f, ma)
            }
            Node::Table1(t, a) => {
                let ma = m(a, &mapped);
                b.table1(t, ma)
            }
            Node::Table2(t, a, c) => {
                let ma = m(a, &mapped);
                let mc = m(c, &mapped);
                b.table2(t, ma, mc)
            }
        };
        mapped[i] = Some(e);
    }

    for comp in &src.complementarity {
        b.complementarity_slot(comp.slot, comp.origin.clone(), comp.elastic);
    }
    for &t in &src.integers {
        b.integer(t);
    }

    (b, mapped)
}

/// Add elastic slack(s) for constraint `c` (`lower <= expr <= upper`):
/// `lower <= expr - s_pos + s_neg <= upper`, `s_pos >= 0`, `s_neg >= 0`.
#[allow(clippy::too_many_arguments)]
fn add_elastic_constraint(
    b: &mut ModelBuilder,
    expr: ExprId,
    c: &Constraint,
    row_idx: usize,
    c_val: f64,
    pos_cap: Option<f64>,
    neg_cap: Option<f64>,
    x_init: &mut Vec<f64>,
) -> Result<(Option<VariableId>, Option<VariableId>), ModelError> {
    let mut adjusted = expr;
    let s_pos = if c.upper.is_finite() {
        let init = if c_val.is_finite() {
            (c_val - c.upper).max(0.0)
        } else {
            0.0
        };
        let v = b.variable(format!("__tier_sp_{row_idx}"), init, Some(0.0), pos_cap);
        x_init.push(init);
        let ve = b.var(v);
        adjusted = b.sub(adjusted, ve);
        Some(v)
    } else {
        None
    };
    let s_neg = if c.lower.is_finite() {
        let init = if c_val.is_finite() {
            (c.lower - c_val).max(0.0)
        } else {
            0.0
        };
        let v = b.variable(format!("__tier_sn_{row_idx}"), init, Some(0.0), neg_cap);
        x_init.push(init);
        let ve = b.var(v);
        adjusted = b.add(adjusted, ve);
        Some(v)
    } else {
        None
    };
    b.constrain(adjusted, c.lower, c.upper, c.origin.clone())?;
    Ok((s_pos, s_neg))
}

/// Build one stage model from explicit per-row [`RowAction`] instructions and aggregate cap table.
#[allow(clippy::too_many_arguments)]
fn build_row_stage_model(
    base: &Model,
    base_c_vals: &[f64],
    x_prev: &[f64],
    row_actions: &[RowAction],
    agg_caps: &[(String, f64)],
    include_original_objective: bool,
    proximal_reg: f64,
) -> Result<(Model, Vec<f64>), ModelError> {
    let (mut b, mapped) = clone_model_skeleton(base, x_prev);
    let get = |e: ExprId| mapped[e.index()].expect("mapped expression");
    let mut stage_x0 = x_prev.to_vec();

    let mut agg_terms: Vec<Vec<(f64, VariableId)>> = vec![Vec::new(); agg_caps.len()];

    for (eq_id, c) in base.constraints.iter() {
        let row_idx = eq_id.index();
        let expr = get(c.expr);
        let c_val = base_c_vals.get(row_idx).copied().unwrap_or(f64::NAN);
        match row_actions[row_idx] {
            RowAction::Hard => {
                b.constrain(expr, c.lower, c.upper, c.origin.clone())?;
            }
            RowAction::Omit => {}
            RowAction::LockedIndividual { pos_cap, neg_cap } => {
                add_elastic_constraint(
                    &mut b,
                    expr,
                    c,
                    row_idx,
                    c_val,
                    pos_cap.is_finite().then_some(pos_cap),
                    neg_cap.is_finite().then_some(neg_cap),
                    &mut stage_x0,
                )?;
            }
            RowAction::LockedAggregate { group_id } => {
                let (sp, sn) = add_elastic_constraint(
                    &mut b,
                    expr,
                    c,
                    row_idx,
                    c_val,
                    None,
                    None,
                    &mut stage_x0,
                )?;
                if let Some(v) = sp {
                    agg_terms[group_id].push((c.priority_weight, v));
                }
                if let Some(v) = sn {
                    agg_terms[group_id].push((c.priority_weight, v));
                }
            }
            RowAction::Minimize { scale, quad } => {
                let (sp, sn) = add_elastic_constraint(
                    &mut b,
                    expr,
                    c,
                    row_idx,
                    c_val,
                    None,
                    None,
                    &mut stage_x0,
                )?;
                let w = scale * c.priority_weight;
                for sv in sp.into_iter().chain(sn) {
                    let s = b.var(sv);
                    let wn = b.num(w);
                    let lin = b.mul(wn, s);
                    let term = if quad > 0.0 {
                        let two = b.num(2.0);
                        let sq = b.pow(s, two);
                        let qn = b.num(0.5 * w * quad);
                        let qterm = b.mul(qn, sq);
                        b.add(lin, qterm)
                    } else {
                        lin
                    };
                    b.objective(
                        term,
                        Sense::Minimize,
                        origin(format!("give-up penalty ({})", c.origin.label), None),
                    );
                }
            }
        }
    }

    for ((label, cap), terms) in agg_caps.iter().zip(agg_terms) {
        if terms.is_empty() {
            continue;
        }
        let mut sum: Option<ExprId> = None;
        for (w, vid) in terms {
            let v = b.var(vid);
            let t = if (w - 1.0).abs() > 0.0 {
                let wn = b.num(w);
                b.mul(wn, v)
            } else {
                v
            };
            sum = Some(match sum {
                None => t,
                Some(acc) => b.add(acc, t),
            });
        }
        if let Some(sum_expr) = sum {
            b.constrain(
                sum_expr,
                f64::NEG_INFINITY,
                *cap,
                origin(label.clone(), Some("TIER")),
            )?;
        }
    }

    if include_original_objective {
        for o in base.objectives.values() {
            b.objective(get(o.expr), o.sense, o.origin.clone());
        }
    } else if proximal_reg > 0.0 {
        // Tiny proximal tie-breaker keeps free variables that do not affect the minimized rows
        // bounded and well conditioned without distorting ℓ₁ slacks.
        let mut reg_sum: Option<ExprId> = None;
        for (vid, var) in base.variables.iter() {
            if var.lower == var.upper {
                continue;
            }
            let xk = x_prev.get(vid.index()).copied().unwrap_or(0.0);
            let v = b.var(vid);
            let c = b.num(xk);
            let d = b.sub(v, c);
            let two = b.num(2.0);
            let sq = b.pow(d, two);
            reg_sum = Some(match reg_sum {
                None => sq,
                Some(acc) => b.add(acc, sq),
            });
        }
        if let Some(s) = reg_sum {
            let eps = b.num(proximal_reg);
            let term = b.mul(eps, s);
            b.objective(
                term,
                Sense::Minimize,
                origin("give-up stage proximal regularization", None),
            );
        }
    }

    Ok((b.finish(), stage_x0))
}

/// Apply a [`GroupLock`] for `rows` into `row_actions` and `agg_caps`.
fn apply_lock(
    rows: &[usize],
    lock: &GroupLock,
    label: String,
    row_actions: &mut [RowAction],
    agg_caps: &mut Vec<(String, f64)>,
) {
    match lock {
        GroupLock::Hard => {
            for &r in rows {
                row_actions[r] = RowAction::Hard;
            }
        }
        GroupLock::Aggregate { cap } => {
            let gid = agg_caps.len();
            agg_caps.push((label, *cap));
            for &r in rows {
                row_actions[r] = RowAction::LockedAggregate { group_id: gid };
            }
        }
        GroupLock::PerConstraint { caps } => {
            for &r in rows {
                let (pos_cap, neg_cap) = caps
                    .get(&r)
                    .copied()
                    .unwrap_or((f64::INFINITY, f64::INFINITY));
                row_actions[r] = RowAction::LockedIndividual { pos_cap, neg_cap };
            }
        }
    }
}

/// Compute a [`GroupLock`] from achieved constraint values `c_now` on `rows`.
fn compute_lock(
    base_model: &Model,
    rows: &[usize],
    c_now: &[f64],
    tier_opts: &TierOptions,
) -> GroupLock {
    let mut weighted_l1 = 0.0;
    let mut max_unweighted = 0.0f64;
    let mut per_caps = HashMap::new();
    for &r in rows {
        let c = &base_model.constraints[EquationId(r as u32)];
        let pos_v = if c.upper.is_finite() {
            (c_now[r] - c.upper).max(0.0)
        } else {
            0.0
        };
        let neg_v = if c.lower.is_finite() {
            (c.lower - c_now[r]).max(0.0)
        } else {
            0.0
        };
        let v = pos_v.max(neg_v);
        weighted_l1 += c.priority_weight * (pos_v + neg_v);
        max_unweighted = max_unweighted.max(v);
        per_caps.insert(
            r,
            (
                pos_v * (1.0 + tier_opts.lock_rel_tol) + tier_opts.lock_abs_tol,
                neg_v * (1.0 + tier_opts.lock_rel_tol) + tier_opts.lock_abs_tol,
            ),
        );
    }
    if max_unweighted <= tier_opts.satisfaction_tol {
        GroupLock::Hard
    } else if tier_opts.lock_per_constraint {
        GroupLock::PerConstraint { caps: per_caps }
    } else {
        GroupLock::Aggregate {
            cap: weighted_l1 * (1.0 + tier_opts.lock_rel_tol) + tier_opts.lock_abs_tol,
        }
    }
}

/// Build a clean copy of `base` with all priority flags stripped (so `solve_from` runs a plain
/// single-stage solve without recursing back into the tiered solver).
fn strip_priorities(base: &Model, x_init: &[f64]) -> Result<Model, ModelError> {
    let (mut b, mapped) = clone_model_skeleton(base, x_init);
    let get = |e: ExprId| mapped[e.index()].expect("mapped");
    for c in base.constraints.values() {
        b.constrain(get(c.expr), c.lower, c.upper, c.origin.clone())?;
    }
    for o in base.objectives.values() {
        b.objective(get(o.expr), o.sense, o.origin.clone());
    }
    Ok(b.finish())
}

/// Solve a stage model, retrying once cold if a warm-started attempt fails.
fn solve_stage(
    stage_model: Model,
    stage_x0: &[f64],
    p: &[f64],
    opts: &SolveOptions,
    warm: bool,
) -> Result<SolveReport, ModelError> {
    let compiled = CompiledModel::new_with_options(stage_model, opts.reduction_options)?;
    let diff = DiffModel::new(compiled);
    let stage_opts = SolveOptions {
        domain_guard: false,
        warm_start_mu: if warm { Some(1e-4) } else { opts.warm_start_mu },
        tier_options: TierOptions {
            auto_release: EquationGiveUpPolicy::Off,
            ..opts.tier_options.clone()
        },
        ..opts.clone()
    };
    let report = solve_from(&diff, stage_x0, p, &stage_opts)?;
    if warm && !report.status.is_success() && !matches!(report.status, SolveStatus::TimeLimit) {
        let cold_opts = SolveOptions {
            domain_guard: false,
            warm_start_mu: None,
            tier_options: TierOptions {
                auto_release: EquationGiveUpPolicy::Off,
                ..opts.tier_options.clone()
            },
            ..opts.clone()
        };
        let retry = solve_from(&diff, stage_x0, p, &cold_opts)?;
        if retry.status.is_success() || retry.primal_infeasibility < report.primal_infeasibility {
            return Ok(retry);
        }
    }
    Ok(report)
}

/// Select the next batch of un-tiered hard equations to release in conflict-directed order under
/// `policy`. Returns an empty vector when no eligible hard equations remain.
fn pick_next_auto_release_batch(
    model: &Model,
    orig_cons: usize,
    already_released: &BTreeSet<usize>,
    c_fail: Option<&[f64]>,
    policy: EquationGiveUpPolicy,
    sat_tol: f64,
) -> Vec<usize> {
    if policy == EquationGiveUpPolicy::Off {
        return Vec::new();
    }

    // Priority buckets (released in order: Bucket 0 first, then 1, then 2):
    //   0: Un-tiered user/control INEQUALITIES
    //   1: Un-tiered user ALGEBRAIC EQUALITIES (when policy >= UserEquations)
    //   2: Un-tiered DYNAMICS equalities (only when policy == AllExceptImmutable)
    // Immutable roles (DomainGuard, Collocation, MoveLimit) are NEVER eligible.
    let mut buckets: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for r in 0..orig_cons {
        if already_released.contains(&r) {
            continue;
        }
        let c = &model.constraints[EquationId(r as u32)];
        if c.is_soft() || c.role.is_immutable() {
            continue;
        }
        match (c.role, c.is_equality()) {
            (ConstraintRole::User | ConstraintRole::ControlLimit, false) => buckets[0].push(r),
            (ConstraintRole::User | ConstraintRole::ControlLimit, true)
                if policy >= EquationGiveUpPolicy::UserEquations =>
            {
                buckets[1].push(r);
            }
            (ConstraintRole::Dynamics, _) if policy == EquationGiveUpPolicy::AllExceptImmutable => {
                buckets[2].push(r);
            }
            _ => {}
        }
    }

    for bucket in buckets {
        if bucket.is_empty() {
            continue;
        }
        // Conflict-directed surgical release: if we have a restoration/failed iterate, release
        // only the violated equations in the highest-priority non-empty bucket first!
        if let Some(vals) = c_fail {
            let violated: Vec<usize> = bucket
                .iter()
                .copied()
                .filter(|&r| {
                    let c = &model.constraints[EquationId(r as u32)];
                    constraint_violation(c, vals[r]) > sat_tol
                })
                .collect();
            if !violated.is_empty() {
                return violated;
            }
        }
        // Fallback when no candidate in this bucket shows violation at the failed iterate:
        // release the last declared equation in this bucket (reverse declaration give-up order).
        if let Some(&last) = bucket.last() {
            return vec![last];
        }
    }
    Vec::new()
}

/// Project a solution vector `x_full` back onto `orig_compiled` and attach released-equation
/// diagnostics.
#[allow(clippy::too_many_arguments)]
fn finalize_report(
    orig_compiled: &CompiledModel,
    orig_vars: usize,
    orig_cons: usize,
    mut raw_report: SolveReport,
    p: &[f64],
    total_iterations: usize,
    total_time: f64,
    total_domain_guards: usize,
    released_equations: Vec<ReleasedEquation>,
    message: String,
) -> Result<SolveReport, ModelError> {
    raw_report.x.truncate(orig_vars);
    raw_report.z_lower.truncate(orig_vars);
    raw_report.z_upper.truncate(orig_vars);
    let obj = orig_compiled.evaluate_objective(&raw_report.x, p)?;
    let cons = orig_compiled.evaluate_constraints(&raw_report.x, p)?;
    raw_report.objective = obj;
    raw_report.constraints = cons;
    raw_report.lambda.resize(orig_cons, 0.0);
    raw_report.iterations = total_iterations;
    raw_report.solve_time = total_time;
    raw_report.domain_guards = total_domain_guards;
    raw_report.released_equations = released_equations;
    raw_report.message = message;
    Ok(raw_report)
}

/// Build final [`ReleasedEquation`] list from recorded `(row_idx, release_step)` entries and
/// final evaluated original constraints.
fn build_released_list(
    model: &Model,
    orig_c: &[f64],
    released_steps: &BTreeMap<usize, usize>,
) -> Vec<ReleasedEquation> {
    let mut out: Vec<ReleasedEquation> = released_steps
        .iter()
        .map(|(&r, &step)| {
            let c = &model.constraints[EquationId(r as u32)];
            ReleasedEquation {
                constraint_index: r,
                label: c.origin.label.clone(),
                tier: c.tier(),
                release_step: step,
                violation: constraint_violation(c, orig_c[r]),
            }
        })
        .collect();
    out.sort_by_key(|e| (e.release_step, e.constraint_index));
    out
}

/// Solve `model` honoring DMC tiered constraint priorities, iterative equation release, and
/// automatic numerical domain protection, starting from the model's stored initial values.
pub fn solve_tiered(
    model: &Model,
    p: &[f64],
    opts: &SolveOptions,
    tier_opts: &TierOptions,
) -> Result<TieredSolveReport, ModelError> {
    solve_tiered_from(model, None, p, opts, tier_opts)
}

/// Like [`solve_tiered`], starting from optional initial point `x0` (original model variable order).
pub fn solve_tiered_from(
    model: &Model,
    x0: Option<&[f64]>,
    p: &[f64],
    opts: &SolveOptions,
    tier_opts: &TierOptions,
) -> Result<TieredSolveReport, ModelError> {
    let started = Instant::now();
    let orig_compiled = CompiledModel::new_with_options(model.clone(), opts.reduction_options)?;
    let orig_vars = model.variables.len();
    let orig_cons = model.constraints.len();
    if let Some(xs) = x0 {
        orig_compiled.check_dims(xs, p)?;
    }

    // Group soft constraint indices by ascending priority tier (1, 2, ...).
    let mut tier_rows: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (eq_id, c) in model.constraints.iter() {
        if let Some(t) = c.tier() {
            tier_rows.entry(t).or_default().push(eq_id.index());
        }
    }

    // No explicit tiers AND auto-release disabled: plain single solve.
    if tier_rows.is_empty() && tier_opts.auto_release == EquationGiveUpPolicy::Off {
        let diff = DiffModel::new(orig_compiled);
        let plain_opts = SolveOptions {
            tier_options: TierOptions {
                auto_release: EquationGiveUpPolicy::Off,
                ..opts.tier_options.clone()
            },
            ..opts.clone()
        };
        let report = match x0 {
            Some(xs) => solve_from(&diff, xs, p, &plain_opts)?,
            None => crate::ipm::solve(&diff, p, &plain_opts)?,
        };
        let iters = report.iterations;
        let guards = report.domain_guards;
        let elapsed = started.elapsed().as_secs_f64();
        return Ok(TieredSolveReport {
            report,
            fast_path: true,
            tiers: Vec::new(),
            released_equations: Vec::new(),
            total_stages: 1,
            total_iterations: iters,
            total_time: elapsed,
            total_domain_guards: guards,
        });
    }

    // Apply standard numerical domain protection ONCE up-front so every give-up stage inherits
    // safe variable bounds and immutable DomainGuard equalities.
    let (base_model, base_x0, total_domain_guards) =
        if opts.domain_guard && needs_domain_guard(model, Some(p), &opts.domain_guard_options) {
            let pm = protect_domains(model, x0, Some(p), &opts.domain_guard_options);
            let ng = pm.guards.len();
            (pm.model, pm.initial_x, ng)
        } else {
            let init = match x0 {
                Some(xs) => xs.to_vec(),
                None => model
                    .variables
                    .values()
                    .map(|v| v.initial.scalar().unwrap_or(0.0))
                    .collect(),
            };
            (model.clone(), init, 0)
        };
    let base_compiled =
        CompiledModel::new_with_options(base_model.clone(), opts.reduction_options)?;
    let base_nx = base_model.variables.len();
    let base_mc = base_model.constraints.len();

    let mut total_stages = 0usize;
    let mut total_iterations = 0usize;
    let mut stage_stats: HashMap<u32, (usize, f64)> = HashMap::new();
    let mut released_steps: BTreeMap<usize, usize> = BTreeMap::new();

    // ---- Strategy: ExactPenalty (single augmented NLP solve, when explicit tiers exist) -------
    if tier_opts.strategy == TierStrategy::ExactPenalty && !tier_rows.is_empty() {
        let tier_list: Vec<u32> = tier_rows.keys().copied().collect();
        let n_tiers = tier_list.len();
        let base_c = base_compiled
            .evaluate_constraints(&base_x0, p)
            .unwrap_or_else(|_| vec![f64::NAN; base_mc]);
        let mut row_actions = vec![RowAction::Hard; base_mc];
        for (idx, &tier) in tier_list.iter().enumerate() {
            let exp = (n_tiers - 1 - idx) as i32;
            let scale = tier_opts.penalty_base * tier_opts.penalty_ratio.powi(exp);
            for &r in &tier_rows[&tier] {
                row_actions[r] = RowAction::Minimize {
                    scale,
                    quad: tier_opts.quadratic_tiebreak,
                };
            }
        }
        let (stage_model, stage_x0) =
            build_row_stage_model(&base_model, &base_c, &base_x0, &row_actions, &[], true, 0.0)?;
        let st = Instant::now();
        let rep = solve_stage(stage_model, &stage_x0, p, opts, false)?;
        let dt = st.elapsed().as_secs_f64();
        total_stages = 1;
        total_iterations = rep.iterations;
        if rep.status.is_success() || tier_opts.auto_release == EquationGiveUpPolicy::Off {
            let x_orig = rep.x[..orig_vars].to_vec();
            let orig_c = orig_compiled.evaluate_constraints(&x_orig, p)?;
            let tiers = evaluate_tiers(
                model,
                &orig_c,
                &tier_rows,
                tier_opts.satisfaction_tol,
                &stage_stats,
            );
            for (&tier, rows) in &tier_rows {
                for &r in rows {
                    let c = &model.constraints[EquationId(r as u32)];
                    if constraint_violation(c, orig_c[r]) > tier_opts.satisfaction_tol {
                        released_steps.insert(r, tier as usize);
                    }
                }
            }
            let released = build_released_list(model, &orig_c, &released_steps);
            let n_sat = tiers.iter().filter(|t| t.satisfied).count();
            let msg = format!(
                "exact-penalty tiered solve: {n_sat}/{} tiers satisfied ({total_iterations} iterations, {dt:.4}s)",
                tiers.len()
            );
            let final_rep = finalize_report(
                &orig_compiled,
                orig_vars,
                orig_cons,
                rep,
                p,
                total_iterations,
                started.elapsed().as_secs_f64(),
                total_domain_guards,
                released.clone(),
                msg,
            )?;
            return Ok(TieredSolveReport {
                report: final_rep,
                fast_path: false,
                tiers,
                released_equations: released,
                total_stages,
                total_iterations,
                total_time: started.elapsed().as_secs_f64(),
                total_domain_guards,
            });
        }
    }

    // ---- Step 0: Fast Optimistic Nominal Solve (Auto / IterativeRelease) ----------------------
    let mut last_failed_x = base_x0.clone();
    let mut last_failed_report: Option<SolveReport> = None;

    if matches!(
        tier_opts.strategy,
        TierStrategy::Auto | TierStrategy::IterativeRelease
    ) {
        let hard_model = strip_priorities(&base_model, &base_x0)?;
        total_stages += 1;
        let rep = solve_stage(hard_model, &base_x0, p, opts, false)?;
        total_iterations += rep.iterations;
        if rep.status.is_success() {
            let x_orig = rep.x[..orig_vars].to_vec();
            let orig_c = orig_compiled.evaluate_constraints(&x_orig, p)?;
            let tiers = evaluate_tiers(
                model,
                &orig_c,
                &tier_rows,
                tier_opts.satisfaction_tol,
                &stage_stats,
            );
            if tiers.iter().all(|t| t.satisfied) {
                let elapsed = started.elapsed().as_secs_f64();
                let msg = if tiers.is_empty() {
                    rep.message.clone()
                } else {
                    format!(
                        "all {} priority tier(s) satisfied on nominal fast path ({total_iterations} iterations)",
                        tiers.len()
                    )
                };
                let final_rep = finalize_report(
                    &orig_compiled,
                    orig_vars,
                    orig_cons,
                    rep,
                    p,
                    total_iterations,
                    elapsed,
                    total_domain_guards,
                    Vec::new(),
                    msg,
                )?;
                return Ok(TieredSolveReport {
                    report: final_rep,
                    fast_path: true,
                    tiers,
                    released_equations: Vec::new(),
                    total_stages,
                    total_iterations,
                    total_time: elapsed,
                    total_domain_guards,
                });
            }
        }
        if rep.x.len() >= base_nx {
            last_failed_x = rep.x[..base_nx].to_vec();
        }
        last_failed_report = Some(rep);
    }

    let tier_list: Vec<u32> = tier_rows.keys().copied().collect();
    let mut locks: BTreeMap<u32, GroupLock> = BTreeMap::new();
    let mut auto_released_set: BTreeSet<usize> = BTreeSet::new();
    let mut auto_released_batches: Vec<(usize, Vec<usize>, GroupLock)> = Vec::new();
    let mut current_x = base_x0.clone();
    let mut last_good_report: Option<SolveReport> = None;
    let mut release_step_counter = 0usize;

    // ---- Phase 1: Explicit Priority Tiers -----------------------------------------------------
    // Under Auto / IterativeRelease: iteratively release from LOWEST priority tier upward
    // (`T_L`, then `T_{L-1}`, ..., `T_1`) so we keep every higher feasible tier strictly hard
    // without wasting stages on tiers that already have 0 violation!
    // Under Lexicographic: always cascade bottom-up from `T_1` to `T_L`.
    let mut explicit_tiers_feasible = false;

    if !tier_list.is_empty() && tier_opts.strategy != TierStrategy::Lexicographic {
        let mut found_cut: Option<usize> = None;
        for cut_idx in (0..tier_list.len()).rev() {
            release_step_counter += 1;
            let cut_tier = tier_list[cut_idx];
            let base_c = base_compiled
                .evaluate_constraints(&current_x, p)
                .unwrap_or_else(|_| vec![f64::NAN; base_mc]);
            let mut row_actions = vec![RowAction::Hard; base_mc];
            for (idx, &t) in tier_list.iter().enumerate() {
                let action = if idx < cut_idx {
                    RowAction::Hard
                } else if idx == cut_idx {
                    RowAction::Minimize {
                        scale: 1.0,
                        quad: tier_opts.quadratic_tiebreak,
                    }
                } else {
                    RowAction::Omit
                };
                for &r in &tier_rows[&t] {
                    row_actions[r] = action;
                }
            }
            let (stage_model, stage_x0) = build_row_stage_model(
                &base_model,
                &base_c,
                &current_x,
                &row_actions,
                &[],
                false,
                tier_opts.proximal_reg,
            )?;
            let st = Instant::now();
            let rep = solve_stage(stage_model, &stage_x0, p, opts, false)?;
            let dt = st.elapsed().as_secs_f64();
            total_stages += 1;
            total_iterations += rep.iterations;
            stage_stats.insert(cut_tier, (rep.iterations, dt));

            if rep.status.is_success() {
                current_x = rep.x[..base_nx].to_vec();
                let c_now = base_compiled.evaluate_constraints(&current_x, p)?;
                // All higher tiers `0..cut_idx` were proven hard-feasible (0 violation)!
                for &t in &tier_list[..cut_idx] {
                    locks.insert(t, GroupLock::Hard);
                }
                let cut_rows = &tier_rows[&cut_tier];
                let lock = compute_lock(&base_model, cut_rows, &c_now, tier_opts);
                if !matches!(lock, GroupLock::Hard) {
                    for &r in cut_rows {
                        let c = &base_model.constraints[EquationId(r as u32)];
                        if constraint_violation(c, c_now[r]) > tier_opts.satisfaction_tol {
                            released_steps.insert(r, release_step_counter);
                        }
                    }
                }
                locks.insert(cut_tier, lock);
                last_good_report = Some(rep);
                found_cut = Some(cut_idx);
                explicit_tiers_feasible = true;
                break;
            } else {
                if rep.x.len() >= base_nx {
                    last_failed_x = rep.x[..base_nx].to_vec();
                }
                last_failed_report = Some(rep);
            }
        }

        // Now solve any lower tiers `cut_idx + 1 .. tier_list.len()` in priority order, locked
        // under `0..=cut_idx`.
        if let Some(cut_idx) = found_cut {
            for (offset, &active_tier) in tier_list[cut_idx + 1..].iter().enumerate() {
                let active_idx = cut_idx + 1 + offset;
                let base_c = base_compiled
                    .evaluate_constraints(&current_x, p)
                    .unwrap_or_else(|_| vec![f64::NAN; base_mc]);
                let mut row_actions = vec![RowAction::Hard; base_mc];
                let mut agg_caps = Vec::new();
                for &t in &tier_list {
                    if t < active_tier {
                        apply_lock(
                            &tier_rows[&t],
                            locks.get(&t).expect("locked"),
                            format!("tier {t} violation lock"),
                            &mut row_actions,
                            &mut agg_caps,
                        );
                    } else if t == active_tier {
                        for &r in &tier_rows[&t] {
                            row_actions[r] = RowAction::Minimize {
                                scale: 1.0,
                                quad: tier_opts.quadratic_tiebreak,
                            };
                        }
                    } else {
                        for &r in &tier_rows[&t] {
                            row_actions[r] = RowAction::Omit;
                        }
                    }
                }
                let (stage_model, stage_x0) = build_row_stage_model(
                    &base_model,
                    &base_c,
                    &current_x,
                    &row_actions,
                    &agg_caps,
                    false,
                    tier_opts.proximal_reg,
                )?;
                let st = Instant::now();
                let rep =
                    solve_stage(stage_model, &stage_x0, p, opts, tier_opts.warm_start_stages)?;
                let dt = st.elapsed().as_secs_f64();
                total_stages += 1;
                total_iterations += rep.iterations;
                stage_stats.insert(active_tier, (rep.iterations, dt));

                if rep.status.is_success() {
                    current_x = rep.x[..base_nx].to_vec();
                    last_good_report = Some(rep);
                }
                let c_now = base_compiled.evaluate_constraints(&current_x, p)?;
                let rows = &tier_rows[&active_tier];
                let lock = compute_lock(&base_model, rows, &c_now, tier_opts);
                if !matches!(lock, GroupLock::Hard) {
                    let step_num = tier_list.len() - active_idx;
                    for &r in rows {
                        let c = &base_model.constraints[EquationId(r as u32)];
                        if constraint_violation(c, c_now[r]) > tier_opts.satisfaction_tol {
                            released_steps.entry(r).or_insert(step_num);
                        }
                    }
                }
                locks.insert(active_tier, lock);
            }
        }
    }

    // ---- Phase 2: Automatic Conflict-Directed Iterative Release of Un-Tiered Hard Equations ---
    // Triggered if:
    //   - `tier_list` was empty (all equations un-tiered) and Step 0 failed, OR
    //   - releasing ALL explicit tiers in Phase 1 STILL failed (an un-tiered hard equation is
    //     infeasible!),
    // AND `tier_opts.auto_release != EquationGiveUpPolicy::Off`.
    let need_auto_release = !explicit_tiers_feasible
        && (tier_list.is_empty() || tier_opts.strategy != TierStrategy::Lexicographic)
        && tier_opts.auto_release != EquationGiveUpPolicy::Off;

    if need_auto_release {
        let mut recovered = false;
        for _ in 0..tier_opts.max_auto_release_steps {
            let c_fail = base_compiled.evaluate_constraints(&last_failed_x, p).ok();
            let batch = pick_next_auto_release_batch(
                model,
                orig_cons,
                &auto_released_set,
                c_fail.as_deref(),
                tier_opts.auto_release,
                tier_opts.satisfaction_tol,
            );
            if batch.is_empty() {
                break;
            }
            release_step_counter += 1;
            for &r in &batch {
                auto_released_set.insert(r);
                released_steps.insert(r, release_step_counter);
            }

            let base_c = base_compiled
                .evaluate_constraints(&current_x, p)
                .unwrap_or_else(|_| vec![f64::NAN; base_mc]);
            let mut row_actions = vec![RowAction::Hard; base_mc];
            // Omit explicit tiers while recovering hard-equation feasibility.
            for rows in tier_rows.values() {
                for &r in rows {
                    row_actions[r] = RowAction::Omit;
                }
            }
            // Move all auto-released equations from hard constraints to violation minimization.
            for &r in &auto_released_set {
                row_actions[r] = RowAction::Minimize {
                    scale: 1.0,
                    quad: tier_opts.quadratic_tiebreak,
                };
            }

            let (stage_model, stage_x0) = build_row_stage_model(
                &base_model,
                &base_c,
                &current_x,
                &row_actions,
                &[],
                false,
                tier_opts.proximal_reg,
            )?;
            let rep = solve_stage(stage_model, &stage_x0, p, opts, false)?;
            total_stages += 1;
            total_iterations += rep.iterations;

            if rep.status.is_success() {
                current_x = rep.x[..base_nx].to_vec();
                let c_now = base_compiled.evaluate_constraints(&current_x, p)?;
                // Re-harden any candidate equation that is actually satisfied at the recovered
                // point so only genuinely conflicting equations remain relaxed in the final stage.
                let mut genuinely_released = Vec::new();
                for &r in &auto_released_set {
                    let c = &base_model.constraints[EquationId(r as u32)];
                    if constraint_violation(c, c_now[r]) > tier_opts.satisfaction_tol {
                        genuinely_released.push(r);
                    } else {
                        released_steps.remove(&r);
                    }
                }
                if !genuinely_released.is_empty() {
                    let lock = compute_lock(&base_model, &genuinely_released, &c_now, tier_opts);
                    auto_released_batches.push((release_step_counter, genuinely_released, lock));
                }
                last_good_report = Some(rep);
                recovered = true;
                break;
            } else {
                if rep.x.len() >= base_nx {
                    last_failed_x = rep.x[..base_nx].to_vec();
                }
                last_failed_report = Some(rep);
            }
        }

        // If we recovered hard feasibility AND the model also had explicit tiers, now solve those
        // explicit tiers in strict priority order subject to the locked auto-released equations!
        if recovered && !tier_list.is_empty() {
            for &active_tier in &tier_list {
                let base_c = base_compiled
                    .evaluate_constraints(&current_x, p)
                    .unwrap_or_else(|_| vec![f64::NAN; base_mc]);
                let mut row_actions = vec![RowAction::Hard; base_mc];
                let mut agg_caps = Vec::new();
                for (step_id, rows, lock) in &auto_released_batches {
                    apply_lock(
                        rows,
                        lock,
                        format!("auto-released step {step_id} lock"),
                        &mut row_actions,
                        &mut agg_caps,
                    );
                }
                for &t in &tier_list {
                    if t < active_tier {
                        apply_lock(
                            &tier_rows[&t],
                            locks.get(&t).expect("locked"),
                            format!("tier {t} violation lock"),
                            &mut row_actions,
                            &mut agg_caps,
                        );
                    } else if t == active_tier {
                        for &r in &tier_rows[&t] {
                            row_actions[r] = RowAction::Minimize {
                                scale: 1.0,
                                quad: tier_opts.quadratic_tiebreak,
                            };
                        }
                    } else {
                        for &r in &tier_rows[&t] {
                            row_actions[r] = RowAction::Omit;
                        }
                    }
                }
                let (stage_model, stage_x0) = build_row_stage_model(
                    &base_model,
                    &base_c,
                    &current_x,
                    &row_actions,
                    &agg_caps,
                    false,
                    tier_opts.proximal_reg,
                )?;
                let st = Instant::now();
                let rep =
                    solve_stage(stage_model, &stage_x0, p, opts, tier_opts.warm_start_stages)?;
                let dt = st.elapsed().as_secs_f64();
                total_stages += 1;
                total_iterations += rep.iterations;
                stage_stats.insert(active_tier, (rep.iterations, dt));
                if rep.status.is_success() {
                    current_x = rep.x[..base_nx].to_vec();
                    last_good_report = Some(rep);
                }
                let c_now = base_compiled.evaluate_constraints(&current_x, p)?;
                let rows = &tier_rows[&active_tier];
                let lock = compute_lock(&base_model, rows, &c_now, tier_opts);
                if !matches!(lock, GroupLock::Hard) {
                    release_step_counter += 1;
                    for &r in rows {
                        let c = &base_model.constraints[EquationId(r as u32)];
                        if constraint_violation(c, c_now[r]) > tier_opts.satisfaction_tol {
                            released_steps.insert(r, release_step_counter);
                        }
                    }
                }
                locks.insert(active_tier, lock);
            }
        }
    }

    // ---- Bottom-up Lexicographic Cascade (when TierStrategy::Lexicographic was selected) ------
    if !tier_list.is_empty() && tier_opts.strategy == TierStrategy::Lexicographic {
        for (stage_idx, &active_tier) in tier_list.iter().enumerate() {
            let base_c = base_compiled
                .evaluate_constraints(&current_x, p)
                .unwrap_or_else(|_| vec![f64::NAN; base_mc]);
            let mut row_actions = vec![RowAction::Hard; base_mc];
            let mut agg_caps = Vec::new();
            for &t in &tier_list {
                if t < active_tier {
                    apply_lock(
                        &tier_rows[&t],
                        locks.get(&t).expect("locked"),
                        format!("tier {t} violation lock"),
                        &mut row_actions,
                        &mut agg_caps,
                    );
                } else if t == active_tier {
                    for &r in &tier_rows[&t] {
                        row_actions[r] = RowAction::Minimize {
                            scale: 1.0,
                            quad: tier_opts.quadratic_tiebreak,
                        };
                    }
                } else {
                    for &r in &tier_rows[&t] {
                        row_actions[r] = RowAction::Omit;
                    }
                }
            }
            let (stage_model, stage_x0) = build_row_stage_model(
                &base_model,
                &base_c,
                &current_x,
                &row_actions,
                &agg_caps,
                false,
                tier_opts.proximal_reg,
            )?;
            let st = Instant::now();
            let warm = tier_opts.warm_start_stages && stage_idx > 0;
            let rep = solve_stage(stage_model, &stage_x0, p, opts, warm)?;
            let dt = st.elapsed().as_secs_f64();
            total_stages += 1;
            total_iterations += rep.iterations;
            stage_stats.insert(active_tier, (rep.iterations, dt));

            if rep.status.is_success() || last_good_report.is_none() {
                current_x = rep.x[..base_nx].to_vec();
                if rep.status.is_success() {
                    last_good_report = Some(rep);
                }
            }
            let c_now = base_compiled.evaluate_constraints(&current_x, p)?;
            let rows = &tier_rows[&active_tier];
            let lock = compute_lock(&base_model, rows, &c_now, tier_opts);
            if !matches!(lock, GroupLock::Hard) {
                release_step_counter += 1;
                for &r in rows {
                    let c = &base_model.constraints[EquationId(r as u32)];
                    if constraint_violation(c, c_now[r]) > tier_opts.satisfaction_tol {
                        released_steps.insert(r, release_step_counter);
                    }
                }
            }
            locks.insert(active_tier, lock);
        }
    }

    // ---- Final Stage: Optimize Original Objective Subject to All Locked Tiers & Equations -----
    let final_raw = match last_good_report {
        Some(good) if !base_model.objectives.is_empty() => {
            let base_c = base_compiled
                .evaluate_constraints(&current_x, p)
                .unwrap_or_else(|_| vec![f64::NAN; base_mc]);
            let mut row_actions = vec![RowAction::Hard; base_mc];
            let mut agg_caps = Vec::new();
            for (step_id, rows, lock) in &auto_released_batches {
                apply_lock(
                    rows,
                    lock,
                    format!("auto-released step {step_id} lock"),
                    &mut row_actions,
                    &mut agg_caps,
                );
            }
            for &t in &tier_list {
                if let Some(lock) = locks.get(&t) {
                    apply_lock(
                        &tier_rows[&t],
                        lock,
                        format!("tier {t} violation lock"),
                        &mut row_actions,
                        &mut agg_caps,
                    );
                }
            }
            let (stage_model, stage_x0) = build_row_stage_model(
                &base_model,
                &base_c,
                &current_x,
                &row_actions,
                &agg_caps,
                true,
                0.0,
            )?;
            total_stages += 1;
            let rep = solve_stage(stage_model, &stage_x0, p, opts, tier_opts.warm_start_stages)?;
            total_iterations += rep.iterations;
            if rep.status.is_success() {
                rep
            } else {
                // Safe industrial fallback: return the verified minimum-violation feasible point.
                good
            }
        }
        Some(good) => good,
        None => {
            if let Some(failed) = last_failed_report {
                failed
            } else {
                let hard_model = strip_priorities(&base_model, &current_x)?;
                solve_stage(hard_model, &current_x, p, opts, false)?
            }
        }
    };

    let x_orig = final_raw.x[..orig_vars].to_vec();
    let orig_c = orig_compiled.evaluate_constraints(&x_orig, p)?;
    let tiers = evaluate_tiers(
        model,
        &orig_c,
        &tier_rows,
        tier_opts.satisfaction_tol,
        &stage_stats,
    );
    let released = build_released_list(model, &orig_c, &released_steps);
    let n_sat = tiers.iter().filter(|t| t.satisfied).count();
    let elapsed = started.elapsed().as_secs_f64();
    let msg = if !auto_released_set.is_empty() {
        format!(
            "iterative give-up recovery: released {} equation(s) across {total_stages} stages ({total_iterations} total iterations)",
            released.len()
        )
    } else {
        format!(
            "give-up order: {n_sat}/{} tier(s) satisfied, {} equation(s) relaxed across {total_stages} stages ({total_iterations} total iterations)",
            tiers.len(),
            released.len()
        )
    };
    let report = finalize_report(
        &orig_compiled,
        orig_vars,
        orig_cons,
        final_raw,
        p,
        total_iterations,
        elapsed,
        total_domain_guards,
        released.clone(),
        msg,
    )?;

    Ok(TieredSolveReport {
        report,
        fast_path: false,
        tiers,
        released_equations: released,
        total_stages,
        total_iterations,
        total_time: elapsed,
        total_domain_guards,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_tier_conflict_respects_strict_give_up_order() {
        let mut b = ModelBuilder::new();
        let u = b.variable("u", 5.0, Some(0.0), Some(10.0));
        let ue = b.var(u);
        let four = b.num(4.0);
        let six = b.num(6.0);
        let nine = b.num(9.0);
        let two = b.num(2.0);
        b.less_equal_tiered(ue, four, 1, 1.0, origin("safety u <= 4", None));
        b.greater_equal_tiered(ue, six, 2, 1.0, origin("quality u >= 6", None));
        b.greater_equal_tiered(ue, nine, 3, 1.0, origin("econ u >= 9", None));
        let d = b.sub(ue, two);
        let obj = b.mul(d, d);
        b.objective(obj, Sense::Minimize, origin("tracking", None));
        let m = b.finish();

        let res = solve_tiered(&m, &[], &SolveOptions::default(), &TierOptions::default()).unwrap();
        assert!(res.report.status.is_success(), "{}", res.report.message);
        assert!(!res.fast_path);
        assert!(
            (res.report.x[0] - 4.0).abs() < 1e-4,
            "x = {:?}",
            res.report.x
        );
        assert_eq!(res.tiers.len(), 3);
        assert!(
            res.tiers[0].satisfied,
            "tier 1 must be satisfied: {:?}",
            res.tiers[0]
        );
        assert!((res.tiers[1].max_violation - 2.0).abs() < 1e-4);
        assert!((res.tiers[2].max_violation - 5.0).abs() < 1e-4);
        assert_eq!(res.released_equations.len(), 2);
    }

    #[test]
    fn feasible_tiered_problem_takes_single_stage_fast_path() {
        let mut b = ModelBuilder::new();
        let u = b.variable("u", 0.0, Some(0.0), Some(10.0));
        let ue = b.var(u);
        let three = b.num(3.0);
        let seven = b.num(7.0);
        let five = b.num(5.0);
        b.greater_equal_tiered(ue, three, 1, 1.0, origin("tier1 u >= 3", None));
        b.less_equal_tiered(ue, seven, 2, 1.0, origin("tier2 u <= 7", None));
        let d = b.sub(ue, five);
        let obj = b.mul(d, d);
        b.objective(obj, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let res = solve_tiered(&m, &[], &SolveOptions::default(), &TierOptions::default()).unwrap();
        assert!(res.report.status.is_success());
        assert!(res.fast_path, "should succeed on 1-stage fast path");
        assert_eq!(res.total_stages, 1);
        assert!(res.released_equations.is_empty());
        assert!((res.report.x[0] - 5.0).abs() < 1e-5);
        assert!(res.tiers.iter().all(|t| t.satisfied));
    }

    #[test]
    fn infeasible_tier1_still_produces_minimum_violation_solution() {
        let mut b = ModelBuilder::new();
        let u = b.variable("u", 1.0, Some(0.0), Some(2.0));
        let ue = b.var(u);
        let five = b.num(5.0);
        let three = b.num(3.0);
        b.greater_equal_tiered(ue, five, 1, 1.0, origin("tier1 u >= 5", None));
        b.greater_equal_tiered(ue, three, 2, 1.0, origin("tier2 u >= 3", None));
        b.objective(ue, Sense::Minimize, origin("min u", None));
        let m = b.finish();

        let res = solve_tiered(&m, &[], &SolveOptions::default(), &TierOptions::default()).unwrap();
        assert!(res.report.status.is_success(), "{}", res.report.message);
        assert!(
            (res.report.x[0] - 2.0).abs() < 1e-4,
            "x = {:?}",
            res.report.x
        );
        assert!(!res.tiers[0].satisfied);
        assert!((res.tiers[0].max_violation - 3.0).abs() < 1e-4);
    }

    #[test]
    fn auto_release_recovers_infeasible_untiered_equations_surgically() {
        // Un-tiered model: x in [0, 10], y in [0, 10]
        //   eq 0 (feasible):   x + y <= 12
        //   eq 1 (infeasible): x >= 15   (conflicts with x <= 10!)
        //   objective: minimize (x - 8)^2 + (y - 3)^2
        // Without auto_release: LocallyInfeasible!
        // With auto_release = Inequalities: releases ONLY eq 1 (x >= 15 -> x = 10, viol = 5),
        // keeps eq 0 (x + y <= 12) strictly hard (forcing y = 2 instead of 3)!
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 5.0, Some(0.0), Some(10.0));
        let y = b.variable("y", 5.0, Some(0.0), Some(10.0));
        let (xe, ye) = (b.var(x), b.var(y));
        let sum = b.add(xe, ye);
        let twelve = b.num(12.0);
        let fifteen = b.num(15.0);
        b.less_equal(sum, twelve, origin("x + y <= 12", None));
        b.greater_equal(xe, fifteen, origin("x >= 15", None));
        let eight = b.num(8.0);
        let three = b.num(3.0);
        let dx = b.sub(xe, eight);
        let dy = b.sub(ye, three);
        let fx = b.mul(dx, dx);
        let fy = b.mul(dy, dy);
        let f = b.add(fx, fy);
        b.objective(f, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        // Plain solve without auto_release fails with LocallyInfeasible.
        let r_plain =
            solve_tiered(&m, &[], &SolveOptions::default(), &TierOptions::default()).unwrap();
        assert_eq!(r_plain.report.status, SolveStatus::LocallyInfeasible);

        // With auto_release = Inequalities, eq 1 is released while eq 0 stays strictly hard!
        let tier_opts = TierOptions {
            auto_release: EquationGiveUpPolicy::Inequalities,
            ..TierOptions::default()
        };
        let res = solve_tiered(&m, &[], &SolveOptions::default(), &tier_opts).unwrap();
        assert!(res.report.status.is_success(), "{}", res.report.message);
        assert!(
            (res.report.x[0] - 10.0).abs() < 1e-4,
            "x = {:?}",
            res.report.x
        );
        assert!(
            (res.report.x[1] - 2.0).abs() < 1e-4,
            "y = {:?}",
            res.report.x
        );
        assert_eq!(res.released_equations.len(), 1);
        assert_eq!(res.released_equations[0].label, "x >= 15");
        assert!((res.released_equations[0].violation - 5.0).abs() < 1e-4);
    }
}
