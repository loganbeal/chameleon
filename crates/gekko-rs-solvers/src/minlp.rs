//! Integer variables by nonlinear branch and bound (ADR-0017, docs/numerical/minlp.md).
//!
//! Every node is the continuous relaxation of the model with tightened bounds on the integer
//! variables, solved by the filter method ([`crate::solve_from`]). A node whose relaxed answer
//! has every integer variable within `integer_tol` of a whole number is fixed there and solved
//! once more: that answer is a candidate incumbent. Otherwise the most fractional variable `x_j`
//! is branched into `x_j ≤ ⌊x_j⌋` and `x_j ≥ ⌈x_j⌉`; the search is depth first, nearest
//! rounding first, so an incumbent is found early, and a node whose relaxed objective cannot
//! beat the incumbent by more than the gap is pruned.
//!
//! The relaxation of a nonconvex model has local optima, so its objective is not a valid bound
//! in general: the result is a local MINLP answer, never claimed as a global optimum. Because
//! the whole search follows the root relaxation, the root is solved from several starting
//! points (the user's, the middle of the box and seeded points in it, A-50) and the search
//! starts from the best of them; on a convex relaxation every start reaches the same optimum
//! and the user's start is kept. The
//! relaxation is never returned as the answer (SPEC §13.4); only `relax = true`
//! (`minlp_as_nlp 1`, chosen by the user) solves it, and the report says so.
//!
//! References: R. J. Dakin, "A tree-search algorithm for mixed integer programming problems",
//! The Computer Journal 8 (1965); O. K. Gupta and A. Ravindran, "Branch and bound experiments
//! in convex nonlinear integer programming", Management Science 31 (1985); S. Leyffer,
//! "Integrating SQP and branch-and-bound for mixed integer nonlinear programming",
//! Computational Optimization and Applications 18 (2001).

use crate::{solve_from, SolveOptions, SolveReport, SolveStatus};
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::ids::{EquationId, Id, VariableId};
use gekko_rs_core::model::PinTarget;
use gekko_rs_core::{CompiledModel, ModelError};
use std::time::Instant;

/// Options of the search (GEKKO's APOPT `minlp_*` solver options; contracts A-39).
#[derive(Clone, Debug, PartialEq)]
pub struct MinlpOptions {
    /// Most nodes (NLP relaxations) to solve (`minlp_maximum_iterations`; default 10 000).
    pub max_nodes: usize,
    /// Most nodes to solve after the first integer solution (`minlp_max_iter_with_int_sol`;
    /// default: no extra limit).
    pub max_nodes_with_incumbent: usize,
    /// Largest distance from a whole number that counts as integer (`minlp_integer_tol`;
    /// default 1e-3, measured on APOPT, A-39).
    pub integer_tol: f64,
    /// A node is pruned when its relaxed objective is above `incumbent − gap_tol ·
    /// max(1, |incumbent|)` (`minlp_gap_tol`; default 1e-6, a nearly exhaustive search).
    pub gap_tol: f64,
    /// Solve the continuous relaxation only (`minlp_as_nlp 1`); the report says so.
    pub relax: bool,
    /// Which open node to solve next (`minlp_branch_method`; default depth first).
    pub branch: BranchMethod,
    /// Iteration limit of each NLP (`nlp_maximum_iterations`); `None` keeps `SolveOptions`'.
    pub nlp_max_iter: Option<usize>,
    /// Starting points of the root relaxation (A-50): the user's start, then the middle of the
    /// variable bounds, then seeded points in them. The search starts from the best converged
    /// root; another start replaces the user's only when it is better by more than the gap.
    /// 1 solves the root from the user's start alone. Default 4.
    pub root_starts: usize,
    /// Starting points of every later relaxation and integer-fixed solve once the model has
    /// shown itself nonconvex (two different root optima, or a node relaxation below its
    /// parent's): the parent's point, the middle of the node's bounds, then seeded points
    /// (A-50). 1 turns this off. Default 2.
    pub node_starts: usize,
}

/// Node selection (APOPT's `minlp_branch_method` 1–4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BranchMethod {
    /// 1: the newest node, nearer rounding first (dives to an integer solution).
    #[default]
    DepthFirst,
    /// 2: the oldest node.
    BreadthFirst,
    /// 3: the node whose parent has the lowest relaxed objective.
    LowestLeaf,
    /// 4: the node whose parent has the highest relaxed objective.
    HighestLeaf,
}

impl Default for MinlpOptions {
    fn default() -> Self {
        MinlpOptions {
            max_nodes: 10_000,
            max_nodes_with_incumbent: usize::MAX,
            integer_tol: 1e-3,
            gap_tol: 1e-6,
            relax: false,
            branch: BranchMethod::DepthFirst,
            nlp_max_iter: None,
            root_starts: 4,
            node_starts: 2,
        }
    }
}

/// Why the search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinlpStop {
    /// Every node was solved or pruned.
    Finished,
    /// `max_nodes` reached.
    NodeLimit,
    /// `max_nodes_with_incumbent` reached after the first integer solution.
    IncumbentNodeLimit,
    /// The time budget (`SolveOptions::max_time`) ran out.
    TimeLimit,
    /// `relax`: the continuous relaxation was solved instead (the user's choice).
    Relaxed,
    /// The model has no free integer variable.
    NoIntegers,
}

impl MinlpStop {
    /// Short name for reports.
    pub fn name(self) -> &'static str {
        match self {
            MinlpStop::Finished => "finished",
            MinlpStop::NodeLimit => "node_limit",
            MinlpStop::IncumbentNodeLimit => "node_limit_with_integer_solution",
            MinlpStop::TimeLimit => "time_limit",
            MinlpStop::Relaxed => "relaxed",
            MinlpStop::NoIntegers => "no_integers",
        }
    }
}

/// Diagnostics of the search.
#[derive(Clone, Debug, PartialEq)]
pub struct MinlpStats {
    /// Nodes whose relaxation was solved.
    pub nodes: usize,
    /// NLP solves in all (relaxations and integer-fixed solves).
    pub nlp_solves: usize,
    /// Nodes whose relaxation failed for a reason other than infeasibility (pruned, so the
    /// search is not exhaustive when this is not 0).
    pub unresolved: usize,
    /// Objective of the best integer solution.
    pub incumbent: Option<f64>,
    /// Smallest relaxed objective among the nodes still open when the search ended (the
    /// incumbent when none is open). A bound only for a convex relaxation.
    pub best_bound: f64,
    /// Why the search ended.
    pub stop: MinlpStop,
    /// Integer variables (model indices) the search branched on.
    pub integers: Vec<usize>,
}

/// Rows that no free variable reaches once integer variables are fixed (GEKKO's abs3/if3 switch
/// rows `b · x ≤ 0` at b = 0) are constants. An inequality constant sitting exactly on its
/// bound leaves its slack no interior, and the barrier method fails on it (measured: NaN in the
/// KKT matrix after 61 iterations). A constant row that holds is therefore made free (bounds
/// ±∞; its value is still reported); one that does not hold is kept, and the node is
/// infeasible.
fn free_constant_rows(d: &DiffModel, m: &mut gekko_rs_core::Model, x: &[f64], p: &[f64]) {
    let free: Vec<bool> = m.variables.values().map(|v| v.lower != v.upper).collect();
    let nodes = m.exprs.nodes();
    let mut dep = vec![false; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        dep[i] = match *n {
            gekko_rs_core::Node::Var(v) => free[v.index()],
            _ => n.children().into_iter().flatten().any(|c| dep[c.index()]),
        };
    }
    if m.constraints.values().all(|c| dep[c.expr.index()]) {
        return;
    }
    // Fixed variables at their value, as the solver sees them.
    let xf: Vec<f64> = m
        .variables
        .values()
        .zip(x)
        .map(|(v, &xi)| if v.lower == v.upper { v.lower } else { xi })
        .collect();
    let Ok(vals) = d.compiled().evaluate_constraints(&xf, p) else {
        return;
    };
    for (k, &v) in vals.iter().enumerate() {
        let c = &mut m.constraints[EquationId::from_index(k)];
        if dep[c.expr.index()] {
            continue;
        }
        let tol = |b: f64| 1e-9 * b.abs().max(1.0);
        if v >= c.lower - tol(c.lower) && v <= c.upper + tol(c.upper) {
            c.lower = f64::NEG_INFINITY;
            c.upper = f64::INFINITY;
        }
    }
}

/// Starting points of the root relaxation (see [`MinlpOptions::root_starts`]): `x0`, then the
/// middle of each variable's bounds, then points drawn uniformly in them by a fixed-seed
/// SplitMix64 generator, so the search is reproducible. A variable with an infinite bound keeps
/// its value from `x0`; integer variables use their whole-number bounds.
fn root_start_points(x0: &[f64], lo: &[f64], hi: &[f64], count: usize) -> Vec<Vec<f64>> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut uniform = || {
        // SplitMix64 (S. Vigna, 2015), top 53 bits as a fraction of 1.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let finite = |i: usize| lo[i].is_finite() && hi[i].is_finite();
    let mut out = vec![x0.to_vec()];
    for s in 1..count {
        let x: Vec<f64> = (0..x0.len())
            .map(|i| {
                let u = if s == 1 { 0.5 } else { uniform() };
                if finite(i) {
                    lo[i] + u * (hi[i] - lo[i])
                } else {
                    x0[i]
                }
            })
            .collect();
        out.push(x);
    }
    out
}

/// Largest primal infeasibility of an unconverged relaxation whose point is still used
/// (rounded and branched on; see [`solve_minlp`]).
const FEASIBLE: f64 = 1e-6;

struct Node {
    lo: Vec<f64>,
    hi: Vec<f64>,
    x: Vec<f64>,
    /// Relaxed objective of the parent (−∞ at the root).
    bound: f64,
}

/// Solve `d` with its integer variables (`Model::integers`, variable entries with distinct
/// bounds) restricted to whole numbers. Without integer variables this is [`solve_from`].
///
/// The returned report is the best integer solution, with the integer variables at exact whole
/// numbers, or, with no integer solution, a failure: `LocallyInfeasible` when the search
/// finished without one, `MaxIterations` / `TimeLimit` when a limit stopped it. Never the
/// relaxation unless `mo.relax`.
pub fn solve_minlp(
    d: &DiffModel,
    x0: &[f64],
    p: &[f64],
    opts: &SolveOptions,
    mo: &MinlpOptions,
) -> Result<(SolveReport, MinlpStats), ModelError> {
    let start = Instant::now();
    let model = d.compiled().model();
    let ints: Vec<usize> = model
        .integers
        .iter()
        .filter_map(|t| match t {
            PinTarget::Variable(v) => Some(v.index()),
            PinTarget::Parameter(_) => None,
        })
        .filter(|&i| {
            let v = &model.variables[VariableId::from_index(i)];
            v.lower != v.upper
        })
        .collect();
    let mut stats = MinlpStats {
        nodes: 0,
        nlp_solves: 0,
        unresolved: 0,
        incumbent: None,
        best_bound: f64::NEG_INFINITY,
        stop: MinlpStop::Finished,
        integers: ints.clone(),
    };
    if ints.is_empty() || mo.relax {
        stats.stop = if ints.is_empty() {
            MinlpStop::NoIntegers
        } else {
            MinlpStop::Relaxed
        };
        let mut r = solve_from(d, x0, p, opts)?;
        stats.nlp_solves = 1;
        stats.nodes = 1;
        if mo.relax && !ints.is_empty() {
            r.message = format!(
                "{} (minlp_as_nlp: integer variables relaxed by request)",
                r.message
            );
        }
        if r.status.is_success() {
            stats.best_bound = r.objective;
        }
        return Ok((r, stats));
    }
    let vars: Vec<(f64, f64)> = model
        .variables
        .values()
        .map(|v| (v.lower, v.upper))
        .collect();
    // Integer bounds: GEKKO bounds that are not whole numbers are rounded inward.
    let lo0: Vec<f64> = ints.iter().map(|&i| vars[i].0.ceil()).collect();
    let hi0: Vec<f64> = ints.iter().map(|&i| vars[i].1.floor()).collect();
    let mut iterations = 0usize;
    // Solve the relaxation with the integer variables in [lo, hi], from `x` and, with
    // `starts > 1`, from more points in the node's bounds (A-50); the first start's answer is
    // kept unless another converges better by more than the gap (or the first does not
    // converge).
    let gap = |inc: f64| mo.gap_tol * inc.abs().max(1.0);
    let mut solve_at =
        |lo: &[f64], hi: &[f64], x: &[f64], stats: &mut MinlpStats, starts: usize| {
            let mut m = model.clone();
            for (k, &i) in ints.iter().enumerate() {
                let v = &mut m.variables[VariableId::from_index(i)];
                v.lower = lo[k];
                v.upper = hi[k];
            }
            let mut x = x.to_vec();
            for (k, &i) in ints.iter().enumerate() {
                x[i] = x[i].clamp(lo[k], hi[k]);
            }
            free_constant_rows(d, &mut m, &x, p);
            let dm = DiffModel::new(CompiledModel::new_with_options(m, opts.reduction_options)?);
            let left = SolveOptions {
                max_time: opts.max_time - start.elapsed().as_secs_f64(),
                max_iter: mo.nlp_max_iter.unwrap_or(opts.max_iter),
                ..opts.clone()
            };
            stats.nlp_solves += 1;
            let mut r = solve_from(&dm, &x, p, &left)?;
            iterations += r.iterations;
            if starts > 1 {
                let (mut blo, mut bhi): (Vec<f64>, Vec<f64>) = vars.iter().copied().unzip();
                for (k, &i) in ints.iter().enumerate() {
                    blo[i] = lo[k];
                    bhi[i] = hi[k];
                }
                for y in root_start_points(&x, &blo, &bhi, starts)
                    .into_iter()
                    .skip(1)
                {
                    if start.elapsed().as_secs_f64() >= opts.max_time {
                        break;
                    }
                    stats.nlp_solves += 1;
                    let q = solve_from(&dm, &y, p, &left)?;
                    iterations += q.iterations;
                    if q.status.is_success()
                        && (!r.status.is_success() || q.objective < r.objective - gap(r.objective))
                    {
                        r = q;
                    }
                }
            }
            Ok::<_, ModelError>(r)
        };
    let mut best: Option<SolveReport> = None;
    let mut root: Option<SolveReport> = None;
    let mut nodes_since_incumbent = 0usize;
    let mut stack = vec![Node {
        lo: lo0.clone(),
        hi: hi0.clone(),
        x: x0.to_vec(),
        bound: f64::NEG_INFINITY,
    }];
    if lo0.iter().zip(&hi0).any(|(l, h)| l > h) {
        stack.clear(); // no whole number between the bounds
    }
    let beaten = |f: f64, best: &Option<SolveReport>| {
        best.as_ref()
            .is_some_and(|b| f >= b.objective - gap(b.objective))
    };
    // Root relaxation from several starts (A-50). The search runs first from the user's start,
    // exactly as with one start; then again from every other converged root whose objective
    // differs from those already searched by more than the gap, best first, sharing the
    // incumbent. A convex relaxation has one optimum, so it is searched once.
    let mut roots: Vec<SolveReport> = Vec::new();
    if mo.root_starts > 1 && !stack.is_empty() {
        let (mut blo, mut bhi): (Vec<f64>, Vec<f64>) = vars.iter().copied().unzip();
        for (k, &i) in ints.iter().enumerate() {
            blo[i] = lo0[k];
            bhi[i] = hi0[k];
        }
        for x in root_start_points(x0, &blo, &bhi, mo.root_starts) {
            if start.elapsed().as_secs_f64() >= opts.max_time {
                break;
            }
            roots.push(solve_at(&lo0, &hi0, &x, &mut stats, 1)?);
        }
        let mut others: Vec<SolveReport> = roots
            .drain(roots.len().min(1)..)
            .filter(|r| r.status.is_success())
            .collect();
        others.sort_by(|a, b| a.objective.total_cmp(&b.objective));
        for r in others {
            let new = roots.iter().all(|q| {
                !q.status.is_success() || (r.objective - q.objective).abs() > gap(q.objective)
            });
            if new {
                roots.push(r);
            }
        }
    }
    // Evidence that the relaxation is nonconvex: two roots with different optima, or (below) a
    // node whose relaxed objective is below its parent's. Only then are nodes solved from more
    // than one start (`node_starts`), so a convex model searches exactly as with one start.
    let mut nonconvex = roots.iter().filter(|r| r.status.is_success()).count() > 1;
    let mut roots = roots.into_iter();
    let mut first_root = roots.next();
    let take = |stack: &mut Vec<Node>| -> Option<Node> {
        if stack.is_empty() {
            return None;
        }
        let k = match mo.branch {
            BranchMethod::DepthFirst => stack.len() - 1,
            BranchMethod::BreadthFirst => 0,
            BranchMethod::LowestLeaf => (0..stack.len())
                .min_by(|&a, &b| stack[a].bound.total_cmp(&stack[b].bound))
                .expect("non-empty"),
            BranchMethod::HighestLeaf => (0..stack.len())
                .max_by(|&a, &b| stack[a].bound.total_cmp(&stack[b].bound))
                .expect("non-empty"),
        };
        Some(stack.remove(k))
    };
    loop {
        while let Some(node) = take(&mut stack) {
            if beaten(node.bound, &best) {
                continue;
            }
            if stats.nodes >= mo.max_nodes {
                stats.stop = MinlpStop::NodeLimit;
                stack.push(node);
                break;
            }
            if best.is_some() && nodes_since_incumbent >= mo.max_nodes_with_incumbent {
                stats.stop = MinlpStop::IncumbentNodeLimit;
                stack.push(node);
                break;
            }
            if start.elapsed().as_secs_f64() >= opts.max_time {
                stats.stop = MinlpStop::TimeLimit;
                stack.push(node);
                break;
            }
            stats.nodes += 1;
            if best.is_some() {
                nodes_since_incumbent += 1;
            }
            let r = match first_root.take() {
                Some(r) => r,
                None => {
                    let k = if nonconvex { mo.node_starts } else { 1 };
                    solve_at(&node.lo, &node.hi, &node.x, &mut stats, k)?
                }
            };
            if r.status.is_success() && r.objective < node.bound - gap(node.bound) {
                nonconvex = true;
            }
            if root.is_none() {
                root = Some(r.clone());
            }
            // A relaxation that stopped short of convergence at a feasible point (degenerate rows
            // such as GEKKO's abs3/if3 switch rows, where a bound and a row pin the same variable
            // and the multipliers grow without limit) is still a point of the node: its rounding is
            // tried and checked by the fixed solve, and branching on it still partitions the node.
            // Its objective is not a bound, so its children keep the parent's.
            let converged = r.status.is_success();
            if !converged {
                // Only a converged restoration (locally infeasible) is evidence that the node has
                // no feasible point; a restoration that failed is a numerical failure and leaves the
                // node unresolved (review S-09).
                if matches!(r.status, SolveStatus::LocallyInfeasible) {
                    continue;
                }
                if r.primal_infeasibility.is_nan() || r.primal_infeasibility > FEASIBLE {
                    stats.unresolved += 1;
                    continue;
                }
            }
            let child_bound = if converged { r.objective } else { node.bound };
            if beaten(child_bound, &best) {
                continue;
            }
            // Most fractional integer variable.
            let frac = |k: usize| {
                let v = r.x[ints[k]];
                (v - v.round()).abs()
            };
            let pick = (0..ints.len())
                .filter(|&k| frac(k) > mo.integer_tol)
                .max_by(|&a, &b| frac(a).total_cmp(&frac(b)));
            match pick {
                None => {
                    // Integral: fix every integer variable at its whole number and solve once more.
                    let fixed: Vec<f64> = ints.iter().map(|&i| r.x[i].round()).collect();
                    let k = if nonconvex { mo.node_starts } else { 1 };
                    let rf = solve_at(&fixed, &fixed, &r.x, &mut stats, k)?;
                    if rf.status.is_success() {
                        if !beaten(rf.objective, &best) {
                            best = Some(rf);
                            nodes_since_incumbent = 0;
                        }
                    } else if !matches!(rf.status, SolveStatus::LocallyInfeasible) {
                        // The integral point could not be checked: the node is not settled, so the
                        // search can no longer claim to be exhaustive (review S-09).
                        stats.unresolved += 1;
                    }
                }
                Some(k) => {
                    let v = r.x[ints[k]];
                    let (down, up) = (v.floor(), v.ceil());
                    let mut children = Vec::with_capacity(2);
                    if down >= node.lo[k] {
                        let mut hi = node.hi.clone();
                        hi[k] = down;
                        children.push((v - down, node.lo.clone(), hi));
                    }
                    if up <= node.hi[k] {
                        let mut lo = node.lo.clone();
                        lo[k] = up;
                        children.push((up - v, lo, node.hi.clone()));
                    }
                    // The nearer rounding is explored first (pushed last).
                    children.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for (_, lo, hi) in children {
                        stack.push(Node {
                            lo,
                            hi,
                            x: r.x.clone(),
                            bound: child_bound,
                        });
                    }
                }
            }
        }
        // The next root, unless a limit ended the search.
        if stats.stop != MinlpStop::Finished {
            break;
        }
        let Some(r) = roots.next() else { break };
        stack = vec![Node {
            lo: lo0.clone(),
            hi: hi0.clone(),
            x: r.x.clone(),
            bound: f64::NEG_INFINITY,
        }];
        first_root = Some(r);
    }
    let open = stack
        .iter()
        .filter(|n| !beaten(n.bound, &best))
        .map(|n| n.bound)
        .fold(f64::INFINITY, f64::min);
    stats.incumbent = best.as_ref().map(|b| b.objective);
    stats.best_bound = match &best {
        Some(b) => open.min(b.objective),
        None if open < f64::INFINITY => open,
        None => f64::NAN,
    };
    let summary = format!(
        "branch and bound {}: {} nodes, {} NLP solves{}",
        stats.stop.name(),
        stats.nodes,
        stats.nlp_solves,
        if stats.unresolved > 0 {
            format!(
                ", {} nodes unresolved (search not exhaustive)",
                stats.unresolved
            )
        } else {
            String::new()
        }
    );
    let mut r = match best {
        Some(mut b) => {
            for &i in &ints {
                b.x[i] = b.x[i].round();
            }
            // An incumbent from a search that stopped early or left nodes unresolved is still
            // returned as a solution, but the message says so (review S-10).
            let partial = stats.unresolved > 0
                || matches!(stats.stop, MinlpStop::NodeLimit | MinlpStop::TimeLimit);
            b.message = if partial {
                format!("integer solution, search not exhaustive (may not be optimal); {summary}")
            } else {
                format!("integer solution; {summary}")
            };
            b
        }
        None => {
            let mut r = match root {
                Some(r) => r,
                None => solve_from(d, x0, p, opts)?,
            };
            let root_status = r.status.clone();
            let (status, why) = match stats.stop {
                MinlpStop::TimeLimit => (SolveStatus::TimeLimit, "the time limit"),
                // Nodes left unsolved: the search cannot say there is no integer solution.
                MinlpStop::Finished if stats.unresolved > 0 => (
                    if root_status.is_success() {
                        SolveStatus::MaxIterations
                    } else {
                        root_status
                    },
                    "unresolved nodes",
                ),
                MinlpStop::Finished => (SolveStatus::LocallyInfeasible, "no integer solution"),
                _ => (SolveStatus::MaxIterations, "the node limit"),
            };
            r.status = status;
            r.message = if stats.stop == MinlpStop::Finished && stats.unresolved == 0 {
                format!("{why} found; {summary}")
            } else {
                format!("no integer solution found, stopped by {why}; {summary}")
            };
            r
        }
    };
    r.iterations = iterations;
    r.solve_time = start.elapsed().as_secs_f64();
    Ok((r, stats))
}
