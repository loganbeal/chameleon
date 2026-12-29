//! Provably equivalent elimination of explicit algebraic equations into intermediates
//! (`m.options.REDUCE` / [`EliminationOptions`]).
//!
//! In nonlinear programming, an equality constraint of the explicit form
//!
//! ```text
//! s_k · v_k + R(x) = rhs_const   ⟺   v_k = (rhs_const − R(x)) / s_k = φ_k(x)
//! ```
//!
//! where `v_k` is an unbounded, non-differential, non-integer algebraic variable that does not
//! appear in `R(x)` (nor transitively through earlier eliminations) can be eliminated from the
//! implicit Newton KKT system and turned into an **explicit intermediate** solved forward at
//! every iterate.
//!
//! # Mathematical invariants
//!
//! 1. **Primal equivalence:** For every feasible point of the reduced model, setting
//!    `v_k = φ_k(x)` satisfies the eliminated equality to machine precision (`0` residual).
//! 2. **Exact total derivatives:** Substituting `v_k → φ_k(x)` into the shared expression DAG
//!    causes automatic differentiation to propagate the exact chain rule `dw/dx = (I − L)⁻¹ ∂φ/∂x`,
//!    the exact reduced Lagrangian Hessian (equivalent to the full-space Schur complement), and
//!    exact third-order directional derivatives.
//! 3. **Exact dual multiplier recovery:** [`EliminatedModel::eliminated`] is stored in primal
//!    topological order (if `A`'s original defining equation references `B`'s variable, `B`
//!    precedes `A`). Iterating in reverse order recovers the exact full-space equality
//!    multipliers `λ_{r_k} = −g_rem[v_k] / s_k` so that the reconstructed full-space point
//!    satisfies the original KKT stationarity conditions to the same tolerance.
//! 4. **Sparsity / fill-in guard:** Eliminating an intermediate that depends on `d` variables can
//!    create a `d × d` Hessian clique when it enters a nonlinear term. [`EliminationOptions::max_rhs_vars`]
//!    and [`EliminationOptions::max_rhs_ops`] prevent dense fill-in blowup.
//! 5. **Safety:** Bounded variables, fixed variables, integer variables, differential variables,
//!    variables referenced by controls/estimates/pins/complementarity/recurrences/row sums, soft
//!    (tiered) constraints, and non-user constraints (`DomainGuard`, `Collocation`, `MoveLimit`)
//!    are never eliminated. Cyclic equation pairs (`x = f(y), y = g(x)`) are detected and kept
//!    implicit.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::builder::ModelBuilder;
use crate::expr::{BinaryOp, ExprArena, Node, UnaryOp};
use crate::ids::{EquationId, ExprId, IntermediateId, VariableId};
use crate::model::{ConstraintRole, Model, Values, VariableKind};

/// Default maximum number of distinct variables allowed in an eliminated intermediate's RHS
/// (fill-in guard).
pub const DEFAULT_MAX_RHS_VARS: usize = 16;

/// Default maximum expression-node count allowed in an eliminated intermediate's RHS.
pub const DEFAULT_MAX_RHS_OPS: usize = 256;

/// Default number of passes when explicit intermediate elimination is enabled without a custom
/// pass count.
pub const DEFAULT_ELIMINATION_PASSES: usize = 3;

/// Minimum absolute linear coefficient `|s_k|` required to pivot out `v_k` safely.
const MIN_PIVOT_COEFF: f64 = 1e-12;

/// Configuration for automatic explicit-equation-to-intermediate elimination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EliminationOptions {
    /// Maximum number of elimination passes (`0` = disabled, matching GEKKO's `REDUCE = 0`).
    pub passes: usize,
    /// Fill-in guard: skip eliminating `v = φ(x)` when `φ` depends on more than `max_rhs_vars`
    /// distinct variables.
    pub max_rhs_vars: usize,
    /// Expression size guard: skip eliminating `v = φ(x)` when the substituted `φ` subgraph has
    /// more than `max_rhs_ops` distinct expression nodes.
    pub max_rhs_ops: usize,
}

impl Default for EliminationOptions {
    fn default() -> Self {
        Self {
            passes: 0,
            max_rhs_vars: DEFAULT_MAX_RHS_VARS,
            max_rhs_ops: DEFAULT_MAX_RHS_OPS,
        }
    }
}

impl EliminationOptions {
    /// Disabled (`passes = 0`).
    pub const fn disabled() -> Self {
        Self {
            passes: 0,
            max_rhs_vars: DEFAULT_MAX_RHS_VARS,
            max_rhs_ops: DEFAULT_MAX_RHS_OPS,
        }
    }

    /// Enabled with default pass count ([`DEFAULT_ELIMINATION_PASSES`]) and fill-in guards.
    pub const fn enabled() -> Self {
        Self {
            passes: DEFAULT_ELIMINATION_PASSES,
            max_rhs_vars: DEFAULT_MAX_RHS_VARS,
            max_rhs_ops: DEFAULT_MAX_RHS_OPS,
        }
    }

    /// Enabled with an explicit number of passes (corresponding to GEKKO's `m.options.REDUCE`).
    pub const fn with_passes(passes: usize) -> Self {
        Self {
            passes,
            max_rhs_vars: DEFAULT_MAX_RHS_VARS,
            max_rhs_ops: DEFAULT_MAX_RHS_OPS,
        }
    }

    /// True when at least one pass is requested.
    pub const fn is_enabled(&self) -> bool {
        self.passes > 0
    }
}

/// Record of one algebraic variable and equality constraint eliminated into an explicit
/// intermediate.
#[derive(Clone, Debug, PartialEq)]
pub struct EliminatedVar {
    /// Variable index in the original model.
    pub orig_var: VariableId,
    /// Defining equality constraint index in the original model.
    pub orig_constraint: EquationId,
    /// Intermediate slot in the reduced model (`EliminatedModel::model.intermediates`) whose value
    /// equals `orig_var`.
    pub intermediate: IntermediateId,
    /// Nonzero constant coefficient `s_k` of `orig_var` in `orig_constraint`, such that
    /// `orig_constraint.expr − rhs_const == s_k · (orig_var − φ_k(x))`.
    /// Used for exact dual multiplier recovery `λ_{orig_constraint} = −g_rem[orig_var] / s_k`.
    pub coeff: f64,
}

/// Result of [`eliminate_explicit_intermediates`].
#[derive(Clone, Debug)]
pub struct EliminatedModel {
    /// Reduced model with eliminated variables and equalities replaced by explicit intermediates.
    pub model: Model,
    /// Number of variables in the original model.
    pub original_vars: usize,
    /// Number of constraints in the original model.
    pub original_constraints: usize,
    /// Number of intermediates already declared in the original model (preserved at prefix
    /// `0..original_intermediates`).
    pub original_intermediates: usize,
    /// Maps each variable index of `model` to its [`VariableId`] in the original model.
    pub kept_vars: Vec<VariableId>,
    /// Maps each constraint index of `model` to its [`EquationId`] in the original model.
    pub kept_constraints: Vec<EquationId>,
    /// Eliminated `(variable, equality)` pairs in **primal topological order**: if `A`'s original
    /// defining equation references `B`'s variable, `B` appears before `A`. Reversing this slice
    /// gives exact dual multiplier recovery order.
    pub eliminated: Vec<EliminatedVar>,
    /// Initial primal point projected to the kept variables (`len() == kept_vars.len()`).
    pub initial_x: Vec<f64>,
    /// Number of elimination passes executed.
    pub passes_run: usize,
}

impl EliminatedModel {
    /// True if at least one `(variable, equality)` pair was eliminated.
    pub fn was_modified(&self) -> bool {
        !self.eliminated.is_empty()
    }

    /// Number of variables/equalities eliminated into explicit intermediates.
    pub fn num_eliminated(&self) -> usize {
        self.eliminated.len()
    }
}

/// Flatten an additive expression tree (`+`, `-`, unary `-`) into signed summands.
fn flatten_additive(exprs: &ExprArena, root: ExprId) -> Vec<(f64, ExprId)> {
    let mut terms = Vec::new();
    let mut stack = vec![(1.0_f64, root)];
    while let Some((sign, id)) = stack.pop() {
        match exprs.node(id) {
            Node::Binary(BinaryOp::Add, a, b) => {
                stack.push((sign, b));
                stack.push((sign, a));
            }
            Node::Binary(BinaryOp::Sub, a, b) => {
                stack.push((-sign, b));
                stack.push((sign, a));
            }
            Node::Unary(UnaryOp::Neg, a) => {
                stack.push((-sign, a));
            }
            _ => terms.push((sign, id)),
        }
    }
    terms
}

/// If `id` is a constant nonzero multiple of a single variable (`v`, `c*v`, `v*c`, `v/c`, `-v`),
/// return `Some((coeff, v))` multiplied by `sign`.
fn isolated_linear_var(
    exprs: &ExprArena,
    mut sign: f64,
    mut id: ExprId,
) -> Option<(f64, VariableId)> {
    loop {
        match exprs.node(id) {
            Node::Var(v) => return Some((sign, v)),
            Node::Unary(UnaryOp::Neg, a) => {
                sign = -sign;
                id = a;
            }
            Node::Binary(BinaryOp::Mul, a, b) => match (exprs.node(a), exprs.node(b)) {
                (Node::Const(c), _) if c.is_finite() && c != 0.0 => {
                    sign *= c;
                    id = b;
                }
                (_, Node::Const(c)) if c.is_finite() && c != 0.0 => {
                    sign *= c;
                    id = a;
                }
                _ => return None,
            },
            Node::Binary(BinaryOp::Div, a, b) => {
                if let Node::Const(c) = exprs.node(b) {
                    if c.is_finite() && c != 0.0 && (1.0 / c).is_normal() {
                        sign /= c;
                        id = a;
                        continue;
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
}

/// Check whether `target` appears anywhere inside the subgraph rooted at `root`.
fn expr_contains_var(exprs: &ExprArena, root: ExprId, target: VariableId) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match exprs.node(id) {
            Node::Var(v) | Node::Deriv(v) if v == target => return true,
            node => stack.extend(node.children().into_iter().flatten()),
        }
    }
    false
}

/// Check whether any `Node::Deriv(_)` appears in the subgraph rooted at `root`.
fn expr_contains_deriv(exprs: &ExprArena, root: ExprId) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match exprs.node(id) {
            Node::Deriv(_) => return true,
            node => stack.extend(node.children().into_iter().flatten()),
        }
    }
    false
}

/// Collect the set of distinct variables appearing in `root` and count distinct reachable nodes.
fn expr_vars_and_size(exprs: &ExprArena, root: ExprId) -> (BTreeSet<VariableId>, usize) {
    let mut visited = HashSet::new();
    let mut vars = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match exprs.node(id) {
            Node::Var(v) | Node::Deriv(v) => {
                vars.insert(v);
            }
            node => stack.extend(node.children().into_iter().flatten()),
        }
    }
    (vars, visited.len())
}

/// Variables that may NOT be eliminated in `model`.
fn protected_variables(model: &Model) -> Vec<bool> {
    let nv = model.variables.len();
    let mut prot = vec![false; nv];
    for (vid, v) in model.variables.iter() {
        // Only unbounded algebraic variables are eligible.
        if v.lower.is_finite() || v.upper.is_finite() || v.kind == VariableKind::Differential {
            prot[vid.index()] = true;
        }
    }
    // Differential variables detected from `Node::Deriv`.
    for node in model.exprs.nodes() {
        if let Node::Deriv(v) = *node {
            prot[v.index()] = true;
        }
    }
    for &t in &model.integers {
        if let crate::model::PinTarget::Variable(v) = t {
            prot[v.index()] = true;
        }
    }
    for c in &model.controls {
        prot[c.var.index()] = true;
    }
    for e in &model.estimates {
        prot[e.var.index()] = true;
    }
    for p in &model.pins {
        match *p {
            crate::model::Pin::Fix {
                target: crate::model::PinTarget::Variable(v),
                ..
            }
            | crate::model::Pin::Free {
                target: crate::model::PinTarget::Variable(v),
                ..
            } => prot[v.index()] = true,
            crate::model::Pin::Equal { a, b, .. } => {
                if let crate::model::PinTarget::Variable(v) = a.0 {
                    prot[v.index()] = true;
                }
                if let crate::model::PinTarget::Variable(v) = b.0 {
                    prot[v.index()] = true;
                }
            }
            _ => {}
        }
    }
    for comp in &model.complementarity {
        prot[comp.slot.index()] = true;
    }
    for r in &model.recurrences {
        prot[r.output.index()] = true;
        for &(_, _, target) in &r.terms {
            if let crate::model::PinTarget::Variable(v) = target {
                prot[v.index()] = true;
            }
        }
    }
    for rs in &model.row_sums {
        prot[rs.output.index()] = true;
        let (vs, _) = expr_vars_and_size(&model.exprs, rs.input);
        for v in vs {
            prot[v.index()] = true;
        }
    }
    prot
}

/// Count how many constraints/objectives reference each variable (for preferring low-fanout
/// variables when an equality is linear in more than one candidate).
fn variable_use_counts(model: &Model) -> Vec<usize> {
    let mut counts = vec![0usize; model.variables.len()];
    let roots: Vec<ExprId> = model
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(model.objectives.values().map(|o| o.expr))
        .collect();
    let mut seen = HashSet::new();
    let mut stack = Vec::new();
    for root in roots {
        seen.clear();
        stack.push(root);
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            match model.exprs.node(id) {
                Node::Var(v) | Node::Deriv(v) => counts[v.index()] += 1,
                node => stack.extend(node.children().into_iter().flatten()),
            }
        }
    }
    counts
}

/// One pass of explicit intermediate elimination on `current`, returning `None` if nothing could
/// be eliminated.
struct SinglePassResult {
    model: Model,
    /// Maps each variable in `model` -> index in `current`.
    kept_vars: Vec<usize>,
    /// Maps each constraint in `model` -> index in `current`.
    kept_constraints: Vec<usize>,
    /// `(current_var_idx, current_con_idx, new_intermediate_id, coeff)` for each elimination in
    /// this pass.
    eliminated: Vec<(usize, usize, IntermediateId, f64)>,
}

/// Return `Some(orig_coeff)` iff `orig_var` is an isolated linear variable in `orig_model`'s
/// `orig_con` with nonzero finite coefficient `orig_coeff`.
fn original_isolated_coeff(
    orig_model: &Model,
    orig_con: EquationId,
    orig_var: VariableId,
) -> Option<f64> {
    let con = &orig_model.constraints[orig_con];
    let terms = flatten_additive(&orig_model.exprs, con.expr);
    let mut coeff = 0.0;
    let mut found = false;
    for &(sign, tid) in &terms {
        if let Some((c, v)) = isolated_linear_var(&orig_model.exprs, sign, tid) {
            if v == orig_var {
                coeff += c;
                found = true;
                continue;
            }
        }
        if expr_contains_var(&orig_model.exprs, tid, orig_var) {
            return None;
        }
    }
    (found && coeff.is_finite() && coeff.abs() >= MIN_PIVOT_COEFF).then_some(coeff)
}

/// True if adding `(cand_var, cand_con)` to the original-equation dependency graph of
/// `existing` would create a cycle (`cand_var` reachable from `cand_con`'s other variables via
/// existing eliminated equations).
fn creates_orig_cycle(
    orig_model: &Model,
    existing: &[EliminatedVar],
    cand_var: VariableId,
    cand_con: EquationId,
) -> bool {
    if existing.is_empty() {
        return false;
    }
    let mut con_of_var: HashMap<VariableId, EquationId> = HashMap::with_capacity(existing.len());
    for ev in existing {
        con_of_var.insert(ev.orig_var, ev.orig_constraint);
    }
    let mut visited: HashSet<VariableId> = HashSet::new();
    let mut stack: Vec<VariableId> = Vec::new();
    let (vars, _) = expr_vars_and_size(&orig_model.exprs, orig_model.constraints[cand_con].expr);
    for v in vars {
        if v != cand_var && con_of_var.contains_key(&v) {
            stack.push(v);
        }
    }
    while let Some(u) = stack.pop() {
        if !visited.insert(u) {
            continue;
        }
        if let Some(&eq) = con_of_var.get(&u) {
            let (uvars, _) = expr_vars_and_size(&orig_model.exprs, orig_model.constraints[eq].expr);
            for w in uvars {
                if w == u {
                    continue;
                }
                if w == cand_var {
                    return true;
                }
                if con_of_var.contains_key(&w) && !visited.contains(&w) {
                    stack.push(w);
                }
            }
        }
    }
    false
}

fn run_one_pass(
    current: &Model,
    orig_model: &Model,
    cur_to_orig_var: &[VariableId],
    cur_to_orig_con: &[EquationId],
    prev_eliminated: &[EliminatedVar],
    opts: &EliminationOptions,
) -> Option<SinglePassResult> {
    let nv = current.variables.len();
    let nc = current.constraints.len();
    if nv == 0 || nc == 0 {
        return None;
    }

    let prot = protected_variables(current);
    let uses = variable_use_counts(current);

    // Track variables already eliminated in this pass, and variables that already appear as
    // dependencies of an already-eliminated RHS in this pass (so we never introduce a cycle or
    // invalidate an earlier RHS within the same pass; chains in reverse order are picked up by
    // the next pass!).
    let mut is_eliminated_var = vec![false; nv];
    let mut is_eliminated_con = vec![false; nc];
    let mut locked_dep_var = vec![false; nv];

    // Candidate eliminations found in this pass:
    // `(var, con, coeff, rhs_const, rest_terms)`
    type Cand = (VariableId, EquationId, f64, f64, Vec<(f64, ExprId)>);
    let mut chosen: Vec<Cand> = Vec::new();

    for (cid, con) in current.constraints.iter() {
        if !con.is_equality() || con.is_soft() || con.role != ConstraintRole::User {
            continue;
        }
        if expr_contains_deriv(&current.exprs, con.expr) {
            continue;
        }
        let rhs_const = con.lower; // == con.upper, finite
        let terms = flatten_additive(&current.exprs, con.expr);

        // Group isolated linear variable occurrences in `terms`.
        let mut lin_coeff: HashMap<VariableId, f64> = HashMap::new();
        let mut lin_indices: HashMap<VariableId, Vec<usize>> = HashMap::new();
        for (idx, &(sign, tid)) in terms.iter().enumerate() {
            if let Some((c, v)) = isolated_linear_var(&current.exprs, sign, tid) {
                *lin_coeff.entry(v).or_insert(0.0) += c;
                lin_indices.entry(v).or_default().push(idx);
            }
        }

        // Collect all valid candidate variables in this equation, then pick the best one.
        struct BestCand {
            rank: u8,
            uses: usize,
            var: VariableId,
            coeff: f64,
            rest: Vec<(f64, ExprId)>,
        }
        let mut best: Option<BestCand> = None;
        for (v, coeff) in lin_coeff {
            let vi = v.index();
            if prot[vi] || is_eliminated_var[vi] || locked_dep_var[vi] {
                continue;
            }
            if !coeff.is_finite() || coeff.abs() < MIN_PIVOT_COEFF {
                continue;
            }
            let orig_v = cur_to_orig_var[vi];
            let orig_c = cur_to_orig_con[cid.index()];
            let Some(orig_coeff) = original_isolated_coeff(orig_model, orig_c, orig_v) else {
                continue;
            };
            if (coeff - orig_coeff).abs() > 1e-12 * orig_coeff.abs().max(1.0) {
                continue;
            }
            if creates_orig_cycle(orig_model, prev_eliminated, orig_v, orig_c) {
                continue;
            }
            let skip = &lin_indices[&v];
            let mut rest = Vec::with_capacity(terms.len().saturating_sub(skip.len()));
            let mut self_ref = false;
            for (idx, &t) in terms.iter().enumerate() {
                if skip.contains(&idx) {
                    continue;
                }
                if expr_contains_var(&current.exprs, t.1, v) {
                    self_ref = true;
                    break;
                }
                rest.push(t);
            }
            if self_ref {
                continue;
            }
            // Check RHS dependencies do not mention already-eliminated variables from THIS pass
            // (so within one pass every RHS depends only on non-eliminated variables; chained
            // equations are handled cleanly by subsequent passes, guaranteeing O(nodes) per pass
            // and zero cycles).
            let mut rhs_vars = BTreeSet::new();
            let mut rhs_ops = 1usize; // constant/division overhead
            let mut uses_eliminated_in_pass = false;
            for &(_, tid) in &rest {
                let (vs, sz) = expr_vars_and_size(&current.exprs, tid);
                if vs.iter().any(|u| is_eliminated_var[u.index()]) {
                    uses_eliminated_in_pass = true;
                    break;
                }
                rhs_vars.extend(vs);
                rhs_ops = rhs_ops.saturating_add(sz);
            }
            if uses_eliminated_in_pass {
                continue;
            }
            if rhs_vars.len() > opts.max_rhs_vars || rhs_ops > opts.max_rhs_ops {
                continue;
            }
            // Prefer +1 (standard `v == rhs`), then -1 (`rhs == v`), then other nonzero coeffs;
            // tie-break by lowest use count, then lowest VariableId.
            let rank: u8 = if (coeff - 1.0).abs() <= 1e-12 {
                0
            } else if (coeff + 1.0).abs() <= 1e-12 {
                1
            } else {
                2
            };
            let key = (rank, uses[vi], vi);
            let better = match &best {
                None => true,
                Some(b) => key < (b.rank, b.uses, b.var.index()),
            };
            if better {
                best = Some(BestCand {
                    rank,
                    uses: uses[vi],
                    var: v,
                    coeff,
                    rest,
                });
            }
        }

        if let Some(BestCand {
            var: v,
            coeff,
            rest,
            ..
        }) = best
        {
            is_eliminated_var[v.index()] = true;
            is_eliminated_con[cid.index()] = true;
            for &(_, tid) in &rest {
                let (vs, _) = expr_vars_and_size(&current.exprs, tid);
                for u in vs {
                    locked_dep_var[u.index()] = true;
                }
            }
            chosen.push((v, cid, coeff, rhs_const, rest));
        }
    }

    if chosen.is_empty() {
        return None;
    }

    // Build the reduced model for this pass.
    let mut b = ModelBuilder::new();
    for t in &current.tables {
        b.add_table(t.clone());
    }
    for c in current.constants.values() {
        b.constant(c.name.clone(), c.value);
    }
    for param in current.parameters.values() {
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

    // Map kept variables.
    let mut kept_vars = Vec::with_capacity(nv - chosen.len());
    let mut old_to_new_var: Vec<Option<VariableId>> = vec![None; nv];
    for (vid, v) in current.variables.iter() {
        if is_eliminated_var[vid.index()] {
            continue;
        }
        let lo = v.lower.is_finite().then_some(v.lower);
        let hi = v.upper.is_finite().then_some(v.upper);
        let v0 = v.initial.scalar().unwrap_or(0.0);
        let new_vid = b.variable(v.name.clone(), v0, lo, hi);
        if !matches!(v.initial, Values::Scalar(_)) {
            b.set_variable_values(new_vid, v.initial.clone());
        }
        old_to_new_var[vid.index()] = Some(new_vid);
        kept_vars.push(vid.index());
    }

    // Helper: map any expression node of `current` that only references kept variables (no
    // eliminated variables) into `b`.
    let mut base_mapped: Vec<Option<ExprId>> = vec![None; current.exprs.len()];
    let map_no_elim = |root: ExprId,
                       current: &Model,
                       old_to_new_var: &[Option<VariableId>],
                       base_mapped: &mut [Option<ExprId>],
                       b: &mut ModelBuilder|
     -> ExprId {
        let mut stack = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if base_mapped[id.index()].is_some() {
                continue;
            }
            let node = current.exprs.node(id);
            if !ready {
                stack.push((id, true));
                for c in node.children().into_iter().flatten() {
                    if base_mapped[c.index()].is_none() {
                        stack.push((c, false));
                    }
                }
            } else {
                let m = |e: ExprId| base_mapped[e.index()].expect("child mapped");
                let built = match node {
                    Node::Const(c) => b.num(c),
                    Node::Var(v) => b.var(old_to_new_var[v.index()].expect("kept var in RHS")),
                    Node::Param(p) => b.param(p),
                    Node::Deriv(v) => {
                        b.deriv(old_to_new_var[v.index()].expect("kept var in deriv"))
                    }
                    Node::Unary(UnaryOp::Neg, a) => b.neg(m(a)),
                    Node::Binary(op, a, c) => b.binary(op, m(a), m(c)),
                    Node::Call(f, a) => b.call(f, m(a)),
                    Node::Table1(t, a) => b.table1(t, m(a)),
                    Node::Table2(t, a, c) => b.table2(t, m(a), m(c)),
                };
                base_mapped[id.index()] = Some(built);
            }
        }
        base_mapped[root.index()].expect("root mapped")
    };

    // Build the explicit intermediate ExprId `phi = (rhs_const - sum(rest)) / coeff` for each
    // eliminated variable.
    let mut subst_expr: Vec<Option<ExprId>> = vec![None; nv];
    let mut elim_exprs: Vec<(VariableId, EquationId, f64, ExprId)> =
        Vec::with_capacity(chosen.len());
    for (v, cid, coeff, rhs_const, rest) in chosen {
        // Numerator = rhs_const - sum(sign * term) = rhs_const + sum((-sign) * term).
        let mut acc: Option<ExprId> = if rhs_const != 0.0 {
            Some(b.num(rhs_const))
        } else {
            None
        };
        for (sign, tid) in rest {
            let mapped_t = map_no_elim(tid, current, &old_to_new_var, &mut base_mapped, &mut b);
            let neg_sign = -sign;
            let signed_term = if (neg_sign - 1.0).abs() <= 1e-15 {
                mapped_t
            } else if (neg_sign + 1.0).abs() <= 1e-15 {
                b.neg(mapped_t)
            } else {
                let sc = b.num(neg_sign);
                b.mul(sc, mapped_t)
            };
            acc = Some(match acc {
                None => signed_term,
                Some(prev) => b.add(prev, signed_term),
            });
        }
        let num_expr = acc.unwrap_or_else(|| b.num(0.0));
        let phi = if (coeff - 1.0).abs() <= 1e-15 {
            num_expr
        } else if (coeff + 1.0).abs() <= 1e-15 {
            b.neg(num_expr)
        } else {
            let inv = b.num(1.0 / coeff);
            b.mul(inv, num_expr)
        };
        subst_expr[v.index()] = Some(phi);
        elim_exprs.push((v, cid, coeff, phi));
    }

    // Now map ALL remaining expressions of `current` (substituting eliminated vars -> `phi`).
    let mut full_mapped: Vec<Option<ExprId>> = vec![None; current.exprs.len()];
    let map_full = |root: ExprId,
                    current: &Model,
                    old_to_new_var: &[Option<VariableId>],
                    subst_expr: &[Option<ExprId>],
                    full_mapped: &mut [Option<ExprId>],
                    b: &mut ModelBuilder|
     -> ExprId {
        let mut stack = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if full_mapped[id.index()].is_some() {
                continue;
            }
            let node = current.exprs.node(id);
            if !ready {
                stack.push((id, true));
                for c in node.children().into_iter().flatten() {
                    if full_mapped[c.index()].is_none() {
                        stack.push((c, false));
                    }
                }
            } else {
                let m = |e: ExprId| full_mapped[e.index()].expect("child mapped");
                let built = match node {
                    Node::Const(c) => b.num(c),
                    Node::Var(v) => {
                        if let Some(phi) = subst_expr[v.index()] {
                            phi
                        } else {
                            b.var(old_to_new_var[v.index()].expect("kept var"))
                        }
                    }
                    Node::Param(p) => b.param(p),
                    Node::Deriv(v) => b.deriv(
                        old_to_new_var[v.index()].expect("differential var never eliminated"),
                    ),
                    Node::Unary(UnaryOp::Neg, a) => b.neg(m(a)),
                    Node::Binary(op, a, c) => b.binary(op, m(a), m(c)),
                    Node::Call(f, a) => b.call(f, m(a)),
                    Node::Table1(t, a) => b.table1(t, m(a)),
                    Node::Table2(t, a, c) => b.table2(t, m(a), m(c)),
                };
                full_mapped[id.index()] = Some(built);
            }
        }
        full_mapped[root.index()].expect("root mapped")
    };

    // Re-add kept constraints in original order.
    let mut kept_constraints = Vec::with_capacity(nc - elim_exprs.len());
    for (cid, con) in current.constraints.iter() {
        if is_eliminated_con[cid.index()] {
            continue;
        }
        let expr = map_full(
            con.expr,
            current,
            &old_to_new_var,
            &subst_expr,
            &mut full_mapped,
            &mut b,
        );
        let new_cid = b
            .constrain(expr, con.lower, con.upper, con.origin.clone())
            .expect("original constraint bounds valid");
        b.set_constraint_role(new_cid, con.role);
        if con.is_soft() {
            b.set_constraint_priority(new_cid, con.priority, con.priority_weight);
        }
        kept_constraints.push(cid.index());
    }

    // Re-add objectives.
    for o in current.objectives.values() {
        let expr = map_full(
            o.expr,
            current,
            &old_to_new_var,
            &subst_expr,
            &mut full_mapped,
            &mut b,
        );
        b.objective(expr, o.sense, o.origin.clone());
    }

    // Re-add existing intermediates in exact prefix order.
    for it in current.intermediates.values() {
        let expr = map_full(
            it.expr,
            current,
            &old_to_new_var,
            &subst_expr,
            &mut full_mapped,
            &mut b,
        );
        b.intermediate(it.name.clone(), expr);
    }

    // Append newly eliminated variables as explicit intermediates.
    let mut eliminated = Vec::with_capacity(elim_exprs.len());
    for (v, cid, coeff, phi) in elim_exprs {
        let name = current.variables[v].name.clone();
        let iid = b.intermediate(name, phi);
        eliminated.push((v.index(), cid.index(), iid, coeff));
    }

    // Remap metadata (protected variables were never eliminated).
    let map_v = |v: VariableId| old_to_new_var[v.index()].expect("protected variable kept");
    let map_target = |t: crate::model::PinTarget| match t {
        crate::model::PinTarget::Variable(v) => crate::model::PinTarget::Variable(map_v(v)),
        crate::model::PinTarget::Parameter(p) => crate::model::PinTarget::Parameter(p),
    };
    for c in &current.controls {
        b.set_control(map_v(c.var), c.spec);
    }
    for pin in &current.pins {
        let p2 = match pin.clone() {
            crate::model::Pin::Fix { target, at, value } => crate::model::Pin::Fix {
                target: map_target(target),
                at,
                value,
            },
            crate::model::Pin::Free { target, at } => crate::model::Pin::Free {
                target: map_target(target),
                at,
            },
            crate::model::Pin::Equal { a, b: pb, origin } => crate::model::Pin::Equal {
                a: (map_target(a.0), a.1),
                b: (map_target(pb.0), pb.1),
                origin,
            },
        };
        b.pin(p2);
    }
    for est in &current.estimates {
        b.set_estimate(
            map_v(est.var),
            est.spec,
            est.measurements.clone(),
            est.prior.clone(),
        );
    }
    for (val, orig) in &current.objective_constants {
        b.objective_constant(*val, orig.clone());
    }
    for comp in &current.complementarity {
        b.complementarity_slot(map_v(comp.slot), comp.origin.clone(), comp.elastic);
    }
    for r in &current.recurrences {
        let mut r2 = r.clone();
        r2.output = map_v(r2.output);
        for (_, _, target) in &mut r2.terms {
            *target = map_target(*target);
        }
        b.recurrence(r2);
    }
    for &t in &current.integers {
        b.integer(map_target(t));
    }

    Some(SinglePassResult {
        model: b.finish(),
        kept_vars,
        kept_constraints,
        eliminated,
    })
}

/// Topologically order `eliminated` so that if `A`'s original defining equation references `B`'s
/// original variable, `B` precedes `A` (Kahn's algorithm; guaranteed acyclic by construction).
fn topo_order_eliminated(orig_model: &Model, eliminated: Vec<EliminatedVar>) -> Vec<EliminatedVar> {
    let q = eliminated.len();
    if q <= 1 {
        return eliminated;
    }
    let mut pos_by_var: HashMap<VariableId, usize> = HashMap::with_capacity(q);
    for (idx, ev) in eliminated.iter().enumerate() {
        pos_by_var.insert(ev.orig_var, idx);
    }
    // Edge `b -> a` means `a`'s original defining equation references `b.orig_var`.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); q];
    let mut indeg = vec![0usize; q];
    for (a, ev) in eliminated.iter().enumerate() {
        let con_expr = orig_model.constraints[ev.orig_constraint].expr;
        let (vars, _) = expr_vars_and_size(&orig_model.exprs, con_expr);
        for v in vars {
            if v == ev.orig_var {
                continue;
            }
            if let Some(&b) = pos_by_var.get(&v) {
                adj[b].push(a);
                indeg[a] += 1;
            }
        }
    }
    let mut queue: VecDeque<usize> = (0..q).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(q);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &w in &adj[u] {
            indeg[w] -= 1;
            if indeg[w] == 0 {
                queue.push_back(w);
            }
        }
    }
    debug_assert_eq!(order.len(), q, "eliminated equations must be acyclic");
    if order.len() != q {
        return eliminated;
    }
    let mut slots: Vec<Option<EliminatedVar>> = eliminated.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|i| slots[i].take().expect("unique index"))
        .collect()
}

/// Eliminate explicit algebraic equations `s_k · v_k + R(x) = rhs_const` into explicit
/// intermediates over up to `opts.passes` passes.
///
/// When `opts.passes == 0` or no equation qualifies, returns an unmodified clone of `model` with
/// `was_modified() == false`.
pub fn eliminate_explicit_intermediates(
    model: &Model,
    x0: Option<&[f64]>,
    opts: &EliminationOptions,
) -> EliminatedModel {
    let original_vars = model.variables.len();
    let original_constraints = model.constraints.len();
    let original_intermediates = model.intermediates.len();

    let full_init: Vec<f64> = match x0 {
        Some(xs) => xs.to_vec(),
        None => model
            .variables
            .values()
            .map(|v| v.initial.scalar().unwrap_or(0.0))
            .collect(),
    };

    if !opts.is_enabled()
        || original_vars == 0
        || original_constraints == 0
        || !model.row_sums.is_empty()
    {
        return EliminatedModel {
            model: model.clone(),
            original_vars,
            original_constraints,
            original_intermediates,
            kept_vars: (0..original_vars).map(|i| VariableId(i as u32)).collect(),
            kept_constraints: (0..original_constraints)
                .map(|i| EquationId(i as u32))
                .collect(),
            eliminated: Vec::new(),
            initial_x: full_init,
            passes_run: 0,
        };
    }

    let mut cur_model = model.clone();
    // Map current variable / constraint indices back to original model indices.
    let mut cur_to_orig_var: Vec<VariableId> =
        (0..original_vars).map(|i| VariableId(i as u32)).collect();
    let mut cur_to_orig_con: Vec<EquationId> = (0..original_constraints)
        .map(|i| EquationId(i as u32))
        .collect();
    let mut all_eliminated: Vec<EliminatedVar> = Vec::new();
    let mut passes_run = 0usize;

    for _ in 0..opts.passes {
        let Some(pass) = run_one_pass(
            &cur_model,
            model,
            &cur_to_orig_var,
            &cur_to_orig_con,
            &all_eliminated,
            opts,
        ) else {
            break;
        };
        passes_run += 1;
        // Record newly eliminated `(orig_var, orig_constraint, intermediate_id, coeff)`.
        // Note: existing intermediates are always preserved at identical indices across passes!
        for (cur_vi, cur_ci, iid, coeff) in pass.eliminated {
            all_eliminated.push(EliminatedVar {
                orig_var: cur_to_orig_var[cur_vi],
                orig_constraint: cur_to_orig_con[cur_ci],
                intermediate: iid,
                coeff,
            });
        }
        cur_to_orig_var = pass.kept_vars.iter().map(|&i| cur_to_orig_var[i]).collect();
        cur_to_orig_con = pass
            .kept_constraints
            .iter()
            .map(|&i| cur_to_orig_con[i])
            .collect();
        cur_model = pass.model;
    }

    let ordered_eliminated = topo_order_eliminated(model, all_eliminated);
    let initial_x: Vec<f64> = cur_to_orig_var
        .iter()
        .map(|v| full_init.get(v.index()).copied().unwrap_or(0.0))
        .collect();

    EliminatedModel {
        model: cur_model,
        original_vars,
        original_constraints,
        original_intermediates,
        kept_vars: cur_to_orig_var,
        kept_constraints: cur_to_orig_con,
        eliminated: ordered_eliminated,
        initial_x,
        passes_run,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::origin;
    use crate::compile::CompiledModel;
    use crate::expr::Func;
    use crate::model::Sense;

    #[test]
    fn disabled_options_leave_model_untouched() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let (xe, ye) = (b.var(x), b.var(y));
        let ex = b.call(Func::Exp, xe);
        b.equal(ye, ex, origin("y = exp(x)", None));
        b.objective(ye, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let em = eliminate_explicit_intermediates(&m, None, &EliminationOptions::disabled());
        assert!(!em.was_modified());
        assert_eq!(em.model.variables.len(), 2);
        assert_eq!(em.model.constraints.len(), 1);
    }

    #[test]
    fn eliminates_explicit_nonlinear_equation_and_preserves_values() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, Some(0.0), Some(5.0));
        let k = b.variable("k", 0.0, None, None);
        let (xe, ke) = (b.var(x), b.var(k));
        let ex = b.call(Func::Exp, xe);
        b.equal(ke, ex, origin("k = exp(x)", None));
        let three = b.num(3.0);
        let diff = b.sub(ke, three);
        let obj = b.mul(diff, diff);
        b.objective(obj, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let em = eliminate_explicit_intermediates(&m, None, &EliminationOptions::enabled());
        assert!(em.was_modified());
        assert_eq!(em.num_eliminated(), 1);
        assert_eq!(em.model.variables.len(), 1);
        assert_eq!(em.model.constraints.len(), 0);
        assert_eq!(em.eliminated[0].orig_var, k);
        assert_eq!(em.eliminated[0].orig_constraint, EquationId(0));
        assert!((em.eliminated[0].coeff - 1.0).abs() < 1e-15);

        let comp = CompiledModel::new(em.model).unwrap();
        let inter = comp.evaluate_intermediates(&[1.5], &[]).unwrap();
        assert!((inter[em.eliminated[0].intermediate.index()] - 1.5_f64.exp()).abs() < 1e-12);
    }

    #[test]
    fn eliminates_reversed_and_scaled_explicit_equations() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 2.0, Some(0.0), Some(10.0));
        let y = b.variable("y", 0.0, None, None);
        let z = b.variable("z", 0.0, None, None);
        let (xe, ye, ze) = (b.var(x), b.var(y), b.var(z));
        // sin(x) == y  (reversed, coeff = -1)
        let sx = b.call(Func::Sin, xe);
        b.equal(sx, ye, origin("sin(x) = y", None));
        // 2*z + y == 4  (scaled, coeff = +2, depends on y -> eliminated in pass 2!)
        let two = b.num(2.0);
        let four = b.num(4.0);
        let two_z = b.mul(two, ze);
        let lhs = b.add(two_z, ye);
        b.equal(lhs, four, origin("2z + y = 4", None));
        let obj = b.mul(ze, ze);
        b.objective(obj, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let em = eliminate_explicit_intermediates(&m, None, &EliminationOptions::with_passes(3));
        assert_eq!(em.num_eliminated(), 2);
        assert_eq!(em.model.variables.len(), 1);
        assert_eq!(em.model.constraints.len(), 0);
        // Topological order: y precedes z because z's defining equation references y!
        assert_eq!(em.eliminated[0].orig_var, y);
        assert!((em.eliminated[0].coeff - (-1.0)).abs() < 1e-15);
        assert_eq!(em.eliminated[1].orig_var, z);
        assert!((em.eliminated[1].coeff - 2.0).abs() < 1e-15);

        let comp = CompiledModel::new(em.model).unwrap();
        let xval = 1.2;
        let inter = comp.evaluate_intermediates(&[xval], &[]).unwrap();
        let y_val = inter[em.eliminated[0].intermediate.index()];
        let z_val = inter[em.eliminated[1].intermediate.index()];
        assert!((y_val - xval.sin()).abs() < 1e-12);
        assert!((z_val - 0.5 * (4.0 - xval.sin())).abs() < 1e-12);
    }

    #[test]
    fn cyclic_pair_keeps_one_implicit_equation_and_never_cycles() {
        // y1 = sin(y2) + x, y2 = cos(y1) -> eliminating y1 leaves y2 = cos(sin(y2) + x) which
        // self-references y2 and MUST NOT be eliminated!
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, Some(0.0), Some(5.0));
        let y1 = b.variable("y1", 0.5, None, None);
        let y2 = b.variable("y2", 0.5, None, None);
        let (xe, y1e, y2e) = (b.var(x), b.var(y1), b.var(y2));
        let sy2 = b.call(Func::Sin, y2e);
        let r1 = b.add(sy2, xe);
        b.equal(y1e, r1, origin("y1 = sin(y2)+x", None));
        let cy1 = b.call(Func::Cos, y1e);
        b.equal(y2e, cy1, origin("y2 = cos(y1)", None));
        b.objective(y2e, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let em = eliminate_explicit_intermediates(&m, None, &EliminationOptions::with_passes(5));
        assert_eq!(
            em.num_eliminated(),
            1,
            "at most one of a 2-cycle may be eliminated"
        );
        assert_eq!(em.model.variables.len(), 2);
        assert_eq!(em.model.constraints.len(), 1);
    }

    #[test]
    fn bounded_integer_soft_and_high_fanin_variables_are_never_eliminated() {
        let mut b = ModelBuilder::new();
        let x1 = b.variable("x1", 1.0, Some(0.0), Some(5.0));
        let x2 = b.variable("x2", 1.0, Some(0.0), Some(5.0));
        let x3 = b.variable("x3", 1.0, Some(0.0), Some(5.0));
        let y_bounded = b.variable("yb", 0.0, Some(0.0), None);
        let y_int = b.variable("yi", 0.0, None, None);
        b.integer(crate::model::PinTarget::Variable(y_int));
        let y_soft = b.variable("ys", 0.0, None, None);
        let y_wide = b.variable("yw", 0.0, None, None);
        let (x1e, x2e, x3e) = (b.var(x1), b.var(x2), b.var(x3));
        let (ybe, yie, yse, ywe) = (b.var(y_bounded), b.var(y_int), b.var(y_soft), b.var(y_wide));
        b.equal(ybe, x1e, origin("bounded", None));
        b.equal(yie, x1e, origin("integer", None));
        b.equal_tiered(yse, x1e, 1, 1.0, origin("soft", None));
        let s12 = b.add(x1e, x2e);
        let s123 = b.add(s12, x3e);
        b.equal(ywe, s123, origin("wide", None));
        let sum = b.add(ybe, yie);
        let sum2 = b.add(sum, yse);
        let sum3 = b.add(sum2, ywe);
        b.objective(sum3, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let opts = EliminationOptions {
            passes: 3,
            max_rhs_vars: 2, // blocks y_wide which depends on 3 vars!
            max_rhs_ops: 256,
        };
        let em = eliminate_explicit_intermediates(&m, None, &opts);
        assert!(!em.was_modified());
        assert_eq!(em.model.variables.len(), 7);
        assert_eq!(em.model.constraints.len(), 4);
    }

    #[test]
    fn reverse_ordered_chain_eliminates_in_multi_pass_with_correct_topo_order() {
        // Declared in reverse order: y3 = y2 + 1, y2 = y1^2, y1 = exp(x)
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, Some(0.0), Some(5.0));
        let y1 = b.variable("y1", 0.0, None, None);
        let y2 = b.variable("y2", 0.0, None, None);
        let y3 = b.variable("y3", 0.0, None, None);
        let (xe, y1e, y2e, y3e) = (b.var(x), b.var(y1), b.var(y2), b.var(y3));
        let one = b.num(1.0);
        let y2_p1 = b.add(y2e, one);
        let y1_sq = b.mul(y1e, y1e);
        let ex = b.call(Func::Exp, xe);
        b.equal(y3e, y2_p1, origin("y3 = y2 + 1", None));
        b.equal(y2e, y1_sq, origin("y2 = y1^2", None));
        b.equal(y1e, ex, origin("y1 = exp(x)", None));
        b.objective(y3e, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let em = eliminate_explicit_intermediates(&m, None, &EliminationOptions::with_passes(5));
        assert_eq!(em.num_eliminated(), 3);
        assert_eq!(em.model.variables.len(), 1);
        assert_eq!(em.model.constraints.len(), 0);
        // Must be in primal topological order: y1 -> y2 -> y3!
        assert_eq!(em.eliminated[0].orig_var, y1);
        assert_eq!(em.eliminated[1].orig_var, y2);
        assert_eq!(em.eliminated[2].orig_var, y3);

        let comp = CompiledModel::new(em.model).unwrap();
        let xval = 0.7;
        let inter = comp.evaluate_intermediates(&[xval], &[]).unwrap();
        let v1 = xval.exp();
        let v2 = v1 * v1;
        let v3 = v2 + 1.0;
        assert!((inter[em.eliminated[0].intermediate.index()] - v1).abs() < 1e-12);
        assert!((inter[em.eliminated[1].intermediate.index()] - v2).abs() < 1e-12);
        assert!((inter[em.eliminated[2].intermediate.index()] - v3).abs() < 1e-12);
    }
}
