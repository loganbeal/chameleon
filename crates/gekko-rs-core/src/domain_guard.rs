//! Standard numerical domain protection for nonlinear models.
//!
//! Interior-point solvers keep every primal variable strictly inside its finite bounds
//! (`z_L < z < z_U`) at every iteration via initial bound pushing and the fraction-to-the-boundary
//! rule (Wächter & Biegler 2006, §2.2, §3.6). Domain-restricted operations whose operand is an
//! unbounded variable or a compound expression (such as `log(x - 1)`, `sqrt(h1 - h2)`,
//! `asin(a * b)`, or `(x + y)^0.5`) lack that protection, so a Newton step can jump outside the
//! real domain and trigger a [`crate::ErrorKind::DomainEvaluationError`].
//!
//! [`protect_domains`] enforces safe evaluation domains structurally through variable bounds:
//!
//! 1. **Direct variable operand** (`log(x)`, `sqrt(x)`, `asin(x)`): tightens `x`'s variable bounds
//!    in-place when `x` is a free variable and the tightened interval remains non-empty. Zero new
//!    variables and zero new constraints are added.
//! 2. **Compound expression operand** (`log(a - b)`, `sqrt(h1 - h2)`, `(x + y)^0.5`): introduces
//!    one deduplicated auxiliary variable `g` carrying the required domain bounds, adds the
//!    defining equality `g - expr = 0`, and rewrites the domain-restricted operation to take `g`.
//!    Because `g` is a primal variable, the IPM barrier keeps it strictly inside its domain on
//!    every iteration while preserving the user's original algebraic structure (for instance,
//!    log-linearized kinetics stay log-linearized).
//! 3. **Optional smooth `sqrt` reformulation** ([`SqrtReformulation::SmoothAux`]): explores
//!    replacing `sqrt(expr)` with an auxiliary variable `s >= 0` and smooth polynomial equality
//!    `s^2 - expr = 0`, removing the `1 / (2 sqrt(0))` derivative singularity at zero.
//!
//! Original variable indices (`0..original_vars`) and original constraint indices
//! (`0..original_constraints`) are preserved verbatim so solver outputs project back by simple
//! prefix slicing.

use std::collections::HashMap;

use crate::builder::{origin, ModelBuilder};
use crate::compile::{eval_binary, eval_func};
use crate::expr::{BinaryOp, Func, Node, UnaryOp};
use crate::ids::{EquationId, ExprId, VariableId};
use crate::model::{Model, ParameterRole, Values};

/// Default safe bound on arguments of `exp`, `sinh`, and `cosh` so both `exp(x)` (~`1.9e130`)
/// and its squared Jacobian/Hessian products stay safely finite in IEEE 754 `f64`.
pub const DEFAULT_OVERFLOW_LIMIT: f64 = 300.0;

/// How `sqrt(expr)` is protected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SqrtReformulation {
    /// Keep `sqrt(g)` and guard its argument with a variable bound `g >= 0` (tightening an
    /// existing variable or adding a guard variable `g = expr, g >= 0`). Preserves the exact
    /// algebraic structure of the model.
    #[default]
    BoundGuard,
    /// Replace `sqrt(expr)` with a nonnegative auxiliary variable `s >= 0` and the smooth
    /// polynomial equality `s^2 - expr = 0`. Removes the infinite derivative `sqrt'(0)` at the
    /// cost of introducing a quadratic equality constraint.
    SmoothAux,
}

/// Configuration for [`protect_domains`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DomainGuardOptions {
    /// Also guard `exp(a)`, `sinh(a)`, and `cosh(a)` (`|a| <= overflow_limit`) against IEEE 754
    /// `f64` overflow and flat underflow drift.
    pub guard_overflow: bool,
    /// Symmetric bound `[-overflow_limit, +overflow_limit]` used when `guard_overflow` is enabled
    /// (default: `300.0`).
    pub overflow_limit: f64,
    /// Strategy for protecting `sqrt`.
    pub sqrt_reformulation: SqrtReformulation,
}

impl Default for DomainGuardOptions {
    fn default() -> Self {
        Self {
            guard_overflow: true,
            overflow_limit: DEFAULT_OVERFLOW_LIMIT,
            sqrt_reformulation: SqrtReformulation::BoundGuard,
        }
    }
}

/// Description of one domain guard inserted by [`protect_domains`].
#[derive(Clone, Debug, PartialEq)]
pub enum DomainGuardKind {
    /// An existing free variable's bounds were tightened in-place.
    VariableTightened {
        /// Variable whose bounds were tightened.
        var: VariableId,
        /// Previous lower bound.
        old_lower: f64,
        /// Previous upper bound.
        old_upper: f64,
        /// Tightened lower bound.
        new_lower: f64,
        /// Tightened upper bound.
        new_upper: f64,
    },
    /// A new bounded auxiliary variable `aux` and equality `aux - expr = 0` were appended.
    AuxVariable {
        /// New guard variable.
        aux: VariableId,
        /// Defining equality constraint `aux - expr = 0`.
        constraint: EquationId,
        /// Guard lower bound.
        lower: f64,
        /// Guard upper bound.
        upper: f64,
    },
    /// `sqrt(expr)` was replaced by `aux >= 0` with smooth equality `aux^2 - expr = 0`.
    SmoothSqrt {
        /// Auxiliary variable `s >= 0`.
        aux: VariableId,
        /// Smooth defining equality `s^2 - expr = 0`.
        constraint: EquationId,
    },
}

/// Diagnostic record for one applied domain guard.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainGuardRecord {
    /// What transformation was applied.
    pub kind: DomainGuardKind,
    /// Operation that required the guard (e.g. `"log"`, `"sqrt"`, `"asin"`, `"pow"`, `"exp"`).
    pub reason: &'static str,
}

/// Result of [`protect_domains`].
#[derive(Clone, Debug)]
pub struct ProtectedModel {
    /// Transformed model with original variables at `0..original_vars` and original constraints
    /// at `0..original_constraints`.
    pub model: Model,
    /// Number of variables in the input model.
    pub original_vars: usize,
    /// Number of constraints in the input model.
    pub original_constraints: usize,
    /// Guards that were applied (empty when no modification was needed).
    pub guards: Vec<DomainGuardRecord>,
    /// Safe initial point for `model` (length `model.variables.len()`).
    pub initial_x: Vec<f64>,
}

impl ProtectedModel {
    /// True if any guard variable, smooth reformulation, or bound tightening was applied.
    pub fn was_modified(&self) -> bool {
        !self.guards.is_empty()
    }
}

/// Domain requirement `(lower, upper, reason)` for a node's operand, if any.
#[derive(Clone, Copy, Debug)]
struct Requirement {
    operand: ExprId,
    lower: f64,
    upper: f64,
    reason: &'static str,
    smooth_sqrt: bool,
}

/// Whether `b` is definitely an integer constant (constant literal or fixed scalar integer
/// parameter), so `a^b` allows negative bases `a < 0`.
fn is_definite_integer_exponent(model: &Model, b: ExprId, p: Option<&[f64]>) -> bool {
    match model.exprs.node(b) {
        Node::Const(c) => c.is_finite() && c.fract() == 0.0,
        Node::Param(pid) => {
            if !matches!(model.parameters[pid].role, ParameterRole::Fixed) {
                return false;
            }
            let v = p
                .and_then(|vals| vals.get(pid.index()).copied())
                .or_else(|| model.parameters[pid].values.scalar());
            v.is_some_and(|c| c.is_finite() && c.fract() == 0.0)
        }
        _ => false,
    }
}

fn node_requirement(
    model: &Model,
    node: Node,
    p: Option<&[f64]>,
    opts: &DomainGuardOptions,
) -> Option<Requirement> {
    match node {
        Node::Call(Func::Log, a) => Some(Requirement {
            operand: a,
            lower: 0.0,
            upper: f64::INFINITY,
            reason: "log",
            smooth_sqrt: false,
        }),
        Node::Call(Func::Log10, a) => Some(Requirement {
            operand: a,
            lower: 0.0,
            upper: f64::INFINITY,
            reason: "log10",
            smooth_sqrt: false,
        }),
        Node::Call(Func::Sqrt, a) => Some(Requirement {
            operand: a,
            lower: 0.0,
            upper: f64::INFINITY,
            reason: "sqrt",
            smooth_sqrt: opts.sqrt_reformulation == SqrtReformulation::SmoothAux,
        }),
        Node::Call(Func::Asin, a) => Some(Requirement {
            operand: a,
            lower: -1.0,
            upper: 1.0,
            reason: "asin",
            smooth_sqrt: false,
        }),
        Node::Call(Func::Acos, a) => Some(Requirement {
            operand: a,
            lower: -1.0,
            upper: 1.0,
            reason: "acos",
            smooth_sqrt: false,
        }),
        Node::Call(Func::Exp, a) if opts.guard_overflow => Some(Requirement {
            operand: a,
            lower: -opts.overflow_limit,
            upper: opts.overflow_limit,
            reason: "exp",
            smooth_sqrt: false,
        }),
        Node::Call(Func::Sinh, a) if opts.guard_overflow => Some(Requirement {
            operand: a,
            lower: -opts.overflow_limit,
            upper: opts.overflow_limit,
            reason: "sinh",
            smooth_sqrt: false,
        }),
        Node::Call(Func::Cosh, a) if opts.guard_overflow => Some(Requirement {
            operand: a,
            lower: -opts.overflow_limit,
            upper: opts.overflow_limit,
            reason: "cosh",
            smooth_sqrt: false,
        }),
        Node::Binary(BinaryOp::Pow, a, b) => {
            if is_definite_integer_exponent(model, b, p) {
                None
            } else {
                Some(Requirement {
                    operand: a,
                    lower: 0.0,
                    upper: f64::INFINITY,
                    reason: "pow",
                    smooth_sqrt: false,
                })
            }
        }
        _ => None,
    }
}

/// Compute `free_dep[i]` = true iff expression node `i` depends on at least one free variable
/// (`lower < upper`).
fn free_variable_dependencies(model: &Model) -> Vec<bool> {
    let nodes = model.exprs.nodes();
    let mut dep = vec![false; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        dep[i] = match *node {
            Node::Var(v) => model.variables[v].lower < model.variables[v].upper,
            Node::Const(_) | Node::Param(_) | Node::Deriv(_) => false,
            Node::Unary(_, a) | Node::Call(_, a) | Node::Table1(_, a) => dep[a.index()],
            Node::Binary(_, a, b) | Node::Table2(_, a, b) => dep[a.index()] || dep[b.index()],
        };
    }
    dep
}

/// Reachable expression nodes from constraints and objectives (the optimization problem itself).
fn solver_reachable(model: &Model) -> Vec<bool> {
    let roots: Vec<ExprId> = model
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(model.objectives.values().map(|o| o.expr))
        .collect();
    model.exprs.reachable(&roots)
}

/// Safe interior point inside `(lo, hi)` given a candidate value `val`.
fn safe_interior(val: Option<f64>, lo: f64, hi: f64) -> f64 {
    if let Some(v) = val {
        if v.is_finite() && v > lo && v < hi {
            return v;
        }
    }
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => 0.5 * (lo + hi),
        (true, false) => lo + 1.0,
        (false, true) => {
            if hi > 0.0 {
                0.0
            } else {
                hi - 1.0
            }
        }
        (false, false) => 0.0,
    }
}

/// Best-effort topological evaluation of `model.exprs` at `(x, p)` for initializing auxiliary
/// guard variables. Nodes that fault evaluate to `None` without aborting the pass.
fn best_effort_eval(model: &Model, x: &[f64], p: &[f64]) -> Vec<Option<f64>> {
    let nodes = model.exprs.nodes();
    let mut vals = vec![None; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        vals[i] = match *node {
            Node::Const(c) => c.is_finite().then_some(c),
            Node::Var(v) => x.get(v.index()).copied().filter(|v| v.is_finite()),
            Node::Param(pid) => p.get(pid.index()).copied().filter(|v| v.is_finite()),
            Node::Deriv(_) => None,
            Node::Unary(UnaryOp::Neg, a) => vals[a.index()].map(|v| -v),
            Node::Binary(op, a, b) => match (vals[a.index()], vals[b.index()]) {
                (Some(va), Some(vb)) => eval_binary(op, va, vb).ok(),
                _ => None,
            },
            Node::Call(f, a) => vals[a.index()].and_then(|va| eval_func(f, va).ok()),
            Node::Table1(t, a) => vals[a.index()]
                .and_then(|va| model.tables.get(t.index()).map(|tb| tb.eval1(va).0))
                .filter(|v| v.is_finite()),
            Node::Table2(t, a, b) => match (vals[a.index()], vals[b.index()]) {
                (Some(va), Some(vb)) => model
                    .tables
                    .get(t.index())
                    .map(|tb| tb.eval2(va, vb).v)
                    .filter(|v| v.is_finite()),
                _ => None,
            },
        };
    }
    vals
}

/// Conservative interval `[lo, hi]` for each expression node derived solely from variable bounds
/// and fixed parameter values. Returns `(-inf, +inf)` whenever an endpoint cannot be proven
/// finite. Because the interior-point solver keeps every primal variable strictly inside its
/// bounds on every iteration, any operand whose conservative interval lies strictly inside a
/// function's smooth domain needs no redundant implicit auxiliary variable.
fn interval_bounds(model: &Model, p: Option<&[f64]>) -> Vec<(f64, f64)> {
    const ALL: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
    let nodes = model.exprs.nodes();
    let mut iv = vec![ALL; nodes.len()];
    let add_iv = |(a, b): (f64, f64), (c, d): (f64, f64)| -> (f64, f64) {
        let lo = a + c;
        let hi = b + d;
        if lo.is_nan() || hi.is_nan() {
            ALL
        } else {
            (lo, hi)
        }
    };
    let sub_iv = |(a, b): (f64, f64), (c, d): (f64, f64)| -> (f64, f64) {
        let lo = a - d;
        let hi = b - c;
        if lo.is_nan() || hi.is_nan() {
            ALL
        } else {
            (lo, hi)
        }
    };
    let sq_iv = |(a, b): (f64, f64)| -> (f64, f64) {
        if a.is_finite() && b.is_finite() {
            let (a2, b2) = (a * a, b * b);
            if a <= 0.0 && b >= 0.0 {
                (0.0, a2.max(b2))
            } else {
                (a2.min(b2), a2.max(b2))
            }
        } else {
            (0.0, f64::INFINITY)
        }
    };
    let mul_iv = |(a, b): (f64, f64), (c, d): (f64, f64)| -> (f64, f64) {
        if a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite() {
            let prods = [a * c, a * d, b * c, b * d];
            let lo = prods.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = prods.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if lo.is_finite() && hi.is_finite() {
                return (lo, hi);
            }
        }
        ALL
    };
    let div_iv = |(a, b): (f64, f64), (c, d): (f64, f64)| -> (f64, f64) {
        if a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite() && (c > 0.0 || d < 0.0)
        {
            let quots = [a / c, a / d, b / c, b / d];
            let lo = quots.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = quots.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if lo.is_finite() && hi.is_finite() {
                return (lo, hi);
            }
        }
        ALL
    };

    for (i, node) in nodes.iter().enumerate() {
        iv[i] = match *node {
            Node::Const(c) => {
                if c.is_finite() {
                    (c, c)
                } else {
                    ALL
                }
            }
            Node::Var(v) => {
                let var = &model.variables[v];
                if var.lower <= var.upper {
                    (var.lower, var.upper)
                } else {
                    ALL
                }
            }
            Node::Param(pid) => {
                let param = &model.parameters[pid];
                if matches!(param.role, ParameterRole::Fixed) {
                    let v = p
                        .and_then(|vals| vals.get(pid.index()).copied())
                        .or_else(|| param.values.scalar());
                    match v {
                        Some(c) if c.is_finite() => (c, c),
                        _ => ALL,
                    }
                } else if param.lower <= param.upper {
                    (param.lower, param.upper)
                } else {
                    ALL
                }
            }
            Node::Unary(UnaryOp::Neg, a) => {
                let (lo, hi) = iv[a.index()];
                (-hi, -lo)
            }
            Node::Binary(BinaryOp::Add, a, b) => add_iv(iv[a.index()], iv[b.index()]),
            Node::Binary(BinaryOp::Sub, a, b) => sub_iv(iv[a.index()], iv[b.index()]),
            Node::Binary(BinaryOp::Mul, a, b) => {
                if a == b {
                    sq_iv(iv[a.index()])
                } else {
                    mul_iv(iv[a.index()], iv[b.index()])
                }
            }
            Node::Binary(BinaryOp::Div, a, b) => div_iv(iv[a.index()], iv[b.index()]),
            Node::Binary(BinaryOp::Pow, a, b) => {
                let (la, ha) = iv[a.index()];
                if let Node::Const(e) = model.exprs.node(b) {
                    if e.is_finite() && e.fract() == 0.0 && e > 0.0 && e <= 16.0 {
                        let k = e as i32;
                        if k % 2 == 0 {
                            if la.is_finite() && ha.is_finite() {
                                let (p1, p2) = (la.powi(k), ha.powi(k));
                                if la <= 0.0 && ha >= 0.0 {
                                    (0.0, p1.max(p2))
                                } else {
                                    (p1.min(p2), p1.max(p2))
                                }
                            } else {
                                (0.0, f64::INFINITY)
                            }
                        } else if la.is_finite() && ha.is_finite() {
                            let (p1, p2) = (la.powi(k), ha.powi(k));
                            if p1.is_finite() && p2.is_finite() {
                                (p1, p2)
                            } else {
                                ALL
                            }
                        } else {
                            ALL
                        }
                    } else {
                        ALL
                    }
                } else {
                    ALL
                }
            }
            Node::Call(f, a) => {
                let (la, ha) = iv[a.index()];
                match f {
                    Func::Abs => {
                        if la.is_finite() && ha.is_finite() {
                            let lo = if la <= 0.0 && ha >= 0.0 {
                                0.0
                            } else {
                                la.abs().min(ha.abs())
                            };
                            (lo, la.abs().max(ha.abs()))
                        } else {
                            (0.0, f64::INFINITY)
                        }
                    }
                    Func::Exp => {
                        if la.is_finite() && ha.is_finite() && ha <= 300.0 {
                            (la.exp(), ha.exp())
                        } else {
                            (0.0, f64::INFINITY)
                        }
                    }
                    Func::Log if la.is_finite() && la > 0.0 && ha.is_finite() => (la.ln(), ha.ln()),
                    Func::Log10 if la.is_finite() && la > 0.0 && ha.is_finite() => {
                        (la.log10(), ha.log10())
                    }
                    Func::Sqrt if la.is_finite() && la >= 0.0 && ha.is_finite() => {
                        (la.sqrt(), ha.sqrt())
                    }
                    Func::Sin | Func::Cos | Func::Tanh => (-1.0, 1.0),
                    Func::Sigmoid => (0.0, 1.0),
                    Func::Cosh => (1.0, f64::INFINITY),
                    _ => ALL,
                }
            }
            Node::Deriv(_) | Node::Table1(..) | Node::Table2(..) => ALL,
        };
    }
    iv
}

/// True iff conservative interval bounds `[lo, hi]` strictly guarantee that `operand` always
/// stays inside the smooth safe domain of `req` for every feasible iterate, so an implicit
/// auxiliary guard variable would be strictly redundant.
fn is_provably_safe(req: &Requirement, (lo, hi): (f64, f64)) -> bool {
    if req.smooth_sqrt {
        return false;
    }
    let lo_ok = if req.lower.is_finite() {
        lo.is_finite() && lo > req.lower
    } else {
        true
    };
    let hi_ok = if req.upper.is_finite() {
        hi.is_finite() && hi < req.upper
    } else {
        true
    };
    lo_ok && hi_ok
}

/// Fast O(nodes) check: true iff [`protect_domains`] would tighten at least one variable bound or
/// introduce at least one auxiliary guard variable on `model`.
pub fn needs_domain_guard(model: &Model, p: Option<&[f64]>, opts: &DomainGuardOptions) -> bool {
    let reach = solver_reachable(model);
    let free_dep = free_variable_dependencies(model);
    let iv = interval_bounds(model, p);
    for (i, &node) in model.exprs.nodes().iter().enumerate() {
        if !reach[i] {
            continue;
        }
        let Some(req) = node_requirement(model, node, p, opts) else {
            continue;
        };
        if !free_dep[req.operand.index()] {
            continue;
        }
        if req.smooth_sqrt {
            return true;
        }
        if is_provably_safe(&req, iv[req.operand.index()]) {
            continue;
        }
        match model.exprs.node(req.operand) {
            Node::Var(v) => {
                let var = &model.variables[v];
                let new_lo = var.lower.max(req.lower);
                let new_hi = var.upper.min(req.upper);
                if (new_lo > var.lower || new_hi < var.upper) && new_lo < new_hi {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

/// Apply standard numerical domain protection to a static [`Model`].
///
/// Original variable indices (`0..original_vars`) and original constraint indices
/// (`0..original_constraints`) are preserved unchanged; any new auxiliary guard variables and
/// defining equalities are appended after them.
pub fn protect_domains(
    model: &Model,
    x0: Option<&[f64]>,
    p: Option<&[f64]>,
    opts: &DomainGuardOptions,
) -> ProtectedModel {
    let original_vars = model.variables.len();
    let original_constraints = model.constraints.len();

    let mut init_x: Vec<f64> = match x0 {
        Some(xs) => xs.to_vec(),
        None => model
            .variables
            .values()
            .map(|v| v.initial.scalar().unwrap_or(0.0))
            .collect(),
    };
    let param_vals: Vec<f64> = match p {
        Some(ps) => ps.to_vec(),
        None => model
            .parameters
            .values()
            .map(|q| q.values.scalar().unwrap_or(0.0))
            .collect(),
    };

    if !needs_domain_guard(model, Some(&param_vals), opts) {
        return ProtectedModel {
            model: model.clone(),
            original_vars,
            original_constraints,
            guards: Vec::new(),
            initial_x: init_x,
        };
    }

    let reach = solver_reachable(model);
    let free_dep = free_variable_dependencies(model);
    let iv = interval_bounds(model, Some(&param_vals));
    let node_vals = best_effort_eval(model, &init_x, &param_vals);

    // 1. Collect merged domain requirements per operand expression (and mark smooth-sqrt nodes).
    let mut var_reqs: HashMap<VariableId, (f64, f64, &'static str)> = HashMap::new();
    let mut expr_reqs: HashMap<ExprId, (f64, f64, &'static str)> = HashMap::new();
    let mut smooth_sqrt_nodes: HashMap<ExprId, bool> = HashMap::new();

    for (i, &node) in model.exprs.nodes().iter().enumerate() {
        if !reach[i] {
            continue;
        }
        let Some(req) = node_requirement(model, node, Some(&param_vals), opts) else {
            continue;
        };
        if !free_dep[req.operand.index()] {
            continue;
        }
        if req.smooth_sqrt {
            smooth_sqrt_nodes.insert(ExprId(i as u32), true);
            continue;
        }
        if is_provably_safe(&req, iv[req.operand.index()]) {
            continue;
        }
        match model.exprs.node(req.operand) {
            Node::Var(v) => {
                let entry =
                    var_reqs
                        .entry(v)
                        .or_insert((f64::NEG_INFINITY, f64::INFINITY, req.reason));
                entry.0 = entry.0.max(req.lower);
                entry.1 = entry.1.min(req.upper);
            }
            _ => {
                let entry = expr_reqs.entry(req.operand).or_insert((
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    req.reason,
                ));
                entry.0 = entry.0.max(req.lower);
                entry.1 = entry.1.min(req.upper);
            }
        }
    }

    // 2. Build the new model with identical original variables, parameters, constants, tables,
    //    metadata, and tightened bounds for direct variable operands.
    let mut b = ModelBuilder::new();
    let mut guards = Vec::new();

    for t in &model.tables {
        b.add_table(t.clone());
    }
    for c in model.constants.values() {
        b.constant(c.name.clone(), c.value);
    }
    for param in model.parameters.values() {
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
    for (vid, var) in model.variables.iter() {
        let mut lo = var.lower;
        let mut hi = var.upper;
        if let Some(&(req_lo, req_hi, reason)) = var_reqs.get(&vid) {
            let new_lo = lo.max(req_lo);
            let new_hi = hi.min(req_hi);
            if (new_lo > lo || new_hi < hi) && new_lo < new_hi {
                guards.push(DomainGuardRecord {
                    kind: DomainGuardKind::VariableTightened {
                        var: vid,
                        old_lower: lo,
                        old_upper: hi,
                        new_lower: new_lo,
                        new_upper: new_hi,
                    },
                    reason,
                });
                lo = new_lo;
                hi = new_hi;
                if let Some(x_val) = init_x.get_mut(vid.index()) {
                    *x_val = safe_interior(Some(*x_val), lo, hi);
                }
            }
        }
        let init_val = init_x
            .get(vid.index())
            .copied()
            .unwrap_or_else(|| var.initial.scalar().unwrap_or(0.0));
        let new_vid = b.variable(
            var.name.clone(),
            init_val,
            lo.is_finite().then_some(lo),
            hi.is_finite().then_some(hi),
        );
        if !matches!(var.initial, Values::Scalar(_)) {
            b.set_variable_values(new_vid, var.initial.clone());
        }
        debug_assert_eq!(new_vid, vid);
    }

    // 3. Rebuild expressions in topological order, creating auxiliary guard variables on demand.
    //    Guard defining equalities are deferred until after all original constraints so original
    //    constraint indices `0..original_constraints` are preserved verbatim.
    let all_roots: Vec<ExprId> = model
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(model.objectives.values().map(|o| o.expr))
        .chain(model.intermediates.values().map(|it| it.expr))
        .collect();
    let all_reach = model.exprs.reachable(&all_roots);

    let nodes = model.exprs.nodes();
    let mut mapped: Vec<Option<ExprId>> = vec![None; nodes.len()];
    let mut aux_for_expr: HashMap<ExprId, VariableId> = HashMap::new();
    // Deferred equalities: (aux_var, defining_expr_or_rhs, is_smooth_sqrt, lower, upper, reason)
    let mut deferred_eqs: Vec<(VariableId, ExprId, bool, f64, f64, &'static str)> = Vec::new();
    let mut guard_counter: usize = 0;

    let get_aux = |orig_operand: ExprId,
                   mapped_operand: ExprId,
                   b: &mut ModelBuilder,
                   aux_for_expr: &mut HashMap<ExprId, VariableId>,
                   deferred_eqs: &mut Vec<(VariableId, ExprId, bool, f64, f64, &'static str)>,
                   init_x: &mut Vec<f64>,
                   guard_counter: &mut usize|
     -> ExprId {
        if let Some(&req) = expr_reqs.get(&orig_operand) {
            let (lo, hi, reason) = req;
            if lo < hi {
                let vid = *aux_for_expr.entry(orig_operand).or_insert_with(|| {
                    let g0 = safe_interior(node_vals[orig_operand.index()], lo, hi);
                    let idx = *guard_counter;
                    *guard_counter += 1;
                    let v = b.variable(
                        format!("__dg_{idx}"),
                        g0,
                        lo.is_finite().then_some(lo),
                        hi.is_finite().then_some(hi),
                    );
                    init_x.push(g0);
                    deferred_eqs.push((v, mapped_operand, false, lo, hi, reason));
                    v
                });
                return b.var(vid);
            }
        }
        mapped_operand
    };

    for (i, &node) in nodes.iter().enumerate() {
        if !all_reach[i] {
            continue;
        }
        let orig_id = ExprId(i as u32);
        let m = |e: ExprId, mapped: &[Option<ExprId>]| mapped[e.index()].expect("child mapped");
        let rebuilt = match node {
            Node::Const(c) => b.num(c),
            Node::Var(v) => b.var(v),
            Node::Param(pid) => b.param(pid),
            Node::Deriv(v) => b.deriv(v),
            Node::Unary(UnaryOp::Neg, a) => {
                let ma = m(a, &mapped);
                b.neg(ma)
            }
            Node::Binary(BinaryOp::Pow, a, exp) => {
                let ma = m(a, &mapped);
                let mb = m(exp, &mapped);
                let base =
                    if reach[i] && !is_definite_integer_exponent(model, exp, Some(&param_vals)) {
                        get_aux(
                            a,
                            ma,
                            &mut b,
                            &mut aux_for_expr,
                            &mut deferred_eqs,
                            &mut init_x,
                            &mut guard_counter,
                        )
                    } else {
                        ma
                    };
                b.pow(base, mb)
            }
            Node::Binary(op, a, c) => {
                let ma = m(a, &mapped);
                let mc = m(c, &mapped);
                b.binary(op, ma, mc)
            }
            Node::Call(Func::Sqrt, a) if smooth_sqrt_nodes.contains_key(&orig_id) => {
                let ma = m(a, &mapped);
                let s0 = match node_vals[a.index()] {
                    Some(v) if v > 0.0 && v.is_finite() => v.sqrt(),
                    _ => 1.0,
                };
                let idx = guard_counter;
                guard_counter += 1;
                let sv = b.variable(format!("__dg_sqrt_{idx}"), s0, Some(0.0), None);
                init_x.push(s0);
                deferred_eqs.push((sv, ma, true, 0.0, f64::INFINITY, "sqrt"));
                b.var(sv)
            }
            Node::Call(f, a) => {
                let ma = m(a, &mapped);
                let arg = if reach[i]
                    && node_requirement(model, node, Some(&param_vals), opts).is_some()
                {
                    get_aux(
                        a,
                        ma,
                        &mut b,
                        &mut aux_for_expr,
                        &mut deferred_eqs,
                        &mut init_x,
                        &mut guard_counter,
                    )
                } else {
                    ma
                };
                b.call(f, arg)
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
        mapped[i] = Some(rebuilt);
    }

    let get = |e: ExprId| mapped[e.index()].expect("root mapped");

    // 4. Re-add original constraints in exact declaration order (`0..original_constraints`).
    for c in model.constraints.values() {
        let eq = b
            .constrain(get(c.expr), c.lower, c.upper, c.origin.clone())
            .expect("original constraint bounds valid");
        b.set_constraint_role(eq, c.role);
        if c.is_soft() {
            b.set_constraint_priority(eq, c.priority, c.priority_weight);
        }
    }

    // 5. Append guard defining equalities (`original_constraints..`).
    for (idx, (aux, rhs, is_smooth_sqrt, lo, hi, reason)) in deferred_eqs.into_iter().enumerate() {
        let av = b.var(aux);
        let lhs = if is_smooth_sqrt {
            let two = b.num(2.0);
            b.pow(av, two)
        } else {
            av
        };
        let label = if is_smooth_sqrt {
            format!("__domain_guard_sqrt_{idx}")
        } else {
            format!("__domain_guard_{idx}")
        };
        let eq = b.equal(lhs, rhs, origin(label, Some(reason)));
        b.set_constraint_role(eq, crate::model::ConstraintRole::DomainGuard);
        let kind = if is_smooth_sqrt {
            DomainGuardKind::SmoothSqrt {
                aux,
                constraint: eq,
            }
        } else {
            DomainGuardKind::AuxVariable {
                aux,
                constraint: eq,
                lower: lo,
                upper: hi,
            }
        };
        guards.push(DomainGuardRecord { kind, reason });
    }

    // 6. Re-add objectives, intermediates, and auxiliary model metadata.
    for o in model.objectives.values() {
        b.objective(get(o.expr), o.sense, o.origin.clone());
    }
    for it in model.intermediates.values() {
        b.intermediate(it.name.clone(), get(it.expr));
    }
    for c in &model.controls {
        b.set_control(c.var, c.spec);
    }
    for pin in &model.pins {
        b.pin(pin.clone());
    }
    for est in &model.estimates {
        b.set_estimate(
            est.var,
            est.spec,
            est.measurements.clone(),
            est.prior.clone(),
        );
    }
    for (val, orig) in &model.objective_constants {
        b.objective_constant(*val, orig.clone());
    }
    for comp in &model.complementarity {
        b.complementarity_slot(comp.slot, comp.origin.clone(), comp.elastic);
    }
    for r in &model.recurrences {
        b.recurrence(r.clone());
    }
    for &t in &model.integers {
        b.integer(t);
    }

    ProtectedModel {
        model: b.finish(),
        original_vars,
        original_constraints,
        guards,
        initial_x: init_x,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Sense;

    #[test]
    fn polynomial_model_needs_no_domain_guard() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let xe = b.var(x);
        let two = b.num(2.0);
        let sq = b.pow(xe, two);
        b.objective(sq, Sense::Minimize, origin("obj", None));
        let m = b.finish();
        assert!(!needs_domain_guard(
            &m,
            None,
            &DomainGuardOptions::default()
        ));
        let pm = protect_domains(&m, None, None, &DomainGuardOptions::default());
        assert!(!pm.was_modified());
        assert_eq!(pm.model.variables.len(), 1);
        assert_eq!(pm.model.constraints.len(), 0);
    }

    #[test]
    fn direct_variable_log_tightens_bound_without_adding_variables() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", -2.0, None, None);
        let xe = b.var(x);
        let lx = b.call(Func::Log, xe);
        b.objective(lx, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let pm = protect_domains(&m, None, None, &DomainGuardOptions::default());
        assert!(pm.was_modified());
        assert_eq!(pm.model.variables.len(), 1);
        assert_eq!(pm.model.constraints.len(), 0);
        assert_eq!(pm.model.variables[x].lower, 0.0);
        assert!(pm.initial_x[0] > 0.0, "initial x nudged into domain");
    }

    #[test]
    fn compound_log_and_sqrt_share_one_deduplicated_aux_guard() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let xe = b.var(x);
        let one = b.num(1.0);
        let arg = b.sub(xe, one); // x - 1 = -1 at x0 = 0
        let f1 = b.call(Func::Log, arg);
        let f2 = b.call(Func::Sqrt, arg);
        let sum = b.add(f1, f2);
        b.objective(sum, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let pm = protect_domains(&m, None, None, &DomainGuardOptions::default());
        assert!(pm.was_modified());
        assert_eq!(pm.original_vars, 1);
        assert_eq!(pm.model.variables.len(), 2, "only one shared aux guard");
        assert_eq!(pm.model.constraints.len(), 1);
        let g = VariableId(1);
        assert_eq!(pm.model.variables[g].lower, 0.0);
        assert!(pm.initial_x[1] > 0.0);
    }

    #[test]
    fn nested_log_of_sqrt_guards_both_layers_topologically() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let xe = b.var(x);
        let one = b.num(1.0);
        let inner = b.sub(xe, one);
        let s = b.call(Func::Sqrt, inner);
        let half = b.num(0.5);
        let outer = b.sub(s, half);
        let f = b.call(Func::Log, outer);
        b.objective(f, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let pm = protect_domains(&m, None, None, &DomainGuardOptions::default());
        assert_eq!(pm.model.variables.len(), 3, "x + inner guard + outer guard");
        assert_eq!(pm.model.constraints.len(), 2);
        assert!(pm.initial_x[1] > 0.0);
        assert!(pm.initial_x[2] > 0.0);
    }

    #[test]
    fn smooth_sqrt_option_creates_quadratic_equality() {
        let mut b = ModelBuilder::new();
        let y = b.variable("y", 0.0, None, None);
        let ye = b.var(y);
        let yy = b.mul(ye, ye);
        let s = b.call(Func::Sqrt, yy);
        b.objective(s, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let opts = DomainGuardOptions {
            sqrt_reformulation: SqrtReformulation::SmoothAux,
            ..DomainGuardOptions::default()
        };
        let pm = protect_domains(&m, None, None, &opts);
        assert_eq!(pm.model.variables.len(), 2);
        assert_eq!(pm.model.constraints.len(), 1);
        assert!(matches!(
            pm.guards[0].kind,
            DomainGuardKind::SmoothSqrt { .. }
        ));
    }

    #[test]
    fn asin_guards_operand_to_unit_interval() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 5.0, None, None);
        let xe = b.var(x);
        let f = b.call(Func::Asin, xe);
        b.objective(f, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        let pm = protect_domains(&m, None, None, &DomainGuardOptions::default());
        assert_eq!(pm.model.variables[x].lower, -1.0);
        assert_eq!(pm.model.variables[x].upper, 1.0);
        assert!(pm.initial_x[0] > -1.0 && pm.initial_x[0] < 1.0);
    }

    #[test]
    fn bounded_arrhenius_intermediate_needs_no_implicit_domain_guard() {
        // Arrhenius rate k = 1e6 * exp(-5000 / T) with T in [250, 600] -> exponent in [-20, -8.33]
        // strictly inside (-300, 300), and log(T^2 + 1) strictly positive: zero implicit aux vars!
        let mut b = ModelBuilder::new();
        let t = b.variable("T", 350.0, Some(250.0), Some(600.0));
        let te = b.var(t);
        let neg_ea = b.num(-5000.0);
        let arg = b.div(neg_ea, te);
        let e_arg = b.call(Func::Exp, arg);
        let k0 = b.num(1e6);
        let k_expr = b.mul(k0, e_arg);
        let k_id = b.intermediate("k", k_expr);

        let t2 = b.mul(te, te);
        let one = b.num(1.0);
        let pos = b.add(t2, one);
        let lg = b.call(Func::Log, pos);
        let obj = b.add(b.inter(k_id), lg);
        b.objective(obj, Sense::Minimize, origin("obj", None));
        let m = b.finish();

        assert!(!needs_domain_guard(
            &m,
            None,
            &DomainGuardOptions::default()
        ));
        let pm = protect_domains(&m, None, None, &DomainGuardOptions::default());
        assert!(!pm.was_modified());
        assert_eq!(pm.model.variables.len(), 1);
        assert_eq!(pm.model.constraints.len(), 0);
    }
}
