//! Compilation of a [`Model`] into a reusable evaluation tape (spec §5.3 items 7–8, §5.4).
//!
//! The tape contains only nodes reachable from constraints, objectives, and intermediates, in
//! topological order. Evaluation is a single forward sweep into a caller-owned [`Workspace`],
//! so repeated evaluations allocate nothing (spec §1.2 item 11).
//!
//! Domain handling (spec §5.4): every operation checks its domain and every result is checked
//! for finiteness. Violations return [`ErrorKind::DomainEvaluationError`] naming the operation,
//! its argument values, and the first constraint/objective/intermediate that uses the node.
//! Invalid values are never replaced by zero.

use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::expr::{BinaryOp, Func, Node, UnaryOp};
use crate::ids::ExprId;
use crate::model::{Model, Sense};

/// A domain violation detected while evaluating one operation.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainFault(pub String);

/// Evaluate a binary operation with domain checks.
pub fn eval_binary(op: BinaryOp, a: f64, b: f64) -> Result<f64, DomainFault> {
    let v = match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => {
            if b == 0.0 {
                return Err(DomainFault(format!("division by zero ({a} / 0)")));
            }
            a / b
        }
        BinaryOp::Pow => {
            if a < 0.0 && b.fract() != 0.0 {
                return Err(DomainFault(format!(
                    "negative base with non-integer exponent ({a} ^ {b})"
                )));
            }
            if a == 0.0 && b < 0.0 {
                return Err(DomainFault(format!(
                    "zero base with negative exponent (0 ^ {b})"
                )));
            }
            a.powf(b)
        }
    };
    finite(v, || format!("{a} {} {b}", op.symbol()))
}

/// Evaluate an elementary function with domain checks.
pub fn eval_func(f: Func, x: f64) -> Result<f64, DomainFault> {
    let v = match f {
        Func::Abs => x.abs(),
        Func::Exp => x.exp(),
        Func::Log | Func::Log10 => {
            if x <= 0.0 {
                return Err(DomainFault(format!(
                    "{} of non-positive value ({x})",
                    f.name()
                )));
            }
            if f == Func::Log {
                x.ln()
            } else {
                x.log10()
            }
        }
        Func::Sqrt => {
            if x < 0.0 {
                return Err(DomainFault(format!("sqrt of negative value ({x})")));
            }
            x.sqrt()
        }
        Func::Sin => x.sin(),
        Func::Cos => x.cos(),
        Func::Tan => x.tan(),
        Func::Asin | Func::Acos => {
            if !(-1.0..=1.0).contains(&x) {
                return Err(DomainFault(format!("{} outside [-1, 1] ({x})", f.name())));
            }
            if f == Func::Asin {
                x.asin()
            } else {
                x.acos()
            }
        }
        Func::Atan => x.atan(),
        Func::Sinh => x.sinh(),
        Func::Cosh => x.cosh(),
        Func::Tanh => x.tanh(),
        Func::Erf => libm::erf(x),
        Func::Erfc => libm::erfc(x),
        Func::Sigmoid => {
            // Numerically stable logistic function.
            if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            }
        }
    };
    finite(v, || format!("{}({x})", f.name()))
}

/// A table call must name an existing table with that many arguments.
fn check_table(model: &Model, t: crate::table::TableId, arity: usize) -> Result<(), ModelError> {
    match model.tables.get(t.index()) {
        Some(x) if x.arity() == arity => Ok(()),
        _ => Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "table {} is missing or does not take {arity} argument(s)",
                t.0
            ),
        )
        .into()),
    }
}

fn finite(v: f64, what: impl FnOnce() -> String) -> Result<f64, DomainFault> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(DomainFault(format!(
            "non-finite result {v} from {}",
            what()
        )))
    }
}

/// One tape instruction. Operands are tape slot indices, always smaller than the instruction's
/// own slot (topological order). Exposed read-only so derivative passes (`gekko-rs-autodiff`)
/// can walk the same tape the evaluator uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TapeOp {
    /// Literal constant.
    Const(f64),
    /// Variable by dense index.
    Var(u32),
    /// Parameter by dense index.
    Param(u32),
    /// Negation of a slot.
    Neg(u32),
    /// Binary operation of two slots.
    Bin(BinaryOp, u32, u32),
    /// Elementary function of a slot.
    Call(Func, u32),
    /// One-argument table (index into [`Model::tables`]) of a slot.
    Table1(u32, u32),
    /// Two-argument table of two slots.
    Table2(u32, u32, u32),
}

use TapeOp as Instr;

#[derive(Clone, Copy, Debug)]
enum Owner {
    Constraint(usize),
    Objective(usize),
    Intermediate(usize),
}

/// Reusable scratch memory for evaluation.
#[derive(Clone, Debug, Default)]
pub struct Workspace {
    slots: Vec<f64>,
}

impl Workspace {
    /// Slot values from the most recent successful [`CompiledModel::sweep`].
    pub fn values(&self) -> &[f64] {
        &self.slots
    }
}

/// A compiled, reusable evaluation plan for a [`Model`].
#[derive(Clone, Debug)]
pub struct CompiledModel {
    model: Model,
    tape: Vec<Instr>,
    owner: Vec<Option<Owner>>,
    con_slots: Vec<u32>,
    obj_slots: Vec<(u32, Sense)>,
    int_slots: Vec<u32>,
    reduction_options: crate::reduce::ReductionOptions,
    reduction_stats: crate::reduce::ReductionStats,
}

impl CompiledModel {
    /// Compile a model with default mathematical tape reductions enabled
    /// ([`crate::reduce::ReductionOptions::default`]).
    ///
    /// Errors if the model contains constructs that cannot be evaluated pointwise yet (time
    /// derivatives need dynamic transcription, Phase 5).
    pub fn new(model: Model) -> Result<Self, ModelError> {
        Self::new_with_options(model, crate::reduce::ReductionOptions::default())
    }

    /// Compile a model without mathematical tape reductions
    /// ([`crate::reduce::ReductionOptions::disabled`]).
    pub fn new_unreduced(model: Model) -> Result<Self, ModelError> {
        Self::new_with_options(model, crate::reduce::ReductionOptions::disabled())
    }

    /// Compile a model with explicit [`crate::reduce::ReductionOptions`].
    pub fn new_with_options(
        model: Model,
        reduction_options: crate::reduce::ReductionOptions,
    ) -> Result<Self, ModelError> {
        let roots_con: Vec<ExprId> = model.constraints.values().map(|c| c.expr).collect();
        let roots_obj: Vec<ExprId> = model.objectives.values().map(|o| o.expr).collect();
        let roots_int: Vec<ExprId> = model.intermediates.values().map(|i| i.expr).collect();
        let all: Vec<ExprId> = roots_con
            .iter()
            .chain(&roots_obj)
            .chain(&roots_int)
            .copied()
            .collect();
        let mark = model.exprs.reachable(&all);

        // First owner of each node, for diagnostics.
        let n = model.exprs.len();
        let mut owner_by_node: Vec<Option<Owner>> = vec![None; n];
        type Group<'a> = (&'a [ExprId], fn(usize) -> Owner);
        let groups: [Group<'_>; 3] = [
            (&roots_con, Owner::Constraint),
            (&roots_obj, Owner::Objective),
            (&roots_int, Owner::Intermediate),
        ];
        // One DFS per root that stops at nodes already owned: their descendants were owned by
        // the same earlier DFS, so the total cost is O(nodes), not O(roots x nodes).
        let mut stack = Vec::new();
        for (roots, mk) in groups {
            for (k, r) in roots.iter().enumerate() {
                stack.push(*r);
                while let Some(e) = stack.pop() {
                    let i = e.index();
                    if owner_by_node[i].is_some() {
                        continue;
                    }
                    owner_by_node[i] = Some(mk(k));
                    stack.extend(model.exprs.node(e).children().into_iter().flatten());
                }
            }
        }

        let mut slot_of = vec![u32::MAX; n];
        let mut tape = Vec::new();
        let mut owner = Vec::new();
        for (i, node) in model.exprs.nodes().iter().enumerate() {
            if !mark[i] {
                continue;
            }
            let s = |e: ExprId| slot_of[e.index()];
            let ins = match *node {
                Node::Const(c) => Instr::Const(c),
                Node::Var(v) => Instr::Var(v.0),
                Node::Param(p) => Instr::Param(p.0),
                Node::Unary(UnaryOp::Neg, a) => Instr::Neg(s(a)),
                Node::Binary(op, a, b) => Instr::Bin(op, s(a), s(b)),
                Node::Call(f, a) => Instr::Call(f, s(a)),
                Node::Table1(t, a) => {
                    check_table(&model, t, 1)?;
                    Instr::Table1(t.0, s(a))
                }
                Node::Table2(t, a, b) => {
                    check_table(&model, t, 2)?;
                    Instr::Table2(t.0, s(a), s(b))
                }
                Node::Deriv(v) => {
                    let mut d = Diagnostic::new(
                        ErrorKind::UnsupportedFeature,
                        format!(
                            "time derivative of '{}' cannot be evaluated pointwise; dynamic modes arrive in Phase 5",
                            model.variables[v].name
                        ),
                    )
                    .feature("expr.derivative");
                    if let Some(o) = owner_by_node[i] {
                        d = attach_owner(&model, o, d);
                    }
                    return Err(d.into());
                }
            };
            slot_of[i] = tape.len() as u32;
            tape.push(ins);
            owner.push(owner_by_node[i]);
        }
        let s = |e: ExprId| slot_of[e.index()];
        let raw_con_slots: Vec<u32> = roots_con.iter().map(|e| s(*e)).collect();
        let raw_obj_slots: Vec<(u32, Sense)> = model
            .objectives
            .values()
            .map(|o| (s(o.expr), o.sense))
            .collect();
        let raw_int_slots: Vec<u32> = roots_int.iter().map(|e| s(*e)).collect();

        let all_roots: Vec<u32> = raw_con_slots
            .iter()
            .copied()
            .chain(raw_obj_slots.iter().map(|&(sl, _)| sl))
            .chain(raw_int_slots.iter().copied())
            .collect();
        let reduced = crate::reduce::reduce_tape(&tape, &owner, &all_roots, reduction_options);
        let con_slots = raw_con_slots
            .iter()
            .map(|&sl| reduced.slot_map[sl as usize])
            .collect();
        let obj_slots = raw_obj_slots
            .iter()
            .map(|&(sl, sense)| (reduced.slot_map[sl as usize], sense))
            .collect();
        let int_slots = raw_int_slots
            .iter()
            .map(|&sl| reduced.slot_map[sl as usize])
            .collect();

        Ok(Self {
            model,
            tape: reduced.tape,
            owner: reduced.owner,
            con_slots,
            obj_slots,
            int_slots,
            reduction_options,
            reduction_stats: reduced.stats,
        })
    }

    /// The underlying model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Reduction options used when compiling this tape.
    pub fn reduction_options(&self) -> crate::reduce::ReductionOptions {
        self.reduction_options
    }

    /// Statistics from the mathematical tape reduction pass.
    pub fn reduction_stats(&self) -> crate::reduce::ReductionStats {
        self.reduction_stats
    }

    /// The tape, in topological order.
    pub fn tape(&self) -> &[TapeOp] {
        &self.tape
    }

    /// Tape slot of each constraint expression, in declaration order.
    pub fn constraint_slots(&self) -> &[u32] {
        &self.con_slots
    }

    /// Tape slot and sense of each objective term, in declaration order.
    pub fn objective_slots(&self) -> &[(u32, Sense)] {
        &self.obj_slots
    }

    /// Tape slot of each intermediate, in declaration order.
    pub fn intermediate_slots(&self) -> &[u32] {
        &self.int_slots
    }

    /// A [`ErrorKind::DomainEvaluationError`] for tape slot `slot`, naming the first
    /// constraint/objective/intermediate that uses it. For derivative passes.
    pub fn domain_error(&self, slot: usize, message: impl Into<String>) -> ModelError {
        let mut d = Diagnostic::new(ErrorKind::DomainEvaluationError, message);
        if let Some(Some(o)) = self.owner.get(slot) {
            d = attach_owner(&self.model, *o, d);
        }
        d.into()
    }

    /// Number of tape instructions (distinct reachable nodes).
    pub fn tape_len(&self) -> usize {
        self.tape.len()
    }

    /// A workspace sized for this model.
    pub fn workspace(&self) -> Workspace {
        Workspace {
            slots: vec![0.0; self.tape.len()],
        }
    }

    /// Check `x` and `p` lengths against the model.
    pub fn check_dims(&self, x: &[f64], p: &[f64]) -> Result<(), ModelError> {
        let (nv, np) = (self.model.variables.len(), self.model.parameters.len());
        if x.len() != nv || p.len() != np {
            return Err(Diagnostic::new(
                ErrorKind::DimensionMismatch,
                format!(
                    "expected {nv} variable and {np} parameter values, got {} and {}",
                    x.len(),
                    p.len()
                ),
            )
            .into());
        }
        Ok(())
    }

    /// Forward sweep over the whole tape.
    pub fn sweep(&self, x: &[f64], p: &[f64], ws: &mut Workspace) -> Result<(), ModelError> {
        self.check_dims(x, p)?;
        ws.slots.resize(self.tape.len(), 0.0);
        let v = &mut ws.slots;
        for (i, ins) in self.tape.iter().enumerate() {
            let r = match *ins {
                Instr::Const(c) => Ok(c),
                Instr::Var(k) => leaf(x[k as usize], || {
                    format!(
                        "variable '{}'",
                        self.model.variables.as_slice()[k as usize].name
                    )
                }),
                Instr::Param(k) => leaf(p[k as usize], || {
                    format!(
                        "parameter '{}'",
                        self.model.parameters.as_slice()[k as usize].name
                    )
                }),
                Instr::Neg(a) => Ok(-v[a as usize]),
                Instr::Bin(op, a, b) => eval_binary(op, v[a as usize], v[b as usize]),
                Instr::Call(f, a) => eval_func(f, v[a as usize]),
                Instr::Table1(t, a) => {
                    let x = v[a as usize];
                    let r = self.model.tables[t as usize].eval1(x).0;
                    finite(r, || format!("table{t}({x})"))
                }
                Instr::Table2(t, a, b) => {
                    let (x, y) = (v[a as usize], v[b as usize]);
                    let r = self.model.tables[t as usize].eval2(x, y).v;
                    finite(r, || format!("table{t}({x}, {y})"))
                }
            };
            match r {
                Ok(val) => v[i] = val,
                Err(DomainFault(msg)) => {
                    let mut d = Diagnostic::new(ErrorKind::DomainEvaluationError, msg);
                    if let Some(o) = self.owner[i] {
                        d = attach_owner(&self.model, o, d);
                    }
                    return Err(d.into());
                }
            }
        }
        Ok(())
    }

    /// Constraint residuals `c(x, p)` in declaration order into `out`.
    pub fn evaluate_constraints_into(
        &self,
        x: &[f64],
        p: &[f64],
        ws: &mut Workspace,
        out: &mut [f64],
    ) -> Result<(), ModelError> {
        if out.len() != self.con_slots.len() {
            return Err(
                Diagnostic::new(ErrorKind::DimensionMismatch, "output length mismatch").into(),
            );
        }
        self.sweep(x, p, ws)?;
        for (o, s) in out.iter_mut().zip(&self.con_slots) {
            *o = ws.slots[*s as usize];
        }
        Ok(())
    }

    /// Constraint residuals (allocating convenience).
    pub fn evaluate_constraints(&self, x: &[f64], p: &[f64]) -> Result<Vec<f64>, ModelError> {
        let mut ws = self.workspace();
        let mut out = vec![0.0; self.con_slots.len()];
        self.evaluate_constraints_into(x, p, &mut ws, &mut out)?;
        Ok(out)
    }

    /// Total objective: sum of minimize terms minus sum of maximize terms (0 if none).
    pub fn evaluate_objective(&self, x: &[f64], p: &[f64]) -> Result<f64, ModelError> {
        let mut ws = self.workspace();
        self.sweep(x, p, &mut ws)?;
        Ok(self.objective_from_values(&ws.slots))
    }

    /// Total objective from the slot values of a finished [`Self::sweep`] (`values`, as
    /// [`Workspace::values`] returns them).
    pub fn objective_from_values(&self, values: &[f64]) -> f64 {
        self.obj_slots
            .iter()
            .map(|(s, sense)| {
                let v = values[*s as usize];
                match sense {
                    Sense::Minimize => v,
                    Sense::Maximize => -v,
                }
            })
            .sum()
    }

    /// Signed contribution of each objective term `(origin.label, origin.source, value)` at
    /// `(x, p)`. Maximize terms are negated so the sum equals [`Self::evaluate_objective`].
    pub fn evaluate_objective_terms(
        &self,
        x: &[f64],
        p: &[f64],
    ) -> Result<Vec<(String, Option<String>, f64)>, ModelError> {
        let mut ws = self.workspace();
        self.sweep(x, p, &mut ws)?;
        Ok(self
            .obj_slots
            .iter()
            .zip(self.model.objectives.values())
            .map(|((s, sense), obj)| {
                let raw = ws.slots[*s as usize];
                let signed = match sense {
                    Sense::Minimize => raw,
                    Sense::Maximize => -raw,
                };
                (obj.origin.label.clone(), obj.origin.source.clone(), signed)
            })
            .collect())
    }

    /// Constraint residuals from the slot values of a finished [`Self::sweep`] into `out`.
    pub fn constraints_from_values(&self, values: &[f64], out: &mut [f64]) {
        for (o, s) in out.iter_mut().zip(&self.con_slots) {
            *o = values[*s as usize];
        }
    }

    /// Intermediate values in declaration order.
    pub fn evaluate_intermediates(&self, x: &[f64], p: &[f64]) -> Result<Vec<f64>, ModelError> {
        let mut ws = self.workspace();
        self.sweep(x, p, &mut ws)?;
        Ok(self
            .int_slots
            .iter()
            .map(|s| ws.slots[*s as usize])
            .collect())
    }

    /// Intermediate values in declaration order, each evaluated as far as it can be: a slot whose
    /// evaluation fails (domain error, non-finite input) becomes NaN, NaN propagates to whatever
    /// depends on it, and the first failure is returned alongside. So one bad intermediate no
    /// longer hides the values of the others (review R-13).
    pub fn evaluate_intermediates_lenient(
        &self,
        x: &[f64],
        p: &[f64],
    ) -> Result<(Vec<f64>, Option<ModelError>), ModelError> {
        self.check_dims(x, p)?;
        let mut v = vec![0.0; self.tape.len()];
        let mut first: Option<ModelError> = None;
        for (i, ins) in self.tape.iter().enumerate() {
            let r = match *ins {
                Instr::Const(c) => Ok(c),
                Instr::Var(k) => leaf(x[k as usize], || {
                    format!(
                        "variable '{}'",
                        self.model.variables.as_slice()[k as usize].name
                    )
                }),
                Instr::Param(k) => leaf(p[k as usize], || {
                    format!(
                        "parameter '{}'",
                        self.model.parameters.as_slice()[k as usize].name
                    )
                }),
                Instr::Neg(a) => Ok(-v[a as usize]),
                Instr::Bin(op, a, b) => {
                    let (a, b) = (v[a as usize], v[b as usize]);
                    if a.is_nan() || b.is_nan() {
                        Ok(f64::NAN)
                    } else {
                        eval_binary(op, a, b)
                    }
                }
                Instr::Call(f, a) => {
                    let a = v[a as usize];
                    if a.is_nan() {
                        Ok(f64::NAN)
                    } else {
                        eval_func(f, a)
                    }
                }
                Instr::Table1(t, a) => {
                    let x = v[a as usize];
                    let r = self.model.tables[t as usize].eval1(x).0;
                    if x.is_nan() {
                        Ok(f64::NAN)
                    } else {
                        finite(r, || format!("table{t}({x})"))
                    }
                }
                Instr::Table2(t, a, b) => {
                    let (x, y) = (v[a as usize], v[b as usize]);
                    let r = self.model.tables[t as usize].eval2(x, y).v;
                    if x.is_nan() || y.is_nan() {
                        Ok(f64::NAN)
                    } else {
                        finite(r, || format!("table{t}({x}, {y})"))
                    }
                }
            };
            v[i] = match r {
                Ok(val) => val,
                Err(DomainFault(msg)) => {
                    if first.is_none() {
                        let mut d = Diagnostic::new(ErrorKind::DomainEvaluationError, msg);
                        if let Some(o) = self.owner[i] {
                            d = attach_owner(&self.model, o, d);
                        }
                        first = Some(d.into());
                    }
                    f64::NAN
                }
            };
        }
        let vals = self.int_slots.iter().map(|s| v[*s as usize]).collect();
        Ok((vals, first))
    }
}

fn leaf(v: f64, what: impl FnOnce() -> String) -> Result<f64, DomainFault> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(DomainFault(format!("non-finite value {v} for {}", what())))
    }
}

fn attach_owner(model: &Model, o: Owner, d: Diagnostic) -> Diagnostic {
    let (label, src) = match o {
        Owner::Constraint(k) => {
            let c = &model.constraints.as_slice()[k];
            (c.origin.label.clone(), c.origin.source.clone())
        }
        Owner::Objective(k) => {
            let c = &model.objectives.as_slice()[k];
            (c.origin.label.clone(), c.origin.source.clone())
        }
        Owner::Intermediate(k) => (
            format!("intermediate {}", model.intermediates.as_slice()[k].name),
            None,
        ),
    };
    let d = d.entity(label);
    match src {
        Some(s) => d.at(s, None),
        None => d,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{origin, ModelBuilder};
    use crate::table::Table;

    fn acceptance() -> CompiledModel {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 2.0, None, None);
        let y = b.variable("y", 3.0, None, None);
        let (xe, ye) = (b.var(x), b.var(y));
        let two = b.num(2.0);
        let x2 = b.pow(xe, two);
        let lhs = b.add(x2, ye);
        let seven = b.num(7.0);
        b.equal(lhs, seven, origin("equation 1", Some("(((v1)^(2))+v2)=7")));
        CompiledModel::new(b.finish()).unwrap()
    }

    #[test]
    fn acceptance_residual_is_zero() {
        let c = acceptance();
        let r = c.evaluate_constraints(&[2.0, 3.0], &[]).unwrap();
        assert_eq!(r, vec![0.0]);
        let r = c.evaluate_constraints(&[1.0, 1.0], &[]).unwrap();
        assert_eq!(r, vec![-5.0]);
    }

    #[test]
    fn workspace_is_reused_without_reallocation() {
        let c = acceptance();
        let mut ws = c.workspace();
        let mut out = [0.0];
        let ptr = ws.slots.as_ptr();
        for i in 0..100 {
            c.evaluate_constraints_into(&[i as f64, 0.0], &[], &mut ws, &mut out)
                .unwrap();
            assert_eq!(out[0], (i * i) as f64 - 7.0);
        }
        assert_eq!(ptr, ws.slots.as_ptr());
    }

    #[test]
    fn domain_errors_name_the_equation_and_never_return_zero() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let xe = b.var(x);
        let l = b.call(Func::Log, xe);
        let zero = b.num(0.0);
        b.equal(l, zero, origin("equation 1", Some("log(x)=0")));
        let c = CompiledModel::new(b.finish()).unwrap();
        let e = c.evaluate_constraints(&[0.0], &[]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::DomainEvaluationError);
        assert_eq!(e.diagnostics[0].entity.as_deref(), Some("equation 1"));
        assert!(e.diagnostics[0].message.contains("log of non-positive"));
        assert!(c.evaluate_constraints(&[f64::NAN], &[]).is_err());
    }

    #[test]
    fn domain_table() {
        assert!(eval_binary(BinaryOp::Div, 1.0, 0.0).is_err());
        assert!(eval_binary(BinaryOp::Pow, -8.0, 1.0 / 3.0).is_err());
        assert_eq!(eval_binary(BinaryOp::Pow, -2.0, 3.0), Ok(-8.0));
        assert!(eval_binary(BinaryOp::Pow, 0.0, -1.0).is_err());
        assert!(eval_func(Func::Sqrt, -1e-300).is_err());
        assert!(eval_func(Func::Asin, 1.0 + 1e-15).is_err());
        assert!(eval_func(Func::Exp, 1000.0).is_err()); // overflow is reported, not returned as inf
        assert!((eval_func(Func::Sigmoid, -800.0).unwrap()) >= 0.0);
        assert!((eval_func(Func::Erf, 0.5).unwrap() - 0.520_499_877_813_046_5).abs() < 1e-15);
    }

    #[test]
    fn objectives_sum_with_sense() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let xe = b.var(x);
        b.objective(xe, Sense::Minimize, origin("objective 1", None));
        let two = b.num(2.0);
        let t = b.mul(two, xe);
        b.objective(t, Sense::Maximize, origin("objective 2", None));
        let c = CompiledModel::new(b.finish()).unwrap();
        assert_eq!(c.evaluate_objective(&[3.0], &[]).unwrap(), 3.0 - 6.0);
    }

    #[test]
    fn derivatives_are_rejected_until_phase5() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let d = b.deriv(x);
        let z = b.num(0.0);
        b.equal(d, z, origin("equation 1", None));
        let e = CompiledModel::new(b.finish()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
    }

    #[test]
    fn lenient_intermediates_fail_one_at_a_time() {
        // Review R-13: ln(x - 1) fails at x = 0.5 and becomes NaN, as does sqrt of it; 2x and the
        // constraint values are unaffected, and the error names the first failing intermediate.
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.5, None, None);
        let xe = b.var(x);
        let one = b.num(1.0);
        let two = b.num(2.0);
        let xm1 = b.sub(xe, one);
        let bad = b.call(Func::Log, xm1);
        let worse = b.call(Func::Sqrt, bad);
        let good = b.mul(two, xe);
        b.intermediate("bad", bad);
        b.intermediate("good", good);
        b.intermediate("worse", worse);
        let half = b.num(0.5);
        b.equal(xe, half, origin("equation 1", None));
        let c = CompiledModel::new(b.finish()).unwrap();
        assert!(c.evaluate_intermediates(&[0.5], &[]).is_err());
        let (v, err) = c.evaluate_intermediates_lenient(&[0.5], &[]).unwrap();
        assert!(v[0].is_nan() && v[2].is_nan(), "{v:?}");
        assert_eq!(v[1], 1.0);
        let msg = err.expect("the failure is reported").to_string();
        assert!(msg.contains("intermediate bad"), "{msg}");
        let (v, err) = c.evaluate_intermediates_lenient(&[3.0], &[]).unwrap();
        assert!(err.is_none());
        assert_eq!(v, c.evaluate_intermediates(&[3.0], &[]).unwrap());
    }

    fn lenient_message(r: Option<ModelError>) -> String {
        r.expect("a failure is reported").to_string()
    }

    #[test]
    fn missing_or_wrong_arity_tables_are_rejected_when_compiling() {
        let build = |replace: Option<Table>| {
            let mut b = ModelBuilder::new();
            let x = b.variable("x", 0.0, None, None);
            let t = b.add_table(Table::piecewise_linear(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap());
            let xe = b.var(x);
            let e = b.table1(t, xe);
            let z = b.num(0.0);
            b.equal(e, z, origin("eq", None));
            let mut m = b.finish();
            m.tables.clear();
            if let Some(t) = replace {
                m.tables.push(t);
            }
            CompiledModel::new(m).unwrap_err()
        };
        for e in [
            build(None),
            build(Some({
                let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
                Table::bspline2(k.clone(), k, vec![0.0; 16], 3, 3).unwrap()
            })),
        ] {
            assert_eq!(e.kind(), ErrorKind::InvalidModel);
            assert!(
                e.to_string()
                    .contains("table 0 is missing or does not take 1 argument(s)"),
                "{e}"
            );
        }
    }

    #[test]
    fn non_finite_parameter_values_are_named_in_the_error() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let a = b.parameter("a", 1.0, None, None);
        let (xe, ae) = (b.var(x), b.param(a));
        let e = b.mul(xe, ae);
        let z = b.num(0.0);
        b.equal(e, z, origin("equation 1", None));
        let c = CompiledModel::new(b.finish()).unwrap();
        let e = c.evaluate_constraints(&[1.0], &[f64::NAN]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::DomainEvaluationError);
        assert!(
            e.to_string()
                .contains("non-finite value NaN for parameter 'a'"),
            "{e}"
        );
    }

    #[test]
    fn constraint_output_of_the_wrong_length_is_a_dimension_error() {
        let c = acceptance();
        let mut ws = c.workspace();
        let mut out = [0.0; 2];
        let e = c
            .evaluate_constraints_into(&[2.0, 3.0], &[], &mut ws, &mut out)
            .unwrap_err();
        assert_eq!(e.kind(), ErrorKind::DimensionMismatch);
        assert!(e.to_string().contains("output length mismatch"), "{e}");
    }

    #[test]
    fn intermediate_slots_has_one_slot_per_intermediate() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let xe = b.var(x);
        let two = b.num(2.0);
        let e = b.mul(two, xe);
        b.intermediate("i", e);
        b.intermediate("j", xe);
        let c = CompiledModel::new(b.finish()).unwrap();
        assert_eq!(c.intermediate_slots().len(), 2);
    }

    #[test]
    fn lenient_intermediates_report_non_finite_leaves() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let a = b.parameter("a", 1.0, None, None);
        let (xe, ae) = (b.var(x), b.param(a));
        let xa = b.mul(xe, ae);
        b.intermediate("xa", xa);
        let c = CompiledModel::new(b.finish()).unwrap();
        let (v, err) = c
            .evaluate_intermediates_lenient(&[f64::NAN], &[1.0])
            .unwrap();
        assert!(v[0].is_nan());
        assert!(lenient_message(err).contains("non-finite value NaN for variable 'x'"));
        let (v, err) = c
            .evaluate_intermediates_lenient(&[1.0], &[f64::NAN])
            .unwrap();
        assert!(v[0].is_nan());
        assert!(lenient_message(err).contains("non-finite value NaN for parameter 'a'"));
    }

    /// NaN from a failed intermediate flows through binary operations and both table kinds
    /// without a second diagnostic, and a later independent failure does not replace the first.
    #[test]
    fn lenient_intermediates_propagate_nan_through_binary_and_table_nodes() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.5, None, None);
        let xe = b.var(x);
        let one = b.num(1.0);
        let xm1 = b.sub(xe, one);
        let bad = b.call(Func::Log, xm1);
        let plus = b.add(bad, one);
        let t1 = b.add_table(Table::piecewise_linear(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap());
        let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let t2 = b.add_table(Table::bspline2(k.clone(), k, vec![0.0; 16], 3, 3).unwrap());
        let tab1 = b.table1(t1, bad);
        let tab2 = b.table2(t2, bad, xe);
        let bad2 = b.call(Func::Sqrt, xm1);
        b.intermediate("bad", bad);
        b.intermediate("plus", plus);
        b.intermediate("tab1", tab1);
        b.intermediate("tab2", tab2);
        b.intermediate("bad2", bad2);
        b.intermediate("ok", xe);
        let half = b.num(0.5);
        b.equal(xe, half, origin("equation 1", None));
        let c = CompiledModel::new(b.finish()).unwrap();
        let (v, err) = c.evaluate_intermediates_lenient(&[0.5], &[]).unwrap();
        assert!(v[..5].iter().all(|x| x.is_nan()), "{v:?}");
        assert_eq!(v[5], 0.5);
        let m = lenient_message(err);
        assert!(m.contains("intermediate bad"), "{m}");
        assert!(!m.contains("bad2"), "the first failure is kept: {m}");
    }

    /// A line of slope 1e300 extrapolated to x = 1e10 overflows to infinity from finite input:
    /// the lenient sweep reports it as a non-finite table result.
    #[test]
    fn lenient_intermediates_report_table_overflow() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1e10, None, None);
        let xe = b.var(x);
        let t1 = b.add_table(Table::piecewise_linear(vec![0.0, 1.0], vec![0.0, 1e300]).unwrap());
        let tab1 = b.table1(t1, xe);
        b.intermediate("tab1", tab1);
        let half = b.num(0.5);
        b.equal(xe, half, origin("equation 1", None));
        let c = CompiledModel::new(b.finish()).unwrap();
        let (v, err) = c.evaluate_intermediates_lenient(&[1e10], &[]).unwrap();
        assert!(v[0].is_nan());
        let m = lenient_message(err);
        assert!(
            m.contains("non-finite result inf from table0(10000000000)"),
            "{m}"
        );
    }
}
