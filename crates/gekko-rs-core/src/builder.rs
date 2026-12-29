//! [`ModelBuilder`]: the only way to construct a [`Model`] (used by the GEKKO frontend and by
//! pure-Rust users alike, ADR-0014).
//!
//! Expression constructors apply **domain-preserving** simplifications at construction time:
//!
//! * constant folding, only when the folded result is finite and the operation is inside its
//!   domain (so `log(0)` stays in the graph and fails at evaluation with a diagnostic);
//! * identities that hold for every finite and non-finite input: `a+0`, `0+a`, `a-0`, `a*1`,
//!   `1*a`, `a/1`, `a^1`, `-(-a)`.
//!
//! Deliberately **not** applied: `a*0 → 0` (wrong for `a = ±inf/NaN` and hides domain errors),
//! `a/a → 1`, `a-a → 0`, `a^0 → 1`.

use crate::compile::{eval_binary, eval_func};
use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::expr::{BinaryOp, Func, Node, UnaryOp};
use crate::ids::{
    ConstantId, EquationId, ExprId, IntermediateId, ObjectiveId, ParameterId, VariableId,
};
use crate::model::{
    Complementarity, Constant, Constraint, Control, ControlSpec, Estimate, EstimateSpec,
    Intermediate, Model, Objective, Origin, Parameter, ParameterRole, Pin, PinTarget, Recurrence,
    RowSum, Sense, Values, Variable, VariableKind,
};
use crate::table::{Table, TableId};

/// Incremental model construction.
#[derive(Debug, Default)]
pub struct ModelBuilder {
    m: Model,
}

impl ModelBuilder {
    /// New, empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    // ---- entities -------------------------------------------------------------------------

    /// Add a variable with initial value and bounds (`None` = unbounded).
    pub fn variable(
        &mut self,
        name: impl Into<String>,
        initial: f64,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> VariableId {
        self.m.variables.push(Variable {
            name: name.into(),
            kind: VariableKind::Algebraic,
            lower: lower.unwrap_or(f64::NEG_INFINITY),
            upper: upper.unwrap_or(f64::INFINITY),
            initial: Values::Scalar(initial),
        })
    }

    /// Add a fixed parameter.
    pub fn parameter(
        &mut self,
        name: impl Into<String>,
        value: f64,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> ParameterId {
        self.m.parameters.push(Parameter {
            name: name.into(),
            role: ParameterRole::Fixed,
            lower: lower.unwrap_or(f64::NEG_INFINITY),
            upper: upper.unwrap_or(f64::INFINITY),
            values: Values::Scalar(value),
            linear: false,
            move_blocks: Vec::new(),
        })
    }

    /// Set a non-uniform DMC move-blocking schedule (block lengths in grid steps, e.g.
    /// `[1, 1, 2, 4]`) on a piecewise decision parameter.
    pub fn set_parameter_move_blocks(&mut self, p: ParameterId, blocks: Vec<usize>) {
        self.m.parameters[p].move_blocks = blocks;
    }

    /// Let a parameter move linearly inside each interval of a dynamic model (MV_TYPE = 1,
    /// [`crate::model::Parameter::linear`]).
    pub fn set_parameter_linear(&mut self, p: ParameterId, linear: bool) {
        self.m.parameters[p].linear = linear;
    }

    /// Make a parameter a decision of a dynamic optimization (transcription only).
    pub fn set_parameter_role(&mut self, p: ParameterId, role: ParameterRole) {
        self.m.parameters[p].role = role;
    }

    /// Give a variable a set-point objective for dynamic optimization (transcription only).
    pub fn set_control(&mut self, v: VariableId, spec: ControlSpec) {
        self.m.controls.retain(|c| c.var != v);
        self.m.controls.push(Control { var: v, spec });
    }

    /// A constant objective term added once to a transcribed model (not at every node).
    pub fn objective_constant(&mut self, value: f64, origin: Origin) {
        self.m.objective_constants.push((value, origin));
    }

    /// Fit `v` to measurements (estimation only; replaces an earlier estimate of `v`).
    pub fn set_estimate(
        &mut self,
        v: VariableId,
        spec: EstimateSpec,
        measurements: Vec<f64>,
        prior: Vec<f64>,
    ) {
        self.m.estimates.retain(|e| e.var != v);
        self.m.estimates.push(Estimate {
            var: v,
            spec,
            measurements,
            prior,
        });
    }

    /// Fix, free or tie values at points of the horizon (transcription only, applied in order).
    pub fn pin(&mut self, pin: Pin) {
        self.m.pins.push(pin);
    }

    /// Replace a variable's bounds (`None` = unbounded).
    pub fn set_variable_bounds(&mut self, v: VariableId, lower: Option<f64>, upper: Option<f64>) {
        let var = &mut self.m.variables[v];
        var.lower = lower.unwrap_or(f64::NEG_INFINITY);
        var.upper = upper.unwrap_or(f64::INFINITY);
    }

    /// Replace a variable's initial values (e.g. a trajectory for a dynamic model).
    pub fn set_variable_values(&mut self, v: VariableId, values: Values) {
        self.m.variables[v].initial = values;
    }

    /// Replace a parameter's values (e.g. a trajectory for a dynamic model).
    pub fn set_parameter_values(&mut self, p: ParameterId, values: Values) {
        self.m.parameters[p].values = values;
    }

    /// Record a named constant and return its value node.
    pub fn constant(&mut self, name: impl Into<String>, value: f64) -> (ConstantId, ExprId) {
        let id = self.m.constants.push(Constant {
            name: name.into(),
            value,
        });
        (id, self.num(value))
    }

    /// Record a named intermediate defined by `expr`.
    pub fn intermediate(&mut self, name: impl Into<String>, expr: ExprId) -> IntermediateId {
        self.m.intermediates.push(Intermediate {
            name: name.into(),
            expr,
        })
    }

    /// Reference a previously declared intermediate's defining expression node.
    ///
    /// Because expressions live in a hash-consed DAG, referencing an intermediate shares its
    /// sub-expression without duplicating nodes or adding an implicit decision variable.
    pub fn inter(&self, id: IntermediateId) -> ExprId {
        self.m.intermediates[id].expr
    }

    // ---- expressions ----------------------------------------------------------------------

    /// Numeric constant node.
    pub fn num(&mut self, v: f64) -> ExprId {
        self.m.exprs.intern(Node::Const(v))
    }

    /// Variable reference node.
    pub fn var(&mut self, v: VariableId) -> ExprId {
        self.m.exprs.intern(Node::Var(v))
    }

    /// Parameter reference node.
    pub fn param(&mut self, p: ParameterId) -> ExprId {
        self.m.exprs.intern(Node::Param(p))
    }

    /// Time-derivative node; marks the variable as differential.
    pub fn deriv(&mut self, v: VariableId) -> ExprId {
        self.m.variables[v].kind = VariableKind::Differential;
        self.m.exprs.intern(Node::Deriv(v))
    }

    fn as_const(&self, e: ExprId) -> Option<f64> {
        match self.m.exprs.node(e) {
            Node::Const(c) => Some(c),
            _ => None,
        }
    }

    /// `-a`
    pub fn neg(&mut self, a: ExprId) -> ExprId {
        if let Some(c) = self.as_const(a) {
            return self.num(-c);
        }
        if let Node::Unary(UnaryOp::Neg, inner) = self.m.exprs.node(a) {
            return inner;
        }
        self.m.exprs.intern(Node::Unary(UnaryOp::Neg, a))
    }

    /// Binary operation with safe simplification.
    pub fn binary(&mut self, op: BinaryOp, a: ExprId, b: ExprId) -> ExprId {
        let (ca, cb) = (self.as_const(a), self.as_const(b));
        if let (Some(x), Some(y)) = (ca, cb) {
            if let Ok(v) = eval_binary(op, x, y) {
                if v.is_finite() {
                    return self.num(v);
                }
            }
        }
        let is = |c: Option<f64>, v: f64| c == Some(v);
        match op {
            BinaryOp::Add if is(cb, 0.0) => return a,
            BinaryOp::Add if is(ca, 0.0) => return b,
            BinaryOp::Sub if is(cb, 0.0) => return a,
            BinaryOp::Sub if is(ca, 0.0) => return self.neg(b),
            BinaryOp::Mul if is(cb, 1.0) => return a,
            BinaryOp::Mul if is(ca, 1.0) => return b,
            BinaryOp::Div if is(cb, 1.0) => return a,
            BinaryOp::Pow if is(cb, 1.0) => return a,
            _ => {}
        }
        self.m.exprs.intern(Node::Binary(op, a, b))
    }

    /// Function call with safe constant folding.
    pub fn call(&mut self, f: Func, a: ExprId) -> ExprId {
        if let Some(x) = self.as_const(a) {
            if let Ok(v) = eval_func(f, x) {
                if v.is_finite() {
                    return self.num(v);
                }
            }
        }
        self.m.exprs.intern(Node::Call(f, a))
    }

    /// Register a data-defined function; expressions call it with [`Self::table1`] or
    /// [`Self::table2`].
    pub fn add_table(&mut self, t: Table) -> TableId {
        self.m.tables.push(t);
        TableId(self.m.tables.len() as u32 - 1)
    }

    /// One-argument table call `t(a)`.
    ///
    /// # Panics
    /// If `t` does not exist or takes two arguments (programming error).
    pub fn table1(&mut self, t: TableId, a: ExprId) -> ExprId {
        let table = &self.m.tables[t.index()];
        assert_eq!(
            table.arity(),
            1,
            "table {t:?} takes {} arguments",
            table.arity()
        );
        if let Some(x) = self.as_const(a) {
            let v = table.eval1(x).0;
            if v.is_finite() {
                return self.num(v);
            }
        }
        self.m.exprs.intern(Node::Table1(t, a))
    }

    /// Two-argument table call `t(a, b)`.
    ///
    /// # Panics
    /// If `t` does not exist or takes one argument (programming error).
    pub fn table2(&mut self, t: TableId, a: ExprId, b: ExprId) -> ExprId {
        let table = &self.m.tables[t.index()];
        assert_eq!(
            table.arity(),
            2,
            "table {t:?} takes {} argument",
            table.arity()
        );
        if let (Some(x), Some(y)) = (self.as_const(a), self.as_const(b)) {
            let v = table.eval2(x, y).v;
            if v.is_finite() {
                return self.num(v);
            }
        }
        self.m.exprs.intern(Node::Table2(t, a, b))
    }

    /// `a + b`
    pub fn add(&mut self, a: ExprId, b: ExprId) -> ExprId {
        self.binary(BinaryOp::Add, a, b)
    }
    /// `a - b`
    pub fn sub(&mut self, a: ExprId, b: ExprId) -> ExprId {
        self.binary(BinaryOp::Sub, a, b)
    }
    /// `a * b`
    pub fn mul(&mut self, a: ExprId, b: ExprId) -> ExprId {
        self.binary(BinaryOp::Mul, a, b)
    }
    /// `a / b`
    pub fn div(&mut self, a: ExprId, b: ExprId) -> ExprId {
        self.binary(BinaryOp::Div, a, b)
    }
    /// `a ^ b`
    pub fn pow(&mut self, a: ExprId, b: ExprId) -> ExprId {
        self.binary(BinaryOp::Pow, a, b)
    }

    // ---- constraints and objectives -------------------------------------------------------

    /// General constraint `lower <= expr <= upper`.
    pub fn constrain(
        &mut self,
        expr: ExprId,
        lower: f64,
        upper: f64,
        origin: Origin,
    ) -> Result<EquationId, ModelError> {
        if lower.is_nan() || upper.is_nan() || lower > upper {
            return Err(Diagnostic::new(
                ErrorKind::InvalidModel,
                format!("invalid constraint bounds [{lower}, {upper}]"),
            )
            .entity(origin.label.clone())
            .into());
        }
        Ok(self.m.constraints.push(Constraint {
            expr,
            lower,
            upper,
            origin,
            priority: None,
            priority_weight: 1.0,
            role: crate::model::ConstraintRole::User,
        }))
    }

    /// General prioritized (soft) constraint `lower <= expr <= upper` at DMC give-up tier `tier`
    /// (`tier >= 1`, smaller = higher priority; `tier == 0` creates a hard constraint) with
    /// relative within-tier weight `weight > 0`.
    pub fn constrain_tiered(
        &mut self,
        expr: ExprId,
        lower: f64,
        upper: f64,
        tier: u32,
        weight: f64,
        origin: Origin,
    ) -> Result<EquationId, ModelError> {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(Diagnostic::new(
                ErrorKind::InvalidModel,
                format!("tiered constraint weight must be positive and finite, got {weight}"),
            )
            .entity(origin.label.clone())
            .into());
        }
        let eq = self.constrain(expr, lower, upper, origin)?;
        self.set_constraint_priority(eq, (tier > 0).then_some(tier), weight);
        Ok(eq)
    }

    /// Set or clear the priority tier (`Some(k)` with `k >= 1` for soft, `None` for hard) and
    /// within-tier weight of an existing constraint.
    pub fn set_constraint_priority(&mut self, eq: EquationId, tier: Option<u32>, weight: f64) {
        let c = &mut self.m.constraints[eq];
        c.priority = tier.filter(|&t| t > 0);
        c.priority_weight = weight;
    }

    /// Set the structural [`crate::model::ConstraintRole`] of an existing constraint.
    pub fn set_constraint_role(&mut self, eq: EquationId, role: crate::model::ConstraintRole) {
        self.m.constraints[eq].role = role;
    }

    /// Soft/prioritized variable bound `lower <= var <= upper` at priority `tier >= 1`.
    pub fn tiered_bound(
        &mut self,
        var: VariableId,
        lower: f64,
        upper: f64,
        tier: u32,
        weight: f64,
        origin: Origin,
    ) -> Result<EquationId, ModelError> {
        let e = self.var(var);
        self.constrain_tiered(e, lower, upper, tier, weight, origin)
    }

    /// `lhs = rhs`, stored as `lhs - rhs ∈ [0, 0]`.
    pub fn equal(&mut self, lhs: ExprId, rhs: ExprId, origin: Origin) -> EquationId {
        let e = self.sub(lhs, rhs);
        self.m.constraints.push(Constraint {
            expr: e,
            lower: 0.0,
            upper: 0.0,
            origin,
            priority: None,
            priority_weight: 1.0,
            role: crate::model::ConstraintRole::User,
        })
    }

    /// Prioritized `lhs = rhs` at `tier >= 1`.
    pub fn equal_tiered(
        &mut self,
        lhs: ExprId,
        rhs: ExprId,
        tier: u32,
        weight: f64,
        origin: Origin,
    ) -> EquationId {
        let eq = self.equal(lhs, rhs, origin);
        self.set_constraint_priority(eq, (tier > 0).then_some(tier), weight);
        eq
    }

    /// `lhs <= rhs`, stored as `lhs - rhs ∈ [-inf, 0]`.
    pub fn less_equal(&mut self, lhs: ExprId, rhs: ExprId, origin: Origin) -> EquationId {
        let e = self.sub(lhs, rhs);
        self.m.constraints.push(Constraint {
            expr: e,
            lower: f64::NEG_INFINITY,
            upper: 0.0,
            origin,
            priority: None,
            priority_weight: 1.0,
            role: crate::model::ConstraintRole::User,
        })
    }

    /// Prioritized `lhs <= rhs` at `tier >= 1`.
    pub fn less_equal_tiered(
        &mut self,
        lhs: ExprId,
        rhs: ExprId,
        tier: u32,
        weight: f64,
        origin: Origin,
    ) -> EquationId {
        let eq = self.less_equal(lhs, rhs, origin);
        self.set_constraint_priority(eq, (tier > 0).then_some(tier), weight);
        eq
    }

    /// `lhs >= rhs`, stored as `lhs - rhs ∈ [0, +inf]`.
    pub fn greater_equal(&mut self, lhs: ExprId, rhs: ExprId, origin: Origin) -> EquationId {
        let e = self.sub(lhs, rhs);
        self.m.constraints.push(Constraint {
            expr: e,
            lower: 0.0,
            upper: f64::INFINITY,
            origin,
            priority: None,
            priority_weight: 1.0,
            role: crate::model::ConstraintRole::User,
        })
    }

    /// Prioritized `lhs >= rhs` at `tier >= 1`.
    pub fn greater_equal_tiered(
        &mut self,
        lhs: ExprId,
        rhs: ExprId,
        tier: u32,
        weight: f64,
        origin: Origin,
    ) -> EquationId {
        let eq = self.greater_equal(lhs, rhs, origin);
        self.set_constraint_priority(eq, (tier > 0).then_some(tier), weight);
        eq
    }

    /// Add an objective term.
    pub fn objective(&mut self, expr: ExprId, sense: Sense, origin: Origin) -> ObjectiveId {
        self.m.objectives.push(Objective {
            expr,
            sense,
            origin,
        })
    }

    /// The complementarity condition `a · b = 0` for two expressions the model keeps
    /// nonnegative (by bounds): adds the slot variable `name` (`w`, unbounded, starting at
    /// `initial`) and the constraint `w = a · b`, and records it (see [`Complementarity`]).
    pub fn complementarity(
        &mut self,
        name: impl Into<String>,
        a: ExprId,
        b: ExprId,
        initial: f64,
        origin: Origin,
    ) -> VariableId {
        // No bounds on w: a barrier on w would fight the product's own (much smaller) value
        // where both factors are near zero; w ≥ 0 holds through the factors' bounds.
        let w = self.variable(name, initial, None, None);
        let we = self.var(w);
        let ab = self.mul(a, b);
        self.equal(we, ab, origin.clone());
        self.m.complementarity.push(Complementarity {
            slot: w,
            origin,
            elastic: false,
        });
        w
    }

    /// The product inequality `prod ≤ 0` (`upper = true`) or `prod ≥ 0`, where `prod` is the
    /// product of two expressions that can both vanish, in elastic form: adds the slot `name`
    /// (`w ≥ 0`, starting at 0) and the row `prod − w ≤ 0` (`prod + w ≥ 0`), and records it as
    /// an elastic [`Complementarity`] so the solver's penalty drives `w` to zero.
    pub fn elastic_product(
        &mut self,
        name: impl Into<String>,
        prod: ExprId,
        upper: bool,
        origin: Origin,
    ) -> VariableId {
        let w = self.variable(name, 0.0, Some(0.0), None);
        let we = self.var(w);
        if upper {
            self.less_equal(prod, we, origin.clone());
        } else {
            let e = self.add(prod, we);
            let zero = self.num(0.0);
            self.greater_equal(e, zero, origin.clone());
        }
        self.m.complementarity.push(Complementarity {
            slot: w,
            origin,
            elastic: true,
        });
        w
    }

    /// Record an existing variable as a complementarity slot (its constraint is already in the
    /// model; used by transcription for the copies of a slot).
    pub fn complementarity_slot(&mut self, slot: VariableId, origin: Origin, elastic: bool) {
        self.m.complementarity.push(Complementarity {
            slot,
            origin,
            elastic,
        });
    }

    /// `output = Σ input` over the copies of the model that [`crate::transcribe::replicate`] makes; in the
    /// model itself, the one-copy form `output = input` (see [`RowSum`]).
    pub fn row_sum(&mut self, output: VariableId, input: ExprId, origin: Origin) -> EquationId {
        let o = self.var(output);
        let equation = self.equal(o, input, origin.clone());
        self.m.row_sums.push(RowSum {
            output,
            input,
            equation,
            origin,
        });
        equation
    }

    /// Restrict an entity to whole numbers (see [`Model::integers`]).
    pub fn integer(&mut self, t: PinTarget) {
        if !self.m.integers.contains(&t) {
            self.m.integers.push(t);
        }
    }

    /// Record a discrete-time recurrence (see [`Recurrence`]).
    pub fn recurrence(&mut self, r: Recurrence) {
        self.m.recurrences.push(r);
    }

    /// Read access to the model under construction.
    pub fn model(&self) -> &Model {
        &self.m
    }

    /// Finish.
    pub fn finish(self) -> Model {
        self.m
    }
}

/// Convenience constructor for an [`Origin`].
pub fn origin(label: impl Into<String>, source: Option<&str>) -> Origin {
    Origin {
        label: label.into(),
        source: source.map(str::to_owned),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_only_safe_constants() {
        let mut b = ModelBuilder::new();
        let two = b.num(2.0);
        let three = b.num(3.0);
        let s = b.add(two, three);
        assert_eq!(b.model().exprs.node(s), Node::Const(5.0));
        // log(0) and 1/0 are not folded: they must fail at evaluation with a diagnostic.
        let zero = b.num(0.0);
        let l = b.call(Func::Log, zero);
        assert!(matches!(b.model().exprs.node(l), Node::Call(Func::Log, _)));
        let one = b.num(1.0);
        let d = b.div(one, zero);
        assert!(matches!(
            b.model().exprs.node(d),
            Node::Binary(BinaryOp::Div, _, _)
        ));
    }

    #[test]
    fn identities_and_non_identities() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let xe = b.var(x);
        let zero = b.num(0.0);
        let one = b.num(1.0);
        assert_eq!(b.add(xe, zero), xe);
        assert_eq!(b.mul(one, xe), xe);
        let nx = b.neg(xe);
        assert_eq!(b.neg(nx), xe);
        // x*0 must stay (x may be inf/NaN at evaluation time).
        let m0 = b.mul(xe, zero);
        assert_ne!(b.model().exprs.node(m0), Node::Const(0.0));
        // 0 - x becomes -x
        let s = b.sub(zero, xe);
        assert_eq!(s, nx);
    }

    #[test]
    fn rejects_inverted_bounds() {
        let mut b = ModelBuilder::new();
        let one = b.num(1.0);
        assert!(b.constrain(one, 1.0, 0.0, origin("c", None)).is_err());
    }

    #[test]
    fn objective_constants_are_recorded_with_their_origin() {
        let mut b = ModelBuilder::new();
        b.objective_constant(3.0, origin("const", None));
        let m = b.finish();
        assert_eq!(m.objective_constants.len(), 1);
        assert_eq!(m.objective_constants[0].0, 3.0);
        assert_eq!(m.objective_constants[0].1.label, "const");
    }

    #[test]
    fn table_calls_with_constant_arguments_fold_to_the_table_value() {
        let mut b = ModelBuilder::new();
        let t = b.add_table(Table::piecewise_linear(vec![0.0, 1.0], vec![0.0, 2.0]).unwrap());
        let h = b.num(0.5);
        let e = b.table1(t, h);
        // Analytic: the line y = 2x at 0.5.
        assert_eq!(b.model().exprs.node(e), Node::Const(1.0));
        // A non-finite table value is not folded: it must fail at evaluation instead.
        let inf = b.num(f64::INFINITY);
        let e = b.table1(t, inf);
        assert!(matches!(b.model().exprs.node(e), Node::Table1(..)));

        let k = vec![-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
        let third = 1.0 / 3.0;
        let ctrl = [-1.0, -third, third, 1.0];
        let c: Vec<f64> = (0..16).map(|i| ctrl[i / 4] * ctrl[i % 4]).collect();
        let t2 = b.add_table(Table::bspline2(k.clone(), k, c, 3, 3).unwrap());
        let (x, y) = (b.num(0.3), b.num(-0.7));
        let e = b.table2(t2, x, y);
        // z = x y on [-1, 1]^2 (see the table tests): 0.3 * -0.7.
        match b.model().exprs.node(e) {
            Node::Const(v) => assert!((v + 0.21).abs() < 1e-14, "{v}"),
            n => panic!("expected a folded constant, got {n:?}"),
        }
        let nan = b.num(f64::NAN);
        let e = b.table2(t2, x, nan);
        assert!(matches!(b.model().exprs.node(e), Node::Table2(..)));
    }

    #[test]
    #[should_panic(expected = "takes 2 arguments")]
    fn table1_on_a_two_argument_table_panics_with_the_arity() {
        let mut b = ModelBuilder::new();
        let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let t = b.add_table(Table::bspline2(k.clone(), k, vec![0.0; 16], 3, 3).unwrap());
        let a = b.num(0.5);
        b.table1(t, a);
    }

    #[test]
    #[should_panic(expected = "takes 1 argument")]
    fn table2_on_a_one_argument_table_panics_with_the_arity() {
        let mut b = ModelBuilder::new();
        let t = b.add_table(Table::piecewise_linear(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap());
        let a = b.num(0.5);
        b.table2(t, a, a);
    }
}
