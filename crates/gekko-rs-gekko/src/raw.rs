//! `RawModel` (`raw-gekko/0`): a faithful, uninterpreted capture of a GEKKO model
//! (see `docs/architecture/model-schema.md` §1, ADR-0006, and ADR-0018).
//!
//! Produced by `python/gekko_rust/model_adapter.py` from AST-enabled `python/gekko`. Expressions,
//! equations, objectives, intermediates, and symbolic constants are represented directly as flat,
//! topologically ordered operation lists (no string formatting or parsing in Rust). Serializable
//! with serde for fixtures and bug reports; the Python binding builds it natively (no JSON in the
//! hot path).

use gekko_rs_core::expr::BinaryOp;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema identifier.
pub const RAW_SCHEMA_VERSION: &str = "raw-gekko/0";

/// Relational operators for equations and inequalities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rel {
    /// `=` (equality)
    #[serde(rename = "=")]
    Eq,
    /// `<`
    #[serde(rename = "<")]
    Lt,
    /// `<=`
    #[serde(rename = "<=")]
    Le,
    /// `>`
    #[serde(rename = ">")]
    Gt,
    /// `>=`
    #[serde(rename = ">=")]
    Ge,
}

/// Objective sense (`minimize` or `maximize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObjSense {
    /// `minimize`
    #[serde(rename = "minimize")]
    Minimize,
    /// `maximize`
    #[serde(rename = "maximize")]
    Maximize,
}

/// One operation in a flat, topologically ordered expression AST (children strictly precede
/// parents). Produced directly by `python/gekko` without intermediate string formatting or
/// parsing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RawOp {
    /// Numeric literal.
    Num(f64),
    /// Entity name reference (constant, parameter, variable, or intermediate).
    Name(String),
    /// Time derivative `$name`.
    Deriv(String),
    /// Unary negation `-ops[a]`.
    Neg(usize),
    /// Binary operation `ops[a] op ops[b]`.
    Binary(BinaryOp, usize, usize),
    /// Elementary function call `func(ops[a])`.
    Call(String, usize),
    /// Nested relational operator (invalid inside an expression; rejected during lowering).
    Rel(Rel, usize, usize),
}

/// Flat, topologically ordered expression AST (children precede parents).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawExpr {
    /// Operations in topological order.
    pub ops: Vec<RawOp>,
    /// Root operation index.
    pub root: usize,
}

fn default_equation_weight() -> f64 {
    1.0
}

/// Equation or inequality represented directly as an AST (`lhs REL rhs`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawEquation {
    /// Shared operations arena for both sides (children precede parents).
    pub ops: Vec<RawOp>,
    /// Left-hand side root index.
    pub lhs: usize,
    /// Top-level relational operator (`None` when the expression lacks one; rejected in lowering).
    pub rel: Option<Rel>,
    /// Right-hand side root index (unused when `rel` is `None`).
    pub rhs: usize,
    /// Optional DMC give-up priority tier (`None` or `Some(0)` = hard constraint; `Some(k)` for
    /// `k >= 1` = soft priority tier where `1` is highest soft priority and larger numbers are
    /// released first).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<u32>,
    /// Relative violation weight within the same priority tier (default `1.0`).
    #[serde(default = "default_equation_weight")]
    pub weight: f64,
}

/// Objective represented directly as an AST (`sense expr`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawObjective {
    /// Minimize or maximize.
    pub sense: ObjSense,
    /// Operations in topological order.
    pub ops: Vec<RawOp>,
    /// Root operation index.
    pub root: usize,
}

/// GEKKO entity classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntityClass {
    /// `m.Param`
    Param,
    /// `m.FV`
    FV,
    /// `m.MV`
    MV,
    /// `m.Var`
    Var,
    /// `m.SV`
    SV,
    /// `m.CV`
    CV,
}

/// An entity value as stored in `GK_Value.value`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RawValue {
    /// Scalar.
    Scalar(f64),
    /// List / ndarray.
    Array(Vec<f64>),
    /// A GEKKO expression used as a value (symbolic initialization).
    Symbolic(RawExpr),
}

/// `GK_Value.change` state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RawChange {
    /// `False`
    Unchanged,
    /// `True`
    All,
    /// list of indices
    Indices(Vec<usize>),
}

/// An option value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OptionValue {
    /// Integer.
    Int(i64),
    /// Float.
    Float(f64),
    /// String.
    Str(String),
    /// Boolean.
    Bool(bool),
    /// Array of floats.
    Array(Vec<f64>),
}

impl OptionValue {
    /// Numeric view (ints, floats, bools).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            OptionValue::Int(i) => Some(*i as f64),
            OptionValue::Float(f) => Some(*f),
            OptionValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
}

/// A Param/FV/MV/Var/SV/CV.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawEntity {
    /// GEKKO name.
    pub name: String,
    /// Class.
    pub class: EntityClass,
    /// `integer=True` (or `int_` prefix).
    pub integer: bool,
    /// Value.
    pub value: RawValue,
    /// Change flag.
    pub change: RawChange,
    /// `LOWER`
    pub lower: Option<f64>,
    /// `UPPER`
    pub upper: Option<f64>,
    /// Non-`None` input/inout options other than VALUE/LOWER/UPPER.
    pub options: BTreeMap<String, OptionValue>,
}

/// A named constant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawConst {
    /// Name.
    pub name: String,
    /// Value (NaN when `expr` is set).
    pub value: f64,
    /// Symbolic value: GEKKO writes `const.value` as an expression of earlier constants
    /// (`c[1].value = c[0] / 2`). Folded to a number during lowering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<RawExpr>,
}

/// A named intermediate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawIntermediate {
    /// Name.
    pub name: String,
    /// Defining expression (direct AST or raw string).
    pub expr: RawExpr,
}

/// Where the model came from.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RawSource {
    /// `gekko.__version__`
    pub gekko_version: String,
    /// `gekko_rust` adapter version.
    pub adapter_version: String,
    /// `m._model_name`
    pub model_name: String,
}

/// The whole GEKKO model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RawModel {
    /// Must equal [`RAW_SCHEMA_VERSION`].
    pub schema_version: String,
    /// Provenance.
    pub source: RawSource,
    /// `GEKKO(remote=...)`
    pub remote: bool,
    /// `m._constants`
    pub constants: Vec<RawConst>,
    /// `m._parameters`
    pub parameters: Vec<RawEntity>,
    /// `m._variables`
    pub variables: Vec<RawEntity>,
    /// `m._intermediates` + `m._inter_equations`
    pub intermediates: Vec<RawIntermediate>,
    /// Equations (`EquationObj` ASTs or raw strings).
    pub equations: Vec<RawEquation>,
    /// Objectives (`ObjectiveObj` ASTs or raw strings).
    pub objectives: Vec<RawObjective>,
    /// `m._connections`
    pub connections: Vec<String>,
    /// `m._objects`
    pub objects: Vec<String>,
    /// `m.time`
    pub time: Option<Vec<f64>>,
    /// `m._compounds`
    pub compounds: Vec<String>,
    /// Global input/inout options.
    pub global_options: BTreeMap<String, OptionValue>,
    /// `m.solver_options` as strings.
    pub solver_options: Vec<String>,
    /// Data files that GEKKO's own object methods wrote to `m._path` and listed in
    /// `m._extra_files` (`state_space`: `<name>.txt`, `<name>.a.txt`, ...), file name → text
    /// (ADR-0009). Absent in captures made before it was added.
    #[serde(default)]
    pub object_files: BTreeMap<String, String>,
    /// IMODE 5 cycling: each measured CV's estimation window from the previous solve of this
    /// model, CV name → [`RawWindow`] (docs/numerical/estimation.md "Cycling"). Kept by the
    /// Python adapter between solves; empty on a first solve.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub measurement_windows: BTreeMap<String, RawWindow>,
    /// IMODE 6 cycling with TR_INIT = 1: where each CV's reference trajectories `[SP, SPHI,
    /// SPLO]` start on this solve, carried from the previous solve of this model (A-28). Kept by
    /// the Python adapter between solves; empty on a first solve and after a cold start.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reference_starts: BTreeMap<String, [f64; 3]>,
    /// Default SP, SPHI and SPLO of each CV: the value declared on the model's first solve
    /// (a scalar VALUE; 1 when VALUE was an array), kept by the Python adapter between solves
    /// (A-45). A CV missing here takes it from its current VALUE.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cv_set_points: BTreeMap<String, f64>,
    /// Previous cycle's full collocation-node primal solution and dual multipliers, carried
    /// between solves (in memory or loaded from a persisted state file) for warm-starting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_start: Option<RawWarmStart>,
}

/// The IMODE 5 state kept for one measured CV between solves (A-26, A-27): one entry per
/// collocation node in time order (`t_0`, then each interval's interior nodes and end point),
/// NaN where there is none. Written by the adapter from the previous Rust solve.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RawWindow {
    /// The measurements that solve used.
    pub measurements: Vec<f64>,
    /// The prior model values that solve used.
    pub prior: Vec<f64>,
    /// The CV's solution at every node.
    pub solution: Vec<f64>,
}

/// Primal collocation and dual multiplier state carried from the previous solve for warm-starting
/// the next cycle (shifted by `TIME_SHIFT`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RawWarmStart {
    /// Per-variable collocation node trajectories (`1 + N * (NODES - 1)` entries).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub collocation_nodes: BTreeMap<String, Vec<f64>>,
    /// Per-variable derivative collocation trajectories (`N * (NODES - 1)` entries after `t_0`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub collocation_derivatives: BTreeMap<String, Vec<f64>>,
    /// Full primal vector of the previous transcribed solve (for internal slacks/auxiliaries).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub x: Vec<f64>,
    /// Constraint multipliers `λ` of the previous solve.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lambda: Vec<f64>,
    /// Variable lower-bound multipliers `z_L` of the previous solve.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub z_lower: Vec<f64>,
    /// Variable upper-bound multipliers `z_U` of the previous solve.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub z_upper: Vec<f64>,
    /// Final barrier parameter `μ` of the previous solve (optional).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_values_have_a_numeric_view_only_for_numbers() {
        assert_eq!(OptionValue::Int(3).as_f64(), Some(3.0));
        assert_eq!(OptionValue::Float(0.25).as_f64(), Some(0.25));
        assert_eq!(OptionValue::Bool(true).as_f64(), Some(1.0));
        assert_eq!(OptionValue::Bool(false).as_f64(), Some(0.0));
        assert_eq!(OptionValue::Str("1".into()).as_f64(), None);
        assert_eq!(OptionValue::Array(vec![1.0]).as_f64(), None);
    }

    #[test]
    fn ast_raw_expressions_round_trip_serde() {
        let ast = RawExpr {
            ops: vec![
                RawOp::Name("v1".into()),
                RawOp::Num(2.0),
                RawOp::Binary(BinaryOp::Pow, 0, 1),
            ],
            root: 2,
        };
        let j = serde_json::to_string(&ast).unwrap();
        assert_eq!(serde_json::from_str::<RawExpr>(&j).unwrap(), ast);

        let eq = RawEquation {
            ops: vec![RawOp::Name("v1".into()), RawOp::Num(7.0)],
            lhs: 0,
            rel: Some(Rel::Eq),
            rhs: 1,
            tier: Some(2),
            weight: 3.5,
        };
        let je = serde_json::to_string(&eq).unwrap();
        assert_eq!(serde_json::from_str::<RawEquation>(&je).unwrap(), eq);

        let obj = RawObjective {
            sense: ObjSense::Maximize,
            ops: vec![RawOp::Name("v1".into()), RawOp::Neg(0)],
            root: 1,
        };
        let jo = serde_json::to_string(&obj).unwrap();
        assert_eq!(serde_json::from_str::<RawObjective>(&jo).unwrap(), obj);
    }
}
