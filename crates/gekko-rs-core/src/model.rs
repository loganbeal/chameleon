//! Mathematical model IR, schema `ir/0` (see `docs/architecture/model-schema.md`).
//!
//! The IR is GEKKO-independent: it knows nothing about GEKKO names beyond display metadata
//! or Python. Construct it with [`crate::ModelBuilder`].

use crate::expr::ExprArena;
use crate::ids::{
    ConstantId, EquationId, ExprId, IdVec, IntermediateId, ObjectiveId, ParameterId, VariableId,
};

/// Values attached to a variable or parameter.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Values {
    /// One value (steady state).
    Scalar(f64),
    /// One value per time point (dynamic modes, later phases).
    Trajectory(Vec<f64>),
}

impl Values {
    /// The scalar value, if scalar.
    pub fn scalar(&self) -> Option<f64> {
        match self {
            Values::Scalar(v) => Some(*v),
            Values::Trajectory(_) => None,
        }
    }
}

/// Whether a variable appears differentiated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VariableKind {
    /// No time derivative appears.
    Algebraic,
    /// `dx/dt` appears in some equation.
    Differential,
}

/// A decision or state variable.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Variable {
    /// Display name (frontend-provided).
    pub name: String,
    /// Algebraic or differential.
    pub kind: VariableKind,
    /// Lower bound (`-inf` if none).
    pub lower: f64,
    /// Upper bound (`+inf` if none).
    pub upper: f64,
    /// Initial guess / initial values.
    pub initial: Values,
}

/// Role of a parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ParameterRole {
    /// Value supplied by the user; not changed by the solver.
    Fixed,
    /// Dynamic optimization: the solver chooses the value (docs/numerical/mpc-option-semantics.md).
    /// Only [`crate::transcribe`] gives it meaning; a static model never contains one.
    Decision(DecisionSpec),
}

/// How a decision parameter varies over the horizon and what its moves cost.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DecisionSpec {
    /// `Constant`: one value over the whole horizon (GEKKO FV); `Piecewise`: one value per time
    /// step, held over the interval it ends (GEKKO MV).
    pub kind: DecisionKind,
    /// A new value is allowed every `step` grid steps, starting at `t_1` (MV_STEP_HOR, ≥ 1).
    pub step: usize,
    /// Objective weight on the size of each move `|u_k − u_{k−1}|` (DCOST).
    pub move_cost: f64,
    /// The weight of the move at grid step `k` is `move_cost · (1 + move_cost_slope · (k − 1))`
    /// (MV_DCOST_SLOPE, A-18).
    pub move_cost_slope: f64,
    /// Norm of the move penalty: 1 (absolute value, via slacks) or 2 (squared).
    pub move_norm: u8,
    /// Hard limits `−max_down ≤ u_k − u_{k−1} ≤ max_up` (DMAX, DMAXHI, DMAXLO).
    pub max_up: f64,
    /// See `max_up`.
    pub max_down: f64,
    /// Linear objective weight `cost · u_k` at each grid point `t_1 … t_N` (COST).
    pub cost: f64,
    /// `false`: held like a parameter, `u_{k−1}` at the interior nodes of step `k` and `u_k` at
    /// `t_k` (A-15, A-18); `true`: the value moves linearly from `u_{k−1}` to `u_k` inside it
    /// (MV_TYPE = 1, A-18).
    pub linear: bool,
    /// Optional DMC control horizon `M` (number of steps from `t_1` over which the MV may move;
    /// held constant for `k > M`). `None` allows moves over the full prediction horizon.
    #[cfg_attr(feature = "serde", serde(default))]
    pub control_horizon: Option<usize>,
    /// Optional DMC Ideal Resting Value (IRV) target `u_ref` for resolving excess MV degrees of
    /// freedom with quadratic weight [`Self::target_weight`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub target: Option<f64>,
    /// Quadratic weight on `(u_k − target)²` when [`Self::target`] is `Some`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub target_weight: f64,
}

/// See [`DecisionSpec::kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DecisionKind {
    /// One value over the horizon.
    Constant,
    /// One value per time step.
    Piecewise,
}

/// Dynamic optimization: the set-point objective of a controlled variable (GEKKO CV with
/// `STATUS=1`, docs/numerical/mpc-option-semantics.md). Only [`crate::transcribe`] gives it
/// meaning; a static model ignores it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ControlSpec {
    /// 1: ℓ₁ penalty outside the dead band `[splo, sphi]`; 2: squared error to `sp` (CV_TYPE).
    pub norm: u8,
    /// Set point for `norm = 2` (SP).
    pub sp: f64,
    /// Upper end of the dead band for `norm = 1` (SPHI; `+inf` for none).
    pub sphi: f64,
    /// Lower end of the dead band for `norm = 1` (SPLO; `-inf` for none).
    pub splo: f64,
    /// Weight of the squared error (WSP).
    pub wsp: f64,
    /// Weight of the excursion above the band (WSPHI).
    pub wsphi: f64,
    /// Weight of the excursion below the band (WSPLO).
    pub wsplo: f64,
    /// Time constant of the reference trajectory `τ r' + r = target` (TAU), discretized like
    /// the model (A-18); `≤ 0` means the target itself.
    pub tau: f64,
    /// 0: the targets are the set points themselves; 1, 2: the reference trajectory starts at
    /// the value at `t_0` (TR_INIT).
    pub tr_init: u8,
    /// Width of the dead band at `t_0` relative to `sphi − splo` when `tr_init > 0` (TR_OPEN).
    pub tr_open: f64,
    /// Linear objective weight `cost · y_k` (COST).
    pub cost: f64,
    /// CV_WGT_START as given: GEKKO counts time points from 1, so the first penalized grid
    /// step is `max(1, weight_start − 1)` (review N-04).
    pub weight_start: usize,
    /// CV_WGT_SLOPE `s`: `s · min(k, N − 2)` is added to `wsp`, `wsphi` and `wsplo` at grid
    /// step `k` of an `N`-point horizon; the interior nodes of step `k` use `k − 1`
    /// (contracts A-42).
    pub weight_slope: f64,
    /// Measurement bias added to the model value in the objective, `y + bias` (BIAS; cycling,
    /// docs/numerical/estimation.md). 0 without measurement feedback.
    pub bias: f64,
    /// `tr_init = 1` on a warm cycle: where the reference trajectories of `sp`, `sphi` and
    /// `splo` start at `t_0`, carried from the previous solve (their values at the new `t_0`,
    /// [`crate::transcribe::Transcription::references`]; A-28). `None` starts them at the value
    /// at `t_0`, as `tr_init = 2` always does.
    pub tr_start: Option<[f64; 3]>,
    /// Optional DMC priority tier (`GEKKO CV.TIER`, `1` = highest soft priority, larger = lower
    /// priority). `None` or `Some(0)` uses standard weighted CV objectives without give-up order.
    #[cfg_attr(feature = "serde", serde(default))]
    pub tier: Option<u32>,
    /// Soft lower limit enforced at [`Self::tier`] across the control window (`-inf` if none).
    #[cfg_attr(feature = "serde", serde(default = "neg_inf"))]
    pub soft_lower: f64,
    /// Soft upper limit enforced at [`Self::tier`] across the control window (`+inf` if none).
    #[cfg_attr(feature = "serde", serde(default = "pos_inf"))]
    pub soft_upper: f64,
}

/// A controlled variable: a variable with a set-point objective.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Control {
    /// The controlled variable.
    pub var: VariableId,
    /// Its objective.
    pub spec: ControlSpec,
}

/// Estimation (IMODE 2 and 5): how a measured variable's distance to its measurements is
/// penalized (docs/numerical/estimation.md). Only [`crate::transcribe`] and
/// [`crate::transcribe::replicate`] give it meaning.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EstimateSpec {
    /// 1: `weight · (e⁺ + e⁻)` outside a dead band of half-width `gap / 2` around the
    /// measurement, plus `model_weight · |y − y_prior|`; 2: `weight · (y − y_meas)²` plus
    /// `model_weight · (y − y_prior)²` (EV_TYPE).
    pub norm: u8,
    /// Weight of the measurement error (WMEAS).
    pub weight: f64,
    /// Width of the dead band for `norm = 1` (MEAS_GAP).
    pub gap: f64,
    /// Weight of the deviation from the prior model values, with no dead band (WMODEL).
    pub model_weight: f64,
    /// EV_WGT_SLOPE `s`: both weights at grid step `k` of an `N`-point horizon are multiplied by
    /// `1 + s · min(k, N − 2)`; interior nodes of step `k` use `k − 1`. Data rows (IMODE 2) are
    /// not weighted (contracts A-42).
    pub slope: f64,
}

/// A complementarity condition `a · b = 0` between two nonnegative quantities, held as a slot
/// variable `w` (unbounded: it is nonnegative through the bounds of `a` and `b`) with the
/// constraint `w = a · b` (docs/numerical/complementarity.md). The
/// solver drives every slot to zero with an exact penalty `ρ Σ w` whose weight it raises until
/// the slots vanish; the reported objective leaves the penalty out.
///
/// An **elastic** slot (`elastic = true`) instead relaxes a product inequality `a · b ≤ 0` (or
/// `≥ 0`) that the model states itself: the row becomes `a · b − w ≤ 0` (`a · b + w ≥ 0`) with
/// `w ≥ 0` by its bound, and the same penalty drives `w` to zero (Anitescu's elastic mode,
/// docs/numerical/complementarity.md). No equality determines an elastic slot.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Complementarity {
    /// The slot variable `w`.
    pub slot: VariableId,
    /// Provenance (the object that asked for it).
    pub origin: Origin,
    /// `w` relaxes a product inequality (`w ≥ 0`) rather than defining `w = a · b`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub elastic: bool,
}

/// `output = Σ input` over every copy of the model that [`crate::transcribe::replicate`] makes (the data
/// rows of an estimation problem, GEKKO `vsum` in IMODE 2). The model itself holds the
/// one-copy form `output = input` as the ordinary constraint `equation`, so a model solved as it
/// is (one row) needs nothing else; `replicate` replaces that constraint by the sum over rows and
/// [`crate::transcribe::transcribe`] refuses it (a sum over a time horizon is not defined).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RowSum {
    /// The variable that holds the sum.
    pub output: VariableId,
    /// The summed expression.
    pub input: ExprId,
    /// The constraint `output = input` of the one-copy form.
    pub equation: EquationId,
    /// Provenance (the object that asked for it).
    pub origin: Origin,
}

/// A discrete-time recurrence on the grid points `t_0 … t_N` of a time horizon (GEKKO `arx`,
/// contracts A-38):
///
/// ```text
/// output[k] = Σ coef · of[k − lag] + constant      (k = 1 … N; of[k − lag] = 0 for k < lag)
/// ```
///
/// `output[0]` keeps its initial value like every variable at `t_0`. The grid index counts
/// points, not time, so the spacing of the grid does not enter. Only
/// [`crate::transcribe::transcribe`] gives it meaning, and only with NODES = 2; a model solved
/// as it is, [`crate::transcribe::replicate`] and the shooting residual refuse it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Recurrence {
    /// The variable the recurrence defines.
    pub output: VariableId,
    /// `(coefficient, lag ≥ 1, entity)` terms.
    pub terms: Vec<(f64, usize, PinTarget)>,
    /// Constant term.
    pub constant: f64,
    /// Provenance (the object that asked for it).
    pub origin: Origin,
}

/// A variable fitted to measurements (GEKKO CV with `FSTATUS=1` in IMODE 2 or 5).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Estimate {
    /// The measured variable.
    pub var: VariableId,
    /// Its objective.
    pub spec: EstimateSpec,
    /// One measurement per data row (IMODE 2), or per grid point `t_0 … t_N` or per collocation
    /// node (`Transcription::nodes` order, interior nodes included) in IMODE 5. NaN: none.
    pub measurements: Vec<f64>,
    /// The prior model values at the same points (for `model_weight`; NaN: none).
    pub prior: Vec<f64>,
}

/// A point of the time horizon `t_0 < … < t_N` of a transcribed model (GEKKO's `p(i).n(j)`
/// positions, resolved by the frontend).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HorizonPoint {
    /// Every copy of the entity.
    All,
    /// The grid point `t_k`, `k = 0 … N`.
    Grid(usize),
    /// Interior collocation node `node` (`1 … NODES−2`, in time order) of the interval
    /// `[t_{interval−1}, t_interval]`, `interval = 1 … N`.
    Interior {
        /// Interval `1 … N`.
        interval: usize,
        /// Interior node `1 … NODES−2`.
        node: usize,
    },
}

/// The entity a [`Pin`] acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PinTarget {
    /// A variable.
    Variable(VariableId),
    /// A parameter (fixed or a decision).
    Parameter(ParameterId),
}

/// A value fixed, released or tied at points of the horizon (GEKKO `fix`, `free` and
/// `Connection` with positions, contracts A-20). Pins are applied in order, so a later pin
/// overrides an earlier one at the same point. Only [`crate::transcribe`] gives them meaning.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Pin {
    /// Fix the copies at `at` to `value`, or to their current values when `None`.
    Fix {
        /// Entity.
        target: PinTarget,
        /// Where.
        at: HorizonPoint,
        /// Value.
        value: Option<f64>,
    },
    /// Give the copies at `at` the entity's own bounds (frees a fixed initial value).
    Free {
        /// Entity.
        target: PinTarget,
        /// Where.
        at: HorizonPoint,
    },
    /// `a = b` between two single copies; an [`HorizonPoint::All`] side is taken at the other
    /// side's point.
    Equal {
        /// Left side.
        a: (PinTarget, HorizonPoint),
        /// Right side.
        b: (PinTarget, HorizonPoint),
        /// Provenance.
        origin: Origin,
    },
}

/// A parameter.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameter {
    /// Display name.
    pub name: String,
    /// Role.
    pub role: ParameterRole,
    /// Lower bound (`-inf` if none).
    pub lower: f64,
    /// Upper bound (`+inf` if none).
    pub upper: f64,
    /// Values.
    pub values: Values,
    /// MV_TYPE = 1 on a GEKKO MV: inside each interval of a dynamic model the value moves
    /// linearly from its value at `t_{k−1}` to its value at `t_k` (A-18, A-49). Applies whether
    /// the solver chooses the value or not; a decision also records it in
    /// [`DecisionSpec::linear`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub linear: bool,
    /// Optional non-uniform DMC move-blocking schedule (block lengths in grid steps, e.g.
    /// `[1, 1, 2, 4, 8]`) for a piecewise decision parameter. Empty uses uniform
    /// [`DecisionSpec::step`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub move_blocks: Vec<usize>,
}

impl Parameter {
    /// Whether the value moves linearly inside each interval (MV_TYPE = 1), as a fixed
    /// trajectory or as a decision.
    pub fn moves_linearly(&self) -> bool {
        self.linear || matches!(self.role, ParameterRole::Decision(d) if d.linear)
    }
}

/// A named constant (its value is also inlined into expressions).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constant {
    /// Display name.
    pub name: String,
    /// Value.
    pub value: f64,
}

/// A named intermediate: an explicit definition inlined into the graph (ADR-0003).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Intermediate {
    /// Display name.
    pub name: String,
    /// Defining expression.
    pub expr: ExprId,
}

/// Where an IR item came from, for diagnostics.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Origin {
    /// Human-readable label such as `"equation 2"`.
    pub label: String,
    /// Source text, if any.
    pub source: Option<String>,
}

#[cfg(feature = "serde")]
fn default_priority_weight() -> f64 {
    1.0
}

#[cfg(feature = "serde")]
fn neg_inf() -> f64 {
    f64::NEG_INFINITY
}

#[cfg(feature = "serde")]
fn pos_inf() -> f64 {
    f64::INFINITY
}

/// Structural role of a constraint, used by iterative give-up recovery to distinguish
/// immutable numerical/physical laws from releasable user equations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConstraintRole {
    /// User-defined equation or inequality (releasable in give-up order).
    #[default]
    User,
    /// Controlled-variable operating limit or dead-band constraint (`CV.TIER` / DMC CV zone).
    ControlLimit,
    /// Process dynamics equation (differential ODE row or DMC prediction/accumulator).
    Dynamics,
    /// Physical actuator move-rate limit (`DMAX`, `DMAXHI`, `DMAXLO`); never auto-released.
    MoveLimit,
    /// Orthogonal collocation integration row; never auto-released.
    Collocation,
    /// Automatic numerical domain guard equality (`__domain_guard_*`); never auto-released.
    DomainGuard,
}

impl ConstraintRole {
    /// True if this constraint must never be released by automatic give-up recovery.
    pub fn is_immutable(self) -> bool {
        matches!(
            self,
            ConstraintRole::DomainGuard | ConstraintRole::Collocation | ConstraintRole::MoveLimit
        )
    }
}

/// A constraint `lower <= expr <= upper` (ADR-0008).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constraint {
    /// Residual expression (`lhs - rhs` for frontend relations).
    pub expr: ExprId,
    /// Lower bound.
    pub lower: f64,
    /// Upper bound.
    pub upper: f64,
    /// Provenance.
    pub origin: Origin,
    /// DMC give-up priority tier: `None` or `Some(0)` is a hard constraint (never relaxed);
    /// `Some(k)` with `k >= 1` is a soft constraint at tier `k` (smaller `k` = higher priority).
    #[cfg_attr(feature = "serde", serde(default))]
    pub priority: Option<u32>,
    /// Relative weight within the constraint's priority tier (default `1.0`).
    #[cfg_attr(feature = "serde", serde(default = "default_priority_weight"))]
    pub priority_weight: f64,
    /// Structural role of this constraint for automatic iterative give-up recovery.
    #[cfg_attr(feature = "serde", serde(default))]
    pub role: ConstraintRole,
}

impl Constraint {
    /// True for equality constraints.
    pub fn is_equality(&self) -> bool {
        self.lower == self.upper
    }

    /// Priority tier (`>= 1`) if this constraint is soft/prioritized, or `None` if hard.
    pub fn tier(&self) -> Option<u32> {
        self.priority.filter(|&p| p > 0)
    }

    /// True if this constraint participates in tiered give-up relaxation.
    pub fn is_soft(&self) -> bool {
        self.tier().is_some()
    }
}

/// Optimization sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Sense {
    /// Minimize.
    Minimize,
    /// Maximize (contributes `-expr` to the total minimization objective).
    Maximize,
}

/// One objective term. Terms are summed (maximize terms negated).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Objective {
    /// Expression.
    pub expr: ExprId,
    /// Sense.
    pub sense: Sense,
    /// Provenance.
    pub origin: Origin,
}

/// The mathematical model.
#[derive(Clone, Debug, Default)]
pub struct Model {
    /// Expression arena shared by all items.
    pub exprs: ExprArena,
    /// Variables.
    pub variables: IdVec<VariableId, Variable>,
    /// Parameters.
    pub parameters: IdVec<ParameterId, Parameter>,
    /// Named constants (metadata; values are inlined).
    pub constants: IdVec<ConstantId, Constant>,
    /// Intermediates (metadata + their expression roots for value reporting).
    pub intermediates: IdVec<IntermediateId, Intermediate>,
    /// Constraints in declaration order.
    pub constraints: IdVec<EquationId, Constraint>,
    /// Objective terms in declaration order.
    pub objectives: IdVec<ObjectiveId, Objective>,
    /// Controlled variables (dynamic optimization only).
    pub controls: Vec<Control>,
    /// Values fixed, released or tied at points of the horizon (dynamic models only).
    pub pins: Vec<Pin>,
    /// Variables fitted to measurements (estimation only).
    pub estimates: Vec<Estimate>,
    /// Constant objective terms added once to a transcribed model (not per node), such as the
    /// move cost of a fixed MV in IMODE 5. Only [`crate::transcribe`] gives them meaning.
    pub objective_constants: Vec<(f64, Origin)>,
    /// Data-defined functions that [`crate::Node::Table1`] / [`crate::Node::Table2`] call
    /// (splines, ADR-0015).
    pub tables: Vec<crate::table::Table>,
    /// Complementarity conditions the solver must satisfy exactly (see [`Complementarity`]).
    pub complementarity: Vec<Complementarity>,
    /// Sums over the copies of a replicated model (see [`RowSum`]).
    pub row_sums: Vec<RowSum>,
    /// Discrete-time recurrences on the grid of a time horizon (see [`Recurrence`]).
    pub recurrences: Vec<Recurrence>,
    /// Entities restricted to whole numbers (ADR-0017). A variable here is integer as it is; a
    /// decision parameter's copies become integer variables in [`crate::transcribe`]. The
    /// solver never relaxes them (gekko-rs-solvers `minlp`).
    pub integers: Vec<PinTarget>,
}

impl Model {
    /// Variable initial values as a dense vector (scalars only; `None` if any is a trajectory).
    pub fn initial_point(&self) -> Option<Vec<f64>> {
        self.variables
            .values()
            .map(|v| v.initial.scalar())
            .collect()
    }

    /// Parameter values as a dense vector (scalars only).
    pub fn parameter_point(&self) -> Option<Vec<f64>> {
        self.parameters
            .values()
            .map(|p| p.values.scalar())
            .collect()
    }

    /// True if any constraint in the model carries a soft priority tier (`tier >= 1`).
    pub fn has_tiered_constraints(&self) -> bool {
        self.constraints.values().any(Constraint::is_soft)
    }
}
