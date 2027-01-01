//! Semantic lowering: `RawModel` (GEKKO-shaped) → `gekko_rs_core::Model` (GEKKO-independent).
//!
//! All GEKKO semantics live here so they are testable without Python. Every unsupported
//! feature is reported **before** any evaluation or solve (spec §1.2 item 8), with the entity
//! and the manifest feature id. Lowering collects as many diagnostics as it can instead of
//! stopping at the first one, so `gekko_rust.check(m)` can list everything at once.

use crate::raw::{
    EntityClass, ObjSense, OptionValue, RawChange, RawEntity, RawModel, RawOp, RawValue, RawWindow,
    Rel, RAW_SCHEMA_VERSION,
};
use gekko_rs_core::builder::origin;
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_core::domain_guard::{DomainGuardOptions, SqrtReformulation};
use gekko_rs_core::grid_fit::smoothing_grid_spline;
use gekko_rs_core::ids::{ExprId, VariableId};
use gekko_rs_core::model::{
    ControlSpec, DecisionKind, DecisionSpec, EstimateSpec, HorizonPoint, ParameterRole, Pin,
    PinTarget, Recurrence, Sense, Values,
};
use gekko_rs_core::transcribe::{replicate, transcribe, Transcription};
use gekko_rs_core::{Func, Model, ModelBuilder, Table};
use gekko_rs_solvers::minlp::{BranchMethod, MinlpOptions};
use gekko_rs_solvers::{
    ActiveSetOptions, ActiveSetStrategy, Algorithm, EquationGiveUpPolicy, HessianApproximation,
    HigherOrderGate, StepMethod, ThirdOrderSource, TierOptions, TierStrategy,
    DEFAULT_LBFGS_HISTORY, DEFAULT_THIRD_ORDER_HISTORY,
};
use std::collections::{BTreeMap, HashMap};

/// Why the model is being lowered; some checks only matter for solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowerPurpose {
    /// `compile_model` / evaluation only.
    Evaluate,
    /// A solve was requested (stricter: e.g. solver options must be understood).
    Solve,
}

/// IMODEs whose lowering is implemented so far: steady-state simulation and optimization,
/// simultaneous dynamic simulation (collocation, docs/numerical/collocation.md) and simultaneous
/// dynamic optimization (docs/numerical/mpc-option-semantics.md).
const SUPPORTED_IMODES: [i64; 6] = [1, 2, 3, 4, 5, 6];
/// Steady-state IMODEs (scalar values only).
const STEADY_IMODES: [i64; 3] = [1, 2, 3];

#[derive(Clone, Copy)]
enum Sym {
    Const(f64),
    Var(gekko_rs_core::VariableId),
    Param(gekko_rs_core::ParameterId),
    Inter(ExprId),
}

/// Global options that lowering reads as numbers (see `global`). RTOL, OTOL, MAX_ITER and
/// MAX_TIME are read and checked by the Python adapter (solve.py `solver_options`).
const NUMERIC_GLOBAL_OPTIONS: [&str; 14] = [
    "IMODE",
    "NODES",
    "COLDSTART",
    "CYCLECOUNT",
    "SENSITIVITY",
    "TIME_SHIFT",
    "MV_STEP_HOR",
    "MV_DCOST_SLOPE",
    "MV_TYPE",
    "CV_TYPE",
    "CV_WGT_START",
    "CV_WGT_SLOPE",
    "EV_TYPE",
    "EV_WGT_SLOPE",
];

fn unsupported(msg: impl Into<String>, feature: &str) -> Diagnostic {
    Diagnostic::new(ErrorKind::UnsupportedFeature, msg).feature(feature)
}

/// Manifest feature id for a GEKKO 1.3.3 object type string (`gekko.py` `_objects.append`).
/// `abs`, `max`, `min`, `sign` are emitted by `abs2`, `max2`, `min2`, `sign2`; `lti` by
/// `state_space`. Anything else (e.g. the chemical library's `thermo_*`, `Feed`, `Mixer`) is
/// `obj.unknown`.
fn object_feature(ty: &str) -> &'static str {
    match ty {
        "sum" => "obj.sum",
        "vsum" => "obj.vsum",
        "periodic" => "obj.periodic",
        "abs" => "obj.abs2",
        "max" | "min" => "obj.max2_min2",
        "sign" => "obj.sign2_if2",
        "pwl" => "obj.pwl",
        "cspline" => "obj.cspline",
        "bspline" => "obj.bspline",
        "axb" => "obj.axb",
        "qobj" => "obj.qobj",
        "lti" => "obj.state_space",
        "arx" => "obj.arx",
        _ => "obj.unknown",
    }
}

/// One index of GEKKO's `p(i).n(j)` position: a number or `end`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PosIdx {
    End,
    At(usize),
}

/// A position `p(i).n(j)`: step `i` of the horizon, node `j` inside it.
type Pos = (PosIdx, PosIdx);

/// What `fix`, `free` and `Connection(x, value)` ask for (contracts A-20).
#[derive(Clone, Copy, Debug, PartialEq)]
enum PinAction {
    /// `x=value`: the value at that position.
    Value(f64),
    /// `x=fixed`: the solver may not change it.
    Fixed,
    /// `x=calculated`: the solver computes it.
    Calculated,
}

/// One string of `m._connections` (contracts §7).
#[derive(Clone, Debug, PartialEq)]
enum Conn {
    /// `a=b`: `Connection(a, b)`; `b` becomes an alias of `a` (A-14).
    Alias(String, String),
    /// Any connection that names an object attribute (`obj.attr`), with the objects it names.
    /// `port` is `(var, obj, attr)` for the plain form `var = obj.attr` that object ports use
    /// (`sum` objects: `x[i]` and `y`, contracts §8).
    Object {
        objects: Vec<String>,
        port: Option<(String, String, String)>,
    },
    /// `[p(i).n(j).]x = value | fixed | calculated` (`fix`, `free`, `Connection(x, value)`).
    Pin {
        name: String,
        pos: Option<Pos>,
        action: PinAction,
    },
    /// `a = b` with a position on at least one side (`Connection(a, b, pos1, pos2)`).
    Tie {
        a: (String, Option<Pos>),
        b: (String, Option<Pos>),
    },
    /// Not a form GEKKO 1.3.3 emits.
    Malformed,
}

fn is_name(t: &str) -> bool {
    !t.is_empty()
        && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !t.starts_with(|c: char| c.is_ascii_digit())
}

fn pos_idx(t: &str) -> Option<PosIdx> {
    match t.trim() {
        "end" => Some(PosIdx::End),
        n => n.parse::<usize>().ok().map(PosIdx::At),
    }
}

/// `name` or `p(i).n(j).name` (gekko.py `Connection`).
fn parse_side(t: &str) -> Option<(String, Option<Pos>)> {
    let t = t.trim();
    if is_name(t) {
        return Some((t.to_string(), None));
    }
    let rest = t.strip_prefix("p(")?;
    let (i, rest) = rest.split_once(")")?;
    let rest = rest.strip_prefix(".n(")?;
    let (j, rest) = rest.split_once(")")?;
    let name = rest.strip_prefix('.')?;
    let pos = (pos_idx(i)?, pos_idx(j)?);
    is_name(name).then(|| (name.to_string(), Some(pos)))
}

fn parse_connection(s: &str) -> Conn {
    let Some((l, r)) = s.split_once('=') else {
        return Conn::Malformed;
    };
    let (l, r) = (l.trim(), r.trim());
    let action = match r {
        "fixed" => Some(PinAction::Fixed),
        "calculated" => Some(PinAction::Calculated),
        _ => r.parse::<f64>().ok().map(PinAction::Value),
    };
    if l.starts_with("p(") || r.starts_with("p(") {
        return match (parse_side(l), action) {
            (Some((name, pos)), Some(action)) => Conn::Pin { name, pos, action },
            (Some(a), None) => match parse_side(r) {
                Some(b) => Conn::Tie { a, b },
                None => Conn::Malformed,
            },
            _ => Conn::Malformed,
        };
    }
    let object_of = |t: &str| t.split_once('.').map(|(o, _)| o.to_string());
    let objects: Vec<String> = [l, r].iter().filter_map(|t| object_of(t)).collect();
    if !objects.is_empty() && !(action.is_some() && object_of(l).is_none()) {
        if objects.iter().any(|o| !is_name(o)) {
            return Conn::Malformed;
        }
        let port = match (is_name(l), r.split_once('.')) {
            (true, Some((o, attr))) => Some((l.to_string(), o.to_string(), attr.to_string())),
            _ => None,
        };
        return Conn::Object { objects, port };
    }
    if let Some(action) = action {
        return if is_name(l) {
            Conn::Pin {
                name: l.to_string(),
                pos: None,
                action,
            }
        } else {
            Conn::Malformed
        };
    }
    if is_name(l) && is_name(r) {
        Conn::Alias(l.to_string(), r.to_string())
    } else {
        Conn::Malformed
    }
}

/// The horizon point of `p(i).n(j)` on a grid of `n + 1` points with `nodes` collocation points
/// per step: node 1 of step `i` is `t_{i−1}`, node `nodes` (`end`) is `t_i`, and `p(0).n(end)` is
/// `t_0` (e2e/benchmark_jennings_test.py, A-20).
fn horizon_point(pos: Pos, n: usize, nodes: usize) -> Result<HorizonPoint, String> {
    let i = match pos.0 {
        PosIdx::End => n,
        PosIdx::At(i) => i,
    };
    let j = match pos.1 {
        PosIdx::End => nodes,
        PosIdx::At(j) => j,
    };
    if i > n {
        return Err(format!(
            "step {i} is past the last step of the horizon ({n})"
        ));
    }
    if j == 0 || j > nodes {
        return Err(format!("node {j} is outside 1..={nodes} (NODES)"));
    }
    if j == nodes {
        Ok(HorizonPoint::Grid(i))
    } else if i == 0 {
        Err(format!("step 0 has only its end node (got node {j})"))
    } else if j == 1 {
        Ok(HorizonPoint::Grid(i - 1))
    } else {
        Ok(HorizonPoint::Interior {
            interval: i,
            node: j - 1,
        })
    }
}

/// The value array index that `Connection(x, value, pos1)` writes into GEKKO's csv
/// (`_override_csv` in gekko.py: `None` → 0, `end` → the last time point, `i` → `i`).
fn override_index(pos: Option<Pos>, n_time: usize) -> usize {
    match pos {
        None => 0,
        Some((PosIdx::End, _)) => n_time.saturating_sub(1),
        Some((PosIdx::At(i), _)) => i,
    }
}

/// `e` with the values that numeric connections write into GEKKO's csv (A-20).
fn with_overrides(e: &RawEntity, ov: &[(usize, f64)], dynamic: bool, n_time: usize) -> RawEntity {
    let mut e = e.clone();
    if ov.is_empty() {
        return e;
    }
    if !dynamic {
        if let Some(&(_, v)) = ov.iter().rev().find(|(i, _)| *i == 0) {
            e.value = RawValue::Scalar(v);
        }
        return e;
    }
    let mut a = match &e.value {
        RawValue::Scalar(v) => vec![*v; n_time],
        RawValue::Array(a) if a.len() == 1 => vec![a[0]; n_time],
        RawValue::Array(a) => a.clone(),
        RawValue::Symbolic(_) => return e,
    };
    for &(i, v) in ov {
        if let Some(x) = a.get_mut(i) {
            *x = v;
        }
    }
    e.value = RawValue::Array(a);
    e
}

/// Merged variables from `Connection(a, b)` between two `m.Var`s, as `(alias, target)` with
/// chains resolved to the first variable (A-14). Invalid connections are left to [`lower`].
pub fn connection_aliases(raw: &RawModel) -> Vec<(String, String)> {
    let is_var: std::collections::HashSet<&str> = raw
        .variables
        .iter()
        .filter(|v| v.class == EntityClass::Var)
        .map(|v| v.name.as_str())
        .collect();
    let mut parent: HashMap<String, String> = HashMap::new();
    let find = |parent: &HashMap<String, String>, mut n: String| {
        while let Some(p) = parent.get(&n) {
            n = p.clone();
        }
        n
    };
    for c in &raw.connections {
        if let Conn::Alias(a, b) = parse_connection(c) {
            if !is_var.contains(a.as_str()) || !is_var.contains(b.as_str()) {
                continue;
            }
            let (ra, rb) = (find(&parent, a), find(&parent, b));
            if ra != rb {
                parent.insert(rb, ra);
            }
        }
    }
    let mut out: Vec<(String, String)> = parent
        .keys()
        .map(|k| (k.clone(), find(&parent, k.clone())))
        .collect();
    out.sort();
    out
}

/// What `lower` derives from the model as a whole: the mode and the size of the horizon.
#[derive(Clone, Copy)]
struct Setting {
    imode: i64,
    dynamic: bool,
    first_solve: bool,
    n_time: usize,
    /// Whether entity values are arrays (dynamic modes and IMODE 2) and how many points they have.
    arrays: bool,
    n_pts: usize,
}

/// GEKKO objects (`raw.objects`) with the connections that bind their ports, and the
/// connection data the later stages need.
struct Objects<'a> {
    /// `sum` objects (y = Σ xᵢ) and their port bindings: x[1..n] and y.
    sums: Vec<(String, usize)>,
    ports: HashMap<String, (Vec<Vec<String>>, Vec<String>)>,
    /// `periodic` objects (x(t_N) = x(t_0), dynamic only) and the variables connected to them.
    periodic: BTreeMap<String, Vec<String>>,
    /// `lti` objects (m.state_space) with their (port, index, variable) connections.
    lti: BTreeMap<String, Vec<(char, usize, String)>>,
    /// `sign` objects (m.sign2) with their x and y connections.
    signs: BTreeMap<String, (Vec<String>, Vec<String>)>,
    /// `cspline`, `pwl` and `bspline` objects: attribute name → connected variables.
    splines: BTreeMap<String, (SplineKind, HashMap<String, Vec<String>>)>,
    /// `vsum`, `max`, `min` and `abs` objects (A-37): attribute name → connected variables.
    ported: BTreeMap<String, (PortKind, HashMap<String, Vec<String>>)>,
    /// `arx` objects (A-38): (port 'u' or 'y', index from 1, connected variable).
    arxs: BTreeMap<String, Vec<(char, usize, String)>>,
    /// `axb` and `qobj` objects (A-41): x[i] index from 1 → connected entity.
    linear: BTreeMap<String, (LinearKind, Vec<(usize, String)>)>,
    /// Values that `Connection(x, value)` writes, and parameters freed over the whole horizon.
    overrides: HashMap<String, Vec<(usize, f64)>>,
    freed: std::collections::HashSet<String>,
    conns: Vec<Conn>,
    var_class: HashMap<&'a str, EntityClass>,
    aliases: HashMap<String, String>,
}

/// The model being built, its symbol table and the diagnostics collected so far.
struct Lowering {
    b: ModelBuilder,
    syms: HashMap<String, Sym>,
    diags: Vec<Diagnostic>,
}

/// Add a name to the symbol table; a name used twice is a diagnostic.
fn define(
    syms: &mut HashMap<String, Sym>,
    diags: &mut Vec<Diagnostic>,
    name: &str,
    s: Sym,
    what: &str,
) {
    if syms.insert(name.to_string(), s).is_some() {
        diags.push(
            Diagnostic::new(
                ErrorKind::DuplicateName,
                format!("name '{name}' is used by more than one entity"),
            )
            .entity(format!("{what} {name}"))
            .remedy("give entities distinct name= arguments"),
        );
    }
}

/// Lower a raw GEKKO model to the IR.
///
/// The stages run in a fixed order, each adding to the model and the diagnostics: the order is
/// part of the result (entity ids, equation order), so it must not change (review R-23).
pub fn lower(raw: &RawModel, purpose: LowerPurpose) -> Result<Model, ModelError> {
    let mut diags: Vec<Diagnostic> = Vec::new();
    let s = model_checks(raw, &mut diags)?;
    let ob = collect_objects(raw, &s, &mut diags);
    if purpose == LowerPurpose::Solve && SHOOTING_IMODES.contains(&imode(raw)) {
        shooting_settings(raw, &mut diags);
    } else if purpose == LowerPurpose::Solve {
        // APOPT's minlp_* options drive the integer search (A-39); anything else is reported.
        minlp_settings(raw, &mut diags);
    }
    let mut lw = Lowering {
        b: ModelBuilder::new(),
        syms: HashMap::new(),
        diags,
    };
    define_entities(&mut lw, raw, &s, &ob);
    apply_connections(&mut lw, raw, &s, &ob);
    pin_periodic(&mut lw, &s, &ob);
    lower_intermediates(&mut lw, raw, &s);
    lower_equations(&mut lw, raw, &s);
    expand_sums(&mut lw, &ob);
    expand_state_space(&mut lw, raw, &ob);
    expand_signs(&mut lw, &s, &ob);
    expand_splines(&mut lw, raw, &s, &ob);
    expand_ported(&mut lw, &s, &ob);
    expand_arx(&mut lw, raw, &ob);
    expand_linear(&mut lw, raw, &ob);
    lower_objectives(&mut lw, raw, &s);
    let Lowering { b, diags, .. } = lw;
    if diags.is_empty() {
        Ok(b.finish())
    } else {
        Err(ModelError { diagnostics: diags })
    }
}

/// Model-level checks and the mode and horizon of the model.
fn model_checks(raw: &RawModel, diags: &mut Vec<Diagnostic>) -> Result<Setting, ModelError> {
    // ---- model-level checks ---------------------------------------------------------------
    if raw.schema_version != RAW_SCHEMA_VERSION {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "raw model schema '{}' is not '{RAW_SCHEMA_VERSION}'",
                raw.schema_version
            ),
        )
        .into());
    }
    if raw.remote {
        diags.push(
            unsupported(
                "GEKKO(remote=True) models are not supported: GEKKO runs locally in Rust",
                "model.remote_true",
            )
            .remedy("create the model with GEKKO(remote=False)"),
        );
    }
    // The global options the Rust path reads as numbers: text would read as "not set" and fall
    // back to the default (IMODE = "6" solving as IMODE 3), so it is an error.
    for name in NUMERIC_GLOBAL_OPTIONS {
        if let Some(OptionValue::Str(text)) = raw.global_options.get(name) {
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("must be a number, got {text:?}"),
                )
                .entity(format!("m.options.{name}")),
            );
        }
    }
    if !raw.compounds.is_empty() {
        diags.push(unsupported(
            "chemical compounds are not supported",
            "model.compounds",
        ));
    }
    let imode = raw
        .global_options
        .get("IMODE")
        .and_then(OptionValue::as_f64)
        .unwrap_or(3.0) as i64;
    // IMODE 7, 8 and 9 build the IMODE 4, 5 and 6 problems; the binding integrates them or
    // solves them by shooting instead of on the whole horizon at once (shooting.md, A-35, A-36).
    shooting_integer_check(raw, imode, diags);
    shooting_pin_check(raw, imode, diags);
    let imode = if SHOOTING_IMODES.contains(&imode) {
        imode - 3
    } else {
        imode
    };
    let dynamic = !STEADY_IMODES.contains(&imode);
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    let n_time = raw.time.as_ref().map_or(0, Vec::len);
    if dynamic && SUPPORTED_IMODES.contains(&imode) && n_time < 2 {
        diags.push(
            Diagnostic::new(
                ErrorKind::InvalidModel,
                format!("IMODE={imode} needs m.time with at least 2 points, got {n_time}"),
            )
            .entity("m.time"),
        );
    }
    // IMODE 2: one copy of the model per data row; arrays give one value per row (all arrays
    // share one length, scalars apply to every row).
    let n_rows = if imode == 2 { data_rows(raw) } else { 0 };
    let (arrays, n_pts) = if dynamic {
        (true, n_time)
    } else {
        (imode == 2, n_rows)
    };
    estimation_options(raw, imode, diags);
    if !SUPPORTED_IMODES.contains(&imode) {
        diags.push(
            unsupported(
                format!("IMODE={imode} is not supported yet (supported: 1 to 9)"),
                &format!("imode.{imode}"),
            )
            .entity("m.options.IMODE"),
        );
    }
    // SENSITIVITY=1: the adapter writes sensitivity files after a steady-state solve
    // (A-44). Row numbering in IMODE 2 and dynamic modes depends on discretization
    // discretization, so those are rejected before solving.
    if global(raw, "SENSITIVITY").unwrap_or(0.0) != 0.0 && !matches!(imode, 1 | 3) {
        diags.push(
            unsupported(
                format!("SENSITIVITY=1 is supported only in IMODE 1 and 3, not IMODE {imode}"),
                "opt.sensitivity",
            )
            .entity("m.options.SENSITIVITY"),
        );
    }
    Ok(Setting {
        imode,
        dynamic,
        first_solve,
        n_time,
        arrays,
        n_pts,
    })
}

/// Objects and connections (contracts §7–§8): which objects exist and what their ports are
/// connected to.
fn collect_objects<'a>(raw: &'a RawModel, s: &Setting, diags: &mut Vec<Diagnostic>) -> Objects<'a> {
    let Setting {
        dynamic, n_time, ..
    } = *s;
    // ---- objects and connections (contracts §7–§8) ------------------------------------------
    // Supported: `sum` objects (y = Σ xᵢ) and `Connection(a, b)` between two m.Var (A-14).
    let mut sums: Vec<(String, usize)> = Vec::new();
    // `periodic` objects (x(t_N) = x(t_0), dynamic only) and the variables connected to them.
    let mut periodic: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    // `lti` objects (m.state_space) with their (port, index, variable) connections.
    let mut lti: std::collections::BTreeMap<String, Vec<(char, usize, String)>> =
        Default::default();
    // `sign` objects (m.sign2: y = sign(x) by complementarity) with their x and y connections.
    let mut signs: std::collections::BTreeMap<String, (Vec<String>, Vec<String>)> =
        Default::default();
    // `cspline` (y = S(x)), `pwl` (y = L(x)) and `bspline` (z = S(x, y)) objects with their
    // ports (A-29, A-32, A-30):
    // attribute name → connected variables.
    let mut splines: std::collections::BTreeMap<
        String,
        (SplineKind, HashMap<String, Vec<String>>),
    > = Default::default();
    // `vsum`, `max`, `min` and `abs` objects (m.vsum, m.max2, m.min2, m.abs2; A-37).
    let mut ported: std::collections::BTreeMap<String, (PortKind, HashMap<String, Vec<String>>)> =
        Default::default();
    // `arx` objects (m.arx; A-38) with their (port, index, variable) connections.
    let mut arxs: BTreeMap<String, Vec<(char, usize, String)>> = Default::default();
    // `axb` (A x = b, ≤, ≥) and `qobj` (½ xᵀA x + bᵀx) objects with their x[i] bindings (A-41).
    let mut linear: BTreeMap<String, (LinearKind, Vec<(usize, String)>)> = Default::default();
    let mut unsupported_objects: Vec<String> = Vec::new();
    for o in &raw.objects {
        let (name, ty) = o
            .split_once('=')
            .map(|(a, b)| (a.trim(), b.trim()))
            .unwrap_or((o.as_str(), "?"));
        let ty_base = ty.split('(').next().unwrap_or(ty).trim();
        let arg = ty
            .strip_prefix(ty_base)
            .map(str::trim)
            .and_then(|t| t.strip_prefix('('))
            .and_then(|t| t.strip_suffix(')'))
            .and_then(|t| t.trim().parse::<usize>().ok());
        match (ty_base, arg) {
            ("sum", Some(n)) => sums.push((name.to_string(), n)),
            ("lti", None) if dynamic => {
                lti.insert(name.to_string(), Vec::new());
            }
            ("sign", None) => {
                signs.insert(name.to_string(), (Vec::new(), Vec::new()));
            }
            ("periodic", None) if dynamic => {
                periodic.insert(name.to_string(), Vec::new());
            }
            ("cspline", None) => {
                splines.insert(name.to_string(), (SplineKind::Cubic, HashMap::new()));
            }
            ("bspline", None) => {
                splines.insert(name.to_string(), (SplineKind::BSpline, HashMap::new()));
            }
            ("pwl", None) => {
                splines.insert(name.to_string(), (SplineKind::Linear, HashMap::new()));
            }
            ("axb", None) => {
                linear.insert(name.to_string(), (LinearKind::Axb, Vec::new()));
            }
            ("qobj", None) => {
                linear.insert(name.to_string(), (LinearKind::Qobj, Vec::new()));
            }
            ("arx", None) if dynamic => {
                arxs.insert(name.to_string(), Vec::new());
            }
            ("arx", None) => {
                unsupported_objects.push(name.to_string());
                diags.push(
                    unsupported(
                        format!("GEKKO object '{name}' (arx) is a discrete-time model and needs a time horizon (IMODE 4 to 6)"),
                        "obj.arx",
                    )
                    .entity(format!("object {name}")),
                );
            }
            ("vsum", None) if dynamic => {
                unsupported_objects.push(name.to_string());
                diags.push(
                    unsupported(
                        format!("GEKKO object '{name}' (vsum) is supported only in IMODE 1, 2 and 3: a sum over the time horizon is not defined (not supported in IMODE 4 to 7, A-37)"),
                        "obj.vsum",
                    )
                    .entity(format!("object {name}")),
                );
            }
            ("vsum", None) => {
                ported.insert(name.to_string(), (PortKind::VSum, HashMap::new()));
            }
            ("max", None) => {
                ported.insert(name.to_string(), (PortKind::Max, HashMap::new()));
            }
            ("min", None) => {
                ported.insert(name.to_string(), (PortKind::Min, HashMap::new()));
            }
            ("abs", None) => {
                ported.insert(name.to_string(), (PortKind::Abs, HashMap::new()));
            }
            _ => {
                unsupported_objects.push(name.to_string());
                diags.push(
                    unsupported(
                        format!("GEKKO object '{name}' of type '{ty_base}' is not supported yet"),
                        object_feature(ty_base),
                    )
                    .entity(format!("object {name}")),
                );
            }
        }
    }
    let var_class: HashMap<&str, EntityClass> = raw
        .variables
        .iter()
        .chain(&raw.parameters)
        .map(|e| (e.name.as_str(), e.class))
        .collect();
    let aliases: HashMap<String, String> = connection_aliases(raw).into_iter().collect();
    // Port bindings per sum object: x[1..n] and y.
    let mut ports: HashMap<String, (Vec<Vec<String>>, Vec<String>)> = sums
        .iter()
        .map(|(name, n)| (name.clone(), (vec![Vec::new(); *n], Vec::new())))
        .collect();
    let conns: Vec<Conn> = raw
        .connections
        .iter()
        .map(|c| parse_connection(c))
        .collect();
    // Values that `Connection(x, value)` writes into GEKKO's csv, and parameters freed over the
    // whole horizon (`m.free(p)`), which become variables (A-20).
    let mut overrides: HashMap<String, Vec<(usize, f64)>> = HashMap::new();
    let mut freed: std::collections::HashSet<String> = std::collections::HashSet::new();
    for conn in &conns {
        if let Conn::Pin { name, pos, action } = conn {
            match action {
                PinAction::Value(v) => overrides
                    .entry(name.clone())
                    .or_default()
                    .push((override_index(*pos, n_time), *v)),
                PinAction::Calculated
                    if pos.is_none()
                        && var_class.get(name.as_str()) == Some(&EntityClass::Param) =>
                {
                    freed.insert(name.clone());
                }
                _ => {}
            }
        }
    }
    for (c, conn) in raw.connections.iter().zip(&conns) {
        let bad = |msg: String| {
            Diagnostic::new(ErrorKind::InvalidModel, msg)
                .entity("connection")
                .at(c.clone(), None)
        };
        match conn.clone() {
            Conn::Alias(a, b) => {
                let ca = var_class.get(a.as_str()).copied();
                let cb = var_class.get(b.as_str()).copied();
                match (ca, cb) {
                    (Some(EntityClass::Var), Some(EntityClass::Var)) => {}
                    (None, _) | (_, None) => {
                        let n = if ca.is_none() { &a } else { &b };
                        diags.push(
                            Diagnostic::new(
                                ErrorKind::UnknownName,
                                format!("connection refers to unknown variable '{n}'"),
                            )
                            .entity("connection")
                            .at(c.clone(), None),
                        );
                    }
                    _ => diags.push(
                        unsupported(
                            "Connection(a, b) is supported only between two m.Var (not parameters, FV/MV or SV/CV)",
                            "conn.alias",
                        )
                        .entity("connection")
                        .at(c.clone(), None),
                    ),
                }
            }
            Conn::Object { objects, port } => {
                if objects.iter().any(|o| unsupported_objects.contains(o)) {
                    continue; // the object itself is already reported as unsupported
                }
                if let [o] = objects.as_slice() {
                    if let Some(binds) = lti.get_mut(o) {
                        let parsed = port.as_ref().and_then(|(var, _, attr)| {
                            let (kind, rest) = attr.split_once('[')?;
                            let i = rest.strip_suffix(']')?.parse::<usize>().ok()?;
                            let kind = match kind {
                                "x" => 'x',
                                "u" => 'u',
                                "y" => 'y',
                                _ => return None,
                            };
                            Some((kind, i, var.clone()))
                        });
                        match parsed {
                            Some(b) => binds.push(b),
                            None => diags.push(bad(format!(
                                "state-space objects are connected only as 'v = {o}.x[i]', '{o}.u[i]' or '{o}.y[i]'"
                            ))),
                        }
                        continue;
                    }
                    if let Some((xs, ys)) = signs.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if attr == "x" => xs.push(var),
                            Some((var, _, attr)) if attr == "y" => ys.push(var),
                            _ => diags.push(bad(format!(
                                "sign objects are connected only as 'v = {o}.x' or 'v = {o}.y'"
                            ))),
                        }
                        continue;
                    }
                    if let Some((kind, binds)) = linear.get_mut(o) {
                        // 'v = o.x[i]' (gekko.py axb, qobj).
                        let parsed = port.as_ref().and_then(|(var, _, attr)| {
                            let i = attr
                                .strip_prefix("x[")?
                                .strip_suffix(']')?
                                .parse::<usize>()
                                .ok()?;
                            Some((i, var.clone()))
                        });
                        match parsed {
                            Some(b) => binds.push(b),
                            None => diags.push(bad(format!(
                                "{} objects are connected only as 'v = {o}.x[i]'",
                                kind.gekko()
                            ))),
                        }
                        continue;
                    }
                    if let Some(binds) = arxs.get_mut(o) {
                        // 'v = o.u', 'o.u[i]', 'o.y', 'o.y[i]' (gekko.py arx).
                        let parsed = port.as_ref().and_then(|(var, _, attr)| {
                            let (kind, rest) = attr.split_at(attr.len().min(1));
                            let kind = match kind {
                                "u" => 'u',
                                "y" => 'y',
                                _ => return None,
                            };
                            let i = if rest.is_empty() {
                                1
                            } else {
                                rest.strip_prefix('[')?
                                    .strip_suffix(']')?
                                    .parse::<usize>()
                                    .ok()?
                            };
                            Some((kind, i, var.clone()))
                        });
                        match parsed {
                            Some(b) => binds.push(b),
                            None => diags.push(bad(format!(
                                "arx objects are connected only as 'v = {o}.u[i]' or 'v = {o}.y[i]'"
                            ))),
                        }
                        continue;
                    }
                    if let Some((kind, binds)) = ported.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if kind.ports().contains(&attr.as_str()) => {
                                binds.entry(attr.clone()).or_default().push(var.clone())
                            }
                            _ => diags.push(bad(format!(
                                "{} objects are connected only as {}",
                                kind.gekko(),
                                kind.ports()
                                    .iter()
                                    .map(|a| format!("'v = {o}.{a}'"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ))),
                        }
                        continue;
                    }
                    if let Some((kind, binds)) = splines.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if kind.ports().contains(&attr.as_str()) => {
                                binds.entry(attr.clone()).or_default().push(var.clone())
                            }
                            _ => diags.push(bad(format!(
                                "{} objects are connected only as {}",
                                kind.gekko(),
                                kind.ports()
                                    .iter()
                                    .map(|a| format!("'v = {o}.{a}'"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ))),
                        }
                        continue;
                    }
                    if let Some(xs) = periodic.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if attr == "x" => xs.push(var),
                            _ => diags.push(bad(format!(
                                "periodic objects are connected only as 'v = {o}.x'"
                            ))),
                        }
                        continue;
                    }
                }
                if let Some(o) = objects.iter().find(|o| !ports.contains_key(o.as_str())) {
                    diags.push(bad(format!("connection to unknown object '{o}'")));
                    continue;
                }
                let Some((var, obj, attr)) = port else {
                    diags.push(bad(
                        "sum objects are connected only as 'v = sum_k.x[i]' or 'v = sum_k.y'"
                            .into(),
                    ));
                    continue;
                };
                if !var_class.contains_key(var.as_str()) {
                    diags.push(
                        Diagnostic::new(
                            ErrorKind::UnknownName,
                            format!("connection refers to unknown variable '{var}'"),
                        )
                        .entity("connection")
                        .at(c.clone(), None),
                    );
                    continue;
                }
                let (xs, ys) = ports.get_mut(obj.as_str()).expect("checked above");
                let index = attr
                    .strip_prefix("x[")
                    .and_then(|t| t.strip_suffix(']'))
                    .and_then(|t| t.parse::<usize>().ok());
                match (attr.as_str(), index) {
                    ("y", _) => ys.push(var),
                    (_, Some(i)) if (1..=xs.len()).contains(&i) => xs[i - 1].push(var),
                    (_, Some(i)) => diags.push(bad(format!(
                        "object '{obj}' has inputs x[1]..x[{}], got x[{i}]",
                        xs.len()
                    ))),
                    _ => diags.push(bad(format!("sum object '{obj}' has no attribute '{attr}'"))),
                }
            }
            Conn::Pin { .. } | Conn::Tie { .. } => {} // after the symbol table
            Conn::Malformed => diags.push(bad("unrecognized connection string".into())),
        }
    }
    Objects {
        sums,
        ports,
        periodic,
        lti,
        signs,
        splines,
        ported,
        arxs,
        linear,
        overrides,
        freed,
        conns,
        var_class,
        aliases,
    }
}

/// Constants, parameters and variables, in declaration order, and the aliases of connected
/// variables.
fn define_entities(lw: &mut Lowering, raw: &RawModel, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        imode,
        dynamic,
        first_solve,
        n_time,
        arrays,
        n_pts,
        ..
    } = *s;
    let Objects {
        overrides,
        freed,
        aliases,
        ..
    } = ob;
    // ---- symbol table -----------------------------------------------------------------------

    for c in &raw.constants {
        let value = match &c.expr {
            None => c.value,
            Some(expr) => {
                // A constant defined by an expression of earlier constants: fold it.
                let label = format!("constant {}", c.name);
                let folded = resolve_ops(&expr.ops, expr.root, syms, b, &label, false, false)
                    .and_then(|e| match b.model().exprs.node(e) {
                        gekko_rs_core::Node::Const(v) => Ok(v),
                        _ => Err(Diagnostic::new(
                            ErrorKind::InvalidModel,
                            "a constant's value must be a number or an expression of earlier constants",
                        )
                        .entity(label.clone())),
                    });
                match folded {
                    Ok(v) => v,
                    Err(d) => {
                        diags.push(d);
                        0.0
                    }
                }
            }
        };
        b.constant(&c.name, value);
        define(syms, diags, &c.name, Sym::Const(value), "constant");
    }
    let no_overrides = Vec::new();
    for p in &raw.parameters {
        let ov = overrides.get(p.name.as_str()).unwrap_or(&no_overrides);
        let p = &with_overrides(
            &cycled(raw, p, imode, n_time, first_solve),
            ov,
            dynamic,
            n_time,
        );
        let value = entity_scalar(p, imode, diags);
        check_entity(p, imode, diags);
        if freed.contains(p.name.as_str()) {
            // m.free(p): the solver computes the parameter at every point (A-20).
            check_bounds(p, diags);
            let id = b.variable(&p.name, value, p.lower, p.upper);
            if let Some(t) = trajectory(p, arrays, n_pts, diags) {
                b.set_variable_values(id, t);
            }
            define(syms, diags, &p.name, Sym::Var(id), "parameter");
        } else if let Some(spec) = dynamic_decision(raw, p, imode) {
            // IMODE 6: an FV or MV with STATUS=1 is chosen by the optimizer.
            check_bounds(p, diags);
            let id = b.parameter(&p.name, value, p.lower, p.upper);
            if let Some(t) = trajectory(p, arrays, n_pts, diags) {
                b.set_parameter_values(id, t);
            }
            b.set_parameter_role(id, ParameterRole::Decision(spec));
            let dmc = dmc_solver_settings(raw);
            if spec.kind == DecisionKind::Piecewise && !dmc.move_blocks.is_empty() {
                b.set_parameter_move_blocks(id, dmc.move_blocks);
            }
            if p.integer {
                b.integer(PinTarget::Parameter(id));
            }
            define(syms, diags, &p.name, Sym::Param(id), "parameter");
        } else if is_decision_fv(p, imode) && cold_start(raw) == 0 {
            // IMODE 3: an FV or MV with STATUS=1 is a single decision value (contracts §13 A-11),
            // moved at most DMAX from its value (contracts A-43; DCOST and COST have
            // no effect in steady state; A-43).
            check_bounds(p, diags);
            let (mut lower, mut upper) = (p.lower, p.upper);
            // "No limit" is |DMAX| ≥ 1e20, as in `dynamic_decision` (review S-20).
            if let Some(d) = opt(p, "DMAX").filter(|d| d.abs() < 1e20) {
                let d = d.abs();
                lower = Some(lower.map_or(value - d, |l| l.max(value - d)));
                upper = Some(upper.map_or(value + d, |u| u.min(value + d)));
            }
            let id = b.variable(&p.name, value, lower, upper);
            if p.integer {
                b.integer(PinTarget::Variable(id));
            }
            define(syms, diags, &p.name, Sym::Var(id), "parameter");
        } else {
            let id = b.parameter(&p.name, value, p.lower, p.upper);
            // MV_TYPE = 1 interpolates an MV's given values as well (A-49).
            b.set_parameter_linear(id, dynamic && mv_type_linear(raw, p));
            let traj = trajectory(p, arrays, n_pts, diags);
            if imode == 5 && p.class == EntityClass::MV && dynamic {
                let vals = match &traj {
                    Some(Values::Trajectory(v)) => v.clone(),
                    _ => vec![value; n_pts],
                };
                let c = fixed_mv_move_cost(raw, p, &vals, imode);
                if c != 0.0 {
                    b.objective_constant(
                        c,
                        origin(format!("{} move cost (fixed)", p.name), Some("DCOST")),
                    );
                }
            }
            if let Some(t) = traj {
                b.set_parameter_values(id, t);
            }
            define(syms, diags, &p.name, Sym::Param(id), "parameter");
        }
    }
    for v in &raw.variables {
        let ov = overrides.get(v.name.as_str()).unwrap_or(&no_overrides);
        let v = &with_overrides(
            &cycled(raw, v, imode, n_time, first_solve),
            ov,
            dynamic,
            n_time,
        );
        let value = entity_scalar(v, imode, diags);
        check_entity(v, imode, diags);
        if aliases.contains_key(&v.name) {
            // Merged into its target by Connection (A-14): no variable of its own.
            continue;
        }
        check_bounds_of(v, "variable", diags);
        let ctrl = dynamic_control(raw, v, imode);
        let (hard_lo, hard_hi) = if ctrl.as_ref().is_some_and(|c| c.tier.is_some()) {
            // Tiered CV (CV.TIER >= 1): LOWER/UPPER become soft prioritized constraints at TIER
            // rather than hard variable bounds that would make upsets infeasible.
            (None, None)
        } else {
            (v.lower, v.upper)
        };
        let id = b.variable(&v.name, value, hard_lo, hard_hi);
        if v.integer {
            b.integer(PinTarget::Variable(id));
        }
        if let Some(t) = trajectory(v, arrays, n_pts, diags) {
            b.set_variable_values(id, t);
        }
        if let (Some(spec), false) = (ctrl, dynamic) {
            // IMODE 3: a CV with STATUS=1 adds its set-point terms at the one point (A-45).
            steady_control(b, &v.name, id, &spec);
        } else if let Some(mut spec) = ctrl {
            // IMODE 6: a CV with STATUS=1 adds set-point objective terms.
            spec.bias = cv_bias(v, first_solve);
            if spec.tr_init == 1 && !first_solve && cold_start(raw) == 0 {
                spec.tr_start = raw.reference_starts.get(&v.name).copied();
            }
            b.set_control(id, spec);
        }
        if let Some(spec) = estimate_spec(raw, v, imode) {
            // IMODE 2 and 5: a CV with FSTATUS=1 is fitted to its values (estimation.md).
            // The CV's values are both its measurements and the prior model values (A-24;
            // hw_HIV_test.py's objective is (WMEAS + WMODEL) Σ (y − ŷ)²).
            match measurements(v, n_pts) {
                Some(prior) => {
                    let (window, prior) =
                        measurement_window(raw, v, prior, imode, first_solve, nodes_of(raw));
                    b.set_estimate(id, spec, window, prior)
                }
                None => diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!(
                            "the measurements of a CV need one value per {}",
                            if dynamic { "time point" } else { "data row" }
                        ),
                    )
                    .entity(format!("variable {}", v.name)),
                ),
            }
        }
        define(syms, diags, &v.name, Sym::Var(id), "variable");
    }
    for (alias, target) in aliases {
        if let Some(t) = syms.get(target).copied() {
            define(syms, diags, alias, t, "variable");
        }
    }
}

/// Fix, free and position connections (A-20).
fn apply_connections(lw: &mut Lowering, raw: &RawModel, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        imode,
        dynamic,
        n_time,
        ..
    } = *s;
    let Objects {
        conns, var_class, ..
    } = ob;
    // ---- fix / free / position connections (A-20) ---------------------------------------------
    let nodes = global(raw, "NODES").unwrap_or(2.0).max(0.0) as usize;
    let raw_entity: HashMap<&str, &RawEntity> = raw
        .variables
        .iter()
        .chain(&raw.parameters)
        .map(|e| (e.name.as_str(), e))
        .collect();
    for (c, conn) in raw.connections.iter().zip(conns) {
        let here = |d: Diagnostic| d.entity("connection").at(c.clone(), None);
        // The entity a connection names and the horizon point of its position.
        let side = |name: &str,
                    pos: Option<Pos>,
                    diags: &mut Vec<Diagnostic>|
         -> Option<(PinTarget, HorizonPoint)> {
            let t = match syms.get(name) {
                Some(Sym::Var(id)) => PinTarget::Variable(*id),
                Some(Sym::Param(id)) => PinTarget::Parameter(*id),
                Some(_) => {
                    diags.push(here(Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("'{name}' is not a parameter or variable"),
                    )));
                    return None;
                }
                None => {
                    diags.push(here(Diagnostic::new(
                        ErrorKind::UnknownName,
                        format!("connection refers to unknown variable '{name}'"),
                    )));
                    return None;
                }
            };
            let at = match pos {
                None => HorizonPoint::All,
                Some(_) if !dynamic => {
                    diags.push(here(unsupported(
                        format!("a position on '{name}' needs a time horizon (a dynamic IMODE)"),
                        "conn.position",
                    )));
                    return None;
                }
                Some(p) => match horizon_point(p, n_time.saturating_sub(1), nodes) {
                    Ok(h) => h,
                    Err(msg) => {
                        diags.push(here(Diagnostic::new(
                            ErrorKind::InvalidModel,
                            format!("'{name}': {msg}"),
                        )));
                        return None;
                    }
                },
            };
            Some((t, at))
        };
        if imode == 2 && matches!(conn, Conn::Pin { .. } | Conn::Tie { .. }) {
            diags.push(here(unsupported(
                "fix, free and position connections are not supported in IMODE 2",
                "conn.imode2",
            )));
            continue;
        }
        match conn {
            Conn::Pin { name, pos, action } => {
                let class = var_class.get(name.as_str()).copied();
                if *action == PinAction::Calculated
                    && pos.is_none()
                    && matches!(class, Some(EntityClass::FV | EntityClass::MV))
                {
                    diags.push(here(
                        unsupported(
                            format!("m.free on the FV/MV '{name}' over the whole horizon is not supported"),
                            "conn.free",
                        )
                        .remedy("set STATUS=1 to let the optimizer choose it"),
                    ));
                    continue;
                }
                let Some((target, at)) = side(name, *pos, diags) else {
                    continue;
                };
                let pin = match action {
                    PinAction::Value(v) => Pin::Fix {
                        target,
                        at,
                        value: Some(*v),
                    },
                    PinAction::Fixed => Pin::Fix {
                        target,
                        at,
                        value: None,
                    },
                    PinAction::Calculated => Pin::Free { target, at },
                };
                if dynamic {
                    b.pin(pin);
                } else {
                    static_pin(b, &pin, raw_entity.get(name.as_str()).copied());
                }
            }
            Conn::Tie { a, b: rhs } => {
                let mut ok = true;
                for (name, pos) in [a, rhs] {
                    let class = var_class.get(name.as_str()).copied();
                    if pos.is_none() && class.is_some() && class != Some(EntityClass::FV) {
                        diags.push(here(unsupported(
                            format!("'{name}' is tied to one point of the horizon without a position of its own; only an FV can be (gekko.py Connection)"),
                            "conn.position",
                        )));
                        ok = false;
                    }
                }
                let sa = side(&a.0, a.1, diags);
                let sb = side(&rhs.0, rhs.1, diags);
                if let (true, Some(sa), Some(sb)) = (ok, sa, sb) {
                    b.pin(Pin::Equal {
                        a: sa,
                        b: sb,
                        origin: origin(format!("connection {c}"), Some(c)),
                    });
                }
            }
            _ => {}
        }
    }
}

/// Periodic objects.
fn pin_periodic(lw: &mut Lowering, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting { n_time, .. } = *s;
    let Objects { periodic, .. } = ob;
    // ---- periodic objects: x(t_N) = x(t_0), the initial value staying as it is (gekko.py
    // `periodic`; periodic_test.py and Energy_Dispatch.ipynb end where they start) -------------
    for (name, xs) in periodic {
        let label = format!("object {name}");
        let target = match xs.as_slice() {
            [v] => match syms.get(v.as_str()) {
                Some(Sym::Var(id)) => Some(PinTarget::Variable(*id)),
                Some(Sym::Param(id)) => Some(PinTarget::Parameter(*id)),
                _ => None,
            },
            _ => None,
        };
        match target {
            Some(t) => b.pin(Pin::Equal {
                a: (t, HorizonPoint::Grid(n_time.saturating_sub(1))),
                b: (t, HorizonPoint::Grid(0)),
                origin: origin(label, Some(&format!("{}(end) = {}(0)", xs[0], xs[0]))),
            }),
            None => diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!(
                        "periodic object '{name}' must be connected to exactly one parameter or variable, found {}",
                        xs.len()
                    ),
                )
                .entity(label),
            ),
        }
    }
}

/// Intermediates.
fn lower_intermediates(lw: &mut Lowering, raw: &RawModel, s: &Setting) {
    let Lowering { b, syms, diags } = lw;
    let Setting { dynamic, .. } = *s;
    // ---- intermediates (in declaration order; may reference earlier ones) -------------------
    for it in &raw.intermediates {
        let label = format!("intermediate {}", it.name);
        match resolve_ops(&it.expr.ops, it.expr.root, syms, b, &label, dynamic, false) {
            Ok(e) => {
                b.intermediate(&it.name, e);
                define(syms, diags, &it.name, Sym::Inter(e), "intermediate");
            }
            Err(d) => diags.push(d),
        }
    }
}

/// Equations.
fn lower_equations(lw: &mut Lowering, raw: &RawModel, s: &Setting) {
    let Lowering { b, syms, diags } = lw;
    let Setting { dynamic, .. } = *s;
    // ---- equations ----------------------------------------------------------------------------
    for (k, eq) in raw.equations.iter().enumerate() {
        let label = format!("equation {}", k + 1);
        let Some(rel) = eq.rel else {
            diags.push(
                Diagnostic::new(
                    ErrorKind::ParseError,
                    "equation has no relational operator (=, <, <=, >, >=)",
                )
                .entity(label),
            );
            continue;
        };
        let lhs = resolve_ops(&eq.ops, eq.lhs, syms, b, &label, dynamic, true);
        let rhs = resolve_ops(&eq.ops, eq.rhs, syms, b, &label, dynamic, true);
        match (lhs, rhs) {
            (Ok(l), Ok(r)) => {
                let tier = eq.tier.filter(|&t| t >= 1);
                if !(eq.weight.is_finite() && eq.weight > 0.0) {
                    diags.push(
                        Diagnostic::new(
                            ErrorKind::InvalidModel,
                            format!(
                                "equation priority weight must be finite and positive, got {}",
                                eq.weight
                            ),
                        )
                        .entity(label.clone()),
                    );
                    continue;
                }
                let o = origin(label.clone(), None);
                // Strict inequalities are treated as non-strict (assumption A-1, ADR-0008).
                let upper = matches!(rel, Rel::Le | Rel::Lt);
                if tier.is_none() && rel != Rel::Eq && ELASTIC_IMODES.contains(&s.imode) {
                    if let Some((prod, up)) = product_row(b.model(), l, r, upper) {
                        let w = b.elastic_product(format!("{label}.elastic"), prod, up, o);
                        if s.arrays {
                            b.set_variable_values(w, Values::Trajectory(vec![0.0; s.n_pts]));
                        }
                        continue;
                    }
                }
                let cid = match rel {
                    Rel::Eq => b.equal(l, r, o),
                    Rel::Le | Rel::Lt => b.less_equal(l, r, o),
                    Rel::Ge | Rel::Gt => b.greater_equal(l, r, o),
                };
                if tier.is_some() {
                    b.set_constraint_priority(cid, tier, eq.weight);
                }
            }
            (l, r) => {
                diags.extend(l.err());
                diags.extend(r.err());
            }
        }
    }
}

/// Modes where a product inequality `a · b ≤ 0` (or `≥ 0`) is solved in elastic form: the
/// dynamic optimization and estimation modes, simultaneous or by shooting
/// (docs/numerical/complementarity.md, "Product inequalities").
const ELASTIC_IMODES: [i64; 4] = [5, 6, 8, 9];

/// The inequality `l ≤ r` (`upper`) or `l ≥ r` as a product row: `Some((a · b, up))` when one
/// side is 0 and the other is a product `a · b` (or its negation) whose factors both depend on
/// something the solver moves (a variable, a derivative or a decision parameter) and on no
/// integer variable or parameter. `up` says whether the product is bounded above by 0. At a
/// point where both factors vanish the gradient of such a row is zero, so it has no bounded
/// multiplier; the elastic form gives it one.
fn product_row(m: &Model, l: ExprId, r: ExprId, upper: bool) -> Option<(ExprId, bool)> {
    use gekko_rs_core::expr::{BinaryOp, Node, UnaryOp};
    let is_zero = |e: ExprId| matches!(m.exprs.node(e), Node::Const(c) if c == 0.0);
    // `side ≤ 0` (up) or `side ≥ 0`.
    let (side, mut up) = if is_zero(r) {
        (l, upper)
    } else if is_zero(l) {
        (r, !upper)
    } else {
        return None;
    };
    let mut prod = side;
    if let Node::Unary(UnaryOp::Neg, inner) = m.exprs.node(side) {
        prod = inner;
        up = !up;
    }
    let Node::Binary(BinaryOp::Mul, a, b) = m.exprs.node(prod) else {
        return None;
    };
    let integer = |t: PinTarget| m.integers.contains(&t);
    let moves = |e: ExprId| {
        let mark = m.exprs.reachable(&[e]);
        let mut moved = false;
        for (i, node) in m.exprs.nodes().iter().enumerate() {
            if !mark[i] {
                continue;
            }
            match *node {
                Node::Var(v) | Node::Deriv(v) => {
                    if integer(PinTarget::Variable(v)) {
                        return false;
                    }
                    moved = true;
                }
                Node::Param(p) => {
                    if integer(PinTarget::Parameter(p)) {
                        return false;
                    }
                    if matches!(m.parameters[p].role, ParameterRole::Decision(_)) {
                        moved = true;
                    }
                }
                _ => {}
            }
        }
        moved
    };
    (moves(a) && moves(b)).then_some((prod, up))
}

/// Sum objects.
fn expand_sums(lw: &mut Lowering, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Objects { sums, ports, .. } = ob;
    // ---- sum objects: y = x[1] + ... + x[n] --------------------------------------------------
    for (name, _) in sums {
        let (xs, ys) = &ports[name.as_str()];
        let label = format!("object {name}");
        let one = |names: &[String], port: String, diags: &mut Vec<Diagnostic>| match names {
            [v] => Some(v.clone()),
            _ => {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!(
                            "port {port} of sum object '{name}' must be connected exactly once, found {}",
                            names.len()
                        ),
                    )
                    .entity(label.clone()),
                );
                None
            }
        };
        let y = one(ys, "y".into(), diags);
        let x: Vec<Option<String>> = xs
            .iter()
            .enumerate()
            .map(|(i, v)| one(v, format!("x[{}]", i + 1), diags))
            .collect();
        let (Some(y), Some(x)) = (y, x.into_iter().collect::<Option<Vec<String>>>()) else {
            continue;
        };
        let expr_of = |b: &mut ModelBuilder, n: &str| match syms.get(n) {
            Some(Sym::Var(id)) => Some(b.var(*id)),
            Some(Sym::Param(id)) => Some(b.param(*id)),
            Some(Sym::Const(v)) => Some(b.num(*v)),
            _ => None,
        };
        let mut total = b.num(0.0);
        let mut ok = true;
        for n in &x {
            match expr_of(b, n) {
                Some(e) => total = b.add(total, e),
                None => ok = false,
            }
        }
        match (ok, expr_of(b, &y)) {
            (true, Some(ye)) => {
                let src = format!("{y} = sum({})", x.join(", "));
                b.equal(ye, total, origin(label, Some(&src)));
            }
            _ => diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("sum object '{name}' is connected to something that is not a variable or parameter"),
                )
                .entity(label),
            ),
        }
    }
}

/// State-space objects.
fn expand_state_space(lw: &mut Lowering, raw: &RawModel, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Objects { lti, .. } = ob;
    // ---- state-space objects (m.state_space): E x' = A x + B u, y = C x + D u (ADR-0009) -----
    for (name, binds) in lti {
        let label = format!("object {name}");
        let err = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg).entity(label.clone());
        let ss = match StateSpace::read(name, &raw.object_files) {
            Ok(ss) => ss,
            Err(d) => {
                diags.push(d.entity(label.clone()));
                continue;
            }
        };
        if ss.discrete {
            diags.push(
                unsupported(
                    "discrete state-space objects (m.state_space(..., discrete=True)) are not supported yet",
                    "obj.state_space",
                )
                .entity(label.clone()),
            );
            continue;
        }
        // One connected entity per port.
        let mut port: HashMap<(char, usize), &str> = HashMap::new();
        let mut ok = true;
        for (kind, i, var) in binds {
            let size = match kind {
                'x' => ss.n,
                'u' => ss.m,
                _ => ss.p,
            };
            if *i == 0 || *i > size || port.insert((*kind, *i), var.as_str()).is_some() {
                diags.push(err(format!(
                    "port {kind}[{i}] is out of range 1..={size} or connected twice"
                )));
                ok = false;
            }
        }
        let expr_of = |b: &mut ModelBuilder, kind: char, i: usize| -> Option<ExprId> {
            match port.get(&(kind, i)).and_then(|v| syms.get(*v)) {
                Some(Sym::Var(id)) => Some(b.var(*id)),
                Some(Sym::Param(id)) if kind == 'u' => Some(b.param(*id)),
                Some(Sym::Const(v)) if kind == 'u' => Some(b.num(*v)),
                _ => None,
            }
        };
        let mut xs = Vec::new();
        let mut dxs = Vec::new();
        for i in 1..=ss.n {
            match port.get(&('x', i)).and_then(|v| syms.get(*v)) {
                Some(Sym::Var(id)) => {
                    xs.push(b.var(*id));
                    dxs.push(b.deriv(*id));
                }
                _ => ok = false,
            }
        }
        let us: Vec<Option<ExprId>> = (1..=ss.m).map(|i| expr_of(b, 'u', i)).collect();
        let ys: Vec<Option<ExprId>> = (1..=ss.p).map(|i| expr_of(b, 'y', i)).collect();
        let (Some(us), Some(ys), true) = (
            us.into_iter().collect::<Option<Vec<_>>>(),
            ys.into_iter().collect::<Option<Vec<_>>>(),
            ok,
        ) else {
            diags.push(err(format!(
                "state-space object '{name}' needs every x[i] connected to a variable, every u[i] to a parameter or variable and every y[i] to a variable"
            )));
            continue;
        };
        let lin = |b: &mut ModelBuilder, row: &[(usize, f64)], v: &[ExprId]| {
            let mut acc = b.num(0.0);
            for &(j, c) in row {
                let cj = b.num(c);
                let t = b.mul(cj, v[j]);
                acc = b.add(acc, t);
            }
            acc
        };
        for i in 0..ss.n {
            let lhs = match &ss.e {
                Some(e) => lin(b, &e[i], &dxs),
                None => dxs[i],
            };
            let ax = lin(b, &ss.a[i], &xs);
            let bu = lin(b, &ss.b[i], &us);
            let rhs = b.add(ax, bu);
            b.equal(
                lhs,
                rhs,
                origin(format!("{label} state {}", i + 1), Some("E x' = A x + B u")),
            );
        }
        for (l, &yl) in ys.iter().enumerate() {
            let cx = lin(b, &ss.c[l], &xs);
            let du = lin(b, &ss.d[l], &us);
            let rhs = b.add(cx, du);
            b.equal(
                yl,
                rhs,
                origin(format!("{label} output {}", l + 1), Some("y = C x + D u")),
            );
        }
    }
}

/// Sign objects.
fn expand_signs(lw: &mut Lowering, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        dynamic, n_time, ..
    } = *s;
    let Objects { signs, .. } = ob;
    // ---- sign objects (m.sign2): x = s_b − s_a, s_a, s_b ≥ 0, −1 ≤ y ≤ 1 and the complementarity
    // objective s_a (1 + y) + s_b (1 − y) (MPEC sign model, A-21) ---------------------
    for (name, (xs, ys)) in signs {
        let label = format!("object {name}");
        let one = |v: &[String]| match v {
            [n] => syms.get(n.as_str()).copied(),
            _ => None,
        };
        let (x, y) = match (one(xs), one(ys)) {
            (Some(x), Some(Sym::Var(y))) => (x, y),
            _ => {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("sign object '{name}' needs exactly one x (parameter or variable) and one y (variable)"),
                    )
                    .entity(label),
                );
                continue;
            }
        };
        let xe = match x {
            Sym::Var(id) => b.var(id),
            Sym::Param(id) => b.param(id),
            Sym::Const(v) => b.num(v),
            Sym::Inter(e) => e,
        };
        let yv = &b.model().variables[y];
        let (lo, hi) = (yv.lower.max(-1.0), yv.upper.min(1.0));
        b.set_variable_bounds(y, Some(lo), Some(hi));
        let sa = b.variable(format!("{name}.s_a"), 0.0, Some(0.0), None);
        let sb = b.variable(format!("{name}.s_b"), 0.0, Some(0.0), None);
        if dynamic {
            b.set_variable_values(sa, Values::Trajectory(vec![0.0; n_time]));
            b.set_variable_values(sb, Values::Trajectory(vec![0.0; n_time]));
        }
        let (ea, eb, ye) = (b.var(sa), b.var(sb), b.var(y));
        let diff = b.sub(eb, ea);
        b.equal(
            xe,
            diff,
            origin(label.clone(), Some(&format!("{} = s_b - s_a", xs[0]))),
        );
        let one_e = b.num(1.0);
        let up = b.add(one_e, ye);
        let dn = b.sub(one_e, ye);
        let ta = b.mul(ea, up);
        let tb = b.mul(eb, dn);
        let obj = b.add(ta, tb);
        b.objective(
            obj,
            Sense::Minimize,
            origin(label, Some("s_a*(1+y) + s_b*(1-y)")),
        );
    }
}

/// Spline objects.
fn expand_splines(lw: &mut Lowering, raw: &RawModel, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        dynamic, n_time, ..
    } = *s;
    let Objects { splines, .. } = ob;
    // ---- spline objects: y = S(x) (cspline A-29, pwl A-32), z = S(x, y) (bspline A-30; ADR-0015) -
    for (name, (kind, binds)) in splines {
        let label = format!("object {name}");
        let table = match kind.read(name, &raw.object_files) {
            Ok(t) => t,
            Err(d) => {
                diags.push(d.entity(label));
                continue;
            }
        };
        let ports = kind.ports();
        let one = |a: &str| match binds.get(a).map(Vec::as_slice) {
            Some([n]) => syms.get(n.as_str()).copied().map(|s| (n.clone(), s)),
            _ => None,
        };
        let inputs: Vec<Option<(String, Sym)>> =
            ports[..ports.len() - 1].iter().map(|a| one(a)).collect();
        let output = one(ports[ports.len() - 1]);
        let (Some(inputs), Some((out_name, Sym::Var(out)))) =
            (inputs.into_iter().collect::<Option<Vec<_>>>(), output)
        else {
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!(
                        "{} object '{name}' needs exactly one parameter or variable on each of {} and one variable on {}",
                        kind.gekko(),
                        ports[..ports.len() - 1].join(", "),
                        ports[ports.len() - 1]
                    ),
                )
                .entity(label),
            );
            continue;
        };
        let args: Vec<ExprId> = inputs
            .iter()
            .map(|(_, s)| match *s {
                Sym::Var(id) => b.var(id),
                Sym::Param(id) => b.param(id),
                Sym::Const(v) => b.num(v),
                Sym::Inter(e) => e,
            })
            .collect();
        // A pwl whose input the solver can move uses the segment form, exact at break points
        // (A-32); with a fixed input the interpolant is evaluated directly.
        if let (Table::PiecewiseLinear { x: xd, y: yd }, [(_, sx)]) = (&table, inputs.as_slice()) {
            let free = match *sx {
                Sym::Const(_) => false,
                Sym::Param(id) => b.model().parameters[id].role != ParameterRole::Fixed,
                Sym::Var(_) | Sym::Inter(_) => true,
            };
            if free {
                let x0 = match *sx {
                    Sym::Var(id) => first_value(&b.model().variables[id].initial),
                    Sym::Param(id) => first_value(&b.model().parameters[id].values),
                    _ => xd[0],
                };
                pwl_segments(
                    b,
                    name,
                    &label,
                    (xd, yd),
                    (args[0], &inputs[0].0, x0),
                    (out, &out_name),
                    dynamic.then_some(n_time),
                );
                continue;
            }
        }
        let t = b.add_table(table);
        let f = match args.as_slice() {
            [x] => b.table1(t, *x),
            [x, y] => b.table2(t, *x, *y),
            _ => unreachable!("spline ports have one or two inputs"),
        };
        let ye = b.var(out);
        let arg_names: Vec<&str> = inputs.iter().map(|(n, _)| n.as_str()).collect();
        b.equal(
            ye,
            f,
            origin(
                label,
                Some(&format!("{out_name} = {name}({})", arg_names.join(", "))),
            ),
        );
    }
}

/// First value of an entity (its initial guess).
fn first_value(v: &Values) -> f64 {
    match v {
        Values::Scalar(a) => *a,
        Values::Trajectory(t) => t.first().copied().unwrap_or(0.0),
    }
}

/// The segment form of `y = L(x)` for the pwl object `name` with data `(xd, yd)`, `n ≥ 2`
/// points, `K = n − 1` segments of length `L_k` and slope `m_k` (contracts A-32,
/// docs/numerical/complementarity.md):
///
/// ```text
/// x = x_0 + Σ L_k u_k,   y = y_0 + Σ m_k L_k u_k,
/// u_0 ≤ 1,  0 ≤ u_k ≤ 1 (0 < k < K−1),  u_{K−1} ≥ 0,
/// (1 − u_k) · u_{k+1} = 0  (k = 0 … K−2)
/// ```
///
/// The complementarity conditions fill the segments in order, so (x, y) is a point of the
/// interpolant; `u_0 < 0` and `u_{K−1} > 1` continue the first and last segments outside the
/// data, and a break point is a bound of `u`, not a kink. With one segment (two points) the
/// function is linear and needs no condition. `n_time`: give the new variables trajectories
/// (dynamic modes).
fn pwl_segments(
    b: &mut ModelBuilder,
    name: &str,
    label: &str,
    (xd, yd): (&[f64], &[f64]),
    (xe, x_name, x0): (ExprId, &str, f64),
    (out, out_name): (VariableId, &str),
    n_time: Option<usize>,
) {
    let k_seg = xd.len() - 1;
    let len: Vec<f64> = (0..k_seg).map(|k| xd[k + 1] - xd[k]).collect();
    let slope: Vec<f64> = (0..k_seg).map(|k| (yd[k + 1] - yd[k]) / len[k]).collect();
    let mut u = Vec::with_capacity(k_seg);
    let mut u0 = Vec::with_capacity(k_seg);
    for k in 0..k_seg {
        let lo = if k == 0 { None } else { Some(0.0) };
        let hi = if k + 1 == k_seg { None } else { Some(1.0) };
        // Start from the ordered decomposition of the input's initial value.
        let v = ((x0 - xd[k]) / len[k])
            .max(lo.unwrap_or(f64::NEG_INFINITY))
            .min(hi.unwrap_or(f64::INFINITY));
        let id = b.variable(format!("{name}.u{}", k + 1), v, lo, hi);
        if let Some(nt) = n_time {
            b.set_variable_values(id, Values::Trajectory(vec![v; nt]));
        }
        u.push(id);
        u0.push(v);
    }
    let ue: Vec<ExprId> = u.iter().map(|&v| b.var(v)).collect();
    let mut xs = b.num(xd[0]);
    let mut ys = b.num(yd[0]);
    for k in 0..k_seg {
        let cx = b.num(len[k]);
        let tx = b.mul(cx, ue[k]);
        xs = b.add(xs, tx);
        let cy = b.num(slope[k] * len[k]);
        let ty = b.mul(cy, ue[k]);
        ys = b.add(ys, ty);
    }
    b.equal(
        xe,
        xs,
        origin(label, Some(&format!("{x_name} = {name} segments"))),
    );
    let ye = b.var(out);
    b.equal(
        ye,
        ys,
        origin(label, Some(&format!("{out_name} = {name}({x_name})"))),
    );
    // Segments fill in order.
    let one = b.num(1.0);
    for k in 0..k_seg - 1 {
        let rest = b.sub(one, ue[k]);
        let w0 = (1.0 - u0[k]) * u0[k + 1];
        let w = b.complementarity(
            format!("{name}.w{}", k + 1),
            rest,
            ue[k + 1],
            w0,
            origin(label, Some("segments filled in order")),
        );
        if let Some(nt) = n_time {
            b.set_variable_values(w, Values::Trajectory(vec![w0; nt]));
        }
    }
}

/// Objectives.
fn lower_objectives(lw: &mut Lowering, raw: &RawModel, s: &Setting) {
    let Lowering { b, syms, diags } = lw;
    let Setting { dynamic, .. } = *s;
    // ---- objectives -----------------------------------------------------------------------------
    for (k, obj) in raw.objectives.iter().enumerate() {
        let label = format!("objective {}", k + 1);
        match resolve_ops(&obj.ops, obj.root, syms, b, &label, dynamic, false) {
            Ok(e) => {
                let sense = match obj.sense {
                    ObjSense::Minimize => Sense::Minimize,
                    ObjSense::Maximize => Sense::Maximize,
                };
                b.objective(e, sense, origin(label, None));
            }
            Err(d) => diags.push(d),
        }
    }
}

/// The data of a GEKKO `arx` object (gekko.py 1.3.3 `arx`): `<name>.txt` holds nu, ny, nb, na
/// (one per line, `!` comments); `<name>.alpha.txt` na rows of ny numbers; `<name>.beta.txt`
/// for each output nb rows of nu numbers; `<name>.gamma.txt` ny numbers (comma separated).
struct Arx {
    nu: usize,
    ny: usize,
    /// alpha[i][l]: output l, lag i + 1.
    alpha: Vec<Vec<f64>>,
    /// beta[l][j][q]: output l, input q, lag j + 1.
    beta: Vec<Vec<Vec<f64>>>,
    gamma: Vec<f64>,
}

impl Arx {
    fn read(name: &str, files: &BTreeMap<String, String>) -> Result<Self, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |suffix: &str| {
            files.get(&format!("{name}{suffix}")).ok_or_else(|| {
                bad(format!(
                    "the data of arx object '{name}' were not captured ({name}{suffix} is missing)"
                ))
            })
        };
        let rows = |suffix: &str| -> Result<Vec<Vec<f64>>, Diagnostic> {
            file(suffix)?
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| {
                    l.split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|t| !t.is_empty())
                        .map(|t| {
                            t.parse::<f64>()
                                .ok()
                                .filter(|v| v.is_finite())
                                .ok_or_else(|| {
                                    bad(format!("{name}{suffix}: '{t}' is not a finite number"))
                                })
                        })
                        .collect()
                })
                .collect()
        };
        let sizes: Vec<usize> = file(".txt")?
            .lines()
            .filter_map(|l| l.split('!').next())
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| t.parse::<usize>())
            .collect::<Result<_, _>>()
            .map_err(|_| bad(format!("{name}.txt: expected the numbers nu, ny, nb, na")))?;
        let [nu, ny, nb, na] = sizes[..] else {
            return Err(bad(format!(
                "{name}.txt: expected 4 sizes (nu, ny, nb, na), got {}",
                sizes.len()
            )));
        };
        if nu == 0 || ny == 0 {
            return Err(bad(format!(
                "{name}.txt: an arx model needs at least one input and one output"
            )));
        }
        let alpha = rows(".alpha.txt")?;
        if alpha.len() != na || alpha.iter().any(|r| r.len() != ny) {
            return Err(bad(format!(
                "{name}.alpha.txt: expected {na} rows of {ny} numbers"
            )));
        }
        let flat = rows(".beta.txt")?;
        if flat.len() != ny * nb || flat.iter().any(|r| r.len() != nu) {
            return Err(bad(format!(
                "{name}.beta.txt: expected {} rows of {nu} numbers",
                ny * nb
            )));
        }
        let beta: Vec<Vec<Vec<f64>>> = flat.chunks(nb.max(1)).map(|c| c.to_vec()).collect();
        let beta = if nb == 0 { vec![Vec::new(); ny] } else { beta };
        let gamma: Vec<f64> = rows(".gamma.txt")?.into_iter().flatten().collect();
        let gamma = match gamma.len() {
            0 => vec![0.0; ny],
            n if n == ny => gamma,
            n => {
                return Err(bad(format!(
                    "{name}.gamma.txt: expected {ny} numbers, got {n}"
                )))
            }
        };
        Ok(Arx {
            nu,
            ny,
            alpha,
            beta,
            gamma,
        })
    }
}

/// Starting points of a model without integer variables (`nlp_starts N` in
/// `m.solver_options`, Rust only, contracts A-51); 1 (one start, the default) when absent or
/// invalid. Errors in the value are reported by [`minlp_settings`].
pub fn nlp_starts(raw: &RawModel) -> usize {
    raw.solver_options
        .iter()
        .rev()
        .filter_map(
            |opt| match opt.split_whitespace().collect::<Vec<_>>().as_slice() {
                ["nlp_starts", v] => v.parse::<f64>().ok(),
                _ => None,
            },
        )
        .find(|x| *x >= 1.0 && x.fract() == 0.0)
        .map_or(1, |x| x as usize)
}

/// Lagrangian Hessian approximation from `m.solver_options` (`hessian_approximation
/// exact|limited-memory|bfgs` and `limited_memory_max_history N`). Defaults to
/// [`HessianApproximation::Exact`]; invalid entries are reported by [`minlp_settings`].
pub fn hessian_approximation(raw: &RawModel) -> HessianApproximation {
    let mut mode: Option<&str> = None;
    let mut history = DEFAULT_LBFGS_HISTORY;
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        match words.as_slice() {
            ["hessian_approximation", v @ ("exact" | "limited-memory" | "bfgs")] => {
                mode = Some(*v);
            }
            ["limited_memory_max_history", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x >= 1.0 && x.fract() == 0.0 {
                        history = x as usize;
                    }
                }
            }
            _ => {}
        }
    }
    match mode {
        Some("limited-memory") => HessianApproximation::LimitedMemory { history },
        Some("bfgs") => HessianApproximation::Bfgs,
        _ => HessianApproximation::Exact,
    }
}

/// DMC, domain-protection, tape-reduction, explicit-elimination, and tiered-priority settings
/// parsed from `m.options.REDUCE` and `m.solver_options`.
#[derive(Clone, Debug, PartialEq)]
pub struct DmcSolverSettings {
    /// Automatic numerical domain protection (`domain_guard on|off`; default `true`).
    pub domain_guard: bool,
    /// Domain protection options (`sqrt_reformulation guard|smooth`).
    pub domain_guard_options: DomainGuardOptions,
    /// Mathematical tape reduction options (`model_reduce on|off`; default enabled).
    pub model_reduce: gekko_rs_core::ReductionOptions,
    /// Explicit algebraic-equation-to-intermediate elimination (`m.options.REDUCE` /
    /// `intermediate_elimination off|on|<passes>`, `intermediate_max_vars <n>`; default off).
    pub elimination_options: gekko_rs_core::EliminationOptions,
    /// Tiered constraint / equation give-up options (`tier_strategy`, `equation_give_up`).
    pub tier_options: TierOptions,
    /// Optional DMC control horizon `M` (`control_horizon M`) applied to piecewise MVs.
    pub control_horizon: Option<usize>,
    /// Optional non-uniform DMC move-blocking schedule (`move_blocking 1,1,2,4`).
    pub move_blocks: Vec<usize>,
    /// Optional warm-start initial barrier parameter (`warm_start_mu <val>`).
    pub warm_start_mu: Option<f64>,
}

impl Default for DmcSolverSettings {
    fn default() -> Self {
        Self {
            domain_guard: true,
            domain_guard_options: DomainGuardOptions::default(),
            model_reduce: gekko_rs_core::ReductionOptions::default(),
            elimination_options: gekko_rs_core::EliminationOptions::default(),
            tier_options: TierOptions::default(),
            control_horizon: None,
            move_blocks: Vec::new(),
            warm_start_mu: None,
        }
    }
}

fn parse_move_blocks(spec: &str) -> Option<Vec<usize>> {
    let mut blocks = Vec::new();
    for part in spec.split(',') {
        let n = part.trim().parse::<usize>().ok()?;
        if n == 0 {
            return None;
        }
        blocks.push(n);
    }
    (!blocks.is_empty()).then_some(blocks)
}

/// Parse DMC / domain-protection / tape-reduction / explicit-elimination / tiered-priority
/// entries from `m.options.REDUCE` and `m.solver_options`.
pub fn dmc_solver_settings(raw: &RawModel) -> DmcSolverSettings {
    let mut s = DmcSolverSettings::default();
    if let Some(r) = raw
        .global_options
        .get("REDUCE")
        .and_then(OptionValue::as_f64)
    {
        if r >= 1.0 && r.is_finite() {
            s.elimination_options.passes = (r.floor() as usize).min(20);
        }
    }
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        match words.as_slice() {
            ["domain_guard", "on" | "1" | "true"] => s.domain_guard = true,
            ["domain_guard", "off" | "0" | "false"] => s.domain_guard = false,
            ["model_reduce", "on" | "1" | "true"] => {
                s.model_reduce = gekko_rs_core::ReductionOptions::default();
            }
            ["model_reduce", "off" | "0" | "false"] => {
                s.model_reduce = gekko_rs_core::ReductionOptions::disabled();
            }
            ["intermediate_elimination", "off" | "0" | "false"] => {
                s.elimination_options.passes = 0;
            }
            ["intermediate_elimination", "on" | "true"] => {
                s.elimination_options.passes = gekko_rs_core::eliminate::DEFAULT_ELIMINATION_PASSES;
            }
            ["intermediate_elimination", v] => {
                if let Ok(n) = v.parse::<usize>() {
                    if n >= 1 {
                        s.elimination_options.passes = n.min(20);
                    }
                }
            }
            ["intermediate_max_vars", v] => {
                if let Ok(n) = v.parse::<usize>() {
                    if n >= 1 {
                        s.elimination_options.max_rhs_vars = n;
                    }
                }
            }
            ["sqrt_reformulation", "guard"] => {
                s.domain_guard_options.sqrt_reformulation = SqrtReformulation::BoundGuard;
            }
            ["sqrt_reformulation", "smooth"] => {
                s.domain_guard_options.sqrt_reformulation = SqrtReformulation::SmoothAux;
            }
            ["tier_strategy", "auto"] => s.tier_options.strategy = TierStrategy::Auto,
            ["tier_strategy", "iterative-release"] => {
                s.tier_options.strategy = TierStrategy::IterativeRelease;
            }
            ["tier_strategy", "lexicographic"] => {
                s.tier_options.strategy = TierStrategy::Lexicographic;
            }
            ["tier_strategy", "exact-penalty"] => {
                s.tier_options.strategy = TierStrategy::ExactPenalty;
            }
            ["equation_give_up", "off" | "0" | "false"] => {
                s.tier_options.auto_release = EquationGiveUpPolicy::Off;
            }
            ["equation_give_up", "inequalities"] => {
                s.tier_options.auto_release = EquationGiveUpPolicy::Inequalities;
            }
            ["equation_give_up", "equations" | "on" | "1" | "true"] => {
                s.tier_options.auto_release = EquationGiveUpPolicy::UserEquations;
            }
            ["equation_give_up", "all"] => {
                s.tier_options.auto_release = EquationGiveUpPolicy::AllExceptImmutable;
            }
            ["control_horizon", v] => {
                if let Ok(m) = v.parse::<usize>() {
                    if m >= 1 {
                        s.control_horizon = Some(m);
                    }
                }
            }
            ["move_blocking", v] => {
                if let Some(blocks) = parse_move_blocks(v) {
                    s.move_blocks = blocks;
                }
            }
            ["warm_start_mu", v] => {
                if let Ok(mu) = v.parse::<f64>() {
                    if mu > 0.0 && mu.is_finite() {
                        s.warm_start_mu = Some(mu);
                    }
                }
            }
            _ => {}
        }
    }
    s
}

/// Higher-order step settings from `m.solver_options`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HigherOrderSettings {
    pub step_method: StepMethod,
    pub third_order: ThirdOrderSource,
    pub gate: HigherOrderGate,
}

/// Higher-order (Chebyshev / Halley / Halley–Shamanskii) step settings from `m.solver_options`:
/// `step_method newton|chebyshev|halley|halley-shamanskii|full-halley`,
/// `third_order exact|hosu|schnabel-frank|fd`, `third_order_history N`,
/// `higher_order_gate always|residual|ratio|adaptive`,
/// `higher_order_tol X`, `higher_order_ratio X`, `higher_order_warmup N`.
pub fn higher_order_settings(raw: &RawModel) -> HigherOrderSettings {
    let mut step_method = StepMethod::default();
    let mut third_mode: Option<&str> = None;
    let mut history = DEFAULT_THIRD_ORDER_HISTORY;
    let mut gate_mode: Option<&str> = None;
    let mut tol = 1.0_f64;
    let mut ratio = 0.5_f64;
    let mut warmup = 1_usize;
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        match words.as_slice() {
            ["step_method", "newton"] => step_method = StepMethod::Newton,
            ["step_method", "chebyshev"] => step_method = StepMethod::Chebyshev,
            ["step_method", "halley"] => step_method = StepMethod::Halley,
            ["step_method", "halley-shamanskii"] => step_method = StepMethod::HalleyShamanskii,
            ["step_method", "full-halley"] => step_method = StepMethod::FullHalley,
            ["third_order", v @ ("exact" | "hosu" | "schnabel-frank" | "fd")] => {
                third_mode = Some(*v);
            }
            ["third_order_history", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x >= 1.0 && x.fract() == 0.0 {
                        history = x as usize;
                    }
                }
            }
            ["higher_order_gate", v @ ("always" | "residual" | "ratio" | "adaptive")] => {
                gate_mode = Some(*v);
            }
            ["higher_order_tol", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x > 0.0 && x.is_finite() {
                        tol = x;
                    }
                }
            }
            ["higher_order_ratio", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x > 0.0 && x.is_finite() {
                        ratio = x;
                    }
                }
            }
            ["higher_order_warmup", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x >= 0.0 && x.fract() == 0.0 {
                        warmup = x as usize;
                    }
                }
            }
            _ => {}
        }
    }
    let third_order = match third_mode {
        Some("exact") | None => ThirdOrderSource::Exact,
        Some("hosu") => ThirdOrderSource::Hosu { history },
        Some("schnabel-frank") => ThirdOrderSource::SchnabelFrank { history },
        Some("fd") => ThirdOrderSource::FiniteDifference,
        _ => ThirdOrderSource::Exact,
    };
    let gate = match gate_mode {
        Some("always") => HigherOrderGate::Always,
        Some("residual") => HigherOrderGate::ResidualThreshold(tol),
        Some("ratio") => HigherOrderGate::CurvatureRatio {
            max_ratio: ratio,
            warmup,
        },
        _ => HigherOrderGate::Adaptive,
    };
    HigherOrderSettings {
        step_method,
        third_order,
        gate,
    }
}

/// Algorithm selection and active-set settings from `m.solver_options`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ActiveSetSettings {
    /// Selected NLP algorithm (`algorithm filter|interim|active-set|semi-active`; default `Filter`).
    pub algorithm: Algorithm,
    /// Active-set solver configuration (`active_set_*`).
    pub options: ActiveSetOptions,
    /// Hybrid semi-active-set solver configuration (`semi_active_*`).
    pub semi_active: gekko_rs_solvers::SemiActiveOptions,
}

/// Parse `algorithm`, `active_set_*`, and `semi_active_*` entries from `m.solver_options`.
pub fn active_set_settings(raw: &RawModel) -> ActiveSetSettings {
    let mut s = ActiveSetSettings::default();
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        match words.as_slice() {
            ["algorithm", "filter"] => s.algorithm = Algorithm::Filter,
            ["algorithm", "interim"] => s.algorithm = Algorithm::Interim,
            ["algorithm", "active-set"] => s.algorithm = Algorithm::ActiveSet,
            ["algorithm", "semi-active"] => s.algorithm = Algorithm::SemiActive,
            ["active_set_strategy", "hybrid"] => s.options.strategy = ActiveSetStrategy::Hybrid,
            ["active_set_strategy", "classic"] => s.options.strategy = ActiveSetStrategy::Classic,
            ["active_set_strategy", "pdas"] => s.options.strategy = ActiveSetStrategy::Pdas,
            ["active_set_max_minor", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x >= 1.0 && x.fract() == 0.0 {
                        s.options.max_minor_iter = x as usize;
                    }
                }
            }
            ["active_set_tol", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x > 0.0 && x.is_finite() {
                        s.options.active_tol = x;
                    }
                }
            }
            ["active_set_drop_tol", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x >= 0.0 && x.is_finite() {
                        s.options.drop_tol = x;
                    }
                }
            }
            ["active_set_soc", "on" | "1" | "true"] => s.options.soc = true,
            ["active_set_soc", "off" | "0" | "false"] => s.options.soc = false,
            ["semi_active_active_tol", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x > 0.0 && x.is_finite() {
                        s.semi_active.active_tol = x;
                    }
                }
            }
            ["semi_active_inactive_tol", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x > 0.0 && x.is_finite() {
                        s.semi_active.inactive_tol = x;
                    }
                }
            }
            ["semi_active_enter_tol", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x > 0.0 && x.is_finite() {
                        s.semi_active.enter_tol = x;
                    }
                }
            }
            ["semi_active_max_switches", v] => {
                if let Ok(x) = v.parse::<f64>() {
                    if x >= 1.0 && x.fract() == 0.0 {
                        s.semi_active.max_switches = x as usize;
                    }
                }
            }
            ["semi_active_init_inactive", "on" | "1" | "true"] => {
                s.semi_active.init_inactive = true;
            }
            ["semi_active_init_inactive", "off" | "0" | "false"] => {
                s.semi_active.init_inactive = false;
            }
            _ => {}
        }
    }
    s
}

/// The branch-and-bound and NLP solver settings from `m.solver_options` (contracts A-39,
/// ADR-0017, A-51), with the defaults of [`MinlpOptions`]. Any other string is reported in
/// `diags`: unrecognized IPOPT/APOPT options are not forwarded.
pub fn minlp_settings(raw: &RawModel, diags: &mut Vec<Diagnostic>) -> MinlpOptions {
    let mut o = MinlpOptions::default();
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        let bad = |what: &str| {
            unsupported(
                format!("m.solver_options entry {opt:?}: {what}"),
                "model.solver_options",
            )
            .entity("m.solver_options")
            .remedy("the Rust solver reads only algorithm, active_set_strategy, active_set_max_minor, active_set_tol, active_set_drop_tol, active_set_soc, semi_active_active_tol, semi_active_inactive_tol, semi_active_enter_tol, semi_active_max_switches, semi_active_init_inactive, minlp_maximum_iterations, minlp_max_iter_with_int_sol, minlp_as_nlp, minlp_branch_method, minlp_integer_tol, minlp_gap_tol, minlp_print_level, nlp_maximum_iterations, hessian_approximation, limited_memory_max_history, step_method, third_order, third_order_history, higher_order_gate, higher_order_tol, higher_order_ratio, higher_order_warmup, domain_guard, sqrt_reformulation, model_reduce, intermediate_elimination, intermediate_max_vars, tier_strategy, equation_give_up, control_horizon, move_blocking, warm_start_mu and the Rust-only minlp_root_starts, minlp_node_starts and nlp_starts")
        };
        let count = |v: &str| {
            v.parse::<f64>()
                .ok()
                .filter(|x| *x >= 1.0 && x.fract() == 0.0)
        };
        let nonneg_count = |v: &str| {
            v.parse::<f64>()
                .ok()
                .filter(|x| *x >= 0.0 && x.fract() == 0.0)
        };
        let positive = |v: &str| v.parse::<f64>().ok().filter(|x| *x > 0.0 && x.is_finite());
        let nonneg = |v: &str| v.parse::<f64>().ok().filter(|x| *x >= 0.0 && x.is_finite());
        match words.as_slice() {
            ["algorithm", "filter" | "interim" | "active-set" | "semi-active"] => {}
            ["algorithm", _] => {
                diags.push(bad("expected 'filter', 'interim', 'active-set' or 'semi-active'"))
            }
            ["active_set_strategy", "hybrid" | "classic" | "pdas"] => {}
            ["active_set_strategy", _] => {
                diags.push(bad("expected 'hybrid', 'classic' or 'pdas'"))
            }
            ["active_set_max_minor", v] => match count(v) {
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["active_set_tol", v] => match positive(v) {
                Some(_) => {}
                None => diags.push(bad("expected a positive number")),
            },
            ["active_set_drop_tol", v] => match nonneg(v) {
                Some(_) => {}
                None => diags.push(bad("expected a non-negative number")),
            },
            ["active_set_soc", "on" | "off" | "1" | "0" | "true" | "false"] => {}
            ["active_set_soc", _] => diags.push(bad("expected 'on' or 'off'")),
            ["semi_active_active_tol", v]
            | ["semi_active_inactive_tol", v]
            | ["semi_active_enter_tol", v] => match positive(v) {
                Some(_) => {}
                None => diags.push(bad("expected a positive number")),
            },
            ["semi_active_max_switches", v] => match count(v) {
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["semi_active_init_inactive", "on" | "off" | "1" | "0" | "true" | "false"] => {}
            ["semi_active_init_inactive", _] => diags.push(bad("expected 'on' or 'off'")),
            ["minlp_maximum_iterations", v] => match count(v) {
                Some(x) => o.max_nodes = x as usize,
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["minlp_max_iter_with_int_sol", v] => match count(v) {
                Some(x) => o.max_nodes_with_incumbent = x as usize,
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["nlp_maximum_iterations", v] => match count(v) {
                Some(x) => o.nlp_max_iter = Some(x as usize),
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            // Rust only (A-50): starting points of the root relaxation; 1 turns the extra
            // starts off.
            ["minlp_root_starts", v] => match count(v) {
                Some(x) => o.root_starts = x as usize,
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["minlp_node_starts", v] => match count(v) {
                Some(x) => o.node_starts = x as usize,
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            // Rust only (A-51): multi-start of a model without integer variables; read by
            // `nlp_starts`.
            ["nlp_starts", v] => match count(v) {
                Some(x) if x > 1.0 && raw.variables.iter().chain(&raw.parameters).any(|e| e.integer) => diags.push(bad(
                    "a model with integer variables is searched by branch and bound; use minlp_root_starts and minlp_node_starts",
                )),
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            // Lagrangian Hessian approximation (read by `hessian_approximation`).
            ["hessian_approximation", "exact" | "limited-memory" | "bfgs"] => {}
            ["hessian_approximation", _] => {
                diags.push(bad("expected 'exact', 'limited-memory' or 'bfgs'"))
            }
            ["limited_memory_max_history", v] => match count(v) {
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            // DMC / numerical domain protection / tape reduction / explicit elimination / tiered priorities (read by `dmc_solver_settings`).
            ["domain_guard", "on" | "off" | "1" | "0" | "true" | "false"] => {}
            ["domain_guard", _] => diags.push(bad("expected 'on' or 'off'")),
            ["model_reduce", "on" | "off" | "1" | "0" | "true" | "false"] => {}
            ["model_reduce", _] => diags.push(bad("expected 'on' or 'off'")),
            ["intermediate_elimination", "on" | "off" | "true" | "false"] => {}
            ["intermediate_elimination", v] => match nonneg_count(v) {
                Some(_) => {}
                None => diags.push(bad("expected 'on', 'off', or a whole number ≥ 0")),
            },
            ["intermediate_max_vars", v] => match count(v) {
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["sqrt_reformulation", "guard" | "smooth"] => {}
            ["sqrt_reformulation", _] => diags.push(bad("expected 'guard' or 'smooth'")),
            ["tier_strategy", "auto" | "iterative-release" | "lexicographic" | "exact-penalty"] => {}
            ["tier_strategy", _] => {
                diags.push(bad(
                    "expected 'auto', 'iterative-release', 'lexicographic' or 'exact-penalty'",
                ))
            }
            ["equation_give_up", "off" | "0" | "false" | "inequalities" | "equations" | "on" | "1" | "true" | "all"] => {}
            ["equation_give_up", _] => {
                diags.push(bad("expected 'off', 'inequalities', 'equations', 'on' or 'all'"))
            }
            ["control_horizon", v] => match count(v) {
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["move_blocking", v] => match parse_move_blocks(v) {
                Some(_) => {}
                None => diags.push(bad("expected comma-separated positive integers, e.g. 1,1,2,4")),
            },
            ["warm_start_mu", v] => match positive(v) {
                Some(_) => {}
                None => diags.push(bad("expected a positive number")),
            },
            // Higher-order step method, third-order source and gate (read by `higher_order_settings`).
            ["step_method", "newton" | "chebyshev" | "halley" | "halley-shamanskii" | "full-halley"] => {}
            ["step_method", _] => {
                diags.push(bad("expected 'newton', 'chebyshev', 'halley', 'halley-shamanskii' or 'full-halley'"))
            }
            ["third_order", "exact" | "hosu" | "schnabel-frank" | "fd"] => {}
            ["third_order", _] => {
                diags.push(bad("expected 'exact', 'hosu', 'schnabel-frank' or 'fd'"))
            }
            ["third_order_history", v] => match count(v) {
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["higher_order_gate", "always" | "residual" | "ratio" | "adaptive"] => {}
            ["higher_order_gate", _] => {
                diags.push(bad("expected 'always', 'residual', 'ratio' or 'adaptive'"))
            }
            ["higher_order_tol", v] => match positive(v) {
                Some(_) => {}
                None => diags.push(bad("expected a positive number")),
            },
            ["higher_order_ratio", v] => match positive(v) {
                Some(_) => {}
                None => diags.push(bad("expected a positive number")),
            },
            ["higher_order_warmup", v] => match nonneg_count(v) {
                Some(_) => {}
                None => diags.push(bad("expected a whole number ≥ 0")),
            },
            ["minlp_as_nlp", v @ ("0" | "1")] => o.relax = *v == "1",
            ["minlp_branch_method", v] => match *v {
                "1" => o.branch = BranchMethod::DepthFirst,
                "2" => o.branch = BranchMethod::BreadthFirst,
                "3" => o.branch = BranchMethod::LowestLeaf,
                "4" => o.branch = BranchMethod::HighestLeaf,
                _ => diags.push(bad("expected 1 (depth first), 2 (breadth first), 3 (lowest leaf) or 4 (highest leaf)")),
            },
            ["minlp_integer_tol", v] => match positive(v) {
                Some(x) if x < 0.5 => o.integer_tol = x,
                _ => diags.push(bad("expected a number in (0, 0.5)")),
            },
            ["minlp_gap_tol", v] => match positive(v) {
                Some(x) => o.gap_tol = x,
                None => diags.push(bad("expected a positive number")),
            },
            // Display only.
            ["minlp_print_level", v] if v.parse::<i64>().is_ok() => {}
            _ => diags.push(bad("not an option the Rust solver reads")),
        }
    }
    o
}

/// `arx` objects (contracts A-38): for each output l at grid points k = 1 … N,
/// `y_l[k] = Σ_i α[i][l] y_l[k−i] + Σ_j Σ_q β[l][j][q] u_q[k−j] + γ_l`, zero before t_0.
fn expand_arx(lw: &mut Lowering, raw: &RawModel, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    for (name, binds) in &ob.arxs {
        let label = format!("object {name}");
        let arx = match Arx::read(name, &raw.object_files) {
            Ok(a) => a,
            Err(d) => {
                diags.push(d.entity(label));
                continue;
            }
        };
        let err = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg).entity(label.clone());
        let mut port: HashMap<(char, usize), &str> = HashMap::new();
        let mut ok = true;
        for (kind, i, var) in binds {
            let size = if *kind == 'u' { arx.nu } else { arx.ny };
            if *i == 0 || *i > size || port.insert((*kind, *i), var.as_str()).is_some() {
                diags.push(err(format!(
                    "port {kind}[{i}] is out of range 1..={size} or connected twice"
                )));
                ok = false;
            }
        }
        let target = |kind: char, i: usize| -> Option<PinTarget> {
            match syms.get(*port.get(&(kind, i))?)? {
                Sym::Var(v) => Some(PinTarget::Variable(*v)),
                Sym::Param(p) if kind == 'u' => Some(PinTarget::Parameter(*p)),
                _ => None,
            }
        };
        let ys: Option<Vec<VariableId>> = (1..=arx.ny)
            .map(|l| match target('y', l) {
                Some(PinTarget::Variable(v)) => Some(v),
                _ => None,
            })
            .collect();
        let us: Option<Vec<PinTarget>> = (1..=arx.nu).map(|q| target('u', q)).collect();
        let (Some(ys), Some(us), true) = (ys, us, ok) else {
            if ok {
                diags.push(err(format!(
                    "arx object '{name}' needs every output y[1..={}] connected to a variable and every input u[1..={}] to a parameter or variable",
                    arx.ny, arx.nu
                )));
            }
            continue;
        };
        for (l, &y) in ys.iter().enumerate() {
            let mut terms = Vec::new();
            for (i, row) in arx.alpha.iter().enumerate() {
                if row[l] != 0.0 {
                    terms.push((row[l], i + 1, PinTarget::Variable(y)));
                }
            }
            for (j, row) in arx.beta[l].iter().enumerate() {
                for (q, &c) in row.iter().enumerate() {
                    if c != 0.0 {
                        terms.push((c, j + 1, us[q]));
                    }
                }
            }
            b.recurrence(Recurrence {
                output: y,
                terms,
                constant: arx.gamma[l],
                origin: origin(label.clone(), Some(&format!("arx output y[{}]", l + 1))),
            });
        }
    }
}

/// `axb` and `qobj` objects (gekko.py 1.3.3 `axb`, `qobj`; contracts A-41).
#[derive(Clone, Copy, Debug, PartialEq)]
enum LinearKind {
    /// Rows `A x = b`, `A x ≤ b` or `A x ≥ b`.
    Axb,
    /// Objective term `½ xᵀA x + bᵀx`, minimized or maximized.
    Qobj,
}

impl LinearKind {
    fn gekko(self) -> &'static str {
        match self {
            LinearKind::Axb => "axb",
            LinearKind::Qobj => "qobj",
        }
    }
}

/// Relation of an `axb` object's rows: GEKKO writes `Ax` + the first character of `etype` + `b`,
/// so `<` and `<=` are both `≤` (both behave identically as non-strict bounds; A-41).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Relation {
    Equal,
    Less,
    Greater,
}

/// Data of an `axb` or `qobj` object read from the files GEKKO wrote (ADR-0009).
#[derive(Debug, PartialEq)]
struct LinearData {
    /// Number of x entries.
    n: usize,
    /// Rows of A as (column from 0, value), m rows for axb and n for qobj (empty without A).
    a: Vec<Vec<(usize, f64)>>,
    /// The vector b (m entries for axb, n for qobj).
    b: Vec<f64>,
    relation: Relation,
    maximize: bool,
}

impl LinearData {
    /// Reads `{name}.txt` (header), `{name}.a.txt` and `{name}.b.txt`. Dense files hold
    /// comma-separated rows (np.savetxt); sparse files hold `row,col,value` and `row,value`
    /// lines with indices from 1. For qobj GEKKO stores Aᵀ, which gives the same ½ xᵀA x.
    fn read(
        name: &str,
        kind: LinearKind,
        files: &BTreeMap<String, String>,
    ) -> Result<Self, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |suffix: &str| files.get(&format!("{name}{suffix}"));
        let header = file(".txt").ok_or_else(|| {
            bad(format!(
                "the data of {} object '{name}' were not captured ({name}.txt is missing)",
                kind.gekko()
            ))
        })?;
        let mut lines = header.lines().map(str::trim).filter(|l| !l.is_empty());
        let first = lines.next().unwrap_or_default().to_ascii_lowercase();
        let (form, what) = first.split_once(',').unwrap_or((first.as_str(), ""));
        let sparse = match form.trim() {
            "sparse" => true,
            "dense" => false,
            other => return Err(bad(format!("{name}.txt: unknown storage '{other}'"))),
        };
        let what = what.trim();
        let mut size = || -> Result<usize, Diagnostic> {
            lines
                .next()
                .and_then(|l| l.split('!').next())
                .and_then(|t| t.trim().parse::<usize>().ok())
                .ok_or_else(|| bad(format!("{name}.txt: expected the problem sizes")))
        };
        let (relation, maximize, rows, n) = match kind {
            LinearKind::Axb => {
                let relation = match what {
                    "ax=b" => Relation::Equal,
                    "ax<b" => Relation::Less,
                    "ax>b" => Relation::Greater,
                    other => return Err(bad(format!("{name}.txt: unknown relation '{other}'"))),
                };
                let m = size()?;
                (relation, false, m, size()?)
            }
            LinearKind::Qobj => {
                let maximize = match what {
                    "minimize" => false,
                    "maximize" => true,
                    other => return Err(bad(format!("{name}.txt: unknown sense '{other}'"))),
                };
                let n = size()?;
                (Relation::Equal, maximize, n, n)
            }
        };
        let numbers = |suffix: &str, text: &str| -> Result<Vec<Vec<f64>>, Diagnostic> {
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| {
                    l.split(',')
                        .map(|t| {
                            // NaN is never data (review S-18); an infinite entry is left to the
                            // object's own checks.
                            t.trim()
                                .parse::<f64>()
                                .ok()
                                .filter(|v| !v.is_nan())
                                .ok_or_else(|| {
                                    bad(format!("{name}{suffix}: '{}' is not a number", t.trim()))
                                })
                        })
                        .collect()
                })
                .collect()
        };
        let index = |suffix: &str, v: f64, size: usize| -> Result<usize, Diagnostic> {
            if v.fract() == 0.0 && v >= 1.0 && v <= size as f64 {
                Ok(v as usize - 1)
            } else {
                Err(bad(format!(
                    "{name}{suffix}: index {v} is out of range 1..={size}"
                )))
            }
        };
        let mut a: Vec<Vec<(usize, f64)>> = vec![Vec::new(); rows];
        match file(".a.txt") {
            Some(text) => {
                let lines = numbers(".a.txt", text)?;
                if sparse {
                    for l in &lines {
                        let [r, c, v] = l[..] else {
                            return Err(bad(format!(
                                "{name}.a.txt: expected 'row,col,value' lines"
                            )));
                        };
                        a[index(".a.txt", r, rows)?].push((index(".a.txt", c, n)?, v));
                    }
                } else {
                    let vals = lines.concat();
                    if vals.len() != rows * n {
                        return Err(bad(format!(
                            "{name}.a.txt: expected {rows}x{n} values, got {}",
                            vals.len()
                        )));
                    }
                    for (i, row) in a.iter_mut().enumerate() {
                        for j in 0..n {
                            let v = vals[i * n + j];
                            if v != 0.0 {
                                row.push((j, v));
                            }
                        }
                    }
                }
            }
            None if kind == LinearKind::Axb => {
                return Err(bad(format!("{name}.a.txt is missing")));
            }
            None => {}
        }
        let text = file(".b.txt").ok_or_else(|| bad(format!("{name}.b.txt is missing")))?;
        let lines = numbers(".b.txt", text)?;
        let mut b = vec![0.0; rows];
        if sparse {
            for l in &lines {
                let [r, v] = l[..] else {
                    return Err(bad(format!("{name}.b.txt: expected 'row,value' lines")));
                };
                b[index(".b.txt", r, rows)?] += v;
            }
        } else {
            let vals = lines.concat();
            if vals.len() != rows {
                return Err(bad(format!(
                    "{name}.b.txt: expected {rows} values, got {}",
                    vals.len()
                )));
            }
            b = vals;
        }
        Ok(LinearData {
            n,
            a,
            b,
            relation,
            maximize,
        })
    }
}

/// `axb` objects: one row `Σ_j A_ij x_j (=, ≤, ≥) b_i` per row of A; `qobj` objects: the
/// objective term `½ Σ_ij A_ij x_i x_j + Σ_i b_i x_i` (contracts A-41). Like any equation or
/// objective they apply at every time point of a dynamic mode.
fn expand_linear(lw: &mut Lowering, raw: &RawModel, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    for (name, (kind, binds)) in &ob.linear {
        let label = format!("object {name}");
        let err = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg).entity(label.clone());
        let data = match LinearData::read(name, *kind, &raw.object_files) {
            Ok(d) => d,
            Err(d) => {
                diags.push(d.entity(label));
                continue;
            }
        };
        let mut port: HashMap<usize, &str> = HashMap::new();
        let mut ok = true;
        for (i, var) in binds {
            if *i == 0 || *i > data.n || port.insert(*i, var.as_str()).is_some() {
                diags.push(err(format!(
                    "port x[{i}] is out of range 1..={} or connected twice",
                    data.n
                )));
                ok = false;
            }
        }
        let xs: Option<Vec<ExprId>> = (1..=data.n)
            .map(|i| match port.get(&i).and_then(|v| syms.get(*v)) {
                Some(Sym::Var(id)) => Some(b.var(*id)),
                Some(Sym::Param(id)) => Some(b.param(*id)),
                Some(Sym::Const(v)) => Some(b.num(*v)),
                _ => None,
            })
            .collect();
        let (Some(xs), true) = (xs, ok) else {
            if ok {
                diags.push(err(format!(
                    "{} object '{name}' needs every x[1..={}] connected to a variable or parameter",
                    kind.gekko(),
                    data.n
                )));
            }
            continue;
        };
        let lin = |b: &mut ModelBuilder, row: &[(usize, f64)], scale: f64| {
            let mut acc = b.num(0.0);
            for &(j, c) in row {
                let cj = b.num(c * scale);
                let t = b.mul(cj, xs[j]);
                acc = b.add(acc, t);
            }
            acc
        };
        match kind {
            LinearKind::Axb => {
                for (i, row) in data.a.iter().enumerate() {
                    let lhs = lin(b, row, 1.0);
                    let rhs = b.num(data.b[i]);
                    let o = origin(format!("{label} row {}", i + 1), Some("A x (=, <=, >=) b"));
                    match data.relation {
                        Relation::Equal => b.equal(lhs, rhs, o),
                        Relation::Less => b.less_equal(lhs, rhs, o),
                        Relation::Greater => b.greater_equal(lhs, rhs, o),
                    };
                }
            }
            LinearKind::Qobj => {
                let mut acc = b.num(0.0);
                for (i, row) in data.a.iter().enumerate() {
                    if row.is_empty() {
                        continue;
                    }
                    let ax = lin(b, row, 0.5);
                    let t = b.mul(xs[i], ax);
                    acc = b.add(acc, t);
                }
                let bx: Vec<(usize, f64)> = data
                    .b
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0.0)
                    .map(|(j, v)| (j, *v))
                    .collect();
                let lin_part = lin(b, &bx, 1.0);
                acc = b.add(acc, lin_part);
                let sense = if data.maximize {
                    Sense::Maximize
                } else {
                    Sense::Minimize
                };
                b.objective(
                    acc,
                    sense,
                    origin(label.clone(), Some("1/2 x^T A x + b^T x")),
                );
            }
        }
    }
}

/// GEKKO objects with ports and no data (gekko.py 1.3.3 `vsum`, `max2`, `min2`, `abs2`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum PortKind {
    /// `y = Σ x` over the data rows (IMODE 2), `y = x` in IMODE 1/3.
    VSum,
    /// `y = max(x[1], x[2])`.
    Max,
    /// `y = min(x[1], x[2])`.
    Min,
    /// `y = |x|`.
    Abs,
}

impl PortKind {
    fn gekko(self) -> &'static str {
        match self {
            PortKind::VSum => "vsum",
            PortKind::Max => "max",
            PortKind::Min => "min",
            PortKind::Abs => "abs",
        }
    }

    /// Connection attributes: the inputs, then the output.
    fn ports(self) -> &'static [&'static str] {
        match self {
            PortKind::VSum | PortKind::Abs => &["x", "y"],
            PortKind::Max | PortKind::Min => &["x[1]", "x[2]", "y"],
        }
    }
}

/// The value of a symbol at the start (its initial guess; 0 for an intermediate).
fn start_value(b: &ModelBuilder, s: Sym) -> f64 {
    match s {
        Sym::Const(v) => v,
        Sym::Var(id) => first_value(&b.model().variables[id].initial),
        Sym::Param(id) => first_value(&b.model().parameters[id].values),
        Sym::Inter(_) => 0.0,
    }
}

/// `vsum`, `max`, `min` and `abs` objects (contracts A-37, docs/numerical/complementarity.md):
///
/// ```text
/// vsum:  y = Σ_rows x                      (ModelBuilder::row_sum; y = x with one row)
/// max:   y − x1 = s1,  y − x2 = s2,  s1, s2 ≥ 0,  s1 · s2 = 0
/// min:   x1 − y = s1,  x2 − y = s2,  s1, s2 ≥ 0,  s1 · s2 = 0
/// abs:   x = s1 − s2,  y = s1 + s2,  s1, s2 ≥ 0,  s1 · s2 = 0
/// ```
///
/// The complementarity condition makes each form exact (one slack is zero, so y is the larger
/// input, the smaller one, or |x|), and the filter method enforces it by its exact penalty. A
/// kink of the function is a bound of a slack, so an optimum on the kink is an ordinary KKT
/// point.
fn expand_ported(lw: &mut Lowering, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        dynamic, n_time, ..
    } = *s;
    for (name, (kind, binds)) in &ob.ported {
        let label = format!("object {name}");
        let get = |attr: &str| -> Option<(Sym, String)> {
            match binds.get(attr).map(Vec::as_slice) {
                Some([n]) => syms.get(n.as_str()).map(|s| (*s, n.clone())),
                _ => None,
            }
        };
        let ports: Vec<Option<(Sym, String)>> = kind.ports().iter().map(|a| get(a)).collect();
        let (inputs, out) = ports.split_at(ports.len() - 1);
        let (Some(Some((Sym::Var(y), y_name))), Some(inputs)) = (
            out.first().cloned(),
            inputs.iter().cloned().collect::<Option<Vec<_>>>(),
        ) else {
            let want: Vec<String> = kind.ports().iter().map(|a| format!("{name}.{a}")).collect();
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!(
                        "{} object '{name}' needs exactly one connection to each of {} (the output a variable)",
                        kind.gekko(),
                        want.join(", ")
                    ),
                )
                .entity(label),
            );
            continue;
        };
        let expr = |b: &mut ModelBuilder, s: Sym| match s {
            Sym::Var(id) => b.var(id),
            Sym::Param(id) => b.param(id),
            Sym::Const(v) => b.num(v),
            Sym::Inter(e) => e,
        };
        let names: Vec<&str> = inputs.iter().map(|(_, n)| n.as_str()).collect();
        let x0: Vec<f64> = inputs.iter().map(|(s, _)| start_value(b, *s)).collect();
        let xe: Vec<ExprId> = inputs.iter().map(|(s, _)| expr(b, *s)).collect();
        let ye = b.var(y);
        if *kind == PortKind::VSum {
            b.row_sum(
                y,
                xe[0],
                origin(label, Some(&format!("{y_name} = vsum({})", names[0]))),
            );
            continue;
        }
        // Inputs the solver cannot move: the closed form, exact also where both slacks would be
        // zero (equal inputs, abs of 0), which the complementarity form meets only to about
        // √μ (docs/numerical/complementarity.md).
        let fixed = inputs.iter().all(|(s, _)| match *s {
            Sym::Const(_) => true,
            Sym::Param(id) => b.model().parameters[id].role == ParameterRole::Fixed,
            Sym::Var(_) | Sym::Inter(_) => false,
        });
        if fixed {
            let f = match kind {
                PortKind::Max | PortKind::Min => {
                    // max = (a + b + |a − b|) / 2, min = (a + b − |a − b|) / 2
                    let sum = b.add(xe[0], xe[1]);
                    let d = b.sub(xe[0], xe[1]);
                    let ad = b.call(Func::Abs, d);
                    let t = if *kind == PortKind::Max {
                        b.add(sum, ad)
                    } else {
                        b.sub(sum, ad)
                    };
                    let half = b.num(0.5);
                    b.mul(half, t)
                }
                _ => b.call(Func::Abs, xe[0]),
            };
            let src = format!("{y_name} = {}({})", kind.gekko(), names.join(", "));
            b.equal(ye, f, origin(label, Some(&src)));
            continue;
        }
        // Start on the function: the output and the slacks of the inputs' initial values.
        let (y0, s10, s20) = match kind {
            PortKind::Max => {
                let y0 = x0[0].max(x0[1]);
                (y0, y0 - x0[0], y0 - x0[1])
            }
            PortKind::Min => {
                let y0 = x0[0].min(x0[1]);
                (y0, x0[0] - y0, x0[1] - y0)
            }
            _ => (x0[0].abs(), x0[0].max(0.0), (-x0[0]).max(0.0)),
        };
        let traj = |b: &mut ModelBuilder, v: VariableId, x: f64| {
            if dynamic {
                b.set_variable_values(v, Values::Trajectory(vec![x; n_time]));
            }
        };
        b.set_variable_values(y, Values::Scalar(y0));
        traj(b, y, y0);
        let s1 = b.variable(format!("{name}.s1"), s10, Some(0.0), None);
        let s2 = b.variable(format!("{name}.s2"), s20, Some(0.0), None);
        traj(b, s1, s10);
        traj(b, s2, s20);
        let (e1, e2) = (b.var(s1), b.var(s2));
        let src = match kind {
            PortKind::Max => format!("{y_name} = max({}, {})", names[0], names[1]),
            PortKind::Min => format!("{y_name} = min({}, {})", names[0], names[1]),
            _ => format!("{y_name} = abs({})", names[0]),
        };
        match kind {
            PortKind::Max | PortKind::Min => {
                for (k, &x) in xe.iter().enumerate() {
                    let si = if k == 0 { e1 } else { e2 };
                    let gap = if *kind == PortKind::Max {
                        b.sub(ye, x)
                    } else {
                        b.sub(x, ye)
                    };
                    b.equal(gap, si, origin(label.clone(), Some(&src)));
                }
            }
            _ => {
                let d = b.sub(e1, e2);
                b.equal(xe[0], d, origin(label.clone(), Some(&src)));
                let t = b.add(e1, e2);
                b.equal(ye, t, origin(label.clone(), Some(&src)));
            }
        }
        let w = b.complementarity(
            format!("{name}.w"),
            e1,
            e2,
            s10 * s20,
            origin(label, Some("one slack is zero")),
        );
        traj(b, w, s10 * s20);
    }
}

/// GEKKO spline objects (gekko.py 1.3.3 `cspline`, `pwl`, `bspline`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum SplineKind {
    Cubic,
    Linear,
    BSpline,
}

impl SplineKind {
    fn gekko(self) -> &'static str {
        match self {
            SplineKind::Cubic => "cspline",
            SplineKind::Linear => "pwl",
            SplineKind::BSpline => "bspline",
        }
    }

    /// Connection attributes: the inputs, then the output.
    fn ports(self) -> &'static [&'static str] {
        match self {
            SplineKind::Cubic => &["x_data", "y_data"],
            SplineKind::Linear => &["x", "y"],
            SplineKind::BSpline => &["x", "y", "z"],
        }
    }

    /// The table from the files the object wrote: `<name>.csv` (header `x_data,y_data`, then
    /// one point per line) for cspline; `<name>.txt` (`x,y` per line, no header) for pwl;
    /// `<name>_tx.csv`, `_ty.csv`, `_c.csv` (numbers) and
    /// `_info.csv` (kx, ky, sf) for a bspline built from knots and coefficients.
    fn read(self, name: &str, files: &BTreeMap<String, String>) -> Result<Table, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |f: String| {
            files.get(&f).ok_or_else(|| {
                bad(format!(
                    "the data of {} object '{name}' were not captured ({f} is missing)",
                    self.gekko()
                ))
            })
        };
        let numbers = |f: &str, text: &str| -> Result<Vec<f64>, Diagnostic> {
            text.split(|c: char| c == ',' || c.is_whitespace())
                .filter(|t| !t.is_empty())
                .map(|t| {
                    // Spline data must be finite (review S-18): Rust's parser accepts "nan"
                    // and "inf".
                    t.parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| bad(format!("{f}: '{t}' is not a finite number")))
                })
                .collect()
        };
        let as_model = |e: ModelError| {
            e.diagnostics
                .into_iter()
                .next()
                .unwrap_or_else(|| bad(format!("invalid data for '{name}'")))
        };
        let points = |f: &str, lines: &mut dyn Iterator<Item = &str>| {
            let (mut x, mut y) = (Vec::new(), Vec::new());
            for l in lines {
                match numbers(f, l)?.as_slice() {
                    [a, b] => {
                        x.push(*a);
                        y.push(*b);
                    }
                    _ => return Err(bad(format!("{f}: expected 'x,y' per line, got '{l}'"))),
                }
            }
            Ok((x, y))
        };
        match self {
            SplineKind::Cubic => {
                let f = format!("{name}.csv");
                let text = file(f.clone())?;
                let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
                let header = lines.next().unwrap_or_default();
                if header.replace(' ', "") != "x_data,y_data" {
                    return Err(bad(format!("{f}: expected the header 'x_data,y_data'")));
                }
                let (x, y) = points(&f, &mut lines)?;
                Table::natural_cubic(x, y).map_err(as_model)
            }
            SplineKind::Linear => {
                let f = format!("{name}.txt");
                let text = file(f.clone())?;
                let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
                let (x, y) = points(&f, &mut lines)?;
                Table::piecewise_linear(x, y).map_err(as_model)
            }
            SplineKind::BSpline => {
                let read = |suffix: &str| -> Result<Vec<f64>, Diagnostic> {
                    let f = format!("{name}{suffix}");
                    numbers(&f, file(f.clone())?)
                };
                let info = read("_info.csv")?;
                let degree = |v: Option<&f64>, axis: &str| match v {
                    Some(&k) if k >= 1.0 && k == k.trunc() => Ok(k as usize),
                    _ => Err(bad(format!(
                        "{name}_info.csv: expected an integer degree in {axis}"
                    ))),
                };
                let (kx, ky) = (degree(info.first(), "x")?, degree(info.get(1), "y")?);
                if files.contains_key(&format!("{name}_x.csv")) {
                    // data=True: Dierckx's smoothing spline through the grid data with the
                    // smoothing factor sf from the third line of _info.csv (A-40).
                    let (x, y, z) = (read("_x.csv")?, read("_y.csv")?, read("_z.csv")?);
                    let sf = *info.get(2).ok_or_else(|| {
                        bad(format!("{name}_info.csv: expected the smoothing factor sf"))
                    })?;
                    let g = smoothing_grid_spline(&x, &y, &z, kx, ky, sf)
                        .map_err(as_model)
                        .map_err(|d| d.feature("obj.bspline"))?;
                    return Table::bspline2(g.tx, g.ty, g.c, kx, ky).map_err(as_model);
                }
                let (tx, ty, c) = (read("_tx.csv")?, read("_ty.csv")?, read("_c.csv")?);
                Table::bspline2(tx, ty, c, kx, ky).map_err(as_model)
            }
        }
    }
}

/// A state-space object read from the files `m.state_space` writes (gekko.py 1.3.3): the header
/// `<name>.txt` (`sparse|dense, continuous|discrete`, then the numbers of inputs, states and
/// outputs) and `<name>.a/.b/.c[/.d/.e].txt`, dense rows or sparse `row col value` lines (1-based).
/// Matrices are stored as rows of `(column, value)` pairs.
#[derive(Debug, PartialEq)]
struct StateSpace {
    discrete: bool,
    m: usize,
    n: usize,
    p: usize,
    a: Vec<Vec<(usize, f64)>>,
    b: Vec<Vec<(usize, f64)>>,
    c: Vec<Vec<(usize, f64)>>,
    d: Vec<Vec<(usize, f64)>>,
    e: Option<Vec<Vec<(usize, f64)>>>,
}

impl StateSpace {
    fn read(name: &str, files: &BTreeMap<String, String>) -> Result<Self, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |suffix: &str| files.get(&format!("{name}{suffix}"));
        let header = file(".txt").ok_or_else(|| {
            bad(format!(
                "the matrices of state-space object '{name}' were not captured ({name}.txt is missing)"
            ))
        })?;
        let mut lines = header.lines().map(str::trim).filter(|l| !l.is_empty());
        let kind = lines.next().unwrap_or_default().to_ascii_lowercase();
        let dense = kind.starts_with("dense");
        let discrete = kind.contains("discrete");
        let mut size = || -> Result<usize, Diagnostic> {
            lines
                .next()
                .and_then(|l| l.split('!').next())
                .and_then(|t| t.trim().parse::<usize>().ok())
                .ok_or_else(|| {
                    bad(format!(
                        "{name}.txt: expected the numbers of inputs, states and outputs"
                    ))
                })
        };
        let (m, n, p) = (size()?, size()?, size()?);
        let matrix = |suffix: &str, rows: usize, cols: usize, required: bool| {
            let Some(text) = file(suffix) else {
                return if required {
                    Err(bad(format!("{name}{suffix} is missing")))
                } else {
                    Ok(None)
                };
            };
            let mut out: Vec<Vec<(usize, f64)>> = vec![Vec::new(); rows];
            let nums = |l: &str| -> Result<Vec<f64>, Diagnostic> {
                l.split_whitespace()
                    .map(|t| {
                        // State-space matrices must be finite (review S-18).
                        t.parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite())
                            .ok_or_else(|| {
                                bad(format!("{name}{suffix}: '{t}' is not a finite number"))
                            })
                    })
                    .collect()
            };
            let body: Vec<&str> = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if dense {
                // np.savetxt writes one line per row (a single row or column may come out as one
                // value per line).
                let vals: Vec<f64> = body
                    .iter()
                    .map(|l| nums(l))
                    .collect::<Result<Vec<_>, _>>()?
                    .concat();
                if vals.len() != rows * cols {
                    return Err(bad(format!(
                        "{name}{suffix}: expected {rows}x{cols} values, got {}",
                        vals.len()
                    )));
                }
                for (k, v) in vals.into_iter().enumerate() {
                    if v != 0.0 {
                        out[k / cols].push((k % cols, v));
                    }
                }
            } else {
                // One `row col value` triple per line; a single nonzero may come out as one value
                // per line, so read the numbers as a flat list of triples.
                let vals: Vec<f64> = body
                    .iter()
                    .map(|l| nums(l))
                    .collect::<Result<Vec<_>, _>>()?
                    .concat();
                if vals.len() % 3 != 0 {
                    return Err(bad(format!(
                        "{name}{suffix}: sparse entries are 'row col value' triples"
                    )));
                }
                for t in vals.chunks(3) {
                    let (i, j) = (t[0], t[1]);
                    if i.fract() != 0.0
                        || j.fract() != 0.0
                        || i < 1.0
                        || j < 1.0
                        || i as usize > rows
                        || j as usize > cols
                    {
                        return Err(bad(format!(
                            "{name}{suffix}: entry ({i}, {j}) is outside {rows}x{cols}"
                        )));
                    }
                    out[i as usize - 1].push((j as usize - 1, t[2]));
                }
            }
            Ok(Some(out))
        };
        Ok(StateSpace {
            discrete,
            m,
            n,
            p,
            a: matrix(".a.txt", n, n, true)?.unwrap_or_default(),
            b: matrix(".b.txt", n, m, true)?.unwrap_or_default(),
            c: matrix(".c.txt", p, n, true)?.unwrap_or_default(),
            d: matrix(".d.txt", p, m, false)?.unwrap_or_else(|| vec![Vec::new(); p]),
            e: matrix(".e.txt", n, n, false)?,
        })
    }
}

/// Steady state: a pin over "all points" is the one value (A-20).
fn static_pin(b: &mut ModelBuilder, pin: &Pin, raw: Option<&RawEntity>) {
    match *pin {
        Pin::Fix {
            target: PinTarget::Variable(v),
            value,
            ..
        } => {
            let x = value.unwrap_or_else(|| {
                b.model().variables[v]
                    .initial
                    .scalar()
                    .expect("steady-state values are scalar")
            });
            b.set_variable_bounds(v, Some(x), Some(x));
            b.set_variable_values(v, Values::Scalar(x));
        }
        Pin::Fix {
            target: PinTarget::Parameter(p),
            value: Some(x),
            ..
        } => b.set_parameter_values(p, Values::Scalar(x)),
        Pin::Free {
            target: PinTarget::Variable(v),
            ..
        } => b.set_variable_bounds(v, raw.and_then(|e| e.lower), raw.and_then(|e| e.upper)),
        _ => {}
    }
}

/// IMODE 2: the number of data rows, the length of the array values (all arrays
/// share one length, scalars apply to every row); 1 without arrays.
pub fn data_rows(raw: &RawModel) -> usize {
    let rows = |changed_only: bool| {
        raw.parameters
            .iter()
            .chain(&raw.variables)
            .filter(|e| !changed_only || e.change != RawChange::Unchanged)
            .filter_map(|e| match &e.value {
                RawValue::Array(a) if a.len() > 1 => Some(a.len()),
                _ => None,
            })
            .max()
    };
    // On a later solve only the arrays changed since the last one determine the number of rows (A-34).
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    let changed = if first_solve { None } else { rows(true) };
    changed.or_else(|| rows(false)).unwrap_or(1)
}

/// The sequential (shooting) modes (shooting.md).
pub const SHOOTING_IMODES: [i64; 3] = [7, 8, 9];

/// Integer variables in IMODE 8 and 9 are rejected in shooting modes,
/// so there is no behavior to match (A-39). IMODE 7 checks that the integrated integer variables
/// are whole numbers instead (the Python binding's `shoot`).
pub fn shooting_integer_check(raw: &RawModel, imode: i64, diags: &mut Vec<Diagnostic>) {
    if imode != 8 && imode != 9 {
        return;
    }
    for e in raw
        .variables
        .iter()
        .chain(&raw.parameters)
        .filter(|e| e.integer)
    {
        diags.push(
            unsupported(
                format!(
                    "integer variables are not supported in IMODE {imode} (unsupported in shooting modes; ADR-0017)"
                ),
                "entity.integer",
            )
            .entity(format!("variable {}", e.name)),
        );
    }
}

/// Pins at interior collocation nodes in IMODE 7, 8 and 9 are rejected (shooting-pins.md §7):
/// IMODE 8/9 build their problem with NODES = 2, which has no interior nodes, and an adaptive
/// integrator has no fixed nodes inside an interval. The positions are read with the model's own
/// `NODES`, before IMODE 8/9 replace it by 2.
pub fn shooting_pin_check(raw: &RawModel, imode: i64, diags: &mut Vec<Diagnostic>) {
    if !SHOOTING_IMODES.contains(&imode) {
        return;
    }
    let nodes = global(raw, "NODES").unwrap_or(2.0).max(0.0) as usize;
    let n = raw.time.as_ref().map_or(0, |t| t.len()).saturating_sub(1);
    for c in &raw.connections {
        let sides: Vec<(String, Option<Pos>)> = match parse_connection(c) {
            Conn::Pin { name, pos, .. } => vec![(name, pos)],
            Conn::Tie { a, b } => vec![a, b],
            _ => continue,
        };
        for (name, pos) in sides {
            let Some(pos) = pos else { continue };
            if let Ok(HorizonPoint::Interior { interval, node }) = horizon_point(pos, n, nodes) {
                diags.push(
                    unsupported(
                        format!(
                            "'{name}' is fixed or tied at interior node {} of step {interval} (NODES={nodes}); IMODE {imode} integrates between the grid points and has no interior nodes",
                            node + 1
                        ),
                        "shooting.interior_pin",
                    )
                    .entity("connection")
                    .at(c.clone(), None)
                    .remedy("fix or tie the value at a grid point (node 1 or the last node of a step), or use IMODE 4 to 6"),
                );
            }
        }
    }
}

/// How a sequential mode is solved: `m.solver_options` strings on the Rust path (shooting.md §6).
#[derive(Clone, Debug, PartialEq)]
pub struct ShootingSettings {
    /// Multiple shooting (`shooting multiple`) instead of single shooting.
    pub multiple: bool,
    /// `radau`, `rk45` or `lobatto` (GEKKO's collocation with NODES, one step per interval).
    pub integrator: String,
    /// Relative tolerance of the adaptive integrators.
    pub rtol: f64,
    /// Absolute tolerance of the adaptive integrators.
    pub atol: f64,
    /// IMODE 8/9: the Lagrangian Hessian (`hessian bfgs|bfgs-dense|fd`, or the default).
    pub hessian: ShootingHessian,
}

/// Lagrangian Hessian of the shooting NLP (shooting.md §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShootingHessian {
    /// No `hessian` option: as `hessian bfgs`.
    Default,
    /// `hessian bfgs` (the default): the structured Hessian with partitioned BFGS integration
    /// curvature in multiple shooting (shooting.md §5.3), the dense BFGS in single shooting.
    Bfgs,
    /// `hessian bfgs-dense`: damped BFGS dense on the nonlinear columns, in both methods.
    DenseBfgs,
    /// `hessian fd`: finite differences of the exact Lagrangian gradient (in multiple shooting,
    /// the structured form of §5.4: the remedy for singular arcs).
    FiniteDifference,
}

/// The shooting settings of a sequential mode, with their defaults (single shooting for
/// IMODE 7, multiple for 8 and 9; Radau IIA; rtol 1e-8, atol 1e-10). Strings that are not a
/// shooting option are reported in `diags`.
pub fn shooting_settings(raw: &RawModel, diags: &mut Vec<Diagnostic>) -> ShootingSettings {
    let mut s = ShootingSettings {
        multiple: imode(raw) != 7,
        integrator: "radau".into(),
        rtol: 1e-8,
        atol: 1e-10,
        hessian: ShootingHessian::Default,
    };
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        let bad = |what: &str| {
            unsupported(
                format!("m.solver_options entry {opt:?}: {what}"),
                "model.solver_options",
            )
            .entity("m.solver_options")
            .remedy("use 'shooting single|multiple', 'integrator radau|rk45|lobatto', 'hessian bfgs|bfgs-dense|fd', 'integrator_rtol <x>' or 'integrator_atol <x>'")
        };
        match words.as_slice() {
            ["shooting", "single"] => s.multiple = false,
            ["shooting", "multiple"] => s.multiple = true,
            ["integrator", m @ ("radau" | "rk45" | "lobatto")] => s.integrator = m.to_string(),
            ["hessian", "bfgs"] => s.hessian = ShootingHessian::Bfgs,
            ["hessian", "bfgs-dense"] => s.hessian = ShootingHessian::DenseBfgs,
            ["hessian", "fd"] => s.hessian = ShootingHessian::FiniteDifference,
            [key @ ("integrator_rtol" | "integrator_atol"), v] => match v.parse::<f64>() {
                Ok(x) if x > 0.0 && x.is_finite() => {
                    if *key == "integrator_rtol" {
                        s.rtol = x
                    } else {
                        s.atol = x
                    }
                }
                _ => diags.push(bad("the tolerance must be a positive number")),
            },
            _ => diags.push(bad("not an option of the Rust shooting methods")),
        }
    }
    s
}

/// The IMODE of a raw model (GEKKO's default is 3).
pub fn imode(raw: &RawModel) -> i64 {
    raw.global_options
        .get("IMODE")
        .and_then(OptionValue::as_f64)
        .unwrap_or(3.0) as i64
}

/// Lower a dynamic model (IMODE 4 to 6) and transcribe it on `m.time` with `NODES` collocation
/// points per interval (docs/numerical/collocation.md), or an IMODE 2 model and copy it once per
/// data row (docs/numerical/estimation.md). Returns the lowered model and its transcription.
pub fn lower_dynamic_parts(
    raw: &RawModel,
    purpose: LowerPurpose,
) -> Result<(Model, Transcription), ModelError> {
    let model = lower(raw, purpose)?;
    if imode(raw) == 2 {
        let t = replicate(&model, data_rows(raw))?;
        return Ok((model, t));
    }
    let nodes = raw
        .global_options
        .get("NODES")
        .and_then(OptionValue::as_f64)
        .unwrap_or(2.0);
    if nodes.fract() != 0.0 || nodes < 0.0 {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!("NODES={nodes} is not a whole number"),
        )
        .entity("m.options.NODES")
        .into());
    }
    let time = raw.time.clone().unwrap_or_default();
    let t = transcribe(&model, &time, nodes as usize).map_err(|mut e| {
        for d in &mut e.diagnostics {
            if d.entity.is_none() {
                d.entity = Some("m.time / m.options.NODES".into());
            }
        }
        e
    })?;
    Ok((model, t))
}

/// Collect all diagnostics without producing a model (for `gekko_rust.check`).
pub fn check(raw: &RawModel, purpose: LowerPurpose) -> Vec<Diagnostic> {
    match lower(raw, purpose) {
        Ok(_) => Vec::new(),
        Err(e) => e.diagnostics,
    }
}

fn fv_status(e: &RawEntity) -> f64 {
    e.options
        .get("STATUS")
        .and_then(OptionValue::as_f64)
        .unwrap_or(0.0)
}

fn opt(e: &RawEntity, name: &str) -> Option<f64> {
    e.options.get(name).and_then(OptionValue::as_f64)
}

/// COLDSTART ≥ 1 turns every FV, MV and CV STATUS off for this solve (global.rst, COLDSTART;
/// A-25).
pub fn cold_start(raw: &RawModel) -> i64 {
    global(raw, "COLDSTART").unwrap_or(0.0).max(0.0) as i64
}

fn global(raw: &RawModel, name: &str) -> Option<f64> {
    raw.global_options.get(name).and_then(OptionValue::as_f64)
}

/// IMODE 6: the decision an FV/MV with `STATUS=1` becomes, with its documented option effects
/// (mpc-option-semantics.md part 2, assumption A-18). `None` for anything else.
fn dynamic_decision(raw: &RawModel, e: &RawEntity, imode: i64) -> Option<DecisionSpec> {
    if ![2, 5, 6].contains(&imode) || opt(e, "STATUS").unwrap_or(0.0) == 0.0 || cold_start(raw) >= 1
    {
        return None;
    }
    let kind = match e.class {
        EntityClass::FV => DecisionKind::Constant,
        EntityClass::MV => DecisionKind::Piecewise,
        _ => return None,
    };
    let big = |v: f64| {
        if v.abs() >= 1e20 {
            f64::INFINITY
        } else {
            v.abs()
        }
    };
    let dmax = opt(e, "DMAX").map_or(f64::INFINITY, big);
    let step = opt(e, "MV_STEP_HOR")
        .filter(|&v| v >= 1.0)
        .or_else(|| global(raw, "MV_STEP_HOR"))
        .unwrap_or(1.0)
        .max(1.0) as usize;
    Some(DecisionSpec {
        kind,
        step,
        // IMODE 2: rows are separate data sets, moves between them cost nothing (A-24).
        move_cost: if kind == DecisionKind::Piecewise && imode != 2 {
            opt(e, "DCOST").unwrap_or(DEFAULT_DCOST)
        } else {
            0.0
        },
        move_cost_slope: global(raw, "MV_DCOST_SLOPE").unwrap_or(0.1),
        // IMODE 5 measures moves with the estimation norm (EV_TYPE), IMODE 6 with CV_TYPE
        // (exam_2015_2.py's IMODE 5 reference: squared moves with EV_TYPE = 2, A-24).
        move_norm: move_norm(raw, imode),
        max_up: opt(e, "DMAXHI").map_or(dmax, big).min(dmax),
        max_down: opt(e, "DMAXLO").map_or(dmax, big).min(dmax),
        cost: opt(e, "COST").unwrap_or(0.0),
        linear: kind == DecisionKind::Piecewise && mv_type_linear(raw, e),
        control_horizon: if kind == DecisionKind::Piecewise {
            dmc_solver_settings(raw).control_horizon
        } else {
            None
        },
        target: None,
        target_weight: 0.0,
    })
}

/// MV_TYPE = 1 on an MV: its value moves linearly inside each interval (A-18, A-49). GEKKO
/// applies it to every MV, also one with STATUS=0 or in IMODE 4, and not to a Param or an FV
/// (`mv_type_fixed_probe.py`).
fn mv_type_linear(raw: &RawModel, e: &RawEntity) -> bool {
    e.class == EntityClass::MV
        && opt(e, "MV_TYPE")
            .or_else(|| global(raw, "MV_TYPE"))
            .unwrap_or(0.0)
            == 1.0
}

/// Default SP, SPHI and SPLO of a CV (A-45): the initial scalar VALUE (or 1 for an array),
/// frozen on the first solve of the model.
fn default_set_point(raw: &RawModel, e: &RawEntity) -> f64 {
    if let Some(c) = raw.cv_set_points.get(&e.name) {
        return *c;
    }
    match &e.value {
        RawValue::Scalar(v) => *v,
        _ => 1.0,
    }
}

/// The dead band `[SPLO, SPHI]` of a CV with CV_TYPE = 1 (A-45). Both are used only when
/// both are set; on the first solve of a model with one of them unset it collapses the band to
/// the default set point, and on later solves the unset one takes that value.
fn set_point_band(raw: &RawModel, e: &RawEntity) -> (f64, f64) {
    let c = default_set_point(raw, e);
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    match (opt(e, "SPLO"), opt(e, "SPHI")) {
        (Some(lo), Some(hi)) => (lo, hi),
        (lo, hi) if !first_solve => (lo.unwrap_or(c), hi.unwrap_or(c)),
        _ => (c, c),
    }
}

/// IMODE 3 and 6: the set-point objective of a CV with `STATUS=1`, from its options with the
/// documented defaults (tuning_params.rst; mpc-option-semantics.md part 2) except the set points
/// (A-45). `None` for anything else, IMODE 1 included (a CV is a plain variable there).
fn dynamic_control(raw: &RawModel, e: &RawEntity, imode: i64) -> Option<ControlSpec> {
    if !(imode == 6 || imode == 3)
        || e.class != EntityClass::CV
        || opt(e, "STATUS").unwrap_or(0.0) == 0.0
        || cold_start(raw) >= 1
    {
        return None;
    }
    let inf = |v: f64| {
        if v >= 1e20 {
            f64::INFINITY
        } else if v <= -1e20 {
            f64::NEG_INFINITY
        } else {
            v
        }
    };
    let tier = opt(e, "TIER")
        .filter(|&v| v >= 1.0 && v.is_finite())
        .map(|v| v.round() as u32);
    Some(ControlSpec {
        norm: if global(raw, "CV_TYPE").unwrap_or(1.0) == 2.0 {
            2
        } else {
            1
        },
        sp: opt(e, "SP").unwrap_or_else(|| default_set_point(raw, e)),
        sphi: inf(set_point_band(raw, e).1),
        splo: inf(set_point_band(raw, e).0),
        wsp: opt(e, "WSP").unwrap_or(20.0),
        wsphi: opt(e, "WSPHI").unwrap_or(20.0),
        wsplo: opt(e, "WSPLO").unwrap_or(20.0),
        // tuning_params.rst documents 60, while default runtime TAU is 1: hw_NMPC.py (TR_INIT = 1, TAU not
        // set) reproduces its objective 68.30637 with 1 (68.30640) and gives 8.19 with 60 (A-18).
        tau: opt(e, "TAU").unwrap_or(1.0),
        tr_init: opt(e, "TR_INIT").unwrap_or(0.0).clamp(0.0, 2.0) as u8,
        tr_open: opt(e, "TR_OPEN").unwrap_or(1.0),
        cost: opt(e, "COST").unwrap_or(0.0),
        weight_start: global(raw, "CV_WGT_START").unwrap_or(0.0).max(0.0) as usize,
        weight_slope: global(raw, "CV_WGT_SLOPE").unwrap_or(0.0),
        bias: 0.0,
        tr_start: None,
        tier,
        soft_lower: if tier.is_some() {
            e.lower.map(inf).unwrap_or(f64::NEG_INFINITY)
        } else {
            f64::NEG_INFINITY
        },
        soft_upper: if tier.is_some() {
            e.upper.map(inf).unwrap_or(f64::INFINITY)
        } else {
            f64::INFINITY
        },
    })
}

/// IMODE 3: the set-point terms of a CV `y` with `STATUS=1` at its one point (A-45, measured on
/// contracts A-45): `WSP·(y − SP)²` with CV_TYPE = 2, `WSPHI·max(0, y − SPHI) + WSPLO·max(0,
/// SPLO − y)` with CV_TYPE = 1 (each max an ℓ₁ slack `s ≥ 0`, `s ≥ gap`), and `COST·y`.
fn steady_control(b: &mut ModelBuilder, name: &str, id: VariableId, spec: &ControlSpec) {
    let y = b.var(id);
    let o = |what: &str, formula: &str| origin(format!("{name} {what}"), Some(formula));
    if let Some(tier) = spec.tier.filter(|&t| t > 0) {
        if spec.soft_lower.is_finite() || spec.soft_upper.is_finite() {
            let _ = b.constrain_tiered(
                y,
                spec.soft_lower,
                spec.soft_upper,
                tier,
                1.0,
                o("limit", "TIER"),
            );
        }
        if spec.norm == 1 {
            if spec.sphi.is_finite() && spec.wsphi > 0.0 {
                let _ = b.constrain_tiered(
                    y,
                    f64::NEG_INFINITY,
                    spec.sphi,
                    tier,
                    spec.wsphi,
                    o("SPHI band", "TIER"),
                );
            }
            if spec.splo.is_finite() && spec.wsplo > 0.0 {
                let _ = b.constrain_tiered(
                    y,
                    spec.splo,
                    f64::INFINITY,
                    tier,
                    spec.wsplo,
                    o("SPLO band", "TIER"),
                );
            }
        } else if spec.wsp != 0.0 {
            let sp = b.num(spec.sp);
            let d = b.sub(y, sp);
            let two = b.num(2.0);
            let sq = b.pow(d, two);
            let w = b.num(spec.wsp);
            let t = b.mul(w, sq);
            b.objective(t, Sense::Minimize, o("set point", "WSP (y - SP)^2"));
        }
    } else if spec.norm == 2 {
        if spec.wsp != 0.0 {
            let sp = b.num(spec.sp);
            let d = b.sub(y, sp);
            let two = b.num(2.0);
            let sq = b.pow(d, two);
            let w = b.num(spec.wsp);
            let t = b.mul(w, sq);
            b.objective(t, Sense::Minimize, o("set point", "WSP (y - SP)^2"));
        }
    } else {
        for (upper, bound, weight) in [
            (true, spec.sphi, spec.wsphi),
            (false, spec.splo, spec.wsplo),
        ] {
            if !bound.is_finite() || weight == 0.0 {
                continue;
            }
            let tag = if upper { "SPHI" } else { "SPLO" };
            let s = b.variable(
                format!("{name}.s_{}", tag.to_lowercase()),
                0.0,
                Some(0.0),
                None,
            );
            let sv = b.var(s);
            let bd = b.num(bound);
            let gap = if upper { b.sub(y, bd) } else { b.sub(bd, y) };
            b.greater_equal(sv, gap, o(&format!("{tag} slack"), "s >= gap"));
            let w = b.num(weight);
            let t = b.mul(w, sv);
            b.objective(
                t,
                Sense::Minimize,
                o(&format!("{tag} band"), "W max(0, gap)"),
            );
        }
    }
    if spec.cost != 0.0 {
        let c = b.num(spec.cost);
        let t = b.mul(c, y);
        b.objective(t, Sense::Minimize, o("cost", "COST y"));
    }
}

/// IMODE 6, TR_INIT = 1 (A-28): where a CV's reference trajectories `[SP, SPHI, SPLO]` start on
/// the next solve, given their values `refs` at the grid points of this one: their values at
/// `t_s`, TIME_SHIFT `s` steps on. They are re-centered at the measured value on a cold
/// start only, and the first solve counts as one for the next solve too: in `hw_NMPC.py` and
/// `mpc_nonlinear.py` the second solve starts at `y(t_0)` again and the later ones continue.
/// `None` when the next solve re-centers.
pub fn next_reference_start(
    raw: &RawModel,
    spec: &ControlSpec,
    refs: &[Vec<f64>; 3],
) -> Option<[f64; 3]> {
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    if spec.tr_init != 1 || first_solve || cold_start(raw) >= 1 {
        return None;
    }
    let at = |r: &Vec<f64>| r[time_shift(raw).min(r.len().saturating_sub(1))];
    Some([at(&refs[0]), at(&refs[1]), at(&refs[2])])
}

/// IMODE 2 and 5: the measurement objective of a CV with `FSTATUS=1` (imode.rst "Estimation";
/// defaults from CV_options.rst; docs/numerical/estimation.md). STATUS has no effect there.
fn estimate_spec(raw: &RawModel, e: &RawEntity, imode: i64) -> Option<EstimateSpec> {
    if ![2, 5].contains(&imode)
        || e.class != EntityClass::CV
        // tuning_params.rst documents FSTATUS default 1.0 (CV_options.rst says 0); GEKKO's
        // reference of exam_2015_2.py (IMODE 5) fits a CV that leaves FSTATUS unset (A-24).
        || opt(e, "FSTATUS").unwrap_or(1.0) == 0.0
        // A cold start is a simulation: hw_HIV.py's COLDSTART = 2 solve fits nothing (IMODE 5
        // objective 0 with the CV's FSTATUS at its default 1; A-25).
        || cold_start(raw) >= 1
    {
        return None;
    }
    let f = opt(e, "FSTATUS").unwrap_or(1.0).clamp(0.0, 1.0);
    let base_weight = opt(e, "WMEAS").unwrap_or(20.0);
    Some(EstimateSpec {
        norm: if global(raw, "EV_TYPE").unwrap_or(1.0) == 2.0 {
            2
        } else {
            1
        },
        // In IMODE 2 (row-wise regression with no prior cycle), fractional FSTATUS weights the
        // measurement term linearly in [0, 1]. In IMODE 5, fractional FSTATUS blends incoming
        // MEAS with the shifted model prior in `measurement_window`.
        weight: if imode == 2 {
            base_weight * f
        } else {
            base_weight
        },
        // CV_options.rst lists 1.0e-3; tuning_params.rst says 1.0 (A-24).
        gap: opt(e, "MEAS_GAP").unwrap_or(1e-3),
        model_weight: opt(e, "WMODEL").unwrap_or(2.0),
        slope: global(raw, "EV_WGT_SLOPE").unwrap_or(0.0),
    })
}

/// A measured CV's values, one per row or time point (a scalar applies to all of them).
fn measurements(e: &RawEntity, n: usize) -> Option<Vec<f64>> {
    match &e.value {
        RawValue::Scalar(v) => Some(vec![*v; n]),
        RawValue::Array(a) if a.len() == 1 => Some(vec![a[0]; n]),
        RawValue::Array(a) if a.len() == n => Some(a.clone()),
        _ => None,
    }
}

/// NODES, collocation points per interval including both ends (default 2, as in transcription).
fn nodes_of(raw: &RawModel) -> usize {
    global(raw, "NODES").unwrap_or(2.0).max(0.0) as usize
}

/// TIME_SHIFT in time steps (default 1; global.rst).
fn time_shift(raw: &RawModel) -> usize {
    global(raw, "TIME_SHIFT").unwrap_or(1.0).max(0.0) as usize
}

/// FSTATUS with its default: 1 for FV, MV and CV (MV_options.rst, tuning_params.rst; A-24).
fn fstatus(e: &RawEntity) -> f64 {
    opt(e, "FSTATUS").unwrap_or(1.0)
}

/// Whether a measurement replaces the entity's values on this solve: MEAS is applied
/// only to an entity whose values the user did not set since the last solve (GEKKO's change
/// flag is False; mhe_example.py: `tc.VALUE = 300` wins over `tc.MEAS = 280` on the first
/// solve). Contracts A-26.
fn meas_applies(e: &RawEntity) -> Option<f64> {
    if e.change != RawChange::Unchanged || fstatus(e) == 0.0 {
        return None;
    }
    opt(e, "MEAS")
}

/// `a` moved `s` steps toward `t_0`, its last value repeated (TIME_SHIFT).
fn shifted(a: &[f64], s: usize) -> Vec<f64> {
    let n = a.len();
    (0..n).map(|k| a[(k + s).min(n - 1)]).collect()
}

/// Cycling (docs/numerical/estimation.md "Cycling", A-26): the entity state carried into
/// this solve of a dynamic mode.
///
/// - After the first solve, values the user did not set are the previous solution moved
///   TIME_SHIFT steps toward `t_0` (the last value repeated). GEKKO holds those shifted
///   numbers in VALUE across cycles. An FV/MV's
///   shifted values are clipped to its bounds (mpc_closedloop.py: `u[0]` = UPPER = 10 after
///   `u[1]` = 10.000000098). Listed changed indices keep the user's values.
/// - The MEAS of an FV or MV (when [`meas_applies`]) replaces its value over the whole horizon
///   in IMODE 4 and, with STATUS=0, in IMODE 6 (hw_MHEandMPC.py, mhe_example.py); in IMODE 5
///   only at `t_N`, the newest point of the estimation window (mhe_example.py), and for an MV
///   with STATUS=1 in IMODE 6 only at `t_0`, the value already applied.
fn cycled(
    raw: &RawModel,
    e: &RawEntity,
    imode: i64,
    n_time: usize,
    first_solve: bool,
) -> RawEntity {
    let mut e = e.clone();
    if imode == 2 && !first_solve && e.change == RawChange::Unchanged {
        // IMODE 2 solved again with a different number of rows (gekko brain.think after learn,
        // A-34): an unchanged array of the old length holds no data for the new rows. Equal
        // values (an FV's one value) apply to every row; a variable's values are only a guess, so
        // its first value is used and, for a CV, there are no measurements on this solve. A
        // parameter with differing values stays an error.
        let rows = data_rows(raw);
        if let RawValue::Array(a) = &e.value {
            if a.len() > 1 && a.len() != rows {
                let same = a.iter().all(|&v| v == a[0]);
                let is_var = matches!(
                    e.class,
                    EntityClass::Var | EntityClass::SV | EntityClass::CV
                );
                if same || is_var {
                    e.value = RawValue::Scalar(a[0]);
                }
                if is_var && !same {
                    e.options.insert("FSTATUS".into(), OptionValue::Float(0.0));
                }
            }
        }
        return e;
    }
    if STEADY_IMODES.contains(&imode) || n_time < 2 {
        return e;
    }
    let is_param = matches!(e.class, EntityClass::FV | EntityClass::MV);
    let clip = |v: f64| {
        if !is_param {
            return v;
        }
        let v = e.lower.map_or(v, |l| v.max(l));
        e.upper.map_or(v, |u| v.min(u))
    };
    let s = time_shift(raw);
    if !first_solve && s > 0 && e.change != RawChange::All {
        if let RawValue::Array(a) = &e.value {
            if a.len() == n_time {
                let mut out: Vec<f64> = shifted(a, s).into_iter().map(clip).collect();
                // IMODE 6: an MV decision that receives measurements (FSTATUS = 1, the default)
                // keeps its value at t_0, the last measured one (its value at the first solve
                // until a MEAS arrives): hw_NMPC.py's Tc(t_0) stays 300 on every recorded cycle.
                // With FSTATUS = 0 t_0 shifts like the rest (mpc_closedloop.py, hw_LMPC.py).
                if e.class == EntityClass::MV
                    && imode == 6
                    && fstatus(&e) != 0.0
                    && dynamic_decision(raw, &e, imode).is_some()
                {
                    out[0] = a[0];
                }
                if let RawChange::Indices(ix) = &e.change {
                    for &i in ix {
                        if let (Some(o), Some(&v)) = (out.get_mut(i), a.get(i)) {
                            *o = v;
                        }
                    }
                }
                e.value = RawValue::Array(out);
            }
        }
    }
    if !is_param {
        // IMODE 6: a measured CV without set-point terms (STATUS = 0) starts from its measurement,
        // blended with the shifted model value when 0 < FSTATUS < 1
        // (hw_NMPC.py: Ca(t_0) = MEAS with BIAS 0 on every cycle when FSTATUS = 1; A-26).
        if e.class == EntityClass::CV
            && imode == 6
            && !first_solve
            && opt(&e, "STATUS").unwrap_or(0.0) == 0.0
        {
            if let Some(meas) = meas_applies(&e) {
                let mut a = match &e.value {
                    RawValue::Scalar(v) => vec![*v; n_time],
                    RawValue::Array(a) if a.len() == 1 => vec![a[0]; n_time],
                    RawValue::Array(a) if a.len() == n_time => a.clone(),
                    _ => return e,
                };
                let f = fstatus(&e).clamp(0.0, 1.0);
                a[0] = if f == 1.0 {
                    meas
                } else {
                    (1.0 - f) * a[0] + f * meas
                };
                e.value = RawValue::Array(a);
            }
        }
        return e;
    }
    let Some(meas) = meas_applies(&e) else {
        return e;
    };
    let mut a = match &e.value {
        RawValue::Scalar(v) => vec![*v; n_time],
        RawValue::Array(a) if a.len() == 1 => vec![a[0]; n_time],
        RawValue::Array(a) if a.len() == n_time => a.clone(),
        _ => return e,
    };
    let f = fstatus(&e).clamp(0.0, 1.0);
    let blend = |cur: f64| {
        if f == 1.0 {
            meas
        } else {
            (1.0 - f) * cur + f * meas
        }
    };
    let decision = dynamic_decision(raw, &e, imode).is_some();
    match (imode, decision) {
        (5, false) if e.class == EntityClass::MV => a[n_time - 1] = blend(a[n_time - 1]),
        (4, _) | (5, false) | (6, false) => a.iter_mut().for_each(|x| *x = blend(*x)),
        (6, true) if e.class == EntityClass::MV => a[0] = blend(a[0]),
        _ => return e, // rejected by check_entity
    }
    e.value = RawValue::Array(a);
    e
}

/// IMODE 6: the bias of a CV, `FSTATUS · (MEAS − y(t_0)) + (1 − FSTATUS) · BIAS` when its
/// measurement applies on this solve after the first (reduces to `MEAS − y(t_0)` for FSTATUS = 1,
/// and provides classic DMC/IMC exponential bias filtering for `0 < FSTATUS < 1`; A-22, A-26).
fn cv_bias(e: &RawEntity, first_solve: bool) -> f64 {
    let given = opt(e, "BIAS").unwrap_or(0.0);
    if first_solve {
        return given;
    }
    let y0 = match &e.value {
        RawValue::Scalar(v) => Some(*v),
        RawValue::Array(a) => a.first().copied(),
        RawValue::Symbolic(_) => None,
    };
    let alpha = fstatus(e).clamp(0.0, 1.0);
    match (meas_applies(e), y0) {
        (Some(m), Some(y0)) => alpha * (m - y0) + (1.0 - alpha) * given,
        _ => given,
    }
}

/// IMODE 5: the measurements a CV is fitted to on this solve and the prior model values, one
/// entry per collocation node (`t_0`, then each interval's interior nodes and end point), NaN
/// where a node has none (A-26, A-27). IMODE 2 uses the values as they are, one per row.
///
/// - On a first solve, or when the user set the CV's values, the grid points take those values
///   as measurements and priors and the interior nodes have neither. A MEAS set together with new
///   values is superseded: MEAS is cleared when new values are set, so node `t_{N − FDELAY}` has
///   neither a measurement nor a prior (mhe_example.py call 1: objective 0.157532 is the
///   WMODEL terms at t_1..t_4 alone).
/// - After that, the previous solve's window ([`cycle_window`]); a MEAS that applies is the
///   newest measurement, at the grid point `t_{N − FDELAY}`.
fn measurement_window(
    raw: &RawModel,
    e: &RawEntity,
    values: Vec<f64>,
    imode: i64,
    first_solve: bool,
    nodes: usize,
) -> (Vec<f64>, Vec<f64>) {
    if imode != 5 {
        return (values.clone(), values);
    }
    let n = values.len();
    let m = nodes.max(2) - 1;
    let nn = 1 + n.saturating_sub(1) * m;
    let delay = opt(e, "FDELAY").unwrap_or(0.0).max(0.0) as usize;
    let newest = n.checked_sub(1 + delay).map(|k| k * m);
    let state = raw.measurement_windows.get(&e.name).filter(|w| {
        !first_solve
            && e.change == RawChange::Unchanged
            && [w.measurements.len(), w.prior.len(), w.solution.len()] == [nn; 3]
    });
    let (mut w, p) = match state {
        Some(st) => cycle_window(st, time_shift(raw), m),
        None => {
            let mut p = vec![f64::NAN; nn];
            for (k, v) in values.iter().enumerate() {
                p[k * m] = *v;
            }
            if e.change != RawChange::Unchanged && e.options.contains_key("MEAS") {
                if let Some(x) = newest.and_then(|i| p.get_mut(i)) {
                    *x = f64::NAN;
                }
            }
            (p.clone(), p)
        }
    };
    if let Some(meas) = meas_applies(e) {
        if let Some(idx) = newest {
            if let Some(x) = w.get_mut(idx) {
                let f = fstatus(e).clamp(0.0, 1.0);
                let prior_est = p.get(idx).copied().unwrap_or(f64::NAN);
                *x = if f == 1.0 || !prior_est.is_finite() {
                    meas
                } else {
                    (1.0 - f) * prior_est + f * meas
                };
            }
        }
    }
    (w, p)
}

/// The estimation window of the next solve from the previous one (`m` nodes per interval after
/// its start, TIME_SHIFT `s` intervals), reproducing the 50-cycle trajectory of
/// mhe_example.py (NODES = 3, A-27).
///
/// 1. A node that had a measurement or a prior takes the previous solution as its prior.
/// 2. Measurements and priors move `s · m` nodes toward `t_0`.
/// 3. In the new intervals, a grid point repeats the last measurement and takes the previous
///    solution at `t_N` as its prior; an interior node copies both from the grid point before it
///    (data are held over an interval like a parameter, A-15).
fn cycle_window(st: &RawWindow, s: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let nn = st.measurements.len();
    let prior: Vec<f64> = (0..nn)
        .map(|i| {
            if st.prior[i].is_nan() && st.measurements[i].is_nan() {
                f64::NAN
            } else {
                st.solution[i]
            }
        })
        .collect();
    let off = s * m;
    let (last_meas, last_sol) = (st.measurements[nn - 1], st.solution[nn - 1]);
    let mut w = vec![f64::NAN; nn];
    let mut p = vec![f64::NAN; nn];
    for i in 0..nn {
        if i + off < nn {
            w[i] = st.measurements[i + off];
            p[i] = prior[i + off];
        } else if i % m == 0 {
            w[i] = last_meas;
            p[i] = last_sol;
        } else {
            let g = i - i % m;
            w[i] = w[g];
            p[i] = p[g];
        }
    }
    (w, p)
}

/// Estimation options with no supported meaning yet are rejected before solving.
fn estimation_options(raw: &RawModel, imode: i64, diags: &mut Vec<Diagnostic>) {
    if ![2, 5].contains(&imode) {
        return;
    }
    let ev = global(raw, "EV_TYPE").unwrap_or(1.0);
    if ev != 1.0 && ev != 2.0 {
        diags.push(
            unsupported(
                format!("EV_TYPE={ev} is not supported (1: absolute error, 2: squared error)"),
                "opt.ev_type",
            )
            .entity("m.options.EV_TYPE"),
        );
    }
    for e in raw.variables.iter().chain(&raw.parameters) {
        if let Some(f) = opt(e, "FSTATUS") {
            if matches!(e.class, EntityClass::CV) && !(0.0..=1.0).contains(&f) {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("FSTATUS={f} must be in [0, 1]"),
                    )
                    .feature("cv.fstatus")
                    .entity(format!("variable {}", e.name)),
                );
            }
        }
        if opt(e, "PSTATUS").is_some_and(|p| p != 1.0) {
            diags.push(
                unsupported(
                    "PSTATUS other than 1 (a bad instrument) is not supported",
                    "cv.pstatus",
                )
                .entity(format!("entity {}", e.name)),
            );
        }
    }
}

/// Norm of the MV move penalty: EV_TYPE in IMODE 5, CV_TYPE otherwise.
fn move_norm(raw: &RawModel, imode: i64) -> u8 {
    let key = if imode == 5 { "EV_TYPE" } else { "CV_TYPE" };
    if global(raw, key).unwrap_or(1.0) == 2.0 {
        2
    } else {
        1
    }
}

/// IMODE 5: the move penalty of an MV with STATUS=0, a constant of its given values
/// `DCOST Σ_k (1 + slope (k − 1)) |Δu_k|^norm` included in the objective (the
/// exam_2015_2.py reference reports it: 402.37 of its 39721.74, A-24).
fn fixed_mv_move_cost(raw: &RawModel, e: &RawEntity, values: &[f64], imode: i64) -> f64 {
    let dcost = opt(e, "DCOST").unwrap_or(DEFAULT_DCOST);
    let slope = global(raw, "MV_DCOST_SLOPE").unwrap_or(0.1);
    let norm = move_norm(raw, imode);
    values
        .windows(2)
        .enumerate()
        .map(|(i, w)| {
            let d = (w[1] - w[0]).abs();
            dcost * (1.0 + slope * i as f64) * if norm == 2 { d * d } else { d }
        })
        .sum()
}

/// Default MV DCOST (tuning_params: "Default Value: 0.00001").
const DEFAULT_DCOST: f64 = 1e-5;

/// An FV with `STATUS=1` in IMODE 3 is a decision variable. In IMODE 1 (simulation) GEKKO/
/// GEKKO leaves STATUS without effect, so the FV stays a fixed value (A-11).
fn is_decision_fv(e: &RawEntity, imode: i64) -> bool {
    matches!(e.class, EntityClass::FV | EntityClass::MV) && imode == 3 && fv_status(e) != 0.0
}

fn check_bounds(e: &RawEntity, diags: &mut Vec<Diagnostic>) {
    check_bounds_of(e, "parameter", diags);
}

/// LOWER/UPPER of a variable or a solved parameter: numbers with `lower <= upper`. The adapter
/// captures an array or symbolic bound as NaN (model_adapter._bound), which is rejected here,
/// never passed on as a bound that every comparison ignores.
fn check_bounds_of(e: &RawEntity, what: &str, diags: &mut Vec<Diagnostic>) {
    for (name, b) in [("LOWER", e.lower), ("UPPER", e.upper)] {
        if b.is_some_and(f64::is_nan) {
            diags.push(
                unsupported(
                    format!("{name} must be a number (array or symbolic bounds are not supported)"),
                    "entity.bound_not_scalar",
                )
                .entity(format!("{what} {}", e.name)),
            );
        }
    }
    if let (Some(l), Some(u)) = (e.lower, e.upper) {
        if l > u {
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("lower bound {l} exceeds upper bound {u}"),
                )
                .entity(format!("{what} {}", e.name)),
            );
        }
    }
}

fn check_entity(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) {
    let what = match e.class {
        EntityClass::Param | EntityClass::FV | EntityClass::MV => "parameter",
        _ => "variable",
    };
    // Every GEKKO entity option is numeric; text such as STATUS = "on" would otherwise read as
    // "not set" (OptionValue::as_f64), a silent change of meaning.
    for (name, v) in &e.options {
        if let OptionValue::Str(text) = v {
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("option {name} must be a number, got {text:?}"),
                )
                .entity(format!("{what} {}", e.name)),
            );
        }
    }
    // Measurement feedback (MEAS with FSTATUS; cycling, A-26). Supported where the references
    // show its effect: an FV/MV in the dynamic modes (whole horizon, or t_N in IMODE 5, or t_0
    // for an IMODE 6 decision), a CV in IMODE 5 (measurement window) and IMODE 6 (BIAS; A-22 on
    // the first solve), and a CV in IMODE 4, where it is reported without being used.
    if e.options.contains_key("MEAS") && fstatus(e) != 0.0 {
        let dynamic = [4, 5, 6].contains(&imode);
        let status = opt(e, "STATUS").unwrap_or(0.0) != 0.0;
        let feature = match e.class {
            EntityClass::MV if !dynamic || (imode == 5 && status) => Some("mv.meas"),
            EntityClass::FV if !dynamic || (imode != 4 && status) => Some("fv.meas"),
            EntityClass::SV => Some("sv.meas"),
            EntityClass::CV if !dynamic => Some("cv.meas"),
            _ => None,
        };
        if let Some(feature) = feature {
            diags.push(
                unsupported(
                    format!(
                        "MEAS (measurement feedback) on this entity is not supported in IMODE {imode}"
                    ),
                    feature,
                )
                .entity(format!("{what} {}", e.name))
                .remedy(format!("set {}.VALUE instead of MEAS", e.name)),
            );
        }
        let f = fstatus(e);
        if !(0.0..=1.0).contains(&f) && matches!(e.class, EntityClass::FV | EntityClass::MV) {
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("FSTATUS={f} must be in [0, 1]"),
                )
                .feature("mv.fstatus")
                .entity(format!("{what} {}", e.name)),
            );
        }
    }
    match e.class {
        EntityClass::Param | EntityClass::Var => {}
        EntityClass::FV => {
            // Simulation (IMODE 1 and 4) has no degrees of freedom: STATUS has no effect (A-11).
            if fv_status(e) != 0.0 && !SUPPORTED_IMODES.contains(&imode) {
                diags.push(
                    unsupported(
                        "FV with STATUS=1 is supported only in IMODE 3 (steady-state optimization)",
                        "fv.status",
                    )
                    .entity(format!("parameter {}", e.name)),
                );
            }
        }
        // IMODE 4 is simulation: an MV is an input trajectory, SV and CV are state variables, and
        // their tuning options have no effect (A-16).
        EntityClass::MV if [2, 4, 5, 6].contains(&imode) => {}
        // Estimation: SVs are state variables; a CV is one too, fitted to its values when
        // FSTATUS=1 (estimation.md).
        EntityClass::SV | EntityClass::CV if imode == 2 || imode == 5 => {}
        EntityClass::SV | EntityClass::CV if imode == 4 => {}
        EntityClass::SV if imode == 6 => {}
        // Steady state: an SV is a plain variable (IMODE 1/3; contracts A-43).
        EntityClass::SV if imode == 1 || imode == 3 => {}
        // Steady state: an MV is an FV (STATUS=1 a decision in IMODE 3, DMAX a move limit; A-43).
        EntityClass::MV if imode == 1 || imode == 3 => {}
        // A CV in IMODE 6 is a state variable; with STATUS=1 it also adds set-point terms. In
        // steady state it is a variable, with set-point terms in IMODE 3 only (A-45).
        EntityClass::CV if imode == 6 || imode == 1 || imode == 3 => {}
        EntityClass::MV => diags.push(
            unsupported(
                "MV is supported only in IMODE 4 (simulation) so far",
                "entity.mv",
            )
            .entity(format!("parameter {}", e.name)),
        ),
        EntityClass::SV => diags.push(
            unsupported(
                "SV is supported only in IMODE 4 (simulation) so far",
                "entity.sv",
            )
            .entity(format!("variable {}", e.name)),
        ),
        EntityClass::CV => diags.push(
            unsupported("CV is not supported in this IMODE", "entity.cv")
                .entity(format!("variable {}", e.name)),
        ),
    }
}

/// Steady-state value of an entity (GEKKO IMODE 1/3 allow scalars only).
/// Dynamic modes: an array value with one entry per time point becomes a trajectory. A scalar
/// (or one-element array) stays a scalar and is used at every time point.
fn trajectory(
    e: &RawEntity,
    dynamic: bool,
    n_time: usize,
    diags: &mut Vec<Diagnostic>,
) -> Option<Values> {
    match (&e.value, dynamic) {
        (RawValue::Array(a), true) if a.len() > 1 => {
            if a.len() == n_time {
                Some(Values::Trajectory(a.iter().map(|&v| clip(e, v)).collect()))
            } else {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!(
                            "{} values for a time grid of {n_time} points (m.time)",
                            a.len()
                        ),
                    )
                    .entity(format!("entity {}", e.name)),
                );
                None
            }
        }
        _ => None,
    }
}

/// A value outside `[LOWER, UPPER]` is moved to the nearer limit before solving (tuning_params.rst,
/// UPPER/LOWER: "If the variable guess value is above the upper limit, it is adjusted to the upper
/// limit"; A-19, checked on hw_MHEandMPC.py, where an FV given 10 with limits [1, 3] acts as 3).
fn clip(e: &RawEntity, v: f64) -> f64 {
    match (e.lower, e.upper) {
        (Some(l), Some(u)) if l > u => v, // reported as InvalidModel elsewhere
        (l, u) => v
            .max(l.unwrap_or(f64::NEG_INFINITY))
            .min(u.unwrap_or(f64::INFINITY)),
    }
}

fn entity_scalar(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) -> f64 {
    clip(e, entity_scalar_raw(e, imode, diags))
}

fn entity_scalar_raw(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) -> f64 {
    let what = format!("entity {}", e.name);
    match &e.value {
        RawValue::Scalar(v) => *v,
        RawValue::Array(a) if a.len() == 1 => a[0],
        RawValue::Array(a) => {
            if STEADY_IMODES.contains(&imode) && imode != 2 {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("steady-state IMODE={imode} allows only scalar values, got an array of length {}", a.len()),
                    )
                    .entity(what),
                );
            }
            a.first().copied().unwrap_or(0.0)
        }
        RawValue::Symbolic(_) => {
            diags.push(
                unsupported(
                    "symbolic (expression) initial values are not supported",
                    "entity.symbolic_value",
                )
                .entity(what),
            );
            0.0
        }
    }
}

/// Resolve a flat, topologically ordered [`RawOp`] slice directly into IR expressions
/// (iterative; no string parsing).
fn resolve_ops(
    ops: &[RawOp],
    root: usize,
    syms: &HashMap<String, Sym>,
    b: &mut ModelBuilder,
    label: &str,
    dynamic: bool,
    in_equation: bool,
) -> Result<ExprId, Diagnostic> {
    if root >= ops.len() {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "expression AST root {root} is out of bounds for {} operation(s)",
                ops.len()
            ),
        )
        .entity(label));
    }
    let mut need = vec![false; root + 1];
    need[root] = true;
    for i in (0..=root).rev() {
        if !need[i] {
            continue;
        }
        let check_child = |c: usize| {
            if c >= i {
                Err(Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("expression AST is not topologically ordered: op {i} references {c}"),
                )
                .entity(label))
            } else {
                Ok(())
            }
        };
        match &ops[i] {
            RawOp::Neg(a) | RawOp::Call(_, a) => {
                check_child(*a)?;
                need[*a] = true;
            }
            RawOp::Binary(_, a, c) | RawOp::Rel(_, a, c) => {
                check_child(*a)?;
                check_child(*c)?;
                need[*a] = true;
                need[*c] = true;
            }
            RawOp::Num(_) | RawOp::Name(_) | RawOp::Deriv(_) => {}
        }
    }
    let mut ids: Vec<Option<ExprId>> = vec![None; root + 1];
    let get = |ids: &Vec<Option<ExprId>>, k: usize| ids[k].expect("child resolved before parent");
    for i in 0..=root {
        if !need[i] {
            continue;
        }
        let e = match &ops[i] {
            RawOp::Num(v) => b.num(*v),
            RawOp::Name(name) => match syms.get(name) {
                Some(Sym::Const(v)) => b.num(*v),
                Some(Sym::Var(v)) => b.var(*v),
                Some(Sym::Param(p)) => b.param(*p),
                Some(Sym::Inter(e)) => *e,
                None => {
                    return Err(Diagnostic::new(
                        ErrorKind::UnknownName,
                        format!("unknown name '{name}'"),
                    )
                    .entity(label))
                }
            },
            RawOp::Deriv(name) => match syms.get(name) {
                Some(Sym::Var(v)) if dynamic => {
                    ids[i] = Some(b.deriv(*v));
                    continue;
                }
                // Steady state (IMODE 1-3): every time derivative is set to zero (A-48).
                Some(Sym::Var(_)) => b.num(0.0),
                _ => {
                    return Err(Diagnostic::new(
                        ErrorKind::UnknownName,
                        format!("'${name}' does not refer to a variable"),
                    )
                    .entity(label))
                }
            },
            RawOp::Neg(a) => b.neg(get(&ids, *a)),
            RawOp::Binary(op, a, c) => b.binary(*op, get(&ids, *a), get(&ids, *c)),
            RawOp::Call(name, a) => {
                let f = Func::from_name(name).ok_or_else(|| {
                    Diagnostic::new(
                        ErrorKind::UnsupportedFeature,
                        format!("unknown or unsupported function '{name}'"),
                    )
                    .entity(label)
                    .feature("fn.unknown")
                })?;
                b.call(f, get(&ids, *a))
            }
            RawOp::Rel(..) => {
                let msg = if in_equation {
                    "more than one relational operator in equation"
                } else {
                    "unexpected relational operator in expression"
                };
                return Err(Diagnostic::new(ErrorKind::ParseError, msg).entity(label));
            }
        };
        ids[i] = Some(e);
    }
    Ok(get(&ids, root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::{RawChange, RawConst, RawEquation, RawExpr, RawIntermediate, RawObjective};
    use gekko_rs_core::expr::BinaryOp;
    use gekko_rs_core::CompiledModel;
    use std::collections::BTreeMap;

    #[derive(Clone)]
    enum TExpr {
        Num(f64),
        Name(&'static str),
        Deriv(&'static str),
        Neg(Box<TExpr>),
        Bin(BinaryOp, Box<TExpr>, Box<TExpr>),
        Call(&'static str, Box<TExpr>),
        Rel(Rel, Box<TExpr>, Box<TExpr>),
    }

    fn t_emit(e: &TExpr, ops: &mut Vec<RawOp>) -> usize {
        let op = match e {
            TExpr::Num(v) => RawOp::Num(*v),
            TExpr::Name(s) => RawOp::Name((*s).into()),
            TExpr::Deriv(s) => RawOp::Deriv((*s).into()),
            TExpr::Neg(a) => {
                let i = t_emit(a, ops);
                RawOp::Neg(i)
            }
            TExpr::Bin(b, a, c) => {
                let i = t_emit(a, ops);
                let j = t_emit(c, ops);
                RawOp::Binary(*b, i, j)
            }
            TExpr::Call(f, a) => {
                let i = t_emit(a, ops);
                RawOp::Call((*f).into(), i)
            }
            TExpr::Rel(r, a, c) => {
                let i = t_emit(a, ops);
                let j = t_emit(c, ops);
                RawOp::Rel(*r, i, j)
            }
        };
        ops.push(op);
        ops.len() - 1
    }

    fn tn(v: f64) -> TExpr {
        TExpr::Num(v)
    }
    fn tid(s: &'static str) -> TExpr {
        TExpr::Name(s)
    }
    fn tdt(s: &'static str) -> TExpr {
        TExpr::Deriv(s)
    }
    fn tneg(a: TExpr) -> TExpr {
        TExpr::Neg(Box::new(a))
    }
    fn tadd(a: TExpr, b: TExpr) -> TExpr {
        TExpr::Bin(BinaryOp::Add, Box::new(a), Box::new(b))
    }
    fn tsub(a: TExpr, b: TExpr) -> TExpr {
        TExpr::Bin(BinaryOp::Sub, Box::new(a), Box::new(b))
    }
    fn tmul(a: TExpr, b: TExpr) -> TExpr {
        TExpr::Bin(BinaryOp::Mul, Box::new(a), Box::new(b))
    }
    fn tdiv(a: TExpr, b: TExpr) -> TExpr {
        TExpr::Bin(BinaryOp::Div, Box::new(a), Box::new(b))
    }
    fn tpow(a: TExpr, b: TExpr) -> TExpr {
        TExpr::Bin(BinaryOp::Pow, Box::new(a), Box::new(b))
    }
    fn tcall(f: &'static str, a: TExpr) -> TExpr {
        TExpr::Call(f, Box::new(a))
    }
    fn trel(r: Rel, a: TExpr, b: TExpr) -> TExpr {
        TExpr::Rel(r, Box::new(a), Box::new(b))
    }
    fn texpr(e: TExpr) -> RawExpr {
        let mut ops = Vec::new();
        let root = t_emit(&e, &mut ops);
        RawExpr { ops, root }
    }
    fn teq(l: TExpr, rel: Rel, r: TExpr) -> RawEquation {
        let mut ops = Vec::new();
        let lhs = t_emit(&l, &mut ops);
        let rhs = t_emit(&r, &mut ops);
        RawEquation {
            ops,
            lhs,
            rel: Some(rel),
            rhs,
            tier: None,
            weight: 1.0,
        }
    }
    fn tobj(sense: ObjSense, e: TExpr) -> RawObjective {
        let mut ops = Vec::new();
        let root = t_emit(&e, &mut ops);
        RawObjective { sense, ops, root }
    }

    fn var(name: &str, v: f64) -> RawEntity {
        RawEntity {
            name: name.into(),
            class: EntityClass::Var,
            integer: false,
            value: RawValue::Scalar(v),
            change: RawChange::All,
            lower: None,
            upper: None,
            options: BTreeMap::new(),
        }
    }

    fn base() -> RawModel {
        RawModel {
            schema_version: RAW_SCHEMA_VERSION.into(),
            ..Default::default()
        }
    }

    #[test]
    fn acceptance_model() {
        let mut r = base();
        r.variables = vec![var("v1", 2.0), var("v2", 3.0)];
        r.equations = vec![teq(add_pow_v1_v2(), Rel::Eq, tn(7.0))];
        let m = lower(&r, LowerPurpose::Evaluate).unwrap();
        let c = CompiledModel::new(m).unwrap();
        let x = c.model().initial_point().unwrap();
        let res = c.evaluate_constraints(&x, &[]).unwrap();
        assert!(res[0].abs() < 1e-10);
    }

    fn add_pow_v1_v2() -> TExpr {
        tadd(tpow(tid("v1"), tn(2.0)), tid("v2"))
    }

    #[test]
    fn intermediates_constants_objectives() {
        let mut r = base();
        r.constants = vec![
            RawConst {
                name: "k".into(),
                value: 2.0,
                expr: None,
            },
            RawConst {
                name: "k2".into(),
                value: f64::NAN,
                expr: Some(texpr(tdiv(tid("k"), tn(2.0)))),
            },
        ];
        r.variables = vec![var("x", 3.0)];
        r.intermediates = vec![
            RawIntermediate {
                name: "i0".into(),
                expr: texpr(tmul(tid("k"), tid("x"))),
            },
            RawIntermediate {
                name: "i1".into(),
                expr: texpr(tadd(tid("i0"), tn(1.0))),
            },
        ];
        r.equations = vec![teq(tid("i1"), Rel::Le, tn(10.0))];
        r.objectives = vec![
            tobj(ObjSense::Minimize, tid("i1")),
            tobj(ObjSense::Maximize, tneg(tid("i0"))),
        ];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        assert_eq!(
            c.evaluate_constraints(&[3.0], &[]).unwrap(),
            vec![7.0 - 10.0]
        );
        assert_eq!(c.evaluate_objective(&[3.0], &[]).unwrap(), 7.0 + 6.0);
        assert_eq!(
            c.evaluate_intermediates(&[3.0], &[]).unwrap(),
            vec![6.0, 7.0]
        );
        let con = &c.model().constraints.as_slice()[0];
        assert_eq!((con.lower, con.upper), (f64::NEG_INFINITY, 0.0));
    }

    #[test]
    fn symbolic_constants_fold() {
        let mut r = base();
        let k = |name: &str, value: f64, expr: Option<RawExpr>| RawConst {
            name: name.into(),
            value,
            expr,
        };
        r.constants = vec![
            k("c0", 0.03, None),
            k("c1", f64::NAN, Some(texpr(tdiv(tid("c0"), tn(2.0))))),
        ];
        r.variables = vec![var("x", 0.0)];
        r.equations = vec![teq(tid("x"), Rel::Eq, tid("c1"))];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        assert_eq!(c.evaluate_constraints(&[0.0], &[]).unwrap(), vec![-0.015]);
        r.constants[1].expr = Some(texpr(tdiv(tid("x"), tn(2.0))));
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.entity.as_deref() == Some("constant c1")));
    }

    #[test]
    fn steady_state_derivative_is_zero() {
        // A-48: in IMODE 1-3 every time derivative is set to zero.
        let mut r = base();
        r.variables = vec![var("x", 0.3), var("y", 0.0)];
        r.equations = vec![
            teq(
                tmul(tn(0.5), tdt("x")),
                Rel::Eq,
                tadd(tneg(tid("x")), tn(2.0)),
            ),
            teq(tdt("y"), Rel::Eq, tsub(tid("x"), tmul(tn(2.0), tid("y")))),
        ];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        // Residuals are lhs - rhs with $x = $y = 0.
        assert_eq!(
            c.evaluate_constraints(&[2.0, 1.0], &[]).unwrap(),
            vec![0.0, 0.0]
        );
        assert_eq!(
            c.evaluate_constraints(&[1.0, 0.0], &[]).unwrap(),
            vec![-1.0, -1.0]
        );
        // A derivative of something that is not a variable is still an error.
        r.equations = vec![teq(tdt("q"), Rel::Eq, tn(1.0))];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.kind == ErrorKind::UnknownName));
    }

    #[test]
    fn collects_all_problems() {
        let mut r = base();
        r.remote = true;
        r.variables = vec![var("x", 1.0), var("x", 2.0)];
        r.equations = vec![
            teq(tid("y"), Rel::Eq, tn(1.0)),
            RawEquation {
                ops: vec![RawOp::Name("x".into())],
                lhs: 0,
                rel: None,
                rhs: 0,
                tier: None,
                weight: 1.0,
            },
            teq(tdt("x"), Rel::Eq, tn(1.0)),
        ];
        r.objects = vec!["mixer_1 = mixer".into()];
        // Attribute connections of an unsupported object are covered by the object's own
        // diagnostic (test_mixer.py in the corpus).
        r.connections = vec![
            "p(1).n(end).x = fixed".into(),
            "x = mixer_1.x".into(),
            "mixer_1.y=0".into(),
            "mixer_1.*=mixer_1.inlet[1].*".into(),
        ];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        let kinds: Vec<_> = e
            .diagnostics
            .iter()
            .map(|d| (d.kind, d.feature.clone()))
            .collect();
        let has = |k: ErrorKind, f: Option<&str>| {
            kinds.iter().any(|(kk, ff)| *kk == k && ff.as_deref() == f)
        };
        assert!(has(
            ErrorKind::UnsupportedFeature,
            Some("model.remote_true")
        ));
        assert!(has(ErrorKind::UnsupportedFeature, Some("obj.unknown")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("conn.position")));
        assert!(has(ErrorKind::DuplicateName, None));
        assert!(has(ErrorKind::UnknownName, None));
        assert!(has(ErrorKind::ParseError, None));
        assert!(!e.diagnostics.iter().any(
            |d| d.kind == ErrorKind::InvalidModel && d.entity.as_deref() == Some("connection")
        ));
    }

    #[test]
    fn sum_object_and_alias() {
        // y = sum(v1, v2, v3) with v3 merged into v2 by Connection(v2, v3).
        let mut r = base();
        r.variables = vec![
            var("v1", 1.0),
            var("v2", 2.0),
            var("v3", 9.0),
            var("y", 0.0),
        ];
        r.objects = vec!["sum_1 = sum(3)".into()];
        r.connections = vec![
            "v1 = sum_1.x[1]".into(),
            "v2 = sum_1.x[2]".into(),
            "v3 = sum_1.x[3]".into(),
            "y = sum_1.y".into(),
            "v2=v3".into(),
        ];
        assert_eq!(
            connection_aliases(&r),
            vec![("v3".to_string(), "v2".to_string())]
        );
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        // Variables v1, v2, y; the sum row is y - (v1 + v2 + v2) = 0.
        assert_eq!(c.model().variables.len(), 3);
        let res = c.evaluate_constraints(&[1.0, 2.0, 5.0], &[]).unwrap();
        assert_eq!(res.len(), 1);
        assert!((res[0].abs() - 0.0).abs() < 1e-12, "{res:?}");
        let res = c.evaluate_constraints(&[1.0, 2.0, 4.0], &[]).unwrap();
        assert!((res[0].abs() - 1.0).abs() < 1e-12, "{res:?}");
    }

    #[test]
    fn alias_chains_resolve_to_first() {
        let mut r = base();
        r.variables = vec![var("a", 0.0), var("b", 0.0), var("c", 0.0)];
        r.connections = vec!["b=c".into(), "a=b".into()];
        assert_eq!(
            connection_aliases(&r),
            vec![
                ("b".to_string(), "a".to_string()),
                ("c".to_string(), "a".to_string())
            ]
        );
    }

    #[test]
    fn position_connections_parse() {
        use PinAction::*;
        let pin = |name: &str, pos: Option<Pos>, action| Conn::Pin {
            name: name.into(),
            pos,
            action,
        };
        let at = |i: usize, j: usize| Some((PosIdx::At(i), PosIdx::At(j)));
        assert_eq!(
            parse_connection("p1=calculated"),
            pin("p1", None, Calculated)
        );
        assert_eq!(
            parse_connection("p(1).n(1).p1=0.9"),
            pin("p1", at(1, 1), Value(0.9))
        );
        assert_eq!(
            parse_connection("p(1).n(1).p1=fixed"),
            pin("p1", at(1, 1), Fixed)
        );
        assert_eq!(
            parse_connection("p(end).n(end).p1=1.0"),
            pin("p1", Some((PosIdx::End, PosIdx::End)), Value(1.0))
        );
        assert_eq!(parse_connection("x = 3"), pin("x", None, Value(3.0)));
        assert_eq!(
            parse_connection("p2=p(end).n(end).v2"),
            Conn::Tie {
                a: ("p2".into(), None),
                b: ("v2".into(), Some((PosIdx::End, PosIdx::End)))
            }
        );
        assert_eq!(parse_connection("p(x).n(1).v=1"), Conn::Malformed);
        assert_eq!(parse_connection("p(1).n(1).a.b=1"), Conn::Malformed);
    }

    #[test]
    fn horizon_points_follow_gekko_positions() {
        // N = 4 steps, NODES = 3: node 1 of step i is t_{i-1}, node 3 (end) is t_i.
        let hp = |i, j| horizon_point((i, j), 4, 3);
        let (e, at) = (PosIdx::End, PosIdx::At);
        assert_eq!(hp(at(1), at(1)), Ok(HorizonPoint::Grid(0)));
        assert_eq!(hp(at(0), e), Ok(HorizonPoint::Grid(0)));
        assert_eq!(hp(e, e), Ok(HorizonPoint::Grid(4)));
        assert_eq!(hp(at(2), e), Ok(HorizonPoint::Grid(2)));
        assert_eq!(
            hp(at(2), at(2)),
            Ok(HorizonPoint::Interior {
                interval: 2,
                node: 1
            })
        );
        assert!(hp(at(5), e).is_err());
        assert!(hp(at(0), at(1)).is_err());
        assert!(hp(at(1), at(4)).is_err());
        assert_eq!(override_index(None, 5), 0);
        assert_eq!(override_index(Some((e, e)), 5), 4);
        assert_eq!(override_index(Some((at(1), at(1))), 5), 1);
    }

    #[test]
    fn bad_connections_are_reported() {
        let mut r = base();
        let mut p = var("p", 0.0);
        p.class = EntityClass::Param;
        r.variables = vec![var("v1", 0.0), var("y", 0.0)];
        r.parameters = vec![p];
        r.objects = vec!["sum_1 = sum(2)".into()];
        r.connections = vec![
            "v1 = sum_1.x[3]".into(), // index out of range
            "y = sum_2.y".into(),     // unknown object
            "v1=p".into(),            // Var = Param
            "v1=zz".into(),           // unknown name
            "y = sum_1.y".into(),
        ];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        let has = |k: ErrorKind, f: Option<&str>, text: &str| {
            e.diagnostics
                .iter()
                .any(|d| d.kind == k && d.feature.as_deref() == f && d.message.contains(text))
        };
        assert!(has(ErrorKind::InvalidModel, None, "x[3]"));
        assert!(has(ErrorKind::InvalidModel, None, "unknown object 'sum_2'"));
        assert!(has(ErrorKind::UnsupportedFeature, Some("conn.alias"), ""));
        assert!(has(ErrorKind::UnknownName, None, "'zz'"));
        // sum_1.x[1] and x[2] are never bound
        assert!(has(ErrorKind::InvalidModel, None, "sum_1"));
    }

    #[test]
    fn imode_and_arrays() {
        let mut r = base();
        r.global_options
            .insert("IMODE".into(), OptionValue::Int(10));
        let mut v = var("x", 0.0);
        v.value = RawValue::Array(vec![1.0, 2.0]);
        r.variables = vec![v];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.feature.as_deref() == Some("imode.10")));
        r.global_options.insert("IMODE".into(), OptionValue::Int(1));
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
    }

    #[test]
    fn shooting_rejects_interior_node_pins() {
        // shooting-pins.md §7: IMODE 7–9 have no interior nodes; positions are read with the
        // model's NODES (3 here), so node 2 of step 2 is interior and node 1 / end are grid points.
        let mut r = base();
        r.time = Some(vec![0.0, 0.5, 1.0]);
        r.global_options.insert("NODES".into(), OptionValue::Int(3));
        r.variables = vec![var("x", 1.0), var("y", 1.0)];
        r.equations = vec![
            teq(tdt("x"), Rel::Eq, tneg(tid("x"))),
            teq(tid("y"), Rel::Eq, tid("x")),
        ];
        r.connections = vec!["p(2).n(2).x = p(2).n(3).y".into()];
        for mode in [7, 8, 9] {
            r.global_options
                .insert("IMODE".into(), OptionValue::Int(mode));
            let mut diags = Vec::new();
            shooting_pin_check(&r, mode, &mut diags);
            assert_eq!(diags.len(), 1, "IMODE {mode}");
            assert_eq!(diags[0].feature.as_deref(), Some("shooting.interior_pin"));
            assert!(diags[0].message.contains("'x'"), "{}", diags[0].message);
        }
        // Grid points are fine, and IMODE 4–6 keep interior nodes.
        r.connections = vec![
            "p(2).n(1).x = p(2).n(end).y".into(),
            "p(end).n(end).x = 0.5".into(),
        ];
        let mut diags = Vec::new();
        shooting_pin_check(&r, 9, &mut diags);
        assert!(diags.is_empty());
        r.connections = vec!["p(2).n(2).x = 0.5".into()];
        shooting_pin_check(&r, 6, &mut diags);
        assert!(diags.is_empty());
        // `lower` runs the check for IMODE 7.
        r.global_options.insert("IMODE".into(), OptionValue::Int(7));
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.feature.as_deref() == Some("shooting.interior_pin")));
    }

    #[test]
    fn measurements_where_specified() {
        // hw_MHEandMPC.py: `p.u.MEAS = 2.9` on an MV in IMODE 4 replaces its values over the
        // horizon (A-26); in a steady-state mode MEAS is rejected.
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(4));
        r.time = Some(vec![0.0, 0.5]);
        let mut u = var("u", 0.0);
        u.class = EntityClass::MV;
        u.change = RawChange::Unchanged;
        u.options.insert("MEAS".into(), OptionValue::Float(2.9));
        r.parameters = vec![u];
        r.variables = vec![var("y", 0.0)];
        r.equations = vec![teq(tdt("y"), Rel::Eq, tsub(tid("u"), tid("y")))];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let p = m.parameters.iter().next().unwrap();
        assert_eq!(p.1.values, Values::Trajectory(vec![2.9, 2.9]));
        r.global_options.insert("IMODE".into(), OptionValue::Int(3));
        r.time = None;
        r.equations = vec![teq(tid("y"), Rel::Eq, tsub(tid("u"), tid("y")))];
        let e = lower(&r, LowerPurpose::Solve).unwrap_err();
        let d = &e.diagnostics[0];
        assert_eq!(d.feature.as_deref(), Some("mv.meas"));
        assert_eq!(d.entity.as_deref(), Some("parameter u"));
    }

    #[test]
    fn cycle_window_moves_node_slots_and_holds_data_in_the_new_interval() {
        // NODES = 3 (m = 2), 3 grid points: nodes t_0, t_1.1, t_1, t_2.1, t_2 (A-27).
        let nan = f64::NAN;
        let st = RawWindow {
            measurements: vec![1.0, nan, 2.0, nan, nan],
            prior: vec![1.0, nan, 2.0, nan, nan],
            solution: vec![10.0, 11.0, 12.0, 13.0, 14.0],
        };
        let (w, p) = cycle_window(&st, 1, 2);
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
        };
        // Moved by one interval (old t_2, without data, is now t_1, so no prior there); the new
        // interior node copies t_1, the new t_2 repeats the last measurement (none) and takes
        // the solution at old t_2 as its prior.
        assert!(same(&w, &[2.0, nan, nan, nan, nan]), "{w:?}");
        assert!(same(&p, &[12.0, nan, nan, nan, 14.0]), "{p:?}");
        // TIME_SHIFT = 0: nothing moves; priors become the solution where data existed.
        let (w0, p0) = cycle_window(&st, 0, 2);
        assert!(same(&w0, &st.measurements));
        assert!(same(&p0, &[10.0, nan, 12.0, nan, nan]), "{p0:?}");
    }

    // ---- coverage tests: model checks, connections, objects, entities -------------------------

    fn dynamic(imode: i64) -> RawModel {
        let mut r = base();
        r.global_options
            .insert("IMODE".into(), OptionValue::Int(imode));
        r.time = Some(vec![0.0, 0.5, 1.0]);
        r
    }

    fn set_class(mut e: RawEntity, class: EntityClass) -> RawEntity {
        e.class = class;
        e
    }

    fn has(e: &ModelError, k: ErrorKind, f: Option<&str>, text: &str) -> bool {
        e.diagnostics
            .iter()
            .any(|d| d.kind == k && d.feature.as_deref() == f && d.message.contains(text))
    }

    fn has_entity(e: &ModelError, k: ErrorKind, entity: &str, text: &str) -> bool {
        e.diagnostics
            .iter()
            .any(|d| d.kind == k && d.entity.as_deref() == Some(entity) && d.message.contains(text))
    }

    fn lowered_err(r: &RawModel) -> ModelError {
        lower(r, LowerPurpose::Solve).unwrap_err()
    }

    #[test]
    fn connection_strings_that_gekko_never_emits_are_malformed() {
        assert_eq!(parse_connection("x"), Conn::Malformed);
        // position on the left, the right side is neither a value nor a (positioned) name
        assert_eq!(parse_connection("p(1).n(1).x = a-b"), Conn::Malformed);
        // an object attribute with an identifier that is not a name
        assert_eq!(parse_connection("v = 1o.x"), Conn::Malformed);
        // a value assigned to something that is not a name
        assert_eq!(parse_connection("a b = 3"), Conn::Malformed);
        assert_eq!(parse_connection("a = b+c"), Conn::Malformed);
    }

    #[test]
    fn malformed_connection_is_reported_by_lower() {
        let mut r = base();
        r.variables = vec![var("a", 0.0)];
        r.connections = vec!["a = b+c".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "connection",
            "unrecognized connection string"
        ));
    }

    #[test]
    fn overrides_fill_and_replace_horizon_values() {
        let mut e = var("x", 0.0);
        e.value = RawValue::Array(vec![5.0]);
        // a one-element array is broadcast over the horizon, then the position is overwritten
        assert_eq!(
            with_overrides(&e, &[(0, 9.0)], true, 3).value,
            RawValue::Array(vec![9.0, 5.0, 5.0])
        );
        e.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        assert_eq!(
            with_overrides(&e, &[(1, 9.0)], true, 3).value,
            RawValue::Array(vec![1.0, 9.0, 3.0])
        );
        // an index past the array is ignored
        assert_eq!(
            with_overrides(&e, &[(7, 9.0)], true, 3).value,
            RawValue::Array(vec![1.0, 2.0, 3.0])
        );
        // a symbolic value is returned as it was
        e.value = RawValue::Symbolic(texpr(tid("x")));
        assert_eq!(with_overrides(&e, &[(0, 9.0)], true, 3), e);
    }

    #[test]
    fn position_connection_overwrites_one_time_point() {
        // gekko.py `Connection(x, 9.0, pos1=(end, end))` writes the last csv row.
        let mut r = dynamic(4);
        let mut x = var("x", 0.0);
        x.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        r.variables = vec![x];
        r.connections = vec!["p(1).n(end).x = 9.0".into()];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let (_, v) = m.variables.iter().next().unwrap();
        assert_eq!(v.initial, Values::Trajectory(vec![1.0, 9.0, 3.0]));
    }

    #[test]
    fn schema_version_mismatch_is_an_invalid_model() {
        let mut r = base();
        r.schema_version = "raw-gekko/9".into();
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(e.diagnostics[0].message.contains("is not 'raw-gekko/"));
        assert!(e.diagnostics[0].message.contains("raw-gekko/9"));
    }

    #[test]
    fn compounds_are_rejected() {
        let mut r = base();
        r.compounds = vec!["water".into()];
        let e = lowered_err(&r);
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("model.compounds"),
            "chemical compounds are not supported"
        ));
    }

    #[test]
    fn dynamic_modes_need_two_time_points() {
        for imode in [4, 5, 6, 7] {
            let mut r = dynamic(imode);
            r.time = None;
            let e = lowered_err(&r);
            assert!(
                has_entity(
                    &e,
                    ErrorKind::InvalidModel,
                    "m.time",
                    &format!(
                        "IMODE={} needs m.time with at least 2 points, got 0",
                        if imode == 7 { 4 } else { imode }
                    )
                ),
                "IMODE {imode}: {:?}",
                e.diagnostics
            );
        }
        let mut r = dynamic(4);
        r.time = Some(vec![0.0]);
        assert!(has_entity(
            &lowered_err(&r),
            ErrorKind::InvalidModel,
            "m.time",
            "got 1"
        ));
    }

    /// Lower `r` with one object and one connection and return the diagnostics.
    fn object_port_error(imode: i64, object: &str, conn: &str, vars: &[&str]) -> ModelError {
        let mut r = dynamic(imode);
        r.variables = vars.iter().map(|n| var(n, 0.0)).collect();
        r.objects = vec![object.into()];
        r.connections = vec![conn.into()];
        lowered_err(&r)
    }

    #[test]
    fn object_ports_outside_the_documented_forms_are_rejected() {
        let cases: [(&str, &str, &str); 11] = [
            (
                "ss = lti",
                "a = ss.w[1]",
                "state-space objects are connected only as",
            ),
            (
                "ss = lti",
                "a = ss.x",
                "state-space objects are connected only as",
            ),
            (
                "sg = sign",
                "a = sg.z",
                "sign objects are connected only as 'v = sg.x' or 'v = sg.y'",
            ),
            (
                "ax = axb",
                "a = ax.y",
                "axb objects are connected only as 'v = ax.x[i]'",
            ),
            (
                "q = qobj",
                "a = q.y",
                "qobj objects are connected only as 'v = q.x[i]'",
            ),
            (
                "ar = arx",
                "a = ar.z",
                "arx objects are connected only as 'v = ar.u[i]' or 'v = ar.y[i]'",
            ),
            (
                "ar = arx",
                "a = ar.u[x]",
                "arx objects are connected only as",
            ),
            (
                "mx = max",
                "a = mx.z",
                "max objects are connected only as 'v = mx.x[1]', 'v = mx.x[2]', 'v = mx.y'",
            ),
            (
                "cs = cspline",
                "a = cs.q",
                "cspline objects are connected only as 'v = cs.x_data', 'v = cs.y_data'",
            ),
            (
                "pw = pwl",
                "a = pw.q",
                "pwl objects are connected only as 'v = pw.x', 'v = pw.y'",
            ),
            (
                "per = periodic",
                "a = per.y",
                "periodic objects are connected only as 'v = per.x'",
            ),
        ];
        for (object, conn, text) in cases {
            let e = object_port_error(4, object, conn, &["a"]);
            assert!(
                has_entity(&e, ErrorKind::InvalidModel, "connection", text),
                "{conn}: {:?}",
                e.diagnostics
            );
        }
        // the other port tables name their own object kind
        let e = object_port_error(4, "bs = bspline", "a = bs.q", &["a"]);
        assert!(has(
            &e,
            ErrorKind::InvalidModel,
            None,
            "bspline objects are connected only as"
        ));
        let e = object_port_error(3, "vs = vsum", "a = vs.z", &["a"]);
        assert!(has(
            &e,
            ErrorKind::InvalidModel,
            None,
            "vsum objects are connected only as"
        ));
        let e = object_port_error(3, "mn = min", "a = mn.z", &["a"]);
        assert!(has(
            &e,
            ErrorKind::InvalidModel,
            None,
            "min objects are connected only as"
        ));
        let e = object_port_error(3, "ab = abs", "a = ab.z", &["a"]);
        assert!(has(
            &e,
            ErrorKind::InvalidModel,
            None,
            "abs objects are connected only as"
        ));
    }

    #[test]
    fn sum_object_connection_errors() {
        let mut r = base();
        r.variables = vec![var("v1", 1.0), var("y", 0.0)];
        r.objects = vec!["sum_1 = sum(1)".into()];
        // a connection that is not 'v = sum.attr'
        r.connections = vec!["sum_1.y = 0".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "connection",
            "sum objects are connected only as 'v = sum_k.x[i]' or 'v = sum_k.y'"
        ));
        // a name that is not defined
        r.connections = vec!["zz = sum_1.y".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnknownName,
            "connection",
            "connection refers to unknown variable 'zz'"
        ));
        // an attribute that is neither y nor x[i]
        r.connections = vec!["v1 = sum_1.q".into()];
        let e = lowered_err(&r);
        assert!(has(
            &e,
            ErrorKind::InvalidModel,
            None,
            "sum object 'sum_1' has no attribute 'q'"
        ));
        // a connection naming two objects skips the per-object dispatch
        r.objects = vec!["sum_1 = sum(1)".into(), "sum_2 = sum(1)".into()];
        r.connections = vec!["sum_1.y = sum_2.x[1]".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "connection",
            "sum objects are connected only as"
        ));
    }

    #[test]
    fn constant_expression_that_does_not_fold_is_rejected() {
        let mut r = base();
        r.constants = vec![RawConst {
            name: "k".into(),
            value: f64::NAN,
            // 1/0 is not folded (a non-finite result stays an expression node)
            expr: Some(texpr(tdiv(tn(1.0), tn(0.0)))),
        }];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "constant k",
            "a constant's value must be a number or an expression of earlier constants"
        ));
    }

    #[test]
    fn inverted_variable_bounds_are_rejected() {
        let mut r = base();
        let mut x = var("x", 1.5);
        x.lower = Some(2.0);
        x.upper = Some(1.0);
        r.variables = vec![x];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "variable x",
            "lower bound 2 exceeds upper bound 1"
        ));
    }

    #[test]
    fn inverted_bounds_of_a_decision_parameter_are_rejected() {
        let mut r = base();
        let mut p = set_class(var("p", 1.5), EntityClass::FV);
        p.lower = Some(2.0);
        p.upper = Some(1.0);
        p.options.insert("STATUS".into(), OptionValue::Int(1));
        r.parameters = vec![p];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "parameter p",
            "lower bound 2 exceeds upper bound 1"
        ));
    }

    #[test]
    fn integer_fv_decision_in_imode_3_is_an_integer_variable() {
        let mut r = base();
        let mut p = set_class(var("p", 1.0), EntityClass::FV);
        p.integer = true;
        p.options.insert("STATUS".into(), OptionValue::Int(1));
        r.parameters = vec![p];
        r.variables = vec![var("y", 0.0)];
        r.equations = vec![teq(tid("y"), Rel::Eq, tid("p"))];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.integers.len(), 1);
        let PinTarget::Variable(id) = m.integers[0] else {
            panic!("expected an integer variable, got {:?}", m.integers[0]);
        };
        assert_eq!(m.variables[id].name, "p");
    }

    #[test]
    fn free_parameter_with_array_values_is_a_variable_with_a_trajectory() {
        let mut r = dynamic(4);
        let mut p = set_class(var("p", 0.0), EntityClass::Param);
        p.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        r.parameters = vec![p];
        r.connections = vec!["p=calculated".into()];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let (_, v) = m.variables.iter().find(|(_, v)| v.name == "p").unwrap();
        assert_eq!(v.initial, Values::Trajectory(vec![1.0, 2.0, 3.0]));
    }

    #[test]
    fn imode_5_fixed_mv_move_cost_is_an_objective_constant() {
        // IMODE 5, MV with STATUS unset: its trajectory is data, but the move cost
        // DCOST * (|du| + slope * |du|) of the fixed values still enters the objective.
        // du = [1, 2]; norm 1: 1.0 * 1 + 1.1 * 2 = 3.2 (MV_DCOST_SLOPE default 0.1).
        let make = |dcost: f64, ev_type: Option<i64>| {
            let mut r = dynamic(5);
            let mut u = set_class(var("u", 0.0), EntityClass::MV);
            u.value = RawValue::Array(vec![0.0, 1.0, 3.0]);
            u.options.insert("DCOST".into(), OptionValue::Float(dcost));
            r.parameters = vec![u];
            if let Some(t) = ev_type {
                r.global_options
                    .insert("EV_TYPE".into(), OptionValue::Int(t));
            }
            lower(&r, LowerPurpose::Solve).unwrap()
        };
        let m = make(1.0, None);
        assert_eq!(m.objective_constants.len(), 1);
        let c = &m.objective_constants[0];
        assert!((c.0 - 3.2).abs() < 1e-12, "{}", c.0);
        // squared norm: 1.0 * 1 + 1.1 * 4 = 5.4
        let m = make(1.0, Some(2));
        assert!((m.objective_constants[0].0 - 5.4).abs() < 1e-12);
        // zero cost: nothing is added
        assert!(make(0.0, None).objective_constants.is_empty());
    }

    #[test]
    fn cv_measurements_need_one_value_per_data_row_or_time_point() {
        // IMODE 2: the arrays set the number of data rows (4), the CV has 3 values.
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(2));
        let mut y = set_class(var("y", 0.0), EntityClass::CV);
        y.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        y.options.insert("FSTATUS".into(), OptionValue::Int(1));
        let mut z = var("z", 0.0);
        z.value = RawValue::Array(vec![1.0, 2.0, 3.0, 4.0]);
        r.variables = vec![y.clone(), z];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "variable y",
            "the measurements of a CV need one value per data row"
        ));
        // IMODE 5: one value per time point
        let mut r = dynamic(5);
        y.value = RawValue::Array(vec![1.0, 2.0]);
        r.variables = vec![y];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "variable y",
            "need one value per time point"
        ));
    }

    #[test]
    fn connections_naming_the_wrong_kind_of_name() {
        let mut r = base();
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 1.0,
            expr: None,
        }];
        r.variables = vec![var("x", 0.0)];
        r.connections = vec!["k = 3.0".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "connection",
            "'k' is not a parameter or variable"
        ));
        r.connections = vec!["zz = 1.0".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnknownName,
            "connection",
            "connection refers to unknown variable 'zz'"
        ));
    }

    #[test]
    fn positions_outside_the_horizon_are_rejected() {
        let mut r = dynamic(4);
        r.variables = vec![var("x", 0.0)];
        r.connections = vec!["p(9).n(end).x = 1.0".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "connection",
            "'x': step 9 is past the last step of the horizon (2)"
        ));
        r.connections = vec!["p(1).n(5).x = 1.0".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "connection",
            "'x': node 5 is outside 1..=2 (NODES)"
        ));
    }

    #[test]
    fn position_connections_are_rejected_in_imode_2() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(2));
        r.variables = vec![var("x", 0.0)];
        r.connections = vec!["x = 1.0".into()];
        let e = lowered_err(&r);
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("conn.imode2"),
            "not supported in IMODE 2"
        ));
    }

    #[test]
    fn tie_to_a_position_needs_an_fv_without_position() {
        let mut r = dynamic(4);
        r.variables = vec![var("a", 0.0), var("b", 0.0)];
        r.connections = vec!["a = p(end).n(end).b".into()];
        let e = lowered_err(&r);
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("conn.position"),
            "only an FV can be"
        ));
    }

    #[test]
    fn periodic_object_needs_exactly_one_connected_entity() {
        let mut r = dynamic(4);
        r.variables = vec![var("x", 0.0)];
        r.objects = vec!["per = periodic".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object per",
            "must be connected to exactly one parameter or variable, found 0"
        ));
        // a connected name that is not a variable or parameter counts as no target
        r.connections = vec!["zz = per.x".into()];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object per",
            "found 1"
        ));
    }

    #[test]
    fn unknown_names_and_syntax_errors_in_intermediates_and_objectives() {
        let mut r = base();
        r.variables = vec![var("x", 1.0)];
        r.intermediates = vec![RawIntermediate {
            name: "i0".into(),
            expr: texpr(tadd(tid("zz"), tn(1.0))),
        }];
        let e = lowered_err(&r);
        assert!(has(&e, ErrorKind::UnknownName, None, "unknown name 'zz'"));
        r.intermediates[0].expr = texpr(trel(Rel::Eq, tid("x"), tn(1.0)));
        let e = lowered_err(&r);
        assert!(has_entity(&e, ErrorKind::ParseError, "intermediate i0", ""));
        r.intermediates.clear();
        r.objectives = vec![tobj(ObjSense::Minimize, tid("zz"))];
        assert!(lowered_err(&r)
            .diagnostics
            .iter()
            .any(|d| d.kind == ErrorKind::UnknownName));
        r.objectives = vec![tobj(ObjSense::Minimize, trel(Rel::Eq, tid("x"), tn(1.0)))];
        assert!(has_entity(
            &lowered_err(&r),
            ErrorKind::ParseError,
            "objective 1",
            ""
        ));
    }

    /// A model with the given objects, their files and connections over scalar variables.
    fn object_model(
        imode: i64,
        objects: &[&str],
        files: &[(&str, &str)],
        conns: &[&str],
        vars: &[&str],
    ) -> RawModel {
        let mut r = dynamic(imode);
        if imode == 3 {
            r.time = None;
        }
        r.variables = vars.iter().map(|n| var(n, 0.0)).collect();
        r.objects = objects.iter().map(|s| s.to_string()).collect();
        r.connections = conns.iter().map(|s| s.to_string()).collect();
        for (f, t) in files {
            r.object_files.insert(f.to_string(), t.to_string());
        }
        r
    }

    const SS_FILES: [(&str, &str); 4] = [
        ("ss.txt", "dense, continuous\n1\n1\n1"),
        ("ss.a.txt", "-1"),
        ("ss.b.txt", "1"),
        ("ss.c.txt", "1"),
    ];
    const SS_CONNS: [&str; 3] = ["xs = ss.x[1]", "u1 = ss.u[1]", "y1 = ss.y[1]"];

    fn ss_model(files: &[(&str, &str)], conns: &[&str]) -> RawModel {
        object_model(4, &["ss = lti"], files, conns, &["xs", "u1", "y1"])
    }

    #[test]
    fn state_space_valid_model_has_state_and_output_rows() {
        let r = ss_model(&SS_FILES, &SS_CONNS);
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        // x' = -x + u and y = x
        assert_eq!(m.constraints.len(), 2);
    }

    #[test]
    fn state_space_input_may_be_a_constant() {
        let mut r = ss_model(&SS_FILES, &["xs = ss.x[1]", "k = ss.u[1]", "y1 = ss.y[1]"]);
        r.variables.retain(|v| v.name != "u1");
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 2.0,
            expr: None,
        }];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.constraints.len(), 2);
    }

    #[test]
    fn state_space_object_errors() {
        let with = |idx: usize, text: &'static str| {
            let mut f = SS_FILES;
            f[idx].1 = text;
            f
        };
        let err = |files: &[(&str, &str)], conns: &[&str]| lowered_err(&ss_model(files, conns));
        let e = err(&with(0, "dense, discrete\n1\n1\n1"), &SS_CONNS);
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("obj.state_space"),
            "discrete state-space objects"
        ));
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "object ss",
            "discrete"
        ));
        // no header file at all
        let e = err(&SS_FILES[1..], &SS_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "the matrices of state-space object 'ss' were not captured (ss.txt is missing)"
        ));
        // two sizes instead of three
        let e = err(&with(0, "dense, continuous\n1\n1"), &SS_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "ss.txt: expected the numbers of inputs, states and outputs"
        ));
        // a dense matrix with the wrong number of values
        let e = err(&with(1, "1 2 3"), &SS_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "ss.a.txt: expected 1x1 values, got 3"
        ));
        // sparse matrices: not triples, and an entry outside the matrix
        let mut f = with(0, "sparse, continuous\n1\n1\n1");
        f[1].1 = "1 1";
        let e = err(&f, &SS_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "sparse entries are 'row col value' triples"
        ));
        f[1].1 = "3 1 5.0";
        let e = err(&f, &SS_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "ss.a.txt: entry (3, 1) is outside 1x1"
        ));
        // a port out of range, and a port connected twice
        let e = err(&SS_FILES, &["xa = ss.x[5]", "u1 = ss.u[1]", "y1 = ss.y[1]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "port x[5] is out of range 1..=1 or connected twice"
        ));
        // y connected to a parameter, and a missing x connection
        let e = err(&SS_FILES, &["xs = ss.x[1]", "u1 = ss.u[1]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "state-space object 'ss' needs every x[i] connected"
        ));
        let e = err(&SS_FILES, &["u1 = ss.u[1]", "y1 = ss.y[1]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "state-space object 'ss' needs every x[i] connected"
        ));
        let mut r = ss_model(&SS_FILES, &SS_CONNS);
        r.variables.retain(|v| v.name != "y1");
        r.parameters = vec![set_class(var("y1", 0.0), EntityClass::Param)];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "needs every x[i] connected to a variable"
        ));
    }

    fn sign_model(conns: &[&str]) -> RawModel {
        let mut r = object_model(3, &["sg = sign"], &[], conns, &["y", "x"]);
        r.parameters = vec![set_class(var("p", 0.5), EntityClass::Param)];
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 0.25,
            expr: None,
        }];
        r.intermediates = vec![RawIntermediate {
            name: "i0".into(),
            expr: texpr(tmul(tid("x"), tn(2.0))),
        }];
        r
    }

    #[test]
    fn sign_object_needs_one_x_and_one_y() {
        for conns in [&["y = sg.y"][..], &["x = sg.x"][..], &[][..]] {
            let e = lowered_err(&sign_model(conns));
            assert!(
                has_entity(
                    &e,
                    ErrorKind::InvalidModel,
                    "object sg",
                    "sign object 'sg' needs exactly one x (parameter or variable) and one y (variable)"
                ),
                "{conns:?}"
            );
        }
    }

    #[test]
    fn sign_object_accepts_parameter_constant_and_intermediate_x() {
        for x in ["p", "k", "i0", "x"] {
            let conn = format!("{x} = sg.x");
            let m = lower(&sign_model(&[&conn, "y = sg.y"]), LowerPurpose::Solve)
                .unwrap_or_else(|e| panic!("{x}: {:?}", e.diagnostics));
            let names: Vec<&str> = m.variables.iter().map(|(_, v)| v.name.as_str()).collect();
            assert!(
                names.contains(&"sg.s_a") && names.contains(&"sg.s_b"),
                "{x}"
            );
            // x = s_b - s_a: one equation, and one objective s_a(1+y) + s_b(1-y)
            assert_eq!(m.constraints.len(), 1, "{x}");
            assert_eq!(m.objectives.len(), 1, "{x}");
        }
    }

    const CS: &str = "x_data,y_data\n0,0\n1,1\n2,4\n3,9";
    const PW: &str = "0,0\n1,2\n2,2";

    fn table_residual(r: &RawModel, x: &[f64]) -> Vec<f64> {
        let m = lower(r, LowerPurpose::Solve).unwrap();
        CompiledModel::new(m)
            .unwrap()
            .evaluate_constraints(x, &[])
            .unwrap()
    }

    #[test]
    fn natural_cspline_interpolates_its_knots() {
        // Natural cubic spline through (0,0),(1,1),(2,4),(3,9): at a knot the residual
        // y - S(x) is y - y_knot.
        let r = object_model(
            3,
            &["cs = cspline"],
            &[("cs.csv", CS)],
            &["px = cs.x_data", "py = cs.y_data"],
            &["px", "py"],
        );
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.tables.len(), 1);
        let res = table_residual(&r, &[2.0, 4.0]);
        assert!(res[0].abs() < 1e-10, "{res:?}");
        let res = table_residual(&r, &[2.0, 5.0]);
        assert!((res[0] - 1.0).abs() < 1e-10, "{res:?}");
    }

    #[test]
    fn spline_inputs_may_be_constants_or_intermediates() {
        // constant input: the table is applied to the folded number
        let mut r = object_model(
            3,
            &["cs = cspline"],
            &[("cs.csv", CS)],
            &["k = cs.x_data", "py = cs.y_data"],
            &["py"],
        );
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 2.0,
            expr: None,
        }];
        let res = table_residual(&r, &[4.0]);
        assert!(res[0].abs() < 1e-10, "{res:?}");
        // intermediate input i0 = 2*px
        let mut r = object_model(
            3,
            &["cs = cspline"],
            &[("cs.csv", CS)],
            &["i0 = cs.x_data", "py = cs.y_data"],
            &["px", "py"],
        );
        r.intermediates = vec![RawIntermediate {
            name: "i0".into(),
            expr: texpr(tmul(tid("px"), tn(2.0))),
        }];
        let res = table_residual(&r, &[1.0, 4.0]);
        assert!(res[0].abs() < 1e-10, "{res:?}");
        // pwl with a constant input: no segment variables
        let mut r = object_model(
            3,
            &["pw = pwl"],
            &[("pw.txt", PW)],
            &["k = pw.x", "py = pw.y"],
            &["py"],
        );
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 0.5,
            expr: None,
        }];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.tables.len(), 1);
        assert!(m.variables.iter().all(|(_, v)| v.name != "pw.u1"));
        // a fixed parameter input behaves like a constant
        let mut r = object_model(
            3,
            &["pw = pwl"],
            &[("pw.txt", PW)],
            &["p = pw.x", "py = pw.y"],
            &["py"],
        );
        r.parameters = vec![set_class(var("p", 0.5), EntityClass::Param)];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.tables.len(), 1);
        assert!(m.variables.iter().all(|(_, v)| v.name != "pw.u1"));
    }

    #[test]
    fn pwl_with_a_free_input_uses_segments_and_complementarity() {
        // Data (0,0),(1,2),(2,2): K = 2 segments of length 1 with slopes 2 and 0.
        let mut r = object_model(
            3,
            &["pw = pwl"],
            &[("pw.txt", PW)],
            &["px = pw.x", "py = pw.y"],
            &["px", "py"],
        );
        r.variables[0].value = RawValue::Scalar(0.5);
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert!(m.tables.is_empty());
        assert_eq!(m.complementarity.len(), 1);
        let get = |n: &str| {
            m.variables
                .iter()
                .find(|(_, v)| v.name == n)
                .unwrap_or_else(|| panic!("no variable {n}"))
                .1
        };
        // u1 = 0.5 (ordered decomposition of x0 = 0.5), u2 = clamp(-0.5) = 0
        assert_eq!(get("pw.u1").initial, Values::Scalar(0.5));
        assert_eq!(get("pw.u2").initial, Values::Scalar(0.0));
        assert_eq!(get("pw.w1").initial, Values::Scalar(0.0));
        assert_eq!(
            (get("pw.u1").lower, get("pw.u1").upper),
            (f64::NEG_INFINITY, 1.0)
        );
        assert_eq!(
            (get("pw.u2").lower, get("pw.u2").upper),
            (0.0, f64::INFINITY)
        );
        // x = 0 + 1*u1 + 1*u2 and y = 0 + 2*u1 + 0*u2: at x = 0.5, y = 1 both rows vanish
        let c = CompiledModel::new(m).unwrap();
        let res = c
            .evaluate_constraints(&[0.5, 1.0, 0.5, 0.0, 0.0], &[])
            .unwrap();
        assert!(res[0].abs() < 1e-12 && res[1].abs() < 1e-12, "{res:?}");
    }

    #[test]
    fn pwl_segments_in_a_dynamic_model_have_trajectories() {
        let mut r = object_model(
            4,
            &["pw = pwl"],
            &[("pw.txt", PW)],
            &["px = pw.x", "py = pw.y"],
            &["px", "py"],
        );
        r.variables[0].value = RawValue::Array(vec![1.5, 1.5, 1.5]);
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let get = |n: &str| {
            m.variables
                .iter()
                .find(|(_, v)| v.name == n)
                .unwrap_or_else(|| panic!("no variable {n}"))
                .1
        };
        // x0 = 1.5: u1 = min(1.5, 1) = 1, u2 = 0.5; w1 = (1 - 1) * 0.5 = 0
        assert_eq!(get("pw.u1").initial, Values::Trajectory(vec![1.0; 3]));
        assert_eq!(get("pw.u2").initial, Values::Trajectory(vec![0.5; 3]));
        assert_eq!(get("pw.w1").initial, Values::Trajectory(vec![0.0; 3]));
    }

    #[test]
    fn pwl_decision_parameter_and_intermediate_inputs_are_free() {
        // an FV decision in IMODE 6 is free: its first value starts the segments
        let mut r = object_model(
            6,
            &["pw = pwl"],
            &[("pw.txt", PW)],
            &["p = pw.x", "py = pw.y"],
            &["py"],
        );
        let mut p = set_class(var("p", 0.5), EntityClass::FV);
        p.options.insert("STATUS".into(), OptionValue::Int(1));
        r.parameters = vec![p];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert!(m.tables.is_empty());
        assert_eq!(m.complementarity.len(), 1);
        let (_, u1) = m.variables.iter().find(|(_, v)| v.name == "pw.u1").unwrap();
        assert_eq!(first_value(&u1.initial), 0.5);
        // an intermediate input is free and starts at the first data point
        let mut r = object_model(
            3,
            &["pw = pwl"],
            &[("pw.txt", PW)],
            &["i0 = pw.x", "py = pw.y"],
            &["px", "py"],
        );
        r.intermediates = vec![RawIntermediate {
            name: "i0".into(),
            expr: texpr(tmul(tid("px"), tn(2.0))),
        }];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert!(m.tables.is_empty());
        let (_, u1) = m.variables.iter().find(|(_, v)| v.name == "pw.u1").unwrap();
        assert_eq!(u1.initial, Values::Scalar(0.0));
    }

    #[test]
    fn two_point_pwl_is_linear_without_complementarity() {
        let mut r = object_model(
            3,
            &["pw = pwl"],
            &[("pw.txt", "0,0\n2,4")],
            &["px = pw.x", "py = pw.y"],
            &["px", "py"],
        );
        r.variables[0].value = RawValue::Scalar(1.0);
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert!(m.complementarity.is_empty());
        let (_, u1) = m.variables.iter().find(|(_, v)| v.name == "pw.u1").unwrap();
        assert_eq!(u1.initial, Values::Scalar(0.5));
        assert_eq!((u1.lower, u1.upper), (f64::NEG_INFINITY, f64::INFINITY));
    }

    #[test]
    fn spline_object_errors() {
        let conns_cs = ["px = cs.x_data", "py = cs.y_data"];
        let conns_pw = ["px = pw.x", "py = pw.y"];
        let mk = |obj: &str, files: &[(&str, &str)], conns: &[&str]| {
            lowered_err(&object_model(3, &[obj], files, conns, &["px", "py"]))
        };
        let e = mk("cs = cspline", &[], &conns_cs);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object cs",
            "the data of cspline object 'cs' were not captured (cs.csv is missing)"
        ));
        let e = mk("pw = pwl", &[], &conns_pw);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object pw",
            "the data of pwl object 'pw' were not captured (pw.txt is missing)"
        ));
        // port bindings
        let e = mk("pw = pwl", &[("pw.txt", PW)], &["px = pw.x"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object pw",
            "pwl object 'pw' needs exactly one parameter or variable on each of x and one variable on y"
        ));
        let e = mk(
            "pw = pwl",
            &[("pw.txt", PW)],
            &["px = pw.x", "px = pw.x", "py = pw.y"],
        );
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object pw",
            "needs exactly one parameter or variable"
        ));
        // table construction and parsing
        let e = mk(
            "cs = cspline",
            &[("cs.csv", "x_data,y_data\n0,0")],
            &conns_cs,
        );
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object cs",
            "at least 2"
        ));
        let e = mk("pw = pwl", &[("pw.txt", "0,0\n0,1")], &conns_pw);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object pw",
            "strictly increasing"
        ));
        let e = mk("pw = pwl", &[("pw.txt", "1,2,3")], &conns_pw);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object pw",
            "pw.txt: expected 'x,y' per line, got '1,2,3'"
        ));
        let e = mk("cs = cspline", &[("cs.csv", "a,b\n0,0\n1,1")], &conns_cs);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object cs",
            "cs.csv: expected the header 'x_data,y_data'"
        ));
    }

    const BS_CONNS: [&str; 3] = ["px = bs.x", "py = bs.y", "pz = bs.z"];

    fn bs_model(files: &[(&str, &str)]) -> RawModel {
        object_model(3, &["bs = bspline"], files, &BS_CONNS, &["px", "py", "pz"])
    }

    #[test]
    fn bspline_info_and_data_errors() {
        let e = lowered_err(&bs_model(&[
            ("bs_info.csv", "0,3,0.0"),
            ("bs_tx.csv", "0"),
            ("bs_ty.csv", "0"),
            ("bs_c.csv", "0"),
        ]));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object bs",
            "bs_info.csv: expected an integer degree in x"
        ));
        let grid = |info: &'static str, x: &'static str| {
            lowered_err(&bs_model(&[
                ("bs_info.csv", info),
                ("bs_x.csv", x),
                ("bs_y.csv", "0,1,2"),
                ("bs_z.csv", "0,1,2,1,2,3,2,3,4"),
            ]))
        };
        let e = grid("1,1", "0,1,2");
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object bs",
            "bs_info.csv: expected the smoothing factor sf"
        ));
        // a grid that is too small is reported with the object feature
        let e = grid("1,1,0.0", "0");
        assert!(
            e.diagnostics
                .iter()
                .any(|d| d.feature.as_deref() == Some("obj.bspline")),
            "{:?}",
            e.diagnostics
        );
    }

    #[test]
    fn bspline_data_true_interpolates_a_plane() {
        // z = x + y on a 3 x 3 grid, degree 1 and no smoothing: the spline reproduces the plane.
        let r = bs_model(&[
            ("bs_info.csv", "1,1,0.0"),
            ("bs_x.csv", "0,1,2"),
            ("bs_y.csv", "0,1,2"),
            ("bs_z.csv", "0,1,2,1,2,3,2,3,4"),
        ]);
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.tables.len(), 1);
        let res = table_residual(&r, &[0.5, 1.5, 2.0]);
        assert!(res[0].abs() < 1e-8, "{res:?}");
    }

    const ARX_FILES: [(&str, &str); 4] = [
        ("ar.txt", "1\n1\n1\n1"),
        ("ar.alpha.txt", "0.5"),
        ("ar.beta.txt", "0.2"),
        ("ar.gamma.txt", "0"),
    ];
    const ARX_CONNS: [&str; 2] = ["u1 = ar.u[1]", "y1 = ar.y[1]"];

    fn arx_files(over: &[(&str, &str)]) -> Vec<(String, String)> {
        let mut f: Vec<(String, String)> = ARX_FILES
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        for (k, v) in over {
            match f.iter_mut().find(|(n, _)| n == k) {
                Some(slot) => slot.1 = v.to_string(),
                None => f.push((k.to_string(), v.to_string())),
            }
        }
        f
    }

    fn arx_error(over: &[(&str, &str)], conns: &[&str]) -> ModelError {
        let files = arx_files(over);
        let files: Vec<(&str, &str)> = files
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        lowered_err(&object_model(
            4,
            &["ar = arx"],
            &files,
            conns,
            &["u1", "y1"],
        ))
    }

    #[test]
    fn arx_object_data_errors() {
        let obj = "object ar";
        let e = lowered_err(&object_model(
            4,
            &["ar = arx"],
            &[],
            &ARX_CONNS,
            &["u1", "y1"],
        ));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "the data of arx object 'ar' were not captured (ar.txt is missing)"
        ));
        let e = arx_error(&[("ar.alpha.txt", "abc")], &ARX_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "ar.alpha.txt: 'abc' is not a finite number"
        ));
        let e = arx_error(&[("ar.txt", "1\n1\n1")], &ARX_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "expected 4 sizes (nu, ny, nb, na), got 3"
        ));
        let e = arx_error(&[("ar.txt", "0\n1\n1\n1")], &ARX_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "an arx model needs at least one input and one output"
        ));
        let e = arx_error(&[("ar.txt", "1\n1\n1\n2")], &ARX_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "ar.alpha.txt: expected 2 rows of 1 numbers"
        ));
        let e = arx_error(&[("ar.txt", "1\n1\n2\n1")], &ARX_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "ar.beta.txt: expected 2 rows of 1 numbers"
        ));
        let e = arx_error(&[("ar.gamma.txt", "1,2")], &ARX_CONNS);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "ar.gamma.txt: expected 1 numbers, got 2"
        ));
    }

    #[test]
    fn arx_empty_gamma_file_means_zero_constant() {
        let files = arx_files(&[("ar.gamma.txt", "")]);
        let files: Vec<(&str, &str)> = files
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let r = object_model(4, &["ar = arx"], &files, &ARX_CONNS, &["u1", "y1"]);
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.recurrences.len(), 1);
        assert_eq!(m.recurrences[0].constant, 0.0);
    }

    #[test]
    fn arx_port_errors() {
        let obj = "object ar";
        let e = arx_error(&[], &["u1 = ar.u[1]", "y3 = ar.y[3]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "port y[3] is out of range 1..=1 or connected twice"
        ));
        // the out-of-range port is the only report of this object
        assert!(!has(
            &e,
            ErrorKind::InvalidModel,
            None,
            "needs every output"
        ));
        let e = arx_error(&[], &["u1 = ar.u[1]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "arx object 'ar' needs every output y[1..=1] connected to a variable and every input u[1..=1] to a parameter or variable"
        ));
        // an output connected to a parameter is not a variable
        let mut r = object_model(4, &["ar = arx"], &[], &ARX_CONNS, &["u1"]);
        for (f, t) in ARX_FILES {
            r.object_files.insert(f.into(), t.into());
        }
        r.parameters = vec![set_class(var("y1", 0.0), EntityClass::Param)];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "needs every output y[1..=1] connected to a variable"
        ));
    }

    const AXB: [(&str, &str); 3] = [
        ("ax.txt", "dense,ax=b\n1\n2"),
        ("ax.a.txt", "1,2"),
        ("ax.b.txt", "3"),
    ];
    const AXB_CONNS: [&str; 2] = ["x1 = ax.x[1]", "x2 = ax.x[2]"];

    fn linear_files(
        base: &[(&'static str, &'static str)],
        over: &[(&str, &str)],
    ) -> Vec<(String, String)> {
        let mut f: Vec<(String, String)> = base
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        for (k, v) in over {
            match f.iter_mut().find(|(n, _)| n == k) {
                Some(slot) => slot.1 = v.to_string(),
                None => f.push((k.to_string(), v.to_string())),
            }
        }
        f
    }

    fn linear_error(
        obj: &str,
        base: &[(&'static str, &'static str)],
        over: &[(&str, &str)],
        conns: &[&str],
    ) -> ModelError {
        let files = linear_files(base, over);
        let files: Vec<(&str, &str)> = files
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        lowered_err(&object_model(3, &[obj], &files, conns, &["x1", "x2"]))
    }

    #[test]
    fn axb_object_data_errors() {
        let obj = "object ax";
        let err = |over: &[(&str, &str)]| linear_error("ax = axb", &AXB, over, &AXB_CONNS);
        let e = lowered_err(&object_model(
            3,
            &["ax = axb"],
            &[],
            &AXB_CONNS,
            &["x1", "x2"],
        ));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "the data of axb object 'ax' were not captured (ax.txt is missing)"
        ));
        let cases: [(&[(&str, &str)], &str); 11] = [
            // Review S-18: Rust's float parser accepts "nan"; data never does.
            (&[("ax.a.txt", "1,nan")], "ax.a.txt: 'nan' is not a number"),
            (
                &[("ax.txt", "weird,ax=b\n1\n2")],
                "ax.txt: unknown storage 'weird'",
            ),
            (
                &[("ax.txt", "dense,ax?b\n1\n2")],
                "ax.txt: unknown relation 'ax?b'",
            ),
            (
                &[("ax.txt", "dense,ax=b")],
                "ax.txt: expected the problem sizes",
            ),
            (&[("ax.a.txt", "1,x")], "ax.a.txt: 'x' is not a number"),
            (
                &[("ax.a.txt", "1,2,3")],
                "ax.a.txt: expected 1x2 values, got 3",
            ),
            (
                &[("ax.txt", "sparse,ax=b\n1\n2"), ("ax.a.txt", "9,1,1")],
                "ax.a.txt: index 9 is out of range 1..=1",
            ),
            (
                &[("ax.txt", "sparse,ax=b\n1\n2"), ("ax.a.txt", "1,2")],
                "expected 'row,col,value' lines",
            ),
            (
                &[
                    ("ax.txt", "sparse,ax=b\n1\n2"),
                    ("ax.a.txt", "1,1,1"),
                    ("ax.b.txt", "1,2,3"),
                ],
                "ax.b.txt: expected 'row,value' lines",
            ),
            (&[("ax.b.txt", "1,2")], "ax.b.txt: expected 1 values, got 2"),
            (
                &[
                    ("ax.txt", "sparse,ax=b\n1\n2"),
                    ("ax.a.txt", "1,1,1"),
                    ("ax.b.txt", "7,1"),
                ],
                "ax.b.txt: index 7 is out of range 1..=1",
            ),
        ];
        for (over, text) in cases {
            let e = err(over);
            assert!(
                has_entity(&e, ErrorKind::InvalidModel, obj, text),
                "{text}: {:?}",
                e.diagnostics
            );
        }
        // axb needs A, qobj does not
        let files: Vec<(&str, &str)> = vec![("ax.txt", AXB[0].1), ("ax.b.txt", "3")];
        let e = lowered_err(&object_model(
            3,
            &["ax = axb"],
            &files,
            &AXB_CONNS,
            &["x1", "x2"],
        ));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "ax.a.txt is missing"
        ));
    }

    #[test]
    fn qobj_unknown_sense_is_rejected() {
        let e = linear_error(
            "q = qobj",
            &[("q.txt", "dense,sideways\n2"), ("q.b.txt", "1\n1")],
            &[],
            &["x1 = q.x[1]", "x2 = q.x[2]"],
        );
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object q",
            "q.txt: unknown sense 'sideways'"
        ));
    }

    #[test]
    fn axb_port_errors() {
        let obj = "object ax";
        let e = linear_error("ax = axb", &AXB, &[], &["x1 = ax.x[1]", "x5 = ax.x[5]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "port x[5] is out of range 1..=2 or connected twice"
        ));
        let e = linear_error("ax = axb", &AXB, &[], &["x1 = ax.x[1]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "axb object 'ax' needs every x[1..=2] connected to a variable or parameter"
        ));
        // an undefined name
        let e = linear_error("ax = axb", &AXB, &[], &["x1 = ax.x[1]", "zz = ax.x[2]"]);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            obj,
            "needs every x[1..=2] connected"
        ));
    }

    #[test]
    fn axb_row_and_qobj_objective_match_hand_calculation() {
        // x1 + 2 x2 = 3 is satisfied at (1, 1) and violated by 1 at (2, 1).
        let files: Vec<(&str, &str)> = AXB.to_vec();
        let r = object_model(3, &["ax = axb"], &files, &AXB_CONNS, &["x1", "x2"]);
        let c = CompiledModel::new(lower(&r, LowerPurpose::Solve).unwrap()).unwrap();
        assert!(c.evaluate_constraints(&[1.0, 1.0], &[]).unwrap()[0].abs() < 1e-12);
        let res = c.evaluate_constraints(&[2.0, 1.0], &[]).unwrap()[0];
        assert!((res.abs() - 1.0).abs() < 1e-12, "{res}");
        // qobj: 1/2 x'Ax + b'x with A = diag(2, 2), b = (1, 1) at (1, 2):
        // 1/2 (2*1 + 2*4) + (1 + 2) = 5 + 3 = 8.
        let files = [
            ("q.txt", "dense,minimize\n2"),
            ("q.a.txt", "2,0\n0,2"),
            ("q.b.txt", "1\n1"),
        ];
        let r = object_model(
            3,
            &["q = qobj"],
            &files,
            &["x1 = q.x[1]", "x2 = q.x[2]"],
            &["x1", "x2"],
        );
        let c = CompiledModel::new(lower(&r, LowerPurpose::Solve).unwrap()).unwrap();
        let f = c.evaluate_objective(&[1.0, 2.0], &[]).unwrap();
        assert!((f - 8.0).abs() < 1e-12, "{f}");
        // x connected to a parameter and to a constant are accepted
        let mut r = object_model(3, &["ax = axb"], &AXB, &["p = ax.x[1]", "k = ax.x[2]"], &[]);
        r.parameters = vec![set_class(var("p", 1.0), EntityClass::Param)];
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 1.0,
            expr: None,
        }];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Solve).unwrap()).unwrap();
        assert_eq!(c.model().constraints.len(), 1);
    }

    #[test]
    fn ported_object_needs_every_port_once() {
        let e = object_port_error_with(
            "mx = max",
            &["a = mx.x[1]", "b = mx.x[2]"],
            &["a", "b", "y"],
        );
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object mx",
            "max object 'mx' needs exactly one connection to each of mx.x[1], mx.x[2], mx.y (the output a variable)"
        ));
        let e = object_port_error_with(
            "mx = max",
            &["a = mx.x[1]", "a = mx.x[1]", "b = mx.x[2]", "y = mx.y"],
            &["a", "b", "y"],
        );
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object mx",
            "needs exactly one connection"
        ));
    }

    fn object_port_error_with(object: &str, conns: &[&str], vars: &[&str]) -> ModelError {
        let mut r = dynamic(4);
        r.variables = vars.iter().map(|n| var(n, 0.0)).collect();
        r.objects = vec![object.into()];
        r.connections = conns.iter().map(|s| s.to_string()).collect();
        lowered_err(&r)
    }

    #[test]
    fn max_of_two_constants_is_a_closed_form() {
        // y = (k1 + k2 + |k1 - k2|) / 2 = (3 + 5 + 2) / 2 = 5
        let mut r = object_model(
            3,
            &["mx = max"],
            &[],
            &["k1 = mx.x[1]", "k2 = mx.x[2]", "y = mx.y"],
            &["y"],
        );
        r.constants = vec![
            RawConst {
                name: "k1".into(),
                value: 3.0,
                expr: None,
            },
            RawConst {
                name: "k2".into(),
                value: 5.0,
                expr: None,
            },
        ];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Solve).unwrap()).unwrap();
        assert!(c.evaluate_constraints(&[5.0], &[]).unwrap()[0].abs() < 1e-12);
        let r4 = c.evaluate_constraints(&[4.0], &[]).unwrap()[0];
        assert!((r4.abs() - 1.0).abs() < 1e-12, "{r4}");
    }

    #[test]
    fn max_with_constant_and_intermediate_inputs_starts_on_the_function() {
        // x1 = constant 1.5, x2 = variable b = 0.5: y0 = 1.5, s1 = 0, s2 = 1.
        let mut r = object_model(
            3,
            &["mx = max"],
            &[],
            &["k = mx.x[1]", "b = mx.x[2]", "y = mx.y"],
            &["b", "y"],
        );
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 1.5,
            expr: None,
        }];
        r.variables[0].value = RawValue::Scalar(0.5);
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let get = |n: &str| {
            m.variables
                .iter()
                .find(|(_, v)| v.name == n)
                .unwrap_or_else(|| panic!("no variable {n}"))
                .1
                .initial
                .clone()
        };
        assert_eq!(get("y"), Values::Scalar(1.5));
        assert_eq!(get("mx.s1"), Values::Scalar(0.0));
        assert_eq!(get("mx.s2"), Values::Scalar(1.0));
        // an intermediate counts as 0 for the start: y0 = max(0, 2) = 2
        let mut r = object_model(
            3,
            &["mx = max"],
            &[],
            &["i0 = mx.x[1]", "b = mx.x[2]", "y = mx.y"],
            &["b", "y"],
        );
        r.variables[0].value = RawValue::Scalar(2.0);
        r.intermediates = vec![RawIntermediate {
            name: "i0".into(),
            expr: texpr(tmul(tid("b"), tn(3.0))),
        }];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let (_, y) = m.variables.iter().find(|(_, v)| v.name == "y").unwrap();
        assert_eq!(y.initial, Values::Scalar(2.0));
        let (_, s1) = m.variables.iter().find(|(_, v)| v.name == "mx.s1").unwrap();
        assert_eq!(s1.initial, Values::Scalar(2.0));
    }

    #[test]
    fn minlp_options_are_validated() {
        let run = |opt: &str| {
            let mut r = base();
            r.solver_options = vec![opt.into()];
            let mut diags = Vec::new();
            let o = minlp_settings(&r, &mut diags);
            (o, diags)
        };
        for (opt, text) in [
            ("minlp_maximum_iterations 0", "expected a whole number ≥ 1"),
            (
                "minlp_max_iter_with_int_sol 1.5",
                "expected a whole number ≥ 1",
            ),
            ("nlp_maximum_iterations 0", "expected a whole number ≥ 1"),
            ("minlp_branch_method 9", "expected 1 (depth first)"),
            ("minlp_integer_tol 0.7", "expected a number in (0, 0.5)"),
            ("minlp_gap_tol -1", "expected a positive number"),
            ("minlp_root_starts 0", "expected a whole number ≥ 1"),
            ("minlp_node_starts 0", "expected a whole number ≥ 1"),
            ("nlp_starts 2.5", "expected a whole number ≥ 1"),
            ("minlp_unknown 1", "not an option the Rust solver reads"),
        ] {
            let (_, diags) = run(opt);
            assert_eq!(diags.len(), 1, "{opt}");
            assert_eq!(diags[0].feature.as_deref(), Some("model.solver_options"));
            assert!(
                diags[0].message.contains(text),
                "{opt}: {}",
                diags[0].message
            );
        }
        let (o, diags) = run("minlp_maximum_iterations 7");
        assert!(diags.is_empty());
        assert_eq!(o.max_nodes, 7);
        let (o, diags) = run("minlp_integer_tol 0.25");
        assert!(diags.is_empty());
        assert_eq!(o.integer_tol, 0.25);
    }

    #[test]
    fn nlp_starts_is_read_and_refused_on_integer_models() {
        let mut r = base();
        assert_eq!(nlp_starts(&r), 1);
        r.solver_options = vec!["nlp_starts 5".into()];
        let mut diags = Vec::new();
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(nlp_starts(&r), 5);
        r.solver_options = vec!["nlp_starts 0".into()];
        assert_eq!(nlp_starts(&r), 1);
        r.solver_options = vec!["nlp_starts 3".into()];
        r.variables = vec![var("k", 1.0)];
        r.variables[0].integer = true;
        minlp_settings(&r, &mut diags);
        assert_eq!(diags.len(), 1);
        assert!(
            diags[0].message.contains("minlp_root_starts"),
            "{}",
            diags[0].message
        );
        // One start is the plain solve, so it is accepted on an integer model too.
        r.solver_options = vec!["nlp_starts 1".into()];
        let mut diags = Vec::new();
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty());
    }

    #[test]
    fn hessian_approximation_is_read_and_validated() {
        let mut r = base();
        assert_eq!(hessian_approximation(&r), HessianApproximation::Exact);

        r.solver_options = vec!["hessian_approximation limited-memory".into()];
        let mut diags = Vec::new();
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(
            hessian_approximation(&r),
            HessianApproximation::LimitedMemory {
                history: DEFAULT_LBFGS_HISTORY
            }
        );

        r.solver_options = vec![
            "hessian_approximation limited-memory".into(),
            "limited_memory_max_history 12".into(),
        ];
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(
            hessian_approximation(&r),
            HessianApproximation::LimitedMemory { history: 12 }
        );

        r.solver_options = vec!["hessian_approximation bfgs".into()];
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(hessian_approximation(&r), HessianApproximation::Bfgs);

        r.solver_options = vec!["hessian_approximation exact".into()];
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(hessian_approximation(&r), HessianApproximation::Exact);

        for (opt, text) in [
            (
                "hessian_approximation sr1",
                "expected 'exact', 'limited-memory' or 'bfgs'",
            ),
            (
                "limited_memory_max_history 0",
                "expected a whole number ≥ 1",
            ),
            (
                "limited_memory_max_history 2.5",
                "expected a whole number ≥ 1",
            ),
        ] {
            r.solver_options = vec![opt.into()];
            let mut diags = Vec::new();
            minlp_settings(&r, &mut diags);
            assert_eq!(diags.len(), 1, "{opt}");
            assert_eq!(diags[0].feature.as_deref(), Some("model.solver_options"));
            assert!(
                diags[0].message.contains(text),
                "{opt}: {}",
                diags[0].message
            );
        }
    }

    #[test]
    fn higher_order_settings_are_read_and_validated() {
        let mut r = base();
        assert_eq!(higher_order_settings(&r), HigherOrderSettings::default());

        r.solver_options = vec![
            "step_method halley".into(),
            "third_order hosu".into(),
            "third_order_history 8".into(),
            "higher_order_gate ratio".into(),
            "higher_order_ratio 0.75".into(),
            "higher_order_warmup 2".into(),
        ];
        let mut diags = Vec::new();
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(
            higher_order_settings(&r),
            HigherOrderSettings {
                step_method: StepMethod::Halley,
                third_order: ThirdOrderSource::Hosu { history: 8 },
                gate: HigherOrderGate::CurvatureRatio {
                    max_ratio: 0.75,
                    warmup: 2,
                },
            }
        );

        r.solver_options = vec![
            "step_method chebyshev".into(),
            "third_order schnabel-frank".into(),
            "higher_order_gate residual".into(),
            "higher_order_tol 0.25".into(),
        ];
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(
            higher_order_settings(&r),
            HigherOrderSettings {
                step_method: StepMethod::Chebyshev,
                third_order: ThirdOrderSource::SchnabelFrank {
                    history: DEFAULT_THIRD_ORDER_HISTORY,
                },
                gate: HigherOrderGate::ResidualThreshold(0.25),
            }
        );

        r.solver_options = vec![
            "step_method halley-shamanskii".into(),
            "third_order exact".into(),
        ];
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(
            higher_order_settings(&r),
            HigherOrderSettings {
                step_method: StepMethod::HalleyShamanskii,
                third_order: ThirdOrderSource::Exact,
                gate: HigherOrderGate::Adaptive,
            }
        );

        r.solver_options = vec![
            "step_method full-halley".into(),
            "third_order fd".into(),
            "higher_order_gate always".into(),
        ];
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(
            higher_order_settings(&r),
            HigherOrderSettings {
                step_method: StepMethod::FullHalley,
                third_order: ThirdOrderSource::FiniteDifference,
                gate: HigherOrderGate::Always,
            }
        );

        for (opt, text) in [
            (
                "step_method householder",
                "expected 'newton', 'chebyshev', 'halley', 'halley-shamanskii' or 'full-halley'",
            ),
            (
                "third_order magic",
                "expected 'exact', 'hosu', 'schnabel-frank' or 'fd'",
            ),
            ("third_order_history 0", "expected a whole number ≥ 1"),
            (
                "higher_order_gate sometimes",
                "expected 'always', 'residual', 'ratio' or 'adaptive'",
            ),
            ("higher_order_tol -1", "expected a positive number"),
            ("higher_order_ratio 0", "expected a positive number"),
            ("higher_order_warmup -1", "expected a whole number ≥ 0"),
        ] {
            r.solver_options = vec![opt.into()];
            let mut diags = Vec::new();
            minlp_settings(&r, &mut diags);
            assert_eq!(diags.len(), 1, "{opt}");
            assert_eq!(diags[0].feature.as_deref(), Some("model.solver_options"));
            assert!(
                diags[0].message.contains(text),
                "{opt}: {}",
                diags[0].message
            );
        }
    }

    /// Lower IMODE 6 with equation `eq` over Var `x`, Var `y` (after `tweak`) and return
    /// `(number of elastic slots, bounds of the last constraint)`.
    fn elastic(eq: RawEquation, tweak: impl FnOnce(&mut RawModel)) -> (usize, (f64, f64)) {
        let mut r = dynamic(6);
        r.variables = vec![var("x", 1.0), var("y", 1.0)];
        r.equations = vec![eq];
        tweak(&mut r);
        let m = lower(&r, LowerPurpose::Solve).unwrap_or_else(|e| panic!("{:?}", e.diagnostics));
        let n = m.complementarity.iter().filter(|c| c.elastic).count();
        if n > 0 {
            assert!(m
                .variables
                .iter()
                .any(|(_, v)| v.name == "equation 1.elastic"));
        }
        let c = m.constraints.as_slice().last().unwrap();
        (n, (c.lower, c.upper))
    }

    #[test]
    fn product_inequalities_get_an_elastic_slot_when_both_factors_move() {
        let inf = f64::INFINITY;
        // x*y <= 0: product bounded above, prod - w <= 0
        assert_eq!(
            elastic(teq(tmul(tid("x"), tid("y")), Rel::Le, tn(0.0)), |_| {}),
            (1, (-inf, 0.0))
        );
        // 0 <= x*y: the product is bounded below, prod + w >= 0
        assert_eq!(
            elastic(teq(tn(0.0), Rel::Le, tmul(tid("x"), tid("y"))), |_| {}),
            (1, (0.0, inf))
        );
        // -(x*y) <= 0 is x*y >= 0
        assert_eq!(
            elastic(
                teq(tneg(tmul(tid("x"), tid("y"))), Rel::Le, tn(0.0)),
                |_| {}
            ),
            (1, (0.0, inf))
        );
        // a product with a constant factor inside
        assert_eq!(
            elastic(
                teq(tmul(tmul(tn(2.0), tid("x")), tid("y")), Rel::Le, tn(0.0)),
                |_| {}
            ),
            (1, (-inf, 0.0))
        );
        // zero side that is not a product: an ordinary inequality
        assert_eq!(
            elastic(teq(tid("x"), Rel::Le, tn(0.0)), |_| {}),
            (0, (-inf, 0.0))
        );
        // neither side zero
        assert_eq!(
            elastic(teq(tmul(tid("x"), tid("y")), Rel::Le, tn(1.0)), |_| {}).0,
            0
        );
        // an integer factor: no elastic form
        assert_eq!(
            elastic(teq(tmul(tid("x"), tid("y")), Rel::Le, tn(0.0)), |r| {
                r.variables[0].integer = true
            })
            .0,
            0
        );
        // an equation is never elastic
        assert_eq!(
            elastic(teq(tmul(tid("x"), tid("y")), Rel::Eq, tn(0.0)), |_| {}).0,
            0
        );
    }

    #[test]
    fn product_inequalities_with_parameters_depend_on_who_moves_them() {
        let mk = |class: EntityClass, status: bool, integer: bool| {
            elastic(teq(tmul(tid("u"), tid("x")), Rel::Le, tn(0.0)), move |r| {
                let mut u = set_class(var("u", 1.0), class);
                u.integer = integer;
                if status {
                    u.options.insert("STATUS".into(), OptionValue::Int(1));
                }
                r.parameters = vec![u];
            })
            .0
        };
        // an FV the optimizer moves counts, a fixed parameter or an FV without STATUS does not
        assert_eq!(mk(EntityClass::FV, true, false), 1);
        assert_eq!(mk(EntityClass::FV, false, false), 0);
        assert_eq!(mk(EntityClass::Param, false, false), 0);
        assert_eq!(mk(EntityClass::FV, true, true), 0);
    }

    #[test]
    fn product_inequalities_stay_plain_outside_the_elastic_modes() {
        let mut r = dynamic(4);
        r.variables = vec![var("x", 1.0), var("y", 1.0)];
        r.equations = vec![teq(tmul(tid("x"), tid("y")), Rel::Le, tn(0.0))];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert!(m.complementarity.is_empty());
        assert_eq!(m.constraints.len(), 1);
    }

    #[test]
    fn shooting_options_are_parsed_and_checked() {
        let run = |opts: &[&str], imode: i64| {
            let mut r = dynamic(imode);
            r.solver_options = opts.iter().map(|s| s.to_string()).collect();
            let mut diags = Vec::new();
            let s = shooting_settings(&r, &mut diags);
            (s, diags)
        };
        for opt in [
            "integrator_rtol -1",
            "integrator_atol abc",
            "integrator_rtol 0",
        ] {
            let (_, diags) = run(&[opt], 8);
            assert_eq!(diags.len(), 1, "{opt}");
            assert_eq!(diags[0].feature.as_deref(), Some("model.solver_options"));
            assert!(
                diags[0]
                    .message
                    .contains("the tolerance must be a positive number"),
                "{}",
                diags[0].message
            );
        }
        let (_, diags) = run(&["warp 9"], 8);
        assert!(diags[0]
            .message
            .contains("not an option of the Rust shooting methods"));
        let (s, diags) = run(
            &[
                "integrator_rtol 1e-6",
                "integrator_atol 1e-9",
                "integrator rk45",
                "shooting single",
            ],
            8,
        );
        assert!(diags.is_empty());
        assert_eq!(
            (s.rtol, s.atol, s.integrator.as_str(), s.multiple),
            (1e-6, 1e-9, "rk45", false)
        );
        // IMODE 7 is single shooting by default, 8 and 9 multiple
        assert!(!run(&[], 7).0.multiple);
        assert!(run(&[], 9).0.multiple);
    }

    #[test]
    fn nodes_option_must_be_a_supported_whole_number() {
        let mk = |nodes: OptionValue| {
            let mut r = dynamic(4);
            r.variables = vec![var("x", 1.0)];
            r.equations = vec![teq(tdt("x"), Rel::Eq, tneg(tid("x")))];
            r.global_options.insert("NODES".into(), nodes);
            lower_dynamic_parts(&r, LowerPurpose::Solve)
        };
        let e = mk(OptionValue::Float(2.5)).unwrap_err();
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "m.options.NODES",
            "NODES=2.5 is not a whole number"
        ));
        let e = mk(OptionValue::Float(-1.0)).unwrap_err();
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "m.options.NODES",
            "NODES=-1 is not a whole number"
        ));
        let e = mk(OptionValue::Int(9)).unwrap_err();
        assert!(
            e.diagnostics
                .iter()
                .any(|d| d.feature.as_deref() == Some("option.nodes")
                    && d.entity.as_deref() == Some("m.time / m.options.NODES")),
            "{:?}",
            e.diagnostics
        );
        assert!(mk(OptionValue::Int(3)).is_ok());
    }

    #[test]
    fn dmax_of_1e20_means_no_move_limit() {
        let mut r = dynamic(6);
        let mut p = set_class(var("p", 1.0), EntityClass::FV);
        p.options.insert("STATUS".into(), OptionValue::Int(1));
        p.options.insert("DMAX".into(), OptionValue::Float(1e20));
        p.options.insert("DMAXLO".into(), OptionValue::Float(0.5));
        r.parameters = vec![p];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let ParameterRole::Decision(spec) = &m.parameters.iter().next().unwrap().1.role else {
            panic!("expected a decision parameter");
        };
        assert_eq!(spec.max_up, f64::INFINITY);
        assert_eq!(spec.max_down, 0.5);
    }

    fn cv_model(imode: i64, y: RawEntity) -> RawModel {
        let mut r = dynamic(imode);
        if imode == 3 {
            r.time = None;
        }
        r.variables = vec![y];
        r
    }

    fn cv(value: RawValue, opts: &[(&str, f64)]) -> RawEntity {
        let mut y = set_class(var("y", 0.0), EntityClass::CV);
        y.value = value;
        y.options.insert("STATUS".into(), OptionValue::Int(1));
        for (k, v) in opts {
            y.options.insert(k.to_string(), OptionValue::Float(*v));
        }
        y
    }

    #[test]
    fn cv_default_set_point_is_its_value_or_one() {
        let sp = |value: RawValue| {
            let m = lower(&cv_model(6, cv(value, &[])), LowerPurpose::Solve).unwrap();
            m.controls[0].spec.sp
        };
        assert_eq!(sp(RawValue::Scalar(2.0)), 2.0);
        assert_eq!(sp(RawValue::Array(vec![5.0, 6.0, 7.0])), 1.0);
        // a set point recorded by the adapter wins
        let mut r = cv_model(6, cv(RawValue::Scalar(2.0), &[]));
        r.cv_set_points.insert("y".into(), 4.5);
        assert_eq!(
            lower(&r, LowerPurpose::Solve).unwrap().controls[0].spec.sp,
            4.5
        );
    }

    #[test]
    fn cv_set_point_band_of_1e20_is_unbounded() {
        let y = cv(RawValue::Scalar(2.0), &[("SPHI", 1e20), ("SPLO", -1e20)]);
        let m = lower(&cv_model(6, y.clone()), LowerPurpose::Solve).unwrap();
        assert_eq!(m.controls[0].spec.sphi, f64::INFINITY);
        assert_eq!(m.controls[0].spec.splo, f64::NEG_INFINITY);
        // steady state: no band, no slack variable, no objective
        let m = lower(&cv_model(3, y), LowerPurpose::Solve).unwrap();
        assert!(m.controls.is_empty());
        assert!(m.variables.iter().all(|(_, v)| v.name == "y"));
        assert!(m.objectives.is_empty());
        // WSPHI = 0 drops only the upper band; the lower one (SPLO = SP = 2) stays
        let y = cv(RawValue::Scalar(2.0), &[("WSPHI", 0.0)]);
        let m = lower(&cv_model(3, y), LowerPurpose::Solve).unwrap();
        let names: Vec<&str> = m.variables.iter().map(|(_, v)| v.name.as_str()).collect();
        assert!(
            names.contains(&"y.s_splo") && !names.contains(&"y.s_sphi"),
            "{names:?}"
        );
        assert_eq!(m.objectives.len(), 1);
    }

    #[test]
    fn imode_2_cv_with_a_scalar_value_has_one_measurement_per_data_row() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(2));
        let mut y = set_class(var("y", 1.5), EntityClass::CV);
        y.options.insert("FSTATUS".into(), OptionValue::Int(1));
        let mut z = var("z", 0.0);
        z.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        r.variables = vec![y, z];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.estimates.len(), 1);
        assert_eq!(m.estimates[0].measurements, vec![1.5; 3]);
    }

    #[test]
    fn imode_2_second_solve_collapses_unchanged_arrays() {
        // A later IMODE 2 solve with 4 data rows: the arrays that did not change hold no data for
        // them (A-34). An FV with equal values becomes one value, a CV's guess is its first value
        // and it is no longer fitted.
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(2));
        r.global_options
            .insert("CYCLECOUNT".into(), OptionValue::Int(1));
        let arr = |name: &str, class, vals: &[f64], change| {
            let mut e = set_class(var(name, 0.0), class);
            e.value = RawValue::Array(vals.to_vec());
            e.change = change;
            e
        };
        r.variables = vec![
            arr("z", EntityClass::CV, &[1.0, 2.0, 3.0, 4.0], RawChange::All),
            arr("v", EntityClass::CV, &[7.0, 8.0, 9.0], RawChange::Unchanged),
        ];
        r.parameters = vec![arr(
            "f",
            EntityClass::FV,
            &[2.0, 2.0, 2.0],
            RawChange::Unchanged,
        )];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let (_, v) = m.variables.iter().find(|(_, v)| v.name == "v").unwrap();
        assert_eq!(v.initial, Values::Scalar(7.0));
        let (_, f) = m.parameters.iter().next().unwrap();
        assert_eq!(f.values, Values::Scalar(2.0));
        // only z is fitted
        assert_eq!(m.estimates.len(), 1);
        assert_eq!(m.estimates[0].measurements, vec![1.0, 2.0, 3.0, 4.0]);
        // a parameter whose old values differ cannot be collapsed
        r.parameters = vec![arr(
            "f",
            EntityClass::Param,
            &[1.0, 2.0, 3.0],
            RawChange::Unchanged,
        )];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "entity f",
            "3 values for a time grid of 4 points"
        ));
    }

    fn cycle(imode: i64, e: RawEntity) -> RawModel {
        let mut r = dynamic(imode);
        r.global_options
            .insert("CYCLECOUNT".into(), OptionValue::Int(1));
        if e.class == EntityClass::MV || e.class == EntityClass::FV {
            r.parameters = vec![e];
        } else {
            r.variables = vec![e];
        }
        r
    }

    fn entity_values(m: &Model, name: &str) -> Values {
        if let Some((_, v)) = m.variables.iter().find(|(_, v)| v.name == name) {
            return v.initial.clone();
        }
        m.parameters
            .iter()
            .find(|(_, p)| p.name == name)
            .unwrap_or_else(|| panic!("no entity {name}"))
            .1
            .values
            .clone()
    }

    #[test]
    fn cycled_variable_shifts_its_values_but_keeps_the_changed_index() {
        // time [0, .5, 1], TIME_SHIFT 1: [1,2,3] shifts to [2,3,3]; index 1 was just set by the
        // user and keeps its value 2.
        let mut x = var("x", 0.0);
        x.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        x.change = RawChange::Indices(vec![1]);
        let m = lower(&cycle(4, x.clone()), LowerPurpose::Solve).unwrap();
        assert_eq!(
            entity_values(&m, "x"),
            Values::Trajectory(vec![2.0, 2.0, 3.0])
        );
        // the same with `All` changed: no shift
        x.change = RawChange::All;
        let m = lower(&cycle(4, x.clone()), LowerPurpose::Solve).unwrap();
        assert_eq!(
            entity_values(&m, "x"),
            Values::Trajectory(vec![1.0, 2.0, 3.0])
        );
        // a scalar is not shifted
        x.value = RawValue::Scalar(4.0);
        x.change = RawChange::Indices(vec![1]);
        let m = lower(&cycle(4, x), LowerPurpose::Solve).unwrap();
        assert_eq!(entity_values(&m, "x"), Values::Scalar(4.0));
    }

    #[test]
    fn cycled_imode_6_cv_starts_from_its_measurement() {
        let mk = |value: RawValue, meas: Option<f64>| {
            let mut y = set_class(var("y", 0.0), EntityClass::CV);
            y.value = value;
            y.change = RawChange::Unchanged;
            if let Some(m) = meas {
                y.options.insert("MEAS".into(), OptionValue::Float(m));
            }
            cycle(6, y)
        };
        let m = lower(&mk(RawValue::Scalar(1.0), Some(1.5)), LowerPurpose::Solve).unwrap();
        assert_eq!(
            entity_values(&m, "y"),
            Values::Trajectory(vec![1.5, 1.0, 1.0])
        );
        // no measurement: unchanged
        let m = lower(&mk(RawValue::Scalar(1.0), None), LowerPurpose::Solve).unwrap();
        assert_eq!(entity_values(&m, "y"), Values::Scalar(1.0));
        // values of another length cannot take the measurement and are reported
        let e = lowered_err(&mk(RawValue::Array(vec![1.0, 2.0]), Some(1.5)));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "entity y",
            "2 values for a time grid of 3 points"
        ));
    }

    #[test]
    fn cycled_cv_with_set_point_terms_gets_a_bias_from_its_measurement() {
        let mut y = cv(RawValue::Scalar(1.0), &[("MEAS", 1.5)]);
        y.change = RawChange::Unchanged;
        let m = lower(&cycle(6, y), LowerPurpose::Solve).unwrap();
        // BIAS = MEAS - y(t_0) = 0.5
        assert!((m.controls[0].spec.bias - 0.5).abs() < 1e-12);
    }

    #[test]
    fn cycled_measurements_of_mv_and_fv() {
        let mv = |imode: i64, value: RawValue, status: bool, meas: f64| {
            let mut u = set_class(var("u", 0.0), EntityClass::MV);
            u.value = value;
            u.change = RawChange::Unchanged;
            u.options.insert("MEAS".into(), OptionValue::Float(meas));
            if status {
                u.options.insert("STATUS".into(), OptionValue::Int(1));
            }
            cycle(imode, u)
        };
        // IMODE 5, MV without STATUS: the measurement is the last point only
        let m = lower(
            &mv(5, RawValue::Scalar(0.0), false, 2.9),
            LowerPurpose::Solve,
        )
        .unwrap();
        assert_eq!(
            entity_values(&m, "u"),
            Values::Trajectory(vec![0.0, 0.0, 2.9])
        );
        // IMODE 6, MV decision: the measurement is its value at t_0
        let m = lower(
            &mv(6, RawValue::Scalar(1.0), true, 2.5),
            LowerPurpose::Solve,
        )
        .unwrap();
        assert_eq!(
            entity_values(&m, "u"),
            Values::Trajectory(vec![2.5, 1.0, 1.0])
        );
        // an array of the wrong length is left alone and reported
        let e = lowered_err(&mv(6, RawValue::Array(vec![1.0, 2.0]), false, 2.0));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "entity u",
            "2 values for a time grid of 3 points"
        ));
        // an FV decision cannot take a measurement in IMODE 6
        let mut f = set_class(var("f", 1.0), EntityClass::FV);
        f.change = RawChange::Unchanged;
        f.options.insert("STATUS".into(), OptionValue::Int(1));
        f.options.insert("MEAS".into(), OptionValue::Float(2.0));
        let e = lowered_err(&cycle(6, f));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("fv.meas"),
            "MEAS"
        ));
    }

    #[test]
    fn estimation_options_are_checked() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(2));
        r.global_options
            .insert("EV_TYPE".into(), OptionValue::Int(3));
        r.variables = vec![var("y", 0.0)];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "m.options.EV_TYPE",
            "EV_TYPE=3 is not supported"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("opt.ev_type"),
            ""
        ));
        r.global_options.remove("EV_TYPE");
        r.variables = vec![cv(RawValue::Scalar(0.0), &[("FSTATUS", 1.5)])];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "variable y",
            "FSTATUS=1.5 must be in [0, 1]"
        ));
        assert!(has(&e, ErrorKind::InvalidModel, Some("cv.fstatus"), ""));
        let mut x = var("x", 0.0);
        x.options.insert("PSTATUS".into(), OptionValue::Float(0.0));
        r.variables = vec![x];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "entity x",
            "PSTATUS other than 1"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("cv.pstatus"),
            ""
        ));
    }

    #[test]
    fn out_of_range_fstatus_of_mv_and_fv_is_rejected_and_fractional_blends() {
        for class in [EntityClass::MV, EntityClass::FV] {
            let mut r = dynamic(4);
            let mut p = set_class(var("p", 1.0), class);
            p.options.insert("MEAS".into(), OptionValue::Float(2.0));
            p.options.insert("FSTATUS".into(), OptionValue::Float(1.5));
            r.parameters = vec![p];
            let e = lowered_err(&r);
            assert!(
                has_entity(
                    &e,
                    ErrorKind::InvalidModel,
                    "parameter p",
                    "FSTATUS=1.5 must be in [0, 1]"
                ) && has(&e, ErrorKind::InvalidModel, Some("mv.fstatus"), ""),
                "{class:?}"
            );

            // Fractional FSTATUS = 0.25 blends previous value (1.0) with MEAS (5.0) -> 2.0.
            let mut r2 = dynamic(4);
            r2.global_options
                .insert("CYCLECOUNT".into(), OptionValue::Int(1));
            let mut p2 = set_class(var("p", 1.0), class);
            p2.value = RawValue::Array(vec![1.0, 1.0, 1.0]);
            p2.change = RawChange::Unchanged;
            p2.options.insert("MEAS".into(), OptionValue::Float(5.0));
            p2.options
                .insert("FSTATUS".into(), OptionValue::Float(0.25));
            r2.parameters = vec![p2.clone()];
            let c = cycled(&r2, &p2, 4, 3, false);
            assert_eq!(c.value, RawValue::Array(vec![2.0, 2.0, 2.0]), "{class:?}");
        }
    }

    #[test]
    fn entity_classes_are_rejected_in_unsupported_imodes() {
        let mut r = base();
        r.global_options
            .insert("IMODE".into(), OptionValue::Int(10));
        let mut fv = set_class(var("f", 1.0), EntityClass::FV);
        fv.options.insert("STATUS".into(), OptionValue::Int(1));
        r.parameters = vec![fv, set_class(var("m", 1.0), EntityClass::MV)];
        r.variables = vec![
            set_class(var("s", 1.0), EntityClass::SV),
            set_class(var("c", 1.0), EntityClass::CV),
        ];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "parameter f",
            "FV with STATUS=1 is supported only in IMODE 3"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("fv.status"),
            ""
        ));
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "parameter m",
            "MV is supported only in IMODE 4 (simulation) so far"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("entity.mv"),
            ""
        ));
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "variable s",
            "SV is supported only in IMODE 4 (simulation) so far"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("entity.sv"),
            ""
        ));
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "variable c",
            "CV is not supported in this IMODE"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("entity.cv"),
            ""
        ));
    }

    #[test]
    fn symbolic_initial_values_are_rejected() {
        let mut r = base();
        let mut x = var("x", 0.0);
        x.value = RawValue::Symbolic(texpr(tadd(tid("x"), tn(1.0))));
        r.variables = vec![x];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "entity x",
            "symbolic (expression) initial values are not supported"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("entity.symbolic_value"),
            ""
        ));
    }

    #[test]
    fn steady_state_pins_set_parameter_values() {
        let mut r = base();
        r.parameters = vec![set_class(var("p", 1.0), EntityClass::Param)];
        r.connections = vec!["p = 3.0".into()];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(entity_values(&m, "p"), Values::Scalar(3.0));
        // `fixed` on a parameter has nothing to fix
        r.connections = vec!["p = fixed".into()];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(entity_values(&m, "p"), Values::Scalar(1.0));
    }

    #[test]
    fn sensitivity_is_limited_to_steady_state_modes() {
        let mut r = dynamic(4);
        r.global_options
            .insert("SENSITIVITY".into(), OptionValue::Int(1));
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "m.options.SENSITIVITY",
            "SENSITIVITY=1 is supported only in IMODE 1 and 3, not IMODE 4"
        ));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("opt.sensitivity"),
            ""
        ));
        r.global_options.insert("IMODE".into(), OptionValue::Int(3));
        r.time = None;
        assert!(lower(&r, LowerPurpose::Solve).is_ok());
    }

    #[test]
    fn arx_and_vsum_objects_need_the_right_horizon() {
        let e = lowered_err(&object_model(3, &["ar = arx"], &[], &[], &[]));
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "object ar",
            "is a discrete-time model and needs a time horizon (IMODE 4 to 6)"
        ));
        assert!(has(&e, ErrorKind::UnsupportedFeature, Some("obj.arx"), ""));
        let e = lowered_err(&object_model(4, &["vs = vsum"], &[], &[], &[]));
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "object vs",
            "supported only in IMODE 1, 2 and 3"
        ));
        assert!(has(&e, ErrorKind::UnsupportedFeature, Some("obj.vsum"), ""));
        let e = lowered_err(&object_model(3, &["m1 = mixer"], &[], &[], &[]));
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("obj.unknown"),
            "'mixer'"
        ));
    }

    #[test]
    fn arx_ports_without_an_index_mean_index_one() {
        let files: Vec<(&str, &str)> = ARX_FILES.to_vec();
        let r = object_model(
            4,
            &["ar = arx"],
            &files,
            &["u1 = ar.u", "y1 = ar.y"],
            &["u1", "y1"],
        );
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.recurrences.len(), 1);
        // y(k) = 0.5 y(k-1) + 0.2 u(k-1): two terms
        assert_eq!(m.recurrences[0].terms.len(), 2);
    }

    #[test]
    fn fv_decision_in_imode_3_moves_at_most_dmax() {
        let mk = |lower: Option<f64>, upper: Option<f64>| {
            let mut r = base();
            let mut p = set_class(var("p", 2.0), EntityClass::FV);
            p.lower = lower;
            p.upper = upper;
            p.options.insert("STATUS".into(), OptionValue::Int(1));
            p.options.insert("DMAX".into(), OptionValue::Float(0.5));
            r.parameters = vec![p];
            let m = lower_model(&r);
            let (_, v) = m.variables.iter().find(|(_, v)| v.name == "p").unwrap();
            (v.lower, v.upper)
        };
        assert_eq!(mk(None, None), (1.5, 2.5));
        // the tighter of the user bound and the move limit wins
        assert_eq!(mk(Some(1.8), Some(3.0)), (1.8, 2.5));
        assert_eq!(mk(Some(0.0), Some(2.2)), (1.5, 2.2));
    }

    fn lower_model(r: &RawModel) -> Model {
        lower(r, LowerPurpose::Solve).unwrap_or_else(|e| panic!("{:?}", e.diagnostics))
    }

    #[test]
    fn imode_5_fixed_mv_with_a_scalar_value_has_no_move_cost() {
        let mut r = dynamic(5);
        let mut u = set_class(var("u", 2.0), EntityClass::MV);
        u.options.insert("DCOST".into(), OptionValue::Float(1.0));
        r.parameters = vec![u];
        assert!(lower_model(&r).objective_constants.is_empty());
    }

    #[test]
    fn reference_start_of_a_cv_follows_tr_init_after_the_first_solve() {
        let mut y = cv(RawValue::Scalar(1.0), &[("TR_INIT", 1.0)]);
        y.change = RawChange::Unchanged;
        let mut r = cycle(6, y);
        r.reference_starts.insert("y".into(), [1.0, 2.0, 3.0]);
        let m = lower_model(&r);
        assert_eq!(m.controls[0].spec.tr_start, Some([1.0, 2.0, 3.0]));
        // COLDSTART: the CV is re-centered, no start is kept (and no control terms at all)
        r.global_options
            .insert("COLDSTART".into(), OptionValue::Int(1));
        assert!(lower_model(&r).controls.is_empty());
        // next_reference_start: the reference values TIME_SHIFT steps on
        let refs = [
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let mut r = cycle(6, cv(RawValue::Scalar(1.0), &[("TR_INIT", 1.0)]));
        let spec = lower_model(&r).controls[0].spec;
        assert_eq!(
            next_reference_start(&r, &spec, &refs),
            Some([2.0, 5.0, 8.0])
        );
        r.global_options
            .insert("TIME_SHIFT".into(), OptionValue::Int(9));
        assert_eq!(
            next_reference_start(&r, &spec, &refs),
            Some([3.0, 6.0, 9.0])
        );
        // the first solve and other TR_INIT values re-center
        r.global_options
            .insert("CYCLECOUNT".into(), OptionValue::Int(0));
        assert_eq!(next_reference_start(&r, &spec, &refs), None);
        let mut other = spec;
        other.tr_init = 2;
        r.global_options
            .insert("CYCLECOUNT".into(), OptionValue::Int(1));
        assert_eq!(next_reference_start(&r, &other, &refs), None);
    }

    #[test]
    fn freeing_an_fv_over_the_whole_horizon_is_rejected() {
        let mut r = dynamic(4);
        r.parameters = vec![set_class(var("f", 1.0), EntityClass::FV)];
        r.connections = vec!["f=calculated".into()];
        let e = lowered_err(&r);
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("conn.free"),
            "m.free on the FV/MV 'f' over the whole horizon is not supported"
        ));
    }

    #[test]
    fn ties_and_periodic_objects_become_equality_pins() {
        let mut r = dynamic(4);
        r.parameters = vec![set_class(var("f", 1.0), EntityClass::FV)];
        r.variables = vec![var("x", 0.0)];
        r.connections = vec!["f = p(end).n(end).x".into()];
        let m = lower_model(&r);
        assert_eq!(m.pins.len(), 1);
        assert!(
            matches!(
                &m.pins[0],
                Pin::Equal {
                    a: (PinTarget::Parameter(_), HorizonPoint::All),
                    b: (PinTarget::Variable(_), HorizonPoint::Grid(2)),
                    ..
                }
            ),
            "{:?}",
            m.pins[0]
        );
        // periodic: x(t_N) = x(t_0), for a variable and for a parameter
        let mut r = dynamic(4);
        r.variables = vec![var("x", 0.0)];
        r.objects = vec!["per = periodic".into()];
        r.connections = vec!["x = per.x".into()];
        let m = lower_model(&r);
        assert!(matches!(
            &m.pins[0],
            Pin::Equal {
                a: (PinTarget::Variable(_), HorizonPoint::Grid(2)),
                b: (PinTarget::Variable(_), HorizonPoint::Grid(0)),
                ..
            }
        ));
        let mut r = dynamic(4);
        r.parameters = vec![set_class(var("p", 0.0), EntityClass::MV)];
        r.objects = vec!["per = periodic".into()];
        r.connections = vec!["p = per.x".into()];
        let m = lower_model(&r);
        assert!(matches!(
            &m.pins[0],
            Pin::Equal {
                a: (PinTarget::Parameter(_), HorizonPoint::Grid(2)),
                b: (PinTarget::Parameter(_), HorizonPoint::Grid(0)),
                ..
            }
        ));
    }

    #[test]
    fn greater_equal_equation_is_bounded_below_and_functions_resolve() {
        let mut r = base();
        r.variables = vec![var("x", 0.5)];
        r.equations = vec![
            teq(tid("x"), Rel::Ge, tn(0.25)),
            teq(tcall("sin", tid("x")), Rel::Eq, tn(0.0)),
        ];
        let m = lower_model(&r);
        let c = &m.constraints.as_slice()[0];
        assert_eq!((c.lower, c.upper), (0.0, f64::INFINITY));
        // the residual of sin(x) = 0 at x = 0.5 is sin(0.5) (independent: 0.479425538604203)
        let res = CompiledModel::new(m)
            .unwrap()
            .evaluate_constraints(&[0.5], &[])
            .unwrap();
        assert!((res[0] - 0.25).abs() < 1e-14, "{res:?}");
        assert!((res[1] - 0.479_425_538_604_203).abs() < 1e-12, "{res:?}");
    }

    #[test]
    fn state_space_with_an_e_matrix_and_sparse_files() {
        let files = [
            ("ss.txt", "sparse, continuous\n1\n1\n1"),
            ("ss.a.txt", "1 1 -1"),
            ("ss.b.txt", "1 1 1"),
            ("ss.c.txt", "1 1 1"),
            ("ss.e.txt", "1 1 2"),
        ];
        let m = lower_model(&ss_model(&files, &SS_CONNS));
        assert_eq!(m.constraints.len(), 2);
        // a sparse entry whose column is outside the matrix
        let mut f = files;
        f[1].1 = "1 3 -1";
        let e = lowered_err(&ss_model(&f, &SS_CONNS));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "ss.a.txt: entry (1, 3) is outside 1x1"
        ));
        // a required matrix that is missing
        let e = lowered_err(&ss_model(
            &[SS_FILES[0], SS_FILES[1], SS_FILES[3]],
            &SS_CONNS,
        ));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "object ss",
            "ss.b.txt is missing"
        ));
    }

    #[test]
    fn sign_object_in_a_dynamic_model_has_trajectories_for_its_slacks() {
        let mut r = object_model(
            4,
            &["sg = sign"],
            &[],
            &["x = sg.x", "y = sg.y"],
            &["x", "y"],
        );
        r.variables[0].value = RawValue::Array(vec![1.0, 1.0, 1.0]);
        let m = lower_model(&r);
        let (_, sa) = m
            .variables
            .iter()
            .find(|(_, v)| v.name == "sg.s_a")
            .unwrap();
        assert_eq!(sa.initial, Values::Trajectory(vec![0.0; 3]));
        let (_, sb) = m
            .variables
            .iter()
            .find(|(_, v)| v.name == "sg.s_b")
            .unwrap();
        assert_eq!(sb.initial, Values::Trajectory(vec![0.0; 3]));
    }

    #[test]
    fn minlp_options_set_their_fields() {
        let mut r = base();
        r.solver_options = vec![
            "minlp_max_iter_with_int_sol 12".into(),
            "nlp_maximum_iterations 40".into(),
            "minlp_gap_tol 0.05".into(),
            "minlp_as_nlp 1".into(),
            "minlp_print_level 2".into(),
            "minlp_branch_method 3".into(),
            "minlp_root_starts 1".into(),
            "minlp_node_starts 3".into(),
        ];
        let mut diags = Vec::new();
        let o = minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(o.root_starts, 1);
        assert_eq!(o.node_starts, 3);
        assert_eq!(o.max_nodes_with_incumbent, 12);
        assert_eq!(o.nlp_max_iter, Some(40));
        assert_eq!(o.gap_tol, 0.05);
        assert!(o.relax);
        assert_eq!(o.branch, BranchMethod::LowestLeaf);
    }

    #[test]
    fn shooting_options_set_their_fields() {
        let mut r = dynamic(8);
        for (opt, want) in [
            ("hessian bfgs", ShootingHessian::Bfgs),
            ("hessian bfgs-dense", ShootingHessian::DenseBfgs),
            ("hessian fd", ShootingHessian::FiniteDifference),
        ] {
            r.solver_options = vec![opt.into()];
            let mut diags = Vec::new();
            let s = shooting_settings(&r, &mut diags);
            assert!(diags.is_empty());
            assert_eq!(s.hessian, want, "{opt}");
        }
        r.solver_options = vec!["integrator lobatto".into(), "shooting multiple".into()];
        let mut diags = Vec::new();
        let s = shooting_settings(&r, &mut diags);
        assert_eq!((s.integrator.as_str(), s.multiple), ("lobatto", true));
    }

    #[test]
    fn integers_are_rejected_in_shooting_imodes_8_and_9() {
        for imode in [8, 9] {
            let mut r = dynamic(imode);
            let mut x = var("x", 0.0);
            x.integer = true;
            r.variables = vec![x];
            let e = lowered_err(&r);
            assert!(
                has_entity(
                    &e,
                    ErrorKind::UnsupportedFeature,
                    "variable x",
                    &format!("integer variables are not supported in IMODE {imode}")
                ) && has(
                    &e,
                    ErrorKind::UnsupportedFeature,
                    Some("entity.integer"),
                    ""
                ),
                "IMODE {imode}"
            );
        }
        // plain values without a position are not pins at an interior node
        let mut r = dynamic(8);
        r.variables = vec![var("x", 0.0)];
        r.connections = vec!["x = 1.0".into()];
        assert!(lower(&r, LowerPurpose::Solve).is_ok());
        // neither are connections between two variables
        r.variables.push(var("z", 0.0));
        r.connections = vec!["x = z".into()];
        let mut diags = Vec::new();
        shooting_pin_check(&r, 8, &mut diags);
        assert!(diags.is_empty());
    }

    #[test]
    fn check_returns_the_diagnostics_of_lower() {
        let mut r = base();
        r.variables = vec![var("x", 0.0)];
        assert!(check(&r, LowerPurpose::Solve).is_empty());
        r.equations = vec![teq(tid("y"), Rel::Eq, tn(1.0))];
        let d = check(&r, LowerPurpose::Solve);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].kind, ErrorKind::UnknownName);
    }

    #[test]
    fn imode_2_replicates_the_model_per_data_row() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(2));
        let mut x = var("x", 0.0);
        x.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        r.variables = vec![x];
        let (m, t) = lower_dynamic_parts(&r, LowerPurpose::Solve).unwrap();
        assert_eq!(m.variables.len(), 1);
        assert_eq!(t.variables[0].len(), 3);
    }

    #[test]
    fn cv_type_2_gives_a_squared_set_point_error() {
        let mut r = cv_model(3, cv(RawValue::Scalar(3.0), &[("SP", 2.0)]));
        r.global_options
            .insert("CV_TYPE".into(), OptionValue::Int(2));
        let m = lower_model(&r);
        assert_eq!(m.objectives.len(), 1);
        // WSP (y - SP)^2 = 20 * (3 - 2)^2 = 20 at y = 3
        let c = CompiledModel::new(m).unwrap();
        assert!((c.evaluate_objective(&[3.0], &[]).unwrap() - 20.0).abs() < 1e-12);
        assert!((c.evaluate_objective(&[5.0], &[]).unwrap() - 180.0).abs() < 1e-12);
        // with WSP = 0 and COST = 2 only the cost term is left: COST * y = 6
        let mut r = cv_model(
            3,
            cv(
                RawValue::Scalar(3.0),
                &[("SP", 2.0), ("WSP", 0.0), ("COST", 2.0)],
            ),
        );
        r.global_options
            .insert("CV_TYPE".into(), OptionValue::Int(2));
        let m = lower_model(&r);
        assert_eq!(m.objectives.len(), 1);
        let c = CompiledModel::new(m).unwrap();
        assert!((c.evaluate_objective(&[3.0], &[]).unwrap() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn ev_type_2_gives_a_squared_estimation_error() {
        let mut r = dynamic(5);
        r.global_options
            .insert("EV_TYPE".into(), OptionValue::Int(2));
        let mut y = set_class(var("y", 0.0), EntityClass::CV);
        y.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        r.variables = vec![y];
        let m = lower_model(&r);
        assert_eq!(m.estimates[0].spec.norm, 2);
        assert_eq!(m.estimates[0].measurements, vec![1.0, 2.0, 3.0]);
        assert_eq!(m.estimates[0].prior, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn imode_2_later_solve_keeps_arrays_that_fit_and_scalars() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(2));
        r.global_options
            .insert("CYCLECOUNT".into(), OptionValue::Int(1));
        let mut z = set_class(var("z", 0.0), EntityClass::CV);
        z.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        z.change = RawChange::All;
        let mut w = set_class(var("w", 4.0), EntityClass::CV);
        w.change = RawChange::Unchanged;
        let mut v = set_class(var("v", 0.0), EntityClass::CV);
        v.value = RawValue::Array(vec![5.0, 6.0, 7.0]);
        v.change = RawChange::Unchanged;
        r.variables = vec![z, w, v];
        let m = lower_model(&r);
        // an unchanged array that has the number of rows is still the CV's data
        assert_eq!(m.estimates.len(), 3);
        assert_eq!(m.estimates[1].measurements, vec![4.0; 3]);
        assert_eq!(m.estimates[2].measurements, vec![5.0, 6.0, 7.0]);
    }

    #[test]
    fn cycled_mv_values_are_clipped_and_keep_their_t0_decision() {
        let mut u = set_class(var("u", 0.0), EntityClass::MV);
        u.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
        u.change = RawChange::Unchanged;
        u.lower = Some(1.5);
        u.upper = Some(2.5);
        // IMODE 6, no decision: shifted [2, 3, 3] and clipped to the bounds
        let m = lower_model(&cycle(6, u.clone()));
        assert_eq!(
            entity_values(&m, "u"),
            Values::Trajectory(vec![2.0, 2.5, 2.5])
        );
        // a decision with FSTATUS = 1 keeps its t_0 value (clipped by the bounds)
        u.options.insert("STATUS".into(), OptionValue::Int(1));
        let m = lower_model(&cycle(6, u.clone()));
        assert_eq!(
            entity_values(&m, "u"),
            Values::Trajectory(vec![1.5, 2.5, 2.5])
        );
        // with FSTATUS = 0 it shifts like the rest
        u.options.insert("FSTATUS".into(), OptionValue::Int(0));
        let m = lower_model(&cycle(6, u));
        assert_eq!(
            entity_values(&m, "u"),
            Values::Trajectory(vec![2.0, 2.5, 2.5])
        );
    }

    #[test]
    fn cv_bias_comes_from_the_measurement_or_the_bias_option() {
        // value array: BIAS = MEAS - y(t_0) = 1.5 - 1
        let mut y = cv(RawValue::Array(vec![1.0, 1.0, 1.0]), &[("MEAS", 1.5)]);
        y.change = RawChange::Unchanged;
        assert!((lower_model(&cycle(6, y)).controls[0].spec.bias - 0.5).abs() < 1e-12);
        // no measurement: the BIAS option on a later solve
        let mut y = cv(RawValue::Scalar(1.0), &[("BIAS", 0.25)]);
        y.change = RawChange::Unchanged;
        assert_eq!(lower_model(&cycle(6, y)).controls[0].spec.bias, 0.25);
        // and on the first solve
        let y = cv(RawValue::Scalar(1.0), &[("BIAS", 0.75), ("MEAS", 9.0)]);
        assert_eq!(lower_model(&cv_model(6, y)).controls[0].spec.bias, 0.75);
    }

    #[test]
    fn imode_5_estimation_window_holds_the_latest_measurement() {
        let nan = f64::NAN;
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
        };
        let est = |change: RawChange, opts: &[(&str, f64)], nodes: i64| {
            let mut y = set_class(var("y", 0.0), EntityClass::CV);
            y.value = RawValue::Array(vec![1.0, 2.0, 3.0]);
            y.change = change;
            for (k, v) in opts {
                y.options.insert(k.to_string(), OptionValue::Float(*v));
            }
            let mut r = cycle(5, y);
            r.global_options
                .insert("NODES".into(), OptionValue::Int(nodes));
            r
        };
        // a measurement lands on the newest point, FDELAY moves it back
        let m = lower_model(&est(RawChange::Unchanged, &[("MEAS", 9.0)], 2));
        // (on a later solve the values first shift by TIME_SHIFT = 1: [2, 3, 3])
        assert!(same(&m.estimates[0].measurements, &[2.0, 3.0, 9.0]));
        assert!(same(&m.estimates[0].prior, &[2.0, 3.0, 3.0]));
        let m = lower_model(&est(
            RawChange::Unchanged,
            &[("MEAS", 9.0), ("FDELAY", 1.0)],
            2,
        ));
        assert!(same(&m.estimates[0].measurements, &[2.0, 9.0, 3.0]));
        // new data with a MEAS pending: the newest point has no value yet
        let m = lower_model(&est(RawChange::All, &[("MEAS", 9.0)], 2));
        assert!(same(&m.estimates[0].measurements, &[1.0, 2.0, nan]));
        assert!(same(&m.estimates[0].prior, &[1.0, 2.0, nan]));
        // NODES = 3: the values sit on the grid points of a window with interior nodes
        let m = lower_model(&est(RawChange::All, &[], 3));
        assert!(same(
            &m.estimates[0].measurements,
            &[1.0, nan, 2.0, nan, 3.0]
        ));
        // the stored window of the previous solve is moved by TIME_SHIFT (cycle_window)
        let mut r = est(RawChange::Unchanged, &[], 3);
        r.measurement_windows.insert(
            "y".into(),
            RawWindow {
                measurements: vec![1.0, nan, 2.0, nan, 3.0],
                prior: vec![1.0, nan, 2.0, nan, 3.0],
                solution: vec![10.0, 11.0, 12.0, 13.0, 14.0],
            },
        );
        let m = lower_model(&r);
        let (w, p) = cycle_window(&r.measurement_windows["y"], 1, 2);
        assert!(same(&m.estimates[0].measurements, &w));
        assert!(same(&m.estimates[0].prior, &p));
        assert!(same(&w, &[2.0, nan, 3.0, 3.0, 3.0]), "{w:?}");
    }

    #[test]
    fn measurement_feedback_is_rejected_for_the_wrong_classes() {
        let with_meas = |class: EntityClass, imode: i64| {
            let mut e = set_class(var("e", 1.0), class);
            e.options.insert("MEAS".into(), OptionValue::Float(2.0));
            let mut r = base();
            r.global_options
                .insert("IMODE".into(), OptionValue::Int(imode));
            if matches!(class, EntityClass::FV | EntityClass::MV) {
                r.parameters = vec![e];
            } else {
                r.variables = vec![e];
            }
            lowered_err(&r)
        };
        assert!(has(
            &with_meas(EntityClass::SV, 3),
            ErrorKind::UnsupportedFeature,
            Some("sv.meas"),
            "MEAS (measurement feedback) on this entity is not supported in IMODE 3"
        ));
        assert!(has(
            &with_meas(EntityClass::CV, 3),
            ErrorKind::UnsupportedFeature,
            Some("cv.meas"),
            "MEAS"
        ));
        let e = with_meas(EntityClass::FV, 3);
        assert!(has(
            &e,
            ErrorKind::UnsupportedFeature,
            Some("fv.meas"),
            "MEAS"
        ));
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.remediation.as_deref() == Some("set e.VALUE instead of MEAS")));
    }

    #[test]
    fn steady_state_pins_fix_and_free_variables() {
        let mut r = base();
        let mut x = var("x", 1.0);
        x.lower = Some(0.0);
        x.upper = Some(10.0);
        r.variables = vec![x];
        let bounds = |r: &RawModel| {
            let m = lower_model(r);
            let (_, v) = m.variables.iter().next().unwrap();
            (v.lower, v.upper, v.initial.clone())
        };
        r.connections = vec!["x = 3.0".into()];
        assert_eq!(bounds(&r), (3.0, 3.0, Values::Scalar(3.0)));
        // `fixed` fixes it where it is
        r.connections = vec!["x = fixed".into()];
        assert_eq!(bounds(&r), (1.0, 1.0, Values::Scalar(1.0)));
        // free gives its own bounds back
        r.connections = vec!["x = fixed".into(), "x = calculated".into()];
        assert_eq!(bounds(&r), (0.0, 10.0, Values::Scalar(1.0)));
    }

    #[test]
    fn axb_relations_and_qobj_forms() {
        let rel = |what: &str| {
            let files = [
                ("ax.txt", format!("dense,{what}\n1\n2")),
                ("ax.a.txt", "1,2".to_string()),
                ("ax.b.txt", "3".to_string()),
            ];
            let files: Vec<(&str, &str)> = files.iter().map(|(a, b)| (*a, b.as_str())).collect();
            let m = lower_model(&object_model(
                3,
                &["ax = axb"],
                &files,
                &AXB_CONNS,
                &["x1", "x2"],
            ));
            let c = &m.constraints.as_slice()[0];
            (c.lower, c.upper)
        };
        // A x - b = 0, <= 0, >= 0
        assert_eq!(rel("ax=b"), (0.0, 0.0));
        assert_eq!(rel("ax<b"), (f64::NEG_INFINITY, 0.0));
        assert_eq!(rel("ax>b"), (0.0, f64::INFINITY));
        // qobj without A is linear; rows of A that are empty add nothing; maximize flips the sense
        let q = |a: Option<&str>, sense: &str| {
            let mut files = vec![
                ("q.txt".to_string(), format!("dense,{sense}\n2")),
                ("q.b.txt".to_string(), "1\n1".to_string()),
            ];
            if let Some(a) = a {
                files.push(("q.a.txt".to_string(), a.to_string()));
            }
            let files: Vec<(&str, &str)> = files
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect();
            let m = lower_model(&object_model(
                3,
                &["q = qobj"],
                &files,
                &["x1 = q.x[1]", "x2 = q.x[2]"],
                &["x1", "x2"],
            ));
            let sense = m.objectives.iter().next().unwrap().1.sense;
            let f = CompiledModel::new(m)
                .unwrap()
                .evaluate_objective(&[1.0, 2.0], &[])
                .unwrap();
            (sense, f)
        };
        // b'x = 3
        assert_eq!(q(None, "minimize"), (Sense::Minimize, 3.0));
        // A = diag(2, 0): 1/2 * 2 * 1 + 3 = 4
        assert_eq!(q(Some("2,0\n0,0"), "minimize"), (Sense::Minimize, 4.0));
        // a maximized objective is stored negated: the value at (1, 2) is -3
        assert_eq!(q(None, "maximize"), (Sense::Maximize, -3.0));
    }

    #[test]
    fn min_max_abs_vsum_with_fixed_inputs_use_closed_forms() {
        let consts = |vals: &[(&str, f64)]| -> Vec<RawConst> {
            vals.iter()
                .map(|(n, v)| RawConst {
                    name: n.to_string(),
                    value: *v,
                    expr: None,
                })
                .collect()
        };
        // min(3, 5) = (3 + 5 - |3 - 5|) / 2 = 3
        let mut r = object_model(
            3,
            &["mn = min"],
            &[],
            &["k1 = mn.x[1]", "p = mn.x[2]", "y = mn.y"],
            &["y"],
        );
        r.constants = consts(&[("k1", 3.0)]);
        r.parameters = vec![set_class(var("p", 5.0), EntityClass::Param)];
        let c = CompiledModel::new(lower_model(&r)).unwrap();
        assert!(c.evaluate_constraints(&[3.0], &[5.0]).unwrap()[0].abs() < 1e-12);
        assert!((c.evaluate_constraints(&[4.0], &[5.0]).unwrap()[0].abs() - 1.0).abs() < 1e-12);
        // abs(-3) = 3
        let mut r = object_model(3, &["ab = abs"], &[], &["k = ab.x", "y = ab.y"], &["y"]);
        r.constants = consts(&[("k", -3.0)]);
        let c = CompiledModel::new(lower_model(&r)).unwrap();
        assert!(c.evaluate_constraints(&[3.0], &[]).unwrap()[0].abs() < 1e-12);
        // vsum: one row-sum equation y = x
        let r = object_model(
            3,
            &["vs = vsum"],
            &[],
            &["x = vs.x", "y = vs.y"],
            &["x", "y"],
        );
        let m = lower_model(&r);
        assert_eq!(m.row_sums.len(), 1);
        assert_eq!(m.constraints.len(), 1);
    }

    #[test]
    fn min_and_abs_with_movable_inputs_start_on_the_function() {
        let var_with = |name: &str, v: f64| {
            let mut e = var(name, 0.0);
            e.value = RawValue::Scalar(v);
            e
        };
        let initial = |m: &Model, n: &str| {
            m.variables
                .iter()
                .find(|(_, v)| v.name == n)
                .unwrap_or_else(|| panic!("no variable {n}"))
                .1
                .initial
                .clone()
        };
        // min(2, 0.5): y0 = 0.5, slacks s1 = 2 - 0.5, s2 = 0
        let mut r = object_model(
            3,
            &["mn = min"],
            &[],
            &["a = mn.x[1]", "p = mn.x[2]", "y = mn.y"],
            &["a", "y"],
        );
        r.variables[0] = var_with("a", 2.0);
        r.parameters = vec![{
            let mut p = set_class(var("p", 0.5), EntityClass::FV);
            p.options.insert("STATUS".into(), OptionValue::Int(1));
            p
        }];
        let m = lower_model(&r);
        assert_eq!(initial(&m, "y"), Values::Scalar(0.5));
        assert_eq!(initial(&m, "mn.s1"), Values::Scalar(1.5));
        assert_eq!(initial(&m, "mn.s2"), Values::Scalar(0.0));
        assert_eq!(m.complementarity.len(), 1);
        // abs(-2): y0 = 2, s1 = max(x, 0) = 0, s2 = max(-x, 0) = 2; dynamic: trajectories
        let mut r = object_model(
            4,
            &["ab = abs"],
            &[],
            &["a = ab.x", "y = ab.y"],
            &["a", "y"],
        );
        r.variables[0] = var_with("a", -2.0);
        let m = lower_model(&r);
        assert_eq!(initial(&m, "y"), Values::Trajectory(vec![2.0; 3]));
        assert_eq!(initial(&m, "ab.s1"), Values::Trajectory(vec![0.0; 3]));
        assert_eq!(initial(&m, "ab.s2"), Values::Trajectory(vec![2.0; 3]));
        // x = s1 - s2, y = s1 + s2 and the complementarity row w = s1 s2
        assert_eq!(m.constraints.len(), 3);
        // min with two variable inputs uses the slack form too: x_i - y = s_i
        let r = object_model(
            3,
            &["mn = min"],
            &[],
            &["a = mn.x[1]", "b = mn.x[2]", "y = mn.y"],
            &["a", "b", "y"],
        );
        // x1 - y = s1, x2 - y = s2 and the complementarity row
        assert_eq!(lower_model(&r).constraints.len(), 3);
    }

    #[test]
    fn bspline_from_knots_and_coefficients() {
        // degree 1 in x and y, knots [0, 0, 1, 1] and the coefficients of z = x + y at the four
        // corners: the surface is the plane, so z - S(x, y) vanishes at (0.25, 0.5, 0.75).
        let r = bs_model(&[
            ("bs_info.csv", "1,1,0.0"),
            ("bs_tx.csv", "0,0,1,1"),
            ("bs_ty.csv", "0,0,1,1"),
            ("bs_c.csv", "0,1,1,2"),
        ]);
        let res = table_residual(&r, &[0.25, 0.5, 0.75]);
        assert!(res[0].abs() < 1e-12, "{res:?}");
        let res = table_residual(&r, &[0.25, 0.5, 1.0]);
        assert!((res[0] - 0.25).abs() < 1e-12, "{res:?}");
    }

    #[test]
    fn sum_object_accepts_a_parameter_port() {
        // a sum port may be connected to a parameter
        let mut r = base();
        r.parameters = vec![set_class(var("p", 2.0), EntityClass::Param)];
        r.variables = vec![var("y", 0.0)];
        r.objects = vec!["sum_1 = sum(1)".into()];
        r.connections = vec!["p = sum_1.x[1]".into(), "y = sum_1.y".into()];
        let c = CompiledModel::new(lower_model(&r)).unwrap();
        // variables [y], parameters [p = 2]: y - p = 0 at y = 2
        assert!(c.evaluate_constraints(&[2.0], &[2.0]).unwrap()[0].abs() < 1e-12);
    }

    #[test]
    fn nan_bounds_are_rejected_for_variables_and_decisions() {
        // The adapter captures an array or symbolic LOWER/UPPER as NaN.
        let mut r = base();
        let mut x = var("x", 1.5);
        x.lower = Some(f64::NAN);
        r.variables = vec![x];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "variable x",
            "LOWER must be a number"
        ));
        let mut r = base();
        let mut p = var("p", 1.0);
        p.class = EntityClass::FV;
        p.options.insert("STATUS".into(), OptionValue::Int(1));
        p.upper = Some(f64::NAN);
        r.parameters = vec![p];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "parameter p",
            "UPPER must be a number"
        ));
    }

    #[test]
    fn text_option_values_are_rejected() {
        let mut r = base();
        r.global_options
            .insert("IMODE".into(), OptionValue::Str("6".into()));
        let mut x = var("x", 1.0);
        x.options
            .insert("STATUS".into(), OptionValue::Str("on".into()));
        r.variables = vec![x];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "m.options.IMODE",
            "must be a number, got \"6\""
        ));
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "variable x",
            "option STATUS must be a number, got \"on\""
        ));
        // Non-text values of options lowering does not read as numbers are left alone.
        let mut r = base();
        r.global_options
            .insert("SOLVER_EXTENSION".into(), OptionValue::Str("RUST".into()));
        r.variables = vec![var("x", 1.0)];
        assert!(lower(&r, LowerPurpose::Evaluate).is_ok());
    }

    #[test]
    fn direct_ast_lowering_matches_math_without_parsing() {
        let mut r = base();
        r.constants = vec![
            RawConst {
                name: "k0".into(),
                value: 4.0,
                expr: None,
            },
            RawConst {
                name: "k1".into(),
                value: f64::NAN,
                expr: Some(RawExpr {
                    ops: vec![
                        RawOp::Name("k0".into()),
                        RawOp::Num(2.0),
                        RawOp::Binary(BinaryOp::Div, 0, 1),
                    ],
                    root: 2,
                }),
            },
        ];
        r.variables = vec![var("v1", 2.0), var("v2", 3.0)];
        r.intermediates = vec![RawIntermediate {
            name: "i0".into(),
            expr: RawExpr {
                ops: vec![
                    RawOp::Name("v1".into()),
                    RawOp::Name("k1".into()),
                    RawOp::Binary(BinaryOp::Pow, 0, 1),
                ],
                root: 2,
            },
        }];
        // i0 + v2 = 7  =>  2^2 + 3 - 7 = 0
        r.equations = vec![RawEquation {
            ops: vec![
                RawOp::Name("i0".into()),
                RawOp::Name("v2".into()),
                RawOp::Binary(BinaryOp::Add, 0, 1),
                RawOp::Num(7.0),
            ],
            lhs: 2,
            rel: Some(Rel::Eq),
            rhs: 3,
            tier: None,
            weight: 1.0,
        }];
        // minimize sin(v1) + (-v2)
        r.objectives = vec![RawObjective {
            sense: ObjSense::Minimize,
            ops: vec![
                RawOp::Name("v1".into()),
                RawOp::Call("sin".into(), 0),
                RawOp::Name("v2".into()),
                RawOp::Neg(2),
                RawOp::Binary(BinaryOp::Add, 1, 3),
            ],
            root: 4,
        }];

        let m = lower(&r, LowerPurpose::Evaluate).unwrap();
        let c = CompiledModel::new(m).unwrap();
        let x = c.model().initial_point().unwrap();
        let p = c.model().parameter_point().unwrap();
        let con = c.evaluate_constraints(&x, &p).unwrap();
        assert!((con[0] - 0.0).abs() < 1e-12);
        let obj = c.evaluate_objective(&x, &p).unwrap();
        assert!((obj - (2.0_f64.sin() - 3.0)).abs() < 1e-12);
        let inter = c.evaluate_intermediates(&x, &p).unwrap();
        assert!((inter[0] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn direct_ast_reports_diagnostics_cleanly() {
        // Missing relational operator in equation
        let mut r = base();
        r.variables = vec![var("x", 1.0)];
        r.equations = vec![RawEquation {
            ops: vec![RawOp::Name("x".into())],
            lhs: 0,
            rel: None,
            rhs: 0,
            tier: None,
            weight: 1.0,
        }];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::ParseError,
            "equation 1",
            "no relational operator"
        ));

        // Nested relational operator in equation
        let mut r = base();
        r.variables = vec![var("x", 1.0), var("y", 2.0)];
        r.equations = vec![RawEquation {
            ops: vec![
                RawOp::Name("x".into()),
                RawOp::Name("y".into()),
                RawOp::Rel(Rel::Lt, 0, 1),
                RawOp::Num(3.0),
            ],
            lhs: 2,
            rel: Some(Rel::Lt),
            rhs: 3,
            tier: None,
            weight: 1.0,
        }];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::ParseError,
            "equation 1",
            "more than one relational operator"
        ));

        // Unknown function in objective
        let mut r = base();
        r.variables = vec![var("x", 1.0)];
        r.objectives = vec![RawObjective {
            sense: ObjSense::Minimize,
            ops: vec![RawOp::Name("x".into()), RawOp::Call("bogus".into(), 0)],
            root: 1,
        }];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::UnsupportedFeature,
            "objective 1",
            "unknown or unsupported function 'bogus'"
        ));

        // Non-topological AST index must return InvalidModel, never panic
        let mut r = base();
        r.variables = vec![var("x", 1.0)];
        r.intermediates = vec![RawIntermediate {
            name: "i0".into(),
            expr: RawExpr {
                ops: vec![RawOp::Binary(BinaryOp::Add, 0, 0)],
                root: 0,
            },
        }];
        let e = lowered_err(&r);
        assert!(has_entity(
            &e,
            ErrorKind::InvalidModel,
            "intermediate i0",
            "not topologically ordered"
        ));
    }

    #[test]
    fn direct_ast_handles_deep_chain_without_recursion() {
        let n = 50_000usize;
        let mut ops = Vec::with_capacity(2 * n + 2);
        ops.push(RawOp::Name("x".into()));
        let mut cur = 0usize;
        for _ in 0..n {
            let one = ops.len();
            ops.push(RawOp::Num(1.0));
            let add = ops.len();
            ops.push(RawOp::Binary(BinaryOp::Add, cur, one));
            cur = add;
        }
        let rhs = ops.len();
        ops.push(RawOp::Num(n as f64));

        let mut r = base();
        r.variables = vec![var("x", 2.5)];
        r.equations = vec![RawEquation {
            ops,
            lhs: cur,
            rel: Some(Rel::Eq),
            rhs,
            tier: None,
            weight: 1.0,
        }];
        let m = lower(&r, LowerPurpose::Evaluate).unwrap();
        let c = CompiledModel::new(m).unwrap();
        let x = c.model().initial_point().unwrap();
        let p = c.model().parameter_point().unwrap();
        let con = c.evaluate_constraints(&x, &p).unwrap();
        assert!((con[0] - 2.5).abs() < 1e-9);
    }

    #[test]
    fn dmc_solver_options_are_parsed_and_validated() {
        let mut r = base();
        r.solver_options = vec![
            "domain_guard off".into(),
            "model_reduce off".into(),
            "sqrt_reformulation smooth".into(),
            "tier_strategy iterative-release".into(),
            "equation_give_up on".into(),
            "control_horizon 6".into(),
            "move_blocking 1,1,2,4".into(),
            "warm_start_mu 1e-4".into(),
        ];
        let mut diags = Vec::new();
        minlp_settings(&r, &mut diags);
        assert!(diags.is_empty(), "{diags:?}");
        let s = dmc_solver_settings(&r);
        assert!(!s.domain_guard);
        assert!(!s.model_reduce.enabled);
        assert_eq!(
            s.domain_guard_options.sqrt_reformulation,
            SqrtReformulation::SmoothAux
        );
        assert_eq!(s.tier_options.strategy, TierStrategy::IterativeRelease);
        assert_eq!(
            s.tier_options.auto_release,
            EquationGiveUpPolicy::UserEquations
        );
        assert_eq!(s.control_horizon, Some(6));
        assert_eq!(s.move_blocks, vec![1, 1, 2, 4]);
        assert_eq!(s.warm_start_mu, Some(1e-4));

        for (opt, expected) in [
            ("equation_give_up off", EquationGiveUpPolicy::Off),
            (
                "equation_give_up inequalities",
                EquationGiveUpPolicy::Inequalities,
            ),
            (
                "equation_give_up equations",
                EquationGiveUpPolicy::UserEquations,
            ),
            (
                "equation_give_up all",
                EquationGiveUpPolicy::AllExceptImmutable,
            ),
        ] {
            let mut r_pol = base();
            r_pol.solver_options = vec![opt.into()];
            let mut d = Vec::new();
            minlp_settings(&r_pol, &mut d);
            assert!(d.is_empty(), "unexpected diagnostic for {opt:?}: {d:?}");
            assert_eq!(
                dmc_solver_settings(&r_pol).tier_options.auto_release,
                expected
            );
        }

        // REDUCE global option enables explicit intermediate elimination; solver_options overrides it.
        let mut r_red = base();
        r_red
            .global_options
            .insert("REDUCE".into(), OptionValue::Int(4));
        assert_eq!(dmc_solver_settings(&r_red).elimination_options.passes, 4);
        r_red.solver_options = vec![
            "intermediate_elimination off".into(),
            "intermediate_max_vars 8".into(),
        ];
        let mut d_red = Vec::new();
        minlp_settings(&r_red, &mut d_red);
        assert!(d_red.is_empty(), "{d_red:?}");
        let s_red = dmc_solver_settings(&r_red);
        assert_eq!(s_red.elimination_options.passes, 0);
        assert_eq!(s_red.elimination_options.max_rhs_vars, 8);
        r_red.solver_options = vec!["intermediate_elimination 6".into()];
        assert_eq!(dmc_solver_settings(&r_red).elimination_options.passes, 6);
        r_red.solver_options = vec!["intermediate_elimination on".into()];
        assert_eq!(
            dmc_solver_settings(&r_red).elimination_options.passes,
            gekko_rs_core::eliminate::DEFAULT_ELIMINATION_PASSES
        );

        // Invalid values are rejected with diagnostics.
        for bad in [
            "domain_guard maybe",
            "model_reduce maybe",
            "intermediate_elimination maybe",
            "intermediate_elimination -1",
            "intermediate_max_vars 0",
            "sqrt_reformulation cubic",
            "tier_strategy greedy",
            "equation_give_up random",
            "control_horizon 0",
            "move_blocking 1,0,2",
            "warm_start_mu -1",
        ] {
            let mut r2 = base();
            r2.solver_options = vec![bad.into()];
            let mut d = Vec::new();
            minlp_settings(&r2, &mut d);
            assert!(!d.is_empty(), "expected diagnostic for {bad:?}");
        }
    }

    #[test]
    fn cv_tier_lifts_bounds_to_prioritized_soft_constraints_and_fstatus_filters_bias() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(6));
        r.global_options
            .insert("CYCLECOUNT".into(), OptionValue::Int(1));
        r.time = Some(vec![0.0, 1.0, 2.0, 3.0]);
        let mut u = RawEntity {
            name: "u".into(),
            class: EntityClass::MV,
            integer: false,
            value: RawValue::Scalar(1.0),
            change: RawChange::Unchanged,
            lower: Some(0.0),
            upper: Some(10.0),
            options: BTreeMap::new(),
        };
        u.options.insert("STATUS".into(), OptionValue::Int(1));
        let mut y = RawEntity {
            name: "y".into(),
            class: EntityClass::CV,
            integer: false,
            value: RawValue::Array(vec![10.0, 10.0, 10.0, 10.0]),
            change: RawChange::Unchanged,
            lower: Some(8.0),
            upper: Some(12.0),
            options: BTreeMap::new(),
        };
        y.options.insert("STATUS".into(), OptionValue::Int(1));
        y.options.insert("TIER".into(), OptionValue::Int(1));
        y.options.insert("FSTATUS".into(), OptionValue::Float(0.5));
        y.options.insert("BIAS".into(), OptionValue::Float(2.0));
        y.options.insert("MEAS".into(), OptionValue::Float(14.0));
        r.parameters = vec![u];
        r.variables = vec![y];
        r.equations = vec![RawEquation {
            ops: vec![RawOp::Name("y".into()), RawOp::Name("u".into())],
            lhs: 0,
            rel: Some(Rel::Eq),
            rhs: 1,
            tier: None,
            weight: 1.0,
        }];
        r.solver_options = vec!["control_horizon 2".into()];

        let (dyn_m, tr) = lower_dynamic_parts(&r, LowerPurpose::Solve).unwrap();
        // Hard variable bounds omitted on tiered CV; soft tiered constraints emitted instead.
        assert!(dyn_m.variables[VariableId(0)].lower.is_infinite());
        assert!(dyn_m.variables[VariableId(0)].upper.is_infinite());
        // Filtered bias: 0.5 * (14 - 10) + 0.5 * 2 = 3.0.
        assert!((dyn_m.controls[0].spec.bias - 3.0).abs() < 1e-12);
        assert_eq!(dyn_m.controls[0].spec.tier, Some(1));
        // Transcribed model carries soft tiered constraints and honors control_horizon = 2.
        assert!(tr.model.has_tiered_constraints());
        let mv_ids = tr.decisions[0].as_ref().unwrap();
        assert_eq!(
            mv_ids[2], mv_ids[3],
            "control_horizon = 2 holds u[2] at t_3"
        );
    }

    #[test]
    fn equation_tier_and_weight_lower_in_steady_and_dynamic_modes() {
        // Steady-state IMODE 3 with explicit tiered equations.
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(3));
        r.variables = vec![var("x", 1.0)];
        let mut eq1 = teq(tid("x"), Rel::Ge, tn(5.0));
        eq1.tier = Some(1);
        eq1.weight = 4.0;
        let mut eq2 = teq(tid("x"), Rel::Le, tn(2.0));
        eq2.tier = Some(2);
        eq2.weight = 0.5;
        r.equations = vec![eq1, eq2];

        let m = lower(&r, LowerPurpose::Solve).unwrap();
        assert!(m.has_tiered_constraints());
        assert_eq!(m.constraints[gekko_rs_core::EquationId(0)].tier(), Some(1));
        assert!((m.constraints[gekko_rs_core::EquationId(0)].priority_weight - 4.0).abs() < 1e-12);
        assert_eq!(m.constraints[gekko_rs_core::EquationId(1)].tier(), Some(2));
        assert!((m.constraints[gekko_rs_core::EquationId(1)].priority_weight - 0.5).abs() < 1e-12);

        // Invalid equation weight is rejected cleanly with InvalidModel.
        let mut r_bad = r.clone();
        r_bad.equations[0].weight = -1.0;
        let err = lowered_err(&r_bad);
        assert!(has_entity(
            &err,
            ErrorKind::InvalidModel,
            "equation 1",
            "priority weight"
        ));

        // Dynamic IMODE 6: equation tier propagates across every transcribed collocation node!
        let mut rd = base();
        rd.global_options
            .insert("IMODE".into(), OptionValue::Int(6));
        rd.time = Some(vec![0.0, 1.0, 2.0]);
        let mut u = RawEntity {
            name: "u".into(),
            class: EntityClass::MV,
            integer: false,
            value: RawValue::Scalar(0.0),
            change: RawChange::Unchanged,
            lower: Some(0.0),
            upper: Some(1.0),
            options: BTreeMap::new(),
        };
        u.options.insert("STATUS".into(), OptionValue::Int(1));
        let x = RawEntity {
            name: "x".into(),
            class: EntityClass::Var,
            integer: false,
            value: RawValue::Array(vec![0.0, 0.0, 0.0]),
            change: RawChange::Unchanged,
            lower: None,
            upper: None,
            options: BTreeMap::new(),
        };
        rd.parameters = vec![u];
        rd.variables = vec![x];
        let ode = teq(tdt("x"), Rel::Eq, tid("u"));
        let mut soft_eq = teq(tid("x"), Rel::Ge, tn(5.0));
        soft_eq.tier = Some(2);
        soft_eq.weight = 2.5;
        rd.equations = vec![ode, soft_eq];

        let (_dyn_m, tr) = lower_dynamic_parts(&rd, LowerPurpose::Solve).unwrap();
        assert!(tr.model.has_tiered_constraints());
        let tiered_rows: Vec<_> = tr
            .model
            .constraints
            .values()
            .filter(|c| c.tier() == Some(2))
            .collect();
        assert!(
            tiered_rows.len() >= 2,
            "expected tiered equation replicated across dynamic horizon nodes, got {}",
            tiered_rows.len()
        );
        assert!(tiered_rows
            .iter()
            .all(|c| (c.priority_weight - 2.5).abs() < 1e-12));
        // ODE equation stays hard with ConstraintRole::Dynamics!
        assert!(tr.model.constraints.values().any(|c| c.role
            == gekko_rs_core::model::ConstraintRole::Dynamics
            && c.tier().is_none()));
    }

    #[test]
    fn active_set_solver_options_parse_and_validate() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(3));
        r.variables = vec![var("x", 1.0)];
        r.solver_options = vec![
            "algorithm active-set".into(),
            "active_set_strategy pdas".into(),
            "active_set_max_minor 40".into(),
            "active_set_tol 1e-7".into(),
            "active_set_drop_tol 0.2".into(),
            "active_set_soc off".into(),
        ];
        lower(&r, LowerPurpose::Solve).unwrap();
        let cfg = active_set_settings(&r);
        assert_eq!(cfg.algorithm, gekko_rs_solvers::Algorithm::ActiveSet);
        assert_eq!(
            cfg.options.strategy,
            gekko_rs_solvers::ActiveSetStrategy::Pdas
        );
        assert_eq!(cfg.options.max_minor_iter, 40);
        assert!((cfg.options.active_tol - 1e-7).abs() < 1e-15);
        assert!((cfg.options.drop_tol - 0.2).abs() < 1e-15);
        assert!(!cfg.options.soc);

        let mut bad = r.clone();
        bad.solver_options = vec!["active_set_strategy unknown".into()];
        let err = lowered_err(&bad);
        assert!(has_entity(
            &err,
            ErrorKind::UnsupportedFeature,
            "m.solver_options",
            "hybrid"
        ));
    }

    #[test]
    fn semi_active_solver_options_parse_and_validate() {
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(3));
        r.variables = vec![var("x", 1.0)];
        r.solver_options = vec![
            "algorithm semi-active".into(),
            "semi_active_active_tol 5e-4".into(),
            "semi_active_inactive_tol 0.25".into(),
            "semi_active_enter_tol 2e-2".into(),
            "semi_active_max_switches 5".into(),
            "semi_active_init_inactive off".into(),
        ];
        lower(&r, LowerPurpose::Solve).unwrap();
        let cfg = active_set_settings(&r);
        assert_eq!(cfg.algorithm, gekko_rs_solvers::Algorithm::SemiActive);
        assert!((cfg.semi_active.active_tol - 5e-4).abs() < 1e-15);
        assert!((cfg.semi_active.inactive_tol - 0.25).abs() < 1e-15);
        assert!((cfg.semi_active.enter_tol - 2e-2).abs() < 1e-15);
        assert_eq!(cfg.semi_active.max_switches, 5);
        assert!(!cfg.semi_active.init_inactive);

        for bad_opt in [
            "semi_active_active_tol 0",
            "semi_active_inactive_tol -0.1",
            "semi_active_enter_tol 0",
            "semi_active_max_switches 0",
            "semi_active_init_inactive maybe",
        ] {
            let mut bad = r.clone();
            bad.solver_options = vec![bad_opt.into()];
            let err = lowered_err(&bad);
            assert!(has_entity(
                &err,
                ErrorKind::UnsupportedFeature,
                "m.solver_options",
                "expected"
            ));
        }
    }
}
