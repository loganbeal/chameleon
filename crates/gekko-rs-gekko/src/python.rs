//! PyO3 bindings, exposed as `gekko_rust._native` (feature `python`).
//!
//! The Python adapter (`python/gekko_rust/model_adapter.py`) hands over plain Python data
//! (dicts, lists, str, float); this module converts it natively into a [`RawModel`] (no JSON in
//! the hot path, ADR-0006). Every entry point catches Rust panics and converts them into
//! `gekko_rust.InternalError` (spec §18): no panic crosses the FFI boundary.

use crate::lower::{
    active_set_settings, check, cold_start, connection_aliases, data_rows, higher_order_settings,
    imode, lower, lower_dynamic_parts, minlp_settings, next_reference_start, shooting_settings,
    ActiveSetSettings, HigherOrderSettings, LowerPurpose, ShootingHessian,
};
use crate::raw::*;
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError as CoreError};
use gekko_rs_core::expr::BinaryOp;
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::integrate::{Dae, IntegratorOptions, Method, TIME_LIMIT_MESSAGE};
use gekko_rs_solvers::minlp::{solve_minlp, MinlpOptions, MinlpStats};
use gekko_rs_solvers::multistart::{solve_multistart, MultiStartStats};
use gekko_rs_solvers::nlp::Nlp;
use gekko_rs_solvers::sequential::sequential_start;
use gekko_rs_solvers::shooting::{simulate_shooting, solve_bvp, Shooting, ShootingResult};
use gekko_rs_solvers::shooting_ocp::{
    solve_shooting, HessianMode, InputSource, OcpLayout, ShootingOcp,
};
use gekko_rs_solvers::{
    ActiveSetStrategy, Algorithm, HessianApproximation, HigherOrderGate, LinearSolver, MuStrategy,
    SolveOptions, SolveStatus, StepMethod, ThirdOrderSource, DEFAULT_LBFGS_HISTORY,
    DEFAULT_THIRD_ORDER_HISTORY,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

create_exception!(
    _native,
    ChameleonError,
    PyException,
    "Base class of all chameleon errors."
);
create_exception!(
    _native,
    ModelError,
    ChameleonError,
    "The model cannot be compiled (invalid or unsupported)."
);
create_exception!(
    _native,
    ParseError,
    ModelError,
    "A GEKKO expression or AST is malformed."
);
create_exception!(
    _native,
    UnsupportedFeatureError,
    ModelError,
    "The model uses a feature outside the supported scope."
);
create_exception!(
    _native,
    DomainEvaluationError,
    ChameleonError,
    "A function was evaluated outside its domain."
);
create_exception!(
    _native,
    InternalError,
    ChameleonError,
    "A defect in chameleon itself. Please report it."
);

fn diag_to_py<'py>(py: Python<'py>, d: &Diagnostic) -> PyResult<Bound<'py, PyDict>> {
    let o = PyDict::new(py);
    o.set_item("kind", d.kind.as_str())?;
    o.set_item("message", &d.message)?;
    o.set_item("entity", &d.entity)?;
    o.set_item("source", &d.source)?;
    o.set_item("span", d.span)?;
    o.set_item("remediation", &d.remediation)?;
    o.set_item("feature", &d.feature)?;
    o.set_item("text", d.to_string())?;
    Ok(o)
}

fn model_error_to_py(py: Python<'_>, e: &CoreError) -> PyErr {
    let msg = e.to_string();
    let err = match e.kind() {
        ErrorKind::ParseError => ParseError::new_err(msg),
        ErrorKind::UnsupportedFeature => UnsupportedFeatureError::new_err(msg),
        ErrorKind::DomainEvaluationError => DomainEvaluationError::new_err(msg),
        ErrorKind::InternalError => InternalError::new_err(msg),
        ErrorKind::DimensionMismatch => PyValueError::new_err(msg),
        _ => ModelError::new_err(msg),
    };
    if let Ok(list) = e
        .diagnostics
        .iter()
        .map(|d| diag_to_py(py, d))
        .collect::<PyResult<Vec<_>>>()
    {
        let _ = err.value(py).setattr("diagnostics", list);
    }
    err
}

/// Run `f`, converting panics into `InternalError`.
fn guarded<T>(f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            let what = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            Err(InternalError::new_err(format!(
                "internal error (Rust panic): {what}"
            )))
        }
    }
}

// ---- dict → RawModel -----------------------------------------------------------------------

fn item<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?
        .ok_or_else(|| PyTypeError::new_err(format!("raw model is missing key '{k}'")))
}

fn str_list(v: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    v.extract()
}

fn opt_f64(v: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if v.is_none() {
        Ok(None)
    } else {
        Ok(Some(v.extract()?))
    }
}

/// Extract a `Vec<f64>` from either raw little-endian IEEE-754 `bytes` (zero Python float
/// unboxing) or a regular Python sequence (`list`/`tuple`).
fn f64_vec_from_py(v: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(b) = v.downcast::<PyBytes>() {
        let raw = b.as_bytes();
        if raw.len() % 8 != 0 {
            return Err(PyValueError::new_err(format!(
                "f64 byte buffer length {} is not a multiple of 8",
                raw.len()
            )));
        }
        let mut out = Vec::with_capacity(raw.len() / 8);
        for chunk in raw.chunks_exact(8) {
            out.push(f64::from_le_bytes(chunk.try_into().expect("8 bytes")));
        }
        Ok(out)
    } else {
        v.extract()
    }
}

/// Pack `&[f64]` into a contiguous little-endian IEEE-754 `bytes` object (no per-element Python
/// float boxing; directly consumable via `numpy.frombuffer(..., dtype='<f8')`).
fn f64_slice_to_pybytes<'py>(py: Python<'py>, xs: &[f64]) -> Bound<'py, PyBytes> {
    let mut buf = Vec::with_capacity(xs.len() * 8);
    for &x in xs {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new(py, &buf)
}

fn option_value(v: &Bound<'_, PyAny>) -> PyResult<OptionValue> {
    if v.is_instance_of::<PyBool>() {
        Ok(OptionValue::Bool(v.extract()?))
    } else if v.is_instance_of::<PyInt>() {
        match v.extract::<i64>() {
            Ok(i) => Ok(OptionValue::Int(i)),
            Err(_) => Ok(OptionValue::Float(v.extract()?)),
        }
    } else if v.is_instance_of::<PyFloat>() {
        Ok(OptionValue::Float(v.extract()?))
    } else if v.is_instance_of::<PyString>() {
        Ok(OptionValue::Str(v.extract()?))
    } else if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
        Ok(OptionValue::Array(v.extract()?))
    } else {
        Ok(OptionValue::Str(v.str()?.to_string()))
    }
}

fn options(v: &Bound<'_, PyAny>) -> PyResult<BTreeMap<String, OptionValue>> {
    let d = v.downcast::<PyDict>()?;
    let mut m = BTreeMap::new();
    for (k, val) in d.iter() {
        m.insert(k.extract::<String>()?, option_value(&val)?);
    }
    Ok(m)
}

fn rel_from_str(s: &str) -> PyResult<Rel> {
    match s {
        "=" => Ok(Rel::Eq),
        "<" => Ok(Rel::Lt),
        "<=" => Ok(Rel::Le),
        ">" => Ok(Rel::Gt),
        ">=" => Ok(Rel::Ge),
        other => Err(PyValueError::new_err(format!(
            "unknown relational operator '{other}'"
        ))),
    }
}

fn raw_op_from_seq<'py>(items: &[Bound<'py, PyAny>]) -> PyResult<RawOp> {
    if items.is_empty() {
        return Err(PyValueError::new_err("empty operation in AST"));
    }
    let tag_str = items[0].downcast::<PyString>()?;
    let tag_cow = tag_str.to_cow()?;
    let tag: &str = tag_cow.as_ref();
    match tag {
        "num" => {
            if items.len() != 2 {
                return Err(PyValueError::new_err("'num' op expects 2 items"));
            }
            Ok(RawOp::Num(items[1].extract()?))
        }
        "name" => {
            if items.len() != 2 {
                return Err(PyValueError::new_err("'name' op expects 2 items"));
            }
            Ok(RawOp::Name(items[1].extract()?))
        }
        "deriv" => {
            if items.len() != 2 {
                return Err(PyValueError::new_err("'deriv' op expects 2 items"));
            }
            Ok(RawOp::Deriv(items[1].extract()?))
        }
        "neg" => {
            if items.len() != 2 {
                return Err(PyValueError::new_err("'neg' op expects 2 items"));
            }
            Ok(RawOp::Neg(items[1].extract()?))
        }
        "+" | "-" | "*" | "/" | "^" => {
            if items.len() != 3 {
                return Err(PyValueError::new_err(format!("'{tag}' op expects 3 items")));
            }
            let bin = match tag {
                "+" => BinaryOp::Add,
                "-" => BinaryOp::Sub,
                "*" => BinaryOp::Mul,
                "/" => BinaryOp::Div,
                _ => BinaryOp::Pow,
            };
            Ok(RawOp::Binary(bin, items[1].extract()?, items[2].extract()?))
        }
        "call" => {
            if items.len() != 3 {
                return Err(PyValueError::new_err("'call' op expects 3 items"));
            }
            Ok(RawOp::Call(items[1].extract()?, items[2].extract()?))
        }
        "rel" => {
            if items.len() != 4 {
                return Err(PyValueError::new_err("'rel' op expects 4 items"));
            }
            let rel_str = items[1].downcast::<PyString>()?;
            let rel_cow = rel_str.to_cow()?;
            let rel = rel_from_str(rel_cow.as_ref())?;
            Ok(RawOp::Rel(rel, items[2].extract()?, items[3].extract()?))
        }
        other => Err(PyValueError::new_err(format!("unknown AST op '{other}'"))),
    }
}

fn raw_ops_from_py(v: &Bound<'_, PyAny>) -> PyResult<Vec<RawOp>> {
    let mut ops = Vec::new();
    let mut buf = Vec::with_capacity(4);
    for entry in v.try_iter()? {
        let entry = entry?;
        buf.clear();
        if let Ok(tup) = entry.downcast::<PyTuple>() {
            for item in tup.iter() {
                buf.push(item);
            }
        } else if let Ok(lst) = entry.downcast::<PyList>() {
            for item in lst.iter() {
                buf.push(item);
            }
        } else {
            return Err(PyTypeError::new_err(
                "AST operation must be a tuple or list",
            ));
        }
        ops.push(raw_op_from_seq(&buf)?);
    }
    Ok(ops)
}

fn raw_expr_from_py(v: &Bound<'_, PyAny>) -> PyResult<RawExpr> {
    let d = v.downcast::<PyDict>()?;
    Ok(RawExpr {
        ops: raw_ops_from_py(&item(d, "ops")?)?,
        root: item(d, "root")?.extract()?,
    })
}

fn raw_equation_from_py(v: &Bound<'_, PyAny>) -> PyResult<RawEquation> {
    let d = v.downcast::<PyDict>()?;
    let rel_val = item(d, "rel")?;
    let rel = if rel_val.is_none() {
        None
    } else {
        let s = rel_val.downcast::<PyString>()?;
        let rel_cow = s.to_cow()?;
        Some(rel_from_str(rel_cow.as_ref())?)
    };
    let tier = match d.get_item("tier")? {
        Some(t) if !t.is_none() => {
            let v: i64 = t.extract()?;
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "equation tier must be a non-negative integer, got {v}"
                )));
            }
            if v == 0 {
                None
            } else {
                Some(v as u32)
            }
        }
        _ => None,
    };
    let weight = match d.get_item("weight")? {
        Some(w) if !w.is_none() => w.extract::<f64>()?,
        _ => 1.0,
    };
    Ok(RawEquation {
        ops: raw_ops_from_py(&item(d, "ops")?)?,
        lhs: item(d, "lhs")?.extract()?,
        rel,
        rhs: item(d, "rhs")?.extract()?,
        tier,
        weight,
    })
}

fn raw_objective_from_py(v: &Bound<'_, PyAny>) -> PyResult<RawObjective> {
    let d = v.downcast::<PyDict>()?;
    let sense_val = item(d, "sense")?;
    let sense_str = sense_val.downcast::<PyString>()?;
    let sense_cow = sense_str.to_cow()?;
    let sense = match sense_cow.as_ref() {
        "minimize" => ObjSense::Minimize,
        "maximize" => ObjSense::Maximize,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown objective sense '{other}'"
            )))
        }
    };
    Ok(RawObjective {
        sense,
        ops: raw_ops_from_py(&item(d, "ops")?)?,
        root: item(d, "root")?.extract()?,
    })
}

fn entity(v: &Bound<'_, PyAny>) -> PyResult<RawEntity> {
    let d = v.downcast::<PyDict>()?;
    let class: String = item(d, "class")?.extract()?;
    let class = match class.as_str() {
        "Param" => EntityClass::Param,
        "FV" => EntityClass::FV,
        "MV" => EntityClass::MV,
        "Var" => EntityClass::Var,
        "SV" => EntityClass::SV,
        "CV" => EntityClass::CV,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown entity class '{other}'"
            )))
        }
    };
    let val = item(d, "value")?;
    let value = if val.is_instance_of::<PyDict>() {
        RawValue::Symbolic(raw_expr_from_py(&val)?)
    } else if val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyList>()
        || val.is_instance_of::<PyTuple>()
    {
        RawValue::Array(f64_vec_from_py(&val)?)
    } else {
        RawValue::Scalar(val.extract()?)
    };
    let ch = item(d, "change")?;
    let change = if ch.is_instance_of::<PyBool>() {
        if ch.extract::<bool>()? {
            RawChange::All
        } else {
            RawChange::Unchanged
        }
    } else {
        RawChange::Indices(ch.extract()?)
    };
    Ok(RawEntity {
        name: item(d, "name")?.extract()?,
        class,
        integer: item(d, "integer")?.extract()?,
        value,
        change,
        lower: opt_f64(&item(d, "lower")?)?,
        upper: opt_f64(&item(d, "upper")?)?,
        options: options(&item(d, "options")?)?,
    })
}

fn raw_from_py(d: &Bound<'_, PyDict>) -> PyResult<RawModel> {
    let src = item(d, "source")?;
    let src = src.downcast::<PyDict>()?;
    let mut constants = Vec::new();
    for c in item(d, "constants")?.try_iter()? {
        let c = c?;
        let c = c.downcast::<PyDict>()?;
        let v = item(c, "value")?;
        let (value, expr) = if v.is_instance_of::<PyDict>() {
            (f64::NAN, Some(raw_expr_from_py(&v)?))
        } else {
            (v.extract::<f64>()?, None)
        };
        constants.push(RawConst {
            name: item(c, "name")?.extract()?,
            value,
            expr,
        });
    }
    let mut intermediates = Vec::new();
    for c in item(d, "intermediates")?.try_iter()? {
        let c = c?;
        let c = c.downcast::<PyDict>()?;
        intermediates.push(RawIntermediate {
            name: item(c, "name")?.extract()?,
            expr: raw_expr_from_py(&item(c, "expr")?)?,
        });
    }
    let equations = item(d, "equations")?
        .try_iter()?
        .map(|e| raw_equation_from_py(&e?))
        .collect::<PyResult<Vec<_>>>()?;
    let objectives = item(d, "objectives")?
        .try_iter()?
        .map(|o| raw_objective_from_py(&o?))
        .collect::<PyResult<Vec<_>>>()?;
    let entities = |k: &str| -> PyResult<Vec<RawEntity>> {
        item(d, k)?.try_iter()?.map(|e| entity(&e?)).collect()
    };
    let time = item(d, "time")?;
    Ok(RawModel {
        schema_version: item(d, "schema_version")?.extract()?,
        source: RawSource {
            gekko_version: item(src, "gekko_version")?.extract()?,
            adapter_version: item(src, "adapter_version")?.extract()?,
            model_name: item(src, "model_name")?.extract()?,
        },
        remote: item(d, "remote")?.extract()?,
        constants,
        parameters: entities("parameters")?,
        variables: entities("variables")?,
        intermediates,
        equations,
        objectives,
        connections: str_list(&item(d, "connections")?)?,
        objects: str_list(&item(d, "objects")?)?,
        time: if time.is_none() {
            None
        } else {
            Some(f64_vec_from_py(&time)?)
        },
        compounds: str_list(&item(d, "compounds")?)?,
        global_options: options(&item(d, "global_options")?)?,
        solver_options: str_list(&item(d, "solver_options")?)?,
        object_files: match d.get_item("object_files")? {
            Some(f) if !f.is_none() => f.extract()?,
            _ => BTreeMap::new(),
        },
        measurement_windows: match d.get_item("measurement_windows")? {
            Some(f) if !f.is_none() => windows(&f)?,
            _ => BTreeMap::new(),
        },
        reference_starts: match d.get_item("reference_starts")? {
            Some(f) if !f.is_none() => f.extract()?,
            _ => BTreeMap::new(),
        },
        cv_set_points: match d.get_item("cv_set_points")? {
            Some(f) if !f.is_none() => f.extract()?,
            _ => BTreeMap::new(),
        },
        warm_start: match d.get_item("warm_start")? {
            Some(f) if !f.is_none() => Some(raw_warm_start(&f)?),
            _ => None,
        },
    })
}

/// Rust-owned warm-start state carried between in-memory MPC/MHE cycles with zero Python boxing.
#[pyclass(module = "chameleon._native", name = "NativeWarmStart", frozen)]
pub struct PyNativeWarmStart {
    inner: crate::raw::RawWarmStart,
}

#[pymethods]
impl PyNativeWarmStart {
    #[getter]
    fn mu(&self) -> Option<f64> {
        self.inner.mu
    }

    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.x.len()
    }

    #[getter]
    fn n_cons(&self) -> usize {
        self.inner.lambda.len()
    }
}

/// Rust-owned solve result keeping bulk `f64` vectors natively in Rust memory.
///
/// Avoids eagerly boxing `x`, `constraints`, `lambda`, `z_lower`, `z_upper`, and `intermediates`
/// into Python `list[float]` objects on every solve; exposes both raw IEEE-754 `<f8` buffers
/// (`*_bytes()`) for single-copy NumPy consumption and lazy list getters for compatibility.
#[pyclass(module = "chameleon._native", name = "NativeSolveResult", frozen)]
pub struct PyNativeSolveResult {
    status: String,
    success: bool,
    message: String,
    objective: f64,
    x: Vec<f64>,
    parameters: Vec<f64>,
    intermediates: Vec<f64>,
    intermediates_error: Option<String>,
    constraints: Vec<f64>,
    lambda: Vec<f64>,
    z_lower: Vec<f64>,
    z_upper: Vec<f64>,
    iterations: usize,
    primal_infeasibility: f64,
    dual_infeasibility: f64,
    complementarity: f64,
    scaled_error: f64,
    mu: f64,
    solve_time: f64,
    domain_guards: usize,
    eliminated_intermediates: usize,
    halley_attempted: usize,
    halley_accepted: usize,
    algorithm: String,
    active_set_strategy: String,
    hessian_approximation: String,
    step_method: String,
    third_order: String,
    released_equations: Vec<gekko_rs_solvers::ReleasedEquation>,
    log: Vec<gekko_rs_solvers::IterationRecord>,
    reduction_stats: Option<Py<PyAny>>,
    active_set_stats: Option<Py<PyAny>>,
    integrator: Option<Py<PyAny>>,
    costates: Option<Py<PyAny>>,
    minlp: Option<Py<PyAny>>,
    multistart: Option<Py<PyAny>>,
}

impl PyNativeSolveResult {
    fn released_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let released = PyList::empty(py);
        for eq in &self.released_equations {
            let item = PyDict::new(py);
            item.set_item("constraint_index", eq.constraint_index)?;
            item.set_item("label", &eq.label)?;
            item.set_item("tier", eq.tier)?;
            item.set_item("release_step", eq.release_step)?;
            item.set_item("violation", eq.violation)?;
            released.append(item)?;
        }
        Ok(released)
    }

    fn log_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows = PyList::empty(py);
        for it in &self.log {
            rows.append((
                it.iter,
                it.objective,
                it.inf_pr,
                it.inf_du,
                it.mu,
                it.delta_w,
                it.alpha_pr,
                it.alpha_du,
                it.ls_trials,
                it.restoration,
            ))?;
        }
        Ok(rows)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("status", &self.status)?;
        d.set_item("success", self.success)?;
        d.set_item("message", &self.message)?;
        d.set_item("x", &self.x)?;
        d.set_item("objective", self.objective)?;
        d.set_item("constraints", &self.constraints)?;
        d.set_item("lambda", &self.lambda)?;
        d.set_item("z_lower", &self.z_lower)?;
        d.set_item("z_upper", &self.z_upper)?;
        d.set_item("intermediates", &self.intermediates)?;
        d.set_item("intermediates_error", &self.intermediates_error)?;
        d.set_item("iterations", self.iterations)?;
        d.set_item("primal_infeasibility", self.primal_infeasibility)?;
        d.set_item("dual_infeasibility", self.dual_infeasibility)?;
        d.set_item("complementarity", self.complementarity)?;
        d.set_item("scaled_error", self.scaled_error)?;
        d.set_item("mu", self.mu)?;
        d.set_item("solve_time", self.solve_time)?;
        d.set_item("domain_guards", self.domain_guards)?;
        d.set_item("eliminated_intermediates", self.eliminated_intermediates)?;
        if let Some(rs) = &self.reduction_stats {
            d.set_item("reduction_stats", rs.bind(py))?;
        }
        d.set_item("released_equations", self.released_list(py)?)?;
        d.set_item("algorithm", &self.algorithm)?;
        d.set_item("active_set_strategy", &self.active_set_strategy)?;
        d.set_item("hessian_approximation", &self.hessian_approximation)?;
        d.set_item("step_method", &self.step_method)?;
        d.set_item("third_order", &self.third_order)?;
        d.set_item("halley_attempted", self.halley_attempted)?;
        d.set_item("halley_accepted", self.halley_accepted)?;
        if let Some(as_st) = &self.active_set_stats {
            d.set_item("active_set_stats", as_st.bind(py))?;
        }
        d.set_item("log", self.log_rows(py)?)?;
        if let Some(info) = &self.minlp {
            d.set_item("minlp", info.bind(py))?;
        }
        if let Some(info) = &self.multistart {
            d.set_item("multistart", info.bind(py))?;
        }
        if let Some(info) = &self.integrator {
            d.set_item("integrator", info.bind(py))?;
        }
        if let Some(cs) = &self.costates {
            d.set_item("costates", cs.bind(py))?;
        }
        Ok(d)
    }
}

#[pymethods]
impl PyNativeSolveResult {
    #[getter]
    fn status(&self) -> &str {
        &self.status
    }
    #[getter]
    fn success(&self) -> bool {
        self.success
    }
    #[getter]
    fn message(&self) -> &str {
        &self.message
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.objective
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }
    #[getter]
    fn solve_time(&self) -> f64 {
        self.solve_time
    }
    #[getter]
    fn primal_infeasibility(&self) -> f64 {
        self.primal_infeasibility
    }
    #[getter]
    fn dual_infeasibility(&self) -> f64 {
        self.dual_infeasibility
    }
    #[getter]
    fn complementarity(&self) -> f64 {
        self.complementarity
    }
    #[getter]
    fn scaled_error(&self) -> f64 {
        self.scaled_error
    }
    #[getter]
    fn mu(&self) -> f64 {
        self.mu
    }
    #[getter]
    fn domain_guards(&self) -> usize {
        self.domain_guards
    }
    #[getter]
    fn eliminated_intermediates(&self) -> usize {
        self.eliminated_intermediates
    }
    #[getter]
    fn halley_attempted(&self) -> usize {
        self.halley_attempted
    }
    #[getter]
    fn halley_accepted(&self) -> usize {
        self.halley_accepted
    }
    #[getter]
    fn intermediates_error(&self) -> Option<String> {
        self.intermediates_error.clone()
    }
    #[getter]
    fn algorithm(&self) -> &str {
        &self.algorithm
    }
    #[getter]
    fn active_set_strategy(&self) -> &str {
        &self.active_set_strategy
    }
    #[getter]
    fn hessian_approximation(&self) -> &str {
        &self.hessian_approximation
    }
    #[getter]
    fn step_method(&self) -> &str {
        &self.step_method
    }
    #[getter]
    fn third_order(&self) -> &str {
        &self.third_order
    }
    #[getter]
    fn reduction_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.reduction_stats {
            Some(rs) => Ok(rs.bind(py).clone()),
            None => Ok(PyDict::new(py).into_any()),
        }
    }
    #[getter]
    fn active_set_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.active_set_stats {
            Some(st) => Ok(st.bind(py).clone()),
            None => Ok(PyDict::new(py).into_any()),
        }
    }
    #[getter]
    fn released_equations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.released_list(py)
    }
    #[getter]
    fn log<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.log_rows(py)
    }
    #[getter]
    fn integrator<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        self.integrator.as_ref().map(|v| v.bind(py).clone())
    }
    #[getter]
    fn costates<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        self.costates.as_ref().map(|v| v.bind(py).clone())
    }
    #[getter]
    fn minlp<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        self.minlp.as_ref().map(|v| v.bind(py).clone())
    }
    #[getter]
    fn multistart<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        self.multistart.as_ref().map(|v| v.bind(py).clone())
    }

    // ---- Lazy list accessors (backward compatibility) ---------------------------------------
    #[getter]
    fn x(&self) -> Vec<f64> {
        self.x.clone()
    }
    #[getter]
    fn parameters(&self) -> Vec<f64> {
        self.parameters.clone()
    }
    #[getter]
    fn intermediates(&self) -> Vec<f64> {
        self.intermediates.clone()
    }
    #[getter]
    fn constraints(&self) -> Vec<f64> {
        self.constraints.clone()
    }
    #[getter]
    fn lambda_(&self) -> Vec<f64> {
        self.lambda.clone()
    }
    #[getter]
    fn z_lower(&self) -> Vec<f64> {
        self.z_lower.clone()
    }
    #[getter]
    fn z_upper(&self) -> Vec<f64> {
        self.z_upper.clone()
    }

    // ---- Zero-boxing raw IEEE-754 little-endian `<f8` byte buffers --------------------------
    fn x_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_slice_to_pybytes(py, &self.x)
    }
    fn parameters_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_slice_to_pybytes(py, &self.parameters)
    }
    fn intermediates_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_slice_to_pybytes(py, &self.intermediates)
    }
    fn constraints_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_slice_to_pybytes(py, &self.constraints)
    }
    fn lambda_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_slice_to_pybytes(py, &self.lambda)
    }
    fn z_lower_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_slice_to_pybytes(py, &self.z_lower)
    }
    fn z_upper_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_slice_to_pybytes(py, &self.z_upper)
    }

    /// Extract grid-point trajectories for dynamic models directly in Rust (avoids boxing all
    /// interior collocation nodes, derivatives, and slacks when writing back `VALUE`).
    fn grid_trajectories<'py>(
        &self,
        py: Python<'py>,
        compiled: &PyCompiledModel,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let Some(dy) = &compiled.dynamic else {
            return Ok(out);
        };
        for (name, ix) in &dy.variables {
            let vals: Vec<f64> = ix.iter().map(|&i| self.x[i]).collect();
            out.set_item(name, vals)?;
        }
        for (name, ix) in &dy.parameters {
            let vals: Vec<f64> = ix.iter().map(|&i| self.parameters[i]).collect();
            out.set_item(name, vals)?;
        }
        for (name, ix) in &dy.intermediates {
            let vals: Vec<f64> = ix.iter().map(|&i| self.intermediates[i]).collect();
            out.set_item(name, vals)?;
        }
        for (name, ix) in &dy.decisions {
            let vals: Vec<f64> = ix.iter().map(|&i| self.x[i]).collect();
            out.set_item(name, vals)?;
        }
        Ok(out)
    }

    /// Extract steady-state scalar values for variables, parameters, and intermediates directly.
    fn steady_values<'py>(
        &self,
        py: Python<'py>,
        compiled: &PyCompiledModel,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let m = compiled.diff.compiled().model();
        let vals = PyDict::new(py);
        for (v, &val) in m.variables.values().zip(&self.x) {
            vals.set_item(&v.name, val)?;
        }
        for (p, &val) in m.parameters.values().zip(&self.parameters) {
            vals.set_item(&p.name, val)?;
        }
        let inter = PyDict::new(py);
        for (it, &val) in m.intermediates.values().zip(&self.intermediates) {
            inter.set_item(&it.name, val)?;
        }
        Ok((vals, inter))
    }

    /// Build IMODE 5 MHE measurement window state directly from Rust `self.x`.
    fn measurement_windows_state<'py>(
        &self,
        py: Python<'py>,
        compiled: &PyCompiledModel,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let Some(dy) = &compiled.dynamic else {
            return Ok(out);
        };
        for (name, meas, prior, ix) in &dy.windows {
            let wd = PyDict::new(py);
            wd.set_item("measurements", meas)?;
            wd.set_item("prior", prior)?;
            let sol: Vec<f64> = ix.iter().map(|&i| self.x[i]).collect();
            wd.set_item("solution", sol)?;
            out.set_item(name, wd)?;
        }
        Ok(out)
    }

    /// Build a Rust-owned `NativeWarmStart` directly in Rust memory (zero Python boxing!).
    fn to_warm_start(&self, compiled: &PyCompiledModel) -> PyNativeWarmStart {
        let mut collocation_nodes = BTreeMap::new();
        let mut collocation_derivatives = BTreeMap::new();
        if let Some(dy) = &compiled.dynamic {
            for (name, ix) in &dy.collocation_variables {
                collocation_nodes.insert(name.clone(), ix.iter().map(|&i| self.x[i]).collect());
            }
            for (name, ix) in &dy.derivative_nodes {
                collocation_derivatives
                    .insert(name.clone(), ix.iter().map(|&i| self.x[i]).collect());
            }
        }
        PyNativeWarmStart {
            inner: crate::raw::RawWarmStart {
                collocation_nodes,
                collocation_derivatives,
                x: self.x.clone(),
                lambda: self.lambda.clone(),
                z_lower: self.z_lower.clone(),
                z_upper: self.z_upper.clone(),
                mu: Some(self.mu),
            },
        }
    }

    /// Evaluate objective term breakdown directly in Rust without converting `x` or `p`.
    fn objective_terms(
        &self,
        py: Python<'_>,
        compiled: &PyCompiledModel,
    ) -> PyResult<Vec<(String, Option<String>, f64)>> {
        guarded(|| {
            compiled
                .diff
                .compiled()
                .evaluate_objective_terms(&self.x, &self.parameters)
                .map_err(|e| model_error_to_py(py, &e))
        })
    }

    /// Convert to the legacy Python dictionary format.
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.to_dict(py)
    }
}

/// Optional previous-cycle collocation & dual warm-start (either `NativeWarmStart` with zero
/// Python unboxing or a plain Python dict).
fn raw_warm_start(f: &Bound<'_, PyAny>) -> PyResult<crate::raw::RawWarmStart> {
    if let Ok(native) = f.downcast::<PyNativeWarmStart>() {
        return Ok(native.borrow().inner.clone());
    }
    let d = f.downcast::<PyDict>()?;
    let opt_vec = |k: &str| -> PyResult<Vec<f64>> {
        match d.get_item(k)? {
            Some(v) if !v.is_none() => f64_vec_from_py(&v),
            _ => Ok(Vec::new()),
        }
    };
    let opt_map = |k: &str| -> PyResult<BTreeMap<String, Vec<f64>>> {
        match d.get_item(k)? {
            Some(v) if !v.is_none() => v.extract(),
            _ => Ok(BTreeMap::new()),
        }
    };
    let mu = match d.get_item("mu")? {
        Some(v) if !v.is_none() => Some(v.extract::<f64>()?),
        _ => None,
    };
    Ok(crate::raw::RawWarmStart {
        collocation_nodes: opt_map("collocation_nodes")?,
        collocation_derivatives: opt_map("collocation_derivatives")?,
        x: opt_vec("x")?,
        lambda: opt_vec("lambda")?,
        z_lower: opt_vec("z_lower")?,
        z_upper: opt_vec("z_upper")?,
        mu,
    })
}

/// `{cv: {"measurements": [...], "prior": [...], "solution": [...]}}` (IMODE 5 cycling).
fn windows(f: &Bound<'_, PyAny>) -> PyResult<BTreeMap<String, crate::raw::RawWindow>> {
    let d = f.downcast::<PyDict>()?;
    let mut out = BTreeMap::new();
    for (k, v) in d.iter() {
        let w = v.downcast::<PyDict>()?;
        let field = |name: &str| -> PyResult<Vec<f64>> {
            w.get_item(name)?
                .ok_or_else(|| PyValueError::new_err(format!("measurement window lacks '{name}'")))?
                .extract()
        };
        out.insert(
            k.extract()?,
            crate::raw::RawWindow {
                measurements: field("measurements")?,
                prior: field("prior")?,
                solution: field("solution")?,
            },
        );
    }
    Ok(out)
}

fn purpose(p: &str) -> PyResult<LowerPurpose> {
    match p {
        "evaluate" => Ok(LowerPurpose::Evaluate),
        "solve" => Ok(LowerPurpose::Solve),
        _ => Err(PyValueError::new_err(
            "purpose must be 'evaluate' or 'solve'",
        )),
    }
}

// ---- compiled model ------------------------------------------------------------------------

/// A GEKKO model compiled to a Rust evaluation tape.
#[pyclass(module = "chameleon._native", name = "CompiledModel", frozen)]
pub struct PyCompiledModel {
    diff: DiffModel,
    x0: Vec<f64>,
    p0: Vec<f64>,
    aliases: Vec<(String, String)>,
    dynamic: Option<Dynamic>,
    cold: Option<(usize, Option<usize>)>,
    /// Iterations and seconds the COLDSTART = 2 sequence used (review S-11).
    cold_used: (usize, f64),
    /// IMODE 7: the model is integrated, not solved on the whole horizon (shooting.md §4).
    shooting: Option<ShootPlan>,
    /// IMODE 8 and 9: the IMODE 5/6 problem solved by shooting (shooting.md §5).
    ocp: Option<OcpPlan>,
    /// Branch-and-bound settings for a model with integer variables (ADR-0017, A-39).
    minlp: MinlpOptions,
    /// Starting points of a model without integer variables (`nlp_starts`, A-51).
    nlp_starts: usize,
    /// Lagrangian Hessian approximation from `m.solver_options`.
    hessian_approximation: HessianApproximation,
    /// DMC, domain-protection, and tiered-priority settings from `m.solver_options`.
    dmc: crate::lower::DmcSolverSettings,
    /// Higher-order step method, third-order source and gate from `m.solver_options`.
    higher_order: HigherOrderSettings,
    /// Algorithm and active-set settings from `m.solver_options`.
    active_set: ActiveSetSettings,
    /// Remarks of the transcription (a tie dropped because both sides are one copy).
    notes: Vec<String>,
    /// Original GEKKO IMODE (1..=9).
    imode: i64,
    /// Active CV objective norm (`CV_TYPE`: 1 = ℓ₁ dead-band, 2 = ℓ₂ squared error).
    cv_type: u8,
    /// Shifted primal-dual warm start from the previous cycle (applied when COLDSTART == 0).
    warm_start: Option<gekko_rs_solvers::WarmStart>,
}

/// How an IMODE 8 or 9 model is solved by shooting.
struct OcpPlan {
    dae: Dae,
    layout: OcpLayout,
    opts: IntegratorOptions,
    shooting: Shooting,
    hessian: HessianMode,
    imode: i64,
}

fn method_label(m: Method) -> String {
    match m {
        Method::Radau => "Radau IIA".to_string(),
        Method::Rk45 => "Dormand-Prince RK45".to_string(),
        Method::Collocation(n) => format!("Lobatto collocation steps, NODES={n}"),
    }
}

fn shooting_label(s: Shooting) -> &'static str {
    match s {
        Shooting::Single => "single",
        Shooting::Multiple => "multiple",
    }
}

impl OcpPlan {
    fn label(&self) -> String {
        let h = match self.hessian {
            HessianMode::Bfgs => "BFGS",
            HessianMode::Structured => "structured Hessian",
            HessianMode::StructuredFd => {
                "structured Hessian, finite-difference integration curvature"
            }
            HessianMode::FiniteDifference => "finite-difference Hessian",
            HessianMode::Adaptive => "structured Hessian, BFGS then finite differences",
        };
        format!(
            "{} shooting, {}, {h}",
            shooting_label(self.shooting),
            method_label(self.opts.method)
        )
    }
}

/// How an IMODE 7 model is integrated and where its values go in the transcribed model.
struct ShootPlan {
    dae: Dae,
    time: Vec<f64>,
    /// Transcribed variable index of every original variable at every grid point.
    var_grid: Vec<Vec<usize>>,
    /// Transcribed parameter index of every original parameter at every grid point.
    par_grid: Vec<Vec<usize>>,
    /// Parameters that move linearly inside each interval (MV_TYPE = 1, A-49).
    linear: Vec<bool>,
    /// Original variable bounds, for the check of the result.
    bounds: Vec<(String, f64, f64)>,
    opts: IntegratorOptions,
    shooting: Shooting,
    /// IMODE 7 with pins that make a boundary value problem (shooting-pins.md §4).
    bvp: Option<BvpPlan>,
}

/// The NODES = 2 transcription an IMODE 7 boundary value problem is solved on, and where its
/// grid copies are in the model's own transcription (which may have more NODES).
struct BvpPlan {
    d: DiffModel,
    layout: OcpLayout,
    x0: Vec<f64>,
    p0: Vec<f64>,
    /// `(index in the model's transcription, index in this one)` of every grid copy.
    x_map: Vec<(usize, usize)>,
    p_map: Vec<(usize, usize)>,
}

/// The boundary value problem of an IMODE 7 model with pins, `None` when the pins only change
/// data (inputs, start values). Fails with `shooting.pins_dof` when the freed values and the
/// equations the pins add are not as many.
fn bvp_plan(
    lowered: &gekko_rs_core::Model,
    t: &gekko_rs_core::transcribe::Transcription,
    time: &[f64],
    dae: &Dae,
    opts: IntegratorOptions,
) -> Result<Option<BvpPlan>, CoreError> {
    let t2 = gekko_rs_core::transcribe::transcribe(lowered, time, 2)?;
    let layout = OcpLayout::new(lowered, &t2, time, &dae.residual);
    let x0 = t2.model.initial_point().unwrap_or_default();
    let p0 = t2.model.parameter_point().unwrap_or_default();
    let grid = |a: &[Vec<gekko_rs_core::ids::VariableId>],
                b: &[Vec<gekko_rs_core::ids::VariableId>]|
     -> Vec<(usize, usize)> {
        a.iter()
            .zip(b)
            .flat_map(|(u, v)| u.iter().zip(v).map(|(i, j)| (i.index(), j.index())))
            .collect()
    };
    let x_map = grid(&t.variables, &t2.variables);
    let p_map = t
        .parameters
        .iter()
        .zip(&t2.parameters)
        .flat_map(|(u, v)| u.iter().zip(v).map(|(i, j)| (i.index(), j.index())))
        .collect();
    let d = DiffModel::new(CompiledModel::new(t2.model)?);
    let (n, m) = {
        let ocp = ShootingOcp::new_square(&d, &p0, &x0, dae, &layout, opts, Shooting::Single)?;
        (ocp.n(), ocp.m())
    };
    if n == 0 && m == 0 {
        return Ok(None);
    }
    if n != m {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            format!(
                "IMODE 7 needs as many freed values as fixed values and connections: {n} freed (free_initial), {m} fixed after t_0 or tied"
            ),
        )
        .feature("shooting.pins_dof")
        .remedy("free as many initial values as you fix or tie, or use IMODE 4 to solve the problem on the whole horizon")
        .into());
    }
    Ok(Some(BvpPlan {
        d,
        layout,
        x0,
        p0,
        x_map,
        p_map,
    }))
}

/// Solve the boundary value problem of `plan` from the model point `x`, `p` and return the
/// grid values as a simulation: the unknowns by Newton (shooting.rs `solve_bvp`), algebraic
/// values at `t_0` consistent with the solved start (as the plain simulation reports them).
fn bvp_simulation(
    sp: &ShootPlan,
    plan: &BvpPlan,
    x: &[f64],
    p: &[f64],
    iopts: &IntegratorOptions,
) -> Result<ShootingResult, gekko_rs_solvers::integrate::IntegrationError> {
    let fail = |e: CoreError| gekko_rs_solvers::integrate::IntegrationError {
        t: sp.time[0],
        message: e.to_string(),
    };
    let mut x2 = plan.x0.clone();
    for &(i, j) in &plan.x_map {
        x2[j] = x[i];
    }
    let mut p2 = plan.p0.clone();
    for &(i, j) in &plan.p_map {
        p2[j] = p[i];
    }
    let mut ocp = ShootingOcp::new_square(
        &plan.d,
        &p2,
        &x2,
        &sp.dae,
        &plan.layout,
        *iopts,
        sp.shooting,
    )
    .map_err(fail)?;
    let sol = solve_bvp(&mut ocp, iopts)?;
    let xt = ocp.t_point(&sol.z).map_err(fail)?;
    let r = &sp.dae.residual;
    let lay = &plan.layout;
    let n = sp.time.len();
    let mut values: Vec<Vec<f64>> = (0..n)
        .map(|k| (0..r.n_vars).map(|i| xt[lay.var_grid[i][k]]).collect())
        .collect();
    let mut rates: Vec<Vec<f64>> = vec![vec![f64::NAN; r.differential.len()]];
    for k in 1..n {
        rates.push(
            r.differential
                .iter()
                .map(|&i| xt[lay.deriv_grid[i][k - 1]])
                .collect(),
        );
    }
    let inputs0: Vec<f64> = lay
        .inputs
        .iter()
        .map(|q| match q[0] {
            InputSource::Parameter(j) => p2[j],
            InputSource::Variable(v) => xt[v],
        })
        .collect();
    let w0 = gekko_rs_solvers::integrate::start_rates(
        &sp.dae, sp.time[0], &values[0], &inputs0, &sp.opts,
    )?;
    let nd = r.differential.len();
    rates[0] = w0[..nd].to_vec();
    for (b, &i) in r.algebraic.iter().enumerate() {
        values[0][i] = w0[nd + b];
    }
    Ok(ShootingResult {
        simulation: gekko_rs_solvers::integrate::Simulation {
            values,
            rates,
            steps: ocp.stats.steps,
            rejected: ocp.stats.rejected,
        },
        newton_iterations: sol.iterations,
        defect: sol.defect,
    })
}

impl ShootPlan {
    fn label(&self) -> String {
        format!(
            "{} shooting, {}",
            shooting_label(self.shooting),
            method_label(self.opts.method)
        )
    }
}

/// `(cv, measurements, prior, node variable indices)`, one entry per collocation node.
type MeasWindow = (String, Vec<f64>, Vec<f64>, Vec<usize>);

/// Where a dynamic model's entities went after transcription (indices into the static model).
struct Dynamic {
    time: Vec<f64>,
    nodes: usize,
    collocation_time: Vec<f64>,
    variables: Vec<(String, Vec<usize>)>,
    collocation_variables: Vec<(String, Vec<usize>)>,
    derivative_nodes: Vec<(String, Vec<usize>)>,
    parameters: Vec<(String, Vec<usize>)>,
    intermediates: Vec<(String, Vec<usize>)>,
    decisions: Vec<(String, Vec<usize>)>,
    /// IMODE 5: each measured CV's measurements and prior on this solve, and its static
    /// variable at every collocation node (the adapter keeps them for the next solve).
    windows: Vec<MeasWindow>,
    /// IMODE 6: each controlled CV's BIAS on this solve.
    biases: Vec<(String, f64)>,
    /// IMODE 6, TR_INIT = 1: where each CV's reference trajectories start on the next solve.
    references: Vec<(String, [f64; 3])>,
    /// IMODE 6: full reference trajectories `[sp, sphi, splo]` at each grid point (biased units).
    reference_trajectories: Vec<(String, [Vec<f64>; 3])>,
}

impl PyCompiledModel {
    fn point(&self, x: Option<Vec<f64>>, p: Option<Vec<f64>>) -> (Vec<f64>, Vec<f64>) {
        (
            x.unwrap_or_else(|| self.x0.clone()),
            p.unwrap_or_else(|| self.p0.clone()),
        )
    }

    /// IMODE 7: integrate the model (shooting.md §4) from the values at `t_0` in `x` with the
    /// inputs in `p`, write the grid values into a copy of `x`, and check variable bounds and
    /// inequalities at every grid point after `t_0` to `tol`. A bound or inequality the
    /// trajectory crosses fails the solve: an integrator does not impose it.
    fn shoot(
        &self,
        py: Python<'_>,
        plan: &ShootPlan,
        x: &[f64],
        p: &[f64],
        tol: f64,
        max_time: f64,
    ) -> PyResult<PyNativeSolveResult> {
        let started = std::time::Instant::now();
        // MAX_TIME bounds the integration and the boundary-value Newton (review S-12).
        let mut iopts = plan.opts;
        iopts.deadline = std::time::Duration::try_from_secs_f64(max_time)
            .ok()
            .and_then(|d| started.checked_add(d));
        let iopts = iopts;
        let nv = plan.var_grid.len();
        let n = plan.time.len();
        let s0: Vec<f64> = (0..nv).map(|i| x[plan.var_grid[i][0]]).collect();
        let guess: Vec<Vec<f64>> = (0..n)
            .map(|k| (0..nv).map(|i| x[plan.var_grid[i][k]]).collect())
            .collect();
        let inputs: Vec<Vec<f64>> = plan
            .par_grid
            .iter()
            .map(|ix| ix.iter().map(|&j| p[j]).collect())
            .collect();
        let res = py.allow_threads(|| match &plan.bvp {
            Some(b) => bvp_simulation(plan, b, x, p, &iopts),
            None => simulate_shooting(
                &plan.dae,
                &plan.time,
                &s0,
                &guess,
                &inputs,
                &plan.linear,
                &iopts,
                plan.shooting,
            ),
        });
        let mut xo = x.to_vec();
        let mut primal = 0.0f64;
        let (status, message, newton, steps, rejected) = match res {
            Err(e) if e.message.contains(TIME_LIMIT_MESSAGE) => (
                "time_limit",
                format!("integration stopped at t = {}: {}", e.t, e.message),
                0,
                0,
                0,
            ),
            Err(e) => (
                "integration_failed",
                format!("integration failed at t = {}: {}", e.t, e.message),
                0,
                0,
                0,
            ),
            Ok(r) => {
                let sim = &r.simulation;
                for (k, vals) in sim.values.iter().enumerate() {
                    for (i, v) in vals.iter().enumerate() {
                        xo[plan.var_grid[i][k]] = *v;
                    }
                }
                let res_model = &plan.dae.residual;
                let mut ws = plan.dae.workspace();
                let mut violation: Option<String> = None;
                'grid: for k in 1..n {
                    for (i, (name, lo, hi)) in plan.bounds.iter().enumerate() {
                        let v = sim.values[k][i];
                        if v < lo - tol * (1.0 + lo.abs()) || v > hi + tol * (1.0 + hi.abs()) {
                            violation = Some(format!(
                                "{name} = {v} at t = {} is outside its bounds [{lo}, {hi}]",
                                plan.time[k]
                            ));
                            break 'grid;
                        }
                    }
                    let mut col = sim.values[k].clone();
                    col.extend_from_slice(&sim.rates[k]);
                    col.extend(inputs.iter().map(|v| v[k]));
                    let rows = plan
                        .dae
                        .rows_at(&col, &mut ws)
                        .map_err(|e| model_error_to_py(py, &e))?;
                    let cons = res_model.model.constraints.as_slice();
                    for (q, v) in rows.iter().enumerate() {
                        let c = &cons[q];
                        if q < res_model.n_equations {
                            primal = primal.max(v.abs());
                        } else if *v < c.lower - tol * (1.0 + c.lower.abs())
                            || *v > c.upper + tol * (1.0 + c.upper.abs())
                        {
                            violation = Some(format!(
                                "{} does not hold at t = {} (value {v}, bounds [{}, {}])",
                                c.origin.label, plan.time[k], c.lower, c.upper
                            ));
                            break 'grid;
                        }
                    }
                }
                // Integer variables (A-39): the equations must make them whole numbers, as with
                // APOPT, which fails the solve otherwise; they are reported exactly rounded.
                if violation.is_none() {
                    let model = self.diff.compiled().model();
                    for t in &model.integers {
                        let gekko_rs_core::model::PinTarget::Variable(v) = t else {
                            continue;
                        };
                        let j = v.index();
                        let val = xo[j];
                        if (val - val.round()).abs() > self.minlp.integer_tol {
                            violation = Some(format!(
                                "integer variable {} = {val} is not a whole number",
                                model.variables[*v].name
                            ));
                            break;
                        }
                        xo[j] = val.round();
                    }
                }
                match violation {
                    Some(v) if v.starts_with("integer variable") => (
                        "locally_infeasible",
                        format!("IMODE 7 ({}): {v}", plan.label()),
                        r.newton_iterations,
                        sim.steps,
                        sim.rejected,
                    ),
                    Some(v) => (
                        "bound_violated",
                        format!("IMODE 7 ({}): {v}", plan.label()),
                        r.newton_iterations,
                        sim.steps,
                        sim.rejected,
                    ),
                    None => (
                        "converged",
                        format!(
                            "IMODE 7 ({}): {} steps, {} rejected",
                            plan.label(),
                            sim.steps,
                            sim.rejected
                        ),
                        r.newton_iterations,
                        sim.steps,
                        sim.rejected,
                    ),
                }
            }
        };
        let compiled = self.diff.compiled();
        let ncon = compiled.model().constraints.len();
        let nvar = xo.len();
        let (inter, inter_err) = compiled
            .evaluate_intermediates_lenient(&xo, p)
            .map_err(|e| model_error_to_py(py, &e))?;
        let objective = compiled.evaluate_objective(&xo, p).unwrap_or(f64::NAN);
        let constraints = compiled
            .evaluate_constraints(&xo, p)
            .unwrap_or_else(|_| vec![f64::NAN; ncon]);
        let info = PyDict::new(py);
        info.set_item("method", plan.label())?;
        info.set_item("steps", steps)?;
        info.set_item("rejected", rejected)?;
        info.set_item("newton_iterations", newton)?;
        Ok(PyNativeSolveResult {
            status: status.to_string(),
            success: status == "converged",
            message,
            objective,
            x: xo,
            parameters: p.to_vec(),
            intermediates: inter,
            intermediates_error: inter_err.map(|e| e.to_string()),
            constraints,
            lambda: vec![0.0; ncon],
            z_lower: vec![0.0; nvar],
            z_upper: vec![0.0; nvar],
            iterations: newton,
            primal_infeasibility: primal,
            dual_infeasibility: 0.0,
            complementarity: 0.0,
            scaled_error: primal,
            mu: 0.0,
            solve_time: started.elapsed().as_secs_f64(),
            domain_guards: 0,
            eliminated_intermediates: 0,
            halley_attempted: 0,
            halley_accepted: 0,
            algorithm: "filter".to_string(),
            active_set_strategy: "hybrid".to_string(),
            hessian_approximation: "exact".to_string(),
            step_method: "newton".to_string(),
            third_order: "exact".to_string(),
            released_equations: Vec::new(),
            log: Vec::new(),
            reduction_stats: None,
            active_set_stats: None,
            integrator: Some(info.into_any().unbind()),
            costates: None,
            minlp: None,
            multistart: None,
        })
    }
}

#[pymethods]
impl PyCompiledModel {
    /// Constraint residuals `lhs - rhs`, in GEKKO equation order. Defaults to the model's
    /// current variable and parameter values.
    #[pyo3(signature = (x=None, p=None))]
    fn evaluate_constraints(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            self.diff
                .compiled()
                .evaluate_constraints(&x, &p)
                .map_err(|e| model_error_to_py(py, &e))
        })
    }

    /// Total objective (minimize terms minus maximize terms; 0.0 without objectives).
    #[pyo3(signature = (x=None, p=None))]
    fn evaluate_objective(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<f64> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            self.diff
                .compiled()
                .evaluate_objective(&x, &p)
                .map_err(|e| model_error_to_py(py, &e))
        })
    }

    /// Signed contribution of each objective term `(label, source, value)` at `(x, p)`.
    #[pyo3(signature = (x=None, p=None))]
    fn evaluate_objective_terms(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<(String, Option<String>, f64)>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            self.diff
                .compiled()
                .evaluate_objective_terms(&x, &p)
                .map_err(|e| model_error_to_py(py, &e))
        })
    }

    /// Original GEKKO IMODE (1..=9).
    #[getter]
    fn imode(&self) -> i64 {
        self.imode
    }

    /// Active CV objective norm (`CV_TYPE`: 1 = ℓ₁ dead-band, 2 = ℓ₂ squared error).
    #[getter]
    fn cv_type(&self) -> u8 {
        self.cv_type
    }

    /// Number of collocation nodes per interval (NODES, default 2; None for steady-state).
    #[getter]
    fn nodes(&self) -> Option<usize> {
        self.dynamic.as_ref().map(|d| d.nodes)
    }

    /// Intermediate values in declaration order.
    #[pyo3(signature = (x=None, p=None))]
    fn evaluate_intermediates(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            self.diff
                .compiled()
                .evaluate_intermediates(&x, &p)
                .map_err(|e| model_error_to_py(py, &e))
        })
    }

    /// Variables merged by `Connection(a, b)`, as `(alias, target)` pairs (A-14). An alias has
    /// no variable of its own and takes its target's value.
    #[getter]
    fn aliases(&self) -> Vec<(String, String)> {
        self.aliases.clone()
    }

    /// COLDSTART = 2: `(intervals solved one at a time, interval that failed)` of the sequential
    /// start, `None` when it did not run.
    #[getter]
    fn cold_start(&self) -> Option<(usize, Option<usize>)> {
        self.cold
    }

    /// COLDSTART = 2: `(iterations, seconds)` the sequential start used, so that the adapter
    /// charges them to MAX_TIME and ITERATIONS (review S-11); `(0, 0.0)` when it did not run.
    #[getter]
    fn cold_start_used(&self) -> (usize, f64) {
        self.cold_used
    }

    /// Remarks about the transcription that do not change the problem, such as a tie between
    /// two copies that are one variable, dropped (shooting-pins.md §3.3).
    #[getter]
    fn notes(&self) -> Vec<String> {
        self.notes.clone()
    }

    /// IMODE 7: the shooting method and integrator (shooting.md §6), `None` otherwise.
    #[getter]
    fn shooting(&self) -> Option<String> {
        self.shooting.as_ref().map(ShootPlan::label)
    }

    /// IMODE 5: `(cv, measurements, prior, node variable indices)` of each measured CV on this
    /// solve, one entry per collocation node (A-26, A-27); the adapter adds the solution at
    /// those nodes and passes them back on the next solve. Empty otherwise.
    #[getter]
    fn measurement_windows(&self) -> Vec<MeasWindow> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.windows.clone())
    }

    /// IMODE 6: `(cv, bias)` of each CV with a set-point objective (A-26). Empty otherwise.
    #[getter]
    fn cv_biases(&self) -> Vec<(String, f64)> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.biases.clone())
    }

    /// IMODE 6: `(cv, [sp, sphi, splo])`, where each CV with TR_INIT = 1 starts its reference
    /// trajectories on the next solve (A-28); the adapter passes them back. Empty otherwise.
    #[getter]
    fn reference_starts(&self) -> Vec<(String, [f64; 3])> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.references.clone())
    }

    /// IMODE 6/9: `(cv, [sp_traj, sphi_traj, splo_traj])` over the grid points `t_0 … t_N`
    /// (in biased units matching `y + BIAS`). Empty otherwise.
    #[getter]
    fn reference_trajectories(&self) -> Vec<(String, [Vec<f64>; 3])> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.reference_trajectories.clone())
    }

    /// Time grid of a dynamic (transcribed) model, `None` for a steady-state model.
    #[getter]
    fn time(&self) -> Option<Vec<f64>> {
        self.dynamic.as_ref().map(|d| d.time.clone())
    }

    /// Time coordinate of every collocation node (`1 + N (NODES - 1)` entries), `None` for
    /// steady-state models.
    #[getter]
    fn collocation_time(&self) -> Option<Vec<f64>> {
        self.dynamic.as_ref().map(|d| d.collocation_time.clone())
    }

    /// Dynamic models: `(GEKKO name, static variable index per time point)` for each variable.
    #[getter]
    fn trajectory_variables(&self) -> Vec<(String, Vec<usize>)> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.variables.clone())
    }

    /// Dynamic models: `(GEKKO name, static variable index per collocation node)` for each variable.
    #[getter]
    fn collocation_variables(&self) -> Vec<(String, Vec<usize>)> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.collocation_variables.clone())
    }

    /// Dynamic models: `(GEKKO name, static derivative variable index per collocation node after t_0)`.
    #[getter]
    fn derivative_nodes(&self) -> Vec<(String, Vec<usize>)> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.derivative_nodes.clone())
    }

    /// Dynamic models: `(GEKKO name, static parameter index per time point)`.
    #[getter]
    fn trajectory_parameters(&self) -> Vec<(String, Vec<usize>)> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.parameters.clone())
    }

    /// Dynamic models: `(GEKKO name, static intermediate index per time point)`.
    #[getter]
    fn trajectory_intermediates(&self) -> Vec<(String, Vec<usize>)> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.intermediates.clone())
    }

    /// IMODE 6: `(GEKKO name, static variable index per time point)` for each FV/MV the
    /// optimizer chooses (their `trajectory_parameters` entries are then unused).
    #[getter]
    fn trajectory_decisions(&self) -> Vec<(String, Vec<usize>)> {
        self.dynamic
            .as_ref()
            .map_or_else(Vec::new, |d| d.decisions.clone())
    }

    /// Variable names in Rust order (= GEKKO declaration order).
    #[getter]
    fn variable_names(&self) -> Vec<String> {
        self.diff
            .compiled()
            .model()
            .variables
            .values()
            .map(|v| v.name.clone())
            .collect()
    }
    /// Parameter names.
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.diff
            .compiled()
            .model()
            .parameters
            .values()
            .map(|v| v.name.clone())
            .collect()
    }
    /// Intermediate names.
    #[getter]
    fn intermediate_names(&self) -> Vec<String> {
        self.diff
            .compiled()
            .model()
            .intermediates
            .values()
            .map(|v| v.name.clone())
            .collect()
    }
    /// `(lower, upper)` of each variable (`-inf`/`inf` where unbounded).
    #[getter]
    fn variable_bounds(&self) -> Vec<(f64, f64)> {
        self.diff
            .compiled()
            .model()
            .variables
            .values()
            .map(|v| (v.lower, v.upper))
            .collect()
    }
    /// Indices of the variables restricted to whole numbers (ADR-0017).
    #[getter]
    fn integer_variables(&self) -> Vec<usize> {
        self.diff
            .compiled()
            .model()
            .integers
            .iter()
            .filter_map(|t| match t {
                gekko_rs_core::model::PinTarget::Variable(v) => Some(v.index()),
                gekko_rs_core::model::PinTarget::Parameter(_) => None,
            })
            .collect()
    }
    /// Variable values the model was compiled with.
    #[getter]
    fn initial_point(&self) -> Vec<f64> {
        self.x0.clone()
    }
    /// Parameter values the model was compiled with.
    #[getter]
    fn parameter_values(&self) -> Vec<f64> {
        self.p0.clone()
    }
    /// `(lower, upper)` of each constraint (`lhs - rhs` must lie in it).
    #[getter]
    fn constraint_bounds(&self) -> Vec<(f64, f64)> {
        self.diff
            .compiled()
            .model()
            .constraints
            .values()
            .map(|c| (c.lower, c.upper))
            .collect()
    }
    /// Labels such as `"equation 1"`.
    #[getter]
    fn constraint_labels(&self) -> Vec<String> {
        self.diff
            .compiled()
            .model()
            .constraints
            .values()
            .map(|c| c.origin.label.clone())
            .collect()
    }
    /// Number of free variables.
    #[getter]
    fn num_variables(&self) -> usize {
        self.x0.len()
    }
    /// Number of constraints.
    #[getter]
    fn num_constraints(&self) -> usize {
        self.diff.compiled().model().constraints.len()
    }
    /// Number of distinct reachable expression nodes after simplification and sharing.
    #[getter]
    fn tape_len(&self) -> usize {
        self.diff.compiled().tape_len()
    }
    /// Statistics from the mathematical tape reduction pass (`ops_before`, `ops_after`,
    /// `ops_removed`, `algebraic_rewrites`, `constant_folds`, `strength_reductions`,
    /// `function_rewrites`, `cse_hits`, `dead_slots_removed`, `enabled`).
    #[getter]
    fn reduction_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.diff.compiled().reduction_stats();
        let d = PyDict::new(py);
        d.set_item("enabled", self.diff.compiled().reduction_options().enabled)?;
        d.set_item("ops_before", st.ops_before)?;
        d.set_item("ops_after", st.ops_after)?;
        d.set_item("ops_removed", st.ops_removed())?;
        d.set_item("algebraic_rewrites", st.algebraic_rewrites)?;
        d.set_item("constant_folds", st.constant_folds)?;
        d.set_item("strength_reductions", st.strength_reductions)?;
        d.set_item("function_rewrites", st.function_rewrites)?;
        d.set_item("cse_hits", st.cse_hits)?;
        d.set_item("dead_slots_removed", st.dead_slots_removed)?;
        Ok(d)
    }
    /// Fully parenthesized text of each compiled constraint residual (diagnostics).
    fn constraint_texts(&self) -> Vec<String> {
        let m = self.diff.compiled().model();
        let vn = |v: gekko_rs_core::VariableId| m.variables[v].name.clone();
        let pn = |p: gekko_rs_core::ParameterId| m.parameters[p].name.clone();
        m.constraints
            .values()
            .map(|c| m.exprs.to_text(c.expr, &vn, &pn))
            .collect()
    }
    /// Gradient of the total objective (minimize terms minus maximize terms) with respect to
    /// the variables. Defaults to the model's current point.
    #[pyo3(signature = (x=None, p=None))]
    fn evaluate_gradient(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            let mut ws = self.diff.workspace();
            let mut out = vec![0.0; self.x0.len()];
            self.diff
                .objective_gradient(&x, &p, &mut ws, &mut out)
                .map_err(|e| model_error_to_py(py, &e))?;
            Ok(out)
        })
    }

    /// Sparsity of the constraint Jacobian as `(rows, cols)` in stable nonzero order.
    fn jacobian_structure(&self) -> (Vec<u32>, Vec<u32>) {
        self.diff.jacobian_pattern().coordinates()
    }

    /// True when the constraint Jacobian uses CPR column-colored forward mode (chosen
    /// automatically when shared intermediates make forward coloring cheaper than row-reverse).
    #[getter]
    fn jacobian_uses_forward_coloring(&self) -> bool {
        self.diff.jacobian_uses_forward_coloring()
    }

    /// Number of CPR column colors for the constraint Jacobian.
    #[getter]
    fn jacobian_colors(&self) -> usize {
        self.diff.jacobian_colors()
    }

    /// Constraint Jacobian values in the order of `jacobian_structure()`.
    #[pyo3(signature = (x=None, p=None))]
    fn evaluate_jacobian(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            let mut ws = self.diff.workspace();
            let mut c = vec![0.0; self.diff.compiled().model().constraints.len()];
            let mut jac = vec![0.0; self.diff.jacobian_pattern().nnz()];
            self.diff
                .jacobian_values(&x, &p, &mut ws, &mut c, &mut jac)
                .map_err(|e| model_error_to_py(py, &e))?;
            Ok(jac)
        })
    }

    /// Sparsity of the intermediate Jacobian `dw/dx` as `(rows, cols)` in stable nonzero order.
    fn intermediate_jacobian_structure(&self) -> (Vec<u32>, Vec<u32>) {
        self.diff.intermediate_jacobian_pattern().coordinates()
    }

    /// Exact total sensitivities `dw/dx` of all named intermediates in the order of
    /// `intermediate_jacobian_structure()`.
    #[pyo3(signature = (x=None, p=None))]
    fn evaluate_intermediate_jacobian(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            let mut ws = self.diff.workspace();
            let mut w = vec![0.0; self.diff.compiled().model().intermediates.len()];
            let mut jac = vec![0.0; self.diff.intermediate_jacobian_pattern().nnz()];
            self.diff
                .intermediate_jacobian_values(&x, &p, &mut ws, &mut w, &mut jac)
                .map_err(|e| model_error_to_py(py, &e))?;
            Ok(jac)
        })
    }

    /// Jacobian-vector product `J d` (one entry per constraint).
    #[pyo3(signature = (d, x=None, p=None))]
    fn jvp(
        &self,
        py: Python<'_>,
        d: Vec<f64>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            let mut ws = self.diff.workspace();
            let mut out = vec![0.0; self.diff.compiled().model().constraints.len()];
            self.diff
                .jvp(&x, &p, &d, &mut ws, &mut out)
                .map_err(|e| model_error_to_py(py, &e))?;
            Ok(out)
        })
    }

    /// Vector-Jacobian product `J^T w` (one entry per variable).
    #[pyo3(signature = (w, x=None, p=None))]
    fn vjp(
        &self,
        py: Python<'_>,
        w: Vec<f64>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            let mut ws = self.diff.workspace();
            let mut out = vec![0.0; self.x0.len()];
            self.diff
                .vjp(&x, &p, &w, &mut ws, &mut out)
                .map_err(|e| model_error_to_py(py, &e))?;
            Ok(out)
        })
    }

    /// Sparsity of the Lagrangian Hessian (lower triangle, `col <= row`) as `(rows, cols)`.
    fn hessian_structure(&self) -> (Vec<u32>, Vec<u32>) {
        self.diff.hessian_pattern().coordinates()
    }

    /// Lower-triangle values of the Hessian of `obj_factor * f + sum(lambda_i * c_i)` in the
    /// order of `hessian_structure()`. Multipliers default to zeros.
    #[pyo3(signature = (lagrange_multipliers=None, obj_factor=1.0, x=None, p=None))]
    fn evaluate_hessian(
        &self,
        py: Python<'_>,
        lagrange_multipliers: Option<Vec<f64>>,
        obj_factor: f64,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            let ncon = self.diff.compiled().model().constraints.len();
            let lambda = lagrange_multipliers.unwrap_or_else(|| vec![0.0; ncon]);
            let mut ws = self.diff.workspace();
            let mut out = vec![0.0; self.diff.hessian_pattern().nnz()];
            self.diff
                .hessian_values(&x, &p, obj_factor, &lambda, &mut ws, &mut out)
                .map_err(|e| model_error_to_py(py, &e))?;
            Ok(out)
        })
    }

    /// Hessian-vector product of the Lagrangian with direction `d` (one entry per variable).
    #[pyo3(signature = (d, lagrange_multipliers=None, obj_factor=1.0, x=None, p=None))]
    fn hvp(
        &self,
        py: Python<'_>,
        d: Vec<f64>,
        lagrange_multipliers: Option<Vec<f64>>,
        obj_factor: f64,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
    ) -> PyResult<Vec<f64>> {
        guarded(|| {
            let (x, p) = self.point(x, p);
            let ncon = self.diff.compiled().model().constraints.len();
            let lambda = lagrange_multipliers.unwrap_or_else(|| vec![0.0; ncon]);
            let mut ws = self.diff.workspace();
            let mut out = vec![0.0; self.x0.len()];
            self.diff
                .hvp(&x, &p, obj_factor, &lambda, &d, &mut ws, &mut out)
                .map_err(|e| model_error_to_py(py, &e))?;
            Ok(out)
        })
    }

    /// Number of structural nonzeros of the constraint Jacobian.
    #[getter]
    fn jacobian_nnz(&self) -> usize {
        self.diff.jacobian_pattern().nnz()
    }
    /// Number of structural nonzeros of the lower-triangle Hessian.
    #[getter]
    fn hessian_nnz(&self) -> usize {
        self.diff.hessian_pattern().nnz()
    }
    /// Number of colors used by the Hessian coloring.
    #[getter]
    fn hessian_colors(&self) -> usize {
        self.diff.hessian_colors()
    }
    /// Solve the compiled NLP with the interior-point method (ADR-0007): `algorithm`
    /// is `"filter"` (robust method with feasibility restoration, default) or `"interim"`
    /// (Phase 3 method, kept as an oracle).
    ///
    /// Returns a dict with `status` (`"converged"`, `"acceptable"`, `"max_iterations"`, `"time_limit"`,
    /// `"line_search_failed"`, `"regularization_failed"`, `"diverged"`,
    /// `"linear_solver_failed"`, `"locally_infeasible"`, `"restoration_failed"`,
    /// `"complementarity_failed"`, and in IMODE 7 `"integration_failed"` or `"bound_violated"`), `success`, `message`, `x`, `objective`, `constraints`,
    /// `lambda`, `z_lower`, `z_upper`, `intermediates`, `iterations`, the final primal/dual
    /// infeasibility and complementarity, `solve_time` and the per-iteration `log`. The model's
    /// stored initial point is used unless `x` is given. Never raises on a solver failure: the
    /// caller decides (the GEKKO adapter raises when `debug >= 1`). `mu_strategy` is `"adaptive"`
    /// (IPOPT's adaptive barrier update with the probing oracle), `"adaptive-quality-function"`
    /// (the same with IPOPT's quality-function oracle) or `"monotone"`. `hessian_approximation`
    /// is `"exact"`, `"limited-memory"` (L-BFGS) or `"bfgs"` (dense damped BFGS); `None` uses
    /// whatever `m.solver_options` set (default `"exact"`).
    #[pyo3(signature = (
        x=None,
        p=None,
        tol=1e-6,
        max_iter=250,
        max_time=1e20,
        log=true,
        algorithm=None,
        linear_solver="auto",
        mu_strategy="adaptive",
        hessian_approximation=None,
        limited_memory_max_history=None,
        step_method=None,
        third_order=None,
        third_order_history=None,
        higher_order_gate=None,
        higher_order_tol=None,
        higher_order_ratio=None,
        higher_order_warmup=None,
        active_set_strategy=None,
        active_set_max_minor=None,
        active_set_tol=None,
        active_set_drop_tol=None,
        active_set_soc=None,
        semi_active_active_tol=None,
        semi_active_inactive_tol=None,
        semi_active_enter_tol=None,
        semi_active_max_switches=None,
        semi_active_init_inactive=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
        tol: f64,
        max_iter: usize,
        max_time: f64,
        log: bool,
        algorithm: Option<&str>,
        linear_solver: &str,
        mu_strategy: &str,
        hessian_approximation: Option<&str>,
        limited_memory_max_history: Option<usize>,
        step_method: Option<&str>,
        third_order: Option<&str>,
        third_order_history: Option<usize>,
        higher_order_gate: Option<&str>,
        higher_order_tol: Option<f64>,
        higher_order_ratio: Option<f64>,
        higher_order_warmup: Option<usize>,
        active_set_strategy: Option<&str>,
        active_set_max_minor: Option<usize>,
        active_set_tol: Option<f64>,
        active_set_drop_tol: Option<f64>,
        active_set_soc: Option<bool>,
        semi_active_active_tol: Option<f64>,
        semi_active_inactive_tol: Option<f64>,
        semi_active_enter_tol: Option<f64>,
        semi_active_max_switches: Option<usize>,
        semi_active_init_inactive: Option<bool>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let native = self.solve_native(
            py,
            x,
            p,
            tol,
            max_iter,
            max_time,
            log,
            algorithm,
            linear_solver,
            mu_strategy,
            hessian_approximation,
            limited_memory_max_history,
            step_method,
            third_order,
            third_order_history,
            higher_order_gate,
            higher_order_tol,
            higher_order_ratio,
            higher_order_warmup,
            active_set_strategy,
            active_set_max_minor,
            active_set_tol,
            active_set_drop_tol,
            active_set_soc,
            semi_active_active_tol,
            semi_active_inactive_tol,
            semi_active_enter_tol,
            semi_active_max_switches,
            semi_active_init_inactive,
        )?;
        native.to_dict(py)
    }

    /// High-efficiency solve returning a Rust-owned `NativeSolveResult` without eagerly boxing
    /// bulk `f64` arrays into Python lists.
    #[pyo3(signature = (
        x=None,
        p=None,
        tol=1e-6,
        max_iter=250,
        max_time=1e20,
        log=true,
        algorithm=None,
        linear_solver="auto",
        mu_strategy="adaptive",
        hessian_approximation=None,
        limited_memory_max_history=None,
        step_method=None,
        third_order=None,
        third_order_history=None,
        higher_order_gate=None,
        higher_order_tol=None,
        higher_order_ratio=None,
        higher_order_warmup=None,
        active_set_strategy=None,
        active_set_max_minor=None,
        active_set_tol=None,
        active_set_drop_tol=None,
        active_set_soc=None,
        semi_active_active_tol=None,
        semi_active_inactive_tol=None,
        semi_active_enter_tol=None,
        semi_active_max_switches=None,
        semi_active_init_inactive=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_native(
        &self,
        py: Python<'_>,
        x: Option<Vec<f64>>,
        p: Option<Vec<f64>>,
        tol: f64,
        max_iter: usize,
        max_time: f64,
        log: bool,
        algorithm: Option<&str>,
        linear_solver: &str,
        mu_strategy: &str,
        hessian_approximation: Option<&str>,
        limited_memory_max_history: Option<usize>,
        step_method: Option<&str>,
        third_order: Option<&str>,
        third_order_history: Option<usize>,
        higher_order_gate: Option<&str>,
        higher_order_tol: Option<f64>,
        higher_order_ratio: Option<f64>,
        higher_order_warmup: Option<usize>,
        active_set_strategy: Option<&str>,
        active_set_max_minor: Option<usize>,
        active_set_tol: Option<f64>,
        active_set_drop_tol: Option<f64>,
        active_set_soc: Option<bool>,
        semi_active_active_tol: Option<f64>,
        semi_active_inactive_tol: Option<f64>,
        semi_active_enter_tol: Option<f64>,
        semi_active_max_switches: Option<usize>,
        semi_active_init_inactive: Option<bool>,
    ) -> PyResult<PyNativeSolveResult> {
        guarded(|| {
            let x_override = x.is_some();
            let (x, p) = self.point(x, p);
            if x.len() != self.x0.len() || p.len() != self.p0.len() {
                return Err(PyValueError::new_err(format!(
                    "expected {} variables and {} parameters, got {} and {}",
                    self.x0.len(),
                    self.p0.len(),
                    x.len(),
                    p.len()
                )));
            }
            if tol.is_nan() || tol <= 0.0 || max_time.is_nan() || max_time <= 0.0 {
                return Err(PyValueError::new_err("tol and max_time must be positive"));
            }
            let algorithm = match algorithm {
                None => self.active_set.algorithm,
                Some("filter") => Algorithm::Filter,
                Some("interim") => Algorithm::Interim,
                Some("active-set") => Algorithm::ActiveSet,
                Some("semi-active") => Algorithm::SemiActive,
                Some(other) => {
                    return Err(PyValueError::new_err(format!(
                        "algorithm must be 'filter', 'interim', 'active-set' or 'semi-active', got {other:?}"
                    )))
                }
            };
            let mut active_set_opts = self.active_set.options.clone();
            if let Some(st) = active_set_strategy {
                active_set_opts.strategy = match st {
                    "hybrid" => ActiveSetStrategy::Hybrid,
                    "classic" => ActiveSetStrategy::Classic,
                    "pdas" => ActiveSetStrategy::Pdas,
                    other => {
                        return Err(PyValueError::new_err(format!(
                        "active_set_strategy must be 'hybrid', 'classic' or 'pdas', got {other:?}"
                    )))
                    }
                };
            }
            if let Some(mm) = active_set_max_minor {
                if mm == 0 {
                    return Err(PyValueError::new_err(
                        "active_set_max_minor must be a whole number >= 1",
                    ));
                }
                active_set_opts.max_minor_iter = mm;
            }
            if let Some(at) = active_set_tol {
                if !at.is_finite() || at <= 0.0 {
                    return Err(PyValueError::new_err(
                        "active_set_tol must be a positive number",
                    ));
                }
                active_set_opts.active_tol = at;
            }
            if let Some(dt) = active_set_drop_tol {
                if !dt.is_finite() || dt < 0.0 {
                    return Err(PyValueError::new_err(
                        "active_set_drop_tol must be a non-negative number",
                    ));
                }
                active_set_opts.drop_tol = dt;
            }
            if let Some(soc) = active_set_soc {
                active_set_opts.soc = soc;
            }
            let mut semi_active_opts = self.active_set.semi_active.clone();
            if let Some(at) = semi_active_active_tol {
                if !at.is_finite() || at <= 0.0 {
                    return Err(PyValueError::new_err(
                        "semi_active_active_tol must be a positive number",
                    ));
                }
                semi_active_opts.active_tol = at;
            }
            if let Some(it) = semi_active_inactive_tol {
                if !it.is_finite() || it <= 0.0 {
                    return Err(PyValueError::new_err(
                        "semi_active_inactive_tol must be a positive number",
                    ));
                }
                semi_active_opts.inactive_tol = it;
            }
            if let Some(et) = semi_active_enter_tol {
                if !et.is_finite() || et <= 0.0 {
                    return Err(PyValueError::new_err(
                        "semi_active_enter_tol must be a positive number",
                    ));
                }
                semi_active_opts.enter_tol = et;
            }
            if let Some(ms) = semi_active_max_switches {
                if ms == 0 {
                    return Err(PyValueError::new_err(
                        "semi_active_max_switches must be a whole number >= 1",
                    ));
                }
                semi_active_opts.max_switches = ms;
            }
            if let Some(ii) = semi_active_init_inactive {
                semi_active_opts.init_inactive = ii;
            }
            let linear_solver = match linear_solver {
                "auto" => LinearSolver::Auto,
                "dense" => LinearSolver::Dense,
                "sparse" => LinearSolver::Sparse,
                "sparse-static" => LinearSolver::SparseStatic,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "linear_solver must be 'auto', 'dense', 'sparse' or 'sparse-static', got {other:?}"
                    )))
                }
            };
            let mu_strategy = match mu_strategy {
                "adaptive" => MuStrategy::Adaptive,
                "adaptive-quality-function" => MuStrategy::AdaptiveQualityFunction,
                "monotone" => MuStrategy::Monotone,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "mu_strategy must be 'adaptive', 'adaptive-quality-function' or 'monotone', got {other:?}"
                    )))
                }
            };
            if matches!(limited_memory_max_history, Some(0)) {
                return Err(PyValueError::new_err(
                    "limited_memory_max_history must be a whole number >= 1",
                ));
            }
            let default_history = match self.hessian_approximation {
                HessianApproximation::LimitedMemory { history } => history,
                _ => DEFAULT_LBFGS_HISTORY,
            };
            let hessian_approximation = match hessian_approximation {
                None => match self.hessian_approximation {
                    HessianApproximation::LimitedMemory { history } => {
                        HessianApproximation::LimitedMemory {
                            history: limited_memory_max_history.unwrap_or(history),
                        }
                    }
                    other => other,
                },
                Some("exact") => HessianApproximation::Exact,
                Some("limited-memory") => HessianApproximation::LimitedMemory {
                    history: limited_memory_max_history.unwrap_or(default_history),
                },
                Some("bfgs") => HessianApproximation::Bfgs,
                Some(other) => {
                    return Err(PyValueError::new_err(format!(
                        "hessian_approximation must be 'exact', 'limited-memory' or 'bfgs', got {other:?}"
                    )))
                }
            };
            if matches!(third_order_history, Some(0)) {
                return Err(PyValueError::new_err(
                    "third_order_history must be a whole number >= 1",
                ));
            }
            if let Some(t) = higher_order_tol {
                if !t.is_finite() || t <= 0.0 {
                    return Err(PyValueError::new_err(
                        "higher_order_tol must be a positive number",
                    ));
                }
            }
            if let Some(r) = higher_order_ratio {
                if !r.is_finite() || r <= 0.0 {
                    return Err(PyValueError::new_err(
                        "higher_order_ratio must be a positive number",
                    ));
                }
            }
            if algorithm == Algorithm::Interim && step_method.is_some_and(|s| s != "newton") {
                return Err(UnsupportedFeatureError::new_err(
                    "higher-order (Chebyshev / Halley) steps need algorithm='filter'; 'interim' is a Newton-only oracle",
                ));
            }
            let step_method = match step_method {
                None => self.higher_order.step_method,
                Some("newton") => StepMethod::Newton,
                Some("chebyshev") => StepMethod::Chebyshev,
                Some("halley") => StepMethod::Halley,
                Some("halley-shamanskii") => StepMethod::HalleyShamanskii,
                Some("full-halley") => StepMethod::FullHalley,
                Some(other) => {
                    return Err(PyValueError::new_err(format!(
                        "step_method must be 'newton', 'chebyshev', 'halley', 'halley-shamanskii' or 'full-halley', got {other:?}"
                    )))
                }
            };
            let default_ho_hist = match self.higher_order.third_order {
                ThirdOrderSource::Hosu { history }
                | ThirdOrderSource::SchnabelFrank { history } => history,
                _ => DEFAULT_THIRD_ORDER_HISTORY,
            };
            let third_order = match third_order {
                None if hessian_approximation != HessianApproximation::Exact
                    && self.higher_order.third_order == ThirdOrderSource::Exact =>
                {
                    ThirdOrderSource::SchnabelFrank {
                        history: third_order_history.unwrap_or(default_ho_hist),
                    }
                }
                None => match self.higher_order.third_order {
                    ThirdOrderSource::Hosu { history } => ThirdOrderSource::Hosu {
                        history: third_order_history.unwrap_or(history),
                    },
                    ThirdOrderSource::SchnabelFrank { history } => {
                        ThirdOrderSource::SchnabelFrank {
                            history: third_order_history.unwrap_or(history),
                        }
                    }
                    other => other,
                },
                Some("exact") => ThirdOrderSource::Exact,
                Some("hosu") => ThirdOrderSource::Hosu {
                    history: third_order_history.unwrap_or(default_ho_hist),
                },
                Some("schnabel-frank") => ThirdOrderSource::SchnabelFrank {
                    history: third_order_history.unwrap_or(default_ho_hist),
                },
                Some("fd") => ThirdOrderSource::FiniteDifference,
                Some(other) => {
                    return Err(PyValueError::new_err(format!(
                    "third_order must be 'exact', 'hosu', 'schnabel-frank' or 'fd', got {other:?}"
                )))
                }
            };
            let higher_order_gate = match higher_order_gate {
                None => match self.higher_order.gate {
                    HigherOrderGate::ResidualThreshold(tol) => {
                        HigherOrderGate::ResidualThreshold(higher_order_tol.unwrap_or(tol))
                    }
                    HigherOrderGate::CurvatureRatio { max_ratio, warmup } => {
                        HigherOrderGate::CurvatureRatio {
                            max_ratio: higher_order_ratio.unwrap_or(max_ratio),
                            warmup: higher_order_warmup.unwrap_or(warmup),
                        }
                    }
                    other => other,
                },
                Some("always") => HigherOrderGate::Always,
                Some("residual") => {
                    HigherOrderGate::ResidualThreshold(higher_order_tol.unwrap_or(1.0))
                }
                Some("ratio") => HigherOrderGate::CurvatureRatio {
                    max_ratio: higher_order_ratio.unwrap_or(0.5),
                    warmup: higher_order_warmup.unwrap_or(1),
                },
                Some("adaptive") => HigherOrderGate::Adaptive,
                Some(other) => {
                    return Err(PyValueError::new_err(format!(
                        "higher_order_gate must be 'always', 'residual', 'ratio' or 'adaptive', got {other:?}"
                    )))
                }
            };
            if let Some(plan) = &self.shooting {
                return self.shoot(py, plan, &x, &p, tol, max_time);
            }
            let opts = SolveOptions {
                tol,
                max_iter,
                max_time,
                log,
                algorithm,
                linear_solver,
                mu_strategy,
                hessian_approximation,
                domain_guard: self.dmc.domain_guard,
                domain_guard_options: self.dmc.domain_guard_options,
                reduction_options: self.dmc.model_reduce,
                elimination_options: self.dmc.elimination_options,
                warm_start_mu: self.dmc.warm_start_mu,
                warm_start: if x_override {
                    None
                } else {
                    self.warm_start.clone()
                },
                tier_options: self.dmc.tier_options.clone(),
                step_method,
                third_order,
                higher_order_gate,
                active_set: active_set_opts,
                semi_active: semi_active_opts,
            };
            let mut stats = None;
            let mut costates: Vec<Vec<f64>> = Vec::new();
            let mut minlp: Option<MinlpStats> = None;
            let mut multistart: Option<MultiStartStats> = None;
            let r = match &self.ocp {
                None if !self.diff.compiled().model().integers.is_empty() => {
                    let (r, st) = py
                        .allow_threads(|| solve_minlp(&self.diff, &x, &p, &opts, &self.minlp))
                        .map_err(|e| model_error_to_py(py, &e))?;
                    minlp = Some(st);
                    r
                }
                None if self.nlp_starts > 1 => {
                    let (r, st) = py
                        .allow_threads(|| {
                            solve_multistart(&self.diff, &x, &p, &opts, self.nlp_starts)
                        })
                        .map_err(|e| model_error_to_py(py, &e))?;
                    multistart = Some(st);
                    r
                }
                None => py
                    .allow_threads(|| gekko_rs_solvers::solve_from(&self.diff, &x, &p, &opts))
                    .map_err(|e| model_error_to_py(py, &e))?,
                Some(plan) => {
                    let out = py
                        .allow_threads(|| {
                            solve_shooting(
                                &self.diff,
                                &p,
                                &x,
                                &plan.dae,
                                &plan.layout,
                                plan.opts,
                                plan.shooting,
                                plan.hessian,
                                &opts,
                            )
                        })
                        .map_err(|e| model_error_to_py(py, &e))?;
                    stats = Some(out.stats);
                    costates = out.costates;
                    out.report
                }
            };
            let (status, detail) = match &r.status {
                SolveStatus::Converged => ("converged", None),
                SolveStatus::Acceptable => ("acceptable", None),
                SolveStatus::MaxIterations => ("max_iterations", None),
                SolveStatus::TimeLimit => ("time_limit", None),
                SolveStatus::LineSearchFailed => ("line_search_failed", None),
                SolveStatus::RegularizationFailed => ("regularization_failed", None),
                SolveStatus::Diverged => ("diverged", None),
                SolveStatus::LinearSolverFailed(m) => ("linear_solver_failed", Some(m.clone())),
                SolveStatus::LocallyInfeasible => ("locally_infeasible", None),
                SolveStatus::RestorationFailed => ("restoration_failed", None),
                SolveStatus::ComplementarityFailed => ("complementarity_failed", None),
            };
            // Each intermediate on its own: a failed one is NaN and its error is reported,
            // instead of an empty list that silently skipped every write-back (review R-13).
            let (inter, inter_err) = self
                .diff
                .compiled()
                .evaluate_intermediates_lenient(&r.x, &p)
                .map_err(|e| model_error_to_py(py, &e))?;
            let hess_label = match opts.hessian_approximation {
                HessianApproximation::Exact => "exact",
                HessianApproximation::LimitedMemory { .. } => "limited-memory",
                HessianApproximation::Bfgs => "bfgs",
            };
            let step_label = match opts.step_method {
                StepMethod::Newton => "newton",
                StepMethod::Chebyshev => "chebyshev",
                StepMethod::Halley => "halley",
                StepMethod::HalleyShamanskii => "halley-shamanskii",
                StepMethod::FullHalley => "full-halley",
            };
            let third_label = match opts.third_order {
                ThirdOrderSource::Exact => "exact",
                ThirdOrderSource::Hosu { .. } => "hosu",
                ThirdOrderSource::SchnabelFrank { .. } => "schnabel-frank",
                ThirdOrderSource::FiniteDifference => "fd",
            };
            let algo_label = match opts.algorithm {
                Algorithm::Filter => "filter",
                Algorithm::Interim => "interim",
                Algorithm::ActiveSet => "active-set",
                Algorithm::SemiActive => "semi-active",
            };
            let as_strat_label = match opts.active_set.strategy {
                ActiveSetStrategy::Hybrid => "hybrid",
                ActiveSetStrategy::Classic => "classic",
                ActiveSetStrategy::Pdas => "pdas",
            };
            let as_dict = PyDict::new(py);
            as_dict.set_item("minor_iterations", r.active_set_stats.minor_iterations)?;
            as_dict.set_item(
                "working_set_changes",
                r.active_set_stats.working_set_changes,
            )?;
            as_dict.set_item("active_constraints", r.active_set_stats.active_constraints)?;
            as_dict.set_item(
                "semi_active_constraints",
                r.active_set_stats.semi_active_constraints,
            )?;
            as_dict.set_item("symbolic_rebuilds", r.active_set_stats.symbolic_rebuilds)?;
            as_dict.set_item("factorizations", r.active_set_stats.factorizations)?;
            let active_set_stats = Some(as_dict.into_any().unbind());
            let reduction_stats = Some(self.reduction_stats(py)?.into_any().unbind());
            let minlp_py = if let Some(st) = minlp {
                let info = PyDict::new(py);
                info.set_item("nodes", st.nodes)?;
                info.set_item("nlp_solves", st.nlp_solves)?;
                info.set_item("unresolved", st.unresolved)?;
                info.set_item("incumbent", st.incumbent)?;
                info.set_item("best_bound", st.best_bound)?;
                info.set_item("stop", st.stop.name())?;
                info.set_item("integers", st.integers.len())?;
                Some(info.into_any().unbind())
            } else {
                None
            };
            let multistart_py = if let Some(st) = multistart {
                let info = PyDict::new(py);
                info.set_item("starts", st.starts)?;
                info.set_item("converged", st.converged)?;
                info.set_item("chosen", st.chosen)?;
                info.set_item("objectives", st.objectives)?;
                Some(info.into_any().unbind())
            } else {
                None
            };
            let mut integrator_py = None;
            let mut costates_py = None;
            if let (Some(plan), Some(st)) = (&self.ocp, stats) {
                let info = PyDict::new(py);
                info.set_item("imode", plan.imode)?;
                info.set_item("method", plan.label())?;
                info.set_item("steps", st.steps)?;
                info.set_item("rejected", st.rejected)?;
                info.set_item("integrations", st.integrations)?;
                info.set_item("integrate_secs", st.integrate_secs)?;
                info.set_item("hessian_secs", st.hessian_secs)?;
                info.set_item("total_secs", st.total_secs)?;
                info.set_item("n_cols", st.n_cols)?;
                info.set_item("n_nonlinear", st.n_nonlinear)?;
                info.set_item("hess_nnz", st.hess_nnz)?;
                info.set_item("jac_nnz", st.jac_nnz)?;
                let used = match (plan.hessian, st.switched) {
                    (HessianMode::Adaptive, false) if plan.shooting == Shooting::Multiple => "bfgs",
                    (HessianMode::Adaptive, true) | (HessianMode::StructuredFd, _) => "fd",
                    (HessianMode::Structured, _) => "bfgs",
                    (HessianMode::Adaptive, false) | (HessianMode::Bfgs, _) => "bfgs-dense",
                    (HessianMode::FiniteDifference, _) => "fd-global",
                };
                info.set_item("hessian", used)?;
                info.set_item("switched", st.switched)?;
                info.set_item("first_iterations", st.first_iterations)?;
                info.set_item("first_secs", st.first_secs)?;
                integrator_py = Some(info.into_any().unbind());
                if let Some(dy) = &self.dynamic {
                    if !costates.is_empty() {
                        let cs = PyDict::new(py);
                        for (a, &i) in plan.dae.residual.differential.iter().enumerate() {
                            let row: Vec<f64> = costates.iter().map(|c| c[a]).collect();
                            cs.set_item(&dy.variables[plan.dae.residual.var_of[i]].0, row)?;
                        }
                        costates_py = Some(cs.into_any().unbind());
                    }
                }
            }
            Ok(PyNativeSolveResult {
                status: status.to_string(),
                success: r.status.is_success(),
                message: detail.unwrap_or(r.message),
                objective: r.objective,
                x: r.x,
                parameters: p,
                intermediates: inter,
                intermediates_error: inter_err.map(|e| e.to_string()),
                constraints: r.constraints,
                lambda: r.lambda,
                z_lower: r.z_lower,
                z_upper: r.z_upper,
                iterations: r.iterations,
                primal_infeasibility: r.primal_infeasibility,
                dual_infeasibility: r.dual_infeasibility,
                complementarity: r.complementarity,
                scaled_error: r.scaled_error,
                mu: r.mu,
                solve_time: r.solve_time,
                domain_guards: r.domain_guards,
                eliminated_intermediates: r.eliminated_intermediates,
                halley_attempted: r.halley_stats.attempted,
                halley_accepted: r.halley_stats.accepted,
                algorithm: algo_label.to_string(),
                active_set_strategy: as_strat_label.to_string(),
                hessian_approximation: hess_label.to_string(),
                step_method: step_label.to_string(),
                third_order: third_label.to_string(),
                released_equations: r.released_equations,
                log: r.log,
                reduction_stats,
                active_set_stats,
                integrator: integrator_py,
                costates: costates_py,
                minlp: minlp_py,
                multistart: multistart_py,
            })
        })
    }

    fn __repr__(&self) -> String {
        let m = self.diff.compiled().model();
        format!(
            "<chameleon.CompiledModel: {} variables, {} parameters, {} constraints, {} objective terms, tape {}>",
            m.variables.len(),
            m.parameters.len(),
            m.constraints.len(),
            m.objectives.len(),
            self.diff.compiled().tape_len()
        )
    }
}

/// Compile a raw model dict (from `model_adapter.extract`).
#[pyfunction]
#[pyo3(signature = (raw, purpose="evaluate", reduce=None))]
fn compile_raw(
    py: Python<'_>,
    raw: &Bound<'_, PyDict>,
    purpose: &str,
    reduce: Option<bool>,
) -> PyResult<PyCompiledModel> {
    guarded(|| {
        let raw = raw_from_py(raw)?;
        // Errors in the options are reported by lowering (LowerPurpose::Solve).
        let minlp = minlp_settings(&raw, &mut Vec::new());
        let nlp_starts = crate::lower::nlp_starts(&raw);
        let hessian_approximation = crate::lower::hessian_approximation(&raw);
        let mut dmc = crate::lower::dmc_solver_settings(&raw);
        if let Some(enabled) = reduce {
            dmc.model_reduce = if enabled {
                gekko_rs_core::ReductionOptions::default()
            } else {
                gekko_rs_core::ReductionOptions::disabled()
            };
        }
        let higher_order = higher_order_settings(&raw);
        let active_set = active_set_settings(&raw);
        let purpose = self::purpose(purpose)?;
        // IMODE 8 and 9 build the IMODE 5 and 6 problems on the grid points (NODES = 2) and
        // solve them by shooting (shooting.md §5, A-36).
        let shoot_imode = imode(&raw);
        let mut ocp_settings = None;
        let raw = if shoot_imode == 8 || shoot_imode == 9 {
            let mut diags = Vec::new();
            let set = shooting_settings(&raw, &mut diags);
            crate::lower::shooting_integer_check(&raw, shoot_imode, &mut diags);
            crate::lower::shooting_pin_check(&raw, shoot_imode, &mut diags);
            if !diags.is_empty() {
                return Err(model_error_to_py(py, &CoreError { diagnostics: diags }));
            }
            let nodes = raw
                .global_options
                .get("NODES")
                .and_then(crate::raw::OptionValue::as_f64)
                .unwrap_or(2.0) as usize;
            ocp_settings = Some((set, nodes));
            let mut r = raw.clone();
            r.global_options.insert(
                "IMODE".into(),
                crate::raw::OptionValue::Int(shoot_imode - 3),
            );
            r.global_options
                .insert("NODES".into(), crate::raw::OptionValue::Int(2));
            r.solver_options.clear();
            r
        } else {
            raw
        };
        let mut ocp: Option<OcpPlan> = None;
        let aliases = connection_aliases(&raw);
        let mut cold: Option<(usize, Option<usize>)> = None;
        let mut cold_used: (usize, f64) = (0, 0.0);
        let mut seq_x0: Option<Vec<f64>> = None;
        let mut shooting: Option<ShootPlan> = None;
        let mut notes: Vec<String> = Vec::new();
        let (model, dynamic) = if [1, 3].contains(&imode(&raw)) {
            let m = lower(&raw, purpose).map_err(|e| model_error_to_py(py, &e))?;
            (m, None)
        } else {
            let (lowered, t) =
                lower_dynamic_parts(&raw, purpose).map_err(|e| model_error_to_py(py, &e))?;
            // COLDSTART = 2: start from an interval-by-interval solve (A-25).
            if cold_start(&raw) >= 2 && imode(&raw) != 2 {
                let time = raw.time.clone().unwrap_or_default();
                let nodes = raw
                    .global_options
                    .get("NODES")
                    .and_then(crate::raw::OptionValue::as_f64)
                    .unwrap_or(2.0) as usize;
                // MAX_TIME bounds the whole interval sequence (review R-25).
                let max_time = raw
                    .global_options
                    .get("MAX_TIME")
                    .and_then(crate::raw::OptionValue::as_f64)
                    .filter(|t| *t > 0.0)
                    .unwrap_or(1e20);
                // The interval solves use the user's tolerance (tol = min(RTOL, OTOL), as
                // `solver_options` in solve.py) and MAX_ITER per interval (review S-11; 500 when
                // MAX_ITER is not set, the earlier fixed value).
                let num = |k: &str| {
                    raw.global_options
                        .get(k)
                        .and_then(crate::raw::OptionValue::as_f64)
                };
                let tol = num("RTOL").unwrap_or(1e-6).min(num("OTOL").unwrap_or(1e-6));
                let opts = SolveOptions {
                    tol: if tol > 0.0 && tol.is_finite() {
                        tol
                    } else {
                        1e-6
                    },
                    max_iter: num("MAX_ITER")
                        .filter(|v| *v >= 0.0 && v.is_finite())
                        .map_or(500, |v| v as usize),
                    max_time,
                    log: false,
                    hessian_approximation,
                    step_method: higher_order.step_method,
                    third_order: higher_order.third_order,
                    higher_order_gate: higher_order.gate,
                    ..SolveOptions::default()
                };
                if let Some(s) = py
                    .allow_threads(|| sequential_start(&lowered, &time, nodes, &t.model, &opts))
                    .map_err(|e| model_error_to_py(py, &e))?
                {
                    cold = Some((s.intervals, s.failed_at));
                    cold_used = (s.iterations, s.seconds);
                    seq_x0 = Some(s.x0);
                }
            }
            notes.clone_from(&t.notes);
            let src = &t.model;
            // Original names: the static name minus its "[k]" suffix at t_0.
            let base = |n: &str| n.strip_suffix("[0]").unwrap_or(n).to_string();
            let index =
                |ids: &[gekko_rs_core::ids::VariableId]| ids.iter().map(|i| i.index()).collect();
            let vars: Vec<(String, Vec<usize>)> = t
                .variables
                .iter()
                .map(|v| (base(&src.variables[v[0]].name), index(v)))
                .collect();
            let pars: Vec<(String, Vec<usize>)> = t
                .parameters
                .iter()
                .map(|v| {
                    let ix = v.iter().map(|i| i.index()).collect();
                    (base(&src.parameters[v[0]].name), ix)
                })
                .collect();
            let ints: Vec<(String, Vec<usize>)> = t
                .intermediates
                .iter()
                .map(|v| {
                    let ix = v.iter().map(|i| i.index()).collect();
                    (base(&src.intermediates[v[0]].name), ix)
                })
                .collect();
            let decisions: Vec<(String, Vec<usize>)> = t
                .decisions
                .iter()
                .zip(&pars)
                .filter_map(|(d, (name, _))| {
                    d.as_ref()
                        .map(|ids| (name.clone(), ids.iter().map(|i| i.index()).collect()))
                })
                .collect();
            let windows = lowered
                .estimates
                .iter()
                .map(|e| {
                    (
                        lowered.variables[e.var].name.clone(),
                        e.measurements.clone(),
                        e.prior.clone(),
                        index(&t.nodes[e.var.index()]),
                    )
                })
                .collect();
            let biases = lowered
                .controls
                .iter()
                .map(|c| (lowered.variables[c.var].name.clone(), c.spec.bias))
                .collect();
            let references = lowered
                .controls
                .iter()
                .zip(&t.references)
                .filter_map(|(c, r)| {
                    next_reference_start(&raw, &c.spec, r)
                        .map(|s| (lowered.variables[c.var].name.clone(), s))
                })
                .collect();
            let coll_vars: Vec<(String, Vec<usize>)> = t
                .nodes
                .iter()
                .zip(&vars)
                .map(|(n, (name, _))| (name.clone(), index(n)))
                .collect();
            let deriv_nodes: Vec<(String, Vec<usize>)> = t
                .derivatives
                .iter()
                .zip(&vars)
                .filter(|(d, _)| !d.is_empty())
                .map(|(d, (name, _))| (name.clone(), index(d)))
                .collect();
            let ref_trajs: Vec<(String, [Vec<f64>; 3])> = lowered
                .controls
                .iter()
                .zip(&t.references)
                .map(|(c, r)| (lowered.variables[c.var].name.clone(), r.clone()))
                .collect();
            let grid_time: Vec<f64> = if imode(&raw) == 2 {
                (0..data_rows(&raw)).map(|k| k as f64).collect()
            } else {
                raw.time.clone().unwrap_or_default()
            };
            let nodes_used = if imode(&raw) == 2 {
                2
            } else {
                raw.global_options
                    .get("NODES")
                    .and_then(crate::raw::OptionValue::as_f64)
                    .unwrap_or(2.0) as usize
            };
            let coll_time = if imode(&raw) == 2 {
                grid_time.clone()
            } else {
                gekko_rs_core::transcribe::collocation_time(&grid_time, nodes_used)
                    .unwrap_or_else(|| grid_time.clone())
            };
            let d = Dynamic {
                // IMODE 2 reports one value per data row; its "time" is the row number.
                time: grid_time,
                nodes: nodes_used,
                collocation_time: coll_time,
                variables: vars,
                collocation_variables: coll_vars,
                derivative_nodes: deriv_nodes,
                parameters: pars,
                intermediates: ints,
                decisions,
                windows,
                biases,
                references,
                reference_trajectories: ref_trajs,
            };
            if let Some((set, nodes)) = &ocp_settings {
                let dae = Dae::new(&lowered).map_err(|e| model_error_to_py(py, &e))?;
                let method = match set.integrator.as_str() {
                    "rk45" => Method::Rk45,
                    "lobatto" => Method::Collocation(*nodes),
                    _ => Method::Radau,
                };
                let layout = OcpLayout::new(
                    &lowered,
                    &t,
                    raw.time.as_deref().unwrap_or_default(),
                    &dae.residual,
                );
                if !dae.residual.free.is_empty() {
                    let names: Vec<String> = dae
                        .residual
                        .free
                        .iter()
                        .map(|&v| format!("'{}'", lowered.variables.as_slice()[v].name))
                        .collect();
                    notes.push(format!(
                        "no equation determines {}: chosen at each grid point and held over the step it ends (A-47)",
                        names.join(", ")
                    ));
                }
                ocp = Some(OcpPlan {
                    dae,
                    layout,
                    opts: IntegratorOptions {
                        method,
                        rtol: set.rtol,
                        atol: set.atol,
                        ..IntegratorOptions::default()
                    },
                    shooting: if set.multiple {
                        Shooting::Multiple
                    } else {
                        Shooting::Single
                    },
                    hessian: match set.hessian {
                        ShootingHessian::FiniteDifference if set.multiple => {
                            HessianMode::StructuredFd
                        }
                        ShootingHessian::FiniteDifference => HessianMode::FiniteDifference,
                        ShootingHessian::Default if set.multiple => HessianMode::Adaptive,
                        ShootingHessian::Default => HessianMode::Bfgs,
                        ShootingHessian::DenseBfgs => HessianMode::Bfgs,
                        // The structured Hessian needs the intervals of multiple shooting.
                        ShootingHessian::Bfgs if set.multiple => HessianMode::Structured,
                        ShootingHessian::Bfgs => HessianMode::Bfgs,
                    },
                    imode: shoot_imode,
                });
            }
            if imode(&raw) == 7 {
                let set = shooting_settings(&raw, &mut Vec::new());
                let dae = Dae::new(&lowered).map_err(|e| model_error_to_py(py, &e))?;
                if let Some(&i) = dae.residual.free.first() {
                    // IMODE 7 has no degrees of freedom (A-47): a free variable has no value.
                    let names: Vec<String> = dae
                        .residual
                        .free
                        .iter()
                        .map(|&v| format!("'{}'", lowered.variables.as_slice()[v].name))
                        .collect();
                    let e: CoreError = Diagnostic::new(
                        ErrorKind::UnsupportedFeature,
                        format!(
                            "IMODE 7 has no degrees of freedom, but no equation determines {} (a parameter freed with m.free, or a variable only inequalities bound)",
                            names.join(", ")
                        ),
                    )
                    .feature("shooting.free_variable")
                    .entity(lowered.variables.as_slice()[i].name.clone())
                    .remedy("add the equation that determines it, fix it, or solve with IMODE 9 to choose it")
                    .into();
                    return Err(model_error_to_py(py, &e));
                }
                let nodes = raw
                    .global_options
                    .get("NODES")
                    .and_then(crate::raw::OptionValue::as_f64)
                    .unwrap_or(2.0) as usize;
                let method = match set.integrator.as_str() {
                    "rk45" => Method::Rk45,
                    "lobatto" => Method::Collocation(nodes),
                    _ => Method::Radau,
                };
                shooting = Some(ShootPlan {
                    dae,
                    time: raw.time.clone().unwrap_or_default(),
                    var_grid: t.variables.iter().map(|v| index(v)).collect(),
                    par_grid: t
                        .parameters
                        .iter()
                        .map(|v| v.iter().map(|i| i.index()).collect())
                        .collect(),
                    linear: lowered
                        .parameters
                        .values()
                        .map(|q| q.moves_linearly())
                        .collect(),
                    bounds: lowered
                        .variables
                        .values()
                        .map(|v| (v.name.clone(), v.lower, v.upper))
                        .collect(),
                    opts: IntegratorOptions {
                        method,
                        rtol: set.rtol,
                        atol: set.atol,
                        ..IntegratorOptions::default()
                    },
                    shooting: if set.multiple {
                        Shooting::Multiple
                    } else {
                        Shooting::Single
                    },
                    bvp: None,
                });
                // Pins that add equations and unknowns make a boundary value problem
                // (shooting-pins.md §4); pins on data alone change the inputs and start values.
                if !lowered.pins.is_empty() {
                    let time = raw.time.clone().unwrap_or_default();
                    let plan = shooting.as_mut().expect("just set");
                    plan.bvp = bvp_plan(&lowered, &t, &time, &plan.dae, plan.opts)
                        .map_err(|e| model_error_to_py(py, &e))?;
                }
            }
            (t.model, Some(d))
        };
        let has_seq_x0 = seq_x0.is_some();
        let mut x0 = match seq_x0 {
            Some(x) => x,
            None => model
                .initial_point()
                .ok_or_else(|| InternalError::new_err("non-scalar initial point"))?,
        };
        let p0 = model
            .parameter_point()
            .ok_or_else(|| InternalError::new_err("non-scalar parameters"))?;
        let mut warm_start: Option<gekko_rs_solvers::WarmStart> = None;
        let cycle_count = raw
            .global_options
            .get("CYCLECOUNT")
            .and_then(crate::raw::OptionValue::as_f64)
            .unwrap_or(0.0);
        if cold_start(&raw) == 0
            && !has_seq_x0
            && cycle_count >= 1.0
            && shooting.is_none()
            && ocp.is_none()
        {
            if let Some(ws) = &raw.warm_start {
                let shift = if [1, 2, 3].contains(&imode(&raw)) {
                    0
                } else {
                    raw.global_options
                        .get("TIME_SHIFT")
                        .and_then(crate::raw::OptionValue::as_f64)
                        .unwrap_or(1.0)
                        .max(0.0) as usize
                };
                let max_step = dynamic
                    .as_ref()
                    .map_or(0, |d| d.time.len().saturating_sub(1));
                let changed: std::collections::HashSet<&str> = raw
                    .parameters
                    .iter()
                    .chain(&raw.variables)
                    .filter(|e| e.change != RawChange::Unchanged)
                    .map(|e| e.name.as_str())
                    .collect();
                let mut seeded = vec![false; x0.len()];
                if let Some(dy) = &dynamic {
                    for (name, ix) in &dy.collocation_variables {
                        if changed.contains(name.as_str()) {
                            continue;
                        }
                        if let Some(prev) = ws.collocation_nodes.get(name) {
                            if prev.len() == ix.len() && !ix.is_empty() {
                                let shifted = gekko_rs_core::transcribe::shift_collocation_nodes(
                                    prev, shift, dy.nodes, x0[ix[0]],
                                );
                                for (&idx, &val) in ix.iter().zip(&shifted).skip(1) {
                                    let v = &model.variables.as_slice()[idx];
                                    if v.lower < v.upper && val.is_finite() {
                                        x0[idx] = val.clamp(v.lower, v.upper);
                                        seeded[idx] = true;
                                    }
                                }
                            }
                        }
                    }
                    for (name, ix) in &dy.derivative_nodes {
                        if changed.contains(name.as_str()) {
                            continue;
                        }
                        if let Some(prev) = ws.collocation_derivatives.get(name) {
                            if prev.len() == ix.len() {
                                let shifted =
                                    gekko_rs_core::transcribe::shift_collocation_derivatives(
                                        prev, shift, dy.nodes,
                                    );
                                for (&idx, &val) in ix.iter().zip(&shifted) {
                                    let v = &model.variables.as_slice()[idx];
                                    if v.lower < v.upper && val.is_finite() {
                                        x0[idx] = val.clamp(v.lower, v.upper);
                                        seeded[idx] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                let var_names: Vec<String> =
                    model.variables.values().map(|v| v.name.clone()).collect();
                let con_labels: Vec<String> = model
                    .constraints
                    .values()
                    .map(|c| c.origin.label.clone())
                    .collect();
                if changed.is_empty() && ws.x.len() == x0.len() {
                    if let Some(shifted_x) = gekko_rs_core::transcribe::shift_horizon_vector(
                        &var_names, &ws.x, shift, max_step,
                    ) {
                        for (idx, (&val, v)) in
                            shifted_x.iter().zip(model.variables.values()).enumerate()
                        {
                            if !seeded[idx]
                                && v.lower < v.upper
                                && !v.name.ends_with("[0]")
                                && val.is_finite()
                            {
                                x0[idx] = val.clamp(v.lower, v.upper);
                            }
                        }
                    }
                }
                if changed.is_empty()
                    && model.integers.is_empty()
                    && nlp_starts <= 1
                    && ws.lambda.len() == con_labels.len()
                    && ws.z_lower.len() == var_names.len()
                    && ws.z_upper.len() == var_names.len()
                {
                    if let (Some(lam), Some(zl), Some(zu)) = (
                        gekko_rs_core::transcribe::shift_horizon_vector(
                            &con_labels,
                            &ws.lambda,
                            shift,
                            max_step,
                        ),
                        gekko_rs_core::transcribe::shift_horizon_vector(
                            &var_names,
                            &ws.z_lower,
                            shift,
                            max_step,
                        ),
                        gekko_rs_core::transcribe::shift_horizon_vector(
                            &var_names,
                            &ws.z_upper,
                            shift,
                            max_step,
                        ),
                    ) {
                        warm_start = Some(gekko_rs_solvers::WarmStart {
                            lambda: lam,
                            z_lower: zl,
                            z_upper: zu,
                            mu: dmc.warm_start_mu.or(Some(1e-4)),
                        });
                    }
                }
            }
        }
        let inner = CompiledModel::new_with_options(model, dmc.model_reduce)
            .map_err(|e| model_error_to_py(py, &e))?;
        let cv_type = if raw
            .global_options
            .get("CV_TYPE")
            .and_then(crate::raw::OptionValue::as_f64)
            .unwrap_or(1.0)
            == 2.0
        {
            2
        } else {
            1
        };
        Ok(PyCompiledModel {
            diff: DiffModel::new(inner),
            x0,
            p0,
            aliases,
            dynamic,
            cold,
            cold_used,
            shooting,
            ocp,
            minlp,
            nlp_starts,
            hessian_approximation,
            dmc,
            higher_order,
            active_set,
            notes,
            imode: shoot_imode,
            cv_type,
            warm_start,
        })
    })
}

/// All diagnostics for a raw model dict (empty list = nothing unsupported or invalid found).
#[pyfunction]
#[pyo3(signature = (raw, purpose="evaluate"))]
fn check_raw<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyDict>,
    purpose: &str,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    guarded(|| {
        let raw = raw_from_py(raw)?;
        check(&raw, self::purpose(purpose)?)
            .iter()
            .map(|d| diag_to_py(py, d))
            .collect()
    })
}

/// Serialize a raw model dict to `raw-gekko/0` JSON (fixtures and bug reports; not a hot path).
#[pyfunction]
fn raw_to_json(raw: &Bound<'_, PyDict>) -> PyResult<String> {
    guarded(|| {
        let raw = raw_from_py(raw)?;
        serde_json::to_string_pretty(&raw).map_err(|e| InternalError::new_err(e.to_string()))
    })
}

// ---- CycleState persistence (gekko_rs_core::state) -----------------------------------------

fn state_err_to_py(e: gekko_rs_core::StateError) -> PyErr {
    match e {
        gekko_rs_core::StateError::Io(io_err) => PyOSError::new_err(io_err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn state_format_from_opt(fmt: Option<&str>) -> PyResult<Option<gekko_rs_core::StateFormat>> {
    match fmt {
        None => Ok(None),
        Some("binary") | Some("bin") => Ok(Some(gekko_rs_core::StateFormat::Binary)),
        Some("json") => Ok(Some(gekko_rs_core::StateFormat::Json)),
        Some(other) => Err(PyValueError::new_err(format!(
            "state format must be 'binary' or 'json', got {other:?}"
        ))),
    }
}

fn cycle_state_from_py(d: &Bound<'_, PyDict>) -> PyResult<gekko_rs_core::CycleState> {
    let opt_vec = |dict: &Bound<'_, PyDict>, k: &str| -> PyResult<Vec<f64>> {
        match dict.get_item(k)? {
            Some(v) if !v.is_none() => v.extract(),
            _ => Ok(Vec::new()),
        }
    };
    let opt_map = |dict: &Bound<'_, PyDict>, k: &str| -> PyResult<BTreeMap<String, Vec<f64>>> {
        match dict.get_item(k)? {
            Some(v) if !v.is_none() => v.extract(),
            _ => Ok(BTreeMap::new()),
        }
    };
    let opt_f64_key = |dict: &Bound<'_, PyDict>, k: &str| -> PyResult<Option<f64>> {
        match dict.get_item(k)? {
            Some(v) if !v.is_none() => Ok(Some(v.extract::<f64>()?)),
            _ => Ok(None),
        }
    };

    let mut entities = BTreeMap::new();
    if let Some(ent_any) = d.get_item("entities")? {
        if !ent_any.is_none() {
            let ent_dict = ent_any.downcast::<PyDict>()?;
            for (k, v) in ent_dict.iter() {
                let ed = v.downcast::<PyDict>()?;
                let reference_start = match ed.get_item("reference_start")? {
                    Some(rs) if !rs.is_none() => {
                        let arr: Vec<f64> = rs.extract()?;
                        if arr.len() != 3 {
                            return Err(PyValueError::new_err(
                                "reference_start must have 3 elements",
                            ));
                        }
                        Some([arr[0], arr[1], arr[2]])
                    }
                    _ => None,
                };
                entities.insert(
                    k.extract::<String>()?,
                    gekko_rs_core::EntityState {
                        values: opt_vec(ed, "values")?,
                        bias: opt_f64_key(ed, "bias")?,
                        lstval: opt_f64_key(ed, "lstval")?,
                        newval: opt_f64_key(ed, "newval")?,
                        default_sp: opt_f64_key(ed, "default_sp")?,
                        reference_start,
                    },
                );
            }
        }
    }

    let mut measurement_windows = BTreeMap::new();
    if let Some(mw_any) = d.get_item("measurement_windows")? {
        if !mw_any.is_none() {
            let mw_dict = mw_any.downcast::<PyDict>()?;
            for (k, v) in mw_dict.iter() {
                let wd = v.downcast::<PyDict>()?;
                measurement_windows.insert(
                    k.extract::<String>()?,
                    gekko_rs_core::MeasurementWindowState {
                        measurements: opt_vec(wd, "measurements")?,
                        prior: opt_vec(wd, "prior")?,
                        solution: opt_vec(wd, "solution")?,
                    },
                );
            }
        }
    }

    let solver_warm_start = match d.get_item("solver_warm_start")? {
        Some(sw_any) if !sw_any.is_none() => {
            let sd = sw_any.downcast::<PyDict>()?;
            let x = opt_vec(sd, "x")?;
            let lambda = opt_vec(sd, "lambda")?;
            let z_lower = opt_vec(sd, "z_lower")?;
            let z_upper = opt_vec(sd, "z_upper")?;
            let n_vars = match sd.get_item("n_vars")? {
                Some(v) if !v.is_none() => v.extract::<usize>()?,
                _ => x.len(),
            };
            let n_cons = match sd.get_item("n_cons")? {
                Some(v) if !v.is_none() => v.extract::<usize>()?,
                _ => lambda.len(),
            };
            let mu = opt_f64_key(sd, "mu")?.unwrap_or(1e-4);
            Some(gekko_rs_core::SolverWarmStart {
                n_vars,
                n_cons,
                mu,
                x,
                lambda,
                z_lower,
                z_upper,
            })
        }
        _ => None,
    };

    let mut collocation_nodes = opt_map(d, "collocation_nodes")?;
    let mut collocation_derivatives = opt_map(d, "collocation_derivatives")?;
    let mut final_sws = solver_warm_start;
    if let Some(nws_any) = d.get_item("native_warm_start")? {
        if let Ok(nws) = nws_any.downcast::<PyNativeWarmStart>() {
            let inner = &nws.borrow().inner;
            if collocation_nodes.is_empty() {
                collocation_nodes = inner.collocation_nodes.clone();
            }
            if collocation_derivatives.is_empty() {
                collocation_derivatives = inner.collocation_derivatives.clone();
            }
            if final_sws.is_none() && (!inner.x.is_empty() || !inner.lambda.is_empty()) {
                final_sws = Some(gekko_rs_core::SolverWarmStart {
                    n_vars: inner.x.len(),
                    n_cons: inner.lambda.len(),
                    mu: inner.mu.unwrap_or(1e-4),
                    x: inner.x.clone(),
                    lambda: inner.lambda.clone(),
                    z_lower: inner.z_lower.clone(),
                    z_upper: inner.z_upper.clone(),
                });
            }
        }
    }

    Ok(gekko_rs_core::CycleState {
        schema_version: gekko_rs_core::STATE_SCHEMA_VERSION,
        model_name: match d.get_item("model_name")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => String::new(),
        },
        imode: match d.get_item("imode")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 3,
        },
        nodes: match d.get_item("nodes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 2,
        },
        cycle_count: match d.get_item("cycle_count")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 0,
        },
        time: opt_vec(d, "time")?,
        collocation_time: opt_vec(d, "collocation_time")?,
        entities,
        collocation_nodes,
        collocation_derivatives,
        measurement_windows,
        solver_warm_start: final_sws,
    })
}

fn cycle_state_to_py<'py>(
    py: Python<'py>,
    st: &gekko_rs_core::CycleState,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("schema_version", st.schema_version)?;
    out.set_item("model_name", &st.model_name)?;
    out.set_item("imode", st.imode)?;
    out.set_item("nodes", st.nodes)?;
    out.set_item("cycle_count", st.cycle_count)?;
    out.set_item("time", &st.time)?;
    out.set_item("collocation_time", &st.collocation_time)?;

    let ents = PyDict::new(py);
    for (name, es) in &st.entities {
        let ed = PyDict::new(py);
        ed.set_item("values", &es.values)?;
        ed.set_item("bias", es.bias)?;
        ed.set_item("lstval", es.lstval)?;
        ed.set_item("newval", es.newval)?;
        ed.set_item("default_sp", es.default_sp)?;
        ed.set_item(
            "reference_start",
            es.reference_start.map(|[a, b, c]| vec![a, b, c]),
        )?;
        ents.set_item(name, ed)?;
    }
    out.set_item("entities", ents)?;

    let mws = PyDict::new(py);
    for (name, w) in &st.measurement_windows {
        let wd = PyDict::new(py);
        wd.set_item("measurements", &w.measurements)?;
        wd.set_item("prior", &w.prior)?;
        wd.set_item("solution", &w.solution)?;
        mws.set_item(name, wd)?;
    }
    out.set_item("measurement_windows", mws)?;

    // Keep bulk collocation/dual warm-start arrays in a Rust-owned `NativeWarmStart` so loading
    // a state file does not box `x`, `lambda`, `z_lower`, `z_upper` into Python float lists.
    let has_warm = st.solver_warm_start.is_some()
        || !st.collocation_nodes.is_empty()
        || !st.collocation_derivatives.is_empty();
    if has_warm {
        let (x, lambda, z_lower, z_upper, mu) = match &st.solver_warm_start {
            Some(ws) => (
                ws.x.clone(),
                ws.lambda.clone(),
                ws.z_lower.clone(),
                ws.z_upper.clone(),
                Some(ws.mu),
            ),
            None => (Vec::new(), Vec::new(), Vec::new(), Vec::new(), None),
        };
        let nws = Py::new(
            py,
            PyNativeWarmStart {
                inner: crate::raw::RawWarmStart {
                    collocation_nodes: st.collocation_nodes.clone(),
                    collocation_derivatives: st.collocation_derivatives.clone(),
                    x,
                    lambda,
                    z_lower,
                    z_upper,
                    mu,
                },
            },
        )?;
        out.set_item("native_warm_start", nws)?;
    } else {
        out.set_item("native_warm_start", py.None())?;
    }
    Ok(out)
}

/// Atomically write a cycle state dict to `path` (binary by default; JSON for `.json` or `fmt="json"`).
#[pyfunction]
#[pyo3(signature = (state, path, fmt=None))]
fn save_cycle_state(state: &Bound<'_, PyDict>, path: &str, fmt: Option<&str>) -> PyResult<()> {
    guarded(|| {
        let st = cycle_state_from_py(state)?;
        let f = state_format_from_opt(fmt)?;
        st.save(std::path::Path::new(path), f)
            .map_err(state_err_to_py)
    })
}

/// Load a cycle state file from `path` (auto-detects binary vs. JSON).
#[pyfunction]
fn load_cycle_state<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    guarded(|| {
        let st =
            gekko_rs_core::CycleState::load(std::path::Path::new(path)).map_err(state_err_to_py)?;
        cycle_state_to_py(py, &st)
    })
}

/// Encode a cycle state dict into bytes (`fmt` is `"binary"` or `"json"`).
#[pyfunction]
#[pyo3(signature = (state, fmt="binary"))]
fn encode_cycle_state<'py>(
    py: Python<'py>,
    state: &Bound<'_, PyDict>,
    fmt: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    guarded(|| {
        let st = cycle_state_from_py(state)?;
        let f = state_format_from_opt(Some(fmt))?.unwrap_or(gekko_rs_core::StateFormat::Binary);
        let bytes = st.encode(f).map_err(state_err_to_py)?;
        Ok(PyBytes::new(py, &bytes))
    })
}

/// Decode a cycle state from bytes (auto-detects binary `GKST` header vs. JSON).
#[pyfunction]
fn decode_cycle_state<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    guarded(|| {
        let st = gekko_rs_core::CycleState::decode_auto(data).map_err(state_err_to_py)?;
        cycle_state_to_py(py, &st)
    })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("RAW_SCHEMA_VERSION", RAW_SCHEMA_VERSION)?;
    m.add("IR_SCHEMA_VERSION", gekko_rs_core::IR_SCHEMA_VERSION)?;
    m.add("STATE_SCHEMA_VERSION", gekko_rs_core::STATE_SCHEMA_VERSION)?;
    m.add("ChameleonError", py.get_type::<ChameleonError>())?;
    m.add("GekkoRustError", py.get_type::<ChameleonError>())?;
    m.add("ModelError", py.get_type::<ModelError>())?;
    m.add("ParseError", py.get_type::<ParseError>())?;
    m.add(
        "UnsupportedFeatureError",
        py.get_type::<UnsupportedFeatureError>(),
    )?;
    m.add(
        "DomainEvaluationError",
        py.get_type::<DomainEvaluationError>(),
    )?;
    m.add("InternalError", py.get_type::<InternalError>())?;
    m.add_class::<PyCompiledModel>()?;
    m.add_class::<PyNativeSolveResult>()?;
    m.add_class::<PyNativeWarmStart>()?;
    m.add_function(wrap_pyfunction!(compile_raw, m)?)?;
    m.add_function(wrap_pyfunction!(check_raw, m)?)?;
    m.add_function(wrap_pyfunction!(raw_to_json, m)?)?;
    m.add_function(wrap_pyfunction!(save_cycle_state, m)?)?;
    m.add_function(wrap_pyfunction!(load_cycle_state, m)?)?;
    m.add_function(wrap_pyfunction!(encode_cycle_state, m)?)?;
    m.add_function(wrap_pyfunction!(decode_cycle_state, m)?)?;
    Ok(())
}
