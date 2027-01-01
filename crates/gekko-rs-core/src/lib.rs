//! # gekko-rs-core
//!
//! The GEKKO-independent heart of GEKKO-RS (spec §2.1 layers 3–4, ADR-0010):
//!
//! * [`ids`] — dense, typed identifiers for model entities and expression nodes.
//! * [`expr`] — a hash-consed, arena-allocated expression graph.
//! * [`model`] — the mathematical model IR (`ir/0`, see `docs/architecture/model-schema.md`).
//! * [`builder`] — the only way to construct a [`model::Model`]; applies safe simplifications.
//! * [`compile`] — turns a model into a reusable evaluation tape ([`compile::CompiledModel`]).
//! * [`diag`] — structured diagnostics and errors shared by all layers.
//! * [`table`] — data-defined functions (splines) that expressions can call.
//! * [`transcribe`] — collocation on finite elements: a dynamic model becomes a static one.
//! * [`dae`] — the residual of a dynamic model at one time point, for integrators and shooting.
//! * [`grid_fit`] — smoothing tensor-product spline fits through gridded data (`m.bspline`).
//!
//! This crate must never depend on GEKKO or Python (spec Rule 9).

pub mod builder;
pub mod compile;
pub mod dae;
pub mod diag;
pub mod dmc;
pub mod domain_guard;
pub mod eliminate;
pub mod expr;
pub mod grid_fit;
pub mod ids;
pub mod model;
pub mod reduce;
pub mod state;
pub mod table;
pub mod transcribe;

pub use builder::ModelBuilder;
pub use compile::{CompiledModel, TapeOp, Workspace};
pub use diag::{Diagnostic, ErrorKind, ModelError};
pub use dmc::{fopdt_step_response, DmcCv, DmcModel, DmcMv, DmcSpec, DmcState};
pub use domain_guard::{
    needs_domain_guard, protect_domains, DomainGuardKind, DomainGuardOptions, DomainGuardRecord,
    ProtectedModel, SqrtReformulation,
};
pub use eliminate::{
    eliminate_explicit_intermediates, EliminatedModel, EliminatedVar, EliminationOptions,
};
pub use expr::{BinaryOp, ExprArena, Func, Node, UnaryOp};
pub use ids::*;
pub use model::Model;
pub use reduce::{ReductionOptions, ReductionStats};
pub use state::{
    CycleState, EntityState, MeasurementWindowState, SolverWarmStart, StateError, StateFormat,
    STATE_SCHEMA_VERSION,
};
pub use table::{Partials2, Partials3, Table, TableId};

/// IR schema version (see ADR-0006).
pub const IR_SCHEMA_VERSION: &str = "ir/0";
