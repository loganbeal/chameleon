//! # gekko-rs-gekko
//!
//! GEKKO compatibility layer (ADR-0010, ADR-0018):
//!
//! * [`raw`] — `RawModel` (`raw-gekko/0`): a faithful capture of a GEKKO model's in-memory state
//!   with expressions represented directly as flat, topologically ordered operation lists (ASTs).
//! * [`lower`] — semantic interpretation of a `RawModel` into the GEKKO-independent IR.
//! * `python` (feature `python`) — PyO3 bindings exposed as `gekko_rust._native`.
//!
//! Knowledge of GEKKO lives here and in `python/gekko_rust/model_adapter.py` only.

// Diagnostics are rich (source text, spans, hints) and only built on the cold error path.
#![allow(clippy::result_large_err)]

pub mod lower;
pub mod raw;

#[cfg(feature = "python")]
mod python;

pub use lower::{connection_aliases, lower, LowerPurpose};
pub use raw::RawModel;
