//! # gekko-rs-solvers
//!
//! Nonlinear solvers over a differentiated model ([`gekko_rs_autodiff::DiffModel`]).
//!
//! [`ipm::solve`] solves `min f(x)  s.t.  cL ≤ c(x) ≤ cU,  xL ≤ x ≤ xU` by a primal-dual
//! interior-point method with dense or sparse `LDLᵀ` KKT factorization and inertia correction
//! (ADR-0007). For a square system with no objective and no bounds its step is Newton's step
//! (the KKT system reduces to `J dx = −c`), damped by the line search.
//!
//! | Module | Contents | Numerical spec |
//! |---|---|---|
//! | [`filter`] | The default method: filter line search and feasibility restoration over the [`Nlp`] interface | `docs/numerical/filter-line-search.md` |
//! | [`active_set`] | Reduced-space filter-SQP active-set NLP solver ([`Algorithm::ActiveSet`]) | `docs/numerical/active-set.md` |
//! | [`semi_active`] | Hybrid interior-point / active-set NLP solver via three-way semi-active partition ([`Algorithm::SemiActive`]) | `docs/numerical/semi-active.md` |
//! | [`ipm`] | Entry points [`solve`] and [`solve_from`], options, reports, and the earlier interim method ([`Algorithm::Interim`]), kept as an oracle | `docs/numerical/interior-point.md` |
//! | [`minlp`] | Branch and bound over integer variables | `docs/numerical/minlp.md` |
//! | [`integrate`] | Radau IIA, Dormand–Prince 5(4) and stepped collocation, with sensitivities | `docs/numerical/shooting.md` |
//! | [`shooting`], [`shooting_ocp`] | Single and multiple shooting: simulation (IMODE 7), boundary-value problems, estimation and control (IMODE 8, 9) | `docs/numerical/shooting.md`, `shooting-pins.md` |
//! | [`sequential`] | Interval-by-interval start of a dynamic model (COLDSTART = 2) | `docs/numerical/estimation.md` |
//!
//! This crate must never depend on GEKKO or Python.

#![allow(clippy::result_large_err)] // ModelError is the cold error path.

pub mod active_set;
pub mod bfgs;
pub mod filter;
pub mod halley;
pub mod integrate;
pub mod ipm;
mod kkt;
pub mod minlp;
pub mod multistart;
pub mod nlp;
pub mod semi_active;
pub mod sequential;
pub mod shooting;
pub mod shooting_ocp;
pub mod tiered;

pub use active_set::{ActiveSetOptions, ActiveSetStats, ActiveSetStrategy};
pub use bfgs::{HessianApproximation, DEFAULT_LBFGS_HISTORY};
pub use halley::{
    HigherOrderGate, HigherOrderStats, StepMethod, ThirdOrderSource, DEFAULT_THIRD_ORDER_HISTORY,
};
pub use ipm::{
    solve, solve_from, Algorithm, IterationRecord, LinearSolver, MuStrategy, SolveOptions,
    SolveReport, SolveStatus, WarmStart,
};
pub use nlp::{ModelNlp, Nlp, RestorationNlp};
pub use semi_active::SemiActiveOptions;
pub use tiered::{
    solve_tiered, solve_tiered_from, EquationGiveUpPolicy, ReleasedEquation, TierOptions,
    TierStatus, TierStrategy, TieredSolveReport,
};
