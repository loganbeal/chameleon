//! Interior-point validation against problems with known solutions (spec §8, ADR-0007).
//!
//! Hock–Schittkowski problems are from W. Hock and K. Schittkowski, *Test Examples for
//! Nonlinear Programming Codes*, Lecture Notes in Economics and Mathematical Systems 187,
//! Springer 1981 (problem statements and optima are mathematical facts; no code copied).
//! Tolerance: solutions to 1e-5 (absolute/relative), objective to 1e-6 relative, final primal
//! infeasibility ≤ 1e-6, with the solver's default tolerance 1e-8 used here for headroom.
//!
//! Every test runs against both interior-point variants: the robust filter method (default) and
//! the Phase 3 interim method, which stays as an oracle (ADR-0007). The filter method runs twice:
//! with the dense KKT factorization these small problems get by default, and forced onto the
//! sparse `LDLᵀ` (Phase 5).

mod filter {
    const ALGO: gekko_rs_solvers::Algorithm = gekko_rs_solvers::Algorithm::Filter;
    const LINEAR: gekko_rs_solvers::LinearSolver = gekko_rs_solvers::LinearSolver::Auto;
    include!("suite/known_optima.rs");
}

mod filter_sparse {
    const ALGO: gekko_rs_solvers::Algorithm = gekko_rs_solvers::Algorithm::Filter;
    const LINEAR: gekko_rs_solvers::LinearSolver = gekko_rs_solvers::LinearSolver::Sparse;
    include!("suite/known_optima.rs");
}

mod interim {
    const ALGO: gekko_rs_solvers::Algorithm = gekko_rs_solvers::Algorithm::Interim;
    const LINEAR: gekko_rs_solvers::LinearSolver = gekko_rs_solvers::LinearSolver::Auto;
    include!("suite/known_optima.rs");
}

mod active_set {
    const ALGO: gekko_rs_solvers::Algorithm = gekko_rs_solvers::Algorithm::ActiveSet;
    const LINEAR: gekko_rs_solvers::LinearSolver = gekko_rs_solvers::LinearSolver::Auto;
    include!("suite/known_optima.rs");
}

mod active_set_sparse {
    const ALGO: gekko_rs_solvers::Algorithm = gekko_rs_solvers::Algorithm::ActiveSet;
    const LINEAR: gekko_rs_solvers::LinearSolver = gekko_rs_solvers::LinearSolver::Sparse;
    include!("suite/known_optima.rs");
}

mod semi_active {
    const ALGO: gekko_rs_solvers::Algorithm = gekko_rs_solvers::Algorithm::SemiActive;
    const LINEAR: gekko_rs_solvers::LinearSolver = gekko_rs_solvers::LinearSolver::Auto;
    include!("suite/known_optima.rs");
}

mod semi_active_sparse {
    const ALGO: gekko_rs_solvers::Algorithm = gekko_rs_solvers::Algorithm::SemiActive;
    const LINEAR: gekko_rs_solvers::LinearSolver = gekko_rs_solvers::LinearSolver::Sparse;
    include!("suite/known_optima.rs");
}
