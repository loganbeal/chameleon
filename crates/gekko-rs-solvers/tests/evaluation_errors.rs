//! Derivative evaluation errors at a trial point (review R-05).
//!
//! The line search accepts a trial point on finite objective and constraint values. When the
//! derivatives are not finite there, the filter method must treat the trial point as rejected and
//! shorten the step, as IPOPT does for evaluation failures, instead of ending the solve with an
//! error.
//!
//! Problem: `min f(y) = (y − 0.5)² + sqrt(y·y)` from `y = 2`. For `y > 0`, `f = (y − 0.5)² + y`,
//! so `f' = 2y` and `f'' = 2` (the second derivative of `sqrt(y²) = |y|` is 0 away from 0), and
//! the first Newton step `−f'/f'' = −2` lands exactly on `y = 0` (no rounding: `2 − 2`). There
//! `f = 0.25` is finite and lower than `f(2) = 4.25`, so the line search accepts it on values,
//! but `d sqrt(u)/du` at `u = 0` is infinite. The minimizer over `y ≥ 0` is `y = 0` (`f' = 2y`),
//! approached from `y > 0` by the shortened steps `y = 1, 1/2, 1/4, …`, where `|f'| = 2y` falls
//! below the tolerance. Checked by hand, independently of the solver.
//!
//! The same problem is solved with `(y·y)^0.5` in place of `sqrt(y·y)`: `d u^b/du = b·u^(b−1)`
//! is infinite at `u = 0` for `0 < b < 1` (review R-12).

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, Func};
use gekko_rs_solvers::{solve, LinearSolver, SolveOptions, SolveStatus};

fn model(use_pow: bool) -> DiffModel {
    let mut b = ModelBuilder::new();
    let yi = b.variable("y", 2.0, None, None);
    let y = b.var(yi);
    let half = b.num(0.5);
    let d = b.sub(y, half);
    let f1 = b.mul(d, d);
    let yy = b.mul(y, y);
    let f2 = if use_pow {
        let e = b.num(0.5);
        b.pow(yy, e)
    } else {
        b.call(Func::Sqrt, yy)
    };
    let f = b.add(f1, f2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    DiffModel::new(CompiledModel::new(b.finish()).unwrap())
}

#[test]
fn infinite_derivative_at_trial_point_shortens_the_step() {
    for (use_pow, linear_solver) in [
        (false, LinearSolver::Dense),
        (false, LinearSolver::Sparse),
        (true, LinearSolver::Dense),
        (true, LinearSolver::Sparse),
    ] {
        let d = model(use_pow);
        // The premise: the derivative at y = 0 is an evaluation error, not a number, and the
        // error names where it happened.
        let mut ws = d.workspace();
        let err = d
            .objective_gradient(&[0.0], &[], &mut ws, &mut [0.0])
            .expect_err("infinite derivative at y = 0");
        assert!(err.to_string().contains("objective"), "{err}");
        let p = d.compiled().model().parameter_point().unwrap();
        let opts = SolveOptions {
            linear_solver,
            domain_guard: false,
            ..SolveOptions::default()
        };
        let r = solve(&d, &p, &opts).expect("a derivative error must not end the solve");
        assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
        let y = r.x[0];
        assert!(y > 0.0 && y <= 1e-5, "y {y}");
        assert!((r.objective - 0.25).abs() <= 1e-5, "f {}", r.objective);
    }
}
