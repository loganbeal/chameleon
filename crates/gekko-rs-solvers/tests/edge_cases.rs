//! Exit statuses and error messages of the two interior-point methods that ordinary problems
//! never reach: time limit, divergence, the dense size limit, a Hessian that cannot be
//! regularized, and a hand-written [`Nlp`] with bad data. Every expected value is derived by
//! hand in the comments, not taken from the solver.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::diag::ModelError;
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, Func};
use gekko_rs_solvers::filter::solve_nlp;
use gekko_rs_solvers::{solve, Algorithm, LinearSolver, Nlp, SolveOptions, SolveStatus};

/// `min (y − 0.5)²` from `y0`, `y` unbounded. Minimizer `y = 0.5`, objective 0.
fn quadratic(y0: f64) -> DiffModel {
    let mut b = ModelBuilder::new();
    let yi = b.variable("y", y0, None, None);
    let y = b.var(yi);
    let c = b.num(0.5);
    let d = b.sub(y, c);
    let f = b.mul(d, d);
    b.objective(f, Sense::Minimize, origin("objective", None));
    DiffModel::new(CompiledModel::new(b.finish()).unwrap())
}

fn opts(algorithm: Algorithm) -> SolveOptions {
    SolveOptions {
        algorithm,
        ..SolveOptions::default()
    }
}

// ---- time limit and divergence ----------------------------------------------------------------

#[test]
fn negative_time_limit_stops_before_the_first_step() {
    // The limit is tested after the optimality test at iteration 0. The start y = 2 has error
    // |2(y − 0.5)| = 3 > tol, so the solve reaches the time check and stops there.
    for algorithm in [Algorithm::Filter, Algorithm::Interim] {
        let d = quadratic(2.0);
        let o = SolveOptions {
            max_time: -1.0,
            ..opts(algorithm)
        };
        let r = solve(&d, &[], &o).unwrap();
        assert_eq!(r.status, SolveStatus::TimeLimit, "{algorithm:?}");
        assert_eq!(r.message, "time limit reached", "{algorithm:?}");
        assert!(!r.status.is_success());
        assert_eq!(r.x[0], 2.0, "no step was taken");
    }
}

#[test]
fn start_beyond_1e20_is_reported_as_diverged() {
    // ‖z‖∞ = 1e21 exceeds the divergence threshold 1e20 before any step.
    for algorithm in [Algorithm::Filter, Algorithm::Interim] {
        let d = quadratic(1e21);
        let r = solve(&d, &[], &opts(algorithm)).unwrap();
        assert_eq!(r.status, SolveStatus::Diverged, "{algorithm:?}");
        assert_eq!(r.message, "iterates diverged", "{algorithm:?}");
    }
}

// ---- dense size limit -------------------------------------------------------------------------

/// `min Σ (x_i − 1)²` over `n` free variables, optionally with `Σ x_i ≤ 1e6`.
fn big_quadratic(n: usize, with_row: bool) -> DiffModel {
    let mut b = ModelBuilder::new();
    let one = b.num(1.0);
    let mut f = b.num(0.0);
    let mut s = b.num(0.0);
    for i in 0..n {
        let id = b.variable(format!("x{i}"), 0.0, None, None);
        let x = b.var(id);
        let d = b.sub(x, one);
        let sq = b.mul(d, d);
        f = b.add(f, sq);
        s = b.add(s, x);
    }
    if with_row {
        let cap = b.num(1e6);
        b.less_equal(s, cap, origin("sum", None));
    }
    b.objective(f, Sense::Minimize, origin("objective", None));
    DiffModel::new(CompiledModel::new(b.finish()).unwrap())
}

#[test]
fn filter_dense_backend_rejects_more_than_2000_unknowns() {
    let d = big_quadratic(2001, false);
    let o = SolveOptions {
        linear_solver: LinearSolver::Dense,
        ..SolveOptions::default()
    };
    let r = solve(&d, &[], &o).unwrap();
    let msg = "KKT system of size 2001 exceeds the dense limit 2000";
    assert_eq!(r.status, SolveStatus::LinearSolverFailed(msg.into()));
    assert_eq!(r.message, msg);
}

#[test]
fn interim_dense_backend_rejects_more_than_2000_unknowns() {
    // One constraint row, so the least-squares multiplier start (dense, too large) is tried and
    // silently dropped before the KKT factorization reports the limit.
    let d = big_quadratic(2001, true);
    let r = solve(&d, &[], &opts(Algorithm::Interim)).unwrap();
    let SolveStatus::LinearSolverFailed(msg) = &r.status else {
        panic!("status {:?}: {}", r.status, r.message);
    };
    assert!(
        msg.starts_with("KKT system of size ")
            && msg.ends_with("exceeds the dense interim limit 2000"),
        "{msg}"
    );
    assert_eq!(&r.message, msg);
}

// ---- regularization cap -----------------------------------------------------------------------

#[test]
fn interim_hugely_negative_curvature_cannot_be_regularized() {
    // f = −0.5e100·x² has gradient −1e100·x and Hessian −1e100, both finite at x = 1. The
    // inertia correction δw grows from 1e-4 by factors of 100 and never reaches 1e100 before the
    // cap 1e40, so the KKT matrix [−1e100 + δw] is never positive definite.
    let mut b = ModelBuilder::new();
    let xi = b.variable("x", 1.0, None, None);
    let x = b.var(xi);
    let c = b.num(-0.5e100);
    let t = b.mul(c, x);
    let f = b.mul(t, x);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let r = solve(&d, &[], &opts(Algorithm::Interim)).unwrap();
    assert_eq!(r.status, SolveStatus::RegularizationFailed, "{}", r.message);
    assert_eq!(r.message, "KKT regularization failed");
}

// ---- a hand-written Nlp -----------------------------------------------------------------------

type Grad = fn(&[f64], &mut [f64]) -> f64;
type Cons = fn(&[f64], &mut [f64]);
type Hess = fn(&[f64], f64, &[f64], &mut [f64]);

struct Custom {
    n: usize,
    m: usize,
    lo: Vec<f64>,
    hi: Vec<f64>,
    jac: Vec<(usize, usize)>,
    hess: Vec<(usize, usize)>,
    /// Value of f and gradient.
    grad: Grad,
    cons: Cons,
    hval: Hess,
    /// The first gradient call returns NaN as the objective value.
    nan_first: bool,
}

impl Custom {
    fn new(n: usize, m: usize, grad: Grad, cons: Cons, hval: Hess) -> Self {
        Custom {
            n,
            m,
            lo: vec![f64::NEG_INFINITY; n],
            hi: vec![f64::INFINITY; n],
            jac: (0..m).flat_map(|r| (0..n).map(move |c| (r, c))).collect(),
            hess: (0..n).map(|i| (i, i)).collect(),
            grad,
            cons,
            hval,
            nan_first: false,
        }
    }
}

impl Nlp for Custom {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        self.m
    }
    fn lower(&self) -> &[f64] {
        &self.lo
    }
    fn upper(&self) -> &[f64] {
        &self.hi
    }
    fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError> {
        let mut g = vec![0.0; self.n];
        Ok((self.grad)(z, &mut g))
    }
    fn gradient(&mut self, z: &[f64], grad: &mut [f64]) -> Result<f64, ModelError> {
        let f = (self.grad)(z, grad);
        if self.nan_first {
            self.nan_first = false;
            return Ok(f64::NAN);
        }
        Ok(f)
    }
    fn constraints(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
        (self.cons)(z, g);
        Ok(())
    }
    fn jacobian_structure(&self) -> &[(usize, usize)] {
        &self.jac
    }
    fn jacobian(&mut self, z: &[f64], g: &mut [f64], vals: &mut [f64]) -> Result<(), ModelError> {
        (self.cons)(z, g);
        // Used only with g = z0² + 1 (n = 1) and with all-ones rows (n = 2): see the tests.
        if !vals.is_empty() {
            if self.n == 1 {
                vals[0] = 2.0 * z[0];
            } else {
                vals.iter_mut().for_each(|v| *v = 1.0);
            }
        }
        Ok(())
    }
    fn hessian_structure(&self) -> &[(usize, usize)] {
        &self.hess
    }
    fn hessian(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        (self.hval)(z, sigma, lambda, vals);
        Ok(())
    }
}

/// `f = Σ (z_i − 1)²`.
fn quad_grad(z: &[f64], g: &mut [f64]) -> f64 {
    let mut f = 0.0;
    for (gi, zi) in g.iter_mut().zip(z) {
        f += (zi - 1.0) * (zi - 1.0);
        *gi = 2.0 * (zi - 1.0);
    }
    f
}
fn no_cons(_: &[f64], _: &mut [f64]) {}
fn quad_hess(_: &[f64], sigma: f64, _: &[f64], v: &mut [f64]) {
    v.iter_mut().for_each(|x| *x = 2.0 * sigma);
}

#[test]
fn nan_hessian_value_fails_the_factorization_in_both_backends() {
    fn nan_hess(_: &[f64], _: f64, _: &[f64], v: &mut [f64]) {
        v.iter_mut().for_each(|x| *x = f64::NAN);
    }
    for ls in [LinearSolver::Dense, LinearSolver::Sparse] {
        let mut nlp = Custom::new(1, 0, quad_grad, no_cons, nan_hess);
        let o = SolveOptions {
            linear_solver: ls,
            ..SolveOptions::default()
        };
        let r = solve_nlp(&mut nlp, &[0.0], &o).unwrap();
        assert_eq!(
            r.status,
            SolveStatus::LinearSolverFailed("matrix contains NaN or infinity".into()),
            "{ls:?}"
        );
    }
}

#[test]
fn jacobian_entry_outside_the_matrix_is_a_linear_solver_failure() {
    // n = 2, m = 1, structure entry (row 0, col 5): column 5 does not exist. The sparse KKT
    // places it at (n + 0, 5) = (2, 5) in a 3 × 3 matrix.
    let mut nlp = Custom::new(2, 1, quad_grad, no_cons, quad_hess);
    nlp.jac = vec![(0, 5)];
    let o = SolveOptions {
        linear_solver: LinearSolver::Sparse,
        ..SolveOptions::default()
    };
    let r = solve_nlp(&mut nlp, &[0.0, 0.0], &o).unwrap();
    let SolveStatus::LinearSolverFailed(msg) = &r.status else {
        panic!("{:?}", r.status);
    };
    assert!(msg.contains("(2, 5)") && msg.contains('3'), "{msg}");
}

#[test]
fn nan_objective_at_the_start_is_survived() {
    // The first reported objective value is NaN: the barrier function value is then +∞, but the
    // solve does not use it for the Newton step. min (z − 1)² has the minimizer z = 1.
    let mut nlp = Custom::new(1, 0, quad_grad, no_cons, quad_hess);
    nlp.nan_first = true;
    let r = solve_nlp(&mut nlp, &[0.0], &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Converged);
    assert!((r.z[0] - 1.0).abs() < 1e-6, "{:?}", r.z);
}

#[test]
fn constraint_infeasible_on_the_bounds_is_locally_infeasible() {
    // g(z) = z² + 1 = 0 with z ≥ 0 and f = 0. ‖g‖ = z² + 1 is minimal on the bound z = 0, where
    // it is 1: the only candidate, a local minimizer of the infeasibility with violation 1.
    fn cons(z: &[f64], g: &mut [f64]) {
        g[0] = z[0] * z[0] + 1.0;
    }
    fn grad(_: &[f64], g: &mut [f64]) -> f64 {
        g[0] = 0.0;
        0.0
    }
    fn hess(_: &[f64], _: f64, lambda: &[f64], v: &mut [f64]) {
        v[0] = 2.0 * lambda[0];
    }
    let mut nlp = Custom::new(1, 1, grad, cons, hess);
    nlp.lo = vec![0.0];
    let r = solve_nlp(&mut nlp, &[1.0], &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::LocallyInfeasible);
    assert!(r.z[0].abs() < 1e-3, "{:?}", r.z);
    assert!((r.primal_infeasibility - 1.0).abs() < 1e-5);
}

#[test]
fn solve_nlp_reports_time_limit_and_divergence() {
    let mut nlp = Custom::new(1, 0, quad_grad, no_cons, quad_hess);
    let o = SolveOptions {
        max_time: -1.0,
        ..SolveOptions::default()
    };
    let r = solve_nlp(&mut nlp, &[5.0], &o).unwrap();
    assert_eq!(r.status, SolveStatus::TimeLimit);
    assert_eq!(r.z[0], 5.0);
    let r = solve_nlp(&mut nlp, &[1e21], &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Diverged);
}

#[test]
fn solve_nlp_hugely_negative_curvature_cannot_be_regularized() {
    // f = −0.5e100 z² (gradient −1e100 z, Hessian −1e100): δw never exceeds the 1e40 cap
    // enough to make the KKT matrix positive definite.
    fn grad(z: &[f64], g: &mut [f64]) -> f64 {
        g[0] = -1e100 * z[0];
        -0.5e100 * z[0] * z[0]
    }
    fn hess(_: &[f64], sigma: f64, _: &[f64], v: &mut [f64]) {
        v[0] = -1e100 * sigma;
    }
    let mut nlp = Custom::new(1, 0, grad, no_cons, hess);
    let r = solve_nlp(&mut nlp, &[1.0], &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::RegularizationFailed);
}

// ---- interim line search with a domain error at the trial point -------------------------------

#[test]
fn interim_line_search_backs_off_from_a_log_domain_error() {
    // min y − 3 ln y from y = 10: f' = 1 − 3/y = 0.7, f'' = 3/y² = 0.03, so the Newton step is
    // −23.3 and lands at y < 0, where ln is a domain error; the line search halves until the
    // trial is in the domain. Stationary point y = 3, f = 3 − 3 ln 3 = −0.29583686600...
    let mut b = ModelBuilder::new();
    let yi = b.variable("y", 10.0, None, None);
    let y = b.var(yi);
    let three = b.num(3.0);
    let ln = b.call(Func::Log, y);
    let t = b.mul(three, ln);
    let f = b.sub(y, t);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let raw_interim = SolveOptions {
        domain_guard: false,
        ..opts(Algorithm::Interim)
    };
    let r = solve(&d, &[], &raw_interim).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!((r.x[0] - 3.0).abs() < 1e-5, "{:?}", r.x);
    assert!((r.objective - (3.0 - 3.0 * 3.0f64.ln())).abs() < 1e-8);
    assert!(r.log.iter().any(|l| l.ls_trials >= 1), "{:?}", r.log);

    // With standard domain protection (default), y >= 0 keeps every step in domain with 0 backtracks.
    let rg = solve(&d, &[], &opts(Algorithm::Interim)).unwrap();
    assert_eq!(rg.status, SolveStatus::Converged, "{}", rg.message);
    assert!((rg.x[0] - 3.0).abs() < 1e-5, "{:?}", rg.x);
    assert!(rg.log.iter().all(|l| l.ls_trials == 0), "{:?}", rg.log);
}

// ---- derivative evaluation errors --------------------------------------------------------------

#[test]
fn hessian_domain_error_is_tolerated_and_the_solve_converges() {
    // min y^1.5 + (y − 1)² from y = 0. At y = 0, f' = 1.5·√0 − 2 is finite but f'' = 0.75/√y is
    // not: the Hessian evaluation fails and the filter method must carry on without it. For
    // y > 0 stationarity is 1.5 s + 2 s² − 2 = 0 with s = √y (f' = 1.5 y^0.5 + 2(y − 1)), so
    // s = (−1.5 + √(2.25 + 16))/4 = 0.69303..., y = s² = 0.48030...
    let mut b = ModelBuilder::new();
    let yi = b.variable("y", 0.0, None, None);
    let y = b.var(yi);
    let e = b.num(1.5);
    let p = b.pow(y, e);
    let one = b.num(1.0);
    let d = b.sub(y, one);
    let two = b.num(2.0);
    let q = b.pow(d, two);
    let f = b.add(p, q);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let r = solve(&d, &[], &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    let s = (-1.5 + (2.25f64 + 16.0).sqrt()) / 4.0;
    assert!((r.x[0] - s * s).abs() < 1e-5, "{:?} vs {}", r.x, s * s);
}

#[test]
fn constraint_derivative_error_at_the_start_is_an_evaluation_error() {
    // (u·u)^0.5 ≤ 1 from u = 0: the row value is 0 but its derivative 0.5·(u²)^(−0.5)·2u is
    // infinite there, so the first Jacobian evaluation fails and the solve returns the error.
    let mut b = ModelBuilder::new();
    let ui = b.variable("u", 0.0, None, None);
    let u = b.var(ui);
    let uu = b.mul(u, u);
    let half = b.num(0.5);
    let r = b.pow(uu, half);
    let one = b.num(1.0);
    b.less_equal(r, one, origin("row", None));
    let d = b.sub(u, one);
    let f = b.mul(d, d);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let raw_opts = SolveOptions {
        domain_guard: false,
        ..SolveOptions::default()
    };
    let e = solve(&d, &[], &raw_opts).unwrap_err();
    assert_eq!(
        e.kind(),
        gekko_rs_core::diag::ErrorKind::DomainEvaluationError,
        "{e}"
    );
    assert!(e.to_string().contains("non-finite derivative"), "{e}");

    // With standard domain protection (default), the model converges cleanly to u = 1.
    // Because (u - 1)^2 has zero gradient at the active bound u = 1, the barrier offset scales as
    // sqrt(mu / 2); requesting tol = 1e-10 guarantees |u - 1| < 1e-5 without relying on overshoot.
    let rg = solve(
        &d,
        &[],
        &SolveOptions {
            tol: 1e-10,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(rg.status, SolveStatus::Converged, "{}", rg.message);
    assert!((rg.x[0] - 1.0).abs() < 1e-5, "{:?}", rg.x);
    assert_eq!(rg.domain_guards, 1);
}
