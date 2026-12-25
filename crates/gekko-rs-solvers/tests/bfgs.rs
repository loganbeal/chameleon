//! Integration tests for optional BFGS and compact L-BFGS Hessian approximations in the NLP solver.
//!
//! Independently validates solutions against published Hock–Schittkowski optima (Hock &
//! Schittkowski 1981) and closed-form analytical solutions across dense and sparse KKT backends,
//! proves `Nlp::hessian` is never invoked (including during feasibility restoration), and tests
//! scalability on a larger sparse problem.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::diag::{ErrorKind, ModelError};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, ExprId};
use gekko_rs_solvers::filter::solve_nlp;
use gekko_rs_solvers::{
    solve, Algorithm, HessianApproximation, LinearSolver, MuStrategy, Nlp, SolveOptions,
    SolveReport, SolveStatus,
};

fn sq(b: &mut ModelBuilder, e: ExprId) -> ExprId {
    let two = b.num(2.0);
    b.pow(e, two)
}

fn vars(b: &mut ModelBuilder, init: &[f64], lo: Option<f64>, hi: Option<f64>) -> Vec<ExprId> {
    init.iter()
        .enumerate()
        .map(|(i, &v)| {
            let id = b.variable(format!("x{}", i + 1), v, lo, hi);
            b.var(id)
        })
        .collect()
}

fn solve_model(
    b: ModelBuilder,
    hess: HessianApproximation,
    linear_solver: LinearSolver,
    mu_strategy: MuStrategy,
) -> SolveReport {
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let p = d.compiled().model().parameter_point().unwrap();
    let opts = SolveOptions {
        tol: 1e-7,
        max_iter: 400,
        linear_solver,
        mu_strategy,
        hessian_approximation: hess,
        ..SolveOptions::default()
    };
    solve(&d, &p, &opts).unwrap()
}

fn assert_solution(r: &SolveReport, x: &[f64], f: f64, label: &str) {
    assert!(
        r.status.is_success(),
        "{label}: expected success, got {:?} ({})",
        r.status,
        r.message
    );
    for (a, e) in r.x.iter().zip(x) {
        assert!(
            (a - e).abs() <= 1e-4 * e.abs().max(1.0),
            "{label}: x {:?} vs {x:?}",
            r.x
        );
    }
    assert!(
        (r.objective - f).abs() <= 1e-5 * f.abs().max(1.0),
        "{label}: f {} vs {f}",
        r.objective
    );
    assert!(
        r.primal_infeasibility <= 1e-5,
        "{label}: inf_pr {}",
        r.primal_infeasibility
    );
}

fn rosenbrock_model() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[-1.2, 1.0], None, None);
    let one = b.num(1.0);
    let hundred = b.num(100.0);
    let t1 = b.sub(one, x[0]);
    let t1 = sq(&mut b, t1);
    let x2 = sq(&mut b, x[0]);
    let t2 = b.sub(x[1], x2);
    let t2 = sq(&mut b, t2);
    let t2 = b.mul(hundred, t2);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    b
}

fn hs006_model() -> ModelBuilder {
    // min (1-x1)^2  s.t. 10 (x2 - x1^2) = 0 ; x0 = (-1.2, 1) ; x* = (1, 1), f* = 0
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[-1.2, 1.0], None, None);
    let one = b.num(1.0);
    let ten = b.num(10.0);
    let t = b.sub(one, x[0]);
    let f = sq(&mut b, t);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let x1s = sq(&mut b, x[0]);
    let d = b.sub(x[1], x1s);
    let c = b.mul(ten, d);
    let z = b.num(0.0);
    b.equal(c, z, origin("equation 1", None));
    b
}

fn hs021_model() -> ModelBuilder {
    // min 0.01 x1^2 + x2^2 - 100 s.t. 10 x1 - x2 >= 10, 2<=x1<=50, -50<=x2<=50 ; x* = (2, 0)
    let mut b = ModelBuilder::new();
    let x1 = b.variable("x1", -1.0, Some(2.0), Some(50.0));
    let x2 = b.variable("x2", -1.0, Some(-50.0), Some(50.0));
    let (x1, x2) = (b.var(x1), b.var(x2));
    let c001 = b.num(0.01);
    let a = sq(&mut b, x1);
    let a = b.mul(c001, a);
    let bb = sq(&mut b, x2);
    let hundred = b.num(100.0);
    let f = b.add(a, bb);
    let f = b.sub(f, hundred);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let ten = b.num(10.0);
    let t = b.mul(ten, x1);
    let lhs = b.sub(t, x2);
    b.greater_equal(lhs, ten, origin("equation 1", None));
    b
}

fn hs035_model() -> ModelBuilder {
    // min 9 - 8x1 - 6x2 - 4x3 + 2x1^2 + 2x2^2 + x3^2 + 2x1x2 + 2x1x3
    // s.t. x1 + x2 + 2x3 <= 3, x >= 0 ; x* = (4/3, 7/9, 4/9), f* = 1/9
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[0.5, 0.5, 0.5], Some(0.0), None);
    let mut terms = vec![b.num(9.0)];
    for (c, i) in [(-8.0, 0), (-6.0, 1), (-4.0, 2)] {
        let cc = b.num(c);
        terms.push(b.mul(cc, x[i]));
    }
    for (c, i) in [(2.0, 0), (2.0, 1), (1.0, 2)] {
        let cc = b.num(c);
        let s = sq(&mut b, x[i]);
        terms.push(b.mul(cc, s));
    }
    for (i, j) in [(0, 1), (0, 2)] {
        let cc = b.num(2.0);
        let p = b.mul(x[i], x[j]);
        terms.push(b.mul(cc, p));
    }
    let mut f = terms[0];
    for t in &terms[1..] {
        f = b.add(f, *t);
    }
    b.objective(f, Sense::Minimize, origin("objective", None));
    let two = b.num(2.0);
    let t3 = b.mul(two, x[2]);
    let s = b.add(x[0], x[1]);
    let lhs = b.add(s, t3);
    let three = b.num(3.0);
    b.less_equal(lhs, three, origin("equation 1", None));
    b
}

fn hs071_model() -> ModelBuilder {
    // min x1 x4 (x1+x2+x3) + x3 s.t. x1x2x3x4 >= 25, sum x^2 = 40, 1<=x<=5, x0 = (1,5,5,1)
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[1.0, 5.0, 5.0, 1.0], Some(1.0), Some(5.0));
    let s = b.add(x[0], x[1]);
    let s = b.add(s, x[2]);
    let p = b.mul(x[0], x[3]);
    let p = b.mul(p, s);
    let f = b.add(p, x[2]);
    b.objective(f, Sense::Minimize, origin("objective", None));

    let p01 = b.mul(x[0], x[1]);
    let p23 = b.mul(x[2], x[3]);
    let prod = b.mul(p01, p23);
    let c25 = b.num(25.0);
    b.greater_equal(prod, c25, origin("inequality", None));

    let mut ss = sq(&mut b, x[0]);
    for &xi in &x[1..] {
        let si = sq(&mut b, xi);
        ss = b.add(ss, si);
    }
    let c40 = b.num(40.0);
    b.equal(ss, c40, origin("equality", None));
    b
}

#[test]
fn known_optima_converge_with_bfgs_and_lbfgs_dense_and_sparse() {
    let modes = [
        ("bfgs", HessianApproximation::Bfgs),
        ("lbfgs-6", HessianApproximation::limited_memory()),
        (
            "lbfgs-10",
            HessianApproximation::LimitedMemory { history: 10 },
        ),
    ];
    let backends = [
        ("dense", LinearSolver::Dense),
        ("sparse", LinearSolver::Sparse),
    ];
    for (m_name, hess) in modes {
        for (b_name, ls) in backends {
            let tag = format!("{m_name}/{b_name}");
            assert_solution(
                &solve_model(rosenbrock_model(), hess, ls, MuStrategy::Adaptive),
                &[1.0, 1.0],
                0.0,
                &format!("rosenbrock/{tag}"),
            );
            assert_solution(
                &solve_model(hs006_model(), hess, ls, MuStrategy::Adaptive),
                &[1.0, 1.0],
                0.0,
                &format!("hs006/{tag}"),
            );
            assert_solution(
                &solve_model(hs021_model(), hess, ls, MuStrategy::Adaptive),
                &[2.0, 0.0],
                -99.96,
                &format!("hs021/{tag}"),
            );
            assert_solution(
                &solve_model(hs035_model(), hess, ls, MuStrategy::Adaptive),
                &[4.0 / 3.0, 7.0 / 9.0, 4.0 / 9.0],
                1.0 / 9.0,
                &format!("hs035/{tag}"),
            );
            assert_solution(
                &solve_model(hs071_model(), hess, ls, MuStrategy::Adaptive),
                &[1.0, 4.742999637, 3.821149984, 1.379408291],
                17.0140172891,
                &format!("hs071/{tag}"),
            );
        }
    }
}

#[test]
fn hs071_works_under_all_mu_strategies_with_lbfgs_and_bfgs() {
    for hess in [
        HessianApproximation::Bfgs,
        HessianApproximation::limited_memory(),
    ] {
        for mu in [
            MuStrategy::Adaptive,
            MuStrategy::AdaptiveQualityFunction,
            MuStrategy::Monotone,
        ] {
            let r = solve_model(hs071_model(), hess, LinearSolver::Auto, mu);
            assert_solution(
                &r,
                &[1.0, 4.742999637, 3.821149984, 1.379408291],
                17.0140172891,
                &format!("hs071/{hess:?}/{mu:?}"),
            );
        }
    }
}

#[test]
fn linear_program_converges_with_bfgs_and_lbfgs() {
    // min -3 x1 - 2 x2  s.t. x1 + x2 <= 4, 2 x1 + x2 <= 6, x1, x2 >= 0
    // Vertex optimum: x* = (2, 2), f* = -10.
    let build = || {
        let mut b = ModelBuilder::new();
        let x = vars(&mut b, &[0.5, 0.5], Some(0.0), None);
        let c1 = b.num(-3.0);
        let c2 = b.num(-2.0);
        let t1 = b.mul(c1, x[0]);
        let t2 = b.mul(c2, x[1]);
        let f = b.add(t1, t2);
        b.objective(f, Sense::Minimize, origin("obj", None));
        let s1 = b.add(x[0], x[1]);
        let four = b.num(4.0);
        b.less_equal(s1, four, origin("c1", None));
        let two = b.num(2.0);
        let tx = b.mul(two, x[0]);
        let s2 = b.add(tx, x[1]);
        let six = b.num(6.0);
        b.less_equal(s2, six, origin("c2", None));
        b
    };
    for hess in [
        HessianApproximation::Bfgs,
        HessianApproximation::limited_memory(),
    ] {
        let r = solve_model(build(), hess, LinearSolver::Auto, MuStrategy::Adaptive);
        assert_solution(&r, &[2.0, 2.0], -10.0, &format!("lp/{hess:?}"));
    }
}

#[test]
fn infeasible_problem_triggers_restoration_and_reports_locally_infeasible() {
    // min x^2  s.t. x^2 + 1 = 0  -> infeasible; minimal violation at x = 0 (violation 1).
    let build = || {
        let mut b = ModelBuilder::new();
        let x = vars(&mut b, &[2.0], None, None);
        let f = sq(&mut b, x[0]);
        b.objective(f, Sense::Minimize, origin("obj", None));
        let one = b.num(1.0);
        let c = b.add(f, one);
        let zero = b.num(0.0);
        b.equal(c, zero, origin("impossible", None));
        b
    };
    for hess in [
        HessianApproximation::Bfgs,
        HessianApproximation::limited_memory(),
    ] {
        let r = solve_model(build(), hess, LinearSolver::Auto, MuStrategy::Adaptive);
        assert_eq!(
            r.status,
            SolveStatus::LocallyInfeasible,
            "{hess:?}: {}",
            r.message
        );
        assert!(r.x[0].abs() < 1e-4, "{hess:?}: x = {:?}", r.x);
        assert!((r.primal_infeasibility - 1.0).abs() < 1e-4);
    }
}

/// Custom `Nlp` whose `hessian()` panics if ever called, proving BFGS / L-BFGS never evaluate
/// exact second derivatives (both in the main loop and inside feasibility restoration).
struct NoHessianNlp {
    infeasible: bool,
    lo: Vec<f64>,
    hi: Vec<f64>,
    jac_struct: Vec<(usize, usize)>,
}

impl NoHessianNlp {
    fn circle_problem() -> Self {
        // min (x1 - 3)^2 + (x2 - 4)^2  s.t. x1^2 + x2^2 - 1 = 0  ->  x* = (3/5, 4/5), f* = 16.
        Self {
            infeasible: false,
            lo: vec![f64::NEG_INFINITY; 2],
            hi: vec![f64::INFINITY; 2],
            jac_struct: vec![(0, 0), (0, 1)],
        }
    }

    fn infeasible_problem() -> Self {
        // min x1^2 + x2^2  s.t. x1^2 + x2^2 + 1 = 0  -> locally infeasible at (0, 0).
        Self {
            infeasible: true,
            lo: vec![f64::NEG_INFINITY; 2],
            hi: vec![f64::INFINITY; 2],
            jac_struct: vec![(0, 0), (0, 1)],
        }
    }
}

impl Nlp for NoHessianNlp {
    fn n(&self) -> usize {
        2
    }
    fn m(&self) -> usize {
        1
    }
    fn lower(&self) -> &[f64] {
        &self.lo
    }
    fn upper(&self) -> &[f64] {
        &self.hi
    }
    fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError> {
        if self.infeasible {
            Ok(z[0] * z[0] + z[1] * z[1])
        } else {
            Ok((z[0] - 3.0).powi(2) + (z[1] - 4.0).powi(2))
        }
    }
    fn gradient(&mut self, z: &[f64], grad: &mut [f64]) -> Result<f64, ModelError> {
        if self.infeasible {
            grad[0] = 2.0 * z[0];
            grad[1] = 2.0 * z[1];
        } else {
            grad[0] = 2.0 * (z[0] - 3.0);
            grad[1] = 2.0 * (z[1] - 4.0);
        }
        self.objective(z)
    }
    fn constraints(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
        let shift = if self.infeasible { 1.0 } else { -1.0 };
        g[0] = z[0] * z[0] + z[1] * z[1] + shift;
        Ok(())
    }
    fn jacobian_structure(&self) -> &[(usize, usize)] {
        &self.jac_struct
    }
    fn jacobian(&mut self, z: &[f64], g: &mut [f64], vals: &mut [f64]) -> Result<(), ModelError> {
        self.constraints(z, g)?;
        vals[0] = 2.0 * z[0];
        vals[1] = 2.0 * z[1];
        Ok(())
    }
    fn hessian_structure(&self) -> &[(usize, usize)] {
        panic!("hessian_structure() must not be called in BFGS / L-BFGS mode")
    }
    fn hessian(
        &mut self,
        _z: &[f64],
        _sigma: f64,
        _lambda: &[f64],
        _vals: &mut [f64],
    ) -> Result<(), ModelError> {
        panic!("hessian() must not be called in BFGS / L-BFGS mode")
    }
}

#[test]
fn bfgs_and_lbfgs_never_call_nlp_hessian() {
    for hess in [
        HessianApproximation::Bfgs,
        HessianApproximation::limited_memory(),
    ] {
        let opts = SolveOptions {
            tol: 1e-8,
            hessian_approximation: hess,
            ..SolveOptions::default()
        };
        let mut nlp = NoHessianNlp::circle_problem();
        let r = solve_nlp(&mut nlp, &[0.1, 0.2], &opts).unwrap();
        assert_eq!(r.status, SolveStatus::Converged, "{hess:?}");
        assert!((r.z[0] - 0.6).abs() < 1e-6 && (r.z[1] - 0.8).abs() < 1e-6);
        assert!((r.objective - 16.0).abs() < 1e-6);
        // Multiplier of x1^2 + x2^2 - 1 = 0 at (0.6, 0.8): 2(x - c) + 2λx = 0 => λ = 4.
        assert!((r.lambda[0] - 4.0).abs() < 1e-5, "lambda = {:?}", r.lambda);

        // Infeasible problem triggers feasibility restoration, which must also never call hessian().
        let mut inf = NoHessianNlp::infeasible_problem();
        let r = solve_nlp(&mut inf, &[1.5, -1.0], &opts).unwrap();
        assert_eq!(r.status, SolveStatus::LocallyInfeasible, "{hess:?}");
        assert!(r.restorations >= 1);
    }
}

/// Large sparse problem (n = 80 > AUTO_DENSE_MAX = 50): chained Rosenbrock with a linear sum
/// constraint, solved via sparse L-BFGS without evaluating second derivatives.
#[test]
fn lbfgs_scales_to_sparse_large_problem() {
    let n = 80;
    let mut b = ModelBuilder::new();
    let init: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { -0.5 } else { 1.2 })
        .collect();
    let x = vars(&mut b, &init, Some(-5.0), Some(5.0));
    let one = b.num(1.0);
    let ten = b.num(10.0);
    let mut obj = b.num(0.0);
    for i in 0..n - 1 {
        let t1 = b.sub(one, x[i]);
        let t1 = sq(&mut b, t1);
        let xi2 = sq(&mut b, x[i]);
        let t2 = b.sub(x[i + 1], xi2);
        let t2 = sq(&mut b, t2);
        let t2 = b.mul(ten, t2);
        let pair = b.add(t1, t2);
        obj = b.add(obj, pair);
    }
    b.objective(obj, Sense::Minimize, origin("obj", None));
    // Sum constraint satisfied at the exact minimizer x = (1, 1, ..., 1).
    let mut sum = x[0];
    for &xi in &x[1..] {
        sum = b.add(sum, xi);
    }
    let rhs = b.num(n as f64);
    b.equal(sum, rhs, origin("sum", None));

    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let opts = SolveOptions {
        tol: 1e-6,
        max_iter: 400,
        linear_solver: LinearSolver::Sparse,
        hessian_approximation: HessianApproximation::LimitedMemory { history: 10 },
        ..SolveOptions::default()
    };
    let r = solve(&d, &[], &opts).unwrap();
    assert!(
        r.status.is_success(),
        "status {:?}: {}",
        r.status,
        r.message
    );
    assert!(r.objective < 1e-8, "objective = {}", r.objective);
    for (i, &xi) in r.x.iter().enumerate() {
        assert!((xi - 1.0).abs() < 1e-3, "x[{i}] = {xi}");
    }
}

#[test]
fn interim_algorithm_rejects_bfgs_with_unsupported_feature() {
    let d = DiffModel::new(CompiledModel::new(rosenbrock_model().finish()).unwrap());
    for hess in [
        HessianApproximation::Bfgs,
        HessianApproximation::limited_memory(),
    ] {
        let opts = SolveOptions {
            algorithm: Algorithm::Interim,
            hessian_approximation: hess,
            ..SolveOptions::default()
        };
        let err = solve(&d, &[], &opts).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnsupportedFeature);
        assert_eq!(
            err.diagnostics[0].feature.as_deref(),
            Some("solver.interim_hessian_approximation")
        );
    }
}
