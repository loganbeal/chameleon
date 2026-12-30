//! Integration tests for the hybrid semi-active-set solver (`Algorithm::SemiActive`).
//!
//! Reference optima are independent published values (Hock & Schittkowski 1981; Wächter & Biegler
//! 2000 counterexample) or closed-form / brute-force solutions.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::ids::VariableId;
use gekko_rs_core::model::{Model, PinTarget, Sense};
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::minlp::{solve_minlp, MinlpOptions, MinlpStop};
use gekko_rs_solvers::{
    solve, Algorithm, HessianApproximation, LinearSolver, MuStrategy, SemiActiveOptions,
    SolveOptions, SolveReport, SolveStatus,
};

fn diff_model(m: Model) -> (DiffModel, Vec<f64>) {
    let p = m.parameter_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    (d, p)
}

fn solve_sa(m: Model, opts: SolveOptions) -> SolveReport {
    let (d, p) = diff_model(m);
    solve(&d, &p, &opts).unwrap()
}

fn hs071() -> Model {
    let mut b = ModelBuilder::new();
    let x1 = b.variable("x1", 1.0, Some(1.0), Some(5.0));
    let x2 = b.variable("x2", 5.0, Some(1.0), Some(5.0));
    let x3 = b.variable("x3", 5.0, Some(1.0), Some(5.0));
    let x4 = b.variable("x4", 1.0, Some(1.0), Some(5.0));
    let (e1, e2, e3, e4) = (b.var(x1), b.var(x2), b.var(x3), b.var(x4));
    let p12 = b.mul(e1, e2);
    let p123 = b.mul(p12, e3);
    let prod = b.mul(p123, e4);
    let c25 = b.num(25.0);
    b.greater_equal(prod, c25, origin("prod_ge_25", None));
    let two = b.num(2.0);
    let s1 = b.pow(e1, two);
    let s2 = b.pow(e2, two);
    let s3 = b.pow(e3, two);
    let s4 = b.pow(e4, two);
    let sum12 = b.add(s1, s2);
    let sum34 = b.add(s3, s4);
    let sq = b.add(sum12, sum34);
    let c40 = b.num(40.0);
    b.equal(sq, c40, origin("sum_sq_eq_40", None));
    let x12 = b.add(e1, e2);
    let x123 = b.add(x12, e3);
    let x14 = b.mul(e1, e4);
    let term = b.mul(x14, x123);
    let obj = b.add(term, e3);
    b.objective(obj, Sense::Minimize, origin("obj", None));
    b.finish()
}

fn default_sa_opts() -> SolveOptions {
    SolveOptions {
        algorithm: Algorithm::SemiActive,
        ..SolveOptions::default()
    }
}

#[test]
fn hs071_converges_under_adaptive_and_monotone_mu() {
    let ref_x = [1.0, 4.742999637, 3.821149984, 1.379408291];
    let ref_f = 17.0140172891;
    for mu_strategy in [MuStrategy::Adaptive, MuStrategy::Monotone] {
        for init_inactive in [true, false] {
            let mut opts = default_sa_opts();
            opts.mu_strategy = mu_strategy;
            opts.semi_active = SemiActiveOptions {
                init_inactive,
                ..SemiActiveOptions::default()
            };
            let r = solve_sa(hs071(), opts);
            assert_eq!(
                r.status,
                SolveStatus::Converged,
                "{mu_strategy:?}/init_inactive={init_inactive}: {}",
                r.message
            );
            assert!((r.objective - ref_f).abs() < 1e-6);
            for (got, want) in r.x.iter().zip(&ref_x) {
                assert!((got - want).abs() < 1e-5, "{:?} vs {:?}", r.x, ref_x);
            }
            assert!(r.active_set_stats.factorizations >= 1);
            assert!(
                r.halley_stats.attempted >= 1 && r.halley_stats.accepted >= 1,
                "{mu_strategy:?}/init_inactive={init_inactive}: halley_stats={:?}",
                r.halley_stats
            );
        }
    }
}

#[test]
fn omits_far_inactive_inequalities_and_activates_binding_ones() {
    // min (x - 2)^2 + (y - 2)^2 s.t. x + y <= 3 (binding), plus 20 redundant far inequalities
    // x + y <= 100 + k. Unique optimum: x = y = 1.5, f = 0.5.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.5, Some(0.0), Some(10.0));
    let y = b.variable("y", 0.5, Some(0.0), Some(10.0));
    let (ex, ey) = (b.var(x), b.var(y));
    let c2 = b.num(2.0);
    let dx = b.sub(ex, c2);
    let dy = b.sub(ey, c2);
    let dx2 = b.pow(dx, c2);
    let dy2 = b.pow(dy, c2);
    let obj = b.add(dx2, dy2);
    b.objective(obj, Sense::Minimize, origin("obj", None));
    let s = b.add(ex, ey);
    let c3 = b.num(3.0);
    b.less_equal(s, c3, origin("binding", None));
    for k in 0..20 {
        let rhs = b.num(100.0 + k as f64);
        b.less_equal(s, rhs, origin(format!("far_{k}"), None));
    }

    let r = solve_sa(b.finish(), default_sa_opts());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!((r.x[0] - 1.5).abs() < 1e-6);
    assert!((r.x[1] - 1.5).abs() < 1e-6);
    assert!((r.objective - 0.5).abs() < 1e-6);
    // All 20 far-interior inequalities stayed Inactive throughout (never entered A or S).
    assert!(
        r.active_set_stats.active_constraints + r.active_set_stats.semi_active_constraints <= 3,
        "stats={:?}",
        r.active_set_stats
    );
}

#[test]
fn escapes_wachter_biegler_counterexample() {
    // Classic Wächter & Biegler (2000) counterexample:
    // min x1  s.t.  x1^2 - x2 - 1 = 0,  x1 - x3 - 0.5 = 0,  x2 >= 0,  x3 >= 0
    // Starting at (-2, 3, 1): pure line-search SQP gets trapped at infeasible x1 = -1,
    // whereas the semi-active barrier + restoration escapes across x1 = 0 to the unique
    // feasible optimum (x1, x2, x3) = (1, 0, 0.5), f = 1.
    let mut b = ModelBuilder::new();
    let x1 = b.variable("x1", -2.0, None, None);
    let x2 = b.variable("x2", 3.0, Some(0.0), None);
    let x3 = b.variable("x3", 1.0, Some(0.0), None);
    let (e1, e2, e3) = (b.var(x1), b.var(x2), b.var(x3));
    let two = b.num(2.0);
    let x1sq = b.pow(e1, two);
    let d1 = b.sub(x1sq, e2);
    let c1 = b.num(1.0);
    b.equal(d1, c1, origin("eq1", None));
    let d2 = b.sub(e1, e3);
    let c05 = b.num(0.5);
    b.equal(d2, c05, origin("eq2", None));
    b.objective(e1, Sense::Minimize, origin("obj", None));

    let r = solve_sa(b.finish(), default_sa_opts());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!((r.x[0] - 1.0).abs() < 1e-5, "x={:?}", r.x);
    assert!(r.x[1].abs() < 1e-5, "x={:?}", r.x);
    assert!((r.x[2] - 0.5).abs() < 1e-5, "x={:?}", r.x);
}

#[test]
fn pure_lp_converges_to_exact_vertex() {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, Some(0.0), None);
    let y = b.variable("y", 0.0, Some(0.0), None);
    let (ex, ey) = (b.var(x), b.var(y));
    let sum = b.add(ex, ey);
    let c4 = b.num(4.0);
    b.less_equal(sum, c4, origin("c1", None));
    let c2 = b.num(2.0);
    let two_x = b.mul(c2, ex);
    let lin2 = b.add(two_x, ey);
    let c5 = b.num(5.0);
    b.less_equal(lin2, c5, origin("c2", None));
    let cm3 = b.num(-3.0);
    let cm2 = b.num(-2.0);
    let t1 = b.mul(cm3, ex);
    let t2 = b.mul(cm2, ey);
    let obj = b.add(t1, t2);
    b.objective(obj, Sense::Minimize, origin("obj", None));

    let r = solve_sa(b.finish(), default_sa_opts());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!((r.x[0] - 1.0).abs() < 1e-5, "x={:?}", r.x);
    assert!((r.x[1] - 3.0).abs() < 1e-5, "x={:?}", r.x);
    assert!((r.objective + 9.0).abs() < 1e-5, "f={}", r.objective);
}

#[test]
fn quasi_newton_hessians_and_linear_solvers_solve_hs071() {
    let ref_f = 17.0140172891;
    for hess in [
        HessianApproximation::Exact,
        HessianApproximation::Bfgs,
        HessianApproximation::LimitedMemory { history: 6 },
    ] {
        for ls in [LinearSolver::Dense, LinearSolver::Sparse] {
            let mut opts = default_sa_opts();
            opts.hessian_approximation = hess;
            opts.linear_solver = ls;
            let r = solve_sa(hs071(), opts);
            assert!(
                matches!(r.status, SolveStatus::Converged | SolveStatus::Acceptable),
                "{hess:?}/{ls:?}: {}",
                r.message
            );
            assert!(
                (r.objective - ref_f).abs() < 1e-4,
                "{hess:?}/{ls:?}: f={}",
                r.objective
            );
        }
    }
}

#[test]
fn locally_infeasible_problem_is_detected() {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, Some(0.0), Some(1.0));
    let y = b.variable("y", 0.0, Some(0.0), Some(1.0));
    let (ex, ey) = (b.var(x), b.var(y));
    let sum = b.add(ex, ey);
    let c5 = b.num(5.0);
    b.equal(sum, c5, origin("infeas_eq", None));
    let obj = b.add(ex, ey);
    b.objective(obj, Sense::Minimize, origin("obj", None));

    let r = solve_sa(b.finish(), default_sa_opts());
    assert_eq!(r.status, SolveStatus::LocallyInfeasible, "{}", r.message);
}

#[test]
fn minlp_knapsack_with_semi_active_matches_enumeration() {
    let v = [10.0, 13.0, 7.0, 8.0, 4.0, 9.0];
    let w = [3.0, 4.0, 2.0, 3.0, 1.0, 4.0];
    let cap = 9.0;
    let mut best = f64::NEG_INFINITY;
    for mask in 0u32..(1 << v.len()) {
        let (mut vv, mut ww) = (0.0, 0.0);
        for i in 0..v.len() {
            if mask & (1 << i) != 0 {
                vv += v[i];
                ww += w[i];
            }
        }
        if ww <= cap {
            best = best.max(vv);
        }
    }
    let mut b = ModelBuilder::new();
    let z: Vec<VariableId> = (0..v.len())
        .map(|i| {
            let id = b.variable(format!("z{i}"), 0.0, Some(0.0), Some(1.0));
            b.integer(PinTarget::Variable(id));
            id
        })
        .collect();
    let mut val = b.num(0.0);
    let mut wt = b.num(0.0);
    for i in 0..v.len() {
        let ze = b.var(z[i]);
        let cv = b.num(v[i]);
        let cw = b.num(w[i]);
        let tv = b.mul(cv, ze);
        let tw = b.mul(cw, ze);
        val = b.add(val, tv);
        wt = b.add(wt, tw);
    }
    let c = b.num(cap);
    b.less_equal(wt, c, origin("capacity", None));
    b.objective(val, Sense::Maximize, origin("value", None));
    let m = b.finish();
    let x0 = m.initial_point().unwrap();
    let (d, p) = diff_model(m);
    let (r, s) = solve_minlp(&d, &x0, &p, &default_sa_opts(), &MinlpOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!(s.stop, MinlpStop::Finished);
    assert!(
        (-r.objective - best).abs() < 1e-6,
        "{} vs {best}",
        -r.objective
    );
}
