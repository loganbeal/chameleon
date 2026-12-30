//! Integration tests for the reduced-space filter-SQP active-set solver (`Algorithm::ActiveSet`).
//!
//! Reference optima are independent published values (Hock & Schittkowski 1981) or closed-form
//! analytical / brute-force solutions.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::ids::VariableId;
use gekko_rs_core::model::{Model, PinTarget, Sense};
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::minlp::{solve_minlp, MinlpOptions, MinlpStop};
use gekko_rs_solvers::{
    solve, ActiveSetOptions, ActiveSetStrategy, Algorithm, HessianApproximation, LinearSolver,
    SolveOptions, SolveReport, SolveStatus,
};

fn diff_model(m: Model) -> (DiffModel, Vec<f64>) {
    let p = m.parameter_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    (d, p)
}

fn solve_as(m: Model, opts: SolveOptions) -> SolveReport {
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

fn default_as_opts() -> SolveOptions {
    SolveOptions {
        algorithm: Algorithm::ActiveSet,
        ..SolveOptions::default()
    }
}

#[test]
fn strategies_all_solve_hs071_and_report_stats() {
    let ref_x = [1.0, 4.742999637, 3.821149984, 1.379408291];
    let ref_f = 17.0140172891;
    for strategy in [
        ActiveSetStrategy::Hybrid,
        ActiveSetStrategy::Classic,
        ActiveSetStrategy::Pdas,
    ] {
        let mut opts = default_as_opts();
        opts.active_set = ActiveSetOptions {
            strategy,
            ..ActiveSetOptions::default()
        };
        let r = solve_as(hs071(), opts);
        assert_eq!(
            r.status,
            SolveStatus::Converged,
            "{strategy:?}: {}",
            r.message
        );
        assert!(
            (r.objective - ref_f).abs() < 1e-6,
            "{strategy:?}: f={}",
            r.objective
        );
        for (got, want) in r.x.iter().zip(&ref_x) {
            assert!(
                (got - want).abs() < 1e-5,
                "{strategy:?}: {:?} vs {:?}",
                r.x,
                ref_x
            );
        }
        let st = r.active_set_stats;
        assert!(st.minor_iterations >= 1, "{strategy:?}");
        assert!(st.factorizations >= 1, "{strategy:?}");
        assert_eq!(st.semi_active_constraints, 0, "{strategy:?}");
        // At HS071 optimum, x1=1 (lower bound) and prod=25 (inequality) are both active.
        assert!(
            st.active_constraints >= 2,
            "{strategy:?}: active={}",
            st.active_constraints
        );
        assert!(
            r.halley_stats.attempted >= 1 && r.halley_stats.accepted >= 1,
            "{strategy:?}: halley_stats={:?}",
            r.halley_stats
        );
    }
}

#[test]
fn pure_lp_converges_to_exact_vertex() {
    // min -3x - 2y s.t. x + y <= 4, 2x + y <= 5, x >= 0, y >= 0
    // Unique vertex optimum: (x, y) = (1, 3), f = -9.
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

    let r = solve_as(b.finish(), default_as_opts());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!((r.x[0] - 1.0).abs() < 1e-6, "x={:?}", r.x);
    assert!((r.x[1] - 3.0).abs() < 1e-6, "x={:?}", r.x);
    assert!((r.objective + 9.0).abs() < 1e-6, "f={}", r.objective);
}

#[test]
fn convex_qp_with_inactive_and_active_inequalities() {
    // min (x - 2)^2 + (y - 2)^2 s.t. x + y <= 3, x + 2y <= 10 (inactive), x >= 0, y >= 0
    // Unique optimum: x = y = 1.5, f = 0.5.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.5, Some(0.0), Some(5.0));
    let y = b.variable("y", 0.5, Some(0.0), Some(5.0));
    let (ex, ey) = (b.var(x), b.var(y));
    let c2 = b.num(2.0);
    let dx = b.sub(ex, c2);
    let dy = b.sub(ey, c2);
    let p2 = b.num(2.0);
    let dx2 = b.pow(dx, p2);
    let dy2 = b.pow(dy, p2);
    let obj = b.add(dx2, dy2);
    b.objective(obj, Sense::Minimize, origin("obj", None));
    let s1 = b.add(ex, ey);
    let c3 = b.num(3.0);
    b.less_equal(s1, c3, origin("active_c", None));
    let two_y = b.mul(c2, ey);
    let s2 = b.add(ex, two_y);
    let c10 = b.num(10.0);
    b.less_equal(s2, c10, origin("inactive_c", None));

    let r = solve_as(b.finish(), default_as_opts());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!((r.x[0] - 1.5).abs() < 1e-6);
    assert!((r.x[1] - 1.5).abs() < 1e-6);
    assert!((r.objective - 0.5).abs() < 1e-6);
    let st = r.active_set_stats;
    assert_eq!(st.active_constraints, 1);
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
            let mut opts = default_as_opts();
            opts.hessian_approximation = hess;
            opts.linear_solver = ls;
            let r = solve_as(hs071(), opts);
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
    // x + y == 5, x <= 1, y <= 1 -> infeasible.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, Some(0.0), Some(1.0));
    let y = b.variable("y", 0.0, Some(0.0), Some(1.0));
    let (ex, ey) = (b.var(x), b.var(y));
    let sum = b.add(ex, ey);
    let c5 = b.num(5.0);
    b.equal(sum, c5, origin("infeas_eq", None));
    let obj = b.add(ex, ey);
    b.objective(obj, Sense::Minimize, origin("obj", None));

    let r = solve_as(b.finish(), default_as_opts());
    assert_eq!(r.status, SolveStatus::LocallyInfeasible, "{}", r.message);
}

#[test]
fn minlp_knapsack_with_active_set_matches_enumeration() {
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
    let (r, s) = solve_minlp(&d, &x0, &p, &default_as_opts(), &MinlpOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!(s.stop, MinlpStop::Finished);
    assert!(
        (-r.objective - best).abs() < 1e-6,
        "{} vs {best}",
        -r.objective
    );
}
