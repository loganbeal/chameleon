//! Feasibility restoration of the filter method (W&B 2006 §3.3) on the nonconvex problem of
//! GEKKO's `Global_Optimization.ipynb` example (the Phase 4 acceptance set):
//!
//! ```text
//! min 1000 − x1² − 2x2² − x3² − x1x2 − x1x3
//! s.t. 8x1 + 14x2 + 7x3 = 56,   x1² + x2² + x3² ≥ 25,   x ≥ 0
//! ```
//!
//! The equality and `x ≥ 0` form the triangle with vertices (7,0,0), (0,4,0), (0,0,8). The
//! objective is concave, so local minima sit at vertices: f(7,0,0) = 951, f(0,0,8) = 936; the
//! vertex (0,4,0) has ‖x‖² = 16 < 25 and ‖x‖² decreases along both edges leaving it, so it is a
//! strict local minimizer of the infeasibility (violation 9). These facts are checked by hand
//! above, independently of the solver.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::{solve, Algorithm, SolveOptions, SolveReport, SolveStatus};

fn model(x0: [f64; 3]) -> DiffModel {
    let mut b = ModelBuilder::new();
    let v: Vec<_> = x0
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let id = b.variable(format!("x{}", i + 1), x, Some(0.0), None);
            b.var(id)
        })
        .collect();
    let sq: Vec<_> = v.iter().map(|&x| b.mul(x, x)).collect();
    let c8 = b.num(8.0);
    let c14 = b.num(14.0);
    let c7 = b.num(7.0);
    let t1 = b.mul(c8, v[0]);
    let t2 = b.mul(c14, v[1]);
    let t3 = b.mul(c7, v[2]);
    let s = b.add(t1, t2);
    let lin = b.add(s, t3);
    let c56 = b.num(56.0);
    b.equal(lin, c56, origin("equation 1", None));
    let s = b.add(sq[0], sq[1]);
    let norm2 = b.add(s, sq[2]);
    let c25 = b.num(25.0);
    b.greater_equal(norm2, c25, origin("equation 2", None));
    let two = b.num(2.0);
    let m2 = b.mul(two, sq[1]);
    let x12 = b.mul(v[0], v[1]);
    let x13 = b.mul(v[0], v[2]);
    let c1000 = b.num(1000.0);
    let f = b.sub(c1000, sq[0]);
    let f = b.sub(f, m2);
    let f = b.sub(f, sq[2]);
    let f = b.sub(f, x12);
    let f = b.sub(f, x13);
    b.objective(f, Sense::Minimize, origin("objective", None));
    DiffModel::new(CompiledModel::new(b.finish()).unwrap())
}

fn run(x0: [f64; 3], algorithm: Algorithm) -> SolveReport {
    let d = model(x0);
    let opts = SolveOptions {
        algorithm,
        ..Default::default()
    };
    solve(&d, &[], &opts).unwrap()
}

fn close(x: &[f64], e: [f64; 3]) -> bool {
    x.iter().zip(e).all(|(a, b)| (a - b).abs() < 1e-4)
}

#[test]
fn restoration_reaches_a_local_minimum_where_the_interim_method_stalls() {
    // Start (3, 3, 0): the interim method stops with `line_search_failed` (Phase 3 corpus).
    // Another local solver can end at the local minimum (7, 0, 0) with 951; the adaptive barrier
    // update (review N-14) reaches the global one, (0, 0, 8) with 936. Either is a local minimum.
    let r = run([3.0, 3.0, 0.0], Algorithm::Filter);
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    let at_951 = close(&r.x, [7.0, 0.0, 0.0]) && (r.objective - 951.0).abs() < 1e-4;
    let at_936 = close(&r.x, [0.0, 0.0, 8.0]) && (r.objective - 936.0).abs() < 1e-4;
    assert!(at_951 || at_936, "{:?} {}", r.x, r.objective);
    assert!(r.primal_infeasibility < 1e-6);
    let interim = run([3.0, 3.0, 0.0], Algorithm::Interim);
    assert_eq!(interim.status, SolveStatus::LineSearchFailed);
}

#[test]
fn restoration_from_a_start_that_hit_the_iteration_limit() {
    // Start (3, 9, 6): the interim method used all 250 iterations.
    let r = run([3.0, 9.0, 6.0], Algorithm::Filter);
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(close(&r.x, [0.0, 0.0, 8.0]), "{:?}", r.x);
    assert!((r.objective - 936.0).abs() < 1e-4, "{}", r.objective);
}

#[test]
fn locally_infeasible_vertex_is_reported_as_such() {
    // Start (0, 3, 0) leads into the infeasibility minimizer (0, 4, 0).
    let r = run([0.0, 3.0, 0.0], Algorithm::Filter);
    assert_eq!(r.status, SolveStatus::LocallyInfeasible, "{}", r.message);
    assert!(!r.status.is_success());
    assert!(close(&r.x, [0.0, 4.0, 0.0]), "{:?}", r.x);
    assert!((r.primal_infeasibility - 9.0).abs() < 1e-4);
}

#[test]
fn soft_restoration_keeps_the_start_at_the_origin_out_of_the_infeasible_vertex() {
    // Start (0, 0, 0), from GEKKO's notebook. The inequality's gradient vanishes there, so the
    // first steps are cut to ~1e-5 by the fraction-to-boundary rule. Without the soft
    // restoration step (deviation 5) the restoration phase started at once, moved mostly along
    // x2 (the largest coefficient of the equality) and the method ended `locally_infeasible`
    // at (0, 4, 0). IPOPT 3.14 (independent oracle, run outside the project) reaches (0, 0, 8)
    // in 20 iterations; so must we.
    let r = run([0.0, 0.0, 0.0], Algorithm::Filter);
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(close(&r.x, [0.0, 0.0, 8.0]), "{:?}", r.x);
    assert!((r.objective - 936.0).abs() < 1e-4, "{}", r.objective);
}

#[test]
fn restoration_cut_short_by_the_iteration_limit_reports_max_iterations() {
    // Start (0, 3, 0): the first restoration phase begins at some iteration i0 of the log.
    // Allowing exactly one iteration more, the outer limit check still passes at i0, the line
    // search fails, and the restoration phase itself runs into the cap: its exit is passed up
    // as `MaxIterations`, not turned into a restoration failure.
    let x0 = [0.0, 3.0, 0.0];
    let full = run(x0, Algorithm::Filter);
    let i0 = full
        .log
        .iter()
        .find(|r| r.restoration)
        .expect("this start enters restoration")
        .iter;
    let d = model(x0);
    let opts = SolveOptions {
        max_iter: i0 + 1,
        ..SolveOptions::default()
    };
    let r = solve(&d, &[], &opts).unwrap();
    assert_eq!(r.status, SolveStatus::MaxIterations, "{}", r.message);
    assert!(r.iterations <= i0 + 2, "{} vs {i0}", r.iterations);
}
