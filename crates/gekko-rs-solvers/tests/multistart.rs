//! Opt-in multi-start of continuous models (`multistart::solve_multistart`, contracts A-51).
//! The expected optimum of the nonconvex example comes from a grid search over its feasible
//! set (not from the solver): min 936 at (0, 0, 8); 951 at (7, 0, 0) is another local minimum.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::{Model, Sense};
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::multistart::{solve_multistart, start_points};
use gekko_rs_solvers::{solve_from, SolveOptions, SolveStatus};

fn compile(m: Model) -> (DiffModel, Vec<f64>, Vec<f64>) {
    let p = m.parameter_point().unwrap();
    let x0 = m.initial_point().unwrap();
    (DiffModel::new(CompiledModel::new(m).unwrap()), x0, p)
}

/// GEKKO's Global_Optimization example (Hock–Schittkowski 71 style): minimise
/// 1000 − x₁² − 2x₂² − x₃² − x₁x₂ − x₁x₃ subject to 8x₁ + 14x₂ + 7x₃ = 56,
/// x₁² + x₂² + x₃² ≥ 25, x ≥ 0, from the start `x0`.
fn global_optimization(x0: [f64; 3]) -> Model {
    let mut b = ModelBuilder::new();
    let v: Vec<_> = (0..3)
        .map(|i| b.variable(format!("x{}", i + 1), x0[i], Some(0.0), None))
        .collect();
    let x: Vec<_> = v.iter().map(|&id| b.var(id)).collect();
    let two = b.num(2.0);
    let sq: Vec<_> = x.iter().map(|&e| b.pow(e, two)).collect();
    let c1000 = b.num(1000.0);
    let t2 = b.mul(two, sq[1]);
    let x12 = b.mul(x[0], x[1]);
    let x13 = b.mul(x[0], x[2]);
    let mut f = b.sub(c1000, sq[0]);
    for t in [t2, sq[2], x12, x13] {
        f = b.sub(f, t);
    }
    b.objective(f, Sense::Minimize, origin("objective", None));
    let (c8, c14, c7) = (b.num(8.0), b.num(14.0), b.num(7.0));
    let a1 = b.mul(c8, x[0]);
    let a2 = b.mul(c14, x[1]);
    let a3 = b.mul(c7, x[2]);
    let s = b.add(a1, a2);
    let lin = b.add(s, a3);
    let c56 = b.num(56.0);
    b.equal(lin, c56, origin("eq1", None));
    let s = b.add(sq[0], sq[1]);
    let ball = b.add(s, sq[2]);
    let c25 = b.num(25.0);
    b.greater_equal(ball, c25, origin("eq2", None));
    b.finish()
}

#[test]
fn one_start_is_the_plain_solve() {
    let (d, x0, p) = compile(global_optimization([6.0, 0.0, 3.0]));
    let opts = SolveOptions::default();
    let plain = solve_from(&d, &x0, &p, &opts).unwrap();
    let (r, st) = solve_multistart(&d, &x0, &p, &opts, 1).unwrap();
    assert_eq!(r.x, plain.x);
    assert_eq!(r.iterations, plain.iterations);
    assert_eq!(st.starts, 1);
    assert_eq!(st.chosen, 0);
}

#[test]
fn starts_escape_the_local_optimum() {
    // Global_Optimization.ipynb#5a30cf8d7fdf: from (6, 0, 3) one start ends at the local
    // minimum 951, while the global optimum is 936.
    let (d, x0, p) = compile(global_optimization([6.0, 0.0, 3.0]));
    let opts = SolveOptions::default();
    let (r1, _) = solve_multistart(&d, &x0, &p, &opts, 1).unwrap();
    assert!((r1.objective - 951.0).abs() < 1e-5, "{}", r1.objective);
    let (r, st) = solve_multistart(&d, &x0, &p, &opts, 4).unwrap();
    assert!(r.status.is_success(), "{}", r.message);
    assert!(
        (r.objective - 936.0).abs() < 1e-5,
        "{} at {:?}",
        r.objective,
        r.x
    );
    assert!(r.x[0].abs() < 1e-4 && r.x[1].abs() < 1e-4 && (r.x[2] - 8.0).abs() < 1e-4);
    assert!(st.chosen > 0 && st.starts == 4);
    assert!(r.message.contains("nlp_starts: start"), "{}", r.message);
}

#[test]
fn starts_are_never_worse_than_one_start_on_a_grid() {
    // The 64 starts of a 0, 3, 6, 9 grid (the notebook's starts lie on it). Measured
    // 2026-12-16: one start reaches 936 on 35 starts, four starts on 56.
    let opts = SolveOptions::default();
    let grid = [0.0, 3.0, 6.0, 9.0];
    let (mut plain_hits, mut multi_hits) = (0, 0);
    for a in grid {
        for b in grid {
            for c in grid {
                let (d, x0, p) = compile(global_optimization([a, b, c]));
                let plain = solve_from(&d, &x0, &p, &opts).unwrap();
                let (r, st) = solve_multistart(&d, &x0, &p, &opts, 4).unwrap();
                assert_eq!(st.objectives.len(), st.starts);
                let at = |f: f64| (f - 936.0).abs() < 1e-5;
                plain_hits += usize::from(plain.status.is_success() && at(plain.objective));
                multi_hits += usize::from(r.status.is_success() && at(r.objective));
                if plain.status.is_success() {
                    assert!(r.status.is_success());
                    assert!(r.objective <= plain.objective + 1e-6, "({a}, {b}, {c})");
                }
            }
        }
    }
    assert!(multi_hits > plain_hits + 10, "{plain_hits} → {multi_hits}");
}

#[test]
fn the_users_answer_is_kept_when_no_start_is_better() {
    // A convex model: min (x − 1)² + (y + 2)² with x ∈ [−5, 5], y free. Every start reaches
    // the same optimum, so the user's start (index 0) is kept, iterations are summed.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 3.0, Some(-5.0), Some(5.0));
    let y = b.variable("y", 0.5, None, None);
    let (xe, ye) = (b.var(x), b.var(y));
    let (one, two, m2) = (b.num(1.0), b.num(2.0), b.num(-2.0));
    let dx = b.sub(xe, one);
    let dy = b.sub(ye, m2);
    let px = b.pow(dx, two);
    let py = b.pow(dy, two);
    let f = b.add(px, py);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let (d, x0, p) = compile(b.finish());
    let opts = SolveOptions::default();
    let plain = solve_from(&d, &x0, &p, &opts).unwrap();
    let (r, st) = solve_multistart(&d, &x0, &p, &opts, 5).unwrap();
    assert_eq!(r.status, SolveStatus::Converged);
    assert_eq!(st.chosen, 0);
    assert_eq!(st.converged, 5);
    assert_eq!(r.x, plain.x);
    assert!(r.iterations > plain.iterations);
}

#[test]
fn start_points_respect_bounds_and_fixed_values() {
    let x0 = [2.0, -30.0, 1.0, 7.0];
    let lo = [0.0, f64::NEG_INFINITY, 1.0, 5.0];
    let hi = [10.0, f64::INFINITY, 1.0, f64::INFINITY];
    let pts = start_points(&x0, &lo, &hi, 6);
    assert_eq!(pts.len(), 6);
    assert_eq!(pts[0], x0.to_vec());
    // Second point: the middle of each interval (free side: x0 ± 10·max(1, |x0|)).
    assert_eq!(pts[1], vec![5.0, -30.0, 1.0, 5.0 + 0.5 * (77.0 - 5.0)]);
    for p in &pts[2..] {
        assert!((0.0..=10.0).contains(&p[0]));
        assert!((-330.0..=270.0).contains(&p[1]));
        assert_eq!(p[2], 1.0);
        assert!((5.0..=77.0).contains(&p[3]));
    }
    // Deterministic.
    assert_eq!(pts, start_points(&x0, &lo, &hi, 6));
}
