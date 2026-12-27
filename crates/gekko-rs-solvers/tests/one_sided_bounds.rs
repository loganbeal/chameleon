//! Variables with one finite bound that the objective and constraints leave flat (review N-01,
//! 2026-12-15). Without IPOPT's linear damping term `κ_d μ (x − x_L)` the barrier pushes such a
//! variable toward infinity, doubling it about every iteration, until the iterates "diverge".

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::{solve, SolveOptions, SolveStatus};

/// Rosenbrock `100 (b − a²)² + (1 − a)²` from (−1.2, 1) plus `w ≥ 0` (or `w ≤ 0`) that appears
/// nowhere. Minimizer a = b = 1, objective 0; w is arbitrary.
fn rosenbrock_with_unused(lower_only: bool) -> DiffModel {
    let mut b = ModelBuilder::new();
    let ai = b.variable("a", -1.2, None, None);
    let bi = b.variable("b", 1.0, None, None);
    if lower_only {
        b.variable("w", 1.0, Some(0.0), None);
    } else {
        b.variable("w", -1.0, None, Some(0.0));
    }
    let (a, bv) = (b.var(ai), b.var(bi));
    let a2 = b.mul(a, a);
    let d = b.sub(bv, a2);
    let d2 = b.mul(d, d);
    let h = b.num(100.0);
    let t1 = b.mul(h, d2);
    let one = b.num(1.0);
    let e = b.sub(one, a);
    let t2 = b.mul(e, e);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    DiffModel::new(CompiledModel::new(b.finish()).unwrap())
}

#[test]
fn unused_one_sided_variable_does_not_diverge() {
    // Before the fix: status Diverged with w ≈ 5e20 (lower bound) after ~20 iterations.
    for lower_only in [true, false] {
        let d = rosenbrock_with_unused(lower_only);
        let r = solve(&d, &[], &SolveOptions::default()).unwrap();
        assert!(
            r.status.is_success(),
            "{lower_only}: {:?} {}",
            r.status,
            r.message
        );
        assert_ne!(r.status, SolveStatus::Diverged);
        assert!(
            (r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6,
            "{:?}",
            r.x
        );
        // The damping keeps w bounded (without it w grows to ~8.8e4 on the same model).
        assert!(r.x[2].abs() < 1e7, "w = {}", r.x[2]);
        assert!(if lower_only {
            r.x[2] > 0.0
        } else {
            r.x[2] < 0.0
        });
    }
}
