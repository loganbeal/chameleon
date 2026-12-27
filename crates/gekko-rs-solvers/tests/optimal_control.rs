//! Dynamic optimization on the collocation transcription (decision parameters, IMODE 6 core),
//! checked against closed-form optima of the discrete problems.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::{DecisionKind, DecisionSpec, Model, ParameterRole, Sense};
use gekko_rs_core::transcribe::{transcribe, Transcription};
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::{solve, SolveOptions, SolveStatus};

fn spec(kind: DecisionKind) -> DecisionSpec {
    DecisionSpec {
        kind,
        step: 1,
        move_cost: 0.0,
        move_cost_slope: 0.0,
        linear: false,
        move_norm: 1,
        max_up: f64::INFINITY,
        max_down: f64::INFINITY,
        cost: 0.0,
        control_horizon: None,
        target: None,
        target_weight: 0.0,
    }
}

fn grid(t1: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| t1 * i as f64 / (n - 1) as f64).collect()
}

fn run(m: &Model, time: &[f64], nodes: usize) -> (Transcription, Vec<f64>, f64) {
    let t = transcribe(m, time, nodes).unwrap();
    let d = DiffModel::new(CompiledModel::new(t.model.clone()).unwrap());
    let p = t.model.parameter_point().unwrap();
    let opts = SolveOptions {
        tol: 1e-9,
        ..Default::default()
    };
    let r = solve(&d, &p, &opts).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    (t, r.x, r.objective)
}

/// x' = u, x(0) = 0, |u| ≤ 1, minimize Σ_{k≥1} (x_k − 1)².
fn reach_one(s: DecisionSpec) -> Model {
    let mut b = ModelBuilder::new();
    let u = b.parameter("u", 0.0, Some(-1.0), Some(1.0));
    b.set_parameter_role(u, ParameterRole::Decision(s));
    let x = b.variable("x", 0.0, None, None);
    let dx = b.deriv(x);
    let ue = b.param(u);
    b.equal(dx, ue, origin("equation 1", None));
    let xe = b.var(x);
    let one = b.num(1.0);
    let e = b.sub(xe, one);
    let two = b.num(2.0);
    let sq = b.pow(e, two);
    b.objective(sq, Sense::Minimize, origin("objective 1", None));
    b.finish()
}

#[test]
fn bang_then_hold_implicit_euler() {
    // h = 0.25, NODES = 2: x_k = x_{k−1} + h u_k. Optimum: u = 1 until x = 1 (k = 4), then 0;
    // objective 0.75² + 0.5² + 0.25² = 0.875.
    let (t, x, f) = run(&reach_one(spec(DecisionKind::Piecewise)), &grid(2.0, 9), 2);
    let u = t.decisions[0].as_ref().unwrap();
    for k in 1..=8 {
        let want = if k <= 4 { 1.0 } else { 0.0 };
        // u_4 = 1 is at its bound where the objective is only quadratically flat ((x_4 − 1)²
        // with x_4 = 0.75 + h u_4), so the barrier leaves it about √(μ / h²) inside: 1e-4.
        assert!(
            (x[u[k].index()] - want).abs() < 2e-4,
            "u[{k}] = {}",
            x[u[k].index()]
        );
    }
    assert!((f - 0.875).abs() < 1e-7, "{f}");
}

#[test]
fn move_blocking_holds_every_other_step() {
    // step 2: u_1 = u_2, u_3 = u_4, ...; the optimum moves at k = 1, 3, 5, 7 only.
    let mut s = spec(DecisionKind::Piecewise);
    s.step = 2;
    let (t, x, _) = run(&reach_one(s), &grid(2.0, 9), 2);
    let u = t.decisions[0].as_ref().unwrap();
    for k in [2usize, 4, 6, 8] {
        assert_eq!(u[k], u[k - 1]);
        assert_eq!(x[u[k].index()], x[u[k - 1].index()]);
    }
}

#[test]
fn move_limit_and_absolute_move_cost() {
    // DMAX 0.3 from u_0 = 0: u_1 ≤ 0.3, u_2 ≤ 0.6, ... (ramp), checked on the move constraints.
    let mut s = spec(DecisionKind::Piecewise);
    s.max_up = 0.3;
    s.max_down = 0.3;
    let (t, x, _) = run(&reach_one(s), &grid(2.0, 9), 2);
    let u = t.decisions[0].as_ref().unwrap();
    for k in 1..=8 {
        let d = x[u[k].index()] - x[u[k - 1].index()];
        assert!(d.abs() <= 0.3 + 1e-7, "k={k} move {d}");
    }
    assert!((x[u[1].index()] - 0.3).abs() < 1e-6);
    // A large absolute move cost keeps u at 0: a first move δ lowers Σ (x_k − 1)² by at most
    // 2·Σ_k (k h) δ = 18 δ < 100 δ, so no move pays.
    let mut s = spec(DecisionKind::Piecewise);
    s.move_cost = 100.0;
    let (t, x, f) = run(&reach_one(s), &grid(2.0, 9), 2);
    let u = t.decisions[0].as_ref().unwrap();
    for k in 1..=8 {
        assert!(x[u[k].index()].abs() < 1e-6, "u[{k}] = {}", x[u[k].index()]);
    }
    assert!((f - 8.0).abs() < 1e-5, "{f}");
}

#[test]
fn constant_decision_fits_decay_rate() {
    // x' = −a x, x(0) = 1, a a single decision; minimize Σ (x_k − 0.5^k)² on h = 1, NODES = 2:
    // implicit Euler gives x_k = (1 + a)^−k, exact fit at a = 1.
    let mut b = ModelBuilder::new();
    let a = b.parameter("a", 0.2, Some(0.0), Some(5.0));
    b.set_parameter_role(a, ParameterRole::Decision(spec(DecisionKind::Constant)));
    let x = b.variable("x", 1.0, None, None);
    let dx = b.deriv(x);
    let (ae, xe) = (b.param(a), b.var(x));
    let neg = b.neg(ae);
    let rhs = b.mul(neg, xe);
    b.equal(dx, rhs, origin("equation 1", None));
    let target = b.parameter("target", 0.0, None, None);
    let te = b.param(target);
    let xe = b.var(x);
    let e = b.sub(xe, te);
    let two = b.num(2.0);
    let sq = b.pow(e, two);
    b.objective(sq, Sense::Minimize, origin("objective 1", None));
    let mut m = b.finish();
    m.parameters[target].values =
        gekko_rs_core::model::Values::Trajectory((0..5).map(|k| 0.5f64.powi(k)).collect());
    let (t, x, f) = run(&m, &grid(4.0, 5), 2);
    let ids = t.decisions[0].as_ref().unwrap();
    assert!(ids.iter().all(|&i| i == ids[0]));
    assert!(
        (x[ids[0].index()] - 1.0).abs() < 1e-6,
        "a = {}",
        x[ids[0].index()]
    );
    assert!(f.abs() < 1e-10);
}
