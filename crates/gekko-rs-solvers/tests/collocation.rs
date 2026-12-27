//! Collocation transcription (gekko_rs_core::transcribe) solved by the filter IPM, checked against
//! analytic solutions (spec §9.4): exponential decay, harmonic oscillator, an index-1 algebraic
//! constraint, a piecewise-constant input on a nonuniform grid, and GEKKO's own
//! `hw_collocation.py` problem.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::{Model, Values};
use gekko_rs_core::transcribe::{collocation_matrix, trajectories, transcribe, Transcription};
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::{solve, LinearSolver, SolveOptions, SolveStatus};

fn solve_dynamic(m: &Model, time: &[f64], nodes: usize) -> (Transcription, Vec<Vec<f64>>) {
    solve_dynamic_with(m, time, nodes, LinearSolver::Sparse)
}

fn solve_dynamic_with(
    m: &Model,
    time: &[f64],
    nodes: usize,
    linear_solver: LinearSolver,
) -> (Transcription, Vec<Vec<f64>>) {
    solve_dynamic_tol(m, time, nodes, linear_solver, 1e-10)
}

fn solve_dynamic_tol(
    m: &Model,
    time: &[f64],
    nodes: usize,
    linear_solver: LinearSolver,
    tol: f64,
) -> (Transcription, Vec<Vec<f64>>) {
    let t = transcribe(m, time, nodes).unwrap();
    let d = DiffModel::new(CompiledModel::new(t.model.clone()).unwrap());
    let p = t.model.parameter_point().unwrap();
    let opts = SolveOptions {
        tol,
        linear_solver,
        ..Default::default()
    };
    let r = solve(&d, &p, &opts).unwrap();
    if std::env::var("GKITER").is_ok() {
        eprintln!(
            "{linear_solver:?}: {} iterations, {}",
            r.iterations, r.message
        );
    }
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(r.primal_infeasibility < 10.0 * tol);
    let traj = trajectories(&t, &r.x);
    (t, traj)
}

fn grid(t0: f64, t1: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| t0 + (t1 - t0) * i as f64 / (n - 1) as f64)
        .collect()
}

/// x' = −a x, x(0) = 2.
fn decay(a: f64) -> Model {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 2.0, None, None);
    let dx = b.deriv(x);
    let k = b.num(-a);
    let xv = b.var(x);
    let rhs = b.mul(k, xv);
    b.equal(dx, rhs, origin("equation 1", None));
    b.finish()
}

#[test]
fn exponential_decay_converges_with_nodes() {
    let time = grid(0.0, 2.0, 11);
    let mut errs = vec![];
    for nodes in 2..=6 {
        let (_, tr) = solve_dynamic(&decay(0.5), &time, nodes);
        let err = time
            .iter()
            .zip(&tr[0])
            .map(|(t, x)| (x - 2.0 * (-0.5 * t).exp()).abs())
            .fold(0.0, f64::max);
        errs.push(err);
    }
    // Global order is NODES − 1 (measure_order: 0.99, 1.97, 2.98, 3.98, 5.00). At h = 0.2 the
    // errors are 3.5e-2, 2.8e-4, 1.9e-6, 1.0e-8, 4.6e-11.
    assert!(errs[0] < 5e-2 && errs[0] > 1e-2, "{errs:?}");
    assert!(errs[1] < 1e-3, "{errs:?}");
    assert!(errs[2] < 1e-5, "{errs:?}");
    // At NODES = 6 the discretization error (4.6e-11) is below what the solver tolerance 1e-10
    // on the scaled KKT error guarantees for the discrete solution itself (sparse: 2.5e-10).
    assert!(errs[4] < 1e-9, "{errs:?}");
    for w in errs.windows(2) {
        assert!(w[1] < w[0], "{errs:?}");
    }
}

#[test]
fn implicit_euler_is_exact_discrete_recursion() {
    let time = [0.0, 0.3, 1.0, 1.1, 2.0]; // nonuniform
    let (_, tr) = solve_dynamic(&decay(0.7), &time, 2);
    let mut x = 2.0;
    for k in 1..time.len() {
        x /= 1.0 + 0.7 * (time[k] - time[k - 1]);
        assert!((tr[0][k] - x).abs() < 1e-9, "k={k}");
    }
}

#[test]
fn harmonic_oscillator() {
    for ls in [LinearSolver::Sparse, LinearSolver::Dense] {
        harmonic_oscillator_with(ls);
    }
}

fn oscillator() -> Model {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 1.0, None, None);
    let v = b.variable("v", 0.0, None, None);
    let (dx, dv) = (b.deriv(x), b.deriv(v));
    let (xe, ve) = (b.var(x), b.var(v));
    b.equal(dx, ve, origin("equation 1", None));
    let nx = b.neg(xe);
    b.equal(dv, nx, origin("equation 2", None));
    b.finish()
}

#[test]
#[ignore = "measurement, run in release with --ignored --nocapture"]
fn measure_dense_vs_sparse() {
    let m = oscillator();
    for intervals in [50usize, 100, 200, 400, 1000, 4000] {
        let time = grid(0.0, 10.0, intervals + 1);
        for ls in [LinearSolver::Dense, LinearSolver::Sparse] {
            let t = transcribe(&m, &time, 3).unwrap();
            let dim = t.model.variables.len() + t.model.constraints.len();
            if ls == LinearSolver::Dense && dim > 2000 {
                continue;
            }
            let t0 = std::time::Instant::now();
            let (_, tr) = solve_dynamic_with(&m, &time, 3, ls);
            let err = (tr[0][intervals] - 10f64.cos()).abs();
            println!(
                "intervals {intervals:5} n+m {dim:6} {ls:?}: {:.3} s, x(10) error {err:.1e}",
                t0.elapsed().as_secs_f64()
            );
        }
    }
}

fn harmonic_oscillator_with(ls: LinearSolver) {
    // x' = v, v' = −x, x(0) = 1, v(0) = 0  →  x = cos t, v = −sin t; energy x² + v² = 1.
    let m = oscillator();
    let time = grid(0.0, 2.0 * std::f64::consts::PI, 41);
    let (_, tr) = solve_dynamic_with(&m, &time, 6, ls); // global order 5 (measure_order)
    for (k, t) in time.iter().enumerate() {
        let (ex, ev) = ((tr[0][k] - t.cos()).abs(), (tr[1][k] + t.sin()).abs());
        let ee = (tr[0][k].powi(2) + tr[1][k].powi(2) - 1.0).abs();
        assert!(
            ex < 1e-6 && ev < 1e-6 && ee < 1e-6,
            "t={t}: {ex:e} {ev:e} {ee:e}"
        );
    }
}

#[test]
fn index1_algebraic_and_parameter_input() {
    // x' = u(t), y = x². Zero-order hold (A-15): inside interval k, u = u_{k−1}; at t_k, u = u_k.
    // So x_k = x_{k−1} + h_k Σ_l w_l u(τ_l) with w the last row of NC (the quadrature weights).
    let time = [0.0, 0.5, 0.75, 2.0];
    let u = [9.0, 1.0, -2.0, 4.0]; // u_0 is never used
    let mut b = ModelBuilder::new();
    let p = b.parameter("u", 0.0, None, None);
    let x = b.variable("x", 1.0, None, None);
    let y = b.variable("y", 0.0, None, None);
    let dx = b.deriv(x);
    let pe = b.param(p);
    b.equal(dx, pe, origin("equation 1", None));
    let (xe, ye) = (b.var(x), b.var(y));
    let two = b.num(2.0);
    let x2 = b.pow(xe, two);
    b.equal(ye, x2, origin("equation 2", None));
    let mut m = b.finish();
    m.parameters[p].values = Values::Trajectory(u.to_vec());
    for nodes in [2, 3, 5] {
        let (_, tr) = solve_dynamic(&m, &time, nodes);
        let w = collocation_matrix(nodes).unwrap().pop().unwrap();
        let mut xk = 1.0;
        for k in 1..time.len() {
            let held: f64 = w[..w.len() - 1].iter().sum::<f64>() * u[k - 1];
            xk += (held + w[w.len() - 1] * u[k]) * (time[k] - time[k - 1]);
            assert!((tr[0][k] - xk).abs() < 1e-9, "nodes={nodes} k={k}");
            assert!((tr[1][k] - xk * xk).abs() < 1e-8, "nodes={nodes} k={k}");
        }
        // t_0 keeps the given values (equations are not imposed there).
        assert_eq!((tr[0][0], tr[1][0]), (1.0, 0.0));
    }
}

#[test]
fn gekko_hw_collocation_problem() {
    // GEKKO examples/hw_collocation.py: 5 x' = −x² + u, x(0) = 0, u = 4, one interval [0, 1].
    // Exact: x = 2 tanh(2t/5). NODES = 2 is one implicit Euler step: x² + 5x − 4 = 0.
    let mut b = ModelBuilder::new();
    let u = b.parameter("u", 4.0, None, None);
    let x = b.variable("x", 0.0, None, None);
    let dx = b.deriv(x);
    let five = b.num(5.0);
    let lhs = b.mul(five, dx);
    let (xe, ue) = (b.var(x), b.param(u));
    let two = b.num(2.0);
    let x2 = b.pow(xe, two);
    let rhs = b.sub(ue, x2);
    b.equal(lhs, rhs, origin("equation 1", None));
    let m = b.finish();
    let exact = 2.0 * (0.4f64).tanh();
    let mut prev = f64::INFINITY;
    for nodes in 2..=6 {
        let (_, tr) = solve_dynamic(&m, &[0.0, 1.0], nodes);
        let x1 = tr[0][1];
        if nodes == 2 {
            assert!((x1 - (-5.0 + 41f64.sqrt()) / 2.0).abs() < 1e-10);
        }
        let err = (x1 - exact).abs();
        assert!(err < prev, "nodes={nodes} err={err}");
        prev = err;
    }
    // One interval of length 1: NODES = 6 is order 5, measured 2.0e-6.
    assert!(prev < 5e-6, "{prev}");
}

#[test]
#[ignore = "measurement, run with --ignored --nocapture"]
fn measure_order() {
    for nodes in 2..=6 {
        let e: Vec<f64> = [11usize, 21, 41]
            .iter()
            .map(|&n| {
                let time = grid(0.0, 2.0, n);
                let (_, tr) = solve_dynamic(&decay(0.5), &time, nodes);
                (tr[0][n - 1] - 2.0 * (-1.0f64).exp()).abs()
            })
            .collect();
        println!(
            "nodes={nodes} err {e:?} order {:.2} {:.2}",
            (e[0] / e[1]).log2(),
            (e[1] / e[2]).log2()
        );
    }
}

#[test]
fn stiff_cstr_simulation() {
    // GEKKO examples/test_cstr_sim.py (IMODE 4, NODES 3, t ∈ [0, 2] in 20 steps), with the
    // parameters inlined:
    //   v3 = 7.2e10 exp(−8750 / T), rA = v4 = v3 Ca
    //   100 Ca' = 100 (1 − Ca) − 100 rA
    //   1000·0.239·100 T' = 100·1000·0.239 (350 − T) + 100·5e4 rA + 5e4 (300 − T)
    // Before the roundoff-stall rule (filter-line-search.md deviation 4) the method stopped with
    // line_search_failed at complementarity 1.5e-4. Tolerance 1e-6 as in
    // GEKKO (RTOL/OTOL): the energy balance has coefficients of 2.4e4, so the residuals cannot go
    // below about 2e-9.
    use gekko_rs_core::expr::Func;
    let mut b = ModelBuilder::new();
    let ca = b.variable("ca", 0.7, Some(0.0), Some(1.0));
    let t = b.variable("t", 305.0, Some(250.0), Some(500.0));
    // As GEKKO writes it: rate constant and rate are Vars starting at 0.
    let v3 = b.variable("v3", 0.0, None, None);
    let v4 = b.variable("v4", 0.0, None, None);
    let (cae, te) = (b.var(ca), b.var(t));
    let (dca, dt) = (b.deriv(ca), b.deriv(t));
    let num = |b: &mut ModelBuilder, v: f64| b.num(v);
    let ea = num(&mut b, -8750.0);
    let q = b.div(ea, te);
    let e = b.call(Func::Exp, q);
    let k0 = num(&mut b, 7.2e10);
    let k = b.mul(k0, e);
    let v3e = b.var(v3);
    b.equal(v3e, k, origin("equation 1", None));
    let v3e = b.var(v3);
    let prod = b.mul(v3e, cae);
    let v4e = b.var(v4);
    b.equal(v4e, prod, origin("equation 2", None));
    let ra = b.var(v4);
    let c100 = num(&mut b, 100.0);
    let lhs1 = b.mul(c100, dca);
    let one = num(&mut b, 1.0);
    let feed = b.sub(one, cae);
    let c100b = num(&mut b, 100.0);
    let inflow = b.mul(c100b, feed);
    let c100c = num(&mut b, 100.0);
    let react = b.mul(c100c, ra);
    let rhs1 = b.sub(inflow, react);
    b.equal(lhs1, rhs1, origin("equation 3", None));
    let cap = num(&mut b, 1000.0 * 0.239 * 100.0);
    let lhs2 = b.mul(cap, dt);
    let tf = num(&mut b, 350.0);
    let d1 = b.sub(tf, te);
    let flow = num(&mut b, 100.0 * 1000.0 * 0.239);
    let h1 = b.mul(flow, d1);
    let dh = num(&mut b, 100.0 * 5e4);
    let h2 = b.mul(dh, ra);
    let tc = num(&mut b, 300.0);
    let d2 = b.sub(tc, te);
    let ua = num(&mut b, 5e4);
    let h3 = b.mul(ua, d2);
    let s = b.add(h1, h2);
    let rhs2 = b.add(s, h3);
    b.equal(lhs2, rhs2, origin("equation 4", None));
    let m = b.finish();
    let reference = [
        (0.7265253413, 308.34595146),
        (0.74981179244, 310.93947678),
        (0.77015516954, 312.98233642),
        (0.78785166653, 314.61744576),
        (0.80318673947, 315.94656181),
    ];
    for ls in [LinearSolver::Dense, LinearSolver::Sparse] {
        let (_, tr) = solve_dynamic_tol(&m, &grid(0.0, 2.0, 21), 3, ls, 1e-6);
        for (k, (rc, rt)) in reference.iter().enumerate() {
            let (c, tt) = (tr[0][k + 1], tr[1][k + 1]);
            assert!(
                (c - rc).abs() < 1e-7 && (tt - rt).abs() < 1e-6,
                "{ls:?} k={}: {c} {tt}",
                k + 1
            );
        }
    }
}
