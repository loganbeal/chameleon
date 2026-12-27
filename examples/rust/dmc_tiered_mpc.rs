//! Standalone Rust demonstration & benchmark of DMC industrial MPC features:
//!
//! 1. Tiered constraint priorities ("give-up order") on a 3-CV × 2-MV distillation column across
//!    nominal, quality-vs-economics, safety-vs-quality, and saturated-emergency regimes.
//! 2. Large-scale 12-CV × 6-MV × 60-step MIMO DMC scaling benchmark comparing full horizon vs
//!    control horizon + non-uniform move blocking + coincidence points, and cold vs warm starts.
//! 3. Standard numerical domain protection (`log`, `sqrt`, `asin`, `pow`, `exp` overflow) vs
//!    optional smooth `sqrt` squaring (`SqrtReformulation::SmoothAux`).
//!
//! Run with:
//! ```text
//! cargo run --release -p gekko-rs-solvers --example dmc_tiered_mpc
//! ```

use std::time::Instant;

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::dmc::{fopdt_step_response, DmcCv, DmcMv, DmcSpec};
use gekko_rs_core::domain_guard::{DomainGuardOptions, SqrtReformulation};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, Func};
use gekko_rs_solvers::{solve, solve_from, solve_tiered, SolveOptions, TierOptions, TierStrategy};

fn build_large_mimo(
    ny: usize,
    nu: usize,
    p: usize,
    m: usize,
    move_blocks: Vec<usize>,
    coincidence_points: Vec<usize>,
) -> DmcSpec {
    let mut sr = vec![vec![Vec::new(); nu]; ny];
    for (i, row) in sr.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let gain = if i % nu == j {
                1.6 + 0.05 * i as f64
            } else if (i + j) % 2 == 0 {
                0.25
            } else {
                -0.2
            };
            let tau = 3.0 + ((i + j) % 5) as f64;
            let dt_lag = if (i + j) % 3 == 0 { 1.0 } else { 0.0 };
            *cell = fopdt_step_response(gain, tau, dt_lag, 1.0, p);
        }
    }
    let mvs = (0..nu)
        .map(|j| {
            let mut mv = DmcMv::new(format!("u{j}"), 5.0);
            mv.lower = 0.0;
            mv.upper = 10.0;
            mv.dmax_up = 1.0;
            mv.dmax_down = 1.0;
            mv.dcost = 0.5;
            mv.target = Some(5.0);
            mv.target_weight = 0.05;
            mv
        })
        .collect();
    let cvs = (0..ny)
        .map(|i| {
            let dist = if i < 3 {
                3.0
            } else if i < 8 {
                2.5
            } else {
                14.0
            };
            let mut cv = DmcCv::new(format!("y{i}"), 50.0 + dist, p);
            cv.lower = 48.0;
            cv.upper = 52.0;
            cv.tier = if i < 3 {
                1
            } else if i < 8 {
                2
            } else {
                3
            };
            cv.start_step = 6;
            cv
        })
        .collect();
    DmcSpec {
        prediction_horizon: p,
        control_horizon: m,
        move_blocks,
        coincidence_points,
        mvs,
        cvs,
        step_response: sr,
    }
}

fn main() {
    println!("=== 1. Large-Scale 12-CV x 6-MV x 60-Step MIMO DMC Benchmark ===");
    let full_spec = build_large_mimo(12, 6, 60, 60, vec![], vec![]);
    let full_dmc = full_spec.build().unwrap();
    let t0 = Instant::now();
    let r_full = solve_tiered(
        &full_dmc.model,
        &[],
        &SolveOptions::default(),
        &TierOptions::default(),
    )
    .unwrap();
    let dt_full = t0.elapsed().as_secs_f64();
    println!(
        "Full horizon (P=60, M=60, {} vars, {} rows): {:?}, stages={}, iters={}, time={:.4}s",
        full_dmc.model.variables.len(),
        full_dmc.model.constraints.len(),
        r_full.report.status,
        r_full.total_stages,
        r_full.total_iterations,
        dt_full,
    );

    let blocked_spec = build_large_mimo(
        12,
        6,
        60,
        12,
        vec![1, 1, 2, 4, 8, 16, 28],
        vec![6, 8, 10, 14, 20, 30, 45, 60],
    );
    let blocked_dmc = blocked_spec.build().unwrap();
    let t1 = Instant::now();
    let r_blocked = solve_tiered(
        &blocked_dmc.model,
        &[],
        &SolveOptions::default(),
        &TierOptions::default(),
    )
    .unwrap();
    let dt_blocked = t1.elapsed().as_secs_f64();
    println!(
        "DMC blocked + coincidence (7 blocks, 8 pts, {} vars, {} rows): {:?}, stages={}, iters={}, time={:.4}s (speedup {:.1}x)",
        blocked_dmc.model.variables.len(),
        blocked_dmc.model.constraints.len(),
        r_blocked.report.status,
        r_blocked.total_stages,
        r_blocked.total_iterations,
        dt_blocked,
        dt_full / dt_blocked.max(1e-9),
    );
    for t in &r_blocked.tiers {
        println!(
            "  Tier {}: satisfied={:<5} max_viol={:.4e} l1_viol={:.4e} worst={:?}",
            t.tier, t.satisfied, t.max_violation, t.l1_violation, t.worst_constraint
        );
    }

    let pen_opts = TierOptions {
        strategy: TierStrategy::ExactPenalty,
        ..TierOptions::default()
    };
    let t2 = Instant::now();
    let r_pen = solve_tiered(&blocked_dmc.model, &[], &SolveOptions::default(), &pen_opts).unwrap();
    let dt_pen = t2.elapsed().as_secs_f64();
    println!(
        "DMC blocked + ExactPenalty (1 stage): {:?}, iters={}, time={:.4}s",
        r_pen.report.status, r_pen.total_iterations, dt_pen
    );

    println!("\n=== 2. Cold-Start vs Warm-Start Receding-Horizon Cycle ===");
    let diff = DiffModel::new(CompiledModel::new(blocked_dmc.model.clone()).unwrap());
    println!(
        "QP auto-detection: linear_constraints={}, quadratic_objective={}, is_qp={}",
        diff.has_linear_constraints(),
        diff.has_quadratic_objective(),
        diff.is_qp()
    );
    let mut feasible_spec = build_large_mimo(
        12,
        6,
        60,
        12,
        vec![1, 1, 2, 4, 8, 16, 28],
        vec![6, 8, 10, 14, 20, 30, 45, 60],
    );
    for cv in &mut feasible_spec.cvs {
        cv.free_response = vec![51.0; 60];
    }
    let m1 = feasible_spec.build().unwrap();
    let d1 = DiffModel::new(CompiledModel::new(m1.model).unwrap());
    let s1 = solve(&d1, &[], &SolveOptions::default()).unwrap();

    for cv in &mut feasible_spec.cvs {
        cv.free_response = vec![51.1; 60];
    }
    let m2 = feasible_spec.build().unwrap();
    let d2 = DiffModel::new(CompiledModel::new(m2.model).unwrap());
    let s2_cold = solve_from(&d2, &s1.x, &[], &SolveOptions::default()).unwrap();
    let s2_warm = solve_from(
        &d2,
        &s1.x,
        &[],
        &SolveOptions {
            warm_start_mu: Some(1e-4),
            ..SolveOptions::default()
        },
    )
    .unwrap();
    println!(
        "Shifted cycle cold: {} iters ({:.4}s) vs warm (mu0=1e-4): {} iters ({:.4}s)",
        s2_cold.iterations, s2_cold.solve_time, s2_warm.iterations, s2_warm.solve_time
    );

    println!("\n=== 3. Domain Protection vs Smooth Sqrt Reformulation ===");
    let mut b = ModelBuilder::new();
    let y = b.variable("y", 0.0, None, None);
    let ye = b.var(y);
    let half = b.num(0.5);
    let dy = b.sub(ye, half);
    let q = b.mul(dy, dy);
    let yy = b.mul(ye, ye);
    let s = b.call(Func::Sqrt, yy);
    let f = b.add(q, s);
    b.objective(f, Sense::Minimize, origin("obj", None));
    let d_sqrt = DiffModel::new(CompiledModel::new(b.finish()).unwrap());

    let r_unprot = solve(
        &d_sqrt,
        &[],
        &SolveOptions {
            domain_guard: false,
            ..SolveOptions::default()
        },
    );
    println!("Unprotected at y=0: {:?}", r_unprot.err().map(|e| e.kind()));
    let r_bg = solve(&d_sqrt, &[], &SolveOptions::default()).unwrap();
    println!(
        "Standard BoundGuard: {:?}, y={:.3e}, obj={:.8}, iters={}, guards={}",
        r_bg.status, r_bg.x[0], r_bg.objective, r_bg.iterations, r_bg.domain_guards
    );
    let r_sm = solve(
        &d_sqrt,
        &[],
        &SolveOptions {
            domain_guard_options: DomainGuardOptions {
                sqrt_reformulation: SqrtReformulation::SmoothAux,
                ..DomainGuardOptions::default()
            },
            ..SolveOptions::default()
        },
    )
    .unwrap();
    println!(
        "SmoothAux (s^2=y^2): {:?}, y={:.3e}, obj={:.8}, iters={}, guards={}",
        r_sm.status, r_sm.x[0], r_sm.objective, r_sm.iterations, r_sm.domain_guards
    );
}
