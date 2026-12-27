//! Integration tests for DMC-inspired equation give-up order and iterative equation release:
//!
//! 1. Explicit 4-tier nonlinear equation give-up (`IterativeRelease` vs `Lexicographic`), mixing
//!    nonlinear equalities and inequalities.
//! 2. Un-tiered dynamic collocated nonlinear CSTR MPC upset recovery: plain solve fails with
//!    `LocallyInfeasible`, while `auto_release` surgically relaxes only conflicting user
//!    equations and keeps all `Dynamics`, `Collocation`, `MoveLimit` (`DMAX`), and `DomainGuard`
//!    equations strictly hard.
//! 3. Multi-cycle closed-loop receding-horizon nonlinear MPC upset-and-recovery simulation proving
//!    MPC never breaks on infeasible upsets and returns to 0 released equations once recovered.
//! 4. Conflicting user algebraic equalities combined with `log`/`sqrt` numerical domain guards:
//!    verifies policy gating (`Inequalities` vs `UserEquations`) and `DomainGuard` immutability.
//! 5. Standard `solve()` auto-dispatch on infeasibility when `auto_release` is enabled.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::origin;
use gekko_rs_core::model::{
    ConstraintRole, ControlSpec, DecisionKind, DecisionSpec, ParameterRole, Sense, Values,
};
use gekko_rs_core::transcribe::transcribe;
use gekko_rs_core::{CompiledModel, EquationId, Func, Model, ModelBuilder};
use gekko_rs_solvers::{
    solve, solve_tiered, EquationGiveUpPolicy, SolveOptions, SolveStatus, TierOptions, TierStrategy,
};

// ---------------------------------------------------------------------------
// 1. Explicit 4-tier nonlinear equation give-up order (equalities + inequalities)
// ---------------------------------------------------------------------------

fn build_four_tier_nonlinear_model(
    temp_limit: f64,
    prod_target: f64,
    flow_target: f64,
    heat_limit: f64,
) -> Model {
    // Decision variables:
    //   x_a in [0.5, 4.0]  (feed A)
    //   x_b in [0.5, 4.0]  (feed B)
    //   q   in [0.0, 10.0] (heater duty)
    //
    // Hard algebraic relation (user physics):
    //   T_expr = 300 + 20 * x_a + 15 * q
    //
    // Explicit equation give-up hierarchy:
    //   Tier 1 (highest soft):  300 + 20*x_a + 15*q <= temp_limit   (safety temperature cap)
    //   Tier 2 (product spec):  x_a * x_b == prod_target            (nonlinear quality equality!)
    //   Tier 3 (throughput):    x_a + x_b >= flow_target            (production demand)
    //   Tier 4 (energy cap):    q <= heat_limit                     (utility budget)
    //   Plus Tier 4 lower bound on q to create controlled conflict:
    //   Actually link q >= x_a + 0.5*x_b as a hard process requirement so higher flow requires heat!
    //
    // Objective: minimize 0.1 * (q^2 + (x_a - 2)^2 + (x_b - 2)^2)
    let mut b = ModelBuilder::new();
    let xa = b.variable("x_a", 2.0, Some(0.5), Some(4.0));
    let xb = b.variable("x_b", 2.0, Some(0.5), Some(4.0));
    let q = b.variable("q", 2.0, Some(0.0), Some(10.0));
    let (xae, xbe, qe) = (b.var(xa), b.var(xb), b.var(q));

    // Hard process energy requirement: q >= x_a + 0.5 * x_b
    let half = b.num(0.5);
    let half_xb = b.mul(half, xbe);
    let q_req = b.add(xae, half_xb);
    b.greater_equal(qe, q_req, origin("hard heat requirement", None));

    // Tier 1 (safety): 300 + 20*x_a + 15*q <= temp_limit
    let c300 = b.num(300.0);
    let c20 = b.num(20.0);
    let c15 = b.num(15.0);
    let t1 = b.mul(c20, xae);
    let t2 = b.mul(c15, qe);
    let t_sum = b.add(c300, t1);
    let temp = b.add(t_sum, t2);
    let t_lim = b.num(temp_limit);
    b.less_equal_tiered(temp, t_lim, 1, 1.0, origin("tier1 temp safety", None));

    // Tier 2 (nonlinear equality): x_a * x_b == prod_target
    let prod = b.mul(xae, xbe);
    let p_tgt = b.num(prod_target);
    b.equal_tiered(prod, p_tgt, 2, 1.0, origin("tier2 product spec eq", None));

    // Tier 3 (throughput): x_a + x_b >= flow_target
    let flow = b.add(xae, xbe);
    let f_tgt = b.num(flow_target);
    b.greater_equal_tiered(flow, f_tgt, 3, 1.0, origin("tier3 flow demand", None));

    // Tier 4 (utility budget): q <= heat_limit
    let h_lim = b.num(heat_limit);
    b.less_equal_tiered(qe, h_lim, 4, 1.0, origin("tier4 heat budget", None));

    // Smooth strictly convex objective.
    let two = b.num(2.0);
    let dxa = b.sub(xae, two);
    let dxb = b.sub(xbe, two);
    let s1 = b.mul(qe, qe);
    let s2 = b.mul(dxa, dxa);
    let s3 = b.mul(dxb, dxb);
    let s12 = b.add(s1, s2);
    let s123 = b.add(s12, s3);
    let c01 = b.num(0.1);
    let obj = b.mul(c01, s123);
    b.objective(obj, Sense::Minimize, origin("operating cost", None));

    b.finish()
}

#[test]
fn explicit_four_tier_nonlinear_equation_give_up_order() {
    let opts = SolveOptions::default();

    // Regime A: All 4 tiers mutually feasible -> single-stage fast path, 0 released equations.
    // At x_a = 2, x_b = 2, q = 3: T = 300 + 40 + 45 = 385 <= 420, x_a*x_b = 4, x_a+x_b = 4, q = 3 <= 4.
    let m_a = build_four_tier_nonlinear_model(420.0, 4.0, 4.0, 4.0);
    let res_a = solve_tiered(&m_a, &[], &opts, &TierOptions::default()).unwrap();
    assert!(res_a.report.status.is_success(), "{}", res_a.report.message);
    assert!(res_a.fast_path, "feasible model must take fast path");
    assert_eq!(res_a.total_stages, 1);
    assert!(res_a.released_equations.is_empty());
    assert!(res_a.tiers.iter().all(|t| t.satisfied));

    // Regime B: Tight utility budget (heat_limit = 1.5) conflicts ONLY with Tier 4!
    // Tiers 1, 2, 3 remain simultaneously feasible (min q for x_a*x_b=4, x_a+x_b>=4 is at
    // x_a = 1, x_b = 4 -> q = 1 + 2 = 3.0, T = 300 + 20 + 45 = 365 <= 420; actually x_a=sqrt(2),
    // x_b=2*sqrt(2) gives q = sqrt(2) + sqrt(2) = 2*sqrt(2) ≈ 2.8284, T ≈ 370.7 <= 420).
    let m_b = build_four_tier_nonlinear_model(420.0, 4.0, 4.0, 1.5);
    let iter_opts = TierOptions {
        strategy: TierStrategy::IterativeRelease,
        ..TierOptions::default()
    };
    let lex_opts = TierOptions {
        strategy: TierStrategy::Lexicographic,
        ..TierOptions::default()
    };
    let res_b_iter = solve_tiered(&m_b, &[], &opts, &iter_opts).unwrap();
    let res_b_lex = solve_tiered(&m_b, &[], &opts, &lex_opts).unwrap();

    assert!(
        res_b_iter.report.status.is_success(),
        "{}",
        res_b_iter.report.message
    );
    assert!(
        res_b_lex.report.status.is_success(),
        "{}",
        res_b_lex.report.message
    );
    assert!(!res_b_iter.fast_path);
    // Tiers 1, 2 (nonlinear equality!), and 3 must stay strictly satisfied!
    for t in 0..3 {
        assert!(
            res_b_iter.tiers[t].satisfied,
            "tier {} should stay hard-satisfied: {:?}",
            t + 1,
            res_b_iter.tiers[t]
        );
    }
    assert!(
        !res_b_iter.tiers[3].satisfied,
        "tier 4 must absorb conflict"
    );
    // Only Tier 4 was released!
    assert_eq!(res_b_iter.released_equations.len(), 1);
    assert_eq!(res_b_iter.released_equations[0].tier, Some(4));
    assert_eq!(res_b_iter.released_equations[0].label, "tier4 heat budget");
    // Minimum achievable q for x_a*x_b = 4 is 2*sqrt(2) = 2.828427 (x_a=sqrt(2), x_b=2*sqrt(2),
    // sum = 3*sqrt(2) = 4.2426 >= 4), so min Tier 4 violation = 2*sqrt(2) - 1.5 = 1.328427!
    let expected_t4_viol = 2.0 * 2.0_f64.sqrt() - 1.5;
    assert!(
        (res_b_iter.tiers[3].max_violation - expected_t4_viol).abs() < 1e-3,
        "expected tier 4 violation {expected_t4_viol:.6}, got {:.6}",
        res_b_iter.tiers[3].max_violation
    );
    // IterativeRelease must match Lexicographic violation AND use fewer stages than full Lexicographic!
    assert!(
        (res_b_iter.tiers[3].max_violation - res_b_lex.tiers[3].max_violation).abs() < 1e-3,
        "IterativeRelease ({}) should match Lexicographic ({})",
        res_b_iter.tiers[3].max_violation,
        res_b_lex.tiers[3].max_violation
    );
    assert!(
        res_b_iter.total_stages < res_b_lex.total_stages,
        "IterativeRelease ({}) should solve fewer stages than Lexicographic ({}) when only Tier 4 conflicts",
        res_b_iter.total_stages,
        res_b_lex.total_stages
    );

    // Regime C: Tight temperature safety limit (temp_limit = 372.0) + high flow demand (flow_target = 6.5)
    // + heat_limit = 1.0:
    //   Tier 1 (T <= 372) + Tier 2 (x_a * x_b == 4) ARE mutually feasible (at x_a=sqrt(2), x_b=2*sqrt(2),
    //   q = 2*sqrt(2), T = 300 + 20*sqrt(2) + 30*sqrt(2) = 370.71 <= 372),
    //   while Tier 3 (x_a + x_b >= 6.5) and Tier 4 (q <= 1.0) are BOTH infeasible!
    let m_c = build_four_tier_nonlinear_model(372.0, 4.0, 6.5, 1.0);
    let res_c = solve_tiered(&m_c, &[], &opts, &iter_opts).unwrap();
    assert!(res_c.report.status.is_success(), "{}", res_c.report.message);
    assert!(res_c.tiers[0].satisfied, "Tier 1 safety must hold");
    assert!(
        res_c.tiers[1].satisfied,
        "Tier 2 nonlinear equality must hold: {:?}",
        res_c.tiers[1]
    );
    assert!(!res_c.tiers[2].satisfied, "Tier 3 flow must be relaxed");
    assert!(!res_c.tiers[3].satisfied, "Tier 4 heat must be relaxed");
    // Only Tiers 4 (step 1) and 3 (step 2) were released — Tiers 1 and 2 stayed hard!
    assert_eq!(res_c.released_equations.len(), 2);
    assert_eq!(res_c.released_equations[0].tier, Some(4));
    assert_eq!(res_c.released_equations[0].release_step, 1);
    assert_eq!(res_c.released_equations[1].tier, Some(3));
    assert_eq!(res_c.released_equations[1].release_step, 2);
}

// ---------------------------------------------------------------------------
// 2 & 3. Dynamic Collocated Nonlinear CSTR MPC: Un-Tiered Upset & Closed-Loop Recovery
// ---------------------------------------------------------------------------

/// Build a single receding-horizon nonlinear CSTR MPC model (with NO explicit tiers!) transcribed
/// via orthogonal collocation:
///
/// States:
///   `C` (reactant concentration, mol/L): `dC/dt = (C_in - C)/tau - k(T)*C`
///   `T` (reactor temperature, K):        `dT/dt = (T_in - T)/tau + beta*k(T)*C - ua*(T - u_cool)`
///   with Arrhenius kinetics `k(T) = k0 * exp(-E_R / T)` (scaled around `T_ref = 350 K`).
///
/// Manipulated variable (MV):
///   `u_cool` in `[260, 340]` K with hard move limit `DMAX = 12.0` K/step.
///
/// Un-tiered hard user operational inequality equations:
///   `T <= T_max` (reactor thermal limit)
///   `C >= C_min` (minimum reactant / conversion envelope)
fn build_nonlinear_cstr_mpc(
    c_init: f64,
    t_init: f64,
    u_prev: f64,
    t_sp: f64,
    t_max: f64,
    c_min: f64,
    horizon_steps: usize,
) -> Model {
    let dt = 0.5;
    let time: Vec<f64> = (0..=horizon_steps).map(|k| k as f64 * dt).collect();
    let n = time.len();

    let mut b = ModelBuilder::new();
    let c = b.variable("C", c_init, Some(0.01), Some(2.0));
    let t = b.variable("T", t_init, Some(250.0), Some(500.0));
    b.set_variable_values(c, Values::Trajectory(vec![c_init; n]));
    b.set_variable_values(t, Values::Trajectory(vec![t_init; n]));

    let u = b.parameter("u_cool", u_prev, Some(260.0), Some(340.0));
    b.set_parameter_values(u, Values::Trajectory(vec![u_prev; n]));
    b.set_parameter_role(
        u,
        ParameterRole::Decision(DecisionSpec {
            kind: DecisionKind::Piecewise,
            step: 1,
            move_cost: 0.02,
            move_cost_slope: 0.0,
            move_norm: 2,
            max_up: 12.0,
            max_down: 12.0,
            cost: 0.0,
            linear: false,
            control_horizon: None,
            target: None,
            target_weight: 0.0,
        }),
    );

    // Track T toward t_sp via CV objective (without CV tiers — user equations enforce limits!).
    b.set_control(
        t,
        ControlSpec {
            norm: 2,
            sp: t_sp,
            sphi: f64::INFINITY,
            splo: f64::NEG_INFINITY,
            wsp: 1.0,
            wsphi: 0.0,
            wsplo: 0.0,
            tau: 0.0,
            tr_init: 0,
            tr_open: 1.0,
            cost: 0.0,
            weight_start: 1,
            weight_slope: 0.0,
            bias: 0.0,
            tr_start: None,
            tier: None,
            soft_lower: f64::NEG_INFINITY,
            soft_upper: f64::INFINITY,
        },
    );

    // Arrhenius kinetics: k(T) = 0.35 * exp(12.0 * (1 - 350 / T))
    let (ce, te, ue) = (b.var(c), b.var(t), b.param(u));
    let (dc, dt_var) = (b.deriv(c), b.deriv(t));
    let c350 = b.num(350.0);
    let ratio = b.div(c350, te);
    let one = b.num(1.0);
    let one_m_r = b.sub(one, ratio);
    let c12 = b.num(12.0);
    let arg = b.mul(c12, one_m_r);
    let exp_term = b.call(Func::Exp, arg);
    let k0 = b.num(0.35);
    let rate_k = b.mul(k0, exp_term);
    let rate = b.mul(rate_k, ce);

    // dC/dt = (1.0 - C) / 2.0 - k(T) * C
    let c_in = b.num(1.0);
    let inv_tau = b.num(0.5);
    let c_diff = b.sub(c_in, ce);
    let c_inflow = b.mul(inv_tau, c_diff);
    let c_rhs = b.sub(c_inflow, rate);
    b.equal(dc, c_rhs, origin("ODE C balance", None));

    // dT/dt = (330.0 - T) / 2.0 + 40.0 * k(T) * C - 0.6 * (T - u_cool)
    let t_in = b.num(330.0);
    let t_diff = b.sub(t_in, te);
    let t_inflow = b.mul(inv_tau, t_diff);
    let beta = b.num(40.0);
    let rxn_heat = b.mul(beta, rate);
    let t_gen = b.add(t_inflow, rxn_heat);
    let ua = b.num(0.6);
    let t_m_u = b.sub(te, ue);
    let cool = b.mul(ua, t_m_u);
    let t_rhs = b.sub(t_gen, cool);
    b.equal(dt_var, t_rhs, origin("ODE T balance", None));

    // Un-tiered user operational inequality equations (hard by default!).
    let t_lim = b.num(t_max);
    let c_lim = b.num(c_min);
    b.less_equal(te, t_lim, origin("user T <= T_max", None));
    b.greater_equal(ce, c_lim, origin("user C >= C_min", None));

    let dyn_model = b.finish();
    let tr = transcribe(&dyn_model, &time, 2).expect("CSTR transcription");
    tr.model
}

/// Advance the true nonlinear CSTR plant by one sample interval `dt = 0.5` using RK4.
fn step_cstr_plant(c0: f64, t0: f64, u_cool: f64, dt: f64, heat_disturbance: f64) -> (f64, f64) {
    let rhs = |c: f64, t: f64| -> (f64, f64) {
        let rate = 0.35 * (12.0 * (1.0 - 350.0 / t)).exp() * c;
        let dc = 0.5 * (1.0 - c) - rate;
        let dt_val = 0.5 * (330.0 - t) + 40.0 * rate - 0.6 * (t - u_cool) + heat_disturbance;
        (dc, dt_val)
    };
    let n_sub = 20;
    let h = dt / n_sub as f64;
    let (mut c, mut t) = (c0, t0);
    for _ in 0..n_sub {
        let (k1c, k1t) = rhs(c, t);
        let (k2c, k2t) = rhs(c + 0.5 * h * k1c, t + 0.5 * h * k1t);
        let (k3c, k3t) = rhs(c + 0.5 * h * k2c, t + 0.5 * h * k2t);
        let (k4c, k4t) = rhs(c + h * k3c, t + h * k3t);
        c += (h / 6.0) * (k1c + 2.0 * k2c + 2.0 * k3c + k4c);
        t += (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
    }
    (c, t)
}

#[test]
fn untiered_collocated_nonlinear_cstr_mpc_auto_release_preserves_physics() {
    // Severe thermal upset: reactor enters at T = 385 K (25 K above the hard T_max = 360 K limit!),
    // with u_prev = 320 K and DMAX = 12 K/step. Even at max cooling rate, T[1] cannot reach 360 K!
    let m = build_nonlinear_cstr_mpc(0.55, 385.0, 320.0, 350.0, 360.0, 0.15, 6);
    let p = m.parameter_point().unwrap();

    // 1. Plain MPC (no equation give-up) breaks with LocallyInfeasible!
    let compiled = CompiledModel::new(m.clone()).unwrap();
    let diff = DiffModel::new(compiled);
    let plain = solve(&diff, &p, &SolveOptions::default()).unwrap();
    assert_eq!(
        plain.status,
        SolveStatus::LocallyInfeasible,
        "plain MPC must detect infeasibility on severe upset, got {:?}",
        plain.status
    );

    // 2. With equation give-up enabled (UserEquations), MPC recovers cleanly!
    let tier_opts = TierOptions {
        auto_release: EquationGiveUpPolicy::UserEquations,
        ..TierOptions::default()
    };
    let res = solve_tiered(&m, &p, &SolveOptions::default(), &tier_opts).unwrap();
    assert!(
        res.report.status.is_success(),
        "auto-release MPC must recover: {}",
        res.report.message
    );
    assert!(!res.fast_path);
    assert!(
        !res.released_equations.is_empty(),
        "must report which user equations were released"
    );

    // Every single released equation must be a user temperature limit equation — NEVER an ODE
    // Dynamics, Collocation, MoveLimit (DMAX), or DomainGuard row!
    for rel in &res.released_equations {
        let c = &m.constraints[EquationId(rel.constraint_index as u32)];
        assert_eq!(
            c.role,
            ConstraintRole::User,
            "only User equations may be released, got {:?} ({})",
            c.role,
            rel.label
        );
        assert!(
            rel.label.contains("user T <= T_max"),
            "surgical release should target only violated T <= T_max equations, got {}",
            rel.label
        );
    }

    // Verify ALL physics/collocation/DMAX constraints are strictly satisfied at the recovered point!
    let orig_c = CompiledModel::new(m.clone())
        .unwrap()
        .evaluate_constraints(&res.report.x, &p)
        .unwrap();
    for (eq_id, c) in m.constraints.iter() {
        if matches!(
            c.role,
            ConstraintRole::Dynamics
                | ConstraintRole::Collocation
                | ConstraintRole::MoveLimit
                | ConstraintRole::DomainGuard
        ) {
            let v = orig_c[eq_id.index()];
            let lo_v = if c.lower.is_finite() {
                (c.lower - v).max(0.0)
            } else {
                0.0
            };
            let hi_v = if c.upper.is_finite() {
                (v - c.upper).max(0.0)
            } else {
                0.0
            };
            let viol = lo_v.max(hi_v);
            assert!(
                viol < 1e-5,
                "immutable/physics constraint {} ({:?}) violated by {viol}",
                c.origin.label,
                c.role
            );
        }
    }

    // Verify the controller commands aggressive cooling right at the DMAX limit (`u[1] ≈ 308 K`).
    let u1_idx = m
        .variables
        .iter()
        .find(|(_, v)| v.name == "u_cool[1]")
        .map(|(id, _)| id.index())
        .expect("u_cool[1]");
    let u1 = res.report.x[u1_idx];
    assert!(
        (u1 - 308.0).abs() < 0.25,
        "expected full cooling move u_cool[1] ≈ 308 K (DMAX=12 from 320), got {u1}"
    );
}

#[test]
fn closed_loop_nonlinear_mpc_upset_and_recovery_never_breaks() {
    // 10-cycle closed-loop nonlinear CSTR MPC simulation:
    //   Cycles 0..=1: nominal feasible operation (0 released equations, fast path).
    //   Cycle 2:      severe unmeasured thermal upset (+30 K jump in reactor temperature!) makes
    //                 the un-tiered T <= 360 K equation infeasible.
    //   Cycles 2..=4: iterative equation release recovers every cycle and cools the reactor down.
    //   Cycles 5..=9: back in feasible envelope -> 0 released equations, fast path resumes!
    let mut c_plant = 0.55;
    let mut t_plant = 348.0;
    let mut u_applied = 322.0;

    let tier_opts = TierOptions {
        auto_release: EquationGiveUpPolicy::UserEquations,
        ..TierOptions::default()
    };
    let opts = SolveOptions::default();

    let mut had_infeasible_upset_cycle = false;
    let mut recovered_back_to_zero_released = false;
    let mut peak_t_after_upset = 0.0_f64;

    for cycle in 0..10 {
        if cycle == 2 {
            // Sudden unmeasured upset pushes reactor temperature well past T_max = 360 K!
            t_plant = 384.0;
            peak_t_after_upset = t_plant;
        }

        let m = build_nonlinear_cstr_mpc(c_plant, t_plant, u_applied, 350.0, 360.0, 0.15, 6);
        let p = m.parameter_point().unwrap();
        let res = solve_tiered(&m, &p, &opts, &tier_opts).unwrap();
        assert!(
            res.report.status.is_success(),
            "cycle {cycle} MPC broke: {}",
            res.report.message
        );

        if cycle < 2 {
            assert!(
                res.fast_path && res.released_equations.is_empty(),
                "nominal cycle {cycle} should solve on fast path with 0 released equations"
            );
        } else if cycle == 2 {
            assert!(
                !res.released_equations.is_empty(),
                "upset cycle 2 must trigger equation release"
            );
            had_infeasible_upset_cycle = true;
        } else if cycle >= 6 {
            assert!(
                res.fast_path && res.released_equations.is_empty(),
                "recovered cycle {cycle} (T={t_plant:.2}) should return to 0 released equations, got {:?}",
                res.released_equations
            );
            recovered_back_to_zero_released = true;
        }

        // Apply first MV move u_cool[1] to the true nonlinear plant.
        let u1_idx = m
            .variables
            .iter()
            .find(|(_, v)| v.name == "u_cool[1]")
            .map(|(id, _)| id.index())
            .expect("u_cool[1]");
        let u_cmd = res.report.x[u1_idx];
        // DMAX = 12 K/step must be respected on EVERY cycle including upset recovery!
        assert!(
            (u_cmd - u_applied).abs() <= 12.0 + 1e-3,
            "cycle {cycle} violated DMAX: |{u_cmd} - {u_applied}| > 12"
        );
        u_applied = u_cmd;
        (c_plant, t_plant) = step_cstr_plant(c_plant, t_plant, u_applied, 0.5, 0.0);
    }

    assert!(had_infeasible_upset_cycle);
    assert!(recovered_back_to_zero_released);
    assert!(
        t_plant < 355.0 && t_plant < peak_t_after_upset - 25.0,
        "plant should cool smoothly back near setpoint 350 K, ended at T={t_plant:.2}"
    );
}

// ---------------------------------------------------------------------------
// 4. Conflicting Nonlinear Equalities + Numerical Domain Guards (Immutability)
// ---------------------------------------------------------------------------

#[test]
fn conflicting_nonlinear_equalities_with_domain_guards_never_release_guards() {
    // Variables: x in [-2, 5], y in [-2, 5] (initial guesses inside invalid domains for log/sqrt!)
    // Objective: minimize log(x - 1) + sqrt(y)   -> triggers automatic DomainGuard rows!
    // Un-tiered user equality: x + y == 14       -> infeasible because x <= 5, y <= 5 (max sum = 10)!
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, Some(-2.0), Some(5.0));
    let y = b.variable("y", -1.0, Some(-2.0), Some(5.0));
    let (xe, ye) = (b.var(x), b.var(y));
    let one = b.num(1.0);
    let xm1 = b.sub(xe, one);
    let lx = b.call(Func::Log, xm1);
    let sy = b.call(Func::Sqrt, ye);
    let obj = b.add(lx, sy);
    b.objective(obj, Sense::Minimize, origin("log + sqrt obj", None));

    let sum = b.add(xe, ye);
    let fourteen = b.num(14.0);
    b.equal(
        sum,
        fourteen,
        origin("infeasible equality x + y == 14", None),
    );
    let m = b.finish();

    // Policy = Inequalities: does NOT release user equalities -> still LocallyInfeasible.
    let res_ineq = solve_tiered(
        &m,
        &[],
        &SolveOptions::default(),
        &TierOptions {
            auto_release: EquationGiveUpPolicy::Inequalities,
            ..TierOptions::default()
        },
    )
    .unwrap();
    assert_eq!(res_ineq.report.status, SolveStatus::LocallyInfeasible);

    // Policy = UserEquations: releases the infeasible equality equation, NEVER releases any
    // DomainGuard row, solves without DomainEvaluationError, and hits x = 5, y = 5 (min viol = 4)!
    let res_eq = solve_tiered(
        &m,
        &[],
        &SolveOptions::default(),
        &TierOptions {
            auto_release: EquationGiveUpPolicy::UserEquations,
            ..TierOptions::default()
        },
    )
    .unwrap();
    assert!(
        res_eq.report.status.is_success(),
        "{}",
        res_eq.report.message
    );
    assert!(
        res_eq.total_domain_guards >= 2,
        "domain guards for log and sqrt must remain active"
    );
    assert!(
        (res_eq.report.x[0] - 5.0).abs() < 1e-3,
        "x = {:?}",
        res_eq.report.x
    );
    assert!(
        (res_eq.report.x[1] - 5.0).abs() < 1e-3,
        "y = {:?}",
        res_eq.report.x
    );
    assert_eq!(res_eq.released_equations.len(), 1);
    assert_eq!(
        res_eq.released_equations[0].label,
        "infeasible equality x + y == 14"
    );
    assert!((res_eq.released_equations[0].violation - 4.0).abs() < 1e-3);
}

// ---------------------------------------------------------------------------
// 5. Standard `solve()` Auto-Dispatch on Infeasibility
// ---------------------------------------------------------------------------

#[test]
fn plain_solve_auto_dispatches_on_infeasibility_when_auto_release_enabled() {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 1.0, Some(0.0), Some(3.0));
    let xe = b.var(x);
    let ten = b.num(10.0);
    b.equal(xe, ten, origin("unachievable x == 10", None));
    let sq = b.mul(xe, xe);
    b.objective(sq, Sense::Minimize, origin("min x^2", None));
    let m = b.finish();
    let diff = DiffModel::new(CompiledModel::new(m).unwrap());

    // Default solve(): auto_release is Off -> reports LocallyInfeasible.
    let r_off = solve(&diff, &[], &SolveOptions::default()).unwrap();
    assert_eq!(r_off.status, SolveStatus::LocallyInfeasible);
    assert!(r_off.released_equations.is_empty());

    // With auto_release = UserEquations: solve() automatically recovers and discloses release!
    let opts = SolveOptions {
        tier_options: TierOptions {
            auto_release: EquationGiveUpPolicy::UserEquations,
            ..TierOptions::default()
        },
        ..SolveOptions::default()
    };
    let r_on = solve(&diff, &[], &opts).unwrap();
    assert!(r_on.status.is_success(), "{}", r_on.message);
    assert!((r_on.x[0] - 3.0).abs() < 1e-4, "x = {:?}", r_on.x);
    assert_eq!(r_on.released_equations.len(), 1);
    assert_eq!(r_on.released_equations[0].label, "unachievable x == 10");
    assert!((r_on.released_equations[0].violation - 7.0).abs() < 1e-4);
}
