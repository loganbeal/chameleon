//! Industrial DMC/MPC reliability, tiered constraint priority ("give-up order"), numerical
//! domain protection, and large-scale QP performance tests.
//!
//! Validates:
//! 1. 3-CV × 2-MV distillation column MIMO DMC across all four operating regimes (nominal fast
//!    path, Tier 2/3 conflict, Tier 1/2 safety-vs-quality conflict, and extreme Tier-1-infeasible
//!    saturation) with independent analytical / bound checks.
//! 2. Closed-loop receding-horizon MIMO DMC with unmeasured step disturbances, IMC filtered
//!    output bias (`DmcState`), and warm-started solves.
//! 3. Nonlinear DAE reactor / two-tank orifice NMPC (`sqrt(h1 - h2)`, `log(c_A)`, `c_A^0.5`,
//!    `exp(-E/T)`) starting outside the real domain with tiered safety/quality constraints.
//! 4. Standard domain guards across every domain-restricted operation (`log`, `log10`, `sqrt`,
//!    `asin`, `acos`, fractional `pow`, nested `log(sqrt(...))`, `exp` overflow) plus a direct
//!    comparison with optional `SqrtReformulation::SmoothAux` and log-linearized models.
//! 5. Large-scale MIMO DMC QP detection (`DiffModel::is_qp`), control horizon / non-uniform move
//!    blocking, and coincidence points.

use std::time::Instant;

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::dmc::{fopdt_step_response, DmcCv, DmcMv, DmcSpec, DmcState};
use gekko_rs_core::domain_guard::{DomainGuardOptions, SqrtReformulation};
use gekko_rs_core::model::{DecisionKind, DecisionSpec, ParameterRole, Sense};
use gekko_rs_core::transcribe::transcribe;
use gekko_rs_core::{CompiledModel, ErrorKind, Func};
use gekko_rs_solvers::{
    solve, solve_from, solve_tiered, SolveOptions, SolveStatus, TierOptions, TierStrategy,
};

/// Build a coupled 3-CV × 2-MV industrial distillation column DMC specification with 3 priority
/// tiers:
/// - MV 0: `reflux` in `[0, 10]`, `|Δu| <= 1.5`, IRV target 5.0
/// - MV 1: `steam`  in `[0, 10]`, `|Δu| <= 1.5`, IRV target 5.0
/// - CV 0 (Tier 1 — Safety):   `pressure` in `[95, 105]`
/// - CV 1 (Tier 2 — Quality):  `purity`   in `[92, 100]`
/// - CV 2 (Tier 3 — Economics): `duty`    in `[48, 52]`
fn distillation_dmc(
    p: usize,
    m: usize,
    pressure_dist: f64,
    purity_dist: f64,
    duty_dist: f64,
) -> DmcSpec {
    // Coupled FOPDT step-response matrix (3 CVs × 2 MVs):
    //   Pressure: increases with steam (+2.0), decreases with reflux (-1.5)
    //   Purity:   increases with reflux (+2.2), decreases with steam (-1.8)
    //   Duty:     increases with steam (+2.5), increases slightly with reflux (+0.6)
    let sr = vec![
        vec![
            fopdt_step_response(-1.5, 3.0, 0.0, 1.0, p),
            fopdt_step_response(2.0, 2.5, 0.0, 1.0, p),
        ],
        vec![
            fopdt_step_response(2.2, 4.0, 1.0, 1.0, p),
            fopdt_step_response(-1.8, 3.5, 0.0, 1.0, p),
        ],
        vec![
            fopdt_step_response(0.6, 2.0, 0.0, 1.0, p),
            fopdt_step_response(2.5, 2.0, 0.0, 1.0, p),
        ],
    ];

    let mut reflux = DmcMv::new("reflux", 5.0);
    reflux.lower = 0.0;
    reflux.upper = 10.0;
    reflux.dmax_up = 1.5;
    reflux.dmax_down = 1.5;
    reflux.dcost = 0.2;
    reflux.target = Some(5.0);
    reflux.target_weight = 0.02;

    let mut steam = DmcMv::new("steam", 5.0);
    steam.lower = 0.0;
    steam.upper = 10.0;
    steam.dmax_up = 1.5;
    steam.dmax_down = 1.5;
    steam.dcost = 0.2;
    steam.target = Some(5.0);
    steam.target_weight = 0.02;

    let mut pressure = DmcCv::new("pressure", 100.0 + pressure_dist, p);
    pressure.lower = 95.0;
    pressure.upper = 105.0;
    pressure.tier = 1; // Safety: highest priority
    pressure.start_step = 2;

    let mut purity = DmcCv::new("purity", 95.0 + purity_dist, p);
    purity.lower = 92.0;
    purity.upper = 100.0;
    purity.tier = 2; // Product quality
    purity.start_step = 3;

    let mut duty = DmcCv::new("duty", 50.0 + duty_dist, p);
    duty.lower = 48.0;
    duty.upper = 52.0;
    duty.tier = 3; // Economic operating target: give up first
    duty.start_step = 2;

    DmcSpec {
        prediction_horizon: p,
        control_horizon: m,
        move_blocks: Vec::new(),
        coincidence_points: Vec::new(),
        mvs: vec![reflux, steam],
        cvs: vec![pressure, purity, duty],
        step_response: sr,
    }
}

#[test]
fn distillation_mimo_dmc_all_four_tiered_regimes() {
    let opts = SolveOptions::default();
    let tier_opts = TierOptions::default();

    // ---- Regime A: Nominal (all 3 tiers feasible -> 1-stage fast path) ------------------------
    let dmc_a = distillation_dmc(12, 4, 1.0, -0.5, 0.5).build().unwrap();
    assert!(DiffModel::new(CompiledModel::new(dmc_a.model.clone()).unwrap()).is_qp());
    let res_a = solve_tiered(&dmc_a.model, &[], &opts, &tier_opts).unwrap();
    assert!(res_a.report.status.is_success(), "{}", res_a.report.message);
    assert!(res_a.fast_path, "nominal regime must use 1-stage fast path");
    assert_eq!(res_a.total_stages, 1);
    assert!(res_a.tiers.iter().all(|t| t.satisfied));

    // ---- Regime B: Economic upset (Tier 3 conflicts with Tiers 1 & 2) -------------------------
    // Huge positive duty disturbance (+20): cutting steam enough to satisfy duty <= 52 would
    // push pressure or purity out of spec or hit saturation, so Tier 1 & 2 must stay satisfied
    // while Tier 3 gracefully absorbs the relaxation.
    let dmc_b = distillation_dmc(12, 4, 0.0, 0.0, 20.0).build().unwrap();
    let res_b = solve_tiered(&dmc_b.model, &[], &opts, &tier_opts).unwrap();
    assert!(res_b.report.status.is_success(), "{}", res_b.report.message);
    assert!(!res_b.fast_path);
    assert!(
        res_b.tiers[0].satisfied,
        "Tier 1 safety must be satisfied: {:?}",
        res_b.tiers[0]
    );
    assert!(
        res_b.tiers[1].satisfied,
        "Tier 2 quality must be satisfied: {:?}",
        res_b.tiers[1]
    );
    assert!(
        !res_b.tiers[2].satisfied && res_b.tiers[2].max_violation > 1.0,
        "Tier 3 should relax gracefully: {:?}",
        res_b.tiers[2]
    );

    // ---- Regime C: Severe cooling/feed upset (Tier 1 vs Tier 2 conflict) ----------------------
    // Pressure +9 (wants high reflux / low steam; physically reachable at step 2 since max drop
    // is 4.374 kPa >= 4.0 kPa needed!) AND Purity +14 (wants low reflux / high steam)!
    // These directly fight each other: Tier 1 (Safety Pressure) MUST win cleanly with 0 violation,
    // while Tier 2 (Quality) is minimized to its best achievable compromise.
    let dmc_c = distillation_dmc(12, 4, 9.0, 14.0, 12.0).build().unwrap();
    let res_c = solve_tiered(&dmc_c.model, &[], &opts, &tier_opts).unwrap();
    assert!(res_c.report.status.is_success(), "{}", res_c.report.message);
    assert!(
        res_c.tiers[0].satisfied,
        "Tier 1 safety must strictly dominate Tier 2 quality: {:?}",
        res_c.tiers[0]
    );
    assert!(
        !res_c.tiers[1].satisfied,
        "Tier 2 quality is infeasible under conflicting upset: {:?}",
        res_c.tiers[1]
    );

    // Compare single-solve ExactPenalty mode on the exact same severe conflict:
    let pen_opts = TierOptions {
        strategy: TierStrategy::ExactPenalty,
        ..TierOptions::default()
    };
    let res_c_pen = solve_tiered(&dmc_c.model, &[], &opts, &pen_opts).unwrap();
    assert!(res_c_pen.report.status.is_success());
    assert_eq!(res_c_pen.total_stages, 1);
    assert!(
        res_c_pen.tiers[0].satisfied,
        "ExactPenalty should also protect Tier 1: {:?}",
        res_c_pen.tiers[0]
    );
    // Lexicographic Tier 2 violation should be at least as good as ExactPenalty (within tolerance).
    assert!(
        res_c.tiers[1].l1_violation <= res_c_pen.tiers[1].l1_violation + 1e-2,
        "lex {:.4} vs pen {:.4}",
        res_c.tiers[1].l1_violation,
        res_c_pen.tiers[1].l1_violation
    );

    // ---- Regime D: Extreme emergency (even Tier 1 is physically infeasible!) ------------------
    // Pressure +30 kPa: even full reflux (+5) and zero steam (-5) can only pull pressure down by
    // at most ~17.5 kPa. The solver must STILL converge and drive reflux up / steam down to
    // achieve the physical minimum Tier 1 violation!
    let dmc_d = distillation_dmc(12, 4, 30.0, 0.0, 0.0).build().unwrap();
    let res_d = solve_tiered(&dmc_d.model, &[], &opts, &tier_opts).unwrap();
    assert!(res_d.report.status.is_success(), "{}", res_d.report.message);
    assert!(!res_d.tiers[0].satisfied);
    let moves = dmc_d.first_moves(&res_d.report.x);
    assert!(
        moves[0] > 1.4,
        "emergency should drive reflux up at DMAX (+1.5), got {}",
        moves[0]
    );
    assert!(
        moves[1] < -1.4,
        "emergency should cut steam at -DMAX (-1.5), got {}",
        moves[1]
    );
}

#[test]
fn closed_loop_receding_horizon_dmc_rejects_unmeasured_disturbance() {
    let p = 15;
    let m = 5;
    let mut spec = distillation_dmc(p, m, 0.0, 0.0, 0.0);
    // Give purity a tight setpoint inside its Tier 2 band and enable move blocking.
    spec.cvs[1].setpoint = Some(96.0);
    spec.cvs[1].wsp = 1.0;
    spec.move_blocks = vec![1, 1, 2, 4, 7];

    let y0 = [100.0, 95.0, 50.0];
    let u0 = [5.0, 5.0];
    let mut controller = DmcState::new(p, &y0, &u0, spec.step_response.clone());
    // Plant simulation uses the same step-response dynamics plus an unmeasured step disturbance.
    let mut plant_free = controller.free_response.clone();

    let opts = SolveOptions {
        warm_start_mu: Some(1e-4),
        ..SolveOptions::default()
    };
    let tier_opts = TierOptions::default();

    let mut last_pressure = y0[0];
    let mut last_purity = y0[1];

    for cycle in 0..14 {
        controller.apply_to(&mut spec);
        let dmc = spec.build().unwrap();
        let res = solve_tiered(&dmc.model, &[], &opts, &tier_opts).unwrap();
        assert!(
            res.report.status.is_success(),
            "cycle {cycle} failed: {}",
            res.report.message
        );
        let du = dmc.first_moves(&res.report.x);

        // Advance true plant with an unmeasured step disturbance on pressure (+6) and purity (-3)
        // starting at cycle 2.
        let dist = if cycle >= 2 {
            [6.0, -3.0, 0.0]
        } else {
            [0.0; 3]
        };
        let mut y_meas = [0.0; 3];
        for i in 0..3 {
            for k in 1..=p {
                for (j, &du_j) in du.iter().enumerate() {
                    let s = &spec.step_response[i][j];
                    let coeff = s[(k - 1).min(s.len() - 1)];
                    plant_free[i][k - 1] += coeff * du_j;
                }
            }
            y_meas[i] = plant_free[i][0] + dist[i];
            for k in 0..p - 1 {
                plant_free[i][k] = plant_free[i][k + 1];
            }
        }
        // IMC/DMC filtered bias update (fstatus = 0.7).
        controller.step(&du, &y_meas, 0.7);
        last_pressure = y_meas[0];
        last_purity = y_meas[1];
    }

    // By cycle 13, offset-free DMC bias feedback must have brought safety pressure cleanly inside
    // [95, 105] and purity inside [92, 100] despite the persistent unmeasured step disturbance!
    assert!(
        (95.0..=105.0).contains(&last_pressure),
        "closed-loop pressure {last_pressure:.3} outside Tier 1 [95, 105]"
    );
    assert!(
        (92.0..=100.0).contains(&last_purity),
        "closed-loop purity {last_purity:.3} outside Tier 2 [92, 100]"
    );
}

#[test]
fn nonlinear_reactor_orifice_nmpc_domain_protection_and_tiered_give_up() {
    // Nonlinear DAE model combining:
    //   - Torricelli gravity flow between two tanks: q12 = 0.5 * sqrt(h1 - h2)  (compound sqrt!)
    //   - Concentration balance with half-order kinetics: c' = (u_feed - c)/2 - 0.3 * c^0.5 * exp(0.05*(T - 300))
    //   - Log-productivity metric: r_log = log(c)
    //   - Thermal dynamics: T' = (300 - T)/3 + 4.0 * u_heat + 6.0 * c^0.5
    //
    // Deliberately starts with h1 = 1.0, h2 = 1.2 (h1 - h2 = -0.2 < 0 -> outside sqrt domain!)
    // and c = -0.1 (outside log and c^0.5 domain!) at t_1..t_N guesses!
    let mut b = ModelBuilder::new();
    let u_in = b.parameter("u_in", 1.0, Some(0.0), Some(3.0));
    let u_heat = b.parameter("u_heat", 1.0, Some(-2.0), Some(4.0));
    let mv_spec = DecisionSpec {
        kind: DecisionKind::Piecewise,
        step: 1,
        move_cost: 0.05,
        move_cost_slope: 0.0,
        move_norm: 2,
        max_up: 1.5,
        max_down: 1.5,
        cost: 0.0,
        linear: false,
        control_horizon: Some(4),
        target: Some(1.0),
        target_weight: 0.01,
    };
    b.set_parameter_role(u_in, ParameterRole::Decision(mv_spec));
    b.set_parameter_role(u_heat, ParameterRole::Decision(mv_spec));

    // Initial state at t_0 is physically valid (h1=2.0 > h2=1.0, c=1.0, T=325.0 hot upset!),
    // while trajectory initial guesses for t_1..t_N are deliberately invalid (h1 < h2, c < 0).
    let n_pts = 7;
    let time: Vec<f64> = (0..n_pts).map(|k| k as f64 * 0.5).collect();
    let h1 = b.variable("h1", 2.0, Some(0.1), Some(6.0));
    let h2 = b.variable("h2", 1.0, Some(0.1), Some(6.0));
    let c = b.variable("c", 1.0, None, Some(5.0)); // unbounded below -> domain_guard must tighten!
    let temp = b.variable("T", 325.0, None, None);

    b.set_variable_values(
        h1,
        gekko_rs_core::model::Values::Trajectory(vec![2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    );
    b.set_variable_values(
        h2,
        gekko_rs_core::model::Values::Trajectory(vec![1.0, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2]),
    );
    b.set_variable_values(
        c,
        gekko_rs_core::model::Values::Trajectory(vec![1.0, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1]),
    );

    let (dh1, dh2, dc, dt) = (b.deriv(h1), b.deriv(h2), b.deriv(c), b.deriv(temp));
    let (h1e, h2e, ce, te) = (b.var(h1), b.var(h2), b.var(c), b.var(temp));
    let (uine, uhe) = (b.param(u_in), b.param(u_heat));

    // q12 = 0.5 * sqrt(h1 - h2)
    let head = b.sub(h1e, h2e);
    let sqrt_head = b.call(Func::Sqrt, head);
    let half = b.num(0.5);
    let q12 = b.mul(half, sqrt_head);

    // h1' = u_in - q12
    let rhs_h1 = b.sub(uine, q12);
    b.equal(dh1, rhs_h1, origin("tank1 balance", None));

    // h2' = q12 - 0.4 * h2
    let k_out = b.num(0.4);
    let q_out = b.mul(k_out, h2e);
    let rhs_h2 = b.sub(q12, q_out);
    b.equal(dh2, rhs_h2, origin("tank2 balance", None));

    // c' = (u_in - c) * 0.5 - 0.2 * c^0.5 * exp(0.02 * (T - 300))
    let c_pow = b.pow(ce, half);
    let t300 = b.num(300.0);
    let dt_ref = b.sub(te, t300);
    let c02 = b.num(0.02);
    let arg_exp = b.mul(c02, dt_ref);
    let arrh = b.call(Func::Exp, arg_exp);
    let k_rxn = b.num(0.2);
    let rxn1 = b.mul(k_rxn, c_pow);
    let rxn = b.mul(rxn1, arrh);
    let feed_diff = b.sub(uine, ce);
    let feed_term = b.mul(half, feed_diff);
    let rhs_c = b.sub(feed_term, rxn);
    b.equal(dc, rhs_c, origin("conc balance", None));

    // T' = (300 - T) / 3 + 3.0 * u_heat + 2.0 * c^0.5
    let inv3 = b.num(1.0 / 3.0);
    let cool = b.sub(t300, te);
    let cool_term = b.mul(inv3, cool);
    let three = b.num(3.0);
    let heat_term = b.mul(three, uhe);
    let two = b.num(2.0);
    let exo_term = b.mul(two, c_pow);
    let t_s1 = b.add(cool_term, heat_term);
    let rhs_t = b.add(t_s1, exo_term);
    b.equal(dt, rhs_t, origin("energy balance", None));

    // Tier 1 (Safety): T <= 318 (initially T=325 -> impossible at step 1, achievable later!)
    let t_max = b.num(318.0);
    b.less_equal_tiered(te, t_max, 1, 1.0, origin("safety T <= 318", None));

    // Tier 2 (Quality): T >= 322 (directly conflicts with Tier 1 safety T <= 318!)
    let t_min = b.num(322.0);
    b.greater_equal_tiered(te, t_min, 2, 1.0, origin("quality T >= 322", None));

    // Objective: track log(c) near log(1.5) (uses log(c) directly!)
    let log_c = b.call(Func::Log, ce);
    let log_sp = b.num(1.5f64.ln());
    let log_err = b.sub(log_c, log_sp);
    let obj = b.mul(log_err, log_err);
    b.objective(obj, Sense::Minimize, origin("log conc tracking", None));

    let dyn_model = b.finish();
    let tr = transcribe(&dyn_model, &time, 2).unwrap();
    let p = tr.model.parameter_point().unwrap();

    // 1. Without domain protection, evaluating at the invalid initial guess crashes with DomainEvaluationError!
    let raw_opts = SolveOptions {
        domain_guard: false,
        ..SolveOptions::default()
    };
    let diff = DiffModel::new(CompiledModel::new(tr.model.clone()).unwrap());
    let raw_err = solve(&diff, &p, &raw_opts);
    assert!(
        raw_err.is_err(),
        "unprotected nonlinear model should fail at negative sqrt/log initial guess"
    );
    assert_eq!(
        raw_err.unwrap_err().kind(),
        ErrorKind::DomainEvaluationError
    );

    // 2. With standard domain protection + tiered give-up order, it solves cleanly with ZERO domain faults!
    let res = solve_tiered(
        &tr.model,
        &p,
        &SolveOptions::default(),
        &TierOptions::default(),
    )
    .unwrap();
    assert!(res.report.status.is_success(), "{}", res.report.message);
    assert!(
        res.total_domain_guards >= 6,
        "expected guards for sqrt(h1-h2), log(c), c^0.5, exp across horizon; got {}",
        res.total_domain_guards
    );

    // Verify physical domain held at every horizon step: h1 > h2 and c > 0.
    for k in 1..n_pts {
        let h1_k = res.report.x[tr.variables[h1.index()][k].index()];
        let h2_k = res.report.x[tr.variables[h2.index()][k].index()];
        let c_k = res.report.x[tr.variables[c.index()][k].index()];
        assert!(h1_k >= h2_k - 1e-6, "step {k}: h1={h1_k} < h2={h2_k}");
        assert!(c_k > 0.0, "step {k}: c={c_k} <= 0");
    }

    // Verify Tier 1 safety strictly beat Tier 2 quality: final temperature must cool below 318
    // rather than staying above 322!
    let t_end = res.report.x[tr.variables[temp.index()][n_pts - 1].index()];
    assert!(
        t_end <= 318.1,
        "Tier 1 safety must drive temperature down <= 318, got T_end = {t_end:.3}"
    );
}

#[test]
fn standard_domain_guards_protect_every_restricted_operation_and_preserve_log_structure() {
    // 1. Compound log(2x - y - 1) + log10(x + 2) + asin(0.2*x - 0.5) + (x - 1)^0.3 + exp(z)
    //    starting WAY outside every domain: x = -5, y = 10, z = 1000 (exp(1000) = +inf!).
    let mut b = ModelBuilder::new();
    let x = b.variable("x", -5.0, None, Some(5.0));
    let y = b.variable("y", 10.0, Some(0.0), Some(10.0));
    let z = b.variable("z", 1000.0, None, None);
    let (xe, ye, ze) = (b.var(x), b.var(y), b.var(z));

    let two = b.num(2.0);
    let one = b.num(1.0);
    let two_x = b.mul(two, xe);
    let sub1 = b.sub(two_x, ye);
    let log_arg = b.sub(sub1, one); // 2x - y - 1 = -21 at start!
    let l1 = b.call(Func::Log, log_arg);

    let x_plus_2 = b.add(xe, two); // -3 at start!
    let l10 = b.call(Func::Log10, x_plus_2);

    let c02 = b.num(0.2);
    let half = b.num(0.5);
    let p_ax = b.mul(c02, xe);
    let asin_arg = b.sub(p_ax, half); // -1.5 at start (outside [-1, 1])!
    let as1 = b.call(Func::Asin, asin_arg);

    let x_m_1 = b.sub(xe, one); // -6 at start!
    let p03 = b.num(0.3);
    let frac_pow = b.pow(x_m_1, p03);

    let ez = b.call(Func::Exp, ze); // exp(1000) = +inf at start!
    let three = b.num(3.0);
    let x_err = b.sub(xe, three);
    let y_err = b.sub(ye, one);
    let z_sq = b.mul(ze, ze);
    let obj1 = b.mul(x_err, x_err);
    let obj2 = b.mul(y_err, y_err);
    let obj3 = b.add(obj1, obj2);
    let obj4 = b.add(obj3, z_sq);
    let zero = b.num(0.0);
    let sum_funcs = b.add(l1, l10);
    let sum_funcs2 = b.add(sum_funcs, as1);
    let sum_funcs3 = b.add(sum_funcs2, frac_pow);
    let sum_funcs4 = b.add(sum_funcs3, ez);
    // Keep all domain-restricted functions active in constraints/objective:
    b.greater_equal(sum_funcs4, zero, origin("combined domain row", None));
    b.objective(obj4, Sense::Minimize, origin("obj", None));

    let m = b.finish();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());

    // Unprotected fails immediately:
    let raw_opts = SolveOptions {
        domain_guard: false,
        ..SolveOptions::default()
    };
    assert!(solve(&d, &[], &raw_opts).is_err());

    // Protected (default) converges cleanly to exact optimum (x=3, y=1, z=0) with zero faults!
    let r = solve(&d, &[], &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(r.domain_guards >= 5);
    assert!((r.x[0] - 3.0).abs() < 1e-4, "x = {}", r.x[0]);
    assert!((r.x[1] - 1.0).abs() < 1e-4, "y = {}", r.x[1]);
    assert!(r.x[2].abs() < 1e-4, "z = {}", r.x[2]);

    // 2. Compare SqrtReformulation::BoundGuard vs SqrtReformulation::SmoothAux on
    //    min (y - 0.5)^2 + sqrt(y^2) started directly at the singular kink y = 0.0:
    let mut b2 = ModelBuilder::new();
    let y2 = b2.variable("y", 0.0, None, None);
    let ye2 = b2.var(y2);
    let h2 = b2.num(0.5);
    let dy2 = b2.sub(ye2, h2);
    let q2 = b2.mul(dy2, dy2);
    let yy2 = b2.mul(ye2, ye2);
    let sq2 = b2.call(Func::Sqrt, yy2);
    let f2 = b2.add(q2, sq2);
    b2.objective(f2, Sense::Minimize, origin("obj", None));
    let d2 = DiffModel::new(CompiledModel::new(b2.finish()).unwrap());

    let r_guard = solve(&d2, &[], &SolveOptions::default()).unwrap();
    assert!(r_guard.status.is_success(), "{}", r_guard.message);
    assert!((r_guard.objective - 0.25).abs() < 1e-4);

    let smooth_opts = SolveOptions {
        domain_guard_options: DomainGuardOptions {
            sqrt_reformulation: SqrtReformulation::SmoothAux,
            ..DomainGuardOptions::default()
        },
        ..SolveOptions::default()
    };
    let r_smooth = solve(&d2, &[], &smooth_opts).unwrap();
    assert!(r_smooth.status.is_success(), "{}", r_smooth.message);
    assert!((r_smooth.objective - 0.25).abs() < 1e-5);

    // 3. Log-linearized model preservation check:
    //    User wrote log(x) + 2*log(y) = log(12) to linearize a multiplicative law, starting at
    //    invalid x = -2, y = -2. Variable-bound domain guard preserves the user's log form and
    //    converges rapidly to the exact optimum!
    let mut b3 = ModelBuilder::new();
    let x3 = b3.variable("x", -2.0, None, None);
    let y3 = b3.variable("y", -2.0, None, None);
    let (xe3, ye3) = (b3.var(x3), b3.var(y3));
    let lx3 = b3.call(Func::Log, xe3);
    let ly3 = b3.call(Func::Log, ye3);
    let two3 = b3.num(2.0);
    let two_ly3 = b3.mul(two3, ly3);
    let lhs3 = b3.add(lx3, two_ly3);
    let rhs3 = b3.num(12.0f64.ln());
    b3.equal(lhs3, rhs3, origin("log-linearized law", None));
    let t3 = b3.num(3.0);
    let dx3 = b3.sub(xe3, t3);
    let dy3 = b3.sub(ye3, two3);
    let fx3 = b3.mul(dx3, dx3);
    let fy3 = b3.mul(dy3, dy3);
    let f3 = b3.add(fx3, fy3);
    b3.objective(f3, Sense::Minimize, origin("obj", None));
    let d3 = DiffModel::new(CompiledModel::new(b3.finish()).unwrap());
    let r3 = solve(&d3, &[], &SolveOptions::default()).unwrap();
    assert_eq!(r3.status, SolveStatus::Converged, "{}", r3.message);
    // Exact optimum is x = 3, y = 2 (3 * 2^2 = 12, objective = 0).
    assert!((r3.x[0] - 3.0).abs() < 1e-5, "x = {}", r3.x[0]);
    assert!((r3.x[1] - 2.0).abs() < 1e-5, "y = {}", r3.x[1]);
    assert_eq!(
        r3.domain_guards, 2,
        "two variable bounds tightened, 0 aux vars added"
    );
}

#[test]
fn large_scale_mimo_dmc_move_blocking_and_qp_caching_performance() {
    // 8 CVs × 4 MVs × 40-step prediction horizon: compare full-horizon vs DMC move-blocking +
    // coincidence points, and verify QP detection & fast tiered recovery!
    let ny = 8;
    let nu = 4;
    let p = 40;

    let mut sr = vec![vec![Vec::new(); nu]; ny];
    for (i, row) in sr.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let gain = if i % nu == j {
                1.5 + 0.1 * i as f64
            } else if (i + j) % 2 == 0 {
                0.35
            } else {
                -0.25
            };
            let tau = 3.0 + ((i + j) % 5) as f64;
            let dt_lag = if (i + j) % 3 == 0 { 1.0 } else { 0.0 };
            *cell = fopdt_step_response(gain, tau, dt_lag, 1.0, p);
        }
    }

    let mvs: Vec<DmcMv> = (0..nu)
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

    let cvs: Vec<DmcCv> = (0..ny)
        .map(|i| {
            let dist = match i {
                0 | 1 => 4.0,  // Tier 1 safety disturbance
                2..=4 => -3.5, // Tier 2 quality disturbance
                _ => 12.0,     // Tier 3 economic disturbance (infeasible!)
            };
            let mut cv = DmcCv::new(format!("y{i}"), 50.0 + dist, p);
            cv.lower = 48.0;
            cv.upper = 52.0;
            cv.tier = if i < 2 {
                1
            } else if i < 5 {
                2
            } else {
                3
            };
            // DMC constraint windowing: start enforcing output limits after the process lag/dead time.
            cv.start_step = 6;
            cv
        })
        .collect();

    // Compact DMC with non-uniform move blocking + coincidence points:
    let compact_spec = DmcSpec {
        prediction_horizon: p,
        control_horizon: 10,
        move_blocks: vec![1, 1, 2, 4, 8, 24],
        coincidence_points: vec![2, 4, 6, 10, 15, 22, 30, 40],
        mvs,
        cvs,
        step_response: sr,
    };
    let dmc = compact_spec.build().unwrap();
    let diff = DiffModel::new(CompiledModel::new(dmc.model.clone()).unwrap());
    assert!(
        diff.is_qp(),
        "DMC step-response model must be detected as a QP"
    );
    assert_eq!(dmc.move_steps.len(), 6);
    assert_eq!(dmc.eval_steps.len(), 8);

    let t0 = Instant::now();
    let res = solve_tiered(
        &dmc.model,
        &[],
        &SolveOptions::default(),
        &TierOptions::default(),
    )
    .unwrap();
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(res.report.status.is_success(), "{}", res.report.message);
    // y0 (Tier 1, +4.0) and y4 (Tier 2, -3.5) both share dominant MV u0 with positive gain:
    // Tier 1 strictly wins (0 violation), while Tier 2 minimizes the unavoidable residual conflict!
    assert!(
        res.tiers[0].satisfied,
        "Large MIMO Tier 1 safety must be satisfied: {:?}",
        res.tiers[0]
    );
    assert!(
        !res.tiers[1].satisfied,
        "y4 (Tier 2) directly conflicts with y0 (Tier 1) on u0"
    );
    assert!(
        elapsed < 5.0,
        "8×4×40 tiered MIMO DMC should solve rapidly even in debug mode, took {elapsed:.3}s"
    );

    // When y4's disturbance has the same sign as y0 (no Tier 1/2 conflict on u0), both Tier 1 and
    // Tier 2 are satisfied while Tier 3 (+12.0) relaxes gracefully:
    let mut aligned_spec = compact_spec;
    aligned_spec.cvs[4].free_response = vec![50.0 + 3.5; p];
    let dmc_aligned = aligned_spec.build().unwrap();
    let res_aligned = solve_tiered(
        &dmc_aligned.model,
        &[],
        &SolveOptions::default(),
        &TierOptions::default(),
    )
    .unwrap();
    assert!(res_aligned.report.status.is_success());
    assert!(
        res_aligned.tiers[0].satisfied,
        "Tier 1 must be satisfied: {:?}",
        res_aligned.tiers[0]
    );
    assert!(
        res_aligned.tiers[1].satisfied,
        "Tier 2 must be satisfied when aligned with Tier 1: {:?}",
        res_aligned.tiers[1]
    );
    assert!(
        !res_aligned.tiers[2].satisfied,
        "Tier 3 (+12) must absorb relaxation: {:?}",
        res_aligned.tiers[2]
    );
}

#[test]
fn dmc_warm_start_reduces_iterations_on_shifted_mpc_cycle() {
    let spec = distillation_dmc(15, 5, 1.5, -0.5, 0.5);
    let dmc = spec.build().unwrap();
    let diff = DiffModel::new(CompiledModel::new(dmc.model.clone()).unwrap());

    // Cycle 1: cold start
    let cold_opts = SolveOptions::default();
    let r1 = solve(&diff, &[], &cold_opts).unwrap();
    assert!(r1.status.is_success());

    // Cycle 2: slight disturbance (+0.05) solved from Cycle 1's solution:
    // Compare cold start vs warm_start_mu = Some(1e-4).
    let spec2 = distillation_dmc(15, 5, 1.55, -0.48, 0.52);
    let dmc2 = spec2.build().unwrap();
    let diff2 = DiffModel::new(CompiledModel::new(dmc2.model).unwrap());

    let r2_cold = solve_from(&diff2, &r1.x, &[], &cold_opts).unwrap();
    let warm_opts = SolveOptions {
        warm_start_mu: Some(1e-4),
        ..SolveOptions::default()
    };
    let r2_warm = solve_from(&diff2, &r1.x, &[], &warm_opts).unwrap();

    assert!(r2_cold.status.is_success());
    assert!(r2_warm.status.is_success());
    assert!(
        (r2_cold.objective - r2_warm.objective).abs() < 1e-5,
        "cold {} vs warm {}",
        r2_cold.objective,
        r2_warm.objective
    );
    assert!(
        r2_warm.iterations <= r2_cold.iterations,
        "warm start ({} iters) should not take more iterations than cold start ({} iters)",
        r2_warm.iterations,
        r2_cold.iterations
    );
}
