//! Integration, KKT-verification, and convergence tests for explicit intermediates and
//! automatic explicit-equation-to-intermediate elimination (`EliminationOptions` / `REDUCE`).

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::origin;
use gekko_rs_core::model::{ControlSpec, DecisionKind, DecisionSpec, ParameterRole, Sense};
use gekko_rs_core::transcribe::transcribe;
use gekko_rs_core::{CompiledModel, EliminationOptions, Func, ModelBuilder};
use gekko_rs_solvers::{
    solve, HessianApproximation, HigherOrderGate, SolveOptions, SolveReport, SolveStatus,
    StepMethod, ThirdOrderSource,
};

/// Verify all full-space KKT conditions (primal feasibility, dual stationarity, complementarity)
/// of `report` directly against the original unreduced `DiffModel` `orig`.
fn assert_full_space_kkt(orig: &DiffModel, p: &[f64], report: &SolveReport, tol: f64) {
    assert!(
        report.status.is_success(),
        "expected success, got {:?}: {}",
        report.status,
        report.message
    );
    let m = orig.compiled().model();
    let nv = m.variables.len();
    let nc = m.constraints.len();
    assert_eq!(report.x.len(), nv);
    assert_eq!(report.lambda.len(), nc);
    assert_eq!(report.z_lower.len(), nv);
    assert_eq!(report.z_upper.len(), nv);

    let mut ws = orig.workspace();
    let mut grad = vec![0.0; nv];
    let mut c = vec![0.0; nc];
    let mut jac = vec![0.0; orig.jacobian_pattern().nnz()];
    orig.objective_gradient(&report.x, p, &mut ws, &mut grad)
        .unwrap();
    orig.jacobian_values(&report.x, p, &mut ws, &mut c, &mut jac)
        .unwrap();

    // 1. Primal feasibility (constraints and variable bounds).
    let mut inf_pr = 0.0_f64;
    for (r, con) in m.constraints.values().enumerate() {
        inf_pr = inf_pr.max(con.lower - c[r]).max(c[r] - con.upper);
    }
    for (i, var) in m.variables.values().enumerate() {
        inf_pr = inf_pr
            .max(var.lower - report.x[i])
            .max(report.x[i] - var.upper);
    }
    assert!(
        inf_pr <= tol,
        "full-space primal infeasibility too large: {inf_pr:.3e} > {tol:.3e}"
    );

    // 2. Dual stationarity: ∇f + Jᵀλ − z_L + z_U = 0.
    let pat = orig.jacobian_pattern();
    let mut stat = grad;
    for r in 0..nc {
        let lam = report.lambda[r];
        for k in pat.row_ptr[r]..pat.row_ptr[r + 1] {
            stat[pat.col_idx[k] as usize] += lam * jac[k];
        }
    }
    let mut inf_du = 0.0_f64;
    for (i, var) in m.variables.values().enumerate() {
        if var.lower == var.upper {
            continue;
        }
        let s = (stat[i] - report.z_lower[i] + report.z_upper[i]).abs();
        inf_du = inf_du.max(s);
    }
    let scale = 1.0
        + report
            .lambda
            .iter()
            .chain(&report.z_lower)
            .chain(&report.z_upper)
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(
        inf_du <= tol * scale,
        "full-space dual stationarity too large: {inf_du:.3e} (scale {scale:.3e})"
    );

    // 3. Bound complementarity: z_L * (x - x_L) = 0, z_U * (x_U - x) = 0.
    let mut comp = 0.0_f64;
    for (i, var) in m.variables.values().enumerate() {
        if var.lower.is_finite() && var.lower < var.upper {
            comp = comp.max((report.z_lower[i] * (report.x[i] - var.lower)).abs());
        }
        if var.upper.is_finite() && var.lower < var.upper {
            comp = comp.max((report.z_upper[i] * (var.upper - report.x[i])).abs());
        }
    }
    assert!(
        comp <= 10.0 * tol * scale,
        "full-space complementarity too large: {comp:.3e}"
    );
}

/// Build an Arrhenius CSTR steady-state optimization model in either:
/// - `explicit = true`: `k(T)` and `rate(k, Ca)` are declared as explicit intermediates;
/// - `explicit = false`: `k` and `rate` are implicit variables with equality constraints.
fn build_arrhenius_cstr(explicit: bool) -> gekko_rs_core::Model {
    let mut b = ModelBuilder::new();
    // Decision/state variables: T (K), Ca (mol/L), q (L/min)
    let t = b.variable("T", 340.0, Some(280.0), Some(450.0));
    let ca = b.variable("Ca", 0.5, Some(0.01), Some(2.0));
    let q = b.variable("q", 1.0, Some(0.2), Some(5.0));
    let (te, cae, qe) = (b.var(t), b.var(ca), b.var(q));

    // k = 2e5 * exp(-4200 / T)
    let k0 = b.num(2e5);
    let neg_er = b.num(-4200.0);
    let arg = b.div(neg_er, te);
    let exp_arg = b.call(Func::Exp, arg);
    let k_rhs = b.mul(k0, exp_arg);

    let k_expr = if explicit {
        let kid = b.intermediate("k", k_rhs);
        b.inter(kid)
    } else {
        let kv = b.variable("k", 1.0, None, None);
        let ke = b.var(kv);
        b.equal(ke, k_rhs, origin("arrhenius_k", None));
        ke
    };

    // Langmuir-Hinshelwood rate: r = k * Ca^2 / (1 + 1.5 * Ca)
    let ca2 = b.mul(cae, cae);
    let num = b.mul(k_expr, ca2);
    let one = b.num(1.0);
    let k_ads = b.num(1.5);
    let k_ca = b.mul(k_ads, cae);
    let den = b.add(one, k_ca);
    let r_rhs = b.div(num, den);

    let r_expr = if explicit {
        let rid = b.intermediate("rate", r_rhs);
        b.inter(rid)
    } else {
        let rv = b.variable("rate", 0.5, None, None);
        let re = b.var(rv);
        b.equal(re, r_rhs, origin("rate_law", None));
        re
    };

    // Mass balance: q * (Ca_in - Ca) - V * rate = 0  (Ca_in = 2.0, V = 10.0)
    let ca_in = b.num(2.0);
    let dca = b.sub(ca_in, cae);
    let inflow = b.mul(qe, dca);
    let vol = b.num(10.0);
    let rxn = b.mul(vol, r_expr);
    b.equal(inflow, rxn, origin("mass_balance", None));

    // Maximize net profit: product rate q*(Ca_in - Ca) minus heating penalty 0.0005*(T - 300)^2
    let t_ref = b.num(300.0);
    let dt = b.sub(te, t_ref);
    let dt2 = b.mul(dt, dt);
    let c_heat = b.num(5e-4);
    let heat_cost = b.mul(c_heat, dt2);
    let prod_val = b.mul(qe, dca);
    let profit = b.sub(prod_val, heat_cost);
    b.objective(profit, Sense::Maximize, origin("profit", None));

    b.finish()
}

#[test]
fn arrhenius_cstr_explicit_implicit_and_auto_eliminated_agree_and_satisfy_kkt() {
    let m_exp = build_arrhenius_cstr(true);
    let m_imp = build_arrhenius_cstr(false);
    assert_eq!(m_exp.variables.len(), 3);
    assert_eq!(m_exp.constraints.len(), 1);
    assert_eq!(m_exp.intermediates.len(), 2);
    assert_eq!(m_imp.variables.len(), 5);
    assert_eq!(m_imp.constraints.len(), 3);

    let d_exp = DiffModel::new(CompiledModel::new(m_exp).unwrap());
    let d_imp = DiffModel::new(CompiledModel::new(m_imp).unwrap());

    // 1. Explicit intermediate form: interval bounds on T ∈ [280, 450] prove exp(-4200/T) is
    //    safely inside (-300, 300), so zero redundant implicit domain guards are inserted!
    let r_exp = solve(&d_exp, &[], &SolveOptions::default()).unwrap();
    assert_full_space_kkt(&d_exp, &[], &r_exp, 1e-5);
    assert_eq!(r_exp.domain_guards, 0);
    assert_eq!(r_exp.intermediates.len(), 2);
    let t_star = r_exp.x[0];
    let ca_star = r_exp.x[1];
    let k_exact = 2e5 * (-4200.0 / t_star).exp();
    let r_exact = k_exact * ca_star * ca_star / (1.0 + 1.5 * ca_star);
    assert!((r_exp.intermediates[0] - k_exact).abs() <= 1e-12 * k_exact.max(1.0));
    assert!((r_exp.intermediates[1] - r_exact).abs() <= 1e-12 * r_exact.max(1.0));

    // 2. Full implicit form.
    let r_imp = solve(&d_imp, &[], &SolveOptions::default()).unwrap();
    assert_full_space_kkt(&d_imp, &[], &r_imp, 1e-5);

    // 3. Implicit form with automatic explicit-equation elimination (REDUCE = 3).
    let elim_opts = SolveOptions {
        elimination_options: EliminationOptions::enabled(),
        ..SolveOptions::default()
    };
    let r_auto = solve(&d_imp, &[], &elim_opts).unwrap();
    assert_eq!(r_auto.eliminated_intermediates, 2);
    assert_full_space_kkt(&d_imp, &[], &r_auto, 1e-5);

    // All three solutions must match to high precision.
    for i in 0..3 {
        assert!(
            (r_exp.x[i] - r_imp.x[i]).abs() <= 1e-5 * r_exp.x[i].abs().max(1.0),
            "x[{i}]: exp={} imp={}",
            r_exp.x[i],
            r_imp.x[i]
        );
        assert!(
            (r_auto.x[i] - r_imp.x[i]).abs() <= 1e-5 * r_imp.x[i].abs().max(1.0),
            "x[{i}]: auto={} imp={}",
            r_auto.x[i],
            r_imp.x[i]
        );
    }
    assert!((r_exp.objective - r_imp.objective).abs() <= 1e-6);
    assert!((r_auto.objective - r_imp.objective).abs() <= 1e-6);
    // Recovered eliminated variables match explicit intermediates.
    assert!((r_auto.x[3] - r_exp.intermediates[0]).abs() <= 1e-5 * k_exact.max(1.0));
    assert!((r_auto.x[4] - r_exp.intermediates[1]).abs() <= 1e-5 * r_exact.max(1.0));
    // Recovered full-space Lagrange multipliers match implicit solve multipliers!
    for r in 0..3 {
        assert!(
            (r_auto.lambda[r] - r_imp.lambda[r]).abs() <= 1e-4 * r_imp.lambda[r].abs().max(1.0),
            "lambda[{r}]: auto={} imp={}",
            r_auto.lambda[r],
            r_imp.lambda[r]
        );
    }
}

#[test]
fn five_deep_nonlinear_chain_elimination_recovers_exact_full_space_kkt_multipliers() {
    // 5 chained explicit nonlinear equations declared in scrambled order:
    //   w0 = exp(0.3 * x0 - 0.2 * x1)
    //   w1 = sin(w0) + x1^2
    //   2 * w2 + w0 / 3 = 2 * w1
    //   w3 = log(w2^2 + 2.0)
    //   w4 = w3 * w1 + x0
    // Subject to nonlinear inequality w4 >= 2.5, x0 in [0.1, 3.0], x1 in [0.1, 3.0].
    let mut b = ModelBuilder::new();
    let x0 = b.variable("x0", 1.0, Some(0.1), Some(3.0));
    let x1 = b.variable("x1", 1.0, Some(0.1), Some(3.0));
    let w0 = b.variable("w0", 1.0, None, None);
    let w1 = b.variable("w1", 1.0, None, None);
    let w2 = b.variable("w2", 1.0, None, None);
    let w3 = b.variable("w3", 1.0, None, None);
    let w4 = b.variable("w4", 2.0, None, None);
    let (e0, e1) = (b.var(x0), b.var(x1));
    let (ew0, ew1, ew2, ew3, ew4) = (b.var(w0), b.var(w1), b.var(w2), b.var(w3), b.var(w4));

    // Also include a user-declared intermediate to verify prefix preservation.
    let u_sum = b.add(e0, e1);
    let _user_inter = b.intermediate("user_sum", u_sum);

    // Scramble equation declaration order to exercise multi-pass topological recovery!
    // w4 = w3 * w1 + x0
    let w3w1 = b.mul(ew3, ew1);
    let r4 = b.add(w3w1, e0);
    b.equal(ew4, r4, origin("def_w4", None));

    // w3 = log(w2^2 + 2.0)
    let w2_sq = b.mul(ew2, ew2);
    let two = b.num(2.0);
    let w2_p2 = b.add(w2_sq, two);
    let r3 = b.call(Func::Log, w2_p2);
    b.equal(ew3, r3, origin("def_w3", None));

    // 2 * w2 + w0 / 3 = 2 * w1
    let two_w2 = b.mul(two, ew2);
    let three = b.num(3.0);
    let w0_d3 = b.div(ew0, three);
    let lhs2 = b.add(two_w2, w0_d3);
    let rhs2 = b.mul(two, ew1);
    b.equal(lhs2, rhs2, origin("def_w2", None));

    // w1 = sin(w0) + x1^2
    let sw0 = b.call(Func::Sin, ew0);
    let x1_sq = b.mul(e1, e1);
    let r1 = b.add(sw0, x1_sq);
    b.equal(ew1, r1, origin("def_w1", None));

    // w0 = exp(0.3 * x0 - 0.2 * x1)
    let c03 = b.num(0.3);
    let c02 = b.num(0.2);
    let t0 = b.mul(c03, e0);
    let t1 = b.mul(c02, e1);
    let exp_in = b.sub(t0, t1);
    let r0 = b.call(Func::Exp, exp_in);
    b.equal(ew0, r0, origin("def_w0", None));

    // Nonlinear constraint: w4 >= 2.5
    let target = b.num(2.5);
    b.greater_equal(ew4, target, origin("ineq_w4", None));

    // Objective: minimize (x0 - 0.5)^2 + (x1 - 0.8)^2 + 0.1 * w3^2
    let h05 = b.num(0.5);
    let h08 = b.num(0.8);
    let d0 = b.sub(e0, h05);
    let d1 = b.sub(e1, h08);
    let d0_sq = b.mul(d0, d0);
    let d1_sq = b.mul(d1, d1);
    let w3_sq = b.mul(ew3, ew3);
    let c01 = b.num(0.1);
    let w3_term = b.mul(c01, w3_sq);
    let f01 = b.add(d0_sq, d1_sq);
    let obj = b.add(f01, w3_term);
    b.objective(obj, Sense::Minimize, origin("obj", None));

    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());

    let r_full = solve(&d, &[], &SolveOptions::default()).unwrap();
    assert_full_space_kkt(&d, &[], &r_full, 1e-5);

    let r_elim = solve(
        &d,
        &[],
        &SolveOptions {
            elimination_options: EliminationOptions::with_passes(6),
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(r_elim.eliminated_intermediates, 5);
    assert_full_space_kkt(&d, &[], &r_elim, 1e-5);

    // Original user intermediate prefix preserved cleanly.
    assert_eq!(r_elim.intermediates.len(), 1);
    assert!((r_elim.intermediates[0] - (r_elim.x[0] + r_elim.x[1])).abs() < 1e-12);

    // Every primal variable and every dual multiplier matches the full-space solve.
    for i in 0..7 {
        assert!(
            (r_elim.x[i] - r_full.x[i]).abs() <= 1e-5 * r_full.x[i].abs().max(1.0),
            "x[{i}]: elim={} full={}",
            r_elim.x[i],
            r_full.x[i]
        );
    }
    for r in 0..6 {
        assert!(
            (r_elim.lambda[r] - r_full.lambda[r]).abs() <= 1e-4 * r_full.lambda[r].abs().max(1.0),
            "lambda[{r}]: elim={} full={}",
            r_elim.lambda[r],
            r_full.lambda[r]
        );
    }
}

#[test]
fn intermediates_converge_across_all_step_methods_and_hessian_approximations() {
    let m = build_arrhenius_cstr(true);
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    let reference = solve(&d, &[], &SolveOptions::default()).unwrap();
    assert_eq!(reference.status, SolveStatus::Converged);

    let configs: &[(&str, StepMethod, ThirdOrderSource, HessianApproximation)] = &[
        (
            "newton/exact",
            StepMethod::Newton,
            ThirdOrderSource::Exact,
            HessianApproximation::Exact,
        ),
        (
            "chebyshev/exact",
            StepMethod::Chebyshev,
            ThirdOrderSource::Exact,
            HessianApproximation::Exact,
        ),
        (
            "halley/exact",
            StepMethod::Halley,
            ThirdOrderSource::Exact,
            HessianApproximation::Exact,
        ),
        (
            "halley-shamanskii/exact",
            StepMethod::HalleyShamanskii,
            ThirdOrderSource::Exact,
            HessianApproximation::Exact,
        ),
        (
            "halley/hosu",
            StepMethod::Halley,
            ThirdOrderSource::hosu(),
            HessianApproximation::Exact,
        ),
        (
            "full-halley/exact",
            StepMethod::FullHalley,
            ThirdOrderSource::Exact,
            HessianApproximation::Exact,
        ),
        (
            "newton/bfgs",
            StepMethod::Newton,
            ThirdOrderSource::Exact,
            HessianApproximation::Bfgs,
        ),
        (
            "halley/schnabel-frank+lbfgs",
            StepMethod::Halley,
            ThirdOrderSource::schnabel_frank(),
            HessianApproximation::LimitedMemory { history: 8 },
        ),
    ];

    for &(label, step_method, third_order, hessian_approximation) in configs {
        let opts = SolveOptions {
            step_method,
            third_order,
            hessian_approximation,
            higher_order_gate: HigherOrderGate::Adaptive,
            ..SolveOptions::default()
        };
        let r = solve(&d, &[], &opts).unwrap();
        assert!(
            r.status.is_success(),
            "{label} failed: {:?} ({})",
            r.status,
            r.message
        );
        assert!(
            (r.objective - reference.objective).abs() <= 1e-5,
            "{label}: obj={} ref={}",
            r.objective,
            reference.objective
        );
        assert_eq!(r.intermediates.len(), 2);
        assert!(
            (r.intermediates[0] - reference.intermediates[0]).abs() <= 1e-4,
            "{label}: intermediate k mismatch"
        );
    }
}

#[test]
fn dynamic_collocation_with_nonlinear_and_derivative_intermediates() {
    // Dynamic MPC on x' = -k(u) * x + u, where k(u) = 0.5 + 0.3 * exp(-u) is a nonlinear
    // intermediate and rate = x.dt() is an intermediate referencing a time derivative!
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let u = b.parameter("u", 0.0, Some(0.0), Some(2.0));
    b.set_parameter_role(
        u,
        ParameterRole::Decision(DecisionSpec {
            kind: DecisionKind::Piecewise,
            step: 1,
            move_cost: 0.01,
            move_cost_slope: 0.0,
            move_norm: 2,
            max_up: f64::INFINITY,
            max_down: f64::INFINITY,
            cost: 0.0,
            linear: false,
            control_horizon: None,
            target: None,
            target_weight: 0.0,
        }),
    );
    b.set_control(
        x,
        ControlSpec {
            norm: 2,
            sp: 1.0,
            sphi: f64::INFINITY,
            splo: f64::NEG_INFINITY,
            wsp: 10.0,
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

    let (xe, ue, dxdt) = (b.var(x), b.param(u), b.deriv(x));
    let neg_u = b.neg(ue);
    let exp_nu = b.call(Func::Exp, neg_u);
    let c03 = b.num(0.3);
    let c05 = b.num(0.5);
    let t03 = b.mul(c03, exp_nu);
    let k_expr = b.add(c05, t03);
    let k_id = b.intermediate("k_eff", k_expr);
    let rate_id = b.intermediate("dx_dt", dxdt);

    let kx = b.mul(b.inter(k_id), xe);
    let rhs = b.sub(ue, kx);
    b.equal(b.inter(rate_id), rhs, origin("ode", None));

    let dyn_model = b.finish();
    let time: Vec<f64> = (0..=10).map(|i| i as f64 * 0.5).collect();
    let tr = transcribe(&dyn_model, &time, 3).unwrap();
    let p0 = tr.model.parameter_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(tr.model).unwrap());
    let r = solve(&d, &p0, &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    // 2 intermediates × 11 grid points = 22 intermediate values reported in SolveReport.
    assert_eq!(r.intermediates.len(), 22);
    assert_eq!(tr.intermediates.len(), 2);
    assert_eq!(tr.intermediates[0].len(), 11);
    for k in 0..11 {
        let u_val = r.x[tr.decisions[0].as_ref().unwrap()[k].index()];
        let k_expected = 0.5 + 0.3 * (-u_val).exp();
        let k_got = r.intermediates[tr.intermediates[0][k].index()];
        assert!(
            (k_got - k_expected).abs() < 1e-10,
            "grid[{k}]: k_got={k_got}, k_expected={k_expected}"
        );
    }
}

#[test]
fn multi_stage_nonlinear_reactor_cascade_explicit_vs_implicit_vs_auto_eliminated() {
    // 10-stage coupled Arrhenius reactor cascade: each stage has temperature T_s, concentration
    // C_s, and two nonlinear algebraic definitions (k_s = 1e4 * exp(-3500 / T_s) and
    // r_s = k_s * C_s^2 / (1 + 2 * C_s)), giving 20 nonlinear intermediates.
    let build = |explicit: bool| {
        let n_stages = 10;
        let mut b = ModelBuilder::new();
        let mut ts = Vec::with_capacity(n_stages);
        let mut cs = Vec::with_capacity(n_stages);
        for s in 0..n_stages {
            ts.push(b.variable(format!("T_{s}"), 330.0, Some(290.0), Some(420.0)));
            cs.push(b.variable(format!("C_{s}"), 0.8, Some(0.01), Some(2.0)));
        }
        let mut c_prev = b.num(2.0);
        let mut obj_acc = b.num(0.0);
        for s in 0..n_stages {
            let te = b.var(ts[s]);
            let ce = b.var(cs[s]);

            // k_s = 1e4 * exp(-3500 / T_s)
            let k0 = b.num(1e4);
            let neg_er = b.num(-3500.0);
            let div_t = b.div(neg_er, te);
            let ex = b.call(Func::Exp, div_t);
            let k_rhs = b.mul(k0, ex);
            let k_expr = if explicit {
                let id = b.intermediate(format!("k_{s}"), k_rhs);
                b.inter(id)
            } else {
                let v = b.variable(format!("k_{s}"), 0.25, None, None);
                let ve = b.var(v);
                b.equal(ve, k_rhs, origin(format!("def_k_{s}"), None));
                ve
            };

            // r_s = k_s * C_s^2 / (1 + 2 * C_s)
            let c2 = b.mul(ce, ce);
            let num = b.mul(k_expr, c2);
            let one = b.num(1.0);
            let two = b.num(2.0);
            let two_c = b.mul(two, ce);
            let den = b.add(one, two_c);
            let r_rhs = b.div(num, den);
            let r_expr = if explicit {
                let id = b.intermediate(format!("r_{s}"), r_rhs);
                b.inter(id)
            } else {
                let v = b.variable(format!("r_{s}"), 0.1, None, None);
                let ve = b.var(v);
                b.equal(ve, r_rhs, origin(format!("def_r_{s}"), None));
                ve
            };

            // Stage mass balance: C_prev - C_s - 0.5 * r_s = 0
            let half = b.num(0.5);
            let rxn = b.mul(half, r_expr);
            let diff = b.sub(c_prev, ce);
            b.equal(diff, rxn, origin(format!("mb_{s}"), None));
            c_prev = ce;

            // Heating cost per stage: 1e-4 * (T_s - 300)^2
            let tref = b.num(300.0);
            let dt = b.sub(te, tref);
            let dt2 = b.mul(dt, dt);
            let w_heat = b.num(1e-4);
            let cost = b.mul(w_heat, dt2);
            obj_acc = b.add(obj_acc, cost);
        }
        // Final product yield penalty: minimize C_last + heating_cost
        let obj = b.add(c_prev, obj_acc);
        b.objective(obj, Sense::Minimize, origin("obj", None));
        b.finish()
    };

    let m_exp = build(true);
    let m_imp = build(false);
    assert_eq!((m_exp.variables.len(), m_exp.constraints.len()), (20, 10));
    assert_eq!((m_imp.variables.len(), m_imp.constraints.len()), (40, 30));

    let d_exp = DiffModel::new(CompiledModel::new(m_exp).unwrap());
    let d_imp = DiffModel::new(CompiledModel::new(m_imp).unwrap());

    let r_exp = solve(&d_exp, &[], &SolveOptions::default()).unwrap();
    let r_imp = solve(&d_imp, &[], &SolveOptions::default()).unwrap();
    let r_auto = solve(
        &d_imp,
        &[],
        &SolveOptions {
            elimination_options: EliminationOptions::enabled(),
            ..SolveOptions::default()
        },
    )
    .unwrap();

    assert_full_space_kkt(&d_exp, &[], &r_exp, 1e-5);
    assert_full_space_kkt(&d_imp, &[], &r_imp, 1e-5);
    assert_full_space_kkt(&d_imp, &[], &r_auto, 1e-5);
    assert_eq!(r_auto.eliminated_intermediates, 20);
    assert_eq!(r_exp.domain_guards, 0);
    assert!((r_exp.objective - r_imp.objective).abs() < 1e-6);
    assert!((r_auto.objective - r_imp.objective).abs() < 1e-6);

    eprintln!(
        "10-stage cascade: explicit (n=20,m=10) iters={} t={:.3}ms | implicit (n=40,m=30) iters={} t={:.3}ms | auto-REDUCE (elim=20) iters={} t={:.3}ms",
        r_exp.iterations,
        r_exp.solve_time * 1e3,
        r_imp.iterations,
        r_imp.solve_time * 1e3,
        r_auto.iterations,
        r_auto.solve_time * 1e3,
    );
}

#[test]
fn large_100_stage_reactor_cascade_explicit_vs_implicit_and_poor_initial_guess() {
    // 100-stage Arrhenius cascade (200 intermediates, KKT size 300 explicit vs 700 implicit)
    // started far from equilibrium to stress nonlinear intermediate behavior.
    let build = |explicit: bool| {
        let n_stages = 100;
        let mut b = ModelBuilder::new();
        let mut ts = Vec::with_capacity(n_stages);
        let mut cs = Vec::with_capacity(n_stages);
        for s in 0..n_stages {
            ts.push(b.variable(format!("T_{s}"), 320.0, Some(290.0), Some(420.0)));
            cs.push(b.variable(format!("C_{s}"), 1.5, Some(0.01), Some(2.0)));
        }
        let mut c_prev = b.num(2.0);
        let mut obj_acc = b.num(0.0);
        for s in 0..n_stages {
            let te = b.var(ts[s]);
            let ce = b.var(cs[s]);

            let k0 = b.num(1e4);
            let neg_er = b.num(-3800.0);
            let div_t = b.div(neg_er, te);
            let ex = b.call(Func::Exp, div_t);
            let k_rhs = b.mul(k0, ex);
            let k_expr = if explicit {
                let id = b.intermediate(format!("k_{s}"), k_rhs);
                b.inter(id)
            } else {
                // Intentionally poor initial guess for implicit k (far off manifold)
                let v = b.variable(format!("k_{s}"), 10.0, None, None);
                let ve = b.var(v);
                b.equal(ve, k_rhs, origin(format!("def_k_{s}"), None));
                ve
            };

            let c2 = b.mul(ce, ce);
            let num = b.mul(k_expr, c2);
            let one = b.num(1.0);
            let two = b.num(2.0);
            let two_c = b.mul(two, ce);
            let den = b.add(one, two_c);
            let r_rhs = b.div(num, den);
            let r_expr = if explicit {
                let id = b.intermediate(format!("r_{s}"), r_rhs);
                b.inter(id)
            } else {
                let v = b.variable(format!("r_{s}"), 5.0, None, None);
                let ve = b.var(v);
                b.equal(ve, r_rhs, origin(format!("def_r_{s}"), None));
                ve
            };

            let dt_step = b.num(0.1);
            let rxn = b.mul(dt_step, r_expr);
            let diff = b.sub(c_prev, ce);
            b.equal(diff, rxn, origin(format!("mb_{s}"), None));
            c_prev = ce;

            let tref = b.num(300.0);
            let dt = b.sub(te, tref);
            let dt2 = b.mul(dt, dt);
            let w_heat = b.num(1e-5);
            let cost = b.mul(w_heat, dt2);
            obj_acc = b.add(obj_acc, cost);
        }
        let obj = b.add(c_prev, obj_acc);
        b.objective(obj, Sense::Minimize, origin("obj", None));
        b.finish()
    };

    let d_exp = DiffModel::new(CompiledModel::new(build(true)).unwrap());
    let d_imp = DiffModel::new(CompiledModel::new(build(false)).unwrap());

    let r_exp = solve(&d_exp, &[], &SolveOptions::default()).unwrap();
    let r_imp = solve(&d_imp, &[], &SolveOptions::default()).unwrap();
    let r_auto = solve(
        &d_imp,
        &[],
        &SolveOptions {
            elimination_options: EliminationOptions::enabled(),
            ..SolveOptions::default()
        },
    )
    .unwrap();

    assert_full_space_kkt(&d_exp, &[], &r_exp, 1e-5);
    assert_full_space_kkt(&d_imp, &[], &r_imp, 1e-5);
    assert_full_space_kkt(&d_imp, &[], &r_auto, 1e-5);
    assert_eq!(r_auto.eliminated_intermediates, 200);
    assert!((r_exp.objective - r_imp.objective).abs() < 1e-5);
    assert!((r_auto.objective - r_imp.objective).abs() < 1e-5);

    eprintln!(
        "100-stage cascade: explicit (n=200,m=100,KKT=300) iters={} t={:.3}ms | implicit (n=400,m=300,KKT=700) iters={} t={:.3}ms | auto-REDUCE (elim=200) iters={} t={:.3}ms",
        r_exp.iterations,
        r_exp.solve_time * 1e3,
        r_imp.iterations,
        r_imp.solve_time * 1e3,
        r_auto.iterations,
        r_auto.solve_time * 1e3,
    );
}
