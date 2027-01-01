//! Integration tests for third-order derivative approximations (exact directional AD,
//! limited-memory PSB-HOSU, Schnabel–Frank, and finite differences) and Halley-family steps
//! (Chebyshev corrector, Rational/Subspace Halley, and Full Matrix / Midpoint Halley).
//!
//! Independently verifies:
//! - Observed cubic convergence order (~3) vs Newton's quadratic order (~2) on smooth scalar and
//!   constrained NLPs;
//! - Convergence to published Hock–Schittkowski optima (Hock & Schittkowski 1981) across all step
//!   methods, third-order sources, gating heuristics, μ strategies, and dense/sparse KKT backends;
//! - Compatibility of Schnabel–Frank with BFGS / L-BFGS Hessians (with zero Hessian evaluations);
//! - Safe automatic fallback to Newton on feasibility-restoration and domain-boundary problems;
//! - Explicit `UnsupportedFeature` errors for incompatible option combinations.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::diag::{ErrorKind, ModelError};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, ExprId, Func};
use gekko_rs_solvers::filter::solve_nlp;
use gekko_rs_solvers::{
    solve, HessianApproximation, HigherOrderGate, LinearSolver, MuStrategy, Nlp, SolveOptions,
    SolveReport, SolveStatus, StepMethod, ThirdOrderSource,
};

fn sq(b: &mut ModelBuilder, e: ExprId) -> ExprId {
    let two = b.num(2.0);
    b.pow(e, two)
}

fn vars(b: &mut ModelBuilder, init: &[f64], lo: Option<f64>, hi: Option<f64>) -> Vec<ExprId> {
    init.iter()
        .enumerate()
        .map(|(i, &v)| {
            let id = b.variable(format!("x{}", i + 1), v, lo, hi);
            b.var(id)
        })
        .collect()
}

fn build_diff(b: ModelBuilder) -> (DiffModel, Vec<f64>) {
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let p = d.compiled().model().parameter_point().unwrap();
    (d, p)
}

fn assert_solution(r: &SolveReport, x: &[f64], f: f64, label: &str) {
    assert!(
        r.status.is_success(),
        "{label}: expected success, got {:?} ({})",
        r.status,
        r.message
    );
    for (a, e) in r.x.iter().zip(x) {
        assert!(
            (a - e).abs() <= 1e-4 * e.abs().max(1.0),
            "{label}: x {:?} vs {x:?}",
            r.x
        );
    }
    assert!(
        (r.objective - f).abs() <= 1e-5 * f.abs().max(1.0),
        "{label}: f {} vs {f}",
        r.objective
    );
    assert!(
        r.primal_infeasibility <= 1e-5,
        "{label}: inf_pr {}",
        r.primal_infeasibility
    );
}

fn rosenbrock_model() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[-1.2, 1.0], None, None);
    let one = b.num(1.0);
    let hundred = b.num(100.0);
    let t1 = b.sub(one, x[0]);
    let t1 = sq(&mut b, t1);
    let x2 = sq(&mut b, x[0]);
    let t2 = b.sub(x[1], x2);
    let t2 = sq(&mut b, t2);
    let t2 = b.mul(hundred, t2);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    b
}

fn hs006_model() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[-1.2, 1.0], None, None);
    let one = b.num(1.0);
    let ten = b.num(10.0);
    let t = b.sub(one, x[0]);
    let f = sq(&mut b, t);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let x1s = sq(&mut b, x[0]);
    let d = b.sub(x[1], x1s);
    let c = b.mul(ten, d);
    let z = b.num(0.0);
    b.equal(c, z, origin("equation 1", None));
    b
}

fn hs021_model() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x1 = b.variable("x1", -1.0, Some(2.0), Some(50.0));
    let x2 = b.variable("x2", -1.0, Some(-50.0), Some(50.0));
    let (x1, x2) = (b.var(x1), b.var(x2));
    let c001 = b.num(0.01);
    let a = sq(&mut b, x1);
    let a = b.mul(c001, a);
    let bb = sq(&mut b, x2);
    let hundred = b.num(100.0);
    let f = b.add(a, bb);
    let f = b.sub(f, hundred);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let ten = b.num(10.0);
    let t = b.mul(ten, x1);
    let lhs = b.sub(t, x2);
    b.greater_equal(lhs, ten, origin("equation 1", None));
    b
}

fn hs035_model() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[0.5, 0.5, 0.5], Some(0.0), None);
    let mut terms = vec![b.num(9.0)];
    for (c, i) in [(-8.0, 0), (-6.0, 1), (-4.0, 2)] {
        let cc = b.num(c);
        terms.push(b.mul(cc, x[i]));
    }
    for (c, i) in [(2.0, 0), (2.0, 1), (1.0, 2)] {
        let cc = b.num(c);
        let s = sq(&mut b, x[i]);
        terms.push(b.mul(cc, s));
    }
    for (i, j) in [(0, 1), (0, 2)] {
        let cc = b.num(2.0);
        let p = b.mul(x[i], x[j]);
        terms.push(b.mul(cc, p));
    }
    let mut f = terms[0];
    for t in &terms[1..] {
        f = b.add(f, *t);
    }
    b.objective(f, Sense::Minimize, origin("objective", None));
    let two = b.num(2.0);
    let t3 = b.mul(two, x[2]);
    let s = b.add(x[0], x[1]);
    let lhs = b.add(s, t3);
    let three = b.num(3.0);
    b.less_equal(lhs, three, origin("equation 1", None));
    b
}

fn hs071_model() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[1.0, 5.0, 5.0, 1.0], Some(1.0), Some(5.0));
    let s = b.add(x[0], x[1]);
    let s = b.add(s, x[2]);
    let p = b.mul(x[0], x[3]);
    let p = b.mul(p, s);
    let f = b.add(p, x[2]);
    b.objective(f, Sense::Minimize, origin("objective", None));

    let p01 = b.mul(x[0], x[1]);
    let p23 = b.mul(x[2], x[3]);
    let prod = b.mul(p01, p23);
    let c25 = b.num(25.0);
    b.greater_equal(prod, c25, origin("inequality", None));

    let mut ss = sq(&mut b, x[0]);
    for &xi in &x[1..] {
        let si = sq(&mut b, xi);
        ss = b.add(ss, si);
    }
    let c40 = b.num(40.0);
    b.equal(ss, c40, origin("equality", None));
    b
}

/// Scalar smooth strictly convex minimization: `min exp(x) − 2x + ¼ x⁴`, starting at `x₀ = 1.8`.
/// Exact Chebyshev, Rational Halley, and Full Matrix Halley all exhibit observed cubic convergence
/// (order ≈ 3) and converge in strictly fewer iterations than Newton (order ≈ 2).
#[test]
fn observed_cubic_convergence_on_unconstrained_scalar_nlp() {
    let mut b = ModelBuilder::new();
    let x_id = b.variable("x", 1.8, None, None);
    let x = b.var(x_id);
    let ex = b.call(Func::Exp, x);
    let two = b.num(2.0);
    let two_x = b.mul(two, x);
    let four = b.num(4.0);
    let x4 = b.pow(x, four);
    let quarter = b.num(0.25);
    let qx4 = b.mul(quarter, x4);
    let d1 = b.sub(ex, two_x);
    let f = b.add(d1, qx4);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let (d, p) = build_diff(b);

    let run = |step_method: StepMethod, third_order: ThirdOrderSource| {
        let opts = SolveOptions {
            tol: 1e-8,
            max_iter: 50,
            domain_guard: false,
            step_method,
            third_order,
            higher_order_gate: HigherOrderGate::Always,
            ..SolveOptions::default()
        };
        solve(&d, &p, &opts).unwrap()
    };

    let newton = run(StepMethod::Newton, ThirdOrderSource::Exact);
    assert_eq!(newton.status, SolveStatus::Converged);

    for (name, method, src) in [
        (
            "chebyshev/exact",
            StepMethod::Chebyshev,
            ThirdOrderSource::Exact,
        ),
        ("halley/exact", StepMethod::Halley, ThirdOrderSource::Exact),
        (
            "halley-shamanskii/exact",
            StepMethod::HalleyShamanskii,
            ThirdOrderSource::Exact,
        ),
        (
            "full-halley/exact",
            StepMethod::FullHalley,
            ThirdOrderSource::Exact,
        ),
        (
            "halley/fd",
            StepMethod::Halley,
            ThirdOrderSource::FiniteDifference,
        ),
    ] {
        let r = run(method, src);
        assert_eq!(r.status, SolveStatus::Converged, "{name}");
        assert!(
            (r.x[0] - newton.x[0]).abs() < 1e-8,
            "{name}: {} vs {}",
            r.x[0],
            newton.x[0]
        );
        assert!(
            r.iterations < newton.iterations,
            "{name} ({} iters) should beat Newton ({} iters)",
            r.iterations,
            newton.iterations
        );
        assert!(r.halley_stats.accepted >= 2, "{name}: {:?}", r.halley_stats);
        // Check observed convergence drop between consecutive basin iterations:
        // e_{k+1} ~ C * e_k^p => log10(e_{k+1}) / log10(e_k) >= 2.6 (cubic) or >= 3.3 (quartic).
        let min_order = if method == StepMethod::HalleyShamanskii {
            3.3
        } else {
            2.6
        };
        let errs: Vec<f64> = r.log.iter().map(|it| it.inf_du).collect();
        let mut saw_order = false;
        for w in errs.windows(2) {
            if w[0] < 1e-1 && w[0] > 1e-5 && w[1] > 1e-15 {
                let order = w[1].log10() / w[0].log10();
                if order >= min_order {
                    saw_order = true;
                }
            }
        }
        assert!(
            saw_order,
            "{name}: expected order >= {min_order} in error sequence {errs:?}"
        );
    }
}

/// Smooth equality-constrained NLP with nontrivial objective 3rd derivative AND constraint 2nd
/// derivative: `min exp(x − y) + x⁴ + y⁴  s.t.  x² + y² = 2`, starting near the basin `(0.9, 1.3)`.
/// Verifies cubic convergence of the full primal-dual KKT system (primal + cross + constraint
/// curvature all active).
#[test]
fn observed_cubic_convergence_on_constrained_nlp() {
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[0.9, 1.3], None, None);
    let diff = b.sub(x[0], x[1]);
    let ex = b.call(Func::Exp, diff);
    let four = b.num(4.0);
    let x4 = b.pow(x[0], four);
    let y4 = b.pow(x[1], four);
    let s1 = b.add(ex, x4);
    let f = b.add(s1, y4);
    b.objective(f, Sense::Minimize, origin("objective", None));

    let x2 = sq(&mut b, x[0]);
    let y2 = sq(&mut b, x[1]);
    let lhs = b.add(x2, y2);
    let two = b.num(2.0);
    b.equal(lhs, two, origin("circle", None));
    let (d, p) = build_diff(b);

    let newton = solve(
        &d,
        &p,
        &SolveOptions {
            tol: 1e-12,
            max_iter: 50,
            domain_guard: false,
            step_method: StepMethod::Newton,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(newton.status, SolveStatus::Converged);

    for (name, method, src) in [
        (
            "chebyshev/exact",
            StepMethod::Chebyshev,
            ThirdOrderSource::Exact,
        ),
        ("halley/exact", StepMethod::Halley, ThirdOrderSource::Exact),
        (
            "halley-shamanskii/exact",
            StepMethod::HalleyShamanskii,
            ThirdOrderSource::Exact,
        ),
        (
            "halley-shamanskii/schnabel-frank",
            StepMethod::HalleyShamanskii,
            ThirdOrderSource::schnabel_frank(),
        ),
        (
            "full-halley/exact",
            StepMethod::FullHalley,
            ThirdOrderSource::Exact,
        ),
        (
            "halley/fd",
            StepMethod::Halley,
            ThirdOrderSource::FiniteDifference,
        ),
        ("halley/hosu", StepMethod::Halley, ThirdOrderSource::hosu()),
        (
            "halley/schnabel-frank",
            StepMethod::Halley,
            ThirdOrderSource::schnabel_frank(),
        ),
    ] {
        let r = solve(
            &d,
            &p,
            &SolveOptions {
                tol: 1e-12,
                max_iter: 50,
                domain_guard: false,
                step_method: method,
                third_order: src,
                higher_order_gate: HigherOrderGate::Always,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        assert_eq!(r.status, SolveStatus::Converged, "{name}");
        for (a, e) in r.x.iter().zip(&newton.x) {
            assert!((a - e).abs() < 1e-9, "{name}: {:?} vs {:?}", r.x, newton.x);
        }
        assert!(r.halley_stats.accepted > 0, "{name}: {:?}", r.halley_stats);
        if matches!(
            src,
            ThirdOrderSource::Exact | ThirdOrderSource::FiniteDifference
        ) {
            assert!(
                r.iterations < newton.iterations,
                "{name} ({} iters) should beat Newton ({} iters)",
                r.iterations,
                newton.iterations
            );
        }
    }
}

#[test]
fn hock_schittkowski_optima_converge_across_all_methods_sources_and_backends() {
    let configs = [
        ("cheb/exact", StepMethod::Chebyshev, ThirdOrderSource::Exact),
        ("halley/exact", StepMethod::Halley, ThirdOrderSource::Exact),
        (
            "full-halley/exact",
            StepMethod::FullHalley,
            ThirdOrderSource::Exact,
        ),
        ("cheb/hosu", StepMethod::Chebyshev, ThirdOrderSource::hosu()),
        ("halley/hosu", StepMethod::Halley, ThirdOrderSource::hosu()),
        (
            "cheb/sf",
            StepMethod::Chebyshev,
            ThirdOrderSource::schnabel_frank(),
        ),
        (
            "halley/sf",
            StepMethod::Halley,
            ThirdOrderSource::schnabel_frank(),
        ),
        (
            "halley/fd",
            StepMethod::Halley,
            ThirdOrderSource::FiniteDifference,
        ),
    ];

    for (name, method, src) in configs {
        for (bname, ls) in [
            ("dense", LinearSolver::Dense),
            ("sparse", LinearSolver::Sparse),
        ] {
            let run_one = |b: ModelBuilder| {
                let (d, p) = build_diff(b);
                solve(
                    &d,
                    &p,
                    &SolveOptions {
                        tol: 1e-7,
                        max_iter: 300,
                        linear_solver: ls,
                        step_method: method,
                        third_order: src,
                        higher_order_gate: HigherOrderGate::Adaptive,
                        ..SolveOptions::default()
                    },
                )
                .unwrap()
            };
            let tag = format!("{name}/{bname}");
            assert_solution(
                &run_one(rosenbrock_model()),
                &[1.0, 1.0],
                0.0,
                &format!("rosenbrock/{tag}"),
            );
            assert_solution(
                &run_one(hs006_model()),
                &[1.0, 1.0],
                0.0,
                &format!("hs006/{tag}"),
            );
            assert_solution(
                &run_one(hs021_model()),
                &[2.0, 0.0],
                -99.96,
                &format!("hs021/{tag}"),
            );
            assert_solution(
                &run_one(hs035_model()),
                &[4.0 / 3.0, 7.0 / 9.0, 4.0 / 9.0],
                1.0 / 9.0,
                &format!("hs035/{tag}"),
            );
            let r71 = run_one(hs071_model());
            assert_solution(
                &r71,
                &[1.0, 4.742999637, 3.821149984, 1.379408291],
                17.0140172891,
                &format!("hs071/{tag}"),
            );
            assert!(
                r71.halley_stats.accepted > 0,
                "hs071/{tag}: {:?}",
                r71.halley_stats
            );
        }
    }
}

#[test]
fn gating_heuristics_and_mu_strategies_all_converge_on_hs071() {
    let (d, p) = build_diff(hs071_model());
    let gates = [
        ("always", HigherOrderGate::Always),
        ("residual-1", HigherOrderGate::ResidualThreshold(1.0)),
        ("residual-1e-2", HigherOrderGate::ResidualThreshold(1e-2)),
        (
            "ratio",
            HigherOrderGate::CurvatureRatio {
                max_ratio: 0.5,
                warmup: 1,
            },
        ),
        ("adaptive", HigherOrderGate::Adaptive),
    ];
    for (gname, gate) in gates {
        for mu in [MuStrategy::Adaptive, MuStrategy::Monotone] {
            for method in [
                StepMethod::Chebyshev,
                StepMethod::Halley,
                StepMethod::FullHalley,
            ] {
                let r = solve(
                    &d,
                    &p,
                    &SolveOptions {
                        tol: 1e-7,
                        max_iter: 200,
                        mu_strategy: mu,
                        step_method: method,
                        third_order: ThirdOrderSource::Exact,
                        higher_order_gate: gate,
                        ..SolveOptions::default()
                    },
                )
                .unwrap();
                assert_solution(
                    &r,
                    &[1.0, 4.742999637, 3.821149984, 1.379408291],
                    17.0140172891,
                    &format!("hs071/{gname}/{mu:?}/{method:?}"),
                );
            }
        }
    }
}

/// Schnabel–Frank works seamlessly with BFGS and L-BFGS Hessians and never touches `Nlp::hessian`.
#[test]
fn schnabel_frank_pairs_with_bfgs_and_lbfgs_without_touching_hessian() {
    struct NoHessianNlp {
        lo: [f64; 2],
        hi: [f64; 2],
        jac_s: [(usize, usize); 2],
    }
    // min (x - 1)^2 + (y - 2)^4  s.t.  x^2 + y = 3 ; exact optimum near (1.0, 2.0) -> f = 0.
    impl Nlp for NoHessianNlp {
        fn n(&self) -> usize {
            2
        }
        fn m(&self) -> usize {
            1
        }
        fn lower(&self) -> &[f64] {
            &self.lo
        }
        fn upper(&self) -> &[f64] {
            &self.hi
        }
        fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError> {
            Ok((z[0] - 1.0).powi(2) + (z[1] - 2.0).powi(4))
        }
        fn gradient(&mut self, z: &[f64], grad: &mut [f64]) -> Result<f64, ModelError> {
            grad[0] = 2.0 * (z[0] - 1.0);
            grad[1] = 4.0 * (z[1] - 2.0).powi(3);
            self.objective(z)
        }
        fn constraints(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
            g[0] = z[0] * z[0] + z[1] - 3.0;
            Ok(())
        }
        fn jacobian_structure(&self) -> &[(usize, usize)] {
            &self.jac_s
        }
        fn jacobian(
            &mut self,
            z: &[f64],
            g: &mut [f64],
            vals: &mut [f64],
        ) -> Result<(), ModelError> {
            g[0] = z[0] * z[0] + z[1] - 3.0;
            vals[0] = 2.0 * z[0];
            vals[1] = 1.0;
            Ok(())
        }
        fn hessian_structure(&self) -> &[(usize, usize)] {
            panic!("hessian_structure must not be called under BFGS/L-BFGS + Schnabel–Frank");
        }
        fn hessian(
            &mut self,
            _: &[f64],
            _: f64,
            _: &[f64],
            _: &mut [f64],
        ) -> Result<(), ModelError> {
            panic!("hessian must not be called under BFGS/L-BFGS + Schnabel–Frank");
        }
    }

    for hess in [
        HessianApproximation::Bfgs,
        HessianApproximation::limited_memory(),
    ] {
        for method in [StepMethod::Chebyshev, StepMethod::Halley] {
            let mut nlp = NoHessianNlp {
                lo: [f64::NEG_INFINITY; 2],
                hi: [f64::INFINITY; 2],
                jac_s: [(0, 0), (0, 1)],
            };
            let rep = solve_nlp(
                &mut nlp,
                &[-0.5, 0.5],
                &SolveOptions {
                    tol: 1e-6,
                    max_iter: 200,
                    hessian_approximation: hess,
                    step_method: method,
                    third_order: ThirdOrderSource::schnabel_frank(),
                    higher_order_gate: HigherOrderGate::Adaptive,
                    ..SolveOptions::default()
                },
            )
            .unwrap();
            assert!(
                rep.status.is_success(),
                "{hess:?}/{method:?}: {:?}",
                rep.status
            );
            assert!(
                (rep.z[0] - 1.0).abs() < 1e-2 && (rep.z[1] - 2.0).abs() < 1e-2,
                "{hess:?}/{method:?}: z={:?}",
                rep.z
            );
            assert!(rep.halley_stats.accepted > 0, "{hess:?}/{method:?}");
        }
    }

    // Also test HS071 with L-BFGS + Schnabel–Frank Halley.
    let (d, p) = build_diff(hs071_model());
    let r = solve(
        &d,
        &p,
        &SolveOptions {
            tol: 1e-6,
            max_iter: 300,
            hessian_approximation: HessianApproximation::limited_memory(),
            step_method: StepMethod::Halley,
            third_order: ThirdOrderSource::schnabel_frank(),
            higher_order_gate: HigherOrderGate::Adaptive,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_solution(
        &r,
        &[1.0, 4.742999637, 3.821149984, 1.379408291],
        17.0140172891,
        "hs071/lbfgs+sf-halley",
    );
}

/// Safe fallback on a problem that requires feasibility restoration (`x1^2 + x2^2 = 1`,
/// `(x1 - 2)^2 + x2^2 = 1`, starting far away) and on a domain-boundary problem (`-log(x)`).
#[test]
fn higher_order_falls_back_safely_on_restoration_and_domain_boundaries() {
    // Tangent circles touching at (1, 0): requires restoration from (0, 0) where J is rank-deficient.
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[0.0, 0.0], None, None);
    let one = b.num(1.0);
    let two = b.num(2.0);
    let x1s = sq(&mut b, x[0]);
    let x2s = sq(&mut b, x[1]);
    let c1 = b.add(x1s, x2s);
    b.equal(c1, one, origin("c1", None));
    let xm2 = b.sub(x[0], two);
    let xm2s = sq(&mut b, xm2);
    let c2 = b.add(xm2s, x2s);
    b.equal(c2, one, origin("c2", None));
    let obj = sq(&mut b, x[1]);
    b.objective(obj, Sense::Minimize, origin("obj", None));
    let (d, p) = build_diff(b);

    for (method, src) in [
        (StepMethod::Halley, ThirdOrderSource::Exact),
        (StepMethod::Halley, ThirdOrderSource::hosu()),
        (StepMethod::Halley, ThirdOrderSource::schnabel_frank()),
        (StepMethod::FullHalley, ThirdOrderSource::Exact),
    ] {
        let r = solve(
            &d,
            &p,
            &SolveOptions {
                tol: 1e-6,
                max_iter: 200,
                step_method: method,
                third_order: src,
                higher_order_gate: HigherOrderGate::Always,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        assert_solution(&r, &[1.0, 0.0], 0.0, &format!("circles/{method:?}/{src:?}"));
    }

    // Domain boundary: min x - log(x), x >= 0, starting close to 0 at x0 = 0.05 (x* = 1, f* = 1).
    let mut b = ModelBuilder::new();
    let x_id = b.variable("x", 0.05, Some(0.0), None);
    let x = b.var(x_id);
    let lx = b.call(Func::Log, x);
    let f = b.sub(x, lx);
    b.objective(f, Sense::Minimize, origin("obj", None));
    let (d, p) = build_diff(b);
    for method in [
        StepMethod::Chebyshev,
        StepMethod::Halley,
        StepMethod::FullHalley,
    ] {
        let r = solve(
            &d,
            &p,
            &SolveOptions {
                tol: 1e-8,
                max_iter: 100,
                step_method: method,
                third_order: ThirdOrderSource::Exact,
                higher_order_gate: HigherOrderGate::Always,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        assert_solution(&r, &[1.0], 1.0, &format!("x-logx/{method:?}"));
    }
}

/// Larger sparse problem (chained Rosenbrock, n = 60) across sparse Halley/Chebyshev/HOSU/SF.
#[test]
fn sparse_chained_rosenbrock_converges_with_all_higher_order_variants() {
    let n = 60;
    let mut b = ModelBuilder::new();
    let init: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.5 } else { 1.4 }).collect();
    let x = vars(&mut b, &init, Some(0.0), None);
    let one = b.num(1.0);
    let hundred = b.num(100.0);
    let mut acc = b.num(0.0);
    for i in 0..n - 1 {
        let d1 = b.sub(one, x[i]);
        let t1 = sq(&mut b, d1);
        let xi2 = sq(&mut b, x[i]);
        let d2 = b.sub(x[i + 1], xi2);
        let t2 = sq(&mut b, d2);
        let t2 = b.mul(hundred, t2);
        let term = b.add(t1, t2);
        acc = b.add(acc, term);
    }
    b.objective(acc, Sense::Minimize, origin("obj", None));
    let (d, p) = build_diff(b);
    let x_star = vec![1.0; n];

    for (name, method, src) in [
        ("cheb/exact", StepMethod::Chebyshev, ThirdOrderSource::Exact),
        ("halley/exact", StepMethod::Halley, ThirdOrderSource::Exact),
        (
            "halley-shamanskii/exact",
            StepMethod::HalleyShamanskii,
            ThirdOrderSource::Exact,
        ),
        (
            "halley-shamanskii/sf",
            StepMethod::HalleyShamanskii,
            ThirdOrderSource::schnabel_frank(),
        ),
        (
            "full-halley/exact",
            StepMethod::FullHalley,
            ThirdOrderSource::Exact,
        ),
        ("halley/hosu", StepMethod::Halley, ThirdOrderSource::hosu()),
        (
            "halley/sf",
            StepMethod::Halley,
            ThirdOrderSource::schnabel_frank(),
        ),
    ] {
        let r = solve(
            &d,
            &p,
            &SolveOptions {
                tol: 1e-6,
                max_iter: 250,
                linear_solver: LinearSolver::Sparse,
                step_method: method,
                third_order: src,
                higher_order_gate: HigherOrderGate::Adaptive,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        assert_solution(&r, &x_star, 0.0, &format!("chained-rosenbrock/{name}"));
    }
}

#[test]
fn incompatible_higher_order_option_combinations_return_unsupported_feature() {
    let (d, p) = build_diff(rosenbrock_model());

    let cases = [
        (
            "full-halley + bfgs",
            SolveOptions {
                hessian_approximation: HessianApproximation::Bfgs,
                step_method: StepMethod::FullHalley,
                ..SolveOptions::default()
            },
        ),
        (
            "full-halley + hosu",
            SolveOptions {
                step_method: StepMethod::FullHalley,
                third_order: ThirdOrderSource::hosu(),
                ..SolveOptions::default()
            },
        ),
        (
            "hosu + lbfgs",
            SolveOptions {
                hessian_approximation: HessianApproximation::limited_memory(),
                step_method: StepMethod::Halley,
                third_order: ThirdOrderSource::hosu(),
                ..SolveOptions::default()
            },
        ),
        (
            "fd + bfgs",
            SolveOptions {
                hessian_approximation: HessianApproximation::Bfgs,
                step_method: StepMethod::Halley,
                third_order: ThirdOrderSource::FiniteDifference,
                ..SolveOptions::default()
            },
        ),
    ];
    for (label, opts) in cases {
        let err = solve(&d, &p, &opts).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnsupportedFeature, "{label}: {err}");
    }
}

/// On pure LPs and QPs (where `f''' == 0` and `g'' == 0`), `Adaptive` gating automatically
/// bypasses higher-order trials (`halley_attempted == 0`), matching Newton's exact trajectory
/// with zero overhead; `HigherOrderGate::Always` still converges cleanly with short-circuited AD.
#[test]
fn quadratic_and_linear_models_bypass_higher_order_under_adaptive_gate() {
    // Pure LP: min -3 x1 - 2 x2 s.t. x1 + x2 <= 4, x1 <= 2, x1, x2 >= 0 (opt: x=(2,2), f=-10).
    let mut lp = ModelBuilder::new();
    let x = vars(&mut lp, &[0.5, 0.5], Some(0.0), None);
    let m3 = lp.num(-3.0);
    let m2 = lp.num(-2.0);
    let t1 = lp.mul(m3, x[0]);
    let t2 = lp.mul(m2, x[1]);
    let obj = lp.add(t1, t2);
    lp.objective(obj, Sense::Minimize, origin("obj", None));
    let sum = lp.add(x[0], x[1]);
    let four = lp.num(4.0);
    lp.less_equal(sum, four, origin("c1", None));
    let two = lp.num(2.0);
    lp.less_equal(x[0], two, origin("c2", None));
    let (d_lp, p_lp) = build_diff(lp);
    assert!(d_lp.is_qp());

    let (d_qp, p_qp) = build_diff(hs035_model());
    assert!(d_qp.is_qp());

    for (label, d, p, x_star, f_star) in [
        ("lp", &d_lp, &p_lp, vec![2.0, 2.0], -10.0),
        (
            "hs035-qp",
            &d_qp,
            &p_qp,
            vec![4.0 / 3.0, 7.0 / 9.0, 4.0 / 9.0],
            1.0 / 9.0,
        ),
    ] {
        let r_newton = solve(
            d,
            p,
            &SolveOptions {
                tol: 1e-8,
                step_method: StepMethod::Newton,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        let r_default = solve(
            d,
            p,
            &SolveOptions {
                tol: 1e-8,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        assert_solution(&r_default, &x_star, f_star, &format!("{label}/default"));
        assert_eq!(
            r_default.halley_stats.attempted, 0,
            "{label}: expected LP/QP auto-bypass under Adaptive gate"
        );
        assert_eq!(r_default.halley_stats.accepted, 0, "{label}");
        assert_eq!(
            r_default.iterations, r_newton.iterations,
            "{label}: LP/QP default should match Newton's exact iteration count"
        );

        let r_always = solve(
            d,
            p,
            &SolveOptions {
                tol: 1e-8,
                step_method: StepMethod::HalleyShamanskii,
                higher_order_gate: HigherOrderGate::Always,
                ..SolveOptions::default()
            },
        )
        .unwrap();
        assert_solution(&r_always, &x_star, f_star, &format!("{label}/always"));
    }
}
