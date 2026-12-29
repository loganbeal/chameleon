//! Derivative validation (spec §6.3): finite differences with stated error bounds, analytic
//! cases, identities between modes, symmetry, sparsity, deep graphs, scaling, domain errors.
//!
//! Finite differences use the fourth-order central stencil
//! `(f(x-2h) - 8f(x-h) + 8f(x+h) - f(x+2h)) / 12h` with `h = 1e-3 * max(1, |x_i|)`:
//! truncation error is O(h^4 · |f^(5)|) ≈ 1e-12 and roundoff O(eps·|f|/h) ≈ 2e-13·|f| for the
//! well-scaled, smooth test functions used here, so a relative tolerance of 1e-7 leaves a wide
//! margin while still catching any wrong derivative rule (errors of order 1).

#![allow(clippy::needless_range_loop)] // index loops mirror the matrix notation

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, ErrorKind, ExprId, Func};

const TOL: f64 = 1e-7;

fn close(a: f64, b: f64, scale: f64, what: &str) {
    assert!(
        (a - b).abs() <= TOL * scale.max(1.0),
        "{what}: {a} vs {b} (scale {scale})"
    );
}

fn fd(f: &dyn Fn(&[f64]) -> f64, x: &[f64], i: usize) -> f64 {
    let h = 1e-3 * x[i].abs().max(1.0);
    let at = |t: f64| {
        let mut y = x.to_vec();
        y[i] += t;
        f(&y)
    };
    (at(-2.0 * h) - 8.0 * at(-h) + 8.0 * at(h) - at(2.0 * h)) / (12.0 * h)
}

/// Deterministic generator (64-bit LCG, fixed seeds).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f64 {
        (self.next() as f64) / (1u64 << 31) as f64
    }
}

/// Random smooth expression, defined everywhere (no domain boundaries), over `vars` and `params`.
fn expr(b: &mut ModelBuilder, r: &mut Rng, leaves: &[ExprId], depth: u32) -> ExprId {
    if depth == 0 || r.below(4) == 0 {
        return if r.below(5) == 0 {
            b.num((r.unit() * 4.0 - 2.0).round() / 2.0 + 0.25)
        } else {
            leaves[r.below(leaves.len() as u64) as usize]
        };
    }
    let a = expr(b, r, leaves, depth - 1);
    match r.below(14) {
        0 => {
            let c = expr(b, r, leaves, depth - 1);
            b.add(a, c)
        }
        1 => {
            let c = expr(b, r, leaves, depth - 1);
            b.sub(a, c)
        }
        2 | 3 => {
            let c = expr(b, r, leaves, depth - 1);
            b.mul(a, c)
        }
        4 => {
            // a / (1 + c^2)
            let c = expr(b, r, leaves, depth - 1);
            let two = b.num(2.0);
            let c2 = b.pow(c, two);
            let one = b.num(1.0);
            let den = b.add(one, c2);
            b.div(a, den)
        }
        5 => {
            let k = b.num([2.0, 3.0][r.below(2) as usize]);
            b.pow(a, k)
        }
        6 => b.call(Func::Sin, a),
        7 => b.call(Func::Cos, a),
        8 => {
            let t = b.call(Func::Tanh, a);
            b.call(Func::Exp, t)
        }
        9 => b.call(Func::Sigmoid, a),
        10 => b.call(Func::Atan, a),
        11 => {
            // sqrt(1 + a^2), log(1 + a^2)
            let two = b.num(2.0);
            let a2 = b.pow(a, two);
            let one = b.num(1.0);
            let s = b.add(one, a2);
            if r.below(2) == 0 {
                b.call(Func::Sqrt, s)
            } else {
                b.call(Func::Log, s)
            }
        }
        12 => b.neg(a),
        _ => {
            // positive base with variable exponent: exp(tanh) ^ c
            let t = b.call(Func::Tanh, a);
            let base = b.call(Func::Exp, t);
            let c = expr(b, r, leaves, depth - 1);
            let e = b.call(Func::Tanh, c);
            b.pow(base, e)
        }
    }
}

struct Case {
    d: DiffModel,
    x: Vec<f64>,
    p: Vec<f64>,
}

fn random_case(seed: u64, nvar: usize, ncon: usize, depth: u32) -> Case {
    let mut r = Rng(seed);
    let mut b = ModelBuilder::new();
    let mut leaves = Vec::new();
    let mut x = Vec::new();
    for i in 0..nvar {
        let v = b.variable(format!("x{i}"), 0.0, None, None);
        leaves.push(b.var(v));
        x.push(r.unit() * 2.0 - 1.0);
    }
    let p = vec![0.7, -1.3];
    for (i, &pv) in p.iter().enumerate() {
        let q = b.parameter(format!("p{i}"), pv, None, None);
        leaves.push(b.param(q));
    }
    for i in 0..ncon {
        let e = expr(&mut b, &mut r, &leaves, depth);
        let z = b.num(0.0);
        b.equal(e, z, origin(format!("equation {}", i + 1), None));
    }
    let o = expr(&mut b, &mut r, &leaves, depth);
    b.objective(o, Sense::Minimize, origin("objective 1", None));
    let o2 = expr(&mut b, &mut r, &leaves, depth);
    b.objective(o2, Sense::Maximize, origin("objective 2", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    Case { d, x, p }
}

fn lagrangian(c: &Case, sigma: f64, lambda: &[f64], x: &[f64]) -> f64 {
    let m = c.d.compiled();
    let f = m.evaluate_objective(x, &c.p).unwrap();
    let r = m.evaluate_constraints(x, &c.p).unwrap();
    sigma * f + r.iter().zip(lambda).map(|(a, b)| a * b).sum::<f64>()
}

#[test]
fn random_models_all_modes_agree_with_finite_differences() {
    for seed in 1..=40u64 {
        let c = random_case(seed, 5, 4, 5);
        check_all_modes(&c, 4, seed);
    }
}

/// Spline tables (ADR-0015) inside larger expressions: every derivative mode against finite
/// differences, with the arguments kept inside the spline data so the functions are C².
#[test]
fn table_calls_agree_with_finite_differences() {
    use gekko_rs_core::Table;
    let mut b = ModelBuilder::new();
    let cub = b.add_table(
        Table::natural_cubic(
            vec![-3.0, -1.0, 0.0, 0.5, 2.0, 4.0],
            vec![1.0, -0.5, 0.25, 2.0, 1.0, -1.0],
        )
        .unwrap(),
    );
    let k = vec![-5.0, -5.0, -5.0, -5.0, -1.0, 2.0, 5.0, 5.0, 5.0, 5.0];
    let c: Vec<f64> = (0..36).map(|i| ((i * 5 % 7) as f64 - 3.0) / 2.0).collect();
    let bs = b.add_table(Table::bspline2(k.clone(), k, c, 3, 3).unwrap());
    let xs: Vec<ExprId> = (0..3)
        .map(|i| {
            let v = b.variable(format!("x{i}"), 0.0, None, None);
            b.var(v)
        })
        .collect();
    let q = b.parameter("p", 0.7, None, None);
    let pe = b.param(q);
    // Constraints: t1(x0 * x1) - x2, t2(x0, sin(x1) + p) * x2, t1(t2(x2, x0)).
    let prod = b.mul(xs[0], xs[1]);
    let t1 = b.table1(cub, prod);
    let r1 = b.sub(t1, xs[2]);
    let sn = b.call(Func::Sin, xs[1]);
    let arg = b.add(sn, pe);
    let t2 = b.table2(bs, xs[0], arg);
    let r2 = b.mul(t2, xs[2]);
    let inner = b.table2(bs, xs[2], xs[0]);
    let r3 = b.table1(cub, inner);
    for (i, e) in [r1, r2, r3].into_iter().enumerate() {
        let z = b.num(0.0);
        b.equal(e, z, origin(format!("equation {}", i + 1), None));
    }
    let sq = b.mul(t2, t2);
    let o = b.add(sq, t1);
    b.objective(o, Sense::Minimize, origin("objective 1", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    for (k, x) in [[0.4, -0.9, 0.3], [-1.2, 0.8, 1.7], [0.9, 1.1, -0.6]]
        .into_iter()
        .enumerate()
    {
        let c = Case {
            d: d.clone(),
            x: x.to_vec(),
            p: vec![0.7],
        };
        check_all_modes(&c, 3, 1000 + k as u64);
    }
}

fn check_all_modes(c: &Case, m: usize, seed: u64) {
    {
        let n = c.x.len();
        let comp = c.d.compiled();
        let mut ws = c.d.workspace();

        // Objective gradient vs FD.
        let mut g = vec![0.0; n];
        let f = c.d.objective_gradient(&c.x, &c.p, &mut ws, &mut g).unwrap();
        close(
            f,
            comp.evaluate_objective(&c.x, &c.p).unwrap(),
            f.abs(),
            "objective value",
        );
        let fobj = |y: &[f64]| comp.evaluate_objective(y, &c.p).unwrap();
        for i in 0..n {
            close(
                g[i],
                fd(&fobj, &c.x, i),
                g[i].abs(),
                &format!("seed {seed} grad[{i}]"),
            );
        }

        // Jacobian values vs FD, entry by entry; entries outside the pattern must be zero.
        let pat = c.d.jacobian_pattern().clone();
        let mut res = vec![0.0; m];
        let mut jac = vec![0.0; pat.nnz()];
        c.d.jacobian_values(&c.x, &c.p, &mut ws, &mut res, &mut jac)
            .unwrap();
        assert_eq!(res, comp.evaluate_constraints(&c.x, &c.p).unwrap());
        let mut dense = vec![vec![0.0; n]; m];
        for (r, row) in dense.iter_mut().enumerate() {
            let fr = |y: &[f64]| comp.evaluate_constraints(y, &c.p).unwrap()[r];
            for (j, slot) in row.iter_mut().enumerate() {
                let num = fd(&fr, &c.x, j);
                match pat.find(r, j as u32) {
                    Some(k) => {
                        close(
                            jac[k],
                            num,
                            jac[k].abs(),
                            &format!("seed {seed} J[{r},{j}]"),
                        );
                        *slot = jac[k];
                    }
                    None => assert!(num.abs() < 1e-9, "seed {seed}: J[{r},{j}] outside pattern"),
                }
            }
        }

        // JVP = J d and VJP = J^T w against the dense Jacobian.
        let d: Vec<f64> = (0..n).map(|i| 0.3 * i as f64 - 0.5).collect();
        let w: Vec<f64> = (0..m).map(|i| 1.0 - 0.4 * i as f64).collect();
        let mut jv = vec![0.0; m];
        c.d.jvp(&c.x, &c.p, &d, &mut ws, &mut jv).unwrap();
        for r in 0..m {
            let e: f64 = (0..n).map(|j| dense[r][j] * d[j]).sum();
            close(jv[r], e, e.abs(), "jvp");
        }
        let mut vj = vec![0.0; n];
        c.d.vjp(&c.x, &c.p, &w, &mut ws, &mut vj).unwrap();
        for j in 0..n {
            let e: f64 = (0..m).map(|r| dense[r][j] * w[r]).sum();
            close(vj[j], e, e.abs(), "vjp");
        }

        // HVP vs FD of the Lagrangian gradient (computed from FD-validated reverse mode), then
        // Hessian values (coloring) vs dense HVP columns, and symmetry.
        let sigma = 0.8;
        let lambda: Vec<f64> = (0..m).map(|i| 0.5 - 0.3 * i as f64).collect();
        let mut hcols = vec![vec![0.0; n]; n];
        for (j, col) in hcols.iter_mut().enumerate() {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            c.d.hvp(&c.x, &c.p, sigma, &lambda, &e, &mut ws, col)
                .unwrap();
        }
        let lag = |y: &[f64]| lagrangian(c, sigma, &lambda, y);
        for i in 0..n {
            for j in 0..=i {
                close(
                    hcols[j][i],
                    hcols[i][j],
                    hcols[i][j].abs(),
                    "Hessian symmetry",
                );
                // Second derivative by FD of FD would be too noisy; use FD of the exact gradient
                // of L along e_j: dL_i/dx_j.
                let gi = |y: &[f64]| fd(&lag, y, i);
                let num = fd(&gi, &c.x, j);
                // FD-of-FD: error O(h^4) + O(eps/h^2) ~ 1e-10 relative; use a 1e-5 bound.
                assert!(
                    (hcols[j][i] - num).abs() <= 1e-5 * hcols[j][i].abs().max(1.0),
                    "seed {seed} H[{i},{j}] = {} vs fd {num}",
                    hcols[j][i]
                );
            }
        }
        let hp = c.d.hessian_pattern().clone();
        let mut hv = vec![0.0; hp.nnz()];
        c.d.hessian_values(&c.x, &c.p, sigma, &lambda, &mut ws, &mut hv)
            .unwrap();
        for i in 0..n {
            for j in 0..=i {
                match hp.find(i, j as u32) {
                    Some(k) => close(hv[k], hcols[j][i], hv[k].abs(), "colored Hessian"),
                    None => assert!(hcols[j][i] == 0.0, "seed {seed} H[{i},{j}] outside pattern"),
                }
            }
        }
        assert!(c.d.hessian_colors() <= n);

        // Constraint curvature c_dd[r] = d^T ∇²c_r(x) d and third-order directional derivative
        // tvvp = ∇³L(x, λ)[d, d] + 2 Σ d_lambda_r ∇²c_r(x) d against 4th-order central FD.
        let d_lambda: Vec<f64> = (0..m).map(|i| -0.4 + 0.35 * i as f64).collect();
        let mut c_dd = vec![0.0; m];
        let mut c_dd_only = vec![0.0; m];
        let mut tvvp = vec![0.0; n];
        c.d.constraint_curvature(&c.x, &c.p, &d, &mut ws, &mut c_dd_only)
            .unwrap();
        c.d.third_order_directional(
            &c.x, &c.p, sigma, &lambda, &d, &d_lambda, &mut ws, &mut c_dd, &mut tvvp,
        )
        .unwrap();
        for r in 0..m {
            assert_eq!(c_dd[r], c_dd_only[r], "seed {seed} c_dd[{r}]");
        }
        // Directional 4th-order central FD along `d`: d/dt [J(x + t d) d]|_{t=0} = c_dd
        // and d/dt [∇²L(x + t d, λ + t d_lambda) d]|_{t=0} = ∇³L[d, d] + ∇²(d_lambda^T c) d.
        // Note: d/dt [∇²L(x + t d, λ + 2 t d_lambda) d]|_{t=0} = ∇³L[d, d] + 2 ∇²(d_lambda^T c) d.
        let h = 1e-3;
        let eval_jvp_hvp = |t: f64| {
            let xt: Vec<f64> = c.x.iter().zip(&d).map(|(xi, di)| xi + t * di).collect();
            let lt: Vec<f64> = lambda
                .iter()
                .zip(&d_lambda)
                .map(|(li, dli)| li + 2.0 * t * dli)
                .collect();
            let mut ws_t = c.d.workspace();
            let mut jv_t = vec![0.0; m];
            let mut hv_t = vec![0.0; n];
            c.d.jvp(&xt, &c.p, &d, &mut ws_t, &mut jv_t).unwrap();
            c.d.hvp(&xt, &c.p, sigma, &lt, &d, &mut ws_t, &mut hv_t)
                .unwrap();
            (jv_t, hv_t)
        };
        let (jm2, hm2) = eval_jvp_hvp(-2.0 * h);
        let (jm1, hm1) = eval_jvp_hvp(-h);
        let (jp1, hp1) = eval_jvp_hvp(h);
        let (jp2, hp2) = eval_jvp_hvp(2.0 * h);
        for r in 0..m {
            let num = (jm2[r] - 8.0 * jm1[r] + 8.0 * jp1[r] - jp2[r]) / (12.0 * h);
            assert!(
                (c_dd[r] - num).abs() <= 1e-6 * c_dd[r].abs().max(1.0),
                "seed {seed} c_dd[{r}] = {} vs fd {num}",
                c_dd[r]
            );
        }
        for i in 0..n {
            let num = (hm2[i] - 8.0 * hm1[i] + 8.0 * hp1[i] - hp2[i]) / (12.0 * h);
            assert!(
                (tvvp[i] - num).abs() <= 1e-6 * tvvp[i].abs().max(1.0),
                "seed {seed} tvvp[{i}] = {} vs fd {num}",
                tvvp[i]
            );
        }
    }
}

#[test]
fn analytic_rosenbrock() {
    // f = (1-x)^2 + 100 (y - x^2)^2
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let y = b.variable("y", 0.0, None, None);
    let (xe, ye) = (b.var(x), b.var(y));
    let one = b.num(1.0);
    let two = b.num(2.0);
    let hundred = b.num(100.0);
    let t1 = b.sub(one, xe);
    let t1 = b.pow(t1, two);
    let x2 = b.pow(xe, two);
    let t2 = b.sub(ye, x2);
    let t2 = b.pow(t2, two);
    let t2 = b.mul(hundred, t2);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective 1", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let mut ws = d.workspace();
    let (xv, yv) = (-1.2, 1.0);
    let mut g = [0.0; 2];
    d.objective_gradient(&[xv, yv], &[], &mut ws, &mut g)
        .unwrap();
    let gx = -2.0 * (1.0 - xv) - 400.0 * xv * (yv - xv * xv);
    let gy = 200.0 * (yv - xv * xv);
    assert!(
        (g[0] - gx).abs() < 1e-12 && (g[1] - gy).abs() < 1e-12,
        "{g:?}"
    );
    // Lower Hessian: [h00, h10, h11]
    let hp = d.hessian_pattern();
    assert_eq!(hp.row(0), &[0]);
    assert_eq!(hp.row(1), &[0, 1]);
    let mut h = [0.0; 3];
    d.hessian_values(&[xv, yv], &[], 1.0, &[], &mut ws, &mut h)
        .unwrap();
    let h00 = 2.0 - 400.0 * (yv - 3.0 * xv * xv);
    let h10 = -400.0 * xv;
    let h11 = 200.0;
    for (a, e) in h.iter().zip([h00, h10, h11]) {
        assert!((a - e).abs() < 1e-10 * e.abs().max(1.0), "{h:?}");
    }
}

#[test]
fn sparsity_is_structural_and_stable() {
    // c1 = x0 * x1 ; c2 = x3 + p ; c3 = exp(x2) ; objective = x0 + x3
    let mut b = ModelBuilder::new();
    let v: Vec<_> = (0..4)
        .map(|i| {
            let id = b.variable(format!("x{i}"), 0.0, None, None);
            b.var(id)
        })
        .collect();
    let p = b.parameter("p", 2.0, None, None);
    let pe = b.param(p);
    let z = b.num(0.0);
    let c1 = b.mul(v[0], v[1]);
    b.equal(c1, z, origin("equation 1", None));
    let c2 = b.add(v[3], pe);
    b.equal(c2, z, origin("equation 2", None));
    let c3 = b.call(Func::Exp, v[2]);
    b.equal(c3, z, origin("equation 3", None));
    let o = b.add(v[0], v[3]);
    b.objective(o, Sense::Minimize, origin("objective 1", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let jp = d.jacobian_pattern();
    assert_eq!(
        (jp.row(0), jp.row(1), jp.row(2)),
        (&[0, 1][..], &[3][..], &[2][..])
    );
    let hp = d.hessian_pattern();
    let (rows, cols) = hp.coordinates();
    assert_eq!((rows, cols), (vec![1, 2], vec![0, 2])); // x1*x0 and exp(x2)''
    assert_eq!(d.hessian_colors(), 1); // columns 0 and 2 never share a row; nor 1
    let mut ws = d.workspace();
    let x = [1.5, -2.0, 0.3, 4.0];
    let mut h = vec![0.0; hp.nnz()];
    d.hessian_values(&x, &[2.0], 0.0, &[2.0, 5.0, -1.0], &mut ws, &mut h)
        .unwrap();
    assert_eq!(h[0], 2.0); // λ1 * ∂²(x0 x1)/∂x1∂x0
    assert!((h[1] - (-(0.3f64).exp())).abs() < 1e-15); // λ3 * exp(x2)
    let mut res = vec![0.0; 3];
    let mut jac = vec![0.0; jp.nnz()];
    let ptr = jac.as_ptr();
    for _ in 0..3 {
        d.jacobian_values(&x, &[2.0], &mut ws, &mut res, &mut jac)
            .unwrap();
    }
    assert_eq!(jac, vec![-2.0, 1.5, 1.0, (0.3f64).exp()]);
    assert_eq!(ptr, jac.as_ptr());
}

#[test]
fn shared_subexpressions_accumulate() {
    // t = exp(x*y); c = t + t*t  =>  dc/dx = (1 + 2t) * t * y
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let y = b.variable("y", 0.0, None, None);
    let (xe, ye) = (b.var(x), b.var(y));
    let xy = b.mul(xe, ye);
    let t = b.call(Func::Exp, xy);
    let tt = b.mul(t, t);
    let c = b.add(t, tt);
    let z = b.num(0.0);
    b.equal(c, z, origin("equation 1", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let mut ws = d.workspace();
    let (xv, yv): (f64, f64) = (0.3, -0.7);
    let tv = (xv * yv).exp();
    let mut r = [0.0];
    let mut j = [0.0; 2];
    d.jacobian_values(&[xv, yv], &[], &mut ws, &mut r, &mut j)
        .unwrap();
    let k = (1.0 + 2.0 * tv) * tv;
    assert!((j[0] - k * yv).abs() < 1e-14 && (j[1] - k * xv).abs() < 1e-14);
}

#[test]
fn deep_chain_does_not_overflow() {
    // x_{k+1} = sin(x_k) + 0.5 x_k, 50 000 levels; derivative by the chain rule.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let mut e = b.var(x);
    let half = b.num(0.5);
    for _ in 0..50_000 {
        let s = b.call(Func::Sin, e);
        let h = b.mul(half, e);
        e = b.add(s, h);
    }
    let z = b.num(0.0);
    b.equal(e, z, origin("equation 1", None));
    b.objective(e, Sense::Minimize, origin("objective 1", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let mut ws = d.workspace();
    let x0: f64 = 0.4;
    let (mut v, mut dv, mut ddv) = (x0, 1.0f64, 0.0f64);
    for _ in 0..50_000 {
        let (s, c) = v.sin_cos();
        ddv = (-s * dv * dv + c * ddv) + 0.5 * ddv;
        dv *= c + 0.5;
        v = s + 0.5 * v;
    }
    let mut r = [0.0];
    let mut j = [0.0];
    d.jacobian_values(&[x0], &[], &mut ws, &mut r, &mut j)
        .unwrap();
    assert!(
        (j[0] - dv).abs() <= 1e-12 * dv.abs().max(1.0),
        "{} vs {dv}",
        j[0]
    );
    let mut h = [0.0];
    d.hessian_values(&[x0], &[], 1.0, &[0.0], &mut ws, &mut h)
        .unwrap();
    assert!(
        (h[0] - ddv).abs() <= 1e-10 * ddv.abs().max(1.0),
        "{} vs {ddv}",
        h[0]
    );
}

#[test]
fn mixed_scaling() {
    // c = 1e6 * a * b + 1e-6 * exp(a) with a ~ 1e-3, b ~ 1e3
    let mut b = ModelBuilder::new();
    let a = b.variable("a", 0.0, None, None);
    let bb = b.variable("b", 0.0, None, None);
    let (ae, be) = (b.var(a), b.var(bb));
    let big = b.num(1e6);
    let small = b.num(1e-6);
    let ab = b.mul(ae, be);
    let t1 = b.mul(big, ab);
    let ea = b.call(Func::Exp, ae);
    let t2 = b.mul(small, ea);
    let c = b.add(t1, t2);
    let z = b.num(0.0);
    b.equal(c, z, origin("equation 1", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let mut ws = d.workspace();
    let (av, bv) = (1e-3, 1e3);
    let mut r = [0.0];
    let mut j = [0.0; 2];
    d.jacobian_values(&[av, bv], &[], &mut ws, &mut r, &mut j)
        .unwrap();
    let ja = 1e6 * bv + 1e-6 * av.exp();
    let jb = 1e6 * av;
    assert!((j[0] - ja).abs() <= 1e-15 * ja && (j[1] - jb).abs() <= 1e-15 * jb);
}

#[test]
fn derivative_domain_errors_are_reported_not_clamped() {
    let build = |f: &dyn Fn(&mut ModelBuilder, ExprId, ExprId) -> ExprId| {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let (xe, ye) = (b.var(x), b.var(y));
        let e = f(&mut b, xe, ye);
        let z = b.num(0.0);
        b.equal(e, z, origin("equation 1", Some("source text")));
        DiffModel::new(CompiledModel::new(b.finish()).unwrap())
    };
    let jac_at = |d: &DiffModel, x: [f64; 2]| {
        let mut ws = d.workspace();
        let mut r = [0.0];
        let mut j = vec![0.0; d.jacobian_pattern().nnz()];
        d.jacobian_values(&x, &[], &mut ws, &mut r, &mut j)
            .map(|_| j)
    };
    // sqrt'(0) is infinite.
    let d = build(&|b, x, _| b.call(Func::Sqrt, x));
    let e = jac_at(&d, [0.0, 0.0]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::DomainEvaluationError);
    assert_eq!(e.diagnostics[0].entity.as_deref(), Some("equation 1"));
    // x^y with x = 0 has no derivative in y.
    let d = build(&|b, x, y| b.pow(x, y));
    assert!(jac_at(&d, [0.0, 2.0]).is_err());
    // abs at 0: subgradient 0 by convention (A-9).
    let d = build(&|b, x, _| b.call(Func::Abs, x));
    assert_eq!(jac_at(&d, [0.0, 0.0]).unwrap(), vec![0.0]);
    // x^2 at 0 and x^3 at 0 are fine.
    let d = build(&|b, x, _| {
        let k = b.num(3.0);
        b.pow(x, k)
    });
    assert_eq!(jac_at(&d, [0.0, 0.0]).unwrap(), vec![0.0]);
}

/// Review R-10: the partials are cached per swept point. A non-finite partial must still be
/// an error only where the reverse sweep reaches it, and a reused workspace must give exactly
/// the values a fresh one gives when the point changes back and forth.
#[test]
fn cached_partials_keep_lazy_errors_and_follow_the_point() {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let y = b.variable("y", 0.0, None, None);
    let (xe, ye) = (b.var(x), b.var(y));
    let s = b.call(Func::Sqrt, xe);
    let e = b.mul(ye, s);
    let z = b.num(0.0);
    b.equal(e, z, origin("equation 1", Some("source text")));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let nnz = d.jacobian_pattern().nnz();
    let jac = |ws: &mut _, x: [f64; 2]| {
        let mut r = [0.0];
        let mut j = vec![0.0; nnz];
        d.jacobian_values(&x, &[], ws, &mut r, &mut j).map(|_| j)
    };
    let hess = |ws: &mut _, x: [f64; 2]| {
        let mut h = vec![0.0; d.hessian_pattern().nnz()];
        d.hessian_values(&x, &[], 0.0, &[1.0], ws, &mut h)
            .map(|_| h)
    };
    let mut ws = d.workspace();
    // y = 0: the sqrt node gets a zero adjoint, so sqrt'(0) = inf is never used.
    assert!(jac(&mut ws, [0.0, 0.0]).is_ok());
    // y ≠ 0 at the same x reaches it: an error, also after the cache was filled.
    assert!(jac(&mut ws, [0.0, 1.0]).is_err());
    assert!(hess(&mut ws, [0.0, 1.0]).is_err());
    // Moving between points in one workspace gives bitwise the fresh-workspace values.
    for p in [[4.0, 3.0], [0.25, -2.0], [4.0, 3.0]] {
        let (j1, h1) = (jac(&mut ws, p).unwrap(), hess(&mut ws, p).unwrap());
        let mut fresh = d.workspace();
        let (j2, h2) = (jac(&mut fresh, p).unwrap(), hess(&mut fresh, p).unwrap());
        assert_eq!(j1, j2);
        assert_eq!(h1, h2);
    }
    // Spot value: ∂/∂x (y √x) = y / (2√x) = 3/4 at (4, 3).
    let j = jac(&mut ws, [4.0, 3.0]).unwrap();
    assert!(j.contains(&0.75));
}

#[test]
fn dimension_errors() {
    let c = random_case(7, 3, 2, 3);
    let mut ws = c.d.workspace();
    let mut g = vec![0.0; 2];
    let e =
        c.d.objective_gradient(&c.x, &c.p, &mut ws, &mut g)
            .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::DimensionMismatch);
}

/// Builds `f(x, y) = 0` as the only constraint of a two-variable model.
fn one_constraint(f: &dyn Fn(&mut ModelBuilder, ExprId, ExprId) -> ExprId) -> DiffModel {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let y = b.variable("y", 0.0, None, None);
    let (xe, ye) = (b.var(x), b.var(y));
    let e = f(&mut b, xe, ye);
    let z = b.num(0.0);
    b.equal(e, z, origin("equation 1", Some("source text")));
    DiffModel::new(CompiledModel::new(b.finish()).unwrap())
}

fn jacobian_at(d: &DiffModel, x: [f64; 2]) -> Result<Vec<f64>, gekko_rs_core::ModelError> {
    let mut ws = d.workspace();
    let mut r = [0.0];
    let mut j = vec![0.0; d.jacobian_pattern().nnz()];
    d.jacobian_values(&x, &[], &mut ws, &mut r, &mut j)
        .map(|_| j)
}

fn hessian_at(d: &DiffModel, x: [f64; 2]) -> Result<Vec<f64>, gekko_rs_core::ModelError> {
    let mut ws = d.workspace();
    let mut h = vec![0.0; d.hessian_pattern().nnz()];
    d.hessian_values(&x, &[], 0.0, &[1.0], &mut ws, &mut h)
        .map(|_| h)
}

/// x^y at (1e308, 1) is finite (1e308) but d/dy = x^y ln x = 1e308 * 709.78 overflows: the
/// error must name the second operand and not clamp.
#[test]
fn pow_with_an_overflowing_exponent_partial_names_the_second_operand() {
    let d = one_constraint(&|b, x, y| b.pow(x, y));
    let e = jacobian_at(&d, [1e308, 1.0]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::DomainEvaluationError);
    assert!(e.to_string().contains("second operand"), "{e}");
}

/// d/dx x^y at y = 1 is exactly 1, and d/dy = x ln x. At x = 3: 1 and 3 ln 3.
#[test]
fn pow_with_a_variable_exponent_of_one_has_the_analytic_partials() {
    let d = one_constraint(&|b, x, y| b.pow(x, y));
    let j = jacobian_at(&d, [3.0, 1.0]).unwrap();
    assert_eq!(j.len(), 2);
    close(j[0], 1.0, 1.0, "d/dx x^1");
    close(j[1], 3.0 * 3.0f64.ln(), 1.0, "d/dy x^y at y=1");
}

/// ln x at x = 1e-200: first derivative 1e200 is finite, the second derivative -1/x^2 is -inf, so
/// the Hessian sweep must report the first operand at second order.
#[test]
fn second_order_overflow_of_the_first_operand_is_an_error() {
    let d = one_constraint(&|b, x, _| b.call(Func::Log, x));
    let e = hessian_at(&d, [1e-200, 0.0]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::DomainEvaluationError);
    assert!(
        e.to_string().contains("first operand (second order)"),
        "{e}"
    );
}

/// x / y at y = 1e-110: y^3 underflows to 0 in the second derivative d2/dy2 = 2x/y^3.
#[test]
fn second_order_overflow_of_the_second_operand_is_an_error() {
    let d = one_constraint(&|b, x, y| b.div(x, y));
    let e = hessian_at(&d, [1.0, 1e-110]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::DomainEvaluationError);
    assert!(
        e.to_string().contains("second operand (second order)"),
        "{e}"
    );
}

/// The sweep counter advances only when the evaluation point changes.
#[test]
fn workspace_counts_sweeps_per_distinct_point() {
    let d = one_constraint(&|b, x, y| b.mul(x, y));
    let mut ws = d.workspace();
    assert_eq!(ws.sweeps(), 0);
    let mut r = [0.0];
    let mut j = vec![0.0; d.jacobian_pattern().nnz()];
    d.jacobian_values(&[1.0, 2.0], &[], &mut ws, &mut r, &mut j)
        .unwrap();
    assert_eq!(ws.sweeps(), 1);
    d.jacobian_values(&[1.0, 2.0], &[], &mut ws, &mut r, &mut j)
        .unwrap();
    assert_eq!(ws.sweeps(), 1, "same point reuses the sweep");
    d.jacobian_values(&[1.5, 2.0], &[], &mut ws, &mut r, &mut j)
        .unwrap();
    assert_eq!(ws.sweeps(), 2);
}

/// A piecewise-linear table over knots 1e-320 apart has an infinite slope although its value at
/// the midpoint is finite (0.5): the error must name the table call.
#[test]
fn infinite_table_slope_names_the_table_in_the_error() {
    use gekko_rs_core::Table;
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let t = b.add_table(Table::piecewise_linear(vec![0.0, 1e-320], vec![0.0, 1.0]).unwrap());
    let xe = b.var(x);
    let e = b.table1(t, xe);
    let z = b.num(0.0);
    b.equal(e, z, origin("equation 1", Some("source text")));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let mut ws = d.workspace();
    let mut r = [0.0];
    let mut j = vec![0.0; d.jacobian_pattern().nnz()];
    let err = d
        .jacobian_values(&[5e-321], &[], &mut ws, &mut r, &mut j)
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DomainEvaluationError);
    assert!(err.to_string().contains("table0"), "{err}");
}

#[test]
fn chained_intermediate_sensitivities_match_finite_differences() {
    // w0 = exp(x0 * x1), w1 = sin(w0) + x1^2, w2 = log(w1 + 5.0) * w0
    let mut b = ModelBuilder::new();
    let x0 = b.variable("x0", 0.7, None, None);
    let x1 = b.variable("x1", 1.1, None, None);
    let (e0, e1) = (b.var(x0), b.var(x1));

    let prod = b.mul(e0, e1);
    let w0_expr = b.call(Func::Exp, prod);
    let w0 = b.intermediate("w0", w0_expr);

    let sw0 = b.call(Func::Sin, b.inter(w0));
    let x1_sq = b.mul(e1, e1);
    let w1_expr = b.add(sw0, x1_sq);
    let w1 = b.intermediate("w1", w1_expr);

    let five = b.num(5.0);
    let w1_p5 = b.add(b.inter(w1), five);
    let lw1 = b.call(Func::Log, w1_p5);
    let w2_expr = b.mul(lw1, b.inter(w0));
    let w2 = b.intermediate("w2", w2_expr);

    // Unused pure-constant intermediate to ensure empty rows work cleanly.
    let c42 = b.num(42.0);
    let _w3 = b.intermediate("w3", c42);

    b.objective(b.inter(w2), Sense::Minimize, origin("obj", None));
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let mut ws = d.workspace();

    let x = [0.7, 1.1];
    let mut w = [0.0; 4];
    let mut ijac = vec![0.0; d.intermediate_jacobian_pattern().nnz()];
    d.intermediate_jacobian_values(&x, &[], &mut ws, &mut w, &mut ijac)
        .unwrap();

    // Check values against evaluate_intermediates on the same cached sweep.
    let mut w_cached = [0.0; 4];
    d.evaluate_intermediates(&x, &[], &mut ws, &mut w_cached)
        .unwrap();
    assert_eq!(w, w_cached);
    assert_eq!(ws.sweeps(), 1);
    assert_eq!(w[3], 42.0);

    // Compare dw/dx against 4th-order central finite differences.
    let pat = d.intermediate_jacobian_pattern();
    assert_eq!(pat.nrows, 4);
    assert_eq!(pat.row(3).len(), 0);
    for col in 0..2 {
        let h = 1e-4;
        let eval_at = |delta: f64| {
            let mut xp = x;
            xp[col] += delta;
            d.compiled().evaluate_intermediates(&xp, &[]).unwrap()
        };
        let fm2 = eval_at(-2.0 * h);
        let fm1 = eval_at(-h);
        let fp1 = eval_at(h);
        let fp2 = eval_at(2.0 * h);
        for row in 0..4 {
            let fd = (fm2[row] - 8.0 * fm1[row] + 8.0 * fp1[row] - fp2[row]) / (12.0 * h);
            let ad = pat.find(row, col as u32).map(|k| ijac[k]).unwrap_or(0.0);
            assert!(
                (ad - fd).abs() <= 1e-8 * fd.abs().max(1.0),
                "dw[{row}]/dx[{col}]: ad={ad}, fd={fd}"
            );
        }
    }

    // Verify intermediate_jvp matches (dw/dx) * dir.
    let dir = [0.35, -0.82];
    let mut jvp = [0.0; 4];
    d.intermediate_jvp(&x, &[], &dir, &mut ws, &mut jvp)
        .unwrap();
    for row in 0..4 {
        let mut expected = 0.0;
        for k in pat.row_ptr[row]..pat.row_ptr[row + 1] {
            expected += ijac[k] * dir[pat.col_idx[k] as usize];
        }
        assert!((jvp[row] - expected).abs() <= 1e-13 * expected.abs().max(1.0));
    }
}

#[test]
fn shared_intermediates_trigger_cpr_forward_jacobian_and_match_fd() {
    // 4 variables feeding a deep shared nonlinear intermediate chain used by 20 constraints.
    // Row-reverse would traverse the intermediate chain 20 times; CPR forward coloring traverses
    // the live tape only 4 times (1 per color)!
    let mut b = ModelBuilder::new();
    let xs: Vec<_> = (0..4)
        .map(|i| b.variable(format!("x{i}"), 0.5 + 0.2 * i as f64, None, None))
        .collect();
    let xe: Vec<_> = xs.iter().map(|&v| b.var(v)).collect();

    // Build a 12-stage shared nonlinear intermediate chain.
    let mut acc = b.add(xe[0], xe[1]);
    let mut prev = b.intermediate("w0", acc);
    for stage in 1..12 {
        let v = xe[stage % 4];
        let prev_e = b.inter(prev);
        let s = b.call(Func::Sin, prev_e);
        let c01 = b.num(0.1);
        let scaled = b.mul(c01, v);
        let e = b.call(Func::Exp, scaled);
        let prod = b.mul(e, prev_e);
        let next = b.add(s, prod);
        acc = next;
        prev = b.intermediate(format!("w{stage}"), acc);
    }
    let shared = b.inter(prev);

    // 20 constraints all referencing the deep shared intermediate.
    for r in 0..20 {
        let coeff = b.num(1.0 + 0.1 * r as f64);
        let term = b.mul(coeff, shared);
        let lin_c = b.num(0.25 * (r as f64 + 1.0));
        let lin = b.mul(lin_c, xe[r % 4]);
        let lhs = b.add(term, lin);
        let rhs = b.num(r as f64);
        b.equal(lhs, rhs, origin(format!("eq{r}"), None));
    }

    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    assert!(
        d.jacobian_uses_forward_coloring(),
        "shared intermediates across 20 rows over 4 vars should select CPR forward Jacobian"
    );
    assert_eq!(d.jacobian_colors(), 4);

    let x = [0.6, 0.8, 1.0, 1.2];
    let mut ws = d.workspace();
    let mut c = vec![0.0; 20];
    let mut jac = vec![0.0; d.jacobian_pattern().nnz()];
    d.jacobian_values(&x, &[], &mut ws, &mut c, &mut jac)
        .unwrap();

    // Validate every CSR entry against 4th-order finite differences and JVP.
    let pat = d.jacobian_pattern();
    for col in 0..4 {
        let h = 1e-4;
        let eval_at = |delta: f64| {
            let mut xp = x;
            xp[col] += delta;
            d.compiled().evaluate_constraints(&xp, &[]).unwrap()
        };
        let fm2 = eval_at(-2.0 * h);
        let fm1 = eval_at(-h);
        let fp1 = eval_at(h);
        let fp2 = eval_at(2.0 * h);
        for row in 0..20 {
            let fd = (fm2[row] - 8.0 * fm1[row] + 8.0 * fp1[row] - fp2[row]) / (12.0 * h);
            let ad = pat.find(row, col as u32).map(|k| jac[k]).unwrap_or(0.0);
            assert!(
                (ad - fd).abs() <= 1e-8 * fd.abs().max(1.0),
                "J[{row},{col}]: ad={ad}, fd={fd}"
            );
        }
    }

    let dir = [0.3, -0.5, 0.7, -0.2];
    let mut jvp = vec![0.0; 20];
    d.jvp(&x, &[], &dir, &mut ws, &mut jvp).unwrap();
    for row in 0..20 {
        let mut expected = 0.0;
        for k in pat.row_ptr[row]..pat.row_ptr[row + 1] {
            expected += jac[k] * dir[pat.col_idx[k] as usize];
        }
        assert!((jvp[row] - expected).abs() <= 1e-12 * expected.abs().max(1.0));
    }
}
