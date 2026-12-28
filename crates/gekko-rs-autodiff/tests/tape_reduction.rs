//! Mathematical equivalence tests verifying that tape reductions preserve exact values,
//! gradients, Jacobians, and Hessians across `DiffModel` while shrinking tape size, eliminating
//! phantom sparsity, and unlocking QP detection.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, Func};

fn compare_all_derivatives(model: gekko_rs_core::Model, points: &[(&[f64], &[f64])]) {
    let unred = DiffModel::new(CompiledModel::new_unreduced(model.clone()).unwrap());
    let red = DiffModel::new(CompiledModel::new(model).unwrap());
    let n = unred.compiled().model().variables.len();
    let m = unred.compiled().model().constraints.len();

    let mut ws_u = unred.workspace();
    let mut ws_r = red.workspace();
    let mut gu = vec![0.0; n];
    let mut gr = vec![0.0; n];
    let mut cu = vec![0.0; m];
    let mut cr = vec![0.0; m];
    let mut ju = vec![0.0; unred.jacobian_pattern().nnz()];
    let mut jr = vec![0.0; red.jacobian_pattern().nnz()];
    let mut hu = vec![0.0; unred.hessian_pattern().nnz()];
    let mut hr = vec![0.0; red.hessian_pattern().nnz()];

    let lambda: Vec<f64> = (0..m).map(|i| 0.7 - 0.3 * (i as f64)).collect();

    for &(x, p) in points {
        let fu = unred.objective_gradient(x, p, &mut ws_u, &mut gu).unwrap();
        let fr = red.objective_gradient(x, p, &mut ws_r, &mut gr).unwrap();
        assert!(
            (fu - fr).abs() <= 1e-12 * fu.abs().max(fr.abs()).max(1.0),
            "obj mismatch: unred={fu}, red={fr}"
        );
        for i in 0..n {
            assert!(
                (gu[i] - gr[i]).abs() <= 1e-12 * gu[i].abs().max(gr[i].abs()).max(1.0),
                "grad[{i}] mismatch: unred={}, red={}",
                gu[i],
                gr[i]
            );
        }

        unred
            .jacobian_values(x, p, &mut ws_u, &mut cu, &mut ju)
            .unwrap();
        red.jacobian_values(x, p, &mut ws_r, &mut cr, &mut jr)
            .unwrap();
        for i in 0..m {
            assert!(
                (cu[i] - cr[i]).abs() <= 1e-12 * cu[i].abs().max(cr[i].abs()).max(1.0),
                "con[{i}] mismatch: unred={}, red={}",
                cu[i],
                cr[i]
            );
        }
        // Compare dense Jacobian entries (red may have fewer structural nonzeros where terms canceled).
        let mut dense_ju = vec![vec![0.0; n]; m];
        let mut dense_jr = vec![vec![0.0; n]; m];
        let (rows_u, cols_u) = unred.jacobian_pattern().coordinates();
        for ((&r, &c), &v) in rows_u.iter().zip(&cols_u).zip(&ju) {
            dense_ju[r as usize][c as usize] = v;
        }
        let (rows_r, cols_r) = red.jacobian_pattern().coordinates();
        for ((&r, &c), &v) in rows_r.iter().zip(&cols_r).zip(&jr) {
            dense_jr[r as usize][c as usize] = v;
        }
        for i in 0..m {
            for j in 0..n {
                let a = dense_ju[i][j];
                let b = dense_jr[i][j];
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0),
                    "J[{i},{j}] mismatch: unred={a}, red={b}"
                );
            }
        }

        unred
            .hessian_values(x, p, 1.0, &lambda, &mut ws_u, &mut hu)
            .unwrap();
        red.hessian_values(x, p, 1.0, &lambda, &mut ws_r, &mut hr)
            .unwrap();
        let mut dense_hu = vec![vec![0.0; n]; n];
        let mut dense_hr = vec![vec![0.0; n]; n];
        let (hrows_u, hcols_u) = unred.hessian_pattern().coordinates();
        for ((&r, &c), &v) in hrows_u.iter().zip(&hcols_u).zip(&hu) {
            dense_hu[r as usize][c as usize] = v;
        }
        let (hrows_r, hcols_r) = red.hessian_pattern().coordinates();
        for ((&r, &c), &v) in hrows_r.iter().zip(&hcols_r).zip(&hr) {
            dense_hr[r as usize][c as usize] = v;
        }
        for i in 0..n {
            for j in 0..=i {
                let a = dense_hu[i][j];
                let b = dense_hr[i][j];
                assert!(
                    (a - b).abs() <= 1e-11 * a.abs().max(b.abs()).max(1.0),
                    "H[{i},{j}] mismatch: unred={a}, red={b}"
                );
            }
        }
    }
}

#[test]
fn reduced_derivatives_match_unreduced_on_rich_nonlinear_model() {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 1.2, Some(0.1), None);
    let y = b.variable("y", 0.8, Some(0.1), None);
    let z = b.variable("z", -0.6, None, None);
    let p = b.parameter("p", 2.0, None, None);
    let (xe, ye, ze, pe) = (b.var(x), b.var(y), b.var(z), b.param(p));

    let zero = b.num(0.0);
    let two = b.num(2.0);
    let three = b.num(3.0);
    let four = b.num(4.0);
    let half = b.num(0.5);
    let mhalf = b.num(-0.5);
    let m1 = b.num(-1.0);
    let m2 = b.num(-2.0);

    // Objective combining powers, trig symmetries, log(exp), division by const, linear merges, CSE.
    let t1 = b.pow(xe, two);
    let t2 = b.pow(ye, three);
    let t3 = b.pow(ze, four);
    let t4 = b.pow(xe, half);
    let t5 = b.pow(ye, mhalf);
    let t6 = b.pow(xe, m1);
    let t7 = b.pow(ye, m2);
    let nz = b.neg(ze);
    let t8 = b.call(Func::Cos, nz);
    let t9 = b.call(Func::Sin, nz);
    let ez = b.call(Func::Exp, ze);
    let t10 = b.call(Func::Log, ez);
    let t11 = b.div(xe, two);
    let t12 = b.div(xe, two);
    let t13 = b.add(t11, t12);
    let tz = b.call(Func::Tanh, ze);
    let t14 = b.mul(zero, tz);

    let mut obj = b.add(t1, t2);
    for t in [t3, t4, t5, t6, t7, t8, t9, t10, t13, t14] {
        obj = b.add(obj, t);
    }
    b.objective(obj, Sense::Minimize, origin("obj", None));

    // Constraint 1: commutative CSE + parameter scaling + division reassociation.
    let xpy = b.add(xe, ye);
    let ypx = b.add(ye, xe);
    let prod = b.mul(xpy, ypx);
    let p_scaled = b.mul(pe, prod);
    let half_z = b.div(ze, two);
    let lhs1 = b.add(p_scaled, half_z);
    b.equal(lhs1, three, origin("c1", None));

    // Constraint 2: odd/even cancellations + abs(exp(z)).
    let aez = b.call(Func::Abs, ez);
    let nxe = b.neg(xe);
    let nye = b.neg(ye);
    let neg_prod = b.mul(nxe, nye);
    let c2 = b.add(aez, neg_prod);
    b.less_equal(c2, four, origin("c2", None));

    let model = b.finish();
    let unred = CompiledModel::new_unreduced(model.clone()).unwrap();
    let red = CompiledModel::new(model.clone()).unwrap();
    assert!(
        red.tape_len() < unred.tape_len(),
        "expected smaller reduced tape: red={} vs unred={}",
        red.tape_len(),
        unred.tape_len()
    );
    compare_all_derivatives(
        model,
        &[
            (&[1.2, 0.8, -0.6], &[2.0]),
            (&[0.5, 2.1, 1.4], &[-1.5]),
            (&[3.0, 0.3, 0.0], &[0.5]),
        ],
    );
}

#[test]
fn tape_reduction_eliminates_phantom_sparsity_and_unlocks_qp_detection() {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 1.0, None, None);
    let y = b.variable("y", 2.0, None, None);
    let (xe, ye) = (b.var(x), b.var(y));
    let zero = b.num(0.0);
    let two = b.num(2.0);
    let three = b.num(3.0);
    let five = b.num(5.0);

    // Objective: x^2 + 0 * sin(y) + (sin(y) + sin(-y)) + log(exp(y))
    // Unreduced looks non-quadratic; reduced is exact QP `x*x + y`!
    let x2 = b.pow(xe, two);
    let sy = b.call(Func::Sin, ye);
    let nye = b.neg(ye);
    let sny = b.call(Func::Sin, nye);
    let zsy = b.mul(zero, sy);
    let odd_cancel = b.add(sy, sny);
    let ey = b.call(Func::Exp, ye);
    let ley = b.call(Func::Log, ey);
    let f1 = b.add(x2, zsy);
    let f2 = b.add(f1, odd_cancel);
    let f = b.add(f2, ley);
    b.objective(f, Sense::Minimize, origin("obj", None));

    // Constraint: (x + 2*y) + (y^3 - y^3) = 5  -> linear `x + 2*y - 5 = 0`!
    let y3 = b.pow(ye, three);
    let cancel_y3 = b.sub(y3, y3);
    let two_y = b.mul(two, ye);
    let lin = b.add(xe, two_y);
    let lhs = b.add(lin, cancel_y3);
    b.equal(lhs, five, origin("c1", None));

    let model = b.finish();
    let d_unred = DiffModel::new(CompiledModel::new_unreduced(model.clone()).unwrap());
    let d_red = DiffModel::new(CompiledModel::new(model.clone()).unwrap());

    assert!(!d_unred.is_qp(), "unreduced tape contains sin/exp/y^3");
    assert!(
        d_red.is_qp(),
        "reduced tape must be recognized as exact QP!"
    );
    assert!(d_red.hessian_pattern().nnz() < d_unred.hessian_pattern().nnz());

    compare_all_derivatives(model, &[(&[1.0, 2.0], &[]), (&[-0.5, 3.2], &[])]);
}
