//! Data-defined functions: splines through tabulated data (ADR-0015).
//!
//! A [`Table`] is a smooth function of one or two arguments given by numbers, not by an
//! expression. Expressions call it with [`crate::Node::Table1`] / [`crate::Node::Table2`]; the
//! evaluator and the derivative passes ask the table for its value and its first and second
//! partial derivatives at a point.
//!
//! * [`Table::NaturalCubic`] — a cubic interpolating spline with second derivative zero at both
//!   end points: the natural spline ([`Table::natural_cubic`]) or APMonitor's variant of it
//!   ([`Table::apmonitor_cubic`], what GEKKO's `m.cspline` gets by default). Outside the data range the first and last cubic pieces are continued
//!   (contracts A-29). Reference: de Boor, *A Practical Guide to Splines* (2001), ch. IV; the
//!   tridiagonal system is solved by the Thomas algorithm (Golub & Van Loan, *Matrix
//!   Computations*, §4.3.6), which is stable here because the matrix is strictly diagonally
//!   dominant.
//! * [`Table::BSpline2`] — a tensor-product B-spline given by knots and coefficients, in the
//!   convention of FITPACK's `bispev` (Dierckx, *Curve and Surface Fitting with Splines*, 1993):
//!   coefficient `c[i * (ny - ky - 1) + j]` multiplies `B_i,kx(x) B_j,ky(y)`, and arguments are
//!   clamped to `[t[k], t[n - k - 1]]`, so the surface is constant outside (contracts A-30).
//!   As in APMonitor, the partial derivatives outside are those at the clamped point, not zero:
//!   a convention that keeps the search moving toward the bounds the way APMonitor's does. The
//!   basis functions and their derivatives use the Cox–de Boor recursion as in Piegl & Tiller,
//!   *The NURBS Book* (1997), algorithm A2.3.

use crate::diag::{Diagnostic, ErrorKind, ModelError};

/// Index of a table in [`crate::Model::tables`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TableId(pub u32);

impl TableId {
    /// Position in [`crate::Model::tables`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A data-defined function.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Table {
    /// Cubic spline through `(x[i], y[i])`, `x` strictly increasing; `m` holds the second
    /// derivatives at the data points (`m[0] = m[n-1] = 0`), and each piece is the cubic with
    /// those end values and end second derivatives. Built by [`Table::natural_cubic`] (the
    /// natural spline, C²) or [`Table::apmonitor_cubic`] (APMonitor's spline, whose first
    /// derivative jumps at the points when they are unequally spaced).
    NaturalCubic {
        /// Abscissae, strictly increasing, at least 2.
        x: Vec<f64>,
        /// Ordinates.
        y: Vec<f64>,
        /// Second derivatives at `x`.
        m: Vec<f64>,
    },
    /// Piecewise-linear interpolant through `(x[i], y[i])`, `x` strictly increasing; the first
    /// and last segments continue outside the data (contracts A-32). Not differentiable at the
    /// interior break points: there the slope of the segment to the right is used.
    PiecewiseLinear {
        /// Abscissae, strictly increasing, at least 2.
        x: Vec<f64>,
        /// Ordinates.
        y: Vec<f64>,
    },
    /// Tensor-product B-spline `z(x, y)` of degrees `kx`, `ky` (FITPACK convention).
    BSpline2 {
        /// Knots in x (non-decreasing).
        tx: Vec<f64>,
        /// Knots in y (non-decreasing).
        ty: Vec<f64>,
        /// Coefficients, `(tx.len() - kx - 1) * (ty.len() - ky - 1)`, x-major.
        c: Vec<f64>,
        /// Degree in x.
        kx: usize,
        /// Degree in y.
        ky: usize,
    },
}

/// Value and first/second partial derivatives of a two-argument table at a point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Partials2 {
    /// `z`
    pub v: f64,
    /// `∂z/∂x`
    pub dx: f64,
    /// `∂z/∂y`
    pub dy: f64,
    /// `∂²z/∂x²`
    pub dxx: f64,
    /// `∂²z/∂x∂y`
    pub dxy: f64,
    /// `∂²z/∂y²`
    pub dyy: f64,
}

/// Value and partial derivatives up to third order of a two-argument table at a point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Partials3 {
    /// `z`
    pub v: f64,
    /// `∂z/∂x`
    pub dx: f64,
    /// `∂z/∂y`
    pub dy: f64,
    /// `∂²z/∂x²`
    pub dxx: f64,
    /// `∂²z/∂x∂y`
    pub dxy: f64,
    /// `∂²z/∂y²`
    pub dyy: f64,
    /// `∂³z/∂x³`
    pub dxxx: f64,
    /// `∂³z/∂x²∂y`
    pub dxxy: f64,
    /// `∂³z/∂x∂y²`
    pub dxyy: f64,
    /// `∂³z/∂y³`
    pub dyyy: f64,
}

fn invalid(msg: String) -> ModelError {
    Diagnostic::new(ErrorKind::InvalidModel, msg).into()
}

impl Table {
    /// Natural cubic spline through the points, which must have strictly increasing, finite `x`
    /// and finite `y` (at least two points).
    pub fn natural_cubic(x: Vec<f64>, y: Vec<f64>) -> Result<Table, ModelError> {
        check_points(&x, &y, "a cubic spline")?;
        let n = x.len();
        let mut m = vec![0.0; n];
        if n > 2 {
            // Interior equations i = 1..n-2:
            // h[i-1] m[i-1] + 2 (h[i-1] + h[i]) m[i] + h[i] m[i+1] = 6 (s[i] - s[i-1]).
            let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
            let s: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
            let k = n - 2;
            let mut diag: Vec<f64> = (1..=k).map(|i| 2.0 * (h[i - 1] + h[i])).collect();
            let mut rhs: Vec<f64> = (1..=k).map(|i| 6.0 * (s[i] - s[i - 1])).collect();
            // Thomas algorithm: sub-diagonal h[i-1] (row i, i >= 2), super-diagonal h[i].
            for r in 1..k {
                let w = h[r] / diag[r - 1];
                diag[r] -= w * h[r];
                rhs[r] -= w * rhs[r - 1];
            }
            m[k] = rhs[k - 1] / diag[k - 1];
            for r in (0..k - 1).rev() {
                m[r + 1] = (rhs[r] - h[r + 1] * m[r + 2]) / diag[r];
            }
        }
        Ok(Table::NaturalCubic { x, y, m })
    }

    /// The cubic spline APMonitor 1.0.3 builds for GEKKO's `m.cspline` (contracts A-29).
    ///
    /// Same representation as [`Self::natural_cubic`] (cubic pieces through the points, second
    /// derivatives `m` at the points, `m[0] = m[n-1] = 0`), but `m` solves APMonitor's system,
    /// whose off-diagonal coefficients are taken one interval further out than the natural
    /// spline's:
    ///
    /// ```text
    /// h[i-2] m[i-1] + 2 (h[i-1] + h[i]) m[i] + h[i+1] m[i+1] = 6 (s[i] - s[i-1]),  i = 1..n-2
    /// ```
    ///
    /// (`h[i-2]` and `h[i+1]` where the natural spline has `h[i-1]` and `h[i]`; the terms that
    /// would need `h[-1]` or `h[n-1]` multiply `m[0] = 0` or `m[n-1] = 0`). For equally spaced
    /// points the two systems are the same. Otherwise the spline still interpolates the points
    /// and has a continuous second derivative, but its first derivative jumps at interior
    /// points. Found by probing APMonitor (`tools/reference/probes/cspline_nonuniform_probe.py`,
    /// docs/numerical/object-data.md): this reproduces its values to 5e-10 on two data sets with
    /// unequal spacing, where the natural spline differs by up to 0.06.
    ///
    /// The matrix is tridiagonal but not symmetric and need not be diagonally dominant, so it is
    /// solved by Gaussian elimination with partial pivoting (as LAPACK `dgtsv`; Golub & Van
    /// Loan, *Matrix Computations*, §4.3.3). An exactly singular system is an error.
    pub fn apmonitor_cubic(x: Vec<f64>, y: Vec<f64>) -> Result<Table, ModelError> {
        check_points(&x, &y, "a cubic spline")?;
        let n = x.len();
        let mut m = vec![0.0; n];
        if n > 2 {
            let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
            let s: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
            // Unknowns m[1..=n-2] as u[0..k]; row r is equation i = r + 1.
            let k = n - 2;
            let mut sub: Vec<f64> = (0..k)
                .map(|r| if r >= 1 { h[r - 1] } else { 0.0 })
                .collect();
            let mut dia: Vec<f64> = (0..k).map(|r| 2.0 * (h[r] + h[r + 1])).collect();
            let mut sup: Vec<f64> = (0..k)
                .map(|r| if r + 1 < k { h[r + 2] } else { 0.0 })
                .collect();
            let mut sup2 = vec![0.0; k];
            let mut rhs: Vec<f64> = (0..k).map(|r| 6.0 * (s[r + 1] - s[r])).collect();
            for r in 0..k {
                if r + 1 < k && sub[r + 1].abs() > dia[r].abs() {
                    // Swap rows r and r + 1 (row r + 1 has entries in columns r, r+1, r+2).
                    let (a, b, c) = (sub[r + 1], dia[r + 1], sup[r + 1]);
                    sub[r + 1] = dia[r];
                    dia[r + 1] = sup[r];
                    sup[r + 1] = sup2[r];
                    dia[r] = a;
                    sup[r] = b;
                    sup2[r] = c;
                    rhs.swap(r, r + 1);
                }
                if dia[r] == 0.0 {
                    return Err(invalid(
                        "the cubic spline system is singular for these data points".into(),
                    ));
                }
                if r + 1 < k {
                    let w = sub[r + 1] / dia[r];
                    dia[r + 1] -= w * sup[r];
                    sup[r + 1] -= w * sup2[r];
                    rhs[r + 1] -= w * rhs[r];
                }
            }
            for r in (0..k).rev() {
                let mut v = rhs[r];
                if r + 1 < k {
                    v -= sup[r] * m[r + 2];
                }
                if r + 2 < k {
                    v -= sup2[r] * m[r + 3];
                }
                m[r + 1] = v / dia[r];
            }
        }
        Ok(Table::NaturalCubic { x, y, m })
    }

    /// Piecewise-linear interpolant through the points (same requirements as
    /// [`Self::natural_cubic`]).
    pub fn piecewise_linear(x: Vec<f64>, y: Vec<f64>) -> Result<Table, ModelError> {
        check_points(&x, &y, "a piecewise-linear function")?;
        Ok(Table::PiecewiseLinear { x, y })
    }

    /// Tensor-product B-spline from knots and coefficients (FITPACK `bispev` convention).
    pub fn bspline2(
        tx: Vec<f64>,
        ty: Vec<f64>,
        c: Vec<f64>,
        kx: usize,
        ky: usize,
    ) -> Result<Table, ModelError> {
        for (t, k, axis) in [(&tx, kx, "x"), (&ty, ky, "y")] {
            if k == 0 || k > 5 {
                return Err(invalid(format!(
                    "B-spline degree in {axis} must be 1 to 5, got {k}"
                )));
            }
            if t.len() < 2 * k + 2 {
                return Err(invalid(format!(
                    "a B-spline of degree {k} needs at least {} knots in {axis}, got {}",
                    2 * k + 2,
                    t.len()
                )));
            }
            if t.iter().any(|v| !v.is_finite()) || t.windows(2).any(|w| w[1] < w[0]) {
                return Err(invalid(format!(
                    "B-spline knots in {axis} must be finite and non-decreasing"
                )));
            }
            if t[t.len() - k - 1] <= t[k] {
                return Err(invalid(format!(
                    "B-spline knots in {axis} span an empty interval"
                )));
            }
        }
        let want = (tx.len() - kx - 1) * (ty.len() - ky - 1);
        if c.len() != want {
            return Err(invalid(format!(
                "B-spline needs {want} coefficients for {} x knots and {} y knots, got {}",
                tx.len(),
                ty.len(),
                c.len()
            )));
        }
        if c.iter().any(|v| !v.is_finite()) {
            return Err(invalid("B-spline coefficients must be finite".into()));
        }
        Ok(Table::BSpline2 { tx, ty, c, kx, ky })
    }

    /// Number of arguments (1 or 2).
    pub fn arity(&self) -> usize {
        match self {
            Table::NaturalCubic { .. } | Table::PiecewiseLinear { .. } => 1,
            Table::BSpline2 { .. } => 2,
        }
    }

    /// `(f, f', f'')` at `t` for a one-argument table.
    ///
    /// # Panics
    /// If the table takes two arguments (the compiler checks arity).
    pub fn eval1(&self, t: f64) -> (f64, f64, f64) {
        let (v, d1, d2, _) = self.eval1_d3(t);
        (v, d1, d2)
    }

    /// `(f, f', f'', f''')` at `t` for a one-argument table.
    ///
    /// # Panics
    /// If the table takes two arguments (the compiler checks arity).
    pub fn eval1_d3(&self, t: f64) -> (f64, f64, f64, f64) {
        match self {
            Table::NaturalCubic { x, y, m } => {
                let i = segment(x, t);
                let h = x[i + 1] - x[i];
                let d = t - x[i];
                let c3 = (m[i + 1] - m[i]) / (6.0 * h);
                let b = (y[i + 1] - y[i]) / h - h * (2.0 * m[i] + m[i + 1]) / 6.0;
                let v = y[i] + d * (b + d * (0.5 * m[i] + d * c3));
                let d1 = b + d * (m[i] + 3.0 * c3 * d);
                let d2 = m[i] + 6.0 * c3 * d;
                let d3 = 6.0 * c3;
                (v, d1, d2, d3)
            }
            Table::PiecewiseLinear { x, y } => {
                let i = segment(x, t);
                let slope = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
                (y[i] + slope * (t - x[i]), slope, 0.0, 0.0)
            }
            Table::BSpline2 { .. } => panic!("eval1 on a two-argument table"),
        }
    }

    /// Value and partials at `(x, y)` for a two-argument table. Outside the knot span the
    /// arguments are clamped and the partials are those at the clamped point (A-30).
    ///
    /// # Panics
    /// If the table takes one argument (the compiler checks arity).
    pub fn eval2(&self, x: f64, y: f64) -> Partials2 {
        match self {
            Table::BSpline2 { tx, ty, c, kx, ky } => {
                let (ix, bx) = basis::<3>(tx, *kx, x);
                let (iy, by) = basis::<3>(ty, *ky, y);
                let ncy = ty.len() - ky - 1;
                let mut p = Partials2::default();
                for (a, bxa) in bx.iter().enumerate() {
                    let row = (ix - kx + a) * ncy;
                    for (b, byb) in by.iter().enumerate() {
                        let w = c[row + iy - ky + b];
                        p.v += w * bxa[0] * byb[0];
                        p.dx += w * bxa[1] * byb[0];
                        p.dy += w * bxa[0] * byb[1];
                        p.dxx += w * bxa[2] * byb[0];
                        p.dxy += w * bxa[1] * byb[1];
                        p.dyy += w * bxa[0] * byb[2];
                    }
                }
                p
            }
            Table::NaturalCubic { .. } | Table::PiecewiseLinear { .. } => {
                panic!("eval2 on a one-argument table")
            }
        }
    }

    /// Value and partial derivatives up to third order at `(x, y)` for a two-argument table.
    ///
    /// # Panics
    /// If the table takes one argument (the compiler checks arity).
    pub fn eval2_d3(&self, x: f64, y: f64) -> Partials3 {
        match self {
            Table::BSpline2 { tx, ty, c, kx, ky } => {
                let (ix, bx) = basis::<4>(tx, *kx, x);
                let (iy, by) = basis::<4>(ty, *ky, y);
                let ncy = ty.len() - ky - 1;
                let mut p = Partials3::default();
                for (a, bxa) in bx.iter().enumerate() {
                    let row = (ix - kx + a) * ncy;
                    for (b, byb) in by.iter().enumerate() {
                        let w = c[row + iy - ky + b];
                        p.v += w * bxa[0] * byb[0];
                        p.dx += w * bxa[1] * byb[0];
                        p.dy += w * bxa[0] * byb[1];
                        p.dxx += w * bxa[2] * byb[0];
                        p.dxy += w * bxa[1] * byb[1];
                        p.dyy += w * bxa[0] * byb[2];
                        p.dxxx += w * bxa[3] * byb[0];
                        p.dxxy += w * bxa[2] * byb[1];
                        p.dxyy += w * bxa[1] * byb[2];
                        p.dyyy += w * bxa[0] * byb[3];
                    }
                }
                p
            }
            Table::NaturalCubic { .. } | Table::PiecewiseLinear { .. } => {
                panic!("eval2_d3 on a one-argument table")
            }
        }
    }
}

/// Piece `i` of data `x` that holds `t` (`[x[i], x[i+1])`; the end pieces continue outside).
fn segment(x: &[f64], t: f64) -> usize {
    match x.partition_point(|&v| v <= t) {
        0 => 0,
        p => (p - 1).min(x.len() - 2),
    }
}

/// At least two finite points with strictly increasing x.
fn check_points(x: &[f64], y: &[f64], what: &str) -> Result<(), ModelError> {
    let n = x.len();
    if n != y.len() {
        return Err(invalid(format!(
            "{what} has {n} x values and {} y values",
            y.len()
        )));
    }
    if n < 2 {
        return Err(invalid(format!(
            "{what} needs at least 2 data points, got {n}"
        )));
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(invalid(format!("the data of {what} must be finite")));
    }
    if let Some(w) = x.windows(2).find(|w| w[1] <= w[0]) {
        return Err(invalid(format!(
            "the x data of {what} must be strictly increasing (got {} then {})",
            w[0], w[1]
        )));
    }
    Ok(())
}

/// Knot span `l` and the values of the `k + 1` non-zero basis functions `B_{l-k..=l}` at `u`
/// (see [`basis`]).
pub(crate) fn basis_values(t: &[f64], k: usize, u: f64) -> (usize, Vec<f64>) {
    let (l, d) = basis::<1>(t, k, u);
    (l, d.into_iter().map(|v| v[0]).collect())
}

/// Knot span `l` (`t[l] <= u < t[l+1]`, `k <= l <= n-k-2`) of the clamped argument and the
/// `k + 1` non-zero basis functions `B_{l-k..=l}` with their derivatives up to order `M - 1`.
fn basis<const M: usize>(t: &[f64], k: usize, u: f64) -> (usize, Vec<[f64; M]>) {
    let n = t.len();
    let u = u.clamp(t[k], t[n - k - 1]);
    // Largest l in k..=n-k-2 with t[l] <= u (the last non-empty span at the right end).
    let mut l = k;
    while l + 1 < n - k - 1 && t[l + 1] <= u {
        l += 1;
    }
    // Piegl & Tiller A2.3 (DersBasisFuns) for derivatives up to order M - 1.
    let mut ndu = vec![vec![0.0; k + 1]; k + 1];
    let mut left = vec![0.0; k + 1];
    let mut right = vec![0.0; k + 1];
    ndu[0][0] = 1.0;
    for j in 1..=k {
        left[j] = u - t[l + 1 - j];
        right[j] = t[l + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = ndu[r][j - 1] / ndu[j][r];
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    let nd = (M - 1).min(k);
    let mut ders = vec![[0.0; M]; k + 1];
    for (j, d) in ders.iter_mut().enumerate() {
        d[0] = ndu[j][k];
    }
    let mut a = [vec![0.0; k + 1], vec![0.0; k + 1]];
    for r in 0..=k {
        let (mut s1, mut s2) = (0usize, 1usize);
        a[0][0] = 1.0;
        for q in 1..=nd {
            let mut d = 0.0;
            let rk = r as isize - q as isize;
            let pk = k - q;
            if r >= q {
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk as usize];
                d = a[s2][0] * ndu[rk as usize][pk];
            }
            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if (r as isize) - 1 <= pk as isize {
                q - 1
            } else {
                k - r
            };
            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][idx];
                d += a[s2][j] * ndu[idx][pk];
            }
            if r <= pk {
                a[s2][q] = -a[s1][q - 1] / ndu[pk + 1][r];
                d += a[s2][q] * ndu[r][pk];
            }
            ders[r][q] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }
    // Multiply by k!/(k-q)!.
    let mut f = k as f64;
    for q in 1..=nd {
        for d in ders.iter_mut() {
            d[q] *= f;
        }
        f *= (k - q) as f64;
    }
    (l, ders)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fd(g: impl Fn(f64) -> f64, x: f64) -> f64 {
        let h = 1e-5;
        (g(x - 2.0 * h) - 8.0 * g(x - h) + 8.0 * g(x + h) - g(x + 2.0 * h)) / (12.0 * h)
    }

    #[test]
    fn natural_cubic_reproduces_data_and_is_linear_for_linear_data() {
        let x = vec![0.0, 1.0, 2.5, 3.0, 7.0];
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v - 1.0).collect();
        let t = Table::natural_cubic(x.clone(), y.clone()).unwrap();
        for (&a, &b) in x.iter().zip(&y) {
            assert!((t.eval1(a).0 - b).abs() < 1e-13);
        }
        for u in [-3.0, 0.4, 2.7, 9.0] {
            let (v, d1, d2) = t.eval1(u);
            assert!((v - (2.0 * u - 1.0)).abs() < 1e-12, "{u}: {v}");
            assert!((d1 - 2.0).abs() < 1e-12 && d2.abs() < 1e-12);
        }
    }

    /// Independent reference: `scipy.interpolate.CubicSpline(xm, ym, bc_type="natural")` on the
    /// `gekko_examples.ipynb` cspline data (scipy 1.18.1), which also equals APMonitor's output for
    /// that example to 5e-11 (docs/numerical/object-data.md).
    #[test]
    fn natural_cubic_matches_scipy_inside_and_outside() {
        let t = Table::natural_cubic(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.1, 0.2, 0.3, 0.5, 1.0, 0.9],
        )
        .unwrap();
        for (u, want) in [
            (-1.0, -1.110_223_024_625_156_5e-16),
            (0.5, 0.149_461_722_488_038_32),
            (2.25, 0.323_400_119_617_224_87),
            (4.6, 1.000_608_612_440_191_4),
            (6.0, 0.800_000_000_000_000_3),
        ] {
            let v = t.eval1(u).0;
            assert!((v - want).abs() < 1e-12, "S({u}) = {v}, scipy {want}");
        }
    }

    #[test]
    fn natural_cubic_derivatives_match_finite_differences() {
        let t = Table::natural_cubic(
            vec![-1.0, 0.0, 0.5, 2.0, 3.0],
            vec![1.0, -0.5, 0.25, 2.0, 1.0],
        )
        .unwrap();
        for u in [-2.0, -0.7, 0.3, 1.1, 2.9, 4.0] {
            let (_, d1, d2) = t.eval1(u);
            assert!((d1 - fd(|s| t.eval1(s).0, u)).abs() < 1e-8);
            assert!((d2 - fd(|s| t.eval1(s).1, u)).abs() < 1e-7);
        }
        // Natural end conditions.
        assert!(t.eval1(-1.0).2.abs() < 1e-14 && t.eval1(3.0).2.abs() < 1e-13);
    }

    /// APMonitor's pwl values (tools/reference/probes/pwl_probe.py, IMODE 2, x = 0..6 step
    /// 0.25) are the interpolant continued linearly; checked here at the probe's points.
    #[test]
    fn piecewise_linear_matches_the_apmonitor_probe() {
        let t = Table::piecewise_linear(
            vec![1.0, 2.0, 3.0, 3.5, 4.0, 5.0],
            vec![1.0, 0.0, 2.0, 2.5, 2.8, 3.0],
        )
        .unwrap();
        for (u, want) in [
            (0.0, 2.0),
            (1.5, 0.5),
            (2.0, 0.0),
            (2.75, 1.5),
            (3.75, 2.65),
            (4.5, 2.9),
            (6.0, 3.2),
        ] {
            let (v, _, d2) = t.eval1(u);
            assert!((v - want).abs() < 1e-14, "pwl({u}) = {v}, APMonitor {want}");
            assert_eq!(d2, 0.0);
        }
        // Slope of the segment to the right at a break point, of the end segments outside.
        assert_eq!(t.eval1(2.0).1, 2.0);
        assert_eq!(t.eval1(-3.0).1, -1.0);
        assert!((t.eval1(9.0).1 - 0.2).abs() < 1e-15);
        assert!(Table::piecewise_linear(vec![1.0, 1.0], vec![0.0, 1.0]).is_err());
    }

    /// Independent reference: APMonitor 1.0.3's own values for m.cspline on unequally spaced
    /// data (tools/reference/probes/cspline_nonuniform_probe.py "small", frozen in
    /// tests/fixtures/reference/local/objects/cspline_nonuniform_small_probe.json, printed by
    /// APMonitor to 11 significant digits), inside and outside the data range.
    #[test]
    fn apmonitor_cubic_matches_the_apmonitor_probe() {
        let x = vec![0.0, 0.5, 2.0, 2.3, 4.0, 7.0];
        let y = vec![-0.5, 0.3, 0.7, 2.0, 1.0, -1.0];
        let t = Table::apmonitor_cubic(x.clone(), y.clone()).unwrap();
        for (u, want) in [
            (-2.0, 3.761_384_469_5),
            (0.25, -0.053_366_347_066),
            (1.0, -0.610_743_511_4),
            (3.0, 3.859_267_439_3),
            (5.5, -0.197_469_584_19),
            (9.0, -2.138_301_645_2),
        ] {
            let v = t.eval1(u).0;
            assert!((v - want).abs() < 1e-9, "S({u}) = {v}, APMonitor {want}");
        }
        for (&a, &b) in x.iter().zip(&y) {
            assert!((t.eval1(a).0 - b).abs() < 1e-14);
        }
        // Not the natural spline: at 1.0 SciPy's natural spline is 0.1275, 0.74 away.
        let natural = Table::natural_cubic(x, y).unwrap();
        assert!((natural.eval1(1.0).0 - t.eval1(1.0).0).abs() > 0.1);
        // Continuous second derivative, jumping first derivative at an interior point.
        let (l, r) = (t.eval1(2.0 - 1e-9), t.eval1(2.0));
        assert!((l.2 - r.2).abs() < 1e-6);
        assert!((l.1 - r.1).abs() > 0.1);
    }

    /// Equally spaced points: APMonitor's system is the natural spline's.
    #[test]
    fn apmonitor_cubic_is_natural_for_equal_spacing() {
        let x: Vec<f64> = (0..9).map(|i| 1.5 + 0.5 * i as f64).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|v: &f64| (v * 1.3).sin() + 0.1 * v * v)
            .collect();
        let a = Table::apmonitor_cubic(x.clone(), y.clone()).unwrap();
        let b = Table::natural_cubic(x, y).unwrap();
        for u in [0.0, 1.7, 2.6, 3.33, 4.9, 6.0] {
            assert!((a.eval1(u).0 - b.eval1(u).0).abs() < 1e-12);
        }
        assert!(Table::apmonitor_cubic(vec![0.0, 0.0], vec![1.0, 2.0]).is_err());
        // Two and three points (no and one interior equation).
        let two = Table::apmonitor_cubic(vec![0.0, 2.0], vec![1.0, 5.0]).unwrap();
        assert!((two.eval1(1.0).0 - 3.0).abs() < 1e-15);
        let three = Table::apmonitor_cubic(vec![0.0, 1.0, 3.0], vec![0.0, 1.0, 0.0]).unwrap();
        let nat3 = Table::natural_cubic(vec![0.0, 1.0, 3.0], vec![0.0, 1.0, 0.0]).unwrap();
        assert!((three.eval1(2.0).0 - nat3.eval1(2.0).0).abs() < 1e-14);
    }

    #[test]
    fn natural_cubic_rejects_bad_data() {
        assert!(Table::natural_cubic(vec![0.0], vec![1.0]).is_err());
        assert!(Table::natural_cubic(vec![0.0, 0.0], vec![1.0, 2.0]).is_err());
        assert!(Table::natural_cubic(vec![0.0, 1.0], vec![1.0]).is_err());
        assert!(Table::natural_cubic(vec![0.0, f64::NAN], vec![1.0, 2.0]).is_err());
    }

    /// `test_bspline.py`'s knots and coefficients represent z = x y on [-1, 1]²: a bicubic
    /// B-spline with Bézier knots reproduces the bilinear function exactly inside, and is clamped
    /// outside (APMonitor and FITPACK `bisplev` agree, docs/numerical/object-data.md).
    #[test]
    fn bspline_reproduces_xy_and_clamps() {
        let k = vec![-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
        let third = 1.0 / 3.0;
        let ctrl = [-1.0, -third, third, 1.0];
        let c: Vec<f64> = (0..16).map(|i| ctrl[i / 4] * ctrl[i % 4]).collect();
        let t = Table::bspline2(k.clone(), k, c, 3, 3).unwrap();
        for (x, y) in [(0.3, -0.7), (-1.0, 1.0), (0.99, 0.2), (1.0, 1.0)] {
            let p = t.eval2(x, y);
            assert!((p.v - x * y).abs() < 1e-14, "z({x},{y}) = {}", p.v);
            assert!((p.dx - y).abs() < 1e-13 && (p.dy - x).abs() < 1e-13);
            assert!((p.dxy - 1.0).abs() < 1e-12 && p.dxx.abs() < 1e-12 && p.dyy.abs() < 1e-12);
        }
        // Outside: the value and the partials at the clamped point (A-30).
        let p = t.eval2(3.0, -2.0);
        assert!((p.v + 1.0).abs() < 1e-14 && (p.dx + 1.0).abs() < 1e-13);
        assert!((p.dy - 1.0).abs() < 1e-13 && (p.dxy - 1.0).abs() < 1e-12);
        let p = t.eval2(0.5, -4.0);
        assert!((p.v + 0.5).abs() < 1e-14 && (p.dx + 1.0).abs() < 1e-13);
        assert!((p.dy - 0.5).abs() < 1e-13);
    }

    /// Independent reference: `scipy.interpolate.bisplev` (FITPACK) with interior knots and
    /// degrees (3, 2), values generated by docs/numerical/object-data.md's script.
    #[test]
    fn bspline_matches_fitpack_with_interior_knots() {
        let tx = vec![0.0, 0.0, 0.0, 0.0, 0.7, 2.0, 2.0, 2.0, 2.0];
        let ty = vec![0.0, 0.0, 0.0, 1.2, 2.0, 2.0, 2.0];
        let c: Vec<f64> = (0..20).map(|i| ((i * 7 % 11) as f64 - 5.0) / 3.0).collect();
        let t = Table::bspline2(tx, ty, c, 3, 2).unwrap();
        for (x, y, want) in FITPACK_POINTS {
            let v = t.eval2(x, y).v;
            assert!((v - want).abs() < 1e-12, "z({x},{y}) = {v}, FITPACK {want}");
        }
        // Partials against finite differences inside the domain.
        for (x, y) in [(0.3, 0.4), (1.1, 1.5), (1.9, 0.1)] {
            let p = t.eval2(x, y);
            assert!((p.dx - fd(|s| t.eval2(s, y).v, x)).abs() < 1e-7);
            assert!((p.dy - fd(|s| t.eval2(x, s).v, y)).abs() < 1e-7);
            assert!((p.dxx - fd(|s| t.eval2(s, y).dx, x)).abs() < 1e-6);
            assert!((p.dxy - fd(|s| t.eval2(s, y).dy, x)).abs() < 1e-6);
            assert!((p.dyy - fd(|s| t.eval2(x, s).dy, y)).abs() < 1e-6);
        }
    }

    /// `bisplev(x, y, (tx, ty, c, 3, 2))`, scipy 1.18.1.
    const FITPACK_POINTS: [(f64, f64, f64); 9] = [
        (0.3, 0.4, -0.2689497354497355),
        (1.1, 1.5, 0.4101431165604612),
        (1.9, 0.1, -0.4144278055934858),
        (0.0, 0.0, -1.6666666666666667),
        (2.0, 2.0, -1.3333333333333333),
        (0.7, 1.2, 0.34983333333333333),
        (-1.0, 0.5, -0.2662037037037037),
        (3.0, 3.0, -1.3333333333333333),
        (1.0, -2.0, -0.3646639356698528),
    ];

    #[test]
    fn bspline_rejects_bad_shapes() {
        let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert!(Table::bspline2(k.clone(), k.clone(), vec![0.0; 15], 3, 3).is_err());
        assert!(Table::bspline2(k.clone(), k.clone(), vec![0.0; 16], 0, 3).is_err());
        assert!(Table::bspline2(vec![1.0, 0.0], k, vec![0.0; 4], 1, 3).is_err());
    }

    fn invalid_message(r: Result<Table, ModelError>) -> String {
        let e = r.unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        e.to_string()
    }

    #[test]
    fn bspline_rejects_bad_knots_empty_span_and_non_finite_coefficients() {
        let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let nan_knots = vec![0.0, 0.0, 0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0];
        let m = invalid_message(Table::bspline2(nan_knots, k.clone(), vec![0.0; 16], 3, 3));
        assert!(
            m.contains("knots in x must be finite and non-decreasing"),
            "{m}"
        );
        let decreasing = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0];
        let m = invalid_message(Table::bspline2(k.clone(), decreasing, vec![0.0; 16], 3, 3));
        assert!(
            m.contains("knots in y must be finite and non-decreasing"),
            "{m}"
        );
        // t[n-k-1] = t[4] = 0 is not above t[3] = 0: the valid span is empty.
        let m = invalid_message(Table::bspline2(
            vec![0.0; 8],
            k.clone(),
            vec![0.0; 16],
            3,
            3,
        ));
        assert!(m.contains("span an empty interval"), "{m}");
        let mut c = vec![0.0; 16];
        c[5] = f64::INFINITY;
        let m = invalid_message(Table::bspline2(k.clone(), k, c, 3, 3));
        assert!(m.contains("coefficients must be finite"), "{m}");
    }

    /// Two points: the natural spline is the straight line through them (all second
    /// derivatives zero), so value 2x, slope 2 and curvature 0 at x = 0.5 (value 1).
    #[test]
    fn two_point_cubic_tables_are_straight_lines() {
        for t in [
            Table::natural_cubic(vec![0.0, 1.0], vec![0.0, 2.0]).unwrap(),
            Table::apmonitor_cubic(vec![0.0, 1.0], vec![0.0, 2.0]).unwrap(),
        ] {
            let (v, d1, d2) = t.eval1(0.5);
            assert!((v - 1.0).abs() < 1e-14 && (d1 - 2.0).abs() < 1e-14 && d2.abs() < 1e-14);
        }
    }

    #[test]
    #[should_panic(expected = "eval1 on a two-argument table")]
    fn eval1_on_a_two_argument_table_panics() {
        let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let t = Table::bspline2(k.clone(), k, vec![0.0; 16], 3, 3).unwrap();
        t.eval1(0.5);
    }

    #[test]
    #[should_panic(expected = "eval2 on a one-argument table")]
    fn eval2_on_a_one_argument_table_panics() {
        let t = Table::piecewise_linear(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
        t.eval2(0.5, 0.5);
    }

    #[test]
    fn third_derivatives_of_tables_match_finite_differences() {
        let cub = Table::natural_cubic(
            vec![-1.0, 0.0, 0.5, 2.0, 3.0],
            vec![1.0, -0.5, 0.25, 2.0, 1.0],
        )
        .unwrap();
        for u in [-2.0, -0.7, 0.3, 1.1, 2.9, 4.0] {
            let (v, d1, d2, d3) = cub.eval1_d3(u);
            let (v0, d10, d20) = cub.eval1(u);
            assert_eq!((v, d1, d2), (v0, d10, d20));
            assert!(
                (d3 - fd(|s| cub.eval1(s).2, u)).abs() < 1e-6,
                "cubic d3 at {u}"
            );
        }

        let pwl = Table::piecewise_linear(vec![0.0, 1.0, 3.0], vec![1.0, 4.0, 0.0]).unwrap();
        let (_, d1, d2, d3) = pwl.eval1_d3(0.5);
        assert_eq!((d1, d2, d3), (3.0, 0.0, 0.0));

        let tx = vec![0.0, 0.0, 0.0, 0.0, 0.7, 2.0, 2.0, 2.0, 2.0];
        let ty = vec![0.0, 0.0, 0.0, 0.0, 1.2, 2.0, 2.0, 2.0, 2.0];
        let c: Vec<f64> = (0..25).map(|i| ((i * 7 % 11) as f64 - 5.0) / 3.0).collect();
        let bs = Table::bspline2(tx, ty, c, 3, 3).unwrap();
        for (x, y) in [(0.3, 0.4), (1.1, 1.5), (1.8, 0.2)] {
            let p2 = bs.eval2(x, y);
            let p3 = bs.eval2_d3(x, y);
            assert!((p3.v - p2.v).abs() < 1e-14);
            assert!((p3.dx - p2.dx).abs() < 1e-14 && (p3.dy - p2.dy).abs() < 1e-14);
            assert!(
                (p3.dxx - p2.dxx).abs() < 1e-13
                    && (p3.dxy - p2.dxy).abs() < 1e-13
                    && (p3.dyy - p2.dyy).abs() < 1e-13
            );
            assert!((p3.dxxx - fd(|s| bs.eval2(s, y).dxx, x)).abs() < 1e-5);
            assert!((p3.dxxy - fd(|s| bs.eval2(s, y).dxy, x)).abs() < 1e-5);
            assert!((p3.dxyy - fd(|s| bs.eval2(s, y).dyy, x)).abs() < 1e-5);
            assert!((p3.dyyy - fd(|s| bs.eval2(x, s).dyy, y)).abs() < 1e-5);
        }
    }
}
