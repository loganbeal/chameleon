//! Quasi-Newton (BFGS and limited-memory BFGS) approximations of the Lagrangian Hessian.
//!
//! Two approximations are provided for the filter interior-point method ([`crate::filter`]):
//!
//! - [`CompactLbfgs`] ([`HessianApproximation::LimitedMemory`]): limited-memory BFGS in the
//!   compact representation of R. H. Byrd, J. Nocedal, and R. B. Schnabel, "Representations of
//!   quasi-Newton matrices and their use in limited memory methods", *Math. Program.* 63 (1994)
//!   129–156, Theorem 2.2 (eq. 2.13):
//!
//!   ```text
//!   B_k = σ_k I − W_k M_k⁻¹ W_kᵀ
//!   ```
//!
//!   solved through the diagonal-Hessian KKT matrix by Sherman–Morrison–Woodbury in
//!   [`crate::kkt`]. Cost is `O(m n)` per iteration with `m` stored curvature pairs (default 6,
//!   matching IPOPT `limited_memory_max_history`), so it scales to large sparse models without
//!   evaluating second derivatives.
//! - [`DenseBfgs`] ([`HessianApproximation::Bfgs`]): full dense damped BFGS (M. J. D. Powell,
//!   "A fast algorithm for nonlinearly constrained optimization calculations", *Lecture Notes in
//!   Mathematics* 630 (1978) 144–157; J. Nocedal and S. J. Wright, *Numerical Optimization*,
//!   2nd ed. (2006), Procedure 18.2, with Shanno–Phua initial scaling, eq. 6.20).
//!
//! Both maintain symmetric positive definite Hessian approximations (`B ≻ 0`), operating on the
//! leading `nb = nlp.bfgs_dim()` variables (leaving linear inequality slacks at zero exact
//! curvature). No code was copied from IPOPT or any other solver.

#![allow(clippy::needless_range_loop)]

use std::collections::VecDeque;

use gekko_rs_linalg::{DenseMatrix, Ldlt};

/// Default number of `(s, y)` curvature pairs kept by [`HessianApproximation::LimitedMemory`]
/// (IPOPT `limited_memory_max_history` default).
pub const DEFAULT_LBFGS_HISTORY: usize = 6;

/// Initial diagonal scaling `σ₀` (IPOPT `limited_memory_init_val`).
const SIGMA_INIT: f64 = 1.0;
/// Lower bound on the Shanno–Phua diagonal scaling (IPOPT `limited_memory_init_val_min`).
const SIGMA_MIN: f64 = 1e-8;
/// Upper bound on the Shanno–Phua diagonal scaling (IPOPT `limited_memory_init_val_max`).
const SIGMA_MAX: f64 = 1e8;
/// Powell damping threshold `0.2` (Nocedal & Wright, Procedure 18.2).
const DAMPING_THRESHOLD: f64 = 0.2;
/// Skip an update whose step is at the rounding level of `z`.
const MIN_STEP_REL: f64 = 1e-14;
/// Minimum cosine `sᵀy / (‖s‖ ‖y‖)` for an undamped L-BFGS update (avoids ill-conditioned `M`).
const LBFGS_UNDAMPED_COS: f64 = 1e-8;
/// Minimum cosine `sᵀr / (‖s‖ ‖r‖)` to store a (possibly damped) pair in the compact matrix `M`.
const MIN_CURV_COS: f64 = 1e-12;

/// How the Lagrangian Hessian is formed in the NLP solver (`SolveOptions::hessian_approximation`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HessianApproximation {
    /// Exact second derivatives from [`crate::Nlp::hessian`] (default).
    #[default]
    Exact,
    /// Limited-memory BFGS in compact form (Byrd, Nocedal & Schnabel 1994), solved through the
    /// diagonal-Hessian KKT matrix by Sherman–Morrison–Woodbury (IPOPT
    /// `hessian_approximation limited-memory`). Scales to large sparse models without evaluating
    /// second derivatives.
    LimitedMemory {
        /// Maximum number of recent `(s, y)` curvature pairs stored (IPOPT
        /// `limited_memory_max_history`, default [`DEFAULT_LBFGS_HISTORY`] = 6).
        history: usize,
    },
    /// Full dense damped BFGS (Powell 1978; Nocedal & Wright, Procedure 18.2, with Shanno–Phua
    /// initial scaling). Best for small problems where exact second derivatives are unavailable or
    /// expensive; for large sparse problems prefer [`HessianApproximation::LimitedMemory`].
    Bfgs,
}

impl HessianApproximation {
    /// [`HessianApproximation::LimitedMemory`] with the default history length
    /// ([`DEFAULT_LBFGS_HISTORY`] = 6).
    pub const fn limited_memory() -> Self {
        Self::LimitedMemory {
            history: DEFAULT_LBFGS_HISTORY,
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

// ---- dense damped BFGS (Powell 1978; Nocedal & Wright Procedure 18.2) -------------------------

/// Full dense damped BFGS approximation on `nb` variables.
pub(crate) struct DenseBfgs {
    nb: usize,
    b: Vec<f64>,
    initialized: bool,
}

impl DenseBfgs {
    /// Start at `I_nb`.
    pub(crate) fn new(nb: usize) -> Self {
        let mut s = Self {
            nb,
            b: vec![0.0; nb * nb],
            initialized: false,
        };
        s.reset();
        s
    }

    /// Reset to `I_nb` (used on restoration return and watchdog rollback).
    pub(crate) fn reset(&mut self) {
        self.b.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..self.nb {
            self.b[i * self.nb + i] = SIGMA_INIT;
        }
        self.initialized = false;
    }

    /// Lower-triangle coordinate structure `(row, col)` with `0 <= col <= row < nb`.
    pub(crate) fn lower_triangle_structure(nb: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(nb * (nb + 1) / 2);
        for i in 0..nb {
            for j in 0..=i {
                out.push((i, j));
            }
        }
        out
    }

    /// Write the symmetrized lower triangle into `out` (same order as [`Self::lower_triangle_structure`]).
    pub(crate) fn write_lower_triangle(&self, out: &mut [f64]) {
        let mut p = 0;
        for i in 0..self.nb {
            for j in 0..=i {
                out[p] = 0.5 * (self.b[i * self.nb + j] + self.b[j * self.nb + i]);
                p += 1;
            }
        }
    }

    /// Matrix-vector product `B v` (for tests and diagnostics).
    #[cfg(test)]
    pub(crate) fn mul_vec(&self, v: &[f64]) -> Vec<f64> {
        let n = self.nb;
        (0..n)
            .map(|i| (0..n).map(|j| self.b[i * n + j] * v[j]).sum())
            .collect()
    }

    /// Apply one damped BFGS update with step `s = z_{k+1} − z_k` and Lagrangian gradient change
    /// `y = ∇L(z_{k+1}, λ_{k+1}) − ∇L(z_k, λ_{k+1})` (slices of length `nb`).
    pub(crate) fn update(&mut self, s: &[f64], y: &[f64], z_scale: f64) {
        let n = self.nb;
        if n == 0 {
            return;
        }
        if s.iter().chain(y).any(|v| !v.is_finite()) {
            return;
        }
        if inf_norm(s) <= MIN_STEP_REL * z_scale.max(1.0) {
            return;
        }
        let ss = dot(s, s);
        let yy = dot(y, y);
        let sy = dot(s, y);
        if !self.initialized && sy > MIN_CURV_COS * (ss * yy).sqrt() && yy > 0.0 {
            let gam = (yy / sy).clamp(SIGMA_MIN, SIGMA_MAX);
            self.b.iter_mut().for_each(|v| *v = 0.0);
            for i in 0..n {
                self.b[i * n + i] = gam;
            }
            self.initialized = true;
        }
        let bs: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| self.b[i * n + j] * s[j]).sum())
            .collect();
        let sbs = dot(s, &bs);
        if !sbs.is_finite() {
            self.reset();
            return;
        }
        if sbs <= 1e-30 * ss {
            return;
        }
        let theta = if sy >= DAMPING_THRESHOLD * sbs {
            1.0
        } else {
            (1.0 - DAMPING_THRESHOLD) * sbs / (sbs - sy)
        };
        let r: Vec<f64> = y
            .iter()
            .zip(&bs)
            .map(|(yv, bv)| theta * yv + (1.0 - theta) * bv)
            .collect();
        let sr = dot(s, &r);
        if sr <= 0.0 || !sr.is_finite() {
            return;
        }
        for i in 0..n {
            for j in 0..=i {
                let delta = -bs[i] * bs[j] / sbs + r[i] * r[j] / sr;
                let v = self.b[i * n + j] + delta;
                self.b[i * n + j] = v;
                self.b[j * n + i] = v;
            }
        }
        if self.b.iter().any(|v| !v.is_finite()) {
            self.reset();
        }
    }
}

// ---- compact L-BFGS (Byrd, Nocedal & Schnabel 1994, Theorem 2.2) ------------------------------

/// Compact representation `B = σ I − W M⁻¹ Wᵀ` on the leading `nb` variables, passed to
/// [`crate::kkt::Kkt`] for Sherman–Morrison–Woodbury factorization and solves.
///
/// With `l` stored curvature pairs `(ŝ_j, ŷ_j)` normalized so that `ŝ_jᵀ ŷ_j = 1`:
/// - `w_cols` holds the `2 l` columns of `W = [σ Ŝ, Ŷ]`, each of length `nb`;
/// - `m_mat` is the `(2 l) × (2 l)` symmetric indefinite matrix
///   `M = [[σ Ŝᵀ Ŝ, L̂], [L̂ᵀ, −I_l]]` with `L̂_{a,b} = ŝ_aᵀ ŷ_b` for `a > b`;
/// - `m_factor` is its Bunch–Kaufman `LDLᵀ` factorization, with exact inertia `(l, l, 0)`.
#[derive(Clone, Debug)]
pub(crate) struct LowRankHessian {
    pub(crate) nb: usize,
    pub(crate) sigma: f64,
    pub(crate) w_cols: Vec<Vec<f64>>,
    pub(crate) m_mat: DenseMatrix,
    pub(crate) m_factor: Ldlt,
}

impl LowRankHessian {
    /// Number of stored curvature pairs `l` (`W` has `2 l` columns).
    pub(crate) fn pairs(&self) -> usize {
        self.w_cols.len() / 2
    }

    /// Number of columns of `W` (`2 l`).
    pub(crate) fn rank(&self) -> usize {
        self.w_cols.len()
    }

    /// `B v = σ v − W M⁻¹ (Wᵀ v)` on a slice `v` of length `nb`.
    pub(crate) fn mul_vec(&self, v: &[f64]) -> Vec<f64> {
        let mut out: Vec<f64> = v.iter().map(|&x| self.sigma * x).collect();
        let r = self.rank();
        if r == 0 {
            return out;
        }
        let mut wt_v: Vec<f64> = self.w_cols.iter().map(|col| dot(col, v)).collect();
        if self.m_factor.solve(&mut wt_v).is_ok() {
            for (col, &c) in self.w_cols.iter().zip(&wt_v) {
                for (o, &w) in out.iter_mut().zip(col) {
                    *o -= w * c;
                }
            }
        }
        out
    }
}

/// Limited-memory BFGS state on `nb` variables, storing up to `max_history` normalized curvature
/// pairs `(ŝ_j, ŷ_j)` with `ŝ_jᵀ ŷ_j = 1`.
pub(crate) struct CompactLbfgs {
    nb: usize,
    max_history: usize,
    sigma: f64,
    s_hist: VecDeque<Vec<f64>>,
    y_hist: VecDeque<Vec<f64>>,
}

impl CompactLbfgs {
    /// Start at `σ₀ I_nb` with no stored pairs.
    pub(crate) fn new(nb: usize, max_history: usize) -> Self {
        Self {
            nb,
            max_history,
            sigma: SIGMA_INIT,
            s_hist: VecDeque::with_capacity(max_history),
            y_hist: VecDeque::with_capacity(max_history),
        }
    }

    /// Reset history and diagonal scaling (used on restoration return and watchdog rollback).
    pub(crate) fn reset(&mut self) {
        self.sigma = SIGMA_INIT;
        self.s_hist.clear();
        self.y_hist.clear();
    }

    /// Current base diagonal scaling `σ_k`.
    pub(crate) fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Number of variables in the BFGS block.
    pub(crate) fn nb(&self) -> usize {
        self.nb
    }

    /// Number of stored curvature pairs.
    #[cfg(test)]
    pub(crate) fn pairs(&self) -> usize {
        self.s_hist.len()
    }

    /// Build the compact `(W, M)` representation for the current history, dropping the oldest
    /// pairs if floating-point ill-conditioning ever prevents `M` from achieving exact inertia
    /// `(l, l, 0)`. Returns `None` when no pairs are stored (pure diagonal `σ I`).
    pub(crate) fn low_rank(&mut self) -> Option<LowRankHessian> {
        while !self.s_hist.is_empty() {
            let l = self.s_hist.len();
            let sigma = self.sigma;
            let mut m_mat = DenseMatrix::zeros(2 * l);
            for a in 0..l {
                for b in 0..=a {
                    let v = sigma * dot(&self.s_hist[a], &self.s_hist[b]);
                    m_mat.set(a, b, v);
                    m_mat.set(b, a, v);
                }
            }
            for a in 0..l {
                for b in 0..a {
                    let v = dot(&self.s_hist[a], &self.y_hist[b]);
                    // Upper-right block L has L_{a,b} at (a, l + b); lower-left Lᵀ at (l + b, a).
                    m_mat.set(a, l + b, v);
                    m_mat.set(l + b, a, v);
                }
                m_mat.set(l + a, l + a, -1.0);
            }
            if let Ok(m_factor) = Ldlt::factor(&m_mat) {
                let inr = m_factor.inertia();
                if inr.positive == l && inr.negative == l && inr.zero == 0 {
                    let mut w_cols = Vec::with_capacity(2 * l);
                    for s in &self.s_hist {
                        w_cols.push(s.iter().map(|&v| sigma * v).collect());
                    }
                    for y in &self.y_hist {
                        w_cols.push(y.clone());
                    }
                    return Some(LowRankHessian {
                        nb: self.nb,
                        sigma,
                        w_cols,
                        m_mat,
                        m_factor,
                    });
                }
            }
            // Extreme floating-point degeneracy: drop the oldest pair and retry.
            self.s_hist.pop_front();
            self.y_hist.pop_front();
        }
        None
    }

    /// Matrix-vector product `B_k v`.
    pub(crate) fn mul_vec(&mut self, v: &[f64]) -> Vec<f64> {
        match self.low_rank() {
            Some(lr) => lr.mul_vec(v),
            None => v.iter().map(|&x| self.sigma * x).collect(),
        }
    }

    /// Update the L-BFGS state with step `s = z_{k+1} − z_k` and Lagrangian gradient change
    /// `y = ∇L(z_{k+1}, λ_{k+1}) − ∇L(z_k, λ_{k+1})` (slices of length `nb`).
    ///
    /// Steps with clear positive curvature (`sᵀy > 1e-8 ‖s‖ ‖y‖`) enter undamped, preserving the
    /// exact secant equation `B_{k+1} s = y` and updating `σ = clamp(yᵀy / sᵀy)`. Steps with
    /// non-positive or near-zero curvature (common in nonconvex constrained problems and LPs) use
    /// Powell damping against `B_k s` so that `sᵀr > 0` and `B_{k+1} ≻ 0` are always preserved.
    pub(crate) fn update(&mut self, s: &[f64], y: &[f64], z_scale: f64) {
        if self.nb == 0 {
            return;
        }
        if s.iter().chain(y).any(|v| !v.is_finite()) {
            return;
        }
        if inf_norm(s) <= MIN_STEP_REL * z_scale.max(1.0) {
            return;
        }
        let ss = dot(s, s);
        let yy = dot(y, y);
        let sy = dot(s, y);
        let s_norm = ss.sqrt();
        let y_norm = yy.sqrt();

        let (r, sr, rr) = if sy > LBFGS_UNDAMPED_COS * s_norm * y_norm && yy > 0.0 {
            // Clear positive curvature: undamped update (exact secant equation).
            (y.to_vec(), sy, yy)
        } else {
            // Non-positive or near-zero curvature: Powell damping against current B_k s.
            let mut bs = self.mul_vec(s);
            let mut sbs = dot(s, &bs);
            if !sbs.is_finite() || sbs <= 0.0 {
                self.reset();
                bs = s.iter().map(|&v| self.sigma * v).collect();
                sbs = self.sigma * ss;
            }
            if sbs <= 1e-30 * ss {
                return;
            }
            let theta = if sy >= DAMPING_THRESHOLD * sbs {
                1.0
            } else {
                (1.0 - DAMPING_THRESHOLD) * sbs / (sbs - sy)
            };
            let r: Vec<f64> = y
                .iter()
                .zip(&bs)
                .map(|(yv, bv)| theta * yv + (1.0 - theta) * bv)
                .collect();
            let sr = dot(s, &r);
            let rr = dot(&r, &r);
            (r, sr, rr)
        };

        if sr <= 0.0 || !sr.is_finite() || !rr.is_finite() {
            return;
        }
        let new_sigma = (rr / sr).clamp(SIGMA_MIN, SIGMA_MAX);
        if new_sigma.is_finite() {
            self.sigma = new_sigma;
        }
        if self.max_history == 0 {
            return;
        }
        let r_norm = rr.sqrt();
        if sr <= MIN_CURV_COS * s_norm * r_norm {
            return;
        }
        let scale = 1.0 / sr.sqrt();
        let s_hat: Vec<f64> = s.iter().map(|&v| v * scale).collect();
        let y_hat: Vec<f64> = r.iter().map(|&v| v * scale).collect();
        if s_hat.iter().chain(&y_hat).any(|v| !v.is_finite()) {
            return;
        }
        if self.s_hist.len() == self.max_history {
            self.s_hist.pop_front();
            self.y_hist.pop_front();
        }
        self.s_hist.push_back(s_hat);
        self.y_hist.push_back(y_hat);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_to_matrix(bfgs: &DenseBfgs) -> DenseMatrix {
        let n = bfgs.nb;
        let mut a = DenseMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                a.set(i, j, bfgs.b[i * n + j]);
            }
        }
        a
    }

    #[test]
    fn dense_bfgs_satisfies_secant_equation_and_preserves_spd() {
        // Recover a symmetric positive definite 3x3 Hessian H from 3 orthogonal steps.
        let h = [[4.0, 1.0, -0.5], [1.0, 3.0, 0.25], [-0.5, 0.25, 2.0]];
        let h_mul = |v: &[f64]| -> Vec<f64> {
            (0..3)
                .map(|i| (0..3).map(|j| h[i][j] * v[j]).sum())
                .collect()
        };
        let steps = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut bfgs = DenseBfgs::new(3);
        for s in &steps {
            let y = h_mul(s);
            bfgs.update(s, &y, 1.0);
            let bs = bfgs.mul_vec(s);
            for (a, b) in bs.iter().zip(&y) {
                assert!((a - b).abs() < 1e-12, "secant violated: {bs:?} vs {y:?}");
            }
            let f = Ldlt::factor(&dense_to_matrix(&bfgs)).unwrap();
            assert_eq!(
                (f.inertia().positive, f.inertia().negative, f.inertia().zero),
                (3, 0, 0)
            );
        }
        // Lower triangle layout matches full matrix.
        let coords = DenseBfgs::lower_triangle_structure(3);
        let mut vals = vec![0.0; coords.len()];
        bfgs.write_lower_triangle(&mut vals);
        assert_eq!(coords.len(), 6);
        for (&(i, j), &v) in coords.iter().zip(&vals) {
            assert!((v - bfgs.b[i * 3 + j]).abs() < 1e-15);
        }
    }

    #[test]
    fn dense_bfgs_damps_negative_and_zero_curvature() {
        let mut bfgs = DenseBfgs::new(2);
        // Negative curvature: sᵀy = -5 < 0 must stay SPD with sᵀ B_new s = 0.2 sᵀ B s.
        let s = [1.0, 0.5];
        let y = [-4.0, -2.0];
        let sbs_before: f64 = s.iter().zip(bfgs.mul_vec(&s)).map(|(a, b)| a * b).sum();
        bfgs.update(&s, &y, 1.0);
        let sbs_after: f64 = s.iter().zip(bfgs.mul_vec(&s)).map(|(a, b)| a * b).sum();
        assert!((sbs_after - 0.2 * sbs_before).abs() < 1e-12);
        let f = Ldlt::factor(&dense_to_matrix(&bfgs)).unwrap();
        assert_eq!(f.inertia().positive, 2);

        // Zero curvature (LP): shrinks curvature along s by 0.2 per step while staying SPD.
        let mut lp = DenseBfgs::new(2);
        for _ in 0..5 {
            lp.update(&[1.0, 0.0], &[0.0, 0.0], 1.0);
        }
        let b_s = lp.mul_vec(&[1.0, 0.0]);
        assert!((b_s[0] - 0.2f64.powi(5)).abs() < 1e-12, "{b_s:?}");
        assert!((lp.mul_vec(&[0.0, 1.0])[1] - 1.0).abs() < 1e-12);
    }

    /// Verify Byrd–Nocedal–Schnabel Theorem 2.2: the compact formula `σ I − W M⁻¹ Wᵀ` equals
    /// applying the stored BFGS updates sequentially to `B₀ = σ I`, including when `l > n` and
    /// when steps `s_j` are linearly dependent.
    #[test]
    fn compact_lbfgs_matches_sequential_bfgs_exactly() {
        let pairs: Vec<(Vec<f64>, Vec<f64>)> = vec![
            (vec![1.0, 0.0, -0.5], vec![2.5, 0.5, -1.0]),
            (vec![0.2, 1.1, 0.3], vec![0.4, 3.0, 0.9]),
            // Linearly dependent on earlier steps, and l = 4 > n = 3.
            (vec![1.2, 1.1, -0.2], vec![3.1, 3.4, -0.1]),
            (vec![1.0, 0.0, -0.5], vec![2.2, 0.3, -0.9]),
        ];
        let mut lbfgs = CompactLbfgs::new(3, 6);
        for (s, y) in &pairs {
            lbfgs.update(s, y, 1.0);
        }
        assert_eq!(lbfgs.pairs(), pairs.len());
        let sigma = lbfgs.sigma();

        // Build the exact sequential BFGS matrix starting from B₀ = σ I.
        let n = 3;
        let mut b = vec![0.0; n * n];
        for i in 0..n {
            b[i * n + i] = sigma;
        }
        for (s, y) in &pairs {
            let bs: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|j| b[i * n + j] * s[j]).sum())
                .collect();
            let sbs = dot(s, &bs);
            let sy = dot(s, y);
            for i in 0..n {
                for j in 0..n {
                    b[i * n + j] += -bs[i] * bs[j] / sbs + y[i] * y[j] / sy;
                }
            }
        }
        // Compare B v for every basis vector (i.e. all entries of B).
        let lr = lbfgs.low_rank().expect("non-empty history");
        assert_eq!(lr.pairs(), pairs.len());
        for col in 0..n {
            let mut e = vec![0.0; n];
            e[col] = 1.0;
            let got = lr.mul_vec(&e);
            for row in 0..n {
                let want = b[row * n + col];
                assert!(
                    (got[row] - want).abs() < 1e-11,
                    "entry ({row},{col}): got {} want {want}",
                    got[row]
                );
            }
        }
        // Secant equation holds for the latest pair.
        let (sl, yl) = pairs.last().unwrap();
        let got = lr.mul_vec(sl);
        for (a, b) in got.iter().zip(yl) {
            assert!((a - b).abs() < 1e-11, "{got:?} vs {yl:?}");
        }
    }

    #[test]
    fn compact_lbfgs_handles_zero_negative_and_tiny_steps() {
        let mut lbfgs = CompactLbfgs::new(3, 4);
        // Tiny step is ignored.
        lbfgs.update(&[1e-16, 0.0, 0.0], &[1.0, 0.0, 0.0], 1.0);
        assert_eq!(lbfgs.pairs(), 0);
        assert_eq!(lbfgs.sigma(), 1.0);

        // Negative curvature is damped, keeping B SPD and M exact inertia (l, l, 0).
        lbfgs.update(&[1.0, -0.5, 0.25], &[-2.0, 1.0, -0.5], 1.0);
        assert_eq!(lbfgs.pairs(), 1);
        let lr = lbfgs.low_rank().unwrap();
        assert_eq!(lr.m_factor.inertia().positive, 1);
        assert_eq!(lr.m_factor.inertia().negative, 1);
        assert_eq!(lr.m_factor.inertia().zero, 0);

        // Zero curvature (LP) shrinks sigma cleanly toward SIGMA_MIN.
        let mut lp = CompactLbfgs::new(2, 4);
        for _ in 0..6 {
            lp.update(&[1.0, 0.0], &[0.0, 0.0], 1.0);
        }
        assert!(lp.sigma() < 1e-3, "sigma = {}", lp.sigma());

        // Very small (non-tiny) steps keep M well-conditioned via 1/sqrt(sᵀr) normalization.
        let mut small = CompactLbfgs::new(2, 4);
        small.update(&[1e-9, 0.0], &[3e-5, 1e-5], 1.0);
        small.update(&[0.0, 1e-9], &[1e-5, 2e-5], 1.0);
        let lr = small.low_rank().expect("well-conditioned M");
        let got = lr.mul_vec(&[0.0, 1e-9]);
        assert!((got[0] - 1e-5).abs() < 1e-15 && (got[1] - 2e-5).abs() < 1e-15);

        // History eviction and reset.
        let mut evict = CompactLbfgs::new(2, 2);
        for k in 1..=5 {
            let kf = k as f64;
            evict.update(&[1.0, kf * 0.1], &[2.0 * kf, kf * 0.5], 1.0);
        }
        assert_eq!(evict.pairs(), 2);
        evict.reset();
        assert_eq!(evict.pairs(), 0);
        assert_eq!(evict.sigma(), 1.0);
    }
}
