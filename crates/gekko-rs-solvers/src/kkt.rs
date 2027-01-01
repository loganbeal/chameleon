//! The primal-dual KKT matrix of the filter method and its factorization (dense or sparse).
//!
//! ```text
//! [ H + Σ + δw I    Jᵀ   ]
//! [ J             −δc I ]
//! ```
//!
//! held as coordinate entries of the lower triangle in a fixed order: Hessian structure,
//! `n` diagonal entries, Jacobian structure (rows shifted by `n`), `m` diagonal entries.
//!
//! Backends (ADR-0007): dense Bunch–Kaufman ([`gekko_rs_linalg::Ldlt`], by default for `n + m ≤ 50`, at most 2000) and sparse
//! `LDLᵀ` in a static minimum-degree order ([`gekko_rs_linalg::SparseLdlt`]), with an opt-in
//! threshold-pivoting fallback (ADR-0016; `LinearSolver::SparseStatic` turns it off). Both report the inertia
//! the inertia correction needs.
//!
//! Deviation (filter-line-search.md §3): a pivot is judged zero relative to `max|K|`, and barrier
//! terms `Σ = v/s` near a bound reach 1e10 and more, so valid pivots elsewhere look singular.
//! When the unscaled matrix shows zero pivots it is refactored after symmetric Ruiz equilibration
//! `D K D`; a positive diagonal congruence leaves the inertia unchanged (Sylvester's law).

use gekko_rs_linalg::{
    DenseMatrix, Inertia, Ldlt, LinalgError, PivotPolicy, SparseLdlt, MAX_DENSE_N, PIVOT_TOLERANCE,
};

use crate::bfgs::LowRankHessian;
use crate::ipm::LinearSolver;

/// Iterative refinement steps inside a sparse solve (on the scaled matrix). None: [`Kkt::solve`]
/// refines against the unscaled matrix itself, from one to [`MAX_REFINE`] steps as needed, and
/// the nested inner loop doubled the triangular solves of every KKT solve (review O-08).
const REFINE: usize = 0;
/// Largest residual ratio of a solve accepted as accurate (IPOPT `residual_ratio_max`; review
/// R-02, S-01). The ratio is IPOPT's (`PDFullSpaceSolver::ComputeResidualRatio`):
/// `‖b − K x‖∞ / (min(‖x‖∞, 1e6 ‖b‖∞) + ‖b‖∞)`, with no matrix-norm factor, so the barrier
/// terms `Σ` (1e8–1e12 near convergence) cannot hide an inaccurate step.
pub(crate) const RESIDUAL_RATIO_MAX: f64 = 1e-10;
/// A solve whose ratio stays above [`RESIDUAL_RATIO_MAX`] after refinement but below this is
/// accepted as it is (IPOPT `residual_ratio_singular`); above it the caller treats the matrix
/// as singular once.
pub(crate) const RESIDUAL_RATIO_SINGULAR: f64 = 1e-5;
/// Refinement steps always taken (IPOPT `min_refinement_steps`).
const MIN_REFINE: usize = 1;
/// Most refinement steps (IPOPT `max_refinement_steps`).
const MAX_REFINE: usize = 10;
/// Cap on `‖x‖∞ / ‖b‖∞` in the ratio's denominator (IPOPT's `max_cond`).
const RATIO_MAX_COND: f64 = 1e6;
/// Ruiz passes when zero pivots appear.
const PASSES: usize = 6;

enum Backend {
    Dense { a: DenseMatrix, f: Option<Ldlt> },
    Sparse(Box<SparseLdlt>),
}

/// Sherman–Morrison–Woodbury state for `K = K_0 − W̃ M⁻¹ W̃ᵀ`, where `K_0` is the base KKT
/// matrix (diagonal Hessian `σ I` on `0..nb`), `W̃ = [W; 0]`, `Z = K_0⁻¹ W̃`, and
/// `C = M − W̃ᵀ Z` is the `(2 l) × (2 l)` capacitance matrix.
struct LowRankState {
    hess: LowRankHessian,
    z_cols: Vec<Vec<f64>>,
    c_factor: Ldlt,
}

/// KKT matrix with its current factorization.
pub(crate) struct Kkt {
    n: usize,
    m: usize,
    coords: Vec<(usize, usize)>,
    values: Vec<f64>,
    n_hess: usize,
    d: Vec<f64>,
    backend: Backend,
    /// Numeric factorizations so far (each `factor` call does one or two; for diagnostics).
    pub(crate) factorizations: usize,
    /// The values of the last factorization, when it was of the Ruiz-scaled `D K D` (for
    /// [`Kkt::increase_quality`]); empty when it was of `K` itself.
    scaled_values: Vec<f64>,
    /// Active compact L-BFGS Woodbury state when factored via [`Kkt::factor_lbfgs`].
    low_rank: Option<LowRankState>,
}

/// Whether a symmetric system of dimension `dim` is factored by the sparse `LDLᵀ` under
/// `choice`. `Auto` is dense only up to `n + m = AUTO_DENSE_MAX`.
pub(crate) fn use_sparse(choice: LinearSolver, dim: usize) -> bool {
    match choice {
        LinearSolver::Dense => false,
        LinearSolver::Sparse | LinearSolver::SparseStatic => true,
        LinearSolver::Auto => dim > AUTO_DENSE_MAX,
    }
}

/// Largest `n + m` that `LinearSolver::Auto` factors densely. Measured on every reference-corpus
/// model with n + m <= 2000 (ADR-0007 amendment, 2026-12-06): the sparse `LDLᵀ` is as fast as
/// the dense code from n + m of about 25, 3x faster at 100-200 and 15-100x faster above 200,
/// with the same solve status on all 266 models. The dense Bunch–Kaufman code (with pivoting)
/// is kept for the small systems where it costs nothing.
pub(crate) const AUTO_DENSE_MAX: usize = 50;

/// Factor the matrix with entries `vals` at `coords` with `backend`.
fn factor_values(
    backend: &mut Backend,
    coords: &[(usize, usize)],
    vals: &[f64],
) -> Result<Inertia, LinalgError> {
    match backend {
        Backend::Dense { a, f } => {
            a.fill_zero();
            for (&(i, j), v) in coords.iter().zip(vals) {
                a.add(i, j, *v);
            }
            let fac = Ldlt::factor(a)?;
            let inr = fac.inertia();
            *f = Some(fac);
            Ok(inr)
        }
        Backend::Sparse(s) => s.factor(vals),
    }
}

impl Kkt {
    /// Choose the backend and analyze the pattern.
    pub(crate) fn new(
        n: usize,
        m: usize,
        hess: &[(usize, usize)],
        jac: &[(usize, usize)],
        choice: LinearSolver,
    ) -> Result<Self, LinalgError> {
        Self::new_ordered(n, m, hess, jac, choice, None)
    }

    /// Choose the backend and analyze the pattern using an optional precomputed symmetric
    /// elimination ordering `perm` (`perm[new] = old`, length `n + m`). Used by reduced
    /// active-set and semi-active-set KKT systems to avoid re-running minimum-degree ordering
    /// when the working set changes.
    pub(crate) fn new_ordered(
        n: usize,
        m: usize,
        hess: &[(usize, usize)],
        jac: &[(usize, usize)],
        choice: LinearSolver,
        ordering: Option<Vec<usize>>,
    ) -> Result<Self, LinalgError> {
        let mut coords: Vec<(usize, usize)> =
            hess.iter().map(|&(i, j)| (i.max(j), i.min(j))).collect();
        coords.extend((0..n).map(|k| (k, k)));
        coords.extend(jac.iter().map(|&(r, c)| (n + r, c)));
        coords.extend((0..m).map(|r| (n + r, n + r)));
        let dim = n + m;
        let sparse = use_sparse(choice, dim);
        let backend = if sparse {
            let mut ldlt = match ordering {
                Some(perm) if perm.len() == dim => SparseLdlt::analyze_ordered(dim, &coords, perm)?,
                _ => SparseLdlt::analyze(dim, &coords)?,
            };
            if choice != LinearSolver::SparseStatic {
                ldlt.set_pivot_tolerance(PIVOT_TOLERANCE);
                // Pivot only on zero pivots, with backoff after give-ups (ADR-0016): about 40%
                // less corpus solve time than pivoting on every large multiplier.
                ldlt.set_pivot_policy(PivotPolicy::ZeroPivotsWithBackoff);
            }
            Backend::Sparse(Box::new(ldlt))
        } else {
            if dim > MAX_DENSE_N {
                return Err(LinalgError::ProblemTooLarge {
                    n: dim,
                    limit: MAX_DENSE_N,
                });
            }
            Backend::Dense {
                a: DenseMatrix::zeros(dim),
                f: None,
            }
        };
        Ok(Self {
            n,
            m,
            values: vec![0.0; coords.len()],
            n_hess: hess.len(),
            coords,
            d: vec![1.0; dim],
            backend,
            factorizations: 0,
            scaled_values: Vec::new(),
            low_rank: None,
        })
    }

    /// Short backend name for logs and reports.
    /// The sparse backend's elimination order (`perm[new] = old`).
    pub(crate) fn ordering(&self) -> Option<&[usize]> {
        match &self.backend {
            Backend::Sparse(s) => Some(s.permutation()),
            Backend::Dense { .. } => None,
        }
    }

    pub(crate) fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Dense { .. } => "dense Bunch-Kaufman LDLt",
            Backend::Sparse(_) => "sparse LDLt (minimum degree, threshold pivoting fallback)",
        }
    }

    /// Pivoting counters of the last sparse factorization, when it needed pivoting.
    pub(crate) fn pivot_stats(&self) -> Option<gekko_rs_linalg::PivotStats> {
        match &self.backend {
            Backend::Sparse(s) => s.pivot_stats(),
            Backend::Dense { .. } => None,
        }
    }

    /// Factor `self.values` on the underlying backend, falling back to symmetric Ruiz
    /// equilibration when zero pivots appear (except for sparse zero pivots with `dc == 0` and
    /// constraints present, review R-01).
    fn factor_base(&mut self, dc: f64) -> Result<Inertia, LinalgError> {
        self.d.iter_mut().for_each(|v| *v = 1.0);
        self.scaled_values.clear();
        // Unscaled first: for the dense code scaling changes Bunch–Kaufman's pivot order and
        // can destroy band structure (measured 25× slower on chained Rosenbrock n = 1000).
        self.factorizations += 1;
        let inr = factor_values(&mut self.backend, &self.coords, &self.values)?;
        if inr.zero == 0 {
            return Ok(inr);
        }
        // Review R-01: on the sparse backend, zero pivots with δc = 0 and constraints present are
        // almost always structural (a zero constraint diagonal met before the rows that fill it,
        // as there is no pivoting), and scaling cannot fix a structural zero. Report them now and
        // let the caller add δc instead of spending a second factorization.
        if dc == 0.0 && self.m > 0 && matches!(self.backend, Backend::Sparse(_)) {
            return Ok(inr);
        }
        let dim = self.n + self.m;
        let mut vals = self.values.clone();
        let mut r = vec![0.0f64; dim];
        for _ in 0..PASSES {
            r.iter_mut().for_each(|v| *v = 0.0);
            for (&(i, j), v) in self.coords.iter().zip(&vals) {
                r[i] = r[i].max(v.abs());
                r[j] = r[j].max(v.abs());
            }
            let s: Vec<f64> = r
                .iter()
                .map(|&v| {
                    if v > 0.0 && v.is_finite() {
                        1.0 / v.sqrt()
                    } else {
                        1.0
                    }
                })
                .collect();
            for (&(i, j), v) in self.coords.iter().zip(vals.iter_mut()) {
                *v *= s[i] * s[j];
            }
            for (d, s) in self.d.iter_mut().zip(&s) {
                *d *= s;
            }
        }
        self.factorizations += 1;
        let res = factor_values(&mut self.backend, &self.coords, &vals);
        self.scaled_values = vals;
        res
    }

    /// Attach a compact L-BFGS low-rank term `−W̃ M⁻¹ W̃ᵀ` to the already-factored nonsingular base
    /// matrix `K_0` (with inertia `inr0`), building `Z = K_0⁻¹ W̃` and factoring the capacitance
    /// matrix `C = M − W̃ᵀ Z`. Returns the inertia of `K = K_0 − W̃ M⁻¹ W̃ᵀ` via Haynsworth's
    /// inertia additivity formula: `In(K) = In(K_0) + In(C) − In(M)`.
    fn attach_low_rank(
        &mut self,
        hess: LowRankHessian,
        inr0: Inertia,
    ) -> Result<Inertia, LinalgError> {
        let dim = self.n + self.m;
        let nb = hess.nb;
        let rank = hess.rank();
        let l = hess.pairs();
        let mut z_cols = Vec::with_capacity(rank);
        for w_col in &hess.w_cols {
            let mut z = vec![0.0; dim];
            z[..nb].copy_from_slice(w_col);
            self.solve_base_once(&mut z)?;
            if z.iter().any(|v| !v.is_finite()) {
                return Err(LinalgError::NonFinite);
            }
            z_cols.push(z);
        }
        let mut c_mat = DenseMatrix::zeros(rank);
        for i in 0..rank {
            for j in 0..=i {
                let wtz_ij: f64 = hess.w_cols[i]
                    .iter()
                    .zip(&z_cols[j][..nb])
                    .map(|(a, b)| a * b)
                    .sum();
                let wtz_ji: f64 = if i == j {
                    wtz_ij
                } else {
                    hess.w_cols[j]
                        .iter()
                        .zip(&z_cols[i][..nb])
                        .map(|(a, b)| a * b)
                        .sum()
                };
                let val = hess.m_mat.get(i, j) - 0.5 * (wtz_ij + wtz_ji);
                c_mat.set(i, j, val);
                c_mat.set(j, i, val);
            }
        }
        let c_factor = Ldlt::factor(&c_mat)?;
        let inr_c = c_factor.inertia();
        let total_pos = inr0.positive + inr_c.positive;
        let total_neg = inr0.negative + inr_c.negative;
        let inr = if inr_c.zero > 0 || total_pos < l || total_neg < l {
            Inertia {
                positive: total_pos.saturating_sub(l),
                negative: total_neg.saturating_sub(l),
                zero: inr0.zero + inr_c.zero.max(1),
            }
        } else {
            Inertia {
                positive: total_pos - l,
                negative: total_neg - l,
                zero: inr0.zero,
            }
        };
        self.low_rank = Some(LowRankState {
            hess,
            z_cols,
            c_factor,
        });
        Ok(inr)
    }

    /// Set the values for Hessian `hv`, barrier diagonal `sigma`, Jacobian `jv` and the
    /// regularizations, then factor. Returns the inertia.
    pub(crate) fn factor(
        &mut self,
        hv: &[f64],
        sigma: &[f64],
        jv: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        let (n, m, nh) = (self.n, self.m, self.n_hess);
        let nj = self.coords.len() - nh - n - m;
        self.values[..nh].copy_from_slice(hv);
        for (v, s) in self.values[nh..nh + n].iter_mut().zip(sigma) {
            *v = s + dw;
        }
        self.values[nh + n..nh + n + nj].copy_from_slice(jv);
        self.values[nh + n + nj..].iter_mut().for_each(|v| *v = -dc);
        self.low_rank = None;
        self.factor_base(dc)
    }

    /// Like [`Kkt::factor`], but with a per-constraint negative diagonal `c_diag` (so the
    /// bottom-right block is `-diag(c_diag + dc)`). Used by the semi-active-set solver where
    /// condensed semi-active inequality slacks contribute `-1 / Sigma_s` on the constraint
    /// diagonal while active/equality rows have `0`.
    pub(crate) fn factor_with_c_diag(
        &mut self,
        hv: &[f64],
        sigma: &[f64],
        jv: &[f64],
        c_diag: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        let (n, m, nh) = (self.n, self.m, self.n_hess);
        let nj = self.coords.len() - nh - n - m;
        self.values[..nh].copy_from_slice(hv);
        for (v, s) in self.values[nh..nh + n].iter_mut().zip(sigma) {
            *v = s + dw;
        }
        self.values[nh + n..nh + n + nj].copy_from_slice(jv);
        for (v, &cd) in self.values[nh + n + nj..].iter_mut().zip(c_diag) {
            *v = -(cd + dc);
        }
        self.low_rank = None;
        let has_neg_diag = dc > 0.0 || c_diag.iter().any(|&v| v > 0.0);
        self.factor_base(if has_neg_diag { dc.max(1e-16) } else { 0.0 })
    }

    /// Factor the KKT system with a compact L-BFGS Hessian `B = sigma_diag I − W M⁻¹ Wᵀ` on the
    /// leading `nb` variables (`self.n_hess` must be 0). When `low_rank` is `Some`, solves
    /// `Z = K_0⁻¹ W̃` and factors `C = M − W̃ᵀ Z` for Sherman–Morrison–Woodbury solves.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn factor_lbfgs(
        &mut self,
        sigma_diag: f64,
        nb: usize,
        low_rank: Option<&LowRankHessian>,
        sigma: &[f64],
        jv: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        debug_assert_eq!(self.n_hess, 0);
        let (n, m) = (self.n, self.m);
        let nj = self.coords.len() - n - m;
        for (k, (v, &s)) in self.values[..n].iter_mut().zip(sigma).enumerate() {
            let h_diag = if k < nb { sigma_diag } else { 0.0 };
            *v = h_diag + s + dw;
        }
        self.values[n..n + nj].copy_from_slice(jv);
        self.values[n + nj..].iter_mut().for_each(|v| *v = -dc);
        self.low_rank = None;
        let inr0 = self.factor_base(dc)?;
        if inr0.zero > 0 {
            return Ok(inr0);
        }
        match low_rank {
            Some(lr) if lr.rank() > 0 => self.attach_low_rank(lr.clone(), inr0),
            _ => Ok(inr0),
        }
    }

    /// Like [`Kkt::factor_lbfgs`], with a per-constraint negative diagonal `-(c_diag + dc)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn factor_lbfgs_with_c_diag(
        &mut self,
        sigma_diag: f64,
        nb: usize,
        low_rank: Option<&LowRankHessian>,
        sigma: &[f64],
        jv: &[f64],
        c_diag: &[f64],
        dw: f64,
        dc: f64,
    ) -> Result<Inertia, LinalgError> {
        debug_assert_eq!(self.n_hess, 0);
        let (n, m) = (self.n, self.m);
        let nj = self.coords.len() - n - m;
        for (k, (v, &s)) in self.values[..n].iter_mut().zip(sigma).enumerate() {
            let h_diag = if k < nb { sigma_diag } else { 0.0 };
            *v = h_diag + s + dw;
        }
        self.values[n..n + nj].copy_from_slice(jv);
        for (v, &cd) in self.values[n + nj..].iter_mut().zip(c_diag) {
            *v = -(cd + dc);
        }
        self.low_rank = None;
        let has_neg_diag = dc > 0.0 || c_diag.iter().any(|&v| v > 0.0);
        let inr0 = self.factor_base(if has_neg_diag { dc.max(1e-16) } else { 0.0 })?;
        if inr0.zero > 0 {
            return Ok(inr0);
        }
        match low_rank {
            Some(lr) if lr.rank() > 0 => self.attach_low_rank(lr.clone(), inr0),
            _ => Ok(inr0),
        }
    }

    /// Refactor the same matrix with threshold pivoting on every unstable pivot, when the last
    /// sparse factorization kept a static factor with a multiplier above `1/u` (IPOPT's
    /// `IncreaseQuality` before it perturbs the matrix; review O-03). Returns the new inertia,
    /// or `None` when there is nothing to improve (dense backend, pivoting off, a stable or
    /// already pivoted factor) or the pivoted elimination gave up and the static factor stays.
    pub(crate) fn increase_quality(&mut self) -> Result<Option<Inertia>, LinalgError> {
        let inr0 = {
            let Backend::Sparse(s) = &mut self.backend else {
                return Ok(None);
            };
            if !s.static_unstable() {
                return Ok(None);
            }
            let policy = s.pivot_policy();
            s.set_pivot_policy(PivotPolicy::Always);
            let vals = if self.scaled_values.is_empty() {
                &self.values
            } else {
                &self.scaled_values
            };
            self.factorizations += 1;
            let r = s.factor(vals);
            s.set_pivot_policy(policy);
            let inr = r?;
            if s.pivot_stats().is_none() {
                return Ok(None);
            }
            inr
        };
        if let Some(prev) = self.low_rank.take() {
            if inr0.zero > 0 {
                return Ok(Some(inr0));
            }
            return Ok(Some(self.attach_low_rank(prev.hess, inr0)?));
        }
        Ok(Some(inr0))
    }

    /// One solve with the base factorization `K_0` (of `D K_0 D` when it was rescaled).
    fn solve_base_once(&self, b: &mut [f64]) -> Result<(), LinalgError> {
        for (v, d) in b.iter_mut().zip(&self.d) {
            *v *= d;
        }
        match &self.backend {
            Backend::Dense { f, .. } => f
                .as_ref()
                .ok_or(LinalgError::Singular { step: 0 })?
                .solve(b)?,
            Backend::Sparse(s) => s.solve(b, REFINE)?,
        }
        for (v, d) in b.iter_mut().zip(&self.d) {
            *v *= d;
        }
        Ok(())
    }

    /// One solve with the last factorization (including Sherman–Morrison–Woodbury when L-BFGS is
    /// active).
    fn solve_once(&self, b: &mut [f64]) -> Result<(), LinalgError> {
        self.solve_base_once(b)?;
        if let Some(lr) = &self.low_rank {
            let nb = lr.hess.nb;
            let mut v: Vec<f64> = lr
                .hess
                .w_cols
                .iter()
                .map(|col| -col.iter().zip(&b[..nb]).map(|(a, c)| a * c).sum::<f64>())
                .collect();
            lr.c_factor.solve(&mut v)?;
            for (z_col, &vi) in lr.z_cols.iter().zip(&v) {
                for (bi, &zi) in b.iter_mut().zip(z_col) {
                    *bi -= vi * zi;
                }
            }
        }
        Ok(())
    }

    /// `K x` with the unscaled values of the last factorization (including the L-BFGS low-rank
    /// term `−W M⁻¹ Wᵀ` when active).
    fn mul(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; x.len()];
        for (&(i, j), &v) in self.coords.iter().zip(&self.values) {
            y[i] += v * x[j];
            if i != j {
                y[j] += v * x[i];
            }
        }
        if let Some(lr) = &self.low_rank {
            let nb = lr.hess.nb;
            let mut wt_x: Vec<f64> = lr
                .hess
                .w_cols
                .iter()
                .map(|col| col.iter().zip(&x[..nb]).map(|(a, c)| a * c).sum::<f64>())
                .collect();
            if lr.hess.m_factor.solve(&mut wt_x).is_ok() {
                for (col, &c) in lr.hess.w_cols.iter().zip(&wt_x) {
                    for (yi, &wi) in y[..nb].iter_mut().zip(col) {
                        *yi -= wi * c;
                    }
                }
            }
        }
        y
    }

    /// IPOPT's residual ratio `‖b − K x‖∞ / (min(‖x‖∞, 1e6 ‖b‖∞) + ‖b‖∞)` (see
    /// [`RESIDUAL_RATIO_MAX`]) and the residual `b − K x`, with the unscaled `K`.
    fn residual_ratio(&self, b: &[f64], x: &[f64]) -> (f64, Vec<f64>) {
        let inf = |v: &[f64]| v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let kx = self.mul(x);
        let r: Vec<f64> = b.iter().zip(&kx).map(|(a, c)| a - c).collect();
        let (nb, nx, nr) = (inf(b), inf(x), inf(&r));
        let e = if nb + nx == 0.0 {
            nr
        } else {
            nr / (nx.min(RATIO_MAX_COND * nb) + nb)
        };
        (if e.is_nan() { f64::INFINITY } else { e }, r)
    }

    /// Solve `K x = b` in place with the last factorization (requires zero zero-pivots) and
    /// return the residual ratio reached, so the caller can reject an inaccurate step (review
    /// R-02, S-01): a factorization without pivoting can lose accuracy silently. As IPOPT does,
    /// at least [`MIN_REFINE`] refinement step against the **unscaled** `K` is always taken, and
    /// refinement continues up to [`MAX_REFINE`] steps while the ratio is above
    /// [`RESIDUAL_RATIO_MAX`] and still improving.
    pub(crate) fn solve(&self, b: &mut [f64]) -> Result<f64, LinalgError> {
        let rhs = b.to_vec();
        self.solve_once(b)?;
        if b.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        let (mut ratio, mut r) = self.residual_ratio(&rhs, b);
        let mut steps = 0;
        while ratio > 0.0
            && (steps < MIN_REFINE || ratio > RESIDUAL_RATIO_MAX)
            && steps < MAX_REFINE
        {
            self.solve_once(&mut r)?;
            let trial: Vec<f64> = b.iter().zip(&r).map(|(x, d)| x + d).collect();
            let (r2, res2) = self.residual_ratio(&rhs, &trial);
            steps += 1;
            if r2 >= ratio {
                // No improvement: keep the better solution and stop.
                break;
            }
            b.copy_from_slice(&trial);
            ratio = r2;
            r = res2;
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        Ok(ratio)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_choice_follows_linear_solver_and_auto_cutoff() {
        // Regression (2026-12-06): `ls_multipliers` built a dense matrix for n + m <= 2000 even
        // with `LinearSolver::Sparse`; it now shares this function with `Kkt::new`.
        for dim in [
            1,
            AUTO_DENSE_MAX,
            AUTO_DENSE_MAX + 1,
            MAX_DENSE_N,
            MAX_DENSE_N + 1,
        ] {
            assert!(use_sparse(LinearSolver::Sparse, dim));
            assert!(use_sparse(LinearSolver::SparseStatic, dim));
            assert!(!use_sparse(LinearSolver::Dense, dim));
            assert_eq!(use_sparse(LinearSolver::Auto, dim), dim > AUTO_DENSE_MAX);
        }
        let k = Kkt::new(60, 0, &[], &[], LinearSolver::Auto).unwrap();
        assert!(k.backend_name().starts_with("sparse"));
        let k = Kkt::new(10, 0, &[], &[], LinearSolver::Auto).unwrap();
        assert!(k.backend_name().starts_with("dense"));
    }

    /// Review R-01: with two identical constraint rows the KKT matrix is singular for δc = 0.
    /// The sparse backend reports the zero pivot after one factorization (no rescaled retry,
    /// which cannot fix a rank-deficient Jacobian), and δc > 0 gives the right inertia.
    #[test]
    fn sparse_zero_pivot_with_dc_zero_costs_one_factorization() {
        let (n, m) = (2, 2);
        let mut k = Kkt::new(n, m, &[], &[(0, 0), (1, 0)], LinearSolver::Sparse).unwrap();
        let inr = k.factor(&[], &[1.0, 1.0], &[1.0, 1.0], 0.0, 0.0).unwrap();
        assert!(inr.zero > 0, "{inr:?}");
        assert_eq!(k.factorizations, 1);
        let inr = k.factor(&[], &[1.0, 1.0], &[1.0, 1.0], 0.0, 1e-8).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (n, m, 0));
    }

    /// Review R-02/S-01: `solve` reports IPOPT's residual ratio against the unscaled matrix,
    /// and an accurate solve satisfies `K x = b` to that ratio.
    #[test]
    fn solve_reports_its_backward_error() {
        for choice in [
            LinearSolver::Dense,
            LinearSolver::Sparse,
            LinearSolver::SparseStatic,
        ] {
            let (n, m) = (3, 1);
            let mut k = Kkt::new(n, m, &[(1, 0)], &[(0, 0), (0, 2)], choice).unwrap();
            let inr = k
                .factor(&[0.5], &[2.0, 3.0, 1.0], &[1.0, -1.0], 0.0, 0.0)
                .unwrap();
            assert_eq!((inr.positive, inr.negative, inr.zero), (n, m, 0));
            let b = [1.0, -2.0, 0.5, 3.0];
            let mut x = b.to_vec();
            let err = k.solve(&mut x).unwrap();
            assert!(err <= RESIDUAL_RATIO_MAX, "{err:e}");
            let (again, _) = k.residual_ratio(&b, &x);
            assert_eq!(err, again);
            let r: f64 = k
                .mul(&x)
                .iter()
                .zip(&b)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0, f64::max);
            assert!(r <= 1e-14, "{r:e}");
        }
    }

    /// Review O-03: a static factor that kept a multiplier above `1/u` (the zero-pivot policy
    /// pivots only on zero pivots) is refactored with threshold pivoting on request. With
    /// `K = [[1e-7, 1], [1, 0]]` the static order takes the pivot 1e-7 first, so `l = 1e7 > 1e5`;
    /// the pivoted factorization takes a 2×2 pivot instead. Inertia (1, 1) either way.
    #[test]
    fn increase_quality_refactors_an_unstable_static_factor() {
        let mut k = Kkt::new(1, 1, &[(0, 0)], &[(0, 0)], LinearSolver::Sparse).unwrap();
        let inr = k.factor(&[1e-7], &[0.0], &[1.0], 0.0, 0.0).unwrap();
        assert_eq!((inr.positive, inr.negative, inr.zero), (1, 1, 0));
        assert!(k.pivot_stats().is_none(), "static factor kept");
        let again = k
            .increase_quality()
            .unwrap()
            .expect("refactored with pivoting");
        assert_eq!((again.positive, again.negative, again.zero), (1, 1, 0));
        assert!(k.pivot_stats().is_some());
        // Nothing more to improve now, and the policy is back to zero pivots only.
        assert!(k.increase_quality().unwrap().is_none());
        let mut x = vec![1.0, 2.0];
        let ratio = k.solve(&mut x).unwrap();
        assert!(ratio <= RESIDUAL_RATIO_MAX, "{ratio:e}");
        // K x = b: the second row gives x0 = 2, the first x1 = 1 − 1e-7·x0 = 1 − 2e-7.
        assert!(
            (x[0] - 2.0).abs() < 1e-12 && (x[1] - (1.0 - 2e-7)).abs() < 1e-12,
            "{x:?}"
        );
        // A dense backend has nothing to increase.
        let mut d = Kkt::new(1, 1, &[(0, 0)], &[(0, 0)], LinearSolver::Dense).unwrap();
        d.factor(&[1e-7], &[0.0], &[1.0], 0.0, 0.0).unwrap();
        assert!(d.increase_quality().unwrap().is_none());
    }

    /// Review S-01: a large barrier term must not hide an inaccurate solution. With
    /// `K = diag(1e10, 1)`, `b = (1, 1)` and `x = (1e-10, 0)` the residual is `(0, 1)`: the old
    /// normwise backward error `‖r‖/(‖K‖‖x‖ + ‖b‖)` was 0.5 here, but it falls to 1e-10 as soon
    /// as `‖x‖` reaches 1 with `‖K‖ = 1e10`; IPOPT's ratio has no `‖K‖` and reports 0.5.
    #[test]
    fn residual_ratio_has_no_matrix_norm_factor() {
        let mut k = Kkt::new(2, 0, &[], &[], LinearSolver::Dense).unwrap();
        k.factor(&[], &[1e10, 1.0], &[], 0.0, 0.0).unwrap();
        let b = [1.0, 1.0];
        let (ratio, _) = k.residual_ratio(&b, &[1e-10, 0.0]);
        assert!(ratio >= 0.5, "{ratio:e}");
        // A solve reaches the target and refines at least once.
        let mut x = b.to_vec();
        let ratio = k.solve(&mut x).unwrap();
        assert!(ratio <= RESIDUAL_RATIO_MAX, "{ratio:e}");
    }

    /// The dense backend refuses more than `MAX_DENSE_N` unknowns, naming the size and limit
    /// (checked before any factorization, so it is cheap).
    #[test]
    fn dense_backend_rejects_more_than_the_dense_limit() {
        let e = Kkt::new(MAX_DENSE_N + 1, 0, &[], &[], LinearSolver::Dense)
            .err()
            .expect("dense limit");
        assert!(
            matches!(e, LinalgError::ProblemTooLarge { n, limit }
                if n == MAX_DENSE_N + 1 && limit == MAX_DENSE_N),
            "{e:?}"
        );
        // The limit itself, and any size with the sparse backend, is accepted.
        assert!(Kkt::new(MAX_DENSE_N, 0, &[], &[], LinearSolver::Dense).is_ok());
        assert!(Kkt::new(MAX_DENSE_N + 1, 0, &[], &[], LinearSolver::Sparse).is_ok());
    }

    /// The dense backend has no pivoting counters.
    #[test]
    fn dense_backend_has_no_pivot_stats() {
        let mut k = Kkt::new(2, 0, &[], &[], LinearSolver::Dense).unwrap();
        k.factor(&[], &[1.0, 1.0], &[], 0.0, 0.0).unwrap();
        assert!(k.pivot_stats().is_none());
    }

    /// A non-finite right-hand side gives a non-finite solution (K = I here), reported as an
    /// error instead of a step.
    #[test]
    fn non_finite_solution_is_an_error() {
        let mut k = Kkt::new(2, 0, &[], &[], LinearSolver::Dense).unwrap();
        k.factor(&[], &[1.0, 1.0], &[], 0.0, 0.0).unwrap();
        let mut b = [f64::NAN, 1.0];
        assert!(matches!(k.solve(&mut b), Err(LinalgError::NonFinite)));
    }

    /// Compact L-BFGS via Sherman–Morrison–Woodbury matches an explicit KKT assembly of
    /// `[[B + Σ + δw I, Jᵀ], [J, −δc I]]` (with `B` on the leading `nb` variables and 0 on
    /// trailing slacks) in inertia, `K x`, and solved vector across every linear solver backend.
    #[test]
    fn factor_lbfgs_matches_explicit_kkt_on_all_backends() {
        use crate::bfgs::CompactLbfgs;

        let (n, nb, m) = (4, 3, 2); // 3 primal variables + 1 slack, 2 constraints
        let jac_coords = [(0, 0), (0, 1), (0, 3), (1, 1), (1, 2)];
        let jv = [1.5, -0.7, -1.0, 0.8, 2.0];
        let sigma = [0.5, 2.0, 0.1, 3.0];
        let (dw, dc) = (0.05, 1e-6);

        let mut lbfgs = CompactLbfgs::new(nb, 4);
        lbfgs.update(&[1.0, 0.2, -0.3], &[3.0, 1.1, -0.8], 1.0);
        lbfgs.update(&[-0.4, 1.2, 0.5], &[-0.9, 4.2, 1.7], 1.0);
        let lr = lbfgs.low_rank().expect("two pairs");

        // Build explicit dense K = [[B + Σ + δw I, Jᵀ], [J, −δc I]].
        let mut explicit = DenseMatrix::zeros(n + m);
        for col in 0..nb {
            let mut e = vec![0.0; nb];
            e[col] = 1.0;
            let b_col = lr.mul_vec(&e);
            for (row, &val) in b_col.iter().enumerate() {
                explicit.set(row, col, val);
            }
        }
        for (i, &s) in sigma.iter().enumerate() {
            explicit.add(i, i, s + dw);
        }
        for (&(r, c), &v) in jac_coords.iter().zip(&jv) {
            explicit.set(n + r, c, v);
            explicit.set(c, n + r, v);
        }
        for r in 0..m {
            explicit.set(n + r, n + r, -dc);
        }
        let fac_exp = Ldlt::factor(&explicit).unwrap();
        let b = [1.0, -2.5, 0.7, 3.1, -0.4, 1.8];
        let mut x_exp = b.to_vec();
        fac_exp.solve(&mut x_exp).unwrap();

        for choice in [
            LinearSolver::Dense,
            LinearSolver::Sparse,
            LinearSolver::SparseStatic,
        ] {
            let mut k = Kkt::new(n, m, &[], &jac_coords, choice).unwrap();
            let inr = k
                .factor_lbfgs(lbfgs.sigma(), nb, Some(&lr), &sigma, &jv, dw, dc)
                .unwrap();
            assert_eq!(inr, fac_exp.inertia(), "{choice:?}");
            // Matrix-vector product K x_exp == b.
            let kx = k.mul(&x_exp);
            for (a, c) in kx.iter().zip(&b) {
                assert!((a - c).abs() < 1e-11, "{choice:?}: {kx:?} vs {b:?}");
            }
            // Solve K x == b matches explicit solve.
            let mut x = b.to_vec();
            let ratio = k.solve(&mut x).unwrap();
            assert!(ratio <= RESIDUAL_RATIO_MAX, "{choice:?}: ratio {ratio:e}");
            for (a, c) in x.iter().zip(&x_exp) {
                assert!((a - c).abs() < 1e-11, "{choice:?}: {x:?} vs {x_exp:?}");
            }
        }
    }

    /// `factor_with_c_diag` and `new_ordered` match an explicit saddle-point matrix with
    /// heterogeneous negative constraint diagonals `-c_diag[r] - dc`.
    #[test]
    fn factor_with_c_diag_matches_explicit_kkt() {
        let (n, m) = (3, 2);
        let h_coords = [(0, 0), (1, 0), (1, 1), (2, 2)];
        let hv = [2.0, 0.3, 1.5, 3.0];
        let j_coords = [(0, 0), (0, 1), (1, 1), (1, 2)];
        let jv = [1.0, -0.5, 0.8, 1.2];
        let sigma = [0.2, 0.0, 0.4];
        let c_diag = [0.0, 0.25];
        let (dw, dc) = (0.01, 1e-8);
        let b = [1.0, -2.0, 0.5, 0.7, -1.3];

        let mut explicit = DenseMatrix::zeros(n + m);
        for (&(i, j), &v) in h_coords.iter().zip(&hv) {
            explicit.set(i, j, v);
            explicit.set(j, i, v);
        }
        for (i, &s) in sigma.iter().enumerate() {
            explicit.add(i, i, s + dw);
        }
        for (&(r, c), &v) in j_coords.iter().zip(&jv) {
            explicit.set(n + r, c, v);
            explicit.set(c, n + r, v);
        }
        for (r, &cd) in c_diag.iter().enumerate() {
            explicit.set(n + r, n + r, -(cd + dc));
        }
        let fac_exp = Ldlt::factor(&explicit).unwrap();
        let mut x_exp = b.to_vec();
        fac_exp.solve(&mut x_exp).unwrap();

        let custom_perm = Some(vec![0, 2, 1, 3, 4]);
        for choice in [
            LinearSolver::Dense,
            LinearSolver::Sparse,
            LinearSolver::SparseStatic,
        ] {
            let mut k =
                Kkt::new_ordered(n, m, &h_coords, &j_coords, choice, custom_perm.clone()).unwrap();
            let inr = k
                .factor_with_c_diag(&hv, &sigma, &jv, &c_diag, dw, dc)
                .unwrap();
            assert_eq!(inr, fac_exp.inertia(), "{choice:?}");
            let mut x = b.to_vec();
            let ratio = k.solve(&mut x).unwrap();
            assert!(ratio <= RESIDUAL_RATIO_MAX, "{choice:?}: ratio {ratio:e}");
            for (a, c) in x.iter().zip(&x_exp) {
                assert!((a - c).abs() < 1e-11, "{choice:?}: {x:?} vs {x_exp:?}");
            }
        }
    }
}
