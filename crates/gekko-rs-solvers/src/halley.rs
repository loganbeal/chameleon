//! Third-order tensor approximations (HOSU and Schnabel–Frank) and Halley-family steps
//! (Chebyshev corrector, Rational/Subspace Halley, and Full Matrix / Midpoint Halley) for the
//! interior-point filter line-search solver.
//!
//! # Algorithms and Provenance
//!
//! - **Limited-Memory Higher-Order Secant Update (PSB-HOSU)**:
//!   F. Welzel, "Quasi-Newton methods for higher-order derivatives", *SIAM J. Optim.* 34(2) (2024),
//!   eq. (4.16), `10.1137/23M1549687`. The minimum-Frobenius-norm symmetric 3-tensor update `U`
//!   satisfying `U[u] = R` for unit vector `u` and symmetric matrix `R` has the closed form
//!   `U_{abc} = A_{ab} u_c + A_{ac} u_b + A_{bc} u_a`, where
//!   `A = R − ½(u (R u)ᵀ + (R u) uᵀ) + ⅓(uᵀ R u) u uᵀ`.
//!   Over a rolling window of `L` sparse Hessian differences `Y_q = H(z_q, λ_q) − H(z_{q−1}, λ_q)`,
//!   every `A_j` is an exact linear combination of the sparse matrices `Ỹ_q = Y_q / ‖s_q‖₂` plus
//!   symmetric rank-2 outer products `u_q w_{j,q}ᵀ + w_{j,q} u_qᵀ`, avoiding any `O(n²)` or `O(n³)`
//!   storage.
//! - **Schnabel–Frank Low-Rank Tensor Approximation**:
//!   R. B. Schnabel and P. D. Frank, "Tensor methods for nonlinear equations", *SIAM J. Numer.
//!   Anal.* 21(5) (1984) 815–843; A. Bouaricha and R. B. Schnabel, "Algorithm 768: TENSOLVE",
//!   *ACM Trans. Math. Softw.* 23(2) (1997) 174–195. Fits a rank-`p` 3-tensor from the last `p`
//!   iterates `(z, ∇f, g, J)` with zero extra derivative evaluations (compatible with both exact
//!   and BFGS / L-BFGS Hessians).
//! - **Barrier KKT Chebyshev, Rational Halley, and Full Matrix (Midpoint) Halley steps**:
//!   Applied to the full four-block primal-dual barrier KKT system `F_μ(z, λ, v_L, v_U) = 0`,
//!   incorporating primal third derivatives `∇³L[Δz, Δz]`, multiplier-constraint cross curvature
//!   `2 ∇²(Δλᵀ g) Δz`, constraint curvature `Δzᵀ ∇²g_r Δz`, and exact complementarity curvature
//!   `2 Δz ⊙ Δv`. Chebyshev and Rational Halley reuse the already-factored Newton KKT matrix with
//!   one extra backsolve; Full Matrix Halley evaluates the midpoint KKT matrix
//!   `F'_μ(w + ½ Δw_N) = F'_μ(w) + ½ F''_μ(w)[Δw_N, ·] + O(‖Δw_N‖²)` preserving exact KKT sparsity.

#![allow(clippy::needless_range_loop)]

use std::collections::VecDeque;

use gekko_rs_linalg::{DenseMatrix, Ldlt};

/// Default rolling history size for [`ThirdOrderSource::Hosu`] and
/// [`ThirdOrderSource::SchnabelFrank`].
pub const DEFAULT_THIRD_ORDER_HISTORY: usize = 5;

/// Minimum orthogonal component norm in Modified Gram-Schmidt for selecting past directions in
/// [`SchnabelFrank`] (corresponds to ~6° angular separation, ensuring the Gram matrix is well
/// conditioned).
const SF_INDEP_TOL: f64 = 0.1;

/// Lower and upper clamps on the Rational Halley scalar ratio `ρ` so `β = 1 / (1 − ρ)` stays in
/// `[1/11, 2]` and never hits the pole at `ρ = 1`.
const RATIONAL_RHO_MIN: f64 = -10.0;
const RATIONAL_RHO_MAX: f64 = 0.5;

/// Maximum applied relative correction norm `‖Δz_cand − Δz_N‖_W / ‖Δz_N‖_W` permitted by
/// [`HigherOrderGate::Adaptive`].
const ADAPTIVE_MAX_RATIO: f64 = 2.0;

/// Maximum primal inertia regularization `δ_w` at which [`HigherOrderGate::Adaptive`] attempts a
/// higher-order step. Mild regularization (`δ_w ≤ 10²`) leaves `H + δ_w I` close enough to the
/// true Hessian for third-order curvature to help; heavy regularization (`δ_w > 10²`) dominates
/// `H` so third-order terms are mismatched.
const ADAPTIVE_MAX_DW: f64 = 1e2;

/// Step computation method of the filter interior-point solver (`SolveOptions::step_method`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepMethod {
    /// Standard second-order primal-dual Newton step.
    Newton,
    /// Third-order Chebyshev corrector `Δw = Δw_N + Δw_C` reusing the Newton KKT factorization
    /// with one extra backsolve.
    Chebyshev,
    /// Third-order Rational / Subspace Halley step `Δw = Δw_N + (1 / (1 − ρ)) Δw_C` reusing the
    /// Newton KKT factorization with one extra backsolve (exact Halley in 1D, cubic in ℝⁿ).
    Halley,
    /// Fourth-order Halley–Shamanskii step (Kchouk & Dussault 2013/2014; default): computes a
    /// Rational Halley trial point `w_H`, evaluates `F_μ(w_H)`, and solves one additional
    /// Shamanskii refinement backsolve `F'_μ(w_k) Δw_S = −F_μ(w_H)` reusing the same Newton KKT
    /// factorization (falling back cleanly to the accepted Halley step if Shamanskii does not
    /// improve on it).
    #[default]
    HalleyShamanskii,
    /// Full matrix (midpoint) Halley step solving `F'_μ(w + ½ Δw_N) Δw_H = −F_μ(w)` on a
    /// dedicated midpoint KKT factorization with the same sparsity pattern as Newton.
    FullHalley,
}

/// How third-order curvature is obtained for [`StepMethod::Chebyshev`], [`StepMethod::Halley`],
/// and [`StepMethod::HalleyShamanskii`] (`SolveOptions::third_order`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThirdOrderSource {
    /// Exact directional third-order AD (`DiffModel::third_order_directional`, default) for
    /// Chebyshev / Halley / Halley–Shamanskii, or exact midpoint `(J, H)` evaluation for
    /// [`StepMethod::FullHalley`].
    #[default]
    Exact,
    /// Limited-memory PSB Higher-Order Secant Update (Welzel 2024) from the last `history` sparse
    /// Hessian differences `H(z_k, λ_k) − H(z_{k−1}, λ_{k−1})`, combined with zero-AD secant
    /// constraint curvature. Requires exact Hessians.
    Hosu {
        /// Number of recent `(s_k, Y_k)` Hessian-difference pairs kept (clamped to `>= 1`).
        history: usize,
    },
    /// Schnabel–Frank (1984) low-rank tensor model (`history = 5` by default) fitted to the last
    /// `history` iterates `(z, ∇f, g, J)` with zero extra derivative evaluations. Compatible with
    /// exact, BFGS, and L-BFGS Hessians.
    SchnabelFrank {
        /// Number of past iterates kept (clamped to `>= 1`).
        history: usize,
    },
    /// Central directional finite difference of exact second-order HVP and JVP along `Δw_N`.
    FiniteDifference,
}

impl ThirdOrderSource {
    /// Limited-memory HOSU with the default history size ([`DEFAULT_THIRD_ORDER_HISTORY`]).
    pub const fn hosu() -> Self {
        Self::Hosu {
            history: DEFAULT_THIRD_ORDER_HISTORY,
        }
    }

    /// Schnabel–Frank tensor model with the default history size ([`DEFAULT_THIRD_ORDER_HISTORY`]).
    pub const fn schnabel_frank() -> Self {
        Self::SchnabelFrank {
            history: DEFAULT_THIRD_ORDER_HISTORY,
        }
    }
}

/// Heuristic gating when a higher-order step is attempted (`SolveOptions::higher_order_gate`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HigherOrderGate {
    /// Attempt on every eligible iteration once the third-order source is ready.
    Always,
    /// Attempt only when unregularized (`δ_w = 0`) and the scaled KKT error `e_0 <= threshold`.
    ResidualThreshold(f64),
    /// Attempt only when unregularized (`δ_w = 0`) after `warmup` iterations, and only accept the
    /// candidate direction when `‖Δz_cand − Δz_N‖_W / ‖Δz_N‖_W <= max_ratio`.
    CurvatureRatio {
        /// Maximum allowed relative correction size `‖Δz_cand − Δz_N‖_W / ‖Δz_N‖_W`.
        max_ratio: f64,
        /// Minimum local iterations before higher-order steps are enabled.
        warmup: usize,
    },
    /// Adaptive gate (default): skips heavily regularized iterates (`δ_w > 10²`), guards against
    /// large applied correction ratios (`‖Δz_cand − Δz_N‖_W / ‖Δz_N‖_W <= 2.0`), and applies
    /// gentle backoff after two or more consecutive rejections so ill-conditioned regions fall
    /// back to Newton without suppressing Halley in the convergence basin.
    #[default]
    Adaptive,
}

/// Higher-order step counters reported in [`crate::SolveReport`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HigherOrderStats {
    /// Iterations on which a higher-order candidate step was computed and tested.
    pub attempted: usize,
    /// Iterations on which the higher-order candidate step was accepted by the filter.
    pub accepted: usize,
}

/// Mutable state for [`HigherOrderGate`] across iterations of one filter run.
#[derive(Clone, Debug, Default)]
pub(crate) struct GateState {
    reject_streak: usize,
    backoff_skip: usize,
}

impl GateState {
    pub(crate) fn reset(&mut self) {
        self.reject_streak = 0;
        self.backoff_skip = 0;
    }

    /// Whether a higher-order candidate should be computed at this iteration.
    pub(crate) fn should_attempt(
        &mut self,
        gate: HigherOrderGate,
        local_iter: usize,
        e0: f64,
        dw: f64,
        _dc: f64,
    ) -> bool {
        match gate {
            HigherOrderGate::Always => true,
            HigherOrderGate::ResidualThreshold(tol) => dw == 0.0 && e0 <= tol,
            HigherOrderGate::CurvatureRatio { warmup, .. } => dw == 0.0 && local_iter >= warmup,
            HigherOrderGate::Adaptive => {
                if dw > ADAPTIVE_MAX_DW {
                    return false;
                }
                if self.backoff_skip > 0 {
                    self.backoff_skip -= 1;
                    return false;
                }
                true
            }
        }
    }

    /// Maximum allowed applied relative correction ratio `‖Δz_cand − Δz_N‖_W / ‖Δz_N‖_W` for `gate`.
    pub(crate) fn max_ratio(gate: HigherOrderGate) -> f64 {
        match gate {
            HigherOrderGate::Always => 10.0,
            HigherOrderGate::ResidualThreshold(_) => 2.0,
            HigherOrderGate::CurvatureRatio { max_ratio, .. } => max_ratio.max(0.0),
            HigherOrderGate::Adaptive => ADAPTIVE_MAX_RATIO,
        }
    }

    pub(crate) fn record_accepted(&mut self) {
        self.reject_streak = 0;
        self.backoff_skip = 0;
    }

    pub(crate) fn record_rejected(&mut self) {
        self.reject_streak = (self.reject_streak + 1).min(4);
        self.backoff_skip = match self.reject_streak {
            0 | 1 => 0,
            2 => 1,
            3 => 2,
            _ => 4,
        };
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// Symmetric sparse matrix-vector product `Y x`, where `structure` stores lower-triangle entries
/// `(row, col)` with `row >= col` and duplicate coordinates summed.
pub(crate) fn sym_spmv(
    structure: &[(usize, usize)],
    vals: &[f64],
    x: &[f64],
    n: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (&(i, j), &v) in structure.iter().zip(vals) {
        out[i] += v * x[j];
        if i != j {
            out[j] += v * x[i];
        }
    }
    out
}

/// Jacobian-vector product `J x` from coordinate structure `(row, col)` and values.
fn jac_mv(structure: &[(usize, usize)], vals: &[f64], x: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m];
    for (&(r, c), &v) in structure.iter().zip(vals) {
        out[r] += v * x[c];
    }
    out
}

/// Transposed Jacobian-vector product `Jᵀ y` from coordinate structure `(row, col)` and values.
fn jac_tmv(structure: &[(usize, usize)], vals: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (&(r, c), &v) in structure.iter().zip(vals) {
        out[c] += v * y[r];
    }
    out
}

// ---- Limited-memory PSB Higher-Order Secant Update (Welzel 2024) -----------------------------

/// Sparse + low-rank limited-memory PSB-HOSU symmetric 3-tensor approximation.
///
/// Stores the last `history` normalized pairs `(u_q, Ỹ_q)` where `u_q = s_q / ‖s_q‖₂` and
/// `Ỹ_q = Y_q / ‖s_q‖₂` has the exact lower-triangle sparsity pattern of the Lagrangian Hessian.
/// Rebuilds the exact Welzel (2024) representation `T_L = Σ_{j=0}^{L-1} U_j`,
/// `(U_j)_{abc} = (A_j)_{ab} (u_j)_c + (A_j)_{ac} (u_j)_b + (A_j)_{bc} (u_j)_a`, with
/// `A_j = Σ_{q=0}^j c_{j,q} Ỹ_q + Σ_{q=0}^j (u_q w_{j,q}ᵀ + w_{j,q} u_qᵀ)`.
pub struct LimitedHosu {
    n: usize,
    history: usize,
    hess_struct: Vec<(usize, usize)>,
    /// Rolling window of `(u_q, y_tilde_q)`.
    pairs: VecDeque<(Vec<f64>, Vec<f64>)>,
    /// Triangular sparse weights `c[j][q]` for `0 <= q <= j < L`.
    c: Vec<Vec<f64>>,
    /// Triangular rank-2 partner vectors `w[j][q]` (length `n`) for `0 <= q <= j < L`.
    w: Vec<Vec<Vec<f64>>>,
    /// True after a sliding-window eviction until `ensure_built` refreshes `(c, w)`.
    dirty: bool,
    /// Reusable scratch buffer of length `n` for SpMV / contraction work.
    scratch_p: Vec<f64>,
    scratch_v: Vec<f64>,
}

impl LimitedHosu {
    /// Create an empty `LimitedHosu` approximation for `n` variables with Hessian sparsity
    /// `hess_struct` and rolling window `history` (clamped to `>= 1`).
    pub fn new(n: usize, history: usize, hess_struct: Vec<(usize, usize)>) -> Self {
        let history = history.max(1);
        Self {
            n,
            history,
            hess_struct,
            pairs: VecDeque::with_capacity(history),
            c: Vec::with_capacity(history),
            w: Vec::with_capacity(history),
            dirty: false,
            scratch_p: vec![0.0; n],
            scratch_v: vec![0.0; n],
        }
    }

    /// Clear all stored secant pairs (retaining allocated vector capacity).
    pub fn reset(&mut self) {
        self.pairs.clear();
        self.c.clear();
        self.dirty = false;
    }

    /// Number of stored Hessian-difference pairs.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// True when at least one secant pair has been stored.
    pub fn is_ready(&self) -> bool {
        !self.pairs.is_empty()
    }

    /// True when no secant pairs are stored.
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Record a new Hessian-difference pair `(s, y_hess)` where `s = z_{k+1} − z_k` and
    /// `y_hess = H(z_{k+1}, λ_{k+1}) − H(z_k, λ_{k+1})` in `hess_struct` order.
    ///
    /// Returns `true` if accepted and `false` if skipped (tiny step or non-finite values).
    pub fn update(&mut self, s: &[f64], y_hess: &[f64], z_scale: f64) -> bool {
        debug_assert_eq!(s.len(), self.n);
        debug_assert_eq!(y_hess.len(), self.hess_struct.len());
        if self.n == 0 {
            return false;
        }
        let s_norm = l2_norm(s);
        let tol = 1e-12 * z_scale.abs().max(1.0);
        if !s_norm.is_finite() || s_norm <= tol || y_hess.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let inv = 1.0 / s_norm;
        let u: Vec<f64> = s.iter().map(|&v| v * inv).collect();
        let y_tilde: Vec<f64> = y_hess.iter().map(|&v| v * inv).collect();
        if self.pairs.len() == self.history {
            self.pairs.pop_front();
            self.pairs.push_back((u, y_tilde));
            // Defer full triangular rebuild until a contraction is actually requested.
            self.dirty = true;
        } else {
            self.pairs.push_back((u, y_tilde));
            if !self.dirty {
                let j = self.pairs.len() - 1;
                self.build_row(j);
            }
        }
        true
    }

    /// Ensure the triangular `(c, w)` representation is up to date before contracting.
    fn ensure_built(&mut self) {
        if !self.dirty {
            return;
        }
        let l = self.pairs.len();
        self.c.clear();
        for j in 0..l {
            self.build_row(j);
        }
        self.dirty = false;
    }

    /// Compute row `j` of `(c, w)` assuming rows `0..j` are already built, reusing `self.w[j]`
    /// buffers in place to avoid heap churn at large `n`.
    fn build_row(&mut self, j: usize) {
        let n = self.n;
        // Precompute g_q = Ỹ_q u_j and γ_q = u_qᵀ u_j for q = 0..=j.
        let uj = &self.pairs[j].0;
        let g_q: Vec<Vec<f64>> = (0..=j)
            .map(|q| sym_spmv(&self.hess_struct, &self.pairs[q].1, uj, n))
            .collect();
        let gamma: Vec<f64> = (0..j).map(|q| dot(&self.pairs[q].0, uj)).collect();

        // Ensure `self.w` has row `j` with `j + 1` zeroed vectors of length `n`.
        if self.w.len() <= j {
            self.w.push((0..=j).map(|_| vec![0.0; n]).collect());
        } else {
            let row = &mut self.w[j];
            for v in row.iter_mut().take(j + 1) {
                v.fill(0.0);
            }
            while row.len() <= j {
                row.push(vec![0.0; n]);
            }
        }
        let mut cj = vec![0.0; j + 1];
        cj[j] = 1.0;

        // Split `self.w` so `prev_w = &self.w[..j]` and `wj = &mut self.w[j]` do not alias.
        let (prev_w, rest_w) = self.w.split_at_mut(j);
        let wj = &mut rest_w[0];
        let p = &mut self.scratch_p;
        let vj = &mut self.scratch_v;
        let uj = &self.pairs[j].0;

        // Build R_j = Ỹ_j − Σ_{r=0}^{j-1} [γ_r A_r + u_r (A_r u_j)ᵀ + (A_r u_j) u_rᵀ].
        for r in 0..j {
            let gr = gamma[r];
            let cr = &self.c[r];
            let wr = &prev_w[r];
            if gr != 0.0 {
                for q in 0..=r {
                    cj[q] -= gr * cr[q];
                    let wrq = &wr[q];
                    let wjq = &mut wj[q];
                    for i in 0..n {
                        wjq[i] -= gr * wrq[i];
                    }
                }
            }
            // Compute p = A_r u_j and subtract (u_r pᵀ + p u_rᵀ) via wj[r] -= p.
            p.fill(0.0);
            for q in 0..=r {
                let crq = cr[q];
                if crq != 0.0 {
                    let gqq = &g_q[q];
                    for i in 0..n {
                        p[i] += crq * gqq[i];
                    }
                }
                let wrq = &wr[q];
                let wrq_dot_uj = dot(wrq, uj);
                let gq = gamma[q];
                let uq = &self.pairs[q].0;
                for i in 0..n {
                    p[i] += wrq_dot_uj * uq[i] + gq * wrq[i];
                }
            }
            let wjr = &mut wj[r];
            for i in 0..n {
                wjr[i] -= p[i];
            }
        }

        // v_j = R_j u_j.
        vj.fill(0.0);
        for q in 0..=j {
            let cjq = cj[q];
            if cjq != 0.0 {
                let gqq = &g_q[q];
                for i in 0..n {
                    vj[i] += cjq * gqq[i];
                }
            }
            if q < j {
                let wjq = &wj[q];
                let wjq_dot_uj = dot(wjq, uj);
                let gq = gamma[q];
                let uq = &self.pairs[q].0;
                for i in 0..n {
                    vj[i] += wjq_dot_uj * uq[i] + gq * wjq[i];
                }
            }
        }
        let alpha_j = dot(uj, vj);
        // A_j = R_j − ½(u_j v_jᵀ + v_j u_jᵀ) + (α_j / 3) u_j u_jᵀ,
        // so w_{j,j} = −½ v_j + (α_j / 6) u_j.
        let wjj = &mut wj[j];
        let coeff_u = alpha_j / 6.0;
        for i in 0..n {
            wjj[i] = -0.5 * vj[i] + coeff_u * uj[i];
        }

        self.c.push(cj);
    }

    /// Compute the symmetric bilinear contraction `T_L[d, e] ∈ ℝⁿ`.
    pub fn contract_de(&mut self, d: &[f64], e: &[f64]) -> Vec<f64> {
        debug_assert_eq!(d.len(), self.n);
        debug_assert_eq!(e.len(), self.n);
        self.ensure_built();
        let l = self.pairs.len();
        let n = self.n;
        let mut out = vec![0.0; n];
        if l == 0 || n == 0 {
            return out;
        }
        let hd: Vec<Vec<f64>> = (0..l)
            .map(|q| sym_spmv(&self.hess_struct, &self.pairs[q].1, d, n))
            .collect();
        let he: Vec<Vec<f64>> = (0..l)
            .map(|q| sym_spmv(&self.hess_struct, &self.pairs[q].1, e, n))
            .collect();
        let ud: Vec<f64> = (0..l).map(|q| dot(&self.pairs[q].0, d)).collect();
        let ue: Vec<f64> = (0..l).map(|q| dot(&self.pairs[q].0, e)).collect();

        let ad = &mut self.scratch_p;
        let ae = &mut self.scratch_v;
        for j in 0..l {
            ad.fill(0.0);
            ae.fill(0.0);
            for q in 0..=j {
                let cjq = self.c[j][q];
                let wjq = &self.w[j][q];
                let uq = &self.pairs[q].0;
                let wd = dot(wjq, d);
                let we = dot(wjq, e);
                let hdq = &hd[q];
                let heq = &he[q];
                let udq = ud[q];
                let ueq = ue[q];
                for i in 0..n {
                    ad[i] += cjq * hdq[i] + wd * uq[i] + udq * wjq[i];
                    ae[i] += cjq * heq[i] + we * uq[i] + ueq * wjq[i];
                }
            }
            let d_ae = dot(d, ae);
            let uj = &self.pairs[j].0;
            let uej = ue[j];
            let udj = ud[j];
            for i in 0..n {
                out[i] += uej * ad[i] + udj * ae[i] + d_ae * uj[i];
            }
        }
        out
    }

    /// Compute the quadratic directional contraction `T_L[d, d] ∈ ℝⁿ`.
    pub fn contract_dd(&mut self, d: &[f64]) -> Vec<f64> {
        debug_assert_eq!(d.len(), self.n);
        self.ensure_built();
        let l = self.pairs.len();
        let n = self.n;
        let mut out = vec![0.0; n];
        if l == 0 || n == 0 {
            return out;
        }
        let hd: Vec<Vec<f64>> = (0..l)
            .map(|q| sym_spmv(&self.hess_struct, &self.pairs[q].1, d, n))
            .collect();
        let ud: Vec<f64> = (0..l).map(|q| dot(&self.pairs[q].0, d)).collect();
        let ad = &mut self.scratch_p;
        for j in 0..l {
            ad.fill(0.0);
            for q in 0..=j {
                let cjq = self.c[j][q];
                let wjq = &self.w[j][q];
                let uq = &self.pairs[q].0;
                let wd = dot(wjq, d);
                let hdq = &hd[q];
                let udq = ud[q];
                for i in 0..n {
                    ad[i] += cjq * hdq[i] + wd * uq[i] + udq * wjq[i];
                }
            }
            let kappa = dot(d, ad);
            let two_ud = 2.0 * ud[j];
            let uj = &self.pairs[j].0;
            for i in 0..n {
                out[i] += two_ud * ad[i] + kappa * uj[i];
            }
        }
        out
    }
}

// ---- Schnabel–Frank (1984) Low-Rank Tensor Approximation -------------------------------------

struct SfPoint {
    z: Vec<f64>,
    grad: Vec<f64>,
    g: Vec<f64>,
    jac: Vec<f64>,
}

/// Schnabel–Frank (1984) low-rank tensor model from the last `history` accepted iterates.
///
/// Requires zero extra derivative evaluations and works with exact, BFGS, and L-BFGS Hessians.
pub struct SchnabelFrank {
    n: usize,
    m: usize,
    history: usize,
    jac_struct: Vec<(usize, usize)>,
    points: VecDeque<SfPoint>,
}

impl SchnabelFrank {
    /// Create an empty Schnabel–Frank model for `n` variables, `m` constraints, and rolling window
    /// `history` (clamped to `>= 1`).
    pub fn new(n: usize, m: usize, history: usize, jac_struct: Vec<(usize, usize)>) -> Self {
        let history = history.max(1);
        Self {
            n,
            m,
            history,
            jac_struct,
            points: VecDeque::with_capacity(history),
        }
    }

    /// Clear all stored past iterates.
    pub fn reset(&mut self) {
        self.points.clear();
    }

    /// Number of stored past iterates.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// True when at least one past iterate is stored.
    pub fn is_ready(&self) -> bool {
        !self.points.is_empty()
    }

    /// True when no past iterates are stored.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Store a past accepted iterate `(z, grad, g, jac)`.
    pub fn push(&mut self, z: Vec<f64>, grad: Vec<f64>, g: Vec<f64>, jac: Vec<f64>) {
        debug_assert_eq!(z.len(), self.n);
        debug_assert_eq!(grad.len(), self.n);
        debug_assert_eq!(g.len(), self.m);
        debug_assert_eq!(jac.len(), self.jac_struct.len());
        if self.points.len() == self.history {
            self.points.pop_front();
        }
        self.points.push_back(SfPoint { z, grad, g, jac });
    }

    /// Evaluate the Schnabel–Frank approximations at the current iterate `(z, grad, g, jac, λ)`:
    ///
    /// - `c_dd[r] ≈ Δzᵀ ∇²g_r(z) Δz`
    /// - `tvvp ≈ ∇³L(z, λ)[Δz, Δz] + 2 ∇²(Δλᵀ g(z)) Δz`
    ///
    /// `hess_mul(v)` computes `H_k v` for the current Hessian (exact sparse, BFGS, or L-BFGS).
    /// Returns `false` if no well-conditioned past steps are available or any result is non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        z: &[f64],
        grad: &[f64],
        g: &[f64],
        jac: &[f64],
        lambda: &[f64],
        dz: &[f64],
        dlambda: &[f64],
        hess_mul: impl Fn(&[f64]) -> Vec<f64>,
        c_dd: &mut [f64],
        tvvp: &mut [f64],
    ) -> bool {
        let (n, m) = (self.n, self.m);
        c_dd.fill(0.0);
        tvvp.fill(0.0);
        if self.points.is_empty() || n == 0 {
            return false;
        }
        let z_scale = z.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        let min_step = 1e-12 * z_scale;
        let max_step = 1e4 * z_scale;

        // Greedily select linearly independent past steps (most recent first) via MGS.
        let mut selected: Vec<(usize, Vec<f64>, Vec<f64>, f64)> = Vec::new(); // (idx, s, s_hat, len)
        let mut ortho: Vec<Vec<f64>> = Vec::new();
        for idx in (0..self.points.len()).rev() {
            let pt = &self.points[idx];
            let s: Vec<f64> = pt.z.iter().zip(z).map(|(a, b)| a - b).collect();
            let len = l2_norm(&s);
            if !len.is_finite() || len <= min_step || len > max_step {
                continue;
            }
            let s_hat: Vec<f64> = s.iter().map(|&v| v / len).collect();
            let mut q = s_hat.clone();
            for basis in &ortho {
                let proj = dot(&q, basis);
                for i in 0..n {
                    q[i] -= proj * basis[i];
                }
            }
            let q_norm = l2_norm(&q);
            if q_norm >= SF_INDEP_TOL {
                for v in &mut q {
                    *v /= q_norm;
                }
                ortho.push(q);
                selected.push((idx, s, s_hat, len));
            }
        }
        let p = selected.len();
        if p == 0 {
            return false;
        }

        // Build linear Gram matrix G_{ij} = ŝ_iᵀ ŝ_j and squared Gram matrix M_{ij} = (ŝ_iᵀ ŝ_j)².
        let mut gram = DenseMatrix::zeros(p);
        let mut gram2 = DenseMatrix::zeros(p);
        for i in 0..p {
            for j in 0..=i {
                let gij = if i == j {
                    1.0
                } else {
                    dot(&selected[i].2, &selected[j].2)
                };
                gram.set(i, j, gij);
                gram.set(j, i, gij);
                let mij = gij * gij;
                gram2.set(i, j, mij);
                gram2.set(j, i, mij);
            }
        }
        let Ok(fac_m) = Ldlt::factor(&gram2) else {
            return false;
        };
        let inr_m = fac_m.inertia();
        if inr_m.positive != p || inr_m.zero > 0 {
            return false;
        }

        // Solve M α = b where b_i = (ŝ_iᵀ Δz)² (one p × p solve replaces n + m solves!).
        let s_dot_dz: Vec<f64> = selected.iter().map(|(_, _, sh, _)| dot(sh, dz)).collect();
        let mut alpha: Vec<f64> = s_dot_dz.iter().map(|&v| v * v).collect();
        if fac_m.solve(&mut alpha).is_err() || alpha.iter().any(|v| !v.is_finite()) {
            return false;
        }

        // Current Lagrangian gradient G_k = ∇f(z_k) + J_kᵀ λ_k.
        let jt_lam = if m > 0 {
            jac_tmv(&self.jac_struct, jac, lambda, n)
        } else {
            vec![0.0; n]
        };
        let gk: Vec<f64> = (0..n).map(|i| grad[i] + jt_lam[i]).collect();

        for (j, &(idx, ref s, _, len)) in selected.iter().enumerate() {
            let aj = alpha[j];
            if aj == 0.0 {
                continue;
            }
            let pt = &self.points[idx];
            let scale = 2.0 / (len * len);
            if m > 0 {
                let js = jac_mv(&self.jac_struct, jac, s, m);
                for r in 0..m {
                    let rg = scale * (pt.g[r] - g[r] - js[r]);
                    c_dd[r] += aj * rg;
                }
            }
            let jt_pt_lam = if m > 0 {
                jac_tmv(&self.jac_struct, &pt.jac, lambda, n)
            } else {
                vec![0.0; n]
            };
            let hs = hess_mul(s);
            for i in 0..n {
                let gj = pt.grad[i] + jt_pt_lam[i];
                let rl = scale * (gj - gk[i] - hs[i]);
                tvvp[i] += aj * rl;
            }
        }

        // Cross term 2 ∇²(Δλᵀ g) Δz via secant projection on the linear Gram matrix G:
        // (J(z_j) − J(z_k))ᵀ Δλ / ℓ_j ≈ ∇²(Δλᵀ g) ŝ_j, projected via G γ = (ŝᵀ Δz).
        if m > 0 && dlambda.iter().any(|&v| v != 0.0) {
            if let Ok(fac_g) = Ldlt::factor(&gram) {
                let inr_g = fac_g.inertia();
                if inr_g.positive == p && inr_g.zero == 0 {
                    let mut gamma = s_dot_dz;
                    if fac_g.solve(&mut gamma).is_ok() && gamma.iter().all(|v| v.is_finite()) {
                        let jt_dl_k = jac_tmv(&self.jac_struct, jac, dlambda, n);
                        for (j, &(idx, _, _, len)) in selected.iter().enumerate() {
                            let gj = gamma[j];
                            if gj == 0.0 {
                                continue;
                            }
                            let jt_dl_pt =
                                jac_tmv(&self.jac_struct, &self.points[idx].jac, dlambda, n);
                            let coeff = 2.0 * gj / len;
                            for i in 0..n {
                                tvvp[i] += coeff * (jt_dl_pt[i] - jt_dl_k[i]);
                            }
                        }
                    }
                }
            }
        }

        c_dd.iter().all(|v| v.is_finite()) && tvvp.iter().all(|v| v.is_finite())
    }

    /// Evaluate only the secant constraint curvature `c_dd[r] ≈ Δzᵀ ∇²g_r(z) Δz` and add the
    /// multiplier-constraint cross term `2 ∇²(Δλᵀ g(z)) Δz` into `tvvp`, using stored `(z, g, J)`
    /// with zero extra derivative evaluations. Used to pair with [`LimitedHosu`] on constrained
    /// problems without extra AD sweeps.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_constraints_and_cross(
        &self,
        z: &[f64],
        g: &[f64],
        jac: &[f64],
        dz: &[f64],
        dlambda: &[f64],
        c_dd: &mut [f64],
        tvvp: &mut [f64],
    ) -> bool {
        let (n, m) = (self.n, self.m);
        c_dd.fill(0.0);
        if m == 0 {
            return true;
        }
        if self.points.is_empty() || n == 0 {
            return false;
        }
        let z_scale = z.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        let min_step = 1e-12 * z_scale;
        let max_step = 1e4 * z_scale;

        let mut selected: Vec<(usize, Vec<f64>, Vec<f64>, f64)> = Vec::new();
        let mut ortho: Vec<Vec<f64>> = Vec::new();
        for idx in (0..self.points.len()).rev() {
            let pt = &self.points[idx];
            let s: Vec<f64> = pt.z.iter().zip(z).map(|(a, b)| a - b).collect();
            let len = l2_norm(&s);
            if !len.is_finite() || len <= min_step || len > max_step {
                continue;
            }
            let s_hat: Vec<f64> = s.iter().map(|&v| v / len).collect();
            let mut q = s_hat.clone();
            for basis in &ortho {
                let proj = dot(&q, basis);
                for i in 0..n {
                    q[i] -= proj * basis[i];
                }
            }
            let q_norm = l2_norm(&q);
            if q_norm >= SF_INDEP_TOL {
                for v in &mut q {
                    *v /= q_norm;
                }
                ortho.push(q);
                selected.push((idx, s, s_hat, len));
            }
        }
        let p = selected.len();
        if p == 0 {
            return false;
        }

        let mut gram = DenseMatrix::zeros(p);
        let mut gram2 = DenseMatrix::zeros(p);
        for i in 0..p {
            for j in 0..=i {
                let gij = if i == j {
                    1.0
                } else {
                    dot(&selected[i].2, &selected[j].2)
                };
                gram.set(i, j, gij);
                gram.set(j, i, gij);
                let mij = gij * gij;
                gram2.set(i, j, mij);
                gram2.set(j, i, mij);
            }
        }
        let Ok(fac_m) = Ldlt::factor(&gram2) else {
            return false;
        };
        let inr_m = fac_m.inertia();
        if inr_m.positive != p || inr_m.zero > 0 {
            return false;
        }

        let s_dot_dz: Vec<f64> = selected.iter().map(|(_, _, sh, _)| dot(sh, dz)).collect();
        let mut alpha: Vec<f64> = s_dot_dz.iter().map(|&v| v * v).collect();
        if fac_m.solve(&mut alpha).is_err() || alpha.iter().any(|v| !v.is_finite()) {
            return false;
        }

        for (j, &(idx, ref s, _, len)) in selected.iter().enumerate() {
            let aj = alpha[j];
            if aj == 0.0 {
                continue;
            }
            let pt = &self.points[idx];
            let scale = 2.0 / (len * len);
            let js = jac_mv(&self.jac_struct, jac, s, m);
            for r in 0..m {
                let rg = scale * (pt.g[r] - g[r] - js[r]);
                c_dd[r] += aj * rg;
            }
        }

        if dlambda.iter().any(|&v| v != 0.0) {
            if let Ok(fac_g) = Ldlt::factor(&gram) {
                let inr_g = fac_g.inertia();
                if inr_g.positive == p && inr_g.zero == 0 {
                    let mut gamma = s_dot_dz;
                    if fac_g.solve(&mut gamma).is_ok() && gamma.iter().all(|v| v.is_finite()) {
                        let jt_dl_k = jac_tmv(&self.jac_struct, jac, dlambda, n);
                        for (j, &(idx, _, _, len)) in selected.iter().enumerate() {
                            let gj = gamma[j];
                            if gj == 0.0 {
                                continue;
                            }
                            let jt_dl_pt =
                                jac_tmv(&self.jac_struct, &self.points[idx].jac, dlambda, n);
                            let coeff = 2.0 * gj / len;
                            for i in 0..n {
                                tvvp[i] += coeff * (jt_dl_pt[i] - jt_dl_k[i]);
                            }
                        }
                    }
                }
            }
        }

        c_dd.iter().all(|v| v.is_finite()) && tvvp.iter().all(|v| v.is_finite())
    }
}

// ---- Barrier KKT Chebyshev, Rational Halley, and Full Matrix (Midpoint) Halley ---------------

/// Assemble the reduced `(n + m)` Chebyshev corrector right-hand side for the already-factored
/// primal-dual KKT matrix `K`:
///
/// ```text
/// rhs_z = −½ tvvp − (Δz_N ⊙ Δv_{L,N}) / (z − lo) − (Δz_N ⊙ Δv_{U,N}) / (hi − z)
/// rhs_λ = −½ c_dd
/// ```
///
/// where `tvvp = ∇³L[Δz_N, Δz_N] + 2 ∇²(Δλ_Nᵀ g) Δz_N` and `c_dd[r] = Δz_Nᵀ ∇²g_r Δz_N`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chebyshev_rhs(
    z: &[f64],
    lo: &[f64],
    hi: &[f64],
    dz_n: &[f64],
    dvl_n: &[f64],
    dvu_n: &[f64],
    tvvp: &[f64],
    c_dd: &[f64],
) -> Vec<f64> {
    let n = z.len();
    let m = c_dd.len();
    let mut rhs = Vec::with_capacity(n + m);
    for k in 0..n {
        let mut r = -0.5 * tvvp[k];
        if lo[k].is_finite() {
            r -= (dz_n[k] * dvl_n[k]) / (z[k] - lo[k]);
        }
        if hi[k].is_finite() {
            r -= (dz_n[k] * dvu_n[k]) / (hi[k] - z[k]);
        }
        rhs.push(r);
    }
    for &c in c_dd {
        rhs.push(-0.5 * c);
    }
    rhs
}

/// Recover the bound-multiplier components `(Δv_{L,C}, Δv_{U,C})` of the Chebyshev corrector from
/// the primal corrector `Δz_C`:
///
/// ```text
/// Δv_{L,C} = −(Δz_N Δv_{L,N} + v_L Δz_C) / (z − lo)
/// Δv_{U,C} = +(Δz_N Δv_{U,N} + v_U Δz_C) / (hi − z)
/// ```
#[allow(clippy::too_many_arguments)]
pub(crate) fn recover_chebyshev_bounds(
    z: &[f64],
    lo: &[f64],
    hi: &[f64],
    vl: &[f64],
    vu: &[f64],
    dz_n: &[f64],
    dvl_n: &[f64],
    dvu_n: &[f64],
    dz_c: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = z.len();
    let mut dvl_c = vec![0.0; n];
    let mut dvu_c = vec![0.0; n];
    for k in 0..n {
        if lo[k].is_finite() {
            dvl_c[k] = -(dz_n[k] * dvl_n[k] + vl[k] * dz_c[k]) / (z[k] - lo[k]);
        }
        if hi[k].is_finite() {
            dvu_c[k] = (dz_n[k] * dvu_n[k] + vu[k] * dz_c[k]) / (hi[k] - z[k]);
        }
    }
    (dvl_c, dvu_c)
}

/// Combined higher-order primal-dual step and applied relative correction ratio
/// `‖Δz_cand − Δz_N‖_W / ‖Δz_N‖_W`.
pub(crate) struct HigherOrderStep {
    pub(crate) dz: Vec<f64>,
    pub(crate) dl: Vec<f64>,
    pub(crate) dvl: Vec<f64>,
    pub(crate) dvu: Vec<f64>,
    pub(crate) corr_ratio: f64,
}

/// Combine the Newton step `Δw_N` and Chebyshev corrector `Δw_C` into either a Chebyshev step
/// (`β = 1`) or a Rational / Subspace Halley step (`β = 1 / (1 − ρ)` with scale-weighted
/// `ρ = ⟨Δz_N, Δz_C⟩_W / ‖Δz_N‖_W²` clamped to `[−10, 0.5]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_corrector(
    method: StepMethod,
    z: &[f64],
    dz_n: &[f64],
    dl_n: &[f64],
    dvl_n: &[f64],
    dvu_n: &[f64],
    dz_c: &[f64],
    dl_c: &[f64],
    dvl_c: &[f64],
    dvu_c: &[f64],
) -> HigherOrderStep {
    let n = z.len();
    let mut num = 0.0;
    let mut den = 0.0;
    let mut c_norm2 = 0.0;
    for k in 0..n {
        let s = 1.0 + z[k].abs();
        let w = 1.0 / (s * s);
        num += w * dz_n[k] * dz_c[k];
        den += w * dz_n[k] * dz_n[k];
        c_norm2 += w * dz_c[k] * dz_c[k];
    }
    let raw_ratio = if den > 0.0 {
        (c_norm2 / den).sqrt()
    } else if c_norm2 == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    let beta = match method {
        StepMethod::Halley | StepMethod::HalleyShamanskii => {
            let rho = if den > 1e-30 {
                (num / den).clamp(RATIONAL_RHO_MIN, RATIONAL_RHO_MAX)
            } else {
                0.0
            };
            1.0 / (1.0 - rho)
        }
        _ => 1.0,
    };
    // Measure the applied perturbation `‖β Δz_C‖_W / ‖Δz_N‖_W` so Rational Halley's self-damping
    // (`β < 1` when `ρ < 0`) is reflected accurately, matching Full Matrix Halley's definition.
    let corr_ratio = beta * raw_ratio;
    let dz = dz_n.iter().zip(dz_c).map(|(a, b)| a + beta * b).collect();
    let dl = dl_n.iter().zip(dl_c).map(|(a, b)| a + beta * b).collect();
    let dvl = dvl_n.iter().zip(dvl_c).map(|(a, b)| a + beta * b).collect();
    let dvu = dvu_n.iter().zip(dvu_c).map(|(a, b)| a + beta * b).collect();
    HigherOrderStep {
        dz,
        dl,
        dvl,
        dvu,
        corr_ratio,
    }
}

/// Strictly interior midpoint state `(z + ½ Δz_N, λ + ½ Δλ_N, v_L + ½ Δv_{L,N}, v_U + ½ Δv_{U,N})`
/// for [`StepMethod::FullHalley`].
pub(crate) struct MidpointState {
    pub(crate) z_mid: Vec<f64>,
    pub(crate) lambda_mid: Vec<f64>,
    pub(crate) s_lo_mid: Vec<f64>,
    pub(crate) s_hi_mid: Vec<f64>,
    pub(crate) vl_mid: Vec<f64>,
    pub(crate) vu_mid: Vec<f64>,
    pub(crate) sigma_mid: Vec<f64>,
}

/// Build the midpoint primal-dual state for [`StepMethod::FullHalley`], returning `None` if any
/// midpoint slack or bound multiplier leaves the strict positive interior.
#[allow(clippy::too_many_arguments)]
pub(crate) fn midpoint_state(
    z: &[f64],
    lo: &[f64],
    hi: &[f64],
    lambda: &[f64],
    vl: &[f64],
    vu: &[f64],
    dz_n: &[f64],
    dl_n: &[f64],
    dvl_n: &[f64],
    dvu_n: &[f64],
) -> Option<MidpointState> {
    let n = z.len();
    let m = lambda.len();
    let mut z_mid = Vec::with_capacity(n);
    let mut s_lo_mid = vec![0.0; n];
    let mut s_hi_mid = vec![0.0; n];
    let mut vl_mid = vec![0.0; n];
    let mut vu_mid = vec![0.0; n];
    let mut sigma_mid = vec![0.0; n];
    for k in 0..n {
        let zm = z[k] + 0.5 * dz_n[k];
        if !zm.is_finite() {
            return None;
        }
        z_mid.push(zm);
        let mut sig = 0.0;
        if lo[k].is_finite() {
            let sm = zm - lo[k];
            let vm = vl[k] + 0.5 * dvl_n[k];
            if !sm.is_finite() || !vm.is_finite() || sm <= 0.0 || vm <= 0.0 {
                return None;
            }
            s_lo_mid[k] = sm;
            vl_mid[k] = vm;
            sig += vm / sm;
        }
        if hi[k].is_finite() {
            let sm = hi[k] - zm;
            let vm = vu[k] + 0.5 * dvu_n[k];
            if !sm.is_finite() || !vm.is_finite() || sm <= 0.0 || vm <= 0.0 {
                return None;
            }
            s_hi_mid[k] = sm;
            vu_mid[k] = vm;
            sig += vm / sm;
        }
        if !sig.is_finite() {
            return None;
        }
        sigma_mid[k] = sig;
    }
    let mut lambda_mid = Vec::with_capacity(m);
    for r in 0..m {
        let lm = lambda[r] + 0.5 * dl_n[r];
        if !lm.is_finite() {
            return None;
        }
        lambda_mid.push(lm);
    }
    Some(MidpointState {
        z_mid,
        lambda_mid,
        s_lo_mid,
        s_hi_mid,
        vl_mid,
        vu_mid,
        sigma_mid,
    })
}

/// Assemble the reduced `(n + m)` right-hand side of the midpoint Full Matrix Halley KKT system:
///
/// ```text
/// rhs_z = −F_z − ((z − lo) v_L − μ) / s_{L,m} + ((hi − z) v_U − μ) / s_{U,m}
/// rhs_λ = −g(z)
/// ```
///
/// where `dual_damped[k] = F_z[k] = (∇f + d_damp + Jᵀ λ − v_L + v_U)_k`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn full_halley_rhs(
    z: &[f64],
    lo: &[f64],
    hi: &[f64],
    vl: &[f64],
    vu: &[f64],
    dual_damped: &[f64],
    g: &[f64],
    mu: f64,
    mid: &MidpointState,
) -> Vec<f64> {
    let n = z.len();
    let m = g.len();
    let mut rhs = Vec::with_capacity(n + m);
    for k in 0..n {
        let mut r = -dual_damped[k];
        if lo[k].is_finite() {
            r -= ((z[k] - lo[k]) * vl[k] - mu) / mid.s_lo_mid[k];
        }
        if hi[k].is_finite() {
            r += ((hi[k] - z[k]) * vu[k] - mu) / mid.s_hi_mid[k];
        }
        rhs.push(r);
    }
    for &gr in g {
        rhs.push(-gr);
    }
    rhs
}

/// Recover `(Δv_{L,H}, Δv_{U,H})` from the primal Full Matrix Halley step `Δz_H`:
///
/// ```text
/// Δv_{L,H} = (μ − (z − lo) v_L − v_{L,m} Δz_H) / s_{L,m}
/// Δv_{U,H} = (μ − (hi − z) v_U + v_{U,m} Δz_H) / s_{U,m}
/// ```
#[allow(clippy::too_many_arguments)]
pub(crate) fn recover_full_halley_bounds(
    z: &[f64],
    lo: &[f64],
    hi: &[f64],
    vl: &[f64],
    vu: &[f64],
    mu: f64,
    mid: &MidpointState,
    dz_h: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = z.len();
    let mut dvl_h = vec![0.0; n];
    let mut dvu_h = vec![0.0; n];
    for k in 0..n {
        if lo[k].is_finite() {
            dvl_h[k] = (mu - (z[k] - lo[k]) * vl[k] - mid.vl_mid[k] * dz_h[k]) / mid.s_lo_mid[k];
        }
        if hi[k].is_finite() {
            dvu_h[k] = (mu - (hi[k] - z[k]) * vu[k] + mid.vu_mid[k] * dz_h[k]) / mid.s_hi_mid[k];
        }
    }
    (dvl_h, dvu_h)
}

/// Assemble the reduced `(n + m)` Shamanskii refinement right-hand side for the already-factored
/// Newton KKT matrix `F'_μ(w_k)` evaluated at the Halley trial state `w_H = (z_H, λ_H, v_{L,H},
/// v_{U,H})`:
///
/// ```text
/// rhs_z = −F_z(w_H) − ((z_H − lo) v_{L,H} − μ) / (z_k − lo)
///                   + ((hi − z_H) v_{U,H} − μ) / (hi − z_k)
/// rhs_λ = −g(z_H)
/// ```
///
/// where `dual_damped_h[k] = (∇f(z_H) + d_damp + J(z_H)ᵀ λ_H − v_{L,H} + v_{U,H})_k`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shamanskii_rhs(
    z_k: &[f64],
    lo: &[f64],
    hi: &[f64],
    z_h: &[f64],
    vl_h: &[f64],
    vu_h: &[f64],
    dual_damped_h: &[f64],
    g_h: &[f64],
    mu: f64,
) -> Vec<f64> {
    let n = z_k.len();
    let m = g_h.len();
    let mut rhs = Vec::with_capacity(n + m);
    for k in 0..n {
        let mut r = -dual_damped_h[k];
        if lo[k].is_finite() {
            let r_lo = (z_h[k] - lo[k]) * vl_h[k] - mu;
            r -= r_lo / (z_k[k] - lo[k]);
        }
        if hi[k].is_finite() {
            let r_hi = (hi[k] - z_h[k]) * vu_h[k] - mu;
            r += r_hi / (hi[k] - z_k[k]);
        }
        rhs.push(r);
    }
    for &gr in g_h {
        rhs.push(-gr);
    }
    rhs
}

/// Recover bound-multiplier refinements `(Δv_{L,S}, Δv_{U,S})` from the primal Shamanskii
/// refinement `Δz_S` solved on the already-factored Newton KKT matrix `F'_μ(w_k)`:
///
/// ```text
/// Δv_{L,S} = (μ − (z_H − lo) v_{L,H} − v_{L,k} Δz_S) / (z_k − lo)
/// Δv_{U,S} = (μ − (hi − z_H) v_{U,H} + v_{U,k} Δz_S) / (hi − z_k)
/// ```
#[allow(clippy::too_many_arguments)]
pub(crate) fn recover_shamanskii_bounds(
    z_k: &[f64],
    lo: &[f64],
    hi: &[f64],
    vl_k: &[f64],
    vu_k: &[f64],
    z_h: &[f64],
    vl_h: &[f64],
    vu_h: &[f64],
    mu: f64,
    dz_s: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = z_k.len();
    let mut dvl_s = vec![0.0; n];
    let mut dvu_s = vec![0.0; n];
    for k in 0..n {
        if lo[k].is_finite() {
            dvl_s[k] = (mu - (z_h[k] - lo[k]) * vl_h[k] - vl_k[k] * dz_s[k]) / (z_k[k] - lo[k]);
        }
        if hi[k].is_finite() {
            dvu_s[k] = (mu - (hi[k] - z_h[k]) * vu_h[k] + vu_k[k] * dz_s[k]) / (hi[k] - z_k[k]);
        }
    }
    (dvl_s, dvu_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force dense `n × n × n` Welzel (2024) eq. (4.16) PSB-HOSU update as an independent
    /// reference oracle for verifying [`LimitedHosu`].
    fn dense_welzel_hosu(n: usize, pairs: &[(&[f64], &[Vec<f64>])]) -> Vec<Vec<Vec<f64>>> {
        let mut t = vec![vec![vec![0.0; n]; n]; n];
        for (s, y_mat) in pairs {
            let norm = l2_norm(s);
            let u: Vec<f64> = s.iter().map(|&v| v / norm).collect();
            let mut r = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    let mut tu = 0.0;
                    for k in 0..n {
                        tu += t[i][j][k] * u[k];
                    }
                    r[i][j] = y_mat[i][j] / norm - tu;
                }
            }
            let mut v = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    v[i] += r[i][j] * u[j];
                }
            }
            let alpha = dot(&u, &v);
            let mut a = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    a[i][j] =
                        r[i][j] - 0.5 * (u[i] * v[j] + v[i] * u[j]) + (alpha / 3.0) * u[i] * u[j];
                }
            }
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        t[i][j][k] += a[i][j] * u[k] + a[i][k] * u[j] + a[j][k] * u[i];
                    }
                }
            }
        }
        t
    }

    #[test]
    fn limited_hosu_matches_dense_welzel_oracle_and_satisfies_secant_and_symmetry() {
        let n = 4;
        let mut structure = Vec::new();
        for i in 0..n {
            for j in 0..=i {
                structure.push((i, j));
            }
        }
        // True symmetric 3-tensor T*_{ijk} = 1 + 0.3*(i+j+k) - 0.1*(i*j + j*k + i*k) + 0.05*i*j*k.
        let mut t_true = vec![vec![vec![0.0; n]; n]; n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let (a, b, c) = (i as f64, j as f64, k as f64);
                    t_true[i][j][k] =
                        1.0 + 0.3 * (a + b + c) - 0.1 * (a * b + b * c + a * c) + 0.05 * a * b * c;
                }
            }
        }
        let steps: Vec<Vec<f64>> = vec![
            vec![0.4, -0.2, 0.7, 0.1],
            vec![-0.3, 0.8, 0.2, -0.5],
            vec![0.5, 0.3, -0.6, 0.9],
            vec![-0.1, -0.4, 0.5, 0.6],
            vec![0.7, -0.1, -0.2, 0.3],
        ];
        let mut hosu = LimitedHosu::new(n, 4, structure.clone());
        let mut dense_pairs: Vec<(Vec<f64>, Vec<Vec<f64>>)> = Vec::new();
        for s in &steps {
            let mut y_mat = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        y_mat[i][j] += t_true[i][j][k] * s[k];
                    }
                }
            }
            let y_sparse: Vec<f64> = structure.iter().map(|&(i, j)| y_mat[i][j]).collect();
            assert!(hosu.update(s, &y_sparse, 1.0));
            dense_pairs.push((s.clone(), y_mat));
        }
        // Rolling window of 4 drops the first pair.
        assert_eq!(hosu.len(), 4);
        let window: Vec<(&[f64], &[Vec<f64>])> = dense_pairs[1..]
            .iter()
            .map(|(s, y)| (s.as_slice(), y.as_slice()))
            .collect();
        let t_ref = dense_welzel_hosu(n, &window);

        // Compare contractions T[d, e] and T[d, d] against brute-force dense 3-tensor to 1e-12.
        let d = [0.6, -0.9, 0.2, 1.1];
        let e = [-0.3, 0.4, 1.2, -0.7];
        let got_de = hosu.contract_de(&d, &e);
        let got_ed = hosu.contract_de(&e, &d);
        let got_dd = hosu.contract_dd(&d);
        for i in 0..n {
            let mut want_de = 0.0;
            let mut want_dd = 0.0;
            for j in 0..n {
                for k in 0..n {
                    want_de += t_ref[i][j][k] * d[j] * e[k];
                    want_dd += t_ref[i][j][k] * d[j] * d[k];
                }
            }
            assert!(
                (got_de[i] - want_de).abs() < 1e-12,
                "T[d,e][{i}]: {} vs {want_de}",
                got_de[i]
            );
            assert!(
                (got_de[i] - got_ed[i]).abs() < 1e-12,
                "symmetry at {i}: {} vs {}",
                got_de[i],
                got_ed[i]
            );
            assert!(
                (got_dd[i] - want_dd).abs() < 1e-12,
                "T[d,d][{i}]: {} vs {want_dd}",
                got_dd[i]
            );
        }

        // Exact secant equation on the latest pair: T_L[s_last, e] == Y_last e.
        let (s_last, y_last) = dense_pairs.last().unwrap();
        let sec = hosu.contract_de(s_last, &e);
        for i in 0..n {
            let want: f64 = (0..n).map(|j| y_last[i][j] * e[j]).sum();
            assert!(
                (sec[i] - want).abs() < 1e-12,
                "secant[{i}]: {} vs {want}",
                sec[i]
            );
        }
    }

    #[test]
    fn limited_hosu_handles_repeated_collinear_steps_without_singularity() {
        let structure = vec![(0, 0), (1, 0), (1, 1)];
        let mut hosu = LimitedHosu::new(2, 3, structure);
        let s = [1.0, 0.0];
        assert!(hosu.update(&s, &[2.0, 0.5, 1.0], 1.0));
        // Updated curvature along the exact same direction overwrites the stale secant cleanly.
        assert!(hosu.update(&s, &[4.0, 1.0, 2.0], 1.0));
        let sec = hosu.contract_de(&s, &[0.3, -0.7]);
        let want = [4.0 * 0.3 + 1.0 * (-0.7), 1.0 * 0.3 + 2.0 * (-0.7)];
        for i in 0..2 {
            assert!((sec[i] - want[i]).abs() < 1e-12, "{sec:?} vs {want:?}");
        }
    }

    #[test]
    fn schnabel_frank_interpolates_cubic_objective_and_quadratic_constraint_exactly() {
        // f(x, y) = ⅓ x³ + x² y − ½ y³, g(x, y) = x² + 3 x y − 2 y².
        let eval_fn = |z: &[f64]| {
            let (x, y) = (z[0], z[1]);
            let grad = vec![x * x + 2.0 * x * y, x * x - 1.5 * y * y];
            let g = vec![x * x + 3.0 * x * y - 2.0 * y * y];
            let jac = vec![2.0 * x + 3.0 * y, 3.0 * x - 4.0 * y];
            (grad, g, jac)
        };
        let jac_struct = vec![(0, 0), (0, 1)];
        let mut sf = SchnabelFrank::new(2, 1, 4, jac_struct);
        let z0 = [1.0, -0.5];
        let s1 = [0.6, 0.2];
        let s2 = [-0.3, 0.7];
        for s in [&s1, &s2] {
            let zp = vec![z0[0] + s[0], z0[1] + s[1]];
            let (gr, gv, jv) = eval_fn(&zp);
            sf.push(zp, gr, gv, jv);
        }
        let (grad0, g0, jac0) = eval_fn(&z0);
        let lam = [0.8];
        let dlam = [-0.4];
        // Exact Hessian of L = f + λ g at z0:
        // H_f = [[2x+2y, 2x], [2x, -3y]], H_g = [[2, 3], [3, -4]].
        let h00 = 2.0 * z0[0] + 2.0 * z0[1] + lam[0] * 2.0;
        let h01 = 2.0 * z0[0] + lam[0] * 3.0;
        let h11 = -3.0 * z0[1] + lam[0] * (-4.0);
        let hess_mul = |v: &[f64]| vec![h00 * v[0] + h01 * v[1], h01 * v[0] + h11 * v[1]];

        // Along a stored direction dz = s1, Schnabel–Frank must interpolate ∇³L[s1, s1],
        // 2 ∇²(dlam g) s1, and s1ᵀ ∇²g s1 EXACTLY.
        let mut c_dd = vec![0.0; 1];
        let mut tvvp = vec![0.0; 2];
        assert!(
            sf.evaluate(&z0, &grad0, &g0, &jac0, &lam, &s1, &dlam, hess_mul, &mut c_dd, &mut tvvp)
        );
        // Exact c_dd = s1ᵀ [[2, 3], [3, -4]] s1
        let want_cdd = 2.0 * s1[0] * s1[0] + 6.0 * s1[0] * s1[1] - 4.0 * s1[1] * s1[1];
        assert!(
            (c_dd[0] - want_cdd).abs() < 1e-12,
            "c_dd: {} vs {want_cdd}",
            c_dd[0]
        );
        // Exact ∇³f[s1, s1]: f_xxx=2, f_xxy=2, f_xyy=0, f_yyy=-3.
        //   (∇³f[d, d])_0 = 2 d0² + 4 d0 d1
        //   (∇³f[d, d])_1 = 2 d0² − 3 d1²
        // Exact 2 ∇²(dlam g) s1 = 2 dlam * [[2, 3], [3, -4]] s1.
        let want_tvvp0 =
            2.0 * s1[0] * s1[0] + 4.0 * s1[0] * s1[1] + 2.0 * dlam[0] * (2.0 * s1[0] + 3.0 * s1[1]);
        let want_tvvp1 =
            2.0 * s1[0] * s1[0] - 3.0 * s1[1] * s1[1] + 2.0 * dlam[0] * (3.0 * s1[0] - 4.0 * s1[1]);
        assert!(
            (tvvp[0] - want_tvvp0).abs() < 1e-11 && (tvvp[1] - want_tvvp1).abs() < 1e-11,
            "tvvp: {tvvp:?} vs [{want_tvvp0}, {want_tvvp1}]"
        );
    }

    #[test]
    fn rational_halley_solves_upper_bound_complementarity_in_one_step() {
        // min -z s.t. z <= 1 with barrier μ = 1. Exact barrier optimum: z* = 0, v_U* = 1.
        // Start at z = 0.5, v_U = 0.5: Newton overshoots to z = -0.5, Chebyshev stalls at z = 0.5,
        // Rational Halley lands on (z*, v_U*) = (0, 1) in a SINGLE step!
        let z = [0.5];
        let lo = [f64::NEG_INFINITY];
        let hi = [1.0];
        let vl = [0.0];
        let vu = [0.5];
        let mu = 1.0;
        let sigma = vu[0] / (hi[0] - z[0]); // 1.0
        let dz_n = [-(-1.0 + mu / (hi[0] - z[0])) / sigma]; // -1.0
        let dvl_n = [0.0];
        let dvu_n = [mu / (hi[0] - z[0]) - vu[0] + sigma * dz_n[0]]; // +0.5

        let rhs_c = chebyshev_rhs(&z, &lo, &hi, &dz_n, &dvl_n, &dvu_n, &[0.0], &[]);
        let dz_c = [rhs_c[0] / sigma]; // +1.0
        let (dvl_c, dvu_c) =
            recover_chebyshev_bounds(&z, &lo, &hi, &vl, &vu, &dz_n, &dvl_n, &dvu_n, &dz_c);

        let cheb = combine_corrector(
            StepMethod::Chebyshev,
            &z,
            &dz_n,
            &[],
            &dvl_n,
            &dvu_n,
            &dz_c,
            &[],
            &dvl_c,
            &dvu_c,
        );
        assert!(cheb.dz[0].abs() < 1e-15, "Chebyshev stalls: {:?}", cheb.dz);
        assert!((cheb.corr_ratio - 1.0).abs() < 1e-15);

        let halley = combine_corrector(
            StepMethod::Halley,
            &z,
            &dz_n,
            &[],
            &dvl_n,
            &dvu_n,
            &dz_c,
            &[],
            &dvl_c,
            &dvu_c,
        );
        assert!(
            ((z[0] + halley.dz[0]) - 0.0).abs() < 1e-15
                && ((vu[0] + halley.dvu[0]) - 1.0).abs() < 1e-15,
            "Halley exact in 1 step: z={} vu={}",
            z[0] + halley.dz[0],
            vu[0] + halley.dvu[0]
        );
        // Applied perturbation ratio reflects Rational Halley's β = 0.5 damping.
        assert!(
            (halley.corr_ratio - 0.5).abs() < 1e-15,
            "halley corr_ratio={}",
            halley.corr_ratio
        );
    }

    #[test]
    fn adaptive_gate_allows_mild_regularization_and_backs_off_gently() {
        let mut g = GateState::default();
        // Mild primal/constraint regularization still attempts; heavy regularization skips.
        assert!(g.should_attempt(HigherOrderGate::Adaptive, 0, 10.0, 1e-4, 1e-8));
        assert!(g.should_attempt(HigherOrderGate::Adaptive, 0, 10.0, 1e2, 1e-8));
        assert!(!g.should_attempt(HigherOrderGate::Adaptive, 0, 10.0, 1e3, 0.0));

        // 1st rejection: no skip.
        g.record_rejected();
        assert!(g.should_attempt(HigherOrderGate::Adaptive, 1, 1.0, 0.0, 0.0));

        // 2nd consecutive rejection: skip 1 iteration, then try again.
        g.record_rejected();
        assert!(!g.should_attempt(HigherOrderGate::Adaptive, 2, 1.0, 0.0, 0.0));
        assert!(g.should_attempt(HigherOrderGate::Adaptive, 3, 1.0, 0.0, 0.0));

        // Acceptance resets streak.
        g.record_accepted();
        g.record_rejected();
        assert!(g.should_attempt(HigherOrderGate::Adaptive, 4, 1.0, 0.0, 0.0));
    }

    #[test]
    fn full_halley_midpoint_achieves_cubic_convergence_on_complementarity() {
        // Same problem: z* = 0, v_U* = 1, μ = 1. Perturb by (eps, delta) and verify error scales
        // cubically as ½ eps delta².
        let mu = 1.0;
        let lo = [f64::NEG_INFINITY];
        let hi = [1.0];
        let vl = [0.0];
        for eps in [1e-2_f64, 1e-3] {
            let delta = eps;
            let z = [eps];
            let vu = [1.0 + delta];
            let s_u = hi[0] - z[0];
            let sigma = vu[0] / s_u;
            let dz_n = [-(-1.0 + mu / s_u) / sigma];
            let dvl_n = [0.0];
            let dvu_n = [mu / s_u - vu[0] + sigma * dz_n[0]];

            let mid = midpoint_state(&z, &lo, &hi, &[], &vl, &vu, &dz_n, &[], &dvl_n, &dvu_n)
                .expect("strictly interior midpoint");
            let dual_damped = [-1.0 + vu[0]];
            let rhs = full_halley_rhs(&z, &lo, &hi, &vl, &vu, &dual_damped, &[], mu, &mid);
            let dz_h = [rhs[0] / mid.sigma_mid[0]];
            let (_, dvu_h) = recover_full_halley_bounds(&z, &lo, &hi, &vl, &vu, mu, &mid, &dz_h);
            let z_next = z[0] + dz_h[0];
            let vu_next = vu[0] + dvu_h[0];
            let expected = 0.5 * eps * delta * delta;
            assert!(
                (z_next - expected).abs() < 2.0 * eps.powi(4) + 1e-15,
                "eps={eps}: z_next={z_next:e} vs {expected:e}"
            );
            assert!((vu_next - 1.0).abs() < 1e-14, "vu_next={vu_next}");
        }
    }
}
