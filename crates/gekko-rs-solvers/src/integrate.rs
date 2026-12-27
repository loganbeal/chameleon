//! Time integration of a dynamic model (docs/numerical/shooting.md §3).
//!
//! The model is the DAE `F(ẋ, x, z, p) = 0` of [`gekko_rs_core::dae`], with exact Jacobians from
//! the autodiff tape. Three methods:
//!
//! - [`Method::Radau`]: Radau IIA with 3 stages (order 5, stiffly accurate, L-stable), adaptive
//!   step size with a step-doubling error estimate. For stiff models and index-1 DAEs.
//! - [`Method::Rk45`]: the explicit Dormand–Prince 5(4) pair, adaptive with its embedded
//!   estimate. Each stage solves `F` for `(ẋ, z)` at the stage state (index 1 required).
//! - [`Method::Collocation`]: GEKKO's Gauss–Lobatto collocation with `NODES` points, one step per
//!   grid interval and parameters held as in the simultaneous transcription (A-15). This matches
//!   collocated IMODE 7 simulation.
//!
//! Inputs (parameters, decisions) are held over each grid interval at the value from its start
//! (zero-order hold; a decision with MV_TYPE = 1 moves linearly), and at every grid point the
//! algebraic variables are recomputed with the new value of the inputs. Variable bounds and
//! inequalities are not imposed by the integrator: callers check them on the result.
//!
//! References: E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II*, 2nd ed.,
//! Springer 1996, §IV.5 (Radau IIA tableau, collocation methods), §IV.8 (Newton iteration), §VI.1
//! (index-1 DAEs); E. Hairer, S. P. Nørsett, G. Wanner, *Solving ODEs I*, §II.4 (step-doubling
//! error estimate, step size control); J. R. Dormand, P. J. Prince, *A family of embedded
//! Runge–Kutta formulae*, J. Comput. Appl. Math. 6 (1980) 19–26.

// Stage loops index several arrays by stage and component together; indexed loops read clearer.
#![allow(clippy::needless_range_loop)]

use gekko_rs_autodiff::{AdWorkspace, DiffModel};
use gekko_rs_core::compile::CompiledModel;
use gekko_rs_core::dae::{dae_residual, DaeResidual};
use gekko_rs_core::diag::ModelError;
use gekko_rs_core::model::Model;
use gekko_rs_core::transcribe::{collocation_matrix, mv_type_points};
use gekko_rs_linalg::{DenseLu, DenseMatrix, LinalgError};

/// Integration method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Radau IIA, 3 stages, adaptive.
    Radau,
    /// Dormand–Prince 5(4), adaptive.
    Rk45,
    /// GEKKO's collocation with this many nodes per grid interval (2–6), fixed step.
    Collocation(usize),
}

/// Integrator settings.
#[derive(Clone, Copy, Debug)]
pub struct IntegratorOptions {
    /// Method.
    pub method: Method,
    /// Relative tolerance of the local error (adaptive methods).
    pub rtol: f64,
    /// Absolute tolerance of the local error (adaptive methods).
    pub atol: f64,
    /// Most steps over the whole horizon, rejected ones included.
    pub max_steps: usize,
    /// Wall-clock deadline (MAX_TIME, review S-12): an integration still running then fails
    /// with a message that starts with [`TIME_LIMIT_MESSAGE`]. `None`: no limit.
    pub deadline: Option<std::time::Instant>,
}

/// Start of the error message of an integration stopped by [`IntegratorOptions::deadline`].
pub const TIME_LIMIT_MESSAGE: &str = "time limit (MAX_TIME) reached";

impl Default for IntegratorOptions {
    fn default() -> Self {
        Self {
            method: Method::Radau,
            rtol: 1e-8,
            atol: 1e-10,
            max_steps: 100_000,
            deadline: None,
        }
    }
}

/// Why an integration stopped.
#[derive(Clone, Debug, PartialEq)]
pub struct IntegrationError {
    /// Time reached.
    pub t: f64,
    /// What went wrong.
    pub message: String,
}

/// A solution on the time grid.
#[derive(Clone, Debug)]
pub struct Simulation {
    /// Values of every original variable at every grid point (`values[k][i]`).
    pub values: Vec<Vec<f64>>,
    /// Derivatives of the differential variables at every grid point (`NaN` at `t_0` for the
    /// collocation method, which imposes no equation there).
    pub rates: Vec<Vec<f64>>,
    /// Accepted steps.
    pub steps: usize,
    /// Rejected steps (error too large or Newton failure).
    pub rejected: usize,
}

/// The DAE of a dynamic model, compiled with its Jacobian.
pub struct Dae {
    /// Layout of the residual model.
    pub residual: DaeResidual,
    d: DiffModel,
    rows: Vec<u32>,
    cols: Vec<u32>,
}

impl std::fmt::Debug for Dae {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dae")
            .field("residual", &self.residual)
            .finish()
    }
}

/// Values a point evaluation of `F` needs: residuals of the DAE rows and the dense Jacobian.
struct Point {
    f: Vec<f64>,
    /// Row-major `n_equations × n_cols`.
    jac: Vec<f64>,
}

impl Dae {
    /// Compile the DAE of `src` (see [`dae_residual`] for what is rejected).
    pub fn new(src: &Model) -> Result<Self, ModelError> {
        let residual = dae_residual(src)?;
        let d = DiffModel::new(CompiledModel::new(residual.model.clone())?);
        let (rows, cols) = d.jacobian_pattern().coordinates();
        Ok(Self {
            residual,
            d,
            rows,
            cols,
        })
    }

    /// Whether each input (block `P`: the parameters, then the free variables) enters a DAE
    /// equality structurally. An input that does not (an elastic slot, a decision that only an
    /// inequality or the objective reads) cannot change the integrated values.
    pub fn inputs_used(&self) -> Vec<bool> {
        let r = &self.residual;
        let p0 = r.param_col(0);
        let mut used = vec![false; r.n_params];
        for (&row, &col) in self.rows.iter().zip(&self.cols) {
            let (row, col) = (row as usize, col as usize);
            if row < r.n_equations && col >= p0 {
                used[col - p0] = true;
            }
        }
        used
    }

    /// A workspace for evaluations.
    pub fn workspace(&self) -> AdWorkspace {
        self.d.workspace()
    }

    fn nd(&self) -> usize {
        self.residual.differential.len()
    }
    fn na(&self) -> usize {
        self.residual.algebraic.len()
    }
    fn neq(&self) -> usize {
        self.residual.n_equations
    }
    fn ncols(&self) -> usize {
        self.residual.n_cols()
    }

    /// Every residual row (DAE rows, then inequalities) at the column point `w`.
    pub fn rows_at(&self, w: &[f64], ws: &mut AdWorkspace) -> Result<Vec<f64>, ModelError> {
        let mut c = vec![0.0; self.residual.model.constraints.len()];
        self.d.constraint_values(w, &[], ws, &mut c)?;
        Ok(c)
    }

    fn point(&self, w: &[f64], ws: &mut AdWorkspace, jac: bool) -> Result<Point, ModelError> {
        let ncon = self.residual.model.constraints.len();
        let mut c = vec![0.0; ncon];
        let neq = self.neq();
        let nc = self.ncols();
        if !jac {
            self.d.constraint_values(w, &[], ws, &mut c)?;
            c.truncate(neq);
            return Ok(Point {
                f: c,
                jac: Vec::new(),
            });
        }
        let mut vals = vec![0.0; self.rows.len()];
        self.d.jacobian_values(w, &[], ws, &mut c, &mut vals)?;
        let mut j = vec![0.0; neq * nc];
        for ((&r, &col), v) in self.rows.iter().zip(&self.cols).zip(&vals) {
            if (r as usize) < neq {
                j[r as usize * nc + col as usize] = *v;
            }
        }
        c.truncate(neq);
        Ok(Point { f: c, jac: j })
    }

    /// Column point from the original variables `s`, derivatives `xd` and parameters `p`.
    fn columns(&self, s: &[f64], xd: &[f64], p: &[f64]) -> Vec<f64> {
        let mut w = Vec::with_capacity(self.ncols());
        w.extend_from_slice(s);
        w.extend_from_slice(xd);
        w.extend_from_slice(p);
        w
    }
}

/// Radau IIA, 3 stages (Hairer & Wanner II, Table IV.5.6).
fn radau_tableau() -> (Vec<Vec<f64>>, Vec<f64>) {
    let s6 = 6f64.sqrt();
    let a = vec![
        vec![
            (88.0 - 7.0 * s6) / 360.0,
            (296.0 - 169.0 * s6) / 1800.0,
            (-2.0 + 3.0 * s6) / 225.0,
        ],
        vec![
            (296.0 + 169.0 * s6) / 1800.0,
            (88.0 + 7.0 * s6) / 360.0,
            (-2.0 - 3.0 * s6) / 225.0,
        ],
        vec![(16.0 - s6) / 36.0, (16.0 + s6) / 36.0, 1.0 / 9.0],
    ];
    let c = vec![(4.0 - s6) / 10.0, (4.0 + s6) / 10.0, 1.0];
    (a, c)
}

/// Dormand–Prince 5(4): `(a, c, b5, b4)`.
#[allow(clippy::type_complexity)]
fn dopri_tableau() -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let a = vec![
        vec![],
        vec![1.0 / 5.0],
        vec![3.0 / 40.0, 9.0 / 40.0],
        vec![44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        vec![
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
        ],
        vec![
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
        ],
        vec![
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
        ],
    ];
    let c = vec![0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];
    let b5 = vec![
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
        0.0,
    ];
    let b4 = vec![
        5179.0 / 57600.0,
        0.0,
        7571.0 / 16695.0,
        393.0 / 640.0,
        -92097.0 / 339200.0,
        187.0 / 2100.0,
        1.0 / 40.0,
    ];
    (a, c, b5, b4)
}

/// One implicit Runge–Kutta step result.
struct IrkStep {
    /// Stage unknowns `[K_1, Z_1, …, K_s, Z_s]`, each block `[ẋ (nd), z (na)]`.
    w: Vec<f64>,
}

/// Newton settings for the stage equations: converged when every scaled update is below `tol`.
#[derive(Clone, Copy)]
struct Newton {
    rtol: f64,
    atol: f64,
    tol: f64,
    max_iter: usize,
}

/// Where the integrator is.
struct Stepper<'a> {
    dae: &'a Dae,
    ws: AdWorkspace,
}

impl<'a> Stepper<'a> {
    /// Original-variable vector with the differential states `x` and algebraic values `z`.
    fn state(&self, x: &[f64], z: &[f64]) -> Vec<f64> {
        let r = &self.dae.residual;
        let mut s = vec![0.0; r.n_vars];
        for (j, &i) in r.differential.iter().enumerate() {
            s[i] = x[j];
        }
        for (j, &i) in r.algebraic.iter().enumerate() {
            s[i] = z[j];
        }
        s
    }

    /// The Newton matrix of the stage equations of an implicit RK method with matrix `a` from
    /// `x0` over `h` at stage values `w`, the stage residuals, the stage states and every stage's
    /// dense Jacobian (row-major `n_equations × n_cols`).
    #[allow(clippy::type_complexity)]
    fn assemble(
        &mut self,
        a: &[Vec<f64>],
        x0: &[f64],
        h: f64,
        params: &[Vec<f64>],
        w: &[f64],
    ) -> Result<(DenseMatrix, Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
        let dae = self.dae;
        let (nd, na, neq, nc) = (dae.nd(), dae.na(), dae.neq(), dae.ncols());
        let s = a.len();
        let m = nd + na;
        let n = s * m;
        let r = &dae.residual;
        let mut mat = DenseMatrix::zeros(n);
        let mut f = vec![0.0; n];
        let mut xs: Vec<Vec<f64>> = Vec::with_capacity(s);
        let mut jacs: Vec<Vec<f64>> = Vec::with_capacity(s);
        for i in 0..s {
            let mut x = x0.to_vec();
            for (j, aij) in a[i].iter().enumerate() {
                for l in 0..nd {
                    x[l] += h * aij * w[j * m + l];
                }
            }
            let z = &w[i * m + nd..(i + 1) * m];
            let st = self.state(&x, z);
            let col = dae.columns(&st, &w[i * m..i * m + nd], &params[i]);
            let p = dae
                .point(&col, &mut self.ws, true)
                .map_err(|e| e.to_string())?;
            for q in 0..neq {
                f[i * m + q] = p.f[q];
                let row = &p.jac[q * nc..(q + 1) * nc];
                for j in 0..s {
                    for (l, &vi) in r.differential.iter().enumerate() {
                        let mut v = h * a[i][j] * row[r.var_col(vi)];
                        if i == j {
                            v += row[r.deriv_col(l)];
                        }
                        mat.add(i * m + q, j * m + l, v);
                    }
                }
                for (l, &vi) in r.algebraic.iter().enumerate() {
                    mat.add(i * m + q, i * m + nd + l, row[r.var_col(vi)]);
                }
            }
            xs.push(x);
            jacs.push(p.jac);
        }
        Ok((mat, f, xs, jacs))
    }

    /// Solve the stage equations of an implicit RK method with matrix `a` from `x0` over `h`;
    /// `params[i]` are the inputs at stage `i`, `guess` the starting stage values.
    fn irk(
        &mut self,
        a: &[Vec<f64>],
        x0: &[f64],
        h: f64,
        params: &[Vec<f64>],
        guess: &[f64],
        nw: Newton,
    ) -> Result<IrkStep, String> {
        let (nd, na) = (self.dae.nd(), self.dae.na());
        let s = a.len();
        let m = nd + na;
        let mut w = guess.to_vec();
        let mut last = f64::INFINITY;
        for it in 0..nw.max_iter {
            let (mat, f, xs, _) = self.assemble(a, x0, h, params, &w)?;
            let mut rhs: Vec<f64> = f.iter().map(|v| -v).collect();
            let lu = DenseLu::factor(&mat).map_err(|e| stage_lu_error(&e))?;
            lu.solve(&mut rhs).map_err(|e| format!("{e:?}"))?;
            // Scaled size of the update: derivative updates by their effect on x over the step.
            let mut size = 0.0f64;
            for i in 0..s {
                for l in 0..nd {
                    let sc = nw.atol + nw.rtol * xs[i][l].abs().max(x0[l].abs());
                    size = size.max((h * rhs[i * m + l]).abs() / sc);
                }
                for l in 0..na {
                    let k = i * m + nd + l;
                    let sc = nw.atol + nw.rtol * w[k].abs();
                    size = size.max(rhs[k].abs() / sc);
                }
            }
            // An update at the rounding level of the values cannot be made smaller.
            let roundoff = rhs
                .iter()
                .zip(&w)
                .all(|(d, v)| d.abs() <= 64.0 * f64::EPSILON * (1.0 + v.abs()));
            for (wk, dk) in w.iter_mut().zip(&rhs) {
                *wk += dk;
            }
            if !size.is_finite() || w.iter().any(|v| !v.is_finite()) {
                return Err("Newton iteration diverged".into());
            }
            if size <= nw.tol || roundoff {
                return Ok(IrkStep { w });
            }
            // The first corrections may grow (a poor guess of the algebraic variables); after
            // that a growing correction means divergence.
            if it >= 2 && size > 2.0 * last {
                return Err("Newton iteration diverged".into());
            }
            last = size;
        }
        Err("Newton iteration did not converge".into())
    }

    /// Sensitivities of converged stage values `w`: `dW = −M⁻¹ (J_x dX₀ + J_p dP)`, where `dx0`
    /// (`nd × nθ`) is the tangent of the start state and `dp[i]` (`np × nθ`) that of the stage
    /// inputs, all row-major. Returns `dW` (`s·m × nθ`).
    #[allow(clippy::too_many_arguments)]
    fn irk_sens(
        &mut self,
        a: &[Vec<f64>],
        x0: &[f64],
        h: f64,
        params: &[Vec<f64>],
        w: &[f64],
        dx0: &[f64],
        dp: &[Vec<f64>],
        nt: usize,
    ) -> Result<Vec<f64>, String> {
        let dae = self.dae;
        let r = &dae.residual;
        let (nd, na, neq, nc, np) = (dae.nd(), dae.na(), dae.neq(), dae.ncols(), r.n_params);
        let s = a.len();
        let m = nd + na;
        let n = s * m;
        let (mat, _, _, jacs) = self.assemble(a, x0, h, params, w)?;
        let lu = DenseLu::factor(&mat).map_err(|e| stage_lu_error(&e))?;
        let mut out = vec![0.0; n * nt];
        let mut col = vec![0.0; n];
        for t in 0..nt {
            for i in 0..s {
                for q in 0..neq {
                    let row = &jacs[i][q * nc..(q + 1) * nc];
                    let mut v = 0.0;
                    for (l, &vi) in r.differential.iter().enumerate() {
                        v += row[r.var_col(vi)] * dx0[l * nt + t];
                    }
                    for pp in 0..np {
                        v += row[r.param_col(pp)] * dp[i][pp * nt + t];
                    }
                    col[i * m + q] = -v;
                }
            }
            lu.solve(&mut col).map_err(|e| format!("{e:?}"))?;
            for k in 0..n {
                out[k * nt + t] = col[k];
            }
        }
        Ok(out)
    }

    /// Solve `F(ẋ, x, z, p) = 0` for `(ẋ, z)` at fixed differential states `x`.
    fn consistent(
        &mut self,
        x: &[f64],
        p: &[f64],
        guess: &[f64],
        nw: Newton,
    ) -> Result<Vec<f64>, String> {
        // One stage with a = 0: the stage state is x itself (h = 1 only scales the
        // convergence test of the derivative updates).
        let a = vec![vec![0.0]];
        self.irk(&a, x, 1.0, &[p.to_vec()], guess, nw).map(|s| s.w)
    }
}

/// The message for a failed factorization of the stage Newton matrix: a size above the dense
/// limit is named as such, not reported as a singular matrix (review S-05).
pub(crate) fn stage_lu_error(e: &LinalgError) -> String {
    match e {
        LinalgError::ProblemTooLarge { n, limit } => format!(
            "the stage equations have {n} unknowns, more than the dense solver's limit of {limit} (too many model variables for this integrator)"
        ),
        _ => "singular stage Jacobian".to_string(),
    }
}

fn err_norm(err: &[f64], y0: &[f64], y1: &[f64], rtol: f64, atol: f64) -> f64 {
    if err.is_empty() {
        return 0.0;
    }
    let s: f64 = err
        .iter()
        .zip(y0.iter().zip(y1))
        .map(|(e, (a, b))| {
            let sc = atol + rtol * a.abs().max(b.abs());
            (e / sc).powi(2)
        })
        .sum();
    (s / err.len() as f64).sqrt()
}

/// One grid interval `[t_{k−1}, t_k]` integrated by [`integrate_interval`].
#[derive(Clone, Debug)]
pub struct Interval {
    /// Differential states at `t_k`.
    pub x: Vec<f64>,
    /// `[ẋ, z]` at `t_k` with the inputs at `t_k`.
    pub w: Vec<f64>,
    /// Accepted steps.
    pub steps: usize,
    /// Rejected steps.
    pub rejected: usize,
    /// Step size to try first on the next interval.
    pub next_h: f64,
    /// Sensitivities, when asked for: with `θ = [x(t_{k−1}) (nd), inputs at t_{k−1} (np),
    /// inputs at t_k (np)]` (`nt = nd + 2 np` columns), `dx = ∂x(t_k)/∂θ` (`nd × nt`) and
    /// `dw = ∂w/∂θ` (`(nd + na) × nt`), row-major. They are the exact derivatives of the
    /// computed map with its step sequence held (internal numerical differentiation).
    pub sens: Option<(Vec<f64>, Vec<f64>)>,
}

/// Tangent of the stage inputs at fraction `f` of the interval: hold at the start value, linear
/// decisions interpolated; `end` takes the value at `t_k` (the collocation end node).
fn input_tangent(np: usize, nd: usize, linear: &[bool], f: f64, end: bool) -> Vec<f64> {
    let nt = nd + 2 * np;
    let mut d = vec![0.0; np * nt];
    for p in 0..np {
        if end {
            d[p * nt + nd + np + p] = 1.0;
        } else if linear.get(p).copied().unwrap_or(false) {
            d[p * nt + nd + p] = 1.0 - f;
            d[p * nt + nd + np + p] = f;
        } else {
            d[p * nt + nd + p] = 1.0;
        }
    }
    d
}

/// Inputs at fraction `f` of the interval (see [`input_tangent`]).
fn input_at(p0: &[f64], p1: &[f64], linear: &[bool], f: f64, end: bool) -> Vec<f64> {
    (0..p0.len())
        .map(|p| {
            if end {
                p1[p]
            } else if linear.get(p).copied().unwrap_or(false) {
                p0[p] + f * (p1[p] - p0[p])
            } else {
                p0[p]
            }
        })
        .collect()
}

/// `T + h Σ_j b_j dK_j` for stage tangents `dw` (`s·m × nt`).
fn advance_tangent(t: &mut [f64], dw: &[f64], b: &[f64], h: f64, nd: usize, m: usize, nt: usize) {
    for (j, bj) in b.iter().enumerate() {
        for l in 0..nd {
            for c in 0..nt {
                t[l * nt + c] += h * bj * dw[(j * m + l) * nt + c];
            }
        }
    }
}

/// Values and tangents of the start state of a step: `x0 + h Σ_j a_j K_j`.
fn stage_state(x0: &[f64], w: &[f64], a: &[f64], h: f64, nd: usize, m: usize) -> Vec<f64> {
    let mut x = x0.to_vec();
    for (j, aj) in a.iter().enumerate() {
        for l in 0..nd {
            x[l] += h * aj * w[j * m + l];
        }
    }
    x
}

/// Integrate one grid interval `[time[k−1], time[k]]` from the differential states `x` (with
/// `w` = `[ẋ, z]` at the start as the first guess) and inputs `p0` at its start and `p1` at its
/// end. `h` is the first step to try (adaptive methods).
#[allow(clippy::too_many_arguments)]
pub fn integrate_interval(
    dae: &Dae,
    t0: f64,
    t1: f64,
    x: &[f64],
    w: &[f64],
    h: f64,
    p0: &[f64],
    p1: &[f64],
    linear: &[bool],
    opts: &IntegratorOptions,
    sens: bool,
) -> Result<Interval, IntegrationError> {
    let all: Vec<usize> = (0..dae.nd() + 2 * dae.residual.n_params).collect();
    let mut st = Stepper {
        dae,
        ws: dae.workspace(),
    };
    st.interval(
        t0,
        t1,
        x,
        w,
        h,
        p0,
        p1,
        linear,
        opts,
        sens.then_some(&all[..]),
    )
}

/// [`integrate_interval`] with sensitivities (when `active` is given) only along the directions
/// `active` of `θ` (indices into `[x(t_{k−1}), inputs at t_{k−1}, inputs at t_k]`). The result has all
/// `nd + 2 np` columns, zero outside `active`: a direction the caller does not need (a fixed
/// start state, a fixed input) costs nothing (shooting-pins.md §3.5).
#[allow(clippy::too_many_arguments)]
pub fn integrate_interval_along(
    dae: &Dae,
    t0: f64,
    t1: f64,
    x: &[f64],
    w: &[f64],
    h: f64,
    p0: &[f64],
    p1: &[f64],
    linear: &[bool],
    opts: &IntegratorOptions,
    active: Option<&[usize]>,
) -> Result<Interval, IntegrationError> {
    let mut st = Stepper {
        dae,
        ws: dae.workspace(),
    };
    st.interval(t0, t1, x, w, h, p0, p1, linear, opts, active)
}

/// Columns `sel` of the row-major `rows × full` matrix `m`.
fn pick(m: &[f64], rows: usize, full: usize, sel: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * sel.len());
    for r in 0..rows {
        out.extend(sel.iter().map(|&c| m[r * full + c]));
    }
    out
}

/// The row-major `rows × sel.len()` matrix `m` spread to `full` columns, zero elsewhere.
fn spread(m: &[f64], rows: usize, full: usize, sel: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; rows * full];
    for r in 0..rows {
        for (a, &c) in sel.iter().enumerate() {
            out[r * full + c] = m[r * sel.len() + a];
        }
    }
    out
}

impl Stepper<'_> {
    #[allow(clippy::too_many_arguments)]
    fn interval(
        &mut self,
        t0: f64,
        t1: f64,
        x_start: &[f64],
        w_start: &[f64],
        h_start: f64,
        p0: &[f64],
        p1: &[f64],
        linear: &[bool],
        opts: &IntegratorOptions,
        active: Option<&[usize]>,
    ) -> Result<Interval, IntegrationError> {
        let dae = self.dae;
        let (nd, na, np) = (dae.nd(), dae.na(), dae.residual.n_params);
        let m = nd + na;
        let sens = active.is_some();
        // Tangents carry only the active directions of θ (all of them without a selection).
        let full = nd + 2 * np;
        let sel: &[usize] = active.unwrap_or(&[]);
        let nt = sel.len();
        let input_tangent = |np: usize, nd: usize, linear: &[bool], f: f64, end: bool| {
            pick(&input_tangent(np, nd, linear, f, end), np, full, sel)
        };
        let fail = |t: f64, message: String| IntegrationError { t, message };
        if opts
            .deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err(fail(t0, TIME_LIMIT_MESSAGE.to_string()));
        }
        let len = t1 - t0;
        // Tangent of x with respect to θ, starting at [I 0 0].
        let mut tan = vec![0.0; if sens { nd * nt } else { 0 }];
        for (c, &t) in sel.iter().enumerate() {
            if t < nd {
                tan[t * nt + c] = 1.0;
            }
        }
        let tight = Newton {
            rtol: opts.rtol.min(1e-10),
            atol: opts.atol.min(1e-12),
            tol: 1e-2,
            max_iter: 20,
        };
        let mut steps = 0usize;
        let mut rejected = 0usize;

        if let Method::Collocation(nodes) = opts.method {
            // GEKKO's scheme (transcribe.rs): x(τ_j) = x_0 + h Σ NC[j][l] ẋ(τ_l), j, l ≥ 1;
            // interior nodes use the inputs at t_{k−1} (MV_TYPE = 1: interpolated), the end node
            // those at t_k (A-15).
            let nc = collocation_matrix(nodes).ok_or_else(|| {
                fail(
                    t0,
                    format!("NODES={nodes} is outside the supported range 2..=6"),
                )
            })?;
            // MV_TYPE = 1 inputs are interpolated at the rounded points, as in transcribe.rs (A-49).
            let taus = mv_type_points(nodes).expect("checked above");
            let s = nodes - 1;
            let params: Vec<Vec<f64>> = (0..s)
                .map(|j| input_at(p0, p1, linear, taus[j + 1], j + 1 == s))
                .collect();
            let guess: Vec<f64> = (0..s).flat_map(|_| w_start.to_vec()).collect();
            let nw = Newton {
                rtol: 1e-12,
                atol: 1e-14,
                tol: 1.0,
                max_iter: 50,
            };
            let step = self
                .irk(&nc, x_start, len, &params, &guess, nw)
                .map_err(|e| fail(t0, e))?;
            steps += 1;
            let x1 = stage_state(x_start, &step.w, &nc[s - 1], len, nd, m);
            let w1 = step.w[(s - 1) * m..s * m].to_vec();
            let sens_out = if sens {
                let dp: Vec<Vec<f64>> = (0..s)
                    .map(|j| input_tangent(np, nd, linear, taus[j + 1], j + 1 == s))
                    .collect();
                let dw = self
                    .irk_sens(&nc, x_start, len, &params, &step.w, &tan, &dp, nt)
                    .map_err(|e| fail(t0, e))?;
                advance_tangent(&mut tan, &dw, &nc[s - 1], len, nd, m, nt);
                Some((
                    spread(&tan, nd, full, sel),
                    spread(&dw[(s - 1) * m * nt..s * m * nt], m, full, sel),
                ))
            } else {
                None
            };
            return Ok(Interval {
                x: x1,
                w: w1,
                steps,
                rejected,
                next_h: len,
                sens: sens_out,
            });
        }

        let (ra, rc) = radau_tableau();
        let (da, dc, b5, b4) = dopri_tableau();
        let nw = Newton {
            rtol: opts.rtol,
            atol: opts.atol,
            tol: (10.0 * f64::EPSILON / opts.rtol).max(opts.rtol.sqrt().min(0.03)),
            max_iter: 10,
        };
        let mut x = x_start.to_vec();
        let mut cur = w_start.to_vec();
        let mut h = h_start.min(len);
        let mut t = t0;
        let frac = |tt: f64| ((tt - t0) / len).clamp(0.0, 1.0);
        while t < t1 {
            if opts
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
            {
                return Err(fail(t, TIME_LIMIT_MESSAGE.to_string()));
            }
            if steps + rejected >= opts.max_steps {
                return Err(fail(t, format!("more than {} steps", opts.max_steps)));
            }
            // A remainder of at most 1.1 h is taken in one step instead of leaving a sliver
            // (review S-07).
            let last = t + 1.1 * h >= t1 - 1e-12 * len.max(t1.abs());
            let hh = if last { t1 - t } else { h };
            if hh <= 1e-14 * t1.abs().max(1.0) {
                return Err(fail(t, "step size underflow".into()));
            }
            // An accepted attempt: new state, new [ẋ, z], error norm, and the converged stage
            // values of the steps it is made of (with their start times, start states and
            // lengths) for the sensitivities.
            type Parts = Vec<(f64, Vec<f64>, f64, Vec<f64>)>;
            let attempt: Result<(Vec<f64>, Vec<f64>, f64, Parts), String> = match opts.method {
                Method::Radau => (|| {
                    let mut one = |x: &[f64], tt: f64, hs: f64, g: &[f64]| {
                        let params: Vec<Vec<f64>> = rc
                            .iter()
                            .map(|c| input_at(p0, p1, linear, frac(tt + c * hs), false))
                            .collect();
                        let guess: Vec<f64> = (0..3).flat_map(|_| g.to_vec()).collect();
                        let s = self.irk(&ra, x, hs, &params, &guess, nw)?;
                        let x1 = stage_state(x, &s.w, &ra[2], hs, nd, m);
                        Ok::<_, String>((x1, s.w))
                    };
                    let (xf, _) = one(&x, t, hh, &cur)?;
                    let (xa, wa) = one(&x, t, hh / 2.0, &cur)?;
                    let (xb, wb) = one(&xa, t + hh / 2.0, hh / 2.0, &wa[2 * m..])?;
                    // Step doubling: the error of the two half steps is (x_b − x_f)/(2⁵ − 1).
                    // The algebraic variables follow the states (stiffly accurate method).
                    let e: Vec<f64> = xb.iter().zip(&xf).map(|(a, b)| (a - b) / 31.0).collect();
                    let en = err_norm(&e, &x, &xb, opts.rtol, opts.atol);
                    let w_end = wb[2 * m..].to_vec();
                    Ok((
                        xb,
                        w_end,
                        en,
                        vec![
                            (t, x.clone(), hh / 2.0, wa),
                            (t + hh / 2.0, xa, hh / 2.0, wb),
                        ],
                    ))
                })(),
                Method::Rk45 => (|| {
                    let mut ws_all: Vec<f64> = Vec::with_capacity(7 * m);
                    let mut g = cur.clone();
                    for i in 0..7 {
                        let xi = stage_state(&x, &ws_all, &da[i], hh, nd, m);
                        let p = input_at(p0, p1, linear, frac(t + dc[i] * hh), false);
                        let wi = if i == 0 {
                            cur.clone()
                        } else {
                            self.consistent(&xi, &p, &g, nw)?
                        };
                        ws_all.extend_from_slice(&wi);
                        g = wi;
                    }
                    let x1 = stage_state(&x, &ws_all, &b5, hh, nd, m);
                    let x4 = stage_state(&x, &ws_all, &b4, hh, nd, m);
                    let e: Vec<f64> = x1.iter().zip(&x4).map(|(a, b)| a - b).collect();
                    let en = err_norm(&e, &x, &x1, opts.rtol, opts.atol);
                    let w_end = ws_all[6 * m..].to_vec();
                    Ok((x1, w_end, en, vec![(t, x.clone(), hh, ws_all)]))
                })(),
                Method::Collocation(_) => unreachable!("handled above"),
            };
            // Step-size exponent 1/(q + 1), q the order of the error estimate: 5 for Radau's
            // step doubling (local error h⁶), 4 for the Dormand–Prince embedded pair
            // (Hairer, Nørsett & Wanner I, §II.4; review S-07).
            let order = if opts.method == Method::Radau {
                5.0
            } else {
                4.0
            };
            match attempt {
                Ok((x1, w1, en, parts)) if en <= 1.0 => {
                    if sens {
                        for (ts, xs, hs, wst) in &parts {
                            match opts.method {
                                Method::Radau => {
                                    let params: Vec<Vec<f64>> = rc
                                        .iter()
                                        .map(|c| input_at(p0, p1, linear, frac(ts + c * hs), false))
                                        .collect();
                                    let dp: Vec<Vec<f64>> = rc
                                        .iter()
                                        .map(|c| {
                                            input_tangent(np, nd, linear, frac(ts + c * hs), false)
                                        })
                                        .collect();
                                    let dw = self
                                        .irk_sens(&ra, xs, *hs, &params, wst, &tan, &dp, nt)
                                        .map_err(|e| fail(*ts, e))?;
                                    advance_tangent(&mut tan, &dw, &ra[2], *hs, nd, m, nt);
                                }
                                _ => {
                                    // Explicit stages: dW_i = −M_i⁻¹ (J_x dx_i + J_p dP_i),
                                    // dx_i = T + h Σ_j a_ij dK_j; stage 0 is the start point.
                                    let mut dws: Vec<f64> = Vec::with_capacity(7 * m * nt);
                                    for i in 0..7 {
                                        let mut dxi = tan.clone();
                                        advance_tangent(&mut dxi, &dws, &da[i], *hs, nd, m, nt);
                                        let xi = stage_state(xs, wst, &da[i], *hs, nd, m);
                                        let f = frac(ts + dc[i] * hs);
                                        let p = input_at(p0, p1, linear, f, false);
                                        let dp = input_tangent(np, nd, linear, f, false);
                                        let dw = self
                                            .irk_sens(
                                                &[vec![0.0]],
                                                &xi,
                                                1.0,
                                                &[p],
                                                &wst[i * m..(i + 1) * m],
                                                &dxi,
                                                &[dp],
                                                nt,
                                            )
                                            .map_err(|e| fail(*ts, e))?;
                                        dws.extend_from_slice(&dw);
                                    }
                                    advance_tangent(&mut tan, &dws, &b5, *hs, nd, m, nt);
                                }
                            }
                        }
                    }
                    steps += parts.len();
                    t = if last { t1 } else { t + hh };
                    x = x1;
                    cur = w1;
                    let fac = if en == 0.0 {
                        5.0
                    } else {
                        (0.9 * en.powf(-1.0 / (order + 1.0))).clamp(0.2, 5.0)
                    };
                    if !last || fac < 1.0 {
                        h = hh * fac;
                    }
                }
                Ok((_, _, en, _)) => {
                    rejected += 1;
                    h = hh * (0.9 * en.powf(-1.0 / (order + 1.0))).clamp(0.1, 0.9);
                }
                Err(_) => {
                    rejected += 1;
                    h = hh * 0.25;
                }
            }
        }
        // At the grid point the inputs take their new value: recompute ẋ and z.
        let w_end = self
            .consistent(&x, p1, &cur, tight)
            .map_err(|e| fail(t1, format!("no consistent values with the new inputs: {e}")))?;
        let sens_out = if sens {
            let dp = input_tangent(np, nd, linear, 1.0, true);
            let dw = self
                .irk_sens(
                    &[vec![0.0]],
                    &x,
                    1.0,
                    &[p1.to_vec()],
                    &w_end,
                    &tan,
                    &[dp],
                    nt,
                )
                .map_err(|e| fail(t1, e))?;
            Some((spread(&tan, nd, full, sel), spread(&dw, m, full, sel)))
        } else {
            None
        };
        Ok(Interval {
            x,
            w: w_end,
            steps,
            rejected,
            next_h: h,
            sens: sens_out,
        })
    }
}

/// `[ẋ, z]` at the start of a horizon: consistent with `F` at the differential states of `s0`
/// and the inputs `p0` for the adaptive methods, `[0, z of s0]` for GEKKO's collocation (which
/// keeps the given values at `t_0`). The result is where the first interval starts its stages.
pub fn start_rates(
    dae: &Dae,
    t0: f64,
    s0: &[f64],
    p0: &[f64],
    opts: &IntegratorOptions,
) -> Result<Vec<f64>, IntegrationError> {
    let r = &dae.residual;
    let (nd, na) = (dae.nd(), dae.na());
    let mut w = vec![0.0; nd + na];
    for (j, &i) in r.algebraic.iter().enumerate() {
        w[nd + j] = s0[i];
    }
    if matches!(opts.method, Method::Collocation(_)) {
        return Ok(w);
    }
    let mut st = Stepper {
        dae,
        ws: dae.workspace(),
    };
    let x0: Vec<f64> = r.differential.iter().map(|&i| s0[i]).collect();
    let tight = Newton {
        rtol: opts.rtol.min(1e-10),
        atol: opts.atol.min(1e-12),
        tol: 1e-2,
        max_iter: 20,
    };
    st.consistent(&x0, p0, &w, tight)
        .map_err(|e| IntegrationError {
            t: t0,
            message: format!("no consistent initial values: {e}"),
        })
}

/// Integrate from the variable values `s0` at `time[0]` over the grid `time`. `inputs[p][k]` is
/// parameter `p` at grid point `k`; `linear[p]` marks a decision that moves linearly inside each
/// interval (MV_TYPE = 1).
pub fn simulate(
    dae: &Dae,
    time: &[f64],
    s0: &[f64],
    inputs: &[Vec<f64>],
    linear: &[bool],
    opts: &IntegratorOptions,
) -> Result<Simulation, IntegrationError> {
    let r = &dae.residual;
    let (nd, na) = (dae.nd(), dae.na());
    let np = r.n_params;
    let fail = |t: f64, message: String| IntegrationError { t, message };
    if time.len() < 2
        || time
            .windows(2)
            .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
    {
        return Err(fail(
            time.first().copied().unwrap_or(0.0),
            "the time grid must have at least 2 strictly increasing points".into(),
        ));
    }
    if s0.len() != r.n_vars || inputs.len() != np || inputs.iter().any(|v| v.len() != time.len()) {
        return Err(fail(time[0], "dimension mismatch".into()));
    }
    let p_at = |k: usize| -> Vec<f64> { (0..np).map(|p| inputs[p][k]).collect() };
    let mut st = Stepper {
        dae,
        ws: dae.workspace(),
    };
    let x0: Vec<f64> = r.differential.iter().map(|&i| s0[i]).collect();
    let mut w = vec![0.0; nd + na];
    for (j, &i) in r.algebraic.iter().enumerate() {
        w[nd + j] = s0[i];
    }
    let mut values = vec![s0.to_vec()];
    let mut rates = vec![vec![f64::NAN; nd]];
    if !matches!(opts.method, Method::Collocation(_)) {
        // Adaptive methods start from consistent algebraic values (the inputs at t_0).
        let tight = Newton {
            rtol: opts.rtol.min(1e-10),
            atol: opts.atol.min(1e-12),
            tol: 1e-2,
            max_iter: 20,
        };
        w = st
            .consistent(&x0, &p_at(0), &w, tight)
            .map_err(|e| fail(time[0], format!("no consistent initial values: {e}")))?;
        values[0] = st.state(&x0, &w[nd..]);
        rates[0] = w[..nd].to_vec();
    }
    let mut x = x0;
    let mut h = time[1] - time[0];
    let (mut steps, mut rejected) = (0, 0);
    for k in 1..time.len() {
        let iv = st.interval(
            time[k - 1],
            time[k],
            &x,
            &w,
            h,
            &p_at(k - 1),
            &p_at(k),
            linear,
            opts,
            None,
        )?;
        steps += iv.steps;
        rejected += iv.rejected;
        h = iv.next_h;
        values.push(st.state(&iv.x, &iv.w[nd..]));
        rates.push(iv.w[..nd].to_vec());
        x = iv.x;
        w = iv.w;
    }
    Ok(Simulation {
        values,
        rates,
        steps,
        rejected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gekko_rs_core::builder::origin;
    use gekko_rs_core::ModelBuilder;

    /// x' = -k x, k a parameter.
    fn decay() -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let k = b.parameter("k", 1.0, None, None);
        let dx = b.deriv(x);
        let (xe, ke) = (b.var(x), b.param(k));
        let kx = b.mul(ke, xe);
        let rhs = b.neg(kx);
        b.equal(dx, rhs, origin("ode", None));
        b.finish()
    }

    fn run(m: &Model, time: &[f64], s0: &[f64], inputs: &[Vec<f64>], method: Method) -> Simulation {
        let dae = Dae::new(m).unwrap();
        let opts = IntegratorOptions {
            method,
            ..IntegratorOptions::default()
        };
        simulate(&dae, time, s0, inputs, &[], &opts).unwrap()
    }

    /// The tolerances bound the local error of each step; the global errors checked here are
    /// within ten times rtol relative.
    #[test]
    fn decay_is_exact_to_tolerance() {
        let time = [0.0, 0.5, 1.0, 2.0];
        for method in [Method::Radau, Method::Rk45] {
            let s = run(&decay(), &time, &[1.0], &[vec![1.0; 4]], method);
            for (k, t) in time.iter().enumerate() {
                let e = (-t).exp();
                assert!((s.values[k][0] - e).abs() < 1e-7 * e, "{method:?} {k}");
            }
        }
    }

    #[test]
    fn collocation_with_two_nodes_is_implicit_euler() {
        let time = [0.0, 0.5, 1.0, 2.0];
        // k held: the end node of interval k uses k(t_k) (A-15).
        let kv = vec![1.0, 2.0, 0.5, 3.0];
        let s = run(
            &decay(),
            &time,
            &[1.0],
            std::slice::from_ref(&kv),
            Method::Collocation(2),
        );
        let mut x = 1.0;
        for k in 1..4 {
            x /= 1.0 + (time[k] - time[k - 1]) * kv[k];
            assert!((s.values[k][0] - x).abs() < 1e-12);
        }
    }

    #[test]
    fn inputs_are_held_from_the_start_of_each_interval() {
        // x' = -k x with k = k_{j-1} on (t_{j-1}, t_j): x(t) = exp(-Σ k_{j-1} h_j).
        let time = [0.0, 0.5, 1.0, 2.0];
        let kv = vec![1.0, 2.0, 0.5, 3.0];
        for method in [Method::Radau, Method::Rk45] {
            let s = run(&decay(), &time, &[1.0], std::slice::from_ref(&kv), method);
            let mut e = 0.0;
            for k in 1..4 {
                e += kv[k - 1] * (time[k] - time[k - 1]);
                assert!((s.values[k][0] - (-e).exp()).abs() < 1e-8, "{method:?}");
            }
        }
    }

    #[test]
    fn index1_dae_has_its_closed_form() {
        // x' = -2x + y, 0 = y - x^2  ⇒  x' = x^2 - 2x, x(t) = 2 / (1 + (2/x0 - 1) e^{2t}).
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let dx = b.deriv(x);
        let (xe, ye) = (b.var(x), b.var(y));
        let two = b.num(2.0);
        let tx = b.mul(two, xe);
        let ntx = b.neg(tx);
        let rhs = b.add(ntx, ye);
        b.equal(dx, rhs, origin("ode", None));
        let x2 = b.mul(xe, xe);
        b.equal(ye, x2, origin("alg", None));
        let m = b.finish();
        let time = [0.0, 0.25, 1.0, 3.0];
        for method in [Method::Radau, Method::Rk45] {
            // y given inconsistently at t_0: the integrator makes it consistent.
            let s = run(&m, &time, &[1.0, 5.0], &[], method);
            for (k, t) in time.iter().enumerate() {
                let xe = 2.0 / (1.0 + (2.0f64 - 1.0) * (2.0 * t).exp());
                assert!((s.values[k][0] - xe).abs() < 1e-8, "{method:?} x {k}");
                assert!((s.values[k][1] - xe * xe).abs() < 1e-8, "{method:?} y {k}");
            }
        }
    }

    #[test]
    fn stiff_system_radau_takes_few_steps() {
        // x1' = -1000 x1 + x2, x2' = -x2: x2 = e^{-t}, x1 = (x1_0 - 1/999) e^{-1000 t} + e^{-t}/999.
        let mut b = ModelBuilder::new();
        let x1 = b.variable("x1", 1.0, None, None);
        let x2 = b.variable("x2", 1.0, None, None);
        let (d1, d2) = (b.deriv(x1), b.deriv(x2));
        let (e1, e2) = (b.var(x1), b.var(x2));
        let c = b.num(1000.0);
        let a1 = b.mul(c, e1);
        let n1 = b.neg(a1);
        let r1 = b.add(n1, e2);
        b.equal(d1, r1, origin("x1", None));
        let r2 = b.neg(e2);
        b.equal(d2, r2, origin("x2", None));
        let m = b.finish();
        let time = [0.0, 1.0, 5.0, 10.0];
        let exact = |t: f64| (1.0 - 1.0 / 999.0) * (-1000.0 * t).exp() + (-t).exp() / 999.0;
        let r = run(&m, &time, &[1.0, 1.0], &[], Method::Radau);
        let e = run(&m, &time, &[1.0, 1.0], &[], Method::Rk45);
        for (k, t) in time.iter().enumerate() {
            assert!((r.values[k][0] - exact(*t)).abs() < 1e-9, "radau {k}");
            assert!((e.values[k][0] - exact(*t)).abs() < 1e-9, "rk45 {k}");
            assert!((r.values[k][1] - (-t).exp()).abs() < 1e-7);
        }
        // Stability limits the explicit method to h ≈ 3.3e-3 on the whole horizon.
        assert!(r.steps < 300, "radau steps {}", r.steps);
        assert!(e.steps > 2000, "rk45 steps {}", e.steps);
    }

    #[test]
    fn observed_order_of_radau_and_dopri() {
        // Fixed steps through the adaptive code: one grid interval per step is forced by a loose
        // tolerance; compare errors at h and h/2 on x' = -x over [0, 1].
        for (method, order) in [(Method::Radau, 5.0), (Method::Rk45, 5.0)] {
            let mut errs = Vec::new();
            for n in [8usize, 16] {
                let time: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
                let dae = Dae::new(&decay()).unwrap();
                let opts = IntegratorOptions {
                    method,
                    rtol: 1.0,
                    atol: 1.0,
                    max_steps: 1000,
                    deadline: None,
                };
                let s = simulate(&dae, &time, &[1.0], &[vec![1.0; n + 1]], &[], &opts).unwrap();
                // Radau: each accepted step is made of two half steps (step doubling).
                assert_eq!(s.steps, if method == Method::Radau { 2 * n } else { n });
                errs.push((s.values[n][0] - (-1f64).exp()).abs());
            }
            let observed = (errs[0] / errs[1]).log2();
            assert!(observed > order - 0.6, "{method:?}: order {observed}");
        }
    }

    /// x' = -k x + u, y = x^2 with k a parameter and u a decision moving linearly (MV_TYPE = 1).
    fn decay_with_input() -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 1.0, None, None);
        let k = b.parameter("k", 0.7, None, None);
        let u = b.parameter("u", 0.3, None, None);
        let dx = b.deriv(x);
        let (xe, ye, ke, ue) = (b.var(x), b.var(y), b.param(k), b.param(u));
        let kx = b.mul(ke, xe);
        let nkx = b.neg(kx);
        let rhs = b.add(nkx, ue);
        b.equal(dx, rhs, origin("ode", None));
        let x2 = b.mul(xe, xe);
        b.equal(ye, x2, origin("alg", None));
        b.finish()
    }

    #[test]
    fn interval_sensitivities_match_finite_differences() {
        let m = decay_with_input();
        let dae = Dae::new(&m).unwrap();
        let linear = [false, true];
        let (p0, p1) = ([0.7, 0.3], [1.1, -0.4]);
        let x0 = [1.3];
        for (method, tol) in [
            (Method::Collocation(4), 1e-7),
            (Method::Radau, 1e-5),
            (Method::Rk45, 1e-5),
        ] {
            let opts = IntegratorOptions {
                method,
                rtol: 1e-11,
                atol: 1e-13,
                ..IntegratorOptions::default()
            };
            let run = |x0: &[f64], p0: &[f64], p1: &[f64], sens: bool| {
                integrate_interval(
                    &dae,
                    0.0,
                    0.8,
                    x0,
                    &[0.0, 1.0],
                    0.8,
                    p0,
                    p1,
                    &linear,
                    &opts,
                    sens,
                )
                .unwrap()
            };
            let base = run(&x0, &p0, &p1, true);
            let (dx, dw) = base.sens.clone().unwrap();
            let nt = 5;
            // θ = [x0, k0, u0, k1, u1]
            for c in 0..nt {
                let eps = 1e-6;
                let mut th: Vec<f64> = vec![x0[0], p0[0], p0[1], p1[0], p1[1]];
                th[c] += eps;
                let up = run(&th[..1], &th[1..3], &th[3..5], false);
                th[c] -= 2.0 * eps;
                let dn = run(&th[..1], &th[1..3], &th[3..5], false);
                let fd_x = (up.x[0] - dn.x[0]) / (2.0 * eps);
                let fd_y = (up.w[1] - dn.w[1]) / (2.0 * eps);
                assert!(
                    (dx[c] - fd_x).abs() < tol * (1.0 + fd_x.abs()),
                    "{method:?} x col {c}: {} vs {fd_x}",
                    dx[c]
                );
                assert!(
                    (dw[nt + c] - fd_y).abs() < tol * (1.0 + fd_y.abs()),
                    "{method:?} y col {c}: {} vs {fd_y}",
                    dw[nt + c]
                );
            }
        }
    }

    #[test]
    fn sensitivities_of_decay_have_their_closed_form() {
        // x' = -k x: x(T) = x0 e^{-kT}, ∂x/∂x0 = e^{-kT}, ∂x/∂k = -T x(T) (k held from t_0).
        let dae = Dae::new(&decay()).unwrap();
        let (k, t, x0) = (1.7, 0.9, 2.0);
        for method in [Method::Radau, Method::Rk45] {
            let opts = IntegratorOptions {
                method,
                rtol: 1e-11,
                atol: 1e-13,
                ..IntegratorOptions::default()
            };
            let iv = integrate_interval(
                &dae,
                0.0,
                t,
                &[x0],
                &[0.0],
                t,
                &[k],
                &[5.0],
                &[],
                &opts,
                true,
            )
            .unwrap();
            let (dx, _) = iv.sens.unwrap();
            let xe = x0 * (-k * t).exp();
            assert!((dx[0] - (-k * t).exp()).abs() < 1e-9, "{method:?}");
            assert!((dx[1] + t * xe).abs() < 1e-9, "{method:?}");
            assert!(
                dx[2].abs() < 1e-14,
                "{method:?}: the end value of k does not act on x"
            );
        }
    }

    fn sim_err(
        m: &Model,
        time: &[f64],
        s0: &[f64],
        inputs: &[Vec<f64>],
        o: IntegratorOptions,
    ) -> IntegrationError {
        let dae = Dae::new(m).unwrap();
        simulate(&dae, time, s0, inputs, &[], &o).expect_err("integration must fail")
    }

    #[test]
    fn debug_output_names_the_residual_layout() {
        let dae = Dae::new(&decay()).unwrap();
        let s = format!("{dae:?}");
        assert!(s.starts_with("Dae") && s.contains("residual"), "{s}");
    }

    /// Review S-05: a stage system above the dense limit is reported as too large, not as a
    /// singular Jacobian.
    #[test]
    fn stage_systems_above_the_dense_limit_are_named() {
        let n = gekko_rs_linalg::MAX_DENSE_N + 1;
        let e = DenseLu::factor(&DenseMatrix::zeros(n)).unwrap_err();
        let msg = stage_lu_error(&e);
        assert!(
            msg.contains(&n.to_string()) && msg.contains("limit"),
            "{msg}"
        );
        assert_eq!(
            stage_lu_error(&LinalgError::Singular { step: 0 }),
            "singular stage Jacobian"
        );
    }

    #[test]
    fn collocation_nodes_outside_2_to_6_are_rejected() {
        for nodes in [1, 7] {
            let o = IntegratorOptions {
                method: Method::Collocation(nodes),
                ..IntegratorOptions::default()
            };
            let e = sim_err(&decay(), &[0.0, 1.0], &[1.0], &[vec![1.0; 2]], o);
            assert!(
                e.message.contains(&format!(
                    "NODES={nodes} is outside the supported range 2..=6"
                )),
                "{}",
                e.message
            );
            assert_eq!(e.t, 0.0);
        }
    }

    /// Review S-12: a deadline that has passed stops every method, naming the time limit.
    #[test]
    fn a_passed_deadline_stops_the_integration() {
        for method in [Method::Radau, Method::Rk45, Method::Collocation(3)] {
            let o = IntegratorOptions {
                method,
                deadline: Some(std::time::Instant::now()),
                ..IntegratorOptions::default()
            };
            let e = sim_err(&decay(), &[0.0, 1.0, 2.0], &[1.0], &[vec![1.0; 3]], o);
            assert!(e.message.starts_with(TIME_LIMIT_MESSAGE), "{}", e.message);
        }
    }

    #[test]
    fn step_budget_of_zero_fails_with_the_budget_in_the_message() {
        let o = IntegratorOptions {
            max_steps: 0,
            ..IntegratorOptions::default()
        };
        let e = sim_err(&decay(), &[0.0, 1.0], &[1.0], &[vec![1.0; 2]], o);
        assert_eq!(e.message, "more than 0 steps");
        assert_eq!(e.t, 0.0);
    }

    #[test]
    fn short_or_non_increasing_grids_and_wrong_sizes_are_rejected() {
        let o = IntegratorOptions::default();
        for time in [
            &[0.0][..],
            &[0.0, 0.0][..],
            &[1.0, 0.5][..],
            &[0.0, f64::NAN][..],
        ] {
            let inputs = vec![vec![1.0; time.len()]];
            let e = sim_err(&decay(), time, &[1.0], &inputs, o);
            assert!(
                e.message.contains("at least 2 strictly increasing points"),
                "{time:?}: {}",
                e.message
            );
        }
        // s0 of the wrong length, and an input row of the wrong length.
        let e = sim_err(&decay(), &[0.0, 1.0], &[1.0, 2.0], &[vec![1.0; 2]], o);
        assert_eq!(e.message, "dimension mismatch");
        let e = sim_err(&decay(), &[0.0, 1.0], &[1.0], &[vec![1.0; 3]], o);
        assert_eq!(e.message, "dimension mismatch");
    }

    #[test]
    fn purely_algebraic_model_follows_its_input() {
        // 0 = y − 2p has no differential variable (empty error vector in the step control): the
        // solution is y = 2p at every grid point, by the equation itself.
        let mut b = ModelBuilder::new();
        let y = b.variable("y", 0.0, None, None);
        let p = b.parameter("p", 1.0, None, None);
        let (ye, pe) = (b.var(y), b.param(p));
        let two = b.num(2.0);
        let rhs = b.mul(two, pe);
        b.equal(ye, rhs, origin("y = 2p", None));
        let m = b.finish();
        for method in [Method::Radau, Method::Rk45] {
            let s = run(&m, &[0.0, 1.0, 2.0], &[0.0], &[vec![1.0, 2.0, 3.0]], method);
            for (k, pk) in [1.0, 2.0, 3.0].iter().enumerate() {
                assert!((s.values[k][0] - 2.0 * pk).abs() < 1e-9, "{method:?} {k}");
            }
        }
    }

    #[test]
    fn inconsistent_start_with_a_singular_jacobian_is_reported() {
        // 0 = y² + 1 at y = 0: the residual is 1 and the Jacobian 2y = 0 is singular, so no
        // consistent initial value can be found.
        let mut b = ModelBuilder::new();
        let y = b.variable("y", 0.0, None, None);
        let ye = b.var(y);
        let sq = b.mul(ye, ye);
        let one = b.num(1.0);
        let r = b.add(sq, one);
        let zero = b.num(0.0);
        b.equal(r, zero, origin("y^2 + 1 = 0", None));
        let e = sim_err(
            &b.finish(),
            &[0.0, 1.0],
            &[0.0],
            &[],
            IntegratorOptions::default(),
        );
        assert!(
            e.message.contains("no consistent initial values"),
            "{}",
            e.message
        );
    }
}
