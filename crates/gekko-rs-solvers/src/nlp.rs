//! The NLP interface of the robust interior-point method (Phase 4, ADR-0007 robust track).
//!
//! Standard form (Wächter & Biegler 2006, eq. 1): minimize `f(z)` subject to `g(z) = 0` and
//! `z_L ≤ z ≤ z_U` (infinite bounds allowed). Derivatives are given as coordinate lists (row,
//! column, value) with fixed structure, so the KKT assembly does not depend on where the
//! problem came from. Two implementations live here: [`ModelNlp`] (a compiled GEKKO-independent
//! model with slacks for inequalities) and [`RestorationNlp`] (the feasibility restoration
//! problem of W&B §3.3, built on any other [`Nlp`]).

#![allow(clippy::needless_range_loop)]

use gekko_rs_autodiff::{AdWorkspace, DiffModel};
use gekko_rs_core::diag::ModelError;

/// A smooth NLP in the standard form above.
pub trait Nlp {
    /// Number of variables.
    fn n(&self) -> usize;
    /// Number of equality constraints.
    fn m(&self) -> usize;
    /// Lower bounds (`-inf` where none).
    fn lower(&self) -> &[f64];
    /// Upper bounds (`+inf` where none).
    fn upper(&self) -> &[f64];
    /// Objective value.
    fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError>;
    /// Objective value and gradient (`grad.len() == n`).
    fn gradient(&mut self, z: &[f64], grad: &mut [f64]) -> Result<f64, ModelError>;
    /// Constraint residuals `g(z)` (`g.len() == m`).
    fn constraints(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError>;
    /// Jacobian structure `(row, col)`; fixed for the life of the object.
    fn jacobian_structure(&self) -> &[(usize, usize)];
    /// Constraint residuals and Jacobian values in [`Nlp::jacobian_structure`] order.
    fn jacobian(&mut self, z: &[f64], g: &mut [f64], vals: &mut [f64]) -> Result<(), ModelError>;
    /// Structure of the lower triangle (`row ≥ col`) of the Lagrangian Hessian; duplicates
    /// are summed.
    fn hessian_structure(&self) -> &[(usize, usize)];
    /// Values of `σ∇²f + Σ λᵣ∇²gᵣ` in [`Nlp::hessian_structure`] order.
    fn hessian(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError>;
    /// Factor the objective is multiplied by (gradient-based scaling); multipliers of the
    /// unscaled problem are the scaled ones divided by it.
    fn objective_scale(&self) -> f64 {
        1.0
    }
    /// Number of leading primal variables that receive quasi-Newton curvature under BFGS /
    /// L-BFGS (default: all [`Nlp::n`] variables). Trailing linear slacks (such as inequality
    /// slacks in [`ModelNlp`] or elastic slacks in [`RestorationNlp`]) keep exact zero curvature.
    fn bfgs_dim(&self) -> usize {
        self.n()
    }
    /// For each constraint row `r`, `Some(slack_col)` if row `r` is an inequality
    /// `c_r(x) - z[slack_col] = 0` whose slack variable `z[slack_col]` appears only in row `r`
    /// (Jacobian entry `-1`, zero objective gradient, zero Hessian), or `None` for an equality.
    /// Empty slice means no rows are flagged as inequality slacks.
    fn inequality_slack(&self) -> &[Option<usize>] {
        &[]
    }
    /// True when all constraints are linear (constant Jacobian).
    fn has_linear_constraints(&self) -> bool {
        false
    }
    /// True when all constraints are linear and the objective is linear or quadratic
    /// (constant Jacobian, constant Hessian, and identically zero third derivatives).
    fn is_qp(&self) -> bool {
        false
    }
    /// For a restoration problem: the inner problem's objective and residuals at the inner part
    /// of `w`. `None` for any other NLP.
    fn inner_point(&mut self, _w: &[f64]) -> Option<Result<(f64, Vec<f64>), ModelError>> {
        None
    }
    /// Directional Jacobian-vector product `J(z) d` (`out.len() == m`), when directly supported
    /// without forming `J` explicitly. Default `None`.
    fn jvp(&mut self, _z: &[f64], _d: &[f64], _out: &mut [f64]) -> Option<Result<(), ModelError>> {
        None
    }
    /// Directional Hessian-vector product `(σ ∇²f(z) + Σ λᵣ ∇²gᵣ(z)) d` (`out.len() == n`), when
    /// directly supported without forming the full Hessian. Default `None`.
    fn hvp(
        &mut self,
        _z: &[f64],
        _sigma: f64,
        _lambda: &[f64],
        _d: &[f64],
        _out: &mut [f64],
    ) -> Option<Result<(), ModelError>> {
        None
    }
    /// Directional constraint curvature `c_dd[r] = dᵀ ∇²gᵣ(z) d` (`c_dd.len() == m`) in a single
    /// second-order forward pass, when supported. Default `None`.
    fn constraint_curvature(
        &mut self,
        _z: &[f64],
        _d: &[f64],
        _c_dd: &mut [f64],
    ) -> Option<Result<(), ModelError>> {
        None
    }
    /// True when the objective is at most quadratic and all constraints are linear (LP or QP),
    /// so all primal third-order derivatives and constraint second derivatives vanish identically.
    fn is_quadratic(&self) -> bool {
        false
    }
    /// Exact directional third-order Lagrangian derivative and constraint curvature along
    /// `(dz, dlambda)` in a single AD pass:
    /// `c_dd[r] = dzᵀ ∇²gᵣ(z) dz` and
    /// `tvvp = ∇³L(z, λ)[dz, dz] + 2 Σ dlambdaᵣ ∇²gᵣ(z) dz`. Default `None`.
    #[allow(clippy::too_many_arguments)]
    fn third_order_directional(
        &mut self,
        _z: &[f64],
        _sigma: f64,
        _lambda: &[f64],
        _dz: &[f64],
        _dlambda: &[f64],
        _c_dd: &mut [f64],
        _tvvp: &mut [f64],
    ) -> Option<Result<(), ModelError>> {
        None
    }
}

// ---- a compiled model ------------------------------------------------------------------------

/// A compiled model in standard form: fixed variables (`lower == upper`) removed, one slack per
/// inequality row (`c(x) − s = 0`, `l ≤ s ≤ u`), equality rows as `c(x) − l = 0`.
pub struct ModelNlp<'a> {
    d: &'a DiffModel,
    p: Vec<f64>,
    /// Number of model variables.
    pub(crate) nx: usize,
    /// Free variable indices (into x), in z order.
    pub(crate) free: Vec<usize>,
    /// x with fixed variables at their value (free entries are overwritten).
    pub(crate) x_template: Vec<f64>,
    /// Constraint bounds of the model rows.
    pub(crate) c_lo: Vec<f64>,
    pub(crate) c_hi: Vec<f64>,
    /// Slack index (into z) of each inequality row.
    pub(crate) slack_of: Vec<Option<usize>>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    z0: Vec<f64>,
    jac_struct: Vec<(usize, usize)>,
    /// Source of each Jacobian entry: index into the DiffModel Jacobian values, or `None` for a
    /// slack entry (value −1).
    jac_src: Vec<Option<usize>>,
    hess_struct: Vec<(usize, usize)>,
    hess_src: Vec<usize>,
    ws: AdWorkspace,
    buf_x: Vec<f64>,
    buf_gx: Vec<f64>,
    buf_dx: Vec<f64>,
    buf_hx: Vec<f64>,
    buf_c: Vec<f64>,
    buf_jac: Vec<f64>,
    buf_hess: Vec<f64>,
    /// Objective scaling factor (gradient-based scaling, W&B §3.8); 1 = unscaled.
    pub(crate) obj_scale: f64,
    /// Positions in z of the free complementarity slots (`Model::complementarity`).
    pub(crate) penalty_slots: Vec<usize>,
    /// Weight ρ of the complementarity penalty `ρ Σ w` added to the scaled objective
    /// (docs/numerical/complementarity.md); 0 leaves the objective alone.
    pub(crate) penalty_weight: f64,
    /// True once `buf_jac` holds the exact constant Jacobian of a linear-constraint model.
    jac_cached: bool,
    /// True once `buf_hess_unit` holds the exact constant unit-scaled objective Hessian `∇²f` of
    /// a QP/LP model (`d.is_qp()`).
    hess_cached: bool,
    buf_hess_unit: Vec<f64>,
}

impl<'a> ModelNlp<'a> {
    /// Standard form of `d` with parameters `p`, starting from `x0` (model order) or the model's
    /// stored initial values.
    pub fn new(d: &'a DiffModel, p: &[f64], x0: Option<&[f64]>) -> Result<Self, ModelError> {
        let model = d.compiled().model();
        let nx = model.variables.len();
        if let Some(x0) = x0 {
            d.compiled().check_dims(x0, p)?;
        }
        let mut free = Vec::new();
        let mut x_template = vec![0.0; nx];
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        let mut z0 = Vec::new();
        for (i, v) in model.variables.values().enumerate() {
            let init = x0
                .map(|x| x[i])
                .unwrap_or_else(|| v.initial.scalar().unwrap_or(0.0));
            if v.lower == v.upper {
                x_template[i] = v.lower;
            } else {
                x_template[i] = init;
                free.push(i);
                lo.push(v.lower);
                hi.push(v.upper);
                z0.push(init);
            }
        }
        let mut col_of_x = vec![None; nx];
        for (k, &i) in free.iter().enumerate() {
            col_of_x[i] = Some(k);
        }
        let mut c_lo = Vec::new();
        let mut c_hi = Vec::new();
        let mut slack_of = Vec::new();
        for c in model.constraints.values() {
            c_lo.push(c.lower);
            c_hi.push(c.upper);
            if c.is_equality() {
                slack_of.push(None);
            } else {
                slack_of.push(Some(lo.len()));
                lo.push(c.lower);
                hi.push(c.upper);
                z0.push(0.0); // set from c(x0) below
            }
        }
        let jp = d.jacobian_pattern();
        let mut jac_struct = Vec::new();
        let mut jac_src = Vec::new();
        for r in 0..c_lo.len() {
            for k in jp.row_ptr[r]..jp.row_ptr[r + 1] {
                if let Some(col) = col_of_x[jp.col_idx[k] as usize] {
                    jac_struct.push((r, col));
                    jac_src.push(Some(k));
                }
            }
            if let Some(s) = slack_of[r] {
                jac_struct.push((r, s));
                jac_src.push(None);
            }
        }
        let hp = d.hessian_pattern();
        let mut hess_struct = Vec::new();
        let mut hess_src = Vec::new();
        for i in 0..hp.nrows {
            for k in hp.row_ptr[i]..hp.row_ptr[i + 1] {
                let j = hp.col_idx[k] as usize;
                if let (Some(a), Some(b)) = (col_of_x[i], col_of_x[j]) {
                    hess_struct.push((a.max(b), a.min(b)));
                    hess_src.push(k);
                }
            }
        }
        let mut s = Self {
            d,
            p: p.to_vec(),
            nx,
            free,
            x_template,
            c_lo,
            c_hi,
            slack_of,
            lo,
            hi,
            z0,
            jac_struct,
            jac_src,
            hess_struct,
            hess_src,
            ws: d.workspace(),
            buf_x: vec![0.0; nx],
            buf_gx: vec![0.0; nx],
            buf_dx: vec![0.0; nx],
            buf_hx: vec![0.0; nx],
            buf_c: vec![0.0; model.constraints.len()],
            buf_jac: vec![0.0; jp.nnz()],
            buf_hess: vec![0.0; hp.nnz()],
            obj_scale: 1.0,
            penalty_slots: model
                .complementarity
                .iter()
                .filter_map(|c| col_of_x[c.slot.index()])
                .collect(),
            penalty_weight: 0.0,
            jac_cached: false,
            hess_cached: false,
            buf_hess_unit: Vec::new(),
        };
        // Slacks start at c(x0). If x0 lies on or outside a variable bound (for example x = 0
        // with x >= 0 inside log(x)), nudge the free primal variables strictly inside their
        // bounds before initializing inequality slacks so a domain-guarded variable never faults
        // at iteration 0.
        let x = s.x_of(&s.z0.clone());
        let c = match d.compiled().evaluate_constraints(&x, p) {
            Ok(c) => c,
            Err(first_err) => {
                let n_free = s.free.len();
                let mut nudged = false;
                for k in 0..n_free {
                    let (l, u) = (s.lo[k], s.hi[k]);
                    let v = s.z0[k];
                    if (l.is_finite() && v <= l) || (u.is_finite() && v >= u) {
                        s.z0[k] = match (l.is_finite(), u.is_finite()) {
                            (true, true) => 0.5 * (l + u),
                            (true, false) => l + 1e-2 * l.abs().max(1.0),
                            (false, true) => u - 1e-2 * u.abs().max(1.0),
                            (false, false) => v,
                        };
                        nudged = true;
                    }
                }
                if nudged {
                    let x2 = s.x_of(&s.z0.clone());
                    d.compiled().evaluate_constraints(&x2, p)?
                } else {
                    return Err(first_err);
                }
            }
        };
        for r in 0..c.len() {
            if let Some(k) = s.slack_of[r] {
                s.z0[k] = c[r];
            }
        }
        Ok(s)
    }

    /// Starting point in z.
    pub fn initial(&self) -> Vec<f64> {
        self.z0.clone()
    }

    /// Model variables for a point z.
    pub fn x_of(&self, z: &[f64]) -> Vec<f64> {
        let mut x = self.x_template.clone();
        for (k, &i) in self.free.iter().enumerate() {
            x[i] = z[k];
        }
        x
    }

    fn fill_x(&mut self, z: &[f64]) {
        self.buf_x.copy_from_slice(&self.x_template);
        for (k, &i) in self.free.iter().enumerate() {
            self.buf_x[i] = z[k];
        }
    }

    /// The complementarity penalty `ρ Σ w` at z (linear, so it adds nothing to the Hessian).
    fn penalty(&self, z: &[f64]) -> f64 {
        if self.penalty_weight == 0.0 {
            return 0.0;
        }
        self.penalty_weight * self.penalty_slots.iter().map(|&k| z[k]).sum::<f64>()
    }

    /// Model objective and constraint values `c(x)` at z.
    pub fn model_values(&self, z: &[f64]) -> Result<(f64, Vec<f64>), ModelError> {
        let x = self.x_of(z);
        let comp = self.d.compiled();
        Ok((
            comp.evaluate_objective(&x, &self.p)?,
            comp.evaluate_constraints(&x, &self.p)?,
        ))
    }

    fn residuals_from_c(&self, z: &[f64], c: &[f64], g: &mut [f64]) {
        for r in 0..c.len() {
            g[r] = match self.slack_of[r] {
                None => c[r] - self.c_lo[r],
                Some(s) => c[r] - z[s],
            };
        }
    }
}

impl Nlp for ModelNlp<'_> {
    fn n(&self) -> usize {
        self.lo.len()
    }
    fn m(&self) -> usize {
        self.c_lo.len()
    }
    fn lower(&self) -> &[f64] {
        &self.lo
    }
    fn upper(&self) -> &[f64] {
        &self.hi
    }
    fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError> {
        self.fill_x(z);
        let f = self.d.objective_value(&self.buf_x, &self.p, &mut self.ws)?;
        Ok(self.obj_scale * f + self.penalty(z))
    }
    fn gradient(&mut self, z: &[f64], grad: &mut [f64]) -> Result<f64, ModelError> {
        self.fill_x(z);
        let f = self
            .d
            .objective_gradient(&self.buf_x, &self.p, &mut self.ws, &mut self.buf_gx)?;
        grad.iter_mut().for_each(|v| *v = 0.0);
        for (k, &i) in self.free.iter().enumerate() {
            grad[k] = self.obj_scale * self.buf_gx[i];
        }
        for &k in &self.penalty_slots {
            grad[k] += self.penalty_weight;
        }
        Ok(self.obj_scale * f + self.penalty(z))
    }
    fn constraints(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
        self.fill_x(z);
        let mut c = std::mem::take(&mut self.buf_c);
        let r = self
            .d
            .constraint_values(&self.buf_x, &self.p, &mut self.ws, &mut c);
        if r.is_ok() {
            self.residuals_from_c(z, &c, g);
        }
        self.buf_c = c;
        r
    }
    fn jacobian_structure(&self) -> &[(usize, usize)] {
        &self.jac_struct
    }
    fn jacobian(&mut self, z: &[f64], g: &mut [f64], vals: &mut [f64]) -> Result<(), ModelError> {
        self.fill_x(z);
        if self.jac_cached {
            let mut c = std::mem::take(&mut self.buf_c);
            let r = self
                .d
                .constraint_values(&self.buf_x, &self.p, &mut self.ws, &mut c);
            if r.is_ok() {
                self.residuals_from_c(z, &c, g);
            }
            self.buf_c = c;
            r?;
        } else {
            self.d.jacobian_values(
                &self.buf_x,
                &self.p,
                &mut self.ws,
                &mut self.buf_c,
                &mut self.buf_jac,
            )?;
            let c = std::mem::take(&mut self.buf_c);
            self.residuals_from_c(z, &c, g);
            self.buf_c = c;
            if self.d.has_linear_constraints() {
                self.jac_cached = true;
            }
        }
        for (v, src) in vals.iter_mut().zip(&self.jac_src) {
            *v = match src {
                Some(k) => self.buf_jac[*k],
                None => -1.0,
            };
        }
        Ok(())
    }
    fn hessian_structure(&self) -> &[(usize, usize)] {
        &self.hess_struct
    }
    fn objective_scale(&self) -> f64 {
        self.obj_scale
    }
    fn bfgs_dim(&self) -> usize {
        self.free.len()
    }
    fn inequality_slack(&self) -> &[Option<usize>] {
        &self.slack_of
    }
    fn has_linear_constraints(&self) -> bool {
        self.d.has_linear_constraints()
    }
    fn is_qp(&self) -> bool {
        self.d.is_qp()
    }
    fn hessian(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        if self.d.is_qp() {
            if !self.hess_cached {
                self.fill_x(z);
                let zeros = vec![0.0; lambda.len()];
                self.buf_hess_unit.resize(self.buf_hess.len(), 0.0);
                self.d.hessian_values(
                    &self.buf_x,
                    &self.p,
                    1.0,
                    &zeros,
                    &mut self.ws,
                    &mut self.buf_hess_unit,
                )?;
                self.hess_cached = true;
            }
            let factor = sigma * self.obj_scale;
            for (v, &k) in vals.iter_mut().zip(&self.hess_src) {
                *v = factor * self.buf_hess_unit[k];
            }
            return Ok(());
        }
        self.fill_x(z);
        self.d.hessian_values(
            &self.buf_x,
            &self.p,
            sigma * self.obj_scale,
            lambda,
            &mut self.ws,
            &mut self.buf_hess,
        )?;
        for (v, &k) in vals.iter_mut().zip(&self.hess_src) {
            *v = self.buf_hess[k];
        }
        Ok(())
    }
    fn jvp(&mut self, z: &[f64], d: &[f64], out: &mut [f64]) -> Option<Result<(), ModelError>> {
        self.fill_x(z);
        self.buf_dx.fill(0.0);
        for (k, &i) in self.free.iter().enumerate() {
            self.buf_dx[i] = d[k];
        }
        if let Err(err) = self
            .d
            .jvp(&self.buf_x, &self.p, &self.buf_dx, &mut self.ws, out)
        {
            return Some(Err(err));
        }
        for (r, slack) in self.slack_of.iter().enumerate() {
            if let Some(s) = *slack {
                out[r] -= d[s];
            }
        }
        Some(Ok(()))
    }
    fn hvp(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        d: &[f64],
        out: &mut [f64],
    ) -> Option<Result<(), ModelError>> {
        self.fill_x(z);
        self.buf_dx.fill(0.0);
        for (k, &i) in self.free.iter().enumerate() {
            self.buf_dx[i] = d[k];
        }
        if let Err(err) = self.d.hvp(
            &self.buf_x,
            &self.p,
            sigma * self.obj_scale,
            lambda,
            &self.buf_dx,
            &mut self.ws,
            &mut self.buf_hx,
        ) {
            return Some(Err(err));
        }
        out.fill(0.0);
        for (k, &i) in self.free.iter().enumerate() {
            out[k] = self.buf_hx[i];
        }
        Some(Ok(()))
    }
    fn is_quadratic(&self) -> bool {
        self.d.is_qp()
    }
    fn constraint_curvature(
        &mut self,
        z: &[f64],
        d: &[f64],
        c_dd: &mut [f64],
    ) -> Option<Result<(), ModelError>> {
        if self.d.has_linear_constraints() {
            c_dd.fill(0.0);
            return Some(Ok(()));
        }
        self.fill_x(z);
        self.buf_dx.fill(0.0);
        for (k, &i) in self.free.iter().enumerate() {
            self.buf_dx[i] = d[k];
        }
        Some(
            self.d
                .constraint_curvature(&self.buf_x, &self.p, &self.buf_dx, &mut self.ws, c_dd),
        )
    }
    fn third_order_directional(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        dz: &[f64],
        dlambda: &[f64],
        c_dd: &mut [f64],
        tvvp: &mut [f64],
    ) -> Option<Result<(), ModelError>> {
        if self.d.is_qp() {
            c_dd.fill(0.0);
            tvvp.fill(0.0);
            return Some(Ok(()));
        }
        self.fill_x(z);
        self.buf_dx.fill(0.0);
        for (k, &i) in self.free.iter().enumerate() {
            self.buf_dx[i] = dz[k];
        }
        if let Err(err) = self.d.third_order_directional(
            &self.buf_x,
            &self.p,
            sigma * self.obj_scale,
            lambda,
            &self.buf_dx,
            dlambda,
            &mut self.ws,
            c_dd,
            &mut self.buf_hx,
        ) {
            return Some(Err(err));
        }
        tvvp.fill(0.0);
        for (k, &i) in self.free.iter().enumerate() {
            tvvp[k] = self.buf_hx[i];
        }
        Some(Ok(()))
    }
}

// ---- feasibility restoration (W&B 2006 §3.3) -------------------------------------------------

/// The restoration problem for an NLP `P` at a reference point `z_R`:
///
/// ```text
/// minimize  ρ Σ (pᵣ + nᵣ) + ζ/2 Σ (Dᵢ (zᵢ − z_Rᵢ))²
/// s.t.      g(z) − p + n = 0,   z_L ≤ z ≤ z_U,   p, n ≥ 0
/// ```
///
/// with `ζ = √μ` and `Dᵢ = min(1, 1/|z_Rᵢ|)` (W&B eq. 30). Variables are `w = (z, p, n)`.
pub struct RestorationNlp<'a, P: Nlp + ?Sized> {
    inner: &'a mut P,
    rho: f64,
    zeta: f64,
    z_ref: Vec<f64>,
    d2: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    jac_struct: Vec<(usize, usize)>,
    hess_struct: Vec<(usize, usize)>,
    inner_hess_len: usize,
    buf_g: Vec<f64>,
}

/// Penalty weight ρ of the restoration objective (W&B §3.3 use 1000).
pub const RESTORATION_RHO: f64 = 1000.0;

impl<'a, P: Nlp + ?Sized> RestorationNlp<'a, P> {
    /// Restoration problem of `inner` at `z_ref` for barrier parameter `mu`.
    pub fn new(inner: &'a mut P, z_ref: &[f64], mu: f64) -> Self {
        Self::with_hessian(inner, z_ref, mu, true)
    }

    /// Restoration problem of `inner` at `z_ref` for barrier parameter `mu`, skipping
    /// `inner.hessian_structure()` when `exact_hessian` is false (BFGS / L-BFGS mode).
    pub(crate) fn with_hessian(
        inner: &'a mut P,
        z_ref: &[f64],
        mu: f64,
        exact_hessian: bool,
    ) -> Self {
        let (n, m) = (inner.n(), inner.m());
        let mut lo = inner.lower().to_vec();
        let mut hi = inner.upper().to_vec();
        lo.extend(std::iter::repeat(0.0).take(2 * m));
        hi.extend(std::iter::repeat(f64::INFINITY).take(2 * m));
        let mut jac_struct = inner.jacobian_structure().to_vec();
        for r in 0..m {
            jac_struct.push((r, n + r)); // −p
            jac_struct.push((r, n + m + r)); // +n
        }
        let (hess_struct, inner_hess_len) = if exact_hessian {
            let mut hs = inner.hessian_structure().to_vec();
            let k = hs.len();
            for i in 0..n {
                hs.push((i, i));
            }
            (hs, k)
        } else {
            (Vec::new(), 0)
        };
        let d2 = z_ref
            .iter()
            .map(|v| {
                let d = 1.0f64.min(1.0 / v.abs());
                d * d
            })
            .collect();
        Self {
            inner,
            rho: RESTORATION_RHO,
            zeta: mu.sqrt(),
            z_ref: z_ref.to_vec(),
            d2,
            lo,
            hi,
            jac_struct,
            hess_struct,
            inner_hess_len,
            buf_g: vec![0.0; m],
        }
    }

    /// Starting point `(z_R, p₀, n₀)` with `p, n` from W&B eq. 33, so that `g − p + n = 0` and
    /// the complementarity of `p, n` is `mu`.
    pub fn initial(&mut self, mu: f64) -> Result<Vec<f64>, ModelError> {
        let (n, m) = (self.inner.n(), self.inner.m());
        let mut g = vec![0.0; m];
        self.inner.constraints(&self.z_ref, &mut g)?;
        let mut w = self.z_ref.clone();
        w.resize(n + 2 * m, 0.0);
        let rho = self.rho;
        for r in 0..m {
            let a = (mu - rho * g[r]) / (2.0 * rho);
            let nn = a + (a * a + mu * g[r] / (2.0 * rho)).sqrt();
            w[n + m + r] = nn;
            w[n + r] = g[r] + nn;
        }
        Ok(w)
    }

    fn reg(&self, z: &[f64]) -> f64 {
        0.5 * self.zeta
            * z.iter()
                .zip(&self.z_ref)
                .zip(&self.d2)
                .map(|((a, b), d2)| d2 * (a - b) * (a - b))
                .sum::<f64>()
    }
}

impl<P: Nlp + ?Sized> Nlp for RestorationNlp<'_, P> {
    fn n(&self) -> usize {
        self.lo.len()
    }
    fn m(&self) -> usize {
        self.inner.m()
    }
    fn lower(&self) -> &[f64] {
        &self.lo
    }
    fn upper(&self) -> &[f64] {
        &self.hi
    }
    fn objective(&mut self, w: &[f64]) -> Result<f64, ModelError> {
        let n = self.inner.n();
        Ok(self.rho * w[n..].iter().sum::<f64>() + self.reg(&w[..n]))
    }
    fn gradient(&mut self, w: &[f64], grad: &mut [f64]) -> Result<f64, ModelError> {
        let n = self.inner.n();
        for i in 0..n {
            grad[i] = self.zeta * self.d2[i] * (w[i] - self.z_ref[i]);
        }
        for v in &mut grad[n..] {
            *v = self.rho;
        }
        self.objective(w)
    }
    fn constraints(&mut self, w: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
        let (n, m) = (self.inner.n(), self.inner.m());
        self.inner.constraints(&w[..n], g)?;
        for r in 0..m {
            g[r] += -w[n + r] + w[n + m + r];
        }
        Ok(())
    }
    fn jacobian_structure(&self) -> &[(usize, usize)] {
        &self.jac_struct
    }
    fn jacobian(&mut self, w: &[f64], g: &mut [f64], vals: &mut [f64]) -> Result<(), ModelError> {
        let (n, m) = (self.inner.n(), self.inner.m());
        let k = self.inner.jacobian_structure().len();
        self.inner.jacobian(&w[..n], g, &mut vals[..k])?;
        for r in 0..m {
            g[r] += -w[n + r] + w[n + m + r];
            vals[k + 2 * r] = -1.0;
            vals[k + 2 * r + 1] = 1.0;
        }
        Ok(())
    }
    fn bfgs_dim(&self) -> usize {
        self.inner.n()
    }
    fn inner_point(&mut self, w: &[f64]) -> Option<Result<(f64, Vec<f64>), ModelError>> {
        Some(self.inner_values(w))
    }
    fn hessian_structure(&self) -> &[(usize, usize)] {
        &self.hess_struct
    }
    fn hessian(
        &mut self,
        w: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        // The inner objective does not appear in the restoration objective (σ = 0 inside).
        let n = self.inner.n();
        let k = self.inner_hess_len;
        self.inner.hessian(&w[..n], 0.0, lambda, &mut vals[..k])?;
        for i in 0..n {
            vals[k + i] = sigma * self.zeta * self.d2[i];
        }
        Ok(())
    }
}

impl<P: Nlp + ?Sized> RestorationNlp<'_, P> {
    /// Inner constraint residuals at the inner part of `w` (for the acceptance test).
    pub fn inner_values(&mut self, w: &[f64]) -> Result<(f64, Vec<f64>), ModelError> {
        let n = self.inner.n();
        let f = self.inner.objective(&w[..n])?;
        self.buf_g.resize(self.inner.m(), 0.0);
        let mut g = std::mem::take(&mut self.buf_g);
        self.inner.constraints(&w[..n], &mut g)?;
        let out = g.clone();
        self.buf_g = g;
        Ok((f, out))
    }
}
