//! Classic Dynamic Matrix Control (DMC) finite step-response model builder.
//!
//! Implements the public-domain textbook formulation of Cutler & Ramaker (1979), "Dynamic Matrix
//! Control — A Computer Control Algorithm" (*AIChE National Meeting*, Houston, TX), Garcia &
//! Morshedi (1986), "Quadratic Programming Solution of Dynamic Matrix Control (QDMC)" (*Chem.
//! Eng. Commun.* 46:73–87), and Qin & Badgwell (2003), "A survey of industrial model predictive
//! control technology" (*Control Eng. Pract.* 11:733–764).
//!
//! Key industrial features provided directly in the GEKKO-independent core IR:
//!
//! * **Finite Step Response (FSR) MIMO prediction**:
//!   `y_i(k) = y_{i,free}(k) + d_i + Σ_j Σ_{b: t_b ≤ k} S_{i,j}[k − t_b + 1] Δu_j(b)`
//! * **Control horizon `M ≤ P` and non-uniform move blocking**: decision variables exist only at
//!   active move steps `t_b`, keeping KKT dimensions small on long horizons.
//! * **Direct variable bounds on `Δu`**: hard rate limits `−dmax_down ≤ Δu ≤ dmax_up` become
//!   simple primal variable bounds rather than inequality rows with extra slacks.
//! * **Coincidence points & dead-time windowing**: evaluate CV constraints/targets only on a
//!   chosen subset of horizon steps (`coincidence_points`) and after each CV's `start_step`.
//! * **Tiered CV constraints ("give-up order")**: each CV's `[lower, upper]` operating zone is
//!   attached at priority `tier` (`0` = hard, `1` = highest soft safety priority, `2` = quality,
//!   `3` = economics, …).
//! * **Ideal Resting Value (IRV)**: optional quadratic MV target `w_target (u − u_target)²` to
//!   regularize excess MV degrees of freedom.
//! * **Closed-loop DMC state propagator ([`DmcState`])**: shifts open-loop free responses from
//!   implemented moves and updates constant output disturbance biases via filtered IMC feedback
//!   `d ← fstatus · (y_meas − y_pred) + (1 − fstatus) · d`.

use crate::builder::{origin, ModelBuilder};
use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::ids::VariableId;
use crate::model::{Model, Sense};

/// Manipulated variable (MV) configuration for a DMC controller.
#[derive(Clone, Debug, PartialEq)]
pub struct DmcMv {
    /// Display name.
    pub name: String,
    /// Current implemented plant value `u(0)`.
    pub current: f64,
    /// Hard physical lower bound (`-inf` if none).
    pub lower: f64,
    /// Hard physical upper bound (`+inf` if none).
    pub upper: f64,
    /// Hard maximum upward move per move block (`+inf` if none).
    pub dmax_up: f64,
    /// Hard maximum downward move magnitude per move block (`+inf` if none).
    pub dmax_down: f64,
    /// Quadratic move-suppression weight `dcost · Σ Δu_b²` (`λ_j`).
    pub dcost: f64,
    /// Linear economic cost `cost · Σ u_b`.
    pub cost: f64,
    /// Optional Ideal Resting Value (IRV) target `u_ref`.
    pub target: Option<f64>,
    /// Quadratic weight on `(u_b − target)²`.
    pub target_weight: f64,
}

impl DmcMv {
    /// Create an MV with sensible industrial defaults (`dcost = 1.0`, unbounded until configured).
    pub fn new(name: impl Into<String>, current: f64) -> Self {
        Self {
            name: name.into(),
            current,
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
            dmax_up: f64::INFINITY,
            dmax_down: f64::INFINITY,
            dcost: 1.0,
            cost: 0.0,
            target: None,
            target_weight: 0.0,
        }
    }
}

/// Controlled variable (CV) configuration for a DMC controller.
#[derive(Clone, Debug, PartialEq)]
pub struct DmcCv {
    /// Display name.
    pub name: String,
    /// Current constant output disturbance / bias estimate `d_i = y_meas − y_model`.
    pub bias: f64,
    /// Open-loop free response `y_free(1..=P)` (length `P`). If shorter, the last value (or `0.0`)
    /// is held across remaining steps.
    pub free_response: Vec<f64>,
    /// Optional quadratic setpoint target `sp` with weight `wsp · (y − sp)²`.
    pub setpoint: Option<f64>,
    /// Quadratic setpoint tracking weight (`WSP`).
    pub wsp: f64,
    /// Lower operating zone / constraint limit (`-inf` if none).
    pub lower: f64,
    /// Upper operating zone / constraint limit (`+inf` if none).
    pub upper: f64,
    /// Priority tier for `[lower, upper]` (`0` = hard, `1` = highest soft priority, larger = lower
    /// priority).
    pub tier: u32,
    /// Relative weight within `tier` (`> 0`).
    pub tier_weight: f64,
    /// Linear economic cost `cost · Σ y(k)`.
    pub cost: f64,
    /// First 1-based horizon step where `[lower, upper]` and setpoint terms apply (dead-time
    /// constraint windowing; default `1`).
    pub start_step: usize,
}

impl DmcCv {
    /// Create a CV with constant initial free response `y0` across `horizon` steps.
    pub fn new(name: impl Into<String>, y0: f64, horizon: usize) -> Self {
        Self {
            name: name.into(),
            bias: 0.0,
            free_response: vec![y0; horizon],
            setpoint: None,
            wsp: 0.0,
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
            tier: 1,
            tier_weight: 1.0,
            cost: 0.0,
            start_step: 1,
        }
    }
}

/// Specification of a MIMO Dynamic Matrix Control (DMC) problem.
#[derive(Clone, Debug)]
pub struct DmcSpec {
    /// Prediction horizon `P >= 1`.
    pub prediction_horizon: usize,
    /// Control horizon `1 <= M <= P` (used when `move_blocks` is empty).
    pub control_horizon: usize,
    /// Optional non-uniform move-blocking schedule (block lengths in steps, e.g. `[1, 1, 2, 4]`).
    /// When non-empty, overrides `control_horizon`.
    pub move_blocks: Vec<usize>,
    /// Optional 1-based coincidence points in `1..=P` where CV targets/constraints are enforced.
    /// Empty enforces every step `1..=P`.
    pub coincidence_points: Vec<usize>,
    /// Manipulated variables (`nu`).
    pub mvs: Vec<DmcMv>,
    /// Controlled variables (`ny`).
    pub cvs: Vec<DmcCv>,
    /// Finite step-response coefficients `step_response[cv][mv][lag]` where `lag = 0` is `S_1`
    /// (unit-step response one step after the move). For lags beyond the vector length, the final
    /// steady-state coefficient is held constant (standard DMC truncation).
    pub step_response: Vec<Vec<Vec<f64>>>,
}

/// Built DMC optimization model plus variable index mappings.
#[derive(Clone, Debug)]
pub struct DmcModel {
    /// Static QP/LP [`Model`] ready for [`crate::CompiledModel`] and `gekko-rs-solvers`.
    pub model: Model,
    /// 1-based step index `t_b` of each active move block `b = 0..n_blocks`.
    pub move_steps: Vec<usize>,
    /// 1-based horizon steps where CVs are predicted.
    pub eval_steps: Vec<usize>,
    /// `du[mv][block]`: move variable `Δu_j(b)`.
    pub du_vars: Vec<Vec<VariableId>>,
    /// `u[mv][block]`: cumulative MV value `u_j(b) = u_j(b−1) + Δu_j(b)`.
    pub u_vars: Vec<Vec<VariableId>>,
    /// `y[cv][eval_idx]`: predicted CV value `y_i(eval_steps[eval_idx])`.
    pub y_vars: Vec<Vec<VariableId>>,
}

impl DmcModel {
    /// Extract the first-step control move `Δu_j(0)` for every MV from a solution vector `x`.
    pub fn first_moves(&self, x: &[f64]) -> Vec<f64> {
        self.du_vars
            .iter()
            .map(|blocks| blocks.first().map(|v| x[v.index()]).unwrap_or(0.0))
            .collect()
    }

    /// Extract the first-step implemented MV values `u_j(0) = u_curr + Δu_j(0)` from `x`.
    pub fn next_mvs(&self, x: &[f64]) -> Vec<f64> {
        self.u_vars
            .iter()
            .map(|blocks| blocks.first().map(|v| x[v.index()]).unwrap_or(0.0))
            .collect()
    }

    /// Extract predicted CV trajectories `y[cv][eval_idx]` from `x`.
    pub fn predicted_cvs(&self, x: &[f64]) -> Vec<Vec<f64>> {
        self.y_vars
            .iter()
            .map(|vs| vs.iter().map(|v| x[v.index()]).collect())
            .collect()
    }
}

fn step_coeff(s: &[f64], lag_1based: usize) -> f64 {
    if lag_1based == 0 || s.is_empty() {
        return 0.0;
    }
    let idx = (lag_1based - 1).min(s.len() - 1);
    s[idx]
}

impl DmcSpec {
    /// Build a sparse, linear-constraint quadratic-objective [`DmcModel`] from this specification.
    pub fn build(&self) -> Result<DmcModel, ModelError> {
        let p = self.prediction_horizon;
        if p == 0 {
            return Err(Diagnostic::new(
                ErrorKind::InvalidModel,
                "DMC prediction_horizon must be >= 1",
            )
            .into());
        }
        let nu = self.mvs.len();
        let ny = self.cvs.len();
        if nu == 0 || ny == 0 {
            return Err(Diagnostic::new(
                ErrorKind::InvalidModel,
                "DMC requires at least one MV and one CV",
            )
            .into());
        }
        if self.step_response.len() != ny || self.step_response.iter().any(|row| row.len() != nu) {
            return Err(Diagnostic::new(
                ErrorKind::DimensionMismatch,
                format!(
                    "DMC step_response must have shape [{ny}][{nu}][N_s], got {} rows",
                    self.step_response.len()
                ),
            )
            .into());
        }

        // Determine active 1-based move steps t_b.
        let mut move_steps = Vec::new();
        if !self.move_blocks.is_empty() {
            let mut cur = 1usize;
            for &len in &self.move_blocks {
                if cur > p {
                    break;
                }
                move_steps.push(cur);
                cur = cur.saturating_add(len.max(1));
            }
        } else {
            let m = self.control_horizon.clamp(1, p);
            for step in 1..=m {
                move_steps.push(step);
            }
        }
        if move_steps.is_empty() {
            move_steps.push(1);
        }

        // Determine 1-based evaluation (coincidence) points.
        let mut eval_steps: Vec<usize> = if self.coincidence_points.is_empty() {
            (1..=p).collect()
        } else {
            let mut pts: Vec<usize> = self
                .coincidence_points
                .iter()
                .copied()
                .filter(|&k| k >= 1 && k <= p)
                .collect();
            pts.sort_unstable();
            pts.dedup();
            pts
        };
        if eval_steps.is_empty() {
            eval_steps.push(p);
        }

        let mut b = ModelBuilder::new();
        let mut du_vars = Vec::with_capacity(nu);
        let mut u_vars = Vec::with_capacity(nu);

        // 1. MV move variables Δu_j(b) and cumulative MV values u_j(b).
        for mv in &self.mvs {
            let lo = mv.lower.is_finite().then_some(mv.lower);
            let hi = mv.upper.is_finite().then_some(mv.upper);
            let du_lo = mv.dmax_down.is_finite().then_some(-mv.dmax_down.abs());
            let du_hi = mv.dmax_up.is_finite().then_some(mv.dmax_up.abs());
            let mut mv_dus = Vec::with_capacity(move_steps.len());
            let mut mv_us = Vec::with_capacity(move_steps.len());
            let u_init = mv.current.clamp(mv.lower, mv.upper);

            for (bi, &step) in move_steps.iter().enumerate() {
                let du = b.variable(format!("d{}[{step}]", mv.name), 0.0, du_lo, du_hi);
                let u = b.variable(format!("{}[{step}]", mv.name), u_init, lo, hi);
                let due = b.var(du);
                let ue = b.var(u);
                let prev_e = if bi == 0 {
                    b.num(mv.current)
                } else {
                    b.var(mv_us[bi - 1])
                };
                let rhs = b.add(prev_e, due);
                let row = b.equal(
                    ue,
                    rhs,
                    origin(format!("{} accum [{step}]", mv.name), Some("DMC")),
                );
                b.set_constraint_role(row, crate::model::ConstraintRole::Dynamics);

                // Move suppression: dcost * (Δu)^2.
                if mv.dcost > 0.0 {
                    let two = b.num(2.0);
                    let sq = b.pow(due, two);
                    let w = b.num(mv.dcost);
                    let term = b.mul(w, sq);
                    b.objective(
                        term,
                        Sense::Minimize,
                        origin(format!("{} dcost [{step}]", mv.name), Some("DCOST")),
                    );
                }

                // Linear economic cost & IRV weighted by the block's duration in steps.
                let next_step = move_steps.get(bi + 1).copied().unwrap_or(p + 1);
                let block_len = (next_step - step) as f64;
                if mv.cost != 0.0 {
                    let w = b.num(mv.cost * block_len);
                    let term = b.mul(w, ue);
                    b.objective(
                        term,
                        Sense::Minimize,
                        origin(format!("{} cost [{step}]", mv.name), Some("COST")),
                    );
                }
                if let Some(target) = mv.target {
                    if mv.target_weight > 0.0 && target.is_finite() {
                        let tr = b.num(target);
                        let diff = b.sub(ue, tr);
                        let two = b.num(2.0);
                        let sq = b.pow(diff, two);
                        let w = b.num(mv.target_weight * block_len);
                        let term = b.mul(w, sq);
                        b.objective(
                            term,
                            Sense::Minimize,
                            origin(format!("{} irv [{step}]", mv.name), Some("IRV")),
                        );
                    }
                }

                mv_dus.push(du);
                mv_us.push(u);
            }
            du_vars.push(mv_dus);
            u_vars.push(mv_us);
        }

        // 2. CV step-response prediction equations, tiered zone limits, and setpoint tracking.
        let mut y_vars = Vec::with_capacity(ny);
        for (i, cv) in self.cvs.iter().enumerate() {
            let mut cv_ys = Vec::with_capacity(eval_steps.len());
            for &k in &eval_steps {
                let y_free = cv
                    .free_response
                    .get(k - 1)
                    .or_else(|| cv.free_response.last())
                    .copied()
                    .unwrap_or(0.0);
                let y_base = y_free + cv.bias;
                // Keep y unbounded at variable level when soft (tier >= 1) so tiered constraints
                // can gracefully relax without making the variable bounds infeasible.
                let (v_lo, v_hi) = if cv.tier == 0 && k >= cv.start_step.max(1) {
                    (
                        cv.lower.is_finite().then_some(cv.lower),
                        cv.upper.is_finite().then_some(cv.upper),
                    )
                } else {
                    (None, None)
                };
                let yv = b.variable(format!("{}[{k}]", cv.name), y_base, v_lo, v_hi);
                let ye = b.var(yv);

                let mut rhs = b.num(y_base);
                for (j, mv_dus) in du_vars.iter().enumerate() {
                    let s_ij = &self.step_response[i][j];
                    for (bi, &tb) in move_steps.iter().enumerate() {
                        if tb > k {
                            break;
                        }
                        let lag = k - tb + 1;
                        let coef = step_coeff(s_ij, lag);
                        if coef != 0.0 {
                            let c = b.num(coef);
                            let du = b.var(mv_dus[bi]);
                            let prod = b.mul(c, du);
                            rhs = b.add(rhs, prod);
                        }
                    }
                }
                let pred_row = b.equal(
                    ye,
                    rhs,
                    origin(format!("{} pred [{k}]", cv.name), Some("DMC")),
                );
                b.set_constraint_role(pred_row, crate::model::ConstraintRole::Dynamics);

                if k >= cv.start_step.max(1) {
                    if cv.tier > 0 && (cv.lower.is_finite() || cv.upper.is_finite()) {
                        let zone_row = b.constrain_tiered(
                            ye,
                            cv.lower,
                            cv.upper,
                            cv.tier,
                            cv.tier_weight.max(1e-12),
                            origin(format!("{} zone [{k}]", cv.name), Some("TIER")),
                        )?;
                        b.set_constraint_role(zone_row, crate::model::ConstraintRole::ControlLimit);
                    }
                    if let Some(sp) = cv.setpoint {
                        if cv.wsp > 0.0 && sp.is_finite() {
                            let spe = b.num(sp);
                            let diff = b.sub(ye, spe);
                            let two = b.num(2.0);
                            let sq = b.pow(diff, two);
                            let w = b.num(cv.wsp);
                            let term = b.mul(w, sq);
                            b.objective(
                                term,
                                Sense::Minimize,
                                origin(format!("{} sp [{k}]", cv.name), Some("WSP")),
                            );
                        }
                    }
                    if cv.cost != 0.0 {
                        let w = b.num(cv.cost);
                        let term = b.mul(w, ye);
                        b.objective(
                            term,
                            Sense::Minimize,
                            origin(format!("{} cost [{k}]", cv.name), Some("COST")),
                        );
                    }
                }
                cv_ys.push(yv);
            }
            y_vars.push(cv_ys);
        }

        Ok(DmcModel {
            model: b.finish(),
            move_steps,
            eval_steps,
            du_vars,
            u_vars,
            y_vars,
        })
    }
}

/// Closed-loop receding-horizon DMC state tracker (open-loop free-response shift + IMC output
/// disturbance bias update).
#[derive(Clone, Debug)]
pub struct DmcState {
    /// Prediction horizon `P`.
    pub prediction_horizon: usize,
    /// Open-loop free response per CV (length `P`).
    pub free_response: Vec<Vec<f64>>,
    /// Current constant output disturbance bias per CV.
    pub bias: Vec<f64>,
    /// Current implemented MV values.
    pub mvs: Vec<f64>,
    /// Step-response coefficients `step_response[cv][mv][lag]`.
    pub step_response: Vec<Vec<Vec<f64>>>,
}

impl DmcState {
    /// Initialize from steady-state plant values `(y0, u0)` and step-response matrix.
    pub fn new(
        prediction_horizon: usize,
        y0: &[f64],
        u0: &[f64],
        step_response: Vec<Vec<Vec<f64>>>,
    ) -> Self {
        Self {
            prediction_horizon,
            free_response: y0.iter().map(|&y| vec![y; prediction_horizon]).collect(),
            bias: vec![0.0; y0.len()],
            mvs: u0.to_vec(),
            step_response,
        }
    }

    /// Advance the open-loop free response by one sample after implementing `delta_u` and update
    /// output disturbance biases from plant measurements `y_meas` with filter gain `fstatus` in
    /// `[0, 1]` (`1.0` = pure DMC deadbeat bias, `0 < fstatus < 1` = exponential IMC noise filter).
    pub fn step(&mut self, delta_u: &[f64], y_meas: &[f64], fstatus: f64) {
        let p = self.prediction_horizon;
        let alpha = fstatus.clamp(0.0, 1.0);
        for (j, &du) in delta_u.iter().enumerate() {
            self.mvs[j] += du;
        }
        for (i, free) in self.free_response.iter_mut().enumerate() {
            // 1. Add the effect of the implemented move Δu(0) across steps 1..=P.
            for k in 1..=p {
                let mut add = 0.0;
                for (j, &du) in delta_u.iter().enumerate() {
                    add += step_coeff(&self.step_response[i][j], k) * du;
                }
                free[k - 1] += add;
            }
            // 2. Compare 1-step-ahead model prediction against plant measurement to update bias.
            let y_model_now = free[0];
            let err = y_meas[i] - y_model_now;
            self.bias[i] = alpha * err + (1.0 - alpha) * self.bias[i];
            // 3. Shift free response left by 1 step (holding final steady-state value at step P).
            for k in 0..p.saturating_sub(1) {
                free[k] = free[k + 1];
            }
        }
    }

    /// Copy the current `free_response`, `bias`, and `mvs` into a [`DmcSpec`] for the next cycle.
    pub fn apply_to(&self, spec: &mut DmcSpec) {
        for (j, mv) in spec.mvs.iter_mut().enumerate() {
            mv.current = self.mvs[j];
        }
        for (i, cv) in spec.cvs.iter_mut().enumerate() {
            cv.free_response = self.free_response[i].clone();
            cv.bias = self.bias[i];
        }
    }
}

/// Generate discrete finite step-response coefficients `S[0..horizon]` (`S[k-1] = S_k`) for a
/// First-Order Plus Dead-Time (FOPDT) transfer function `G(s) = gain * exp(-dead_time * s) / (tau * s + 1)`
/// sampled at period `dt`.
pub fn fopdt_step_response(
    gain: f64,
    tau: f64,
    dead_time: f64,
    dt: f64,
    horizon: usize,
) -> Vec<f64> {
    (1..=horizon)
        .map(|k| {
            let t = k as f64 * dt - dead_time;
            if t <= 0.0 {
                0.0
            } else if tau <= 0.0 {
                gain
            } else {
                gain * (1.0 - (-t / tau).exp())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CompiledModel;

    #[test]
    fn fopdt_step_response_respects_dead_time_and_gain() {
        let s = fopdt_step_response(2.0, 5.0, 2.0, 1.0, 20);
        assert_eq!(s[0], 0.0);
        assert_eq!(s[1], 0.0);
        assert!(s[2] > 0.0);
        assert!((s[19] - 2.0 * (1.0 - (-18.0f64 / 5.0).exp())).abs() < 1e-12);
    }

    #[test]
    fn dmc_builder_creates_compact_model_with_move_blocking_and_tiers() {
        let s11 = fopdt_step_response(1.5, 4.0, 0.0, 1.0, 20);
        let s12 = fopdt_step_response(-0.5, 6.0, 1.0, 1.0, 20);
        let s21 = fopdt_step_response(0.4, 5.0, 0.0, 1.0, 20);
        let s22 = fopdt_step_response(1.2, 3.0, 0.0, 1.0, 20);

        let mut mv1 = DmcMv::new("reflux", 1.0);
        mv1.lower = 0.0;
        mv1.upper = 5.0;
        mv1.dmax_up = 0.5;
        mv1.dmax_down = 0.5;
        mv1.target = Some(1.0);
        mv1.target_weight = 0.05;

        let mut mv2 = DmcMv::new("steam", 2.0);
        mv2.lower = 0.0;
        mv2.upper = 5.0;
        mv2.dmax_up = 0.5;
        mv2.dmax_down = 0.5;

        let mut cv1 = DmcCv::new("pressure", 10.0, 20);
        cv1.lower = 8.0;
        cv1.upper = 12.0;
        cv1.tier = 1;

        let mut cv2 = DmcCv::new("purity", 0.95, 20);
        cv2.lower = 0.96;
        cv2.upper = 1.0;
        cv2.tier = 2;

        let spec = DmcSpec {
            prediction_horizon: 20,
            control_horizon: 6,
            move_blocks: vec![1, 1, 2, 4, 12],
            coincidence_points: vec![1, 2, 3, 5, 8, 12, 16, 20],
            mvs: vec![mv1, mv2],
            cvs: vec![cv1, cv2],
            step_response: vec![vec![s11, s12], vec![s21, s22]],
        };
        let dmc = spec.build().unwrap();
        assert_eq!(dmc.move_steps, vec![1, 2, 3, 5, 9]);
        assert_eq!(dmc.eval_steps.len(), 8);
        assert!(dmc.model.has_tiered_constraints());
        // Compiles cleanly with zero errors.
        let compiled = CompiledModel::new(dmc.model).unwrap();
        assert!(compiled.tape_len() > 0);
    }
}
