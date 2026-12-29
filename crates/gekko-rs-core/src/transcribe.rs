//! Simultaneous transcription of a dynamic model by orthogonal collocation on finite elements
//! (spec §9.2). Spec, assumptions and validation: `docs/numerical/collocation.md`.
//!
//! A dynamic [`Model`] (time derivatives as [`Node::Deriv`], values as [`Values::Trajectory`] or
//! scalars) and a time grid `t_0 < … < t_N` become one static [`Model`] that the steady-state
//! pipeline (compiler, derivatives, NLP solver) handles unchanged.
//!
//! The scheme is the one GEKKO documents for `NODES = n` (contracts A-7; the GEKKO
//! example `hw_collocation.py` derives it): each interval `[t_{k-1}, t_k]` of length `h_k` holds
//! the Gauss–Lobatto points `τ_0 = 0 < τ_1 < … < τ_{n-1} = 1`. Every variable gets a copy at
//! `τ_1 … τ_{n-1}` (the last one is the grid point `t_k`), every differential variable also gets a
//! derivative copy there, and
//!
//! ```text
//! x(τ_j) − x(τ_0) = h_k Σ_l NC[j][l] ẋ(τ_l),   j, l = 1 … n−1
//! ```
//!
//! ties them together, where `x(τ_0)` is the value at the previous grid point. `NC` comes from the
//! degree-`n−1` polynomial through `x(τ_0)` whose derivative matches `ẋ` at `τ_1 … τ_{n−1}`.
//! `n = 2` is the implicit Euler method. The model equations hold at every `τ_j`, `j ≥ 1`; they
//! are not imposed at `t_0`, where every variable keeps its given value (differential states:
//! fixed initial condition, A-4; algebraic variables: A-15). A parameter is held: at the interior
//! nodes of interval `k` it keeps its value from `t_{k−1}`, and at the node `t_k` it takes its
//! value at `t_k` (A-15).
//!
//! References: L. T. Biegler, *Nonlinear Programming*, SIAM 2010, §10.2 (collocation on finite
//! elements); Gauss–Lobatto points: Abramowitz & Stegun 25.4.32.

use crate::builder::{origin, ModelBuilder};
use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::expr::Node;
use crate::ids::{EquationId, ExprId, IntermediateId, ParameterId, VariableId};
use crate::model::{
    Control, DecisionKind, EstimateSpec, HorizonPoint, Model, ParameterRole, Pin, PinTarget, Sense,
    Values, VariableKind,
};

/// Smallest and largest supported `NODES` (GEKKO's documented range).
pub const NODES_RANGE: (usize, usize) = (2, 6);

/// Gauss–Lobatto points on `[0, 1]` for `nodes` points, including both ends (closed forms, as
/// tabulated in GEKKO's `hw_collocation.py` and A&S 25.4.32).
pub fn lobatto_points(nodes: usize) -> Option<Vec<f64>> {
    let s = f64::sqrt;
    let inner: Vec<f64> = match nodes {
        2 => vec![],
        3 => vec![0.5],
        4 => vec![0.5 - s(5.0) / 10.0, 0.5 + s(5.0) / 10.0],
        5 => vec![0.5 - s(21.0) / 14.0, 0.5, 0.5 + s(21.0) / 14.0],
        6 => {
            let a = s((7.0 + 2.0 * s(7.0)) / 21.0) / 2.0;
            let b = s((7.0 - 2.0 * s(7.0)) / 21.0) / 2.0;
            vec![0.5 - a, 0.5 - b, 0.5 + b, 0.5 + a]
        }
        _ => return None,
    };
    let mut p = vec![0.0];
    p.extend(inner);
    p.push(1.0);
    Some(p)
}

/// Time coordinates of every collocation node in the order of [`Transcription::nodes`]:
/// `t_0`, then for each interval `[t_{k-1}, t_k]` its interior Gauss–Lobatto points followed by
/// `t_k` (`1 + N (nodes - 1)` entries; equals `time` when `nodes == 2` or `time.len() <= 1`).
pub fn collocation_time(time: &[f64], nodes: usize) -> Option<Vec<f64>> {
    let tau = lobatto_points(nodes)?;
    if time.is_empty() {
        return Some(Vec::new());
    }
    let m = tau.len() - 1;
    let mut out = Vec::with_capacity(1 + (time.len() - 1) * m);
    out.push(time[0]);
    for w in time.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        let h = t1 - t0;
        for &tj in &tau[1..m] {
            out.push(t0 + h * tj);
        }
        out.push(t1);
    }
    Some(out)
}

/// Split a transcribed variable or constraint label ending in `[k]` or `[k.j]` into
/// `(prefix, k, subnode_suffix)` (e.g. `"x[2.1]"` -> `("x", 2, ".1")`,
/// `"equation 1 [3]"` -> `("equation 1 ", 3, "")`).
pub fn split_horizon_tag(label: &str) -> Option<(&str, usize, &str)> {
    let body = label.strip_suffix(']')?;
    let open = body.rfind('[')?;
    let prefix = &body[..open];
    let inner = &body[open + 1..];
    if let Some((ks, sub)) = inner.split_once('.') {
        let k = ks.parse::<usize>().ok()?;
        let suffix = &body[open + 1 + ks.len()..];
        if sub.is_empty() || !sub.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some((prefix, k, suffix))
    } else {
        let k = inner.parse::<usize>().ok()?;
        Some((prefix, k, ""))
    }
}

/// Shift a vector of transcribed values (primal or dual) by `shift` intervals toward `t_0`
/// using the `[k]` / `[k.j]` horizon tags in `names`, clamping at `max_step` on the tail.
///
/// Entries without a horizon tag (steady-state variables/constraints or global FVs) are kept in
/// place. Returns `None` if `names.len() != prev_values.len()`.
pub fn shift_horizon_vector(
    names: &[String],
    prev_values: &[f64],
    shift: usize,
    max_step: usize,
) -> Option<Vec<f64>> {
    if names.len() != prev_values.len() {
        return None;
    }
    if shift == 0 || max_step == 0 {
        return Some(prev_values.to_vec());
    }
    let mut by_name: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::with_capacity(names.len());
    for (i, n) in names.iter().enumerate() {
        by_name.insert(n.as_str(), i);
    }
    let mut out = Vec::with_capacity(prev_values.len());
    let mut scratch = String::new();
    for (i, name) in names.iter().enumerate() {
        if let Some((prefix, k, suffix)) = split_horizon_tag(name) {
            let src_k = if k == 0 { 0 } else { (k + shift).min(max_step) };
            scratch.clear();
            use std::fmt::Write;
            let _ = write!(&mut scratch, "{prefix}[{src_k}{suffix}]");
            if let Some(&src_idx) = by_name.get(scratch.as_str()) {
                out.push(prev_values[src_idx]);
                continue;
            }
        }
        out.push(prev_values[i]);
    }
    Some(out)
}

/// Shift a per-entity collocation trajectory (length `1 + N * (nodes - 1)`) by `shift` intervals
/// toward `t_0`, keeping `t_0` at `new_t0` and repeating the final grid value on the tail.
pub fn shift_collocation_nodes(prev: &[f64], shift: usize, nodes: usize, new_t0: f64) -> Vec<f64> {
    if prev.is_empty() {
        return Vec::new();
    }
    let m = nodes.max(2) - 1;
    let off = shift.saturating_mul(m);
    let last = *prev.last().unwrap_or(&new_t0);
    let mut out = Vec::with_capacity(prev.len());
    out.push(new_t0);
    for i in 1..prev.len() {
        let src = i.saturating_add(off);
        out.push(if src < prev.len() { prev[src] } else { last });
    }
    out
}

/// Shift a per-entity derivative trajectory (length `N * (nodes - 1)`, nodes after `t_0`) by
/// `shift` intervals toward `t_0`, setting newly appended tail intervals to `0.0`.
pub fn shift_collocation_derivatives(prev: &[f64], shift: usize, nodes: usize) -> Vec<f64> {
    if prev.is_empty() {
        return Vec::new();
    }
    let m = nodes.max(2) - 1;
    let off = shift.saturating_mul(m);
    (0..prev.len())
        .map(|i| {
            let src = i.saturating_add(off);
            if src < prev.len() {
                prev[src]
            } else {
                0.0
            }
        })
        .collect()
}

/// Where a value with MV_TYPE = 1 is interpolated inside an interval: the Gauss–Lobatto points
/// rounded to three decimals (0.276 and 0.724 for `NODES = 4`), not the exact points the
/// collocation matrix uses (A-49; checked with
/// `Σ u^p` objectives over a fixed ramp: the sums equal those of the rounded points to 1e-5 and
/// differ from the exact points by 3.6e-4 at `NODES = 4`).
pub fn mv_type_points(nodes: usize) -> Option<Vec<f64>> {
    Some(
        lobatto_points(nodes)?
            .into_iter()
            .map(|t| (t * 1000.0).round() / 1000.0)
            .collect(),
    )
}

/// The `(nodes−1) × (nodes−1)` collocation matrix `NC` on the unit interval: with
/// `x(τ) = x_0 + Σ_{k=1}^{n−1} a_k τ^k`, `x(τ_j) − x_0 = Σ_l NC[j][l] x'(τ_l)` for
/// `j, l = 1 … n−1`. Computed as `X D⁻¹` with `X_jk = τ_j^k`, `D_jk = k τ_j^{k−1}`.
#[allow(clippy::needless_range_loop)] // dense elimination on a ≤ 5×5 matrix reads clearer indexed
pub fn collocation_matrix(nodes: usize) -> Option<Vec<Vec<f64>>> {
    let tau = lobatto_points(nodes)?;
    let t = &tau[1..];
    let m = t.len();
    let x: Vec<Vec<f64>> = t
        .iter()
        .map(|&tj| (1..=m).map(|k| tj.powi(k as i32)).collect())
        .collect();
    let d: Vec<Vec<f64>> = t
        .iter()
        .map(|&tj| (1..=m).map(|k| k as f64 * tj.powi(k as i32 - 1)).collect())
        .collect();
    // NC = X D⁻¹  ⇔  Dᵀ NCᵀ = Xᵀ: solve column by column with Gaussian elimination.
    let mut nc = vec![vec![0.0; m]; m];
    for (j, xrow) in x.iter().enumerate() {
        // Row j of NC solves NC_j · D = X_j, i.e. Dᵀ NC_jᵀ = X_jᵀ.
        let mut a: Vec<Vec<f64>> = (0..m).map(|r| (0..m).map(|c| d[c][r]).collect()).collect();
        let mut b = xrow.clone();
        for col in 0..m {
            let piv = (col..m)
                .max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))
                .expect("non-empty");
            a.swap(col, piv);
            b.swap(col, piv);
            for r in col + 1..m {
                let f = a[r][col] / a[col][col];
                for c in col..m {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
        for col in (0..m).rev() {
            let s: f64 = (col + 1..m).map(|c| a[col][c] * nc[j][c]).sum();
            nc[j][col] = (b[col] - s) / a[col][col];
        }
    }
    Some(nc)
}

/// Where each original entity went in the transcribed model.
#[derive(Clone, Debug)]
pub struct Transcription {
    /// The static model.
    pub model: Model,
    /// For every original variable, its static variable at each grid point `t_0 … t_N`.
    pub variables: Vec<Vec<VariableId>>,
    /// For every original variable, its static variable at every collocation node in time order:
    /// `t_0`, then for each interval its interior nodes and its end point (`1 + N (NODES − 1)`
    /// entries; the same as `variables` for NODES = 2 and for estimation over data rows).
    pub nodes: Vec<Vec<VariableId>>,
    /// For every original parameter, its static parameter at each grid point `t_0 … t_N`.
    pub parameters: Vec<Vec<ParameterId>>,
    /// For every original intermediate, its static intermediate at each grid point.
    pub intermediates: Vec<Vec<IntermediateId>>,
    /// For every original parameter that is a decision ([`ParameterRole::Decision`]), the static
    /// variable that holds its value at each grid point (`None` for fixed parameters). Its entry
    /// in `parameters` is then unused by the equations.
    pub decisions: Vec<Option<Vec<VariableId>>>,
    /// For every controlled variable (in the order of [`Model::controls`]), its reference
    /// trajectories `[sp, sphi, splo]` at each grid point `t_0 … t_N`, in the biased units of
    /// the objective (`y + bias`). A cycle with TIME_SHIFT = s continues them from their values
    /// at `t_s` (TR_INIT = 1, A-28). Empty for estimation over data rows.
    pub references: Vec<[Vec<f64>; 3]>,
    /// For every original variable, the static variable of its time derivative at every
    /// collocation node after `t_0`, in time order (empty for algebraic variables and for
    /// estimation over data rows). Shooting (docs/numerical/shooting.md §5) computes them.
    pub derivatives: Vec<Vec<VariableId>>,
    /// The rows that discretize the model: collocation rows and the copies of the model's
    /// equality equations at every node after `t_0`. Shooting replaces them by integration;
    /// every other row (inequalities, objective terms, move limits, …) stays.
    pub dae_rows: Vec<crate::ids::EquationId>,
    /// Remarks about the transcription that do not change its meaning, such as a tie between
    /// two copies that are one and the same variable, dropped because its row would be
    /// identically zero (docs/numerical/shooting-pins.md §3.3).
    pub notes: Vec<String>,
}

/// A parameter leaf at one node: a fixed value or a decision variable.
#[derive(Clone, Copy)]
pub(crate) enum ParamLeaf {
    Fixed(ParameterId),
    Decision(VariableId),
    /// `(1 − w) · a + w · b`: a decision interpolated linearly inside an interval (MV_TYPE = 1).
    Linear(VariableId, VariableId, f64),
    /// `(1 − w) · a + w · b`: a given trajectory interpolated linearly inside an interval
    /// (MV_TYPE = 1 on an MV the solver does not choose, A-49).
    FixedLinear(ParameterId, ParameterId, f64),
}

fn invalid(msg: impl Into<String>) -> ModelError {
    Diagnostic::new(ErrorKind::InvalidModel, msg).into()
}

fn value_at(v: &Values, k: usize, n_points: usize, what: &str) -> Result<f64, ModelError> {
    match v {
        Values::Scalar(x) => Ok(*x),
        Values::Trajectory(xs) if xs.len() == n_points => Ok(xs[k]),
        Values::Trajectory(xs) => Err(invalid(format!(
            "{what} has {} values but the time grid has {n_points} points",
            xs.len()
        ))),
    }
}

/// Substitution context: what `Var`, `Deriv` and `Param` leaves become at one node.
pub(crate) struct Leaves<'a> {
    pub(crate) var: &'a [VariableId],
    pub(crate) deriv: &'a [Option<VariableId>],
    pub(crate) param: &'a [ParamLeaf],
}

/// Rebuild every node of `src` marked in `keep` with the leaves of `ctx`.
pub(crate) fn map_nodes(
    src: &Model,
    keep: &[bool],
    ctx: &Leaves<'_>,
    b: &mut ModelBuilder,
) -> Result<Vec<Option<ExprId>>, ModelError> {
    let nodes = src.exprs.nodes();
    let mut out: Vec<Option<ExprId>> = vec![None; nodes.len()];
    let get = |out: &[Option<ExprId>], e: ExprId| out[e.index()].expect("child mapped first");
    for (i, node) in nodes.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        out[i] = Some(match *node {
            Node::Const(c) => b.num(c),
            Node::Var(v) => b.var(ctx.var[v.index()]),
            Node::Param(p) => match ctx.param[p.index()] {
                ParamLeaf::Fixed(q) => b.param(q),
                ParamLeaf::Decision(v) => b.var(v),
                ParamLeaf::Linear(a, c, w) => {
                    let (va, vc) = (b.var(a), b.var(c));
                    let wa = b.num(1.0 - w);
                    let wc = b.num(w);
                    let ta = b.mul(wa, va);
                    let tc = b.mul(wc, vc);
                    b.add(ta, tc)
                }
                ParamLeaf::FixedLinear(a, c, w) => {
                    let (pa, pc) = (b.param(a), b.param(c));
                    let wa = b.num(1.0 - w);
                    let wc = b.num(w);
                    let ta = b.mul(wa, pa);
                    let tc = b.mul(wc, pc);
                    b.add(ta, tc)
                }
            },
            Node::Deriv(v) => match ctx.deriv[v.index()] {
                Some(d) => b.var(d),
                None => {
                    return Err(invalid(format!(
                        "no derivative available for '{}'",
                        src.variables[v].name
                    )))
                }
            },
            Node::Unary(_, a) => {
                let a = get(&out, a);
                b.neg(a)
            }
            Node::Binary(op, x, y) => {
                let (x, y) = (get(&out, x), get(&out, y));
                b.binary(op, x, y)
            }
            Node::Call(f, a) => {
                let a = get(&out, a);
                b.call(f, a)
            }
            // Tables keep their ids: every transcribed model copies `src.tables` in order.
            Node::Table1(t, a) => {
                let a = get(&out, a);
                b.table1(t, a)
            }
            Node::Table2(t, x, y) => {
                let (x, y) = (get(&out, x), get(&out, y));
                b.table2(t, x, y)
            }
        });
    }
    Ok(out)
}

/// Transcribe `src` on the grid `time` with `nodes` collocation points per interval.
pub fn transcribe(src: &Model, time: &[f64], nodes: usize) -> Result<Transcription, ModelError> {
    if let Some(r) = src.row_sums.first() {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            "a sum over data rows (vsum) has no meaning on a time horizon",
        )
        .entity(r.origin.label.clone())
        .feature("obj.vsum")
        .into());
    }
    if let (Some(r), true) = (src.recurrences.first(), nodes != 2) {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            format!("a discrete-time ARX model (arx) needs NODES=2, got NODES={nodes}"),
        )
        .entity(r.origin.label.clone())
        .feature("obj.arx")
        .into());
    }
    let nc = collocation_matrix(nodes).ok_or_else(|| {
        Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            format!(
                "NODES={nodes} is outside the supported range {}..={}",
                NODES_RANGE.0, NODES_RANGE.1
            ),
        )
        .feature("option.nodes")
    })?;
    let np = time.len();
    if np < 2 {
        return Err(invalid(
            "a dynamic model needs a time grid with at least 2 points",
        ));
    }
    if time.iter().any(|t| !t.is_finite()) || time.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "the time grid must be finite and strictly increasing",
        ));
    }
    let m = nodes - 1; // nodes per interval after t_{k-1}
    let mut b = ModelBuilder::new();
    for t in &src.tables {
        b.add_table(t.clone());
    }

    // ---- parameters: one copy per grid point ------------------------------------------------
    let mut params: Vec<Vec<ParameterId>> = Vec::new();
    for p in src.parameters.values() {
        let lo = p.lower.is_finite().then_some(p.lower);
        let hi = p.upper.is_finite().then_some(p.upper);
        let mut ids = Vec::with_capacity(np);
        for k in 0..np {
            let v = value_at(&p.values, k, np, &format!("parameter '{}'", p.name))?;
            ids.push(b.parameter(format!("{}[{k}]", p.name), v, lo, hi));
        }
        params.push(ids);
    }

    // ---- decisions (dynamic optimization): grid variables for chosen parameters --------------
    let mut decisions: Vec<Option<Vec<VariableId>>> = Vec::with_capacity(params.len());
    for p in src.parameters.values() {
        let ParameterRole::Decision(spec) = p.role else {
            decisions.push(None);
            continue;
        };
        let lo = p.lower.is_finite().then_some(p.lower);
        let hi = p.upper.is_finite().then_some(p.upper);
        let what = format!("parameter '{}'", p.name);
        let v0 = value_at(&p.values, 0, np, &what)?;
        let ids = match spec.kind {
            DecisionKind::Constant => vec![b.variable(p.name.clone(), v0, lo, hi); np],
            DecisionKind::Piecewise => {
                // u at t_0 is the current value (fixed).
                // Blocking priority: explicit non-uniform `move_blocks`, else uniform `step`
                // bounded by optional `control_horizon` M (classic DMC: hold u_M for k > M).
                let mut ids = vec![b.variable(format!("{}[0]", p.name), v0, Some(v0), Some(v0))];
                if !p.move_blocks.is_empty() {
                    let mut move_steps = vec![false; np];
                    let mut cur = 1usize;
                    for &len in &p.move_blocks {
                        let len = len.max(1);
                        if cur < np {
                            move_steps[cur] = true;
                        }
                        cur = cur.saturating_add(len);
                    }
                    let max_step = spec
                        .control_horizon
                        .map(|m| m.max(1).min(np - 1))
                        .unwrap_or(np - 1);
                    for k in 1..np {
                        if k == 1 || (k <= max_step && move_steps[k]) {
                            let vk = value_at(&p.values, k, np, &what)?;
                            ids.push(b.variable(format!("{}[{k}]", p.name), vk, lo, hi));
                        } else {
                            ids.push(ids[k - 1]);
                        }
                    }
                } else {
                    let step = spec.step.max(1);
                    let max_step = spec
                        .control_horizon
                        .map(|m| m.max(1).min(np - 1))
                        .unwrap_or(np - 1);
                    for k in 1..np {
                        if k <= max_step && (k - 1) % step == 0 {
                            let vk = value_at(&p.values, k, np, &what)?;
                            ids.push(b.variable(format!("{}[{k}]", p.name), vk, lo, hi));
                        } else {
                            ids.push(ids[k - 1]);
                        }
                    }
                }
                ids
            }
        };
        // Move limits and move penalty between distinct values (the first move is from the
        // current value v0: for a Constant decision, the change from its given value).
        let moves: Vec<(usize, VariableId, Option<VariableId>)> = match spec.kind {
            DecisionKind::Constant => vec![(1, ids[0], None)],
            DecisionKind::Piecewise => (1..np)
                .filter(|&k| ids[k] != ids[k - 1])
                .map(|k| (k, ids[k], Some(ids[k - 1])))
                .collect(),
        };
        for (k, cur, prev) in moves {
            let a = b.var(cur);
            let prev_e = match prev {
                Some(v) => b.var(v),
                None => b.num(v0),
            };
            let delta = b.sub(a, prev_e);
            let label = format!("{} move [{k}]", p.name);
            // GEKKO limits the move at step k to DMAX · h_k / h_1 (non-uniform grids;
            // gekko 1.3.3 executable on non-uniform grids; review N-03, contracts A-18): DMAX is
            // a rate per first-step length. On a uniform grid the factor is 1.
            let scale = (time[k] - time[k - 1]) / (time[1] - time[0]);
            let (max_up, max_down) = (spec.max_up * scale, spec.max_down * scale);
            if max_up.is_finite() || max_down.is_finite() {
                let row = b.constrain(
                    delta,
                    -max_down,
                    max_up,
                    origin(format!("{label} limit"), Some("DMAX")),
                )?;
                b.set_constraint_role(row, crate::model::ConstraintRole::MoveLimit);
            }
            if spec.move_cost != 0.0 {
                let w = b.num(spec.move_cost * (1.0 + spec.move_cost_slope * (k as f64 - 1.0)));
                let term = if spec.move_norm == 2 {
                    let two = b.num(2.0);
                    let sq = b.pow(delta, two);
                    b.mul(w, sq)
                } else {
                    // |Δ| through slacks: s⁺ ≥ Δ, s⁻ ≥ −Δ, s± ≥ 0, minimize w (s⁺ + s⁻).
                    // A move never exceeds the decision's range or DMAX, so neither does its
                    // optimal slack; the bound keeps a lightly weighted slack from drifting while
                    // the barrier parameter is large (Energy_Dispatch.ipynb #42627d).
                    let cap = (p.upper - p.lower)
                        .min(max_up.max(max_down))
                        .is_finite()
                        .then(|| (p.upper - p.lower).min(max_up.max(max_down)));
                    let up = b.variable(format!("{}+[{k}]", p.name), 0.0, Some(0.0), cap);
                    let dn = b.variable(format!("{}-[{k}]", p.name), 0.0, Some(0.0), cap);
                    let (ue, de) = (b.var(up), b.var(dn));
                    let c1 = b.sub(ue, delta);
                    b.constrain(
                        c1,
                        0.0,
                        f64::INFINITY,
                        origin(format!("{label} slack+"), Some("DCOST")),
                    )?;
                    let c2 = b.add(de, delta);
                    b.constrain(
                        c2,
                        0.0,
                        f64::INFINITY,
                        origin(format!("{label} slack-"), Some("DCOST")),
                    )?;
                    let sum = b.add(ue, de);
                    b.mul(w, sum)
                };
                b.objective(
                    term,
                    Sense::Minimize,
                    origin(format!("{label} cost"), Some("DCOST")),
                );
            }
        }
        if spec.cost != 0.0 {
            for (k, &id) in ids.iter().enumerate().skip(1) {
                let w = b.num(spec.cost);
                let u = b.var(id);
                let term = b.mul(w, u);
                b.objective(
                    term,
                    Sense::Minimize,
                    origin(format!("{} cost [{k}]", p.name), Some("COST")),
                );
            }
        }
        if let Some(target) = spec.target {
            if spec.target_weight > 0.0 && target.is_finite() {
                for (k, &id) in ids.iter().enumerate().skip(1) {
                    let u = b.var(id);
                    let tr = b.num(target);
                    let diff = b.sub(u, tr);
                    let two = b.num(2.0);
                    let sq = b.pow(diff, two);
                    let w = b.num(spec.target_weight);
                    let term = b.mul(w, sq);
                    b.objective(
                        term,
                        Sense::Minimize,
                        origin(format!("{} irv [{k}]", p.name), Some("IRV")),
                    );
                }
            }
        }
        decisions.push(Some(ids));
    }

    // ---- variables: t_0 copy (fixed), then (k, j) copies -------------------------------------
    // node_var[v][k][j]: k = 1..N (index k-1), j = 0..m-1 (τ_{j+1}).
    let nv = src.variables.len();
    let mut at_grid: Vec<Vec<VariableId>> = vec![Vec::with_capacity(np); nv];
    let mut node_var: Vec<Vec<Vec<VariableId>>> = vec![Vec::new(); nv];
    let mut node_der: Vec<Vec<Vec<Option<VariableId>>>> = vec![Vec::new(); nv];
    let tau_lob = lobatto_points(nodes).expect("checked by collocation_matrix");
    for (i, (_, v)) in src.variables.iter().enumerate() {
        let lo = v.lower.is_finite().then_some(v.lower);
        let hi = v.upper.is_finite().then_some(v.upper);
        let what = format!("variable '{}'", v.name);
        let v0 = value_at(&v.initial, 0, np, &what)?;
        at_grid[i].push(b.variable(format!("{}[0]", v.name), v0, Some(v0), Some(v0)));
        for k in 1..np {
            let h = time[k] - time[k - 1];
            let vk = value_at(&v.initial, k, np, &what)?;
            let vprev = value_at(&v.initial, k - 1, np, &what)?;
            let mut xs = Vec::with_capacity(m);
            let mut ds = Vec::with_capacity(m);
            for j in 0..m {
                let (name, init_val) = if j + 1 == m {
                    (format!("{}[{k}]", v.name), vk)
                } else {
                    let interp = vprev + tau_lob[j + 1] * (vk - vprev);
                    let interp = lo.map_or(interp, |l| interp.max(l));
                    let interp = hi.map_or(interp, |u| interp.min(u));
                    (format!("{}[{k}.{}]", v.name, j + 1), interp)
                };
                xs.push(b.variable(name, init_val, lo, hi));
                ds.push((v.kind == VariableKind::Differential).then(|| {
                    b.variable(
                        format!("${}[{k}.{}]", v.name, j + 1),
                        (vk - vprev) / h,
                        None,
                        None,
                    )
                }));
            }
            at_grid[i].push(xs[m - 1]);
            node_var[i].push(xs);
            node_der[i].push(ds);
        }
    }

    // ---- pins: values fixed, freed or tied at points of the horizon (A-20) -------------------
    let copies = Copies {
        src,
        at_grid: &at_grid,
        node_var: &node_var,
        params: &params,
        decisions: &decisions,
        np,
        m,
    };
    let mut notes = Vec::new();
    for pin in &src.pins {
        if let Some(note) = apply_pin(&mut b, &copies, pin)? {
            notes.push(note);
        }
    }

    // ---- collocation equations ---------------------------------------------------------------
    let mut dae_rows = Vec::new();
    for (i, (_, v)) in src.variables.iter().enumerate() {
        if v.kind != VariableKind::Differential {
            continue;
        }
        for k in 1..np {
            let h = time[k] - time[k - 1];
            let x0 = b.var(at_grid[i][k - 1]);
            for j in 0..m {
                let mut rhs = b.num(0.0);
                for (l, c) in nc[j].iter().enumerate() {
                    let d = node_der[i][k - 1][l].expect("differential");
                    let dv = b.var(d);
                    let coef = b.num(h * c);
                    let term = b.mul(coef, dv);
                    rhs = b.add(rhs, term);
                }
                let xj = b.var(node_var[i][k - 1][j]);
                let lhs = b.sub(xj, x0);
                let row = b.equal(
                    lhs,
                    rhs,
                    origin(
                        format!("collocation {}[{k}.{}]", v.name, j + 1),
                        Some(&format!("NODES={nodes}")),
                    ),
                );
                b.set_constraint_role(row, crate::model::ConstraintRole::Collocation);
                dae_rows.push(row);
            }
        }
    }

    // Identify which source expressions contain a time derivative (`Node::Deriv`) so transcribed
    // ODE equalities can be tagged as `ConstraintRole::Dynamics`.
    let mut has_deriv = vec![false; src.exprs.len()];
    for (i, node) in src.exprs.nodes().iter().enumerate() {
        has_deriv[i] = match *node {
            Node::Deriv(_) => true,
            Node::Const(_) | Node::Var(_) | Node::Param(_) => false,
            Node::Unary(_, a) | Node::Call(_, a) | Node::Table1(_, a) => has_deriv[a.index()],
            Node::Binary(_, a, c) | Node::Table2(_, a, c) => {
                has_deriv[a.index()] || has_deriv[c.index()]
            }
        };
    }

    // ---- model equations, objectives and intermediates at each node --------------------------
    let roots: Vec<ExprId> = src
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(src.objectives.values().map(|o| o.expr))
        .chain(src.intermediates.values().map(|it| it.expr))
        .collect();
    let keep = src.exprs.reachable(&roots);
    let np_params = src.parameters.len();
    // MV_TYPE = 1: an MV moves linearly between its grid values inside each interval, at the
    // rounded points of `mv_type_points` (A-18, A-49), whether the solver chooses it or not.
    let linear: Vec<bool> = src
        .parameters
        .values()
        .map(|q| q.moves_linearly())
        .collect();
    let taus = mv_type_points(nodes).expect("checked by collocation_matrix");
    let mut inter: Vec<Vec<IntermediateId>> = vec![Vec::with_capacity(np); src.intermediates.len()];
    for k in 0..np {
        let js: Vec<usize> = if k == 0 { vec![0] } else { (0..m).collect() };
        for &j in &js {
            let var: Vec<VariableId> = (0..nv)
                .map(|i| {
                    if k == 0 {
                        at_grid[i][0]
                    } else {
                        node_var[i][k - 1][j]
                    }
                })
                .collect();
            // At t_0 a derivative (only reachable from intermediates) is taken at the first node.
            let deriv: Vec<Option<VariableId>> = (0..nv)
                .map(|i| {
                    node_der[i]
                        .first()
                        .and_then(|d| if k == 0 { d[0] } else { node_der[i][k - 1][j] })
                })
                .collect();
            // Zero-order hold (A-15, exam_2015_2.py): inside interval
            // k a parameter keeps its value from t_{k-1}; the node at t_k takes the value at t_k.
            let kp = if k == 0 || j + 1 == m { k } else { k - 1 };
            // A decision is held like a parameter (A-15, A-18 revised): interior nodes of interval k
            // take its value at t_{k-1}, the node t_k its value at t_k. NODES = 3 references
            // (fishing_optimization_test.py, mpc_closedloop.py) match only this way.
            let param: Vec<ParamLeaf> = (0..np_params)
                .map(|p| match &decisions[p] {
                    Some(ids) if linear[p] && k > 0 && j + 1 < m && ids[k] != ids[k - 1] => {
                        ParamLeaf::Linear(ids[k - 1], ids[k], taus[j + 1])
                    }
                    Some(ids) => ParamLeaf::Decision(ids[kp]),
                    None if linear[p] && k > 0 && j + 1 < m => {
                        ParamLeaf::FixedLinear(params[p][k - 1], params[p][k], taus[j + 1])
                    }
                    None => ParamLeaf::Fixed(params[p][kp]),
                })
                .collect();
            let mapped = map_nodes(
                src,
                &keep,
                &Leaves {
                    var: &var,
                    deriv: &deriv,
                    param: &param,
                },
                &mut b,
            )?;
            let at = |e: ExprId| mapped[e.index()].expect("reachable");
            let grid_point = k == 0 || j + 1 == m;
            let tag = if k == 0 || j + 1 == m {
                format!("[{k}]")
            } else {
                format!("[{k}.{}]", j + 1)
            };
            if k > 0 {
                for c in src.constraints.values() {
                    let row = b.constrain(
                        at(c.expr),
                        c.lower,
                        c.upper,
                        origin(
                            format!("{} {tag}", c.origin.label),
                            c.origin.source.as_deref(),
                        ),
                    )?;
                    let role = if c.role == crate::model::ConstraintRole::User
                        && c.is_equality()
                        && has_deriv[c.expr.index()]
                    {
                        crate::model::ConstraintRole::Dynamics
                    } else {
                        c.role
                    };
                    b.set_constraint_role(row, role);
                    if c.is_soft() {
                        b.set_constraint_priority(row, c.priority, c.priority_weight);
                    } else if c.is_equality() {
                        dae_rows.push(row);
                    }
                }
                // A-3 (revised in Phase 6): dynamic objectives are summed over every collocation
                // node after t_0, interior nodes included (exam_2016_2.py, NODES = 3, matches the
                // GEKKO dynamic objective convention).
                for o in src.objectives.values() {
                    b.objective(
                        at(o.expr),
                        o.sense,
                        origin(
                            format!("{} {tag}", o.origin.label),
                            o.origin.source.as_deref(),
                        ),
                    );
                }
            }
            if grid_point {
                for (q, it) in src.intermediates.values().enumerate() {
                    inter[q].push(b.intermediate(format!("{}{tag}", it.name), at(it.expr)));
                }
            }
        }
    }
    // ---- set-point objectives of controlled variables ----------------------------------------
    let mut references = Vec::with_capacity(src.controls.len());
    for c in &src.controls {
        references.push(control_terms(
            &mut b,
            src,
            c,
            &at_grid[c.var.index()],
            &node_var[c.var.index()],
            time,
            &nc,
        )?);
    }
    // ---- discrete-time recurrences on the grid (arx, A-38) -------------------------------------
    for r in &src.recurrences {
        let name = &src.variables[r.output].name;
        for k in 1..np {
            let mut rhs = b.num(r.constant);
            for &(coef, lag, of) in &r.terms {
                if lag == 0 || lag > k {
                    if lag == 0 {
                        return Err(invalid(format!("'{name}': a recurrence lag must be ≥ 1")));
                    }
                    continue; // before t_0: zero
                }
                let at = k - lag;
                let leaf = match of {
                    PinTarget::Variable(v) => b.var(at_grid[v.index()][at]),
                    PinTarget::Parameter(p) => match &decisions[p.index()] {
                        Some(ids) => b.var(ids[at]),
                        None => b.param(params[p.index()][at]),
                    },
                };
                let c = b.num(coef);
                let t = b.mul(c, leaf);
                rhs = b.add(rhs, t);
            }
            let out = b.var(at_grid[r.output.index()][k]);
            b.equal(
                out,
                rhs,
                origin(
                    format!("{} [{k}]", r.origin.label),
                    Some(&format!("{name} recurrence")),
                ),
            );
        }
    }
    for (c, o) in &src.objective_constants {
        let e = b.num(*c);
        b.objective(e, Sense::Minimize, o.clone());
    }
    // ---- measurement objectives (estimation, docs/numerical/estimation.md) ---------------------
    // t_0 is fixed (ICD_CALC = 0), so its error is a constant and is left out (A-24). Given at
    // every collocation node, the terms cover the interior nodes too (A-27).
    let all_nodes: Vec<Vec<VariableId>> = (0..nv)
        .map(|i| {
            std::iter::once(at_grid[i][0])
                .chain(node_var[i].iter().flatten().copied())
                .collect()
        })
        .collect();
    // Complementarity slots at every node after t_0 (the t_0 copy is fixed, so not solved for).
    for c in &src.complementarity {
        for &v in &all_nodes[c.slot.index()][1..] {
            b.complementarity_slot(v, c.origin.clone(), c.elastic);
        }
    }
    let n_nodes = 1 + (np - 1) * m;
    for e in &src.estimates {
        let i = e.var.index();
        let len = e.measurements.len();
        if (len != np && len != n_nodes) || e.prior.len() != len {
            return Err(invalid(format!(
                "'{}' has {len} measurements but the time grid has {np} points \
                 and {n_nodes} collocation nodes",
                src.variables[e.var].name,
            )));
        }
        let points: Vec<Point> = if len == n_nodes {
            (1..n_nodes)
                .map(|p| {
                    let (k, j) = ((p - 1) / m + 1, (p - 1) % m + 1);
                    let tag = if j == m {
                        format!("[{k}]")
                    } else {
                        format!("[{k}.{j}]")
                    };
                    // Interior nodes of step k weigh like grid step k − 1 (A-42).
                    let step = if j == m { k } else { k - 1 };
                    (
                        tag,
                        all_nodes[i][p],
                        e.measurements[p],
                        e.prior[p],
                        slope_index(step, np),
                    )
                })
                .collect()
        } else {
            (1..np)
                .map(|k| {
                    (
                        format!("[{k}]"),
                        at_grid[i][k],
                        e.measurements[k],
                        e.prior[k],
                        slope_index(k, np),
                    )
                })
                .collect()
        };
        estimate_terms(&mut b, &src.variables[e.var].name, e.spec, &points)?;
    }
    let derivatives = node_der
        .iter()
        .map(|d| d.iter().flatten().flatten().copied().collect())
        .collect();
    // Integer entities (ADR-0017): every copy after t_0 (the t_0 copy is fixed).
    for &t in &src.integers {
        let copies: Vec<VariableId> = match t {
            PinTarget::Variable(v) => node_var[v.index()].iter().flatten().copied().collect(),
            PinTarget::Parameter(q) => match &decisions[q.index()] {
                Some(ids) => ids[1..].to_vec(),
                None => Vec::new(),
            },
        };
        for v in copies {
            b.integer(PinTarget::Variable(v));
        }
    }
    Ok(Transcription {
        model: b.finish(),
        variables: at_grid,
        nodes: all_nodes,
        parameters: params,
        intermediates: inter,
        decisions,
        references,
        derivatives,
        dae_rows,
        notes,
    })
}

/// One measurement point: tag, static copy, measurement, prior model value, and the step index
/// that EV_WGT_SLOPE weighs it by (0 for data rows).
type Point = (String, VariableId, f64, f64, f64);

/// Step index of grid step `k` for EV_WGT_SLOPE and CV_WGT_SLOPE on an `np`-point horizon:
/// `min(k, np − 2)`: the last step uses the same weight as the step before it (contracts A-42).
fn slope_index(k: usize, np: usize) -> f64 {
    k.min(np.saturating_sub(2)) as f64
}

/// `w (e⁺ + e⁻)` with `e⁺ ≥ y − (c + half)`, `e⁻ ≥ (c − half) − y`, `e± ≥ 0`: the ℓ₁ distance of
/// `y` from the band `[c − half, c + half]`.
fn l1_term(
    b: &mut ModelBuilder,
    y: ExprId,
    c: f64,
    half: f64,
    w: f64,
    (name, label, source): (&str, &str, &str),
) -> Result<ExprId, ModelError> {
    let up = b.variable(format!("{name}+"), 0.0, Some(0.0), None);
    let dn = b.variable(format!("{name}-"), 0.0, Some(0.0), None);
    let (ue, de) = (b.var(up), b.var(dn));
    let c1 = b.sub(ue, y);
    b.constrain(
        c1,
        -(c + half),
        f64::INFINITY,
        origin(format!("{label} slack+"), Some(source)),
    )?;
    let c2 = b.add(de, y);
    b.constrain(
        c2,
        c - half,
        f64::INFINITY,
        origin(format!("{label} slack-"), Some(source)),
    )?;
    let sum = b.add(ue, de);
    let we = b.num(w);
    Ok(b.mul(we, sum))
}

/// Measurement objective terms of one estimated variable at `points` (docs/numerical/
/// estimation.md, A-24): `norm = 2`: `w (y − ŷ)² + w_m (y − y_p)²`; `norm = 1`: `w` times the ℓ₁
/// distance from the band `ŷ ± gap/2`, plus `w_m |y − y_p|`.
fn estimate_terms(
    b: &mut ModelBuilder,
    name: &str,
    spec: EstimateSpec,
    points: &[Point],
) -> Result<(), ModelError> {
    for (tag, v, ym, yp, step) in points {
        // A point without a measurement (NaN: GEKKO's csv "measurement" placeholder that a
        // first solve drops, A-26) adds no term; its prior came from the same cell.
        if ym.is_nan() {
            continue;
        }
        let label = format!("{name} measurement {tag}");
        let y = b.var(*v);
        // EV_WGT_SLOPE scales both weights at this point without clipping (A-42).
        let scale = 1.0 + spec.slope * step;
        let spec = EstimateSpec {
            weight: spec.weight * scale,
            model_weight: spec.model_weight * scale,
            ..spec
        };
        let mut terms: Vec<(ExprId, &str)> = Vec::new();
        if spec.norm == 2 {
            let sq = |b: &mut ModelBuilder, c: f64, w: f64| {
                let ce = b.num(c);
                let d = b.sub(y, ce);
                let two = b.num(2.0);
                let s = b.pow(d, two);
                let we = b.num(w);
                b.mul(we, s)
            };
            if spec.model_weight != 0.0 && yp == ym {
                terms.push((sq(b, *ym, spec.weight + spec.model_weight), "WMEAS+WMODEL"));
            } else {
                terms.push((sq(b, *ym, spec.weight), "WMEAS"));
                if spec.model_weight != 0.0 && !yp.is_nan() {
                    terms.push((sq(b, *yp, spec.model_weight), "WMODEL"));
                }
            }
        } else {
            let half = 0.5 * spec.gap.max(0.0);
            let t = l1_term(
                b,
                y,
                *ym,
                half,
                spec.weight,
                (&format!("{name}meas{tag}"), &label, "MEAS_GAP"),
            )?;
            terms.push((t, "WMEAS"));
            if spec.model_weight != 0.0 && !yp.is_nan() {
                let mlabel = format!("{name} model {tag}");
                let t = l1_term(
                    b,
                    y,
                    *yp,
                    0.0,
                    spec.model_weight,
                    (&format!("{name}model{tag}"), &mlabel, "WMODEL"),
                )?;
                terms.push((t, "WMODEL"));
            }
        }
        for (t, src) in terms {
            b.objective(t, Sense::Minimize, origin(label.clone(), Some(src)));
        }
    }
    Ok(())
}

/// Estimation over data rows (IMODE 2, model parameter update; docs/numerical/estimation.md).
///
/// The steady-state model `src` is copied once per row: every variable, intermediate, equation
/// and objective term exists in each row, and a parameter takes its row's value. A
/// [`DecisionKind::Constant`] decision (FV) is one variable shared by all rows, with its move
/// limits measured from its given value; a [`DecisionKind::Piecewise`] decision (MV) is one free
/// variable per row. Rows are separate data sets, so moves between rows have no cost (A-24). A
/// measured variable adds its measurement terms in every row. The result uses the
/// [`Transcription`] layout with rows in place of grid points.
pub fn replicate(src: &Model, rows: usize) -> Result<Transcription, ModelError> {
    if rows == 0 {
        return Err(invalid("estimation over data rows needs at least one row"));
    }
    if !src.pins.is_empty() {
        return Err(unsupported_pin(
            "fixing, freeing or tying values at positions needs a time horizon (a dynamic IMODE)"
                .into(),
        ));
    }
    if let Some(r) = src.recurrences.first() {
        return Err(Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            "a discrete-time ARX model (arx) needs a time horizon (a dynamic IMODE)",
        )
        .entity(r.origin.label.clone())
        .feature("obj.arx")
        .into());
    }
    let mut b = ModelBuilder::new();
    for t in &src.tables {
        b.add_table(t.clone());
    }
    let row = |what: &str, v: &Values, k: usize| value_at(v, k, rows, what);
    let mut params: Vec<Vec<ParameterId>> = Vec::new();
    for p in src.parameters.values() {
        let lo = p.lower.is_finite().then_some(p.lower);
        let hi = p.upper.is_finite().then_some(p.upper);
        let mut ids = Vec::with_capacity(rows);
        for k in 0..rows {
            let v = row(&format!("parameter '{}'", p.name), &p.values, k)?;
            ids.push(b.parameter(format!("{}[{k}]", p.name), v, lo, hi));
        }
        params.push(ids);
    }
    let mut decisions: Vec<Option<Vec<VariableId>>> = Vec::with_capacity(params.len());
    for p in src.parameters.values() {
        let ParameterRole::Decision(spec) = p.role else {
            decisions.push(None);
            continue;
        };
        let lo = p.lower.is_finite().then_some(p.lower);
        let hi = p.upper.is_finite().then_some(p.upper);
        let what = format!("parameter '{}'", p.name);
        let v0 = row(&what, &p.values, 0)?;
        let ids = match spec.kind {
            DecisionKind::Constant => {
                let id = b.variable(p.name.clone(), v0, lo, hi);
                if spec.max_up.is_finite() || spec.max_down.is_finite() {
                    let a = b.var(id);
                    let c = b.num(v0);
                    let delta = b.sub(a, c);
                    b.constrain(
                        delta,
                        -spec.max_down,
                        spec.max_up,
                        origin(format!("{} move limit", p.name), Some("DMAX")),
                    )?;
                }
                vec![id; rows]
            }
            DecisionKind::Piecewise => (0..rows)
                .map(|k| {
                    row(&what, &p.values, k)
                        .map(|vk| b.variable(format!("{}[{k}]", p.name), vk, lo, hi))
                })
                .collect::<Result<_, _>>()?,
        };
        if spec.cost != 0.0 {
            let mut seen: Vec<VariableId> = Vec::new();
            for (k, &id) in ids.iter().enumerate() {
                if seen.contains(&id) {
                    continue;
                }
                seen.push(id);
                let w = b.num(spec.cost);
                let u = b.var(id);
                let term = b.mul(w, u);
                b.objective(
                    term,
                    Sense::Minimize,
                    origin(format!("{} cost [{k}]", p.name), Some("COST")),
                );
            }
        }
        decisions.push(Some(ids));
    }
    let nv = src.variables.len();
    let mut vars: Vec<Vec<VariableId>> = vec![Vec::with_capacity(rows); nv];
    for (i, (_, v)) in src.variables.iter().enumerate() {
        let lo = v.lower.is_finite().then_some(v.lower);
        let hi = v.upper.is_finite().then_some(v.upper);
        for k in 0..rows {
            let x = row(&format!("variable '{}'", v.name), &v.initial, k)?;
            vars[i].push(b.variable(format!("{}[{k}]", v.name), x, lo, hi));
        }
    }
    let roots: Vec<ExprId> = src
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(src.objectives.values().map(|o| o.expr))
        .chain(src.intermediates.values().map(|it| it.expr))
        .collect();
    let keep = src.exprs.reachable(&roots);
    let no_deriv: Vec<Option<VariableId>> = vec![None; nv];
    let mut inter: Vec<Vec<IntermediateId>> =
        vec![Vec::with_capacity(rows); src.intermediates.len()];
    // Row sums: their one-copy constraints are replaced by the sum over rows (below).
    let one_copy: Vec<EquationId> = src.row_sums.iter().map(|r| r.equation).collect();
    let mut row_inputs: Vec<Vec<ExprId>> = vec![Vec::with_capacity(rows); src.row_sums.len()];
    for k in 0..rows {
        let var: Vec<VariableId> = (0..nv).map(|i| vars[i][k]).collect();
        let param: Vec<ParamLeaf> = (0..params.len())
            .map(|p| match &decisions[p] {
                Some(ids) => ParamLeaf::Decision(ids[k]),
                None => ParamLeaf::Fixed(params[p][k]),
            })
            .collect();
        let mapped = map_nodes(
            src,
            &keep,
            &Leaves {
                var: &var,
                deriv: &no_deriv,
                param: &param,
            },
            &mut b,
        )?;
        let at = |e: ExprId| mapped[e.index()].expect("reachable");
        let tag = format!("[{k}]");
        for (q, r) in src.row_sums.iter().enumerate() {
            row_inputs[q].push(at(r.input));
        }
        for (id, c) in src.constraints.iter() {
            if one_copy.contains(&id) {
                continue;
            }
            b.constrain(
                at(c.expr),
                c.lower,
                c.upper,
                origin(
                    format!("{} {tag}", c.origin.label),
                    c.origin.source.as_deref(),
                ),
            )?;
        }
        for o in src.objectives.values() {
            b.objective(
                at(o.expr),
                o.sense,
                origin(
                    format!("{} {tag}", o.origin.label),
                    o.origin.source.as_deref(),
                ),
            );
        }
        for (q, it) in src.intermediates.values().enumerate() {
            inter[q].push(b.intermediate(format!("{}{tag}", it.name), at(it.expr)));
        }
    }
    for (c, o) in &src.objective_constants {
        let e = b.num(*c);
        b.objective(e, Sense::Minimize, o.clone());
    }
    // output[0] = Σ_k input[k], and every other row holds the same value.
    for (r, inputs) in src.row_sums.iter().zip(&row_inputs) {
        let out = &vars[r.output.index()];
        let total = inputs
            .iter()
            .copied()
            .reduce(|a, e| b.add(a, e))
            .expect("at least one row");
        let o0 = b.var(out[0]);
        b.equal(
            o0,
            total,
            origin(
                format!("{} [sum over rows]", r.origin.label),
                r.origin.source.as_deref(),
            ),
        );
        for k in 1..rows {
            let (a, p) = (b.var(out[k]), b.var(out[k - 1]));
            b.equal(
                a,
                p,
                origin(
                    format!("{} [{k}]", r.origin.label),
                    Some("same sum in every row"),
                ),
            );
        }
    }
    for c in &src.complementarity {
        for &v in &vars[c.slot.index()] {
            b.complementarity_slot(v, c.origin.clone(), c.elastic);
        }
    }
    for e in &src.estimates {
        let i = e.var.index();
        if e.measurements.len() != rows || e.prior.len() != rows {
            return Err(invalid(format!(
                "'{}' has {} measurements for {rows} data rows",
                src.variables[e.var].name,
                e.measurements.len()
            )));
        }
        let points: Vec<Point> = (0..rows)
            .map(|k| {
                (
                    format!("[{k}]"),
                    vars[i][k],
                    e.measurements[k],
                    e.prior[k],
                    0.0,
                )
            })
            .collect();
        estimate_terms(&mut b, &src.variables[e.var].name, e.spec, &points)?;
    }
    // Integer entities (ADR-0017): every row's copy.
    for &t in &src.integers {
        let copies: Vec<VariableId> = match t {
            PinTarget::Variable(v) => vars[v.index()].clone(),
            PinTarget::Parameter(q) => decisions[q.index()].clone().unwrap_or_default(),
        };
        for v in copies {
            b.integer(PinTarget::Variable(v));
        }
    }
    Ok(Transcription {
        model: b.finish(),
        nodes: vars.clone(),
        parameters: params,
        intermediates: inter,
        decisions,
        references: Vec::new(),
        derivatives: vec![Vec::new(); vars.len()],
        dae_rows: Vec::new(),
        notes: Vec::new(),
        variables: vars,
    })
}

/// The static copies of every original entity, for resolving [`Pin`]s.
struct Copies<'a> {
    src: &'a Model,
    at_grid: &'a [Vec<VariableId>],
    node_var: &'a [Vec<Vec<VariableId>>],
    params: &'a [Vec<ParameterId>],
    decisions: &'a [Option<Vec<VariableId>>],
    np: usize,
    m: usize,
}

/// A static copy of an entity at one point.
#[derive(Clone, Copy, PartialEq)]
enum Copy {
    Var(VariableId),
    Param(ParameterId),
}

impl Copies<'_> {
    fn name(&self, t: PinTarget) -> &str {
        match t {
            PinTarget::Variable(v) => &self.src.variables[v].name,
            PinTarget::Parameter(p) => &self.src.parameters[p].name,
        }
    }

    /// The copies of `t` at `at`, without duplicates (a held decision shares one variable).
    fn resolve(&self, t: PinTarget, at: HorizonPoint) -> Result<Vec<Copy>, ModelError> {
        let n = self.np - 1;
        let bad = |what: String| invalid(format!("'{}': {what}", self.name(t)));
        match at {
            HorizonPoint::Grid(k) if k > n => {
                return Err(bad(format!("grid point {k} is past the last one ({n})")))
            }
            HorizonPoint::Interior { interval, node }
                if interval == 0 || interval > n || node == 0 || node >= self.m =>
            {
                let nodes = if self.m > 1 {
                    format!("nodes 1..={}", self.m - 1)
                } else {
                    "NODES = 2 has no interior nodes".to_string()
                };
                return Err(bad(format!(
                    "interval {interval} has no interior node {node} (intervals 1..={n}, {nodes})"
                )));
            }
            _ => {}
        }
        let mut out: Vec<Copy> = match t {
            PinTarget::Variable(v) => {
                let i = v.index();
                match at {
                    HorizonPoint::All => std::iter::once(self.at_grid[i][0])
                        .chain(self.node_var[i].iter().flatten().copied())
                        .map(Copy::Var)
                        .collect(),
                    HorizonPoint::Grid(k) => vec![Copy::Var(self.at_grid[i][k])],
                    HorizonPoint::Interior { interval, node } => {
                        vec![Copy::Var(self.node_var[i][interval - 1][node - 1])]
                    }
                }
            }
            PinTarget::Parameter(p) => {
                let i = p.index();
                match (&self.decisions[i], at) {
                    (Some(ids), HorizonPoint::All) => ids.iter().map(|&v| Copy::Var(v)).collect(),
                    (Some(ids), HorizonPoint::Grid(k)) => vec![Copy::Var(ids[k])],
                    (Some(ids), HorizonPoint::Interior { interval, .. }) => {
                        let linear = matches!(self.src.parameters[p].role, ParameterRole::Decision(d) if d.linear);
                        if linear && ids[interval] != ids[interval - 1] {
                            return Err(unsupported_pin(format!(
                                "'{}' moves linearly inside interval {interval} (MV_TYPE=1): an interior node has no value of its own",
                                self.name(t)
                            )));
                        }
                        vec![Copy::Var(ids[interval])]
                    }
                    (None, HorizonPoint::All) => {
                        self.params[i].iter().map(|&q| Copy::Param(q)).collect()
                    }
                    (None, HorizonPoint::Grid(k)) => vec![Copy::Param(self.params[i][k])],
                    (None, HorizonPoint::Interior { .. }) => {
                        return Err(unsupported_pin(format!(
                            "parameter '{}' holds its value from the previous grid point inside an interval (A-15); an interior node has no value of its own",
                            self.name(t)
                        )))
                    }
                }
            }
        };
        let mut seen = Vec::with_capacity(out.len());
        out.retain(|c| {
            let new = !seen.contains(c);
            if new {
                seen.push(*c);
            }
            new
        });
        Ok(out)
    }

    /// The entity's own bounds.
    fn bounds(&self, t: PinTarget) -> (Option<f64>, Option<f64>) {
        let (lo, hi) = match t {
            PinTarget::Variable(v) => (self.src.variables[v].lower, self.src.variables[v].upper),
            PinTarget::Parameter(p) => (self.src.parameters[p].lower, self.src.parameters[p].upper),
        };
        (lo.is_finite().then_some(lo), hi.is_finite().then_some(hi))
    }
}

fn unsupported_pin(msg: String) -> ModelError {
    Diagnostic::new(ErrorKind::UnsupportedFeature, msg)
        .feature("conn.position")
        .into()
}

/// Apply one pin to the copies; returns a note when the pin adds nothing (a tie between a copy and
/// itself).
fn apply_pin(
    b: &mut ModelBuilder,
    c: &Copies<'_>,
    pin: &Pin,
) -> Result<Option<String>, ModelError> {
    match pin {
        Pin::Fix { target, at, value } => {
            for copy in c.resolve(*target, *at)? {
                match copy {
                    Copy::Var(v) => {
                        let x = match value {
                            Some(x) => *x,
                            None => b.model().variables[v]
                                .initial
                                .scalar()
                                .expect("transcribed variables are scalar"),
                        };
                        b.set_variable_bounds(v, Some(x), Some(x));
                        b.set_variable_values(v, Values::Scalar(x));
                    }
                    Copy::Param(q) => {
                        if let Some(x) = value {
                            b.set_parameter_values(q, Values::Scalar(*x));
                        }
                    }
                }
            }
        }
        Pin::Free { target, at } => {
            let (lo, hi) = c.bounds(*target);
            for copy in c.resolve(*target, *at)? {
                match copy {
                    Copy::Var(v) => b.set_variable_bounds(v, lo, hi),
                    Copy::Param(_) => {
                        return Err(unsupported_pin(format!(
                            "parameter '{}' cannot be freed at single points (free it over the whole horizon)",
                            c.name(*target)
                        )))
                    }
                }
            }
        }
        Pin::Equal { a, b: rhs, origin } => {
            let (pa, pb) = match (a.1, rhs.1) {
                (HorizonPoint::All, HorizonPoint::All) => {
                    return Err(invalid(format!(
                        "{}: a tie between '{}' and '{}' needs a position on at least one side",
                        origin.label,
                        c.name(a.0),
                        c.name(rhs.0)
                    )))
                }
                (HorizonPoint::All, q) => (q, q),
                (p, HorizonPoint::All) => (p, p),
                (p, q) => (p, q),
            };
            let one = |t: PinTarget, at: HorizonPoint| -> Result<Copy, ModelError> {
                match c.resolve(t, at)?.as_slice() {
                    [x] => Ok(*x),
                    _ => Err(invalid(format!(
                        "{}: '{}' has no single value at that point",
                        origin.label,
                        c.name(t)
                    ))),
                }
            };
            let (xa, xb) = (one(a.0, pa)?, one(rhs.0, pb)?);
            // Both sides are one copy (an FV's periodic object, a tie of a point to itself): the
            // row would be identically zero, which makes the constraint Jacobian rank-deficient.
            if xa == xb {
                return Ok(Some(format!(
                    "{}: '{}' and '{}' are the same value at these points; the tie is always met and adds no equation",
                    origin.label,
                    c.name(a.0),
                    c.name(rhs.0)
                )));
            }
            let expr = |b: &mut ModelBuilder, x: Copy| match x {
                Copy::Var(v) => b.var(v),
                Copy::Param(q) => b.param(q),
            };
            let (ea, eb) = (expr(b, xa), expr(b, xb));
            b.equal(ea, eb, origin.clone());
        }
    }
    Ok(None)
}

/// Factor `R(z)` of one collocation step of `r' = −r/τ` with `z = h/τ`: the step maps
/// `r(t_{k−1}) − target` to `r(t_k) − target`. Solves `(I + z NC) X = 1` for the node values and
/// returns the last one (`n = 2`: `1/(1 + z)`, implicit Euler).
#[cfg(test)]
fn decay_factor(nc: &[Vec<f64>], z: f64) -> f64 {
    *decay_factors(nc, z).last().expect("NODES >= 2")
}

/// [`decay_factor`] at every node `τ_1 … τ_{n−1}` of the step.
fn decay_factors(nc: &[Vec<f64>], z: f64) -> Vec<f64> {
    let m = nc.len();
    let mut a: Vec<Vec<f64>> = (0..m)
        .map(|j| {
            let mut row: Vec<f64> = nc[j].iter().map(|c| z * c).collect();
            row[j] += 1.0;
            row.push(1.0);
            row
        })
        .collect();
    // Gaussian elimination with partial pivoting on the m × (m + 1) system (m ≤ 5).
    for c in 0..m {
        let p = (c..m)
            .max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))
            .unwrap_or(c);
        a.swap(c, p);
        let pivot = a[c].clone();
        for row in a.iter_mut().skip(c + 1) {
            let f = row[c] / pivot[c];
            for (x, y) in row[c..].iter_mut().zip(&pivot[c..]) {
                *x -= f * y;
            }
        }
    }
    let mut x = vec![0.0; m];
    for r in (0..m).rev() {
        let s: f64 = (r + 1..m).map(|q| a[r][q] * x[q]).sum();
        x[r] = (a[r][m] - s) / a[r][r];
    }
    x
}

/// Reference trajectory `τ r' + r = target`, `r(t_0) = start`, discretized by the model's
/// collocation scheme (A-18, checked on `hw_cruisecontrol.py` and `mpc_closedloop.py`): for each
/// step `k = 1 … N`, the values at `τ_1 … τ_{n−1}` (the last is the grid point `t_k`).
fn reference_nodes(
    target: f64,
    start: f64,
    tau: f64,
    time: &[f64],
    nc: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let mut prev = start;
    (1..time.len())
        .map(|k| {
            let v: Vec<f64> = if !target.is_finite() || tau <= 0.0 {
                vec![target; nc.len()]
            } else {
                decay_factors(nc, (time[k] - time[k - 1]) / tau)
                    .into_iter()
                    .map(|f| target + (prev - target) * f)
                    .collect()
            };
            prev = *v.last().expect("NODES >= 2");
            v
        })
        .collect()
}

/// Objective terms of one controlled variable at the collocation nodes of steps
/// `k ≥ max(1, start)` (mpc-option-semantics.md part 3; ℓ₁ dead band through slacks, or squared
/// error). Returns its reference trajectories `[sp, sphi, splo]` at the grid points, biased.
fn control_terms(
    b: &mut ModelBuilder,
    src: &Model,
    c: &Control,
    grid: &[VariableId],
    nodes: &[Vec<VariableId>],
    time: &[f64],
    nc: &[Vec<f64>],
) -> Result<[Vec<f64>; 3], ModelError> {
    let s = c.spec;
    let name = &src.variables[c.var].name;
    // The objective sees the biased value y + BIAS (cycling, estimation.md); comparing y with
    // r − BIAS is the same and keeps the terms in the model variables.
    let y0 = value_at(&src.variables[c.var].initial, 0, time.len(), name)? + s.bias;
    // Start of the reference trajectory (TR_INIT): the set points themselves, or the value at t_0
    // with a band of TR_OPEN times the final width around it.
    let half = if s.sphi.is_finite() && s.splo.is_finite() {
        0.5 * s.tr_open * (s.sphi - s.splo)
    } else {
        0.0
    };
    // TR_INIT = 1 re-centers only on a cold start; on later cycles the trajectories continue from
    // where the previous solve left them at the new t_0 (A-28: hw_NMPC.py, mpc_nonlinear.py).
    let (sp0, hi0, lo0) = match (s.tr_init, s.tr_start) {
        (0, _) => (s.sp, s.sphi, s.splo),
        (1, Some([a, b, c])) => (a, b, c),
        _ => (y0, y0 + half, y0 - half),
    };
    let r_sp = reference_nodes(s.sp, sp0, s.tau, time, nc);
    let r_hi = reference_nodes(s.sphi, hi0, s.tau, time, nc);
    let r_lo = reference_nodes(s.splo, lo0, s.tau, time, nc);
    let at_grid = |start: f64, r: &[Vec<f64>]| -> Vec<f64> {
        std::iter::once(start)
            .chain(r.iter().map(|row| *row.last().expect("NODES >= 2")))
            .collect()
    };
    let references = [
        at_grid(sp0, &r_sp),
        at_grid(hi0, &r_hi),
        at_grid(lo0, &r_lo),
    ];
    let unbias = |r: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        r.into_iter()
            .map(|row| row.into_iter().map(|v| v - s.bias).collect())
            .collect()
    };
    let (r_sp, r_hi, r_lo) = (unbias(r_sp), unbias(r_hi), unbias(r_lo));
    // A-18 (revised): like user objectives (A-3), the terms are summed over every collocation
    // node of steps k ≥ max(1, CV_WGT_START), with the reference trajectory at the same nodes
    // (mpc_closedloop.py, NODES = 3: 108.885 this way, 54.20 at the grid points only).
    let m = nc.len();
    // GEKKO numbers time points from 1: CV_WGT_START = s weighs the grid points k ≥ s − 1
    // (0-based), so 1 and 2 both weigh every step (measured against the gekko 1.3.3 executable;
    // review N-04).
    let points: Vec<(usize, usize)> = (s.weight_start.saturating_sub(1).max(1)..grid.len())
        .flat_map(|k| (0..m).map(move |j| (k, j)))
        .collect();
    for (k, j) in points {
        let id = nodes[k - 1][j];
        let tag = if j + 1 == m {
            format!("{name} [{k}]")
        } else {
            format!("{name} [{k}.{}]", j + 1)
        };
        let y = b.var(id);
        // CV_WGT_SLOPE adds s · index to the weights; interior nodes of step k use k − 1 (A-42).
        let add = s.weight_slope * slope_index(if j + 1 == m { k } else { k - 1 }, grid.len());
        let (wsp, wsphi, wsplo) = (s.wsp + add, s.wsphi + add, s.wsplo + add);
        if let Some(tier) = s.tier.filter(|&t| t > 0) {
            if s.soft_lower.is_finite() || s.soft_upper.is_finite() {
                let lo = if s.soft_lower.is_finite() {
                    s.soft_lower - s.bias
                } else {
                    f64::NEG_INFINITY
                };
                let hi = if s.soft_upper.is_finite() {
                    s.soft_upper - s.bias
                } else {
                    f64::INFINITY
                };
                let row = b.constrain_tiered(
                    y,
                    lo,
                    hi,
                    tier,
                    1.0,
                    origin(format!("{tag} limit"), Some("TIER")),
                )?;
                b.set_constraint_role(row, crate::model::ConstraintRole::ControlLimit);
            }
            if s.norm == 2 {
                if wsp != 0.0 {
                    let r = b.num(r_sp[k - 1][j]);
                    let e = b.sub(y, r);
                    let two = b.num(2.0);
                    let sq = b.pow(e, two);
                    let w = b.num(wsp);
                    let term = b.mul(w, sq);
                    b.objective(
                        term,
                        Sense::Minimize,
                        origin(format!("{tag} set point"), Some("WSP")),
                    );
                }
            } else {
                if s.sphi.is_finite() && wsphi > 0.0 {
                    let row = b.constrain_tiered(
                        y,
                        f64::NEG_INFINITY,
                        r_hi[k - 1][j],
                        tier,
                        wsphi,
                        origin(format!("{tag} band+"), Some("SPHI")),
                    )?;
                    b.set_constraint_role(row, crate::model::ConstraintRole::ControlLimit);
                }
                if s.splo.is_finite() && wsplo > 0.0 {
                    let row = b.constrain_tiered(
                        y,
                        r_lo[k - 1][j],
                        f64::INFINITY,
                        tier,
                        wsplo,
                        origin(format!("{tag} band-"), Some("SPLO")),
                    )?;
                    b.set_constraint_role(row, crate::model::ConstraintRole::ControlLimit);
                }
            }
        } else if s.norm == 2 {
            if wsp != 0.0 {
                let r = b.num(r_sp[k - 1][j]);
                let e = b.sub(y, r);
                let two = b.num(2.0);
                let sq = b.pow(e, two);
                let w = b.num(wsp);
                let term = b.mul(w, sq);
                b.objective(
                    term,
                    Sense::Minimize,
                    origin(format!("{tag} set point"), Some("WSP")),
                );
            }
        } else {
            let sides = [
                (s.sphi, r_hi[k - 1][j], wsphi, "+", "SPHI", 1.0),
                (s.splo, r_lo[k - 1][j], wsplo, "-", "SPLO", -1.0),
            ];
            for (target, rk, w, sign, src_opt, dir) in sides {
                if !target.is_finite() || w == 0.0 {
                    continue;
                }
                // e ≥ dir (y − r), e ≥ 0; minimize w e.
                let r = b.num(rk);
                let ev = b.variable(
                    format!("{name}{sign}err{}", &tag[name.len() + 1..]),
                    0.0,
                    Some(0.0),
                    None,
                );
                let e = b.var(ev);
                let d = b.num(dir);
                let gap = b.sub(y, r);
                let signed = b.mul(d, gap);
                let slack = b.sub(e, signed);
                b.constrain(
                    slack,
                    0.0,
                    f64::INFINITY,
                    origin(format!("{tag} band{sign}"), Some(src_opt)),
                )?;
                let wn = b.num(w);
                let term = b.mul(wn, e);
                b.objective(
                    term,
                    Sense::Minimize,
                    origin(format!("{tag} band{sign} cost"), Some(src_opt)),
                );
            }
        }
        if s.cost != 0.0 {
            let w = b.num(s.cost);
            let bias = b.num(s.bias);
            let yb = b.add(y, bias);
            let term = b.mul(w, yb);
            b.objective(
                term,
                Sense::Minimize,
                origin(format!("{tag} cost"), Some("COST")),
            );
        }
    }
    Ok(references)
}

/// Reassemble trajectories from a static solution `x` (indexed like the transcribed model's
/// variables): one vector of length `N+1` per original variable.
pub fn trajectories(t: &Transcription, x: &[f64]) -> Vec<Vec<f64>> {
    t.variables
        .iter()
        .map(|ids| ids.iter().map(|v| x[v.index()]).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::CompiledModel;

    /// Legendre polynomial P_n and its derivative by the three-term recurrence.
    fn legendre_dp(n: usize, x: f64) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let (mut p0, mut p1) = (1.0, x);
        for k in 1..n {
            let p2 = ((2 * k + 1) as f64 * x * p1 - k as f64 * p0) / (k + 1) as f64;
            p0 = p1;
            p1 = p2;
        }
        // P'_n(x) = n (x P_n − P_{n−1}) / (x² − 1)
        n as f64 * (x * p1 - p0) / (x * x - 1.0)
    }

    #[test]
    fn row_sum_is_the_sum_over_rows_and_one_copy_alone() {
        // y = Σ_rows (2 p): rows p = 1, 2, 3 give y = 12 in every row; the model as it is
        // (one row, p = 1) gives y = 2.
        let mut b = ModelBuilder::new();
        let p = b.parameter("p", 1.0, None, None);
        b.set_parameter_values(p, Values::Trajectory(vec![1.0, 2.0, 3.0]));
        let y = b.variable("y", 0.0, None, None);
        let two = b.num(2.0);
        let pe = b.param(p);
        let x = b.mul(two, pe);
        b.row_sum(y, x, origin("object vsum_1", None));
        let src = b.finish();
        let t = replicate(&src, 3).unwrap();
        let cm = CompiledModel::new(t.model.clone()).unwrap();
        let pv = cm.model().parameter_point().unwrap();
        // Constraints are linear in y: residual at y = 12 everywhere must vanish, at 11 not.
        let n = cm.model().variables.len();
        let r = cm.evaluate_constraints(&vec![12.0; n], &pv).unwrap();
        assert_eq!(r.len(), 3, "one sum and two ties: {r:?}");
        assert!(r.iter().all(|v| v.abs() < 1e-12), "{r:?}");
        let r = cm.evaluate_constraints(&vec![11.0; n], &pv).unwrap();
        assert!(r.iter().any(|v| v.abs() > 0.5), "{r:?}");
        // The one-copy form, solved as it is.
        let one = CompiledModel::new(src.clone()).unwrap();
        let r = one
            .evaluate_constraints(&[2.0], &one.model().parameter_point().unwrap_or(vec![1.0]))
            .unwrap();
        assert!(r[0].abs() < 1e-12, "{r:?}");
        // A time horizon refuses it.
        let e = transcribe(&src, &[0.0, 1.0], 2).unwrap_err();
        assert_eq!(e.diagnostics[0].feature.as_deref(), Some("obj.vsum"));
    }

    #[test]
    fn lobatto_points_are_roots_of_legendre_derivative() {
        for n in 3..=6 {
            let p = lobatto_points(n).unwrap();
            assert_eq!(p.len(), n);
            for &t in &p[1..n - 1] {
                let r = legendre_dp(n - 1, 2.0 * t - 1.0);
                assert!(r.abs() < 1e-12, "n={n} t={t} P'={r}");
            }
        }
        assert!(lobatto_points(1).is_none() && lobatto_points(7).is_none());
    }

    #[test]
    fn mv_type_points_are_rounded_lobatto_points() {
        // A-49: MV_TYPE = 1 interpolation points (see mv_type_points).
        assert_eq!(mv_type_points(3).unwrap(), vec![0.0, 0.5, 1.0]);
        assert_eq!(mv_type_points(4).unwrap(), vec![0.0, 0.276, 0.724, 1.0]);
        assert_eq!(
            mv_type_points(5).unwrap(),
            vec![0.0, 0.173, 0.5, 0.827, 1.0]
        );
        assert!(mv_type_points(7).is_none());
    }

    #[test]
    fn collocation_matrix_matches_gekko_table() {
        // GEKKO's examples/hw_collocation.py, rounded to 3 significant digits there.
        let table: [(usize, &[&[f64]]); 5] = [
            (2, &[&[1.0]]),
            (3, &[&[0.75, -0.25], &[1.00, 0.00]]),
            (
                4,
                &[
                    &[0.436, -0.281, 0.121],
                    &[0.614, 0.064, 0.0461],
                    &[0.603, 0.230, 0.167],
                ],
            ),
            (
                5,
                &[
                    &[0.278, -0.202, 0.169, -0.071],
                    &[0.398, 0.069, 0.064, -0.031],
                    &[0.387, 0.234, 0.278, -0.071],
                    &[0.389, 0.222, 0.389, 0.000],
                ],
            ),
            (
                6,
                &[
                    &[0.191, -0.147, 0.139, -0.113, 0.047],
                    &[0.276, 0.059, 0.051, -0.050, 0.022],
                    &[0.267, 0.193, 0.252, -0.114, 0.045],
                    &[0.269, 0.178, 0.384, 0.032, 0.019],
                    &[0.269, 0.181, 0.374, 0.110, 0.067],
                ],
            ),
        ];
        for (n, rows) in table {
            let nc = collocation_matrix(n).unwrap();
            for (r, row) in rows.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    assert!(
                        (nc[r][c] - v).abs() <= 6e-4,
                        "n={n} [{r}][{c}] {} vs {v}",
                        nc[r][c]
                    );
                }
            }
        }
        // n = 2, 3 are exact rationals.
        assert_eq!(collocation_matrix(2).unwrap(), vec![vec![1.0]]);
        let nc3 = collocation_matrix(3).unwrap();
        assert!((nc3[0][0] - 0.75).abs() < 1e-15 && (nc3[0][1] + 0.25).abs() < 1e-15);
    }

    #[test]
    fn collocation_is_exact_for_polynomials() {
        // x(τ) = τ^k for k ≤ n−1: x(τ_j) − x(0) = Σ NC_jl · k τ_l^{k−1}.
        for n in 2..=6 {
            let tau = lobatto_points(n).unwrap();
            let nc = collocation_matrix(n).unwrap();
            for k in 1..n {
                for j in 0..n - 1 {
                    let lhs = tau[j + 1].powi(k as i32);
                    let rhs: f64 = (0..n - 1)
                        .map(|l| nc[j][l] * k as f64 * tau[l + 1].powi(k as i32 - 1))
                        .sum();
                    assert!((lhs - rhs).abs() < 1e-12, "n={n} k={k} j={j}");
                }
            }
        }
    }

    /// x' = −a x with a parameter, plus an algebraic y = 2x and an intermediate.
    fn decay() -> Model {
        let mut b = ModelBuilder::new();
        let a = b.parameter("a", 0.5, None, None);
        let x = b.variable("x", 2.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let dx = b.deriv(x);
        let pa = b.param(a);
        let xv = b.var(x);
        let rhs0 = b.mul(pa, xv);
        let rhs = b.neg(rhs0);
        b.equal(dx, rhs, origin("equation 1", None));
        let two = b.num(2.0);
        let yv = b.var(y);
        let tx = b.mul(two, xv);
        b.equal(yv, tx, origin("equation 2", None));
        b.intermediate("i", tx);
        b.finish()
    }

    #[test]
    fn a_tie_of_one_copy_to_itself_is_dropped_with_a_note() {
        // shooting-pins.md §3.3: periodic(f) on an FV (one variable for the horizon) and a tie
        // of a point to itself resolve to one copy; the row would be identically zero.
        use crate::model::DecisionSpec;
        let mut src = decay();
        let a = src.parameters.iter().next().unwrap().0;
        src.parameters[a].role = ParameterRole::Decision(DecisionSpec {
            kind: DecisionKind::Constant,
            step: 1,
            move_cost: 0.0,
            move_cost_slope: 0.0,
            move_norm: 2,
            max_up: f64::INFINITY,
            max_down: f64::INFINITY,
            cost: 0.0,
            linear: false,
            control_horizon: None,
            target: None,
            target_weight: 0.0,
        });
        let x = src.variables.iter().next().unwrap().0;
        let time = [0.0, 0.5, 1.0];
        let base = transcribe(&src, &time, 2).unwrap();
        assert!(base.notes.is_empty());
        src.pins = vec![
            Pin::Equal {
                a: (PinTarget::Parameter(a), HorizonPoint::Grid(2)),
                b: (PinTarget::Parameter(a), HorizonPoint::Grid(0)),
                origin: origin("object periodic_obj_1", None),
            },
            Pin::Equal {
                a: (PinTarget::Variable(x), HorizonPoint::Grid(1)),
                b: (PinTarget::Variable(x), HorizonPoint::Grid(1)),
                origin: origin("connection 1", None),
            },
            Pin::Equal {
                a: (PinTarget::Variable(x), HorizonPoint::Grid(2)),
                b: (PinTarget::Variable(x), HorizonPoint::Grid(0)),
                origin: origin("object periodic_obj_2", None),
            },
        ];
        let t = transcribe(&src, &time, 2).unwrap();
        assert_eq!(t.notes.len(), 2, "{:?}", t.notes);
        assert!(t.notes[0].contains("periodic_obj_1"));
        assert!(t.notes[1].contains("connection 1"));
        // Only the state's periodic row is added.
        assert_eq!(t.model.constraints.len(), base.model.constraints.len() + 1);
    }

    #[test]
    fn implicit_euler_for_two_nodes() {
        let time = [0.0, 0.5, 1.5, 2.0];
        let t = transcribe(&decay(), &time, 2).unwrap();
        // Unknowns: x, y, ẋ at 3 grid points + fixed x[0], y[0].
        assert_eq!(t.model.variables.len(), 2 + 3 * 3);
        // Implicit Euler: x_k = x_{k-1} / (1 + a h).
        let mut x = vec![0.0; t.model.variables.len()];
        let mut xk = 2.0;
        x[t.variables[0][0].index()] = 2.0;
        x[t.variables[1][0].index()] = 0.0;
        for k in 1..time.len() {
            let h = time[k] - time[k - 1];
            let next = xk / (1.0 + 0.5 * h);
            x[t.variables[0][k].index()] = next;
            x[t.variables[1][k].index()] = 2.0 * next;
            // ẋ is the variable created right after x[k] (see transcribe)
            x[t.variables[0][k].index() + 1] = -0.5 * next;
            xk = next;
        }
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let p = t.model.parameter_point().unwrap();
        let r = c.evaluate_constraints(&x, &p).unwrap();
        assert!(r.iter().all(|v| v.abs() < 1e-14), "{r:?}");
        let inter = c.evaluate_intermediates(&x, &p).unwrap();
        assert_eq!(inter.len(), time.len());
        assert!((inter[3] - 2.0 * xk).abs() < 1e-14);
        assert_eq!(trajectories(&t, &x)[0].len(), time.len());
    }

    #[test]
    fn rejects_bad_grids_and_nodes() {
        let m = decay();
        assert!(transcribe(&m, &[0.0], 2).is_err());
        assert!(transcribe(&m, &[0.0, 1.0, 1.0], 2).is_err());
        let e = transcribe(&m, &[0.0, 1.0], 7).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
    }

    #[test]
    fn trajectory_values_must_match_grid() {
        let mut m = decay();
        let x = m.variables.iter().next().unwrap().0;
        m.variables[x].initial = Values::Trajectory(vec![1.0, 2.0]);
        assert!(transcribe(&m, &[0.0, 1.0, 2.0], 2).is_err());
        assert!(transcribe(&m, &[0.0, 1.0], 2).is_ok());
    }

    #[test]
    fn reference_trajectory_step_is_the_collocation_step() {
        // NODES = 2 is implicit Euler: R(z) = 1 / (1 + z).
        let nc2 = collocation_matrix(2).unwrap();
        for z in [0.1, 1.0, 7.0] {
            assert!((decay_factor(&nc2, z) - 1.0 / (1.0 + z)).abs() < 1e-14);
        }
        // Order n − 1: the local error of one step against e^{−z} shrinks like z^n, so halving z
        // divides it by about 2^n (measured ratio within 25 %).
        for n in 3..=6 {
            let nc = collocation_matrix(n).unwrap();
            let err = |z: f64| (decay_factor(&nc, z) - (-z).exp()).abs();
            let z = if n <= 5 { 0.02 } else { 0.05 };
            let ratio = err(2.0 * z) / err(z);
            let expect = 2f64.powi(n as i32);
            assert!((ratio / expect - 1.0).abs() < 0.25, "n={n} ratio {ratio}");
        }
        // The trajectory approaches the target from the start.
        let r = reference_nodes(1.0, 0.0, 0.5, &[0.0, 0.25, 0.5], &nc2);
        assert!((r[0][0] - 1.0 / 3.0).abs() < 1e-14 && (r[1][0] - 5.0 / 9.0).abs() < 1e-14);
        // NODES = 3: the interior node of a step is the collocation solution at τ = 1/2 of
        // τ r' + r = 1, i.e. (I + z NC) X = 1 with X the node values of (r − 1)/(r_0 − 1).
        let nc3 = collocation_matrix(3).unwrap();
        let z = 0.5;
        let r3 = reference_nodes(1.0, 0.0, 0.5, &[0.0, 0.25], &nc3);
        let x = decay_factors(&nc3, z);
        for j in 0..2 {
            let mut lhs = x[j];
            for l in 0..2 {
                lhs += z * nc3[j][l] * x[l];
            }
            assert!((lhs - 1.0).abs() < 1e-13);
            assert!((r3[0][j] - (1.0 - x[j])).abs() < 1e-14);
        }
    }

    /// y = a x with a parameter a, a variable x and one intermediate: a static model that
    /// `replicate` accepts.
    fn static_model() -> Model {
        let mut b = ModelBuilder::new();
        let a = b.parameter("a", 0.5, None, None);
        let x = b.variable("x", 2.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let (pa, xv, yv) = (b.param(a), b.var(x), b.var(y));
        let ax = b.mul(pa, xv);
        b.equal(yv, ax, origin("equation 1", None));
        let two = b.num(2.0);
        let tx = b.mul(two, xv);
        b.intermediate("i", tx);
        b.finish()
    }

    fn decision(kind: DecisionKind) -> crate::model::DecisionSpec {
        crate::model::DecisionSpec {
            kind,
            step: 1,
            move_cost: 0.0,
            move_cost_slope: 0.0,
            move_norm: 2,
            max_up: f64::INFINITY,
            max_down: f64::INFINITY,
            cost: 0.0,
            linear: false,
            control_horizon: None,
            target: None,
            target_weight: 0.0,
        }
    }

    fn first_param(m: &Model) -> ParameterId {
        m.parameters.iter().next().unwrap().0
    }

    fn first_var(m: &Model) -> VariableId {
        m.variables.iter().next().unwrap().0
    }

    fn spec2() -> EstimateSpec {
        EstimateSpec {
            norm: 2,
            weight: 1.0,
            gap: 0.0,
            model_weight: 0.0,
            slope: 0.0,
        }
    }

    #[test]
    fn replicate_rejects_a_model_with_time_derivatives() {
        let e = replicate(&decay(), 2).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(
            e.to_string().contains("no derivative available for 'x'"),
            "{e}"
        );
    }

    #[test]
    fn replicate_rejects_zero_rows() {
        let e = replicate(&static_model(), 0).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
    }

    #[test]
    fn replicate_rejects_pins_and_recurrences() {
        let mut m = static_model();
        let x = first_var(&m);
        m.pins = vec![Pin::Fix {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(0),
            value: None,
        }];
        let e = replicate(&m, 2).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
        assert_eq!(e.diagnostics[0].feature.as_deref(), Some("conn.position"));

        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        b.recurrence(crate::model::Recurrence {
            output: y,
            terms: vec![(0.5, 1, PinTarget::Variable(x))],
            constant: 0.0,
            origin: origin("arx_1", None),
        });
        let e = replicate(&b.finish(), 2).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
        assert_eq!(e.diagnostics[0].feature.as_deref(), Some("obj.arx"));
    }

    #[test]
    fn a_recurrence_lag_of_zero_is_rejected() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        b.recurrence(crate::model::Recurrence {
            output: y,
            terms: vec![(0.5, 0, PinTarget::Variable(x))],
            constant: 0.0,
            origin: origin("arx_1", None),
        });
        let e = transcribe(&b.finish(), &[0.0, 1.0, 2.0], 2).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(
            e.to_string().contains("'y': a recurrence lag must be"),
            "{e}"
        );
    }

    #[test]
    fn an_inverted_move_limit_is_reported_with_its_entity() {
        for (replicated, name) in [(false, "a move [1] limit"), (true, "a move limit")] {
            let mut src = if replicated { static_model() } else { decay() };
            let a = first_param(&src);
            let kind = if replicated {
                DecisionKind::Constant
            } else {
                DecisionKind::Piecewise
            };
            let mut spec = decision(kind);
            // lower = -max_down = 1 > upper = max_up = 0.5
            spec.max_up = 0.5;
            spec.max_down = -1.0;
            src.parameters[a].role = ParameterRole::Decision(spec);
            let e = if replicated {
                replicate(&src, 3).unwrap_err()
            } else {
                transcribe(&src, &[0.0, 1.0, 2.0], 2).unwrap_err()
            };
            assert_eq!(e.kind(), ErrorKind::InvalidModel);
            assert!(
                e.to_string().contains("invalid constraint bounds [1, 0.5]"),
                "{e}"
            );
            assert_eq!(e.diagnostics[0].entity.as_deref(), Some(name));
        }
    }

    #[test]
    fn measurement_counts_must_match_the_grid_or_the_nodes() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 2.0, None, None);
        let dx = b.deriv(x);
        let xv = b.var(x);
        let n = b.neg(xv);
        b.equal(dx, n, origin("ode", None));
        b.set_estimate(x, spec2(), vec![1.0, 2.0], vec![f64::NAN; 2]);
        let e = transcribe(&b.finish(), &[0.0, 1.0, 2.0], 2).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(
            e.to_string()
                .contains("has 2 measurements but the time grid has 3 points"),
            "{e}"
        );

        let mut m = static_model();
        let y = m.variables.iter().nth(1).unwrap().0;
        m.estimates = vec![crate::model::Estimate {
            var: y,
            spec: spec2(),
            measurements: vec![1.0; 2],
            prior: vec![f64::NAN; 2],
        }];
        let e = replicate(&m, 3).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(
            e.to_string().contains("has 2 measurements for 3 data rows"),
            "{e}"
        );
    }

    /// x' = a (a a decision), x(0) = 1: the simplest model whose collocation residuals can be
    /// checked against a hand-computed trajectory.
    fn integrator() -> Model {
        let mut b = ModelBuilder::new();
        let a = b.parameter("a", 1.0, None, None);
        let x = b.variable("x", 1.0, None, None);
        let dx = b.deriv(x);
        let pa = b.param(a);
        b.equal(dx, pa, origin("ode", None));
        b.finish()
    }

    fn residuals(t: &Transcription, x: &[f64]) -> Vec<f64> {
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let p = t.model.parameter_point().unwrap();
        c.evaluate_constraints(x, &p).unwrap()
    }

    #[test]
    fn objective_constants_enter_once_not_per_node() {
        let mut src = decay();
        src.objective_constants.push((3.0, origin("const", None)));
        let t = transcribe(&src, &[0.0, 0.5, 1.0], 2).unwrap();
        assert_eq!(t.model.objectives.len(), 1);
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let x = vec![0.0; t.model.variables.len()];
        let p = t.model.parameter_point().unwrap();
        assert_eq!(c.evaluate_objective(&x, &p).unwrap(), 3.0);

        let mut st = static_model();
        st.objective_constants.push((3.0, origin("const", None)));
        let r = replicate(&st, 4).unwrap();
        assert_eq!(r.model.objectives.len(), 1);
        let c = CompiledModel::new(r.model.clone()).unwrap();
        let x = vec![0.0; r.model.variables.len()];
        let p = r.model.parameter_point().unwrap();
        assert_eq!(c.evaluate_objective(&x, &p).unwrap(), 3.0);
    }

    /// With u linear on each interval and NODES = 3 (Simpson's rule on Lobatto points), the
    /// hand-built trajectory x' = u(t), u(0)=1, u(1)=3, u(2)=2 satisfies every collocation row
    /// and every model row. The interior value of u on interval k is (u_{k-1} + u_k) / 2.
    #[test]
    fn linear_decisions_interpolate_inside_an_interval() {
        let mut src = integrator();
        let a = first_param(&src);
        let mut spec = decision(DecisionKind::Piecewise);
        spec.linear = true;
        src.parameters[a].role = ParameterRole::Decision(spec);
        let time = [0.0, 1.0, 2.0];
        let t = transcribe(&src, &time, 3).unwrap();
        let nc = collocation_matrix(3).unwrap();
        let u = [1.0, 3.0, 2.0];
        let mut x = vec![0.0; t.model.variables.len()];
        let ids = t.decisions[0].clone().unwrap();
        for (k, id) in ids.iter().enumerate() {
            x[id.index()] = u[k];
        }
        let xv = &t.nodes[0];
        let dv = &t.derivatives[0];
        x[xv[0].index()] = 1.0;
        let mut x0 = 1.0;
        for k in 1..3 {
            let h = time[k] - time[k - 1];
            // x' at the interior node and the end node of interval k.
            let xd = [0.5 * (u[k - 1] + u[k]), u[k]];
            for j in 0..2 {
                let xj = x0 + h * (nc[j][0] * xd[0] + nc[j][1] * xd[1]);
                x[xv[2 * (k - 1) + 1 + j].index()] = xj;
                x[dv[2 * (k - 1) + j].index()] = xd[j];
            }
            x0 = x[xv[2 * k].index()];
        }
        let r = residuals(&t, &x);
        assert!(!r.is_empty());
        assert!(r.iter().all(|v| v.abs() < 1e-13), "{r:?}");
    }

    /// A decision `cost` adds `cost * u_k` once for each grid point after t_0, and the value of
    /// the objective is the plain sum 2 * (u_1 + u_2).
    #[test]
    fn decision_cost_is_a_linear_objective_per_grid_point() {
        let mut src = decay();
        let a = first_param(&src);
        let mut spec = decision(DecisionKind::Piecewise);
        spec.cost = 2.0;
        src.parameters[a].role = ParameterRole::Decision(spec);
        let t = transcribe(&src, &[0.0, 0.5, 1.0], 2).unwrap();
        assert_eq!(t.model.objectives.len(), 2);
        let labels: Vec<_> = t
            .model
            .objectives
            .values()
            .map(|o| o.origin.label.clone())
            .collect();
        assert_eq!(labels, vec!["a cost [1]", "a cost [2]"]);
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let mut x = vec![0.0; t.model.variables.len()];
        let ids = t.decisions[0].clone().unwrap();
        x[ids[1].index()] = 3.0;
        x[ids[2].index()] = 5.0;
        let p = t.model.parameter_point().unwrap();
        assert_eq!(c.evaluate_objective(&x, &p).unwrap(), 2.0 * (3.0 + 5.0));
    }

    /// A Constant decision with move limits and a cost: one limit row -2 <= u - u0 <= 1 and one
    /// cost term for the shared variable, however many rows are replicated; a Piecewise decision
    /// gets one cost term per row.
    #[test]
    fn replicated_decisions_get_move_limits_and_deduplicated_costs() {
        let mut src = static_model();
        let a = first_param(&src);
        let mut spec = decision(DecisionKind::Constant);
        spec.max_up = 1.0;
        spec.max_down = 2.0;
        spec.cost = 3.0;
        src.parameters[a].role = ParameterRole::Decision(spec);
        let r = replicate(&src, 4).unwrap();
        let limit = r
            .model
            .constraints
            .values()
            .find(|c| c.origin.label == "a move limit")
            .expect("limit row");
        assert_eq!((limit.lower, limit.upper), (-2.0, 1.0));
        assert_eq!(limit.origin.source.as_deref(), Some("DMAX"));
        assert_eq!(r.model.objectives.len(), 1);
        assert_eq!(
            r.model.objectives.values().next().unwrap().origin.label,
            "a cost [0]"
        );

        let mut src = static_model();
        let a = first_param(&src);
        let mut spec = decision(DecisionKind::Piecewise);
        spec.cost = 3.0;
        src.parameters[a].role = ParameterRole::Decision(spec);
        assert_eq!(replicate(&src, 4).unwrap().model.objectives.len(), 4);
    }

    #[test]
    fn replicate_copies_intermediates_with_row_suffixes() {
        let r = replicate(&static_model(), 3).unwrap();
        assert_eq!(r.intermediates[0].len(), 3);
        let names: Vec<_> = r
            .model
            .intermediates
            .values()
            .map(|i| i.name.clone())
            .collect();
        assert_eq!(names, vec!["i[0]", "i[1]", "i[2]"]);
        let c = CompiledModel::new(r.model.clone()).unwrap();
        // x_k = k + 1 gives i_k = 2 x_k.
        let mut x = vec![0.0; r.model.variables.len()];
        for k in 0..3 {
            x[r.variables[0][k].index()] = k as f64 + 1.0;
        }
        let p = r.model.parameter_point().unwrap();
        let v = c.evaluate_intermediates(&x, &p).unwrap();
        assert_eq!(v, vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn integer_decisions_are_replicated_and_fixed_parameters_drop_the_flag() {
        // A piecewise decision: one integer variable per row; a constant one: a single variable.
        for (kind, want) in [(DecisionKind::Piecewise, 3), (DecisionKind::Constant, 1)] {
            let mut src = static_model();
            let a = first_param(&src);
            src.parameters[a].role = ParameterRole::Decision(decision(kind));
            src.integers.push(PinTarget::Parameter(a));
            let r = replicate(&src, 3).unwrap();
            assert_eq!(r.model.integers.len(), want, "{kind:?}");
        }
        // Open question (report): an integer flag on a fixed parameter is silently dropped.
        let mut src = decay();
        let a = first_param(&src);
        src.integers.push(PinTarget::Parameter(a));
        let t = transcribe(&src, &[0.0, 0.5, 1.0], 2).unwrap();
        assert!(t.model.integers.is_empty());
    }

    #[test]
    fn tables_are_carried_into_transcribed_and_replicated_models() {
        let table = crate::table::Table::piecewise_linear(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 4.0])
            .unwrap();
        let mut b = ModelBuilder::new();
        let t = b.add_table(table.clone());
        let x = b.variable("x", 1.0, None, None);
        let dx = b.deriv(x);
        let xv = b.var(x);
        let te = b.table1(t, xv);
        let n = b.neg(te);
        b.equal(dx, n, origin("ode", None));
        let src = b.finish();
        let tr = transcribe(&src, &[0.0, 0.5, 1.0], 2).unwrap();
        assert_eq!(tr.model.tables.len(), 1);
        // Implicit Euler row at k = 1: (x_1 - x_0)/h = -table(x_1), with x_1 = 1.5 and
        // table(1.5) = 2.5, so the derivative variable must be -2.5 for a zero residual.
        let mut x = vec![0.0; tr.model.variables.len()];
        x[tr.variables[0][0].index()] = 1.0;
        x[tr.variables[0][1].index()] = 1.5;
        x[tr.derivatives[0][0].index()] = -table.eval1(1.5).0;
        let r = residuals(&tr, &x);
        // The model row of step 1 vanishes; the collocation row is left unsatisfied on purpose.
        let model_row = r
            .iter()
            .zip(tr.model.constraints.values())
            .find(|(_, c)| c.origin.label.starts_with("ode"))
            .map(|(v, _)| *v)
            .unwrap();
        assert!(model_row.abs() < 1e-14, "{r:?}");

        let mut b = ModelBuilder::new();
        let t = b.add_table(table);
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let xv = b.var(x);
        let te = b.table1(t, xv);
        let yv = b.var(y);
        b.equal(yv, te, origin("eq", None));
        assert_eq!(replicate(&b.finish(), 2).unwrap().model.tables.len(), 1);
    }

    /// Index of the row that the pin labelled "tie" added.
    fn tie_row(t: &Transcription) -> usize {
        t.model
            .constraints
            .values()
            .position(|c| c.origin.label == "tie")
            .expect("tie row")
    }

    fn with_pins(mut src: Model, pins: Vec<Pin>) -> Model {
        src.pins = pins;
        src
    }

    fn fix(target: PinTarget, at: HorizonPoint, value: Option<f64>) -> Pin {
        Pin::Fix { target, at, value }
    }

    fn bounds_of(t: &Transcription, v: VariableId) -> (f64, f64) {
        let var = &t.model.variables[v];
        (var.lower, var.upper)
    }

    #[test]
    fn pins_at_positions_outside_the_horizon_are_rejected() {
        let src = decay();
        let x = PinTarget::Variable(first_var(&src));
        let time = [0.0, 0.5, 1.0];
        let cases = [
            (
                HorizonPoint::Grid(5),
                2,
                "'x': grid point 5 is past the last one (2)",
            ),
            (
                HorizonPoint::Interior {
                    interval: 1,
                    node: 1,
                },
                2,
                "interval 1 has no interior node 1 (intervals 1..=2, NODES = 2 has no interior nodes)",
            ),
            (
                HorizonPoint::Interior {
                    interval: 0,
                    node: 1,
                },
                3,
                "interval 0 has no interior node 1",
            ),
            (
                HorizonPoint::Interior {
                    interval: 3,
                    node: 1,
                },
                3,
                "interval 3 has no interior node 1",
            ),
            (
                HorizonPoint::Interior {
                    interval: 1,
                    node: 0,
                },
                3,
                "interval 1 has no interior node 0",
            ),
        ];
        for (at, nodes, msg) in cases {
            let m = with_pins(src.clone(), vec![fix(x, at, Some(1.0))]);
            let e = transcribe(&m, &time, nodes).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::InvalidModel, "{at:?}");
            assert!(e.to_string().contains(msg), "{at:?}: {e}");
        }
    }

    #[test]
    fn fixing_an_interior_node_of_a_variable_pins_that_copy_only() {
        let src = decay();
        let x = first_var(&src);
        let m = with_pins(
            src,
            vec![fix(
                PinTarget::Variable(x),
                HorizonPoint::Interior {
                    interval: 1,
                    node: 1,
                },
                Some(0.7),
            )],
        );
        let t = transcribe(&m, &[0.0, 0.5, 1.0], 3).unwrap();
        // nodes[x] is t_0, then (interior, end) of interval 1, then of interval 2.
        assert_eq!(bounds_of(&t, t.nodes[0][1]), (0.7, 0.7));
        assert_eq!(
            t.model.variables[t.nodes[0][1]].initial,
            Values::Scalar(0.7)
        );
        assert_eq!(
            bounds_of(&t, t.nodes[0][2]),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
        assert_eq!(
            bounds_of(&t, t.nodes[0][3]),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
    }

    #[test]
    fn pins_on_decisions_fix_all_copies_or_the_held_copy_of_an_interval() {
        let mut src = decay();
        let a = first_param(&src);
        src.parameters[a].role = ParameterRole::Decision(decision(DecisionKind::Piecewise));
        let p = PinTarget::Parameter(a);
        let time = [0.0, 0.5, 1.0];

        let t = transcribe(
            &with_pins(src.clone(), vec![fix(p, HorizonPoint::All, Some(3.0))]),
            &time,
            2,
        )
        .unwrap();
        for id in t.decisions[0].as_ref().unwrap() {
            assert_eq!(bounds_of(&t, *id), (3.0, 3.0));
        }

        // Inside interval 1 a held decision has the value of its end point (ids[interval]).
        let interior = HorizonPoint::Interior {
            interval: 1,
            node: 1,
        };
        let t = transcribe(
            &with_pins(src.clone(), vec![fix(p, interior, Some(3.0))]),
            &time,
            3,
        )
        .unwrap();
        let ids = t.decisions[0].clone().unwrap();
        assert_eq!(bounds_of(&t, ids[1]), (3.0, 3.0));
        assert_eq!(bounds_of(&t, ids[2]), (f64::NEG_INFINITY, f64::INFINITY));

        // A linear decision that moves inside the interval has no value of its own there.
        let mut lin = src.clone();
        let mut spec = decision(DecisionKind::Piecewise);
        spec.linear = true;
        lin.parameters[a].role = ParameterRole::Decision(spec);
        let e =
            transcribe(&with_pins(lin, vec![fix(p, interior, Some(3.0))]), &time, 3).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
        assert_eq!(e.diagnostics[0].feature.as_deref(), Some("conn.position"));
        assert!(
            e.to_string()
                .contains("moves linearly inside interval 1 (MV_TYPE=1)"),
            "{e}"
        );
    }

    #[test]
    fn pins_on_fixed_parameters_set_values_and_reject_what_has_no_meaning() {
        let src = decay();
        let a = first_param(&src);
        let p = PinTarget::Parameter(a);
        let time = [0.0, 0.5, 1.0];
        let value =
            |t: &Transcription, k: usize| t.model.parameters[t.parameters[0][k]].values.clone();

        let t = transcribe(
            &with_pins(src.clone(), vec![fix(p, HorizonPoint::All, Some(0.9))]),
            &time,
            2,
        )
        .unwrap();
        for k in 0..3 {
            assert_eq!(value(&t, k), Values::Scalar(0.9), "copy {k}");
        }
        // `None` keeps the current values.
        let t = transcribe(
            &with_pins(src.clone(), vec![fix(p, HorizonPoint::All, None)]),
            &time,
            2,
        )
        .unwrap();
        for k in 0..3 {
            assert_eq!(value(&t, k), Values::Scalar(0.5), "copy {k}");
        }
        // One grid point.
        let t = transcribe(
            &with_pins(src.clone(), vec![fix(p, HorizonPoint::Grid(1), Some(0.9))]),
            &time,
            2,
        )
        .unwrap();
        assert_eq!(value(&t, 0), Values::Scalar(0.5));
        assert_eq!(value(&t, 1), Values::Scalar(0.9));
        assert_eq!(value(&t, 2), Values::Scalar(0.5));

        let interior = HorizonPoint::Interior {
            interval: 1,
            node: 1,
        };
        let e = transcribe(
            &with_pins(src.clone(), vec![fix(p, interior, Some(0.9))]),
            &time,
            3,
        )
        .unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
        assert!(
            e.to_string()
                .contains("holds its value from the previous grid point inside an interval (A-15)"),
            "{e}"
        );
        let e = transcribe(
            &with_pins(
                src.clone(),
                vec![Pin::Free {
                    target: p,
                    at: HorizonPoint::Grid(1),
                }],
            ),
            &time,
            2,
        )
        .unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
        assert!(
            e.to_string().contains("cannot be freed at single points"),
            "{e}"
        );
    }

    #[test]
    fn tying_two_copies_of_a_parameter_adds_one_zero_row() {
        let src = decay();
        let a = first_param(&src);
        let m = with_pins(
            src.clone(),
            vec![Pin::Equal {
                a: (PinTarget::Parameter(a), HorizonPoint::Grid(1)),
                b: (PinTarget::Parameter(a), HorizonPoint::Grid(2)),
                origin: origin("tie", None),
            }],
        );
        let time = [0.0, 0.5, 1.0];
        let base = transcribe(&src, &time, 2).unwrap();
        let t = transcribe(&m, &time, 2).unwrap();
        assert_eq!(t.model.constraints.len(), base.model.constraints.len() + 1);
        let c = CompiledModel::new(t.model.clone()).unwrap();
        // Residual is a_1 - a_2: zero at the equal values 0.5, non-zero when they differ.
        let x = vec![0.0; t.model.variables.len()];
        let mut p = t.model.parameter_point().unwrap();
        let tie = tie_row(&t);
        assert_eq!(c.evaluate_constraints(&x, &p).unwrap()[tie], 0.0);
        p[t.parameters[0][1].index()] = 0.75;
        assert_eq!(c.evaluate_constraints(&x, &p).unwrap()[tie], 0.25);
    }

    #[test]
    fn ties_need_a_position_on_one_side_and_take_it_for_the_other() {
        let src = decay();
        let (x, y) = {
            let mut it = src.variables.iter();
            (it.next().unwrap().0, it.next().unwrap().0)
        };
        let time = [0.0, 0.5, 1.0];
        let tie = |a, b| Pin::Equal {
            a,
            b,
            origin: origin("tie", None),
        };
        let both_all = with_pins(
            src.clone(),
            vec![tie(
                (PinTarget::Variable(x), HorizonPoint::All),
                (PinTarget::Variable(y), HorizonPoint::All),
            )],
        );
        let e = transcribe(&both_all, &time, 2).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert!(
            e.to_string()
                .contains("a tie between 'x' and 'y' needs a position on at least one side"),
            "{e}"
        );

        // x at grid 1 tied to y "everywhere" means y at grid 1: residual x_1 - y_1.
        let one_all = with_pins(
            src.clone(),
            vec![tie(
                (PinTarget::Variable(x), HorizonPoint::Grid(1)),
                (PinTarget::Variable(y), HorizonPoint::All),
            )],
        );
        let base = transcribe(&src, &time, 2).unwrap();
        let t = transcribe(&one_all, &time, 2).unwrap();
        assert_eq!(t.model.constraints.len(), base.model.constraints.len() + 1);
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let mut v = vec![0.0; t.model.variables.len()];
        v[t.variables[0][1].index()] = 4.0;
        v[t.variables[1][1].index()] = 1.5;
        let p = t.model.parameter_point().unwrap();
        let r = c.evaluate_constraints(&v, &p).unwrap();
        assert_eq!(r[tie_row(&t)], 2.5);
    }

    fn band_control() -> crate::model::ControlSpec {
        crate::model::ControlSpec {
            norm: 1,
            sp: 0.0,
            sphi: 0.5,
            splo: f64::NEG_INFINITY,
            wsp: 0.0,
            wsphi: 1.0,
            wsplo: 1.0,
            tau: 0.0,
            tr_init: 0,
            tr_open: 0.0,
            cost: 0.0,
            weight_start: 0,
            weight_slope: 0.0,
            bias: 0.0,
            tr_start: None,
            tier: None,
            soft_lower: f64::NEG_INFINITY,
            soft_upper: f64::INFINITY,
        }
    }

    fn controlled(spec: crate::model::ControlSpec) -> Transcription {
        let mut src = decay();
        let x = first_var(&src);
        src.controls = vec![Control { var: x, spec }];
        transcribe(&src, &[0.0, 0.5, 1.0], 2).unwrap()
    }

    fn labels(t: &Transcription) -> Vec<String> {
        t.model
            .objectives
            .values()
            .map(|o| o.origin.label.clone())
            .collect()
    }

    /// With tau <= 0 the reference is the target itself at every point, and an infinite end of
    /// the band stays infinite and produces no penalty terms.
    #[test]
    fn instant_references_equal_their_targets_and_infinite_ends_have_no_terms() {
        let t = controlled(band_control());
        assert_eq!(t.references[0][1], vec![0.5; 3]);
        assert_eq!(t.references[0][2], vec![f64::NEG_INFINITY; 3]);
        let l = labels(&t);
        assert_eq!(l, vec!["x [1] band+ cost", "x [2] band+ cost"]);
        // A zero weight removes the upper-side terms as well.
        let mut spec = band_control();
        spec.wsphi = 0.0;
        assert!(labels(&controlled(spec)).is_empty());
    }

    /// TR_INIT > 0 starts the band around y(t_0) = 2 with half-width
    /// tr_open * (sphi - splo) / 2 = 0.5 * 2 / 2 = 0.5, i.e. [1.5, 2.5].
    #[test]
    fn a_finite_band_opens_around_the_initial_value_with_tr_init() {
        let mut spec = band_control();
        spec.splo = -1.0;
        spec.sphi = 1.0;
        spec.tr_init = 2;
        spec.tr_open = 0.5;
        let t = controlled(spec);
        assert_eq!(t.references[0][1][0], 2.0 + 0.5);
        assert_eq!(t.references[0][2][0], 2.0 - 0.5);
        assert_eq!(t.references[0][0][0], 2.0);
    }

    /// The linear cost term is cost * (y + bias) at every step: 2 * ((x_1 + 0.25) + (x_2 + 0.25)).
    #[test]
    fn control_cost_is_linear_in_the_biased_value_at_each_step() {
        let mut spec = band_control();
        spec.wsphi = 0.0;
        spec.cost = 2.0;
        spec.bias = 0.25;
        let t = controlled(spec);
        assert_eq!(labels(&t), vec!["x [1] cost", "x [2] cost"]);
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let mut x = vec![0.0; t.model.variables.len()];
        x[t.variables[0][1].index()] = 1.0;
        x[t.variables[0][2].index()] = 3.0;
        let p = t.model.parameter_point().unwrap();
        assert_eq!(
            c.evaluate_objective(&x, &p).unwrap(),
            2.0 * ((1.0 + 0.25) + (3.0 + 0.25))
        );
    }

    /// NODES = 3 with data at the grid points only (3 values for 5 nodes): one term per step,
    /// weight 1 + slope * min(k, N - 2), N = 3 points: steps 1 and 2 give weights 2 and 2.
    #[test]
    fn grid_point_measurements_are_used_when_nodes_exceed_two() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 2.0, None, None);
        let dx = b.deriv(x);
        let xv = b.var(x);
        let n = b.neg(xv);
        b.equal(dx, n, origin("ode", None));
        let mut spec = spec2();
        spec.slope = 1.0;
        b.set_estimate(x, spec, vec![0.0, 1.0, 2.0], vec![f64::NAN; 3]);
        let t = transcribe(&b.finish(), &[0.0, 1.0, 2.0], 3).unwrap();
        assert_eq!(labels(&t), vec!["x measurement [1]", "x measurement [2]"]);
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let mut v = vec![0.0; t.model.variables.len()];
        v[t.variables[0][1].index()] = 4.0;
        v[t.variables[0][2].index()] = 5.0;
        let p = t.model.parameter_point().unwrap();
        // Weights 1 + 1*min(k, 1) = 2 for k = 1, 2: 2 (4-1)^2 + 2 (5-2)^2 = 18 + 18.
        assert_eq!(c.evaluate_objective(&v, &p).unwrap(), 36.0);
    }

    #[test]
    fn integer_flags_reach_every_copy_after_t0() {
        // Variable: the copies at t_1, t_2 (the t_0 copy is fixed).
        let mut src = decay();
        let x = first_var(&src);
        src.integers.push(PinTarget::Variable(x));
        let t = transcribe(&src, &[0.0, 0.5, 1.0], 2).unwrap();
        let want: Vec<PinTarget> = t.variables[0][1..]
            .iter()
            .map(|&v| PinTarget::Variable(v))
            .collect();
        assert_eq!(t.model.integers, want);
        // Decision parameter: the copies at t_1, t_2 of its decision variable.
        let mut src = decay();
        let a = first_param(&src);
        src.parameters[a].role = ParameterRole::Decision(decision(DecisionKind::Piecewise));
        src.integers.push(PinTarget::Parameter(a));
        let t = transcribe(&src, &[0.0, 0.5, 1.0], 2).unwrap();
        let ids = t.decisions[0].as_ref().unwrap();
        let want: Vec<PinTarget> = ids[1..].iter().map(|&v| PinTarget::Variable(v)).collect();
        assert_eq!(t.model.integers, want);
    }

    #[test]
    fn functions_and_two_argument_tables_are_mapped_to_every_node() {
        let k = vec![-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
        let third = 1.0 / 3.0;
        let ctrl = [-1.0, -third, third, 1.0];
        let c: Vec<f64> = (0..16).map(|i| ctrl[i / 4] * ctrl[i % 4]).collect();
        let table = crate::table::Table::bspline2(k.clone(), k, c, 3, 3).unwrap();
        // y = exp(x) + z(x, 0.5) with z(x, y) = x y, so y = exp(x) + x / 2.
        let mut b = ModelBuilder::new();
        let t = b.add_table(table);
        let x = b.variable("x", 0.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let (xv, yv) = (b.var(x), b.var(y));
        let ex = b.call(crate::expr::Func::Exp, xv);
        let half = b.num(0.5);
        let z = b.table2(t, xv, half);
        let rhs = b.add(ex, z);
        b.equal(yv, rhs, origin("eq", None));
        let src = b.finish();
        let tr = transcribe(&src, &[0.0, 1.0], 2).unwrap();
        assert_eq!(tr.model.tables.len(), 1);
        let c = CompiledModel::new(tr.model.clone()).unwrap();
        let mut v = vec![0.0; tr.model.variables.len()];
        v[tr.variables[0][1].index()] = 0.4;
        v[tr.variables[1][1].index()] = 0.4f64.exp() + 0.2;
        let p = tr.model.parameter_point().unwrap();
        let r = c.evaluate_constraints(&v, &p).unwrap();
        assert!(r.iter().all(|e| e.abs() < 1e-13), "{r:?}");
        let rep = replicate(&src, 2).unwrap();
        assert_eq!(rep.model.tables.len(), 1);
    }

    #[test]
    fn arx_models_need_two_nodes() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        b.recurrence(crate::model::Recurrence {
            output: y,
            terms: vec![(0.5, 1, PinTarget::Variable(x))],
            constant: 0.0,
            origin: origin("arx_1", None),
        });
        let e = transcribe(&b.finish(), &[0.0, 1.0, 2.0], 3).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
        assert_eq!(e.diagnostics[0].feature.as_deref(), Some("obj.arx"));
        assert_eq!(e.diagnostics[0].entity.as_deref(), Some("arx_1"));
        assert!(e.to_string().contains("needs NODES=2, got NODES=3"), "{e}");
    }

    #[test]
    fn fixing_to_the_current_value_and_freeing_a_variable_use_the_right_bounds() {
        let mut src = decay();
        let x = first_var(&src);
        src.variables[x].lower = 0.0;
        src.variables[x].upper = 10.0;
        let time = [0.0, 0.5, 1.0];
        let px = PinTarget::Variable(x);
        // value None: fixed at the copy's own initial value (2.0).
        let t = transcribe(
            &with_pins(src.clone(), vec![fix(px, HorizonPoint::All, None)]),
            &time,
            2,
        )
        .unwrap();
        for id in &t.variables[0] {
            assert_eq!(bounds_of(&t, *id), (2.0, 2.0));
        }
        // Free: the initial point is fixed in the base model and gets the variable's bounds back.
        let base = transcribe(&src, &time, 2).unwrap();
        assert_eq!(bounds_of(&base, base.variables[0][0]), (2.0, 2.0));
        let t = transcribe(
            &with_pins(
                src,
                vec![Pin::Free {
                    target: px,
                    at: HorizonPoint::Grid(0),
                }],
            ),
            &time,
            2,
        )
        .unwrap();
        assert_eq!(bounds_of(&t, t.variables[0][0]), (0.0, 10.0));
    }

    #[test]
    fn a_tie_with_the_position_on_the_left_takes_it_for_the_right_side() {
        let src = decay();
        let (x, y) = {
            let mut it = src.variables.iter();
            (it.next().unwrap().0, it.next().unwrap().0)
        };
        let m = with_pins(
            src,
            vec![Pin::Equal {
                a: (PinTarget::Variable(x), HorizonPoint::All),
                b: (PinTarget::Variable(y), HorizonPoint::Grid(2)),
                origin: origin("tie", None),
            }],
        );
        let t = transcribe(&m, &[0.0, 0.5, 1.0], 2).unwrap();
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let mut v = vec![0.0; t.model.variables.len()];
        v[t.variables[0][2].index()] = 7.0;
        v[t.variables[1][2].index()] = 3.0;
        let p = t.model.parameter_point().unwrap();
        assert_eq!(c.evaluate_constraints(&v, &p).unwrap()[tie_row(&t)], 4.0);
    }

    /// norm 2: w (y - sp)^2 at every step: 3 (x_1 - 1)^2 + 3 (x_2 - 1)^2 with x = (4, 2).
    #[test]
    fn squared_set_point_error_and_warm_started_references() {
        let mut spec = band_control();
        spec.norm = 2;
        spec.sp = 1.0;
        spec.wsp = 3.0;
        let t = controlled(spec);
        assert_eq!(labels(&t), vec!["x [1] set point", "x [2] set point"]);
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let mut x = vec![0.0; t.model.variables.len()];
        x[t.variables[0][1].index()] = 4.0;
        x[t.variables[0][2].index()] = 2.0;
        let p = t.model.parameter_point().unwrap();
        assert_eq!(c.evaluate_objective(&x, &p).unwrap(), 3.0 * 9.0 + 3.0 * 1.0);

        // TR_INIT = 1 with a carried start: the references start there, not at y(t_0).
        let mut spec = band_control();
        spec.norm = 2;
        spec.sp = 1.0;
        spec.wsp = 3.0;
        spec.tr_init = 1;
        spec.tr_start = Some([0.25, 0.5, -0.5]);
        let t = controlled(spec);
        assert_eq!(t.references[0][0][0], 0.25);
        assert_eq!(t.references[0][1][0], 0.5);
        assert_eq!(t.references[0][2][0], -0.5);
    }

    #[test]
    fn collocation_time_and_horizon_shifting() {
        let ct = collocation_time(&[0.0, 1.0, 3.0], 3).unwrap();
        assert_eq!(ct, vec![0.0, 0.5, 1.0, 2.0, 3.0]);
        assert_eq!(split_horizon_tag("x[2.1]"), Some(("x", 2, ".1")));
        assert_eq!(
            split_horizon_tag("equation 1 [3]"),
            Some(("equation 1 ", 3, ""))
        );
        assert_eq!(split_horizon_tag("plain"), None);

        let names: Vec<String> = vec![
            "x[0]".into(),
            "x[1.1]".into(),
            "x[1]".into(),
            "x[2.1]".into(),
            "x[2]".into(),
            "p".into(),
        ];
        let prev = vec![10.0, 11.0, 12.0, 21.0, 22.0, 99.0];
        let shifted = shift_horizon_vector(&names, &prev, 1, 2).unwrap();
        assert_eq!(shifted, vec![10.0, 21.0, 22.0, 21.0, 22.0, 99.0]);

        let cn = shift_collocation_nodes(&[0.0, 1.0, 2.0, 3.0, 4.0], 1, 3, 2.5);
        assert_eq!(cn, vec![2.5, 3.0, 4.0, 4.0, 4.0]);

        let cd = shift_collocation_derivatives(&[1.0, 2.0, 3.0, 4.0], 1, 3);
        assert_eq!(cd, vec![3.0, 4.0, 0.0, 0.0]);
    }
}
