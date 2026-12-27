//! Sequential initialization of a dynamic model (GEKKO `COLDSTART = 2`, docs/numerical/estimation.md
//! "Cold start").
//!
//! GEKKO documents `COLDSTART = 2` as turning the degrees of freedom off and solving the
//! problem as a sequence of smaller blocks (global.rst, COLDSTART). This module does the
//! time-ordered version of that: interval `[t_{k−1}, t_k]` is transcribed and solved alone, from
//! the values the previous interval ended with, and its node values become the starting point of
//! the full simultaneous solve. It only changes where the full solve starts, never the problem it
//! solves, so the answer is checked by the full solve's own convergence test.
//!
//! Every interval is solved with the filter method (`crate::filter`, the method `m.solve()` uses,
//! with feasibility restoration), whatever `opts.algorithm` says, and `opts.max_time` bounds the
//! whole sequence, not each interval (review R-25).

use crate::ipm::{Algorithm, SolveOptions};
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::compile::CompiledModel;
use gekko_rs_core::diag::ModelError;
use gekko_rs_core::model::{Model, ParameterRole, Values};
use gekko_rs_core::transcribe::transcribe;
use std::collections::HashMap;
use std::time::Instant;

/// Outcome of [`sequential_start`].
#[derive(Clone, Debug)]
pub struct SequentialStart {
    /// Starting point for the full transcription of `src` on `time` (all its variables).
    pub x0: Vec<f64>,
    /// Intervals solved before stopping (all of them when `failed_at` is `None`).
    pub intervals: usize,
    /// The interval `k` whose subproblem did not converge (or could not be evaluated); later
    /// intervals keep their values.
    pub failed_at: Option<usize>,
    /// Interior-point iterations over all interval solves (review S-11).
    pub iterations: usize,
    /// Wall-clock seconds of the whole sequence (review S-11).
    pub seconds: f64,
}

fn at(v: &Values, k: usize) -> f64 {
    match v {
        Values::Scalar(x) => *x,
        Values::Trajectory(xs) => xs.get(k).or(xs.last()).copied().unwrap_or(0.0),
    }
}

/// The full transcription's name for a one-interval copy named `name`: the grid suffix `[1]`
/// or `[1.j]` becomes `[k]` or `[k.j]`.
fn rename(name: &str, k: usize) -> Option<String> {
    let open = name.rfind('[')?;
    let inner = name[open + 1..].strip_suffix(']')?;
    let rest = inner.strip_prefix('1')?;
    if !(rest.is_empty() || rest.starts_with('.')) {
        return None;
    }
    Some(format!("{}[{k}{rest}]", &name[..open]))
}

/// Solve `src` one interval at a time on `time` with `nodes` collocation points (decisions held at
/// their given values, objectives, set points and measurements left out) and return the starting
/// point for `full`, the transcription of `src` on the whole grid. Pins are not supported here:
/// with any, `Ok(None)` is returned and the full solve starts from its own initial values.
/// `opts.max_iter` applies to each interval and `opts.max_time` to all of them together; an
/// interval that does not converge, or the time running out, stops the sequence there.
pub fn sequential_start(
    src: &Model,
    time: &[f64],
    nodes: usize,
    full: &Model,
    opts: &SolveOptions,
) -> Result<Option<SequentialStart>, ModelError> {
    if !src.pins.is_empty() || time.len() < 2 {
        return Ok(None);
    }
    let started = Instant::now();
    let mut iterations = 0usize;
    let index: HashMap<&str, usize> = full
        .variables
        .values()
        .enumerate()
        .map(|(i, v)| (v.name.as_str(), i))
        .collect();
    let mut x0: Vec<f64> = full
        .initial_point()
        .expect("transcribed variables are scalar");
    // Current value of every original variable at the start of the next interval.
    let mut cur: Vec<f64> = src.variables.values().map(|v| at(&v.initial, 0)).collect();
    let mut sub = src.clone();
    sub.objectives = Default::default();
    sub.controls.clear();
    sub.estimates.clear();
    for k in 1..time.len() {
        for (i, (id, _)) in src.variables.iter().enumerate() {
            sub.variables[id].initial = Values::Trajectory(vec![cur[i], cur[i]]);
        }
        for (id, q) in src.parameters.iter() {
            let p = &mut sub.parameters[id];
            p.values = match q.role {
                ParameterRole::Decision(d)
                    if d.kind == gekko_rs_core::model::DecisionKind::Constant =>
                {
                    Values::Scalar(at(&q.values, 0))
                }
                _ => Values::Trajectory(vec![at(&q.values, k - 1), at(&q.values, k)]),
            };
            p.role = ParameterRole::Fixed;
        }
        let t = transcribe(&sub, &time[k - 1..=k], nodes)?;
        let d = DiffModel::new(CompiledModel::new(t.model.clone())?);
        let p0 = t.model.parameter_point().expect("scalar parameters");
        let left = opts.max_time - started.elapsed().as_secs_f64();
        let sub_opts = SolveOptions {
            algorithm: Algorithm::Filter,
            log: false,
            max_time: left,
            ..opts.clone()
        };
        // An interval that cannot be evaluated (a domain error on its path) ends the sequence
        // like one that does not converge, instead of failing the whole compilation (review
        // S-11): the full solve then starts from what was computed.
        let report = if left > 0.0 {
            crate::filter::solve(&d, None, &p0, &sub_opts).ok()
        } else {
            None
        };
        iterations += report.as_ref().map_or(0, |r| r.iterations);
        let Some(report) = report.filter(|r| r.status.is_success()) else {
            return Ok(Some(SequentialStart {
                x0,
                intervals: k - 1,
                failed_at: Some(k),
                iterations,
                seconds: started.elapsed().as_secs_f64(),
            }));
        };
        for (j, v) in t.model.variables.values().enumerate() {
            if let Some(i) = rename(&v.name, k).and_then(|n| index.get(n.as_str()).copied()) {
                if full.variables.as_slice()[i].lower < full.variables.as_slice()[i].upper {
                    x0[i] = report.x[j];
                }
            }
        }
        for (i, ids) in t.variables.iter().enumerate() {
            cur[i] = report.x[ids[1].index()];
        }
    }
    Ok(Some(SequentialStart {
        x0,
        intervals: time.len() - 1,
        failed_at: None,
        iterations,
        seconds: started.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gekko_rs_core::builder::origin;
    use gekko_rs_core::ModelBuilder;

    #[test]
    fn renames_interval_copies() {
        assert_eq!(rename("x[1]", 4).as_deref(), Some("x[4]"));
        assert_eq!(rename("$x[1.2]", 3).as_deref(), Some("$x[3.2]"));
        assert_eq!(rename("x[0]", 3), None);
        assert_eq!(rename("x[12]", 3), None);
    }

    #[test]
    fn sequential_start_is_the_implicit_euler_solution() {
        // x' = −x, x(0) = 1, NODES = 2 (implicit Euler): x_k = x_{k−1} / (1 + h).
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let dx = b.deriv(x);
        let xe = b.var(x);
        let rhs = b.neg(xe);
        b.equal(dx, rhs, origin("ode", None));
        let src = b.finish();
        let time = [0.0, 0.5, 1.0, 2.0];
        let t = transcribe(&src, &time, 2).unwrap();
        let s = sequential_start(&src, &time, 2, &t.model, &SolveOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(s.failed_at, None);
        let mut xk = 1.0;
        for k in 1..time.len() {
            xk /= 1.0 + (time[k] - time[k - 1]);
            assert!((s.x0[t.variables[0][k].index()] - xk).abs() < 1e-8);
        }
        // R-25: the interim method is never used for the intervals (same answer when asked for
        // it), and `max_time` bounds the whole sequence.
        let interim = SolveOptions {
            algorithm: Algorithm::Interim,
            ..SolveOptions::default()
        };
        let s2 = sequential_start(&src, &time, 2, &t.model, &interim)
            .unwrap()
            .unwrap();
        assert_eq!(s2.failed_at, None);
        assert_eq!(s2.x0, s.x0);
        let no_time = SolveOptions {
            max_time: 0.0,
            ..SolveOptions::default()
        };
        let s3 = sequential_start(&src, &time, 2, &t.model, &no_time)
            .unwrap()
            .unwrap();
        assert_eq!((s3.intervals, s3.failed_at), (0, Some(1)));
    }

    /// x' = −x + u with the input parameter `u`; returns the model.
    fn forced_decay(values: Values, role: Option<ParameterRole>) -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let u = b.parameter("u", 0.0, None, None);
        b.set_parameter_values(u, values);
        if let Some(r) = role {
            b.set_parameter_role(u, r);
        }
        let dx = b.deriv(x);
        let (xe, ue) = (b.var(x), b.param(u));
        let rhs = b.sub(ue, xe);
        b.equal(dx, rhs, origin("ode", None));
        b.finish()
    }

    #[test]
    fn grid_with_one_point_or_pins_gives_no_sequential_start() {
        let src = forced_decay(Values::Scalar(0.0), None);
        let t = transcribe(&src, &[0.0, 1.0], 2).unwrap();
        let o = SolveOptions::default();
        assert!(sequential_start(&src, &[0.0], 2, &t.model, &o)
            .unwrap()
            .is_none());
        let mut pinned = src.clone();
        use gekko_rs_core::Id;
        pinned.pins.push(gekko_rs_core::model::Pin::Fix {
            target: gekko_rs_core::model::PinTarget::Variable(
                gekko_rs_core::ids::VariableId::from_index(0),
            ),
            at: gekko_rs_core::model::HorizonPoint::Grid(0),
            value: Some(1.0),
        });
        assert!(sequential_start(&pinned, &[0.0, 1.0], 2, &t.model, &o)
            .unwrap()
            .is_none());
    }

    #[test]
    fn input_trajectory_enters_each_interval_at_its_end_point() {
        // Implicit Euler (NODES = 2) with the input at the interval end (A-15):
        // x_k = (x_{k−1} + h_k u_k) / (1 + h_k), u = [0, 1, 1, 2] on [0, 0.5, 1, 2].
        let u = vec![0.0, 1.0, 1.0, 2.0];
        let src = forced_decay(Values::Trajectory(u.clone()), None);
        let time = [0.0, 0.5, 1.0, 2.0];
        let t = transcribe(&src, &time, 2).unwrap();
        let s = sequential_start(&src, &time, 2, &t.model, &SolveOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(s.failed_at, None);
        let mut xk = 1.0;
        for k in 1..time.len() {
            let h = time[k] - time[k - 1];
            xk = (xk + h * u[k]) / (1.0 + h);
            assert!(
                (s.x0[t.variables[0][k].index()] - xk).abs() < 1e-8,
                "k = {k}: {} vs {xk}",
                s.x0[t.variables[0][k].index()]
            );
        }
    }

    #[test]
    fn constant_decision_is_held_over_every_interval() {
        // A constant decision of value 0.5: x_k = (x_{k−1} + 0.5 h) / (1 + h).
        use gekko_rs_core::model::{DecisionKind, DecisionSpec};
        let spec = DecisionSpec {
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
        };
        let src = forced_decay(Values::Scalar(0.5), Some(ParameterRole::Decision(spec)));
        let time = [0.0, 0.5, 1.0, 2.0];
        let t = transcribe(&src, &time, 2).unwrap();
        let s = sequential_start(&src, &time, 2, &t.model, &SolveOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(s.failed_at, None);
        let mut xk = 1.0;
        for k in 1..time.len() {
            let h = time[k] - time[k - 1];
            xk = (xk + 0.5 * h) / (1.0 + h);
            assert!(
                (s.x0[t.variables[0][k].index()] - xk).abs() < 1e-8,
                "k = {k}"
            );
        }
    }
}
