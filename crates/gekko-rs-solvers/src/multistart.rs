//! Opt-in multi-start for continuous models (contracts A-51, docs/numerical/multistart.md).
//!
//! The filter method finds a local optimum. On a nonconvex model the one it reaches depends on
//! the starting point, so different local solvers or starting points can
//! land on different local optima. With `nlp_starts N > 1` (a Rust-only solver
//! option) the model is solved from the user's start and from `N − 1` more points, and the
//! user's answer is kept unless another start converges to an objective lower by more than
//! `1e-6 · max(1, |f|)` (or the user's start does not converge). The answer is still a local
//! optimum: nothing here claims a global one. The starts are deterministic (SplitMix64 with a
//! fixed seed), so a model gives the same answer on every run.
//!
//! This is the classical multi-start method (e.g. A. Törn and A. Žilinskas, "Global
//! Optimization", Lecture Notes in Computer Science 350, Springer 1989, ch. 2; R. Martí,
//! "Multi-start methods", Handbook of Metaheuristics, 2003).

use crate::{solve_from, SolveOptions, SolveReport};
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::ModelError;
use std::time::Instant;

/// What the starts did, for the solve report.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStartStats {
    /// Starts solved (fewer than asked when the time budget ran out).
    pub starts: usize,
    /// Starts that reached a successful status.
    pub converged: usize,
    /// Index of the start whose answer is returned (0 is the user's start).
    pub chosen: usize,
    /// Objective of every start, `None` where it did not succeed.
    pub objectives: Vec<Option<f64>>,
}

/// Half-width of the sampling interval on a side without a bound, relative to `max(1, |x0|)`.
const OPEN_WIDTH: f64 = 10.0;

/// Starting points: `x0` first; then the middle of each variable's sampling interval; then
/// seeded points in it. The interval is the variable's bounds, with a missing bound replaced by
/// `x0 ∓ 10 · max(1, |x0|)`; a fixed variable (`lower == upper`) keeps its value.
pub fn start_points(x0: &[f64], lo: &[f64], hi: &[f64], count: usize) -> Vec<Vec<f64>> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut uniform = || {
        // SplitMix64 (S. Vigna, 2015), top 53 bits as a fraction of 1.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let interval = |i: usize| {
        let c = x0[i].max(lo[i]).min(hi[i]);
        let w = OPEN_WIDTH * c.abs().max(1.0);
        let a = if lo[i].is_finite() { lo[i] } else { c - w };
        let b = if hi[i].is_finite() { hi[i] } else { c + w };
        (a, b)
    };
    let mut out = vec![x0.to_vec()];
    for s in 1..count {
        let x: Vec<f64> = (0..x0.len())
            .map(|i| {
                if lo[i] == hi[i] {
                    return x0[i];
                }
                let u = if s == 1 { 0.5 } else { uniform() };
                let (a, b) = interval(i);
                a + u * (b - a)
            })
            .collect();
        out.push(x);
    }
    out
}

/// Solve `d` from `x0` and from `starts − 1` more points ([`start_points`]); see the module
/// docs for which answer is returned. Its `iterations` are the total over all starts and its
/// message names the start. `starts ≤ 1` is a plain [`solve_from`]. An error from the user's
/// start is returned; an error from another start only drops that start.
pub fn solve_multistart(
    d: &DiffModel,
    x0: &[f64],
    p: &[f64],
    opts: &SolveOptions,
    starts: usize,
) -> Result<(SolveReport, MultiStartStats), ModelError> {
    let start = Instant::now();
    let first = solve_from(d, x0, p, opts)?;
    let mut stats = MultiStartStats {
        starts: 1,
        converged: usize::from(first.status.is_success()),
        chosen: 0,
        objectives: vec![first.status.is_success().then_some(first.objective)],
    };
    if starts <= 1 {
        return Ok((first, stats));
    }
    let (lo, hi): (Vec<f64>, Vec<f64>) = d
        .compiled()
        .model()
        .variables
        .values()
        .map(|v| (v.lower, v.upper))
        .unzip();
    let mut best = first;
    let mut iterations = best.iterations;
    for (k, x) in start_points(x0, &lo, &hi, starts)
        .into_iter()
        .enumerate()
        .skip(1)
    {
        let left = opts.max_time - start.elapsed().as_secs_f64();
        if left <= 0.0 {
            break;
        }
        stats.starts += 1;
        let Ok(r) = solve_from(
            d,
            &x,
            p,
            &SolveOptions {
                max_time: left,
                ..opts.clone()
            },
        ) else {
            stats.objectives.push(None);
            continue;
        };
        iterations += r.iterations;
        let ok = r.status.is_success();
        stats.objectives.push(ok.then_some(r.objective));
        if !ok {
            continue;
        }
        stats.converged += 1;
        let better = !best.status.is_success()
            || r.objective < best.objective - 1e-6 * best.objective.abs().max(1.0);
        if better {
            best = r;
            stats.chosen = k;
        }
    }
    best.iterations = iterations;
    best.message = format!(
        "{} (nlp_starts: start {} of {}, {} converged)",
        best.message,
        stats.chosen + 1,
        stats.starts,
        stats.converged
    );
    Ok((best, stats))
}
