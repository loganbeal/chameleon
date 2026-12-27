//! Branch-and-bound stop reasons, names and failure statuses (`minlp::solve_minlp`) that the
//! default options never reach. Expected values are worked out by hand in the comments.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::diag::ErrorKind;
use gekko_rs_core::ids::VariableId;
use gekko_rs_core::model::{Model, PinTarget, Sense};
use gekko_rs_core::{CompiledModel, Func};
use gekko_rs_solvers::minlp::{solve_minlp, MinlpOptions, MinlpStats, MinlpStop};
use gekko_rs_solvers::{SolveOptions, SolveReport, SolveStatus};

fn run_with(m: Model, mo: &MinlpOptions, so: &SolveOptions) -> (SolveReport, MinlpStats) {
    let p = m.parameter_point().unwrap();
    let x0 = m.initial_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    solve_minlp(&d, &x0, &p, so, mo).unwrap()
}

fn run(m: Model, mo: &MinlpOptions) -> (SolveReport, MinlpStats) {
    run_with(m, mo, &SolveOptions::default())
}

fn int(b: &mut ModelBuilder, name: &str, x0: f64, lo: f64, hi: f64) -> VariableId {
    let v = b.variable(name, x0, Some(lo), Some(hi));
    b.integer(PinTarget::Variable(v));
    v
}

/// min (k − t)² over whole k ∈ [0, 5].
fn nearest(t: f64) -> Model {
    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 0.0, 0.0, 5.0);
    let ke = b.var(k);
    let c = b.num(t);
    let d = b.sub(ke, c);
    let two = b.num(2.0);
    let f = b.pow(d, two);
    b.objective(f, Sense::Minimize, origin("objective", None));
    b.finish()
}

#[test]
fn stop_reasons_have_their_report_names() {
    assert_eq!(MinlpStop::Finished.name(), "finished");
    assert_eq!(MinlpStop::NodeLimit.name(), "node_limit");
    assert_eq!(
        MinlpStop::IncumbentNodeLimit.name(),
        "node_limit_with_integer_solution"
    );
    assert_eq!(MinlpStop::TimeLimit.name(), "time_limit");
    assert_eq!(MinlpStop::Relaxed.name(), "relaxed");
    assert_eq!(MinlpStop::NoIntegers.name(), "no_integers");
}

#[test]
fn model_without_integers_is_one_continuous_solve() {
    // min (y − 0.7)²: no integer variable, one node and one NLP solve, optimum y = 0.7, f = 0.
    let mut b = ModelBuilder::new();
    let y = b.variable("y", 0.0, None, None);
    let ye = b.var(y);
    let c = b.num(0.7);
    let d = b.sub(ye, c);
    let f = b.mul(d, d);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let (r, s) = run(b.finish(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!(s.stop, MinlpStop::NoIntegers);
    assert_eq!((s.nodes, s.nlp_solves), (1, 1));
    assert!(s.integers.is_empty());
    assert!((r.x[0] - 0.7).abs() < 1e-5, "{:?}", r.x);
}

#[test]
fn integer_flag_on_a_parameter_is_ignored() {
    // The only integer entry names a model parameter, which is not a decision: nothing to branch
    // on. min (y − 0.7)² + p with p = 3 gives y = 0.7, f = 3.
    let mut b = ModelBuilder::new();
    let p = b.parameter("p", 3.0, None, None);
    b.integer(PinTarget::Parameter(p));
    let y = b.variable("y", 0.0, None, None);
    let ye = b.var(y);
    let c = b.num(0.7);
    let d = b.sub(ye, c);
    let sq = b.mul(d, d);
    let pe = b.param(p);
    let f = b.add(sq, pe);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let (r, s) = run(b.finish(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!(s.stop, MinlpStop::NoIntegers);
    assert!(s.integers.is_empty());
    assert!((r.objective - 3.0).abs() < 1e-6, "{}", r.objective);
}

#[test]
fn incumbent_node_limit_of_zero_stops_after_the_first_integer_solution() {
    // t = 2.3: the root relaxation is k = 2.3 (fractional). Branching gives k ≤ 2 (objective
    // 0.09) and k ≥ 3 (objective 0.49). The first leaf solved is an integer solution (k = 2,
    // 0.09); with no node allowed after an incumbent the search stops at once.
    let mo = MinlpOptions {
        max_nodes_with_incumbent: 0,
        ..Default::default()
    };
    let (r, s) = run(nearest(2.3), &mo);
    assert_eq!(s.stop, MinlpStop::IncumbentNodeLimit);
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!(r.x[0], 2.0);
    assert!((r.objective - 0.09).abs() < 1e-6, "{}", r.objective);
    assert!(
        r.message.contains("node_limit_with_integer_solution"),
        "{}",
        r.message
    );
}

#[test]
fn negative_time_budget_stops_before_the_first_node() {
    let so = SolveOptions {
        max_time: -1.0,
        ..SolveOptions::default()
    };
    let (r, s) = run_with(nearest(2.3), &MinlpOptions::default(), &so);
    assert_eq!(s.stop, MinlpStop::TimeLimit);
    assert_eq!(s.nodes, 0);
    assert_eq!(r.status, SolveStatus::TimeLimit, "{}", r.message);
    assert!(
        r.message.contains("stopped by the time limit"),
        "{}",
        r.message
    );
}

#[test]
fn unsolved_root_is_reported_as_unresolved_not_infeasible() {
    // k ∈ [0, 5] whole, y free, y − k = 0, min (k − 2.3)² + y² from y = 5, k = 0. With zero NLP
    // iterations the root stops at the start, where the equality is violated by 5: it is
    // neither converged nor infeasible, so the search ends with one unresolved node and must
    // not claim there is no integer solution.
    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 0.0, 0.0, 5.0);
    let y = b.variable("y", 5.0, None, None);
    let (ke, ye) = (b.var(k), b.var(y));
    let diff = b.sub(ye, ke);
    let zero = b.num(0.0);
    b.equal(diff, zero, origin("y = k", None));
    let c = b.num(2.3);
    let d = b.sub(ke, c);
    let two = b.num(2.0);
    let t1 = b.pow(d, two);
    let t2 = b.pow(ye, two);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let mo = MinlpOptions {
        nlp_max_iter: Some(0),
        ..Default::default()
    };
    let (r, s) = run(b.finish(), &mo);
    assert_eq!(s.stop, MinlpStop::Finished);
    assert_eq!(s.unresolved, 1);
    assert_eq!(s.incumbent, None);
    assert_eq!(r.status, SolveStatus::MaxIterations, "{}", r.message);
    assert!(
        r.message
            .contains("1 nodes unresolved (search not exhaustive)"),
        "{}",
        r.message
    );
}

#[test]
fn converged_root_with_unresolved_children_reports_max_iterations() {
    // k whole (free), y continuous, k + y = 3, min (k − 2.5)² + (y − 0.5)² from k = 2.5, y = 0.5.
    // The start is the relaxed optimum (objective 0, equality exact), so the root converges at
    // iteration 0 with fractional k = 2.5. Both children (k ≤ 2, k ≥ 3) need steps, and with
    // zero iterations they stop with violation 0.5 > 1e-6: two unresolved nodes.
    let mut b = ModelBuilder::new();
    let k = b.variable("k", 2.5, None, None);
    b.integer(PinTarget::Variable(k));
    let y = b.variable("y", 0.5, None, None);
    let (ke, ye) = (b.var(k), b.var(y));
    let s = b.add(ke, ye);
    let three = b.num(3.0);
    b.equal(s, three, origin("k + y = 3", None));
    let two = b.num(2.0);
    let ck = b.num(2.5);
    let cy = b.num(0.5);
    let dk = b.sub(ke, ck);
    let dy = b.sub(ye, cy);
    let t1 = b.pow(dk, two);
    let t2 = b.pow(dy, two);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let mo = MinlpOptions {
        nlp_max_iter: Some(0),
        ..Default::default()
    };
    let (r, st) = run(b.finish(), &mo);
    assert_eq!(st.unresolved, 2, "{st:?}");
    assert_eq!(st.incumbent, None);
    assert_eq!(r.status, SolveStatus::MaxIterations, "{}", r.message);
    assert!(
        r.message
            .contains("2 nodes unresolved (search not exhaustive)"),
        "{}",
        r.message
    );
}

#[test]
fn domain_error_at_the_start_with_a_constant_row_is_an_evaluation_error() {
    // k whole in [0, 2]; a fixed variable c = 1 with the constant row c ≤ 2; y starts at −1 and
    // a row ln(y) ≥ −5 cannot be evaluated there. The error is passed on, not turned into a
    // status.
    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 0.0, 0.0, 2.0);
    let c = b.variable("c", 1.0, Some(1.0), Some(1.0));
    let y = b.variable("y", -1.0, None, None);
    let (ke, ce, ye) = (b.var(k), b.var(c), b.var(y));
    let two = b.num(2.0);
    b.less_equal(ce, two, origin("c <= 2", None));
    let ln = b.call(Func::Log, ye);
    let m5 = b.num(-5.0);
    b.greater_equal(ln, m5, origin("log y", None));
    let t = b.num(1.2);
    let d = b.sub(ke, t);
    let t1 = b.pow(d, two);
    let t2 = b.pow(ye, two);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let m = b.finish();
    let p = m.parameter_point().unwrap();
    let x0 = m.initial_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    let raw_opts = SolveOptions {
        domain_guard: false,
        ..SolveOptions::default()
    };
    let e = solve_minlp(&d, &x0, &p, &raw_opts, &MinlpOptions::default()).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::DomainEvaluationError, "{e}");

    // With standard domain protection (default), y >= 0 lets the MINLP solve to its exact optimum
    // k = 1, y = exp(-5).
    let (r, stats) = solve_minlp(
        &d,
        &x0,
        &p,
        &SolveOptions::default(),
        &MinlpOptions::default(),
    )
    .unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!((r.x[0] - 1.0).abs() < 1e-6);
    assert!((r.x[2] - (-5.0f64).exp()).abs() < 1e-5);
    assert!(stats.incumbent.is_some());
}
