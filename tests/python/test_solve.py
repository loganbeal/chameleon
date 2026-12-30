"""Phase 3: solving GEKKO steady-state models (IMODE 1 and 3) in Rust (roadmap P3).

Every Rust-path test runs under ``isolated_solve`` (contracts §11.6) and checks
``assert_clean``. Reference optima are independent published values (Hock & Schittkowski,
"Test Examples for Nonlinear Programming Codes", 1981) or closed-form solutions.
"""

import math

import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402


# HS071 optimum (Hock & Schittkowski problem 71).
HS071_X = (1.0, 4.742999637, 3.821149984, 1.379408291)
HS071_F = 17.0140172891


@pytest.fixture
def ext():
    """install_extension() for one test; GEKKO's original methods are restored afterwards."""
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _m():
    return GEKKO(remote=False)


def _hs071(m):
    x = [m.Var(v, lb=1, ub=5) for v in (1, 5, 5, 1)]
    m.Equation(x[0] * x[1] * x[2] * x[3] >= 25)
    m.Equation(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 == 40)
    m.Minimize(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    return x


# ---- acceptance through m.solve() ------------------------------------------------------------


def test_hs071_through_m_solve(isolated_solve, ext, capsys):
    m = _m()
    x = _hs071(m)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve()  # default disp=True, debug=1
    out = capsys.readouterr().out
    assert "Successful solution (gekko_rust)" in out
    for xi, ref in zip(x, HS071_X):
        assert isinstance(xi.VALUE.value, list) and len(xi.value) == 1
        assert xi.value.change is False
        assert xi.value[0] == pytest.approx(ref, abs=2e-6)
    o = m.options
    assert o.OBJFCNVAL == pytest.approx(HS071_F, rel=1e-7)
    assert (o.APPSTATUS, o.SOLVESTATUS, o.CYCLECOUNT) == (1, 1, 1)
    assert o.ITERATIONS == m._rust_result.iterations > 0
    assert o.SOLVETIME == m._rust_result.solve_time >= 0
    # KKT diagnostics are exposed (spec Rule 7) and small.
    r = m._rust_result
    assert r.status == "converged" and r.success
    assert r.primal_infeasibility < 1e-6 and r.dual_infeasibility < 1e-6
    assert r.z_lower[0] > 0  # x1 sits on its lower bound
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("ls", ["dense", "sparse", "sparse-static"])
def test_linear_solver_choice(isolated_solve, ext, ls):
    # gekko_rust.solve(..., linear_solver=...) picks the KKT factorization; each reaches HS071.
    m = _m()
    x = _hs071(m)
    r = gekko_rust.solve(m, disp=False, linear_solver=ls)
    assert r.success
    for xi, ref in zip(x, HS071_X):
        assert xi.value[0] == pytest.approx(ref, abs=2e-6)
    with pytest.raises(ValueError):
        gekko_rust.solve(m, disp=False, linear_solver="other")
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("hess", ["exact", "limited-memory", "bfgs"])
def test_hessian_approximation_choice(isolated_solve, ext, hess):
    # gekko_rust.solve(..., hessian_approximation=...) selects exact, L-BFGS or dense BFGS.
    m = _m()
    x = _hs071(m)
    r = gekko_rust.solve(m, disp=False, hessian_approximation=hess)
    assert r.success
    assert r.options["hessian_approximation"] == hess
    for xi, ref in zip(x, HS071_X):
        assert xi.value[0] == pytest.approx(ref, abs=1e-4)
    assert m.options.OBJFCNVAL == pytest.approx(HS071_F, rel=1e-5)
    with pytest.raises(ValueError):
        gekko_rust.solve(m, disp=False, hessian_approximation="other")
    with pytest.raises(ValueError):
        gekko_rust.solve(
            m, disp=False, hessian_approximation="limited-memory", limited_memory_max_history=0
        )
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize(
    "opts,expected",
    [
        (["hessian_approximation limited-memory"], "limited-memory"),
        (
            ["hessian_approximation limited-memory", "limited_memory_max_history 10"],
            "limited-memory",
        ),
        (["hessian_approximation bfgs"], "bfgs"),
        (["hessian_approximation exact"], "exact"),
    ],
)
def test_hessian_approximation_via_solver_options(isolated_solve, ext, opts, expected):
    # m.solver_options accepts IPOPT's hessian_approximation and limited_memory_max_history keys.
    m = _m()
    x = _hs071(m)
    m.solver_options = opts
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m._rust_result.success
    assert m._rust_result.options["hessian_approximation"] == expected
    for xi, ref in zip(x, HS071_X):
        assert xi.value[0] == pytest.approx(ref, abs=1e-4)
    isolated_solve.assert_clean(m)


def test_numeric_solver_option_is_ignored_on_rust_path(isolated_solve, ext):
    # Unpatched GEKKO raises for a numeric SOLVER with an extension (contracts §11.3).
    m = _m()
    _hs071(m)
    m.options.SOLVER = 1
    m.options.SOLVER_EXTENSION = "rust"  # case-insensitive
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    isolated_solve.assert_clean(m)


def test_direct_solve_writes_intermediates_and_parameters(isolated_solve):
    m = _m()
    p = m.Param(3.0)
    x = m.Var(0.5)
    y = m.Var(2.5, lb=1, ub=4)  # y = 1 is also a local minimizer of sin(y)^2 on [1, 4]
    e = m.Intermediate(m.exp(x))
    m.Minimize((e - p) ** 2 + 0.1 * m.sin(y) ** 2)
    res = gekko_rust.solve(m, disp=False)
    assert isinstance(res, gekko_rust.RustSolveResult)
    assert m._rust_result is res
    assert x.value[0] == pytest.approx(math.log(3.0), abs=1e-6)
    assert y.value[0] == pytest.approx(math.pi, abs=1e-5)
    assert e.value[0] == pytest.approx(3.0, abs=1e-6)  # intermediate written back
    assert e.value.change is False
    assert p.value == [3.0] and p.value.change is False
    isolated_solve.assert_clean(m)


def test_failing_intermediate_is_an_evaluation_error_before_solving(isolated_solve):
    # The solver evaluates the whole model, intermediates included, at every point it accepts, so
    # an intermediate that fails at the start is a domain error naming it (not stale values).
    m = _m()
    x = m.Var(0.5)
    m.Equation(x == 0.5)
    m.Intermediate(m.log(x - 1))
    with pytest.raises(gekko_rust.DomainEvaluationError, match="intermediate"):
        gekko_rust.solve(m, disp=False)
    isolated_solve.assert_clean(m)


class _ReportPatch:
    """Compiled model whose solve report says the first intermediate failed (review R-13)."""

    def __init__(self, compiled):
        self._c = compiled

    def __getattr__(self, name):
        return getattr(self._c, name)

    def solve(self, **kw):
        r = dict(self._c.solve(**kw))
        r["intermediates"] = [math.nan] * len(r["intermediates"][:1]) + r["intermediates"][1:]
        r["intermediates_error"] = "log of non-positive value (-0.5) [intermediate i1]"
        return r


def test_failed_intermediate_is_nan_not_stale(isolated_solve, monkeypatch):
    # Review R-13 / A-33: an intermediate the bridge could not evaluate at the solution is
    # written back as NaN with a warning; the others keep their values. (The bridge used to
    # return an empty list, so the write-back silently kept every intermediate's old value.)
    import importlib

    rs = importlib.import_module("gekko_rust.solve")
    real = rs._native.compile_raw
    monkeypatch.setattr(
        rs._native, "compile_raw", lambda raw, purpose: _ReportPatch(real(raw, purpose))
    )
    m = _m()
    x = m.Var(0.5)
    m.Equation(x == 0.5)
    bad = m.Intermediate(x + 1)
    good = m.Intermediate(2 * x)
    bad.value.value = [7.0]  # a stale value that must not survive the solve
    with pytest.warns(RuntimeWarning, match="set to NaN"):
        res = gekko_rust.solve(m, disp=False)
    assert res.success and "intermediate i1" in res.intermediates_error
    assert math.isnan(bad.value[0])
    assert good.value[0] == pytest.approx(1.0, abs=1e-12)
    isolated_solve.assert_clean(m)


def test_solve_report_has_no_intermediate_error_normally(isolated_solve):
    m = _m()
    x = m.Var(0.5)
    m.Equation(x == 2)
    y = m.Intermediate(m.log(x))
    res = gekko_rust.solve(m, disp=False)
    assert res.success and res.intermediates_error is None
    assert y.value[0] == pytest.approx(math.log(2.0), abs=1e-12)
    isolated_solve.assert_clean(m)


def test_imode1_square_system_is_newton(isolated_solve, ext):
    m = _m()
    a, b = m.Var(1), m.Var(4)  # from (1, 1) symmetry keeps a = b, where no solution exists
    m.Equations([a + b == 5, a * b == 6])
    m.options.IMODE = 1
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert sorted((a.value[0], b.value[0])) == [
        pytest.approx(2, abs=1e-8),
        pytest.approx(3, abs=1e-8),
    ]
    assert m.options.OBJFCNVAL == 0.0
    isolated_solve.assert_clean(m)


def test_fv_status_1_is_a_decision_in_imode3(isolated_solve):
    # min (a^2 - 4)^2 + (a - 1.5)^2 ; stationarity 4a(a^2-4) + 2(a-1.5) = 0.
    m = _m()
    a = m.FV(1.0, lb=0, ub=10)
    a.STATUS = 1
    m.Minimize((a**2 - 4) ** 2 + (a - 1.5) ** 2)
    gekko_rust.solve(m, disp=False)
    v = a.value[0]
    assert abs(4 * v * (v * v - 4) + 2 * (v - 1.5)) < 1e-6
    assert v == pytest.approx(1.96995419, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_fv_status_0_and_imode1_status_stay_fixed(isolated_solve):
    for imode, status in ((3, 0), (1, 1)):
        m = _m()
        a = m.FV(2.0)
        a.STATUS = status
        y = m.Var(0)
        m.Equation(y == 3 * a)
        m.options.IMODE = imode
        gekko_rust.solve(m, disp=False)
        assert a.value[0] == 2.0 and y.value[0] == pytest.approx(6.0, abs=1e-8)
        isolated_solve.assert_clean(m)


def test_repeated_solve_warm_starts_and_counts_cycles(isolated_solve):
    m = _m()
    _hs071(m)
    gekko_rust.solve(m, disp=False)
    first = m._rust_result.iterations
    gekko_rust.solve(m, disp=False)
    assert m.options.CYCLECOUNT == 2
    assert m.options.OBJFCNVAL == pytest.approx(HS071_F, rel=1e-7)
    assert m._rust_result.iterations <= first
    isolated_solve.assert_clean(m)


def test_options_map_to_solver_settings(isolated_solve):
    m = _m()
    m.options.RTOL = 1e-9
    m.options.OTOL = 1e-7
    m.options.MAX_ITER = 40
    m.options.MAX_TIME = 5
    assert gekko_rust.solver_options(m) == {"tol": 1e-9, "max_iter": 40, "max_time": 5.0}


# ---- failures are never reported as success ------------------------------------------------


def _infeasible(m):
    x = m.Var(0)
    m.Equations([x >= 2, x <= 1])
    return x


def test_infeasible_raises_and_sets_failing_status(isolated_solve, ext):
    m = _m()
    x = _infeasible(m)
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.SolveError, match="Solution Not Found") as ei:
        m.solve(disp=False)
    assert ei.value.result is m._rust_result and not ei.value.result.success
    assert (m.options.APPSTATUS, m.options.SOLVESTATUS) == (0, 0)  # defaults overwritten
    assert m.options.CYCLECOUNT == 0
    assert x.value == 0  # entity values untouched on failure
    isolated_solve.assert_clean(m)


def test_debug_0_does_not_raise_but_status_fails(isolated_solve, ext):
    m = _m()
    _infeasible(m)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False, debug=0)
    assert (m.options.APPSTATUS, m.options.SOLVESTATUS) == (0, 0)
    assert m._rust_result.status != "converged"
    isolated_solve.assert_clean(m)


def _global_opt(m, start):
    # GEKKO's Global_Optimization.ipynb problem; see crates/gekko-rs-solvers/tests/restoration.rs
    # for the hand analysis (local minima (7,0,0) f=951 and (0,0,8) f=936; (0,4,0) is a strict
    # local minimizer of the infeasibility, violation 9).
    x = [m.Var(v, lb=0) for v in start]
    m.Equation(8 * x[0] + 14 * x[1] + 7 * x[2] == 56)
    m.Equation(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 >= 25)
    m.Minimize(1000 - x[0] ** 2 - 2 * x[1] ** 2 - x[2] ** 2 - x[0] * x[1] - x[0] * x[2])
    return x


def test_restoration_solves_where_interim_stalls(isolated_solve, ext, capsys):
    m = _m()
    x = _global_opt(m, (3, 3, 0))
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=True)
    out = capsys.readouterr().out
    assert "filter method" in out
    assert m.options.APPSTATUS == 1
    # GEKKO ends at (7, 0, 0), f = 951; the adaptive barrier update reaches the better local
    # minimum (0, 0, 8), f = 936 (review N-14). Either is a local minimum.
    point = [round(v.value[0], 5) for v in x]
    assert (
        math.isclose(m.options.OBJFCNVAL, 951.0, rel_tol=1e-7) and point == [7.0, 0.0, 0.0]
    ) or (math.isclose(m.options.OBJFCNVAL, 936.0, rel_tol=1e-7) and point == [0.0, 0.0, 8.0])
    assert all("restoration" in r for r in m._rust_result.log)
    isolated_solve.assert_clean(m)
    m2 = _m()
    _global_opt(m2, (3, 3, 0))
    res = gekko_rust.solve(m2, disp=False, debug=0, algorithm="interim")
    assert res.status == "line_search_failed" and m2.options.APPSTATUS == 0
    isolated_solve.assert_clean(m2)


def test_locally_infeasible_is_a_failure(isolated_solve, ext):
    m = _m()
    x = _global_opt(m, (0, 3, 0))
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.SolveError, match="locally_infeasible"):
        m.solve(disp=False)
    assert (m.options.APPSTATUS, m.options.SOLVESTATUS) == (0, 0)
    assert [v.value for v in x] == [0, 3, 0]  # values untouched on failure
    assert m._rust_result.primal_infeasibility == pytest.approx(9.0, abs=1e-4)
    isolated_solve.assert_clean(m)


def test_unknown_algorithm_is_rejected(isolated_solve):
    m = _m()
    _global_opt(m, (3, 3, 0))
    with pytest.raises(ValueError, match="algorithm"):
        gekko_rust.solve(m, disp=False, algorithm="newton")


def test_max_iter_is_a_failure(isolated_solve):
    m = _m()
    _hs071(m)
    m.options.MAX_ITER = 2
    with pytest.raises(gekko_rust.SolveError):
        gekko_rust.solve(m, disp=False)
    assert m._rust_result.status == "max_iterations"
    assert m.options.APPSTATUS == 0
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize(
    "build, feature",
    [
        (lambda m: setattr(m.options, "IMODE", 10), "imode.10"),
        (lambda m: setattr(m, "solver_options", ["max_iter 10"]), "model.solver_options"),
        (lambda m: setattr(m, "_remote", True), "model.remote_true"),
    ],
)
def test_unsupported_features_raise_before_solving(isolated_solve, ext, build, feature):
    m = _m()
    x = m.Var(1)
    m.Equation(x**2 == 4)
    build(m)
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert feature in [d["feature"] for d in ei.value.diagnostics]
    assert not hasattr(m, "_rust_result")
    assert x.value == 1
    isolated_solve.assert_clean(m)


# ---- GEKKO's default path is unchanged -----------------------------------------------------


def test_default_path_solves_in_rust_without_external_process(isolated_solve, ext):
    m = _m()
    x = m.Var(1)
    m.Equation(x**2 == 4)
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert abs(x.value[0]) == pytest.approx(2.0, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_uninstall_restores_gekko():
    from gekko import GEKKO as G

    orig = (G.solve, G.solver_extension)
    gekko_rust.install_extension()
    gekko_rust.install_extension()  # idempotent
    assert G.solve is not orig[0]
    gekko_rust.uninstall_extension()
    assert (G.solve, G.solver_extension) == orig


# ---- m.sum objects and Connection between two m.Var (A-14) -----------------------------------


def test_m_sum_object_through_m_solve(isolated_solve, ext):
    # min x1² + 2 x2² + 3 x3²  s.t.  sum(x1, x2, x3 + 1, p) = 7 with p = 1 (a parameter input and
    # an expression input, which GEKKO turns into a new variable). Optimum by hand: x = λ (1/2,
    # 1/4, 1/6) with Σx = 5 → λ = 60/11.
    m = _m()
    x = [m.Var(0) for _ in range(3)]
    p = m.Param(1)
    y = m.sum([x[0], x[1], x[2] + 1, p])
    assert any(o.startswith("sum_") for o in m._objects)  # the object form, not an expression
    m.Equation(y == 7)
    m.Minimize(x[0] ** 2 + 2 * x[1] ** 2 + 3 * x[2] ** 2)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    lam = 60 / 11
    for xi, ref in zip(x, (lam / 2, lam / 4, lam / 6)):
        assert xi.value[0] == pytest.approx(ref, abs=1e-6)
    assert y.value[0] == pytest.approx(7.0, abs=1e-6)
    assert m.options.APPSTATUS == 1
    isolated_solve.assert_clean(m)


def test_connection_merges_two_vars(isolated_solve, ext):
    # Connection(a, b): b becomes an alias of a and a keeps its properties (bounds a ≥ 2).
    m = _m()
    a = m.Var(5, lb=2)
    b = m.Var(0, lb=-10)
    m.Connection(a, b)
    m.Minimize((b - 1) ** 2)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert a.value[0] == pytest.approx(2.0, abs=1e-6)
    assert b.value[0] == a.value[0]
    assert m._rust_result.aliases == [(b.name, a.name)]
    assert len(m._rust_result.variable_names) == 1
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("form", ["param", "position"])
def test_unsupported_connections_raise_before_solving(isolated_solve, ext, form):
    m = _m()
    a = m.Var(1)
    if form == "param":
        m.Connection(a, m.Param(2))
        feature = "conn.alias"
    else:
        # A position needs a time horizon; steady state rejects it (A-20).
        m.fix(a, val=1, pos=1)
        feature = "conn.position"
    m.Minimize(a**2)
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as e:
        m.solve(disp=False)
    assert feature in str(e.value) or any(
        d.get("feature") == feature for d in getattr(e.value, "diagnostics", [])
    )
    isolated_solve.assert_clean(m)


def test_unused_one_sided_variable_does_not_diverge(isolated_solve, ext):
    # Review N-01 (2026-12-15): a declared but unused variable with only a lower bound was pushed
    # to infinity by the barrier and the solve ended "diverged". GEKKO (IPOPT, with its
    # linear damping term for one-sided bounds) solves it and leaves w at 8.8e4.
    m = _m()
    a = m.Var(-1.2)
    b = m.Var(1)
    w = m.Var(1, lb=0)
    m.Minimize(100 * (b - a**2) ** 2 + (1 - a) ** 2)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert a.value[0] == pytest.approx(1.0, abs=1e-6)
    assert b.value[0] == pytest.approx(1.0, abs=1e-6)
    assert 0 < w.value[0] < 1e7
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize(
    "step_method, third_order, gate",
    [
        ("newton", "schnabel-frank", "adaptive"),
        ("chebyshev", "exact", "adaptive"),
        ("halley", "exact", "adaptive"),
        ("halley-shamanskii", "exact", "adaptive"),
        ("halley-shamanskii", "schnabel-frank", "adaptive"),
        ("full-halley", "exact", "adaptive"),
        ("halley", "hosu", "always"),
        ("halley", "schnabel-frank", "residual"),
        ("chebyshev", "fd", "ratio"),
    ],
)
def test_higher_order_step_methods_on_hs071(isolated_solve, step_method, third_order, gate):
    m = _m()
    x = _hs071(m)
    res = gekko_rust.solve(
        m,
        disp=False,
        step_method=step_method,
        third_order=third_order,
        higher_order_gate=gate,
    )
    assert res.success
    assert res.options["step_method"] == step_method
    assert res.options["third_order"] == third_order
    if step_method != "newton":
        assert res.halley_accepted > 0
    assert res.objective == pytest.approx(17.0140172891, rel=1e-5)
    assert [v.value[0] for v in x] == pytest.approx(
        [1.0, 4.742999637, 3.821149984, 1.379408291], rel=1e-4
    )
    isolated_solve.assert_clean(m)


def test_default_step_method_is_halley_shamanskii_exact(isolated_solve):
    m = _m()
    _hs071(m)
    res = gekko_rust.solve(m, disp=False)
    assert res.success
    assert res.options["step_method"] == "halley-shamanskii"
    assert res.options["third_order"] == "exact"
    assert res.halley_accepted > 0
    isolated_solve.assert_clean(m)


def test_higher_order_solver_options_and_lbfgs_schnabel_frank(isolated_solve, ext):
    m = _m()
    x = _hs071(m)
    m.solver_options = [
        "hessian_approximation limited-memory",
        "step_method halley",
        "third_order schnabel-frank",
        "third_order_history 4",
        "higher_order_gate adaptive",
    ]
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert m._rust_result.options["hessian_approximation"] == "limited-memory"
    assert m._rust_result.options["step_method"] == "halley"
    assert m._rust_result.options["third_order"] == "schnabel-frank"
    assert [v.value[0] for v in x] == pytest.approx(
        [1.0, 4.742999637, 3.821149984, 1.379408291], rel=1e-4
    )
    isolated_solve.assert_clean(m)


def test_higher_order_invalid_options_raise(isolated_solve):
    m = _m()
    _hs071(m)
    with pytest.raises(ValueError, match="step_method"):
        gekko_rust.solve(m, disp=False, step_method="householder")
    with pytest.raises(ValueError, match="third_order"):
        gekko_rust.solve(m, disp=False, third_order="magic")
    with pytest.raises(gekko_rust.UnsupportedFeatureError):
        gekko_rust.solve(
            m,
            disp=False,
            hessian_approximation="bfgs",
            step_method="halley",
            third_order="hosu",
        )
    with pytest.raises(gekko_rust.UnsupportedFeatureError):
        gekko_rust.solve(m, disp=False, algorithm="interim", step_method="halley")
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("strategy", ["hybrid", "classic", "pdas"])
def test_active_set_strategies_on_hs071(isolated_solve, strategy):
    m = _m()
    x = _hs071(m)
    res = gekko_rust.solve(
        m,
        disp=False,
        algorithm="active-set",
        active_set_strategy=strategy,
        active_set_max_minor=60,
        active_set_soc=True,
    )
    assert res.success
    assert res.options["algorithm"] == "active-set"
    assert res.options["active_set_strategy"] == strategy
    assert res.active_set_stats is not None
    assert res.active_set_stats["minor_iterations"] >= 1
    assert res.active_set_stats["factorizations"] >= 1
    assert res.active_set_stats["active_constraints"] >= 2
    assert res.active_set_stats["semi_active_constraints"] == 0
    assert res.objective == pytest.approx(HS071_F, rel=1e-5)
    assert [v.value[0] for v in x] == pytest.approx(list(HS071_X), rel=1e-4)
    isolated_solve.assert_clean(m)


def test_active_set_via_solver_options(isolated_solve, ext):
    m = _m()
    x = _hs071(m)
    m.solver_options = [
        "algorithm active-set",
        "active_set_strategy pdas",
        "active_set_max_minor 50",
        "active_set_tol 1e-8",
        "active_set_drop_tol 0.1",
        "active_set_soc on",
    ]
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert m._rust_result.options["algorithm"] == "active-set"
    assert m._rust_result.options["active_set_strategy"] == "pdas"
    assert m._rust_result.active_set_stats is not None
    assert [v.value[0] for v in x] == pytest.approx(list(HS071_X), rel=1e-4)
    isolated_solve.assert_clean(m)


def test_active_set_invalid_options_raise(isolated_solve):
    m = _m()
    _hs071(m)
    with pytest.raises(ValueError, match="algorithm"):
        gekko_rust.solve(m, disp=False, algorithm="simplex")
    with pytest.raises(ValueError, match="active_set_strategy"):
        gekko_rust.solve(m, disp=False, algorithm="active-set", active_set_strategy="bogus")
    with pytest.raises(ValueError, match="active_set_max_minor"):
        gekko_rust.solve(m, disp=False, algorithm="active-set", active_set_max_minor=0)
    with pytest.raises(ValueError, match="active_set_tol"):
        gekko_rust.solve(m, disp=False, algorithm="active-set", active_set_tol=0.0)
    with pytest.raises(ValueError, match="active_set_drop_tol"):
        gekko_rust.solve(m, disp=False, algorithm="active-set", active_set_drop_tol=-1.0)
    m2 = _m()
    _hs071(m2)
    m2.solver_options = ["active_set_strategy bogus"]
    with pytest.raises(gekko_rust.UnsupportedFeatureError):
        gekko_rust.solve(m2, disp=False)
    isolated_solve.assert_clean(m)
    isolated_solve.assert_clean(m2)


def test_semi_active_on_hs071(isolated_solve):
    m = _m()
    x = _hs071(m)
    res = gekko_rust.solve(
        m,
        disp=False,
        algorithm="semi-active",
        semi_active_active_tol=1e-3,
        semi_active_inactive_tol=0.1,
        semi_active_enter_tol=1e-2,
        semi_active_max_switches=4,
        semi_active_init_inactive=True,
    )
    assert res.success
    assert res.options["algorithm"] == "semi-active"
    assert res.active_set_stats is not None
    assert res.active_set_stats["factorizations"] >= 1
    assert res.objective == pytest.approx(HS071_F, rel=1e-5)
    assert [v.value[0] for v in x] == pytest.approx(list(HS071_X), rel=1e-4)
    isolated_solve.assert_clean(m)


def test_semi_active_via_solver_options(isolated_solve, ext):
    m = _m()
    x = _hs071(m)
    m.solver_options = [
        "algorithm semi-active",
        "semi_active_active_tol 1e-3",
        "semi_active_inactive_tol 0.2",
        "semi_active_enter_tol 1e-2",
        "semi_active_max_switches 5",
        "semi_active_init_inactive off",
    ]
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert m._rust_result.options["algorithm"] == "semi-active"
    assert m._rust_result.active_set_stats is not None
    assert [v.value[0] for v in x] == pytest.approx(list(HS071_X), rel=1e-4)
    isolated_solve.assert_clean(m)


def test_semi_active_invalid_options_raise(isolated_solve):
    m = _m()
    _hs071(m)
    with pytest.raises(ValueError, match="semi_active_active_tol"):
        gekko_rust.solve(m, disp=False, algorithm="semi-active", semi_active_active_tol=0.0)
    with pytest.raises(ValueError, match="semi_active_inactive_tol"):
        gekko_rust.solve(m, disp=False, algorithm="semi-active", semi_active_inactive_tol=-1.0)
    with pytest.raises(ValueError, match="semi_active_enter_tol"):
        gekko_rust.solve(m, disp=False, algorithm="semi-active", semi_active_enter_tol=0.0)
    with pytest.raises(ValueError, match="semi_active_max_switches"):
        gekko_rust.solve(m, disp=False, algorithm="semi-active", semi_active_max_switches=0)
    m2 = _m()
    _hs071(m2)
    m2.solver_options = ["semi_active_init_inactive maybe"]
    with pytest.raises(gekko_rust.UnsupportedFeatureError):
        gekko_rust.solve(m2, disp=False)
    isolated_solve.assert_clean(m)
    isolated_solve.assert_clean(m2)


