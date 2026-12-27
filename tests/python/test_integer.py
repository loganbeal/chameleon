"""Phase 9: integer variables by branch and bound (ADR-0017, contracts A-39).

Every Rust-path test runs under ``isolated_solve`` (contracts §11.6) and checks ``assert_clean``.
Expected values are found by enumerating the whole numbers; the APOPT answers noted in comments
come from local GEKKO (reference environment, 2026-12-11) and agree with them.
"""

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _solve(m, debug=1):
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False, debug=debug)


def _rust(m):
    return m._rust_result


@pytest.mark.parametrize("solver", [1, 3])
def test_imode3_nearest_whole_number(isolated_solve, ext, solver):
    # min (k − 1.7)², k ∈ {0..5}: k = 2, objective 0.09 (APOPT the same). With SOLVER = 3 GEKKO
    # relaxes (k = 1.7); the Rust path never does (SPEC §13.4).
    m = GEKKO(remote=False)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Minimize((k - 1.7) ** 2)
    m.options.SOLVER = solver
    _solve(m)
    assert k.value[0] == 2.0
    assert m.options.OBJFCNVAL == pytest.approx(0.09, abs=1e-8)
    assert m.options.APPSTATUS == 1
    assert _rust(m).minlp["stop"] == "finished"
    isolated_solve.assert_clean(m)


def test_imode3_mixed_integer_quadratic(isolated_solve, ext):
    # min (x − 1.6)² + (k − x)², k ∈ {0..4}: per k the best x is (1.6 + k)/2 and the objective
    # (k − 1.6)²/2, so k = 2, x = 1.8, objective 0.08.
    m = GEKKO(remote=False)
    k = m.Var(4, lb=0, ub=4, integer=True)
    x = m.Var(0)
    m.Minimize((x - 1.6) ** 2 + (k - x) ** 2)
    _solve(m)
    assert k.value[0] == 2.0
    assert x.value[0] == pytest.approx(1.8, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(0.08, abs=1e-8)
    isolated_solve.assert_clean(m)


def test_knapsack_matches_enumeration(isolated_solve, ext):
    v = [10, 13, 7, 8, 4, 9]
    w = [3, 4, 2, 3, 1, 4]
    cap = 9
    best = max(
        sum(v[i] for i in range(6) if mask >> i & 1)
        for mask in range(64)
        if sum(w[i] for i in range(6) if mask >> i & 1) <= cap
    )
    m = GEKKO(remote=False)
    z = [m.Var(0, lb=0, ub=1, integer=True) for _ in range(6)]
    m.Equation(sum(wi * zi for wi, zi in zip(w, z)) <= cap)
    m.Maximize(sum(vi * zi for vi, zi in zip(v, z)))
    _solve(m)
    assert -m.options.OBJFCNVAL == pytest.approx(best, abs=1e-6)
    assert all(zi.value[0] in (0.0, 1.0) for zi in z)
    isolated_solve.assert_clean(m)


def test_imode1_integer_fixed_by_an_equation(isolated_solve, ext):
    m = GEKKO(remote=False)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Equation(k == 2)
    m.options.IMODE = 1
    _solve(m)
    assert k.value[0] == 2.0
    isolated_solve.assert_clean(m)


def test_no_integer_solution_fails(isolated_solve, ext):
    # 2 k = 3 has no whole solution: a failure, never the relaxation k = 1.5.
    m = GEKKO(remote=False)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Equation(2 * k == 3)
    _solve(m, debug=0)
    assert m.options.APPSTATUS == 0
    res = _rust(m)
    assert not res.success
    assert "no integer solution" in res.message
    with pytest.raises(gekko_rust.SolveError):
        _solve(m, debug=1)
    isolated_solve.assert_clean(m)


def test_imode2_integer_per_row(isolated_solve, ext):
    # Rows x = 0.2, 1.7, 2.6: k = 0, 2, 3, objective 0.04 + 0.09 + 0.16 = 0.29 (APOPT the same).
    m = GEKKO(remote=False)
    x = m.Param(value=[0.2, 1.7, 2.6])
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Minimize((k - x) ** 2)
    m.options.IMODE = 2
    _solve(m)
    assert list(k.value) == [0.0, 2.0, 3.0]
    assert m.options.OBJFCNVAL == pytest.approx(0.29, abs=1e-8)
    isolated_solve.assert_clean(m)


def test_imode4_integer_variable(isolated_solve, ext):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 3, 4)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Equation(k == 2)
    m.options.IMODE = 4
    _solve(m)
    assert list(k.value)[1:] == [2.0, 2.0, 2.0]
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("imode", [5, 6])
def test_integer_mv(isolated_solve, ext, imode):
    # min Σ (k − 1.7)² over three intervals with an integer MV and no move cost: k = 2 on each,
    # objective 3 × 0.09 = 0.27 (APOPT the same).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 3, 4)
    k = m.MV(0, lb=0, ub=5, integer=True)
    k.STATUS = 1
    k.DCOST = 0
    m.Minimize((k - 1.7) ** 2)
    m.options.IMODE = imode
    _solve(m)
    assert list(k.value)[1:] == [2.0, 2.0, 2.0]
    assert m.options.OBJFCNVAL == pytest.approx(0.27, abs=1e-8)
    isolated_solve.assert_clean(m)


def test_integer_mv_tracks_a_setpoint(isolated_solve, ext):
    # x' = u with u ∈ {−2..2} whole, x(0) = 0, CV set point 3.5 at t = 1, 2, 3, 4 (squared error):
    # enumeration over the 5⁴ move sequences gives the best integer trajectory.
    import itertools

    sp = 3.5
    best = min(
        sum((xk - sp) ** 2 for xk in np.cumsum(us))
        for us in itertools.product(range(-2, 3), repeat=4)
    )
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    u = m.MV(0, lb=-2, ub=2, integer=True)
    u.STATUS = 1
    u.DCOST = 0
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.Minimize((x - sp) ** 2)
    m.options.IMODE = 6
    _solve(m)
    assert m.options.OBJFCNVAL == pytest.approx(best, abs=1e-6)
    assert all(v == round(v) for v in u.value[1:])
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("imode", [8, 9])
def test_imode8_9_reject_integers(isolated_solve, ext, imode):
    # GEKKO 1.3.3 itself stops with GEKKO in IMODE 8/9 with integer variables (A-39).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 3, 4)
    k = m.MV(0, lb=0, ub=5, integer=True)
    k.STATUS = 1
    m.Minimize((k - 1.7) ** 2)
    m.options.IMODE = imode
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert "entity.integer" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_imode7_integer_set_by_the_equations(isolated_solve, ext):
    # APOPT (2026-12-11): x' = k, k = 2 gives k = 2 and x = 0, 2, 4, 6, 8.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    x = m.Var(0)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Equation(x.dt() == k)
    m.Equation(k == 2)
    m.options.IMODE = 7
    _solve(m)
    assert list(k.value)[1:] == [2.0, 2.0, 2.0, 2.0]
    assert list(x.value) == pytest.approx([0, 2, 4, 6, 8], abs=1e-6)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("solver", [1, 3])
def test_imode7_fractional_integer_fails(isolated_solve, ext, solver):
    # APOPT: x' = −x, k = x fails ("Solution Not Found"); IPOPT (SOLVER 3) relaxes k, which the
    # Rust path never does.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    x = m.Var(5)
    k = m.Var(0, lb=0, ub=10, integer=True)
    m.Equation(x.dt() == -x)
    m.Equation(k == x)
    m.options.IMODE = 7
    m.options.SOLVER = solver
    _solve(m, debug=0)
    assert m.options.APPSTATUS == 0
    assert "not a whole number" in _rust(m).message
    isolated_solve.assert_clean(m)


# ---- APOPT options (A-39) ----------------------------------------------------------------------


def test_minlp_as_nlp_relaxes_only_when_asked(isolated_solve, ext):
    m = GEKKO(remote=False)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Minimize((k - 1.7) ** 2)
    m.solver_options = ["minlp_as_nlp 1"]
    _solve(m)
    assert k.value[0] == pytest.approx(1.7, abs=1e-6)
    assert "relaxed by request" in _rust(m).message
    isolated_solve.assert_clean(m)


def test_minlp_options_from_the_corpus_are_read(isolated_solve, ext):
    # The option block of gekko_examples.ipynb / gekko_18examples.ipynb.
    m = GEKKO(remote=False)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Minimize((k - 1.7) ** 2)
    m.solver_options = [
        "minlp_maximum_iterations 500",
        "minlp_max_iter_with_int_sol 10",
        "minlp_as_nlp 0",
        "nlp_maximum_iterations 50",
        "minlp_branch_method 1",
        "minlp_integer_tol 0.05",
        "minlp_gap_tol 0.01",
    ]
    _solve(m)
    assert k.value[0] == 2.0
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("method", ["1", "2", "3", "4"])
def test_branch_methods_reach_the_enumerated_optimum(isolated_solve, ext, method):
    m = GEKKO(remote=False)
    a = m.Var(0, lb=-5, ub=5, integer=True)
    b = m.Var(0, lb=-5, ub=5, integer=True)
    m.Equation(a**2 + b**2 <= 10)
    m.Minimize((a - 3.4) ** 2 + (b - 1.2) ** 2)
    m.solver_options = [f"minlp_branch_method {method}"]
    _solve(m)
    best = min(
        ((aa - 3.4) ** 2 + (bb - 1.2) ** 2, aa, bb)
        for aa in range(-5, 6)
        for bb in range(-5, 6)
        if aa * aa + bb * bb <= 10
    )
    assert (a.value[0], b.value[0]) == (best[1], best[2])
    isolated_solve.assert_clean(m)


# Review MINLP fuzz seed 249 (2026-12-16): a nonconvex pure-integer model where APOPT finds the
# enumerated optimum (7, 0, 1, 5, 0) at -34.4008 and a search with one start per node stopped at
# (-5, 1, 3, 5, 0), -33.7416: the node x3 <= 1 had its relaxation jump to the x1 = -5 basin.
_C249 = (
    0.21260653837677213,
    1.3706586442956992,
    2.0141411354052687,
    -2.847374524939066,
    -2.8466400027130994,
    -0.5193747973904612,
    0.5668167832912612,
)


def _f249(v1, v2, v3, v4, v5, sq=lambda e: e**2):
    c = _C249
    return (
        -0.5 * sq(v1 - c[0])
        + 2 * sq(v2 - c[1])
        + 2 * sq(v3 - c[2])
        - 0.5 * sq(v4 - c[3])
        + 2 * sq(v5 - c[4])
        + c[5] * v4 * v3
        + c[6] * v5 * v1
    )


def _g249(v1, v2, v3, v4, v5):
    return (
        -0.9816997472547411 * v3 + 0.3749440473346968 * v5 - 0.9075388184449955 * v2
        <= 3.7043801790063546
        and 2.6927303028056153 * v2
        + 0.2608299017733735 * v3
        - 0.1885393892541063 * v4
        + 0.3954110886516453 * v1
        <= 2.342634183602442
    )


@pytest.mark.parametrize("node_starts, expected", [(2, -34.400779122), (1, -33.741569217)])
def test_node_starts_reach_the_enumerated_optimum(isolated_solve, ext, node_starts, expected):
    m = GEKKO(remote=False)
    start = [
        6.6299198051483295,
        3.894485065186588,
        -1.4591544456349013,
        2.195703267642863,
        2.4165519455329894,
    ]
    box = [(-5, 10), (0, 5), (-5, 5), (0, 5), (0, 5)]
    v = [m.Var(s, lb=lo, ub=hi, integer=True) for s, (lo, hi) in zip(start, box)]
    m.Equation(
        -0.9816997472547411 * v[2] + 0.3749440473346968 * v[4] - 0.9075388184449955 * v[1]
        <= 3.7043801790063546
    )
    m.Equation(
        2.6927303028056153 * v[1]
        + 0.2608299017733735 * v[2]
        - 0.1885393892541063 * v[3]
        + 0.3954110886516453 * v[0]
        <= 2.342634183602442
    )
    m.Minimize(_f249(*v))
    m.solver_options = [f"minlp_node_starts {node_starts}"]
    _solve(m)
    import itertools

    best = min(
        (_f249(*c), c)
        for c in itertools.product(*[range(lo, hi + 1) for lo, hi in box])
        if _g249(*c)
    )
    assert best[0] == pytest.approx(-34.400779122, abs=1e-6)
    # Default (2 starts per node once the model shows itself nonconvex): the enumerated optimum.
    # One start per node: the local answer above (kept to show what the option buys).
    assert m.options.OBJFCNVAL == pytest.approx(expected, abs=1e-6)
    if node_starts == 2:
        assert tuple(x.value[0] for x in v) == best[1]
    isolated_solve.assert_clean(m)


def test_unknown_solver_option_is_rejected(isolated_solve, ext):
    m = GEKKO(remote=False)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Minimize((k - 1.7) ** 2)
    m.solver_options = ["minlp_integer_leaves 2"]
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert "model.solver_options" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_node_limit_without_a_solution_fails(isolated_solve, ext):
    m = GEKKO(remote=False)
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Minimize((k - 1.7) ** 2)
    m.solver_options = ["minlp_maximum_iterations 1"]
    _solve(m, debug=0)
    assert m.options.APPSTATUS == 0
    assert _rust(m).minlp["stop"] == "node_limit"
    isolated_solve.assert_clean(m)


# ---- GEKKO objects built on integer variables ------------------------------------------------


def test_max3_min3_per_data_row(isolated_solve, ext):
    # examples/max_function.py: max(p, 16) by a binary switch, min(p, 15) by MPCC, rows
    # p = 10 … 20.
    m = GEKKO(remote=False)
    p = m.Param(value=np.linspace(10, 20, 21))
    y2 = m.min2(p, 15)
    y3 = m.max3(p, 16)
    m.options.IMODE = 2
    _solve(m)
    pv = np.linspace(10, 20, 21)
    assert list(y3.value) == pytest.approx(list(np.maximum(pv, 16)), abs=1e-6)
    y2v = np.array(y2.value)
    exact = np.minimum(pv, 15)
    assert np.all(np.abs(y2v - exact)[pv != 15] < 1e-6)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("x0, expect", [(-2.5, 2.5), (3.0, 3.0)])
def test_abs3(isolated_solve, ext, x0, expect):
    m = GEKKO(remote=False)
    x = m.Param(x0)
    y = m.abs3(x)
    _solve(m)
    assert y.value[0] == pytest.approx(expect, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_sos1_picks_one_value(isolated_solve, ext):
    # examples/test_sos1.py shape: y takes one of the listed values; minimizing y picks the
    # smallest.
    m = GEKKO(remote=False)
    y = m.sos1([19.05, 25.0, 31.75, 38.1, 44.45, 50.8])
    m.Minimize(y)
    _solve(m)
    assert y.value[0] == pytest.approx(19.05, abs=1e-6)
    isolated_solve.assert_clean(m)
