"""Phase 5: dynamic simulation (IMODE 4) through ``m.solve()`` in Rust (roadmap P5).

Every Rust-path test runs under ``isolated_solve`` (contracts §11.6) and checks ``assert_clean``.
Expected values are closed-form solutions of the discretized or exact ODEs
(docs/numerical/collocation.md).
"""

import math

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


def test_hw_collocation_implicit_euler(isolated_solve, ext):
    # GEKKO examples/hw_collocation.py: 5 x' = −x² + u, x(0) = 0, u = 4 on [0, 1]. NODES = 2 is
    # one implicit Euler step: x1² + 5 x1 − 4 = 0.
    m = GEKKO(remote=False)
    m.time = [0, 1]
    u = m.Param(value=4)
    x = m.Var(value=0)
    m.Equation(5 * x.dt() == -(x**2) + u)
    m.options.IMODE = 4
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert len(x.value) == 2 and x.value.change is False
    assert x.value[0] == 0.0
    assert x.value[1] == pytest.approx((-5 + math.sqrt(41)) / 2, abs=1e-8)
    assert list(u.value) == [4.0, 4.0]
    assert m.options.APPSTATUS == 1 and m.options.SOLVESTATUS == 1
    isolated_solve.assert_clean(m)


def test_decay_with_mv_input_and_intermediate(isolated_solve, ext):
    # x' = −x + u with an MV input trajectory held over each interval (zero-order hold, A-15),
    # implicit Euler (NODES = 2): x_k = (x_{k−1} + h u_k) / (1 + h). y = 2 x is an Intermediate.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    u = m.MV(value=[0, 1, 1, 0, 0])
    x = m.SV(value=1)
    y = m.Intermediate(2 * x)
    m.Equation(x.dt() == -x + u)
    m.options.IMODE = 4
    m.options.NODES = 2
    gekko_rust.solve(m, disp=False)
    h, xk, expect = 0.5, 1.0, [1.0]
    for k in range(1, 5):
        xk = (xk + h * u.value[k]) / (1 + h)
        expect.append(xk)
    assert list(x.value) == pytest.approx(expect, abs=1e-8)
    assert list(y.value) == pytest.approx([2 * v for v in expect], abs=1e-8)
    assert m._rust_result.time == pytest.approx(list(m.time))
    isolated_solve.assert_clean(m)


def test_oscillator_high_order(isolated_solve, ext):
    # x' = v, v' = −x on [0, 2π] at NODES = 6 (global order 5): cos t to 1e-6.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2 * np.pi, 41)
    x, v = m.Var(1), m.Var(0)
    m.Equations([x.dt() == v, v.dt() == -x])
    m.options.IMODE = 4
    m.options.NODES = 6
    gekko_rust.solve(m, disp=False)
    assert np.max(np.abs(np.array(list(x.value)) - np.cos(m.time))) < 1e-6
    isolated_solve.assert_clean(m)


def test_measurement_rejected_before_solving(isolated_solve, ext):
    m = GEKKO(remote=False)
    m.time = [0, 0.5]
    u = m.MV()
    y = m.SV()
    m.Equation(5 * y.dt() == -y + u)
    m.options.IMODE = 4
    # An MV's MEAS is supported (test_cycling.py, A-26); an SV's has no specified effect.
    y.MEAS = 2.9
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert "sv.meas" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_wrong_length_trajectory_is_invalid(isolated_solve, ext):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.Param(value=[1, 2])
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.options.IMODE = 4
    with pytest.raises(gekko_rust.ModelError):
        gekko_rust.solve(m, disp=False)
    isolated_solve.assert_clean(m)


# ---- IMODE 6 (dynamic optimization) -----------------------------------------------------------


def test_imode6_mv_reaches_target(isolated_solve, ext):
    # x' = u, x(0) = 0, |u| <= 1, minimize sum over t_1..t_N of (x - 1)^2 (A-3), NODES = 2:
    # u = 1 until x = 1 at t = 1, then 0; objective 0.75^2 + 0.5^2 + 0.25^2 = 0.875.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 9)
    u = m.MV(value=0, lb=-1, ub=1)
    u.STATUS = 1
    u.DCOST = 0
    x = m.Var(value=0)
    m.Equation(x.dt() == u)
    m.Minimize((x - 1) ** 2)
    m.options.IMODE = 6
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    # u_4 = 1 sits on its bound where the objective is only quadratically flat, so at GEKKO's
    # default tolerance (1e-6) the barrier leaves it ~3e-3 inside; u_5 makes up the difference.
    assert list(u.value) == pytest.approx([0, 1, 1, 1, 1, 0, 0, 0, 0], abs=5e-3)
    assert list(x.value)[5:] == pytest.approx([1.0] * 4, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(0.875, abs=1e-5)
    isolated_solve.assert_clean(m)


def test_imode6_fv_is_one_value(isolated_solve, ext):
    # x' = -a x, x(0) = 1, fit x_k = 0.5^k on h = 1 with implicit Euler: a = 1 exactly.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3, 4]
    a = m.FV(value=0.2, lb=0, ub=5)
    a.STATUS = 1
    target = m.Param(value=[0.5**k for k in range(5)])
    x = m.Var(value=1)
    m.Equation(x.dt() == -a * x)
    m.Minimize((x - target) ** 2)
    m.options.IMODE = 6
    m.options.NODES = 2
    gekko_rust.solve(m, disp=False)
    assert list(a.value) == pytest.approx([1.0] * 5, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_imode6_cv_squared_error(isolated_solve, ext):
    # CV_TYPE = 2, SP = 1, WSP = 1, TR_INIT = 0: the same problem as the MV test above written as
    # a set-point objective, sum over t_1..t_N of (x - 1)^2 = 0.875.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 9)
    u = m.MV(value=0, lb=-1, ub=1)
    u.STATUS = 1
    u.DCOST = 0
    x = m.CV(value=0)
    x.STATUS = 1
    x.SP = 1
    x.WSP = 1
    m.Equation(x.dt() == u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    gekko_rust.solve(m, disp=False)
    assert list(x.value)[5:] == pytest.approx([1.0] * 4, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(0.875, abs=1e-5)
    isolated_solve.assert_clean(m)


def test_imode6_cv_dead_band(isolated_solve, ext):
    # CV_TYPE = 1, band [0.5, 1], default WSPLO = 20, x' = u, u <= 1, h = 0.25: x_1 <= 0.25 is the
    # only point that must miss the band, by 0.25, so the objective is 20 * 0.25 = 5.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 1, 5)
    u = m.MV(value=0, lb=-1, ub=1)
    u.STATUS = 1
    u.DCOST = 0
    x = m.CV(value=0)
    x.STATUS = 1
    x.SPHI = 1
    x.SPLO = 0.5
    m.Equation(x.dt() == u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 1
    gekko_rust.solve(m, disp=False)
    xs = list(x.value)
    assert xs[1] == pytest.approx(0.25, abs=1e-5)
    assert all(0.5 - 1e-5 <= v <= 1 + 1e-5 for v in xs[2:])
    assert m.options.OBJFCNVAL == pytest.approx(5.0, abs=1e-4)
    isolated_solve.assert_clean(m)


def test_imode6_cv_reference_trajectory(isolated_solve, ext):
    # CV_TYPE = 2, TR_INIT = 1, TAU = 0.5: the target is TAU r' + r = SP from r(0) = x(0) = 0,
    # discretized like the model (A-18): implicit Euler at NODES = 2, r_k = (r_{k-1} + h/TAU) /
    # (1 + h/TAU). x' = u with u free can follow it exactly at every grid point.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 9)
    u = m.MV(value=0)
    u.STATUS = 1
    u.DCOST = 0
    x = m.CV(value=0)
    x.STATUS = 1
    x.SP = 1
    x.TAU = 0.5
    x.TR_INIT = 1
    m.Equation(x.dt() == u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    gekko_rust.solve(m, disp=False)
    r, z = [0.0], 0.25 / 0.5
    for _ in range(8):
        r.append((r[-1] + z) / (1 + z))
    assert list(x.value) == pytest.approx(r, abs=1e-5)
    assert m.options.OBJFCNVAL == pytest.approx(0.0, abs=1e-8)
    isolated_solve.assert_clean(m)


def test_imode6_cv_weight_start(isolated_solve, ext):
    # CV_WGT_START = 4: GEKKO counts time points from 1, so the weights start at grid point
    # 3 (0-based; review N-04, 2026-12-15). x' = u, |u| <= 1, h = 0.25 reaches x = 1 at t_4, so
    # only x_3 = 0.75 misses SP = 1: objective 4 * 0.25**2 = 0.25, as GEKKO (gekko 1.3.3
    # executable, IPOPT) 0.25 on this model. The earlier expected value 0 counted from 0.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 9)
    u = m.MV(value=0, lb=-1, ub=1)
    u.STATUS = 1
    u.DCOST = 0
    x = m.CV(value=0)
    x.STATUS = 1
    x.SP = 1
    x.WSP = 4
    m.Equation(x.dt() == u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.CV_WGT_START = 4
    gekko_rust.solve(m, disp=False)
    # x_4 = 1 needs u = 1 (its bound) on steps 1..4, where the objective is only quadratically
    # flat, so at the default tolerance the barrier leaves x_4 about 5e-4 short (as in
    # test_imode6_mv_reaches_target).
    assert list(x.value)[4:] == pytest.approx([1.0] * 5, abs=1e-3)
    assert m.options.OBJFCNVAL == pytest.approx(0.25, abs=1e-4)
    isolated_solve.assert_clean(m)


# Non-uniform grid of the 2026-12-15 MPC fuzz (seed 0): first step 0.625.
NONUNIFORM_TIME = [
    0.0,
    0.625,
    0.9,
    0.95,
    1.4,
    1.625,
    1.825,
    1.95,
    2.3,
    2.6,
    3.075,
    3.125,
    3.25,
    3.275,
    3.425,
    3.75,
    3.875,
    3.975,
    4.525,
    4.85,
    5.0,
]


@pytest.mark.parametrize(
    "option, value, u0, y0, sp, expected_objective",
    [
        ("DMAX", 0.5, 0.0, 0.0, 3.0, 1860.8614),
        ("DMAXHI", 0.5, 0.0, 0.0, 3.0, 1860.8614),
        ("DMAXLO", -0.5, 5.0, 5.0, 0.5, 5244.3953),
    ],
)
def test_imode6_move_limit_scales_with_step_length(
    isolated_solve, ext, option, value, u0, y0, sp, expected_objective
):
    # GEKKO limits the move at step k to DMAX * h_k / h_1 (review N-03, 2026-12-15): on this
    # grid the first moves are 0.5, 0.22 (= 0.5 * 0.275 / 0.625) and 0.04. Objectives are those
    # of the gekko 1.3.3 GEKKO executable (IPOPT) on the same model; a limit of DMAX at every
    # step gave 1133.20, 1144.94 and 3629.14.
    m = GEKKO(remote=False)
    m.time = np.array(NONUNIFORM_TIME)
    u = m.MV(value=u0, lb=0, ub=5)
    u.STATUS = 1
    setattr(u, option, value)
    y = m.CV(value=y0)
    y.STATUS = 1
    y.SP = sp
    m.Equation(3 * y.dt() == -y + u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    gekko_rust.solve(m, disp=False)
    h = np.diff(NONUNIFORM_TIME)
    moves = np.abs(np.diff(u.value))
    assert np.all(moves <= abs(value) * h / h[0] + 1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(expected_objective, rel=1e-6)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize(
    "nodes, power, expected_objective",
    [
        (4, 2, 4.6003656),
        (4, 3, 4.40053853),
        (5, 2, 5.9638716),
        (5, 3, 5.69579753),
    ],
)
def test_mv_type_1_interpolates_at_rounded_lobatto_points(
    isolated_solve, ext, nodes, power, expected_objective
):
    # MV_TYPE = 1 (A-49): GEKKO interpolates an MV inside a step at the Gauss-Lobatto points
    # rounded to three decimals (0.276, 0.724 at NODES = 4), also for a fixed MV (STATUS = 0).
    # With u = 0, 1, 1 and the objective u**p summed over the nodes after t_0, step 1 gives
    # sum_j w_j**p and step 2 gives NODES - 1. GEKKO objectives (gekko 1.3.3 executable,
    # IPOPT, review fuzz 2026-12-16; about 1e-5 of barrier offset); the exact points give 4.6000
    # and 4.4000 at NODES = 4.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.MV(value=[0, 1, 1])
    x = m.Var(0)
    m.Equation(x.dt() == 0)
    m.Minimize(u**power)
    m.options.IMODE = 6
    m.options.NODES = nodes
    m.options.MV_TYPE = 1
    gekko_rust.solve(m, disp=False)
    assert m.options.OBJFCNVAL == pytest.approx(expected_objective, abs=3e-5)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("imode", [4, 7])
def test_mv_type_1_fixed_mv_moves_linearly_in_simulation(isolated_solve, ext, imode):
    # A fixed MV with MV_TYPE = 1 is interpolated in IMODE 4 as well (A-49): x' = u with
    # u = 0, 1, 1 gives x(2) = 1 + (0.276 + 0.724) / 2 rounded by the collocation, GEKKO
    # 1.4998534 at NODES = 4 (a held u gave 1.1667). IMODE 7 integrates the same ramp exactly.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.MV(value=[0, 1, 1])
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.options.IMODE = imode
    m.options.NODES = 4
    m.options.MV_TYPE = 1
    gekko_rust.solve(m, disp=False)
    expected = 1.4998534 if imode == 4 else 1.5
    assert x.value[-1] == pytest.approx(expected, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_imode6_mv_type_1_nodes_4(isolated_solve, ext):
    # Review N-08 (2026-12-15): MV_TYPE = 1 at NODES = 4 was 1e-4 to 1e-3 off GEKKO. Reduced
    # fuzz case; GEKKO (gekko 1.3.3 executable, IPOPT) 24.08304488, exact Lobatto points 24.0548.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 5, 6)
    u = m.MV(value=0, lb=0, ub=5)
    u.STATUS = 1
    y = m.CV(value=0)
    y.STATUS = 1
    y.SP = 1
    m.Equation(y.dt() == -y + 0.5 * u)
    m.options.IMODE = 6
    m.options.NODES = 4
    m.options.MV_TYPE = 1
    m.options.CV_TYPE = 2
    gekko_rust.solve(m, disp=False)
    assert m.options.OBJFCNVAL == pytest.approx(24.08304488, rel=1e-7)
    assert list(u.value) == pytest.approx(
        [0.0, 4.7924775381, 0.63051670583, 2.6614750098, 1.6439790221, 2.3027790607], abs=1e-5
    )
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("tr_open", [0.0, 1.0])
def test_imode6_cv_trajectory_opening(isolated_solve, ext, tr_open):
    # CV_TYPE = 1, TR_INIT = 1: the band starts around x(0) = 0 with width TR_OPEN * (SPHI - SPLO)
    # and each edge follows TAU r' + r = SPHI (SPLO), implicit Euler at NODES = 2. With the input
    # held at 0, x stays 0, so the objective is WSPLO * sum_k max(0, r_lo,k).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 9)
    u = m.MV(value=0)
    x = m.CV(value=0)
    x.STATUS = 1
    x.SPHI, x.SPLO = 1.5, 0.5
    x.TAU = 0.5
    x.TR_INIT = 1
    x.TR_OPEN = tr_open
    m.Equation(x.dt() == u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 1
    gekko_rust.solve(m, disp=False)
    z, r, f = 0.25 / 0.5, -0.5 * tr_open * 1.0, 0.0
    for _ in range(8):
        r = 0.5 + (r - 0.5) / (1 + z)
        f += 20 * max(0.0, r)
    assert m.options.OBJFCNVAL == pytest.approx(f, abs=1e-5)
    isolated_solve.assert_clean(m)


# ---- fix / free / position connections, periodic, sign2, MEAS (contracts A-20 to A-22) -------


def test_free_initial_and_fix_final(isolated_solve, ext):
    # x' = 1 with the initial value freed and the final value fixed to 5 (gekko.py free_initial,
    # fix_final): x(t) = 5 - (T - t), so x(0) = 1 on [0, 4].
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    x = m.Var(value=0)
    m.Equation(x.dt() == 1)
    m.free_initial(x)
    m.fix_final(x, 5.0)
    m.options.IMODE = 4
    gekko_rust.solve(m, disp=False)
    assert list(x.value) == pytest.approx([1, 2, 3, 4, 5], abs=1e-8)
    isolated_solve.assert_clean(m)


def test_fix_at_position_zero_sets_the_initial_value(isolated_solve, ext):
    # m.fix(x, val, pos=0) writes p(0).n(end) and the csv value at index 0: the initial value
    # becomes 500 (e2e/benchmark_jennings_test.py). x' = -x, implicit Euler: x_k = 500 / 2^k.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3]
    x = m.Var(value=4)
    m.Equation(x.dt() == -x)
    m.fix(x, val=500, pos=0)
    m.options.IMODE = 4
    gekko_rust.solve(m, disp=False)
    assert list(x.value) == pytest.approx([500, 250, 125, 62.5], rel=1e-9)
    isolated_solve.assert_clean(m)


def test_fv_tied_to_final_value(isolated_solve, ext):
    # Connection(p, x, pos2='end') with an FV decision (fishing_optimization_test.py): p = x(T).
    # x' = u with u in [0, 1] and Maximize(p) gives u = 1 and p = T = 3.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 3, 7)
    u = m.MV(value=0, lb=0, ub=1)
    u.STATUS = 1
    u.DCOST = 0
    p = m.FV(value=0)
    p.STATUS = 1
    x = m.Var(value=0)
    m.Equation(x.dt() == u)
    m.Connection(p, x, pos2="end")
    m.Maximize(p)
    m.options.IMODE = 6
    gekko_rust.solve(m, disp=False)
    assert p.value[0] == pytest.approx(3.0, abs=1e-5)
    assert x.value[-1] == pytest.approx(3.0, abs=1e-5)
    isolated_solve.assert_clean(m)


def test_freed_parameter_becomes_a_decision(isolated_solve, ext):
    # m.free(p) on a Param: the solver chooses p at every point. x' = p, x(0) = 0, p in [-2, 2],
    # minimize sum (x_k - 1)^2 over k >= 1: x_1 = 1 needs p_1 = 1 (h = 1), then p = 0.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3]
    p = m.Param(value=0, lb=-2, ub=2)
    x = m.Var(value=0)
    m.Equation(x.dt() == p)
    m.Minimize((x - 1) ** 2)
    m.free(p)
    m.options.IMODE = 6
    gekko_rust.solve(m, disp=False)
    assert list(x.value) == pytest.approx([0, 1, 1, 1], abs=1e-6)
    assert list(p.value)[1:] == pytest.approx([1, 0, 0], abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(0.0, abs=1e-8)
    isolated_solve.assert_clean(m)


def test_free_of_an_mv_over_the_horizon_is_rejected(isolated_solve, ext):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.MV(value=0)
    x = m.Var(value=0)
    m.Equation(x.dt() == u)
    m.free(u)
    m.options.IMODE = 6
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert "conn.free" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_steady_state_fix_and_free(isolated_solve, ext):
    # IMODE 3: m.fix(x, val=3) pins x; m.free(q) makes the parameter q a variable (q^2 = 4, q >= 0).
    m = GEKKO(remote=False)
    x = m.Var(value=0)
    q = m.Param(value=1, lb=0)
    m.free(q)
    m.fix(x, val=3)
    m.Equation(q**2 == 4)
    m.Minimize((x - 5) ** 2)
    m.options.IMODE = 3
    gekko_rust.solve(m, disp=False)
    assert x.value[0] == pytest.approx(3.0, abs=1e-8)
    assert q.value[0] == pytest.approx(2.0, abs=1e-8)
    isolated_solve.assert_clean(m)


def test_position_in_steady_state_is_rejected(isolated_solve, ext):
    m = GEKKO(remote=False)
    x = m.Var(value=0)
    m.Equation(x == 1)
    m.fix(x, val=1, pos=2)
    m.options.IMODE = 3
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert "conn.position" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_periodic_fv_rate_is_zero(isolated_solve, ext):
    # m.periodic(x): x(T) = x(0) with x(0) still fixed. x' = p with an FV p: p T = 0, so p = 0.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    p = m.FV(value=0.7, lb=-1, ub=1)
    p.STATUS = 1
    x = m.Var(value=1)
    m.Equation(x.dt() == p)
    m.periodic(x)
    m.Minimize((p - 0.7) ** 2)
    m.options.IMODE = 6
    gekko_rust.solve(m, disp=False)
    assert p.value[0] == pytest.approx(0.0, abs=1e-7)
    assert list(x.value) == pytest.approx([1.0] * 5, abs=1e-7)
    assert m.options.OBJFCNVAL == pytest.approx(4 * 0.49, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_periodic_mv_returns_to_its_start(isolated_solve, ext):
    # An MV made periodic ends at its current value u(0) = 1 (examples/periodic_test.py).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 3, 4)
    u = m.MV(value=1, lb=0, ub=5)
    u.STATUS = 1
    u.DCOST = 0
    m.periodic(u)
    m.Maximize(u)
    m.options.IMODE = 6
    gekko_rust.solve(m, disp=False)
    assert list(u.value) == pytest.approx([1, 5, 5, 1], abs=1e-5)
    isolated_solve.assert_clean(m)


def test_sign2_switches_at_zero(isolated_solve, ext):
    # m.sign2: y = sign(x) through x = s_b - s_a and the complementarity objective
    # s_a (1 + y) + s_b (1 - y) (A-21); examples/test_if2.py.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 10, 11)
    t = m.Var(value=0)
    m.Equation(t.dt() == 1)
    y = m.sign2(t - 4.5)
    m.options.IMODE = 6
    gekko_rust.solve(m, disp=False)
    expect = [-1.0] * 4 + [1.0] * 6
    assert list(y.value)[1:] == pytest.approx(expect, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(0.0, abs=1e-5)
    isolated_solve.assert_clean(m)


def _cv_model(meas):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    u = m.MV(value=0, lb=-1, ub=1)
    u.STATUS = 1
    x = m.CV(value=0)
    x.STATUS = 1
    x.FSTATUS = 1
    x.SP = 1
    if meas is not None:
        x.MEAS = meas
    m.Equation(x.dt() == u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    return m, x


def test_cv_measurement_before_first_solve_has_no_effect(isolated_solve, ext):
    # A-22: before the first solve GEKKO leaves BIAS at 0 and starts the CV from its value
    # (hw_LMPC.py, hw_NMPC.py, mpc_closedloop.py, mpc_nonlinear.py). Later solves apply the
    # measurement through BIAS (A-26): test_cycling.py::test_cv_bias_in_control.
    m0, x0 = _cv_model(None)
    gekko_rust.solve(m0, disp=False)
    m1, x1 = _cv_model(0.3)
    gekko_rust.solve(m1, disp=False)
    assert list(x1.value) == pytest.approx(list(x0.value), abs=1e-12)
    assert m1.options.OBJFCNVAL == pytest.approx(m0.options.OBJFCNVAL, abs=1e-12)
    isolated_solve.assert_clean(m0)
    isolated_solve.assert_clean(m1)


@pytest.mark.parametrize("dense", [False, True])
def test_state_space_with_e_matrix(isolated_solve, ext, dense):
    # m.state_space(A, B, C, D, E): 2 x' = -x + u, y = 3 x + 0.5 u (ADR-0009). IMODE 4 with u = 1
    # held, implicit Euler: x_k = (2 x_{k-1} + h u) / (2 + h).
    m = GEKKO(remote=False)
    x, y, u = m.state_space([[-1.0]], [[1.0]], [[3.0]], D=[[0.5]], E=[[2.0]], dense=dense)
    m.time = np.linspace(0, 2, 5)
    u[0].value = 1.0
    x[0].value = 0.0
    m.options.IMODE = 4
    gekko_rust.solve(m, disp=False)
    h, xk, xs = 0.5, 0.0, [0.0]
    for _ in range(4):
        xk = (2 * xk + h) / (2 + h)
        xs.append(xk)
    assert list(x[0].value) == pytest.approx(xs, abs=1e-10)
    assert list(y[0].value)[1:] == pytest.approx([3 * v + 0.5 for v in xs[1:]], abs=1e-10)
    isolated_solve.assert_clean(m)


def test_state_space_flight_control_matches_reference(isolated_solve, ext):
    # Boeing 747 state-space flight control model: objective 3.184558767,
    # elevator moves [-0.9525, 0, 0.2757, 0.0034, 0...].
    A = [
        [-0.003, 0.039, 0, -0.322],
        [-0.065, -0.319, 7.74, 0],
        [0.020, -0.101, -0.429, 0],
        [0, 0, 1, 0],
    ]
    B = [[0.01, 1], [-0.18, -0.04], [-1.16, 0.598], [0, 0]]
    C = [[1, 0, 0, 0], [0, -1, 0, 7.74]]
    m = GEKKO(remote=False)
    x, y, u = m.state_space(A, B, C)
    m.time = np.linspace(0, 10, 11)
    m.options.IMODE = 6
    m.options.NODES = 2
    for ui in u:
        ui.LOWER, ui.UPPER, ui.DCOST, ui.STATUS = -5, 5, 1, 1
    y[0].TAU, y[1].TAU = 5, 8
    y[0].TR_INIT = y[1].TR_INIT = 2
    y[0].SPHI, y[0].SPLO, y[1].SPHI, y[1].SPLO = -8.5, -9.5, 5.4, 4.6
    y[0].STATUS = y[1].STATUS = 1
    gekko_rust.solve(m, disp=False)
    assert m.options.OBJFCNVAL == pytest.approx(3.184558767, rel=1e-5)
    assert list(u[0].value) == pytest.approx(
        [0.0, -0.9525, -0.9525, -0.6768] + [-0.6734] * 7, abs=1e-4
    )
    isolated_solve.assert_clean(m)


def test_state_space_matrices_missing_is_reported(isolated_solve, ext):
    m = GEKKO(remote=False)
    x, y, u = m.state_space([[-1.0]], [[1.0]], [[1.0]])
    m.time = [0, 1]
    m.options.IMODE = 4
    os_path = m._path
    import os

    os.remove(os.path.join(os_path, m._objects[0].split(" = ")[0] + ".a.txt"))
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert any(".a.txt is missing" in d["message"] for d in ei.value.diagnostics)
    isolated_solve.assert_clean(m)


# ---- IMODE 4 retry from the sequential start (A-31) --------------------------------------------


def _vdp(m, horizon, npts):
    m.time = np.linspace(0, horizon, npts)
    x1 = m.Var(value=2.0)
    x2 = m.Var(value=0.0)
    m.Equation(x1.dt() == x2)
    m.Equation(x2.dt() == (1 - x1**2) * x2 - x1)
    m.options.IMODE = 4
    m.options.NODES = 2
    return x1, x2


def _vdp_implicit_euler(horizon, npts):
    # Independent reference: the same NODES = 2 (implicit Euler) discretization, stepped one
    # interval at a time with Newton's method on the 2x2 step equations.
    h = horizon / (npts - 1)
    xs = [np.array([2.0, 0.0])]
    for _ in range(npts - 1):
        prev = xs[-1]
        z = prev.copy()
        for _ in range(50):
            a, b = z
            r = np.array([a - prev[0] - h * b, b - prev[1] - h * ((1 - a * a) * b - a)])
            jac = np.array([[1.0, -h], [-h * (-2 * a * b - 1), 1 - h * (1 - a * a)]])
            dz = np.linalg.solve(jac, -r)
            z = z + dz
            if np.max(np.abs(dz)) < 1e-14:
                break
        xs.append(z)
    return np.array(xs)


def test_imode4_locally_infeasible_retries_from_sequential_start(isolated_solve, ext, capsys):
    # Van der Pol (mu = 1) on [0, 20], 201 points: under classic Newton the simultaneous solve from
    # GEKKO's constant start ends locally_infeasible; one retry from the COLDSTART = 2 sequential
    # start solves the same problem (A-31). GEKKO solves it directly (115 IPOPT iterations,
    # bench/README.md), as does the default basin-gated Halley-Shamanskii solver.
    m = GEKKO(remote=False)
    x1, x2 = _vdp(m, 20.0, 201)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = ["step_method newton"]
    m.solve(disp=True)
    res = m._rust_result
    assert res.success and res.retry is not None
    assert res.retry["first_status"] == "locally_infeasible"
    assert res.retry["sequential"] == (200, None)
    assert res.iterations >= res.retry["first_iterations"]
    assert "retried once from the sequential start (A-31)" in capsys.readouterr().out
    # The solve stops at step residuals below tol = 1e-6 (here 9.5e-7); over 200 steps of this
    # oscillator they propagate to about 5e-6 in the states, so 1e-4 is a safe bound.
    ref = _vdp_implicit_euler(20.0, 201)
    assert np.max(np.abs(np.array(x1.value) - ref[:, 0])) < 1e-4
    assert np.max(np.abs(np.array(x2.value) - ref[:, 1])) < 1e-4
    assert m.options.APPSTATUS == 1
    assert m.options.COLDSTART == 0  # the user's option is not changed
    isolated_solve.assert_clean(m)

    # Default Halley-Shamanskii solves the exact same problem directly without needing a retry.
    m_hs = GEKKO(remote=False)
    hx1, hx2 = _vdp(m_hs, 20.0, 201)
    m_hs.options.SOLVER_EXTENSION = "RUST"
    m_hs.solve(disp=False)
    assert m_hs._rust_result.success and m_hs._rust_result.retry is None
    assert np.max(np.abs(np.array(hx1.value) - ref[:, 0])) < 1e-4
    assert np.max(np.abs(np.array(hx2.value) - ref[:, 1])) < 1e-4
    isolated_solve.assert_clean(m_hs)


def test_imode4_retry_shares_the_iteration_and_time_budget(isolated_solve):
    # Review R-14: the retry gets only what the first solve left of MAX_ITER and MAX_TIME. Driven
    # through the adapter's retry function with a stand-in first report, so the budget left over
    # is exact rather than timing-dependent.
    import importlib

    rs = importlib.import_module("gekko_rust.solve")
    from gekko_rust.model_adapter import extract

    m = GEKKO(remote=False)
    _vdp(m, 20.0, 201)
    raw = extract(m)
    compiled = gekko_rust._native.compile_raw(raw, "solve")
    opts = {"tol": 1e-6, "max_iter": 100, "max_time": 60.0}
    first = {"status": "locally_infeasible", "iterations": 100, "solve_time": 0.1}
    assert rs._sequential_retry(raw, compiled, first, opts, "auto") is None  # no iterations left
    first = dict(first, iterations=27, solve_time=60.0)
    assert rs._sequential_retry(raw, compiled, first, opts, "auto") is None  # no time left
    # A sliver of time: the sequential start itself is cut off at its first interval and the
    # first report is kept, with the time spent counted.
    first = dict(first, solve_time=60.0 - 1e-9)
    report, retry = rs._sequential_retry(raw, compiled, first, opts, "auto")
    assert report is first
    assert retry["sequential"] == (0, 1) and retry["sequential_status"] == "time_limit"
    assert retry["extra_iterations"] == 0 and retry["extra_solve_time"] > 0
    # Enough budget: the retry solves, and its iterations stay within what was left.
    first = dict(first, solve_time=0.1)
    report, retry = rs._sequential_retry(raw, compiled, first, opts, "auto")
    assert report["success"] and retry["sequential"] == (200, None)
    assert report["iterations"] + retry["extra_iterations"] - 27 <= 100 - 27
    isolated_solve.assert_clean(m)


def test_imode4_no_retry_when_first_solve_converges_or_coldstart_2(isolated_solve, ext):
    m = GEKKO(remote=False)
    _vdp(m, 5.0, 51)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m._rust_result.retry is None
    m = GEKKO(remote=False)
    _vdp(m, 20.0, 201)
    m.options.COLDSTART = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m._rust_result.retry is None and m._rust_result.cold_start == (200, None)
    isolated_solve.assert_clean(m)


def test_sensitivity_rejected_in_dynamic_modes(isolated_solve, ext):
    # GEKKO numbers the rows of a dynamic mode by its own discretization (A-44).
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    k = m.FV(0.5)
    x = m.Var(1)
    m.Equation(x.dt() == -k * x)
    m.options.IMODE = 4
    m.options.SENSITIVITY = 1
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert "opt.sensitivity" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_imode6_bryson_denham_converges(isolated_solve, ext):
    # examples/benchmark_Bryson_Denham.ipynb: GEKKO IPOPT (adaptive μ) reaches 4.00795716
    # in 21 iterations. The monotone barrier update needed 180 iterations and two restorations,
    # and stopped at MAX_ITER once κ_d was added (review N-14).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 1, 101)
    x1 = m.Var(0, ub=1 / 9)
    x2 = m.Var(1)
    u = m.Var(-6)
    x3 = m.Var(0)
    p = np.zeros(101)
    p[-1] = 1
    final = m.Param(p)
    m.Equation(x1.dt() == x2)
    m.Equation(x2.dt() == u)
    m.Equation(x3.dt() == u**2)
    m.Minimize(final * 1e5 * x1**2)
    m.Minimize(final * 1e5 * (x2 + 1) ** 2)
    m.Minimize(final * 0.5 * x3)
    m.options.IMODE = 6
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert m.options.OBJFCNVAL == pytest.approx(4.00795716, abs=1e-5)
    assert m._rust_result.iterations <= 60
    isolated_solve.assert_clean(m)
