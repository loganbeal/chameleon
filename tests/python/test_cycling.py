"""Phase 7: cycling (repeated m.solve() calls) through the Rust backend.

TIME_SHIFT, MEAS on an FV/MV, CV BIAS in IMODE 6 and the IMODE 5 measurement window, as in
docs/numerical/estimation.md "Cycling" (contracts A-26). Expected values are closed forms or an
equivalent single solve. Every test runs under ``isolated_solve`` (contracts §11.6).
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


def _decay(m):
    m.time = [0, 0.5, 1.0]
    x = m.Var(value=1.0)
    m.Equation(x.dt() == -x)
    m.options.IMODE = 4
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    return x


def test_time_shift_continues_the_simulation(isolated_solve, ext):
    # Implicit Euler (NODES = 2): x_k = x_{k-1} / (1 + h). The second solve starts at the first
    # solve's x(t_1) (TIME_SHIFT = 1, values not set by the user).
    m = GEKKO(remote=False)
    x = _decay(m)
    m.solve(disp=False)
    m.solve(disp=False)
    r = 1 / 1.5
    assert list(x.value) == pytest.approx([r, r**2, r**3], rel=1e-9)
    assert m.options.CYCLECOUNT == 2
    isolated_solve.assert_clean(m)


def test_time_shift_zero_and_user_values(isolated_solve, ext):
    m = GEKKO(remote=False)
    x = _decay(m)
    m.options.TIME_SHIFT = 0
    m.solve(disp=False)
    m.solve(disp=False)
    assert x.value[0] == pytest.approx(1.0)  # no shift: starts from the old x(t_0)
    m.options.TIME_SHIFT = 1
    x.value = 2.0  # set by the user: used as given, not shifted
    m.solve(disp=False)
    assert list(x.value) == pytest.approx([2.0, 2 / 1.5, 2 / 1.5**2], rel=1e-9)
    isolated_solve.assert_clean(m)


def test_mv_meas_in_simulation(isolated_solve, ext):
    # x' = u − x. MEAS replaces an unchanged MV over the horizon (IMODE 4); a value the user
    # sets wins over MEAS, which is then cleared.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.MV(value=0.0)
    x = m.Var(value=0.0)
    m.Equation(x.dt() == u - x)
    m.options.IMODE = 4
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    u.MEAS = 5.0
    m.solve(disp=False)  # u was created with a value: change flag set, MEAS dropped
    assert list(u.value) == pytest.approx([0, 0, 0]) and u.MEAS is None
    u.MEAS = 4.0
    m.solve(disp=False)
    assert list(u.value) == pytest.approx([4.0, 4.0, 4.0])
    # x_k = (x_{k-1} + h u) / (1 + h), h = 1, from x_0 = 0 (the shifted x(t_1) of solve 1)
    assert list(x.value) == pytest.approx([0.0, 2.0, 3.0], abs=1e-9)
    isolated_solve.assert_clean(m)


def test_fv_meas_in_simulation(isolated_solve, ext):
    # An FV's MEAS replaces its unchanged value over the whole horizon (IMODE 4, A-26), like an
    # MV's. x' = p − x, implicit Euler with h = 1 from the shifted x(t_1) of solve 1 (= 0).
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    p = m.FV(value=0.0)
    x = m.Var(value=0.0)
    m.Equation(x.dt() == p - x)
    m.options.IMODE = 4
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    p.MEAS = 2.0
    m.solve(disp=False)
    assert list(p.value) == pytest.approx([2.0, 2.0, 2.0])
    assert list(x.value) == pytest.approx([0.0, 1.0, 1.5], abs=1e-9)
    isolated_solve.assert_clean(m)


def _mpc(sphi, splo):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    u = m.MV(value=0, lb=-10, ub=10)
    u.STATUS = 1
    u.DCOST = 0.1
    y = m.CV(value=0.0)
    y.STATUS = 1
    y.SPHI, y.SPLO = sphi, splo
    m.Equation(y.dt() == -y + u)
    m.options.IMODE = 6
    m.options.NODES = 2
    m.options.CV_TYPE = 1
    m.options.SOLVER_EXTENSION = "RUST"
    return m, u, y


def test_cv_bias_in_control(isolated_solve, ext):
    # Second solve: BIAS = MEAS − y(t_0) after the shift, and the objective sees y + BIAS. The
    # same objective comes from one fresh solve with the band moved by −BIAS (A-26).
    m, u, y = _mpc(1.1, 0.9)
    m.solve(disp=False)
    y0 = y.value[1]
    y.MEAS = y0 + 0.3
    m.solve(disp=False)
    assert y.BIAS == pytest.approx(0.3, abs=1e-9)
    f_cycle = m.options.OBJFCNVAL

    m2, u2, y2 = _mpc(1.1 - 0.3, 0.9 - 0.3)
    y2.value = y0
    u2.value = u.value[0]
    m2.solve(disp=False)
    # Two solves that each stop at tol = 1e-6 (adaptive barrier update, review N-14).
    assert f_cycle == pytest.approx(m2.options.OBJFCNVAL, rel=1e-5)
    assert list(y.value) == pytest.approx(list(y2.value), abs=1e-6)  # reported unbiased
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("fstatus", [None, 0])
def test_mv_decision_t0_after_a_cycle(isolated_solve, ext, fstatus):
    # IMODE 6, MV decision: with FSTATUS = 1 (default) u(t_0) keeps its measured value, here the
    # first solve's 0, as hw_NMPC.py's Tc(t_0) = 300 on every cycle; with FSTATUS = 0 it is the
    # first solve's u(t_1), shifted (mpc_closedloop.py, hw_LMPC.py). A-26.
    m, u, _ = _mpc(1.1, 0.9)
    if fstatus is not None:
        u.FSTATUS = fstatus
    m.solve(disp=False)
    u1 = u.value[1]
    assert abs(u1) > 0.1
    m.solve(disp=False)
    assert u.value[0] == pytest.approx(0.0 if fstatus is None else u1, abs=1e-9)
    isolated_solve.assert_clean(m)


def test_unmonitored_cv_starts_from_its_measurement_in_control(isolated_solve, ext):
    # IMODE 6, a CV with STATUS = 0: after the first solve its MEAS becomes its value at t_0 and
    # BIAS stays 0 (hw_NMPC.py's Ca on every recorded cycle, A-26). z' = −z, implicit Euler, h = 0.5.
    m, _, _ = _mpc(1.1, 0.9)
    z = m.CV(value=1.0)
    z.FSTATUS = 1
    m.Equation(z.dt() == -z)
    m.solve(disp=False)
    z.MEAS = 5.0
    m.solve(disp=False)
    assert z.value[0] == pytest.approx(5.0)
    assert z.value[1] == pytest.approx(5.0 / 1.5, rel=1e-9)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("tr_init", [1, 2])
def test_reference_trajectory_continues_with_tr_init_1(isolated_solve, ext, tr_init):
    # IMODE 6, nothing to decide: y' = −y, implicit Euler (NODES = 2, h = 0.5), so y_k = y_0 / 1.5^k
    # and a trajectory τ r' + r = target (τ = 1) gives r_k = target + (r_0 − target) / 1.5^k. The
    # objective is Σ_k max(0, y_k − r_hi,k) + max(0, r_lo,k − y_k), k = 1..4. TR_INIT = 2 starts the
    # band at y(t_0) ± 0.1 on every solve; TR_INIT = 1 on the first two only, and on the third
    # continues the second solve's band from its value at t_1 (A-28, hw_NMPC.py).
    m = GEKKO(remote=False)
    m.time = [0, 0.5, 1.0, 1.5, 2.0]
    y = m.CV(value=1.0)
    m.Equation(y.dt() == -y)
    y.STATUS = 1
    y.FSTATUS = 0
    y.SPHI, y.SPLO = 0.6, 0.4
    y.WSPHI = y.WSPLO = 1.0
    y.TR_INIT = tr_init
    y.TAU = 1.0
    m.options.IMODE = 6
    m.options.NODES = 2
    m.options.CV_TYPE = 1
    m.options.SOLVER_EXTENSION = "RUST"

    def band(y0, start, k):
        return 0.6 + (start + 0.1 - 0.6) / 1.5**k, 0.4 + (start - 0.1 - 0.4) / 1.5**k

    def objective(y0, start):
        f = 0.0
        for k in range(1, 5):
            hi, lo = band(y0, start, k)
            yk = y0 / 1.5**k
            f += max(0.0, yk - hi) + max(0.0, lo - yk)
        return f

    for n in range(3):
        m.solve(disp=False)
        y0 = 1.5**-n  # each solve starts at the previous y(t_1)
        if tr_init == 1 and n == 2:
            start = 0.5 + (1.5**-1 - 0.5) / 1.5  # the second solve's band center at t_1
        else:
            start = y0
        assert y.value[0] == pytest.approx(y0, rel=1e-12)
        # Slack variables of the ℓ₁ band stop at the solver tolerance (RTOL = 1e-6).
        assert m.options.OBJFCNVAL == pytest.approx(objective(y0, start), rel=1e-5, abs=1e-6)
    isolated_solve.assert_clean(m)


def _mhe():
    # y = p at every point; the fit chooses one p. EV_TYPE = 2: WMEAS (p − ŷ)² + WMODEL (p − prior)².
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3]
    p = m.FV(value=0)
    p.STATUS = 1
    y = m.CV()
    m.Equation(y == p)
    m.options.IMODE = 5
    m.options.EV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    return m, p, y


def test_mhe_window_moves_and_takes_meas(isolated_solve, ext):
    m, p, y = _mhe()
    y.value = [1.0, 2.0, 3.0, 4.0]
    m.solve(disp=False)
    assert p.value[0] == pytest.approx(3.0, abs=1e-7)  # mean of t_1..t_3: 2, 3, 4
    y.MEAS = 10.0
    m.solve(disp=False)
    # window = [2, 3, 4, 4] moved, MEAS at t_3 -> [2, 3, 4, 10]; prior = moved solution = 3.
    w = np.array([3.0, 4.0, 10.0])
    p_ref = (20 * w.sum() + 2 * 3 * 3.0) / (20 * 3 + 2 * 3)
    assert p.value[0] == pytest.approx(p_ref, rel=1e-7)
    f_ref = 20 * np.sum((p_ref - w) ** 2) + 2 * 3 * (p_ref - 3.0) ** 2
    assert m.options.OBJFCNVAL == pytest.approx(f_ref, rel=1e-7)
    isolated_solve.assert_clean(m)


def test_mhe_window_at_interior_nodes(isolated_solve, ext):
    # A-27, NODES = 3: the window has a slot at every collocation node. The first solve has data
    # at the grid points only (p = mean of 2, 3, 4). On the second, the old grid slots move one
    # interval toward t_0, each takes the solution (3) as its prior where it had data, and the
    # new interval's interior node copies the grid point before it (measurement 4, prior 3);
    # t_N gets MEAS = 10 and the previous solution at t_N as prior. Nodes t_1..t_3 then carry
    # (ŷ, prior) = (-, -), (3, 3), (-, -), (4, 3), (4, 3), (10, 3).
    m, p, y = _mhe()
    m.options.NODES = 3
    y.value = [1.0, 2.0, 3.0, 4.0]
    m.solve(disp=False)
    assert p.value[0] == pytest.approx(3.0, abs=1e-7)
    y.MEAS = 10.0
    m.solve(disp=False)
    w = np.array([3.0, 4.0, 4.0, 10.0])
    p_ref = (20 * w.sum() + 2 * 3.0 * len(w)) / (22 * len(w))
    assert p.value[0] == pytest.approx(p_ref, rel=1e-7)
    f_ref = 20 * np.sum((p_ref - w) ** 2) + 2 * len(w) * (p_ref - 3.0) ** 2
    assert m.options.OBJFCNVAL == pytest.approx(f_ref, rel=1e-7)
    isolated_solve.assert_clean(m)


def test_mhe_meas_with_new_values_leaves_newest_point_empty(isolated_solve, ext):
    # GEKKO writes the text "measurement" into the csv cell at t_N and clears MEAS when the user
    # also set the values, so t_N has no measurement and no prior (mhe_example.py call 1, A-26).
    m, p, y = _mhe()
    y.value = [1.0, 2.0, 3.0, 4.0]
    y.MEAS = 100.0
    m.solve(disp=False)
    assert p.value[0] == pytest.approx(2.5, abs=1e-7)  # t_1, t_2 only
    assert m.options.OBJFCNVAL == pytest.approx(22 * 0.5, rel=1e-7)
    assert y.MEAS is None
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize(
    "imode,cls,feature",
    [(3, "MV", "mv.meas"), (3, "CV", "cv.meas"), (4, "SV", "sv.meas")],
)
def test_meas_rejected_where_unspecified(isolated_solve, ext, imode, cls, feature):
    m = GEKKO(remote=False)
    if imode != 3:
        m.time = [0, 1]
    e = getattr(m, cls)(value=1.0)
    e.MEAS = 2.0
    x = m.Var()
    m.Equation(x == e)
    m.options.IMODE = imode
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert feature in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_square_simulation_stops_when_feasible(isolated_solve):
    # filter-line-search.md deviation 6: a square dynamic simulation stops as converged once
    # its primal feasibility is within tolerance.
    m = GEKKO(remote=False)
    m.time = np.linspace(0.0, 2.0, 11)
    m.options.IMODE = 4
    m.options.NODES = 3
    x = m.Var(value=1.0)
    m.Equation(x.dt() == -0.5 * x)
    res = gekko_rust.solve(m, disp=False, linear_solver="dense")
    assert res.status == "converged", res.message
    assert res.primal_infeasibility <= 1e-6
    assert x.value[-1] == pytest.approx(np.exp(-1.0), rel=1e-2)
    isolated_solve.assert_clean(m)


def test_collocation_and_dual_warm_start_speeds_up_nonlinear_mpc(isolated_solve, ext):
    # Nonlinear MPC with NODES=3: warm-starting interior collocation nodes, derivatives, and
    # duals across sequential cycles reaches the exact same optimum in fewer iterations than
    # solving from a cold start (COLDSTART=0 vs cleared warm state).
    def build_model():
        m = GEKKO(remote=False)
        m.time = np.linspace(0.0, 4.0, 17)
        u = m.MV(value=0.0, lb=-3.0, ub=3.0)
        u.STATUS = 1
        u.DCOST = 0.05
        u.FSTATUS = 0
        x = m.CV(value=0.0)
        x.STATUS = 1
        x.SP = 1.5
        x.WSP = 10.0
        x.FSTATUS = 1
        m.Equation(x.dt() == -0.5 * x - 0.2 * x**3 + u)
        m.options.IMODE = 6
        m.options.NODES = 3
        m.options.CV_TYPE = 2
        m.options.SOLVER_EXTENSION = "RUST"
        return m, u, x

    m_warm, u_warm, x_warm = build_model()
    m_cold, u_cold, x_cold = build_model()

    m_warm.solve(disp=False)
    m_cold.solve(disp=False)

    # Cycle 2 with a small measurement update: warm model keeps collocation + dual warm start;
    # cold model clears warm-start metadata while keeping the same shifted grid values.
    meas = x_warm.value[1] + 0.02
    x_warm.MEAS = meas
    x_cold.MEAS = meas
    m_cold.__dict__.pop("_gekko_rust_warm", None)

    m_warm.solve(disp=False)
    m_cold.solve(disp=False)

    assert m_warm._rust_result.success
    assert m_cold._rust_result.success
    assert m_warm.options.OBJFCNVAL == pytest.approx(m_cold.options.OBJFCNVAL, rel=1e-5, abs=1e-6)
    assert list(u_warm.value) == pytest.approx(list(u_cold.value), abs=1e-4)
    assert list(x_warm.value) == pytest.approx(list(x_cold.value), abs=1e-4)
    assert m_warm._rust_result.iterations <= m_cold._rust_result.iterations
    isolated_solve.assert_clean(m_warm)
    isolated_solve.assert_clean(m_cold)
