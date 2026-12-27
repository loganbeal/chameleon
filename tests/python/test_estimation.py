"""Phase 7: estimation (IMODE 2 and 5) and COLDSTART through ``m.solve()`` in Rust.

Every Rust-path test runs under ``isolated_solve`` (contracts §11.6) and checks ``assert_clean``.
Expected values come from independent computations (closed forms, NumPy/SciPy fits of the same
discretized problem); the semantics are docs/numerical/estimation.md (contracts A-23 to A-25).
"""

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402

optimize = pytest.importorskip("scipy.optimize")


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


XM = np.array([0, 1, 2, 3, 4, 5.0])
YM = np.array([0.1, 0.2, 0.3, 0.5, 0.8, 2.0])


def test_imode2_regression_matches_least_squares(isolated_solve, ext):
    # GEKKO examples/test_vsum.py without vsum: y = 0.1 exp(a x), one FV for all rows, CV fitted
    # with EV_TYPE = 2. Objective (WMEAS + WMODEL) Σ (y_k − ŷ_k)² = 22 SSE: the prior is the CV's
    # values, which are also the measurements (A-23, A-24).
    m = GEKKO(remote=False)
    x = m.Param(value=XM)
    a = m.FV()
    a.STATUS = 1
    y = m.CV(value=YM)
    y.FSTATUS = 1
    m.Equation(y == 0.1 * m.exp(a * x))
    m.options.IMODE = 2
    m.options.EV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)

    def sse(a):
        return float(np.sum((0.1 * np.exp(a * XM) - YM) ** 2))

    ref = optimize.minimize_scalar(sse, bounds=(0, 2), method="bounded", options={"xatol": 1e-12})
    assert a.value[0] == pytest.approx(ref.x, rel=1e-7)
    assert m.options.OBJFCNVAL == pytest.approx(22 * ref.fun, rel=1e-7)
    assert len(y.value) == 6 and len(a.value) == 6
    assert list(y.value) == pytest.approx(list(0.1 * np.exp(ref.x * XM)), rel=1e-6)
    assert m.options.APPSTATUS == 1
    isolated_solve.assert_clean(m)


def test_imode2_mv_per_row(isolated_solve, ext):
    # An MV with STATUS = 1 is one free value per row: y = u x fits every row exactly.
    m = GEKKO(remote=False)
    x = m.Param(value=[1.0, 2.0, 4.0])
    u = m.MV(value=0)
    u.STATUS = 1
    y = m.CV(value=[3.0, 2.0, 2.0])
    y.FSTATUS = 1
    m.Equation(y == u * x)
    m.options.IMODE = 2
    m.options.EV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert list(u.value) == pytest.approx([3.0, 1.0, 0.5], abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(0.0, abs=1e-8)
    isolated_solve.assert_clean(m)


def test_imode2_without_decisions_is_a_simulation_per_row(isolated_solve, ext):
    # No degrees of freedom: the CV is fitted (FSTATUS defaults to 1, A-24), but y = p² fixes it,
    # so each row is solved alone; the objective is the constant EV_TYPE = 1 cost
    # Σ 20 max(|y − ŷ| − MEAS_GAP/2, 0) + 2 |y − ŷ| with MEAS_GAP = 1e-3 (A-24).
    m = GEKKO(remote=False)
    p = m.Param(value=[1.0, 2.0, 3.0])
    y = m.CV(value=[9.0, 9.0, 9.0])
    m.Equation(y == p**2)
    m.options.IMODE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert list(y.value) == pytest.approx([1.0, 4.0, 9.0], abs=1e-8)
    err = np.array([8.0, 5.0, 0.0])
    f_ref = np.sum(20 * np.maximum(err - 5e-4, 0) + 2 * err)
    assert m.options.OBJFCNVAL == pytest.approx(f_ref, rel=1e-6)
    isolated_solve.assert_clean(m)


def test_imode5_decay_rate_l2(isolated_solve, ext):
    # x' = −k x with x(0) fixed, NODES = 2 (implicit Euler): x_k = x_{k−1} / (1 + h_k k). The fit
    # minimizes (20 + 2) Σ_{k ≥ 1} (x_k − ŷ_k)² (t_0 is fixed and left out, A-24).
    t = [0, 0.1, 0.2, 0.4, 0.8, 1]
    xd = [2.0, 1.6, 1.2, 0.7, 0.3, 0.15]
    m = GEKKO(remote=False)
    m.time = t
    x = m.CV(value=xd)
    x.FSTATUS = 1
    k = m.FV(value=1)
    k.STATUS = 1
    m.Equation(x.dt() == -k * x)
    m.options.IMODE = 5
    m.options.EV_TYPE = 2
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)

    def path(kk):
        out, v = [2.0], 2.0
        for i in range(1, len(t)):
            v = v / (1 + (t[i] - t[i - 1]) * kk)
            out.append(v)
        return np.array(out)

    def sse(kk):
        return float(np.sum((path(kk)[1:] - np.array(xd[1:])) ** 2))

    ref = optimize.minimize_scalar(sse, bounds=(0, 10), method="bounded", options={"xatol": 1e-12})
    assert k.value[0] == pytest.approx(ref.x, rel=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(22 * ref.fun, rel=1e-6)
    assert list(x.value) == pytest.approx(list(path(ref.x)), rel=1e-6)
    isolated_solve.assert_clean(m)


def test_imode5_l1_dead_band(isolated_solve, ext):
    # y = p with measurements 1 and 3 at t_1, t_2 and MEAS_GAP = 1: the band is ŷ ± 0.5 (A-24),
    # so every p in [1.5, 2.5] costs WMEAS · 1 = 20 (a band of ± 1 would cost 0 at p = 2), plus
    # WMODEL (|p − 1| + |p − 3|) = 4 toward the prior (the same values).
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    p = m.FV(value=2.2)
    p.STATUS = 1
    y = m.CV(value=[0.0, 1.0, 3.0])
    y.FSTATUS = 1
    y.MEAS_GAP = 1.0
    m.Equation(y == p)
    m.options.IMODE = 5
    m.options.EV_TYPE = 1
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.OBJFCNVAL == pytest.approx(24.0, rel=1e-6)
    assert 1.5 - 1e-6 <= p.value[0] <= 2.5 + 1e-6
    isolated_solve.assert_clean(m)


def test_coldstart_turns_decisions_off(isolated_solve, ext):
    # COLDSTART = 1: STATUS is off for that solve, then COLDSTART is reset to 0 (A-25).
    m = GEKKO(remote=False)
    u = m.FV(value=1.0)
    u.STATUS = 1
    x = m.Var()
    m.Equation(x == u)
    m.Minimize((x - 3) ** 2)
    m.options.IMODE = 3
    m.options.COLDSTART = 1
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert u.value[0] == pytest.approx(1.0) and x.value[0] == pytest.approx(1.0)
    assert m.options.COLDSTART == 0
    m.solve(disp=False)
    assert u.value[0] == pytest.approx(3.0, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_coldstart_2_sequential_start_simulation(isolated_solve, ext):
    # COLDSTART = 2 starts from an interval-by-interval solve; the answer is the same simulation.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 9)
    x = m.Var(value=1.0)
    m.Equation(x.dt() == -(x**2))
    m.options.IMODE = 4
    m.options.NODES = 2
    m.options.COLDSTART = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m._rust_result.cold_start == (8, None)
    v, h = 1.0, 0.25
    for i in range(1, 9):
        v = (-1 + np.sqrt(1 + 4 * h * v)) / (2 * h)  # h x² + x − x_prev = 0
        assert x.value[i] == pytest.approx(v, rel=1e-6)
    assert m.options.COLDSTART == 0
    isolated_solve.assert_clean(m)


def test_coldstart_drops_measurement_terms(isolated_solve, ext):
    # IMODE 5 with COLDSTART = 2 is a simulation: the CV (FSTATUS at its default 1) is not fitted,
    # so the objective is 0 (hw_HIV.py's first solve, GEKKO objective 0; A-25). The next solve
    # fits it: y = p everywhere, so p is the mean of the values at t_1..t_3.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3]
    p = m.FV(value=0)
    p.STATUS = 1
    y = m.CV(value=[1.0, 2.0, 3.0, 4.0])
    m.Equation(y == p)
    m.options.IMODE = 5
    m.options.EV_TYPE = 2
    m.options.COLDSTART = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.OBJFCNVAL == pytest.approx(0.0, abs=1e-12)
    assert list(p.value) == pytest.approx([0.0] * 4)
    assert m.options.COLDSTART == 0
    y.value = [1.0, 2.0, 3.0, 4.0]
    m.solve(disp=False)
    assert p.value[0] == pytest.approx(3.0, abs=1e-7)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize(
    "setup,feature",
    [
        (lambda m, y: setattr(m.options, "EV_TYPE", 3), "opt.ev_type"),
        (lambda m, y: setattr(y, "FSTATUS", 0.5), "cv.fstatus"),
    ],
)
def test_estimation_options_rejected(isolated_solve, ext, setup, feature):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    p = m.FV(value=1)
    p.STATUS = 1
    y = m.CV(value=[0.0, 1.0, 3.0])
    y.FSTATUS = 1
    m.Equation(y == p)
    m.options.IMODE = 5
    setup(m, y)
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert feature in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_imode2_rows_change_between_solves(isolated_solve):
    # Contracts A-34: the second IMODE 2 solve changes the input to 100 rows while the fitted
    # parameter (FV, STATUS = 0) and the CV still hold 41 values from the first solve.
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(value=np.linspace(0.0, 2.0, 41))
    a = m.FV(value=1.0)
    a.STATUS = 1
    y = m.CV(value=2.5 * np.linspace(0.0, 2.0, 41) + 0.5)
    y.FSTATUS = 1
    m.Equation(y == a * x + 0.5)
    gekko_rust.solve(m, disp=False)
    assert a.value[0] == pytest.approx(2.5, abs=1e-5)

    # Second solve: 100 prediction points, fixed parameter a.
    a.STATUS = 0
    x_new = np.linspace(0.0, 4.0, 100)
    x.value = x_new
    y.FSTATUS = 0
    gekko_rust.solve(m, disp=False)
    assert len(y.value) == 100
    assert list(y.value) == pytest.approx(list(2.5 * x_new + 0.5), abs=1e-5)
    isolated_solve.assert_clean(m)
