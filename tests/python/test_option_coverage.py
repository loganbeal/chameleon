"""Options and attributes checked against the local APMonitor (Phase 9 gap check, 2026-12-11).

Every Rust-path test runs under ``no_apmonitor`` (contracts §11.6) and checks ``assert_clean``.
The expected values were produced by APMonitor 1.0.3 (local apm.exe, gekko 1.3.3, default
solver) on the same scripts, in the reference environment only (ADR-0011); the probe is
``tools/reference/probes/option_coverage_probe.py``.
"""

import os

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


def _solve(m, no_apmonitor):
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    no_apmonitor.assert_clean(m)


def _horizon(imode):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    m.options.IMODE = imode
    return m


def test_sv_in_steady_state_is_a_variable(no_apmonitor, ext):
    # APMonitor: x = u = 0.44, y = 1.2 (y² = x + 1 at the minimum of (y − 1.2)²).
    m = GEKKO(remote=False)
    u = m.FV(value=5)
    u.STATUS = 1
    x = m.SV(lb=0, ub=3)
    y = m.SV(2)
    m.Equation(x == u)
    m.Equation(y**2 == x + 1)
    m.Minimize((y - 1.2) ** 2)
    m.options.IMODE = 3
    _solve(m, no_apmonitor)
    assert x.value[0] == pytest.approx(0.44, abs=1e-5)
    assert y.value[0] == pytest.approx(1.2, abs=1e-5)


@pytest.mark.parametrize("kind,expected", [("MV", [0, 0.5, 0.5, 0.5, 0.5]), ("FV", [0.5] * 5)])
def test_upper_lower_set_after_construction(no_apmonitor, ext, kind, expected):
    m = _horizon(6)
    u = getattr(m, kind)(0, lb=-1, ub=1)
    u.STATUS = 1
    u.UPPER = 0.5
    u.LOWER = -0.2
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.Maximize(x)
    _solve(m, no_apmonitor)
    assert list(u.value) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("kind,expected", [("MV", [0, 0.3, 0.6, 0.9, 1.2]), ("FV", [0.3] * 5)])
def test_dmax(no_apmonitor, ext, kind, expected):
    m = _horizon(6)
    u = getattr(m, kind)(0, lb=-5, ub=5)
    u.STATUS = 1
    u.DMAX = 0.3
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.Maximize(x)
    _solve(m, no_apmonitor)
    assert list(u.value) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(
    "attr,value,objective",
    [(None, None, 0.24676), ("WMODEL", 5.0, 0.2804), ("FDELAY", 1, 0.24676)],
)
def test_estimation_cv_options(no_apmonitor, ext, attr, value, objective):
    # IMODE 5, EV_TYPE 2: k = 0.82263 in every case; WMODEL changes only the objective, FDELAY
    # has no effect on a single solve (APMonitor).
    m = _horizon(5)
    m.options.EV_TYPE = 2
    k = m.FV(0.5)
    k.STATUS = 1
    y = m.CV(1)
    y.FSTATUS = 1
    if attr:
        setattr(y, attr, value)
    m.Equation(y.dt() == -k * y)
    y.value = [1, 0.5, 0.3, 0.25, 0.05]
    _solve(m, no_apmonitor)
    assert k.value[0] == pytest.approx(0.82263, abs=1e-4)
    assert m.options.OBJFCNVAL == pytest.approx(objective, abs=1e-4)


def test_integral(no_apmonitor, ext):
    m = _horizon(4)
    p = m.Param([1, 2, 3, 4, 5])
    z = m.Var(0)
    m.Equation(z == m.integral(p))
    _solve(m, no_apmonitor)
    assert list(z.value) == pytest.approx([0, 2, 5, 9, 14], abs=1e-6)


@pytest.mark.parametrize(
    "option,value",
    [
        ("CTRL_HOR", 2),
        ("CTRL_TIME", 0.5),
        ("PRED_HOR", 2),
        ("PRED_TIME", 0.5),
        ("SCALING", 0),
        ("REDUCE", 3),
        ("SEQUENTIAL", 1),
        ("DIAGLEVEL", 1),
    ],
)
def test_options_without_effect_when_m_time_is_set(no_apmonitor, ext, option, value):
    # APMonitor gives u = [0, 1, 0, 0, 0] (objective 2e-5) with or
    # without each option: GEKKO always writes m.time, which sets the horizon, and the others
    # change only how APMonitor reaches the same optimum.
    m = _horizon(6)
    u = m.MV(0, lb=-1, ub=1)
    u.STATUS = 1
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.Minimize((x - 1) ** 2)
    setattr(m.options, option, value)
    _solve(m, no_apmonitor)
    assert list(u.value) == pytest.approx([0, 1, 0, 0, 0], abs=1e-3)


# ---- MV in steady state (A-43) -------------------------------------------------------------


@pytest.mark.parametrize(
    "imode,setup,objective,u",
    [
        (1, {}, 16.0, 0.0),
        (3, {}, 0.0, 2.0),
        (3, {"DCOST": 1.0}, 0.0, 2.0),
        (3, {"COST": 1.0}, 0.0, 2.0),
        (3, {"DMAX": 0.5}, 9.0, 0.5),
        (3, {"STATUS": 0}, 16.0, 0.0),
        (3, {"LOWER": -5, "UPPER": 1.5}, 1.0, 1.5),
    ],
)
def test_mv_in_steady_state(no_apmonitor, ext, imode, setup, objective, u):
    # APMonitor: an MV is an FV in IMODE 1/3; DMAX limits the move, DCOST and COST do nothing.
    m = GEKKO(remote=False)
    m.options.IMODE = imode
    mv = m.MV(0, lb=-10, ub=10)
    mv.STATUS = 1
    for k, v in setup.items():
        setattr(mv, k, v)
    x = m.Var()
    m.Equation(x == 2 * mv)
    m.Minimize((x - 4) ** 2)
    _solve(m, no_apmonitor)
    assert m.options.OBJFCNVAL == pytest.approx(objective, abs=1e-6)
    assert mv.value[0] == pytest.approx(u, abs=1e-6)


# ---- EV_WGT_SLOPE and CV_WGT_SLOPE (A-42) ---------------------------------------------------


def _ev(k, slope, ev_type=2, n=6, imode=5, nodes=2, wmodel=None):
    m = GEKKO(remote=False)
    m.time = list(range(n))
    m.options.IMODE = imode
    m.options.EV_TYPE = ev_type
    m.options.NODES = nodes
    y = m.CV(1)
    y.FSTATUS = 1
    if wmodel is not None:
        y.WMODEL = wmodel
    m.Equation(y == 1)
    meas = np.ones(n)
    meas[k] = 3.0
    y.value = meas
    m.options.EV_WGT_SLOPE = slope
    return m


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"slope": 1}, [0, 176, 264, 352, 440, 440]),
        ({"slope": -0.1}, [0, 79.2, 70.4, 61.6, 52.8, 52.8]),
        ({"slope": -0.5}, [0, 44, 0, -44, -88, -88]),
        ({"slope": 1, "ev_type": 1}, [0, 87.98, 131.97, 175.96, 219.95, 219.95]),
        ({"slope": 1, "wmodel": 0}, [0, 160, 240, 320, 400, 400]),
        ({"slope": 1, "nodes": 3}, [0, 176, 264, 352, 440, 440]),
        ({"slope": 1, "n": 3}, [0, 176, 176]),
        ({"slope": 1, "imode": 2}, [88] * 6),
    ],
)
def test_ev_weight_slope(no_apmonitor, ext, kwargs, expected):
    # One measurement error of 2 at grid point k; APMonitor objectives (weight_slope_probe.py).
    got = []
    for k in range(len(expected)):
        m = _ev(k, **kwargs)
        _solve(m, no_apmonitor)
        got.append(m.options.OBJFCNVAL)
    assert got == pytest.approx(expected, abs=1e-3)


def _cv(k, slope, cv_type=2, n=6, nodes=2, wsp=None, wsphi=None, low=False):
    m = GEKKO(remote=False)
    m.time = list(range(n))
    m.options.IMODE = 6
    m.options.CV_TYPE = cv_type
    m.options.NODES = nodes
    v = np.ones(n)
    v[k] = -1.0 if low else 3.0
    pp = m.Param(v)
    y = m.CV(1)
    y.STATUS = 1
    y.SP = 1
    if wsp is not None:
        y.WSP = wsp
    if cv_type == 1:
        y.SPHI = 1
        y.SPLO = 1
        if wsphi is not None:
            y.WSPHI = wsphi
    m.Equation(y == pp)
    m.options.CV_WGT_SLOPE = slope
    return m


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"slope": 1}, [0, 84, 88, 92, 96, 96]),
        ({"slope": 5}, [0, 100, 120, 140, 160, 160]),
        ({"slope": -10}, [0, 40, 0, -40, -80, -80]),
        ({"slope": 1, "wsp": 10}, [0, 44, 48, 52, 56, 56]),
        ({"slope": 1, "cv_type": 1, "wsphi": 5}, [0, 12, 14, 16, 18, 18]),
        ({"slope": 1, "cv_type": 1, "low": True}, [0, 42, 44, 46, 48, 48]),
        ({"slope": 1, "nodes": 3}, [80, 168, 176, 184, 192, 96]),
        ({"slope": 1, "nodes": 4}, [160, 252, 264, 276, 288, 96]),
    ],
)
def test_cv_weight_slope(no_apmonitor, ext, kwargs, expected):
    # One set-point error of 2 at grid point k; APMonitor objectives (weight_slope_probe.py).
    got = []
    for k in range(len(expected)):
        m = _cv(k, **kwargs)
        _solve(m, no_apmonitor)
        got.append(m.options.OBJFCNVAL)
    assert got == pytest.approx(expected, abs=1e-3)


def test_cv_weight_slope_at_collocation_nodes(no_apmonitor, ext):
    # A unit error at one collocation node at a time (a Lagrange polynomial in time): the
    # interior node of step k weighs like grid step k - 1 (APMonitor, NODES = 3).
    n, ts = 6, [k + f for k in range(5) for f in (0.5, 1.0)]
    got = []
    for j in range(len(ts)):
        m = GEKKO(remote=False)
        m.time = list(range(n))
        m.options.NODES = 3
        m.options.IMODE = 6
        m.options.CV_TYPE = 2
        tt = m.Var(0)
        m.Equation(tt.dt() == 1)
        c = np.poly([t for i, t in enumerate(ts) if i != j])
        c = c / np.polyval(c, ts[j])
        expr = 0
        for p, ci in enumerate(c[::-1]):
            expr = expr + float(ci) * tt**p
        y = m.CV(0)
        y.STATUS = 1
        y.SP = 0
        m.Equation(y == expr)
        m.options.CV_WGT_SLOPE = 1
        _solve(m, no_apmonitor)
        got.append(m.options.OBJFCNVAL)
    assert got == pytest.approx([20, 21, 21, 22, 22, 23, 23, 24, 24, 24], abs=1e-3)


# ---- SENSITIVITY (A-44) ----------------------------------------------------------------------


def _read(m, name):
    path = os.path.join(m._path, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return f.read()


def test_sensitivity_files_match_apmonitor(no_apmonitor, ext):
    # APMonitor 1.0.3 (sensitivity_probe.py case a): two FVs, an MV and a plain parameter.
    m = GEKKO(remote=False)
    p = m.FV(2)
    r = m.FV(0.5)
    u = m.MV(1)
    q = m.Param(3)
    # x**2 == 7 has two isolated roots (±√7); APMonitor's recorded sensitivity table is on the
    # negative branch (-√7), while higher-order steps from x = 1 converge directly to the nearer
    # positive branch (+√7).
    x = m.Var(-1)
    y = m.Var(1)
    z = m.Var(0)
    m.Equation(x**2 == p * q + u)
    m.Equation(y == x + p * r)
    m.Equation(z == y * u)
    m.Minimize(z**2 + x)
    m.options.SENSITIVITY = 1
    _solve(m, no_apmonitor)
    assert _read(m, "apm_sens_fv.txt") == (
        "               1               1    -5.6695E-01\n"
        "               2               1    -6.6947E-02\n"
        "               3               1    -6.6947E-02\n"
        "               2               2     2.0000E+00\n"
        "               3               2     2.0000E+00\n"
    )
    assert _read(m, "apm_sens_mv.txt") == (
        "               1               3    -1.8898E-01\n"
        "               2               3    -1.8898E-01\n"
        "               3               3    -1.8347E+00\n"
    )
    assert _read(m, "apm_sens_obj.txt") == "  -3.4659E-01\n  -6.5830E+00\n   5.8500E+00\n"
    sens = [float(v) for v in _read(m, "sensitivity.txt").split()]
    assert sens == pytest.approx(
        [-0.346591451946697, -6.58300538247290, 5.85004828109890], rel=1e-6
    )


def test_sensitivity_holds_a_decision_fv_fixed(no_apmonitor, ext):
    # Case b: an FV with STATUS=1 is held at its solved value (p = 8/3).
    m = GEKKO(remote=False)
    p = m.FV(2)
    p.STATUS = 1
    r = m.FV(0.5)
    x = m.Var(1)
    y = m.Var(1)
    m.Equation(x == p * r)
    m.Equation(y == x**2)
    m.Minimize((p - 3) ** 2 + r * y)
    m.options.SENSITIVITY = 1
    _solve(m, no_apmonitor)
    assert _read(m, "apm_sens_fv.txt") == (
        "               1               1     5.0000E-01\n"
        "               2               1     1.3333E+00\n"
        "               1               2     2.6667E+00\n"
        "               2               2     7.1111E+00\n"
    )
    assert _read(m, "apm_sens_mv.txt") == ""
    sens = [float(v) for v in _read(m, "sensitivity.txt").split()]
    assert sens == pytest.approx([0.0, 16 / 3], abs=1e-7)


def test_sensitivity_without_inputs_writes_nothing(no_apmonitor, ext):
    m = GEKKO(remote=False)
    x = m.Var(1)
    m.Equation(x**2 == 4)
    m.options.SENSITIVITY = 1
    _solve(m, no_apmonitor)
    assert _read(m, "sensitivity.txt") is None


# ---- CV set points in IMODE 1/3 and their defaults (A-45) ---------------------------------


def _steady_cv(target, value=0.0, cv_type=2, imode=3, status=1, **options):
    m = GEKKO(remote=False)
    m.options.IMODE = imode
    m.options.CV_TYPE = cv_type
    y = m.CV(value)
    y.STATUS = status
    for k, v in options.items():
        setattr(y, k, v)
    m.Equation(y == target)
    return m


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # APMonitor 1.0.3 objectives at y = 3 and y = -3 (cv_default_band_probe.py).
        ({}, (180, 180)),
        ({"SP": 5}, (80, 1280)),
        ({"value": 7}, (320, 2000)),
        ({"SP": 5, "WSP": 3}, (12, 192)),
        ({"SP": 5, "COST": 2}, (86, 1274)),
        ({"SP": 5, "status": 0}, (0, 0)),
        ({"SP": 5, "imode": 1}, (0, 0)),
        ({"cv_type": 1}, (60, 60)),
        ({"cv_type": 1, "value": 7}, (80, 200)),
        ({"cv_type": 1, "SPHI": 5, "SPLO": 4}, (20, 140)),
        ({"cv_type": 1, "SPHI": 2, "SPLO": 1, "WSPHI": 3}, (3, 80)),
        ({"cv_type": 1, "SPHI": 5}, (60, 60)),
        ({"cv_type": 1, "SPLO": 4}, (60, 60)),
        ({"cv_type": 1, "SP": 5}, (60, 60)),
        ({"cv_type": 1, "SPHI": 5, "SPLO": 4, "COST": 2}, (26, 134)),
        ({"cv_type": 1, "SPHI": 5, "SPLO": 4, "WSPLO": 7}, (7, 49)),
    ],
)
def test_cv_in_steady_state(no_apmonitor, ext, kwargs, expected):
    got = []
    for target in (3, -3):
        m = _steady_cv(target, **kwargs)
        _solve(m, no_apmonitor)
        got.append(m.options.OBJFCNVAL)
    assert got == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("imode", [1, 2, 3])
def test_steady_state_derivative_is_zero(no_apmonitor, ext, imode):
    # A-48 (tools/reference/probes/steady_state_derivative_probe.py): APMonitor sets x.dt() to
    # zero in IMODE 1-3, giving x = p and y = x/2 (IMODE 2 row by row).
    m = GEKKO(remote=False)
    p = m.Param(2.0)
    x = m.Var(0.3)
    y = m.Var(0.0)
    m.Equation(0.5 * x.dt() == -x + p)
    m.Equation(y.dt() == x - 2 * y)
    rows = [2.0]
    if imode == 2:
        rows = [1.0, 2.0, 3.0]
        p.value = np.array(rows)
        x.value = np.ones(3) * 0.3
        y.value = np.zeros(3)
    m.options.IMODE = imode
    _solve(m, no_apmonitor)
    assert list(x.value) == pytest.approx(rows, abs=1e-8)
    assert list(y.value) == pytest.approx([r / 2 for r in rows], abs=1e-8)


def test_steady_state_derivative_alone_is_infeasible(no_apmonitor, ext):
    # x.dt() == 1 is 0 = 1 in IMODE 3; APMonitor fails, so must we.
    m = GEKKO(remote=False)
    x = m.Var(1.0)
    m.Equation(x.dt() == 1)
    m.options.IMODE = 3
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(Exception):
        m.solve(disp=False)
    no_apmonitor.assert_clean(m)


def test_steady_state_then_dynamic(no_apmonitor, ext):
    # distillation.py: solve the steady state of an ODE model, then simulate from it.
    m = GEKKO(remote=False)
    p = m.Param(2.0)
    x = m.Var(0.3)
    m.Equation(0.5 * x.dt() == -x + p)
    _solve(m, no_apmonitor)
    assert x.value[0] == pytest.approx(2.0, abs=1e-8)
    m.options.IMODE = 4
    m.time = np.linspace(0, 2, 21)
    p.value = np.where(m.time < 0.5, 2.0, 3.0)
    _solve(m, no_apmonitor)
    # Starts at the steady state and moves toward 3 after the step.
    assert x.value[0] == pytest.approx(2.0, abs=1e-8)
    assert x.value[4] == pytest.approx(2.0, abs=1e-6)
    assert 2.9 < x.value[-1] < 3.0


def test_cv_drives_an_mv_in_imode_3(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.options.IMODE = 3
    m.options.CV_TYPE = 2
    u = m.MV(0, lb=-10, ub=10)
    u.STATUS = 1
    y = m.CV(0)
    y.STATUS = 1
    y.SP = 5
    y.COST = 1
    m.Equation(y == 2 * u + 1)
    _solve(m, no_apmonitor)
    # APMonitor: 20 (y − 5)² + y is least at y = 4.975.
    assert m.options.OBJFCNVAL == pytest.approx(4.9875, abs=1e-6)
    assert y.value[0] == pytest.approx(4.975, abs=1e-6)


def _band(profile, value=0, cv_type=1, **options):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    m.options.IMODE = 6
    m.options.CV_TYPE = cv_type
    p = m.Param(profile)
    y = m.CV(value)
    y.STATUS = 1
    for k, v in options.items():
        setattr(y, k, v)
    m.Equation(y == p)
    return m


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # APMonitor 1.0.3 objectives for y = [0,1,2], [0,-1,-2], [5,6,7].
        ({}, (60, 60, 260)),
        ({"value": 5}, (140, 260, 60)),
        ({"value": [5, 0, 0]}, (20, 100, 220)),
        ({"SPHI": 10}, (60, 60, 260)),
        ({"SPLO": 0.5}, (60, 60, 260)),
        ({"SP": 3}, (60, 60, 260)),
        ({"SPHI": 10, "SPLO": -10}, (0, 0, 0)),
        ({"SPHI": 1.5, "SPLO": 0.5}, (10, 80, 200)),
        ({"SPHI": 5, "SPLO": 6}, (180, 300, 60)),
        ({"WSPHI": 5}, (15, 60, 65)),
        ({"cv_type": 2}, (100, 100, 1700)),
        ({"cv_type": 2, "value": 5}, (500, 1700, 100)),
        ({"cv_type": 2, "value": [5, 5, 5]}, (20, 260, 1220)),
    ],
)
def test_cv_default_set_points_in_imode_6(no_apmonitor, ext, kwargs, expected):
    got = []
    for profile in ([0, 1, 2], [0, -1, -2], [5, 6, 7]):
        m = _band(profile, **kwargs)
        _solve(m, no_apmonitor)
        got.append(m.options.OBJFCNVAL)
    assert got == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "level,options,expected",
    [
        # APMonitor 1.0.3, five solves of the same model: the default set point stays the
        # first solve's value, and a lone SPHI applies from the second solve on.
        (10, {}, [200] * 5),
        (10, {"cv_type": 2}, [1000] * 5),
        (0, {"SPHI": 8}, [200] * 5),
        (10, {"SPHI": 8}, [200, 80, 80, 80, 80]),
    ],
)
def test_cv_default_set_point_on_repeated_solves(no_apmonitor, ext, level, options, expected):
    m = _band([level] * 3, value=5, **options)
    got = []
    for _ in range(5):
        _solve(m, no_apmonitor)
        got.append(m.options.OBJFCNVAL)
    # The ℓ₁ band slacks stop O(tol) above zero; their weights (40 here) carry that into the
    # objective (adaptive barrier update, review N-14).
    assert got == pytest.approx(expected, abs=1e-5)
