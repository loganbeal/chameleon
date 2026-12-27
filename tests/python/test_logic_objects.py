"""Phase 9: GEKKO's vsum, max2, min2 and abs2 objects in Rust (contracts A-37).

Every test runs under ``isolated_solve`` and checks ``assert_clean``. Expected values are
closed forms and analytical optima.
"""

import json
import os

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _solve(m):
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1


# ---- vsum -------------------------------------------------------------------------------------


@pytest.mark.parametrize("imode", [1, 3])
def test_vsum_steady_state_is_the_value(isolated_solve, ext, imode):
    m = GEKKO(remote=False)
    x = m.Param(4.0)
    y = m.vsum(x)
    z = m.Var()
    m.Equation(z == 2 * y)
    m.options.IMODE = imode
    _solve(m)
    assert y.value[0] == pytest.approx(4.0, abs=1e-9)
    assert z.value[0] == pytest.approx(8.0, abs=1e-9)
    isolated_solve.assert_clean(m)


def test_vsum_imode2_sums_over_rows(isolated_solve, ext):
    # examples/test_vsum.py: z = Σ x over the six data rows = 15 in every row; the regression
    # itself is untouched by the sum (analytical optimum a ≈ 0.59909644846).
    m = GEKKO(remote=False)
    x = m.Param(value=np.array([0, 1, 2, 3, 4, 5]))
    a = m.FV()
    a.STATUS = 1
    y = m.CV(value=np.array([0.1, 0.2, 0.3, 0.5, 0.8, 2.0]))
    y.FSTATUS = 1
    z = m.Var()
    m.Equation(y == 0.1 * m.exp(a * x))
    m.Equation(z == m.vsum(x))
    m.options.IMODE = 2
    _solve(m)
    assert list(z.value) == pytest.approx([15.0] * 6, abs=1e-8)
    assert a.value[0] == pytest.approx(0.59909644846, rel=1e-5)
    isolated_solve.assert_clean(m)


def test_vsum_of_a_decision_in_imode2(isolated_solve, ext):
    # The sum couples the rows: min Σ_k (u_k − k)² s.t. Σ_k u_k = 3 over rows k = 0..3 gives
    # u_k = k + (3 − 6)/4 (Lagrange: equal shift of every row).
    m = GEKKO(remote=False)
    k = m.Param(value=np.array([0.0, 1.0, 2.0, 3.0]))
    u = m.MV(value=0)
    u.STATUS = 1
    s = m.vsum(u)
    m.Equation(s == 3)
    m.Minimize((u - k) ** 2)
    m.options.IMODE = 2
    _solve(m)
    assert list(u.value) == pytest.approx([kk - 0.75 for kk in range(4)], abs=1e-6)
    assert list(s.value) == pytest.approx([3.0] * 4, abs=1e-8)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("imode", [4, 6])
def test_vsum_on_a_time_horizon_is_rejected(isolated_solve, ext, imode):
    # GEKKO stops on vsum in IMODE 4 to 7 too (A-37); never guess a meaning.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3]
    x = m.Param(value=[1, 2, 3, 4])
    y = m.vsum(x)
    z = m.Var()
    m.Equation(z == 2 * y)
    m.options.IMODE = imode
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert "obj.vsum" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


# ---- max2 / min2 / abs2: values ---------------------------------------------------------------


@pytest.mark.parametrize(
    "fn, args, expect",
    [
        ("max2", (3.0, 5.0), 5.0),
        ("max2", (7.0, 5.0), 7.0),
        ("max2", (5.0, 5.0), 5.0),
        ("min2", (3.0, 5.0), 3.0),
        ("min2", (-1.0, -4.0), -4.0),
        ("abs2", (-2.5,), 2.5),
        ("abs2", (4.0,), 4.0),
        ("abs2", (0.0,), 0.0),
    ],
)
def test_switch_objects_simulate(isolated_solve, ext, fn, args, expect):
    m = GEKKO(remote=False)
    p = [m.Param(a) for a in args]
    y = getattr(m, fn)(*p)
    _solve(m)
    assert y.value[0] == pytest.approx(expect, abs=1e-7)
    isolated_solve.assert_clean(m)


def test_switch_objects_of_expressions(isolated_solve, ext):
    # Expression inputs become new variables in GEKKO (gekko.py max2/min2).
    m = GEKKO(remote=False)
    x = m.Var(2.0)
    m.Equation(x == 2.0)
    y1 = m.max2(x - 1, 3 - x * x)
    y2 = m.min2(x + 1, 10)
    y3 = m.abs2(1 - x * x)
    _solve(m)
    assert y1.value[0] == pytest.approx(1.0, abs=1e-7)
    assert y2.value[0] == pytest.approx(3.0, abs=1e-7)
    assert y3.value[0] == pytest.approx(3.0, abs=1e-7)
    isolated_solve.assert_clean(m)


# ---- max2 / min2 / abs2: optima on the kink --------------------------------------------------


@pytest.mark.parametrize("x0", [0.5, 2.0, 4.5])
def test_max2_minimum_on_the_kink(isolated_solve, ext, x0):
    # min max(x − 1, 3 − x) on [0, 5]: x = 2, y = 1 (GEKKO: y = 1.000016).
    m = GEKKO(remote=False)
    x = m.Var(x0, lb=0, ub=5)
    y = m.max2(x - 1, 3 - x)
    m.Minimize(y)
    _solve(m)
    assert x.value[0] == pytest.approx(2.0, abs=1e-6)
    assert y.value[0] == pytest.approx(1.0, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(1.0, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_min2_maximum_on_the_kink(isolated_solve, ext):
    # max min(x, 6 − x) on [0, 10]: x = 3, y = 3 (GEKKO: the same).
    m = GEKKO(remote=False)
    x = m.Var(0.0, lb=0, ub=10)
    y = m.min2(x, 6 - x)
    m.Maximize(y)
    _solve(m)
    assert x.value[0] == pytest.approx(3.0, abs=1e-6)
    assert y.value[0] == pytest.approx(3.0, abs=1e-6)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("x0", [-4.0, 4.0])
def test_abs2_minimum_on_the_kink(isolated_solve, ext, x0):
    # min |x − 1.5| + 0.1 x on [−5, 5]: the slope 0.1 < 1 keeps x on the kink, x = 1.5,
    # objective 0.15 (GEKKO: x = 1.499998, objective 0.1500165).
    m = GEKKO(remote=False)
    x = m.Var(x0, lb=-5, ub=5)
    y = m.abs2(x - 1.5)
    m.Minimize(y + 0.1 * x)
    _solve(m)
    assert x.value[0] == pytest.approx(1.5, abs=1e-6)
    assert y.value[0] == pytest.approx(0.0, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(0.15, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_abs2_slope_past_one_leaves_the_kink(isolated_solve, ext):
    # min |x − 1.5| + 2 x on [−5, 5]: the objective falls to the left of the kink, x = −5.
    m = GEKKO(remote=False)
    x = m.Var(0.0, lb=-5, ub=5)
    y = m.abs2(x - 1.5)
    m.Minimize(y + 2 * x)
    _solve(m)
    assert x.value[0] == pytest.approx(-5.0, abs=1e-6)
    assert y.value[0] == pytest.approx(6.5, abs=1e-6)
    isolated_solve.assert_clean(m)


# ---- max2 / min2 / abs2: data rows and horizons ----------------------------------------------


def test_min2_per_data_row(isolated_solve, ext):
    # examples/max_function.py without the integer part: min(p, 15) row by row
    # (GEKKO: [10, 12.5, 14.999894, 15, 15]). GEKKO turns the constant 15 into a variable,
    # so the row p = 15 is biactive and exact only to about √tol (A-37). The monotone barrier
    # update happened to land closer than GEKKO (7.9e-5); the adaptive one lands at 1.8e-4
    # (review N-14), GEKKO at 1.1e-4.
    m = GEKKO(remote=False)
    p = m.Param(value=np.linspace(10, 20, 5))
    y = m.min2(p, 15)
    m.options.IMODE = 2
    _solve(m)
    y = list(y.value)
    assert y[:2] + y[3:] == pytest.approx([10.0, 12.5, 15.0, 15.0], abs=1e-6)
    assert abs(y[2] - 15.0) <= 1e-3
    isolated_solve.assert_clean(m)


def test_abs2_on_a_simulated_horizon(isolated_solve, ext):
    # IMODE 4: y(t) = |p(t)| at every point (GEKKO stops with a degrees-of-freedom
    # error on this model; the Rust answer is the closed form). y(t_0) is GEKKO's fixed initial
    # value, so the check starts at t_1.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    p = m.Param(value=np.linspace(-2, 2, 5))
    y = m.abs2(p)
    m.options.IMODE = 4
    _solve(m)
    assert list(y.value)[1:] == pytest.approx([1.0, 0.0, 1.0, 2.0], abs=1e-6)
    isolated_solve.assert_clean(m)


def test_abs2_in_dynamic_optimization(isolated_solve, ext):
    # IMODE 6: min Σ |u − 0.3| over the horizon with no move cost: u = 0.3 on every interval.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    u = m.MV(value=0, lb=-1, ub=1)
    u.STATUS = 1
    u.DCOST = 0
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.Minimize(m.abs2(u - 0.3))
    m.options.IMODE = 6
    _solve(m)
    assert list(u.value)[1:] == pytest.approx([0.3] * 4, abs=1e-6)
    assert x.value[-1] == pytest.approx(1.2, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_equal_free_inputs_meet_the_kink_to_solver_accuracy(isolated_solve, ext):
    # Both slacks vanish where the inputs are equal (or abs of 0) and the inputs are variables:
    # the complementarity form then meets the kink only to about √μ (A-37 limit).
    m = GEKKO(remote=False)
    x = m.Var(1.0)
    m.Equation(x == 5.0)
    y1 = m.max2(x, 5.0)
    y2 = m.abs2(x - 5.0)
    _solve(m)
    assert y1.value[0] == pytest.approx(5.0, abs=1e-3)
    assert y2.value[0] == pytest.approx(0.0, abs=1e-3)
    isolated_solve.assert_clean(m)


# ---- arx (A-38) -------------------------------------------------------------------------------


def _arx_reference(a, b, c, u, y0):
    """y_l[k] = Σ_i a[i][l] y_l[k−i] + Σ_j Σ_q b[l][j][q] u_q[k−j] + c_l, zero before t_0."""
    a, b, c, u = (
        np.asarray(a, float),
        np.asarray(b, float),
        np.asarray(c, float),
        np.asarray(u, float),
    )
    na, ny = a.shape
    nb, nu = b.shape[1], b.shape[2]
    n = u.shape[1]
    y = np.zeros((ny, n))
    y[:, 0] = y0
    for k in range(1, n):
        for ll in range(ny):
            v = c[ll]
            v += sum(a[i, ll] * y[ll, k - i - 1] for i in range(na) if k - i - 1 >= 0)
            v += sum(
                b[ll, j, q] * u[q, k - j - 1]
                for j in range(nb)
                for q in range(nu)
                if k - j - 1 >= 0
            )
            y[ll, k] = v
    return y


@pytest.mark.parametrize(
    "a, b, c, u, y0, expected",
    [
        # (GEKKO, local, 2026-12-11)
        ([[0.5]], [[[1.0]]], [0.0], [1.0] * 6, 0.0, [0.0, 1.0, 1.5, 1.75, 1.875, 1.9375]),
        (
            [[0.5]],
            [[[1.0]]],
            [0.3],
            [0, 1, 2, 3, 4, 5],
            0.0,
            [0.0, 0.3, 1.45, 3.025, 4.8125, 6.70625],
        ),
        (
            [[0.5], [0.2]],
            [[[1.0], [0.1]]],
            [0.0],
            [0, 1, 2, 3, 4, 5],
            2.0,
            [2.0, 1.0, 1.9, 3.25, 5.205, 7.5525],
        ),
        (
            [[0.5], [0.2]],
            [[[1.0]]],
            [0.3],
            [0.0] * 6,
            2.0,
            [2.0, 1.3, 1.35, 1.235, 1.1875, 1.14075],
        ),
    ],
)
def test_arx_simulation_siso(isolated_solve, ext, a, b, c, u, y0, expected):
    m = GEKKO(remote=False)
    m.time = np.arange(6.0)
    y, uu = m.arx({"a": np.array(a), "b": np.array(b), "c": np.array(c)})
    uu[0].value = u
    y[0].value = y0
    m.options.IMODE = 4
    _solve(m)
    ref = _arx_reference(a, b, c, [u], y0)[0]
    assert list(y[0].value) == pytest.approx(list(ref), abs=1e-8)
    assert list(y[0].value) == pytest.approx(expected, abs=1e-6)
    isolated_solve.assert_clean(m)


def test_arx_simulation_mimo_and_uneven_grid(isolated_solve, ext):
    # Two inputs, two outputs; the grid spacing does not enter (GEKKO: y1 = 8, 22.01,
    # 25.5125, 26.388125, 26.60703125, y0 constant 4).
    a = [[0.5, 0.25]]
    b = [[[1.0, 0.1]], [[0.01, 2.0]]]
    m = GEKKO(remote=False)
    m.time = [0, 0.5, 2, 2.5, 7]
    y, u = m.arx({"a": np.array(a), "b": np.array(b), "c": np.array([0.0, 0.0])})
    u[0].value = [1.0] * 5
    u[1].value = [10.0] * 5
    y[0].value = 4.0
    y[1].value = 8.0
    m.options.IMODE = 4
    _solve(m)
    assert list(y[0].value) == pytest.approx([4.0] * 5, abs=1e-8)
    assert list(y[1].value) == pytest.approx(
        [8.0, 22.01, 25.5125, 26.388125, 26.60703125], abs=1e-8
    )
    isolated_solve.assert_clean(m)


def test_arx_mpc_reaches_the_setpoint(isolated_solve, ext):
    # IMODE 6 with an MV input: y[k] = 0.5 y[k−1] + u[k−1]; set point 2 with no move cost.
    # u[0] is the current value (0), so y[1] = 0; u = 1 from t_1 on gives y[k] → 2, and the best
    # u for a squared error is the one that brings y[2] to 2 at once, u[1] = 2, then u = 1.
    m = GEKKO(remote=False)
    m.time = np.arange(8.0)
    u = m.MV(value=0, lb=-10, ub=10)
    u.STATUS = 1
    u.DCOST = 0
    y = m.CV(value=0)
    m.arx({"a": np.array([[0.5]]), "b": np.array([[[1.0]]]), "c": np.array([0.0])}, y=[y], u=[u])
    y.STATUS = 1
    y.SP = 2
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    _solve(m)
    assert list(y.value)[2:] == pytest.approx([2.0] * 6, abs=1e-6)
    assert u.value[1] == pytest.approx(2.0, abs=1e-6)
    assert list(u.value)[2:7] == pytest.approx([1.0] * 5, abs=1e-6)
    isolated_solve.assert_clean(m)


@pytest.mark.parametrize("imode, nodes", [(3, 2), (4, 3)])
def test_arx_rejected_without_a_grid_of_points(isolated_solve, ext, imode, nodes):
    # Steady state has no lags; GEKKO also refuses NODES ≠ 2 ("ARX models must have NODES=2").
    m = GEKKO(remote=False)
    m.time = np.arange(4.0)
    m.arx({"a": np.array([[0.5]]), "b": np.array([[[1.0]]]), "c": np.array([0.0])})
    m.options.IMODE = imode
    m.options.NODES = nodes
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert "obj.arx" in [d["feature"] for d in ei.value.diagnostics]
    isolated_solve.assert_clean(m)


def test_delay_shifts_the_input(isolated_solve, ext):
    # m.delay builds an arx with α = 0, β = e_steps: y[k] = u[k − steps], zero before t_0.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 5, 6)
    u = m.Param(value=[0, 1, 2, 3, 4, 5])
    y = m.Var(0)
    m.delay(u, y, steps=2)
    m.options.IMODE = 4
    _solve(m)
    assert list(y.value) == pytest.approx([0, 0, 0, 1, 2, 3], abs=1e-9)
    isolated_solve.assert_clean(m)
