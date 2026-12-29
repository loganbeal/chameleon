"""Tests for fractional FSTATUS blending, GEKKO entity outputs, and rich solver diagnostics.

Covers:
- Fractional FSTATUS (0 < FSTATUS < 1) blending measurements with model estimates for FV, MV,
  and CV across IMODE 2, 4, 5, and 6.
- Standard GEKKO entity outputs written back on solve: FV (NEWVAL, LSTVAL), MV (NEWVAL, NXTVAL,
  LSTVAL, PRED, DPRED, AWS), SV (MODEL, PRED), CV (MODEL, PRED, LSTVAL, BIAS).
- Rich human-plottable diagnostics on ``m._rust_result``: reference_trajectories,
  biased_trajectories, tracking_errors, mhe_windows, derivatives, collocation_time,
  collocation_trajectories, collocation_derivatives, entity_duals, equation_multipliers,
  equation_residuals, infeasibilities(), and objective_breakdown.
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


def test_fractional_fstatus_blends_mv_and_fv_measurements(isolated_solve, ext):
    # IMODE 4: x' = u + p - x. On cycle 2 with FSTATUS = 0.25 and 0.5, MEAS is averaged with
    # the carried model value: (1 - FSTATUS) * prev + FSTATUS * MEAS.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.MV(value=2.0)
    u.FSTATUS = 0.25
    p = m.FV(value=4.0)
    p.FSTATUS = 0.5
    x = m.Var(value=0.0)
    m.Equation(x.dt() == u + p - x)
    m.options.IMODE = 4
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)

    u.MEAS = 10.0  # 0.75 * 2 + 0.25 * 10 = 4.0
    p.MEAS = 8.0  # 0.5 * 4 + 0.5 * 8 = 6.0
    m.solve(disp=False)
    assert list(u.value) == pytest.approx([4.0, 4.0, 4.0], rel=1e-12)
    assert list(p.value) == pytest.approx([6.0, 6.0, 6.0], rel=1e-12)
    isolated_solve.assert_clean(m)


def test_fractional_fstatus_blends_mhe_cv_measurement_with_prior(isolated_solve, ext):
    # IMODE 5 (EV_TYPE=2): y = p. On cycle 1, y=[1, 2, 3, 4] -> p = 3.0.
    # On cycle 2, shifted prior at t_3 is 3.0; with FSTATUS = 0.5 and MEAS = 11.0,
    # blended measurement at t_3 is 0.5 * 3.0 + 0.5 * 11.0 = 7.0.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3]
    p = m.FV(value=0.0)
    p.STATUS = 1
    y = m.CV(value=[1.0, 2.0, 3.0, 4.0])
    y.FSTATUS = 0.5
    m.Equation(y == p)
    m.options.IMODE = 5
    m.options.EV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert p.value[0] == pytest.approx(3.0, abs=1e-7)

    y.MEAS = 11.0
    m.solve(disp=False)
    w = np.array([3.0, 4.0, 7.0])
    p_ref = (20.0 * w.sum() + 2.0 * 3.0 * 3.0) / (20.0 * 3.0 + 2.0 * 3.0)
    assert p.value[0] == pytest.approx(p_ref, rel=1e-6)
    assert p.NEWVAL == pytest.approx(p_ref, rel=1e-6)
    assert p.LSTVAL == pytest.approx(3.0, abs=1e-6)

    # Check MHE window diagnostics on m._rust_result
    win = m._rust_result.mhe_windows[y.name]
    assert win["grid_measurements"][-1] == pytest.approx(7.0, rel=1e-9)
    assert win["grid_prior"][-1] == pytest.approx(3.0, rel=1e-6)
    assert win["grid_measurement_error"][-1] == pytest.approx(p_ref - 7.0, abs=1e-5)
    assert win["grid_model_error"][-1] == pytest.approx(p_ref - 3.0, abs=1e-5)
    isolated_solve.assert_clean(m)


def test_fractional_fstatus_blends_unmonitored_cv_in_mpc(isolated_solve, ext):
    # IMODE 6 with CV STATUS=0: MEAS blends with shifted model prediction at t_0.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    z = m.CV(value=2.0)
    z.STATUS = 0
    z.FSTATUS = 0.25
    m.Equation(z.dt() == -z)
    m.options.IMODE = 6
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    # Implicit Euler h=1: z(t_1) = 2 / 2 = 1.0 -> shifted t_0 = 1.0.
    z.MEAS = 5.0  # blended t_0 = 0.75 * 1.0 + 0.25 * 5.0 = 2.0
    m.solve(disp=False)
    assert z.value[0] == pytest.approx(2.0, rel=1e-9)
    isolated_solve.assert_clean(m)


def test_entity_outputs_and_rich_mpc_diagnostics(isolated_solve, ext):
    # Closed-loop MPC with NODES=3, CV_TYPE=2, TR_INIT=2, SV, MV, CV, BIAS.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    u = m.MV(value=0.0, lb=-5.0, ub=5.0)
    u.STATUS = 1
    u.DCOST = 0.1
    u.FSTATUS = 0
    y = m.CV(value=0.0)
    y.STATUS = 1
    y.SP = 2.0
    y.WSP = 10.0
    y.TAU = 1.0
    y.TR_INIT = 2
    s = m.SV(value=0.0)
    m.Equation(y.dt() == -y + u)
    m.Equation(s == 2.0 * y)
    m.options.IMODE = 6
    m.options.NODES = 3
    m.options.CV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"

    m.solve(disp=False)
    # Cycle 2 with a measurement to create a nonzero BIAS
    y_shift = y.value[1]
    y.MEAS = y_shift + 0.4
    m.solve(disp=False)
    res = m._rust_result

    # 1. Standard GEKKO entity outputs
    assert u.LSTVAL == pytest.approx(u.value[0], rel=1e-12)
    assert u.NEWVAL == pytest.approx(u.value[1], rel=1e-12)
    assert u.NXTVAL == pytest.approx(u.value[2], rel=1e-12)
    assert u.PRED == pytest.approx(list(u.value), rel=1e-12)
    assert u.DPRED == pytest.approx(
        [u.value[k] - u.value[k - 1] for k in range(1, len(u.value))], rel=1e-12
    )
    assert u.AWS in (0, 1)

    assert y.BIAS == pytest.approx(0.4, abs=1e-9)
    assert y.MODEL == pytest.approx(y.value[0], rel=1e-12)
    assert y.LSTVAL == pytest.approx(y.value[0], rel=1e-12)
    assert y.PRED == pytest.approx([v + 0.4 for v in y.value], rel=1e-12)

    assert s.MODEL == pytest.approx(s.value[0], rel=1e-12)
    assert s.PRED == pytest.approx(list(s.value), rel=1e-12)

    # 2. Biased trajectories, reference trajectories, and tracking errors
    assert res.biased_trajectories[y.name] == pytest.approx(y.PRED, rel=1e-12)
    ref = res.reference_trajectories[y.name]
    assert len(ref["sp"]) == len(m.time)
    # TR_INIT=2 starts reference trajectory at y(t_0) + BIAS = y_shift + 0.4
    assert ref["sp"][0] == pytest.approx(y_shift + 0.4, rel=1e-6)
    assert ref["sp"][-1] > ref["sp"][0]
    err = res.tracking_errors[y.name]
    assert err["bias"] == pytest.approx(0.4, abs=1e-9)
    assert err["sp_error"] == pytest.approx([p - r for p, r in zip(y.PRED, ref["sp"])], rel=1e-12)

    # 3. Collocation nodes & time derivatives (NODES=3 -> 1 + 4*2 = 9 collocation points)
    assert res.nodes == 3
    assert len(res.collocation_time) == 9
    assert res.collocation_time[0] == pytest.approx(0.0)
    assert res.collocation_time[1] == pytest.approx(0.25)
    assert res.collocation_time[-1] == pytest.approx(2.0)
    assert len(res.collocation_trajectories[y.name]) == 9
    assert res.collocation_trajectories[y.name][::2] == pytest.approx(list(y.value), rel=1e-12)

    # Derivatives: y' = -y + u holds at every collocation node after t_0
    dy_grid = res.derivatives[y.name]
    assert len(dy_grid) == len(m.time)
    assert math.isnan(dy_grid[0])
    for k in range(1, len(m.time)):
        assert dy_grid[k] == pytest.approx(-y.value[k] + u.value[k], abs=1e-5)

    # 4. Entity duals, equation multipliers, infeasibilities, and objective breakdown
    assert len(res.entity_duals[u.name]["z_lower"]) == len(m.time)
    assert len(res.entity_duals[u.name]["z_upper"]) == len(m.time)
    assert len(res.equation_multipliers) == len(res.constraint_labels)
    assert len(res.equation_residuals) == len(res.constraint_labels)
    assert res.infeasibilities(tol=1e-5) == []

    bd = res.objective_breakdown
    assert bd["total"] == pytest.approx(res.objective, rel=1e-7, abs=1e-7)
    assert bd["by_category"]["cv_setpoint"] > 0.0
    assert bd["by_category"]["mv_dcost"] > 0.0
    isolated_solve.assert_clean(m)


def test_infeasibilities_report_on_failed_solve(isolated_solve, ext):
    # Contradictory equations: x == 1 and x == 5 -> locally_infeasible, infeasibilities() names
    # the violated constraint(s).
    m = GEKKO(remote=False)
    x = m.Var(value=0.0)
    m.Equation(x == 1.0)
    m.Equation(x == 5.0)
    m.options.IMODE = 3
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False, debug=0)
    res = m._rust_result
    assert not res.success
    infeas = res.infeasibilities(top=5, tol=1e-4)
    assert len(infeas) >= 1
    assert infeas[0]["kind"] == "constraint"
    assert infeas[0]["violation"] > 1.0
    isolated_solve.assert_clean(m)
