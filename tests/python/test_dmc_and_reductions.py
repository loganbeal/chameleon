"""End-to-end Python tests for mathematical tape reductions, numerical domain protection,
and tiered constraint / equation give-up order."""

from __future__ import annotations

import math

import numpy as np
import pytest
from gekko import GEKKO

import gekko_rust


def test_tape_reduction_condenses_and_can_be_disabled():
    m = GEKKO(remote=False)
    x = m.Var(value=1.5, lb=0.1, ub=10.0)
    y = m.Var(value=2.0, lb=0.1, ub=10.0)
    # Deliberately verbose algebra with provable cancellations, power strength reductions,
    # commutative duplicates, and domain-total zero multiplication.
    m.Equation((x + y) + (y + x) - 2 * x - 2 * y + 0 * m.sin(x) + x**2 == 4)
    m.Minimize((x / 2 + x / 2 - 2.0) ** 2 + (y - 3.0) ** 2 + m.log(m.exp(y)) - y)

    c_red = gekko_rust.compile_model(m)
    c_raw = gekko_rust.compile_model(m, reduce=False)
    assert c_red.reduction_stats["enabled"] is True
    assert c_raw.reduction_stats["enabled"] is False
    assert c_red.tape_len < c_raw.tape_len
    assert c_red.reduction_stats["ops_removed"] > 0

    # Exact value and derivative equivalence.
    pt = [1.5, 2.0]
    assert c_red.evaluate_constraints(pt) == pytest.approx(
        c_raw.evaluate_constraints(pt), rel=1e-12, abs=1e-12
    )
    assert c_red.evaluate_objective(pt) == pytest.approx(
        c_raw.evaluate_objective(pt), rel=1e-12, abs=1e-12
    )
    assert c_red.evaluate_gradient(pt) == pytest.approx(
        c_raw.evaluate_gradient(pt), rel=1e-12, abs=1e-12
    )

    # Disabling via m.solver_options is honoured during solve too.
    m.solver_options = ["model_reduce off"]
    res_off = gekko_rust.solve(m, disp=False)
    assert res_off.success
    assert res_off.reduction_stats["enabled"] is False
    assert res_off.reduction_stats["ops_removed"] == 0

    m.solver_options = ["model_reduce on"]
    res_on = gekko_rust.solve(m, disp=False)
    assert res_on.success
    assert res_on.reduction_stats["enabled"] is True
    assert res_on.reduction_stats["ops_removed"] > 0
    assert res_on.objective == pytest.approx(res_off.objective, rel=1e-6, abs=1e-6)


def test_domain_guard_protects_and_can_be_disabled():
    # log(x - 1) started at x = 0 (outside domain): domain_guard protects it by default.
    m = GEKKO(remote=False)
    x = m.Var(value=0.0, lb=-5.0, ub=10.0)
    m.Equation(m.log(x - 1.0) == 0.0)
    m.Minimize((x - 5.0) ** 2)

    res = gekko_rust.solve(m, disp=False)
    assert res.success
    assert res.domain_guards >= 1
    assert x.value[0] == pytest.approx(2.0, abs=1e-5)

    # Disabling domain_guard restores raw unprotected evaluation (faults at x = 0).
    m2 = GEKKO(remote=False)
    x2 = m2.Var(value=0.0, lb=-5.0, ub=10.0)
    m2.Equation(m2.log(x2 - 1.0) == 0.0)
    m2.Minimize((x2 - 5.0) ** 2)
    m2.solver_options = ["domain_guard off"]
    with pytest.raises(gekko_rust.DomainEvaluationError):
        gekko_rust.solve(m2, disp=False)


def test_tiered_equations_and_automatic_equation_give_up():
    gekko_rust.install_extension()
    try:
        # Explicit priority tiers: Tier 1 (x >= 5) beats Tier 2 (x <= 3).
        m = GEKKO(remote=False)
        x = m.Var(value=1.0, lb=0.0, ub=10.0)
        m.Equation(x >= 5.0, tier=1)
        m.Equation(x <= 3.0, tier=2)
        m.Minimize(x**2)

        res = gekko_rust.solve(m, disp=False)
        assert res.success
        assert x.value[0] == pytest.approx(5.0, abs=1e-4)
        assert len(res.released_equations) == 1
        assert res.released_equations[0]["tier"] == 2
        assert res.released_equations[0]["violation"] == pytest.approx(2.0, abs=1e-3)

        # m.Equations with per-equation tier and weight lists.
        m_list = GEKKO(remote=False)
        xl = m_list.Var(value=1.0, lb=0.0, ub=10.0)
        m_list.Equations([xl >= 5.0, xl <= 3.0], tier=[1, 2], weight=[10.0, 1.0])
        m_list.Minimize(xl**2)
        res_list = gekko_rust.solve(m_list, disp=False)
        assert res_list.success
        assert xl.value[0] == pytest.approx(5.0, abs=1e-4)
    finally:
        gekko_rust.uninstall_extension()

    # Without install_extension(), setting .tier/.weight on the returned EquationObj also works.
    m_attr = GEKKO(remote=False)
    xa = m_attr.Var(value=1.0, lb=0.0, ub=10.0)
    e1 = m_attr.Equation(xa >= 5.0)
    e1.tier = 1
    e2 = m_attr.Equation(xa <= 3.0)
    e2.tier = 2
    m_attr.Minimize(xa**2)
    res_attr = gekko_rust.solve(m_attr, disp=False)
    assert res_attr.success
    assert xa.value[0] == pytest.approx(5.0, abs=1e-4)

    # Un-tiered infeasible model fails when equation_give_up is off (default),
    # and recovers cleanly when equation_give_up is enabled.
    m_off = GEKKO(remote=False)
    x_off = m_off.Var(value=2.0, lb=0.0, ub=10.0)
    m_off.Equation(x_off >= 6.0)
    m_off.Equation(x_off <= 4.0)
    m_off.Minimize((x_off - 5.0) ** 2)
    res_off = gekko_rust.solve(m_off, disp=False, debug=0)
    assert not res_off.success

    m_on = GEKKO(remote=False)
    x_on = m_on.Var(value=2.0, lb=0.0, ub=10.0)
    m_on.Equation(x_on >= 6.0)
    m_on.Equation(x_on <= 4.0)
    m_on.Minimize((x_on - 5.0) ** 2)
    m_on.solver_options = ["equation_give_up on"]
    res_on = gekko_rust.solve(m_on, disp=False)
    assert res_on.success
    assert len(res_on.released_equations) >= 1
    assert math.isfinite(x_on.value[0])


def test_dynamic_mpc_cv_tier_and_move_blocking():
    m = GEKKO(remote=False)
    m.time = np.linspace(0.0, 10.0, 11)
    u = m.MV(value=0.0, lb=0.0, ub=1.0)
    u.STATUS = 1
    u.DCOST = 0.01
    y = m.CV(value=0.0)
    y.STATUS = 1
    y.SP = 5.0  # Unreachable with u <= 1 (max steady-state y = 1)
    y.LOWER = 2.0  # Infeasible hard lower limit, lifted to soft tier 1
    y.TIER = 1
    m.Equation(2.0 * y.dt() == -y + u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.solver_options = ["control_horizon 4", "move_blocking 1,1,2"]

    res = gekko_rust.solve(m, disp=False)
    assert res.success
    assert y.value[-1] > 0.9
