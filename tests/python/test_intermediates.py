"""End-to-end Python tests for explicit intermediates, intermediate sensitivities (dw/dx),
CPR forward-mode Jacobian coloring on shared intermediates, and automatic explicit
equation elimination (m.options.REDUCE / intermediate_elimination)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from gekko import GEKKO

import gekko_rust


def _m() -> GEKKO:
    return GEKKO(remote=False)


def test_explicit_arrhenius_intermediates_match_implicit_and_reduce(isolated_solve):
    def build(use_intermediates: bool) -> tuple[GEKKO, list]:
        m = _m()
        T = m.Var(value=340.0, lb=280.0, ub=450.0)
        Ca = m.Var(value=0.5, lb=0.01, ub=2.0)
        q = m.Var(value=1.0, lb=0.2, ub=5.0)
        k_expr = 2e5 * m.exp(-4200.0 / T)
        if use_intermediates:
            k = m.Intermediate(k_expr, name="k_rate")
            r = m.Intermediate(k * Ca**2 / (1.0 + 1.5 * Ca), name="rxn_rate")
        else:
            k = m.Var(value=1.0)
            r = m.Var(value=0.5)
            m.Equation(k == k_expr)
            m.Equation(r == k * Ca**2 / (1.0 + 1.5 * Ca))
        m.Equation(q * (2.0 - Ca) == 10.0 * r)
        m.Maximize(q * (2.0 - Ca) - 5e-4 * (T - 300.0) ** 2)
        m.options.IMODE = 3
        return m, [T, Ca, q, k, r]

    m_exp, v_exp = build(True)
    res_exp = gekko_rust.solve(m_exp, disp=False)
    assert res_exp.success
    assert res_exp.domain_guards == 0
    assert res_exp.eliminated_intermediates == 0

    m_imp, v_imp = build(False)
    res_imp = gekko_rust.solve(m_imp, disp=False)
    assert res_imp.success
    assert res_imp.eliminated_intermediates == 0

    m_red, v_red = build(False)
    m_red.options.REDUCE = 3
    res_red = gekko_rust.solve(m_red, disp=False)
    assert res_red.success
    assert res_red.eliminated_intermediates == 2

    for i in range(5):
        assert v_exp[i].value[0] == pytest.approx(v_imp[i].value[0], rel=1e-5, abs=1e-6)
        assert v_red[i].value[0] == pytest.approx(v_imp[i].value[0], rel=1e-5, abs=1e-6)
    assert res_exp.objective == pytest.approx(res_imp.objective, abs=1e-6)
    assert res_red.objective == pytest.approx(res_imp.objective, abs=1e-6)
    for l_red, l_imp in zip(res_red.lambda_, res_imp.lambda_):
        assert l_red == pytest.approx(l_imp, rel=1e-4, abs=1e-5)

    isolated_solve.assert_clean(m_exp)
    isolated_solve.assert_clean(m_imp)
    isolated_solve.assert_clean(m_red)


def test_intermediate_jacobian_and_cpr_forward_coloring(isolated_solve):
    m = _m()
    xs = [m.Var(value=0.5 + 0.2 * i) for i in range(4)]
    w0 = m.Intermediate(xs[0] + xs[1])
    prev = w0
    for stage in range(1, 10):
        prev = m.Intermediate(m.sin(prev) + m.exp(0.1 * xs[stage % 4]) * prev)
    for r in range(16):
        m.Equation((1.0 + 0.1 * r) * prev + 0.2 * (r + 1) * xs[r % 4] == float(r))

    c = gekko_rust.compile_model(m)
    assert c.jacobian_uses_forward_coloring is True
    assert c.jacobian_colors == 4

    x = [0.6, 0.8, 1.0, 1.2]
    rows, cols = c.intermediate_jacobian_structure()
    vals = c.evaluate_intermediate_jacobian(x)
    dense = np.zeros((len(c.intermediate_names), len(x)))
    for r, col, v in zip(rows, cols, vals):
        dense[r, col] += v

    h = 1e-5
    for col in range(len(x)):
        xp = list(x)
        xm = list(x)
        xp[col] += h
        xm[col] -= h
        fd = (
            np.asarray(c.evaluate_intermediates(xp)) - np.asarray(c.evaluate_intermediates(xm))
        ) / (2.0 * h)
        assert np.allclose(dense[:, col], fd, rtol=1e-7, atol=1e-8)

    isolated_solve.assert_clean(m)


def test_intermediate_relational_expression_is_rejected(isolated_solve):
    m = _m()
    x = m.Var(1.0)
    m.Intermediate(x == 2.0)
    with pytest.raises(gekko_rust.ModelError):
        gekko_rust.compile_model(m)
    isolated_solve.assert_clean(m)


def test_dynamic_imode6_with_nonlinear_and_derivative_intermediates(isolated_solve):
    m = _m()
    m.time = np.linspace(0.0, 4.0, 9)
    u = m.MV(value=0.0, lb=0.0, ub=2.0)
    u.STATUS = 1
    u.DCOST = 0.01
    x = m.CV(value=0.0)
    x.STATUS = 1
    x.SP = 1.0
    x.WSP = 10.0

    k_eff = m.Intermediate(0.5 + 0.3 * m.exp(-u))
    rate = m.Intermediate(x.dt())
    m.Equation(rate == -k_eff * x + u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    res = gekko_rust.solve(m, disp=False)
    assert res.success
    for uk, kk in zip(u.value, k_eff.value):
        assert kk == pytest.approx(0.5 + 0.3 * math.exp(-uk), abs=1e-10)
    isolated_solve.assert_clean(m)


def test_solver_options_intermediate_elimination_controls(isolated_solve):
    m = _m()
    x = m.Var(value=1.0, lb=0.1, ub=5.0)
    y = m.Var(value=1.0)
    m.Equation(y == m.exp(0.5 * x))
    m.Minimize((y - 2.0) ** 2)
    m.solver_options = ["intermediate_elimination on", "intermediate_max_vars 4"]
    res = gekko_rust.solve(m, disp=False)
    assert res.success
    assert res.eliminated_intermediates == 1
    assert x.value[0] == pytest.approx(2.0 * math.log(2.0), abs=1e-6)
    assert y.value[0] == pytest.approx(2.0, abs=1e-6)
    isolated_solve.assert_clean(m)
