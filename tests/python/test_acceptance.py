"""Spec mandatory acceptance test: Rust evaluates the actual GEKKO equation."""

from chameleon import GEKKO

from chameleon import compile_model


def test_acceptance_model_residual_zero(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=2.0)
    y = m.Var(value=3.0)
    m.Equation(x**2 + y == 7)
    compiled = compile_model(m)
    residuals = compiled.evaluate_constraints()
    assert abs(residuals[0]) < 1e-10
    isolated_solve.assert_clean(m)


def test_acceptance_model_other_point(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=2.0)
    y = m.Var(value=3.0)
    m.Equation(x**2 + y == 7)
    compiled = compile_model(m)
    # 1**2 + 1 - 7 = -5 exactly
    residuals = compiled.evaluate_constraints(x=[1.0, 1.0])
    assert abs(residuals[0] - (-5.0)) <= 1e-12 * 5.0
    isolated_solve.assert_clean(m)
