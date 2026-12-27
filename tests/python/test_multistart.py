"""Opt-in multi-start of models without integer variables (`nlp_starts`, contracts A-51).

Every Rust-path test runs under ``isolated_solve`` (contracts §11.6) and checks ``assert_clean``.
The optimum of GEKKO's Global_Optimization example (936 at (0, 0, 8); 951 at (7, 0, 0) is
another local minimum) comes from a grid search over the feasible set; local GEKKO
(APOPT and IPOPT, 2026-12-16) reaches 936 from the start used here.
"""

import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _global_optimization(start, options):
    m = GEKKO(remote=False)
    x1, x2, x3 = [m.Var(value=s, lb=0) for s in start]
    m.Equation(8 * x1 + 14 * x2 + 7 * x3 == 56)
    m.Equation(x1**2 + x2**2 + x3**2 >= 25)
    m.Minimize(1000 - x1**2 - 2 * x2**2 - x3**2 - x1 * x2 - x1 * x3)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = options
    m.solve(disp=False, debug=1)
    return m, (x1, x2, x3)


def test_nlp_starts_reach_the_global_optimum(isolated_solve, ext):
    m, _ = _global_optimization([6, 0, 3], [])
    isolated_solve.assert_clean(m)
    assert m.options.OBJFCNVAL == pytest.approx(951.0, abs=1e-5)  # a local minimum
    assert m._rust_result.multistart is None

    m, x = _global_optimization([6, 0, 3], ["nlp_starts 4"])
    isolated_solve.assert_clean(m)
    assert m.options.APPSTATUS == 1
    assert m.options.OBJFCNVAL == pytest.approx(936.0, abs=1e-5)
    assert [v.value[0] for v in x] == pytest.approx([0.0, 0.0, 8.0], abs=1e-4)
    ms = m._rust_result.multistart
    assert ms["starts"] == 4 and ms["chosen"] > 0
    assert len(ms["objectives"]) == 4
    assert min(o for o in ms["objectives"] if o is not None) == pytest.approx(936.0, abs=1e-5)


def test_nlp_starts_keep_a_convex_answer(isolated_solve, ext):
    m = GEKKO(remote=False)
    x = m.Var(3, lb=-5, ub=5)
    y = m.Var(0.5)
    m.Minimize((x - 1) ** 2 + (y + 2) ** 2)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = ["nlp_starts 3"]
    m.solve(disp=False, debug=1)
    isolated_solve.assert_clean(m)
    assert x.value[0] == pytest.approx(1.0, abs=1e-6)
    assert y.value[0] == pytest.approx(-2.0, abs=1e-6)
    assert m._rust_result.multistart["chosen"] == 0


def test_nlp_starts_refused_with_integer_variables(isolated_solve, ext):
    m = GEKKO(remote=False)
    k = m.Var(1, lb=0, ub=5, integer=True)
    m.Minimize((k - 1.7) ** 2)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = ["nlp_starts 3"]
    with pytest.raises(gekko_rust.UnsupportedFeatureError, match="minlp_root_starts"):
        m.solve(disp=False)
