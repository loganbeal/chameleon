"""Tests for the standalone ``chameleon`` package and one-line GEKKO drop-in API."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import chameleon
from chameleon import GEKKO, Chameleon, Gekko, gekko


def test_drop_in_aliases_are_identical():
    assert gekko is GEKKO
    assert Gekko is GEKKO
    assert Chameleon is GEKKO


def test_no_upstream_gekko_imported_in_fresh_process():
    """Using chameleon must not require or import the upstream ``gekko`` package."""
    code = (
        "import sys; "
        "from chameleon import gekko; "
        "m = gekko(); "
        "x = m.Var(value=1, lb=0, ub=10); "
        "m.Equation(x**2 == 9); "
        "m.solve(disp=False); "
        "assert abs(x.value[0] - 3.0) < 1e-6; "
        "assert 'gekko' not in sys.modules, 'upstream gekko was unexpectedly imported'; "
        "assert 'gekko_rust' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_one_line_replacement_hs071(isolated_solve):
    """Standard GEKKO optimization runs out-of-the-box with only ``from chameleon import gekko``."""
    m = gekko(remote=False)
    x1, x2, x3, x4 = [m.Var(value=v, lb=1, ub=5) for v in (1, 5, 5, 1)]
    m.Equation(x1 * x2 * x3 * x4 >= 25)
    m.Equation(x1**2 + x2**2 + x3**2 + x4**2 == 40)
    m.Minimize(x1 * x4 * (x1 + x2 + x3) + x3)
    m.solve(disp=False)

    assert m.options.APPSTATUS == 1
    assert m.options.SOLVESTATUS == 1
    assert m.options.OBJFCNVAL == pytest.approx(17.0140172891, rel=1e-6)
    assert [v.value[0] for v in (x1, x2, x3, x4)] == pytest.approx(
        [1.0, 4.742999637, 3.821149984, 1.379408291], abs=2e-5
    )
    assert m._chameleon_result is m._rust_result
    assert m._chameleon_result.success is True
    isolated_solve.assert_clean(m)


def test_default_remote_false_and_remote_true_rejected(isolated_solve):
    """Default ``gekko()`` runs locally; explicit ``remote=True`` is rejected."""
    m_local = gekko()
    x = m_local.Var(value=2)
    m_local.Equation(x == 5)
    m_local.solve(disp=False)
    assert x.value[0] == pytest.approx(5.0, abs=1e-7)

    m_remote = gekko(remote=True)
    y = m_remote.Var(value=1)
    m_remote.Equation(y == 2)
    with pytest.raises(chameleon.UnsupportedFeatureError):
        m_remote.solve(disp=False)
    isolated_solve.assert_clean(m_local)


def test_one_line_replacement_mpc(isolated_solve):
    """IMODE 6 MPC works with zero extra configuration beyond ``from chameleon import gekko``."""
    m = gekko()
    m.time = np.linspace(0, 20, 41)

    u = m.MV(value=0, lb=0, ub=100)
    u.STATUS = 1
    u.DCOST = 0.1

    y = m.CV(value=0)
    y.STATUS = 1
    y.SP = 40
    y.TR_INIT = 1
    y.TAU = 2

    m.Equation(5 * y.dt() == -y + 0.8 * u)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.solve(disp=False)

    assert m.options.APPSTATUS == 1
    assert y.value[-1] == pytest.approx(40.0, abs=0.5)
    assert 0.0 <= u.value[1] <= 100.0
    isolated_solve.assert_clean(m)


def test_tiered_equations_and_properties(isolated_solve):
    """Bundled GEKKO frontend supports ``tier=`` / ``weight=`` on ``m.Equation``."""
    m = gekko()
    x = m.Var(value=0, lb=0, ub=10)
    m.Equation(x >= 6, tier=1, weight=10.0)
    m.Equation(x <= 4)  # hard upper bound conflicts with soft tier-1 lower bound
    m.Minimize((x - 1) ** 2)
    m.solve(disp=False)

    assert m.options.APPSTATUS == 1
    assert x.value[0] <= 4.0 + 1e-5
    isolated_solve.assert_clean(m)


def test_version_and_exception_hierarchy():
    assert isinstance(chameleon.__version__, str) and len(chameleon.__version__) > 0
    assert issubclass(chameleon.SolveError, chameleon.ChameleonError)
    assert issubclass(chameleon.ModelError, chameleon.ChameleonError)
    assert issubclass(chameleon.ParseError, chameleon.ModelError)
    assert issubclass(chameleon.UnsupportedFeatureError, chameleon.ModelError)
    assert chameleon.GekkoRustError is chameleon.ChameleonError


def test_mv_newval_lstval_and_cv_model_populated(isolated_solve):
    """MV.NEWVAL / MV.LSTVAL and CV.MODEL are written back after dynamic MPC solves."""
    m = gekko()
    m.time = np.linspace(0, 10, 11)
    u = m.MV(value=0.0, lb=0.0, ub=50.0)
    u.STATUS = 1
    u.DCOST = 0.1
    y = m.CV(value=0.0)
    y.STATUS = 1
    y.SP = 10.0
    m.Equation(2 * y.dt() == -y + u)
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.solve(disp=False)

    assert u.LSTVAL == pytest.approx(u.value[0])
    assert u.NEWVAL == pytest.approx(u.value[1])
    assert y.MODEL == pytest.approx(y.value[0])
    isolated_solve.assert_clean(m)
