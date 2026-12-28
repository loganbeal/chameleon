"""Pinned GEKKO 1.3.3 contract tests C-01 .. C-14.

Source: docs/compatibility/gekko-1.3.3-integration-contracts.md section 12.
Each test pins observed behaviour of the installed GEKKO so that a future
release changing it fails loudly.  No test runs GEKKO.
"""

import os
import re

import numpy as np
import pytest
from gekko import GEKKO
from gekko import properties as P

from conftest import ExternalProcessBlocked


@pytest.fixture
def m():
    return GEKKO(remote=False)


def txt(e):
    return str(e)


# ---------------------------------------------------------------- C-01
def test_c01_operator_text_forward(m):
    """C-01 (§2): forward operator text."""
    x = m.Var(name="x")
    y = m.Var(name="y")
    assert txt(x + y) == "(x+y)"
    assert txt(x - y) == "(x-y)"
    assert txt(x * y) == "((x)*(y))"
    assert txt(x / y) == "((x)/(y))"
    assert txt(x**y) == "((x)^(y))"
    assert txt(-x) == "(-x)"
    assert txt(x + 1) == "(x+1)"
    assert txt(x - 1) == "(x-1)"
    assert txt(x * 2) == "((x)*(2))"
    assert txt(x / 2) == "((x)/(2))"
    assert txt(x**2) == "((x)^(2))"


def test_c01_operator_text_reflected(m):
    """C-01 (§2): reflected forms; reflected / and ** have no inner parentheses."""
    x = m.Var(name="x")
    assert txt(2 + x) == "(2+x)"
    assert txt(2 - x) == "(2-x)"
    assert txt(2 * x) == "((2)*(x))"
    assert txt(2 / x) == "(2/x)"
    assert txt(2**x) == "(2^x)"


def test_c01_comparison_and_abs_text(m):
    """C-01 (§2): comparisons and abs() text."""
    x = m.Var(name="x")
    y = m.Var(name="y")
    assert txt(x == y) == "x=y"
    assert txt(x < y) == "x<y"
    assert txt(x <= y) == "x<=y"
    assert txt(x > y) == "x>y"
    assert txt(x >= y) == "x>=y"
    assert txt(abs(x)) == "abs(x)"


# ---------------------------------------------------------------- C-02
@pytest.mark.parametrize(
    "fn,expected",
    [
        ("abs", "abs(z)"),
        ("acos", "acos(z)"),
        ("asin", "asin(z)"),
        ("atan", "atan(z)"),
        ("acosh", "log(z+sqrt((z)^2-1))"),
        ("asinh", "log(z+sqrt((z)^2+1))"),
        ("atanh", "0.5*log((1+z)/(1-z))"),
        ("cos", "cos(z)"),
        ("sin", "sin(z)"),
        ("tan", "tan(z)"),
        ("cosh", "cosh(z)"),
        ("sinh", "sinh(z)"),
        ("tanh", "tanh(z)"),
        ("erf", "erf(z)"),
        ("erfc", "erfc(z)"),
        ("exp", "exp(z)"),
        ("log", "log(z)"),
        ("log10", "log10(z)"),
        ("sqrt", "sqrt(z)"),
        ("sigmoid", "sigmd(z)"),
    ],
)
def test_c02_function_text(m, fn, expected):
    """C-02 (§2.1): function text including expanded acosh/asinh/atanh, sigmoid->sigmd."""
    z = m.Var(name="z")
    assert txt(getattr(m, fn)(z)) == expected


# ---------------------------------------------------------------- C-03
def test_c03_default_names_shared_counters(m):
    """C-03 (§3): v<N> shared across Var/SV/CV; p<N> shared across Param/FV/MV."""
    assert [m.Var().name, m.SV().name, m.CV().name] == ["v1", "v2", "v3"]
    assert [m.Param().name, m.FV().name, m.MV().name] == ["p1", "p2", "p3"]
    assert m.Var().name == "v4"
    assert m.Param().name == "p4"


def test_c03_integer_prefix(m):
    """C-03 (§3): integer FV/MV/SV/CV get 'int_' prepended."""
    assert m.FV(integer=True).name.startswith("int_")
    assert m.MV(integer=True).name.startswith("int_")


def test_c03_intermediate_names_process_global():
    """C-03 (§3): 'i<N>' from a process-global counter; a second model does not restart."""
    m1 = GEKKO(remote=False)
    a = m1.Intermediate(m1.Var() + 1)
    b = m1.Intermediate(m1.Var() * 2)
    m2 = GEKKO(remote=False)
    c = m2.Intermediate(m2.Var() + 1)
    nums = []
    for i in (a, b, c):
        mt = re.fullmatch(r"i(\d+)", i.name)
        assert mt, i.name
        nums.append(int(mt.group(1)))
    assert nums[1] == nums[0] + 1
    assert nums[2] == nums[1] + 1  # not restarted at i0 in the second model


# ---------------------------------------------------------------- C-04
def test_c04_name_sanitizing_lowercase(m):
    """C-04 (§3): name= -> re.sub(r'\\W+','_',name).lower()."""
    assert m.Var(name="My Var-1").name == "my_var_1"
    assert m.Param(name="A b").name == "a_b"
    assert m.FV(name="Q-R").name == "q_r"
    assert m.Intermediate(m.Var(name="z"), name="Q-r").name == "q_r"


# ---------------------------------------------------------------- C-05
def test_c05_derivative_token(m):
    """C-05 (§5): x.dt() is '$'+name and appears so in equation text."""
    m.time = [0, 1, 2]
    x = m.Var(name="x")
    assert str(x.dt()) == "$x"
    eq = m.Equation(x.dt() == -x)
    assert str(eq) == "$x=(-x)"
    assert str(m._equations[-1]) == "$x=(-x)"


# ---------------------------------------------------------------- C-06
def test_c06_objective_prefixes(m):
    """C-06 (§2/§6): Obj/Minimize -> 'minimize ', Maximize -> 'maximize '."""
    x = m.Var(name="x")
    m.Obj(x)
    m.Minimize(x**2)
    m.Maximize(x)
    assert m._objectives == ["minimize x", "minimize ((x)^(2))", "maximize x"]


# ---------------------------------------------------------------- C-07
def test_c07_connection_forms(m):
    """C-07 (§7): Connection string forms and spacing."""
    m.time = [0, 1, 2]
    a = m.Var(name="a")
    b = m.Var(name="b")
    m.Connection(a, b)
    assert m._connections == ["a=b"]
    m._connections.clear()
    m.Connection(a)
    assert m._connections == ["a=fixed"]
    m._connections.clear()
    m.Connection(a, 3.0)
    assert m._connections == ["a=3.0", "a=fixed"]
    assert a._override_csv == [(0, 3.0)]


def test_c07_fix_free_forms(m):
    """C-07 (§7): fix_initial, fix_final, free, free_initial, fixed_initial=False."""
    m.time = [0, 1, 2]
    a = m.Var(name="a")
    m.fix_initial(a, 1.0)
    assert m._connections == ["p(1).n(1).a=1.0", "p(1).n(1).a=fixed"]
    m._connections.clear()
    m.fix_final(a, 2.0)
    assert m._connections == ["p(end).n(end).a=2.0", "p(end).n(end).a=fixed"]
    m._connections.clear()
    m.free(a)
    assert m._connections == ["a=calculated"]
    m._connections.clear()
    m.free(a, 3)
    assert m._connections == ["p(3).n(end).a=calculated"]
    m._connections.clear()
    m.free_initial(a)
    assert m._connections == ["p(1).n(1).a=calculated"]
    m._connections.clear()
    m.Var(name="w", fixed_initial=False)
    assert m._connections == ["p(1).n(1).w=calculated"]


# ---------------------------------------------------------------- C-08
def test_c08_sum_vsum_periodic_abs2(m):
    """C-08 (§8.1): object and wiring strings (k = len(_objects)+1)."""
    m.time = [0, 1, 2]
    x, y, z = (m.Var(name=n) for n in "xyz")
    r = m.sum([x, y, z])
    assert m._objects == ["sum_1 = sum(3)"]
    assert m._connections == [
        "x = sum_1.x[1]",
        "y = sum_1.x[2]",
        "z = sum_1.x[3]",
        f"{r.name} = sum_1.y",
    ]
    n = len(m._connections)
    s = m.vsum(x)
    m.periodic(x)
    a = m.abs2(x)
    assert m._objects[1:] == ["vsum_obj_2 = vsum", "periodic_obj_3 = periodic", "abs2_4 = abs"]
    assert m._connections[n:] == [
        "x = vsum_obj_2.x",
        f"{s.name} = vsum_obj_2.y",
        "x = periodic_obj_3.x",
        "x = abs2_4.x",
        f"{a.name} = abs2_4.y",
    ]


def test_c08_pwl_writes_file(m):
    """C-08 (§8.1): pwl<k> object, ports, data file pwl<k>.txt in _path."""
    x, y = m.Var(name="x"), m.Var(name="y")
    m.pwl(x, y, [0, 1, 2], [0, 1, 4])
    assert m._objects == ["pwl1 = pwl"]
    assert m._connections == ["x = pwl1.x", "y = pwl1.y"]
    assert "pwl1.txt" in os.listdir(m._path)


def test_c08_cspline_writes_file(m):
    """C-08 (§8.1): cspline<k> object, ports, data file cspline<k>.csv in _path."""
    x, y = m.Var(name="x"), m.Var(name="y")
    m.cspline(x, y, np.array([0, 1, 2, 3.0]), np.array([0, 1, 4, 9.0]))
    assert m._objects == ["cspline1 = cspline"]
    assert m._connections == ["x = cspline1.x_data", "y = cspline1.y_data"]
    assert "cspline1.csv" in os.listdir(m._path)


# ---------------------------------------------------------------- C-09
def test_c09_option_lists():
    """C-09 (§4.3): properties.py option lists equal the documented table."""
    param_in = ["LOWER", "UPPER"]
    fv_in = [
        "LOWER",
        "UPPER",
        "CRITICAL",
        "DMAX",
        "DMAXHI",
        "DMAXLO",
        "FSTATUS",
        "LOWER",
        "MEAS",
        "PSTATUS",
        "STATUS",
        "UPPER",
        "VDVL",
        "VLACTION",
        "VLHI",
        "VLLO",
    ]
    assert P.Param_input_options == param_in
    assert P.Param_inout_options == ["VALUE"]
    assert P.Param_output_options == []
    assert P.FV_input_options == fv_in
    assert sorted(set(P.FV_input_options)) == sorted(
        [
            "LOWER",
            "UPPER",
            "CRITICAL",
            "DMAX",
            "DMAXHI",
            "DMAXLO",
            "FSTATUS",
            "MEAS",
            "PSTATUS",
            "STATUS",
            "VDVL",
            "VLACTION",
            "VLHI",
            "VLLO",
        ]
    )
    assert P.FV_inout_options == ["VALUE"]
    assert P.FV_output_options == ["LSTVAL", "NEWVAL"]
    assert P.MV_input_options == fv_in + ["COST", "DCOST", "MV_STEP_HOR", "REQONCTRL", "TIER"]
    assert P.MV_inout_options == ["VALUE"]
    assert P.MV_output_options == ["LSTVAL", "NEWVAL", "AWS", "DPRED", "NXTVAL", "PRED"]
    assert P.Var_input_options == ["LOWER", "UPPER"]
    assert P.Var_inout_options == ["VALUE"]
    assert P.Var_output_options == []
    assert P.SV_input_options == ["LOWER", "UPPER", "FSTATUS", "MEAS"]
    assert P.SV_inout_options == ["VALUE"]
    assert P.SV_output_options == ["MODEL", "PRED"]
    assert P.CV_input_options == [
        "LOWER",
        "UPPER",
        "FSTATUS",
        "MEAS",
        "COST",
        "CRITICAL",
        "FDELAY",
        "MEAS_GAP",
        "PSTATUS",
        "SP",
        "SPHI",
        "SPLO",
        "STATUS",
        "TAU",
        "TIER",
        "TR_INIT",
        "TR_OPEN",
        "VDVL",
        "VLACTION",
        "VLHI",
        "VLLO",
        "WMEAS",
        "WMODEL",
        "WSP",
        "WSPHI",
        "WSPLO",
    ]
    assert P.CV_inout_options == ["VALUE", "BIAS"]
    assert P.CV_output_options == ["MODEL", "PRED", "LSTVAL"]
    assert P.global_options_outputs == [
        "APPINFO",
        "APPINFOCHG",
        "APPSTATUS",
        "CTRLMODE",
        "ITERATIONS",
        "OBJFCNVAL",
        "SOLVESTATUS",
        "SOLVETIME",
    ]
    assert P.global_options_inout == [
        "BAD_CYCLES",
        "COLDSTART",
        "CTRL_HOR",
        "CTRL_TIME",
        "CYCLECOUNT",
        "PRED_HOR",
        "PRED_TIME",
    ]


# ---------------------------------------------------------------- C-10
def test_c10_global_option_defaults(m):
    """C-10 (§9): global option defaults (these read as success before any solve)."""
    o = m.options
    assert o.APPSTATUS == 1
    assert o.SOLVESTATUS == 1
    assert o.OBJFCNVAL == 0.0
    assert o.ITERATIONS == 1
    assert o.SOLVETIME == 1.0
    assert o.CYCLECOUNT == 0
    assert o.SOLVER == 3
    assert o.SOLVER_EXTENSION == 0
    assert o.IMODE == 3
    assert o.NODES == 2
    assert o.MAX_ITER == 250


# ---------------------------------------------------------------- C-11
def test_c11_rust_with_default_solver_raises(m, isolated_solve):
    """C-11 (§11.3): SOLVER_EXTENSION='RUST' with numeric SOLVER -> ValueError mentioning SOLVER."""
    m.Var()
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(ValueError, match="SOLVER"):
        m.solve(disp=False)
    isolated_solve.assert_clean(m)


def test_c11_rust_with_string_solver_raises(m, isolated_solve):
    """C-11 (§11.3): SOLVER='rust' -> ValueError 'not recognized'."""
    m.Var()
    m.options.SOLVER_EXTENSION = "RUST"
    m.options.SOLVER = "rust"
    with pytest.raises(ValueError, match="not recognized"):
        m.solve(disp=False)
    m.options.SOLVER = 3
    assert m.options.SOLVER == 3
    isolated_solve.assert_clean(m)


def test_c11_extension_zero_solves_locally(m, isolated_solve):
    """C-11: SOLVER_EXTENSION=0 solves locally in Rust without external processes."""
    import gekko_rust

    gekko_rust.install_extension()
    try:
        x = m.Var(value=1)
        m.Equation(x**2 == 4)
        m.solve(disp=False)
        assert m.options.APPSTATUS == 1
        isolated_solve.assert_clean(m)
    finally:
        gekko_rust.uninstall_extension()


# ---------------------------------------------------------------- C-12
def test_c12_value_change_transitions(m):
    """C-12 (§4.2/§9): GK_Value.change on scalar set, array set, element set."""
    assert m.Var(value=None).value.change is False
    assert m.Var(value=2).value.change is True
    v = m.Var(value=None)
    v.value = [1, 2, 3]
    assert v.value.change is True
    # element set while change is True leaves it True
    v.value[1] = 9
    assert v.value.change is True
    # reset, then element assignment records indices
    v.value.change = False
    v.value[1] = 9
    assert v.value.change == [1]
    v.value[2] = 8
    assert v.value.change == [1, 2]


# ---------------------------------------------------------------- C-13
def test_c13_entities_unhashable(m):
    """C-13 (§12): GEKKO entities are unhashable."""
    for ent in (m.Var(), m.Param(), m.FV(), m.MV(), m.SV(), m.CV()):
        with pytest.raises(TypeError):
            hash(ent)
        with pytest.raises(TypeError):
            {ent: 1}


# ---------------------------------------------------------------- C-14
def test_c14_global_output_write_protection(m):
    """C-14 (§4.3): output option set raises AttributeError; (True, v) override works."""
    with pytest.raises(AttributeError):
        m.options.APPSTATUS = 0
    assert m.options.APPSTATUS == 1
    m.options.APPSTATUS = (True, 0)
    assert m.options.APPSTATUS == 0


def test_c14_cv_output_write_protection(m):
    """C-14 (§4.3): CV.PRED is an output: plain set raises, tuple override works."""
    cv = m.CV()
    with pytest.raises(AttributeError):
        cv.PRED = 1
    cv.PRED = (True, 5)
    assert cv.PRED == 5


def test_c14_unknown_option_raises(m):
    """C-14 (§4.3): setting an unknown option raises."""
    with pytest.raises(AttributeError):
        m.options.NOT_AN_OPTION = 1


# ---------------------------------------------------------------- P0-12
def test_p012_fixture_is_real(m, isolated_solve):
    """Roadmap P0-12: isolated_solve blocks subprocesses while allowing in-process solves."""
    with pytest.raises(ExternalProcessBlocked):
        import subprocess

        subprocess.Popen(["true"])
