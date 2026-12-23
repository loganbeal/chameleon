"""Edge cases of the Python adapter, the native entry points and the solve log (coverage pass).

Each test pins one behaviour that no other test reaches: option conversion, invalid option
values, native argument checks, solver status names, sequential-mode log lines. Every test runs
under ``no_apmonitor`` (contracts 11.6).
"""

import json
import math

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402

from gekko_rust import _native, model_adapter  # noqa: E402

T5 = np.linspace(0, 2, 5)


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _m():
    return GEKKO(remote=False)


def _hs071(m):
    x = [m.Var(v, lb=1, ub=5) for v in (1, 5, 5, 1)]
    m.Equation(x[0] * x[1] * x[2] * x[3] >= 25)
    m.Equation(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 == 40)
    m.Minimize(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    return x


def _decay_model(imode=4, time=T5):
    m = _m()
    m.time = time
    x = m.Var(1.0)
    m.Equation(x.dt() == -x)
    m.options.IMODE = imode
    m.options.SOLVER_EXTENSION = "RUST"
    return m, x


# ---- AST and legacy expression diagnostics ----------------------------------------------------


def test_objective_without_sense_is_a_parse_error(no_apmonitor):
    m = _m()
    m.Var(1.0)
    m._objectives.append("v1")  # what m.Obj never produces
    with pytest.raises(gekko_rust.ParseError, match="objective must start with") as ei:
        gekko_rust.compile_model(m)
    assert ei.value.diagnostics[0]["entity"] == "objective 1"


def test_objective_parse_error_span_is_shifted_by_the_prefix(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 1)
    m.Obj("v1 +")
    d = gekko_rust.check(m)
    assert d[0]["kind"] == "ParseError" and d[0]["entity"] == "objective 1"
    # "minimize " is 9 bytes; the error is at the end of "v1 +" (4 bytes) -> 13
    assert d[0]["source"] == "minimize v1 +" and tuple(d[0]["span"]) == (13, 13)
    with pytest.raises(gekko_rust.ParseError, match="unexpected end of expression"):
        gekko_rust.compile_model(m)


def test_unparsable_equation_string_raises_parse_error(no_apmonitor):
    m = _m()
    m.Var(1.0)
    m.Equation("x +")
    with pytest.raises(gekko_rust.ParseError, match="unexpected end of expression") as ei:
        gekko_rust.compile_model(m)
    assert isinstance(ei.value, gekko_rust.ModelError)
    assert ei.value.diagnostics[0]["entity"] == "equation 1"


def test_direct_ast_equation_missing_rel_and_bad_index(no_apmonitor):
    m = _m()
    m.Var(1.0)
    raw = gekko_rust.inspect(m)
    raw["equations"] = [{"ops": [("name", "v1")], "lhs": 0, "rel": None, "rhs": 0}]
    with pytest.raises(gekko_rust.ParseError, match="no relational operator"):
        _native.compile_raw(raw, "evaluate")
    raw["equations"] = [{"ops": [("+", 0, 0)], "lhs": 0, "rel": "=", "rhs": 0}]
    with pytest.raises(gekko_rust.ModelError, match="not topologically ordered"):
        _native.compile_raw(raw, "evaluate")


# ---- native raw-model entry points ------------------------------------------------------------


def test_raw_to_json_round_trips_the_capture(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    d = json.loads(_native.raw_to_json(gekko_rust.inspect(m)))
    assert d["schema_version"] == "raw-gekko/0"
    assert d["variables"][0]["name"] == "v1"
    assert len(d["equations"]) == 1
    assert d["equations"][0]["rel"] == "=" and "ops" in d["equations"][0]


def test_unknown_entity_class_in_a_raw_model_is_a_value_error(no_apmonitor):
    m = _m()
    m.Var(1.0)
    raw = gekko_rust.inspect(m)
    raw["variables"][0]["class"] = "Bogus"
    with pytest.raises(ValueError, match="unknown entity class 'Bogus'"):
        _native.compile_raw(raw, "evaluate")
    with pytest.raises(ValueError, match="unknown entity class 'Bogus'"):
        _native.check_raw(raw, "evaluate")


@pytest.mark.parametrize("fn", ["compile_raw", "check_raw"])
def test_native_purpose_must_be_evaluate_or_solve(no_apmonitor, fn):
    m = _m()
    m.Var(1.0)
    with pytest.raises(ValueError, match="purpose must be 'evaluate' or 'solve'"):
        getattr(_native, fn)(gekko_rust.inspect(m), "bogus")


def test_raw_cspline_key_accepts_apmonitor_and_natural(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    for kind in ("apmonitor", "natural"):
        raw = gekko_rust.inspect(m)
        raw["cspline"] = kind
        assert isinstance(_native.compile_raw(raw, "evaluate"), gekko_rust.CompiledModel)


def test_raw_cspline_key_rejects_other_values(no_apmonitor):
    m = _m()
    m.Var(1.0)
    raw = gekko_rust.inspect(m)
    raw["cspline"] = "bogus"
    with pytest.raises(ValueError, match="cspline must be 'apmonitor' or 'natural', got 'bogus'"):
        _native.compile_raw(raw, "evaluate")


def test_raw_option_of_unexpected_type_is_stringified(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    raw = gekko_rust.inspect(m)
    raw["global_options"]["FOO"] = None
    assert isinstance(_native.compile_raw(raw, "evaluate"), gekko_rust.CompiledModel)


def test_symbolic_initial_value_is_rejected_before_solving(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    y = m.Var(0.0)
    y.VALUE = x + 1
    x.VALUE = "0.5*2"
    vs = gekko_rust.inspect(m)["variables"]
    assert isinstance(vs[0]["value"], dict) and "ops" in vs[0]["value"]
    assert isinstance(vs[1]["value"], dict) and "ops" in vs[1]["value"]
    with pytest.raises(gekko_rust.UnsupportedFeatureError, match="symbolic .*initial values"):
        gekko_rust.compile_model(m)


def test_index_list_change_state_is_captured(no_apmonitor):
    m = _m()
    m.time = [0, 1, 2]
    x = m.Var(np.zeros(3))
    m.Equation(x.dt() == -x)
    m.options.IMODE = 4
    x.VALUE.change = False
    x.VALUE[1] = 5.0
    assert gekko_rust.inspect(m)["variables"][0]["change"] == [1]
    assert isinstance(gekko_rust.compile_model(m), gekko_rust.CompiledModel)
    x.VALUE.change = 1
    assert gekko_rust.inspect(m)["variables"][0]["change"] is True


def test_constant_defined_by_an_expression(no_apmonitor):
    m = _m()
    a = m.Const(2)
    b = m.Const(1)
    b.value = a * 2
    x = m.Var(1.0)
    m.Equation(x == b)
    c = gekko_rust.compile_model(m)
    # x - b = 1 - 2*2
    assert c.evaluate_constraints() == pytest.approx([1.0 - 4.0])


def test_compiled_model_introspection(no_apmonitor):
    m = _m()
    x = m.Var(2.0, lb=0, ub=5, integer=True)
    y = m.Var(1.0)
    m.Equation(x**2 + y == 5)
    m.Minimize(y)
    c = gekko_rust.compile_model(m)
    assert c.variable_bounds == [(0.0, 5.0), (-math.inf, math.inf)]
    assert c.integer_variables == [0]
    assert c.initial_point == [2.0, 1.0]
    assert isinstance(c.tape_len, int) and c.tape_len > 0
    assert c.constraint_texts() == ["(((int_v1^2.0)+v2)-5.0)"]
    assert repr(c).startswith(
        "<gekko_rust.CompiledModel: 2 variables, 0 parameters, 1 constraints, 1 objective terms, tape "
    )


def test_compiled_shooting_getter(no_apmonitor):
    def compiled(imode):
        m, _ = _decay_model(imode, np.linspace(0, 1, 4))
        return _native.compile_raw(gekko_rust.inspect(m), "solve")

    assert compiled(7).shooting == "single shooting, Radau IIA"
    assert compiled(4).shooting is None


def test_native_solve_argument_checks(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    c = gekko_rust.compile_model(m)
    with pytest.raises(ValueError, match="expected 1 variables and 0 parameters, got 2 and 0"):
        c.solve(x=[1.0, 2.0])
    with pytest.raises(ValueError, match="expected 1 variables and 0 parameters, got 1 and 1"):
        c.solve(p=[1.0])
    for kw in ({"tol": 0.0}, {"max_time": 0.0}, {"max_time": float("nan")}):
        with pytest.raises(ValueError, match="tol and max_time must be positive"):
            c.solve(**kw)


# ---- model_adapter ----------------------------------------------------------------------------


def test_set_cspline_validates_and_records(no_apmonitor):
    m = _m()
    with pytest.raises(ValueError, match="set_cspline"):
        gekko_rust.set_cspline(m, "clamped")
    gekko_rust.set_cspline(m, "natural")
    assert gekko_rust.inspect(m)["cspline"] == "natural"
    gekko_rust.set_cspline(m, "apmonitor")
    assert "cspline" not in gekko_rust.inspect(m)


def test_untested_gekko_version_is_refused_unless_allowed(no_apmonitor, monkeypatch):
    monkeypatch.setattr(gekko, "__version__", "9.9.9")
    monkeypatch.delenv("GEKKO_RUST_ALLOW_UNTESTED_GEKKO", raising=False)
    with pytest.raises(
        gekko_rust.UnsupportedGekkoVersion, match="audited against GEKKO 1.3.3, but GEKKO 9.9.9"
    ):
        model_adapter.check_gekko_version()
    monkeypatch.setenv("GEKKO_RUST_ALLOW_UNTESTED_GEKKO", "1")
    with pytest.warns(UserWarning, match="Proceeding because"):
        assert model_adapter.check_gekko_version() == "9.9.9"


def test_adapter_number_conversions(no_apmonitor):
    for value, expect in ((True, 1.0), (np.array(2.5), 2.5)):
        m = _m()
        m.Var(value=value)
        assert gekko_rust.inspect(m)["variables"][0]["value"] == expect
    m = _m()
    m.Var(value=[1, "a"])
    with pytest.raises(TypeError, match="expected a number, got str"):
        gekko_rust.inspect(m)


def test_array_valued_constant_is_rejected(no_apmonitor):
    m = _m()
    c = m.Const(2)
    c.value = np.array([1.0, 2.0])
    with pytest.raises(TypeError, match="has an array value"):
        gekko_rust.inspect(m)


def test_adapter_option_conversion(no_apmonitor):
    m = _m()
    f = m.FV(1.0)
    for value, expect in (
        (np.array([1, 2]), [1.0, 2.0]),
        ((1, 2), [1.0, 2.0]),
        ([1, "a"], "[1, 'a']"),
    ):
        f.DMAX = value
        assert gekko_rust.inspect(m)["parameters"][0]["options"]["DMAX"] == expect
    f.DMAX = None
    f.FSTATUS = object()
    assert gekko_rust.inspect(m)["parameters"][0]["options"]["FSTATUS"].startswith("<object object")


def test_array_bounds_are_captured_as_nan(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    x.LOWER = [1, 2]
    x.UPPER = np.array([3, 4])
    e = gekko_rust.inspect(m)["variables"][0]
    assert math.isnan(e["lower"]) and math.isnan(e["upper"])
    # Rejected before solving, never a NaN bound that every comparison ignores.
    with pytest.raises(gekko_rust.UnsupportedFeatureError, match="LOWER must be a number") as ei:
        gekko_rust.compile_model(m)
    features = {d["feature"] for d in ei.value.diagnostics}
    assert features == {"entity.bound_not_scalar"} and len(ei.value.diagnostics) == 2


def test_solver_options_dict_is_flattened(no_apmonitor):
    m = _m()
    m.Var(1.0)
    m.solver_options = {"max_iter": 10}
    assert gekko_rust.inspect(m)["solver_options"] == ["max_iter 10"]


def test_object_files_ignores_paths_outside_the_model_folder(no_apmonitor, tmp_path):
    m = _m()
    x = m.Var(1.0)
    y = m.Var()
    m.pwl(x, y, [0, 1, 2], [0, 1, 4])
    assert "pwl1.txt" in gekko_rust.inspect(m)["object_files"]  # positive control
    (tmp_path / "secret.txt").write_text("x")
    m._extra_files = [
        "../secret.txt",
        str(tmp_path / "secret.txt"),
        "",
        ".",
        "..",
        "sub/y.txt",
        "missing.txt",
    ]
    assert gekko_rust.inspect(m)["object_files"] == {}


def test_object_data_files_over_the_limit_are_refused(no_apmonitor, monkeypatch):
    m = _m()
    x = m.Var(1.0)
    y = m.Var()
    m.pwl(x, y, [0, 1, 2], [0, 1, 4])
    monkeypatch.setattr(model_adapter, "OBJECT_FILES_MAX_BYTES", 4)
    with pytest.raises(ValueError, match="object data files exceed 4 bytes"):
        gekko_rust.inspect(m)


# ---- option values read by Rust and by solve.py -----------------------------------------------


def _fv_min(status=1, **opt):
    m = _m()
    f = m.FV(1.0, lb=0, ub=5)
    f.STATUS = status
    m.Minimize((f - 3) ** 2)
    for k, v in opt.items():
        setattr(m.options, k, v)
    gekko_rust.solve(m, disp=False)
    return f.value[0]


def test_bool_option_values_read_numerically(no_apmonitor):
    assert _fv_min() == pytest.approx(3.0, abs=1e-6)
    assert _fv_min(COLDSTART=True) == 1.0  # Bool arm: True == 1; COLDSTART >= 1 fixes STATUS-1 FVs
    assert _fv_min(status=True) == pytest.approx(3.0, abs=1e-6)


def test_text_entity_option_is_rejected_before_solving(no_apmonitor):
    # Was read as "not set": STATUS = "on" silently left the FV fixed.
    with pytest.raises(gekko_rust.ModelError, match="option STATUS must be a number") as ei:
        _fv_min(status="on")
    assert ei.value.diagnostics[0]["entity"] == "parameter p1"


@pytest.mark.parametrize("opt", ["COLDSTART", "SENSITIVITY", "IMODE", "NODES"])
def test_text_global_option_is_rejected_before_solving(no_apmonitor, opt):
    # Was read as "not set" and replaced by the default (IMODE = "6" solved as IMODE 3), or, for
    # COLDSTART, failed with a TypeError after a successful solve.
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    setattr(m.options, opt, "yes")
    with pytest.raises(gekko_rust.ModelError, match='must be a number, got "yes"') as ei:
        gekko_rust.solve(m, disp=False)
    assert ei.value.diagnostics[0]["entity"] == f"m.options.{opt}"
    assert x.value == 1.0  # nothing was solved or written back


def test_python_int_beyond_i64_option_is_read_as_a_float(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    m.options.MAX_TIME = 10**30
    assert gekko_rust.inspect(m)["global_options"]["MAX_TIME"] == 10**30
    gekko_rust.solve(m, disp=False)
    assert m.options.APPSTATUS == 1 and x.value[0] == pytest.approx(2.0, abs=1e-6)


def test_array_valued_entity_option_reaches_rust(no_apmonitor):
    m = _m()
    m.time = np.linspace(0, 1, 4)
    x = m.Var(1.0)
    f = m.FV(1.0, lb=0, ub=3)
    f.DMAX = [1.0, 2.0]
    f.STATUS = 1
    m.Equation(x.dt() == -f * x)
    m.options.IMODE = 4
    assert gekko_rust.inspect(m)["parameters"][0]["options"]["DMAX"] == [1.0, 2.0]
    gekko_rust.solve(m, disp=False)
    assert m.options.APPSTATUS == 1


@pytest.mark.parametrize(
    "opt, val, msg",
    [
        ("RTOL", "abc", "m.options.RTOL must be a number"),
        ("RTOL", 0, "RTOL and OTOL must be positive"),
        ("OTOL", -1e-3, "RTOL and OTOL must be positive"),
        ("RTOL", float("nan"), "RTOL and OTOL must be positive"),
        ("MAX_ITER", 2.5, "MAX_ITER must be a non-negative integer"),
        ("MAX_ITER", -1, "MAX_ITER must be a non-negative integer"),
        ("MAX_TIME", 0, "MAX_TIME must be positive"),
        ("MAX_TIME", float("nan"), "MAX_TIME must be positive"),
    ],
)
def test_invalid_numeric_options_are_model_errors(no_apmonitor, opt, val, msg):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    setattr(m.options, opt, val)
    with pytest.raises(gekko_rust.ModelError, match=msg):
        gekko_rust.solver_options(m)


def test_none_options_take_their_defaults(no_apmonitor):
    m = _m()
    m.options.RTOL = None
    m.options.MAX_TIME = None
    assert gekko_rust.solver_options(m) == {"tol": 1e-6, "max_iter": 250, "max_time": 1e20}


# ---- solve(): repr, solver_extension, status names --------------------------------------------


def test_result_repr(no_apmonitor):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    gekko_rust.solve(m, disp=False)
    assert repr(m._rust_result).startswith("RustSolveResult(status='converged', objective=")


def test_solver_extension_entry_point_is_routed(no_apmonitor, ext):
    m = _m()
    x = m.Var(1.0)
    m.Equation(x**2 == 4)
    with pytest.raises(ValueError, match="Solver extension requires a string"):
        m.solver_extension(disp=False)  # not RUST: GEKKO's original runs (and refuses)
    m.options.SOLVER_EXTENSION = "RUST"
    assert m.solver_extension(disp=False) is None
    assert m.options.APPSTATUS == 1 and x.value[0] == pytest.approx(2.0, abs=1e-6)


@pytest.mark.parametrize(
    "kind, status",
    [
        ("max_time", "time_limit"),
        ("unbounded", "diverged"),
        ("dense_limit", "linear_solver_failed"),
    ],
)
def test_solver_statuses_are_named(no_apmonitor, kind, status):
    m = _m()
    ls = "auto"
    if kind == "max_time":
        _hs071(m)
        m.options.MAX_TIME = 1e-9
    elif kind == "unbounded":
        x = m.Var(1.0)
        m.Minimize(-x)
    else:
        xs = [m.Var(1.0) for _ in range(1100)]
        for i in range(1099):
            m.Equation(xs[i + 1] == xs[i] + 1)
        ls = "dense"
    r = gekko_rust.solve(m, disp=False, debug=0, linear_solver=ls)
    assert r.status == status and not r.success and m.options.APPSTATUS == 0
    if status == "linear_solver_failed":
        assert "dense limit 2000" in r.message


def test_elastic_product_inequality_can_fail_complementarity(no_apmonitor, ext):
    m = _m()
    m.time = np.linspace(0, 1, 3)
    x = m.Var(1.0)
    y = m.Var(1.0)
    u = m.MV(0.0, lb=-1, ub=1)
    u.STATUS = 1
    m.Equation(x == 1)
    m.Equation(y == 1)
    m.Equation(x * y <= 0)  # infeasible: x*y = 1
    m.Minimize(u**2)
    m.options.IMODE = 6
    m.options.SOLVER_EXTENSION = "RUST"
    r = gekko_rust.solve(m, disp=False, debug=0)
    assert r.status == "complementarity_failed" and not r.success
    assert "a complementarity condition is not met" in r.message
    assert m.options.APPSTATUS == 0


# ---- IMODE 4 / 7 / 8 / 9 behaviour ------------------------------------------------------------


def test_coldstart_line_in_the_log(no_apmonitor, ext, capsys):
    m, _ = _decay_model(4, np.linspace(0, 2, 6))
    m.options.COLDSTART = 2
    m.solve(disp=True)
    assert (
        "COLDSTART=2: sequential start over 5 interval(s), all converged" in capsys.readouterr().out
    )

    m = _m()
    m.time = np.linspace(0, 2, 21)
    x = m.Var(1.0)
    m.Equation(x.dt() == x**2)  # blows up at t = 1
    m.options.IMODE = 4
    m.options.COLDSTART = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=True, debug=0)
    assert "COLDSTART=2: sequential start over 5 interval(s), stopped at interval 6" in (
        capsys.readouterr().out
    )


def test_imode4_failed_retry_keeps_the_first_report(no_apmonitor, ext):
    m = _m()
    m.time = np.linspace(0, 2, 21)
    x = m.Var(1.0)
    m.Equation(x.dt() == x**2)
    m.options.IMODE = 4
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(
        gekko_rust.SolveError, match=r"after one retry from the sequential start \(A-31\)"
    ):
        m.solve(disp=False)
    r = m._rust_result
    assert r.retry["first_status"] == "locally_infeasible"
    assert tuple(r.retry["sequential"]) == (5, 6)
    assert r.retry["sequential_status"] != "converged" and not r.success
    assert (m.options.APPSTATUS, m.options.SOLVESTATUS) == (0, 0)


def test_log_prints_transcription_notes(no_apmonitor, ext, capsys):
    m = _m()
    m.time = np.linspace(0, 2, 5)
    x = m.Var(0.0)
    u = m.MV(0.0, lb=-1, ub=1)
    u.STATUS = 1
    m.Equation(x.dt() == u)
    f = m.FV(0.2, lb=-5, ub=5)
    f.STATUS = 1
    m.Connection(f, f, pos1=1, pos2="end")
    m.Minimize((x - f) ** 2 + 0.01 * u**2 + (f - 0.7) ** 2)
    m.options.IMODE = 6
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=True)
    out = capsys.readouterr().out
    assert " Note: connection" in out and "the tie is always met" in out


@pytest.mark.parametrize(
    "imode, text",
    [(7, "IMODE 7: integrated by single shooting"), (9, "IMODE 9: solved by multiple shooting")],
)
def test_shooting_modes_print_their_integrator(no_apmonitor, ext, capsys, imode, text):
    m = _m()
    m.time = T5
    x = m.Var(1.0)
    if imode == 9:
        u = m.MV(0.0, lb=-1, ub=1)
        u.STATUS = 1
        m.Equation(x.dt() == -x + u)
        m.Minimize((x - 0.5) ** 2)
    else:
        m.Equation(x.dt() == -x)
    m.options.IMODE = imode
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=True)
    assert text in capsys.readouterr().out


def test_imode8_prints_its_integrator(no_apmonitor, ext, capsys):
    m = _m()
    m.time = T5
    x = m.Var(1.0, lb=-2, ub=2)
    m.Equation(x.dt() == -x)
    m.Minimize((x - 0.5) ** 2)
    m.options.IMODE = 8
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=True)
    assert "IMODE 8: solved by" in capsys.readouterr().out


def test_imode7_data_pin_is_not_a_boundary_value_problem(no_apmonitor, ext):
    m, x = _decay_model(7)
    m.fix_initial(x, 0.7)
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert np.allclose(x.value, 0.7 * np.exp(-T5), atol=1e-6)
    assert m._rust_result.integrator["newton_iterations"] == 0  # no BVP Newton


@pytest.mark.parametrize("kind", ["param", "fv"])
def test_imode7_boundary_value_problem_with_an_input(no_apmonitor, ext, kind):
    m = _m()
    m.time = T5
    x = m.Var(1.0)
    u = m.Param([1.0] * 5) if kind == "param" else m.FV(1.0)
    m.Equation(x.dt() == -u * x)  # u = 1: x(t) = x0 exp(-t)
    m.free_initial(x)
    m.fix(x, pos=2, val=0.25)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert x.value[2] == pytest.approx(0.25, abs=1e-8)
    # x(1) = 0.25 -> x(t) = 0.25 exp(1 - t); default Radau tolerance
    assert np.allclose(x.value, 0.25 * np.exp(1.0 - T5), atol=1e-4)
    assert m._rust_result.integrator["newton_iterations"] >= 1


def test_imode7_blow_up_is_an_integration_failure(no_apmonitor, ext):
    m = _m()
    m.time = [0, 0.5, 1.0, 1.5, 2.0]
    x = m.Var(1.0)
    m.Equation(x.dt() == x**2)  # x = 1/(1-t) blows up at t = 1
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.SolveError, match="integration_failed"):
        m.solve(disp=False)
    r = m._rust_result
    assert r.status == "integration_failed" and not r.success
    assert "integration failed at t = 0.99" in r.message
    assert (m.options.APPSTATUS, m.options.SOLVESTATUS) == (0, 0)


def test_imode7_failed_integration_reports_nan_constraints(no_apmonitor, ext):
    m = _m()
    m.time = [0, 0.5, 1.0, 1.5, 2.0]
    x = m.Var(0.0)
    m.Equation(x.dt() == m.log(x))  # log(0) is a domain error at the start
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.SolveError, match="no consistent initial values"):
        m.solve(disp=False)
    assert m._rust_result.constraints and all(math.isnan(c) for c in m._rust_result.constraints)


def _imode7_with_inequality(rate, ineq):
    m = _m()
    m.time = [0, 0.5, 1.0, 1.5, 2.0]
    x = m.Var(1.0)
    m.Equation(x.dt() == rate(x))
    m.Equation(ineq(x))
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    return m


def test_imode7_inequality_is_checked_not_imposed(no_apmonitor, ext):
    m = _imode7_with_inequality(lambda x: -x, lambda x: x >= 0.01)  # satisfied
    m.solve(disp=False)
    assert m._rust_result.status == "converged"

    m = _imode7_with_inequality(lambda x: -x, lambda x: x >= 0.5)  # exp(-1) = 0.37 < 0.5
    with pytest.raises(gekko_rust.SolveError, match="bound_violated"):
        m.solve(disp=False)
    assert "equation 2 does not hold at t = 1" in m._rust_result.message

    m = _imode7_with_inequality(lambda x: 1 + 0 * x, lambda x: x <= 2)  # x = 1 + t > 2 for t > 1
    with pytest.raises(gekko_rust.SolveError, match="bound_violated"):
        m.solve(disp=False)
    assert "bounds [-inf, 0]" in m._rust_result.message


def test_imode7_integer_fv_is_an_input_not_a_checked_variable(no_apmonitor, ext):
    m = _m()
    m.time = [0, 0.5, 1.0, 1.5, 2.0]
    x = m.Var(1.0)
    p = m.FV(2.0, integer=True)
    m.Equation(x.dt() == -p * x)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m._rust_result.status == "converged" and m.options.APPSTATUS == 1
    assert x.value[-1] == pytest.approx(math.exp(-4), rel=1e-3)  # exp(-p t), p = 2, t = 2


# ---- integer log lines ------------------------------------------------------------------------


def test_branch_and_bound_log_lines(no_apmonitor, ext, capsys):
    m = _m()
    k = m.Var(0, lb=0, ub=5, integer=True)
    m.Minimize((k - 1.7) ** 2)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=True)
    out = capsys.readouterr().out
    assert "Integer variables: 1, branch and bound finished after" in out
    assert "incumbent 0.09" in out  # (2 - 1.7)^2


def test_unresolved_nodes_are_reported(no_apmonitor, ext, capsys):
    m = _m()
    x = [m.Var(v, lb=1, ub=5, integer=(i == 0)) for i, v in enumerate((1, 5, 5, 1))]
    m.Equation(x[0] * x[1] * x[2] * x[3] >= 25)
    m.Equation(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 == 40)
    m.Minimize(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    m.options.MAX_ITER = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=True, debug=0)
    assert m._rust_result.minlp["unresolved"] == 1
    assert m._rust_result.status == "max_iterations"
    assert "node(s) unresolved: the search is not exhaustive" in capsys.readouterr().out


# ---- regressions for defects found by the coverage pass ---------------------------------------


def test_sensitivity_with_a_cv_in_imode1(no_apmonitor):
    # IMODE 1: a CV is a plain variable (A-45). The sensitivity model must not add the IMODE 3
    # set-point slacks, which the solved model does not have (was: RuntimeError "no solved value").
    m = _m()
    p = m.FV(2.0)
    x = m.Var(1.0)
    c = m.CV(0.5)
    c.STATUS = 1
    m.Equation(x == 3)
    m.Equation(c == x * p)
    m.Minimize(c)
    m.options.IMODE = 1
    m.options.SENSITIVITY = 1
    gekko_rust.solve(m, disp=False)
    assert m.options.APPSTATUS == 1 and c.value[0] == pytest.approx(6.0, abs=1e-8)
    import os

    def read(name):
        with open(os.path.join(m.path, name)) as f:
            return f.read()

    # x = 3 does not depend on p; c = x p gives dc/dp = x = 3, and the objective is c.
    assert read("apm_sens_fv.txt") == "               2               1     3.0000E+00\n"
    assert float(read("sensitivity.txt")) == pytest.approx(3.0, abs=1e-10)


def test_imode7_objective_that_cannot_be_evaluated_is_nan(no_apmonitor, ext):
    # The objective is only reported in IMODE 7; log(x - 5) with x(t) = exp(-t) has no value.
    # It must be NaN, never a made-up 0 (was 0.0).
    m, x = _decay_model(7)
    m.Obj(m.log(x - 5))
    with pytest.warns(RuntimeWarning, match="log of non-positive"):
        m.solve(disp=False)
    assert m._rust_result.status == "converged"
    assert math.isnan(m._rust_result.objective)
