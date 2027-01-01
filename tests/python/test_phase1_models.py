"""Phase 1 test models (roadmap section 3.1) for chameleon."""

import math

import pytest
from chameleon import GEKKO

from chameleon import (
    DomainEvaluationError,
    ModelError,
    UnsupportedFeatureError,
    check,
    compile_model,
)


def close(actual, expected, tol=1e-12):
    assert abs(actual - expected) <= tol * max(1.0, abs(expected)), (actual, expected)


def features(exc_info):
    return [d["feature"] for d in exc_info.value.diagnostics]


def test_01_acceptance(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=2.0)
    y = m.Var(value=3.0)
    m.Equation(x**2 + y == 7)
    c = compile_model(m)
    close(c.evaluate_constraints()[0], 0.0)
    close(c.evaluate_constraints(x=[1.0, 2.0])[0], 1.0 + 2.0 - 7.0)
    isolated_solve.assert_clean(m)


def test_02_linear_system_with_const(isolated_solve):
    m = GEKKO(remote=False)
    k = m.Const(4.0, name="kk")
    x = m.Var(value=1.0)
    y = m.Var(value=2.0)
    z = m.Var(value=-1.0)
    m.Equation(2 * x + y - z == 3)
    m.Equation(x - k * y + 3 * z == 5)
    m.Equation(x + y + z == k)
    c = compile_model(m)
    r = c.evaluate_constraints()
    xv, yv, zv, kv = 1.0, 2.0, -1.0, 4.0
    exp = [2 * xv + yv - zv - 3, xv - kv * yv + 3 * zv - 5, xv + yv + zv - kv]
    assert len(r) == 3
    for a, e in zip(r, exp):
        close(a, e)
    xv, yv, zv = 0.5, -1.5, 2.5
    r = c.evaluate_constraints(x=[xv, yv, zv])
    exp = [2 * xv + yv - zv - 3, xv - kv * yv + 3 * zv - 5, xv + yv + zv - kv]
    for a, e in zip(r, exp):
        close(a, e)
    isolated_solve.assert_clean(m)


def _sigmoid(v):
    return 1 / (1 + math.exp(-v))


SMOOTH = [
    ("abs", lambda m, x: m.abs(x), abs, -0.7),
    ("exp", lambda m, x: m.exp(x), math.exp, 0.8),
    ("log", lambda m, x: m.log(x), math.log, 1.7),
    ("log10", lambda m, x: m.log10(x), math.log10, 3.3),
    ("sqrt", lambda m, x: m.sqrt(x), math.sqrt, 2.2),
    ("sin", lambda m, x: m.sin(x), math.sin, 0.9),
    ("cos", lambda m, x: m.cos(x), math.cos, 0.9),
    ("tan", lambda m, x: m.tan(x), math.tan, 0.6),
    ("asin", lambda m, x: m.asin(x), math.asin, 0.4),
    ("acos", lambda m, x: m.acos(x), math.acos, 0.4),
    ("atan", lambda m, x: m.atan(x), math.atan, 1.4),
    ("sinh", lambda m, x: m.sinh(x), math.sinh, 0.9),
    ("cosh", lambda m, x: m.cosh(x), math.cosh, 0.9),
    ("tanh", lambda m, x: m.tanh(x), math.tanh, 0.9),
    ("erf", lambda m, x: m.erf(x), math.erf, 0.5),
    ("erfc", lambda m, x: m.erfc(x), math.erfc, 0.5),
    ("sigmoid", lambda m, x: 1 / (1 + m.exp(-x)), _sigmoid, 0.7),
    ("acosh", lambda m, x: m.acosh(x), math.acosh, 2.5),
    ("asinh", lambda m, x: m.asinh(x), math.asinh, 1.5),
    ("atanh", lambda m, x: m.atanh(x), math.atanh, 0.3),
]


@pytest.mark.parametrize("name,build,ref,val", SMOOTH, ids=[s[0] for s in SMOOTH])
def test_03_smooth_function(isolated_solve, name, build, ref, val):
    m = GEKKO(remote=False)
    x = m.Var(value=val)
    m.Equation(build(m, x) == 0.25)
    c = compile_model(m)
    # transcendental functions: allow a few ulps via 1e-12 relative tolerance
    close(c.evaluate_constraints()[0], ref(val) - 0.25)
    val2 = val * 0.8
    close(c.evaluate_constraints(x=[val2])[0], ref(val2) - 0.25)
    isolated_solve.assert_clean(m)


def test_04_unary_sign_torture(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.5)
    m.Equation(x - -2 == 0)
    m.Equation(-(-x) == 0)
    m.Equation(2 - -x == 0)
    m.Equation(-(x**2) == 0)
    m.Equation((-x) ** 2 == 0)
    c = compile_model(m)
    for xv in (1.5, -0.5, 2.0):
        r = c.evaluate_constraints(x=[xv])
        exp = [xv - -2, -(-xv), 2 - -xv, -(xv**2), (-xv) ** 2]
        for a, e in zip(r, exp):
            close(a, e)
    # -x**2 and (-x)**2 differ in sign: confirms precedence is right
    r = c.evaluate_constraints(x=[3.0])
    close(r[3], -9.0)
    close(r[4], 9.0)
    isolated_solve.assert_clean(m)


def test_05_reflected_operators(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.5)
    m.Equation(2 / x == 0)
    m.Equation(2**x == 0)
    m.Equation(3 - x == 0)
    m.Equation(3 * x == 0)
    c = compile_model(m)
    for xv in (1.5, 0.4, -2.0):
        r = c.evaluate_constraints(x=[xv])
        exp = [2 / xv, 2**xv, 3 - xv, 3 * xv]
        for a, e in zip(r, exp):
            close(a, e)
    isolated_solve.assert_clean(m)


def test_06_intermediates_chained(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.2)
    y = m.Var(value=0.8)
    i1 = m.Intermediate(x * y + 1)
    i2 = m.Intermediate(i1**2 - x)
    i3 = m.Intermediate(m.sin(i2) + i1)
    m.Equation(i3 + y == 2)
    m.Equation(i1 * i3 - x == 0)
    c = compile_model(m)

    def ref(xv, yv):
        a = xv * yv + 1
        b = a**2 - xv
        d = math.sin(b) + a
        return a, b, d, [d + yv - 2, a * d - xv]

    for xv, yv in ((1.2, 0.8), (0.3, -0.9)):
        a, b, d, res = ref(xv, yv)
        r = c.evaluate_constraints(x=[xv, yv])
        for u, e in zip(r, res):
            close(u, e)
    a, b, d, _ = ref(1.2, 0.8)
    ints = c.evaluate_intermediates()
    assert len(ints) == 3 == len(c.intermediate_names)
    for u, e in zip(ints, (a, b, d)):
        close(u, e)
    isolated_solve.assert_clean(m)


def test_07_inequalities(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0, lb=-2.0, ub=5.0)
    y = m.Var(value=2.0, lb=0.0)
    m.Equation(x + y < 4)
    m.Equation(x - y <= 1)
    m.Equation(x * y > 0.5)
    m.Equation(x + 2 * y >= 1)
    m.Equation(x - y == 0)
    c = compile_model(m)
    b = c.constraint_bounds
    inf = math.inf
    assert b[0] == (-inf, 0.0)
    assert b[1] == (-inf, 0.0)
    assert b[2] == (0.0, inf)
    assert b[3] == (0.0, inf)
    assert b[4] == (0.0, 0.0)
    r = c.evaluate_constraints()
    exp = [1 + 2 - 4, 1 - 2 - 1, 1 * 2 - 0.5, 1 + 4 - 1, 1 - 2]
    for a, e in zip(r, exp):
        close(a, e)
    isolated_solve.assert_clean(m)


def test_08_objectives(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.5)
    y = m.Var(value=-0.5)
    m.Minimize(x**2)
    m.Maximize(3 * y)
    m.Obj(x * y + 1)
    c = compile_model(m)
    for xv, yv in ((1.5, -0.5), (2.0, 0.7)):
        exp = xv**2 - 3 * yv + (xv * yv + 1)
        close(c.evaluate_objective(x=[xv, yv]), exp)
    close(c.evaluate_objective(), 1.5**2 - 3 * -0.5 + (1.5 * -0.5 + 1))
    isolated_solve.assert_clean(m)


def test_09_param_and_fv(isolated_solve):
    m = GEKKO(remote=False)
    p = m.Param(value=2.5)
    f = m.FV(value=4.0)
    x = m.Var(value=1.0)
    m.Equation(x * p + f == 0)
    m.Equation(x + f - p == 0)
    c = compile_model(m)
    assert len(c.parameter_names) == 2
    r = c.evaluate_constraints()
    close(r[0], 1.0 * 2.5 + 4.0)
    close(r[1], 1.0 + 4.0 - 2.5)
    # explicit p overrides model values; order follows parameter_names
    pv = [7.0, -3.0]
    r = c.evaluate_constraints(p=pv)
    vals = dict(zip(c.parameter_names, pv))
    assert len(vals) == 2
    # identify which name is which by probing: Param created first
    pp, ff = pv[0], pv[1]
    exp = [1.0 * pp + ff, 1.0 + ff - pp]
    for a, e in zip(r, exp):
        close(a, e)
    assert abs(r[0] - 6.5) > 1e-6  # differs from default
    isolated_solve.assert_clean(m)


def test_10_large_flat_sum(isolated_solve):
    n = 2000
    m = GEKKO(remote=False)
    xs = [m.Var(value=0.5) for _ in range(n)]
    total = sum(xs)  # string-concatenated (deep nesting)
    m.Equation(total == 1)
    c = compile_model(m)
    close(c.evaluate_constraints()[0], 0.5 * n - 1, 1e-10)
    vals = [0.001 * (i % 7) for i in range(n)]
    exp = math.fsum(vals) - 1
    # naive summation order differs from fsum: looser tolerance justified
    close(c.evaluate_constraints(x=vals)[0], exp, 1e-10)
    isolated_solve.assert_clean(m)


def test_10b_object_sum_compiles(isolated_solve):
    # m.sum on a list builds a sum object: lowered to the row y = x1 + ... + x5 (A-14).
    m = GEKKO(remote=False)
    xs = [m.Var(value=0.5) for _ in range(5)]
    m.Equation(m.sum(xs) == 1)
    c = compile_model(m)
    assert len(c.variable_names) == 6  # five inputs and the sum's output y (value 0)
    res = sorted(abs(r) for r in c.evaluate_constraints())
    assert res == pytest.approx([1.0, 2.5])  # y - 1 and y - Σx at the start
    isolated_solve.assert_clean(m)


def test_11_domain_errors(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=0.0)
    m.Equation(m.log(x) == 0)
    c = compile_model(m)
    with pytest.raises(DomainEvaluationError) as ei:
        c.evaluate_constraints()
    assert ei.value.diagnostics[0]["entity"] == "equation 1"
    isolated_solve.assert_clean(m)

    m = GEKKO(remote=False)
    x = m.Var(value=0.0)
    m.Equation(1 / x == 0)
    c = compile_model(m)
    with pytest.raises(DomainEvaluationError) as ei:
        c.evaluate_constraints()
    assert ei.value.diagnostics[0]["entity"] == "equation 1"
    isolated_solve.assert_clean(m)

    m = GEKKO(remote=False)
    x = m.Var(value=-1.0)
    m.Equation(m.sqrt(x) == 0)
    c = compile_model(m)
    with pytest.raises(DomainEvaluationError) as ei:
        c.evaluate_constraints()
    assert ei.value.diagnostics[0]["entity"] == "equation 1"
    isolated_solve.assert_clean(m)


def _expect_reject(m, feature, exc=(UnsupportedFeatureError, ModelError)):
    with pytest.raises(exc) as ei:
        compile_model(m)
    assert feature in features(ei), ei.value.diagnostics
    assert feature in [d["feature"] for d in check(m)]


def test_12_integer_var_in_a_sequential_mode(isolated_solve):
    # Integer variables are supported in IMODE 1-7 (ADR-0017); IMODE 8/9 are rejected
    # (tests/python/test_integer.py covers the supported modes).
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    x = m.Var(value=1.0, integer=True)
    m.Equation(x == 1)
    m.options.IMODE = 9
    _expect_reject(m, "entity.integer")
    isolated_solve.assert_clean(m)


def test_12_remote_true(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0)
    m.Equation(x == 1)
    m._remote = True
    _expect_reject(m, "model.remote_true")
    isolated_solve.assert_clean(m)


def test_12_derivative_imode3_is_zero(isolated_solve):
    # A-48: time derivatives are zero in IMODE 1-3, so x.dt() == 1 is 0 = 1.
    m = GEKKO(remote=False)
    x = m.Var(value=1.0)
    m.Equation(x.dt() == 1)
    c = compile_model(m)
    close(c.evaluate_constraints()[0], -1.0)
    close(c.evaluate_constraints(x=[5.0])[0], -1.0)
    assert "expr.derivative" not in [d["feature"] for d in check(m)]
    isolated_solve.assert_clean(m)


def test_12_imode7(isolated_solve):
    # IMODE 1 to 9 are supported since Phase 8 (IMODE 7 to 9: tests/python/test_sequential.py);
    # anything else is rejected.
    m = GEKKO(remote=False)
    m.time = [0, 1, 2, 3]
    x = m.Var(value=1.0)
    m.Equation(x.dt() == -x)
    m.options.IMODE = 10
    _expect_reject(m, "imode.10")
    isolated_solve.assert_clean(m)


def test_12_cv_in_steady_state(isolated_solve):
    # In IMODE 1 a CV is a plain variable (A-45); its set-point terms apply in IMODE 3 only.
    m = GEKKO(remote=False)
    m.options.IMODE = 1
    y = m.CV(value=1.0)
    y.STATUS = 1
    x = m.Var(value=1.0)
    m.Equation(x == y)
    c = compile_model(m)
    assert sorted(c.variable_names) == sorted([y.name, x.name])
    isolated_solve.assert_clean(m)


def test_12_connection(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0)
    y = m.Var(value=1.0)
    m.Equation(x + y == 2)
    m.Connection(x, y)
    # y merges into x (A-14): one variable, and the equation becomes x + x = 2.
    c = compile_model(m)
    assert c.variable_names == [x.name]
    assert c.aliases == [(y.name, x.name)]
    assert c.evaluate_constraints([3.0]) == pytest.approx([4.0])
    isolated_solve.assert_clean(m)


def test_check_empty_for_supported(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0)
    m.Equation(x**2 == 1)
    assert check(m) == []
    isolated_solve.assert_clean(m)


def test_check_reports_all_problems(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0)
    y = m.SV(value=1.0)
    y.MEAS = 2.0
    m.Equation(x == y)
    m._remote = True
    d = check(m)
    feats = {e["feature"] for e in d}
    assert len(d) >= 2
    assert {"model.remote_true", "sv.meas"} <= feats
    isolated_solve.assert_clean(m)


def test_compile_does_not_mutate(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0, lb=0, ub=3)
    p = m.Param(value=2.0)
    f = m.FV(value=3.0)
    i = m.Intermediate(x * p)
    m.Equation(x + f + i == 4)
    m.Minimize(x)

    def snap():
        ents = (
            list(m._variables) + list(m._parameters) + list(m._intermediates) + list(m._constants)
        )
        out = []
        for e in ents:
            out.append(repr(e))
            for attr in ("value", "VALUE"):
                if hasattr(e, attr):
                    v = getattr(e, attr)
                    out.append(repr(v))
                    if hasattr(v, "change"):
                        out.append(repr(v.change))
        out.append(repr(m._equations))
        out.append(repr(m._objectives))
        return out

    before = snap()
    assert len(before) > 8
    compile_model(m)
    assert snap() == before
    isolated_solve.assert_clean(m)


def test_duplicate_names(isolated_solve):
    m = GEKKO(remote=False)
    a = m.Var(value=1.0, name="a")
    b = m.Var(value=2.0, name="a")
    m.Equation(a + b == 3)
    with pytest.raises(ModelError) as ei:
        compile_model(m)
    assert any(d["kind"] == "DuplicateName" for d in ei.value.diagnostics)
    isolated_solve.assert_clean(m)


def test_13_sigmoid_equations_array(isolated_solve):
    """m.sigmoid (emits sigmd, assumption A-8), m.Equations and m.Array."""
    m = GEKKO(remote=False)
    a = m.Array(m.Var, 3, value=0.5)
    m.Equations([a[0] + a[1] == 1, a[2] == m.sigmoid(a[0])])
    c = compile_model(m)
    assert c.num_constraints == 2
    x = [0.7, 0.2, 0.1]
    r = c.evaluate_constraints(x=x)
    close(r[0], 0.7 + 0.2 - 1.0)
    # GEKKO may store either side first; compare magnitudes of the residual.
    close(abs(r[1]), abs(0.1 - 1.0 / (1.0 + math.exp(-0.7))))
    isolated_solve.assert_clean(m)
