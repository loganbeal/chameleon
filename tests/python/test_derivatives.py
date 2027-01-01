"""Automatic-differentiation API (gradient, Jacobian, JVP/VJP, Hessian, HVP) of CompiledModel."""

import pytest
from chameleon import GEKKO
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from chameleon import DomainEvaluationError, compile_model


def close(a, b, tol):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def test_acceptance_derivatives(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=2.0)
    y = m.Var(value=3.0)
    m.Equation(x**2 + y == 7)
    m.Minimize((x - 3) ** 2 + (y - 2) ** 2)
    c = compile_model(m)
    pt = [2.0, 3.0]
    assert c.jacobian_structure() == ([0, 0], [0, 1])
    assert c.jacobian_nnz == 2
    jv = c.evaluate_jacobian(x=pt)
    assert jv == pytest.approx([4.0, 1.0], abs=1e-12)
    g = c.evaluate_gradient(x=pt)
    assert g == pytest.approx([2 * (2 - 3), 2 * (3 - 2)], abs=1e-12)
    rows, cols = c.hessian_structure()
    assert c.hessian_nnz == len(rows) == len(cols)
    assert all(cc <= r for r, cc in zip(rows, cols))
    lam = 0.7
    vals = c.evaluate_hessian([lam], x=pt)
    h = dict(zip(zip(rows, cols), vals))
    assert set(h) == {(0, 0), (1, 1)}
    assert h[(0, 0)] == pytest.approx(2 * (1 + lam), abs=1e-12)
    assert h[(1, 1)] == pytest.approx(2.0, abs=1e-12)
    assert c.hessian_colors >= 1
    # defaults: multipliers zero, obj_factor 1
    h0 = dict(zip(zip(rows, cols), c.evaluate_hessian(x=pt)))
    assert h0[(0, 0)] == pytest.approx(2.0, abs=1e-12)
    assert c.hvp([1.0, 0.0], [lam], x=pt) == pytest.approx([2 * (1 + lam), 0.0], abs=1e-12)
    assert c.jvp([1.0, 1.0], x=pt) == pytest.approx([5.0], abs=1e-12)
    assert c.vjp([2.0], x=pt) == pytest.approx([8.0, 2.0], abs=1e-12)
    isolated_solve.assert_clean(m)


def test_domain_error_in_jacobian(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0)
    m.Equation(m.sqrt(x) == 0)
    c = compile_model(m)
    with pytest.raises(DomainEvaluationError) as ei:
        c.evaluate_jacobian(x=[0.0])
    assert ei.value.diagnostics[0]["entity"] == "equation 1"
    isolated_solve.assert_clean(m)


def test_abs_derivative_at_zero_is_zero(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=0.0)
    m.Equation(m.abs(x) == 1)
    c = compile_model(m)
    assert c.evaluate_jacobian(x=[0.0]) == [0.0]
    assert c.evaluate_jacobian(x=[-2.0]) == [-1.0]
    isolated_solve.assert_clean(m)


def test_dimension_errors(isolated_solve):
    m = GEKKO(remote=False)
    x = m.Var(value=1.0)
    y = m.Var(value=1.0)
    m.Equation(x + y == 1)
    c = compile_model(m)
    # same exception type the existing evaluate_* methods raise for wrong lengths
    with pytest.raises(ValueError):
        c.evaluate_constraints(x=[1.0])
    with pytest.raises(ValueError):
        c.jvp([1.0])
    with pytest.raises(ValueError):
        c.vjp([1.0, 2.0])
    with pytest.raises(ValueError):
        c.evaluate_hessian([1.0, 2.0])
    with pytest.raises(ValueError):
        c.hvp([1.0, 2.0, 3.0])
    isolated_solve.assert_clean(m)


def test_sparsity_structure(isolated_solve):
    m = GEKKO(remote=False)
    xs = [m.Var(value=0.5) for _ in range(4)]
    p = m.Param(value=2.0)
    m.Equation(xs[0] * xs[1] == 0)
    m.Equation(xs[3] + p == 0)
    m.Equation(m.exp(xs[2]) == 0)
    c = compile_model(m)
    rows, cols = c.jacobian_structure()
    assert len(rows) == len(set(zip(rows, cols))) == 4
    assert set(zip(rows, cols)) == {(0, 0), (0, 1), (1, 3), (2, 2)}
    hr, hc = c.hessian_structure()
    assert len(hr) == len(set(zip(hr, hc))) == 2
    assert set(zip(hr, hc)) == {(1, 0), (2, 2)}
    isolated_solve.assert_clean(m)


# ---- property test against finite differences ------------------------------------------------

UNARY = {
    "sin": lambda m, a: m.sin(a),
    "cos": lambda m, a: m.cos(a),
    "exptanh": lambda m, a: m.exp(m.tanh(a)),
    "atan": lambda m, a: m.atan(a),
    "sigmoid": lambda m, a: m.sigmoid(a),
    "sqrt1": lambda m, a: m.sqrt(1 + a**2),
    "log1": lambda m, a: m.log(1 + a**2),
}


def trees(depth):
    leaf = st.tuples(st.just("leaf"), st.integers(0, 3))
    if depth == 0:
        return leaf
    sub = st.deferred(lambda: trees(depth - 1))
    return st.one_of(
        leaf,
        st.tuples(st.just("un"), st.sampled_from(sorted(UNARY)), sub),
        st.tuples(st.sampled_from(["+", "-", "*", "/"]), sub, sub),
        st.tuples(st.just("pow"), sub, st.sampled_from([2, 3])),
    )


def build(t, m, leaves):
    k = t[0]
    if k == "leaf":
        return leaves[t[1]]
    if k == "un":
        return UNARY[t[1]](m, build(t[2], m, leaves))
    if k == "pow":
        return build(t[1], m, leaves) ** t[2]
    a, b = build(t[1], m, leaves), build(t[2], m, leaves)
    if k == "+":
        return a + b
    if k == "-":
        return a - b
    if k == "*":
        return a * b
    return a / (1 + b**2)


def fd4(f, x, i, h):
    def at(s):
        z = list(x)
        z[i] += s
        return f(z)

    return (-at(2 * h) + 8 * at(h) - 8 * at(-h) + at(-2 * h)) / (12 * h)


stats = {"run": 0, "invalid": 0}  # informational counters


@settings(
    max_examples=150,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    tree=trees(3),
    pt=st.lists(st.floats(-1, 1), min_size=3, max_size=3),
    lam=st.floats(-2, 2),
    sigma=st.floats(-2, 2),
    d=st.lists(st.floats(-1, 1), min_size=3, max_size=3),
    w=st.floats(-2, 2),
)
def test_derivatives_match_finite_differences(isolated_solve, tree, pt, lam, sigma, d, w):
    stats["run"] += 1
    m = GEKKO(remote=False)
    vs = [m.Var(value=0.3) for _ in range(3)]
    par = m.Param(value=0.5)
    expr = build(tree, m, vs + [par])
    m.Equation(expr == 0)
    m.Minimize(build(tree, m, vs + [par]))
    c = compile_model(m)
    isolated_solve.assert_clean(m)
    p = c.parameter_values
    try:
        c.evaluate_constraints(x=pt, p=p)
        c.evaluate_jacobian(x=pt, p=p)
        c.evaluate_hessian([lam], sigma, x=pt, p=p)
    except DomainEvaluationError:
        stats["invalid"] += 1
        assume(False)
    n = 3
    hs = [1e-3 * max(1.0, abs(v)) for v in pt]

    # gradient
    g = c.evaluate_gradient(x=pt, p=p)
    for i in range(n):
        fd = fd4(lambda z: c.evaluate_objective(x=z, p=p), pt, i, hs[i])
        assert abs(g[i] - fd) <= 1e-6 * max(1.0, abs(g[i])), (i, g[i], fd)

    # dense Jacobian (1 x 3)
    rows, cols = c.jacobian_structure()
    jv = c.evaluate_jacobian(x=pt, p=p)
    jac = [0.0] * n
    for r, cc, v in zip(rows, cols, jv):
        assert r == 0
        jac[cc] = v
    for i in range(n):
        fd = fd4(lambda z: c.evaluate_constraints(x=z, p=p)[0], pt, i, hs[i])
        assert abs(jac[i] - fd) <= 1e-6 * max(1.0, abs(jac[i])), (i, jac[i], fd)

    # jvp / vjp against the dense Jacobian
    jd = c.jvp(d, x=pt, p=p)
    close(jd[0], sum(j * di for j, di in zip(jac, d)), 1e-10)
    vj = c.vjp([w], x=pt, p=p)
    for i in range(n):
        close(vj[i], w * jac[i], 1e-10)

    # Hessian vs hvp columns
    hr, hc = c.hessian_structure()
    hv = c.evaluate_hessian([lam], sigma, x=pt, p=p)
    cols_h = []
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        cols_h.append(c.hvp(e, [lam], sigma, x=pt, p=p))
    for i in range(n):
        for j in range(n):
            close(cols_h[j][i], cols_h[i][j], 1e-10)
    stored = dict(zip(zip(hr, hc), hv))
    for i in range(n):
        for j in range(n):
            if j <= i:
                close(stored.get((i, j), 0.0), cols_h[j][i], 1e-10)
            else:
                assert (i, j) not in stored

    # Hessian vs finite differences of the analytic Lagrangian gradient
    def lag_grad(z):
        gz = c.evaluate_gradient(x=z, p=p)
        vz = c.vjp([lam], x=z, p=p)
        return [sigma * a + b for a, b in zip(gz, vz)]

    for j in range(n):
        for i in range(n):
            fd = fd4(lambda z: lag_grad(z)[i], pt, j, hs[j])
            hij = cols_h[j][i]
            assert abs(hij - fd) <= 1e-5 * max(1.0, abs(hij)), (i, j, hij, fd)
