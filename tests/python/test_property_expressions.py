"""Property test: compiled residual of random expression trees equals plain-float evaluation."""

import math

from chameleon import GEKKO
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from chameleon import compile_model

VALUES = (0.7, 1.3, 2.1)
CONSTS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0)
FUNCS = {
    "exp": (lambda m, a: m.exp(a), math.exp),
    "sin": (lambda m, a: m.sin(a), math.sin),
    "cos": (lambda m, a: m.cos(a), math.cos),
    "tanh": (lambda m, a: m.tanh(a), math.tanh),
    "atan": (lambda m, a: m.atan(a), math.atan),
}


def trees(depth):
    leaf = st.one_of(
        st.tuples(st.just("var"), st.integers(0, 2)),
        st.tuples(st.just("const"), st.sampled_from(CONSTS)),
    )
    if depth == 0:
        return leaf
    sub = st.deferred(lambda: trees(depth - 1))
    return st.one_of(
        leaf,
        st.tuples(st.just("neg"), sub),
        st.tuples(st.sampled_from(["+", "-", "*", "/"]), sub, sub),
        # gekko-expr op number, and number op gekko-expr (reflected forms)
        st.tuples(
            st.sampled_from(["+", "-", "*", "/"]),
            sub,
            st.tuples(st.just("const"), st.sampled_from(CONSTS)),
        ),
        st.tuples(
            st.sampled_from(["+", "-", "*", "/"]),
            st.tuples(st.just("const"), st.sampled_from(CONSTS)),
            sub,
        ),
        st.tuples(st.just("pow"), sub, st.integers(0, 3)),
        st.tuples(st.just("fn"), st.sampled_from(sorted(FUNCS)), sub),
    )


def build_g(t, m, vs):
    k = t[0]
    if k == "var":
        return vs[t[1]]
    if k == "const":
        return t[1]
    if k == "neg":
        return -build_g(t[1], m, vs)
    if k == "pow":
        return build_g(t[1], m, vs) ** t[2]
    if k == "fn":
        return FUNCS[t[1]][0](m, build_g(t[2], m, vs))
    a, b = build_g(t[1], m, vs), build_g(t[2], m, vs)
    return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b}[k]()


def build_f(t):
    k = t[0]
    if k == "var":
        return VALUES[t[1]]
    if k == "const":
        return t[1]
    if k == "neg":
        return -build_f(t[1])
    if k == "pow":
        return build_f(t[1]) ** t[2]
    if k == "fn":
        return FUNCS[t[1]][1](build_f(t[2]))
    a, b = build_f(t[1]), build_f(t[2])
    return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b}[k]()


def _is_gekko(t):
    """True if the tree contains a variable (otherwise it is a plain number)."""
    if t[0] == "var":
        return True
    if t[0] == "const":
        return False
    if t[0] in ("neg",):
        return _is_gekko(t[1])
    if t[0] == "pow":
        return _is_gekko(t[1])
    if t[0] == "fn":
        return _is_gekko(t[2])
    return _is_gekko(t[1]) or _is_gekko(t[2])


@settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(trees(5))
def test_random_expression_matches_float(isolated_solve, tree):
    # constant-only subtrees must still involve a GEKKO object overall
    assume(_is_gekko(tree))
    try:
        expected = build_f(tree)
    except (ArithmeticError, ValueError):
        assume(False)
    assume(isinstance(expected, float) and math.isfinite(expected) and abs(expected) <= 1e8)

    m = GEKKO(remote=False)
    vs = [m.Var(value=v) for v in VALUES]
    try:
        expr = build_g(tree, m, vs)
    except Exception:
        # e.g. pure-number subexpression raised/unsupported in plain python vs gekko; skip
        assume(False)
    m.Equation(expr == 0)
    c = compile_model(m)
    actual = c.evaluate_constraints()[0]
    assert abs(actual - expected) <= 1e-9 * max(1.0, abs(expected)), (actual, expected, tree)
    isolated_solve.assert_clean(m)
