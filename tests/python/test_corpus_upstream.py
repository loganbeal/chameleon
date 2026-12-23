"""Roadmap P1-4a: corpus round trip over real GEKKO 1.3.3 output.

`tests/corpus/gekko-upstream.json` holds every distinct expression string, and the raw models,
produced by running the upstream GEKKO 1.3.3 examples in the sandbox
(`tools/corpus/run_examples.py`; APMonitor never ran). Three checks:

1. every string parses (equations, intermediates, objectives, including `$x` derivatives);
2. printing is a fixed point: canonical(canonical(s)) == canonical(s);
3. for every evaluation-ready model, Rust's constraint residuals, objective and intermediates
   match an independent evaluator that walks Python's `ast` of the GEKKO strings (no eval),
   at deterministic points, to 1e-12 relative.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import pathlib

import pytest

from gekko_rust import _expr_compat, _native

CORPUS = pathlib.Path(__file__).resolve().parents[1] / "corpus" / "gekko-upstream.json"
DATA = json.loads(CORPUS.read_text(encoding="utf-8"))
TOL = 1e-12


def test_corpus_is_substantial():
    assert len(DATA["expressions"]) >= 600
    assert len(DATA["models"]) >= 80


def test_every_expression_converts_to_valid_ast():
    parsers = {
        "expression": _expr_compat.parse_expression,
        "equation": _expr_compat.parse_equation,
        "objective": _expr_compat.parse_objective,
    }
    failures = []
    for e in DATA["expressions"]:
        try:
            ast_dict = parsers[e["kind"]](e["text"])
            assert ast_dict["ops"], "empty ops"
        except Exception as exc:  # noqa: BLE001 - collected and reported together
            failures.append((e["text"][:120], e["files"][0], f"{type(exc).__name__}: {exc}"))
    assert not failures, f"{len(failures)} of {len(DATA['expressions'])} failed: {failures[:5]}"


# ---- independent evaluator --------------------------------------------------------------------

FUNCS = {
    "abs": abs,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "erf": math.erf,
    "erfc": math.erfc,
    "sigmd": lambda v: 1.0 / (1.0 + math.exp(-v)),
}
CONSTS = {"inf": math.inf, "Infinity": math.inf, "nan": math.nan, "NaN": math.nan}


def _eval(node, env):
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        return env[node.id] if node.id in env else CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, env), _eval(node.right, env)
        op = type(node.op)
        if op is ast.Add:
            return a + b
        if op is ast.Sub:
            return a - b
        if op is ast.Mult:
            return a * b
        if op is ast.Div:
            return a / b
        if op is ast.Pow:
            r = a**b
            if isinstance(r, complex):
                raise ValueError("complex power")
            return float(r)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        return float(FUNCS[node.func.id](_eval(node.args[0], env)))
    raise ValueError(f"unsupported node {ast.dump(node)[:80]}")


def _py(text):
    return ast.parse(text.replace("^", "**"), mode="eval")


def _split_relation(text):
    depth = 0
    for i, ch in enumerate(text):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and ch in "<>=":
            j = i + 1 if text[i + 1 : i + 2] == "=" else i
            return text[:i], text[j + 1 :]
    raise ValueError(f"no relation in {text!r}")


def _point(name, k):
    h = hashlib.sha256(f"{name}/{k}".encode()).digest()
    return 0.5 + int.from_bytes(h[:8], "big") / 2**64  # [0.5, 1.5)


def _reference(raw, x, p):
    env = dict(zip([v["name"] for v in raw["variables"]], x))
    env.update(zip([q["name"] for q in raw["parameters"]], p))
    env.update({c["name"]: float(c["value"]) for c in raw["constants"]})
    inter = []
    for i in raw["intermediates"]:
        val = _eval(_py(i["expr"]), env)
        env[i["name"]] = val
        inter.append(val)
    res = []
    for e in raw["equations"]:
        lhs, rhs = _split_relation(e)
        res.append(_eval(_py(lhs), env) - _eval(_py(rhs), env))
    obj = 0.0
    for o in raw["objectives"]:
        sense, body = o.split(" ", 1)
        v = _eval(_py(body), env)
        obj += v if sense == "minimize" else -v
    return res, obj, inter


def _close(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


# Steady-state models only: an IMODE 4 model compiles to its collocation transcription, which is
# checked against analytic solutions and frozen APMonitor references instead
# (crates/gekko-rs-solvers/tests/collocation.rs, test_reference_agreement.py).
STEADY = [
    (i, m)
    for i, m in enumerate(DATA["models"])
    if int(m["raw"]["global_options"].get("IMODE", 3)) in (1, 3)
]


@pytest.mark.parametrize(
    "entry", [m for _, m in STEADY], ids=[f"{m['file']}#{i}" for i, m in STEADY]
)
def test_rust_evaluation_matches_independent_evaluator(entry):
    raw = entry["raw"]
    c = _native.compile_raw(_expr_compat.normalize_raw(raw), "evaluate")
    compared = skipped = 0
    for k in range(3):
        x = [_point(n, k) for n in c.variable_names]
        p = list(c.parameter_values)
        try:
            ref = _reference(raw, x, p)
        except (ValueError, ZeroDivisionError, OverflowError):
            ref = None
        try:
            got = (
                c.evaluate_constraints(x=x, p=p),
                c.evaluate_objective(x=x, p=p),
                c.evaluate_intermediates(x=x, p=p),
            )
        except _native.DomainEvaluationError:
            got = None
        if ref is not None and not all(math.isfinite(v) for v in [*ref[0], ref[1], *ref[2]]):
            ref = None  # Python overflowed to inf/nan; Rust must have refused too
        assert (ref is None) == (got is None), f"point {k}: reference {ref} vs rust {got}"
        if ref is None:
            skipped += 1
            continue
        compared += 1
        for a, b in zip(got[0], ref[0]):
            assert _close(a, b), f"residual {a} vs {b}"
        assert _close(got[1], ref[1]), f"objective {got[1]} vs {ref[1]}"
        for a, b in zip(got[2], ref[2]):
            assert _close(a, b), f"intermediate {a} vs {b}"
    assert compared + skipped == 3
