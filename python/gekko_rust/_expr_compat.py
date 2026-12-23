"""Legacy GEKKO string -> flat AST conversion (ADR-0018).

AST-enabled ``python/gekko`` builds flat operation lists directly and never imports this module.
This module is used only when converting:

* raw string expressions passed by user code (e.g. ``m.Equation("x^2 + y = 7")``);
* models created by unpatched upstream ``gekko==1.3.3`` (where ``GK_Operators`` builds strings);
* frozen legacy ``raw-gekko/0`` JSON fixtures (``tests/corpus/``, ``tests/fixtures/reference/``).

No ``eval`` or dynamic lookup is used; the parser is an iterative shunting-yard matching the
documented GEKKO expression grammar.
"""

from __future__ import annotations

from typing import Any


class LegacyParseError(ValueError):
    """Malformed legacy GEKKO expression string, carrying source and byte span."""

    def __init__(self, message: str, source: str, span: tuple[int, int]):
        super().__init__(message)
        self.message = message
        self.source = source
        self.span = span

    def to_diagnostic(self, entity: str) -> dict:
        text = f"ParseError: {self.message} [{entity}]\n  in: {self.source}"
        return {
            "kind": "ParseError",
            "message": self.message,
            "entity": entity,
            "source": self.source,
            "span": self.span,
            "remediation": None,
            "feature": None,
            "text": text,
        }


def _tokenize(src: str) -> list[tuple[str, Any, tuple[int, int]]]:
    out: list[tuple[str, Any, tuple[int, int]]] = []
    n = len(src)
    i = 0
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c == "(":
            out.append(("lparen", "(", (i, i + 1)))
            i += 1
        elif c == ")":
            out.append(("rparen", ")", (i, i + 1)))
            i += 1
        elif c in "+-*/^":
            out.append(("op", c, (i, i + 1)))
            i += 1
        elif c == "=":
            if i + 1 < n and src[i + 1] == "=":
                raise LegacyParseError(
                    "'==' is not GEKKO syntax (equality is a single '=')", src, (i, i + 2)
                )
            out.append(("rel", "=", (i, i + 1)))
            i += 1
        elif c in "<>":
            if i + 1 < n and src[i + 1] == "=":
                out.append(("rel", c + "=", (i, i + 2)))
                i += 2
            else:
                out.append(("rel", c, (i, i + 1)))
                i += 1
        elif c == "$":
            j = i + 1
            if j >= n or not (src[j] == "_" or src[j].isalpha()):
                raise LegacyParseError("'$' must be followed by a variable name", src, (i, i + 1))
            while j < n and (src[j] == "_" or src[j].isalnum()):
                j += 1
            out.append(("deriv", src[i + 1 : j], (i, j)))
            i = j
        elif c.isdigit() or c == ".":
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."):
                j += 1
            if j < n and src[j] in "eE":
                t = j + 1
                if t < n and src[t] in "+-":
                    t += 1
                if t < n and src[t].isdigit():
                    while t < n and src[t].isdigit():
                        t += 1
                    j = t
            text = src[i:j]
            if j < n and (src[j] == "_" or src[j].isalnum()):
                raise LegacyParseError(f"malformed number '{text}{src[j]}'", src, (i, j + 1))
            try:
                val = float(text)
            except ValueError:
                raise LegacyParseError(f"malformed number '{text}'", src, (i, j)) from None
            out.append(("num", val, (i, j)))
            i = j
        elif c == "_" or c.isalpha():
            j = i
            while j < n and (src[j] == "_" or src[j].isalnum()):
                j += 1
            name = src[i:j]
            if name in ("inf", "Infinity"):
                out.append(("num", float("inf"), (i, j)))
            elif name in ("nan", "NaN"):
                out.append(("num", float("nan"), (i, j)))
            else:
                out.append(("ident", name, (i, j)))
            i = j
        else:
            raise LegacyParseError(f"unexpected character '{c}'", src, (i, i + 1))
    return out


_PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "neg": 3, "pos": 3, "^": 4}


def _parse_expr_tokens(
    src: str, toks: list[tuple[str, Any, tuple[int, int]]], pos: int, ops: list[tuple]
) -> tuple[int, int]:
    out: list[int] = []
    stack: list[tuple[str, Any, int]] = []
    expect_operand = True
    n = len(toks)

    def apply_top(item: tuple[str, Any, int]) -> None:
        kind, val, at = item
        if kind == "pos":
            return
        if kind == "neg":
            if not out:
                raise LegacyParseError("missing operand for '-'", src, (at, at + 1))
            a = out.pop()
            out.append(len(ops))
            ops.append(("neg", a))
        elif kind == "bin":
            if len(out) < 2:
                raise LegacyParseError(f"missing operand for '{val}'", src, (at, at + 1))
            b = out.pop()
            a = out.pop()
            out.append(len(ops))
            ops.append((val, a, b))
        else:
            raise LegacyParseError("unclosed '('", src, (at, at + 1))

    while pos < n:
        kind, val, span = toks[pos]
        if expect_operand:
            if kind == "num":
                out.append(len(ops))
                ops.append(("num", val))
                expect_operand = False
            elif kind == "deriv":
                out.append(len(ops))
                ops.append(("deriv", val))
                expect_operand = False
            elif kind == "ident":
                if pos + 1 < n and toks[pos + 1][0] == "lparen":
                    stack.append(("func", val, span[0]))
                    pos += 1
                else:
                    out.append(len(ops))
                    ops.append(("name", val))
                    expect_operand = False
            elif kind == "lparen":
                stack.append(("paren", None, span[0]))
            elif kind == "op" and val == "-":
                stack.append(("neg", "-", span[0]))
            elif kind == "op" and val == "+":
                stack.append(("pos", "+", span[0]))
            else:
                raise LegacyParseError("expected a number, name, function or '('", src, span)
            pos += 1
        else:
            if kind == "op":
                p_in = _PREC[val]
                right_assoc = val == "^"
                while stack:
                    tk, tv, _ = stack[-1]
                    p_top = _PREC.get(tk if tk in ("neg", "pos") else tv, 0)
                    if p_top == 0:
                        break
                    if p_top > p_in or (p_top == p_in and not right_assoc):
                        apply_top(stack.pop())
                    else:
                        break
                stack.append(("bin", val, span[0]))
                expect_operand = True
                pos += 1
            elif kind == "rparen":
                while True:
                    if not stack:
                        raise LegacyParseError("unmatched ')'", src, span)
                    top = stack.pop()
                    if top[0] == "paren":
                        break
                    if top[0] == "func":
                        if not out:
                            raise LegacyParseError("empty function call", src, span)
                        a = out.pop()
                        out.append(len(ops))
                        ops.append(("call", top[1], a))
                        break
                    apply_top(top)
                pos += 1
            elif kind == "rel":
                break
            else:
                raise LegacyParseError("expected an operator or ')'", src, span)

    if expect_operand:
        span = toks[pos][2] if pos < n else (len(src), len(src))
        raise LegacyParseError("unexpected end of expression", src, span)
    while stack:
        apply_top(stack.pop())
    if len(out) != 1:
        raise LegacyParseError("malformed expression", src, (len(src), len(src)))
    return out[0], pos


def parse_expression(src: str) -> dict:
    """Parse a legacy GEKKO expression string into ``{"ops": [...], "root": int}``."""
    toks = _tokenize(src)
    ops: list[tuple] = []
    root, pos = _parse_expr_tokens(src, toks, 0, ops)
    if pos < len(toks):
        raise LegacyParseError("unexpected relational operator in expression", src, toks[pos][2])
    return {"ops": ops, "root": root}


def parse_equation(src: str) -> dict:
    """Parse a legacy GEKKO equation string into ``{"ops", "lhs", "rel", "rhs"}``."""
    toks = _tokenize(src)
    ops: list[tuple] = []
    lhs, pos = _parse_expr_tokens(src, toks, 0, ops)
    if pos >= len(toks) or toks[pos][0] != "rel":
        raise LegacyParseError(
            "equation has no relational operator (=, <, <=, >, >=)", src, (len(src), len(src))
        )
    rel = toks[pos][1]
    rhs, pos = _parse_expr_tokens(src, toks, pos + 1, ops)
    if pos < len(toks):
        raise LegacyParseError("more than one relational operator in equation", src, toks[pos][2])
    return {"ops": ops, "lhs": lhs, "rel": rel, "rhs": rhs}


def parse_objective(src: str) -> dict:
    """Parse a legacy GEKKO objective string into ``{"sense", "ops", "root"}``."""
    if src.startswith("minimize "):
        sense, rest, off = "minimize", src[9:], 9
    elif src.startswith("maximize "):
        sense, rest, off = "maximize", src[9:], 9
    else:
        raise LegacyParseError(
            "objective must start with 'minimize ' or 'maximize '", src, (0, min(len(src), 8))
        )
    try:
        ast = parse_expression(rest)
    except LegacyParseError as exc:
        raise LegacyParseError(
            exc.message, src, (exc.span[0] + off, exc.span[1] + off)
        ) from None
    return {"sense": sense, "ops": ast["ops"], "root": ast["root"]}


def normalize_raw(raw: dict) -> dict:
    """Return a copy of a ``raw-gekko/0`` dict with any legacy string expressions converted to AST
    operation lists. Models already containing AST dicts pass through unchanged."""
    constants = []
    for c in raw.get("constants", []):
        v = c["value"]
        if isinstance(v, str):
            constants.append({**c, "value": parse_expression(v)})
        else:
            constants.append(c)
    intermediates = []
    for it in raw.get("intermediates", []):
        expr = it["expr"]
        if isinstance(expr, str):
            intermediates.append({**it, "expr": parse_expression(expr)})
        else:
            intermediates.append(it)
    equations = [
        parse_equation(eq) if isinstance(eq, str) else eq for eq in raw.get("equations", [])
    ]
    objectives = [
        parse_objective(obj) if isinstance(obj, str) else obj for obj in raw.get("objectives", [])
    ]
    variables = []
    for v in raw.get("variables", []):
        val = v["value"]
        if isinstance(val, str):
            variables.append({**v, "value": parse_expression(val)})
        else:
            variables.append(v)
    parameters = []
    for p in raw.get("parameters", []):
        val = p["value"]
        if isinstance(val, str):
            parameters.append({**p, "value": parse_expression(val)})
        else:
            parameters.append(p)
    return {
        **raw,
        "constants": constants,
        "parameters": parameters,
        "variables": variables,
        "intermediates": intermediates,
        "equations": equations,
        "objectives": objectives,
    }
