# GEKKO 1.3.3 Expression Grammar (Legacy Reference)

**Status:** Superseded by direct AST interchange ([ADR-0018](../decisions/0018-direct-ast-from-gekko.md));
kept as reference for legacy string compatibility (`python/gekko_rust/_expr_compat.py`) and lazy
`.apm` formatting in `python/gekko/gk_operators.py`. · **ADRs:** 0003 (superseded), 0013 (superseded), 0018
**Evidence:** GEKKO 1.3.3 source (`gk_operators.py`, `gekko.py`) and the probe output in
`docs/compatibility/audit/gekko-1.3.3-probe-output.txt`.

> **Note:** The Rust frontend (`crates/gekko-rs-gekko`) no longer lexes or parses expression
> strings. `python/gekko` builds flat AST operation lists directly (see
> [model-schema.md](model-schema.md) and [ADR-0018](../decisions/0018-direct-ast-from-gekko.md)).
> The grammar below documents the legacy GEKKO 1.3.3 text format handled on the Python side by
> `python/gekko_rust/_expr_compat.py` for user-supplied string equations, unpatched GEKKO 1.3.3,
> and frozen reference fixtures.

## 1. Lexical grammar

```ebnf
whitespace = { " " | "\t" | "\n" | "\r" } ;          (* skipped; GEKKO emits spaces only after "minimize"/"maximize" *)
number     = digits [ "." { digit } ] [ exponent ]
           | "." digits [ exponent ]
           | "inf" | "Infinity" | "nan" | "NaN" ;      (* Python str() of float/int/numpy scalars *)
exponent   = ( "e" | "E" ) [ "+" | "-" ] digits ;
ident      = ident_start { ident_continue } ;          (* Unicode letters allowed: GEKKO sanitizes names with Python's \W *)
ident_start    = letter | "_" ;
ident_continue = letter | digit | "_" ;
deriv      = "$" ident ;                               (* x.dt()  ->  "$x" *)
op         = "+" | "-" | "*" | "/" | "^" ;
rel        = "=" | "<" | "<=" | ">" | ">=" ;          (* "==" is rejected: GEKKO equality is a single "=" *)
lparen     = "(" ;   rparen = ")" ;
```

A number immediately followed by an identifier character (e.g. `2x`, `1.2.3`) is a lexical error.
Negative numbers never appear as single tokens: Python's `str(-2.0)` is `-2.0`, which the lexer
reads as unary minus followed by `2.0`.

## 2. Syntactic grammar

```ebnf
equation   = expr rel expr ;                           (* exactly one top-level relation *)
objective  = ( "minimize " | "maximize " ) expr ;
expr       = sum ;
sum        = product { ( "+" | "-" ) product } ;       (* left-associative *)
product    = unary { ( "*" | "/" ) unary } ;           (* left-associative *)
unary      = ( "+" | "-" ) unary | power ;
power      = operand [ "^" unary ] ;                    (* right-associative; binds tighter than unary *)
operand    = number | ident | deriv
           | func "(" expr ")"
           | "(" expr ")" ;
func       = "abs" | "exp" | "log" | "log10" | "sqrt" | "sin" | "cos" | "tan"
           | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
           | "erf" | "erfc" | "sigmd" ;
```

Consequences: `-x^2 = -(x^2)`, `2^-x = 2^(-x)`, `2^3^2 = 2^(3^2)`, `x--2 = x - (-2)`. These match
Python's precedence for `-x**2` and `2**-x`. An identifier followed by `(` is a function call; if
it is not in `func`, the result is an `UnsupportedFeature` error (feature `fn.unknown`), never a
dynamic lookup. A name equal to a function name but not followed by `(` is an ordinary name.

## 3. Where each production comes from in GEKKO 1.3.3

| GEKKO construct | Emits | Production |
|---|---|---|
| `a + b`, `a - b` (`__add__`, `__sub__`) | `(a+b)`, `(a-b)` | `sum` |
| `a * b`, `a / b` | `((a)*(b))`, `((a)/(b))` | `product` |
| `a ** b` | `((a)^(b))` | `power` |
| `-a` | `(-a)` | `unary` |
| reflected `2+a`, `2-a`, `2*a` | `(2+a)`, `(2-a)`, `((2)*(a))` | `sum`, `product` |
| reflected `2/a`, `2**a` | `(2/a)`, `(2^a)` (no inner parentheses) | `product`, `power` |
| `abs(a)` (Python built-in) | `abs(a)` | `func` |
| `m.exp(a)` etc. (§2.1 of contracts) | `exp(a)` … | `func` |
| `m.sigmoid(a)` | `sigmd(a)` | `func` |
| `m.acosh/asinh/atanh(z)` | `log(z+sqrt((z)^2-1))`, `log(z+sqrt((z)^2+1))`, `0.5*log((1+z)/(1-z))` | ordinary productions; precedence matters (not fully parenthesized) |
| `x.dt()` | `$x` | `deriv` |
| `a == b`, `a <= b`, … | `a=b`, `a<=b`, … | `equation` |
| `m.Minimize(e)`, `m.Obj(e)`, `m.Maximize(e)` | `minimize e`, `maximize e` | `objective` |
| numbers, numpy scalars | `str(v)`: `2`, `2.5`, `1e-06`, `inf`, `nan` | `number` |

## 4. Not part of this grammar (handled elsewhere)

- Connection strings (`a = obj.x[1]`, `p(1).n(1).x=calculated`): contracts §7, parsed in Phase 3+.
- Object strings (`sum_1 = sum(3)`): contracts §8, ADR-0009.
- Raw APM text (`m.Raw`): always rejected.
- Python chained comparisons (`1 < x < 3`) raise inside GEKKO and never reach us.

## 5. Implementation notes

- The parser is an iterative shunting-yard; the lowering and all IR passes are iterative too.
  A 50 000-deep parenthesized expression is a unit test.
- Strict `<`/`>` are accepted and lowered as `<=`/`>=` (assumption A-1, ADR-0008).
- Tests: unit tests in `lexer.rs`/`parser.rs`; proptest no-panic and print round trip in
  `crates/gekko-rs-gekko/tests/parser_properties.rs`; cargo-fuzz target in `fuzz/`; Python
  property tests that build random expressions through real GEKKO operators in
  `tests/python/test_property_expressions.py`. Corpus round trip (P1-4a):
  `tests/python/test_corpus_upstream.py` parses all 674 distinct strings produced by running the
  upstream GEKKO 1.3.3 examples in a sandbox (`tools/corpus/run_examples.py`), checks the print
  fixed point, and compares Rust evaluation of 87 models with an independent `ast` evaluator.
  No string needed a grammar change.
