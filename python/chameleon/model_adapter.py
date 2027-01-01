"""Extraction of a GEKKO 1.3.3 model into a ``raw-gekko/0`` dictionary.

This is the only Python module that knows GEKKO's private in-memory layout (see
``docs/compatibility/gekko-1.3.3-integration-contracts.md``). It:

* reads ``m._constants``, ``m._parameters``, ``m._variables``, ``m._intermediates`` /
  ``m._inter_equations``, ``m._equations``, ``m._objectives``, ``m._connections``,
  ``m._objects``, ``m._compounds``, ``m.time``, ``m.options``, entity options;
* converts them to plain Python data (str, float, list, dict) with no interpretation;
* never mutates the model;
* reads from ``m._path`` only the data files that GEKKO's own object methods wrote there and
  listed in ``m._extra_files`` (``state_space`` matrices, ADR-0009), by plain file name.

All semantics (what is supported, how relations are normalized, ...) live in Rust.
"""

from __future__ import annotations

import numbers
import os
import warnings
from typing import Any

RAW_SCHEMA_VERSION = "raw-gekko/0"
ADAPTER_VERSION = "0.1.0"
TESTED_GEKKO_VERSIONS = ("1.3.3",)
ALLOW_UNTESTED_ENV = "GEKKO_RUST_ALLOW_UNTESTED_GEKKO"


class UnsupportedGekkoVersion(RuntimeError):
    """The installed GEKKO version has not been audited for this adapter (ADR-0002)."""


#: Attribute of a model where the Rust path keeps IMODE 5 measurement windows between
#: solves (A-26).
MEAS_WINDOWS_ATTR = "_gekko_rust_meas"
#: Attribute where it keeps, for each CV with TR_INIT = 1, where its reference trajectories
#: start on the next solve (A-28).
REF_STARTS_ATTR = "_gekko_rust_tr"
#: Attribute where it keeps each CV's default set point, frozen on the first solve (A-45).
CV_SET_POINTS_ATTR = "_gekko_rust_sp"
#: Attribute where it keeps the previous cycle's collocation-node solution and dual multipliers.
WARM_START_ATTR = "_gekko_rust_warm"
#: Attribute tracking CV names for which the nonzero-BIAS VALUE-vs-PRED notice was emitted.
BIAS_WARNED_ATTR = "_gekko_rust_bias_warned"


def check_gekko_version() -> str:
    """Return the upstream GEKKO version, raising if it is not a tested version (ADR-0002)."""
    import gekko

    version = getattr(gekko, "__version__", "unknown")
    if version not in TESTED_GEKKO_VERSIONS:
        msg = (
            f"chameleon was audited against GEKKO {', '.join(TESTED_GEKKO_VERSIONS)}, "
            f"but GEKKO {version} is installed."
        )
        if os.environ.get(ALLOW_UNTESTED_ENV) == "1":
            warnings.warn(msg + " Proceeding because " + ALLOW_UNTESTED_ENV + "=1.", stacklevel=3)
        else:
            raise UnsupportedGekkoVersion(
                msg + f" Set {ALLOW_UNTESTED_ENV}=1 to try anyway (unsupported)."
            )
    return version


def _is_chameleon_model(m: Any) -> bool:
    mod = getattr(type(m), "__module__", "")
    return mod == "chameleon" or mod.startswith("chameleon.")


def _model_source_version(m: Any) -> str:
    if _is_chameleon_model(m):
        from . import _native

        return f"chameleon-{_native.__version__}"
    return check_gekko_version()


def _number(v: Any) -> float:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, numbers.Real):
        return float(v)
    # numpy scalars and 0-d arrays
    try:
        return float(v)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"expected a number, got {type(v).__name__}: {v!r}") from exc


def _parse_legacy_expr(text: str, entity: str, errors: list[dict] | None) -> dict:
    from ._expr_compat import LegacyParseError, parse_expression

    try:
        return parse_expression(text)
    except LegacyParseError as exc:
        if errors is not None:
            errors.append(exc.to_diagnostic(entity))
            return {"ops": [("num", 0.0)], "root": 0}
        raise _as_parse_error(exc, entity) from None


def _parse_legacy_eq(text: str, entity: str, errors: list[dict] | None) -> dict:
    from ._expr_compat import LegacyParseError, parse_equation

    try:
        return parse_equation(text)
    except LegacyParseError as exc:
        if errors is not None:
            errors.append(exc.to_diagnostic(entity))
            return {"ops": [("num", 0.0)], "lhs": 0, "rel": "=", "rhs": 0}
        raise _as_parse_error(exc, entity) from None


def _parse_legacy_obj(text: str, entity: str, errors: list[dict] | None) -> dict:
    from ._expr_compat import LegacyParseError, parse_objective

    try:
        return parse_objective(text)
    except LegacyParseError as exc:
        if errors is not None:
            errors.append(exc.to_diagnostic(entity))
            return {"sense": "minimize", "ops": [("num", 0.0)], "root": 0}
        raise _as_parse_error(exc, entity) from None


def _as_parse_error(exc: Any, entity: str) -> Exception:
    from ._native import ParseError

    diag = exc.to_diagnostic(entity)
    err = ParseError(diag["text"])
    err.diagnostics = [diag]
    return err


def _try_f64_bytes(raw_value: Any) -> bytes | None:
    """Fast-path large numeric NumPy arrays to contiguous little-endian IEEE-754 f64 bytes."""
    if not (hasattr(raw_value, "dtype") and hasattr(raw_value, "tobytes")):
        return None
    if getattr(raw_value, "ndim", 0) != 1 or getattr(raw_value, "size", 0) < 32:
        return None
    kind = getattr(raw_value.dtype, "kind", "")
    if kind not in ("f", "i", "u", "b"):
        return None
    import numpy as np

    return np.ascontiguousarray(raw_value, dtype="<f8").tobytes()


def _is_operator_expr(raw_value: Any) -> bool:
    from .gk_operators import GK_Operators

    if isinstance(raw_value, GK_Operators):
        return True
    # Upstream GEKKO GK_Operators (only checked if upstream gekko is already imported)
    import sys

    gk_ops_mod = sys.modules.get("gekko.gk_operators")
    if gk_ops_mod is not None:
        ext_cls = getattr(gk_ops_mod, "GK_Operators", None)
        if ext_cls is not None and isinstance(raw_value, ext_cls):
            return True
    return False


def _value(
    raw_value: Any,
    entity: str = "",
    errors: list[dict] | None = None,
    binary_arrays: bool = False,
) -> Any:
    """GK_Value.value -> float | list[float] | bytes (<f8) | dict (AST)."""
    to_ops = getattr(raw_value, "to_ops", None)
    if callable(to_ops):
        return to_ops()
    if _is_operator_expr(raw_value):
        return _parse_legacy_expr(str(raw_value), entity, errors)
    if isinstance(raw_value, str):
        return _parse_legacy_expr(raw_value, entity, errors)
    if binary_arrays:
        buf = _try_f64_bytes(raw_value)
        if buf is not None:
            return buf
    if hasattr(raw_value, "tolist") and getattr(raw_value, "ndim", 0) > 0:
        return [_number(x) for x in raw_value.tolist()]
    if isinstance(raw_value, (list, tuple)):
        return [_number(x) for x in raw_value]
    return _number(raw_value)


def _intermediate_expr(eq: Any, entity: str, errors: list[dict] | None) -> dict:
    """Intermediate definition -> flat AST dict."""
    to_ops = getattr(eq, "to_ops", None)
    if callable(to_ops):
        return to_ops()
    if isinstance(eq, str):
        return _parse_legacy_expr(eq, entity, errors)
    try:
        return {"ops": [("num", _number(eq))], "root": 0}
    except TypeError:
        return _parse_legacy_expr(str(eq), entity, errors)


def _equation(eq: Any, entity: str, errors: list[dict] | None) -> dict:
    """EquationObj -> flat AST equation dict."""
    to_ops = getattr(eq, "to_ops", None)
    if callable(to_ops):
        res = to_ops()
        if isinstance(res, dict):
            out = dict(res)
        else:
            out = _parse_legacy_eq(str(res), entity, errors)
    else:
        out = _parse_legacy_eq(str(eq.value), entity, errors)
    tier = getattr(eq, "tier", None)
    if tier is None:
        tier = getattr(eq, "TIER", None)
    if tier is not None:
        out["tier"] = int(tier)
    weight = getattr(eq, "weight", 1.0)
    if weight is not None and weight != 1.0:
        out["weight"] = float(weight)
    return out


def _objective(obj: Any, entity: str, errors: list[dict] | None) -> dict:
    """ObjectiveObj or string -> flat AST objective dict."""
    to_ops = getattr(obj, "to_ops", None)
    if callable(to_ops):
        res = to_ops()
        if isinstance(res, dict):
            return res
        return _parse_legacy_obj(str(res), entity, errors)
    return _parse_legacy_obj(str(obj), entity, errors)


def _constant(c: Any, errors: list[dict] | None = None) -> dict:
    """GEKKO writes ``const.value`` to the model file. Assigning ``c.value = ...`` after
    ``m.Const`` stores a lower-case ``value`` attribute that shadows ``VALUE``; the value may also
    be an expression of other constants (contracts §3, A-17)."""
    name = c.__dict__["NAME"]
    v = c.__dict__["value"] if "value" in c.__dict__ else c.__dict__["VALUE"].value
    if not callable(getattr(v, "to_ops", None)):
        v = v.value if hasattr(v, "value") and not hasattr(v, "NAME") else v
    v = _value(v, f"constant {name}", errors)
    if isinstance(v, list):
        raise TypeError(f"constant {name} has an array value")
    return {"name": name, "value": v}


def _change(change: Any) -> Any:
    if change is True or change is False:
        return change
    if isinstance(change, list):
        return [int(i) for i in change]
    return bool(change)


def _option(v: Any) -> Any:
    if isinstance(v, (bool, str)):
        return v
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, numbers.Real):
        return float(v)
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        try:
            return [_number(x) for x in v]
        except TypeError:
            return str(v)
    return str(v)


def _bound(v: Any) -> Any:
    if v is None:
        return None
    try:
        return _number(v)
    except TypeError:
        return float("nan")  # array/symbolic bounds: Rust rejects NaN bounds as invalid


def _entity(
    e: Any,
    is_parameter: bool,
    errors: list[dict] | None = None,
    binary_arrays: bool = False,
) -> dict:
    from .properties import parameter_options, variable_options

    d = e.__dict__
    gtype = d.get("type")
    table = parameter_options if is_parameter else variable_options
    names = [
        o
        for o in table[gtype]["inputs"] + table[gtype]["inout"]
        if o not in ("VALUE", "LOWER", "UPPER")
    ]
    options = {}
    for o in dict.fromkeys(names):  # properties.py lists LOWER/UPPER twice for FV/MV
        val = d.get(o)
        if val is not None:
            options[o] = _option(val)
    gk_value = d["VALUE"]
    name = d["NAME"]
    return {
        "name": name,
        "class": gtype if gtype is not None else ("Param" if is_parameter else "Var"),
        "integer": bool(d.get("integer", False)) or name.startswith("int_"),
        "value": _value(gk_value.value, f"entity {name}", errors, binary_arrays=binary_arrays),
        "change": _change(gk_value.__dict__.get("change", False)),
        "lower": _bound(d.get("LOWER")),
        "upper": _bound(d.get("UPPER")),
        "options": options,
    }


def extract(m: Any, errors: list[dict] | None = None, binary_arrays: bool = False) -> dict:
    """Read a Chameleon or GEKKO model into a ``raw-gekko/0`` dictionary without side effects.

    AST-enabled ``chameleon`` models emit flat operation lists directly (no string parsing).
    Legacy string expressions are converted into the same AST form via ``_expr_compat``; when
    ``errors`` is provided, legacy parse errors are appended to it rather than raised.
    Pass ``binary_arrays=True`` on the hot solve path to transfer large numeric NumPy arrays
    as contiguous IEEE-754 ``<f8`` byte buffers without per-element Python float boxing.
    """
    from .gk_global_options import global_options_inout, global_options_inputs

    version = _model_source_version(m)
    opts = m.options.__dict__
    global_options = {
        k: _option(opts[k])
        for k in global_options_inputs + global_options_inout
        if k in opts and opts[k] is not None
    }
    solver_options = m.solver_options
    if isinstance(solver_options, dict):
        solver_options = [f"{k} {v}" for k, v in solver_options.items()]
    time = m.time
    if time is None:
        time_out: Any = None
    elif binary_arrays:
        buf = _try_f64_bytes(time)
        time_out = buf if buf is not None else [_number(t) for t in list(time)]
    else:
        time_out = [_number(t) for t in list(time)]
    return {
        "schema_version": RAW_SCHEMA_VERSION,
        "source": {
            "gekko_version": version,
            "adapter_version": ADAPTER_VERSION,
            "model_name": str(m._model_name),
        },
        "remote": bool(m._remote),
        "constants": [_constant(c, errors) for c in m._constants],
        "parameters": [
            _entity(p, True, errors, binary_arrays=binary_arrays) for p in m._parameters
        ],
        "variables": [_entity(v, False, errors, binary_arrays=binary_arrays) for v in m._variables],
        "intermediates": [
            {
                "name": i.__dict__["NAME"],
                "expr": _intermediate_expr(eq, f"intermediate {i.__dict__['NAME']}", errors),
            }
            for i, eq in zip(m._intermediates, m._inter_equations)
        ],
        "equations": [
            _equation(e, f"equation {k + 1}", errors) for k, e in enumerate(m._equations)
        ],
        "objectives": [
            _objective(o, f"objective {k + 1}", errors) for k, o in enumerate(m._objectives)
        ],
        "connections": [str(c) for c in m._connections],
        "objects": [str(o) for o in m._objects],
        "time": time_out,
        "compounds": [str(c) for c in m._compounds],
        "global_options": global_options,
        "solver_options": [str(s) for s in (solver_options or [])],
        "object_files": _object_files(m),
        **_measurement_windows(m),
        **_reference_starts(m),
        **_cv_set_points(m),
        **_warm_start(m),
    }


def _warm_start(m: Any) -> dict:
    # Previous cycle's collocation-node primal values and dual multipliers; left out on first solve.
    w = m.__dict__.get(WARM_START_ATTR)
    if not w:
        return {}
    return {"warm_start": w}


def _measurement_windows(m: Any) -> dict:
    # IMODE 5 cycling: the windows of the previous Rust solve of this model (A-26). The key is
    # left out when there are none, so first-solve captures are unchanged.
    w = m.__dict__.get(MEAS_WINDOWS_ATTR)
    if not w:
        return {}
    return {"measurement_windows": {k: {f: list(x) for f, x in v.items()} for k, v in w.items()}}


def _reference_starts(m: Any) -> dict:
    # IMODE 6 cycling with TR_INIT = 1 (A-28); left out when there are none.
    r = m.__dict__.get(REF_STARTS_ATTR)
    return {"reference_starts": {k: list(v) for k, v in r.items()}} if r else {}


def _cv_set_points(m: Any) -> dict:
    # Default SP/SPHI/SPLO of a CV is its initial scalar VALUE (or 1 for an array), frozen on
    # the first solve (A-45). Read-only here; solve() stores it after a successful solve.
    kept = m.__dict__.get(CV_SET_POINTS_ATTR) or {}
    out = {}
    for v in m._variables:
        d = v.__dict__
        if d.get("type") != "CV":
            continue
        name = d["NAME"]
        if name in kept:
            out[name] = kept[name]
            continue
        val = d["VALUE"].value
        if isinstance(val, (list, tuple)) or hasattr(val, "__len__"):
            out[name] = 1.0
        elif isinstance(val, numbers.Real):
            out[name] = float(val)
    return {"cv_set_points": out} if out else {}


#: Upper limit on the total size of captured object data files (bytes).
OBJECT_FILES_MAX_BYTES = 64 * 1024 * 1024


def _object_files(m: Any) -> dict:
    """Text of the files GEKKO's object methods listed in ``m._extra_files`` (ADR-0009).

    Only plain file names directly in ``m._path`` are read; anything else is skipped, and a
    file GEKKO listed but that no longer exists is left out (lowering then names it).
    """
    out: dict = {}
    total = 0
    base = os.path.realpath(str(m._path))
    for name in list(getattr(m, "_extra_files", None) or []):
        name = str(name)
        if not name or os.path.basename(name) != name or name in (".", ".."):
            continue
        path = os.path.join(base, name)
        if os.path.dirname(os.path.realpath(path)) != base or not os.path.isfile(path):
            continue
        total += os.path.getsize(path)
        if total > OBJECT_FILES_MAX_BYTES:
            raise ValueError(
                f"GEKKO object data files exceed {OBJECT_FILES_MAX_BYTES} bytes; not captured"
            )
        with open(path, encoding="utf-8") as f:
            out[name] = f.read()
    return out
