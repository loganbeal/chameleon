"""Cross-process MPC/MHE state persistence (binary default + human-readable JSON).

All encoding, decoding, integrity checks, and atomic file writes are performed in Rust
(``gekko_rs_core::state::CycleState``) via ``gekko_rust._native``.

Typical scheduled/cron MPC usage (one-liner)::

    m = GEKKO(remote=False)
    # ... define model, read live sensor ...
    y.MEAS = read_sensor()
    m.solve(state_file=True)              # ./<model_name>.gkstate (binary, default)
    # or:
    m.solve(state_file="reactor.json")    # human-readable JSON (auto-detected by .json)

Explicit lifecycle or external store (Redis / SQLite / S3)::

    m.load_state("reactor.gkstate")       # returns False on first cold run
    y.MEAS = read_sensor()
    m.solve()
    m.save_state("reactor.gkstate")

    blob = m.export_state()               # bytes (binary) or str (fmt="json")
    m.import_state(blob)
"""

from __future__ import annotations

import numbers
import os
from typing import Any

from . import _native
from .model_adapter import (
    CV_SET_POINTS_ATTR,
    MEAS_WINDOWS_ATTR,
    REF_STARTS_ATTR,
    WARM_START_ATTR,
)


def _norm_format(fmt: str | None) -> str | None:
    if fmt is None:
        return None
    f = str(fmt).strip().lower()
    if f in ("bin", "binary"):
        return "binary"
    if f == "json":
        return "json"
    raise ValueError(f"state format must be 'binary' or 'json', got {fmt!r}")


def default_state_path(
    m: Any, path: str | os.PathLike[str] | None = None, fmt: str | None = None
) -> str:
    """Resolve the default state file path in the current working directory.

    * ``path is None`` → ``./<model_name>.gkstate`` (or ``.json`` when ``fmt='json'``).
    * ``path`` is an existing directory → ``<path>/<model_name>.gkstate`` (or ``.json``).
    * Otherwise ``os.fspath(path)``.
    """
    nf = _norm_format(fmt)
    ext = ".json" if nf == "json" else ".gkstate"
    raw_name = str(getattr(m, "_model_name", "") or "chameleon").strip()
    safe_name = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in raw_name) or "chameleon"
    if path is None:
        return os.path.join(os.getcwd(), f"{safe_name}{ext}")
    p = os.fspath(path)
    if os.path.isdir(p):
        return os.path.join(p, f"{safe_name}{ext}")
    return p


def _entity_values_list(e: Any) -> list[float]:
    raw_v = e.__dict__["VALUE"].value
    if hasattr(raw_v, "tolist") and getattr(raw_v, "ndim", 0) > 0:
        return [float(x) for x in raw_v.tolist()]
    if isinstance(raw_v, (list, tuple)):
        return [float(x) for x in raw_v]
    if isinstance(raw_v, numbers.Real):
        return [float(raw_v)]
    try:
        return [float(raw_v)]
    except (TypeError, ValueError):
        return []


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _extract_cycle_state(m: Any) -> dict[str, Any]:
    """Capture the model's current cycle state as a plain dict for Rust encoding."""
    opts = m.options.__dict__
    imode = int(opts.get("IMODE") or 3)
    nodes = int(opts.get("NODES") or 2)
    cycle_count = int(opts.get("CYCLECOUNT") or 0)
    time_raw = getattr(m, "time", None)
    time_list = [float(t) for t in list(time_raw)] if time_raw is not None else []
    rust_res = getattr(m, "_rust_result", None)
    coll_time = (
        [float(t) for t in rust_res.collocation_time]
        if rust_res is not None and getattr(rust_res, "collocation_time", None) is not None
        else []
    )

    cv_sps = dict(m.__dict__.get(CV_SET_POINTS_ATTR) or {})
    ref_starts = dict(m.__dict__.get(REF_STARTS_ATTR) or {})
    entities: dict[str, dict[str, Any]] = {}
    for e in list(m._parameters) + list(m._variables):
        d = e.__dict__
        name = d["NAME"]
        entry: dict[str, Any] = {
            "values": _entity_values_list(e),
            "bias": _opt_float(d.get("BIAS")),
            "lstval": _opt_float(d.get("LSTVAL")),
            "newval": _opt_float(d.get("NEWVAL")),
            "default_sp": _opt_float(cv_sps.get(name)),
            "reference_start": (
                [float(x) for x in ref_starts[name]] if name in ref_starts else None
            ),
        }
        entities[name] = entry

    windows_raw = m.__dict__.get(MEAS_WINDOWS_ATTR) or {}
    measurement_windows = {
        name: {
            "measurements": [float(x) for x in w["measurements"]],
            "prior": [float(x) for x in w["prior"]],
            "solution": [float(x) for x in w["solution"]],
        }
        for name, w in windows_raw.items()
    }

    warm = m.__dict__.get(WARM_START_ATTR)
    native_warm_start = None
    collocation_nodes: dict[str, list[float]] = {}
    collocation_derivatives: dict[str, list[float]] = {}
    solver_warm_start = None
    if isinstance(warm, _native.NativeWarmStart):
        native_warm_start = warm
    elif isinstance(warm, dict) and warm:
        collocation_nodes = {
            name: [float(x) for x in vals]
            for name, vals in warm.get("collocation_nodes", {}).items()
        }
        collocation_derivatives = {
            name: [float(x) for x in vals]
            for name, vals in warm.get("collocation_derivatives", {}).items()
        }
        if "x" in warm or "lambda" in warm:
            x = [float(v) for v in warm.get("x", [])]
            lam = [float(v) for v in warm.get("lambda", [])]
            zl = [float(v) for v in warm.get("z_lower", [])]
            zu = [float(v) for v in warm.get("z_upper", [])]
            solver_warm_start = {
                "n_vars": len(x),
                "n_cons": len(lam),
                "mu": float(warm.get("mu", 1e-4)),
                "x": x,
                "lambda": lam,
                "z_lower": zl,
                "z_upper": zu,
            }

    return {
        "model_name": str(getattr(m, "_model_name", "") or ""),
        "imode": imode,
        "nodes": nodes,
        "cycle_count": cycle_count,
        "time": time_list,
        "collocation_time": coll_time,
        "entities": entities,
        "collocation_nodes": collocation_nodes,
        "collocation_derivatives": collocation_derivatives,
        "measurement_windows": measurement_windows,
        "solver_warm_start": solver_warm_start,
        "native_warm_start": native_warm_start,
    }


def _apply_cycle_state(m: Any, state: dict[str, Any]) -> None:
    """Restore a decoded ``CycleState`` dict onto ``m`` without overwriting fresh inputs/MEAS."""
    time_raw = getattr(m, "time", None)
    cur_len = len(list(time_raw)) if time_raw is not None else 1
    saved_entities = state.get("entities") or {}

    cv_sps: dict[str, float] = {}
    ref_starts: dict[str, list[float]] = {}

    for e in list(m._parameters) + list(m._variables):
        d = e.__dict__
        name = d["NAME"]
        es = saved_entities.get(name)
        if not es:
            continue
        vals = list(es.get("values") or [])
        if vals:
            if time_raw is None:
                e.VALUE = [vals[0]]
            elif len(vals) == cur_len:
                e.VALUE = vals
            elif len(vals) == 1:
                e.VALUE = [vals[0]] * cur_len
            elif cur_len > 1:
                # Resilient fallback if horizon length changed between restarts: carry available
                # prefix and repeat the final value.
                if len(vals) > cur_len:
                    e.VALUE = vals[:cur_len]
                else:
                    e.VALUE = vals + [vals[-1]] * (cur_len - len(vals))
            e.value.change = False

        if es.get("bias") is not None and d.get("type") == "CV":
            d["BIAS"] = float(es["bias"])
        if es.get("lstval") is not None and d.get("type") in ("FV", "MV", "CV"):
            d["LSTVAL"] = float(es["lstval"])
        if es.get("newval") is not None and d.get("type") in ("FV", "MV"):
            d["NEWVAL"] = float(es["newval"])
        if es.get("default_sp") is not None:
            cv_sps[name] = float(es["default_sp"])
        if es.get("reference_start") is not None:
            ref_starts[name] = [float(x) for x in es["reference_start"]]

    if cv_sps:
        m.__dict__[CV_SET_POINTS_ATTR] = cv_sps
    if ref_starts:
        m.__dict__[REF_STARTS_ATTR] = ref_starts

    cur_nodes = int(m.options.__dict__.get("NODES") or 2)
    saved_nodes = int(state.get("nodes") or 2)
    saved_time = state.get("time") or []
    grid_compatible = (time_raw is None and not saved_time) or (
        time_raw is not None and len(saved_time) == cur_len and saved_nodes == cur_nodes
    )

    windows = state.get("measurement_windows") or {}
    if windows and grid_compatible:
        m.__dict__[MEAS_WINDOWS_ATTR] = {
            name: {
                "measurements": list(w["measurements"]),
                "prior": list(w["prior"]),
                "solution": list(w["solution"]),
            }
            for name, w in windows.items()
        }
    else:
        m.__dict__.pop(MEAS_WINDOWS_ATTR, None)

    native_warm = state.get("native_warm_start")
    sws = state.get("solver_warm_start")
    coll_nodes = state.get("collocation_nodes") or {}
    coll_derivs = state.get("collocation_derivatives") or {}
    if grid_compatible and native_warm is not None:
        m.__dict__[WARM_START_ATTR] = native_warm
    elif grid_compatible and (sws or coll_nodes or coll_derivs):
        warm: dict[str, Any] = {
            "collocation_nodes": {k: list(v) for k, v in coll_nodes.items()},
            "collocation_derivatives": {k: list(v) for k, v in coll_derivs.items()},
        }
        if sws:
            warm["x"] = list(sws.get("x") or [])
            warm["lambda"] = list(sws.get("lambda") or [])
            warm["z_lower"] = list(sws.get("z_lower") or [])
            warm["z_upper"] = list(sws.get("z_upper") or [])
            warm["mu"] = float(sws.get("mu", 1e-4))
        m.__dict__[WARM_START_ATTR] = warm
    else:
        m.__dict__.pop(WARM_START_ATTR, None)

    cycle_count = int(state.get("cycle_count") or 0)
    if cycle_count > 0:
        m.options.__dict__["CYCLECOUNT"] = cycle_count


def save_state(
    m: Any,
    path: str | os.PathLike[str] | None = None,
    fmt: str | None = None,
) -> str:
    """Atomically save the model's cycle state to ``path`` (default: CWD ``<model>.gkstate``).

    Format defaults to binary (``.gkstate``); pass a ``.json`` filename or ``fmt="json"`` for
    human-readable JSON. Returns the resolved file path written.
    """
    nf = _norm_format(fmt)
    resolved = default_state_path(m, path=path, fmt=nf)
    state = _extract_cycle_state(m)
    _native.save_cycle_state(state, resolved, nf)
    return resolved


def load_state(
    m: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    missing_ok: bool = True,
    fmt: str | None = None,
) -> bool:
    """Load persisted cycle state from ``path`` into ``m`` (auto-detects binary vs. JSON).

    Returns ``True`` if state was loaded, or ``False`` if the file does not exist and
    ``missing_ok=True``. Freshly assigned ``MEAS``, ``SP``, ``LOWER``, and ``UPPER`` on ``m``
    are preserved.
    """
    resolved = default_state_path(m, path=path, fmt=fmt)
    if not os.path.exists(resolved):
        if missing_ok:
            return False
        raise FileNotFoundError(f"cycle state file not found: {resolved}")
    state = _native.load_cycle_state(resolved)
    _apply_cycle_state(m, state)
    return True


def export_state(m: Any, fmt: str = "binary") -> bytes | str:
    """Serialize the model's cycle state in memory (``bytes`` for binary, ``str`` for JSON)."""
    nf = _norm_format(fmt) or "binary"
    state = _extract_cycle_state(m)
    raw = _native.encode_cycle_state(state, nf)
    return raw.decode("utf-8") if nf == "json" else bytes(raw)


def import_state(m: Any, data: bytes | bytearray | memoryview | str | dict[str, Any]) -> None:
    """Restore cycle state from in-memory ``bytes`` (binary/JSON), ``str`` (JSON), or ``dict``."""
    if isinstance(data, dict):
        state = data
    elif isinstance(data, str):
        state = _native.decode_cycle_state(data.encode("utf-8"))
    else:
        state = _native.decode_cycle_state(bytes(data))
    _apply_cycle_state(m, state)
