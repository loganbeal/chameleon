"""Call-by-call comparison of repeated solves (cycling) with the frozen APMonitor references.

Never runs APMonitor: it reads ``tests/fixtures/reference/<backend>/imode2456-calls/*.json``.
Usage::

    python -I tools/reference/chain_cycles.py [--file SUBSTRING] [backend ...]   # default: local

Each recorded call holds the raw model GEKKO had just before APMonitor ran, so its values are
APMonitor's previous solution as GEKKO stored it. The state the Rust path keeps outside the
model, the IMODE 5 estimation window (``m._gekko_rust_meas``, contracts A-26/A-27) and the
IMODE 6 reference trajectory starts (``m._gekko_rust_tr``, A-28), is carried here from the Rust
solve of the previous call of the same model. Every call is then
solved in Rust and its objective compared with APMonitor's:
``|f_rust - f_ref| <= 1e-5 (1 + |f_ref|)`` (the agreement rule of compare_rust.py).
IMODE 4 calls have no objective and are only checked to solve.
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "reference"
OBJ_TOL = 1e-5


def solve(raw, state):
    import gekko_rust

    from gekko_rust._expr_compat import normalize_raw

    raw = dict(raw, remote=False, solver_options=[], **state)
    try:
        compiled = gekko_rust._native.compile_raw(normalize_raw(raw), "solve")
    except gekko_rust.ModelError as e:
        feats = sorted({d["feature"] or d["kind"] for d in getattr(e, "diagnostics", [])})
        return None, {"blocked": feats}, None
    g = raw["global_options"]
    tol = min(float(g.get("RTOL", 1e-6)), float(g.get("OTOL", 1e-6)))
    r = compiled.solve(tol=tol, max_iter=int(g.get("MAX_ITER", 250)), log=False)
    nxt = {}
    windows = {
        name: {
            "measurements": list(meas),
            "prior": list(prior),
            "solution": [r["x"][i] for i in ix],
        }
        for name, meas, prior, ix in compiled.measurement_windows
    }
    if windows:
        nxt["measurement_windows"] = windows
    starts = {name: list(v) for name, v in compiled.reference_starts}
    if starts:
        nxt["reference_starts"] = starts
    return compiled, r, nxt


def chain(backend, only=None):
    d = FIX / backend / "imode2456-calls"
    for p in sorted(d.glob("*.json")):
        if p.name == "index.json" or (only and only not in p.name):
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        groups = defaultdict(list)
        for e in doc["models"]:
            if e.get("raw"):
                groups[(e["file"], e.get("model_serial", 0))].append(e)
        for (file, serial), calls in sorted(groups.items()):
            calls.sort(key=lambda e: e["call"])
            windows, n, ok, worst, first_bad, blocked, failed = {}, 0, 0, 0.0, None, None, 0
            imodes = sorted({e["imode"] for e in calls})
            for e in calls:
                if e["status"] != "success":
                    windows = {}
                    continue
                _, r, nxt = solve(e["raw"], windows)
                if r is not None and "blocked" in r:
                    blocked = r["blocked"]
                    break
                n += 1
                if not r["success"]:
                    failed += 1
                    first_bad = first_bad or e["call"]
                    windows = {}
                    continue
                windows = nxt
                if e["imode"] == 4:
                    ok += 1
                    continue
                f, fr = r["objective"], e["objective"]
                err = abs(f - fr) / (1 + abs(fr))
                worst = max(worst, err)
                if err <= OBJ_TOL:
                    ok += 1
                elif first_bad is None:
                    first_bad = e["call"]
            yield (file, serial, imodes, len(calls), n, ok, failed, worst, first_bad, blocked)


def main(argv):
    only = None
    if argv[:1] == ["--file"]:
        only, argv = argv[1], argv[2:]
    # The remote IMODE 2/4/5/6 capture of 2026-11-24 lost the server session after the first
    # call of most scripts (KeyError on the second), so it holds no usable cycles.
    backends = argv or ["local"]
    for b in backends:
        print(f"## {b}\n")
        print(
            "| file | model | IMODE | calls | solved | agree | failed | worst rel. | first miss |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for file, serial, imodes, calls, n, ok, failed, worst, bad, blocked in chain(b, only):
            im = ",".join(map(str, imodes))
            if blocked:
                print(
                    f"| {file} | {serial} | {im} | {calls} | blocked: {', '.join(blocked)} |||||",
                    flush=True,
                )
                continue
            print(
                f"| {file} | {serial} | {im} | {calls} | {n} | {ok} | {failed} | {worst:.1e} "
                f"| {bad or ''} |",
                flush=True,
            )
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
