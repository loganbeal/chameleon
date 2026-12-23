"""Compare Rust solutions with the frozen APMonitor reference fixtures (P2-R; roadmap §6).

Never runs APMonitor: it only reads ``tests/fixtures/reference/<backend>/*.json``. Usage::

    python -I tools/reference/compare_rust.py            # writes the agreement report

For every fixture model the Rust path solves exactly the model the reference solved (the raw
model captured just before APMonitor ran), with the same tolerance mapping as ``m.solve()``
(``tol = min(RTOL, OTOL)``, ``MAX_ITER``) and the setup-only blockers stripped, as in
``tools/corpus/harness.py``. Agreement rules (contracts §13, A-13):

* objective: ``|f_rust - f_ref| <= OBJ_TOL * (1 + |f_ref|)``;
* point: ``max_i |x_i - xref_i| / (1 + |xref_i|) <= X_TOL`` over the Rust decision variables;
* ``match``: both hold. ``same objective, other point``: only the objective holds and the Rust
  point passes the independent KKT check (non-unique optimum, spec §15.2). ``different local
  optimum``: both points pass the KKT check but objectives differ (nonconvex model), split by
  which side is lower. Everything else is named by what failed.

Two counts per backend (owner's rule, 2026-11-24: a better answer than APMonitor's is fine,
only a worse one is a problem):

* **agree**: ``match`` + ``same objective, other point``;
* **as good or better**: agree, plus every case where Rust's point passes the KKT check and is
  at least as good as the reference: a lower local optimum, a reference point that fails the
  KKT check with a Rust objective no higher, or a reference that failed where Rust solved.

IMODE 4 (no objective): a differing trajectory counts as better when the reference trajectory,
placed in the same transcription, violates the model equations more than Rust's (checked where
the transcription has no interior nodes, NODES = 2), and a reference failure counts as better
when Rust's trajectory is feasible.
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "reference"
OUT_MD = ROOT / "docs" / "compatibility" / "reference-agreement.md"
OUT_JSON = FIX / "rust-agreement.json"
OBJ_TOL = 1e-5
X_TOL = 1e-4
TEST_FILE = "tools/reference/test_models.py"
MULTISTART_FIELDS = (
    "equations",
    "objectives",
    "intermediates",
    "parameters",
    "constants",
    "connections",
    "objects",
)


def load(backend, sub=""):
    d = FIX / backend / sub if sub else FIX / backend
    out = {}
    if not d.is_dir():
        return out, None
    header = None
    for p in sorted(d.glob("*.json")):
        if p.name == "index.json":
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        header = header or {k: v for k, v in doc.items() if k != "models"}
        for e in doc["models"]:
            out[e["model_key"] + "|" + e["label"]] = e
    return out, header


CORPUS = ROOT / "tests" / "corpus" / "gekko-upstream.json"
_OBJECT_FILES: dict | None = None


def _object_key(raw):
    return json.dumps(
        [
            raw.get(k)
            for k in (
                "equations",
                "intermediates",
                "objectives",
                "objects",
                "variables",
                "parameters",
                "constants",
                "connections",
            )
        ],
        sort_keys=True,
    )


def object_files(raw):
    """Data files of the model's objects (pwl, cspline, bspline, arx, ...).

    The frozen fixtures were captured before the adapter stored them (``object_files``,
    ADR-0009), so they come from the same model in the sandboxed corpus run, which never runs
    APMonitor: matched on the whole model (equations, objects, every entity with its values),
    so a script that draws random data matches only when the data are the same.
    """
    global _OBJECT_FILES
    if _OBJECT_FILES is None:
        _OBJECT_FILES = {}
        if CORPUS.exists():
            for mdl in json.loads(CORPUS.read_text(encoding="utf-8"))["models"]:
                files = mdl["raw"].get("object_files")
                if files:
                    _OBJECT_FILES.setdefault(_object_key(mdl["raw"]), files)
    return _OBJECT_FILES.get(_object_key(raw))


def rust_solve(raw):
    import gekko_rust

    raw = dict(raw, remote=False, solver_options=[])
    if raw.get("objects") and not raw.get("object_files"):
        files = object_files(raw)
        if files:
            raw["object_files"] = files
    from gekko_rust._expr_compat import normalize_raw

    try:
        compiled = gekko_rust._native.compile_raw(normalize_raw(raw), "solve")
    except gekko_rust.ModelError as e:
        feats = sorted({d["feature"] or d["kind"] for d in getattr(e, "diagnostics", [])})
        return None, {"blocked": feats}
    g = raw["global_options"]
    tol = min(float(g.get("RTOL", 1e-6)), float(g.get("OTOL", 1e-6)))
    r = compiled.solve(tol=tol, max_iter=int(g.get("MAX_ITER", 250)), log=False)
    return compiled, r


def classify(compiled, r, ref, kkt):
    import kkt_check

    rust_ok = bool(r["success"])
    ref_ok = ref["status"] == "success"
    if not rust_ok and not ref_ok:
        return "both fail", {}
    if not rust_ok:
        return "rust fails, reference solves", {"rust_status": r["status"]}
    if not ref_ok:
        rust_kkt = kkt["rust"] or kkt_check.check(compiled, r["x"])
        kkt["rust"] = rust_kkt
        return "rust solves, reference fails", {
            "rust_kkt": bool(rust_kkt["feasible"] and rust_kkt["stationary"])
        }
    names = compiled.variable_names
    xref = [ref["values"].get(n) for n in names]
    if any(not isinstance(v, (int, float)) for v in xref):
        return "reference values missing", {}
    f, fref = float(r["objective"]), float(ref["objective"])
    obj_err = abs(f - fref) / (1 + abs(fref))
    x_err = max([abs(a - b) / (1 + abs(b)) for a, b in zip(r["x"], xref)] + [0.0])
    detail = {"obj_err": obj_err, "x_err": x_err, "f_rust": f, "f_ref": fref}
    rust_kkt = kkt["rust"] or kkt_check.check(compiled, r["x"])
    kkt["rust"] = rust_kkt
    rust_good = rust_kkt["feasible"] and rust_kkt["stationary"]
    detail["rust_kkt"] = rust_good
    if obj_err <= OBJ_TOL and x_err <= X_TOL:
        return "match", detail
    ref_chk = ref.get("independent_check_of_reference_point") or {}
    ref_good = bool(ref_chk.get("feasible") and ref_chk.get("stationary"))
    detail["ref_kkt"] = ref_good
    if obj_err <= OBJ_TOL:
        return ("same objective, other point" if rust_good else "rust point fails KKT"), detail
    if rust_good and ref_good:
        side = "rust lower" if f < fref else "reference lower"
        return f"different local optimum ({side})", detail
    if not rust_good:
        return "rust point fails KKT", detail
    side = "rust lower" if f <= fref + OBJ_TOL * (1 + abs(fref)) else "rust higher"
    return f"reference point fails KKT ({side})", detail


AGREE = ("match", "same objective, other point")


def as_good_or_better(verdict, detail):
    """Owner's rule: agreement, or a KKT-verified Rust answer at least as good as APMonitor's."""
    if verdict in AGREE or verdict in (
        "different local optimum (rust lower)",
        "reference point fails KKT (rust lower)",
        "rust more accurate",
    ):
        return True
    return verdict == "rust solves, reference fails" and bool(detail.get("rust_kkt"))


def multistart_key(ref):
    """Same problem up to start values: everything but the variables' initial values."""
    raw = ref["raw"]
    variables = [{k: v for k, v in e.items() if k != "value"} for e in raw["variables"]]
    parts = [raw.get(k) for k in MULTISTART_FIELDS] + [variables]
    parts.append(raw["global_options"].get("SOLVER"))
    return ref["file"] + "|" + json.dumps(parts, sort_keys=True)


def main():
    sys.path.insert(0, str(ROOT / "tools" / "corpus"))
    backends = [b for b in ("local", "remote") if (FIX / b).is_dir()]
    data = {b: load(b) for b in backends}
    keys = sorted({k for b in backends for k in data[b][0]})
    rows, out = [], []
    tally = {b: defaultdict(Counter) for b in backends}
    blockers = Counter()
    starts = defaultdict(list)  # multistart key -> [(rust (ok, f, x), {backend: (ok, f, x)})]
    for k in keys:
        any_ref = next(data[b][0][k] for b in backends if k in data[b][0])
        group = "tests" if any_ref["file"] == TEST_FILE else "corpus"
        compiled, r = rust_solve(any_ref["raw"])
        rec = {"label": any_ref["label"], "file": any_ref["file"], "group": group}
        if compiled is None:
            for f in r["blocked"]:
                blockers[f] += 1 if group == "corpus" else 0
            rec["rust"] = {"blocked": r["blocked"]}
            for b in backends:
                if k in data[b][0]:
                    tally[b][group]["blocked by unsupported feature"] += 1
            rows.append((group, any_ref["label"], "blocked: " + ", ".join(r["blocked"]), {}))
            out.append(rec)
            continue
        rec["rust"] = {
            "status": r["status"],
            "objective": r["objective"],
            "iterations": r["iterations"],
        }
        kkt = {"rust": None}
        cells = {}
        for b in backends:
            ref = data[b][0].get(k)
            if ref is None:
                continue
            verdict, det = classify(compiled, r, ref, kkt)
            tally[b][group][verdict] += 1
            cells[b] = (verdict, det, ref)
            rec[b] = {"verdict": verdict, **{kk: v for kk, v in det.items()}}
            rec[b]["as_good_or_better"] = as_good_or_better(verdict, det)
        rows.append((group, any_ref["label"], None, cells))
        out.append(rec)
        if group == "corpus":
            xr = dict(zip(compiled.variable_names, r["x"]))
            starts[multistart_key(any_ref)].append(
                (
                    (bool(r["success"]), r["objective"], xr),
                    {
                        b: (c[2]["status"] == "success", c[2].get("objective"), c[2].get("values"))
                        for b, c in cells.items()
                    },
                )
            )
    dyn_md, dyn_out = dynamic(backends)
    out += dyn_out
    ctl_md, ctl_out = optimal_control(backends)
    dyn_md = list(dyn_md) + list(ctl_md)
    out += ctl_out
    OUT_JSON.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    write_md(backends, data, tally, rows, blockers, starts, dyn_md, out)


def reference_point(compiled, ref):
    """The reference trajectory as a point of the transcription, or None when the transcription
    has values the reference does not give (interior collocation nodes, NODES > 2). With NODES = 2
    the only other unknowns are the derivative copies, ``$x[k.1] = (x_k - x_{k-1}) / h_k``."""
    names = compiled.variable_names
    time = compiled.time
    pos = {n: i for i, n in enumerate(names)}
    x = [None] * len(names)
    for name, ix in compiled.trajectory_variables:
        vals = ref["values"].get(name)
        if not isinstance(vals, list) or len(vals) != len(ix):
            return None
        for k, i in enumerate(ix):
            x[i] = float(vals[k])
        for k in range(1, len(ix)):
            d = pos.get(f"${name}[{k}.1]")
            if d is not None:
                x[d] = (vals[k] - vals[k - 1]) / (time[k] - time[k - 1])
    return None if any(v is None for v in x) else x


def compare_trajectories(compiled, r, ref):
    """Verdict for one IMODE 4 model: every variable at every time point within X_TOL."""
    import kkt_check

    rust_ok, ref_ok = bool(r["success"]), ref["status"] == "success"
    if not rust_ok and not ref_ok:
        return "both fail", {}
    if not rust_ok:
        return "rust fails, reference solves", {"rust_status": r["status"]}
    if not ref_ok:
        feasible = kkt_check.check(compiled, r["x"])["feasible"]
        return "rust solves, reference fails", {"rust_kkt": bool(feasible)}
    err, worst = 0.0, None
    for name, ix in compiled.trajectory_variables:
        vals = ref["values"].get(name)
        if not isinstance(vals, list) or len(vals) != len(ix):
            return "reference values missing", {"name": name}
        for k, i in enumerate(ix):
            e = abs(r["x"][i] - vals[k]) / (1 + abs(vals[k]))
            if e > err:
                err, worst = e, f"{name}[{k}]"
    detail = {"x_err": err, "worst": worst}
    if err <= X_TOL:
        return "match", detail
    xref = reference_point(compiled, ref)
    if xref is not None:
        detail["rust_violation"] = kkt_check.check(compiled, r["x"])["primal"]
        detail["ref_violation"] = kkt_check.check(compiled, xref)["primal"]
        if detail["rust_violation"] <= detail["ref_violation"]:
            return "rust more accurate", detail
    return "trajectories differ", detail


def dynamic(backends):
    """IMODE 4 section: the Rust collocation solve against frozen dynamic references."""
    data = {b: load(b, "imode4")[0] for b in backends}
    keys = sorted({k for b in backends for k in data[b]})
    if not keys:
        return [], []
    tally = {b: Counter() for b in backends}
    rows, out = [], []
    for k in keys:
        any_ref = next(data[b][k] for b in backends if k in data[b])
        compiled, r = rust_solve(any_ref["raw"])
        g = any_ref["raw"]["global_options"]
        info = f"{len(any_ref['raw'].get('time') or [])} pts, NODES {g.get('NODES', 2)}"
        rec = {"label": any_ref["label"], "file": any_ref["file"], "group": "imode4"}
        if compiled is None:
            rec["rust"] = {"blocked": r["blocked"]}
            for b in backends:
                if k in data[b]:
                    tally[b]["blocked by unsupported feature"] += 1
            rows.append((any_ref["label"], info, "blocked: " + ", ".join(r["blocked"]), {}, None))
            out.append(rec)
            continue
        rec["rust"] = {"status": r["status"], "iterations": r["iterations"]}
        cells = {}
        for b in backends:
            if k not in data[b]:
                continue
            verdict, det = compare_trajectories(compiled, r, data[b][k])
            tally[b][verdict] += 1
            cells[b] = (verdict, det)
            rec[b] = {
                "verdict": verdict,
                **det,
                "as_good_or_better": as_good_or_better(verdict, det),
            }
        rows.append((any_ref["label"], info, None, cells, r))
        out.append(rec)
    md = [
        "\n## Dynamic simulation (IMODE 4)\n",
        "Fixtures in `tests/fixtures/reference/<backend>/imode4/`. Rust transcribes the model by "
        "collocation (docs/numerical/collocation.md) and solves it with the same tolerance "
        "mapping; agreement means every variable at every time point is within "
        f"{X_TOL:g}·(1+|ref|). `x err` is the largest such relative difference. Where they "
        "differ and the transcription has no interior nodes (NODES = 2), the reference trajectory "
        "is placed in the same transcription and its equation violation compared with Rust's "
        "(`rust more accurate` when Rust's is no larger). `rust solves, reference fails` counts "
        "as better only when Rust's trajectory is feasible.\n",
        "| Verdict | " + " | ".join(backends) + " |",
        "|---|" + "---|" * len(backends),
    ]
    for v in sorted({v for b in backends for v in tally[b]}):
        md.append(f"| {v} | " + " | ".join(str(tally[b][v]) for b in backends) + " |")
    md.append("| **total** | " + " | ".join(str(sum(tally[b].values())) for b in backends) + " |")
    for b in backends:
        better = sum(1 for rec in out if rec.get(b, {}).get("as_good_or_better"))
        md.append(
            f"\n**Against `{b}` IMODE 4 references:** {tally[b]['match']}/{sum(tally[b].values())} "
            f"agree; **{better}/{sum(tally[b].values())} are as good or better**."
        )
    md += [
        "",
        "| Model | Grid | Rust status (iterations) | "
        + " | ".join(f"{b} verdict | {b} x err" for b in backends)
        + " |",
        "|---|---|---|" + "---|---|" * len(backends),
    ]
    for label, info, blocked, cells, r in rows:
        if blocked:
            md.append(f"| {label} | {info} | {blocked} |" + " | |" * len(backends))
            continue
        parts = []
        for b in backends:
            v, det = cells.get(b, ("", {}))
            xe = det.get("x_err")
            err = "" if xe is None else "%.1e (%s)" % (xe, det.get("worst"))
            if "ref_violation" in det:
                err += "; violation rust %.1e, ref %.1e" % (
                    det["rust_violation"],
                    det["ref_violation"],
                )
            parts.append(f"{v} | {err}")
        md.append(
            f"| {label} | {info} | {r['status']} ({r['iterations']}) | " + " | ".join(parts) + " |"
        )
    for b in backends:
        print(b, "imode4", dict(tally[b]), file=sys.stderr)
    return md, out


def compare_control(compiled, r, ref):
    """Verdict for one IMODE 6 model: the objective (A-13 rule) and every variable and decision
    at every time point."""
    import kkt_check

    rust_ok, ref_ok = bool(r["success"]), ref["status"] == "success"
    if not rust_ok and not ref_ok:
        return "both fail", {}
    if not rust_ok:
        return "rust fails, reference solves", {"rust_status": r["status"]}
    feasible = bool(kkt_check.check(compiled, r["x"])["feasible"])
    if not ref_ok:
        return "rust solves, reference fails", {"rust_kkt": feasible}
    f, fref = float(r["objective"]), float(ref["objective"])
    obj_err = abs(f - fref) / (1 + abs(fref))
    err, worst = 0.0, None
    for name, ix in list(compiled.trajectory_variables) + list(compiled.trajectory_decisions):
        vals = ref["values"].get(name)
        if not isinstance(vals, list) or len(vals) != len(ix):
            continue
        for k, i in enumerate(ix):
            e = abs(r["x"][i] - vals[k]) / (1 + abs(vals[k]))
            if e > err:
                err, worst = e, f"{name}[{k}]"
    detail = {"obj_err": obj_err, "x_err": err, "worst": worst, "f_rust": f, "f_ref": fref}
    detail["rust_kkt"] = feasible
    if not feasible:
        return "rust point infeasible", detail
    if obj_err <= OBJ_TOL:
        return ("match" if err <= X_TOL else "same objective, other point"), detail
    return ("rust objective lower" if f < fref else "reference objective lower"), detail


def optimal_control(backends):
    """IMODE 6 section: dynamic optimization against frozen references."""
    data = {b: load(b, "imode6")[0] for b in backends}
    keys = sorted({k for b in backends for k in data[b] if data[b][k].get("raw")})
    if not keys:
        return [], []
    tally = {b: Counter() for b in backends}
    rows, out = [], []
    for k in keys:
        any_ref = next(data[b][k] for b in backends if k in data[b])
        compiled, r = rust_solve(any_ref["raw"])
        g = any_ref["raw"]["global_options"]
        info = (
            f"{len(any_ref['raw'].get('time') or [])} pts, NODES {g.get('NODES', 2)}, "
            f"CV_TYPE {g.get('CV_TYPE', 1)}"
        )
        rec = {"label": any_ref["label"], "file": any_ref["file"], "group": "imode6"}
        if compiled is None:
            rec["rust"] = {"blocked": r["blocked"]}
            for b in backends:
                if k in data[b]:
                    tally[b]["blocked by unsupported feature"] += 1
            rows.append((any_ref["label"], info, "blocked: " + ", ".join(r["blocked"]), {}, None))
            out.append(rec)
            continue
        rec["rust"] = {"status": r["status"], "objective": r["objective"]}
        rec["rust"]["iterations"] = r["iterations"]
        cells = {}
        for b in backends:
            if k not in data[b]:
                continue
            verdict, det = compare_control(compiled, r, data[b][k])
            tally[b][verdict] += 1
            cells[b] = (verdict, det)
            good = as_good_or_better(verdict, det) or (
                verdict == "rust objective lower" and det.get("rust_kkt")
            )
            rec[b] = {"verdict": verdict, **det, "as_good_or_better": bool(good)}
        rows.append((any_ref["label"], info, None, cells, r))
        out.append(rec)
    md = [
        "\n## Dynamic optimization (IMODE 6)\n",
        "Fixtures in `tests/fixtures/reference/<backend>/imode6/`. Rust transcribes the model by "
        "collocation with the MPC objective terms of contracts A-18 "
        "(docs/numerical/mpc-option-semantics.md part 3). `match`: objective within "
        f"{OBJ_TOL:g}·(1+|f_ref|) and every variable and MV/FV at every time point within "
        f"{X_TOL:g}·(1+|ref|); `same objective, other point`: only the objective agrees (singular "
        "or bang-bang controls are not unique); `rust objective lower` counts as better when "
        "Rust's trajectory is feasible.\n",
        "| Verdict | " + " | ".join(backends) + " |",
        "|---|" + "---|" * len(backends),
    ]
    for v in sorted({v for b in backends for v in tally[b]}):
        md.append(f"| {v} | " + " | ".join(str(tally[b][v]) for b in backends) + " |")
    md.append("| **total** | " + " | ".join(str(sum(tally[b].values())) for b in backends) + " |")
    for b in backends:
        agree = tally[b]["match"] + tally[b]["same objective, other point"]
        better = sum(1 for rec in out if rec.get(b, {}).get("as_good_or_better"))
        n = sum(tally[b].values())
        md.append(
            f"\n**Against `{b}` IMODE 6 references:** {agree}/{n} agree; "
            f"**{better}/{n} are as good or better**."
        )
    md += [
        "",
        "| Model | Grid | Rust status (iterations) | Rust objective | "
        + " | ".join(f"{b} verdict | {b} objective | {b} x err" for b in backends)
        + " |",
        "|---|---|---|---|" + "---|---|---|" * len(backends),
    ]
    for label, info, blocked, cells, r in rows:
        if blocked:
            md.append(f"| {label} | {info} | {blocked} | |" + " | | |" * len(backends))
            continue
        parts = []
        for b in backends:
            v, det = cells.get(b, ("", {}))
            fr = det.get("f_ref")
            xe = det.get("x_err")
            parts.append(
                "%s | %s | %s"
                % (
                    v,
                    "" if fr is None else _fmt(fr),
                    "" if xe is None else "%.1e (%s)" % (xe, det.get("worst")),
                )
            )
        md.append(
            f"| {label} | {info} | {r['status']} ({r['iterations']}) | {_fmt(r['objective'])} | "
            + " | ".join(parts)
            + " |"
        )
    for b in backends:
        print(b, "imode6", dict(tally[b]), file=sys.stderr)
    return md, out


def _best(results):
    ok = [(f, x) for good, f, x in results if good and f is not None]
    return min(ok, key=lambda t: t[0]) if ok else (None, None), len(ok)


def multistart_md(backends, starts):
    """Compare the selected (lowest successful) solution over models solved from many starts."""
    groups = [(k, v) for k, v in sorted(starts.items()) if len(v) > 1]
    if not groups:
        return []
    md = [
        "\n## Multistart selection\n",
        "Corpus models that solve the same problem from several starting points (everything in "
        "the raw model equal except the variables' initial values). A multistart script keeps "
        "the lowest objective among successful solves, so this compares that selection rather "
        "than each start. Agreement uses the same tolerances as above.\n",
        "| File | Starts | Rust solved | Rust best | "
        + " | ".join(f"{b} solved | {b} best | {b} verdict" for b in backends)
        + " |",
        "|---|---|---|---|" + "---|---|---|" * len(backends),
    ]
    for key, items in groups:
        (fr, xr), nr = _best([it[0] for it in items])
        cells = []
        for b in backends:
            (fb, xb), nb = _best([it[1][b] for it in items if b in it[1]])
            if fr is None or fb is None:
                verdict = "no successful solve" if fb is None else "rust has none"
            elif abs(fr - fb) <= OBJ_TOL * (1 + abs(fb)):
                same_x = all(
                    abs(xr[n] - xb[n]) / (1 + abs(xb[n])) <= X_TOL
                    for n in xr
                    if isinstance(xb.get(n), (int, float))
                )
                verdict = "same selection" if same_x else "same objective, other point"
            else:
                verdict = "rust lower" if fr < fb else "reference lower"
            cells.append(f"{nb} | {_fmt(fb)} | {verdict}")
        md.append(
            f"| {key.split('|', 1)[0]} | {len(items)} | {nr} | {_fmt(fr)} | "
            + " | ".join(cells)
            + " |"
        )
    return md


def _fmt(v):
    return "" if v is None else f"{v:.6g}"


def write_md(backends, data, tally, rows, blockers, starts, dyn_md=(), out_records=()):
    md = [
        "# Rust vs APMonitor reference agreement (P2-R)\n",
        "Generated by `python -I tools/reference/compare_rust.py`. Do not edit by hand.\n",
        "References are frozen fixtures from the separately labelled reference environment "
        "(`tools/reference/run_reference.py`, ADR-0011); APMonitor did not run to make this page. "
        f"Agreement: objective within {OBJ_TOL:g}·(1+|f_ref|) and every decision variable "
        f"within {X_TOL:g}·(1+|x_ref|) (contracts A-13). Where they differ, both points are "
        "checked independently for feasibility and stationarity (`tools/corpus/kkt_check.py`).\n",
        "## Reference environments\n",
        "| Backend | Platform | GEKKO | APM version | Solvers (linear solver) | Date |",
        "|---|---|---|---|---|---|",
    ]
    for b in backends:
        models, h = data[b]
        solvers = Counter(
            f"{e.get('solver')} ({e.get('linear_solver') or '-'})" for e in models.values()
        )
        apm = sorted({str(e.get("apm_version")) for e in models.values()})
        md.append(
            f"| {b} | {h['platform']} | {h['gekko_version']} | {', '.join(apm)} | "
            + ", ".join(f"{k}: {v}" for k, v in sorted(solvers.items()))
            + f" | {h['date']} |"
        )
    for group in ("corpus", "tests"):
        md += [f"\n## Summary: {group}\n"]
        verdicts = sorted({v for b in backends for v in tally[b][group]})
        md.append("| Verdict | " + " | ".join(backends) + " |")
        md.append("|---|" + "---|" * len(backends))
        for v in verdicts:
            md.append(f"| {v} | " + " | ".join(str(tally[b][group][v]) for b in backends) + " |")
        md.append(
            "| **total** | "
            + " | ".join(str(sum(tally[b][group].values())) for b in backends)
            + " |"
        )
        if group == "corpus":
            for b in backends:
                t = tally[b]["corpus"]
                n = sum(t.values())
                ok = t["match"] + t["same objective, other point"]
                better = sum(
                    1
                    for rec in out_records
                    if rec["group"] == "corpus" and rec.get(b, {}).get("as_good_or_better")
                )
                if n:
                    md.append(
                        f"\n**Against `{b}` references:** {ok}/{n} ({100 * ok / n:.0f}%) of "
                        f"in-scope corpus models agree; **{better}/{n} ({100 * better / n:.0f}%) "
                        "are as good or better** (agreement, or a KKT-verified Rust answer at "
                        "least as good as APMonitor's; roadmap §6)."
                    )
    md += multistart_md(backends, starts)
    md += list(dyn_md)
    if blockers:
        md += ["\n## Corpus models blocked in Rust\n", "| Feature | Models |", "|---|---|"]
        md += [f"| `{k}` | {v} |" for k, v in sorted(blockers.items(), key=lambda kv: -kv[1])]
    md += [
        "\n## Per model\n",
        "| Group | Model | "
        + " | ".join(f"{b} verdict | {b} f_ref | {b} solver" for b in backends)
        + " | f_rust | obj err | x err |",
        "|---|---|" + "---|---|---|" * len(backends) + "---|---|---|",
    ]
    for group, label, blocked, cells in sorted(rows, key=lambda t: (t[0] != "corpus", t[1])):
        if blocked:
            md.append(f"| {group} | {label} | {blocked} |" + " |" * (3 * len(backends) + 2))
            continue
        parts, fr, oe, xe = [], None, None, None
        for b in backends:
            if b not in cells:
                parts.append(" | | ")
                continue
            v, det, ref = cells[b]
            parts.append(f"{v} | {_fmt(ref.get('objective'))} | {ref.get('solver') or ''}")
            fr = det.get("f_rust", fr)
            oe = det.get("obj_err", oe)
            xe = det.get("x_err", xe)
        md.append(
            f"| {group} | {label} | "
            + " | ".join(parts)
            + f" | {_fmt(fr)} | {'' if oe is None else f'{oe:.1e}'} | "
            + f"{'' if xe is None else f'{xe:.1e}'} |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    for b in backends:
        for group in ("corpus", "tests"):
            print(b, group, dict(tally[b][group]), file=sys.stderr)


if __name__ == "__main__":
    main()
