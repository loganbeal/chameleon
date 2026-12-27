"""Run the upstream GEKKO examples in the sandbox and build the P1-4a corpus.

Usage (development only)::

    git clone --depth 1 --branch v1.3.3 https://github.com/BYU-PRISM/gekko /path/to/gekko
    python -I tools/corpus/run_examples.py /path/to/gekko

Each file runs in its own throw-away directory through ``harness.py`` with a CPU limit, a
memory limit, a wall-clock timeout and, where ``unshare`` is available (Linux), inside a new
network namespace with no interfaces (so even an unpatched socket cannot reach anything).
On Windows (no ``resource``/``unshare``) only the timeout and the harness's in-process blocks
apply. External solvers are never run: ``GEKKO.solve`` routes to the Rust backend inside the harness.

Writes ``tests/corpus/gekko-upstream.json`` (expression strings and evaluation-ready raw models),
``docs/compatibility/corpus-execution.md`` and, from Phase 3 on, the drop-in measurement
(roadmap §6): ``tests/corpus/gekko-upstream-solve.json`` (every IMODE 1/3 model the Rust path
compiles, with its recorded outcome) and ``docs/compatibility/drop-in.md``.
"""

from __future__ import annotations

import json
import pathlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
HARNESS = pathlib.Path(__file__).resolve().parent / "harness.py"
OUT_JSON = ROOT / "tests" / "corpus" / "gekko-upstream.json"
OUT_MD = ROOT / "docs" / "compatibility" / "corpus-execution.md"
OUT_SOLVE_JSON = ROOT / "tests" / "corpus" / "gekko-upstream-solve.json"
OUT_DROPIN_MD = ROOT / "docs" / "compatibility" / "drop-in.md"
SUPPORTED_IMODES = (1, 3)
TIMEOUT_S = 120
MAX_RAW_BYTES = 150_000
# Diagnostics that do not stop compile + evaluate once the user sets remote=False.
EVAL_OK = {"model.remote_true", "model.solver_options"}


def _limits():
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def _sandbox_env(tmp):
    env = {"PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg", "HOME": tmp}
    if os.name == "nt":
        env = {
            "PATH": os.path.dirname(sys.executable),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "MPLBACKEND": "Agg",
            "USERPROFILE": tmp,
            "TEMP": tmp,
            "TMP": tmp,
        }
    return env


def files(repo):
    for pat in ("examples/*.py", "e2e/*.py", "examples/*.ipynb", "docs/*.ipynb"):
        for p in sorted(repo.glob(pat)):
            if p.name != "run_tests.py":
                yield p


def run_one(path, repo):
    with tempfile.TemporaryDirectory(prefix="gk-corpus-") as tmp:
        work = pathlib.Path(tmp) / "work"
        shutil.copytree(path.parent, work)
        out = pathlib.Path(tmp) / "out.json"
        cmd = [sys.executable, "-I", str(HARNESS), str(work / path.name), str(out)]
        if shutil.which("unshare"):
            cmd = ["unshare", "-rn", *cmd]
        try:
            subprocess.run(
                cmd,
                cwd=work,
                timeout=TIMEOUT_S + 30,
                capture_output=True,
                preexec_fn=_limits if os.name == "posix" else None,
                check=False,
                env=_sandbox_env(tmp),
            )
        except subprocess.TimeoutExpired:
            return {
                "file": path.relative_to(repo).as_posix(),
                "timeout": True,
                "solves": [],
                "blocked": [],
                "errors": [],
            }
        if not out.exists():
            return {
                "file": path.relative_to(repo).as_posix(),
                "crashed": True,
                "solves": [],
                "blocked": [],
                "errors": [],
            }
        res = json.loads(out.read_text(encoding="utf-8"))
        res["file"] = path.relative_to(repo).as_posix()
        return res


def main(repo):
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    results = []
    for p in files(repo):
        r = run_one(p, repo)
        print(
            f"{r['file']}: {len(r['solves'])} solves, {len(r['errors'])} errors"
            f"{' TIMEOUT' if r.get('timeout') else ''}{' CRASH' if r.get('crashed') else ''}",
            file=sys.stderr,
        )
        results.append(r)

    exprs: dict[tuple[str, str], set] = {}
    models = []
    blockers, imodes = Counter(), Counter()
    rows = []
    solve_rows = []
    n_models = n_eval = 0
    for r in results:
        for s in r["solves"]:
            raw = s.get("raw")
            if raw is None:
                continue
            for e in raw["equations"]:
                exprs.setdefault((e, "equation"), set()).add(r["file"])
            for i in raw["intermediates"]:
                exprs.setdefault((i["expr"], "expression"), set()).add(r["file"])
            for o in raw["objectives"]:
                exprs.setdefault((o, "objective"), set()).add(r["file"])
            if s["call"] != 1:
                continue
            n_models += 1
            imode = raw["global_options"].get("IMODE", 1)
            imodes[str(imode)] += 1
            feats = sorted({d["feature"] or d["kind"] for d in s["check_evaluate"]})
            for f in feats:
                blockers[f] += 1
            ready = set(feats) <= EVAL_OK
            if ready:
                n_eval += 1
                raw = dict(raw, remote=False, solver_options=[])
                if len(json.dumps(raw)) <= MAX_RAW_BYTES:
                    models.append({"file": r["file"], "raw": raw})
            rows.append((r["file"], imode, feats))
            solve_rows.append((r["file"], imode, s))

    models.sort(key=lambda mdl: (mdl["file"], json.dumps(mdl["raw"], sort_keys=True)))
    rows.sort(key=lambda r: (r[0], str(r[1]), r[2]))
    corpus = {
        "source": f"https://github.com/BYU-PRISM/gekko (MIT) commit {commit}",
        "generated_by": "python -I tools/corpus/run_examples.py <clone>",
        "expressions": [
            {"text": t, "kind": k, "files": sorted(fs)} for (t, k), fs in sorted(exprs.items())
        ],
        "models": models,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(corpus, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    blocked = Counter(b for r in results for b in r["blocked"])
    errs = Counter(
        (r["errors"][0]["error"].split(":")[0] if r["errors"] else None) for r in results
    )
    md = [
        "# Corpus execution run (P1-4a, extended in Phase 3)\n",
        "Generated by `python -I tools/corpus/run_examples.py <clone>`. Do not edit by hand.\n",
        f"- Source: https://github.com/BYU-PRISM/gekko (MIT), commit `{commit}`",
        "- Sandbox: `GEKKO.solve` replaced by `gekko_rust.inspect` + `check` (and, for IMODE "
        "1/3, a Rust solve: see `drop-in.md`); RNGs seeded; sockets, DNS, "
        "subprocesses raise; each file runs in a fresh "
        "directory under a CPU/memory limit and an empty network namespace.\n",
        "## Totals\n",
        "| Item | Count |\n|---|---|",
        f"| Files run | {len(results)} |",
        f"| Files reaching at least one `solve()` | {sum(1 for r in results if r['solves'])} |",
        f"| Timeouts / crashes | {sum(1 for r in results if r.get('timeout'))} / "
        f"{sum(1 for r in results if r.get('crashed'))} |",
        f"| Models (first solve of each model object) | {n_models} |",
        f"| Evaluation-ready (no blocker except `remote`/`solver_options`) | {n_eval} |",
        f"| Evaluation-ready models stored for the corpus test | {len(models)} |",
        f"| Distinct expression strings | {len(exprs)} |",
        "\n## IMODE mix\n",
        "| IMODE | Models |\n|---|---|",
        *[f"| {k} | {v} |" for k, v in sorted(imodes.items(), key=lambda kv: -kv[1])],
        "\n## Blockers reported by `gekko_rust.check(m)` (models)\n",
        "| Feature | Models |\n|---|---|",
        *[f"| `{k}` | {v} |" for k, v in sorted(blockers.items(), key=lambda kv: (-kv[1], kv[0]))],
        "\n## Blocked sandbox escapes (attempts, all refused)\n",
        "| Call | Count |\n|---|---|",
        *([f"| `{k}` | {v} |" for k, v in sorted(blocked.items())] or ["| (none) | 0 |"]),
        "\n## First script error by type (files)\n",
        "Errors after the replaced `solve()` are expected: scripts read results that were never "
        "computed.\n",
        "| Error | Files |\n|---|---|",
        *[f"| {k or '(none)'} | {v} |" for k, v in sorted(errs.items(), key=lambda kv: -kv[1])],
        "\n## Per model\n",
        "| File | IMODE | Blockers |\n|---|---|---|",
        *[f"| {f} | {i} | {', '.join(b) or '(none)'} |" for f, i, b in rows],
    ]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    drop_in(solve_rows, commit)
    print(
        f"{len(results)} files, {n_models} models, {n_eval} evaluation-ready, "
        f"{len(exprs)} expressions",
        file=sys.stderr,
    )


def drop_in(solve_rows, commit):
    """Drop-in rate for IMODE 1/3 (roadmap §6), verified by an independent KKT check."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # python -I drops it
    import gekko_rust
    import kkt_check

    setup_only = {"model.remote_true", "model.solver_options"}
    in_scope = [(f, i, s) for f, i, s in solve_rows if int(i) in SUPPORTED_IMODES]
    # Threaded examples finish in a different order on each run: sort for reproducible output.
    in_scope.sort(key=lambda t: (t[0], json.dumps(t[2].get("raw"), sort_keys=True)))
    out, table, blockers = [], [], Counter()
    outcome = Counter()
    strict_ok = 0
    for f, imode, s in in_scope:
        rs = s.get("rust_solve") or {"compiled": False, "error": s.get("harness_error")}
        setup = sorted({d["feature"] for d in s.get("check_solve", [])} & setup_only)
        if not rs.get("compiled"):
            feats = rs.get("blockers") or [rs.get("error") or "unknown"]
            for b in feats:
                blockers[b] += 1
            key = "blocked"
            note = ", ".join(f"`{b}`" for b in feats)
        elif rs.get("error"):
            key, note = "error", rs["error"]
        elif not rs["success"]:
            key, note = "not converged", f"{rs['status']}: {rs['message']}"
        else:
            raw = dict(s["raw"], remote=False, solver_options=[])
            compiled = gekko_rust._native.compile_raw(raw, "solve")
            k = kkt_check.check(compiled, rs["x"])
            if k["feasible"] and k["stationary"]:
                key = "verified"
                strict_ok += not setup
            else:
                key = "converged, KKT check failed"
            note = f"primal {k['primal']:.1e}, stationarity {k['stationarity']:.1e}"
        outcome[key] += 1
        if rs.get("compiled"):
            out.append(
                {
                    "file": f,
                    "raw": dict(s["raw"], remote=False, solver_options=[]),
                    "status": rs.get("status"),
                    "objective": rs.get("objective"),
                    "iterations": rs.get("iterations"),
                    "outcome": key,
                }
            )
        extra = f" (setup: {', '.join(setup)})" if setup else ""
        table.append(f"| {f} | {imode} | {key}{extra} | {note} |")
    n = len(in_scope)
    ok = outcome["verified"]
    OUT_SOLVE_JSON.write_text(
        json.dumps(
            {
                "source": f"https://github.com/BYU-PRISM/gekko (MIT) commit {commit}",
                "generated_by": "python -I tools/corpus/run_examples.py <clone>",
                "models": out,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    def pct(a):
        return f"{100 * a / n:.0f}%" if n else "n/a"

    # Every mode: the same outcomes for the first solve of each model, KKT-checked where the
    # Rust model is the whole-horizon NLP (IMODE 1-6; IMODE 7-9 integrate or shoot).
    by_mode: dict[int, Counter] = {}
    other_rows: list[str] = []
    blockers_all = Counter()
    for f, imode, s in sorted(solve_rows, key=lambda t: (t[0], str(t[1]))):
        im = int(imode)
        rs = s.get("rust_solve") or {"compiled": False, "error": s.get("harness_error")}
        detail = ""
        if not rs.get("compiled"):
            key = "blocked"
            for b in rs.get("blockers") or [rs.get("error") or "unknown"]:
                blockers_all[(b, im)] += 1
            detail = ", ".join(rs.get("blockers") or [rs.get("error") or "unknown"])
        elif rs.get("error"):
            key, detail = "error", rs["error"]
        elif not rs["success"]:
            key, detail = "not converged", f"{rs['status']}: {rs['message']}"
        elif im >= 7:
            key = "converged (not KKT-checked)"
        else:
            raw = dict(s["raw"], remote=False, solver_options=[])
            compiled = gekko_rust._native.compile_raw(raw, "solve")
            k = kkt_check.check(compiled, rs["x"])
            key = "verified" if k["feasible"] and k["stationary"] else "converged, KKT check failed"
            detail = f"primal {k['primal']:.1e}, stationarity {k['stationarity']:.1e}"
        by_mode.setdefault(im, Counter())[key] += 1
        if im not in SUPPORTED_IMODES and key != "verified":
            other_rows.append(f"| {f} | {im} | {key} | {detail[:200]} |")
    cols = [
        "verified",
        "converged (not KKT-checked)",
        "converged, KKT check failed",
        "not converged",
        "error",
        "blocked",
    ]
    mode_rows = [
        f"| {im} | {sum(c.values())} | " + " | ".join(str(c.get(k, 0)) for k in cols) + " |"
        for im, c in sorted(by_mode.items())
    ]
    tot = Counter()
    for c in by_mode.values():
        tot.update(c)
    mode_rows.append(
        f"| **all** | **{sum(tot.values())}** | "
        + " | ".join(f"**{tot.get(k, 0)}**" for k in cols)
        + " |"
    )
    blocker_rows = {}
    for (b, im), v in blockers_all.items():
        blocker_rows.setdefault(b, Counter())[im] += v

    md = [
        "# Drop-in rate, IMODE 1 and 3 (roadmap §6)\n",
        "Generated by `python -I tools/corpus/run_examples.py <clone>`. Do not edit by hand.\n",
        f"- Corpus: upstream GEKKO examples, commit `{commit}`, run in the P1-4a sandbox "
        "(solved in-process in Rust).",
        "- A model counts as a drop-in success only if the Rust solve converged **and** an "
        "independent check passed: feasibility from `evaluate_constraints` and bounds "
        f"(≤ {kkt_check.FEAS_TOL:g} relative), and first-order stationarity with finite-"
        "difference derivatives and multipliers re-fitted by sign-constrained least squares "
        f"(≤ {kkt_check.STAT_TOL:g} relative). See `tools/corpus/kkt_check.py`.",
        "- This verifies a KKT point independently: for nonconvex "
        "models any verified local optimum counts here.",
        "- *Setup* marks scripts that also need `GEKKO(remote=False)` or have APOPT/IPOPT "
        "option strings; they are solved with those stripped and are excluded from the strict "
        "rate.\n",
        "## Result\n",
        "| Measure | Models | Share of in-scope |\n|---|---|---|",
        f"| In scope (IMODE 1 or 3) | {n} | |",
        f"| **Drop-in (verified), setup stripped** | **{ok}** | **{pct(ok)}** |",
        f"| Drop-in, strict (no setup changes needed) | {strict_ok} | {pct(strict_ok)} |",
        *[f"| {k} | {v} | {pct(v)} |" for k, v in sorted(outcome.items()) if k != "verified"],
        "\n## Blocked by unsupported feature (in-scope models)\n",
        "| Feature | Models |\n|---|---|",
        *(
            [
                f"| `{k}` | {v} |"
                for k, v in sorted(blockers.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            or ["| (none) | 0 |"]
        ),
        "\n## All modes (first solve of each model)\n",
        "Same rules; IMODE 2 and 4-6 are checked on the whole-horizon NLP the Rust path solves, "
        "IMODE 7-9 (integration and shooting) only report convergence.\n",
        "| IMODE | Models | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
        *mode_rows,
        "\n### Blocked, all modes\n",
        "| Feature | Models | IMODEs |\n|---|---|---|",
        *(
            [
                f"| `{b}` | {sum(c.values())} | "
                + ", ".join(f"{im} ({v})" for im, v in sorted(c.items()))
                + " |"
                for b, c in sorted(
                    blocker_rows.items(), key=lambda kv: (-sum(kv[1].values()), kv[0])
                )
            ]
            or ["| (none) | 0 | |"]
        ),
        "\n### Not verified, other modes\n",
        "| File | IMODE | Outcome | Detail |\n|---|---|---|---|",
        *(other_rows or ["| (none) | | | |"]),
        "\n## Per model\n",
        "| File | IMODE | Outcome | Detail |\n|---|---|---|---|",
        *table,
    ]
    OUT_DROPIN_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"drop-in: {ok}/{n} verified ({strict_ok} strict)", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(pathlib.Path(sys.argv[1]).resolve())
