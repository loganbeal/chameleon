"""Static corpus scan (roadmap P0-16, static variant).

Reads public GEKKO example scripts and notebooks WITHOUT executing them (Python ``ast`` only),
and records which GEKKO features each model uses. Feature ids follow
``docs/compatibility/manifest.toml``; a model is "blocked" by every feature whose manifest status
is not ``supported``/``supported-limited``.

Why static: running third-party scripts would need a sandbox that isolates execution;
a static scan needs no execution at all. Limits: expression strings are not produced
(P1-4a needs a reviewed execution sandbox), and features reached through helper functions or
dynamic attribute access are missed (counts are lower bounds).

Usage::

    git clone --depth 1 --branch v1.3.3 https://github.com/BYU-PRISM/gekko /path/to/gekko
    python -I tools/corpus/scan_static.py /path/to/gekko > docs/compatibility/corpus-report.md
"""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys
from collections import Counter

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "compatibility" / "manifest.toml"

ENTITY = {
    "Var": "entity.var",
    "Param": "entity.param",
    "Const": "entity.const",
    "FV": "entity.fv",
    "MV": "entity.mv",
    "SV": "entity.sv",
    "CV": "entity.cv",
    "Intermediate": "entity.intermediate",
    "Array": "entity.array",
}
METHOD = {
    "Equation": "eq.equation",
    "Equations": "eq.equations",
    "Obj": "obj.minimize",
    "Minimize": "obj.minimize",
    "Maximize": "obj.maximize",
    "Raw": "model.raw",
    "Connection": "conn.alias",
    "sum": "obj.sum",
    "vsum": "obj.vsum",
    "integral": "obj.integral",
    "periodic": "obj.periodic",
    "abs2": "obj.abs2",
    "max2": "obj.max2_min2",
    "min2": "obj.max2_min2",
    "sign2": "obj.sign2_if2",
    "if2": "obj.sign2_if2",
    "abs3": "obj.abs3_max3_min3_sign3_if3",
    "max3": "obj.abs3_max3_min3_sign3_if3",
    "min3": "obj.abs3_max3_min3_sign3_if3",
    "sign3": "obj.abs3_max3_min3_sign3_if3",
    "if3": "obj.abs3_max3_min3_sign3_if3",
    "pwl": "obj.pwl",
    "cspline": "obj.cspline",
    "bspline": "obj.bspline",
    "axb": "obj.axb",
    "qobj": "obj.qobj",
    "state_space": "obj.state_space",
    "arx": "obj.arx",
    "sos1": "obj.sos1",
    "sysid": "obj.sysid",
    "abs": "fn.abs",
    "exp": "fn.exp",
    "log": "fn.log",
    "log10": "fn.log10",
    "sqrt": "fn.sqrt",
    "sin": "fn.sin",
    "cos": "fn.cos",
    "tan": "fn.tan",
    "asin": "fn.asin",
    "acos": "fn.acos",
    "atan": "fn.atan",
    "sinh": "fn.sinh",
    "cosh": "fn.cosh",
    "tanh": "fn.tanh",
    "erf": "fn.erf",
    "erfc": "fn.erfc",
    "sigmoid": "fn.sigmd",
    "acosh": "fn.acosh_asinh_atanh",
    "asinh": "fn.acosh_asinh_atanh",
    "atanh": "fn.acosh_asinh_atanh",
    "fix": "conn.fixed_value",
    "fix_initial": "conn.fix_initial",
    "fix_final": "conn.fix_final",
    "free": "conn.free",
    "free_initial": "conn.free",
    "free_final": "conn.free",
}
# Modules/classes whose use from a model indicates the ML or chemical libraries.
IMPORTS = {"gekko.ML": "obj.ml", "gekko.brain": "obj.ml", "gekko.chemical": "model.compounds"}


def sources(repo: pathlib.Path):
    """Yield (relative name, code) for each scanned file. Notebook magics are dropped."""
    for path in sorted(list(repo.glob("examples/*.py")) + list(repo.glob("e2e/*.py"))):
        if path.name == "run_tests.py":
            continue
        yield str(path.relative_to(repo)), path.read_text(encoding="utf-8", errors="replace")
    for path in sorted(list(repo.glob("examples/*.ipynb")) + list(repo.glob("docs/*.ipynb"))):
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))]
            cells.append("\n".join(lines))
        yield str(path.relative_to(repo)), cells


class Model:
    def __init__(self, name: str, line: int, remote: bool):
        self.name, self.line = name, line
        self.features: set[str] = set()
        self.imode: object = None
        self.solves = 0
        if remote:
            self.features.add("model.remote_true")


def _const(node):
    return node.value if isinstance(node, ast.Constant) else None


def _base_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def scan_tree(
    tree: ast.AST,
    models: list[Model],
    by_name: dict[str, Model],
    imports: set,
    kinds: dict[str, tuple[str, Model]],
):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else None
            names = [a.name for a in node.names]
            for full in ([mod] if mod else []) + [f"{mod}.{n}" if mod else n for n in names]:
                for k, feat in IMPORTS.items():
                    if full and full.startswith(k):
                        imports.add(feat)
    # Statement order matters for model names, so walk assignments in source order.
    for node in sorted(
        (n for n in ast.walk(tree) if hasattr(n, "lineno")), key=lambda n: (n.lineno, n.col_offset)
    ):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            f = node.value.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if fname == "GEKKO":
                remote = False  # GEKKO 1.3.3: def __init__(self, remote=False, ...)
                for kw in node.value.keywords:
                    if kw.arg == "remote":
                        c = _const(kw.value)
                        remote = bool(c) if c is not None else True  # unknown: assume remote
                if node.value.args and _const(node.value.args[0]) is not None:
                    remote = bool(_const(node.value.args[0]))
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        m = Model(t.id, node.lineno, remote)
                        models.append(m)
                        by_name[t.id] = m
            elif fname in ENTITY and isinstance(f, ast.Attribute):
                owner = by_name.get(_base_name(f.value))
                for t in node.targets:
                    if isinstance(t, ast.Name) and owner is not None:
                        kinds[t.id] = (fname, owner)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                # m.options.IMODE = n ; m.solver_options = [...] ; x.STATUS = 1 ; m.time = ...
                if isinstance(t, ast.Attribute):
                    m = by_name.get(_base_name(t))
                    if t.attr == "IMODE" and m is not None:
                        m.imode = _const(node.value)
                    elif t.attr == "solver_options" and m is not None:
                        m.features.add("model.solver_options")
                    elif t.attr == "STATUS" and _const(node.value) == 1:
                        # Only an FV with STATUS=1 is a decision FV; MV/CV STATUS is already
                        # covered by entity.mv / entity.cv.
                        kind = kinds.get(_base_name(t))
                        if kind and kind[0] == "FV":
                            kind[1].features.add("fv.status")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            m = (
                by_name.get(_base_name(node.func.value))
                if isinstance(node.func.value, (ast.Name, ast.Attribute))
                else None
            )
            if attr == "dt" and models:
                (m or models[-1]).features.add("expr.derivative")
            if m is None:
                continue
            if attr == "solve":
                m.solves += 1
            elif attr in ENTITY:
                m.features.add(ENTITY[attr])
                if attr == "Array" and node.args:
                    a0 = node.args[0]
                    inner = a0.attr if isinstance(a0, ast.Attribute) else None
                    if inner in ENTITY:
                        m.features.add(ENTITY[inner])
                for kw in node.keywords:
                    if kw.arg == "integer" and _const(kw.value):
                        m.features.add("entity.integer")
                    if kw.arg in ("lb", "ub"):
                        m.features.add("entity.bounds")
            elif attr in METHOD:
                m.features.add(METHOD[attr])


def scan(repo: pathlib.Path):
    rows = []
    for rel, code in sources(repo):
        chunks = code if isinstance(code, list) else [code]
        models: list[Model] = []
        by_name: dict[str, Model] = {}
        kinds: dict[str, tuple[str, Model]] = {}
        errors = 0
        for chunk in chunks:
            try:
                tree = ast.parse(chunk)
            except SyntaxError:
                errors += 1
                continue
            # Library imports (ML, chemical) count only for models created in the same chunk.
            imports: set[str] = set()
            first = len(models)
            scan_tree(tree, models, by_name, imports, kinds)
            for m in models[first:]:
                m.features |= imports
        for m in models:
            if m.imode is None:
                m.imode = 3  # GEKKO 1.3.3 default (m.options.IMODE == 3)
            m.features.add(f"imode.{m.imode}")
            if sum(1 for f in m.features if f.startswith("obj.m")) > 1:
                m.features.add("obj.multiple")
        rows.append((rel, models, errors))
    return rows


# Blockers that do not prevent Phase 1 compile + evaluate (remote must be switched off by the user).
EVAL_IGNORED = ("model.remote_true", "model.solver_options", "imode.1", "imode.3", "entity.bounds")


def manifest_status():
    with MANIFEST.open("rb") as f:
        data = tomllib.load(f)
    return {f["id"]: f["status"] for f in data["feature"]}


def report(repo: pathlib.Path) -> str:
    status = manifest_status()
    ok = {"supported", "supported-limited"}
    commit = (
        subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        or "unknown"
    )
    rows = scan(repo)
    models = [(rel, m) for rel, ms, _ in rows for m in ms]
    solved = [(rel, m) for rel, m in models if m.solves]
    usage, blockers, imodes = Counter(), Counter(), Counter()
    eval_ready = 0
    unknown = set()
    per_file = []
    for rel, m in solved:
        imodes[str(m.imode)] += 1
        for f in m.features:
            usage[f] += 1
            if f not in status:
                unknown.add(f)
        blk = sorted(f for f in m.features if status.get(f, "unsupported") not in ok)
        for f in blk:
            blockers[f] += 1
        # Evaluation-ready: blocked only by things that do not affect compile+evaluate.
        if not [f for f in blk if f not in EVAL_IGNORED]:
            eval_ready += 1
        per_file.append((rel, m.line, m.imode, blk))
    n = len(solved)
    out = []
    w = out.append
    w("# Corpus report: public GEKKO examples (static scan)\n")
    w(
        "Generated by `python -I tools/corpus/scan_static.py <clone>` (roadmap P0-16). "
        "Do not edit by hand.\n"
    )
    w(f"- Source: https://github.com/BYU-PRISM/gekko (MIT), commit `{commit}`")
    w("- Files: `examples/*.py`, `e2e/*.py`, `examples/*.ipynb`, `docs/*.ipynb` (code cells)")
    w(
        "- Method: Python `ast` only. **No script is executed**. "
        "Counts are lower bounds: features reached through helper functions or dynamic access "
        "are missed. `remote` is counted only when set to True or to a non-literal value "
        "(GEKKO 1.3.3 defaults to `remote=False`).\n"
    )
    w("## Totals\n")
    w("| Item | Count |\n|---|---|")
    w(f"| Files scanned | {len(rows)} |")
    w(f"| Files with syntax errors (skipped chunks) | {sum(1 for r in rows if r[2])} |")
    w(f"| GEKKO models found | {len(models)} |")
    w(f"| Models with a `solve()` call (the population below) | {n} |")
    w(
        f"| Static upper bound on drop-in (no blocker found statically) | "
        f"{_pct(sum(1 for r in per_file if not r[3]), n)} |"
    )
    w(f"| Evaluation-ready (compile + evaluate, with `remote=False`) | {_pct(eval_ready, n)} |")
    w("")
    w(
        "Blockers come from the manifest status of each feature. The measured drop-in rate "
        "(models actually solved and checked) is in `drop-in.md`, from the sandboxed execution "
        'run. "Evaluation-ready" ignores blockers that do not stop compilation: '
        + ", ".join(f"`{x}`" for x in EVAL_IGNORED)
        + ".\n"
    )
    w("## IMODE mix\n")
    w("| IMODE | Models |\n|---|---|")
    for k, v in sorted(imodes.items(), key=lambda kv: (-kv[1], kv[0])):
        w(f"| {k} | {v} |")
    w("\n## Blocking features (models blocked, descending)\n")
    w("| Feature | Models | Manifest status |\n|---|---|---|")
    for f, c in sorted(blockers.items(), key=lambda kv: (-kv[1], kv[0])):
        w(f"| `{f}` | {c} | {status.get(f, 'not in manifest')} |")
    w("\n## Feature usage (all features, models using each)\n")
    w("| Feature | Models |\n|---|---|")
    for f, c in sorted(usage.items(), key=lambda kv: (-kv[1], kv[0])):
        w(f"| `{f}` | {c} |")
    if unknown:
        w("\nFeatures not in the manifest: " + ", ".join(f"`{u}`" for u in sorted(unknown)))
    w("\n## Per model\n")
    w("| File | Line | IMODE | Blockers |\n|---|---|---|---|")
    for rel, line, imode, blk in per_file:
        w(f"| {rel} | {line} | {imode} | {', '.join(blk) or '(none)'} |")
    return "\n".join(out) + "\n"


def _pct(a, b):
    return f"{a}/{b} ({100.0 * a / b:.0f}%)" if b else "0/0"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.stdout.write(report(pathlib.Path(sys.argv[1])))
