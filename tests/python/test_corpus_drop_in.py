"""Drop-in regression over the stored upstream corpus (roadmap §6, Phase 3).

``tests/corpus/gekko-upstream-solve.json`` holds every IMODE 1/3 upstream example model that the
Rust path compiles, with the outcome recorded by ``tools/corpus/run_examples.py``. Each model is
solved again here (no GEKKO script runs; the raw dicts are data) and:

* any reported success must pass the independent KKT check (``tools/corpus/kkt_check.py``):
  a converged status is never trusted on its own (spec Rule 1);
* the number of verified models must not drop below the recorded number.
"""

import json
import os
import sys

import pytest

gekko_rust = pytest.importorskip("gekko_rust")
pytest.importorskip("scipy")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "corpus"))
import kkt_check  # noqa: E402

with open(
    os.path.join(ROOT, "tests", "corpus", "gekko-upstream-solve.json"), encoding="utf-8"
) as f:
    CORPUS = json.load(f)["models"]

RESULTS = {}


def _solve(i):
    if i not in RESULTS:
        from gekko_rust._expr_compat import normalize_raw

        raw = normalize_raw(CORPUS[i]["raw"])
        g = raw["global_options"]
        compiled = gekko_rust._native.compile_raw(raw, "solve")
        r = compiled.solve(
            tol=min(float(g.get("RTOL", 1e-6)), float(g.get("OTOL", 1e-6))),
            max_iter=int(g.get("MAX_ITER", 250)),
            log=False,
        )
        k = kkt_check.check(compiled, r["x"]) if r["success"] else None
        RESULTS[i] = (r, k)
    return RESULTS[i]


@pytest.mark.parametrize("i", range(len(CORPUS)), ids=[m["file"] for m in CORPUS])
def test_success_is_verified(i):
    r, k = _solve(i)
    if not r["success"]:
        assert r["status"] != "converged"
        return
    assert k["feasible"], f"converged but infeasible: {k}"
    assert k["stationary"], f"converged but not a KKT point: {k}"


def test_verified_count_does_not_regress():
    recorded = sum(m["outcome"] == "verified" for m in CORPUS)
    now = 0
    for i in range(len(CORPUS)):
        r, k = _solve(i)
        now += bool(r["success"] and k["feasible"] and k["stationary"])
    assert now >= recorded, f"{now} verified now vs {recorded} recorded"
