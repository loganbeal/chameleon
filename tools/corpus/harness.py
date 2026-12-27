"""Sandboxed runner for ONE GEKKO example script (roadmap P1-4a). Development tool only.

Run only through ``tools/corpus/run_examples.py``, which starts it as
``python -I harness.py <script> <out.json>`` in a throw-away directory with CPU and memory
limits. Before the script runs, every route to external processes or the network is blocked:

* sockets (connect, DNS), ``urllib``, subprocesses, ``os.system``/``popen``/``exec*``/``spawn*``;
* ``GEKKO.solve`` is replaced: it records ``gekko_rust.inspect(m)`` and ``gekko_rust.check(m)``
  and returns without solving; ``GEKKO(remote=True)`` (the default) is constructed with
  ``remote=False`` and marked so ``check`` still reports ``model.remote_true``;
* plotting, ``time.sleep`` and ``input`` are neutralized.

Every blocked attempt is recorded in the output JSON.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import inspect
import sys
import threading
import time
import traceback
import urllib.request

BLOCKED: list[str] = []


class Blocked(Exception):
    """An attempt to leave the sandbox."""


class StopScript(Exception):
    """Ends a script that keeps re-solving the same model (MPC/MHE loops)."""


def _raiser(what):
    def _raise(*_a, **_k):
        BLOCKED.append(what)
        raise Blocked(what)

    return _raise


def _preload():
    """Import trusted libraries BEFORE the blocks go up. matplotlib's font manager runs
    ``fc-list`` once on first import; doing that here keeps it out of the sandboxed part."""
    for mod in ("numpy", "scipy", "pandas"):
        try:
            __import__(mod)
        except Exception:  # noqa: BLE001 - optional
            pass
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.show = lambda *_a, **_k: None
        plt.pause = lambda *_a, **_k: None
    except Exception:  # noqa: BLE001 - optional
        pass


def _seed():
    """Seed the global RNGs so scripts with random starts (multi-start examples) give the same
    models on every run; the drop-in rate must be reproducible."""
    import random

    random.seed(0)
    try:
        import numpy

        numpy.random.seed(0)
    except Exception:  # noqa: BLE001 - optional
        pass


def _block_world():
    socket.socket.connect = _raiser("socket.connect")
    socket.socket.connect_ex = _raiser("socket.connect_ex")
    socket.create_connection = _raiser("socket.create_connection")
    socket.getaddrinfo = _raiser("socket.getaddrinfo")
    urllib.request.urlopen = _raiser("urllib.request.urlopen")
    for name in ("Popen", "run", "call", "check_call", "check_output", "getoutput"):
        setattr(subprocess, name, _raiser(f"subprocess.{name}"))
    for name in dir(os):
        if name in ("system", "popen", "startfile", "fork", "forkpty") or name.startswith(
            ("exec", "spawn", "posix_spawn")
        ):
            setattr(os, name, _raiser(f"os.{name}"))
    time.sleep = lambda *_a, **_k: None
    import builtins

    builtins.input = _raiser("input")


SOLVES: list[dict] = []
PER_MODEL: dict[int, int] = {}
# Above the largest example (a 4x4x4 multi-start grid run in 64 threads plus one solve), so that
# the cap never decides *which* threaded solves are recorded (that made runs differ).
MAX_SOLVES = 100
_LOCK = threading.Lock()
_RESERVED = [0]
MAX_PER_MODEL = 2


# Blockers that only reflect how the script was set up, not the model: the drop-in run strips
# them (remote=False, no APOPT/IPOPT option strings) and reports them separately.
SETUP_ONLY = {"model.remote_true", "model.solver_options"}


def _rust_solve(raw):
    """Solve the model in Rust (setup-only blockers stripped); never raises."""
    import gekko_rust

    raw = dict(raw, remote=False, solver_options=[])
    try:
        compiled = gekko_rust._native.compile_raw(raw, "solve")
    except gekko_rust.ModelError as e:
        feats = sorted({d["feature"] or d["kind"] for d in getattr(e, "diagnostics", [])})
        return {"compiled": False, "blockers": feats}
    except Exception as e:  # noqa: BLE001
        return {"compiled": False, "error": f"{type(e).__name__}: {e}"}
    g = raw["global_options"]
    tol = min(float(g.get("RTOL", 1e-6)), float(g.get("OTOL", 1e-6)))
    try:
        r = compiled.solve(tol=tol, max_iter=int(g.get("MAX_ITER", 250)), log=False)
    except Exception as e:  # noqa: BLE001
        return {"compiled": True, "error": f"{type(e).__name__}: {e}"}
    keep = (
        "status",
        "success",
        "message",
        "objective",
        "iterations",
        "solve_time",
        "primal_infeasibility",
        "dual_infeasibility",
        "x",
    )
    return {
        "compiled": True,
        "n": len(r["x"]),
        "m": compiled.num_constraints,
        **{k: r[k] for k in keep},
    }


def _patch_gekko():
    import gekko  # noqa: F401
    import gekko_rust

    gekko_mod = sys.modules["gekko.gekko"]
    gk = gekko_mod.GEKKO

    orig_init = gk.__init__
    default_remote = inspect.signature(orig_init).parameters["remote"].default

    def init(self, remote=default_remote, *a, **k):
        orig_init(self, False, *a, **k)
        self._rust_remote_requested = bool(remote)
        if remote:
            self._remote = True  # so check() reports model.remote_true; never used to connect

    gk.__init__ = init

    def solve(self, *_a, **_k):
        with _LOCK:  # threaded examples call solve() concurrently
            # A serial number, not id(self): CPython reuses the id of a collected model, so a
            # new model built in a loop looked like a second solve of the previous one and was
            # dropped (found by P2-R: 107 instead of 212 in-scope models).
            serial = self.__dict__.get("_rust_serial")
            if serial is None:
                serial = self.__dict__["_rust_serial"] = len(PER_MODEL)
            n = PER_MODEL.get(serial, 0) + 1
            PER_MODEL[serial] = n
            if n > MAX_PER_MODEL or _RESERVED[0] >= MAX_SOLVES:
                raise StopScript()
            _RESERVED[0] += 1
        rec = {"model": serial, "call": n}
        try:
            raw = gekko_rust.inspect(self)
            rec["raw"] = raw
            rec["check_evaluate"] = [
                {"kind": d["kind"], "feature": d["feature"], "message": d["message"]}
                for d in gekko_rust.check(self, purpose="evaluate")
            ]
            rec["check_solve"] = [
                {"kind": d["kind"], "feature": d["feature"]}
                for d in gekko_rust.check(self, purpose="solve")
            ]
            if n == 1:
                rec["rust_solve"] = _rust_solve(raw)
        except Exception as e:  # noqa: BLE001 - recorded, never fatal
            rec["harness_error"] = f"{type(e).__name__}: {e}"
        with _LOCK:
            SOLVES.append(rec)

    gk.solve = solve


def _chunks(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not path.endswith(".ipynb"):
        return [text], False
    nb = json.loads(text)
    out = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))]
            out.append("\n".join(lines))
    return out, True


def main(script, out_path):
    _preload()
    _block_world()
    result = {"file": os.path.basename(script), "errors": []}
    try:
        _patch_gekko()
        _seed()
        chunks, notebook = _chunks(script)
        sys.path.insert(0, os.path.dirname(os.path.abspath(script)))  # -I drops the script dir
        ns = {"__name__": "__main__", "__file__": script}
        for i, chunk in enumerate(chunks):
            try:
                exec(compile(chunk, f"{script}#cell{i}", "exec"), ns)  # noqa: S102
            except StopScript:
                if not notebook:
                    break
            except BaseException as e:  # noqa: BLE001 - recorded per chunk
                if isinstance(e, KeyboardInterrupt):
                    raise
                result["errors"].append(
                    {
                        "chunk": i,
                        "error": f"{type(e).__name__}: {str(e)[:300]}",
                        "where": traceback.format_exc(limit=-1).strip().splitlines()[-2][:300],
                    }
                )
                if not notebook:
                    break
    finally:
        # Some examples stop waiting for their worker threads early (e.g. "while
        # active_count() >= 3"); wait for them so their solves are always recorded.
        deadline = time.monotonic() + 60
        for t in threading.enumerate():
            if t is not threading.main_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        with _LOCK:
            result["solves"] = list(SOLVES)
        result["blocked"] = BLOCKED
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
