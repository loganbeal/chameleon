"""Tests for cross-process MPC/MHE state persistence (binary default + human-readable JSON).

Covers:
- Binary (.gkstate, default) and JSON (.json) round-trips with exact parity against in-memory
  cycling for both MPC (IMODE 6, NODES=3, TR_INIT=1, BIAS) and MHE (IMODE 5, NODES=3, NaN slots).
- One-liner ``m.solve(state_file=True | path)`` (defaulting to CWD) and explicit
  ``m.save_state()`` / ``m.load_state()`` / ``m.export_state()`` / ``m.import_state()``.
- Safety: failed solves never overwrite the last good state file; corrupted binary checksums raise.
- Resilience: editing NODES, horizon length, or adding variables between restarts degrades
  gracefully to grid-level warm-starting.
- Real cross-process restart (separate Python interpreter processes).
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _make_mpc(nodes=3, n_time=9):
    m = GEKKO(remote=False, name="reactor_mpc")
    m.time = np.linspace(0.0, 4.0, n_time)
    u = m.MV(value=0.0, lb=-5.0, ub=5.0, name="u")
    u.STATUS = 1
    u.DCOST = 0.1
    u.FSTATUS = 0
    y = m.CV(value=0.0, name="y")
    y.STATUS = 1
    y.SP = 1.5
    y.WSP = 10.0
    y.TAU = 1.0
    y.TR_INIT = 1
    y.FSTATUS = 1
    m.Equation(y.dt() == -0.5 * y - 0.1 * y**3 + u)
    m.options.IMODE = 6
    m.options.NODES = nodes
    m.options.CV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    return m, u, y


def _make_mhe(nodes=3):
    m = GEKKO(remote=False, name="mhe_est")
    m.time = [0.0, 1.0, 2.0, 3.0]
    p = m.FV(value=0.0, name="p")
    p.STATUS = 1
    y = m.CV(value=[1.0, 2.0, 3.0, 4.0], name="y")
    y.FSTATUS = 1
    m.Equation(y == p)
    m.options.IMODE = 5
    m.options.EV_TYPE = 2
    m.options.NODES = nodes
    m.options.SOLVER_EXTENSION = "RUST"
    return m, p, y


@pytest.mark.parametrize("filename", ["mpc.gkstate", "mpc.json"])
def test_mpc_state_file_matches_in_memory_cycles(isolated_solve, ext, tmp_path, filename):
    state_path = tmp_path / filename
    measurements = [None, 0.35, 0.62, 0.91]

    # Reference: single in-memory GEKKO model over 4 cycles
    m_ref, u_ref, y_ref = _make_mpc(nodes=3)
    ref_objs = []
    ref_u = []
    ref_y = []
    for meas in measurements:
        if meas is not None:
            y_ref.MEAS = meas
        m_ref.solve(disp=False)
        ref_objs.append(m_ref.options.OBJFCNVAL)
        ref_u.append(list(u_ref.value))
        ref_y.append(list(y_ref.value))

    # Persisted: brand-new GEKKO instance on every cycle using state_file=
    for idx, meas in enumerate(measurements):
        m, u, y = _make_mpc(nodes=3)
        if meas is not None:
            y.MEAS = meas
        m.solve(disp=False, state_file=state_path)
        assert m.options.CYCLECOUNT == idx + 1
        assert m.options.OBJFCNVAL == pytest.approx(ref_objs[idx], rel=1e-6, abs=1e-7)
        assert list(u.value) == pytest.approx(ref_u[idx], abs=1e-5)
        assert list(y.value) == pytest.approx(ref_y[idx], abs=1e-5)
        isolated_solve.assert_clean(m)

    # Check on-disk format matches extension
    raw = state_path.read_bytes()
    if filename.endswith(".json"):
        parsed = json.loads(raw.decode("utf-8"))
        assert parsed["schema_version"] == 1
        assert parsed["cycle_count"] == len(measurements)
        assert "y" in parsed["entities"]
        assert "y" in parsed["collocation_nodes"]
    else:
        assert raw.startswith(b"GKST")


@pytest.mark.parametrize("filename", ["mhe.gkstate", "mhe.json"])
def test_mhe_interior_nodes_and_nans_round_trip_across_restarts(
    isolated_solve, ext, tmp_path, filename
):
    state_path = tmp_path / filename
    measurements = [None, 10.0, 8.5, 9.0]

    # Reference in-memory MHE with NODES=3 (has NaN interior slots on cycle 1)
    m_ref, p_ref, y_ref = _make_mhe(nodes=3)
    ref_p = []
    ref_obj = []
    for meas in measurements:
        if meas is not None:
            y_ref.MEAS = meas
        m_ref.solve(disp=False)
        ref_p.append(p_ref.value[0])
        ref_obj.append(m_ref.options.OBJFCNVAL)

    # Restarted MHE on every cycle using state_file=
    for idx, meas in enumerate(measurements):
        m, p, y = _make_mhe(nodes=3)
        if meas is not None:
            y.MEAS = meas
        m.solve(disp=False, state_file=state_path)
        assert p.value[0] == pytest.approx(ref_p[idx], rel=1e-7, abs=1e-7)
        assert m.options.OBJFCNVAL == pytest.approx(ref_obj[idx], rel=1e-6, abs=1e-6)
        isolated_solve.assert_clean(m)


def test_default_cwd_state_file_and_binary_smaller_than_json(
    isolated_solve, ext, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    m, u, y = _make_mpc(nodes=3)
    m.solve(disp=False, state_file=True)
    bin_path = tmp_path / "reactor_mpc.gkstate"
    assert bin_path.is_file()
    assert bin_path.read_bytes().startswith(b"GKST")

    json_path = tmp_path / "reactor_mpc.json"
    m.save_state(json_path)
    assert json_path.is_file()
    assert bin_path.stat().st_size < json_path.stat().st_size

    # Binary in-memory export/import round-trip
    blob = m.export_state(fmt="binary")
    assert isinstance(blob, bytes) and blob.startswith(b"GKST")
    text = m.export_state(fmt="json")
    assert isinstance(text, str) and '"schema_version"' in text

    m2, u2, y2 = _make_mpc(nodes=3)
    m2.import_state(blob)
    assert m2.options.CYCLECOUNT == 1
    assert list(y2.value) == pytest.approx(list(y.value), rel=1e-12)
    isolated_solve.assert_clean(m)


def test_failed_solve_does_not_overwrite_good_state_and_corruption_is_detected(
    isolated_solve, ext, tmp_path
):
    state_path = tmp_path / "safe.gkstate"
    m, u, y = _make_mpc(nodes=2)
    m.solve(disp=False, state_file=state_path)
    good_bytes = state_path.read_bytes()

    # Contradictory model fails to solve; state file must remain untouched.
    m_bad = GEKKO(remote=False, name="reactor_mpc")
    x = m_bad.Var(value=0.0)
    m_bad.Equation(x == 1.0)
    m_bad.Equation(x == 5.0)
    m_bad.options.IMODE = 3
    m_bad.options.SOLVER_EXTENSION = "RUST"
    m_bad.solve(disp=False, debug=0, state_file=state_path)
    assert not m_bad._rust_result.success
    assert state_path.read_bytes() == good_bytes

    # Flipping a byte triggers checksum validation error on load.
    bad_path = tmp_path / "corrupt.gkstate"
    corrupted = bytearray(good_bytes)
    corrupted[-1] ^= 0xFF
    bad_path.write_bytes(bytes(corrupted))
    m_load, _, _ = _make_mpc(nodes=2)
    with pytest.raises(ValueError, match="checksum mismatch"):
        m_load.load_state(bad_path, missing_ok=False)
    isolated_solve.assert_clean(m)


def test_resilient_load_when_model_changes_between_restarts(isolated_solve, ext, tmp_path):
    state_path = tmp_path / "evolve.gkstate"
    m1, _, y1 = _make_mpc(nodes=3, n_time=9)
    m1.solve(disp=False, state_file=state_path)
    saved_y_last = y1.value[-1]

    # Restart with different NODES (2 instead of 3), longer horizon (13 instead of 9), and an
    # extra variable: grid values still carry over cleanly without crashing.
    m2, _, y2 = _make_mpc(nodes=2, n_time=13)
    extra = m2.Var(value=2.0, name="extra_var")
    m2.Equation(extra == y2 + 1.0)
    loaded = m2.load_state(state_path)
    assert loaded is True
    assert len(y2.value) == 13
    assert y2.value[-1] == pytest.approx(saved_y_last, rel=1e-12)
    m2.solve(disp=False)
    assert m2._rust_result.success
    isolated_solve.assert_clean(m2)


def test_true_cross_process_mpc_restart(ext, tmp_path):
    # Spawn two real independent Python processes sharing only a .gkstate file on disk, and
    # verify exact agreement with an in-process 2-cycle MPC run.
    m_ref, u_ref, y_ref = _make_mpc(nodes=3)
    m_ref.solve(disp=False)
    y_ref.MEAS = 0.42
    m_ref.solve(disp=False)

    state_path = tmp_path / "cross_proc.gkstate"
    script = """
import sys, json, numpy as np, gekko_rust
from gekko import GEKKO
gekko_rust.install_extension()
state_path = sys.argv[1]
meas = None if sys.argv[2] == "None" else float(sys.argv[2])
m = GEKKO(remote=False, name="reactor_mpc")
m.time = np.linspace(0.0, 4.0, 9)
u = m.MV(value=0.0, lb=-5.0, ub=5.0, name="u")
u.STATUS = 1; u.DCOST = 0.1; u.FSTATUS = 0
y = m.CV(value=0.0, name="y")
y.STATUS = 1; y.SP = 1.5; y.WSP = 10.0; y.TAU = 1.0; y.TR_INIT = 1; y.FSTATUS = 1
m.Equation(y.dt() == -0.5 * y - 0.1 * y**3 + u)
m.options.IMODE = 6; m.options.NODES = 3; m.options.CV_TYPE = 2; m.options.SOLVER_EXTENSION = "RUST"
if meas is not None:
    y.MEAS = meas
m.solve(disp=False, state_file=state_path)
print(json.dumps({
    "cycle": int(m.options.CYCLECOUNT),
    "obj": float(m.options.OBJFCNVAL),
    "u": list(u.value),
    "y": list(y.value),
    "bias": float(y.BIAS),
}))
"""
    env = dict(os.environ)
    for meas_arg in ("None", "0.42"):
        out = subprocess.check_output(
            [sys.executable, "-c", script, str(state_path), meas_arg],
            env=env,
            text=True,
        )
        res = json.loads(out.strip().splitlines()[-1])

    assert res["cycle"] == 2
    assert res["obj"] == pytest.approx(m_ref.options.OBJFCNVAL, rel=1e-6, abs=1e-7)
    assert res["u"] == pytest.approx(list(u_ref.value), abs=1e-5)
    assert res["y"] == pytest.approx(list(y_ref.value), abs=1e-5)
    assert res["bias"] == pytest.approx(float(y_ref.BIAS), abs=1e-9)
