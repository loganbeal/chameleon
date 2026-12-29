"""Tests for the zero-boxing native Rust↔Python FFI (NativeSolveResult, NativeWarmStart,
raw `<f8` NumPy buffers, and binary array ingestion)."""

from __future__ import annotations

import numpy as np
import pytest
from gekko import GEKKO

import gekko_rust
from gekko_rust.model_adapter import WARM_START_ATTR, extract
from gekko_rust.solve import RustSolveResult


def _mpc_model(n_points: int = 11, nodes: int = 3):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 5, n_points)
    u = m.MV(value=0.0, lb=-5.0, ub=5.0, name="u")
    u.STATUS = 1
    u.DCOST = 0.05
    y = m.CV(value=0.0, name="y")
    y.STATUS = 1
    y.SP = 2.0
    y.TR_INIT = 2
    y.TAU = 1.0
    z = m.Intermediate(2.0 * y + u, name="z")
    m.Equation(2.0 * y.dt() + y == 2.0 * u)
    m.options.IMODE = 6
    m.options.NODES = nodes
    m.options.CV_TYPE = 2
    return m, u, y, z


def test_native_solve_result_is_lazy_and_as_numpy_matches_lists(isolated_solve):
    m, _u, _y, _z = _mpc_model(n_points=11, nodes=3)
    res = gekko_rust.solve(m, disp=False)
    assert res.success
    assert isinstance(res._native, gekko_rust.NativeSolveResult)

    # Normal solve + write-back + cycle state must NOT eagerly box solver vectors or name tables.
    for key in (
        "x",
        "parameters",
        "intermediates",
        "constraints",
        "lambda_",
        "z_lower",
        "z_upper",
        "variable_names",
        "parameter_names",
        "constraint_labels",
        "log",
    ):
        assert key not in res._cache, f"{key!r} should remain lazy until accessed"

    # Zero-boxing NumPy accessors must match lazy list properties bit-for-bit.
    for field, attr in (
        ("x", "x"),
        ("parameters", "parameters"),
        ("intermediates", "intermediates"),
        ("constraints", "constraints"),
        ("lambda", "lambda_"),
        ("lambda_", "lambda_"),
        ("z_lower", "z_lower"),
        ("z_upper", "z_upper"),
        ("time", "time"),
        ("collocation_time", "collocation_time"),
    ):
        arr = res.as_numpy(field)
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.float64
        np.testing.assert_array_equal(arr, np.asarray(getattr(res, attr), dtype=np.float64))

    y_arr = res.as_numpy("y")
    assert y_arr.dtype == np.float64
    np.testing.assert_array_equal(y_arr, np.asarray(res.trajectories["y"], dtype=np.float64))

    with pytest.raises(KeyError):
        res.as_numpy("does_not_exist")

    # Legacy dict conversion on NativeSolveResult matches the same solution.
    d = res._native.as_dict()
    assert d["status"] == res.status
    assert d["objective"] == pytest.approx(res.objective, rel=0.0, abs=0.0)
    assert d["x"] == res.x
    isolated_solve.assert_clean(m)


def test_binary_array_input_roundtrips_identically(isolated_solve):
    # Length >= 32 activates the raw `<f8` bytes fast path in extract(..., binary_arrays=True).
    n_points = 81
    m = GEKKO(remote=False)
    m.time = np.linspace(0.0, 8.0, n_points)
    u_prof = np.sin(np.linspace(0.0, np.pi, n_points))
    u = m.Param(value=u_prof, name="u")
    y = m.Var(value=0.0, name="y")
    m.Equation(y.dt() + 0.5 * y == u)
    m.options.IMODE = 4
    m.options.NODES = 3

    raw_plain = extract(m, binary_arrays=False)
    raw_bin = extract(m, binary_arrays=True)
    assert isinstance(raw_plain["time"], list)
    assert isinstance(raw_bin["time"], bytes)
    assert len(raw_bin["time"]) == n_points * 8
    u_bin = next(e for e in raw_bin["parameters"] if e["name"] == "u")
    assert isinstance(u_bin["value"], bytes)
    assert len(u_bin["value"]) == n_points * 8

    c_plain = gekko_rust._native.compile_raw(raw_plain, "solve")
    c_bin = gekko_rust._native.compile_raw(raw_bin, "solve")
    r_plain = c_plain.solve(tol=1e-8)
    r_bin = c_bin.solve_native(tol=1e-8)
    assert r_plain["success"] and r_bin.success
    np.testing.assert_allclose(r_bin.x, r_plain["x"], rtol=0.0, atol=1e-12)

    res = gekko_rust.solve(m, disp=False)
    assert res.success
    assert len(y.value) == n_points
    isolated_solve.assert_clean(m)


def test_native_warm_start_cycles_and_persists_without_boxing(isolated_solve, tmp_path):
    m1, u1, y1, _ = _mpc_model(n_points=11, nodes=3)
    res1 = gekko_rust.solve(m1, disp=False)
    assert res1.success

    warm = m1.__dict__[WARM_START_ATTR]
    assert isinstance(warm, gekko_rust.NativeWarmStart)
    assert warm.n_vars == len(res1.x)
    assert warm.n_cons == len(res1.lambda_)
    assert warm.mu is not None

    meas_next = y1.value[1] + 0.05

    # Save (binary + JSON) BEFORE advancing m1 in-memory so we can compare cycle 2 exactly.
    paths = []
    for ext, fmt in ((".gkstate", "binary"), (".json", "json")):
        path = tmp_path / f"mpc{ext}"
        gekko_rust.save_state(m1, path=path, fmt=fmt)
        paths.append(path)

    # Advance m1 in-memory as the exact reference for cycle 2.
    y1.MEAS = meas_next
    res1_c2 = gekko_rust.solve(m1, disp=False)
    assert res1_c2.success

    for path in paths:
        m2, u2, y2, _ = _mpc_model(n_points=11, nodes=3)
        loaded = gekko_rust.load_state(m2, path=path)
        assert loaded is True
        warm2 = m2.__dict__[WARM_START_ATTR]
        assert isinstance(warm2, gekko_rust.NativeWarmStart)
        assert warm2.n_vars == warm.n_vars
        assert warm2.n_cons == warm.n_cons
        assert warm2.mu == pytest.approx(warm.mu, rel=1e-12)

        y2.MEAS = meas_next
        res2 = gekko_rust.solve(m2, disp=False)
        assert res2.success
        assert u2.NEWVAL == pytest.approx(u1.NEWVAL, rel=1e-10, abs=1e-10)
        assert res2.iterations == res1_c2.iterations
        isolated_solve.assert_clean(m2)
    isolated_solve.assert_clean(m1)


def test_legacy_dict_report_remains_compatible(isolated_solve):
    m, _u, _y, _z = _mpc_model(n_points=6, nodes=2)
    raw = extract(m)
    compiled = gekko_rust._native.compile_raw(raw, "solve")
    report_dict = compiled.solve(tol=1e-6)
    res = RustSolveResult(report_dict, compiled, compiled.parameter_values, {"algorithm": "filter"})
    assert res._native is None
    assert res.success
    np.testing.assert_array_equal(res.as_numpy("x"), np.asarray(res.x, dtype=np.float64))
    np.testing.assert_array_equal(res.as_numpy("lambda"), np.asarray(res.lambda_, dtype=np.float64))
    assert "y" in res.trajectories
    assert res.objective_breakdown["total"] == pytest.approx(res.objective, rel=1e-5, abs=1e-6)
    isolated_solve.assert_clean(m)
