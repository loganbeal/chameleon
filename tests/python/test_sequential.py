"""Phase 8: IMODE 7 by integration, single and multiple shooting (docs/numerical/shooting.md).

Expected values are closed forms, and APMonitor's own IMODE 7 values for the `lobatto` option
(tests/fixtures/reference/local/probes/sequential-modes.json, frozen from
tools/reference/probes/probe_sequential_modes.py). Every test runs under ``no_apmonitor``.
"""

import json
import pathlib

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402

REF = json.loads(
    (
        pathlib.Path(__file__).resolve().parents[1]
        / "fixtures/reference/local/probes/sequential-modes.json"
    ).read_text(encoding="utf-8")
)["results"]


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _decay(nodes, k, options=()):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    x = m.Var(1.0)
    y = m.Var(0.0)
    m.Equation(x.dt() == -k * x)
    m.Equation(y == x**2)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.options.NODES = nodes
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    return m, x, y


@pytest.mark.parametrize("nodes", [2, 3, 4])
@pytest.mark.parametrize("stiff", [False, True])
def test_lobatto_reproduces_apmonitor_imode7(no_apmonitor, ext, nodes, stiff):
    m, x, y = _decay(nodes, 50.0 if stiff else 1.0, ["integrator lobatto"])
    m.solve(disp=False)
    ref = REF[f"sim_i7_n{nodes}_{'stiff' if stiff else 'slow'}"]
    assert m.options.APPSTATUS == 1
    # APMonitor's NODES = 4 values differ from the exact collocation by up to 6e-7 relative
    # (its own IMODE 4 does too); NODES 2 and 3 agree to 1e-8.
    rtol = 1e-6 if nodes == 4 else 1e-8
    assert np.allclose(x.value, ref["x"], rtol=rtol, atol=1e-10)
    # APMonitor's y is rounding noise below 1e-8 at the stiff end (its IMODE 4 and 7 differ).
    assert np.allclose(y.value, ref["y"], rtol=rtol, atol=1e-8)
    # The same collocation as the simultaneous IMODE 4 solve, stepped through time.
    m4, x4, _ = _decay(nodes, 50.0 if stiff else 1.0)
    m4.options.IMODE = 4
    m4.options.RTOL = 1e-12
    m4.solve(disp=False)
    assert np.allclose(x.value, x4.value, rtol=1e-9, atol=1e-14)
    no_apmonitor.assert_clean(m)
    no_apmonitor.assert_clean(m4)


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["shooting multiple"],
        ["integrator rk45"],
        ["integrator rk45", "shooting multiple"],
        ["integrator_rtol 1e-10", "integrator_atol 1e-12"],
    ],
)
@pytest.mark.parametrize("stiff", [False, True])
def test_adaptive_integration_is_the_ode_solution(no_apmonitor, ext, options, stiff):
    k = 50.0 if stiff else 1.0
    m, x, y = _decay(3, k, options)
    m.solve(disp=False)
    exact = np.exp(-k * np.array(m.time))
    assert m.options.APPSTATUS == 1
    # Global error within ten times the local tolerance.
    assert np.allclose(x.value, exact, rtol=1e-7, atol=1e-10)
    # y = x² holds at t_0 too: the integrator starts from consistent values.
    assert np.allclose(y.value, exact**2, rtol=1e-7, atol=1e-10)
    r = m._rust_result
    assert r.integrator["steps"] > 0
    assert ("multiple" in r.integrator["method"]) == ("shooting multiple" in options)
    no_apmonitor.assert_clean(m)


def test_inputs_are_held_over_each_interval(no_apmonitor, ext):
    # x' = -u x with u held at its value from the start of each interval:
    # x(t_k) = 2 exp(-Σ_{j<k} u_j h_j) on a nonuniform grid.
    m = GEKKO(remote=False)
    m.time = [0, 0.1, 0.4, 1.0, 2.5]
    x = m.Var(2.0)
    u = m.Param([1.0, 3.0, 0.5, 2.0, 7.0])
    m.Equation(x.dt() == -u * x)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    e = np.concatenate([[0.0], np.cumsum(np.array(u.value[:-1]) * np.diff(m.time))])
    assert np.allclose(x.value, 2.0 * np.exp(-e), rtol=1e-7)
    no_apmonitor.assert_clean(m)


def test_oscillator_single_and_multiple_shooting(no_apmonitor, ext):
    for opt in ("shooting single", "shooting multiple"):
        m = GEKKO(remote=False)
        m.time = np.linspace(0, 10, 21)
        x1 = m.Var(1.0)
        x2 = m.Var(0.0)
        m.Equation(x1.dt() == x2)
        m.Equation(x2.dt() == -x1)
        m.options.IMODE = 7
        m.options.SOLVER_EXTENSION = "RUST"
        m.solver_options = [opt]
        m.solve(disp=False)
        t = np.array(m.time)
        assert np.allclose(x1.value, np.cos(t), atol=1e-6), opt
        assert np.allclose(x2.value, -np.sin(t), atol=1e-6), opt
        no_apmonitor.assert_clean(m)


def test_a_crossed_bound_fails_the_solve(no_apmonitor, ext):
    # x' = -1 from x(0) = 0.5 crosses x >= 0 at t = 0.5: the integrator does not impose bounds,
    # so the solve fails there instead of reporting an infeasible trajectory as a success.
    m = GEKKO(remote=False)
    m.time = [0, 0.25, 0.5, 1.0, 1.5]
    x = m.Var(0.5, lb=0)
    m.Equation(x.dt() == -1)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(Exception):
        m.solve(disp=False)
    r = m._rust_result
    assert r.status == "bound_violated"
    assert "t = 1" in r.message
    assert m.options.APPSTATUS == 0
    no_apmonitor.assert_clean(m)


def test_a_fixed_point_is_rejected(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    x = m.Var(1.0)
    m.Equation(x.dt() == -x)
    m.fix(x, pos=2, val=0.5)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    # x_2 is fixed and nothing is freed: 0 freed values for 1 fixed (shooting-pins.md §4).
    assert "shooting.pins_dof" in [d["feature"] for d in ei.value.diagnostics]
    no_apmonitor.assert_clean(m)


def test_unknown_solver_option_is_rejected(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    x = m.Var(1.0)
    m.Equation(x.dt() == -x)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = ["max_iter 10"]
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert "model.solver_options" in [d["feature"] for d in ei.value.diagnostics]
    no_apmonitor.assert_clean(m)


# ---- IMODE 8 and 9: estimation and control by shooting (shooting.md §5, A-36) ----------------


def _estimate(imode, options=()):
    # The probe's model: x' = -k x with x measured as exp(-1.3 t); k is the FV to estimate.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    k = m.FV(0.5, lb=0.1, ub=5)
    k.STATUS = 1
    x = m.CV(1.0)
    x.FSTATUS = 1
    m.Equation(x.dt() == -k * x)
    m.options.IMODE = imode
    m.options.EV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    x.value = np.exp(-1.3 * m.time)
    m.solve(disp=False)
    return m, k, x


@pytest.mark.parametrize(
    "options",
    [[], ["shooting single"], ["integrator rk45"], ["integrator rk45", "shooting single"]],
)
def test_imode8_estimates_the_true_rate(no_apmonitor, ext, options):
    # Exact integration recovers the rate that made the data; collocation (IMODE 5) does not.
    m, k, x = _estimate(8, options)
    assert m.options.APPSTATUS == 1
    assert abs(k.value[0] - 1.3) < 1e-6
    assert np.allclose(x.value, np.exp(-1.3 * np.array(m.time)), rtol=1e-6)
    assert m._rust_result.integrator["imode"] == 8
    no_apmonitor.assert_clean(m)


def test_imode8_lobatto_is_the_imode5_estimate(no_apmonitor, ext):
    m8, k8, _ = _estimate(8, ["integrator lobatto"])
    m5, k5, _ = _estimate(5)
    # Both solves stop at tol = 1e-6; IMODE 5 matches APMonitor to 3e-11, IMODE 8 to 1.3e-8.
    assert abs(k8.value[0] - k5.value[0]) < 1e-7
    assert abs(k8.value[0] - REF["est_i5"]["k"]) < 1e-7
    no_apmonitor.assert_clean(m8)
    no_apmonitor.assert_clean(m5)


def _control(imode, options=()):
    # The probe's model: 2 x' = -x + u, CV x to SP 1, MV u in [-2, 2] with DCOST 0.1.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    u = m.MV(0, lb=-2, ub=2)
    u.STATUS = 1
    u.DCOST = 0.1
    x = m.CV(0)
    x.STATUS = 1
    x.SP = 1
    m.options.CV_TYPE = 2
    m.Equation(2 * x.dt() == -x + u)
    m.options.IMODE = imode
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    m.solve(disp=False)
    return m, np.array(u.value), np.array(x.value)


@pytest.mark.parametrize("hessian", ["bfgs", "bfgs-dense", "fd"])
@pytest.mark.parametrize("shooting", ["multiple", "single"])
def test_imode9_lobatto_is_the_imode6_solution(no_apmonitor, ext, hessian, shooting):
    opts = ["integrator lobatto", f"hessian {hessian}", f"shooting {shooting}"]
    m9, u9, x9 = _control(9, opts)
    m6, u6, x6 = _control(6)
    assert m9.options.APPSTATUS == 1
    assert np.allclose(u9, u6, atol=1e-6) and np.allclose(x9, x6, atol=1e-6)
    assert abs(m9.options.OBJFCNVAL - m6.options.OBJFCNVAL) < 1e-6
    assert np.allclose(u9, REF["ctl_i6"]["u"], atol=1e-4)
    no_apmonitor.assert_clean(m9)
    no_apmonitor.assert_clean(m6)


def test_imode9_reports_its_hessian_and_profile(no_apmonitor, ext):
    # Multiple shooting defaults to the structured Hessian, BFGS first and differences if that
    # does not converge (shooting.md §5.6); `hessian bfgs` (§5.3) and `hessian fd` (§5.4) ask
    # for one of them, single shooting uses the dense BFGS, `hessian bfgs-dense` asks for it.
    # The Hessian used, the profile and the NLP's size are reported; the structured pattern
    # is the smaller.
    info = {}
    for name, opts in [
        ("multiple", []),
        ("bfgs", ["hessian bfgs"]),
        ("fd", ["hessian fd"]),
        ("single", ["shooting single"]),
        ("dense", ["hessian bfgs-dense"]),
    ]:
        m, _, _ = _control(9, opts)
        assert m.options.APPSTATUS == 1
        info[name] = m._rust_result.integrator
        no_apmonitor.assert_clean(m)
    assert info["multiple"]["method"].endswith("structured Hessian, BFGS then finite differences")
    assert info["bfgs"]["method"].endswith("structured Hessian")
    assert info["fd"]["method"].endswith("finite-difference integration curvature")
    # This model converges with the BFGS: no retry.
    assert info["multiple"]["hessian"] == "bfgs" and not info["multiple"]["switched"]
    assert info["fd"]["hessian"] == "fd" and info["single"]["hessian"] == "bfgs-dense"
    assert info["single"]["method"].endswith("BFGS")
    assert info["dense"]["method"].endswith("BFGS")
    for i in info.values():
        assert 0 <= i["integrate_secs"] <= i["total_secs"]
        assert 0 <= i["hessian_secs"] <= i["total_secs"]
        # Single shooting of this model keeps no rows: its Jacobian may be empty.
        assert i["n_cols"] > 0 and i["hess_nnz"] > 0 and i["jac_nnz"] >= 0
    assert info["multiple"]["hess_nnz"] < info["dense"]["hess_nnz"]


def test_imode9_is_optimal_for_the_exact_dynamics(no_apmonitor, ext):
    from gekko_rust import _native
    from gekko_rust.model_adapter import extract

    m, u, x = _control(9)
    t = np.array(m.time)
    # Each move u_k acts over (t_{k-1}, t_k] (A-36): x_k = u_k + (x_{k-1} - u_k) e^{-h/2}.
    xa = [x[0]]
    for k in range(1, len(t)):
        xa.append(u[k] + (xa[-1] - u[k]) * np.exp(-(t[k] - t[k - 1]) / 2))
    assert np.allclose(x, xa, atol=1e-8)
    # The objective of the same problem (IMODE 6 terms on the grid points) as a function of
    # the moves, through the exact solution; its gradient vanishes where u is inside its
    # bounds and pushes against the bound where it is not.
    raw = extract(m)
    raw["global_options"].update(IMODE=6, NODES=2)
    c = _native.compile_raw(raw, "evaluate")
    ix = {n: i for i, n in enumerate(c.variable_names)}
    p = c.parameter_values
    xt = np.array(m._rust_result.x)

    def objective(uv):
        z = xt.copy()
        xs = z[ix["v1[0]"]]
        for k in range(1, len(t)):
            z[ix[f"p1[{k}]"]] = uv[k]
            xs = uv[k] + (xs - uv[k]) * np.exp(-(t[k] - t[k - 1]) / 2)
            z[ix[f"v1[{k}]"]] = xs
            z[ix[f"$v1[{k}.1]"]] = (uv[k] - xs) / 2
        return c.evaluate_objective(list(z), p)

    assert abs(objective(u) - m.options.OBJFCNVAL) < 1e-6
    for k in range(1, len(t)):
        e = np.zeros_like(u)
        e[k] = 1e-6
        g = (objective(u + e) - objective(u - e)) / 2e-6
        if u[k] > 2 - 1e-6:
            assert g < 0, k
        else:
            assert abs(g) < 1e-5, (k, g)
    no_apmonitor.assert_clean(m)


def test_imode9_single_and_multiple_shooting_agree(no_apmonitor, ext):
    ms, us, xs = _control(9, ["shooting single"])
    mm, um, xm = _control(9, ["shooting multiple"])
    assert ms._rust_result.integrator["method"].startswith("single")
    assert mm._rust_result.integrator["method"].startswith("multiple")
    assert np.allclose(us, um, atol=1e-5) and np.allclose(xs, xm, atol=1e-6)
    no_apmonitor.assert_clean(ms)
    no_apmonitor.assert_clean(mm)


# ---- Pins, connections and periodic objects under shooting (shooting-pins.md, A-46) -----------

PINS = {}
for _f in ("shooting-pins", "shooting-pins2"):
    PINS.update(
        json.loads(
            (
                pathlib.Path(__file__).resolve().parents[1]
                / f"fixtures/reference/local/probes/{_f}.json"
            ).read_text(encoding="utf-8")
        )
    )
LAM = json.loads(
    (
        pathlib.Path(__file__).resolve().parents[1]
        / "fixtures/reference/local/probes/shooting-lam.json"
    ).read_text(encoding="utf-8")
)

T5 = np.linspace(0, 1, 6)


def _mv_state(m, lb=-10, ub=10):
    u = m.MV(0, lb=lb, ub=ub)
    u.STATUS = 1
    x = m.Var(0.0)
    m.Equation(x.dt() == -x + u)
    return u, x


def _term_ctl(m):
    m.time = T5
    u, x = _mv_state(m)
    m.fix_final(x, 1.0)
    m.Minimize(u**2)
    return u, x


def _state_tie(m):
    m.time = T5
    u, x = _mv_state(m)
    m.Connection(x, x, pos1=5, pos2=2)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
    return u, x


def _fv_tie(m):
    m.time = T5
    u, x = _mv_state(m)
    f = m.FV(0, lb=-5, ub=5)
    f.STATUS = 1
    m.Connection(f, x, pos2="end")
    m.Minimize(0.01 * u**2 + (f - 0.8) ** 2)
    return u, x


def _periodic_ctl(m, free0=False):
    m.time = np.linspace(0, 2, 11)
    u = m.MV(0, lb=-2, ub=2)
    u.STATUS = 1
    x = m.Var(0.5)
    if free0:
        m.free_initial(x)
    m.periodic(x)
    s = m.Param(np.sin(np.pi * m.time))
    m.Equation(x.dt() == -x + u + s)
    m.Minimize((x - 1) ** 2 + 0.1 * u**2)
    return u, x


def _mv_fix(m):
    m.time = T5
    u, x = _mv_state(m)
    m.fix(u, pos=3, val=0.0)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
    return u, x


def _term_mv(m):
    m.time = T5
    u, x = _mv_state(m)
    m.fix_final(u, 0.5)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
    return u, x


def _plain(m):
    m.time = T5
    u, x = _mv_state(m)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
    return u, x


MODELS = {
    "term_ctl": _term_ctl,
    "state_tie": _state_tie,
    "fv_tie": _fv_tie,
    "periodic_ctl": _periodic_ctl,
    "periodic_free0": lambda m: _periodic_ctl(m, True),
    "mv_fix": _mv_fix,
    "term_mv": _term_mv,
    "plain": _plain,
}
# APMonitor's IMODE 6 objective (NODES = 2) of each probe model. term_ctl and state_tie: APMonitor
# applies the pin or tie at a step's end to both nodes of the step (its x_4 = x_5 = 1, and
# x_1 = x_4, x_2 = x_5, u_2 = u_5), a different and more constrained problem than GEKKO's
# positions (A-20); ours is the lower objective there and is checked against closed forms.
APM_OBJ = {
    "term_ctl": PINS["term_ctl_i6_n2"]["obj"],
    "state_tie": PINS["state_tie_i6_n2"]["obj"],
    "fv_tie": PINS["fv_tie_i6_n2"]["obj"],
    "periodic_ctl": PINS["periodic_ctl_i6_n2"]["obj"],
    "periodic_free0": PINS["periodic_free0_i6_n2"]["obj"],
    "mv_fix": PINS["mv_fix_i6_n2"]["obj"],
    "term_mv": PINS["term_mv_i6_n2"]["obj"],
    "plain": float(LAM["plain_6"]["obj"]),
}
APM_SAME_PROBLEM = {"fv_tie", "periodic_ctl", "periodic_free0", "mv_fix", "term_mv", "plain"}


def _solve(model, imode, options=(), dcost=None, tol=None):
    m = GEKKO(remote=False)
    u, x = MODELS[model](m)
    if dcost is not None:
        u.DCOST = dcost
    m.options.IMODE = imode
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    if tol is not None:
        m.options.RTOL = m.options.OTOL = tol
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1, (model, imode, options)
    return m, np.array(u.value), np.array(x.value)


@pytest.mark.parametrize("model", sorted(MODELS))
def test_imode9_pins_lobatto_equal_imode6(no_apmonitor, ext, model):
    m9, u9, x9 = _solve(model, 9, ["integrator lobatto"])
    m6, u6, x6 = _solve(model, 6)
    assert abs(m9.options.OBJFCNVAL - m6.options.OBJFCNVAL) < 1e-5
    # The objectives are flat in u (weight 0.01 on u^2 in fv_tie): a solver tolerance of 1e-6
    # leaves u within 1e-4 of the optimum, and the objective within 1e-9.
    assert np.allclose(u9, u6, atol=5e-4) and np.allclose(x9, x6, atol=5e-5)
    ref = APM_OBJ[model]
    if model in APM_SAME_PROBLEM:
        assert abs(m9.options.OBJFCNVAL - ref) < 1e-5 * max(1.0, abs(ref)), (model, ref)
    else:
        assert m9.options.OBJFCNVAL < ref
    no_apmonitor.assert_clean(m9)
    no_apmonitor.assert_clean(m6)


def _term_ctl_closed_form():
    # x' = -x + u from x_0 = 0, u held over each step: x_N = g·u with
    # g_k = e^{-(1 - t_k)} (1 - e^{-h}); min |u|^2 subject to g·u = 1 gives u = g / |g|^2,
    # J = 1 / |g|^2 and dJ/dx_N = 2 / |g|^2.
    t = T5[1:]
    g = np.exp(-(1 - t)) * (1 - np.exp(-0.2))
    return g / (g @ g), 1 / (g @ g)


@pytest.mark.parametrize("shooting", ["single", "multiple"])
def test_imode9_terminal_pin_radau_closed_form(no_apmonitor, ext, shooting):
    # DCOST = 0: GEKKO's default 1e-5 on the moves would add 2.5e-5 to the objective.
    m, u, x = _solve("term_ctl", 9, [f"shooting {shooting}", "integrator_rtol 1e-11"], dcost=0)
    us, j = _term_ctl_closed_form()
    assert abs(j - 11.603701) < 1e-6
    assert np.allclose(u[1:], us, atol=1e-5)
    assert abs(m.options.OBJFCNVAL - j) < 1e-5
    assert abs(x[-1] - 1.0) < 1e-8
    # The pin's multiplier: the bound multiplier of the fixed x_N is dJ*/dv (§5 step 4).
    r = m._rust_result
    i = r.variable_names.index("v1[5]")
    assert abs(r.z_lower[i] - r.z_upper[i] - 2 * j) < 1e-3 * 2 * j
    assert abs(r.z_lower[i] - 23.207403) < 1e-2
    no_apmonitor.assert_clean(m)


@pytest.mark.parametrize("model", sorted(MODELS))
def test_single_equals_multiple_with_pins(no_apmonitor, ext, model):
    # Solved to 1e-10 (integrated to 1e-11 so that it can be): at the default 1e-6 stop, flat
    # directions (u in fv_tie, term_mv) leave the two methods' iterates 1e-4 apart, depending
    # on the Hessian approximation.
    tight = ["integrator_rtol 1e-11"]
    ms, us, xs = _solve(model, 9, ["shooting single", *tight], tol=1e-10)
    mm, um, xm = _solve(model, 9, ["shooting multiple", *tight], tol=1e-10)
    assert abs(ms.options.OBJFCNVAL - mm.options.OBJFCNVAL) < 1e-5 * max(1, ms.options.OBJFCNVAL)
    assert np.allclose(us, um, atol=1e-4) and np.allclose(xs, xm, atol=1e-5)
    no_apmonitor.assert_clean(ms)
    no_apmonitor.assert_clean(mm)


def test_imode9_multipliers_equal_imode6_and_apmonitor(no_apmonitor, ext):
    m9, _, _ = _solve("plain", 9, ["integrator lobatto"])
    m6, _, _ = _solve("plain", 6)
    r9, r6 = m9._rust_result, m6._rust_result
    assert r9.constraint_labels == r6.constraint_labels
    # Multipliers of two solves that each stop at tol = 1e-6 (they differ by 3e-5 at most).
    assert np.allclose(r9.lambda_, r6.lambda_, atol=1e-4)
    assert np.allclose(r9.z_lower, r6.z_lower, atol=1e-5)
    assert np.allclose(r9.z_upper, r6.z_upper, atol=1e-5)
    lam = dict(zip(r6.constraint_labels, r6.lambda_))
    # APMonitor's apm_lam.txt for the same model: rows 0-4 the equation, rows 5-9 the
    # collocation rows written with the opposite sign.
    apm = np.array(LAM["plain_6"]["lam"][:10])
    eq = [lam[f"equation 1 [{k}]"] for k in range(1, 6)]
    col = [lam[f"collocation v1[{k}.1]"] for k in range(1, 6)]
    assert np.allclose(eq, apm[:5], atol=1e-3)
    assert np.allclose(col, -apm[5:], atol=1e-3)
    # Costates on t_0 … t_N for the shooting solve; none for the simultaneous one.
    c = r9.costates["v1"]
    assert len(c) == 6 and all(np.isfinite(c)) and max(abs(v) for v in c) > 1e-2
    assert r6.costates is None
    no_apmonitor.assert_clean(m9)
    no_apmonitor.assert_clean(m6)


def _est_x0(imode, options=()):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    k = m.FV(0.5, lb=0.1, ub=5)
    k.STATUS = 1
    x = m.CV(1.0)
    x.FSTATUS = 1
    m.free_initial(x)
    m.Equation(x.dt() == -k * x)
    m.options.IMODE = imode
    m.options.EV_TYPE = 2
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    x.value = 3.0 * np.exp(-1.3 * m.time)
    x.value[0] = 1.0
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    return m, k.value[0], np.array(x.value)


@pytest.mark.parametrize("options", [[], ["shooting single"]])
def test_imode8_free_initial_state(no_apmonitor, ext, options):
    # The data are 3 e^{-1.3 t} apart from the first point; exact integration recovers both.
    m, k, x = _est_x0(8, options)
    assert abs(k - 1.3) < 1e-6 and abs(x[0] - 3.0) < 1e-6
    no_apmonitor.assert_clean(m)


def test_imode8_free_initial_lobatto_is_imode5(no_apmonitor, ext):
    m8, k8, x8 = _est_x0(8, ["integrator lobatto"])
    m5, k5, x5 = _est_x0(5)
    assert abs(k8 - k5) < 1e-8 and np.allclose(x8, x5, atol=1e-8)
    assert abs(k5 - PINS["est_x0_i5_n2"]["k"][0]) < 1e-6
    no_apmonitor.assert_clean(m8)
    no_apmonitor.assert_clean(m5)


def test_interior_pin_is_rejected(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = T5
    u, x = _mv_state(m)
    y = m.Var(0.0)
    m.Equation(y == 2 * x)
    m.Connection(x, y, pos1=2, node1=2, pos2=2, node2=2)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
    m.options.IMODE = 9
    m.options.NODES = 3
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert "shooting.interior_pin" in [d["feature"] for d in ei.value.diagnostics]
    no_apmonitor.assert_clean(m)


@pytest.mark.parametrize("imode", [6, 9])
def test_a_tie_of_an_fv_to_itself_is_dropped(no_apmonitor, ext, imode):
    def build(tie):
        m = GEKKO(remote=False)
        m.time = T5
        u, x = _mv_state(m)
        f = m.FV(0.2, lb=-5, ub=5)
        f.STATUS = 1
        if tie:
            # GEKKO's periodic() refuses an FV; this is the same row written by hand.
            m.Connection(f, f, pos1=1, pos2="end")
        m.Minimize((x - f) ** 2 + 0.01 * u**2 + (f - 0.7) ** 2)
        m.options.IMODE = imode
        m.options.NODES = 2
        m.options.SOLVER_EXTENSION = "RUST"
        m.solve(disp=False)
        return m, f.value[0]

    m1, f1 = build(True)
    m0, f0 = build(False)
    assert abs(f1 - f0) < 1e-8
    assert abs(m1.options.OBJFCNVAL - m0.options.OBJFCNVAL) < 1e-10
    assert any("same value" in n for n in m1._rust_result.notes)
    assert not m0._rust_result.notes
    no_apmonitor.assert_clean(m1)
    no_apmonitor.assert_clean(m0)


def _mid_alg(imode, options=()):
    # x' = -x, y = x^2, x_0 free and y(t_2) = 0.25: a boundary-value problem.
    m = GEKKO(remote=False)
    m.time = T5
    x = m.Var(1.0)
    y = m.Var(0.0)
    m.Equation(x.dt() == -x)
    m.Equation(y == x**2)
    m.free_initial(x)
    m.fix(y, pos=2, val=0.25)
    m.options.IMODE = imode
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    return m, np.array(x.value), np.array(y.value)


@pytest.mark.parametrize("shooting", ["single", "multiple"])
def test_imode7_boundary_value_problem(no_apmonitor, ext, shooting):
    m, x, y = _mid_alg(7, [f"shooting {shooting}", "integrator_rtol 1e-11"])
    # x(0.4) = 0.5, so x_0 = 0.5 e^{0.4}.
    assert abs(x[0] - 0.5 * np.exp(0.4)) < 1e-8
    assert np.allclose(x, 0.5 * np.exp(0.4 - T5), atol=1e-8)
    assert np.allclose(y[1:], x[1:] ** 2, atol=1e-8)
    no_apmonitor.assert_clean(m)


def test_imode7_boundary_value_lobatto_is_imode4(no_apmonitor, ext):
    m7, x7, y7 = _mid_alg(7, ["integrator lobatto"])
    m4, x4, y4 = _mid_alg(4)
    assert np.allclose(x7, x4, atol=1e-8) and np.allclose(y7, y4, atol=1e-8)
    ref = PINS["mid_alg_i4_n2"]
    assert np.allclose(x7, ref["x"], atol=1e-6) and np.allclose(y7, ref["y"], atol=1e-6)
    no_apmonitor.assert_clean(m7)
    no_apmonitor.assert_clean(m4)


def test_imode7_pins_must_match_freed_values(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = T5
    x = m.Var(1.0)
    m.Equation(x.dt() == -x)
    m.fix_final(x, 0.5)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    d = [d for d in ei.value.diagnostics if d["feature"] == "shooting.pins_dof"]
    assert d and "0 freed" in d[0]["message"]
    no_apmonitor.assert_clean(m)


# ---- Free variables under shooting (shooting.md §7, A-47) ------------------------------------


def _free_var(m, kind):
    # x' = -x + v, where v is a free variable: a Var only inequalities bound ("ineq"), a Var
    # with bounds ("bounds"), or a Param freed with m.free ("param"); or the same input as an
    # MV with DCOST = 0 ("mv"), which holds u_k over (t_{k-1}, t_k] (A-36).
    m.time = T5
    x = m.Var(0.0)
    if kind == "ineq":
        v = m.Var(0.0)
        m.Equation(v <= 2)
        m.Equation(v >= -2)
    elif kind == "bounds":
        v = m.Var(0.0, lb=-2, ub=2)
    elif kind == "param":
        v = m.Param(0.0, lb=-2, ub=2)
        m.free(v)
    else:
        v = m.MV(0.0, lb=-2, ub=2)
        v.STATUS = 1
        v.DCOST = 0
    m.Equation(x.dt() == -x + v)
    m.Minimize((x - 1) ** 2 + 0.01 * v**2)
    return v, x


def _solve_free(kind, imode, options=()):
    m = GEKKO(remote=False)
    v, x = _free_var(m, kind)
    m.options.IMODE = imode
    m.options.NODES = 2
    m.options.OTOL = 1e-8
    m.options.RTOL = 1e-8
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1, (kind, imode, options)
    return m, np.array(v.value), np.array(x.value)


@pytest.mark.parametrize("kind", ["ineq", "bounds", "param"])
@pytest.mark.parametrize("shooting", ["single", "multiple"])
def test_imode9_free_variable_lobatto_equals_imode6(no_apmonitor, ext, kind, shooting):
    m9, v9, x9 = _solve_free(kind, 9, ["integrator lobatto", f"shooting {shooting}"])
    m6, v6, x6 = _solve_free(kind, 6)
    name = "p1" if kind == "param" else "v2"
    notes = m9._rust_result.notes
    assert any(f"no equation determines '{name}'" in n for n in notes), notes
    assert abs(m9.options.OBJFCNVAL - m6.options.OBJFCNVAL) < 1e-7
    assert np.allclose(v9[1:], v6[1:], atol=1e-5) and np.allclose(x9, x6, atol=1e-6)
    no_apmonitor.assert_clean(m9)
    no_apmonitor.assert_clean(m6)


@pytest.mark.parametrize("kind", ["ineq", "bounds", "param"])
@pytest.mark.parametrize("shooting", ["single", "multiple"])
def test_imode9_free_variable_is_held_like_an_mv(no_apmonitor, ext, kind, shooting):
    opts = [f"shooting {shooting}", "integrator_rtol 1e-11"]
    m, v, x = _solve_free(kind, 9, opts)
    mv, u, xu = _solve_free("mv", 9, opts)
    # v_k acts over (t_{k-1}, t_k]: x_k = v_k + (x_{k-1} - v_k) e^{-h}, the exact solution.
    xa = [0.0]
    for k in range(1, len(T5)):
        xa.append(v[k] + (xa[-1] - v[k]) * np.exp(-(T5[k] - T5[k - 1])))
    assert np.allclose(x, xa, atol=1e-8)
    # The same problem as the MV with DCOST = 0, whose moves act over the same intervals.
    assert abs(m.options.OBJFCNVAL - mv.options.OBJFCNVAL) < 1e-7
    assert np.allclose(v[1:], u[1:], atol=1e-5)
    # Optimal for the exact dynamics: below 2 the gradient of the objective in v_k vanishes.
    assert v[1] > 2 - 1e-6 and v[-1] < 2 - 1e-2
    no_apmonitor.assert_clean(m)
    no_apmonitor.assert_clean(mv)


def _est_rate(imode, options=(), tol=None):
    # x' = -k x with k a parameter freed over the horizon and x measured as exp(-1.3 t).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    k = m.Param(0.5, lb=0.1, ub=5)
    m.free(k)
    x = m.CV(1.0)
    x.FSTATUS = 1
    m.Equation(x.dt() == -k * x)
    m.options.IMODE = imode
    m.options.EV_TYPE = 2
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    x.value = np.exp(-1.3 * m.time)
    if tol is not None:
        m.options.RTOL = m.options.OTOL = tol
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    return m, np.array(k.value), np.array(x.value)


@pytest.mark.parametrize("options", [[], ["shooting single"]])
def test_imode8_freed_parameter_recovers_the_rate(no_apmonitor, ext, options):
    m, k, x = _est_rate(8, options + ["integrator_rtol 1e-11"])
    # Exact data: k_k = 1.3 on every interval, the fit exact. Late intervals, where x is
    # small, pin k weakly: the solver's 1e-6 stop leaves k within 1e-4 there (single shooting).
    assert np.allclose(k[1:], 1.3, atol=1e-4)
    assert np.allclose(x, np.exp(-1.3 * np.array(m.time)), atol=1e-6)
    no_apmonitor.assert_clean(m)


def test_imode8_freed_parameter_lobatto_is_imode5(no_apmonitor, ext):
    # Solved to 1e-10: late intervals pin k weakly, so the default 1e-6 stop leaves it 1e-4
    # from IMODE 5's.
    m8, k8, x8 = _est_rate(8, ["integrator lobatto"], tol=1e-10)
    m5, k5, x5 = _est_rate(5, tol=1e-10)
    assert np.allclose(k8[1:], k5[1:], atol=1e-6) and np.allclose(x8, x5, atol=1e-8)
    no_apmonitor.assert_clean(m8)
    no_apmonitor.assert_clean(m5)


@pytest.mark.parametrize("kind", ["ineq", "param"])
def test_imode7_free_variable_is_rejected(no_apmonitor, ext, kind):
    m = GEKKO(remote=False)
    _free_var(m, kind)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    d = [d for d in ei.value.diagnostics if d["feature"] == "shooting.free_variable"]
    assert d and "no equation determines" in d[0]["message"]
    no_apmonitor.assert_clean(m)


# ---- failures found on the corpus (docs/development/reports/shooting-failures.md) ----------


def _fishing(imode, options=(), n=101):
    # gekko examples, fishing: x' = r x (1 - x/k) - U u, J' = (E - c/x) U u, maximize J(t_f).
    # With u = 1 throughout (the guess) the stock reaches x = 0 at t = 8.33, where c/x is
    # singular; the optimum has a singular arc (u ~ 0.68).
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 10, n)
    u = m.MV(lb=0, ub=1, value=1)
    u.STATUS = 1
    x = m.Var(value=70)
    m.Equation(x.dt() == 0.71 * x * (1 - x / 80.5) - u * 20)
    J = m.Var(value=0)
    Jf = m.FV()
    Jf.STATUS = 1
    m.Connection(Jf, J, pos2="end")
    m.Equation(J.dt() == (1 - 17.5 / x) * u * 20)
    m.Obj(-Jf)
    m.options.IMODE = imode
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1, (imode, options)
    return m


@pytest.mark.parametrize("hessian", ["fd", None])
@pytest.mark.parametrize("integrator", ["lobatto", "radau"])
def test_imode9_fishing_starts_from_the_guesses(no_apmonitor, ext, integrator, hessian):
    # `hessian fd` starts at the guesses, as IMODE 6 does: a single-shooting sweep of the
    # guess (u = 1) hits the singularity (Radau: step-size underflow at t = 8.33; lobatto: a
    # start near x = 0 from which the BFGS solve does not converge). The singular arc needs
    # the integration curvature, which the per-interval differences give (shooting.md §5.4).
    # The default tries the BFGS from the sweep, fails, and retries so (§5.6).
    opts = [f"integrator {integrator}"] + ([f"hessian {hessian}"] if hessian else [])
    m9 = _fishing(9, opts)
    r = m9._rust_result
    assert r.iterations < 60, r.iterations
    assert r.integrator["hessian"] == "fd"
    assert r.integrator["switched"] == (hessian is None)
    if integrator == "lobatto":
        m6 = _fishing(6)
        assert abs(m9.options.OBJFCNVAL - m6.options.OBJFCNVAL) < 1e-7 * abs(m6.options.OBJFCNVAL)
    else:
        # Radau integrates exactly where the collocation step approximates: a better harvest.
        assert m9.options.OBJFCNVAL < -10680
    no_apmonitor.assert_clean(m9)


def _storage(imode, options=()):
    # gekko examples, Energy_Dispatch (second model): one free algebraic variable among
    # store, s_in, recover, s_out and err; the structural matching frees err (declaration
    # order), whose guess 0 makes the consistent store and recover ~70 and store*recover <= 0
    # violated by ~5e3 at the start.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 1, 101)
    renewable = 3 * np.cos(np.pi * m.time / 6 * 24) + 3
    num = len(m.time)
    center = np.ones(num)
    center[0 : int(num / 4)] = 0
    center[-int(num / 4) :] = 0
    renewable *= center
    r = m.Param(renewable)
    dg = m.MV(0, lb=-4, ub=4)
    dg.STATUS = 1
    d = m.Param(-2 * np.sin(2 * np.pi * m.time) + 7)
    g = m.Var(d[0])
    s = m.Var(0, lb=0)
    store = m.Var()
    s_in = m.Var(lb=0)
    recover = m.Var()
    s_out = m.Var(lb=0)
    m.periodic(s)
    eta = 0.85
    m.Minimize(g)
    err = m.CV(0)
    err.STATUS = 1
    err.SPHI = err.SPLO = 0
    err.WSPHI = 1000
    err.WSPLO = 1
    m.Minimize(0.01 * err**2)
    m.Equations(
        [
            g.dt() == dg,
            err == d - g - r + recover / eta - store,
            g + r - d == s_out - s_in,
            store == g + r - d + s_in,
            recover == d - g - r + s_out,
            s.dt() == store - recover / eta,
            store * recover <= 0,
        ]
    )
    m.options.IMODE = imode
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1, (imode, options)
    return m


def test_imode9_free_variable_start_meets_the_guesses(no_apmonitor, ext):
    # The free variable's column starts where the variables it stands for meet their guesses
    # (shooting.md §8), so the start no longer depends on which variable the matching freed:
    # about 100 iterations with either Hessian where it was 250 and more, the IMODE 6
    # objective. ``store * recover <= 0`` is solved in elastic form (complementarity.md), whose
    # penalty rounds (weights 1e2 to 1e4 here) bring the count to about 150 in IMODE 6 and 9.
    m6 = _storage(6)
    for hessian in ["fd", "bfgs"]:
        m9 = _storage(9, ["integrator lobatto", f"hessian {hessian}"])
        assert m9._rust_result.iterations < 200, (hessian, m9._rust_result.iterations)
        assert abs(m9.options.OBJFCNVAL - m6.options.OBJFCNVAL) < 1e-6 * abs(m6.options.OBJFCNVAL)
        no_apmonitor.assert_clean(m9)


def _energy_storage_pair():
    """Energy_Dispatch #2858d03774f2 as frozen before APMonitor solved it (IMODE 6): two
    storages whose store and recover rates satisfy ``store * recover <= 0``."""
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "fixtures/reference/local/imode6/examples_Energy_Dispatch_ipynb.json"
    )
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    return next(e for e in models if e["label"].endswith("#2858d03774f2"))


def _solve_raw(entry, imode, options):
    raw = dict(entry["raw"], remote=False, solver_options=list(options))
    raw["global_options"] = dict(raw["global_options"], IMODE=imode)
    compiled = gekko_rust._native.compile_raw(raw, "solve")
    r = compiled.solve(tol=1e-6, max_iter=1000, log=False)
    return compiled, r


def test_product_inequalities_are_elastic_in_shooting(no_apmonitor):
    # ``store * recover <= 0`` has a zero gradient where both rates vanish, so its multiplier is
    # unbounded there. Solved in elastic form (complementarity.md, "Product inequalities"), the
    # lobatto IMODE 9 solve reaches IMODE 6's objective in under 150 iterations. Before, the
    # BFGS stopped after 483 iterations at 1003.48739, 1.2e-5 above APMonitor (1003.4750075).
    entry = _energy_storage_pair()
    c6, r6 = _solve_raw(entry, 6, [])
    assert r6["success"], r6["message"]
    assert "penalty weight" in r6["message"]
    for options in (["integrator lobatto"], ["integrator lobatto", "hessian fd"]):
        c9, r9 = _solve_raw(entry, 9, ["shooting multiple"] + options)
        assert r9["success"], (options, r9["message"])
        assert r9["iterations"] < 150, (options, r9["iterations"])
        assert abs(r9["objective"] - r6["objective"]) < 1e-7 * abs(r6["objective"]), options
        assert r9["objective"] <= entry["objective"], (options, r9["objective"])
        slots = [x for n, x in zip(c9.variable_names, r9["x"]) if ".elastic" in n]
        assert slots and max(slots) <= 1e-8 and min(slots) >= 0.0
