"""Solve a GEKKO model with the Rust backend and write the results back into it.

The result write-back updates GEKKO entities in memory (integration contracts §9):

* every parameter, variable and intermediate gets ``VALUE`` as a Python list (length 1 in the
  steady-state modes, one value per ``m.time`` point in IMODE 4) and ``value.change = False``;
* the global outputs ``APPSTATUS``, ``SOLVESTATUS``, ``OBJFCNVAL``, ``ITERATIONS`` and
  ``SOLVETIME`` are written, and ``CYCLECOUNT`` is incremented, on success;
* on failure ``APPSTATUS`` and ``SOLVESTATUS`` are set to ``0`` (GEKKO's defaults read as
  success, so they are never left in place), entity values are left untouched, and
  :class:`SolveError` is raised when ``debug >= 1`` (GEKKO raises on ``@error`` the same way);
* ``m._rust_result`` always holds a :class:`RustSolveResult` with the full diagnostics.
"""

from __future__ import annotations

import math
import warnings
from time import perf_counter
from typing import Any

from . import _native
from ._native import ChameleonError, ModelError
from .model_adapter import CV_SET_POINTS_ATTR, MEAS_WINDOWS_ATTR, REF_STARTS_ATTR, extract

#: Iteration log columns (in the order the Rust solver reports them).
LOG_COLUMNS = (
    "iter",
    "objective",
    "inf_pr",
    "inf_du",
    "mu",
    "delta_w",
    "alpha_pr",
    "alpha_du",
    "ls_trials",
    "restoration",
)


class SolveError(ChameleonError):
    """The Rust solver did not converge (raised by :func:`solve` when ``debug >= 1``).

    The full diagnostics are in ``.result`` (and in ``m._chameleon_result`` / ``m._rust_result``).
    """

    def __init__(self, message: str, result: RustSolveResult):
        super().__init__(message)
        self.result = result


class RustSolveResult:
    """Diagnostics of one Rust solve, attached to the model as ``m._rust_result``.

    Attributes: ``status``, ``success``, ``message``, ``objective``, ``iterations``,
    ``solve_time``, ``primal_infeasibility``, ``dual_infeasibility``, ``complementarity``,
    ``scaled_error``, ``x`` / ``variable_names``, ``parameters`` / ``parameter_names``,
    ``intermediates`` / ``intermediate_names`` (NaN for an intermediate that cannot be
    evaluated at the solution; ``intermediates_error`` then names the first such failure, else
    None), ``constraints``, ``constraint_labels``,
    ``lambda_`` (constraint multipliers), ``z_lower``, ``z_upper`` (bound multipliers),
    ``log`` (list of dicts with :data:`LOG_COLUMNS`), ``options`` (what the solver used).
    Dynamic models also have ``time`` and ``trajectories`` (GEKKO name → values on ``time``);
    their ``x``, ``parameters`` and ``intermediates`` belong to the transcribed model, one entry
    per variable, parameter or intermediate per collocation node (``name[k]``, ``name[k.j]``).
    """

    def __init__(self, report: dict, compiled: Any, p: list, options: dict):
        self.status: str = report["status"]
        self.success: bool = bool(report["success"])
        self.message: str = report["message"]
        self.objective: float = report["objective"]
        self.iterations: int = report["iterations"]
        self.solve_time: float = report["solve_time"]
        self.primal_infeasibility: float = report["primal_infeasibility"]
        self.dual_infeasibility: float = report["dual_infeasibility"]
        self.complementarity: float = report["complementarity"]
        self.scaled_error: float = report["scaled_error"]
        self.domain_guards: int = int(report.get("domain_guards", 0))
        self.eliminated_intermediates: int = int(report.get("eliminated_intermediates", 0))
        self.released_equations: list = list(report.get("released_equations", []))
        self.reduction_stats: dict = dict(report.get("reduction_stats", {}))
        self.x: list = list(report["x"])
        self.variable_names: list = list(compiled.variable_names)
        self.aliases: list = [tuple(a) for a in compiled.aliases]
        self.parameters: list = list(p)
        self.parameter_names: list = list(compiled.parameter_names)
        self.intermediates: list = list(report["intermediates"])
        self.intermediates_error: str | None = report.get("intermediates_error")
        self.intermediate_names: list = list(compiled.intermediate_names)
        self.constraints: list = list(report["constraints"])
        self.constraint_labels: list = list(compiled.constraint_labels)
        self.lambda_: list = list(report["lambda"])
        self.z_lower: list = list(report["z_lower"])
        self.z_upper: list = list(report["z_upper"])
        self.log: list = [dict(zip(LOG_COLUMNS, row)) for row in report["log"]]
        self.options: dict = dict(options)
        self.halley_attempted: int = int(report.get("halley_attempted", 0))
        self.halley_accepted: int = int(report.get("halley_accepted", 0))
        self.active_set_stats: dict = dict(report.get("active_set_stats", {}))
        # Dynamic modes (IMODE 4): the time grid and each GEKKO entity's values on it.
        # COLDSTART = 2: (intervals solved one at a time, interval that failed), else None.
        self.cold_start = getattr(compiled, "cold_start", None)
        # Remarks of the transcription that do not change the problem, such as a tie between
        # two copies that are one variable, dropped (shooting-pins.md §3.3).
        self.notes: list = list(getattr(compiled, "notes", []))
        # IMODE 7 (shooting.md): method, integrator steps, rejected steps and Newton iterations
        # on the continuity conditions (multiple shooting); None for the other modes.
        self.integrator: dict | None = report.get("integrator")
        # IMODE 8/9 (shooting-pins.md §5): costates of the problem solved by shooting, GEKKO
        # name of each differential variable → values on t_0 … t_N; None for the other modes.
        self.costates: dict | None = report.get("costates")
        # Integer variables (ADR-0017): nodes, NLP solves, incumbent, best bound and why the
        # branch-and-bound search stopped; None for a model without integer variables.
        self.minlp: dict | None = report.get("minlp")
        # nlp_starts N > 1 (A-51): starts solved, how many converged, which one was kept (0 is
        # the user's) and each start's objective (None where it failed); None otherwise.
        self.multistart: dict | None = report.get("multistart")
        # IMODE 4 retry from the sequential start (A-31): the first attempt's status and
        # iterations, or None when there was no retry.
        self.retry: dict | None = None
        self.time: list | None = None
        self.trajectories: dict = {}
        time = compiled.time
        if time is not None:
            self.time = list(time)
            for name, ix in compiled.trajectory_variables:
                self.trajectories[name] = [self.x[i] for i in ix]
            for name, ix in compiled.trajectory_parameters:
                self.trajectories[name] = [self.parameters[i] for i in ix]
            for name, ix in compiled.trajectory_intermediates:
                self.trajectories[name] = [self.intermediates[i] for i in ix]
            # IMODE 6: an FV/MV chosen by the optimizer takes its values from the solution.
            for name, ix in compiled.trajectory_decisions:
                self.trajectories[name] = [self.x[i] for i in ix]

    def __repr__(self) -> str:
        return (
            f"RustSolveResult(status={self.status!r}, objective={self.objective:.10g}, "
            f"iterations={self.iterations}, solve_time={self.solve_time:.3g}s)"
        )


SolveResult = RustSolveResult


def _option_number(opts: dict, name: str, default: float) -> float:
    v = opts.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ModelError(f"m.options.{name} must be a number, got {v!r}") from None


def solver_options(m: Any) -> dict:
    """The Rust solver settings derived from ``m.options`` (contracts §13 A-12).

    * ``tol = min(RTOL, OTOL)``: the scaled KKT error must be below both tolerances.
    * ``max_iter = MAX_ITER``; ``max_time = MAX_TIME`` (seconds).
    * ``SOLVER`` is ignored: the Rust backend has a single NLP solver (ADR-0005).
    """
    opts = m.options.__dict__
    rtol = _option_number(opts, "RTOL", 1e-6)
    otol = _option_number(opts, "OTOL", 1e-6)
    max_iter = _option_number(opts, "MAX_ITER", 250)
    max_time = _option_number(opts, "MAX_TIME", 1e20)
    tol = min(rtol, otol)
    if not (tol > 0 and math.isfinite(tol)):
        raise ModelError(f"RTOL and OTOL must be positive, got RTOL={rtol}, OTOL={otol}")
    if max_iter < 0 or max_iter != int(max_iter):
        raise ModelError(f"MAX_ITER must be a non-negative integer, got {max_iter}")
    if not max_time > 0:
        raise ModelError(f"MAX_TIME must be positive, got {max_time}")
    return {"tol": tol, "max_iter": int(max_iter), "max_time": max_time}


def _print_log(res: RustSolveResult, compiled: Any) -> None:
    n_free = len(res.variable_names)
    print("-" * 74)
    print(f" chameleon: Rust interior-point solver ({res.options['algorithm']} method)")
    print(f" Variables: {n_free}   Constraints: {compiled.num_constraints}")
    hess = res.options.get("hessian_approximation", "exact")
    hess_note = f" hessian={hess}" if hess != "exact" else ""
    step = res.options.get("step_method", "newton")
    third = res.options.get("third_order", "exact")
    step_note = f" step={step}({third})" if step != "newton" else ""
    print(
        f" Options: tol={res.options['tol']:g} max_iter={res.options['max_iter']}"
        f"{hess_note}{step_note}"
    )
    cold = getattr(compiled, "cold_start", None)
    if cold is not None:
        n, failed = cold
        state = f"stopped at interval {failed}" if failed is not None else "all converged"
        print(f" COLDSTART=2: sequential start over {n} interval(s), {state}")
    for note in res.notes:
        print(f" Note: {note}")
    if res.integrator is not None:
        it = res.integrator
        if "imode" in it:
            print(
                f" IMODE {it['imode']}: solved by {it['method']} ({it['integrations']} horizon"
                f" integrations, {it['steps']} steps, {it['rejected']} rejected)"
            )
        else:
            print(
                f" IMODE 7: integrated by {it['method']} ({it['steps']} steps, {it['rejected']}"
                f" rejected, {it['newton_iterations']} Newton iterations on continuity)"
            )
    if res.minlp is not None:
        b = res.minlp
        inc = "none" if b["incumbent"] is None else f"{b['incumbent']:.10g}"
        print(
            f" Integer variables: {b['integers']}, branch and bound {b['stop']} after"
            f" {b['nodes']} node(s), {b['nlp_solves']} NLP solve(s); incumbent {inc},"
            f" best bound {b['best_bound']:.10g}"
        )
        if b["unresolved"]:
            print(f" {b['unresolved']} node(s) unresolved: the search is not exhaustive")
    if res.multistart is not None:
        ms = res.multistart
        print(
            f" nlp_starts: {ms['starts']} start(s), {ms['converged']} converged; kept start"
            f" {ms['chosen'] + 1}"
        )
    if res.retry is not None:
        rt = res.retry
        start = "solved" if rt["sequential_status"] == "converged" else rt["sequential_status"]
        print(
            f" IMODE 4: first solve ended {rt['first_status']} after {rt['first_iterations']}"
            f" iteration(s); retried once from the sequential start (A-31), start {start}"
        )
    print("-" * 74)
    print(" iter    objective      inf_pr    inf_du   lg(mu)  lg(rg)  alpha_du  alpha_pr  ls")
    for r in res.log:
        lmu = math.log10(r["mu"]) if r["mu"] > 0 else float("-inf")
        lrg = f"{math.log10(r['delta_w']):6.1f}" if r["delta_w"] > 0 else "     -"
        mark = "r" if r["restoration"] else " "
        print(
            f" {r['iter']:4d}{mark} {r['objective']: .7e}  {r['inf_pr']:.2e}  {r['inf_du']:.2e}"
            f"  {lmu:6.1f}  {lrg}  {r['alpha_du']:.2e}  {r['alpha_pr']:.2e}  {r['ls_trials']:2d}"
        )
    print("-" * 74)
    print(f" Status:        {res.status} ({res.message})")
    print(f" Iterations:    {res.iterations}")
    if res.halley_attempted > 0:
        print(f" Higher-order:  {res.halley_accepted}/{res.halley_attempted} accepted")
    print(f" Objective:     {res.objective:.10e}")
    print(f" Primal infeas: {res.primal_infeasibility:.3e}")
    print(f" Dual infeas:   {res.dual_infeasibility:.3e}")
    print(f" Solve time:    {res.solve_time:.4f} s")
    if res.released_equations:
        print(f" Released eqs:  {len(res.released_equations)}")
    print("-" * 74)


def _set_output(m: Any, name: str, value: Any) -> None:
    # Write solver outputs straight into m.options.__dict__ (contracts §9).
    m.options.__dict__[name] = value


def _write_entity_outputs(e: Any, vals: list[float]) -> None:
    """Populate standard GEKKO post-solve output attributes (NEWVAL, LSTVAL, MODEL)."""
    if not vals:
        return
    gtype = e.__dict__.get("type")
    if gtype in ("MV", "FV"):
        e.__dict__["LSTVAL"] = float(vals[0])
        e.__dict__["NEWVAL"] = float(vals[1] if len(vals) > 1 else vals[0])
    elif gtype in ("CV", "SV"):
        e.__dict__["MODEL"] = float(vals[0])
        if gtype == "CV":
            e.__dict__["LSTVAL"] = float(vals[0])


def _write_back(m: Any, res: RustSolveResult) -> None:
    if res.time is not None:
        _write_back_dynamic(m, res)
        return
    values = dict(zip(res.variable_names, res.x))
    values.update(zip(res.parameter_names, res.parameters))
    # A variable merged by Connection(a, b) takes its target's value (A-14).
    values.update({alias: values[target] for alias, target in res.aliases if target in values})
    for e in list(m._parameters) + list(m._variables):
        name = e.__dict__["NAME"]
        if name in values:
            vals = [values[name]]
            e.VALUE = vals
            e.value.change = False
            _write_entity_outputs(e, vals)
    inter = dict(zip(res.intermediate_names, res.intermediates))
    for i in m._intermediates:
        name = i.__dict__["NAME"]
        if name in inter:
            i.value.value = [inter[name]]
            i.value.change = False


def _write_back_dynamic(m: Any, res: RustSolveResult) -> None:
    # Dynamic solve write-back: VALUE holds one value per time point.
    traj = dict(res.trajectories)
    traj.update({alias: traj[target] for alias, target in res.aliases if target in traj})
    for e in list(m._parameters) + list(m._variables):
        name = e.__dict__["NAME"]
        if name in traj:
            vals = list(traj[name])
            e.VALUE = vals
            e.value.change = False
            _write_entity_outputs(e, vals)
    for i in m._intermediates:
        name = i.__dict__["NAME"]
        if name in traj:
            i.value.value = list(traj[name])
            i.value.change = False


def _clear_dropped_meas(m: Any) -> None:
    # Clear MEAS on an entity whose values the user explicitly set so user values win (A-26).
    for v in list(m._parameters) + list(m._variables):
        if (
            v.__dict__.get("MEAS") is not None
            and v.value.__dict__.get("change", False) is not False
        ):
            v.__dict__["MEAS"] = None


def _write_cycle_state(m: Any, compiled: Any, res: RustSolveResult) -> None:
    # Cycling (A-26): refresh CV BIAS, IMODE 5 estimation windows (measurements, priors and the
    # solution at every collocation node, A-27), and IMODE 6 reference trajectory starts
    # (TR_INIT = 1, A-28) for the next cycle.
    biases = dict(compiled.cv_biases)
    for v in m._variables:
        name = v.__dict__["NAME"]
        if name in biases:
            v.__dict__["BIAS"] = biases[name]
    windows = {
        name: {
            "measurements": list(meas),
            "prior": list(prior),
            "solution": [res.x[i] for i in ix],
        }
        for name, meas, prior, ix in compiled.measurement_windows
    }
    if windows:
        m.__dict__[MEAS_WINDOWS_ATTR] = windows
    else:
        m.__dict__.pop(MEAS_WINDOWS_ATTR, None)
    starts = {name: list(s) for name, s in compiled.reference_starts}
    if starts:
        m.__dict__[REF_STARTS_ATTR] = starts
    else:
        m.__dict__.pop(REF_STARTS_ATTR, None)


def solve(
    m: Any,
    disp: bool = True,
    debug: int = 1,
    algorithm: str | None = None,
    linear_solver: str = "auto",
    mu_strategy: str = "adaptive",
    hessian_approximation: str | None = None,
    limited_memory_max_history: int | None = None,
    step_method: str | None = None,
    third_order: str | None = None,
    third_order_history: int | None = None,
    higher_order_gate: str | None = None,
    higher_order_tol: float | None = None,
    higher_order_ratio: float | None = None,
    higher_order_warmup: int | None = None,
    active_set_strategy: str | None = None,
    active_set_max_minor: int | None = None,
    active_set_tol: float | None = None,
    active_set_drop_tol: float | None = None,
    active_set_soc: bool | None = None,
    semi_active_active_tol: float | None = None,
    semi_active_inactive_tol: float | None = None,
    semi_active_enter_tol: float | None = None,
    semi_active_max_switches: int | None = None,
    semi_active_init_inactive: bool | None = None,
) -> RustSolveResult:
    """Solve the GEKKO model ``m`` in Rust (IMODE 1 to 9) and write the results back.

    Equivalent in effect to ``m.solve(disp, debug)``. Never contacts a server; the only files
    it writes are the sensitivity files that ``SENSITIVITY=1`` asks for (IMODE 1 and 3, A-44),
    in ``m.path``.

    Raises :class:`ModelError` (or a subclass) before solving when the model uses anything
    unsupported, and :class:`SolveError` when the solver does not converge and ``debug >= 1``.

    ``algorithm`` is ``"filter"`` (default, robust filter interior-point method with feasibility
    restoration), ``"active-set"`` (reduced-space filter-SQP active-set method),
    ``"semi-active"`` (hybrid interior-point / active-set solver via three-way active /
    semi-active / inactive partitioning), or ``"interim"`` (Phase 3 interior-point oracle;
    ADR-0007). ``None`` honours ``m.solver_options`` (default ``"filter"``).
    ``linear_solver`` is ``"auto"`` (dense up to n + m = 50, sparse above), ``"dense"``,
    ``"sparse"`` (with a threshold-pivoting fallback for zero and small pivots; ADR-0016) or
    ``"sparse-static"`` (the sparse factorization without pivoting).
    ``mu_strategy`` is ``"adaptive"`` (default), ``"adaptive-quality-function"`` or ``"monotone"``.
    ``hessian_approximation`` is ``"exact"`` (default), ``"limited-memory"`` (compact L-BFGS)
    or ``"bfgs"`` (dense damped BFGS); ``None`` honours ``m.solver_options`` (default ``"exact"``).
    ``limited_memory_max_history`` sets the L-BFGS memory length (default 6).
    ``step_method`` is ``"halley-shamanskii"`` (default, 4th-order Halley + Shamanskii
    refinement reusing the Newton KKT factorization), ``"halley"`` (rational/subspace Halley),
    ``"chebyshev"`` (3rd-order Chebyshev corrector), ``"full-halley"`` (midpoint matrix Halley),
    or ``"newton"`` (classic 2nd-order Newton); ``third_order`` is ``"exact"`` (default,
    directional 3rd-order AD), ``"schnabel-frank"`` (zero extra AD sweeps), ``"hosu"``
    (limited-memory PSB-HOSU), or ``"fd"``; ``higher_order_gate`` is ``"adaptive"`` (default),
    ``"always"``, ``"residual"`` or ``"ratio"``.
    ``active_set_strategy`` is ``"hybrid"`` (default), ``"classic"`` or ``"pdas"``;
    ``active_set_max_minor`` caps minor QP iterations per major SQP iteration (default 80);
    ``active_set_tol`` sets the primal active-bound tolerance (default 1e-8);
    ``active_set_drop_tol`` sets the Ψ multiplier drop hysteresis (default 0.1);
    ``active_set_soc`` enables second-order correction on active constraints (default True).
    ``semi_active_active_tol`` (default 1e-3), ``semi_active_inactive_tol`` (default 1e-1),
    ``semi_active_enter_tol`` (default 1e-2), ``semi_active_max_switches`` (default 3), and
    ``semi_active_init_inactive`` (default False) tune the three-way partition in
    ``algorithm="semi-active"``.
    ``None`` honours ``m.solver_options``.
    """
    raw = extract(m)
    compiled = _native.compile_raw(raw, "solve")
    _clear_dropped_meas(m)
    options = solver_options(m)
    p = compiled.parameter_values
    # COLDSTART = 2 ran its interval solves inside compile_raw: their time counts against
    # MAX_TIME and is reported in SOLVETIME (review S-11). Their iterations are per interval,
    # each under MAX_ITER, and are not added to ITERATIONS (they would exceed MAX_ITER).
    _cold_iters, cold_secs = getattr(compiled, "cold_start_used", (0, 0.0))
    extra_kw = dict(
        mu_strategy=mu_strategy,
        hessian_approximation=hessian_approximation,
        limited_memory_max_history=limited_memory_max_history,
        step_method=step_method,
        third_order=third_order,
        third_order_history=third_order_history,
        higher_order_gate=higher_order_gate,
        higher_order_tol=higher_order_tol,
        higher_order_ratio=higher_order_ratio,
        higher_order_warmup=higher_order_warmup,
        active_set_strategy=active_set_strategy,
        active_set_max_minor=active_set_max_minor,
        active_set_tol=active_set_tol,
        active_set_drop_tol=active_set_drop_tol,
        active_set_soc=active_set_soc,
        semi_active_active_tol=semi_active_active_tol,
        semi_active_inactive_tol=semi_active_inactive_tol,
        semi_active_enter_tol=semi_active_enter_tol,
        semi_active_max_switches=semi_active_max_switches,
        semi_active_init_inactive=semi_active_init_inactive,
    )
    report = compiled.solve(
        tol=options["tol"],
        max_iter=options["max_iter"],
        max_time=max(options["max_time"] - cold_secs, 1e-9),
        log=True,
        algorithm=algorithm,
        linear_solver=linear_solver,
        **extra_kw,
    )
    resolved_algo = report.get("algorithm", algorithm or "filter")
    options["algorithm"] = resolved_algo
    options["active_set_strategy"] = report.get(
        "active_set_strategy", active_set_strategy or "hybrid"
    )
    options["hessian_approximation"] = report.get("hessian_approximation", "exact")
    options["step_method"] = report.get("step_method", "halley-shamanskii")
    options["third_order"] = report.get("third_order", "exact")
    retry = None
    if resolved_algo == "filter" and not report["success"]:
        retried = _sequential_retry(
            raw,
            compiled,
            report,
            options,
            linear_solver,
            **extra_kw,
        )
        if retried is not None:
            report, retry = retried
    res = RustSolveResult(report, compiled, p, options)
    res.retry = retry
    res.solve_time += cold_secs
    if retry is not None:
        # ITERATIONS and SOLVETIME count every solve of the retry, not only the last.
        res.iterations += retry["extra_iterations"]
        res.solve_time += retry["extra_solve_time"]
    m._chameleon_result = res
    m._rust_result = res
    if disp:
        _print_log(res, compiled)
    _set_output(m, "ITERATIONS", res.iterations)
    _set_output(m, "SOLVETIME", res.solve_time)
    if res.success and res.intermediates_error:
        # Review R-13: the failed intermediates are written back as NaN (never left stale) and
        # the failure is reported; the solve itself succeeded (drop-in.md, "Intermediates").
        warnings.warn(
            "chameleon: an intermediate could not be evaluated at the solution and is set to "
            f"NaN: {res.intermediates_error}",
            RuntimeWarning,
            stacklevel=2,
        )
    if (
        res.success
        and res.minlp is not None
        and (res.minlp["unresolved"] or res.minlp["stop"] in ("node_limit", "time_limit"))
    ):
        # Review S-10: the incumbent is written back, but the search did not finish.
        warnings.warn(
            "chameleon: branch and bound stopped before the search was exhaustive "
            f"({res.minlp['stop']}, {res.minlp['unresolved']} unresolved node(s)); the integer "
            "solution may not be optimal",
            RuntimeWarning,
            stacklevel=2,
        )
    if res.success:
        _write_back(m, res)
        _write_cycle_state(m, compiled, res)
        if raw.get("cv_set_points"):
            m.__dict__[CV_SET_POINTS_ATTR] = dict(raw["cv_set_points"])
        if _global(raw, "SENSITIVITY", 0) != 0 and res.time is None:
            # Sensitivity files in m.path (A-44); IMODE 1 and 3 only (the lowering rejects the
            # other modes before solving).
            from . import sensitivity

            values = dict(zip(res.variable_names, res.x))
            values.update(zip(res.parameter_names, res.parameters))
            sensitivity.write(m, raw, values)
        _set_output(m, "OBJFCNVAL", res.objective)
        _set_output(m, "APPSTATUS", 1)
        _set_output(m, "SOLVESTATUS", 1)
        _set_output(m, "CYCLECOUNT", int(m.options.__dict__.get("CYCLECOUNT") or 0) + 1)
        # Reset COLDSTART to 0 after a successful cold start (global.rst; A-25).
        if (m.options.__dict__.get("COLDSTART") or 0) >= 1:
            _set_output(m, "COLDSTART", 0)
        if disp:
            print(" Successful solution (chameleon)")
    else:
        _set_output(m, "APPSTATUS", 0)
        _set_output(m, "SOLVESTATUS", 0)
        if debug >= 1:
            after = " after one retry from the sequential start (A-31)" if retry else ""
            raise SolveError(
                f"@error: Solution Not Found (chameleon status '{res.status}': {res.message})"
                f"{after}",
                res,
            )
    return res


def _global(raw: dict, name: str, default: float) -> float:
    try:
        return float(raw.get("global_options", {}).get(name, default))
    except (TypeError, ValueError):
        return default


def _sequential_retry(
    raw: dict,
    compiled: Any,
    report: dict,
    options: dict,
    linear_solver: str,
    **extra_kw: Any,
):
    """IMODE 4 only (assumption A-31): a simulation whose simultaneous solve ends
    ``locally_infeasible`` from GEKKO's starting point is solved once more, starting from the
    interval-by-interval solution that COLDSTART = 2 computes (``gekko_rs_solvers::sequential``).

    The problem is not changed: the sequential start comes from a COLDSTART = 2 compilation of
    the same raw model, and the final solve is the original compiled model's, started from that
    point. Returns ``(report, retry info)`` or None (no retry: other mode or status, COLDSTART
    already 2, or the COLDSTART = 2 compilation does not have the same variables).
    """
    if report["status"] != "locally_infeasible":
        return None
    if int(_global(raw, "IMODE", 3)) != 4 or _global(raw, "COLDSTART", 0) >= 2:
        return None
    # The retry shares the MAX_ITER / MAX_TIME budget with the first solve (review R-14): the
    # sequential start, its solve and the final solve together get what the first solve left.
    iters_left = options["max_iter"] - int(report["iterations"])
    time_left = options["max_time"] - float(report["solve_time"])
    if iters_left <= 0 or not time_left > 0:
        return None
    raw2 = dict(raw, global_options=dict(raw["global_options"], COLDSTART=2, MAX_TIME=time_left))
    t0 = perf_counter()
    seq = _native.compile_raw(raw2, "solve")  # runs the interval-by-interval solves
    seq_time = perf_counter() - t0
    time_left -= seq_time
    if list(seq.variable_names) != list(compiled.variable_names):
        return None
    retry = {
        "first_status": report["status"],
        "first_iterations": report["iterations"],
        "sequential": getattr(seq, "cold_start", None),
        "sequential_status": "time_limit",
        "extra_iterations": 0,
        "extra_solve_time": seq_time,
    }
    if not time_left > 0:
        return report, retry
    kw = dict(
        tol=options["tol"],
        max_iter=iters_left,
        max_time=time_left,
        linear_solver=linear_solver,
        **extra_kw,
    )
    start = seq.solve(log=False, **kw)
    retry["sequential_status"] = start["status"]
    retry["extra_iterations"] = start["iterations"]
    retry["extra_solve_time"] += start["solve_time"]
    kw["max_iter"] = iters_left - int(start["iterations"])
    kw["max_time"] = time_left - float(start["solve_time"])
    if not start["success"] or kw["max_iter"] <= 0 or not kw["max_time"] > 0:
        # The retry failed or used up the budget: keep the first report and say so.
        return report, retry
    second = compiled.solve(x=list(start["x"]), log=True, **kw)
    retry["extra_iterations"] += report["iterations"]
    retry["extra_solve_time"] += report["solve_time"]
    return second, retry


# ---- SOLVER_EXTENSION = "RUST" dispatch (ADR-0005) --------------------------------------------

_ORIGINAL: dict = {}


def _is_rust_ext(m: Any) -> bool:
    ext = m.options.__dict__.get("SOLVER_EXTENSION")
    return isinstance(ext, str) and ext.strip().upper() in ("RUST", "CHAMELEON")


def _is_rust_solve(m: Any) -> bool:
    ext = m.options.__dict__.get("SOLVER_EXTENSION")
    if ext is None or ext == 0:
        return True
    return isinstance(ext, str) and ext.strip().upper() in ("", "RUST", "CHAMELEON")


def install_extension() -> None:
    """Route ``m.solve()`` to the Rust backend when ``m.options.SOLVER_EXTENSION`` is ``"RUST"``
    (or default ``0``) and enable ``tier=`` / ``weight=`` keyword arguments on ``m.Equation`` /
    ``m.Equations``.

    Idempotent.
    """
    import inspect as _inspect

    from gekko import GEKKO

    if _ORIGINAL:
        return
    _ORIGINAL["solve"] = GEKKO.solve
    _ORIGINAL["solver_extension"] = GEKKO.solver_extension
    _ORIGINAL["Equation"] = GEKKO.Equation
    _ORIGINAL["Equations"] = GEKKO.Equations
    orig_solve = GEKKO.solve
    orig_ext = GEKKO.solver_extension
    orig_eq = GEKKO.Equation
    orig_eqs = GEKKO.Equations
    native_tier = "tier" in _inspect.signature(orig_eq).parameters

    def solve_(self, disp=True, debug=1, GUI=False, **kwargs):
        if _is_rust_solve(self):
            # GEKKO.solve passes only `disp` to solver_extension; intercept here so that
            # `debug` keeps its meaning (the patch adds `debug=` to that call instead).
            solve(self, disp=disp, debug=debug)
            return None
        return orig_solve(self, disp=disp, debug=debug, GUI=GUI, **kwargs)

    def solver_extension_(self, disp=True, debug=1):
        if _is_rust_ext(self):
            solve(self, disp=disp, debug=debug)
            return None
        return orig_ext(self, disp=disp)

    def equation_(self, equation, tier=None, weight=1.0):
        if native_tier:
            return orig_eq(self, equation, tier=tier, weight=weight)
        if isinstance(equation, (list, tuple)):
            per_tier = isinstance(tier, (list, tuple)) and len(tier) == len(equation)
            per_weight = isinstance(weight, (list, tuple)) and len(weight) == len(equation)
            out = []
            for idx, eq in enumerate(equation):
                t = tier[idx] if per_tier else tier
                w = weight[idx] if per_weight else weight
                out.append(equation_(self, eq, tier=t, weight=w))
            return out
        eq_obj = orig_eq(self, equation)
        if tier is not None:
            eq_obj.tier = tier
        if weight != 1.0 or tier is not None:
            eq_obj.weight = weight
        return eq_obj

    def equations_(self, eqs, tier=None, weight=1.0):
        if native_tier:
            return orig_eqs(self, eqs, tier=tier, weight=weight)
        per_tier = isinstance(tier, (list, tuple)) and len(tier) == len(eqs)
        per_weight = isinstance(weight, (list, tuple)) and len(weight) == len(eqs)
        out = []
        for idx, eq in enumerate(eqs):
            t = tier[idx] if per_tier else tier
            w = weight[idx] if per_weight else weight
            out.append(equation_(self, eq, tier=t, weight=w))
        return out

    solve_.__doc__ = orig_solve.__doc__
    solve_.__wrapped__ = orig_solve
    solver_extension_.__wrapped__ = orig_ext
    equation_.__doc__ = orig_eq.__doc__
    equation_.__wrapped__ = orig_eq
    equations_.__doc__ = orig_eqs.__doc__
    equations_.__wrapped__ = orig_eqs
    GEKKO.solve = solve_
    GEKKO.solver_extension = solver_extension_
    GEKKO.Equation = equation_
    GEKKO.Equations = equations_


def uninstall_extension() -> None:
    """Undo :func:`install_extension` (restores GEKKO's original methods)."""
    from gekko import GEKKO

    if _ORIGINAL:
        GEKKO.solve = _ORIGINAL.pop("solve")
        GEKKO.solver_extension = _ORIGINAL.pop("solver_extension")
        GEKKO.Equation = _ORIGINAL.pop("Equation")
        GEKKO.Equations = _ORIGINAL.pop("Equations")
