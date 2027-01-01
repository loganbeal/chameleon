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
import os
import warnings
from time import perf_counter
from typing import Any

from . import _native
from ._native import ChameleonError, ModelError
from .model_adapter import (
    BIAS_WARNED_ATTR,
    CV_SET_POINTS_ATTR,
    MEAS_WINDOWS_ATTR,
    REF_STARTS_ATTR,
    WARM_START_ATTR,
    extract,
)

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
    """Diagnostics of one Rust solve, attached to the model as ``m._chameleon_result`` / ``m._rust_result``.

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

    def __init__(self, report: Any, compiled: Any, p: list | None, options: dict):
        is_native = isinstance(report, _native.NativeSolveResult) and isinstance(
            compiled, _native.CompiledModel
        )
        self._native: Any = report if is_native else None
        self._compiled = compiled
        self._cache: dict[str, Any] = {}
        if is_native:
            self.status: str = report.status
            self.success: bool = bool(report.success)
            self.message: str = report.message
            self.objective: float = report.objective
            self.iterations: int = report.iterations
            self.solve_time: float = report.solve_time
            self.primal_infeasibility: float = report.primal_infeasibility
            self.dual_infeasibility: float = report.dual_infeasibility
            self.complementarity: float = report.complementarity
            self.scaled_error: float = report.scaled_error
            self.mu: float = float(report.mu)
            self.domain_guards: int = int(report.domain_guards)
            self.eliminated_intermediates: int = int(report.eliminated_intermediates)
            self.intermediates_error: str | None = report.intermediates_error
            self.halley_attempted: int = int(report.halley_attempted)
            self.halley_accepted: int = int(report.halley_accepted)
            self.integrator: dict | None = report.integrator
            self.costates: dict | None = report.costates
            self.minlp: dict | None = report.minlp
            self.multistart: dict | None = report.multistart
        else:
            self.status = report["status"]
            self.success = bool(report["success"])
            self.message = report["message"]
            self.objective = report["objective"]
            self.iterations = report["iterations"]
            self.solve_time = report["solve_time"]
            self.primal_infeasibility = report["primal_infeasibility"]
            self.dual_infeasibility = report["dual_infeasibility"]
            self.complementarity = report["complementarity"]
            self.scaled_error = report["scaled_error"]
            self.mu = float(report.get("mu", 0.0))
            self.domain_guards = int(report.get("domain_guards", 0))
            self.eliminated_intermediates = int(report.get("eliminated_intermediates", 0))
            self.intermediates_error = report.get("intermediates_error")
            self.halley_attempted = int(report.get("halley_attempted", 0))
            self.halley_accepted = int(report.get("halley_accepted", 0))
            self.integrator = report.get("integrator")
            self.costates = report.get("costates")
            self.minlp = report.get("minlp")
            self.multistart = report.get("multistart")
            self._cache["released_equations"] = list(report.get("released_equations", []))
            self._cache["reduction_stats"] = dict(report.get("reduction_stats", {}))
            self._cache["active_set_stats"] = dict(report.get("active_set_stats", {}))
            self._cache["x"] = list(report["x"])
            self._cache["parameters"] = (
                list(p) if p is not None else list(compiled.parameter_values)
            )
            self._cache["intermediates"] = list(report["intermediates"])
            self._cache["constraints"] = list(report["constraints"])
            self._cache["lambda_"] = list(report["lambda"])
            self._cache["z_lower"] = list(report["z_lower"])
            self._cache["z_upper"] = list(report["z_upper"])
            self._cache["log"] = [dict(zip(LOG_COLUMNS, row)) for row in report["log"]]
        self.aliases: list = [tuple(a) for a in compiled.aliases]
        self.options: dict = dict(options)
        # Dynamic modes (IMODE 4): the time grid and each GEKKO entity's values on it.
        # COLDSTART = 2: (intervals solved one at a time, interval that failed), else None.
        self.cold_start = getattr(compiled, "cold_start", None)
        # Remarks of the transcription that do not change the problem, such as a tie between
        # two copies that are one variable, dropped (shooting-pins.md §3.3).
        self.notes: list = list(getattr(compiled, "notes", []))
        # IMODE 4 retry from the sequential start (A-31): the first attempt's status and
        # iterations, or None when there was no retry.
        self.retry: dict | None = None
        self.imode: int = int(getattr(compiled, "imode", 3))
        self.cv_type: int = int(getattr(compiled, "cv_type", 1))
        self.nodes: int | None = getattr(compiled, "nodes", None)
        self.cv_biases: dict[str, float] = dict(getattr(compiled, "cv_biases", ()))
        time = compiled.time
        self.time: list | None = list(time) if time is not None else None

    @property
    def released_equations(self) -> list:
        val = self._cache.get("released_equations")
        if val is None:
            val = list(self._native.released_equations)
            self._cache["released_equations"] = val
        return val

    @property
    def reduction_stats(self) -> dict:
        val = self._cache.get("reduction_stats")
        if val is None:
            val = dict(self._native.reduction_stats)
            self._cache["reduction_stats"] = val
        return val

    @property
    def active_set_stats(self) -> dict:
        val = self._cache.get("active_set_stats")
        if val is None:
            val = dict(self._native.active_set_stats)
            self._cache["active_set_stats"] = val
        return val

    @property
    def x(self) -> list[float]:
        val = self._cache.get("x")
        if val is None:
            val = list(self._native.x)
            self._cache["x"] = val
        return val

    @property
    def variable_names(self) -> list[str]:
        val = self._cache.get("variable_names")
        if val is None:
            val = list(self._compiled.variable_names)
            self._cache["variable_names"] = val
        return val

    @property
    def parameters(self) -> list[float]:
        val = self._cache.get("parameters")
        if val is None:
            val = list(self._native.parameters)
            self._cache["parameters"] = val
        return val

    @property
    def parameter_names(self) -> list[str]:
        val = self._cache.get("parameter_names")
        if val is None:
            val = list(self._compiled.parameter_names)
            self._cache["parameter_names"] = val
        return val

    @property
    def intermediates(self) -> list[float]:
        val = self._cache.get("intermediates")
        if val is None:
            val = list(self._native.intermediates)
            self._cache["intermediates"] = val
        return val

    @property
    def intermediate_names(self) -> list[str]:
        val = self._cache.get("intermediate_names")
        if val is None:
            val = list(self._compiled.intermediate_names)
            self._cache["intermediate_names"] = val
        return val

    @property
    def constraints(self) -> list[float]:
        val = self._cache.get("constraints")
        if val is None:
            val = list(self._native.constraints)
            self._cache["constraints"] = val
        return val

    @property
    def constraint_labels(self) -> list[str]:
        val = self._cache.get("constraint_labels")
        if val is None:
            val = list(self._compiled.constraint_labels)
            self._cache["constraint_labels"] = val
        return val

    @property
    def lambda_(self) -> list[float]:
        val = self._cache.get("lambda_")
        if val is None:
            val = list(self._native.lambda_)
            self._cache["lambda_"] = val
        return val

    @property
    def z_lower(self) -> list[float]:
        val = self._cache.get("z_lower")
        if val is None:
            val = list(self._native.z_lower)
            self._cache["z_lower"] = val
        return val

    @property
    def z_upper(self) -> list[float]:
        val = self._cache.get("z_upper")
        if val is None:
            val = list(self._native.z_upper)
            self._cache["z_upper"] = val
        return val

    @property
    def log(self) -> list[dict[str, Any]]:
        val = self._cache.get("log")
        if val is None:
            val = [dict(zip(LOG_COLUMNS, row)) for row in self._native.log]
            self._cache["log"] = val
        return val

    @property
    def collocation_time(self) -> list[float] | None:
        if "collocation_time" not in self._cache:
            ct = getattr(self._compiled, "collocation_time", None)
            self._cache["collocation_time"] = list(ct) if ct is not None else None
        return self._cache["collocation_time"]

    @property
    def trajectories(self) -> dict[str, list[float]]:
        val = self._cache.get("trajectories")
        if val is not None:
            return val
        if self.time is None:
            val = {}
        elif self._native is not None:
            val = dict(self._native.grid_trajectories(self._compiled))
        else:
            val = {}
            for name, ix in self._compiled.trajectory_variables:
                val[name] = [self.x[i] for i in ix]
            for name, ix in self._compiled.trajectory_parameters:
                val[name] = [self.parameters[i] for i in ix]
            for name, ix in self._compiled.trajectory_intermediates:
                val[name] = [self.intermediates[i] for i in ix]
            # IMODE 6: an FV/MV chosen by the optimizer takes its values from the solution.
            for name, ix in self._compiled.trajectory_decisions:
                val[name] = [self.x[i] for i in ix]
        self._cache["trajectories"] = val
        return val

    def _steady_values(self) -> tuple[dict[str, float], dict[str, float]]:
        cached = self._cache.get("_steady_values")
        if cached is not None:
            return cached
        if self._native is not None:
            vals, inter = self._native.steady_values(self._compiled)
            cached = (dict(vals), dict(inter))
        else:
            vals = dict(zip(self.variable_names, self.x))
            vals.update(zip(self.parameter_names, self.parameters))
            inter = dict(zip(self.intermediate_names, self.intermediates))
            cached = (vals, inter)
        self._cache["_steady_values"] = cached
        return cached

    def as_numpy(self, field: str) -> Any:
        """Return a solver vector or entity trajectory as a ``float64`` NumPy array.

        For solver vectors (``"x"``, ``"parameters"``, ``"intermediates"``, ``"constraints"``,
        ``"lambda"`` / ``"lambda_"``, ``"z_lower"``, ``"z_upper"``), this reads directly from
        Rust's contiguous IEEE-754 ``<f8`` byte buffer without boxing individual Python floats.
        """
        import numpy as np

        buf_methods = {
            "x": "x_bytes",
            "parameters": "parameters_bytes",
            "intermediates": "intermediates_bytes",
            "constraints": "constraints_bytes",
            "lambda": "lambda_bytes",
            "lambda_": "lambda_bytes",
            "z_lower": "z_lower_bytes",
            "z_upper": "z_upper_bytes",
        }
        method = buf_methods.get(field)
        if method is not None:
            if self._native is not None:
                raw = getattr(self._native, method)()
                return np.frombuffer(raw, dtype="<f8").copy()
            attr = "lambda_" if field == "lambda" else field
            return np.asarray(getattr(self, attr), dtype=np.float64)
        if field == "time":
            if self.time is None:
                raise KeyError("time")
            return np.asarray(self.time, dtype=np.float64)
        if field == "collocation_time":
            if self.collocation_time is None:
                raise KeyError("collocation_time")
            return np.asarray(self.collocation_time, dtype=np.float64)
        if field in self.trajectories:
            return np.asarray(self.trajectories[field], dtype=np.float64)
        raise KeyError(f"Unknown result field or trajectory {field!r}")

    @property
    def biased_trajectories(self) -> dict[str, list[float]]:
        """Biased CV predictions ``y(t) + BIAS`` on ``self.time`` (matching ``CV.PRED``)."""
        cached = self._cache.get("biased_trajectories")
        if cached is not None:
            return cached
        out: dict[str, list[float]] = {}
        if self.time is not None:
            for name, bias in self.cv_biases.items():
                if name in self.trajectories:
                    out[name] = [v + bias for v in self.trajectories[name]]
        else:
            vals, _ = self._steady_values()
            for name, bias in self.cv_biases.items():
                if name in vals:
                    out[name] = [vals[name] + bias]
        self._cache["biased_trajectories"] = out
        return out

    @property
    def reference_trajectories(self) -> dict[str, dict[str, Any]]:
        """Controlled CV reference trajectories on ``self.time``.

        Each entry contains ``cv_type`` (``1`` = ℓ₁ dead-band using ``sphi``/``splo``;
        ``2`` = ℓ₂ squared error using ``sp``), ``active`` (tuple of the trajectory keys that
        entered the objective: ``("sphi", "splo")`` or ``("sp",)``), and the trajectories
        ``sp``, ``sphi``, ``splo``.

        All values are in the biased units of the objective (matching ``CV.PRED`` /
        ``biased_trajectories``) so they can be plotted directly together.
        """
        cached = self._cache.get("reference_trajectories")
        if cached is not None:
            return cached
        out: dict[str, dict[str, Any]] = {}
        active = ("sp",) if self.cv_type == 2 else ("sphi", "splo")
        for name, refs in getattr(self._compiled, "reference_trajectories", ()):
            sp, sphi, splo = refs
            out[name] = {
                "cv_type": self.cv_type,
                "active": active,
                "sp": list(sp),
                "sphi": list(sphi),
                "splo": list(splo),
            }
        self._cache["reference_trajectories"] = out
        return out

    @property
    def tracking_errors(self) -> dict[str, dict[str, Any]]:
        """Per-CV control tracking errors on ``self.time`` for plotting and tuning.

        Each entry contains ``cv_type``, ``active`` (``("sp_error",)`` for ``CV_TYPE=2`` or
        ``("upper_violation", "lower_violation")`` for ``CV_TYPE=1``), ``bias``,
        ``sp_error`` (``pred - sp``), ``upper_violation`` (``max(0, pred - sphi)``), and
        ``lower_violation`` (``max(0, splo - pred)``).
        """
        cached = self._cache.get("tracking_errors")
        if cached is not None:
            return cached
        out: dict[str, dict[str, Any]] = {}
        biased = self.biased_trajectories
        active = ("sp_error",) if self.cv_type == 2 else ("upper_violation", "lower_violation")
        for name, refs in self.reference_trajectories.items():
            pred = biased.get(name)
            if pred is None:
                continue
            sp, sphi, splo = refs["sp"], refs["sphi"], refs["splo"]
            out[name] = {
                "cv_type": self.cv_type,
                "active": active,
                "bias": self.cv_biases.get(name, 0.0),
                "sp_error": [y - r for y, r in zip(pred, sp)],
                "upper_violation": [max(0.0, y - hi) for y, hi in zip(pred, sphi)],
                "lower_violation": [max(0.0, lo - y) for y, lo in zip(pred, splo)],
            }
        self._cache["tracking_errors"] = out
        return out

    @property
    def mhe_windows(self) -> dict[str, dict[str, Any]]:
        """IMODE 5/8 MHE estimation windows (measurements, priors, estimates, and errors).

        Includes both full collocation-node arrays and grid-point arrays so measurement vs.
        model fit and residuals can be plotted directly.
        """
        cached = self._cache.get("mhe_windows")
        if cached is not None:
            return cached
        out: dict[str, dict[str, Any]] = {}
        step = max((self.nodes or 2) - 1, 1)
        for name, meas, prior, ix in getattr(self._compiled, "measurement_windows", ()):
            m_list = list(meas)
            p_list = list(prior)
            s_list = [self.x[i] for i in ix]
            m_err = [s - m if not math.isnan(m) else float("nan") for s, m in zip(s_list, m_list)]
            p_err = [s - p if not math.isnan(p) else float("nan") for s, p in zip(s_list, p_list)]
            out[name] = {
                "collocation_time": list(self.collocation_time or []),
                "measurements": m_list,
                "prior": p_list,
                "solution": s_list,
                "measurement_error": m_err,
                "model_error": p_err,
                "grid_measurements": m_list[::step],
                "grid_prior": p_list[::step],
                "grid_solution": s_list[::step],
                "grid_measurement_error": m_err[::step],
                "grid_model_error": p_err[::step],
            }
        self._cache["mhe_windows"] = out
        return out

    @property
    def collocation_trajectories(self) -> dict[str, list[float]]:
        """Every variable's values at every collocation node (aligned with ``collocation_time``)."""
        cached = self._cache.get("collocation_trajectories")
        if cached is not None:
            return cached
        out: dict[str, list[float]] = {}
        for name, ix in getattr(self._compiled, "collocation_variables", ()):
            out[name] = [self.x[i] for i in ix]
        self._cache["collocation_trajectories"] = out
        return out

    @property
    def collocation_derivatives(self) -> dict[str, list[float]]:
        """Time derivatives ``dx/dt`` at every collocation node after ``t_0`` (replaces ``.dxdt``)."""
        cached = self._cache.get("collocation_derivatives")
        if cached is not None:
            return cached
        out: dict[str, list[float]] = {}
        for name, ix in getattr(self._compiled, "derivative_nodes", ()):
            out[name] = [self.x[i] for i in ix]
        self._cache["collocation_derivatives"] = out
        return out

    @property
    def derivatives(self) -> dict[str, list[float]]:
        """Grid-point time derivatives ``dx/dt`` on ``self.time`` (``NaN`` at ``t_0``)."""
        cached = self._cache.get("derivatives")
        if cached is not None:
            return cached
        out: dict[str, list[float]] = {}
        step = max((self.nodes or 2) - 1, 1)
        for name, vals in self.collocation_derivatives.items():
            # Each interval k = 1..N has `step` nodes after t_{k-1}; the grid point t_k is last.
            out[name] = [float("nan")] + vals[step - 1 :: step]
        self._cache["derivatives"] = out
        return out

    @property
    def entity_duals(self) -> dict[str, dict[str, list[float]]]:
        """Per-entity bound multipliers (shadow prices / reduced costs) shaped like ``VALUE``."""
        cached = self._cache.get("entity_duals")
        if cached is not None:
            return cached
        out: dict[str, dict[str, list[float]]] = {}
        if self.time is not None:
            for name, ix in list(self._compiled.trajectory_variables) + list(
                self._compiled.trajectory_decisions
            ):
                out[name] = {
                    "z_lower": [self.z_lower[i] for i in ix],
                    "z_upper": [self.z_upper[i] for i in ix],
                }
        else:
            for i, name in enumerate(self.variable_names):
                out[name] = {"z_lower": [self.z_lower[i]], "z_upper": [self.z_upper[i]]}
        self._cache["entity_duals"] = out
        return out

    @property
    def equation_multipliers(self) -> dict[str, float]:
        """Constraint multipliers keyed by constraint label (replaces ``lam.txt``)."""
        cached = self._cache.get("equation_multipliers")
        if cached is not None:
            return cached
        out = dict(zip(self.constraint_labels, self.lambda_))
        self._cache["equation_multipliers"] = out
        return out

    @property
    def equation_residuals(self) -> dict[str, float]:
        """Constraint values keyed by constraint label."""
        cached = self._cache.get("equation_residuals")
        if cached is not None:
            return cached
        out = dict(zip(self.constraint_labels, self.constraints))
        self._cache["equation_residuals"] = out
        return out

    def infeasibilities(self, top: int = 20, tol: float = 1e-6) -> list[dict[str, Any]]:
        """Worst violated constraints and variable bounds (replaces ``infeasibilities.txt``)."""
        items: list[dict[str, Any]] = []
        c_bounds = self._compiled.constraint_bounds
        for idx, (label, val, (lo, hi)) in enumerate(
            zip(self.constraint_labels, self.constraints, c_bounds)
        ):
            viol = 0.0
            if math.isfinite(lo) and val < lo:
                viol = max(viol, lo - val)
            if math.isfinite(hi) and val > hi:
                viol = max(viol, val - hi)
            if math.isnan(val) or viol > tol:
                items.append(
                    {
                        "kind": "constraint",
                        "index": idx,
                        "name": label,
                        "value": val,
                        "lower": lo,
                        "upper": hi,
                        "violation": float("inf") if math.isnan(val) else viol,
                    }
                )
        v_bounds = self._compiled.variable_bounds
        for idx, (name, val, (lo, hi)) in enumerate(zip(self.variable_names, self.x, v_bounds)):
            viol = 0.0
            if math.isfinite(lo) and val < lo:
                viol = max(viol, lo - val)
            if math.isfinite(hi) and val > hi:
                viol = max(viol, val - hi)
            if math.isnan(val) or viol > tol:
                items.append(
                    {
                        "kind": "bound",
                        "index": idx,
                        "name": name,
                        "value": val,
                        "lower": lo,
                        "upper": hi,
                        "violation": float("inf") if math.isnan(val) else viol,
                    }
                )
        items.sort(key=lambda r: r["violation"], reverse=True)
        return items[:top] if top > 0 else items

    @property
    def objective_breakdown(self) -> dict[str, Any]:
        """Exact breakdown of ``objective`` by category (CV, MV, estimation, user objectives)."""
        cached = self._cache.get("objective_breakdown")
        if cached is not None:
            return cached
        by_category: dict[str, float] = {}
        terms: list[dict[str, Any]] = []
        total = 0.0
        try:
            if self._native is not None:
                raw_terms = self._native.objective_terms(self._compiled)
            else:
                raw_terms = self._compiled.evaluate_objective_terms(self.x, self.parameters)
        except Exception:
            raw_terms = []
        for label, source, val in raw_terms:
            src = (source or "").upper()
            if (
                src in ("SP", "WSP", "SPHI", "SPLO", "WSPHI", "WSPLO", "CV_TYPE=1", "CV_TYPE=2")
                or "SET POINT" in src
            ):
                cat = "cv_setpoint"
            elif src in ("WMEAS", "WMODEL", "EV_TYPE=1", "EV_TYPE=2"):
                cat = "cv_estimation"
            elif src == "DCOST":
                cat = "mv_dcost"
            elif src == "IRV":
                cat = "mv_irv"
            elif src == "COST":
                cat = "entity_cost"
            elif label.startswith("objective"):
                cat = "user_objective"
            else:
                cat = source or "other"
            by_category[cat] = by_category.get(cat, 0.0) + val
            terms.append({"label": label, "source": source, "category": cat, "value": val})
            total += val
        out = {"total": total, "by_category": by_category, "terms": terms}
        self._cache["objective_breakdown"] = out
        return out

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
    n_free = compiled.num_variables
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
    if res.imode in (3, 6, 9) and (res.reference_trajectories or res.cv_biases):
        if res.cv_type == 2:
            print(" CV objective:  CV_TYPE=2 (2-norm squared error: SP / WSP -> TR_SP)")
        else:
            print(
                " CV objective:  CV_TYPE=1 (1-norm dead-band: SPHI, SPLO / WSPHI, WSPLO -> TR_HI, TR_LO)"
            )
        for name, bias in res.cv_biases.items():
            if abs(bias) > 1e-12:
                print(
                    f" CV bias:       {name} BIAS={bias:+.6g} "
                    f"({name}.value is unbiased model; {name}.PRED = value + BIAS tracks SP)"
                )
    print("-" * 74)


def _set_output(m: Any, name: str, value: Any) -> None:
    # Write solver outputs straight into m.options.__dict__ (contracts §9).
    m.options.__dict__[name] = value


def _capture_pre_values(m: Any) -> dict[str, float]:
    """First numeric value of each parameter/variable before write-back (for LSTVAL)."""
    out: dict[str, float] = {}
    for e in list(m._parameters) + list(m._variables):
        name = e.__dict__["NAME"]
        raw_v = e.__dict__["VALUE"].value
        try:
            if isinstance(raw_v, (list, tuple)):
                if raw_v:
                    out[name] = float(raw_v[0])
            elif hasattr(raw_v, "tolist") and getattr(raw_v, "ndim", 0) > 0:
                lst = raw_v.tolist()
                if lst:
                    out[name] = float(lst[0])
            else:
                out[name] = float(raw_v)
        except (TypeError, ValueError):
            pass
    return out


def _is_active_interior(val: float, lower: Any, upper: Any) -> int:
    if lower is not None:
        try:
            lo = float(lower)
            if math.isfinite(lo) and val <= lo + 1e-6 * max(1.0, abs(lo)):
                return 0
        except (TypeError, ValueError):
            pass
    if upper is not None:
        try:
            hi = float(upper)
            if math.isfinite(hi) and val >= hi - 1e-6 * max(1.0, abs(hi)):
                return 0
        except (TypeError, ValueError):
            pass
    return 1


def _write_entity_outputs(m: Any, res: RustSolveResult, pre_values: dict[str, float]) -> None:
    """Populate GEKKO per-entity output attributes (NEWVAL, NXTVAL, LSTVAL, PRED, DPRED, AWS,
    MODEL, and CV reference trajectories TR_SP / TR_HI / TR_LO)."""
    is_dynamic = res.time is not None
    is_mhe = res.imode in (5, 8)
    is_control = res.imode in (3, 6, 9)
    if is_dynamic:
        traj = dict(res.trajectories)
        traj.update({alias: traj[target] for alias, target in res.aliases if target in traj})
    else:
        scalars, _ = res._steady_values()
        scalars = dict(scalars)
        scalars.update(
            {alias: scalars[target] for alias, target in res.aliases if target in scalars}
        )
        traj = {k: [v] for k, v in scalars.items()}
    refs_map = res.reference_trajectories if (is_dynamic and is_control) else {}

    for e in list(m._parameters) + list(m._variables):
        d = e.__dict__
        gtype = d.get("type")
        if gtype not in ("FV", "MV", "SV", "CV"):
            continue
        name = d["NAME"]
        vals = traj.get(name)
        if not vals:
            continue
        if gtype == "FV":
            newval = vals[-1] if is_mhe else (vals[1] if len(vals) > 1 else vals[0])
            d["NEWVAL"] = newval
            d["LSTVAL"] = pre_values.get(name, vals[0])
        elif gtype == "MV":
            lstval = vals[0] if is_dynamic else pre_values.get(name, vals[0])
            newval = vals[-1] if is_mhe else (vals[1] if len(vals) > 1 else vals[0])
            nxtval = vals[2] if len(vals) > 2 else vals[-1]
            d["LSTVAL"] = lstval
            d["NEWVAL"] = newval
            d["NXTVAL"] = nxtval
            d["PRED"] = list(vals) if is_dynamic else vals[0]
            d["DPRED"] = (
                [vals[k] - vals[k - 1] for k in range(1, len(vals))]
                if len(vals) > 1
                else [newval - lstval]
            )
            status_on = bool(d.get("STATUS") or 0)
            d["AWS"] = (
                _is_active_interior(newval, d.get("LOWER"), d.get("UPPER")) if status_on else 0
            )
        elif gtype == "SV":
            d["MODEL"] = vals[-1] if is_mhe else vals[0]
            d["PRED"] = list(vals) if is_dynamic else vals[0]
        elif gtype == "CV":
            bias = float(res.cv_biases.get(name, d.get("BIAS") or 0.0)) if is_control else 0.0
            d["MODEL"] = vals[-1] if is_mhe else vals[0]
            d["PRED"] = [v + bias for v in vals] if is_dynamic else (vals[0] + bias)
            d["LSTVAL"] = vals[0]
            refs = refs_map.get(name)
            if refs is not None:
                if res.cv_type == 2:
                    d["TR_SP"] = list(refs["sp"])
                    d["TR_HI"] = None
                    d["TR_LO"] = None
                else:
                    d["TR_SP"] = None
                    d["TR_HI"] = list(refs["sphi"])
                    d["TR_LO"] = list(refs["splo"])
            else:
                d["TR_SP"] = None
                d["TR_HI"] = None
                d["TR_LO"] = None


def _warn_cv_option_mismatches(raw: dict) -> None:
    """Warn when a controlled CV sets setpoint/weight options inactive for the chosen CV_TYPE."""
    imode = int(_global(raw, "IMODE", 3.0))
    if imode not in (3, 6, 9) or _global(raw, "COLDSTART", 0.0) >= 1.0:
        return
    cv_type = 2 if _global(raw, "CV_TYPE", 1.0) == 2.0 else 1
    cyclecount = int(_global(raw, "CYCLECOUNT", 0.0))
    for v in raw.get("variables", ()):
        if v.get("class") != "CV":
            continue
        opts = v.get("options") or {}
        status = opts.get("STATUS", 0)
        try:
            if float(status) == 0.0:
                continue
        except (TypeError, ValueError):
            continue
        name = v.get("name", "cv")
        if cv_type == 1:
            ignored = [k for k in ("SP", "WSP") if k in opts]
            if ignored:
                joined = ", ".join(ignored)
                warnings.warn(
                    f"chameleon: CV '{name}' sets {joined}, which is ignored when "
                    "m.options.CV_TYPE=1 (1-norm dead-band uses SPHI/SPLO and WSPHI/WSPLO). "
                    "Set m.options.CV_TYPE = 2 to track SP, or set both SPHI and SPLO for a "
                    "1-norm dead-band.",
                    UserWarning,
                    stacklevel=3,
                )
            has_hi = "SPHI" in opts
            has_lo = "SPLO" in opts
            if cyclecount == 0 and (has_hi != has_lo):
                set_name = "SPHI" if has_hi else "SPLO"
                missing_name = "SPLO" if has_hi else "SPHI"
                missing_val = "-1e20" if has_hi else "1e20"
                warnings.warn(
                    f"chameleon: CV '{name}' sets {set_name} without {missing_name} under "
                    "m.options.CV_TYPE=1 on the first solve. GEKKO 1.3.3 requires both SPHI and "
                    "SPLO to activate the 1-norm dead-band on cycle 0 (otherwise it tracks the "
                    f"initial value). Set both SPHI and SPLO (e.g. {missing_name}={missing_val} "
                    "for one-sided control), or set m.options.CV_TYPE = 2 with SP.",
                    UserWarning,
                    stacklevel=3,
                )
        else:
            ignored = [k for k in ("SPHI", "SPLO", "WSPHI", "WSPLO", "TR_OPEN") if k in opts]
            if ignored:
                joined = ", ".join(ignored)
                warnings.warn(
                    f"chameleon: CV '{name}' sets {joined}, which is ignored when "
                    "m.options.CV_TYPE=2 (2-norm squared error uses SP and WSP). Set "
                    "m.options.CV_TYPE = 1 for a 1-norm dead-band, or set SP/WSP for 2-norm "
                    "tracking.",
                    UserWarning,
                    stacklevel=3,
                )


def _warn_cv_bias(m: Any, res: RustSolveResult) -> None:
    """Emit a once-per-CV UserWarning when a controlled CV first acquires nonzero BIAS."""
    if not res.success or res.imode not in (3, 6, 9) or not res.cv_biases:
        return
    warned = m.__dict__.get(BIAS_WARNED_ATTR)
    if not isinstance(warned, set):
        warned = set()
        m.__dict__[BIAS_WARNED_ATTR] = warned
    for name, bias in res.cv_biases.items():
        if abs(bias) > 1e-12 and name not in warned:
            warned.add(name)
            traj_attr = f"{name}.TR_SP" if res.cv_type == 2 else f"{name}.TR_HI / {name}.TR_LO"
            warnings.warn(
                f"chameleon: CV '{name}' has nonzero BIAS ({bias:+.6g}) from MEAS. "
                f"'{name}.value' holds the unbiased model prediction (satisfying the model "
                f"equations), while '{name}.PRED' (= {name}.value + {name}.BIAS) is the biased "
                f"prediction that tracks SP/SPHI/SPLO and aligns with {traj_attr}.",
                UserWarning,
                stacklevel=3,
            )


def _write_back(m: Any, res: RustSolveResult) -> None:
    if res.time is not None:
        _write_back_dynamic(m, res)
        return
    base_values, inter = res._steady_values()
    values = dict(base_values)
    # A variable merged by Connection(a, b) takes its target's value (A-14).
    values.update({alias: values[target] for alias, target in res.aliases if target in values})
    for e in list(m._parameters) + list(m._variables):
        name = e.__dict__["NAME"]
        if name in values:
            e.VALUE = [values[name]]
            e.value.change = False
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
            e.VALUE = list(traj[name])
            e.value.change = False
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
    if res._native is not None:
        windows = dict(res._native.measurement_windows_state(compiled))
    else:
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
    if res._native is not None:
        m.__dict__[WARM_START_ATTR] = res._native.to_warm_start(compiled)
    else:
        m.__dict__[WARM_START_ATTR] = {
            "collocation_nodes": dict(res.collocation_trajectories),
            "collocation_derivatives": dict(res.collocation_derivatives),
            "x": list(res.x),
            "lambda": list(res.lambda_),
            "z_lower": list(res.z_lower),
            "z_upper": list(res.z_upper),
            "mu": res.mu,
        }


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
    state_file: bool | str | os.PathLike[str] | None = None,
    state_format: str | None = None,
) -> RustSolveResult:
    """Solve the GEKKO model ``m`` in Rust (IMODE 1 to 9) and write the results back.

    Equivalent in effect to ``m.solve(disp, debug)``. Never contacts a server; the only files
    it writes are the sensitivity files that ``SENSITIVITY=1`` asks for (IMODE 1 and 3, A-44),
    in ``m.path``, and an optional cycle state file when ``state_file`` is given.

    Raises :class:`ModelError` (or a subclass) before solving when the model uses anything
    unsupported, and :class:`SolveError` when the solver does not converge and ``debug >= 1``.

    ``state_file`` enables cross-process MPC/MHE state persistence: pass ``True`` to use
    ``./<model_name>.gkstate`` (binary by default, or ``.json`` when ``state_format="json"``) in
    the current working directory, or pass an explicit file path or directory (``.json``
    automatically selects human-readable JSON). When ``CYCLECOUNT == 0`` and ``COLDSTART == 0``
    and the file exists, it is loaded before solving (preserving freshly set ``MEAS``, ``SP``,
    and bounds); after a successful solve, the updated state is written atomically.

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
    resolved_state_path: str | None = None
    if state_file:
        from .state import default_state_path, load_state

        raw_path = None if state_file is True else state_file
        resolved_state_path = default_state_path(m, path=raw_path, fmt=state_format)
        if (
            int(m.options.__dict__.get("CYCLECOUNT") or 0) == 0
            and int(m.options.__dict__.get("COLDSTART") or 0) == 0
        ):
            load_state(m, path=resolved_state_path, missing_ok=True, fmt=state_format)
    raw = extract(m, binary_arrays=True)
    compiled = _native.compile_raw(raw, "solve")
    _warn_cv_option_mismatches(raw)
    _clear_dropped_meas(m)
    options = solver_options(m)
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
    use_native = isinstance(compiled, _native.CompiledModel)
    solve_fn = compiled.solve_native if use_native else compiled.solve
    report = solve_fn(
        tol=options["tol"],
        max_iter=options["max_iter"],
        max_time=max(options["max_time"] - cold_secs, 1e-9),
        log=True,
        algorithm=algorithm,
        linear_solver=linear_solver,
        **extra_kw,
    )
    if isinstance(report, dict):
        resolved_algo = report.get("algorithm", algorithm or "filter")
        options["algorithm"] = resolved_algo
        options["active_set_strategy"] = report.get(
            "active_set_strategy", active_set_strategy or "hybrid"
        )
        options["hessian_approximation"] = report.get("hessian_approximation", "exact")
        options["step_method"] = report.get("step_method", "halley-shamanskii")
        options["third_order"] = report.get("third_order", "exact")
        report_ok = bool(report["success"])
    else:
        resolved_algo = report.algorithm
        options["algorithm"] = resolved_algo
        options["active_set_strategy"] = report.active_set_strategy
        options["hessian_approximation"] = report.hessian_approximation
        options["step_method"] = report.step_method
        options["third_order"] = report.third_order
        report_ok = bool(report.success)
    retry = None
    if resolved_algo == "filter" and not report_ok:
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
    res = RustSolveResult(report, compiled, None, options)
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
        pre_values = _capture_pre_values(m)
        _write_back(m, res)
        _write_cycle_state(m, compiled, res)
        _write_entity_outputs(m, res, pre_values)
        _warn_cv_bias(m, res)
        if raw.get("cv_set_points"):
            m.__dict__[CV_SET_POINTS_ATTR] = dict(raw["cv_set_points"])
        if _global(raw, "SENSITIVITY", 0) != 0 and res.time is None:
            # Sensitivity files in m.path (A-44); IMODE 1 and 3 only (the lowering rejects the
            # other modes before solving).
            from . import sensitivity

            values, _ = res._steady_values()
            sensitivity.write(m, raw, values)
        _set_output(m, "OBJFCNVAL", res.objective)
        _set_output(m, "APPSTATUS", 1)
        _set_output(m, "SOLVESTATUS", 1)
        _set_output(m, "CYCLECOUNT", int(m.options.__dict__.get("CYCLECOUNT") or 0) + 1)
        # Reset COLDSTART to 0 after a successful cold start (global.rst; A-25).
        if (m.options.__dict__.get("COLDSTART") or 0) >= 1:
            _set_output(m, "COLDSTART", 0)
        if resolved_state_path is not None:
            from .state import save_state

            save_state(m, path=resolved_state_path, fmt=state_format)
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


def _rep_field(report: Any, key: str) -> Any:
    return report[key] if isinstance(report, dict) else getattr(report, key)


def _sequential_retry(
    raw: dict,
    compiled: Any,
    report: Any,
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
    rep_status = _rep_field(report, "status")
    rep_iters = int(_rep_field(report, "iterations"))
    rep_time = float(_rep_field(report, "solve_time"))
    if rep_status != "locally_infeasible":
        return None
    if int(_global(raw, "IMODE", 3)) != 4 or _global(raw, "COLDSTART", 0) >= 2:
        return None
    # The retry shares the MAX_ITER / MAX_TIME budget with the first solve (review R-14): the
    # sequential start, its solve and the final solve together get what the first solve left.
    iters_left = options["max_iter"] - rep_iters
    time_left = options["max_time"] - rep_time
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
        "first_status": rep_status,
        "first_iterations": rep_iters,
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
    seq_solve = seq.solve_native if isinstance(seq, _native.CompiledModel) else seq.solve
    start = seq_solve(log=False, **kw)
    start_status = _rep_field(start, "status")
    start_iters = int(_rep_field(start, "iterations"))
    start_time = float(_rep_field(start, "solve_time"))
    start_ok = bool(_rep_field(start, "success"))
    retry["sequential_status"] = start_status
    retry["extra_iterations"] = start_iters
    retry["extra_solve_time"] += start_time
    kw["max_iter"] = iters_left - start_iters
    kw["max_time"] = time_left - start_time
    if not start_ok or kw["max_iter"] <= 0 or not kw["max_time"] > 0:
        # The retry failed or used up the budget: keep the first report and say so.
        return report, retry
    want_native = not isinstance(report, dict) and isinstance(compiled, _native.CompiledModel)
    compiled_solve = compiled.solve_native if want_native else compiled.solve
    second = compiled_solve(x=list(_rep_field(start, "x")), log=True, **kw)
    retry["extra_iterations"] += rep_iters
    retry["extra_solve_time"] += rep_time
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

    def solve_(self, disp=True, debug=1, GUI=False, state_file=None, state_format=None, **kwargs):
        if _is_rust_solve(self):
            # GEKKO.solve passes only `disp` to solver_extension; intercept here so that
            # `debug` keeps its meaning (the patch adds `debug=` to that call instead).
            solve(
                self,
                disp=disp,
                debug=debug,
                state_file=state_file,
                state_format=state_format,
            )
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

    from .state import (
        export_state as _export_state,
        import_state as _import_state,
        load_state as _load_state,
        save_state as _save_state,
    )

    _state_methods = {
        "save_state": _save_state,
        "load_state": _load_state,
        "export_state": _export_state,
        "import_state": _import_state,
    }
    _ORIGINAL["_added_state_methods"] = []
    for attr_name, fn in _state_methods.items():
        if not hasattr(GEKKO, attr_name):
            setattr(GEKKO, attr_name, fn)
            _ORIGINAL["_added_state_methods"].append(attr_name)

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
        for attr_name in _ORIGINAL.pop("_added_state_methods", ()):
            if hasattr(GEKKO, attr_name):
                delattr(GEKKO, attr_name)
