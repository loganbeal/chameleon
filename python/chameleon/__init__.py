"""Chameleon: a fast, drop-in Rust-native optimization and MPC engine compatible with GEKKO.

One-line drop-in replacement for GEKKO::

    from chameleon import gekko  # or: from chameleon import GEKKO

    m = gekko(remote=False)
    x = m.Var(value=1, lb=1, ub=5)
    ...
    m.solve(disp=False)

Public API:

* :class:`GEKKO` (aliased as :data:`gekko`, :data:`Gekko`, and :data:`Chameleon`) -- GEKKO-compatible
  modeling interface whose ``m.solve()`` runs directly in-process on Chameleon's Rust engine.
* :func:`inspect` -- the ``raw-gekko/0`` dictionary for a model.
* :func:`check` -- list of diagnostics (empty = nothing unsupported or invalid found).
* :func:`compile_model` -- compile to a :class:`CompiledModel`.
* :func:`solve` -- solve ``m`` in Rust and write results back (like ``m.solve()``).
* :func:`install_extension` -- optionally route upstream ``gekko.GEKKO.solve()`` to Chameleon.
"""

from __future__ import annotations

from typing import Any

from . import _native
from ._gekko import GEKKO
from ._native import (
    ChameleonError,
    CompiledModel,
    DomainEvaluationError,
    GekkoRustError,
    InternalError,
    ModelError,
    NativeSolveResult,
    NativeWarmStart,
    ParseError,
    UnsupportedFeatureError,
)
from .model_adapter import UnsupportedGekkoVersion, extract
from .solve import (
    RustSolveResult,
    SolveError,
    SolveResult,
    install_extension,
    solve,
    solver_options,
    uninstall_extension,
)
from .state import (
    default_state_path,
    export_state,
    import_state,
    load_state,
    save_state,
)

# Drop-in aliases matching GEKKO's top-level exports (`from gekko import gekko / GEKKO / Gekko`)
Gekko = GEKKO
gekko = GEKKO
Chameleon = GEKKO

__version__ = _native.__version__

__all__ = [
    "GEKKO",
    "Gekko",
    "gekko",
    "Chameleon",
    "ChameleonError",
    "CompiledModel",
    "DomainEvaluationError",
    "GekkoRustError",
    "InternalError",
    "ModelError",
    "NativeSolveResult",
    "NativeWarmStart",
    "ParseError",
    "RustSolveResult",
    "SolveError",
    "SolveResult",
    "UnsupportedFeatureError",
    "UnsupportedGekkoVersion",
    "check",
    "compile_model",
    "default_state_path",
    "export_state",
    "import_state",
    "inspect",
    "install_extension",
    "load_state",
    "save_state",
    "solve",
    "solver_options",
    "uninstall_extension",
    "__version__",
]


def inspect(m: Any) -> dict:
    """Return the model as a ``raw-gekko/0`` dictionary (no side effects on ``m``)."""
    return extract(m)


def check(m: Any, purpose: str = "evaluate") -> list:
    """Return all diagnostics for ``m`` (unsupported features, parse errors, invalid model).

    ``purpose`` is ``"evaluate"`` or ``"solve"``; solving is stricter. An empty list means no
    problem was found. Each item is a dict with ``kind``, ``message``, ``entity``, ``source``,
    ``span``, ``feature``, ``remediation`` and a formatted ``text``.
    """
    errors: list[dict] = []
    raw = extract(m, errors=errors)
    return errors + _native.check_raw(raw, purpose)


def compile_model(m: Any, reduce: bool | None = None) -> CompiledModel:
    """Compile a model into a Rust :class:`CompiledModel`.

    The returned object evaluates the model equations in Rust::

        compiled = compile_model(m)
        compiled.evaluate_constraints()     # residuals lhs - rhs at the model's current values

    Pass ``reduce=False`` to disable mathematical tape reductions regardless of
    ``m.solver_options`` (``None`` honours ``m.solver_options``, default enabled).

    Raises :class:`ModelError` (or a subclass) listing every problem found, before any
    evaluation.
    """
    return _native.compile_raw(extract(m), "evaluate", reduce)
