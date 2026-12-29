"""gekko_rust: a Rust-native solver backend for GEKKO models.

**Pre-alpha.** Solves GEKKO models in every mode (IMODE 1 to 9) with a Rust
interior-point solver and writes the results back into the GEKKO model, as ``m.solve()`` does.
Also: detection of unsupported features before solving, compilation to a Rust evaluation tape,
and exact sparse first and second derivatives by automatic differentiation.

User guide: ``docs/guide/README.md`` in the source repository.

Public API:

* :func:`inspect` -- the ``raw-gekko/0`` dictionary for a GEKKO model.
* :func:`check` -- list of diagnostics (empty = nothing unsupported or invalid found).
* :func:`compile_model` -- compile to a :class:`CompiledModel`.
* :func:`solve` -- solve ``m`` in Rust and write results back (like ``m.solve()``).
* :func:`install_extension` -- make ``m.solve()`` honour ``m.options.SOLVER_EXTENSION = "RUST"``.
"""

from __future__ import annotations

from typing import Any

from . import _native
from ._native import (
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

__version__ = _native.__version__

__all__ = [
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
    """Return the GEKKO model as a ``raw-gekko/0`` dictionary (no side effects on ``m``)."""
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
    """Compile a GEKKO model into a Rust :class:`CompiledModel`.

    The returned object evaluates the actual GEKKO equations in Rust::

        compiled = compile_model(m)
        compiled.evaluate_constraints()     # residuals lhs - rhs at the model's current values

    Pass ``reduce=False`` to disable mathematical tape reductions regardless of
    ``m.solver_options`` (``None`` honours ``m.solver_options``, default enabled).

    Raises :class:`ModelError` (or a subclass) listing every problem found, before any
    evaluation.
    """
    return _native.compile_raw(extract(m), "evaluate", reduce)
