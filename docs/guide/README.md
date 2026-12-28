# GEKKO-RS user guide

GEKKO-RS solves [GEKKO](https://github.com/BYU-PRISM/GEKKO) 1.3.3 models in Rust, directly inside your
Python process. This guide is for people who use GEKKO and want to run their
models on GEKKO-RS, and for Rust developers who want the solver without Python.

## Read in this order

| Page | What you will learn |
|---|---|
| 1. [Installation](installation.md) | Build and install the package, and route `m.solve()` to Rust |
| 2. [Quick start](quickstart.md) | Seven complete, runnable examples, from a steady-state NLP to MPC, estimation, integer variables and IMODE 7 |
| 3. [Modes](modes.md) | What each IMODE (1 to 9) does on the Rust path, how it is solved, and its limits |
| 4. [Options](options.md) | Every GEKKO option: honoured, ignored or rejected, with the exact error messages |
| 5. [Supported features](supported-features.md) | Entities, functions, objects and modes, with the compatibility measurements |
| 6. [Diagnostics and troubleshooting](diagnostics.md) | Exceptions, `gekko_rust.check`, the iteration log, `m._rust_result`, and what to try when a model fails |
| 7. [MPC reliability, tiered give-up & model manipulations](reliability-and-reductions.md) | Priority tiers (`tier=`, `cv.TIER`), automatic equation give-up, domain guards, mathematical tape reductions, and how to disable each one |

## Reference

| Page | Contents |
|---|---|
| [Python API](python-api.md) | Every public function, class and exception in `gekko_rust` |
| [Performance](performance.md) | Benchmark method and timing results |
| [Using GEKKO-RS from Rust](rust-api.md) | Building, differentiating and solving models with the Rust crates |

## Background and internals

The rest of [`docs/`](../) is the engineering record of the project. You do not need it to use
GEKKO-RS, but it explains how and why things work the way they do.

| Folder | Contents |
|---|---|
| [`numerical/`](../numerical/) | The mathematics: interior point, filter line search, collocation, shooting, automatic differentiation, integer variables, estimation, MPC option semantics, DMC/MPC reliability and tape reductions, each with literature references |
| [`architecture/`](../architecture/) | Layers, crates, the direct-AST model schema (ADR-0018) and legacy expression grammar reference |
| [`compatibility/`](../compatibility/) | The support manifest, the GEKKO 1.3.3 integration contracts and assumptions, and the generated drop-in report |
| [`decisions/`](../decisions/README.md) | Architecture decision records (ADRs) |
| [`development/`](../development/) | Roadmap, phase reports and reviews |
| [`SPEC.md`](../SPEC.md) | The engineering specification |

## Getting help

- Run `gekko_rust.check(m, "solve")` first: it lists every problem the Rust path would reject.
- `m._rust_result` holds the full diagnostics of the last solve.
- When reporting a bug, include the output of `gekko_rust.inspect(m)` (the model as GEKKO-RS read
  it), the solve log (`disp=True`), and `gekko_rust.__version__`.
