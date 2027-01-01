<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="GEKKO-RS" src="docs/assets/banner-light.svg" width="760">
</picture>

<p>
  <a href="#license"><img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue"></a>
  <img alt="Rust 1.97" src="https://img.shields.io/badge/rust-1.97-orange?logo=rust">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="GEKKO 1.3.3" src="https://img.shields.io/badge/gekko-1.3.3-2b9348">
  <img alt="Status: pre-alpha" src="https://img.shields.io/badge/status-pre--alpha-lightgrey">
</p>

<p>
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="docs/guide/README.md"><b>User guide</b></a> ·
  <a href="#performance"><b>Performance</b></a> ·
  <a href="#compatibility"><b>Compatibility</b></a> ·
  <a href="docs/guide/rust-api.md"><b>Rust API</b></a>
</p>

</div>

**Chameleon** is a standalone, Rust-native numerical optimization and MPC engine with a
one-line drop-in API for [GEKKO](https://github.com/BYU-PRISM/GEKKO) models. Keep your
existing GEKKO modeling code and change one import line:

```python
# from gekko import gekko
from chameleon import gekko
```

## Highlights

- **One-line drop-in for GEKKO.** `from chameleon import gekko` (or `GEKKO` / `Gekko`) uses an
  AST-native Python modeling layer wired directly into the Rust solver — no `install_extension()`,
  no `SOLVER_EXTENSION`, and no runtime dependency on upstream `gekko` or APMonitor binaries.
- **All nine modes.** Steady state (IMODE 1–3), dynamic simulation, estimation and control by
  orthogonal collocation (IMODE 4–6), and sequential modes by integration and shooting (IMODE 7–9).
- **Fast.** No model files, no process start-up, exact sparse derivatives. Typical steady-state
  and dynamic models solve in milliseconds end to end ([Performance](#performance)).
- **Independently verified.** 93% of GEKKO's public example models across all modes converge and
  pass independent finite-difference KKT verification. See [Compatibility](#compatibility).
- **Honest about failure.** Unsupported features are rejected *before* solving with an error that
  names the feature. A failed solve sets `APPSTATUS = 0` and never leaves GEKKO's success values in
  place.
- **Usable from Rust alone.** The modeling, differentiation and solver crates have no Python or
  GEKKO dependency. [Build and solve models directly in Rust](docs/guide/rust-api.md).
- **Industrially friendly licensing.** Interior-point solver with filter line search, sparse LDLᵀ,
  automatic differentiation, collocation, Radau IIA and branch and bound, all written in Rust.
  No HSL, no GPL/LGPL, and no proprietary APMonitor binaries. Dual licensed `MIT OR Apache-2.0`.

## Quick start

### Local development install

Requires Python ≥ 3.9 and a Rust toolchain ≥ 1.80 ([rustup](https://rustup.rs)):

```bash
git clone https://github.com/loganbeal/chameleon.git
cd chameleon
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install "maturin>=1.9,<2.0" numpy matplotlib
maturin develop --release              # compiles Rust extension & editable-installs chameleon
```

Or with `pip` directly (no manual `maturin` call):

```bash
pip install -e ".[plot]"               # editable dev install + matplotlib for plotting
```

Once published to PyPI, users can either install pre-compiled binary wheels (`pip install chameleon`)
or compile Rust from source (`pip install --no-binary chameleon chameleon`).

### Steady-state optimization (HS071)

```python
from chameleon import gekko

m = gekko(remote=False)
x1, x2, x3, x4 = [m.Var(value=v, lb=1, ub=5) for v in (1, 5, 5, 1)]
m.Equation(x1 * x2 * x3 * x4 >= 25)
m.Equation(x1**2 + x2**2 + x3**2 + x4**2 == 40)
m.Minimize(x1 * x4 * (x1 + x2 + x3) + x3)

m.solve(disp=False)

print([round(v.value[0], 4) for v in (x1, x2, x3, x4)])  # [1.0, 4.743, 3.8211, 1.3794]
print(m.options.OBJFCNVAL)                                # 17.0140172891...
print(m._chameleon_result)
```

### Model predictive control (IMODE 6)

```python
import numpy as np
from chameleon import gekko

m = gekko(remote=False)
m.time = np.linspace(0, 20, 41)
u = m.MV(value=0, lb=0, ub=100)
u.STATUS = 1          # the optimizer moves u
u.DCOST = 0.1         # with a penalty on each move
y = m.CV(value=0)
y.STATUS = 1          # track the set point
y.SP = 40
y.TR_INIT = 1
y.TAU = 2
m.Equation(5 * y.dt() == -y + 0.8 * u)

m.options.IMODE = 6
m.options.CV_TYPE = 2
m.solve(disp=False)
print(u.NEWVAL, y.value[-1])  # 81.995..., 39.995...
```

For a full closed-loop nonlinear CSTR MPC example with plots, run:

```bash
python examples/python/cstr_mpc.py
```

The [installation guide](docs/guide/installation.md) covers building from source and development
setups, and the [quick start guide](docs/guide/quickstart.md) walks through more examples.

## Performance

Models run completely in-process in Rust — passing flat AST operation lists directly from Python
to the compiled evaluation tape without writing model files or spawning external processes. Across
the public GEKKO example corpus (AMD Ryzen 7 5700X, Windows 11):

| Model group | Models | Total GEKKO-RS time |
|---|---:|---:|
| Steady state (IMODE 1, 3) | 216 | 0.10 s |
| Dynamic simulation (IMODE 4) | 20 | 0.22 s |
| Optimal control and MPC (IMODE 6) | 35 | 1.7 s |

Method, per-model numbers and caveats: [Performance](docs/guide/performance.md).

## Compatibility

GEKKO-RS is measured against the public examples of GEKKO (upstream commit `b18dcb72`).

**Does the model solve, and is the answer a verified optimum?** A model counts only if the Rust
solve converged *and* an independent check confirmed feasibility and first-order optimality with
finite-difference derivatives ([drop-in report](docs/compatibility/drop-in.md)):

| IMODE | Mode | Corpus models | Verified | Rate |
|---|---|---:|---:|---:|
| 1, 3 | Steady-state simulation and optimization | 210 | 197 | **94%** |
| 2 | Steady-state estimation | 17 | 13 | 76% |
| 4 | Dynamic simulation | 22 | 21 | 95% |
| 5 | Moving horizon estimation | 7 | 7 | 100% |
| 6 | Dynamic optimization and MPC | 35 | 32 | 91% |
| | **All** | **291** | **270** | **93%** |

The main gaps today are GEKKO's chemical library (`gekko.chemical`: compounds, thermo and flowsheet
objects), which is rejected before solving, and `GEKKO(remote=True)` (remote server execution is
not supported). The full list is in [Supported features](docs/guide/supported-features.md) and the
machine-readable [manifest](docs/compatibility/manifest.toml).

## How it works

```mermaid
flowchart LR
    A["GEKKO model<br/>(Python AST objects)"] -->|"flat operation lists,<br/>no files or parsing"| B["AST lowering and<br/>GEKKO semantics"]
    B --> C["Model IR<br/>(GEKKO-independent)"]
    C --> D["Compiler<br/>evaluation tape"]
    D --> E["Automatic<br/>differentiation"]
    E --> F["Transcription<br/>collocation · shooting"]
    F --> G["Interior-point NLP<br/>filter line search · sparse LDLᵀ<br/>branch and bound"]
    G -->|"values, statuses,<br/>diagnostics"| A
```

| Crate | Role |
|---|---|
| `gekko-rs-core` | Model IR, expression builder, compiler to an evaluation tape, DAE transcription |
| `gekko-rs-autodiff` | Exact sparse gradients, Jacobians and Lagrangian Hessians with graph coloring |
| `gekko-rs-linalg` | Dense and sparse symmetric indefinite factorizations with inertia |
| `gekko-rs-solvers` | Interior-point NLP, feasibility restoration, integrators, shooting, branch and bound |
| `gekko-rs-gekko` | Direct AST lowering, GEKKO semantics, and the Python extension (PyO3) |

The [architecture overview](docs/architecture/overview.md) and the
[numerical notes](docs/numerical/) explain each layer, with literature references.

## Documentation

| Page | What it covers |
|---|---|
| [User guide](docs/guide/README.md) | Start here: all pages in reading order |
| [Installation](docs/guide/installation.md) | Build from source, enable the Rust path, development setup |
| [Quick start](docs/guide/quickstart.md) | Worked examples for steady-state, dynamic and MPC models |
| [Python API](docs/guide/python-api.md) | `solve`, `check`, `inspect`, `compile_model`, results and errors |
| [Modes](docs/guide/modes.md) | IMODE 1–9 on the Rust path: methods, options and limits |
| [Options](docs/guide/options.md) | Which GEKKO options are honoured, ignored or rejected |
| [Supported features](docs/guide/supported-features.md) | Feature-by-feature support status |
| [Diagnostics](docs/guide/diagnostics.md) | Exceptions, the iteration log, `m._rust_result`, troubleshooting |
| [MPC reliability & model manipulations](docs/guide/reliability-and-reductions.md) | Tiered constraint/equation give-up, domain guards, tape reductions, and opt-out controls |
| [Performance](docs/guide/performance.md) | Benchmark method and full results |
| [Rust API](docs/guide/rust-api.md) | Build, differentiate and solve models without Python |

## Project status

GEKKO-RS is **pre-alpha**. Every IMODE runs and the verification numbers above are measured, but the
Python API may still change, there are no published wheels, and the CI workflow has not yet run
on GitHub. GEKKO 1.3.3 is the only supported GEKKO version. The
[roadmap](docs/development/roadmap.md) tracks what is done and what is next.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and the project rules in
[CLAUDE.md](CLAUDE.md) first. The engineering specification is [docs/SPEC.md](docs/SPEC.md), and
design decisions are recorded as [ADRs](docs/decisions/README.md). Before opening a pull request:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
maturin develop --release && pytest -q tests/python
```

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option.

GEKKO is developed by the [BYU PRISM group](https://github.com/BYU-PRISM/GEKKO) under the MIT
license.
