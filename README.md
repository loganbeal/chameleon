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

**GEKKO-RS** runs ordinary [GEKKO](https://github.com/BYU-PRISM/GEKKO) models, for simulation,
optimization, estimation and model predictive control, in a Rust engine inside your Python
process. You keep your GEKKO code and add one line:

```python
m.options.SOLVER_EXTENSION = "RUST"
```

## Highlights

- **Drop-in for GEKKO 1.3.3.** Results are written back exactly where GEKKO puts them
  (`x.value`, `m.options.OBJFCNVAL`, `APPSTATUS`, …), so plotting and post-processing code keeps
  working.
- **All nine modes.** Steady state (IMODE 1–3), dynamic simulation, estimation and control by
  orthogonal collocation (IMODE 4–6), and sequential modes by integration and shooting (IMODE 7–9).
- **Fast.** No model files, no process start-up, exact sparse derivatives. Typical models solve
  [10–100× faster end to end](#performance) than APMonitor on the same machine.
- **Checked against APMonitor.** 94% of the steady-state models in GEKKO's public examples reach
  an answer as good as or better than APMonitor's, and so do all 22 dynamic simulation models.
  See [Compatibility](#compatibility).
- **Honest about failure.** Unsupported features are rejected *before* solving with an error that
  names the feature. A failed solve sets `APPSTATUS = 0` and never leaves GEKKO's success values in
  place.
- **Usable from Rust alone.** The modeling, differentiation and solver crates have no Python or
  GEKKO dependency. [Build and solve models directly in Rust](docs/guide/rust-api.md).
- **Clean-room and permissive.** Interior-point solver with filter line search, sparse LDLᵀ,
  automatic differentiation, collocation, Radau IIA and branch and bound, all written in Rust.
  No HSL dependency. Dual licensed MIT OR Apache-2.0.

## Quick start

GEKKO-RS is not on PyPI yet. Build it from source with a Rust toolchain
([rustup](https://rustup.rs)) and Python 3.9 or newer:

```bash
git clone https://github.com/abe-mart/gekko-rs.git
cd gekko-rs
pip install .      # compiles the Rust extension; installs gekko-rust, gekko==1.3.3 and numpy
```

Then solve a GEKKO model in Rust, here the Hock–Schittkowski problem 71:

```python
from gekko import GEKKO
import gekko_rust

gekko_rust.install_extension()  # route m.solve() to Rust when SOLVER_EXTENSION = "RUST"

m = GEKKO(remote=False)
x1, x2, x3, x4 = [m.Var(value=v, lb=1, ub=5) for v in (1, 5, 5, 1)]
m.Equation(x1 * x2 * x3 * x4 >= 25)
m.Equation(x1**2 + x2**2 + x3**2 + x4**2 == 40)
m.Minimize(x1 * x4 * (x1 + x2 + x3) + x3)

m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)

print([round(v.value[0], 4) for v in (x1, x2, x3, x4)])  # [1.0, 4.743, 3.8212, 1.3794]
print(m.options.OBJFCNVAL)                                # 17.01401748912...
print(m._rust_result)  # RustSolveResult(status='converged', objective=17.01401749, iterations=8, ...)
```

Dynamic models need no changes either. A model predictive controller (IMODE 6):

```python
import numpy as np
from gekko import GEKKO
import gekko_rust

gekko_rust.install_extension()

m = GEKKO(remote=False)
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
m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)
print(u.value[1], y.value[-1])  # 81.99..., 39.99...
```

`install_extension()` patches `GEKKO.solve` at run time. If you would rather patch GEKKO itself,
apply [`patches/gekko-1.3.3-rust-extension.patch`](patches/gekko-1.3.3-rust-extension.patch).
Either way, models that do not set `SOLVER_EXTENSION = "RUST"` run through GEKKO unchanged.
The [installation guide](docs/guide/installation.md) covers both routes and development builds,
and the [quick start guide](docs/guide/quickstart.md) walks through more examples.

## Performance

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup-dark.svg">
  <img alt="Bar chart: end-to-end speedup of GEKKO-RS over APMonitor on 15 benchmark models, from 3× (van der Pol, 501 points) to 111× (hs71)." src="docs/assets/speedup-light.svg" width="780">
</picture>
</div>

Across every model in the frozen APMonitor reference set that both backends solve, timed on the
same PC (AMD Ryzen 7 5700X, Windows 11; gekko 1.3.3 with APMonitor 1.0.3 running IPOPT with MA27
in local mode; benchmark of 2026-12-13):

| Model group | Models | End-to-end speedup<br><sub>geometric mean</sub> | Solver-only speedup<br><sub>geometric mean</sub> | Total time<br><sub>GEKKO-RS / APMonitor</sub> |
|---|---:|---:|---:|---:|
| Steady state (IMODE 1, 3) | 216 | **945×** | 116× | 0.10 s / 72 s |
| Dynamic simulation (IMODE 4) | 20 | **49×** | 6.6× | 0.22 s / 1.8 s |
| Optimal control and MPC (IMODE 6) | 35 | **14×** | 5.2× | 1.7 s / 15 s |

- **End to end** is what you wait for in `m.solve()`. For APMonitor that includes writing the
  model files, starting `apm`, solving and reading the results back; for GEKKO-RS, reading the
  model from Python, compiling, solving and writing back. On small models APMonitor's fixed cost
  of about 50–100 ms dominates, which is why the steady-state speedups are so large.
- **Solver only** compares APMonitor's own `SOLVETIME` with the Rust solve time. GEKKO-RS is
  faster on every steady-state and IMODE 4 model here; on 2 of the 35 IMODE 6 models APMonitor's
  solver alone is faster.
- Objectives agree to 6 or more significant figures on every model in the chart.
- Shooting (IMODE 7–9) is much slower than collocation, and very large optimal-control problems
  have not been benchmarked yet.

Method, per-model numbers and caveats: [Performance](docs/guide/performance.md).

## Compatibility

GEKKO-RS is measured against the public examples of GEKKO (upstream commit `b18dcb72`) and
against APMonitor results frozen as test fixtures. APMonitor never runs in CI.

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

**Does it match APMonitor?** Each answer is compared with the frozen APMonitor result (objective
to 1e-5 and every decision variable to 1e-4, relative). An answer is *as good or better* when it
matches, or when it is a verified optimum with an objective at least as good as APMonitor's
([reference agreement](docs/compatibility/reference-agreement.md)):

| Model set | Models | Matches APMonitor | As good or better |
|---|---:|---:|---:|
| Steady state | 212 | 175 (83%) | **199 (94%)** |
| Dynamic simulation (IMODE 4) | 22 | 19 | **22 (100%)** |
| Dynamic optimization (IMODE 6) | 37 | 34 | **35 (95%)** |

Repeated solves are checked call by call too: across the recorded MPC and MHE loops of
`hw_NMPC`, `hw_LMPC` and `hw_MHEandMPC`, 168 of 170 cycles agree with APMonitor. In IMODE 7–9,
`integrator lobatto` reproduces APMonitor's values on the validation models (to about 1e-8 in
IMODE 7); the default adaptive integrators give the exact ODE solution instead.

The main gaps today are GEKKO's chemical library (`gekko.chemical`: compounds, thermo and flowsheet objects), which
is rejected before solving, and `GEKKO(remote=True)`, which contacts the APMonitor server in
GEKKO's own constructor, before GEKKO-RS is involved. The full list is in
[Supported features](docs/guide/supported-features.md) and the machine-readable
[manifest](docs/compatibility/manifest.toml).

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
| [Differences from APMonitor](docs/guide/apmonitor-differences.md) | What can differ and why |
| [Performance](docs/guide/performance.md) | Benchmark method and full results |
| [Rust API](docs/guide/rust-api.md) | Build, differentiate and solve models without Python |

## Project status

GEKKO-RS is **pre-alpha**. Every IMODE runs and the agreement numbers above are measured, but the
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
