# Installation

GEKKO-RS is a Python package, `gekko-rust`, with a compiled Rust extension. There are no
published wheels yet, so you build it from source. The build takes a few minutes the first time.

## Requirements

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.9 or newer | One extension works on every Python from 3.9 (the stable ABI, `abi3`). |
| Rust | 1.97.0 | Pinned in `rust-toolchain.toml`; [rustup](https://rustup.rs) installs it automatically on first build. |
| GEKKO | exactly 1.3.3 | Installed as a dependency. Other versions are refused (see below). |
| NumPy | 1.20 or newer | Installed as a dependency. |
| C compiler / linker | any | Needed by Rust for the final link (MSVC Build Tools on Windows, Xcode Command Line Tools on macOS). |

Nothing else is needed at run time: no external solver executable, no network access, no HSL or other
third-party solver libraries.

## Install from source

```bash
git clone https://github.com/abe-mart/gekko-rs.git
cd gekko-rs
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install .
```

`pip install .` downloads [maturin](https://www.maturin.rs) into an isolated build environment,
compiles the Rust crates in release mode and installs `gekko-rust` together with `gekko`
and NumPy. To build a wheel you can copy to other machines with the same OS and architecture:

```bash
pip install "maturin>=1.9,<2.0"
maturin build --release -o dist    # dist/gekko_rust-<version>-cp39-abi3-<platform>.whl
```

Check the installation:

```bash
python -c "import gekko_rust; print(gekko_rust.__version__)"
```

## Turn on the Rust path

The bundled `gekko` package routes `m.solve()` directly to `gekko_rust.solve()`. If you are using
an external GEKKO installation, you can also enable the Rust path in two ways:

### Option 1: `install_extension()` (recommended)

Call it once per Python session, before solving:

```python
import gekko_rust
gekko_rust.install_extension()
```

It wraps `GEKKO.solve`, `GEKKO.solver_extension`, `GEKKO.Equation`, and `GEKKO.Equations` at
run time—routing `m.solve()` to the Rust backend (for both default `SOLVER_EXTENSION = 0` and
`"RUST"`) and enabling `tier=` / `weight=` priority arguments on equations. It is idempotent,
and `gekko_rust.uninstall_extension()` restores GEKKO's original methods.

### Option 2: call the solver directly

You can also skip `m.solve()` and call `gekko_rust.solve(m)`, which has the same effect plus a
few extra arguments. See the [Python API](python-api.md#solve).

## GEKKO version check

GEKKO-RS reads GEKKO's in-memory model, which is an internal structure, so it is tied to the GEKKO
version it was audited against (1.3.3). With any other version installed, the first call raises
`gekko_rust.UnsupportedGekkoVersion`. To try an untested version anyway, at your own risk:

```bash
export GEKKO_RUST_ALLOW_UNTESTED_GEKKO=1    # Windows PowerShell: $env:GEKKO_RUST_ALLOW_UNTESTED_GEKKO = "1"
```

It then warns instead of raising.

## Use `remote=False`

Create models with `GEKKO(remote=False)` (the default). The Rust solver runs completely in-process
and rejects models created with `remote=True`.

## Development install

For working on GEKKO-RS itself:

```bash
pip install "maturin>=1.9,<2.0" "pytest>=8" "hypothesis>=6.100"
maturin develop --release          # editable install into the active virtual environment
pytest -q tests/python             # Python integration tests
cargo test --workspace             # Rust tests
```

Re-run `maturin develop` after changing Rust code; Python changes in `python/gekko_rust/` take
effect immediately. To keep the source folder small, put Cargo's build output elsewhere (see
[CONTRIBUTING.md](../../CONTRIBUTING.md#keeping-the-project-folder-small)):

```bash
export CARGO_TARGET_DIR="$HOME/.cache/cargo-target/gekko-rs"
```

## Using the Rust crates only

The Rust crates can be used without Python. See [Using GEKKO-RS from Rust](rust-api.md).
