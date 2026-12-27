# Contributing to GEKKO-RS

Read `CLAUDE.md` first: it defines the workflow and the project rules. The specification
requirements for process and testing are in `docs/SPEC.md` sections 24-25.

## Checks before opening a pull request

```
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
maturin develop
pytest -q tests/python
```

## Licensing of contributions

The project is licensed under MIT OR Apache-2.0 (see `LICENSE-MIT` and `LICENSE-APACHE`).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.

## Forbidden code

Proprietary or incompatibly licensed solver code (such as HSL source, translated source, or derived data) must never be added to this
repository, and neither may be installed or run in CI. See the ADRs in `docs/decisions/`.

## Keeping the project folder small

Build output never belongs in the source folder (the folder itself is about 0.5 MB of source).

- Put Cargo's build directory outside the repository, once per machine:
  - Windows (PowerShell): `setx CARGO_TARGET_DIR "$env:LOCALAPPDATA\cargo-target\viper"`
  - macOS/Linux: `export CARGO_TARGET_DIR="$HOME/.cache/cargo-target/viper"` in your shell profile
- The workspace `Cargo.toml` already trims debug info (`line-tables-only`, none for dependencies)
  and disables incremental caches, which cut a full debug build plus clippy from ~760 MB to ~190 MB.
- Reclaim space with `cargo clean` (everything) or `cargo clean -p gekko-rs-core` (one crate).
- Python virtual environments (`.venv/`) are gitignored; keep the venv outside the folder too
  if size matters.
- New dependencies need a reason (CLAUDE.md workflow step 3); check `cargo tree` before adding one.
