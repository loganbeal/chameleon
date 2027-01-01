# Third-Party Licenses & Notices

Chameleon is dual-licensed under the **MIT License** (`LICENSE-MIT`) or the
**Apache License, Version 2.0** (`LICENSE-APACHE`), at your option.

Both licenses are permissive and commercially / industrially friendly (Apache-2.0
additionally provides an explicit patent grant). Chameleon ships **no** GPL,
LGPL, AGPL, HSL, or proprietary APMonitor solver binaries.

## Incorporated Python Frontend Code

The GEKKO-compatible Python modeling layer in `python/chameleon/` (`_gekko.py`,
`gk_global_options.py`, `gk_operators.py`, `gk_parameter.py`, `gk_variable.py`,
`properties.py`, and `gk_debug.py`) is derived from GEKKO 1.3.3 (MIT License),
modified to construct direct AST operation lists (ADR-0018), remove APMonitor
file generation and binary dispatch, and solve in-process via Chameleon's Rust
engine.

```text
MIT License

Copyright 2025 Advanced Process Solutions, LLC. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Runtime Dependencies

- **NumPy** (`numpy>=1.20`): `BSD-3-Clause` (with bundled permissive components under `0BSD`, `MIT`, and `CC0-1.0`).
- **Rust runtime crates** compiled into `chameleon._native` (enforced in CI via `deny.toml`):
  - `libm`: `MIT`
  - `serde`, `serde_core`, `serde_derive`, `serde_json`, `itoa`: `MIT OR Apache-2.0`
  - `zmij`: `MIT`
  - `memchr`: `Unlicense OR MIT`
  - `pyo3` and its transitive crates (`pyo3-ffi`, `pyo3-macros`, `pyo3-macros-backend`, `pyo3-build-config`, `cfg-if`, `heck`, `indoc`, `libc`, `memoffset`, `once_cell`, `proc-macro2`, `quote`, `syn`, `unindent`): `MIT OR Apache-2.0` / `MIT`
  - `unicode-ident`: `(MIT OR Apache-2.0) AND Unicode-3.0`
  - `target-lexicon` (build-time only): `Apache-2.0 WITH LLVM-exception`
