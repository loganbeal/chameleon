# Performance

This page reports measured timings of GEKKO-RS on a curated benchmark suite and explains what
the numbers include. All figures come from the benchmark of 2026-12-13 (repository commit
`02931a5`), the latest run at the time of writing.

## Setup

| | |
|---|---|
| Machine | AMD Ryzen 7 5700X (8 cores, 16 threads), 32 GB RAM, Windows 11, Python 3.12.4 |
| GEKKO-RS | Release build (`lto = "thin"`), default settings: `m.solve()` |
| Repeats | One untimed warm-up solve, then 5 timed solves on a freshly built model each time; medians reported |

GEKKO-RS runs single-threaded inside the Python process with no file I/O or subprocess start-up.

## What is timed

**End to end** is the `m.solve()` call, everything a user waits for: reading the model from
GEKKO's Python objects, parsing and compiling it, solving, and writing the values back.

**Solver only** is `m.options.SOLVETIME`, isolating the numerical solve time inside Rust.

## Curated models

Fifteen models chosen to cover the modes and a range of sizes. Median end-to-end time in
milliseconds and interior-point iteration counts:

| Model | Mode | GEKKO-RS ms | Iterations |
|---|---|---:|---:|
| hs71 | steady state | 0.49 | 8 |
| rosenbrock, n = 10 | steady state | 0.73 | 26 |
| rosenbrock, n = 100 | steady state | 11.1 | 158 |
| bratu, n = 100 | IMODE 1 | 1.77 | 2 |
| bratu, n = 1000 | IMODE 1 | 13.4 | 0 |
| constrained, n = 100 | steady state | 5.95 | 15 |
| constrained, n = 1000 | steady state | 55.9 | 16 |
| van der Pol, 101 points | IMODE 4 | 28.2 | 24 |
| van der Pol, 501 points | IMODE 4 | 143 | 24 |
| van der Pol over [0, 20], 201 points | IMODE 4 | 191 | 27 |
| CSTR, 201 points | IMODE 4 | 14.9 | 3 |
| CSTR, 1001 points | IMODE 4 | 77.1 | 3 |
| Luus optimal control, 51 points | IMODE 6 | 4.31 | 4 |
| Luus optimal control, 401 points | IMODE 6 | 34.0 | 4 |
| tank MPC, 41 points | IMODE 6 | 3.34 | 12 |
| tank MPC, 201 points | IMODE 6 | 15.2 | 12 |

A sixteenth model, rosenbrock with n = 1000, stops at the default 250-iteration limit.

## Corpus totals

Median total wall-clock time across 271 public GEKKO example models (3 runs per model):

| Model group | Models | Total time |
|---|---:|---:|
| Steady state (IMODE 1, 3) | 216 | 0.10 s |
| Dynamic simulation (IMODE 4) | 20 | 0.22 s |
| Optimal control and MPC (IMODE 6) | 35 | 1.7 s |

Small steady-state models typically finish in well under a millisecond because no files are
written to disk and no external process is launched.

## What to expect on your models

- **Small and medium models, any mode:** sub-millisecond to low-millisecond solves end to end,
  because nothing is written to disk and no process is started. This matters most in loops such
  as MPC, MHE, multi-start and parameter sweeps.
- **Larger models:** numerical factorization dominates wall-clock time. Sparse LDLᵀ factorization
  scales smoothly with horizon length.
- **IMODE 7–9 (shooting)** are much slower than the simultaneous IMODE 4–6 solves of the same
  model, because they integrate the model and compute sensitivities repeatedly with dense
  matrices: typically seconds where collocation takes milliseconds, and minutes on hard
  problems. Prefer IMODE 4–6 unless you need adaptive integration. See [Modes](modes.md).
- **Linear solver:** `gekko_rust.solve(m, linear_solver=...)` chooses dense or sparse
  factorization. The default switches automatically and is the right choice for nearly all
  models ([Python API](python-api.md#solve)).

## Timing your own model

```python
import time

t = time.perf_counter()
m.solve(disp=False)
print(time.perf_counter() - t, m.options.SOLVETIME)
```

Time on a freshly built model each run, after one warm-up solve.
