# Multi-start of continuous models (`nlp_starts`)

Status: implemented 2026-12-16, opt-in (contracts A-51). Code:
`crates/gekko-rs-solvers/src/multistart.rs`.

## 1. Why

The filter method ([filter-line-search.md](filter-line-search.md)) finds a local optimum. On a
nonconvex model the optimum it reaches depends on the start; any local NLP solver (such as IPOPT
or APOPT) can end in different local minima from the same starting point depending on its internal
path. The 2026-12-15 review measured this on random NLPs and on GEKKO's Global_Optimization
example.

Matching another solver's start more closely does not fix this, because it changes only which runs
land where. Adopting all of the following made the native solver's first iteration identical to
IPOPT's on seed 76:

- slacks start at 0;
- an out-of-bounds start moves 1 % inside the bound;
- μ comes from the quality-function oracle.

Even so, on 400 new seeds the number of worse local minima went from 9 to 10. Escaping inferior
local minima requires multiple starts.

## 2. Contract

`m.solver_options = ["nlp_starts N"]`. This option is Rust only and applies in IMODE 1–6
(simultaneous). In IMODE 7–9 the shooting option check refuses it.

- **N = 1** (default): the plain solve. Nothing changes.
- **N > 1**: the model is solved from:
  1. the user's start;
  2. the middle of each variable's sampling interval;
  3. N − 2 seeded points in that interval (SplitMix64, fixed seed, so the result is
     deterministic).
- **Sampling interval:** the variable's bounds. A side with no bound uses
  x0 ∓ 10·max(1, |x0|), with x0 first clipped into the bounds. A fixed variable keeps its value.
- **Which answer is returned:** the user's start, unless another start converges to an
  objective lower by more than 1e-6·max(1, |f|). If the user's start does not converge, the
  best converged start is returned.
  - An error on the user's start is returned as the error.
  - An error on any other start only drops that start.
- **Report:**
  - The iteration count (`ITERATIONS`) is the total over all starts.
  - The status message ends with `(nlp_starts: start k of N, c converged)`.
  - `m._rust_result.multistart` gives `starts`, `converged`, `chosen` (0 is the user's start)
    and each start's `objectives` (None where the start failed).
- **Time limit:** MAX_TIME covers all starts together. Starts not yet begun when it runs out
  are skipped.
- **Integer models:** a model with integer variables refuses N > 1 before solving. Its root
  relaxation already has `minlp_root_starts` and `minlp_node_starts` (A-50).
- **What it does not claim:** the answer is still a local optimum, never a global one.

It is opt-in because it multiplies the cost of every solve. On a convex model it only adds
work.

## 3. Validation

**Global optimum of the example.** The 936 optimum of the Global_Optimization model was found
by a grid search over its feasible set (1500 × 1500 points): 936 at (0, 0, 8). The point
(7, 0, 0) at 951 is another local minimum.

Measured 2026-12-16 against IPOPT 3.14. Each figure counts models where the native solver is not
as good: worse objective, or fails where IPOPT solves.

| Suite | 1 start | 4 starts | 8 starts |
|---|---|---|---|
| Random NLPs (review fuzz, seeds 0–599), against IPOPT | 14 | 5 | 2 |
| Global_Optimization model from the 64 starts of a {0, 3, 6, 9}³ grid, against IPOPT | 7 | 0 | 0 |

**Global_Optimization grid in detail.** The grid holds the notebook's starts.

| Solver | Starts reaching 936 (of 64) |
|---|---|
| Rust, 1 start | 35 |
| Rust, 4 starts | 56 |
| IPOPT 3.14 | 39 |

**Tests:**

- `crates/gekko-rs-solvers/tests/multistart.rs`:
  - one start is the plain solve;
  - (6, 0, 3): 951 with one start, 936 at (0, 0, 8) with four;
  - on the grid, four starts are never worse than one;
  - a convex model keeps the user's answer;
  - start points stay in their bounds and are deterministic.
- `tests/python/test_multistart.py`: the same model through GEKKO, the convex case, and the
  refusal on an integer model.
- `lower::tests::nlp_starts_is_read_and_refused_on_integer_models`.

Reference: A. Törn and A. Žilinskas, *Global Optimization*, LNCS 350, Springer 1989, ch. 2;
R. Martí, "Multi-start methods", *Handbook of Metaheuristics*, 2003.
