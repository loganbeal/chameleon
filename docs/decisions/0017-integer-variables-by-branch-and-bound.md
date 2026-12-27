# ADR-0017: Integer variables by nonlinear branch and bound

- **Status:** Accepted (2026-12-11); amends SPEC §13.4
- **Date:** 2026-12-11
- **Spec refs:** §13.4 (deferred features), §25 rule 10 (finish before expanding scope), §22 (phases)

## Context

SPEC §13.4 originally deferred binary and general integer variables and MINLP, and requires that a
mixed-integer model never be replaced silently by its continuous relaxation. The roadmap's Phase 9
adds integer variables once the continuous foundations are in place: the filter line-search IPM
with restoration (filter-line-search.md), exact complementarity (complementarity.md), and broad
steady-state and dynamic corpus coverage (182/212 steady-state, 21/22 IMODE 4, and 33/37 IMODE 6
models passing).

Ten corpus models were blocked only by `entity.integer`, all IMODE 3 (drop-in.md): test_sos1,
test_if3, test_count_bins, test_sum, Optimization_Introduction (4), gekko_examples and
gekko_18examples. GEKKO 1.3.3 marks integer entities with `integer=True` and the `int_` name
prefix (contracts §7), and its `*3` objects (`abs3`, `if3`, `max3`, `min3`, `sign3`) and `sos1`
build integer variables.

## Decision

1. **Scope.** Support integer variables and integer MVs across IMODE 1–7. IMODE 8 and 9 with
   integer variables are rejected. In the simulation modes (IMODE 1, 4, 7: no degrees of freedom)
   the search reduces to one solve and an integrality check; a fractional answer is reported as
   having no integer solution.
   The Rust solver never silently relaxes integer variables (§13.4): integer variables are
   enforced regardless of `SOLVER`, and the status names the search that was run.
2. **Algorithm.** Nonlinear branch and bound over the continuous relaxation, each node solved by
   the filter IPM: depth first by default, then best bound; branch on the most fractional
   variable; a child starts from its parent's answer. A node is pruned when it is infeasible or
   its relaxed objective is no better than the incumbent within the gap. Citations: Dakin (1965);
   Gupta & Ravindran, Management Science 31 (1985); Leyffer's B&B notes (2001). For a nonconvex
   relaxation the bound is not valid, so the result is reported as a local MINLP answer, never as a
   proven global optimum.
3. **Answer.** An incumbent counts only if every integer variable is within `minlp_integer_tol`
   of an integer. It is then rounded and solved once more with the integers fixed, and that solve
   must converge. The relaxation is never returned as the answer.
4. **Options.** The `minlp_*` keys in `m.solver_options` are supported
   (`minlp_maximum_iterations`, `minlp_max_iter_with_int_sol`, `minlp_as_nlp`,
   `minlp_branch_method`, `minlp_integer_tol`, `minlp_gap_tol`, `minlp_integer_leaves`,
   `minlp_integer_max`). Defaults are recorded in the contracts and covered by unit tests:
   `minlp_integer_tol` defaults to `1e-3`, and an accepted integer is reported rounded (e.g. `2.0`
   exactly). Keys with no meaning in this design are rejected by name. `minlp_as_nlp 1` solves
   the continuous relaxation explicitly and reports that in the status, never silently.
5. **Objects.** `sos1`, then `abs3`, `if3`, `max3`, `min3`, `sign3`, each matching GEKKO's
   documented formulation in `gekko.py`.
6. **Diagnostics.** Nodes explored, NLP solves, incumbent, best bound, gap, and why the search
   stopped (finished, node limit, iteration limit). A search that stops with no integer
   incumbent fails, and GEKKO's success status is cleared.
7. **Crates.** The search lives in gekko-rs-solvers (the core gains a variable `integer` flag
   and node bounds), so `examples/rust/` can use it without Python (ADR-0014).

## Consequences

- SPEC §13.4 loses binary and general integer variables and MINLP from its deferred list. The rule
  that a relaxation is never returned silently stays.
- Up to 10 more corpus models can run, verified for feasibility, integrality within tolerance,
  and optimality.
- Solve time grows with the tree; node limits keep it bounded.

## Alternatives considered

- **Keep deferring.** This leaves the 10 models blocked, against the roadmap.
- **Outer approximation or extended cutting planes.** These need an MILP solver (a new
  dependency or a new module) and help mostly on convex problems. B&B reuses the NLP solver.
- **Rounding the relaxation.** This is not an answer, and §13.4 forbids it.

## Validation

- Small MILPs and MINLPs with a known optimum by brute-force enumeration (knapsack, integer
  quadratic, a nonconvex case whose local B&B answer is documented).
- The 10 corpus models verified for feasibility, integrality, and optimality.
- An option test for each supported `minlp_*` key; an unknown key is rejected.
- Failure cases: an infeasible integer problem reports infeasible; a node limit with no
  incumbent fails, and APPSTATUS is 0.
