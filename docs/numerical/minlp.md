# Integer variables by branch and bound

**Status:** implemented 2026-12-11 (ADR-0017, contracts A-39). Code: `gekko_rs_solvers::minlp`
(`solve_minlp`), `Model::integers` and the copies made by `transcribe`/`replicate`
(gekko-rs-core), `minlp_settings` in gekko-rs-gekko's `lower.rs`. Tests:
`crates/gekko-rs-solvers/tests/minlp.rs`, `tests/python/test_integer.py`.

## Problem

minimize f(x, k) subject to the model's rows and bounds, with k whole numbers. GEKKO marks
integer entities with `integer=True` (the `int_` name prefix). Variables, SVs, CVs and decision
FVs/MVs can be integer; in a transcribed model every copy after t_0 is integer (t_0 is fixed),
and in IMODE 2 every row's copy.

## Search

The root relaxation is solved from `minlp_root_starts` points (default 4, A-50): the user's
start, the middle of each variable's bounds (integer variables: their whole-number bounds), and
points drawn uniformly in the bounds by a fixed-seed SplitMix64 generator; a variable with an
infinite bound keeps its start value. The search below runs first from the user's start, exactly
as with one start, then again from each other converged root whose objective differs from the
roots already searched by more than the gap, best first, with the incumbent shared. A convex
relaxation has one optimum, so it costs three more NLP solves and nothing else. On a nonconvex
one the end point of the root, and with it the whole search, depends on the start (review N-07:
6 of 150 random nonconvex MINLPs were worse than APOPT with one start, 0 with four; on 250 new
seeds 11 → 1 worse and 24 → 49 better).

Once the model has shown itself nonconvex (two roots with different optima, or a converged node
relaxation below its parent's objective, impossible for a convex relaxation), every later node
relaxation and integer-fixed solve is also started from the middle of the node's bounds
(`minlp_node_starts`, default 2; more give seeded points) and the best converged answer is kept,
the first one unless another is better by more than the gap (as Bonmin's
`num_resolve_at_node`). This fixed the remaining worse seed (249: a node's relaxation jumped from
the parent's basin x1 ≈ 7 to x1 = −5 and the branch was pruned); on 250 further seeds it changed
nothing (2 worse, 57 better with or without it).

Each node is the continuous relaxation with the integer variables in node bounds [l_j, u_j]
(GEKKO bounds that are not whole numbers are rounded inward), solved by the filter method from
the parent's point clipped into the new bounds.

1. Relaxation infeasible (`locally_infeasible`): pruned. A `restoration_failed` relaxation is a
   numerical failure, not evidence of infeasibility: it is handled as below (review S-09).
2. Relaxation converged with objective f: pruned if f ≥ f_inc − gap_tol · max(1, |f_inc|).
3. Every integer within `integer_tol` of a whole number: the integers are fixed at those whole
   numbers and the model is solved once more; a converged answer that improves the incumbent
   replaces it. A fixed solve that fails for any reason other than `locally_infeasible` counts
   the node as unresolved (review S-09). The reported integers are exact whole numbers.
4. Otherwise the most fractional integer j is branched: x_j ≤ ⌊v⌋ and x_j ≥ ⌈v⌉, the nearer
   rounding explored first. Children carry f as their bound.
5. Node order: depth first by default (`minlp_branch_method 1`), breadth first (2), lowest (3)
   or highest (4) parent objective.

A relaxation that stops short of convergence for another reason (iteration limit, degenerate
rows) but at a primal-feasible point (inf_pr ≤ 1e-6) is still a point of the node: it is
rounded and checked by step 3 and branched on as in step 4, with the parent's bound. Otherwise
the node is counted as unresolved and the search reports that it was not exhaustive.

An incumbent from a search that stopped at the node or time limit, or left unresolved nodes, is
returned as a solution (APPSTATUS 1), with "search not exhaustive" in the message and a
`RuntimeWarning` from the Python adapter (review S-10).

Rows that no free variable reaches once the integers are fixed are constants. An inequality
constant exactly on its bound (GEKKO's `abs3`/`if3` switch rows b · x ≤ 0 at b = 0) leaves its
slack no interior, and the barrier method failed on it (NaN in the KKT matrix after 61
iterations). Such a row that holds is made free for the node (bounds ±∞, its value still
reported); one that does not hold is kept and the node is infeasible.

## Result

- An incumbent: status `converged`, message "integer solution; branch and bound finished: N
  nodes, M NLP solves".
- No incumbent: `locally_infeasible` with "no integer solution found" when the search finished
  with every node resolved; `max_iterations` (node limits) or `time_limit` otherwise. Never the
  relaxation, and GEKKO's success status is cleared.
- `minlp_as_nlp 1` solves the relaxation and says so in the message.

Diagnostics (`RustSolveResult.minlp`): nodes, NLP solves, unresolved nodes, incumbent, best
bound (the smallest open parent objective, a valid bound only for a convex relaxation), stop
reason, number of integer variables.

## Limits

- A nonconvex relaxation has local optima, so the search finds a local MINLP answer; the
  default gap (1e-6) makes it as exhaustive as the relaxations allow, and the root starts
  (A-50) make it less dependent on the user's start, but not global. Pruning on a nonconvex
  node's local objective can still cut the better answer (one random model in 250 at the last
  measurement).
- Each node rebuilds the compiled model with its bounds (compile + derivative analysis per
  node); fine for the corpus models (≤ 40 nodes), a cost to remove for large trees.
- IMODE 7 integrates the model, so there is no search: the integer variables' integrated values must be whole numbers (within `integer_tol`), are then reported rounded, and otherwise fail the solve with "not a whole number". Integer variables in IMODE 8/9 are rejected before solving.

References: R. J. Dakin, The Computer Journal 8 (1965); O. K. Gupta and A. Ravindran,
Management Science 31 (1985); S. Leyffer, Computational Optimization and Applications 18 (2001).

## Validation

| Case | Expected (independent) | Test |
|---|---|---|
| min (k − t)², several t | nearest whole number in [0, 5] | `nearest_whole_number` |
| 0/1 knapsack, 6 items | enumeration of 64 subsets | `knapsack_matches_enumeration`, `test_knapsack_matches_enumeration` |
| min (a − 3.4)² + (b − 1.2)², a² + b² ≤ 10 | enumeration of 121 points; every branch method | `nonlinear_constraint_matches_enumeration`, `test_branch_methods_reach_the_enumerated_optimum` |
| mixed integer and continuous | closed form per k | `mixed_integer_and_continuous` |
| min (k − 1.3)² − 0.5 (y − 3)², start y = 5 | by hand: k = 1, y = −5 (one start: y = 10) | `root_starts_escape_a_local_root_relaxation` |
| fuzz seed 249, 5 integers, nonconvex | enumeration of 5 400 points: −34.4008 (one start per node: −33.7416) | `test_node_starts_reach_the_enumerated_optimum` |
| convex relaxations with and without root starts | same answer, same nodes, 3 more NLP solves | `root_starts_keep_the_convex_answer` |
| 2k = 3; bounds [0.5, 0.7] | no integer solution, failure | `no_integer_solution_is_a_failure` |
| abs3 switch rows | b = 0 / 1, y = \|x\| | `abs3_switch_rows`, `test_abs3` |
| IMODE 2, 4, 5, 6 | rows / trajectories, known integer optima | `test_imode2_integer_per_row`, `test_imode4_integer_variable`, `test_integer_mv` |
| IMODE 6, integer MV, set point 3.5 | enumeration of 625 move sequences | `test_integer_mv_tracks_a_setpoint` |
| IMODE 7: k set by an equation; k = x fractional | integer value preserved; failure on fractional | `test_imode7_integer_set_by_the_equations`, `test_imode7_fractional_integer_fails` |
| 10 corpus integer models | KKT-verified integer optima across the corpus | MINLP corpus validation, 2026-12-11 |
