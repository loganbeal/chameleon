# Dynamic simulation by collocation (IMODE 4)

Status: implemented in Phase 5 (`gekko_rs_core::transcribe`, `gekko_rs_gekko::lower::lower_dynamic_parts`).
Spec refs: §9.2 (simultaneous methods), §9.4 (validation), §13 (IMODE 4).

## 1. Problem

A GEKKO dynamic model on the time grid `m.time = [t_0 < t_1 < … < t_N]` with `NODES = n`
(2 ≤ n ≤ 6, default 2):

* variables `x` (Var, SV, CV), some of them differential (`$x` appears in an equation);
* parameters `p` (Param, FV, MV) with a scalar value or one value per grid point;
* equations `g(ẋ, x, p) ⋚ 0`, intermediates, and objectives (none in a pure simulation).

Output: a value for every variable, parameter and intermediate at every grid point, written back
as `VALUE` lists of length `N + 1`.

## 2. Scheme (contracts A-7, validated)

Each interval `[t_{k−1}, t_k]`, `h_k = t_k − t_{k−1}`, holds the Gauss–Lobatto points
`τ_0 = 0 < τ_1 < … < τ_{n−1} = 1` (closed forms, A&S 25.4.32). The unknowns are a copy of every
variable at `τ_1 … τ_{n−1}` (the last is the grid point `t_k`) and a derivative copy of every
differential variable there. With `x(τ_0)` the value at `t_{k−1}`:

```text
x(τ_j) − x(τ_0) = h_k Σ_{l=1}^{n−1} NC[j][l] ẋ(τ_l),    j = 1 … n−1
```

`NC = X D⁻¹`, `X_jk = τ_j^k`, `D_jk = k τ_j^{k−1}` (k = 1 … n−1): the polynomial of degree `n − 1`
through `x(τ_0)` whose derivative matches `ẋ` at the nodes. `n = 2` is the implicit Euler method.
This matches the `NC` table in GEKKO's `examples/hw_collocation.py` to its printed 3 digits
(largest difference 6e-4, from the table's rounding).

Equations are re-created at every node `(k, j)`, `j ≥ 1`, with the origin label `"<label> [k]"` or
`"<label> [k.j]"`; collocation equations are labelled `"collocation …"`. The transcribed model is
an ordinary static NLP solved by the filter IPM (filter-line-search.md) with the sparse or dense
KKT factorization (ADR-0007).

## 3. Values at t_0 and inputs (A-4, A-15, A-16)

* Equations are not imposed at `t_0`. Every variable keeps its given value there (the `t_0`
  copy is fixed: lower = upper = value). For differential states this is the fixed initial
  condition (A-4); algebraic variables keep their given value too (A-15).
* A parameter is held over each interval: interior nodes of interval `k` use its value at
  `t_{k−1}`, the end node `t_k` uses its value at `t_k` (zero-order hold, A-15; confirmed by
  `exam_2015_2.py`, which matches the reference trajectory to 1.5e-9 only with this rule).
* Objectives are summed over every node after `t_0`, interior nodes included (A-3, revised in
  Phase 6 from "grid points `t_1 … t_N`"; the two differ only for NODES > 2).
* IMODE 4 classes (A-16): MV is an input trajectory; SV and CV are state variables; FV `STATUS`
  and MV/CV tuning options have no effect. `MEAS` is rejected before solving in every mode.
* Constants assigned through `c.value = …` after `m.Const` are read from the lowercase `value`
  attribute and may be expressions of other constants (A-17).

## 4. Error cases (raised before solving)

| Case | Error |
|---|---|
| fewer than 2 time points, non-increasing grid | InvalidModel, entity `m.time / m.options.NODES` |
| `NODES` not a whole number, or outside 2…6 | InvalidModel, entity `m.options.NODES` |
| an array value whose length is not `len(m.time)` | InvalidModel, entity `entity <name>` |
| `MEAS` on an MV/FV/SV/CV | UnsupportedFeature `mv.meas` / `fv.meas` / `sv.meas` / `cv.meas` |
| `$x` in IMODE 1/3 | UnsupportedFeature `expr.derivative` |
| time-dependent objects (`arx`, `delay`, …), IMODE 2, 5–9 | UnsupportedFeature (object or `imode.N`) |

## 5. Accuracy and tolerances

Global order `n − 1`, measured on `x' = −x/2` (`measure_order`, h = 0.2, 0.1, 0.05):
0.99, 1.97, 2.98, 3.98, 5.00 for `n = 2 … 6`. The solver tolerance is GEKKO's
`tol = min(RTOL, OTOL)` on the scaled KKT error (A-12); with the sparse backend the discrete
solution itself is reproduced to about 2.5e-10 at `tol = 1e-10`.

## 6. Validation

| Check | Test | Result |
|---|---|---|
| Lobatto points are the roots of P'_{n−1} | `lobatto_points_are_roots_of_legendre_derivative` | |
| `NC` vs GEKKO's table | `collocation_matrix_matches_gekko_table` | ≤ 6e-4 (table rounding) |
| `NC` exact on polynomials of degree ≤ n − 1 | transcribe.rs unit tests | |
| exponential decay converges with NODES | `exponential_decay_converges_with_nodes` | 3.5e-2 … 4.6e-11 |
| implicit Euler on a nonuniform grid | `implicit_euler_is_exact_discrete_recursion` | 1e-9 |
| harmonic oscillator, energy, dense and sparse | `harmonic_oscillator` | 1e-6 |
| index-1 algebraic constraint and held input | `index1_algebraic_and_parameter_input` | 1e-9 |
| GEKKO `hw_collocation.py`, closed-form NODES = 2 | `gekko_hw_collocation_problem`, `test_hw_collocation_implicit_euler` | 1e-10 |
| stiff CSTR vs IPOPT reference | `stiff_cstr_simulation` | 1e-7 / 1e-6 |
| through `m.solve()`, MV input and Intermediate | `tests/python/test_dynamic.py` | 1e-8 |

Independent trajectory checks: `pend1.py` converges to an independent DOP853 integration as NODES
grows (max |x − x_ref| 1.1e-2, 2.5e-4, 2.2e-6, 1.1e-7 for NODES 3 … 6). On `hw_reservoirs.py`,
`v12` (defined by `v12² = 0·h`, exact value 0) stops at 5.5e-4, within solver tolerance.
