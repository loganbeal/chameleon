# Automatic differentiation (Phase 2)

**Status:** implemented in `crates/gekko-rs-autodiff` · **Spec:** SPEC §6 · **Tests:**
`crates/gekko-rs-autodiff/{src/local.rs,tests/derivatives.rs}`, `tests/python/test_derivatives.py`

## 1. Contract

Input: a `CompiledModel` (topologically ordered tape over variables `x ∈ ℝⁿ`, parameters `p`,
constraints `c(x,p) ∈ ℝᵐ`, objective `f = Σ_min fᵢ − Σ_max fⱼ`). `DiffModel::new` analyzes it once;
evaluations then reuse an `AdWorkspace` and caller-provided output slices.

| Function | Output | Method |
|---|---|---|
| `objective_gradient` | `f`, `∇f` (n) | reverse sweep |
| `jacobian_values` | `c`, `J` values in CSR nnz order | automatic: per-row reverse sweep or CPR column-colored forward sweep (when shared intermediates make forward coloring cheaper) |
| `intermediate_jacobian_values` | `w`, `dw/dx` values in CSR nnz order | reverse sweep per intermediate row (exact chain rule `(I − L)⁻¹ ∂φ/∂x`) |
| `jvp(d)` / `intermediate_jvp(d)` | `J d` (m) / `(dw/dx) d` (q) | forward tangent sweep |
| `vjp(w)` | `Jᵀ w` (n) | reverse sweep seeded with `w` |
| `hvp(σ, λ, d)` | `∇²L d`, `L = σ f + λᵀ c` | forward-over-reverse (second-order adjoints) |
| `hessian_values(σ, λ)` | lower triangle of `∇²L` in CSR nnz order | one HVP per color of a distance-2 or star coloring, direct recovery |

Derivatives are with respect to `x` only; parameter sensitivities are a later phase (MHE/MPC).

## 2. Sparsity (SPEC §6.2)

- **Jacobian:** row `i` = sorted set of variables reachable from constraint `i`. Structural, so a
  derivative that is numerically 0 at a point keeps its slot.
- **Hessian of the Lagrangian:** union over nonlinear nodes reachable from any constraint or
  objective of `D(a)×D(a)` (elementary functions except `abs`, `a^k` with constant `k ∉ {0,1}`),
  `D(a)×D(b)` (`a·b`), `D(a)×D(b) ∪ D(b)×D(b)` (`a/b`), `(D(a)∪D(b))²` (`a^b`, variable `b`), where
  `D(s)` is the variable set of slot `s`. This is exact structurally because
  `∇²L = Σ_s ā_s Σ_{j,k} ∂²φ_s/∂u_j∂u_k ∇u_j ∇u_kᵀ` and `∇u_j` is supported on `D(u_j)`.
- Both are computed once; nnz order is the stable handle a solver uses for matrix entries.
- **Coloring** (`coloring.rs`): two candidates, the one with fewer colors is used.
  - Greedy distance-2 coloring of the symmetric pattern (columns sharing a row get different
    colors): for each lower entry `(i,j)` the HVP with seed `Σ_{k∈color(j)} e_k` has row `i`
    equal to `H_ij`.
  - Greedy star coloring of the off-diagonal graph, largest degree first (Gebremedhin, Manne,
    Pothen 2005, §4.2, Algorithm 4.1): every two-colored subgraph is a set of stars, so each
    entry is read directly from row `i` of color(j)'s HVP or row `j` of color(i)'s. This matters
    when one variable couples with all others (a free final time scaling every collocation
    equation gives an arrowhead Hessian): distance-2 colors grow with the time grid, star
    coloring stays small (Jennings, n = 4505: 1501 → 2 HVPs, solve 10.1 s → 0.18 s, measured
    2026-12-07).
  - Every entry's recovery is checked structurally when the model is analyzed (exactly one
    column of the read color is nonzero in the read row); a coloring that fails is not used.
    Star coloring stops at a work limit (dense Hessians), keeping distance-2.

## 3. Elementary rules and domain policy

First and second derivatives of all 17 functions and of `+ − × ÷ ^` are in `src/local.rs` and
`second_order_step`. Rules reuse the primal value where exact (`exp' = v`, `tanh' = 1 − v²`,
`σ' = v(1−v)`).

- A non-finite local derivative on a variable-dependent path is a `DomainEvaluationError`
  naming the owning equation (e.g. `sqrt'(0)`, `asin'(±1)`, `x^0.5` at 0). Never clamped.
- `∂(a^b)/∂b` requires `a > 0`; at `a ≤ 0` with variable `b` it is an error. With constant `b`
  the exponent's partial is never formed, so `(-2)^3` differentiates normally.
- **A-9:** `abs'(0) = 0`, `abs'' = 0` (subgradient convention so Newton steps are defined at the
  common start `x = 0`). `abs` remains non-smooth and is marked so in the manifest.
- Second-order terms are formed only when the tangent is non-zero, so an infinite `f''` is
  reported only when the direction actually needs it.

## 4. Validation (SPEC §6.3)

| Requirement | Test |
|---|---|
| Elementary 1st/2nd derivatives vs FD | `local::tests` (4th-order stencil, h = 2e-4, rel. 1e-9 / 1e-8) |
| Polynomial, transcendental, parameters, shared sub-expressions, sparse/dense, symmetry | `random_models_all_modes_agree_with_finite_differences`: 40 seeded random models, 5 vars, 2 params, 4 constraints, 2 objective terms; gradient and every Jacobian entry vs FD (rel. 1e-7); entries outside the pattern have FD ≈ 0; JVP/VJP vs dense J; HVP columns vs FD of the Lagrangian gradient (rel. 1e-5, FD-of-FD); colored Hessian vs dense HVP columns; symmetry |
| Analytic | Rosenbrock gradient and Hessian (1e-12 / 1e-10) |
| Deep graphs | 50 000-level `sin(x)+x/2` chain: J and H vs hand-propagated chain rule |
| Mixed scaling | `1e6·a·b + 1e-6·eᵃ` at `a = 1e-3, b = 1e3` (rel. 1e-15) |
| Domain errors | `sqrt'(0)`, `x^y` at `x = 0`, `abs'(0) = 0`, `x³` at 0 |
| Mutation check | flipping individual second-order rules (Mul, Div, two Pow terms) makes the random-model test fail (verified manually 2026-11-22) |
| Through GEKKO | hypothesis property tests on expressions built with GEKKO's operators |

Error bounds: the 4th-order stencil has truncation `O(h⁴|f⁽⁵⁾|)` and roundoff `O(ε|f|/h)`; with
`h = 1e-3·max(1,|xᵢ|)` and the smooth, O(1)-scaled random functions both are below 1e-11, so the
1e-7 tolerance only fails for a wrong rule. Complex-step is not used (SPEC §6.3 allows it only for
supported analytic implementations; it would need a complex evaluator).

## 5. Known limits

- Dependency sets are stored per tape slot: memory O(Σ|D(s)|), quadratic for long dense chains.
- Shared intermediates across constraint rows are now handled automatically via CPR column-colored
  forward-mode Jacobian evaluation when `colors × |live_con_nodes| < Σ |row_nodes|` (see
  [Explicit intermediates](intermediates.md#24-fundamental-trade-offs-and-solver-design-implications)).
- Hessian recovery is direct (distance-2 or star); acyclic coloring with substitution can need
  fewer HVPs still and is not implemented.
- Each Python call allocates a workspace; the Rust API does not.
