# Quick start

Each example below is a complete script in [`examples/python/`](../../examples/python/). Install
GEKKO-RS first ([Installation](installation.md)), then run any of them with `python <file>`. The
output shown was produced by running the scripts.

Every example follows the same pattern as ordinary GEKKO code, with two additions:

1. `gekko_rust.install_extension()` once per session, so that `m.solve()` can reach the Rust
   backend.
2. `m.options.SOLVER_EXTENSION = "RUST"` on each model that should use it.

After `m.solve()`, values and status outputs are where GEKKO always puts them (`x.value`,
`m.options.OBJFCNVAL`, `m.options.APPSTATUS`, …). The Rust solver's own diagnostics are in
`m._rust_result` ([Python API](python-api.md#rustsolveresult)).

## Steady-state optimization (IMODE 3)

The Hock–Schittkowski problem 71: four bounded variables, one inequality, one equality.

```python
from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

m = GEKKO(remote=False)
x1, x2, x3, x4 = [m.Var(value=v, lb=1, ub=5) for v in (1, 5, 5, 1)]
m.Equation(x1 * x2 * x3 * x4 >= 25)
m.Equation(x1**2 + x2**2 + x3**2 + x4**2 == 40)
m.Minimize(x1 * x4 * (x1 + x2 + x3) + x3)

m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)

print("x =", [round(v.value[0], 4) for v in (x1, x2, x3, x4)])
print("objective =", round(m.options.OBJFCNVAL, 6))
print(m._rust_result)
```

Output:

```text
x = [1.0, 4.743, 3.8212, 1.3794]
objective = 17.014017
RustSolveResult(status='converged', objective=17.01401749, iterations=8, solve_time=0.000379s)
```

IMODE 3 is GEKKO's default, so no mode is set. With `disp=True` (the default) the solver also prints its iteration log; see [Diagnostics](diagnostics.md#reading-the-iteration-log).

## Dynamic simulation (IMODE 4)

A first-order system driven by a step input, simulated on a time grid by orthogonal collocation.

```python
import numpy as np
from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

m = GEKKO(remote=False)
m.time = np.linspace(0, 10, 51)
u = m.Param(value=np.where(m.time >= 1, 1.0, 0.0))  # step at t = 1
y = m.Var(value=0.0)
m.Equation(5 * y.dt() == -y + 2 * u)  # tau = 5, gain = 2

m.options.IMODE = 4
m.options.NODES = 3
m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)

exact = 2 * (1 - np.exp(-(10 - 1) / 5))
print(f"y(10) = {y.value[-1]:.4f}  (exact {exact:.4f})")
```

Output:

```text
y(10) = 1.6695  (exact 1.6694)
```

The small difference from the exact solution is the collocation error on this grid; more points or more `NODES` reduce it ([Modes](modes.md)).

## Model predictive control (IMODE 6)

A manipulated variable (MV) drives a controlled variable (CV) to a set point along a reference trajectory, with a penalty on moves.

```python
import numpy as np
from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

m = GEKKO(remote=False)
m.time = np.linspace(0, 20, 41)

u = m.MV(value=0, lb=0, ub=100)
u.STATUS = 1  # the optimizer may move u
u.DCOST = 0.1  # penalty on each move

y = m.CV(value=0)
y.STATUS = 1  # include the set point in the objective
y.SP = 40
y.TR_INIT = 1  # first-order reference trajectory to the set point...
y.TAU = 2  # ...with time constant 2

m.Equation(5 * y.dt() == -y + 0.8 * u)

m.options.IMODE = 6
m.options.CV_TYPE = 2  # squared error
m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)

print(f"first move u = {u.value[1]:.3f}, y at the horizon = {y.value[-1]:.3f}")
```

Output:

```text
first move u = 81.995, y at the horizon = 39.995
```

The MV and CV tuning options (`STATUS`, `DCOST`, `SP`, `TR_INIT`, `TAU`, …) behave as in GEKKO. Their support on the Rust path is listed in [Options](options.md). To run the controller in a loop, update the measurements and call `m.solve()` again: GEKKO-RS preserves cycle state between calls ([Modes](modes.md)).

## Parameter estimation (IMODE 2)

Fit two parameters of an exponential model to data, with GEKKO's FV and CV estimation options.

```python
import numpy as np
from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

xm = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ym = 1.5 * np.exp(0.8 * xm)  # data generated with a = 1.5, b = 0.8

m = GEKKO(remote=False)
x = m.Param(value=xm)
a = m.FV(value=1.0)
b = m.FV(value=0.5)
a.STATUS = 1  # estimate a
b.STATUS = 1  # estimate b
y = m.CV(value=ym)
y.FSTATUS = 1  # use the measurements
m.Equation(y == a * m.exp(b * x))

m.options.IMODE = 2
m.options.EV_TYPE = 2  # squared error
m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)

print(f"a = {a.value[0]:.4f}, b = {b.value[0]:.4f}")
```

Output:

```text
a = 1.5000, b = 0.8000
```

## Integer variables

Variables declared with `integer=True` are solved exactly by branch and bound over the interior-point solver (they are never relaxed).

```python
from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

m = GEKKO(remote=False)
x = m.Var(value=1, lb=0, ub=10, integer=True)
y = m.Var(value=1, lb=0, ub=10, integer=True)
m.Equation(2 * x + 3 * y <= 17)
m.Equation(x - y >= -2)
m.Maximize(3 * x + 4 * y)

m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)

print(f"x = {x.value[0]:.0f}, y = {y.value[0]:.0f}, objective = {-m.options.OBJFCNVAL:.0f}")
print("search:", m._rust_result.minlp)
```

Output:

```text
x = 7, y = 1, objective = 25
search: {'nodes': 5, 'nlp_solves': 7, 'unresolved': 0, 'incumbent': -25.0, 'best_bound': -25.0, 'stop': 'finished', 'integers': 2}
```

`OBJFCNVAL` holds the minimized objective, so a maximized objective appears negated, as in GEKKO. The `minlp` record shows the size of the search. Branch-and-bound settings go in `m.solver_options` ([Options](options.md)).

## Sequential simulation (IMODE 7) and integrators

IMODE 7 integrates the model step by step. The default integrator is adaptive Radau IIA, which gives the ODE solution to its tolerance. `integrator lobatto` uses fixed-step Lobatto collocation (matching simultaneous collocation on the same grid), which here (NODES = 2, the default) carries the discretization error of a first-order method.

```python
import numpy as np
from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

for integrator in ("radau", "lobatto"):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 5, 11)
    k = m.Param(value=0.7)
    y = m.Var(value=1.0)
    m.Equation(y.dt() == -k * y)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = [f"integrator {integrator}"]
    m.solve(disp=False)
    err = abs(y.value[-1] - np.exp(-0.7 * 5))
    print(f"{integrator:8s} y(5) = {y.value[-1]:.8f}  error vs exp(-kt) = {err:.1e}")
    print("         ", m._rust_result.integrator)
```

Output:

```text
radau    y(5) = 0.03019739  error vs exp(-kt) = 2.3e-09
          {'method': 'single shooting, Radau IIA', 'steps': 20, 'rejected': 0, 'newton_iterations': 0}
lobatto  y(5) = 0.04973502  error vs exp(-kt) = 2.0e-02
          {'method': 'single shooting, Lobatto collocation steps, NODES=2', 'steps': 10, 'rejected': 0, 'newton_iterations': 0}
```

See [Modes](modes.md) for IMODE 7–9, single and multiple shooting, and the integrator options.

## Unsupported features and failed solves

`gekko_rust.check(m, "solve")` lists every problem the Rust path would reject, without solving. A failed solve sets `APPSTATUS = 0` and raises `SolveError` (with GEKKO's default `debug=1`).

```python
from gekko import GEKKO, chemical

import gekko_rust

gekko_rust.install_extension()

# 1. An unsupported feature is reported before any solve.
m = GEKKO(remote=False)
chemical.Properties(m).compound("water")
x = m.Var(value=1)
m.Equation(x**2 == 2)
for d in gekko_rust.check(m, "solve"):
    print("check:", d["text"], "| feature:", d["feature"])

# 2. A model with no real solution: the solve fails and says why.
m = GEKKO(remote=False)
z = m.Var(value=1)
m.Equation(z**2 == -1)
m.options.SOLVER_EXTENSION = "RUST"
m.options.MAX_ITER = 50
try:
    m.solve(disp=False)
except gekko_rust.SolveError as e:
    print("SolveError:", e)
    print("APPSTATUS =", m.options.APPSTATUS, "| status =", e.result.status)
```

Output:

```text
check: UnsupportedFeature: chemical compounds are not supported | feature: model.compounds
SolveError: @error: Solution Not Found (gekko_rust status 'max_iterations': maximum iterations (50) reached)
APPSTATUS = 0 | status = max_iterations
```

More in [Diagnostics](diagnostics.md).

## Next steps

- [Modes](modes.md): what each IMODE does on the Rust path.
- [Options](options.md): which GEKKO options are honoured.
- [Supported features](supported-features.md): check that your model's features are covered.
- [Diagnostics](diagnostics.md): troubleshooting and solver diagnostics.
