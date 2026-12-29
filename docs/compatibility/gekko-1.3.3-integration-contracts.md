# GEKKO 1.3.3 — Observed Integration Contracts

**Status:** Phase 0 audit, first pass
**Audited artifact:** `gekko-1.3.3-py3-none-any.whl` from PyPI
**SHA-256:** `70552837864e2bf864322fe4ac5522f1e8ae20965c772dffc0ee545c386e183e`
**Audit date:** 2026-11-22
**Audit environment:** Python 3.13.18, NumPy 2.5.5, Linux x86-64
**Evidence:** source reading of the files listed below, plus the runtime probe in
[`tools/audit/gekko_1_3_3_probe.py`](../../tools/audit/gekko_1_3_3_probe.py) with captured output in
[`audit/gekko-1.3.3-probe-output.txt`](audit/gekko-1.3.3-probe-output.txt).

> These are **observed** behaviors of one pinned release. None of them is a documented, stable
> GEKKO API. Every item below that the Rust backend relies on must have a pinned regression test
> (see §12) so an upstream change is detected instead of silently misinterpreted.

---

## 0. Files audited

| File | Lines | Role |
|---|---:|---|
| `gekko/__init__.py` | 9 | Exports `GEKKO`; also imports `gk_mcp` eagerly |
| `gekko/gekko.py` | 2560 | `GEKKO` class: entity constructors, objects, `solve()` |
| `gekko/gk_operators.py` | 219 | `GK_Operators` (string-building operator overloads), `GK_Value`, `GK_Intermediate` |
| `gekko/gk_variable.py` | 220 | `GKVariable`, `GK_SV`, `GK_CV`, `.dt()` |
| `gekko/gk_parameter.py` | 208 | `GKParameter`, `GK_FV`, `GK_MV` |
| `gekko/properties.py` | 85 | Per-type option lists (input / output / inout) |
| `gekko/gk_global_options.py` | 178 | `GKGlobalOptions`: defaults and option write-protection |
| `gekko/gk_solver_extension.py` | 309 | `SOLVER_EXTENSION` dispatch, `GKConverter` base class |
| `gekko/gk_solver_extension_pyomo.py` | 415 | Pyomo converter (string re-parser) |
| `gekko/gk_solver_extension_amplpy.py` | 416 | AMPL converter |
| `gekko/gk_mcp.py` | 1427 | MCP tooling (skimmed: imported at package import; not on the solve path) |

The Python package is MIT-licensed (© Advanced Process Solutions, LLC). `GEKKO.solve()` routes
directly to the in-process Rust-native backend (`gekko_rust.solve()`).

---

## 1. The model lives in plain Python lists on the `GEKKO` instance

`GEKKO.__init__` creates these containers. They are the entire in-memory model read directly by
the Rust adapter.

| Attribute | Element type | Filled by |
|---|---|---|
| `_constants` | `GK_Operators` | `Const()` |
| `_parameters` | `GKParameter`, `GK_FV`, `GK_MV` | `Param()`, `FV()`, `MV()`, and some objects |
| `_variables` | `GKVariable`, `GK_SV`, `GK_CV` | `Var()`, `SV()`, `CV()`, and many objects |
| `_intermediates` | `GK_Intermediate` | `Intermediate()` |
| `_inter_equations` | `str` (parallel to `_intermediates`) | `Intermediate()` |
| `_equations` | `EquationObj` (`.value: str`) | `Equation()`, `Equations()`, objects |
| `_objectives` | `str` prefixed `"minimize "` / `"maximize "` | `Obj()`, `Minimize()`, `Maximize()` |
| `_connections` | `str` | `Connection()`, `fix*()`, `free*()`, objects |
| `_objects` | `str` like `"sum_1 = sum(3)"` | object builders (`sum`, `pwl`, `abs2`, …) |
| `_compounds` | `str` | `chemical` module |
| `time` | `None` or array-like | user assignment `m.time = …` |
| `options` | `GKGlobalOptions` | always |
| `solver_options` | `list[str]` or `dict` | user |
| `_path` | temp directory | `tempfile.mkdtemp()` in `__init__` |
| `_extra_files` | `list[str]` file names in `_path` | object builders that write data files |

**Contract for the adapter:** extraction reads these lists in order. List order is the
declaration order and is the only ordering GEKKO guarantees.

---

## 2. Expressions are strings, not trees

`GK_Operators` overloads Python operators so that every operation returns a **new
`GK_Operators` whose `NAME` is the concatenated expression text**. No expression tree survives;
only the final string does.

| Python | Emitted text |
|---|---|
| `a + b` | `(a+b)` |
| `a - b` | `(a-b)` |
| `a * b` | `((a)*(b))` |
| `a / b` | `((a)/(b))` |
| `a ** b` | `((a)^(b))` |
| `-a` | `(-a)` |
| `b + a` (reflected, `b` numeric) | `(b+a)` |
| `b - a` (reflected) | `(b-a)` |
| `b * a` (reflected) | `((b)*(a))` |
| `b / a` (reflected) | `(b/a)` — **note: no inner parentheses** |
| `b ** a` (reflected) | `(b^a)` — **note: no inner parentheses** |
| `abs(a)` | `abs(a)` |
| `a == b` | `a=b` |
| `a < b`, `a <= b`, `a > b`, `a >= b` | `a<b`, `a<=b`, `a>b`, `a>=b` |

Observed examples (probe):

```text
m.Equation(x**2 + y == 7)        -> '(((v1)^(2))+v2)=7'
m.Equation(x - -2 >= y*1e-6)     -> '(x--2)>=((v2)*(1e-06))'
m.Equation(-x == m.tanh(y)*np.float64(2.5)) -> '(-x)=((tanh(v2))*(2.5))'
m.Minimize((x-3)**2 + (y-2)**2)  -> 'minimize ((((x-3))^(2))+(((v2-2))^(2)))'
```

### 2.1 Functions emitted by `GEKKO` methods

| Method | Emitted text |
|---|---|
| `m.abs` | `abs(z)` |
| `m.acos`, `m.asin`, `m.atan` | `acos(z)`, `asin(z)`, `atan(z)` |
| `m.acosh` | `log(z+sqrt((z)^2-1))` (expanded in Python) |
| `m.asinh` | `log(z+sqrt((z)^2+1))` (expanded in Python) |
| `m.atanh` | `0.5*log((1+z)/(1-z))` (expanded in Python) |
| `m.cos`, `m.sin`, `m.tan` | `cos(z)`, `sin(z)`, `tan(z)` |
| `m.cosh`, `m.sinh`, `m.tanh` | `cosh(z)`, `sinh(z)`, `tanh(z)` |
| `m.erf`, `m.erfc` | `erf(z)`, `erfc(z)` |
| `m.exp`, `m.log`, `m.log10`, `m.sqrt` | `exp(z)`, `log(z)`, `log10(z)`, `sqrt(z)` |
| `m.sigmoid` | `sigmd(z)` |

The expanded `acosh/asinh/atanh` forms are **not** wrapped in an outer parenthesis pair and
the `atanh` form contains a bare `0.5*` prefix, so operator precedence must be honored by the
parser; the text is not always fully parenthesized.

### 2.2 Lexical contract the Rust parser must accept

Derived from the above and from the Pyomo/AMPL converters' handling:

- **Identifiers:** entity names (`[a-z0-9_]+` after GEKKO sanitizing, see §3), possibly with an
  `int_` prefix, plus `$name` for time derivatives (§5).
- **Numbers:** Python `str()` of `int`, `float`, `numpy` scalars: `2`, `2.5`, `1e-06`, `1e+20`,
  `-3.0` (inside text, see sign rules), and potentially `nan`, `inf`, `True`/`False`. NumPy 2's
  `str(np.float64(2.5))` is `2.5` (its `repr` would differ; GEKKO uses `str`).
- **Sign runs:** unary signs appear directly after binary operators, e.g. `(x--2)`, `(x+-2)`,
  `((a)*(-b))`. The Pyomo/AMPL converters fix these with the textual rewrite `++→+`, `--→+`,
  `+-→-`, `-+→-`. **The Rust parser instead implements unary `+`/`-` directly** and does not
  depend on textual sign rewriting.
- **Binary operators:** `+ - * / ^`. `^` is exponentiation (right-associative per standard math;
  GEKKO always parenthesizes forward powers but not reflected ones — covered by parser tests).
- **Relational operators (top level of an equation only):** `=`, `<`, `<=`, `>`, `>=`. Note `=`
  (single) is equality. Strict and non-strict inequalities are textually distinct; the AMPL
  converter treats strict as non-strict. **Assumption A-1:** the Rust backend treats `<`/`>` as
  `<=`/`>=` and documents it.
- **Function calls:** the closed set in §2.1. Anything outside the supported set is a structured
  `UnsupportedFeature`/`ParseError`.
- **Objective prefix:** `minimize ` or `maximize ` followed by one expression.

### 2.3 Consequences

1. There is no Python-side AST to walk; **the adapter must parse strings** (ADR-0003).
2. String size grows with expression depth. GEKKO itself caps `m.sum()` of NumPy arrays at
   1000 elements / 15000 characters before switching to a `sum` object (§8.2).
3. NumPy arrays of GEKKO variables multiply element-wise into object arrays
   (`np.array([1.,2.])*x` → `ndarray`), so `Equations()` over arrays yields one string per
   element; the adapter sees only strings.
4. Chained comparisons such as `1 < x < 3` raise `TypeError` inside GEKKO (`__len__` on an
   unset value), so they never reach the backend.

---

## 3. Naming

| Entity | Default name | User name (`name=`) |
|---|---|---|
| `Const` | `i<N>` from a **process-global** counter `GK_Operators.count` | `re.sub(r'\W+','_',name).lower()` |
| `Param`, `FV`, `MV` | `p<len(_parameters)+1>` (shared counter across Param/FV/MV) | sanitized, lowercase |
| `Var`, `SV`, `CV` | `v<len(_variables)+1>` (shared across Var/SV/CV) | sanitized, lowercase |
| `Intermediate` | `i<N>` from the **process-global** counter | sanitized, lowercase |
| integer `FV/MV/SV/CV` | `int_` prepended (twice-guarded: in `GEKKO.*` and in the class) | |
| objects | `<type><k>` / `<type>_<k>` with `k = len(_objects)+1`, e.g. `sum_1`, `abs2_2`, `pwl3`, `periodic_obj_4` | n/a |

Observed: an `Intermediate` created in a second model in the same process was named `i1`,
because the counter is shared across all `GEKKO` instances.

**Contracts and consequences**

- Names are unique within a model only by construction; user-provided names can collide with
  defaults (e.g. a user `Var(name='v2')`). GEKKO does not check (see `gk_debug.name_check`, only
  at `debug>=3`). **The adapter must detect duplicate names and raise before solving.**
- Names are not stable across processes (intermediates/constants) and must not be used as the
  Rust entity identity. The Rust IR assigns its own dense integer IDs at extraction time, and
  keeps the GEKKO name as a display/lookup key (spec §4.3).
- Integer-ness is visible both as `.integer` and as the `int_` name prefix. The existing
  converters use the prefix. The adapter should read `.integer` and cross-check the prefix.
- Attribute access is case-insensitive via `__getattr__` (`x.name`, `x.NAME`, `x.value`,
  `x.VALUE` all work). Internally the names are stored upper-case in `__dict__`.

---

## 4. Entities, values and per-entity options

### 4.1 Class hierarchy and `type`

```text
GK_Operators
├── GKParameter          type=None   (Param)
│   └── GK_FV            type='FV'
│       └── GK_MV        type='MV'
├── GKVariable           type=None   (Var)
│   └── GK_SV            type='SV'
│       └── GK_CV        type='CV'
└── GK_Intermediate
```

`Const` is a bare `GK_Operators` with a scalar value (arrays rejected).

### 4.2 Values: `GK_Value`

- `entity.VALUE` is a `GK_Value` (list subclass wrapper). `entity.value` resolves to the same
  object through the case-insensitive getter. The payload is `GK_Value.value`: a scalar, list,
  or `ndarray` (pandas `Series` is unwrapped to `.values` on assignment).
- `GK_Value.change` tracks user edits: `False` (unchanged since last write), `True` (whole value
  replaced), or a `list` of changed indices (element assignment).
- `_write_csv()` (normal path) **mutates** values: it broadcasts scalars to `len(m.time)` arrays
  and resets `change` to `False`. After a solve, `load_results()` replaces `VALUE` with result
  lists and resets `change`.
- A value can itself be a `GK_Operators` (symbolic initialization); the CSV writer skips it.

**Contract:** The Rust adapter must read values without mutating them before solve, must
replicate the broadcast rules (scalar → horizon; length must equal `len(time)` for IMODE>3;
IMODE 1/3 only scalars; IMODE 2 permits data-length arrays), and must reproduce the change-flag
semantics after solving (§9). The change flag decides, on repeated solves, whether a user
value overrides the backend's carried-over state — this is central to MPC/MHE cycling (§10).

### 4.3 Option lists (from `properties.py`)

Write-protection: setting an **output** option raises `AttributeError` unless the value is a
tuple `(True, value)`; setting an unknown option raises. Inputs and inouts are free to set.

| Type | Inputs | Inout | Outputs |
|---|---|---|---|
| `Param` | LOWER, UPPER | VALUE | — |
| `FV` | + CRITICAL, DMAX, DMAXHI, DMAXLO, FSTATUS, MEAS, PSTATUS, STATUS, VDVL, VLACTION, VLHI, VLLO | VALUE | LSTVAL, NEWVAL |
| `MV` | FV inputs + COST, DCOST, MV_STEP_HOR, REQONCTRL, TIER | VALUE | FV outputs + AWS, DPRED, NXTVAL, PRED |
| `Var` | LOWER, UPPER | VALUE | — |
| `SV` | + FSTATUS, MEAS | VALUE | MODEL, PRED |
| `CV` | SV inputs + COST, CRITICAL, FDELAY, MEAS_GAP, PSTATUS, SP, SPHI, SPLO, STATUS, TAU, TIER, TR_INIT, TR_OPEN, VDVL, VLACTION, VLHI, VLLO, WMEAS, WMODEL, WSP, WSPHI, WSPLO | VALUE, BIAS | SV outputs + LSTVAL |

Constructor defaults are `None` for nearly everything, i.e. "use backend default". Exceptions
observed: `CV.FDELAY = 0`, `CV.TR_INIT = 0`. Numerical defaults applied when an option is `None`
are documented per option in the compatibility manifest and validated by tests (Assumption A-2).

Bounds: `lb`/`ub` set `LOWER`/`UPPER`. `pwl(..., bound_x=True)` and `cspline(..., bound_x=True)`
set bounds on the user's variable as a side effect.

### 4.4 `MEAS` and `.meas()`

`FV.meas()` / `CV.meas()` set `MEAS` on the entity (and may write tag metadata into `_path`).
Setting `MEAS` directly does not write files. In GEKKO cycling, a non-`None` `MEAS` applies at
the last horizon point minus `FDELAY` for CVs in IMODE 5/8, and otherwise per A-26, and is then
reset to `None`.
**Contract:** the adapter reads `MEAS` attributes, never external files, and resets `MEAS` after a
successful extraction to match GEKKO's consume-once semantics.

---

## 5. Differential notation

- `x.dt()` returns `GK_Derivative('$' + x.name)`; calling it returns itself.
- In equation text a derivative is the token `$name`, e.g. `'$v1=((((-p1))*(v1))+p2)'`.
- Only first derivatives of a named Var/SV/CV/MV are expressible this way. A derivative of an
  expression must be introduced through an auxiliary variable by the user.
- In IMODE 1–3 every derivative is zero (A-48): differential equations reduce to their
  steady-state balance.
- `m.integral(x)` is sugar: creates `y = Var(0)` and `Equation(y.dt() == x)`.

**Contract:** a variable is a differential state iff `$name` appears in some equation. In dynamic
modes (IMODE ≥ 4) `m.time` is required; in steady-state modes (IMODE 1–3) `$name` evaluates to 0.

---

## 6. Equations, intermediates and objectives

- `Equation(expr)` stores `EquationObj(str(expr))`; lists/tuples recurse. `Equations(list)` is the
  same. Equation text has exactly one top-level relational operator.
- `Intermediate(expr)` stores the expression string in `_inter_equations[k]` and the
  `GK_Intermediate` in `_intermediates[k]`. Intermediates are **explicit definitions**
  (`name = expr`), evaluated in declaration order, and may reference earlier intermediates.
  The Pyomo/AMPL converters model them as extra variables plus equality constraints.
  **Decision for Rust:** treat them as shared sub-expression definitions (inlined into the DAG),
  not as extra decision variables (ADR-0003). Their values are written back after a solve.
- Objectives: `Obj`/`Minimize` → `"minimize " + expr`, `Maximize` → `"maximize " + expr`.
  Multiple objectives are **summed** (`OBJFCNVAL` is documented as the sum, see
  `GKConverter.get_objective_values`); `maximize f` contributes `-f` to a minimization.
  In dynamic modes the objective expression is evaluated at each collocation node after `t_0` and
  summed (Assumption A-3).

---

## 7. Connections

`Connection(var1, var2=None, pos1=None, pos2=None, node1='end', node2='end')` appends strings:

| Call | Strings appended |
|---|---|
| `Connection(a, b)` | `a=b` (alias / merge: `b` becomes an alias of `a`) |
| `Connection(a)` | `a=fixed` |
| `Connection(a, 3.0)` | `a=3.0`, `a=fixed`, and records `(0, 3.0)` in `a._override_csv` |
| `fix(a, val, pos)` | `Connection(a, val, pos1=pos)` |
| `fix_initial(a, v)` | `p(1).n(1).a=v` (+ `=fixed` if numeric) |
| `fix_final(a, v)` | `p(end).n(end).a=v`, `p(end).n(end).a=fixed` |
| `free(a, pos)` | `a=calculated` or `p(pos).n(end).a=calculated` |
| `free_initial(a)` / `fixed_initial=False` | `p(1).n(1).a=calculated` |
| object wiring | `a = obj.attr` or `a = obj.attr[i]` (**spaces around `=`**) |

Spacing is inconsistent (`=` vs ` = `). Position syntax is `p(<int|end>).n(<int|end>).<name>`.

**Contracts**

- Default dynamic semantics: differential states have a **fixed initial condition** at
  `p(1).n(1)` unless freed (Assumption A-4).
- Value connections pin values via `_override_csv`.
- `Connection` validates little (TODOs in source). The adapter validates: referenced names
  exist, positions are within the horizon, FV-to-point rules.
- Object wiring connections are not general equalities; they bind object ports (§8).

---

## 8. Built-in objects

### 8.1 Representation

Each object is the string `"<objname> = <objtype>"` (optionally with an argument, e.g.
`sum_1 = sum(3)`) in `_objects`, plus port bindings in `_connections`, plus — for data-driven
objects — **data files written to `_path` at definition time** and listed in `_extra_files`.

| Builder | Object string | Data files in `_path` | Notes |
|---|---|---|---|
| `abs2(x)` | `abs2_k = abs` | — | MPCC-based smooth abs |
| `abs3(x)` | (none: equations + `int` var) | — | binary var; **sets `options.SOLVER = 1`** |
| `arx(p, y, u)` | `sysak = arx` | `sysak.txt`, `.alpha.txt`, `.beta.txt`, `.gamma.txt` | time series; ports `u`, `y` (or `u[i]`, `y[i]`) |
| `axb(A, b, …)` | `axbk = axb` | `axbk.txt`, `.a.txt`, `.b.txt` | ports `x[i]`; prints debug output to stdout |
| `bspline(...)` | `bsplinek = bspline` | `bsplinek_info.csv`, `_x.csv`, `_y.csv`, `_z.csv` | 2-D spline; ports `x`, `y`, `z` |
| `cspline(x, y, xd, yd)` | `csplinek = cspline` | `csplinek.csv` | 1-D spline; ports `x_data`, `y_data` |
| `delay(u, y, steps)` | via `arx` | arx files | |
| `if2` | equations using `sign2` object | — | MPCC |
| `if3` | equations + `int` var | — | binary; sets `SOLVER = 1` |
| `integral(x)` | equation only | — | `y.dt() == x` |
| `max2/min2/sign2` | `max2_k = max`, `min2_k = min`, `sign2_k = sign` | — | MPCC; ports `x[1]`, `x[2]`, `y` (sign: `x`, `y`) |
| `max3/min3/sign3` | equations + `int` var | — | binary |
| `periodic(v)` | `periodic_obj_k = periodic` | — | `v[end] = v[0]` |
| `pwl(x, y, xd, yd)` | `pwlk = pwl` | `pwlk.txt` | piecewise linear |
| `qobj(b, A, …)` | `qobjk = qobj` | `qobjk.txt`, `.a.txt`, `.b.txt` | quadratic objective; ports `x[i]` |
| `sos1(values)` | equations + `int` vars | — | discrete |
| `state_space(A,B,C,…)` | `statespacek = lti` | `statespacek.txt`, `.a.txt`, `.b.txt`, `.c.txt` (+ `.d`, `.e`) | creates SV (`x[i]`), MV (`u[i]`), CV (`y[i]`) |
| `sum(list)` | `sum_k = sum(n)` | — | NumPy ≤1000 elements is inlined as `+` text instead |
| `vsum(x)` | `vsum_obj_k = vsum` | — | sum over horizon |
| `sysid(...)` | builds and **solves** a GEKKO model internally | — | out of scope |

Object strings and file names above were confirmed by the probe (`k` = `len(_objects)+1`).

### 8.2 Contracts and decisions

- The Python side records each object's type, ports, and data files. **Each supported object has
  its own written mathematical specification** in `docs/numerical/` plus unit and Python tests.
- Data for `pwl`, `cspline`, `arx`, `axb`, `qobj`, `state_space`, `bspline` is written by GEKKO's
  builders into `_path` and read by the Rust adapter per ADR-0009 (see
  `docs/numerical/object-data.md`).
- Objects that introduce integer variables (`abs3`, `if3`, `max3`, `min3`, `sign3`, `sos1`) are
  plain equations on binary variables; since ADR-0017 they are solved by branch and bound, never
  relaxed.
- MPCC objects (`abs2`, `max2`, `min2`, `sign2`, `if2`) are formulated as complementarity
  constraints (A-21, A-37, `docs/numerical/complementarity.md`).
- `sum` and `vsum` are lowered directly to linear equations (A-14, A-37).

---

## 9. Results and status write-back

`GEKKO.solve()` dispatches directly to `gekko_rust.solve()`, which solves in-process in Rust and
writes results back into the `GEKKO` instance in memory:

- Global outputs: `APPINFO`, `APPINFOCHG`, `APPSTATUS`, `CTRLMODE`, `ITERATIONS`, `OBJFCNVAL`,
  `SOLVESTATUS`, `SOLVETIME`. Global inouts: `BAD_CYCLES`, `COLDSTART`, `CTRL_HOR`, `CTRL_TIME`,
  `CYCLECOUNT`, `PRED_HOR`, `PRED_TIME`.
- Defaults before any solve: `APPSTATUS=1`, `SOLVESTATUS=1`, `OBJFCNVAL=0.0`, `ITERATIONS=1`,
  `SOLVETIME=1.0`, `CYCLECOUNT=0`. **These defaults read as success.** A solve failure must
  explicitly set `APPSTATUS=0` and `SOLVESTATUS=0` (and raise `SolveError` when `debug >= 1`),
  never leave the defaults in place (spec Rule 1, §4.4; Assumption A-5).
- `CYCLECOUNT` increments on each successful solve.

**Contract for the Rust result adapter:**

1. Write `VALUE` as a Python list (length 1 for steady state, `len(time)` for dynamic), set
   `change = False`.
2. Write intermediates' `value.value` and reset `change`.
3. Write global outputs through `m.options.__dict__` or `(True, value)` tuples.
4. Write per-entity outputs computed by the Rust backend (`FV`: `NEWVAL`/`LSTVAL`; `MV`:
   `NEWVAL`/`NXTVAL`/`LSTVAL`/`PRED`/`DPRED`/`AWS`; `SV`: `MODEL`/`PRED`; `CV`:
   `MODEL`/`PRED`/`LSTVAL`/`BIAS`). Never fabricate uncomputed outputs.
5. Increment `CYCLECOUNT` on success.
6. Attach a Rust-specific diagnostics object (`m._rust_result`: lazy `RustSolveResult` backed by
   `NativeSolveResult` with `as_numpy()` and plotting/diagnostic properties) — new attribute, no
   clash.

---

## 10. Repeated solves and state

The Rust backend holds per-model session state in memory (shifted grid `VALUE`s, `BIAS`, MHE
estimation windows in `_gekko_rust_meas`, `TR_INIT=1` trajectory starts in `_gekko_rust_tr`,
frozen CV default set points in `_gekko_rust_cv_sp`, and Rust-owned collocation + primal-dual
warm-start state in `_gekko_rust_warm` as `NativeWarmStart`), attached to the `GEKKO` instance
(it is not hashable, see §12). Values whose `change` flag is `False` come from the session state
with `TIME_SHIFT` and fractional `FSTATUS` blending applied; changed values override it (A-26,
A-27, A-28). `clear_data()` clears all `_gekko_rust_*` cached state.

For cross-process persistence (when Python exits between MPC/MHE cycles), `m.save_state()` /
`m.load_state()`, `m.export_state()` / `m.import_state()`, and `m.solve(state_file=...)`
persist and restore this full `CycleState` in binary (`.gkstate`, default) or JSON (`.json`)
format without leaving temporary solver files behind.

---

## 11. Solver dispatch (the integration point)

### 11.1 Option validation

`SOLVER_EXTENSION` is a plain input option (default `0`). `GKGlobalOptions.__setattr__` checks
**only the option name, never its value.** Assigning `"RUST"` is accepted silently.

### 11.2 Direct dispatch in `GEKKO.solve()`

`GEKKO.solve()` calls `gekko_rust.solve()` directly for the Rust-native backend (and
`gekko_rust.install_extension()` also routes `m.options.SOLVER_EXTENSION = "RUST"` cleanly on
unmodified GEKKO 1.3.3, preserving the `debug` argument).

When `SOLVER_EXTENSION` selects an external converter (`AMPL`, `PYOMO`), `solver_extension()`
dispatches to `solver_extension_amplpy` or `solver_extension_pyomo`.

### 11.3 Integration contract

1. Direct `GEKKO.solve()` and `SOLVER_EXTENSION = "RUST"` (case-insensitive) both call
   `gekko_rust.solve(self, disp=disp, debug=debug)` without requiring a string `m.options.SOLVER`;
   numeric `SOLVER` values are ignored on the Rust path (ADR-0005).
2. No external process or network call is made on the solve path.
3. Result write-back is owned by `gekko_rust.solve` rather than `solve_with_converter` (which
   writes scalar `VALUE = [scalar]` lists unsuitable for dynamic models).

### 11.4 Side effects that happen before dispatch (must be accounted for)

- `GEKKO.__init__` **always** creates a temp directory (`tempfile.mkdtemp`).
- `GEKKO(remote=True)` is rejected before solving (`model.remote_true`); users must construct
  with `remote=False`.
- Integer variables are solved as integers by branch and bound (ADR-0017, A-39), never relaxed.
- `solver_options` dict is converted to a list of `"key value"` strings before dispatch.
- Object builders (`pwl`, `cspline`, `arx`, …) write data files into `_path` at model definition
  time, independent of the solver (ADR-0009).
- Importing `gekko` imports `gk_mcp` (stdlib `subprocess` is imported, not called).

### 11.5 Proof obligations for in-process isolation (`isolated_solve`)

The `isolated_solve` pytest fixture (`tests/python/conftest.py`) enforces for every Rust-path
test:

1. `subprocess.Popen`, `subprocess.run`, `subprocess.call`, `subprocess.check_call`,
   `subprocess.check_output`, `os.system`, and `os.startfile` raise `ExternalProcessBlocked`.
2. `urllib.request.urlopen` and `socket.socket.connect` raise `ExternalProcessBlocked`.
3. Every solve completes strictly in-process without spawning external binaries or opening
   network connections.

---

## 12. Pinned contract tests to write in Phase 0/1

Each row becomes a test in `tests/compatibility/test_gekko_1_3_3_contracts.py`, failing loudly
if a future GEKKO release changes the behavior.

| ID | Contract |
|---|---|
| C-01 | Operator text table of §2 (each operator, forward and reflected) |
| C-02 | Function text table of §2.1, including expanded `acosh/asinh/atanh` |
| C-03 | Default naming of §3, including the process-global intermediate counter |
| C-04 | `name=` sanitizing and lower-casing |
| C-05 | `$name` derivative token |
| C-06 | Objective prefixes `minimize `/`maximize ` |
| C-07 | Connection string forms of §7, including spacing variants |
| C-08 | Object string forms for `sum`, `vsum`, `periodic`, `abs2`, `pwl`, `cspline` |
| C-09 | Option lists of §4.3 equal `properties.py` |
| C-10 | Global option defaults (§9) |
| C-11 | `SOLVER_EXTENSION` dispatch behavior of §11.3 on unpatched GEKKO |
| C-12 | `GK_Value.change` transitions on scalar set, array set, element set |
| C-13 | GEKKO entities are unhashable (adapter must not use them as dict keys) |
| C-14 | Output-option write protection and the `(True, value)` override |

---

## 13. Assumptions and open questions

| ID | Item | Validation |
|---|---|---|
| A-1 | Strict `<`/`>` are treated as `<=`/`>=` | `test_07_inequalities`; documented in manifest |
| A-2 | Numeric defaults for `None` options | Documented per option in `manifest.toml`; validated by option tests |
| A-3 | Dynamic objectives are summed over every collocation node after t_0, interior nodes included (for NODES > 2) | Validated (Phase 6): `tests/python/test_dynamic.py`, `crates/gekko-rs-solvers/tests/optimal_control.rs` |
| A-4 | Differential states have fixed initial conditions by default | Validated (Phase 5): in IMODE 4 every variable keeps its given value at t_0 (A-15) |
| A-5 | `APPSTATUS`/`SOLVESTATUS` = 1 success, 0 failure | `test_hs071_through_m_solve`, `test_infeasible_raises_and_sets_failing_status` |
| A-6 | `^` with reflected powers (`2^x^y`) parses with standard right associativity | Parser unit tests and `test_property_expressions.py` |
| A-7 | `NODES` counts collocation points per element including the start point | Validated (Phase 5): Gauss–Lobatto points, NC = X D⁻¹ matches GEKKO's `hw_collocation.py` table (`collocation_matrix_matches_gekko_table`), NODES = 2 is implicit Euler (`test_hw_collocation_implicit_euler`), global order NODES − 1 measured (docs/numerical/collocation.md) |
| A-8 | `sigmd(x)` (from `m.sigmoid`) is the logistic function 1/(1+e^-x) | `test_13_sigmoid_equations_array` |
| A-9 | Derivative of `abs` at 0 is the subgradient 0 (and `abs''` = 0) | `derivative_domain_errors_are_reported_not_clamped` |
| A-10 | IMODE 1 (steady-state simulation) is solved as the NLP "find x with c(x) in its bounds", i.e. by the same interior-point method as IMODE 3 with no objective; for a square system without bounds this is a damped Newton method | `test_imode1_square_system_is_newton`, `square_system_with_singular_jacobian_at_start` |
| A-11 | `FV.STATUS=1` makes the FV a single decision value in IMODE 3 and has no effect in IMODE 1 (simulation has no degrees of freedom) | `test_fv_status_1_is_a_decision_in_imode3`, `test_fv_status_0_and_imode1_status_stay_fixed` |
| A-12 | `RTOL`/`OTOL` map to one tolerance `tol = min(RTOL, OTOL)` on the scaled KKT error of docs/numerical/interior-point.md §6; `MAX_ITER`, `MAX_TIME` are the iteration and wall-clock limits; `SOLVER` is ignored on the Rust path | `test_options_map_to_solver_settings` |
| A-13 | Numerical validation criteria: primal feasibility and KKT stationarity checked independently (docs/compatibility/drop-in.md); where multiple optima exist, each point must satisfy KKT conditions | `tests/python/test_corpus_drop_in.py`, `tools/corpus/kkt_check.py` |
| A-14 | Steady state: `Connection(a, b)` between two `m.Var` merges them; `b` is an alias of `a`, has no variable of its own, and takes `a`'s value; `a` keeps its own bounds and initial value and `b`'s are ignored (GEKKO docstring: "the first variable retains all of the properties"). Chains resolve to the first variable. A `sum(n)` object adds the equation `y = x[1] + … + x[n]` for its connected ports (inputs may be variables or parameters); each port must be bound exactly once. Connections that involve parameters/FV/MV/SV/CV, values (`fixed`, a number), `calculated` or positions stay unsupported | `lower.rs` tests `sum_object_and_alias`, `alias_chains_resolve_to_first`, `bad_connections_are_reported`; `test_m_sum_object_through_m_solve`, `test_connection_merges_two_vars`, `test_unsupported_connections_raise_before_solving` |
| A-15 | IMODE 4: equations are imposed at every collocation node after t_0 but not at t_0, where every variable (differential or algebraic) keeps its given value; a parameter (Param, MV, FV) is held over each interval: interior nodes of interval k use its value at t_{k-1} and the end node its value at t_k | `index1_algebraic_and_parameter_input`, `test_decay_with_mv_input_and_intermediate` |
| A-16 | IMODE 4 is simulation: an MV is an input trajectory, SV and CV are state variables, FV STATUS has no effect, and tuning or set-point options (STATUS, FSTATUS, SP, COST, ...) have no effect. `MEAS` on an FV/MV applies over the horizon, on a CV is ignored, and on an SV is rejected (A-26) | `test_decay_with_mv_input_and_intermediate`, `test_measurement_rejected_before_solving`, `measurements_are_rejected` |
| A-17 | `c.value = x` after `c = m.Const(...)` stores a lowercase `value` attribute that GEKKO writes to the model instead of `VALUE`; it can be an expression of other constants. The adapter reads `c.__dict__["value"]` when present, and Rust folds a symbolic value to a number (non-constant → InvalidModel) | `symbolic_constants_fold` |
| A-18 | IMODE 6 (docs/numerical/mpc-option-semantics.md part 3): an MV with STATUS = 1 has one value per time step, u at t_0 fixed at its value, a move allowed at t_1 and then every MV_STEP_HOR steps; with MV_TYPE = 0 it is held like a parameter (A-15: interior nodes of step k use u_{k−1}, the node t_k uses u_k), with MV_TYPE = 1 it moves linearly from u_{k−1} to u_k (at the rounded points of A-49); the move at step k costs DCOST·(1 + MV_DCOST_SLOPE·(k − 1))·\|Δu_k\|^p with p = CV_TYPE; DMAX/DMAXHI/DMAXLO limit Δu_k to the value times h_k / h_1 (scaled by step length on a non-uniform grid); COST adds COST·u_k for k ≥ 1. An FV with STATUS = 1 is one value over the horizon. A CV with STATUS = 1 adds, at every collocation node of steps k ≥ max(1, CV_WGT_START − 1) (1-based horizon indexing; interior nodes included, like A-3), WSP·(y_k − r_k)² (CV_TYPE = 2) or WSPHI·max(0, y_k − r⁺_k) + WSPLO·max(0, r⁻_k − y_k) (CV_TYPE = 1), where r solves τ r' + r = SP (SPHI, SPLO) from the set point (TR_INIT = 0) or from y(t_0) with a band TR_OPEN·(SPHI − SPLO) wide (TR_INIT ≥ 1), discretized by the model's collocation; COST adds COST·y_k. Defaults follow GEKKO conventions with set points per A-45 and TAU = 1. ℓ₁ move slacks are bounded by min(UPPER − LOWER, DMAX) when finite, which never cuts the optimum | Closed-form tests in `tests/python/test_dynamic.py` and `crates/gekko-rs-solvers/tests/optimal_control.rs` |
| A-19 | A value outside [LOWER, UPPER] (scalar or trajectory, any entity) is moved to the nearer limit before solving | `lower.rs` unit tests and dynamic solver tests |
| A-20 | `fix`, `free`, `fix_initial`, `fix_final`, `free_initial`, `free_final` and `Connection` with positions (gekko.py 1.3.3 writes `[p(i).n(j).]x = value | fixed | calculated` and `a = p(i).n(j).b`). `p(i).n(j)` is node j of step i: node 1 is t_{i−1}, node NODES (`end`) is t_i, interior nodes are the collocation nodes, and `p(0).n(end)` is t_0. `x = value` fixes the copies at that point to the value and also overrides the value array where GEKKO's `_override_csv` does (index 0 without a position, the last index for `end`, else i); `x = fixed` fixes the copies at their current values; `x = calculated` gives them the entity's bounds (frees t_0 too). `m.free(p)` on a Param makes it a variable at every node; on an FV/MV it is rejected (`conn.free`). `a = p(i).n(j).b` with an FV `a` is the equality a = b(t). Steady state: fixing or freeing without a position applies to the one value; a position is rejected (`conn.position`) | `test_free_initial_and_fix_final`, `test_fix_at_position_zero_sets_the_initial_value`, `test_fv_tied_to_final_value`, `test_freed_parameter_becomes_a_decision`, `test_steady_state_fix_and_free`, `position_connections_parse`, `horizon_points_follow_gekko_positions` |
| A-21 | `m.periodic(x)`: x(t_N) = x(t_0), with t_0 still fixed (gekko.py docstring). `m.sign2(x)` (`sign` object): x = s_b − s_a, s_a, s_b ≥ 0, −1 ≤ y ≤ 1, and complementarity slacks without extra objective penalty terms | `test_periodic_fv_rate_is_zero`, `test_periodic_mv_returns_to_its_start`, `test_sign2_switches_at_zero` |
| A-22 | Before the first solve (CYCLECOUNT = 0), a CV's MEAS has no effect in IMODE 6: BIAS stays at its given value (0) and the CV starts from its value. Later solves: A-26 | `test_cv_measurement_before_first_solve_has_no_effect` |
| A-23 | IMODE 2: one copy of the steady-state model per data row (the length of the array values); an FV with STATUS=1 is one value for all rows, an MV with STATUS=1 one free value per row with no move cost; a CV is fitted with FSTATUS=1 (default 1, A-24); fix/free/position connections are rejected (docs/numerical/estimation.md) | `test_imode2_regression_matches_least_squares`, `test_imode2_mv_per_row`, `test_imode2_without_decisions_is_a_simulation_per_row` |
| A-24 | Measurement terms (IMODE 2 and 5, CV FSTATUS default 1): EV_TYPE=2 → WMEAS (y − ŷ)² + WMODEL (y − y_p)²; EV_TYPE=1 → WMEAS (e⁺ + e⁻) outside a band of half-width MEAS_GAP/2 (default 1e-3) plus WMODEL \|y − y_p\|. The prior y_p is the CV's value array (on later cycles its shifted values, A-26). IMODE 5 penalizes t_1 … t_N (t_0 is fixed); IMODE 5 measures MV moves with EV_TYPE and adds a STATUS=0 MV's DCOST move cost as a constant | `test_imode5_decay_rate_l2`, `test_imode5_l1_dead_band`, `imode_5_fixed_mv_move_cost_is_an_objective_constant` |
| A-25 | COLDSTART ≥ 1 turns FV/MV decisions, CV set points and IMODE 2/5 measurement terms off for that solve and is reset to 0 after success; COLDSTART = 2 also starts from an interval-by-interval solve (`gekko_rs_solvers::sequential`), which changes only the starting point | `test_coldstart_turns_decisions_off`, `test_coldstart_2_sequential_start_simulation`, `test_coldstart_drops_measurement_terms`, `sequential_start_is_the_implicit_euler_solution` |
| A-26 | Cycling (solves after the first, CYCLECOUNT ≥ 1, dynamic modes): values the user did not set since the last solve are the previous solution moved TIME_SHIFT steps toward t_0 (last value repeated; FV/MV clipped to their bounds); changed indices keep the user's values. MEAS applies only to an entity whose change flag is False (a MEAS set together with new values is dropped). FV/MV MEAS: whole horizon in IMODE 4 and for STATUS=0 in IMODE 6; t_N for a STATUS=0 MV in IMODE 5; t_0 for an IMODE 6 MV decision, whose t_0 otherwise keeps its last measured value when FSTATUS = 1 (default; shifted with FSTATUS = 0). CV MEAS: IMODE 6 BIAS = MEAS − y(t_0), objective on y + BIAS, reported values unbiased, BIAS kept otherwise; a STATUS=0 CV in IMODE 6 starts from its MEAS instead; IMODE 5 window = previous window shifted with MEAS at t_{N−FDELAY} (the adapter keeps it between solves; node-level rules in A-27); IMODE 4 ignores it. Steady-state MEAS, SV MEAS, fractional FSTATUS on FV/MV, and MEAS on an FV decision or an IMODE 5 MV decision are rejected | `tests/python/test_cycling.py` |
| A-27 | IMODE 5 with interior collocation nodes (NODES ≥ 3): the estimation window has a measurement and a prior slot at every collocation node, and terms are summed over every node after t_0. A first solve (or new values) has data at the grid points only. After a solve, a slot that had a measurement or a prior takes the solution as its prior; the slots move TIME_SHIFT intervals toward t_0; in each new interval the grid point repeats the last measurement with the previous solution at t_N as prior, and an interior node copies the grid point before it (data held like a parameter, A-15); then MEAS goes to t_{N−FDELAY} | `test_mhe_window_at_interior_nodes`, `cycle_window_moves_node_slots_and_holds_data_in_the_new_interval` |
| A-28 | IMODE 6, CV with TR_INIT = 1 on repeated solves: the reference trajectories of SP, SPHI and SPLO start at y(t_0) + BIAS on the first two solves and after a cold start (as TR_INIT = 2 on every solve); from the third solve on they continue from the previous solve's trajectories at the new t_0 (values at t_s for TIME_SHIFT s, in the model's collocation discretization, A-18). The adapter keeps those starts between solves | `test_reference_trajectory_continues_with_tr_init_1` |
| A-29 | `m.cspline(x, y, x_data, y_data)`: y = S(x) with S the C² natural cubic spline through the sorted data (second derivatives M with M₀ = Mₙ₋₁ = 0 solving h[i-1] M[i-1] + 2(h[i-1]+h[i]) M[i] + h[i] M[i+1] = 6(s[i] − s[i-1])), continued by its first and last cubic pieces outside the data; repeated x values are an error | `test_splines.py::test_cspline_imode2_matches_scipy`, `::test_cspline_unequal_spacing_matches_scipy_natural`, `::test_cspline_corpus_example_reaches_natural_minimum`, `::test_cspline_minimum_of_a_spline`, `::test_cspline_linear_data_is_exact_outside` (docs/numerical/object-data.md) |
| A-30 | `m.bspline(x, y, z, tx, ty, c, data=False, kx, ky)`: z = Σ c[i·(ny−ky−1)+j] B_i(x) B_j(y) (FITPACK `bispev`), with x and y clamped to the knot span; outside it the partials are those at the clamped point (not zero). `data=True`: see A-40 | `test_splines.py::test_bspline_knots_imode2_matches_fitpack`, `::test_bspline_knots_minimum_is_a_corner` |
| A-31 | IMODE 4 (simulation), COLDSTART < 2: when the simultaneous solve from GEKKO's starting point ends `locally_infeasible`, the adapter retries once from the interval-by-interval start of COLDSTART = 2 (`gekko_rs_solvers::sequential`), solving the same compiled model; the retry is printed in the solve log, kept in `m._rust_result.retry`, and ITERATIONS/SOLVETIME count every solve. It changes only the starting point, never the problem | `test_imode4_locally_infeasible_retries_from_sequential_start` (Van der Pol on [0, 20]: first solve locally infeasible; result equals an independent implicit-Euler/Newton integration to 1e-4), `test_imode4_no_retry_when_first_solve_converges_or_coldstart_2` |
| A-32 | `m.pwl(x, y, x_data, y_data)`: y = L(x), the piecewise-linear interpolant through the data sorted by x (GEKKO sorts them), the first and last segments continued outside; repeated x values are an error. No extra objective terms are added. A fixed input (constant or fixed parameter) evaluates the interpolant directly; an input the solver can move uses the segment form with complementarity conditions and an exact penalty ([complementarity.md](../numerical/complementarity.md)), so an optimum at a break point converges; answers are local optima | `test_splines.py::test_pwl_imode2_matches_piecewise_linear_values`, `test_pwl_fixed_input`, `test_pwl_optimum_at_a_break_point`, `test_pwl_optimum_at_a_bound`, `test_pwl_smooth_term_and_kinks`, `test_pwl_nonconvex_minimum_is_a_data_point`, `test_pwl_decision_in_imode6`, `test_pwl_path_across_break_points_converges` |
| A-33 | The solver evaluates the whole model, intermediates included, at every point it accepts, so an intermediate that cannot be evaluated (domain error, e.g. `log` of a negative value) at the start is a `DomainEvaluationError` naming it, and trial points where one fails are rejected like any other domain error. If one still cannot be evaluated when the results are read (defensive: not reachable from a successful solve today), it is written back as NaN (every failing time point in dynamic modes), the others keep their solved values, `m.solve()` warns (`RuntimeWarning` naming it) and `m._rust_result.intermediates_error` holds the message | `lenient_intermediates_fail_one_at_a_time` (core), `test_failing_intermediate_is_an_evaluation_error_before_solving`, `test_failed_intermediate_is_nan_not_stale`, `test_solve_report_has_no_intermediate_error_normally` |
| A-34 | IMODE 2 solved again with a different number of data rows (gekko `brain.think` after `brain.learn`): GEKKO marks only the arrays changed since the last solve, and the first of them sets the rows. An unchanged array of the old length is not data for the new rows: equal values (an FV's one value) apply to every row; a variable's values become a guess from its first value, and a CV has no measurements on that solve. An unchanged parameter with differing values stays an error | `test_estimation.py::test_imode2_rows_change_between_solves` |
| A-35 | IMODE 7 builds the IMODE 4 model and integrates it (shooting.md §4): single shooting by default, multiple shooting with `m.solver_options = ['shooting multiple']`; Radau IIA by default (rtol 1e-8, atol 1e-10), `integrator rk45`, or `integrator lobatto` (GEKKO's collocation with NODES, one step per interval, the inputs held as in A-15, matching simultaneous IMODE 4). Adaptive methods hold every input over an interval at its value from the interval's start (the limit of A-15 as NODES grows), recompute the algebraic variables with the new inputs at each grid point, and start from algebraic values consistent at t_0. Bounds and inequalities are checked at the grid points after t_0 (`bound_violated`), never imposed; an integration failure is `integration_failed`, never handed to a simultaneous solve | `tests/python/test_sequential.py` (`test_lobatto_imode7_equals_simultaneous_imode4`, closed forms for Radau and RK45, single = multiple shooting, held inputs on a nonuniform grid, crossed bound, rejections); `integrate.rs` and `shooting.rs` unit tests (orders, stiff and DAE closed forms, sensitivities against finite differences) |
| A-36 | IMODE 8 and 9 build the IMODE 5 and 6 problems with NODES = 2 (objective, measurement and set-point terms on the grid points only) and solve them by shooting (shooting.md §5): multiple shooting by default, `shooting single` on request; integrators as in A-35. The model's equality equations and collocation rows are replaced by integration, every other row stays. A piecewise decision (MV, STATUS = 1, MV_TYPE = 0) acts over the interval it ends, `u_k` on `(t_{k−1}, t_k]`, fixed parameters as in A-35; `integrator lobatto` keeps A-15 and gives the IMODE 5/6 answer. Adaptive integrators solve the exact-dynamics optimum. Since A-46 the multipliers are reported: `lambda_`, `z_lower`, `z_upper` belong to the IMODE 5/6 problem on the NODES = 2 transcription, recovered from the shooting solve (shooting-pins.md §5), and `m._rust_result.costates` gives each differential variable's costate on t_0 … t_N | `tests/python/test_sequential.py` IMODE 8/9 tests (true rate recovered; lobatto = IMODE 5/6; closed-form trajectory and finite-difference optimality; single = multiple); `shooting_ocp.rs` unit tests |
| A-37 | `m.vsum(x)` (object `vsum`, ports `x`, `y`): y = x in IMODE 1/3; in IMODE 2 y = Σ x over the data rows, the same value in every row. In IMODE 4 to 9 it is rejected (`obj.vsum`). `m.max2`, `m.min2`, `m.abs2` (objects `max`, `min`, `abs`): the exact functions max(x1, x2), min(x1, x2), \|x\|, by slacks s1, s2 ≥ 0 with s1 · s2 = 0 (docs/numerical/complementarity.md) when an input can move, and by the closed form when every input is a constant or fixed parameter | `tests/python/test_logic_objects.py` |
| A-38 | `m.arx(p)` (object `sysaN = arx`, files `<name>.txt` with nu, ny, nb, na and `.alpha/.beta/.gamma.txt`): on the grid points k = 1 … N, y_l[k] = Σ_i α[i][l] y_l[k−i] + Σ_j Σ_q β[l][j][q] u_q[k−j] + γ_l, with every y and u before t_0 taken as 0 and y[0] its initial value; the grid index counts points, so uneven spacing does not enter. Each output uses only its own past (α is na × ny). NODES must be 2 | `tests/python/test_logic_objects.py::test_arx_*` |
| A-39 | Integer variables (ADR-0017): solved by branch and bound in IMODE 1–6 whatever `SOLVER` says. In IMODE 7 the equations must make them whole numbers: the integrated values are checked (within `minlp_integer_tol`) and rounded, and a fractional one fails the solve. IMODE 8/9 are rejected. Supported option strings: `minlp_maximum_iterations` (nodes, default 10 000), `minlp_max_iter_with_int_sol` (nodes after the first integer solution, default unlimited), `minlp_as_nlp` (1 = relaxation, reported), `minlp_branch_method` 1–4, `minlp_integer_tol` (default 1e-3), `minlp_gap_tol` (relative to max(1, \|incumbent\|); default 1e-6), `nlp_maximum_iterations`, `minlp_print_level` (display only). An integer answer is reported at exact whole numbers | `tests/python/test_integer.py`, `crates/gekko-rs-solvers/tests/minlp.rs` |
| A-40 | `m.bspline(x, y, z, x_data, y_data, z_data, data=True, kx, ky, sf)`: the tensor-product spline is fitted to the grid data by Dierckx's method (FITPACK `regrid`, scipy `RectBivariateSpline(s=sf)`; GEKKO's docstring): sf = 0 interpolates, sf ≥ the polynomial patch's residual gives that patch, otherwise knots are added and the derivative jumps are smoothed until Σ (z − S)² = sf within 0.1 %. sf defaults to nx·ny·0.01 (GEKKO) | `tests/python/test_splines.py::test_bspline_data_*`, `crates/gekko-rs-core/src/grid_fit.rs` tests; [grid-smoothing.md](../numerical/grid-smoothing.md) |
| A-41 | `m.axb(A, b, x, etype, sparse)` and `m.qobj(b, A, x, otype, sparse)` are read from the files GEKKO writes (`<name>.txt` header, `.a.txt`, `.b.txt`; dense rows or 1-based `row,col,value` / `row,value` COO lines). axb adds one row `Σ_j A_ij x_j (=, ≤, ≥) b_i` per row of A; GEKKO keeps only `etype[0]`, so `<` and `<=` are both `≤`. qobj adds `½ xᵀA x + bᵀx` to the objective, minimized or maximized and summed with any other objective; GEKKO stores Aᵀ for qobj, which gives the same quadratic form. Both apply at every time point in a dynamic mode, like an equation or objective | `tests/python/test_axb_qobj.py` (confirmed by SciPy SLSQP) |
| A-42 | EV_WGT_SLOPE and CV_WGT_SLOPE: for an N-point horizon the step index of grid point k is `min(k, N − 2)` (the last point weighs like the one before it), and the interior collocation nodes of step k take `k − 1`. EV_WGT_SLOPE `s` multiplies WMEAS and WMODEL at that point by `1 + s·index` (IMODE 5; IMODE 2 data rows are unweighted); CV_WGT_SLOPE `s` adds `s·index` to WSP, WSPHI and WSPLO (IMODE 6). Neither is clipped at zero | `tests/python/test_option_coverage.py::test_ev_weight_slope`, `test_cv_weight_slope`, `test_cv_weight_slope_at_collocation_nodes` |
| A-43 | An MV in IMODE 1 and 3 behaves as an FV: STATUS=1 makes it a decision in IMODE 3 (IMODE 1 keeps it fixed), DMAX limits the move from its value, LOWER/UPPER bound it, DCOST and COST have no effect. The same DMAX move limit applies to an IMODE 3 FV | `tests/python/test_option_coverage.py::test_mv_in_steady_state` |
| A-44 | SENSITIVITY=1 in IMODE 1/3: the adapter writes `sensitivity.txt`, `sens_fv.txt`, `sens_mv.txt` and `sens_obj.txt` to `m.path` (formats and numbering in `python/gekko_rust/sensitivity.py`): `dx/dp = −J_x⁻¹ J_p` over the equality rows with every FV and MV held at its solved value, and the total derivative of the minimized objective. Other modes are rejected before solving | `tests/python/test_option_coverage.py::test_sensitivity_files_match_derivatives`, `test_sensitivity_holds_a_decision_fv_fixed`, `test_sensitivity_without_inputs_writes_nothing`, `tests/python/test_dynamic.py::test_sensitivity_rejected_in_dynamic_modes` |
| A-45 | CVs in steady state and default set points. IMODE 1: a CV is a plain variable. IMODE 3: a CV with STATUS = 1 adds `WSP·(y − SP)²` (CV_TYPE = 2) or `WSPHI·max(0, y − SPHI) + WSPLO·max(0, SPLO − y)` (CV_TYPE = 1, ℓ₁ slacks) and `COST·y` at its one point. In IMODE 3 and 6 the defaults of SP, SPHI and SPLO are the CV's declared scalar VALUE (or 1 for an array); the adapter freezes this default on the model's first successful solve. With CV_TYPE = 1 the band is [SPLO, SPHI] only when both are set; with one unset the first solve collapses it to the default and later solves use the set side with the default on the other | `tests/python/test_option_coverage.py::test_cv_in_steady_state`, `test_cv_drives_an_mv_in_imode_3`, `test_cv_default_set_points_in_imode_6`, `test_cv_default_set_point_on_repeated_solves` |
| A-46 | Pins under shooting (shooting-pins.md, owner's decisions 2026-12-12). IMODE 7–9 transcribe with NODES = 2, so every GEKKO position is a grid point; a pin at an interior collocation node (NODES > 2, `node` before the last) raises `shooting.interior_pin` before solving. IMODE 8/9: a value fixed at a grid point is a fixed column or, for an eliminated state, an equality row without slack; ties, `Connection` between two variables or points and `periodic` are equality rows of the shooting NLP; a tie of a copy to itself (an FV to itself, `fix` at the same point twice) is dropped with a note in `m._rust_result.notes`. IMODE 7: freed values (`free_initial`, a freed point) must equal values fixed after t_0 plus ties, else `shooting.pins_dof` names both counts; the square system is solved by damped Newton on the shooting unknowns and a singular Jacobian (condition estimate > 1e12) fails the solve. A freed parameter in IMODE 7 is not supported. Multipliers follow ∇f + Jᵀλ − z_L + z_U = 0 for the IMODE 5/6 problem; a fixed variable reports ζ = ∂L/∂x = ∂J*/∂v as z_L = max(ζ, 0), z_U = max(−ζ, 0) in every path. Pins and ties apply strictly to the GEKKO position named (A-20) | `tests/python/test_sequential.py` pin tests (`test_imode9_pins_lobatto_equal_imode6`, `test_imode9_terminal_pin_radau_closed_form`, `test_single_equals_multiple_with_pins`, `test_imode9_multipliers_equal_imode6`, `test_imode7_boundary_value_problem`, rejections); `shooting_ocp.rs`, `shooting.rs`, `transcribe.rs` and `lower.rs` unit tests |
| A-47 | Free variables under shooting (shooting.md §8). A variable that no equality determines (a Param freed with `m.free(p)`, which lowering makes a variable (A-20); a `Var` that only bounds or inequalities limit) is found by a maximum matching of equalities to derivatives and algebraic variables (derivatives first, then algebraic variables in declaration order; unmatched equalities or derivatives reject the model as structurally singular). In IMODE 8/9 each free variable is a decision at every grid point, with its bounds, held over the interval it ends (`v_k` on `(t_{k−1}, t_k]`, as an MV, A-36), which is the meaning of its copies in the NODES = 2 transcription; the chosen names are reported in `m._rust_result.notes`. `integrator lobatto` gives the IMODE 5/6 answer. IMODE 7 rejects them before solving (`shooting.free_variable`) | `dae.rs` matching tests; `shooting_ocp.rs` `free_variables_are_held_decisions` (lobatto = simultaneous incl. multipliers, Radau = exact ZOH trajectory); `tests/python/test_sequential.py` free-variable tests (lobatto = IMODE 5/6; same answer as the equivalent MV; freed rate recovered from exact data; IMODE 7 rejection) |
| A-48 | Time derivatives in steady-state modes. In IMODE 1, 2 and 3 every `$x` (`x.dt()`) is the constant 0, so a differential equation is its steady-state balance (IMODE 2: in every data row); `x.dt() == 1` alone is `0 = 1` and fails | `tests/python/test_option_coverage.py::test_steady_state_derivative_is_zero`, `::test_steady_state_derivative_alone_is_infeasible`, `::test_steady_state_then_dynamic`; `lower::tests::steady_state_derivative_is_zero` |
| A-49 | MV_TYPE = 1. Inside a step the MV is interpolated at the Gauss–Lobatto points rounded to three decimals (0.5; 0.276, 0.724; 0.173, 0.5, 0.827; …), while the collocation matrix uses the exact points. It applies to every MV, including one with STATUS = 0 and in IMODE 4 and 7, and not to a Param, FV or SV | `tests/python/test_dynamic.py::test_mv_type_1_interpolates_at_rounded_lobatto_points`, `::test_mv_type_1_fixed_mv_moves_linearly_in_simulation`, `::test_imode6_mv_type_1_nodes_4`; `transcribe::tests::mv_type_points_are_rounded_lobatto_points` |
| A-50 | Branch and bound solves the root relaxation from `minlp_root_starts` points (Rust-only option, default 4; docs/numerical/minlp.md): the user's start, the middle of the variable bounds and fixed-seed points in them; the search runs from the user's start as before and then from each other converged root with a different objective (by more than the gap), sharing the incumbent. Once two roots differ or a node relaxation falls below its parent's (proof of nonconvexity), later node and integer-fixed solves also start from the node box's middle (`minlp_node_starts`, default 2) | `crates/gekko-rs-solvers/tests/minlp.rs::root_starts_escape_a_local_root_relaxation`, `::root_starts_keep_the_convex_answer`; `tests/python/test_integer.py::test_node_starts_reach_the_enumerated_optimum`; `lower::tests::minlp_options_set_their_fields` |
| A-51 | Opt-in multi-start of models without integer variables (`nlp_starts N` in `m.solver_options`, Rust only, default 1; docs/numerical/multistart.md). N > 1 solves IMODE 1–6 models from the user's start, the middle of each variable's sampling interval (its bounds; a free side x0 ∓ 10·max(1, \|x0\|)) and fixed-seed points in it, and keeps the user's answer unless another start converges lower by more than 1e-6·max(1, \|f\|); ITERATIONS is the total, `m._rust_result.multistart` lists the starts; integer models refuse N > 1 (use A-50's options) | `crates/gekko-rs-solvers/tests/multistart.rs`; `tests/python/test_multistart.py`; `lower::tests::nlp_starts_is_read_and_refused_on_integer_models` |
| OQ-1 | How to obtain object data (`pwl`, `cspline`, …) without reading `_path` files | ADR-0009 |
| OQ-2 | Whether to accept `remote=True` models | Resolved (Phase 3): rejected before solving with `model.remote_true` and the hint `GEKKO(remote=False)`; `test_unsupported_features_raise_before_solving` |
| OQ-3 | How `MEAS` / `FSTATUS` / `TIME_SHIFT` interact on cycling for MHE | **Resolved (Phase 7)** by A-26 and A-27; MEAS in steady state, on SV, on FV decisions, and on IMODE 5 MV decisions stays rejected |
| OQ-4 | Data-file formats for `axb`, `qobj`, `state_space`, `arx`, `bspline` | Resolved in `docs/numerical/object-data.md` and A-30, A-38, A-40, A-41 |
