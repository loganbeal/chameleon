# Closed-loop MPC/MHE, State Persistence, and Diagnostics

GEKKO-RS keeps closed-loop Model Predictive Control (IMODE 6/9) and Moving Horizon Estimation
(IMODE 5/8) completely in-memory with zero `.t0` or temporary solver files during normal runs,
while offering:

1. **Fractional `FSTATUS` measurement/model blending** (`0 <= FSTATUS <= 1`) on `CV`, `MV`, and `FV`.
2. **Collocation-node and primal-dual warm-starting** across receding-horizon cycles.
3. **Optional cross-process state persistence** in both a fast binary format (`.gkstate`, default)
   and a human-readable JSON format (`.json`) for slow loops where Python exits between cycles.
4. **Full GEKKO entity outputs and rich plotting diagnostics** on `m._rust_result` — exposing
   trajectories, setpoints, biases, errors, derivatives, collocation nodes, duals, and objective
   breakdowns that previously required parsing APMonitor text files.
5. **Zero-boxing Rust↔Python FFI** via `NativeSolveResult`, `NativeWarmStart`, raw `<f8` buffers,
   and `res.as_numpy(...)`.

---

## 1. Fractional `FSTATUS` blending

When a measurement arrives on cycle `CYCLECOUNT >= 1`, `FSTATUS` in `[0, 1]` blends the new
measurement with the model prediction (or previous value):

| Entity / Mode | `FSTATUS = 0` | `0 < FSTATUS < 1` | `FSTATUS = 1` |
|---|---|---|---|
| Controlled `CV` (IMODE 6, `STATUS=1`) | Keeps previous `BIAS` | `BIAS = FSTATUS * (MEAS - y(t_0)) + (1 - FSTATUS) * prev_BIAS` | `BIAS = MEAS - y(t_0)` |
| Uncontrolled `CV` (IMODE 6, `STATUS=0`) | Keeps shifted model `y(t_0)` | `y(t_0) = FSTATUS * MEAS + (1 - FSTATUS) * y_model(t_0)` | `y(t_0) = MEAS` |
| `MV` / `FV` with `MEAS` | Keeps shifted / prior value | `FSTATUS * MEAS + (1 - FSTATUS) * prior` | Uses `MEAS` |
| `CV` in MHE / MPU (IMODE 2, 5) | No measurement term | Scales `WMEAS` by `FSTATUS` (with `WMODEL` active) | Full `WMEAS` |

Values outside `[0, 1]` or non-finite values are rejected before solving with `ModelError`.

---

## 2. Collocation-node and primal-dual warm-starting

When `NODES >= 3` and `CYCLECOUNT >= 1` (`COLDSTART == 0`), GEKKO-RS carries forward and
horizon-shifts (by `TIME_SHIFT` intervals):

- Interior collocation node states (`name[k.j]`) and time derivatives (`d_name[k.j]`, `d_name[k]`),
  held from the final interval at the horizon end.
- Primal solution `x`, equality/inequality multipliers `lambda`, bound multipliers
  (`z_lower`, `z_upper`), and barrier parameter `mu`, stored inside Rust as a
  [`NativeWarmStart`](python-api.md#rustsolveresult) (zero Python float boxing).

Inside the interior-point solver (`gekko_rs_solvers::WarmStart`), an adaptive feasibility gate
checks the initial primal infeasibility `init_pr` before committing to warm duals:

- When `init_pr <= 1e-2` (nominal closed-loop tracking), warm duals and a tighter bound push
  (`1e-3`) and barrier `mu_0` are used.
- When `init_pr > 1e-2` (e.g., a large step disturbance or setpoint change), the solver keeps the
  warm primal guess `x_0` but initializes duals cold so stale active bounds never stall convergence.
- If a warm-started solve fails to converge for any reason, the solver automatically retries cold
  from the same primal starting point.

---

## 3. Cross-process state persistence (`.gkstate` and `.json`)

When MPC/MHE runs are spaced minutes apart and the Python process exits between cycles, persist
the cycle state across process restarts using either `m.solve(state_file=...)` or the explicit
helper methods.

### One-line automatic persistence in `solve()`

```python
from gekko import GEKKO
import numpy as np

m = GEKKO(remote=False)
m.time = np.linspace(0, 10, 21)
# ... define MVs, CVs, equations, IMODE=6, NODES=3 ...

# Set fresh plant measurements and setpoints BEFORE solve():
y.MEAS = read_plant_sensor()
y.SP = target_sp

# Default: writes/loads ./<model_name>.gkstate in the current working directory (binary format).
# On a fresh process (CYCLECOUNT == 0, COLDSTART == 0), if the file exists it is loaded
# automatically while preserving freshly set MEAS, SP, SPHI, SPLO, LOWER, UPPER, and STATUS.
m.solve(disp=False, state_file=True)
```

Options for `state_file` and `state_format`:

- `state_file=True`: uses `./<model_name>.gkstate` in the current working directory (or
  `./<model_name>.json` when `state_format="json"`).
- `state_file="path/to/controller.gkstate"`: explicit binary file path.
- `state_file="path/to/controller.json"`: `.json` extension automatically selects human-readable
  JSON (pretty-printed, `NaN`-preserving as `null`).
- `state_file="/var/lib/mpc/"`: directory path; writes `<dir>/<model_name>.gkstate` (or `.json`).
- `state_format="binary"` (default) or `"json"`. On load, the format is auto-detected from the
  `GKST` magic header regardless of file extension.

### Explicit save/load and in-memory bytes API

```python
import gekko_rust

# Explicit file persistence (also available as methods on m after install_extension() or GEKKO patch):
path = m.save_state()                           # ./<model_name>.gkstate (binary, default)
path = m.save_state("mpc_state.json")           # human-readable JSON
loaded = m.load_state("mpc_state.gkstate")      # returns True if loaded, False if missing_ok=True

# In-memory bytes (for Redis, SQLite, message queues, S3, etc.):
blob = m.export_state(fmt="binary")             # or fmt="json"
m.import_state(blob)                            # format auto-detected
```

### What is persisted?

Every `CycleState` file stores:

- Metadata: `schema_version`, `model_name`, `imode`, `nodes`, `cyclecount`, `time`,
  `collocation_time`.
- Per-entity grid trajectories (`VALUE`), `BIAS`, `TR_INIT=1` reference starts, and frozen default
  CV setpoints.
- Full IMODE 5 MHE estimation windows (`measurements`, `prior`, `solution` at every collocation
  node, with `NaN` preserved bit-for-bit).
- Full collocation-node states, derivatives, and primal-dual warm-start (`x`, `lambda`, `z_lower`,
  `z_upper`, `mu`).

Writes are **atomic** (write to temporary sibling file, `fsync`, atomic rename) and binary files
are verified with a **64-bit FNV-1a checksum** and `GKST` magic header.

---

## 4. Entity outputs, reference trajectories, and plotting diagnostics

After every successful solve, standard GEKKO entity outputs and active CV reference trajectories
are populated directly on the entity objects:

| Entity | Populated attributes |
|---|---|
| `FV` | `NEWVAL`, `LSTVAL` |
| `MV` | `NEWVAL`, `NXTVAL`, `LSTVAL`, `PRED`, `DPRED`, `AWS` |
| `SV` | `MODEL`, `PRED` |
| `CV` | `MODEL`, `PRED` (`y + BIAS` in control modes), `LSTVAL`, `BIAS`, plus active reference trajectories: `TR_SP` (`CV_TYPE=2`) or `TR_HI`, `TR_LO` (`CV_TYPE=1`) |

### 1-norm (`CV_TYPE=1`) vs. 2-norm (`CV_TYPE=2`) CV objectives & reference trajectories

GEKKO defaults to `m.options.CV_TYPE = 1` (1-norm dead-band), **not** `CV_TYPE = 2` (2-norm
squared error). The two modes use completely separate setpoint and weight options:

| Feature | `m.options.CV_TYPE = 1` (1-norm dead-band, **default**) | `m.options.CV_TYPE = 2` (2-norm squared error) |
|---|---|---|
| Objective term | `WSPHI * max(0, y_pred - r_hi) + WSPLO * max(0, r_lo - y_pred)` | `WSP * (y_pred - r_sp)^2` |
| Active target options | `SPHI` and `SPLO` (**both** must be set on cycle 0; use `±1e20` for one-sided control) | `SP` |
| Active weight options | `WSPHI`, `WSPLO` | `WSP` |
| Reference trajectory options | `TR_INIT`, `TAU`, `TR_OPEN` | `TR_INIT`, `TAU` (`TR_OPEN` ignored) |
| Ignored options (emit `UserWarning`) | `SP`, `WSP` (and setting only one of `SPHI`/`SPLO` on cycle 0) | `SPHI`, `SPLO`, `WSPHI`, `WSPLO`, `TR_OPEN` |
| Populated CV attributes | `y.TR_HI`, `y.TR_LO` (`y.TR_SP` is `None`) | `y.TR_SP` (`y.TR_HI` and `y.TR_LO` are `None`) |
| `res.reference_trajectories[name]["active"]` | `("sphi", "splo")` | `("sp",)` |

GEKKO-RS keeps strict GEKKO 1.3.3 compatibility and emits a `UserWarning` whenever an inactive
option for the chosen `CV_TYPE` is set, and prints the active `CV_TYPE` in `disp=True` output.

### Why `y.value` differs from `SP` when `MEAS` is fed (unbiased `y.value` vs. biased `y.PRED`)

When you feed a plant measurement `y.MEAS` on cycle `CYCLECOUNT >= 1` in control mode (IMODE 6/9),
GEKKO updates `y.BIAS = FSTATUS * (MEAS - y(t_0)) + (1 - FSTATUS) * prev_BIAS`:

- **`y.value`** holds the **unbiased model trajectory** so that your model equations
  (`m.Equation(...)`) remain satisfied at every point on `m.time`.
- **`y.PRED`** holds the **biased plant prediction** (`y.value + y.BIAS`) that the MPC objective
  actually drives toward `SP` / `[SPLO, SPHI]`.
- **`y.TR_SP`** (or **`y.TR_HI` / `y.TR_LO`**) are returned in **biased units** so they plot
  directly on top of `y.PRED` and `y.SP` / `y.SPHI` / `y.SPLO`.

Whenever a controlled CV first acquires a nonzero `BIAS`, GEKKO-RS emits a one-time `UserWarning`
and prints a `CV bias:` note in `disp=True` output pointing you to `y.PRED`.

### Plotting recipes

```python
import matplotlib.pyplot as plt

# 2-norm (m.options.CV_TYPE = 2): plot biased prediction against SP reference trajectory
plt.plot(m.time, y.PRED, label="CV prediction (value + BIAS)")
plt.plot(m.time, y.TR_SP, "--", label="Reference trajectory (TR_SP)")
plt.plot(m.time, y.value, ":", label="Unbiased model (value)")

# 1-norm (m.options.CV_TYPE = 1): plot biased prediction against HI/LO dead-band funnel
plt.plot(m.time, y.PRED, label="CV prediction (value + BIAS)")
plt.plot(m.time, y.TR_HI, "--", label="Upper trajectory (TR_HI)")
plt.plot(m.time, y.TR_LO, "--", label="Lower trajectory (TR_LO)")
```

### Rich diagnostics on `m._rust_result`

`m._rust_result` (`RustSolveResult`) exposes lazy, cached diagnostic properties that replace
APMonitor's text files:

| Property / Method | Replaces | Contents |
|---|---|---|
| `res.reference_trajectories` | SP/SPHI/SPLO files | `{cv: {"cv_type", "active", "sp", "sphi", "splo"}}` on `res.time` (biased units) |
| `res.biased_trajectories` | `CV.PRED` | `{cv: [y_k + BIAS, ...]}` on `res.time` |
| `res.tracking_errors` | manual post-processing | `{cv: {"cv_type", "active", "bias", "sp_error", "upper_violation", "lower_violation"}}` |
| `res.mhe_windows` | MHE window dump | `{cv: {"collocation_time", "measurements", "prior", "solution", "measurement_error", "model_error", "grid_*"}}` |
| `res.derivatives` / `res.collocation_derivatives` | `.dxdt` | `dx/dt` on `res.time` and at every collocation node |
| `res.collocation_time` / `res.collocation_trajectories` | internal collocation dump | All variable values on the full Gauss–Lobatto grid |
| `res.entity_duals` | shadow prices | `{entity: {"z_lower", "z_upper"}}` shaped like `VALUE` |
| `res.equation_multipliers` / `res.equation_residuals` | `lam.txt` | `{constraint_label: value}` |
| `res.infeasibilities(top=20, tol=1e-6)` | `infeasibilities.txt` | Worst violated constraints and bounds sorted descending |
| `res.objective_breakdown` | objective term breakdown | `{"total", "by_category", "terms"}` (`cv_setpoint`, `cv_estimation`, `mv_dcost`, `mv_irv`, `entity_cost`, `user_objective`) |

---

## 5. High-efficiency Rust↔Python FFI (`as_numpy`)

During a normal `solve()`, solver vectors (`x`, `lambda`, `z_lower`, `z_upper`, `constraints`,
`intermediates`, `parameters`, and name tables) stay inside Rust in a `NativeSolveResult` object
and are **not** converted to Python lists unless accessed. Grid-point trajectories and warm-start
state are extracted directly in Rust.

For bulk numerical analysis or plotting, call `res.as_numpy(field)` to read directly from Rust's
contiguous IEEE-754 `<f8` byte buffer without per-float Python boxing:

```python
x_vec = res.as_numpy("x")              # full transcribed primal vector (float64 ndarray)
lam = res.as_numpy("lambda")           # constraint multipliers
zl = res.as_numpy("z_lower")           # lower-bound multipliers
zu = res.as_numpy("z_upper")           # upper-bound multipliers
y_grid = res.as_numpy("y")             # entity trajectory on res.time
```

Large NumPy input arrays (`len >= 32`) on `m.time` and entity `VALUE` are likewise transferred to
Rust as raw `<f8` byte buffers rather than Python float lists.

---

## 6. Measured benchmarks (release build)

Measured on Linux x86\_64 with `maturin develop --release`:

| Benchmark | Baseline | New path | Speedup / Reduction |
|---|---|---|---|
| Closed-loop nonlinear CSTR MPC (`NODES=3`, 31 pts, 8 cycles, `u.FSTATUS=0`, `DMAX=0.4`) vs. fresh cold-start | 72 iters, 8.81 ms/cycle | **44 iters, 6.70 ms/cycle** | **38.9% fewer iters, 1.31x faster** |
| Same CSTR MPC vs. grid-only shift (no collocation/dual warm-start) | 53 iters, 7.60 ms/cycle (`inf_pr₀ = 0.338`) | **44 iters, 6.70 ms/cycle (`inf_pr₀ = 0.0015`)** | **17.0% fewer iters, 1.13x faster, 225x lower initial `inf_pr`** |
| State persistence codec (251-pt `NODES=3` CSTR, 3,753 vars / 3,750 cons): JSON vs. Binary | 442.4 KB, 0.610 ms encode, 0.647 ms decode | **145.0 KB, 0.269 ms encode, 0.244 ms decode** | **3.05x smaller, 2.3x faster encode, 2.7x faster decode** |
| Result write-back + warm-start FFI (251-pt `NODES=3`, 2,253 vars / 2,000 cons): dict boxing vs. lazy native | 0.221 ms | **0.024 ms** | **9.1x faster** |
| Bulk solver vectors (`x`, `c`, `lambda`, `z_l`, `z_u`) to NumPy: list boxing vs. `<f8` buffer (`as_numpy`) | 0.446 ms | **0.014 ms** | **31.9x faster** |
| Input extraction (2,001-pt `m.time` + `Param.VALUE`): Python lists vs. `<f8` `bytes` | 1.870 ms | **0.090 ms** | **20.7x faster** |
