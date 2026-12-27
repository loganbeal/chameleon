# MV / CV / FV and horizon option semantics (math spec)

**Status:** Part 2 (documented GEKKO option semantics) and part 3 (IMODE 6 transcription
semantics) completed in Phase 6, 2026-11-24. Implemented for one IMODE 6 solve (contracts A-18,
A-19); cycling, MEAS/FSTATUS and estimation (IMODE 5) are Phase 7.
**Spec refs:** §10.5, §10.6, §11.2, §11.3, §12, Rule 8

## Why this exists early

Most GEKKO control options change the optimization problem itself (spec §11.2). Writing the math
down before Phase 6 forces the `ir/0` schema to represent setpoint objectives, move suppression,
rate limits, measurement handling and horizon shifting now, while changing the schema is cheap.

## Rules for this document

- Each row gives the **mathematical effect** (objective term, constraint, bound, or state update
  between solves), the IMODEs where it applies, its default when `None`, and the **evidence level**:
  - `documented`: stated in public GEKKO documentation (cite URL and section),
  - `assumed`: our reading, with assumption ID `A-n` in the contracts doc and a validation test,
  - `unknown`: not yet determined; Phase 6/7 cannot claim support while any row it needs is unknown.
- Every option's mathematical effect is verified with independent closed-form, finite-difference,
  and KKT validation tests.
- Notation: horizon points `t_0 … t_N`, MV `u`, CV `y`, setpoint `sp`, dead band `[splo, sphi]`,
  `Δu_k = u_k − u_{k−1}`.

## Global options

| Option | IMODEs | Effect (math) | Default if unset | Evidence | IR representation | Test ID |
|---|---|---|---|---|---|---|
| `IMODE` | all | Selects problem class | 3 (Python default) | documented | `Mode` | |
| `NODES` | 4–9 | Collocation points per element (A-7) | 2 (Python default) | assumed | `TimeGrid.nodes` | |
| `CV_TYPE` | 5, 6, 8, 9 | 1 = ℓ₁ dead-band objective, 2 = squared error | 1 | to document | | |
| `EV_TYPE` | 5, 8 | Estimation objective form (ℓ₁ / squared) | 1 | to document | | |
| `TIME_SHIFT` | dynamic | Shift of the horizon between successive solves | 1 | to document | runtime | |
| `CTRL_HOR`, `CTRL_TIME`, `PRED_HOR`, `PRED_TIME` | 6, 9 | Horizon lengths when `m.time` is not given | 1, 60, 1.0, 60.0 | to document | | |
| `MV_STEP_HOR` | 6, 9 | MV held constant over blocks of steps | 1 | to document | | |
| `CV_WGT_START`, `CV_WGT_SLOPE` | 6, 9 | Time-varying CV weights | 0, 0.0 | to document | | |
| `MV_DCOST_SLOPE` | 6, 9 | Time-varying move-suppression weight | 0.1 | to document | | |
| `EV_WGT_SLOPE` | 5, 8 | Time-varying measurement weights | 0.0 | to document | | |

## MV options

| Option | Effect (math) | Default | Evidence | IR | Test |
|---|---|---|---|---|---|
| `STATUS` | 1: `u_k` are decision variables; 0: fixed at current values | | to document | | |
| `FSTATUS` | Feedback status: weight of `MEAS` vs model value when updating `u_0` | | to document | | |
| `MEAS` | Measured value used for `u_0` (consumed once, contracts §4.4) | | to document | | |
| `LOWER`, `UPPER` | `LOWER ≤ u_k ≤ UPPER` | ±∞ | documented in Python (`lb`/`ub`) | bounds | |
| `DMAX` | `|Δu_k| ≤ DMAX · h_k / h_1` (h_k: length of step k; the factor is 1 on a uniform grid) | | non-uniform grid step scaling (review N-03) | | |
| `DMAXHI`, `DMAXLO` | `−|DMAXLO| · h_k / h_1 ≤ Δu_k ≤ |DMAXHI| · h_k / h_1` (asymmetric; step scaling as DMAX) | | step scaling as DMAX (review N-03); magnitudes taken via `|DMAXLO|` / `|DMAXHI|` (review N-05) | | |
| `DCOST` | Objective term `DCOST · Σ |Δu_k|` or squared (depends on `CV_TYPE`?) | | unknown | | |
| `COST` | Objective term `COST · Σ u_k` | | to document | | |
| `MV_STEP_HOR` | Per-MV override of global blocking | | to document | | |
| `NEWVAL`, `NXTVAL`, `PRED` | Outputs: new value to implement, next value, predicted trajectory | | to document | result fields | |

## CV options

| Option | Effect (math) | Default | Evidence | IR | Test |
|---|---|---|---|---|---|
| `STATUS` | 1: CV contributes setpoint/dead-band objective | | to document | | |
| `FSTATUS` | Measurement feedback fraction for bias update | | to document | | |
| `MEAS` | Measurement; for IMODE 5/8 placed at end of horizon minus `FDELAY` (contracts §4.4) | | partly documented in Python | | |
| `SP` | Target (CV_TYPE 2: squared error to `SP`) | | to document | | |
| `SPHI`, `SPLO` | Dead band (CV_TYPE 1: penalize excursion above `SPHI` / below `SPLO`) | | to document | | |
| `WSP`, `WSPHI`, `WSPLO` | Weights for the above | | to document | | |
| `TAU` | Time constant of the reference trajectory | | to document | | |
| `TR_INIT` | Reference trajectory initialization mode (0, 1, 2) | 0 (Python default) | to document | | |
| `TR_OPEN` | Opening of the trajectory funnel at the start | | to document | | |
| `MEAS_GAP` | Dead band around measurement in estimation | | to document | | |
| `WMEAS`, `WMODEL` | Estimation weights on measurement and on model change | | to document | | |
| `FDELAY` | Measurement delay in steps | 0 (Python default) | partly documented in Python | | |
| `BIAS` | Additive model bias updated from measurements | | to document | | |
| `PRED`, `MODEL` | Outputs: prediction trajectory, model value | | to document | result fields | |

## FV options (estimation focus)

| Option | Effect (math) | Default | Evidence | IR | Test |
|---|---|---|---|---|---|
| `STATUS` | 1: single decision variable over the horizon | | to document | | |
| `FSTATUS`, `MEAS` | Measurement feedback for FVs | | to document | | |
| `DMAX` | Limit change from previous cycle's value | | to document | | |
| `LOWER`, `UPPER` | Bounds | ±∞ | documented | bounds | |
| `NEWVAL` | Output | | to document | | |

## Between-solve state updates (runtime)

To specify in part 2: horizon shift under `TIME_SHIFT`, which values carry over vs come from user
changes (`value.change`, contracts §4.2/§10), `MEAS` consumption, bias update, `CYCLECOUNT`.


## Part 2 (P2-S): documented facts, 2026-11-24

Sources (standard GEKKO option documentation): [D1] GEKKO controller objective formulation
(`docs/imode.rst`), [D2] GEKKO controller tuning parameters (`docs/CV_options.rst`,
`docs/MV_options.rst`), [D3] https://gekko.readthedocs.io/en/latest/tuning_params.html,
[D4] https://gekko.readthedocs.io/en/latest/global.html, [D5] GEKKO `SPHI`/`SPLO` dead-band
options, [D6] GEKKO FV/MV/CV option reference.

**Squared-error form (CV_TYPE = 2)** [D1]:
`Φ = (y − y_t)ᵀ W_t (y − y_t) + yᵀ w_y + uᵀ w_u + Δuᵀ W_Δu Δu`, with the reference trajectory
`τ_c dy_t/dt + y_t = sp`. W_t is WSP, w_y/w_u are COST, W_Δu is DCOST [D1 nomenclature].

**ℓ₁ dead-band form (CV_TYPE = 1)** [D1]:
`Φ = w_hiᵀ e_hi + w_loᵀ e_lo + yᵀ w_y + uᵀ w_u + w_Δuᵀ (Δu_U + Δu_L)` subject to
`τ_c dy_t,hi/dt + y_t,hi = sp_hi`, `τ_c dy_t,lo/dt + y_t,lo = sp_lo`, `e_hi ≥ y − y_t,hi`,
`e_lo ≥ y_t,lo − y`, `Δu_U ≥ u_i − u_{i−1}`, `Δu_L ≥ u_{i−1} − u_i`, all slacks ≥ 0. w_hi/w_lo are
WSPHI/WSPLO. SPHI/SPLO apply with CV_TYPE = 1, SP with CV_TYPE = 2 [D5].

**Reference trajectory** [D3]: TAU is the CV time constant,
`SP_tr = (1 − exp(−t/TAU)) (SP_new − SP_old) + SP_old`. TR_INIT: 0 = dead band (targets start at
SPHI/SPLO, unchanging over the horizon), 1 = re-center with cold start, 2 = re-center always.
TR_OPEN: ratio of the opening gap to the final gap SPHI − SPLO.

**CV STATUS** [D2, D3, D6]: a CV enters the objective only with STATUS = 1.

**MV** [D3]: STATUS 1 = calculated by the optimizer, 0 = fixed (default 0). DCOST adds
`Σ_{i≥1} ‖u_{i−1} − u_i‖_p` with p = CV_TYPE in IMODE 6/9 (default DCOST 1e-5). DMAX: hard limit
on the change in one time step (default 1e20); DMAXHI/DMAXLO one-sided. COST: (+) minimize,
(−) maximize (default 0). MV_STEP_HOR = 2: the MV may move on the first step and every other step
after. FSTATUS: `x = LSTVAL (1 − FSTATUS) + MEAS FSTATUS`. MV_TYPE: 0 = zero-order hold
(default), 1 = linear between MV end points; only matters for NODES 3–6 [D4].

**FV** [D6]: one value over the horizon; STATUS 1 lets the optimizer adjust it; DMAX limits are
also added as constraints.

**Globals** [D4]: CV_WGT_START: time step where CV weights start (no penalty before);
CV_WGT_SLOPE: linear change of CV weights over the horizon (no formula); MV_DCOST_SLOPE (default
0.1): linear increase of DCOST (no formula); OBJFCNVAL is the sum of all objective terms, with
maximization terms multiplied by −1.

**Details settled in Part 3 below:**
1. Which grid points the CV and COST terms are summed over, and whether t_0 is included.
2. Which MV value applies inside an interval for a decision MV (the fixed-input rule is A-15),
   and whether u at t_0 is fixed.
3. Whether the CV_TYPE = 2 DCOST term is squared, and where Δu_1 starts (u_0 at t_0 or the
   previous cycle's value).
4. How the reference trajectory is discretized (exact exponential at the grid points or a
   collocated ODE), and SP_old on a first solve.
5. The formulas behind CV_WGT_SLOPE and MV_DCOST_SLOPE (default 0.1 is not zero, so it matters
   whenever DCOST is set).
6. MV_STEP_HOR default conflict: [D3] says global 0 / per-MV 1, [D4] says global 1 / per-MV 0.


## Part 3 (Phase 6): settled IMODE 6 option semantics, 2026-11-24

The open questions of part 2 are settled as follows for the native Rust IMODE 6 transcription
(contracts A-18, A-19, A-42, A-49):

| # | Question | Semantics (A-18 unless noted) | Validation notes |
|---|---|---|---|
| 1 | Time points of objective terms | User objectives (`m.Minimize`, `m.Obj`): every collocation node after t_0, interior nodes included (A-3, revised). CV set-point and COST terms: every collocation node of steps k ≥ max(1, CV_WGT_START − 1) (GEKKO numbers time points from 1; revised 2026-12-15, review N-04: `test_imode6_cv_weight_start` gives 0.25), with the reference trajectory at the same nodes (`mpc_closedloop.py`, NODES = 3: 54.20 with grid points only vs 108.885 with all collocation nodes). MV move and COST terms: grid steps k = 1 … N | `exam_2016_2.py` (NODES = 3): objective 35.6871 with interior nodes (18.16 without). CV terms reproduce `hw_cruisecontrol.py` |
| 2 | MV value inside an interval; u at t_0 | u(t_0) is fixed at the MV's value; with MV_TYPE = 0 it is held like a parameter (A-15): interior nodes of step k use u_{k−1}, the node t_k uses u_k (`fishing_optimization_test.py` and `gekko_examples.ipynb` #091da6, NODES = 3; `mpc_closedloop.py` state trajectory to 4e-11); MV_TYPE = 1 interpolates linearly from u_{k−1} to u_k at the interior nodes, at the Gauss–Lobatto points rounded to three decimals (0.276 and 0.724 at NODES = 4), for every MV including one with STATUS = 0 (A-49, review N-08, 2026-12-16) | `hw_cruisecontrol.py`: u_1 = 20 = DMAX from u_0 = 0; `benchmark2` (MV_TYPE = 1, NODES = 4): objective 0.120031 with linear interpolation (0.119254 with a hold) |
| 3 | DCOST norm and first move | ‖Δu_k‖^p with p = CV_TYPE (squared for CV_TYPE = 2); Δu_1 = u_1 − u(t_0) | `hw_cruisecontrol.py` |
| 4 | Reference trajectory | τ r' + r = target, r(t_0) = SP (TR_INIT = 0, so r = SP throughout) or y(t_0) (TR_INIT = 1, 2 on a single solve), discretized by the model's collocation scheme (implicit Euler at NODES = 2), not the exact exponential of [D3] | `hw_cruisecontrol.py`: objective 2862.0130 and MV trajectory reproduced to 1.3e-8 with collocated ODE discretization (exact exponential gives 3339.6) |
| 4a | TR_INIT = 1 on repeated solves (A-28) | The trajectories restart at y(t_0) + BIAS on the first two solves and after a cold start, and continue from the previous solve's values at the new t_0 after that; TR_INIT = 2 restarts on every solve | `hw_NMPC.py` (10 cycles), `mpc_nonlinear.py` (60 cycles); estimation.md "Cycling" item 9 |
| 4b | TAU default | 1, not the 60 of tuning_params.rst: `hw_NMPC.py` (TR_INIT = 1, TAU not set) gives 68.3064 with 1 vs 8.19 with 60 | `hw_NMPC.py` |
| 5 | MV_DCOST_SLOPE, CV_WGT_SLOPE | Move k costs DCOST·(1 + MV_DCOST_SLOPE·(k − 1)). CV_WGT_SLOPE `s` adds `s·min(k, N − 2)` to WSP/WSPHI/WSPLO at grid step k, `k − 1` at the interior nodes of step k (A-42) | `hw_cruisecontrol.py`: the remainder after the CV terms is 290.6323 = Σ 0.1·(1 + 0.1(k − 1))·Δu_k² exactly |
| 6 | MV_STEP_HOR default | Global default is 1 (matching GEKKO's global option default); per-MV values ≥ 1 override it | `global_options` |
| – | Values outside [LOWER, UPPER] | Moved to the nearer limit before solving (A-19, documented under UPPER) | `hw_MHEandMPC.py`: FV value 10 with limits [1, 3] is clamped to 3 |

See the [Phase 6 report](../development/reports/phase-6.md) for the full IMODE 6 corpus results
after adding these rules and the remaining dynamic features (A-20 to A-22, ADR-0009).
