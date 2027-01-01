"""Closed-loop nonlinear Model Predictive Control (MPC) of an exothermic CSTR.

Demonstrates Chameleon as a one-line drop-in replacement for GEKKO::

    # from gekko import gekko
    from chameleon import gekko

Process model (Seborg / Hicks-Ray / BYU PRISM exothermic CSTR benchmark):
    dCa/dt = (q / V) * (Caf - Ca) - k0 * exp(-E_R / T) * Ca
    dT/dt  = (q / V) * (Tf - T)
             + (-dH / (rho * Cp)) * k0 * exp(-E_R / T) * Ca
             + (UA / (V * rho * Cp)) * (Tc - T)

Scenario:
    * Closed-loop receding-horizon nonlinear MPC (IMODE=6) over 35 min (dt = 0.5 min).
    * Output feedback from a noisy reactor thermocouple only (no online Ca analyzer):
      Chameleon's CV ``FSTATUS=1`` / ``MEAS`` bias update delivers offset-free tracking.
    * Multi-step reactor temperature setpoint: 324.5 K -> 332.0 K -> 310.0 K -> 320.0 K,
      with cooling jacket bounds Tc in [250, 350] K and move limit DMAX = 5 K/step.
    * Independent RK4 plant simulator with an unmeasured +8% feed concentration
      disturbance (Caf: 1.0 -> 1.08 mol/m^3 at t = 26 min).
    * Generates a 4-panel Matplotlib figure: T tracking, Ca & conversion, Tc moves,
      and per-cycle Chameleon Rust solve latency.

Usage:
    python examples/python/cstr_mpc.py               # run and display interactive plots
    python examples/python/cstr_mpc.py --save cstr_mpc.png --no-show
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

# One-line drop-in replacement for: from gekko import gekko
from chameleon import gekko


@dataclass(frozen=True)
class CSTRParams:
    """Physical parameters for the classic exothermic CSTR benchmark."""

    q: float = 100.0  # Volumetric flowrate [m^3/min]
    V: float = 100.0  # Reactor volume [m^3]
    rho: float = 1000.0  # Liquid density [kg/m^3]
    Cp: float = 0.239  # Heat capacity [J/(kg*K)]
    dH: float = -5.0e4  # Heat of reaction [J/mol] (exothermic)
    E_R: float = 8750.0  # Activation energy E/R [K]
    k0: float = 7.2e10  # Pre-exponential factor [1/min]
    UA: float = 5.0e4  # Overall heat transfer coefficient * area [J/(min*K)]
    Tf: float = 350.0  # Feed temperature [K]
    Caf: float = 1.0  # Nominal feed concentration [mol/m^3]


def cstr_rhs(ca: float, temp: float, tc: float, p: CSTRParams, caf: float) -> tuple[float, float]:
    """Continuous-time CSTR ODE right-hand side."""
    rate = p.k0 * np.exp(-p.E_R / temp) * ca
    dca = (p.q / p.V) * (caf - ca) - rate
    dt = (
        (p.q / p.V) * (p.Tf - temp)
        + (-p.dH / (p.rho * p.Cp)) * rate
        + (p.UA / (p.V * p.rho * p.Cp)) * (tc - temp)
    )
    return float(dca), float(dt)


def step_plant_rk4(
    ca: float,
    temp: float,
    tc: float,
    dt: float,
    p: CSTRParams,
    caf: float,
    substeps: int = 20,
) -> tuple[float, float]:
    """Advance the true CSTR plant by ``dt`` minutes using 4th-order Runge-Kutta."""
    h = dt / substeps
    for _ in range(substeps):
        k1_ca, k1_t = cstr_rhs(ca, temp, tc, p, caf)
        k2_ca, k2_t = cstr_rhs(ca + 0.5 * h * k1_ca, temp + 0.5 * h * k1_t, tc, p, caf)
        k3_ca, k3_t = cstr_rhs(ca + 0.5 * h * k2_ca, temp + 0.5 * h * k2_t, tc, p, caf)
        k4_ca, k4_t = cstr_rhs(ca + h * k3_ca, temp + h * k3_t, tc, p, caf)
        ca += (h / 6.0) * (k1_ca + 2.0 * k2_ca + 2.0 * k3_ca + k4_ca)
        temp += (h / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
    return ca, temp


def setpoint_profile(t: float) -> float:
    """Multi-step reactor temperature setpoint [K]."""
    if t < 3.0:
        return 324.5
    if t < 13.0:
        return 332.0
    if t < 22.0:
        return 310.0
    return 320.0


def build_mpc_controller(
    p: CSTRParams,
    ca0: float,
    t0: float,
    tc0: float,
    dt: float,
    horizon_steps: int,
):
    """Construct the receding-horizon nonlinear MPC model in Chameleon."""
    m = gekko(remote=False)
    m.time = np.linspace(0.0, horizon_steps * dt, horizon_steps + 1)

    # Manipulated variable: cooling jacket temperature Tc [K]
    Tc = m.MV(value=tc0, lb=250.0, ub=350.0, name="tc")
    Tc.STATUS = 1  # Optimizer adjusts Tc
    Tc.FSTATUS = 1  # Feed back actual implemented jacket temperature each cycle
    Tc.DCOST = 0.02  # Move suppression penalty
    Tc.DMAX = 5.0  # Max cooling jacket change per step [K]

    # Internal model state: unmeasured reactant concentration Ca [mol/m^3]
    Ca = m.Var(value=ca0, lb=0.0, ub=2.0, name="ca")

    # Controlled variable: measured reactor temperature T [K]
    T = m.CV(value=t0, lb=280.0, ub=370.0, name="temp")
    T.STATUS = 1  # Track temperature setpoint
    T.FSTATUS = 1  # Automatic BIAS feedback update for offset-free disturbance rejection
    T.SP = t0
    T.TR_INIT = 2  # First-order reference trajectory starting from current measurement
    T.TAU = 1.5  # Reference trajectory time constant [min]

    # Nonlinear CSTR material and energy balances
    rate = m.Intermediate(p.k0 * m.exp(-p.E_R / T) * Ca)
    m.Equation(Ca.dt() == (p.q / p.V) * (p.Caf - Ca) - rate)
    m.Equation(
        T.dt()
        == (p.q / p.V) * (p.Tf - T)
        + (-p.dH / (p.rho * p.Cp)) * rate
        + (p.UA / (p.V * p.rho * p.Cp)) * (Tc - T)
    )

    m.options.IMODE = 6  # Nonlinear MPC
    m.options.CV_TYPE = 2  # Squared error objective
    m.options.NODES = 2  # Implicit collocation aligned with ZOH control moves
    m.options.TIME_SHIFT = 1  # Warm-start next cycle by shifting horizon
    return m, Ca, T, Tc


def run_closed_loop(
    total_time: float = 35.0,
    dt: float = 0.5,
    horizon_steps: int = 20,
    noise_std: float = 0.05,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run the closed-loop CSTR MPC simulation and return logged trajectories."""
    p = CSTRParams()
    rng = np.random.default_rng(seed)

    # Nominal steady-state operating point at Tc = 300 K
    ca_plant = 0.87725294608097
    t_plant = 324.475443431599
    tc_applied = 300.0

    m, _Ca, T, Tc = build_mpc_controller(p, ca_plant, t_plant, tc_applied, dt, horizon_steps)

    n_steps = int(round(total_time / dt))
    times = np.arange(n_steps + 1) * dt
    t_hist = np.zeros(n_steps + 1)
    t_meas_hist = np.zeros(n_steps + 1)
    sp_hist = np.zeros(n_steps + 1)
    bias_hist = np.zeros(n_steps + 1)
    ca_hist = np.zeros(n_steps + 1)
    caf_hist = np.zeros(n_steps + 1)
    tc_hist = np.zeros(n_steps + 1)
    solve_ms = np.zeros(n_steps)
    iters = np.zeros(n_steps, dtype=int)

    t_hist[0] = t_plant
    t_meas_hist[0] = t_plant
    sp_hist[0] = setpoint_profile(0.0)
    ca_hist[0] = ca_plant
    caf_hist[0] = p.Caf
    tc_hist[0] = tc_applied

    for k in range(n_steps):
        t_now = times[k]
        sp_next = setpoint_profile(times[k + 1])

        # Unmeasured +8% feed concentration disturbance starting at t = 26 min
        caf_true = p.Caf * (1.08 if t_now >= 26.0 else 1.0)

        # Noisy thermocouple measurement fed back to MPC
        t_meas = t_plant + (rng.normal(0.0, noise_std) if noise_std > 0 else 0.0)

        # Update controller target and measurements, then solve in Rust
        T.SP = sp_next
        T.MEAS = float(t_meas)
        Tc.MEAS = float(tc_applied)

        m.solve(disp=False)
        res = m._chameleon_result
        if not res.success:
            raise RuntimeError(f"MPC failed at t={t_now:.2f} min: {res.status} ({res.message})")

        # Apply the first optimal cooling jacket move to the true plant
        tc_applied = float(Tc.NEWVAL)
        ca_plant, t_plant = step_plant_rk4(ca_plant, t_plant, tc_applied, dt, p, caf_true)

        t_hist[k + 1] = t_plant
        t_meas_hist[k + 1] = t_meas
        sp_hist[k + 1] = sp_next
        bias_hist[k + 1] = float(T.BIAS or 0.0)
        ca_hist[k + 1] = ca_plant
        caf_hist[k + 1] = caf_true
        tc_hist[k + 1] = tc_applied
        solve_ms[k] = res.solve_time * 1e3
        iters[k] = res.iterations

    return {
        "time": times,
        "T": t_hist,
        "T_meas": t_meas_hist,
        "T_sp": sp_hist,
        "T_bias": bias_hist,
        "Ca": ca_hist,
        "Caf": caf_hist,
        "conversion": 100.0 * (1.0 - ca_hist / caf_hist),
        "Tc": tc_hist,
        "solve_ms": solve_ms,
        "iterations": iters,
    }


def plot_results(data: dict[str, np.ndarray], save_path: str | None = None, show: bool = True):
    """Create a 4-panel closed-loop MPC summary plot."""
    import matplotlib.pyplot as plt

    t = data["time"]
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 11.0), sharex=True, constrained_layout=True)
    fig.suptitle(
        "Chameleon Closed-Loop Nonlinear MPC — Exothermic CSTR",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Reactor temperature vs setpoint
    ax = axes[0]
    ax.step(
        t,
        data["T_sp"],
        where="post",
        color="#1f2937",
        linestyle="--",
        linewidth=1.8,
        label="Setpoint $T_{sp}$",
    )
    ax.plot(t, data["T"], color="#dc2626", linewidth=2.2, label="Plant temperature $T$")
    ax.axvline(26.0, color="#6b7280", linestyle=":", linewidth=1.3)
    ax.annotate(
        "+8% $C_{Af}$ disturbance\n(rejected via CV bias)",
        xy=(26.0, 320.0),
        xytext=(26.8, 311.5),
        fontsize=8.5,
        color="#374151",
        arrowprops={"arrowstyle": "->", "color": "#6b7280", "lw": 1.0},
    )
    ax.set_ylabel("Temperature (K)")
    ax.set_ylim(306.5, 336.5)
    ax.set_title("Controlled Variable (CV): Reactor Temperature Tracking (Thermocouple Feedback)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    # Panel 2: Reactant concentration Ca and conversion
    ax = axes[1]
    l1 = ax.plot(
        t, data["Ca"], color="#2563eb", linewidth=2.0, label="Concentration $C_A$ (mol/m³)"
    )
    ax.axvline(26.0, color="#6b7280", linestyle=":", linewidth=1.3)
    ax.set_ylabel("$C_A$ (mol/m³)", color="#2563eb")
    ax.tick_params(axis="y", labelcolor="#2563eb")
    ax.set_title("Unmeasured Reactor States: Concentration & Conversion")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    l2 = ax2.plot(
        t,
        data["conversion"],
        color="#059669",
        linestyle="-.",
        linewidth=1.8,
        label="Conversion (%)",
    )
    ax2.set_ylabel("Conversion (%)", color="#059669")
    ax2.tick_params(axis="y", labelcolor="#059669")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", frameon=True)

    # Panel 3: Cooling jacket temperature (MV)
    ax = axes[2]
    ax.step(
        t, data["Tc"], where="post", color="#7c3aed", linewidth=2.0, label="Cooling jacket $T_c$"
    )
    ax.axhline(
        250.0, color="#9ca3af", linestyle="--", linewidth=1.0, label="MV bounds [250, 350] K"
    )
    ax.axhline(350.0, color="#9ca3af", linestyle="--", linewidth=1.0)
    ax.axvline(26.0, color="#6b7280", linestyle=":", linewidth=1.3)
    ax.set_ylabel("$T_c$ (K)")
    ax.set_ylim(242, 358)
    ax.set_title("Manipulated Variable (MV): Cooling Jacket Temperature (DMAX = 5 K/step)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    # Panel 4: Chameleon solver latency per MPC cycle
    ax = axes[3]
    t_cycles = t[:-1]
    ax.bar(
        t_cycles,
        data["solve_ms"],
        width=0.38,
        color="#0284c7",
        alpha=0.85,
        label="Rust solve time (ms)",
    )
    ax.axhline(
        float(np.median(data["solve_ms"])),
        color="#0f172a",
        linestyle="--",
        linewidth=1.2,
        label=f"Median = {np.median(data['solve_ms']):.2f} ms",
    )
    ax.set_ylabel("Solve time (ms)")
    ax.set_xlabel("Time (min)")
    ax.set_title("Chameleon Per-Cycle Nonlinear MPC Solve Latency")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chameleon CSTR closed-loop nonlinear MPC example."
    )
    parser.add_argument(
        "--save", type=str, default=None, help="Save plot image to this path (e.g. cstr_mpc.png)."
    )
    parser.add_argument(
        "--no-show", action="store_true", help="Do not open an interactive plot window."
    )
    args = parser.parse_args()

    data = run_closed_loop()
    rmse = float(np.sqrt(np.mean((data["T"] - data["T_sp"]) ** 2)))
    med_ms = float(np.median(data["solve_ms"]))
    max_ms = float(np.max(data["solve_ms"]))
    tot_ms = float(np.sum(data["solve_ms"]))
    print(f"Completed {len(data['solve_ms'])} closed-loop nonlinear MPC cycles.")
    print(f"  Tracking RMSE : {rmse:.3f} K")
    print(
        f"  Final T / SP  : {data['T'][-1]:.2f} K / {data['T_sp'][-1]:.2f} K (bias {data['T_bias'][-1]:+.2f} K)"
    )
    print(f"  Solve latency : median {med_ms:.2f} ms, max {max_ms:.2f} ms, total {tot_ms:.1f} ms")
    print(
        f"  Iterations    : median {int(np.median(data['iterations']))}, max {int(np.max(data['iterations']))}"
    )

    plot_results(data, save_path=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
