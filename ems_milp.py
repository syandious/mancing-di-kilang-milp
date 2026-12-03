"""
Jack-up rig Energy Management System (EMS) as a MILP.

Ports the "Jack-up EMS Dashboard" heuristic simulation to an exact
mixed-integer linear program solved with scipy.optimize.milp (HiGHS).

Scenarios
---------
S1  Conventional reactive PMS   (rule-based baseline, NOT a MILP; ported 1:1)
S2  Phase-aware gensets         (MILP, no storage)
S3  S2 + battery                (MILP)
S4  S3 + supercapacitor         (MILP)

Because the five gensets are identical and the fuel curve is linear,
F = a*P + b*Pr*n  [L/h], the unit commitment is modelled with ONE integer
variable n_t (units online) instead of five binaries: exact and much faster.
"""
from __future__ import annotations

import argparse
import csv
import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

# --------------------------------------------------------------------------
# Model inputs
# --------------------------------------------------------------------------
N_UNITS, P_RATED = 5, 1720.0          # five 1,720 ekW generators
FUEL_A, FUEL_B = 0.232, 0.031         # F = A*P + B*Prated*n   [L/h]
START_L, CO2_KG_PER_L = 5.0, 2.68

PLAN = [
    ("Drilling", 360),
    ("Circulating", 120),
    ("Tripping out (POOH)", 360),
    ("BHA handling", 120),
    ("Tripping in (RIH)", 360),
    ("Drilling", 120),
]


@dataclass(frozen=True)
class Params:
    dt_min: int = 5                  # MILP time step [min]; 1 = full resolution
    batt_kwh: float = 800.0          # battery energy
    batt_kw: float = 300.0           # paper-reference battery power limit
    batt_eff: float = 0.95           # one-way efficiency
    soc_min: float = 0.20            # minimum battery SOC
    soc_max: float = 0.90            # maximum battery SOC
    soc_target: float = 0.60         # initial and terminal SOC (fraction)
    regen_eff: float = 0.80          # braking energy -> battery efficiency
    sc_kw: float = 1000.0            # supercapacitor power
    sc_kwh: float = 12.5             # supercapacitor usable energy
    sc_eff: float = 0.98
    crit: float = 0.60               # N-1: critical load fraction
    cap_ratio: float = 0.92          # max average genset loading
    min_load: float = 0.30           # min genset loading (anti wet-stacking)
    min_units: int = 2
    min_up_min: int = 30             # minimum up-time after a start
    reserve_min: float = 2.0         # battery counts as reserve only with N min energy
    price: float = 23_700.0          # Rp / L
    n0: int = 2                      # units online at t=0


# --------------------------------------------------------------------------
# Synthetic load profile; replace with the paper's physical profile when available.
# --------------------------------------------------------------------------
def build_profile() -> dict[str, np.ndarray]:
    s = 7

    def rnd() -> float:
        nonlocal s
        s = s * 16807 % 2147483647
        return s / 2147483647

    load, regen, phase = [], [], []
    for pi, (name, dur) in enumerate(PLAN):
        for k in range(dur):
            n = rnd() - 0.5
            L, G = 0.0, 0.0
            if name == "Drilling":
                c = k % 90
                L = 2800 + n * 240 if c < 80 else (3400 if c < 82 else 2200 + n * 100)
            elif name == "Circulating":
                L = 2300 + n * 160
            elif name.startswith("Tripping out"):
                L = (3800 if k % 11 < 2 else 2200) + n * 120
            elif name == "BHA handling":
                L = 1800 + n * 120
            else:  # RIH
                c = k % 11
                L = (2800 if c < 1 else 2000) + n * 120
                if 3 <= c < 5:
                    G = 600.0
            load.append(round(L)); regen.append(G); phase.append(pi)
    return {"load": np.array(load, float), "regen": np.array(regen, float),
            "phase": np.array(phase, int)}


def aggregate(prof: dict, dt: int) -> dict[str, np.ndarray]:
    """Mean load/regen (energy-exact) and peak load (capacity) per MILP step."""
    T = len(prof["load"]) // dt
    L = prof["load"][: T * dt].reshape(T, dt)
    G = prof["regen"][: T * dt].reshape(T, dt)
    return {"mean": L.mean(1), "peak": L.max(1), "regen": G.mean(1)}


# --------------------------------------------------------------------------
# S1: reactive PMS baseline (port of the dashboard heuristic, 1-min steps)
# --------------------------------------------------------------------------
def fuel_rate(P: float, n: int) -> float:
    return FUEL_A * P + FUEL_B * P_RATED * n if n else 0.0


def baseline_pms(prof: dict, p: Params) -> dict:
    load, T = prof["load"], len(prof["load"])
    n, low, starts, fuel, overload, secure, low_load = p.n0, 0, 0, 0.0, 0, 0, 0.0
    ns = []
    for t in range(T):
        L, want = load[t], n
        if L / n > 0.8 * P_RATED:
            want = n + 1
        elif n > 2 and L / (n - 1) < 0.7 * P_RATED:
            low += 1
            if low >= 4:
                want = n - 1
        else:
            low = 0
        if want != n:
            low = 0
        want = min(N_UNITS, max(1, want))
        starts += max(0, want - n)
        # reactive: a new/stopped unit only takes effect next minute
        if L > n * P_RATED:
            overload += 1
        if (n - 1) * P_RATED >= p.crit * L:
            secure += 1
        if L / n / P_RATED < 0.4:
            low_load += n / 60
        fuel += fuel_rate(min(L, n * P_RATED * 1.1), n) / 60
        ns.append(n)
        n = want
    fuel += starts * START_L
    return dict(name="S1 Conventional PMS (heuristic)", fuel=fuel, starts=starts,
                overload_min=overload, secure=secure / T, low_load_h=low_load,
                n=np.array(ns), status="heuristic", gap=None)


# --------------------------------------------------------------------------
# MILP
# --------------------------------------------------------------------------
class _Rows:
    """Collects sparse constraint rows as COO triplets."""

    def __init__(self):
        self.r, self.c, self.v, self.lb, self.ub = [], [], [], [], []

    def add(self, coefs: dict[int, float], lb: float, ub: float):
        i = len(self.lb)
        for col, val in coefs.items():
            self.r.append(i); self.c.append(col); self.v.append(val)
        self.lb.append(lb); self.ub.append(ub)

    def matrix(self, ncols: int):
        return coo_matrix((self.v, (self.r, self.c)),
                          shape=(len(self.lb), ncols)).tocsr()


VARS = ["n", "y", "g", "bd", "bc", "rg", "res", "soc", "scd", "scc", "scs"]


def solve_milp(scen: int, prof: dict, p: Params, time_limit=120.0, gap=1e-3,
               verbose=False) -> dict:
    """Solve scenario 2, 3 or 4 to (near) optimality. Returns a result dict."""
    assert scen in (2, 3, 4)
    dt = p.dt_min
    agg = aggregate(prof, dt)
    Lm, Lp, G = agg["mean"], agg["peak"], agg["regen"]
    T, h = len(Lm), dt / 60.0                       # h = step length in hours

    use_b, use_sc = scen >= 3, scen == 4
    Eb = p.batt_kwh if use_b else 0.0
    Pb = p.batt_kw if use_b else 0.0
    Psc = p.sc_kw if use_sc else 0.0
    Esc = p.sc_kwh if use_sc else 0.0
    soc0, sc0 = p.soc_target * Eb, 0.5 * Esc

    off = {v: i * T for i, v in enumerate(VARS)}
    nv = T * len(VARS)
    X = lambda v, t: off[v] + t

    # ---- bounds & integrality
    lo, hi, integ = np.zeros(nv), np.full(nv, np.inf), np.zeros(nv)
    for t in range(T):
        lo[X("n", t)], hi[X("n", t)] = p.min_units, N_UNITS
        integ[X("n", t)] = 1
        hi[X("g", t)] = N_UNITS * P_RATED
        hi[X("bd", t)] = Pb
        hi[X("bc", t)] = Pb
        hi[X("rg", t)] = min(G[t], Pb)
        hi[X("res", t)] = Pb
        lo[X("soc", t)] = p.soc_min * Eb
        hi[X("soc", t)] = p.soc_max * Eb
        hi[X("scd", t)] = Psc
        hi[X("scc", t)] = Psc
        hi[X("scs", t)] = Esc
        hi[X("y", t)] = N_UNITS

    R = _Rows()
    Lup = max(1, round(p.min_up_min / dt))
    eb_, ec_ = p.batt_eff, p.sc_eff
    for t in range(T):
        n, y, g = X("n", t), X("y", t), X("g", t)
        # 1 power balance (average over the step)
        R.add({g: 1, X("bd", t): 1, X("scd", t): 1,
               X("bc", t): -1, X("scc", t): -1}, Lm[t], Lm[t])
        # 2 genset capacity / 3 minimum loading
        R.add({g: 1, n: -p.cap_ratio * P_RATED}, -np.inf, 0)
        R.add({g: 1, n: -p.min_load * P_RATED}, 0, np.inf)
        # 4 peak coverage and 5 N-1 (reserve = battery power ready for 2 min)
        R.add({n: P_RATED, X("res", t): 1}, Lp[t], np.inf)
        R.add({n: P_RATED, X("res", t): 1}, p.crit * Lp[t] + P_RATED, np.inf)
        # 6 battery reserve needs `reserve_min` of stored energy
        if t == 0:
            R.add({X("res", t): p.reserve_min / 60}, -np.inf, eb_ * soc0)
        else:
            R.add({X("res", t): p.reserve_min / 60, X("soc", t - 1): -eb_}, -np.inf, 0)
        # 7 charging power limit (grid-side charge + regen share one converter)
        R.add({X("bc", t): 1, X("rg", t): 1}, -np.inf, Pb)
        # 8 battery SOC dynamics
        prev = {X("soc", t - 1): -1} if t else {}
        rhs = soc0 if t == 0 else 0.0
        R.add({X("soc", t): 1, **prev, X("bc", t): -eb_ * h,
               X("rg", t): -p.regen_eff * h, X("bd", t): h / eb_}, rhs, rhs)
        # 9 supercap energy dynamics
        prev = {X("scs", t - 1): -1} if t else {}
        rhs = sc0 if t == 0 else 0.0
        R.add({X("scs", t): 1, **prev, X("scc", t): -ec_ * h,
               X("scd", t): h / ec_}, rhs, rhs)
        # 10 start-ups: y_t >= n_t - n_{t-1}
        if t == 0:
            R.add({y: 1, n: -1}, -p.n0, np.inf)
        else:
            R.add({y: 1, n: -1, X("n", t - 1): 1}, 0, np.inf)
        # 11 minimum up-time: units started in the last Lup steps stay online
        cf = {n: 1.0}
        for tau in range(max(0, t - Lup + 1), t + 1):
            cf[X("y", tau)] = -1.0
        R.add(cf, 0, np.inf)
    # 12 cyclic day: end with at least the initial stored energy
    R.add({X("soc", T - 1): 1}, soc0, np.inf)
    R.add({X("scs", T - 1): 1}, sc0, np.inf)

    # ---- objective: litres of diesel per day
    c = np.zeros(nv)
    for t in range(T):
        c[X("g", t)] = FUEL_A * h
        c[X("n", t)] = FUEL_B * P_RATED * h
        c[X("y", t)] = START_L

    res = milp(c, integrality=integ, bounds=Bounds(lo, hi),
               constraints=LinearConstraint(R.matrix(nv), R.lb, R.ub),
               options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=verbose))
    if res.x is None:
        raise RuntimeError(f"S{scen}: no solution ({res.message})")

    x = res.x
    V = lambda v: x[off[v]: off[v] + T]
    n_t, gen = np.round(V("n")).astype(int), V("g")
    bat = V("bd") - V("bc")
    per = gen / n_t / P_RATED
    return dict(
        name={2: "S2 Phase-aware gensets (MILP)", 3: "S3 + Battery (MILP)",
              4: "S4 + Battery & SC (MILP)"}[scen],
        fuel=res.fun, starts=int(round(V("y").sum())), overload_min=0,
        secure=float(np.mean((n_t - 1) * P_RATED + V("res") >= p.crit * Lp - 1e-6)),
        low_load_h=float((n_t * (per < 0.4)).sum() * h),
        n=n_t, gen=gen, bat=bat, sc=V("scd") - V("scc"),
        soc=V("soc") / Eb if Eb else np.zeros(T),
        load=Lm, status=res.message, gap=getattr(res, "mip_gap", None),
        simultaneous_charge_discharge=int(np.sum((V("bd") > 1e-3) & (V("bc") > 1e-3))),
        sc_soc=V("scs"),
    )


def evaluate_unexpected_load_event(
    result: dict,
    p: Params,
    scen: int,
    start_min: int,
    duration_min: int,
    added_load_kw: float,
) -> dict:
    """Estimate reserve response to a load spike without re-optimizing the schedule."""
    if scen not in (2, 3, 4):
        raise ValueError("scenario must be 2, 3, or 4")
    if start_min < 0 or duration_min <= 0:
        raise ValueError("event start must be non-negative and duration must be positive")
    if added_load_kw <= 0:
        raise ValueError("event load must be greater than zero")

    dt = p.dt_min
    end_min = start_min + duration_min
    if end_min > len(result["n"]) * dt:
        raise ValueError("event must end within the modeled day")

    battery_capacity = p.batt_kwh if scen >= 3 else 0.0
    battery_min = p.soc_min * battery_capacity
    sc_capacity = p.sc_kwh if scen == 4 else 0.0
    sc_start = 0.5 * sc_capacity
    battery_depletion = 0.0
    sc_depletion = 0.0
    times, generator_support, sc_support = [], [], []
    battery_support, unserved = [], []
    unserved_minutes = 0.0
    unserved_kwh = 0.0
    generator_support_kwh = 0.0
    sc_support_kwh = 0.0
    battery_support_kwh = 0.0

    for step, units in enumerate(result["n"]):
        step_start, step_end = step * dt, (step + 1) * dt
        overlap_start = max(start_min, step_start)
        overlap_end = min(end_min, step_end)
        overlap_min = max(0, overlap_end - overlap_start)
        if overlap_min == 0:
            continue

        duration_h = overlap_min / 60
        end_fraction = (overlap_end - step_start) / dt
        if battery_capacity:
            battery_base_start = (
                p.soc_target * battery_capacity
                if step == 0
                else result["soc"][step - 1] * battery_capacity
            )
            battery_base_end = result["soc"][step] * battery_capacity
            battery_at_event_end = battery_base_start + (
                battery_base_end - battery_base_start
            ) * end_fraction
            battery_energy_available = max(
                0.0, battery_at_event_end - battery_depletion - battery_min
            )
            battery_power_available = min(
                p.batt_kw,
                max(0.0, p.batt_kw - max(0.0, result["bat"][step])),
            )
            battery_power_available = min(
                battery_power_available,
                battery_energy_available * p.batt_eff / duration_h,
            )
        else:
            battery_power_available = 0.0

        if sc_capacity:
            sc_base_start = sc_start if step == 0 else result["sc_soc"][step - 1]
            sc_base_end = result["sc_soc"][step]
            sc_at_event_end = sc_base_start + (
                sc_base_end - sc_base_start
            ) * end_fraction
            sc_energy_available = max(0.0, sc_at_event_end - sc_depletion)
            sc_power_available = min(
                p.sc_kw,
                max(0.0, p.sc_kw - max(0.0, result["sc"][step])),
            )
            sc_power_available = min(
                sc_power_available,
                sc_energy_available * p.sc_eff / duration_h,
            )
        else:
            sc_power_available = 0.0

        gen_headroom = max(
            0.0, units * P_RATED - result["gen"][step]
        )
        gen_kw = min(added_load_kw, gen_headroom)
        remaining_kw = added_load_kw - gen_kw
        sc_kw = min(remaining_kw, sc_power_available)
        remaining_kw -= sc_kw
        battery_kw = min(remaining_kw, battery_power_available)
        remaining_kw -= battery_kw

        times.append((overlap_start + overlap_end) / 2)
        generator_support.append(gen_kw)
        sc_support.append(sc_kw)
        battery_support.append(battery_kw)
        unserved.append(remaining_kw)
        generator_support_kwh += gen_kw * duration_h
        sc_support_kwh += sc_kw * duration_h
        battery_support_kwh += battery_kw * duration_h
        if remaining_kw > 1e-6:
            unserved_minutes += overlap_min
            unserved_kwh += remaining_kw * duration_h

        sc_depletion += sc_kw * duration_h / p.sc_eff if sc_capacity else 0.0
        battery_depletion += (
            battery_kw * duration_h / p.batt_eff if battery_capacity else 0.0
        )

    return {
        "event_kw": added_load_kw,
        "event_minutes": duration_min,
        "unserved_minutes": unserved_minutes,
        "unserved_kwh": unserved_kwh,
        "generator_support_kwh": generator_support_kwh,
        "sc_support_kwh": sc_support_kwh,
        "battery_support_kwh": battery_support_kwh,
        "peak_unserved_kw": max(unserved, default=0.0),
        "time_min": np.asarray(times),
        "generator_support_kw": np.asarray(generator_support),
        "sc_support_kw": np.asarray(sc_support),
        "battery_support_kw": np.asarray(battery_support),
        "unserved_kw": np.asarray(unserved),
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def report(results: list[dict], p: Params) -> str:
    base = results[0]["fuel"]
    rows = [f"{'Scenario':34s}{'Fuel L/day':>11s}{'vs S1':>8s}{'Starts':>8s}"
            f"{'N-1 %':>8s}{'LowLoad h':>10s}{'Rp bn/yr':>10s}{'CO2 t/mo':>9s}"]
    for r in results:
        d = "-" if r is results[0] else f"{(r['fuel'] / base - 1) * 100:+.1f}%"
        rows.append(f"{r['name']:34s}{r['fuel']:11.0f}{d:>8s}{r['starts']:8d}"
                    f"{r['secure'] * 100:8.1f}{r['low_load_h']:10.1f}"
                    f"{r['fuel'] * p.price * 365 / 1e9:10.2f}"
                    f"{r['fuel'] * CO2_KG_PER_L * 30 / 1000:9.0f}")
    return "\n".join(rows)


def save_schedule(r: dict, path: str, dt: int):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["minute", "load_kw", "units_online", "gen_kw",
                    "battery_kw(+out)", "supercap_kw", "soc"])
        for t in range(len(r["n"])):
            w.writerow([t * dt, f"{r['load'][t]:.0f}", r["n"][t], f"{r['gen'][t]:.0f}",
                        f"{r['bat'][t]:.0f}", f"{r['sc'][t]:.0f}", f"{r['soc'][t]:.3f}"])


def plot(r: dict, dt: int, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(r["n"])) * dt / 60
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    ax[0].fill_between(t, 0, r["gen"], step="post", color="#ff7a59", label="Generators")
    ax[0].fill_between(t, r["gen"], r["gen"] + np.maximum(r["bat"], 0), step="post",
                       color="#5fd39b", label="Battery out")
    ax[0].plot(t, r["load"], drawstyle="steps-post", color="#1b7f93", lw=1, label="Demand")
    ax[0].set_ylabel("kW"); ax[0].legend(loc="upper right", ncol=3)
    ax[0].set_title(r["name"])
    ax[1].step(t, r["n"], where="post", color="#ff7a59", label="Units online")
    if r["soc"].any():
        ax[1].plot(t, r["soc"] * 5, "--", color="#5fd39b", label="SOC (x5)")
    ax[1].set_xlabel("hour"); ax[1].legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=140)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dt", type=int, default=5, help="MILP step in minutes (default 5)")
    ap.add_argument("--battery-kwh", type=float, default=Params.batt_kwh)
    ap.add_argument("--battery-kw", type=float, default=Params.batt_kw)
    ap.add_argument(
        "--sc-kw",
        type=float,
        default=None,
        help="supercapacitor power rating in kW",
    )
    ap.add_argument(
        "--sc-share",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    ap.add_argument("--crit", type=float, default=Params.crit)
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--csv", help="write the S4 schedule to this CSV file")
    ap.add_argument("--plot", help="write a PNG of the S4 schedule")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    if a.sc_kw is not None and a.sc_share is not None:
        ap.error("use either --sc-kw or the deprecated --sc-share, not both")
    if a.sc_share is not None:
        warnings.warn(
            "--sc-share is deprecated; use --sc-kw to set a kW rating",
            DeprecationWarning,
            stacklevel=2,
        )
        sc_kw = a.sc_share * a.battery_kw
    else:
        sc_kw = Params.sc_kw if a.sc_kw is None else a.sc_kw

    p = replace(
        Params(),
        dt_min=a.dt,
        batt_kwh=a.battery_kwh,
        batt_kw=a.battery_kw,
        sc_kw=sc_kw,
        crit=a.crit,
    )
    prof = build_profile()
    results = [baseline_pms(prof, p)]
    for s in (2, 3, 4):
        results.append(solve_milp(s, prof, p, a.time_limit, verbose=a.verbose))
    print(report(results, p))
    print(f"\nMILP gaps: " + ", ".join(f"{r['name'][:2]}={r['gap']:.2%}" for r in results[1:]
                                       if r["gap"] is not None))
    if a.csv:
        save_schedule(results[-1], a.csv, p.dt_min)
    if a.plot:
        plot(results[-1], p.dt_min, a.plot)


if __name__ == "__main__":
    main()
