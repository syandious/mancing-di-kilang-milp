# Jack-up EMS: MILP model

Mixed-integer linear program for the energy management system of a jack-up
drilling rig (5 × 1,720 ekW gensets, battery, supercapacitor, 24-h drilling day).
It replaces the heuristic simulation in the *Jack-up EMS Dashboard* with an
exact optimisation using `scipy.optimize.milp` (HiGHS).

## Install and run

```bash
pip install -r requirements.txt
python ems_milp.py                                  # S1 baseline + S2/S3/S4 MILP
python ems_milp.py --dt 1 --time-limit 600          # full 1-minute resolution
python ems_milp.py --battery-kwh 1200 --battery-kw 1200 --csv s4.csv --plot s4.png
streamlit run app.py                                # interactive dashboard
```

The dashboard lets you compare MILP scenarios, adjust storage and operating
settings, inspect interactive dispatch charts, and download a schedule as CSV.
It uses the same synthetic load profile and perfect-foresight optimization as
the command-line model; it is intended for planning, not real-time control.
The dashboard also includes phase buttons that filter charts from
`Data_Genset_per_Mode_Petroleague.xlsx`; the reference figures do not change
the live full-day optimization results. The inspected scenario shows numerical
phase KPIs, and the S3/S4 phase detail charts are labeled as model-only because
the workbook has no S3/S4 dashboard exports.

Example output (default settings):

| Scenario | Fuel L/day | vs S1 | Starts |
|---|---|---|---|
| S1 Conventional PMS (heuristic) | 16,940 | – | 68 |
| S2 Phase-aware gensets (MILP) | 16,657 | −1.7 % | 7 |
| S3 + Battery (MILP) | 15,813 | −6.6 % | 0 |
| S4 + Battery & SC (MILP) | 15,813 | −6.6 % | 0 |

## Formulation

Time steps *t* = 1…T (default 5 min). Gensets are identical and the fuel curve is
linear, so commitment uses one integer *n_t* (units online), which is exact.

**Minimise** `Σ (0.232·g_t + 0.031·Prated·n_t)·Δt + 5·Σ y_t` (litres of diesel)

| Constraint | Meaning |
|---|---|
| `g + bd + scd = L + bc + scc` | power balance |
| `g ≤ 0.92·Prated·n`, `g ≥ 0.30·Prated·n` | genset loading limits |
| `Prated·n + res ≥ L_peak` | peak covered by gensets plus battery reserve |
| `(n−1)·Prated + res ≥ crit·L_peak` | N-1 security |
| `res·2min ≤ η·SOC` | battery counts as reserve only with 2 min of energy |
| SOC and supercap energy dynamics | with efficiencies, regen braking energy goes into the battery |
| `y_t ≥ n_t − n_{t−1}` | start-ups |
| `n_t ≥ Σ y_τ` over last 30 min | minimum up-time |
| `SOC_T ≥ SOC_0` | cyclic day, fair comparison |

Mean load drives energy, peak load within each step drives capacity and N-1, so
coarser steps stay conservative on security.

## Notes and assumptions to review

- **S1 is not a MILP.** It is the reactive PMS rule set ported unchanged, used as baseline.
- The MILP has perfect foresight of the day, so S2–S4 are lower bounds for what a
  real controller can achieve.
- The supercapacitor is sized as `sc_share × battery power` with a small energy
  (`sc_kwh`, default 10 kWh), an assumption the dashboard did not define. At default
  settings it gives no extra fuel saving over the battery alone (S3 = S4).
- Charge and discharge are not forced exclusive; the solution is checked for
  simultaneous use (0 steps).
- Load profile is the dashboard's synthetic seeded profile, not measured data.
  Replace `build_profile()` with real data for real conclusions.
- Sources for the fuel curve, rig data and calibration are listed in the dashboard.

## Tests

```bash
pip install pytest && pytest
```
