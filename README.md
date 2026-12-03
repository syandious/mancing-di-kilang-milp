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
python ems_milp.py --battery-kwh 800 --battery-kw 300 --sc-kw 1000 --csv s4.csv --plot s4.png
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
| S3 + Battery (MILP) | 16,203 | −4.3 % | 6 |
| S4 + Battery & SC (MILP) | 16,203 | −4.3 % | 6 |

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
| `20% ≤ SOC_t/E_b ≤ 90%` | battery SOC limits |
| SOC and supercap energy dynamics | battery efficiency 0.95; regen-to-battery efficiency 0.80 |
| `y_t ≥ n_t − n_{t−1}` | start-ups |
| `n_t ≥ Σ y_τ` over last 30 min | minimum up-time |
| `SOC_T ≥ SOC_0` | cyclic day, fair comparison |

Mean load drives energy, peak load within each step drives capacity and N-1, so
coarser steps stay conservative on security.

## Notes and assumptions to review

- **S1 is not a MILP.** It is the reactive PMS rule set ported unchanged, used as baseline.
- The MILP has perfect foresight of the day, so S2–S4 are lower bounds for what a
  real controller can achieve.
- Settings applied from the discrepancy table: 300 kW battery power, 20–90% SOC,
  0.80 regen efficiency, and a 1,000 kW / 12.5 kWh supercapacitor. Battery energy
  remains at the existing 800 kWh model setting.
- The 92% maximum genset loading, 30-minute minimum up-time, and end-of-day
  SOC-at-least-starting-SOC rule are additional model assumptions; they are not
  specified in the comparison table as paper requirements.
- Charge and discharge are not forced exclusive; the solution is checked for
  simultaneous use (0 steps).
- `build_profile()` is still a synthetic seeded profile, not the paper's
  physical hook-load / mud-pump / top-drive profile. The corrected equipment
  settings alone do not reproduce the paper's results. Replace it with the
  paper's load data before making paper-alignment claims.
- The workbook contains per-phase summaries, not the time-resolved load series
  needed to replace `build_profile()` faithfully. The live solver therefore
  continues to use its synthetic profile; workbook phase charts remain reference
  data.
- With the synthetic profile, S3 and S4 still return the same fuel use and the
  supercapacitor is unused. This is not a reproduction of the paper's reported
  S4 saving; the actual physical profile is needed to evaluate that result.
- The dashboard can run an optional user-defined, post-optimization load-spike
  test. It estimates event-window support from online genset headroom and
  storage limits without re-optimizing; it omits ramp/start dynamics and
  post-event recovery. This exploratory test is not a reproduction of the
  paper's wiper-trip event, whose load profile was not provided.
- Battery cycles/day and phase-specific low-load
  attribution are also not reported by the live solver; cycle-count results need
  a defined cycle metric and the source profile.
- The dashboard reports fuel cost, not equipment CAPEX.
- `--sc-share` remains as a deprecated CLI alias for compatibility; use
  `--sc-kw` to specify the supercapacitor power directly.
- Sources for the fuel curve, rig data and calibration are listed in the dashboard.

## Tests

```bash
pip install pytest && pytest
```
