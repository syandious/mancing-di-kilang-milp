import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ems_milp import Params, PLAN, P_RATED, baseline_pms, build_profile, solve_milp


def test_profile_shape():
    prof = build_profile()
    assert len(prof["load"]) == 1440
    assert PLAN[3][0] == "BHA handling"


def test_milp_beats_or_matches_baseline_and_is_ordered():
    p, prof = Params(dt_min=10), build_profile()
    base = baseline_pms(prof, p)["fuel"]
    results = [solve_milp(s, prof, p, time_limit=60) for s in (2, 3, 4)]
    f = [result["fuel"] for result in results]
    assert f[0] < base
    assert f[1] <= f[0] + 1e-6 and f[2] <= f[1] + 1e-6   # more equipment never hurts
    assert np.abs(results[2]["sc"]).max() <= p.sc_kw + 1e-6


def test_constraints_hold():
    p, prof = Params(dt_min=10), build_profile()
    r = solve_milp(3, prof, p, time_limit=60)
    assert (r["gen"] <= p.cap_ratio * P_RATED * r["n"] + 1e-6).all()
    assert r["soc"].min() >= p.soc_min - 1e-9
    assert r["soc"].max() <= p.soc_max + 1e-9
    assert r["simultaneous_charge_discharge"] == 0
    assert r["secure"] == 1.0
