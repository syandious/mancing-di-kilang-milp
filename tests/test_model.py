import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ems_milp import Params, build_profile, baseline_pms, solve_milp, P_RATED


def test_profile_shape():
    prof = build_profile()
    assert len(prof["load"]) == 1440


def test_milp_beats_or_matches_baseline_and_is_ordered():
    p, prof = Params(dt_min=10), build_profile()
    base = baseline_pms(prof, p)["fuel"]
    f = [solve_milp(s, prof, p, time_limit=60)["fuel"] for s in (2, 3, 4)]
    assert f[0] < base
    assert f[1] <= f[0] + 1e-6 and f[2] <= f[1] + 1e-6   # more equipment never hurts


def test_constraints_hold():
    p, prof = Params(dt_min=10), build_profile()
    r = solve_milp(3, prof, p, time_limit=60)
    assert (r["gen"] <= p.cap_ratio * P_RATED * r["n"] + 1e-6).all()
    assert r["soc"].min() >= -1e-9 and r["soc"].max() <= 1 + 1e-9
    assert r["simultaneous_charge_discharge"] == 0
    assert r["secure"] == 1.0
