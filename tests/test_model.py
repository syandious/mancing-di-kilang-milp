import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ems_milp import (
    Params,
    PLAN,
    P_RATED,
    baseline_pms,
    build_profile,
    evaluate_unexpected_load_event,
    solve_milp,
)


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


def test_unexpected_event_uses_generator_and_storage_reserves():
    p = Params(dt_min=5)
    result = {
        "n": np.array([1]),
        "gen": np.array([1500.0]),
        "bat": np.array([0.0]),
        "soc": np.array([p.soc_target]),
        "sc": np.array([0.0]),
        "sc_soc": np.array([p.sc_kwh / 2]),
    }

    response = evaluate_unexpected_load_event(
        result, p, 4, start_min=0, duration_min=5, added_load_kw=1000
    )

    assert response["generator_support_kw"][0] == 220
    assert 0 < response["sc_support_kw"][0] < p.sc_kw
    assert response["battery_support_kw"][0] == p.batt_kw
    assert response["unserved_minutes"] == 5
    assert np.isclose(
        response["unserved_kwh"],
        response["unserved_kw"][0] * 5 / 60,
    )
