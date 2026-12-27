import pandas as pd
import pytest

from rul.business import compare_strategies, simulate_fixed_age, simulate_policy, simulate_reactive

COSTS = {"failure": 100, "maintenance": 10, "wasted_cycle": 1}


@pytest.fixture
def two_engines():
    return pd.DataFrame({"unit": [1] * 5 + [2] * 5, "cycle": list(range(1, 6)) * 2,
                         "pred": [9, 8, 2, 1, 0] + [9, 9, 9, 9, 9]})


def test_policy_counts_failures_and_waste(two_engines):
    out = simulate_policy(two_engines, "pred", threshold=3, costs=COSTS, lead_time=0)
    assert out["unplanned_failures"] == 1          # engine 2 never triggers the alarm
    assert out["avg_wasted_cycles"] == 2           # engine 1: alarm at cycle 3, life 5
    assert out["total_cost"] == 100 + 10 + 2


def test_alarm_without_enough_notice_does_not_avoid_the_failure(two_engines):
    out = simulate_policy(two_engines, "pred", threshold=3, costs=COSTS, lead_time=2)
    assert out["unplanned_failures"] == 2          # alarm at cycle 3 + 2 cycles = failure at 5


def test_reactive_always_fails(two_engines):
    assert simulate_reactive(two_engines, COSTS)["cost_per_engine"] == 100


def test_fixed_age(two_engines):
    assert simulate_fixed_age(two_engines, 4, COSTS)["cost_per_engine"] == 11
    assert simulate_fixed_age(two_engines, 5, COSTS)["unplanned_failures"] == 2


def test_perfect_predictions_beat_the_other_strategies():
    df = pd.DataFrame([{"unit": u, "cycle": c, "pred": life - c}
                       for u, life in enumerate(range(130, 330, 10)) for c in range(1, life + 1)])
    cost = compare_strategies(df, "pred").set_index("strategy")["cost_per_engine"]
    assert cost["predictive"] < cost["fixed age"] < cost["reactive"]
