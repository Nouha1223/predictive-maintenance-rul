"""Translate predictions into a maintenance decision and its cost.

Three strategies are compared on complete run-to-failure trajectories:
 - reactive:   wait for the failure
 - fixed age:  replace every engine at the same age, whatever its condition
 - predictive: raise an alarm when the predicted RUL goes below a threshold

An alarm needs LEAD_TIME cycles of notice before the maintenance can take place, so an alarm
raised too close to the failure does not avoid it.
Costs and lead time are ILLUSTRATIVE assumptions, to replace with real figures.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

DEFAULT_COSTS = {"failure": 100_000, "maintenance": 20_000, "wasted_cycle": 200}
LEAD_TIME = 10
RUL_THRESHOLDS = range(10, 105, 5)
FIXED_AGES = range(80, 260, 5)


def _summary(life: pd.Series, stop: pd.Series, costs: dict | None) -> dict:
    """`stop` = cycle at which each engine is maintained (NaN = no maintenance planned)."""
    costs = costs or DEFAULT_COSTS
    avoided = stop < life                      # NaN compares as False: failure
    wasted = (life - stop)[avoided]
    n, failures = len(life), int((~avoided).sum())
    total = (failures * costs["failure"] + avoided.sum() * costs["maintenance"]
             + wasted.sum() * costs["wasted_cycle"])
    return {"engines": n, "unplanned_failures": failures,
            "avg_wasted_cycles": float(wasted.mean()) if len(wasted) else 0.0,
            "total_cost": float(total), "cost_per_engine": float(total / n)}


def simulate_policy(df: pd.DataFrame, pred_col: str, threshold: float,
                    costs: dict | None = None, lead_time: int = LEAD_TIME) -> dict:
    """Maintain `lead_time` cycles after the first prediction below `threshold`."""
    life = df.groupby("unit")["cycle"].max()
    alarm = df[df[pred_col] < threshold].groupby("unit")["cycle"].min().reindex(life.index)
    return {"threshold": threshold, **_summary(life, alarm + lead_time, costs)}


def simulate_fixed_age(df: pd.DataFrame, age: int, costs: dict | None = None) -> dict:
    """Maintain every engine at `age` cycles (planned in advance: no lead time needed)."""
    life = df.groupby("unit")["cycle"].max()
    return {"age": age, **_summary(life, pd.Series(float(age), index=life.index), costs)}


def simulate_reactive(df: pd.DataFrame, costs: dict | None = None) -> dict:
    life = df.groupby("unit")["cycle"].max()
    return _summary(life, pd.Series(np.nan, index=life.index), costs)


def compare_strategies(df: pd.DataFrame, pred_col: str, costs: dict | None = None,
                       lead_time: int = LEAD_TIME, n_splits: int = 5) -> pd.DataFrame:
    """Compare the strategies on engines that were NOT used to tune them.

    The best threshold (or age) is chosen on 4/5 of the engines and applied to the other 1/5.
    """
    folds = {"fixed age": [], "predictive": []}
    chosen = {"fixed age": [], "predictive": []}
    for tune, held in GroupKFold(n_splits=n_splits).split(df, groups=df["unit"]):
        tune, held = df.iloc[tune], df.iloc[held]
        age = min(FIXED_AGES, key=lambda a: simulate_fixed_age(tune, a, costs)["cost_per_engine"])
        thr = min(RUL_THRESHOLDS,
                  key=lambda t: simulate_policy(tune, pred_col, t, costs, lead_time)["cost_per_engine"])
        chosen["fixed age"].append(age)
        chosen["predictive"].append(thr)
        folds["fixed age"].append(simulate_fixed_age(held, age, costs))
        folds["predictive"].append(simulate_policy(held, pred_col, thr, costs, lead_time))

    rows = [{"strategy": "reactive", "setting": "-", **simulate_reactive(df, costs)}]
    for name, parts in folds.items():
        p = pd.DataFrame(parts)
        n, avoided = p["engines"].sum(), p["engines"] - p["unplanned_failures"]
        rows.append({"strategy": name, "setting": f"{min(chosen[name])}-{max(chosen[name])}",
                     "engines": n, "unplanned_failures": p["unplanned_failures"].sum(),
                     "avg_wasted_cycles": (p["avg_wasted_cycles"] * avoided).sum() / max(avoided.sum(), 1),
                     "total_cost": p["total_cost"].sum(), "cost_per_engine": p["total_cost"].sum() / n})
    return pd.DataFrame(rows)
