"""Feature engineering. Everything is computed PER ENGINE and only from the past."""
import pandas as pd

from rul.config import DROP_SENSORS, SLOPE_LAG, WINDOW


def sensor_columns() -> list[str]:
    return [f"s{i}" for i in range(1, 22) if f"s{i}" not in DROP_SENSORS]


def add_features(df: pd.DataFrame, window: int = WINDOW, slope_lag: int = SLOPE_LAG) -> pd.DataFrame:
    """Rolling mean, rolling std and trend of each useful sensor.

    Only past and current cycles are used (no look-ahead), so the same function
    works in training and in production, one cycle at a time.
    """
    out = df.sort_values(["unit", "cycle"]).copy()
    g = out.groupby("unit")
    new = {}
    for s in sensor_columns():
        new[f"{s}_mean"] = g[s].transform(lambda x: x.rolling(window, min_periods=1).mean())
        new[f"{s}_std"] = g[s].transform(lambda x: x.rolling(window, min_periods=1).std()).fillna(0)
        new[f"{s}_slope"] = g[s].diff(slope_lag).fillna(0) / slope_lag
    return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)


def feature_columns() -> list[str]:
    cols = ["cycle"]
    for s in sensor_columns():
        cols += [s, f"{s}_mean", f"{s}_std", f"{s}_slope"]
    return cols


def last_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: its most recent cycle (what we predict on in real life)."""
    return df.sort_values("cycle").groupby("unit").tail(1).sort_values("unit")
