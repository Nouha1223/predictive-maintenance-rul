"""Loading the raw C-MAPSS files and building the training target."""
from pathlib import Path

import pandas as pd

from rul.config import COLUMNS, DATA_DIR, RUL_CAP, SUBSET


def load_cmapss(path) -> pd.DataFrame:
    """Read a C-MAPSS .txt file (no header, space separated)."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS
    return df


def add_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Target = cycles left before failure (train set: last cycle = failure)."""
    out = df.copy()
    max_cycle = out.groupby("unit")["cycle"].transform("max")
    out["RUL"] = max_cycle - out["cycle"]
    if cap is not None:
        out["RUL"] = out["RUL"].clip(upper=cap)
    return out


def load_subset(subset: str = SUBSET, data_dir: Path = DATA_DIR):
    """Return (train with capped RUL, test, true uncapped RUL of each test engine)."""
    data_dir = Path(data_dir)
    train = add_rul(load_cmapss(data_dir / f"train_{subset}.txt"))
    test = load_cmapss(data_dir / f"test_{subset}.txt")
    y_test = pd.read_csv(data_dir / f"RUL_{subset}.txt", header=None).iloc[:, 0]
    return train, test, y_test.to_numpy()
