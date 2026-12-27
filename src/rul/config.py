"""All settings in one place: change them here, not in the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SUBSET = "FD001"
COLUMNS = (["unit", "cycle", "setting_1", "setting_2", "setting_3"]
           + [f"s{i}" for i in range(1, 22)])

# Constant sensors in FD001 (checked in notebooks/01_eda.ipynb)
DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]

RUL_CAP = 125        # an engine far from failure looks healthy: cap the target
WINDOW = 10          # rolling window (cycles)
SLOPE_LAG = 5        # cycles used to compute the sensor trend
N_SPLITS = 5         # GroupKFold folds
RANDOM_STATE = 42

# Alert levels (cycles). 25 is the cheapest threshold in notebook 02; 30 keeps a small safety margin.
ALERT_RED = 30
ALERT_ORANGE = 70
