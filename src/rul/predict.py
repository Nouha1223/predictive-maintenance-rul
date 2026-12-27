"""Prediction helpers shared by the app and the API."""
from pathlib import Path

import joblib
import pandas as pd

from rul.config import ALERT_ORANGE, ALERT_RED, MODELS_DIR
from rul.features import add_features, feature_columns


def load_model(path: Path | str = MODELS_DIR / "model.joblib"):
    return joblib.load(path)


def predict_rul(model, history: pd.DataFrame) -> float:
    """Predict the RUL of ONE engine from its history (one row per cycle, raw sensors)."""
    h = history.copy()
    if "unit" not in h:
        h["unit"] = 0
    feats = add_features(h)
    pred = float(model.predict(feats[feature_columns()].tail(1))[0])
    return max(pred, 0.0)


def alert_level(rul: float) -> str:
    if rul < ALERT_RED:
        return "red"
    if rul < ALERT_ORANGE:
        return "orange"
    return "green"
