"""Candidate models. Add yours here and they are automatically compared by train.py."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rul.config import RANDOM_STATE


def get_models() -> dict:
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_leaf=10,
            n_jobs=-1, random_state=RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_depth=6, random_state=RANDOM_STATE),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=200, max_depth=14, min_samples_leaf=5,
            n_jobs=-1, random_state=RANDOM_STATE),
    }
