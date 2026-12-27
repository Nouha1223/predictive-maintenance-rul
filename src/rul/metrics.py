"""Evaluation metrics."""
import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 challenge score: predicting failure TOO LATE is penalised more than too early.

    d = pred - true.  d < 0 (early): exp(-d/13) - 1.  d >= 0 (late): exp(d/10) - 1.  Lower is better.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
