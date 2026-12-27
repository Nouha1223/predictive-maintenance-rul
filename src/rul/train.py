"""Reproducible training pipeline.

    python -m rul.train                 # compare all models, save the best one
    python -m rul.train --no-mlflow     # same, without experiment tracking

Model selection uses ONLY cross-validation on the training engines (GroupKFold by engine).
The test set is used once, at the end, to report the final score.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_val_predict

from rul import config
from rul.data import load_subset
from rul.features import add_features, feature_columns, last_cycle
from rul.metrics import mae, nasa_score, rmse
from rul.models import get_models


def cross_validate(model, X, y, groups, n_splits=config.N_SPLITS):
    """Out-of-fold predictions + RMSE per fold, folds split BY ENGINE (no leakage)."""
    cv = GroupKFold(n_splits=n_splits)
    oof = np.clip(cross_val_predict(clone(model), X, y, groups=groups, cv=cv, n_jobs=1), 0, None)
    fold_rmse = [rmse(y.iloc[va], oof[va]) for _, va in cv.split(X, y, groups)]
    return oof, fold_rmse


def run(subset=config.SUBSET, data_dir=config.DATA_DIR, use_mlflow=True, models=None):
    train, test, y_true = load_subset(subset, data_dir)
    y_test = np.minimum(y_true, config.RUL_CAP)   # same cap as the training target
    train = add_features(train)
    test_last = last_cycle(add_features(test))
    X, y, groups = train[feature_columns()], train["RUL"], train["unit"]
    X_test = test_last[feature_columns()]

    if use_mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
        mlflow.set_experiment(f"rul-{subset}")

    rows, oof_preds, fitted = [], {}, {}
    for name, model in (models or get_models()).items():
        oof, folds = cross_validate(model, X, y, groups)
        final = clone(model).fit(X, y)
        pred = np.clip(final.predict(X_test), 0, None)
        row = {"model": name,
               "cv_rmse_mean": np.mean(folds), "cv_rmse_std": np.std(folds),
               "test_rmse": rmse(y_test, pred), "test_mae": mae(y_test, pred),
               "test_nasa_score": nasa_score(y_test, pred),
               "test_rmse_uncapped": rmse(y_true, pred)}
        rows.append(row)
        oof_preds[name], fitted[name] = oof, final
        print(f"{name:24s} CV RMSE {row['cv_rmse_mean']:6.2f} ± {row['cv_rmse_std']:4.2f} | "
              f"test RMSE {row['test_rmse']:6.2f}")
        if use_mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, "subset": subset, "rul_cap": config.RUL_CAP,
                                   "window": config.WINDOW, "n_features": X.shape[1]})
                mlflow.log_params({k: v for k, v in final.get_params().items()
                                   if isinstance(v, (int, float, str, bool))})
                mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "model"})

    results = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    best = results.loc[0, "model"]           # chosen on CV, NOT on the test set
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[best], config.MODELS_DIR / "model.joblib", compress=3)
    results.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    oof_df = train[["unit", "cycle", "RUL"]].copy()
    for name, p in oof_preds.items():
        oof_df[f"pred_{name}"] = np.round(p, 2)
    oof_df.to_csv(config.REPORTS_DIR / "oof_predictions.csv", index=False)
    with open(config.MODELS_DIR / "model_card.json", "w") as f:
        json.dump({"model": best, "subset": subset, "features": feature_columns(),
                   "rul_cap": config.RUL_CAP, "metrics": results.iloc[0].drop("model").to_dict()},
                  f, indent=2, default=float)
    print(f"\nBest model (by CV): {best} -> saved to models/model.joblib")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", default=config.SUBSET)
    p.add_argument("--data-dir", default=str(config.DATA_DIR))
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args(argv)
    run(a.subset, a.data_dir, use_mlflow=not a.no_mlflow)


if __name__ == "__main__":
    main()
