"""XGBoost model training with leak-free Platt calibration."""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

logger = logging.getLogger(__name__)

DEFAULT_XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
}
_P_CLIP = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _P_CLIP, 1 - _P_CLIP)
    return np.log(p / (1 - p))


def default_groups(n_rows: int) -> np.ndarray:
    """Mirrored-pair groups: rows 2k and 2k+1 are one game seen from both
    sides (build_matchup_data convention) and must share a CV fold."""
    return np.arange(n_rows) // 2


class PlattCalibratedXGB:
    """Weighted XGB model plus a Platt map fit on out-of-fold predictions.

    predict_proba matches the sklearn classifier contract (n x 2 array).
    The map is p -> sigmoid(a * logit(p) + b); a=1, b=0 is the identity.
    """

    def __init__(self, base_model: xgb.XGBClassifier, a: float = 1.0, b: float = 0.0):
        self.base_model = base_model
        self.a = float(a)
        self.b = float(b)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        p = 1.0 / (1.0 + np.exp(-(self.a * _logit(raw) + self.b)))
        return np.column_stack([1.0 - p, p])


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    random_seed: int = 42,
    xgb_params: dict | None = None,
    sample_weight: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    calibrate: bool = True,
    n_cal_splits: int = 5,
    cal_mask: np.ndarray | None = None,
) -> PlattCalibratedXGB:
    """Train a weighted XGBoost classifier with leak-free Platt calibration.

    The returned model predicts with the XGB model fit on ALL rows (with
    sample_weight). Platt scaling is fit on out-of-fold predictions for the
    calibration rows -- `cal_mask` if given (pass the tournament rows),
    else rows with weight >= 1.0 when weights are given, else all rows --
    from models trained the same way on the
    other folds. Folds are GroupKFold over `groups`; pass Season so an
    out-of-fold prediction never comes from a model that saw that season.
    Default groups keep each mirrored pair of rows in one fold.
    """
    params = {**DEFAULT_XGB_PARAMS, "random_state": random_seed}
    if xgb_params:
        params.update(xgb_params)

    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    groups = default_groups(len(y)) if groups is None else np.asarray(groups)
    if not (len(X) == len(y) == len(w) == len(groups)):
        raise ValueError("X, y, sample_weight and groups must have equal length")

    base_model = xgb.XGBClassifier(**params)
    base_model.fit(X, y, sample_weight=w)
    if not calibrate:
        return PlattCalibratedXGB(base_model)

    if cal_mask is not None:
        cal_mask = np.asarray(cal_mask, dtype=bool)
        if len(cal_mask) != len(y):
            raise ValueError("cal_mask must have one entry per row")
    elif sample_weight is not None:
        cal_mask = w >= 1.0
    else:
        cal_mask = np.ones(len(y), bool)
    n_splits = min(n_cal_splits, len(np.unique(groups[cal_mask])))
    if n_splits < 2:
        logger.warning("Too few calibration groups (%d); returning uncalibrated model", n_splits)
        return PlattCalibratedXGB(base_model)

    oof = np.full(len(y), np.nan)
    for train_idx, val_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        val_cal = val_idx[cal_mask[val_idx]]
        if len(val_cal) == 0:
            continue
        fold_model = xgb.XGBClassifier(**params)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx], sample_weight=w[train_idx])
        oof[val_cal] = fold_model.predict_proba(X.iloc[val_cal])[:, 1]

    # Slope-only Platt: calibration rows are mirrored pairs with opposite
    # labels, so the only honest intercept is 0; fitting one would just
    # tilt every prediction toward whichever side is listed first.
    has_oof = cal_mask & ~np.isnan(oof)
    platt = LogisticRegression(C=1e6, fit_intercept=False)
    platt.fit(_logit(oof[has_oof]).reshape(-1, 1), y[has_oof])
    model = PlattCalibratedXGB(base_model, a=platt.coef_[0, 0])
    logger.info(
        "Model trained: %d rows, %d calibration rows, Platt slope a=%.3f",
        len(X), int(has_oof.sum()), model.a,
    )
    return model


class SeedEnsemble:
    """Mean of member models' probabilities (members differ only in seed).

    A single XGB seed's subsampling decides close games, so its bracket
    picks are partly a lottery; averaging seeds removes that variance.
    """

    def __init__(self, members: list):
        if not members:
            raise ValueError("SeedEnsemble needs at least one member")
        self.members = members
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)


def train_seed_ensemble(X, y, seeds, **train_kwargs) -> SeedEnsemble:
    """train_model once per seed with identical params; average predictions.

    Tune hyperparameters once before calling this -- only the XGB fit's
    row/column subsampling depends on the seed.
    """
    return SeedEnsemble([train_model(X, y, random_seed=s, **train_kwargs) for s in seeds])


def predict_matchup(model: PlattCalibratedXGB, X: pd.DataFrame) -> float:
    """Predict P(team A wins) for a single matchup feature vector."""
    proba = model.predict_proba(X)
    return float(proba[0, 1])


def save_model(
    model: PlattCalibratedXGB,
    output_dir: str,
    config: dict,
    feature_cols: list[str],
    seasons: list[int],
) -> Path:
    """Save model + metadata sidecar JSON."""
    import joblib

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    config_hash = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    year = max(seasons)
    model_name = f"xgb_{year}_{config_hash}"

    model_path = output_path / f"{model_name}.pkl"
    meta_path = output_path / f"{model_name}_meta.json"

    joblib.dump(model, model_path)

    meta = {
        "training_date": datetime.now().isoformat(),
        "config_hash": config_hash,
        "seasons": seasons,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Model saved: %s", model_path)
    return model_path
