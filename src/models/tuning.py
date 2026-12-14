"""Bayesian hyperparameter optimization via Optuna, with grouped CV."""

import logging

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from src.models.train import default_groups

logger = logging.getLogger(__name__)

# Suppress Optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_hyperparameters(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 50,
    random_seed: int = 42,
    sample_weight: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    n_jobs: int | None = None,
) -> dict:
    """Find XGBoost hyperparameters minimizing held-out log loss.

    Folds are GroupKFold over `groups` -- pass Season so no fold's model
    sees the season it is scored on. Default groups keep each mirrored
    pair of matchup rows in one fold. Models train with sample_weight;
    the objective scores only rows with weight >= 1.0 (tournament games)
    when weights are given, since those are what the model predicts.

    Callers evaluating with LOSO must tune inside each holdout (see
    src.models.stage1.Stage1XGB), never once on all seasons.

    n_jobs sets XGBoost threads per fit. Results depend on it (summation
    order), so fix it for reproducible tuning. It is not part of the
    returned params.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    groups = default_groups(len(y)) if groups is None else np.asarray(groups)
    score_mask = (w >= 1.0) if sample_weight is not None else np.ones(len(y), bool)
    folds = list(GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))).split(X, y, groups))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": random_seed,
            "eval_metric": "logloss",
        }
        if n_jobs is not None:
            params["n_jobs"] = n_jobs
        losses, sizes = [], []
        for train_idx, val_idx in folds:
            val_idx = val_idx[score_mask[val_idx]]
            if len(val_idx) == 0:
                continue
            model = xgb.XGBClassifier(**params)
            model.fit(X.iloc[train_idx], y.iloc[train_idx], sample_weight=w[train_idx])
            y_prob = model.predict_proba(X.iloc[val_idx])[:, 1]
            losses.append(log_loss(y.iloc[val_idx], y_prob, labels=[0, 1]))
            sizes.append(len(val_idx))
        return float(np.average(losses, weights=sizes))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_seed),
    )
    study.optimize(objective, n_trials=n_trials)

    logger.info("Best trial: log_loss=%.4f, params=%s", study.best_value, study.best_params)
    return study.best_params
