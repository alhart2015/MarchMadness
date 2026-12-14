"""The production stage-1 model: XGBoost, tuned per holdout, seed-averaged.

Any model run through src.models.loso.run_loso implements the same small
interface:

    fit(X, y, sample_weight, groups, holdout) -> object with predict_proba(X)

X holds the matchup feature diffs (median-filled), y the 0/1 labels,
sample_weight 1.0 for tournament rows and 0.25 for supplemental ones, and
groups the Season of each row (use it for any internal CV or calibration:
nothing fit for a holdout may mix seasons inside a fold). holdout is the
season being predicted, or None for the forward model.
"""
from __future__ import annotations

import json

from src.models.train import train_seed_ensemble
from src.models.tuning import tune_hyperparameters

# One seed's bracket points vary by ~90 pts; averaging five removes most
# of that lottery (docs/notes/2026-12-14-loso-tuning-calibration-leak.md).
STAGE1_SEEDS = [42, 43, 44, 45, 46]
TUNE_TRIALS = 30
TUNE_SEED = 42
# XGBoost threads per fit. Its results depend on thread count, and Optuna
# amplifies that into different hyperparameters, so this is fixed rather
# than left to the machine (it is what makes the build reproducible across
# hardware and across serial/parallel runs).
N_THREADS = 2


def load_params_by_season(text: str) -> dict[int, dict]:
    """Parse {"by_season": {"2003": {...}, ...}} into {2003: {...}}.

    Raises on a flat params dict: params shared across holdouts were tuned
    on the seasons being scored (the tuning leak).
    """
    obj = json.loads(text)
    if not isinstance(obj, dict) or "by_season" not in obj:
        raise ValueError(
            "params must be {\"by_season\": {season: params}} from "
            "src.build_stage1_pairwise; a single params dict leaks tuning "
            "across LOSO holdouts")
    return {int(k): v for k, v in obj["by_season"].items()}


def dump_params_by_season(params: dict[int, dict]) -> str:
    return json.dumps({"by_season": {str(k): v for k, v in sorted(params.items())}},
                      indent=2) + "\n"


class Stage1XGB:
    """Hyperparameters, in priority order: params_by_season[holdout] (from
    a previous nested run -- the leak-free fast path), else Optuna tuning on
    the training rows (tune_trials), else `params`."""

    def __init__(self, seeds=STAGE1_SEEDS, tune_trials: int | None = TUNE_TRIALS,
                 params_by_season: dict[int, dict] | None = None,
                 params: dict | None = None, n_threads: int = N_THREADS):
        self.seeds = list(seeds)
        self.n_threads = n_threads
        self.tune_trials = tune_trials
        self.params_by_season = params_by_season
        self.params = params
        self.tuned_params_: dict = {}

    def fit(self, X, y, sample_weight, groups, holdout=None):
        if self.params_by_season is not None:
            params = self.params_by_season[int(holdout)]
        elif self.tune_trials:
            params = tune_hyperparameters(
                X, y, n_trials=self.tune_trials, random_seed=TUNE_SEED,
                sample_weight=sample_weight, groups=groups, n_jobs=self.n_threads,
            )
            self.tuned_params_[holdout if holdout is None else int(holdout)] = params
        else:
            params = self.params  # None -> train_model defaults (+ n_jobs)
        return train_seed_ensemble(
            X, y, seeds=self.seeds, xgb_params={**(params or {}), "n_jobs": self.n_threads},
            sample_weight=sample_weight, groups=groups,
        )
