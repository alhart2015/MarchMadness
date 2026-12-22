"""The production stage-1 model ("v8"): a fixed logit blend (WEIGHTS) of
  - Stage1XGB: XGBoost, tuned per holdout, Platt-calibrated, seed-averaged;
  - MarginMLP (src/models/mlp.py): an antisymmetric MLP on point margin;
  - PretrainedMember (src/models/pretrain.py): an offense/defense network
    trained on every regular-season game;
  - another PretrainedMember (src/models/sequence.py): a network that reads
    each team's earlier games in order, trained on the same games.

Any model run through src.models.loso.run_loso implements one method:

    fit(rows: TrainingRows, holdout) -> object with predict_proba(X)

rows (src.models.loso.TrainingRows) holds the median-filled matchup diffs
X, labels y, weights, each row's season (use it as the group for any
internal CV or calibration: no fold may mix seasons), point margins,
which rows are tournament games, and the v4 row set for tuning. holdout is
the season being predicted. predict_proba(X) takes a DataFrame with X's
columns, indexed by (season, team_a, team_b), and returns an (n, 2) array.
"""
from __future__ import annotations

import json

import numpy as np

from src.models.train import _P_CLIP, train_seed_ensemble
from src.models.tuning import tune_hyperparameters

# One seed's bracket points vary by ~90 pts; averaging five removes most
# of that lottery (docs/notes/2026-12-14-loso-tuning-calibration-leak.md).
MODEL_VERSION = "v8"  # written into every forecast's manifest; bump with the model
STAGE1_SEEDS = [42, 43, 44, 45, 46]
TUNE_TRIALS = 30
TUNE_SEED = 42
# Stage1XGB, MarginMLP, offense/defense network, game-sequence network. The
# last two share the third that the first of them had in v6.
WEIGHTS = (1 / 3, 1 / 3, 1 / 6, 1 / 6)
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

    def fit(self, rows, holdout):
        if self.params_by_season is not None:
            params = self.params_by_season[int(holdout)]
        elif self.tune_trials:
            # Tuned on the v4 rows (rows.tune), not the full training set:
            # re-tuning on the full set scored worse (nn-loop idea 9).
            X, y, w, groups = rows.tune
            params = tune_hyperparameters(
                X, y, n_trials=self.tune_trials, random_seed=TUNE_SEED,
                sample_weight=w, groups=groups, n_jobs=self.n_threads,
            )
            self.tuned_params_[int(holdout)] = params
        else:
            params = self.params  # None -> train_model defaults (+ n_jobs)
        return train_seed_ensemble(
            rows.X, rows.y, seeds=self.seeds, xgb_params={**(params or {}), "n_jobs": self.n_threads},
            sample_weight=rows.weight, groups=rows.season, cal_mask=rows.is_tourney,
        )


class LogitBlend:
    """Fitted blend: sigmoid of the weighted mean of members' logits."""

    def __init__(self, members, weights):
        self.members = members
        self.weights = np.asarray(weights, dtype=float)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X) -> np.ndarray:
        z = 0.0
        for m, w in zip(self.members, self.weights):
            p = np.clip(m.predict_proba(X)[:, 1], _P_CLIP, 1 - _P_CLIP)
            z = z + w * np.log(p / (1 - p))
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


class Stage1Blend:
    """Fits each member on the same rows; predicts their fixed-weight logit
    average (weights are fixed, never fit to results). tuned_params_ is the
    tuning member's (Stage1XGB's)."""

    def __init__(self, members, weights=None):
        self.members = list(members)
        self.weights = list(weights or [1 / len(self.members)] * len(self.members))
        if len(self.weights) != len(self.members) or abs(sum(self.weights) - 1) > 1e-9:
            raise ValueError("one weight per member, summing to 1")

    @property
    def tuned_params_(self) -> dict:
        for m in self.members:
            if hasattr(m, "tuned_params_"):
                return m.tuned_params_
        return {}

    def fit(self, rows, holdout):
        return LogitBlend([m.fit(rows, holdout) for m in self.members], self.weights)


def v5_model(seeds=STAGE1_SEEDS, tune_trials: int | None = TUNE_TRIALS,
             params_by_season: dict[int, dict] | None = None) -> Stage1Blend:
    """50/50 Stage1XGB + MarginMLP: production until v6, now its baseline."""
    from src.models.mlp import MarginMLP
    return Stage1Blend([
        Stage1XGB(seeds=seeds, tune_trials=tune_trials, params_by_season=params_by_season),
        MarginMLP(seeds=seeds),
    ])


def production_model(pretrained, seeds=STAGE1_SEEDS, tune_trials: int | None = TUNE_TRIALS,
                     params_by_season: dict[int, dict] | None = None) -> Stage1Blend:
    """The production stage-1 model: Stage1XGB, MarginMLP and the two
    networks of `pretrained` (src.models.sequence.pretrained_members, same
    seeds), at WEIGHTS."""
    return Stage1Blend([*v5_model(seeds, tune_trials, params_by_season).members, *pretrained], WEIGHTS)
