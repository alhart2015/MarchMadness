"""Leave-one-season-out evaluation for any stage-1 model.

For each held-out tournament season S:
  1. training rows: tournament games from every other season (weight 1.0)
     plus late-season regular-season games between top-80 teams (0.25),
     from every season except S;
  2. NaNs in train and test are filled with the training medians;
  3. model.fit(X, y, sample_weight, groups=Season, holdout=S);
  4. predict S's tournament games (metrics) and every pair in S's field
     (the pairwise frame the bracket scorer and pool optimizer read).

Nothing fit for S sees S. The model interface is documented in
src/models/stage1.py.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src.config import first_season
from src.features.stage1 import SUPPLEMENTAL_WEIGHT, FeatureSet
from src.models.matchup import build_matchup_data, build_matchup_features, build_weighted_matchup_data, expand_feature_cols



@dataclass
class SeasonFit:
    holdout: int
    model: object
    medians: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    n_games: int


@dataclass
class LosoResult:
    pairwise: pd.DataFrame      # season, team_a, team_b, p_a_wins (team_a < team_b)
    per_season: pd.DataFrame    # season, log_loss, brier_score, accuracy, auc, n_games

    @property
    def pooled_log_loss(self) -> float:
        ps = self.per_season
        return float((ps.log_loss * ps.n_games).sum() / ps.n_games.sum())

    @property
    def pooled_accuracy(self) -> float:
        ps = self.per_season
        return float((ps.accuracy * ps.n_games).sum() / ps.n_games.sum())


def fit_on_seasons(fs: FeatureSet, model, train_seasons, holdout,
                   supplemental_weight: float = SUPPLEMENTAL_WEIGHT):
    """Fit `model` on tournament games and late-season regular-season games
    from `train_seasons` only. Returns (fitted model, training medians), or
    None when there are no training rows."""
    train_seasons = set(train_seasons)
    train_tourney = fs.tourney[fs.tourney["Season"].isin(train_seasons)]
    train_reg = fs.regular_results[fs.regular_results["Season"].isin(train_seasons)]
    train_top_ids = set()
    for s in train_tourney["Season"].unique():
        train_top_ids |= fs.top_n_by_season.get(int(s), set())
    X, y, w, groups = build_weighted_matchup_data(
        fs.feature_matrix, train_tourney, train_reg, fs.feature_cols,
        top_n_team_ids=train_top_ids,
        supplemental_weight=supplemental_weight, return_seasons=True,
    )
    if len(X) == 0:
        return None
    medians = X.median()
    fitted = model.fit(X.fillna(medians), y, sample_weight=w, groups=groups, holdout=holdout)
    return fitted, medians


def train_one_season(fs: FeatureSet, model, holdout: int,
                     supplemental_weight: float = SUPPLEMENTAL_WEIGHT) -> SeasonFit | None:
    """Fit `model` on every season but `holdout`; None if either side is empty."""
    test_tourney = fs.tourney[fs.tourney["Season"] == holdout]
    if len(test_tourney) == 0:
        return None
    X_test, y_test = build_matchup_data(fs.feature_matrix, test_tourney, fs.feature_cols)
    if len(X_test) == 0:
        return None
    seasons = set(fs.tourney["Season"].unique()) | set(fs.regular_results["Season"].unique())
    fit = fit_on_seasons(fs, model, seasons - {holdout}, holdout, supplemental_weight)
    if fit is None:
        return None
    fitted, medians = fit
    return SeasonFit(holdout, fitted, medians, X_test.fillna(medians), y_test, len(test_tourney))


def predict_field(fs: FeatureSet, fitted, medians: pd.Series, season: int,
                  team_ids) -> pd.DataFrame:
    """p(team_a beats team_b) for every pair (team_a < team_b) of `team_ids`
    that has a feature row in `season`."""
    fm = fs.feature_matrix[fs.feature_matrix["Season"] == season].set_index("TeamID")
    teams = [t for t in sorted(team_ids) if t in fm.index]
    rows, ids = [], []
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            a, b = teams[i], teams[j]
            rows.append(build_matchup_features(fm.loc[a, fs.feature_cols].values.astype(float),
                                               fm.loc[b, fs.feature_cols].values.astype(float)))
            ids.append((a, b))
    if not rows:
        return pd.DataFrame(columns=["season", "team_a", "team_b", "p_a_wins"])
    X = pd.DataFrame(rows, columns=expand_feature_cols(fs.feature_cols)).fillna(medians)
    return pd.DataFrame({
        "season": season,
        "team_a": [a for a, _ in ids],
        "team_b": [b for _, b in ids],
        "p_a_wins": fitted.predict_proba(X)[:, 1],
    })


def _season_metrics(fit: SeasonFit) -> dict:
    y_prob = fit.model.predict_proba(fit.X_test)[:, 1]
    y = fit.y_test
    try:
        auc = float(roc_auc_score(y, y_prob))
    except ValueError:
        auc = 0.5
    return {
        "season": fit.holdout,
        "log_loss": float(log_loss(y, y_prob)),
        "brier_score": float(np.mean((y_prob - y.values) ** 2)),
        "accuracy": float((y_prob.round() == y).mean()),
        "auc": auc,
        "n_games": fit.n_games,
    }


def _run_holdout(fs: FeatureSet, model, holdout, supplemental_weight):
    """(pairwise frame, metrics, params the model tuned) for one holdout,
    or None if it has no games."""
    fit = train_one_season(fs, model, holdout, supplemental_weight)
    if fit is None:
        return None
    games = fs.tourney[fs.tourney["Season"] == holdout]
    field = set(games["WTeamID"]) | set(games["LTeamID"])
    tuned = getattr(model, "tuned_params_", {}).get(int(holdout))
    return predict_field(fs, fit.model, fit.medians, holdout, field), _season_metrics(fit), tuned


# Worker state for parallel runs: the FeatureSet is sent once per process.
_WORKER_FS = None


def _init_worker(fs: FeatureSet) -> None:
    global _WORKER_FS
    _WORKER_FS = fs


def _run_holdout_in_worker(model, holdout, supplemental_weight):
    return _run_holdout(_WORKER_FS, model, holdout, supplemental_weight)


def default_n_jobs(n_holdouts: int, threads_per_job: int = 2) -> int:
    """One process per holdout, threads_per_job cores each, capped by the machine."""
    return max(1, min(n_holdouts, (os.cpu_count() or 2) // threads_per_job))


def run_loso(fs: FeatureSet, model, holdouts=None,
             supplemental_weight: float = SUPPLEMENTAL_WEIGHT,
             verbose: bool = True, n_jobs: int = 1) -> LosoResult:
    """LOSO over every tournament season from config first_season on (or
    just `holdouts`).

    n_jobs > 1 runs holdouts in parallel processes (holdouts are
    independent); the model controls its own threads (Stage1XGB.n_threads),
    so results do not depend on n_jobs. Params a model tunes
    (model.tuned_params_) are collected back into `model`.
    """
    seasons = [s for s in sorted(fs.tourney["Season"].unique()) if s >= first_season()]
    if holdouts is not None:
        seasons = [s for s in seasons if s in set(holdouts)]

    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=min(n_jobs, len(seasons)),
                                 initializer=_init_worker,
                                 initargs=(fs,)) as pool:
            futures = [pool.submit(_run_holdout_in_worker, model, h, supplemental_weight)
                       for h in seasons]
            outputs = []
            for h, f in zip(seasons, futures):
                outputs.append(f.result())
                if verbose and outputs[-1] is not None:
                    m = outputs[-1][1]
                    print(f"[loso] {h}: log loss {m['log_loss']:.4f}, acc {m['accuracy']:.3f}",
                          flush=True)
    else:
        outputs = []
        for h in seasons:
            outputs.append(_run_holdout(fs, model, h, supplemental_weight))
            if verbose and outputs[-1] is not None:
                m = outputs[-1][1]
                print(f"[loso] {h}: log loss {m['log_loss']:.4f}, acc {m['accuracy']:.3f}",
                      flush=True)

    frames, metrics = [], []
    for h, out in zip(seasons, outputs):
        if out is None:
            continue
        frame, m, tuned = out
        frames.append(frame)
        metrics.append(m)
        if tuned is not None and hasattr(model, "tuned_params_"):
            model.tuned_params_[int(h)] = tuned
    return LosoResult(pd.concat(frames, ignore_index=True), pd.DataFrame(metrics))
