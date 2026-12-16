"""Leave-one-season-out evaluation for any stage-1 model.

For each held-out tournament season S:
  1. training rows (training_rows): tournament games from every other
     season, plus every regular-season game between seeded teams from every
     season -- S's own included, since all of them precede its tournament;
     weighted by row kind and by distance from S;
  2. NaNs are filled with the training medians;
  3. model.fit(rows, holdout=S);
  4. predict S's tournament games (metrics) and every pair in S's field
     (the pairwise frame the bracket scorer and pool optimizer read).

No tournament game of S, and nothing after S's Selection Sunday, reaches
the fit. The model interface is documented in src/models/stage1.py.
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
from src.models.matchup import build_game_rows, build_matchup_features, expand_feature_cols

# Training seasons are weighted exp(-|season - target| / RECENCY_TAU)
# (docs/notes/2026-12-15-nn-loop.md, idea 10; tau fixed, not tuned).
RECENCY_TAU = 10.0
# The last regular-season DayNum (Selection Sunday); the tournament starts
# at 134. Target-season games after it never become training rows.
LAST_REGULAR_DAY = 132
# The v4 row set, still used for hyperparameter tuning: regular-season
# games from this day on, between teams in the training seasons' top-80.
TUNE_MIN_DAY = 90


@dataclass
class TrainingRows:
    """What a model's fit() receives. Arrays are row-aligned with X."""
    X: pd.DataFrame          # matchup diffs, median-filled
    y: pd.Series             # 1 if the row's team won
    weight: np.ndarray       # row kind x recency
    season: np.ndarray       # group for any internal CV or calibration
    margin: np.ndarray       # points, from the row team's side
    is_tourney: np.ndarray   # tournament rows: the rows to calibrate and score on
    # The v4 rows (tournament + late-season top-80 games of the training
    # seasons, weights 1 / supplemental, filled with their own medians) as
    # (X, y, weight, season): hyperparameters are tuned on these.
    tune: tuple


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


def training_rows(fs: FeatureSet, train_seasons, target: int,
                  supplemental_weight: float = SUPPLEMENTAL_WEIGHT,
                  recency_tau: float | None = RECENCY_TAU):
    """(TrainingRows, medians) for predicting `target`'s tournament, or None
    when there are no training rows.

    Rows: tournament games of `train_seasons` (weight 1) and every
    regular-season game between seeded teams of `train_seasons` and of
    `target` itself up to Selection Sunday (weight supplemental_weight);
    each times exp(-|season - target| / recency_tau).
    """
    train_seasons = {int(s) for s in train_seasons}
    if target in train_seasons:
        raise ValueError(f"target season {target} cannot be a training season")
    tourney = fs.tourney[fs.tourney["Season"].isin(train_seasons)]
    reg = fs.regular_results
    reg = reg[reg["Season"].isin(train_seasons)
              | ((reg["Season"] == target) & (reg["DayNum"] <= LAST_REGULAR_DAY))]
    t = build_game_rows(fs.feature_matrix, tourney, fs.feature_cols)
    r = build_game_rows(fs.feature_matrix, reg, fs.feature_cols)
    if len(t["y"]) + len(r["y"]) == 0:
        return None

    X_raw = pd.concat([t["X"], r["X"]], ignore_index=True)
    y = pd.Series(np.concatenate([t["y"], r["y"]]), name="win")
    season = np.concatenate([t["season"], r["season"]])
    is_tourney = np.r_[np.ones(len(t["y"]), bool), np.zeros(len(r["y"]), bool)]
    base_w = np.where(is_tourney, 1.0, supplemental_weight)
    weight = base_w * (np.exp(-np.abs(season - target) / recency_tau) if recency_tau else 1.0)
    margin = np.concatenate([t["margin"], r["margin"]])
    if np.isnan(margin).any():
        raise ValueError("training games without scores (WScore/LScore)")

    # v4 rows, in v4 order (tournament, then supplemental), for tuning
    top = set()
    for s in tourney["Season"].unique():
        top |= fs.top_n_by_season.get(int(s), set())
    team_a = np.concatenate([t["team_a"], r["team_a"]])
    team_b = np.concatenate([t["team_b"], r["team_b"]])
    day = np.concatenate([t["day"], r["day"]])
    tune_mask = is_tourney | (np.isin(season, list(train_seasons)) & (day >= TUNE_MIN_DAY)
                              & np.isin(team_a, list(top)) & np.isin(team_b, list(top)))
    X_tune = X_raw[tune_mask].reset_index(drop=True)
    tune = (X_tune.fillna(X_tune.median()), y[tune_mask].reset_index(drop=True),
            base_w[tune_mask], season[tune_mask])

    medians = X_raw.median()
    rows = TrainingRows(X_raw.fillna(medians), y, weight, season, margin, is_tourney, tune)
    return rows, medians


def fit_on_seasons(fs: FeatureSet, model, train_seasons, holdout,
                   supplemental_weight: float = SUPPLEMENTAL_WEIGHT):
    """Fit `model` on training_rows(fs, train_seasons, holdout). Returns
    (fitted model, training medians), or None when there are no rows."""
    built = training_rows(fs, train_seasons, holdout, supplemental_weight)
    if built is None:
        return None
    rows, medians = built
    return model.fit(rows, holdout=holdout), medians


def train_one_season(fs: FeatureSet, model, holdout: int,
                     supplemental_weight: float = SUPPLEMENTAL_WEIGHT) -> SeasonFit | None:
    """Fit `model` on every season but `holdout`; None if either side is empty."""
    test_tourney = fs.tourney[fs.tourney["Season"] == holdout]
    if len(test_tourney) == 0:
        return None
    t = build_game_rows(fs.feature_matrix, test_tourney, fs.feature_cols)
    if len(t["y"]) == 0:
        return None
    X_test = t["X"].set_index(_matchup_index(t["season"], t["team_a"], t["team_b"]))
    seasons = set(fs.tourney["Season"].unique()) | set(fs.regular_results["Season"].unique())
    fit = fit_on_seasons(fs, model, seasons - {holdout}, holdout, supplemental_weight)
    if fit is None:
        return None
    fitted, medians = fit
    return SeasonFit(holdout, fitted, medians, X_test.fillna(medians), pd.Series(t["y"], name="win"), len(test_tourney))


def _matchup_index(season, team_a, team_b) -> pd.MultiIndex:
    """Row labels of every X given to predict_proba: a model that rates
    teams itself (PretrainedMember) finds them here."""
    return pd.MultiIndex.from_arrays([season, team_a, team_b], names=["season", "team_a", "team_b"])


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
    index = _matchup_index([season] * len(ids), *zip(*ids))
    X = pd.DataFrame(rows, columns=expand_feature_cols(fs.feature_cols), index=index).fillna(medians)
    return pd.DataFrame({
        "season": season,
        "team_a": [a for a, _ in ids],
        "team_b": [b for _, b in ids],
        "p_a_wins": np.asarray(fitted.predict_proba(X))[:, 1],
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
        "accuracy": float((y_prob.round() == y.values).mean()),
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
