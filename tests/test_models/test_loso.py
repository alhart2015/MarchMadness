"""Invariants of the model-agnostic LOSO harness (src/models/loso.py)."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.features.stage1 import FeatureSet
from src.models.loso import run_loso
from src.models.stage1 import Stage1XGB

SEASONS = [2003, 2004, 2005, 2006]
TEAMS = list(range(1101, 1109))


def _feature_set(nan_team=None):
    rng = np.random.default_rng(0)
    fm_rows, tourney, reg = [], [], []
    for s in SEASONS:
        strength = {t: rng.normal() for t in TEAMS}
        for t in TEAMS:
            fm_rows.append({"TeamID": t, "Season": s, "seed": 1, "f": strength[t],
                            "g": np.nan if (s, t) == nan_team else rng.normal()})
        for a, b in [(1101, 1102), (1103, 1104), (1105, 1106), (1107, 1108), (1101, 1103)]:
            w, l = (a, b) if strength[a] > strength[b] else (b, a)
            tourney.append({"Season": s, "DayNum": 136, "WTeamID": w, "LTeamID": l})
        for a, b in combinations(TEAMS[:4], 2):
            reg.append({"Season": s, "DayNum": 100, "WTeamID": a, "LTeamID": b})
    return FeatureSet(
        feature_matrix=pd.DataFrame(fm_rows), feature_cols=["f", "g"],
        tourney=pd.DataFrame(tourney), regular_results=pd.DataFrame(reg),
        top_n_by_season={s: set(TEAMS[:4]) for s in SEASONS},
    )


class SpyModel:
    """Records what fit() receives; predicts sigmoid(f_diff)."""

    def __init__(self):
        self.calls = []

    def fit(self, X, y, sample_weight, groups, holdout):
        self.calls.append({"holdout": holdout, "X": X.copy(), "w": np.asarray(sample_weight),
                           "groups": np.asarray(groups)})
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X["f_diff"].to_numpy()))
        return np.column_stack([1 - p, p])


def test_no_holdout_season_row_reaches_fit():
    spy = SpyModel()
    run_loso(_feature_set(), spy, verbose=False)
    assert [c["holdout"] for c in spy.calls] == SEASONS
    for c in spy.calls:
        assert c["holdout"] not in set(c["groups"])
        assert set(c["groups"]) == set(SEASONS) - {c["holdout"]}
        # tournament rows weight 1, supplemental late-season rows 0.25
        assert set(np.unique(c["w"])) == {1.0, 0.25}
        assert len(c["groups"]) == len(c["X"]) == len(c["w"])


def test_training_matrix_has_no_nans():
    spy = SpyModel()
    fs = _feature_set(nan_team=(2005, 1101))
    run_loso(fs, spy, holdouts=[2004], verbose=False)
    X = spy.calls[0]["X"]
    assert not X.isna().any().any()


def test_pairwise_covers_every_field_pair_once():
    res = run_loso(_feature_set(), SpyModel(), verbose=False)
    pw = res.pairwise
    assert list(pw.columns) == ["season", "team_a", "team_b", "p_a_wins"]
    for s in SEASONS:
        got = set(map(tuple, pw.loc[pw.season == s, ["team_a", "team_b"]].values))
        assert got == set(combinations(TEAMS, 2))
    assert not pw.duplicated(["season", "team_a", "team_b"]).any()
    assert pw.p_a_wins.between(0, 1).all()


def test_holdouts_restricts_seasons_and_metrics_come_from_the_model():
    res = run_loso(_feature_set(), SpyModel(), holdouts=[2004, 2006], verbose=False)
    assert list(res.per_season.season) == [2004, 2006]
    assert (res.per_season.n_games == 5).all()
    assert set(res.pairwise.season) == {2004, 2006}
    # sigmoid(f_diff) always favors the stronger team, the actual winner
    assert (res.per_season.accuracy == 1.0).all()
    assert res.pooled_log_loss == pytest.approx(res.per_season.log_loss.mean())


def test_stage1xgb_uses_each_holdouts_own_params(monkeypatch):
    import src.models.stage1 as stage1

    seen = []
    monkeypatch.setattr(stage1, "train_seed_ensemble",
                        lambda X, y, seeds, xgb_params, **kw: seen.append(xgb_params) or SpyModel())
    params = {s: {"max_depth": s - 2000} for s in SEASONS}
    run_loso(_feature_set(), Stage1XGB(params_by_season=params), verbose=False)
    assert seen == [{**params[s], "n_jobs": 2} for s in SEASONS]


def test_stage1xgb_pins_threads_for_tuning_and_fitting(monkeypatch):
    import src.models.stage1 as stage1

    tune_jobs, fit_params = [], []
    monkeypatch.setattr(stage1, "tune_hyperparameters",
                        lambda *a, n_jobs, **kw: tune_jobs.append(n_jobs) or {"max_depth": 3})
    monkeypatch.setattr(stage1, "train_seed_ensemble",
                        lambda X, y, seeds, xgb_params, **kw: fit_params.append(xgb_params) or SpyModel())
    run_loso(_feature_set(), Stage1XGB(tune_trials=2, n_threads=3), holdouts=[2004], verbose=False)
    assert tune_jobs == [3]
    assert fit_params == [{"max_depth": 3, "n_jobs": 3}]


def test_run_loso_leaves_xgboost_global_config_alone():
    import xgboost

    before = xgboost.get_config()
    run_loso(_feature_set(), SpyModel(), verbose=False)
    assert xgboost.get_config() == before


def test_without_drops_features_and_rejects_unknown():
    fs = _feature_set()
    assert fs.without(["g"]).feature_cols == ["f"]
    assert fs.feature_cols == ["f", "g"]  # original untouched
    with pytest.raises(ValueError, match="not stage-1 features"):
        fs.without(["nope"])


class FakeTuner(SpyModel):
    """Picklable model that 'tunes' a per-holdout param, like Stage1XGB."""

    def __init__(self):
        super().__init__()
        self.tuned_params_ = {}

    def fit(self, X, y, sample_weight, groups, holdout):
        self.tuned_params_[int(holdout)] = {"n_train_rows": len(X)}
        return self


def test_parallel_matches_serial_and_collects_tuned_params():
    fs = _feature_set()
    serial_model, parallel_model = FakeTuner(), FakeTuner()
    serial = run_loso(fs, serial_model, verbose=False)
    parallel = run_loso(fs, parallel_model, verbose=False, n_jobs=2)
    pd.testing.assert_frame_equal(serial.pairwise, parallel.pairwise)
    pd.testing.assert_frame_equal(serial.per_season, parallel.per_season)
    assert parallel_model.tuned_params_ == serial_model.tuned_params_
    assert set(parallel_model.tuned_params_) == set(SEASONS)
