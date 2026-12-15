"""Invariants of the model-agnostic LOSO harness (src/models/loso.py)."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.features.stage1 import FeatureSet
from src.models.loso import LAST_REGULAR_DAY, RECENCY_TAU, run_loso, training_rows
from src.models.stage1 import Stage1XGB

SEASONS = [2003, 2004, 2005, 2006]
TEAMS = list(range(1101, 1109))


# Regular-season games: early ones between any first-four teams, a late one
# between the top-80 teams (1101, 1102), and one dated after Selection
# Sunday (a guard case: real regular seasons end at LAST_REGULAR_DAY).
REG_DAYS = {(1101, 1102): 100, (1101, 1103): 40, (1101, 1104): 40,
            (1102, 1103): 40, (1102, 1104): 40, (1103, 1104): LAST_REGULAR_DAY + 3}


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
            tourney.append({"Season": s, "DayNum": 136, "WTeamID": w, "LTeamID": l,
                            "WScore": 70, "LScore": 60})
        for a, b in combinations(TEAMS[:4], 2):
            reg.append({"Season": s, "DayNum": REG_DAYS[(a, b)], "WTeamID": a, "LTeamID": b,
                        "WScore": 80, "LScore": 75})
    return FeatureSet(
        feature_matrix=pd.DataFrame(fm_rows), feature_cols=["f", "g"],
        tourney=pd.DataFrame(tourney), regular_results=pd.DataFrame(reg),
        top_n_by_season={s: set(TEAMS[:2]) for s in SEASONS},
    )


class SpyModel:
    """Records what fit() receives; predicts sigmoid(f_diff)."""

    def __init__(self):
        self.calls = []

    def fit(self, rows, holdout):
        self.calls.append({"holdout": holdout, "rows": rows, "X": rows.X.copy(),
                           "w": rows.weight, "groups": rows.season})
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X["f_diff"].to_numpy()))
        return np.column_stack([1 - p, p])


def test_no_holdout_tournament_row_reaches_fit():
    spy = SpyModel()
    run_loso(_feature_set(), spy, verbose=False)
    assert [c["holdout"] for c in spy.calls] == SEASONS
    for c in spy.calls:
        rows, h = c["rows"], c["holdout"]
        assert h not in set(rows.season[rows.is_tourney])
        assert set(rows.season[rows.is_tourney]) == set(SEASONS) - {h}
        assert len(rows.season) == len(rows.X) == len(rows.weight) == len(rows.y) \
            == len(rows.margin) == len(rows.is_tourney)
        # the holdout's own regular season is in, up to Selection Sunday only:
        # 5 games before LAST_REGULAR_DAY, two rows each
        assert (rows.season == h).sum() == 10
        # tuning rows are the v4 set: no holdout rows at all, and only
        # late-season games between top-80 teams besides the tournament
        X_t, y_t, w_t, s_t = rows.tune
        assert h not in set(s_t)
        assert len(X_t) == len(y_t) == len(w_t) == len(s_t)
        n_tourney = rows.is_tourney.sum()
        assert len(s_t) == n_tourney + 2 * (len(SEASONS) - 1)
        assert set(np.unique(w_t)) == {1.0, 0.25}


def test_weights_are_row_kind_times_recency():
    fs = _feature_set()
    h = 2004
    rows, _ = training_rows(fs, set(SEASONS) - {h}, h)
    recency = np.exp(-np.abs(rows.season - h) / RECENCY_TAU)
    expected = np.where(rows.is_tourney, 1.0, 0.25) * recency
    np.testing.assert_allclose(rows.weight, expected)
    # margins are from the row team's side
    assert set(rows.margin[rows.is_tourney]) == {10.0, -10.0}
    np.testing.assert_array_equal(np.sign(rows.margin), np.where(rows.y == 1, 1, -1))


def test_training_rows_reject_target_as_training_season():
    fs = _feature_set()
    with pytest.raises(ValueError, match="cannot be a training season"):
        training_rows(fs, SEASONS, 2004)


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

    tune_jobs, tune_rows, fit_params = [], [], []
    monkeypatch.setattr(stage1, "tune_hyperparameters",
                        lambda X, *a, n_jobs, **kw: tune_jobs.append(n_jobs) or tune_rows.append(len(X))
                        or {"max_depth": 3})
    monkeypatch.setattr(stage1, "train_seed_ensemble",
                        lambda X, y, seeds, xgb_params, **kw: fit_params.append(xgb_params) or SpyModel())
    run_loso(_feature_set(), Stage1XGB(tune_trials=2, n_threads=3), holdouts=[2004], verbose=False)
    assert tune_jobs == [3]
    assert fit_params == [{"max_depth": 3, "n_jobs": 3}]
    # tuned on the v4 rows, fit on all rows
    rows, _ = training_rows(_feature_set(), set(SEASONS) - {2004}, 2004)
    assert tune_rows == [len(rows.tune[0])] and len(rows.tune[0]) < len(rows.X)


def test_stage1xgb_calibrates_on_tournament_rows(monkeypatch):
    import src.models.stage1 as stage1

    seen = []
    monkeypatch.setattr(stage1, "train_seed_ensemble",
                        lambda X, y, seeds, xgb_params, **kw: seen.append(kw) or SpyModel())
    run_loso(_feature_set(), Stage1XGB(params_by_season={2004: {}}), holdouts=[2004], verbose=False)
    rows, _ = training_rows(_feature_set(), set(SEASONS) - {2004}, 2004)
    np.testing.assert_array_equal(seen[0]["cal_mask"], rows.is_tourney)
    np.testing.assert_array_equal(seen[0]["groups"], rows.season)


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

    def fit(self, rows, holdout):
        self.tuned_params_[int(holdout)] = {"n_train_rows": len(rows.X)}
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
