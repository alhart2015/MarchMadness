"""Tests for model training and calibration."""

import numpy as np
import pandas as pd
import pytest

from src.models.train import train_model, predict_matchup


@pytest.fixture
def training_data():
    """Synthetic matchup data with clear signal."""
    np.random.seed(42)
    n = 200
    # Feature: positive = team A is stronger
    X = pd.DataFrame({
        "adj_em": np.random.randn(n) * 10,
        "seed": np.random.randn(n) * 3,
    })
    # Label: team A wins when features are positive (with noise)
    y = pd.Series((X["adj_em"] + np.random.randn(n) * 3 > 0).astype(int), name="win")
    return X, y


def test_train_model_returns_pipeline(training_data):
    X, y = training_data
    model = train_model(X, y, random_seed=42)
    assert hasattr(model, "predict_proba")


def test_predict_matchup_returns_probability(training_data):
    X, y = training_data
    model = train_model(X, y, random_seed=42)
    prob = predict_matchup(model, X.iloc[[0]])
    assert 0.0 <= prob <= 1.0


def test_model_predicts_strong_team_wins(training_data):
    X, y = training_data
    model = train_model(X, y, random_seed=42)
    # Very strong team A: should have high win prob
    strong = pd.DataFrame({"adj_em": [25.0], "seed": [-5.0]})
    prob = predict_matchup(model, strong)
    assert prob > 0.7

    # Very weak team A: should have low win prob
    weak = pd.DataFrame({"adj_em": [-25.0], "seed": [5.0]})
    prob = predict_matchup(model, weak)
    assert prob < 0.3


def test_train_model_with_sample_weights(training_data):
    X, y = training_data
    weights = np.ones(len(y))
    weights[:len(y)//2] = 0.25  # first half weighted lower
    model = train_model(X, y, sample_weight=weights)
    assert hasattr(model, "predict_proba")


def test_weighted_training_rows_reach_the_prediction_model():
    """Regression: CalibratedClassifierCV used to refit the model on the
    tournament (calibration) rows only, silently discarding every
    weighted supplemental row. A signal present only in supplemental rows
    must move predictions."""
    rng = np.random.default_rng(0)
    n_sup, n_t = 4000, 400
    X = pd.DataFrame(rng.normal(size=(n_sup + n_t, 2)), columns=["sup_signal", "tourney_signal"])
    y = pd.Series(np.r_[X.sup_signal[:n_sup] > 0, X.tourney_signal[n_sup:] > 0].astype(int))
    w = np.r_[np.full(n_sup, 0.25), np.ones(n_t)]

    model = train_model(X, y, xgb_params={"n_estimators": 50}, sample_weight=w)
    probe = pd.DataFrame({"sup_signal": [3.0, -3.0], "tourney_signal": [0.0, 0.0]})
    p_hi, p_lo = model.predict_proba(probe)[:, 1]
    # Broken code gave a gap of ~0.005; fixed code ~0.23 after calibration.
    assert p_hi - p_lo > 0.1


def test_calibration_uses_honest_out_of_fold_predictions():
    """Labels that are pure per-season noise can only be memorized. With
    season-grouped folds the out-of-fold predictions are uninformative, so
    Platt must shrink toward 0.5 (slope < 1). A leaky split (folds that
    share seasons) would see 'perfect' OOF predictions and sharpen instead."""
    rng = np.random.default_rng(1)
    n_seasons, rows_per = 20, 40
    seasons = np.repeat(np.arange(n_seasons), rows_per)
    season_id_feature = rng.normal(size=n_seasons)[seasons]   # identifies the season
    y = pd.Series(rng.integers(0, 2, n_seasons)[seasons])     # label = season coin flip
    X = pd.DataFrame({"season_id": season_id_feature, "noise": rng.normal(size=len(y))})

    model = train_model(X, y, xgb_params={"n_estimators": 100}, groups=seasons)
    assert model.a < 1.0


def test_calibrate_false_returns_identity_map():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"f": rng.normal(size=200)})
    y = pd.Series((X.f > 0).astype(int))
    model = train_model(X, y, xgb_params={"n_estimators": 20}, calibrate=False)
    raw = model.base_model.predict_proba(X)[:, 1]
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], raw, rtol=1e-6, atol=1e-6)


def test_seed_ensemble_averages_member_probabilities():
    from src.models.train import train_seed_ensemble

    rng = np.random.default_rng(3)
    X = pd.DataFrame({"f": rng.normal(size=300), "g": rng.normal(size=300)})
    y = pd.Series((X.f + rng.normal(size=300) > 0).astype(int))
    params = {"n_estimators": 30, "subsample": 0.7, "colsample_bytree": 0.7}

    ens = train_seed_ensemble(X, y, seeds=[1, 2, 3], xgb_params=params)
    members = [train_model(X, y, random_seed=s, xgb_params=params) for s in (1, 2, 3)]
    expected = np.mean([m.predict_proba(X)[:, 1] for m in members], axis=0)
    np.testing.assert_allclose(ens.predict_proba(X)[:, 1], expected, rtol=1e-6)
    # Seeds must actually differ, or averaging is a no-op.
    assert not np.allclose(members[0].predict_proba(X), members[1].predict_proba(X))


def test_load_params_by_season_accepts_per_holdout_and_refuses_shared():
    from src.models.stage1 import dump_params_by_season, load_params_by_season

    out = load_params_by_season('{"by_season": {"2003": {"max_depth": 3}}}')
    assert out == {2003: {"max_depth": 3}}
    with pytest.raises(ValueError, match="leaks tuning"):
        load_params_by_season('{"max_depth": 3, "n_estimators": 300}')
    params = {2004: {"max_depth": 2}, 2003: {"max_depth": 3}}
    assert load_params_by_season(dump_params_by_season(params)) == params


def test_cal_mask_selects_calibration_rows(training_data, monkeypatch):
    """An explicit cal_mask replaces the weight >= 1.0 rule (recency
    weighting leaves no row at weight 1.0)."""
    import src.models.train as train

    X, y = training_data
    w = np.full(len(y), 0.5)
    groups = np.arange(len(y)) % 10
    # weight rule: no row >= 1.0 -> uncalibrated (identity map)
    assert train_model(X, y, sample_weight=w, groups=groups).a == 1.0
    mask = np.zeros(len(y), bool)
    mask[::2] = True
    fitted = []
    real = train.LogisticRegression

    class Spy(real):
        def fit(self, Xc, yc, *a, **k):
            fitted.append(len(yc))
            return super().fit(Xc, yc, *a, **k)

    monkeypatch.setattr(train, "LogisticRegression", Spy)
    model = train_model(X, y, sample_weight=w, groups=groups, cal_mask=mask)
    assert fitted == [mask.sum()]
    assert model.a != 1.0
    with pytest.raises(ValueError, match="cal_mask"):
        train_model(X, y, sample_weight=w, groups=groups, cal_mask=mask[:-1])
