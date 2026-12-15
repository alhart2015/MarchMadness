"""Forecast path: trains only on seasons before the target."""
import numpy as np
import pytest

from src.features.stage1 import FeatureSet
from src.predict_season import forecast_pairwise
from tests.test_models.test_loso import SEASONS, TEAMS, SpyModel, _feature_set


def _future_season_fs():
    """The last season has feature rows but no tournament games yet."""
    fs = _feature_set()
    last = SEASONS[-1]
    return FeatureSet(fs.feature_matrix, fs.feature_cols,
                      fs.tourney[fs.tourney.Season != last], fs.regular_results,
                      fs.top_n_by_season), last


def test_trains_only_on_earlier_tournaments():
    fs = _feature_set()
    for target in SEASONS[1:]:
        spy = SpyModel()
        pw = forecast_pairwise(fs, spy, target, TEAMS)
        (call,) = spy.calls
        rows = call["rows"]
        assert set(rows.season[rows.is_tourney]) == {s for s in SEASONS if s < target}
        # plus regular seasons through the target's own; nothing later
        assert set(rows.season) == {s for s in SEASONS if s <= target}
        assert call["holdout"] == target
        assert len(pw) == len(TEAMS) * (len(TEAMS) - 1) // 2
        assert (pw.season == target).all()


def test_future_season_without_results():
    fs, target = _future_season_fs()
    spy = SpyModel()
    pw = forecast_pairwise(fs, spy, target, TEAMS)
    rows = spy.calls[0]["rows"]
    assert set(rows.season[rows.is_tourney]) == set(SEASONS[:-1])
    assert pw.p_a_wins.between(0, 1).all() and not np.isnan(pw.p_a_wins).any()


def test_rejects_missing_team_and_no_history():
    fs = _feature_set()
    with pytest.raises(ValueError, match="without a feature row"):
        forecast_pairwise(fs, SpyModel(), SEASONS[-1], TEAMS + [9999])
    with pytest.raises(ValueError, match="no seasons before"):
        forecast_pairwise(fs, SpyModel(), SEASONS[0], TEAMS)
