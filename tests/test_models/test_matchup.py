"""Tests for matchup training data construction."""

import pandas as pd
import pytest

from src.models.matchup import build_matchup_data, build_weighted_matchup_data

FEATURE_COLS = ["adj_em", "adj_oe", "adj_de", "seed"]


@pytest.fixture
def feature_matrix():
    return pd.DataFrame({
        "TeamID": [1, 2, 3, 4],
        "Season": [2023, 2023, 2023, 2023],
        "adj_em": [20.0, 12.0, 3.0, -8.0],
        "adj_oe": [115.0, 110.0, 105.0, 100.0],
        "adj_de": [95.0, 98.0, 102.0, 108.0],
        "seed": [1, 2, 3, 4],
    })


@pytest.fixture
def tourney_results():
    return pd.DataFrame({
        "Season": [2023, 2023],
        "WTeamID": [1, 2],
        "LTeamID": [4, 3],
    })


def test_build_matchup_data_symmetric(feature_matrix, tourney_results):
    X, y = build_matchup_data(feature_matrix, tourney_results, FEATURE_COLS)
    # 2 games * 2 (symmetric) = 4 rows
    assert len(X) == 4
    assert len(y) == 4


def test_build_matchup_data_labels(feature_matrix, tourney_results):
    X, y = build_matchup_data(feature_matrix, tourney_results, FEATURE_COLS)
    # Half should be wins (1), half losses (0)
    assert y.sum() == 2
    assert (y == 0).sum() == 2


def test_build_matchup_data_feature_differences(feature_matrix, tourney_results):
    X, y = build_matchup_data(feature_matrix, tourney_results, FEATURE_COLS)
    # First row: team 1 vs team 4 (winner perspective)
    # adj_em diff should be 20 - (-8) = 28
    first_win_row = X[y == 1].iloc[0]
    assert abs(first_win_row["adj_em_diff"]) > 0  # non-zero difference


def test_weighted_matchup_data_has_weights(feature_matrix, tourney_results):
    """Uses existing fixtures. Creates minimal regular season data."""
    import numpy as np

    regular_results = tourney_results.copy()
    regular_results["DayNum"] = 100  # late-season
    top_ids = set(tourney_results["WTeamID"].tolist() + tourney_results["LTeamID"].tolist())

    X, y, w = build_weighted_matchup_data(
        feature_matrix, tourney_results,
        regular_results, FEATURE_COLS,
        top_n_team_ids=top_ids,
        supplemental_weight=0.25,
    )
    assert np.any(w == 1.0)
    assert np.any(w == 0.25)
    assert len(X) == len(y) == len(w)


def test_return_seasons_tags_every_row_with_its_game_season():
    """Season tags (used for season-grouped CV) must align row-for-row,
    including when a game is skipped for missing features."""
    import numpy as np

    fm = pd.DataFrame({
        "TeamID": [1, 2, 1, 2, 3],
        "Season": [2022, 2022, 2023, 2023, 2023],
        "adj_em": [5.0, 1.0, 6.0, 2.0, 0.0],
    })
    games = pd.DataFrame({
        "Season": [2022, 2023, 2023, 2023],
        "WTeamID": [1, 2, 9, 3],   # team 9 has no features -> skipped
        "LTeamID": [2, 1, 1, 1],
        "DayNum": [100, 100, 100, 100],
    })
    X, y, seasons = build_matchup_data(fm, games, ["adj_em"], return_seasons=True)
    assert list(seasons) == [2022, 2022, 2023, 2023, 2023, 2023]
    assert len(X) == len(y) == len(seasons)

    X_w, y_w, w, s_w = build_weighted_matchup_data(
        fm, games.iloc[:2], games.iloc[3:], ["adj_em"],
        top_n_team_ids={1, 2, 3}, return_seasons=True,
    )
    assert list(s_w) == [2022, 2022, 2023, 2023, 2023, 2023]
    np.testing.assert_array_equal(w, [1, 1, 1, 1, 0.25, 0.25])


def test_build_game_rows_matches_build_matchup_data():
    """The vectorized builder yields the same rows, in the same order, as
    build_matchup_data, plus per-row margin and team ids."""
    import numpy as np
    from src.models.matchup import build_game_rows

    fm = pd.DataFrame({
        "TeamID": [1, 2, 1, 2, 3],
        "Season": [2022, 2022, 2023, 2023, 2023],
        "adj_em": [5.0, 1.0, 6.0, np.nan, 0.0],
        "seed_n": [1.0, 4.0, 2.0, 3.0, 9.0],
    })
    games = pd.DataFrame({
        "Season": [2022, 2023, 2023, 2023],
        "DayNum": [100, 101, 102, 103],
        "WTeamID": [1, 2, 9, 3],   # team 9 has no features -> skipped
        "LTeamID": [2, 1, 1, 1],
        "WScore": [70, 65, 60, 81],
        "LScore": [60, 64, 50, 80],
    })
    X_ref, y_ref, s_ref = build_matchup_data(fm, games, ["adj_em", "seed_n"], return_seasons=True)
    r = build_game_rows(fm, games, ["adj_em", "seed_n"])
    pd.testing.assert_frame_equal(r["X"], X_ref.astype(float))
    np.testing.assert_array_equal(r["y"], y_ref)
    np.testing.assert_array_equal(r["season"], s_ref)
    np.testing.assert_array_equal(r["margin"], [10, -10, 1, -1, 1, -1])
    np.testing.assert_array_equal(r["team_a"], [1, 2, 2, 1, 3, 1])
    np.testing.assert_array_equal(r["team_b"], [2, 1, 1, 2, 1, 3])
    np.testing.assert_array_equal(r["day"], [100, 100, 101, 101, 103, 103])


def test_build_game_rows_without_scores_has_nan_margin():
    import numpy as np
    from src.models.matchup import build_game_rows

    fm = pd.DataFrame({"TeamID": [1, 2], "Season": [2022, 2022], "adj_em": [5.0, 1.0]})
    games = pd.DataFrame({"Season": [2022], "DayNum": [100], "WTeamID": [1], "LTeamID": [2]})
    r = build_game_rows(fm, games, ["adj_em"])
    assert np.isnan(r["margin"]).all() and len(r["margin"]) == 2
