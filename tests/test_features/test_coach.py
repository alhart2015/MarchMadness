"""Coach career features are as-of the prior season, per coach."""
import pandas as pd

from src.features.coach import compute_coach_features


def _games(rows):
    return pd.DataFrame(rows, columns=["Season", "DayNum", "WTeamID", "LTeamID"])


COACHES = pd.DataFrame({
    "Season": [2010, 2010, 2011, 2011, 2012, 2012],
    "TeamID": [1, 2, 1, 2, 1, 2],
    "FirstDayNum": 0, "LastDayNum": 154,
    "CoachName": ["a_coach", "b_coach", "a_coach", "b_coach", "a_coach", "b_coach"],
})
SEEDS = pd.DataFrame({"Season": [2010, 2010, 2011, 2011, 2012, 2012],
                      "TeamID": [1, 2, 1, 2, 1, 2]})
# 2010: a beats b twice (R64, R32); 2011: b beats a (R64)
GAMES = _games([(2010, 136, 1, 2), (2010, 138, 1, 2), (2011, 136, 2, 1)])


def _row(feats, season, team):
    return feats[(feats.Season == season) & (feats.TeamID == team)].iloc[0]


def test_first_season_has_no_career_and_counts_are_per_coach():
    f = compute_coach_features(GAMES, COACHES, SEEDS)
    for team in (1, 2):  # neither coach inherits the other's totals
        r = _row(f, 2010, team)
        assert (r.coach_career_games, r.coach_career_wins, r.coach_career_seasons) == (0, 0, 0)
    a, b = _row(f, 2011, 1), _row(f, 2011, 2)
    assert (a.coach_career_games, a.coach_career_wins) == (2, 2)
    assert (b.coach_career_games, b.coach_career_wins) == (2, 0)


def test_later_seasons_never_change_earlier_rows():
    early = compute_coach_features(GAMES, COACHES, SEEDS)
    later = compute_coach_features(
        pd.concat([GAMES, _games([(2012, 136, 2, 1), (2012, 138, 2, 1)])]), COACHES, SEEDS)
    merged = early.merge(later, on=["Season", "TeamID"], suffixes=("", "_later"))
    assert len(merged) == len(early)
    for c in [c for c in early.columns if c.startswith("coach_")]:
        pd.testing.assert_series_equal(merged[c], merged[f"{c}_later"], check_names=False)


def test_unplayed_season_gets_features_from_the_seeds():
    """The forecast season has seeds but no results: its rows exist and
    carry the coach's career through the prior season."""
    f = compute_coach_features(GAMES, COACHES, SEEDS)
    a, b = _row(f, 2012, 1), _row(f, 2012, 2)
    assert (a.coach_career_games, a.coach_career_wins, a.coach_career_seasons) == (3, 2, 2)
    assert (b.coach_career_games, b.coach_career_wins, b.coach_career_seasons) == (3, 1, 2)
