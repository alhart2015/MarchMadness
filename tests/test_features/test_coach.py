"""Coach career features are as-of the prior season, per coach."""
import pandas as pd
import pytest

from src.features.coach import compute_coach_features, day_to_round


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


def test_2021_rounds_follow_its_own_schedule():
    """In 2021 day 145 was the Sweet 16 and day 147 the Elite Eight, so only
    the day-147 winner reached the Final Four."""
    coaches = COACHES.assign(Season=COACHES.Season + 11)
    seeds = SEEDS.assign(Season=SEEDS.Season + 11)
    s16 = compute_coach_features(_games([(2021, 145, 1, 2)]), coaches, seeds)
    e8 = compute_coach_features(_games([(2021, 147, 1, 2)]), coaches, seeds)
    assert _row(s16, 2022, 1).coach_career_f4_apps == 0
    assert _row(e8, 2022, 1).coach_career_f4_apps == 1
    assert _row(e8, 2022, 1).coach_career_games == 1


def test_game_on_a_day_in_no_round_raises():
    with pytest.raises(ValueError, match="2010: tournament game on day 141"):
        compute_coach_features(_games([(2010, 141, 1, 2)]), COACHES, SEEDS)


def test_every_real_tournament_has_full_rounds():
    """Each season's games, read through day_to_round, halve from 32 to 1."""
    from src.config import data_path
    from src.ingest.raw import load_tourney_results

    if not (data_path("mania_dir") / "MNCAATourneyCompactResults.csv").exists():
        pytest.skip("raw data missing -- tar -xzf data/training_data.tar.gz -C data/raw/")
    for season, g in load_tourney_results().groupby("Season"):
        counts = pd.Series([day_to_round(season, d) for d in g.DayNum]).value_counts()
        r64 = 31 if season == 2021 else 32  # VCU-Oregon was a no-contest
        assert [counts[r] for r in range(1, 7)] == [r64, 16, 8, 4, 2, 1], season
