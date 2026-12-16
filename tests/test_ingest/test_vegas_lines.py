"""Each closing line lands on its own game, whatever the file says."""
import numpy as np
import pandas as pd

from src.features.vegas import compute_vegas_features, vegas_team_records
from src.ingest.vegas_lines import match_lines, plausible_lines


def _match(games, lines):
    return match_lines(
        pd.DataFrame(games, columns=["Season", "DayNum", "WTeamID", "LTeamID"]),
        pd.DataFrame(lines, columns=["Season", "day", "home", "road", "line"]))


def test_back_to_back_games_never_trade_lines():
    """Only the second of two consecutive-day games has a line: the first
    must stay without one, not take the next day's."""
    games = [(2021, 50, 1, 2), (2021, 51, 2, 1)]
    np.testing.assert_array_equal(_match(games, [(2021, 51, 1, 2, 4.0)]), [np.nan, -4.0])
    np.testing.assert_array_equal(
        _match(games, [(2021, 50, 1, 2, 3.0), (2021, 51, 1, 2, 4.0)]), [3.0, -4.0])


def test_line_dated_a_day_off_is_used_once():
    assert _match([(2021, 50, 1, 2)], [(2021, 49, 2, 1, 6.0)])[0] == -6.0
    got = _match([(2021, 50, 1, 2), (2021, 52, 1, 2)], [(2021, 51, 1, 2, 6.0)])
    assert np.isnan(got).sum() == 1


def test_corrupt_lines_are_implausible():
    v = pd.DataFrame({"line": [-489.0, 0.0, -11.0, -7.0, 47.5, 3.0, 3.0, -2.0, 0.0],
                      "lineavg": [0.3, 18.2, 11.0, 6.3, 38.1, np.nan, 4.0, 3.0, 2.0]})
    assert plausible_lines(v).tolist() == [False] * 4 + [True] * 5


def test_line_never_depends_on_who_won():
    """A neutral-site game listed once with each team at home."""
    agree = [(2022, 22, 1, 2, 7.0), (2022, 22, 2, 1, -6.0)]
    clash = [(2022, 22, 1, 2, -7.0), (2022, 22, 2, 1, -7.0)]
    for lines, team_1_favored_by in ((agree, 6.5), (clash, np.nan)):
        np.testing.assert_array_equal(_match([(2022, 22, 1, 2)], lines), [team_1_favored_by])
        np.testing.assert_array_equal(_match([(2022, 22, 2, 1)], lines), [-team_1_favored_by])


def _records(days_and_lines):
    """Team 1 wins every game by 10; line = points it was favored by."""
    return vegas_team_records(pd.DataFrame(
        [(2022, d, 1, 2, 80, 70, x) for d, x in days_and_lines],
        columns=["Season", "DayNum", "WTeamID", "LTeamID", "WScore", "LScore", "line"]))


def test_records_mirror_each_game_and_skip_unlined_ones():
    r = _records([(10, 4.0), (12, np.nan)])
    assert r.set_index("TeamID")[["team_spread", "margin"]].to_dict("index") == {
        1: {"team_spread": -4.0, "margin": 10}, 2: {"team_spread": 4.0, "margin": -10}}


def test_power_rating_weights_the_latest_games_most():
    """Whatever order the games arrive in."""
    def rating(rows):
        return compute_vegas_features(_records(rows)).set_index("TeamID").vegas_power_rating[1]
    rising = [(10, 0.0), (20, 5.0), (30, 10.0)]
    assert rating(rising) == rating(rising[::-1])
    assert rating(rising) < -5.0 < rating([(10, 10.0), (20, 5.0), (30, 0.0)])
