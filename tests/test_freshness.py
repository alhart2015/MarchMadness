"""Missing or stale inputs must stop a live forecast, not be median-filled."""
import numpy as np
import pandas as pd
import pytest

from src.ingest.freshness import LAST_GAME_DAY, coverage_problems, last_days, source_problems
from src.predict_season import check_inputs, is_over

FIELD = [1, 2, 3, 4]


def _sources(**changes):
    """Four teams that each played three games, the last on Selection Sunday."""
    games = pd.DataFrame([(d, a, b) for d in (10, 20, LAST_GAME_DAY) for a, b in ((1, 2), (3, 4))],
                         columns=["DayNum", "WTeamID", "LTeamID"])
    s = {"games": games, "conf_tourney": pd.DataFrame({"DayNum": [LAST_GAME_DAY]}),
         "massey": pd.DataFrame({"RankingDayNum": [100, 128, 133], "SystemName": ["POM", "COL", "POM"]}),
         "vegas": pd.DataFrame({"day": [10, LAST_GAME_DAY]}),
         "kenpom": pd.DataFrame({"TeamID": [1., 2., 3., 4.], "GAMES": 3})}
    return {**s, **changes}


def test_complete_sources_pass():
    assert source_problems(_sources(), FIELD) == {}


@pytest.mark.parametrize("name", ["games", "conf_tourney", "massey", "vegas", "kenpom"])
def test_absent_source_is_reported(name):
    s = _sources()
    assert "no rows" in source_problems({**s, name: s[name].iloc[:0]}, FIELD)[name]


@pytest.mark.parametrize("name, col", [("conf_tourney", "DayNum"), ("vegas", "day")])
def test_stale_source_is_reported(name, col):
    problems = source_problems(_sources(**{name: pd.DataFrame({col: [100]})}), FIELD)
    assert list(problems) == [name] and "stops at day 100" in problems[name]


def test_each_ranking_system_is_checked():
    m = pd.DataFrame({"RankingDayNum": [133, 128, 114], "SystemName": ["POM", "COL", "WOL"]})
    s = _sources(massey=m)
    assert last_days(s)["massey"] == 133 and last_days(s)["massey_WOL"] == 114
    assert list(source_problems(s, FIELD)) == ["massey_WOL"]  # one stale system behind fresh ones
    check_inputs(source_problems(s, FIELD), {"massey"}, live=True)
    old = source_problems(_sources(massey=m.assign(RankingDayNum=100)), FIELD)
    assert set(old) == {"massey", "massey_POM", "massey_COL", "massey_WOL"}


def test_tournament_rows_do_not_hide_a_stale_source():
    assert "vegas" in source_problems(_sources(vegas=pd.DataFrame({"day": [100, 140]})), FIELD)


@pytest.mark.parametrize("games, why", [(2, "old file"), (5, "include the tournament")])
def test_kenpom_is_dated_by_its_game_count(games, why):
    kp = pd.DataFrame({"TeamID": [1., 2., 3., 4.], "GAMES": games})
    assert why in source_problems(_sources(kenpom=kp), FIELD)["kenpom"]


def test_kenpom_missing_a_team():
    kp = pd.DataFrame({"TeamID": [1., 2., 3.], "GAMES": 3})
    assert "no row for 1 teams" in source_problems(_sources(kenpom=kp), FIELD)["kenpom"]


def test_coverage_compares_with_recent_seasons():
    fm = pd.DataFrame([(s, t) for s in range(2020, 2026) for t in FIELD], columns=["Season", "TeamID"])
    fm["gone"] = np.where(fm.Season == 2025, np.nan, 1.0)     # empty this season only
    fm["retired"] = np.where(fm.Season >= 2022, np.nan, 1.0)  # empty for years
    fm["half"] = np.where(fm.TeamID <= 2, np.nan, 1.0)        # always known for half
    fm["full"] = 1.0
    cols = ["gone", "retired", "half", "full"]
    assert list(coverage_problems(fm, cols, 2025, FIELD)) == ["gone"]
    # Only the field counts: a value for a team outside it is no help.
    extra = pd.DataFrame({"Season": [2025] * 20, "TeamID": range(100, 120), **{c: 1.0 for c in cols}})
    assert list(coverage_problems(pd.concat([fm, extra]), cols, 2025, FIELD)) == ["gone"]


def test_live_forecast_stops_unless_allowed(capsys):
    problems = {"kenpom": "no rows", "vegas": "stops at day 100"}
    with pytest.raises(ValueError, match='--allow "kenpom,vegas"'):
        check_inputs(problems, {"kenpom"}, live=True)
    check_inputs(problems, {"kenpom", "vegas"}, live=True)
    capsys.readouterr()
    check_inputs(problems, set(), live=False)
    assert capsys.readouterr().out.count("WARNING") == 2


def test_allowing_a_source_allows_its_features():
    check_inputs({"conf_tourney_wins": "0%"}, {"conf_tourney"}, live=True)
    empty = {"kp_KADJ EM": "0%", "massey_COL": "0%"}
    with pytest.raises(ValueError, match='--allow "kenpom,massey_COL"') as e:
        check_inputs(empty, {"kenpom"}, live=True)
    assert "kp_" not in str(e.value)
    check_inputs(empty, {"kenpom", "massey_COL"}, live=True)


def test_first_four_results_do_not_end_the_season():
    assert not is_over(pd.DataFrame({"Season": [2025] * 67 + [2026] * 4}), 2026)
    assert is_over(pd.DataFrame({"Season": [2025] * 67 + [2026] * 4}), 2025)
