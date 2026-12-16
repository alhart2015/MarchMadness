"""Roster features: hand-checked values, and nothing from the day itself."""
import numpy as np
import pandas as pd
import pytest

from src.features.roster import build, lineup_names, lineups, roster_names
from src.ingest.espn_players import STATS, check_coverage

VIEW = 134


def _rows(season, day, team, minutes: dict, pts=None):
    base = dict.fromkeys(STATS.values(), 0)
    return [{**base, "Season": season, "DayNum": day, "TeamID": team, "PlayerID": p, "Min": m,
             "Pts": (pts or {}).get(p, 10)} for p, m in minutes.items()]


def player_games(games, seed=0):
    """Eight-man boxes for every team-game of a synthetic games table. A team
    keeps five players each season; the other three have never played."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in games.itertuples():
        for team in (g.WTeamID, g.LTeamID):
            who = [team * 1000 + (i if i < 5 else (g.Season % 100) * 10 + i) for i in range(8)]
            m = rng.multinomial(160, np.ones(8) / 8) + 5
            rows += _rows(g.Season, g.DayNum, team, dict(zip(who, m)), dict(zip(who, rng.integers(0, 20, 8))))
    return pd.DataFrame(rows)


def _ratings(rows):
    return pd.DataFrame(rows, columns=["Season", "DayNum", "TeamID", "off_eff", "def_eff"])


@pytest.fixture(scope="module")
def small():
    """2030: players 1, 2 at team A (10), 3, 4 at team B (20). 2031: A plays
    1 (returning), 3 (from B) and 5 (new); 3 misses the second game."""
    p = pd.DataFrame(_rows(2030, 5, 10, {1: 150, 2: 50}) + _rows(2030, 5, 20, {3: 100, 4: 100})
                     + _rows(2031, 5, 10, {1: 100, 3: 60, 5: 40}) + _rows(2031, 9, 10, {1: 100, 5: 100}))
    r = _ratings([(2030, VIEW, 10, 4.0, -2.0), (2030, VIEW, 20, 8.0, 1.0), (2031, 5, 10, 0, 0),
                  (2031, 9, 10, 0, 0), (2031, 10, 10, 0, 0), (2031, VIEW, 10, 0, 0)])
    return p, r, build(p, r, VIEW)


def test_roster_of_returners_transfers_and_newcomers(small):
    _, r, f = small
    assert list(f) == roster_names() and len(f) == len(r)
    assert f.r_known.tolist() == [0, 0, 0, 1, 1, 1]  # 2030 has no season before it
    one = f.iloc[3]  # day 9: after the first game
    assert one.r_return == pytest.approx(0.5) and one.r_transfer == pytest.approx(0.3)
    assert one.r_kept == pytest.approx(0.75)  # player 2 took a quarter of the minutes with him
    assert one.r_prev_off == pytest.approx(0.5 * 4 + 0.3 * 8)
    assert one.r_tr_def == pytest.approx(0.3 * 1)
    assert one.r_absent == 0
    two = f.iloc[4]  # after a game without player 3
    assert two.r_absent == pytest.approx(60 / 400)
    assert 0 < two.r_transfer < 0.15


def test_a_player_who_sat_out_a_year_is_still_known():
    p = pd.DataFrame(_rows(2030, 5, 20, {3: 100, 4: 100}) + _rows(2031, 5, 20, {4: 200})
                     + _rows(2032, 5, 10, {3: 50, 9: 150}))
    r = _ratings([(2030, VIEW, 20, 8.0, 0), (2031, VIEW, 20, 1.0, 0), (2032, VIEW, 10, 0, 0)])
    f = build(p, r, VIEW)
    assert f.r_transfer.iloc[2] == pytest.approx(0.25)
    assert f.r_tr_off.iloc[2] == pytest.approx(0.25 * 8)


def test_features_for_a_day_ignore_that_day_and_later(small):
    p, r, f = small
    later = (p.Season == 2031) & (p.DayNum >= 9)
    g = build(pd.concat([p[~later], pd.DataFrame(_rows(2031, 9, 10, {77: 200}))]), r, VIEW)
    pd.testing.assert_frame_equal(f.iloc[:4], g.iloc[:4])
    assert not np.allclose(f.iloc[4], g.iloc[4])


def test_lineups_compare_past_games_with_the_current_rotation(small):
    p, _, _ = small
    side = pd.DataFrame({"Season": 2031, "DayNum": [5, 9, VIEW], "TeamID": 10})
    hist = np.array([[-1, -1], [0, -1], [1, 0]])
    x = lineups(p, side, hist)
    known, overlap = (x[..., lineup_names().index(c)] for c in ("known", "overlap"))
    assert known.tolist() == [[0, 0], [1, 0], [1, 1]]
    assert overlap[1, 0] == pytest.approx(1)  # one game: it is the rotation
    assert 0.5 < overlap[2, 1] < overlap[2, 0] < 1
    assert (x[known == 0] == 0).all()


def test_stale_player_data_raises():
    games = pd.DataFrame({"Season": [2030, 2031], "DayNum": 5, "WTeamID": 10, "LTeamID": 20})
    players = player_games(games)
    check_coverage(players, games)
    with pytest.raises(ValueError, match="2031.*--refresh"):
        check_coverage(players[players.Season == 2030], games)
