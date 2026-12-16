"""Matching ESPN player boxes to Kaggle games."""
import pandas as pd
import pytest

from src.ingest.espn_players import STATS, match_games

GAMES = pd.DataFrame({"Season": 2030, "DayNum": [10, 20], "WTeamID": 1101, "LTeamID": 1102,
                      "WScore": [80, 70], "LScore": [60, 65]})
ZERO = pd.Series({2030: pd.Timestamp("2029-11-01")})
TEAMS = {7: 1101, 8: 1102}


def _box(game_id, day, winner=7, loser=8, scores=(80, 60), minutes=40):
    rows = []
    for team, opp, s, o in ((winner, loser, *scores), (loser, winner, *scores[::-1])):
        for i in range(5):
            rows.append({**dict.fromkeys(STATS, 1), "minutes": minutes, "game_id": game_id, "season": 2030,
                         "game_date": str((ZERO[2030] + pd.Timedelta(days=day)).date()),
                         "athlete_id": float(team * 10 + i), "team_id": team, "opponent_team_id": opp,
                         "team_score": s, "opponent_team_score": o})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("box, day", [
    (_box(1, 10), 10),
    (_box(1, 11), 10),                        # ESPN dates it a day later
    (_box(1, 13), None),                      # too far apart
    (_box(1, 20), None),                      # right day, another game's score
    (_box(1, 10, winner=8, loser=7), None),   # winner and loser swapped
    (_box(1, 10, loser=9), None),             # an opponent outside Division I
    (_box(1, 10, minutes=20), None),          # incomplete box
], ids=["exact", "next day", "other date", "other score", "other winner", "non-D1", "incomplete"])
def test_a_box_needs_the_same_teams_scores_and_date(box, day):
    out = match_games(box, GAMES, ZERO, TEAMS)
    if day is None:
        assert out.empty
    else:
        assert len(out) == 10 and set(out.DayNum) == {day} and set(out.TeamID) == {1101, 1102}
        assert (out.Min == 40).all() and set(out[out.TeamID == 1101].PlayerID) == set(range(70, 75))


def test_one_game_gets_one_box():
    out = match_games(pd.concat([_box(1, 10), _box(2, 11)]), GAMES, ZERO, TEAMS)
    assert len(out) == 10 and not out.duplicated(["DayNum", "TeamID", "PlayerID"]).any()
