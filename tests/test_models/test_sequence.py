"""The game-sequence network on synthetic seasons: what it may see."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.features import roster
from src.features.asof import SYSTEMS, TOURNEY_VIEW_DAY, build
from src.models.sequence import (KEEP, Inputs, SeqConfig, SeqNet, all_sides, fit_sequence, histories,
                                 sequence_arrays, side_tokens)
from tests.test_features.test_roster import player_games

SMALL = dict(hidden=16, width=16, heads=2, layers=1, epochs=2, batch=64, dropout=0.0, game_dropout=0.0)


def _games(n_days=12, teams=10):
    rng = np.random.default_rng(0)
    rows = []
    for season in (2030, 2031):
        for day in range(1, n_days + 1):
            order = rng.permutation(teams) + 1
            for a, b in order.reshape(-1, 2):
                r = dict(Season=season, DayNum=day, WTeamID=a, LTeamID=b, site=int(rng.integers(-1, 2)),
                         NumOT=0, WScore=int(rng.integers(70, 90)), LScore=int(rng.integers(50, 70)),
                         line=np.nan if rng.random() < .3 else float(rng.normal(3, 5)))
                for s in "WL":
                    for c, lo in (("FGA", 50), ("FGM", 20), ("FGA3", 15), ("FGM3", 4), ("FTA", 12),
                                  ("OR", 6), ("DR", 18), ("TO", 8)):
                        r[s + c] = lo + int(rng.integers(0, 8))
                rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def games():
    return _games()


def _arrays(g, players=None):
    ranks = pd.DataFrame({"Season": [0], "RankingDayNum": [0], "SystemName": [SYSTEMS[0]],
                          "TeamID": [1], "OrdinalRank": [1]})
    ratings = build(g, ranks)
    if players is not None:
        ratings = pd.concat([ratings, roster.build(players, ratings, TOURNEY_VIEW_DAY)], axis=1)
    return sequence_arrays(g, ratings, players)


def test_histories_hold_the_teams_own_strictly_earlier_games(games):
    h, n = histories(games), len(games)
    side = all_sides(games)
    team, day, season = (side[c].to_numpy() for c in ("TeamID", "DayNum", "Season"))
    assert len(h) == len(side) == 2 * n + 20  # 10 teams, 2 seasons on Selection Sunday
    for r in range(len(h)):
        past = h[r][h[r] >= 0]
        want = np.flatnonzero((team[:2 * n] == team[r]) & (season[:2 * n] == season[r]) & (day[:2 * n] < day[r]))
        assert sorted(past) == sorted(want)
        assert (np.diff(day[past]) < 0).all()


def test_tokens_are_signed_from_each_teams_side(games):
    t, n = side_tokens(games), len(games)
    np.testing.assert_array_equal(t[:n, -3:], -t[n:, -3:])
    np.testing.assert_array_equal(t[:n, :6], t[n:, 6:12])


@pytest.mark.parametrize("ratings, with_players", [(True, False), (False, False), (False, True)])
def test_predictions_ignore_the_games_own_result_and_everything_later(games, ratings, with_players):
    """Change every score, box score and line from day 8 of 2031 on: no
    prediction up to and including that day may move."""
    later = (games.Season == 2031) & (games.DayNum >= 8)
    changed = games.copy()
    num = [c for c in games if c[0] in "WL" and not c.endswith("TeamID")] + ["line"]
    changed[num] = changed[num].astype(float)
    changed.loc[later, num] = changed.loc[later, num] * 1.3 + 2
    pa = pb = None
    if with_players:
        pa, pb = player_games(games), player_games(games)
        late = (pb.Season == 2031) & (pb.DayNum >= 8)
        pb.loc[late, "PlayerID"] += 1  # other players, other minutes
        pb.loc[late, ["Min", "Pts"]] = pb.loc[late, ["Min", "Pts"]].to_numpy()[::-1]
    a, b = _arrays(games, pa), _arrays(changed, pb)
    train = ~later.to_numpy()
    cfg = SeqConfig(ratings=ratings, **SMALL)
    pa, pb = (fit_sequence(x, train, [0], cfg, device="cpu").win_prob(np.arange(len(games)), x["site"])
              for x in (a, b))
    safe = ((games.Season == 2030) | (games.DayNum <= 8)).to_numpy()
    assert ((pa[safe] > 0.001) & (pa[safe] < 0.999)).mean() > 0.9  # not saturated
    np.testing.assert_allclose(pa[safe], pb[safe], atol=1e-6)
    assert np.abs(pa[~safe] - pb[~safe]).max() > 1e-4


def test_swapping_the_teams_flips_the_probability(games):
    arr, n = _arrays(games), len(games)
    f = fit_sequence(arr, np.ones(n, bool), [0], SeqConfig(**SMALL), device="cpu")
    p = f.win_prob(np.arange(n), arr["site"])
    w = np.arange(n)
    np.testing.assert_allclose(f.side_prob(w + n, w, -arr["site"]), 1 - p, atol=1e-5)
    pairs = pd.DataFrame({"season": 2031, "team_a": [1, 2], "team_b": [5, 7]})
    back = pairs.rename(columns={"team_a": "team_b", "team_b": "team_a"})
    np.testing.assert_allclose(f.pairs(arr, back).p_a_wins, 1 - f.pairs(arr, pairs).p_a_wins, atol=1e-5)


@pytest.mark.parametrize("training", [True, False])
def test_scores_are_not_rounded_by_mixed_precision(training):
    """bfloat16 near 70 points has steps of 0.5; scores must be finer, and
    predictions must not use it at all."""
    torch.manual_seed(0)
    net = SeqNet(5, 7, SeqConfig(**SMALL), amp=True).train(training)
    side = lambda: (torch.randn(200, 5), torch.randn(200, 6, 7), torch.zeros(200, 6, dtype=torch.bool))
    a, b, site = side(), side(), torch.zeros(200)
    with torch.no_grad():
        scores = torch.cat(net(a, b, site))
        net.amp = False
        exact = torch.cat(net(a, b, site))
    assert scores.dtype == torch.float32
    assert (scores * 8 != (scores * 8).round()).float().mean() > 0.9
    np.testing.assert_allclose(scores, exact, atol=0.1 if training else 0)


def test_hidden_rosters_hide_the_lineups_too(games):
    """A training input with its roster hidden equals a team without any."""
    players = player_games(games)
    arr, none = _arrays(games, players), _arrays(games, players[:0])
    idx, side = np.arange(len(games)), torch.arange(len(games), 2 * len(games))
    cfg = SeqConfig(ratings=False, roster_dropout=1.0, **SMALL)
    inputs = Inputs(arr, idx, cfg, "cpu")
    own, tokens, _ = inputs(side, training=True)
    _, seen, _ = inputs(side)
    blank = Inputs(none, idx, cfg, "cpu")(side)[1]
    np.testing.assert_allclose(tokens[..., -3:], blank[..., -3:])
    assert (seen[..., -3] == 1).any() and (tokens[..., -3:] == 0).all()
    assert (own[:, len(KEEP):] == own[:1, len(KEEP):]).all()


def test_inputs_are_finite_when_training_predates_the_player_data(games):
    players = player_games(games)
    arr = _arrays(games, players[players.Season == 2031])
    inputs = Inputs(arr, np.flatnonzero(games.Season == 2030), SeqConfig(ratings=False, **SMALL), "cpu")
    assert all(torch.isfinite(x.float()).all() for x in inputs(torch.arange(2 * len(games))))
