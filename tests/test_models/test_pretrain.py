"""The pretrained network is antisymmetric and learns offense and defense."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.run_pretrain import blend
from src.features.asof import SYSTEMS, feature_names
from src.models.loso import run_loso
from src.features.roster import roster_names
from src.models.pretrain import ODConfig, PretrainedMember, fit_od, fit_scaler, game_arrays, game_weights, hide_rosters
from src.models.sequence import SeqConfig, pretrained_members
from src.models.stage1 import Stage1Blend, production_model
from src.predict_season import forecast_pairwise
from tests.test_features.test_asof import RANKS, _games
from tests.test_features.test_roster import player_games
from tests.test_models.test_loso import SEASONS, TEAMS, SpyModel, _feature_set

CPU = torch.device("cpu")


def _arr(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    k = len(feature_names())
    a, b = rng.normal(size=(n, k)), rng.normal(size=(n, k))
    o, d = feature_names().index("off_eff"), feature_names().index("def_eff")
    sa = np.round(70 + 8 * a[:, o] + 5 * b[:, d] + rng.normal(0, 3, n))
    sb = np.round(70 + 8 * b[:, o] + 5 * a[:, d] + rng.normal(0, 3, n))
    win = sa >= sb
    pick = lambda x, y: np.where(win[:, None], x, y)
    return {"w": pick(a, b), "l": pick(b, a), "site": np.zeros(n), "ws": np.maximum(sa, sb),
            "ls": np.minimum(sa, sb), "line": np.full(n, np.nan), "season": np.full(n, 2030),
            "day": np.full(n, 50)}


@pytest.fixture(scope="module")
def fitted():
    arr = _arr()
    return fit_od(arr, np.ones(3000, bool), [0], ODConfig(hidden=32, epochs=15, batch=256), device=CPU)


def test_swapping_teams_flips_the_prediction(fitted):
    t = _arr(50, seed=1)
    site = np.random.default_rng(0).integers(-1, 2, 50)
    m, p = fitted.margin(t["w"], t["l"], site)
    m2, p2 = fitted.margin(t["l"], t["w"], -site)
    np.testing.assert_allclose(m, -m2, atol=1e-4)
    np.testing.assert_allclose(p, 1 - p2, atol=1e-5)


def test_towers_recover_offense_and_defense(fitted):
    k = len(feature_names())
    x = np.random.default_rng(2).normal(size=(400, k))
    off, dfn = fitted.strengths(x)
    assert np.corrcoef(off, x[:, feature_names().index("off_eff")])[0, 1] > 0.8
    assert np.corrcoef(dfn, x[:, feature_names().index("def_eff")])[0, 1] > 0.8


def test_a_hidden_roster_looks_like_a_team_without_player_data():
    k, r = len(feature_names()), len(roster_names())
    x = np.random.default_rng(3).normal(size=(50, k + r))
    x[:, k] = 1  # r_known
    x[:10, k:] = [0, *[np.nan] * (r - 1)]
    scaler = fit_scaler(x)
    z = torch.tensor(scaler(x))
    hide = torch.arange(50)[:, None] >= 30
    out = hide_rosters(z, scaler, hide)
    np.testing.assert_allclose(out[30:, k:k + r], z[:1, k:k + r].expand(20, r), atol=1e-5)
    np.testing.assert_array_equal(out[:30], z[:30])
    np.testing.assert_array_equal(out[:, :k], z[:, :k])


def test_blend_needs_the_same_pairs():
    a = pd.DataFrame({"season": 2030, "team_a": [1, 1], "team_b": [2, 3], "p_a_wins": [0.5, 0.8]})
    out = blend(a, a.assign(p_a_wins=[0.5, 0.2]), 0.5)
    np.testing.assert_allclose(out.p_a_wins, 0.5)
    with pytest.raises(ValueError, match="different pairs"):
        blend(a, a.iloc[:1], 0.5)


def test_game_without_ratings_raises():
    ratings = pd.DataFrame([[2030, 50, 1, *np.zeros(len(feature_names()))]],
                           columns=["Season", "DayNum", "TeamID", *feature_names()])
    games = pd.DataFrame({"Season": [2030], "DayNum": [50], "WTeamID": [1], "LTeamID": [2], "site": [0],
                          "WScore": [70], "LScore": [60], "line": [np.nan]})
    with pytest.raises(ValueError, match="no ratings for LTeamID"):
        game_arrays(games, ratings)


def _member(seasons=SEASONS, last=None, seed=0):
    pairs = pd.DataFrame([(s, a, b) for s in seasons for a, b in combinations(TEAMS, 2)],
                         columns=["season", "team_a", "team_b"])
    pairs["p_a_wins"] = np.random.default_rng(seed).uniform(0.05, 0.95, len(pairs))
    return PretrainedMember(pairs, last or max(seasons)), pairs


def test_member_gives_each_matchup_its_own_probability():
    """Through the real LOSO path, in either team order."""
    member, pairs = _member()
    res = run_loso(_feature_set(), member, verbose=False)
    m = res.pairwise.merge(pairs, on=["season", "team_a", "team_b"])
    assert len(m) == len(pairs)
    np.testing.assert_allclose(m.p_a_wins_x, m.p_a_wins_y)
    X = pd.DataFrame({"f_diff": [0.0, 0.0]}, index=pd.MultiIndex.from_tuples(
        [(2004, 1101, 1102), (2004, 1102, 1101)]))
    p = member.predict_proba(X)[:, 1]
    assert p[0] == pytest.approx(1 - p[1]) and p[0] != p[1]
    with pytest.raises(ValueError, match="outside the pretrained pairs"):
        member.predict_proba(X.set_axis(pd.MultiIndex.from_tuples([(2004, 1, 2), (2004, 2, 1)])))
    with pytest.raises(ValueError, match="indexed by"):
        member.predict_proba(X.reset_index(drop=True))


def test_forecast_rejects_a_network_that_saw_later_seasons():
    fs = _feature_set()
    blend3 = lambda last: Stage1Blend([SpyModel(), SpyModel(), _member(last=last)[0]])
    with pytest.raises(ValueError, match="saw season 2006"):
        forecast_pairwise(fs, blend3(2006), 2005, TEAMS)
    assert forecast_pairwise(fs, blend3(2005), 2005, TEAMS).p_a_wins.between(0, 1).all()


@pytest.mark.parametrize("seeded, through", [((2030, 2031, 2032), 2031), ((2030, 2031), None)],
                         ids=["forecast", "season without seeds yet"])
def test_pretrained_members_stop_at_their_last_season(monkeypatch, seeded, through):
    """Later games change nothing: those after a forecast's target, or, for
    LOSO, those of a season whose field is not set (no feature rows)."""
    import src.models.pretrain as pretrain
    import src.models.sequence as sequence
    games = _games(seasons=(2030, 2031, 2032))
    fm = pd.DataFrame([(s, 1000 + t) for s in seeded for t in range(12)],
                      columns=["Season", "TeamID"])
    ranks = pd.concat([RANKS.assign(Season=2030, SystemName=s) for s in SYSTEMS])
    build = pretrain.build
    monkeypatch.setattr(pretrain, "load_player_games", lambda g: player_games(g))
    monkeypatch.setattr(pretrain, "build", lambda g: build(g, ranks))
    for module in (pretrain, sequence):
        monkeypatch.setattr(module, "default_device", lambda: CPU)

    def members(g):
        monkeypatch.setattr(pretrain, "load_games", lambda: g)
        small = dict(hidden=8, epochs=1, batch=64)
        return pretrained_members(fm, [0], through=through, cfg=ODConfig(**small),
                                  seq_cfg=SeqConfig(ratings=False, width=8, heads=2, layers=1, **small))
    before = members(games)
    after = members(games.assign(WScore=games.WScore.where(games.Season < 2032, 150)))
    for a, b in zip(before, after, strict=True):
        assert a.last_season == 2031 and set(a.p.index.get_level_values("season")) == {2030, 2031}
        pd.testing.assert_series_equal(a.p, b.p)
    assert not np.allclose(before[0].p, before[1].p)  # two different networks


def test_production_blend_holds_both_networks():
    od, seq = _member(seed=0)[0], _member(seed=1)[0]
    blend4 = production_model((od, seq), seeds=[0])
    assert blend4.members[2:] == [od, seq]
    np.testing.assert_allclose(blend4.weights, [1 / 3, 1 / 3, 1 / 6, 1 / 6])


def test_game_weights_favor_late_and_neutral_games():
    arr = {"site": np.array([1, 0, -1, 0]), "day": np.array([134, 134, 104, 104]),
           "season": np.array([2030, 2028, 2030, 2031])}
    every = np.arange(4)
    np.testing.assert_array_equal(game_weights(arr, every, ODConfig()), 1)
    np.testing.assert_allclose(game_weights(arr, every, ODConfig(late_half_life=30, neutral_weight=2)), [1, 2, 0.5, 1])
    # counted from the last season trained on, not the last in the data
    np.testing.assert_allclose(game_weights(arr, every[:3], ODConfig(season_half_life=2)), [1, 0.5, 1])


@pytest.mark.parametrize("spread", ["margin", "win"])
def test_spread_is_learned_and_the_same_from_either_side(spread):
    """Margins three times as noisy when both teams are volatile."""
    k, n, rng = len(feature_names()), 6000, np.random.default_rng(0)
    i = feature_names().index("tempo")
    a, b = rng.normal(size=(n, k)), rng.normal(size=(n, k))
    a[:, i] = b[:, i] = rng.choice([-1, 1], n)
    o = feature_names().index("off_eff")
    m = 6 * (a[:, o] - b[:, o]) + rng.normal(0, np.where(a[:, i] > 0, 15, 5))
    flip = (m < 0)[:, None]  # the first side is the winner
    a, b, m = np.where(flip, b, a), np.where(flip, a, b), np.abs(m)
    arr = {"w": a, "l": b, "site": np.zeros(n), "ws": 70 + m / 2, "ls": 70 - m / 2, "line": np.full(n, np.nan),
           "day": np.full(n, 50)}
    cfg = ODConfig(hidden=32, epochs=20, batch=256, spread=spread)
    net = fit_od(arr, np.ones(n, bool), [0], cfg, device=CPU)
    xa, xb = (torch.tensor(net.scaler(x)) for x in (a, b))
    site = torch.tensor(rng.integers(-1, 2, n), dtype=torch.float32)
    with torch.no_grad():
        pa, pb, s = net.nets[0].outcome(xa, xb, site)
        pb2, pa2, s2 = net.nets[0].outcome(xb, xa, -site)
    np.testing.assert_allclose(s, s2, atol=1e-5)
    np.testing.assert_allclose(pa - pb, pa2 - pb2, atol=1e-3)
    assert s[a[:, i] > 0].exp().mean() > 1.4 * s[a[:, i] < 0].exp().mean()
