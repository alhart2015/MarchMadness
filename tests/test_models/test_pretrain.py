"""The pretrained network is antisymmetric and learns offense and defense."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.run_pretrain import blend
from src.features.asof import BOX, SYSTEMS, feature_names
from src.models.loso import run_loso
from src.models.pretrain import ODConfig, PretrainedMember, fit_od, game_arrays, pretrained_member
from src.models.stage1 import Stage1Blend
from src.predict_season import forecast_pairwise
from tests.test_features.test_asof import RANKS, _games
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
def test_pretrained_member_stops_at_its_last_season(monkeypatch, seeded, through):
    """Later games change nothing: those after a forecast's target, or, for
    LOSO, those of a season whose field is not set (no feature rows)."""
    import src.models.pretrain as pretrain
    games = _games(seasons=(2030, 2031, 2032))
    fm = pd.DataFrame([(s, 1000 + t) for s in seeded for t in range(12)],
                      columns=["Season", "TeamID"])
    ranks = pd.concat([RANKS.assign(Season=2030, SystemName=s) for s in SYSTEMS])
    build = pretrain.build
    monkeypatch.setattr(pretrain, "build", lambda g: build(g, ranks))
    monkeypatch.setattr(pretrain, "default_device", lambda: CPU)

    def member(g):
        monkeypatch.setattr(pretrain, "load_games", lambda: g)
        return pretrained_member(fm, [0], through=through, cfg=ODConfig(hidden=8, epochs=1, batch=64))
    a = member(games)
    b = member(games.assign(WScore=games.WScore.where(games.Season < 2032, 150)))
    assert a.last_season == 2031 and set(a.p.index.get_level_values("season")) == {2030, 2031}
    pd.testing.assert_series_equal(a.p, b.p)


def _box_net(box_weight, arr, **kw):
    return fit_od(arr, np.ones(len(arr["ws"]), bool), [0],
                  ODConfig(hidden=32, epochs=15, batch=256, box_weight=box_weight, **kw), device=CPU)


def test_box_heads_learn_each_teams_own_stats():
    """Planted: a team's turnovers come from its offense and the opposing
    defense. The head recovers them for both teams, and swapping the teams
    swaps the predictions."""
    arr, rng = _arr(), np.random.default_rng(3)
    o, d = feature_names().index("off_tov"), feature_names().index("def_tov")
    t = BOX.index("tov")
    for me, opp, key in (("w", "l", "wbox"), ("l", "w", "lbox")):
        arr[key] = rng.normal(size=(3000, len(BOX)))
        arr[key][:, t] = 18 + 2 * arr[me][:, o] + arr[opp][:, d] + rng.normal(0, 1, 3000)
    fitted = _box_net(1.0, arr)
    a, b = (torch.tensor(fitted.scaler(arr[k])) for k in ("w", "l"))
    site = torch.zeros(3000)
    with torch.no_grad():
        _, _, wb, lb = fitted.nets[0](a, b, site, with_box=True)
        _, _, lb2, wb2 = fitted.nets[0](b, a, site, with_box=True)
    assert np.corrcoef(wb[:, t], arr["wbox"][:, t])[0, 1] > 0.8
    assert np.corrcoef(lb[:, t], arr["lbox"][:, t])[0, 1] > 0.8
    np.testing.assert_allclose(wb, wb2, atol=1e-5)
    np.testing.assert_allclose(lb, lb2, atol=1e-5)


def test_without_box_heads_the_network_is_unchanged_by_box_scores():
    arr = _arr(600)
    plain = _box_net(0.0, arr).margin(arr["w"], arr["l"])[0]
    arr["wbox"] = arr["lbox"] = np.full((600, len(BOX)), np.nan)
    np.testing.assert_array_equal(plain, _box_net(0.0, arr).margin(arr["w"], arr["l"])[0])
