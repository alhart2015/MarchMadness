"""The pretrained network is antisymmetric and learns offense and defense."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.asof import feature_names
from src.experiments.pretrain import ODConfig, fit_od, game_arrays
from src.experiments.run_pretrain import blend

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
