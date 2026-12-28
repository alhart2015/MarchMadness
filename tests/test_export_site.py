"""The website export: factor shares and the sentences made from them."""
import json

import numpy as np
import pandas as pd
import pytest

from src import explain
from src.explain import FACTORS, TABULAR, blend_shares, od_values, sequence_values, shapley, subsets, tabular_values
from src.export_site import (FACTS, build_export, check_forecast, clause, display_name, margin_sd, matchup, ordinal,
                             reasons, team_stats)
from src.bracket.slots import SeasonBracket
from src.models.matchup import expand_feature_cols
from src.models.pretrain import ODConfig, fit_od, input_names
from src.models.sequence import SeqConfig, fit_sequence
from tests.test_models.test_sequence import SMALL, _arrays, _games


class Linear:
    """P = sigmoid(X @ w)."""
    def __init__(self, w):
        self.w = w

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(X.to_numpy(float) @ self.w)))
        return np.column_stack([1 - p, p])


def test_shapley_splits_an_interaction_evenly_and_adds_up():
    keep = subsets(3)
    v = (2.0 * keep[:, 0] + 3.0 * (keep[:, 1] & keep[:, 2]))[:, None]
    np.testing.assert_allclose(shapley(v)[:, 0], [2, 1.5, 1.5])
    v = np.random.default_rng(0).normal(size=(16, 5))
    np.testing.assert_allclose(shapley(v).sum(0), v[-1] - v[0])


def test_a_linear_models_shares_are_its_terms():
    factors = {"offense": ["adj_oe", "off_efg"], "coach": ["coach_career_wins"]}
    cols, w = expand_feature_cols(["adj_oe", "off_efg", "coach_career_wins"]), np.array([.2, -.1, .4])
    X = pd.DataFrame(np.random.default_rng(1).normal(size=(7, 3)), columns=cols)
    shares, logit = blend_shares([(list(factors), tabular_values(Linear(w), X, factors, chunk=3))], [1.0])
    terms = X.to_numpy() * w
    np.testing.assert_allclose(shares["offense"], terms[:, 0] + terms[:, 1], atol=1e-9)
    np.testing.assert_allclose(shares["coach"], terms[:, 2], atol=1e-9)
    np.testing.assert_allclose(shares.sum(axis=1), logit, atol=1e-9)
    assert (shares[[f for f in FACTORS if f not in factors]] == 0).all().all()


def test_every_feature_needs_exactly_one_factor():
    cols = [c for group in TABULAR.values() for c in group]
    assert len(cols) == len(set(cols)) and set(TABULAR) <= set(FACTORS)
    with pytest.raises(ValueError, match="new_feature"):
        explain.tabular_factors(["adj_oe", "new_feature"])


@pytest.fixture(scope="module")
def season():
    games = _games()
    arr = _arrays(games)
    n = len(games)
    view = arr["view"].loc[2031].to_numpy()
    # Selection Sunday, and early sides whose two teams have played unequally often
    early = np.arange(4)
    a, b = np.r_[view[:-1], early], np.r_[view[1:], early + n + 30]
    return games, arr, a, b


@pytest.mark.parametrize("ratings", [True, False])
def test_network_values_run_from_the_forecast_to_its_mirror_image(season, ratings):
    games, arr, a, b = season
    every = np.ones(len(games), bool)
    seq = fit_sequence(arr, every, [0], SeqConfig(ratings=ratings, **SMALL), device="cpu")
    factors, v = sequence_values(seq, a, b, chunk=5)
    p = seq.side_prob(a, b, np.zeros(len(a)))
    np.testing.assert_allclose(1 / (1 + np.exp(-v[-1])), p, atol=1e-5)
    np.testing.assert_allclose(v, -v[::-1], atol=1e-4)  # keeping S mirrors keeping all but S
    assert {"schedule", "market", "offense"} <= set(factors)

    od = fit_od(arr, every, [0], ODConfig(hidden=16, epochs=2, batch=64), device="cpu")
    table = arr["table"][arr["own"]]
    names = input_names(pd.DataFrame(columns=[]))
    _, v = od_values(od, table[a], table[b], names)
    np.testing.assert_allclose(1 / (1 + np.exp(-v[-1])), od.margin(table[a], table[b])[1], atol=1e-6)
    np.testing.assert_allclose(v, -v[::-1], atol=1e-4)


def _stats(teams, seed=0):
    rng = np.random.default_rng(seed)
    cols = sorted({f[0] for facts in FACTS.values() for f in facts})
    s = pd.DataFrame({c: rng.uniform(1, 100, len(teams)) for c in cols}, index=teams)
    return s.assign(wins=20, losses=10)


def test_a_reason_never_contradicts_its_stat():
    stats = _stats(range(12))
    better = {f[0]: f[1] for facts in FACTS.values() for f in facts}
    share = pd.Series(1.0, index=FACTORS)
    for i in range(11):
        a, b = stats.loc[i], stats.loc[i + 1]
        for r in reasons(share, a, b, n=99)[0]:
            assert better[r["stat"]] * (a[r["stat"]] - b[r["stat"]]) > 0
        for f in FACTORS:  # the two teams cannot both be better at one factor
            for any_gap in (True, False):
                assert not (clause(f, a, b, any_gap) and clause(f, b, a, any_gap))


def test_reasons_follow_the_model_and_skip_what_no_stat_supports():
    a, b = (_stats([0]).loc[0].copy() for _ in range(2))
    a["market_rating"], b["market_rating"] = 20, 10
    a["coach_wins"], b["coach_wins"] = 9, 1
    a["schedule_rank"], b["schedule_rank"] = 78, 82  # too close to mention
    share = pd.Series({"coach": 1.0, "schedule": 3.0, "market": 2.0, "offense": -4.0, "form": 0.01})
    share["schedule"] = 0.5
    named, unnamed = reasons(share, a, b)
    assert [r["factor"] for r in named] == ["market", "coach"]
    assert [r["factor"] for r in unnamed] == ["schedule"]
    a["market_rating"] = np.nan  # the largest factor, now without a stat
    named, unnamed = reasons(share, a, b)
    assert [r["factor"] for r in named] == ["coach"]
    assert [r["factor"] for r in unnamed] == ["market", "schedule"]


def test_a_close_stat_is_named_only_for_a_large_factor():
    a, b = _stats([0]).loc[0].copy(), _stats([0]).loc[0].copy()
    a["computer_rank"], b["computer_rank"] = 263, 305
    assert reasons(pd.Series({"rankings": 1.0, "other": 1.0}), a, b)[0][0]["stat"] == "computer_rank"
    assert reasons(pd.Series({"rankings": 1.0, "other": 9.0}), a, b)[0] == []


@pytest.mark.parametrize("factor, main, second", [("form", "recent_rank", "last10_margin"), ("results", "margin", "win_pct"),
                                                  ("roster", "last_season_rank", "returning")])
def test_a_second_choice_stat_never_contradicts_the_main_one(factor, main, second):
    a, b = _stats([0]).loc[0].copy(), _stats([0]).loc[0].copy()
    a[second], b[second] = 90, 10
    assert clause(factor, a, b)["stat"] == second  # level on the main stat
    better = {f[0]: f[1] for f in FACTS[factor]}[main]
    a[main] -= better * 0.5
    assert clause(factor, a, b) is None


def test_raw_scoring_is_not_used_against_the_adjusted_rank():
    a, b = _stats([0, 1]).loc[0].copy(), _stats([0, 1]).loc[1].copy()
    a["ppg"], b["ppg"], a["offense_rank"], b["offense_rank"] = 90, 70, 200, 10
    assert clause("offense", a, b) is None
    assert clause("offense", b, a)["stat"] == "offense_rank"


def test_matchup_is_told_from_the_favorites_side():
    stats, names = _stats([1, 2]), {1: "Aa", 2: "Bb"}
    row = pd.Series({"team_a": 1, "team_b": 2, "p_a_wins": 0.3, **{f: -0.1 for f in FACTORS}})
    m = matchup(row, stats, names, 11.0)
    assert (m["favorite"], m["underdog"], m["p"]) == (2, 1, 0.7) and m["margin"] > 0
    assert m["reasons"]
    for r in m["reasons"] + m["underdog_reasons"]:
        assert r["heading"] and r["detail"]
    mirror = matchup(pd.Series({"team_a": 2, "team_b": 1, "p_a_wins": 0.7, **{f: 0.1 for f in FACTORS}}), stats, names, 11.0)
    assert mirror == m


def test_the_largest_factor_is_always_shown():
    stats = _stats([1, 2])
    stats["market_rating"] = [10, 20]  # against the favorite, team 1
    row = {f: 0.0 for f in FACTORS} | {"team_a": 1, "team_b": 2, "p_a_wins": 0.7, "market": 0.8}
    (top,) = matchup(pd.Series(row), stats, {}, 11.0)["reasons"]
    assert top["factor"] == "market" and top["stat"] is None and "largest factor" in top["detail"]


def test_a_lead_that_rounds_to_a_tie_is_not_a_reason():
    a, b = _stats([0]).loc[0].copy(), _stats([0]).loc[0].copy()
    a["market_rating"], b["market_rating"] = 10.04, 10.0
    a["margin"], b["margin"] = 5.04, 4.96  # both print as +5.0
    assert clause("market", a, b, any_gap=True) is None and clause("results", a, b, any_gap=True) is None


def test_margin_scale_uses_earlier_tournaments_only():
    pairwise = pd.DataFrame({"season": [2030, 2031], "team_a": 1, "team_b": 2, "p_a_wins": [0.8413447, 0.9]})
    results = pd.DataFrame({"Season": [2030, 2031], "WTeamID": 1, "LTeamID": 2, "WScore": [81, 99], "LScore": [70, 50]})
    assert margin_sd(pairwise, results, 2031) == pytest.approx(11, abs=1e-4)


def test_team_stats_count_every_game_from_both_sides():
    reg = pd.DataFrame({"Season": 2031, "DayNum": [1, 2, 3], "WTeamID": [1, 2, 1], "LTeamID": [2, 3, 3],
                        "WScore": [80, 70, 90], "LScore": [60, 69, 50]})
    ratings = pd.DataFrame({c: [3.0, 2.0, 1.0] for c in ("off_eff", "off_recent", "vegas", "prior_off", "r_kept")}
                           | {c: [0.0, 0.0, 0.0] for c in ("def_eff", "def_recent", "prior_def")}, index=[1, 2, 3])
    features = pd.DataFrame({"massey_composite": [1.0, 2.0], "coach_career_wins": [4.0, 0.0]}, index=[1, 2])
    s = team_stats(2031, reg, features, ratings)
    assert s.loc[1, ["wins", "losses", "ppg", "opp_ppg", "margin"]].tolist() == [2, 0, 85, 55, 30]
    assert s.loc[2, ["wins", "losses", "ppg"]].tolist() == [1, 1, 65]
    assert s["offense_rank"].tolist() == [1, 2, 3]
    assert s["schedule_rank"].tolist() == [3, 2, 1]  # 3 faced teams 1 and 2


def test_export_of_a_small_bracket():
    seeds = {"W01": 1, "W02": 2, "X01": 3, "X02": 4}
    bracket = SeasonBracket(2031, [("R1W1", "W01", "W02"), ("R1X1", "X01", "X02"), ("R2WX", "R1W1", "R1X1")], seeds)
    pairs = [(a, b) for a in range(1, 5) for b in range(a + 1, 5)]
    factors = pd.DataFrame([{"season": 2031, "team_a": a, "team_b": b, "p_a_wins": 0.6, **{f: 0.04 for f in FACTORS}}
                            for a, b in pairs])
    results = pd.DataFrame({"DayNum": [136, 136, 138], "WTeamID": [1, 4, 4], "LTeamID": [2, 3, 1], "WScore": 70,
                            "LScore": 60, "NumOT": 0})
    names = {t: f"Team {t}" for t in range(1, 5)}
    e = build_export(factors, None, bracket, _stats(range(1, 5)), results, names, {"W": "East", "X": "West"}, 11.0, sims=200)
    json.dumps(e, allow_nan=False)
    assert len(e["matchups"]) == 6 and e["meta"]["champion"] == 4
    assert [g["correct"] for g in e["games"]] == [True, False, False] and e["meta"]["correct"] == 1
    for g in e["games"]:
        m = e["matchups"][g["matchup"]]
        assert {m["favorite"], m["underdog"]} == {g["winner"], g["loser"]}
    assert [b["winner"] for b in e["bracket"]] == [1, 3, 1]
    with pytest.raises(ValueError, match="not over"):
        build_export(factors, None, bracket, _stats(range(1, 5)), results[:2], names, {"W": "East", "X": "West"}, 11.0, sims=10)


def test_a_different_forecast_is_refused():
    f = pd.DataFrame({"season": 2031, "team_a": [1, 1], "team_b": [2, 3], "p_a_wins": [0.6, 0.7]})
    assert check_forecast(f, f, 2031) == 0
    for other in (f.assign(p_a_wins=[0.6, 0.72]), f[:1]):
        with pytest.raises(ValueError, match="canonical"):
            check_forecast(other, f, 2031)


def test_words():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 102, 111, 113)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "102nd", "111th", "113th"]
    assert [display_name(n) for n in ("Ohio St", "St Mary's CA", "Duke", "NC State")] == [
        "Ohio State", "Saint Mary's", "Duke", "NC State"]


def test_a_clear_second_stat_is_preferred_to_a_tiny_lead_in_the_first():
    a, b = _stats([0]).loc[0].copy(), _stats([0]).loc[0].copy()
    a["ppg"], b["ppg"], a["offense_rank"], b["offense_rank"] = 75.4, 75.0, 10, 60
    assert reasons(pd.Series({"offense": 1.0}), a, b)[0][0]["stat"] == "offense_rank"
