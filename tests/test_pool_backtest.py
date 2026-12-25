"""The pool backtest's parts, on real brackets with synthetic probabilities."""
import numpy as np
import pandas as pd
import pytest

from src.bracket.slots import load_season_bracket, pairwise_prob_fn
from src.config import data_path
from src.experiments import pool_backtest as bt
from src.ingest.raw import load_tourney_results
from src.pool import run_bracket, run_pick10, standin
from src.pool.public import pick_rates


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(run_bracket, "SIZES", (25,))
    monkeypatch.setattr(bt, "REAL_CROWD", 200)
    monkeypatch.setattr(bt, "REPORT_BLOCKS", 1)
    for m in (run_bracket, run_pick10):
        monkeypatch.setattr(m, "THREADS", 2)  # replay sets it; restored afterwards
        monkeypatch.setattr(m, "N_SIMS", 100)
        monkeypatch.setattr(m, "N_OPPONENTS", 100)
        monkeypatch.setattr(m, "JUDGE_BLOCKS", 1)


def _without(pairwise, team):
    return pairwise[(pairwise.team_a != team) & (pairwise.team_b != team)]


def test_missing_team_plays_like_its_seed(make_seeded_pairwise):
    bracket, full = load_season_bracket(2021), make_seeded_pairwise([2021])
    winner, loser = bt.NO_CONTEST[2021]
    filled = bt.fill_missing_teams(_without(full, loser), bracket)
    assert len(filled) == len(full) and not filled.duplicated(["team_a", "team_b"]).any()
    assert (filled.team_a < filled.team_b).all()
    p = pairwise_prob_fn(filled, 2021)
    seed = {t: s[1:3] for t, s in bracket.team_to_seed.items()}
    like = [t for t in seed if seed[t] == seed[loser] and t != loser]
    assert p(loser, winner) == pytest.approx(np.mean([p(t, winner) for t in like]))
    pd.testing.assert_frame_equal(bt.fill_missing_teams(full, bracket), full[full.season == 2021])


def test_no_contest_season_has_a_real_bracket(make_seeded_pairwise):
    winner, loser = bt.NO_CONTEST[2021]
    field, seeds, truth = bt.load_field(2021, _without(make_seeded_pairwise([2021]), loser),
                                        bt.add_no_contests(load_tourney_results()))
    assert field.is_valid(truth) and len(seeds) == 64
    advanced = set(field.teams[truth])
    assert winner in advanced and loser not in advanced
    # the game nobody played is no evidence about the model
    table = bt.confidence([(field, seeds, truth)], [np.ones((64, 7)) + np.arange(64)[:, None]])
    assert table["n"].tolist() == [62, 47, 15]


def test_logistic_recovers_the_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 2))
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-x @ [1.2, -0.4]))).astype(float)
    k, se = bt.logistic(x, y, np.arange(len(x)) % 500)
    assert np.all(np.abs(k - [1.2, -0.4]) < 4 * se) and np.all(se < 0.05)


def test_fit_public_recovers_a_public_made_from_its_own_features(monkeypatch, make_seeded_pairwise):
    field, seeds, _ = bt.load_field(2025, make_seeded_pairwise([2025]), load_tourney_results())
    ranks = bt.load_ranks()
    features = bt.public_features(field, seeds, ranks)
    coef = np.tile([-0.05, -0.8, -0.4, -0.2], (7, 1))
    q = pick_rates(field, bt.public_strengths(coef, features))
    monkeypatch.setattr(standin, "load_public_picks", lambda season: pd.DataFrame(q[:, 1:], field.teams, range(1, 7)))
    got = pick_rates(field, bt.public_strengths(bt.fit_public([(field, seeds)], ranks), features))
    np.testing.assert_allclose(got[:, 1:], q[:, 1:], atol=0.02)


def test_sharpening_changes_only_the_last_two_rounds():
    features, coef = np.random.default_rng(1).normal(size=(64, 4)), np.ones((7, 4))
    s, t = (bt.public_strengths(coef, features, k) for k in (1.0, 2.0))
    np.testing.assert_allclose(s[:, :5], t[:, :5])
    np.testing.assert_allclose(s[:, 5:] ** 2, t[:, 5:])


def test_replay_places_every_entry_in_the_real_tournament(small, make_seeded_pairwise):
    if not data_path("public_picks").exists():
        pytest.skip("supplemental data missing")
    field, seeds, truth = bt.load_field(2025, make_seeded_pairwise([2025]), load_tourney_results())
    ranks = bt.load_ranks()
    strengths = bt.public_strengths(bt.fit_public([(field, seeds)], ranks), bt.public_features(field, seeds, ranks))
    rows = pd.DataFrame(bt.replay((field, seeds, truth, "fitted", strengths)))
    assert sorted(zip(rows.game, rows.entry)) == [(g, e) for g in ("bracket", "pick10") for e in ("chalk", "pick")]
    chances = rows[["real", "real beaten"] + [f"claimed x{k}" for k in bt.TRUTHS]]
    assert ((chances >= 0) & (chances <= 1)).all().all()
    chalk = rows[(rows.game == "bracket") & (rows.entry == "chalk")].iloc[0]
    points = run_bracket.slot_points(field, run_bracket.round_scoring())
    assert chalk["real pts"] == ((field.fill() == truth) * points).sum()
    assert bt.summarize(rows)["pool"].tolist() == [25, run_pick10.pool_config("pick10")["entrants"]]
