"""Pool strategy: the bracket arrays, simulation, public-pick sampling and
pool placement. Real bracket structure (2025 seeds and slots), synthetic
probabilities and picks."""
import numpy as np
import pandas as pd
import pytest

from src.bracket.slots import load_season_bracket, slot_round
from src.pool.bracket_pool import Pool, candidates, improve, reach, scores, slot_points
from src.pool.field import build_field
from src.pool.public import fit_strengths, pick_rates, sample_brackets, shares

SCORING = [1, 2, 4, 8, 16, 32]


@pytest.fixture(scope="module")
def season():
    return load_season_bracket(2025)


@pytest.fixture(scope="module")
def field(season):
    seed = {t: int(s[1:3]) for s, t in season.seed_to_team.items()}

    def p(a, b):  # better seed favored; ties broken by TeamID
        d = seed[b] - seed[a] + (0.01 if a < b else -0.01)
        return 1 / (1 + np.exp(-0.3 * d))
    ff = {s: season.seed_to_team[strong] for s, strong, _ in season.games if slot_round(s) == 0}
    return build_field(season, p, ff)


def test_field_shape_and_chalk(field):
    assert len(field.teams) == 64 and len(set(field.teams)) == 64
    assert np.bincount(field.rounds)[1:].tolist() == [32, 16, 8, 4, 2, 1]
    chalk = field.fill()
    assert field.is_valid(chalk)
    assert np.allclose(field.prob + field.prob.T, 1)  # antisymmetric, 0.5 on the diagonal


def test_first_four_must_be_given(season):
    with pytest.raises(ValueError, match="First Four"):
        build_field(season, lambda a, b: 0.5, {})


def test_forced_picks(field):
    chalk = field.fill()
    final = len(field.slots) - 1
    underdog = int(np.argmin(field.prob.sum(1)))  # weakest team
    b = field.fill({underdog: 6})
    assert field.is_valid(b) and b[final] == underdog
    assert (b[field.rounds == 1] != chalk[field.rounds == 1]).sum() == 1
    with pytest.raises(ValueError, match="both forced"):
        field.fill({int(field.left[0]): 1, int(field.right[0]): 1})


def test_simulation_is_valid_and_follows_probabilities(field):
    w = field.simulate(20_000, np.random.default_rng(0))
    assert all(field.is_valid(x) for x in w[:200])
    a, b = field.left[0], field.right[0]
    assert abs((w[:, 0] == a).mean() - field.prob[a, b]) < 0.01


def test_pick_rates_match_sampling_and_the_fit_recovers_them(field):
    rng = np.random.default_rng(1)
    s_true = np.exp(rng.normal(size=(64, 7)))
    target = pick_rates(field, s_true)
    assert np.allclose(target[:, 1:].sum(0), [32, 16, 8, 4, 2, 1])
    sampled = sample_brackets(field, s_true, 40_000, rng)
    for r in (1, 4, 6):
        assert np.abs(reach(sampled, field, r) - target[:, r]).max() < 0.015
    s = fit_strengths(field, target)
    assert np.abs(pick_rates(field, s) - target).max() < 1e-3


def test_shares_rescale_incomplete_brackets(field):
    s_true = np.exp(np.random.default_rng(2).normal(size=(64, 7)))
    target = pick_rates(field, s_true)
    picks = pd.DataFrame(target[:, 1:] * 0.98, index=field.teams, columns=range(1, 7))
    q = shares(field, picks)
    assert np.allclose(q[:, 1:], target[:, 1:])
    with pytest.raises(ValueError, match="no public picks"):
        shares(field, picks.iloc[1:])


def test_scores(field):
    pts = slot_points(field, SCORING)
    w = field.simulate(50, np.random.default_rng(3))
    assert (scores(w[0], w[:1], pts) == 192).all()
    s = scores(w, w, pts)
    assert (np.diag(s) == 192).all() and (s <= 192).all()


def test_pool_placement():
    rng = np.random.default_rng(4)
    opp = rng.integers(1, 100, size=(1000, 500))
    pool = Pool.build(opp, 25, rng)
    top = pool.metrics(np.full(1000, 150))
    assert top["top1"] == 1 and top["beaten"] == 1
    bottom = pool.metrics(np.zeros(1000, dtype=int))
    with pytest.raises(ValueError):
        pool.metrics(np.full(1000, -1))
    assert bottom["top1"] == 0 and bottom["beaten"] == 0
    same = Pool.build(np.full((10, 5), 7), 25, rng).metrics(np.full(10, 7))
    assert np.isclose(same["top1"], 1 / 25) and np.isclose(same["top3"], 3 / 25) and same["beaten"] == 0.5


def test_candidates_and_improve(field):
    rng = np.random.default_rng(5)
    w = field.simulate(2_000, rng)
    cands = candidates(field, w, n_champ=4, n_f4=2)
    assert len(cands) == 4 * 2 ** 3 * 2
    final = len(field.slots) - 1
    for f in cands[:20]:
        b = field.fill(f)
        champ = [t for t, r in f.items() if r == 6][0]
        assert field.is_valid(b) and b[final] == champ
    pts = slot_points(field, SCORING)
    judge = lambda b: float(scores(b, w, pts).mean())
    f, best, value = improve(field, cands[0], judge)
    assert field.is_valid(best) and value >= judge(field.fill(cands[0]))


def test_first_four_winners_given_or_missing(season):
    from src.pool.run_bracket import first_four_winners
    ff = [(s, season.seed_to_team[a], season.seed_to_team[b]) for s, a, b in season.games if slot_round(s) == 0]
    none = pd.DataFrame(columns=["Season", "WTeamID", "LTeamID"])
    with pytest.raises(ValueError, match="--first-four"):
        first_four_winners(season, none)
    weak = [b for _, _, b in ff]
    assert first_four_winners(season, none, [str(t) for t in weak]) == {s: b for s, _, b in ff}
    with pytest.raises(ValueError, match="one winner per First Four game"):
        first_four_winners(season, none, weak[:-1])
    with pytest.raises(ValueError, match="one winner per First Four game"):
        first_four_winners(season, none, [ff[0][1], ff[0][2]] + weak[2:])  # both teams of one game
