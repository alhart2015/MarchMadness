"""The pick-10 pool: scoring, valid picks, the opponent sampler, the search.
Real bracket structure (2025 seeds and slots), synthetic probabilities."""
from itertools import permutations

import numpy as np
import pytest

from src.bracket.slots import load_season_bracket, slot_round
from src.pool.field import build_field
from src.pool.pick10 import (Rules, best_expected, entry_scores, expected_value, is_valid,
                             local_search, points_by_wins, sample_entries, team_points, team_seeds,
                             wins)

RULES = Rules()


@pytest.fixture(scope="module")
def setup():
    season = load_season_bracket(2025)
    seed = {t: int(s[1:3]) for s, t in season.seed_to_team.items()}

    def p(a, b):
        d = seed[b] - seed[a] + (0.01 if a < b else -0.01)
        return 1 / (1 + np.exp(-0.3 * d))
    ff = {s: season.seed_to_team[strong] for s, strong, _ in season.games if slot_round(s) == 0}
    field = build_field(season, p, ff)
    return field, team_seeds(field, season)


def test_points_by_wins():
    t = points_by_wins(np.array([1, 12]), RULES)
    assert t[0].tolist() == [0, 1, 2, 3, 4 + 6, 5 + 16, 6 + 34]
    assert t[1].tolist() == [0, 12, 24, 36, 48 + 6, 60 + 16, 72 + 34]


def test_team_points_of_chalk(setup):
    field, seeds = setup
    chalk = field.fill()
    w = wins(chalk[None])[0]
    assert w.sum() == 63 and sorted(np.bincount(w))[-1] == 32  # 32 first-round losers
    pts = team_points(chalk[None], seeds, RULES)[0]
    champ = chalk[-1]
    assert pts[champ] == seeds[champ] * 6 + 34
    assert (pts[w == 0] == 0).all()


def test_expected_value_matches_simulation(setup):
    field, seeds = setup
    winners = field.simulate(4000, np.random.default_rng(0))
    reach = np.zeros((64, 7))
    w = wins(winners)
    for r in range(1, 7):
        reach[:, r] = (w >= r).mean(0)
    assert np.allclose(expected_value(reach, seeds, RULES), team_points(winners, seeds, RULES).mean(0), atol=1e-4)


def test_best_expected_is_valid_and_swap_optimal(setup):
    _, seeds = setup
    value = np.random.default_rng(1).random(64) * 10 + 20 * (seeds <= 2)
    best = best_expected(value, seeds, RULES)
    assert is_valid(best, seeds, RULES)
    for i in range(len(best)):
        for t in np.setdiff1d(np.arange(64), best):
            trial = best.copy()
            trial[i] = t
            if is_valid(trial, seeds, RULES):
                assert value[trial].sum() <= value[best].sum() + 1e-12


def test_is_valid(setup):
    _, seeds = setup
    ones = np.flatnonzero(seeds == 1)
    fives = np.flatnonzero(seeds >= 5)
    assert is_valid(np.r_[ones[:1], fives[:9]], seeds, RULES)
    assert not is_valid(np.r_[ones[:2], fives[:8]], seeds, RULES)      # two 1-seeds
    assert not is_valid(fives[:9], seeds, RULES)                        # nine teams
    assert not is_valid(np.r_[fives[:9], fives[:1]], seeds, RULES)      # repeated team


def test_sampled_entries_are_valid_and_cold_ones_agree(setup):
    _, seeds = setup
    value = np.random.default_rng(2).random(64) * 10
    rng = np.random.default_rng(3)
    e = sample_entries(value, seeds, 500, 2.0, rng, RULES)
    assert all(is_valid(x, seeds, RULES) for x in e)
    cold = sample_entries(value, seeds, 20, 1e-6, rng, RULES)
    assert all((np.sort(x) == best_expected(value, seeds, RULES)).all() for x in cold)


def test_sampler_law_is_sequential_softmax_over_allowed_teams():
    """Three teams of capped seed 1, one of seed 5; pick 2. Exact law: draw
    one by softmax, then one from those still allowed."""
    rules = Rules(n_picks=2, capped=(1,), bonus={})
    seeds = np.array([1, 1, 1, 5])
    value = np.array([1.0, 0.0, -0.5, 0.3])
    w = np.exp(value)
    exact = {}
    for a, b in permutations(range(4), 2):
        if seeds[a] == 1 and seeds[b] == 1:
            continue
        rest = [k for k in range(4) if k != a and not (seeds[a] == 1 and seeds[k] == 1)]
        key = frozenset((a, b))
        exact[key] = exact.get(key, 0) + w[a] / w.sum() * w[b] / w[rest].sum()
    e = sample_entries(value, seeds, 200_000, 1.0, np.random.default_rng(4), rules)
    for key, pr in exact.items():
        got = np.mean([frozenset(x) == key for x in e.tolist()])
        assert abs(got - pr) < 0.005, (sorted(key), got, pr)


def test_entry_scores(setup):
    field, seeds = setup
    pts = team_points(field.simulate(300, np.random.default_rng(5)), seeds, RULES)
    picks = sample_entries(np.zeros(64), seeds, 7, 1.0, np.random.default_rng(6), RULES)
    many = entry_scores(pts, picks)
    assert many.shape == (300, 7)
    for k in range(7):
        assert np.allclose(many[:, k], entry_scores(pts, picks[k].astype(int)))


def test_local_search_reaches_the_additive_optimum(setup):
    _, seeds = setup
    value = np.random.default_rng(7).random(64)
    start = np.flatnonzero(seeds >= 5)[:10]
    best, v = local_search(start, lambda pk: value[pk].sum(), seeds, RULES)
    assert is_valid(best, seeds, RULES)
    assert v == pytest.approx(value[best_expected(value, seeds, RULES)].sum())
