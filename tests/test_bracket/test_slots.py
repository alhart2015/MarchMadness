"""Slot-based bracket: structure, chalk picks and Monte Carlo advancement."""
import numpy as np
import pandas as pd
import pytest

from src.bracket.slots import REACHED, load_season_bracket, pairwise_prob_fn, slot_round

SEASON = 2025  # any season with a 68-team field; real slot structure matters here


@pytest.fixture(scope="module")
def bracket():
    return load_season_bracket(SEASON)


def lower_id_wins(a, b):
    return 1.0 if a < b else 0.0


def test_structure_and_play_order(bracket):
    assert len(bracket.teams) == 68 and len(bracket.games) == 67
    played = set()
    for slot, strong, weak in bracket.games:
        for ref in (strong, weak):
            assert ref in bracket.seed_to_team or ref in played, (slot, ref)
        played.add(slot)
    rounds = [slot_round(s) for s, _, _ in bracket.games]
    assert rounds == sorted(rounds) and rounds.count(0) == 4 and rounds.count(6) == 1


def test_chalk_follows_probabilities(bracket):
    chalk = bracket.chalk(lower_id_wins)
    assert chalk[bracket.games[-1][0]] == min(bracket.teams)
    fixed = {bracket.games[0][0]: bracket.seed_to_team[bracket.games[0][2]]}
    assert bracket.chalk(lower_id_wins, fixed=fixed)[bracket.games[0][0]] == fixed[bracket.games[0][0]]


def test_deterministic_simulation_matches_chalk(bracket):
    adv = bracket.simulate(lower_id_wins, n=50)
    chalk = bracket.chalk(lower_id_wins)
    for slot, _, _ in bracket.games:
        assert adv.at[chalk[slot], REACHED[slot_round(slot)]] == 1.0


def test_coin_flip_simulation_invariants(bracket):
    adv = bracket.simulate(lambda a, b: 0.5, n=2000, seed=1)
    sums = adv.sum()
    for r, expected in zip(["R64", "R32", "S16", "E8", "F4", "NCG", "Champ"], [64, 32, 16, 8, 4, 2, 1]):
        assert sums[r] == pytest.approx(expected)  # R64: 60 byes + 4 play-in winners
    vals = adv[list(REACHED.values())].to_numpy()
    assert (np.diff(vals, axis=1) <= 1e-12).all()  # can't win a later round without the earlier
    assert adv.equals(bracket.simulate(lambda a, b: 0.5, n=2000, seed=1))


def test_pairwise_prob_fn_is_antisymmetric():
    pw = pd.DataFrame({"season": [SEASON], "team_a": [1101], "team_b": [1200], "p_a_wins": [0.7]})
    p = pairwise_prob_fn(pw, SEASON)
    assert p(1101, 1200) == 0.7 and p(1200, 1101) == pytest.approx(0.3)


def test_missing_season_raises():
    with pytest.raises(ValueError, match="Selection Sunday"):
        load_season_bracket(1900)
