"""The past-only gate: folds never train on their own or later seasons, and
the rule is applied as stated."""
import numpy as np

from src.experiments import gate


def test_past_only_trains_on_earlier_seasons_only():
    season = np.repeat(np.arange(2010, 2016), 3)
    tests, trains = gate.past_only(season, [2013, 2015])
    for s, test, train in zip([2013, 2015], tests, trains, strict=True):
        assert (season[test] == s).all() and test.sum() == 3
        assert (season[train] < s).all() and train.sum() == 3 * (s - 2010)


def test_judged_leaves_out_early_and_tuning_seasons():
    season = np.arange(2003, 2027)
    out = gate.judged(season)
    assert min(out) == gate.FIRST
    assert not set(out) & set(gate.TUNED_ON)
    assert set(out) | set(gate.TUNED_ON) == set(range(gate.FIRST, 2027))


def _arr(n_seasons=10, per=50):
    return {"season": np.repeat(np.arange(2013, 2013 + n_seasons), per)}


def test_verdict_passes_a_steady_gain_and_fails_a_small_or_noisy_one():
    arr = _arr()
    seasons = list(np.unique(arr["season"]))
    base = np.full(len(arr["season"]), 0.6)
    steady = np.full_like(base, 0.61)  # better by about 0.0165 in every season
    assert gate.verdict(steady, base, arr, seasons)[2]
    tiny = np.full_like(base, 0.6001)  # better, but by less than MIN_GAIN
    d, se, ok = gate.verdict(tiny, base, arr, seasons)
    assert d < 0 and not ok
    swings = base.copy()  # better by a lot in one season, worse in the rest
    swings[arr["season"] == 2013] = 0.9
    swings[arr["season"] != 2013] = 0.595
    d, se, ok = gate.verdict(swings, base, arr, seasons)
    assert d < -gate.MIN_GAIN and -d < 2 * se and not ok


def test_verdict_fails_a_gain_that_hurts_recent_seasons():
    arr = _arr(n_seasons=12)  # 2013-2024
    seasons = list(np.unique(arr["season"]))
    base = np.full(len(arr["season"]), 0.6)
    p = np.where(arr["season"] < gate.RECENT, 0.63, 0.598)
    d, se, ok = gate.verdict(p, base, arr, seasons)
    assert d < -gate.MIN_GAIN and -d >= 2 * se and not ok
    assert gate.verdict(p, base, arr, [s for s in seasons if s < gate.RECENT])[2]


def test_half_is_symmetric_and_keeps_agreement():
    p, q = np.array([0.2, 0.7, 0.5]), np.array([0.4, 0.7, 0.9])
    assert np.allclose(gate.half(p, q), gate.half(q, p))
    assert np.allclose(gate.half(p, 1 - p), 0.5)
    assert np.isclose(gate.half(q, q)[1], 0.7)
