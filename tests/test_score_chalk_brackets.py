"""Tests for src/score_chalk_brackets.score_pairwise_path."""
import pytest
from src.score_chalk_brackets import score_pairwise_path


def test_missing_pairwise_path_raises():
    with pytest.raises(FileNotFoundError):
        score_pairwise_path("output/this_does_not_exist.csv")


SEASONS = [2019, 2024]


def _strength(season):
    """Ordinal of how far each team went: the day of its last tournament
    game, champion bumped above everyone. The winner of any game outranks
    its loser, so favoring higher strength picks every actual winner."""
    from tests.conftest import RAW_KAGGLE_DIR
    import pandas as pd
    res = pd.read_csv(RAW_KAGGLE_DIR / "MNCAATourneyCompactResults.csv")
    res = res[res.Season == season]
    last = {}
    for _, g in res.sort_values("DayNum").iterrows():
        last[int(g.WTeamID)] = last[int(g.LTeamID)] = int(g.DayNum)
    final = res.loc[res.DayNum.idxmax()]
    last[int(final.WTeamID)] += 1000
    return last


def _oracle(frame, invert=False):
    out = frame.copy()
    for season in SEASONS:
        st = _strength(season)
        m = out.season == season
        a = out.loc[m, "team_a"].map(st).fillna(-1)
        b = out.loc[m, "team_b"].map(st).fillna(-1)
        out.loc[m, "p_a_wins"] = (b > a).astype(float) if invert else (a > b).astype(float)
    return out


def _score(frame, tmp_path, name):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return score_pairwise_path(path)


def test_oracle_probabilities_score_the_maximum(make_seeded_pairwise, tmp_path):
    out = _score(_oracle(make_seeded_pairwise(SEASONS)), tmp_path, "oracle.csv")
    # 32*1 + 16*2 + 8*4 + 4*8 + 2*16 + 1*32 per season
    assert out["per_season_pts"] == {s: 192.0 for s in SEASONS}
    assert out["total_pts"] == 192.0 * len(SEASONS)


def test_inverted_oracle_scores_zero(make_seeded_pairwise, tmp_path):
    out = _score(_oracle(make_seeded_pairwise(SEASONS), invert=True), tmp_path, "anti.csv")
    assert out["total_pts"] == 0.0


def test_score_is_invariant_to_pair_orientation(make_seeded_pairwise, tmp_path):
    frame = make_seeded_pairwise(SEASONS, rng_seed=7)
    mirrored = frame.rename(columns={"team_a": "team_b", "team_b": "team_a"})
    mirrored["p_a_wins"] = 1.0 - frame["p_a_wins"]
    assert _score(frame, tmp_path, "f.csv") == _score(mirrored, tmp_path, "m.csv")
