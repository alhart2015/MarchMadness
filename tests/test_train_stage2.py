"""Unit tests for src/train_stage2.py (the stage-2 seed-aware corrector).

All inputs are small synthetic frames, so these tests assert how the code
behaves -- not what any generated output/ artifact happens to contain.
"""
import numpy as np
import pandas as pd
import pytest

from src.train_stage2 import (
    build_v8_pairwise,
    fit_stage2,
    load_per_game_data,
    parse_seed,
    stage2_features,
)


@pytest.mark.parametrize("raw, expected", [
    ("W01", 1), ("X16", 16), ("W11a", 11), ("Z16b", 16), (None, None), (float("nan"), None),
])
def test_parse_seed(raw, expected):
    assert parse_seed(raw) == expected


def _write(tmp_path, name, rows):
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_load_per_game_data_orients_and_symmetrizes(tmp_path):
    pairwise = _write(tmp_path, "pw.csv", [
        {"season": 2024, "team_a": 1, "team_b": 2, "p_a_wins": 0.10},  # superseded
        {"season": 2024, "team_a": 1, "team_b": 2, "p_a_wins": 0.30},  # last wins
        {"season": 2024, "team_a": 3, "team_b": 4, "p_a_wins": 0.80},
        {"season": 2026, "team_a": 1, "team_b": 2, "p_a_wins": 0.50},
    ])
    results = _write(tmp_path, "res.csv", [
        {"Season": 2024, "WTeamID": 2, "LTeamID": 1},  # higher id won
        {"Season": 2024, "WTeamID": 3, "LTeamID": 4},
        {"Season": 2024, "WTeamID": 5, "LTeamID": 6},  # no stage-1 prob -> skipped
        {"Season": 2026, "WTeamID": 1, "LTeamID": 2},  # outside backtest -> skipped
    ])
    seeds = _write(tmp_path, "seeds.csv", [
        {"Season": 2024, "Seed": "W01", "TeamID": 1},
        {"Season": 2024, "Seed": "W16", "TeamID": 2},
        {"Season": 2024, "Seed": "X11a", "TeamID": 3},
        {"Season": 2024, "Seed": "X06", "TeamID": 4},
        {"Season": 2024, "Seed": "Y01", "TeamID": 5},
        {"Season": 2024, "Seed": "Y16", "TeamID": 6},
        {"Season": 2026, "Seed": "W01", "TeamID": 1},
        {"Season": 2026, "Seed": "W16", "TeamID": 2},
    ])

    df = load_per_game_data(pairwise, results, seeds).set_index(["team_a", "team_b"])

    assert len(df) == 4  # 2 usable games x 2 orientations
    assert set(df["season"]) == {2024}
    # Winner team 2 is the pair's team_b, so p_w = 1 - p_a_wins (dedup kept 0.30).
    assert df.loc[(2, 1), "p_stage1"] == pytest.approx(0.70)
    assert df.loc[(1, 2), "p_stage1"] == pytest.approx(0.30)
    assert df.loc[(3, 4), "p_stage1"] == pytest.approx(0.80)
    assert df.loc[(2, 1), "label"] == 1 and df.loc[(1, 2), "label"] == 0
    assert (df.loc[(2, 1), ["seed_a", "seed_b", "abs_seed_diff"]].tolist() == [16, 1, 15])
    assert (df.loc[(3, 4), ["seed_a", "seed_b", "abs_seed_diff"]].tolist() == [11, 6, 5])


def _synthetic_season_data(seasons, games_per_season=40, rng_seed=0):
    """Per-game training rows plus a matching pairwise frame and seeds.

    Teams are numbered per season so the pairwise frame has real keys;
    team 99 is deliberately left unseeded to exercise pass-through.
    """
    rng = np.random.default_rng(rng_seed)
    per_game, pairwise, seeds = [], [], []
    for season in seasons:
        teams = list(range(1, 17))
        for t in teams:
            seeds.append({"Season": season, "Seed": f"W{t:02d}", "TeamID": t})
        for _ in range(games_per_season):
            a, b = sorted(rng.choice(teams, size=2, replace=False).tolist())
            p = float(rng.uniform(0.05, 0.95))
            label = int(rng.random() < p)
            for ta, tb, pa, lab in ((a, b, p, label), (b, a, 1 - p, 1 - label)):
                per_game.append({
                    "season": season, "team_a": ta, "team_b": tb, "p_stage1": pa,
                    "seed_a": ta, "seed_b": tb, "abs_seed_diff": abs(ta - tb),
                    "label": lab,
                })
        for a in teams:
            for b in teams:
                if a < b:
                    pairwise.append({"season": season, "team_a": a, "team_b": b,
                                     "p_a_wins": float(rng.uniform(0.05, 0.95))})
        pairwise.append({"season": season, "team_a": 1, "team_b": 99, "p_a_wins": 0.42})
    return pd.DataFrame(per_game), pd.DataFrame(pairwise), pd.DataFrame(seeds)


def test_fit_stage2_is_deterministic():
    per_game, _, _ = _synthetic_season_data([2022, 2023])
    X, y = stage2_features(per_game), per_game["label"].values
    p1 = fit_stage2(X, y).predict_proba(X)[:, 1]
    p2 = fit_stage2(X, y).predict_proba(X)[:, 1]
    np.testing.assert_array_equal(p1, p2)


def _run_build(tmp_path, per_game, pairwise, seeds, name):
    pw_csv = _write(tmp_path, f"{name}_pw.csv", pairwise.to_dict("records"))
    seeds_csv = _write(tmp_path, f"{name}_seeds.csv", seeds.to_dict("records"))
    out_csv = tmp_path / f"{name}_out.csv"
    build_v8_pairwise(per_game, pw_csv, seeds_csv, str(out_csv))
    return pd.read_csv(out_csv).set_index(["season", "team_a", "team_b"])["p_a_wins"]


def test_build_v8_pairwise_keeps_every_pair_and_passes_through_unseeded(tmp_path):
    per_game, pairwise, seeds = _synthetic_season_data([2022, 2023, 2024])
    out = _run_build(tmp_path, per_game, pairwise, seeds, "base")

    expected_keys = set(map(tuple, pairwise[["season", "team_a", "team_b"]].values))
    assert set(out.index) == expected_keys
    assert out.between(0.0, 1.0).all()
    # Pairs with an unseeded team keep their stage-1 probability unchanged.
    for season in (2022, 2023, 2024):
        assert out.loc[(season, 1, 99)] == pytest.approx(0.42)


def test_build_v8_pairwise_is_leave_one_season_out(tmp_path):
    """Season S's stage-2 output must not depend on season S's own games --
    otherwise the backtest leaks tournament outcomes into its own scores."""
    seasons = [2022, 2023, 2024]
    per_game, pairwise, seeds = _synthetic_season_data(seasons)
    base = _run_build(tmp_path, per_game, pairwise, seeds, "base")

    flipped = per_game.copy()
    in_2024 = flipped["season"] == 2024
    flipped.loc[in_2024, "label"] = 1 - flipped.loc[in_2024, "label"]
    after = _run_build(tmp_path, flipped, pairwise, seeds, "flipped")

    pd.testing.assert_series_equal(base.loc[2024], after.loc[2024])
    assert not np.allclose(base.loc[2022].values, after.loc[2022].values)
