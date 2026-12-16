"""Shared test fixtures."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import data_path

RAW_KAGGLE_DIR = data_path("mania_dir")


@pytest.fixture
def sample_detailed_results():
    """Minimal detailed results DataFrame matching Kaggle schema."""
    return pd.DataFrame({
        "Season": [2023, 2023, 2023, 2023],
        "DayNum": [11, 11, 15, 15],
        "WTeamID": [1101, 1102, 1101, 1103],
        "WScore": [75, 80, 68, 90],
        "LTeamID": [1103, 1104, 1102, 1104],
        "LScore": [60, 70, 65, 55],
        "WLoc": ["H", "A", "N", "H"],
        "NumOT": [0, 0, 0, 0],
        "WFGM": [28, 30, 25, 35],
        "WFGA": [55, 60, 52, 62],
        "WFGM3": [8, 10, 7, 12],
        "WFGA3": [20, 25, 18, 28],
        "WFTM": [11, 10, 11, 8],
        "WFTA": [15, 14, 14, 10],
        "WOR": [10, 12, 8, 14],
        "WDR": [22, 20, 24, 25],
        "WAst": [15, 18, 12, 20],
        "WTO": [12, 10, 14, 8],
        "WStl": [7, 5, 6, 9],
        "WBlk": [3, 4, 2, 5],
        "WPF": [18, 16, 20, 14],
        "LFGM": [22, 26, 24, 20],
        "LFGA": [58, 62, 55, 60],
        "LFGM3": [6, 8, 7, 5],
        "LFGA3": [18, 22, 20, 16],
        "LFTM": [10, 10, 10, 10],
        "LFTA": [14, 13, 12, 15],
        "LOR": [8, 10, 9, 7],
        "LDR": [20, 18, 22, 19],
        "LAst": [12, 14, 13, 10],
        "LTO": [15, 13, 12, 16],
        "LStl": [5, 6, 7, 4],
        "LBlk": [2, 3, 3, 2],
        "LPF": [16, 15, 17, 12],
    })


@pytest.fixture
def sample_teams():
    """Minimal teams DataFrame."""
    return pd.DataFrame({
        "TeamID": [1101, 1102, 1103, 1104],
        "TeamName": ["Abilene Chr", "Air Force", "Akron", "Alabama"],
    })


@pytest.fixture
def sample_seeds():
    """Minimal seeds DataFrame."""
    return pd.DataFrame({
        "Season": [2023, 2023, 2023, 2023],
        "Seed": ["W01", "W02", "W03", "W04"],
        "TeamID": [1101, 1102, 1103, 1104],
    })


@pytest.fixture
def sample_config():
    """Minimal valid config dict (schema of config.yaml)."""
    return {
        "data": {
            "mania_dir": "data/raw/mania",
            "kenpom_csv": "data/raw/kenpom.csv",
            "vegas_dir": "data/raw/vegas",
            "team_overrides": "data/overrides.csv",
            "espn_teams": "data/espn.csv",
            "player_games": "data/players.parquet",
        },
        "seasons": {"first_season": 2003, "predict_season": 2027},
        "bracket": {"scoring": [1, 2, 4, 8, 16, 32]},
    }


@pytest.fixture(scope="session")
def make_seeded_pairwise():
    """Factory for a pairwise-probability frame over real tournament fields.

    Builds every (team_a < team_b) pair of seeded teams for the requested
    seasons from the raw Kaggle seeds file, with p_a_wins drawn from a
    seeded RNG. Lets bracket-scoring code run against real bracket
    structure without depending on any generated output/ artifact.
    Skips when the raw Kaggle data is not unpacked.
    """
    seeds_csv = RAW_KAGGLE_DIR / "MNCAATourneySeeds.csv"
    if not seeds_csv.exists():
        pytest.skip("raw Kaggle data missing -- tar -xzf data/training_data.tar.gz -C data/raw/")
    seeds = pd.read_csv(seeds_csv)

    def _make(seasons, rng_seed=0):
        rng = np.random.default_rng(rng_seed)
        rows = []
        for season in seasons:
            teams = sorted(int(t) for t in seeds.loc[seeds.Season == season, "TeamID"])
            assert teams, f"no seeds for season {season}"
            for a, b in combinations(teams, 2):
                rows.append((season, a, b))
        df = pd.DataFrame(rows, columns=["season", "team_a", "team_b"])
        df["p_a_wins"] = rng.uniform(0.02, 0.98, len(df))
        return df

    return _make
