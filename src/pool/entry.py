"""Entries written so they can be typed into a pool site: every pick, by
region and round (#88)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.bracket.slots import ROUND_NAMES
from src.config import data_path
from src.pool.field import Field


def region_names(season: int) -> dict[str, str]:
    """{'W': 'East', ...}: the season's name for each Kaggle region letter."""
    row = pd.read_csv(data_path("mania_dir") / "MSeasons.csv").set_index("Season").loc[season]
    return {r: row[f"Region{r}"] for r in "WXYZ"}


def bracket_sheet(field: Field, bracket: np.ndarray, names, seed_of: dict[int, str], regions: dict[str, str]) -> pd.DataFrame:
    """All 63 picks in play order: region, round, both teams, the pick, and the
    model's P(pick wins that game). seed_of: TeamID -> Kaggle seed ('W01')."""
    if not field.is_valid(bracket):
        raise ValueError("not a valid bracket")
    a, b = field.sides(bracket)
    label = lambda i: f"{names[int(field.teams[i])]} ({int(seed_of[int(field.teams[i])][1:3])})"
    region = [regions[s[2]] if r <= 4 else "" for s, r in zip(field.slots, field.rounds)]
    other = np.where(bracket == a, b, a)
    out = pd.DataFrame({
        "slot": field.slots, "round": [ROUND_NAMES[r] for r in field.rounds], "region": region,
        "team_a": [label(i) for i in a], "team_b": [label(i) for i in b], "pick": [label(i) for i in bracket],
        "p_pick": field.prob[bracket, other].round(3),
    })
    return out


def write_entries(out: Path, name: str, tables: dict[str, pd.DataFrame], inputs: dict) -> None:
    """Write a finished run: each table as <key>.csv, and what they were all
    computed from as <name>_inputs.json."""
    out.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        table.to_csv(out / f"{key}.csv", index=False)
    (out / f"{name}_inputs.json").write_text(json.dumps(inputs, indent=2, default=str) + "\n")
