"""Per-team-season features from Vegas closing lines.

Callers must pass lines already filtered with
src.ingest.raw.filter_vegas_to_pre_tournament: tournament lines would leak
season S's results into its own features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingest.team_mapping import build_vegas_name_lookup, resolve_vegas_name


def resolve_vegas_names(vegas_df: pd.DataFrame, teams: pd.DataFrame,
                        spellings: pd.DataFrame) -> dict[str, int]:
    """{vegas team name: TeamID} for every name that resolves."""
    name_to_id = build_vegas_name_lookup(teams, spellings)
    fuzzy_cache: dict = {}
    resolution = {}
    for name in set(vegas_df["home"].unique()) | set(vegas_df["road"].unique()):
        tid = resolve_vegas_name(name, name_to_id, fuzzy_cache)
        if tid is not None:
            resolution[name] = tid
    return resolution


def compute_vegas_features(vegas_df: pd.DataFrame,
                           name_resolution: dict[str, int]) -> pd.DataFrame:
    """TeamID, Season, vegas_avg_spread, vegas_avg_margin, vegas_ats_pct,
    vegas_power_rating, vegas_consistency, vegas_game_count.

    team_spread < 0 means the team was favored. Team-seasons with fewer
    than 3 lined games are skipped.
    """
    vegas_df = vegas_df.copy()
    vegas_df["home_id"] = vegas_df["home"].map(name_resolution)
    vegas_df["road_id"] = vegas_df["road"].map(name_resolution)
    matched = vegas_df.dropna(subset=["home_id", "road_id"]).copy()
    matched["home_id"] = matched["home_id"].astype(int)
    matched["road_id"] = matched["road_id"].astype(int)
    matched["actual_margin"] = matched["hscore"] - matched["rscore"]

    home = pd.DataFrame({
        "TeamID": matched["home_id"], "Season": matched["season"],
        "team_spread": -matched["line"], "actual_margin": matched["actual_margin"],
        "neutral": matched["neutral"],
    })
    road = pd.DataFrame({
        "TeamID": matched["road_id"], "Season": matched["season"],
        "team_spread": matched["line"], "actual_margin": -matched["actual_margin"],
        "neutral": matched["neutral"],
    })
    records = pd.concat([home, road], ignore_index=True).dropna(
        subset=["team_spread", "actual_margin"])

    rows = []
    for (tid, season), grp in records.groupby(["TeamID", "Season"]):
        n = len(grp)
        if n < 3:
            continue
        spreads = grp["team_spread"].values
        margins = grp["actual_margin"].values
        ats_margin = margins + spreads  # positive = covered
        ats_wins = np.sum(ats_margin > 0)
        ats_total = ats_wins + np.sum(ats_margin < 0)
        decay = np.exp(-np.log(2) * np.arange(n)[::-1] / max(n / 2, 1))
        decay /= decay.sum()
        rows.append({
            "TeamID": int(tid),
            "Season": int(season),
            "vegas_avg_spread": np.mean(spreads),
            "vegas_avg_margin": np.mean(margins),
            "vegas_ats_pct": ats_wins / ats_total if ats_total > 0 else 0.5,
            "vegas_power_rating": np.sum(spreads * decay),
            "vegas_consistency": np.std(margins - (-spreads)),
            "vegas_game_count": n,
        })
    return pd.DataFrame(rows)


def build_vegas_team_records(vegas_df: pd.DataFrame,
                             name_resolution: dict[str, int]) -> pd.DataFrame:
    """Per-team dated spreads (TeamID, Season, date, team_spread), for the
    late-season spread trend."""
    records = []
    for _, row in vegas_df.iterrows():
        home_id = name_resolution.get(row["home"])
        road_id = name_resolution.get(row["road"])
        if home_id is None or road_id is None or pd.isna(row["line"]):
            continue
        records.append({"TeamID": home_id, "Season": row["season"],
                        "date": row["date"], "team_spread": -row["line"]})
        records.append({"TeamID": road_id, "Season": row["season"],
                        "date": row["date"], "team_spread": row["line"]})
    return pd.DataFrame(records)
