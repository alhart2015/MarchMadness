"""Load the raw inputs the stage-1 model is built from.

Kaggle March Mania bundle, KenPom/Barttorvik season aggregates, and
Prediction Tracker Vegas lines. Paths are fixed to the 2026 bundle for
now; routing them through load_config() is issue #44.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MANIA_DIR = ROOT / "data" / "raw" / "march-machine-learning-2026"
KAGGLE_DIR = ROOT / "data" / "raw" / "kaggle"
VEGAS_DIR = ROOT / "data" / "raw" / "vegas_lines"

MASSEY_SYSTEMS = ["POM", "SAG", "MOR", "WOL", "DOL", "COL", "RPI"]

# First Four day in Kaggle's DayNum convention: everything from here on is
# NCAA tournament.
TOURNAMENT_START_DAYNUM = 134


def load_raw_data() -> dict:
    """Load every raw table the stage-1 features need.

    Keys: reg_season, tourney, seeds, teams, conferences, spellings,
    massey (target systems, latest snapshot per season), kenpom,
    conf_tourney, team_coaches.
    """
    data = {
        "reg_season": pd.read_csv(MANIA_DIR / "MRegularSeasonDetailedResults.csv"),
        "tourney": pd.read_csv(MANIA_DIR / "MNCAATourneyDetailedResults.csv"),
        "seeds": pd.read_csv(MANIA_DIR / "MNCAATourneySeeds.csv"),
        "teams": pd.read_csv(MANIA_DIR / "MTeams.csv"),
        "conferences": pd.read_csv(MANIA_DIR / "MTeamConferences.csv"),
        "spellings": pd.read_csv(MANIA_DIR / "MTeamSpellings.csv", encoding="latin-1"),
    }

    chunks = [c[c["SystemName"].isin(MASSEY_SYSTEMS)]
              for c in pd.read_csv(MANIA_DIR / "MMasseyOrdinals.csv", chunksize=500_000)]
    massey = pd.concat(chunks, ignore_index=True)
    max_days = massey.groupby("Season")["RankingDayNum"].max().reset_index()
    max_days.columns = ["Season", "MaxDay"]
    massey = massey.merge(max_days, on="Season")
    data["massey"] = massey[massey["RankingDayNum"] == massey["MaxDay"]].drop(columns=["MaxDay"])

    data["kenpom"] = pd.read_csv(KAGGLE_DIR / "KenPom Barttorvik.csv")
    data["conf_tourney"] = pd.read_csv(MANIA_DIR / "MConferenceTourneyGames.csv")
    data["team_coaches"] = pd.read_csv(MANIA_DIR / "MTeamCoaches.csv")
    return data


def vegas_file_to_season(filename: str) -> int:
    """'ncaabb25.csv' -> 2026: the file covers the season starting fall 20YY,
    and Kaggle's Season is the spring year. Returns 0 for other names."""
    match = re.search(r"ncaabb(\d{2})\.csv", filename)
    if not match:
        return 0
    return 2000 + int(match.group(1)) + 1


def load_vegas_lines(vegas_dir: Path = VEGAS_DIR) -> pd.DataFrame:
    """All Vegas line files as one frame: season, date, home, road, hscore,
    rscore, line, neutral. Rows without a numeric line are dropped."""
    frames = []
    for fpath in sorted(vegas_dir.glob("ncaabb*.csv")):
        season = vegas_file_to_season(fpath.name)
        if season == 0:
            continue
        try:
            df = pd.read_csv(fpath, encoding="latin-1")
        except Exception as e:
            logger.warning("Failed to read %s: %s", fpath, e)
            continue

        df.columns = [c.strip().strip('"') for c in df.columns]
        missing = [c for c in ["date", "home", "road", "line"] if c not in df.columns]
        if missing:
            logger.warning("Skipping %s -- missing columns: %s", fpath.name, missing)
            continue
        keep = ["date", "home", "hscore", "road", "rscore", "line"]
        if "neutral" in df.columns:
            keep.append("neutral")
        df = df[[c for c in keep if c in df.columns]].copy()
        df["season"] = season
        df["line"] = pd.to_numeric(df["line"], errors="coerce")
        for col in ["hscore", "rscore"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "neutral" in df.columns:
            df["neutral"] = pd.to_numeric(df["neutral"], errors="coerce").fillna(0).astype(int)
        else:
            df["neutral"] = 0
        for col in ["home", "road"]:
            df[col] = df[col].astype(str).str.strip().str.strip('"')
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).dropna(subset=["line"])


def filter_vegas_to_pre_tournament(
    vegas_df: pd.DataFrame,
    seasons_csv_path: Path | None = None,
) -> pd.DataFrame:
    """Drop rows dated on or after the First Four (DayNum >= 134).

    Tournament lines must not feed per-team-season Vegas aggregates, or
    season S's tournament outcomes leak into its LOSO test features (the
    2026-05-04 leak). Rows with an unknown season or unparseable date are
    kept, with a warning, so a data hiccup cannot silently delete
    regular-season rows.
    """
    if seasons_csv_path is None:
        seasons_csv_path = MANIA_DIR / "MSeasons.csv"
    if vegas_df.empty:
        return vegas_df.copy()

    seasons = pd.read_csv(seasons_csv_path)
    day_zero: dict[int, datetime] = {}
    for _, r in seasons.iterrows():
        try:
            day_zero[int(r["Season"])] = datetime.strptime(str(r["DayZero"]).strip(), "%m/%d/%Y")
        except (ValueError, TypeError):
            continue

    keep = []
    n_unknown_season = n_unparseable_date = 0
    for season, date_str in zip(vegas_df["season"], vegas_df["date"]):
        dz = day_zero.get(int(season))
        if dz is None:
            n_unknown_season += 1
            keep.append(True)
            continue
        try:
            d = datetime.strptime(str(date_str).strip(), "%m/%d/%Y")
        except (ValueError, TypeError):
            n_unparseable_date += 1
            keep.append(True)
            continue
        keep.append((d - dz).days < TOURNAMENT_START_DAYNUM)

    if n_unknown_season:
        unknown = sorted({int(s) for s in vegas_df["season"] if int(s) not in day_zero})
        print(f"  warning: {n_unknown_season} Vegas rows have unknown "
              f"DayZero (seasons {unknown}); keeping them")
    if n_unparseable_date:
        print(f"  warning: {n_unparseable_date} Vegas rows have "
              f"unparseable dates; keeping them")
    return vegas_df.loc[pd.Series(keep, index=vegas_df.index)].copy()
