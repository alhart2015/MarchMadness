"""Load the raw inputs the stage-1 model is built from.

Kaggle March Mania bundle, KenPom/Barttorvik season aggregates, and
Prediction Tracker Vegas lines, from the paths in config.yaml.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import data_path, extra_tourney_results_paths
from src.features.coach import day_to_round

logger = logging.getLogger(__name__)

MASSEY_SYSTEMS = ["POM", "SAG", "MOR", "WOL", "DOL", "COL", "RPI"]
MAX_SNAPSHOT_AGE = 21  # days behind the season's newest ranking; an older one counts as missing (as asof.MAX_RANK_AGE)

# First Four day in Kaggle's DayNum convention: everything from here on is
# NCAA tournament.
TOURNAMENT_START_DAYNUM = 134
COMPACT_COLS = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"]


def validate_extra_tourney_results(extra: pd.DataFrame, bundle: pd.DataFrame,
                                   seeds: pd.DataFrame, source="extra results") -> pd.DataFrame:
    """Check hand-added tournament results before they join the bundle's:
    compact schema, seasons the bundle lacks, real winners, and per season
    a complete single-elimination bracket over exactly the seeded teams,
    each game on a day of its round. A no-contest (2021's VCU-Oregon)
    would fail the completeness check; there is no exception for one."""
    if list(extra.columns) != COMPACT_COLS:
        raise ValueError(f"{source}: columns must be {COMPACT_COLS}, got {list(extra.columns)}")
    overlap = set(extra["Season"]) & set(bundle["Season"])
    if overlap:
        raise ValueError(f"{source}: the bundle already has seasons {sorted(overlap)}; "
                         "remove them from data.tourney_results_extra")
    problems = []
    if (extra["DayNum"] < TOURNAMENT_START_DAYNUM).any():
        problems.append(f"DayNum before {TOURNAMENT_START_DAYNUM}")
    if (extra["WScore"] <= extra["LScore"]).any():
        problems.append("WScore <= LScore")
    if extra.duplicated(["Season", "WTeamID", "LTeamID"]).any():
        problems.append("duplicate games")
    for season, g in extra.groupby("Season"):
        seeded = set(seeds.loc[seeds["Season"] == season, "TeamID"])
        teams = set(g["WTeamID"]) | set(g["LTeamID"])
        if teams - seeded:
            problems.append(f"{season}: unseeded teams {sorted(teams - seeded)}")
        if g["LTeamID"].value_counts().max() > 1:
            problems.append(f"{season}: a team loses twice")
        if len(teams - set(g["LTeamID"])) != 1:
            problems.append(f"{season}: {len(teams - set(g['LTeamID']))} unbeaten teams")
        if seeded - teams:
            problems.append(f"{season}: seeded teams without a game {sorted(seeded - teams)}")
        if len(g) != len(seeded) - 1:
            problems.append(f"{season}: {len(g)} games for {len(seeded)} seeded teams, "
                            f"expected {len(seeded) - 1}")
        problems += [f"{season}: {p}" for p in _round_day_problems(g)]
    if problems:
        raise ValueError(f"{source}: " + "; ".join(problems))
    return extra


def _round_day_problems(games: pd.DataFrame) -> list[str]:
    """What is wrong with one season's DayNums. Coach features read a game's
    round off its day."""
    season = int(games["Season"].iloc[0])
    rounds = games["DayNum"].map(lambda day: day_to_round(season, day))
    if rounds.isna().any():
        return [f"DayNum in no round {sorted(set(games.loc[rounds.isna(), 'DayNum']))}"]
    problems = []
    # Round 0 is the First Four; from the round of 64 on, rounds halve to one final.
    counts = rounds[rounds > 0].value_counts().sort_index()
    n = len(counts)
    expected = {r: 2 ** (n - r) for r in range(1, n + 1)}
    if counts.to_dict() != expected:
        problems.append(f"games per round {counts.to_dict()}, expected {expected}")
    team_rounds = pd.concat([pd.DataFrame({"team": games[c], "round": rounds})
                             for c in ["WTeamID", "LTeamID"]])
    twice = team_rounds.loc[team_rounds.duplicated(), "team"]
    if len(twice):
        problems.append(f"teams playing twice in a round {sorted(set(twice))}")
    return problems


def load_tourney_results(detailed: bool = False, extra_paths=None) -> pd.DataFrame:
    """NCAA tournament results: the Mania bundle's (compact, or detailed box
    scores), plus validated results for seasons it lacks
    (config data.tourney_results_extra; their box-score columns are NaN).
    Every reader of tournament results goes through this."""
    mania = data_path("mania_dir")
    compact = pd.read_csv(mania / "MNCAATourneyCompactResults.csv")
    base = pd.read_csv(mania / "MNCAATourneyDetailedResults.csv") if detailed else compact
    paths = extra_tourney_results_paths() if extra_paths is None else extra_paths
    if not paths:
        return base
    seeds = pd.read_csv(mania / "MNCAATourneySeeds.csv")
    extras, source_of = [], {}
    for p in paths:
        extra = validate_extra_tourney_results(pd.read_csv(p), compact, seeds, source=Path(p).name)
        for season in extra["Season"].unique():
            if season in source_of:
                raise ValueError(f"data.tourney_results_extra: season {season} is in both "
                                 f"{source_of[season]} and {p}")
            source_of[season] = p
        extras.append(extra)
    return pd.concat([base, *extras], ignore_index=True)


def latest_rankings(massey: pd.DataFrame) -> pd.DataFrame:
    """Each system's own latest pre-tournament snapshot of each season. The
    systems do not all publish to the last day (in 2026 three stopped five days
    before the others). One more than MAX_SNAPSHOT_AGE days behind the season's
    newest is left out: it stopped publishing."""
    massey = massey[massey["RankingDayNum"] < TOURNAMENT_START_DAYNUM]
    day = massey["RankingDayNum"]
    newest = massey.groupby("Season")["RankingDayNum"].transform("max")
    own = massey.groupby(["Season", "SystemName"])["RankingDayNum"].transform("max")
    return massey[(day == own) & (newest - own <= MAX_SNAPSHOT_AGE)].reset_index(drop=True)


def load_raw_data() -> dict:
    """Load every raw table the stage-1 features need.

    Keys: reg_season, tourney, seeds, teams, conferences, spellings,
    massey (target systems, each one's latest snapshot of the season), kenpom,
    conf_tourney, team_coaches. Every loader in this module reads paths
    from the repo's config.yaml, so one file decides which data is used.
    """
    mania = data_path("mania_dir")
    data = {
        "reg_season": pd.read_csv(mania / "MRegularSeasonDetailedResults.csv"),
        "tourney": load_tourney_results(detailed=True),
        "seeds": pd.read_csv(mania / "MNCAATourneySeeds.csv"),
        "teams": pd.read_csv(mania / "MTeams.csv"),
        "conferences": pd.read_csv(mania / "MTeamConferences.csv"),
        "spellings": pd.read_csv(mania / "MTeamSpellings.csv", encoding="latin-1"),
    }

    chunks = [c[c["SystemName"].isin(MASSEY_SYSTEMS)]
              for c in pd.read_csv(mania / "MMasseyOrdinals.csv", chunksize=500_000)]
    massey = pd.concat(chunks, ignore_index=True)
    data["massey"] = latest_rankings(massey)

    data["kenpom"] = pd.read_csv(data_path("kenpom_csv"))
    data["conf_tourney"] = pd.read_csv(mania / "MConferenceTourneyGames.csv")
    data["team_coaches"] = pd.read_csv(mania / "MTeamCoaches.csv")
    return data


def vegas_file_to_season(filename: str) -> int:
    """'ncaabb25.csv' -> 2026: the file covers the season starting fall 20YY,
    and Kaggle's Season is the spring year. Returns 0 for other names."""
    match = re.search(r"ncaabb(\d{2})\.csv", filename)
    if not match:
        return 0
    return 2000 + int(match.group(1)) + 1


def load_vegas_lines(vegas_dir: Path | None = None) -> pd.DataFrame:
    """All Vegas line files as one frame: season, date, home, road, hscore,
    rscore, line, neutral, lineavg (the mean computer-rating line, NaN where
    absent). Rows without a numeric line are dropped."""
    vegas_dir = vegas_dir or data_path("vegas_dir")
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
        keep += [c for c in ("neutral", "lineavg") if c in df.columns]
        df = df[[c for c in keep if c in df.columns]].copy()
        df["season"] = season
        df["line"] = pd.to_numeric(df["line"], errors="coerce")
        for col in ["hscore", "rscore", "lineavg"]:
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
    passed through with a warning; attach_lines cannot match them to a
    game, and raises if a season has too many.
    """
    if seasons_csv_path is None:
        seasons_csv_path = data_path("mania_dir") / "MSeasons.csv"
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
              f"DayZero (seasons {unknown}); they cannot be matched to games")
    if n_unparseable_date:
        print(f"  warning: {n_unparseable_date} Vegas rows have "
              f"unparseable dates; they cannot be matched to games")
    return vegas_df.loc[pd.Series(keep, index=vegas_df.index)].copy()
