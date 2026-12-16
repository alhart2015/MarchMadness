"""Closing lines matched to real games.

The Vegas files hold corrupt lines, wrong or missing scores and games listed
twice, so they are used only for the line itself: teams, dates and scores
come from the Kaggle results (#71).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from src.config import data_path

MAX_LINE = 55.0        # points; larger closing lines are data errors
MAX_LINE_GAP = 15.0    # points from the average computer-rating line
MAX_FLIP_GAP = 10.0    # the same, when the two favor different teams
MAX_LINE_SPREAD = 3.0  # points between two listings of one game
MIN_MATCHED = 0.95     # share of a season's listed games that must find their result


def plausible_lines(v: pd.DataFrame) -> pd.Series:
    """False for corrupt lines: the files hold entries like -489 and -158,
    and some flipped signs, mostly at neutral sites in 2022.

    Smaller opposite-sign gaps are kept. Against game results those lines
    beat the computer average, so they are real disagreements; a line of 0
    is likewise a real pick'em."""
    off = (v["line"] - v["lineavg"]).abs()
    flipped = (v["line"] * v["lineavg"] < 0) & (off > MAX_FLIP_GAP)
    return (v["line"].abs() <= MAX_LINE) & ~(off > MAX_LINE_GAP) & ~flipped


def match_lines(games: pd.DataFrame, lines: pd.DataFrame) -> np.ndarray:
    """The closing line of each game, positive = winner favored; NaN without
    one. lines: Season, day, home, road (TeamIDs), line.

    Lines match on their own date first. The sources can differ by a day
    on late games, so a game still without a line then takes one a day off,
    but only one no other game claimed: teams that met on consecutive days
    (2021) must not trade lines.

    A neutral-site game can be listed twice, once with each team at home.
    Listings are merged whatever the order of the teams, so the result never
    decides which one is read; listings that contradict each other give no
    line."""
    listed: dict[tuple, list[float]] = {}
    for s, d, h, r, x in zip(lines.Season, lines.day, lines.home, lines.road, lines.line):
        key = (int(s), int(d), int(min(h, r)), int(max(h, r)))
        listed.setdefault(key, []).append(float(x) if h < r else -float(x))
    # Positive = the lower TeamID favored.
    free = {k: sum(x) / len(x) for k, x in listed.items() if max(x) - min(x) <= MAX_LINE_SPREAD}
    out = np.full(len(games), np.nan)
    keys = list(zip(games.Season, games.DayNum, games.WTeamID, games.LTeamID))
    for shift in (0, -1, 1):
        for i, (s, d, w, l) in enumerate(keys):
            if not np.isnan(out[i]):
                continue
            key = (s, d + shift, min(w, l), max(w, l))
            if key in free:
                out[i] = free.pop(key) * (1 if w < l else -1)
    return out


def attach_lines(games: pd.DataFrame, vegas: pd.DataFrame, names: dict[str, int]) -> pd.DataFrame:
    """A copy of games (Kaggle results rows) with a `line` column: the closing
    line, positive = winner favored, NaN without a plausible one.

    vegas: load_vegas_lines() rows; names: {Vegas name: TeamID}. Raises when
    too few of a season's lines find a game: a new date format or results
    that stop early would otherwise just leave the features empty or stale."""
    v = vegas[plausible_lines(vegas)]
    zero = {int(s): datetime.strptime(str(z).strip(), "%m/%d/%Y") for s, z in
            pd.read_csv(data_path("mania_dir") / "MSeasons.csv")[["Season", "DayZero"]].values}
    lines = pd.DataFrame({
        "Season": v["season"], "home": v["home"].map(names), "road": v["road"].map(names),
        "day": (pd.to_datetime(v["date"], format="%m/%d/%Y", errors="coerce")
                - pd.to_datetime(v["season"].map(zero))).dt.days,
        "line": v["line"], "date": v["date"]}).dropna(subset=["home", "road"])
    out = games.assign(line=match_lines(games, lines.dropna(subset=["day"])))

    pairs = pd.DataFrame({"Season": lines["Season"], "date": lines["date"],
                          "lo": lines[["home", "road"]].min(axis=1),
                          "hi": lines[["home", "road"]].max(axis=1)})
    listed = pairs.drop_duplicates().groupby("Season").size()
    share = (out.groupby("Season")["line"].count().reindex(listed.index, fill_value=0) / listed)
    low = share[share < MIN_MATCHED]
    if len(low):
        raise ValueError("Vegas lines without a matching game result; share matched by season: "
                         + ", ".join(f"{s} {x:.0%}" for s, x in low.items()))
    return out
