"""Are the hand-downloaded inputs present and up to date for a forecast?

A missing or stale file does not stop the feature build: its features come
out empty and are filled with training medians, which gives a plausible but
wrong forecast (#86). Two checks, both run by src.predict_season:

  source_problems    before the feature build: does each source reach the end
                     of the regular season, and not past it?
  coverage_problems  after it: is any feature emptier for the field than in
                     recent seasons?
"""
from __future__ import annotations

import pandas as pd

from src.config import data_path
from src.ingest.raw import MASSEY_SYSTEMS, TOURNAMENT_START_DAYNUM, load_vegas_lines
from src.ingest.team_mapping import TeamResolver, resolve_kenpom_ids

LAST_GAME_DAY = 132     # Selection Sunday; games and lines reached it every season since 2003 but 2020
MIN_MASSEY_DAY = 128    # the week before; the bundle's last rankings are from day 128 to 133
MAX_KENPOM_OFF = 0.10   # share of the field whose KenPom game count differs from the results (0 since 2014)
RECENT_SEASONS = 5      # a feature is compared with this many earlier seasons
MIN_COVERAGE_RATIO = 0.5
FEATURE_PREFIX = {"kenpom": "kp_", "vegas": "vegas_", "massey": "massey_", "conf_tourney": "conf_tourney_"}  # by source


def load_sources(season: int) -> dict[str, pd.DataFrame]:
    """The season's rows of each dated source, KenPom with TeamIDs."""
    mania = data_path("mania_dir")
    read = lambda name, **k: pd.read_csv(mania / f"{name}.csv", **k)
    resolver = TeamResolver(read("MTeams"), read("MTeamSpellings", encoding="latin-1"),
                            pd.read_csv(data_path("team_overrides")))
    kenpom = pd.read_csv(data_path("kenpom_csv"))
    ids = resolve_kenpom_ids(kenpom, resolver)
    kenpom = kenpom[kenpom["YEAR"] == season]
    kenpom = kenpom.assign(TeamID=kenpom["TEAM NO"].map(ids))
    lines = load_vegas_lines()
    lines = lines[lines["season"] == season]
    zero = pd.to_datetime(read("MSeasons").set_index("Season")["DayZero"]).get(season)
    lines = lines.assign(day=(pd.to_datetime(lines["date"], format="%m/%d/%Y", errors="coerce") - zero).dt.days)
    massey = read("MMasseyOrdinals", usecols=["Season", "RankingDayNum", "SystemName"])
    return {
        "games": read("MRegularSeasonDetailedResults", usecols=["Season", "DayNum", "WTeamID", "LTeamID"])
        .query("Season == @season"),
        "conf_tourney": read("MConferenceTourneyGames").query("Season == @season"),
        "massey": massey[(massey["Season"] == season) & massey["SystemName"].isin(MASSEY_SYSTEMS)],
        "vegas": lines,
        "kenpom": kenpom,
    }


def last_days(sources: dict[str, pd.DataFrame]) -> dict[str, int | None]:
    """Last pre-tournament day of each dated source (None: no rows), and of
    each ranking system as massey_<system>: they do not all stop together."""
    days = {"games": sources["games"]["DayNum"], "conf_tourney": sources["conf_tourney"]["DayNum"],
            "massey": sources["massey"]["RankingDayNum"], "vegas": sources["vegas"]["day"],
            **{f"massey_{s}": d for s, d in sources["massey"].groupby("SystemName")["RankingDayNum"]}}
    days = {k: d[d < TOURNAMENT_START_DAYNUM] for k, d in days.items()}
    return {k: int(d.max()) if len(d) else None for k, d in days.items()}


def source_problems(sources: dict[str, pd.DataFrame], field) -> dict[str, str]:
    """{source: why} for each source that is absent, stops early or, for KenPom (which
    has no dates), counts other games than the results do for the teams in
    `field`: fewer is an old file, more is one that includes the tournament."""
    need = {"games": LAST_GAME_DAY, "conf_tourney": LAST_GAME_DAY, "vegas": LAST_GAME_DAY}
    problems = {}
    for name, day in last_days(sources).items():
        if day is None:
            problems[name] = "no rows for the season"
        elif day < need.get(name, MIN_MASSEY_DAY):  # the rest are rankings
            problems[name] = f"stops at day {day}, expected {need.get(name, MIN_MASSEY_DAY)} or later"

    games = sources["games"]
    played = pd.concat([games["WTeamID"], games["LTeamID"]]).value_counts()
    listed = sources["kenpom"].dropna(subset=["TeamID"]).drop_duplicates("TeamID").set_index("TeamID")["GAMES"]
    if listed.empty:
        problems["kenpom"] = "no rows for the season"
    else:
        field = sorted(field)
        off = listed.reindex(field) - played.reindex(field).fillna(0)
        why = [f"no row for {n} teams of the field"] if (n := int(off.isna().sum())) else []
        for wrong, what in ((off < 0, "fewer games than the results (an old file)"),
                           (off > 0, "more games than the results (does it include the tournament?)")):
            if wrong.mean() > MAX_KENPOM_OFF:
                why.append(f"{int(wrong.sum())} of {len(field)} teams have {what}")
        if why:
            problems["kenpom"] = "; ".join(why)
    return problems


def is_allowed(name: str, allowed) -> bool:
    """A problem is accepted by its own name or, for a feature, its source's."""
    return name in allowed or any(name.startswith(p) for s, p in FEATURE_PREFIX.items() if s in allowed)


def coverage_problems(feature_matrix: pd.DataFrame, feature_cols: list[str], season: int, field) -> dict[str, str]:
    """{feature: why} for features far emptier in `season`'s field than in the
    RECENT_SEASONS before it (median of their shares of teams with a value)."""
    share = feature_matrix.groupby("Season")[feature_cols].agg(lambda s: s.notna().mean())
    usual = share[share.index < season].tail(RECENT_SEASONS).median()
    now = feature_matrix[(feature_matrix["Season"] == season) & feature_matrix["TeamID"].isin(field)]
    now = now[feature_cols].notna().mean()
    low = now[now < MIN_COVERAGE_RATIO * usual]
    return {c: f"{now[c]:.0%} of the field, usually {usual[c]:.0%}" for c in low.index}
