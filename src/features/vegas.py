"""Per-team-season features from Vegas closing lines.

Built from regular-season results with lines attached
(src.ingest.vegas_lines.attach_lines), so dates, scores and teams are the
real ones. Tournament games must never be passed: they would leak season S's
results into its own features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vegas_team_records(games: pd.DataFrame) -> pd.DataFrame:
    """Two rows per lined game, one for each team, in date order: TeamID,
    Season, DayNum, team_spread (negative = favored), margin."""
    g = games.dropna(subset=["line"])
    margin = g["WScore"] - g["LScore"]
    sides = [pd.DataFrame({"TeamID": g[team], "Season": g["Season"], "DayNum": g["DayNum"],
                           "team_spread": -sign * g["line"], "margin": sign * margin})
             for team, sign in (("WTeamID", 1), ("LTeamID", -1))]
    return pd.concat(sides).sort_values(["Season", "DayNum", "TeamID"], ignore_index=True)


def compute_vegas_features(records: pd.DataFrame) -> pd.DataFrame:
    """TeamID, Season, vegas_avg_spread, vegas_avg_margin, vegas_ats_pct,
    vegas_power_rating (spread weighted toward recent games),
    vegas_consistency, vegas_game_count, from vegas_team_records().

    Team-seasons with fewer than 3 lined games are skipped.
    """
    rows = []
    for (tid, season), grp in records.groupby(["TeamID", "Season"]):
        n = len(grp)
        if n < 3:
            continue
        spreads = grp["team_spread"].values
        margins = grp["margin"].values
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
