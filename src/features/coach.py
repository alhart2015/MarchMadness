"""Coach tournament-history features.

For each seeded (Season, TeamID), identifies the head coach and computes
their career tournament stats AS-OF Season-1 (no leakage):
  - coach_career_games:    cumulative tournament games coached
  - coach_career_wins:     cumulative tournament wins
  - coach_career_winpct:   wins / max(games, 1)
  - coach_career_f4_apps:  cumulative F4-or-better appearances (rounds_won >= 4)
  - coach_career_champs:   cumulative championships
  - coach_career_seasons:  cumulative tournament appearances (distinct seasons)

Inputs:
  team_coaches:    pd.DataFrame from MTeamCoaches.csv with Season, TeamID,
                   FirstDayNum, LastDayNum, CoachName.
  tourney_results: tournament results (src.ingest.raw.load_tourney_results)
                   with Season, DayNum, WTeamID, LTeamID.
  seeds:           pd.DataFrame from MNCAATourneySeeds.csv: the field.

Notes:
  Tournament rounds are derived from DayNum:
    134-135 -> First Four (round 0; not counted in F4 apps but counts as a game)
    136-137 -> R64 (round 1)
    138-139 -> R32 (round 2)
    143-144 -> S16 (round 3)
    145-146 -> E8  (round 4)
    152     -> F4  (round 5)
    154     -> Champ (round 6)
  2021 (one site, after COVID) ran on its own days; see DAY_TO_ROUND_2021.
  A coach's "F4 apps" = seasons with rounds_won >= 4 (reached the F4).
"""
import pandas as pd


DAY_TO_ROUND = [
    (134, 135, 0),  # First Four
    (136, 137, 1),  # R64
    (138, 139, 2),  # R32
    (143, 144, 3),  # S16
    (145, 146, 4),  # E8
    (152, 152, 5),  # F4
    (154, 154, 6),  # Champ
]
DAY_TO_ROUND_2021 = [
    (136, 136, 0),  # First Four
    (137, 138, 1),  # R64
    (139, 140, 2),  # R32
    (145, 146, 3),  # S16
    (147, 148, 4),  # E8
    (152, 152, 5),  # F4
    (154, 154, 6),  # Champ
]


def day_to_round(season, day):
    """Tournament round of a game on DayNum `day` of `season`, or None if
    that day belongs to no round."""
    for lo, hi, r in DAY_TO_ROUND_2021 if season == 2021 else DAY_TO_ROUND:
        if lo <= day <= hi:
            return r
    return None


def coach_for_team_season(team_coaches, season, team_id):
    """Return the post-season coach for (season, team_id), or None."""
    rows = team_coaches[(team_coaches["Season"] == season) &
                         (team_coaches["TeamID"] == team_id)]
    if rows.empty:
        return None
    return rows.sort_values("LastDayNum").iloc[-1]["CoachName"]


def compute_coach_features(
    tourney_results: pd.DataFrame,
    team_coaches: pd.DataFrame,
    seeds: pd.DataFrame,
) -> pd.DataFrame:
    """One row per seeded (Season, TeamID) with a known coach: that coach's
    career tournament stats through the prior season.

    The field comes from `seeds`, not from the results, so a season whose
    tournament has not been played (the forecast season) still gets its
    features. Only games from earlier seasons enter a row, so adding a
    season's results never changes an earlier season's features.
    """
    # The post-season coach of each team-season.
    coach_lookup = team_coaches.sort_values("LastDayNum").groupby(
        ["Season", "TeamID"]).tail(1)[["Season", "TeamID", "CoachName"]]

    # Per-game records: (season, team_id, won, round), with the coach.
    records = []
    for _, g in tourney_results.iterrows():
        season = int(g["Season"])
        rnd = day_to_round(season, int(g["DayNum"]))
        if rnd is None:
            raise ValueError(f"{season}: tournament game on day {g['DayNum']}, which is in no "
                             "round; add that season's schedule to src/features/coach.py")
        records.append({"Season": season, "TeamID": int(g["WTeamID"]), "won": 1, "round": rnd})
        records.append({"Season": season, "TeamID": int(g["LTeamID"]), "won": 0, "round": rnd})
    games_df = pd.DataFrame(records, columns=["Season", "TeamID", "won", "round"])
    games_df = games_df.merge(coach_lookup, on=["Season", "TeamID"], how="left")
    games_df = games_df[games_df["CoachName"].notna()].copy()

    # Per-coach per-season aggregates.
    # max_won_round = the latest round in which the coach's team WON a game.
    games_df["round_if_won"] = games_df["round"].where(games_df["won"] == 1)
    season_agg = games_df.groupby(["CoachName", "Season"]).agg(
        games=("won", "size"),
        wins=("won", "sum"),
        max_won_round=("round_if_won", "max"),
    ).reset_index()
    # F4 appearance = won an E8 game (so reached F4) -> max_won_round >= 4.
    season_agg["f4_app"] = (season_agg["max_won_round"].fillna(0) >= 4).astype(int)
    # Champion = won a round-6 game (the championship final).
    season_agg["champ"] = (season_agg["max_won_round"].fillna(0) >= 6).astype(int)

    # Running career totals per coach, inclusive of each tournament season.
    season_agg = season_agg.sort_values(["CoachName", "Season"]).reset_index(drop=True)
    tot_cols = {"games": "coach_career_games", "wins": "coach_career_wins",
                "f4_app": "coach_career_f4_apps", "champ": "coach_career_champs"}
    by_coach = season_agg.groupby("CoachName")
    for c, name in tot_cols.items():
        season_agg[name] = by_coach[c].cumsum()
    season_agg["coach_career_seasons"] = by_coach.cumcount() + 1
    totals = season_agg[["CoachName", "Season", *tot_cols.values(), "coach_career_seasons"]]

    # Each field row takes its coach's totals from the latest tournament
    # season strictly before its own (as of the prior season); none -> 0.
    field = seeds[["Season", "TeamID"]].drop_duplicates().merge(
        coach_lookup, on=["Season", "TeamID"], how="inner")
    out = pd.merge_asof(
        field.sort_values("Season"), totals.sort_values("Season"),
        on="Season", by="CoachName", allow_exact_matches=False,
    )
    count_cols = [*tot_cols.values(), "coach_career_seasons"]
    out[count_cols] = out[count_cols].fillna(0).astype(int)
    out["coach_career_winpct"] = out["coach_career_wins"] / out["coach_career_games"].clip(lower=1)
    out = out.sort_values(["Season", "TeamID"]).reset_index(drop=True)
    return out[["Season", "TeamID",
                "coach_career_games", "coach_career_wins",
                "coach_career_winpct", "coach_career_f4_apps",
                "coach_career_champs", "coach_career_seasons"]]
