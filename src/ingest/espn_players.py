"""Player box scores for every Division I regular-season game (#51).

Source: ESPN box scores republished by the sportsdataverse project
(github.com/sportsdataverse/sportsdataverse-data, release
espn_mens_college_basketball_player_boxscores, CC-BY-4.0), 2005 on.

    python -m src.ingest.espn_players            # download what is missing, rebuild
    python -m src.ingest.espn_players --refresh  # download everything again

Writes data.player_games, one row per player who played in a game that is in
Kaggle's regular-season table. ESPN team ids become TeamIDs through
data.espn_teams, a table checked against final scores; names are not enough
(ESPN's "Cincinnati Lions" are not Cincinnati). Tournament and non-Division-I
games have no row in Kaggle's table, so they never get in.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import ROOT, data_path

FIRST = 2005  # ESPN has no player boxes for 2003 and 2004
URL = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
       "espn_mens_college_basketball_player_boxscores/player_box_{season}.parquet")
RAW_DIR = ROOT / "data" / "raw" / "espn_player_box"
STATS = {"minutes": "Min", "points": "Pts", "field_goals_made": "FGM", "field_goals_attempted": "FGA",
         "free_throws_made": "FTM", "free_throws_attempted": "FTA", "offensive_rebounds": "OR",
         "defensive_rebounds": "DR", "assists": "Ast", "steals": "Stl", "blocks": "Blk",
         "turnovers": "TO", "fouls": "PF"}
KEYS = ["Season", "DayNum", "TeamID", "PlayerID"]
# A team's minutes in a complete box: 200, plus 25 per overtime, with slack.
MIN_TEAM_MINUTES = 190
LATE_DAYS = 14
COMPLETE_FROM = 2018  # earlier, a few teams have almost no boxes
MIN_COVERAGE = 0.8  # 2005, the thinnest season, has 0.86


def match_games(box: pd.DataFrame, games: pd.DataFrame, day_zero: pd.Series, teams: dict[int, int]) -> pd.DataFrame:
    """Raw ESPN rows of one or more seasons -> STATS rows keyed by KEYS.

    games: Kaggle compact results. A box belongs to a game when both teams and
    both scores agree and the dates are at most a day apart (ESPN dates some
    late games the next day). Incomplete boxes are dropped."""
    box = box.assign(TeamID=box["team_id"].map(teams), OppID=box["opponent_team_id"].map(teams))
    box = box[box["TeamID"].notna() & box["OppID"].notna() & box["athlete_id"].notna()]
    day = (pd.to_datetime(box["game_date"]) - box["season"].map(day_zero)).dt.days
    box = box.assign(EspnDay=day)
    side = [games.rename(columns={f"{a}TeamID": "TeamID", f"{b}TeamID": "OppID", f"{a}Score": "team_score",
                                  f"{b}Score": "opponent_team_score"})[
        ["Season", "DayNum", "TeamID", "OppID", "team_score", "opponent_team_score"]] for a, b in ("WL", "LW")]
    key = ["Season", "TeamID", "OppID", "team_score", "opponent_team_score"]
    heads = box.rename(columns={"season": "Season"})[["game_id", *key, "EspnDay"]].drop_duplicates()
    hit = heads.merge(pd.concat(side), on=key)
    hit["gap"] = (hit["EspnDay"] - hit["DayNum"]).abs()
    hit = hit[hit["gap"] <= 1].sort_values(["gap", "game_id"])
    hit = hit.drop_duplicates(["Season", "DayNum", "TeamID"]).drop_duplicates(["game_id", "TeamID"])
    out = box.merge(hit[["game_id", "TeamID", "Season", "DayNum"]], on=["game_id", "TeamID"])
    out = out.rename(columns={**STATS, "athlete_id": "PlayerID"})[[*KEYS, *STATS.values()]]
    out[list(STATS.values())] = out[list(STATS.values())].apply(pd.to_numeric, errors="coerce").fillna(0)
    out = out[out["Min"] > 0].drop_duplicates(KEYS)
    full = out.groupby(KEYS[:3])["Min"].transform("sum") >= MIN_TEAM_MINUTES
    return (out[full].astype({"Season": "int16", "DayNum": "int16", "TeamID": "int16", "PlayerID": "int32",
                              **{c: "int16" for c in STATS.values()}})
            .sort_values(KEYS).reset_index(drop=True))


def load_team_ids() -> dict[int, int]:
    t = pd.read_csv(data_path("espn_teams"))
    if t["espn_team_id"].duplicated().any() or t["kaggle_team_id"].duplicated().any():
        raise ValueError("espn_teams must be one to one")
    return dict(zip(t["espn_team_id"], t["kaggle_team_id"]))


def coverage(players: pd.DataFrame, games: pd.DataFrame, by=("Season",)) -> pd.Series:
    """Share of team-games with a box score, by season or (Season, TeamID)."""
    side = pd.concat([games[["Season", "DayNum", f"{c}TeamID"]].set_axis(KEYS[:3], axis=1) for c in "WL"])
    have = pd.MultiIndex.from_frame(players[KEYS[:3]].drop_duplicates())
    side["box"] = pd.MultiIndex.from_frame(side).isin(have)
    return side.groupby(list(by))["box"].mean()


def check_coverage(players: pd.DataFrame, games: pd.DataFrame) -> None:
    """Raise if games since FIRST lack box scores: a season as a whole, its
    last LATE_DAYS days (player_games not rebuilt after a data drop), or, from
    COMPLETE_FROM on, one team (a wrong id in data.espn_teams). Without them a
    roster would silently be out of date or unknown."""
    games = games[games["Season"] >= FIRST]
    late = games[games["DayNum"] > games.groupby("Season")["DayNum"].transform("max") - LATE_DAYS]
    by_team = coverage(players, games[games["Season"] >= COMPLETE_FROM], KEYS[:1] + ["TeamID"])
    for what, share in (("season", coverage(players, games)), (f"last {LATE_DAYS} days of", coverage(players, late)),
                        ("season, team", by_team)):
        low = share[share < MIN_COVERAGE]
        if len(low):
            raise ValueError(f"player box scores are missing or out of date (share of team-games covered, {what}: "
                             f"{low.round(2).to_dict()}); run python -m src.ingest.espn_players --refresh, and "
                             f"check data.espn_teams if single teams are listed")


def load_player_games(games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Player box scores; with games, only those games' seasons, checked."""
    players = pd.read_parquet(data_path("player_games"))
    if games is not None:
        players = players[players["Season"].isin(games["Season"].unique())].reset_index(drop=True)
        check_coverage(players, games)
    return players


def _fetch(season: int, refresh: bool) -> Path:
    path = RAW_DIR / f"player_box_{season}.parquet"
    if refresh or not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(season=season), part)
        part.replace(path)
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args(argv)
    mania = data_path("mania_dir")
    games = pd.read_csv(mania / "MRegularSeasonCompactResults.csv")
    games = games[games["Season"] >= FIRST]
    day_zero = pd.to_datetime(pd.read_csv(mania / "MSeasons.csv").set_index("Season")["DayZero"])
    teams = load_team_ids()
    missing = set(games["WTeamID"]) | set(games["LTeamID"])
    missing -= set(teams.values())
    if missing:
        raise ValueError(f"no ESPN id for TeamIDs {sorted(missing)}; add them to data.espn_teams")
    cols = ["game_id", "season", "game_date", "athlete_id", "team_id", "opponent_team_id", "team_score",
            "opponent_team_score", *STATS]
    out = pd.concat([match_games(pd.read_parquet(_fetch(s, args.refresh), columns=cols),
                                 games[games["Season"] == s], day_zero, teams)
                     for s in sorted(games["Season"].unique())], ignore_index=True)
    out.to_parquet(data_path("player_games"), compression="zstd", index=False)
    share = coverage(out, games)
    print(f"{len(out):,} player-games; share of team-games with a box score:")
    print(share.round(3).to_string())
    team = coverage(out, games, KEYS[:1] + ["TeamID"])
    print(f"(season, team) below one half: {team[team < 0.5].round(2).to_dict()}")
    check_coverage(out, games)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
