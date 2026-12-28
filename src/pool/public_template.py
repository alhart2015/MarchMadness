"""An empty public-picks file to fill in by hand from ESPN's percentages.

    python -m src.pool.public_template [--season S] [--out PATH]

One row per team of the round of 64, by region with first-round opponents
together, and names the pool drivers understand. An opening-round game has one row, named for one of its two
teams: enter what ESPN shows for the pair. Type each percentage as shown (31.4
or 31.4%), then pass the file with --public-picks. The drivers check that the
shares of every game sum to about 100%, so most typing errors stop them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.bracket.slots import load_season_bracket
from src.config import data_path, predict_season
from src.pool.entry import region_names
from src.pool.field import build_field
from src.pool.public import ROUND_COLS
from src.pool.run_bracket import opening_games


def template(season: int) -> pd.DataFrame:
    bracket = load_season_bracket(season)
    games = opening_games(bracket)
    names = pd.read_csv(data_path("mania_dir") / "MTeams.csv").set_index("TeamID")["TeamName"]
    field = build_field(bracket, lambda a, b: 0.5, {slot: a for slot, a, _ in games})
    other = {a: b for _, a, b in games}
    seed = bracket.team_to_seed
    regions = region_names(season)
    return pd.DataFrame([{
        "YEAR": season, "REGION": regions[seed[t][0]], "SEED": int(seed[t][1:3]), "TEAM": names[t],
        "OR": names[other[t]] if t in other else "", **{c: "" for c in ROUND_COLS}} for t in map(int, field.teams)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", type=int, default=None, help="default: config's predict_season")
    ap.add_argument("--out", default=None, help="default: data/raw/public_picks_S.csv")
    args = ap.parse_args(argv)
    season = args.season or predict_season()
    out = Path(args.out or f"data/raw/public_picks_{season}.csv")
    if out.exists():
        raise FileExistsError(f"{out} exists; delete it or name another with --out")
    template(season).to_csv(out, index=False)
    print(f"wrote {out}: 64 teams, {len(ROUND_COLS)} percentages each")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
