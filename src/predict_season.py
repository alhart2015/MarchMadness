"""Forecast a tournament: train stage 1 on every season before it, then
predict the field, the chalk bracket and each team's advancement odds.

Training uses tournament games from seasons strictly before the target,
plus down-weighted regular-season games from those seasons and from the
target's own regular season (all before Selection Sunday), through the same
production model (src.models.stage1.production_model) and fit code as the
LOSO backtest. The pretrained networks see regular seasons through the
target's only. The target season's features use only pre-tournament data.

Outputs in output/forecast_<season>/:
  pairwise.csv       p(team_a beats team_b) for every pair in the field
  chalk_bracket.csv  the favorite in every slot
  advancement.csv    P(reach each stage, R64 .. Champ), from Monte Carlo
  params.json        the XGB member's tuned hyperparameters

For a past season (results in the bundle) it also scores itself, which is
how the path is validated: `--season 2025` trains on 2003-2024 tournaments
(and regular seasons through 2025's) only.

Usage:
    python -m src.predict_season                # config seasons.predict_season
    python -m src.predict_season --season 2025  # backtest
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.bracket.slots import ROUND_NAMES, load_season_bracket, pairwise_prob_fn, slot_round
from src.config import data_path, predict_season
from src.features.stage1 import FeatureSet, build_stage1_features
from src.ingest.raw import load_tourney_results
from src.models.loso import fit_on_seasons, predict_field
from src.models.sequence import pretrained_members
from src.models.stage1 import STAGE1_SEEDS, TUNE_TRIALS, production_model
from src.score_chalk_brackets import score_pairwise_path


def forecast_pairwise(fs: FeatureSet, model, season: int, team_ids) -> pd.DataFrame:
    """Fit on tournaments before `season` (and regular seasons through
    `season`'s); pairwise probabilities for `team_ids`."""
    seen = set(fs.tourney["Season"].unique()) | set(fs.regular_results["Season"].unique())
    train = {s for s in seen if s < season}
    if not train:
        raise ValueError(f"no seasons before {season} to train on")
    missing = sorted(set(team_ids) - set(fs.feature_matrix.loc[fs.feature_matrix.Season == season, "TeamID"]))
    if missing:
        raise ValueError(f"{season} field teams without a feature row: {missing}")
    fitted, medians = fit_on_seasons(fs, model, train, holdout=season)
    return predict_field(fs, fitted, medians, season, team_ids)


def backtest_report(pairwise: pd.DataFrame, season: int, path: Path) -> dict | None:
    """Metrics against actual results, if the bundle has them."""
    results = load_tourney_results()
    games = results[results.Season == season]
    if games.empty:
        return None
    p = pairwise_prob_fn(pairwise, season)
    probs = np.array([p(int(w), int(l)) for w, l in zip(games.WTeamID, games.LTeamID)])
    return {
        "games": len(games),
        "log_loss": float(log_loss(np.ones(len(probs)), probs, labels=[0, 1])),
        "accuracy": float((probs > 0.5).mean()),
        "bracket_pts": score_pairwise_path(path)["per_season_pts"].get(season),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--seeds", default=",".join(map(str, STAGE1_SEEDS)))
    ap.add_argument("--tune-trials", type=int, default=TUNE_TRIALS)
    ap.add_argument("--sims", type=int, default=10_000)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    season = args.season or predict_season()
    out = Path(args.out_dir or f"output/forecast_{season}")

    bracket = load_season_bracket(season)  # fail fast before the feature build
    fs = build_stage1_features()
    seeds = [int(s) for s in args.seeds.split(",")]
    model = production_model(pretrained_members(fs.feature_matrix, seeds, through=season),
                             seeds=seeds, tune_trials=args.tune_trials)
    pairwise = forecast_pairwise(fs, model, season, bracket.teams)
    p = pairwise_prob_fn(pairwise, season)

    names = pd.read_csv(data_path("mania_dir") / "MTeams.csv").set_index("TeamID")["TeamName"]
    team_seed = {t: s for s, t in bracket.seed_to_team.items()}
    chalk = bracket.chalk(p)
    opponents = {}
    for slot, strong, weak in bracket.games:
        a = bracket._side(strong, chalk)
        b = bracket._side(weak, chalk)
        opponents[slot] = (a, b)
    chalk_df = pd.DataFrame([{
        "slot": slot, "round": ROUND_NAMES[slot_round(slot)],
        "winner": names.get(w, w), "winner_seed": team_seed[w],
        "loser": names.get(a if w == b else b), "p_winner": p(w, b if w == a else a),
    } for slot, (a, b) in opponents.items() for w in [chalk[slot]]])

    adv = bracket.simulate(p, n=args.sims)
    adv.insert(0, "seed", [team_seed[t] for t in adv.index])
    adv.insert(0, "team", [names.get(t, t) for t in adv.index])
    adv = adv.sort_values(["Champ", "NCG", "F4"], ascending=False)

    out.mkdir(parents=True, exist_ok=True)
    pairwise.to_csv(out / "pairwise.csv", index=False)
    chalk_df.to_csv(out / "chalk_bracket.csv", index=False)
    adv.round(4).to_csv(out / "advancement.csv")
    (out / "params.json").write_text(json.dumps(model.tuned_params_.get(season), indent=2) + "\n")

    champ = chalk[bracket.games[-1][0]]
    print(f"[forecast] {season}: trained on tournaments < {season}; chalk champion "
          f"{names.get(champ, champ)} ({team_seed[champ]})")
    print(adv.head(8)[["team", "seed", "E8", "F4", "NCG", "Champ"]].to_string())
    report = backtest_report(pairwise, season, out / "pairwise.csv")
    if report:
        print(f"[forecast] backtest vs actual: {report}")
    print(f"[forecast] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
