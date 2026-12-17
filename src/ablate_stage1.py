"""Feature ablations for the production stage-1 model.

Runs LOSO for a baseline and for each dropped feature group (or single
feature), reusing the per-holdout params from the canonical build
(output/stage1_v9_params_by_season.json) -- each holdout's own params, tuned
without it, so no tuning leak and no 25-minute Optuna rerun per ablation.
Reports pooled LOSO log loss and chalk bracket points per variant.

Bracket-point deltas under ~90 are seed noise; judge by log loss.

Usage:
    python -m src.ablate_stage1                         # every group in GROUPS
    python -m src.ablate_stage1 --groups coach vegas_trend
    python -m src.ablate_stage1 --features late_sos kp_EXP
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from src.features.stage1 import build_stage1_features
from src.models.loso import default_n_jobs, run_loso
from src.models.sequence import pretrained_members
from src.models.stage1 import STAGE1_SEEDS, load_params_by_season, production_model
from src.score_chalk_brackets import score_pairwise_path

GROUPS = {
    "late_season": ["late_adj_oe", "late_adj_de", "late_adj_em", "late_sos"],
    "trajectory": ["efficiency_trend", "margin_trend"],
    "conf_tourney": ["conf_tourney_wins", "conf_tourney_champ"],
    "vegas_trend": ["vegas_late_spread_delta"],
    "coach": ["coach_career_games", "coach_career_wins", "coach_career_winpct",
              "coach_career_f4_apps", "coach_career_champs", "coach_career_seasons"],
}


def ablation_plan(groups=None, features=None) -> list[tuple[str, list[str]]]:
    """[(tag, dropped features)], baseline first."""
    plan = [("baseline", [])]
    if features:
        plan += [(f, [f]) for f in features]
    else:
        names = groups or list(GROUPS)
        unknown = set(names) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown groups: {sorted(unknown)}")
        plan += [(g, GROUPS[g]) for g in names]
    return plan


def bracket_points(pairwise: pd.DataFrame) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pairwise.csv"
        pairwise.to_csv(path, index=False)
        return score_pairwise_path(path)["total_pts"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--groups", nargs="*")
    p.add_argument("--features", nargs="*")
    p.add_argument("--params", default="output/stage1_v9_params_by_season.json")
    p.add_argument("--seeds", default=",".join(map(str, STAGE1_SEEDS)))
    p.add_argument("--out", default="output/ablation_stage1.csv")
    args = p.parse_args(argv)

    plan = ablation_plan(args.groups, args.features)
    params = load_params_by_season(Path(args.params).read_text())
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    fs = build_stage1_features()
    pretrained = pretrained_members(fs.feature_matrix, seeds)  # does not use the ablated features

    rows = []
    for tag, dropped in plan:
        res = run_loso(fs.without(dropped), production_model(pretrained, seeds=seeds, params_by_season=params),
                       verbose=False, n_jobs=default_n_jobs(len(params)))
        rows.append({"ablation": tag, "n_features": len(fs.feature_cols) - len(dropped),
                     "log_loss": res.pooled_log_loss, "accuracy": res.pooled_accuracy,
                     "bracket_pts": bracket_points(res.pairwise)})
        print(f"[ablate] {tag:14s} LL {rows[-1]['log_loss']:.4f}  "
              f"pts {rows[-1]['bracket_pts']:.0f}", flush=True)

    df = pd.DataFrame(rows)
    base = df.iloc[0]
    df["log_loss_delta"] = df["log_loss"] - base["log_loss"]
    df["bracket_pts_delta"] = df["bracket_pts"] - base["bracket_pts"]
    df.to_csv(args.out, index=False)
    print(f"[ablate] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
