"""Build the canonical stage-1 (v4) LOSO pairwise frame.

Runs 22-season leave-one-season-out CV. Inside each holdout:
hyperparameters are tuned once on the training seasons (nested Optuna),
then one model per seed is fit with those params (season-grouped Platt
calibration) and the seeds' probabilities are averaged. Every pair in
each held-out season's field is written. A single seed's bracket points
vary by ~90 pts (docs/notes/2026-12-14-loso-tuning-calibration-leak.md);
averaging seeds stops the shipped frame from being a lottery draw, and
tuning once keeps extra seeds nearly free.

Usage (~25-30 min):
    python -m src.build_stage1_pairwise
    python -m src.build_stage1_pairwise --seeds 42,43 --out output/x.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main(argv=None) -> int:
    from src.enhanced_model_v3 import (
        STAGE1_SEEDS, leave_one_season_out_cv_weighted, prepare_loso_inputs,
    )

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", default=",".join(map(str, STAGE1_SEEDS)))
    parser.add_argument("--tune-trials", type=int, default=30)
    parser.add_argument("--out", default="output/pairwise_v4.csv")
    parser.add_argument(
        "--params-out", default="output/v4_loso_params_by_season.json",
        help="Per-holdout tuned params; pass its contents as "
             "MM_TUNED_PARAMS_V3 for leak-free fast reruns/ablations")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)  # the LOSO pairwise writer appends

    inputs = prepare_loso_inputs()
    os.environ["MM_PAIRWISE_OUT"] = str(out)
    try:
        cv = leave_one_season_out_cv_weighted(
            inputs["feature_matrix"], inputs["tourney_filtered"],
            inputs["regular_results"], inputs["feature_cols"],
            inputs["top_80_by_season"], tune_trials=args.tune_trials, seeds=seeds,
        )
    finally:
        del os.environ["MM_PAIRWISE_OUT"]

    ps = cv["per_season"]
    pooled = (ps.log_loss * ps.n_games).sum() / ps.n_games.sum()
    print(f"[stage1] seeds {seeds}: pooled LOSO log loss {pooled:.4f}, "
          f"accuracy {(ps.accuracy * ps.n_games).sum() / ps.n_games.sum():.3f}")
    params_out = Path(args.params_out)
    params_out.write_text(json.dumps(
        {"by_season": {str(k): v for k, v in sorted(cv["tuned_params_by_season"].items())}},
        indent=2) + "\n")
    print(f"[stage1] wrote {out} and {params_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
