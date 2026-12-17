"""Build the canonical stage-1 (v9) LOSO pairwise frame.

Leave-one-season-out of the production model
(src.models.stage1.production_model): inside each holdout, the XGB
member's hyperparameters are tuned on the training seasons (nested Optuna),
then it and the MLP are fit per seed in STAGE1_SEEDS and blended with the
two pretrained networks, which are trained once, on regular seasons only. Writes
every pair in each held-out field, plus the per-holdout XGB params (reuse
them via ablate_stage1 --params for leak-free fast reruns).

Usage (~10 min on a many-core machine with a CUDA GPU):
    python -m src.build_stage1_pairwise
    python -m src.build_stage1_pairwise --seeds 42,43 --out output/x.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.features.stage1 import build_stage1_features
from src.models.loso import default_n_jobs, run_loso
from src.models.sequence import pretrained_members
from src.models.stage1 import STAGE1_SEEDS, TUNE_TRIALS, dump_params_by_season, production_model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", default=",".join(map(str, STAGE1_SEEDS)))
    parser.add_argument("--tune-trials", type=int, default=TUNE_TRIALS)
    parser.add_argument("--out", default="output/stage1_v9_pairwise.csv")
    parser.add_argument("--params-out", default="output/stage1_v9_params_by_season.json")
    parser.add_argument("--jobs", type=int, default=None,
                        help="parallel holdout processes (default: one per holdout, "
                             "2 cores each); 1 = serial")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    fs = build_stage1_features()
    model = production_model(pretrained_members(fs.feature_matrix, seeds), seeds=seeds,
                             tune_trials=args.tune_trials)
    n_seasons = fs.tourney["Season"].nunique()
    jobs = args.jobs if args.jobs is not None else default_n_jobs(n_seasons)
    result = run_loso(fs, model, n_jobs=jobs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.pairwise.to_csv(out, index=False)
    Path(args.params_out).write_text(dump_params_by_season(model.tuned_params_))
    print(f"[stage1] seeds {seeds}: pooled LOSO log loss {result.pooled_log_loss:.4f}, "
          f"accuracy {result.pooled_accuracy:.3f}")
    print(f"[stage1] wrote {out} and {args.params_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
