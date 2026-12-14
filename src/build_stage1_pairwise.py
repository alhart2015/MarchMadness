"""Build the canonical stage-1 (v4) LOSO pairwise frame.

22-season leave-one-season-out: inside each holdout, hyperparameters are
tuned once on the training seasons (nested Optuna), then one model per seed
in STAGE1_SEEDS is fit (season-grouped Platt calibration) and their
probabilities averaged. Writes every pair in each held-out field, plus the
per-holdout params (reuse them via ablate_stage1 --params for leak-free
fast reruns).

Usage (~3 min on a many-core machine; ~25 min with --jobs 1):
    python -m src.build_stage1_pairwise
    python -m src.build_stage1_pairwise --seeds 42,43 --out output/x.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.features.stage1 import build_stage1_features
from src.models.loso import default_n_jobs, run_loso
from src.models.stage1 import STAGE1_SEEDS, TUNE_TRIALS, Stage1XGB, dump_params_by_season


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", default=",".join(map(str, STAGE1_SEEDS)))
    parser.add_argument("--tune-trials", type=int, default=TUNE_TRIALS)
    parser.add_argument("--out", default="output/pairwise_v4.csv")
    parser.add_argument("--params-out", default="output/v4_loso_params_by_season.json")
    parser.add_argument("--jobs", type=int, default=None,
                        help="parallel holdout processes (default: one per holdout, "
                             "2 cores each); 1 = serial")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    model = Stage1XGB(seeds=seeds, tune_trials=args.tune_trials)
    fs = build_stage1_features()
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
