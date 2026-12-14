# TODO

Open items only, highest priority first. Finished work and the full
experiment record (what was tried, why it failed, findings-note links)
live in `docs/history.md` -- check it before proposing an experiment.

## Blocking for the 2027 tournament

1. **Fix the hyperparameter-tuning and calibration leak.**
   `src/models/tuning.py` tunes on all seasons pooled with shuffled
   `StratifiedKFold`; `enhanced_model_v3.py` then reuses those params in
   its "LOSO" evaluation, so every held-out season influenced its own
   hyperparameters. Shuffled folds also split the two mirrored rows of
   one game across folds. Platt calibration in `src/models/train.py` uses
   the same shuffled split, and the canonical v4 regen reuses params
   tuned on the *leaky* Vegas run (`MM_TUNED_PARAMS_V3`). Fix: nested
   LOSO (or fixed params chosen without the holdout) and game-grouped
   folds; then regenerate v4 -> v8 -> v13 and record the honest numbers.
2. **Season rollover.** 26 files hardcode `march-machine-learning-2026`;
   `config.yaml`'s `data.kaggle_dir` points at the supplemental dir, not
   the Mania bundle. Route data paths and the prediction season through
   `load_config()` so 2027 is a config change plus a data drop.
3. **Forward-prediction path for v13.** v13 exists only as a backtest
   frame (`output/pairwise_v13.csv`). Nothing produces a prediction-year
   v13 bracket: `predict_2026_stage2.py` applies single-seed v8, and the
   2026 stage-1 it used (`pairwise_probs_v4.json`) predates the Vegas
   leak fix. Build one script: clean stage-1 for the prediction season
   -> 30-seed stage-2 -> v13 blend -> bracket + Kaggle file.
4. **Pool-aware bracket construction.** The goal is winning bracket
   pools (confirmed 2026-12-14), and the chalk bracket ties the crowd.
   Given pairwise probabilities, choose the bracket that maximizes
   P(top-k finish) against a model of opponent picks (public pick
   distributions), parameterized by pool size and scoring. Never tried.
   Data gap: the supplemental `Public Picks.csv` covers only 2025, so a
   multi-season backtest needs historical public pick percentages (e.g.
   ESPN Who Picked Whom) or a seed-based opponent model as a stand-in.
   Depends on calibrated probabilities (v4 is over-confident vs Vegas:
   LL 0.559 vs 0.545), so pair it with a calibration check; `pool_optimizer.py` and
   `src/bracket/` are the starting points to evaluate.

## Engineering

- **Archive one-off experiment scripts.** ~60 top-level `src/*.py`;
  most are `diagnose_*`, `sweep_*`, `clause2_*`, `run_gnn_*` drivers
  for closed experiments. Delete them (git history keeps them) or move
  to `src/experiments/`; keep the production pipeline obvious.
- **Single team-name resolver.** Vegas names
  (`_build_vegas_name_to_kaggle_map`) and KenPom IDs (`kp_to_kaggle`) are
  resolved inside `enhanced_model_v3.py`, not `src/ingest/team_mapping.py`.
  Consolidate.
- **Extract `train_one_season(...)`** from
  `leave_one_season_out_cv_weighted` so experiment drivers stop copying
  the ~80-line LOSO body (see history: team-program-history experiment).
- **Hardcoded scoring weights** in `src/bracket/strategies.py:121`;
  read `bracket.scoring` from config.
- **ASCII check as a test** instead of a remembered rule: scan tracked
  text files for non-ASCII.

## Research queue

Seven same-data feature additions to v4 failed (see history, "Tried and
rejected"); v13's stage-2 blend is the only post-leak-fix lift. Remaining
levers, in order:

1. **Roster-level returning experience** (returning minutes/starters).
   Needs an external player-level source for 2003-2025.
2. **Self-supervised team embeddings** from regular-season margins, gated
   by 22-season tournament LOSO (spec:
   `docs/superpowers/specs/2026-05-09-non-tabular-model-class-scoping-design.md`).
3. **Full Bayesian Bradley-Terry** (strength + variance per team). Weak
   prior: plain and hierarchical BT both failed.
4. **Pre-tournament Vegas futures** as a team-strength feature. Demoted
   by the R64 closing-line blend FAIL.
