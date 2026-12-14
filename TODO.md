# TODO

Open items only, highest priority first. Finished work and the full
experiment record (what was tried, why it failed, findings-note links)
live in `docs/history.md` -- check it before proposing an experiment.

## Blocking for the 2027 tournament

1. **Season rollover.** 26 files hardcode `march-machine-learning-2026`;
   `config.yaml`'s `data.kaggle_dir` points at the supplemental dir, not
   the Mania bundle. Route data paths and the prediction season through
   `load_config()` so 2027 is a config change plus a data drop.
2. **Forward-prediction path.** Nothing produces a prediction-year
   bracket from the fixed stage-1 pipeline: `enhanced_model_v3.py`'s
   Step 10+ is hardwired to 2026 data, and `predict_2026_stage2.py` /
   `pairwise_probs_v4.json` predate both leak fixes. Build one script:
   tune on all seasons -> `STAGE1_SEEDS` ensemble -> prediction-season
   pairwise probabilities -> bracket + Kaggle file.
3. **Pool-aware bracket construction.** The goal is winning bracket
   pools (confirmed 2026-12-14), and the chalk bracket ties the crowd.
   Given pairwise probabilities, choose the bracket that maximizes
   P(top-k finish) against a model of opponent picks (public pick
   distributions), parameterized by pool size and scoring. Never tried.
   Data gap: the supplemental `Public Picks.csv` covers only 2025, so a
   multi-season backtest needs historical public pick percentages (e.g.
   ESPN Who Picked Whom) or a seed-based opponent model as a stand-in.
   Depends on calibrated probabilities (stage 1: LL 0.555, ECE 0.019 vs
   Vegas 0.545), so pair it with a calibration check; `pool_optimizer.py` and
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
rejected"), and v13's stage-2 blend did not replicate on retrained stage-1
frames (2026-12-14). Those verdicts were judged on one stage-1 frame by
bracket points; re-judge borderline ones by multi-seed log loss before
writing them off. Remaining levers, in order:

1. **Roster-level returning experience** (returning minutes/starters).
   Needs an external player-level source for 2003-2025.
2. **Self-supervised team embeddings** from regular-season margins, gated
   by 22-season tournament LOSO (spec:
   `docs/superpowers/specs/2026-05-09-non-tabular-model-class-scoping-design.md`).
3. **Full Bayesian Bradley-Terry** (strength + variance per team). Weak
   prior: plain and hierarchical BT both failed.
4. **Pre-tournament Vegas futures** as a team-strength feature. Demoted
   by the R64 closing-line blend FAIL.
