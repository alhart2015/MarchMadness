# Stage-1 tuning and calibration leak fix -- design

Date: 2026-12-14. Branch: `fix/loso-tuning-calibration-leak`. TODO.md #1.

## Problems (verified)

1. **Calibration discards the weighted model.** `src/models/train.py`
   fits a weighted XGB model on tournament + supplemental rows, then wraps
   it in `CalibratedClassifierCV(cv=StratifiedKFold(...), ensemble=False)`
   fit on tournament rows only. With a CV splitter sklearn clones and
   refits the estimator; with `ensemble=False` the prediction-time model
   is refit on the calibration data. So every v4 prediction came from an
   *unweighted XGB trained on tournament rows only*; the 5,566 weighted
   regular-season rows never reached a prediction. Reproduced on
   synthetic data: a signal present only in supplemental rows gets ~1%
   feature importance and does not move predictions.
2. **Shuffled k-fold over mirrored rows.** Each game is two rows (A vs B,
   B vs A). Shuffled `StratifiedKFold` puts mirrors in different folds,
   so out-of-fold predictions see their own game. This biases both the
   Platt fit (OOF predictions look better than real, so calibration
   sharpens -- consistent with v4 being over-confident vs Vegas, ECE
   0.037 vs 0.029) and Optuna (rewards memorization).
3. **Tuning sees the holdout.** `tune_hyperparameters` runs once on all
   seasons pooled; LOSO then evaluates every season with params chosen
   using it. Tuning also ignores sample weights and scores log loss on
   supplemental rows, not the tournament games we predict.
4. **Rejected feature still wired in.** `team_seed_residual_*` (FAIL,
   -84 brkt pts, 2026-05-09) was never unwired. Canonical
   `pairwise_v4.csv` (2026-05-04) predates it, so current code no longer
   reproduces the canonical frame's feature set.

## Design

- **Season groups.** `build_matchup_data` / `build_weighted_matchup_data`
  gain opt-in `return_seasons=True`. Callers that tune or calibrate pass
  season as `groups`. Default groups (legacy callers) = mirrored-pair
  index (`row // 2`), which keeps a game's two rows together.
- **Calibration** (`train_model`): final model = weighted XGB on all
  rows. Platt scaling is fit on out-of-fold predictions for the
  calibration rows (tournament rows when weighted, else all rows) from
  `GroupKFold` models trained with the same weights -- so OOF season S
  comes from a model that never saw season S, mirroring deployment.
  Platt input is logit(p) (identity is representable), not raw p.
  `calibrate=False` returns the uncalibrated model for comparison.
- **Tuning** (`tune_hyperparameters`): `GroupKFold` by season,
  weighted fits, objective = log loss on tournament rows of the held-out
  fold.
- **Nested LOSO**: `leave_one_season_out_cv_weighted(tune_trials=N)`
  tunes on the training seasons inside each holdout. The final
  forward-prediction model tunes on all historical seasons (legitimate:
  the prediction season is not in them).
- Unwire `team_seed_residual_*` from the v4 build.

## Measurement plan

22-season LOSO, locked env, report pooled tourney log loss, accuracy,
chalk bracket points (noise floor ~35), then downstream v13:

| Config | Calibration | Params |
|---|---|---|
| A (baseline repro) | current | canonical (leaky-tuned) |
| B0 | none (weighted model) | canonical |
| B | fixed (grouped OOF, logit Platt) | canonical |
| C | fixed | nested LOSO tuning (30 trials) |

A must reproduce the canonical v4 aggregate (LL 0.559, ~1955 pts).
Decision rule: adopt the honest pipeline (C, or B/B0 if calibration or
nested tuning does not help) regardless of whether bracket points rise --
this is a correctness fix, and later stages (v8, v13, pool optimizer)
must be rebuilt on honest stage-1 numbers. Ask before replacing canonical
artifacts.
