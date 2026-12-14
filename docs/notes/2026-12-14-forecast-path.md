# Forecast path (`src.predict_season`) -- validation

2026-12-14. Issue #43.

## What it does

`python -m src.predict_season --season S` trains stage 1 (Stage1XGB, tuned
once, 5 seeds) on tournament and late-season games from seasons strictly
before S, through `loso.fit_on_seasons` -- the same function the LOSO
backtest uses, so the two paths cannot drift. It predicts every pair in
S's 68-team field and walks the season's Kaggle slots (First Four
included) for the chalk bracket and a 10,000-run Monte Carlo of
P(reach each stage). It refuses to run without S's seeds.

## Backtest: S = 2025 (trained on 2003-2024 only)

| | log loss | accuracy | bracket pts |
|---|---|---|---|
| Forecast (seasons < 2025) | 0.4478 | 83.6% | 141 |
| LOSO holdout 2025 (`pairwise_v4.csv`) | 0.4492 | 83.6% | 141 |

The LOSO 2025 holdout trains on every other season: 2003-2024 plus the
2026 late-season regular-season games already in the bundle. The forecast
drops those, and they differ in that and in the separately tuned
hyperparameters. Pairwise |dp| mean 0.0115,
max 0.065, correlation 0.998 over all 2,278 pairs. One season is not a
model evaluation; this checks the forecast path, not the model.

## 2026

Trained on 2003-2025: Duke is the chalk champion (P(title) 0.26),
then Michigan 0.14 and Arizona 0.14. The bundle has 2026 seeds but no
2026 results, so it cannot be scored here.
