# March Madness Bracket Prediction

Predicts NCAA men's tournament games as pairwise win probabilities, then
turns them into bracket picks for bracket pools (the primary goal) and,
secondarily, Kaggle March Machine Learning Mania submissions.

## Model

A fixed blend of four models. Two, a third each, XGBoost and an antisymmetric neural
net trained on point margin, work over symmetric matchup pairs of 67 team-season features: custom
opponent-adjusted efficiency, four factors, rolling and late-season form,
Massey ordinals, KenPom/Barttorvik aggregates, coach history, and
pre-tournament Vegas aggregates. They train on tournament games plus
down-weighted regular-season games between tournament teams (the
predicted season's own included), recent seasons weighted more; five
seeds per model. The other two, a sixth each, are networks trained on every
regular-season game since 2003 to predict both teams' scores and the
closing line: one from each team's offense and defense ratings that day, one
by reading its earlier games that season in order. Both also know who is on
each team: returning players, transfers, and regulars who have stopped playing.

Evaluated with leave-one-season-out (LOSO) cross validation over 23
tournaments (2003-2026, no 2020; the table's first rows use 2003-2025 to
compare like with like); hyperparameters and calibration are fit
inside each holdout, so no season is scored by a model tuned on it.

## Performance

| Frame | Bracket pts (22 seasons) | Tourney log loss |
|---|---|---|
| Vegas closing lines | -- | 0.545 |
| XGBoost alone ("v4", until Dec 2026) | 1931 | 0.5545 (acc 70.8%) |
| Without the pretrained network ("v5") | 1988 | 0.5463 (acc 70.9%) |
| Without the game-sequence network ("v6") | 2053 | 0.5445 (acc 71.1%) |
| Without player rosters ("v7") | 2067 | 0.5443 (acc 71.2%) |
| **Model (production, "v8")** | **2047** | **0.5443** (acc 71.4%) |
| Model, with 2026 (23 seasons) | 2150 | 0.5408 (acc 71.6%) |

Bracket points use 1/2/4/8/16/32 per round for the chalk bracket.
Differences under ~90 points are seed noise.

History of retracted numbers (details in `docs/history.md` and
`docs/notes/`):
- Log loss 0.456 / 79% accuracy: Vegas features included tournament
  games (leak, fixed May 2026).
- "v13" stage-2 blend, 2134 pts: did not replicate when stage 1 was
  retrained; retired Dec 2026 with a calibration and tuning leak fix.

## Data credits

Player box scores (`data/player_games.parquet`) are derived from ESPN data
published by [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data)
under CC-BY-4.0, reduced to Division I regular-season games.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt -e .
tar -xzf data/training_data.tar.gz -C data/raw/
.venv/Scripts/python -m pytest          # ~10 s; add -m slow for full-data tests
```

## Pipeline

```bash
python -m src.build_stage1_pairwise   # LOSO frame -> output/pairwise_v8.csv (~10 min, CUDA GPU)
python -m src.predict_season          # forecast config's predict_season -> output/forecast_<S>/
```

Making the real picks in March, step by step: `docs/selection-sunday.md`.

The forecast trains on every tournament before the target (and regular
seasons through the target's) and needs the
target's seeds (released on Selection Sunday). Outputs: `pairwise.csv`,
`chalk_bracket.csv`, `advancement.csv` (P(reach each stage), Monte
Carlo), `params.json`. Run it for a past season to backtest.

## Layout

- `src/ingest/` -- raw data loading, team-name resolution
- `src/features/` -- feature computation; `stage1.py` assembles the model's feature set
- `src/models/` -- `loso.py` (model-agnostic LOSO harness), `stage1.py` (production blend, XGB), `mlp.py` (neural net), `pretrain.py` and `sequence.py` (networks pretrained on regular seasons), training/tuning
- `src/bracket/` -- tournament simulation and bracket strategies
- `src/build_stage1_pairwise.py` -- builds the canonical LOSO frame; `src/score_chalk_brackets.py` -- bracket-points metric
- `src/ablate_stage1.py` -- feature ablations
- `src/pool/` -- pool strategy (#45): `run_bracket` (bracket pools), `run_pick10` (pick-10 pools)
- `docs/history.md` -- experiment log; `docs/notes/` -- findings; `docs/superpowers/` -- specs and plans
- GitHub issues -- open work; `CLAUDE.md` -- rules for coding agents
