# March Madness Bracket Prediction

Predicts NCAA men's tournament games as pairwise win probabilities, then
turns them into bracket picks for bracket pools (the primary goal) and,
secondarily, Kaggle March Machine Learning Mania submissions.

## Model

Three layers, each evaluated with leave-one-season-out (LOSO) cross
validation over 22 tournaments (2003-2025, no 2020):

1. **Stage 1 ("v4")** -- XGBoost on symmetric matchup pairs over 67
   team-season features: custom opponent-adjusted efficiency, four
   factors, rolling and late-season form, Massey ordinals,
   KenPom/Barttorvik aggregates, coach history, and pre-tournament Vegas
   aggregates.
2. **Stage 2 ("v8")** -- a small XGBoost corrector trained on stage-1
   probabilities plus seeds, averaged over 30 random seeds.
3. **v13 blend** -- uses stage 2 only on toss-up games
   (`max(p, 1-p) < 0.55`, 60/40 with stage 1); stage 1 everywhere else.

## Performance (honest, post leak fix)

| Frame | Bracket pts (22 seasons) | Tourney log loss |
|---|---|---|
| Vegas closing lines | -- | 0.545 |
| Stage 1 (v4) | 1955 | 0.559 |
| Stage 2 (v8, single seed) | 1983 | 0.553 |
| **v13 (production)** | **2134** | -- |

Bracket points use 1/2/4/8/16/32 per round for the chalk bracket.
Differences under ~35 points are seed noise.

Earlier versions of this README reported log loss 0.456 / 79% accuracy.
Those numbers came from Vegas features that included tournament games
(a leak, fixed May 2026); see `docs/history.md`.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt -e .
tar -xzf data/training_data.tar.gz -C data/raw/
.venv/Scripts/python -m pytest          # ~50 s; add -m slow for full-data tests
```

## Pipeline

```bash
# Stage 1 LOSO (~3 h+). The writer appends: delete the old file first.
MM_PAIRWISE_OUT=output/pairwise_v4.csv MM_SKIP_DEFAULT_LOSO=1 python -u src/enhanced_model_v3.py
python -m src.train_stage2                                     # v8
python -m src.train_stage2_v10 --features v8 --hparams v8 \
    --seeds $(seq -s, 42 71) --pairwise-out output/pairwise_v8_ens30.csv
python -m src.score_v13_blend                                  # v13
```

Forward prediction for a new tournament is not yet wired to v13; see
`TODO.md`.

## Layout

- `src/ingest/`, `src/features/`, `src/models/`, `src/bracket/` -- core library
- `src/enhanced_model_v3.py`, `src/train_stage2*.py`, `src/score_v13_blend.py` -- production pipeline
- `src/` (other top-level scripts) -- mostly one-off experiment drivers
- `docs/history.md` -- experiment log; `docs/notes/` -- findings; `docs/superpowers/` -- specs and plans
- `TODO.md` -- open work; `CLAUDE.md` -- rules for coding agents
