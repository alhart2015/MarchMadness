# CLAUDE.md

NCAA men's tournament prediction: pairwise win probabilities -> bracket
picks for **bracket pools (the primary goal)**; Kaggle March Machine
Learning Mania submissions are secondary. Open work is in
`TODO.md`; the full record of what has been tried (and why it failed) is
`docs/history.md` -- read the relevant part before proposing an experiment.

## Correctness over speed

A plausible-looking wrong probability is worse than none: it silently
changes picks and misleads every later model decision. Verify claims
against code and data before stating them. This repo has already shipped
one large leak (Vegas features computed over tournament games, inflating
LOSO log loss from 0.559 to 0.437); treat any result that looks too good
as a leak until shown otherwise.

## Goal and scorecard

**Goal: win bracket pools** (confirmed 2026-12-14). Kaggle is secondary.

- **Model metric: 22-season LOSO bracket points** for the chalk bracket
  (`bracket.scoring` weights) via
  `src.score_chalk_brackets.score_pairwise_path`. It measures how often
  the model picks winners, and is blind to probability magnitude.
- **Winning a pool is not maximizing expected points.** In a pool of N
  entrants the chalk bracket ties the crowd; the submitted bracket must
  trade some expected points for differentiation (P(top finish) against
  a model of opponent picks). That optimization runs a Monte Carlo over
  the pairwise probabilities, so **calibration matters again** -- log
  loss is the secondary model metric, not an irrelevant one.

Honest baselines (locked env, 2026-12-14, 22 seasons 2003-2025 excl. 2020):

| Frame | Bracket pts | Tourney log loss |
|---|---|---|
| Vegas closing lines | -- | 0.545 |
| v4 stage-1 (`pairwise_v4.csv`) | 1955 | 0.559 (acc ~70%) |
| v8 stage-2 single seed (`pairwise_v8.csv`) | 1983 | 0.553 |
| **v13 blend (`pairwise_v13.csv`, production)** | **2134** | -- |

**Noise floor: ~35 brkt pts.** v13 moves 2103-2137 on the stage-2 seed
list alone. Smaller deltas are not findings.

## Production pipeline

| Layer | Producer | Output (force-added) | Runtime |
|---|---|---|---|
| Stage 1 "v4" (XGB, 67 features) | `src/enhanced_model_v3.py` (yes, the v3 script makes v4) | `output/pairwise_v4.csv` | 3 h+ |
| Stage 2 v8 (seed-aware corrector) | `python -m src.train_stage2` | `output/pairwise_v8.csv` | ~10 s |
| Stage 2 ensemble | `python -m src.train_stage2_v10 --features v8 --hparams v8 --seeds $(seq -s, 42 71) --pairwise-out output/pairwise_v8_ens30.csv` | `output/pairwise_v8_ens30.csv` | ~20 s |
| v13 blend (toss-ups only) | `python -m src.score_v13_blend` | `output/pairwise_v13.csv` | seconds |

Stage-1 regen command (delete the old file first; the writer appends):
`MM_PAIRWISE_OUT=output/pairwise_v4.csv MM_SKIP_DEFAULT_LOSO=1 python -u src/enhanced_model_v3.py`.
There is no forward-prediction path for v13 yet, and most other
`src/*.py` scripts are one-off experiment drivers (TODO.md).

## Setup

- Env: `python -m venv .venv && .venv/Scripts/python -m pip install -r requirements-lock.txt -e .`
  Artifacts are byte-reproducible only inside the locked env. An
  intentional upgrade regenerates the lock and every canonical artifact
  in the same PR.
- Data: `tar -xzf data/training_data.tar.gz -C data/raw/` (Kaggle Mania
  bundle, supplemental Kaggle CSVs, Vegas lines through Season 2026).
  `data/cache/` is regenerable; fix the producer, never hand-edit it.

## Modeling rules

- **LOSO is the only evaluation split** for tournament games -- and that
  includes hyperparameter tuning and calibration: nothing fit for season
  S may see season S. Never shuffle k-fold over matchup rows: the two
  mirrored rows of one game must stay in the same fold. (`tuning.py` and
  `train.py` currently violate this -- TODO.md #1.)
- **No information from on or after the predicted game.** Any Vegas- or
  results-derived team feature must be computed from games strictly
  before it (`filter_vegas_to_pre_tournament`). This is the rule the
  2026-05-04 leak broke.
- **Symmetric matchup pairs** with feature differences, built by
  `src/models/matchup.py`. Extend it; don't rebuild pairs elsewhere.
- **Kaggle `TeamID` is the only join key.** External names (Vegas,
  KenPom, Barttorvik) are resolved to `TeamID` at the ingest boundary --
  `src/ingest/team_mapping.py` with `data/team_name_overrides.csv` is the
  intended single resolver. `Season` is the integer year the season ends.
- **Config through `load_config()`** (`src/config.py`); don't hardcode
  paths, seasons, or scoring weights in new code.
- **Stage-2 experiments compare against a same-env baseline** and must
  beat the noise floor across seeds, not on one seed.

## Tests

- `pytest` is the gate (~50 s). `pytest -m slow` adds full-dataset
  end-to-end tests; run it for ingest or feature changes.
- **Tests assert that code works, not what generated data contains.**
  Never read `output/` artifacts or hardcode a model or bracket score in
  a test. Use synthetic frames, or raw inputs when real bracket structure
  matters (`make_seeded_pairwise` in `tests/conftest.py`). Assert
  invariants: identities, symmetry, determinism, LOSO isolation,
  schema/row preservation.
- Ask before deleting or weakening a test, or replacing a canonical
  `output/` artifact.
- Model or feature changes: report the new bracket points and log loss
  against the scorecard above.

## Workflow

- Feature branch -> PR to `main`; never commit to `main` directly.
- **Never use `git worktree`.** Branch in the main repo. Worktrees plus
  Windows junctions wiped `data/` twice in 2026.
- Persist canonical outputs with `git add -f` (`output/` is gitignored)
  in a separate `data(...)` commit with the regen command and numbers.
- Model or methodology changes get a short dated spec in
  `docs/superpowers/specs/YYYY-MM-DD-name.md` and a findings note in
  `docs/notes/`. Small fixes don't need one.
- Renames: grep string literals too -- feature columns are referenced as
  strings across `feature_matrix*.py`, `matchup.py`, config keys and
  cached parquet columns; invalidate caches when a column changes.
- Large or destructive changes: state the plan first.

## ASCII only

Windows consoles use cp1252 and crash on non-ASCII `print()` output. All
files in this repo must be ASCII (use `--`, `->`, straight quotes).
Check: `python -c "open('FILE').read().encode('ascii')"`.
