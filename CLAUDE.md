# CLAUDE.md

NCAA men's tournament prediction: pairwise win probabilities -> bracket
picks for **bracket pools (the primary goal)**; Kaggle March Machine
Learning Mania submissions are secondary. Open work is tracked in
GitHub issues (`gh issue list`; labels `blocking-2027`, `engineering`,
`research`, `priority:high`) -- not in a markdown file. The full record
of what has been tried (and why it failed) is `docs/history.md` -- read
the relevant part before proposing an experiment. Verdicts there from
before 2026-12-14 were judged on one stage-1 frame by bracket points;
re-judge borderline ones by multi-seed log loss before relying on them.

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

Honest baselines (locked env; v4 and Vegas over 22 seasons 2003-2025
excl. 2020, v5 to v9 over 23 with 2026 -- on the 22 alone v8 is 0.5443,
2047 pts. v8 was rebuilt 2026-12-22 with 2026's missing Massey systems (#87);
before that, like the v5-v7 and v9 rows, it was 0.5407, 2178 pts, and on seeds
47-51 0.5412, 2163 pts, ECE 0.021):

| Frame | Bracket pts | Tourney log loss | ECE |
|---|---|---|---|
| Vegas closing lines | -- | 0.545 | 0.029 |
| Stage 1 "v4" (XGB alone; retired 2026-12-15) | 1931 | 0.5545 (acc 70.8%) | 0.024 |
| Stage 1 "v5" (XGB + margin MLP; 23 seasons) | 2091 | 0.5432 (acc 71.1%) | 0.023 |
| Stage 1 "v6" (v5 + pretrained network; 23 seasons) | 2156 | 0.5412 (acc 71.3%) | 0.020 |
| Stage 1 "v7" (v6 + game-sequence network; 23 seasons) | 2170 | 0.5409 (acc 71.4%) | 0.020 |
| **Stage 1 "v8" (`pairwise_v8.csv`, v7 + player rosters, production, 23 seasons)** | **2150** | **0.5408** (acc 71.6%) | 0.012 |
| Stage 1 "v9" (v8 + a spread per game; withdrawn 2026-12-17, no gain past-only) | 2198 | 0.5404 (acc 71.7%) | 0.022 |

**Noise floor: ~90 brkt pts.** Changing only stage 1's random seed moved
v4 bracket points 1915-2008. Bracket-point deltas inside that are not findings -- average over seeds,
and prefer log loss (stable to ~0.001) for model selection.

**Stage 2 and v13 are retired** (2026-12-14). v13's +179 was a property
of one stage-1 frame and averaged -24 on retrained ones; v8 no longer
improves log loss. See `docs/notes/2026-12-14-loso-tuning-calibration-leak.md`.
Their code, and every closed experiment driver, was deleted 2026-12-14;
`docs/history.md` records them and git history has the code.

## Production pipeline

Production is stage 1 alone ("v8", 2026-12-16; v9 withdrawn 2026-12-17): a fixed logit blend of four
members, five seeds each. The first two (v5), a third each, are XGB (per-holdout Optuna tuning on the v4 rows, slope-only Platt on
tournament rows) and an antisymmetric MLP trained on point margin, over 67 team-season feature diffs. Training rows:
tournament games plus every regular-season game between seeded teams --
the target season's own included, up to Selection Sunday -- weighted by
kind (1 / 0.25) and recency (exp(-|season - target| / 10)).
The last two, a sixth each, train on all 124,529 regular-season games: an
offense/defense network on as-of-date ratings of every Division I team, and
a transformer that reads each team's earlier games that season, both also
given who is on each team (`src/features/roster.py`). They never
train on a tournament game, so one pair serves every LOSO holdout; a
forecast of S trains them on seasons through S only.
Specs: `docs/superpowers/specs/2026-12-15-{v5-blend,pretrain-od,v6-blend}.md`,
`2026-12-16-{v7-blend,v8-rosters}.md`, `2026-12-17-past-only-gate.md`.

| Module | Role |
|---|---|
| `src/ingest/raw.py`, `src/ingest/team_mapping.py` | Load raw data; resolve KenPom/Vegas names to `TeamID` |
| `src/ingest/vegas_lines.py` | Match closing lines to real games, dropping corrupt ones; scores and dates never come from the Vegas files |
| `src/features/stage1.py` | `build_stage1_features()` -> `FeatureSet` (matrix, 67 feature cols, games, top-80 sets) |
| `src/features/{team_season,vegas,late_season,coach,...}.py` | The feature computations |
| `src/models/loso.py` | `training_rows` (the row policy), `fit_on_seasons`, `run_loso(features, model)`: model-agnostic LOSO |
| `src/models/stage1.py` | `production_model()`, `Stage1XGB`, `Stage1Blend`, and the model interface |
| `src/models/mlp.py` | `MarginMLP` (torch; GPU when available) |
| `src/features/asof.py` | Ratings of every Division I team before every game day |
| `src/ingest/espn_players.py` | Player box scores -> `data/player_games.parquet`; training raises if it is out of date |
| `src/ingest/freshness.py` | Stops a live forecast when a source is missing or stale, or a feature came out empty for the field |
| `src/manifest.py` | `manifest.json` beside each forecast (model version, commit, data dates); the pool drivers check it |
| `src/features/roster.py` | Who is on each team before every game day: returners, transfers, missing regulars |
| `src/models/pretrain.py` | The offense/defense network |
| `src/models/sequence.py` | The game-sequence network; `pretrained_members()` trains both networks and makes them blend members |
| `src/score_chalk_brackets.py` | The bracket-points metric |

A new model class is a `fit(rows: TrainingRows, holdout)` object passed
to `run_loso`; it sees exactly the production features, rows and weights.
`X` in `predict_proba` is indexed by (season, team_a, team_b) for models
that rate teams themselves.

| Output (force-added) | Producer | Runtime |
|---|---|---|
| `output/pairwise_v8.csv` (LOSO frame) | `python -m src.build_stage1_pairwise` | ~10 min (holdouts in parallel, MLP on the GPU) |
| `output/v8_loso_params_by_season.json` (per-holdout tuned XGB params, for leak-free fast reruns: `python -m src.ablate_stage1`) | same run | -- |

Forecast: `python -m src.predict_season [--season S]` (default
`seasons.predict_season`) trains on tournaments strictly before S (plus
regular seasons through S's), through
the same `fit_on_seasons` as LOSO, and writes `output/forecast_S/`
(pairwise, chalk bracket, Monte Carlo advancement). It needs S's seeds
(Selection Sunday). `--season 2025` is a backtest and prints its own
metrics. Other entry points: `ablate_stage1` (feature ablations) and
`src.experiments.gate` (the gate for network changes) and
`src.experiments.{run_pretrain,run_sequence,run_rosters,run_march,run_recent}` (closed
experiments, each against the version before it). Pool picks: `python -m src.pool.run_bracket` (`src/pool/`, #45; reads `output/forecast_S/`, writes every pick to `output/pool_S/`;
`docs/notes/2026-12-17-pool-bracket.md`); the pick-10 pool: `python -m src.pool.run_pick10`
(pool size and payouts from `pools.pick10` in `config.yaml`; `docs/notes/2026-12-17-pool-pick10.md`, `2026-12-24-pick10-real-entries.md`);
how both search: `docs/notes/2026-12-22-pool-search.md`. `--provisional` runs either before the opening round
or the public picks are in; `src/pool/standin.py` is the stand-in public, `src/pool/public_template.py` a form for typing real shares.
Website export (every matchup's odds, margin and reasons as one JSON file, `output/site_S/`): `python -m src.export_site`;
`src/explain.py` splits a prediction into factors.
Whether the picks win real tournaments: `python -m src.experiments.pool_backtest` (a check, not a gate;
`docs/notes/2026-12-24-pool-backtest.md`).

## Setup

- Env: `python -m venv .venv && .venv/Scripts/python -m pip install -r requirements-lock.txt -e .`
  The lock includes PyTorch 2.14.1+cu130 (from the PyTorch index it names)
  for the RTX 5090; the production MLP trains on it (CPU fallback gives
  different, non-canonical numbers).
  Artifacts are byte-reproducible only inside the locked env. An
  intentional upgrade regenerates the lock and every canonical artifact
  in the same PR.
- Data: `tar -xzf data/training_data.tar.gz -C data/raw/` (Kaggle Mania
  bundle, supplemental Kaggle CSVs, Vegas lines through Season 2026).
  `config.yaml` says where each input lives and which season is predicted;
  a season rollover is a data drop plus a config edit. **Selection Sunday runbook: `docs/selection-sunday.md`**
  (inputs, dates, commands, provisional picks, checks; 2027 has 76 teams and 12 opening-round games).

## Modeling rules

- **LOSO is the only evaluation split** for tournament games -- and that
  includes hyperparameter tuning and calibration: nothing fit for season
  S may see S's tournament, or anything after S's Selection Sunday
  (S's own regular season is fair game: a forecast has it). Tuning rows
  exclude S entirely. Never shuffle k-fold over matchup rows: the two
  mirrored rows of one game must stay in the same fold. Pass Season as
  `groups` to `train_model` / `tune_hyperparameters`.
- **No information from on or after the predicted game.** Any Vegas- or
  results-derived team feature must be computed from games strictly
  before it (`filter_vegas_to_pre_tournament`). This is the rule the
  2026-05-04 leak broke. For tournament games picks lock after the
  First Four (user, 2026-12-28): First Four results, and odds posted by then, may be
  used; nothing from after the first round-of-64 tip-off, so no closing lines from
  the round of 64 on. A model's training rows still stop at Selection Sunday.
- **Symmetric matchup pairs** with feature differences, built by
  `src/models/matchup.py`. Extend it; don't rebuild pairs elsewhere.
- **Kaggle `TeamID` is the only join key.** External names (Vegas,
  KenPom, Barttorvik) are resolved to `TeamID` at the ingest boundary --
  `TeamResolver` in `src/ingest/team_mapping.py` is the single resolver.
  It never fuzzy-matches: an unknown name raises, and the fix is a verified
  row in `data/team_name_overrides.csv` (blank TeamID = not Division I).
  `Season` is the integer year the season ends.
- **Config through `src/config.py`** (`data_path`, `first_season`,
  `predict_season`, `round_scoring`, `pool_config`); never hardcode data paths, seasons,
  or scoring weights. Model hyperparameters belong in code, not config.
- **Experiments compare against a same-env baseline** and must beat the
  noise floor across seeds, not on one seed or one stage-1 frame.
- **Adopt any gain that clears noise, however small** (user, 2026-12-16).
  Effects too small for tournament games to show are judged on held-out
  regular seasons, **past-only** (`src.experiments.gate`, user 2026-12-17):
  each season from 2013 predicted by networks trained on earlier seasons only;
  0.0003 log loss and 2 standard errors, and no worse on average from 2021
  on (the portal/NIL era), on both seed pairs, set in advance;
  tournaments a check for harm. Folds that also train on later seasons are not
  a gate: v9 passed them and failed this (`docs/notes/2026-12-17-past-only-gate.md`).
  Raise extreme costs, such as training time, with the user.
- **Order of work for a model change** (user, 2026-12-16): gate; open the PR
  and code-review it; only then the final build, once. LOSO from that build is
  the routine tournament check. The past-only gate already covers what a
  forward-only tournament run would; run one only for a change to the
  tournament-trained members that could leak future information. Train one thing at a time on the GPU, and compare
  through `src.experiments.saved.held_out`, which reuses predictions already
  made with the same data, code, settings, seeds and folds.

## Tests

- `pytest` is the gate (~10 s). `pytest -m slow` adds full-dataset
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
tracked text files outside `output/` and `data/` must be ASCII (use `--`,
`->`, straight quotes); `tests/test_ascii.py` enforces it.
