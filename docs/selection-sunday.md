# Selection Sunday runbook (2027)

Everything from new data to entered picks. Written 2026-12-24 for issue #94.
Commands assume the repo root and `.venv/Scripts/python`.

## What is different in 2027

The field grows from 68 to 76 teams. The First Four (4 games) becomes the
Opening Round: 12 games, 24 teams, on Tuesday and Wednesday. The other 52
teams go straight to the round of 64. The 12 lowest-seeded automatic
qualifiers play each other, and so do the 12 lowest-seeded at-large teams;
projections put them on the 15-16 and 11-12 lines, but the NCAA has not
published a fixed list that we have seen. The code takes any number of
opening-round games from Kaggle's slots file; `--first-four` names all of them.

## Calendar

| When | What |
|---|---|
| February | Rehearsal (below) |
| Sun Mar 14 | Bracket announced, evening ET |
| Sun night - Mon | New data; forecast; provisional picks |
| Tue Mar 16 - Wed Mar 17 | Opening Round, 6 games a day |
| Wed night - Thu morning | Public picks; final picks; look them over; **enter** |
| Thu Mar 18 | First round starts, usually about noon ET. Check each pool's own deadline |

The forecast does not use Opening Round results, so it runs once, as soon as
the data is complete. Only the pool commands (about a minute each) wait for
Wednesday night.

## 1. Inputs

| Input | Source | Goes to | Available |
|---|---|---|---|
| Games, seeds, slots, rankings, coaches | Kaggle, March Machine Learning Mania 2027, Data tab (needs a login and accepting the rules) | new folder `data/raw/march-machine-learning-2027/` | Early version before March; the one with seeds after Selection Sunday (2026's copy here is from Tuesday, March 17) |
| KenPom / Barttorvik | Kaggle dataset `nishaanamin/march-madness-data`, `KenPom Barttorvik.csv` | `data/raw/kaggle/` | After Selection Sunday |
| Public picks | same dataset, `Public Picks.csv` | **a new name**: `data/raw/public_picks_2027.csv` | In 2026, about 2 a.m. ET on Thursday |
| Vegas lines | `https://www.thepredictiontracker.com/ncaabb26.csv` (26 = the 2026-27 season) | `data/raw/vegas_lines/` | Daily |
| Player box scores | downloaded by the command below | `data/player_games.parquet` | Daily |

Do not replace `data/raw/kaggle/Public Picks.csv`: the source keeps only the
current season, and the stand-in public is fitted on 2025 and 2026.

## 2. Roll over to the new season (once, when the 2027 bundle first appears)

In `config.yaml`:

- `data.mania_dir`: the new folder.
- `seasons.predict_season: 2027`.
- `data.tourney_results_extra`: empty the list if the bundle has 2026's
  results (loading stops and says so if it does).
- `pools`: this year's entrants and payouts.

Team names: an unknown name stops the run and lists the closest matches. Add a
verified row to `data/team_name_overrides.csv`; a new Division I team also
needs its ESPN id in `data/espn_team_ids.csv`. Known already: **West Florida**
(ESPN id 2697) has a full 2026-27 schedule and is not in the 2026 bundle. It
should resolve once the 2027 bundle lists it; do not give it a blank override.

    python -m src.ingest.espn_players --refresh
    python -m pytest

## 3. Forecast (Sunday night or Monday, about 6 minutes)

Refresh every input of step 1 except public picks, then:

    python -m src.ingest.espn_players --refresh
    python -m src.predict_season

It stops if a source is missing, ends before Selection Sunday, or left features
empty, and names the problem. Fix the file. `--allow NAME` accepts a problem;
use it only for one you understand, since the model fills the gap with typical
values.

Check: the printed top teams look like the consensus, and
`output/forecast_2027/manifest.json` has no `input_problems`.

## 4. Provisional picks (any time before Wednesday night)

    python -m src.pool.run_bracket --provisional
    python -m src.pool.run_pick10 --provisional

The model's favorite stands in for each Opening Round game without a winner, and
a stand-in for missing public picks. Output goes to
`output/pool_2027_provisional/`. **Do not enter these**: they show the likely
champion and give time to spot something odd.

## 5. Public picks (Wednesday)

Best first:

1. The dataset's `Public Picks.csv`, once it has 2027 rows.
2. ESPN by hand. ESPN Tournament Challenge shows the share of brackets picking
   each team in each round (its page has moved between years; look for "People's
   Bracket" or "Who Picked Whom"). Make a form and fill it in:

       python -m src.pool.public_template     # writes data/raw/public_picks_2027.csv

   64 rows of six percentages, by region, first-round opponents together. An Opening Round pair has one
   row; enter what ESPN shows for the pair. The pool commands stop and name the
   teams if a game's shares do not sum to about 100%, a team gains share from one
   round to the next, or a 13 seed or worse is picked over its first opponent.
   Read any WARNING lines. A swap of two evenly matched teams is not caught. Claude can fill it in from the page's pasted text or
   screenshots.
3. `--public-picks stand-in`. The last resort. In tests on 2025 and 2026 it never
   did worse than chalk, but kept anywhere from a quarter to nearly all of the
   edge.

## 6. Final picks (Wednesday night, after the last Opening Round game)

    python -m src.pool.run_bracket --public-picks data/raw/public_picks_2027.csv --first-four "WINNER,WINNER,..."
    python -m src.pool.run_pick10  --public-picks data/raw/public_picks_2027.csv --first-four "WINNER,WINNER,..."

Name all 12 winners, by name or TeamID. No `--provisional`: without it, a
missing winner or missing public picks stops the run. Every pick is in
`output/pool_2027/`; `run_pick10` ends with the line to `ENTER`.

## 7. Look before entering

The model knows nothing after Selection Sunday, and only sees an injury once the
player has missed games.

- `run_bracket` prints title odds, model next to public. Compare the model's top
  eight with a sportsbook's title odds. If one is about double the
  market's, find out why before trusting a champion pick.
- Search the news for the chosen champion and Final Four, and the 10 pick-10
  teams: an injury or suspension since Selection Sunday.
- If a key team is hurt, the tool cannot price it. Take the best bracket
  for another goal or size whose champion is healthy.
- Bracket pools of 100 or more: the gain over chalk did not show up in 23 past
  tournaments (`docs/notes/2026-12-24-pool-backtest.md`).
- After typing the entry in, compare all 63 picks with the CSV.

## Rehearsal (February)

Run steps 1 to 3 with whatever the 2027 bundle holds by then, to find new
team names and changed file formats early. Before Selection Sunday there are no
2027 seeds, so the forecast itself can only be rehearsed on 2026. It warns about
`massey_SAG`: Sagarin's rankings are missing since 2024. By 2027 the check, which
looks at the last five seasons, takes that as normal.

    python -m src.predict_season --season 2026 --out-dir output/rehearsal
    python -m src.pool.run_bracket --season 2026 --pairwise output/rehearsal/pairwise.csv --out-dir output/rehearsal/pool
    python -m src.pool.run_pick10 --season 2026 --pairwise output/rehearsal/pairwise.csv --out-dir output/rehearsal/pool

Rehearsed 2026-12-24 on a scratch copy of 2026 made to look like Selection
Sunday 2027 (8 invented teams for a field of 76, no results, no public picks):

| Step | Time | Result |
|---|---|---|
| Forecast | 6 min | Stopped until the invented teams' missing KenPom rows were accepted, as it should |
| Provisional picks, stand-in public | 25 s each | Both drivers ran; output marked provisional |
| Final picks, typed form, 12 winners by name | 25 s each | Both drivers ran |
| One wrong percentage; 11 winners missing | -- | Both stopped, naming the teams |

The live 2026-27 feeds also read correctly: Prediction Tracker's lines and ESPN's
box scores, both through December 23. Not rehearsed: the 2027 Kaggle bundle,
which does not exist yet, and copying ESPN's page.
