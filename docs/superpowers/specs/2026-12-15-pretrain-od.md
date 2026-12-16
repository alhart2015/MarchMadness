# Spec: offense/defense pretraining (2026-12-15)

Research model for #69 (ideas 1, 2, 5), since ported to production as a
member of v6 (`2026-12-15-v6-blend.md`). Results: `docs/notes/2026-12-15-pretrain-od.md`.

## Inputs: as-of-date ratings (`asof.py`)

One row per (Season, DayNum, TeamID) for every Division I team, from games,
closing lines and rankings strictly before DayNum. Day 134 is the
tournament view. Ridge regressions over team-game sides give opponent- and
site-adjusted offense and defense on six box-score stats, shrunk toward
0.6 x last regular season's rating; plus recent-form efficiency (21-day
half-life), tempo, a closing-line power rating, games, rest, and six
ranking systems (missing when over 21 days old). Corrupt closing lines are dropped (`plausible_lines`),
no line is used for two games, and which line a game gets never depends
on who won (`match_lines`).

## Model (`pretrain.py`)

Offense tower O and defense tower D per team:
A's points = mu + O(A) + D(B) + home x site + mix(A, B); B's by swapping
roles, so the margin is exactly antisymmetric. Loss: Gaussian NLL on
margin and on total points, plus one on the closing line against the
expected margin. P(win) = Phi(margin / sigma). Five seeds, averaged.

Training rows: regular-season games only, unweighted. No tournament game
is ever a training row.

## Evaluation (`run_pretrain.py`)

1. `gate`: held-out regular seasons. The setup is chosen here only.
2. `loso`: 23 tournaments; alone, blended with v5 at fixed weights 1/3
   and 1/2, and its offense/defense ratings as v5 inputs.
3. `forward`: each tournament from 2013, both models trained on seasons
   up to the target only.

Blend weights are fixed, never fit. 1/3 is the planned production weight:
equal parts XGB, margin MLP and this network.
