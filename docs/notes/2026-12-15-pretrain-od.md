# Offense/defense pretraining on every regular-season game (#69, #65)

**Verdict: PASS as a blend member, FAIL as v5 inputs.** A network trained
only on regular-season games ties v5 on tournament games it never trains
on, and blending the two beats v5 on both seed sets, by more in the
forward-only check. Ported to production the same day as v6
(`docs/superpowers/specs/2026-12-15-v6-blend.md`).

Spec: `docs/superpowers/specs/2026-12-15-pretrain-od.md`.
Code: `src/features/asof.py`, `src/models/pretrain.py`,
`src/experiments/run_pretrain.py`. Every number
below comes from `python -m src.experiments.run_pretrain {gate,loso,forward}`.

## What was built

- **As-of-date ratings** for every Division I team before every game day,
  2003-2026: ridge-adjusted offense and defense on efficiency, eFG%,
  turnovers, rebounding, free throws and three-point rate; recent-form
  efficiency; tempo; a power rating from closing lines; ranking snapshots
  (POM, SAG, MOR, WOL, DOL, COL). Only games, lines and rankings from
  strictly before the day enter, plus a prior from last regular season.
- **Network:** an offense tower and a defense tower per team.
  A's points = mu + O(A) + D(B) + home + small interaction. Trained on
  both scores (margin and total) and on the closing line as a second look
  at the expected margin. 124,529 games, 91,848 with a line. No tournament
  game is ever a training row, so under LOSO one network serves every
  holdout. Like v5, it does see other seasons' later regular seasons; the
  forward-only check removes that.

## Choosing the setup (regular seasons only)

Six folds of held-out seasons, two seeds. No tournament result was looked
at before the setup was fixed (512 hidden, 30 epochs, with the line).

| | LL, all games | LL, lined games |
|---|---|---|
| Linear on the same ratings | 0.5182 | 0.5262 |
| 128 hidden, 12 epochs, scores only, additive | 0.5154 | 0.5241 |
| 128 hidden, 12 epochs, scores only | 0.5153 | 0.5241 |
| 128 hidden, 12 epochs, scores + line | 0.5159 | 0.5232 |
| 256 hidden, 30 epochs, scores only | 0.5146 | 0.5236 |
| 256 hidden, 30 epochs, scores + line, additive | 0.5142 | 0.5225 |
| 256 hidden, 30 epochs, scores + line | 0.5139 | 0.5224 |
| **512 hidden, 30 epochs, scores + line** | **0.5138** | **0.5223** |
| 512 hidden, 60 epochs, dropout .3, scores only | 0.5182 | 0.5271 |
| 512 hidden, 60 epochs, dropout .3, scores + line | 0.5138 | 0.5224 |
| Closing line | -- | 0.5177 |

- Size has plateaued; more capacity or epochs buys nothing.
- The line target is worth ~0.0007 at 256 hidden, and the large scores-only
  net overfits without it.
- The offense-defense interaction adds nothing measurable over the purely
  additive form (0.5153 vs 0.5154; 0.5139 vs 0.5142), consistent with
  nn-loop idea 6.

## Tournament, LOSO (23 seasons, 1516 games; seeds 42-46 / 47-51)

| | LL | Acc | Brkt |
|---|---|---|---|
| v5 | 0.5431 / 0.5437 | 71.1% / 71.1% | 2067 / 2086 |
| Pretrained alone | 0.5444 / 0.5441 | 71.2% / 71.2% | 2161 / 2145 |
| **v5 + 1/3 pretrained** | **0.5410 / 0.5414** | 71.6% / 71.7% | 2184 / 2189 |
| v5 + 1/2 pretrained | 0.5409 / 0.5412 | 72.0% / 71.9% | 2179 / 2181 |
| v5 with its offense rating as input | 0.5430 / 0.5434 | 71.4% / 71.1% | 2121 / 2085 |
| v5 with its defense rating as input | 0.5435 / 0.5437 | 71.0% / 71.1% | 2073 / 2092 |
| v5 with both as inputs | 0.5435 / 0.5433 | 71.0% / 71.2% | 2081 / 2084 |

At 1/3 weight the paired per-game change is -0.0020 (se 0.0013) and
-0.0022 (se 0.0012), better in 15 of 23 seasons on both.

Neither half carries the signal as an input: v5 already has team
strength. This is the same result as the seven earlier team-feature adds.

## Tournament, forward only (2013-2026, 870 games)

Both models train on seasons up to the target only; v5 is re-tuned.

| | LL | Brkt | vs v5 (se) | Seasons better |
|---|---|---|---|---|
| v5 | 0.5510 / 0.5510 | 1141 / 1147 | -- | -- |
| Pretrained alone | 0.5463 / 0.5466 | 1198 / 1198 | -0.0047 / -0.0044 (0.0051) | 9 / 9 of 13 |
| **v5 + 1/3 pretrained** | **0.5470 / 0.5470** | 1174 / 1180 | -0.0041 / -0.0040 (0.0017) | 11 / 10 |
| v5 + 1/2 pretrained | 0.5459 / 0.5460 | 1188 / 1184 | -0.0052 / -0.0050 (0.0026) | 10 / 10 |

## Input cleanup

Two reviews of this work found faults in its inputs. All are fixed, and
every number here is from after the fixes.

- **Corrupt lines.** The raw files hold impossible values (2022
  Purdue-Iowa at -489) and flipped signs, the latter mostly at neutral
  sites in 2022. `plausible_lines` drops a line over 55, over 15 from the
  average computer line, or over 10 from it with the opposite sign.
  Smaller sign disagreements stay: outside those 2022 games such lines
  miss the result by 9.7 points on average, the computer line by 10.5.
  Zeros stay too: they are real pick'ems.
- **Borrowed lines.** 26 games in 2021 took the line of another game
  between the same teams, 10 of them from the next day, which leaked the
  future into the ratings. `match_lines` uses each line once.
- **Lines that depended on the winner.** Some neutral-site games are listed
  twice, once with each team at home, and a few listings contradict each
  other; the winner's was read first. They are now merged, or dropped when
  more than 3 points apart.
- **A stale ranking.** WOL stops on day 58 of 2024, so that tournament was
  predicted with a 76-day-old ranking. Over 21 days now counts as missing.

Lined games went from 91,986 to 91,848. The setup was chosen before the
fixes and still ranks first; no model's log loss moved by more than 0.0003.

v5 reads the same raw lines and still has the corrupt ones (#71), so the
v5 rows, and v5's share of each blend, include them. (Fixed later the same
day, neutral for v5: see `docs/history.md`.)

## Caveats

- The seed sets share the same games: they rule out seed luck, not luck
  in which games were played. Forward seasons overlap the LOSO ones too.
- Standard errors treat games as independent.
- Two blend weights were looked at. 1/3 is the recommendation because it
  is equal weight for XGB, the margin MLP and this network, not because it
  scored best (1/2 did).
- The network setup was chosen on regular seasons that include those after
  each forward target. That is selection on a handful of sizes with a flat
  optimum, not on tournament results.
- Bracket-point gains (about 100 in LOSO, 33 forward only) are around or
  inside the ~90 point noise floor.

## Next

Box-score heads (#69 idea 3) and the sequence model (idea 4), where better
inputs might break the plateau.
