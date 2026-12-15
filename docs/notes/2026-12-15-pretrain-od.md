# Offense/defense pretraining on every regular-season game (#69, #65)

**Verdict: PASS as a blend member, FAIL as v5 inputs.** A network trained
only on regular-season games ties v5 on tournament games it never trains
on, and blending the two beats v5 on both seed sets, by more in the
forward-only check. Production is unchanged; the port is a separate step.

Spec: `docs/superpowers/specs/2026-12-15-pretrain-od.md`.
Code: `src/experiments/{asof,pretrain,run_pretrain}.py`. Every number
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
  at the expected margin. 124,529 games, 91,897 with a line. No tournament
  game is ever a training row, so under LOSO one network serves every
  holdout. Like v5, it does see other seasons' later regular seasons; the
  forward-only check removes that.

## Choosing the setup (regular seasons only)

Six folds of held-out seasons, two seeds. No tournament result was looked
at before the setup was fixed (512 hidden, 30 epochs, with the line).

| | LL, all games | LL, lined games |
|---|---|---|
| Linear on the same ratings | 0.5182 | 0.5262 |
| 128 hidden, 12 epochs, scores only, additive | 0.5153 | 0.5241 |
| 128 hidden, 12 epochs, scores only | 0.5153 | 0.5241 |
| 128 hidden, 12 epochs, scores + line | 0.5159 | 0.5233 |
| 256 hidden, 30 epochs, scores only | 0.5146 | 0.5236 |
| 256 hidden, 30 epochs, scores + line, additive | 0.5142 | 0.5226 |
| 256 hidden, 30 epochs, scores + line | 0.5140 | 0.5225 |
| **512 hidden, 30 epochs, scores + line** | **0.5138** | **0.5224** |
| 512 hidden, 60 epochs, dropout .3, scores only | 0.5182 | 0.5270 |
| 512 hidden, 60 epochs, dropout .3, scores + line | 0.5138 | 0.5224 |
| Closing line | -- | 0.5179 |

- Size has plateaued; more capacity or epochs buys nothing.
- The line target is worth ~0.0006 at 256 hidden, and the large scores-only
  net overfits without it.
- The offense-defense interaction adds nothing measurable over the purely
  additive form (0.5153 vs 0.5153; 0.5140 vs 0.5142), consistent with
  nn-loop idea 6.

## Tournament, LOSO (23 seasons, 1516 games; seeds 42-46 / 47-51)

| | LL | Acc | Brkt |
|---|---|---|---|
| v5 | 0.5431 / 0.5437 | 71.1% / 71.1% | 2067 / 2086 |
| Pretrained alone | 0.5444 / 0.5442 | 71.2% / 71.3% | 2145 / 2146 |
| **v5 + 1/3 pretrained** | **0.5410 / 0.5415** | 71.8% / 71.7% | 2153 / 2157 |
| v5 + 1/2 pretrained | 0.5409 / 0.5412 | 72.0% / 71.8% | 2179 / 2182 |
| v5 with its offense rating as input | 0.5430 / 0.5434 | 71.3% / 71.1% | 2089 / 2085 |
| v5 with its defense rating as input | 0.5434 / 0.5437 | 71.0% / 71.0% | 2073 / 2092 |
| v5 with both as inputs | 0.5435 / 0.5434 | 71.0% / 71.2% | 2081 / 2084 |

At 1/3 weight the paired per-game change is -0.0020 (se 0.0013) and
-0.0022 (se 0.0012), better in 15 of 23 seasons on both.

Neither half carries the signal as an input: v5 already has team
strength. This is the same result as the seven earlier team-feature adds.

## Tournament, forward only (2013-2026, 870 games)

Both models train on seasons up to the target only; v5 is re-tuned.

| | LL | Brkt | vs v5 (se) | Seasons better |
|---|---|---|---|---|
| v5 | 0.5510 / 0.5510 | 1141 / 1147 | -- | -- |
| Pretrained alone | 0.5464 / 0.5467 | 1198 / 1198 | -0.0047 / -0.0043 (0.0051) | 9 / 9 of 13 |
| **v5 + 1/3 pretrained** | **0.5470 / 0.5471** | 1174 / 1180 | -0.0040 / -0.0039 (0.0017) | 11 / 10 |
| v5 + 1/2 pretrained | 0.5459 / 0.5460 | 1192 / 1184 | -0.0052 / -0.0050 (0.0026) | 10 / 10 |

## Closing-line cleanup

Review of the first version found two faults in its lines. The raw files
hold impossible values (2022 Purdue-Iowa at -489), flipped signs and
zeros; and 26 games in 2021 took the line of another game between the same
teams, 10 of them from the next day, which leaked the future into the
ratings. `plausible_lines` and `match_lines` fix both: 89 lines fewer, 4
changed. Every number here is from after the fix. The setup was chosen
before it and still ranks first; no log loss for a model moved by more
than 0.0002.

v5 reads the same raw lines and still has the corrupt ones (#71), so the
v5 rows, and v5's share of each blend, include them.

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
- Bracket-point gains are near or inside the ~90 point noise floor.

## Next

Fix v5's lines (#71), port as v6 (equal thirds), then box-score heads (#69 idea 3) and the
sequence model (idea 4), where better inputs might break the plateau.
