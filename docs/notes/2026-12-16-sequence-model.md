# Game-sequence network (#69 idea 4)

**Verdict: ADOPTED as v7.** Averaging v6's network half and half with one
that reads a team's games one by one improves held-out regular-season log
loss by about 0.001, at more than 4 standard errors. Alone, the new network
gains 0.0006 to 0.0008, and only the version that also sees the team's
ratings clears the gate. Inside the blend the average is worth 0.0000 to
0.0003 on tournaments: small, in the expected direction, and within noise.

Code: `src/models/sequence.py`; driver `python -m src.experiments.run_sequence
{tune,gate,loso,forward}`. Spec: `docs/superpowers/specs/2026-12-16-v7-blend.md`.

## What was tried

Each past game of a team that season is one token: both sides' box-score
stats, pace, result, site, closing line, how long ago it was, and the
opponent's ratings as of the day being predicted. A small transformer (2
layers, width 64) turns them into a vector for v6's offense and defense
towers. Same 124,529 games, targets and losses as v6's network, 20 epochs.

- "Games + ratings": the vector beside the team's own as-of-date ratings.
- "Games only": instead of them. Last season's ratings, rest and games played
  stay, and opponents are still described by their ratings.

Only games from days strictly before the predicted one enter. A test changed
every score, box score and line from one day on: no prediction up to and
including that day moved.

## Regular-season gate: PASS

Rule, set before any run: beat v6's network by 0.0003 log loss and 2 standard
errors (across seasons) on both seed pairs. Setups were tuned on one of the
six season folds (a wider network was dropped there) and judged on the other five (20 seasons). v6's network:
0.51237 / 0.51239 there. Change in log loss:

| Setup | Seeds 42-43 (se) | Seeds 47-48 (se) | Day >= 100 |
|---|---|---|---|
| Games + ratings | -0.00080 (0.00021) | -0.00074 (0.00022) | -0.00004 / -0.00005 |
| ... half with v6's network | -0.00074 (0.00013) | -0.00071 (0.00013) | -0.00011 / -0.00012 |
| Games + ratings, dropout 0.3 | -0.00022 (0.00020) | -0.00025 (0.00018) | +0.00063 / +0.00058 |
| ... half with v6's network | -0.00040 (0.00011) | -0.00042 (0.00010) | +0.00022 / +0.00020 |
| Games only | -0.00064 (0.00040) | -0.00071 (0.00043) | -0.00054 / -0.00065 |
| **... half with v6's network** | **-0.00103 (0.00023)** | **-0.00105 (0.00025)** | -0.00058 / -0.00063 |
| Games + ratings, order hidden | -0.00051 (0.00022) | -0.00053 (0.00023) | +0.00020 / +0.00018 |
| ... half with v6's network | -0.00059 (0.00013) | -0.00060 (0.00014) | +0.00002 / +0.00001 |
| v6's network, four seeds | -0.00001 (0.00002) | -0.00001 (0.00003) | +0.00002 / -0.00003 |

Averaging alone (four seeds) explains none of it. Hiding the order keeps
about two thirds of the gain of "games + ratings".

## Tournaments: no harm, gain too small to resolve

The primary candidate was committed before the first tournament run: "games
only", averaged half and half (in logits) with v6's network, in that
network's one-third slot of v6. "Games + ratings" in the same arrangement was
secondary. Change in log loss against v6, seed sets A (42-46) / B (47-51):

| | LOSO, 1516 games (se) | Forward only 2013-2026, 870 games (se) |
|---|---|---|
| v6 log loss | 0.5412 / 0.5416 | 0.5472 / 0.5471 |
| **Primary: games only in the blend** | **-0.0003 / -0.0001 (0.0002)** | **-0.0001 / -0.0000 (0.0003)** |
| Games + ratings in the blend | -0.0001 / -0.0002 (0.0001) | -0.0000 / -0.0001 (0.0001) |
| Games only, alone | +0.0008 / +0.0010 (0.0023) | -0.0014 / -0.0011 (0.0034 / 0.0033) |
| Games + ratings, alone | +0.0015 / +0.0006 (0.0023 / 0.0022) | -0.0017 / -0.0018 (0.0032) |

Bracket points for the primary: LOSO 2156 -> 2170 / 2169 -> 2131, forward
1142 -> 1151 / 1138 -> 1140. All inside the 90-point noise floor, as are the
single networks' totals.

## Reading

- The sizes agree: a gain of 0.0006 to 0.0010 in a member holding a third of
  the blend should be worth roughly 0.0002 to 0.0003. 1,516 tournament games
  cannot resolve that, so the evidence for adopting is the regular-season
  gate, with tournaments only a check for harm. Season counts there (13 and
  11 of 23 better) are a coin flip.
- Adoption rule (user, 2026-12-16): any improvement that clears noise goes
  in, however small, unless it has an extreme cost such as training time.
- Either sequence network alone is about level with all of v6 on tournaments
  (within one standard error every time).
- Not tested: a larger weight for the sequence network. Choosing one after
  seeing these results would be tuning on the tournaments.
- Box-score targets (idea 3) failed on held-out regular seasons and were
  never scored on tournaments. Player data (#51) is the remaining idea that
  brings new information instead of rereading the same games.
