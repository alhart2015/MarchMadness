# A spread for each game, learned from who won (#69 idea 6, 2026-12-16)

**Adopted as v9, withdrawn 2026-12-17**: the gain is not there for networks
trained on earlier seasons only (`2026-12-17-past-only-gate.md`).

The two regular-season networks turned an expected margin
into a win probability with one constant, the spread of final margins. They now
learn the scale per game, from who won. Held-out regular seasons: -0.0012 log
loss for the pair (se 0.0003), -0.0022 from day 100 on, on both seed pairs.

## What was tried (tuning on season fold 0)

- **Spread learned from margins**: right about margins, wrong about wins. Early
  in the season it widened to 12 points and made big favorites too uncertain
  (+0.0055 log loss in the first 20 days). Blowouts vary in size without being
  in doubt. Flat overall.
- **Spread learned from wins**: P(A wins) = Phi(margin / s), s from both teams'
  embeddings and the expected total, symmetric in the teams, fitted by the log
  loss of the result next to the score and line losses. -0.0022 on fold 0.
  Weights 3 and 10 on that loss were no better than 1.
- **March weights**: games count half as much 60 days before Selection Sunday,
  neutral-site games double.

## Gate (`run_march gate`)

Rule set in advance: 0.0003 and 2 se on both seed pairs, for the spread on all
games and for March weights on games from day 100 on. After tuning and before
the gate one more was added: the spread must not be worse from 2013 on, because
on fold 0 it helped 2003 and hurt 2021.

| Pair against v8's, seeds 42, 43 / 47, 48 | All games | Day >= 100 | Late, neutral | 2013 on |
|---|---|---|---|---|
| March weights | -0.0002 / -0.0002 | **-0.0004 / -0.0004** (0.0001) | -0.0010 / -0.0011 | -0.0002 / -0.0002 |
| **Spread from wins (v9)** | **-0.0012 / -0.0012** (0.0003) | -0.0022 / -0.0022 | -0.0040 / -0.0044 | -0.0006 / -0.0006 (0.0002) |
| Both | -0.0010 / -0.0010 | -0.0019 / -0.0020 | -0.0040 / -0.0043 | -0.0005 / -0.0004 |

March weights pass alone but add nothing to the spread, so they stay off.

## What the gain is

A control rescales v8's log odds, with a factor that may depend on the day and
on confidence, fitted on the other folds. It gets -0.00085: most of the gain is
that v8 was too cautious, its favorites winning 1 to 2 points more often than it
said. The learned spread beats that control by 0.0003 to 0.0004 (se 0.0001, better
in 17 / 18 of 20 seasons), which is the part that is about particular games.

Watch: from 2021 on the networks are now slightly too confident (favorites win
0.6 points less often than predicted, 0.8 late in the season; v8 was 0.2 and 0.8 to 1.0 the
other way). If the trend continues, recent seasons should count more in their
training.

## Tournaments (the v9 build): a check for harm

| LOSO, 23 seasons | v8 | v9 | Change (se) | Seasons better |
|---|---|---|---|---|
| Log loss, seeds 42-46 / 47-51 | 0.5407 / 0.5412 | 0.5404 / 0.5406 | -0.0004 / -0.0007 (0.0007) | 14 / 14 of 23 |
| Brackets | 2178 / 2163 | 2198 / 2172 | | |
| 2026 log loss | 0.4667 / 0.4684 | 0.4651 / 0.4671 | | |

Within noise. ECE 0.018 -> 0.022 / 0.021 -> 0.018. The 2022-2026 tournaments
alone got slightly worse (0.5466 -> 0.5475 / 0.5454 -> 0.5462), also within
noise but in line with the overconfidence noted above. Forward-only was not
run: the change uses no new information. On the 1,346 games with a closing
line, Vegas scores 0.5455 and v9 0.5460 / 0.5463 (difference se 0.003).
