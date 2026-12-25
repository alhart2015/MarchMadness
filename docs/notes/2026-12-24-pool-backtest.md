# Do the pool picks win real tournaments? (2026-12-24)

Issue #91. Every P(first) the pool tools print assumes the model's
probabilities are the truth. This replays all 23 LOSO seasons (2003-2026
without 2020) with the production searches and places each entry in the real
tournament. It is a check, not a gate.

    python -m src.experiments.pool_backtest     # about 4 min; --seasons for a few

## Method

- Entries come from `choose_brackets` and `choose_picks`, unchanged, on
  `output/pairwise_v8.csv`. "Safe" is the entry they are compared with: the
  chalk bracket, or the ten teams with the most expected points.
- Public picks exist for 2025 and 2026 only, so every season uses a stand-in:
  pick strength per round from seed, KenPom rank and AP rank, fitted on those
  two seasons, comparing only teams that can meet. Fitted on one season and
  tested on the other, it gives the most popular champion 27-28% of brackets
  (real: 31% and 28%). A second version, "top-heavy", sharpens the last two
  rounds (34-35%), to show how much a more lopsided crowd matters.
- Pick-10: 62 entrants and the 2026 payouts, opponents as in production.
- 2021 is included. VCU never played (no-contest) and is missing from the LOSO
  frame, so it gets the mean probabilities of the other 10 seeds.
- LOSO models also trained on later tournaments; a live forecast cannot.

## Real results, 23 seasons

P(first), means over seasons, standard errors in parentheses. "Claimed" is what
the simulations said.

| Public | Pool | 1/N | Safe, real | Pick, claimed | Pick, real | Gain claimed | Gain real |
|---|---|---|---|---|---|---|---|
| fitted | Bracket 25 | 0.040 | 0.108 (0.048) | 0.112 | 0.102 (0.035) | +0.031 | -0.006 (0.060) |
| fitted | Bracket 50 | 0.020 | 0.061 (0.039) | 0.066 | 0.057 (0.026) | +0.029 | -0.004 (0.050) |
| fitted | Bracket 100 | 0.010 | 0.037 (0.032) | 0.040 | 0.008 (0.007) | +0.023 | -0.030 (0.033) |
| fitted | Bracket 200 | 0.005 | 0.024 (0.023) | 0.025 | 0.000 (0.000) | +0.017 | -0.024 (0.023) |
| fitted | Pick-10 62 | 0.016 | 0.070 (0.041) | 0.055 | 0.102 (0.052) | +0.026 | +0.032 (0.070) |
| top-heavy | Bracket 25 | 0.040 | 0.103 (0.047) | 0.116 | 0.111 (0.040) | +0.042 | +0.009 (0.064) |
| top-heavy | Bracket 50 | 0.020 | 0.057 (0.038) | 0.071 | 0.063 (0.028) | +0.038 | +0.006 (0.050) |
| top-heavy | Bracket 100 | 0.010 | 0.034 (0.030) | 0.045 | 0.009 (0.008) | +0.029 | -0.025 (0.031) |
| top-heavy | Bracket 200 | 0.005 | 0.020 (0.020) | 0.028 | 0.000 (0.000) | +0.022 | -0.020 (0.020) |
| top-heavy | Pick-10 62 | 0.016 | 0.070 (0.041) | 0.059 | 0.075 (0.042) | +0.029 | +0.005 (0.060) |

- **Picks for pools of 25 and 50 won about as often as claimed**: 0.10-0.11
  against 0.11-0.12 at N=25, 0.06 against 0.07 at N=50. That is 2.5 to 3 times an
  average entrant's chance, but only 1.5 to 1.8 standard errors above it.
  Pick-10: 0.08-0.10 against a claimed 0.06 (average 0.016), 1.4 to 1.6.
- **The gain over the safe entry is not shown.** At N=25, 50 and pick-10 it is
  within half a standard error of zero. The claimed gains would take roughly
  80 to 670 seasons to confirm this way. The rows are not independent evidence:
  they share the same 23 tournaments.
- **Pools of 100 and 200 did worse than claimed**, and worse than chalk by about
  one standard error. At N=100 the claims add up to about one win in 23 seasons
  and the real results to 0.2. The N=200 brackets' champions won no title in 23 seasons,
  where the model expected 1.7: a 1 in 6 event if the model is right. With no
  wins, those rows' standard errors mean nothing.
- Pick-10 winnings: +$12 (se 26) or +$5 (se 23) an entry over the safe pick.

## Is the model as confident as it should be?

There are 1,448 games, so this is measured far better. Slope of the outcomes on
the model's log odds (1 = right, above 1 = too cautious), clustered by season;
then the same with the stand-in public's log odds beside it.

| Games | n | Slope | Model beside public | Public's weight |
|---|---|---|---|---|
| All | 1448 | 1.10 (0.08) | 0.84 (0.20) | 0.19 (0.12) |
| Rounds 1-2 | 1103 | 1.10 (0.06) | 0.90 (0.25) | 0.14 (0.16) |
| Rounds 3-6 | 345 | 1.09 (0.21) | 0.74 (0.29) | 0.30 (0.18) |

- The model is about right, if anything a little too cautious. A truth of x0.8
  is about 4 standard errors away over all games; x1.25 is 2. In the late
  rounds alone neither is excluded.
- Where the model and the public disagree, results side mostly with the model,
  but the public may know a little it does not: weight 0.19 over all games, 0.30
  in the late rounds that decide pools (1.5 and 1.7 standard errors). If real,
  the claimed gains, which come from disagreeing with the public, are somewhat
  too high. This public is seed and two rankings, not what people really picked.
- Not a reason to sharpen production: the slope is within 1.3 standard errors
  of 1, and the audit found x1.2 does not improve game log loss.

## What the claims are worth if the model is off, both ways

Mean claimed gain over the safe entry, 23 seasons:

| Public | Pool | Truth x0.8 | x1 | x1.25 |
|---|---|---|---|---|
| fitted | Bracket 25 | +0.037 | +0.031 | +0.019 |
| fitted | Bracket 50 | +0.032 | +0.029 | +0.020 |
| fitted | Bracket 100 | +0.024 | +0.023 | +0.016 |
| fitted | Bracket 200 | +0.017 | +0.017 | +0.014 |
| fitted | Pick-10 62 | +0.025 | +0.026 | +0.024 |
| top-heavy | Bracket 25 | +0.047 | +0.042 | +0.029 |
| top-heavy | Bracket 50 | +0.040 | +0.038 | +0.029 |
| top-heavy | Bracket 100 | +0.030 | +0.029 | +0.024 |
| top-heavy | Bracket 200 | +0.021 | +0.022 | +0.019 |
| top-heavy | Pick-10 62 | +0.026 | +0.029 | +0.029 |

The risk is a truth *more* confident than the model, which favors chalk; the
earlier notes showed only x0.8. The gain is smaller there for brackets but stays
positive at every size.

With the real public picks (v8's LOSO frame; replaces the tables in
`2026-12-17-pool-bracket.md`), P(first) of chalk -> the bracket for P(first):

| Season | Pool | Truth x0.8 | x1 | x1.25 |
|---|---|---|---|---|
| 2025 | 25 | 0.052 -> 0.096 | 0.070 -> 0.115 | 0.092 -> 0.133 |
| 2025 | 50 | 0.021 -> 0.052 | 0.031 -> 0.066 | 0.044 -> 0.079 |
| 2025 | 100 | 0.009 -> 0.030 | 0.014 -> 0.037 | 0.023 -> 0.046 |
| 2025 | 200 | 0.003 -> 0.019 | 0.007 -> 0.024 | 0.011 -> 0.026 |
| 2026 | 25 | 0.061 -> 0.087 | 0.085 -> 0.113 | 0.116 -> 0.140 |
| 2026 | 50 | 0.026 -> 0.047 | 0.040 -> 0.066 | 0.060 -> 0.088 |
| 2026 | 100 | 0.012 -> 0.025 | 0.020 -> 0.035 | 0.033 -> 0.048 |
| 2026 | 200 | 0.005 -> 0.021 | 0.009 -> 0.022 | 0.017 -> 0.020 |

The 2026 N=100 bracket published on 2026-12-20 lost to chalk at x1.25 (0.025
against 0.036). The one the search has chosen since #90 does not.

The gains at x1 are close to the stand-in's averages.

## Conclusion

Keep the searches as they are; nothing here is strong enough to change them.
For pools of 25 to 50 and pick-10 the picks did about as well as claimed. The
extra step from the safe entry to the one that maximizes P(first) rests on the
simulations: real tournaments neither confirm nor refute it, and the evidence
is weakest for pools of 100 or more, where the bracket needs an unlikely
champion.
