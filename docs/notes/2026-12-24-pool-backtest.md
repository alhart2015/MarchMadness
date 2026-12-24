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
  two seasons. It gives the most popular champion about 21% of brackets; the
  real public gave 28-31%. A second version, "top-heavy", sharpens the last two
  rounds to make up for that.
- Pick-10: 62 entrants and the 2026 payouts, opponents as in production.
- 2021 is included. VCU never played (no-contest) and is missing from the LOSO
  frame, so it gets the mean probabilities of the other 10 seeds.
- LOSO models also trained on later tournaments; a live forecast cannot.

## Real results, 23 seasons

P(first), means over seasons, standard errors in parentheses. "Claimed" is what
the simulations said.

| Public | Pool | 1/N | Safe, real | Pick, claimed | Pick, real | Gain claimed | Gain real |
|---|---|---|---|---|---|---|---|
| fitted | Bracket 25 | 0.040 | 0.149 (0.054) | 0.130 | 0.238 (0.060) | +0.016 | +0.089 (0.060) |
| fitted | Bracket 50 | 0.020 | 0.085 (0.046) | 0.077 | 0.104 (0.045) | +0.018 | +0.020 (0.058) |
| fitted | Bracket 100 | 0.010 | 0.053 (0.038) | 0.046 | 0.046 (0.035) | +0.016 | -0.006 (0.054) |
| fitted | Bracket 200 | 0.005 | 0.034 (0.030) | 0.028 | 0.001 (0.001) | +0.013 | -0.032 (0.030) |
| fitted | Pick-10 62 | 0.016 | 0.083 (0.046) | 0.055 | 0.104 (0.053) | +0.019 | +0.022 (0.070) |
| top-heavy | Bracket 25 | 0.040 | 0.139 (0.052) | 0.129 | 0.194 (0.054) | +0.025 | +0.055 (0.060) |
| top-heavy | Bracket 50 | 0.020 | 0.079 (0.044) | 0.077 | 0.066 (0.030) | +0.025 | -0.013 (0.049) |
| top-heavy | Bracket 100 | 0.010 | 0.049 (0.036) | 0.048 | 0.019 (0.015) | +0.022 | -0.030 (0.040) |
| top-heavy | Bracket 200 | 0.005 | 0.031 (0.028) | 0.030 | 0.040 (0.028) | +0.018 | +0.009 (0.041) |
| top-heavy | Pick-10 62 | 0.016 | 0.082 (0.046) | 0.057 | 0.127 (0.063) | +0.021 | +0.045 (0.076) |

- **The entries beat an average entrant in a pool of 25**: 0.19-0.24 against
  0.04, about 3 standard errors. Pick-10 points the same way (0.10-0.13 against
  0.016) at under 2. The stand-in public is not a real pool, so the size of the
  advantage is uncertain.
- **The gain over the safe entry is not shown, either way.** No row is as much
  as 2 standard errors from zero, and the signs are mixed. The claimed gains
  would take roughly 300 to 1,300 seasons to confirm this way. The rows are not
  independent evidence: they share the same 23 tournaments.
- Large pools say least: a few seasons decide each mean, and the standard error
  of a mean built on no wins (Bracket 200, fitted) means nothing.
- Pick-10 winnings: +$4 (se 26) or +$11 (se 27) an entry over the safe pick.

## Is the model as confident as it should be?

There are 1,448 games, so this is measured far better. Slope of the outcomes on
the model's log odds (1 = right, above 1 = too cautious), clustered by season;
then the same with the stand-in public's log odds beside it.

| Games | n | Slope | Model beside public | Public's weight |
|---|---|---|---|---|
| All | 1448 | 1.10 (0.08) | 1.05 (0.18) | 0.04 (0.13) |
| Rounds 1-2 | 1103 | 1.10 (0.06) | 1.16 (0.20) | -0.05 (0.15) |
| Rounds 3-6 | 345 | 1.09 (0.21) | 0.76 (0.32) | 0.30 (0.20) |

- The model is about right, if anything a little too cautious. A truth of x0.8
  is about 4 standard errors away over all games; x1.25 is 2. In the late
  rounds alone neither is excluded.
- Where the model and the public disagree, results side with the model: the
  public's odds earn no weight over all games. The late rounds, which decide
  pools, hint at some (1.5 standard errors). This public is seed and two
  rankings, not what people really picked.
- Not a reason to sharpen production: the slope is within 1.3 standard errors
  of 1, and the audit found x1.2 does not improve game log loss.

## What the claims are worth if the model is off, both ways

Mean claimed gain over the safe entry, 23 seasons:

| Public | Pool | Truth x0.8 | x1 | x1.25 |
|---|---|---|---|---|
| fitted | Bracket 25 | +0.022 | +0.016 | +0.005 |
| fitted | Bracket 50 | +0.020 | +0.018 | +0.012 |
| fitted | Bracket 100 | +0.017 | +0.016 | +0.012 |
| fitted | Bracket 200 | +0.013 | +0.013 | +0.010 |
| fitted | Pick-10 62 | +0.021 | +0.019 | +0.015 |
| top-heavy | Bracket 25 | +0.031 | +0.025 | +0.013 |
| top-heavy | Bracket 50 | +0.028 | +0.025 | +0.017 |
| top-heavy | Bracket 100 | +0.023 | +0.022 | +0.017 |
| top-heavy | Bracket 200 | +0.017 | +0.018 | +0.014 |
| top-heavy | Pick-10 62 | +0.022 | +0.021 | +0.018 |

The risk is a truth *more* confident than the model, which favors chalk; the
earlier notes showed only x0.8. The gain shrinks at x1.25 but stays positive,
and it is smallest in a pool of 25.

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

These gains are mostly larger than the stand-in's averages, in line with the
real public crowding onto one or two favorites more. Two seasons cannot say
whether that is typical.

## Conclusion

Keep the searches as they are. Entries built on the model did better than an
average entrant in a pool of 25; larger pools and pick-10 are too noisy to say.
The extra step from the safe entry to the one that maximizes P(first) rests on
the simulations. The model's confidence supports them over all games, less
surely in the late rounds; real tournaments can neither confirm nor refute it.
