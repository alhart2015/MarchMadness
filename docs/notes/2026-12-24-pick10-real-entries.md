# Pick-10: the opponent guess against real entries (2026-12-24)

Issue #92. Real entries from the pool for 2019, 2024, 2025 and 2026: 258, all
matched to TeamIDs, and all 256 found in the standings score exactly as
`src/pool/pick10.py` scores them. The entries are private and not in the repo;
only summary numbers are here.

## How entrants pick

- 218 of 258 take one team from each of seeds 1-4.
- Compared with the old guess (softmax over the public's expected points, tau
  2), they take less Duke (0.38 against 0.86 of entries in 2025, 0.44 against
  0.70 in 2026) and more 11 and 12 seeds.
- Share of entrants on each team, mean absolute error of the guess at tau 2:

| Opponents value teams by | 2025 | 2026 |
|---|---|---|
| the public | 0.060 | 0.060 |
| half public, half model | **0.054** | **0.053** |
| the model | 0.070 | 0.068 |

## The tool's pick against the real money entrants

v8's LOSO frame, 100,000 tournaments, that year's real payouts. Mean of three
search seeds; "claimed" is what the tool reports against its own simulated
opponents.

| Pick | 2025 P(first) | claimed | 2025 winnings | claimed | 2026 P(first) | claimed | 2026 winnings | claimed |
|---|---|---|---|---|---|---|---|---|
| public, for P(first) (old) | 0.059 | 0.117 | $30.4 | $53.1 | 0.058 | 0.110 | $30.3 | $49.2 |
| half, for P(first) | 0.050 | 0.068 | $25.4 | $32.4 | 0.055 | 0.073 | $29.0 | $35.8 |
| **half, for winnings (now)** | 0.062 | 0.067 | $31.3 | $33.9 | 0.055 | 0.073 | $29.0 | $35.8 |
| most expected points | 0.030 | | $19.0 | | 0.036 | | $22.1 | |
| average money entrant | 0.015 | | | | 0.016 | | | |

- The new pick is as good as the old one, not better: $31.3 against $30.4 in
  2025, $29.0 against $30.3 in 2026.
- The odds it reports are much closer to the truth: 8-33% too high, not
  90-98%.
- Little is left to gain from modeling opponents. A pick searched against the
  real entries themselves reaches 0.063 and 0.067.

## Change

- `pools.pick10` in `config.yaml`: entrants and payouts.
- Opponents value teams halfway between public and model, tau 2; public-only
  and model-only opponents are reported beside them.
- The pick maximizes expected winnings (ties share), and one line says what to
  enter. P(first) and P(top 3) picks are still listed.
- Runtime 35 s (was 73 s): one pool size and one kind of opponent to choose for.

## Limits

- The half weight and tau were picked on the same two seasons they are judged
  on, from nine combinations.
- Everything assumes the model's probabilities are right (#91).
- 2019 and 2024 have no public picks, so they could not test the mix.
