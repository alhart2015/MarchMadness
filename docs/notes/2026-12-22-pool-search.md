# Pool search: exact odds and re-ranked finalists (2026-12-22)

Issue #90. The pool searches drew one set of N - 1 opponents per simulated
tournament and took the best bracket of a single search. The answer changed
with the random seed: 2026's N=100 champion was Iowa St, Michigan or Florida.

## Change

- **Exact odds.** Opponents are independent draws from a crowd of 5,000
  simulated entrants. With shares a below us and e tied, P(first) is
  ((a + e)^N - a^N) / (N e). Top-k is (G(c + e) - G(c)) / (N e), where c is the
  share above and G(x) = E[min(Binomial(N, x), k)]. No opponents are drawn.
- **Finalists.** Three independent searches propose brackets for every size and
  goal (brackets: the three best champions each). All finalists then compete for
  each goal on fresh simulations (200,000 tournaments for brackets, 100,000 for
  pick-10), and the table reports on another set of that size.
- **Near-ties go to the likelier champion** (brackets only): within one paired
  standard error of the best, or costing at most 3% of its gain over chalk.
- Scoring is a matrix product, about 60 times faster with identical results.

## Seed stability

Six seeds each, v8's LOSO frame. Regret is the P(first) lost against the best
bracket any seed or method found, on 500,000 separate tournaments (300,000 for
pick-10, opponents at tau 2). Mean / max:

| Pool | 2025 old | 2025 new | 2026 old | 2026 new |
|---|---|---|---|---|
| Bracket 25 | 0.0017 / 0.0064 | 0.0000 / 0.0000 | 0.0026 / 0.0051 | 0.0001 / 0.0002 |
| Bracket 50 | 0.0027 / 0.0076 | 0.0001 / 0.0002 | 0.0023 / 0.0043 | 0.0000 / 0.0003 |
| Bracket 100 | 0.0007 / 0.0020 | 0.0002 / 0.0005 | 0.0022 / 0.0051 | 0.0000 / 0.0000 |
| Bracket 200 | 0.0016 / 0.0039 | 0.0001 / 0.0001 | 0.0017 / 0.0038 | 0.0001 / 0.0001 |
| Pick-10 25 | 0.0021 / 0.0085 | 0.0000 / 0.0000 | 0.0044 / 0.0136 | 0.0000 / 0.0000 |
| Pick-10 50 | 0.0007 / 0.0026 | 0.0002 / 0.0013 | 0.0009 / 0.0022 | 0.0004 / 0.0007 |
| Pick-10 100 | 0.0009 / 0.0033 | 0.0002 / 0.0007 | 0.0013 / 0.0021 | 0.0000 / 0.0000 |
| Pick-10 200 | 0.0010 / 0.0037 | 0.0002 / 0.0003 | 0.0011 / 0.0027 | 0.0000 / 0.0000 |

The champion is the same on all six seeds at every size in both seasons, except
2025 N=100: Houston and Tennessee are a true tie there (0.0005 at most) and
still swap. For 2026: Michigan at 25, 50 and 100, Iowa St at 200.

## Limits

This removes search noise, not model error. The gain is about 0.002 of P(first)
as the model sees it. Whether that edge is real is #91.

Runtime: `run_bracket` 25 s (was about 30), `run_pick10` 73 s (was about 40).
