# Tournament XGB: leave-one-season-out against past-only (2026-12-17)

Does the scorecard flatter the tournament members by training on later
seasons? Stage1XGB alone (v8's XGB member), 13 tournaments 2013-2026, five
seeds per set. Past-only: each tournament predicted by XGB trained on earlier
seasons only (`run_loso` on a feature set cut at the target season).

| 2013-2026 log loss | Seeds 42-46 | Seeds 47-51 | Brkt (42-46 / 47-51) |
|---|---|---|---|
| Leave-one-season-out, canonical params | 0.5524 | 0.5531 | 1150 / 1182 |
| Past-only, canonical params | 0.5568 (+0.0044) | 0.5562 (+0.0031) | 1179 / 1216 |
| Past-only, retuned on earlier seasons | 0.5552 (+0.0028) | 0.5559 (+0.0028) | 1133 / 1106 |

- Fully past-only (retuned) is worse by 0.0028 per season (se 0.0020), in 7 of
  the 12 seasons that differ, on both seed sets. That is 1.4 se: suggestive,
  short of the repo's 2-se bar.
- Bracket points: retuned past-only is lower on both seed sets (-17, -76);
  past-only with canonical params is higher on both (+29, +34). There is no
  noise estimate for five seeds over 13 seasons; the ~90-point floor was
  measured on one seed over 22 seasons, so these are not judged.
- 2026 is identical in all three: nothing comes after it, so the training
  data are the same. The setup checks out.
- Much of the gap is less data (2013 past-only trains on 10 seasons, not 22),
  but not all: 2025 is worse by 0.006-0.007 on both seed sets with only 2026
  missing.

## What it means (tentatively)

- For this member the scorecard may be about 0.003 optimistic as a forecast
  estimate. The blend's optimism is unmeasured: XGB is a third of it, and the
  networks of v6-v8 also train on later regular seasons in LOSO. So v8's
  2021-2026 edge over Vegas (-0.003) may be partly optimism; whether v8 is
  ahead of Vegas as a forecast is open. The one real forecast, 2026, was a
  little behind Vegas.
- Comparisons of XGB-only changes on the scorecard are not obviously biased.
  Not shown for the networks: their tournament gains (v5 -> v8) were not
  re-scored past-only, though their regular-season gains held past-only
  (`2026-12-17-past-only-gate.md`).
- Blind spot: the tournament members weight seasons by distance either way
  (exp(-|season - target| / 10)). The scorecard cannot judge a change to that
  weighting; such a change needs this past-only comparison.

Not run: MarginMLP (GPU), and the full blend past-only.
