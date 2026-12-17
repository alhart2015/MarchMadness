# Past-only gate: v9 withdrawn, v7 and v8 confirmed (2026-12-17)

**v9 is withdrawn; production is v8 again.** The regular-season gate that
adopted v7, v8 and v9 (`run_sequence.folds`: six interleaved season folds)
trains on later seasons too. A forecast cannot. Re-run so that each season
2013-2026 is predicted by networks trained only on earlier seasons
(`src.experiments.gate`), v7's and v8's gains hold and v9's does not. That
test is now the standard gate.

## Recent seasons counted more (the question that found this)

Games weighted 0.5^(seasons before the newest trained on / h), past-only.
Tuned on 2014, 2018, 2022 (seeds 42, 43): pair -0.00075 at h = 3, -0.00088
at 2, -0.00084 at 1.5, smaller at 6 and 12. h = 3 fixed before the gate.

| Judged seasons (11), pair against v9's | All games | Day >= 100 | 2021 on |
|---|---|---|---|
| seeds 42, 43 | -0.00002 (se 0.00014, 5/11) | -0.00025 | +0.00007 |
| seeds 47, 48 | +0.00002 (se 0.00016, 5/11) | -0.00047 | +0.00008 |

**Fail.** The offense/defense network was worse by 0.0006-0.0007 (1-2 of 11
seasons better); the sequence network a little better. The three tuning
seasons were not typical.

## The versions, past-only, 2013-2026 (14 seasons)

| Pair against the one before, seeds 42, 43 / 47, 48 | All games | Seasons better | 2021 on |
|---|---|---|---|
| v7 against v6 (game sequence) | **-0.00094 / -0.00092** (se 0.00015) | 14 / 13 of 14 | -0.00060 / -0.00060 |
| v8 against v7 (rosters) | **-0.00160 / -0.00163** (se 0.00019) | 14 / 14 | -0.00118 / -0.00121 |
| v9 against v8 (spread per game) | -0.00001 / +0.00009 (se 0.00025) | 8 / 7 | +0.00056 / +0.00057 |

On the interleaved folds v9 gained 0.0012 with se 0.0003. Two thirds of that
was confidence (`2026-12-16-game-spread.md`): v8's favorites won more often
than it said. Trained on the past only, v9 overshoots: from day 100 on its
favorites win 0.7 points less often than it says (1.2 since 2021), where v8's
win 1.2 more (0.5 since 2021). How confident to be drifts between eras, and
the interleaved folds let v9 learn it from the seasons it was judged next to.

v7's and v8's gains are about the size they were on the interleaved folds:
they add information, not confidence.

## What changes

- Production: `CONFIG = V8_CONFIG`, `SEQ_CONFIG = V8_SEQ_CONFIG`. The spread
  code stays, off (`V9_CONFIG`, `V9_SEQ_CONFIG`), as `season_half_life` does.
- Outputs: `output/pairwise_v8.csv` and `output/v8_loso_params_by_season.json`
  are back; the stage1_v9 files are deleted (git history has them).
- Gate: `src.experiments.gate.compare`, same rule as before (0.0003 log loss
  and 2 se across seasons, both seed pairs), on the 11 seasons outside
  2014, 2018, 2022, plus one more: no worse on average from 2021 on, so a
  change cannot pass on older seasons while hurting the current era. v8
  against v7 meets it (-0.0012); v9 against v8 would not (+0.0006). A change that moves confidence must pass it like any other.
- Open: v6 to v8 are all underconfident late in the season when trained on the
  past (+1.1 to +1.2 points; +0.4 to +0.5 since 2021). A correction learned
  from earlier seasons only might help; v9 shows it must be judged past-only.

Driver: `python -m src.experiments.run_recent {tune,gate,v8,older}`.
