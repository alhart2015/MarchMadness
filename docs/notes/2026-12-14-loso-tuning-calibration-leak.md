# Stage-1 tuning/calibration leak fix -- findings

Date: 2026-12-14. Spec: `docs/superpowers/specs/2026-12-14-loso-tuning-calibration-leak-design.md`.
Branch: `fix/loso-tuning-calibration-leak`. Locked env (requirements-lock.txt).

All numbers: 22-season LOSO (2003-2025 excl. 2020), 1449 tournament
games, 67 features (team_seed_residual_* unwired). LL / accuracy / ECE
are over played games from the pairwise frame; bracket points are the
chalk bracket at 1/2/4/8/16/32. v8 / v13 are rebuilt on each config's
stage-1 frame with the production commands (30-seed stage-2, seeds
42..71, alpha 0.6, edge 0.55).

## Results

| Config | Stage-1 seed | v4 LL | v4 ECE | v4 pts | v8 pts | v13 pts |
|---|---|---|---|---|---|---|
| canonical `pairwise_v4.csv` (2026-05-04) | 42 | 0.5579 | 0.034 | 1955 | 1983 | **2134** |
| A: old code, canonical params (repro) | 42 | 0.5589 | 0.027 | 1961 | 2005 | 1957 |
| B0: weights reach model, no calibration | 42 | 0.5572 | 0.021 | 2001 | 1980 | 1989 |
| B: fixed calibration, canonical params | 42 | 0.5566 | 0.019 | 2001 | 1920 | 1985 |
| B | 1 | 0.5544 | 0.029 | 2008 | 2110 | 2053 |
| B | 2 | 0.5538 | 0.024 | 1965 | 1786 | 1916 |
| B | 3 | 0.5554 | 0.029 | 1915 | 1924 | 1839 |
| B, 4-seed average | -- | 0.5548 | 0.022 | 1967 | 1851 | 1923 |
| C: fixed calibration + nested tuning | 42 | **0.5544** | 0.020 | 1951 | 1743 | 1894 |

Reference: Vegas closing lines LL 0.545.

## Findings

1. **The fix improves probability quality consistently.** Every fixed
   run (B seeds, C) beats the old pipeline on log loss: 0.5538-0.5566
   vs 0.5579-0.5589, about -0.003 to -0.004. Nested tuning (C) is best
   at 0.5544. The gap to Vegas narrows from 0.013 to 0.009.
2. **Stage-1 bracket points have a large seed-noise floor.** Same code,
   same params, four stage-1 seeds: 1915-2008 (mean 1972, sd 43, range
   93). The previously documented ~35-pt floor measured only stage-2
   seed variation. Differences between B, C, A and canonical bracket
   points (1951-2008) are all inside stage-1 seed noise.
3. **v13's +179 does not replicate. It was a property of one stage-1
   frame.** The old pipeline rerun (A) reproduces canonical v4 in
   aggregate (1961 vs 1955) yet v13 on it scores 1957, not 2134. Across
   the four B seeds, v13 minus v4 is -16, +45, -49, -76 (mean -24); on C
   it is -57. Stage-2 v8 swings from -179 to +102. The v13 PASS
   (2026-05-14) and the stage-2 "lift" were tuned on and evaluated
   against a single frame; they do not survive resampling stage 1.
4. **Calibration only changes confidence, never picks** (slope-only
   Platt is monotone), so B and B0 have identical bracket points; B
   has lower LL and ECE. Pool optimization uses the probability
   magnitudes, so B's calibration is the version to build on.
5. **Honest tuning prefers shallower models**: max_depth 3 in 15/22
   holdouts (2 in 2, 4 in 5), learning rate 0.010-0.028, 209-474 trees.

## Implications

- Stage-1 (fixed calibration, nested tuning) is the honest production
  model. Stage 2 / v13 should be retired from production; their
  measured gains are not robust.
- Bracket-point comparisons must average over several stage-1 seeds;
  single-frame deltas under ~90 pts are noise. Log loss is the more
  stable metric for model selection.
- Seed averaging stage-1 does not raise expected bracket points (4-seed
  average 1967 ~ seed mean 1972) but removes the lottery of which seed
  ships.
- Prior "PASS/FAIL" verdicts judged on a single stage-1 frame by bracket
  points (docs/history.md) carry this same noise and should not be
  trusted at margins below ~90 pts.

## Canonical regeneration

`python -m src.build_stage1_pairwise`: nested tuning (30 trials, tuned
once per holdout), seeds 42..46 averaged per holdout, 25 min. Pooled LL
0.5550, accuracy 70.1%, ECE 0.019, 1912 brkt pts. v8 regenerated on it:
1961 pts, LL 0.556 (stage 2 no longer improves log loss). v13 and the
30-seed ensemble artifacts were removed.
