# What v8 relies on, and where it misses (2026-12-28)

**No feature group is worth cutting and no systematic miss is worth
correcting.** v8 is mostly a team-strength model; its tournament misses look
like ordinary luck. New information, not reworked team strength, is the more
likely source of a gain. The first candidate, pre-tournament futures (#54),
failed the same day (`2026-12-28-pre-tournament-futures.md`).

Analysis only; production is unchanged. All 1,516 tournament games 2003-2026
(no 2020), log loss (LL), standard errors (se) paired by game. The scripts were
one-off and are not in the repo.

**Rule for anything that follows (user, 2026-12-28): use only information
available at the start of the tournament**, before the first First Four game.
Closing lines of tournament games do not qualify, in any round; they are used
below only to diagnose v8.

## What each member relies on

Each member, as trained for its held-out seasons, predicted the tournament with
one group of inputs swapped for another tournament team's (same season; 20
swaps for the XGB and MLP, 8 for the networks). The table gives the LL increase.
Many features are near copies (rank correlation 0.95-1.00), so single-feature
scores understate them; groups are the unit.

The two regular-season networks were trained without the regular seasons of
2011, 2016, 2021 and 2025, so that 12,715 regular-season games were held out as
well. Rebuilt this way, the blend matches `output/pairwise_v8.csv` (logit
correlation 0.99996, LL 0.5406 against 0.5408).

| Member | Largest | Little or nothing |
|---|---|---|
| XGB | rankings +0.112, efficiency and record +0.038 | every other group, at most +0.002 |
| Margin MLP | rankings +0.039, efficiency and record +0.037, schedule +0.006, four factors +0.005 | tempo, conference tournament, minor Vegas |
| Offense/defense | Vegas rating +0.068, recency-weighted rating +0.031, rankings +0.021, game ratings +0.011 | tempo, rest, last season, rosters |
| Game sequence | past opponents' ratings +0.220, closing lines +0.042, box scores +0.011 | tempo, rest, dates, lineup match |

Rosters: +0.0035 (se 0.0004) and +0.0028 (0.0003) on the held-out
regular-season games, but +0.0004 (0.0008) and +0.0007 (0.0006) in the
tournament.

## What it needs: drop and retrain

The XGB and MLP were retrained without each group (23 seasons, five seeds, the
XGB hyperparameters tuned with every feature), then blended with the unchanged
networks. The networks still see Vegas and the rankings, so this tests only the
67-feature half.

| Dropped | Blend LL | se |
|---|---|---|
| Efficiency and record (10) | +0.0025 | 0.0008 |
| All Vegas (7) | +0.0010 | 0.0005 |
| Talent and experience (2) | +0.0006 | 0.0003 |
| nothing; seeds 47-51 | +0.0005 | 0.0005 |
| Rankings (8) | +0.0004 | 0.0010 |
| Recent form (12) | +0.0004 | 0.0006 |
| Tempo, conference tournament, coach, minor Vegas, talent, schedule (17) | +0.0004 | 0.0008 |
| Four factors (16) | +0.0003 | 0.0005 |
| Coach (6) | +0.0002 | 0.0003 |
| Schedule strength (2) | -0.0004 | 0.0004 |

Relied on is not the same as needed: the XGB leans on the rankings most and
loses nothing without them. Dropping schedule strength improved the XGB alone
by 0.0017 (se 0.0005), one of about 27 comparisons, and not the blend.

## Where it misses

- **Luck explains the total.** If v8's probabilities were exactly right, LL
  would be 0.556 (sd 0.011). It was 0.541.
- **Slices** (round, seed matchup, confidence, conference size): largest |z|
  2.0, where luck alone gives a median of 2.3. The Elite Eight is the largest
  (favorites 54%, predicted 64%); the market missed those by more.
- **Traits** (about 100, differences between the teams, given v8's own logit):
  largest |z| 2.3, family p 0.77. Sums over the two teams: 2.9, p 0.22.
- **Calibration:** slope 1.09 (se 0.07). Correcting it does not help held-out
  seasons (-0.0001, se 0.0011).
- **Members share their misses.** All four picked the loser in every one of
  v8's 100 worst games, and the market in all 97 that had a line. The two
  networks' logits correlate at 0.99. No reweighting tried beat production by
  more than 0.0004 (se 0.0006).
- **Mountain West:** 32 wins in 96 games against about 46.5 expected, early and
  late seasons alike, and overrated by the market too. Most extreme of 31
  conferences (family p 0.048). A correction fitted on the other seasons gains
  0.0027 (se 0.0013), but the conference was chosen after seeing every season,
  and its membership was due to change for 2026-27. Not adopted.
- **Playing in the home state:** 109 games; local team predicted 0.69, won
  0.72. Too few to say.

## Against the closing line

1,346 games with a line, turned into a probability with a 10.2-point spread
fitted on regular-season results.

| Games | v8 LL | Market LL | Gain from averaging | se |
|---|---|---|---|---|
| All | 0.5463 | 0.5451 | 0.0029 | 0.0017 |
| First round | 0.5004 | 0.5031 | 0.0007 | 0.0022 |
| After the first round | 0.5851 | 0.5781 | 0.0062 | 0.0028 |
| -- 2003-14 | | | 0.0096 | 0.0041 |
| -- 2015-26 | | | 0.0023 | 0.0036 |

The later-round gain is mostly from the older seasons. First-round closing lines
add nothing measurable to v8. They did improve v4's log loss, by 0.012, though
not its bracket points (`2026-05-07-v4-r64-line-blend.md`). They close at tip-off,
after the cutoff; only the opening lines come before it. Later lines do not exist
by then, and part of their edge probably comes from the earlier rounds. Title, Final Four and
regional odds posted before the first game are the version that could be used;
they show no gain (`2026-12-28-pre-tournament-futures.md`).
