# Pre-tournament futures add nothing to v8 (2026-12-28)

**FAIL (#54).** Title and regional odds posted before the first round do not
improve v8: held-out log loss gain 0.0000 (se 0.0009) over 1,516 games. Not
adopted; the model already holds what they know about team strength.

## Data

Sports Odds History (covers.com/sportsoddshistory), the column "Tournament,
prior to Round 1": title odds for 23 seasons (2003-2026, no 2020; 45 to 68 teams
of each field) and odds to win each region for 16 (2010 on, 63 to 68 teams).
Team names were matched exactly, with misspellings mapped by hand. The odds
were kept out of this public repo. The site gives no exact date for that column.

**Timing check:** given the closing line, the adjustments below should not
predict first-round results if the odds were posted before them. They do not:
weight 0.42 (se 0.41); the raw title odds -0.08 (se 0.05). The site's next
column, posted after the first round, gives the results away (losers have no
odds), so the two columns are different snapshots.

## Test

For each season, find one adjustment per team, added to v8's logits, so that
the bracket's exact title and regional chances match the odds (margin removed
with a power; adjustments shrunk toward zero, prior sd 0.4). Then predict each
game with v8's logit + b x (difference in adjustments), b fitted on the other
seasons.

| Test | Games | b (se) | Held-out gain (se) |
|---|---|---|---|
| Title + regional (main, set in advance) | 1,516 | 0.39 (0.26) | -0.0000 (0.0009) |
| -- first round | | | +0.0002 (0.0013) |
| -- later rounds | | | -0.0005 (0.0014) |
| Title only | 1,516 | 0.05 (0.31) | -0.0008 (0.0002) |
| Regional only, 2010 on | 1,068 | 0.77 (0.31) | +0.0020 (0.0022) |
| Longshots pooled | 1,516 | 0.12 (0.46) | -0.0007 (0.0002) |

Other shrinkage settings gave -0.0002 to -0.0001. Regional odds alone look best,
one of several side checks and 0.9 standard errors from zero.

The last row is a second attempt. The first moved v8 away from the first-round
closing lines (rms logit gap 0.588 -> 0.708), a sign that overpriced longshots
were being read as strength. Teams under a cutoff were then pooled, with the
cutoff (1% to win the title, 4% a region) chosen by the gap to first-round lines, not by
results. The gap still hardly moved (0.2583 -> 0.2569 for seeds 13 and better):
judged by the market itself, futures say nothing v8 does not know.

## What this says about the market's later-round edge

Averaging v8 with closing lines gains 0.0062 after the first round
(`2026-12-28-v8-features-and-misses.md`). Futures were the version of that
edge available before the tournament, and they do not hold it. It most likely
comes from the earlier rounds themselves, so it is out of reach when brackets
are due.
