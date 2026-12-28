# Pre-tournament futures show no gain over v8 (2026-12-28)

**FAIL (#54).** Title and regional odds posted before the first round do not
measurably improve v8: held-out log loss gain -0.0003 (se 0.0008) over 1,385
games. Not adopted. Regional odds alone (+0.0015, se 0.0022) are too imprecise to
rule out a small gain.

## Data

Sports Odds History (covers.com/sportsoddshistory), the column "Tournament,
prior to Round 1": title odds for 23 seasons (2003-2026, no 2020; 45 to 68 teams
of each field) and odds to win each region for 16 (2010 on, 63 to 68 teams).
Team names were matched exactly, with misspellings mapped by hand. The odds
were kept out of this public repo. The site gives no exact date for that column.

**2012 breaks the cutoff:** all four First Four winners are in its regional odds and
none of the losers (title odds: three and none), so they were posted after those
games. In every other season with regional odds the losers are listed at prices
like the winners'. 2012 and all First Four games are left out of the main results.

**Timing check, first round:** given the closing line, the adjustments below should not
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
| Title + regional (main) | 1,385 | 0.33 (0.27) | -0.0003 (0.0008) |
| -- first round | | | +0.0000 (0.0011) |
| -- later rounds | | | -0.0007 (0.0012) |
| Title only | 1,385 | 0.03 (0.32) | -0.0009 (0.0002) |
| Regional only, 2010 on | 944 | 0.70 (0.33) | +0.0015 (0.0022) |
| -- later rounds | | | +0.0026 (0.0033) |
| Main, with 2012 and the First Four | 1,516 | 0.39 (0.26) | -0.0000 (0.0009) |
| Longshots pooled, with both | 1,516 | 0.12 (0.46) | -0.0007 (0.0002) |

The method was set before any result was seen; leaving out 2012 and the First Four
came after, once code review found the 2012 problem. Other shrinkage settings (with
both) gave -0.0002 to -0.0001. Regional odds alone look best, one of several side
checks and 0.7 standard errors from zero.

The last row is a second attempt. The first moved v8 away from the first-round
closing lines (rms logit gap 0.588 -> 0.708), a sign that overpriced longshots
were being read as strength. Teams under a cutoff were then pooled, with the
cutoff (1% to win the title, 4% a region) chosen by the gap to first-round lines, not by
results. The first-round gap still hardly moved (0.2583 -> 0.2569 for seeds 13 and
better). The later-round gap did shrink a little: 0.327 -> 0.316 pooled, and
0.296 -> 0.274 with regional odds alone. So the odds, regional ones above all, hold
a little of what the later market knows, too little to show in results.

## What this says about the market's later-round edge

Averaging v8 with closing lines gains 0.0062 after the first round
(`2026-12-28-v8-features-and-misses.md`). Futures were the version of that
edge available before the tournament, and they show no such gain, though regional
odds cannot exclude one. Some of the edge probably comes from the earlier rounds
themselves, which is out of reach when brackets are due.
