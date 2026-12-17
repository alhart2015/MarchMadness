# Player rosters (#51, 2026-12-16)

**Adopted as v8.** Telling v7's two regular-season networks who is on each
team lowers log loss on held-out regular seasons by 0.0017 (about 9 standard
errors), better in 20 of 20 judged seasons on both seed pairs. v7's own step
was 0.0010. Tournament changes are within noise, as expected at this size.

## Why

`src.features.asof` starts each team from 0.6 x its own rating a year earlier,
whoever has left. Returning players took 69% of Division I minutes in 2010 and
34% in 2026, when 36% went to players who had been at another school.

## Data

ESPN player box scores as republished by sportsdataverse (CC-BY-4.0),
reduced by `python -m src.ingest.espn_players` to `data/player_games.parquet`:
2.25 million player-games in Kaggle's regular-season games. Nothing from a
tournament gets in. ESPN has no player boxes for 2003 and 2004.

- `data/espn_team_ids.csv` maps 371 ESPN ids to TeamIDs. Every name our
  resolver knows agreed with an independent vote by dates and final scores.
  Names alone are unsafe: ESPN's "Cincinnati Lions" resolve to Cincinnati.
- A box is matched to a game only if both teams and both scores agree within a
  day. Coverage: 86% of team-games in 2005, 95% in 2006-2008, over 98% after.
- Training raises if coverage is below 80% for a season, for its last 14 days
  or, from 2018, for any team, so a file that was not
  rebuilt after a data drop cannot silently blank every roster.

## Features (`src/features/roster.py`)

As of each game day, from games strictly before it:

- last season: share of minutes by returning players and by transfers, share
  of the team's old minutes kept, and the minutes-weighted experience, box-score
  production and former team's ratings of the rotation, also for transfers alone.
  A player's last season is the latest of the previous two, because most
  transfers sat out a year until 2021;
- this season: best player, depth, change in the rotation, regulars missing
  from the latest game and how good they are;
- for the sequence network, per past game: how much of the current rotation
  played in it ("lineups").

A roster counts as known only with box scores for at least half of the team's
games, this season and last: 26 team-seasons have almost none, the last in 2017.
A team has no roster before its first game. 2005 and earlier have none at all
(2006 is the first season with one before it), so the sequence network hides
rosters (and the lineup comparisons) in 25% of training inputs to stay used to that.

## Gate (`run_rosters gate`)

Rule as for v7: settings chosen on season fold 0, judged on folds 1-5; 0.0003
and 2 se on both seed pairs. Lineups had to beat plain rosters by 2 se on both.

| Against v7's equivalent | Seeds 42, 43 | Seeds 47, 48 | Day >= 100 (2006 on) |
|---|---|---|---|
| Offense/defense network | -0.00190 (0.00019) | -0.00184 (0.00021) | -0.0013 / -0.0012 |
| Sequence network, rosters | -0.00154 (0.00021) | -0.00155 (0.00021) | -0.0009 / -0.0009 |
| Pair, rosters | -0.00160 (0.00018) | -0.00159 (0.00018) | -0.0011 / -0.0011 |
| **Pair, rosters + lineups (v8)** | **-0.00170 (0.00018)** | **-0.00167 (0.00017)** | -0.0012 / -0.0011 |
| Lineups against plain rosters | -0.00010 (0.00004) | -0.00008 (0.00003) | -0.0001 / -0.0001 |

## Which parts matter (`run_rosters parts`)

Offense/defense network alone, some columns blanked; seeds 42, 43 / 47, 48.

| Columns | All games | Day >= 100 |
|---|---|---|
| All | -0.0019 / -0.0018 | -0.0013 / -0.0012 |
| Without the transfer columns | -0.0018 / -0.0017 | -0.0012 / -0.0011 |
| Last season only | -0.0014 / -0.0013 | -0.0004 / -0.0004 |
| This season only | -0.0006 / -0.0005 | -0.0008 / -0.0008 |
| Absences only | -0.0005 / -0.0005 | -0.0006 / -0.0007 |

- What players did last season matters most early on and fades as results
  arrive. By late season, who is missing is worth more.
- Transfers as a separate group add little, and nothing since 2021: the columns for all players
  already count what transfers did at their old schools.

## Tournaments (`run_rosters loso`, `forward`): a check for harm

Rosters + lineups against v7, seeds 42-46 / 47-51:

| | v7 LL | v8 LL | Change (se) | Seasons better | Brkt v7 -> v8 |
|---|---|---|---|---|---|
| LOSO, 23 seasons | 0.5409 / 0.5414 | 0.5407 / 0.5412 | -0.0002 / -0.0002 (0.0002) | 14 / 13 | 2170 -> 2178 / 2163 -> 2163 |
| Forward only, 2013-2026 | 0.5470 / 0.5471 | 0.5469 / 0.5467 | -0.0001 / -0.0004 (0.0003) | 8 / 8 of 13 | 1151 -> 1153 / 1144 -> 1165 |

All within noise. The evidence for v8 is the gate. The forward-only row is
from before the code review's fixes (which moved the gate by 0.0001-0.0002) and
was not rerun; every other number is from after them. ECE 0.020 -> 0.018 /
0.020 -> 0.021. 2026: 0.4680 -> 0.4667; 2025 forecast: 0.4543 -> 0.4547.

Not tried: prospect rankings, which would describe freshmen (a new player is
currently just "unknown"). CollegeBasketballData.com has them from 2007, behind
a free key.
