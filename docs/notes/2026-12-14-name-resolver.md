# Single team-name resolver (#47) -- audit and effect

2026-12-14.

## What was wrong

KenPom and Vegas names were resolved by two separate functions that fell
back to fuzzy matching (token_sort >= 75 / >= 80). An audit of every name
against MTeams found:

| Source | Name | Was | Effect |
|---|---|---|---|
| KenPom 2008, 2012 | Mississippi Valley St. | Mississippi St | 2008: Mississippi St (8 seed) trained on MVSU's ratings (adj EM -15.0 instead of +15.8); MVSU had no KenPom row |
| KenPom 2025 | Saint Francis | San Francisco | St Francis PA had no KenPom row |
| KenPom 2014, 2023 | Louisiana Lafayette | unmatched | Louisiana had no KenPom row |
| Vegas 2025-26 | Nevada Wolf | unmatched | 60 Nevada games dropped from opponents' Vegas features |

`data/team_name_overrides.csv` was also wrong (St. Mary's -> Rhode Island,
Miami FL -> Kentucky, NC State -> North Carolina), but nothing read it.

## Fix

`TeamResolver`: overrides, then exact normalized match against
MTeamSpellings/MTeams, then a punctuation-free match only when it is
unambiguous. No fuzzy auto-matching; unknown names raise with the closest
candidates. KenPom resolution also raises when two rows of one season land
on one team. The overrides file was rebuilt with 16 hand-verified rows.

The feature matrix changes in exactly 12 team-seasons (the 6 KenPom rows
above and 6 Mountain West / WCC teams' Vegas features); every other name
maps as before and top-80 sets are unchanged.

## Effect (22-season LOSO, locked env)

| Features | Seeds | Log loss | Accuracy | Bracket pts |
|---|---|---|---|---|
| old | 42-46 (canonical) | 0.5556 | 70.0% | 1964 |
| new | 42-46 | 0.5545 | 70.8% | 1931 |
| old | 47-51 | 0.5556 | 69.7% | 1862 |
| new | 47-51 | 0.5548 | 70.6% | 1970 |

Log loss improves by 0.0008-0.0011 on both seed sets, about the size of
the log-loss noise (~0.001) but in the same direction on both. Bracket
points move -33 and +108, inside the ~90-point noise floor. It is a data
correction, kept on correctness grounds; the metrics show it does not hurt.
