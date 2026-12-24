# Bracket pool picks: first results on 2025 (2026-12-17)

The goal is winning pools (#45). The chalk bracket picks what most entrants
pick, so it mostly ties the crowd. This picks a bracket for P(first) in a pool
of N, against opponents drawn from the public's pick shares, trusting the
model where it disagrees with the public.

Public picks (`Public Picks.csv`) exist for 2025 and, since 2026-12-20, 2026. Probabilities: v8's LOSO
frame. 10,000 tournaments to choose on, 10,000 others to report on; 5,000
public brackets per set drawn into each pool. Runs in about 30 s.

Update 2026-12-24: the searches have changed (#90), and the results tables below
are superseded by those in `2026-12-24-pool-backtest.md`, which show the truth
both less and more confident than the model.

## Where the edge comes from (2025)

| Team | Model P(champion) | Public picked champion | Model P(F4) | Public F4 |
|---|---|---|---|---|
| Duke | 0.171 | 0.307 | 0.434 | 0.667 |
| Florida | 0.125 | 0.205 | 0.368 | 0.588 |
| Auburn | 0.150 | 0.111 | 0.408 | 0.523 |
| Houston | 0.125 | 0.088 | 0.353 | 0.465 |
| Tennessee | 0.063 | 0.033 | 0.242 | 0.262 |

The public overpicks Duke and Florida; Auburn, Houston and Tennessee are
nearly as likely to win and picked far less.

## Results (held-out simulations)

| Pool | Bracket | P(first) | P(top 3) | Beaten | Exp pts | P(first), truth x0.8 | Real pts 2025 |
|---|---|---|---|---|---|---|---|
| 25 | chalk (Duke) | 0.068 | 0.250 | 0.762 | 85.3 | 0.048 | 106 |
| 25 | for P(first) (Auburn) | **0.119** | 0.270 | 0.689 | 82.0 | 0.092 | 102 |
| 100 | chalk | 0.014 | 0.044 | 0.763 | 85.3 | 0.008 | 106 |
| 100 | for P(first) (Houston) | **0.034** | 0.090 | 0.652 | 79.7 | 0.028 | 111 |
| 200 | chalk | 0.005 | 0.022 | 0.763 | 85.3 | 0.002 | 106 |
| 200 | for P(first) (Tennessee) | **0.025** | 0.055 | 0.665 | 79.0 | 0.018 | 104 |

- For first place, a less popular champion roughly doubles the chance in a
  pool of 25-100, more in larger pools, at a cost of 3-6 expected points.
- The share of entrants beaten is best near chalk (chalk plus a few
  early upsets): the goals pull apart, so the goal must be chosen.
- Truth x0.8 (the model overconfident): most of the edge remains.
- Champions the search ranks near-equal (Auburn, Houston, Tennessee) swap
  between runs; that choice is within simulation noise.

## Checks

- Sampled opponents match the public shares within 0.007 in every round,
  after rescaling incomplete brackets (each game's shares summed to
  0.96-1.00) and fitting pick strengths.
- A fresh public bracket wins a pool of N with probability 1/N.


## 2026 with real public picks (2026-12-20)

v8's 2026 forecast, the real 2026 ESPN shares (added to `Public Picks.csv`
from the same dataset, last updated the night before the first round, so
available before entries lock). Michigan won.

| Pool | Bracket | P(first) | Real pts | Real beaten |
|---|---|---|---|---|
| 25 | chalk (Duke) | 0.081 | 103 | 0.82 |
| 25 | for P(first) (Michigan) | **0.111** | 123 | 0.93 |
| 50 | for P(first) (Michigan) | **0.068** | 137 | 0.98 |
| 100 | chalk | 0.019 | 103 | 0.82 |
| 100 | for P(first) (Iowa St) | **0.031** | 91 | 0.74 |
| 200 | for P(first) (Iowa St) | **0.021** | 75 | 0.46 |

The same pattern as 2025: the public overrated Duke and Arizona, and a less
popular champion raises P(first) 1.4-2.2x. One draw each way: Michigan paid,
Iowa St did not.

## Limits

- P(first) assumes the model's probabilities are the truth. The stress test
  covers miscalibration, not the model being wrong about particular teams.
- Two seasons of public picks, and they are ESPN-wide shares: a private pool
  may pick differently (more local favorites).
- 2025's real outcome (Florida won) is one draw, not evidence.
- For 2027: the public shares are needed after Selection Sunday; the source
  is open.

Driver: `python -m src.pool.run_bracket [--season S] [--pairwise ...]`.

## Live run (dry run on 2026, 2026-12-20)

Before a season's results are in the bundle, both pool drivers take the
forecast, the First Four winners and that season's public picks explicitly:

    python -m src.predict_season --season S
    python -m src.pool.run_bracket --season S --pairwise output/forecast_S/pairwise.csv \
        --first-four ID,ID,ID,ID --public-picks PATH
    python -m src.pool.run_pick10  (same arguments)

`PATH` is in the `Public Picks.csv` format (YEAR, TEAM, R64 .. FINALS as
percentages, R64 = picked to win the first-round game). Checked on 2026 with
v8's forecast (6 min; 67 games, log loss 0.4667, chalk 103 points) and the
model's own advancement odds standing in for the public, since 2026 public
picks are not in the data: both drivers ran end to end (about 40 s each).
With the public agreeing with the model, the bracket for P(first) barely
beats chalk (pool of 25: 0.121 vs 0.119), as it should. The pick-10 entry
still gains (0.095 vs 0.045), because opponents crowd onto the same teams.
