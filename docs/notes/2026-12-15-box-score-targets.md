# Box-score targets for the pretrained network (#69 idea 3)

**Verdict: FAIL.** Also predicting both teams' box scores does not improve
the network's win probabilities. No tournament result was looked at.

Code: commit ffaff30 (`python -m src.experiments.run_pretrain box`), removed
in the next commit.

## What was tried

Extra heads on v6's offense/defense network: each team's offense embedding
with the opponent's defense embedding predicts efficiency, eFG%, turnovers,
offensive rebounds, free throws, three-point rate and pace, next to the
existing score and closing-line targets. The heads do learn: trained on
seasons before 2023, their predictions correlate with the 2023-2026 stats at
0.35 (free throws) to 0.60 (pace).

Rule, set before the run: beat v6's network on held-out regular seasons by
at least 0.0003 log loss and 2 standard errors (across seasons) on both seed
pairs, or stop.

## Results

Change in log loss over 124,529 games, six folds of held-out seasons, two
seeds per pair. v6's network: 0.51378 / 0.51381.

| Setup | Seeds 42-43 (se) | Seeds 47-48 (se) |
|---|---|---|
| Box weight 0.1 | -0.00000 (0.00003) | -0.00002 (0.00003) |
| Box weight 0.3 | -0.00001 (0.00004) | -0.00003 (0.00004) |
| Box weight 1.0 | -0.00002 (0.00006) | -0.00001 (0.00005) |
| Box weight 0.3, embedding 64 | +0.00000 (0.00009) | -0.00005 (0.00008) |
| Box weight 0.3, 60 epochs | +0.00008 (0.00017) | -0.00004 (0.00015) |
| Embedding 64, no box scores | -0.00002 (0.00004) | -0.00002 (0.00004) |
| 60 epochs, no box scores | +0.00011 (0.00010) | -0.00004 (0.00010) |

Late games (day >= 100) alone: at most -0.00020, for the 60-epoch setup on
one seed pair.

## Reading

The inputs are already opponent-adjusted ratings of these same stats, so
predicting them likely adds little that the network does not have. With size,
epochs and now targets all flat, the limit looks like the inputs. This says
nothing about box-score targets for a model that reads raw games (idea 4).
