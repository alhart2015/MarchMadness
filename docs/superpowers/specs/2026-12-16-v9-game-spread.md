# Spec: v9, v8 with a learned spread per game (2026-12-16)

Evidence: `docs/notes/2026-12-16-game-spread.md`.

**Withdrawn 2026-12-17**: no gain for networks trained on earlier seasons only
(`docs/notes/2026-12-17-past-only-gate.md`). Production is v8 again.

- Both regular-season networks: P(A wins) = Phi(margin / s), where log s is a
  constant plus 0.5 tanh(h(A) + h(B) + c x (expected total - average)). h is a
  linear map of the team's offense and defense embeddings. All start at zero.
- Added loss: -log P(winner wins), weight 1, beside the score and line losses,
  which are unchanged (the margin's own spread stays a constant).
- Swapping the teams flips the probability exactly, as before.
- Blend, weights, inputs and the other two members are v8's.
- Outputs: `output/stage1_v9_pairwise.csv`, `output/stage1_v9_params_by_season.json`.
  Named stage1_v9 because `output/pairwise_v9.csv` is the retired April 2026
  stage-2 "v9", which this has nothing to do with.

## Verification

- The 2026 forecast and the 2026 LOSO holdout agree exactly on all 2,278 pairs.
- XGB parameters are identical to v8's. On average a pair's probability moves
  by 0.009, at most 0.035; the favorite changes in 0.4% of pairs.
- With `spread=None` both networks are bit-identical to v8's.
- Tests: the spread is the same from either side and is learned from noisy and
  quiet games; swapping teams flips the probability.
