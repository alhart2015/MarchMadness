# Spec: bracket pool picks (#45, 2026-12-17)

Evidence: `docs/notes/2026-12-17-pool-bracket.md`.

- `src/pool/field.py`: a season's main draw as arrays (`build_field`, First
  Four winners given, since pools lock after it), vectorized Monte Carlo
  (`Field.simulate`), favorite-filled brackets with forced picks (`Field.fill`).
- `src/pool/public.py`: public pick shares per team and round
  (`data.public_picks`, names through `TeamResolver`), rescaled so every game's
  shares sum to 1; per-team, per-round pick strengths fitted so sampled
  opponent brackets reproduce the shares exactly (`fit_strengths`, checked by
  an exact forward pass, `pick_rates`).
- `src/pool/bracket_pool.py`: a pool of N is the model's tournaments against
  N - 1 sampled opponents; a bracket is judged by P(first), P(top 3) (ties
  split) and the share of entrants beaten. Candidates force a champion,
  runner-up and Final Four (top 16 champions, top 4 per region), the rest
  favorites; a greedy pass adds early-round upsets.
- `python -m src.pool.run_bracket`: choose on one simulation set, report on an
  independent one, plus a stress test (truth less or more confident than the
  model) and the real tournament.
- Scoring: `bracket.scoring` (ESPN 10-20-40-80-160-320 is the same up to scale).

## Verification

- Sampled opponents match the public shares to within sampling noise.
- A fresh public bracket wins a pool of N with probability 1/N (25: 0.0396;
  100: 0.0109).
- `tests/test_pool.py`: valid brackets, simulation follows the probabilities,
  the fit recovers known pick rates, rescaling, scoring, placement with ties.
