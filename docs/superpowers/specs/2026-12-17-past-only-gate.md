# Spec: past-only gate, and v9 withdrawn (2026-12-17)

Evidence: `docs/notes/2026-12-17-past-only-gate.md`.

- Gate for any change to the regular-season networks: `src.experiments.gate`.
  Each season from 2013 is predicted by networks trained on earlier seasons
  only (`saved.held_out(..., trains=...)`). Tune on 2014, 2018, 2022; judge on
  the rest. Pass: 0.0003 log loss and 2 standard errors across seasons better
  than production's pair, and not worse on average over the judged seasons
  from 2021 on, on seed pairs (42, 43) and (47, 48).
- Production returns to v8: `pretrain.CONFIG = V8_CONFIG`,
  `sequence.SEQ_CONFIG = V8_SEQ_CONFIG`. `V9_CONFIG` and `V9_SEQ_CONFIG` keep
  the withdrawn settings for the record.
- Outputs: `output/pairwise_v8.csv`, `output/v8_loso_params_by_season.json`.
  `output/stage1_v9_*` are deleted.
- New option, off by default: `ODConfig.season_half_life` (failed the gate).

## Verification

- A rebuild with this code reproduces the restored v8 files byte for byte.
- `pytest`; `tests/test_gate.py` checks that past-only folds train only on
  earlier seasons and that the pass rule is applied as written.
