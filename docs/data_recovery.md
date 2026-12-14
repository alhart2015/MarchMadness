# Data recovery runbook

Raw data is gitignored; only the archive `data/training_data.tar.gz` is
tracked. After a fresh clone or any data loss, rebuild from it.

## Inventory

| Path | Contents | Source |
|---|---|---|
| `data/raw/march-machine-learning-2026/` (35 files) | Kaggle Mania bundle: results, seeds, slots, Massey ordinals, women's files | tarball |
| `data/raw/kaggle/` (38 files) | Supplemental Kaggle CSVs: KenPom/Barttorvik, 538, EvanMiya, AP poll, coach/conference/resume data | tarball |
| `data/raw/vegas_lines/` (23 files) | The Prediction Tracker lines `ncaabb03..25.csv`; file YY = Kaggle Season YY+1 | tarball |
| `data/raw/bracket_2026.csv`, `data/bracket/`, `data/team_name_overrides.csv` | Bracket structure, PDFs, name overrides | git |
| `data/cache/` | Derived caches (Massey, Colley, ...) | regenerated automatically on next run |
| `output/pairwise_v4.csv`, `pairwise_v8.csv`, `pairwise_v8_ens30.csv`, `pairwise_v13.csv`, `pairwise_probs.json` | Canonical pipeline outputs | git (force-added) |

Note: the tarball's Mania bundle is the 2026-03-17 pre-tournament
snapshot -- it has 2026 seeds but no 2026 tournament results.

## Restore

```bash
git checkout HEAD -- data/          # restores tracked files, incl. the tarball
tar -xzf data/training_data.tar.gz -C data/raw/
ls data/raw/march-machine-learning-2026 | wc -l   # 35
ls data/raw/kaggle | wc -l                        # 38
ls data/raw/vegas_lines | wc -l                   # 23
```

Use a `/c/...` path if you pass an absolute path to `tar` (a bare `C:` is
read as a remote host). If the tarball itself is damaged:
`git checkout origin/main -- data/training_data.tar.gz`.

Canonical `output/` files restore with `git checkout HEAD -- output/`.
Regeneration commands are in `CLAUDE.md` ("Production pipeline"). Any
new long-running output that another script consumes must be
force-added (`git add -f`) when produced.

## Why this doc exists

`data/` was wiped twice in 2026 (05-02, 05-04) by git-worktree cleanup
that followed Windows directory junctions into the main repo, costing a
3-hour stage-1 regeneration once. The fix was procedural: this project
does not use worktrees (see `CLAUDE.md`). Full incident detail is in git
history for this file.
