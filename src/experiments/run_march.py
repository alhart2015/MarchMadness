"""Gate for two changes to v8's regular-season networks (#69).

    python -m src.experiments.run_march tune   # season fold 0: choose the settings
    python -m src.experiments.run_march gate   # folds 1-5: SETUPS against v8

March weights: late and neutral-site games count more in training. Judged on
games from day 100 on, because it trades away some accuracy early on.
Spread: each game gets its own spread. Judged on every game.
Rule, set before any run: the pair of networks must beat v8's pair by 0.0003
log loss and 2 standard errors (across seasons) on both seed pairs. Added
after tune, before gate: the spread must also not be worse from 2013 on, since
on fold 0 it mostly raised confidence, which helped 2003 and hurt 2021.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from src.experiments.run_rosters import half
from src.experiments.run_sequence import SEED_PAIRS, folds, loss
from src.experiments.saved import FITS, held_out
from src.models.pretrain import V8_CONFIG as CONFIG, load_training_games
from src.models.sequence import V8_SEQ_CONFIG as SEQ_CONFIG, sequence_arrays

NETS = {"od": CONFIG, "seq": SEQ_CONFIG}
LATE = 100
TUNE = {
    "late 60": dict(late_half_life=60),
    "late 30": dict(late_half_life=30),
    "neutral 2": dict(neutral_weight=2),
    "neutral 4": dict(neutral_weight=4),
    "late 60, neutral 2": dict(late_half_life=60, neutral_weight=2),
    "spread from margins": dict(spread="margin"),
    "spread from wins": dict(spread="win"),
    "spread from wins, 3": dict(spread="win", win_weight=3.0),
}
# Fixed after tune, before gate.
MARCH, SPREAD = dict(late_half_life=60, neutral_weight=2), dict(spread="win")
SETUPS = {"march weights": MARCH, "spread from wins": SPREAD, "both": {**MARCH, **SPREAD}}


def load():
    games, ratings, players = load_training_games()
    return sequence_arrays(games, ratings, players)


def show(tag, p, base, arr, judged):
    """Change in log loss on all judged games, the late ones, and the late
    neutral-site ones, each with its standard error across seasons."""
    d, season, line = loss(p) - loss(base), arr["season"], f"{tag:26s}"
    late = arr["day"] >= LATE
    for name, m in (("all", judged), (f"day >= {LATE}", judged & late), ("late neutral", judged & late & (arr["site"] == 0)),
                    ("2013 on", judged & (season >= 2013))):
        by = pd.Series(d[m]).groupby(season[m]).mean()
        line += (f" | {name} {d[m].mean():+.5f} (se {by.std() / len(by) ** .5:.5f}, "
                 f"{(by < 0).sum()}/{len(by)}, n {m.sum()})")
    print(line, flush=True)


def compare(setups, predict, arr, judged):
    base = {k: predict(k, cfg) for k, cfg in NETS.items()}
    print(f"v8 pair LL {loss(half(base['od'], base['seq']))[judged].mean():.5f}", flush=True)
    for tag, change in setups.items():
        p = {k: predict(k, replace(cfg, **change)) for k, cfg in NETS.items()}
        for k, name in (("od", "offense/defense"), ("seq", "sequence")):
            show(f"{tag}: {name}", p[k], base[k], arr, judged)
        show(f"{tag}: PAIR", half(p["od"], p["seq"]), half(base["od"], base["seq"]), arr, judged)


def tune(arr):
    te = folds(arr["season"])[0]

    def predict(kind, cfg):
        p = np.full(len(te), 0.5)
        p[te] = FITS[kind](arr, ~te, te, SEED_PAIRS[0], cfg)
        return p
    compare(TUNE, predict, arr, te)


def gate(arr):
    parts = folds(arr["season"])
    for seeds in SEED_PAIRS:
        print(f"== seeds {seeds}", flush=True)
        compare(SETUPS, lambda kind, cfg: held_out(kind, arr, parts, seeds, cfg), arr, ~parts[0])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["tune", "gate"])
    {"tune": tune, "gate": gate}[p.parse_args(argv).what](load())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
