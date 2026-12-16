"""Gate for the game-sequence network (#69 idea 4) against v6's network.

    python -m src.experiments.run_sequence tune   # per-epoch curves on season fold 0
    python -m src.experiments.run_sequence gate   # SETUPS on every fold

Regular-season games only. Setups are tuned on fold 0 and judged on folds
1-5. Rule, set before any run: beat CONFIG by 0.0003 log loss and 2 standard
errors (across seasons) on both seed pairs, or no tournament is scored.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from src.features.asof import build, load_games
from src.models.pretrain import CONFIG, fit_od
from src.models.sequence import SeqConfig, fit_sequence, sequence_arrays

N_FOLDS = 6
SEED_PAIRS = ((42, 43), (47, 48))
BASE = SeqConfig(epochs=20)
TUNE = {
    "games + ratings": BASE,
    "games + ratings, dropout .3": replace(BASE, dropout=0.3, game_dropout=0.2),
    "games + ratings, wide": replace(BASE, width=128, layers=3, heads=8),
    "games only": replace(BASE, ratings=False),
}
# Fixed after tune, before gate: 20 epochs, the wide network dropped, and a
# control that cannot see when each game was played.
SETUPS = {
    **{k: v for k, v in TUNE.items() if "wide" not in k},
    "games + ratings, no order": replace(BASE, order=False),
}


def folds(season):
    seasons = np.unique(season)
    return [np.isin(season, seasons[i::N_FOLDS]) for i in range(N_FOLDS)]


def loss(p):
    return -np.log(np.clip(p, 1e-6, 1))


def tune(arr):
    te = folds(arr["season"])[0]
    at = np.flatnonzero(te)
    base = fit_od(arr, ~te, (42, 43), CONFIG)
    for k in (0, 1):
        one = type(base)([base.nets[k]], base.scaler, base.device)
        print(f"v6 network, one seed: {loss(one.margin(arr['w'][te], arr['l'][te], arr['site'][te])[1]).mean():.5f}")
    for tag, cfg in TUNE.items():
        t0, curve = time.time(), []
        fit_sequence(arr, ~te, (42,), cfg, on_epoch=lambda ep, f: curve.append(
            loss(f.win_prob(at, arr["site"])).mean()))
        print(f"{tag:30s} {time.time() - t0:4.0f}s " + " ".join(f"{x:.4f}" for x in curve), flush=True)


def gate(arr):
    parts, season = folds(arr["season"]), arr["season"]
    judged, late = ~parts[0], arr["day"] >= 100

    def held_out(fit):
        p = np.zeros(len(season))
        for te in parts:
            p[te] = fit(te)
        return p

    for seeds in SEED_PAIRS:
        base_p = held_out(lambda te: fit_od(arr, ~te, seeds, CONFIG).margin(
            arr["w"][te], arr["l"][te], arr["site"][te])[1])
        base = loss(base_p)
        print(f"== seeds {seeds}: v6 network LL {base[judged].mean():.5f}, all folds {base.mean():.5f}", flush=True)

        def show(tag, p):
            d = loss(p) - base
            by = pd.Series(d[judged]).groupby(season[judged]).mean()
            print(f"{tag:30s} {d[judged].mean():+.5f} (se {by.std() / len(by) ** .5:.5f}), better in "
                  f"{(by < 0).sum()}/{len(by)} | day >= 100 {d[judged & late].mean():+.5f} "
                  f"| all folds {d.mean():+.5f}", flush=True)

        logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        more = held_out(lambda te: fit_od(arr, ~te, [s + 10 for s in seeds], CONFIG).margin(
            arr["w"][te], arr["l"][te], arr["site"][te])[1])
        show("v6 network, four seeds", (base_p + more) / 2)
        for tag, cfg in SETUPS.items():
            p = held_out(lambda te: fit_sequence(arr, ~te, seeds, cfg).win_prob(np.flatnonzero(te), arr["site"]))
            show(tag, p)
            show("  half with v6 network", 1 / (1 + np.exp(-(logit(p) + logit(base_p)) / 2)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["tune", "gate"])
    args = p.parse_args(argv)
    games = load_games()
    arr = sequence_arrays(games, build(games))
    {"tune": tune, "gate": gate}[args.what](arr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
