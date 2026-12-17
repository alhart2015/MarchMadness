"""Gate for the game-sequence network (#69 idea 4) against v6's network.

    python -m src.experiments.run_sequence tune   # per-epoch curves on season fold 0
    python -m src.experiments.run_sequence gate   # SETUPS on every fold
    python -m src.experiments.run_sequence loso     # tournament LOSO against v6
    python -m src.experiments.run_sequence forward  # train on seasons <= target only

tune and gate read regular-season games only. Setups are tuned on fold 0 and judged on folds
1-5. Rule, set before any run: beat CONFIG by 0.0003 log loss and 2 standard
errors (across seasons) on both seed pairs, or no tournament is scored.
Findings: docs/notes/2026-12-16-sequence-model.md.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.run_pretrain import FORWARD_START, SEED_SETS, _v5_forward, blend, report
from src.features.asof import build, load_games
from src.features.stage1 import build_stage1_features
from src.ingest.raw import load_tourney_results
from src.models.loso import default_n_jobs, run_loso
from src.models.pretrain import CONFIG, fit_od, od_pairs, tourney_view
from src.models.sequence import SEQ_CONFIG, SeqConfig, fit_sequence, sequence_arrays
from src.models.stage1 import load_params_by_season, v5_model

# Scored on tournaments, named before the first tournament run: the third
# member of v6 becomes a half-half logit blend of its network and this one,
# still at weight 1/3. The first passed the gate by the most; it is v7.
CANDIDATES = ("games only", "games + ratings")
N_FOLDS = 6
SEED_PAIRS = ((42, 43), (47, 48))
BASE = SeqConfig(epochs=20)
TUNE = {
    "games + ratings": BASE,
    "games + ratings, dropout .3": replace(BASE, dropout=0.3, game_dropout=0.2),
    "games + ratings, wide": replace(BASE, width=128, layers=3, heads=8),
    "games only": SEQ_CONFIG,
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


def compare(v5, od, seq, results):
    """v6 and v6 with each candidate; differences are against v6."""
    base = report("v6", blend(v5, od, 1 / 3), results)
    for tag, s in seq.items():
        both = blend(od, s, 1 / 2)
        report(f"{tag}: alone", s, results, base)
        report(f"{tag}: half of third", blend(v5, both, 1 / 3), results, base)


def loso(arr, view, fs, results):
    params = load_params_by_season(Path("output/v8_loso_params_by_season.json").read_text())
    every = np.ones(len(arr["season"]), bool)
    for name, seeds in SEED_SETS.items():
        print(f"== LOSO, seed set {name}", flush=True)
        v5 = run_loso(fs, v5_model(seeds=seeds, params_by_season=params), verbose=False,
                      n_jobs=default_n_jobs(len(params))).pairwise
        od = od_pairs(fit_od(arr, every, seeds, CONFIG), view, v5)
        compare(v5, od, {c: fit_sequence(arr, every, seeds, SETUPS[c]).pairs(arr, v5)
                              for c in CANDIDATES}, results)


def forward(arr, view, fs, results):
    targets = [int(s) for s in sorted(fs.tourney["Season"].unique()) if s >= FORWARD_START]
    for name, seeds in SEED_SETS.items():
        print(f"== forward only, seed set {name}", flush=True)
        with ProcessPoolExecutor(default_n_jobs(len(targets))) as pool:
            v5 = pd.concat(pool.map(_v5_forward, [(fs, t, seeds) for t in targets]), ignore_index=True)
        each = lambda f: pd.concat([f(arr["season"] <= t, v5[v5.season == t]) for t in targets], ignore_index=True)
        od = each(lambda m, pr: od_pairs(fit_od(arr, m, seeds, CONFIG), view, pr))
        compare(v5, od, {c: each(lambda m, pr: fit_sequence(arr, m, seeds, SETUPS[c]).pairs(arr, pr))
                              for c in CANDIDATES}, results)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["tune", "gate", "loso", "forward"])
    args = p.parse_args(argv)
    games = load_games()
    ratings = build(games)
    arr = sequence_arrays(games, ratings)
    if args.what in ("tune", "gate"):
        {"tune": tune, "gate": gate}[args.what](arr)
        return 0
    {"loso": loso, "forward": forward}[args.what](
        arr, tourney_view(ratings), build_stage1_features(verbose=False), load_tourney_results())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
