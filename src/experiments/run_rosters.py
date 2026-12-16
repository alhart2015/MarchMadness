"""Gate for player rosters (#51) in v7's two regular-season networks.

    python -m src.experiments.run_rosters gate     # held-out regular seasons
    python -m src.experiments.run_rosters parts    # which roster columns matter
    python -m src.experiments.run_rosters loso     # tournament LOSO against v7
    python -m src.experiments.run_rosters forward  # train on seasons <= target only

Season folds and rule are run_sequence's: settings chosen on fold 0, judged on
folds 1-5, where the pair of networks must beat v7's pair by 0.0003 log loss
and 2 standard errors (across seasons) on both seed pairs. "+ lineups" must
beat plain rosters by 2 standard errors on both to be used. Tournaments only
check for harm. Findings: docs/notes/2026-12-16-player-rosters.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.run_pretrain import FORWARD_START, SEED_SETS, _v5_forward, blend, report
from src.experiments.run_sequence import SEED_PAIRS, folds, loss
from src.features.asof import feature_names
from src.features.roster import roster_names
from src.features.stage1 import build_stage1_features
from src.ingest.raw import load_tourney_results
from src.models.loso import default_n_jobs, run_loso
from src.models.pretrain import CONFIG, fit_od, load_training_games, od_pairs, tourney_view
from src.models.sequence import SEQ_CONFIG, fit_sequence, sequence_arrays
from src.models.stage1 import load_params_by_season, v5_model

THIS_SEASON = ["r_star", "r_depth", "r_shift", "r_absent", "r_absent_rate"]
TRANSFERS = ["r_transfer", "r_tr_off", "r_tr_def", "r_tr_rate"]


def load():
    """{setup: (arrays, Selection Sunday inputs)}; v7 has no roster columns."""
    games, ratings, players = load_training_games()
    plain = ratings.drop(columns=roster_names())
    view = tourney_view(ratings)
    rosters = sequence_arrays(games, ratings)
    return {"v7": (sequence_arrays(games, plain), tourney_view(plain)), "rosters": (rosters, view),
            "rosters + lineups": (sequence_arrays(games, ratings, players), view)}


def half(p, q):
    logit = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-(logit(p) + logit(q)) / 2))


def held_out(season, fit):
    p = np.zeros(len(season))
    for te in folds(season):
        p[te] = fit(te)
    return p


def od_held_out(arr, seeds):
    return held_out(arr["season"], lambda te: fit_od(arr, ~te, seeds, CONFIG).margin(
        arr["w"][te], arr["l"][te], arr["site"][te])[1])


def show(tag, p, base, arr):
    season, d = arr["season"], loss(p) - loss(base)
    judged, late = ~folds(season)[0], arr["day"] >= 100
    by = pd.Series(d[judged]).groupby(season[judged]).mean()
    has = judged & (season >= 2006)
    print(f"{tag:34s} {d[judged].mean():+.5f} (se {by.std() / len(by) ** .5:.5f}), better in "
          f"{(by < 0).sum()}/{len(by)} | 2006 on {d[has].mean():+.5f}, day >= 100 {d[has & late].mean():+.5f} "
          f"| 2021 on {d[judged & (season >= 2021)].mean():+.5f}", flush=True)


def gate(setups):
    arr0 = setups["v7"][0]
    for seeds in SEED_PAIRS:
        print(f"== seeds {seeds}", flush=True)
        od = {k: od_held_out(setups[k][0], seeds) for k in ("v7", "rosters")}
        seq = {k: held_out(arr["season"], lambda te: fit_sequence(arr, ~te, seeds, SEQ_CONFIG).win_prob(
            np.flatnonzero(te), arr["site"])) for k, (arr, _) in setups.items()}
        pair = {k: half(od["v7" if k == "v7" else "rosters"], s) for k, s in seq.items()}
        print(f"v7 pair LL {loss(pair['v7'])[~folds(arr0['season'])[0]].mean():.5f}")
        show("offense/defense network", od["rosters"], od["v7"], arr0)
        for k in ("rosters", "rosters + lineups"):
            show(f"sequence network, {k}", seq[k], seq["v7"], arr0)
            show(f"pair, {k}", pair[k], pair["v7"], arr0)
        show("pair, lineups against rosters", pair["rosters + lineups"], pair["rosters"], arr0)


def parts(setups):
    """The offense/defense network with some roster columns blanked."""
    names = feature_names() + roster_names()
    last = [c for c in roster_names() if c not in THIS_SEASON + ["r_known"]]
    for seeds in SEED_PAIRS:
        print(f"== seeds {seeds}", flush=True)
        base = od_held_out(setups["v7"][0], seeds)
        for tag, drop in {"all": [], "no transfer columns": TRANSFERS, "only last season": THIS_SEASON,
                          "only this season": last,
                          "only absences": last + ["r_star", "r_depth", "r_shift"]}.items():
            arr = dict(setups["rosters"][0])
            at = [names.index(c) for c in drop]
            for side in ("w", "l"):
                arr[side] = arr[side].copy()
                arr[side][:, at] = 0.0
            show(tag, od_held_out(arr, seeds), base, arr)


def compare(v5, od, seq, results):
    base = report("v7", blend(v5, blend(od["v7"], seq["v7"], 1 / 2), 1 / 3), results)
    for k in ("rosters", "rosters + lineups"):
        report(k, blend(v5, blend(od["rosters"], seq[k], 1 / 2), 1 / 3), results, base)


def loso(setups, fs, results):
    params = load_params_by_season(Path("output/v7_loso_params_by_season.json").read_text())
    for name, seeds in SEED_SETS.items():
        print(f"== LOSO, seed set {name}", flush=True)
        v5 = run_loso(fs, v5_model(seeds=seeds, params_by_season=params), verbose=False,
                      n_jobs=default_n_jobs(len(params))).pairwise
        every = np.ones(len(setups["v7"][0]["season"]), bool)
        od = {k: od_pairs(fit_od(setups[k][0], every, seeds, CONFIG), setups[k][1], v5) for k in ("v7", "rosters")}
        seq = {k: fit_sequence(arr, every, seeds, SEQ_CONFIG).pairs(arr, v5) for k, (arr, _) in setups.items()}
        compare(v5, od, seq, results)


def forward(setups, fs, results):
    targets = [int(s) for s in sorted(fs.tourney["Season"].unique()) if s >= FORWARD_START]
    for name, seeds in SEED_SETS.items():
        print(f"== forward only, seed set {name}", flush=True)
        with ProcessPoolExecutor(default_n_jobs(len(targets))) as pool:
            v5 = pd.concat(pool.map(_v5_forward, [(fs, t, seeds) for t in targets]), ignore_index=True)

        def each(arr, f):
            return pd.concat([f(arr["season"] <= t, v5[v5.season == t]) for t in targets], ignore_index=True)
        od = {k: each(setups[k][0], lambda m, pr: od_pairs(fit_od(setups[k][0], m, seeds, CONFIG), setups[k][1], pr))
              for k in ("v7", "rosters")}
        seq = {k: each(arr, lambda m, pr: fit_sequence(arr, m, seeds, SEQ_CONFIG).pairs(arr, pr))
               for k, (arr, _) in setups.items()}
        compare(v5, od, seq, results)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["gate", "parts", "loso", "forward"])
    what = p.parse_args(argv).what
    setups = load()
    if what in ("gate", "parts"):
        {"gate": gate, "parts": parts}[what](setups)
    else:
        {"loso": loso, "forward": forward}[what](setups, build_stage1_features(verbose=False), load_tourney_results())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
