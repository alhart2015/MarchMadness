"""Gate for counting recent seasons more in v9's regular-season networks (#69).

    python -m src.experiments.run_recent tune   # 2014, 2018, 2022: choose the half-life
    python -m src.experiments.run_recent gate   # the other seasons of 2013-2026
    python -m src.experiments.run_recent v8     # v9 against v8, same forward-only test
    python -m src.experiments.run_recent older  # v7 against v6, v8 against v7

Each season's regular-season games are predicted by networks trained only on
earlier seasons, as a forecast is: the usual season folds also train on later
ones, which would hide what this is about. Rule, set before any run: on the
judged seasons the pair must beat v9's pair by 0.0003 log loss and 2 standard
errors (across seasons) on both seed pairs.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from src.experiments.run_march import load
from src.experiments.run_rosters import half, load as load_versions
from src.experiments.run_sequence import SEED_PAIRS, loss
from src.experiments.saved import held_out
from src.models.pretrain import CONFIG, V8_CONFIG
from src.models.sequence import SEQ_CONFIG, V8_SEQ_CONFIG

FIRST = 2013  # ten earlier seasons to train on
TUNED_ON = (2014, 2018, 2022)
HALF_LIVES = (1.5, 2, 3, 6, 12)
CHOSEN = 3  # fixed after tune, before gate: 2 was as good for the pair, worse for "od"


def show(tag, p, base, arr, m):
    season, d, line = arr["season"], loss(p) - loss(base), f"{tag:28s}"
    for name, k in (("all", m), ("day >= 100", m & (arr["day"] >= 100)), ("2021 on", m & (season >= 2021))):
        by = pd.Series(d[k]).groupby(season[k]).mean()
        line += (f" | {name} {d[k].mean():+.5f} (se {by.std() / len(by) ** .5:.5f}, "
                 f"{(by < 0).sum()}/{len(by)})")
    print(line, flush=True)


def confidence(tag, p, arr, m):
    """How much more often favorites win than predicted, late in the season."""
    k = m & (arr["day"] >= 100)
    gap = pd.Series((p[k] > 0.5) - np.maximum(p[k], 1 - p[k])).groupby(arr["season"][k]).mean()
    print(f"{tag:28s} favorites won minus predicted, day >= 100: {gap.mean():+.4f}, 2021 on "
          f"{gap[gap.index >= 2021].mean():+.4f}", flush=True)


def run(arr, seasons, half_lives, seeds):
    season = arr["season"]
    tests, trains = [season == s for s in seasons], [season < s for s in seasons]
    m = np.isin(season, seasons)

    def pair(h):
        p = {k: held_out(k, arr, tests, seeds, replace(cfg, season_half_life=h), trains=trains)
             for k, cfg in (("od", CONFIG), ("seq", SEQ_CONFIG))}
        return {**p, "PAIR": half(p["od"], p["seq"])}
    base = pair(None)
    print(f"== seeds {seeds}, seasons {seasons}: v9 pair LL {loss(base['PAIR'][m]).mean():.5f}", flush=True)
    confidence("v9 pair", base["PAIR"], arr, m)
    for h in half_lives:
        p = pair(h)
        for k in p:
            show(f"half-life {h}: {k}", p[k], base[k], arr, m)
        confidence(f"half-life {h}", p["PAIR"], arr, m)


def versions(arr, seasons):
    """v9 passed a gate that trains on later seasons too. Does it beat v8
    when both see only the past?"""
    season = arr["season"]
    tests, trains = [season == s for s in seasons], [season < s for s in seasons]
    m = np.isin(season, seasons)
    for seeds in SEED_PAIRS:
        out = {}
        for name, cfgs in (("v8", (V8_CONFIG, V8_SEQ_CONFIG)), ("v9", (CONFIG, SEQ_CONFIG))):
            p = {k: held_out(k, arr, tests, seeds, cfg, trains=trains) for k, cfg in zip(("od", "seq"), cfgs)}
            out[name] = {**p, "PAIR": half(p["od"], p["seq"])}
        print(f"== seeds {seeds}, seasons {seasons}", flush=True)
        for k in ("od", "seq", "PAIR"):
            show(f"v9 against v8: {k}", out["v9"][k], out["v8"][k], arr, m)
        d = loss(out["v9"]["PAIR"]) - loss(out["v8"]["PAIR"])
        print("by season", {s: round(float(d[season == s].mean()), 4) for s in seasons})
        for name in out:
            confidence(name, out[name]["PAIR"], arr, m)


def older(setups, seasons):
    """The same question for the game-sequence network and player rosters."""
    arr = setups["v7"][0]
    season = arr["season"]
    tests, trains = [season == s for s in seasons], [season < s for s in seasons]
    m = np.isin(season, seasons)
    for seeds in SEED_PAIRS:
        fit = lambda kind, a, cfg: held_out(kind, a, tests, seeds, cfg, trains=trains)
        v6 = fit("od", arr, V8_CONFIG)
        v7 = half(v6, fit("seq", arr, V8_SEQ_CONFIG))
        full = setups["rosters + lineups"][0]
        v8 = half(fit("od", full, V8_CONFIG), fit("seq", full, V8_SEQ_CONFIG))
        print(f"== seeds {seeds}, seasons {seasons}", flush=True)
        for tag, p, base in (("v7 against v6", v7, v6), ("v8 against v7", v8, v7)):
            show(tag, p, base, arr, m)
        for tag, p in (("v6", v6), ("v7", v7), ("v8", v8)):
            confidence(tag, p, arr, m)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["tune", "gate", "v8", "older"])
    what = p.parse_args(argv).what
    if what == "older":
        setups = load_versions()
        older(setups, [int(s) for s in np.unique(setups["v7"][0]["season"]) if s >= FIRST])
        return 0
    arr = load()
    if what == "tune":
        run(arr, list(TUNED_ON), HALF_LIVES, SEED_PAIRS[0])
        return 0
    seasons = [int(s) for s in np.unique(arr["season"]) if s >= FIRST and s not in TUNED_ON]
    if what == "v8":
        versions(arr, sorted(seasons + list(TUNED_ON)))
        return 0
    for seeds in SEED_PAIRS:
        run(arr, seasons, [CHOSEN], seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
