"""Gate for counting recent seasons more in v9's regular-season networks (#69).

    python -m src.experiments.run_recent tune   # 2014, 2018, 2022: choose the half-life
    python -m src.experiments.run_recent gate   # the other seasons of 2013-2026
    python -m src.experiments.run_recent v8     # v9 against v8, same forward-only test
    python -m src.experiments.run_recent older  # v7 against v6, v8 against v7

Each season's regular-season games are predicted by networks trained only on
earlier seasons, as a forecast is: the usual season folds also train on later
ones, which would hide what this is about. Rule, set before any run: on the
judged seasons the pair must beat v9's pair by 0.0003 log loss and 2 standard
errors (across seasons) on both seed pairs. It failed, and v9 itself failed
this test against v8 (docs/notes/2026-12-17-past-only-gate.md); the test is now
the standard gate, src.experiments.gate.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from src.experiments.gate import FIRST, SEED_PAIRS, TUNED_ON, confidence, half, loss, past_only, show
from src.experiments.run_march import load
from src.experiments.run_rosters import load as load_versions
from src.experiments.saved import held_out
from src.models.pretrain import V8_CONFIG, V9_CONFIG
from src.models.sequence import V8_SEQ_CONFIG, V9_SEQ_CONFIG

HALF_LIVES = (1.5, 2, 3, 6, 12)
CHOSEN = 3  # fixed after tune, before gate: 2 was as good for the pair, worse for "od"



def run(arr, seasons, half_lives, seeds):
    season = arr["season"]
    tests, trains = past_only(season, seasons)
    m = np.isin(season, seasons)

    def pair(h):
        p = {k: held_out(k, arr, tests, seeds, replace(cfg, season_half_life=h), trains=trains)
             for k, cfg in (("od", V9_CONFIG), ("seq", V9_SEQ_CONFIG))}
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
    tests, trains = past_only(season, seasons)
    m = np.isin(season, seasons)
    for seeds in SEED_PAIRS:
        out = {}
        for name, cfgs in (("v8", (V8_CONFIG, V8_SEQ_CONFIG)), ("v9", (V9_CONFIG, V9_SEQ_CONFIG))):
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
    tests, trains = past_only(season, seasons)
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
