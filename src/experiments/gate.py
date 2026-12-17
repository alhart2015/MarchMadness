"""The standard gate for a change to the regular-season networks (2026-12-17).

    from src.experiments.gate import compare
    compare(arr, (V8_CONFIG, V8_SEQ_CONFIG), {"candidate": (od_cfg, seq_cfg)})

Each season from FIRST on is predicted by networks trained only on earlier
seasons, as a forecast is. The interleaved season folds that gated v7 to v9
(run_sequence.folds) also train on later seasons: v9 passed them and failed
this (docs/notes/2026-12-17-past-only-gate.md). Choose settings on TUNED_ON;
judge on the other seasons. Rule: there the candidate's pair must beat
production's by MIN_GAIN log loss and 2 standard errors (across seasons), and
must not be worse on average from RECENT on (the transfer-portal and NIL era),
on both seed pairs. Tournaments stay a check for harm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.experiments.saved import held_out

FIRST = 2013  # ten earlier seasons to train on
TUNED_ON = (2014, 2018, 2022)
SEED_PAIRS = ((42, 43), (47, 48))
MIN_GAIN = 0.0003
RECENT = 2021  # judged seasons from here on must not get worse on average (user, 2026-12-17)


def loss(p):
    return -np.log(np.clip(p, 1e-6, 1))


def half(p, q):
    """The pair: a half-half logit blend of two networks' probabilities."""
    logit = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-(logit(p) + logit(q)) / 2))


def judged(season) -> list[int]:
    return [int(s) for s in np.unique(season) if s >= FIRST and s not in TUNED_ON]


def past_only(season, seasons):
    """Test masks, one per season, and train masks of the seasons before each."""
    return [season == s for s in seasons], [season < s for s in seasons]


def pair(arr, seasons, seeds, od_cfg, seq_cfg) -> dict:
    """Past-only predictions of both networks and of their pair."""
    tests, trains = past_only(arr["season"], seasons)
    p = {kind: held_out(kind, arr, tests, seeds, cfg, trains=trains)
         for kind, cfg in (("od", od_cfg), ("seq", seq_cfg))}
    return {**p, "PAIR": half(p["od"], p["seq"])}


def verdict(p, base, arr, seasons) -> tuple[float, float, bool]:
    """Change in log loss over the seasons' games, its standard error across
    seasons, and whether it clears the rule: better by MIN_GAIN and 2 se, and
    not worse over the seasons from RECENT on."""
    m = np.isin(arr["season"], seasons)
    d = (loss(p) - loss(base))[m]
    by = pd.Series(d).groupby(arr["season"][m]).mean()
    se = float(by.std() / len(by) ** .5)
    recent = arr["season"][m] >= RECENT
    holds = not recent.any() or d[recent].mean() <= 0
    return float(d.mean()), se, bool(d.mean() <= -MIN_GAIN and -d.mean() >= 2 * se and holds)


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


def compare(arr, base_cfgs, candidates: dict, seasons=None) -> dict[str, bool]:
    """Each candidate (od config, seq config) against base_cfgs, on both seed
    pairs; returns which passed on both."""
    seasons = judged(arr["season"]) if seasons is None else list(seasons)
    m = np.isin(arr["season"], seasons)
    passed = dict.fromkeys(candidates, True)
    for seeds in SEED_PAIRS:
        base = pair(arr, seasons, seeds, *base_cfgs)
        print(f"== seeds {seeds}, seasons {seasons}: base pair LL {loss(base['PAIR'][m]).mean():.5f}", flush=True)
        confidence("base", base["PAIR"], arr, m)
        for name, cfgs in candidates.items():
            p = pair(arr, seasons, seeds, *cfgs)
            for kind in p:
                show(f"{name}: {kind}", p[kind], base[kind], arr, m)
            confidence(name, p["PAIR"], arr, m)
            passed[name] &= verdict(p["PAIR"], base["PAIR"], arr, seasons)[2]
    for name, ok in passed.items():
        print(f"{name}: {'PASSES' if ok else 'fails'} the gate", flush=True)
    return passed
