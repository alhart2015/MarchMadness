"""Parallel lab runs for tuned XGB (one process per holdout)."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

_LAB = None


def _init():
    global _LAB
    from src.experiments.check_lab import get_lab
    _LAB = get_lab()


def _one(args):
    holdout, split_kw, seeds, trials = args
    from src.models.stage1 import Stage1XGB
    tr = _LAB.train_split(holdout, **split_kw)
    a, b, Xte = _LAB.field_pairs(holdout, tr.medians)
    cols = [f"f{i}" for i in range(tr.X.shape[1])]
    m = Stage1XGB(seeds=seeds, tune_trials=trials, n_threads=2)
    fit = m.fit(pd.DataFrame(tr.X, columns=cols), pd.Series(tr.y), tr.w, tr.season, holdout)
    p = fit.predict_proba(pd.DataFrame(Xte, columns=cols))[:, 1]
    return pd.DataFrame({"season": holdout, "team_a": a, "team_b": b, "p_a_wins": p}), m.tuned_params_


def tuned_xgb(lab, split_kw, seeds, trials=30, jobs=22):
    args = [(h, split_kw, list(seeds), trials) for h in lab.holdouts()]
    with ProcessPoolExecutor(jobs, initializer=_init) as ex:
        res = list(ex.map(_one, args))
    params = {k: v for _, p in res for k, v in p.items()}
    return pd.concat([r for r, _ in res], ignore_index=True), params
