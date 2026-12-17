"""Held-out predictions of the regular-season networks, saved between runs.

An experiment compares a new setup with the current one, whose predictions do
not change from run to run. held_out() trains only what it has not trained
before: a saved fold is reused when everything its predictions depend on is
the same (_key), and anything else is trained again. Files are in
data/cache/held_out (not in git); deleting them is always safe.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import ROOT
from src.models.mlp import default_device
from src.models.pretrain import fit_od
from src.models.sequence import fit_sequence

CACHE = ROOT / "data" / "cache" / "held_out"
# Code between the arrays and the predictions. How the arrays themselves were
# made needs no entry: their contents are part of the key.
CODE = [ROOT / "src" / p for p in ("models/pretrain.py", "models/sequence.py", "models/mlp.py",
                                   "features/asof.py", "features/roster.py", "experiments/saved.py")]


def _code_id(paths=None) -> str:
    h = hashlib.blake2b(digest_size=16)
    for path in paths or CODE:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


# Read once, next to the imports above: a long run keeps using the code it
# started with, even if the files are edited or the branch switched meanwhile.
CODE_ID = _code_id()


def _od(arr, train, test, seeds, cfg):
    return fit_od(arr, train, seeds, cfg).margin(arr["w"][test], arr["l"][test], arr["site"][test])[1]


def _seq(arr, train, test, seeds, cfg):
    return fit_sequence(arr, train, seeds, cfg).win_prob(np.flatnonzero(test), arr["site"])


FITS = {"od": _od, "seq": _seq}


def _update(h, name: str, value) -> None:
    if isinstance(value, pd.Series):
        value = np.column_stack([value.index.to_frame().to_numpy(), value.to_numpy()])
    value = np.ascontiguousarray(value)
    if value.dtype == object:
        raise TypeError(f"{name}: cannot identify an object array by its contents")
    h.update(f"{name} {value.dtype.str} {value.shape}".encode())
    h.update(value.data)


def _common(arr: dict) -> "hashlib.blake2b":
    """Data, code and environment: what all folds of one call share."""
    h = hashlib.blake2b(digest_size=16)
    for name in sorted(arr):
        _update(h, name, arr[name])
    dev = torch.device(default_device())
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    h.update(f"{CODE_ID} {torch.__version__} {np.__version__} {gpu}".encode())
    return h


def _key(common, kind: str, train, test, seeds, cfg) -> str:
    h = common.copy()
    h.update(f"{kind} {[int(s) for s in seeds]} {cfg!r}".encode())
    _update(h, "train", train)
    _update(h, "test", test)
    return h.hexdigest()


def held_out(kind: str, arr: dict, tests, seeds, cfg, cache: Path | None = None, trains=None) -> np.ndarray:
    """P(the winner wins) for every game, each fold (a mask in `tests`)
    predicted by a FITS[kind] network trained on the other games, or, given
    `trains`, on that mask; then games in no fold are NaN."""
    cache = cache or CACHE
    times = np.sum(tests, axis=0)
    if (times > 1).any() or (trains is None and (times == 0).any()):
        raise ValueError("every game must be in exactly one fold")
    trains = [~test for test in tests] if trains is None else trains
    if any((train & test).any() for train, test in zip(trains, tests, strict=True)):
        raise ValueError("a fold is tested on games it trained on")
    p, common, reused = np.full(len(arr["season"]), np.nan), _common(arr), 0
    for train, test in zip(trains, tests):
        path = cache / f"{kind}_{_key(common, kind, train, test, seeds, cfg)}.npy"
        if path.exists():
            p[test] = np.load(path)
            reused += 1
            continue
        p[test] = FITS[kind](arr, train, test, seeds, cfg)
        cache.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with open(part, "wb") as f:  # an interrupted run leaves no half file
            np.save(f, p[test])
        part.replace(path)
    if reused:
        print(f"  ({kind}, seeds {list(seeds)}: {reused} of {len(tests)} folds reused)", flush=True)
    return p
