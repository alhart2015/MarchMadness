"""Saved held-out predictions are reused only when nothing has changed."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.experiments import saved
from src.models.pretrain import ODConfig

CFG = ODConfig()


def _arr():
    return {"season": np.repeat([2030, 2031], 5), "w": np.arange(20.0).reshape(10, 2),
            "view": pd.Series([3, 4], index=pd.MultiIndex.from_tuples([(2030, 1), (2030, 2)]))}


@pytest.fixture
def run(monkeypatch, tmp_path):
    """held_out with a fake network, returning (predictions, folds trained)."""
    calls = []

    def fit(arr, test, seeds, cfg):
        calls.append(test)
        return arr["w"][test, 0] / 100 + seeds[0]
    monkeypatch.setitem(saved.FITS, "od", fit)
    monkeypatch.setitem(saved.FITS, "seq", fit)

    def go(arr=None, kind="od", seeds=(1, 2), cfg=CFG, tests=None):
        calls.clear()
        arr = arr or _arr()
        tests = tests or [arr["season"] == 2030, arr["season"] == 2031]
        return saved.held_out(kind, arr, tests, seeds, cfg, cache=tmp_path), len(calls)
    return go


def test_the_same_call_trains_once(run):
    first, trained = run()
    again, retrained = run()
    assert (trained, retrained) == (2, 0)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_allclose(first, np.arange(0, 20, 2) / 100 + 1)


def _edit(key, at, value):
    arr = _arr()
    arr[key] = arr[key].copy()
    (arr[key].iloc if key == "view" else arr[key])[at] = value
    return arr


@pytest.mark.parametrize("change", [
    dict(kind="seq"), dict(seeds=(1, 3)), dict(seeds=(2, 1)), dict(cfg=replace(CFG, epochs=13)),
    dict(arr=_edit("w", (9, 1), 0.5)), dict(arr=_edit("view", 0, 9)), dict(arr={**_arr(), "lineup": np.ones(3)}),
    dict(tests=[np.arange(10) < 3, np.arange(10) >= 3]),
], ids=["network", "seeds", "seed order", "setting", "input value", "view", "new input", "folds"])
def test_any_change_trains_again(run, change):
    run()
    assert run(**change)[1] == 2


def test_changed_model_code_trains_again(run, monkeypatch, tmp_path):
    code = tmp_path / "model.py"
    monkeypatch.setattr(saved, "CODE", [code])
    code.write_bytes(b"a = 1\n")
    run()
    code.write_bytes(b"a = 1\r\n")  # git may rewrite line endings
    assert run()[1] == 0
    code.write_bytes(b"a = 2\n")
    assert run()[1] == 2


def test_a_game_in_no_fold_raises(run):
    with pytest.raises(ValueError, match="exactly one fold"):
        run(tests=[np.arange(10) < 3])
