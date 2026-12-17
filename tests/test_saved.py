"""Saved held-out predictions are reused only when nothing has changed."""
from dataclasses import replace
from pathlib import Path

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

    def fit(arr, train, test, seeds, cfg):
        calls.append(test)
        return arr["w"][test, 0] / 100 + seeds[0]
    monkeypatch.setitem(saved.FITS, "od", fit)
    monkeypatch.setitem(saved.FITS, "seq", fit)

    def go(arr=None, kind="od", seeds=(1, 2), cfg=CFG, tests=None, trains=None):
        calls.clear()
        arr = arr or _arr()
        tests = tests or [arr["season"] == 2030, arr["season"] == 2031]
        return saved.held_out(kind, arr, tests, seeds, cfg, cache=tmp_path, trains=trains), len(calls)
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


def test_changed_code_trains_again(run, monkeypatch):
    run()
    monkeypatch.setattr(saved, "CODE_ID", "other")
    assert run()[1] == 2


def test_code_id_follows_contents_but_not_line_endings(tmp_path):
    code = tmp_path / "model.py"
    ids = []
    for text in (b"a = 1\n", b"a = 1\r\n", b"a = 2\n"):
        code.write_bytes(text)
        ids.append(saved._code_id([code]))
    assert ids[0] == ids[1] != ids[2]
    assert Path(saved.__file__).resolve() in saved.CODE  # its own fit calls count too


def test_editing_files_during_a_run_does_not_relabel_its_predictions(run, monkeypatch, tmp_path):
    """The networks in memory are still the old ones."""
    edited = tmp_path / "model.py"
    edited.write_bytes(b"new code\n")
    run()
    monkeypatch.setattr(saved, "CODE", [edited])
    assert run()[1] == 0


def test_a_game_in_no_fold_raises(run):
    with pytest.raises(ValueError, match="exactly one fold"):
        run(tests=[np.arange(10) < 3])


def test_forward_folds_train_on_their_own_mask(run):
    first = np.arange(10) < 5
    p, trained = run(tests=[~first], trains=[first])
    assert trained == 1 and np.isnan(p[first]).all() and not np.isnan(p[~first]).any()
    assert run(tests=[~first], trains=[np.arange(10) < 4])[1] == 1  # other training games
    assert run(tests=[~first], trains=[first])[1] == 0
    with pytest.raises(ValueError, match="trained on"):
        run(tests=[~first], trains=[np.arange(10) < 6])
