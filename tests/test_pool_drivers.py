"""The pool drivers end to end, small, on 2025's bracket and public picks
with synthetic probabilities; and the forecast manifest they check."""
import json

import pandas as pd
import pytest

from src.config import data_path
from src.manifest import read_manifest, write_manifest
from src.pool import run_bracket, run_pick10


@pytest.fixture
def pairwise(tmp_path, make_seeded_pairwise):
    path = tmp_path / "forecast" / "pairwise.csv"
    path.parent.mkdir()
    make_seeded_pairwise([2025]).to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for m in (run_bracket, run_pick10):
        monkeypatch.setattr(m, "SIZES", (25,))
        monkeypatch.setattr(m, "N_SIMS", 100)
        monkeypatch.setattr(m, "N_OPPONENTS", 100)
    monkeypatch.setattr(run_pick10, "TAUS", (2.0,))
    if not data_path("public_picks").exists():
        pytest.skip("supplemental data missing")


def _args(pairwise, out):
    return ["--season", "2025", "--pairwise", str(pairwise), "--out-dir", str(out)]


def test_run_bracket_writes_every_pick(pairwise, tmp_path, capsys):
    out = tmp_path / "pool"
    write_manifest(pairwise, 2025, input_problems={"massey_X": "gone"})
    assert run_bracket.main(_args(pairwise, out)) == 0
    text = capsys.readouterr().out
    assert " over " in text and "WARNING made with massey_X" in text
    files = sorted(p.name for p in out.glob("bracket_*.csv"))
    assert files == ["bracket_25_beaten.csv", "bracket_25_top1.csv", "bracket_25_top3.csv", "bracket_chalk.csv"]
    for name in files:
        sheet = pd.read_csv(out / name, keep_default_na=False)
        assert len(sheet) == 63 and sheet["round"].value_counts().tolist() == [32, 16, 8, 4, 2, 1]
        assert ((sheet["pick"] == sheet["team_a"]) | (sheet["pick"] == sheet["team_b"])).all()
        # every later-round team was picked in the round before
        rounds = [g for _, g in sheet.groupby("round", sort=False)]
        for before, after in zip(rounds, rounds[1:]):
            assert set(after["team_a"]) | set(after["team_b"]) == set(before["pick"])
        assert (sheet["region"] == "").sum() == 3
    assert json.loads((out / "inputs.json").read_text())["forecast"]["season"] == 2025


def test_run_pick10_writes_entries(pairwise, tmp_path, capsys):
    out = tmp_path / "pool"
    assert run_pick10.main(_args(pairwise, out)) == 0
    assert "no manifest" in capsys.readouterr().out
    entries = pd.read_csv(out / "pick10.csv")
    for _, e in entries.groupby(["pool", "tau", "pick"]):
        assert len(e) == 10 and e["team"].is_unique and e.loc[e.seed <= 4, "seed"].is_unique


def test_drivers_need_a_forecast(tmp_path):
    with pytest.raises(FileNotFoundError, match="predict_season"):
        run_bracket.main(_args(tmp_path / "none.csv", tmp_path))


def test_manifest_rejects_another_forecast(pairwise, monkeypatch):
    write_manifest(pairwise, 2025, input_problems={})
    assert read_manifest(pairwise, 2025)["season"] == 2025
    with pytest.raises(ValueError, match="season"):
        read_manifest(pairwise, 2026)
    monkeypatch.setattr("src.manifest.MODEL_VERSION", "other")
    with pytest.raises(ValueError, match="model"):
        read_manifest(pairwise, 2025)
    pairwise.write_text(pairwise.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        read_manifest(pairwise, 2025)
