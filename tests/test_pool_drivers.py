"""The pool drivers end to end, small, on 2025's bracket and public picks
with synthetic probabilities; and the forecast manifest they check."""
import json

import pandas as pd
import pytest

from src.config import data_path
from src.ingest.raw import load_tourney_results
from src.manifest import read_manifest, write_manifest
from src.models.stage1 import STAGE1_SEEDS, TUNE_TRIALS
from src.pool import run_bracket, run_pick10


@pytest.fixture
def pairwise(tmp_path, make_seeded_pairwise):
    path = tmp_path / "forecast" / "pairwise.csv"
    path.parent.mkdir()
    make_seeded_pairwise([2025]).to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(run_bracket, "SIZES", (25,))
    for m in (run_bracket, run_pick10):
        monkeypatch.setattr(m, "N_SIMS", 100)
        monkeypatch.setattr(m, "N_OPPONENTS", 100)
    if not data_path("public_picks").exists():
        pytest.skip("supplemental data missing")


def _args(pairwise, out):
    return ["--season", "2025", "--pairwise", str(pairwise), "--out-dir", str(out)]


def test_run_bracket_writes_every_pick(pairwise, tmp_path, capsys):
    out = tmp_path / "pool"
    write_manifest(pairwise, 2025, seeds=[42], tune_trials=1, input_problems={"massey_X": "gone"})
    assert run_bracket.main(_args(pairwise, out)) == 0
    text = capsys.readouterr().out
    assert " over " in text and "WARNING made with massey_X" in text
    assert "reduced run" in text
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
    assert json.loads((out / "bracket_inputs.json").read_text())["forecast"]["season"] == 2025


def test_run_pick10_writes_entries(pairwise, tmp_path, capsys):
    out = tmp_path / "pool"
    assert run_pick10.main(_args(pairwise, out)) == 0
    text = capsys.readouterr().out
    assert "no manifest" in text and "ENTER: " in text
    assert (out / "pick10_inputs.json").exists() and not (out / "bracket_inputs.json").exists()
    entries = pd.read_csv(out / "pick10.csv")
    assert set(entries["pick"]) == {"best winnings", "best top1", "best top3", "max exp pts"}
    for _, e in entries.groupby("pick"):
        assert len(e) == 10 and e["team"].is_unique and e.loc[e.seed <= 4, "seed"].is_unique


def test_run_pick10_needs_more_entrants_than_paid_places(pairwise, tmp_path):
    with pytest.raises(ValueError, match="paid places"):
        run_pick10.main(_args(pairwise, tmp_path) + ["--entrants", "2"])


def test_drivers_need_a_forecast(tmp_path):
    with pytest.raises(FileNotFoundError, match="predict_season"):
        run_bracket.main(_args(tmp_path / "none.csv", tmp_path))


def test_default_forecast_must_be_a_production_run(tmp_path, monkeypatch, make_seeded_pairwise):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "output" / "forecast_2025" / "pairwise.csv"
    path.parent.mkdir(parents=True)
    make_seeded_pairwise([2025]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no manifest"):
        run_bracket.main(["--season", "2025"])
    write_manifest(path, 2025, seeds=[42], tune_trials=TUNE_TRIALS, input_problems={})
    with pytest.raises(ValueError, match="reduced run"):
        run_bracket.main(["--season", "2025"])
    write_manifest(path, 2025, seeds=STAGE1_SEEDS, tune_trials=TUNE_TRIALS, input_problems={})
    assert run_bracket.main(["--season", "2025"]) == 0
    assert (tmp_path / "output" / "pool_2025" / "bracket_chalk.csv").exists()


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


@pytest.mark.parametrize("driver, name", [(run_bracket, "bracket"), (run_pick10, "pick10")])
def test_provisional_run_before_the_opening_round(driver, name, pairwise, tmp_path, capsys, monkeypatch):
    """Selection Sunday night: no opening-round results and no public picks."""
    results = load_tourney_results()
    monkeypatch.setattr(run_bracket, "actual_bracket", lambda *a: None)
    monkeypatch.setattr(run_pick10, "actual_bracket", lambda *a: None)
    monkeypatch.setattr(run_bracket, "load_tourney_results", lambda: results[results.Season != 2025])
    args = ["--season", "2025", "--pairwise", str(pairwise), "--public-picks", "stand-in"]
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="--provisional"):
        driver.main(args)
    assert driver.main(args + ["--provisional"]) == 0
    text = capsys.readouterr().out
    assert "PROVISIONAL" in text and "STAND-IN" in text and "ENTER:" not in text
    inputs = json.loads((tmp_path / "output" / "pool_2025_provisional" / f"{name}_inputs.json").read_text())
    assert inputs["provisional"] and len(inputs["opening_winners"]) == 4 and "STAND-IN" in inputs["public_source"]
