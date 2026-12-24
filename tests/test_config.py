"""Tests for config loading and the path/season/scoring helpers."""
import pytest
import yaml

from src.config import ROOT, data_path, first_season, load_config, pool_config, predict_season, round_scoring


def _write(tmp_path, cfg):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(cfg))
    return path


def test_load_and_helpers(tmp_path, sample_config):
    cfg = load_config(_write(tmp_path, sample_config))
    assert data_path("mania_dir", cfg) == ROOT / "data/raw/mania"
    assert first_season(cfg) == 2003 and predict_season(cfg) == 2027
    assert round_scoring(cfg) == [1, 2, 4, 8, 16, 32]


def test_paths_resolve_against_repo_root_not_cwd(tmp_path, sample_config, monkeypatch):
    cfg = load_config(_write(tmp_path, sample_config))
    monkeypatch.chdir(tmp_path)
    assert data_path("vegas_dir", cfg) == ROOT / "data/raw/vegas"


def test_repo_config_is_valid():
    cfg = load_config()
    assert first_season(cfg) < predict_season(cfg)
    assert len(round_scoring(cfg)) == 6


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nonexistent.yaml")


def test_pool_config(tmp_path, sample_config):
    with pytest.raises(ValueError, match="no pools.pick10"):
        pool_config("pick10", load_config(_write(tmp_path, sample_config)))
    sample_config["pools"] = {"pick10": {"entrants": 30, "payouts": [100, 40]}}
    assert pool_config("pick10", load_config(_write(tmp_path, sample_config)))["entrants"] == 30


@pytest.mark.parametrize("mutate, match", [
    (lambda c: c.pop("bracket"), "Missing required config section"),
    (lambda c: c["data"].pop("vegas_dir"), "Missing data paths"),
    (lambda c: c["seasons"].update(first_season=2027), "first_season must be before"),
    (lambda c: c.update(pools={"p": {"payouts": [10]}}), "entrants must be"),
    (lambda c: c.update(pools={"p": {"entrants": 9}}), "payouts must be"),
    (lambda c: c.update(pools={"p": {"entrants": 9, "payouts": [5, 10]}}), "payouts must be"),
    (lambda c: c["bracket"].update(scoring=[1, 2, 4]), "6 positive values"),
    (lambda c: c["bracket"].update(scoring=[1, 2, 0, 8, 16, 32]), "6 positive values"),
])
def test_invalid_configs_raise(tmp_path, sample_config, mutate, match):
    mutate(sample_config)
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, sample_config))
