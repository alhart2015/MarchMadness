"""Load and validate config.yaml (data paths, seasons, bracket scoring).

Paths in the file are relative to the repo root, so results do not depend
on the working directory.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"
DATA_KEYS = ("mania_dir", "kenpom_csv", "vegas_dir", "team_overrides", "espn_teams", "player_games")
N_ROUNDS = 6


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Parse and validate a config file (default: the repo's config.yaml)."""
    if path is None:
        return _default_config()
    return _load(Path(path))


@lru_cache(maxsize=1)
def _default_config() -> dict[str, Any]:
    return _load(DEFAULT_CONFIG_PATH)


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        config = yaml.safe_load(f)
    _validate(config)
    return config


def _validate(config: dict[str, Any]) -> None:
    for section in ("data", "seasons", "bracket"):
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    missing = [k for k in DATA_KEYS if k not in config["data"]]
    if missing:
        raise ValueError(f"Missing data paths: {missing}")
    seasons = config["seasons"]
    if seasons["first_season"] >= seasons["predict_season"]:
        raise ValueError("first_season must be before predict_season")
    scoring = config["bracket"]["scoring"]
    if len(scoring) != N_ROUNDS or any(p <= 0 for p in scoring):
        raise ValueError(f"bracket.scoring needs {N_ROUNDS} positive values, got {scoring}")


def data_path(key: str, config: dict[str, Any] | None = None) -> Path:
    """Absolute path for data.<key>."""
    config = config or load_config()
    return ROOT / config["data"][key]


def extra_tourney_results_paths(config: dict[str, Any] | None = None) -> list[Path]:
    """Absolute paths of data.tourney_results_extra: tournament results for
    seasons the Mania bundle does not cover yet (optional; default none)."""
    config = config or load_config()
    return [ROOT / p for p in config["data"].get("tourney_results_extra") or []]


def first_season(config: dict[str, Any] | None = None) -> int:
    return int((config or load_config())["seasons"]["first_season"])


def predict_season(config: dict[str, Any] | None = None) -> int:
    return int((config or load_config())["seasons"]["predict_season"])


def round_scoring(config: dict[str, Any] | None = None) -> list[int]:
    """Points per correct pick for rounds 1..6 (R64 .. championship)."""
    return list((config or load_config())["bracket"]["scoring"])
