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
    for name, pool in (config.get("pools") or {}).items():
        _validate_pool(name, pool)


def _validate_pool(name: str, pool: dict[str, Any]) -> None:
    payouts = pool.get("payouts") or []
    if not isinstance(pool.get("entrants"), int) or pool["entrants"] < 2:
        raise ValueError(f"pools.{name}.entrants must be an integer of 2 or more")
    if not payouts or len(payouts) > pool["entrants"] or min(payouts) <= 0 or sorted(payouts, reverse=True) != payouts:
        raise ValueError(f"pools.{name}.payouts must be positive and descending, one per paid place, got {payouts}")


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


def pool_config(name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """pools.<name>: `entrants` (us included) and `payouts` for 1st, 2nd, ..."""
    pools = (config or load_config()).get("pools") or {}
    if name not in pools:
        raise ValueError(f"config.yaml has no pools.{name}")
    return pools[name]


def round_scoring(config: dict[str, Any] | None = None) -> list[int]:
    """Points per correct pick for rounds 1..6 (R64 .. championship)."""
    return list((config or load_config())["bracket"]["scoring"])
