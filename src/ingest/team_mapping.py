"""The single resolver from external team names (KenPom/Barttorvik, Vegas)
to Kaggle TeamID, the repo's only join key.

A name resolves, in order, through:
  1. data/team_name_overrides.csv (hand-verified; a blank kaggle_team_id
     marks a known non-Division-I opponent, which resolves to None);
  2. an exact match against MTeamSpellings / MTeams after normalization
     (case, whitespace, '_' and doubled quotes);
  3. a punctuation-free match against the same names, used only when that
     key belongs to exactly one TeamID.

There is no fuzzy auto-matching: nearest-name guessing once fed Mississippi
Valley St's KenPom ratings to Mississippi St (2008). A name nothing matches
is an error that names the closest candidates, so a new data drop forces a
decision in the overrides file instead of a silent mis-map.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from src.config import data_path


def normalize(name) -> str:
    return re.sub(r"\s+", " ", str(name).lower().replace("_", " ").replace("''", "'")).strip()


def _loose(name) -> str:
    return re.sub(r"[^a-z0-9&]", "", normalize(name))


class UnknownTeamNames(ValueError):
    pass


class TeamResolver:
    def __init__(self, teams: pd.DataFrame, spellings: pd.DataFrame,
                 overrides: pd.DataFrame | None = None):
        self.team_names = dict(zip(teams["TeamID"].astype(int), teams["TeamName"]))
        self._exact: dict[str, int] = {}
        loose: dict[str, set[int]] = defaultdict(set)
        pairs = list(zip(spellings["TeamNameSpelling"], spellings["TeamID"])) + \
            list(zip(teams["TeamName"], teams["TeamID"]))
        for spelling, tid in pairs:
            self._exact.setdefault(normalize(spelling), int(tid))
            loose[_loose(spelling)].add(int(tid))
        self._loose = {k: next(iter(v)) for k, v in loose.items() if len(v) == 1}

        self._overrides: dict[str, int | None] = {}
        if overrides is not None:
            for name, tid in zip(overrides["external_name"], overrides["kaggle_team_id"]):
                key = normalize(name)
                if key in self._overrides:
                    raise ValueError(f"duplicate override: {name!r}")
                if pd.notna(tid) and int(tid) not in self.team_names:
                    raise ValueError(f"override {name!r} -> {tid}: not a TeamID in MTeams")
                self._overrides[key] = None if pd.isna(tid) else int(tid)

    @classmethod
    def from_data(cls, data: dict, overrides_path: Path | None = None) -> "TeamResolver":
        """From load_raw_data() output and the configured overrides file."""
        path = overrides_path or data_path("team_overrides")
        return cls(data["teams"], data["spellings"], pd.read_csv(path))

    def _lookup(self, name) -> tuple[bool, int | None]:
        key = normalize(name)
        if key in self._overrides:
            return True, self._overrides[key]
        if key in self._exact:
            return True, self._exact[key]
        tid = self._loose.get(_loose(name))
        return tid is not None, tid

    def resolve(self, name) -> int | None:
        """TeamID, or None for a known non-D1 opponent. Raises on unknown names."""
        return self.resolve_all([name]).get(name)

    def resolve_all(self, names) -> dict:
        """{name: TeamID} for every name, omitting known non-D1 opponents.
        Raises UnknownTeamNames listing every name that does not resolve."""
        out, unknown = {}, []
        for name in dict.fromkeys(names):
            found, tid = self._lookup(name)
            if not found:
                unknown.append(name)
            elif tid is not None:
                out[name] = tid
        if unknown:
            raise UnknownTeamNames(self._report(unknown))
        return out

    def _report(self, unknown) -> str:
        choices = list(self.team_names.values())
        lines = []
        for name in unknown:
            best = process.extract(str(name), choices, scorer=fuzz.token_sort_ratio, limit=3)
            lines.append(f"  {name!r}: closest {[b[0] for b in best]}")
        return (f"{len(unknown)} team name(s) do not resolve; add each to "
                f"data/team_name_overrides.csv (blank kaggle_team_id if not D-I):\n" + "\n".join(lines))


def resolve_kenpom_ids(kenpom: pd.DataFrame, resolver: TeamResolver) -> dict[int, int]:
    """KenPom/Barttorvik TEAM NO -> TeamID. Raises if a name does not resolve
    or two rows of one season resolve to the same team."""
    rows = kenpom[["YEAR", "TEAM NO", "TEAM"]].drop_duplicates("TEAM NO")
    by_name = resolver.resolve_all(rows["TEAM"].str.strip())
    mapping = {int(no): by_name[team.strip()] for no, team in zip(rows["TEAM NO"], rows["TEAM"])
               if team.strip() in by_name}
    seen: dict[tuple[int, int], str] = {}
    for year, no, team in zip(rows["YEAR"], rows["TEAM NO"], rows["TEAM"]):
        key = (int(year), mapping.get(int(no)))
        if key[1] is not None and key in seen:
            raise ValueError(f"KenPom {year}: {seen[key]!r} and {team!r} both resolve to "
                             f"TeamID {key[1]} ({resolver.team_names[key[1]]})")
        seen[key] = team
    return mapping


def resolve_vegas_names(vegas_df: pd.DataFrame, resolver: TeamResolver) -> dict[str, int]:
    """{Vegas team name: TeamID}; known non-D1 opponents are omitted, unknown
    names raise."""
    return resolver.resolve_all(list(vegas_df["home"].unique()) + list(vegas_df["road"].unique()))
