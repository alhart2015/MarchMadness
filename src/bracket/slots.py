"""A season's bracket as Kaggle slots, with chalk picks and Monte Carlo
advancement from pairwise win probabilities.

Slots come from MNCAATourneySlots.csv: First Four slots (e.g. 'W11', no
'R' prefix) feed round 1; 'R1W1' .. 'R6CH' are the 63 main-draw games.
Each slot's StrongSeed/WeakSeed is a seed string ('W01', 'X16a') or an
earlier slot. Rounds are numbered 0 (First Four) .. 6 (championship).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.config import data_path

ROUND_NAMES = {0: "First Four", 1: "R64", 2: "R32", 3: "S16", 4: "E8", 5: "F4", 6: "Champ"}
# Stage reached by winning a round-r game: winning the First Four puts a
# team in the R64, winning the Elite Eight (round 4) puts it in the F4,
# winning the semifinal puts it in the national championship game (NCG).
REACHED = {0: "R64", 1: "R32", 2: "S16", 3: "E8", 4: "F4", 5: "NCG", 6: "Champ"}

# p(a, b) -> probability team a beats team b
ProbFn = Callable[[int, int], float]


def slot_round(slot: str) -> int:
    return int(slot[1]) if slot.startswith("R") else 0


@dataclass(frozen=True)
class SeasonBracket:
    season: int
    games: list[tuple[str, str, str]]   # (slot, strong, weak), play order
    seed_to_team: dict[str, int]

    @property
    def teams(self) -> list[int]:
        return sorted(self.seed_to_team.values())

    @property
    def team_to_seed(self) -> dict[int, str]:
        return {t: s for s, t in self.seed_to_team.items()}

    def _side(self, ref: str, winners: dict[str, int]) -> int:
        return self.seed_to_team[ref] if ref in self.seed_to_team else winners[ref]

    def chalk(self, p: ProbFn, fixed: dict[str, int] | None = None) -> dict[str, int]:
        """Pick the favorite in every slot. `fixed` pins known winners (e.g.
        First Four results already played)."""
        winners = dict(fixed or {})
        for slot, strong, weak in self.games:
            if slot in winners:
                continue
            a, b = self._side(strong, winners), self._side(weak, winners)
            winners[slot] = a if p(a, b) >= 0.5 else b
        return winners

    def simulate(self, p: ProbFn, n: int = 10_000, seed: int = 0) -> pd.DataFrame:
        """P(team reaches each stage), one row per team; columns are REACHED
        values (R64 .. Champ). A team with a bye past the First Four has R64 = 1."""
        rng = np.random.default_rng(seed)
        cache: dict[tuple[int, int], float] = {}
        rounds = list(ROUND_NAMES)
        wins = {t: np.zeros(len(rounds)) for t in self.teams}
        first_four = {self.seed_to_team[ref] for slot, strong, weak in self.games
                      if slot_round(slot) == 0 for ref in (strong, weak)}
        draws = rng.random((n, len(self.games)))
        for i in range(n):
            winners: dict[str, int] = {}
            for j, (slot, strong, weak) in enumerate(self.games):
                a, b = self._side(strong, winners), self._side(weak, winners)
                key = (a, b)
                if key not in cache:
                    cache[key] = p(a, b)
                w = a if draws[i, j] < cache[key] else b
                winners[slot] = w
                wins[w][slot_round(slot)] += 1
        out = pd.DataFrame.from_dict(wins, orient="index", columns=[REACHED[r] for r in rounds]) / n
        out["R64"] = [out.at[t, "R64"] if t in first_four else 1.0 for t in out.index]
        out.index.name = "TeamID"
        return out


def load_season_bracket(season: int) -> SeasonBracket:
    """The season's bracket from the Mania bundle in config.yaml. Raises if
    the bundle has no seeds for it (the field is set on Selection Sunday)."""
    mania = data_path("mania_dir")
    seeds = pd.read_csv(mania / "MNCAATourneySeeds.csv")
    slots = pd.read_csv(mania / "MNCAATourneySlots.csv")
    seeds, slots = seeds[seeds.Season == season], slots[slots.Season == season]
    if seeds.empty or slots.empty:
        raise ValueError(f"no seeds/slots for {season} in {mania}: the field is "
                         "announced on Selection Sunday; update the Mania bundle")
    games = sorted(zip(slots.Slot, slots.StrongSeed, slots.WeakSeed),
                   key=lambda g: (slot_round(g[0]), g[0]))
    return SeasonBracket(season, games, dict(zip(seeds.Seed, seeds.TeamID.astype(int))))


def pairwise_prob_fn(pairwise: pd.DataFrame, season: int) -> ProbFn:
    """ProbFn over a pairwise frame (season, team_a < team_b, p_a_wins)."""
    rows = pairwise[pairwise.season == season]
    table = {(int(a), int(b)): float(q) for a, b, q in zip(rows.team_a, rows.team_b, rows.p_a_wins)}

    def p(a: int, b: int) -> float:
        return table[(a, b)] if a < b else 1.0 - table[(b, a)]
    return p
