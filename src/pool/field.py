"""A season's main draw as arrays, and fast Monte Carlo over it.

Pools lock after the First Four, so the First Four is given (its winners),
not picked. The 63 main-draw slots are indexed 0..62 in play order; teams
are indexed 0..63. A bracket, real or picked, is an int array of 63 team
indices: the winner of each slot.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.bracket.slots import ProbFn, SeasonBracket, slot_round


@dataclass(frozen=True)
class Field:
    season: int
    slots: list[str]        # main-draw slot names, play order
    rounds: np.ndarray      # (63,) round 1..6 of each slot
    left: np.ndarray        # (63,) child: team index if is_team else slot index
    right: np.ndarray
    left_team: np.ndarray   # (63,) bool
    right_team: np.ndarray
    teams: np.ndarray       # (64,) TeamID of each team index
    prob: np.ndarray        # (64, 64) P(row team beats column team)

    @property
    def index(self) -> dict[int, int]:
        return {int(t): i for i, t in enumerate(self.teams)}

    def sides(self, bracket: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The two teams meeting in each slot, given a full bracket ((63,) or (n, 63))."""
        b = np.atleast_2d(bracket)
        a = np.where(self.left_team, self.left, b[:, np.where(self.left_team, 0, self.left)])
        c = np.where(self.right_team, self.right, b[:, np.where(self.right_team, 0, self.right)])
        return (a[0], c[0]) if np.ndim(bracket) == 1 else (a, c)

    def simulate(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """(n, 63) winners of n tournaments drawn from `prob`."""
        out = np.empty((n, len(self.slots)), dtype=np.int16)
        for j in range(len(self.slots)):
            a = np.full(n, self.left[j]) if self.left_team[j] else out[:, self.left[j]]
            b = np.full(n, self.right[j]) if self.right_team[j] else out[:, self.right[j]]
            out[:, j] = np.where(rng.random(n) < self.prob[a, b], a, b)
        return out

    def fill(self, forced: dict[int, int] | None = None) -> np.ndarray:
        """A bracket picking the favorite in every slot, except that each team
        in `forced` (team index -> round it must win through, 1..6) wins every
        game up to that round. Raises if two forced teams meet in a slot both
        must win."""
        forced = forced or {}
        out = np.empty(len(self.slots), dtype=np.int16)
        for j in range(len(self.slots)):
            a = self.left[j] if self.left_team[j] else out[self.left[j]]
            b = self.right[j] if self.right_team[j] else out[self.right[j]]
            fa, fb = forced.get(int(a), 0) >= self.rounds[j], forced.get(int(b), 0) >= self.rounds[j]
            if fa and fb:
                raise ValueError(f"teams {a} and {b} are both forced through slot {self.slots[j]}")
            out[j] = a if fa else b if fb else (a if self.prob[a, b] >= 0.5 else b)
        return out

    def is_valid(self, bracket: np.ndarray) -> bool:
        a, b = self.sides(bracket)
        return bool(((bracket == a) | (bracket == b)).all())


def build_field(bracket: SeasonBracket, p: ProbFn, first_four: dict[str, int]) -> Field:
    """`first_four`: winner TeamID of each First Four slot (e.g. 'W16')."""
    ff = [s for s, _, _ in bracket.games if slot_round(s) == 0]
    if set(ff) != set(first_four):
        raise ValueError(f"need the winner of every First Four slot {sorted(ff)}, got {sorted(first_four)}")
    main = [(s, a, b) for s, a, b in bracket.games if slot_round(s) >= 1]
    seed_team = dict(bracket.seed_to_team)
    for s, strong, weak in bracket.games:
        if slot_round(s) == 0:
            w = first_four[s]
            if w not in (seed_team[strong], seed_team[weak]):
                raise ValueError(f"{w} did not play in First Four slot {s}")
            seed_team[s] = w
    # Main-draw teams: R1 children that are seeds or First Four slots.
    r1 = [ref for s, a, b in main if slot_round(s) == 1 for ref in (a, b)]
    teams = np.array([seed_team[ref] for ref in r1])
    t_index = {ref: i for i, ref in enumerate(r1)}
    s_index = {s: j for j, (s, _, _) in enumerate(main)}
    left, right, lt, rt = [], [], [], []
    for s, a, b in main:
        for ref, idx, is_t in ((a, left, lt), (b, right, rt)):
            if ref in t_index:
                idx.append(t_index[ref]), is_t.append(True)
            else:
                idx.append(s_index[ref]), is_t.append(False)
    n = len(teams)
    prob = np.full((n, n), 0.5)
    for i in range(n):
        for k in range(n):
            if i != k:
                prob[i, k] = p(int(teams[i]), int(teams[k]))
    return Field(bracket.season, [s for s, _, _ in main], np.array([slot_round(s) for s, _, _ in main]),
                 np.array(left), np.array(right), np.array(lt), np.array(rt), teams, prob)
