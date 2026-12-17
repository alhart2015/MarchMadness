"""Choose a bracket for a pool of N entrants.

Tournaments are drawn from the model's probabilities, the other N - 1
entrants from public pick shares. A bracket is judged by P(first), P(top k)
(ties split evenly) and the share of entrants it beats. Candidates fix a
champion, a runner-up and the other two Final Four teams and take the
favorite everywhere else; a greedy pass then tries early-round upsets.
Brackets are chosen on one set of simulations and reported on another, so
the choice does not flatter itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from src.pool.field import Field

CHUNK = 512


def slot_points(field: Field, scoring) -> np.ndarray:
    """(63,) points for a correct pick in each slot; scoring[r - 1] for round r."""
    return np.asarray(scoring, dtype=np.int16)[field.rounds - 1]


def scores(brackets: np.ndarray, winners: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(T, k) points of k brackets in T tournaments ((T,) for one bracket)."""
    one = brackets.ndim == 1
    b = np.atleast_2d(brackets)
    out = np.zeros((len(winners), len(b)), dtype=np.int32)
    for j in range(winners.shape[1]):
        for lo in range(0, len(b), CHUNK):
            out[:, lo:lo + CHUNK] += points[j] * (winners[:, j, None] == b[None, lo:lo + CHUNK, j])
    return out[:, 0] if one else out


@dataclass
class Pool:
    """For each simulated tournament, how many of the N - 1 opponents score
    each total: enough to place any bracket of ours."""
    n: int
    hist: np.ndarray     # (T, S + 1) opponents scoring exactly s
    above: np.ndarray    # (T, S + 1) opponents scoring more than s

    @classmethod
    def build(cls, opp_scores: np.ndarray, n: int, rng: np.random.Generator) -> "Pool":
        t, m = opp_scores.shape
        who = rng.integers(0, m, size=(t, n - 1))
        drawn = np.take_along_axis(opp_scores, who, axis=1)
        top = int(opp_scores.max()) + 1
        hist = np.zeros((t, top + 1), dtype=np.int32)
        np.add.at(hist, (np.repeat(np.arange(t), n - 1), drawn.ravel()), 1)
        above = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1] - hist
        return cls(n, hist, above)

    def place(self, ours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(opponents above, opponents tied) per tournament."""
        if (ours < 0).any():
            raise ValueError("bracket scores cannot be negative")
        s = np.minimum(ours, self.hist.shape[1] - 1)
        rows = np.arange(len(ours))
        above = np.where(ours >= self.hist.shape[1], 0, self.above[rows, s])
        tied = np.where(ours >= self.hist.shape[1], 0, self.hist[rows, s])
        return above, tied

    def metrics(self, ours: np.ndarray, ks=(1, 3)) -> dict[str, float]:
        """P(top k) for each k, ties split evenly, and the mean share of
        opponents beaten (a tie counts half)."""
        above, tied = self.place(ours)
        out = {f"top{k}": float(np.clip((k - above) / (tied + 1), 0, 1).mean()) for k in ks}
        out["beaten"] = float(((self.n - 1 - above - tied + tied / 2) / (self.n - 1)).mean())
        return out


def regions(field: Field) -> dict[int, int]:
    """Elite Eight slot index -> semifinal slot index it feeds."""
    e8 = [j for j in range(len(field.slots)) if field.rounds[j] == 4]
    semi = {j: k for k in range(len(field.slots)) if field.rounds[k] == 5
            for j in (field.left[k], field.right[k])}
    return {j: semi[j] for j in e8}


def reach(winners: np.ndarray, field: Field, rnd: int) -> np.ndarray:
    """(64,) P(team wins its round-`rnd` game), from simulated tournaments."""
    cols = np.flatnonzero(field.rounds == rnd)
    counts = np.bincount(winners[:, cols].ravel(), minlength=len(field.teams))
    return counts / len(winners)


def region_teams(field: Field) -> dict[int, np.ndarray]:
    """Elite Eight slot index -> the 16 team indices that can reach it."""
    out = {}
    for j in regions(field):
        stack, teams = [j], []
        while stack:
            k = stack.pop()
            for child, is_team in ((field.left[k], field.left_team[k]), (field.right[k], field.right_team[k])):
                (teams.append(child) if is_team else stack.append(child))
        out[j] = np.array(sorted(teams))
    return out


def candidates(field: Field, winners: np.ndarray, n_champ: int = 16, n_f4: int = 4):
    """Forced picks {team: round won through}: champion (6), runner-up (5),
    the other two Final Four teams (4); every other slot the favorite."""
    champ, f4 = reach(winners, field, 6), reach(winners, field, 4)
    teams = region_teams(field)
    semi = regions(field)
    best = {j: t[np.argsort(-f4[t])][:n_f4] for j, t in teams.items()}
    region_of = {int(t): j for j, ts in teams.items() for t in ts}
    out = []
    for c in np.argsort(-champ)[:n_champ]:
        rc = region_of[int(c)]
        same = [j for j in semi if semi[j] == semi[rc] and j != rc][0]
        others = [j for j in semi if semi[j] != semi[rc]]
        for mate, o1, o2 in product(best[same], best[others[0]], best[others[1]]):
            for runner in (o1, o2):
                out.append({int(c): 6, int(runner): 5, int(o1 if runner == o2 else o2): 4, int(mate): 4})
    return out


def improve(field: Field, forced: dict, judge, rounds=(1, 2, 3), max_steps: int = 10):
    """Greedy: add the early-round upset (an underdog forced through one more
    round) that most raises judge(bracket); stop when none does."""
    best = field.fill(forced)
    value = judge(best)
    for _ in range(max_steps):
        trial = []
        a, b = field.sides(best)
        for j in np.flatnonzero(np.isin(field.rounds, rounds)):
            loser = int(b[j] if best[j] == a[j] else a[j])
            if forced.get(loser, 0) >= field.rounds[j]:
                continue
            f = {**forced, loser: int(field.rounds[j])}
            try:
                trial.append((f, field.fill(f)))
            except ValueError:
                continue
        if not trial:
            break
        vals = [judge(b) for _, b in trial]
        i = int(np.argmax(vals))
        if vals[i] <= value:
            break
        forced, best, value = trial[i][0], trial[i][1], vals[i]
    return forced, best, value
