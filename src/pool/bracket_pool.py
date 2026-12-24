"""Choose a bracket for a pool of N entrants.

Tournaments are drawn from the model's probabilities, the other N - 1
entrants from public pick shares. A bracket is judged by P(first), P(top k)
(ties split evenly) and the share of entrants it beats. Candidates fix a
champion, a runner-up and the other two Final Four teams and take the
favorite everywhere else; a greedy pass then tries early-round upsets.
Several searches, each on its own simulations, propose finalists; a larger
fresh set picks among them and another reports the winner, so the choice does
not flatter itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np

from src.pool.field import Field


def slot_points(field: Field, scoring) -> np.ndarray:
    """(63,) points for a correct pick in each slot; scoring[r - 1] for round r."""
    return np.asarray(scoring, dtype=np.int16)[field.rounds - 1]


def scores(brackets: np.ndarray, winners: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(T, k) points of k brackets in T tournaments ((T,) for one bracket)."""
    if brackets.ndim == 1:
        return ((winners == brackets) @ points.astype(np.int32)).astype(np.int32)
    # A matrix product over the (slot, team) pairs the brackets pick; float32
    # holds these small integers exactly.
    slots = np.arange(winners.shape[1])
    n = int(max(winners.max(), brackets.max())) + 1
    code = lambda x: slots * n + x
    column = np.full(len(slots) * n, -1)
    used = np.unique(code(brackets))
    column[used] = np.arange(len(used))
    picked = np.zeros((len(brackets), len(used)), dtype=np.float32)
    picked[np.arange(len(brackets))[:, None], column[code(brackets)]] = points
    won = np.zeros((len(winners), len(slots) * n), dtype=np.float32)
    won[np.arange(len(winners))[:, None], code(winners)] = 1
    return (won[:, used] @ picked.T).astype(np.int32)


@lru_cache(maxsize=None)
def _place_tables(n: int, m: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """For x = 0/m .. m/m: E[min(Binomial(n, x), k)] and P(Binomial(n - 1, x) < k)."""
    x = np.arange(m + 1) / m
    pmf = lambda size, i: comb(size, i) * x ** i * (1 - x) ** (size - i)
    capped = k - sum((k - i) * pmf(n, i) for i in range(min(k, n + 1)))
    below = sum(pmf(n - 1, i) for i in range(min(k, n)))
    return capped, below


@dataclass
class Pool:
    """A pool of n: us and n - 1 opponents drawn independently from a crowd of
    m simulated entrants. Holds, for each simulated tournament, how many of
    the crowd score each total; the odds over the draw of opponents are exact."""
    n: int
    m: int
    tied: np.ndarray     # (T, S + 1) of the crowd scoring exactly s
    above: np.ndarray    # (T, S + 1) of the crowd scoring more than s

    @classmethod
    def build(cls, opp_scores: np.ndarray, n: int) -> "Pool":
        """`opp_scores`: (T, m) nonnegative integer scores of the crowd."""
        t, m = opp_scores.shape
        width = int(opp_scores.max()) + 1
        cell = (np.arange(t)[:, None] * width + opp_scores).ravel()
        tied = np.bincount(cell, minlength=t * width).reshape(t, width).astype(np.int32)
        above = np.cumsum(tied[:, ::-1], axis=1, dtype=np.int32)[:, ::-1] - tied
        return cls(n, m, tied, above)

    @classmethod
    def join(cls, pools: list["Pool"]) -> "Pool":
        """The tournaments of several pools of one size, each with its own crowd."""
        if len({(p.n, p.m) for p in pools}) != 1:
            raise ValueError("pools differ in size or crowd")
        width = max(p.tied.shape[1] for p in pools)
        pad = lambda a: np.pad(a, ((0, 0), (0, width - a.shape[1])))
        return cls(pools[0].n, pools[0].m, np.concatenate([pad(p.tied) for p in pools]),
                   np.concatenate([pad(p.above) for p in pools]))

    def values(self, ours: np.ndarray, goal: str | tuple) -> np.ndarray:
        """Per tournament, for scores `ours` ((T,) or (T, brackets)): "topK",
        the chance of a top-K finish with ties split evenly; "beaten", the
        expected share of opponents beaten (a tie counts half); or, for a tuple
        of payouts for 1st, 2nd, ..., the expected winnings (ties share).

        With shares c of the crowd above us and e tied, breaking ties at random
        puts Binomial(n - 1, c + e U) opponents ahead, U uniform; integrating
        over U gives (G(c + e) - G(c)) / (n e), G(x) = E[min(Binomial(n, x), K)].
        For K = 1 that is ((a + e)^n - a^n) / (n e), a = the share below us."""
        if isinstance(goal, tuple):  # winning p_k for place k: p_k - p_(k+1) for each top-k finish
            return sum((pay - after) * self.values(ours, f"top{k}")
                       for k, (pay, after) in enumerate(zip(goal, (*goal[1:], 0)), 1))
        if (ours < 0).any():
            raise ValueError("bracket scores cannot be negative")
        width = self.tied.shape[1]
        s = np.minimum(ours, width - 1)
        rows = np.arange(len(ours)).reshape((-1,) + (1,) * (ours.ndim - 1))
        above = np.where(ours >= width, 0, self.above[rows, s])
        tied = np.where(ours >= width, 0, self.tied[rows, s])
        if goal == "beaten":
            return (self.m - above - tied / 2) / self.m
        capped, below = _place_tables(self.n, self.m, int(goal.removeprefix("top")))
        split = (capped[above + tied] - capped[above]) * self.m / (self.n * np.maximum(tied, 1))
        return np.where(tied > 0, split, below[above])

    def judge(self, goal: str | tuple):
        """A fast scores -> mean of values(scores, goal), over tournaments, for
        a search that asks many times: one lookup table, built once."""
        t, width = self.tied.shape
        table = self.values(np.broadcast_to(np.arange(width + 1), (t, width + 1)), goal).ravel()
        start = np.arange(t) * (width + 1)

        def mean(ours: np.ndarray):
            if (ours < 0).any():
                raise ValueError("bracket scores cannot be negative")
            at = start.reshape((-1,) + (1,) * (ours.ndim - 1)) + np.minimum(ours, width)
            return table.take(at, mode="clip").mean(0)
        return mean

    def metrics(self, ours: np.ndarray, goals=("top1", "top3", "beaten")) -> dict[str, float]:
        """Mean of values() over tournaments, for one bracket's (T,) scores."""
        return {g: float(self.values(ours, g).mean()) for g in goals}


def choose(values: np.ndarray, prefer: np.ndarray | None = None, baseline: int = 0,
           give_up: float = 0.03) -> int:
    """Index of the best column of (T, k) per-tournament values. With `prefer`
    (k,), near-ties go to the most preferred column: those within one paired
    standard error of the best, or costing at most `give_up` of the best's gain
    over column `baseline`."""
    mean = values.mean(0)
    best = int(np.argmax(mean))
    if prefer is None:
        return best
    noise = np.array([(values[:, best] - values[:, i]).std() for i in range(len(mean))]) / np.sqrt(len(values))
    close = np.flatnonzero(mean[best] - mean <= np.maximum(noise, give_up * (mean[best] - mean[baseline])))
    return int(max(close, key=lambda i: (prefer[i], mean[i])))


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
