"""The pick-10 pool: choose teams, not a bracket.

Rules: pick 10 teams, at most one of each seed 1-4 (seeds 5-16 unlimited).
A team scores its seed number for every game it wins, plus 6 for winning its
Elite Eight game, 10 for its national semifinal and 18 for the title.

No public data exists for this format, so opponents are a model: each
entrant values a team at the points the public expects from it (the ESPN
bracket shares times this scoring) and picks 10 teams by a softmax over those
values at temperature `tau` points (Plackett-Luce, skipping a second team of
a capped seed). Low tau: everyone takes the same "best value" teams, trendy
upsets included; high tau: picks spread out. tau is a guess, so results are
reported under several.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dfield

import numpy as np

from src.bracket.slots import SeasonBracket
from src.pool.field import Field


@dataclass(frozen=True)
class Rules:
    n_picks: int = 10
    capped: tuple[int, ...] = (1, 2, 3, 4)      # at most one team of each of these seeds
    bonus: dict = dfield(default_factory=lambda: {4: 6, 5: 10, 6: 18})  # round won -> bonus


def team_seeds(field: Field, bracket: SeasonBracket) -> np.ndarray:
    """(64,) seed number of each team index."""
    seed = {t: int(s[1:3]) for s, t in bracket.seed_to_team.items()}
    return np.array([seed[int(t)] for t in field.teams])


def points_by_wins(seeds: np.ndarray, rules: Rules) -> np.ndarray:
    """(64, 7) points a team earns for winning exactly w games (column w)."""
    w = np.arange(7)
    bonus = np.zeros(7, dtype=int)
    for r, b in rules.bonus.items():
        bonus += b * (w >= r)
    return seeds[:, None] * w[None, :] + bonus[None, :]


def wins(winners: np.ndarray, n_teams: int = 64) -> np.ndarray:
    """(T, 64) games won by each team in each simulated tournament."""
    out = np.zeros((len(winners), n_teams), dtype=np.int8)
    np.add.at(out, (np.repeat(np.arange(len(winners)), winners.shape[1]), winners.ravel()), 1)
    return out


def team_points(winners: np.ndarray, seeds: np.ndarray, rules: Rules) -> np.ndarray:
    """(T, 64) pool points each team earns in each simulated tournament."""
    table = points_by_wins(seeds, rules)
    return table[np.arange(len(seeds))[None, :], wins(winners, len(seeds))].astype(np.float32)


def expected_value(reach_by_round: np.ndarray, seeds: np.ndarray, rules: Rules) -> np.ndarray:
    """(64,) expected points of each team, from P(wins its round-r game) in
    column r of a (64, 7) array (column 0 unused)."""
    q = reach_by_round[:, 1:7]
    return seeds * q.sum(1) + sum(b * reach_by_round[:, r] for r, b in rules.bonus.items())


def is_valid(pick: np.ndarray, seeds: np.ndarray, rules: Rules) -> bool:
    pick = np.asarray(pick)
    if len(pick) != rules.n_picks or len(set(pick.tolist())) != len(pick):
        return False
    s = seeds[pick]
    return all((s == c).sum() <= 1 for c in rules.capped)


def best_expected(value: np.ndarray, seeds: np.ndarray, rules: Rules) -> np.ndarray:
    """The valid pick with the most total value (exact: the best team of each
    capped seed competes with every uncapped team)."""
    pool = [int(np.flatnonzero(seeds == c)[np.argmax(value[seeds == c])])
            for c in rules.capped if (seeds == c).any()]
    pool += np.flatnonzero(~np.isin(seeds, rules.capped)).tolist()
    pool = np.array(pool)
    return np.sort(pool[np.argsort(-value[pool])][:rules.n_picks])


def sample_entries(value: np.ndarray, seeds: np.ndarray, m: int, tau: float,
                   rng: np.random.Generator, rules: Rules) -> np.ndarray:
    """(m, n_picks) opponent picks: Plackett-Luce over exp(value / tau),
    drawn by Gumbel-sorting and skipping a second team of a capped seed (the
    same law as drawing one team at a time from those still allowed)."""
    order = np.argsort(-(value[None, :] / tau + rng.gumbel(size=(m, len(value)))), axis=1)
    out = np.full((m, rules.n_picks), -1, dtype=np.int16)
    count = np.zeros(m, dtype=np.int16)
    used = np.zeros((m, 17), dtype=bool)  # capped seed already taken
    rows = np.arange(m)
    for k in range(order.shape[1]):
        t = order[:, k]
        s = seeds[t]
        ok = (count < rules.n_picks) & ~(np.isin(s, rules.capped) & used[rows, s])
        out[rows[ok], count[ok]] = t[ok]
        used[rows[ok], s[ok]] |= np.isin(s[ok], rules.capped)
        count += ok
    if (count < rules.n_picks).any():
        raise ValueError("not enough teams to fill a pick")
    return out


def entry_scores(points: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """(T, m) totals of m picks (or (T,) for one pick of shape (n_picks,))."""
    if picks.ndim == 1:
        return points[:, picks].sum(1)
    onehot = np.zeros((len(picks), points.shape[1]), dtype=np.float32)
    np.put_along_axis(onehot, picks.astype(np.int64), 1.0, axis=1)
    return points @ onehot.T


def local_search(start: np.ndarray, judge, seeds: np.ndarray, rules: Rules,
                 max_steps: int = 50) -> tuple[np.ndarray, float]:
    """Best-improvement swaps (one team out, one in) under judge(pick) until
    no valid swap helps."""
    best = np.sort(np.asarray(start))
    value = judge(best)
    others = lambda p: np.setdiff1d(np.arange(len(seeds)), p)
    for _ in range(max_steps):
        top, top_v = None, value
        for i in range(len(best)):
            for t in others(best):
                trial = best.copy()
                trial[i] = t
                if not is_valid(trial, seeds, rules):
                    continue
                v = judge(trial)
                if v > top_v:
                    top, top_v = np.sort(trial), v
        if top is None:
            break
        best, value = top, top_v
    return best, value
