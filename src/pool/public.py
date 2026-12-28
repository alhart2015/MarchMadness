"""How the public picks: each team's share of brackets picking it to win
each round, and opponent brackets sampled from those shares.

Source: the supplemental `Public Picks.csv` (ESPN-style shares, R64 ..
FINALS = picked to win that round's game), 2025 and 2026 (Nishaan Amin's
"March Madness Data", CC0; it keeps the current season only, updated through
the night before the first round). Names are resolved to
TeamID through TeamResolver; nothing is fuzzy-matched.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import data_path
from src.ingest.team_mapping import TeamResolver
from src.pool.field import Field

ROUND_COLS = ["R64", "R32", "S16", "E8", "F4", "FINALS"]
MIN_SHARE_SUM, MAX_SHARE_SUM = 0.9, 1.05  # over the teams that can win one game; 0.96-1.00 in 2025 and 2026
SHARE_RISE = 0.005  # rounding, and shares rescaled per game


def team_names() -> dict[int, str]:
    return pd.read_csv(data_path("mania_dir") / "MTeams.csv").set_index("TeamID")["TeamName"].to_dict()


def team_resolver() -> TeamResolver:
    mania = data_path("mania_dir")
    return TeamResolver(pd.read_csv(mania / "MTeams.csv"),
                        pd.read_csv(mania / "MTeamSpellings.csv", encoding="latin-1"),
                        pd.read_csv(data_path("team_overrides")))


def load_public_picks(season: int, path: Path | None = None) -> pd.DataFrame:
    """One row per team: TeamID and its share (0..1) picked to win rounds 1..6."""
    raw = pd.read_csv(path or data_path("public_picks"))
    raw = raw[raw["YEAR"] == season]
    if raw.empty:
        raise ValueError(f"no public picks for {season} in {path or data_path('public_picks')}")
    ids = team_resolver().resolve_all(raw["TEAM"])
    out = pd.DataFrame({"TeamID": raw["TEAM"].map(ids).astype(int)})
    for r, c in enumerate(ROUND_COLS, 1):
        out[r] = raw[c].astype(str).str.rstrip("%").astype(float).to_numpy() / 100
    if out["TeamID"].duplicated().any():
        raise ValueError("two public-pick rows resolve to one team")
    return out.set_index("TeamID")


def credit_opening_winners(picks: pd.DataFrame, games, winners: dict[str, int]) -> pd.DataFrame:
    """Entrants pick an opening-round pair before knowing who wins it, so the
    loser's row, if there is one, is added to the winner's. games: (slot,
    team, team) of the opening round."""
    rename = {b if winners[slot] == a else a: winners[slot] for slot, a, b in games}
    return picks.rename(index=rename).groupby(level=0).sum(min_count=1)


def check_typing(field: Field, q: np.ndarray, seeds: np.ndarray) -> None:
    """Mistakes the sums cannot show, such as two teams' rows swapped. Raises
    if a team is picked more often to win a round than the round before, or a
    team seeded 13 or worse more often than its first opponent; only warns
    about smaller seed upsets, which the public can mean."""
    name = team_names()
    label = lambda i: f"{name[int(field.teams[i])]} ({seeds[i]})"
    wrong = [f"{label(i)} has a larger share in {ROUND_COLS[r]} than in {ROUND_COLS[r - 1]}"
             for i, r in zip(*np.nonzero(q[:, 2:] > q[:, 1:-1] + SHARE_RISE)) for r in [r + 1]]
    for j in np.flatnonzero(field.rounds == 1):
        good, bad = sorted((field.left[j], field.right[j]), key=lambda i: seeds[i])
        if q[bad, 1] > q[good, 1] and seeds[bad] - seeds[good] >= 5:
            what = f"{label(bad)} is picked over {label(good)} in {ROUND_COLS[0]}"
            if seeds[bad] >= 13:
                wrong.append(what)
            else:
                print(f"WARNING public picks: {what}; check that the rows are not swapped")
    if wrong:
        raise ValueError("public picks look mistyped: " + "; ".join(wrong))


def slot_teams(field) -> list[np.ndarray]:
    """For each slot, the teams that can reach it."""
    below = []
    for j in range(len(field.slots)):
        below.append(np.concatenate([[child] if is_team else below[child] for child, is_team in
                                     ((field.left[j], field.left_team[j]), (field.right[j], field.right_team[j]))]))
    return below


def shares(field: Field, picks: pd.DataFrame, opening=()) -> np.ndarray:
    """(64, 7) share of brackets picking each team to win round r (column r;
    column 0 unused). Raises unless every main-draw team has a row.
    opening: TeamIDs that came through the opening round. Their first game may
    fall short of 1, by the brackets that picked the team they beat."""
    missing = [int(t) for t in field.teams if t not in picks.index]
    if missing:
        raise ValueError(f"no public picks for teams {missing}")
    q = np.zeros((len(field.teams), 7))
    q[:, 1:] = picks.loc[field.teams, list(range(1, 7))].to_numpy()
    # Shares are of all brackets, some incomplete: each first-round game sums
    # to 0.96-1.00 (lowest where a First Four loser's share is missing). Scale
    # so that in every game the shares of the teams that can reach it sum to 1.
    # A sum far from 1 is a wrong number, which matters when typed by hand.
    wrong = []
    for j, t in enumerate(slot_teams(field)):
        r = field.rounds[j]
        total = q[t, r].sum()
        if r == 1 and 0 < total < MIN_SHARE_SUM and np.isin(field.teams[t], list(opening)).any():
            print(f"WARNING public picks: {ROUND_COLS[0]} of {' v '.join(team_names()[int(x)] for x in field.teams[t])} "
                  f"sums to {total:.1%}; right only if the missing part was for the opening-round loser")
        elif not MIN_SHARE_SUM <= total <= MAX_SHARE_SUM:
            wrong.append((ROUND_COLS[r - 1], field.teams[t], total))
        q[t, r] /= total
    if wrong:
        name = team_names()
        raise ValueError("public picks of teams that can meet do not sum to 100%: " + "; ".join(
            f"{column} of {', '.join(name[int(x)] for x in teams[:8])}"
            f"{f' and {len(teams) - 8} more' if len(teams) > 8 else ''} sums to {total:.1%}"
            for column, teams, total in wrong))
    return q


def _choice(s: np.ndarray, a, b, r):
    """P(an entrant picks a over b in a round-r game), from strengths s."""
    sa, sb = s[a, r], s[b, r]
    return np.where(sa + sb > 0, sa / np.maximum(sa + sb, 1e-300), 0.5)


def pick_rates(field: Field, s: np.ndarray) -> np.ndarray:
    """(64, 7) exact share of sampled brackets picking each team to win round
    r, when every pick is made by _choice (a forward pass over the bracket)."""
    n = len(field.teams)
    arrive = np.zeros((len(field.slots), n))  # P(slot j is won by team t)
    out = np.zeros((n, 7))
    eye = np.eye(n)
    for j in range(len(field.slots)):
        left = eye[field.left[j]] if field.left_team[j] else arrive[field.left[j]]
        right = eye[field.right[j]] if field.right_team[j] else arrive[field.right[j]]
        r = field.rounds[j]
        p = _choice(s, np.arange(n)[:, None], np.arange(n)[None, :], r)  # (n, n)
        arrive[j] = left * (p @ right) + right * (p @ left)
        out[:, r] += arrive[j]
    return out


def fit_strengths(field: Field, q: np.ndarray, iters: int = 2000, tol: float = 1e-3) -> np.ndarray:
    """Per-team, per-round pick strengths whose pick_rates match the public
    shares q. Raises if they do not converge."""
    s = np.where(q > 0, q, 0.0) + 1e-12 * (q > 0)
    for _ in range(iters):
        got = pick_rates(field, s)
        err = np.abs(got[:, 1:] - q[:, 1:]).max()
        if err < tol:
            return s
        s[:, 1:] *= np.where(got[:, 1:] > 0, q[:, 1:] / np.maximum(got[:, 1:], 1e-300), 1.0)
    raise ValueError(f"public pick strengths did not converge (max error {err:.4f})")


def sample_brackets(field: Field, s: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """(m, 63) opponent brackets. In each slot an entrant picks between the
    two teams its own bracket sent there by their strengths (fit_strengths)."""
    out = np.empty((m, len(field.slots)), dtype=np.int16)
    for j in range(len(field.slots)):
        a = np.full(m, field.left[j]) if field.left_team[j] else out[:, field.left[j]]
        b = np.full(m, field.right[j]) if field.right_team[j] else out[:, field.right[j]]
        out[:, j] = np.where(rng.random(m) < _choice(s, a, b, field.rounds[j]), a, b)
    return out
