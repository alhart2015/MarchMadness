"""Who is on each team, as of every game day (#51).

src.features.asof starts a team from its own rating a year earlier, whoever
has left since. These features describe the players instead: the share of
minutes going to returning players and to transfers, how good those players
and their teams were last season, how much the current rotation produces,
and whether regulars have stopped playing.

Everything for day D comes from games strictly before D, so a team has no
roster until it has played (NaN, with r_known = 0). "Last season" is a
player's most recent regular season of the previous two: until 2021 most
transfers had to sit a year out. Player quality is box-score production (Hollinger's game
score) per 40 minutes relative to teammates, shrunk toward zero; the team's
own rating says how good the teammates are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HALF_LIFE = 6         # games, for a player's share of the current rotation
SHRINK_MINUTES = 200  # at a teammate-average rate
MIN_BOXES = 0.5       # share of a team's games with a box score to call its roster known
REGULAR = 0.10        # share of team minutes (20 a game) that makes a regular


def roster_names() -> list[str]:
    return ["r_known", "r_return", "r_transfer", "r_kept", "r_prev_min", "r_prev_off", "r_prev_def",
            "r_prev_rate", "r_tr_off", "r_tr_def", "r_tr_rate", "r_star", "r_depth", "r_shift", "r_absent",
            "r_absent_rate"]


def game_score(p: pd.DataFrame) -> np.ndarray:
    v = lambda c: p[c].to_numpy(float)
    return (v("Pts") + 0.4 * v("FGM") - 0.7 * v("FGA") - 0.4 * (v("FTA") - v("FTM")) + 0.7 * v("OR")
            + 0.3 * v("DR") + v("Stl") + 0.7 * v("Ast") + 0.7 * v("Blk") - 0.4 * v("PF") - v("TO"))


def _rate(score, minutes):
    """Game score per 40 minutes above the team's, shrunk. (..., players)."""
    total = np.maximum(minutes.sum(-1, keepdims=True), 1)
    mean = score.sum(-1, keepdims=True) / total
    return 40 * (score - mean * minutes) / (minutes + SHRINK_MINUTES)


def last_season(players: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    """One row per (Season, PlayerID) describing that season: the team he
    played most for, minutes, share, rate, and the team's final ratings.

    final: off_eff and def_eff on Selection Sunday, by (Season, TeamID)."""
    p = players.assign(Score=game_score(players))
    t = p.groupby(["Season", "TeamID", "PlayerID"], as_index=False)[["Min", "Score"]].sum()
    g = t.groupby(["Season", "TeamID"])
    tm, ts = g["Min"].transform("sum"), g["Score"].transform("sum")
    t["Rate"] = 40 * (t["Score"] - ts / tm * t["Min"]) / (t["Min"] + SHRINK_MINUTES)
    t["Share"] = t["Min"] / tm
    t = t.sort_values(["Min", "TeamID"]).drop_duplicates(["Season", "PlayerID"], keep="last")
    at = pd.MultiIndex.from_frame(t[["Season", "TeamID"]])
    t["Off"], t["Def"] = (final[c].reindex(at).to_numpy() for c in ("off_eff", "def_eff"))
    return t.set_index(["Season", "PlayerID"])[["TeamID", "Min", "Share", "Rate", "Off", "Def"]]


def team_states(minutes: np.ndarray, score: np.ndarray, prev: pd.DataFrame, team: int) -> np.ndarray:
    """Features after each of a team's games: (games, roster_names()).

    minutes, score: (games, players), games in order. prev: last_season rows
    aligned with the players, NaN for those who did not play then."""
    share = minutes / minutes.sum(1, keepdims=True)
    w = _rotation(share)
    total = share.cumsum(0)
    season = total / total.sum(1, keepdims=True)

    was = prev["TeamID"].to_numpy(float)
    known = ~np.isnan(was)
    ret, tr = was == team, known & (was != team)
    val = {c: np.nan_to_num(prev[c].to_numpy(float)) for c in ("Min", "Share", "Rate", "Off", "Def")}
    rate = _rate(score.cumsum(0), minutes.cumsum(0))
    seen = total > 0
    # Regulars so far who did not play in the latest game.
    out = (season >= REGULAR) & (minutes == 0)
    return np.column_stack([
        np.ones(len(w)), w[:, ret].sum(1), w[:, tr].sum(1), (seen * np.where(ret, val["Share"], 0)).sum(1),
        w @ val["Min"] / 1000, w @ val["Off"], w @ val["Def"], w @ val["Rate"],
        w @ (tr * val["Off"]), w @ (tr * val["Def"]), w @ (tr * val["Rate"]),
        (w * rate).max(1), 1 / (w ** 2).sum(1), ((w - season) * rate).sum(1),
        (season * out).sum(1), (season * out * rate).sum(1)])


def _by_game(g: pd.DataFrame):
    """(days, players, minutes, score) of one team-season; the last two are
    (games, players)."""
    day, di = np.unique(g["DayNum"], return_inverse=True)
    who, pi = np.unique(g["PlayerID"], return_inverse=True)
    minutes, score = np.zeros((2, len(day), len(who)))
    minutes[di, pi], score[di, pi] = g["Min"], g["Score"]
    return day, who, minutes, score


def _rotation(share: np.ndarray) -> np.ndarray:
    """Each player's share of minutes after each game, recent games first."""
    decay = 0.5 ** (1 / HALF_LIFE)
    w = np.zeros_like(share)
    run = np.zeros(share.shape[1])
    for i, s in enumerate(share):
        run = run * decay + s
        w[i] = run / run.sum()
    return w


def previous(past: pd.DataFrame, season: int, who, reference: int) -> pd.DataFrame:
    """last_season rows of these players from season - 1, else season - 2.

    reference: the team's own last season. Share is zero in rows from any
    other, so that a team's shares never add up to more than one season."""
    one, two = (past.reindex(pd.MultiIndex.from_product([[season - k], who])).reset_index(drop=True) for k in (1, 2))
    for k, rows in ((1, one), (2, two)):
        if season - k != reference:
            rows["Share"] = rows["Share"].where(rows["Share"].isna(), 0.0)
    return one.where(one["TeamID"].notna(), two)


def build(players: pd.DataFrame, ratings: pd.DataFrame, view_day: int) -> pd.DataFrame:
    """roster_names() columns, row-aligned with ratings (asof.build's output).

    A roster is known only if box scores cover MIN_BOXES of the team's games so
    far and of its last season (the latest of the previous two it played, as
    the Ivy League skipped 2021). Otherwise every column is missing, so an
    unknown roster always looks the same."""
    names = roster_names()
    final = ratings[ratings["DayNum"] == view_day].set_index(["Season", "TeamID"])
    boxes = players.drop_duplicates(["Season", "TeamID", "DayNum"]).groupby(["Season", "TeamID"]).size()
    covered = (boxes.reindex(final.index).fillna(0) >= MIN_BOXES * final["games"]) & (final["games"] > 0)
    at = pd.MultiIndex.from_frame(players[["Season", "TeamID"]])
    past = last_season(players[covered.reindex(at).fillna(False).to_numpy(bool)], final)
    covered = covered.to_dict()
    n_games = ratings["games"].to_numpy(float)
    out = np.full((len(ratings), len(names)), np.nan)
    out[:, 0] = 0
    rows = ratings.reset_index(drop=True).groupby(["Season", "TeamID"]).indices
    days = ratings["DayNum"].to_numpy()
    p = players.assign(Score=game_score(players))
    for (season, team), g in p.groupby(["Season", "TeamID"]):
        reference = season - 1 if (season - 1, team) in covered else season - 2
        if (season, team) not in rows or not covered.get((reference, team), False):
            continue
        day, who, minutes, score = _by_game(g)
        f = team_states(minutes, score, previous(past, season, who, reference), team)
        at = rows[season, team]
        played = np.searchsorted(day, days[at], side="left")  # games strictly before
        ok = (played > 0) & (played >= MIN_BOXES * n_games[at])
        out[at[ok]] = f[played[ok] - 1]
    return pd.DataFrame(out, columns=names)


def lineup_names() -> list[str]:
    return ["known", "overlap", "gap"]


def lineups(players: pd.DataFrame, side: pd.DataFrame, hist: np.ndarray) -> np.ndarray:
    """(len(side), hist.shape[1], lineup_names()): for each past game in a
    side's history, how the lineup that played it compares with the team's
    rotation going into the predicted day.

    side: Season, DayNum, TeamID, with past games among its rows; hist: their
    row numbers, -1 where there is none (src.models.sequence.histories).
    overlap: share of minutes in common. gap: how much better per 40 minutes
    the rotation is than that lineup. Zeros where a box score is missing."""
    out = np.zeros((*hist.shape, len(lineup_names())), dtype=np.float32)
    days = side["DayNum"].to_numpy()
    rows = side.reset_index(drop=True).groupby(["Season", "TeamID"]).indices
    for key, g in players.assign(Score=game_score(players)).groupby(["Season", "TeamID"]):
        if key not in rows:
            continue
        day, _, minutes, score = _by_game(g)
        share = minutes / minutes.sum(1, keepdims=True)
        w, rate = _rotation(share), _rate(score.cumsum(0), minutes.cumsum(0))
        overlap = np.minimum(w[:, None], share[None]).sum(-1)      # (now, past game)
        gap = (w * rate).sum(-1)[:, None] - rate @ share.T
        at = rows[key]
        now = np.searchsorted(day, days[at], side="left") - 1      # last game strictly before
        past = days[hist[at]]
        game = np.searchsorted(day, past).clip(max=len(day) - 1)
        ok = (hist[at] >= 0) & (now[:, None] >= 0) & (day[game] == past)
        n = np.broadcast_to(now[:, None], game.shape)
        out[at] = np.where(ok[..., None], np.stack([np.ones(game.shape), overlap[n, game], gap[n, game]], -1), 0)
    return out
