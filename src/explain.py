"""Why the model favors a team: how much each group of inputs moved a matchup.

Every input of every blend member belongs to one factor (offense, schedule,
betting lines, ...). For teams A and B and a set S of factors, v(S) is the
model's logit for "A with B's values outside S" against "B with A's values
outside S". v(all) is the forecast and v(none) is the forecast with the teams
swapped, so a factor's Shapley value in v, halved, is its share of the logit,
and the shares add up to it. The blend is a weighted mean of its members'
logits, so its shares are the weighted mean of theirs.

The shares describe the model, not basketball: factors overlap (rankings
already reflect the schedule), and the model may lean on any of them.
"""
from __future__ import annotations

from math import factorial

import numpy as np
import pandas as pd
import torch

from src.features.asof import STATS, feature_names
from src.models.matchup import expand_feature_cols
from src.models.train import _P_CLIP

FACTORS = ["rankings", "results", "offense", "defense", "schedule", "market", "form", "roster", "coach", "other"]

TABULAR = {
    "rankings": ["massey_POM", "massey_SAG", "massey_MOR", "massey_WOL", "massey_DOL", "massey_COL", "massey_RPI",
                 "massey_composite"],
    "results": ["adj_em", "kp_KADJ EM", "kp_BARTHAG", "kp_WAB", "season_win_pct", "season_avg_mov",
                "vegas_avg_margin"],
    "offense": ["adj_oe", "kp_KADJ O", "off_efg", "off_to_rate", "off_or_rate", "off_ft_rate", "kp_EFG%", "kp_TOV%",
                "kp_OREB%", "kp_FTR"],
    "defense": ["adj_de", "kp_KADJ D", "def_efg", "def_to_rate", "def_or_rate", "def_ft_rate", "kp_EFG%D",
                "kp_TOV%D", "kp_DREB%", "kp_FTRD"],
    "schedule": ["conf_strength", "kp_ELITE SOS"],
    "market": ["vegas_avg_spread", "vegas_power_rating", "vegas_late_spread_delta", "vegas_ats_pct",
               "vegas_consistency", "vegas_game_count"],
    "form": ["rolling_oe", "rolling_de", "win_pct_30d", "win_pct_last10", "avg_mov_last10", "scoring_trend",
             "late_adj_oe", "late_adj_de", "late_adj_em", "late_sos", "efficiency_trend", "margin_trend",
             "conf_tourney_wins", "conf_tourney_champ"],
    "roster": ["kp_TALENT", "kp_EXP"],
    "coach": ["coach_career_games", "coach_career_wins", "coach_career_winpct", "coach_career_f4_apps",
              "coach_career_champs", "coach_career_seasons"],
    "other": ["adj_tempo", "kp_K TEMPO"],
}


def tabular_factors(feature_cols) -> dict[str, list[str]]:
    """TABULAR cut to feature_cols. Raises on a feature with no factor."""
    known = {c for cols in TABULAR.values() for c in cols}
    if set(feature_cols) - known:
        raise ValueError(f"features without a factor in src.explain.TABULAR: {sorted(set(feature_cols) - known)}")
    out = {f: [c for c in cols if c in set(feature_cols)] for f, cols in TABULAR.items()}
    return {f: cols for f, cols in out.items() if cols}


def rating_factor(name: str) -> str:
    """The factor of a regular-season network's team input."""
    if name.startswith("rank_"):
        return "rankings"
    if name.endswith("_recent"):
        return "form"
    if name.startswith("vegas"):
        return "market"
    if name.startswith(("prior_", "r_")):
        return "roster"
    return {"off": "offense", "def": "defense"}.get(name.split("_")[0], "other")


def subsets(k: int) -> np.ndarray:
    """(2^k, k): row i holds the bits of i; the first row is empty, the last full."""
    return (np.arange(2 ** k)[:, None] >> np.arange(k)) & 1 == 1


def shapley(v: np.ndarray) -> np.ndarray:
    """(2^k, n) values in the order of subsets(k) -> (k, n) Shapley values."""
    k = int(np.log2(len(v)))
    size = subsets(k).sum(1)
    out = np.zeros((k, v.shape[1]))
    for j in range(k):
        without = np.flatnonzero(~subsets(k)[:, j])
        w = np.array([factorial(s) * factorial(k - s - 1) / factorial(k) for s in size[without]])
        out[j] = w @ (v[without + (1 << j)] - v[without])
    return out


def _logit(p):
    p = np.clip(p, _P_CLIP, 1 - _P_CLIP)
    return np.log(p / (1 - p))


def tabular_values(member, X: pd.DataFrame, factors: dict[str, list[str]], chunk: int = 256) -> np.ndarray:
    """v for a member that reads matchup differences: swapping a factor flips
    the sign of its differences."""
    keep, out = subsets(len(factors)), []
    sign = np.ones((len(keep), X.shape[1]))
    for j, cols in enumerate(factors.values()):
        sign[np.ix_(~keep[:, j], X.columns.get_indexer(expand_feature_cols(cols)))] = -1
    for start in range(0, len(X), chunk):
        x = X.to_numpy(float)[start:start + chunk]
        frame = pd.DataFrame((sign[:, None] * x[None]).reshape(-1, X.shape[1]), columns=X.columns)
        out.append(_logit(member.predict_proba(frame)[:, 1]).reshape(len(keep), len(x)))
    return np.concatenate(out, 1)


def od_values(fitted, xa: np.ndarray, xb: np.ndarray, names: list[str]) -> tuple[list[str], np.ndarray]:
    """(factors, v) for the offense/defense network."""
    of = np.array([rating_factor(n) for n in names])
    factors = [f for f in FACTORS if f in of]
    out = []
    for keep in subsets(len(factors)):
        own = np.isin(of, [f for f, k in zip(factors, keep) if k])
        out.append(_logit(fitted.margin(np.where(own, xa, xb), np.where(own, xb, xa))[1]))
    return factors, np.array(out)


def sequence_columns(inputs) -> tuple[np.ndarray, np.ndarray]:
    """The factor of each column of the sequence network's (own inputs, game
    tokens), in the order src.models.sequence.Inputs builds them."""
    rate = feature_names()
    flags = [rate[i] for i in inputs.scaler.flag]
    n_in = inputs.table.shape[1] - len(flags)
    table = [rating_factor(n) for n in rate] + ["roster"] * (n_in - len(rate)) + [rating_factor(n) for n in flags]
    own = [table[i] for i in (range(len(table)) if inputs.keep is None else inputs.keep)]
    n = len(STATS)  # side_tokens: own stats, opponent's stats, possessions, total, OT, has line, margin, site, line
    game = ["offense"] * n + ["defense"] * n + ["other"] * 3 + ["market", "results", "other", "market"]
    if len(game) != inputs.tokens.shape[1]:
        raise ValueError("src.models.sequence.side_tokens changed; update src.explain.sequence_columns")
    lineup = 0 if inputs.lineup is None else inputs.lineup.shape[2]
    return np.array(own), np.array(game + ["schedule"] * len(inputs.opp) + ["other"] * 3 + ["roster"] * lineup)


@torch.no_grad()
def sequence_values(fitted, a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> tuple[list[str], np.ndarray]:
    """(factors, v) for the game-sequence network on sides a and b (rows of
    src.models.sequence.all_sides). A swapped factor of a team's k-th latest
    game comes from the other team's k-th latest; the number of games goes
    with "other"."""
    own_of, tok_of = sequence_columns(fitted.inputs)
    factors = [f for f in FACTORS if f in own_of or f in tok_of]
    dev = fitted.device
    at = lambda f: (torch.tensor(np.flatnonzero(own_of == f), device=dev), torch.tensor(np.flatnonzero(tok_of == f), device=dev))
    cols, keep, out = [at(f) for f in factors], subsets(len(factors)), []

    def inputs(side, width):
        own, tok, hidden = fitted.inputs(torch.tensor(side, device=dev))
        grow = width - tok.shape[1]
        return own, torch.nn.functional.pad(tok, (0, 0, 0, grow)), torch.nn.functional.pad(hidden, (0, grow), value=True)

    def stretch(tok, hidden):  # repeat a short season so that every place holds a real game
        n = (~hidden).sum(1).clamp(min=1)[:, None]
        k = torch.arange(tok.shape[1], device=dev)[None] % n
        return torch.gather(tok, 1, k[..., None].expand_as(tok))

    for start in range(0, len(a), chunk):
        sa, sb = np.asarray(a[start:start + chunk]), np.asarray(b[start:start + chunk])
        width = max(1, int((fitted.inputs.hist[torch.tensor(np.r_[sa, sb], device=dev)] >= 0).sum(1).max()))
        (oa, ta, ha), (ob, tb, hb) = inputs(sa, width), inputs(sb, width)
        ta, tb = stretch(ta, ha), stretch(tb, hb)
        rows = []
        for row in keep:
            xa, xb = [oa.clone(), ta.clone(), ha], [ob.clone(), tb.clone(), hb]
            for f, (own, tok), mine in zip(factors, cols, row):
                if mine:
                    continue
                xa[0][:, own], xb[0][:, own] = ob[:, own], oa[:, own]
                xa[1][:, :, tok], xb[1][:, :, tok] = tb[:, :, tok], ta[:, :, tok]
                if f == "other":
                    xa[2], xb[2] = hb, ha
            p = 0.0
            for net in fitted.nets:
                pa, pb, log_s = net.outcome(xa, xb, torch.zeros(len(sa), device=dev))
                p = p + torch.special.ndtr((pa - pb) / log_s.exp())
            rows.append(_logit((p / len(fitted.nets)).cpu().numpy().astype(float)))
        out.append(np.array(rows))
    return factors, np.concatenate(out, 1)


def blend_shares(parts, weights) -> tuple[pd.DataFrame, np.ndarray]:
    """parts: (factors, v) per member. (each matchup's share per factor, the
    blend's logit). XGBoost is not exactly antisymmetric, so shares add up to
    the average of the logits from the two teams' sides."""
    n = parts[0][1].shape[1]
    out, logit = pd.DataFrame(0.0, index=range(n), columns=FACTORS), np.zeros(n)
    for (factors, v), w in zip(parts, weights, strict=True):
        out[list(factors)] += w * shapley(v).T / 2
        logit += w * v[-1]
    return out, logit
