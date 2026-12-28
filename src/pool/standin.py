"""A stand-in for the public's picks, for a season without real ones: pick
strengths per round from seed, KenPom rank and AP rank, fitted on the seasons
that have public picks. The last resort for a real entry: choosing against it
kept between a quarter and nearly all of the edge that the real shares gave
(#83)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import data_path
from src.ingest.raw import latest_rankings
from src.pool.public import fit_strengths, load_public_picks, pick_rates, shares, slot_teams

PUBLIC_SEASONS = (2025, 2026)  # in data.public_picks
UNRANKED = 50                  # AP rank given to a team outside the poll


def load_ranks() -> pd.Series:
    """(system, season, team) -> last pre-tournament KenPom and AP rank."""
    m = pd.read_csv(data_path("mania_dir") / "MMasseyOrdinals.csv")
    m = latest_rankings(m[m.SystemName.isin(["POM", "AP"])])
    return m.set_index(["SystemName", "Season", "TeamID"])["OrdinalRank"]


def public_features(field, seeds, ranks: pd.Series) -> np.ndarray:
    pom = ranks["POM"][field.season].reindex(field.teams)
    if pom.isna().any():
        raise ValueError(f"{field.season}: no KenPom rank for {list(pom.index[pom.isna()])}")
    ap = ranks["AP"][field.season].reindex(field.teams).fillna(UNRANKED)
    return np.c_[seeds, np.log(seeds), np.log(pom), np.log(ap)]


def fit_public(fields: list, ranks: pd.Series) -> np.ndarray:
    """(7, features) weights of log pick strength per round, on the seasons
    with public picks; teams count by how often they are picked. Strengths
    only compare teams that can meet, so every slot has its own offset."""
    coef = np.zeros((7, 4))
    parts = []
    for field, seeds in fields:
        q = shares(field, load_public_picks(field.season))
        parts.append((field, public_features(field, seeds, ranks), q, fit_strengths(field, q)))
    for r in range(1, 7):
        x, y, w = [], [], []
        for field, f, q, s in parts:
            slots = slot_teams(field)
            for t in (slots[j] for j in np.flatnonzero(field.rounds == r)):
                weight = q[t, r] + 1e-4
                logs = np.log(np.maximum(s[t, r], 1e-7))
                y.append(logs - np.average(logs, weights=weight))
                x.append(f[t] - np.average(f[t], axis=0, weights=weight))
                w.append(np.sqrt(weight))
        w = np.concatenate(w)
        coef[r] = np.linalg.lstsq(np.concatenate(x) * w[:, None], np.concatenate(y) * w, rcond=None)[0]
    return coef


def public_strengths(coef: np.ndarray, features: np.ndarray, sharpen: float = 1.0) -> np.ndarray:
    logs = features @ coef.T
    logs[:, 5:] *= sharpen
    s = np.exp(logs - logs.max(0))
    s[:, 0] = 0
    return s


def standin_shares(field, seeds, public_fields: list) -> np.ndarray:
    """The stand-in's (64, 7) shares for `field`, in the form of
    public.shares; public_fields: (field, seed numbers) of PUBLIC_SEASONS."""
    ranks = load_ranks()
    return pick_rates(field, public_strengths(fit_public(public_fields, ranks), public_features(field, seeds, ranks)))
